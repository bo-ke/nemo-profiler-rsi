"""Focused regression tests for Execution Graph View (execution_graph_view.v1) & Agent-RSI graph_skeleton."""

from __future__ import annotations

from collections import deque
import json
import unittest

from profiler_rsi import agent_rsi
from profiler_rsi.execution_graph import (
    CommSemantics,
    Edge,
    EdgeKind,
    ExecutionInstance,
    KernelEvent,
    OpNode,
    TopologySpec,
    build_cache_payload,
    build_execution_graph_view,
    diagnose,
    observe,
)


def _assert_forward_edges_acyclic(view: dict) -> None:
    """Verify the subgraph of forward edges (not is_back_edge) is strictly a DAG."""
    node_ids = {n["id"] for n in view["nodes"]}
    adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
    indeg: dict[str, int] = {nid: 0 for nid in node_ids}
    for e in view["edges"]:
        assert e["src"] in node_ids, f"unknown edge src {e['src']}"
        assert e["dst"] in node_ids, f"unknown edge dst {e['dst']}"
        assert e["src"] != e["dst"], f"self-loop on {e['src']}"
        if e["is_back_edge"]:
            continue
        adj[e["src"]].append(e["dst"])
        indeg[e["dst"]] += 1

    q = deque(nid for nid, d in indeg.items() if d == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    assert visited == len(node_ids), f"Forward edges contain a cycle: visited {visited}/{len(node_ids)}"


def _make_multirank_straggler_inst(*, n_ranks: int = 4, inject_straggler: bool = True) -> ExecutionInstance:
    """Build a deterministic multi-rank ExecutionInstance with Forward/Backward/Optimizer phases,
    a collective barrier, a known straggler on rank 1 (when inject_straggler=True),
    and a back-edge loop (e.g. second layer returning to earlier op family in same phase).
    """
    inst = ExecutionInstance(
        topology=TopologySpec(world_size=n_ranks, dp=n_ranks, tp=1, pp=1),
        metadata={
            "source_kind": "nsys_sqlite",
            "trace_kind": "nsys",
            "clock_alignment": {"mode": "shared_host_clock"},
        },
    )
    t0 = 1_000_000.0
    kid = 0

    for r in range(n_ranks):
        # Phase 1: Forward — Layer 0 GEMM -> Attn -> Layer 1 GEMM (back-edge Attn -> GEMM) -> AllReduce
        # Make rank 1 slow on Forward Attn (+12ms straggler) when inject_straggler is True
        g0_s = t0
        g0_d = 4_000.0  # 4ms on every rank
        g0_e = g0_s + g0_d

        a0_s = g0_e + 100.0
        a0_d = 16_000.0 if (inject_straggler and r == 1) else 4_000.0  # 16ms on r1 vs 4ms others (+12ms)
        a0_e = a0_s + a0_d

        g1_s = a0_e + 100.0
        g1_d = 2_000.0
        g1_e = g1_s + g1_d

        # Collective AllReduce at end of Forward: rendezvous = max arrival across ranks
        # r1 arrives at t0 + 22.2ms; other ranks arrive at t0 + 10.2ms -> 12ms wait
        rv_us = t0 + (22_300.0 if inject_straggler else 10_300.0)
        c0_s = g1_e + 100.0
        c0_body = 3_000.0
        c0_e = rv_us + c0_body

        # Phase 2: Backward GEMM + DMA HtoD (r1 slightly longer so r1 is the strict unique CP)
        b0_s = c0_e + 200.0
        b0_d = 6_500.0 if (inject_straggler and r == 1) else 6_000.0
        b0_e = b0_s + b0_d

        dma_s = b0_s + 500.0
        dma_d = 2_000.0
        dma_e = dma_s + dma_d

        # Phase 3: Optimizer
        o0_s = b0_e + 200.0
        o0_d = 2_500.0
        o0_e = o0_s + o0_d

        nodes_spec = [
            (f"r{r}:fwd:gemm:0", "nvjet_fwd_gemm", "Forward", "7", g0_s, g0_e, CommSemantics.LOCAL_COMPUTE, None, None, None, None),
            (f"r{r}:fwd:attn:0", "flash_fwd_attn", "Forward", "7", a0_s, a0_e, CommSemantics.LOCAL_COMPUTE, None, None, None, None),
            (f"r{r}:fwd:gemm:1", "nvjet_fwd_gemm", "Forward", "7", g1_s, g1_e, CommSemantics.LOCAL_COMPUTE, None, None, None, None),
            (
                f"r{r}:fwd:comm:0",
                "AllReduce",
                "Comm",
                "67",
                c0_s,
                c0_e,
                CommSemantics.STANDALONE_BARRIER,
                "coll:fwd:0",
                "TP[0..3]",
                rv_us,
                max(0.0, rv_us - c0_s),
            ),
            (f"r{r}:bwd:gemm:0", "nvjet_bwd_gemm", "Backward", "7", b0_s, b0_e, CommSemantics.LOCAL_COMPUTE, None, None, None, None),
            (f"r{r}:bwd:dma:0", "Memcpy HtoD", "Memcpy_HtoD", "39", dma_s, dma_e, CommSemantics.LOCAL_COMPUTE, None, None, None, None),
            (f"r{r}:opt:adam:0", "adam_fused_step", "Optimizer", "7", o0_s, o0_e, CommSemantics.LOCAL_COMPUTE, None, None, None, None),
        ]

        for nid, op, kind, stream, s, e, csem, cid, scope, rv, bw in nodes_spec:
            meta = {"top_kernel": op}
            if kind == "Comm":
                meta["pg_label"] = scope
                meta["nccl_op"] = "AllReduce"
            inst.nodes[nid] = OpNode(
                node_id=nid,
                rank=r,
                host="node0",
                pp_stage=0,
                microbatch=0,
                chunk=0,
                layer=0,
                op=op,
                kind=kind,
                stream=stream,
                start_us=s,
                end_us=e,
                duration_us=e - s,
                comm_semantics=csem,
                collective_id=cid,
                comm_scope=scope,
                rendezvous_us=rv,
                barrier_wait_us=bw,
                comm_body_us=(e - rv) if rv is not None else None,
                meta=meta,
            )
            if cid:
                inst.collectives.setdefault(cid, []).append(nid)
            kid += 1
            inst.kernels.append(
                KernelEvent(
                    kernel_id=f"k{kid}",
                    rank=r,
                    device_id=r,
                    stream=stream,
                    name=op,
                    category=kind,
                    start_us=s,
                    end_us=e,
                    duration_us=e - s,
                    is_comm=(kind == "Comm"),
                    is_memcpy=(kind == "Memcpy_HtoD"),
                    memcpy_dir="HtoD" if kind == "Memcpy_HtoD" else None,
                    op_node_id=nid,
                )
            )

        # Intra-rank edges: fwd:gemm:0 -> fwd:attn:0 -> fwd:gemm:1 (back-edge!) -> fwd:comm:0 -> bwd:gemm:0 -> opt:adam:0
        chain = [
            f"r{r}:fwd:gemm:0",
            f"r{r}:fwd:attn:0",
            f"r{r}:fwd:gemm:1",
            f"r{r}:fwd:comm:0",
            f"r{r}:bwd:gemm:0",
            f"r{r}:opt:adam:0",
        ]
        for u, v in zip(chain, chain[1:]):
            inst.edges.append(Edge(src=u, dst=v, kind=EdgeKind.STREAM_ORDER))

    return inst


def _make_single_rank_inst() -> ExecutionInstance:
    inst = ExecutionInstance(
        topology=TopologySpec(dp=1, tp=1, pp=1),
        metadata={"source_kind": "torch_chrome", "trace_kind": "torch_chrome"},
    )
    t = 100_000.0
    specs = [
        ("r0:n0", "nvjet_gemm_fwd", "Forward", 5_000.0),
        ("r0:n1", "flash_attn_fwd", "Forward", 8_000.0),
        ("r0:n2", "nvjet_gemm_bwd", "Backward", 9_000.0),
        ("r0:n3", "adamw_fused", "Optimizer", 3_000.0),
    ]
    prev = None
    for idx, (nid, op, kind, dur) in enumerate(specs):
        inst.nodes[nid] = OpNode(
            node_id=nid,
            rank=0,
            host="node0",
            pp_stage=0,
            microbatch=0,
            chunk=0,
            layer=0,
            op=op,
            kind=kind,
            stream="7",
            start_us=t,
            end_us=t + dur,
            duration_us=dur,
            meta={"top_kernel": op},
        )
        inst.kernels.append(
            KernelEvent(
                kernel_id=f"sk{idx}",
                rank=0,
                device_id=0,
                stream="7",
                name=op,
                category=kind,
                start_us=t,
                end_us=t + dur,
                duration_us=dur,
                op_node_id=nid,
            )
        )
        if prev is not None:
            inst.edges.append(Edge(src=prev, dst=nid, kind=EdgeKind.STREAM_ORDER))
        prev = nid
        t += dur + 100.0
    return inst


class ExecutionGraphViewTest(unittest.TestCase):
    def test_multirank_schema_cp_non_divided_per_rank_and_acyclicity(self) -> None:
        inst = _make_multirank_straggler_inst(n_ranks=4, inject_straggler=True)
        obs = observe(inst, include_execution_graph_view=False)
        diag = diagnose(inst, tau_ms=0.1, theta_ms=1.0)
        view = build_execution_graph_view(inst, obs, diag)

        # Schema & JSON size guard (< 30 KB)
        self.assertEqual(view["schema"], "execution_graph_view.v1")
        raw_bytes = len(json.dumps(view, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        self.assertLess(raw_bytes, 30_000)

        # Stats
        stats = view["stats"]
        self.assertEqual(stats["n_ranks"], 4)
        self.assertEqual(stats["raw_op_nodes"], len(inst.nodes))
        self.assertEqual(stats["folded_nodes"], len(view["nodes"]))
        self.assertEqual(stats["folded_edges"], len(view["edges"]))
        self.assertGreater(stats["critical_path_ms"], 30.0)

        # Phases ordered cleanly
        phase_keys = [p["key"] for p in view["phases"]]
        self.assertEqual(phase_keys, ["forward", "backward", "optimizer"])

        # Find the forward Attention folded node:
        # r1 has 16ms, r0/r2/r3 have 4ms => per_rank_ms = (16 + 4 + 4 + 4) / 4 = 7.0 ms
        # Global critical path P goes through r1's 16ms attn => cp_ms MUST be 16.0 ms (NOT divided by n_ranks=4!)
        attn_nodes = [n for n in view["nodes"] if n["phase"] == "forward" and n["l1"] == "attn"]
        self.assertEqual(len(attn_nodes), 1)
        attn = attn_nodes[0]
        self.assertAlmostEqual(attn["per_rank_ms"], 7.0, places=2)
        self.assertAlmostEqual(attn["cp_ms"], 16.0, places=2)
        self.assertTrue(attn["is_on_cp"])
        self.assertGreater(attn["skew"], 3.5)

        # Sum of node cp_ms should match global critical_path_ms (never divided by n_ranks)
        sum_cp_ms = sum(n["cp_ms"] for n in view["nodes"])
        self.assertAlmostEqual(sum_cp_ms, stats["critical_path_ms"], delta=0.5)

        # Forward GEMM has 4ms + 2ms = 6ms per rank on every rank
        fwd_gemm = [n for n in view["nodes"] if n["phase"] == "forward" and n["l1"] == "gemm"]
        self.assertEqual(len(fwd_gemm), 1)
        self.assertAlmostEqual(fwd_gemm[0]["per_rank_ms"], 6.0, places=2)
        self.assertAlmostEqual(fwd_gemm[0]["cp_ms"], 6.0, places=2)

        # Back-edge detection (fwd:attn -> fwd:gemm is a back-edge because fwd:gemm has earlier median_start_us)
        back_edges = [e for e in view["edges"] if e["is_back_edge"]]
        self.assertGreaterEqual(len(back_edges), 1)
        _assert_forward_edges_acyclic(view)

        # Collective edge carries PG wait/body/straggler metadata
        coll_edges = [e for e in view["edges"] if e["kind"] == "collective"]
        self.assertGreaterEqual(len(coll_edges), 1)
        self.assertTrue(any((e["wait_ms"] or 0.0) > 5.0 and e["straggler_rank"] == 1 for e in coll_edges))

        # Root-Cause root cause mode populated & root node flagged
        self.assertTrue(attn["is_root_cause"])
        self.assertGreater(attn["root_evidence_ms"], 5.0)
        cc = view["causal_chain"]
        self.assertTrue(cc["available"])
        self.assertEqual(cc["mode"], "root_cause_propagation")
        self.assertGreaterEqual(len(cc["nodes"]), 2)
        self.assertGreaterEqual(len(cc["edges"]), 1)
        self.assertTrue(any(n["role"] == "root_cause" and n["rank"] == 1 for n in cc["nodes"]))

    def test_single_rank_falls_back_to_critical_path_backbone_and_sync_dma(self) -> None:
        inst = _make_single_rank_inst()
        obs = observe(inst, include_execution_graph_view=False)
        # Inject synthetic device_sync_serialization to verify sync_dma edge wiring
        obs["device_sync_serialization"] = {
            "applicable": True,
            "serialized_async_per_rank_ms": 3.5,
            "blocking_sync_count": 2,
            "top_sync_events": [{"start_ms": 6.0, "dur_ms": 3.5, "rank": 0}],
            "side_stream_breakdown": [{"category": "HtoD"}],
        }
        view = build_execution_graph_view(inst, obs, diag=None)

        self.assertEqual(view["schema"], "execution_graph_view.v1")
        _assert_forward_edges_acyclic(view)

        # Sync barrier node + sync_dma edge created
        sync_nodes = [n for n in view["nodes"] if n["kind"] == "sync"]
        sync_edges = [e for e in view["edges"] if e["kind"] == "sync_dma"]
        self.assertEqual(len(sync_nodes), 1)
        self.assertGreaterEqual(len(sync_edges), 1)
        self.assertAlmostEqual(sync_edges[0]["blocked_ms"], 3.5, places=2)

        # Single rank must fall back to critical_path_backbone
        cc = view["causal_chain"]
        self.assertTrue(cc["available"])
        self.assertEqual(cc["mode"], "critical_path_backbone")
        self.assertEqual(len(cc["nodes"]), 4)
        self.assertEqual(len(cc["edges"]), 3)

    def test_high_cardinality_stress_stays_under_30kb_and_caps(self) -> None:
        inst = ExecutionInstance(
            topology=TopologySpec(dp=2, tp=1, pp=1),
            metadata={"source_kind": "torch_chrome", "trace_kind": "torch_chrome"},
        )
        t = 10_000.0
        prev_by_rank: dict[int, str] = {}
        # Generate 60 distinct op groups across all 4 phases on 2 ranks
        phases = ("Forward", "Backward", "GradSync", "Optimizer")
        for i in range(60):
            ph = phases[i % len(phases)]
            for r in (0, 1):
                nid = f"r{r}:op:{i}"
                op_name = f"custom_super_long_kernel_family_{i:02d}_" + ("x" * 90)
                inst.nodes[nid] = OpNode(
                    node_id=nid,
                    rank=r,
                    host="n0",
                    pp_stage=0,
                    microbatch=0,
                    chunk=0,
                    layer=i % 4,
                    op=op_name,
                    kind=ph,
                    stream="7",
                    start_us=t + i * 500.0,
                    end_us=t + i * 500.0 + 400.0,
                    duration_us=400.0,
                    meta={"top_kernel": op_name},
                )
                if r in prev_by_rank:
                    inst.edges.append(Edge(src=prev_by_rank[r], dst=nid, kind=EdgeKind.STREAM_ORDER))
                prev_by_rank[r] = nid

        obs = observe(inst, include_execution_graph_view=True)
        view = obs["execution_graph_view"]
        self.assertEqual(view["schema"], "execution_graph_view.v1")
        self.assertLessEqual(len(view["nodes"]), 32)
        self.assertLessEqual(len(view["edges"]), 56)
        _assert_forward_edges_acyclic(view)
        size_bytes = len(json.dumps(view, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        self.assertLess(size_bytes, 30_000)

    def test_cache_payload_and_agent_rsi_brief_graph_skeleton_within_budget(self) -> None:
        inst = _make_multirank_straggler_inst(n_ranks=4, inject_straggler=True)
        payload = build_cache_payload(
            inst,
            trace_path="/tmp/synthetic_4rank_nsys",
            run_diagnose=True,
            tau_ms=0.1,
            theta_ms=1.0,
            what_if_mode="off",
        )
        # build_cache_payload must attach diag-enriched execution_graph_view
        mv = payload["observe"]["execution_graph_view"]
        self.assertEqual(mv["schema"], "execution_graph_view.v1")
        self.assertEqual(mv["causal_chain"]["mode"], "root_cause_propagation")

        brief = agent_rsi.build_brief("/tmp/synthetic_4rank_nsys", payload)
        gs = brief["graph_skeleton"]
        self.assertIn("critical_nodes", gs)
        self.assertIn("critical_edges", gs)
        self.assertIn("top_causal_chain", gs)
        self.assertGreater(len(gs["critical_nodes"]), 0)
        self.assertGreater(len(gs["critical_edges"]), 0)
        self.assertIn("r1:", gs["top_causal_chain"])
        # graph_skeleton itself < 1.5 KB
        gs_bytes = len(json.dumps(gs, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        self.assertLess(gs_bytes, 1500)

        # Default 8000 char budget: valid JSON and <= 8000 chars
        json_8k = agent_rsi._fit_brief_json_budget(brief, 8000)
        self.assertLessEqual(len(json_8k), 8000)
        parsed = json.loads(json_8k)
        self.assertIn("graph_skeleton", parsed)

        # Tight 1500 char budget: still valid JSON and <= 1500 chars
        json_tight = agent_rsi._fit_brief_json_budget(brief, 1500)
        self.assertLessEqual(len(json_tight), 1500)
        parsed_tight = json.loads(json_tight)
        self.assertEqual(parsed_tight["schema_version"], agent_rsi.BRIEF_SCHEMA)

        # Markdown rendering includes Execution Graph Dependency Skeleton and respects --max-chars 8000
        md = agent_rsi.format_brief_md(brief, max_chars=8000)
        self.assertLessEqual(len(md), 8000)
        self.assertIn("## Execution Graph Dependency Skeleton", md)
        self.assertIn("**CP Nodes**:", md)
        self.assertIn("**Top Causal Chain**:", md)


if __name__ == "__main__":
    unittest.main()
