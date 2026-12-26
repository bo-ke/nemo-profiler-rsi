"""Unit tests for profiler_rsi.execution_graph."""

from __future__ import annotations

from contextlib import redirect_stdout
import gzip
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from profiler_rsi import cli as top_cli
from profiler_rsi.execution_graph import cli as eg_cli
from profiler_rsi.execution_graph import (
    CommSemantics,
    Edge,
    EdgeKind,
    EventTracker,
    ExecutionInstance,
    KernelEvent,
    OpNode,
    PipelineUnit,
    TopologySpec,
    apply_shared_clock,
    attribute_kernels_by_submission_order,
    calibrate_shared_clock,
    comm_overlap,
    compile_topology,
    critical_path,
    diagnose,
    dma_window_analysis,
    equalize_group,
    hide_comm_or_memcpy,
    host_submission_stalls,
    load_chrome_trace,
    load_chrome_traces,
    load_duration_correlation,
    load_event_tracker_jsonl,
    load_nsys_sqlite,
    observe,
    pipeline_bubbles,
    replay,
    scale_op_kind,
    split_collective_rendezvous,
    symmetric_experiment,
)


def _make_ep4_instance(
    *,
    slow_rank0_mlp_us: float = 0.0,
    host_stall_rank0_combine_us: float = 0.0,
    off_path_extra_us: float = 0.0,
) -> ExecutionInstance:
    """Build a 4-rank EP4 synthetic execution instance matching Execution Graph Figures 1 & 6.

    Each rank executes:
      attn_fwd (10ms) -> moe_dispatch_fwd (2ms, EP collective) -> expert_mlp_fwd (5ms + rank0 delta)
      -> moe_combine_fwd (2ms, EP collective) -> post_op (4ms)
    """
    topo = TopologySpec(
        world_size=4,
        tp=1,
        cp=1,
        pp=1,
        ep=4,
        etp=1,
        dp=4,
        num_microbatches=1,
        num_layers=1,
        rank_to_host={0: "host-A", 1: "host-B", 2: "host-C", 3: "host-D"},
    )
    nodes: dict[str, OpNode] = {}
    edges: list[Edge] = []
    collectives: dict[str, list[str]] = {"ep:dispatch": [], "ep:combine": []}

    # First pass: compute exact arrival times across ranks.
    attn_d = [10_000.0] * 4
    mlp_d = [5_000.0 + (slow_rank0_mlp_us if r == 0 else (off_path_extra_us if r == 1 else 0.0)) for r in range(4)]
    disp_body = 2_000.0
    comb_body = 2_000.0
    post_d = 4_000.0

    disp_arr = [attn_d[r] for r in range(4)]
    disp_rho = max(disp_arr)
    disp_end = [disp_rho + disp_body for _ in range(4)]

    mlp_start = [disp_end[r] for r in range(4)]
    mlp_end = [mlp_start[r] + mlp_d[r] for r in range(4)]

    comb_gap = [host_stall_rank0_combine_us if r == 0 else 0.0 for r in range(4)]
    comb_start = [mlp_end[r] + comb_gap[r] for r in range(4)]
    comb_rho = max(comb_start)
    comb_end = [comb_rho + comb_body for _ in range(4)]

    for r in range(4):
        host = topo.host_of(r)
        n_attn = OpNode(
            node_id=f"r{r}:attn",
            rank=r,
            host=host,
            pp_stage=0,
            microbatch=0,
            chunk=0,
            layer=0,
            op="attn_fwd",
            kind="attn_fwd",
            stream="compute",
            start_us=0.0,
            end_us=attn_d[r],
            duration_us=attn_d[r],
        )
        n_disp = OpNode(
            node_id=f"r{r}:dispatch",
            rank=r,
            host=host,
            pp_stage=0,
            microbatch=0,
            chunk=0,
            layer=0,
            op="moe_dispatch_fwd",
            kind="moe_dispatch_fwd",
            stream="comm",
            comm_semantics=CommSemantics.STANDALONE_LOCAL,
            comm_scope="ep",
            collective_id="ep:dispatch",
            start_us=disp_arr[r],
            end_us=disp_end[r],
            duration_us=disp_end[r] - disp_arr[r],
        )
        n_mlp = OpNode(
            node_id=f"r{r}:mlp",
            rank=r,
            host=host,
            pp_stage=0,
            microbatch=0,
            chunk=0,
            layer=0,
            op="expert_mlp_fwd",
            kind="expert_mlp_fwd",
            stream="compute",
            start_us=mlp_start[r],
            end_us=mlp_end[r],
            duration_us=mlp_d[r],
            workload=1000.0 + (200.0 if r == 0 else 0.0),
        )
        n_comb = OpNode(
            node_id=f"r{r}:combine",
            rank=r,
            host=host,
            pp_stage=0,
            microbatch=0,
            chunk=0,
            layer=0,
            op="moe_combine_fwd",
            kind="moe_combine_fwd",
            stream="comm",
            comm_semantics=CommSemantics.STANDALONE_LOCAL,
            comm_scope="ep",
            collective_id="ep:combine",
            start_us=comb_start[r],
            end_us=comb_end[r],
            duration_us=comb_end[r] - comb_start[r],
        )
        n_post = OpNode(
            node_id=f"r{r}:post",
            rank=r,
            host=host,
            pp_stage=0,
            microbatch=0,
            chunk=0,
            layer=0,
            op="post_op",
            kind="post_op",
            stream="compute",
            start_us=comb_end[r],
            end_us=comb_end[r] + post_d,
            duration_us=post_d,
        )
        for node in (n_attn, n_disp, n_mlp, n_comb, n_post):
            nodes[node.node_id] = node
        collectives["ep:dispatch"].append(n_disp.node_id)
        collectives["ep:combine"].append(n_comb.node_id)
        edges.extend(
            [
                Edge(n_attn.node_id, n_disp.node_id, EdgeKind.DATAFLOW),
                Edge(n_disp.node_id, n_mlp.node_id, EdgeKind.DATAFLOW),
                Edge(n_mlp.node_id, n_comb.node_id, EdgeKind.DATAFLOW),
                Edge(n_comb.node_id, n_post.node_id, EdgeKind.DATAFLOW),
            ]
        )

    inst = ExecutionInstance(topology=topo, nodes=nodes, edges=edges, collectives=collectives)
    split_collective_rendezvous(inst)
    inst.compute_ready_and_gaps()
    return inst


class TestExecutionGraphCore(unittest.TestCase):
    def test_compile_pattern_reuse(self):
        topo = TopologySpec(world_size=64, tp=2, cp=4, pp=2, ep=8, etp=1, dp=4, num_microbatches=4, num_layers=8)
        cg = compile_topology(topo)
        st = cg.pattern_stats()
        self.assertEqual(st["num_ranks"], 64)
        self.assertEqual(st["num_patterns"], 2)  # PP=2 -> only 2 unique patterns
        self.assertEqual(st["logical_all_rank_nodes"], 32 * st["pattern_template_nodes"])

    def test_shared_clock_rate_correction(self):
        # Rank 0 crystal runs slightly fast (kappa=1.001), rank 1 starts 500us later with kappa=0.999.
        anchors = {
            0: {"h_start_us": 1_000_000.0, "h_end_us": 1_050_050.0, "t_end_us": 50_000.0},
            1: {"h_start_us": 1_000_500.0, "h_end_us": 1_050_450.0, "t_end_us": 50_000.0},
            2: {"h_start_us": 1_000_000.0, "h_end_us": 1_200_000.0, "t_end_us": 50_000.0},  # invalid kappa=4.0
        }
        cal, invalid = calibrate_shared_clock(anchors)
        self.assertEqual(invalid, [2])
        self.assertAlmostEqual(cal[0][0], 0.0)
        self.assertAlmostEqual(cal[0][1], 1.001, places=6)
        self.assertAlmostEqual(cal[1][0], 500.0)
        self.assertAlmostEqual(cal[1][1], 0.999, places=6)
        self.assertAlmostEqual(apply_shared_clock(50_000.0, *cal[0]), 50_050.0, places=3)
        self.assertAlmostEqual(apply_shared_clock(50_000.0, *cal[1]), 50_450.0, places=3)

    def test_submission_order_kernel_attribution(self):
        # Two overlapping kernels on different streams; submission order cleanly separates them.
        kernels = [
            KernelEvent(0, 0, "k_comp", "GEMM/FP8", "s1", 100.0, 300.0, 200.0, correlation_id=12),
            KernelEvent(1, 0, "k_comm", "Comm", "s2", 150.0, 250.0, 100.0, correlation_id=25),
        ]
        brackets = [("op_comp", 10, 15), ("op_comm", 20, 30)]
        assigned = attribute_kernels_by_submission_order(brackets, kernels)
        self.assertEqual(assigned["op_comp"], [0])
        self.assertEqual(assigned["op_comm"], [1])

    def test_rendezvous_split_and_straggler_diagnosis_gpu_throttle(self):
        # Figure 1: Rank 0 expert MLP is 12ms slower -> ranks 1-3 wait 12ms at combine barrier.
        inst = _make_ep4_instance(slow_rank0_mlp_us=12_000.0)
        self.assertAlmostEqual(inst.nodes["r0:combine"].barrier_wait_us, 0.0)
        self.assertAlmostEqual(inst.nodes["r1:combine"].barrier_wait_us, 12_000.0)
        self.assertAlmostEqual(inst.nodes["r1:combine"].comm_body_us, 2_000.0)

        diag = diagnose(inst, tau_ms=0.1, theta_ms=2.0)
        self.assertGreaterEqual(diag["root_cause_count"], 1)
        self.assertEqual(diag["machines"][0]["host"], "host-A")
        self.assertEqual(diag["root_causes"][0]["node_id"], "r0:mlp")
        self.assertEqual(diag["root_causes"][0]["dominant_signal"], "duration")

    def test_straggler_diagnosis_host_stall(self):
        # Fault B: Rank 0 suffers 10ms host launch stall before combine collective.
        inst = _make_ep4_instance(host_stall_rank0_combine_us=10_000.0)
        diag = diagnose(inst, tau_ms=0.1, theta_ms=2.0)
        self.assertEqual(diag["machines"][0]["host"], "host-A")
        self.assertEqual(diag["root_causes"][0]["node_id"], "r0:combine")
        self.assertEqual(diag["root_causes"][0]["dominant_signal"], "start_gap")

    def test_critical_path_and_tukey_outlier_impact(self):
        topo = TopologySpec(world_size=1)
        # 8 sequential ops of same kind: 7 take 10ms, 1 outlier takes 40ms -> Omega_P = 30ms.
        nodes = {}
        edges = []
        t = 0.0
        for i in range(8):
            dur = 40_000.0 if i == 3 else 10_000.0
            nid = f"op{i}"
            nodes[nid] = OpNode(nid, 0, "h0", 0, 0, 0, i, f"layer_{i}", "qsa_bwd", "compute", start_us=t, end_us=t + dur, duration_us=dur)
            if i > 0:
                edges.append(Edge(f"op{i-1}", nid, EdgeKind.DATAFLOW))
            t += dur
        inst = ExecutionInstance(topology=topo, nodes=nodes, edges=edges)
        cp = critical_path(inst)
        self.assertAlmostEqual(cp["path_length_ms"], 110.0, places=2)
        self.assertAlmostEqual(cp["outlier_impact_ms"], 30.0, places=2)
        self.assertEqual(cp["outliers_on_path"][0]["node_id"], "op3")

    def test_replay_self_consistency_and_off_critical_path_zero_gain(self):
        # Rank 0 MLP = 17ms (critical), Rank 1 MLP = 7ms (off-critical by 10ms).
        inst = _make_ep4_instance(slow_rank0_mlp_us=12_000.0, off_path_extra_us=2_000.0)
        rep = replay(inst, check_consistency=True, max_drift_pct=0.1)
        self.assertAlmostEqual(rep.step_end_us(), inst.step_end_us(), places=3)

        # Shortening off-critical-path rank 1 MLP by 50% must yield 0.0% step speedup (Figure 6b).
        def _shrink_rank1_mlp(x: ExecutionInstance) -> ExecutionInstance:
            y = x.clone()
            y.nodes["r1:mlp"].duration_us *= 0.5  # type: ignore[operator]
            return y

        sim_off = symmetric_experiment(inst, candidate_transform=_shrink_rank1_mlp)
        self.assertAlmostEqual(sim_off["delta_pct"], 0.0, places=3)

        # Equalizing expert_mlp_fwd across EP4 pulls rendezvous earlier and yields positive speedup (Figure 6c).
        sim_eq = symmetric_experiment(inst, candidate_transform=equalize_group("expert_mlp_fwd", scope="ep"))
        self.assertGreater(sim_eq["saved_ms"], 8.0)
        self.assertGreater(sim_eq["delta_pct"], 20.0)

    def test_pipeline_bubbles_pp2(self):
        topo = TopologySpec(world_size=2, pp=2, dp=1, num_microbatches=2, num_layers=2)
        units = [
            PipelineUnit("r0:w0", 0, 0, 0, 0, "warm", "fwd", start_us=0.0, end_us=10_000.0),
            PipelineUnit("r0:s0", 0, 0, 1, 0, "steady", "fb", start_us=10_000.0, end_us=30_000.0),
            PipelineUnit("r0:c0", 0, 0, 1, 0, "cool", "bwd", start_us=35_000.0, end_us=45_000.0),
            PipelineUnit("r1:s0", 1, 1, 0, 0, "steady", "fb", start_us=10_000.0, end_us=30_000.0),
            PipelineUnit("r1:c0", 1, 1, 1, 0, "cool", "bwd", start_us=30_000.0, end_us=40_000.0),
        ]
        inst = ExecutionInstance(topology=topo, units=units)
        bub = pipeline_bubbles(inst)
        self.assertTrue(bub["applicable"])
        self.assertAlmostEqual(bub["b_theo_ms"], 20.0, places=2)

    def test_chrome_trace_and_memcpy_overlap_and_host_stalls(self):
        trace = {
            "traceEvents": [
                # Compute kernel 0..1000us (launched at -50us)
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": -50, "dur": 10, "args": {"correlation": 1}},
                {"ph": "X", "cat": "kernel", "name": "_gqa_bwd_dkv_superblk_fast_kernel", "ts": 0, "dur": 1000, "tid": 7, "args": {"stream": 7, "correlation": 1}},
                # Host-stall gap 1000..1500us: next kernel launched at 1480us -> 500us host stall!
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 1480, "dur": 10, "args": {"correlation": 2}},
                {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 1500, "dur": 800, "tid": 7, "args": {"stream": 7, "correlation": 2}},
                # Overlapped DtoH memcpy on stream 8 during 200..600us (100% covered by compute!)
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpyAsync", "ts": 180, "dur": 10, "args": {"correlation": 3}},
                {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pinned)", "ts": 200, "dur": 400, "tid": 8, "args": {"stream": 8, "correlation": 3}},
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "rank-0.json.gz"
            with gzip.open(tp, "wt") as f:
                json.dump(trace, f)
            inst = load_chrome_trace(tp)
            obs = observe(inst)
            self.assertTrue(obs["comm_overlap"]["single_rank_no_rendezvous"])
            # HtoD is 100% exposed (0.8ms); DtoH is 100% covered (0.0ms exposed).
            self.assertAlmostEqual(obs["comm_overlap"]["memcpy_by_kind"]["Memcpy_HtoD"]["exposed_per_rank_ms"], 0.8, places=2)
            self.assertAlmostEqual(obs["comm_overlap"]["memcpy_by_kind"]["Memcpy_DtoH"]["coverage_pct"], 100.0, places=1)
            # Host submission stall = 0.5ms.
            self.assertAlmostEqual(obs["host_submission_stalls"]["host_submission_stall_ms"], 0.5, places=2)
            # What-if hiding Memcpy_HtoD saves 0.8ms.
            sim = symmetric_experiment(inst, candidate_transform=hide_comm_or_memcpy("Memcpy_HtoD", overlap_ratio=1.0))
            self.assertAlmostEqual(sim["saved_ms"], 0.8, places=2)

    def test_nsys_sqlite_loader(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "test.sqlite"
            con = sqlite3.connect(str(db))
            con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
            con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, streamId INT, correlationId INT, demangledName INT, shortName INT)")
            con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (correlationId INT, start INT, end INT)")
            con.execute("INSERT INTO StringIds VALUES (1, 'nvjet_sm90_gemm'), (2, 'ncclDevKernel_SendRecv')")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (10, 0, 5000), (11, 500000, 505000)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (10000, 1010000, 7, 10, 1, 1), (510000, 1510000, 8, 11, 2, 2)")
            con.commit()
            con.close()

            inst = load_nsys_sqlite(db)
            ov = comm_overlap(inst)
            self.assertAlmostEqual(ov["comm_by_kind"]["Comm"]["covered_per_rank_ms"], 0.5, places=2)
            self.assertAlmostEqual(ov["comm_by_kind"]["Comm"]["exposed_per_rank_ms"], 0.5, places=2)

    def test_event_tracker_jsonl_roundtrip_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            p0 = Path(td) / "execution_graph_rank0_step1.jsonl"
            p1 = Path(td) / "execution_graph_rank1_step1.jsonl"
            for r, extra_mlp in ((0, 10_000.0), (1, 0.0)):
                rows = [
                    {
                        "type": "step_anchor",
                        "step": 1,
                        "rank": r,
                        "host": f"node-{r}",
                        "h_start_us": 1_000_000.0,
                        "h_end_us": 1_030_000.0,
                        "t_end_us": 30_000.0,
                        "topology": {"world_size": 2, "ep": 2, "dp": 2},
                    },
                    {
                        "type": "op",
                        "step": 1,
                        "rank": r,
                        "microbatch": 0,
                        "layer": 0,
                        "op": "expert_mlp_fwd",
                        "kind": "expert_mlp_fwd",
                        "stream": "compute",
                        "start_local_us": 0.0,
                        "end_local_us": 5_000.0 + extra_mlp,
                        "workload": 2000.0 if r == 0 else 1000.0,
                    },
                    {
                        "type": "op",
                        "step": 1,
                        "rank": r,
                        "microbatch": 0,
                        "layer": 0,
                        "op": "moe_combine_fwd",
                        "kind": "moe_combine_fwd",
                        "stream": "comm",
                        "comm_semantics": "standalone_local",
                        "comm_scope": "ep",
                        "start_local_us": 5_000.0 + extra_mlp,
                        "end_local_us": 17_000.0,
                    },
                ]
                Path(td, f"execution_graph_rank{r}_step1.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")

            inst = load_event_tracker_jsonl(td)
            corr = load_duration_correlation(inst, kind="expert_mlp_fwd")
            self.assertTrue(corr["applicable"])
            self.assertAlmostEqual(corr["r2"], 1.0, places=3)
            self.assertEqual(top_cli.main(["execution-graph", "analyze", td, "--json"]), 0)
            self.assertEqual(top_cli.main(["execution-graph", "diagnose", td, "--json"]), 0)
            self.assertEqual(top_cli.main(["execution-graph", "simulate", td, "--scale", "expert_mlp_fwd=0.5", "--json"]), 0)

    def test_event_tracker_disabled_noop(self):
        tr = EventTracker(enabled=False)
        self.assertFalse(tr.start_step(1))
        with tr.track("attn_fwd"):
            pass
        self.assertIsNone(tr.end_step())

    def test_device_sync_serialization_chrome_and_sqlite(self):
        # Primary stream 7 compute runs 0..1000us; async D2H on stream 43 runs 900..5000us.
        # A framework timer calls cudaDeviceSynchronize() at 950..5000us -> stalls 4000us (4.0ms)
        # purely waiting on async side stream 43 after primary stream 7 went idle at 1000us.
        trace = {
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "nvjet_sm90_gemm", "ts": 0, "dur": 1000, "tid": 7, "args": {"stream": 7, "device": 0}},
                {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pinned)", "ts": 900, "dur": 4100, "tid": 43, "args": {"stream": 43, "device": 0}},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaDeviceSynchronize", "ts": 950, "dur": 4050},
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "sync_trace.json.gz"
            with gzip.open(tp, "wt") as f:
                json.dump(trace, f)
            inst = load_chrome_trace(tp)
            obs = observe(inst)
            ds = obs["device_sync_serialization"]
            self.assertTrue(ds["applicable"])
            self.assertEqual(ds["blocking_sync_count"], 1)
            self.assertEqual(ds["unresolved_device_sync_count"], 0)
            self.assertAlmostEqual(ds["total_device_sync_ms"], 4.05, places=2)
            self.assertAlmostEqual(ds["serialized_async_ms"], 4.0, places=2)
            self.assertEqual(ds["side_stream_breakdown"][0]["stream"], "43")
            self.assertEqual(ds["side_stream_breakdown"][0]["category"], "Memcpy_DtoH")

            # Also verify nsys sqlite loader picks up cudaDeviceSynchronize via nameId.
            db = Path(td) / "sync.sqlite"
            con = sqlite3.connect(str(db))
            con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
            con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, streamId INT, correlationId INT, demangledName INT, shortName INT)")
            con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, streamId INT, correlationId INT, copyKind INT)")
            con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (correlationId INT, start INT, end INT, nameId INT)")
            con.execute("INSERT INTO StringIds VALUES (1, 'nvjet_sm90_gemm'), (2, 'cudaDeviceSynchronize')")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 1000000, 7, 1, 1, 1)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (900000, 5000000, 43, 2, 2)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (3, 950000, 5000000, 2)")
            con.commit()
            con.close()
            inst_sq = load_nsys_sqlite(db)
            ds_sq = observe(inst_sq)["device_sync_serialization"]
            self.assertTrue(ds_sq["applicable"])
            self.assertAlmostEqual(ds_sq["serialized_async_ms"], 4.0, places=2)

    def test_nsys_sqlite_window_filters_and_clips_device_syncs(self):
        # Window [1.0s, 2.0s] relative to base=0:
        # - Pre-window sync at [0.10s, 0.20s] (100ms): MUST be excluded.
        # - Post-window sync at [2.50s, 2.70s] (200ms): MUST be excluded.
        # - In-window compute on stream 7: [1.10s, 1.11s] (10ms).
        # - In-window async D2H on stream 43: [1.105s, 1.150s] (45ms).
        # - In-window sync: [1.108s, 1.150s] (42ms) -> primary tail 1.110s, serialized async = 40ms.
        # - Boundary-straddling sync: [1.990s, 2.050s] (60ms total, 10ms inside [1.0s, 2.0s]) with
        #   async D2H on stream 43 [1.990s, 2.050s] -> MUST be clipped to 10ms inside the window.
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "window_sync.sqlite"
            con = sqlite3.connect(str(db))
            con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
            con.execute(
                "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
                "(start INT, end INT, streamId INT, correlationId INT, demangledName INT, shortName INT)"
            )
            con.execute(
                "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY "
                "(start INT, end INT, streamId INT, correlationId INT, copyKind INT)"
            )
            con.execute(
                "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME "
                "(correlationId INT, start INT, end INT, nameId INT)"
            )
            con.execute("INSERT INTO StringIds VALUES (1, 'nvjet_sm90_gemm'), (2, 'cudaDeviceSynchronize')")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 10000000, 7, 1, 1, 1)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1100000000, 1110000000, 7, 2, 1, 1)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1105000000, 1150000000, 43, 3, 2)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1990000000, 2050000000, 43, 4, 2)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (10, 100000000, 200000000, 2)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (11, 1108000000, 1150000000, 2)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (12, 1990000000, 2050000000, 2)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (13, 2500000000, 2700000000, 2)")
            con.commit()
            con.close()

            inst_win = load_nsys_sqlite(db, window_s=(1.0, 2.0))
            ds_win = observe(inst_win)["device_sync_serialization"]
            self.assertTrue(ds_win["applicable"])
            self.assertEqual(ds_win["total_sync_count"], 2)
            self.assertEqual(ds_win["blocking_sync_count"], 2)
            self.assertAlmostEqual(ds_win["total_device_sync_ms"], 52.0, places=2)
            self.assertAlmostEqual(ds_win["serialized_async_ms"], 50.0, places=2)

            inst_clean = load_nsys_sqlite(db, window_s=(0.0, 0.05))
            ds_clean = observe(inst_clean)["device_sync_serialization"]
            self.assertFalse(ds_clean["applicable"])
            self.assertEqual(ds_clean["total_sync_count"], 0)
            self.assertEqual(ds_clean["blocking_sync_count"], 0)
            self.assertAlmostEqual(ds_clean["total_device_sync_ms"], 0.0, places=3)

    def test_device_sync_multi_gpu_same_rank_isolation_chrome(self):
        # Single rank uses BOTH GPU 0 and GPU 1:
        # - GPU 0 compute on stream 7 [0..1000us]; NO side-stream overlap on GPU 0 during first sync.
        # - GPU 1 has overlapping D2H on stream 43 [900..5000us] and huge compute on stream 43 [20000..40000us].
        # 1) Unsorted trace: thread (100, 1) launches GPU 0 kernel at ts=0 and calls cudaDeviceSynchronize
        #    at [950..5000us] (no explicit device) -> resolves device=0 -> MUST NOT blame GPU 1 D2H (0.0ms).
        # 2) Explicit device=0 sync at [1000..3000us] (tests falsy 0!) -> MUST NOT blame GPU 1 D2H (0.0ms).
        # 3) Thread (100, 2) launches on GPU 1 at ts=800, calls cudaSetDevice at ts=900, then syncs at
        #    [950..4000us] -> MUST fail closed (unresolved_device_sync_count=1, 0.0ms attributed).
        # 4) Separate window [10000..15000us]: GPU 0 compute stream 7 [10000..11000us] + TWO overlapping
        #    side streams on GPU 0 (stream 43 [10900..13000us] & stream 44 [12000..15000us]) + TWO overlapping
        #    syncs on GPU 0 ([10950..15000us] and [11500..15000us]) -> union serialized_async_ms == 4.0ms
        #    (never double-counted across side streams or overlapping syncs, and unaffected by GPU 1's stream 43).
        trace = {
            "traceEvents": [
                # Deliberately unsorted: sync appears BEFORE launch in JSON array!
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaDeviceSynchronize", "pid": 100, "tid": 1, "ts": 950, "dur": 4050, "args": {"correlation": 101}},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 100, "tid": 1, "ts": 0, "dur": 10, "args": {"correlation": 1}},
                {"ph": "X", "cat": "kernel", "name": "nvjet_sm90_gemm", "ts": 0, "dur": 1000, "tid": 7, "args": {"stream": 7, "device": 0, "correlation": 1}},
                # Explicit device=0 sync (falsy int 0 must not fall through!)
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaDeviceSynchronize", "pid": 100, "tid": 9, "ts": 1000, "dur": 2000, "args": {"device": 0}},
                # GPU 1 overlapping D2H + huge compute on stream 43 (different primary stream than GPU 0)
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpyAsync", "pid": 100, "tid": 2, "ts": 800, "dur": 10, "args": {"correlation": 2}},
                {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pinned)", "ts": 900, "dur": 4100, "tid": 43, "args": {"stream": 43, "device": 1, "correlation": 2}},
                {"ph": "X", "cat": "kernel", "name": "nvjet_sm90_gemm", "ts": 20000, "dur": 20000, "tid": 43, "args": {"stream": 43, "device": 1, "correlation": 3}},
                # Thread (100, 2) switches device before syncing -> fail-closed!
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaSetDevice", "pid": 100, "tid": 2, "ts": 900, "dur": 5},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaDeviceSynchronize", "pid": 100, "tid": 2, "ts": 950, "dur": 3050},
                # Window [10000..15000us]: real GPU 0 side-stream serialization with 2 overlapping side streams + 2 overlapping syncs
                {"ph": "X", "cat": "kernel", "name": "nvjet_sm90_gemm", "ts": 10000, "dur": 1000, "tid": 7, "args": {"stream": 7, "device": 0}},
                {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pinned)", "ts": 10900, "dur": 2100, "tid": 43, "args": {"stream": 43, "device": 0}},
                {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 12000, "dur": 3000, "tid": 44, "args": {"stream": 44, "device": 0}},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaDeviceSynchronize", "pid": 100, "tid": 1, "ts": 10950, "dur": 4050},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaDeviceSynchronize", "pid": 100, "tid": 1, "ts": 11500, "dur": 3500},
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "multi_gpu_rank.json.gz"
            with gzip.open(tp, "wt") as f:
                json.dump(trace, f)
            inst = load_chrome_trace(tp, rank=0)
            ds = observe(inst)["device_sync_serialization"]
            self.assertTrue(ds["applicable"])
            self.assertEqual(ds["total_sync_count"], 5)
            self.assertEqual(ds["unresolved_device_sync_count"], 1)
            # Per-device primary stream must isolate GPU 0 (stream 7) vs GPU 1 (stream 43).
            self.assertEqual(ds["primary_stream_by_device"]["r0:d0"], "7")
            self.assertEqual(ds["primary_stream_by_device"]["r0:d1"], "43")
            # Only the real GPU 0 [11000..15000us] union = 4.0ms is serialized; GPU 1's D2H is NEVER blamed!
            self.assertAlmostEqual(ds["serialized_async_ms"], 4.0, places=2)
            self.assertLessEqual(ds["serialized_async_ms"], ds["total_device_sync_ms"])
            # Breakdown must contain ONLY device 0 streams (43 and 44), never device 1!
            self.assertTrue(all(row["device_id"] == 0 for row in ds["side_stream_breakdown"]))

    def test_device_sync_multi_gpu_same_rank_isolation_nsys_sqlite(self):
        # Single rank with GPU 0 (contextId=10) and GPU 1 (contextId=20) in nsys SQLite:
        # - GPU 0 compute on stream 7 [0.00s..0.01s] (before window [1.0s, 2.0s]) and [1.10s..1.11s].
        # - GPU 1 async D2H on stream 43 [1.105s..1.150s] (45ms).
        # - Sync #1 (corr=201) at [1.108s..1.150s]: CUPTI_ACTIVITY_KIND_SYNCHRONIZATION binds it to contextId=10 (GPU 0)
        #   -> MUST NOT blame GPU 1's D2H (0.0ms)!
        # - Sync #2 (corr=202) at [1.200s..1.250s]: thread globalTid=777 launched on GPU 1, then called cudaSetDevice
        #   at 1.190s, then synced at 1.200s while GPU 1 D2H runs [1.200s..1.250s] -> MUST fail closed!
        # - Sync #3 (corr=203) at [1.500s..1.550s]: thread globalTid=888 has NO device info in window [1.4s, 1.6s]
        #   where ONLY GPU 1 has a D2H copy, yet GPU 0 existed earlier in the trace -> full-trace device discovery
        #   MUST prevent false Tier-iv fallback to GPU 1!
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "multi_gpu.sqlite"
            con = sqlite3.connect(str(db))
            con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
            con.execute(
                "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
                "(start INT, end INT, deviceId INT, contextId INT, streamId INT, correlationId INT, demangledName INT, shortName INT)"
            )
            con.execute(
                "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY "
                "(start INT, end INT, deviceId INT, contextId INT, streamId INT, correlationId INT, copyKind INT)"
            )
            con.execute(
                "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME "
                "(correlationId INT, start INT, end INT, nameId INT, globalTid INT)"
            )
            con.execute(
                "CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION "
                "(correlationId INT, contextId INT)"
            )
            con.execute(
                "INSERT INTO StringIds VALUES "
                "(1, 'nvjet_sm90_gemm'), (2, 'cudaDeviceSynchronize'), (3, 'cudaSetDevice'), (4, 'cudaMemcpyAsync')"
            )
            # GPU 0 kernel at t=0..10ms (outside [1.4s, 1.6s]) and [1.10s..1.11s]
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 10000000, 0, 10, 7, 1, 1, 1)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1100000000, 1110000000, 0, 10, 7, 2, 1, 1)")
            # GPU 1 D2H overlapping Sync #1, Sync #2, and Sync #3
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1105000000, 1150000000, 1, 20, 43, 3, 2)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1200000000, 1250000000, 1, 20, 43, 4, 2)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1500000000, 1550000000, 1, 20, 43, 5, 2)")
            # Runtime events:
            # Sync #1 on GPU 0 via CUPTI_ACTIVITY_KIND_SYNCHRONIZATION contextId=10
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (201, 1108000000, 1150000000, 2, 555)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (201, 10)")
            # Sync #2: thread 777 launches GPU 1 memcpy (corr=4), calls cudaSetDevice, then syncs -> fail-closed
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (4, 1180000000, 1181000000, 4, 777)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (210, 1190000000, 1191000000, 3, 777)")
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (202, 1200000000, 1250000000, 2, 777)")
            # Sync #3: thread 888 has no launches or sync table entry in window [1.4s, 1.6s]
            con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (203, 1500000000, 1550000000, 2, 888)")
            con.commit()
            con.close()

            inst_full = load_nsys_sqlite(db, window_s=(1.0, 2.0))
            ds_full = observe(inst_full)["device_sync_serialization"]
            self.assertTrue(ds_full["applicable"])
            self.assertEqual(ds_full["total_sync_count"], 3)
            self.assertEqual(ds_full["unresolved_device_sync_count"], 2)
            # Sync #1 resolved to GPU 0 (0 overlap on GPU 0), Sync #2 & #3 fail-closed -> 0.0ms total!
            self.assertAlmostEqual(ds_full["serialized_async_ms"], 0.0, places=3)

            # Narrow window [1.4s, 1.6s] where ONLY GPU 1 has activity inside the window:
            # Must still detect multi-GPU rank from full trace and refuse to blame GPU 1!
            inst_narrow = load_nsys_sqlite(db, window_s=(1.4, 1.6))
            ds_narrow = observe(inst_narrow)["device_sync_serialization"]
            self.assertTrue(ds_narrow["applicable"])
            self.assertEqual(ds_narrow["unresolved_device_sync_count"], 1)
            self.assertAlmostEqual(ds_narrow["serialized_async_ms"], 0.0, places=3)

    def test_load_chrome_traces_multirank_rendezvous_and_int64_precision(self):
        # Test exact int64 baseTimeNanoseconds subtraction (~1.79e18 ns + 500_000 ns offset),
        # unmerged back-to-back SendRecv matching, w_p vs c_p split, and Replay self-consistency.
        base0 = 1790857026000000000
        base1 = base0 + 500_000  # rank 1 epoch is +500 us later
        # Rank 0 starts SendRecv #0 at abs +1000us..+6000us (dur=5000us);
        # Rank 1 starts SendRecv #0 at base1 + 3500us = abs +4000us..+6000us (dur=2000us).
        # => rho = 4000us, rank 0 w_p = 3000us, c_p = 2000us; rank 1 w_p = 0us, c_p = 2000us.
        # Back-to-back SendRecv #1 starts 10us later (<50us merge_gap_us) -> must NOT merge!
        t0 = {
            "baseTimeNanoseconds": base0,
            "host_name": "node-a",
            "distributedInfo": {"rank": 0, "world_size": 2},
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "nvjet_sm90_gemm", "ts": 0, "dur": 1000, "args": {"stream": 7, "device": 0}},
                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_SendRecv", "ts": 1000, "dur": 5000, "args": {"stream": 75, "device": 0}},
                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_SendRecv", "ts": 6010, "dur": 1000, "args": {"stream": 75, "device": 0}},
            ],
        }
        t1 = {
            "baseTimeNanoseconds": base1,
            "host_name": "node-a",
            "distributedInfo": {"rank": 1, "world_size": 2},
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "nvjet_sm90_gemm", "ts": 0, "dur": 3500, "args": {"stream": 7, "device": 1}},
                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_SendRecv", "ts": 3500, "dur": 2000, "args": {"stream": 75, "device": 1}},
                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_SendRecv", "ts": 5510, "dur": 1000, "args": {"stream": 75, "device": 1}},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p0 = Path(td) / "rank-0.json.gz"
            p1 = Path(td) / "rank-1.json.gz"
            with gzip.open(p0, "wt") as f:
                json.dump(t0, f)
            with gzip.open(p1, "wt") as f:
                json.dump(t1, f)

            from profiler_rsi.execution_graph.cli import load_auto

            inst = load_auto(td)
            self.assertEqual(inst.metadata["source_kind"], "chrome_trace_multi_rank")
            self.assertEqual(inst.metadata["clock_alignment_mode"], "base_time_ns")
            self.assertEqual(inst.metadata["matched_collective_counts"], {"SendRecv": 2})
            self.assertFalse(inst.flags.get("single_rank_no_rendezvous", False))

            ov = observe(inst)["comm_overlap"]
            sr = ov["comm_by_op"]["SendRecv"]
            # Total raw across 2 ranks: (5+1)+(2+1)=9ms -> 4.5ms/rank
            # Wait across 2 ranks: (3+0)+(0+0)=3ms -> 1.5ms/rank; Body: (2+1)+(2+1)=6ms -> 3.0ms/rank
            self.assertAlmostEqual(sr["raw_per_rank_ms"], 4.5, places=2)
            self.assertAlmostEqual(sr["barrier_wait_per_rank_ms"], 1.5, places=2)
            self.assertAlmostEqual(sr["comm_body_per_rank_ms"], 3.0, places=2)

            # Replay self-consistency must hold on multi-rank Chrome trace.
            replayed = replay(inst, check_consistency=True)
            self.assertLessEqual(replayed.metadata["replay_self_consistency_drift_pct"], 0.1)

    def test_load_chrome_traces_missing_anchor_fails_closed_unaligned(self):
        t0 = {
            "baseTimeNanoseconds": 1790857026000000000,
            "distributedInfo": {"rank": 0},
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "ts": 1000, "dur": 2000, "args": {"stream": 7, "device": 0}},
            ],
        }
        t1 = {
            # Missing baseTimeNanoseconds -> MUST NOT default to 0!
            "distributedInfo": {"rank": 1},
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "ts": 1500, "dur": 2000, "args": {"stream": 7, "device": 1}},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p0, p1 = Path(td) / "rank-0.json", Path(td) / "rank-1.json"
            p0.write_text(json.dumps(t0))
            p1.write_text(json.dumps(t1))
            inst = load_chrome_traces([p0, p1])
            self.assertEqual(inst.metadata["clock_alignment_mode"], "unaligned")
            self.assertTrue(inst.flags.get("clock_unaligned_no_rendezvous"))
            ov = observe(inst)["comm_overlap"]
            self.assertTrue(ov["clock_unaligned_no_rendezvous"])
            self.assertAlmostEqual(ov["comm_by_kind"]["Comm"]["barrier_wait_per_rank_ms"], 0.0, places=3)

    def test_load_chrome_traces_mismatched_counts_and_clock_residual_clip(self):
        base = 1790857026000000000
        # Rank 0 has 2 AllReduce vs Rank 1 has 1 AllReduce -> AllReduce must fail closed (unmatched).
        # SendRecv count matches (1 each), but Rank 0 ends at 1200us while Rank 1 starts at 1300us
        # (100us NTP clock residual): must clip c_p to 0.0 (never negative) and record clock_residual_clips=1.
        t0 = {
            "baseTimeNanoseconds": base,
            "distributedInfo": {"rank": 0},
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "ts": 0, "dur": 500, "args": {"stream": 7}},
                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "ts": 600, "dur": 400, "args": {"stream": 7}},
                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_SendRecv", "ts": 1000, "dur": 200, "args": {"stream": 7}},
            ],
        }
        t1 = {
            "baseTimeNanoseconds": base,
            "distributedInfo": {"rank": 1},
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "ts": 0, "dur": 500, "args": {"stream": 7}},
                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_SendRecv", "ts": 1300, "dur": 300, "args": {"stream": 7}},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p0, p1 = Path(td) / "r0.json", Path(td) / "r1.json"
            p0.write_text(json.dumps(t0))
            p1.write_text(json.dumps(t1))
            inst = load_chrome_traces([p0, p1])
            self.assertTrue(inst.flags.get("partial_collective_matching"))
            self.assertEqual(inst.flags["unmatched_collective_ops"], {"AllReduce": {0: 2, 1: 1}})
            self.assertEqual(inst.metadata["matched_collective_counts"], {"SendRecv": 1})
            self.assertEqual(inst.flags.get("clock_residual_clips"), 1)
            for nid in inst.collectives["nccl:SendRecv:0"]:
                n = inst.nodes[nid]
                self.assertGreaterEqual(n.comm_body_us, 0.0)
                self.assertGreaterEqual(n.barrier_wait_us, 0.0)
                self.assertAlmostEqual(n.barrier_wait_us + n.comm_body_us, n.duration_us, places=6)

    def test_load_chrome_traces_duplicate_rank_raises(self):
        t = {
            "baseTimeNanoseconds": 1790857026000000000,
            "distributedInfo": {"rank": 0},
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "nvjet_sm90_gemm", "ts": 0, "dur": 100, "args": {"stream": 7}},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p0, p1 = Path(td) / "a.json", Path(td) / "b.json"
            p0.write_text(json.dumps(t))
            p1.write_text(json.dumps(t))
            with self.assertRaises(ValueError):
                load_chrome_traces([p0, p1])

    def test_load_chrome_traces_multi_pg_orthogonal_and_different_order(self):
        # 4 ranks: TP subgroups [0, 1] and [2, 3], orthogonal DP subgroups [0, 2] and [1, 3].
        # Subgroup [0, 1] runs AllReduce before AllGather; subgroup [2, 3] runs AllGather before AllReduce.
        # Also tests falsy External id == 0 on rank 0/1!
        base = 1790857026000000000

        def _rpc(ext_id, pg_name, pg_desc, ranks_list, coll_name, ts):
            return {
                "ph": "X",
                "cat": "cpu_op",
                "name": "record_param_comms",
                "ts": ts,
                "dur": 50,
                "args": {
                    "External id": ext_id,
                    "Process Group Name": pg_name,
                    "Process Group Description": pg_desc,
                    "Process Group Ranks": str(ranks_list),
                    "Group size": len(ranks_list),
                    "Collective name": coll_name,
                },
            }

        def _k(name, ts, dur, ext_id, dev):
            return {
                "ph": "X",
                "cat": "kernel",
                "name": name,
                "ts": ts,
                "dur": dur,
                "args": {"stream": 7, "device": dev, "External id": ext_id},
            }

        traces = {
            0: [
                _rpc(0, "tp01", "TP", [0, 1], "allreduce", 0),
                _k("ncclDevKernel_AllReduce_Sum_bf16", 100, 500, 0, 0),  # arrives 100, ends 600 -> wait=200 vs r1@300
                _rpc(1, "tp01", "TP", [0, 1], "_allgather_base", 700),
                _k("ncclDevKernel_AllGather_RING_LL", 700, 200, 1, 0),
                _rpc(2, "dp02", "DP", [0, 2], "allreduce", 1000),
                _k("ncclDevKernel_AllReduce_Sum_bf16", 1000, 400, 2, 0),  # arrives 1000 vs r2@1100 -> wait=100
            ],
            1: [
                _rpc(0, "tp01", "TP", [0, 1], "allreduce", 250),
                _k("ncclDevKernel_AllReduce_Sum_bf16", 300, 300, 0, 1),  # rho_K = 300, body = 300
                _rpc(1, "tp01", "TP", [0, 1], "_allgather_base", 700),
                _k("ncclDevKernel_AllGather_RING_LL", 700, 200, 1, 1),
                _rpc(2, "dp13", "DP", [1, 3], "allreduce", 1200),
                _k("ncclDevKernel_AllReduce_Sum_bf16", 1200, 300, 2, 1),
            ],
            2: [
                # Reversed order: AllGather BEFORE AllReduce on TP [2, 3], shifted later in wall time.
                _rpc(10, "tp23", "TP", [2, 3], "_allgather_base", 50),
                _k("ncclDevKernel_AllGather_RING_LL", 50, 200, 10, 2),
                _rpc(11, "tp23", "TP", [2, 3], "allreduce", 400),
                _k("ncclDevKernel_AllReduce_Sum_bf16", 400, 250, 11, 2),
                _rpc(12, "dp02", "DP", [0, 2], "allreduce", 1050),
                _k("ncclDevKernel_AllReduce_Sum_bf16", 1100, 300, 12, 2),  # rho_K = 1100, body = 300
            ],
            3: [
                _rpc(10, "tp23", "TP", [2, 3], "_allgather_base", 50),
                _k("ncclDevKernel_AllGather_RING_LL", 50, 200, 10, 3),
                _rpc(11, "tp23", "TP", [2, 3], "allreduce", 400),
                _k("ncclDevKernel_AllReduce_Sum_bf16", 450, 200, 11, 3),  # rho_K = 450, r2 wait = 50
                _rpc(12, "dp13", "DP", [1, 3], "allreduce", 1200),
                _k("ncclDevKernel_AllReduce_Sum_bf16", 1200, 300, 12, 3),
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for r, evts in traces.items():
                p = Path(td) / f"rank-{r}.json"
                p.write_text(json.dumps({"baseTimeNanoseconds": base, "distributedInfo": {"rank": r}, "traceEvents": evts}))
                paths.append(p)
            inst = load_chrome_traces(paths)
            self.assertEqual(inst.metadata["pg_matching_mode"], "process_group")
            self.assertFalse(inst.flags.get("partial_collective_matching", False))
            # TP [0,1] AllReduce paired ONLY with ranks 0 and 1 (never 2/3!), with exact wait=200us on rank 0
            tp01_ar = inst.collectives["nccl:TP[0,1]:AllReduce:0"]
            self.assertEqual(sorted(inst.nodes[nid].rank for nid in tp01_ar), [0, 1])
            r0_tp_ar = next(inst.nodes[nid] for nid in tp01_ar if inst.nodes[nid].rank == 0)
            self.assertAlmostEqual(r0_tp_ar.barrier_wait_us, 200.0, places=3)
            self.assertAlmostEqual(r0_tp_ar.comm_body_us, 300.0, places=3)
            # DP [0,2] AllReduce paired ONLY with ranks 0 and 2, with wait=100us on rank 0
            dp02_ar = inst.collectives["nccl:DP[0,2]:AllReduce:0"]
            self.assertEqual(sorted(inst.nodes[nid].rank for nid in dp02_ar), [0, 2])
            r0_dp_ar = next(inst.nodes[nid] for nid in dp02_ar if inst.nodes[nid].rank == 0)
            self.assertAlmostEqual(r0_dp_ar.barrier_wait_us, 100.0, places=3)
            # TP [2,3] AllReduce paired ONLY with ranks 2 and 3, with wait=50us on rank 2
            tp23_ar = inst.collectives["nccl:TP[2,3]:AllReduce:0"]
            self.assertEqual(sorted(inst.nodes[nid].rank for nid in tp23_ar), [2, 3])
            r2_tp_ar = next(inst.nodes[nid] for nid in tp23_ar if inst.nodes[nid].rank == 2)
            self.assertAlmostEqual(r2_tp_ar.barrier_wait_us, 50.0, places=3)
            ov = observe(inst)["comm_overlap"]
            self.assertIn("TP[0,1]", ov["comm_by_pg"])
            self.assertIn("DP[0,2]", ov["comm_by_pg"])

    def test_load_chrome_traces_same_ranks_distinct_pg_domains(self):
        # Ranks [0, 1] share BOTH CP and EP groups; they must stay separated even when both use SendRecv.
        base = 1790857026000000000
        def _trace(r, cp_ts, ep_ts):
            return {
                "baseTimeNanoseconds": base,
                "distributedInfo": {"rank": r},
                "traceEvents": [
                    {"ph": "X", "cat": "cpu_op", "name": "record_param_comms", "ts": cp_ts, "dur": 10,
                     "args": {"External id": 1, "Process Group Name": "27", "Process Group Description": "CONTEXT_PARALLEL_GROUP",
                              "Process Group Ranks": "[0, 1]", "Group size": 2, "Collective name": "all_to_allv"}},
                    {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_SendRecv", "ts": cp_ts, "dur": 400,
                     "args": {"stream": 7, "device": r, "External id": 1}},
                    {"ph": "X", "cat": "cpu_op", "name": "record_param_comms", "ts": ep_ts, "dur": 10,
                     "args": {"External id": 2, "Process Group Name": "86", "Process Group Description": "EXPERT_MODEL_PARALLEL_GROUP",
                              "Process Group Ranks": "[0, 1]", "Group size": 2, "Collective name": "all_to_allv"}},
                    {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_SendRecv", "ts": ep_ts, "dur": 500,
                     "args": {"stream": 75, "device": r, "External id": 2}},
                ],
            }
        with tempfile.TemporaryDirectory() as td:
            p0, p1 = Path(td) / "rank-0.json", Path(td) / "rank-1.json"
            # Rank 0 submits CP then EP; Rank 1 submits EP slightly earlier on another stream.
            p0.write_text(json.dumps(_trace(0, 100, 600)))
            p1.write_text(json.dumps(_trace(1, 200, 600)))
            inst = load_chrome_traces([p0, p1])
            self.assertIn("nccl:CONTEXT_PARALLEL_GROUP[0,1]:SendRecv:0", inst.collectives)
            self.assertIn("nccl:EXPERT_MODEL_PARALLEL_GROUP[0,1]:SendRecv:0", inst.collectives)
            ov = observe(inst)["comm_overlap"]
            self.assertIn("CONTEXT_PARALLEL_GROUP[0,1]", ov["comm_by_pg"])
            self.assertIn("EXPERT_MODEL_PARALLEL_GROUP[0,1]", ov["comm_by_pg"])
            # CP has 100us wait on rank 0 (50us per rank); EP has 0us wait.
            self.assertAlmostEqual(ov["comm_by_pg"]["CONTEXT_PARALLEL_GROUP[0,1]"]["barrier_wait_per_rank_ms"], 0.05, places=3)
            self.assertAlmostEqual(ov["comm_by_pg"]["EXPERT_MODEL_PARALLEL_GROUP[0,1]"]["barrier_wait_per_rank_ms"], 0.0, places=3)

    def test_load_chrome_traces_incomplete_pg_and_mixed_unannotated_fail_closed(self):
        # Loaded only ranks 0 & 1, but PG claims members [0, 1, 2, 3] -> must fail closed (incomplete_pg_groups)
        # with 0 fake barrier wait. Also include one unannotated AllReduce -> must fail closed into unmatched_collective_ops.
        base = 1790857026000000000
        def _trace(r, ts_ar):
            return {
                "baseTimeNanoseconds": base,
                "distributedInfo": {"rank": r},
                "traceEvents": [
                    {"ph": "X", "cat": "cpu_op", "name": "record_param_comms", "ts": ts_ar, "dur": 10,
                     "args": {"External id": 5, "Process Group Name": "pg4", "Process Group Description": "WORLD4",
                              "Process Group Ranks": "[0, 1, 2, 3]", "Group size": 4, "Collective name": "allreduce"}},
                    {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce_Sum_bf16", "ts": ts_ar, "dur": 500,
                     "args": {"stream": 7, "device": r, "External id": 5}},
                    {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_Broadcast_RING_LL", "ts": 1000 + r * 200, "dur": 300,
                     "args": {"stream": 7, "device": r}},
                ],
            }
        with tempfile.TemporaryDirectory() as td:
            p0, p1 = Path(td) / "rank-0.json", Path(td) / "rank-1.json"
            p0.write_text(json.dumps(_trace(0, 100)))
            p1.write_text(json.dumps(_trace(1, 300)))
            inst = load_chrome_traces([p0, p1])
            self.assertEqual(inst.metadata["pg_matching_mode"], "process_group")
            self.assertTrue(inst.flags.get("partial_collective_matching"))
            self.assertIn("WORLD4[0,1,2,3]", inst.flags.get("incomplete_pg_groups", {}))
            self.assertEqual(inst.flags["incomplete_pg_groups"]["WORLD4[0,1,2,3]"]["missing_ranks"], [2, 3])
            self.assertIn("unannotated:Broadcast", inst.flags.get("unmatched_collective_ops", {}))
            ov = observe(inst)["comm_overlap"]
            # No fake rendezvous wait from incomplete 2/4 subset or unannotated kernel!
            self.assertAlmostEqual(ov["comm_by_kind"]["Comm"]["barrier_wait_per_rank_ms"], 0.0, places=3)

    def test_load_chrome_traces_pg_count_mismatch_isolated_per_group(self):
        # Subgroup TP[0,1] matches (1 AllReduce each); subgroup TP[2,3] mismatches (r2 has 2, r3 has 1).
        # TP[0,1] must still pair cleanly while TP[2,3] fails closed into unmatched_collective_ops.
        base = 1790857026000000000
        def _rpc(ext_id, ranks_list, ts):
            return {
                "ph": "X", "cat": "cpu_op", "name": "record_param_comms", "ts": ts, "dur": 10,
                "args": {"External id": ext_id, "Process Group Name": "tp", "Process Group Description": "TP",
                         "Process Group Ranks": str(ranks_list), "Group size": len(ranks_list), "Collective name": "allreduce"},
            }
        def _k(ts, dur, ext_id, dev):
            return {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce_Sum_bf16", "ts": ts, "dur": dur,
                    "args": {"stream": 7, "device": dev, "External id": ext_id}}
        traces = {
            0: [_rpc(1, [0, 1], 100), _k(100, 400, 1, 0)],
            1: [_rpc(1, [0, 1], 200), _k(200, 300, 1, 1)],
            2: [_rpc(2, [2, 3], 100), _k(100, 400, 2, 2), _rpc(3, [2, 3], 600), _k(600, 300, 3, 2)],
            3: [_rpc(2, [2, 3], 150), _k(150, 350, 2, 3)],
        }
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for r, evts in traces.items():
                p = Path(td) / f"rank-{r}.json"
                p.write_text(json.dumps({"baseTimeNanoseconds": base, "distributedInfo": {"rank": r}, "traceEvents": evts}))
                paths.append(p)
            inst = load_chrome_traces(paths)
            self.assertTrue(inst.flags.get("partial_collective_matching"))
            self.assertEqual(inst.metadata["matched_collective_counts"], {"TP[0,1]:AllReduce": 1})
            self.assertEqual(inst.flags["unmatched_collective_ops"], {"TP[2,3]:AllReduce": {2: 2, 3: 1}})
            self.assertIn("nccl:TP[0,1]:AllReduce:0", inst.collectives)
            self.assertNotIn("nccl:TP[2,3]:AllReduce:0", inst.collectives)

    def test_host_stall_innermost_cpu_op_attribution_and_thread_isolation(self):
        # Nested CPU ops on main launch thread (pid=1, tid=100):
        #   ProfilerStep#2 [0..30000] -> CheckpointFunction [1000..21000] -> aten::empty [1100..20900] -> cudaHostAlloc [1200..20800]
        # Interfering background DataLoader thread (pid=1, tid=999) has a shorter op [5000..6000] and a covering op [1000..21000].
        # GPU idle gap is [1000..21000] (20 ms) before kernel2 launched by tid=100.
        # Must attribute ONLY to innermost cudaHostAlloc on tid=100, with zero double-counting and sum <= gpu_idle_ms.
        trace = {
            "baseTimeNanoseconds": 1790857026000000000,
            "distributedInfo": {"rank": 0},
            "traceEvents": [
                {"ph": "X", "cat": "cpu_op", "name": "ProfilerStep#2", "ts": 0, "dur": 30000, "pid": 1, "tid": 100},
                {"ph": "X", "cat": "cpu_op", "name": "CheckpointFunction", "ts": 1000, "dur": 20000, "pid": 1, "tid": 100},
                {"ph": "X", "cat": "cpu_op", "name": "aten::empty", "ts": 1100, "dur": 19800, "pid": 1, "tid": 100},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaHostAlloc", "ts": 1200, "dur": 19600, "pid": 1, "tid": 100},
                # Interfering background thread ops that MUST NOT hijack attribution
                {"ph": "X", "cat": "cpu_op", "name": "dataloader::sleep", "ts": 1300, "dur": 19000, "pid": 1, "tid": 999},
                # Kernels + runtime launches on tid=100
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 0, "dur": 10, "pid": 1, "tid": 100, "args": {"correlation": 1}},
                {"ph": "X", "cat": "kernel", "name": "nvjet_gemm_1", "ts": 0, "dur": 1000, "args": {"stream": 7, "device": 0, "correlation": 1}},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 20990, "dur": 10, "pid": 1, "tid": 100, "args": {"correlation": 2}},
                {"ph": "X", "cat": "kernel", "name": "nvjet_gemm_2", "ts": 21000, "dur": 1000, "args": {"stream": 7, "device": 0, "correlation": 2}},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rank-0.json"
            p.write_text(json.dumps(trace))
            inst = load_chrome_trace(p, rank=0)
            hs = host_submission_stalls(inst)
            self.assertTrue(hs["applicable"])
            self.assertTrue(hs["has_cpu_op_attribution"])
            self.assertAlmostEqual(hs["gpu_idle_ms"], 20.0, places=2)
            self.assertAlmostEqual(hs["cpu_attributed_idle_ms"], 20.0, places=2)
            causes = hs["top_cpu_stall_causes"]
            self.assertEqual(len(causes), 1)
            self.assertEqual(causes[0]["op"], "cudaHostAlloc")
            self.assertAlmostEqual(causes[0]["stall_ms"], 20.0, places=2)
            self.assertLessEqual(sum(c["stall_ms"] for c in causes), hs["gpu_idle_ms"] + 1e-3)

    def test_host_stall_multi_gpu_scoping_and_window_clipping(self):
        # Single rank using 2 GPUs: GPU 0 has a 10ms gap [1000..11000] during aten::index_select;
        # GPU 1 runs continuously [0..12000]. GPU 1 activity MUST NOT hide GPU 0's idle gap,
        # and window_s=(0.005, 0.015) must clip GPU 0's gap to [5000..11000] = 6ms (and exclude out-of-window gaps).
        trace = {
            "baseTimeNanoseconds": 1790857026000000000,
            "distributedInfo": {"rank": 0},
            "traceEvents": [
                {"ph": "X", "cat": "cpu_op", "name": "aten::index_select", "ts": 1000, "dur": 10000, "pid": 1, "tid": 10},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 0, "dur": 10, "pid": 1, "tid": 10, "args": {"correlation": 1}},
                {"ph": "X", "cat": "kernel", "name": "k_gpu0_a", "ts": 0, "dur": 1000, "args": {"stream": 7, "device": 0, "correlation": 1}},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 10990, "dur": 10, "pid": 1, "tid": 10, "args": {"correlation": 2}},
                {"ph": "X", "cat": "kernel", "name": "k_gpu0_b", "ts": 11000, "dur": 1000, "args": {"stream": 7, "device": 0, "correlation": 2}},
                # Out-of-window second gap on GPU 0 [12000..32000]
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 31990, "dur": 10, "pid": 1, "tid": 10, "args": {"correlation": 3}},
                {"ph": "X", "cat": "kernel", "name": "k_gpu0_c", "ts": 32000, "dur": 1000, "args": {"stream": 7, "device": 0, "correlation": 3}},
                # GPU 1 continuous kernel [0..12000]
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 0, "dur": 10, "pid": 1, "tid": 11, "args": {"correlation": 4}},
                {"ph": "X", "cat": "kernel", "name": "k_gpu1_cont", "ts": 0, "dur": 12000, "args": {"stream": 8, "device": 1, "correlation": 4}},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rank-0.json"
            p.write_text(json.dumps(trace))
            inst = load_chrome_trace(p, rank=0)
            hs_full = host_submission_stalls(inst)
            # GPU 0 idle = 10ms + 20ms = 30ms; GPU 1 idle = 0ms -> total = 30ms (not hidden by GPU 1!)
            self.assertAlmostEqual(hs_full["gpu_idle_ms"], 30.0, places=2)
            # Window [0.000, 0.012] covers ONLY [0..12000] -> GPU 0 has 10ms gap, excluding the 20ms gap after 12ms
            hs_win = host_submission_stalls(inst, window_s=(0.0, 0.012))
            self.assertAlmostEqual(hs_win["gpu_idle_ms"], 10.0, places=2)
            self.assertEqual(hs_win["top_cpu_stall_causes"][0]["op"], "aten::index_select")
            self.assertAlmostEqual(hs_win["top_cpu_stall_causes"][0]["stall_ms"], 10.0, places=2)

    def test_compare_observations_and_cli_compare(self):
        from profiler_rsi.execution_graph import compare_observations
        from profiler_rsi.execution_graph.cli import main as eg_cli_main
        import io
        from contextlib import redirect_stdout

        base = 1790857026000000000
        def _write_trace(path: Path, gemm_dur: int, gap_dur: int):
            evts = [
                {"ph": "X", "cat": "cpu_op", "name": "aten::index_select", "ts": gemm_dur, "dur": gap_dur, "pid": 1, "tid": 10},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 0, "dur": 10, "pid": 1, "tid": 10, "args": {"correlation": 1}},
                {"ph": "X", "cat": "kernel", "name": "nvjet_gemm", "ts": 0, "dur": gemm_dur, "args": {"stream": 7, "device": 0, "correlation": 1}},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": gemm_dur + gap_dur - 10, "dur": 10, "pid": 1, "tid": 10, "args": {"correlation": 2}},
                {"ph": "X", "cat": "kernel", "name": "nvjet_gemm", "ts": gemm_dur + gap_dur, "dur": gemm_dur, "args": {"stream": 7, "device": 0, "correlation": 2}},
            ]
            path.write_text(json.dumps({"baseTimeNanoseconds": base, "distributedInfo": {"rank": 0}, "traceEvents": evts}))

        with tempfile.TemporaryDirectory() as td:
            p_base = Path(td) / "base.json"
            p_cand = Path(td) / "cand.json"
            _write_trace(p_base, gemm_dur=5000, gap_dur=10000)
            _write_trace(p_cand, gemm_dur=4000, gap_dur=2000)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = eg_cli_main(["compare", str(p_base), str(p_cand), "--json"])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertAlmostEqual(rep["metrics"]["step_span_ms"]["base"], 20.0, places=2)
            self.assertAlmostEqual(rep["metrics"]["step_span_ms"]["cand"], 10.0, places=2)
            self.assertAlmostEqual(rep["metrics"]["step_span_ms"]["delta"], -10.0, places=2)
            self.assertAlmostEqual(rep["metrics"]["gpu_idle_ms"]["delta"], -8.0, places=2)

            # Also verify human-readable text output and graceful handling of missing/optional dicts
            buf_txt = io.StringIO()
            with redirect_stdout(buf_txt):
                rc2 = eg_cli_main(["compare", str(p_base), str(p_cand)])
            self.assertEqual(rc2, 0)
            self.assertIn("[Execution Graph Compare]", buf_txt.getvalue())

            sparse_rep = compare_observations({"summary": {"step_span_ms": 100.0}}, {})
            self.assertIsNone(sparse_rep["metrics"]["step_span_ms"]["delta"])
            self.assertEqual(sparse_rep["comm_pg_deltas"], [])

    def test_dma_window_analysis_hol_attribution_edge_cases(self) -> None:
        topo = TopologySpec(world_size=1)

        # 1. @gate counterexample: same-stream compute [0, 1000] and side-stream bulk D2H [0, 1000]
        #    finish together; short D2H launched early (host_launch=200) starts immediately at 1000 -> 0 HoL.
        inst_co = ExecutionInstance(
            topology=topo,
            kernels=[
                KernelEvent(0, 0, "gemm", "GEMM", "7", 0.0, 1000.0, 1000.0, host_launch_us=0.0, device_id=0),
                KernelEvent(
                    1, 0, "Memcpy DtoH", "Memcpy_DtoH", "39", 0.0, 1000.0, 1000.0,
                    host_launch_us=0.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
                KernelEvent(
                    2, 0, "Memcpy DtoH (short)", "Memcpy_DtoH", "7", 1000.0, 1010.0, 10.0,
                    host_launch_us=200.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
            ],
        )
        rep_co = dma_window_analysis(inst_co)
        self.assertTrue(rep_co["applicable"])
        self.assertEqual(rep_co["hol_blocked_ms"], 0.0)
        self.assertEqual(rep_co["hol_blocked_count"], 0)
        self.assertEqual(rep_co["hol_unattributable_count"], 0)

        # 2. Same-stream NON-compute predecessor (H2D [0, 1200]) ending together with side bulk D2H -> 0 HoL.
        inst_noncomp = ExecutionInstance(
            topology=topo,
            kernels=[
                KernelEvent(0, 0, "gemm_anchor", "GEMM", "7", 0.0, 200.0, 200.0, host_launch_us=0.0, device_id=0),
                KernelEvent(
                    1, 0, "Memcpy HtoD", "Memcpy_HtoD", "7", 200.0, 1200.0, 1000.0,
                    host_launch_us=100.0, is_memcpy=True, memcpy_dir="HtoD", device_id=0,
                ),
                KernelEvent(
                    2, 0, "Memcpy DtoH", "Memcpy_DtoH", "39", 0.0, 1200.0, 1200.0,
                    host_launch_us=0.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
                KernelEvent(
                    3, 0, "Memcpy DtoH (short)", "Memcpy_DtoH", "7", 1200.0, 1210.0, 10.0,
                    host_launch_us=300.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
            ],
        )
        rep_nc = dma_window_analysis(inst_noncomp)
        self.assertEqual(rep_nc["hol_blocked_ms"], 0.0)

        # 3. True HoL with bridged single-FIFO chain (two bulk D2H chunks with 10us gap):
        #    compute [0, 2000], bulk1 [1000, 3000], bulk2 [3010, 5000], short D2H host_launch=1500 start=5005.
        #    ready_us = max(1500, 2000) = 2000; exact unbridged intersection = [2000,3000] + [3010,5000] = 2990us.
        inst_chain = ExecutionInstance(
            topology=topo,
            kernels=[
                KernelEvent(0, 0, "gemm", "GEMM", "7", 0.0, 2000.0, 2000.0, host_launch_us=0.0, device_id=0),
                KernelEvent(
                    1, 0, "bulk1", "Memcpy_DtoH", "39", 1000.0, 3000.0, 2000.0,
                    host_launch_us=900.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
                KernelEvent(
                    2, 0, "bulk2", "Memcpy_DtoH", "39", 3010.0, 5000.0, 1990.0,
                    host_launch_us=950.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
                KernelEvent(
                    3, 0, "short_d2h", "Memcpy_DtoH", "7", 5005.0, 5020.0, 15.0,
                    host_launch_us=1500.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
            ],
        )
        rep_chain = dma_window_analysis(inst_chain, handoff_tol_us=25.0)
        self.assertEqual(rep_chain["hol_blocked_count"], 1)
        self.assertAlmostEqual(rep_chain["hol_blocked_ms"], 2.990, places=3)
        self.assertLessEqual(rep_chain["hol_blocked_ms"], rep_chain["total_side_d2h_ms"])

        # 4. Late CPU launch (host_launch=3500 > prev_end=2000) -> only [3500, 5000] = 1.500ms.
        inst_late = ExecutionInstance(
            topology=topo,
            kernels=[
                KernelEvent(0, 0, "gemm", "GEMM", "7", 0.0, 2000.0, 2000.0, host_launch_us=0.0, device_id=0),
                KernelEvent(
                    1, 0, "bulk", "Memcpy_DtoH", "39", 1000.0, 5000.0, 4000.0,
                    host_launch_us=900.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
                KernelEvent(
                    2, 0, "short_d2h", "Memcpy_DtoH", "7", 5000.0, 5015.0, 15.0,
                    host_launch_us=3500.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
            ],
        )
        rep_late = dma_window_analysis(inst_late)
        self.assertEqual(rep_late["hol_blocked_count"], 1)
        self.assertAlmostEqual(rep_late["hol_blocked_ms"], 1.500, places=3)

        # 5. Dual-copy-engine concurrency: bulk [1000, 5000] still active past short D2H start=2000 -> 0 HoL.
        inst_dual = ExecutionInstance(
            topology=topo,
            kernels=[
                KernelEvent(0, 0, "gemm", "GEMM", "7", 0.0, 1200.0, 1200.0, host_launch_us=0.0, device_id=0),
                KernelEvent(
                    1, 0, "bulk", "Memcpy_DtoH", "39", 1000.0, 5000.0, 4000.0,
                    host_launch_us=900.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
                KernelEvent(
                    2, 0, "short_d2h", "Memcpy_DtoH", "7", 2000.0, 2020.0, 20.0,
                    host_launch_us=1200.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
            ],
        )
        rep_dual = dma_window_analysis(inst_dual, handoff_tol_us=25.0)
        self.assertEqual(rep_dual["hol_blocked_ms"], 0.0)
        self.assertEqual(rep_dual["hol_blocked_count"], 0)

        # 6. Non-adjacent bulk D2H ([1000, 3000], short starts at 3500 > 3000 + 25) -> 0 HoL.
        inst_nonadj = ExecutionInstance(
            topology=topo,
            kernels=[
                KernelEvent(0, 0, "gemm", "GEMM", "7", 0.0, 1500.0, 1500.0, host_launch_us=0.0, device_id=0),
                KernelEvent(
                    1, 0, "bulk", "Memcpy_DtoH", "39", 1000.0, 3000.0, 2000.0,
                    host_launch_us=900.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
                KernelEvent(
                    2, 0, "short_d2h", "Memcpy_DtoH", "7", 3500.0, 3520.0, 20.0,
                    host_launch_us=1500.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
            ],
        )
        rep_nonadj = dma_window_analysis(inst_nonadj, handoff_tol_us=25.0)
        self.assertEqual(rep_nonadj["hol_blocked_ms"], 0.0)

        # 7. Missing host_launch_us -> fail-closed (hol_unattributable_count=1, 0 HoL).
        inst_no_hl = ExecutionInstance(
            topology=topo,
            kernels=[
                KernelEvent(0, 0, "gemm", "GEMM", "7", 0.0, 1000.0, 1000.0, host_launch_us=0.0, device_id=0),
                KernelEvent(
                    1, 0, "bulk", "Memcpy_DtoH", "39", 1000.0, 4000.0, 3000.0,
                    host_launch_us=900.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
                KernelEvent(
                    2, 0, "short_d2h", "Memcpy_DtoH", "7", 4000.0, 4015.0, 15.0,
                    host_launch_us=None, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
            ],
        )
        rep_no_hl = dma_window_analysis(inst_no_hl)
        self.assertEqual(rep_no_hl["hol_blocked_ms"], 0.0)
        self.assertEqual(rep_no_hl["hol_unattributable_count"], 1)

    def test_dma_window_analysis_multigpu_bidir_and_windows(self) -> None:
        topo = TopologySpec(world_size=1)
        # Same rank 0 using device 0 and device 1:
        #   dev 0: compute [0, 20000] + idle gap [20000, 40000] + compute [40000, 60000];
        #          H2D [5000, 15000] (10ms) + D2H [10000, 18000] (8ms) -> bidir overlap = 5ms.
        #          D2H-free active compute on dev 0: [0, 10000] (10ms >= 8ms) & [40000, 60000] (20ms >= 8ms);
        #          idle gap [20000, 40000] MUST NOT appear as a D2H-free compute window!
        #   dev 1: H2D [10000, 18000] ONLY (no D2H on dev 1) -> MUST NOT cross-overlap with dev 0's D2H!
        #          Also short D2H on dev 1 [18000, 18010] with host_launch=12000 MUST NOT blame dev 0's bulk D2H!
        inst = ExecutionInstance(
            topology=topo,
            kernels=[
                # Device 0
                KernelEvent(0, 0, "gemm0a", "GEMM", "7", 0.0, 20000.0, 20000.0, host_launch_us=0.0, device_id=0),
                KernelEvent(1, 0, "gemm0b", "GEMM", "7", 40000.0, 60000.0, 20000.0, host_launch_us=39000.0, device_id=0),
                KernelEvent(
                    2, 0, "h2d_0", "Memcpy_HtoD", "40", 5000.0, 15000.0, 10000.0,
                    host_launch_us=4900.0, is_memcpy=True, memcpy_dir="HtoD", device_id=0,
                ),
                KernelEvent(
                    3, 0, "d2h_0", "Memcpy_DtoH", "41", 10000.0, 18000.0, 8000.0,
                    host_launch_us=9900.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0,
                ),
                # Device 1 (same rank 0!)
                KernelEvent(4, 0, "gemm1", "GEMM", "7", 0.0, 12000.0, 12000.0, host_launch_us=0.0, device_id=1),
                KernelEvent(
                    5, 0, "h2d_1", "Memcpy_HtoD", "40", 10000.0, 18000.0, 8000.0,
                    host_launch_us=9900.0, is_memcpy=True, memcpy_dir="HtoD", device_id=1,
                ),
                KernelEvent(
                    6, 0, "short_d2h_1", "Memcpy_DtoH", "7", 18000.0, 18010.0, 10.0,
                    host_launch_us=12000.0, is_memcpy=True, memcpy_dir="DtoH", device_id=1,
                ),
            ],
        )
        rep = dma_window_analysis(inst, min_window_ms=8.0)
        self.assertTrue(rep["applicable"])
        self.assertAlmostEqual(rep["bidir_dma_overlap_ms"], 5.0, places=3)
        self.assertLessEqual(rep["bidir_dma_overlap_ms"], min(rep["total_h2d_ms"], rep["total_d2h_ms"]))
        # Device 1 short D2H must NOT blame Device 0 bulk D2H
        self.assertEqual(rep["hol_blocked_ms"], 0.0)
        # Dev 0 D2H-free active compute windows: [0, 10ms] (10ms), [40ms, 60ms] (20ms); Dev 1: [0, 12ms] (12ms).
        # Idle gap [20ms, 40ms] is excluded.
        self.assertEqual(rep["d2h_free_window_count"], 3)
        self.assertAlmostEqual(rep["d2h_free_window_total_ms"], 42.0, places=3)

        # Window clipping: window_s=(0.012, 0.050) -> [12ms, 50ms]
        # Dev 0 H2D clipped to [12, 15]=3ms, D2H clipped to [12, 18]=6ms -> bidir=3ms;
        # Dev 0 active compute clipped to [12, 20] and [40, 50]; D2H-free = [18, 20] (2ms < 8) and [40, 50] (10ms >= 8).
        rep_win = dma_window_analysis(inst, min_window_ms=8.0, window_s=(0.012, 0.050))
        self.assertAlmostEqual(rep_win["bidir_dma_overlap_ms"], 3.0, places=3)
        self.assertEqual(rep_win["d2h_free_window_count"], 1)
        self.assertAlmostEqual(rep_win["d2h_free_window_total_ms"], 10.0, places=3)

        # Verify observe() & compare_observations() integration
        obs_full = observe(inst)
        self.assertIn("dma_window_analysis", obs_full)
        from profiler_rsi.execution_graph import compare_observations

        cmp_rep = compare_observations(obs_full, obs_full)
        self.assertEqual(cmp_rep["metrics"]["bidir_dma_overlap_ms"]["delta"], 0.0)
        self.assertEqual(cmp_rep["metrics"]["d2h_hol_blocked_ms"]["delta"], 0.0)

    def test_kernel_hotspot_summary_invariants_and_window_clipping(self) -> None:
        from profiler_rsi.execution_graph import compare_observations, kernel_hotspot_summary

        topo = TopologySpec(world_size=2)
        n_cp = OpNode("r0:op_cp", 0, "h0", 0, 0, 0, 0, "qsa_bwd", "QSA/Attn", start_us=0.0, end_us=10000.0, duration_us=10000.0)
        n_off = OpNode("r0:op_off", 0, "h0", 0, 0, 0, 0, "side_cpy", "Memcpy_DtoH", start_us=0.0, end_us=3000.0, duration_us=3000.0)
        n_r1 = OpNode("r1:op_cp", 1, "h0", 0, 0, 0, 0, "qsa_bwd", "QSA/Attn", start_us=0.0, end_us=6000.0, duration_us=6000.0)
        inst = ExecutionInstance(
            topology=topo,
            nodes={"r0:op_cp": n_cp, "r0:op_off": n_off, "r1:op_cp": n_r1},
            edges=[],
            kernels=[
                # Rank 0 on-CP: 2 calls of _gqa_bwd_dkv (4ms + 6ms = 10ms)
                KernelEvent(0, 0, "_gqa_bwd_dkv_fast", "QSA/Attn", "7", 0.0, 4000.0, 4000.0, op_node_id="r0:op_cp"),
                KernelEvent(1, 0, "_gqa_bwd_dkv_fast", "QSA/Attn", "7", 4000.0, 10000.0, 6000.0, op_node_id="r0:op_cp"),
                # Rank 1 off-CP (shorter path 6ms < 10ms): 1 call of _gqa_bwd_dkv (5ms) -> skew = 10/5 = 2.0
                KernelEvent(2, 1, "_gqa_bwd_dkv_fast", "QSA/Attn", "7", 0.0, 5000.0, 5000.0, op_node_id="r1:op_cp"),
                # Single-occurrence off-CP kernel (count==1 -> cv==0.0, rank_skew==1.0)
                KernelEvent(3, 0, "side_memcpy_d2h", "Memcpy_DtoH", "39", 1000.0, 4000.0, 3000.0, op_node_id="r0:op_off"),
                # Zero-duration kernel must be ignored
                KernelEvent(4, 0, "zero_dur_k", "Other", "7", 5000.0, 5000.0, 0.0, op_node_id="r0:op_cp"),
            ],
        )

        rep = kernel_hotspot_summary(inst, top_k=10)
        self.assertTrue(rep["applicable"])
        self.assertEqual(rep["unique_kernels"], 2)
        self.assertAlmostEqual(rep["total_kernel_ms"], 18.0, places=3)
        self.assertAlmostEqual(rep["total_on_critical_path_ms"], 10.0, places=3)

        by_name = {row["name"]: row for row in rep["hotspots"]}
        self.assertIn("_gqa_bwd_dkv_fast", by_name)
        self.assertIn("side_memcpy_d2h", by_name)
        self.assertNotIn("zero_dur_k", by_name)

        dkv = by_name["_gqa_bwd_dkv_fast"]
        self.assertEqual(dkv["count"], 3)
        self.assertAlmostEqual(dkv["total_ms"], 15.0, places=3)
        self.assertAlmostEqual(dkv["per_rank_ms"], 7.5, places=3)
        self.assertAlmostEqual(dkv["on_critical_path_ms"], 10.0, places=3)
        self.assertLessEqual(dkv["on_critical_path_ms"], dkv["total_ms"])
        self.assertAlmostEqual(dkv["rank_skew_ratio"], 2.0, places=4)
        self.assertGreater(dkv["cv"], 0.0)

        side = by_name["side_memcpy_d2h"]
        self.assertEqual(side["count"], 1)
        self.assertEqual(side["cv"], 0.0)
        self.assertEqual(side["rank_skew_ratio"], 1.0)
        self.assertEqual(side["on_critical_path_ms"], 0.0)

        # Sum conservation: pct sums to ~100%
        self.assertAlmostEqual(sum(r["pct_of_total_kernel_ms"] for r in rep["hotspots"]), 100.0, places=1)
        # top_k=1 keeps pct <= 100%
        rep_top1 = kernel_hotspot_summary(inst, top_k=1)
        self.assertEqual(len(rep_top1["hotspots"]), 1)
        self.assertLessEqual(rep_top1["hotspots"][0]["pct_of_total_kernel_ms"], 100.0)

        # window_s clipping: [2ms, 8ms] -> dkv r0=[2,4]+[4,8]=6ms, dkv r1=[2,5]=3ms, side=[2,4]=2ms -> total=11ms
        rep_win = kernel_hotspot_summary(inst, window_s=(0.002, 0.008))
        self.assertAlmostEqual(rep_win["total_kernel_ms"], 11.0, places=3)
        self.assertAlmostEqual(rep_win["total_on_critical_path_ms"], 6.0, places=3)

        # observe() + compare_observations() kernel_deltas integration
        obs_a = observe(inst)
        self.assertIn("kernel_hotspots", obs_a)
        cmp_rep = compare_observations(obs_a, obs_a)
        self.assertIn("kernel_deltas", cmp_rep)
        self.assertEqual(cmp_rep["kernel_deltas"][0]["delta_ms"], 0.0)

    def test_scale_kernel_pattern_concurrent_union_and_boundaries(self) -> None:
        import io
        from contextlib import redirect_stdout
        from profiler_rsi.execution_graph import cli as eg_cli
        from profiler_rsi.execution_graph import scale_kernel_pattern

        # Validation errors
        for bad_factor in (-0.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                scale_kernel_pattern("foo", bad_factor)  # type: ignore[arg-type]
        for bad_pat in ("", "[unclosed"):
            with self.assertRaises(ValueError):
                scale_kernel_pattern(bad_pat, 0.5)

        # Build a 2-rank DAG with:
        # - Critical path on rank 0: n0 (0..10ms, contains TWO overlapping matched kernels [0,4ms] & [2,6ms] -> union=6ms,
        #   plus 4ms unmatched) -> collective c0/c1 (r0 arrives 10ms, r1 arrives 4ms; rendezvous=10ms, body=2ms -> 12ms)
        # - Off-critical-path on rank 0: n_side (0..3ms, matched kernel [0,3ms])
        topo = TopologySpec(world_size=2)
        n0 = OpNode("r0:n0", 0, "h0", 0, 0, 0, 0, "qsa", "QSA/Attn", start_us=0.0, end_us=10000.0, duration_us=10000.0)
        n_side = OpNode("r0:side", 0, "h0", 0, 0, 0, 0, "side", "Other", start_us=0.0, end_us=3000.0, duration_us=3000.0)
        n1 = OpNode("r1:n0", 1, "h0", 0, 0, 0, 0, "qsa", "QSA/Attn", start_us=0.0, end_us=4000.0, duration_us=4000.0)
        c0 = OpNode(
            "r0:c0", 0, "h0", 0, 0, 0, 0, "allreduce", "Comm",
            comm_semantics=CommSemantics.STANDALONE_BARRIER, collective_id="col0",
            start_us=10000.0, end_us=12000.0, duration_us=2000.0,
            rendezvous_us=10000.0, barrier_wait_us=0.0, comm_body_us=2000.0,
        )
        c1 = OpNode(
            "r1:c0", 1, "h0", 0, 0, 0, 0, "allreduce", "Comm",
            comm_semantics=CommSemantics.STANDALONE_BARRIER, collective_id="col0",
            start_us=4000.0, end_us=12000.0, duration_us=8000.0,
            rendezvous_us=10000.0, barrier_wait_us=6000.0, comm_body_us=2000.0,
        )
        inst = ExecutionInstance(
            topology=topo,
            nodes={"r0:n0": n0, "r0:side": n_side, "r1:n0": n1, "r0:c0": c0, "r1:c0": c1},
            edges=[Edge("r0:n0", "r0:c0"), Edge("r1:n0", "r1:c0")],
            collectives={"col0": ["r0:c0", "r1:c0"]},
            kernels=[
                # Concurrent overlapping matched kernels inside r0:n0: [0,4ms] U [2,6ms] = 6ms (NOT 8ms!)
                KernelEvent(0, 0, "_gqa_bwd_dkv_superblk_fast_kernel", "QSA/Attn", "7", 0.0, 4000.0, 4000.0, op_node_id="r0:n0"),
                KernelEvent(1, 0, "_gqa_bwd_dkv_superblk_fast_kernel", "QSA/Attn", "8", 2000.0, 6000.0, 4000.0, op_node_id="r0:n0"),
                KernelEvent(2, 0, "_gqa_fwd_v2_kernel", "QSA/Attn", "7", 6000.0, 10000.0, 4000.0, op_node_id="r0:n0"),
                KernelEvent(3, 0, "side_only_kernel", "Other", "9", 0.0, 3000.0, 3000.0, op_node_id="r0:side"),
                KernelEvent(4, 1, "_gqa_bwd_dkv_superblk_fast_kernel", "QSA/Attn", "7", 0.0, 2000.0, 2000.0, op_node_id="r1:n0"),
                KernelEvent(5, 0, "ncclDevKernel_AllReduce", "Comm", "10", 10000.0, 12000.0, 2000.0, op_node_id="r0:c0", is_comm=True),
                KernelEvent(6, 1, "ncclDevKernel_AllReduce", "Comm", "10", 4000.0, 12000.0, 8000.0, op_node_id="r1:c0", is_comm=True),
            ],
        )

        # 1) Scale _gqa_bwd_dkv by 0.5 -> union 6ms becomes 3ms -> r0:n0 becomes 7ms (saves 3ms: 12ms -> 9ms)
        orig_dur_n0 = inst.nodes["r0:n0"].duration_us
        sim_fast = symmetric_experiment(inst, candidate_transform=scale_kernel_pattern("_gqa_bwd_dkv", 0.5))
        self.assertEqual(inst.nodes["r0:n0"].duration_us, orig_dur_n0)  # copy-on-write preserved
        self.assertAlmostEqual(sim_fast["saved_ms"], 3.0, places=3)

        # 2) Slowdown (factor=1.5) -> union 6ms becomes 9ms -> r0:n0 becomes 13ms (saves -3ms)
        sim_slow = symmetric_experiment(inst, candidate_transform=scale_kernel_pattern("_gqa_bwd_dkv", 1.5))
        self.assertAlmostEqual(sim_slow["saved_ms"], -3.0, places=3)

        # 3) Off-critical-path kernel -> 0.0ms gain
        sim_off = symmetric_experiment(inst, candidate_transform=scale_kernel_pattern("side_only_kernel", 0.0))
        self.assertAlmostEqual(sim_off["saved_ms"], 0.0, places=3)

        # 4) Standalone collective kernel -> only scales 2ms body (not 6ms barrier wait on r1) -> saves 1.0ms
        sim_comm = symmetric_experiment(inst, candidate_transform=scale_kernel_pattern("ncclDevKernel_AllReduce", 0.5))
        self.assertAlmostEqual(sim_comm["saved_ms"], 1.0, places=3)

        # 5) CLI --kernel-pattern + --factor end-to-end on synthetic Chrome trace
        trace_payload = {
            "baseTimeNanoseconds": 1_000_000_000_000,
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "_gqa_bwd_dkv_superblk_fast_kernel", "ts": 1000.0, "dur": 4000.0, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7}},
                {"ph": "X", "cat": "kernel", "name": "_gqa_fwd_v2_kernel", "ts": 5000.0, "dur": 2000.0, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7}},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "rank-0.json"
            tp.write_text(json.dumps(trace_payload), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = eg_cli.main(["simulate", str(tp), "--kernel-pattern", "_gqa_bwd_dkv", "--factor", "0.5", "--json"])
            self.assertEqual(rc, 0)
            out_json = json.loads(buf.getvalue())
            self.assertAlmostEqual(out_json["saved_ms"], 2.0, places=3)

    def test_kernel_hotspot_event_uniqueness_and_cross_rank_cp_attribution(self) -> None:
        from profiler_rsi.execution_graph import kernel_hotspot_summary

        # Cross-rank collective DAG: CP switches from rank 0 (pre=8ms) -> collective (2ms) -> rank 1 (post=6ms).
        # Rank 0 post (2ms) and Rank 1 pre (3ms) are off-CP, and an unlinked kernel (op_node_id=None) is off-CP.
        topo = TopologySpec(world_size=2)
        nodes = {
            "r0:pre": OpNode("r0:pre", 0, "h0", 0, 0, 0, 0, "pre", "QSA/Attn", start_us=0.0, end_us=8000.0, duration_us=8000.0),
            "r1:pre": OpNode("r1:pre", 1, "h0", 0, 0, 0, 0, "pre", "QSA/Attn", start_us=0.0, end_us=3000.0, duration_us=3000.0),
            "r0:col": OpNode(
                "r0:col", 0, "h0", 0, 0, 0, 0, "allreduce", "Comm",
                comm_semantics=CommSemantics.STANDALONE_BARRIER, collective_id="c0",
                start_us=8000.0, end_us=10000.0, duration_us=2000.0,
                rendezvous_us=8000.0, barrier_wait_us=0.0, comm_body_us=2000.0,
            ),
            "r1:col": OpNode(
                "r1:col", 1, "h0", 0, 0, 0, 0, "allreduce", "Comm",
                comm_semantics=CommSemantics.STANDALONE_BARRIER, collective_id="c0",
                start_us=3000.0, end_us=10000.0, duration_us=7000.0,
                rendezvous_us=8000.0, barrier_wait_us=5000.0, comm_body_us=2000.0,
            ),
            "r0:post": OpNode("r0:post", 0, "h0", 0, 0, 0, 0, "post", "GEMM/FP8", start_us=10000.0, end_us=12000.0, duration_us=2000.0),
            "r1:post": OpNode("r1:post", 1, "h0", 0, 0, 0, 0, "post", "GEMM/FP8", start_us=10000.0, end_us=16000.0, duration_us=6000.0),
        }
        edges = [
            Edge("r0:pre", "r0:col"),
            Edge("r1:pre", "r1:col"),
            Edge("r0:pre", "r1:col"),  # collective barrier dependency
            Edge("r0:col", "r0:post"),
            Edge("r1:col", "r1:post"),
        ]
        k_dup = KernelEvent(0, 0, "shared_qsa_k", "QSA/Attn", "7", 0.0, 8000.0, 8000.0, op_node_id="r0:pre")
        inst = ExecutionInstance(
            topology=topo,
            nodes=nodes,
            edges=edges,
            collectives={"c0": ["r0:col", "r1:col"]},
            kernels=[
                k_dup,
                # Exact duplicate (rank=0, kernel_id=0) must be deduplicated!
                KernelEvent(0, 0, "shared_qsa_k", "QSA/Attn", "7", 0.0, 8000.0, 8000.0, op_node_id="r0:pre"),
                KernelEvent(1, 1, "shared_qsa_k", "QSA/Attn", "7", 0.0, 3000.0, 3000.0, op_node_id="r1:pre"),
                KernelEvent(2, 0, "nccl_ar", "Comm", "10", 8000.0, 10000.0, 2000.0, op_node_id="r0:col", is_comm=True),
                KernelEvent(3, 1, "nccl_ar", "Comm", "10", 3000.0, 10000.0, 7000.0, op_node_id="r1:col", is_comm=True),
                KernelEvent(4, 0, "gemm_post", "GEMM/FP8", "7", 10000.0, 12000.0, 2000.0, op_node_id="r0:post"),
                KernelEvent(5, 1, "gemm_post", "GEMM/FP8", "7", 10000.0, 16000.0, 6000.0, op_node_id="r1:post"),
                # Unlinked kernel (op_node_id=None) must never be attributed to critical path
                KernelEvent(6, 0, "unlinked_k", "Other", "7", 12000.0, 13000.0, 1000.0, op_node_id=None),
            ],
        )

        rep = kernel_hotspot_summary(inst, top_k=10)
        self.assertTrue(rep["applicable"])
        by_name = {r["name"]: r for r in rep["hotspots"]}

        # Event uniqueness: shared_qsa_k must have count==2 (8ms + 3ms = 11ms), NOT 3 (19ms)!
        self.assertEqual(by_name["shared_qsa_k"]["count"], 2)
        self.assertAlmostEqual(by_name["shared_qsa_k"]["total_ms"], 11.0, places=3)
        self.assertAlmostEqual(by_name["shared_qsa_k"]["on_critical_path_ms"], 8.0, places=3)

        # Cross-rank CP attribution: gemm_post on rank 1 (6ms) is on CP; rank 0 (2ms) is off CP.
        self.assertAlmostEqual(by_name["gemm_post"]["total_ms"], 8.0, places=3)
        self.assertAlmostEqual(by_name["gemm_post"]["on_critical_path_ms"], 6.0, places=3)

        # Unlinked kernel has 0.0 on_critical_path_ms
        self.assertAlmostEqual(by_name["unlinked_k"]["on_critical_path_ms"], 0.0, places=3)

        # Conservation: sum(on_cp) == total_on_critical_path_ms <= total_kernel_ms
        sum_cp = sum(r["on_critical_path_ms"] for r in rep["hotspots"])
        self.assertAlmostEqual(sum_cp, rep["total_on_critical_path_ms"], places=3)
        self.assertLessEqual(rep["total_on_critical_path_ms"], rep["total_kernel_ms"])
        for r in rep["hotspots"]:
            self.assertGreaterEqual(r["on_critical_path_ms"], 0.0)
            self.assertLessEqual(r["on_critical_path_ms"], r["total_ms"])

    def test_sync_bubble_analysis_true_bubble_concurrent_masking_and_threads(self) -> None:
        from profiler_rsi.execution_graph import load_chrome_trace, sync_bubble_analysis

        # 1) End-to-end Chrome trace with true .item() cudaStreamSynchronize bubble + nested cpu_ops
        trace_true = {
            "baseTimeNanoseconds": 1_000_000_000_000,
            "traceEvents": [
                # Launch events on main thread (pid=100, tid=100)
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 100.0, "dur": 10.0, "pid": 100, "tid": 100, "args": {"correlation": 1}},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 1550.0, "dur": 10.0, "pid": 100, "tid": 100, "args": {"correlation": 2}},
                # Nested CPU ops enclosing the stream sync: outer CheckpointFunction -> aten::item -> innermost aten::_local_scalar_dense
                {"ph": "X", "cat": "cpu_op", "name": "CheckpointFunction", "ts": 50.0, "dur": 2600.0, "pid": 100, "tid": 100},
                {"ph": "X", "cat": "cpu_op", "name": "aten::item", "ts": 750.0, "dur": 400.0, "pid": 100, "tid": 100},
                {"ph": "X", "cat": "cpu_op", "name": "aten::_local_scalar_dense", "ts": 760.0, "dur": 360.0, "pid": 100, "tid": 100},
                # Blocking cudaStreamSynchronize spanning GPU drain (1000) into idle gap [1000, 1600]
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "ts": 800.0, "dur": 300.0, "pid": 100, "tid": 100, "args": {"correlation": 3}},
                # GPU kernels on stream 7, dev 0: [0, 1000] and [1600, 2600] -> idle gap [1000, 1600] = 600us
                {"ph": "X", "cat": "kernel", "name": "k_before", "ts": 0.0, "dur": 1000.0, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7, "correlation": 1}},
                {"ph": "X", "cat": "kernel", "name": "k_after", "ts": 1600.0, "dur": 1000.0, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7, "correlation": 2}},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "rank-0.json"
            tp.write_text(json.dumps(trace_true), encoding="utf-8")
            inst = load_chrome_trace(tp)
            rep = sync_bubble_analysis(inst, min_bubble_us=20.0)
            self.assertTrue(rep["applicable"])
            self.assertAlmostEqual(rep["gpu_idle_ms"], 0.600, places=3)
            self.assertAlmostEqual(rep["sync_bubble_ms"], 0.100, places=3)  # [1000, 1100]
            self.assertAlmostEqual(rep["sync_drain_bubble_ms"], 0.600, places=3)  # [1000, 1600]
            self.assertGreaterEqual(rep["sync_bubble_ms"], 0.0)
            self.assertLessEqual(rep["sync_bubble_ms"], rep["sync_drain_bubble_ms"])
            self.assertLessEqual(rep["sync_drain_bubble_ms"], rep["gpu_idle_ms"])
            # Innermost non-runtime cpu_op attribution without double-counting nested parents
            self.assertEqual(len(rep["by_cpu_op"]), 1)
            self.assertEqual(rep["by_cpu_op"][0]["op"], "aten::_local_scalar_dense")
            self.assertAlmostEqual(rep["by_cpu_op"][0]["bubble_ms"], 0.100, places=3)
            self.assertAlmostEqual(rep["by_cpu_op"][0]["drain_bubble_ms"], 0.600, places=3)
            self.assertLessEqual(sum(r["bubble_ms"] for r in rep["by_cpu_op"]), rep["sync_bubble_ms"] + 1e-6)

            # 2) Concurrent work on another stream of the same device masks the sync -> 0.0 ms bubble!
            trace_masked = json.loads(json.dumps(trace_true))
            trace_masked["traceEvents"].append(
                {"ph": "X", "cat": "kernel", "name": "k_side_concurrent", "ts": 900.0, "dur": 800.0, "pid": 0, "tid": 40, "args": {"device": 0, "stream": 40}}
            )
            tp2 = Path(td) / "rank-0-masked.json"
            tp2.write_text(json.dumps(trace_masked), encoding="utf-8")
            rep_masked = sync_bubble_analysis(load_chrome_trace(tp2), min_bubble_us=20.0)
            self.assertEqual(rep_masked["gpu_idle_ms"], 0.0)
            self.assertEqual(rep_masked["sync_bubble_ms"], 0.0)
            self.assertEqual(rep_masked["sync_drain_bubble_ms"], 0.0)

            # 3) Background thread sync (tid=999 != resuming kernel tid=100) must NOT blame main thread gap -> 0.0 ms!
            trace_bg = json.loads(json.dumps(trace_true))
            for ev in trace_bg["traceEvents"]:
                if ev["name"] == "cudaStreamSynchronize":
                    ev["tid"] = 999
            tp3 = Path(td) / "rank-0-bg.json"
            tp3.write_text(json.dumps(trace_bg), encoding="utf-8")
            rep_bg = sync_bubble_analysis(load_chrome_trace(tp3), min_bubble_us=20.0)
            self.assertAlmostEqual(rep_bg["gpu_idle_ms"], 0.600, places=3)
            self.assertEqual(rep_bg["sync_bubble_ms"], 0.0)
            self.assertEqual(rep_bg["sync_drain_bubble_ms"], 0.0)

    def test_sync_bubble_analysis_multigpu_isolation_fail_closed_and_window(self) -> None:
        from profiler_rsi.execution_graph import compare_observations, sync_bubble_analysis

        topo = TopologySpec(world_size=1)
        inst = ExecutionInstance(
            topology=topo,
            kernels=[
                # Device 0 on rank 0: idle gap [1000, 1500] = 500us
                KernelEvent(0, 0, "k0_a", "GEMM/FP8", "7", 0.0, 1000.0, 1000.0, host_launch_us=0.0, host_tid="1:1", device_id=0),
                KernelEvent(1, 0, "k0_b", "GEMM/FP8", "7", 1500.0, 2000.0, 500.0, host_launch_us=1450.0, host_tid="1:1", device_id=0),
                # Device 1 on rank 0: completely busy [0, 2000] (no idle gap!)
                KernelEvent(2, 0, "k1_busy", "GEMM/FP8", "8", 0.0, 2000.0, 2000.0, host_launch_us=0.0, host_tid="1:2", device_id=1),
            ],
            metadata={
                "rank_device_ids": {0: [0, 1]},
                "stream_sync_events_us": [
                    # Dev 0 sync overlapping [1000, 1200] -> direct=200us, drain=500us
                    {"rank": 0, "device_id": 0, "start_us": 900.0, "end_us": 1200.0, "dur_us": 300.0, "api": "cudaStreamSynchronize", "host_tid": "1:1"},
                    # Dev 1 sync overlapping dev 0's gap time, but dev 1 is busy -> must NOT blame dev 0!
                    {"rank": 0, "device_id": 1, "start_us": 950.0, "end_us": 1300.0, "dur_us": 350.0, "api": "cudaStreamSynchronize", "host_tid": "1:1"},
                    # Unresolved device_id on multi-GPU rank 0 -> must fail closed (0.0 ms, unresolved_count=1)
                    {"rank": 0, "device_id": None, "start_us": 1000.0, "end_us": 1400.0, "dur_us": 400.0, "api": "cudaEventSynchronize", "host_tid": "1:1"},
                ],
                "cpu_op_spans_by_rank": {
                    0: [
                        (850.0, 1250.0, "aten::item", "cpu_op", "1:1"),
                        (880.0, 1220.0, "aten::_local_scalar_dense", "cpu_op", "1:1"),
                    ]
                },
            },
        )
        rep = sync_bubble_analysis(inst, min_bubble_us=20.0)
        self.assertTrue(rep["applicable"])
        self.assertEqual(rep["unresolved_sync_bubble_count"], 1)
        self.assertAlmostEqual(rep["gpu_idle_ms"], 0.500, places=3)
        self.assertAlmostEqual(rep["sync_bubble_ms"], 0.200, places=3)
        self.assertAlmostEqual(rep["sync_drain_bubble_ms"], 0.500, places=3)
        self.assertEqual(rep["by_cpu_op"][0]["op"], "aten::_local_scalar_dense")

        # Window clipping: [500us, 1100us] -> gap clipped to [1000, 1100] = 100us, sync clipped to [900, 1100] -> 100us
        rep_win = sync_bubble_analysis(inst, window_s=(0.0005, 0.0011), min_bubble_us=20.0)
        self.assertAlmostEqual(rep_win["gpu_idle_ms"], 0.100, places=3)
        self.assertAlmostEqual(rep_win["sync_bubble_ms"], 0.100, places=3)
        self.assertAlmostEqual(rep_win["sync_drain_bubble_ms"], 0.100, places=3)

        # observe() + compare_observations() wiring
        obs = observe(inst)
        self.assertIn("sync_bubbles", obs)
        cmp_rep = compare_observations(obs, obs)
        self.assertEqual(cmp_rep["metrics"]["sync_bubble_ms"]["delta"], 0.0)
        self.assertEqual(cmp_rep["metrics"]["sync_drain_bubble_ms"]["delta"], 0.0)

    def test_cli_window_and_observe_window_wiring(self):
        # 1. Chrome trace: CLI --window forwards to observe() passes and records summary.window_s
        events = [
            {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 100.0, "dur": 5.0, "args": {"correlation": 1}},
            {"ph": "X", "cat": "kernel", "name": "gemm_a", "pid": 0, "tid": 7, "ts": 100.0, "dur": 900.0, "args": {"correlation": 1, "stream": 7, "device": 0}},
            {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": 1950.0, "dur": 5.0, "args": {"correlation": 2}},
            {"ph": "X", "cat": "kernel", "name": "gemm_b", "pid": 0, "tid": 7, "ts": 2000.0, "dur": 500.0, "args": {"correlation": 2, "stream": 7, "device": 0}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "rank-0.json"
            trace_path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = eg_cli.main(["analyze", str(trace_path), "--window", "0.0005", "0.0015", "--json"])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertEqual(rep["summary"]["window_s"], [0.0005, 0.0015])
            # gemm_a [0, 900] clipped to [500, 900] = 400us -> 0.400ms; gemm_b [1900, 2400] excluded
            self.assertAlmostEqual(rep["kernel_hotspots"]["total_kernel_ms"], 0.400, places=3)

            # compare with --window also succeeds cleanly
            buf_cmp = io.StringIO()
            with redirect_stdout(buf_cmp):
                rc_cmp = eg_cli.main(["compare", str(trace_path), str(trace_path), "--window", "0.0005", "0.0015", "--json"])
            self.assertEqual(rc_cmp, 0)
            cmp_rep = json.loads(buf_cmp.getvalue())
            self.assertEqual(cmp_rep["metrics"]["step_span_ms"]["delta"], 0.0)

        # 2. nsys SQLite: CLI --window applies at load time and does NOT double-clip in observe()
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "win.sqlite"
            con = sqlite3.connect(str(db_path))
            con.executescript(
                """
                CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                    start INTEGER, end INTEGER, streamId INTEGER,
                    shortName INTEGER, demangledName INTEGER, correlationId INTEGER, deviceId INTEGER
                );
                INSERT INTO StringIds VALUES (1, 'k_early'), (2, 'k_in_win');
                -- base = 1_000_000_000 ns (1.0s); window [1.0s, 2.0s] -> [2.0s, 3.0s] absolute
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                    (1000000000, 1100000000, 7, 1, 1, 1, 0),
                    (2200000000, 2400000000, 7, 2, 2, 2, 0);
                """
            )
            con.commit()
            con.close()

            buf_sq = io.StringIO()
            with redirect_stdout(buf_sq):
                rc_sq = eg_cli.main(["analyze", str(db_path), "--window", "1.0", "2.0", "--json"])
            self.assertEqual(rc_sq, 0)
            rep_sq = json.loads(buf_sq.getvalue())
            self.assertEqual(rep_sq["summary"]["window_s"], [1.0, 2.0])
            # k_in_win (200ms) was shifted to [0, 200ms] at load time; must NOT be double-clipped out!
            self.assertAlmostEqual(rep_sq["kernel_hotspots"]["total_kernel_ms"], 200.0, places=2)

    def test_timeline_buckets_and_per_rank_summary_invariants(self):
        """Concurrent streams on same GPU must stay strictly bounded in [0, 1] per bin."""
        from profiler_rsi.execution_graph import passes as mpasses

        with tempfile.TemporaryDirectory() as tmp:
            t0 = Path(tmp) / "rank-0.json"
            t0.write_text(
                json.dumps(
                    {
                        "baseTimeNanoseconds": 1_000_000_000,
                        "traceEvents": [
                            # Overlapping compute + H2D + D2H on [0, 1000us], then idle [1000, 2000us]
                            {"ph": "X", "cat": "kernel", "name": "nvjet_gemm", "ts": 1000.0, "dur": 1000.0, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7}},
                            {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 1000.0, "dur": 1000.0, "pid": 0, "tid": 8, "args": {"device": 0, "stream": 8}},
                            {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pinned)", "ts": 1000.0, "dur": 500.0, "pid": 0, "tid": 9, "args": {"device": 0, "stream": 9}},
                            {"ph": "X", "cat": "kernel", "name": "nvjet_gemm", "ts": 2500.0, "dur": 500.0, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7}},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            inst = load_chrome_trace(t0)
            tb = mpasses.timeline_buckets(inst, num_bins=20)
            self.assertTrue(tb["applicable"])
            self.assertEqual(tb["num_bins"], 20)
            self.assertAlmostEqual(tb["span_ms"], 2.0, places=3)
            for row in tb["global"]:
                self.assertEqual(len(row), 5)
                for val in row:
                    self.assertGreaterEqual(val, 0.0)
                    self.assertLessEqual(val, 1.0)
            # First bin is fully active (idle == 0), middle bin [1000, 1500us] is fully idle (idle == 1)
            self.assertAlmostEqual(tb["global"][0][4], 0.0, places=3)
            self.assertAlmostEqual(tb["global"][12][4], 1.0, places=3)

            prs = mpasses.per_rank_summary(inst)
            self.assertEqual(len(prs), 1)
            self.assertAlmostEqual(prs[0]["busy_ms"], 1.5, places=3)
            self.assertAlmostEqual(prs[0]["idle_ms"], 0.5, places=3)
            self.assertAlmostEqual(prs[0]["h2d_ms"], 1.0, places=3)
            self.assertAlmostEqual(prs[0]["d2h_ms"], 0.5, places=3)

    def test_diagnose_start_ms_and_linear_scaling(self):
        """diagnose() must emit relative start_ms and stay O(N) on long chains."""
        import time

        with tempfile.TemporaryDirectory() as tmp:
            ev_list = []
            for i in range(600):
                ev_list.append(
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": "nvjet_gemm",
                        "ts": 1000.0 + i * 200.0,
                        "dur": 100.0,
                        "pid": 0,
                        "tid": 7,
                        "args": {"device": 0, "stream": 7},
                    }
                )
            p0 = Path(tmp) / "rank-0.json"
            p1 = Path(tmp) / "rank-1.json"
            p0.write_text(json.dumps({"baseTimeNanoseconds": 1_000_000_000, "traceEvents": ev_list}), encoding="utf-8")
            # Inject a 5ms straggler slowdown on rank-1 at the last op
            ev1 = [dict(e) for e in ev_list]
            ev1[-1]["dur"] = 5100.0
            p1.write_text(json.dumps({"baseTimeNanoseconds": 1_000_000_000, "traceEvents": ev1}), encoding="utf-8")

            inst = load_chrome_traces([p0, p1], merge_gap_us=10.0)
            t0 = time.monotonic()
            diag = diagnose(inst, tau_ms=0.5, theta_ms=1.0)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 2.0)
            self.assertGreaterEqual(diag["root_cause_count"], 1)
            rc0 = diag["root_causes"][0]
            self.assertIn("start_ms", rc0)
            self.assertGreater(rc0["start_ms"], 0.0)

    def test_cache_report_html_and_compare_cli(self):
        """execution_graph report builds .execution_graph.json cache, honors A3 auto what-if policy, and renders HTML."""
        from profiler_rsi.execution_graph import cache as mcache

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "run_a"
            tdir.mkdir()
            r0 = tdir / "rank-0.json"
            r0.write_text(
                json.dumps(
                    {
                        "baseTimeNanoseconds": 1_000_000_000,
                        "traceEvents": [
                            {"ph": "X", "cat": "kernel", "name": "gqa_bwd_dkv_kernel", "ts": 1000.0, "dur": 4000.0, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7}},
                            {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pinned)", "ts": 5200.0, "dur": 1000.0, "pid": 0, "tid": 8, "args": {"device": 0, "stream": 8}},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            html_out = Path(tmp) / "single.html"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = eg_cli.main(["report", str(r0), "-o", str(html_out)])
            self.assertEqual(rc, 0)
            self.assertTrue(html_out.is_file())
            cache_file = mcache.default_cache_path(r0)
            self.assertTrue(cache_file.is_file())

            # Verify cache schema, stripped path_node_ids, and 1-rank auto what-if execution
            cached = mcache.load_cache(cache_file)
            self.assertEqual(cached["schema_version"], mcache.SCHEMA_VERSION)
            self.assertNotIn("path_node_ids", cached["observe"]["critical_path"])
            self.assertTrue(cached["what_if_meta"]["ran"])
            self.assertGreaterEqual(len(cached["what_if"]), 1)

            # Verify HTML embeds ExecutionGraphCharts, base.css tokens, and valid JSON payload
            html_text = html_out.read_text(encoding="utf-8")
            self.assertIn("window.ExecutionGraphCharts", html_text)
            self.assertIn("--surface:", html_text)
            self.assertIn("gqa_bwd_dkv_kernel", html_text)

            # Re-render directly from .execution_graph.json cache (fast path)
            html_from_cache = Path(tmp) / "from_cache.html"
            with redirect_stdout(io.StringIO()):
                rc2 = eg_cli.main(["report", str(cache_file), "-o", str(html_from_cache)])
            self.assertEqual(rc2, 0)
            self.assertTrue(html_from_cache.is_file())

            # Compare mode HTML report
            html_cmp = Path(tmp) / "compare.html"
            with redirect_stdout(io.StringIO()):
                rc3 = eg_cli.main(["report", "--compare", str(cache_file), str(cache_file), "-o", str(html_cmp)])
            self.assertEqual(rc3, 0)
            cmp_text = html_cmp.read_text(encoding="utf-8")
            self.assertIn("COMPARE", cmp_text)

            # Multi-rank auto what-if skips by default, and .execution_graph.json in dir is ignored by load_auto
            r1 = tdir / "rank-1.json"
            r1.write_text(r0.read_text(encoding="utf-8"), encoding="utf-8")
            html_multi = Path(tmp) / "multi.html"
            with redirect_stdout(io.StringIO()):
                rc4 = eg_cli.main(["report", str(tdir), "-o", str(html_multi)])
            self.assertEqual(rc4, 0)
            dir_cache = mcache.default_cache_path(tdir)
            self.assertTrue(dir_cache.is_file())
            mcached = mcache.load_cache(dir_cache)
            self.assertFalse(mcached["what_if_meta"]["ran"])
            # load_auto on tdir must ignore .execution_graph.json!
            inst_reload = eg_cli.load_auto(tdir)
            self.assertEqual(sorted({k.rank for k in inst_reload.kernels}), [0, 1])

    def test_perfetto_export_trace_overlay_and_merge_rank(self):
        """execution_graph export-trace emits 5 virtual overlay tracks and aligns --merge-rank raw events."""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "ranks"
            tdir.mkdir()
            for r, delay in ((0, 0.0), (1, 1500.0)):
                (tdir / f"rank-{r}.json").write_text(
                    json.dumps(
                        {
                            "baseTimeNanoseconds": 2_000_000_000,
                            "traceEvents": [
                                {"ph": "M", "pid": 0, "tid": 7, "name": "thread_name", "args": {"name": "stream 7"}},
                                {"ph": "X", "cat": "kernel", "name": "nvjet_gemm", "ts": 10000.0, "dur": 2000.0 + delay, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7}},
                                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce_RING_LL", "ts": 12000.0 + delay, "dur": 3000.0 - delay, "pid": 0, "tid": 8, "args": {"device": 0, "stream": 8}},
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
            overlay_gz = Path(tmp) / "overlay.json.gz"
            with redirect_stdout(io.StringIO()):
                rc = eg_cli.main(
                    [
                        "export-trace",
                        str(tdir),
                        "-o",
                        str(overlay_gz),
                        "--diagnose",
                        "--window",
                        "0.0",
                        "0.010",
                        "--merge-rank",
                        "0",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(overlay_gz.is_file())
            with gzip.open(overlay_gz, "rt", encoding="utf-8") as f:
                doc = json.load(f)
            evs = doc["traceEvents"]
            cats = {e.get("cat") for e in evs if e.get("ph") == "X"}
            self.assertIn("exec_graph.critical_path", cats)
            self.assertIn("exec_graph.comm_wait", cats)
            self.assertIn("exec_graph.comm_body", cats)
            self.assertIn("kernel", cats)  # merged raw rank-0 events!
            # Raw rank-0 gemm originally at ts=10000us must be shifted to ts=0.0us matching overlay!
            raw_gemms = [e for e in evs if e.get("cat") == "kernel" and e.get("name") == "nvjet_gemm"]
            self.assertEqual(len(raw_gemms), 1)
            self.assertAlmostEqual(raw_gemms[0]["ts"], 0.0, places=2)

    def test_view_execution_graph_api_and_chrome_cache_adapter(self):
        """cache.py & compare.py support Chrome/.execution_graph.json non-blockingly, and view.py serves Execution Graph APIs."""
        from profiler_rsi import cache as top_cache
        from profiler_rsi import compare as top_compare
        from profiler_rsi.execution_graph import cache as mcache

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tr = root / "rank-0.json"
            tr.write_text(
                json.dumps(
                    {
                        "baseTimeNanoseconds": 1_000_000_000,
                        "traceEvents": [
                            {"ph": "X", "cat": "kernel", "name": "gqa_bwd_dkv_kernel", "ts": 1000.0, "dur": 4000.0, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7}},
                            {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_SendRecv", "ts": 5500.0, "dur": 1500.0, "pid": 0, "tid": 8, "args": {"device": 0, "stream": 8}},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "title": "Qwen4 Test Ladder",
                        "baseline": "qwen4_base",
                        "strategies": [
                            {
                                "id": "qwen4_base",
                                "label": "Qwen4 Baseline",
                                "trace": "rank-0.json",
                                "config": {"model": "qwen4"},
                                "perf": {"mfu": 0.337},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # 1. Before .execution_graph.json cache exists, compare.library must NOT block or crash
            lib0 = top_compare.library(top_compare.load_manifest(manifest), root)
            self.assertEqual(len(lib0["strategies"]), 1)
            self.assertTrue(lib0["strategies"][0]["analysis"]["execution_graph_uncached"])
            self.assertFalse(lib0["strategies"][0]["has_execution_graph"])

            # 2. Build .execution_graph.json cache via top_cache.analyze_all and re-verify compare.library
            an = top_cache.analyze_all(tr)
            self.assertEqual(an["source_engine"], "execution_graph")
            self.assertTrue(mcache.default_cache_path(tr).is_file())
            lib1 = top_compare.library(top_compare.load_manifest(manifest), root)
            rec = lib1["strategies"][0]
            self.assertTrue(rec["has_execution_graph"])
            self.assertGreater(rec["analysis"]["launches"], 0)
            self.assertIn("budget", rec["analysis"])

            # 3. Verify Starlette view.py Execution Graph endpoints when view extras are installed
            try:
                from starlette.testclient import TestClient
                from profiler_rsi import view as rsi_view
            except ImportError:
                return

            app = rsi_view.build_app(root, "http://127.0.0.1:8351", "", manifest)
            client = TestClient(app)
            r_list = client.get("/api/execution-graph/list")
            self.assertEqual(r_list.status_code, 200)
            items = r_list.json()["items"]
            self.assertTrue(any(it["rel_path"] == "rank-0.json" and it["has_cache"] for it in items))

            r_data = client.get("/api/execution-graph/data", params={"path": "rank-0.json"})
            self.assertEqual(r_data.status_code, 200)
            d = r_data.json()
            self.assertEqual(d["status"], "ok")
            self.assertTrue(d["cached"])
            self.assertEqual(d["payload"]["schema_version"], mcache.SCHEMA_VERSION)

            r_cmp = client.get("/api/execution-graph/compare", params={"base": "rank-0.json", "cand": "rank-0.json"})
            self.assertEqual(r_cmp.status_code, 200)
            self.assertEqual(r_cmp.json()["payload"]["compare"]["metrics"]["step_span_ms"]["delta"], 0.0)

            r_rep = client.get("/api/execution-graph/report", params={"path": "rank-0.json"})
            self.assertEqual(r_rep.status_code, 200)
            self.assertIn("window.ExecutionGraphCharts", r_rep.text)

    def test_module_and_overlap_breakdown_exact_wall_conservation(self):
        """Wall-clock overlap partition must conserve 100% of span and attribute phases/modules."""
        from profiler_rsi.execution_graph import passes as mpasses

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rank-0.json"
            p.write_text(
                json.dumps(
                    {
                        "baseTimeNanoseconds": 1_000_000_000,
                        "traceEvents": [
                            # CPU scopes: Forward [0, 1000], Backward [1000, 2200], Optimizer [2200, 3000]
                            {"ph": "X", "cat": "cpu_op", "name": "CheckpointFunction", "ts": 1000.0, "dur": 1000.0, "pid": 1, "tid": 1},
                            {"ph": "X", "cat": "cpu_op", "name": "CheckpointFunctionBackward", "ts": 2000.0, "dur": 1200.0, "pid": 1, "tid": 1},
                            {"ph": "X", "cat": "user_annotation", "name": "Optimizer.step#Muon.step", "ts": 3200.0, "dur": 800.0, "pid": 1, "tid": 1},
                            # Launches
                            {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 1050.0, "dur": 10.0, "pid": 1, "tid": 1, "args": {"correlation": 1}},
                            {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 2050.0, "dur": 10.0, "pid": 1, "tid": 1, "args": {"correlation": 2}},
                            {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 2100.0, "dur": 10.0, "pid": 1, "tid": 1, "args": {"correlation": 3}},
                            {"ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpyAsync", "ts": 3300.0, "dur": 10.0, "pid": 1, "tid": 1, "args": {"correlation": 4}},
                            # GPU timeline [1000, 4000] = 3.0ms span:
                            # [1000, 2000] compute only (QSA fwd, 1.0ms)
                            # [2000, 2600] compute (0.6ms) overlapped with comm [2200, 3000] -> overlap=0.4ms, comm_exp=0.4ms
                            # [3000, 3500] idle (0.5ms)
                            # [3500, 4000] DMA D2H exposed (0.5ms, in Optimizer)
                            {"ph": "X", "cat": "kernel", "name": "_gqa_fwd_v2_kernel", "ts": 1000.0, "dur": 1000.0, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7, "correlation": 1}},
                            {"ph": "X", "cat": "kernel", "name": "_gqa_bwd_dkv_kernel", "ts": 2000.0, "dur": 600.0, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7, "correlation": 2}},
                            {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_SendRecv", "ts": 2200.0, "dur": 800.0, "pid": 0, "tid": 8, "args": {"device": 0, "stream": 8, "correlation": 3}},
                            {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pinned)", "ts": 3500.0, "dur": 500.0, "pid": 0, "tid": 9, "args": {"device": 0, "stream": 9, "correlation": 4}},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            inst = load_chrome_trace(p)
            mo = mpasses.module_and_overlap_breakdown(inst)
            self.assertTrue(mo["applicable"])
            wo = mo["wall_overlap"]
            self.assertAlmostEqual(wo["span_ms"], 3.0, places=3)
            self.assertAlmostEqual(wo["compute_only_ms"], 1.2, places=3)
            self.assertAlmostEqual(wo["compute_comm_overlap_ms"], 0.4, places=3)
            self.assertAlmostEqual(wo["comm_only_exposed_ms"], 0.4, places=3)
            self.assertAlmostEqual(wo["dma_only_exposed_ms"], 0.5, places=3)
            self.assertAlmostEqual(wo["gpu_idle_ms"], 0.5, places=3)
            self.assertAlmostEqual(wo["comm_overlap_ratio_pct"], 50.0, places=1)
            # Strict 100% wall-clock conservation check
            total_ms = (
                wo["compute_only_ms"]
                + wo["compute_comm_overlap_ms"]
                + wo["compute_dma_overlap_ms"]
                + wo["comm_only_exposed_ms"]
                + wo["dma_only_exposed_ms"]
                + wo["gpu_idle_ms"]
            )
            self.assertAlmostEqual(total_ms, wo["span_ms"], places=2)
            # Phase & module attribution
            phases = {r["phase"]: r for r in mo["phase_breakdown"]}
            self.assertAlmostEqual(phases["Forward"]["compute_ms"], 1.0, places=3)
            self.assertAlmostEqual(phases["Backward (incl. Recompute)"]["compute_ms"], 0.6, places=3)
            self.assertAlmostEqual(phases["Backward (incl. Recompute)"]["comm_ms"], 0.8, places=3)
            self.assertAlmostEqual(phases["Optimizer Step"]["dma_ms"], 0.5, places=3)

    def test_overlap_swimlane_multirank_barriers_and_states(self):
        """overlap_swimlane emits Compute/CommWait/CommBody/DMA lanes, overlap states, and barriers."""
        from profiler_rsi.execution_graph import passes as mpasses

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "swim"
            tdir.mkdir()
            # Rank 0 finishes compute at 2.0ms and enters AllReduce early (waits 1.5ms for Rank 1)
            # Rank 1 finishes compute at 3.5ms (straggler!) and both execute 1.0ms comm body [3.5, 4.5ms]
            for r, comp_dur, comm_start, comm_dur in (
                (0, 2000.0, 2000.0, 2500.0),
                (1, 3500.0, 3500.0, 1000.0),
            ):
                (tdir / f"rank-{r}.json").write_text(
                    json.dumps(
                        {
                            "baseTimeNanoseconds": 5_000_000_000,
                            "traceEvents": [
                                {"ph": "X", "cat": "kernel", "name": "_gqa_fwd_v2_kernel", "ts": 1000.0, "dur": comp_dur, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7}},
                                {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce_RING_LL", "ts": 1000.0 + comm_start, "dur": comm_dur, "pid": 0, "tid": 8, "args": {"device": 0, "stream": 8}},
                                {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pinned)", "ts": 1500.0, "dur": 1000.0, "pid": 0, "tid": 9, "args": {"device": 0, "stream": 9}},
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
            inst = load_chrome_traces([tdir / "rank-0.json", tdir / "rank-1.json"])
            sw = mpasses.overlap_swimlane(inst)
            self.assertTrue(sw["applicable"])
            self.assertEqual(sw["ranks"], [0, 1])
            self.assertAlmostEqual(sw["span_ms"], 4.5, places=2)
            # Rank 0 must have comm_wait (waiting on straggler rank 1) + comm_body + d2h + overlap
            r0 = sw["lanes"]["0"]
            self.assertGreaterEqual(len(r0["compute"]), 1)
            self.assertGreaterEqual(len(r0["comm_wait"]), 1)
            self.assertGreaterEqual(len(r0["comm_body"]), 1)
            self.assertGreaterEqual(len(r0["d2h"]), 1)
            self.assertGreaterEqual(len(r0["overlap"]), 1)
            # Cross-rank barrier must identify rank 1 as straggler at rendezvous ~3.5ms
            self.assertGreaterEqual(len(sw["barriers"]), 1)
            b0 = sw["barriers"][0]
            self.assertAlmostEqual(b0[0], 3.5, places=1)
            self.assertEqual(b0[5], 1)


if __name__ == "__main__":
    unittest.main()
