"""Regression tests for Staff LLM Infra Audit P0 (P0-1..P0-5) & P1 (P1-1..P1-5) fixes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from profiler_rsi import agent_rsi, compare
from profiler_rsi.mgraph import cache as mgraph_cache
from profiler_rsi.mgraph import passes as mgraph_passes
from profiler_rsi.mgraph.ir import (
    CommSemantics,
    Edge,
    EdgeKind,
    ExecutionInstance,
    KernelEvent,
    OpNode,
    TopologySpec,
)


def _make_multirank_audit_inst() -> ExecutionInstance:
    """Build a 2-rank trace exercising P0-1..P0-5 and P1-1..P1-5 invariants."""
    inst = ExecutionInstance(topology=TopologySpec())
    # Step span = [0, 1000ms] (1,000,000 us)
    # Annotated Forward/Backward/Optimizer inside [200ms, 520ms] (span 320ms <= 420ms)
    # Plus a teardown Broadcast at 995ms (>98% of span) and a steady-state EP barrier at 360ms
    kid = 0
    for r in (0, 1):
        # Compute stream 7: 20 short GEMMs (20 * 1.5ms = 30ms cumulative) + 1 longer outlier kernel (5ms)
        # => top_kernel MUST be nvjet_gemm (30ms cumulative), NOT single_long_outlier (5ms)!
        t = 200_000.0
        for i in range(20):
            kid += 1
            nid = f"r{r}:gemm:{i}"
            dur = 3_000.0 if i < 19 else 4_500.0  # 61.5ms cumulative > 45ms teardown; peak instance on i=19
            ks = t
            ke = t + dur
            inst.nodes[nid] = OpNode(
                node_id=nid,
                rank=r,
                host="node0",
                pp_stage=0,
                microbatch=0,
                chunk=0,
                layer=0,
                op="nvjet_gemm",
                kind="Compute",
                stream="7",
                start_us=ks,
                end_us=ke,
                duration_us=dur,
            )
            inst.kernels.append(
                KernelEvent(
                    kernel_id=f"k{kid}",
                    rank=r,
                    device_id=r,
                    stream="7",
                    name="nvjet_tst_128x128_gemm",
                    category="GEMM/FP8",
                    start_us=ks,
                    end_us=ke,
                    duration_us=dur,
                    is_comm=False,
                    is_memcpy=False,
                    op_node_id=nid,
                    host_launch_us=ks - 50.0,
                    host_tid=f"1:{r}",
                )
            )
            t = ke + 500.0
            if i > 0:
                inst.edges.append(
                    Edge(
                        src=f"r{r}:gemm:{i - 1}",
                        dst=nid,
                        kind=EdgeKind.DATAFLOW,
                    )
                )

        # Single longer compute kernel (5ms) on stream 7 -> must NOT win top_kernel over 31ms GEMM
        kid += 1
        nid_out = f"r{r}:outlier:0"
        inst.nodes[nid_out] = OpNode(
            node_id=nid_out,
            rank=r,
            host="node0",
            pp_stage=0,
            microbatch=0,
            chunk=0,
            layer=0,
            op="long_single_kernel",
            kind="Compute",
            stream="7",
            start_us=260_000.0,
            end_us=265_000.0,
            duration_us=5_000.0,
        )
        inst.kernels.append(
            KernelEvent(
                kernel_id=f"k{kid}",
                rank=r,
                device_id=r,
                stream="7",
                name="long_single_kernel",
                category="Other",
                start_us=260_000.0,
                end_us=265_000.0,
                duration_us=5_000.0,
                is_comm=False,
                is_memcpy=False,
                op_node_id=nid_out,
                host_launch_us=259_950.0,
                host_tid=f"1:{r}",
            )
        )

        # Off-critical-path side compute kernel (overlaps with GEMM, no op_node on CP)
        kid += 1
        inst.kernels.append(
            KernelEvent(
                kernel_id=f"k{kid}",
                rank=r,
                device_id=r,
                stream="11",
                name="side_aux_off_cp_kernel",
                category="Elementwise",
                start_us=205_000.0,
                end_us=215_000.0,
                duration_us=10_000.0,
                is_comm=False,
                is_memcpy=False,
                op_node_id=None,
            )
        )

        # DMA Stream 39 (HtoD): overlaps partially with compute [200ms, 210ms] AND exposed [280ms, 300ms]
        kid += 1
        inst.kernels.append(
            KernelEvent(
                kernel_id=f"k{kid}",
                rank=r,
                device_id=r,
                stream="39",
                name="Memcpy HtoD (Pinned -> Device)",
                category="Memcpy_HtoD",
                start_us=200_000.0,
                end_us=210_000.0,
                duration_us=10_000.0,
                is_comm=False,
                is_memcpy=True,
                memcpy_dir="HtoD",
            )
        )
        kid += 1
        inst.kernels.append(
            KernelEvent(
                kernel_id=f"k{kid}",
                rank=r,
                device_id=r,
                stream="39",
                name="Memcpy HtoD (Pinned -> Device)",
                category="Memcpy_HtoD",
                start_us=280_000.0,
                end_us=300_000.0,
                duration_us=20_000.0,
                is_comm=False,
                is_memcpy=True,
                memcpy_dir="HtoD",
            )
        )

        # DMA Stream 43 (DtoH): overlaps with HtoD on [285ms, 300ms] and exposed [300ms, 315ms]
        kid += 1
        inst.kernels.append(
            KernelEvent(
                kernel_id=f"k{kid}",
                rank=r,
                device_id=r,
                stream="43",
                name="Memcpy DtoH (Device -> Pinned)",
                category="Memcpy_DtoH",
                start_us=285_000.0,
                end_us=315_000.0,
                duration_us=30_000.0,
                is_comm=False,
                is_memcpy=True,
                memcpy_dir="DtoH",
            )
        )

        # Steady-state collective barrier at t=360ms (EP[0,1]) with rank 1 straggler (wait=10ms)
        cid_ss = "coll:steady"
        nid_ss = f"r{r}:comm:steady"
        s_ss = 350_000.0 if r == 0 else 360_000.0
        rv_ss = 360_000.0
        e_ss = 370_000.0
        inst.nodes[nid_ss] = OpNode(
            node_id=nid_ss,
            rank=r,
            host="node0",
            pp_stage=0,
            microbatch=0,
            chunk=0,
            layer=0,
            op="AllToAll",
            kind="Comm",
            stream="67",
            start_us=s_ss,
            end_us=e_ss,
            duration_us=e_ss - s_ss,
            comm_semantics=CommSemantics.STANDALONE_BARRIER,
            comm_scope="EP[0,1]",
            rendezvous_us=rv_ss,
            barrier_wait_us=rv_ss - s_ss,
            comm_body_us=e_ss - rv_ss,
            meta={"nccl_op": "AllToAll", "pg_label": "EP[0,1]", "kernel_name": "ncclDevKernel_SendRecv"},
        )
        inst.collectives.setdefault(cid_ss, []).append(nid_ss)
        kid += 1
        inst.kernels.append(
            KernelEvent(
                kernel_id=f"k{kid}",
                rank=r,
                device_id=r,
                stream="67",
                name="ncclDevKernel_SendRecv",
                category="Comm",
                start_us=s_ss,
                end_us=e_ss,
                duration_us=e_ss - s_ss,
                is_comm=True,
                is_memcpy=False,
                op_node_id=nid_ss,
            )
        )

        # Step-end teardown artifact collective at t=995ms (>98% of 1000ms span) with HUGE 40ms wait!
        # Must be DEPRIORITIZED behind the steady-state barrier at 360ms for EP[0,1]
        cid_td = "coll:teardown"
        nid_td = f"r{r}:comm:teardown"
        s_td = 955_000.0 if r == 0 else 995_000.0
        rv_td = 995_000.0
        e_td = 1_000_000.0
        inst.nodes[nid_td] = OpNode(
            node_id=nid_td,
            rank=r,
            host="node0",
            pp_stage=0,
            microbatch=0,
            chunk=0,
            layer=0,
            op="Broadcast",
            kind="Comm",
            stream="67",
            start_us=s_td,
            end_us=e_td,
            duration_us=e_td - s_td,
            comm_semantics=CommSemantics.STANDALONE_BARRIER,
            comm_scope="EP[0,1]",
            rendezvous_us=rv_td,
            barrier_wait_us=rv_td - s_td,
            comm_body_us=e_td - rv_td,
            meta={"nccl_op": "Broadcast", "pg_label": "EP[0,1]", "kernel_name": "ncclDevKernel_Broadcast"},
        )
        inst.collectives.setdefault(cid_td, []).append(nid_td)
        kid += 1
        inst.kernels.append(
            KernelEvent(
                kernel_id=f"k{kid}",
                rank=r,
                device_id=r,
                stream="67",
                name="ncclDevKernel_Broadcast",
                category="Comm",
                start_us=s_td,
                end_us=e_td,
                duration_us=e_td - s_td,
                is_comm=True,
                is_memcpy=False,
                op_node_id=nid_td,
            )
        )

        # Leading anchor at t=0 so origin_us=0 and step span is 1000ms
        kid += 1
        inst.kernels.append(
            KernelEvent(
                kernel_id=f"k{kid}",
                rank=r,
                device_id=r,
                stream="7",
                name="init_stub_kernel",
                category="Other",
                start_us=0.0,
                end_us=100.0,
                duration_us=100.0,
                is_comm=False,
                is_memcpy=False,
            )
        )

        # Stream-sync & Device-sync runtime events to verify per-rank normalization
        inst.metadata.setdefault("stream_sync_events_us", []).append(
            {
                "rank": r,
                "device_id": r,
                "start_us": 315_000.0,
                "end_us": 330_000.0,
                "dur_us": 15_000.0,
                "api": "cudaStreamSynchronize",
                "host_tid": f"1:{r}",
            }
        )
        inst.metadata.setdefault("device_sync_events_us", []).append(
            {
                "rank": r,
                "device_id": r,
                "start_us": 450_000.0,
                "end_us": 460_000.0,
                "dur_us": 10_000.0,
                "api": "cudaDeviceSynchronize",
                "host_tid": f"1:{r}",
            }
        )

    inst.metadata["phase_ranges_by_rank"] = {
        0: [(200_000.0, 380_000.0, "rsi:phase=fwd"), (380_000.0, 500_000.0, "rsi:phase=bwd")],
        1: [(200_000.0, 380_000.0, "rsi:phase=fwd"), (380_000.0, 500_000.0, "rsi:phase=bwd")],
    }
    inst.metadata["cpu_op_spans_by_rank"] = {
        0: [(310_000.0, 335_000.0, "aten::copy_", "cpu_op", "1:0")],
        1: [(310_000.0, 335_000.0, "aten::copy_", "cpu_op", "1:1")],
    }
    return inst


class AuditP0P1RegressionTests(unittest.TestCase):
    def test_p0_4_module_invocation_via_dunder_main(self) -> None:
        env = dict(os.environ)
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        res = subprocess.run(
            [sys.executable, "-m", "profiler_rsi", "--help"],
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, f"python -m profiler_rsi failed: {res.stderr}")
        self.assertIn("brief", res.stdout)
        self.assertIn("query", res.stdout)
        self.assertIn("diff", res.stdout)

    def test_p0_1_p0_2_p0_5_p1_1_p1_4_passes_and_compat(self) -> None:
        inst = _make_multirank_audit_inst()
        obs = mgraph_passes.observe(inst)
        ac = mgraph_passes.build_analysis_compat(obs)
        ac_fb = mgraph_cache._fallback_build_analysis_compat(obs)

        # P0-1: compute_dma_overlap_ms preserved in analysis_compat + fallback & 100%-conserved Venn
        wo = obs["module_overlap"]["wall_overlap"]
        self.assertGreater(wo["compute_dma_overlap_ms"], 0.0)
        self.assertAlmostEqual(ac["compute_dma_overlap_ms"], wo["compute_dma_overlap_ms"], places=2)
        self.assertAlmostEqual(ac_fb["compute_dma_overlap_ms"], wo["compute_dma_overlap_ms"], places=2)

        # P0-2: phase_breakdown on_cp_ms NOT divided by n_ranks, and pct_of_step present (P1-1)
        phases = obs["module_overlap"]["phase_breakdown"]
        self.assertTrue(phases)
        for ph in phases:
            self.assertIn("pct_of_step", ph)
            self.assertIn("pct_of_gpu", ph)
        fwd = next((p for p in phases if "fwd" in p["phase"].lower() or "forward" in p["phase"].lower()), None)
        self.assertIsNotNone(fwd)
        cp_len = float(obs["critical_path"]["path_length_ms"])
        # At least one node in Forward is on CP; sum of phase on_cp_ms should be consistent with global CP (not halved)
        total_phase_cp = sum(float(p["on_cp_ms"]) for p in phases)
        if cp_len > 0:
            self.assertGreater(total_phase_cp, 0.0)
            # In our 2-rank trace, on_cp_ms accumulates kernels on CP without dividing by 2
            self.assertAlmostEqual(
                total_phase_cp,
                sum(
                    k.duration_us / 1e3
                    for k in inst.kernels
                    if k.op_node_id in set(obs["critical_path"]["path_node_ids"])
                ),
                places=2,
            )

        # P0-2: per-rank sync/stall/DMA fields & rank_count emitted alongside legacy keys
        for section, pr_key, raw_key in (
            ("sync_bubbles", "sync_drain_bubble_per_rank_ms", "sync_drain_bubble_ms"),
            ("device_sync_serialization", "total_device_sync_per_rank_ms", "total_device_sync_ms"),
            ("device_sync_serialization", "serialized_async_per_rank_ms", "serialized_async_ms"),
            ("dma_window_analysis", "hol_blocked_per_rank_ms", "hol_blocked_ms"),
            ("host_submission_stalls", "host_submission_stall_per_rank_ms", "host_submission_stall_ms"),
        ):
            sec = obs[section]
            self.assertIn("rank_count", sec, f"missing rank_count on {section}")
            self.assertIn(pr_key, sec, f"missing {pr_key} on {section}")
            self.assertIn(raw_key, sec, f"legacy {raw_key} removed on {section}")
            if sec.get("applicable") and sec["rank_count"] == 2:
                self.assertAlmostEqual(sec[pr_key], sec[raw_key] / 2.0, places=2)

        # P0-5: Stream top_kernel by max cumulative duration & DMA stream role="DMA"
        streams = {s["stream"]: s for s in obs["module_overlap"]["streams"]}
        self.assertEqual(streams["7"]["role"], "compute")
        self.assertEqual(streams["7"]["top_kernel"], "nvjet_tst_128x128_gemm")
        self.assertEqual(streams["39"]["role"], "DMA")
        self.assertEqual(streams["43"]["role"], "DMA")
        self.assertEqual(streams["67"]["role"], "COMM")

        # P0-4 + P1-1: EP[0,1] worst_barrier picks steady-state 360ms, NOT teardown 995ms
        ep_pg = obs["comm_overlap"]["comm_by_pg"]["EP[0,1]"]
        self.assertIn("worst_barrier", ep_pg)
        wb = ep_pg["worst_barrier"]
        self.assertAlmostEqual(wb["t_ms"], 360.0, places=1)
        self.assertEqual(wb["straggler_rank"], 1)
        self.assertEqual(wb["wait_ms"], 10.0)

        # P1-1: kernel_hotspots includes peak_start_ms / peak_end_ms / peak_rank
        hs = obs["kernel_hotspots"]["hotspots"]
        gemm_hs = next(h for h in hs if h["name"] == "nvjet_tst_128x128_gemm")
        self.assertIn("peak_start_ms", gemm_hs)
        self.assertIn("peak_end_ms", gemm_hs)
        self.assertIn("peak_rank", gemm_hs)
        self.assertAlmostEqual(gemm_hs["peak_end_ms"] - gemm_hs["peak_start_ms"], 4.5, places=2)

        # P1-4: overlap_swimlane focus_window prioritizes annotated Forward/Backward phases [200, 500]
        sw = obs["overlap_swimlane"]
        self.assertEqual(sw["focus_window"]["reason"], "annotated_phases")
        self.assertAlmostEqual(sw["focus_window"]["lo_ms"], 200.0, places=1)
        self.assertAlmostEqual(sw["focus_window"]["hi_ms"], 500.0, places=1)
        # Minimap top_barriers puts steady-state barrier ahead of teardown artifact
        mm_bs = sw["minimap"]["top_barriers"]
        self.assertTrue(mm_bs)
        self.assertAlmostEqual(mm_bs[0]["t_ms"], 360.0, places=1)

    def test_p0_1_p0_3_p1_5_compare_budget_and_conserved_waterfall(self) -> None:
        inst_a = _make_multirank_audit_inst()
        obs_a = mgraph_passes.observe(inst_a)
        ac_a = mgraph_passes.build_analysis_compat(obs_a)
        payload_a = {"schema_version": "rsi.v3", "observe": obs_a, "analysis_compat": ac_a, "source": {"trace_kind": "torch_chrome"}}

        # Construct candidate with lower compute + DMA
        inst_b = _make_multirank_audit_inst()
        for k in inst_b.kernels:
            if k.name == "nvjet_tst_128x128_gemm":
                k.duration_us *= 0.5
                k.end_us = k.start_us + k.duration_us
        obs_b = mgraph_passes.observe(inst_b)
        ac_b = mgraph_passes.build_analysis_compat(obs_b)
        payload_b = {"schema_version": "rsi.v3", "observe": obs_b, "analysis_compat": ac_b, "source": {"trace_kind": "torch_chrome"}}

        with tempfile.TemporaryDirectory() as td:
            p_a = Path(td) / "run_a" / ".rsi" / "summary.json"
            p_b = Path(td) / "run_b" / ".rsi" / "summary.json"
            p_a.parent.mkdir(parents=True)
            p_b.parent.mkdir(parents=True)
            p_a.write_text(json.dumps(payload_a))
            p_b.write_text(json.dumps(payload_b))

            cmp_out = compare.build_comparison(
                {
                    "strategies": [
                        {"id": "base", "label": "Base", "trace": "run_a"},
                        {"id": "cand", "label": "Cand", "trace": "run_b"},
                    ]
                },
                td,
                base_id="base",
                include_discovered=False,
            )

            # P0-1: budget sums to 100.0% ± 0.1% and includes overlap_dma
            for s in cmp_out["strategies"]:
                bud = s["analysis"]["budget"]
                self.assertIn("overlap_dma", bud)
                self.assertIn("overlap_comm", bud)
                self.assertAlmostEqual(sum(bud.values()), 100.0, delta=0.15)
                # P1-5: top_kernels forwards per_rank_ms
                self.assertTrue(s["analysis"]["top_kernels"])
                self.assertIn("per_rank_ms", s["analysis"]["top_kernels"][0])
                self.assertGreater(s["analysis"]["top_kernels"][0]["per_rank_ms"], 0.0)

            # P0-3: causal_waterfall strictly conserves delta_step_ms within <= 0.1ms
            wf = cmp_out["causal_waterfalls"]["cand"]
            wf_sum = (
                wf["delta_compute_ms"]
                + wf["delta_overlap_ms"]
                + wf["delta_exposed_comm_ms"]
                + wf["delta_dma_ms"]
                + wf["delta_idle_ms"]
            )
            self.assertAlmostEqual(wf_sum, wf["delta_step_ms"], delta=0.1)
            self.assertIn("delta_comm_wait_ms", wf)
            self.assertIn("delta_comm_body_ms", wf)

            # CLI diff also strictly conserves delta_step_ms
            diff_rep = agent_rsi.build_diff(str(p_a.parents[1]), payload_a, str(p_b.parents[1]), payload_b)
            dwf = diff_rep["causal_waterfall"]
            dwf_sum = (
                dwf["delta_compute_ms"]
                + dwf["delta_overlap_ms"]
                + dwf["delta_exposed_comm_ms"]
                + dwf["delta_dma_ms"]
                + dwf["delta_idle_ms"]
            )
            self.assertAlmostEqual(dwf_sum, diff_rep["verdict"]["delta_step_ms"], delta=0.1)
            diff_md = agent_rsi.format_diff_md(diff_rep)
            self.assertIn("Overlap:", diff_md)
            self.assertIn("Exposed Comm:", diff_md)
            self.assertIn("Comm Sub-Attribution", diff_md)

    def test_p0_3_p0_4_p1_2_agent_rsi_brief_physics_and_regex(self) -> None:
        # Clean regex stem must NOT mid-word chop _gqa_bwd_dkv_superblk_fast_kernel
        pat = agent_rsi._clean_op_regex("_gqa_bwd_dkv_superblk_fast_kernel<bf16, 128>(void*)")
        self.assertEqual(pat, "_gqa_bwd_dkv_superblk_fast_kernel")

        inst = _make_multirank_audit_inst()
        obs = mgraph_passes.observe(inst)
        # Inject an init/teardown host stall to verify low-confidence downgrade on >=50% idle
        obs["host_submission_stalls"]["top_cpu_stall_causes"] = [
            {"op": "ncclCommInitRankConfig", "cat": "cuda_runtime", "stall_ms": 1200.0, "stall_per_rank_ms": 600.0, "count": 2, "mean_ms": 600.0, "max_ms": 600.0}
        ]
        ac = mgraph_passes.build_analysis_compat(obs)
        payload = {"schema_version": "rsi.v3", "observe": obs, "analysis_compat": ac, "source": {"trace_kind": "torch_chrome"}}

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "run_x" / ".rsi" / "summary.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps(payload))

            brief = agent_rsi.build_brief(str(p.parents[1]), payload)
            # P1-2: calls_per_rank & mean_us in top_kernels
            self.assertTrue(brief["top_kernels"])
            for tk in brief["top_kernels"]:
                self.assertIn("calls_per_rank", tk)
                self.assertIn("mean_us", tk)

            # P0-4: off-CP kernel (side_aux_off_cp_kernel) MUST have what_if_2x_save_ms == 0.0
            off_cp = next((k for k in brief["top_kernels"] if "side_aux_off_cp_kernel" in k["raw_name"]), None)
            self.assertIsNotNone(off_cp)
            self.assertEqual(off_cp["cp_share"], 0.0)
            self.assertEqual(off_cp["what_if_2x_save_ms"], 0.0)

            # P0-4: exposed DMA uses kind="dma_exposed_offload", never "dma_hol_blocking" when HoL=0,
            # and combined current_ms/est_save_ms <= budget.exposed_dma_ms
            dma_opps = [o for o in brief["opportunities"] if o["id"].startswith("dma:exposed_")]
            self.assertTrue(dma_opps)
            for o in dma_opps:
                self.assertEqual(o["kind"], "dma_exposed_offload")
            self.assertLessEqual(
                sum(o["current_ms"] for o in dma_opps),
                brief["wall_clock_budget"]["exposed_dma_ms"] + 0.05,
            )
            self.assertLessEqual(
                sum(o["estimated_save_ms"] for o in dma_opps),
                brief["wall_clock_budget"]["exposed_dma_ms"] + 0.05,
            )

            # P0-4: init/teardown host stall downgraded to confidence="low"
            hs_opp = next((o for o in brief["opportunities"] if o["kind"] == "host_submission_stall"), None)
            self.assertIsNotNone(hs_opp)
            self.assertEqual(hs_opp["confidence"], "low")
            self.assertTrue(hs_opp["evidence"].get("init_teardown_margin"))

            # P0-4: compute kernel opp window points around peak instance (~238ms), NOT [0, 1000]
            comp_opp = next((o for o in brief["opportunities"] if o["kind"] == "compute_kernel"), None)
            self.assertIsNotNone(comp_opp, f"opportunities: {brief['opportunities']}")
            self.assertGreaterEqual(comp_opp["window_ms"][0], 100.0)
            self.assertLessEqual(comp_opp["window_ms"][1], 450.0)

            # P0-3 & P1-2: format_brief_md unambiguous comm line & Calls/rk / Avg µs columns
            md = agent_rsi.format_brief_md(brief)
            self.assertIn("| **Total Comm**:", md)
            self.assertIn("Calls/rk", md)
            self.assertIn("Avg µs", md)


if __name__ == "__main__":
    unittest.main()
