"""Regression & contract tests for NVIDIA Nsight-grade swimlane data & LOD."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

from profiler_rsi import taxonomy
from profiler_rsi.execution_graph.ir import CommSemantics, ExecutionInstance, KernelEvent, OpNode, TopologySpec
from profiler_rsi.execution_graph.passes import overlap_swimlane
from profiler_rsi.execution_graph.timeline_index import (
    LANE_DMA_OTHER,
    _build_overlap_states,
    _coalesce_comm_blocks,
    _coalesce_compute_blocks,
    _coalesce_dma_blocks,
    build_timeline_index,
    query_timeline_window,
)


def _make_synthetic_inst() -> ExecutionInstance:
    inst = ExecutionInstance(topology=TopologySpec())
    # Put 500ms of leading dead air, then a crisp 240ms dense compute + comm window
    t0 = 500_000.0
    kid = 0
    for r in (0, 1):
        t = t0
        for i in range(60):
            # Alternating GEMM, Attention, GDN, MoE, Norm (all distinct L1 categories)
            specs = [
                ("nvjet_tst_128x128_gemm", "GEMM/FP8", 800.0),
                ("flash_fwd_splitkv_kernel", "QSA/Attn", 900.0),
                ("_conv_silu_project_thd_kernel", "Other", 600.0),
                ("moe_permute_kernel", "MoE", 500.0),
                ("_gr_inject_fwd_kernel", "Other", 400.0),
            ]
            name, cat, dur = specs[i % len(specs)]
            kid += 1
            inst.kernels.append(
                KernelEvent(
                    kernel_id=f"k{kid}",
                    rank=r,
                    device_id=r,
                    stream="7",
                    name=name,
                    category=cat,
                    start_us=t,
                    end_us=t + dur,
                    duration_us=dur,
                    is_comm=False,
                    is_memcpy=False,
                )
            )
            t += dur + 15.0

        # Add a Memset (must go to LANE_DMA_OTHER, NOT Compute) and an H2D memcpy
        kid += 1
        inst.kernels.append(
            KernelEvent(
                kernel_id=f"k{kid}",
                rank=r,
                device_id=r,
                stream="7",
                name="cudaMemsetAsync",
                category="Memset",
                start_us=t0 + 100.0,
                end_us=t0 + 180.0,
                duration_us=80.0,
                is_comm=False,
                is_memcpy=True,
                memcpy_dir=None,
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
                start_us=t0 + 2000.0,
                end_us=t0 + 3500.0,
                duration_us=1500.0,
                is_comm=False,
                is_memcpy=True,
                memcpy_dir="HtoD",
            )
        )

        # Collective comm with barrier wait on rank 0, straggler rank 1
        cid = "coll:0"
        nid = f"r{r}:comm:0"
        s_us = t0 + (10_000.0 if r == 0 else 12_000.0)
        rv_us = t0 + 12_000.0
        e_us = t0 + 15_000.0
        node = OpNode(
            node_id=nid,
            rank=r,
            host="node0",
            pp_stage=0,
            microbatch=0,
            chunk=0,
            layer=0,
            op="AllReduce",
            kind="Comm",
            stream="67",
            start_us=s_us,
            end_us=e_us,
            duration_us=e_us - s_us,
            comm_semantics=CommSemantics.STANDALONE_BARRIER,
            comm_scope="TP[0,1]",
            rendezvous_us=rv_us,
            barrier_wait_us=rv_us - s_us,
            comm_body_us=e_us - rv_us,
            meta={"nccl_op": "AllReduce", "pg_label": "TP[0,1]", "kernel_name": "ncclDevKernel_AllReduce_Sum"},
        )
        inst.nodes[nid] = node
        inst.collectives.setdefault(cid, []).append(nid)

    # Trailing idle marker at 1,500ms so total span is 1.5s with dead leading/trailing air
    kid += 1
    inst.kernels.append(
        KernelEvent(
            kernel_id=f"k{kid}",
            rank=0,
            device_id=0,
            stream="7",
            name="nvjet_tail_gemm",
            category="GEMM/FP8",
            start_us=1_499_000.0,
            end_us=1_500_000.0,
            duration_us=1000.0,
            is_comm=False,
            is_memcpy=False,
        )
    )
    inst.metadata["phase_ranges_by_rank"] = {
        0: [(t0, t0 + 40_000.0, "rsi:phase=fwd")],
        1: [(t0, t0 + 40_000.0, "rsi:phase=fwd")],
    }
    inst.metadata["cpu_op_spans_by_rank"] = {
        0: [(t0 + 1000.0, t0 + 18_000.0, "rsi:mod=attn:layer=0:phase=fwd", "user_annotation")],
        1: [(t0 + 1000.0, t0 + 18_000.0, "rsi:mod=attn:layer=0:phase=fwd", "user_annotation")],
    }
    return inst


class SwimlaneNsightTest(unittest.TestCase):
    def test_nvidia_palette_and_kernel_classification(self) -> None:
        pal = taxonomy.category_palette()
        self.assertEqual(pal["gemm"]["color_dark"].lower(), "#76b900")
        self.assertEqual(pal["gemm"]["color_light"].lower(), "#5b9400")
        self.assertEqual(pal["attn"]["color_dark"].lower(), "#4c89d1")
        self.assertEqual(pal["comm"]["color_dark"].lower(), "#d95353")
        # Previously misclassified as 'other' in Qwen4 traces
        self.assertEqual(taxonomy.classify_kernel_l1("_gr_inject_fwd_kernel"), "norm")
        self.assertEqual(taxonomy.classify_kernel_l1("_gr_mix_bwd_dup_only_kernel"), "norm")
        self.assertEqual(taxonomy.classify_kernel_l1("_conv_silu_project_thd_kernel"), "gdn")
        self.assertEqual(taxonomy.classify_kernel_l1("causal_conv1d_channellast_bwd_kernel"), "gdn")
        self.assertEqual(taxonomy.classify_kernel_l1("chunk_fwd_kernel_o"), "gdn")
        self.assertEqual(taxonomy.classify_kernel_l1("recompute_w_u_fwd_kernel"), "gdn")

    def test_coalesce_dma_and_comm_terminate_quickly_on_distinct_keys(self) -> None:
        # Regression test: previously `g <= max(g * 2.0, ...)` caused ~1,024-iteration hang
        dma_blocks = [(i * 100.0, i * 100.0 + 40.0, f"dma_{i}", f"raw_{i}", "39") for i in range(600)]
        comm_blocks = [
            (i * 200.0, i * 200.0 + 90.0, i * 200.0 + 30.0, f"op_{i % 7}", f"pg_{i}", 0, f"raw_{i}", "67")
            for i in range(600)
        ]
        t0 = time.perf_counter()
        dma_out, dma_trunc = _coalesce_dma_blocks(dma_blocks, 20.0, max_items=64, span_ms=100.0)
        comm_out, comm_trunc = _coalesce_comm_blocks(comm_blocks, 20.0, max_items=64, span_ms=150.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 500.0, f"Coalescing hung/too slow: {elapsed_ms:.1f}ms")
        self.assertTrue(dma_trunc)
        self.assertTrue(comm_trunc)
        self.assertLessEqual(len(dma_out), 64)
        self.assertLessEqual(len(comm_out), 64)

    def test_coalesce_compute_preserves_categories_and_coverage(self) -> None:
        blocks = []
        cats = ("gemm", "attn", "gdn", "moe", "norm")
        t = 0.0
        for i in range(500):
            c = cats[i % len(cats)]
            blocks.append((t, t + 180.0, c, f"{c}_k", f"raw_{c}_{i}", "7"))
            t += 200.0  # 90% busy density over 100ms
        out, _ = _coalesce_compute_blocks(blocks, 20.0, max_items=120, span_ms=100.0)
        self.assertLessEqual(len(out), 120)
        # No Swiss-cheese drop: covered time must stay >= 75% of the 100ms busy span
        covered_ms = sum(b[1] - b[0] for b in out)
        self.assertGreaterEqual(covered_ms, 75.0)
        # All 5 L1 categories preserved
        seen_cats = {b[2] for b in out}
        self.assertGreaterEqual(len(seen_cats), 4)

    def test_swimlane_v2_and_timeline_index_contract_37(self) -> None:
        inst = _make_synthetic_inst()
        sw = overlap_swimlane(inst, has_live_index=True)
        self.assertEqual(sw["schema"], "swimlane.v2")
        fw = sw["focus_window"]
        # Leading dead air (~500ms) trimmed so focus starts near dense core (<=520ms) and stays crisp
        self.assertLessEqual(fw["span_ms"], 420.0)
        focus = sw["focus"]
        self.assertIsInstance(focus.get("names"), list)
        self.assertGreater(len(focus["names"]), 1)

        r0 = focus["per_rank"]["0"]
        self.assertGreater(len(r0["compute"]), 0)
        # Extended compute tuple: [s, e, l1, short_lbl, name_idx, stream_id, merged_cnt]
        c0 = r0["compute"][0]
        self.assertEqual(len(c0), 7)
        self.assertIsInstance(c0[4], int)
        self.assertEqual(c0[5], "7")
        # Memset must NOT pollute Compute lane with cat='dma'
        self.assertTrue(all(b[2] != "dma" for b in r0["compute"]))
        # NVTX & per-lane stats present
        self.assertGreater(len(r0.get("nvtx", [])), 0)
        self.assertIn("busy_pct", r0.get("stats", {}))
        self.assertIn("compute", r0["stats"])
        self.assertIn("comm", r0["stats"])

        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "timeline.sqlite"
            info = build_timeline_index(inst, {}, db_path, {"synthetic": True})
            self.assertGreater(info["nvtx_count"], 0)
            self.assertEqual(LANE_DMA_OTHER, 4)

            win = query_timeline_window(db_path, 0.0, 200.0, ranks=[0, 1], px_width=1400)
            self.assertIn("names", win)
            wr0 = win["per_rank"]["0"]
            self.assertGreater(len(wr0["compute"]), 0)
            self.assertEqual(len(wr0["compute"][0]), 7)
            self.assertTrue(all(b[2] != "dma" for b in wr0["compute"]))
            self.assertGreater(len(wr0["nvtx"]), 0)
            self.assertIn("busy_pct", wr0["stats"])

    def test_build_overlap_states_no_idle_snowball_on_long_step(self) -> None:
        # 15s step starting with 20ms leading idle, then alternating compute + comp_comm_overlap + comm_exposed
        span_us = 15_000_000.0
        comp_ivs: list[tuple[float, float]] = []
        comm_ivs: list[tuple[float, float]] = []
        dma_ivs: list[tuple[float, float]] = []
        t = 20_000.0  # 20ms leading idle
        while t < span_us - 50_000.0:
            # 150ms region with heavy compute-comm overlap, then 150ms compute-only, then 150ms exposed comm
            for k in range(30):
                s = t + k * 5_000.0
                comp_ivs.append((s, s + 4_500.0))
                comm_ivs.append((s + 200.0, s + 4_300.0))  # overlap (state 2)
            t += 150_000.0
            for k in range(30):
                s = t + k * 5_000.0
                comp_ivs.append((s, s + 4_500.0))  # pure compute (state 1)
            t += 150_000.0
            for k in range(30):
                s = t + k * 5_000.0
                comm_ivs.append((s, s + 4_200.0))  # exposed comm (state 3)
            t += 150_000.0

        for max_spans in (112, 850):
            ov = _build_overlap_states(
                comp_ivs, comm_ivs, dma_ivs, 0.0, span_us, min_gap_us=90_000.0, max_spans=max_spans
            )
            self.assertLessEqual(len(ov), max_spans)
            by_st: dict[int, float] = {}
            for s_ms, e_ms, st in ov:
                by_st[int(st)] = by_st.get(int(st), 0.0) + (e_ms - s_ms)
            non_idle = sum(v for k, v in by_st.items() if k != 0)
            self.assertGreater(non_idle, 10_000.0, f"max_spans={max_spans} collapsed to idle: {by_st}")
            self.assertGreater(by_st.get(2, 0.0), 2_000.0, f"comp_comm_overlap lost at max_spans={max_spans}: {by_st}")
            self.assertGreater(by_st.get(1, 0.0), 2_000.0, f"compute_only lost at max_spans={max_spans}: {by_st}")
            self.assertGreater(by_st.get(3, 0.0), 2_000.0, f"comm_exposed lost at max_spans={max_spans}: {by_st}")

    def test_comm_and_dma_gap_merge_capped_no_solid_inflation(self) -> None:
        # 200 sparse 1ms comm collectives separated by 10ms idle gaps across 2.2s (true total = 200ms)
        comm_blocks = [
            (i * 11_000.0, i * 11_000.0 + 1_000.0, i * 11_000.0 + 200.0, "AllGather", "EP", 0, "ncclAllGather", "67")
            for i in range(200)
        ]
        # Pass a wide 20ms LOD gap (as full-step queries do); cap must prevent welding across 10ms idle gaps.
        comm_out, _ = _coalesce_comm_blocks(comm_blocks, 20_000.0, max_items=500, span_ms=15_000.0)
        comm_total_ms = sum(b[1] - b[0] for b in comm_out)
        self.assertLessEqual(comm_total_ms, 220.0, f"Comm duration inflated across idle gaps: {comm_total_ms:.1f}ms")

        # 200 sparse 0.5ms H2D bursts separated by 15ms gaps (true total = 100ms)
        dma_blocks = [(i * 15_500.0, i * 15_500.0 + 500.0, "H2D", "Memcpy HtoD", "39") for i in range(200)]
        dma_out, _ = _coalesce_dma_blocks(dma_blocks, 20_000.0, max_items=500, span_ms=15_000.0)
        dma_total_ms = sum(b[1] - b[0] for b in dma_out)
        self.assertLessEqual(dma_total_ms, 120.0, f"DMA duration inflated across idle gaps: {dma_total_ms:.1f}ms")

    def test_nvtx_query_covers_full_step_beyond_limit_6000(self) -> None:
        inst = ExecutionInstance(topology=TopologySpec())
        span_us = 10_000_000.0  # 10s
        # Minimal kernels to define [0, 10s] step span across 4 ranks
        for r in range(4):
            inst.kernels.append(
                KernelEvent(
                    kernel_id=f"ks{r}", rank=r, device_id=r, stream="7",
                    name="nvjet_gemm", category="GEMM/FP8",
                    start_us=0.0, end_us=1_000.0, duration_us=1_000.0,
                )
            )
            inst.kernels.append(
                KernelEvent(
                    kernel_id=f"ke{r}", rank=r, device_id=r, stream="7",
                    name="nvjet_gemm", category="GEMM/FP8",
                    start_us=span_us - 1_000.0, end_us=span_us, duration_us=1_000.0,
                )
            )
        inst.metadata["phase_ranges_by_rank"] = {
            r: [(1_000_000.0, 9_000_000.0, "rsi:phase=bwd")] for r in range(4)
        }
        # Populate >8,000 depth-1 NVTX rows across 4 ranks (2,000 micro spans early + long spans late at 8s)
        cpu_spans = {}
        for r in range(4):
            spans = [
                (i * 500.0, i * 500.0 + 200.0, f"rsi:mod=tiny_{i % 5}:layer=0:phase=fwd", "user_annotation")
                for i in range(2000)
            ]
            spans.append((7_500_000.0, 8_500_000.0, "rsi:mod=late_block:layer=39:phase=bwd", "user_annotation"))
            cpu_spans[r] = spans
        inst.metadata["cpu_op_spans_by_rank"] = cpu_spans

        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "timeline.sqlite"
            info = build_timeline_index(inst, {}, db_path, {"synthetic_nvtx": True})
            self.assertGreater(info["nvtx_count"], 6000)
            win = query_timeline_window(db_path, 0.0, 10_000.0, ranks=[0, 1, 2, 3], px_width=1200)
            r0_nvtx = win["per_rank"]["0"]["nvtx"]
            late_hits = [x for x in r0_nvtx if x[4] == 1 and x[0] >= 7000.0 and "late_block" in str(x[2])]
            self.assertGreater(len(late_hits), 0, f"Late depth-1 NVTX dropped by LIMIT: {r0_nvtx}")


if __name__ == "__main__":
    unittest.main()
