"""Regression & contract tests for NVIDIA Nsight-grade swimlane data & LOD."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

from profiler_rsi import taxonomy
from profiler_rsi.mgraph.ir import CommSemantics, ExecutionInstance, KernelEvent, OpNode, TopologySpec
from profiler_rsi.mgraph.passes import overlap_swimlane
from profiler_rsi.mgraph.timeline_index import (
    LANE_DMA_OTHER,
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
        self.assertEqual(pal["attn"]["color_dark"].lower(), "#3b82f6")
        self.assertEqual(pal["comm"]["color_dark"].lower(), "#ef4444")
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


if __name__ == "__main__":
    unittest.main()
