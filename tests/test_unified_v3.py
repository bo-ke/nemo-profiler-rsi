"""Comprehensive regression & contract tests for unified profiler_rsi v3 (Contracts A, B, C & Phase 3).

Runs under both pure stdlib ``/usr/bin/python3`` (zero external deps) and full ``.venv``
(including Starlette ``TestClient`` for ``view.py``).
"""

from __future__ import annotations

from contextlib import redirect_stdout
import gzip
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest

from profiler_rsi import cache as top_cache
from profiler_rsi import cli as top_cli
from profiler_rsi import compare as top_compare
from profiler_rsi import launch as rsi_launch
from profiler_rsi import paths as rsi_paths
from profiler_rsi import taxonomy
from profiler_rsi.execution_graph import (
    ExecutionInstance,
    KernelEvent,
    OpNode,
    TopologySpec,
    build_analysis_compat,
    build_timeline_index,
    load_auto,
    load_chrome_trace,
    load_event_tracker_jsonl,
    load_nsys_sqlite,
    load_nsys_sqlites,
    observe,
    overlap_swimlane,
    query_timeline_window,
)
from profiler_rsi.execution_graph import cache as eg_cache
from profiler_rsi.execution_graph import cli as eg_cli
from profiler_rsi.execution_graph import export_trace as eg_export
from profiler_rsi.execution_graph import report_html as eg_report
from profiler_rsi.execution_graph.tracker import StepTracker


def _create_nsys_sqlite(
    db_path: Path,
    *,
    base_ns: int = 1_000_000_000,
    wall_anchor_ns: int | None = None,
    rank: int = 0,
    extra_mlp_ns: int = 0,
    include_comm_nvtx: bool = True,
    include_syncs: bool = True,
) -> Path:
    """Create a realistic synthetic nsys SQLite database with CUPTI + NVTX rsi:* markers."""
    con = sqlite3.connect(str(db_path))
    con.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INT, end INT, deviceId INT, contextId INT, streamId INT,
            correlationId INT, demangledName INT, shortName INT
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
            start INT, end INT, deviceId INT, contextId INT, streamId INT,
            correlationId INT, copyKind INT
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (
            start INT, end INT, deviceId INT, contextId INT, streamId INT,
            correlationId INT
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
            correlationId INT, start INT, end INT, nameId INT, globalTid INT
        );
        CREATE TABLE NVTX_EVENTS (
            eventType INT, start INT, end INT, text TEXT, textId INT, globalTid INT
        );
        """
    )
    strings = [
        (1, "_gqa_fwd_v2_kernel"),
        (2, "nvjet_sm90_gemm_bf16"),
        (3, "ncclDevKernel_AllReduce_Sum_bf16"),
        (4, "cudaLaunchKernel"),
        (5, "cudaMemcpyAsync"),
        (6, "cudaStreamSynchronize"),
        (7, "cudaDeviceSynchronize"),
        (8, "fused_rms_norm_kernel"),
    ]
    con.executemany("INSERT INTO StringIds VALUES (?, ?)", strings)

    t0 = base_ns
    # Attention fwd: [0, 3ms]
    attn_s, attn_e = t0, t0 + 3_000_000
    # MLP GEMM: [3ms, 8ms + extra]
    mlp_s, mlp_e = attn_e, attn_e + 5_000_000 + extra_mlp_ns
    # Comm AllReduce: starts at mlp_e, ends at t0 + 14ms + max(0, extra) -> fixed end at t0 + 16ms if aligned
    comm_s = mlp_e
    comm_e = t0 + 16_000_000 if extra_mlp_ns <= 4_000_000 else mlp_e + 4_000_000
    # Norm + Memset: [comm_e + 1ms, comm_e + 2.5ms] (1ms gap for stream sync bubble)
    norm_s, norm_e = comm_e + 1_000_000, comm_e + 2_000_000
    memset_s, memset_e = norm_e, norm_e + 500_000
    # Async D2H on side stream 43 overlapping norm + extending 2ms past
    d2h_s, d2h_e = norm_s + 500_000, memset_e + 2_000_000

    con.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (attn_s, attn_e, rank, 10, 7, 101, 1, 1),
            (mlp_s, mlp_e, rank, 10, 7, 102, 2, 2),
            (comm_s, comm_e, rank, 10, 8, 103, 3, 3),
            (norm_s, norm_e, rank, 10, 7, 104, 8, 8),
        ],
    )
    con.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, ?, ?, ?)",
        (d2h_s, d2h_e, rank, 10, 43, 105, 2),  # copyKind=2 -> DtoH
    )
    con.execute(
        "INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (?, ?, ?, ?, ?, ?)",
        (memset_s, memset_e, rank, 10, 7, 106),
    )

    gtid = 9001 + rank
    rt_rows = [
        (101, attn_s - 50_000, attn_s - 10_000, 4, gtid),
        (102, mlp_s - 50_000, mlp_s - 10_000, 4, gtid),
        (103, comm_s - 50_000, comm_s - 10_000, 4, gtid),
        (104, norm_s - 50_000, norm_s - 10_000, 4, gtid),
        (105, d2h_s - 50_000, d2h_s - 10_000, 5, gtid),
    ]
    if include_syncs:
        # Stream sync during gap [comm_e, norm_s]
        rt_rows.append((201, comm_e + 100_000, norm_s - 100_000, 6, gtid))
        # Device sync serializing async D2H tail [memset_e, d2h_e]
        rt_rows.append((202, memset_e - 100_000, d2h_e, 7, gtid))
    con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)", rt_rows)

    nvtx_rows = [
        # Push/pop ranges (eventType=59)
        (59, attn_s - 100_000, comm_e, "rsi:phase=fwd:step=1", None, gtid),
        (59, norm_s - 100_000, d2h_e, "rsi:phase=opt:step=1", None, gtid),
        (59, attn_s - 80_000, attn_e, "rsi:mod=attn:layer=0", None, gtid),
        (59, mlp_s - 80_000, mlp_e, "rsi:mod=mlp:layer=0", None, gtid),
        (59, norm_s - 80_000, norm_e, "rsi:mod=norm:layer=0", None, gtid),
    ]
    if include_comm_nvtx:
        nvtx_rows.append(
            (59, comm_s - 80_000, comm_e, "rsi:comm:pg=TP:op=allreduce:ranks=0,1", None, gtid)
        )
    if wall_anchor_ns is not None:
        # eventType=34 (NVTX Mark)
        nvtx_rows.append(
            (34, t0, None, f"rsi:clock_anchor={wall_anchor_ns}:rank={rank}:edge=start:step=1", None, gtid)
        )
    con.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, ?, ?)", nvtx_rows)
    con.commit()
    con.close()
    return db_path


def _write_chrome_trace(path: Path, *, gemm_dur_us: float = 4000.0, comm_dur_us: float = 1500.0, gz: bool = True) -> Path:
    payload = {
        "baseTimeNanoseconds": 1_790_000_000_000_000_000,
        "distributedInfo": {"rank": 0, "world_size": 1},
        "traceEvents": [
            {"ph": "X", "cat": "cpu_op", "name": "CheckpointFunction", "ts": 1000.0, "dur": gemm_dur_us + 2000.0, "pid": 1, "tid": 10},
            {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 1000.0, "dur": 10.0, "pid": 1, "tid": 10, "args": {"correlation": 1}},
            {"ph": "X", "cat": "kernel", "name": "_gqa_fwd_v2_kernel", "ts": 1050.0, "dur": 2000.0, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7, "correlation": 1}},
            {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 3000.0, "dur": 10.0, "pid": 1, "tid": 10, "args": {"correlation": 2}},
            {"ph": "X", "cat": "kernel", "name": "nvjet_sm90_gemm_bf16", "ts": 3050.0, "dur": gemm_dur_us, "pid": 0, "tid": 7, "args": {"device": 0, "stream": 7, "correlation": 2}},
            {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 3050.0 + gemm_dur_us - 500.0, "dur": 10.0, "pid": 1, "tid": 10, "args": {"correlation": 3}},
            {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce_Sum_bf16", "ts": 3050.0 + gemm_dur_us - 400.0, "dur": comm_dur_us, "pid": 0, "tid": 8, "args": {"device": 0, "stream": 8, "correlation": 3}},
            {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pinned)", "ts": 3050.0 + gemm_dur_us + comm_dur_us + 200.0, "dur": 800.0, "pid": 0, "tid": 9, "args": {"device": 0, "stream": 9}},
        ],
    }
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(payload, f)
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestUnifiedV3Contracts(unittest.TestCase):
    def test_contract_a_taxonomy_categories_and_short_labels(self) -> None:
        keys = [c["key"] for c in taxonomy.L1_CATEGORIES]
        self.assertEqual(
            keys,
            ["attn", "comm", "gemm", "gdn", "moe", "norm", "elementwise", "dma", "other"],
        )
        for c in taxonomy.L1_CATEGORIES:
            self.assertTrue(c["color_light"].startswith("#"))
            self.assertTrue(c["color_dark"].startswith("#"))
            self.assertEqual(taxonomy.l1_to_zh(c["key"]), c["label_zh"])

        self.assertEqual(taxonomy.classify_kernel_l1("_gqa_bwd_dkv_superblk_fast_kernel"), "attn")
        self.assertEqual(taxonomy.classify_kernel_l1("ncclDevKernel_SendRecv", is_comm=True), "comm")
        self.assertEqual(taxonomy.classify_kernel_l1("nvjet_sm90_gemm_bf16"), "gemm")
        self.assertEqual(taxonomy.classify_kernel_l1("chunk_gated_delta_rule_fwd_h"), "gdn")
        self.assertEqual(taxonomy.classify_kernel_l1("moe_permute_tokens_kernel"), "moe")
        self.assertEqual(taxonomy.classify_kernel_l1("fused_rms_norm_kernel"), "norm")
        self.assertEqual(taxonomy.classify_kernel_l1("Memcpy DtoH (Device -> Pinned)", is_memcpy=True), "dma")
        self.assertEqual(taxonomy.classify_kernel_legacy("Memcpy HtoD", is_memcpy=True), "Memcpy_HtoD")

        for raw in (
            "_gqa_bwd_dkv_superblk_fast_kernel",
            "void cutlass::Kernel2<nvjet_tst_256x128_64x4_1x1_h_bz_TNT>()",
            "ncclDevKernel_AllReduce_Sum_bf16_RING_LL",
            "Memcpy DtoH (Device -> Pinned)",
            "chunk_gated_delta_rule_fwd_h_kernel_very_long_template_name",
        ):
            lbl = taxonomy.short_kernel_label(raw)
            self.assertTrue(1 <= len(lbl) <= 28, f"label too long ({len(lbl)}): {lbl!r}")

    def test_nsys_sqlite_first_class_nvtx_memset_syncs_and_multirank_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Single-rank nsys sqlite with rsi:* NVTX, MEMSET, stream_sync, device_sync
            sq0 = _create_nsys_sqlite(root / "rank0.sqlite", base_ns=5_000_000_000, wall_anchor_ns=1_790_000_000_000_000_000, rank=0)
            inst_single = load_nsys_sqlite(sq0)
            self.assertEqual(inst_single.metadata["trace_kind"], "nsys")
            self.assertTrue(any(k.category == "Memset" for k in inst_single.kernels))
            self.assertGreaterEqual(len(inst_single.metadata.get("stream_sync_events_us") or []), 1)
            self.assertGreaterEqual(len(inst_single.metadata.get("device_sync_events_us") or []), 1)
            obs = observe(inst_single)
            self.assertEqual(obs["summary"]["trace_kind"], "nsys")
            self.assertTrue(obs["device_sync_serialization"]["applicable"])
            self.assertGreater(obs["device_sync_serialization"]["serialized_async_ms"], 1.0)
            self.assertTrue(obs["sync_bubbles"]["applicable"])
            self.assertGreater(obs["sync_bubbles"]["sync_bubble_ms"], 0.5)
            # Module & phase attribution from rsi:phase= and rsi:mod= NVTX ranges
            phases = {r["phase"] for r in obs["module_overlap"]["phase_breakdown"]}
            self.assertIn("Forward", phases)
            self.assertIn("Optimizer Step", phases)

            # Multi-rank aligned via rsi:clock_anchor: rank 1 has +4ms MLP straggler -> rank 0 waits ~4ms at TP allreduce
            d_aligned = root / "aligned"
            d_aligned.mkdir()
            wall0 = 1_790_500_000_000_000_000
            _create_nsys_sqlite(d_aligned / "rank0.sqlite", base_ns=2_000_000_000, wall_anchor_ns=wall0, rank=0, extra_mlp_ns=0)
            _create_nsys_sqlite(d_aligned / "rank1.sqlite", base_ns=9_000_000_000, wall_anchor_ns=wall0, rank=1, extra_mlp_ns=4_000_000)
            inst_multi = load_nsys_sqlites(d_aligned)
            self.assertEqual(inst_multi.metadata["clock_alignment_mode"], "rsi_clock_anchor")
            self.assertEqual(inst_multi.metadata["pg_matching_mode"], "process_group")
            self.assertFalse(inst_multi.flags.get("clock_unaligned_no_rendezvous", False))
            ov_multi = observe(inst_multi)["comm_overlap"]
            self.assertIn("TP[0,1]", ov_multi["comm_by_pg"])
            # Rank 0 waits ~4ms, rank 1 waits 0ms -> ~2.0ms per rank wait
            self.assertAlmostEqual(ov_multi["comm_by_pg"]["TP[0,1]"]["barrier_wait_per_rank_ms"], 2.0, places=1)

            # Multi-rank WITHOUT rsi:clock_anchor must fail closed to unaligned with 0 fake wait
            d_unaligned = root / "unaligned"
            d_unaligned.mkdir()
            _create_nsys_sqlite(d_unaligned / "rank0.sqlite", base_ns=2_000_000_000, wall_anchor_ns=None, rank=0, extra_mlp_ns=0)
            _create_nsys_sqlite(d_unaligned / "rank1.sqlite", base_ns=9_000_000_000, wall_anchor_ns=None, rank=1, extra_mlp_ns=4_000_000)
            inst_un = load_nsys_sqlites(d_unaligned)
            self.assertEqual(inst_un.metadata["clock_alignment_mode"], "unaligned")
            self.assertTrue(inst_un.flags.get("clock_unaligned_no_rendezvous"))
            ov_un = observe(inst_un)["comm_overlap"]
            self.assertAlmostEqual(ov_un["comm_by_kind"]["Comm"]["barrier_wait_per_rank_ms"], 0.0, places=3)

    def test_contract_b_and_c_swimlane_v2_analysis_compat_and_rtree_index(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wall0 = 1_790_500_000_000_000_000
            _create_nsys_sqlite(root / "rank0.sqlite", base_ns=1_000_000_000, wall_anchor_ns=wall0, rank=0, extra_mlp_ns=0)
            _create_nsys_sqlite(root / "rank1.sqlite", base_ns=1_000_000_000, wall_anchor_ns=wall0, rank=1, extra_mlp_ns=3_000_000)
            inst = load_auto(root)
            obs = observe(inst)

            # Contract B: swimlane.v2
            sw = obs["overlap_swimlane"]
            self.assertEqual(sw["schema"], "swimlane.v2")
            self.assertEqual(sw["ranks"], [0, 1])
            self.assertGreater(sw["step_span_ms"], 15.0)
            mm = sw["minimap"]
            self.assertGreater(mm["n_bins"], 0)
            self.assertLessEqual(len(mm["top_barriers"]), 24)
            for r_val in mm["compute_ratio"] + mm["comm_ratio"] + mm["dma_ratio"] + mm["idle_ratio"]:
                self.assertGreaterEqual(r_val, 0.0)
                self.assertLessEqual(r_val, 1.0)
            self.assertIn("focus_window", sw)
            self.assertIn("focus", sw)
            self.assertIn("overview_per_rank", sw)
            self.assertIn("phase_bookmarks", sw)
            r0_focus = sw["focus"]["per_rank"]["0"]
            self.assertGreaterEqual(len(r0_focus["compute"]), 1)
            self.assertGreaterEqual(len(r0_focus["comm"]), 1)
            for ov_seg in r0_focus["overlap"]:
                self.assertIn(ov_seg[2], (0, 1, 2, 3, 4, 5))

            # Contract B: build_analysis_compat
            ac = build_analysis_compat(obs)
            for req_key in (
                "total_ms", "gpu_active_ms", "gpu_busy_pct", "comm_total_ms",
                "comm_exposed_ms", "comm_overlap_pct", "compute_only_ms",
                "dma_exposed_ms", "idle_ms", "rank_count", "streams",
                "categories", "top_kernels", "top_comm", "module_top",
            ):
                self.assertIn(req_key, ac)
            self.assertEqual(len(ac["categories"]), 9)
            self.assertGreater(len(ac["top_kernels"]), 0)
            self.assertGreater(ac["top_kernels"][0]["pct_of_gpu"], 0.0)
            self.assertTrue(ac["top_kernels"][0]["label_zh"])

            # Contract C: SQLite R-Tree timeline_index build + <50ms query + adaptive LOD
            tidx_path = root / ".rsi" / "timeline.sqlite"
            meta = build_timeline_index(inst, obs, tidx_path, {"file_count": 2})
            self.assertTrue(tidx_path.is_file())
            self.assertGreater(meta["event_count"], 0)
            self.assertGreaterEqual(meta["barrier_count"], 1)

            t0 = time.perf_counter()
            win = query_timeline_window(tidx_path, 0.0, 20.0, ranks=[0, 1], px_width=1400)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(dt_ms, 50.0)
            self.assertEqual(win["lod_ms"], 0.0)
            self.assertIn("0", win["per_rank"])
            self.assertIn("1", win["per_rank"])
            self.assertGreater(win["total_matched"], 0)
            self.assertGreaterEqual(len(win["barriers"]), 1)
            self.assertEqual(win["barriers"][0]["straggler_rank"], 1)

            # Single-rank filter
            win_r0 = query_timeline_window(tidx_path, 0.0, 20.0, ranks=[0])
            self.assertEqual(list(win_r0["per_rank"].keys()), ["0"])

            # Wide window triggers adaptive LOD > 0
            win_wide = query_timeline_window(tidx_path, 0.0, 5000.0, px_width=1000)
            self.assertGreater(win_wide["lod_ms"], 0.0)

    def test_unified_rsi_cache_summary_only_cache_dir_legacy_and_seam_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "session_a"
            run_dir.mkdir()
            tr = _write_chrome_trace(run_dir / "rank-0.json.gz", gemm_dur_us=4000.0, comm_dur_us=1500.0)
            (run_dir / "run_meta.json").write_text(
                json.dumps({"schema_version": "rsi.run_meta.v1", "run_id": "sess_a", "label": "Session A", "perf": {"mfu": 0.42}}),
                encoding="utf-8",
            )

            # 1. Default unified ingest builds .rsi/summary.json (rsi.v3) + .rsi/timeline.sqlite
            res = eg_cache.ingest_trace(run_dir)
            self.assertFalse(res["cached"])
            self.assertEqual(res["summary_path"], run_dir / ".rsi" / "summary.json")
            self.assertEqual(res["timeline_path"], run_dir / ".rsi" / "timeline.sqlite")
            self.assertTrue(res["summary_path"].is_file())
            self.assertTrue(res["timeline_path"].is_file())
            pl = res["payload"]
            self.assertEqual(pl["schema_version"], "rsi.v3")
            self.assertTrue(pl["has_timeline_index"])
            self.assertTrue(pl["observe"]["overlap_swimlane"]["has_live_index"])
            self.assertEqual(pl["run_meta"]["run_id"], "sess_a")

            # Seam regression: cache.analyze_all() & compare._extract_measured() must NOT drop time_pct or main_stream_pct to 0.0!
            an = top_cache.analyze_all(run_dir)
            self.assertGreater(an["kernels"]["by_time"][0]["time_pct"], 1.0)
            self.assertIn(an["kernels"]["by_time"][0]["category"], {c["label_zh"] for c in taxonomy.L1_CATEGORIES})
            measured, legacy_view, n_ranks = top_compare._extract_measured(pl, None)
            self.assertEqual(n_ranks, 1)
            self.assertGreater(measured["main_stream_pct"], 1.0)
            self.assertGreater(legacy_view["top_kernels"][0]["time_pct"], 1.0)

            # 2. --summary-only opt-out via explicit cache_root
            alt_cache = root / "alt_cache"
            res_so = eg_cache.ingest_trace(tr, build_timeline=False, cache_root=alt_cache)
            self.assertFalse(res_so["payload"]["has_timeline_index"])
            self.assertIsNone(res_so["timeline_path"])
            self.assertTrue(str(res_so["summary_path"]).startswith(str(alt_cache)))
            found_cp, is_leg = eg_cache.find_existing_cache_path(tr, cache_root=alt_cache)
            self.assertEqual(found_cp, res_so["summary_path"])
            self.assertFalse(is_leg)

            # 3. Legacy .execution_graph.json read fallback via load_summary_nonblocking
            leg_tr = _write_chrome_trace(root / "legacy_only.json.gz")
            leg_cache = eg_cache.legacy_cache_path(leg_tr)
            leg_pl = dict(pl)
            leg_pl["schema_version"] = "execution_graph.v1"
            leg_cache.write_text(json.dumps(leg_pl), encoding="utf-8")
            st_leg = top_cache.load_summary_nonblocking(leg_tr)
            self.assertEqual(st_leg["status"], "legacy")
            self.assertTrue(st_leg["stale"])
            self.assertIsNotNone(st_leg["payload"])

            # 4. CLI `profiler_rsi ingest` subcommand
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = top_cli.main(["ingest", str(run_dir), "--json"])
            self.assertEqual(rc, 0)
            out_j = json.loads(buf.getvalue())
            self.assertEqual(out_j["schema_version"], "rsi.v3")
            self.assertTrue(out_j["cached"])

    def test_export_trace_three_bug_16_regressions(self) -> None:
        # Build an ExecutionInstance whose timestamps start at non-zero t_base_us = 10_000us (10ms)
        # with device sync serialization (dur_ms=4.05, serialized_async_ms=4.0) AND DMA HoL blocking (1.5ms).
        topo = TopologySpec(world_size=1)
        inst = ExecutionInstance(
            topology=topo,
            nodes={
                "r0:g0": OpNode("r0:g0", 0, "h0", 0, 0, 0, 0, "gemm", "GEMM/FP8", "7", start_us=10_000.0, end_us=12_000.0, duration_us=2000.0),
                "r0:g1": OpNode("r0:g1", 0, "h0", 0, 0, 0, 0, "gemm", "GEMM/FP8", "7", start_us=15_015.0, end_us=16_000.0, duration_us=985.0),
            },
            kernels=[
                KernelEvent(0, 0, "gemm", "GEMM/FP8", "7", 10_000.0, 12_000.0, 2000.0, host_launch_us=9_950.0, device_id=0, op_node_id="r0:g0"),
                # Bulk side-stream D2H [11000, 15000]
                KernelEvent(1, 0, "Memcpy DtoH bulk", "Memcpy_DtoH", "39", 11_000.0, 15_000.0, 4000.0, host_launch_us=10_900.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0),
                # Short primary-stream D2H launched at 13500, blocked until 15000 -> 1.500ms HoL!
                KernelEvent(2, 0, "Memcpy DtoH short", "Memcpy_DtoH", "7", 15_000.0, 15_015.0, 15.0, host_launch_us=13_500.0, is_memcpy=True, memcpy_dir="DtoH", device_id=0),
                KernelEvent(3, 0, "gemm2", "GEMM/FP8", "7", 15_015.0, 16_000.0, 985.0, host_launch_us=15_010.0, device_id=0, op_node_id="r0:g1"),
            ],
            metadata={
                "rank_device_ids": {0: [0]},
                "device_sync_events_us": [
                    {"rank": 0, "device_id": 0, "start_us": 11_950.0, "end_us": 15_000.0, "dur_us": 3_050.0},
                ],
            },
        )
        doc, _counts = eg_export.build_perfetto_overlay(inst, run_diagnose=False)
        evs = doc["traceEvents"]

        # Regression 1 & 3: device_sync uses `dur_ms` (3.05ms = 3050us) and is NOT double-shifted by t_base_us=10000us!
        dev_syncs = [e for e in evs if e.get("cat") == "exec_graph.device_sync"]
        self.assertEqual(len(dev_syncs), 1)
        self.assertAlmostEqual(dev_syncs[0]["ts"], 11_950.0, places=1)
        self.assertAlmostEqual(dev_syncs[0]["dur"], 3_050.0, places=1)

        # Regression 2 & 3: dma_hol uses `hol_blocked_ms` (1.5ms = 1500us) and is NOT double-shifted!
        hols = [e for e in evs if e.get("cat") == "exec_graph.dma_hol"]
        self.assertEqual(len(hols), 1)
        self.assertAlmostEqual(hols[0]["ts"], 15_000.0, places=1)
        self.assertAlmostEqual(hols[0]["dur"], 1_500.0, places=1)

    def test_phase3_capture_metadata_nvtx_and_step_tracker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Atomic write_run_meta + nested merge + rank-0 gating
            old_rank = os.environ.get("RANK")
            try:
                os.environ["RANK"] = "1"
                p_skip = rsi_launch.write_run_meta(root, run_id="r1")
                self.assertIsNone(p_skip)
                os.environ["RANK"] = "0"
                p0 = rsi_launch.write_run_meta(
                    root,
                    run_id="demo_run",
                    topology={"world_size": 2, "tp": 2},
                    config={"model": "qwen4"},
                    perf={"mfu": 0.35},
                )
                self.assertEqual(p0, root / rsi_paths.RUN_META_FILENAME)
                self.assertTrue(rsi_paths.run_meta_path(root).endswith(rsi_paths.RUN_META_FILENAME))
                rsi_launch.write_run_meta(root, perf={"tok_s": 12345})
            finally:
                if old_rank is None:
                    os.environ.pop("RANK", None)
                else:
                    os.environ["RANK"] = old_rank
            rm = rsi_launch.read_run_meta(root)
            self.assertEqual(rm["schema_version"], "rsi.run_meta.v1")
            self.assertEqual(rm["perf"]["mfu"], 0.35)
            self.assertEqual(rm["perf"]["tok_s"], 12345)

            # 2. NVTX contract helpers: disabled no-op, enabled canonical markers, fail-open on error
            recorded: list[tuple[str, str]] = []
            rsi_launch._set_nvtx_emitter(
                lambda name: recorded.append(("push", name)),
                lambda: recorded.append(("pop", "")),
                lambda name: recorded.append(("mark", name)),
            )
            try:
                rsi_launch.set_nvtx_contract_enabled(False)
                with rsi_launch.rsi_phase("fwd", step=1):
                    pass
                self.assertEqual(recorded, [])

                rsi_launch.set_nvtx_contract_enabled(True)
                anc = rsi_launch.rsi_clock_anchor(rank=0, edge="start", step=1, wall_ns=1234567890)
                self.assertEqual(anc, "rsi:clock_anchor=1234567890:rank=0:edge=start:step=1")
                with rsi_launch.rsi_phase("fwd", step=1, microbatch=0):
                    with rsi_launch.rsi_module("attn", layer=2):
                        with rsi_launch.rsi_comm("allreduce", pg="TP", ranks=[0, 1], bytes=1024):
                            pass
                names = [x[1] for x in recorded if x[0] in ("push", "mark")]
                self.assertIn("rsi:clock_anchor=1234567890:rank=0:edge=start:step=1", names)
                self.assertIn("rsi:phase=fwd:step=1:mb=0", names)
                self.assertIn("rsi:mod=attn:layer=2", names)
                self.assertIn("rsi:comm:pg=TP:op=allreduce:ranks=0,1:bytes=1024", names)

                # Fail-open when emitter raises
                rsi_launch._set_nvtx_emitter(
                    lambda name: (_ for _ in ()).throw(RuntimeError("boom")),
                    lambda: (_ for _ in ()).throw(RuntimeError("boom")),
                    lambda name: (_ for _ in ()).throw(RuntimeError("boom")),
                )
                with rsi_launch.rsi_phase("bwd", step=1):
                    pass
                rsi_launch.rsi_clock_anchor(rank=0, edge="end", step=1)
            finally:
                rsi_launch.set_nvtx_contract_enabled(False)
                rsi_launch._set_nvtx_emitter(None, None, None)

            # 3. StepTracker pure-CPU step-window/rank gating, perf recording, & run_meta flush (zero GPU use)
            t_dir = root / "tracker_out"
            st = StepTracker(
                enabled=True,
                out_dir=t_dir,
                rank=0,
                topology={"world_size": 2, "tp": 2},
                step_window=(2, 4),
                profile_ranks=[0],
                emit_run_meta=True,
                run_id="trk_test",
            )
            self.assertFalse(st.should_sample(1))
            self.assertTrue(st.should_sample(2))
            self.assertTrue(st.should_sample(3))
            self.assertFalse(st.should_sample(4))
            st_r1 = StepTracker(enabled=True, out_dir=t_dir, rank=1, step_window=(2, 4), profile_ranks=[0])
            self.assertFalse(st_r1.should_sample(2))
            st.record_perf(tok_s=9876.0, mfu=0.39)
            meta_out = st.flush_run_meta()
            self.assertIsNotNone(meta_out)
            self.assertTrue((t_dir / "run_meta.json").is_file())
            rm_trk = rsi_launch.read_run_meta(t_dir)
            self.assertEqual(rm_trk["run_id"], "trk_test")
            self.assertEqual(rm_trk["perf"]["tok_s"], 9876.0)
            st_off = StepTracker(enabled=False, out_dir=t_dir, rank=0)
            with st_off.step(2) as active_off:
                self.assertFalse(active_off)


class TestUnifiedV3ViewAPI(unittest.TestCase):
    def test_view_unified_endpoints_async_jobs_timeline_compare_and_security(self) -> None:
        try:
            from starlette.testclient import TestClient
            from profiler_rsi import view as rsi_view
        except ImportError:
            self.skipTest("starlette/httpx optional [view] extra not installed")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Create 3 experiments: Chrome trace (manifest), nsys sqlite (auto-discovered), Chrome cand (manifest)
            ch_base = _write_chrome_trace(root / "chrome_base.json.gz", gemm_dur_us=6000.0, comm_dur_us=2000.0)
            ch_cand = _write_chrome_trace(root / "chrome_cand.json.gz", gemm_dur_us=3000.0, comm_dur_us=1000.0)
            ns_dir = root / "nsys_run"
            ns_dir.mkdir()
            _create_nsys_sqlite(ns_dir / "rank0.sqlite", base_ns=1_000_000_000, wall_anchor_ns=1_790_500_000_000_000_000, rank=0)

            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "title": "Unified V3 Test",
                        "baseline": "exp_base",
                        "strategies": [
                            {"id": "exp_base", "label": "Chrome Base", "trace": "chrome_base.json.gz", "perf": {"mfu": 0.30}},
                            {"id": "exp_cand", "label": "Chrome Cand", "trace": "chrome_cand.json.gz", "perf": {"mfu": 0.40}},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            app = rsi_view.build_app(root, "http://127.0.0.1:8351", "", manifest)
            with TestClient(app) as client:
                # 1. /api/meta
                rm = client.get("/api/meta")
                self.assertEqual(rm.status_code, 200)
                self.assertFalse(rm.json()["tracelight_available"])

                # 2. /api/library is non-blocking and merges manifest + auto-discovered nsys sqlite
                rl = client.get("/api/library")
                self.assertEqual(rl.status_code, 200)
                items = rl.json()["items"]
                by_target = {it["target"]: it for it in items}
                self.assertIn("chrome_base.json.gz", by_target)
                self.assertIn("chrome_cand.json.gz", by_target)
                self.assertIn("nsys_run/rank0.sqlite", by_target)
                self.assertEqual(by_target["nsys_run/rank0.sqlite"]["source_origin"], "discovered")
                self.assertEqual(by_target["nsys_run/rank0.sqlite"]["trace_kind"], "nsys")
                self.assertFalse(by_target["chrome_base.json.gz"]["indexed"])

                # 3. /api/exp/{id} on unindexed trace returns non-blocking summary=None & tracelight_available=False
                re0 = client.get("/api/exp/exp_base")
                self.assertEqual(re0.status_code, 200)
                self.assertIsNone(re0.json()["summary"])
                self.assertFalse(re0.json()["tracelight_available"])

                # 4. Async POST /api/jobs/analyze + GET /api/jobs/{id} polling on all 3 targets
                for tgt in ("chrome_base.json.gz", "chrome_cand.json.gz", "nsys_run/rank0.sqlite"):
                    rj = client.post("/api/jobs/analyze", json={"target": tgt})
                    self.assertEqual(rj.status_code, 200)
                    jid = rj.json()["job_id"]
                    deadline = time.time() + 15.0
                    st = {}
                    while time.time() < deadline:
                        rs = client.get(f"/api/jobs/{jid}")
                        self.assertEqual(rs.status_code, 200)
                        st = rs.json()
                        if st["status"] in ("done", "error"):
                            break
                        time.sleep(0.05)
                    self.assertEqual(st.get("status"), "done", f"job failed for {tgt}: {st}")
                    self.assertTrue(st.get("result_ready"))

                self.assertGreaterEqual(len(client.get("/api/jobs").json()["jobs"]), 3)

                # 5. /api/exp/{id} & /api/exp?target=... now return indexed rsi.v3 summary + swimlane.v2
                re1 = client.get("/api/exp/exp_base").json()
                self.assertEqual(re1["summary"]["schema_version"], "rsi.v3")
                self.assertTrue(re1["summary"]["has_timeline_index"])
                self.assertTrue(re1["summary"]["observe"]["overlap_swimlane"]["has_live_index"])

                re_nsys = client.get("/api/exp", params={"target": "nsys_run/rank0.sqlite"}).json()
                self.assertEqual(re_nsys["trace_kind"], "nsys")
                self.assertEqual(re_nsys["summary"]["schema_version"], "rsi.v3")

                # 6. /api/timeline live SQLite R-Tree query on BOTH Chrome and nsys sqlite
                for tgt in ("chrome_base.json.gz", "nsys_run/rank0.sqlite"):
                    rt = client.get("/api/timeline", params={"target": tgt, "lo_ms": 0, "hi_ms": 20, "px_width": 1200})
                    self.assertEqual(rt.status_code, 200)
                    tj = rt.json()
                    self.assertIn("0", tj["per_rank"])
                    self.assertGreater(tj["total_matched"], 0)
                # Invalid bounds rejected with 400
                self.assertEqual(client.get("/api/timeline", params={"target": "chrome_base.json.gz", "lo_ms": 10, "hi_ms": 5}).status_code, 400)

                # 7. Cross-format 3-way /api/compare (Chrome Base vs Chrome Cand vs nsys sqlite)
                nsys_id = by_target["nsys_run/rank0.sqlite"]["id"]
                rc = client.get("/api/compare", params={"ids": f"exp_base,exp_cand,{nsys_id}", "base": "exp_base"})
                self.assertEqual(rc.status_code, 200)
                cj = rc.json()
                self.assertEqual(len(cj["strategies"]), 3)
                self.assertIsNotNone(cj["causal_waterfall"])
                self.assertIn("exp_cand", cj["causal_waterfalls"])
                self.assertIn(nsys_id, cj["causal_waterfalls"])
                self.assertGreater(len(cj["category_diffs"]), 0)
                # Seam regression: top_kernels time_pct > 0 and main_stream_pct > 0
                base_strat = next(s for s in cj["strategies"] if s["id"] == "exp_base")
                self.assertGreater(base_strat["analysis"]["top_kernels"][0]["time_pct"], 1.0)
                self.assertGreater(base_strat["measured"]["main_stream_pct"], 1.0)

                # 8. /api/execution-graph/report single & compare HTML (zero perfetto.dev, sanitized Content-Disposition)
                r_html = client.get("/api/execution-graph/report", params={"path": "chrome_base.json.gz"})
                self.assertEqual(r_html.status_code, 200)
                self.assertNotIn("perfetto.dev", r_html.text)
                self.assertIn("standalone: true", r_html.text)
                self.assertIn("attachment; filename=", r_html.headers.get("content-disposition", ""))

                r_cmp_html = client.get("/api/execution-graph/report", params={"base": "chrome_base.json.gz", "cand": "chrome_cand.json.gz"})
                self.assertEqual(r_cmp_html.status_code, 200)
                self.assertIn("COMPARE", r_cmp_html.text)
                self.assertNotIn("perfetto.dev", r_cmp_html.text)

                # 9. /api/execution-graph/export-trace diagnose=0 vs diagnose=1 separation + path traversal protection
                r_ov0 = client.get("/api/execution-graph/export-trace", params={"path": "chrome_base.json.gz", "diagnose": "0"})
                r_ov1 = client.get("/api/execution-graph/export-trace", params={"path": "chrome_base.json.gz", "diagnose": "1"})
                self.assertEqual(r_ov0.status_code, 200)
                self.assertEqual(r_ov1.status_code, 200)
                d0 = json.loads(gzip.decompress(r_ov0.content).decode("utf-8"))
                d1 = json.loads(gzip.decompress(r_ov1.content).decode("utf-8"))
                self.assertIn("traceEvents", d0)
                self.assertIn("traceEvents", d1)

                # Security: path traversal & absolute paths must be rejected (404)
                for bad in ("../etc/passwd", "/etc/passwd", "a\x00b"):
                    self.assertIn(client.get("/api/timeline", params={"target": bad, "lo_ms": 0, "hi_ms": 10}).status_code, (400, 404))
                    self.assertIn(client.get("/api/execution-graph/report", params={"path": bad}).status_code, (400, 404))
                    self.assertIn(client.get("/api/execution-graph/export-trace", params={"path": bad}).status_code, (400, 404))


if __name__ == "__main__":
    unittest.main()
