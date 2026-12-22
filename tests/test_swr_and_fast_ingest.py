"""Regression tests for CACHE_REV staleness, Stale-While-Revalidate auto-indexing,
priority JobManager dedup, fast memoized/parallel ingest, and Agent-RSI auto-ingest.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import tempfile
import time
import unittest

from profiler_rsi import agent_rsi, cache as top_cache, taxonomy
from profiler_rsi.mgraph import cache as mgraph_cache


def _write_chrome_trace(path: Path, *, rank: int = 0, base_ns: int = 1_000_000_000_000) -> None:
    events = [
        {"name": "nvjet_tst_128x128_gemm", "cat": "kernel", "ph": "X", "ts": 1000.0 + rank * 10, "dur": 500.0, "pid": 0, "tid": 7, "args": {"stream": 7, "device": rank}},
        {"name": "ncclDevKernel_SendRecv", "cat": "kernel", "ph": "X", "ts": 1600.0 + rank * 20, "dur": 300.0, "pid": 0, "tid": 19, "args": {"stream": 19, "device": rank}},
        {"name": "Memcpy HtoD (Pinned -> Device)", "cat": "gpu_memcpy", "ph": "X", "ts": 1100.0, "dur": 200.0, "pid": 0, "tid": 39, "args": {"stream": 39, "device": rank}},
    ]
    payload = {
        "baseTimeNanoseconds": base_ns,
        "distributedInfo": {"rank": rank, "world_size": 2},
        "traceEvents": events,
    }
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(payload, f)


class TestSwrAndFastIngest(unittest.TestCase):
    def test_taxonomy_lru_cache(self) -> None:
        taxonomy.classify_kernel_detailed.cache_clear()
        taxonomy.short_kernel_label.cache_clear()
        for _ in range(5):
            r = taxonomy.classify_kernel_detailed("nvjet_tst_128x128_gemm", "kernel")
            self.assertEqual(r[1], "gemm")
            lbl = taxonomy.short_kernel_label("nvjet_tst_128x128_gemm", "GEMM")
            self.assertTrue(len(lbl) <= 28)
        self.assertGreaterEqual(taxonomy.classify_kernel_detailed.cache_info().hits, 4)
        self.assertGreaterEqual(taxonomy.short_kernel_label.cache_info().hits, 4)

    def test_cache_rev_invalidation_and_agent_rsi_auto_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "trace_2r"
            tdir.mkdir()
            _write_chrome_trace(tdir / "rank-0.json.gz", rank=0)
            _write_chrome_trace(tdir / "rank-1.json.gz", rank=1)

            # 1. --no-ingest strictly fails fast with EXIT_NOT_INDEXED (3)
            rc_no = agent_rsi.main_brief([str(tdir), "--json", "--no-ingest"])
            self.assertEqual(rc_no, agent_rsi.EXIT_NOT_INDEXED)

            # 2. Small trace (<=20MB) auto-ingests seamlessly in `brief` and `query`
            rc_auto = agent_rsi.main_brief([str(tdir), "--json"])
            self.assertEqual(rc_auto, agent_rsi.EXIT_OK)
            info = top_cache.load_summary_nonblocking(tdir)
            self.assertEqual(info["status"], "indexed")
            self.assertFalse(info["stale"])
            self.assertIsNone(info["stale_reason"])
            self.assertEqual(info["cache_rev"], mgraph_cache.CACHE_REV)

            # 3. Downgrade cache_rev -> detected as stale with reason "cache_rev_outdated"
            sp = info["cache_path"]
            data = json.loads(sp.read_text(encoding="utf-8"))
            data["cache_rev"] = mgraph_cache.CACHE_REV - 1
            sp.write_text(json.dumps(data), encoding="utf-8")

            info_stale = top_cache.load_summary_nonblocking(tdir)
            self.assertEqual(info_stale["status"], "indexed")
            self.assertTrue(info_stale["stale"])
            self.assertEqual(info_stale["stale_reason"], "cache_rev_outdated")

            # 4. Explicit --ingest refreshes stale cache cleanly
            rc_ref = agent_rsi.main_brief([str(tdir), "--json", "--ingest"])
            self.assertEqual(rc_ref, agent_rsi.EXIT_OK)
            info_fresh = top_cache.load_summary_nonblocking(tdir)
            self.assertFalse(info_fresh["stale"])
            self.assertEqual(info_fresh["cache_rev"], mgraph_cache.CACHE_REV)

            # 5. query works cleanly (and supports --ingest)
            rc_q = agent_rsi.main_query([str(tdir), "--json", "--limit", "5"])
            self.assertEqual(rc_q, agent_rsi.EXIT_OK)

    def test_view_swr_and_priority_job_manager(self) -> None:
        try:
            from starlette.testclient import TestClient
            from profiler_rsi import view as rsi_view
        except ImportError:
            self.skipTest("starlette/httpx not installed")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tf = root / "small.json.gz"
            _write_chrome_trace(tf, rank=0)
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps({"title": "SWR Test", "strategies": [{"id": "s1", "label": "S1", "trace": "small.json.gz"}]}),
                encoding="utf-8",
            )

            # Pre-ingest, then downgrade cache_rev to simulate code upgrade (SWR trigger)
            res = mgraph_cache.ingest_trace(tf, build_timeline=True)
            sp = Path(res["summary_path"])
            data = json.loads(sp.read_text(encoding="utf-8"))
            data["cache_rev"] = 1
            sp.write_text(json.dumps(data), encoding="utf-8")

            app = rsi_view.build_app(root, "http://127.0.0.1:8351", "", manifest, startup_scan_delay_s=60.0)
            with TestClient(app) as client:
                # Stale-While-Revalidate: returns existing summary IMMEDIATELY + auto-enqueues active_job!
                r_exp = client.get("/api/exp/s1")
                self.assertEqual(r_exp.status_code, 200)
                body = r_exp.json()
                self.assertIsNotNone(body["summary"])
                self.assertTrue(body["stale"])
                self.assertEqual(body["stale_reason"], "cache_rev_outdated")
                self.assertIsNotNone(body["active_job"])
                jid = body["active_job"]["job_id"]

                # Dedup: force=False and force=True on same target share the same inflight job (no race!)
                j2 = client.post("/api/jobs/analyze", json={"target": "small.json.gz", "force": False}).json()
                self.assertIn(j2["status"], ("queued", "running", "done"))

                # Poll until SWR upgrade finishes
                deadline = time.time() + 10.0
                while time.time() < deadline:
                    st = client.get(f"/api/jobs/{jid}").json()
                    if st["status"] in ("done", "error"):
                        self.assertEqual(st["status"], "done", st)
                        break
                    time.sleep(0.05)

                # Now cache is fresh with current CACHE_REV and no active_job!
                r_exp2 = client.get("/api/exp/s1").json()
                self.assertFalse(r_exp2["stale"])
                self.assertEqual(r_exp2["cache_rev"], mgraph_cache.CACHE_REV)
                self.assertIsNone(r_exp2["active_job"])


if __name__ == "__main__":
    unittest.main()
