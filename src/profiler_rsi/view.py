"""profiler_rsi.view — unified workbench SPA server (library · experiment workbench · compare).

    profiler_rsi view [--dir <trace root>] [--manifest <ladder.json>]
                      [--cache-dir <fallback cache dir>]
                      [--host 0.0.0.0] [--public-host <ip>] [--port 8351]
                      [--tracelight-url http://<ip>:8737] [--no-auto-tracelight]

All endpoints are strictly non-blocking: heavy ingest / indexing runs in background jobs
via ``POST /api/jobs/analyze`` + ``GET /api/jobs/{job_id}``, and zoomed timeline windows are
served in ``<50 ms`` directly from the SQLite R-Tree index via ``GET /api/timeline``.
uvicorn+starlette+httpx required (optional ``[view]`` extra).
"""

from __future__ import annotations

import argparse
import atexit
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import heapq
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Callable
from urllib.parse import quote
import uuid

import httpx
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from profiler_rsi import cache as top_cache
from profiler_rsi import compare, tools
from profiler_rsi.execution_graph import cache as eg_cache
from profiler_rsi.execution_graph import cli as eg_cli
from profiler_rsi.execution_graph import export_trace as eg_export
from profiler_rsi.execution_graph import passes as eg_passes
from profiler_rsi.execution_graph import report_html as eg_report

# Reverse-proxy tracelight under /tl/ on our own origin and strip its anti-framing headers.
_HOP_BY_HOP = {
    "content-encoding", "content-length", "transfer-encoding",
    "connection", "keep-alive", "x-frame-options", "content-security-policy",
}

_STATIC = Path(__file__).resolve().parent / "viewer" / "static"
_DEFAULT_MANIFEST = Path(__file__).resolve().parent / "examples" / "dsv4_ladder.json"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_target(base: Path, rel: str | None) -> Path | None:
    """Resolve ``rel`` strictly under ``base``, rejecting null bytes, abs paths, and traversal."""
    if not rel or not isinstance(rel, str) or "\x00" in rel:
        return None
    if Path(rel).is_absolute():
        return None
    try:
        base_resolved = Path(base).resolve()
        target = (base_resolved / rel).resolve()
    except (ValueError, OSError):
        return None
    if base_resolved == target or base_resolved in target.parents:
        return target
    return None


def _safe_download_filename(raw_name: str, suffix: str = "", default: str = "execution_graph") -> str:
    """Sanitize a filename for safe ``Content-Disposition`` headers (no quotes/CR/LF/path)."""
    base = Path(str(raw_name or "")).name if str(raw_name or "") not in ("", ".", "..") else default
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = default
    cleaned = cleaned[:120]
    return f"{cleaned}{suffix}"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


PRIORITY_INTERACTIVE = 0
PRIORITY_BACKGROUND = 10
_BG_RETRY_COOLDOWN_S = 120.0


class JobManager:
    """Priority-aware, thread-safe background ingest job coordinator.

    - Strictly deduplicates by canonical target path (never by ``force``) so concurrent
      background and interactive requests for the same trace never race.
    - Supports priority promotion: if a user opens an experiment queued in the background,
      its job jumps ahead to ``PRIORITY_INTERACTIVE``.
    - Applies a cooldown to failed automatic background retries so corrupt traces never spin.
    """

    def __init__(self, max_workers: int = 2) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jobs: dict[str, dict[str, Any]] = {}
        self._inflight: dict[str, str] = {}  # resolved_path -> job_id
        self._tasks: dict[str, dict[str, Any]] = {}  # job_id -> runnable config
        self._heap: list[tuple[int, int, str]] = []  # (priority, seq, job_id)
        self._failed_at: dict[str, float] = {}  # resolved_path -> monotonic timestamp
        self._seq = 0
        self._stop = False
        self._workers: list[threading.Thread] = []
        for idx in range(max(1, int(max_workers))):
            t = threading.Thread(target=self._worker_loop, name=f"rsi-ingest-{idx}", daemon=True)
            t.start()
            self._workers.append(t)

    def _key(self, target_path: Path) -> str:
        try:
            return str(target_path.resolve())
        except OSError:
            return str(target_path)

    def active_for_target(self, target_path: Path) -> dict[str, Any] | None:
        key = self._key(target_path)
        with self._lock:
            jid = self._inflight.get(key)
            if jid and jid in self._jobs:
                j = self._jobs[jid]
                if j["status"] in ("queued", "running"):
                    return dict(j)
        return None

    def submit(
        self,
        *,
        target_path: Path,
        rel_target: str,
        force: bool = False,
        summary_only: bool = False,
        what_if: bool = False,
        cache_root: str | Path | None = None,
        priority: int = PRIORITY_INTERACTIVE,
        reason: str = "manual",
    ) -> dict[str, Any] | None:
        dedup_key = self._key(target_path)
        now_mono = time.monotonic()
        with self._cond:
            if self._stop:
                return None
            existing_id = self._inflight.get(dedup_key)
            if existing_id and existing_id in self._jobs:
                j = self._jobs[existing_id]
                if j["status"] in ("queued", "running"):
                    # Promote priority & upgrade flags if still queued
                    if priority < int(j.get("priority", PRIORITY_BACKGROUND)):
                        j["priority"] = int(priority)
                        tcfg = self._tasks.get(existing_id)
                        if tcfg is not None:
                            if force:
                                tcfg["force"] = True
                            if not summary_only:
                                tcfg["summary_only"] = False
                            if what_if:
                                tcfg["what_if"] = True
                            self._seq += 1
                            heapq.heappush(self._heap, (int(priority), self._seq, existing_id))
                            self._cond.notify()
                    return dict(j)

            # Respect cooldown for automatic background retries after a recent failure
            if priority >= PRIORITY_BACKGROUND and not force:
                last_fail = self._failed_at.get(dedup_key)
                if last_fail is not None and (now_mono - last_fail) < _BG_RETRY_COOLDOWN_S:
                    return None

            job_id = uuid.uuid4().hex[:12]
            now = _now_iso()
            rec: dict[str, Any] = {
                "job_id": job_id,
                "target": rel_target,
                "status": "queued",
                "stage": "queued",
                "progress_pct": 0,
                "message": "Queued for analysis",
                "priority": int(priority),
                "reason": reason,
                "error": None,
                "result_ready": False,
                "created_at": now,
                "updated_at": now,
            }
            self._jobs[job_id] = rec
            self._inflight[dedup_key] = job_id
            self._tasks[job_id] = {
                "dedup_key": dedup_key,
                "target_path": target_path,
                "rel_target": rel_target,
                "force": bool(force),
                "summary_only": bool(summary_only),
                "what_if": bool(what_if),
                "cache_root": cache_root,
            }
            self._seq += 1
            heapq.heappush(self._heap, (int(priority), self._seq, job_id))
            # Prune oldest completed jobs if history grows large
            if len(self._jobs) > 100:
                finished = [
                    jid for jid, item in self._jobs.items()
                    if item["status"] in ("done", "error")
                ]
                for old_id in finished[:-50]:
                    self._jobs.pop(old_id, None)
            self._cond.notify()
            return dict(rec)

    def _worker_loop(self) -> None:
        while True:
            task: dict[str, Any] | None = None
            job_id: str | None = None
            with self._cond:
                while not self._stop and not self._heap:
                    self._cond.wait(timeout=0.5)
                if self._stop:
                    return
                while self._heap:
                    _prio, _seq, cand_id = heapq.heappop(self._heap)
                    cand_task = self._tasks.pop(cand_id, None)
                    if cand_task is not None:
                        job_id = cand_id
                        task = cand_task
                        break
            if task is None or job_id is None:
                continue
            self._execute_task(job_id, task)

    def _execute_task(self, job_id: str, task: dict[str, Any]) -> None:
        dedup_key = task["dedup_key"]
        rel_target = task["rel_target"]

        def _update(stage: str, pct: int, msg: str) -> None:
            with self._lock:
                if job_id in self._jobs:
                    self._jobs[job_id]["status"] = "running"
                    self._jobs[job_id]["stage"] = stage
                    self._jobs[job_id]["progress_pct"] = int(max(0, min(100, pct)))
                    self._jobs[job_id]["message"] = msg
                    self._jobs[job_id]["updated_at"] = _now_iso()

        _update("starting", 2, f"Starting analysis for {rel_target}")
        try:
            eg_cache.ingest_trace(
                task["target_path"],
                run_diagnose=True,
                what_if_mode="on" if task["what_if"] else "auto",
                build_timeline=not task["summary_only"],
                force=task["force"],
                cache_root=task["cache_root"],
                progress_cb=_update,
            )
            with self._lock:
                self._failed_at.pop(dedup_key, None)
                if job_id in self._jobs:
                    self._jobs[job_id].update({
                        "status": "done",
                        "stage": "done",
                        "progress_pct": 100,
                        "message": "Analysis complete",
                        "error": None,
                        "result_ready": True,
                        "updated_at": _now_iso(),
                    })
                if self._inflight.get(dedup_key) == job_id:
                    self._inflight.pop(dedup_key, None)
        except Exception as exc:
            with self._lock:
                self._failed_at[dedup_key] = time.monotonic()
                if job_id in self._jobs:
                    self._jobs[job_id].update({
                        "status": "error",
                        "stage": "error",
                        "message": f"Failed: {type(exc).__name__}",
                        "error": f"{type(exc).__name__}: {exc}",
                        "result_ready": False,
                        "updated_at": _now_iso(),
                    })
                if self._inflight.get(dedup_key) == job_id:
                    self._inflight.pop(dedup_key, None)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j is not None else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            items = [dict(v) for v in self._jobs.values()]
        items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return items[:50]

    def shutdown(self) -> None:
        with self._cond:
            self._stop = True
            self._tasks.clear()
            self._heap.clear()
            self._cond.notify_all()


def _resolve_target_any(st, rel_path: str | None = None, exp_id: str | None = None) -> tuple[Path | None, str]:
    """Resolve a target from ``exp_id`` (manifest or auto-discovered ID) or relative ``rel_path``."""
    if exp_id:
        m = compare.load_manifest_safe(st.manifest_path)
        for s in m.get("strategies", []):
            if s.get("id") == exp_id and s.get("trace"):
                tp = _safe_target(st.base, s["trace"])
                return tp, str(s["trace"])
        # Check discovered traces by ID
        for d in compare.discover_traces(st.base, m, cache_root=st.cache_dir):
            if d["id"] == exp_id and d.get("trace"):
                tp = _safe_target(st.base, d["trace"])
                return tp, str(d["trace"])
        # Fallback: exp_id itself may be a relative path
        tp = _safe_target(st.base, exp_id)
        if tp is not None and (tp.exists() or eg_cache.find_existing_cache_path(tp, cache_root=st.cache_dir)[0] is not None):
            return tp, exp_id
        return None, ""
    if not rel_path:
        return None, ""
    target = _safe_target(st.base, rel_path)
    return target, rel_path


def _resolve_raw_trace_from_target(target: Path) -> Path | None:
    """If ``target`` is a cache file (``.execution_graph.json`` or ``.rsi/summary.json``), locate its raw trace."""
    if not eg_cache.has_cache_name(target):
        return target if target.exists() else None
    if target.name == eg_cache.SUMMARY_NAME:
        pdir = target.parent
        if pdir.name == eg_cache.RSI_DIR_NAME:
            return pdir.parent if pdir.parent.is_dir() else None
        if pdir.name.startswith(".") and pdir.name.endswith(".rsi"):
            raw_name = pdir.name[1:-4]
            cand = pdir.parent / raw_name
            return cand if cand.exists() else None
    if target.name == eg_cache.DIR_CACHE_NAME:
        return target.parent if target.parent.is_dir() else None
    if target.name.endswith(eg_cache.CACHE_SUFFIX):
        raw_name = target.name[: -len(eg_cache.CACHE_SUFFIX)]
        cand = target.with_name(raw_name)
        return cand if cand.exists() else None
    return None


def _load_or_compute_execution_graph(
    target: Path,
    *,
    compute: bool,
    what_if: bool,
    cache_root: str | Path | None = None,
) -> dict[str, Any]:
    if not compute:
        st_info = top_cache.load_summary_nonblocking(target, cache_root=cache_root)
        if st_info["payload"] is not None:
            return {
                "status": "ok",
                "cached": True,
                "stale": bool(st_info["stale"]),
                "legacy_cache": st_info["status"] == "legacy",
                "has_timeline_index": bool(st_info["has_timeline_index"]),
                "payload": st_info["payload"],
            }
        if st_info["status"] == "error":
            return {
                "status": "uncached",
                "path": str(target),
                "hint": f"Existing cache is corrupt ({st_info['error']}); click Analyze to rebuild.",
            }
        return {
            "status": "uncached",
            "path": str(target),
            "hint": "Click 'Analyze' to build unified .rsi/ cache (or run `profiler_rsi ingest` via CLI).",
        }

    raw_target = _resolve_raw_trace_from_target(target)
    if raw_target is None:
        # Only a standalone cache file exists; return it if readable
        if eg_cache.is_cache_file(target):
            return {"status": "ok", "cached": True, "stale": False, "payload": eg_cache.load_cache(target)}
        raise FileNotFoundError(f"Raw trace not found for {target}")

    res = eg_cache.ingest_trace(
        raw_target,
        run_diagnose=True,
        what_if_mode="on" if what_if else "auto",
        build_timeline=True,
        force=True,
        cache_root=cache_root,
    )
    return {
        "status": "ok",
        "cached": False,
        "stale": False,
        "has_timeline_index": bool(res["payload"].get("has_timeline_index")),
        "payload": res["payload"],
    }


async def shell(request):
    return FileResponse(_STATIC / "index.html")


async def api_meta(request):
    st = request.app.state
    m = await run_in_threadpool(compare.load_manifest_safe, st.manifest_path)
    return JSONResponse({
        "trace_root": str(st.base),
        "manifest_name": Path(st.manifest_path).name,
        "title": m.get("title", ""),
        "subtitle": m.get("subtitle", ""),
        "count": len(m["strategies"]),
        "baseline": m.get("baseline"),
        "tracelight_url": st.tracelight_url,
        "tracelight_available": bool(st.tracelight_url),
        "palette": compare.palette(),
    })


def _enqueue_background_upgrades(st, items: list[dict[str, Any]]) -> None:
    """Queue low-priority background indexing for any stale / legacy / unindexed traces."""
    if not getattr(st, "auto_index", True):
        return
    for it in items:
        rel = it.get("target") or it.get("trace")
        if not rel:
            continue
        needs_work = (not it.get("indexed")) or bool(it.get("stale")) or bool(it.get("legacy_cache"))
        if not needs_work:
            continue
        tp = _safe_target(st.base, str(rel))
        if tp is None or not tp.exists():
            continue
        raw_trace = _resolve_raw_trace_from_target(tp)
        if raw_trace is None:
            continue
        st.jobs.submit(
            target_path=raw_trace,
            rel_target=str(rel),
            force=bool(it.get("stale") or it.get("legacy_cache")),
            summary_only=False,
            what_if=False,
            cache_root=st.cache_dir,
            priority=PRIORITY_BACKGROUND,
            reason="auto_bg_upgrade" if (it.get("stale") or it.get("legacy_cache")) else "auto_bg_discover",
        )


async def api_library(request):
    st = request.app.state

    def _work():
        m = compare.load_manifest_safe(st.manifest_path)
        data = compare.library(m, st.base, include_discovered=True, cache_root=st.cache_dir)
        items = data.get("items") or []
        for it in items:
            rel = it.get("target") or it.get("trace")
            if rel:
                tp = _safe_target(st.base, str(rel))
                if tp is not None:
                    raw_trace = _resolve_raw_trace_from_target(tp)
                    if raw_trace is not None:
                        aj = st.jobs.active_for_target(raw_trace)
                        if aj is not None:
                            it["active_job"] = aj
        return data

    data = await run_in_threadpool(_work)
    return JSONResponse(data)


async def api_compare(request):
    st = request.app.state
    ids = [i for i in request.query_params.get("ids", "").split(",") if i]
    base_id = request.query_params.get("base") or None

    def _work():
        m = compare.load_manifest_safe(st.manifest_path)
        return compare.build_comparison(
            m,
            st.base,
            ids or None,
            base_id=base_id,
            include_discovered=True,
            cache_root=st.cache_dir,
        )

    data = await run_in_threadpool(_work)
    return JSONResponse(data)


async def api_exp(request):
    st = request.app.state
    exp_id = request.path_params.get("id")
    target_q = request.query_params.get("target") or request.query_params.get("path")
    no_auto = request.query_params.get("no_auto", "0") in ("1", "true", "yes")

    def _work():
        m = compare.load_manifest_safe(st.manifest_path)
        rec = compare.exp(
            m,
            st.base,
            exp_id,
            target=target_q,
            include_discovered=True,
            cache_root=st.cache_dir,
            include_summary=True,
        )
        if not rec:
            return None, None
        active_job = None
        rel = rec.get("target") or rec.get("trace")
        if rel:
            tp = _safe_target(st.base, str(rel))
            raw_trace = _resolve_raw_trace_from_target(tp) if (tp is not None and tp.exists()) else None
            if raw_trace is not None:
                active_job = st.jobs.active_for_target(raw_trace)
                needs_work = (not rec.get("indexed")) or bool(rec.get("stale")) or bool(rec.get("legacy_cache"))
                if needs_work and not no_auto and getattr(st, "auto_index", True):
                    # Stale-While-Revalidate + Auto-Start on open (interactive priority jumps queue)
                    active_job = st.jobs.submit(
                        target_path=raw_trace,
                        rel_target=str(rel),
                        force=bool(rec.get("stale") or rec.get("legacy_cache")),
                        summary_only=False,
                        what_if=False,
                        cache_root=st.cache_dir,
                        priority=PRIORITY_INTERACTIVE,
                        reason="swr_upgrade" if (rec.get("stale") or rec.get("legacy_cache")) else "auto_open",
                    ) or active_job
        return rec, active_job

    rec, active_job = await run_in_threadpool(_work)
    if not rec:
        return PlainTextResponse("not found", status_code=404)
    summary = rec.pop("summary", None)
    tl_avail = bool(st.tracelight_url) and rec.get("trace_kind") == "nsys"
    tl_url = f"/tl/?path={quote(str(rec['trace']), safe='/')}" if (tl_avail and rec.get("trace")) else ""
    resp = dict(rec)
    resp["meta"] = dict(rec)
    resp["summary"] = summary
    resp["active_job"] = active_job
    resp["tracelight_available"] = tl_avail
    resp["tracelight_url"] = tl_url
    return JSONResponse(resp)


async def api_add(request):
    st = request.app.state
    try:
        entry = await request.json()
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)

    def _work():
        compare.add_strategy(st.manifest_path, entry)
        return compare.library(compare.load_manifest_safe(st.manifest_path), st.base, include_discovered=True, cache_root=st.cache_dir)

    try:
        data = await run_in_threadpool(_work)
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)
    return JSONResponse(data)


async def api_remove(request):
    st = request.app.state
    exp_id = request.path_params["id"]

    def _work():
        compare.remove_strategy(st.manifest_path, exp_id)
        return compare.library(compare.load_manifest_safe(st.manifest_path), st.base, include_discovered=True, cache_root=st.cache_dir)

    try:
        data = await run_in_threadpool(_work)
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)
    return JSONResponse(data)


async def api_jobs_analyze(request):
    st = request.app.state
    try:
        body = await request.json()
    except Exception as e:
        return JSONResponse({"error": f"Invalid JSON body: {e}"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "JSON object required"}, status_code=400)

    raw_target = body.get("target") or body.get("path")
    exp_id = body.get("exp_id") or body.get("id")
    force = bool(body.get("force", False))
    summary_only = bool(body.get("summary_only", False))
    what_if = bool(body.get("what_if", False))

    def _resolve():
        tp, rel = _resolve_target_any(st, rel_path=raw_target, exp_id=exp_id)
        if tp is None and raw_target:
            # Also try treating `target` as an exp_id (manifest or auto-discovered)
            tp, rel = _resolve_target_any(st, rel_path=None, exp_id=str(raw_target))
        return tp, rel

    target_path, rel_target = await run_in_threadpool(_resolve)
    if target_path is None or not target_path.exists():
        return JSONResponse({"error": f"trace not found: {raw_target or exp_id}"}, status_code=404)
    raw_trace = _resolve_raw_trace_from_target(target_path)
    if raw_trace is None:
        return JSONResponse({"error": "raw trace unavailable for cache-only entry"}, status_code=400)

    job = st.jobs.submit(
        target_path=raw_trace,
        rel_target=rel_target,
        force=force,
        summary_only=summary_only,
        what_if=what_if,
        cache_root=st.cache_dir,
        priority=PRIORITY_INTERACTIVE,
        reason="manual_force" if force else "manual_analyze",
    )
    if job is None:
        return JSONResponse({"error": "server shutting down"}, status_code=503)
    return JSONResponse(job)


async def api_job_status(request):
    job_id = request.path_params["job_id"]
    job = request.app.state.jobs.get(job_id)
    if job is None:
        return JSONResponse({"error": f"job not found: {job_id}"}, status_code=404)
    return JSONResponse(job)


async def api_jobs_list(request):
    return JSONResponse({"jobs": request.app.state.jobs.list_jobs()})


async def api_timeline(request):
    """Fast SQLite R-Tree window query endpoint (<50ms)."""
    st = request.app.state
    target_q = request.query_params.get("target") or request.query_params.get("path")
    exp_id = request.query_params.get("exp")
    if not target_q and not exp_id:
        return JSONResponse({"error": "target query parameter is required"}, status_code=400)

    try:
        lo_ms = float(request.query_params["lo_ms"])
        hi_ms = float(request.query_params["hi_ms"])
    except (KeyError, ValueError):
        return JSONResponse({"error": "valid numeric lo_ms and hi_ms parameters are required"}, status_code=400)
    if not (math.isfinite(lo_ms) and math.isfinite(hi_ms)) or hi_ms <= lo_ms:
        return JSONResponse({"error": "lo_ms and hi_ms must be finite with hi_ms > lo_ms"}, status_code=400)

    ranks_raw = (request.query_params.get("ranks") or request.query_params.get("rank") or "").strip()
    parsed_ranks: list[int] | None = None
    if ranks_raw and ranks_raw.lower() != "all":
        try:
            parsed_ranks = [int(tok.strip()) for tok in ranks_raw.split(",") if tok.strip()]
        except ValueError:
            return JSONResponse({"error": f"invalid ranks parameter: {ranks_raw!r}"}, status_code=400)

    try:
        px_width = max(200, min(8000, int(request.query_params.get("px_width", "1400"))))
        max_barriers = max(1, min(200, int(request.query_params.get("max_barriers", "32"))))
    except ValueError:
        return JSONResponse({"error": "px_width and max_barriers must be integers"}, status_code=400)

    def _work():
        tp, rel = _resolve_target_any(st, rel_path=target_q, exp_id=exp_id)
        if tp is None and target_q:
            tp, rel = _resolve_target_any(st, rel_path=None, exp_id=target_q)
        if tp is None:
            return ("not_found", None)
        tidx = eg_cache.find_timeline_index_path(tp, cache_root=st.cache_dir)
        if tidx is None:
            return ("no_index", rel)
        from profiler_rsi.execution_graph import timeline_index

        return (
            "ok",
            timeline_index.query_timeline_window(
                tidx,
                lo_ms,
                hi_ms,
                ranks=parsed_ranks,
                px_width=px_width,
                max_barriers=max_barriers,
            ),
        )

    try:
        status, data = await run_in_threadpool(_work)
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)

    if status == "not_found":
        return JSONResponse({"error": f"trace not found: {target_q or exp_id}"}, status_code=404)
    if status == "no_index":
        return JSONResponse(
            {"error": "timeline.sqlite index not built yet", "needs_ingest": True, "target": data},
            status_code=404,
        )
    return JSONResponse(data)


async def tl_proxy(request):
    """Reverse-proxy tracelight under /tl/, stripping its anti-framing headers."""
    st = request.app.state
    if not st.tracelight_url:
        return PlainTextResponse("tracelight not configured", status_code=404)
    rel = request.path_params.get("path", "").lstrip("/")
    url = f"{st.tracelight_url}/{rel}"
    if request.url.query:
        url += "?" + request.url.query
    try:
        if st.http is not None:
            r = await st.http.get(url)
        else:
            async with httpx.AsyncClient(timeout=httpx.Timeout(60.0), follow_redirects=True) as client:
                r = await client.get(url)
    except Exception as e:
        return PlainTextResponse(f"tracelight unreachable: {e}", status_code=502)
    headers = {k: v for k, v in r.headers.items() if k.lower() not in _HOP_BY_HOP}
    return Response(
        content=r.content,
        status_code=r.status_code,
        headers=headers,
        media_type=r.headers.get("content-type"),
    )


def _discover_execution_graph_items(base: Path, manifest_path: str, cache_root: str | Path | None = None) -> list[dict[str, Any]]:
    """Backward-compatible item list for ``/api/execution-graph/list`` built atop unified discovery."""
    m = compare.load_manifest_safe(manifest_path)
    lib = compare.library(m, base, include_discovered=True, cache_root=cache_root)
    items: list[dict[str, Any]] = []
    for rec in lib["strategies"]:
        rel = rec.get("target")
        if not rel:
            continue
        meas = rec.get("measured") or {}
        items.append({
            "rel_path": rel,
            "label": rec.get("label") or rel,
            "exp_id": rec["id"] if rec.get("source_origin") == "manifest" else None,
            "has_cache": bool(rec.get("has_execution_graph")),
            "indexed": bool(rec.get("indexed")),
            "legacy_cache": bool(rec.get("legacy_cache")),
            "has_timeline_index": bool(rec.get("has_timeline_index")),
            "ranks": list(range(rec.get("rank_count") or 0)),
            "rank_count": int(rec.get("rank_count") or 0),
            "span_ms": meas.get("total_ms"),
            "source_kind": rec.get("trace_kind"),
            "has_what_if": False,
        })
    items.sort(key=lambda x: (not x["has_cache"], -x["rank_count"], x["rel_path"]))
    return items


async def api_execution_graph_list(request):
    st = request.app.state
    items = await run_in_threadpool(_discover_execution_graph_items, st.base, st.manifest_path, st.cache_dir)
    return JSONResponse({"root": str(st.base), "items": items})


async def api_execution_graph_data(request):
    st = request.app.state
    rel = request.query_params.get("path") or request.query_params.get("target")
    exp_id = request.query_params.get("exp")
    compute = request.query_params.get("compute") in ("1", "true", "yes")
    what_if = request.query_params.get("what_if") in ("1", "true", "yes")
    target, resolved_rel = await run_in_threadpool(_resolve_target_any, st, rel, exp_id)
    if target is None or (
        not target.exists() and eg_cache.find_existing_cache_path(target, cache_root=st.cache_dir)[0] is None
    ):
        return JSONResponse({"error": f"trace not found: {resolved_rel or exp_id}"}, status_code=404)
    try:
        res = await run_in_threadpool(
            _load_or_compute_execution_graph, target, compute=compute, what_if=what_if, cache_root=st.cache_dir
        )
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)
    res["rel_path"] = resolved_rel
    return JSONResponse(res)


async def api_execution_graph_compare(request):
    st = request.app.state
    b_rel = request.query_params.get("base")
    c_rel = request.query_params.get("cand")
    b_exp = request.query_params.get("base_exp")
    c_exp = request.query_params.get("cand_exp")
    b_target, b_name = await run_in_threadpool(_resolve_target_any, st, b_rel, b_exp)
    c_target, c_name = await run_in_threadpool(_resolve_target_any, st, c_rel, c_exp)
    if b_target is None or c_target is None:
        return JSONResponse({"error": "both base and cand trace paths are required"}, status_code=400)
    b_exists = b_target.exists() or eg_cache.find_existing_cache_path(b_target, cache_root=st.cache_dir)[0] is not None
    c_exists = c_target.exists() or eg_cache.find_existing_cache_path(c_target, cache_root=st.cache_dir)[0] is not None
    if not b_exists or not c_exists:
        return JSONResponse({"error": "base or cand trace not found"}, status_code=404)
    try:
        b_res = await run_in_threadpool(_load_or_compute_execution_graph, b_target, compute=False, what_if=False, cache_root=st.cache_dir)
        c_res = await run_in_threadpool(_load_or_compute_execution_graph, c_target, compute=False, what_if=False, cache_root=st.cache_dir)
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)
    if b_res["status"] != "ok" or c_res["status"] != "ok":
        return JSONResponse({
            "status": "uncached",
            "base_status": b_res["status"],
            "cand_status": c_res["status"],
            "hint": "Both traces need indexed .rsi/summary.json caches first.",
        })
    payload = dict(c_res["payload"])
    payload["compare"] = await run_in_threadpool(
        eg_passes.compare_observations,
        b_res["payload"].get("observe") or {},
        c_res["payload"].get("observe") or {},
    )
    payload["title"] = f"{Path(b_name).name or b_name} vs {Path(c_name).name or c_name}"
    return JSONResponse({"status": "ok", "payload": payload})


async def api_execution_graph_report(request):
    st = request.app.state
    b_rel = request.query_params.get("base")
    b_exp = request.query_params.get("base_exp")
    c_rel = request.query_params.get("cand") or request.query_params.get("path") or request.query_params.get("target")
    c_exp = request.query_params.get("cand_exp") or request.query_params.get("exp")

    if (b_rel or b_exp) and (c_rel or c_exp) and (b_rel != c_rel or b_exp != c_exp):
        b_target, b_name = await run_in_threadpool(_resolve_target_any, st, b_rel, b_exp)
        c_target, c_name = await run_in_threadpool(_resolve_target_any, st, c_rel, c_exp)
        if b_target is None or c_target is None:
            return PlainTextResponse("not found", status_code=404)
        try:
            b_res = await run_in_threadpool(_load_or_compute_execution_graph, b_target, compute=False, what_if=False, cache_root=st.cache_dir)
            c_res = await run_in_threadpool(_load_or_compute_execution_graph, c_target, compute=False, what_if=False, cache_root=st.cache_dir)
        except Exception as e:
            return PlainTextResponse(f"error loading caches: {e}", status_code=500)
        if b_res["status"] != "ok" or c_res["status"] != "ok":
            return PlainTextResponse("traces not analyzed yet; analyze both first", status_code=409)
        payload = dict(c_res["payload"])
        payload["compare"] = await run_in_threadpool(
            eg_passes.compare_observations,
            b_res["payload"].get("observe") or {},
            c_res["payload"].get("observe") or {},
        )
        title = f"{Path(b_name).name or 'base'} vs {Path(c_name).name or 'cand'}"
        payload["title"] = title
        html_text = await run_in_threadpool(eg_report.render_html, payload, title=title)
        fname = _safe_download_filename(f"{Path(b_name).name or 'base'}_vs_{Path(c_name).name or 'cand'}", "_report.html")
        return HTMLResponse(html_text, headers={"Content-Disposition": f'attachment; filename="{fname}"'})

    target, resolved_rel = await run_in_threadpool(_resolve_target_any, st, c_rel, c_exp)
    if target is None or (
        not target.exists() and eg_cache.find_existing_cache_path(target, cache_root=st.cache_dir)[0] is None
    ):
        return PlainTextResponse("not found", status_code=404)
    try:
        res = await run_in_threadpool(_load_or_compute_execution_graph, target, compute=False, what_if=False, cache_root=st.cache_dir)
    except Exception as e:
        return PlainTextResponse(f"error loading cache: {e}", status_code=500)
    if res["status"] != "ok":
        return PlainTextResponse("trace not analyzed yet; analyze first", status_code=409)
    html_text = await run_in_threadpool(eg_report.render_html, res["payload"])
    fname = _safe_download_filename(resolved_rel, "_report.html")
    return HTMLResponse(
        html_text,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


def _build_overlay_file(
    target: Path,
    *,
    diagnose: bool,
    window_s: tuple[float, float] | None = None,
    force: bool = False,
    cache_root: str | Path | None = None,
) -> Path:
    raw_target = _resolve_raw_trace_from_target(target)
    if raw_target is None:
        raise ValueError("Cannot export Perfetto overlay without raw trace file")

    rsi_dir = eg_cache._resolve_writable_rsi_dir(raw_target, cache_root=cache_root)
    win_tag = f".w{window_s[0]:.3f}_{window_s[1]:.3f}" if window_s is not None else ""
    diag_tag = "diag" if diagnose else "nodiag"
    out = rsi_dir / f"overlay.{diag_tag}{win_tag}.json.gz"

    src_mtime_ns = int(eg_cache._source_fingerprint(raw_target).get("max_mtime_ns") or 0)
    if not force and out.is_file() and out.stat().st_size > 0 and out.stat().st_mtime_ns >= src_mtime_ns:
        return out

    inst = eg_cli.load_auto(raw_target, window_s=window_s)
    eg_export.write_perfetto_overlay(inst, out, run_diagnose=diagnose, window_s=window_s)
    return out


async def api_execution_graph_export_trace(request):
    st = request.app.state
    rel = request.query_params.get("path") or request.query_params.get("target")
    exp_id = request.query_params.get("exp")
    diagnose = request.query_params.get("diagnose", "1") in ("1", "true", "yes")
    force = request.query_params.get("force", "0") in ("1", "true", "yes")
    window_s: tuple[float, float] | None = None
    win_raw = request.query_params.get("window")
    if win_raw:
        parts = [p.strip() for p in win_raw.split(",")]
        if len(parts) != 2:
            return JSONResponse({"error": "window must be LO_S,HI_S"}, status_code=400)
        try:
            lo_s, hi_s = float(parts[0]), float(parts[1])
            if not (math.isfinite(lo_s) and math.isfinite(hi_s)) or hi_s <= lo_s:
                raise ValueError("hi must exceed lo")
            window_s = (lo_s, hi_s)
        except ValueError as e:
            return JSONResponse({"error": f"invalid window: {e}"}, status_code=400)

    target, resolved_rel = await run_in_threadpool(_resolve_target_any, st, rel, exp_id)
    if target is None or not target.exists():
        return PlainTextResponse("not found", status_code=404)
    try:
        out_path = await run_in_threadpool(
            _build_overlay_file,
            target,
            diagnose=diagnose,
            window_s=window_s,
            force=force,
            cache_root=st.cache_dir,
        )
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)
    fname = _safe_download_filename(resolved_rel, "_overlay.json.gz")
    return FileResponse(out_path, filename=fname, media_type="application/gzip")


async def download(request):
    base: Path = request.app.state.base
    target = _safe_target(base, request.query_params.get("path", ""))
    if target is None or not target.is_file():
        return PlainTextResponse("not found", status_code=404)
    fname = _safe_download_filename(target.name, default="trace")
    return FileResponse(target, filename=fname)


def build_app(
    out_dir,
    public_base,
    tracelight_url,
    manifest_path,
    *,
    cache_dir: str | Path | None = None,
    on_shutdown: Callable[[], None] | None = None,
    auto_index: bool = True,
    startup_scan_delay_s: float = 1.5,
    rescan_interval_s: float = 30.0,
) -> Starlette:
    base = Path(out_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    jobs = JobManager(max_workers=2)
    stop_watcher = threading.Event()

    def _bg_watcher_loop(st_obj) -> None:
        if stop_watcher.wait(max(0.0, float(startup_scan_delay_s))):
            return
        while not stop_watcher.is_set():
            try:
                m = compare.load_manifest_safe(st_obj.manifest_path)
                lib = compare.library(m, st_obj.base, include_discovered=True, cache_root=st_obj.cache_dir)
                _enqueue_background_upgrades(st_obj, lib.get("items") or [])
            except Exception:
                pass
            if rescan_interval_s <= 0 or stop_watcher.wait(float(rescan_interval_s)):
                return

    @asynccontextmanager
    async def _lifespan(app: Starlette):
        client = httpx.AsyncClient(timeout=httpx.Timeout(60.0), follow_redirects=True)
        app.state.http = client
        watcher_thread: threading.Thread | None = None
        if auto_index:
            watcher_thread = threading.Thread(
                target=_bg_watcher_loop,
                args=(app.state,),
                name="rsi-auto-indexer",
                daemon=True,
            )
            watcher_thread.start()
        try:
            yield
        finally:
            stop_watcher.set()
            await client.aclose()
            app.state.http = None
            jobs.shutdown()
            if watcher_thread is not None:
                watcher_thread.join(timeout=1.0)
            if on_shutdown is not None:
                try:
                    on_shutdown()
                except Exception:
                    pass

    app = Starlette(
        lifespan=_lifespan,
        routes=[
            Route("/", shell),
            Route("/api/meta", api_meta),
            Route("/api/library", api_library),
            Route("/api/compare", api_compare),
            Route("/api/exp", api_exp, methods=["GET"]),
            Route("/api/exp", api_add, methods=["POST"]),
            Route("/api/exp/{id:path}", api_exp, methods=["GET"]),
            Route("/api/exp/{id:path}", api_remove, methods=["DELETE"]),
            Route("/api/timeline", api_timeline, methods=["GET"]),
            Route("/api/jobs/analyze", api_jobs_analyze, methods=["POST"]),
            Route("/api/jobs/{job_id}", api_job_status, methods=["GET"]),
            Route("/api/jobs", api_jobs_list, methods=["GET"]),
            Route("/api/execution-graph/list", api_execution_graph_list),
            Route("/api/execution-graph/data", api_execution_graph_data),
            Route("/api/execution-graph/compare", api_execution_graph_compare),
            Route("/api/execution-graph/report", api_execution_graph_report),
            Route("/api/execution-graph/export-trace", api_execution_graph_export_trace),
            Route("/download", download),
            Route("/tl/{path:path}", tl_proxy, methods=["GET"]),
            Mount("/static", app=StaticFiles(directory=str(_STATIC)), name="static"),
        ],
    )
    app.state.base = base
    app.state.public_base = public_base.rstrip("/")
    app.state.manifest_path = str(manifest_path)
    app.state.tracelight_url = (tracelight_url or "").rstrip("/")
    app.state.cache_dir = str(cache_dir) if cache_dir else None
    app.state.http = None
    app.state.jobs = jobs
    app.state.auto_index = bool(auto_index)
    return app


def _default_host() -> str:
    import socket

    try:
        return socket.gethostbyname(socket.gethostname())
    except Exception:
        return "0.0.0.0"


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=0.2):
            return True
    except OSError:
        return False


def _maybe_start_managed_tracelight(out_dir: str, public_host: str = "127.0.0.1", port: int = 8737) -> tuple[str, Callable[[], None] | None]:
    """Auto-launch external ``tracelight serve`` on loopback if installed. Returns ``(url, stop_fn)``."""
    del public_host  # Always connect loopback since proxy runs on the same host
    if _port_open(port, "127.0.0.1"):
        return f"http://127.0.0.1:{port}", None
    tl_bin = tools.find_tool("tracelight")
    if not tl_bin:
        return "", None
    try:
        proc = subprocess.Popen(
            [tl_bin, "serve", "--root", str(Path(out_dir).resolve()), "--host", "127.0.0.1", "--port", str(port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return "", None

    stopped = False

    def _stop() -> None:
        nonlocal stopped
        if stopped:
            return
        stopped = True
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass

    atexit.register(_stop)
    for _ in range(20):
        if _port_open(port, "127.0.0.1"):
            return f"http://127.0.0.1:{port}", _stop
        if proc.poll() is not None:
            atexit.unregister(_stop)
            return "", None
        time.sleep(0.15)

    # Timed out: terminate child process so it does not leak in the background
    _stop()
    atexit.unregister(_stop)
    return "", None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="profiler_rsi.view")
    ap.add_argument("--dir", default="/root/paddlejob/workspace/env_run/outputs/profiler_rsi",
                    help="trace root (manifest trace paths are relative to this)")
    ap.add_argument("--manifest", default=str(_DEFAULT_MANIFEST), help="strategy-ladder manifest JSON")
    ap.add_argument("--cache-dir", default=os.environ.get("PROFILER_RSI_CACHE_DIR", ""),
                    help="optional fallback cache directory when --dir is read-only")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--public-host", default=os.environ.get("PROFILER_RSI_VIEW_HOST") or _default_host())
    ap.add_argument("--port", type=int, default=int(os.environ.get("PROFILER_RSI_VIEW_PORT", "8351")))
    ap.add_argument("--tracelight-url", default=os.environ.get("PROFILER_RSI_TRACELIGHT_URL", ""))
    ap.add_argument("--no-auto-tracelight", action="store_true", help="Do not auto-spawn local tracelight binary")
    args = ap.parse_args(argv)

    import uvicorn

    public = f"http://{args.public_host}:{args.port}"
    stop_tl: Callable[[], None] | None = None
    if args.tracelight_url:
        tl = args.tracelight_url
    elif not args.no_auto_tracelight:
        tl, stop_tl = _maybe_start_managed_tracelight(args.dir, args.public_host, 8737)
    else:
        tl = ""
    print(f"[profiler_rsi.view] {public} · manifest {args.manifest} · dir {args.dir} · tracelight {tl or 'off'}")
    app = build_app(
        args.dir,
        public,
        tl,
        args.manifest,
        cache_dir=args.cache_dir or None,
        on_shutdown=stop_tl,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
