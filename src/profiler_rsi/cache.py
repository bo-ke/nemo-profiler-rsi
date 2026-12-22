"""Unified cache façade for ``profiler_rsi`` (replaces legacy dual-cache split).

All trace formats (``.nsys-rep``, ``.sqlite``, ``.json[.gz]``, ``.jsonl``, or multi-rank
directories) ingest into the single hidden ``.rsi/`` directory:
  - ``summary.json`` (``schema_version = "rsi.v3"``, compact ``<220 KB``)
  - ``timeline.sqlite`` (pure-stdlib SQLite R-Tree index for ``<50 ms`` window queries)

Legacy ``.mgraph.json`` and ``.rsi-analysis.json`` sidecars remain readable via
``load_summary_nonblocking()`` so existing traces never break.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from profiler_rsi.mgraph import cache as mgraph_cache


def _is_chrome_or_mgraph(trace: Path) -> bool:
    """Return True if ``trace`` is a PyTorch Chrome trace, EventTracker JSONL, or MGraph cache."""
    if mgraph_cache.is_cache_file(trace):
        return True
    if trace.is_file():
        if mgraph_cache.is_overlay_file(trace) or trace.name.lower().endswith(".rsi-analysis.json"):
            return False
        nm = trace.name.lower()
        return nm.endswith(".json") or nm.endswith(".json.gz") or nm.endswith(".jsonl")
    if trace.is_dir():
        has_nsys = any(
            f.is_file() and not f.name.startswith(".") and (f.name.endswith(".nsys-rep") or f.name.endswith(".sqlite"))
            for f in trace.iterdir()
        )
        if has_nsys:
            return False
        if (trace / mgraph_cache.RSI_DIR_NAME / mgraph_cache.SUMMARY_NAME).is_file():
            return True
        if (trace / mgraph_cache.DIR_CACHE_NAME).is_file():
            return True
        return any(
            mgraph_cache.is_raw_chrome_trace_file(f)
            or (f.is_file() and not f.name.startswith(".") and f.name.lower().endswith(".jsonl"))
            for f in trace.iterdir()
        )
    return False


def _compat_to_legacy_shape(payload: dict[str, Any], trace_name: str = "") -> dict[str, Any]:
    """Expose unified ``analysis_compat`` alongside legacy ``overlap/kernels/streams`` keys."""
    ac = mgraph_cache.ensure_analysis_compat(payload)
    obs = payload.get("observe") if isinstance(payload.get("observe"), dict) else {}
    summ = obs.get("summary") if isinstance(obs.get("summary"), dict) else {}
    kh = obs.get("kernel_hotspots") if isinstance(obs.get("kernel_hotspots"), dict) else {}
    n_ranks = max(1, int(ac.get("rank_count") or 1))

    total_ms = float(ac.get("total_ms") or 0.0)
    span_s = total_ms / 1e3
    gpu_active_ms = float(ac.get("gpu_active_ms") or 0.0)
    idle_ms = float(ac.get("idle_ms") or 0.0)
    idle_pct = round(100.0 * idle_ms / total_ms, 2) if total_ms > 0 else 0.0
    comm_total_s = float(ac.get("comm_total_ms") or 0.0) / 1e3
    comm_exposed_s = float(ac.get("comm_exposed_ms") or 0.0) / 1e3
    comm_hidden_s = max(0.0, comm_total_s - comm_exposed_s)
    exposed_of_span_pct = round(100.0 * comm_exposed_s / span_s, 2) if span_s > 0 else 0.0

    raw_launches = int(summ.get("kernel_events") or 0)
    total_launches = max(1, round(raw_launches / n_ranks)) if raw_launches > 0 else 0
    total_kernel_s = float(kh.get("total_kernel_ms") or 0.0) / (1e3 * n_ranks)
    if total_kernel_s <= 0.0 and gpu_active_ms > 0.0:
        total_kernel_s = gpu_active_ms / 1e3

    cats = ac.get("categories") if isinstance(ac.get("categories"), list) else []
    by_category = [
        {
            "key": str(c.get("key") or "other"),
            "category": str(c.get("label_zh") or c.get("label_en") or c.get("key") or "其它"),
            "time_pct": float(c.get("pct_of_gpu") or c.get("pct_of_span") or 0.0),
            "total_ms": float(c.get("total_ms") or 0.0),
        }
        for c in cats
        if isinstance(c, dict)
    ]

    by_time = []
    for r in (ac.get("top_kernels") or [])[:20]:
        if not isinstance(r, dict):
            continue
        raw_cnt = int(r.get("count") or 0)
        active_rk = max(1, int(r.get("active_ranks") or n_ranks))
        pct = r.get("pct_of_gpu")
        if pct is None:
            pct = r.get("pct_of_total_kernel_ms")
        if pct is None:
            pct = r.get("pct_of_total")
        if pct is None:
            pct = r.get("time_pct")
        by_time.append(
            {
                "name": str(r.get("name") or ""),
                "count": max(1, round(raw_cnt / active_rk)) if raw_cnt > 0 else 0,
                "avg_us": float(r.get("mean_us") or r.get("avg_us") or 0.0),
                "time_pct": float(pct or 0.0),
                "category": str(r.get("label_zh") or r.get("category_zh") or r.get("category") or "其它"),
                "category_l1": str(r.get("l1") or r.get("category_l1") or ""),
            }
        )

    raw_streams = ac.get("streams") if isinstance(ac.get("streams"), list) and ac.get("streams") else []
    if raw_streams:
        streams_raw = [
            {
                **x,
                "gpu_time_s": round(
                    float(x["gpu_time_s"])
                    if x.get("gpu_time_s") is not None
                    else float(x.get("gpu_time_ms") or 0.0) / 1e3,
                    4,
                ),
            }
            for x in raw_streams
            if isinstance(x, dict)
        ]
    else:
        streams_raw = [{"stream": "gpu_total", "gpu_time_s": round(total_kernel_s, 3)}]
    return {
        "trace": trace_name or str(payload.get("title") or ""),
        "session": n_ranks > 1,
        "source_engine": "mgraph",
        "trace_kind": payload.get("trace_kind"),
        "schema_version": payload.get("schema_version"),
        "has_timeline_index": bool(payload.get("has_timeline_index")),
        "analysis_compat": ac,
        "overlap": {
            "span_s": round(span_s, 3),
            "busy_s": round(gpu_active_ms / 1e3, 3),
            "idle_pct": idle_pct,
            "comm_total_s": round(comm_total_s, 3),
            "exposed_s": round(comm_exposed_s, 3),
            "hidden_s": round(comm_hidden_s, 3),
            "exposed_of_span_pct": exposed_of_span_pct,
        },
        "kernels": {
            "total_count": total_launches,
            "total_time_s": round(total_kernel_s, 3),
            "distinct": int(kh.get("unique_kernels") or len(by_time)),
            "by_category": by_category,
            "by_time": by_time,
        },
        "streams": {"streams": streams_raw},
    }


def cache_path(trace: Path, *, cache_root: str | Path | None = None) -> Path:
    """Return unified ``.rsi/summary.json`` path for ``trace``."""
    return mgraph_cache.default_cache_path(trace, cache_root=cache_root)


def legacy_rsi_analysis_path(trace: Path) -> Path:
    trace = Path(trace)
    if trace.is_dir():
        return trace / ".rsi-analysis.json"
    return trace.with_name(trace.name + ".rsi-analysis.json")


def is_fresh(trace, *, cache_root: str | Path | None = None) -> bool:
    trace = Path(trace)
    if not trace.exists():
        return False
    if mgraph_cache.has_cache_name(trace):
        return trace.is_file()
    cp = mgraph_cache.default_cache_path(trace, cache_root=cache_root)
    if mgraph_cache.is_cache_fresh(cp, trace) is not None:
        return True
    fb = mgraph_cache.fallback_rsi_dir(trace, cache_root=cache_root) / mgraph_cache.SUMMARY_NAME
    return mgraph_cache.is_cache_fresh(fb, trace) is not None


def load_summary_nonblocking(
    trace: str | Path,
    *,
    cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Read an existing unified ``.rsi/summary.json`` or legacy cache WITHOUT ever blocking to parse raw traces.

    Returns a dict:
      ``{"status": "indexed"|"legacy"|"unindexed"|"missing"|"error",
         "payload": dict|None, "legacy_analysis": dict|None,
         "cache_path": Path|None, "has_timeline_index": bool, "stale": bool, "error": str|None}``
    """
    p = Path(trace)
    tidx = mgraph_cache.find_timeline_index_path(p, cache_root=cache_root)
    cpath, is_legacy = mgraph_cache.find_existing_cache_path(p, cache_root=cache_root)
    if cpath is not None:
        try:
            payload = mgraph_cache.load_cache(cpath)
            if is_legacy:
                is_fresh_v3, stale_reason = False, "legacy_cache"
            else:
                is_fresh_v3, stale_reason, _ = mgraph_cache.cache_freshness_status(
                    cpath,
                    p,
                    payload=payload,
                )
            try:
                c_rev = int(payload.get("cache_rev") or 0)
            except (TypeError, ValueError):
                c_rev = 0
            return {
                "status": "legacy" if is_legacy else "indexed",
                "payload": payload,
                "legacy_analysis": None,
                "cache_path": cpath,
                "has_timeline_index": tidx is not None,
                "stale": not is_fresh_v3,
                "stale_reason": stale_reason,
                "cache_rev": c_rev,
                "error": None,
            }
        except Exception as exc:
            return {
                "status": "error",
                "payload": None,
                "legacy_analysis": None,
                "cache_path": cpath,
                "has_timeline_index": False,
                "stale": True,
                "stale_reason": "corrupt",
                "cache_rev": 0,
                "error": f"{type(exc).__name__}: {exc}",
            }

    # Fallback: legacy .rsi-analysis.json sidecar (for pre-migration nsys traces)
    if not mgraph_cache.has_cache_name(p):
        side = legacy_rsi_analysis_path(p)
        if side.is_file():
            try:
                raw = json.loads(side.read_text(encoding="utf-8"))
                return {
                    "status": "legacy",
                    "payload": None,
                    "legacy_analysis": raw,
                    "cache_path": side,
                    "has_timeline_index": False,
                    "stale": True,
                    "error": None,
                }
            except Exception as exc:
                return {
                    "status": "error",
                    "payload": None,
                    "legacy_analysis": None,
                    "cache_path": side,
                    "has_timeline_index": False,
                    "stale": True,
                    "error": f"{type(exc).__name__}: {exc}",
                }

    if p.exists():
        return {
            "status": "unindexed",
            "payload": None,
            "legacy_analysis": None,
            "cache_path": None,
            "has_timeline_index": False,
            "stale": False,
            "error": None,
        }
    return {
        "status": "missing",
        "payload": None,
        "legacy_analysis": None,
        "cache_path": None,
        "has_timeline_index": False,
        "stale": False,
        "error": None,
    }


def analyze_all(
    trace,
    force: bool = False,
    *,
    summary_only: bool = False,
    cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Unified ingest entry point for any trace/session directory (writes ``.rsi/``)."""
    p = Path(trace)
    res = mgraph_cache.ingest_trace(
        p,
        force=force,
        build_timeline=not summary_only,
        cache_root=cache_root,
    )
    return _compat_to_legacy_shape(res["payload"], p.name)
