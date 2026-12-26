"""Agent-RSI ergonomic & programmatic interface over unified ``.rsi/`` caches.

Provides three sub-second, token-budgeted, pure-stdlib commands built directly on
``.rsi/{summary.json, timeline.sqlite}`` (produced by ``profiler_rsi ingest``):

- ``brief`` (``rsi.brief.v1``): token-budgeted diagnostic brief with 100%-conserved
  wall-clock budget, ROI-ranked optimization opportunities, top kernels, PG comm
  breakdown, and explicit anti-hallucination caveats.
- ``query`` (``rsi.query.v1``): sub-50ms windowed drill-down & aggregation directly
  over ``.rsi/timeline.sqlite`` R-Tree index without re-parsing raw traces.
- ``diff`` (``rsi.diff.v1``): keep/discard decision diff between baseline and
  candidate runs with causal waterfall, wins, regressions, and cross-format caveats.

Exit codes:
  0 = success
  2 = invalid arguments / missing file / corrupt cache
  3 = target exists but is not indexed (or missing timeline.sqlite); run
      ``profiler_rsi ingest <target>`` first (or pass ``--ingest`` where supported).

Pure Python stdlib (zero external dependencies).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

from profiler_rsi import cache as top_cache
from profiler_rsi import taxonomy
from profiler_rsi.execution_graph import cache as eg_cache
from profiler_rsi.execution_graph import passes as eg_passes
from profiler_rsi.execution_graph import timeline_index as tindex

EXIT_OK = 0
EXIT_BAD_ARGS = 2
EXIT_NOT_INDEXED = 3

BRIEF_SCHEMA = "rsi.brief.v1"
QUERY_SCHEMA = "rsi.query.v1"
DIFF_SCHEMA = "rsi.diff.v1"

_LANE_NAME_TO_CODE = {
    "compute": tindex.LANE_COMPUTE,
    "comm": tindex.LANE_COMM,
    "h2d": tindex.LANE_H2D,
    "d2h": tindex.LANE_D2H,
    "dma_other": tindex.LANE_DMA_OTHER,
}
_LANE_CODE_TO_NAME = {v: k for k, v in _LANE_NAME_TO_CODE.items()}

_COMPUTE_EXCLUDED_CATS = frozenset({"Comm", "Memcpy_DtoH", "Memcpy_HtoD", "Memcpy_DtoD", "Memcpy", "Memset"})
_INIT_TEARDOWN_RE = re.compile(
    r"(ncclCommInit|cuInit|cudaFree|cudaMalloc|ncclCommDestroy|init_process_group|cudaStreamCreate|cudaEventCreate)",
    re.IGNORECASE,
)


def _clean_op_regex(raw_name: str, max_len: int = 44) -> str:
    """Return a clean, token-aligned regex stem matching ``raw_name`` (no mid-word chop)."""
    s = str(raw_name or "").strip()
    if not s:
        return ""
    # Strip leading C++ qualifiers and template/arg lists to isolate the core symbol stem
    stem = re.sub(r"^(?:void|__global__|static)\s+", "", s)
    stem = stem.split("(", 1)[0].split("<", 1)[0].strip()
    if "::" in stem and len(stem) > max_len:
        stem = stem.split("::")[-1]
    if not stem:
        stem = s
    if len(stem) > max_len:
        cut = stem[:max_len]
        # Prefer trimming at an underscore or whitespace boundary (never mid-word)
        last_sep = max(cut.rfind("_"), cut.rfind(" "), cut.rfind(":"))
        if last_sep >= 12:
            stem = cut[:last_sep]
        else:
            stem = cut
    pat = re.escape(stem)
    if re.search(pat, s):
        return pat
    m = re.search(r"[A-Za-z_][A-Za-z0-9_]{5,}", s)
    if m:
        return re.escape(m.group(0)[:max_len])
    return re.escape(s[:max_len])


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _r3(val: float) -> float:
    return round(float(val), 3)


def _r2(val: float) -> float:
    return round(float(val), 2)


def _safe_float(obj: Any, *keys: str, default: float = 0.0) -> float:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    if cur is None:
        return default
    try:
        return float(cur)
    except (TypeError, ValueError):
        return default


def _shell_quote(text: str) -> str:
    s = str(text)
    if re.fullmatch(r"[A-Za-z0-9_./:=+-]+", s):
        return s
    return "'" + s.replace("'", "'\"'\"'") + "'"


def _truncate_str(text: str, max_len: int) -> str:
    s = str(text or "")
    if len(s) <= max_len:
        return s
    return s[: max(1, max_len - 1)] + "…"


def _compact_run_meta(rm: Any) -> dict[str, Any]:
    if not isinstance(rm, dict) or not rm:
        return {}
    keep_keys = ("run_id", "label", "sub", "git_sha", "step_window", "topology", "config", "perf")
    out: dict[str, Any] = {}
    for k in keep_keys:
        if k in rm and rm[k] not in (None, "", {}, []):
            out[k] = rm[k]
    rh = rm.get("rank_hosts")
    if isinstance(rh, dict) and rh:
        if len(rh) <= 8:
            out["rank_hosts"] = rh
        else:
            out["rank_host_count"] = len(rh)
    return out


def _clock_alignment_mode(payload: dict[str, Any], n_ranks: int) -> str:
    obs = payload.get("observe") if isinstance(payload.get("observe"), dict) else {}
    summ = obs.get("summary") if isinstance(obs.get("summary"), dict) else {}
    flags = summ.get("flags") if isinstance(summ.get("flags"), dict) else {}
    co = obs.get("comm_overlap") if isinstance(obs.get("comm_overlap"), dict) else {}
    if n_ranks <= 1 or co.get("single_rank_no_rendezvous") or flags.get("single_rank_no_rendezvous"):
        return "single_rank"
    if co.get("clock_unaligned_no_rendezvous") or flags.get("clock_unaligned_no_rendezvous"):
        return "unaligned"
    if flags.get("clock_alignment_mode"):
        return str(flags["clock_alignment_mode"])
    tk = str(payload.get("trace_kind") or summ.get("trace_kind") or "")
    if tk == "torch_chrome":
        return "base_time_ns"
    if tk == "nsys":
        return "nvtx_clock_anchor"
    return "shared_clock"


_AUTO_INGEST_MAX_BYTES = 20 * 1024 * 1024  # Auto-ingest small traces (<=20MB, ~<3s) unless --no-ingest


def _estimate_raw_trace_bytes(p: Path) -> int:
    try:
        if p.is_file():
            return int(p.stat().st_size)
        if p.is_dir():
            total = 0
            for child in p.iterdir():
                if child.is_file() and not child.name.startswith("."):
                    low = child.name.lower()
                    if low.endswith((".nsys-rep", ".sqlite", ".json", ".json.gz", ".jsonl")):
                        total += int(child.stat().st_size)
            return total
    except OSError:
        pass
    return _AUTO_INGEST_MAX_BYTES + 1


def _load_or_ingest_summary(
    target: str,
    *,
    cache_dir: str | None = None,
    allow_ingest: bool = False,
    no_ingest: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, int]:
    """Load cached ``summary.json`` non-blockingly; auto-ingest small traces or when ``--ingest`` is set.

    Returns ``(payload, status_info, exit_code)``.
    """
    p = Path(target)
    info = top_cache.load_summary_nonblocking(p, cache_root=cache_dir)
    st = info["status"]
    if st in ("indexed", "legacy") and isinstance(info.get("payload"), dict):
        if allow_ingest and info.get("stale") and p.exists() and not eg_cache.has_cache_name(p):
            pass
        else:
            return info["payload"], info, EXIT_OK
    if st == "legacy" and info.get("legacy_analysis") is not None and not allow_ingest:
        _err(
            f"error: {target} only has a legacy .rsi-analysis.json sidecar (not unified .rsi/summary.json).\n"
            f"hint: run `profiler_rsi ingest {_shell_quote(target)}` to build unified .rsi/ cache."
        )
        return None, info, EXIT_NOT_INDEXED
    if st == "missing":
        _err(f"error: target path does not exist: {target}")
        return None, info, EXIT_BAD_ARGS
    if st == "error" and not allow_ingest:
        _err(f"error: failed to load cache for {target}: {info.get('error')}")
        return None, info, EXIT_BAD_ARGS

    raw_bytes = _estimate_raw_trace_bytes(p)
    should_ingest = bool(allow_ingest) or (not no_ingest and st == "unindexed" and raw_bytes <= _AUTO_INGEST_MAX_BYTES)
    if not should_ingest:
        _err(
            f"error: target is not indexed yet: {target} ({raw_bytes / (1024 * 1024):.1f} MB)\n"
            f"hint: run `profiler_rsi ingest {_shell_quote(target)}` first "
            f"(or re-run with `--ingest` to opt in)."
        )
        return None, info, EXIT_NOT_INDEXED

    def _prog(stage: str, pct: int, msg: str) -> None:
        _err(f"[ingest {pct:3d}%] {stage}: {msg}")

    try:
        res = eg_cache.ingest_trace(
            p,
            cache_root=cache_dir,
            build_timeline=True,
            force=bool(info.get("stale")),
            progress_cb=_prog,
        )
    except Exception as exc:
        _err(f"error: ingest failed for {target}: {type(exc).__name__}: {exc}")
        return None, info, EXIT_BAD_ARGS

    payload = res.get("payload")
    tpath = res.get("timeline_path")
    new_info = {
        "status": "indexed",
        "payload": payload,
        "cache_path": res.get("summary_path"),
        "has_timeline_index": bool(tpath is not None and Path(tpath).is_file()),
        "stale": False,
        "stale_reason": None,
        "cache_rev": eg_cache.CACHE_REV,
        "error": None,
    }
    return payload, new_info, EXIT_OK


def _extract_wall_clock_budget(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute 100%-conserved per-rank wall-clock budget from ``summary.json``."""
    ac = eg_cache.ensure_analysis_compat(payload)
    obs = payload.get("observe") if isinstance(payload.get("observe"), dict) else {}
    summ = obs.get("summary") if isinstance(obs.get("summary"), dict) else {}
    mo = obs.get("module_overlap") if isinstance(obs.get("module_overlap"), dict) else {}
    wo = mo.get("wall_overlap") if isinstance(mo.get("wall_overlap"), dict) else {}
    co = obs.get("comm_overlap") if isinstance(obs.get("comm_overlap"), dict) else {}
    hs = obs.get("host_submission_stalls") if isinstance(obs.get("host_submission_stalls"), dict) else {}

    ranks = summ.get("ranks") if isinstance(summ.get("ranks"), list) else []
    n_ranks = max(1, int(ac.get("rank_count") or len(ranks) or 1))

    if wo:
        step_ms = float(wo.get("span_ms") or ac.get("total_ms") or summ.get("step_span_ms") or 0.0)
        pure_compute_ms = float(wo.get("compute_only_ms") or 0.0)
        overlap_ms = float(wo.get("compute_comm_overlap_ms") or 0.0) + float(wo.get("compute_dma_overlap_ms") or 0.0)
        exposed_comm_ms = float(wo.get("comm_only_exposed_ms") or 0.0)
        exposed_dma_ms = float(wo.get("dma_only_exposed_ms") or 0.0)
        idle_ms = float(wo.get("gpu_idle_ms") or 0.0)
        gpu_busy_pct = float(wo.get("gpu_busy_pct") or (100.0 * max(0.0, step_ms - idle_ms) / step_ms if step_ms > 0 else 0.0))
    else:
        step_ms = float(ac.get("total_ms") or summ.get("step_span_ms") or 0.0)
        idle_ms = float(ac.get("idle_ms") or 0.0)
        gpu_active_ms = max(0.0, step_ms - idle_ms)
        gpu_busy_pct = float(ac.get("gpu_busy_pct") or (100.0 * gpu_active_ms / step_ms if step_ms > 0 else 0.0))
        exposed_comm_ms = float(ac.get("comm_exposed_ms") or 0.0)
        comm_total_ms = float(ac.get("comm_total_ms") or 0.0)
        overlap_ms = max(0.0, comm_total_ms - exposed_comm_ms)
        exposed_dma_ms = float(ac.get("dma_exposed_ms") or 0.0)
        pure_compute_ms = max(0.0, step_ms - idle_ms - exposed_comm_ms - exposed_dma_ms - overlap_ms)

    # Comm wait vs body (per-rank)
    comm_by_kind = co.get("comm_by_kind") if isinstance(co.get("comm_by_kind"), dict) else {}
    comm_wait_ms = sum(
        float(v.get("barrier_wait_per_rank_ms") or 0.0)
        for v in comm_by_kind.values()
        if isinstance(v, dict)
    )
    comm_body_ms = sum(
        float(v.get("comm_body_per_rank_ms") or 0.0)
        for v in comm_by_kind.values()
        if isinstance(v, dict)
    )

    # Host / sync stall portion of GPU idle (normalized to per-rank scale!)
    host_sync_stall_ms = 0.0
    if hs.get("applicable"):
        if hs.get("host_submission_stall_per_rank_ms") is not None:
            raw_per_rk = float(hs.get("host_submission_stall_per_rank_ms") or 0.0) + float(
                hs.get("device_sync_idle_per_rank_ms") or 0.0
            )
            host_sync_stall_ms = min(idle_ms, raw_per_rk) if idle_ms > 0 else raw_per_rk
        else:
            hs_span = float(hs.get("gpu_span_ms") or 0.0)
            denom = max(1, round(hs_span / step_ms)) if (step_ms > 0 and hs_span > 0) else n_ranks
            raw_hs = float(hs.get("host_submission_stall_ms") or 0.0) + float(hs.get("device_sync_idle_ms") or 0.0)
            host_sync_stall_ms = min(idle_ms, raw_hs / denom) if idle_ms > 0 else (raw_hs / denom)

    return {
        "step_ms": _r3(step_ms),
        "gpu_busy_pct": _r2(gpu_busy_pct),
        "pure_compute_ms": _r3(pure_compute_ms),
        "overlap_ms": _r3(overlap_ms),
        "exposed_comm_ms": _r3(exposed_comm_ms),
        "comm_wait_ms": _r3(comm_wait_ms),
        "comm_body_ms": _r3(comm_body_ms),
        "exposed_dma_ms": _r3(exposed_dma_ms),
        "host_sync_stall_ms": _r3(host_sync_stall_ms),
        "idle_ms": _r3(idle_ms),
    }


def _collect_pg_barriers(
    obs: dict[str, Any],
    *,
    step_ms: float = 0.0,
) -> tuple[dict[str, int | None], dict[str, tuple[float, float]]]:
    """Return ``(pg -> straggler_rank, pg -> (best_t_ms, wait_ms))`` prioritizing steady-state barriers."""
    co = obs.get("comm_overlap") if isinstance(obs.get("comm_overlap"), dict) else {}
    sw = obs.get("overlap_swimlane") if isinstance(obs.get("overlap_swimlane"), dict) else {}
    if step_ms <= 0.0:
        wo = (obs.get("module_overlap") or {}).get("wall_overlap") or {}
        step_ms = float(wo.get("span_ms") or (obs.get("summary") or {}).get("step_span_ms") or 0.0)

    def _is_steady(t_ms: float) -> int:
        if step_ms <= 0.0:
            return 1
        return 1 if (0.01 * step_ms <= t_ms <= 0.98 * step_ms) else 0

    barriers: list[dict[str, Any]] = []
    # 1. Authoritative per-PG worst_barrier emitted by passes.comm_overlap (already steady-state prioritized)
    comm_by_pg = co.get("comm_by_pg") if isinstance(co.get("comm_by_pg"), dict) else {}
    pg_best_key: dict[str, tuple[int, float]] = {}
    pg_best_t: dict[str, tuple[float, float]] = {}
    straggler_from_wb: dict[str, int] = {}
    for pg, row in comm_by_pg.items():
        if not isinstance(row, dict):
            continue
        wb = row.get("worst_barrier")
        if isinstance(wb, dict) and wb.get("t_ms") is not None:
            t_val = float(wb["t_ms"])
            w = float(wb.get("wait_ms") or 0.0)
            d = float(wb.get("dur_ms") or 0.0)
            score = w * 1.5 + d
            pg_best_key[str(pg)] = (_is_steady(t_val), score)
            pg_best_t[str(pg)] = (t_val, score)
            if wb.get("straggler_rank") is not None:
                try:
                    straggler_from_wb[str(pg)] = int(wb["straggler_rank"])
                except (TypeError, ValueError):
                    pass

    # 2. Swimlane minimap & focus barriers (backward compat for caches without worst_barrier)
    mm = sw.get("minimap") if isinstance(sw.get("minimap"), dict) else {}
    if isinstance(mm.get("top_barriers"), list):
        barriers.extend(b for b in mm["top_barriers"] if isinstance(b, dict))
    foc = sw.get("focus") if isinstance(sw.get("focus"), dict) else {}
    if isinstance(foc.get("barriers"), list):
        barriers.extend(b for b in foc["barriers"] if isinstance(b, dict))

    pg_rank_steady: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    pg_rank_all: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for b in barriers:
        pg = str(b.get("pg") or "")
        if not pg:
            continue
        w = float(b.get("wait_ms") or 0.0)
        d = float(b.get("dur_ms") or 0.0)
        score = w * 1.5 + d
        t_raw = b.get("t_ms")
        t_val = float(t_raw) if t_raw is not None else -1.0
        steady = _is_steady(t_val) if t_raw is not None else 1
        sr = b.get("straggler_rank")
        if sr is not None:
            try:
                sr_i = int(sr)
                pg_rank_all[pg][sr_i] += max(score, 0.01)
                if steady:
                    pg_rank_steady[pg][sr_i] += max(score, 0.01)
            except (TypeError, ValueError):
                pass
        if t_raw is not None:
            cand_key = (steady, score)
            prev_key = pg_best_key.get(pg)
            if prev_key is None or cand_key > prev_key:
                pg_best_key[pg] = cand_key
                pg_best_t[pg] = (t_val, score)

    straggler_by_pg: dict[str, int | None] = {}
    for pg in set(pg_rank_all) | set(straggler_from_wb):
        weights = pg_rank_steady.get(pg) or pg_rank_all.get(pg)
        if pg in straggler_from_wb and not pg_rank_steady.get(pg):
            straggler_by_pg[pg] = straggler_from_wb[pg]
        elif weights:
            straggler_by_pg[pg] = max(weights.items(), key=lambda kv: kv[1])[0]
        elif pg in straggler_from_wb:
            straggler_by_pg[pg] = straggler_from_wb[pg]
    return straggler_by_pg, pg_best_t


def _clamp_window(center_ms: float, half_ms: float, step_ms: float) -> list[float]:
    if step_ms <= 0:
        return [0.0, 0.0]
    lo = max(0.0, center_ms - half_ms)
    hi = min(step_ms, center_ms + half_ms)
    if hi <= lo:
        lo, hi = 0.0, step_ms
    return [_r2(lo), _r2(hi)]


def _default_focus_window(obs: dict[str, Any], step_ms: float) -> list[float]:
    sw = obs.get("overlap_swimlane") if isinstance(obs.get("overlap_swimlane"), dict) else {}
    fw = sw.get("focus_window") if isinstance(sw.get("focus_window"), dict) else {}
    lo = fw.get("lo_ms")
    hi = fw.get("hi_ms")
    if lo is not None and hi is not None and float(hi) > float(lo):
        return [_r2(float(lo)), _r2(float(hi))]
    return [0.0, _r2(min(step_ms, 1000.0))] if step_ms > 0 else [0.0, 0.0]


def _extract_what_if_lookup(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = payload.get("what_if") or payload.get("what_if_presets") or []
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(rows, list):
        return out
    for r in rows:
        if isinstance(r, dict) and r.get("ok") and r.get("transform"):
            out[str(r["transform"])] = r
    return out


def _find_kernel_what_if(kname: str, what_if_map: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    short38 = kname if len(kname) <= 38 else kname[:35] + "..."
    for spec, row in what_if_map.items():
        if spec.startswith("scale_kernel(") and (short38 in spec or kname[:24] in spec):
            return row
    return None


def _build_top_kernels(
    obs: dict[str, Any],
    what_if_map: dict[str, dict[str, Any]],
    *,
    n_ranks: int = 1,
    limit: int = 8,
    max_raw_len: int = 120,
) -> list[dict[str, Any]]:
    kh = obs.get("kernel_hotspots") if isinstance(obs.get("kernel_hotspots"), dict) else {}
    cp = obs.get("critical_path") if isinstance(obs.get("critical_path"), dict) else {}
    cp_len_ms = float(cp.get("path_length_ms") or 0.0)
    hotspots = kh.get("hotspots") if isinstance(kh.get("hotspots"), list) else []

    out: list[dict[str, Any]] = []
    for row in hotspots[:limit]:
        if not isinstance(row, dict):
            continue
        raw_full = str(row.get("name") or "")
        cat_raw = str(row.get("category") or "Other")
        l1 = taxonomy.l1_from_category(cat_raw)
        if l1 == "other" and cat_raw in ("", "Other"):
            l1 = taxonomy.classify_kernel_l1(raw_full)
        short_lbl = taxonomy.short_kernel_label(raw_full, cat_raw)
        per_rank_ms = float(row.get("per_rank_ms") or 0.0)
        on_cp_ms = float(row.get("on_critical_path_ms") or 0.0)
        pct_gpu = float(row.get("pct_of_total_kernel_ms") or 0.0)
        cp_share = _r2(100.0 * on_cp_ms / cp_len_ms) if cp_len_ms > 0 else 0.0
        skew = _r2(float(row.get("rank_skew_ratio") or 1.0))
        raw_cnt = int(row.get("count") or 0)
        active_rk = max(1, int(row.get("active_ranks") or n_ranks or 1))
        calls_per_rank: int | float = (
            raw_cnt // active_rk if (raw_cnt % active_rk == 0) else round(raw_cnt / active_rk, 1)
        )
        mean_us = _r2(float(row.get("mean_us") or 0.0))

        # Grounded 2x speedup upper-bound saving on critical path (or scaled from What-If preset)
        wi = _find_kernel_what_if(raw_full, what_if_map)
        if wi is not None:
            # preset is *0.70 (30% reduction); scale linearly to 50% (2x), capped at 0.5*per_rank_ms
            wi_save = float(wi.get("saved_ms") or 0.0)
            save_2x = min(0.5 * per_rank_ms, wi_save * (0.5 / 0.3))
        elif cp_len_ms > 0:
            save_2x = 0.5 * min(on_cp_ms, per_rank_ms)
        else:
            save_2x = 0.5 * per_rank_ms

        out.append(
            {
                "short_label": short_lbl,
                "raw_name": _truncate_str(raw_full, max_raw_len),
                "l1": l1,
                "total_ms": _r3(per_rank_ms),
                "calls_per_rank": calls_per_rank,
                "mean_us": mean_us,
                "pct_gpu": _r2(pct_gpu),
                "cp_share": cp_share,
                "skew": skew,
                "what_if_2x_save_ms": _r3(save_2x),
            }
        )
    return out


def _build_comm_pgs(
    obs: dict[str, Any],
    straggler_by_pg: dict[str, int | None],
    *,
    allow_straggler: bool,
    limit: int = 8,
) -> list[dict[str, Any]]:
    co = obs.get("comm_overlap") if isinstance(obs.get("comm_overlap"), dict) else {}
    src = co.get("comm_by_pg") or co.get("comm_by_kind") or {}
    if not isinstance(src, dict):
        return []
    items = sorted(
        ((str(k), v) for k, v in src.items() if isinstance(v, dict)),
        key=lambda kv: float(kv[1].get("raw_per_rank_ms") or 0.0),
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    for pg, v in items[:limit]:
        w_ms = float(v.get("barrier_wait_per_rank_ms") or 0.0)
        b_ms = float(v.get("comm_body_per_rank_ms") or 0.0)
        tot = w_ms + b_ms
        out.append(
            {
                "pg": pg,
                "wait_ms": _r3(w_ms),
                "body_ms": _r3(b_ms),
                "wait_ratio": _r3(w_ms / tot) if tot > 0 else 0.0,
                "exposed_ms": _r3(float(v.get("exposed_per_rank_ms") or 0.0)),
                "straggler_rank": straggler_by_pg.get(pg) if allow_straggler else None,
            }
        )
    return out


def _build_opportunities(
    target: str,
    payload: dict[str, Any],
    budget: dict[str, Any],
    straggler_by_pg: dict[str, int | None],
    pg_best_t: dict[str, tuple[float, float]],
    what_if_map: dict[str, dict[str, Any]],
    *,
    n_ranks: int,
    allow_straggler: bool,
    top_n: int,
) -> list[dict[str, Any]]:
    obs = payload.get("observe") if isinstance(payload.get("observe"), dict) else {}
    diag = payload.get("diagnose") if isinstance(payload.get("diagnose"), dict) else {}
    step_ms = float(budget.get("step_ms") or 0.0)
    if step_ms <= 0:
        return []

    t_q = _shell_quote(target)
    focus_win = _default_focus_window(obs, step_ms)
    min_signal_ms = max(0.5, step_ms * 0.005)
    cands: list[dict[str, Any]] = []

    def _add(
        *,
        opp_id: str,
        kind: str,
        title: str,
        target_symbol: str,
        current_ms: float,
        save_ms: float,
        confidence: str,
        evidence: dict[str, Any],
        window_ms: list[float],
        next_probe_cmd: str,
    ) -> None:
        if current_ms < min_signal_ms or save_ms <= 0.05:
            return
        save_clamped = min(save_ms, current_ms, step_ms * 0.95)
        cands.append(
            {
                "rank": 0,
                "id": opp_id,
                "kind": kind,
                "title": title,
                "target_symbol": target_symbol,
                "current_ms": _r3(current_ms),
                "pct_of_step": _r2(100.0 * current_ms / step_ms),
                "estimated_save_ms": _r3(save_clamped),
                "estimated_speedup_pct": _r2(100.0 * save_clamped / step_ms),
                "confidence": confidence,
                "evidence": evidence,
                "window_ms": window_ms,
                "next_probe_cmd": next_probe_cmd,
            }
        )

    # 1. Compute kernel hotspots
    kh = obs.get("kernel_hotspots") if isinstance(obs.get("kernel_hotspots"), dict) else {}
    cp = obs.get("critical_path") if isinstance(obs.get("critical_path"), dict) else {}
    cp_len_ms = float(cp.get("path_length_ms") or 0.0)
    hotspots = kh.get("hotspots") if isinstance(kh.get("hotspots"), list) else []
    comp_added = 0
    for row in hotspots:
        if comp_added >= 4:
            break
        if not isinstance(row, dict):
            continue
        cat_raw = str(row.get("category") or "Other")
        if cat_raw in _COMPUTE_EXCLUDED_CATS:
            continue
        raw_name = str(row.get("name") or "")
        if not raw_name:
            continue
        per_rank_ms = float(row.get("per_rank_ms") or 0.0)
        on_cp_ms = float(row.get("on_critical_path_ms") or 0.0)
        if per_rank_ms < max(min_signal_ms, step_ms * 0.015):
            continue
        l1 = taxonomy.l1_from_category(cat_raw)
        if l1 == "other" and cat_raw in ("", "Other"):
            l1 = taxonomy.classify_kernel_l1(raw_name)
        short_lbl = taxonomy.short_kernel_label(raw_name, cat_raw)
        wi = _find_kernel_what_if(raw_name, what_if_map)
        ev: dict[str, Any] = {
            "l1": l1,
            "pct_gpu": _r2(float(row.get("pct_of_total_kernel_ms") or 0.0)),
            "on_cp_ms": _r3(on_cp_ms),
            "count": int(row.get("count") or 0),
            "mean_us": _r2(float(row.get("mean_us") or 0.0)),
            "rank_skew": _r2(float(row.get("rank_skew_ratio") or 1.0)),
        }
        if wi is not None:
            est_save = float(wi.get("saved_ms") or 0.0)
            conf = "high"
            ev["what_if"] = wi.get("transform")
            ev["basis"] = "what_if_30pct_speedup"
        else:
            cp_eff = min(on_cp_ms, per_rank_ms) if cp_len_ms > 0 else per_rank_ms
            if cp_eff <= 0.0:
                continue
            est_save = 0.30 * cp_eff
            conf = "high" if on_cp_ms >= 0.7 * per_rank_ms else "medium"
            ev["basis"] = "critical_path_30pct_speedup"
        op_pat = _clean_op_regex(raw_name)
        if row.get("peak_start_ms") is not None:
            pk_s = float(row["peak_start_ms"])
            pk_e = float(row.get("peak_end_ms") or pk_s)
            pk_mid = 0.5 * (pk_s + pk_e)
            pk_half = max(50.0, min(150.0, (pk_e - pk_s) * 2.0 + 40.0))
            k_win = _clamp_window(pk_mid, pk_half, step_ms)
            if row.get("peak_rank") is not None:
                ev["peak_rank"] = int(row["peak_rank"])
        else:
            k_win = focus_win
        _add(
            opp_id=f"compute:{short_lbl.lower()}",
            kind="compute_kernel",
            title=f"Optimize compute hotspot {short_lbl} ({l1})",
            target_symbol=_truncate_str(raw_name, 100),
            current_ms=per_rank_ms,
            save_ms=est_save,
            confidence=conf,
            evidence=ev,
            window_ms=k_win,
            next_probe_cmd=f"profiler_rsi query {t_q} --lane compute --op {_shell_quote(op_pat)} --summary --json",
        )
        comp_added += 1

    # 2. Communication barrier wait (straggler) & exposed transfer body
    co = obs.get("comm_overlap") if isinstance(obs.get("comm_overlap"), dict) else {}
    pg_src = co.get("comm_by_pg") or co.get("comm_by_kind") or {}
    wi_hide_comm = what_if_map.get("hide(Comm@0.50)")
    total_exp_comm = float(co.get("total_exposed_comm_ms") or 0.0)
    diag_roots = diag.get("root_causes") if isinstance(diag.get("root_causes"), list) else []

    if isinstance(pg_src, dict):
        sorted_pgs = sorted(
            ((str(k), v) for k, v in pg_src.items() if isinstance(v, dict)),
            key=lambda kv: float(kv[1].get("raw_per_rank_ms") or 0.0),
            reverse=True,
        )
        for pg, v in sorted_pgs[:4]:
            w_ms = float(v.get("barrier_wait_per_rank_ms") or 0.0)
            b_ms = float(v.get("comm_body_per_rank_ms") or 0.0)
            exp_ms = float(v.get("exposed_per_rank_ms") or 0.0)
            cov_pct = float(v.get("coverage_pct") or 0.0)
            pg_slug = re.sub(r"[^A-Za-z0-9]+", "_", pg.split("[", 1)[0]).strip("_").lower()[:28] or "pg"
            t_hit = pg_best_t.get(pg)
            win = _clamp_window(t_hit[0], min(150.0, step_ms * 0.1), step_ms) if t_hit is not None else focus_win
            sr = straggler_by_pg.get(pg) if allow_straggler else None

            if allow_straggler and w_ms >= max(min_signal_ms, step_ms * 0.01):
                ev_w: dict[str, Any] = {
                    "wait_ratio": _r3(w_ms / (w_ms + b_ms)) if (w_ms + b_ms) > 0 else 0.0,
                    "count": int(v.get("count") or 0),
                    "straggler_rank": sr,
                    "basis": "50pct_wait_reduction",
                }
                if diag_roots:
                    r0 = diag_roots[0]
                    ev_w["root_cause"] = {
                        "rank": r0.get("rank"),
                        "op": _truncate_str(str(r0.get("op") or ""), 36),
                        "ms": r0.get("evidence_ms"),
                    }
                _add(
                    opp_id=f"comm_wait:{pg_slug}",
                    kind="comm_wait_straggler",
                    title=f"Reduce {pg.split('[', 1)[0]} barrier wait / straggler skew",
                    target_symbol=pg,
                    current_ms=w_ms,
                    save_ms=0.50 * w_ms,
                    confidence="high" if (sr is not None or diag_roots) else "medium",
                    evidence=ev_w,
                    window_ms=win,
                    next_probe_cmd=f"profiler_rsi query {t_q} --window {win[0]} {win[1]} --lane comm --json",
                )

            if exp_ms >= max(min_signal_ms, step_ms * 0.01):
                ev_b: dict[str, Any] = {
                    "body_ms": _r3(b_ms),
                    "coverage_pct": _r2(cov_pct),
                    "count": int(v.get("count") or 0),
                }
                if wi_hide_comm is not None and total_exp_comm > 0:
                    est_save = float(wi_hide_comm.get("saved_ms") or 0.0) * (exp_ms / total_exp_comm)
                    conf_b = "high"
                    ev_b["what_if"] = "hide(Comm@0.50)"
                    ev_b["basis"] = "what_if_comm_overlap"
                else:
                    est_save = 0.50 * exp_ms
                    conf_b = "high" if cov_pct < 20.0 else "medium"
                    ev_b["basis"] = "50pct_comm_overlap"
                _add(
                    opp_id=f"comm_body:{pg_slug}",
                    kind="comm_body_exposed",
                    title=f"Overlap or shrink exposed {pg.split('[', 1)[0]} comm transfer",
                    target_symbol=pg,
                    current_ms=exp_ms,
                    save_ms=est_save,
                    confidence=conf_b,
                    evidence=ev_b,
                    window_ms=win,
                    next_probe_cmd=f"profiler_rsi query {t_q} --window {win[0]} {win[1]} --lane comm --json",
                )

    # 3. Cross-stream cudaDeviceSynchronize serialization (strictly only if applicable & > 0!)
    ds = obs.get("device_sync_serialization") if isinstance(obs.get("device_sync_serialization"), dict) else {}
    if ds.get("applicable"):
        ser_per_rank = (
            float(ds["serialized_async_per_rank_ms"])
            if ds.get("serialized_async_per_rank_ms") is not None
            else float(ds.get("serialized_async_ms") or 0.0) / max(1, n_ranks)
        )
        tot_ds_per_rank = (
            float(ds["total_device_sync_per_rank_ms"])
            if ds.get("total_device_sync_per_rank_ms") is not None
            else float(ds.get("total_device_sync_ms") or 0.0) / max(1, n_ranks)
        )
        if ser_per_rank >= min_signal_ms:
            top_ev = (ds.get("top_sync_events") or [None])[0]
            if isinstance(top_ev, dict) and top_ev.get("start_ms") is not None:
                win = _clamp_window(float(top_ev["start_ms"]), min(100.0, step_ms * 0.1), step_ms)
            else:
                win = focus_win
            _add(
                opp_id="sync:device_sync_serialization",
                kind="device_sync_serialization",
                title="Eliminate cudaDeviceSynchronize cross-stream serialization",
                target_symbol="cudaDeviceSynchronize",
                current_ms=ser_per_rank,
                save_ms=0.80 * ser_per_rank,
                confidence="high",
                evidence={
                    "blocking_sync_count": int(ds.get("blocking_sync_count") or 0),
                    "total_device_sync_per_rank_ms": _r3(tot_ds_per_rank),
                    "side_streams": (ds.get("side_stream_breakdown") or [])[:3],
                    "basis": "80pct_device_sync_elimination",
                },
                window_ms=win,
                next_probe_cmd=f"profiler_rsi query {t_q} --window {win[0]} {win[1]} --lane sync --json",
            )

    # 4. DMA HoL blocking & exposed D2H/H2D offload transfers
    dma = obs.get("dma_window_analysis") if isinstance(obs.get("dma_window_analysis"), dict) else {}
    hol_per_rank = 0.0
    if dma.get("applicable"):
        per_dev = dma.get("per_device") if isinstance(dma.get("per_device"), list) else []
        n_dev = max(1, len(per_dev) or n_ranks)
        hol_per_rank = (
            float(dma["hol_blocked_per_rank_ms"])
            if dma.get("hol_blocked_per_rank_ms") is not None
            else float(dma.get("hol_blocked_ms") or 0.0) / n_dev
        )
        if hol_per_rank >= min_signal_ms:
            top_hol = (dma.get("top_hol_events") or [None])[0]
            if isinstance(top_hol, dict) and top_hol.get("start_ms") is not None:
                win = _clamp_window(float(top_hol["start_ms"]), min(100.0, step_ms * 0.1), step_ms)
            else:
                win = focus_win
            _add(
                opp_id="dma:hol_blocking",
                kind="dma_hol_blocking",
                title="Resolve D2H/H2D DMA Head-of-Line (HoL) blocking",
                target_symbol="Memcpy_DtoH",
                current_ms=hol_per_rank,
                save_ms=0.75 * hol_per_rank,
                confidence="high",
                evidence={
                    "hol_blocked_count": int(dma.get("hol_blocked_count") or 0),
                    "bidir_dma_overlap_pct": _r2(float(dma.get("bidir_dma_overlap_pct_of_min") or 0.0)),
                    "basis": "75pct_hol_unblocking",
                },
                window_ms=win,
                next_probe_cmd=f"profiler_rsi query {t_q} --window {win[0]} {win[1]} --lane d2h --json",
            )

    memcpy_map = co.get("memcpy_by_kind") if isinstance(co.get("memcpy_by_kind"), dict) else {}
    exposed_dma_cap = float(budget.get("exposed_dma_ms") or 0.0)
    dma_exposed_cands: list[dict[str, Any]] = []
    for mk, lane_name, free_key, wi_key in (
        ("Memcpy_DtoH", "d2h", "d2h_free_window_total_ms", "hide(Memcpy_DtoH@0.85)"),
        ("Memcpy_HtoD", "h2d", "h2d_free_window_total_ms", "hide(Memcpy_HtoD@0.85)"),
    ):
        mrow = memcpy_map.get(mk)
        if not isinstance(mrow, dict):
            continue
        exp_m = float(mrow.get("exposed_per_rank_ms") or 0.0)
        if exp_m < max(min_signal_ms, step_ms * 0.015):
            continue
        wi_m = what_if_map.get(wi_key)
        free_per_rank = 0.0
        if dma.get("applicable"):
            n_dev = max(1, len(dma.get("per_device") or []) or n_ranks)
            free_per_rank = float(dma.get(free_key) or 0.0) / n_dev
        ev_m: dict[str, Any] = {
            "total_per_rank_ms": _r3(float(mrow.get("total_per_rank_ms") or 0.0)),
            "coverage_pct": _r2(float(mrow.get("coverage_pct") or 0.0)),
            "count": int(mrow.get("count") or 0),
            "free_compute_window_ms": _r3(free_per_rank),
            "wall_exposed_dma_ms": _r3(exposed_dma_cap),
        }
        if wi_m is not None:
            est_save = float(wi_m.get("saved_ms") or 0.0)
            conf_m = "high"
            ev_m["what_if"] = wi_key
            ev_m["basis"] = "what_if_85pct_dma_overlap"
        else:
            est_save = 0.70 * exp_m
            if free_per_rank > 0:
                est_save = min(est_save, free_per_rank)
            conf_m = "high" if free_per_rank >= exp_m else "medium"
            ev_m["basis"] = "70pct_async_dma_overlap"
        # Prefer peak DMA instance window from hotspots over DMA-free windows
        dma_hs = next(
            (
                h
                for h in hotspots
                if isinstance(h, dict)
                and h.get("peak_start_ms") is not None
                and (str(h.get("category") or "") == mk or mk.replace("_", " ").lower() in str(h.get("name") or "").lower())
            ),
            None,
        )
        if dma_hs is not None:
            ps = float(dma_hs["peak_start_ms"])
            pe = float(dma_hs.get("peak_end_ms") or ps)
            win = _clamp_window(0.5 * (ps + pe), max(60.0, min(150.0, (pe - ps) * 2.0 + 40.0)), step_ms)
        else:
            win = focus_win
        dma_exposed_cands.append(
            {
                "mk": mk,
                "lane_name": lane_name,
                "exp_m": exp_m,
                "est_save": est_save,
                "conf_m": conf_m,
                "ev_m": ev_m,
                "win": win,
            }
        )

    # Cap combined exposed DMA opportunity current/savings to exact wall-clock Venn wo.dma_only_exposed_ms
    if dma_exposed_cands and exposed_dma_cap > 0.0:
        total_raw_exp = sum(c["exp_m"] for c in dma_exposed_cands)
        if total_raw_exp > exposed_dma_cap:
            exp_scale = exposed_dma_cap / total_raw_exp
            for c in dma_exposed_cands:
                c["ev_m"]["direction_exposed_ms"] = _r3(c["exp_m"])
                c["exp_m"] = c["exp_m"] * exp_scale
                c["est_save"] = min(c["est_save"] * exp_scale, c["exp_m"])
        total_dma_save = sum(c["est_save"] for c in dma_exposed_cands)
        if total_dma_save > exposed_dma_cap:
            save_scale = exposed_dma_cap / total_dma_save
            for c in dma_exposed_cands:
                c["est_save"] = c["est_save"] * save_scale

    for c in dma_exposed_cands:
        mk = c["mk"]
        lane_name = c["lane_name"]
        win = c["win"]
        _add(
            opp_id=f"dma:exposed_{lane_name}",
            kind="dma_exposed_offload",
            title=f"Hide exposed {mk} transfers via async pinned DMA scheduling",
            target_symbol=mk,
            current_ms=c["exp_m"],
            save_ms=c["est_save"],
            confidence=c["conf_m"],
            evidence=c["ev_m"],
            window_ms=win,
            next_probe_cmd=f"profiler_rsi query {t_q} --window {win[0]} {win[1]} --lane {lane_name} --json",
        )

    # 5. Host submission stalls & stream-sync drain bubbles
    hs = obs.get("host_submission_stalls") if isinstance(obs.get("host_submission_stalls"), dict) else {}
    sb = obs.get("sync_bubbles") if isinstance(obs.get("sync_bubbles"), dict) else {}
    stall_ms = float(budget.get("host_sync_stall_ms") or 0.0)
    if hs.get("applicable") and stall_ms >= max(min_signal_ms, step_ms * 0.015):
        hs_span = float(hs.get("gpu_span_ms") or 0.0)
        denom = max(1, round(hs_span / step_ms)) if (step_ms > 0 and hs_span > 0) else n_ranks
        cpu_causes = hs.get("top_cpu_stall_causes") if isinstance(hs.get("top_cpu_stall_causes"), list) else []
        sb_ops = sb.get("by_cpu_op") if isinstance(sb.get("by_cpu_op"), list) else []
        if sb.get("applicable"):
            sb_drain_per_rank = (
                float(sb["sync_drain_bubble_per_rank_ms"])
                if sb.get("sync_drain_bubble_per_rank_ms") is not None
                else float(sb.get("sync_drain_bubble_ms") or 0.0) / denom
            )
        else:
            sb_drain_per_rank = 0.0

        top_sym = "host_launch_gap"
        if cpu_causes and isinstance(cpu_causes[0], dict) and cpu_causes[0].get("op"):
            top_sym = str(cpu_causes[0]["op"])
        elif sb_ops and isinstance(sb_ops[0], dict) and sb_ops[0].get("op"):
            top_sym = str(sb_ops[0]["op"])

        top_bubbles = sb.get("top_bubbles") if isinstance(sb.get("top_bubbles"), list) else []
        if top_bubbles and isinstance(top_bubbles[0], dict) and top_bubbles[0].get("start_ms") is not None:
            win = _clamp_window(float(top_bubbles[0]["start_ms"]), min(150.0, step_ms * 0.1), step_ms)
        else:
            win = focus_win

        hs_per_rank = (
            float(hs["host_submission_stall_per_rank_ms"])
            if hs.get("host_submission_stall_per_rank_ms") is not None
            else float(hs.get("host_submission_stall_ms") or 0.0) / denom
        )
        idle_pct = (100.0 * float(budget.get("idle_ms") or 0.0) / step_ms) if step_ms > 0 else 0.0
        is_init_margin = bool(idle_pct >= 50.0 or _INIT_TEARDOWN_RE.search(top_sym))

        ev_h: dict[str, Any] = {
            "host_stall_ms": _r3(hs_per_rank),
            "sync_drain_ms": _r3(sb_drain_per_rank),
            "top_cpu_causes": [
                {
                    "op": _truncate_str(str(c.get("op") or ""), 36),
                    "ms": _r3(
                        float(c["stall_per_rank_ms"])
                        if c.get("stall_per_rank_ms") is not None
                        else float(c.get("stall_ms") or 0.0) / denom
                    ),
                }
                for c in cpu_causes[:2]
                if isinstance(c, dict)
            ],
            "basis": "init_teardown_margin_review" if is_init_margin else "60pct_host_stall_reduction",
        }
        if is_init_margin:
            ev_h["init_teardown_margin"] = True
        if sb_ops:
            ev_h["top_sync_op"] = {
                "op": _truncate_str(str(sb_ops[0].get("op") or ""), 36),
                "drain_ms": _r3(
                    float(sb_ops[0]["drain_bubble_per_rank_ms"])
                    if sb_ops[0].get("drain_bubble_per_rank_ms") is not None
                    else float(sb_ops[0].get("drain_bubble_ms") or 0.0) / denom
                ),
            }
        has_attr = bool(hs.get("has_cpu_op_attribution")) and float(hs.get("cpu_attributed_idle_ms") or 0.0) > 0
        conf_h = "low" if is_init_margin else ("high" if has_attr else "medium")
        title_h = (
            f"Verify init/teardown host stall margin (top: {_truncate_str(top_sym, 36)})"
            if is_init_margin
            else f"Reduce host submission stalls & sync bubbles (top: {_truncate_str(top_sym, 36)})"
        )
        _add(
            opp_id="host:submission_stall",
            kind="host_submission_stall",
            title=title_h,
            target_symbol=_truncate_str(top_sym, 100),
            current_ms=stall_ms,
            save_ms=0.60 * stall_ms,
            confidence=conf_h,
            evidence=ev_h,
            window_ms=win,
            next_probe_cmd=f"profiler_rsi query {t_q} --window {win[0]} {win[1]} --lane sync --json",
        )

    # Deduplicate by (kind, target_symbol), sort by estimated_save_ms desc, assign 1..top_n
    seen: set[tuple[str, str]] = set()
    uniq: list[dict[str, Any]] = []
    for item in sorted(cands, key=lambda x: (x["estimated_save_ms"], x["current_ms"]), reverse=True):
        key = (item["kind"], item["target_symbol"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(item)
        if len(uniq) >= max(1, int(top_n)):
            break

    for idx, item in enumerate(uniq, start=1):
        item["rank"] = idx
    return uniq


def _build_brief_caveats(
    target: str,
    payload: dict[str, Any],
    budget: dict[str, Any],
    *,
    n_ranks: int,
    clock_mode: str,
    has_timeline_index: bool,
    stale: bool,
) -> list[str]:
    obs = payload.get("observe") if isinstance(payload.get("observe"), dict) else {}
    summ = obs.get("summary") if isinstance(obs.get("summary"), dict) else {}
    flags = summ.get("flags") if isinstance(summ.get("flags"), dict) else {}
    ac = eg_cache.ensure_analysis_compat(payload)
    ds = obs.get("device_sync_serialization") if isinstance(obs.get("device_sync_serialization"), dict) else {}
    wi_meta = payload.get("what_if_meta") if isinstance(payload.get("what_if_meta"), dict) else {}

    caveats: list[str] = []
    if clock_mode == "single_rank":
        caveats.append(
            "Single-rank trace: cross-rank barrier wait (w_p) and straggler attribution are unavailable."
        )
    elif clock_mode == "unaligned":
        caveats.append(
            "Multi-rank trace lacks aligned clocks (missing baseTimeNanoseconds / rsi:clock_anchor): "
            "barrier wait (w_p) split and straggler diagnosis are disabled."
        )

    if flags.get("partial_collective_matching"):
        unmatched = flags.get("unmatched_collective_ops")
        desc = ", ".join(list(unmatched.keys())[:3]) if isinstance(unmatched, dict) and unmatched else "some collectives"
        caveats.append(
            f"Partial collective matching ({desc}): unmatched collectives cannot split barrier wait (w_p) from transfer body (c_p)."
        )

    cats = ac.get("categories") if isinstance(ac.get("categories"), list) else []
    other_cat = next((c for c in cats if isinstance(c, dict) and c.get("key") == "other"), None)
    if other_cat is not None:
        other_pct = float(other_cat.get("pct_of_gpu") or 0.0)
        if other_pct >= 8.0:
            caveats.append(
                f"Uncategorized 'other' kernels account for {other_pct:.1f}% of GPU time; "
                f"inspect with `profiler_rsi query {_shell_quote(target)} --category other --summary --json`."
            )

    if ds and not ds.get("applicable"):
        caveats.append(
            "device_sync_serialization.applicable is false (no cudaDeviceSynchronize runtime events recorded)."
        )

    if not has_timeline_index:
        caveats.append(
            f"No .rsi/timeline.sqlite index found; `profiler_rsi query` requires `profiler_rsi ingest {_shell_quote(target)} --force`."
        )

    if not wi_meta.get("ran"):
        caveats.append(
            "What-If presets were not precomputed (opportunity savings are conservative analytical estimates; "
            "verify with `profiler_rsi execution-graph simulate`)."
        )

    step_ms = float(budget.get("step_ms") or 0.0)
    idle_ms = float(budget.get("idle_ms") or 0.0)
    if step_ms > 0 and (100.0 * idle_ms / step_ms) >= 50.0:
        idle_pct = 100.0 * idle_ms / step_ms
        caveats.append(
            f"High GPU idle ({idle_pct:.1f}% of step_span_ms): trace likely includes init/teardown margin outside steady-state compute; "
            f"drill down into active windows with `profiler_rsi query --window`."
        )

    if stale:
        caveats.append(
            f"Cached .rsi/summary.json is stale relative to source files; consider `profiler_rsi ingest {_shell_quote(target)} --force`."
        )

    return caveats


def _build_graph_skeleton(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract a compact (<1.5 KB) Execution Graph dependency skeleton for ``rsi.brief.v1``."""
    obs = payload.get("observe") if isinstance(payload.get("observe"), dict) else {}
    mv = obs.get("execution_graph_view") if isinstance(obs.get("execution_graph_view"), dict) else None

    crit_nodes: list[dict[str, Any]] = []
    crit_edges: list[dict[str, Any]] = []
    top_chain = ""

    if mv and mv.get("schema") == "execution_graph_view.v1":
        raw_nodes = [n for n in (mv.get("nodes") or []) if isinstance(n, dict)]
        cp_nodes = [n for n in raw_nodes if n.get("is_on_cp") or float(n.get("cp_ms") or 0.0) > 0.0]
        src_nodes = cp_nodes if cp_nodes else raw_nodes
        src_nodes.sort(
            key=lambda n: (float(n.get("cp_ms") or 0.0), float(n.get("per_rank_ms") or 0.0)),
            reverse=True,
        )
        for n in src_nodes[:6]:
            crit_nodes.append(
                {
                    "id": str(n.get("id") or ""),
                    "phase": str(n.get("phase") or "step"),
                    "label": _truncate_str(str(n.get("label") or ""), 28),
                    "l1": str(n.get("l1") or "other"),
                    "per_rank_ms": _r3(float(n.get("per_rank_ms") or 0.0)),
                    "cp_ms": _r3(float(n.get("cp_ms") or 0.0)),
                    "is_root_cause": bool(n.get("is_root_cause", False)),
                }
            )

        raw_edges = [e for e in (mv.get("edges") or []) if isinstance(e, dict)]
        raw_edges.sort(
            key=lambda e: (
                1 if e.get("kind") in ("collective", "sync_dma") else 0,
                1 if e.get("on_cp") else 0,
                0 if e.get("is_back_edge") else 1,
                float(e.get("wait_ms") or 0.0) + float(e.get("exposed_ms") or 0.0) + float(e.get("blocked_ms") or 0.0),
                int(e.get("count") or 0),
            ),
            reverse=True,
        )
        for e in raw_edges[:6]:
            pg_val = e.get("pg")
            crit_edges.append(
                {
                    "src": str(e.get("src") or ""),
                    "dst": str(e.get("dst") or ""),
                    "kind": str(e.get("kind") or "stream_order"),
                    "pg": _truncate_str(str(pg_val), 34) if pg_val else None,
                    "wait_ms": _r3(float(e["wait_ms"])) if e.get("wait_ms") is not None else None,
                    "exposed_ms": _r3(float(e["exposed_ms"])) if e.get("exposed_ms") is not None else None,
                    "on_cp": bool(e.get("on_cp", False)),
                }
            )

        cc = mv.get("causal_chain") if isinstance(mv.get("causal_chain"), dict) else {}
        cc_nodes = [n for n in (cc.get("nodes") or []) if isinstance(n, dict)]
        cc_edges = [e for e in (cc.get("edges") or []) if isinstance(e, dict)]
        if cc.get("available") and cc_nodes:
            node_map = {str(n.get("id") or ""): n for n in cc_nodes}
            out_adj: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for ce in cc_edges:
                out_adj[str(ce.get("src") or "")].append(ce)
            if cc.get("mode") == "root_cause_propagation":
                roots = [n for n in cc_nodes if n.get("role") == "root_cause"]
                roots.sort(key=lambda n: float(n.get("evidence_ms") or 0.0), reverse=True)
                start_n = roots[0] if roots else cc_nodes[0]
                dd = float(start_n.get("delta_d_ms") or 0.0)
                dg = float(start_n.get("delta_g_ms") or 0.0)
                sig = f"+Δd={dd:.1f}ms" if dd >= dg else f"+Δg={dg:.1f}ms"
                parts = [f"r{start_n.get('rank', 0)}:{start_n.get('label', start_n.get('op', 'op'))}({sig})"]
                cur_id = str(start_n.get("id") or "")
                seen_ids = {cur_id}
                for _ in range(3):
                    nxt_edges = [e for e in out_adj.get(cur_id, ()) if str(e.get("dst") or "") not in seen_ids]
                    if not nxt_edges:
                        break
                    ce = nxt_edges[0]
                    dst_id = str(ce.get("dst") or "")
                    dst_n = node_map.get(dst_id)
                    if dst_n is None:
                        break
                    seen_ids.add(dst_id)
                    if ce.get("kind") == "collective" or dst_n.get("role") == "straggler_barrier":
                        w_val = ce.get("wait_ms")
                        w_txt = f", w_p={float(w_val):.1f}ms" if w_val is not None else ""
                        parts.append(f"collective({dst_n.get('label', 'comm')}{w_txt})")
                    else:
                        parts.append(f"r{dst_n.get('rank', 0)}:{dst_n.get('label', 'op')}({float(dst_n.get('dur_ms') or 0.0):.1f}ms)")
                    cur_id = dst_id
                top_chain = _truncate_str(" -> ".join(parts), 160)
            else:
                parts = [
                    f"r{n.get('rank', 0)}:{n.get('label', 'op')}({float(n.get('dur_ms') or 0.0):.1f}ms)"
                    for n in cc_nodes[:4]
                ]
                top_chain = _truncate_str("CP: " + " -> ".join(parts), 160)
    else:
        # Fallback for legacy cached summaries without obs.execution_graph_view
        mo = obs.get("module_overlap") if isinstance(obs.get("module_overlap"), dict) else {}
        mods = [m for m in (mo.get("module_breakdown") or []) if isinstance(m, dict)]
        for i, m in enumerate(mods[:6]):
            mname = str(m.get("module") or f"mod{i}")
            l1 = taxonomy.classify_kernel_l1(mname, is_comm=("comm" in mname.lower()), is_memcpy=("dma" in mname.lower()))
            crit_nodes.append(
                {
                    "id": f"step:mod:{i}",
                    "phase": "step",
                    "label": _truncate_str(mname, 28),
                    "l1": l1,
                    "per_rank_ms": _r3(float(m.get("per_rank_ms") or 0.0)),
                    "cp_ms": _r3(float(m.get("on_cp_ms") or 0.0)),
                    "is_root_cause": False,
                }
            )
        diag = payload.get("diagnose") if isinstance(payload.get("diagnose"), dict) else {}
        rcs = diag.get("root_causes") if isinstance(diag.get("root_causes"), list) else []
        if rcs and isinstance(rcs[0], dict):
            r0 = rcs[0]
            top_chain = _truncate_str(
                f"r{r0.get('rank', 0)}:{r0.get('op', 'op')}(ev={float(r0.get('evidence_ms') or 0.0):.1f}ms)",
                160,
            )

    skel: dict[str, Any] = {
        "critical_nodes": crit_nodes,
        "critical_edges": crit_edges,
        "top_causal_chain": top_chain,
    }
    # Strictly enforce < 1.5 KB budget for graph_skeleton alone (balanced node/edge trim)
    while len(json.dumps(skel, ensure_ascii=False, separators=(",", ":"))) >= 1500:
        if len(skel["critical_nodes"]) > len(skel["critical_edges"]) and len(skel["critical_nodes"]) > 3:
            skel["critical_nodes"].pop()
        elif len(skel["critical_edges"]) > 3:
            skel["critical_edges"].pop()
        elif len(skel["critical_nodes"]) > 3:
            skel["critical_nodes"].pop()
        elif len(skel["top_causal_chain"]) > 80:
            skel["top_causal_chain"] = _truncate_str(skel["top_causal_chain"], 80)
        else:
            break
    return skel


def build_brief(
    target: str,
    payload: dict[str, Any],
    *,
    has_timeline_index: bool = False,
    stale: bool = False,
    top_n: int = 6,
) -> dict[str, Any]:
    """Build a structured ``rsi.brief.v1`` diagnostic dict from a cached ``summary.json`` payload."""
    obs = payload.get("observe") if isinstance(payload.get("observe"), dict) else {}
    summ = obs.get("summary") if isinstance(obs.get("summary"), dict) else {}
    ranks = summ.get("ranks") if isinstance(summ.get("ranks"), list) else []
    ac = eg_cache.ensure_analysis_compat(payload)
    n_ranks = max(1, int(ac.get("rank_count") or len(ranks) or 1))
    trace_kind = str(payload.get("trace_kind") or summ.get("trace_kind") or "unknown")
    clock_mode = _clock_alignment_mode(payload, n_ranks)
    allow_straggler = clock_mode not in ("single_rank", "unaligned")

    budget = _extract_wall_clock_budget(payload)
    straggler_by_pg, pg_best_t = _collect_pg_barriers(obs, step_ms=float(budget.get("step_ms") or 0.0))
    what_if_map = _extract_what_if_lookup(payload)

    opportunities = _build_opportunities(
        target,
        payload,
        budget,
        straggler_by_pg,
        pg_best_t,
        what_if_map,
        n_ranks=n_ranks,
        allow_straggler=allow_straggler,
        top_n=top_n,
    )
    top_kernels = _build_top_kernels(obs, what_if_map, n_ranks=n_ranks, limit=8)
    comm_pgs = _build_comm_pgs(obs, straggler_by_pg, allow_straggler=allow_straggler, limit=8)
    graph_skeleton = _build_graph_skeleton(payload)
    caveats = _build_brief_caveats(
        target,
        payload,
        budget,
        n_ranks=n_ranks,
        clock_mode=clock_mode,
        has_timeline_index=has_timeline_index,
        stale=stale,
    )

    return {
        "schema_version": BRIEF_SCHEMA,
        "meta": {
            "target": str(target),
            "trace_kind": trace_kind,
            "n_ranks": n_ranks,
            "step_span_ms": budget["step_ms"],
            "clock_alignment_mode": clock_mode,
            "has_timeline_index": bool(has_timeline_index),
            "run_meta": _compact_run_meta(payload.get("run_meta")),
        },
        "wall_clock_budget": budget,
        "opportunities": opportunities,
        "top_kernels": top_kernels,
        "comm_pgs": comm_pgs,
        "graph_skeleton": graph_skeleton,
        "caveats": caveats,
    }


def _fit_brief_json_budget(brief: dict[str, Any], max_chars: int) -> str:
    """Serialize ``brief`` as guaranteed-valid JSON within ``max_chars``."""
    budget = max(512, int(max_chars))
    pretty = json.dumps(brief, ensure_ascii=False, indent=2)
    if len(pretty) <= budget:
        return pretty
    compact = json.dumps(brief, ensure_ascii=False, separators=(",", ":"))
    if len(compact) <= budget:
        return compact

    # Progressive lossless-first trimming to stay valid JSON <= max_chars
    work = json.loads(compact)
    # 1. Trim raw_name / target_symbol / top_causal_chain
    for k in work.get("top_kernels", []):
        k["raw_name"] = _truncate_str(k.get("raw_name", ""), 64)
    for o in work.get("opportunities", []):
        o["target_symbol"] = _truncate_str(o.get("target_symbol", ""), 64)
    gs = work.get("graph_skeleton")
    if isinstance(gs, dict) and gs.get("top_causal_chain"):
        gs["top_causal_chain"] = _truncate_str(gs["top_causal_chain"], 120)
    out = json.dumps(work, ensure_ascii=False, separators=(",", ":"))
    if len(out) <= budget:
        return out

    # 2. Trim secondary lists (including graph_skeleton) while preserving core fields
    for k_cap, p_cap, o_cap, c_cap, g_cap in (
        (6, 6, 5, 6, 5),
        (5, 5, 4, 5, 4),
        (4, 4, 3, 4, 3),
        (3, 3, 2, 3, 2),
        (2, 2, 1, 2, 1),
        (1, 1, 1, 1, 1),
    ):
        work["top_kernels"] = work.get("top_kernels", [])[:k_cap]
        work["comm_pgs"] = work.get("comm_pgs", [])[:p_cap]
        work["opportunities"] = work.get("opportunities", [])[:o_cap]
        work["caveats"] = work.get("caveats", [])[:c_cap]
        if isinstance(work.get("graph_skeleton"), dict):
            work["graph_skeleton"]["critical_nodes"] = work["graph_skeleton"].get("critical_nodes", [])[:g_cap]
            work["graph_skeleton"]["critical_edges"] = work["graph_skeleton"].get("critical_edges", [])[:g_cap]
        work["budget_trimmed"] = True
        out = json.dumps(work, ensure_ascii=False, separators=(",", ":"))
        if len(out) <= budget:
            return out

    # 3. Tight budget fallback: drop evidence / optional lists while remaining strictly valid JSON
    for o in work.get("opportunities", []):
        o["evidence"] = {}
        o["next_probe_cmd"] = _truncate_str(o.get("next_probe_cmd", ""), 80)
    work["caveats"] = [_truncate_str(c, 100) for c in work.get("caveats", [])[:1]]
    if isinstance(work.get("graph_skeleton"), dict):
        work["graph_skeleton"] = {
            "critical_nodes": [],
            "critical_edges": [],
            "top_causal_chain": _truncate_str(work["graph_skeleton"].get("top_causal_chain", ""), 80),
        }
    out = json.dumps(work, ensure_ascii=False, separators=(",", ":"))
    if len(out) <= budget:
        return out
    work["top_kernels"] = []
    work["comm_pgs"] = []
    if isinstance(work.get("graph_skeleton"), dict):
        work["graph_skeleton"]["top_causal_chain"] = ""
    out = json.dumps(work, ensure_ascii=False, separators=(",", ":"))
    if len(out) <= budget:
        return out
    work["opportunities"] = []
    work["caveats"] = []
    work["meta"]["run_meta"] = {}
    return json.dumps(work, ensure_ascii=False, separators=(",", ":"))


def format_brief_md(brief: dict[str, Any], *, max_chars: int = 8000) -> str:
    """Render ``rsi.brief.v1`` as concise, token-efficient Markdown for LLM prompt injection."""
    m = brief["meta"]
    b = brief["wall_clock_budget"]
    step = float(b.get("step_ms") or 0.0)
    pct = (lambda v: f"{(100.0 * v / step):.1f}%") if step > 0 else (lambda v: "0.0%")

    lines: list[str] = [
        f"# RSI Brief (`{m['trace_kind']}`, {m['n_ranks']} ranks, step={b['step_ms']:.2f} ms)",
        f"- **Target**: `{m['target']}` | **Clock**: `{m['clock_alignment_mode']}` | **Timeline Index**: `{'yes' if m['has_timeline_index'] else 'no'}`",
    ]
    rm = m.get("run_meta") or {}
    if rm:
        topo = rm.get("topology")
        perf = rm.get("perf")
        bits = []
        if rm.get("label"):
            bits.append(f"label={rm['label']}")
        if topo:
            bits.append(f"topo={json.dumps(topo, separators=(',', ':'))}")
        if perf:
            bits.append(f"perf={json.dumps(perf, separators=(',', ':'))}")
        if bits:
            lines.append(f"- **Run Meta**: {' | '.join(bits)}")

    tot_comm_ms = float(b.get("comm_wait_ms") or 0.0) + float(b.get("comm_body_ms") or 0.0)
    lines.extend([
        "",
        "## Wall-Clock Budget (100% conserved, per-rank mean)",
        f"- **GPU Busy**: {b['gpu_busy_pct']:.1f}% | **Pure Compute**: {b['pure_compute_ms']:.2f} ms ({pct(b['pure_compute_ms'])}) | **Overlap**: {b['overlap_ms']:.2f} ms ({pct(b['overlap_ms'])})",
        f"- **Exposed Comm**: {b['exposed_comm_ms']:.2f} ms ({pct(b['exposed_comm_ms'])}) | **Total Comm**: {tot_comm_ms:.2f} ms (wait={b['comm_wait_ms']:.2f} ms, body={b['comm_body_ms']:.2f} ms)",
        f"- **Exposed DMA**: {b['exposed_dma_ms']:.2f} ms ({pct(b['exposed_dma_ms'])}) | **Idle**: {b['idle_ms']:.2f} ms ({pct(b['idle_ms'])}, host/sync stall={b['host_sync_stall_ms']:.2f} ms)",
    ])

    opps = brief.get("opportunities") or []
    lines.append("")
    lines.append(f"## Top Opportunities ({len(opps)})")
    if not opps:
        lines.append("_No opportunities exceeded noise threshold._")
    else:
        for o in opps:
            w = o["window_ms"]
            lines.append(
                f"{o['rank']}. **[{o['kind']}] {o['title']}** — "
                f"cur={o['current_ms']:.2f}ms ({o['pct_of_step']:.1f}% step), "
                f"est_save=**{o['estimated_save_ms']:.2f}ms** ({o['estimated_speedup_pct']:.1f}%), "
                f"conf=`{o['confidence']}`, win=`[{w[0]}, {w[1]}]`ms"
            )
            lines.append(f"   - target: `{o['target_symbol']}` | probe: `{o['next_probe_cmd']}`")

    ks = brief.get("top_kernels") or []
    if ks:
        lines.extend([
            "",
            "## Top Kernels (per-rank ms)",
            "| Kernel | L1 | ms | Calls/rk | Avg µs | %GPU | %CP | Skew | 2x Save |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for k in ks:
            lines.append(
                f"| `{k['short_label']}` | {k['l1']} | {k['total_ms']:.2f} | "
                f"{k.get('calls_per_rank', 0)} | {float(k.get('mean_us') or 0.0):.1f} | "
                f"{k['pct_gpu']:.1f}% | {k['cp_share']:.1f}% | {k['skew']:.2f}x | {k['what_if_2x_save_ms']:.2f}ms |"
            )

    pgs = brief.get("comm_pgs") or []
    if pgs:
        lines.extend([
            "",
            "## Comm Process Groups (per-rank ms)",
            "| PG | Wait | Body | Wait% | Exposed | Straggler |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for p in pgs:
            sr = f"r{p['straggler_rank']}" if p["straggler_rank"] is not None else "n/a"
            lines.append(
                f"| `{_truncate_str(p['pg'], 40)}` | {p['wait_ms']:.2f} | {p['body_ms']:.2f} | "
                f"{p['wait_ratio'] * 100.0:.1f}% | {p['exposed_ms']:.2f} | {sr} |"
            )

    gs = brief.get("graph_skeleton") if isinstance(brief.get("graph_skeleton"), dict) else {}
    g_nodes = gs.get("critical_nodes") or []
    g_edges = gs.get("critical_edges") or []
    g_chain = str(gs.get("top_causal_chain") or "").strip()
    if g_nodes or g_edges or g_chain:
        lines.append("")
        lines.append("## Execution Graph Dependency Skeleton")
        if g_nodes:
            node_bits = [
                f"`{n['id']}` ({n['per_rank_ms']:.1f}ms/rk, CP {n['cp_ms']:.1f}ms{' [RC]' if n.get('is_root_cause') else ''})"
                for n in g_nodes[:4]
            ]
            lines.append(f"- **CP Nodes**: {' · '.join(node_bits)}")
        if g_edges:
            edge_bits = []
            for e in g_edges[:3]:
                meta_bits = [str(e.get("kind") or "stream")]
                if e.get("wait_ms") is not None:
                    meta_bits.append(f"w={float(e['wait_ms']):.1f}ms")
                if e.get("exposed_ms") is not None:
                    meta_bits.append(f"exp={float(e['exposed_ms']):.1f}ms")
                edge_bits.append(f"`{e['src']} -> {e['dst']}` ({', '.join(meta_bits)})")
            lines.append(f"- **Bottleneck Edges**: {' · '.join(edge_bits)}")
        if g_chain:
            lines.append(f"- **Top Causal Chain**: `{g_chain}`")

    cavs = brief.get("caveats") or []
    if cavs:
        lines.append("")
        lines.append("## Caveats")
        for c in cavs:
            lines.append(f"- {c}")

    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max(128, max_chars - 32)].rstrip() + "\n\n... [truncated to --max-chars]"
    return text


# ---------- 2. `profiler_rsi query` (sub-50ms R-Tree SQLite drill-down) ----------

def _parse_rank_list(raw_ranks: list[str] | None) -> list[int] | None:
    if not raw_ranks:
        return None
    out: set[int] = set()
    for item in raw_ranks:
        for tok in str(item).split(","):
            tok = tok.strip()
            if not tok:
                continue
            out.add(int(tok))
    return sorted(out) if out else None


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def query_timeline(
    target: str,
    *,
    sqlite_path: Path,
    window_ms: tuple[float, float] | None = None,
    ranks: list[int] | None = None,
    lane: str = "all",
    op_regex: str | None = None,
    category: str | None = None,
    min_dur_ms: float = 0.0,
    limit: int = 30,
    summary: bool = False,
) -> dict[str, Any]:
    """Sub-50ms drill-down / aggregation directly over ``.rsi/timeline.sqlite``."""
    t0 = time.perf_counter()
    lane_norm = (lane or "all").strip().lower()
    valid_lanes = {"all", "compute", "comm", "h2d", "d2h", "dma", "sync", "nvtx"}
    if lane_norm not in valid_lanes:
        raise ValueError(f"Unsupported --lane {lane!r}; expected one of {sorted(valid_lanes)}")

    pat = re.compile(op_regex, re.IGNORECASE) if op_regex else None
    cat_l1: str | None = None
    cat_id_filter: int | None = None
    if category:
        cat_l1 = taxonomy.l1_from_category(category)
        cat_id_filter = taxonomy.L1_KEY_TO_ID.get(cat_l1)

    min_dur_us = max(0.0, float(min_dur_ms) * 1e3)
    lim = max(1, min(int(limit), 500))

    uri = f"file:{sqlite_path.resolve()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as con:
        cur = con.cursor()
        meta = dict(cur.execute("SELECT k, v FROM meta").fetchall())
        step_span_ms = float(meta.get("step_span_ms") or 0.0)
        all_ranks: list[int] = json.loads(meta.get("ranks", "[]"))
        want_ranks = sorted(set(ranks) & set(all_ranks)) if ranks is not None else all_ranks
        want_set = set(want_ranks)

        if window_ms is not None:
            lo_ms, hi_ms = float(window_ms[0]), float(window_ms[1])
            has_explicit_window = True
        else:
            lo_ms, hi_ms = 0.0, step_span_ms
            has_explicit_window = False
        lo_us, hi_us = lo_ms * 1e3, hi_ms * 1e3

        strings = dict(cur.execute("SELECT id, text FROM strings").fetchall())

        # Pre-filter string IDs when --op is provided so SQL stays sub-50ms even on 1M-event full traces!
        matched_str_ids: set[int] | None = None
        if pat is not None:
            matched_str_ids = {sid for sid, txt in strings.items() if txt and pat.search(txt)}

        events_out: list[dict[str, Any]] = []
        summary_rows: list[dict[str, Any]] = []
        barriers_out: list[dict[str, Any]] = []
        syncs_out: list[dict[str, Any]] = []
        nvtx_out: list[dict[str, Any]] = []
        window_stats: dict[str, Any] = {}
        total_matched = 0
        truncated = False

        if not want_ranks or hi_us < lo_us:
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            return {
                "schema_version": QUERY_SCHEMA,
                "target": str(target),
                "query": {
                    "window_ms": [_r3(lo_ms), _r3(hi_ms)],
                    "ranks": want_ranks,
                    "lane": lane_norm,
                    "op": op_regex,
                    "category": cat_l1,
                    "min_dur_ms": _r3(min_dur_ms),
                    "limit": lim,
                    "summary": bool(summary),
                },
                "meta": {
                    "step_span_ms": _r3(step_span_ms),
                    "all_ranks": all_ranks,
                    "total_matched": 0,
                    "returned": 0,
                    "truncated": False,
                    "query_ms": _r2(elapsed_ms),
                },
                "window_stats": {},
                "summary": [] if summary else None,
                "events": [] if not summary else None,
                "barriers": [],
                "syncs": [],
                "nvtx": [],
            }

        min_r, max_r = want_ranks[0], want_ranks[-1]

        # ---- Lane: sync ----
        if lane_norm == "sync":
            sql = (
                "SELECT t_us, dur_us, rank, blocked_us, kind FROM syncs "
                "WHERE (t_us + dur_us) > ? AND t_us < ? AND rank >= ? AND rank <= ? AND dur_us >= ? "
                "ORDER BY t_us ASC"
            )
            rows = cur.execute(sql, (lo_us, hi_us, min_r, max_r, min_dur_us)).fetchall()
            matched_syncs = []
            for t_us, dur_us, r, blocked_us, kind in rows:
                if r not in want_set:
                    continue
                if pat is not None and not pat.search(str(kind)):
                    continue
                matched_syncs.append((float(t_us), float(dur_us), int(r), float(blocked_us), str(kind)))
            total_matched = len(matched_syncs)
            if summary:
                grp: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
                for _t, dur_us, r, blk_us, kind in matched_syncs:
                    grp[kind].append((dur_us, blk_us, r))
                for kind, vals in grp.items():
                    durs = sorted(v[0] / 1e3 for v in vals)
                    tot_ms = sum(durs)
                    blk_ms = sum(v[1] / 1e3 for v in vals)
                    summary_rows.append(
                        {
                            "raw_name": kind,
                            "short_label": kind,
                            "l1": "sync",
                            "lane": "sync",
                            "stream_id": "",
                            "count": len(durs),
                            "sum_ms": _r3(tot_ms),
                            "avg_ms": _r3(tot_ms / len(durs)),
                            "max_ms": _r3(durs[-1]),
                            "p95_ms": _r3(_percentile(durs, 0.95)),
                            "blocked_ms": _r3(blk_ms),
                            "ranks": sorted({v[2] for v in vals}),
                        }
                    )
                summary_rows.sort(key=lambda x: x["sum_ms"], reverse=True)
                truncated = len(summary_rows) > lim
                summary_rows = summary_rows[:lim]
            else:
                truncated = total_matched > lim
                for t_us, dur_us, r, blk_us, kind in matched_syncs[:lim]:
                    syncs_out.append(
                        {
                            "t_ms": _r3(t_us / 1e3),
                            "dur_ms": _r3(dur_us / 1e3),
                            "rank": r,
                            "blocked_ms": _r3(blk_us / 1e3),
                            "kind": kind,
                        }
                    )

        # ---- Lane: nvtx (with phases fallback for older DBs without nvtx table) ----
        elif lane_norm == "nvtx":
            has_nvtx = cur.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='nvtx'"
            ).fetchone() is not None
            matched_nvtx: list[tuple[int, float, float, str, str, int]] = []
            if has_nvtx:
                rows = cur.execute(
                    "SELECT rank, start_us, end_us, label, phase, depth FROM nvtx "
                    "WHERE rank >= ? AND rank <= ? AND end_us > ? AND start_us < ? "
                    "ORDER BY start_us ASC, depth ASC",
                    (min_r, max_r, lo_us, hi_us),
                ).fetchall()
                for r, s_us, e_us, lbl, ph, depth in rows:
                    if r not in want_set:
                        continue
                    dur_us = float(e_us) - float(s_us)
                    if dur_us < min_dur_us:
                        continue
                    if pat is not None and not (pat.search(str(lbl)) or pat.search(str(ph))):
                        continue
                    matched_nvtx.append((int(r), float(s_us), float(e_us), str(lbl), str(ph), int(depth)))
            else:
                rows = cur.execute(
                    "SELECT rank, start_us, end_us, phase FROM phases "
                    "WHERE rank >= ? AND rank <= ? AND end_us > ? AND start_us < ? "
                    "ORDER BY start_us ASC",
                    (min_r, max_r, lo_us, hi_us),
                ).fetchall()
                for r, s_us, e_us, ph in rows:
                    if r not in want_set:
                        continue
                    dur_us = float(e_us) - float(s_us)
                    if dur_us < min_dur_us:
                        continue
                    if pat is not None and not pat.search(str(ph)):
                        continue
                    matched_nvtx.append((int(r), float(s_us), float(e_us), str(ph), str(ph), 0))
            total_matched = len(matched_nvtx)
            if summary:
                grp_n: dict[tuple[str, str, int], list[float]] = defaultdict(list)
                for _r, s_us, e_us, lbl, ph, depth in matched_nvtx:
                    grp_n[(lbl, ph, depth)].append((e_us - s_us) / 1e3)
                for (lbl, ph, depth), durs in grp_n.items():
                    durs.sort()
                    tot_ms = sum(durs)
                    summary_rows.append(
                        {
                            "raw_name": lbl,
                            "short_label": lbl,
                            "l1": ph,
                            "lane": "nvtx",
                            "stream_id": f"depth={depth}",
                            "count": len(durs),
                            "sum_ms": _r3(tot_ms),
                            "avg_ms": _r3(tot_ms / len(durs)),
                            "max_ms": _r3(durs[-1]),
                            "p95_ms": _r3(_percentile(durs, 0.95)),
                        }
                    )
                summary_rows.sort(key=lambda x: x["sum_ms"], reverse=True)
                truncated = len(summary_rows) > lim
                summary_rows = summary_rows[:lim]
            else:
                truncated = total_matched > lim
                for r, s_us, e_us, lbl, ph, depth in matched_nvtx[:lim]:
                    nvtx_out.append(
                        {
                            "rank": r,
                            "start_ms": _r3(s_us / 1e3),
                            "end_ms": _r3(e_us / 1e3),
                            "dur_ms": _r3((e_us - s_us) / 1e3),
                            "label": lbl,
                            "phase": ph,
                            "depth": depth,
                        }
                    )

        # ---- GPU event lanes (all | compute | comm | h2d | d2h | dma) ----
        else:
            lane_codes: tuple[int, ...] | None = None
            if lane_norm == "compute":
                lane_codes = (tindex.LANE_COMPUTE,)
            elif lane_norm == "comm":
                lane_codes = (tindex.LANE_COMM,)
            elif lane_norm == "h2d":
                lane_codes = (tindex.LANE_H2D,)
            elif lane_norm == "d2h":
                lane_codes = (tindex.LANE_D2H,)
            elif lane_norm == "dma":
                lane_codes = (tindex.LANE_H2D, tindex.LANE_D2H, tindex.LANE_DMA_OTHER)

            where: list[str] = []
            params: list[Any] = []
            use_rtree = has_explicit_window or (ranks is not None and len(want_ranks) < len(all_ranks))

            if use_rtree:
                from_clause = "FROM events_rtree rt JOIN events e ON e.id = rt.id"
                where.append("rt.max_e > ? AND rt.min_s < ? AND rt.min_r >= ? AND rt.max_r <= ?")
                params.extend([lo_us, hi_us, min_r, max_r])
            else:
                from_clause = "FROM events e"
                where.append("e.e_us > ? AND e.s_us < ?")
                params.extend([lo_us, hi_us])

            if lane_codes is not None:
                if len(lane_codes) == 1:
                    where.append("e.lane = ?")
                    params.append(lane_codes[0])
                else:
                    ph_s = ",".join("?" for _ in lane_codes)
                    where.append(f"e.lane IN ({ph_s})")
                    params.extend(lane_codes)

            if cat_id_filter is not None:
                # Note: older DBs may store some kernels under 'other', so only exact-filter cat_id unless 'other'
                where.append("e.cat_id = ?")
                params.append(cat_id_filter)

            if min_dur_us > 0.0:
                where.append("(e.e_us - e.s_us) >= ?")
                params.append(min_dur_us)

            if matched_str_ids is not None:
                if not matched_str_ids:
                    # Regex matched zero strings -> empty result fast-path!
                    rows = []
                else:
                    # SQLite max variables safe check (typical strings table has <1000 entries)
                    if len(matched_str_ids) <= 400:
                        id_list = sorted(matched_str_ids)
                        ph_s = ",".join("?" for _ in id_list)
                        where.append(f"(e.name_id IN ({ph_s}) OR e.label_id IN ({ph_s}) OR e.pg_id IN ({ph_s}))")
                        params.extend(id_list)
                        params.extend(id_list)
                        params.extend(id_list)
                    rows = None
            else:
                rows = None

            if rows is None:
                where_sql = " AND ".join(where)
                if summary:
                    sql = (
                        "SELECT e.rank, e.stream_id, e.lane, e.cat_id, e.name_id, e.label_id, "
                        "e.pg_id, (e.e_us - e.s_us) "
                        f"{from_clause} WHERE {where_sql}"
                    )
                    rows = cur.execute(sql, params).fetchall()
                    pre_counted = False
                elif not has_explicit_window and matched_str_ids is None and cat_id_filter is None:
                    # Full-trace event listing without window/op filter: fast bounded scan with COUNT
                    cnt_row = cur.execute(f"SELECT COUNT(*) {from_clause} WHERE {where_sql}", params).fetchone()
                    total_matched = int(cnt_row[0]) if cnt_row else 0
                    sql = (
                        "SELECT e.rank, e.stream_id, e.lane, e.cat_id, e.name_id, e.label_id, "
                        "e.pg_id, e.s_us, e.e_us, e.rv_us, e.is_straggler "
                        f"{from_clause} WHERE {where_sql} ORDER BY e.s_us ASC LIMIT ?"
                    )
                    rows = cur.execute(sql, [*params, lim + 1]).fetchall()
                    truncated = len(rows) > lim or total_matched > lim
                    rows = rows[:lim]
                    pre_counted = True
                else:
                    sql = (
                        "SELECT e.rank, e.stream_id, e.lane, e.cat_id, e.name_id, e.label_id, "
                        "e.pg_id, e.s_us, e.e_us, e.rv_us, e.is_straggler "
                        f"{from_clause} WHERE {where_sql}"
                    )
                    rows = cur.execute(sql, params).fetchall()
                    pre_counted = False
            else:
                pre_counted = False

            # Filter in Python (rank set, huge regex string sets) & aggregate / collect
            # Fast-path for --summary
            if summary:
                # key: (name_id, cat_id, stream_id, lane) -> [durs_us, ranks_set, label_id]
                agg: dict[tuple[int, int, int, int], list[Any]] = {}
                check_big_re = matched_str_ids is not None and len(matched_str_ids) > 400
                all_ranks_selected = len(want_set) == len(all_ranks)
                for r, sid, ln, cid, nid, lid, pgid, dur_us in rows:
                    if not all_ranks_selected and r not in want_set:
                        continue
                    if check_big_re:
                        if nid not in matched_str_ids and lid not in matched_str_ids and pgid not in matched_str_ids:
                            continue
                    if dur_us <= 0.0:
                        continue
                    total_matched += 1
                    key = (nid, cid, sid, ln)
                    bucket = agg.get(key)
                    if bucket is None:
                        agg[key] = [[dur_us], {r}, lid]
                    else:
                        bucket[0].append(dur_us)
                        bucket[1].add(r)

                for (nid, cid, sid, ln), (durs_us, rset, lid) in agg.items():
                    durs_ms = sorted(d / 1e3 for d in durs_us)
                    tot_ms = sum(durs_ms)
                    raw_nm = strings.get(nid, "")
                    lbl_nm = strings.get(lid, "") or taxonomy.short_kernel_label(raw_nm)
                    l1_k = taxonomy.L1_ID_TO_KEY[cid] if 0 <= cid < len(taxonomy.L1_ID_TO_KEY) else "other"
                    summary_rows.append(
                        {
                            "raw_name": raw_nm,
                            "short_label": lbl_nm,
                            "l1": l1_k,
                            "lane": _LANE_CODE_TO_NAME.get(ln, str(ln)),
                            "stream_id": strings.get(sid, ""),
                            "count": len(durs_ms),
                            "sum_ms": _r3(tot_ms),
                            "avg_ms": _r3(tot_ms / len(durs_ms)),
                            "max_ms": _r3(durs_ms[-1]),
                            "p95_ms": _r3(_percentile(durs_ms, 0.95)),
                            "rank_count": len(rset),
                        }
                    )
                summary_rows.sort(key=lambda x: x["sum_ms"], reverse=True)
                truncated = len(summary_rows) > lim
                summary_rows = summary_rows[:lim]
            else:
                filtered: list[tuple[Any, ...]] = []
                for row in rows:
                    r = row[0]
                    if r not in want_set:
                        continue
                    if matched_str_ids is not None and len(matched_str_ids) > 400:
                        if row[4] not in matched_str_ids and row[5] not in matched_str_ids and row[6] not in matched_str_ids:
                            continue
                    filtered.append(row)
                if not pre_counted:
                    total_matched = len(filtered)
                    filtered.sort(key=lambda x: (x[7], x[0]))
                    truncated = total_matched > lim

                # Compute concurrent overlap stats when scanning a bounded window (<= 50k matched events)
                if has_explicit_window and 0 < len(filtered) <= 50000:
                    comp_by_r: dict[int, list[tuple[float, float]]] = defaultdict(list)
                    comm_by_r: dict[int, list[tuple[float, float]]] = defaultdict(list)
                    dma_by_r: dict[int, list[tuple[float, float]]] = defaultdict(list)
                    streams_by_lane: dict[str, set[str]] = defaultdict(set)
                    for r, sid, ln, _cid, _nid, _lid, _pgid, s_us, e_us, _rv_us, _strag in filtered:
                        cs = max(float(s_us), lo_us)
                        ce = min(float(e_us), hi_us)
                        if ce <= cs:
                            continue
                        st_s = strings.get(sid, "")
                        ln_s = _LANE_CODE_TO_NAME.get(ln, str(ln))
                        if st_s:
                            streams_by_lane[ln_s].add(st_s)
                        if ln == tindex.LANE_COMPUTE:
                            comp_by_r[r].append((cs, ce))
                        elif ln == tindex.LANE_COMM:
                            comm_by_r[r].append((cs, ce))
                        else:
                            dma_by_r[r].append((cs, ce))
                    rks_seen = sorted(set(comp_by_r) | set(comm_by_r) | set(dma_by_r))
                    if rks_seen:
                        comp_tot = comm_tot = dma_tot = ov_cc = ov_cd = exp_c = idle_tot = 0.0
                        win_us = max(1.0, hi_us - lo_us)
                        for rk in rks_seen:
                            mc = tindex._merge_intervals(comp_by_r.get(rk, []))
                            mn = tindex._merge_intervals(comm_by_r.get(rk, []))
                            md = tindex._merge_intervals(dma_by_r.get(rk, []))
                            mall = tindex._merge_intervals(mc + mn + md)
                            c_u = sum(e - s for s, e in mc)
                            n_u = sum(e - s for s, e in mn)
                            d_u = sum(e - s for s, e in md)
                            busy_u = sum(e - s for s, e in mall)
                            # Exact compute-comm overlap via merged union: |A ∩ B| = |A| + |B| - |A ∪ B|
                            cn_u = sum(e - s for s, e in tindex._merge_intervals(mc + mn))
                            cd_u = sum(e - s for s, e in tindex._merge_intervals(mc + md))
                            ov_cc_r = max(0.0, c_u + n_u - cn_u)
                            ov_cd_r = max(0.0, c_u + d_u - cd_u)
                            comp_tot += c_u
                            comm_tot += n_u
                            dma_tot += d_u
                            ov_cc += ov_cc_r
                            ov_cd += ov_cd_r
                            exp_c += max(0.0, n_u - ov_cc_r)
                            idle_tot += max(0.0, win_us - busy_u)
                        nr = len(rks_seen)
                        window_stats = {
                            "ranks_active": nr,
                            "span_ms": _r3(win_us / 1e3),
                            "compute_active_ms": _r3(comp_tot / nr / 1e3),
                            "comm_active_ms": _r3(comm_tot / nr / 1e3),
                            "dma_active_ms": _r3(dma_tot / nr / 1e3),
                            "compute_comm_overlap_ms": _r3(ov_cc / nr / 1e3),
                            "compute_dma_overlap_ms": _r3(ov_cd / nr / 1e3),
                            "exposed_comm_ms": _r3(exp_c / nr / 1e3),
                            "idle_ms": _r3(idle_tot / nr / 1e3),
                            "streams_by_lane": {k: sorted(v)[:6] for k, v in sorted(streams_by_lane.items())},
                        }

                for r, sid, ln, cid, nid, lid, pgid, s_us, e_us, rv_us, is_strag in filtered[:lim]:
                    l1_k = taxonomy.L1_ID_TO_KEY[cid] if 0 <= cid < len(taxonomy.L1_ID_TO_KEY) else "other"
                    ev_row: dict[str, Any] = {
                        "rank": int(r),
                        "lane": _LANE_CODE_TO_NAME.get(ln, str(ln)),
                        "l1": l1_k,
                        "stream_id": strings.get(sid, ""),
                        "start_ms": _r3(float(s_us) / 1e3),
                        "end_ms": _r3(float(e_us) / 1e3),
                        "dur_ms": _r3((float(e_us) - float(s_us)) / 1e3),
                        "short_label": strings.get(lid, ""),
                        "raw_name": strings.get(nid, ""),
                    }
                    if ln == tindex.LANE_COMM:
                        wait_us = max(0.0, float(rv_us) - float(s_us))
                        ev_row["pg"] = strings.get(pgid, "")
                        ev_row["wait_ms"] = _r3(wait_us / 1e3)
                        ev_row["body_ms"] = _r3(max(0.0, float(e_us) - float(rv_us)) / 1e3)
                        ev_row["is_straggler"] = bool(is_strag)
                    events_out.append(ev_row)

            # Attach context barriers / syncs / nvtx when querying bounded window or comm/all
            if has_explicit_window and lane_norm in ("all", "comm"):
                b_rows = cur.execute(
                    "SELECT t_us, start_us, end_us, wait_us, dur_us, op, pg, straggler_rank "
                    "FROM barriers WHERE t_us >= ? AND t_us <= ? "
                    "ORDER BY (wait_us * 1.5 + dur_us) DESC LIMIT 10",
                    (lo_us, hi_us),
                ).fetchall()
                for t_us, s_us, e_us, w_us, d_us, op, pg, sr in sorted(b_rows, key=lambda x: x[0]):
                    barriers_out.append(
                        {
                            "t_ms": _r3(t_us / 1e3),
                            "start_ms": _r3(s_us / 1e3),
                            "end_ms": _r3(e_us / 1e3),
                            "wait_ms": _r3(w_us / 1e3),
                            "dur_ms": _r3(d_us / 1e3),
                            "op": str(op),
                            "pg": str(pg),
                            "straggler_rank": int(sr),
                        }
                    )

            if has_explicit_window and lane_norm == "all":
                s_rows = cur.execute(
                    "SELECT t_us, dur_us, rank, blocked_us, kind FROM syncs "
                    "WHERE (t_us + dur_us) > ? AND t_us < ? AND rank >= ? AND rank <= ? "
                    "ORDER BY dur_us DESC LIMIT 10",
                    (lo_us, hi_us, min_r, max_r),
                ).fetchall()
                for t_us, dur_us, r, blk_us, kind in sorted(s_rows, key=lambda x: x[0]):
                    if r in want_set:
                        syncs_out.append(
                            {
                                "t_ms": _r3(t_us / 1e3),
                                "dur_ms": _r3(dur_us / 1e3),
                                "rank": int(r),
                                "blocked_ms": _r3(blk_us / 1e3),
                                "kind": str(kind),
                            }
                        )
                has_nvtx = cur.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='nvtx'"
                ).fetchone() is not None
                if has_nvtx:
                    n_rows = cur.execute(
                        "SELECT rank, start_us, end_us, label, phase, depth FROM nvtx "
                        "WHERE rank >= ? AND rank <= ? AND end_us > ? AND start_us < ? "
                        "ORDER BY depth ASC, (end_us - start_us) DESC LIMIT 15",
                        (min_r, max_r, lo_us, hi_us),
                    ).fetchall()
                    for r, s_us, e_us, lbl, ph, depth in sorted(n_rows, key=lambda x: (x[5], x[1])):
                        if r in want_set:
                            nvtx_out.append(
                                {
                                    "rank": int(r),
                                    "start_ms": _r3(s_us / 1e3),
                                    "end_ms": _r3(e_us / 1e3),
                                    "dur_ms": _r3((e_us - s_us) / 1e3),
                                    "label": str(lbl),
                                    "phase": str(ph),
                                    "depth": int(depth),
                                }
                            )
                else:
                    p_rows = cur.execute(
                        "SELECT rank, start_us, end_us, phase FROM phases "
                        "WHERE rank >= ? AND rank <= ? AND end_us > ? AND start_us < ? "
                        "ORDER BY start_us ASC LIMIT 15",
                        (min_r, max_r, lo_us, hi_us),
                    ).fetchall()
                    for r, s_us, e_us, ph in p_rows:
                        if r in want_set:
                            nvtx_out.append(
                                {
                                    "rank": int(r),
                                    "start_ms": _r3(s_us / 1e3),
                                    "end_ms": _r3(e_us / 1e3),
                                    "dur_ms": _r3((e_us - s_us) / 1e3),
                                    "label": str(ph),
                                    "phase": str(ph),
                                    "depth": 0,
                                }
                            )

    elapsed_ms = (time.perf_counter() - t0) * 1e3
    returned_cnt = (
        len(summary_rows)
        if summary
        else (len(syncs_out) if lane_norm == "sync" else (len(nvtx_out) if lane_norm == "nvtx" else len(events_out)))
    )
    return {
        "schema_version": QUERY_SCHEMA,
        "target": str(target),
        "query": {
            "window_ms": [_r3(lo_ms), _r3(hi_ms)],
            "ranks": want_ranks,
            "lane": lane_norm,
            "op": op_regex,
            "category": cat_l1,
            "min_dur_ms": _r3(min_dur_ms),
            "limit": lim,
            "summary": bool(summary),
        },
        "meta": {
            "step_span_ms": _r3(step_span_ms),
            "all_ranks": all_ranks,
            "total_matched": total_matched,
            "returned": returned_cnt,
            "truncated": bool(truncated),
            "query_ms": _r2(elapsed_ms),
        },
        "window_stats": window_stats,
        "summary": summary_rows if summary else None,
        "events": events_out if (not summary and lane_norm not in ("sync", "nvtx")) else None,
        "barriers": barriers_out,
        "syncs": syncs_out,
        "nvtx": nvtx_out,
    }


def format_query_md(rep: dict[str, Any]) -> str:
    q = rep["query"]
    m = rep["meta"]
    w = q["window_ms"]
    lines = [
        f"# RSI Query (`lane={q['lane']}`, win=`[{w[0]}, {w[1]}]`ms, matched={m['total_matched']}, returned={m['returned']}, {m['query_ms']:.1f}ms)",
    ]
    ws = rep.get("window_stats") or {}
    if ws:
        lines.append(
            f"- **Window Overlap** ({ws['ranks_active']} ranks, span={ws['span_ms']:.2f}ms): "
            f"comp={ws['compute_active_ms']:.2f}ms, comm={ws['comm_active_ms']:.2f}ms "
            f"(ov={ws['compute_comm_overlap_ms']:.2f}ms, exp={ws['exposed_comm_ms']:.2f}ms), "
            f"dma={ws['dma_active_ms']:.2f}ms (ov={ws['compute_dma_overlap_ms']:.2f}ms), idle={ws['idle_ms']:.2f}ms"
        )

    if q["summary"]:
        rows = rep.get("summary") or []
        lines.extend([
            "",
            "| Kernel / Op | L1 | Stream | Cnt | Sum ms | Avg ms | P95 ms | Max ms |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ])
        for r in rows:
            lines.append(
                f"| `{_truncate_str(r['raw_name'], 52)}` | {r['l1']} | {r['stream_id'] or '-'} | "
                f"{r['count']} | {r['sum_ms']:.3f} | {r['avg_ms']:.3f} | {r['p95_ms']:.3f} | {r['max_ms']:.3f} |"
            )
    else:
        evs = rep.get("events")
        if evs is not None:
            lines.extend([
                "",
                "| Rank | Lane | L1 | Stream | Start ms | Dur ms | Label |",
                "|---:|---|---|---|---:|---:|---|",
            ])
            for e in evs:
                extra = f" (pg={e['pg']}, w={e['wait_ms']:.2f}ms)" if e.get("pg") else ""
                lines.append(
                    f"| r{e['rank']} | {e['lane']} | {e['l1']} | {e['stream_id'] or '-'} | "
                    f"{e['start_ms']:.3f} | {e['dur_ms']:.3f} | `{_truncate_str(e['short_label'] or e['raw_name'], 42)}`{extra} |"
                )

    if rep.get("barriers"):
        lines.append("")
        lines.append(f"## Barriers ({len(rep['barriers'])})")
        for b in rep["barriers"]:
            lines.append(
                f"- t={b['t_ms']:.2f}ms `{b['op']}` pg=`{b['pg']}` wait={b['wait_ms']:.2f}ms dur={b['dur_ms']:.2f}ms straggler=r{b['straggler_rank']}"
            )
    if rep.get("syncs"):
        lines.append("")
        lines.append(f"## Syncs ({len(rep['syncs'])})")
        for s in rep["syncs"]:
            lines.append(
                f"- t={s['t_ms']:.2f}ms r{s['rank']} `{s['kind']}` dur={s['dur_ms']:.3f}ms blocked={s['blocked_ms']:.3f}ms"
            )
    if rep.get("nvtx"):
        lines.append("")
        lines.append(f"## NVTX / Phases ({len(rep['nvtx'])})")
        for n in rep["nvtx"]:
            lines.append(
                f"- r{n['rank']} d{n['depth']} [{n['start_ms']:.2f}, {n['end_ms']:.2f}]ms ({n['dur_ms']:.2f}ms) `{n['label']}` ({n['phase']})"
            )
    return "\n".join(lines)


# ---------- 3. `profiler_rsi diff` (RSI keep/discard gate) ----------

def build_diff(
    base_target: str,
    base_payload: dict[str, Any],
    cand_target: str,
    cand_payload: dict[str, Any],
    *,
    gate_pct: float = 0.80,
    base_stale: bool = False,
    cand_stale: bool = False,
) -> dict[str, Any]:
    """Compare baseline vs candidate ``summary.json`` payloads for the RSI keep/discard loop."""
    b_obs = base_payload.get("observe") if isinstance(base_payload.get("observe"), dict) else {}
    c_obs = cand_payload.get("observe") if isinstance(cand_payload.get("observe"), dict) else {}
    b_ac = eg_cache.ensure_analysis_compat(base_payload)
    c_ac = eg_cache.ensure_analysis_compat(cand_payload)

    b_ranks = max(1, int(b_ac.get("rank_count") or len((b_obs.get("summary") or {}).get("ranks") or []) or 1))
    c_ranks = max(1, int(c_ac.get("rank_count") or len((c_obs.get("summary") or {}).get("ranks") or []) or 1))
    b_kind = str(base_payload.get("trace_kind") or (b_obs.get("summary") or {}).get("trace_kind") or "unknown")
    c_kind = str(cand_payload.get("trace_kind") or (c_obs.get("summary") or {}).get("trace_kind") or "unknown")
    b_clock = _clock_alignment_mode(base_payload, b_ranks)
    c_clock = _clock_alignment_mode(cand_payload, c_ranks)

    b_bud = _extract_wall_clock_budget(base_payload)
    c_bud = _extract_wall_clock_budget(cand_payload)

    b_step = float(b_bud["step_ms"])
    c_step = float(c_bud["step_ms"])
    delta_step = c_step - b_step
    speedup_pct = ((b_step - c_step) / b_step * 100.0) if b_step > 0 else 0.0
    passes_gate = bool(b_step > 0 and speedup_pct >= float(gate_pct))

    if passes_gate:
        verdict_summary = (
            f"KEEP: candidate is {speedup_pct:+.2f}% faster ({delta_step:+.2f} ms; "
            f"meets gate >= {gate_pct:.2f}%)."
        )
    elif speedup_pct > 0.0:
        verdict_summary = (
            f"DISCARD (below gate): candidate is {speedup_pct:+.2f}% faster ({delta_step:+.2f} ms), "
            f"below gate {gate_pct:.2f}%."
        )
    elif speedup_pct < 0.0:
        verdict_summary = (
            f"DISCARD (regression): candidate is {abs(speedup_pct):.2f}% slower ({delta_step:+.2f} ms)."
        )
    else:
        verdict_summary = f"DISCARD (neutral): 0.00% step-time change (gate {gate_pct:.2f}%)."

    causal_waterfall = {
        "delta_compute_ms": _r3(float(c_bud["pure_compute_ms"]) - float(b_bud["pure_compute_ms"])),
        "delta_overlap_ms": _r3(float(c_bud["overlap_ms"]) - float(b_bud["overlap_ms"])),
        "delta_exposed_comm_ms": _r3(float(c_bud["exposed_comm_ms"]) - float(b_bud["exposed_comm_ms"])),
        "delta_dma_ms": _r3(float(c_bud["exposed_dma_ms"]) - float(b_bud["exposed_dma_ms"])),
        "delta_idle_ms": _r3(float(c_bud["idle_ms"]) - float(b_bud["idle_ms"])),
        "delta_comm_wait_ms": _r3(float(c_bud["comm_wait_ms"]) - float(b_bud["comm_wait_ms"])),
        "delta_comm_body_ms": _r3(float(c_bud["comm_body_ms"]) - float(b_bud["comm_body_ms"])),
    }

    cmp = eg_passes.compare_observations(b_obs, c_obs)
    all_deltas: list[dict[str, Any]] = []

    # 1. Kernel deltas
    for row in cmp.get("kernel_deltas") or []:
        if not isinstance(row, dict):
            continue
        d = float(row.get("delta_ms") or 0.0)
        if abs(d) < 0.05:
            continue
        raw_nm = str(row.get("name") or "")
        cat = str(row.get("category") or "Other")
        l1 = taxonomy.l1_from_category(cat)
        if l1 == "other" and cat in ("", "Other"):
            l1 = taxonomy.classify_kernel_l1(raw_nm)
        all_deltas.append(
            {
                "scope": "kernel",
                "name": _truncate_str(raw_nm, 100),
                "short_label": taxonomy.short_kernel_label(raw_nm, cat),
                "l1": l1,
                "base_ms": _r3(float(row.get("base_ms") or 0.0)),
                "cand_ms": _r3(float(row.get("cand_ms") or 0.0)),
                "delta_ms": _r3(d),
                "delta_pct": row.get("delta_pct"),
            }
        )

    # 2. L1 Category deltas
    b_cats = {c["key"]: float(c.get("total_ms") or 0.0) for c in (b_ac.get("categories") or []) if isinstance(c, dict) and "key" in c}
    c_cats = {c["key"]: float(c.get("total_ms") or 0.0) for c in (c_ac.get("categories") or []) if isinstance(c, dict) and "key" in c}
    for k in sorted(set(b_cats) | set(c_cats)):
        bv, cv = b_cats.get(k, 0.0), c_cats.get(k, 0.0)
        d = cv - bv
        if abs(d) < 0.05:
            continue
        pct = _r2(100.0 * d / bv) if bv > 0 else None
        all_deltas.append(
            {
                "scope": "category",
                "name": k,
                "short_label": taxonomy.l1_to_en(k),
                "l1": k,
                "base_ms": _r3(bv),
                "cand_ms": _r3(cv),
                "delta_ms": _r3(d),
                "delta_pct": pct,
            }
        )

    # 3. Comm PG deltas
    for row in cmp.get("comm_pg_deltas") or []:
        if not isinstance(row, dict):
            continue
        br = float(row.get("base_raw_ms") or 0.0)
        cr = float(row.get("cand_raw_ms") or 0.0)
        d = cr - br
        if abs(d) < 0.05:
            continue
        pct = _r2(100.0 * d / br) if br > 0 else None
        all_deltas.append(
            {
                "scope": "comm_pg",
                "name": str(row.get("pg") or ""),
                "short_label": str(row.get("pg") or "").split("[", 1)[0],
                "l1": "comm",
                "base_ms": _r3(br),
                "cand_ms": _r3(cr),
                "delta_ms": _r3(d),
                "delta_pct": pct,
            }
        )

    # 4. Sync / stall / DMA side-effect deltas (normalized per-rank!)
    b_sb = b_obs.get("sync_bubbles") if isinstance(b_obs.get("sync_bubbles"), dict) else {}
    c_sb = c_obs.get("sync_bubbles") if isinstance(c_obs.get("sync_bubbles"), dict) else {}
    b_ds = b_obs.get("device_sync_serialization") if isinstance(b_obs.get("device_sync_serialization"), dict) else {}
    c_ds = c_obs.get("device_sync_serialization") if isinstance(c_obs.get("device_sync_serialization"), dict) else {}
    b_sb_drain = (
        float(b_sb["sync_drain_bubble_per_rank_ms"])
        if b_sb.get("sync_drain_bubble_per_rank_ms") is not None
        else _safe_float(b_obs, "sync_bubbles", "sync_drain_bubble_ms") / b_ranks
    )
    c_sb_drain = (
        float(c_sb["sync_drain_bubble_per_rank_ms"])
        if c_sb.get("sync_drain_bubble_per_rank_ms") is not None
        else _safe_float(c_obs, "sync_bubbles", "sync_drain_bubble_ms") / c_ranks
    )
    b_ds_ser = (
        float(b_ds["serialized_async_per_rank_ms"])
        if b_ds.get("serialized_async_per_rank_ms") is not None
        else _safe_float(b_obs, "device_sync_serialization", "serialized_async_ms") / b_ranks
    )
    c_ds_ser = (
        float(c_ds["serialized_async_per_rank_ms"])
        if c_ds.get("serialized_async_per_rank_ms") is not None
        else _safe_float(c_obs, "device_sync_serialization", "serialized_async_ms") / c_ranks
    )
    for nm, lbl, bv, cv in (
        ("host_sync_stall_ms", "Host/Sync Stall", float(b_bud["host_sync_stall_ms"]), float(c_bud["host_sync_stall_ms"])),
        ("sync_drain_bubble_ms", "Stream-Sync Drain", b_sb_drain, c_sb_drain),
        ("device_sync_serialized_ms", "DeviceSync Serialized", b_ds_ser, c_ds_ser),
        ("exposed_dma_ms", "Exposed DMA", float(b_bud["exposed_dma_ms"]), float(c_bud["exposed_dma_ms"])),
    ):
        d = cv - bv
        if abs(d) < 0.05:
            continue
        pct = _r2(100.0 * d / bv) if bv > 0 else None
        all_deltas.append(
            {
                "scope": "system",
                "name": nm,
                "short_label": lbl,
                "l1": "system",
                "base_ms": _r3(bv),
                "cand_ms": _r3(cv),
                "delta_ms": _r3(d),
                "delta_pct": pct,
            }
        )

    wins = sorted([x for x in all_deltas if x["delta_ms"] < 0], key=lambda x: x["delta_ms"])[:10]
    regressions = sorted([x for x in all_deltas if x["delta_ms"] > 0], key=lambda x: x["delta_ms"], reverse=True)[:10]

    caveats: list[str] = []
    if b_ranks != c_ranks:
        caveats.append(
            f"Rank count mismatch (base={b_ranks} vs cand={c_ranks}): step_ms and comm wait comparisons may be confounded."
        )
    if b_kind != c_kind:
        caveats.append(
            f"Cross-format comparison (base={b_kind} vs cand={c_kind}): profiler capture overhead and step boundaries may differ."
        )
    if b_step > 0 and c_step > 0 and (max(b_step, c_step) / min(b_step, c_step)) >= 3.0:
        caveats.append(
            f"Large step-span ratio ({b_step:.1f}ms vs {c_step:.1f}ms): verify both traces cover the same number of training steps and capture window."
        )
    if b_clock in ("single_rank", "unaligned") or c_clock in ("single_rank", "unaligned"):
        caveats.append(
            f"Clock alignment differs or is unavailable (base={b_clock}, cand={c_clock}): delta_comm_wait_ms may not be comparable."
        )
    if (b_step > 0 and float(b_bud["idle_ms"]) / b_step >= 0.5) or (c_step > 0 and float(c_bud["idle_ms"]) / c_step >= 0.5):
        caveats.append(
            "At least one trace has >=50% GPU idle (possible init/capture margin); confirm steady-state step boundaries before deciding."
        )
    if base_stale or cand_stale:
        caveats.append("One or both .rsi/summary.json caches are stale relative to source traces; consider re-ingesting with `--force`.")

    return {
        "schema_version": DIFF_SCHEMA,
        "base": {
            "target": str(base_target),
            "trace_kind": b_kind,
            "n_ranks": b_ranks,
            "step_ms": _r3(b_step),
        },
        "cand": {
            "target": str(cand_target),
            "trace_kind": c_kind,
            "n_ranks": c_ranks,
            "step_ms": _r3(c_step),
        },
        "verdict": {
            "base_step_ms": _r3(b_step),
            "cand_step_ms": _r3(c_step),
            "delta_step_ms": _r3(delta_step),
            "speedup_pct": _r2(speedup_pct),
            "gate_pct": _r2(float(gate_pct)),
            "passes_gate": passes_gate,
            "summary": verdict_summary,
        },
        "causal_waterfall": causal_waterfall,
        "wins": wins,
        "regressions": regressions,
        "caveats": caveats,
    }


def format_diff_md(rep: dict[str, Any]) -> str:
    v = rep["verdict"]
    wf = rep["causal_waterfall"]
    lines = [
        f"# RSI Diff Verdict: {'PASS (KEEP)' if v['passes_gate'] else 'FAIL (DISCARD)'}",
        f"- **Summary**: {v['summary']}",
        f"- **Base**: `{rep['base']['target']}` ({rep['base']['trace_kind']}, {rep['base']['n_ranks']}r, {v['base_step_ms']:.2f} ms)",
        f"- **Cand**: `{rep['cand']['target']}` ({rep['cand']['trace_kind']}, {rep['cand']['n_ranks']}r, {v['cand_step_ms']:.2f} ms)",
        "",
        "## Causal Waterfall (cand - base, ms; strictly conserved to delta_step_ms)",
        f"- Compute: `{wf['delta_compute_ms']:+.2f} ms` | Overlap: `{wf['delta_overlap_ms']:+.2f} ms` | "
        f"Exposed Comm: `{wf['delta_exposed_comm_ms']:+.2f} ms` | Exposed DMA: `{wf['delta_dma_ms']:+.2f} ms` | Idle: `{wf['delta_idle_ms']:+.2f} ms`",
        f"- Comm Sub-Attribution (total comm): Wait `{wf['delta_comm_wait_ms']:+.2f} ms` | Body `{wf['delta_comm_body_ms']:+.2f} ms`",
    ]
    if rep.get("wins"):
        lines.extend([
            "",
            "## Top Wins (negative delta = faster)",
            "| Scope | Target | Base ms | Cand ms | Delta ms |",
            "|---|---|---:|---:|---:|",
        ])
        for w in rep["wins"][:8]:
            lines.append(
                f"| {w['scope']} | `{_truncate_str(w['short_label'] or w['name'], 44)}` | "
                f"{w['base_ms']:.2f} | {w['cand_ms']:.2f} | **{w['delta_ms']:+.2f}** |"
            )
    if rep.get("regressions"):
        lines.extend([
            "",
            "## Top Regressions (positive delta = slower)",
            "| Scope | Target | Base ms | Cand ms | Delta ms |",
            "|---|---|---:|---:|---:|",
        ])
        for r in rep["regressions"][:8]:
            lines.append(
                f"| {r['scope']} | `{_truncate_str(r['short_label'] or r['name'], 44)}` | "
                f"{r['base_ms']:.2f} | {r['cand_ms']:.2f} | **{r['delta_ms']:+.2f}** |"
            )
    if rep.get("caveats"):
        lines.append("")
        lines.append("## Caveats")
        for c in rep["caveats"]:
            lines.append(f"- {c}")
    return "\n".join(lines)


# ---------- CLI Entry Points ----------

def main_brief(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="profiler_rsi brief",
        description="Emit a token-budgeted RSI diagnostic brief from .rsi/summary.json.",
    )
    ap.add_argument("target", help="Trace file, multi-rank trace directory, or .rsi/summary.json")
    fmt = ap.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="Emit pure JSON (rsi.brief.v1) on stdout")
    fmt.add_argument("--md", action="store_true", help="Emit concise Markdown on stdout (default)")
    ap.add_argument("--top", type=int, default=6, help="Max ROI-ranked opportunities (default: 6)")
    ap.add_argument("--max-chars", type=int, default=8000, help="Output character budget (default: 8000)")
    ap.add_argument("--cache-dir", default=None, help="Explicit cache root directory")
    ap.add_argument("--ingest", action="store_true", help="Auto-ingest if unindexed or refresh if stale")
    ap.add_argument("--no-ingest", action="store_true", help="Strictly disable automatic small-trace ingest (always fail-fast exit 3)")
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_BAD_ARGS

    payload, info, rc = _load_or_ingest_summary(
        args.target,
        cache_dir=args.cache_dir,
        allow_ingest=args.ingest,
        no_ingest=args.no_ingest,
    )
    if rc != EXIT_OK or payload is None or info is None:
        return rc

    brief = build_brief(
        args.target,
        payload,
        has_timeline_index=bool(info.get("has_timeline_index")),
        stale=bool(info.get("stale")),
        top_n=args.top,
    )
    if info.get("stale"):
        brief["cache_stale"] = True
        brief["cache_rev"] = int(info.get("cache_rev") or 0)
        if info.get("stale_reason"):
            brief["stale_reason"] = str(info["stale_reason"])
    if args.json:
        print(_fit_brief_json_budget(brief, args.max_chars))
    else:
        print(format_brief_md(brief, max_chars=args.max_chars))
    return EXIT_OK


def main_query(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="profiler_rsi query",
        description="Sub-50ms windowed drill-down over .rsi/timeline.sqlite R-Tree index.",
    )
    ap.add_argument("target", help="Indexed trace file, directory, or .rsi/summary.json")
    ap.add_argument("--window", nargs=2, type=float, metavar=("LO", "HI"), default=None, help="Time window in ms [LO, HI]")
    ap.add_argument("--rank", action="append", default=None, help="Filter rank(s), e.g. --rank 0 or --rank 0,1")
    ap.add_argument(
        "--lane",
        default="all",
        choices=("all", "compute", "comm", "h2d", "d2h", "dma", "sync", "nvtx"),
        help="Timeline lane to query (default: all)",
    )
    ap.add_argument("--op", default=None, help="Case-insensitive regex matched against kernel/op/PG/NVTX name")
    ap.add_argument("--category", default=None, help="Filter by L1 category (attn|comm|gemm|gdn|moe|norm|elementwise|dma|other)")
    ap.add_argument("--min-dur-ms", type=float, default=0.0, help="Minimum event duration in ms (default: 0)")
    ap.add_argument("--limit", type=int, default=30, help="Maximum returned events or summary groups (default: 30)")
    ap.add_argument("--summary", action="store_true", help="Aggregate matched events by (raw_name, l1, stream_id)")
    fmt = ap.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="Emit pure JSON (rsi.query.v1) on stdout")
    fmt.add_argument("--md", action="store_true", help="Emit concise Markdown on stdout (default)")
    ap.add_argument("--cache-dir", default=None, help="Explicit cache root directory")
    ap.add_argument("--ingest", action="store_true", help="Auto-ingest if timeline index is missing")
    ap.add_argument("--no-ingest", action="store_true", help="Strictly disable automatic small-trace ingest")
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_BAD_ARGS

    p = Path(args.target)
    if not p.exists():
        _err(f"error: target path does not exist: {args.target}")
        return EXIT_BAD_ARGS

    if args.window is not None and args.window[1] <= args.window[0]:
        _err(f"error: --window requires LO < HI, got [{args.window[0]}, {args.window[1]}]")
        return EXIT_BAD_ARGS

    try:
        ranks = _parse_rank_list(args.rank)
    except ValueError as exc:
        _err(f"error: invalid --rank value: {exc}")
        return EXIT_BAD_ARGS

    sqlite_path = eg_cache.find_timeline_index_path(p, cache_root=args.cache_dir)
    if sqlite_path is None:
        raw_bytes = _estimate_raw_trace_bytes(p)
        should_ingest = bool(args.ingest) or (not args.no_ingest and raw_bytes <= _AUTO_INGEST_MAX_BYTES)
        if should_ingest:
            def _qprog(stage: str, pct: int, msg: str) -> None:
                _err(f"[ingest {pct:3d}%] {stage}: {msg}")

            try:
                res = eg_cache.ingest_trace(p, cache_root=args.cache_dir, build_timeline=True, progress_cb=_qprog)
                sqlite_path = res.get("timeline_path") or eg_cache.find_timeline_index_path(p, cache_root=args.cache_dir)
            except Exception as exc:
                _err(f"error: ingest failed for {args.target}: {type(exc).__name__}: {exc}")
                return EXIT_BAD_ARGS
        if sqlite_path is None:
            _err(
                f"error: no .rsi/timeline.sqlite index found for: {args.target}\n"
                f"hint: run `profiler_rsi ingest {_shell_quote(args.target)}` (or pass `--ingest`) first."
            )
            return EXIT_NOT_INDEXED

    try:
        rep = query_timeline(
            args.target,
            sqlite_path=sqlite_path,
            window_ms=(args.window[0], args.window[1]) if args.window is not None else None,
            ranks=ranks,
            lane=args.lane,
            op_regex=args.op,
            category=args.category,
            min_dur_ms=args.min_dur_ms,
            limit=args.limit,
            summary=args.summary,
        )
    except (re.error, ValueError) as exc:
        _err(f"error: invalid query argument: {exc}")
        return EXIT_BAD_ARGS
    except sqlite3.Error as exc:
        _err(f"error: failed to query timeline index {sqlite_path}: {exc}")
        return EXIT_BAD_ARGS

    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(format_query_md(rep))
    return EXIT_OK


def main_diff(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="profiler_rsi diff",
        description="Compare baseline vs candidate .rsi/summary.json for the RSI keep/discard loop.",
    )
    ap.add_argument("base", help="Baseline trace path, directory, or .rsi/summary.json")
    ap.add_argument("cand", help="Candidate trace path, directory, or .rsi/summary.json")
    fmt = ap.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="Emit pure JSON (rsi.diff.v1) on stdout")
    fmt.add_argument("--md", action="store_true", help="Emit concise Markdown on stdout (default)")
    ap.add_argument("--gate-pct", type=float, default=0.80, help="Minimum speedup %% to pass gate (default: 0.80)")
    ap.add_argument("--cache-dir", default=None, help="Explicit cache root directory")
    ap.add_argument("--ingest", action="store_true", help="Auto-ingest if unindexed or refresh if stale")
    ap.add_argument("--no-ingest", action="store_true", help="Strictly disable automatic small-trace ingest")
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_BAD_ARGS

    b_payload, b_info, b_rc = _load_or_ingest_summary(
        args.base,
        cache_dir=args.cache_dir,
        allow_ingest=args.ingest,
        no_ingest=args.no_ingest,
    )
    if b_rc != EXIT_OK or b_payload is None or b_info is None:
        return b_rc
    c_payload, c_info, c_rc = _load_or_ingest_summary(
        args.cand,
        cache_dir=args.cache_dir,
        allow_ingest=args.ingest,
        no_ingest=args.no_ingest,
    )
    if c_rc != EXIT_OK or c_payload is None or c_info is None:
        return c_rc

    rep = build_diff(
        args.base,
        b_payload,
        args.cand,
        c_payload,
        gate_pct=args.gate_pct,
        base_stale=bool(b_info.get("stale")),
        cand_stale=bool(c_info.get("stale")),
    )
    if b_info.get("stale") or c_info.get("stale"):
        rep["cache_stale"] = True
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(format_diff_md(rep))
    return EXIT_OK
