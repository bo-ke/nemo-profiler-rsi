"""Perfetto / Chrome Trace overlay exporter for Execution Graph diagnosis (pure stdlib).

Produces a lightweight, standard Chrome Trace JSON (``.json`` or ``.json.gz``) that
injects 5 dedicated Execution Graph diagnostic tracks per rank (opens in Perfetto in <1s even for
8-rank traces):
  1. ``Critical Path (+Tukey Outliers)``
  2. ``Collective Split (Wait w_p vs Body c_p)``
  3. ``Sync & Host Stalls`` (stream-sync drain bubbles + cudaDeviceSynchronize)
  4. ``DMA HoL & Safe Free Windows``
  5. ``Diagnose Root Causes`` (optional, when ``diagnose`` is enabled)

Optionally supports ``merge_rank`` + ``window_s`` to slice and fuse the original raw
PyTorch Chrome trace events for a single rank inside the zoomed hotspot window, aligned
to the exact same microsecond timeline.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from profiler_rsi.execution_graph.ir import ExecutionInstance
from profiler_rsi.execution_graph import passes

_TID_CP = 101
_TID_COMM = 102
_TID_SYNC = 103
_TID_DMA = 104
_TID_ROOT = 105


def _pid_for_rank(rank: int) -> int:
    return 9000 + int(rank)


def _safe_rank(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _in_window(s_us: float, e_us: float, lo_us: float | None, hi_us: float | None) -> tuple[float, float] | None:
    cs = max(s_us, lo_us) if lo_us is not None else s_us
    ce = min(e_us, hi_us) if hi_us is not None else e_us
    if ce <= cs:
        return None
    return cs, ce


def _emit_rank_track_metadata(events: list[dict[str, Any]], ranks: list[int], *, include_roots: bool) -> None:
    for r in ranks:
        pid = _pid_for_rank(r)
        events.append({"ph": "M", "pid": pid, "tid": 0, "name": "process_name", "args": {"name": f"Execution Graph Overlay [rank-{r}]"}})
        events.append({"ph": "M", "pid": pid, "tid": 0, "name": "process_sort_index", "args": {"sort_index": -100 + r}})
        tracks = [
            (_TID_CP, 1, "1. Critical Path (+Outliers)"),
            (_TID_COMM, 2, "2. Collective Split (Wait vs Body)"),
            (_TID_SYNC, 3, "3. Sync Bubbles & DeviceSync"),
            (_TID_DMA, 4, "4. DMA HoL & Safe Free Windows"),
        ]
        if include_roots:
            tracks.append((_TID_ROOT, 5, "5. Diagnose Root Causes"))
        for tid, sidx, tname in tracks:
            events.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_name", "args": {"name": tname}})
            events.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_sort_index", "args": {"sort_index": sidx}})


def _merge_raw_rank_slice(
    inst: ExecutionInstance,
    merge_rank: int,
    lo_us: float | None,
    hi_us: float | None,
    events: list[dict[str, Any]],
) -> int:
    """Slice and time-align original Chrome trace events for ``merge_rank`` into ``events``."""
    if lo_us is not None and hi_us is not None and hi_us <= lo_us:
        return 0
    meta = inst.metadata if isinstance(inst.metadata, dict) else {}
    rpaths = meta.get("rank_trace_paths") if isinstance(meta.get("rank_trace_paths"), dict) else {}
    roffsets = meta.get("rank_ts_offset_us") if isinstance(meta.get("rank_ts_offset_us"), dict) else {}
    raw_path = rpaths.get(merge_rank)
    if not raw_path:
        raw_path = rpaths.get(str(merge_rank))
    if not raw_path:
        # Fallback for single-rank chrome_trace instances lacking explicit rank_trace_paths
        tp = meta.get("trace_path")
        inst_ranks = sorted({n.rank for n in inst.nodes.values()} | {k.rank for k in inst.kernels})
        if tp and meta.get("source_kind") == "chrome_trace" and (not inst_ranks or inst_ranks == [merge_rank]):
            raw_path = tp
    if not raw_path:
        raise ValueError(
            f"Raw Chrome trace path unavailable for rank {merge_rank} "
            f"(available ranks: {sorted(rpaths.keys(), key=str)})"
        )
    if merge_rank in roffsets and _is_finite_num(roffsets[merge_rank]):
        offset_us = float(roffsets[merge_rank])
    elif str(merge_rank) in roffsets and _is_finite_num(roffsets[str(merge_rank)]):
        offset_us = float(roffsets[str(merge_rank)])
    else:
        t0_raw = meta.get("trace_t0_us", 0.0)
        offset_us = -float(t0_raw) if _is_finite_num(t0_raw) else 0.0

    p = Path(raw_path)
    opener = gzip.open if p.name.lower().endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    raw_events = data.get("traceEvents", []) if isinstance(data, dict) else data
    if not isinstance(raw_events, list):
        return 0

    added = 0
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        ph = ev.get("ph")
        if ph == "M":
            events.append(ev)
            added += 1
            continue
        ts_raw = ev.get("ts")
        if not _is_finite_num(ts_raw):
            continue
        ts_al = float(ts_raw) + offset_us
        dur_raw = ev.get("dur")
        dur = float(dur_raw) if _is_finite_num(dur_raw) else 0.0
        end_al = ts_al + max(0.0, dur)
        if lo_us is not None and end_al < lo_us:
            continue
        if hi_us is not None and ts_al > hi_us:
            continue
        ev_copy = dict(ev)
        ev_copy["ts"] = round(ts_al, 3)
        events.append(ev_copy)
        added += 1
    return added


def build_perfetto_overlay(
    inst: ExecutionInstance,
    *,
    obs: dict[str, Any] | None = None,
    diag: dict[str, Any] | None = None,
    run_diagnose: bool = False,
    window_s: tuple[float, float] | None = None,
    merge_rank: int | None = None,
    min_cp_dur_us: float = 50.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a Chrome Trace / Perfetto overlay dict and summary stats."""
    meta = inst.metadata if isinstance(inst.metadata, dict) else {}
    applied_at_load = meta.get("window_s_applied")
    eff_window_s = None if applied_at_load is not None else window_s
    if eff_window_s is not None and float(eff_window_s[1]) <= float(eff_window_s[0]):
        raise ValueError(f"window_s must satisfy lo < hi, got {eff_window_s!r}")

    if obs is None:
        obs = passes.observe(inst, window_s=eff_window_s, include_path_ids=True, include_timeline=False)
    if diag is None and run_diagnose:
        diag = passes.diagnose(inst)

    # Determine aligned microsecond bounds for optional window filtering
    t_base_us = min((k.start_us for k in inst.kernels), default=0.0)
    if not inst.kernels:
        valid_starts = [n.start_us for n in inst.nodes.values() if n.is_valid and n.start_us is not None]
        t_base_us = min(valid_starts, default=0.0)

    if eff_window_s is not None:
        lo_us: float | None = t_base_us + float(eff_window_s[0]) * 1e6
        hi_us: float | None = t_base_us + float(eff_window_s[1]) * 1e6
    else:
        lo_us = None
        hi_us = None

    ranks = sorted({n.rank for n in inst.nodes.values()} | {k.rank for k in inst.kernels})
    events: list[dict[str, Any]] = []
    _emit_rank_track_metadata(events, ranks, include_roots=diag is not None)

    counts = {"cp": 0, "comm_wait": 0, "comm_body": 0, "sync": 0, "dma": 0, "roots": 0, "merged_raw": 0}

    # Track 1: Critical Path (+Tukey Outliers)
    cp = obs.get("critical_path") or {}
    cp_ids = cp.get("path_node_ids") or []
    if not cp_ids:
        cp_full = passes.critical_path(inst)
        cp_ids = cp_full.get("path_node_ids") or []
        cp = cp_full
    outlier_ids = {str(o.get("node_id")) for o in (cp.get("outliers_on_path") or []) if isinstance(o, dict)}

    for nid in cp_ids:
        n = inst.nodes.get(nid)
        if n is None or not n.is_valid:
            continue
        dur = float(n.duration_us or 0.0)
        is_out = nid in outlier_ids
        if not is_out and dur < min_cp_dur_us:
            continue
        clipped = _in_window(float(n.start_us or 0.0), float(n.end_us or 0.0), lo_us, hi_us)
        if clipped is None:
            continue
        cs, ce = clipped
        events.append(
            {
                "ph": "X",
                "pid": _pid_for_rank(n.rank),
                "tid": _TID_CP,
                "ts": round(cs, 3),
                "dur": round(ce - cs, 3),
                "cat": "exec_graph.critical_path",
                "name": f"{'[OUTLIER] ' if is_out else ''}{n.kind}: {n.op}",
                "cname": "terrible" if is_out else "thread_state_running",
                "args": {
                    "node_id": nid,
                    "kind": n.kind,
                    "op": n.op,
                    "stream": n.stream,
                    "outlier": is_out,
                    "duration_ms": round(dur / 1e3, 3),
                    "start_gap_ms": round((n.start_gap_us or 0.0) / 1e3, 3),
                },
            }
        )
        counts["cp"] += 1

    # Track 2: Collective Split (Barrier Wait w_p vs Comm Body c_p)
    for n in inst.nodes.values():
        if not n.is_valid or not n.comm_semantics.carries_comm():
            continue
        s = float(n.start_us or 0.0)
        e = float(n.end_us or 0.0)
        rv = float(n.rendezvous_us) if n.rendezvous_us is not None else s
        rv = max(s, min(e, rv))
        pid = _pid_for_rank(n.rank)
        pg = n.comm_scope or n.meta.get("pg_domain") or "comm"
        if rv > s + 1.0:
            clipped = _in_window(s, rv, lo_us, hi_us)
            if clipped is not None:
                cs, ce = clipped
                events.append(
                    {
                        "ph": "X",
                        "pid": pid,
                        "tid": _TID_COMM,
                        "ts": round(cs, 3),
                        "dur": round(ce - cs, 3),
                        "cat": "exec_graph.comm_wait",
                        "name": f"WAIT w_p [{pg}] {n.op}",
                        "cname": "yellow",
                        "args": {
                            "collective_id": n.collective_id,
                            "pg": pg,
                            "barrier_wait_ms": round((rv - s) / 1e3, 3),
                            "comm_body_ms": round((e - rv) / 1e3, 3),
                        },
                    }
                )
                counts["comm_wait"] += 1
        if e > rv + 1.0:
            clipped = _in_window(rv, e, lo_us, hi_us)
            if clipped is not None:
                cs, ce = clipped
                events.append(
                    {
                        "ph": "X",
                        "pid": pid,
                        "tid": _TID_COMM,
                        "ts": round(cs, 3),
                        "dur": round(ce - cs, 3),
                        "cat": "exec_graph.comm_body",
                        "name": f"BODY c_p [{pg}] {n.op}",
                        "cname": "bad",
                        "args": {
                            "collective_id": n.collective_id,
                            "pg": pg,
                            "barrier_wait_ms": round((rv - s) / 1e3, 3),
                            "comm_body_ms": round((e - rv) / 1e3, 3),
                        },
                    }
                )
                counts["comm_body"] += 1

    # Track 3: Stream-Sync Drain Bubbles & DeviceSync Serialization
    # Note: sync_bubbles, device_sync_serialization, and dma_window_analysis already emit
    # aligned start_ms/end_ms directly (s_us / 1e3), NOT shifted by t_base_us.
    sb = obs.get("sync_bubbles") or {}
    for b in sb.get("top_bubbles") or []:
        if b.get("start_ms") is None:
            continue
        s = float(b["start_ms"]) * 1e3
        dur_us = max(float(b.get("drain_bubble_ms") or b.get("bubble_ms") or 0.0) * 1e3, 10.0)
        clipped = _in_window(s, s + dur_us, lo_us, hi_us)
        if clipped is None:
            continue
        cs, ce = clipped
        r = _safe_rank(b.get("rank"))
        events.append(
            {
                "ph": "X",
                "pid": _pid_for_rank(r),
                "tid": _TID_SYNC,
                "ts": round(cs, 3),
                "dur": round(ce - cs, 3),
                "cat": "exec_graph.sync_bubble",
                "name": f"SyncBubble: {b.get('cpu_op') or b.get('api') or 'sync'}",
                "cname": "terrible",
                "args": dict(b),
            }
        )
        counts["sync"] += 1

    ds = obs.get("device_sync_serialization") or {}
    for ev in ds.get("top_sync_events") or []:
        if ev.get("start_ms") is None:
            continue
        s = float(ev["start_ms"]) * 1e3
        dur_ms = ev.get("dur_ms")
        if dur_ms is None:
            dur_ms = ev.get("sync_dur_ms")
        if dur_ms is None:
            dur_ms = ev.get("serialized_async_ms")
        dur_us = max(float(dur_ms or 0.0) * 1e3, 10.0)
        clipped = _in_window(s, s + dur_us, lo_us, hi_us)
        if clipped is None:
            continue
        cs, ce = clipped
        r = _safe_rank(ev.get("rank"))
        events.append(
            {
                "ph": "X",
                "pid": _pid_for_rank(r),
                "tid": _TID_SYNC,
                "ts": round(cs, 3),
                "dur": round(ce - cs, 3),
                "cat": "exec_graph.device_sync",
                "name": f"cudaDeviceSynchronize (blocked={ev.get('serialized_async_ms', 0)}ms)",
                "cname": "rail_response",
                "args": dict(ev),
            }
        )
        counts["sync"] += 1

    # Track 4: DMA HoL & Top Safe Free Windows
    dma = obs.get("dma_window_analysis") or {}
    for h in dma.get("top_hol_events") or []:
        if h.get("start_ms") is None:
            continue
        s = float(h["start_ms"]) * 1e3
        blocked_ms = h.get("hol_blocked_ms")
        if blocked_ms is None:
            blocked_ms = h.get("blocked_ms")
        blocked_val = float(blocked_ms or 0.0)
        dur_us = max(blocked_val * 1e3, 10.0)
        clipped = _in_window(s, s + dur_us, lo_us, hi_us)
        if clipped is None:
            continue
        cs, ce = clipped
        r = _safe_rank(h.get("rank"))
        events.append(
            {
                "ph": "X",
                "pid": _pid_for_rank(r),
                "tid": _TID_DMA,
                "ts": round(cs, 3),
                "dur": round(ce - cs, 3),
                "cat": "exec_graph.dma_hol",
                "name": f"D2H HoL Blocked ({round(blocked_val, 3)}ms)",
                "cname": "terrible",
                "args": dict(h),
            }
        )
        counts["dma"] += 1

    for w in (dma.get("top_d2h_free_windows") or [])[:25]:
        if w.get("start_ms") is None or w.get("end_ms") is None:
            continue
        s = float(w["start_ms"]) * 1e3
        e = float(w["end_ms"]) * 1e3
        clipped = _in_window(s, e, lo_us, hi_us)
        if clipped is None:
            continue
        cs, ce = clipped
        r = _safe_rank(w.get("rank"))
        events.append(
            {
                "ph": "X",
                "pid": _pid_for_rank(r),
                "tid": _TID_DMA,
                "ts": round(cs, 3),
                "dur": round(ce - cs, 3),
                "cat": "exec_graph.dma_free_window",
                "name": f"DMA-Free Compute Window ({w.get('dur_ms', 0)}ms)",
                "cname": "good",
                "args": dict(w),
            }
        )
        counts["dma"] += 1

    # Track 5: Diagnose Root Causes
    if diag is not None:
        for rc in (diag.get("root_causes") or [])[:60]:
            nid = rc.get("node_id")
            n = inst.nodes.get(nid) if nid else None
            if n is not None and n.is_valid:
                s = float(n.start_us or 0.0)
                e = float(n.end_us or s + 10.0)
            elif rc.get("start_ms") is not None:
                s = t_base_us + float(rc["start_ms"]) * 1e3
                e = s + max(float(rc.get("duration_ms") or 0.0) * 1e3, 50.0)
            else:
                continue
            clipped = _in_window(s, e, lo_us, hi_us)
            if clipped is None:
                continue
            cs, ce = clipped
            r = _safe_rank(rc.get("rank"))
            events.append(
                {
                    "ph": "X",
                    "pid": _pid_for_rank(r),
                    "tid": _TID_ROOT,
                    "ts": round(cs, 3),
                    "dur": round(max(ce - cs, 10.0), 3),
                    "cat": "exec_graph.root_cause",
                    "name": f"ROOT [{rc.get('dominant_signal')}] {rc.get('op')} (+{rc.get('evidence_ms')}ms)",
                    "cname": "terrible",
                    "args": dict(rc),
                }
            )
            counts["roots"] += 1

    # Optional windowed raw Chrome trace fusion for one rank
    if merge_rank is not None:
        counts["merged_raw"] = _merge_raw_rank_slice(inst, int(merge_rank), lo_us, hi_us, events)

    meta_window = (
        list(applied_at_load)
        if applied_at_load is not None
        else ([float(eff_window_s[0]), float(eff_window_s[1])] if eff_window_s is not None else None)
    )
    trace_doc = {
        "displayTimeUnit": "ms",
        "metadata": {
            "generator": "profiler_rsi execution-graph export-trace",
            "ranks": ranks,
            "window_s": meta_window,
            "merge_rank": merge_rank,
            "event_counts": counts,
        },
        "traceEvents": events,
    }
    return trace_doc, counts


def write_perfetto_overlay(
    inst: ExecutionInstance,
    output_path: str | Path,
    *,
    obs: dict[str, Any] | None = None,
    diag: dict[str, Any] | None = None,
    run_diagnose: bool = False,
    window_s: tuple[float, float] | None = None,
    merge_rank: int | None = None,
    min_cp_dur_us: float = 50.0,
) -> tuple[Path, dict[str, Any]]:
    """Build and write a Perfetto overlay trace (``.json`` or ``.json.gz``) atomically."""
    doc, counts = build_perfetto_overlay(
        inst,
        obs=obs,
        diag=diag,
        run_diagnose=run_diagnose,
        window_s=window_s,
        merge_rank=merge_rank,
        min_cp_dur_us=min_cp_dur_us,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
    is_gz = out.name.lower().endswith(".gz")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb" if is_gz else "w",
            encoding=None if is_gz else "utf-8",
            dir=str(out.parent),
            prefix=f".{out.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            if is_gz:
                with gzip.GzipFile(fileobj=tf, mode="wb", compresslevel=5) as gz:
                    gz.write(raw.encode("utf-8"))
            else:
                tf.write(raw)
            tf.flush()
        os.replace(tmp_path, out)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return out, counts
