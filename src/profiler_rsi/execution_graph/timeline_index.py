"""SQLite R-Tree windowed timeline index for sub-50ms interactive zoom/pan (Contract C).

Builds a self-contained ``timeline.sqlite`` sidecar inside ``.rsi/`` using pure
Python stdlib ``sqlite3`` + built-in ``rtree`` virtual tables (zero external
dependencies). Supports category-preserving, gap-free adaptive LOD queries so
21.8s 8-rank traces with 1M+ kernels render crisp, individual, labeled blocks
with NVTX/module context and per-lane stats in ``<50 ms`` at any zoom level.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable

from profiler_rsi.execution_graph.ir import ExecutionInstance
from profiler_rsi import taxonomy

TIMELINE_INDEX_SCHEMA = "timeline.v1"

# Lane codes (Contract C)
LANE_COMPUTE = 0
LANE_COMM = 1
LANE_H2D = 2
LANE_D2H = 3
LANE_DMA_OTHER = 4  # Memcpy_DtoD / Memset (kept off Compute lane)

# Contract B/C overlap state codes:
#   0 = idle, 1 = compute_only, 2 = comp_comm_overlap,
#   3 = comm_exposed, 4 = comp_dma_overlap, 5 = dma_exposed

_NOISY_CPU_OP_PREFIXES = (
    "aten::",
    "c10d::",
    "cuda",
    "record_param_comms",
    "profilerstep#",
    "rsi:clock_anchor",
    "rsi:comm:",
    "rsi:phase=",
    "nccl",
    "torch.autograd",
    "python_function",
)
_NOISY_AUTOGRAD_BASES = {
    "accumulategrad",
    "copyslices",
    "clonebackward0",
    "viewbackward0",
    "reshapealiasbackward0",
    "slicebackward0",
    "transposebackward0",
    "expandbackward0",
    "addbackward0",
    "mulbackward0",
    "detachbackward0",
    "unsqueezeBackward0".lower(),
    "squeezeBackward0".lower(),
    "tbackward0",
    "selectbackward0",
    "splitbackward0",
    "catbackward0",
    "contiguousbackward0",
    "to_copybackward0",
    "aliasbackward0",
    "unsafeviewbackward0",
}
_RE_RSI_MOD = re.compile(r"rsi:mod=([^:\s]+)(?::layer=([^:\s]+))?(?::phase=([^:\s]+))?", re.IGNORECASE)


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return []
    ordered = sorted(valid)
    merged: list[tuple[float, float]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def _merged_total(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    return sum(e - s for s, e in _merge_intervals(intervals))


def _build_overlap_states(
    comp_ivs: list[tuple[float, float]],
    comm_ivs: list[tuple[float, float]],
    dma_ivs: list[tuple[float, float]],
    lo_us: float,
    hi_us: float,
    min_gap_us: float = 0.0,
    max_spans: int = 800,
) -> list[list[float | int]]:
    """Compute exact 1D overlap state strip ``[[s_ms, e_ms, state], ...]`` over ``[lo_us, hi_us]``.

    States:
      0 = idle
      1 = compute_only
      2 = comp_comm_overlap
      3 = comm_exposed
      4 = comp_dma_overlap
      5 = dma_exposed
    """
    if hi_us <= lo_us:
        return []
    mc = _merge_intervals([(max(s, lo_us), min(e, hi_us)) for s, e in comp_ivs])
    mn = _merge_intervals([(max(s, lo_us), min(e, hi_us)) for s, e in comm_ivs])
    md = _merge_intervals([(max(s, lo_us), min(e, hi_us)) for s, e in dma_ivs])

    # Single-pass sweep-line over merged disjoint intervals: bit 1=comp, 2=comm, 4=dma.
    # Lookup table from 3-bit mask -> Contract B/C state (0=idle..5=dma_exposed).
    _MASK_TO_STATE = (0, 1, 3, 2, 5, 4, 3, 2)
    evts: list[tuple[float, int]] = []
    for s, e in mc:
        evts.append((s, 1))
        evts.append((e, -1))
    for s, e in mn:
        evts.append((s, 2))
        evts.append((e, -2))
    for s, e in md:
        evts.append((s, 4))
        evts.append((e, -4))
    evts.sort(key=lambda x: x[0])

    raw: list[tuple[float, float, int]] = []
    mask = 0
    prev_t = lo_us
    n_ev = len(evts)
    idx = 0
    while idx < n_ev:
        t = evts[idx][0]
        if t > prev_t:
            st = _MASK_TO_STATE[mask]
            if raw and raw[-1][2] == st and prev_t <= raw[-1][1] + min_gap_us:
                raw[-1] = (raw[-1][0], t, st)
            else:
                raw.append((prev_t, t, st))
            prev_t = t
        while idx < n_ev and evts[idx][0] == t:
            d = evts[idx][1]
            if d > 0:
                mask |= d
            else:
                mask &= ~(-d)
            idx += 1
    if hi_us > prev_t:
        st = _MASK_TO_STATE[mask]
        if raw and raw[-1][2] == st and prev_t <= raw[-1][1] + min_gap_us:
            raw[-1] = (raw[-1][0], hi_us, st)
        else:
            raw.append((prev_t, hi_us, st))

    # Fixed time-bin dominant-state downsampling when exceeding max_spans:
    # avoids snowballing idle absorption and preserves idle/overlap/exposed fractions across all LODs.
    cur = raw
    if len(cur) > max_spans and max_spans >= 1:
        n_bins = int(max_spans)
        span_us = hi_us - lo_us
        bin_us = span_us / n_bins
        merged_bins: list[tuple[float, float, int]] = []
        r_idx = 0
        n_raw = len(cur)
        for k in range(n_bins):
            b0 = lo_us + k * bin_us
            b1 = hi_us if k == n_bins - 1 else (lo_us + (k + 1) * bin_us)
            while r_idx < n_raw and cur[r_idx][1] <= b0:
                r_idx += 1
            by_st: dict[int, float] = defaultdict(float)
            j = r_idx
            while j < n_raw and cur[j][0] < b1:
                ov = min(cur[j][1], b1) - max(cur[j][0], b0)
                if ov > 0.0:
                    by_st[cur[j][2]] += ov
                if cur[j][1] <= b1:
                    r_idx = j + 1
                j += 1
            if not by_st:
                dom_st = 0
            else:
                dom_st = max(by_st.items(), key=lambda kv: (kv[1], kv[0]))[0]
            if merged_bins and merged_bins[-1][2] == dom_st:
                merged_bins[-1] = (merged_bins[-1][0], b1, dom_st)
            else:
                merged_bins.append((b0, b1, dom_st))
        cur = merged_bins

    return [[round(s / 1e3, 3), round(e / 1e3, 3), int(st)] for s, e, st in cur]


def _normalize_phase_name(raw_name: str) -> str | None:
    low = (raw_name or "").strip().lower()
    if not low:
        return None
    if low.startswith("rsi:phase="):
        val = low.split("=", 1)[1].split(":", 1)[0].strip()
        if val in ("opt", "optimizer", "optimizer.step"):
            return "Optimizer"
        if val in ("bwd", "backward", "recompute", "grad_sync"):
            return "Backward"
        if val in ("fwd", "forward"):
            return "Forward"
        return val.title()
    if "optimizer" in low or "muon" in low or "fusedadam" in low:
        return "Optimizer"
    if "backward" in low or "bwd" in low or "recompute" in low:
        return "Backward"
    if "forward" in low or "fwd" in low:
        return "Forward"
    return None


def _extract_contiguous_phases(
    inst: ExecutionInstance,
    t_min_us: float,
    t_max_us: float,
    ranks: list[int],
) -> list[tuple[int, str, float, float]]:
    """Extract clean contiguous ``(rank, phase, start_us_rel, end_us_rel)`` spans."""
    p_raw = inst.metadata.get("phase_ranges_by_rank") or {}
    c_raw = inst.metadata.get("cpu_op_spans_by_rank") or {}
    span_us = max(0.0, t_max_us - t_min_us)
    merge_gap = max(10_000.0, span_us * 0.005)
    min_dur = min(10_000.0, span_us * 0.01) if span_us > 100_000.0 else 0.0

    out: list[tuple[int, str, float, float]] = []
    for r in ranks:
        by_phase: dict[str, list[tuple[float, float]]] = defaultdict(list)
        plist = p_raw.get(r, p_raw.get(str(r), [])) if isinstance(p_raw, dict) else []
        for ps, pe, pnm in plist:
            pn = _normalize_phase_name(str(pnm))
            if pn is None:
                continue
            cs = max(float(ps), t_min_us) - t_min_us
            ce = min(float(pe), t_max_us) - t_min_us
            if ce > cs:
                by_phase[pn].append((cs, ce))
        if not by_phase and isinstance(c_raw, dict):
            slist = c_raw.get(r, c_raw.get(str(r), []))
            for entry in slist:
                if len(entry) < 4:
                    continue
                s, e, nm, cat = entry[0], entry[1], entry[2], entry[3]
                if cat not in ("cpu_op", "user_annotation"):
                    continue
                pn = _normalize_phase_name(str(nm))
                if pn is None:
                    continue
                cs = max(float(s), t_min_us) - t_min_us
                ce = min(float(e), t_max_us) - t_min_us
                if ce > cs:
                    by_phase[pn].append((cs, ce))
        for pn, ivs in by_phase.items():
            merged = _merge_intervals(ivs)
            if not merged:
                continue
            joined: list[tuple[float, float]] = [merged[0]]
            for s, e in merged[1:]:
                if s <= joined[-1][1] + merge_gap:
                    joined[-1] = (joined[-1][0], max(joined[-1][1], e))
                else:
                    joined.append((s, e))
            for s, e in joined:
                if (e - s) >= min_dur:
                    out.append((r, pn, s, e))
    out.sort(key=lambda x: (x[0], x[2], -(x[3] - x[2])))
    return out


def _clean_nvtx_module_label(raw_name: str) -> tuple[str, str] | None:
    """Parse an NVTX or high-level CPU scope into ``(label, phase)``, or ``None`` if noise."""
    s = (raw_name or "").strip()
    if not s:
        return None
    low = s.lower()

    m = _RE_RSI_MOD.search(s)
    if m:
        mod = m.group(1).strip()
        layer = m.group(2).strip() if m.group(2) else ""
        ph_raw = (m.group(3) or "").strip().lower()
        if ph_raw in ("fwd", "forward"):
            phase = "Forward"
        elif ph_raw in ("bwd", "backward", "recompute"):
            phase = "Backward"
        elif ph_raw in ("opt", "optimizer"):
            phase = "Optimizer"
        else:
            phase = "Module"
        lbl = f"{mod} · L{layer}" if layer else mod
        return lbl[:32], phase

    if low.startswith(_NOISY_CPU_OP_PREFIXES):
        return None

    # Strip PyTorch autograd wrapper prefix while filtering trivial tensor ops
    ag_pref = "autograd::engine::evaluate_function: "
    is_ag = False
    if low.startswith(ag_pref):
        s = s[len(ag_pref):].strip()
        low = s.lower()
        is_ag = True
        if not s or low in _NOISY_AUTOGRAD_BASES:
            return None
        if low.startswith(("aten::", "c10d::")):
            return None

    if "backward" in low or "_bwd" in low or "bwd_" in low or "recompute" in low or is_ag:
        phase = "Backward"
    elif "optimizer" in low or "muon" in low or "fusedadam" in low or "adam" in low:
        phase = "Optimizer"
    elif "forward" in low or "_fwd" in low or "fwd_" in low or "checkpointfunction" in low:
        phase = "Forward"
    else:
        phase = "Module"

    # Trim long qualified names cleanly
    if " " in s and not s.startswith(("Forward", "Backward", "Optimizer")):
        s = s.split("(", 1)[0].strip()
    if "::" in s:
        s = s.rsplit("::", 1)[-1].strip()
    if not s:
        return None
    if len(s) > 32:
        s = s[:31] + "…"
    return s, phase


def _extract_nvtx_spans(
    inst: ExecutionInstance,
    t_min_us: float,
    t_max_us: float,
    ranks: list[int],
    *,
    phase_rows: list[tuple[int, str, float, float]] | None = None,
    max_per_rank: int = 8000,
) -> list[tuple[int, float, float, str, str, int]]:
    """Extract hierarchical NVTX / Module ranges ``(rank, s_rel, e_rel, label, phase, depth)``.

    Depth 0 = outer contiguous training phases (Forward / Backward / Optimizer).
    Depth 1 = inner module / NVTX / high-level autograd scopes (e.g. ``attn · L0``, ``mlp · L0``).
    """
    if phase_rows is None:
        phase_rows = _extract_contiguous_phases(inst, t_min_us, t_max_us, ranks)

    span_us = max(0.0, t_max_us - t_min_us)
    min_cpu_dur_us = 120.0 if span_us > 100_000.0 else 10.0

    p_raw = inst.metadata.get("phase_ranges_by_rank") or {}
    c_raw = inst.metadata.get("cpu_op_spans_by_rank") or {}

    out: list[tuple[int, float, float, str, str, int]] = []
    # Depth 0: phases
    for r, pn, s_rel, e_rel in phase_rows:
        if e_rel > s_rel:
            out.append((r, s_rel, e_rel, pn, pn, 0))

    # Depth 1: modules & meaningful NVTX/user annotations
    for r in ranks:
        mod_cands: list[tuple[float, float, str, str]] = []
        plist = p_raw.get(r, p_raw.get(str(r), [])) if isinstance(p_raw, dict) else []
        for ps, pe, pnm in plist:
            parsed = _clean_nvtx_module_label(str(pnm))
            if parsed is None:
                continue
            cs = max(float(ps), t_min_us) - t_min_us
            ce = min(float(pe), t_max_us) - t_min_us
            if ce > cs:
                mod_cands.append((cs, ce, parsed[0], parsed[1]))

        slist = c_raw.get(r, c_raw.get(str(r), [])) if isinstance(c_raw, dict) else []
        for entry in slist:
            if len(entry) < 4:
                continue
            s, e, nm, cat = entry[0], entry[1], entry[2], entry[3]
            if cat not in ("user_annotation", "cpu_op"):
                continue
            sf, ef = float(s), float(e)
            if ef <= t_min_us or sf >= t_max_us:
                continue
            cs = max(sf, t_min_us) - t_min_us
            ce = min(ef, t_max_us) - t_min_us
            dur = ce - cs
            nm_s = str(nm)
            is_explicit = (cat == "user_annotation") or nm_s.lower().startswith("rsi:mod=")
            if dur <= 0.0 or (not is_explicit and dur < min_cpu_dur_us):
                continue
            parsed = _clean_nvtx_module_label(nm_s)
            if parsed is None:
                continue
            mod_cands.append((cs, ce, parsed[0], parsed[1]))

        if not mod_cands:
            continue

        # Deduplicate exact/near-duplicate (label, s, e) and cap per rank
        mod_cands.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        dedup: list[tuple[float, float, str, str]] = []
        for s, e, lbl, ph in mod_cands:
            if dedup and dedup[-1][2] == lbl and s <= dedup[-1][1] + 5.0:
                if e > dedup[-1][1]:
                    dedup[-1] = (dedup[-1][0], e, lbl, dedup[-1][3])
            else:
                dedup.append((s, e, lbl, ph))

        if len(dedup) > max_per_rank:
            # Keep longest/most informative spans sorted back by start time
            dedup = sorted(sorted(dedup, key=lambda x: x[1] - x[0], reverse=True)[:max_per_rank], key=lambda x: x[0])

        for s, e, lbl, ph in dedup:
            out.append((r, s, e, lbl, ph, 1))

    out.sort(key=lambda x: (x[0], x[5], x[1], -(x[2] - x[1])))
    return out


def _coalesce_nvtx_spans(
    spans: list[tuple[float, float, str, str, int]],
    lo_us: float,
    hi_us: float,
    max_items: int = 160,
) -> list[list[Any]]:
    """Clip and coalesce NVTX/module ranges to ``[[s_ms, e_ms, label, phase, depth], ...]``."""
    if not spans or hi_us <= lo_us:
        return []
    win_us = hi_us - lo_us
    min_vis_us = win_us / max(max_items * 2.5, 250.0)
    by_depth: dict[int, list[tuple[float, float, str, str]]] = defaultdict(list)
    for s, e, lbl, ph, depth in spans:
        cs = max(float(s), lo_us)
        ce = min(float(e), hi_us)
        if ce <= cs:
            continue
        by_depth[int(depth)].append((cs, ce, lbl, ph))

    out: list[tuple[float, float, str, str, int]] = []
    # Depth 0 (phases): always keep cleanly merged
    d0 = sorted(by_depth.get(0, []), key=lambda x: (x[0], -(x[1] - x[0])))
    d0_merged: list[tuple[float, float, str, str]] = []
    for s, e, lbl, ph in d0:
        if d0_merged and d0_merged[-1][2] == lbl and s <= d0_merged[-1][1] + min_vis_us * 2.0:
            d0_merged[-1] = (d0_merged[-1][0], max(d0_merged[-1][1], e), lbl, ph)
        else:
            d0_merged.append((s, e, lbl, ph))
    for s, e, lbl, ph in d0_merged[:32]:
        out.append((s, e, lbl, ph, 0))

    # Depth 1 (modules): merge adjacent same-label, drop microscopic clutter if over budget
    d1 = sorted(by_depth.get(1, []), key=lambda x: (x[0], -(x[1] - x[0])))
    d1_nonov: list[tuple[float, float, str, str]] = []
    for s, e, lbl, ph in d1:
        if d1_nonov and d1_nonov[-1][2] == lbl and s <= d1_nonov[-1][1] + max(20.0, min_vis_us):
            d1_nonov[-1] = (d1_nonov[-1][0], max(d1_nonov[-1][1], e), lbl, d1_nonov[-1][3])
        elif d1_nonov and s < d1_nonov[-1][1]:
            # Nested inner span: prefer more specific inner if outer is generic wrapper, else trim
            ps, pe, plbl, pph = d1_nonov[-1]
            if e <= pe and (e - s) >= min_vis_us and plbl in ("CheckpointFunction", "CheckpointFunctionBackward"):
                # Replace outer wrapper tail with more specific inner module
                if s > ps + min_vis_us:
                    d1_nonov[-1] = (ps, s, plbl, pph)
                    d1_nonov.append((s, e, lbl, ph))
                else:
                    d1_nonov[-1] = (s, e, lbl, ph)
            elif e > pe + min_vis_us:
                d1_nonov.append((pe, e, lbl, ph))
        else:
            d1_nonov.append((s, e, lbl, ph))

    rem_cap = max(16, max_items - len(out))
    if len(d1_nonov) > rem_cap:
        # Filter micro spans first, then keep longest spans preserving order
        filtered = [x for x in d1_nonov if (x[1] - x[0]) >= min_vis_us]
        if len(filtered) > rem_cap:
            filtered = sorted(sorted(filtered, key=lambda x: x[1] - x[0], reverse=True)[:rem_cap], key=lambda x: x[0])
        elif not filtered:
            filtered = d1_nonov[:rem_cap]
        d1_nonov = filtered

    for s, e, lbl, ph in d1_nonov:
        out.append((s, e, lbl, ph, 1))

    out.sort(key=lambda x: (x[4], x[0]))
    return [[round(s / 1e3, 3), round(e / 1e3, 3), lbl, ph, depth] for s, e, lbl, ph, depth in out]


def _top_streams(dur_by_stream: dict[str, float], limit: int = 4) -> list[str]:
    if not dur_by_stream:
        return []
    ordered = sorted(
        ((st, dur) for st, dur in dur_by_stream.items() if st),
        key=lambda kv: (-kv[1], kv[0]),
    )
    return [st for st, _ in ordered[:limit]]


def _compute_rank_stats(
    lo_us: float,
    hi_us: float,
    comp_ivs: list[tuple[float, float]],
    comp_streams: dict[str, float],
    comp_count: int,
    comm_ivs: list[tuple[float, float]],
    comm_wait_ivs: list[tuple[float, float]],
    comm_streams: dict[str, float],
    comm_count: int,
    h2d_ivs: list[tuple[float, float]],
    h2d_streams: dict[str, float],
    h2d_count: int,
    d2h_ivs: list[tuple[float, float]],
    d2h_streams: dict[str, float],
    d2h_count: int,
    dma_all_ivs: list[tuple[float, float]],
    sync_count: int = 0,
    sync_blocked_us: float = 0.0,
) -> dict[str, Any]:
    """Compute exact per-lane utilization, active duration, counts & streams over ``[lo_us, hi_us]``."""
    win_us = max(float(hi_us) - float(lo_us), 1.0)
    mc = _merge_intervals([(max(s, lo_us), min(e, hi_us)) for s, e in comp_ivs])
    mn = _merge_intervals([(max(s, lo_us), min(e, hi_us)) for s, e in comm_ivs])
    mw = _merge_intervals([(max(s, lo_us), min(e, hi_us)) for s, e in comm_wait_ivs])
    mh = _merge_intervals([(max(s, lo_us), min(e, hi_us)) for s, e in h2d_ivs])
    md = _merge_intervals([(max(s, lo_us), min(e, hi_us)) for s, e in d2h_ivs])
    mdma = _merge_intervals([(max(s, lo_us), min(e, hi_us)) for s, e in dma_all_ivs])
    mall = _merge_intervals(mc + mn + mdma)

    comp_us = sum(e - s for s, e in mc)
    comm_us = sum(e - s for s, e in mn)
    wait_us = sum(e - s for s, e in mw)
    h2d_us = sum(e - s for s, e in mh)
    d2h_us = sum(e - s for s, e in md)
    busy_us = sum(e - s for s, e in mall)

    return {
        "compute": {
            "util_pct": round(min(100.0, 100.0 * comp_us / win_us), 1),
            "active_ms": round(comp_us / 1e3, 3),
            "count": int(comp_count),
            "streams": _top_streams(comp_streams, 4),
        },
        "comm": {
            "util_pct": round(min(100.0, 100.0 * comm_us / win_us), 1),
            "active_ms": round(comm_us / 1e3, 3),
            "wait_ms": round(wait_us / 1e3, 3),
            "count": int(comm_count),
            "streams": _top_streams(comm_streams, 4),
        },
        "h2d": {
            "util_pct": round(min(100.0, 100.0 * h2d_us / win_us), 1),
            "active_ms": round(h2d_us / 1e3, 3),
            "count": int(h2d_count),
            "streams": _top_streams(h2d_streams, 3),
        },
        "d2h": {
            "util_pct": round(min(100.0, 100.0 * d2h_us / win_us), 1),
            "active_ms": round(d2h_us / 1e3, 3),
            "count": int(d2h_count),
            "streams": _top_streams(d2h_streams, 3),
        },
        "sync": {
            "count": int(sync_count),
            "blocked_ms": round(sync_blocked_us / 1e3, 3),
        },
        "busy_pct": round(min(100.0, 100.0 * busy_us / win_us), 1),
    }


def build_timeline_index(
    inst: ExecutionInstance,
    obs: dict[str, Any],
    out_path: Path | str,
    fingerprint: dict[str, Any],
) -> dict[str, Any]:
    """Build an atomic SQLite R-Tree ``timeline.sqlite`` index for sub-50ms window queries."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    if tmp.exists():
        tmp.unlink()

    if inst.kernels:
        t_min_us = min(k.start_us for k in inst.kernels)
        t_max_us = max(k.end_us for k in inst.kernels)
    else:
        vnodes = [n for n in inst.nodes.values() if n.is_valid]
        t_min_us = min((n.start_us for n in vnodes if n.start_us is not None), default=0.0)
        t_max_us = max((n.end_us for n in vnodes if n.end_us is not None), default=0.0)
    span_us = max(0.0, t_max_us - t_min_us)
    ranks = sorted({n.rank for n in inst.nodes.values()} | {k.rank for k in inst.kernels})

    # Pre-compute collective stragglers & barriers
    straggler_nids: set[str] = set()
    barrier_rows: list[tuple[float, float, float, float, float, str, str, int, float]] = []
    if not inst.flags.get("clock_unaligned_no_rendezvous"):
        for cid, members in inst.collectives.items():
            vmem = [inst.nodes[m] for m in members if m in inst.nodes and inst.nodes[m].is_valid]
            if len(vmem) < 2:
                continue
            strag_node = max(vmem, key=lambda m: (float(m.start_us or 0.0), -m.rank))
            straggler_nids.add(strag_node.node_id)
            earliest = min(float(m.start_us or 0.0) for m in vmem)
            rv_us = float(strag_node.start_us or 0.0)
            end_us = max(float(m.end_us or rv_us) for m in vmem)
            max_wait = max(float(m.barrier_wait_us or 0.0) for m in vmem)
            mean_body = sum(float(m.comm_body_us or 0.0) for m in vmem) / len(vmem)
            sample = vmem[0]
            pg = str(sample.meta.get("pg_label") or sample.comm_scope or sample.meta.get("pg_domain") or "Comm")
            op_name = str(sample.meta.get("nccl_op") or sample.op or "Comm")
            barrier_rows.append(
                (
                    rv_us - t_min_us,
                    earliest - t_min_us,
                    end_us - t_min_us,
                    max_wait,
                    mean_body,
                    op_name,
                    pg,
                    int(strag_node.rank),
                    rv_us - t_min_us,
                )
            )

    # Collect syncs (cudaDeviceSynchronize + major stream syncs)
    sync_rows: list[tuple[float, float, int, float, str]] = []
    ds_obs = (obs or {}).get("device_sync_serialization") or {}
    ds_blocked_by_key: dict[tuple[int, int], float] = {}
    for row in ds_obs.get("top_sync_events") or []:
        if isinstance(row, dict) and row.get("start_ms") is not None:
            ds_blocked_by_key[(int(row.get("rank", 0)), int(round(float(row["start_ms"]) * 1000.0)))] = (
                float(row.get("serialized_async_ms", 0.0)) * 1e3
            )
    for ev in inst.metadata.get("device_sync_events_us") or []:
        ts = float(ev.get("start_us", 0.0))
        te = float(ev.get("end_us", ts + float(ev.get("dur_us", 0.0))))
        dur = max(0.0, te - ts)
        if dur < 50.0:
            continue
        r = int(ev.get("rank", 0))
        blocked = ds_blocked_by_key.get((r, int(round(ts))), 0.0)
        sync_rows.append((ts - t_min_us, dur, r, blocked, "cudaDeviceSynchronize"))
    for ev in inst.metadata.get("stream_sync_events_us") or []:
        ts = float(ev.get("start_us", 0.0))
        te = float(ev.get("end_us", ts + float(ev.get("dur_us", 0.0))))
        dur = max(0.0, te - ts)
        if dur < 100.0:
            continue
        r = int(ev.get("rank", 0))
        api = str(ev.get("api") or "cudaStreamSynchronize")
        sync_rows.append((ts - t_min_us, dur, r, 0.0, api))

    phase_rows = _extract_contiguous_phases(inst, t_min_us, t_max_us, ranks)
    nvtx_rows = _extract_nvtx_spans(inst, t_min_us, t_max_us, ranks, phase_rows=phase_rows)

    str_to_id: dict[str, int] = {"": 0}
    strings_list: list[tuple[int, str]] = [(0, "")]

    def _intern(text: str | None) -> int:
        s = text or ""
        sid = str_to_id.get(s)
        if sid is None:
            sid = len(strings_list)
            str_to_id[s] = sid
            strings_list.append((sid, s))
        return sid

    event_rows: list[tuple[int, int, int, int, int, int, int, int, int, float, float, float, int]] = []
    rtree_rows: list[tuple[int, float, float, int, int]] = []

    def _push_event(
        rank: int,
        dev: int | None,
        stream: str,
        lane: int,
        cat_l1: str,
        name: str,
        label: str,
        pg: str,
        s_rel: float,
        e_rel: float,
        rv_rel: float,
        is_straggler: int,
    ) -> None:
        if e_rel <= s_rel:
            return
        eid = len(event_rows) + 1
        cid = taxonomy.L1_KEY_TO_ID.get(cat_l1, taxonomy.L1_KEY_TO_ID["other"])
        dev_i = int(dev) if dev is not None else -1
        event_rows.append(
            (
                eid,
                rank,
                dev_i,
                _intern(stream),
                lane,
                cid,
                _intern(name),
                _intern(label),
                _intern(pg),
                s_rel,
                e_rel,
                rv_rel,
                is_straggler,
            )
        )
        rtree_rows.append((eid, s_rel, e_rel, rank, rank))

    # Populate compute / H2D / D2H / DMA-other from KernelIR (or non-comm OpNodes if no KernelIR)
    if inst.kernels:
        for k in inst.kernels:
            if k.end_us <= k.start_us or k.is_comm:
                continue
            s_rel = k.start_us - t_min_us
            e_rel = k.end_us - t_min_us
            if k.is_memcpy:
                if k.memcpy_dir == "HtoD":
                    lane = LANE_H2D
                elif k.memcpy_dir == "DtoH":
                    lane = LANE_D2H
                else:
                    lane = LANE_DMA_OTHER
                cat_l1 = "dma"
            else:
                lane = LANE_COMPUTE
                cat_l1 = taxonomy.l1_from_category(k.category)
                if cat_l1 == "other" and k.category in ("", "Other"):
                    cat_l1 = taxonomy.classify_kernel_l1(k.name)
            lbl = taxonomy.short_kernel_label(k.name, k.category)
            _push_event(k.rank, k.device_id, k.stream, lane, cat_l1, k.name, lbl, "", s_rel, e_rel, s_rel, 0)
    else:
        for n in inst.nodes.values():
            if not n.is_valid or n.comm_semantics.carries_comm():
                continue
            ns = float(n.start_us or 0.0)
            ne = float(n.end_us or 0.0)
            if ne <= ns:
                continue
            s_rel = ns - t_min_us
            e_rel = ne - t_min_us
            if n.meta.get("is_memcpy"):
                mdir = n.meta.get("memcpy_dir")
                lane = LANE_H2D if mdir == "HtoD" else (LANE_D2H if mdir == "DtoH" else LANE_DMA_OTHER)
                cat_l1 = "dma"
            else:
                lane = LANE_COMPUTE
                cat_l1 = taxonomy.l1_from_category(n.kind)
                if cat_l1 == "other":
                    cat_l1 = taxonomy.classify_kernel_l1(n.op)
            lbl = taxonomy.short_kernel_label(n.op, n.kind, n.op)
            _push_event(n.rank, None, n.stream, lane, cat_l1, n.op, lbl, "", s_rel, e_rel, s_rel, 0)

    # Populate comm lane from OperationIR (has exact rendezvous_us, PG, and straggler flag!)
    comm_nodes_added = 0
    for n in inst.nodes.values():
        if not n.is_valid or not n.comm_semantics.carries_comm():
            continue
        ns = float(n.start_us or 0.0)
        ne = float(n.end_us or 0.0)
        if ne <= ns:
            continue
        rv = float(n.rendezvous_us) if n.rendezvous_us is not None else ns
        rv = max(ns, min(ne, rv))
        pg = str(n.meta.get("pg_label") or n.comm_scope or n.meta.get("pg_domain") or "Comm")
        op_label = str(n.meta.get("nccl_op") or n.op or "Comm")
        raw_comm_name = str(n.meta.get("kernel_name") or n.op or op_label)
        short_lbl = taxonomy.short_kernel_label(op_label, "Comm", n.op)
        is_strag = 1 if n.node_id in straggler_nids else 0
        _push_event(
            n.rank,
            None,
            n.stream,
            LANE_COMM,
            "comm",
            raw_comm_name,
            short_lbl,
            pg,
            ns - t_min_us,
            ne - t_min_us,
            rv - t_min_us,
            is_strag,
        )
        comm_nodes_added += 1

    # Fallback if comm kernels existed without comm OpNodes
    if comm_nodes_added == 0 and inst.kernels:
        for k in inst.kernels:
            if not k.is_comm or k.end_us <= k.start_us:
                continue
            s_rel = k.start_us - t_min_us
            e_rel = k.end_us - t_min_us
            lbl = taxonomy.short_kernel_label(k.name, "Comm")
            _push_event(k.rank, k.device_id, k.stream, LANE_COMM, "comm", k.name, lbl, "Comm", s_rel, e_rel, s_rel, 0)

    try:
        with closing(sqlite3.connect(str(tmp))) as con:
            cur = con.cursor()
            cur.execute("PRAGMA synchronous = OFF")
            cur.execute("PRAGMA journal_mode = OFF")
            cur.execute("PRAGMA temp_store = MEMORY")
            cur.executescript(
                """
                CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);
                CREATE TABLE strings (id INTEGER PRIMARY KEY, text TEXT);
                CREATE TABLE events (
                    id INTEGER PRIMARY KEY,
                    rank INTEGER NOT NULL,
                    dev INTEGER NOT NULL,
                    stream_id INTEGER NOT NULL,
                    lane INTEGER NOT NULL,
                    cat_id INTEGER NOT NULL,
                    name_id INTEGER NOT NULL,
                    label_id INTEGER NOT NULL,
                    pg_id INTEGER NOT NULL,
                    s_us REAL NOT NULL,
                    e_us REAL NOT NULL,
                    rv_us REAL NOT NULL,
                    is_straggler INTEGER NOT NULL
                );
                CREATE VIRTUAL TABLE events_rtree USING rtree(
                    id, min_s, max_e, min_r, max_r
                );
                CREATE TABLE barriers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    t_us REAL NOT NULL,
                    start_us REAL NOT NULL,
                    end_us REAL NOT NULL,
                    wait_us REAL NOT NULL,
                    dur_us REAL NOT NULL,
                    op TEXT NOT NULL,
                    pg TEXT NOT NULL,
                    straggler_rank INTEGER NOT NULL,
                    straggler_arrive_us REAL NOT NULL
                );
                CREATE TABLE syncs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    t_us REAL NOT NULL,
                    dur_us REAL NOT NULL,
                    rank INTEGER NOT NULL,
                    blocked_us REAL NOT NULL,
                    kind TEXT NOT NULL
                );
                CREATE TABLE phases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rank INTEGER NOT NULL,
                    phase TEXT NOT NULL,
                    start_us REAL NOT NULL,
                    end_us REAL NOT NULL
                );
                CREATE TABLE nvtx (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rank INTEGER NOT NULL,
                    start_us REAL NOT NULL,
                    end_us REAL NOT NULL,
                    label TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    depth INTEGER NOT NULL
                );
                """
            )
            cur.executemany("INSERT INTO strings(id, text) VALUES (?, ?)", strings_list)
            cur.executemany(
                "INSERT INTO events(id, rank, dev, stream_id, lane, cat_id, name_id, label_id, pg_id, s_us, e_us, rv_us, is_straggler) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                event_rows,
            )
            cur.executemany(
                "INSERT INTO events_rtree(id, min_s, max_e, min_r, max_r) VALUES (?, ?, ?, ?, ?)",
                rtree_rows,
            )
            if barrier_rows:
                cur.executemany(
                    "INSERT INTO barriers(t_us, start_us, end_us, wait_us, dur_us, op, pg, straggler_rank, straggler_arrive_us) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    barrier_rows,
                )
            if sync_rows:
                cur.executemany(
                    "INSERT INTO syncs(t_us, dur_us, rank, blocked_us, kind) VALUES (?, ?, ?, ?, ?)",
                    sync_rows,
                )
            if phase_rows:
                cur.executemany(
                    "INSERT INTO phases(rank, phase, start_us, end_us) VALUES (?, ?, ?, ?)",
                    phase_rows,
                )
            if nvtx_rows:
                cur.executemany(
                    "INSERT INTO nvtx(rank, start_us, end_us, label, phase, depth) VALUES (?, ?, ?, ?, ?, ?)",
                    nvtx_rows,
                )
            cur.execute("CREATE INDEX idx_barriers_t ON barriers(t_us)")
            cur.execute("CREATE INDEX idx_syncs_t ON syncs(t_us)")
            cur.execute("CREATE INDEX idx_phases_se ON phases(start_us, end_us)")
            cur.execute("CREATE INDEX idx_nvtx_rse ON nvtx(rank, start_us, end_us)")

            meta_items = [
                ("schema_version", TIMELINE_INDEX_SCHEMA),
                ("t_min_us", str(t_min_us)),
                ("t_max_us", str(t_max_us)),
                ("step_span_ms", str(round(span_us / 1e3, 3))),
                ("ranks", json.dumps(ranks)),
                ("fingerprint", json.dumps(fingerprint, sort_keys=True)),
                ("event_count", str(len(event_rows))),
                ("barrier_count", str(len(barrier_rows))),
                ("sync_count", str(len(sync_rows))),
                ("phase_count", str(len(phase_rows))),
                ("nvtx_count", str(len(nvtx_rows))),
            ]
            cur.executemany("INSERT INTO meta(k, v) VALUES (?, ?)", meta_items)
            con.commit()
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise

    return {
        "schema_version": TIMELINE_INDEX_SCHEMA,
        "path": str(dst),
        "event_count": len(event_rows),
        "barrier_count": len(barrier_rows),
        "sync_count": len(sync_rows),
        "phase_count": len(phase_rows),
        "nvtx_count": len(nvtx_rows),
        "size_bytes": dst.stat().st_size if dst.exists() else 0,
    }


def _merge_compute_pass(
    items: list[list[Any]],
    cur_gap_us: float,
    *,
    match_label: bool,
) -> list[list[Any]]:
    """Merge adjacent compute runs strictly within the SAME L1 category (never across categories).

    Each item is ``[s, e, cat, lbl, raw_name, stream, cnt, best_dur]``.
    """
    if len(items) <= 1:
        return items
    out: list[list[Any]] = [items[0]]
    for x in items[1:]:
        p = out[-1]
        if x[2] == p[2] and (not match_label or x[3] == p[3]) and x[0] <= p[1] + cur_gap_us:
            if x[1] > p[1]:
                p[1] = x[1]
            p[6] += x[6]
            if x[7] > p[7]:
                p[3] = x[3]
                p[4] = x[4]
                p[5] = x[5]
                p[7] = x[7]
        else:
            out.append(x)
    return out


def _coalesce_compute_blocks(
    blocks: list[tuple[Any, ...]],
    gap_us: float,
    max_items: int,
    *,
    span_ms: float | None = None,
    intern_name: Callable[[str], int] | None = None,
) -> tuple[list[list[Any]], bool]:
    """Category-preserving, gap-free LOD coalescing for Compute kernels.

    Guarantees:
      1. NEVER merges adjacent blocks of different L1 categories (GEMM/Attn/GDN/MoE/Norm stay crisp).
      2. Preserves short labels when ``span_ms <= 500ms`` unless adaptive LOD is needed.
      3. NEVER drops blocks into Swiss-cheese blank gaps: when dense kernels exceed ``max_items``,
         progressively coalesces same-category runs and absorbs sub-pixel contiguous slivers into
         their immediate busy neighbor while keeping real GPU idle gaps intact.
    """
    if not blocks:
        return [], False

    # Normalize 4-tuple (legacy) or 6-tuple (rich) -> [s, e, cat, lbl, raw_name, stream, cnt, best_dur]
    norm: list[list[Any]] = []
    for b in blocks:
        s = float(b[0])
        e = float(b[1])
        if e <= s:
            continue
        cat = str(b[2])
        lbl = str(b[3])
        raw_name = str(b[4]) if len(b) > 4 else lbl
        stream = str(b[5]) if len(b) > 5 else ""
        norm.append([s, e, cat, lbl, raw_name, stream, 1, e - s])
    if not norm:
        return [], False

    norm.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    # Stage 0: Flatten overlapping concurrent compute streams without losing coverage or mixing L1 categories
    cur: list[list[Any]] = [norm[0]]
    for x in norm[1:]:
        p = cur[-1]
        if x[0] < p[1]:
            if x[2] == p[2]:
                if x[1] > p[1]:
                    p[1] = x[1]
                p[6] += x[6]
                if x[7] > p[7]:
                    p[3] = x[3]
                    p[4] = x[4]
                    p[5] = x[5]
                    p[7] = x[7]
            elif x[1] > p[1]:
                # Keep non-overlapping tail of different category cleanly separated
                tail_dur = x[1] - p[1]
                cur.append([p[1], x[1], x[2], x[3], x[4], x[5], x[6], tail_dur])
        else:
            cur.append(x)

    eff_span_us = (float(span_ms) * 1e3) if (span_ms is not None and span_ms > 0) else max(1000.0, cur[-1][1] - cur[0][0])
    preserve_labels = eff_span_us <= 500_000.0
    px_us = eff_span_us / max(max_items, 1)

    # Stage 1: Initial LOD merge (strictly same category; also same label when span <= 500ms)
    cur = _merge_compute_pass(cur, gap_us, match_label=True)
    if not preserve_labels and gap_us > 50.0:
        cur = _merge_compute_pass(cur, gap_us, match_label=False)

    # Stage 2: Adaptive same-category coalescing if exceeding max_items
    if len(cur) > max_items:
        g = max(gap_us, 15.0)
        limit_g = max(g * 2.0, px_us * 1.5)
        while len(cur) > max_items and g <= limit_g:
            g *= 2.0
            cur = _merge_compute_pass(cur, g, match_label=True)

    if len(cur) > max_items:
        g = max(gap_us, 15.0)
        limit_g = max(g * 2.0, px_us * 1.5)
        while len(cur) > max_items and g <= limit_g:
            g *= 2.0
            cur = _merge_compute_pass(cur, g, match_label=False)

    # Stage 3: Bounded micro-sliver absorption (ONLY true sub-pixel glue < min(35us, 0.30*px_us), zero snowballing!)
    if len(cur) > max_items:
        idle_gap_us = max(25.0, px_us * 0.5)
        max_sliver_us = min(35.0, max(10.0, px_us * 0.30))
        sliver_us = min(max_sliver_us, max(5.0, px_us * 0.12))
        while len(cur) > max_items and sliver_us <= max_sliver_us + 1e-6:
            nxt: list[list[Any]] = []
            n_cur = len(cur)
            i = 0
            changed = False
            while i < n_cur:
                item = cur[i]
                dur_i = item[1] - item[0]
                if dur_i < sliver_us:
                    left = nxt[-1] if nxt else None
                    right = cur[i + 1] if (i + 1) < n_cur else None
                    cont_l = left is not None and (item[0] - left[1]) <= idle_gap_us
                    cont_r = right is not None and (right[0] - item[1]) <= idle_gap_us
                    if cont_l and cont_r and left[2] == right[2]:
                        # Sandwiched micro-sliver between two same-category blocks -> bridge seamlessly
                        left[1] = item[1]
                        left[6] += item[6]
                        changed = True
                        i += 1
                        continue
                    # Only absorb ultra-tiny dust (< 18us) into a strictly larger original neighbor
                    if dur_i < min(18.0, sliver_us):
                        if cont_l and (not cont_r or left[7] >= right[7]) and left[7] >= dur_i * 2.5:
                            left[1] = item[1]
                            left[6] += item[6]
                            changed = True
                            i += 1
                            continue
                        if cont_r and right[7] >= dur_i * 2.5:
                            right[0] = item[0]
                            right[6] += item[6]
                            changed = True
                            i += 1
                            continue
                nxt.append(item)
                i += 1
            cur = _merge_compute_pass(nxt, max(gap_us, min(idle_gap_us, sliver_us)), match_label=False)
            if not changed or sliver_us >= max_sliver_us:
                break
            sliver_us = min(max_sliver_us, sliver_us * 2.0)

    # Stage 4: Cluster-aware dominant-category tiling (strictly <= max_items, ZERO Swiss-cheese holes, preserves real idle gaps!)
    truncated = False
    if len(cur) > max_items:
        truncated = True
        idle_gap_us = max(25.0, px_us * 0.6)
        clusters: list[list[list[Any]]] = [[cur[0]]]
        for it in cur[1:]:
            if it[0] - clusters[-1][-1][1] > idle_gap_us:
                clusters.append([it])
            else:
                clusters[-1].append(it)

        def _tile_slice(slice_items: list[list[Any]], slots: int) -> list[list[Any]]:
            m = len(slice_items)
            if m <= slots:
                return slice_items
            tiled: list[list[Any]] = []
            for k in range(slots):
                a = (k * m) // slots
                b = ((k + 1) * m) // slots
                if b <= a:
                    continue
                b_start = slice_items[a][0]
                b_end = slice_items[b - 1][1]
                b_span = max(1e-6, b_end - b_start)
                cat_dur: dict[str, float] = defaultdict(float)
                cat_best: dict[str, list[Any]] = {}
                tot_busy = 0.0
                tot_cnt = 0
                for idx in range(a, b):
                    it = slice_items[idx]
                    d = it[1] - it[0]
                    tot_busy += d
                    tot_cnt += it[6]
                    cat_dur[it[2]] += d
                    if it[2] not in cat_best or d > cat_best[it[2]][7]:
                        cat_best[it[2]] = it
                dom_cat = max(cat_dur.items(), key=lambda kv: kv[1])[0]
                rep = cat_best[dom_cat]
                if tot_busy / b_span >= 0.45:
                    tiled.append([b_start, b_end, dom_cat, rep[3], rep[4], rep[5], tot_cnt, rep[7]])
                else:
                    tiled.append(rep)
            return tiled

        if len(clusters) <= max_items:
            # Allocate slots proportionally to cluster item counts (each cluster gets >= 1 slot)
            total_items = len(cur)
            alloc = [1] * len(clusters)
            rem = max_items - len(clusters)
            if rem > 0:
                extras = [
                    (idx, max(0, len(cl) - 1))
                    for idx, cl in enumerate(clusters)
                ]
                extra_sum = sum(ex for _, ex in extras)
                if extra_sum > 0:
                    fracs: list[tuple[float, int]] = []
                    used = 0
                    for idx, ex in extras:
                        raw_add = (rem * ex) / extra_sum
                        add_i = min(ex, int(raw_add))
                        alloc[idx] += add_i
                        used += add_i
                        fracs.append((raw_add - add_i, idx))
                    leftover = rem - used
                    for _, idx in sorted(fracs, reverse=True):
                        if leftover <= 0:
                            break
                        if alloc[idx] < len(clusters[idx]):
                            alloc[idx] += 1
                            leftover -= 1
            kept: list[list[Any]] = []
            for cl, slots in zip(clusters, alloc):
                kept.extend(_tile_slice(cl, slots))
        else:
            kept = _tile_slice(cur, max_items)

        cur = _merge_compute_pass(kept, 1.0, match_label=False)

    if intern_name is not None:
        return [
            [
                round(it[0] / 1e3, 3),
                round(it[1] / 1e3, 3),
                it[2],
                it[3],
                intern_name(it[4]),
                it[5],
                int(it[6]),
            ]
            for it in cur
        ], truncated

    return [[round(it[0] / 1e3, 3), round(it[1] / 1e3, 3), it[2], it[3]] for it in cur], truncated


def _coalesce_dma_blocks(
    blocks: list[tuple[Any, ...]],
    gap_us: float,
    max_items: int,
    *,
    span_ms: float | None = None,
    intern_name: Callable[[str], int] | None = None,
) -> tuple[list[list[Any]], bool]:
    if not blocks:
        return [], False
    norm: list[list[Any]] = []
    for b in blocks:
        s = float(b[0])
        e = float(b[1])
        if e <= s:
            continue
        lbl = str(b[2])
        raw_name = str(b[3]) if len(b) > 3 else lbl
        stream = str(b[4]) if len(b) > 4 else ""
        norm.append([s, e, lbl, raw_name, stream, e - s])
    if not norm:
        return [], False
    norm.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    def _merge_dma(items: list[list[Any]], g: float) -> list[list[Any]]:
        if len(items) <= 1:
            return items
        out: list[list[Any]] = [items[0]]
        for x in items[1:]:
            p = out[-1]
            if x[2] == p[2] and x[0] <= p[1] + g:
                if x[1] > p[1]:
                    p[1] = x[1]
                if x[5] > p[5]:
                    p[3], p[4], p[5] = x[3], x[4], x[5]
            elif x[0] < p[1]:
                if x[1] > p[1]:
                    out.append([p[1], x[1], x[2], x[3], x[4], x[1] - p[1]])
            else:
                out.append(x)
        return out

    eff_span_us = (float(span_ms) * 1e3) if (span_ms is not None and span_ms > 0) else max(1000.0, norm[-1][1] - norm[0][0])
    px_us = eff_span_us / max(max_items, 1)
    # Never weld distinct DMA bursts across wide idle gaps into fake solid bars.
    max_gap_us = min(px_us * 0.5, 2000.0)
    init_gap_us = min(max(0.0, float(gap_us)), max_gap_us)
    cur = _merge_dma(norm, init_gap_us)
    g = max(init_gap_us, 20.0)
    while len(cur) > max_items and g < max_gap_us:
        g = min(max_gap_us, g * 2.0)
        cur = _merge_dma(cur, g)

    truncated = False
    if len(cur) > max_items:
        truncated = True
        n = len(cur)
        kept = []
        for k in range(max_items):
            a = (k * n) // max_items
            b = ((k + 1) * n) // max_items
            if b > a:
                b_start, b_end = cur[a][0], cur[b - 1][1]
                tot_busy = sum(cur[i][1] - cur[i][0] for i in range(a, b))
                best = max(range(a, b), key=lambda i: cur[i][1] - cur[i][0])
                rep = cur[best]
                if (b_end - b_start) <= max(px_us * 2.0, 2000.0) and tot_busy / max(1e-6, b_end - b_start) >= 0.45:
                    kept.append([b_start, b_end, rep[2], rep[3], rep[4], rep[5]])
                else:
                    kept.append(rep)
        cur = kept

    if intern_name is not None:
        return [
            [round(it[0] / 1e3, 3), round(it[1] / 1e3, 3), it[2], intern_name(it[3]), it[4]]
            for it in cur
        ], truncated

    return [[round(it[0] / 1e3, 3), round(it[1] / 1e3, 3), it[2]] for it in cur], truncated


def _coalesce_comm_blocks(
    blocks: list[tuple[Any, ...]],
    gap_us: float,
    max_items: int,
    *,
    span_ms: float | None = None,
    intern_name: Callable[[str], int] | None = None,
) -> tuple[list[list[Any]], bool]:
    if not blocks:
        return [], False
    norm: list[list[Any]] = []
    for b in blocks:
        s = float(b[0])
        e = float(b[1])
        if e <= s:
            continue
        rv = max(s, min(e, float(b[2])))
        op = str(b[3])
        pg = str(b[4])
        strag = 1 if b[5] else 0
        raw_name = str(b[6]) if len(b) > 6 else op
        stream = str(b[7]) if len(b) > 7 else ""
        norm.append([s, e, rv, op, pg, strag, raw_name, stream, e - s])
    if not norm:
        return [], False
    norm.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    def _merge_comm(items: list[list[Any]], g: float, *, match_op: bool, preserve_wait: bool) -> list[list[Any]]:
        if len(items) <= 1:
            return items
        out: list[list[Any]] = [items[0]]
        for x in items[1:]:
            p = out[-1]
            same_key = (x[4] == p[4]) and (not match_op or x[3] == p[3])
            wait_ok = (not preserve_wait) or ((x[2] - x[0]) <= g and (p[2] - p[0]) <= g)
            if same_key and x[0] <= p[1] + g and wait_ok:
                p[1] = max(p[1], x[1])
                if preserve_wait:
                    p[2] = max(p[2], x[2])
                else:
                    # Preserve dominant wait fraction across coalesced run
                    w_tot = max(0.0, p[2] - p[0]) + max(0.0, x[2] - x[0])
                    p[2] = min(p[1], p[0] + w_tot)
                p[5] = 1 if (p[5] or x[5]) else 0
                if x[8] > p[8]:
                    p[3], p[6], p[7], p[8] = x[3], x[6], x[7], x[8]
            else:
                out.append(x)
        return out

    eff_span_us = (float(span_ms) * 1e3) if (span_ms is not None and span_ms > 0) else max(1000.0, norm[-1][1] - norm[0][0])
    px_us = eff_span_us / max(max_items, 1)
    # Never weld distinct collectives across wide idle gaps into fake solid bars.
    max_gap_us = min(px_us * 0.5, 2000.0)
    init_gap_us = min(max(0.0, float(gap_us)), max_gap_us)

    cur = norm
    if init_gap_us > 50.0:
        cur = _merge_comm(cur, init_gap_us, match_op=True, preserve_wait=True)

    if len(cur) > max_items:
        g = max(init_gap_us, 25.0)
        while len(cur) > max_items and g < max_gap_us:
            g = min(max_gap_us, g * 2.0)
            cur = _merge_comm(cur, g, match_op=True, preserve_wait=False)
    if len(cur) > max_items:
        g = max(init_gap_us, 25.0)
        while len(cur) > max_items and g < max_gap_us:
            g = min(max_gap_us, g * 2.0)
            cur = _merge_comm(cur, g, match_op=False, preserve_wait=False)

    truncated = False
    if len(cur) > max_items:
        truncated = True
        n = len(cur)
        kept = []
        for k in range(max_items):
            a = (k * n) // max_items
            b = ((k + 1) * n) // max_items
            if b > a:
                best = max(range(a, b), key=lambda i: (cur[i][2] - cur[i][0]) * 1.5 + (cur[i][1] - cur[i][0]))
                kept.append(cur[best])
        cur = kept

    if intern_name is not None:
        return [
            [
                round(it[0] / 1e3, 3),
                round(it[1] / 1e3, 3),
                round(it[2] / 1e3, 3),
                it[3],
                it[4],
                bool(it[5]),
                intern_name(it[6]),
                it[7],
            ]
            for it in cur
        ], truncated

    return [
        [round(it[0] / 1e3, 3), round(it[1] / 1e3, 3), round(it[2] / 1e3, 3), it[3], it[4], bool(it[5])]
        for it in cur
    ], truncated


def query_timeline_window(
    sqlite_path: Path | str,
    lo_ms: float,
    hi_ms: float,
    ranks: list[int] | None = None,
    px_width: int = 1400,
    max_barriers: int = 32,
) -> dict[str, Any]:
    """Query a time window ``[lo_ms, hi_ms]`` from ``timeline.sqlite`` in ``<50 ms`` (Contract C)."""
    p = Path(sqlite_path)
    lo_f = float(lo_ms)
    hi_f = float(hi_ms)
    if hi_f <= lo_f:
        return {
            "lo_ms": round(lo_f, 3),
            "hi_ms": round(hi_f, 3),
            "span_ms": 0.0,
            "lod_ms": 0.0,
            "total_matched": 0,
            "truncated": False,
            "names": [""],
            "per_rank": {},
            "barriers": [],
            "syncs": [],
        }

    lo_us = lo_f * 1e3
    hi_us = hi_f * 1e3
    span_ms = hi_f - lo_f
    px = max(320, min(int(px_width), 4096))
    # <=500ms: exact individual kernels (tiny 10us same-label dedup); wider: category-preserving adaptive LOD.
    lod_ms = 0.0 if span_ms <= 500.0 else max(0.05, span_ms / max(px * 0.85, 500.0))
    merge_gap_us = 10.0 if lod_ms == 0.0 else (lod_ms * 1e3)

    uri = f"file:{p.resolve()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as con:
        cur = con.cursor()
        meta = dict(cur.execute("SELECT k, v FROM meta").fetchall())
        all_ranks: list[int] = json.loads(meta.get("ranks", "[]"))
        if ranks is not None:
            want_ranks = sorted({int(r) for r in ranks})
        else:
            want_ranks = all_ranks

        if not want_ranks:
            return {
                "lo_ms": round(lo_f, 3),
                "hi_ms": round(hi_f, 3),
                "span_ms": round(span_ms, 3),
                "lod_ms": round(lod_ms, 4),
                "total_matched": 0,
                "truncated": False,
                "names": [""],
                "per_rank": {},
                "barriers": [],
                "syncs": [],
            }

        strings = dict(cur.execute("SELECT id, text FROM strings").fetchall())
        min_r, max_r = want_ranks[0], want_ranks[-1]
        want_set = set(want_ranks)

        sql = (
            "SELECT e.rank, e.lane, e.cat_id, e.name_id, e.label_id, e.pg_id, e.stream_id, "
            "e.s_us, e.e_us, e.rv_us, e.is_straggler "
            "FROM events_rtree rt JOIN events e ON e.id = rt.id "
            "WHERE rt.max_e > ? AND rt.min_s < ? AND rt.min_r >= ? AND rt.max_r <= ?"
        )
        rows = cur.execute(sql, (lo_us, hi_us, min_r, max_r)).fetchall()

        per_rank_comp: dict[int, list[tuple[float, float, str, str, str, str]]] = defaultdict(list)
        per_rank_comm: dict[int, list[tuple[float, float, float, str, str, int, str, str]]] = defaultdict(list)
        per_rank_h2d: dict[int, list[tuple[float, float, str, str, str]]] = defaultdict(list)
        per_rank_d2h: dict[int, list[tuple[float, float, str, str, str]]] = defaultdict(list)
        per_rank_comp_ivs: dict[int, list[tuple[float, float]]] = defaultdict(list)
        per_rank_comm_ivs: dict[int, list[tuple[float, float]]] = defaultdict(list)
        per_rank_comm_wait_ivs: dict[int, list[tuple[float, float]]] = defaultdict(list)
        per_rank_h2d_ivs: dict[int, list[tuple[float, float]]] = defaultdict(list)
        per_rank_d2h_ivs: dict[int, list[tuple[float, float]]] = defaultdict(list)
        per_rank_dma_ivs: dict[int, list[tuple[float, float]]] = defaultdict(list)

        comp_stream_dur: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        comm_stream_dur: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        h2d_stream_dur: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        d2h_stream_dur: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        comp_cnt: dict[int, int] = defaultdict(int)
        comm_cnt: dict[int, int] = defaultdict(int)
        h2d_cnt: dict[int, int] = defaultdict(int)
        d2h_cnt: dict[int, int] = defaultdict(int)

        # On-the-fly reclassification cache for pre-upgrade timeline.sqlite files
        reclass_cache: dict[int, tuple[str, str]] = {}

        total_matched = 0
        for r, lane, cat_id, name_id, label_id, pg_id, stream_id, s_us, e_us, rv_us, is_strag in rows:
            if r not in want_set:
                continue
            cs = max(float(s_us), lo_us)
            ce = min(float(e_us), hi_us)
            if ce <= cs:
                continue
            dur = ce - cs
            total_matched += 1
            lbl = strings.get(label_id, "")
            raw_name = strings.get(name_id, lbl)
            stream_str = strings.get(stream_id, "")

            if lane == LANE_COMPUTE:
                cat_l1 = taxonomy.L1_ID_TO_KEY[cat_id] if 0 <= cat_id < len(taxonomy.L1_ID_TO_KEY) else "other"
                # Keep Memset/Memcpy_DtoD off Compute even on older timeline.sqlite indexes
                if cat_l1 == "dma":
                    per_rank_dma_ivs[r].append((cs, ce))
                    continue
                if cat_l1 == "other" and raw_name:
                    rc = reclass_cache.get(name_id)
                    if rc is None:
                        new_l1 = taxonomy.classify_kernel_l1(raw_name)
                        new_lbl = taxonomy.short_kernel_label(raw_name) if new_l1 != "other" else lbl
                        rc = (new_l1, new_lbl)
                        reclass_cache[name_id] = rc
                    cat_l1, lbl = rc
                per_rank_comp[r].append((cs, ce, cat_l1, lbl, raw_name, stream_str))
                per_rank_comp_ivs[r].append((cs, ce))
                comp_cnt[r] += 1
                if stream_str:
                    comp_stream_dur[r][stream_str] += dur
            elif lane == LANE_COMM:
                crv = max(cs, min(ce, float(rv_us)))
                op_name = lbl or raw_name or "Comm"
                pg_name = strings.get(pg_id, "Comm")
                per_rank_comm[r].append((cs, ce, crv, op_name, pg_name, int(is_strag), raw_name, stream_str))
                per_rank_comm_ivs[r].append((cs, ce))
                if crv > cs:
                    per_rank_comm_wait_ivs[r].append((cs, crv))
                comm_cnt[r] += 1
                if stream_str:
                    comm_stream_dur[r][stream_str] += dur
            elif lane == LANE_H2D:
                per_rank_h2d[r].append((cs, ce, lbl or "H2D", raw_name, stream_str))
                per_rank_h2d_ivs[r].append((cs, ce))
                per_rank_dma_ivs[r].append((cs, ce))
                h2d_cnt[r] += 1
                if stream_str:
                    h2d_stream_dur[r][stream_str] += dur
            elif lane == LANE_D2H:
                per_rank_d2h[r].append((cs, ce, lbl or "D2H", raw_name, stream_str))
                per_rank_d2h_ivs[r].append((cs, ce))
                per_rank_dma_ivs[r].append((cs, ce))
                d2h_cnt[r] += 1
                if stream_str:
                    d2h_stream_dur[r][stream_str] += dur
            elif lane == LANE_DMA_OTHER:
                per_rank_dma_ivs[r].append((cs, ce))

        # NVTX / Module ranges inside [lo_us, hi_us] (graceful fallback to phases table on older DBs)
        per_rank_nvtx_raw: dict[int, list[tuple[float, float, str, str, int]]] = defaultdict(list)
        has_nvtx_tbl = cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='nvtx'"
        ).fetchone() is not None
        if has_nvtx_tbl:
            # Fetch all depth-0 outer phase spans (small set) separately from depth-1 modules.
            d0_rows = cur.execute(
                "SELECT rank, start_us, end_us, label, phase, depth FROM nvtx "
                "WHERE depth = 0 AND rank >= ? AND rank <= ? AND end_us > ? AND start_us < ? "
                "ORDER BY start_us ASC",
                (min_r, max_r, lo_us, hi_us),
            ).fetchall()
            for r, ns, ne, nlbl, nph, ndepth in d0_rows:
                if r in want_set:
                    per_rank_nvtx_raw[int(r)].append((float(ns), float(ne), str(nlbl), str(nph), int(ndepth)))

            # For depth-1 module spans, filter sub-pixel noise and prioritize longest visible spans
            # across the entire [lo_us, hi_us] window instead of truncating at t~2s via LIMIT 6000.
            min_nvtx_vis_us = (hi_us - lo_us) / 500.0
            d1_limit = max(2000, min(12000, 1000 * len(want_ranks)))
            d1_rows = cur.execute(
                "SELECT rank, start_us, end_us, label, phase, depth FROM nvtx "
                "WHERE depth > 0 AND rank >= ? AND rank <= ? AND end_us > ? AND start_us < ? "
                "AND (end_us - start_us) >= ? "
                "ORDER BY (end_us - start_us) DESC LIMIT ?",
                (min_r, max_r, lo_us, hi_us, min_nvtx_vis_us, d1_limit),
            ).fetchall()
            for r, ns, ne, nlbl, nph, ndepth in d1_rows:
                if r in want_set:
                    per_rank_nvtx_raw[int(r)].append((float(ns), float(ne), str(nlbl), str(nph), int(ndepth)))
        else:
            p_rows = cur.execute(
                "SELECT rank, start_us, end_us, phase FROM phases "
                "WHERE rank >= ? AND rank <= ? AND end_us > ? AND start_us < ? "
                "ORDER BY start_us ASC",
                (min_r, max_r, lo_us, hi_us),
            ).fetchall()
            for r, ps, pe, pnm in p_rows:
                if r in want_set:
                    per_rank_nvtx_raw[int(r)].append((float(ps), float(pe), str(pnm), str(pnm), 0))

        # Barriers inside [lo_us, hi_us]
        b_rows = cur.execute(
            "SELECT t_us, start_us, end_us, wait_us, dur_us, op, pg, straggler_rank, straggler_arrive_us "
            "FROM barriers WHERE t_us >= ? AND t_us <= ? "
            "ORDER BY (wait_us * 1.5 + dur_us) DESC LIMIT ?",
            (lo_us, hi_us, max(1, int(max_barriers))),
        ).fetchall()
        b_rows.sort(key=lambda x: x[0])
        barriers = [
            {
                "t_ms": round(t_us / 1e3, 3),
                "start_ms": round(s_us / 1e3, 3),
                "end_ms": round(e_us / 1e3, 3),
                "wait_ms": round(w_us / 1e3, 3),
                "dur_ms": round(d_us / 1e3, 3),
                "op": op,
                "pg": pg,
                "straggler_rank": int(sr),
                "straggler_arrive_ms": round(sa_us / 1e3, 3),
            }
            for t_us, s_us, e_us, w_us, d_us, op, pg, sr, sa_us in b_rows
        ]

        # Syncs inside [lo_us, hi_us]
        s_rows = cur.execute(
            "SELECT t_us, dur_us, rank, blocked_us, kind FROM syncs "
            "WHERE (t_us + dur_us) > ? AND t_us < ? ORDER BY dur_us DESC LIMIT 60",
            (lo_us, hi_us),
        ).fetchall()
        syncs = []
        sync_cnt_by_r: dict[int, int] = defaultdict(int)
        sync_blk_by_r: dict[int, float] = defaultdict(float)
        for t_us, dur_us, r, blocked_us, kind in sorted(s_rows, key=lambda x: x[0]):
            if r not in want_set:
                continue
            cs = max(float(t_us), lo_us)
            ce = min(float(t_us) + float(dur_us), hi_us)
            if ce <= cs:
                continue
            sync_cnt_by_r[int(r)] += 1
            sync_blk_by_r[int(r)] += max(float(blocked_us), ce - cs)
            syncs.append(
                {
                    "t_ms": round(cs / 1e3, 3),
                    "dur_ms": round((ce - cs) / 1e3, 3),
                    "rank": int(r),
                    "blocked_ms": round(float(blocked_us) / 1e3, 3),
                    "kind": str(kind),
                }
            )

    # Deduplicated symbol table for Nsight Event Inspector
    names_list: list[str] = [""]
    name_to_idx: dict[str, int] = {"": 0}

    def _intern_resp_name(text: str) -> int:
        s = text or ""
        idx = name_to_idx.get(s)
        if idx is None:
            idx = len(names_list)
            name_to_idx[s] = idx
            names_list.append(s)
        return idx

    # Per-lane cap scales cleanly with viewport width
    lane_cap = max(350, min(1400, int(px * 0.85)))
    any_truncated = False
    per_rank_out: dict[str, dict[str, Any]] = {}
    for r in want_ranks:
        comp_out, t1 = _coalesce_compute_blocks(
            per_rank_comp.get(r, []),
            merge_gap_us,
            lane_cap,
            span_ms=span_ms,
            intern_name=_intern_resp_name,
        )
        comm_out, t2 = _coalesce_comm_blocks(
            per_rank_comm.get(r, []),
            merge_gap_us,
            lane_cap,
            span_ms=span_ms,
            intern_name=_intern_resp_name,
        )
        h2d_out, t3 = _coalesce_dma_blocks(
            per_rank_h2d.get(r, []),
            merge_gap_us,
            max(160, lane_cap // 2),
            span_ms=span_ms,
            intern_name=_intern_resp_name,
        )
        d2h_out, t4 = _coalesce_dma_blocks(
            per_rank_d2h.get(r, []),
            merge_gap_us,
            max(160, lane_cap // 2),
            span_ms=span_ms,
            intern_name=_intern_resp_name,
        )
        ov_out = _build_overlap_states(
            per_rank_comp_ivs.get(r, []),
            per_rank_comm_ivs.get(r, []),
            per_rank_dma_ivs.get(r, []),
            lo_us,
            hi_us,
            min_gap_us=merge_gap_us,
            max_spans=lane_cap,
        )
        nvtx_out = _coalesce_nvtx_spans(per_rank_nvtx_raw.get(r, []), lo_us, hi_us, max_items=160)
        stats_out = _compute_rank_stats(
            lo_us,
            hi_us,
            per_rank_comp_ivs.get(r, []),
            comp_stream_dur.get(r, {}),
            comp_cnt.get(r, 0),
            per_rank_comm_ivs.get(r, []),
            per_rank_comm_wait_ivs.get(r, []),
            comm_stream_dur.get(r, {}),
            comm_cnt.get(r, 0),
            per_rank_h2d_ivs.get(r, []),
            h2d_stream_dur.get(r, {}),
            h2d_cnt.get(r, 0),
            per_rank_d2h_ivs.get(r, []),
            d2h_stream_dur.get(r, {}),
            d2h_cnt.get(r, 0),
            per_rank_dma_ivs.get(r, []),
            sync_count=sync_cnt_by_r.get(r, 0),
            sync_blocked_us=sync_blk_by_r.get(r, 0.0),
        )
        if t1 or t2 or t3 or t4:
            any_truncated = True
        per_rank_out[str(r)] = {
            "compute": comp_out,
            "comm": comm_out,
            "h2d": h2d_out,
            "d2h": d2h_out,
            "overlap": ov_out,
            "nvtx": nvtx_out,
            "stats": stats_out,
        }

    return {
        "lo_ms": round(lo_f, 3),
        "hi_ms": round(hi_f, 3),
        "span_ms": round(span_ms, 3),
        "lod_ms": round(lod_ms, 4),
        "total_matched": total_matched,
        "truncated": any_truncated,
        "names": names_list,
        "per_rank": per_rank_out,
        "barriers": barriers,
        "syncs": syncs,
    }


__all__ = [
    "LANE_COMM",
    "LANE_COMPUTE",
    "LANE_D2H",
    "LANE_DMA_OTHER",
    "LANE_H2D",
    "TIMELINE_INDEX_SCHEMA",
    "build_timeline_index",
    "query_timeline_window",
]
