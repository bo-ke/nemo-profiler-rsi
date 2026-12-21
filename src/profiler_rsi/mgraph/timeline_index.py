"""SQLite R-Tree windowed timeline index for sub-50ms interactive zoom/pan (Contract C).

Builds a self-contained ``timeline.sqlite`` sidecar inside ``.rsi/`` using pure
Python stdlib ``sqlite3`` + built-in ``rtree`` virtual tables (zero external
dependencies). Supports adaptive LOD queries so 21.8s 8-rank traces with 1M+
kernels render crisp, individual, labeled blocks in ``<50 ms`` at any zoom level.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

from profiler_rsi.mgraph.ir import ExecutionInstance
from profiler_rsi import taxonomy

TIMELINE_INDEX_SCHEMA = "timeline.v1"

# Lane codes (Contract C)
LANE_COMPUTE = 0
LANE_COMM = 1
LANE_H2D = 2
LANE_D2H = 3

# Contract B/C overlap state codes:
#   0 = idle, 1 = compute_only, 2 = comp_comm_overlap,
#   3 = comm_exposed, 4 = comp_dma_overlap, 5 = dma_exposed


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

    # Drop tiny noise slivers if exceeding max_spans
    cur = raw
    cur_gap = max(min_gap_us, 10.0)
    span_total = max(hi_us - lo_us, 1000.0)
    while len(cur) > max_spans and cur_gap < span_total:
        cur_gap *= 2.0
        nxt: list[tuple[float, float, int]] = []
        for s, e, st in cur:
            if nxt and nxt[-1][2] == st and s <= nxt[-1][1] + cur_gap:
                nxt[-1] = (nxt[-1][0], max(nxt[-1][1], e), st)
            elif nxt and (e - s) < cur_gap * 0.2 and (nxt[-1][1] - nxt[-1][0]) > (e - s) * 2.0:
                nxt[-1] = (nxt[-1][0], max(nxt[-1][1], e), nxt[-1][2])
            else:
                nxt.append((s, e, st))
        cur = nxt

    if len(cur) > max_spans:
        n_c = len(cur)
        kept = []
        for k in range(max_spans):
            a = (k * n_c) // max_spans
            b = ((k + 1) * n_c) // max_spans
            if b > a:
                best = max(range(a, b), key=lambda idx: cur[idx][1] - cur[idx][0])
                kept.append(cur[best])
        cur = kept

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

    # Populate compute / H2D / D2H from KernelIR (or non-comm OpNodes if no KernelIR)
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
                    lane = LANE_COMPUTE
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
                lane = LANE_H2D if mdir == "HtoD" else (LANE_D2H if mdir == "DtoH" else LANE_COMPUTE)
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
        short_lbl = taxonomy.short_kernel_label(op_label, "Comm", n.op)
        is_strag = 1 if n.node_id in straggler_nids else 0
        _push_event(
            n.rank,
            None,
            n.stream,
            LANE_COMM,
            "comm",
            op_label,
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
            cur.execute("CREATE INDEX idx_barriers_t ON barriers(t_us)")
            cur.execute("CREATE INDEX idx_syncs_t ON syncs(t_us)")
            cur.execute("CREATE INDEX idx_phases_se ON phases(start_us, end_us)")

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
        "size_bytes": dst.stat().st_size if dst.exists() else 0,
    }


def _coalesce_compute_blocks(
    blocks: list[tuple[float, float, str, str]],
    gap_us: float,
    max_items: int,
) -> tuple[list[list[Any]], bool]:
    if not blocks:
        return [], False
    blocks.sort(key=lambda x: (x[0], x[1]))
    out: list[tuple[float, float, str, str]] = [blocks[0]]
    for s, e, cat, lbl in blocks[1:]:
        ps, pe, pcat, plbl = out[-1]
        if cat == pcat and lbl == plbl and s <= pe + gap_us:
            if e > pe:
                out[-1] = (ps, e, pcat, plbl)
        elif gap_us > 50.0 and cat == pcat and s <= pe + gap_us:
            if e > pe:
                out[-1] = (ps, e, pcat, plbl if (pe - ps) >= (e - s) else lbl)
        elif s < pe:
            if e > pe:
                out.append((pe, e, cat, lbl))
        else:
            out.append((s, e, cat, lbl))

    truncated = False
    if len(out) > max_items:
        truncated = True
        n = len(out)
        kept = []
        for k in range(max_items):
            a = (k * n) // max_items
            b = ((k + 1) * n) // max_items
            if b > a:
                best = max(range(a, b), key=lambda i: out[i][1] - out[i][0])
                kept.append(out[best])
        out = kept

    return [[round(s / 1e3, 3), round(e / 1e3, 3), cat, lbl] for s, e, cat, lbl in out], truncated


def _coalesce_dma_blocks(
    blocks: list[tuple[float, float, str]],
    gap_us: float,
    max_items: int,
) -> tuple[list[list[Any]], bool]:
    if not blocks:
        return [], False
    blocks.sort(key=lambda x: (x[0], x[1]))
    out: list[tuple[float, float, str]] = [blocks[0]]
    for s, e, lbl in blocks[1:]:
        ps, pe, plbl = out[-1]
        if lbl == plbl and s <= pe + gap_us:
            if e > pe:
                out[-1] = (ps, e, plbl)
        elif s < pe:
            if e > pe:
                out.append((pe, e, lbl))
        else:
            out.append((s, e, lbl))
    truncated = False
    if len(out) > max_items:
        truncated = True
        n = len(out)
        kept = []
        for k in range(max_items):
            a = (k * n) // max_items
            b = ((k + 1) * n) // max_items
            if b > a:
                best = max(range(a, b), key=lambda i: out[i][1] - out[i][0])
                kept.append(out[best])
        out = kept
    return [[round(s / 1e3, 3), round(e / 1e3, 3), lbl] for s, e, lbl in out], truncated


def _coalesce_comm_blocks(
    blocks: list[tuple[float, float, float, str, str, int]],
    gap_us: float,
    max_items: int,
) -> tuple[list[list[Any]], bool]:
    if not blocks:
        return [], False
    blocks.sort(key=lambda x: (x[0], x[1]))
    out: list[tuple[float, float, float, str, str, int]]
    if gap_us <= 50.0:
        out = blocks
    else:
        out = [blocks[0]]
        for s, e, rv, op, pg, strag in blocks[1:]:
            ps, pe, prv, pop, ppg, pstrag = out[-1]
            if op == pop and pg == ppg and s <= pe + gap_us and (rv - s) <= gap_us and (prv - ps) <= gap_us:
                out[-1] = (ps, max(pe, e), max(prv, rv), pop, ppg, 1 if (pstrag or strag) else 0)
            else:
                out.append((s, e, rv, op, pg, strag))
    truncated = False
    if len(out) > max_items:
        truncated = True
        n = len(out)
        kept = []
        for k in range(max_items):
            a = (k * n) // max_items
            b = ((k + 1) * n) // max_items
            if b > a:
                best = max(range(a, b), key=lambda i: out[i][1] - out[i][0])
                kept.append(out[best])
        out = kept
    return [
        [round(s / 1e3, 3), round(e / 1e3, 3), round(rv / 1e3, 3), op, pg, bool(strag)]
        for s, e, rv, op, pg, strag in out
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
            "per_rank": {},
            "barriers": [],
            "syncs": [],
        }

    lo_us = lo_f * 1e3
    hi_us = hi_f * 1e3
    span_ms = hi_f - lo_f
    px = max(320, min(int(px_width), 4096))
    # <=2000ms: individual unmerged blocks (tiny 20us same-label dedup); wider: adaptive pixel LOD.
    lod_ms = 0.0 if span_ms <= 2000.0 else max(0.05, span_ms / max(px * 0.75, 400.0))
    merge_gap_us = 20.0 if lod_ms == 0.0 else (lod_ms * 1e3)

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
                "per_rank": {},
                "barriers": [],
                "syncs": [],
            }

        strings = dict(cur.execute("SELECT id, text FROM strings").fetchall())
        min_r, max_r = want_ranks[0], want_ranks[-1]
        want_set = set(want_ranks)

        sql = (
            "SELECT e.rank, e.lane, e.cat_id, e.name_id, e.label_id, e.pg_id, "
            "e.s_us, e.e_us, e.rv_us, e.is_straggler "
            "FROM events_rtree rt JOIN events e ON e.id = rt.id "
            "WHERE rt.max_e > ? AND rt.min_s < ? AND rt.min_r >= ? AND rt.max_r <= ?"
        )
        rows = cur.execute(sql, (lo_us, hi_us, min_r, max_r)).fetchall()

        per_rank_comp: dict[int, list[tuple[float, float, str, str]]] = defaultdict(list)
        per_rank_comm: dict[int, list[tuple[float, float, float, str, str, int]]] = defaultdict(list)
        per_rank_h2d: dict[int, list[tuple[float, float, str]]] = defaultdict(list)
        per_rank_d2h: dict[int, list[tuple[float, float, str]]] = defaultdict(list)
        per_rank_comp_ivs: dict[int, list[tuple[float, float]]] = defaultdict(list)
        per_rank_comm_ivs: dict[int, list[tuple[float, float]]] = defaultdict(list)
        per_rank_dma_ivs: dict[int, list[tuple[float, float]]] = defaultdict(list)

        total_matched = 0
        for r, lane, cat_id, name_id, label_id, pg_id, s_us, e_us, rv_us, is_strag in rows:
            if r not in want_set:
                continue
            cs = max(float(s_us), lo_us)
            ce = min(float(e_us), hi_us)
            if ce <= cs:
                continue
            total_matched += 1
            lbl = strings.get(label_id, "")
            if lane == LANE_COMPUTE:
                cat_l1 = taxonomy.L1_ID_TO_KEY[cat_id] if 0 <= cat_id < len(taxonomy.L1_ID_TO_KEY) else "other"
                per_rank_comp[r].append((cs, ce, cat_l1, lbl))
                per_rank_comp_ivs[r].append((cs, ce))
            elif lane == LANE_COMM:
                crv = max(cs, min(ce, float(rv_us)))
                op_name = strings.get(name_id, lbl or "Comm")
                pg_name = strings.get(pg_id, "Comm")
                per_rank_comm[r].append((cs, ce, crv, op_name, pg_name, int(is_strag)))
                per_rank_comm_ivs[r].append((cs, ce))
            elif lane == LANE_H2D:
                per_rank_h2d[r].append((cs, ce, lbl or "H2D"))
                per_rank_dma_ivs[r].append((cs, ce))
            elif lane == LANE_D2H:
                per_rank_d2h[r].append((cs, ce, lbl or "D2H"))
                per_rank_dma_ivs[r].append((cs, ce))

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
        for t_us, dur_us, r, blocked_us, kind in sorted(s_rows, key=lambda x: x[0]):
            if r not in want_set:
                continue
            cs = max(float(t_us), lo_us)
            ce = min(float(t_us) + float(dur_us), hi_us)
            if ce <= cs:
                continue
            syncs.append(
                {
                    "t_ms": round(cs / 1e3, 3),
                    "dur_ms": round((ce - cs) / 1e3, 3),
                    "rank": int(r),
                    "blocked_ms": round(float(blocked_us) / 1e3, 3),
                    "kind": str(kind),
                }
            )

    # Per-lane cap scales cleanly with viewport width & rank count
    lane_cap = max(250, min(1000, int(px * 0.65)))
    any_truncated = False
    per_rank_out: dict[str, dict[str, Any]] = {}
    for r in want_ranks:
        comp_out, t1 = _coalesce_compute_blocks(per_rank_comp.get(r, []), merge_gap_us, lane_cap)
        comm_out, t2 = _coalesce_comm_blocks(per_rank_comm.get(r, []), merge_gap_us, lane_cap)
        h2d_out, t3 = _coalesce_dma_blocks(per_rank_h2d.get(r, []), merge_gap_us, max(120, lane_cap // 2))
        d2h_out, t4 = _coalesce_dma_blocks(per_rank_d2h.get(r, []), merge_gap_us, max(120, lane_cap // 2))
        ov_out = _build_overlap_states(
            per_rank_comp_ivs.get(r, []),
            per_rank_comm_ivs.get(r, []),
            per_rank_dma_ivs.get(r, []),
            lo_us,
            hi_us,
            min_gap_us=merge_gap_us,
            max_spans=lane_cap,
        )
        if t1 or t2 or t3 or t4:
            any_truncated = True
        per_rank_out[str(r)] = {
            "compute": comp_out,
            "comm": comm_out,
            "h2d": h2d_out,
            "d2h": d2h_out,
            "overlap": ov_out,
        }

    return {
        "lo_ms": round(lo_f, 3),
        "hi_ms": round(hi_f, 3),
        "span_ms": round(span_ms, 3),
        "lod_ms": round(lod_ms, 4),
        "total_matched": total_matched,
        "truncated": any_truncated,
        "per_rank": per_rank_out,
        "barriers": barriers,
        "syncs": syncs,
    }


__all__ = [
    "LANE_COMM",
    "LANE_COMPUTE",
    "LANE_D2H",
    "LANE_H2D",
    "TIMELINE_INDEX_SCHEMA",
    "build_timeline_index",
    "query_timeline_window",
]
