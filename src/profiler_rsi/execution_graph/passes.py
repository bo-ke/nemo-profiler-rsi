"""Read-only Execution Graph observation & root-cause diagnosis passes.

All functions are pure read-only measurement passes over an ``ExecutionInstance``
returning plain JSON-serializable ``dict`` payloads (matching ``profiler_rsi.analyze``).
"""

from __future__ import annotations

import bisect
from collections import defaultdict
import heapq
import json
import math
import re
import statistics
from typing import Any

from profiler_rsi import taxonomy
from profiler_rsi.execution_graph.ir import EdgeKind, ExecutionInstance, OpNode
from profiler_rsi.execution_graph import timeline_index as _tindex


# ---------- Interval union & index helpers ----------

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


class _MaxEndIntervalIndex:
    """Static O(N)-build, O(log N + k)-query interval index over start-sorted items."""

    __slots__ = ("starts", "ends", "items", "_size", "_tree")

    def __init__(self, items: list[tuple[float, float, Any]]) -> None:
        n = len(items)
        self.starts = [x[0] for x in items]
        self.ends = [x[1] for x in items]
        self.items = items
        size = 1
        while size < n:
            size <<= 1
        self._size = size
        tree = [-math.inf] * (2 * size)
        for i, e in enumerate(self.ends):
            tree[size + i] = e
        for i in range(size - 1, 0, -1):
            lval = tree[i << 1]
            rval = tree[(i << 1) | 1]
            tree[i] = lval if lval >= rval else rval
        self._tree = tree

    def query_overlapping(self, q_start: float, q_end: float, *, closed: bool = False) -> list[tuple[float, float, Any]]:
        """Return items overlapping ``[q_start, q_end]`` (strict ``start < q_end and end > q_start`` by default)."""
        n = len(self.items)
        if n == 0:
            return []
        hi = (bisect.bisect_right(self.starts, q_end) if closed else bisect.bisect_left(self.starts, q_end)) - 1
        if hi < 0:
            return []
        tree = self._tree
        size = self._size
        if (tree[1] < q_start) if closed else (tree[1] <= q_start):
            return []
        out: list[tuple[float, float, Any]] = []
        stack: list[tuple[int, int, int]] = [(1, 0, size - 1)]
        while stack:
            node, nl, nr = stack.pop()
            if nl > hi:
                continue
            tmax = tree[node]
            if (tmax < q_start) if closed else (tmax <= q_start):
                continue
            if nl == nr:
                out.append(self.items[nl])
                continue
            mid = (nl + nr) >> 1
            if mid + 1 <= hi:
                stack.append(((node << 1) | 1, mid + 1, nr))
            stack.append((node << 1, nl, mid))
        return out


def _window_bounds_us(
    inst: ExecutionInstance,
    window_s: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """Resolve optional ``window_s`` relative to trace start ``t_min`` in microseconds."""
    if window_s is None:
        return None
    if inst.kernels:
        t_min = min(k.start_us for k in inst.kernels)
    else:
        t_min = inst.step_start_us()
    return (t_min + float(window_s[0]) * 1e6, t_min + float(window_s[1]) * 1e6)


def _interval_intersection_len(s: float, e: float, merged_ref: list[tuple[float, float]]) -> float:
    if e <= s or not merged_ref:
        return 0.0
    # Binary search first interval that may intersect [s, e].
    lo, hi = 0, len(merged_ref)
    while lo < hi:
        mid = (lo + hi) // 2
        if merged_ref[mid][1] <= s:
            lo = mid + 1
        else:
            hi = mid
    covered = 0.0
    i = lo
    n = len(merged_ref)
    while i < n and merged_ref[i][0] < e:
        ov = min(e, merged_ref[i][1]) - max(s, merged_ref[i][0])
        if ov > 0.0:
            covered += ov
        i += 1
    return covered


def _subtract_intervals(
    base_merged: list[tuple[float, float]],
    sub_merged: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Compute exact set difference ``base_merged \\ sub_merged`` on sorted disjoint intervals."""
    if not base_merged:
        return []
    if not sub_merged:
        return list(base_merged)
    out: list[tuple[float, float]] = []
    j = 0
    m = len(sub_merged)
    for bs, be in base_merged:
        if be <= bs:
            continue
        cur = bs
        while j < m and sub_merged[j][1] <= cur:
            j += 1
        k = j
        while k < m and sub_merged[k][0] < be:
            ss, se = sub_merged[k]
            if ss > cur:
                out.append((cur, min(ss, be)))
            if se > cur:
                cur = se
            if cur >= be:
                break
            k += 1
        if cur < be:
            out.append((cur, be))
    return out


def _quartiles(vals: list[float]) -> tuple[float, float]:
    """Inclusive/linear-interpolated Q1 and Q3 without numpy."""
    s = sorted(vals)
    n = len(s)
    if n == 1:
        return s[0], s[0]

    def _pct(p: float) -> float:
        pos = p * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return s[lo]
        frac = pos - lo
        return s[lo] * (1.0 - frac) + s[hi] * frac

    return _pct(0.25), _pct(0.75)


# ---------- Pass 1: Pipeline bubble decomposition (Algorithm 1) ----------

def pipeline_bubbles(inst: ExecutionInstance) -> dict[str, Any]:
    """Decompose PipelineIR bubbles by phase and cause (Algorithm 1, Appendix B)."""
    pp = inst.topology.pp
    if pp <= 1:
        return {
            "pp": pp,
            "applicable": False,
            "note": "PP=1 (no pipeline stage fill/drain bubbles)",
            "per_rank": {},
            "b_theo_ms": 0.0,
            "b_imb_ms": 0.0,
            "b_arch_ms": 0.0,
            "b_total_mean_ms": 0.0,
        }

    by_rank: dict[int, list[Any]] = defaultdict(list)
    for u in inst.units:
        if u.start_us is not None and u.end_us is not None and u.kind != "step":
            by_rank[u.rank].append(u)

    if not by_rank:
        return {"pp": pp, "applicable": False, "note": "no bound pipeline units"}

    # Step 1: global reference times
    stage0_warm_starts = [
        min(u.start_us for u in units if u.phase == "warm" and u.start_us is not None)
        for r, units in by_rank.items()
        if any(u.phase == "warm" for u in units) and units[0].pp_stage == 0
    ]
    if stage0_warm_starts:
        t_start = max(stage0_warm_starts)
    else:
        t_start = max(min(u.start_us for u in units) for units in by_rank.values())  # type: ignore[type-var]

    # Group ranks into complete model groups by (dp, cp, tp).
    group_end: dict[tuple[int, int, int], float] = {}
    rank_group: dict[int, tuple[int, int, int]] = {}
    for r, units in by_rank.items():
        c = inst.topology.rank_coords(r)
        mg = (c["dp"], c["cp"], c["tp"])
        rank_group[r] = mg
        r_end = max(u.end_us for u in units)  # type: ignore[type-var]
        group_end[mg] = max(group_end.get(mg, r_end), r_end)
    t_end = max(group_end.values())

    # Step 2: per-rank phase bubbles
    per_rank: dict[int, dict[str, float]] = {}
    unit_means: list[float] = []
    stage_imb_terms: list[float] = []
    group_imb_terms: list[float] = []
    totals: list[float] = []
    w_mid = (pp / (pp - 2.0)) if pp > 2 else 0.0

    for r, units in sorted(by_rank.items()):
        warm = [u for u in units if u.phase == "warm"]
        steady = [u for u in units if u.phase == "steady"]
        cool = [u for u in units if u.phase == "cool"]
        d_warm = sum(u.duration_us or 0.0 for u in warm)
        d_steady = sum(u.duration_us or 0.0 for u in steady)
        d_cool = sum(u.duration_us or 0.0 for u in cool)

        if steady:
            s_steady = min(u.start_us for u in steady)  # type: ignore[type-var]
            e_steady = max(u.end_us for u in steady)  # type: ignore[type-var]
            n_steady = len(steady)
            unit_means.append(d_steady / n_steady)
        else:
            s_steady = min(u.start_us for u in units)  # type: ignore[type-var]
            e_steady = max(u.end_us for u in units)  # type: ignore[type-var]

        b_warm = max(0.0, s_steady - t_start - d_warm)
        b_steady = max(0.0, e_steady - s_steady - d_steady)
        b_cool = max(0.0, t_end - e_steady - d_cool)
        b_tot = b_warm + b_steady + b_cool
        totals.append(b_tot)

        stage = units[0].pp_stage
        b_stage = w_mid * b_steady if 0 < stage < pp - 1 else 0.0
        b_group = max(0.0, t_end - group_end[rank_group[r]])
        stage_imb_terms.append(b_stage)
        group_imb_terms.append(b_group)

        per_rank[r] = {
            "pp_stage": stage,
            "b_warm_ms": round(b_warm / 1e3, 3),
            "b_steady_ms": round(b_steady / 1e3, 3),
            "b_cool_ms": round(b_cool / 1e3, 3),
            "b_total_ms": round(b_tot / 1e3, 3),
        }

    b_theo = (pp - 1) * (statistics.mean(unit_means) if unit_means else 0.0)
    b_imb = statistics.mean(s + g for s, g in zip(stage_imb_terms, group_imb_terms)) if totals else 0.0
    b_total_mean = statistics.mean(totals) if totals else 0.0
    b_arch = b_total_mean - b_theo - b_imb

    return {
        "pp": pp,
        "applicable": True,
        "t_start_ms": round(t_start / 1e3, 3),
        "t_end_ms": round(t_end / 1e3, 3),
        "b_theo_ms": round(b_theo / 1e3, 3),
        "b_imb_ms": round(b_imb / 1e3, 3),
        "b_arch_ms": round(b_arch / 1e3, 3),
        "b_total_mean_ms": round(b_total_mean / 1e3, 3),
        "per_rank": per_rank,
    }


# ---------- Pass 2: Critical path and outlier impact (Algorithm 2) ----------

def critical_path(inst: ExecutionInstance, *, min_samples_for_outlier: int = 4) -> dict[str, Any]:
    """Duration-weighted longest path P, kind shares phi_k, and Tukey outlier impact Omega_P."""
    valid_ids = {nid for nid, n in inst.nodes.items() if n.is_valid}
    if not valid_ids:
        return {
            "path_length_ms": 0.0,
            "step_span_ms": round(inst.step_span_us() / 1e3, 3),
            "path_node_count": 0,
            "kind_shares": {},
            "outlier_impact_ms": 0.0,
            "outliers_on_path": [],
            "path_node_ids": [],
        }

    preds = inst.preds_map()
    order = [nid for nid in inst.topo_order() if nid in valid_ids]

    dist: dict[str, float] = {}
    prev: dict[str, str | None] = {}
    for nid in order:
        d_v = inst.nodes[nid].duration_us or 0.0
        v_preds = [u for u in preds.get(nid, ()) if u in dist]
        if not v_preds:
            dist[nid] = d_v
            prev[nid] = None
        else:
            best_u = max(v_preds, key=lambda u: dist[u])
            dist[nid] = dist[best_u] + d_v
            prev[nid] = best_u

    v_last = max(dist, key=lambda k: dist[k])
    cp_len_us = dist[v_last]

    path: list[str] = []
    cur: str | None = v_last
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()

    # Kind shares phi_k along P
    kind_dur_us: dict[str, float] = defaultdict(float)
    kind_cnt: dict[str, int] = defaultdict(int)
    for nid in path:
        n = inst.nodes[nid]
        kind_dur_us[n.kind] += n.duration_us or 0.0
        kind_cnt[n.kind] += 1

    kind_shares = {
        k: {
            "share_pct": round(100.0 * v / cp_len_us, 2) if cp_len_us > 0 else 0.0,
            "total_ms": round(v / 1e3, 3),
            "count": kind_cnt[k],
        }
        for k, v in sorted(kind_dur_us.items(), key=lambda kv: kv[1], reverse=True)
    }

    # Step 2: Tukey upper fence per kind across ALL valid nodes
    durs_by_kind: dict[str, list[float]] = defaultdict(list)
    for nid in valid_ids:
        n = inst.nodes[nid]
        durs_by_kind[n.kind].append(n.duration_us or 0.0)

    kind_stats: dict[str, tuple[float, float]] = {}  # kind -> (fence_us, non_outlier_mean_us)
    unevaluated_kinds: list[str] = []
    for k, vals in durs_by_kind.items():
        if len(vals) < min_samples_for_outlier:
            unevaluated_kinds.append(k)
            continue
        q1, q3 = _quartiles(vals)
        fence = q3 + 1.5 * (q3 - q1)
        non_outliers = [x for x in vals if x <= fence]
        mean_non = statistics.mean(non_outliers) if non_outliers else statistics.mean(vals)
        kind_stats[k] = (fence, mean_non)

    omega_us = 0.0
    outliers_on_path: list[dict[str, Any]] = []
    for nid in path:
        n = inst.nodes[nid]
        st = kind_stats.get(n.kind)
        if st is None:
            continue
        fence, mean_non = st
        d_v = n.duration_us or 0.0
        if d_v > fence:
            excess = d_v - mean_non
            omega_us += excess
            outliers_on_path.append(
                {
                    "node_id": nid,
                    "rank": n.rank,
                    "op": n.op,
                    "kind": n.kind,
                    "duration_ms": round(d_v / 1e3, 3),
                    "fence_ms": round(fence / 1e3, 3),
                    "non_outlier_mean_ms": round(mean_non / 1e3, 3),
                    "excess_ms": round(excess / 1e3, 3),
                }
            )
    outliers_on_path.sort(key=lambda x: x["excess_ms"], reverse=True)

    return {
        "path_length_ms": round(cp_len_us / 1e3, 3),
        "step_span_ms": round(inst.step_span_us() / 1e3, 3),
        "gap_and_skew_ms": round(max(0.0, inst.step_span_us() - cp_len_us) / 1e3, 3),
        "path_node_count": len(path),
        "kind_shares": kind_shares,
        "outlier_impact_ms": round(omega_us / 1e3, 3),
        "outlier_impact_pct": round(100.0 * omega_us / cp_len_us, 2) if cp_len_us > 0 else 0.0,
        "outliers_on_path": outliers_on_path[:20],
        "unevaluated_kinds": sorted(unevaluated_kinds),
        "path_node_ids": path,
    }


# ---------- Pass 3: Communication & Memcpy overlap (Eq. 5) ----------

def comm_overlap(inst: ExecutionInstance) -> dict[str, Any]:
    """Evaluate overlap coverage Cov(S) and exposed time E_rank(S) on comm bodies & D2H/H2D memcpy (Eq. 5)."""
    # Build per-(rank, device_id) and per-rank merged compute-stream intervals I_p^comp.
    comp_by_rank: dict[int, list[tuple[float, float]]] = defaultdict(list)
    comp_by_rd: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    kernel_dev_by_id: dict[int, int | None] = {}
    if inst.kernels:
        for k in inst.kernels:
            kernel_dev_by_id[k.kernel_id] = k.device_id
            if not k.is_comm and not k.is_memcpy:
                comp_by_rank[k.rank].append((k.start_us, k.end_us))
                comp_by_rd[(k.rank, k.device_id)].append((k.start_us, k.end_us))
    else:
        for n in inst.nodes.values():
            if n.is_valid and not n.comm_semantics.carries_comm() and not n.meta.get("is_memcpy"):
                comp_by_rank[n.rank].append((n.start_us, n.end_us))  # type: ignore[arg-type]

    merged_comp: dict[int, list[tuple[float, float]]] = {
        r: _merge_intervals(ivs) for r, ivs in comp_by_rank.items()
    }
    merged_comp_rd: dict[tuple[int, int | None], list[tuple[float, float]]] = {
        rd: _merge_intervals(ivs) for rd, ivs in comp_by_rd.items()
    }

    # Group communication nodes by kind (and optionally by nccl_op when tagged).
    comm_acc: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"raw_us": 0.0, "wait_us": 0.0, "body_us": 0.0, "cov_us": 0.0, "exp_us": 0.0, "count": 0, "ranks": set()}
    )
    comm_op_acc: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"raw_us": 0.0, "wait_us": 0.0, "body_us": 0.0, "cov_us": 0.0, "exp_us": 0.0, "count": 0, "ranks": set()}
    )
    comm_pg_acc: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"raw_us": 0.0, "wait_us": 0.0, "body_us": 0.0, "cov_us": 0.0, "exp_us": 0.0, "count": 0, "ranks": set()}
    )
    for n in inst.nodes.values():
        if not n.is_valid or not n.comm_semantics.carries_comm():
            continue
        rho = n.rendezvous_us if n.rendezvous_us is not None else n.start_us
        w_p = n.barrier_wait_us if n.barrier_wait_us is not None else 0.0
        c_p = n.comm_body_us if n.comm_body_us is not None else (n.duration_us or 0.0)
        assert rho is not None and n.end_us is not None
        comp_ref = merged_comp.get(n.rank, [])
        if inst.kernels and n.kernel_ids:
            kdevs = {kernel_dev_by_id.get(kid) for kid in n.kernel_ids if kid in kernel_dev_by_id}
            if len(kdevs) == 1:
                comp_ref = merged_comp_rd.get((n.rank, next(iter(kdevs))), [])
        cov = _interval_intersection_len(rho, n.end_us, comp_ref)
        cov = min(cov, c_p)
        exp = max(0.0, c_p - cov)
        st = comm_acc[n.kind]
        st["raw_us"] += n.duration_us or 0.0
        st["wait_us"] += w_p
        st["body_us"] += c_p
        st["cov_us"] += cov
        st["exp_us"] += exp
        st["count"] += 1
        st["ranks"].add(n.rank)
        nccl_op = n.meta.get("nccl_op")
        if nccl_op:
            ost = comm_op_acc[str(nccl_op)]
            ost["raw_us"] += n.duration_us or 0.0
            ost["wait_us"] += w_p
            ost["body_us"] += c_p
            ost["cov_us"] += cov
            ost["exp_us"] += exp
            ost["count"] += 1
            ost["ranks"].add(n.rank)
        pg_scope = n.meta.get("pg_label") or n.comm_scope
        if pg_scope:
            pst = comm_pg_acc[str(pg_scope)]
            pst["raw_us"] += n.duration_us or 0.0
            pst["wait_us"] += w_p
            pst["body_us"] += c_p
            pst["cov_us"] += cov
            pst["exp_us"] += exp
            pst["count"] += 1
            pst["ranks"].add(n.rank)

    # Also evaluate D2H / H2D / D2D memcpy overlap against compute intervals (critical for CPU offload!).
    memcpy_acc: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"total_us": 0.0, "cov_us": 0.0, "exp_us": 0.0, "count": 0, "ranks": set()}
    )
    if inst.kernels:
        for k in inst.kernels:
            if not k.is_memcpy:
                continue
            label = f"Memcpy_{k.memcpy_dir}" if k.memcpy_dir else k.category
            cov = _interval_intersection_len(k.start_us, k.end_us, merged_comp_rd.get((k.rank, k.device_id), []))
            cov = min(cov, k.duration_us)
            exp = max(0.0, k.duration_us - cov)
            st = memcpy_acc[label]
            st["total_us"] += k.duration_us
            st["cov_us"] += cov
            st["exp_us"] += exp
            st["count"] += 1
            st["ranks"].add(k.rank)
    else:
        for n in inst.nodes.values():
            if not n.is_valid or not n.meta.get("is_memcpy"):
                continue
            label = n.kind
            assert n.start_us is not None and n.end_us is not None
            dur = n.duration_us or 0.0
            cov = min(dur, _interval_intersection_len(n.start_us, n.end_us, merged_comp.get(n.rank, [])))
            exp = max(0.0, dur - cov)
            st = memcpy_acc[label]
            st["total_us"] += dur
            st["cov_us"] += cov
            st["exp_us"] += exp
            st["count"] += 1
            st["ranks"].add(n.rank)

    def _fmt_comm(d: dict[str, Any]) -> dict[str, Any]:
        nr = max(len(d["ranks"]), 1)
        body = d["body_us"]
        return {
            "count": d["count"],
            "ranks": nr,
            "raw_per_rank_ms": round(d["raw_us"] / nr / 1e3, 3),
            "barrier_wait_per_rank_ms": round(d["wait_us"] / nr / 1e3, 3),
            "comm_body_per_rank_ms": round(body / nr / 1e3, 3),
            "covered_per_rank_ms": round(d["cov_us"] / nr / 1e3, 3),
            "exposed_per_rank_ms": round(d["exp_us"] / nr / 1e3, 3),
            "coverage_pct": round(100.0 * d["cov_us"] / body, 2) if body > 0 else 0.0,
        }

    def _fmt_mem(d: dict[str, Any]) -> dict[str, Any]:
        nr = max(len(d["ranks"]), 1)
        tot = d["total_us"]
        return {
            "count": d["count"],
            "ranks": nr,
            "total_per_rank_ms": round(tot / nr / 1e3, 3),
            "covered_per_rank_ms": round(d["cov_us"] / nr / 1e3, 3),
            "exposed_per_rank_ms": round(d["exp_us"] / nr / 1e3, 3),
            "coverage_pct": round(100.0 * d["cov_us"] / tot, 2) if tot > 0 else 0.0,
        }

    by_comm_kind = {
        k: _fmt_comm(v) for k, v in sorted(comm_acc.items(), key=lambda kv: kv[1]["exp_us"], reverse=True)
    }
    by_comm_op = {
        k: _fmt_comm(v) for k, v in sorted(comm_op_acc.items(), key=lambda kv: kv[1]["raw_us"], reverse=True)
    }
    by_comm_pg = {
        k: _fmt_comm(v) for k, v in sorted(comm_pg_acc.items(), key=lambda kv: kv[1]["raw_us"], reverse=True)
    }
    # Compute worst steady-state collective barrier per PG (deprioritizing <1% / >98% step boundary artifacts)
    if (
        by_comm_pg
        and inst.collectives
        and not inst.flags.get("clock_unaligned_no_rendezvous")
        and not inst.flags.get("single_rank_no_rendezvous")
    ):
        if inst.kernels:
            origin_us = min(k.start_us for k in inst.kernels)
            end_max_us = max(k.end_us for k in inst.kernels)
        else:
            vnodes = [n for n in inst.nodes.values() if n.is_valid]
            origin_us = min(float(n.start_us or 0.0) for n in vnodes) if vnodes else 0.0
            end_max_us = max(float(n.end_us or 0.0) for n in vnodes) if vnodes else 0.0
        span_us = max(0.0, end_max_us - origin_us)
        best_wb_by_pg: dict[str, tuple[tuple[int, float], dict[str, Any]]] = {}
        for _cid, members in inst.collectives.items():
            vmem = [inst.nodes[m] for m in members if m in inst.nodes and inst.nodes[m].is_valid]
            if len(vmem) < 2:
                continue
            sample = vmem[0]
            pg_key = str(sample.meta.get("pg_label") or sample.comm_scope or "")
            if not pg_key or pg_key not in by_comm_pg:
                continue
            strag_node = max(vmem, key=lambda m: (float(m.start_us or 0.0), -m.rank))
            rv_us = float(strag_node.start_us or 0.0)
            earliest_us = min(float(m.start_us or 0.0) for m in vmem)
            end_us = max(float(m.end_us or rv_us) for m in vmem)
            max_wait = max(float(m.barrier_wait_us or 0.0) for m in vmem)
            mean_body = sum(float(m.comm_body_us or 0.0) for m in vmem) / len(vmem)
            rel_rv_us = rv_us - origin_us
            is_steady = 1 if (span_us > 0.0 and 0.01 * span_us <= rel_rv_us <= 0.98 * span_us) else 0
            score = max_wait * 1.5 + mean_body
            cand_key = (is_steady, score)
            prev = best_wb_by_pg.get(pg_key)
            if prev is None or cand_key > prev[0]:
                best_wb_by_pg[pg_key] = (
                    cand_key,
                    {
                        "t_ms": round(max(0.0, rel_rv_us) / 1e3, 3),
                        "start_ms": round(max(0.0, earliest_us - origin_us) / 1e3, 3),
                        "end_ms": round(max(0.0, end_us - origin_us) / 1e3, 3),
                        "wait_ms": round(max_wait / 1e3, 3),
                        "dur_ms": round(mean_body / 1e3, 3),
                        "straggler_rank": int(strag_node.rank),
                    },
                )
        for pg_key, row in by_comm_pg.items():
            if pg_key in best_wb_by_pg:
                row["worst_barrier"] = best_wb_by_pg[pg_key][1]

    by_memcpy_kind = {
        k: _fmt_mem(v) for k, v in sorted(memcpy_acc.items(), key=lambda kv: kv[1]["exp_us"], reverse=True)
    }

    return {
        "single_rank_no_rendezvous": bool(inst.flags.get("single_rank_no_rendezvous", False)),
        "clock_unaligned_no_rendezvous": bool(inst.flags.get("clock_unaligned_no_rendezvous", False)),
        "comm_by_kind": by_comm_kind,
        "comm_by_op": by_comm_op,
        "comm_by_pg": by_comm_pg,
        "memcpy_by_kind": by_memcpy_kind,
        "total_exposed_comm_ms": round(sum(v["exposed_per_rank_ms"] for v in by_comm_kind.values()), 3),
        "total_exposed_memcpy_ms": round(sum(v["exposed_per_rank_ms"] for v in by_memcpy_kind.values()), 3),
    }


# ---------- Pass 4: Host-submission stalls on KernelIR ----------

_GENERIC_CPU_WRAPPER_PREFIXES = ("profilerstep#",)


def _build_cpu_span_index(
    raw_spans: list[tuple[float, float, str, str, str | None]],
) -> dict[str | None, _MaxEndIntervalIndex]:
    """Index CPU-op spans per host thread key with O(log M + k) max-end segment tree."""
    by_tid: dict[str | None, list[tuple[float, float, tuple[str, str]]]] = defaultdict(list)
    for s, e, nm, cat, tkey in raw_spans:
        sf, ef = float(s), float(e)
        if ef > sf:
            by_tid[tkey].append((sf, ef, (str(nm), str(cat))))
    indexed: dict[str | None, _MaxEndIntervalIndex] = {}
    for tkey, spans in by_tid.items():
        spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        indexed[tkey] = _MaxEndIntervalIndex(spans)
    return indexed


def _attribute_gap_to_innermost_cpu_op(
    gap_s: float,
    gap_e: float,
    tid_index: dict[str | None, _MaxEndIntervalIndex],
    target_tid: str | None,
) -> tuple[str, str] | None:
    """Return at most one innermost (shortest-duration) CPU/runtime op on ``target_tid`` covering the gap."""
    entry = tid_index.get(target_tid)
    if entry is None:
        return None
    gap_dur = gap_e - gap_s
    if gap_dur <= 0.0:
        return None

    hits = entry.query_overlapping(gap_s, gap_e, closed=False)
    if not hits:
        return None

    specific_covering: list[tuple[float, float, str, str]] = []
    specific_partial: list[tuple[float, float, str, str]] = []
    generic_fallback: list[tuple[float, float, str, str]] = []

    for s, e, (nm, cat) in hits:
        ov = min(e, gap_e) - max(s, gap_s)
        if ov <= 0.0:
            continue
        orig_dur = e - s
        low_nm = nm.lower()
        is_generic = any(low_nm.startswith(pref) for pref in _GENERIC_CPU_WRAPPER_PREFIXES)
        if is_generic:
            generic_fallback.append((-ov, orig_dur, nm, cat))
        elif ov >= 0.5 * gap_dur:
            specific_covering.append((orig_dur, -ov, nm, cat))
        else:
            specific_partial.append((-ov, orig_dur, nm, cat))

    if specific_covering:
        specific_covering.sort(key=lambda x: (x[0], x[1], x[2]))
        return specific_covering[0][2], specific_covering[0][3]
    if specific_partial:
        specific_partial.sort(key=lambda x: (x[0], x[1], x[2]))
        return specific_partial[0][2], specific_partial[0][3]
    if generic_fallback:
        generic_fallback.sort(key=lambda x: (x[0], x[1], x[2]))
        return generic_fallback[0][2], generic_fallback[0][3]
    return None


def host_submission_stalls(
    inst: ExecutionInstance,
    *,
    gap_threshold_us: float = 10.0,
    launch_tol_us: float = 5.0,
    window_s: tuple[float, float] | None = None,
    top_k: int = 15,
) -> dict[str, Any]:
    """Quantify GPU idle caused by host-side submission stalls vs device sync, with CPU-op attribution (Sec 3.2)."""
    if not inst.kernels:
        return {"applicable": False, "note": "no KernelIR events present"}

    win_bounds = _window_bounds_us(inst, window_s)
    win_lo_us: float | None = None
    win_hi_us: float | None = None
    if win_bounds is not None:
        win_lo_us, win_hi_us = win_bounds
        if win_hi_us <= win_lo_us:
            return {"applicable": False, "note": "empty window_s"}

    has_host = False
    clipped_intervals_by_rd: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    full_kernels_by_rd: dict[tuple[int, int | None], list[tuple[float, float, Any]]] = defaultdict(list)
    any_in_window = False
    for k in inst.kernels:
        ks, ke = k.start_us, k.end_us
        if ke <= ks:
            continue
        rd = (k.rank, k.device_id)
        full_kernels_by_rd[rd].append((ks, ke, k))
        if win_lo_us is not None and win_hi_us is not None:
            if ke <= win_lo_us or ks >= win_hi_us:
                continue
            cks = max(ks, win_lo_us)
            cke = min(ke, win_hi_us)
            if cke <= cks:
                continue
            if k.host_launch_us is not None:
                has_host = True
            clipped_intervals_by_rd[rd].append((cks, cke))
            any_in_window = True
        else:
            if k.host_launch_us is not None:
                has_host = True
            clipped_intervals_by_rd[rd].append((ks, ke))
            any_in_window = True

    if not full_kernels_by_rd:
        return {"applicable": False, "note": "no positive-duration KernelIR events present"}

    # Index per-rank CPU-op spans (when present from Chrome trace) for thread-scoped gap attribution.
    raw_cpu_by_rank = inst.metadata.get("cpu_op_spans_by_rank") or {}
    primary_tid_by_rank = inst.metadata.get("primary_launch_tid_by_rank") or {}
    cpu_index_by_rank: dict[int, dict[str | None, _MaxEndIntervalIndex]] = {}
    if isinstance(raw_cpu_by_rank, dict):
        for rk_raw, spans in raw_cpu_by_rank.items():
            try:
                rk = int(rk_raw)
            except (TypeError, ValueError):
                continue
            if spans:
                cpu_index_by_rank[rk] = _build_cpu_span_index(spans)

    # Walk full per-(rank, device_id) device-wide idle gaps and clip accurately to window_s.
    gpu_idle_us = 0.0
    host_stall_us = 0.0
    device_wait_us = 0.0
    unattributed_idle_us = 0.0
    cpu_attributed_idle_us = 0.0
    stall_by_cat: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # [us, count]
    stall_by_kernel: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    cpu_cause_acc: dict[str, dict[str, Any]] = {}

    for (r, _dev), rks in full_kernels_by_rd.items():
        rks.sort(key=lambda x: (x[0], x[1]))
        max_end = rks[0][1]
        tid_index = cpu_index_by_rank.get(r)
        fallback_tid = (
            primary_tid_by_rank.get(r, primary_tid_by_rank.get(str(r)))
            if isinstance(primary_tid_by_rank, dict)
            else None
        )
        for ks, ke, k in rks[1:]:
            if ks > max_end:
                raw_gs, raw_ge = max_end, ks
                if win_lo_us is not None and win_hi_us is not None:
                    if raw_ge <= win_lo_us or raw_gs >= win_hi_us:
                        if ke > max_end:
                            max_end = ke
                        continue
                    gs = max(raw_gs, win_lo_us)
                    ge = min(raw_ge, win_hi_us)
                else:
                    gs, ge = raw_gs, raw_ge
                gap = ge - gs
                if gap > 0.0:
                    any_in_window = True
                    gpu_idle_us += gap
                    if gap >= gap_threshold_us:
                        if k.host_launch_us is not None:
                            has_host = True
                            if k.host_launch_us >= raw_gs - launch_tol_us:
                                host_stall_us += gap
                                stall_by_cat[k.category][0] += gap
                                stall_by_cat[k.category][1] += 1
                                stall_by_kernel[k.name[:120]][0] += gap
                                stall_by_kernel[k.name[:120]][1] += 1
                            else:
                                device_wait_us += gap
                        else:
                            unattributed_idle_us += gap

                        if tid_index is not None:
                            target_tid = k.host_tid if k.host_tid is not None else fallback_tid
                            cause = _attribute_gap_to_innermost_cpu_op(gs, ge, tid_index, target_tid)
                            if cause is not None:
                                op_name, op_cat = cause
                                cpu_attributed_idle_us += gap
                                rec = cpu_cause_acc.get(op_name)
                                if rec is None:
                                    rec = {
                                        "op": op_name[:120],
                                        "cat": op_cat,
                                        "us": 0.0,
                                        "count": 0,
                                        "max_us": 0.0,
                                        "ranks": set(),
                                    }
                                    cpu_cause_acc[op_name] = rec
                                rec["us"] += gap
                                rec["count"] += 1
                                if gap > rec["max_us"]:
                                    rec["max_us"] = gap
                                rec["ranks"].add(r)
            if ke > max_end:
                max_end = ke

    if not any_in_window:
        return {"applicable": False, "note": "no KernelIR events inside window_s"}

    merged_all = {rd: _merge_intervals(ivs) for rd, ivs in clipped_intervals_by_rd.items()}
    gpu_busy_us = sum(sum(e - s for s, e in ivs) for ivs in merged_all.values())
    gpu_span_us = gpu_busy_us + gpu_idle_us
    n_devs = max(1, len(clipped_intervals_by_rd))
    n_ranks = max(1, len({r for r, _ in clipped_intervals_by_rd}))

    top_cats = [
        {"category": c, "host_stall_ms": round(u / 1e3, 3), "count": int(cnt)}
        for c, (u, cnt) in sorted(stall_by_cat.items(), key=lambda kv: kv[1][0], reverse=True)
    ]
    top_kernels = [
        {"kernel": nm, "host_stall_ms": round(u / 1e3, 3), "count": int(cnt), "mean_us": round(u / max(cnt, 1), 1)}
        for nm, (u, cnt) in sorted(stall_by_kernel.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
    ]
    top_cpu_causes = [
        {
            "op": rec["op"],
            "cat": rec["cat"],
            "stall_ms": round(rec["us"] / 1e3, 3),
            "stall_per_rank_ms": round(rec["us"] / n_devs / 1e3, 3),
            "count": int(rec["count"]),
            "mean_ms": round(rec["us"] / max(rec["count"], 1) / 1e3, 3),
            "max_ms": round(rec["max_us"] / 1e3, 3),
            "ranks": sorted(rec["ranks"]),
        }
        for rec in sorted(cpu_cause_acc.values(), key=lambda x: x["us"], reverse=True)[:top_k]
    ]

    return {
        "applicable": True,
        "rank_count": n_ranks,
        "device_count": n_devs,
        "has_host_launch_timestamps": has_host,
        "has_cpu_op_attribution": bool(cpu_index_by_rank),
        "gpu_span_ms": round(gpu_span_us / 1e3, 3),
        "gpu_busy_ms": round(gpu_busy_us / 1e3, 3),
        "gpu_busy_pct": round(100.0 * gpu_busy_us / gpu_span_us, 2) if gpu_span_us > 0 else 0.0,
        "gpu_idle_ms": round(gpu_idle_us / 1e3, 3),
        "gpu_idle_per_rank_ms": round(gpu_idle_us / n_devs / 1e3, 3),
        "gpu_idle_pct": round(100.0 * gpu_idle_us / gpu_span_us, 2) if gpu_span_us > 0 else 0.0,
        "host_submission_stall_ms": round(host_stall_us / 1e3, 3),
        "host_submission_stall_per_rank_ms": round(host_stall_us / n_devs / 1e3, 3),
        "host_submission_stall_pct_of_span": round(100.0 * host_stall_us / gpu_span_us, 2) if gpu_span_us > 0 else 0.0,
        "device_sync_idle_ms": round(device_wait_us / 1e3, 3),
        "device_sync_idle_per_rank_ms": round(device_wait_us / n_devs / 1e3, 3),
        "unattributed_idle_ms": round(unattributed_idle_us / 1e3, 3),
        "cpu_attributed_idle_ms": round(cpu_attributed_idle_us / 1e3, 3),
        "host_stall_by_category": top_cats,
        "top_host_stall_kernels": top_kernels,
        "top_cpu_stall_causes": top_cpu_causes,
    }


# ---------- Pass 5: Workload-to-duration linear correlation ----------

def load_duration_correlation(inst: ExecutionInstance, *, kind: str | None = None) -> dict[str, Any]:
    """Fit d_hat(n) = alpha * n + beta over nodes with attached workload counters (Sec 3.2)."""
    pts: list[tuple[OpNode, float, float]] = []
    for n in inst.nodes.values():
        if not n.is_valid or n.workload is None:
            continue
        if kind is not None and n.kind != kind:
            continue
        pts.append((n, float(n.workload), float(n.duration_us or 0.0)))

    if len(pts) < 2:
        return {"applicable": False, "sample_count": len(pts), "note": "need >=2 nodes with workload counters"}

    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)

    if sxx <= 0.0:
        alpha = 0.0
        beta = my
        r2 = 0.0
    else:
        alpha = sxy / sxx
        beta = my - alpha * mx
        ss_res = sum((y - (alpha * x + beta)) ** 2 for x, y in zip(xs, ys))
        r2 = max(0.0, 1.0 - ss_res / syy) if syy > 0.0 else 1.0

    residuals = [(n, y - (alpha * x + beta)) for n, x, y in pts]
    res_vals = [r for _, r in residuals]
    q1, q3 = _quartiles(res_vals)
    fence = q3 + 1.5 * (q3 - q1)
    slow_outliers = [
        {
            "node_id": n.node_id,
            "rank": n.rank,
            "host": n.host,
            "workload": n.workload,
            "duration_ms": round((n.duration_us or 0.0) / 1e3, 3),
            "predicted_ms": round((alpha * (n.workload or 0.0) + beta) / 1e3, 3),
            "residual_ms": round(res / 1e3, 3),
            "gpu_clock_mhz": n.gpu_clock_mhz,
        }
        for n, res in sorted(residuals, key=lambda kv: kv[1], reverse=True)
        if res > fence and res > 0.0
    ]

    return {
        "applicable": True,
        "kind": kind,
        "sample_count": len(pts),
        "alpha_us_per_unit": round(alpha, 6),
        "beta_us": round(beta, 3),
        "r2": round(r2, 4),
        "peak_to_mean_workload": round(max(xs) / mx, 3) if mx > 0 else 1.0,
        "slow_residual_outliers": slow_outliers[:15],
    }


# ---------- Pass 6: Root-cause diagnosis & 2x2 fault taxonomy (Algorithm 3) ----------

def diagnose(
    inst: ExecutionInstance,
    *,
    tau_ms: float = 0.1,
    theta_ms: float = 2.0,
) -> dict[str, Any]:
    """Backtrack blocking subgraph B, compare vs self-inclusive peers, isolate root causes R."""
    tau_us = tau_ms * 1e3
    theta_us = theta_ms * 1e3

    valid_nodes = {nid: n for nid, n in inst.nodes.items() if n.is_valid}
    if not valid_nodes:
        return {"blocking_count": 0, "anomalous_count": 0, "root_cause_count": 0, "machines": [], "root_causes": []}

    # Ensure ready_us and start_gap_us are populated.
    if any(n.ready_us is None for n in valid_nodes.values()):
        inst.compute_ready_and_gaps()

    preds = inst.preds_map()
    succs = inst.succs_map()

    # Step 1: backtrack blocking subgraph B
    sinks = [nid for nid in valid_nodes if not any(s in valid_nodes for s in succs.get(nid, ()))]
    if not sinks:
        sinks = list(valid_nodes.keys())
    t_end = max(valid_nodes[nid].end_us for nid in sinks)  # type: ignore[type-var]

    latest_entrants: set[str] = set()
    entry_cache: dict[str, set[str] | None] = {}

    def _entry(u_id: str) -> set[str]:
        u = valid_nodes[u_id]
        if not u.comm_semantics.carries_comm() or not u.collective_id:
            return {u_id}
        cid = u.collective_id
        if cid in entry_cache:
            cached = entry_cache[cid]
            return cached if cached is not None else {u_id}
        group = [nid for nid in inst.collectives.get(cid, ()) if nid in valid_nodes]
        if len(group) <= 1:
            entry_cache[cid] = None
            return {u_id}
        rho_k = max(valid_nodes[p].start_us for p in group)  # type: ignore[type-var]
        k_late = {p for p in group if (rho_k - valid_nodes[p].start_us) <= tau_us}  # type: ignore[operator]
        if len(k_late) == len(group):
            entry_cache[cid] = None
            return {u_id}
        latest_entrants.update(k_late)
        entry_cache[cid] = k_late
        return k_late

    frontier: set[str] = set()
    for nid in sinks:
        if (t_end - valid_nodes[nid].end_us) <= tau_us:  # type: ignore[operator]
            frontier.update(_entry(nid))

    blocking: set[str] = set()
    worklist: list[str] = list(frontier)
    while worklist:
        v_id = worklist.pop()
        if v_id in blocking:
            continue
        blocking.add(v_id)
        v = valid_nodes[v_id]
        r_v = v.ready_us if v.ready_us is not None else v.start_us
        for u_id in preds.get(v_id, ()):
            if u_id not in valid_nodes:
                continue
            u = valid_nodes[u_id]
            if r_v is not None and u.end_us is not None and (r_v - u.end_us) <= tau_us:
                for nxt in _entry(u_id):
                    if nxt not in blocking:
                        worklist.append(nxt)

    # Step 2: self-inclusive peer reference N(v) (pre-aggregated in O(N))
    peer_stats_by_key: dict[tuple[int, int, int, str, int], list[float]] = {}
    for n in valid_nodes.values():
        key = (*n.semantic_id, n.pp_stage)
        acc = peer_stats_by_key.get(key)
        if acc is None:
            peer_stats_by_key[key] = [n.duration_us or 0.0, n.start_gap_us or 0.0, 1.0]
        else:
            acc[0] += n.duration_us or 0.0
            acc[1] += n.start_gap_us or 0.0
            acc[2] += 1.0

    anomalous: dict[str, dict[str, float]] = {}
    for v_id in blocking:
        v = valid_nodes[v_id]
        sum_d, sum_g, cnt = peer_stats_by_key[(*v.semantic_id, v.pp_stage)]
        d_peer = sum_d / cnt
        g_peer = sum_g / cnt
        dd = (v.duration_us or 0.0) - d_peer
        dg = (v.start_gap_us or 0.0) - g_peer
        # For late-entering comm nodes (v in E), d_v is shorter than waiting peers so dd+dg cancels;
        # Fault B explicitly uses dg alone for late entrants.
        local_delay = dg if (v.comm_semantics.carries_comm() and v_id in latest_entrants) else (dd + dg)
        if local_delay > theta_us:
            anomalous[v_id] = {
                "delta_d_us": dd,
                "delta_g_us": dg,
                "local_delay_us": local_delay,
                "peer_count": cnt,
            }

    # Step 3: isolate root causes R
    t_min_us = min(n.start_us for n in valid_nodes.values())  # type: ignore[type-var]
    root_causes: list[dict[str, Any]] = []
    root_ids: set[str] = set()
    for v_id, stats in anomalous.items():
        v = valid_nodes[v_id]
        dd = stats["delta_d_us"]
        dg = stats["delta_g_us"]
        if not v.comm_semantics.carries_comm():
            ev = max(dd, dg)
        elif v_id in latest_entrants:
            ev = dg
        else:
            ev = 0.0
        if ev > theta_us:
            root_ids.add(v_id)
            is_late_comm = v.comm_semantics.carries_comm() and v_id in latest_entrants
            dom_sig = "start_gap" if is_late_comm else ("duration" if dd >= dg else "start_gap")
            root_causes.append(
                {
                    "node_id": v_id,
                    "rank": v.rank,
                    "host": v.host,
                    "op": v.op,
                    "kind": v.kind,
                    "start_ms": round(((v.start_us or 0.0) - t_min_us) / 1e3, 3),
                    "duration_ms": round((v.duration_us or 0.0) / 1e3, 3),
                    "start_gap_ms": round((v.start_gap_us or 0.0) / 1e3, 3),
                    "delta_d_ms": round(dd / 1e3, 3),
                    "delta_g_ms": round(dg / 1e3, 3),
                    "local_delay_ms": round(stats["local_delay_us"] / 1e3, 3),
                    "evidence_ms": round(ev / 1e3, 3),
                    "dominant_signal": dom_sig,
                    "workload": v.workload,
                    "gpu_clock_mhz": v.gpu_clock_mhz,
                }
            )
    root_causes.sort(key=lambda x: x["evidence_ms"], reverse=True)

    # Step 4: localize machine & 2x2 fault taxonomy (Table 1)
    hosts_seen = {n.host for n in valid_nodes.values()}
    host_ranks: dict[str, set[int]] = defaultdict(set)
    for n in valid_nodes.values():
        host_ranks[n.host].add(n.rank)
    roots_by_host: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rc in root_causes:
        roots_by_host[rc["host"]].append(rc)
    anom_by_host: dict[str, list[str]] = defaultdict(list)
    for nid in anomalous:
        anom_by_host[valid_nodes[nid].host].append(nid)

    machines: list[dict[str, Any]] = []
    for h in hosts_seen:
        h_roots = roots_by_host.get(h, [])
        h_anom = anom_by_host.get(h, [])
        if not h_roots and not h_anom:
            continue
        affected_ranks = sorted({rc["rank"] for rc in h_roots})
        total_dd = sum(max(0.0, rc["delta_d_ms"]) for rc in h_roots)
        total_dg = sum(max(0.0, rc["delta_g_ms"]) for rc in h_roots)
        dur_dom = total_dd >= total_dg
        multi_rank = len(affected_ranks) > 1 or (len(host_ranks[h]) == 1 and len(affected_ranks) == 1)
        single_gpu = len(affected_ranks) == 1 and len(host_ranks[h]) > 1
        if not h_roots:
            fault_class = "no_root_cause"
        elif dur_dom and single_gpu:
            fault_class = "single_gpu_compute_degradation"
        elif dur_dom:
            fault_class = "shared_gpu_resource_throttle"
        elif single_gpu:
            fault_class = "single_process_host_stall"
        else:
            fault_class = "shared_host_cpu_bottleneck"
        machines.append(
            {
                "host": h,
                "root_cause_count": len(h_roots),
                "anomalous_count": len(h_anom),
                "affected_ranks": affected_ranks,
                "total_root_delay_ms": round(sum(rc["local_delay_ms"] for rc in h_roots), 3),
                "dominant_signal": "duration" if dur_dom else "start_gap",
                "fault_class": fault_class,
                "multi_rank_scope": multi_rank,
            }
        )
    machines.sort(key=lambda m: (m["root_cause_count"], m["anomalous_count"], m["total_root_delay_ms"]), reverse=True)

    return {
        "tau_ms": tau_ms,
        "theta_ms": theta_ms,
        "blocking_count": len(blocking),
        "anomalous_count": len(anomalous),
        "root_cause_count": len(root_causes),
        "machines": machines,
        "root_causes": root_causes[:30],
    }


# ---------- Pass 7: Cross-stream cudaDeviceSynchronize serialization detector ----------

def device_sync_serialization(
    inst: ExecutionInstance,
    *,
    min_sync_ms: float = 0.5,
    window_s: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Detect device-wide ``cudaDeviceSynchronize`` barriers serializing async side streams.

    When a framework timer or host barrier calls ``torch.cuda.synchronize()`` while
    an asynchronous D2H/H2D/NCCL side stream on the *same* ``(rank, device_id)`` is
    in flight, the CPU and primary compute stream stall for the remaining tail of
    the side stream, defeating cross-stream overlap.

    Attribution is strictly device-scoped: if a single rank uses multiple GPUs and
    a sync event's ``device_id`` cannot be resolved unambiguously, it fails closed
    (counted in ``unresolved_device_sync_count`` with 0 ms attributed) rather than
    blaming another GPU's overlapping copy.
    """
    empty_res: dict[str, Any] = {
        "applicable": False,
        "note": "no cudaDeviceSynchronize runtime events recorded",
        "rank_count": 0,
        "total_sync_count": 0,
        "blocking_sync_count": 0,
        "unresolved_device_sync_count": 0,
        "total_device_sync_ms": 0.0,
        "total_device_sync_per_rank_ms": 0.0,
        "serialized_async_ms": 0.0,
        "serialized_async_per_rank_ms": 0.0,
        "primary_stream_by_rank": {},
        "primary_stream_by_device": {},
        "side_stream_breakdown": [],
        "top_sync_events": [],
    }
    raw_syncs = inst.metadata.get("device_sync_events_us") or []
    if not raw_syncs or not inst.kernels:
        return empty_res

    win_bounds = _window_bounds_us(inst, window_s)
    win_lo_us: float | None = None
    win_hi_us: float | None = None
    if win_bounds is not None:
        win_lo_us, win_hi_us = win_bounds
        if win_hi_us <= win_lo_us:
            return {**empty_res, "note": "empty window_s"}

    # Index GPU kernels and compute primary compute stream per (rank, device_id).
    compute_dur_by_rd: dict[tuple[int, int | None], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    any_dur_by_rd: dict[tuple[int, int | None], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    dev_total_compute: dict[tuple[int, int | None], float] = defaultdict(float)
    dev_total_any: dict[tuple[int, int | None], float] = defaultdict(float)
    kernels_by_rd: dict[tuple[int, int | None], list[tuple[float, float, Any]]] = defaultdict(list)
    devs_by_rank: dict[int, set[int | None]] = defaultdict(set)

    for k in inst.kernels:
        rd = (k.rank, k.device_id)
        devs_by_rank[k.rank].add(k.device_id)
        ks, ke = k.start_us, k.end_us
        if win_lo_us is not None and win_hi_us is not None:
            if ke <= win_lo_us or ks >= win_hi_us:
                continue
            ks = max(ks, win_lo_us)
            ke = min(ke, win_hi_us)
        dur = ke - ks
        if dur <= 0.0:
            continue
        kernels_by_rd[rd].append((ks, ke, k))
        any_dur_by_rd[rd][k.stream] += dur
        dev_total_any[rd] += dur
        if not k.is_comm and not k.is_memcpy:
            compute_dur_by_rd[rd][k.stream] += dur
            dev_total_compute[rd] += dur

    # Incorporate full-trace per-rank device sets (e.g. from pre-window SQLite scan)
    # and any explicitly resolved sync event device_ids so multi-GPU ranks never alias.
    meta_rank_devs = inst.metadata.get("rank_device_ids") or {}
    if isinstance(meta_rank_devs, dict):
        for rk_raw, dlist in meta_rank_devs.items():
            try:
                rk = int(rk_raw)
            except (TypeError, ValueError):
                continue
            for d in dlist or ():
                devs_by_rank[rk].add(int(d) if d is not None else None)
    for ev in raw_syncs:
        rk = int(ev.get("rank", 0))
        ev_dev_raw = ev.get("device_id")
        if ev_dev_raw is not None:
            devs_by_rank[rk].add(int(ev_dev_raw))

    primary_stream_by_rd: dict[tuple[int, int | None], str] = {}
    primary_stream_by_device: dict[str, str] = {}
    kindex_by_rd: dict[tuple[int, int | None], _MaxEndIntervalIndex] = {}
    for rd in sorted(kernels_by_rd.keys(), key=lambda x: (x[0], (0, x[1]) if x[1] is not None else (1, 0))):
        r, d = rd
        klist = kernels_by_rd[rd]
        klist.sort(key=lambda x: (x[0], x[1]))
        kindex_by_rd[rd] = _MaxEndIntervalIndex(klist)
        cd = compute_dur_by_rd.get(rd)
        cands = [(dur, st) for st, dur in cd.items()] if cd else [(dur, st) for st, dur in any_dur_by_rd[rd].items()]
        if cands:
            pst = max(cands)[1]
            primary_stream_by_rd[rd] = pst
            dkey = f"r{r}:d{d}" if d is not None else f"r{r}"
            primary_stream_by_device[dkey] = pst

    primary_stream_by_rank: dict[int, str] = {}
    for r in sorted({rk for rk, _ in primary_stream_by_rd}):
        rd_cands = [
            (dev_total_compute.get((rk, dv), 0.0), dev_total_any.get((rk, dv), 0.0), pst)
            for (rk, dv), pst in primary_stream_by_rd.items()
            if rk == r
        ]
        if rd_cands:
            primary_stream_by_rank[r] = max(rd_cands)[2]

    min_sync_us = min_sync_ms * 1e3
    total_sync_count = 0
    total_sync_us = 0.0
    blocking_count = 0
    unresolved_device_sync_count = 0
    agg_serialized_ivs: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    agg_side_cat_ivs: dict[tuple[int, int | None, str, str], list[tuple[float, float]]] = defaultdict(list)
    side_cat_cnt: dict[tuple[int, int | None, str, str], int] = defaultdict(int)
    offenders: list[dict[str, Any]] = []

    for ev in raw_syncs:
        s_us = float(ev["start_us"])
        e_us = float(ev["end_us"])
        if win_lo_us is not None and win_hi_us is not None:
            if e_us <= win_lo_us or s_us >= win_hi_us:
                continue
            s_us = max(s_us, win_lo_us)
            e_us = min(e_us, win_hi_us)
            dur_us = max(0.0, e_us - s_us)
            if dur_us <= 0.0:
                continue
        else:
            dur_us = float(ev.get("dur_us", max(0.0, e_us - s_us)))
        total_sync_count += 1
        r = int(ev.get("rank", 0))
        ev_dev_raw = ev.get("device_id")
        total_sync_us += dur_us

        r_devs = devs_by_rank.get(r, set())
        if ev_dev_raw is not None:
            resolved = True
            target_dev: int | None = int(ev_dev_raw)
        elif len(r_devs) == 1:
            resolved = True
            target_dev = next(iter(r_devs))
        else:
            resolved = False
            target_dev = None

        if not resolved:
            unresolved_device_sync_count += 1

        if dur_us < min_sync_us:
            continue
        blocking_count += 1

        if not resolved:
            offenders.append(
                {
                    "rank": r,
                    "device_id": None,
                    "device_unresolved": True,
                    "start_ms": round(s_us / 1e3, 3),
                    "dur_ms": round(dur_us / 1e3, 3),
                    "primary_wait_ms": 0.0,
                    "serialized_async_ms": 0.0,
                    "blocking_side_streams": [],
                    "blocking_side_categories": [],
                }
            )
            continue

        p_st = primary_stream_by_rd.get((r, target_dev))
        p_tail = s_us
        all_side_ivs: list[tuple[float, float]] = []
        side_cat_intervals: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)

        kidx = kindex_by_rd.get((r, target_dev))
        if kidx is not None:
            for ks, ke, k in kidx.query_overlapping(s_us, e_us, closed=False):
                ov_s = max(s_us, ks)
                ov_e = min(e_us, ke)
                if ov_e <= ov_s:
                    continue
                if k.stream == p_st:
                    if ov_e > p_tail:
                        p_tail = ov_e
                else:
                    all_side_ivs.append((ov_s, ov_e))
                    side_cat_intervals[(k.stream, k.category)].append((ov_s, ov_e))

        tail_start = max(s_us, p_tail)
        side_clipped = [(max(a, tail_start), min(b, e_us)) for a, b in all_side_ivs if min(b, e_us) > max(a, tail_start)]
        merged_side = _merge_intervals(side_clipped)
        ser_us = sum(b - a for a, b in merged_side)
        if merged_side:
            agg_serialized_ivs[(r, target_dev)].extend(merged_side)

        blocking_side_streams: set[str] = set()
        blocking_side_cats: set[str] = set()
        if ser_us > 0.0:
            for (st, cat), ivs in side_cat_intervals.items():
                clipped = [(max(a, tail_start), min(b, e_us)) for a, b in ivs if min(b, e_us) > max(a, tail_start)]
                if not clipped:
                    continue
                agg_side_cat_ivs[(r, target_dev, st, cat)].extend(clipped)
                side_cat_cnt[(r, target_dev, st, cat)] += 1
                blocking_side_streams.add(st)
                blocking_side_cats.add(cat)

        offenders.append(
            {
                "rank": r,
                "device_id": target_dev,
                "device_unresolved": False,
                "start_ms": round(s_us / 1e3, 3),
                "dur_ms": round(dur_us / 1e3, 3),
                "primary_wait_ms": round(max(0.0, p_tail - s_us) / 1e3, 3),
                "serialized_async_ms": round(ser_us / 1e3, 3),
                "blocking_side_streams": sorted(blocking_side_streams),
                "blocking_side_categories": sorted(blocking_side_cats),
            }
        )

    if total_sync_count == 0:
        return {**empty_res, "note": "no cudaDeviceSynchronize events inside window_s"}

    serialized_async_us = sum(
        sum(b - a for a, b in _merge_intervals(ivs)) for ivs in agg_serialized_ivs.values() if ivs
    )
    offenders.sort(key=lambda x: (x["serialized_async_ms"], x["dur_ms"]), reverse=True)
    side_breakdown = []
    for (r, d, st, cat), ivs in agg_side_cat_ivs.items():
        merged = _merge_intervals(ivs)
        us = sum(b - a for a, b in merged)
        side_breakdown.append(
            {
                "rank": r,
                "device_id": d,
                "stream": st,
                "category": cat,
                "serialized_ms": round(us / 1e3, 3),
                "sync_count": side_cat_cnt[(r, d, st, cat)],
            }
        )
    side_breakdown.sort(key=lambda row: row["serialized_ms"], reverse=True)

    n_devs = max(1, len(primary_stream_by_rd))
    n_ranks = max(1, len(primary_stream_by_rank) or len(devs_by_rank))
    return {
        "applicable": True,
        "rank_count": n_ranks,
        "total_sync_count": total_sync_count,
        "blocking_sync_count": blocking_count,
        "unresolved_device_sync_count": unresolved_device_sync_count,
        "total_device_sync_ms": round(total_sync_us / 1e3, 3),
        "total_device_sync_per_rank_ms": round(total_sync_us / n_devs / 1e3, 3),
        "serialized_async_ms": round(serialized_async_us / 1e3, 3),
        "serialized_async_per_rank_ms": round(serialized_async_us / n_devs / 1e3, 3),
        "primary_stream_by_rank": primary_stream_by_rank,
        "primary_stream_by_device": primary_stream_by_device,
        "side_stream_breakdown": side_breakdown,
        "top_sync_events": offenders[:15],
    }


# ---------- Pass 8: Bidirectional DMA contention, D2H HoL blocking & safe DMA-free windows ----------

def dma_window_analysis(
    inst: ExecutionInstance,
    *,
    min_window_ms: float = 8.0,
    bulk_d2h_min_us: float = 500.0,
    short_d2h_max_us: float = 200.0,
    handoff_tol_us: float = 25.0,
    window_s: tuple[float, float] | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Analyze per-``(rank, device_id)`` bidirectional DMA contention, D2H HoL blocking, and DMA-free windows.

    1. **Bidirectional H2D/D2H overlap**: union-merged overlap between H2D and D2H on the same
       ``(rank, device_id)``, bounded by ``0 <= bidir_dma_overlap_ms <= min(total_h2d_ms, total_d2h_ms)``.
    2. **Single-FIFO D2H Head-of-Line (HoL) blocking**: detects short D2H copies on the primary
       compute stream delayed behind a contiguous side-stream bulk D2H chain on the same
       ``(rank, device_id)``:
       - Computes ``prev_same_stream_end_us`` over *all* preceding GPU events (compute, memcpy,
         memset, comm) on the same ``(rank, device_id, stream)`` in the unclipped timeline and sets
         ``ready_us = max(ck.host_launch_us, prev_same_stream_end_us)`` (failing closed to
         ``hol_unattributable_count`` when ``ck.host_launch_us is None``).
       - Verifies a contiguous single-FIFO pre-event bulk D2H chain handing off directly to ``ck``
         (``abs(chain_end - ck.start_us) <= handoff_tol_us``), excluding dual-copy-engine concurrent
         copies (``b_end > ck.start_us + handoff_tol_us``) and non-adjacent bulk D2H copies.
       - Intersects only the exact unbridged bulk D2H intervals in that chain with
         ``[ready_us, ck.start_us]`` (clipped to ``window_s``) and union-merges per device so
         ``0 <= hol_blocked_ms <= total_side_d2h_ms`` always holds.
    3. **Safe DMA-free active compute windows**: ``active_compute \\ dma`` per ``(rank, device_id)``
       (never reporting GPU idle gaps as usable overlap windows), filtered by ``min_window_ms``.
    """
    empty_payload = {
        "applicable": False,
        "rank_count": 0,
        "total_h2d_ms": 0.0,
        "total_h2d_per_rank_ms": 0.0,
        "total_d2h_ms": 0.0,
        "total_d2h_per_rank_ms": 0.0,
        "total_side_d2h_ms": 0.0,
        "bidir_dma_overlap_ms": 0.0,
        "bidir_dma_overlap_per_rank_ms": 0.0,
        "bidir_dma_overlap_pct_of_min": 0.0,
        "hol_blocked_ms": 0.0,
        "hol_blocked_per_rank_ms": 0.0,
        "hol_blocked_count": 0,
        "hol_unattributable_count": 0,
        "d2h_free_window_count": 0,
        "d2h_free_window_total_ms": 0.0,
        "h2d_free_window_count": 0,
        "h2d_free_window_total_ms": 0.0,
        "dma_free_window_count": 0,
        "dma_free_window_total_ms": 0.0,
        "per_device": [],
        "top_hol_events": [],
        "top_d2h_free_windows": [],
        "top_h2d_free_windows": [],
    }
    if not inst.kernels:
        return {**empty_payload, "note": "no KernelIR events present"}

    win_bounds = _window_bounds_us(inst, window_s)
    win_lo_us: float | None = None
    win_hi_us: float | None = None
    if win_bounds is not None:
        win_lo_us, win_hi_us = win_bounds
        if win_hi_us <= win_lo_us:
            return {**empty_payload, "note": "empty window_s"}

    # Partition full unclipped timeline by (rank, device_id) so same-stream predecessor
    # end times and pre-event bulk D2H chains are immune to window_s boundary blind spots.
    unclipped_by_rd: dict[tuple[int, int | None], list[Any]] = defaultdict(list)
    h2d_clipped_by_rd: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    d2h_clipped_by_rd: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    comp_clipped_by_rd: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    compute_dur_by_rds: dict[tuple[int, int | None, str], float] = defaultdict(float)
    any_dur_by_rds: dict[tuple[int, int | None, str], float] = defaultdict(float)
    active_rds: set[tuple[int, int | None]] = set()

    for k in inst.kernels:
        rd = (k.rank, k.device_id)
        unclipped_by_rd[rd].append(k)
        ks, ke = k.start_us, k.end_us
        if win_lo_us is not None and win_hi_us is not None:
            if ke <= win_lo_us or ks >= win_hi_us:
                continue
            ks = max(ks, win_lo_us)
            ke = min(ke, win_hi_us)
            if ke <= ks:
                continue
        active_rds.add(rd)
        dur = ke - ks
        any_dur_by_rds[(k.rank, k.device_id, k.stream)] += dur
        if k.is_memcpy:
            if k.memcpy_dir == "HtoD":
                h2d_clipped_by_rd[rd].append((ks, ke))
            elif k.memcpy_dir == "DtoH":
                d2h_clipped_by_rd[rd].append((ks, ke))
        elif not k.is_comm:
            comp_clipped_by_rd[rd].append((ks, ke))
            compute_dur_by_rds[(k.rank, k.device_id, k.stream)] += dur

    if not active_rds:
        return {**empty_payload, "note": "no KernelIR events inside window_s"}

    min_window_us = float(min_window_ms) * 1e3
    total_h2d_us = 0.0
    total_d2h_us = 0.0
    total_side_d2h_us = 0.0
    total_bidir_us = 0.0
    total_hol_us = 0.0
    total_hol_count = 0
    total_hol_unattr = 0
    d2h_free_windows_all: list[dict[str, Any]] = []
    h2d_free_windows_all: list[dict[str, Any]] = []
    d2h_free_total_us = 0.0
    h2d_free_total_us = 0.0
    dma_free_count = 0
    dma_free_total_us = 0.0
    per_device: list[dict[str, Any]] = []
    hol_events: list[dict[str, Any]] = []

    sorted_rds = sorted(active_rds, key=lambda x: (x[0], (0, x[1]) if x[1] is not None else (1, 0)))
    for rd in sorted_rds:
        r, dev = rd
        # Identify primary compute stream for this (rank, device_id)
        cands = [(dur, st) for (rk, dv, st), dur in compute_dur_by_rds.items() if rk == r and dv == dev]
        if not cands:
            cands = [(dur, st) for (rk, dv, st), dur in any_dur_by_rds.items() if rk == r and dv == dev]
        p_st = max(cands)[1] if cands else None

        h2d_merged = _merge_intervals(h2d_clipped_by_rd.get(rd, []))
        d2h_merged = _merge_intervals(d2h_clipped_by_rd.get(rd, []))
        comp_merged = _merge_intervals(comp_clipped_by_rd.get(rd, []))
        dma_merged = _merge_intervals(h2d_merged + d2h_merged)

        rd_h2d_us = sum(e - s for s, e in h2d_merged)
        rd_d2h_us = sum(e - s for s, e in d2h_merged)
        rd_bidir_us = sum(_interval_intersection_len(s, e, d2h_merged) for s, e in h2d_merged)

        # Collect side-stream D2H (both clipped total and unclipped bulk intervals) and
        # unclipped primary-stream timeline for exact predecessor end computation.
        side_d2h_clipped_ivs: list[tuple[float, float]] = []
        bulk_side_d2h_unclipped: list[tuple[float, float]] = []
        primary_unclipped: list[Any] = []
        for k in unclipped_by_rd.get(rd, ()):
            if k.stream == p_st:
                primary_unclipped.append(k)
            elif k.is_memcpy and k.memcpy_dir == "DtoH":
                if k.duration_us >= bulk_d2h_min_us:
                    bulk_side_d2h_unclipped.append((k.start_us, k.end_us))
                ks, ke = k.start_us, k.end_us
                if win_lo_us is not None and win_hi_us is not None:
                    if ke > win_lo_us and ks < win_hi_us:
                        cs, ce = max(ks, win_lo_us), min(ke, win_hi_us)
                        if ce > cs:
                            side_d2h_clipped_ivs.append((cs, ce))
                else:
                    if ke > ks:
                        side_d2h_clipped_ivs.append((ks, ke))

        side_d2h_clipped_merged = _merge_intervals(side_d2h_clipped_ivs)
        rd_side_d2h_us = sum(e - s for s, e in side_d2h_clipped_merged)
        bulk_merged = _merge_intervals(bulk_side_d2h_unclipped)
        bulk_starts = [b[0] for b in bulk_merged]

        # Sort ALL unclipped events on primary stream to compute exact prefix max end_us.
        primary_unclipped.sort(
            key=lambda ev: (
                ev.start_us,
                ev.end_us,
                ev.correlation_id if ev.correlation_id is not None else -1,
                ev.kernel_id,
            )
        )
        running_max_end: float | None = None
        rd_hol_ivs: list[tuple[float, float]] = []
        rd_hol_count = 0
        rd_hol_unattr = 0

        for ck in primary_unclipped:
            prev_same_stream_end = running_max_end
            if running_max_end is None or ck.end_us > running_max_end:
                running_max_end = ck.end_us

            if not (ck.is_memcpy and ck.memcpy_dir == "DtoH" and ck.duration_us <= short_d2h_max_us):
                continue
            if win_lo_us is not None and win_hi_us is not None:
                if ck.end_us <= win_lo_us or ck.start_us >= win_hi_us:
                    continue
            if ck.host_launch_us is None:
                rd_hol_unattr += 1
                continue

            ready_us = float(ck.host_launch_us)
            if prev_same_stream_end is not None and prev_same_stream_end > ready_us:
                ready_us = prev_same_stream_end
            if ck.start_us <= ready_us or not bulk_merged:
                continue

            # Locate the last side-stream bulk D2H that started strictly before ck.start_us.
            idx_after = bisect.bisect_left(bulk_starts, ck.start_us)
            if idx_after <= 0:
                continue
            j = idx_after - 1
            last_bs, last_be = bulk_merged[j]

            # Exclude dual-copy-engine concurrent execution (bulk still running past ck.start_us + tol)
            # and non-adjacent bulk D2H (bulk finished more than handoff_tol_us before ck.start_us).
            if last_be > ck.start_us + handoff_tol_us:
                continue
            if ck.start_us - last_be > handoff_tol_us:
                continue

            # Walk backward across contiguous single-FIFO bulk D2H handoffs within handoff_tol_us.
            chain_lo = j
            while chain_lo > 0:
                prev_bs, prev_be = bulk_merged[chain_lo - 1]
                cur_bs, _ = bulk_merged[chain_lo]
                if cur_bs - prev_be <= handoff_tol_us:
                    chain_lo -= 1
                else:
                    break

            # Intersect only the exact unbridged bulk D2H intervals in the chain with [ready_us, ck.start_us].
            ev_ivs: list[tuple[float, float]] = []
            for bs, be in bulk_merged[chain_lo : j + 1]:
                ov_s = max(bs, ready_us)
                ov_e = min(be, ck.start_us)
                if win_lo_us is not None and win_hi_us is not None:
                    ov_s = max(ov_s, win_lo_us)
                    ov_e = min(ov_e, win_hi_us)
                if ov_e > ov_s:
                    ev_ivs.append((ov_s, ov_e))

            if ev_ivs:
                ev_hol_us = sum(e - s for s, e in ev_ivs)
                rd_hol_ivs.extend(ev_ivs)
                rd_hol_count += 1
                hol_events.append(
                    {
                        "rank": r,
                        "device_id": dev,
                        "stream": ck.stream,
                        "kernel": ck.name[:120],
                        "ready_ms": round(ready_us / 1e3, 3),
                        "start_ms": round(ck.start_us / 1e3, 3),
                        "wait_ms": round((ck.start_us - ready_us) / 1e3, 3),
                        "hol_blocked_ms": round(ev_hol_us / 1e3, 3),
                        "copy_dur_us": round(ck.duration_us, 2),
                    }
                )

        rd_hol_merged = _merge_intervals(rd_hol_ivs)
        rd_hol_us = sum(e - s for s, e in rd_hol_merged)

        # Safe DMA-free active compute windows: active_compute \ dma (strictly clipped to window_s).
        rd_d2h_free = [(s, e) for s, e in _subtract_intervals(comp_merged, d2h_merged) if (e - s) >= min_window_us]
        rd_h2d_free = [(s, e) for s, e in _subtract_intervals(comp_merged, h2d_merged) if (e - s) >= min_window_us]
        rd_dma_free = [(s, e) for s, e in _subtract_intervals(comp_merged, dma_merged) if (e - s) >= min_window_us]

        for s, e in rd_d2h_free:
            d2h_free_total_us += e - s
            d2h_free_windows_all.append(
                {
                    "rank": r,
                    "device_id": dev,
                    "start_ms": round(s / 1e3, 3),
                    "end_ms": round(e / 1e3, 3),
                    "dur_ms": round((e - s) / 1e3, 3),
                }
            )
        for s, e in rd_h2d_free:
            h2d_free_total_us += e - s
            h2d_free_windows_all.append(
                {
                    "rank": r,
                    "device_id": dev,
                    "start_ms": round(s / 1e3, 3),
                    "end_ms": round(e / 1e3, 3),
                    "dur_ms": round((e - s) / 1e3, 3),
                }
            )
        dma_free_count += len(rd_dma_free)
        dma_free_total_us += sum(e - s for s, e in rd_dma_free)

        total_h2d_us += rd_h2d_us
        total_d2h_us += rd_d2h_us
        total_side_d2h_us += rd_side_d2h_us
        total_bidir_us += rd_bidir_us
        total_hol_us += rd_hol_us
        total_hol_count += rd_hol_count
        total_hol_unattr += rd_hol_unattr

        per_device.append(
            {
                "rank": r,
                "device_id": dev,
                "primary_stream": p_st,
                "h2d_ms": round(rd_h2d_us / 1e3, 3),
                "d2h_ms": round(rd_d2h_us / 1e3, 3),
                "side_d2h_ms": round(rd_side_d2h_us / 1e3, 3),
                "bidir_dma_overlap_ms": round(rd_bidir_us / 1e3, 3),
                "hol_blocked_ms": round(rd_hol_us / 1e3, 3),
                "hol_blocked_count": rd_hol_count,
                "hol_unattributable_count": rd_hol_unattr,
                "d2h_free_window_count": len(rd_d2h_free),
                "d2h_free_window_ms": round(sum(e - s for s, e in rd_d2h_free) / 1e3, 3),
                "h2d_free_window_count": len(rd_h2d_free),
                "h2d_free_window_ms": round(sum(e - s for s, e in rd_h2d_free) / 1e3, 3),
            }
        )

    min_dir_us = min(total_h2d_us, total_d2h_us)
    hol_events.sort(key=lambda x: x["hol_blocked_ms"], reverse=True)
    d2h_free_windows_all.sort(key=lambda x: x["dur_ms"], reverse=True)
    h2d_free_windows_all.sort(key=lambda x: x["dur_ms"], reverse=True)

    n_devs = max(1, len(per_device))
    n_ranks = max(1, len({d["rank"] for d in per_device}))
    return {
        "applicable": True,
        "rank_count": n_ranks,
        "total_h2d_ms": round(total_h2d_us / 1e3, 3),
        "total_h2d_per_rank_ms": round(total_h2d_us / n_devs / 1e3, 3),
        "total_d2h_ms": round(total_d2h_us / 1e3, 3),
        "total_d2h_per_rank_ms": round(total_d2h_us / n_devs / 1e3, 3),
        "total_side_d2h_ms": round(total_side_d2h_us / 1e3, 3),
        "bidir_dma_overlap_ms": round(total_bidir_us / 1e3, 3),
        "bidir_dma_overlap_per_rank_ms": round(total_bidir_us / n_devs / 1e3, 3),
        "bidir_dma_overlap_pct_of_min": round(100.0 * total_bidir_us / min_dir_us, 2) if min_dir_us > 0.0 else 0.0,
        "hol_blocked_ms": round(total_hol_us / 1e3, 3),
        "hol_blocked_per_rank_ms": round(total_hol_us / n_devs / 1e3, 3),
        "hol_blocked_count": total_hol_count,
        "hol_unattributable_count": total_hol_unattr,
        "d2h_free_window_count": len(d2h_free_windows_all),
        "d2h_free_window_total_ms": round(d2h_free_total_us / 1e3, 3),
        "h2d_free_window_count": len(h2d_free_windows_all),
        "h2d_free_window_total_ms": round(h2d_free_total_us / 1e3, 3),
        "dma_free_window_count": dma_free_count,
        "dma_free_window_total_ms": round(dma_free_total_us / 1e3, 3),
        "per_device": per_device,
        "top_hol_events": hol_events[:top_k],
        "top_d2h_free_windows": d2h_free_windows_all[:top_k],
        "top_h2d_free_windows": h2d_free_windows_all[:top_k],
    }


# ---------- Pass 8: Kernel-level hotspot & variance summary ----------

def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = p * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def kernel_hotspot_summary(
    inst: ExecutionInstance,
    *,
    top_k: int = 15,
    window_s: tuple[float, float] | None = None,
    cp_node_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Summarize KernelIR hotspots with latency distribution, rank skew, and critical-path share.

    Invariants:
    - Only positive durations after optional ``window_s`` clipping are counted.
    - Each unique ``KernelEvent`` is counted at most once; ``on_critical_path_ms`` is computed
      strictly from events whose ``op_node_id`` lies on ``cp_node_ids``, guaranteeing
      ``0 <= on_critical_path_ms <= total_ms`` and conservation of totals.
    - ``cv = 0.0`` when ``count <= 1`` or ``mean == 0``; ``rank_skew_ratio = 1.0`` when <= 1 active rank.
    """
    empty: dict[str, Any] = {
        "applicable": False,
        "total_kernel_ms": 0.0,
        "total_on_critical_path_ms": 0.0,
        "unique_kernels": 0,
        "rank_count": 0,
        "hotspots": [],
    }
    if not inst.kernels:
        return {**empty, "note": "no KernelIR events present"}

    win_bounds = _window_bounds_us(inst, window_s)
    win_lo_us: float | None = None
    win_hi_us: float | None = None
    if win_bounds is not None:
        win_lo_us, win_hi_us = win_bounds
        if win_hi_us <= win_lo_us:
            return {**empty, "note": "empty window_s"}

    if cp_node_ids is None:
        cp_node_ids = set(critical_path(inst).get("path_node_ids", ()))

    origin_us = win_lo_us if win_lo_us is not None else min(k.start_us for k in inst.kernels)

    durs_by_name: dict[str, list[float]] = defaultdict(list)
    total_by_name: dict[str, float] = defaultdict(float)
    cp_by_name: dict[str, float] = defaultdict(float)
    cat_dur_by_name: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    per_rank_by_name: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    peak_by_name: dict[str, tuple[float, float, float, int]] = {}  # name -> (dur, ks, ke, rank)
    active_ranks: set[int] = set()
    seen_event_keys: set[tuple[int, int]] = set()
    grand_total_us = 0.0
    grand_cp_us = 0.0

    for k in inst.kernels:
        ev_key = (k.rank, k.kernel_id)
        if ev_key in seen_event_keys:
            continue
        seen_event_keys.add(ev_key)
        ks, ke = k.start_us, k.end_us
        if win_lo_us is not None and win_hi_us is not None:
            if ke <= win_lo_us or ks >= win_hi_us:
                continue
            ks = max(ks, win_lo_us)
            ke = min(ke, win_hi_us)
        dur = ke - ks
        if dur <= 0.0:
            continue
        name = k.name
        durs_by_name[name].append(dur)
        total_by_name[name] += dur
        cat_dur_by_name[name][k.category] += dur
        per_rank_by_name[name][k.rank] += dur
        prev_pk = peak_by_name.get(name)
        if prev_pk is None or dur > prev_pk[0]:
            peak_by_name[name] = (dur, ks, ke, k.rank)
        active_ranks.add(k.rank)
        grand_total_us += dur
        if k.op_node_id is not None and k.op_node_id in cp_node_ids:
            cp_by_name[name] += dur
            grand_cp_us += dur

    if grand_total_us <= 0.0:
        return {**empty, "note": "no positive-duration KernelIR events inside window_s"}

    ranked = sorted(total_by_name.items(), key=lambda kv: (-kv[1], kv[0]))
    hotspots: list[dict[str, Any]] = []
    limit = max(0, int(top_k))
    for name, tot_us in ranked[:limit]:
        durs = sorted(durs_by_name[name])
        cnt = len(durs)
        mean_us = tot_us / cnt if cnt > 0 else 0.0
        if cnt > 1 and mean_us > 0.0:
            var = math.fsum((x - mean_us) ** 2 for x in durs) / cnt
            cv = math.sqrt(max(0.0, var)) / mean_us
        else:
            cv = 0.0
        r_vals = [v for v in per_rank_by_name[name].values() if v > 0.0]
        n_active_ranks = max(len(r_vals), 1)
        if len(r_vals) >= 2 and min(r_vals) > 0.0:
            rank_skew = max(r_vals) / min(r_vals)
        else:
            rank_skew = 1.0
        dom_cat = max(cat_dur_by_name[name].items(), key=lambda kv: kv[1])[0]
        cp_us = min(cp_by_name.get(name, 0.0), tot_us)
        pk = peak_by_name.get(name)
        row_out: dict[str, Any] = {
            "name": name,
            "category": dom_cat,
            "count": cnt,
            "total_ms": round(tot_us / 1e3, 3),
            "per_rank_ms": round((tot_us / n_active_ranks) / 1e3, 3),
            "pct_of_total_kernel_ms": round(100.0 * tot_us / grand_total_us, 2),
            "on_critical_path_ms": round(cp_us / 1e3, 3),
            "mean_us": round(mean_us, 2),
            "p50_us": round(_percentile(durs, 0.50), 2),
            "p95_us": round(_percentile(durs, 0.95), 2),
            "max_us": round(durs[-1], 2),
            "cv": round(cv, 4),
            "rank_skew_ratio": round(rank_skew, 4),
            "active_ranks": n_active_ranks,
        }
        if pk is not None:
            row_out["peak_start_ms"] = round(max(0.0, pk[1] - origin_us) / 1e3, 3)
            row_out["peak_end_ms"] = round(max(0.0, pk[2] - origin_us) / 1e3, 3)
            row_out["peak_rank"] = int(pk[3])
        hotspots.append(row_out)

    return {
        "applicable": True,
        "total_kernel_ms": round(grand_total_us / 1e3, 3),
        "total_on_critical_path_ms": round(min(grand_cp_us, grand_total_us) / 1e3, 3),
        "unique_kernels": len(ranked),
        "rank_count": len(active_ranks),
        "hotspots": hotspots,
    }


# ---------- Pass 9: Stream-sync / short synchronous D2H GPU idle bubble analysis ----------

def sync_bubble_analysis(
    inst: ExecutionInstance,
    *,
    window_s: tuple[float, float] | None = None,
    min_bubble_us: float = 20.0,
    top_k: int = 15,
) -> dict[str, Any]:
    """Detect GPU idle bubbles caused by stream/event syncs & sync D2H (.item() / nonzero / copy_).

    Invariants:
    - Strictly isolated per ``(rank, device_id)`` and clipped to ``window_s``.
    - Multi-GPU ranks with unresolved sync ``device_id`` fail closed into
      ``unresolved_sync_bubble_count`` (attributing ``0.0 ms``).
    - True GPU idle gaps are computed from the union of *all* CUDA streams on ``(rank, device_id)``;
      if another stream on the same device is busy, the intersection is ``0.0 ms``.
    - Thread-guarded: when both the sync event's ``host_tid`` and the resuming kernel's
      ``host_tid`` are known, they must match (preventing background-thread false positives).
    - Deduplicated per ``(rank, device_id)`` via interval subtraction so:
        * ``0.0 <= sync_bubble_ms <= sync_drain_bubble_ms <= gpu_idle_ms``
        * ``0.0 <= sum(row["bubble_ms"] for row in by_cpu_op) <= sync_bubble_ms``
        * ``0.0 <= sum(row["drain_bubble_ms"] for row in by_cpu_op) <= sync_drain_bubble_ms``
    """
    empty: dict[str, Any] = {
        "applicable": False,
        "rank_count": 0,
        "gpu_idle_ms": 0.0,
        "gpu_idle_per_rank_ms": 0.0,
        "total_stream_sync_count": 0,
        "bubble_sync_count": 0,
        "unresolved_sync_bubble_count": 0,
        "sync_bubble_ms": 0.0,
        "sync_bubble_per_rank_ms": 0.0,
        "sync_drain_bubble_ms": 0.0,
        "sync_drain_bubble_per_rank_ms": 0.0,
        "attributed_bubble_ms": 0.0,
        "attributed_drain_bubble_ms": 0.0,
        "by_cpu_op": [],
        "by_api": [],
        "top_bubbles": [],
    }
    raw_syncs = inst.metadata.get("stream_sync_events_us") or []
    if not inst.kernels:
        return {**empty, "note": "no KernelIR events present"}

    win_bounds = _window_bounds_us(inst, window_s)
    win_lo_us: float | None = None
    win_hi_us: float | None = None
    if win_bounds is not None:
        win_lo_us, win_hi_us = win_bounds
        if win_hi_us <= win_lo_us:
            return {**empty, "note": "empty window_s"}

    # Collect per-(rank, device_id) clipped kernel timelines and rank device sets.
    devs_by_rank: dict[int, set[int | None]] = defaultdict(set)
    meta_devs = inst.metadata.get("rank_device_ids")
    if isinstance(meta_devs, dict):
        for rk_raw, dlist in meta_devs.items():
            try:
                rk = int(rk_raw)
            except (TypeError, ValueError):
                continue
            if isinstance(dlist, (list, tuple, set)):
                for d in dlist:
                    devs_by_rank[rk].add(None if d is None else int(d))

    # Collect full per-(rank, device_id) kernel timelines first so gaps straddling window_s edges
    # are clipped accurately without losing the resuming kernel's host_tid / host_launch_us.
    all_kernels_by_rd: dict[tuple[int, int | None], list[tuple[float, float, Any]]] = defaultdict(list)
    any_in_window = False
    for k in inst.kernels:
        devs_by_rank[k.rank].add(k.device_id)
        if k.end_us <= k.start_us:
            continue
        all_kernels_by_rd[(k.rank, k.device_id)].append((k.start_us, k.end_us, k))
        if win_lo_us is None or win_hi_us is None or (k.end_us > win_lo_us and k.start_us < win_hi_us):
            any_in_window = True

    if not all_kernels_by_rd:
        return {**empty, "note": "no positive-duration KernelIR events present"}

    # Build true all-stream GPU idle gaps per (rank, device_id), then clip each gap to window_s.
    gpu_idle_us = 0.0
    gaps_by_rd: dict[tuple[int, int | None], list[tuple[float, float, float, float, set[str], float | None]]] = {}
    gap_ends_by_rd: dict[tuple[int, int | None], list[float]] = {}
    for rd, rks in all_kernels_by_rd.items():
        rks.sort(key=lambda x: (x[0], x[1]))
        rd_gaps: list[tuple[float, float, float, float, set[str], float | None]] = []
        max_end = rks[0][1]
        n_rks = len(rks)
        i = 1
        while i < n_rks:
            ks, ke, _k = rks[i]
            if ks > max_end:
                raw_gs, raw_ge = max_end, ks
                if win_lo_us is not None and win_hi_us is not None:
                    if raw_ge <= win_lo_us or raw_gs >= win_hi_us:
                        if ke > max_end:
                            max_end = ke
                        i += 1
                        continue
                    gs = max(raw_gs, win_lo_us)
                    ge = min(raw_ge, win_hi_us)
                    any_in_window = True
                else:
                    gs, ge = raw_gs, raw_ge
                gap_dur = ge - gs
                if gap_dur > 0.0:
                    gpu_idle_us += gap_dur
                    if gap_dur >= min_bubble_us:
                        rtids: set[str] = set()
                        rlaunches: list[float] = []
                        j = i
                        while j < n_rks and rks[j][0] <= ks + 1.0:
                            rk_ev = rks[j][2]
                            if rk_ev.host_tid is not None:
                                rtids.add(str(rk_ev.host_tid))
                            if rk_ev.host_launch_us is not None:
                                rlaunches.append(float(rk_ev.host_launch_us))
                            j += 1
                        rd_gaps.append((gs, ge, raw_gs, raw_ge, rtids, min(rlaunches) if rlaunches else None))
            if ke > max_end:
                max_end = ke
            i += 1
        gaps_by_rd[rd] = rd_gaps
        gap_ends_by_rd[rd] = [g[1] for g in rd_gaps]

    if not any_in_window:
        return {**empty, "note": "no KernelIR events inside window_s"}

    if not raw_syncs:
        return {
            **empty,
            "applicable": True,
            "gpu_idle_ms": round(gpu_idle_us / 1e3, 3),
            "note": "no stream/event sync events present",
        }

    # Build per-rank non-cuda_runtime CPU-op index for thread-exact innermost attribution.
    raw_cpu_by_rank = inst.metadata.get("cpu_op_spans_by_rank") or {}
    cpu_index_by_rank: dict[int, dict[str | None, _MaxEndIntervalIndex]] = {}
    if isinstance(raw_cpu_by_rank, dict):
        for rk_raw, spans in raw_cpu_by_rank.items():
            try:
                rk = int(rk_raw)
            except (TypeError, ValueError):
                continue
            filtered = [
                sp for sp in spans
                if len(sp) >= 5 and str(sp[3]).lower() not in ("cuda_runtime", "cuda_driver", "runtime")
            ]
            if filtered:
                cpu_index_by_rank[rk] = _build_cpu_span_index(filtered)

    # Track claimed intervals per (rd, gap_idx): since rd_gaps are pairwise disjoint,
    # per-gap subtraction/merging is mathematically exact in O(1) amortized per sync.
    claimed_direct_by_gap: dict[tuple[tuple[int, int | None], int], list[tuple[float, float]]] = defaultdict(list)
    claimed_drain_by_gap: dict[tuple[tuple[int, int | None], int], list[tuple[float, float]]] = defaultdict(list)
    op_acc: dict[str, dict[str, Any]] = {}
    api_acc: dict[str, dict[str, Any]] = {}
    top_bubbles: list[dict[str, Any]] = []

    unresolved_count = 0
    in_window_sync_count = 0
    bubble_sync_count = 0
    attributed_direct_us = 0.0
    attributed_drain_us = 0.0

    ordered_syncs = sorted(raw_syncs, key=lambda ev: (float(ev["start_us"]), float(ev["end_us"])))
    for ev in ordered_syncs:
        r = int(ev.get("rank", 0))
        s_raw = float(ev["start_us"])
        e_raw = float(ev["end_us"])
        if e_raw <= s_raw:
            continue
        if win_lo_us is not None and win_hi_us is not None:
            if e_raw <= win_lo_us or s_raw >= win_hi_us:
                continue
            s_c = max(s_raw, win_lo_us)
            e_c = min(e_raw, win_hi_us)
        else:
            s_c, e_c = s_raw, e_raw
        if e_c <= s_c:
            continue

        in_window_sync_count += 1
        ev_dev_raw = ev.get("device_id")
        r_devs = devs_by_rank.get(r, set())
        if ev_dev_raw is not None:
            target_dev: int | None = int(ev_dev_raw)
            resolved = True
        elif len(r_devs) == 1:
            target_dev = next(iter(r_devs))
            resolved = True
        else:
            target_dev = None
            resolved = False

        if not resolved:
            unresolved_count += 1
            continue

        rd = (r, target_dev)
        rd_gaps = gaps_by_rd.get(rd)
        if not rd_gaps:
            continue
        rd_gap_ends = gap_ends_by_rd[rd]
        sync_tid = str(ev["host_tid"]) if ev.get("host_tid") is not None else None
        api_name = str(ev.get("api", "cudaStreamSynchronize"))

        ev_direct_us = 0.0
        ev_drain_us = 0.0
        ev_matched = False

        idx = bisect.bisect_right(rd_gap_ends, s_c)
        while idx < len(rd_gaps) and rd_gaps[idx][0] < e_c:
            gs, ge, raw_gs, raw_ge, rtids, rlaunch = rd_gaps[idx]
            # Thread guard: if both sync_tid and resuming kernel tids are known, require a match.
            if sync_tid is not None and rtids and sync_tid not in rtids:
                idx += 1
                continue
            ov_s = max(s_c, gs)
            ov_e = min(e_c, ge)
            if ov_e > ov_s:
                gkey = (rd, idx)
                rem_d = _subtract_intervals([(ov_s, ov_e)], claimed_direct_by_gap[gkey])
                # Drain+refill: sync was already blocking as GPU drained into gap and unblocked inside gap,
                # with resuming kernel launched at/after sync start.
                if s_raw <= raw_gs + 2.0 and e_raw <= raw_ge + 1e-6 and (rlaunch is None or rlaunch >= s_raw - 5.0):
                    dr_iv = [(max(s_c, gs), ge)]
                else:
                    dr_iv = [(ov_s, ov_e)]
                rem_r = _subtract_intervals(dr_iv, claimed_drain_by_gap[gkey])

                d_add = sum(b - a for a, b in rem_d)
                r_add = sum(b - a for a, b in rem_r)
                if d_add > 0.0:
                    claimed_direct_by_gap[gkey] = _merge_intervals(claimed_direct_by_gap[gkey] + rem_d)
                    ev_direct_us += d_add
                    ev_matched = True
                if r_add > 0.0:
                    claimed_drain_by_gap[gkey] = _merge_intervals(claimed_drain_by_gap[gkey] + rem_r)
                    ev_drain_us += r_add
                    ev_matched = True
            idx += 1

        if not ev_matched:
            continue

        bubble_sync_count += 1
        arec = api_acc.get(api_name)
        if arec is None:
            arec = {"api": api_name, "direct_us": 0.0, "drain_us": 0.0, "count": 0}
            api_acc[api_name] = arec
        arec["direct_us"] += ev_direct_us
        arec["drain_us"] += ev_drain_us
        arec["count"] += 1

        tid_index = cpu_index_by_rank.get(r)
        op_name: str | None = None
        if tid_index is not None:
            cause = _attribute_gap_to_innermost_cpu_op(s_c, e_c, tid_index, sync_tid)
            if cause is not None:
                op_name = cause[0]
                attributed_direct_us += ev_direct_us
                attributed_drain_us += ev_drain_us
                orec = op_acc.get(op_name)
                if orec is None:
                    orec = {
                        "op": op_name[:120],
                        "cat": cause[1],
                        "direct_us": 0.0,
                        "drain_us": 0.0,
                        "count": 0,
                        "max_drain_us": 0.0,
                        "ranks": set(),
                    }
                    op_acc[op_name] = orec
                orec["direct_us"] += ev_direct_us
                orec["drain_us"] += ev_drain_us
                orec["count"] += 1
                if ev_drain_us > orec["max_drain_us"]:
                    orec["max_drain_us"] = ev_drain_us
                orec["ranks"].add(r)

        top_bubbles.append(
            {
                "rank": r,
                "device_id": target_dev,
                "api": api_name,
                "cpu_op": op_name[:120] if op_name is not None else None,
                "start_ms": round(s_c / 1e3, 3),
                "sync_dur_ms": round((e_c - s_c) / 1e3, 3),
                "bubble_ms": round(ev_direct_us / 1e3, 3),
                "drain_bubble_ms": round(ev_drain_us / 1e3, 3),
            }
        )

    sync_bubble_us = sum(sum(b - a for a, b in ivs) for ivs in claimed_direct_by_gap.values())
    sync_drain_us = sum(sum(b - a for a, b in ivs) for ivs in claimed_drain_by_gap.values())
    # Clamp strictly against floating-point epsilon so invariants hold mathematically.
    sync_drain_us = min(sync_drain_us, gpu_idle_us)
    sync_bubble_us = min(sync_bubble_us, sync_drain_us)

    n_devs = max(1, len(all_kernels_by_rd))
    n_ranks = max(1, len({r for r, _ in all_kernels_by_rd}))
    limit = max(0, int(top_k))
    by_cpu_op = [
        {
            "op": rec["op"],
            "cat": rec["cat"],
            "bubble_ms": round(rec["direct_us"] / 1e3, 3),
            "drain_bubble_ms": round(rec["drain_us"] / 1e3, 3),
            "drain_bubble_per_rank_ms": round(rec["drain_us"] / n_devs / 1e3, 3),
            "count": int(rec["count"]),
            "max_drain_ms": round(rec["max_drain_us"] / 1e3, 3),
            "ranks": sorted(rec["ranks"]),
        }
        for rec in sorted(op_acc.values(), key=lambda x: (x["drain_us"], x["direct_us"], x["op"]), reverse=True)[:limit]
    ]
    by_api = [
        {
            "api": rec["api"],
            "bubble_ms": round(rec["direct_us"] / 1e3, 3),
            "drain_bubble_ms": round(rec["drain_us"] / 1e3, 3),
            "count": int(rec["count"]),
        }
        for rec in sorted(api_acc.values(), key=lambda x: (x["drain_us"], x["direct_us"]), reverse=True)
    ]
    top_bubbles.sort(key=lambda x: (x["drain_bubble_ms"], x["bubble_ms"]), reverse=True)

    return {
        "applicable": True,
        "rank_count": n_ranks,
        "gpu_idle_ms": round(gpu_idle_us / 1e3, 3),
        "gpu_idle_per_rank_ms": round(gpu_idle_us / n_devs / 1e3, 3),
        "total_stream_sync_count": in_window_sync_count,
        "bubble_sync_count": bubble_sync_count,
        "unresolved_sync_bubble_count": unresolved_count,
        "sync_bubble_ms": round(sync_bubble_us / 1e3, 3),
        "sync_bubble_per_rank_ms": round(sync_bubble_us / n_devs / 1e3, 3),
        "sync_drain_bubble_ms": round(sync_drain_us / 1e3, 3),
        "sync_drain_bubble_per_rank_ms": round(sync_drain_us / n_devs / 1e3, 3),
        "attributed_bubble_ms": round(min(attributed_direct_us, sync_bubble_us) / 1e3, 3),
        "attributed_drain_bubble_ms": round(min(attributed_drain_us, sync_drain_us) / 1e3, 3),
        "by_cpu_op": by_cpu_op,
        "by_api": by_api,
        "top_bubbles": top_bubbles[:limit],
    }


# ---------- Pass 10: Coarse timeline buckets & per-rank summary (Visualizations) ----------

def _accumulate_merged_to_bins(
    merged: list[tuple[float, float]],
    lo_us: float,
    bin_us: float,
    num_bins: int,
) -> list[float]:
    """Project non-overlapping intervals [s, e] onto fixed-width bins; values strictly in [0.0, 1.0]."""
    out = [0.0] * num_bins
    if not merged or bin_us <= 0.0:
        return out
    inv_bin = 1.0 / bin_us
    hi_limit = lo_us + bin_us * num_bins
    for s, e in merged:
        cs = max(s, lo_us)
        ce = min(e, hi_limit)
        if ce <= cs:
            continue
        b0 = max(0, min(num_bins - 1, int((cs - lo_us) * inv_bin)))
        b1 = max(0, min(num_bins - 1, int((ce - lo_us) * inv_bin)))
        for b in range(b0, b1 + 1):
            bs = lo_us + b * bin_us
            be = bs + bin_us
            ov = min(ce, be) - max(cs, bs)
            if ov > 0.0:
                out[b] += ov * inv_bin
    for i in range(num_bins):
        if out[i] > 1.0:
            out[i] = 1.0
    return out


def timeline_buckets(
    inst: ExecutionInstance,
    *,
    num_bins: int = 250,
    window_s: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Coarse time-bucketed GPU activity strip for macro visualization (<25 KB JSON).

    Each bin stores ``[compute, comm, h2d, d2h, idle]`` fractions strictly in ``[0, 1]``
    derived from per-``(rank, device_id)`` merged intervals (never double-counting
    concurrent streams).
    """
    num_bins = max(10, min(int(num_bins), 1000))
    if not inst.kernels:
        return {
            "applicable": False,
            "num_bins": num_bins,
            "span_ms": 0.0,
            "bin_ms": 0.0,
            "t0_us": 0.0,
            "ranks": [],
            "fields": ["compute", "comm", "h2d", "d2h", "idle"],
            "global": [],
            "per_rank": {},
            "note": "no KernelIR events present",
        }

    t_min = min(k.start_us for k in inst.kernels)
    t_max = max(k.end_us for k in inst.kernels)
    if window_s is not None:
        lo_us = t_min + float(window_s[0]) * 1e6
        hi_us = t_min + float(window_s[1]) * 1e6
    else:
        lo_us = t_min
        hi_us = t_max

    span_us = hi_us - lo_us
    if span_us <= 0.0:
        return {
            "applicable": False,
            "num_bins": num_bins,
            "span_ms": 0.0,
            "bin_ms": 0.0,
            "t0_us": round(lo_us, 3),
            "ranks": [],
            "fields": ["compute", "comm", "h2d", "d2h", "idle"],
            "global": [],
            "per_rank": {},
            "note": "empty window span",
        }

    bin_us = span_us / num_bins
    # Group intervals per (rank, device_id) so each GPU device contributes bounded [0, 1] occupancy.
    dev_comp: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    dev_comm: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    dev_h2d: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    dev_d2h: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    dev_active: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    devices_seen: set[tuple[int, int | None]] = set()

    for k in inst.kernels:
        if k.end_us <= lo_us or k.start_us >= hi_us:
            continue
        cs = max(k.start_us, lo_us)
        ce = min(k.end_us, hi_us)
        if ce <= cs:
            continue
        dev_key = (k.rank, k.device_id)
        devices_seen.add(dev_key)
        dev_active[dev_key].append((cs, ce))
        if k.is_comm:
            dev_comm[dev_key].append((cs, ce))
        elif k.is_memcpy:
            if k.memcpy_dir == "HtoD":
                dev_h2d[dev_key].append((cs, ce))
            elif k.memcpy_dir == "DtoH":
                dev_d2h[dev_key].append((cs, ce))
            else:
                dev_comp[dev_key].append((cs, ce))
        else:
            dev_comp[dev_key].append((cs, ce))

    if not devices_seen:
        return {
            "applicable": False,
            "num_bins": num_bins,
            "span_ms": round(span_us / 1e3, 3),
            "bin_ms": round(bin_us / 1e3, 3),
            "t0_us": round(lo_us, 3),
            "ranks": [],
            "fields": ["compute", "comm", "h2d", "d2h", "idle"],
            "global": [],
            "per_rank": {},
            "note": "no kernels in requested window",
        }

    rank_to_devs: dict[int, list[tuple[int, int | None]]] = defaultdict(list)
    for dk in sorted(devices_seen, key=lambda x: (x[0], (0, x[1]) if x[1] is not None else (1, 0))):
        rank_to_devs[dk[0]].append(dk)

    # Accumulate per-device binned occupancies.
    g_sum = [[0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(num_bins)]
    total_devs = len(devices_seen)
    per_rank_bins: dict[str, list[list[float]]] = {}

    for r in sorted(rank_to_devs):
        dlist = rank_to_devs[r]
        r_sum = [[0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(num_bins)]
        for dk in dlist:
            b_comp = _accumulate_merged_to_bins(_merge_intervals(dev_comp.get(dk, [])), lo_us, bin_us, num_bins)
            b_comm = _accumulate_merged_to_bins(_merge_intervals(dev_comm.get(dk, [])), lo_us, bin_us, num_bins)
            b_h2d = _accumulate_merged_to_bins(_merge_intervals(dev_h2d.get(dk, [])), lo_us, bin_us, num_bins)
            b_d2h = _accumulate_merged_to_bins(_merge_intervals(dev_d2h.get(dk, [])), lo_us, bin_us, num_bins)
            b_act = _accumulate_merged_to_bins(_merge_intervals(dev_active.get(dk, [])), lo_us, bin_us, num_bins)
            for i in range(num_bins):
                idle_v = max(0.0, 1.0 - b_act[i])
                vals = (b_comp[i], b_comm[i], b_h2d[i], b_d2h[i], idle_v)
                for j in range(5):
                    r_sum[i][j] += vals[j]
                    g_sum[i][j] += vals[j]
        nd = float(len(dlist))
        per_rank_bins[str(r)] = [
            [round(r_sum[i][j] / nd, 4) for j in range(5)]
            for i in range(num_bins)
        ]

    global_bins = [
        [round(g_sum[i][j] / float(total_devs), 4) for j in range(5)]
        for i in range(num_bins)
    ]

    return {
        "applicable": True,
        "num_bins": num_bins,
        "span_ms": round(span_us / 1e3, 3),
        "bin_ms": round(bin_us / 1e3, 3),
        "t0_us": round(lo_us, 3),
        "ranks": sorted(rank_to_devs),
        "fields": ["compute", "comm", "h2d", "d2h", "idle"],
        "global": global_bins,
        "per_rank": per_rank_bins,
    }


def per_rank_summary(
    inst: ExecutionInstance,
    *,
    window_s: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    """Compact per-rank utilization, communication wait/body, and DMA breakdown."""
    ranks = sorted({n.rank for n in inst.nodes.values()} | {k.rank for k in inst.kernels})
    if not ranks:
        return []

    if inst.kernels:
        t_min = min(k.start_us for k in inst.kernels)
        t_max = max(k.end_us for k in inst.kernels)
    else:
        valid_nodes = [n for n in inst.nodes.values() if n.is_valid]
        if not valid_nodes:
            return []
        t_min = min(n.start_us for n in valid_nodes)  # type: ignore[type-var]
        t_max = max(n.end_us for n in valid_nodes)  # type: ignore[type-var]

    if window_s is not None:
        lo_us = t_min + float(window_s[0]) * 1e6
        hi_us = t_min + float(window_s[1]) * 1e6
    else:
        lo_us = t_min
        hi_us = t_max
    span_us = max(0.0, hi_us - lo_us)

    # Aggregate KernelIR intervals per (rank, device_id)
    dev_active: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    dev_comp: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    dev_h2d: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    dev_d2h: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    k_cnt: dict[int, int] = defaultdict(int)
    devs_by_rank: dict[int, set[int | None]] = defaultdict(set)

    for k in inst.kernels:
        if k.end_us <= lo_us or k.start_us >= hi_us:
            continue
        cs = max(k.start_us, lo_us)
        ce = min(k.end_us, hi_us)
        if ce <= cs:
            continue
        did = k.device_id
        devs_by_rank[k.rank].add(did)
        k_cnt[k.rank] += 1
        dk = (k.rank, did)
        dev_active[dk].append((cs, ce))
        if k.is_memcpy:
            if k.memcpy_dir == "HtoD":
                dev_h2d[dk].append((cs, ce))
            elif k.memcpy_dir == "DtoH":
                dev_d2h[dk].append((cs, ce))
        elif not k.is_comm:
            dev_comp[dk].append((cs, ce))

    # Aggregate OperationIR comm wait/body per rank
    op_cnt: dict[int, int] = defaultdict(int)
    comm_raw_us: dict[int, float] = defaultdict(float)
    comm_wait_us: dict[int, float] = defaultdict(float)
    comm_body_us: dict[int, float] = defaultdict(float)
    node_active_by_rank: dict[int, list[tuple[float, float]]] = defaultdict(list)
    node_comp_by_rank: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for n in inst.nodes.values():
        if not n.is_valid:
            continue
        ns = n.start_us or 0.0
        ne = n.end_us or 0.0
        if ne <= lo_us or ns >= hi_us:
            continue
        cs = max(ns, lo_us)
        ce = min(ne, hi_us)
        if ce <= cs:
            continue
        op_cnt[n.rank] += 1
        node_active_by_rank[n.rank].append((cs, ce))
        if n.comm_semantics.carries_comm():
            dur = ce - cs
            comm_raw_us[n.rank] += dur
            if n.rendezvous_us is not None:
                rv = max(ns, min(ne, float(n.rendezvous_us)))
                w_in = max(0.0, min(rv, ce) - max(ns, cs))
                b_in = max(0.0, min(ne, ce) - max(rv, cs))
                comm_wait_us[n.rank] += w_in
                comm_body_us[n.rank] += b_in
            elif n.barrier_wait_us is not None and n.comm_body_us is not None and (ne - ns) > 0:
                scale = dur / (ne - ns)
                comm_wait_us[n.rank] += max(0.0, n.barrier_wait_us * scale)
                comm_body_us[n.rank] += max(0.0, n.comm_body_us * scale)
            else:
                comm_body_us[n.rank] += dur
        elif not n.meta.get("is_memcpy"):
            node_comp_by_rank[n.rank].append((cs, ce))

    def _merged_len(ivs: list[tuple[float, float]]) -> float:
        return sum(e - s for s, e in _merge_intervals(ivs))

    rows: list[dict[str, Any]] = []
    for r in ranks:
        dids = sorted(devs_by_rank.get(r, ()), key=lambda d: (0, d) if d is not None else (1, 0))
        if dids:
            busy_u = sum(_merged_len(dev_active[(r, d)]) for d in dids) / len(dids)
            comp_u = sum(_merged_len(dev_comp[(r, d)]) for d in dids) / len(dids)
            h2d_u = sum(_merged_len(dev_h2d[(r, d)]) for d in dids) / len(dids)
            d2h_u = sum(_merged_len(dev_d2h[(r, d)]) for d in dids) / len(dids)
        else:
            busy_u = _merged_len(node_active_by_rank.get(r, []))
            comp_u = _merged_len(node_comp_by_rank.get(r, []))
            h2d_u = 0.0
            d2h_u = 0.0
        idle_u = max(0.0, span_us - busy_u)
        rows.append(
            {
                "rank": r,
                "busy_ms": round(busy_u / 1e3, 3),
                "idle_ms": round(idle_u / 1e3, 3),
                "busy_pct": round(100.0 * busy_u / span_us, 2) if span_us > 0.0 else 0.0,
                "compute_ms": round(comp_u / 1e3, 3),
                "comm_raw_ms": round(comm_raw_us.get(r, 0.0) / 1e3, 3),
                "barrier_wait_ms": round(comm_wait_us.get(r, 0.0) / 1e3, 3),
                "comm_body_ms": round(comm_body_us.get(r, 0.0) / 1e3, 3),
                "h2d_ms": round(h2d_u / 1e3, 3),
                "d2h_ms": round(d2h_u / 1e3, 3),
                "kernel_count": k_cnt.get(r, 0),
                "op_count": op_cnt.get(r, 0),
            }
        )
    return rows


# ---------- Pass 11: Exact Wall-Clock Overlap + Phase & Module GPU Breakdown ----------

def _intersect_merged(
    a: list[tuple[float, float]], b: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Return sorted disjoint intersection of two merged interval lists in O(|a|+|b|)."""
    out: list[tuple[float, float]] = []
    i = j = 0
    na, nb = len(a), len(b)
    while i < na and j < nb:
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _subtract_merged(
    a: list[tuple[float, float]], b: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Return sorted disjoint difference ``a \\ b`` of two merged interval lists in O(|a|+|b|)."""
    if not a or not b:
        return list(a)
    out: list[tuple[float, float]] = []
    j = 0
    nb = len(b)
    for sa, ea in a:
        cur = sa
        while j < nb and b[j][1] <= cur:
            j += 1
        k = j
        while k < nb and b[k][0] < ea:
            if b[k][0] > cur:
                out.append((cur, b[k][0]))
            cur = max(cur, b[k][1])
            if cur >= ea:
                break
            k += 1
        if cur < ea:
            out.append((cur, ea))
    return out


def _intervals_len(ivs: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in ivs)


def _classify_phase_from_scopes(scopes: list[str], kname_low: str, kcat: str) -> str:
    joined = " | ".join(s.lower() for s in scopes)
    if (
        "rsi:phase=opt" in joined
        or "optimizer.step" in joined
        or "muon" in joined
        or "fusedadam" in joined
        or "multi_tensor_adam" in kname_low
        or "muon" in kname_low
    ):
        return "Optimizer Step"
    if (
        "rsi:phase=bwd" in joined
        or "rsi:phase=recompute" in joined
        or "rsi:phase=grad_sync" in joined
        or "checkpointfunctionbackward" in joined
        or "autograd::engine" in joined
        or "backward" in joined
        or "_bwd" in kname_low
        or "bwd_" in kname_low
    ):
        return "Backward (incl. Recompute)"
    if (
        "rsi:phase=fwd" in joined
        or "checkpointfunction" in joined
        or "forward" in joined
        or "_fwd" in kname_low
        or "fwd_" in kname_low
    ):
        return "Forward"
    if kcat in ("Memcpy_DtoH", "Memcpy_HtoD"):
        return "Offload / DMA"
    return "Other / Unattributed"


def _classify_module_from_kernel(scopes: list[str], kname: str, kcat: str, is_comm: bool, is_memcpy: bool, pg_hint: str) -> str:
    joined = " | ".join(s.lower() for s in scopes)
    kl = kname.lower()
    pgl = pg_hint.lower()

    if "rsi:phase=opt" in joined or "optimizer.step" in joined or "muon" in joined or "fusedadam" in joined or "multi_tensor_adam" in kl or "muon" in kl:
        return "Optimizer (Muon / Adam)"
    if "rsi:mod=attn" in joined or "qsa" in joined or "gqa_" in kl or "qsa_" in kl or "indexer" in kl or kcat == "QSA/Attn":
        return "QSA / Sparse Attention"
    if "rsi:mod=gdn" in joined or "gdn" in joined or "fla" in joined or "gdn" in kl or "fla" in kl or kcat == "GDN/FLA":
        return "GDN / Linear Attention"
    if (
        "rsi:mod=moe" in joined
        or "sonicsortedexperts" in joined
        or "dedup" in joined
        or "moe" in joined
        or "expert" in pgl
        or kcat == "MoE"
        or "sonic" in kl
        or "dedup" in kl
        or "quack" in kl
    ):
        return "MoE Experts & A2A"
    if "engram" in joined or "engram" in kl:
        return "Engram"
    if "rsi:mod=norm" in joined or "fusedgr" in joined or "gatedresidual" in joined or kcat == "Norm":
        return "GatedResidual / Norm"
    if "rsi:mod=loss" in joined or kcat == "CrossEntropy" or "cross_entropy" in kl:
        return "Loss / CrossEntropy"
    if "rsi:mod=mlp" in joined and not is_comm and not is_memcpy:
        return "Dense GEMM / Linear"
    if is_comm or kcat == "Comm":
        if "context_parallel" in pgl:
            return "CP Collective Comm"
        if "data_parallel" in pgl:
            return "DP Grad Sync Comm"
        return "Collective Comm (Other)"
    if is_memcpy or kcat in ("Memcpy_DtoH", "Memcpy_HtoD", "Memcpy_DtoD", "Memset"):
        return "Offload / Memory Copy (DMA)"
    if kcat == "GEMM/FP8":
        return "Dense GEMM / Linear"
    if kcat == "Elementwise/Mem":
        return "Elementwise / Memory"
    return "Other"


def _pick_display_cpu_scope(scopes: list[str]) -> str | None:
    """Pick the most informative enclosing PyTorch module / autograd scope."""
    if not scopes:
        return None
    # Prefer autograd / custom module / optimizer scopes over generic aten:: wrappers
    for s in reversed(scopes):
        sl = s.lower()
        if sl.startswith(("aten::", "c10d::", "cuda", "record_param_comms")):
            continue
        if sl.startswith("profilerstep#"):
            continue
        return s
    for s in reversed(scopes):
        if not s.lower().startswith("profilerstep#"):
            return s
    return scopes[-1]


def module_and_overlap_breakdown(
    inst: ExecutionInstance,
    *,
    window_s: tuple[float, float] | None = None,
    cp_node_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute 100%-conserved wall-clock overlap partition + phase & module GPU breakdown.

    All wall-clock partitions are computed via per-``(rank, device_id)`` exact interval
    algebra so ``compute_only + compute_comm_overlap + compute_dma_overlap +
    comm_only_exposed + dma_only_exposed + gpu_idle == span_ms`` strictly holds.
    """
    if not inst.kernels:
        return {
            "applicable": False,
            "wall_overlap": {},
            "phase_breakdown": [],
            "module_breakdown": [],
            "cpu_scope_breakdown": [],
            "note": "no KernelIR events present",
        }

    t_min = min(k.start_us for k in inst.kernels)
    t_max = max(k.end_us for k in inst.kernels)
    if window_s is not None:
        lo_us = t_min + float(window_s[0]) * 1e6
        hi_us = t_min + float(window_s[1]) * 1e6
    else:
        lo_us = t_min
        hi_us = t_max
    span_us = max(0.0, hi_us - lo_us)
    if span_us <= 0.0:
        return {
            "applicable": False,
            "wall_overlap": {},
            "phase_breakdown": [],
            "module_breakdown": [],
            "cpu_scope_breakdown": [],
            "note": "empty window span",
        }

    # Build exact O((K + M) log M) sweep-line enclosing CPU-op & phase-range lookup
    # (no scanned < 128 truncation, and covers ranks that have phase_ranges without cpu_op spans).
    cpu_spans_raw = inst.metadata.get("cpu_op_spans_by_rank") or {}
    phase_raw = inst.metadata.get("phase_ranges_by_rank") or {}
    spans_by_rt: dict[tuple[int, str], list[tuple[float, float, str]]] = {}
    spans_by_r: dict[int, list[tuple[float, float, str]]] = {}

    meta_ranks: set[int] = set()
    if isinstance(cpu_spans_raw, dict):
        for rk in cpu_spans_raw:
            try:
                meta_ranks.add(int(rk))
            except (TypeError, ValueError):
                continue
    if isinstance(phase_raw, dict):
        for rk in phase_raw:
            try:
                meta_ranks.add(int(rk))
            except (TypeError, ValueError):
                continue

    for r in meta_ranks:
        slist = cpu_spans_raw.get(r, cpu_spans_raw.get(str(r), [])) if isinstance(cpu_spans_raw, dict) else []
        plist = phase_raw.get(r, phase_raw.get(str(r), [])) if isinstance(phase_raw, dict) else []
        phase_items = [(float(ps), float(pe), str(pnm)) for ps, pe, pnm in plist if float(pe) >= float(ps)]
        by_t: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
        all_r: list[tuple[float, float, str]] = list(phase_items)
        for entry in slist:
            s, e, nm, cat, tk = entry
            if cat not in ("cpu_op", "user_annotation"):
                continue
            sf, ef = float(s), float(e)
            if ef < sf:
                continue
            item = (sf, ef, str(nm))
            all_r.append(item)
            if tk is not None:
                by_t[str(tk)].append(item)
        for tk, items in by_t.items():
            merged_t = items + phase_items
            merged_t.sort(key=lambda x: (x[0], -(x[1] - x[0])))
            spans_by_rt[(r, tk)] = merged_t
        if all_r:
            all_r.sort(key=lambda x: (x[0], -(x[1] - x[0])))
            spans_by_r[r] = all_r

    # Filter in-window kernels and batch-resolve enclosing scopes via sweep-line + min-heap.
    active_kernels: list[tuple[Any, float, float, float]] = []
    queries_by_rt: dict[tuple[int, str], list[tuple[float, int]]] = defaultdict(list)
    queries_by_r: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for k in inst.kernels:
        if k.end_us <= lo_us or k.start_us >= hi_us:
            continue
        cs = max(k.start_us, lo_us)
        ce = min(k.end_us, hi_us)
        dur = ce - cs
        if dur <= 0.0:
            continue
        k_idx = len(active_kernels)
        active_kernels.append((k, cs, ce, dur))
        q_ts = k.host_launch_us
        if q_ts is None and k.rank in spans_by_r and not (
            isinstance(cpu_spans_raw, dict) and (k.rank in cpu_spans_raw or str(k.rank) in cpu_spans_raw)
        ):
            # Phase-only traces (e.g. nsys NVTX without runtime correlation): fall back to kernel start_us.
            q_ts = k.start_us
        if q_ts is not None:
            if k.host_tid is not None and (k.rank, k.host_tid) in spans_by_rt:
                queries_by_rt[(k.rank, k.host_tid)].append((float(q_ts), k_idx))
            elif k.rank in spans_by_r:
                queries_by_r[k.rank].append((float(q_ts), k_idx))

    if not active_kernels:
        return {
            "applicable": False,
            "wall_overlap": {},
            "phase_breakdown": [],
            "module_breakdown": [],
            "cpu_scope_breakdown": [],
            "note": "no kernels in requested window",
        }

    scopes_by_kidx: dict[int, list[str]] = {}

    def _run_scope_sweep(
        items: list[tuple[float, float, str]],
        queries: list[tuple[float, int]],
    ) -> None:
        queries.sort(key=lambda x: x[0])
        heap: list[tuple[float, float, int, str]] = []  # (end_us, dur, seq, name)
        sp_idx = 0
        n_sp = len(items)
        for q_ts, k_idx in queries:
            while sp_idx < n_sp and items[sp_idx][0] <= q_ts:
                s, e, nm = items[sp_idx]
                if e >= q_ts:
                    heapq.heappush(heap, (e, e - s, sp_idx, nm))
                sp_idx += 1
            while heap and heap[0][0] < q_ts:
                heapq.heappop(heap)
            if heap:
                active = sorted(((dur, nm) for _e, dur, _i, nm in heap), key=lambda x: x[0], reverse=True)
                scopes_by_kidx[k_idx] = [nm for _, nm in active]

    for rt_key, qlist in queries_by_rt.items():
        _run_scope_sweep(spans_by_rt[rt_key], qlist)
    for r_key, qlist in queries_by_r.items():
        _run_scope_sweep(spans_by_r[r_key], qlist)

    # Part A intervals per (rank, device_id)
    dev_comp: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    dev_comm: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    dev_dma: dict[tuple[int, int | None], list[tuple[float, float]]] = defaultdict(list)
    dev_sum_dur: dict[tuple[int, int | None], float] = defaultdict(float)
    devices_seen: set[tuple[int, int | None]] = set()
    ranks_seen: set[int] = set()

    # Part B/C accumulators: [total_us, comp_us, comm_us, dma_us, cp_us, count]
    phase_acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    mod_acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    scope_acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    l1_acc: dict[str, list[float]] = {k: [0.0, 0.0] for k in taxonomy.L1_KEYS}  # [dur_us, count]
    stream_acc: dict[str, list[float]] = {}  # stream -> [dur_us, count, comm_us, dma_us]
    stream_kernel_dur: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    total_gpu_us = 0.0

    for k_idx, (k, cs, ce, dur) in enumerate(active_kernels):
        dk = (k.rank, k.device_id)
        devices_seen.add(dk)
        ranks_seen.add(k.rank)
        dev_sum_dur[dk] += dur
        total_gpu_us += dur

        if k.is_comm:
            dev_comm[dk].append((cs, ce))
        elif k.is_memcpy:
            dev_dma[dk].append((cs, ce))
        else:
            dev_comp[dk].append((cs, ce))

        l1_key = taxonomy.l1_from_category(k.category)
        if l1_key == "other" and k.category in ("", "Other"):
            l1_key = taxonomy.classify_kernel_l1(k.name, is_comm=k.is_comm, is_memcpy=k.is_memcpy)
        l1_slot = l1_acc[l1_key]
        l1_slot[0] += dur
        l1_slot[1] += 1.0

        srec = stream_acc.get(k.stream)
        if srec is None:
            stream_acc[k.stream] = [dur, 1.0, dur if k.is_comm else 0.0, dur if k.is_memcpy else 0.0]
        else:
            srec[0] += dur
            srec[1] += 1.0
            if k.is_comm:
                srec[2] += dur
            if k.is_memcpy:
                srec[3] += dur
        stream_kernel_dur[k.stream][k.name] += dur

        on_cp = bool(cp_node_ids and k.op_node_id and k.op_node_id in cp_node_ids)
        cp_add = dur if on_cp else 0.0

        node = inst.nodes.get(k.op_node_id) if k.op_node_id else None
        pg_hint = str((node.comm_scope or node.meta.get("pg_domain") or "") if node else "")
        scopes = scopes_by_kidx.get(k_idx, [])
        phase = _classify_phase_from_scopes(scopes, k.name.lower(), k.category)
        mod = _classify_module_from_kernel(scopes, k.name, k.category, k.is_comm, k.is_memcpy, pg_hint)
        disp_scope = _pick_display_cpu_scope(scopes) or f"[{k.category}]"

        c_add = 0.0 if (k.is_comm or k.is_memcpy) else dur
        cm_add = dur if k.is_comm else 0.0
        dm_add = dur if k.is_memcpy else 0.0

        for acc_map, key in ((phase_acc, phase), (mod_acc, mod), (scope_acc, disp_scope)):
            a = acc_map[key]
            a[0] += dur
            a[1] += c_add
            a[2] += cm_add
            a[3] += dm_add
            a[4] += cp_add
            a[5] += 1.0

    if not devices_seen:
        return {
            "applicable": False,
            "wall_overlap": {},
            "phase_breakdown": [],
            "module_breakdown": [],
            "cpu_scope_breakdown": [],
            "note": "no kernels in requested window",
        }

    # Exact Venn partition averaged across all (rank, device_id) slots
    n_devs = float(len(devices_seen))
    n_ranks = float(max(1, len(ranks_seen)))
    comp_only_sum = 0.0
    comp_comm_sum = 0.0
    comp_dma_sum = 0.0
    comm_exp_sum = 0.0
    dma_exp_sum = 0.0
    idle_sum = 0.0
    comm_union_sum = 0.0
    dma_union_sum = 0.0
    dma_ov_all_sum = 0.0
    conc_sum = 0.0

    for dk in devices_seen:
        mc = _merge_intervals(dev_comp.get(dk, []))
        mn = _merge_intervals(dev_comm.get(dk, []))
        md = _merge_intervals(dev_dma.get(dk, []))
        m_nd = _merge_intervals(mn + md)
        m_cn = _merge_intervals(mc + mn)
        m_all = _merge_intervals(mc + mn + md)

        c_only = _intervals_len(_subtract_merged(mc, m_nd))
        c_n = _intervals_len(_intersect_merged(mc, mn))
        c_d_no_n = _intervals_len(_subtract_merged(_intersect_merged(mc, md), mn))
        n_exp = _intervals_len(_subtract_merged(mn, mc))
        d_exp = _intervals_len(_subtract_merged(md, m_cn))
        act_len = _intervals_len(m_all)
        idle_len = max(0.0, span_us - act_len)

        comp_only_sum += c_only
        comp_comm_sum += c_n
        comp_dma_sum += c_d_no_n
        comm_exp_sum += n_exp
        dma_exp_sum += d_exp
        idle_sum += idle_len
        comm_union_sum += _intervals_len(mn)
        dma_union_sum += _intervals_len(md)
        dma_ov_all_sum += _intervals_len(_intersect_merged(mc, md))
        conc_sum += dev_sum_dur[dk] / span_us

    span_ms = span_us / 1e3
    def _to_ms(u: float) -> float:
        return round((u / n_devs) / 1e3, 3)

    def _to_pct(u: float) -> float:
        return round(100.0 * (u / n_devs) / span_us, 2) if span_us > 0 else 0.0

    wall_overlap = {
        "span_ms": round(span_ms, 3),
        "device_count": int(n_devs),
        "compute_only_ms": _to_ms(comp_only_sum),
        "compute_only_pct": _to_pct(comp_only_sum),
        "compute_comm_overlap_ms": _to_ms(comp_comm_sum),
        "compute_comm_overlap_pct": _to_pct(comp_comm_sum),
        "compute_dma_overlap_ms": _to_ms(comp_dma_sum),
        "compute_dma_overlap_pct": _to_pct(comp_dma_sum),
        "comm_only_exposed_ms": _to_ms(comm_exp_sum),
        "comm_only_exposed_pct": _to_pct(comm_exp_sum),
        "dma_only_exposed_ms": _to_ms(dma_exp_sum),
        "dma_only_exposed_pct": _to_pct(dma_exp_sum),
        "gpu_idle_ms": _to_ms(idle_sum),
        "gpu_idle_pct": _to_pct(idle_sum),
        "gpu_busy_pct": round(100.0 - _to_pct(idle_sum), 2),
        "comm_total_union_ms": _to_ms(comm_union_sum),
        "comm_overlap_ratio_pct": round(100.0 * comp_comm_sum / comm_union_sum, 2) if comm_union_sum > 0 else 0.0,
        "dma_total_union_ms": _to_ms(dma_union_sum),
        "dma_overlap_ratio_pct": round(100.0 * dma_ov_all_sum / dma_union_sum, 2) if dma_union_sum > 0 else 0.0,
        "stream_concurrency_x": round(conc_sum / n_devs, 2),
    }

    def _format_rows(acc: dict[str, list[float]], key_name: str, limit: int | None = None) -> list[dict[str, Any]]:
        denom = max(total_gpu_us, 1e-6)
        step_denom = max(span_us, 1e-6)
        rows = []
        for name, v in sorted(acc.items(), key=lambda kv: kv[1][0], reverse=True):
            per_rk_us = v[0] / n_ranks
            rows.append(
                {
                    key_name: name,
                    "per_rank_ms": round(per_rk_us / 1e3, 3),
                    "pct_of_gpu": round(100.0 * v[0] / denom, 2),
                    "pct_of_step": round(100.0 * per_rk_us / step_denom, 2),
                    "compute_ms": round((v[1] / n_ranks) / 1e3, 3),
                    "comm_ms": round((v[2] / n_ranks) / 1e3, 3),
                    "dma_ms": round((v[3] / n_ranks) / 1e3, 3),
                    "on_cp_ms": round(v[4] / 1e3, 3),
                    "count": int(v[5]),
                }
            )
        return rows[:limit] if limit is not None else rows

    denom_gpu = max(total_gpu_us, 1e-6)
    denom_span = max(span_us * n_devs, 1e-6)
    l1_categories_out = [
        {
            "key": c["key"],
            "label_en": c["label_en"],
            "label_zh": c["label_zh"],
            "total_ms": round((l1_acc[c["key"]][0] / n_ranks) / 1e3, 3),
            "pct_of_span": round(100.0 * l1_acc[c["key"]][0] / denom_span, 2),
            "pct_of_gpu": round(100.0 * l1_acc[c["key"]][0] / denom_gpu, 2),
            "count": int(l1_acc[c["key"]][1]),
        }
        for c in taxonomy.L1_CATEGORIES
    ]
    streams_out = []
    for st, v in sorted(stream_acc.items(), key=lambda kv: kv[1][0], reverse=True)[:16]:
        if v[0] > 0.0 and v[2] >= 0.5 * v[0]:
            st_role = "COMM"
        elif v[0] > 0.0 and v[3] >= 0.5 * v[0]:
            st_role = "DMA"
        else:
            st_role = "compute"
        kdurs = stream_kernel_dur.get(st)
        top_k_name = max(kdurs.items(), key=lambda kv: (kv[1], kv[0]))[0] if kdurs else ""
        streams_out.append(
            {
                "stream": st,
                "role": st_role,
                "kernels": int(v[1]),
                "gpu_time_ms": round((v[0] / n_ranks) / 1e3, 3),
                "top_kernel": str(top_k_name)[:120],
            }
        )

    return {
        "applicable": True,
        "wall_overlap": wall_overlap,
        "phase_breakdown": _format_rows(phase_acc, "phase"),
        "module_breakdown": _format_rows(mod_acc, "module"),
        "cpu_scope_breakdown": _format_rows(scope_acc, "scope", limit=18),
        "l1_categories": l1_categories_out,
        "streams": streams_out,
    }


# ---------- Pass 12: NVIDIA-Style Multi-Stream / Multi-Rank Overlap Swimlane ----------

def _merge_tagged_spans(
    spans: list[tuple[float, float, int]],
    gap_us: float,
    max_spans: int,
) -> list[list[float | int]]:
    """Coalesce adjacent same-tag intervals within ``gap_us`` and cap count by adaptive gap."""
    valid = [(s, e, tag) for s, e, tag in spans if e > s]
    if not valid:
        return []
    ordered = sorted(valid, key=lambda x: (x[0], x[1]))

    def _coalesce(g: float) -> list[tuple[float, float, int]]:
        out: list[tuple[float, float, int]] = [ordered[0]]
        for s, e, tag in ordered[1:]:
            ps, pe, ptag = out[-1]
            if tag == ptag and s <= pe + g:
                if e > pe:
                    out[-1] = (ps, e, ptag)
            elif s < pe:
                # Overlapping different-tag span: keep earlier dominant end or append tail
                if e > pe:
                    out.append((pe, e, tag))
            else:
                out.append((s, e, tag))
        return out

    cur_gap = max(0.0, gap_us)
    merged = _coalesce(cur_gap)
    span_total = max(merged[-1][1] - merged[0][0], 250_000.0)
    # Adaptively widen merge gap if count exceeds budget (never prematurely aborting or chopping the timeline tail).
    while len(merged) > max_spans and cur_gap < span_total:
        cur_gap = max(cur_gap * 2.0, 200.0)
        min_keep = cur_gap * 0.15
        filt = [x for x in merged if (x[1] - x[0]) >= min_keep]
        if not filt:
            break
        nxt: list[tuple[float, float, int]] = [filt[0]]
        for s, e, tag in filt[1:]:
            ps, pe, ptag = nxt[-1]
            if tag == ptag and s <= pe + cur_gap:
                if e > pe:
                    nxt[-1] = (ps, e, ptag)
            elif s <= pe + cur_gap * 0.25 and (e - s) < (pe - ps) * 0.25:
                if e > pe:
                    nxt[-1] = (ps, e, ptag)
            else:
                nxt.append((s, e, tag))
        merged = nxt

    if len(merged) > max_spans:
        # Preserve full-timeline coverage by keeping the longest span in each uniform slice.
        n_m = len(merged)
        kept: list[tuple[float, float, int]] = []
        for k in range(max_spans):
            lo_i = (k * n_m) // max_spans
            hi_i = ((k + 1) * n_m) // max_spans
            if hi_i > lo_i:
                best = max(range(lo_i, hi_i), key=lambda i: merged[i][1] - merged[i][0])
                kept.append(merged[best])
        merged = kept

    return [[round(s / 1e3, 2), round(e / 1e3, 2), int(tag)] for s, e, tag in merged]


def _merge_plain_spans(
    spans: list[tuple[float, float]],
    gap_us: float,
    max_spans: int,
) -> list[list[float]]:
    merged = _merge_intervals(spans)
    if not merged:
        return []
    cur_gap = max(0.0, gap_us)

    def _join(ivs: list[tuple[float, float]], g: float) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = [ivs[0]]
        for s, e in ivs[1:]:
            ps, pe = out[-1]
            if s <= pe + g:
                out[-1] = (ps, max(pe, e))
            else:
                out.append((s, e))
        return out

    merged = _join(merged, cur_gap)
    span_total = max(merged[-1][1] - merged[0][0], 250_000.0)
    while len(merged) > max_spans and cur_gap < span_total:
        cur_gap = max(cur_gap * 2.0, 200.0)
        merged = _join(merged, cur_gap)
    if len(merged) > max_spans:
        n_m = len(merged)
        kept_p: list[tuple[float, float]] = []
        for k in range(max_spans):
            lo_i = (k * n_m) // max_spans
            hi_i = ((k + 1) * n_m) // max_spans
            if hi_i > lo_i:
                best = max(range(lo_i, hi_i), key=lambda i: merged[i][1] - merged[i][0])
                kept_p.append(merged[best])
        merged = kept_p
    return [[round(s / 1e3, 2), round(e / 1e3, 2)] for s, e in merged]


def _build_overlap_strip(
    mc: list[tuple[float, float]],
    mn_wait: list[tuple[float, float]],
    mn_body: list[tuple[float, float]],
    md: list[tuple[float, float]],
    lo_us: float,
    max_spans: int = 500,
) -> list[list[float | int]]:
    """Build exact 1D non-overlapping timeline projection:
      0 = Pure Compute
      1 = Compute ∩ Comm Overlap
      2 = Compute ∩ DMA Overlap
      3 = Exposed Comm Body
      4 = Exposed Comm Barrier Wait
      5 = Exposed DMA
    """
    pts: set[float] = set()
    for ivs in (mc, mn_wait, mn_body, md):
        for s, e in ivs:
            pts.add(s)
            pts.add(e)
    if len(pts) < 2:
        return []
    xs = sorted(pts)

    def _active_flags(ivs: list[tuple[float, float]]) -> list[bool]:
        flags = [False] * (len(xs) - 1)
        idx = 0
        n_seg = len(flags)
        for s, e in ivs:
            while idx < n_seg and xs[idx + 1] <= s:
                idx += 1
            j = idx
            while j < n_seg and xs[j] < e:
                if xs[j + 1] > s:
                    flags[j] = True
                j += 1
        return flags

    fc = _active_flags(mc)
    fw = _active_flags(mn_wait)
    fb = _active_flags(mn_body)
    fd = _active_flags(md)

    tagged: list[tuple[float, float, int]] = []
    for i in range(len(xs) - 1):
        c, w, b, d = fc[i], fw[i], fb[i], fd[i]
        if not (c or w or b or d):
            continue
        if c and (w or b):
            st = 1
        elif c and d:
            st = 2
        elif c:
            st = 0
        elif b:
            st = 3
        elif w:
            st = 4
        else:
            st = 5
        tagged.append((xs[i] - lo_us, xs[i + 1] - lo_us, st))

    return _merge_tagged_spans(tagged, gap_us=150.0, max_spans=max_spans)


def overlap_swimlane(
    inst: ExecutionInstance,
    *,
    window_s: tuple[float, float] | None = None,
    max_spans_per_lane: int = 180,
    has_live_index: bool = False,
) -> dict[str, Any]:
    """Build ``swimlane.v2`` multi-stream & multi-rank overlap swimlane payload (Contract B).

    Provides:
      - ``minimap``: full-step density strips + contiguous phase bands + <=24 top barriers.
      - ``focus_window`` & ``focus``: auto-selected ~1000ms high-value window with crisp
        unmerged labeled compute/comm/DMA blocks, exact ``rv_ms`` rendezvous split, and
        0..5 overlap states (``0=idle..5=dma_exposed``).
      - ``overview_per_rank``: compact full-step fallback (``<=180`` spans/lane) for offline HTML.
      - ``phase_bookmarks``: contiguous deduplicated phase bands.
      - Compact backward-compat v1 keys (``span_ms``, ``lanes``, ``barriers``, ``pg_names``).
    """
    if not inst.kernels and not inst.nodes:
        return {"applicable": False, "schema": "swimlane.v2", "note": "no events present"}

    if inst.kernels:
        t_min = min(k.start_us for k in inst.kernels)
        t_max = max(k.end_us for k in inst.kernels)
    else:
        vnodes = [n for n in inst.nodes.values() if n.is_valid]
        if not vnodes:
            return {"applicable": False, "schema": "swimlane.v2", "note": "no valid nodes"}
        t_min = min(n.start_us for n in vnodes)  # type: ignore[type-var]
        t_max = max(n.end_us for n in vnodes)  # type: ignore[type-var]

    if window_s is not None:
        lo_us = t_min + float(window_s[0]) * 1e6
        hi_us = t_min + float(window_s[1]) * 1e6
    else:
        lo_us = t_min
        hi_us = t_max
    span_us = max(0.0, hi_us - lo_us)
    if span_us <= 0.0:
        return {"applicable": False, "schema": "swimlane.v2", "note": "empty window"}

    span_ms = span_us / 1e3
    ranks = sorted({n.rank for n in inst.nodes.values()} | {k.rank for k in inst.kernels})
    n_ranks = len(ranks)

    pg_names: list[str] = []
    pg_to_idx: dict[str, int] = {}

    def _pg_idx(name: str) -> int:
        nm = name or "Comm"
        if nm not in pg_to_idx:
            pg_to_idx[nm] = len(pg_names)
            pg_names.append(nm)
        return pg_to_idx[nm]

    # Pre-identify collective stragglers & barriers across [lo_us, hi_us]
    straggler_nids: set[str] = set()
    barriers_v2_all: list[tuple[float, dict[str, Any], list[Any]]] = []
    if not inst.flags.get("clock_unaligned_no_rendezvous"):
        for cid, members in inst.collectives.items():
            vmem = [inst.nodes[m] for m in members if m in inst.nodes and inst.nodes[m].is_valid]
            if len(vmem) < 2:
                continue
            strag_node = max(vmem, key=lambda m: (float(m.start_us or 0.0), -m.rank))
            straggler_nids.add(strag_node.node_id)
            rv_us = float(strag_node.start_us or 0.0)
            if rv_us < lo_us or rv_us > hi_us:
                continue
            earliest_us = min(float(m.start_us or 0.0) for m in vmem)
            end_us = max(float(m.end_us or rv_us) for m in vmem)
            max_wait = max(float(m.barrier_wait_us or 0.0) for m in vmem)
            mean_body = sum(float(m.comm_body_us or 0.0) for m in vmem) / len(vmem)
            sample = vmem[0]
            pg = str(sample.meta.get("pg_label") or sample.comm_scope or sample.meta.get("pg_domain") or "Comm")
            op_name = str(sample.meta.get("nccl_op") or sample.op or "Comm")
            pidx = _pg_idx(pg)
            score = max_wait * 1.5 + mean_body
            rv_ms = round((rv_us - lo_us) / 1e3, 3)
            b_dict = {
                "t_ms": rv_ms,
                "start_ms": round(max(0.0, earliest_us - lo_us) / 1e3, 3),
                "end_ms": round(min(span_us, end_us - lo_us) / 1e3, 3),
                "wait_ms": round(max_wait / 1e3, 3),
                "dur_ms": round(mean_body / 1e3, 3),
                "op": op_name,
                "pg": pg,
                "straggler_rank": int(strag_node.rank),
                "straggler_arrive_ms": rv_ms,
            }
            b_v1 = [round(rv_ms, 2), pidx, str(sample.op), round(max_wait / 1e3, 2), round(mean_body / 1e3, 2), int(strag_node.rank)]
            barriers_v2_all.append((score, b_dict, b_v1))

    # Collect per-rank compute / dma blocks (relative to lo_us)
    r_comp_v2: dict[int, list[tuple[float, float, str, str, str, str]]] = defaultdict(list)
    r_comp_raw: dict[int, list[tuple[float, float]]] = defaultdict(list)
    r_h2d_v2: dict[int, list[tuple[float, float, str, str, str]]] = defaultdict(list)
    r_d2h_v2: dict[int, list[tuple[float, float, str, str, str]]] = defaultdict(list)
    r_h2d_raw: dict[int, list[tuple[float, float]]] = defaultdict(list)
    r_d2h_raw: dict[int, list[tuple[float, float]]] = defaultdict(list)
    r_dma_raw: dict[int, list[tuple[float, float]]] = defaultdict(list)
    # Compact v1 mirrors
    cat_v1_list = ["QSA/Attn", "GEMM/FP8", "GDN/FLA", "MoE", "Norm", "Elementwise/Mem", "CrossEntropy", "Other"]
    cat_v1_idx = {c: i for i, c in enumerate(cat_v1_list)}
    r_comp_v1: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
    r_h2d_v1: dict[int, list[tuple[float, float]]] = defaultdict(list)
    r_d2h_v1: dict[int, list[tuple[float, float]]] = defaultdict(list)

    if inst.kernels:
        for k in inst.kernels:
            if k.end_us <= lo_us or k.start_us >= hi_us or k.is_comm:
                continue
            cs = max(k.start_us, lo_us)
            ce = min(k.end_us, hi_us)
            if ce <= cs:
                continue
            s_rel, e_rel = cs - lo_us, ce - lo_us
            lbl = taxonomy.short_kernel_label(k.name, k.category)
            st_str = str(k.stream or "")
            if k.is_memcpy:
                r_dma_raw[k.rank].append((s_rel, e_rel))
                if k.memcpy_dir == "HtoD":
                    r_h2d_v2[k.rank].append((s_rel, e_rel, lbl, k.name, st_str))
                    r_h2d_raw[k.rank].append((s_rel, e_rel))
                    r_h2d_v1[k.rank].append((s_rel, e_rel))
                elif k.memcpy_dir == "DtoH":
                    r_d2h_v2[k.rank].append((s_rel, e_rel, lbl, k.name, st_str))
                    r_d2h_raw[k.rank].append((s_rel, e_rel))
                    r_d2h_v1[k.rank].append((s_rel, e_rel))
            else:
                cat_l1 = taxonomy.l1_from_category(k.category)
                if cat_l1 == "other" and k.category in ("", "Other"):
                    cat_l1 = taxonomy.classify_kernel_l1(k.name)
                r_comp_v2[k.rank].append((s_rel, e_rel, cat_l1, lbl, k.name, st_str))
                r_comp_raw[k.rank].append((s_rel, e_rel))
                r_comp_v1[k.rank].append((s_rel, e_rel, cat_v1_idx.get(k.category, cat_v1_idx["Other"])))
    else:
        for n in inst.nodes.values():
            if not n.is_valid or n.comm_semantics.carries_comm():
                continue
            ns, ne = float(n.start_us or 0.0), float(n.end_us or 0.0)
            if ne <= lo_us or ns >= hi_us:
                continue
            cs, ce = max(ns, lo_us), min(ne, hi_us)
            if ce <= cs:
                continue
            s_rel, e_rel = cs - lo_us, ce - lo_us
            lbl = taxonomy.short_kernel_label(n.op, n.kind, n.op)
            st_str = str(n.stream or "")
            if n.meta.get("is_memcpy"):
                r_dma_raw[n.rank].append((s_rel, e_rel))
                mdir = n.meta.get("memcpy_dir")
                if mdir == "HtoD":
                    r_h2d_v2[n.rank].append((s_rel, e_rel, lbl, n.op, st_str))
                    r_h2d_raw[n.rank].append((s_rel, e_rel))
                    r_h2d_v1[n.rank].append((s_rel, e_rel))
                elif mdir == "DtoH":
                    r_d2h_v2[n.rank].append((s_rel, e_rel, lbl, n.op, st_str))
                    r_d2h_raw[n.rank].append((s_rel, e_rel))
                    r_d2h_v1[n.rank].append((s_rel, e_rel))
            else:
                cat_l1 = taxonomy.l1_from_category(n.kind)
                if cat_l1 == "other":
                    cat_l1 = taxonomy.classify_kernel_l1(n.op)
                r_comp_v2[n.rank].append((s_rel, e_rel, cat_l1, lbl, n.op, st_str))
                r_comp_raw[n.rank].append((s_rel, e_rel))
                r_comp_v1[n.rank].append((s_rel, e_rel, cat_v1_idx.get(n.kind, cat_v1_idx["Other"])))

    # Collect per-rank comm blocks (exact rendezvous_us, PG, straggler, raw name & stream)
    r_comm_v2: dict[int, list[tuple[float, float, float, str, str, int, str, str]]] = defaultdict(list)
    r_comm_raw: dict[int, list[tuple[float, float]]] = defaultdict(list)
    r_cwait_v1: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
    r_cbody_v1: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
    r_cwait_raw: dict[int, list[tuple[float, float]]] = defaultdict(list)
    r_cbody_raw: dict[int, list[tuple[float, float]]] = defaultdict(list)

    for n in inst.nodes.values():
        if not n.is_valid or not n.comm_semantics.carries_comm():
            continue
        ns, ne = float(n.start_us or 0.0), float(n.end_us or 0.0)
        if ne <= lo_us or ns >= hi_us:
            continue
        cs, ce = max(ns, lo_us), min(ne, hi_us)
        if ce <= cs:
            continue
        rv = float(n.rendezvous_us) if n.rendezvous_us is not None else ns
        rv = max(ns, min(ne, rv))
        crv = max(cs, min(ce, rv))
        pg = str(n.meta.get("pg_label") or n.comm_scope or n.meta.get("pg_domain") or n.op or "Comm")
        op_name = str(n.meta.get("nccl_op") or n.op or "Comm")
        raw_comm_name = str(n.meta.get("kernel_name") or n.op or op_name)
        st_str = str(n.stream or "")
        pidx = _pg_idx(pg)
        is_strag = 1 if n.node_id in straggler_nids else 0
        s_rel, e_rel, rv_rel = cs - lo_us, ce - lo_us, crv - lo_us
        r_comm_v2[n.rank].append((s_rel, e_rel, rv_rel, op_name, pg, is_strag, raw_comm_name, st_str))
        r_comm_raw[n.rank].append((s_rel, e_rel))
        if rv > ns + 1e-6:
            ws, we = max(ns, lo_us), min(rv, hi_us)
            if we > ws:
                r_cwait_v1[n.rank].append((ws - lo_us, we - lo_us, pidx))
                r_cwait_raw[n.rank].append((ws, we))
        if ne > rv + 1e-6:
            bs, be = max(rv, lo_us), min(ne, hi_us)
            if be > bs:
                r_cbody_v1[n.rank].append((bs - lo_us, be - lo_us, pidx))
                r_cbody_raw[n.rank].append((bs, be))

    # Sync events (device sync + major stream sync)
    syncs_v2_all: list[dict[str, Any]] = []
    syncs_v1_all: list[list[Any]] = []
    for ev in inst.metadata.get("device_sync_events_us") or []:
        ts = float(ev.get("start_us", 0.0))
        te = float(ev.get("end_us", ts + float(ev.get("dur_us", 0.0))))
        if te <= lo_us or ts >= hi_us:
            continue
        cs, ce = max(ts, lo_us), min(te, hi_us)
        cdur = ce - cs
        if cdur < 50.0:
            continue
        t_ms = round((cs - lo_us) / 1e3, 3)
        d_ms = round(cdur / 1e3, 3)
        rk = int(ev.get("rank", 0))
        syncs_v2_all.append({"t_ms": t_ms, "dur_ms": d_ms, "rank": rk, "blocked_ms": 0.0, "kind": "cudaDeviceSynchronize"})
        syncs_v1_all.append([round(t_ms, 2), round(d_ms, 2), rk, "cudaDeviceSync"])
    for ev in inst.metadata.get("stream_sync_events_us") or []:
        ts = float(ev.get("start_us", 0.0))
        te = float(ev.get("end_us", ts + float(ev.get("dur_us", 0.0))))
        if te <= lo_us or ts >= hi_us:
            continue
        cs, ce = max(ts, lo_us), min(te, hi_us)
        cdur = ce - cs
        if cdur < 200.0:
            continue
        syncs_v2_all.append(
            {
                "t_ms": round((cs - lo_us) / 1e3, 3),
                "dur_ms": round(cdur / 1e3, 3),
                "rank": int(ev.get("rank", 0)),
                "blocked_ms": 0.0,
                "kind": str(ev.get("api") or "cudaStreamSynchronize"),
            }
        )

    # Contiguous deduplicated phase bookmarks & hierarchical NVTX/module ranges
    raw_phases = _tindex._extract_contiguous_phases(inst, lo_us, hi_us, ranks)
    raw_nvtx = _tindex._extract_nvtx_spans(inst, lo_us, hi_us, ranks, phase_rows=raw_phases)
    nvtx_by_rank: dict[int, list[tuple[float, float, str, str, int]]] = defaultdict(list)
    for nr, ns_rel, ne_rel, nlbl, nph, ndepth in raw_nvtx:
        nvtx_by_rank[nr].append((ns_rel, ne_rel, nlbl, nph, ndepth))

    phase_bookmarks: list[dict[str, Any]] = []
    first_phase_rank = raw_phases[0][0] if raw_phases else None
    if first_phase_rank is not None:
        for pr, pn, ps_rel, pe_rel in raw_phases:
            if pr != first_phase_rank:
                continue
            s_ms = round(ps_rel / 1e3, 2)
            e_ms = round(pe_rel / 1e3, 2)
            phase_bookmarks.append(
                {
                    "phase": pn,
                    "name": pn,
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "dur_ms": round(max(0.0, e_ms - s_ms), 2),
                }
            )
    phase_bookmarks = phase_bookmarks[:16]

    # Minimap density strips (180 bins averaged across ranks)
    n_mbins = 180
    m_bin_us = span_us / n_mbins
    m_comp = [0.0] * n_mbins
    m_comm = [0.0] * n_mbins
    m_dma = [0.0] * n_mbins
    m_idle = [0.0] * n_mbins
    m_exp_comm = [0.0] * n_mbins
    div_r = float(max(1, n_ranks))

    merged_comp_by_r: dict[int, list[tuple[float, float]]] = {}
    merged_comm_by_r: dict[int, list[tuple[float, float]]] = {}
    merged_dma_by_r: dict[int, list[tuple[float, float]]] = {}
    merged_all_by_r: dict[int, list[tuple[float, float]]] = {}
    merged_exp_by_r: dict[int, list[tuple[float, float]]] = {}
    for r in ranks:
        mc = _merge_intervals(r_comp_raw.get(r, []))
        mn = _merge_intervals(r_comm_raw.get(r, []))
        md = _merge_intervals(r_dma_raw.get(r, []))
        ma = _merge_intervals(mc + mn + md)
        m_exp = _subtract_intervals(mn, mc)
        merged_comp_by_r[r] = mc
        merged_comm_by_r[r] = mn
        merged_dma_by_r[r] = md
        merged_all_by_r[r] = ma
        merged_exp_by_r[r] = m_exp
        bc = _accumulate_merged_to_bins(mc, 0.0, m_bin_us, n_mbins)
        bn = _accumulate_merged_to_bins(mn, 0.0, m_bin_us, n_mbins)
        bd = _accumulate_merged_to_bins(md, 0.0, m_bin_us, n_mbins)
        ba = _accumulate_merged_to_bins(ma, 0.0, m_bin_us, n_mbins)
        be = _accumulate_merged_to_bins(m_exp, 0.0, m_bin_us, n_mbins)
        for i in range(n_mbins):
            m_comp[i] += bc[i] / div_r
            m_comm[i] += bn[i] / div_r
            m_dma[i] += bd[i] / div_r
            m_idle[i] += max(0.0, 1.0 - ba[i]) / div_r
            m_exp_comm[i] += be[i] / div_r

    # Nsight-crisp auto focus_window (~200-350ms, trimmed of dead air, preferring annotated phase + overlap)
    if span_ms <= 400.0:
        focus_lo_ms = 0.0
        focus_hi_ms = span_ms
        focus_reason = "full_step"
    else:
        n_fbins = min(1200, max(180, int(round(span_ms / 10.0))))
        f_bin_us = span_us / n_fbins
        f_bin_ms = f_bin_us / 1e3
        f_comp = [0.0] * n_fbins
        f_comm = [0.0] * n_fbins
        f_dma = [0.0] * n_fbins
        f_active = [0.0] * n_fbins
        f_exp_comm = [0.0] * n_fbins
        for r in ranks:
            bc = _accumulate_merged_to_bins(merged_comp_by_r[r], 0.0, f_bin_us, n_fbins)
            bn = _accumulate_merged_to_bins(merged_comm_by_r[r], 0.0, f_bin_us, n_fbins)
            bd = _accumulate_merged_to_bins(merged_dma_by_r[r], 0.0, f_bin_us, n_fbins)
            ba = _accumulate_merged_to_bins(merged_all_by_r[r], 0.0, f_bin_us, n_fbins)
            be = _accumulate_merged_to_bins(merged_exp_by_r[r], 0.0, f_bin_us, n_fbins)
            for i in range(n_fbins):
                f_comp[i] += bc[i] / div_r
                f_comm[i] += bn[i] / div_r
                f_dma[i] += bd[i] / div_r
                f_active[i] += ba[i] / div_r
                f_exp_comm[i] += be[i] / div_r

        active_bins = [i for i, a in enumerate(f_active) if a >= 0.02]
        if active_bins:
            env_lo_ms = active_bins[0] * f_bin_ms
            env_hi_ms = min(span_ms, (active_bins[-1] + 1) * f_bin_ms)
            env_span_ms = env_hi_ms - env_lo_ms
        else:
            env_lo_ms, env_hi_ms, env_span_ms = 0.0, span_ms, span_ms

        # Prioritize annotated training phase bookmarks (Forward / Backward / Optimizer)
        train_bms = [
            bm
            for bm in phase_bookmarks
            if str(bm.get("phase") or bm.get("name") or "").lower() in ("forward", "backward", "optimizer")
            and float(bm.get("end_ms") or 0.0) > float(bm.get("start_ms") or 0.0)
        ]
        ph_lo_ms = min(float(bm["start_ms"]) for bm in train_bms) if train_bms else 0.0
        ph_hi_ms = max(float(bm["end_ms"]) for bm in train_bms) if train_bms else 0.0
        ph_span_ms = ph_hi_ms - ph_lo_ms
        ph_has_activity = False
        if train_bms:
            pb0 = max(0, min(n_fbins - 1, int(ph_lo_ms / max(f_bin_ms, 1e-6))))
            pb1 = max(0, min(n_fbins - 1, int(ph_hi_ms / max(f_bin_ms, 1e-6))))
            ph_has_activity = any(f_active[bi] > 0.0 for bi in range(pb0, pb1 + 1))

        if train_bms and ph_has_activity and 0.0 < ph_span_ms <= 420.0:
            focus_lo_ms = round(max(0.0, ph_lo_ms), 2)
            focus_hi_ms = round(min(span_ms, ph_hi_ms), 2)
            focus_reason = "annotated_phases"
        elif 0.0 < env_span_ms <= 420.0:
            # Tightly frame compact active core (eliminates empty leading/trailing whitespace)
            pad_ms = min(10.0, max(3.0, env_span_ms * 0.025))
            focus_lo_ms = round(max(0.0, env_lo_ms - pad_ms), 2)
            focus_hi_ms = round(min(span_ms, env_hi_ms + pad_ms), 2)
            focus_reason = "active_core"
        else:
            # Mark annotated phase bins so we strongly prefer Forward/Backward/Optimizer over unannotated warmup/teardown
            f_in_phase = [False] * n_fbins
            for bm in (train_bms or phase_bookmarks):
                b0 = max(0, min(n_fbins - 1, int(bm["start_ms"] / max(f_bin_ms, 1e-6))))
                b1 = max(0, min(n_fbins - 1, int(bm["end_ms"] / max(f_bin_ms, 1e-6))))
                for bi in range(b0, b1 + 1):
                    f_in_phase[bi] = True

            bin_scores = []
            for i in range(n_fbins):
                sc = (
                    min(f_comp[i], f_comm[i]) * 1.4
                    + f_exp_comm[i] * 1.2
                    + 0.15 * f_comp[i]
                    + 0.08 * f_dma[i]
                )
                if f_active[i] < 0.05:
                    sc -= 0.45
                if f_in_phase[i] and f_active[i] > 0.0:
                    sc += 0.65
                bin_scores.append(sc)

            def _best_window(width_ms: float) -> tuple[int, int]:
                wb = max(1, min(n_fbins, int(round(width_ms / max(f_bin_ms, 1e-6)))))
                csum = sum(bin_scores[:wb])
                bsum = csum
                bi = 0
                for idx in range(1, n_fbins - wb + 1):
                    csum += bin_scores[idx + wb - 1] - bin_scores[idx - 1]
                    if csum > bsum:
                        bsum = csum
                        bi = idx
                return bi, bi + wb

            # Probe ~260ms peak region to adapt window width to kernel density (~100-180 crisp kernels)
            p_lo_i, p_hi_i = _best_window(260.0)
            p_lo_us = p_lo_i * f_bin_us
            p_hi_us = p_hi_i * f_bin_us
            focal_r = ranks[0]
            probe_kcnt = sum(
                1 for s, e, _c, _l, _rn, _st in r_comp_v2.get(focal_r, []) if e > p_lo_us and s < p_hi_us
            )
            probe_ms = max(1.0, (p_hi_us - p_lo_us) / 1e3)
            k_per_ms = probe_kcnt / probe_ms
            if k_per_ms > 0.0:
                target_ms = max(200.0, min(350.0, 140.0 / k_per_ms))
            else:
                target_ms = 280.0

            b_lo_i, b_hi_i = _best_window(target_ms)
            # Trim purely-idle leading/trailing bins inside the chosen focus window
            while b_lo_i + 1 < b_hi_i and f_active[b_lo_i] < 0.02:
                b_lo_i += 1
            while b_hi_i - 1 > b_lo_i and f_active[b_hi_i - 1] < 0.02:
                b_hi_i -= 1
            focus_lo_ms = round(b_lo_i * f_bin_ms, 2)
            focus_hi_ms = round(min(span_ms, b_hi_i * f_bin_ms), 2)
            has_comm = any(x > 0.0 for x in f_comm)
            focus_reason = "peak_overlap_and_exposed_comm" if has_comm else "peak_activity"

    focus_lo_us = focus_lo_ms * 1e3
    focus_hi_us = focus_hi_ms * 1e3
    focus_span_ms = max(1e-3, focus_hi_ms - focus_lo_ms)

    def _window_stats_for_rank(r: int, w_lo_us: float, w_hi_us: float, w_syncs: list[dict[str, Any]]) -> dict[str, Any]:
        c_ivs: list[tuple[float, float]] = []
        c_st: dict[str, float] = defaultdict(float)
        c_cnt = 0
        for s, e, _cat, _lbl, _rn, st in r_comp_v2.get(r, []):
            if e <= w_lo_us or s >= w_hi_us:
                continue
            cs, ce = max(s, w_lo_us), min(e, w_hi_us)
            c_ivs.append((cs, ce))
            c_cnt += 1
            if st:
                c_st[st] += ce - cs

        cm_ivs: list[tuple[float, float]] = []
        cm_w_ivs: list[tuple[float, float]] = []
        cm_st: dict[str, float] = defaultdict(float)
        cm_cnt = 0
        for s, e, rv, _op, _pg, _sg, _rn, st in r_comm_v2.get(r, []):
            if e <= w_lo_us or s >= w_hi_us:
                continue
            cs, ce = max(s, w_lo_us), min(e, w_hi_us)
            crv = max(cs, min(ce, rv))
            cm_ivs.append((cs, ce))
            if crv > cs:
                cm_w_ivs.append((cs, crv))
            cm_cnt += 1
            if st:
                cm_st[st] += ce - cs

        h_ivs: list[tuple[float, float]] = []
        h_st: dict[str, float] = defaultdict(float)
        h_cnt = 0
        for s, e, _lbl, _rn, st in r_h2d_v2.get(r, []):
            if e <= w_lo_us or s >= w_hi_us:
                continue
            cs, ce = max(s, w_lo_us), min(e, w_hi_us)
            h_ivs.append((cs, ce))
            h_cnt += 1
            if st:
                h_st[st] += ce - cs

        d_ivs: list[tuple[float, float]] = []
        d_st: dict[str, float] = defaultdict(float)
        d_cnt = 0
        for s, e, _lbl, _rn, st in r_d2h_v2.get(r, []):
            if e <= w_lo_us or s >= w_hi_us:
                continue
            cs, ce = max(s, w_lo_us), min(e, w_hi_us)
            d_ivs.append((cs, ce))
            d_cnt += 1
            if st:
                d_st[st] += ce - cs

        dma_ivs = [(max(s, w_lo_us), min(e, w_hi_us)) for s, e in r_dma_raw.get(r, []) if e > w_lo_us and s < w_hi_us]
        s_cnt = 0
        s_blk_us = 0.0
        for sy in w_syncs:
            if int(sy.get("rank", -1)) == r:
                s_cnt += 1
                s_blk_us += max(float(sy.get("blocked_ms", 0.0)), float(sy.get("dur_ms", 0.0))) * 1e3

        return _tindex._compute_rank_stats(
            w_lo_us,
            w_hi_us,
            c_ivs,
            c_st,
            c_cnt,
            cm_ivs,
            cm_w_ivs,
            cm_st,
            cm_cnt,
            h_ivs,
            h_st,
            h_cnt,
            d_ivs,
            d_st,
            d_cnt,
            dma_ivs,
            sync_count=s_cnt,
            sync_blocked_us=s_blk_us,
        )

    # Deprioritize step-boundary artifacts (<1% or >98% of span) whenever steady-state barriers exist
    barriers_v2_all.sort(
        key=lambda x: (
            1 if (span_ms > 0.0 and 0.01 * span_ms <= float(x[1]["t_ms"]) <= 0.98 * span_ms) else 0,
            x[0],
        ),
        reverse=True,
    )
    minimap_barriers = [
        {
            "t_ms": b["t_ms"],
            "wait_ms": b["wait_ms"],
            "dur_ms": b["dur_ms"],
            "op": b["op"],
            "pg": b["pg"],
            "straggler_rank": b["straggler_rank"],
        }
        for _, b, _ in sorted(barriers_v2_all[:24], key=lambda x: x[1]["t_ms"])
    ]
    focus_barriers = [
        b
        for _, b, _ in barriers_v2_all
        if focus_lo_ms <= b["t_ms"] <= focus_hi_ms
    ][:32]
    focus_barriers.sort(key=lambda b: b["t_ms"])

    focus_syncs = sorted(
        [s for s in syncs_v2_all if (s["t_ms"] + s["dur_ms"]) > focus_lo_ms and s["t_ms"] < focus_hi_ms],
        key=lambda s: s["dur_ms"],
        reverse=True,
    )[:40]
    focus_syncs.sort(key=lambda s: s["t_ms"])

    # Build crisp category-preserving, gap-free focus payload with deduplicated symbol table & Nsight metadata
    focus_names: list[str] = [""]
    focus_name_to_idx: dict[str, int] = {"": 0}

    def _intern_focus_name(text: str) -> int:
        s = text or ""
        idx = focus_name_to_idx.get(s)
        if idx is None:
            idx = len(focus_names)
            focus_name_to_idx[s] = idx
            focus_names.append(s)
        return idx

    focus_cap = max(200, min(380, int(1800 / max(1, n_ranks))))
    focus_per_rank: dict[str, dict[str, Any]] = {}
    for r in ranks:
        f_comp = [
            (max(s, focus_lo_us), min(e, focus_hi_us), cat, lbl, rn, st)
            for s, e, cat, lbl, rn, st in r_comp_v2.get(r, [])
            if e > focus_lo_us and s < focus_hi_us
        ]
        f_comm = [
            (
                max(s, focus_lo_us),
                min(e, focus_hi_us),
                max(max(s, focus_lo_us), min(min(e, focus_hi_us), rv)),
                op,
                pg,
                strag,
                rn,
                st,
            )
            for s, e, rv, op, pg, strag, rn, st in r_comm_v2.get(r, [])
            if e > focus_lo_us and s < focus_hi_us
        ]
        f_h2d = [
            (max(s, focus_lo_us), min(e, focus_hi_us), lbl, rn, st)
            for s, e, lbl, rn, st in r_h2d_v2.get(r, [])
            if e > focus_lo_us and s < focus_hi_us
        ]
        f_d2h = [
            (max(s, focus_lo_us), min(e, focus_hi_us), lbl, rn, st)
            for s, e, lbl, rn, st in r_d2h_v2.get(r, [])
            if e > focus_lo_us and s < focus_hi_us
        ]
        comp_out, _ = _tindex._coalesce_compute_blocks(
            f_comp, 10.0, focus_cap, span_ms=focus_span_ms, intern_name=_intern_focus_name
        )
        comm_out, _ = _tindex._coalesce_comm_blocks(
            f_comm, 15.0, focus_cap, span_ms=focus_span_ms, intern_name=_intern_focus_name
        )
        h2d_out, _ = _tindex._coalesce_dma_blocks(
            f_h2d, 15.0, max(60, focus_cap // 2), span_ms=focus_span_ms, intern_name=_intern_focus_name
        )
        d2h_out, _ = _tindex._coalesce_dma_blocks(
            f_d2h, 15.0, max(60, focus_cap // 2), span_ms=focus_span_ms, intern_name=_intern_focus_name
        )
        ov_out = _tindex._build_overlap_states(
            merged_comp_by_r[r],
            merged_comm_by_r[r],
            merged_dma_by_r[r],
            focus_lo_us,
            focus_hi_us,
            min_gap_us=15.0,
            max_spans=focus_cap,
        )
        nvtx_out = _tindex._coalesce_nvtx_spans(nvtx_by_rank.get(r, []), focus_lo_us, focus_hi_us, max_items=120)
        stats_out = _window_stats_for_rank(r, focus_lo_us, focus_hi_us, focus_syncs)
        focus_per_rank[str(r)] = {
            "compute": comp_out,
            "comm": comm_out,
            "h2d": h2d_out,
            "d2h": d2h_out,
            "overlap": ov_out,
            "nvtx": nvtx_out,
            "stats": stats_out,
        }

    # Compact full-step overview_per_rank (gap-free category-preserving LOD, bounded JSON budget)
    ov_names: list[str] = [""]
    ov_name_to_idx: dict[str, int] = {"": 0}

    def _intern_ov_name(text: str) -> int:
        s = text or ""
        idx = ov_name_to_idx.get(s)
        if idx is None:
            idx = len(ov_names)
            ov_name_to_idx[s] = idx
            ov_names.append(s)
        return idx

    ov_cap = max(64, min(int(max_spans_per_lane), int(900 / max(1, n_ranks))))
    ov_gap_us = max(200.0, span_us / max(ov_cap * 1.5, 200.0))
    overview_per_rank: dict[str, dict[str, Any]] = {}
    # Ultra-compact v1 lanes mirror for backward compat
    v1_cap = max(20, min(60, int(200 / max(1, n_ranks))))
    v1_gap_us = max(200.0, span_us / 4000.0)
    per_rank_lanes_v1: dict[str, dict[str, Any]] = {}

    for r in ranks:
        comp_ov, _ = _tindex._coalesce_compute_blocks(
            list(r_comp_v2.get(r, [])), ov_gap_us, ov_cap, span_ms=span_ms, intern_name=_intern_ov_name
        )
        comm_ov, _ = _tindex._coalesce_comm_blocks(
            list(r_comm_v2.get(r, [])), ov_gap_us, ov_cap, span_ms=span_ms, intern_name=_intern_ov_name
        )
        h2d_ov, _ = _tindex._coalesce_dma_blocks(
            list(r_h2d_v2.get(r, [])), ov_gap_us, max(32, ov_cap // 2), span_ms=span_ms, intern_name=_intern_ov_name
        )
        d2h_ov, _ = _tindex._coalesce_dma_blocks(
            list(r_d2h_v2.get(r, [])), ov_gap_us, max(32, ov_cap // 2), span_ms=span_ms, intern_name=_intern_ov_name
        )
        ov_strip = _tindex._build_overlap_states(
            merged_comp_by_r[r],
            merged_comm_by_r[r],
            merged_dma_by_r[r],
            0.0,
            span_us,
            min_gap_us=ov_gap_us,
            max_spans=ov_cap,
        )
        ov_nvtx = _tindex._coalesce_nvtx_spans(nvtx_by_rank.get(r, []), 0.0, span_us, max_items=48)
        ov_stats = _window_stats_for_rank(r, 0.0, span_us, syncs_v2_all)
        overview_per_rank[str(r)] = {
            "compute": comp_ov,
            "comm": comm_ov,
            "h2d": h2d_ov,
            "d2h": d2h_ov,
            "overlap": ov_strip,
            "nvtx": ov_nvtx,
            "stats": ov_stats,
        }

        mc_abs = _merge_intervals([(s + lo_us, e + lo_us) for s, e in r_comp_raw.get(r, [])])
        mw_abs = _merge_intervals(r_cwait_raw.get(r, []))
        mb_abs = _merge_intervals(r_cbody_raw.get(r, []))
        md_abs = _merge_intervals([(s + lo_us, e + lo_us) for s, e in r_dma_raw.get(r, [])])
        per_rank_lanes_v1[str(r)] = {
            "compute": _merge_tagged_spans(r_comp_v1.get(r, []), v1_gap_us, v1_cap),
            "comm_wait": _merge_tagged_spans(r_cwait_v1.get(r, []), v1_gap_us * 0.5, v1_cap),
            "comm_body": _merge_tagged_spans(r_cbody_v1.get(r, []), v1_gap_us * 0.5, v1_cap),
            "h2d": _merge_plain_spans(r_h2d_v1.get(r, []), v1_gap_us, max(16, v1_cap // 2)),
            "d2h": _merge_plain_spans(r_d2h_v1.get(r, []), v1_gap_us, max(16, v1_cap // 2)),
            "overlap": _build_overlap_strip(mc_abs, mw_abs, mb_abs, md_abs, lo_us, max_spans=v1_cap),
        }

    barriers_v1 = [b_v1 for _, _, b_v1 in sorted(barriers_v2_all[:20], key=lambda x: x[2][0])]
    syncs_v1 = sorted(sorted(syncs_v1_all, key=lambda x: x[1], reverse=True)[:24], key=lambda x: x[0])

    return {
        "applicable": True,
        "schema": "swimlane.v2",
        "step_start_ms": 0.0,
        "step_end_ms": round(span_ms, 3),
        "step_span_ms": round(span_ms, 3),
        "span_ms": round(span_ms, 3),
        "n_ranks": n_ranks,
        "ranks": ranks,
        "default_rank": ranks[0] if ranks else 0,
        "has_live_index": bool(has_live_index),
        "categories": taxonomy.L1_CATEGORIES,
        "minimap": {
            "bin_ms": round(m_bin_us / 1e3, 3),
            "n_bins": n_mbins,
            "compute_ratio": [round(x, 3) for x in m_comp],
            "comm_ratio": [round(x, 3) for x in m_comm],
            "dma_ratio": [round(x, 3) for x in m_dma],
            "idle_ratio": [round(x, 3) for x in m_idle],
            "phases": [
                {"phase": b["phase"], "start_ms": b["start_ms"], "end_ms": b["end_ms"]}
                for b in phase_bookmarks
            ],
            "top_barriers": minimap_barriers,
        },
        "focus_window": {
            "lo_ms": round(focus_lo_ms, 3),
            "hi_ms": round(focus_hi_ms, 3),
            "span_ms": round(focus_hi_ms - focus_lo_ms, 3),
            "reason": focus_reason,
        },
        "focus": {
            "lo_ms": round(focus_lo_ms, 3),
            "hi_ms": round(focus_hi_ms, 3),
            "span_ms": round(focus_hi_ms - focus_lo_ms, 3),
            "lod_ms": 0.0,
            "names": focus_names,
            "per_rank": focus_per_rank,
            "barriers": focus_barriers,
            "syncs": focus_syncs,
        },
        "overview_names": ov_names,
        "overview_per_rank": overview_per_rank,
        "phase_bookmarks": phase_bookmarks,
        # Compact backward-compat v1 fields
        "pg_names": pg_names,
        "overlap_states": [
            "Idle",
            "Pure Compute",
            "Compute ∩ Comm",
            "Exposed Comm",
            "Compute ∩ DMA",
            "Exposed DMA",
        ],
        "lanes": per_rank_lanes_v1,
        "barriers": barriers_v1,
        "syncs": syncs_v1,
    }


def build_analysis_compat(obs: dict[str, Any]) -> dict[str, Any]:
    """Compute unified Contract B ``analysis_compat`` summary directly from ``observe()``."""
    obs = obs if isinstance(obs, dict) else {}
    summary = obs.get("summary") or {}
    ranks = summary.get("ranks") if isinstance(summary.get("ranks"), list) else []
    rank_count = max(1, len(ranks)) if ranks else 0

    mo = obs.get("module_overlap") or {}
    wo = mo.get("wall_overlap") or {}
    co = obs.get("comm_overlap") or {}
    hs = obs.get("host_submission_stalls") or {}
    prs = obs.get("per_rank_summary") or []

    total_ms = float(wo.get("span_ms") or summary.get("step_span_ms") or 0.0)
    if wo:
        idle_ms = float(wo.get("gpu_idle_ms") or 0.0)
        gpu_active_ms = max(0.0, total_ms - idle_ms)
        gpu_busy_pct = float(wo.get("gpu_busy_pct") or (100.0 * gpu_active_ms / total_ms if total_ms > 0 else 0.0))
        comm_total_ms = float(wo.get("comm_total_union_ms") or 0.0)
        comm_exposed_ms = float(wo.get("comm_only_exposed_ms") or 0.0)
        comm_overlap_pct = float(wo.get("comm_overlap_ratio_pct") or 0.0)
        compute_only_ms = float(wo.get("compute_only_ms") or 0.0)
        compute_comm_overlap_ms = float(wo.get("compute_comm_overlap_ms") or 0.0)
        compute_dma_overlap_ms = float(wo.get("compute_dma_overlap_ms") or 0.0)
        dma_exposed_ms = float(wo.get("dma_only_exposed_ms") or 0.0)
    else:
        if prs:
            busy_vals = [float(r.get("busy_ms") or 0.0) for r in prs if isinstance(r, dict)]
            idle_vals = [float(r.get("idle_ms") or 0.0) for r in prs if isinstance(r, dict)]
            gpu_active_ms = sum(busy_vals) / max(1, len(busy_vals))
            idle_ms = sum(idle_vals) / max(1, len(idle_vals))
        elif hs.get("applicable"):
            idle_ms = float(hs.get("gpu_idle_ms") or 0.0) / max(1, rank_count)
            gpu_active_ms = max(0.0, total_ms - idle_ms)
        else:
            idle_ms = 0.0
            gpu_active_ms = total_ms
        gpu_busy_pct = (100.0 * gpu_active_ms / total_ms) if total_ms > 0 else 0.0
        comm_by_kind = co.get("comm_by_kind") or {}
        comm_total_ms = sum(float(v.get("raw_per_rank_ms") or 0.0) for v in comm_by_kind.values() if isinstance(v, dict))
        comm_exposed_ms = float(co.get("total_exposed_comm_ms") or 0.0)
        comm_overlap_pct = (
            100.0 * max(0.0, comm_total_ms - comm_exposed_ms) / comm_total_ms
            if comm_total_ms > 0
            else 0.0
        )
        compute_only_ms = max(0.0, gpu_active_ms - comm_exposed_ms)
        compute_comm_overlap_ms = max(0.0, comm_total_ms - comm_exposed_ms)
        compute_dma_overlap_ms = 0.0
        dma_exposed_ms = float(co.get("total_exposed_memcpy_ms") or 0.0)

    # Canonical 9-slot L1 categories
    categories = mo.get("l1_categories")
    if not isinstance(categories, list) or len(categories) != len(taxonomy.L1_CATEGORIES):
        categories = [
            {
                "key": c["key"],
                "label_en": c["label_en"],
                "label_zh": c["label_zh"],
                "total_ms": 0.0,
                "pct_of_span": 0.0,
                "pct_of_gpu": 0.0,
                "count": 0,
            }
            for c in taxonomy.L1_CATEGORIES
        ]

    # Top kernels with L1 key + zh label
    hotspots = (obs.get("kernel_hotspots") or {}).get("hotspots") or []
    top_kernels = []
    for row in hotspots[:15]:
        if not isinstance(row, dict):
            continue
        cat_raw = str(row.get("category") or "Other")
        l1 = taxonomy.l1_from_category(cat_raw)
        if l1 == "other" and cat_raw in ("", "Other"):
            l1 = taxonomy.classify_kernel_l1(str(row.get("name") or ""))
        tk_row: dict[str, Any] = {
            "name": str(row.get("name") or ""),
            "short_label": taxonomy.short_kernel_label(str(row.get("name") or ""), cat_raw),
            "category": cat_raw,
            "l1": l1,
            "label_zh": taxonomy.l1_to_zh(l1),
            "total_ms": float(row.get("total_ms") or 0.0),
            "per_rank_ms": float(row.get("per_rank_ms") or 0.0),
            "pct_of_gpu": float(row.get("pct_of_total_kernel_ms") or 0.0),
            "on_critical_path_ms": float(row.get("on_critical_path_ms") or 0.0),
            "count": int(row.get("count") or 0),
            "active_ranks": int(row.get("active_ranks") or max(1, rank_count)),
            "mean_us": float(row.get("mean_us") or 0.0),
        }
        if row.get("peak_start_ms") is not None:
            tk_row["peak_start_ms"] = float(row["peak_start_ms"])
            tk_row["peak_end_ms"] = float(row.get("peak_end_ms") or row["peak_start_ms"])
            tk_row["peak_rank"] = int(row.get("peak_rank") or 0)
        top_kernels.append(tk_row)

    # Top comm (prefer PG breakdown, fall back to op, then kind)
    comm_src = co.get("comm_by_pg") or co.get("comm_by_op") or co.get("comm_by_kind") or {}
    top_comm = [
        {
            "name": str(k),
            "raw_ms": float(v.get("raw_per_rank_ms") or 0.0),
            "wait_ms": float(v.get("barrier_wait_per_rank_ms") or 0.0),
            "body_ms": float(v.get("comm_body_per_rank_ms") or 0.0),
            "exposed_ms": float(v.get("exposed_per_rank_ms") or 0.0),
            "coverage_pct": float(v.get("coverage_pct") or 0.0),
            "count": int(v.get("count") or 0),
        }
        for k, v in sorted(
            comm_src.items(),
            key=lambda kv: float((kv[1] or {}).get("raw_per_rank_ms") or 0.0),
            reverse=True,
        )[:12]
        if isinstance(v, dict)
    ]

    module_top = [
        {
            "module": str(m.get("module") or ""),
            "per_rank_ms": float(m.get("per_rank_ms") or 0.0),
            "pct_of_gpu": float(m.get("pct_of_gpu") or 0.0),
            "compute_ms": float(m.get("compute_ms") or 0.0),
            "comm_ms": float(m.get("comm_ms") or 0.0),
            "dma_ms": float(m.get("dma_ms") or 0.0),
            "count": int(m.get("count") or 0),
        }
        for m in (mo.get("module_breakdown") or [])[:12]
        if isinstance(m, dict)
    ]

    return {
        "total_ms": round(total_ms, 3),
        "gpu_active_ms": round(gpu_active_ms, 3),
        "gpu_busy_pct": round(gpu_busy_pct, 2),
        "comm_total_ms": round(comm_total_ms, 3),
        "comm_exposed_ms": round(comm_exposed_ms, 3),
        "comm_overlap_pct": round(comm_overlap_pct, 2),
        "compute_only_ms": round(compute_only_ms, 3),
        "compute_comm_overlap_ms": round(compute_comm_overlap_ms, 3),
        "compute_dma_overlap_ms": round(compute_dma_overlap_ms, 3),
        "dma_exposed_ms": round(dma_exposed_ms, 3),
        "idle_ms": round(idle_ms, 3),
        "rank_count": rank_count,
        "streams": list(mo.get("streams") or []),
        "categories": categories,
        "top_kernels": top_kernels,
        "top_comm": top_comm,
        "module_top": module_top,
    }


# ---------- Pass 13: Folded Execution DAG & Causal Chain View (execution_graph_view.v1) ----------

_EXECUTION_GRAPH_VIEW_SCHEMA = "execution_graph_view.v1"
_PHASE_CANON_ORDER = ("forward", "backward", "grad_sync", "optimizer")
_PHASE_LABELS = {
    "forward": "Forward",
    "backward": "Backward",
    "grad_sync": "GradSync",
    "optimizer": "Optimizer",
    "step": "Step",
}


def _execution_graph_clean_op_regex(raw_name: str, max_len: int = 44) -> str:
    """Return a clean, token-aligned regex stem matching ``raw_name`` (no mid-word chop)."""
    s = str(raw_name or "").strip()
    if not s:
        return ""
    stem = re.sub(r"^(?:void|__global__|static)\s+", "", s)
    stem = stem.split("(", 1)[0].split("<", 1)[0].strip()
    if "::" in stem and len(stem) > max_len:
        stem = stem.split("::")[-1]
    if not stem:
        stem = s
    if len(stem) > max_len:
        cut = stem[:max_len]
        last_sep = max(cut.rfind("_"), cut.rfind(" "), cut.rfind(":"))
        stem = cut[:last_sep] if last_sep >= 12 else cut
    pat = re.escape(stem)
    if re.search(pat, s):
        return pat
    m = re.search(r"[A-Za-z_][A-Za-z0-9_]{5,}", s)
    if m:
        return re.escape(m.group(0)[:max_len])
    return re.escape(s[:max_len])


def _short_pg_name(pg_raw: str) -> tuple[str, str]:
    """Return ``(slug, short_display_label)`` for a process group name."""
    s = str(pg_raw or "").strip()
    base = s.split("[", 1)[0].strip()
    low = base.lower()
    if "expert" in low or low == "ep":
        return "ep", "EP"
    if "tensor_and_context" in low or "tp_cp" in low:
        return "tp_cp", "TP+CP"
    if "context_parallel" in low or low == "cp":
        return "cp", "CP"
    if "data_parallel" in low or low in ("dp", "dp_cp"):
        return "dp", "DP"
    if "tensor_model" in low or low == "tp":
        return "tp", "TP"
    if "pipeline" in low or low == "pp":
        return "pp", "PP"
    if "intra_distributed_optimizer" in low or "optimizer" in low:
        return "opt_pg", "OptPG"
    if not low or low in ("comm", "default_pg", "world"):
        return "nccl", "NCCL"
    slug = re.sub(r"[^a-z0-9]+", "_", low).strip("_")[:18] or "nccl"
    lbl = base[:14]
    return slug, lbl


def _clamp_view_window(
    start_ms: float,
    end_ms: float,
    step_span_ms: float,
    *,
    min_half_ms: float = 25.0,
    max_half_ms: float = 150.0,
) -> list[float]:
    if step_span_ms <= 0.0:
        return [0.0, 0.0]
    s = max(0.0, min(step_span_ms, float(start_ms)))
    e = max(s, min(step_span_ms, float(end_ms)))
    mid = 0.5 * (s + e)
    half = max(min_half_ms, min(max_half_ms, (e - s) * 2.0 + min_half_ms))
    lo = max(0.0, mid - half)
    hi = min(step_span_ms, mid + half)
    if hi <= lo:
        lo, hi = 0.0, step_span_ms
    return [round(lo, 2), round(hi, 2)]


def _classify_op_phase(node: OpNode) -> str:
    """Classify an OpNode into canonical phase or ``''`` if unattributed."""
    ph_raw = str(node.meta.get("phase") or "").lower()
    op_low = (node.op or "").lower()
    unit_low = (node.unit_id or "").lower()
    top_k_low = str(node.meta.get("top_kernel") or "").lower()
    pg_low = str(node.meta.get("pg_domain") or node.meta.get("pg_label") or node.comm_scope or "").lower()

    if (
        "phase=opt" in ph_raw
        or "optimizer" in ph_raw
        or "opt" == ph_raw
        or "optimizer" in op_low
        or ":optimizer" in unit_low
        or node.kind.lower() == "optimizer"
        or "muon" in ph_raw
        or "muon" in top_k_low
        or "fusedadam" in top_k_low
        or "multi_tensor_adam" in top_k_low
        or "intra_distributed_optimizer" in pg_low
    ):
        return "optimizer"

    if (
        "grad_sync" in ph_raw
        or "grad_sync" in op_low
        or (
            node.comm_semantics.carries_comm()
            and ("data_parallel" in pg_low or pg_low in ("dp", "dp_cp") or "grad_sync" in pg_low)
        )
    ):
        return "grad_sync"

    if (
        "bwd" in ph_raw
        or "backward" in ph_raw
        or "recompute" in ph_raw
        or "bwd" in op_low
        or "backward" in op_low
        or ":bwd:" in unit_low
        or "_bwd" in top_k_low
        or "bwd_" in top_k_low
    ):
        return "backward"

    if (
        "fwd" in ph_raw
        or "forward" in ph_raw
        or "fwd" in op_low
        or "forward" in op_low
        or ":fwd:" in unit_low
        or "_fwd" in top_k_low
        or "fwd_" in top_k_low
    ):
        return "forward"

    return ""


def _classify_op_group(node: OpNode, phase: str) -> tuple[str, str, str, str, str | None]:
    """Return ``(group_key, label, node_kind, l1_key, pg_label_or_none)`` for an OpNode."""
    if node.comm_semantics.carries_comm() or node.kind == "Comm":
        pg_full = str(node.meta.get("pg_label") or node.meta.get("pg_domain") or node.comm_scope or "comm")
        slug, short_pg = _short_pg_name(pg_full)
        nccl_op = str(node.meta.get("nccl_op") or "")
        op_low = (node.op or "").lower()
        if "dispatch" in op_low:
            lbl = f"{short_pg} Dispatch"
        elif "combine" in op_low:
            lbl = f"{short_pg} Combine"
        elif slug == "dp":
            lbl = "DP GradSync"
        elif nccl_op and nccl_op not in ("Comm", "Other"):
            lbl = f"{short_pg} {nccl_op}"
        else:
            lbl = f"{short_pg} Comm"
        return f"comm:{slug}", lbl[:26], "comm", "comm", pg_full

    is_memcpy = bool(node.meta.get("is_memcpy")) or node.kind in (
        "Memcpy_HtoD",
        "Memcpy_DtoH",
        "Memcpy_DtoD",
        "Memcpy",
        "Memset",
    )
    if is_memcpy:
        mdir = str(node.meta.get("memcpy_dir") or "")
        if mdir == "HtoD" or node.kind == "Memcpy_HtoD":
            return "dma:h2d", "DMA H2D", "dma", "dma", None
        if mdir == "DtoH" or node.kind == "Memcpy_DtoH":
            return "dma:d2h", "DMA D2H", "dma", "dma", None
        return "dma:d2d", "DMA D2D/Memset", "dma", "dma", None

    top_k = str(node.meta.get("top_kernel") or node.op or "")
    top_k_low = top_k.lower()
    op_low = (node.op or "").lower()

    l1 = taxonomy.l1_from_category(node.kind)
    if l1 == "other" and node.kind != "CrossEntropy":
        l1 = taxonomy.classify_kernel_l1(top_k)
        if l1 == "other" and op_low:
            l1 = taxonomy.classify_kernel_l1(node.op)
        if l1 == "other":
            if "expert" in top_k_low or "expert" in op_low:
                l1 = "moe"
            elif "mlp" in top_k_low or "mlp" in op_low or "linear" in op_low:
                l1 = "gemm"

    if node.kind == "CrossEntropy" or "cross_entropy" in top_k_low or "xentropy" in top_k_low:
        return "comp:loss", "CrossEntropy Loss", "compute", "other", None
    if phase == "optimizer" and (
        "optimizer" in op_low
        or "adam" in top_k_low
        or "muon" in top_k_low
        or node.kind.lower() == "optimizer"
    ):
        return "comp:opt", "Optimizer Update", "compute", l1 if l1 != "other" else "elementwise", None
    if l1 == "attn":
        lbl = "QSA Attention" if ("qsa" in top_k_low or "gqa" in top_k_low) else "Attention"
        return "comp:attn", lbl, "compute", "attn", None
    if l1 == "gdn":
        return "comp:gdn", "GDN / Linear Attn", "compute", "gdn", None
    if l1 == "moe":
        return "comp:moe", "MoE Experts", "compute", "moe", None
    if l1 == "gemm":
        return "comp:gemm", "GEMM / Linear", "compute", "gemm", None
    if l1 == "norm":
        return "comp:norm", "Norm / Residual", "compute", "norm", None
    if l1 == "elementwise":
        return "comp:elem", "Elementwise / Mem", "compute", "elementwise", None
    if phase == "optimizer":
        return "comp:opt", "Optimizer Step", "compute", "other", None
    return "comp:other", "Other Compute", "compute", "other", None


def _resolve_clock_alignment_mode(
    inst: ExecutionInstance,
    obs: dict[str, Any],
    n_ranks: int,
) -> str:
    summ = obs.get("summary") if isinstance(obs.get("summary"), dict) else {}
    flags = dict(inst.flags)
    if isinstance(summ.get("flags"), dict):
        flags.update(summ["flags"])
    co = obs.get("comm_overlap") if isinstance(obs.get("comm_overlap"), dict) else {}
    if n_ranks <= 1 or flags.get("single_rank_no_rendezvous") or co.get("single_rank_no_rendezvous"):
        return "single_rank"
    if flags.get("clock_unaligned_no_rendezvous") or co.get("clock_unaligned_no_rendezvous"):
        return "unaligned"
    if flags.get("clock_alignment_mode"):
        return str(flags["clock_alignment_mode"])
    tk = str(summ.get("trace_kind") or inst.metadata.get("trace_kind") or "")
    if tk == "torch_chrome":
        return "base_time_ns"
    if tk == "nsys":
        return "nvtx_clock_anchor"
    return "shared_clock"


def _build_causal_chain_view(
    inst: ExecutionInstance,
    valid_nodes: dict[str, OpNode],
    cp_path_list: list[str],
    cp_ids: set[str],
    diag: dict[str, Any] | None,
    *,
    origin_us: float,
    step_span_us: float,
    step_span_ms: float,
    n_ranks: int,
    clock_alignment_mode: str,
    max_nodes: int = 16,
    max_edges: int = 20,
) -> dict[str, Any]:
    """Build View B: Root-Cause Propagation Subgraph (or critical-path backbone fallback)."""
    def _node_l1_and_kind(n: OpNode) -> tuple[str, str]:
        if n.comm_semantics.carries_comm() or n.kind == "Comm":
            return "comm", "comm"
        if n.meta.get("is_memcpy") or n.kind in ("Memcpy_HtoD", "Memcpy_DtoH", "Memcpy_DtoD", "Memcpy", "Memset"):
            return "dma", "dma"
        l1 = taxonomy.l1_from_category(n.kind)
        if l1 == "other" and n.kind != "CrossEntropy":
            l1 = taxonomy.classify_kernel_l1(str(n.meta.get("top_kernel") or n.op or ""))
            if l1 == "other":
                op_l = (n.op or "").lower()
                if "expert" in op_l:
                    l1 = "moe"
                elif "mlp" in op_l or "linear" in op_l:
                    l1 = "gemm"
        return l1, "compute"

    def _short_label_for_node(n: OpNode) -> str:
        if n.comm_semantics.carries_comm() or n.kind == "Comm":
            pg_raw = str(n.meta.get("pg_label") or n.meta.get("pg_domain") or n.comm_scope or "")
            _, spg = _short_pg_name(pg_raw)
            nccl_op = str(n.meta.get("nccl_op") or "")
            if nccl_op and nccl_op not in ("Comm", "Other"):
                return f"{spg} {nccl_op}"[:28]
            return f"{spg} {taxonomy.short_kernel_label(str(n.meta.get('top_kernel') or n.op), n.kind, n.op)}"[:28]
        return taxonomy.short_kernel_label(str(n.meta.get("top_kernel") or n.op), n.kind, n.op)[:28]

    def _make_cc_node(
        cc_id: str,
        n: OpNode,
        role: str,
        *,
        delta_d_ms: float = 0.0,
        delta_g_ms: float = 0.0,
        evidence_ms: float = 0.0,
    ) -> dict[str, Any]:
        l1, nkind = _node_l1_and_kind(n)
        s_ms = max(0.0, ((n.start_us or origin_us) - origin_us) / 1e3)
        d_ms = max(0.0, (n.duration_us or 0.0) / 1e3)
        return {
            "id": cc_id,
            "raw_node_id": n.node_id,
            "rank": int(n.rank),
            "op": str(n.op)[:64],
            "label": _short_label_for_node(n),
            "l1": l1,
            "kind": nkind,
            "start_ms": round(s_ms, 3),
            "dur_ms": round(d_ms, 3),
            "delta_d_ms": round(float(delta_d_ms), 3),
            "delta_g_ms": round(float(delta_g_ms), 3),
            "evidence_ms": round(float(evidence_ms), 3),
            "role": role,
            "window_ms": _clamp_view_window(s_ms, s_ms + d_ms, step_span_ms, min_half_ms=20.0, max_half_ms=120.0),
        }

    # --- Mode A: Root-Cause Propagation Subgraph ---
    raw_rcs = diag.get("root_causes") if isinstance(diag, dict) and isinstance(diag.get("root_causes"), list) else []
    allow_root_cause = n_ranks > 1 and clock_alignment_mode not in ("single_rank", "unaligned") and bool(raw_rcs)

    if allow_root_cause:
        rc_cands: list[tuple[int, float, dict[str, Any], OpNode]] = []
        for rc in raw_rcs:
            if not isinstance(rc, dict):
                continue
            nid = str(rc.get("node_id") or "")
            node = valid_nodes.get(nid)
            if node is None:
                continue
            rel = ((node.start_us or origin_us) - origin_us) / step_span_us if step_span_us > 0.0 else 0.5
            is_steady = 1 if (0.005 <= rel <= 0.98) else 0
            ev_ms = float(rc.get("evidence_ms") or 0.0)
            rc_cands.append((is_steady, ev_ms, rc, node))
        rc_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)

        # Pick up to 4 diverse seeds (avoiding near-duplicate timestamps on the same rank)
        seeds: list[tuple[dict[str, Any], OpNode]] = []
        used_rank_ts: list[tuple[int, float]] = []
        for _st, _ev, rc, node in rc_cands:
            if len(seeds) >= 4:
                break
            ts = float(node.start_us or 0.0)
            if any(rk == node.rank and abs(ts - prev_ts) < 5000.0 for rk, prev_ts in used_rank_ts):
                continue
            seeds.append((rc, node))
            used_rank_ts.append((node.rank, ts))

        if seeds:
            succs = inst.succs_map()
            # Pre-index multi-rank collectives per rank (sorted by start_us) for fast cross-stream rendezvous lookup
            coll_info: dict[str, tuple[float, int, str, list[str]]] = {}
            rank_colls: dict[int, list[tuple[float, str, str]]] = defaultdict(list)
            for cid, members in inst.collectives.items():
                vmem = [valid_nodes[m] for m in members if m in valid_nodes]
                if len(vmem) < 2:
                    continue
                max_w = max(float(m.barrier_wait_us or 0.0) for m in vmem)
                strag = max(vmem, key=lambda m: (float(m.start_us or 0.0), -m.rank))
                pg_raw = str(strag.meta.get("pg_label") or strag.meta.get("pg_domain") or strag.comm_scope or "comm")
                _, spg = _short_pg_name(pg_raw)
                m_ids = [m.node_id for m in vmem]
                coll_info[cid] = (max_w, int(strag.rank), spg, m_ids)
                for m in vmem:
                    rank_colls[m.rank].append((float(m.start_us or 0.0), m.node_id, cid))
            rank_coll_starts: dict[int, list[float]] = {}
            for rk, lst in rank_colls.items():
                lst.sort(key=lambda x: x[0])
                rank_coll_starts[rk] = [x[0] for x in lst]

            raw_to_cc: dict[str, str] = {}
            cc_nodes: list[dict[str, Any]] = []
            cc_edges_map: dict[tuple[str, str], dict[str, Any]] = {}

            def _ensure_node(
                node: OpNode,
                role: str,
                *,
                delta_d_ms: float = 0.0,
                delta_g_ms: float = 0.0,
                evidence_ms: float = 0.0,
            ) -> str | None:
                if node.node_id in raw_to_cc:
                    return raw_to_cc[node.node_id]
                if len(cc_nodes) >= max_nodes:
                    return None
                cid_str = f"cc{len(cc_nodes)}"
                raw_to_cc[node.node_id] = cid_str
                cc_nodes.append(
                    _make_cc_node(
                        cid_str,
                        node,
                        role,
                        delta_d_ms=delta_d_ms,
                        delta_g_ms=delta_g_ms,
                        evidence_ms=evidence_ms,
                    )
                )
                return cid_str

            def _add_cc_edge(src_cc: str, dst_cc: str, kind: str, wait_ms: float | None, label: str) -> None:
                if src_cc == dst_cc or len(cc_edges_map) >= max_edges:
                    return
                if (src_cc, dst_cc) not in cc_edges_map:
                    cc_edges_map[(src_cc, dst_cc)] = {
                        "src": src_cc,
                        "dst": dst_cc,
                        "kind": kind,
                        "wait_ms": round(wait_ms, 3) if wait_ms is not None else None,
                        "label": label[:48],
                    }

            def _find_next_significant(start_nid: str, max_skip: int = 10) -> tuple[OpNode | None, int]:
                """Walk forward along succs skipping tiny <100us glue ops to reach a meaningful op/comm."""
                cur_id = start_nid
                visited: set[str] = {start_nid}
                for hop in range(1, max_skip + 1):
                    cands = [valid_nodes[v] for v in succs.get(cur_id, ()) if v in valid_nodes and v not in visited]
                    if not cands:
                        return None, hop
                    # Prefer collective/comm, then CP node, then earliest start
                    cands.sort(
                        key=lambda n: (
                            0 if (n.comm_semantics.carries_comm() and n.collective_id in coll_info) else 1,
                            0 if n.node_id in cp_ids else 1,
                            float(n.start_us or 0.0),
                        )
                    )
                    nxt = cands[0]
                    visited.add(nxt.node_id)
                    if (
                        nxt.comm_semantics.carries_comm()
                        or (nxt.duration_us or 0.0) >= 150.0
                        or (nxt.node_id in cp_ids and (nxt.duration_us or 0.0) >= 50.0)
                    ):
                        return nxt, hop
                    cur_id = nxt.node_id
                return valid_nodes.get(cur_id) if cur_id != start_nid else None, max_skip

            def _find_nearby_straggler_coll(node: OpNode) -> tuple[OpNode, str, float, str] | None:
                """Find a cross-stream collective on ``node.rank`` immediately following ``node.end_us``."""
                lst = rank_colls.get(node.rank)
                starts = rank_coll_starts.get(node.rank)
                if not lst or not starts:
                    return None
                t_end = float(node.end_us or node.start_us or 0.0)
                idx = bisect.bisect_left(starts, t_end - 500.0)
                best: tuple[float, OpNode, str, float, str] | None = None
                for i in range(idx, min(len(lst), idx + 8)):
                    c_start, c_nid, cid = lst[i]
                    gap = c_start - t_end
                    if gap > 25_000.0:
                        break
                    info = coll_info.get(cid)
                    if info is None:
                        continue
                    max_w, strag_rk, spg, _mids = info
                    if max_w < 200.0:
                        continue
                    c_node = valid_nodes.get(c_nid)
                    if c_node is None or c_node.node_id == node.node_id:
                        continue
                    # Strongly prefer collectives where this rank IS the straggler
                    score = (max_w * 2.0 if strag_rk == node.rank else max_w * 0.5) - max(0.0, gap) * 0.1
                    if best is None or score > best[0]:
                        best = (score, c_node, cid, max_w, spg)
                if best is None:
                    return None
                return best[1], best[2], best[3], best[4]

            for rc, seed_node in seeds:
                if len(cc_nodes) >= max_nodes:
                    break
                cur_cc = _ensure_node(
                    seed_node,
                    "root_cause",
                    delta_d_ms=float(rc.get("delta_d_ms") or 0.0),
                    delta_g_ms=float(rc.get("delta_g_ms") or 0.0),
                    evidence_ms=float(rc.get("evidence_ms") or 0.0),
                )
                if cur_cc is None:
                    break
                cur_node = seed_node

                # Trace up to 3 hops forward per seed (root -> [op] -> straggler_barrier -> propagated_cp)
                hit_barrier = False
                for _step in range(3):
                    if len(cc_nodes) >= max_nodes or len(cc_edges_map) >= max_edges:
                        break
                    # Check if cur_node itself is already a collective
                    if cur_node.collective_id and cur_node.collective_id in coll_info and not hit_barrier:
                        hit_barrier = True
                        max_w, _srk, spg, mids = coll_info[cur_node.collective_id]
                        # Find downstream propagated node on a peer rank (or same rank) on CP
                        peer_next: OpNode | None = None
                        for mid in mids:
                            cand, _ = _find_next_significant(mid, max_skip=8)
                            if cand is not None and cand.node_id != cur_node.node_id:
                                if peer_next is None or (cand.node_id in cp_ids and peer_next.node_id not in cp_ids):
                                    peer_next = cand
                                    if cand.node_id in cp_ids and cand.rank != cur_node.rank:
                                        break
                        if peer_next is not None:
                            nxt_cc = _ensure_node(peer_next, "propagated_cp")
                            if nxt_cc is not None:
                                w_ms = max_w / 1e3
                                _add_cc_edge(
                                    cur_cc,
                                    nxt_cc,
                                    "collective",
                                    w_ms,
                                    f"{spg} w_p={w_ms:.1f}ms",
                                )
                                cur_cc = nxt_cc
                                cur_node = peer_next
                                continue
                        break

                    # Check cross-stream straggler collective first if not yet hit a barrier
                    if not hit_barrier:
                        coll_hit = _find_nearby_straggler_coll(cur_node)
                        if coll_hit is not None:
                            c_node, cid, max_w, spg = coll_hit
                            b_cc = _ensure_node(c_node, "straggler_barrier")
                            if b_cc is not None:
                                w_ms = max_w / 1e3
                                edge_kind = "collective" if c_node.stream == cur_node.stream else "sync"
                                _add_cc_edge(
                                    cur_cc,
                                    b_cc,
                                    edge_kind,
                                    w_ms,
                                    f"{spg} barrier w_p={w_ms:.1f}ms",
                                )
                                cur_cc = b_cc
                                cur_node = c_node
                                hit_barrier = True
                                # Also attach 1 downstream propagated op after barrier
                                _, _, _, mids = coll_info[cid]
                                down_node: OpNode | None = None
                                for mid in [c_node.node_id] + [m for m in mids if m != c_node.node_id]:
                                    cand, _ = _find_next_significant(mid, max_skip=8)
                                    if cand is not None and cand.node_id != c_node.node_id:
                                        if down_node is None or (cand.node_id in cp_ids and down_node.node_id not in cp_ids):
                                            down_node = cand
                                            if cand.node_id in cp_ids:
                                                break
                                if down_node is not None and len(cc_nodes) < max_nodes:
                                    d_cc = _ensure_node(down_node, "propagated_cp")
                                    if d_cc is not None:
                                        _add_cc_edge(
                                            b_cc,
                                            d_cc,
                                            "collective" if down_node.rank != c_node.rank else "stream_order",
                                            w_ms if down_node.rank != c_node.rank else None,
                                            f"{spg} -> r{down_node.rank}" if down_node.rank != c_node.rank else "downstream CP",
                                        )
                                        cur_cc = d_cc
                                        cur_node = down_node
                                continue

                    # Direct graph successor along inst.edges
                    nxt_node, hops = _find_next_significant(cur_node.node_id, max_skip=10)
                    if nxt_node is None:
                        break
                    is_bar = bool(nxt_node.collective_id and nxt_node.collective_id in coll_info)
                    role = "straggler_barrier" if is_bar else "propagated_cp"
                    nxt_cc = _ensure_node(nxt_node, role)
                    if nxt_cc is None:
                        break
                    if is_bar:
                        hit_barrier = True
                        max_w, _srk, spg, _mids = coll_info[nxt_node.collective_id]  # type: ignore[index]
                        w_ms = max_w / 1e3
                        _add_cc_edge(cur_cc, nxt_cc, "collective", w_ms, f"{spg} w_p={w_ms:.1f}ms")
                    else:
                        lbl = "stream_order" if hops == 1 else f"stream (+{hops} ops)"
                        _add_cc_edge(cur_cc, nxt_cc, "stream_order", None, lbl)
                    cur_cc = nxt_cc
                    cur_node = nxt_node

            if cc_nodes:
                cc_nodes.sort(key=lambda x: (x["start_ms"], x["id"]))
                return {
                    "available": True,
                    "mode": "root_cause_propagation",
                    "note": (
                        f"Root-cause propagation: {len(seeds)} top root cause(s) traced across "
                        f"{len(cc_nodes)} nodes and {len(cc_edges_map)} edges."
                    ),
                    "nodes": cc_nodes[:max_nodes],
                    "edges": list(cc_edges_map.values())[:max_edges],
                }

    # --- Mode B: Critical Path Backbone Fallback (single-rank / unaligned / no root-cause anomalies) ---
    cp_valid = [(idx, valid_nodes[nid]) for idx, nid in enumerate(cp_path_list) if nid in valid_nodes]
    if not cp_valid:
        return {
            "available": False,
            "mode": "critical_path_backbone",
            "note": "No valid critical-path nodes available.",
            "nodes": [],
            "edges": [],
        }

    cap = min(12, max_nodes)
    if len(cp_valid) <= cap:
        chosen = cp_valid
    else:
        # Select top-12 heaviest spans along P with soft kind diversity so the backbone tells the full step story
        ranked = sorted(cp_valid, key=lambda pair: float(pair[1].duration_us or 0.0), reverse=True)
        picked: list[tuple[int, OpNode]] = []
        picked_ids: set[str] = set()
        kind_counts: dict[str, int] = defaultdict(int)
        for pair in ranked:
            if len(picked) >= cap:
                break
            k_key = f"{_classify_op_phase(pair[1])}:{pair[1].kind}"
            if kind_counts[k_key] >= 3 and len(ranked) > cap * 2:
                continue
            picked.append(pair)
            picked_ids.add(pair[1].node_id)
            kind_counts[k_key] += 1
        if len(picked) < cap:
            for pair in ranked:
                if len(picked) >= cap:
                    break
                if pair[1].node_id not in picked_ids:
                    picked.append(pair)
                    picked_ids.add(pair[1].node_id)
        picked.sort(key=lambda pair: pair[0])
        chosen = picked

    bb_nodes: list[dict[str, Any]] = []
    for i, (_pidx, n) in enumerate(chosen):
        is_bar = bool(n.comm_semantics.carries_comm() and (n.barrier_wait_us or 0.0) >= 500.0)
        bb_nodes.append(
            _make_cc_node(
                f"cp{i}",
                n,
                "straggler_barrier" if is_bar else "propagated_cp",
            )
        )

    bb_edges: list[dict[str, Any]] = []
    for i in range(len(chosen) - 1):
        pidx_a, na = chosen[i]
        pidx_b, nb = chosen[i + 1]
        hops = max(1, pidx_b - pidx_a)
        is_coll = na.comm_semantics.carries_comm() or nb.comm_semantics.carries_comm()
        wait_us = (nb.barrier_wait_us or 0.0) if nb.comm_semantics.carries_comm() else (
            (na.barrier_wait_us or 0.0) if na.comm_semantics.carries_comm() else 0.0
        )
        w_ms = round(wait_us / 1e3, 3) if (is_coll and wait_us > 0.0) else None
        if is_coll:
            comm_n = nb if nb.comm_semantics.carries_comm() else na
            _, spg = _short_pg_name(str(comm_n.meta.get("pg_label") or comm_n.comm_scope or "comm"))
            lbl = f"{spg} w_p={w_ms:.1f}ms" if w_ms is not None else f"{spg} comm"
        else:
            lbl = "stream_order" if hops == 1 else f"CP (+{hops} ops)"
        bb_edges.append(
            {
                "src": f"cp{i}",
                "dst": f"cp{i + 1}",
                "kind": "collective" if is_coll else "stream_order",
                "wait_ms": w_ms,
                "label": lbl[:48],
            }
        )

    reason = (
        "single-rank trace"
        if clock_alignment_mode == "single_rank"
        else ("unaligned multi-rank clocks" if clock_alignment_mode == "unaligned" else "no root-cause anomalies above threshold")
    )
    return {
        "available": True,
        "mode": "critical_path_backbone",
        "note": f"Critical-path backbone ({len(bb_nodes)} heaviest spans along P; {reason}).",
        "nodes": bb_nodes,
        "edges": bb_edges[:max_edges],
    }


def build_execution_graph_view(
    inst: ExecutionInstance,
    obs: dict[str, Any],
    diag: dict[str, Any] | None = None,
    *,
    cp_path_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Fold ``ExecutionInstance`` into a compact (<30 KB) ``execution_graph_view.v1`` graph payload.

    Exposes BOTH:
    - View A: Semantic layered execution DAG (``phases[]``, ``nodes[]`` <=32, ``edges[]`` <=56)
      with strictly acyclic forward edges (``is_back_edge`` flagged on backward arcs) and
      global critical-path time ``cp_ms`` (never divided by ``n_ranks``) vs per-rank ``per_rank_ms``.
    - View B: ``causal_chain`` (Root-cause propagation subgraph, falling back to
      ``critical_path_backbone`` when single-rank or no root-cause anomalies exist).
    """
    obs = obs if isinstance(obs, dict) else {}
    valid_nodes = {nid: n for nid, n in inst.nodes.items() if n.is_valid}
    ranks = sorted({n.rank for n in valid_nodes.values()} | {k.rank for k in inst.kernels})
    n_ranks = max(1, len(ranks))

    origin_us = inst.step_start_us()
    step_span_us = max(0.0, inst.step_span_us())
    summ = obs.get("summary") if isinstance(obs.get("summary"), dict) else {}
    step_span_ms = float(summ.get("step_span_ms") or (step_span_us / 1e3))
    if step_span_us <= 0.0 and step_span_ms > 0.0:
        step_span_us = step_span_ms * 1e3

    clock_mode = _resolve_clock_alignment_mode(inst, obs, n_ranks)

    # Resolve ordered critical-path node list without redundant recomputation when provided
    if cp_path_ids is not None:
        cp_path_list = list(cp_path_ids)
    else:
        obs_cp = obs.get("critical_path") if isinstance(obs.get("critical_path"), dict) else {}
        if isinstance(obs_cp.get("path_node_ids"), list) and obs_cp["path_node_ids"]:
            cp_path_list = list(obs_cp["path_node_ids"])
        elif valid_nodes:
            cp_path_list = list(critical_path(inst).get("path_node_ids") or ())
        else:
            cp_path_list = []

    cp_ids = set(cp_path_list)
    cp_edge_set = {(cp_path_list[i], cp_path_list[i + 1]) for i in range(len(cp_path_list) - 1)}
    obs_cp_len = (obs.get("critical_path") or {}).get("path_length_ms") if isinstance(obs.get("critical_path"), dict) else None
    if obs_cp_len is not None:
        critical_path_ms = float(obs_cp_len)
    else:
        critical_path_ms = sum((valid_nodes[nid].duration_us or 0.0) for nid in cp_ids if nid in valid_nodes) / 1e3

    if not valid_nodes:
        return {
            "schema": _EXECUTION_GRAPH_VIEW_SCHEMA,
            "stats": {
                "raw_op_nodes": len(inst.nodes),
                "raw_edges": len(inst.edges),
                "folded_nodes": 0,
                "folded_edges": 0,
                "n_ranks": n_ranks,
                "step_span_ms": round(step_span_ms, 3),
                "critical_path_ms": round(critical_path_ms, 3),
                "clock_alignment_mode": clock_mode,
            },
            "phases": [],
            "nodes": [],
            "edges": [],
            "causal_chain": {
                "available": False,
                "mode": "critical_path_backbone",
                "note": "No valid operation nodes present.",
                "nodes": [],
                "edges": [],
            },
        }

    # --- Step 1: Phase attribution (explicit first, then enclosing/nearest named phase, else "step") ---
    explicit_phase: dict[str, str] = {}
    phase_starts_explicit: dict[str, list[float]] = defaultdict(list)
    phase_bounds_explicit: dict[str, list[float]] = {}  # phase -> [min_s, max_e]
    for nid, n in valid_nodes.items():
        ph = _classify_op_phase(n)
        if ph:
            explicit_phase[nid] = ph
            s_us = float(n.start_us or 0.0)
            e_us = float(n.end_us or s_us)
            phase_starts_explicit[ph].append(s_us)
            b = phase_bounds_explicit.get(ph)
            if b is None:
                phase_bounds_explicit[ph] = [s_us, e_us]
            else:
                if s_us < b[0]:
                    b[0] = s_us
                if e_us > b[1]:
                    b[1] = e_us

    # Also incorporate swimlane phase_bookmarks if present
    sw = obs.get("overlap_swimlane") if isinstance(obs.get("overlap_swimlane"), dict) else {}
    for bm in (sw.get("phase_bookmarks") or []):
        if not isinstance(bm, dict):
            continue
        p_raw = str(bm.get("phase") or "").lower()
        p_key = (
            "optimizer" if "opt" in p_raw
            else ("grad_sync" if "grad" in p_raw else ("backward" if ("bwd" in p_raw or "back" in p_raw) else ("forward" if ("fwd" in p_raw or "forw" in p_raw) else "")))
        )
        if p_key and bm.get("start_ms") is not None and bm.get("end_ms") is not None:
            bs = origin_us + float(bm["start_ms"]) * 1e3
            be = origin_us + float(bm["end_ms"]) * 1e3
            if p_key not in phase_bounds_explicit and be > bs:
                phase_bounds_explicit[p_key] = [bs, be]
                phase_starts_explicit[p_key].append(0.5 * (bs + be))

    named_phases_present = [p for p in _PHASE_CANON_ORDER if p in phase_bounds_explicit]
    phase_median_us: dict[str, float] = {}
    for p in named_phases_present:
        st_list = sorted(phase_starts_explicit[p])
        phase_median_us[p] = st_list[len(st_list) // 2] if st_list else 0.5 * sum(phase_bounds_explicit[p])

    node_phase: dict[str, str] = {}
    if named_phases_present:
        for nid, n in valid_nodes.items():
            ph = explicit_phase.get(nid, "")
            if not ph:
                mid = 0.5 * (float(n.start_us or 0.0) + float(n.end_us or 0.0))
                containing = [
                    p for p in named_phases_present
                    if phase_bounds_explicit[p][0] <= mid <= phase_bounds_explicit[p][1]
                ]
                if len(containing) == 1:
                    ph = containing[0]
                elif len(containing) > 1:
                    ph = min(containing, key=lambda p: abs(mid - phase_median_us[p]))
                else:
                    ph = min(
                        named_phases_present,
                        key=lambda p: min(
                            abs(mid - phase_bounds_explicit[p][0]),
                            abs(mid - phase_bounds_explicit[p][1]),
                        ),
                    )
            node_phase[nid] = ph
    else:
        for nid in valid_nodes:
            node_phase[nid] = "step"

    # --- Step 2: Fold raw OpNodes into (phase, semantic_group) buckets ---
    buckets: dict[str, dict[str, Any]] = {}
    raw_to_bucket: dict[str, str] = {}

    for nid, n in valid_nodes.items():
        ph = node_phase[nid]
        gkey, glbl, nkind, l1, pg_val = _classify_op_group(n, ph)
        fid = f"{ph}:{gkey}"
        raw_to_bucket[nid] = fid

        b = buckets.get(fid)
        if b is None:
            b = {
                "id": fid,
                "phase": ph,
                "group_key": gkey,
                "label": glbl,
                "kind": nkind,
                "l1": l1,
                "pg": pg_val,
                "total_us": 0.0,
                "cp_us": 0.0,
                "calls": 0,
                "starts": [],
                "per_rank_us": defaultdict(float),
                "raw_name_us": defaultdict(float),
                "raw_name_cnt": defaultdict(int),
                "op_node_count": 0,
                "streams": set(),
                "layers": set(),
                "mbs": set(),
                "peak": None,  # (dur_us, start_us, end_us, rank)
                "wait_us": 0.0,
                "body_us": 0.0,
                "raw_comm_ids": [],
                "is_root_cause": False,
                "root_evidence_ms": 0.0,
                "root_peak": None,  # (ev_ms, start_us, end_us, rank)
            }
            buckets[fid] = b

        dur = float(n.duration_us or 0.0)
        s_us = float(n.start_us or 0.0)
        e_us = float(n.end_us or s_us)
        b["total_us"] += dur
        if nid in cp_ids:
            b["cp_us"] += dur
        k_cnt = int(n.meta.get("kernel_count") or len(n.kernel_ids) or 1)
        b["calls"] += k_cnt
        b["op_node_count"] += 1
        b["starts"].append(s_us)
        b["per_rank_us"][n.rank] += dur
        st_val = n.meta.get("stream_id")
        if st_val is None and n.stream:
            st_str = str(n.stream)
            if st_str.startswith("stream_") and st_str[7:].isdigit():
                st_val = int(st_str[7:])
            elif st_str.isdigit():
                st_val = int(st_str)
            elif st_str not in ("compute", "comm"):
                st_val = st_str
        if st_val is not None:
            b["streams"].add(str(st_val))
        if n.layer is not None and int(n.layer) >= 0:
            b["layers"].add(int(n.layer))
        if n.microbatch is not None and int(n.microbatch) >= 0:
            b["mbs"].add(int(n.microbatch))

        raw_nm = str(n.meta.get("top_kernel") or n.op or n.kind or "")[:120]
        if raw_nm:
            b["raw_name_us"][raw_nm] += dur
            b["raw_name_cnt"][raw_nm] += k_cnt

        pk = b["peak"]
        if pk is None or dur > pk[0]:
            b["peak"] = (dur, s_us, e_us, int(n.rank))

        if nkind == "comm":
            b["wait_us"] += float(n.barrier_wait_us or 0.0)
            b["body_us"] += float(n.comm_body_us if n.comm_body_us is not None else dur)
            if n.collective_id:
                b["raw_comm_ids"].append(n.collective_id)
            if not b["pg"] and pg_val:
                b["pg"] = pg_val

    # Annotate root causes onto folded buckets
    if isinstance(diag, dict) and isinstance(diag.get("root_causes"), list):
        for rc in diag["root_causes"]:
            if not isinstance(rc, dict):
                continue
            rnid = str(rc.get("node_id") or "")
            fid = raw_to_bucket.get(rnid)
            if fid is None or fid not in buckets:
                continue
            ev_ms = float(rc.get("evidence_ms") or 0.0)
            b = buckets[fid]
            b["is_root_cause"] = True
            if ev_ms > b["root_evidence_ms"]:
                b["root_evidence_ms"] = ev_ms
                rn = valid_nodes.get(rnid)
                if rn is not None:
                    b["root_peak"] = (ev_ms, float(rn.start_us or 0.0), float(rn.end_us or 0.0), int(rn.rank))

    # --- Step 3: Optional synthetic sync node when device_sync_serialization / sync_bubbles is material ---
    ds = obs.get("device_sync_serialization") if isinstance(obs.get("device_sync_serialization"), dict) else {}
    sb = obs.get("sync_bubbles") if isinstance(obs.get("sync_bubbles"), dict) else {}
    ds_ser_ms = float(ds.get("serialized_async_per_rank_ms") or 0.0) if ds.get("applicable") else 0.0
    sb_drain_ms = float(sb.get("sync_drain_bubble_per_rank_ms") or 0.0) if sb.get("applicable") else 0.0
    sync_node_id: str | None = None
    sync_blocked_ms = 0.0
    sync_win_ms: list[float] | None = None
    sync_side_cats: list[str] = []

    if ds_ser_ms >= 0.5 or sb_drain_ms >= 2.0:
        if ds_ser_ms >= 0.5:
            sync_blocked_ms = ds_ser_ms
            top_ev = (ds.get("top_sync_events") or [None])[0]
            ev_start_ms = float(top_ev.get("start_ms") or 0.0) if isinstance(top_ev, dict) else 0.0
            ev_dur_ms = float(top_ev.get("dur_ms") or 1.0) if isinstance(top_ev, dict) else 1.0
            ev_rank = int(top_ev.get("rank") or 0) if isinstance(top_ev, dict) else 0
            sync_label = "DeviceSync Barrier"
            sync_raw_name = "cudaDeviceSynchronize"
            sync_calls = max(1, int(ds.get("blocking_sync_count") or 1) // n_ranks)
            for row in (ds.get("side_stream_breakdown") or [])[:3]:
                if isinstance(row, dict) and row.get("category"):
                    sync_side_cats.append(str(row["category"]))
        else:
            sync_blocked_ms = sb_drain_ms
            top_ev = (sb.get("top_bubbles") or [None])[0]
            ev_start_ms = float(top_ev.get("start_ms") or 0.0) if isinstance(top_ev, dict) else 0.0
            ev_dur_ms = float(top_ev.get("sync_dur_ms") or 1.0) if isinstance(top_ev, dict) else 1.0
            ev_rank = int(top_ev.get("rank") or 0) if isinstance(top_ev, dict) else 0
            top_api = str(top_ev.get("api") or "cudaStreamSynchronize") if isinstance(top_ev, dict) else "cudaStreamSynchronize"
            sync_label = "StreamSync Drain"
            sync_raw_name = top_api
            sync_calls = max(1, int(sb.get("bubble_sync_count") or 1) // n_ranks)

        # Normalize ev_start_ms (passes emit absolute us/1e3 or step-relative ms depending on origin_us)
        if origin_us > 1e6 and ev_start_ms > step_span_ms * 1.5:
            ev_start_ms = max(0.0, ev_start_ms - origin_us / 1e3)
        ev_start_ms = max(0.0, min(step_span_ms, ev_start_ms))
        sync_win_ms = _clamp_view_window(ev_start_ms, ev_start_ms + ev_dur_ms, step_span_ms)
        ev_abs_us = origin_us + ev_start_ms * 1e3

        # Pick phase for sync node
        if named_phases_present:
            sync_ph = min(
                named_phases_present,
                key=lambda p: (
                    0.0
                    if phase_bounds_explicit[p][0] <= ev_abs_us <= phase_bounds_explicit[p][1]
                    else min(abs(ev_abs_us - phase_bounds_explicit[p][0]), abs(ev_abs_us - phase_bounds_explicit[p][1]))
                ),
            )
        else:
            sync_ph = "step"

        sync_node_id = f"{sync_ph}:sync:barrier"
        buckets[sync_node_id] = {
            "id": sync_node_id,
            "phase": sync_ph,
            "group_key": "sync:barrier",
            "label": sync_label,
            "kind": "sync",
            "l1": "other",
            "pg": None,
            "total_us": sync_blocked_ms * 1e3 * n_ranks,
            "cp_us": 0.0,
            "calls": sync_calls * n_ranks,
            "starts": [ev_abs_us],
            "per_rank_us": {r: sync_blocked_ms * 1e3 for r in ranks},
            "raw_name_us": {sync_raw_name: sync_blocked_ms * 1e3},
            "raw_name_cnt": {sync_raw_name: sync_calls * n_ranks},
            "op_node_count": sync_calls * n_ranks,
            "streams": set(),
            "layers": set(),
            "mbs": set(),
            "peak": (ev_dur_ms * 1e3, ev_abs_us, ev_abs_us + ev_dur_ms * 1e3, ev_rank),
            "wait_us": 0.0,
            "body_us": 0.0,
            "raw_comm_ids": [],
            "is_root_cause": False,
            "root_evidence_ms": 0.0,
            "root_peak": None,
        }

    # --- Step 4: Cap buckets to <= 32, folding tail buckets cleanly into same-phase fallback ---
    max_folded_nodes = 32
    if len(buckets) > max_folded_nodes:
        must_keep = {fid for fid, b in buckets.items() if b["is_root_cause"] or b["kind"] == "sync"}
        rest = [fid for fid in buckets if fid not in must_keep]
        rest.sort(
            key=lambda fid: (
                buckets[fid]["cp_us"] * 2.0 + buckets[fid]["total_us"] / n_ranks,
                fid,
            ),
            reverse=True,
        )
        keep_ids = set(list(must_keep)[:max_folded_nodes])
        for fid in rest:
            if len(keep_ids) >= max_folded_nodes:
                break
            keep_ids.add(fid)

        # Remap pruned buckets to largest kept bucket in the same phase
        kept_by_phase: dict[str, str] = {}
        for fid in sorted(keep_ids, key=lambda x: buckets[x]["total_us"], reverse=True):
            ph = buckets[fid]["phase"]
            if ph not in kept_by_phase:
                kept_by_phase[ph] = fid

        remap: dict[str, str] = {}
        for fid in list(buckets.keys()):
            if fid in keep_ids:
                remap[fid] = fid
                continue
            target_fid = kept_by_phase.get(buckets[fid]["phase"])
            if target_fid is not None:
                remap[fid] = target_fid
                tb = buckets[target_fid]
                sb_old = buckets[fid]
                tb["total_us"] += sb_old["total_us"]
                tb["cp_us"] += sb_old["cp_us"]
                tb["calls"] += sb_old["calls"]
                tb["op_node_count"] += sb_old["op_node_count"]
                tb["streams"].update(sb_old["streams"])
                tb["layers"].update(sb_old["layers"])
                tb["mbs"].update(sb_old["mbs"])
                for rn_k, rn_c in sb_old["raw_name_cnt"].items():
                    tb["raw_name_cnt"][rn_k] += rn_c
                for rk, val in sb_old["per_rank_us"].items():
                    tb["per_rank_us"][rk] += val
            del buckets[fid]

        for rnid, fid in list(raw_to_bucket.items()):
            new_fid = remap.get(fid)
            if new_fid is not None:
                raw_to_bucket[rnid] = new_fid
            else:
                del raw_to_bucket[rnid]

    # --- Step 5: Compute deterministic col_order within each phase & materialize nodes[] ---
    co = obs.get("comm_overlap") if isinstance(obs.get("comm_overlap"), dict) else {}
    comm_by_pg = co.get("comm_by_pg") if isinstance(co.get("comm_by_pg"), dict) else {}

    # Compute total body_us per pg across comm buckets to apportion exposed_per_rank_ms accurately across phases
    pg_body_total_us: dict[str, float] = defaultdict(float)
    for b in buckets.values():
        if b["kind"] == "comm" and b["pg"]:
            pg_body_total_us[str(b["pg"])] += b["body_us"]

    present_phases = (
        [p for p in _PHASE_CANON_ORDER if any(b["phase"] == p for b in buckets.values())]
        if named_phases_present
        else ["step"]
    )
    phase_order_idx = {p: i for i, p in enumerate(present_phases)}

    buckets_by_phase: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in buckets.values():
        starts = b["starts"]
        starts.sort()
        b["median_start_us"] = starts[len(starts) // 2] if starts else origin_us
        buckets_by_phase[b["phase"]].append(b)

    nodes_out: list[dict[str, Any]] = []
    node_by_id: dict[str, dict[str, Any]] = {}
    node_pos: dict[str, tuple[int, int]] = {}
    comm_bucket_metrics: dict[str, dict[str, Any]] = {}

    for ph in present_phases:
        ph_buckets = buckets_by_phase.get(ph, [])
        ph_buckets.sort(key=lambda b: (b["median_start_us"], b["id"]))
        for col_idx, b in enumerate(ph_buckets):
            per_rk_ms = (b["total_us"] / n_ranks) / 1e3
            # CRITICAL: cp_ms is strictly from global critical path P (NO / n_ranks division!)
            cp_ms = b["cp_us"] / 1e3
            cp_share = (100.0 * cp_ms / critical_path_ms) if critical_path_ms > 0.0 else 0.0
            pct_step = (100.0 * per_rk_ms / step_span_ms) if step_span_ms > 0.0 else 0.0
            raw_calls = int(b["calls"])
            calls_per_rk: int | float = (
                raw_calls // n_ranks if (raw_calls % n_ranks == 0) else round(raw_calls / n_ranks, 1)
            )
            r_vals = [v for v in b["per_rank_us"].values() if v > 0.0]
            skew = (max(r_vals) / min(r_vals)) if (len(r_vals) >= 2 and min(r_vals) > 0.0) else 1.0

            top_raw = (
                max(b["raw_name_us"].items(), key=lambda kv: (kv[1], kv[0]))[0]
                if b["raw_name_us"]
                else b["label"]
            )
            op_regex = _execution_graph_clean_op_regex(top_raw)

            # Determine peak_window_ms & peak_rank (prefer root_cause peak or steady-state comm worst_barrier)
            peak_rank = 0
            peak_win = [0.0, round(min(step_span_ms, 500.0), 2)]
            if b["root_peak"] is not None:
                _, rs, re_us, rrk = b["root_peak"]
                peak_rank = rrk
                peak_win = _clamp_view_window((rs - origin_us) / 1e3, (re_us - origin_us) / 1e3, step_span_ms)
            elif b["peak"] is not None:
                _, ps, pe_us, prk = b["peak"]
                peak_rank = prk
                peak_win = _clamp_view_window((ps - origin_us) / 1e3, (pe_us - origin_us) / 1e3, step_span_ms)

            # Comm PG metrics for this bucket
            if b["kind"] == "comm":
                pg_key = str(b["pg"] or "comm")
                pg_row = comm_by_pg.get(pg_key) if isinstance(comm_by_pg.get(pg_key), dict) else {}
                w_ms = (b["wait_us"] / n_ranks) / 1e3
                body_ms = (b["body_us"] / n_ranks) / 1e3
                tot_pg_body = pg_body_total_us.get(pg_key, 0.0)
                if pg_row and tot_pg_body > 0.0:
                    frac = b["body_us"] / tot_pg_body
                    exp_ms = float(pg_row.get("exposed_per_rank_ms") or 0.0) * frac
                else:
                    exp_ms = body_ms
                strag_rk: int | None = None
                worst_win: list[float] | None = None
                # Prefer steady-state worst barrier within this bucket's collectives
                best_b_key: tuple[int, float] | None = None
                if clock_mode not in ("single_rank", "unaligned"):
                    seen_cids: set[str] = set()
                    for cid in b["raw_comm_ids"]:
                        if cid in seen_cids:
                            continue
                        seen_cids.add(cid)
                        mems = [valid_nodes[m] for m in inst.collectives.get(cid, ()) if m in valid_nodes]
                        if len(mems) < 2:
                            continue
                        strag_n = max(mems, key=lambda m: (float(m.start_us or 0.0), -m.rank))
                        rv_us = float(strag_n.start_us or 0.0)
                        e0_us = min(float(m.start_us or 0.0) for m in mems)
                        e1_us = max(float(m.end_us or rv_us) for m in mems)
                        mw = max(float(m.barrier_wait_us or 0.0) for m in mems)
                        mb = sum(float(m.comm_body_us or 0.0) for m in mems) / len(mems)
                        rel = (rv_us - origin_us) / step_span_us if step_span_us > 0.0 else 0.5
                        steady = 1 if (0.01 <= rel <= 0.98) else 0
                        ck = (steady, mw * 1.5 + mb)
                        if best_b_key is None or ck > best_b_key:
                            best_b_key = ck
                            strag_rk = int(strag_n.rank)
                            worst_win = _clamp_view_window(
                                (e0_us - origin_us) / 1e3,
                                (e1_us - origin_us) / 1e3,
                                step_span_ms,
                            )
                    if worst_win is None and isinstance(pg_row.get("worst_barrier"), dict):
                        wb = pg_row["worst_barrier"]
                        if wb.get("start_ms") is not None:
                            worst_win = _clamp_view_window(
                                float(wb["start_ms"]),
                                float(wb.get("end_ms") or wb["start_ms"]),
                                step_span_ms,
                            )
                            if wb.get("straggler_rank") is not None:
                                strag_rk = int(wb["straggler_rank"])
                if worst_win is not None:
                    peak_win = worst_win
                if strag_rk is not None:
                    peak_rank = strag_rk
                comm_bucket_metrics[b["id"]] = {
                    "pg": pg_key,
                    "wait_ms": round(w_ms, 3),
                    "body_ms": round(body_ms, 3),
                    "exposed_ms": round(exp_ms, 3),
                    "straggler_rank": strag_rk,
                    "worst_window_ms": worst_win or peak_win,
                }

            top_kernels_ir: list[dict[str, Any]] = []
            tot_b_us = float(b["total_us"] or 0.0)
            for k_nm, k_us in sorted(b["raw_name_us"].items(), key=lambda kv: (-kv[1], kv[0]))[:4]:
                k_cnt_val = max(1, int(b["raw_name_cnt"].get(k_nm, 1)))
                k_calls_rk: int | float = (
                    k_cnt_val // n_ranks if (k_cnt_val % n_ranks == 0) else round(k_cnt_val / n_ranks, 1)
                )
                top_kernels_ir.append(
                    {
                        "name": k_nm[:64],
                        "ms_rk": round((k_us / n_ranks) / 1e3, 2),
                        "pct": round(100.0 * k_us / tot_b_us, 1) if tot_b_us > 0.0 else 0.0,
                        "calls_rk": k_calls_rk,
                        "mean_us": round(k_us / k_cnt_val, 1),
                    }
                )
            ir_meta = {
                "op_nodes": int(b["op_node_count"]),
                "kernels": raw_calls,
                "streams": sorted(b["streams"])[:6],
                "ranks": len(r_vals),
                "layers": len(b["layers"]),
                "mbs": len(b["mbs"]),
            }

            node_dict = {
                "id": b["id"],
                "phase": ph,
                "col_order": col_idx,
                "label": b["label"],
                "kind": b["kind"],
                "l1": b["l1"],
                "per_rank_ms": round(per_rk_ms, 3),
                "cp_ms": round(cp_ms, 3),
                "cp_share_pct": round(cp_share, 2),
                "pct_of_step": round(pct_step, 2),
                "calls_per_rank": calls_per_rk,
                "skew": round(skew, 2),
                "is_on_cp": bool(b["cp_us"] > 0.0),
                "is_root_cause": bool(b["is_root_cause"]),
                "root_evidence_ms": round(float(b["root_evidence_ms"]), 3),
                "peak_window_ms": peak_win,
                "peak_rank": int(peak_rank),
                "op_regex": op_regex,
                "top_raw_name": top_raw[:120],
                "pg": b["pg"],
                "ir_meta": ir_meta,
                "kernels": top_kernels_ir,
            }
            nodes_out.append(node_dict)
            node_by_id[b["id"]] = node_dict
            node_pos[b["id"]] = (phase_order_idx[ph], col_idx)

    # --- Step 6: Materialize phases[] with exact per-rank union active duration & global CP time ---
    phase_intervals_by_pr: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    phase_minmax_us: dict[str, list[float]] = {}
    for nid, n in valid_nodes.items():
        ph = node_phase[nid]
        s_us = float(n.start_us or 0.0)
        e_us = float(n.end_us or s_us)
        if e_us > s_us:
            phase_intervals_by_pr[(ph, n.rank)].append((s_us, e_us))
        mm = phase_minmax_us.get(ph)
        if mm is None:
            phase_minmax_us[ph] = [s_us, e_us]
        else:
            if s_us < mm[0]:
                mm[0] = s_us
            if e_us > mm[1]:
                mm[1] = e_us

    phases_out: list[dict[str, Any]] = []
    for ph in present_phases:
        ph_nodes = [n for n in nodes_out if n["phase"] == ph]
        active_us_sum = 0.0
        for rk in ranks:
            ivs = phase_intervals_by_pr.get((ph, rk))
            if ivs:
                active_us_sum += _intervals_len(_merge_intervals(ivs))
        dur_ms = (active_us_sum / n_ranks) / 1e3
        mm = phase_bounds_explicit.get(ph) or phase_minmax_us.get(ph) or [origin_us, origin_us]
        st_ms = max(0.0, (mm[0] - origin_us) / 1e3)
        en_ms = max(st_ms, (mm[1] - origin_us) / 1e3)
        on_cp_ms = sum(float(n["cp_ms"]) for n in ph_nodes)
        phases_out.append(
            {
                "key": ph,
                "label": _PHASE_LABELS.get(ph, ph.title()),
                "start_ms": round(st_ms, 3),
                "end_ms": round(en_ms, 3),
                "dur_ms": round(dur_ms, 3),
                "pct_of_step": round(100.0 * dur_ms / step_span_ms, 2) if step_span_ms > 0.0 else 0.0,
                "on_cp_ms": round(on_cp_ms, 3),
            }
        )

    # --- Step 7: Aggregate REAL inst.edges + collective edges + sync_dma edges (max 56) ---
    raw_edge_acc: dict[tuple[str, str], list[Any]] = {}  # (u, v) -> [count, on_cp, is_xrank]
    for e in inst.edges:
        u_f = raw_to_bucket.get(e.src)
        v_f = raw_to_bucket.get(e.dst)
        if u_f is None or v_f is None or u_f == v_f:
            continue
        if u_f not in node_by_id or v_f not in node_by_id:
            continue
        rec = raw_edge_acc.get((u_f, v_f))
        is_cp_e = (e.src, e.dst) in cp_edge_set
        is_xr = e.kind == EdgeKind.CROSS_RANK_TRANSFER
        if rec is None:
            raw_edge_acc[(u_f, v_f)] = [1, is_cp_e, is_xr]
        else:
            rec[0] += 1
            if is_cp_e:
                rec[1] = True
            if is_xr:
                rec[2] = True

    def _is_back(src_id: str, dst_id: str) -> bool:
        return node_pos[dst_id] <= node_pos[src_id]

    edges_map: dict[tuple[str, str], dict[str, Any]] = {}
    for (u_f, v_f), (cnt, on_cp, is_xr) in raw_edge_acc.items():
        back = _is_back(u_f, v_f)
        edges_map[(u_f, v_f)] = {
            "src": u_f,
            "dst": v_f,
            "kind": "collective" if is_xr else "stream_order",
            "count": int(cnt),
            "on_cp": bool(on_cp),
            "is_back_edge": back,
            "pg": None,
            "wait_ms": None,
            "body_ms": None,
            "exposed_ms": None,
            "straggler_rank": None,
            "blocked_ms": None,
            "label": "PP xfer" if is_xr else "",
            "worst_window_ms": None,
        }

    # Ensure every comm folded node has a collective edge carrying PG wait/body/exposed/straggler metadata
    for c_id, cm in comm_bucket_metrics.items():
        if c_id not in node_by_id:
            continue
        _, spg = _short_pg_name(cm["pg"])
        w_ms = cm["wait_ms"]
        b_ms = cm["body_ms"]
        lbl = f"{spg} · w {w_ms:.0f} / c {b_ms:.0f}ms" if w_ms >= 0.5 else f"{spg} · c {b_ms:.1f}ms"

        # Prefer an existing forward edge touching c_id
        touching_fwd = [
            key for key, ed in edges_map.items()
            if (key[0] == c_id or key[1] == c_id) and not ed["is_back_edge"]
        ]
        if touching_fwd:
            touching_fwd.sort(
                key=lambda k: (
                    1 if edges_map[k]["on_cp"] else 0,
                    1 if k[0] == c_id else 0,
                    edges_map[k]["count"],
                ),
                reverse=True,
            )
            chosen_k = touching_fwd[0]
            ed = edges_map[chosen_k]
            ed["kind"] = "collective"
            ed["pg"] = cm["pg"]
            ed["wait_ms"] = w_ms
            ed["body_ms"] = b_ms
            ed["exposed_ms"] = cm["exposed_ms"]
            ed["straggler_rank"] = cm["straggler_rank"]
            ed["label"] = lbl
            ed["worst_window_ms"] = cm["worst_window_ms"]
        else:
            # Separate NCCL stream without raw stream_order edge to compute: wire to nearest non-comm anchor
            c_pos = node_pos[c_id]
            non_comm = [n["id"] for n in nodes_out if n["kind"] != "comm" and n["id"] != c_id]
            prev_cands = [nid for nid in non_comm if node_pos[nid] < c_pos]
            next_cands = [nid for nid in non_comm if node_pos[nid] > c_pos]
            wired = False
            if prev_cands:
                anchor = max(prev_cands, key=lambda nid: (node_pos[nid][0], node_pos[nid][1], node_by_id[nid]["per_rank_ms"]))
                edges_map[(anchor, c_id)] = {
                    "src": anchor,
                    "dst": c_id,
                    "kind": "collective",
                    "count": max(1, int(node_by_id[c_id]["calls_per_rank"] or 1)),
                    "on_cp": bool(node_by_id[c_id]["is_on_cp"]),
                    "is_back_edge": _is_back(anchor, c_id),
                    "pg": cm["pg"],
                    "wait_ms": w_ms,
                    "body_ms": b_ms,
                    "exposed_ms": cm["exposed_ms"],
                    "straggler_rank": cm["straggler_rank"],
                    "blocked_ms": None,
                    "label": lbl,
                    "worst_window_ms": cm["worst_window_ms"],
                }
                wired = True
            if next_cands:
                nxt_anchor = min(next_cands, key=lambda nid: (node_pos[nid][0], node_pos[nid][1], -node_by_id[nid]["per_rank_ms"]))
                edges_map[(c_id, nxt_anchor)] = {
                    "src": c_id,
                    "dst": nxt_anchor,
                    "kind": "collective" if not wired else "stream_order",
                    "count": max(1, int(node_by_id[c_id]["calls_per_rank"] or 1)),
                    "on_cp": bool(node_by_id[c_id]["is_on_cp"] and node_by_id[nxt_anchor]["is_on_cp"]),
                    "is_back_edge": _is_back(c_id, nxt_anchor),
                    "pg": cm["pg"] if not wired else None,
                    "wait_ms": w_ms if not wired else None,
                    "body_ms": b_ms if not wired else None,
                    "exposed_ms": cm["exposed_ms"] if not wired else None,
                    "straggler_rank": cm["straggler_rank"] if not wired else None,
                    "blocked_ms": None,
                    "label": lbl if not wired else "",
                    "worst_window_ms": cm["worst_window_ms"] if not wired else None,
                }

    # Wire sync_dma edges when sync node was created
    if sync_node_id is not None and sync_node_id in node_by_id:
        s_ph = node_by_id[sync_node_id]["phase"]
        dma_targets = [
            n["id"] for n in nodes_out
            if n["kind"] == "dma" and n["id"] != sync_node_id
        ]
        # Prefer DMA in same phase, else largest DMA, else largest compute in same phase
        dma_targets.sort(
            key=lambda nid: (
                1 if node_by_id[nid]["phase"] == s_ph else 0,
                node_by_id[nid]["per_rank_ms"],
            ),
            reverse=True,
        )
        targets = dma_targets[:2]
        if not targets:
            comp_targets = [
                n["id"] for n in nodes_out
                if n["kind"] == "compute" and n["phase"] == s_ph and n["id"] != sync_node_id
            ]
            comp_targets.sort(key=lambda nid: node_by_id[nid]["per_rank_ms"], reverse=True)
            targets = comp_targets[:1]
        for tid in targets:
            # Orient forward whenever possible so sync_dma is visible as a clean forward edge
            src_id, dst_id = (sync_node_id, tid) if not _is_back(sync_node_id, tid) else (tid, sync_node_id)
            cat_hint = f" ({sync_side_cats[0]})" if sync_side_cats else ""
            edges_map[(src_id, dst_id)] = {
                "src": src_id,
                "dst": dst_id,
                "kind": "sync_dma",
                "count": max(1, int(node_by_id[sync_node_id]["calls_per_rank"] or 1)),
                "on_cp": bool(node_by_id[tid]["is_on_cp"]),
                "is_back_edge": _is_back(src_id, dst_id),
                "pg": None,
                "wait_ms": None,
                "body_ms": None,
                "exposed_ms": None,
                "straggler_rank": None,
                "blocked_ms": round(sync_blocked_ms, 3),
                "label": f"Sync/DMA{cat_hint} · {sync_blocked_ms:.1f}ms",
                "worst_window_ms": sync_win_ms,
            }

    # Prune edges to <= 56 keeping collective/sync_dma, on_cp forward edges, top forward edges, and <=10 back edges
    all_edges = list(edges_map.values())
    special_edges = [e for e in all_edges if e["kind"] in ("collective", "sync_dma")]
    fwd_stream = [e for e in all_edges if e["kind"] == "stream_order" and not e["is_back_edge"]]
    back_stream = [e for e in all_edges if e["kind"] == "stream_order" and e["is_back_edge"]]

    fwd_stream.sort(key=lambda e: (1 if e["on_cp"] else 0, e["count"], e["src"], e["dst"]), reverse=True)
    back_stream.sort(key=lambda e: (1 if e["on_cp"] else 0, e["count"], e["src"], e["dst"]), reverse=True)

    max_edges = 56
    edges_out: list[dict[str, Any]] = []
    seen_ek: set[tuple[str, str]] = set()
    for grp, cap in ((special_edges, 24), (fwd_stream, 40), (back_stream, 10)):
        added = 0
        for ed in grp:
            if len(edges_out) >= max_edges or added >= cap:
                break
            ek = (ed["src"], ed["dst"])
            if ek in seen_ek:
                continue
            seen_ek.add(ek)
            edges_out.append(ed)
            added += 1

    # --- Step 8: Build View B (Root-Cause Propagation Subgraph / CP backbone) ---
    causal_chain = _build_causal_chain_view(
        inst,
        valid_nodes,
        cp_path_list,
        cp_ids,
        diag,
        origin_us=origin_us,
        step_span_us=step_span_us,
        step_span_ms=step_span_ms,
        n_ranks=n_ranks,
        clock_alignment_mode=clock_mode,
    )

    edge_kind_counts: dict[str, int] = defaultdict(int)
    for e in inst.edges:
        ek_val = e.kind.value if hasattr(e.kind, "value") else str(e.kind or "stream_order")
        edge_kind_counts[str(ek_val)] += 1

    view: dict[str, Any] = {
        "schema": _EXECUTION_GRAPH_VIEW_SCHEMA,
        "stats": {
            "raw_op_nodes": len(inst.nodes),
            "raw_edges": len(inst.edges),
            "raw_kernels": len(inst.kernels),
            "edge_kinds": dict(edge_kind_counts),
            "folded_nodes": len(nodes_out),
            "folded_edges": len(edges_out),
            "n_ranks": n_ranks,
            "step_span_ms": round(step_span_ms, 3),
            "critical_path_ms": round(critical_path_ms, 3),
            "clock_alignment_mode": clock_mode,
        },
        "phases": phases_out,
        "nodes": nodes_out,
        "edges": edges_out,
        "causal_chain": causal_chain,
    }

    # Hard < 30 KB JSON budget guard
    if len(json.dumps(view, ensure_ascii=False, separators=(",", ":"))) > 29_500:
        for nd in view["nodes"]:
            nd["top_raw_name"] = str(nd.get("top_raw_name") or "")[:64]
            if isinstance(nd.get("kernels"), list) and len(nd["kernels"]) > 3:
                nd["kernels"] = nd["kernels"][:3]
        if len(json.dumps(view, ensure_ascii=False, separators=(",", ":"))) > 29_500:
            for nd in view["nodes"]:
                if isinstance(nd.get("kernels"), list) and len(nd["kernels"]) > 2:
                    nd["kernels"] = nd["kernels"][:2]
        if len(json.dumps(view, ensure_ascii=False, separators=(",", ":"))) > 29_500:
            view["edges"] = [e for e in view["edges"] if e["kind"] != "stream_order" or e["on_cp"]][:36]
            view["stats"]["folded_edges"] = len(view["edges"])
        if len(json.dumps(view, ensure_ascii=False, separators=(",", ":"))) > 29_500:
            view["causal_chain"]["nodes"] = view["causal_chain"]["nodes"][:12]
            kept_cc = {n["id"] for n in view["causal_chain"]["nodes"]}
            view["causal_chain"]["edges"] = [
                e for e in view["causal_chain"]["edges"] if e["src"] in kept_cc and e["dst"] in kept_cc
            ][:14]
        if len(json.dumps(view, ensure_ascii=False, separators=(",", ":"))) > 29_500:
            for nd in view["nodes"]:
                if isinstance(nd.get("kernels"), list) and len(nd["kernels"]) > 1:
                    nd["kernels"] = nd["kernels"][:1]

    return view


# ---------- Unified observation bundle ----------

def observe(
    inst: ExecutionInstance,
    *,
    window_s: tuple[float, float] | None = None,
    top_k: int = 30,
    include_path_ids: bool = True,
    include_timeline: bool = True,
    include_execution_graph_view: bool = True,
    num_bins: int = 250,
) -> dict[str, Any]:
    """Run all read-only Execution Graph observation passes and return a unified dict report.

    When ``window_s`` was already applied at load time (e.g. ``load_nsys_sqlite``),
    per-pass window clipping is skipped to avoid double-shifting relative coordinates.
    """
    applied_at_load = inst.metadata.get("window_s_applied")
    eff_window_s = None if applied_at_load is not None else window_s
    summary_window = (
        list(applied_at_load)
        if applied_at_load is not None
        else ([float(window_s[0]), float(window_s[1])] if window_s is not None else None)
    )

    cp = critical_path(inst)
    cp_path_list = list(cp.get("path_node_ids") or ())
    cp_ids = set(cp_path_list)
    if not include_path_ids:
        cp = {k: v for k, v in cp.items() if k != "path_node_ids"}
    src_kind = inst.metadata.get("source_kind", "unknown")
    trace_kind = inst.metadata.get("trace_kind")
    if not trace_kind:
        if "nsys" in str(src_kind):
            trace_kind = "nsys"
        elif "event_tracker" in str(src_kind):
            trace_kind = "execution_graph_tracker"
        else:
            trace_kind = "torch_chrome"
    summary: dict[str, Any] = {
        "source_kind": src_kind,
        "trace_kind": trace_kind,
        "trace_path": inst.metadata.get("trace_path", ""),
        "ranks": sorted({n.rank for n in inst.nodes.values()} | {k.rank for k in inst.kernels}),
        "op_nodes": len(inst.nodes),
        "edges": len(inst.edges),
        "kernel_events": len(inst.kernels),
        "step_span_ms": round(inst.step_span_us() / 1e3, 3),
        "unresolved_nodes": len(inst.unresolved_nodes),
        "flags": dict(inst.flags),
    }
    if summary_window is not None:
        summary["window_s"] = summary_window

    out: dict[str, Any] = {
        "summary": summary,
        "per_rank_summary": per_rank_summary(inst, window_s=eff_window_s),
        "pipeline_bubbles": pipeline_bubbles(inst),
        "critical_path": cp,
        "comm_overlap": comm_overlap(inst),
        "host_submission_stalls": host_submission_stalls(inst, window_s=eff_window_s),
        "device_sync_serialization": device_sync_serialization(inst, window_s=eff_window_s),
        "dma_window_analysis": dma_window_analysis(inst, window_s=eff_window_s),
        "kernel_hotspots": kernel_hotspot_summary(
            inst, window_s=eff_window_s, top_k=top_k, cp_node_ids=cp_ids
        ),
        "module_overlap": module_and_overlap_breakdown(
            inst, window_s=eff_window_s, cp_node_ids=cp_ids
        ),
        "sync_bubbles": sync_bubble_analysis(inst, window_s=eff_window_s),
        "load_duration": load_duration_correlation(inst),
    }
    if include_timeline:
        out["timeline_buckets"] = timeline_buckets(inst, num_bins=num_bins, window_s=eff_window_s)
        out["overlap_swimlane"] = overlap_swimlane(inst, window_s=eff_window_s)
    if include_execution_graph_view:
        out["execution_graph_view"] = build_execution_graph_view(
            inst,
            out,
            diag=None,
            cp_path_ids=cp_path_list,
        )
    return out


def _safe_float(d: Any, *keys: str) -> float | None:
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    if cur is None:
        return None
    try:
        return float(cur)
    except (TypeError, ValueError):
        return None


def _metric_delta(base_val: float | None, cand_val: float | None) -> dict[str, float | None]:
    if base_val is None or cand_val is None:
        return {"base": base_val, "cand": cand_val, "delta": None, "delta_pct": None}
    delta = cand_val - base_val
    pct = (100.0 * delta / base_val) if base_val != 0.0 else None
    return {
        "base": round(base_val, 3),
        "cand": round(cand_val, 3),
        "delta": round(delta, 3),
        "delta_pct": round(pct, 2) if pct is not None else None,
    }


def compare_observations(base_obs: dict[str, Any], cand_obs: dict[str, Any]) -> dict[str, Any]:
    """Compare two ``observe()`` reports (baseline vs candidate) with graceful handling of optional fields."""
    base_obs = base_obs if isinstance(base_obs, dict) else {}
    cand_obs = cand_obs if isinstance(cand_obs, dict) else {}

    base_sum = base_obs.get("summary") or {}
    cand_sum = cand_obs.get("summary") or {}
    base_ranks = base_sum.get("ranks") if isinstance(base_sum.get("ranks"), list) else []
    cand_ranks = cand_sum.get("ranks") if isinstance(cand_sum.get("ranks"), list) else []

    metrics = {
        "step_span_ms": _metric_delta(
            _safe_float(base_obs, "summary", "step_span_ms"),
            _safe_float(cand_obs, "summary", "step_span_ms"),
        ),
        "critical_path_ms": _metric_delta(
            _safe_float(base_obs, "critical_path", "path_length_ms"),
            _safe_float(cand_obs, "critical_path", "path_length_ms"),
        ),
        "gap_and_skew_ms": _metric_delta(
            _safe_float(base_obs, "critical_path", "gap_and_skew_ms"),
            _safe_float(cand_obs, "critical_path", "gap_and_skew_ms"),
        ),
        "exposed_comm_ms": _metric_delta(
            _safe_float(base_obs, "comm_overlap", "total_exposed_comm_ms"),
            _safe_float(cand_obs, "comm_overlap", "total_exposed_comm_ms"),
        ),
        "exposed_memcpy_ms": _metric_delta(
            _safe_float(base_obs, "comm_overlap", "total_exposed_memcpy_ms"),
            _safe_float(cand_obs, "comm_overlap", "total_exposed_memcpy_ms"),
        ),
        "gpu_idle_ms": _metric_delta(
            _safe_float(base_obs, "host_submission_stalls", "gpu_idle_ms"),
            _safe_float(cand_obs, "host_submission_stalls", "gpu_idle_ms"),
        ),
        "host_submission_stall_ms": _metric_delta(
            _safe_float(base_obs, "host_submission_stalls", "host_submission_stall_ms"),
            _safe_float(cand_obs, "host_submission_stalls", "host_submission_stall_ms"),
        ),
        "cpu_attributed_idle_ms": _metric_delta(
            _safe_float(base_obs, "host_submission_stalls", "cpu_attributed_idle_ms"),
            _safe_float(cand_obs, "host_submission_stalls", "cpu_attributed_idle_ms"),
        ),
        "serialized_async_ms": _metric_delta(
            _safe_float(base_obs, "device_sync_serialization", "serialized_async_ms"),
            _safe_float(cand_obs, "device_sync_serialization", "serialized_async_ms"),
        ),
        "bidir_dma_overlap_ms": _metric_delta(
            _safe_float(base_obs, "dma_window_analysis", "bidir_dma_overlap_ms"),
            _safe_float(cand_obs, "dma_window_analysis", "bidir_dma_overlap_ms"),
        ),
        "d2h_hol_blocked_ms": _metric_delta(
            _safe_float(base_obs, "dma_window_analysis", "hol_blocked_ms"),
            _safe_float(cand_obs, "dma_window_analysis", "hol_blocked_ms"),
        ),
        "sync_bubble_ms": _metric_delta(
            _safe_float(base_obs, "sync_bubbles", "sync_bubble_ms"),
            _safe_float(cand_obs, "sync_bubbles", "sync_bubble_ms"),
        ),
        "sync_drain_bubble_ms": _metric_delta(
            _safe_float(base_obs, "sync_bubbles", "sync_drain_bubble_ms"),
            _safe_float(cand_obs, "sync_bubbles", "sync_drain_bubble_ms"),
        ),
    }

    # Critical-path op-kind deltas
    b_kinds = (base_obs.get("critical_path") or {}).get("kind_shares") or {}
    c_kinds = (cand_obs.get("critical_path") or {}).get("kind_shares") or {}
    kind_deltas: list[dict[str, Any]] = []
    if isinstance(b_kinds, dict) and isinstance(c_kinds, dict):
        for k in sorted(set(b_kinds) | set(c_kinds)):
            bv = _safe_float(b_kinds.get(k), "total_ms")
            cv = _safe_float(c_kinds.get(k), "total_ms")
            bv0 = bv if bv is not None else 0.0
            cv0 = cv if cv is not None else 0.0
            d = cv0 - bv0
            pct = (100.0 * d / bv0) if bv0 != 0.0 else None
            kind_deltas.append(
                {
                    "kind": k,
                    "base_ms": round(bv0, 3) if bv is not None else None,
                    "cand_ms": round(cv0, 3) if cv is not None else None,
                    "delta_ms": round(d, 3),
                    "delta_pct": round(pct, 2) if pct is not None else None,
                }
            )
        kind_deltas.sort(key=lambda row: abs(row["delta_ms"]), reverse=True)

    # Process-group collective deltas (gracefully empty when either side lacks comm_by_pg)
    b_pgs = (base_obs.get("comm_overlap") or {}).get("comm_by_pg") or {}
    c_pgs = (cand_obs.get("comm_overlap") or {}).get("comm_by_pg") or {}
    comm_pg_deltas: list[dict[str, Any]] = []
    if isinstance(b_pgs, dict) and isinstance(c_pgs, dict) and (b_pgs or c_pgs):
        for pg in sorted(set(b_pgs) | set(c_pgs)):
            br = _safe_float(b_pgs.get(pg), "raw_per_rank_ms")
            cr = _safe_float(c_pgs.get(pg), "raw_per_rank_ms")
            bw = _safe_float(b_pgs.get(pg), "barrier_wait_per_rank_ms")
            cw = _safe_float(c_pgs.get(pg), "barrier_wait_per_rank_ms")
            comm_pg_deltas.append(
                {
                    "pg": pg,
                    "base_raw_ms": round(br, 3) if br is not None else None,
                    "cand_raw_ms": round(cr, 3) if cr is not None else None,
                    "delta_raw_ms": round(cr - br, 3) if (br is not None and cr is not None) else None,
                    "base_wait_ms": round(bw, 3) if bw is not None else None,
                    "cand_wait_ms": round(cw, 3) if cw is not None else None,
                    "delta_wait_ms": round(cw - bw, 3) if (bw is not None and cw is not None) else None,
                }
            )
        comm_pg_deltas.sort(
            key=lambda row: abs(row["delta_raw_ms"]) if row["delta_raw_ms"] is not None else -1.0,
            reverse=True,
        )

    # Kernel-level hotspot deltas (gracefully empty when kernel_hotspots absent)
    b_klist = (base_obs.get("kernel_hotspots") or {}).get("hotspots") or []
    c_klist = (cand_obs.get("kernel_hotspots") or {}).get("hotspots") or []
    b_kmap = {row["name"]: row for row in b_klist if isinstance(row, dict) and "name" in row}
    c_kmap = {row["name"]: row for row in c_klist if isinstance(row, dict) and "name" in row}
    kernel_deltas: list[dict[str, Any]] = []
    if b_kmap or c_kmap:
        for kname in sorted(set(b_kmap) | set(c_kmap)):
            br = _safe_float(b_kmap.get(kname), "per_rank_ms")
            cr = _safe_float(c_kmap.get(kname), "per_rank_ms")
            br0 = br if br is not None else 0.0
            cr0 = cr if cr is not None else 0.0
            d = cr0 - br0
            pct = (100.0 * d / br0) if br0 != 0.0 else None
            cat = (c_kmap.get(kname) or b_kmap.get(kname) or {}).get("category", "Other")
            kernel_deltas.append(
                {
                    "name": kname,
                    "category": cat,
                    "base_ms": round(br0, 3) if br is not None else None,
                    "cand_ms": round(cr0, 3) if cr is not None else None,
                    "delta_ms": round(d, 3),
                    "delta_pct": round(pct, 2) if pct is not None else None,
                }
            )
        kernel_deltas.sort(key=lambda row: abs(row["delta_ms"]), reverse=True)

    return {
        "baseline": {
            "source_kind": base_sum.get("source_kind"),
            "trace_path": base_sum.get("trace_path"),
            "rank_count": len(base_ranks),
        },
        "candidate": {
            "source_kind": cand_sum.get("source_kind"),
            "trace_path": cand_sum.get("trace_path"),
            "rank_count": len(cand_ranks),
        },
        "metrics": metrics,
        "kind_deltas": kind_deltas,
        "comm_pg_deltas": comm_pg_deltas,
        "kernel_deltas": kernel_deltas,
    }
