"""Copy-on-write transformations, gap-preserving replay, and symmetric what-if simulation.

Implements:
- ``replay(inst)``: Algorithm 4 gap-preserving replay over split collective rendezvous nodes
  with mandatory self-consistency validation ``|T_end(Replay(X)) - T_end(X)| <= 0.1% * T_end(X)``.
- ``symmetric_experiment(inst, shared_transform, candidate_transform, metric)``: Eq. (7) A/B replay
  canceling preparatory graph-edit bias ``epsilon_S``.
- Built-in copy-on-write transformation passes:
  - ``scale_op_kind``: proportional operator speedup (e.g. faster QSA backward)
  - ``equalize_group``: workload balancing across a parallel group (replacing with group empirical mean)
  - ``hide_comm_or_memcpy``: overlap/hiding exposed communication or D2H/H2D memcpy behind compute
"""

from __future__ import annotations

from collections import defaultdict, deque
import math
import re
import statistics
from typing import Any, Callable, Iterable

from profiler_rsi.execution_graph.align import split_collective_rendezvous
from profiler_rsi.execution_graph.ir import ExecutionInstance, OpNode
from profiler_rsi.execution_graph import passes


TransformFn = Callable[[ExecutionInstance], ExecutionInstance]
MetricFn = Callable[[ExecutionInstance], float]


def _default_metric(name: str) -> MetricFn:
    if name == "step_end_us":
        return lambda x: x.step_end_us()
    if name == "step_span_us":
        return lambda x: x.step_span_us()
    if name == "critical_path_ms":
        return lambda x: float(passes.critical_path(x)["path_length_ms"])
    raise ValueError(f"Unknown simulation metric: {name!r}")


def _replay_internal(
    inst: ExecutionInstance,
    fixed_gaps: dict[str, float] | None = None,
) -> ExecutionInstance:
    """Algorithm 4 Replay(Y): split collectives into (a_p, b_p), propagate Eq. (6), recompose."""
    out = inst.clone()
    valid_ids = {nid for nid, n in out.nodes.items() if n.is_valid}
    if not valid_ids:
        return out

    # Ensure gaps and collective bodies are initialized from measurement if not supplied.
    if fixed_gaps is None:
        if any(out.nodes[nid].start_gap_us is None for nid in valid_ids):
            out.compute_ready_and_gaps()
        fixed_gaps = {
            nid: max(0.0, out.nodes[nid].start_gap_us or 0.0)
            for nid in valid_ids
        }

    # Build replay DAG over split nodes:
    # - Non-standalone nodes: single node nid with d* = duration_us, g+ = fixed_gaps[nid]
    # - Standalone collective with >=2 valid peers: split into a_nid (d=0, g=g+) and b_nid (d=c_p, g=0, preds={a_q})
    split_collectives: dict[str, list[str]] = {}
    node_to_cid: dict[str, str] = {}
    for cid, members in out.collectives.items():
        v_members = [m for m in members if m in valid_ids and out.nodes[m].comm_semantics.is_standalone_collective()]
        if len(v_members) >= 2:
            split_collectives[cid] = v_members
            for m in v_members:
                node_to_cid[m] = cid

    r_preds: dict[str, list[str]] = {}
    r_dur: dict[str, float] = {}
    r_gap: dict[str, float] = {}
    r_init_start: dict[str, float] = {}
    r_is_body: set[str] = set()

    for nid in valid_ids:
        n = out.nodes[nid]
        if nid in node_to_cid:
            a_id = f"{nid}::arr"
            b_id = f"{nid}::body"
            r_preds[a_id] = []
            r_dur[a_id] = 0.0
            r_gap[a_id] = fixed_gaps.get(nid, 0.0)
            r_init_start[a_id] = n.start_us or 0.0

            c_p = n.comm_body_us if n.comm_body_us is not None else (n.duration_us or 0.0)
            r_preds[b_id] = [f"{m}::arr" for m in split_collectives[node_to_cid[nid]]]
            r_dur[b_id] = max(0.0, c_p)
            r_gap[b_id] = 0.0
            r_init_start[b_id] = n.rendezvous_us if n.rendezvous_us is not None else (n.start_us or 0.0)
            r_is_body.add(b_id)
        else:
            r_preds[nid] = []
            r_dur[nid] = max(0.0, n.duration_us or 0.0)
            r_gap[nid] = fixed_gaps.get(nid, 0.0)
            r_init_start[nid] = n.start_us or 0.0

    for e in out.edges:
        if e.src not in valid_ids or e.dst not in valid_ids:
            continue
        src_r = f"{e.src}::body" if e.src in node_to_cid else e.src
        dst_r = f"{e.dst}::arr" if e.dst in node_to_cid else e.dst
        if src_r != dst_r:
            r_preds[dst_r].append(src_r)

    # Topological sort on split replay DAG.
    indeg: dict[str, int] = {v: len(ps) for v, ps in r_preds.items()}
    r_succs: dict[str, list[str]] = defaultdict(list)
    for v, ps in r_preds.items():
        for u in ps:
            r_succs[u].append(v)

    q = deque(sorted(v for v, d in indeg.items() if d == 0))
    order: list[str] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in sorted(r_succs[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(order) != len(r_preds):
        seen = set(order)
        rem = [v for v in r_preds if v not in seen]
        rem.sort(key=lambda v: (r_init_start.get(v, 0.0), v))
        order.extend(rem)
        out.flags["replay_cycle_fallback"] = True

    s_star: dict[str, float] = {}
    e_star: dict[str, float] = {}
    for v in order:
        ps = r_preds[v]
        if not ps:
            sv = r_init_start[v]
        elif v in r_is_body:
            pred_ends = [e_star[u] for u in ps if u in e_star]
            sv = max(pred_ends) if pred_ends else r_init_start[v]
        else:
            pred_ends = [e_star[u] for u in ps if u in e_star]
            sv = (max(pred_ends) if pred_ends else r_init_start[v]) + r_gap[v]
        s_star[v] = sv
        e_star[v] = sv + r_dur[v]

    # Recompose split (a_p, b_p) -> [s*_{a_p}, e*_{b_p}] back onto OperationIR schema.
    for nid in valid_ids:
        n = out.nodes[nid]
        if nid in node_to_cid:
            a_id = f"{nid}::arr"
            b_id = f"{nid}::body"
            n.start_us = s_star[a_id]
            n.rendezvous_us = s_star[b_id]
            n.end_us = e_star[b_id]
            n.barrier_wait_us = max(0.0, n.rendezvous_us - n.start_us)
            n.comm_body_us = max(0.0, n.end_us - n.rendezvous_us)
            n.duration_us = max(0.0, n.end_us - n.start_us)
        else:
            n.start_us = s_star[nid]
            n.end_us = e_star[nid]
            n.duration_us = max(0.0, n.end_us - n.start_us)

    # Refresh PipelineUnit spans and ready/gap metadata.
    for u in out.units:
        bound = [out.nodes[oid] for oid in u.op_ids if oid in out.nodes and out.nodes[oid].is_valid]
        if bound:
            u.start_us = min(o.start_us for o in bound)  # type: ignore[type-var]
            u.end_us = max(o.end_us for o in bound)  # type: ignore[type-var]
    out.compute_ready_and_gaps()
    return out


def replay(
    inst: ExecutionInstance,
    *,
    check_consistency: bool = True,
    max_drift_pct: float = 0.1,
    fixed_gaps: dict[str, float] | None = None,
) -> ExecutionInstance:
    """Run gap-preserving replay with optional Algorithm 4 Step 1 self-consistency check."""
    replayed = _replay_internal(inst, fixed_gaps=fixed_gaps)
    if check_consistency:
        orig_end = inst.step_end_us()
        rep_end = replayed.step_end_us()
        if orig_end > 0.0:
            drift_pct = 100.0 * abs(rep_end - orig_end) / orig_end
            replayed.metadata["replay_self_consistency_drift_pct"] = round(drift_pct, 6)
            if drift_pct > max_drift_pct:
                raise RuntimeError(
                    f"Execution Graph replay self-consistency check failed: "
                    f"|T_end(Replay(X)) - T_end(X)| = {drift_pct:.4f}% > {max_drift_pct:.4f}% "
                    f"(orig={orig_end/1e3:.3f}ms, replay={rep_end/1e3:.3f}ms)"
                )
    return replayed


def symmetric_experiment(
    inst: ExecutionInstance,
    *,
    shared_transform: TransformFn | None = None,
    candidate_transform: TransformFn | None = None,
    metric: str | MetricFn = "step_end_us",
    max_drift_pct: float = 0.1,
    include_observations: bool = False,
) -> dict[str, Any]:
    """Algorithm 4 + Eq. (7) symmetric A/B what-if experiment."""
    # Step 1: fix start gaps on measurement and verify unmodified replay reproduces X within 0.1%.
    if any(n.start_gap_us is None for n in inst.nodes.values() if n.is_valid):
        inst.compute_ready_and_gaps()
    fixed_gaps = {
        nid: max(0.0, n.start_gap_us or 0.0)
        for nid, n in inst.nodes.items()
        if n.is_valid
    }
    check_rep = replay(inst, check_consistency=True, max_drift_pct=max_drift_pct, fixed_gaps=fixed_gaps)
    drift_pct = check_rep.metadata.get("replay_self_consistency_drift_pct", 0.0)

    # Step 2: apply shared prep Phi_S, fork Baseline X_B and Candidate X_C = Replay(Phi_T(Phi_S(X))).
    base_pre = shared_transform(inst) if shared_transform is not None else inst.clone()
    # Inherit fixed gaps for untouched nodes; new synthetic nodes default to measured non-negative gap.
    base_gaps = {
        nid: fixed_gaps.get(nid, max(0.0, n.start_gap_us or 0.0))
        for nid, n in base_pre.nodes.items()
        if n.is_valid
    }
    x_b = _replay_internal(base_pre, fixed_gaps=base_gaps)

    cand_pre = candidate_transform(base_pre) if candidate_transform is not None else base_pre.clone()
    cand_gaps = {
        nid: base_gaps.get(nid, max(0.0, n.start_gap_us or 0.0))
        for nid, n in cand_pre.nodes.items()
        if n.is_valid
    }
    x_c = _replay_internal(cand_pre, fixed_gaps=cand_gaps)

    m_fn = _default_metric(metric) if isinstance(metric, str) else metric
    m_b = float(m_fn(x_b))
    m_c = float(m_fn(x_c))
    delta = (m_b - m_c) / m_b if m_b > 0.0 else 0.0
    metric_name = metric if isinstance(metric, str) else getattr(metric, "__name__", "custom")

    # Convert to ms for human-friendly saved_ms if metric is in us.
    saved_ms = (m_b - m_c) / 1e3 if metric_name.endswith("_us") else (m_b - m_c)

    res: dict[str, Any] = {
        "metric": metric_name,
        "self_consistency_drift_pct": drift_pct,
        "baseline_value": round(m_b, 3),
        "candidate_value": round(m_c, 3),
        "saved_ms": round(saved_ms, 3),
        "delta_pct": round(100.0 * delta, 3),
        "estimated_mfu_relative_gain_pct": round(100.0 * (delta / (1.0 - delta)), 3) if delta < 1.0 else 0.0,
    }
    if include_observations:
        res["baseline_critical_path"] = passes.critical_path(x_b)
        res["candidate_critical_path"] = passes.critical_path(x_c)
    return res


# ---------- Built-in copy-on-write transformation factories ----------

def _as_kind_set(kind_or_kinds: str | Iterable[str]) -> set[str]:
    if isinstance(kind_or_kinds, str):
        return {k.strip() for k in kind_or_kinds.split(",") if k.strip()}
    return set(kind_or_kinds)


def scale_op_kind(kind_or_kinds: str | Iterable[str], factor: float) -> TransformFn:
    """Scale durations (and comm bodies) of all OperationIR nodes matching ``kind_or_kinds`` by ``factor``."""
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor < 0.0:
        raise ValueError(f"scale factor must be finite and >= 0, got {factor!r}")
    scale_f = float(factor)
    targets = _as_kind_set(kind_or_kinds)

    def _transform(inst: ExecutionInstance) -> ExecutionInstance:
        out = inst.clone()
        for n in out.nodes.values():
            if not n.is_valid:
                continue
            if n.kind in targets or n.op in targets:
                n.duration_us = (n.duration_us or 0.0) * scale_f
                if n.comm_body_us is not None:
                    n.comm_body_us = n.comm_body_us * scale_f
        return out

    return _transform


def equalize_group(kind_or_kinds: str | Iterable[str], *, scope: str = "ep") -> TransformFn:
    """Replace node durations (and comm bodies) with the empirical parallel-group mean (Sec 5.3.1)."""
    targets = _as_kind_set(kind_or_kinds)

    def _transform(inst: ExecutionInstance) -> ExecutionInstance:
        out = inst.clone()
        groups: dict[tuple[Any, ...], list[OpNode]] = defaultdict(list)
        for n in out.nodes.values():
            if not n.is_valid:
                continue
            if n.kind not in targets and n.op not in targets:
                continue
            peers = inst.topology.parallel_group(n.rank, scope) if n.rank < inst.topology.world_size else (n.rank,)
            gkey = (peers, n.microbatch, n.chunk, n.layer, n.op)
            groups[gkey].append(n)

        for members in groups.values():
            if len(members) < 2:
                continue
            mean_d = statistics.mean(m.duration_us or 0.0 for m in members)
            bodies = [m.comm_body_us for m in members if m.comm_body_us is not None]
            mean_b = statistics.mean(bodies) if bodies else None
            for m in members:
                m.duration_us = mean_d
                if mean_b is not None:
                    m.comm_body_us = mean_b
        return out

    return _transform


def hide_comm_or_memcpy(
    kind_or_kinds: str | Iterable[str],
    *,
    overlap_ratio: float = 1.0,
    comm_scopes: str | Iterable[str] | None = None,
) -> TransformFn:
    """Model hiding exposed communication or D2H/H2D memcpy behind concurrent compute streams.

    ``overlap_ratio=1.0`` models completely hiding the exposed portion of matching nodes
    (e.g. moving synchronous H2D/D2H master offload onto overlapped copy streams).
    When ``comm_scopes`` is set (e.g. ``"gtp_remat"`` or ``("gtp_remat", "expt_gtp_remat")``),
    only nodes whose ``comm_scope`` matches one of those scopes are hidden.
    """
    if (
        isinstance(overlap_ratio, bool)
        or not isinstance(overlap_ratio, (int, float))
        or not math.isfinite(overlap_ratio)
        or not (0.0 <= overlap_ratio <= 1.0)
    ):
        raise ValueError(f"overlap_ratio must be finite and in [0, 1], got {overlap_ratio!r}")
    ratio = float(overlap_ratio)
    targets = _as_kind_set(kind_or_kinds)
    scope_filter: set[str] | None = None
    if comm_scopes is not None:
        scope_filter = _as_kind_set(comm_scopes)
        if not scope_filter:
            raise ValueError(f"comm_scopes must be non-empty when provided, got {comm_scopes!r}")

    def _transform(inst: ExecutionInstance) -> ExecutionInstance:
        out = inst.clone()
        if any(
            n.is_valid and n.comm_semantics.carries_comm() and (n.comm_body_us is None or n.rendezvous_us is None)
            for n in out.nodes.values()
        ):
            split_collective_rendezvous(out)
        for n in out.nodes.values():
            if not n.is_valid:
                continue
            if n.kind not in targets and n.op not in targets:
                continue
            if scope_filter is not None and (n.comm_scope not in scope_filter):
                continue
            if n.comm_semantics.is_standalone_collective() and n.comm_body_us is not None:
                n.comm_body_us = n.comm_body_us * (1.0 - ratio)
                n.duration_us = (n.barrier_wait_us or 0.0) + n.comm_body_us
            else:
                n.duration_us = (n.duration_us or 0.0) * (1.0 - ratio)
        return out

    return _transform


def scale_kernel_pattern(pattern: str, factor: float) -> TransformFn:
    """Scale matched kernel-time inside OperationIR nodes whose KernelIR events match regex ``pattern``.

    - Validates ``pattern`` (non-empty valid regex) and ``factor`` (finite and ``>= 0.0``).
    - Copy-on-write: never mutates the input ``ExecutionInstance``.
    - Merges overlapping matched kernels within each ``OpNode`` via interval union before
      scaling so concurrent sub-kernels are never double-counted, and clamps matched duration
      to the node's own duration (or collective body duration for standalone collectives,
      leaving barrier wait / arrival nodes untouched).
    """
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("pattern must be a non-empty regular expression string")
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor < 0.0:
        raise ValueError(f"scale factor must be finite and >= 0, got {factor!r}")
    try:
        rx = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid kernel regex pattern {pattern!r}: {exc}") from exc

    scale_f = float(factor)

    def _transform(inst: ExecutionInstance) -> ExecutionInstance:
        out = inst.clone()
        if not out.kernels or not out.nodes:
            return out
        if any(
            n.is_valid and n.comm_semantics.is_standalone_collective() and n.comm_body_us is None
            for n in out.nodes.values()
        ):
            split_collective_rendezvous(out)

        matched_by_op: dict[str, list[tuple[float, float]]] = defaultdict(list)
        seen_op_kid: set[tuple[str, int]] = set()
        k_by_id = {k.kernel_id: k for k in out.kernels}

        for k in out.kernels:
            if k.end_us <= k.start_us or k.duration_us <= 0.0:
                continue
            nid = k.op_node_id
            if nid is None or nid not in out.nodes:
                continue
            if rx.search(k.name):
                key = (nid, k.kernel_id)
                if key not in seen_op_kid:
                    seen_op_kid.add(key)
                    matched_by_op[nid].append((k.start_us, k.end_us))

        # Also support synthetic OpNodes linked solely via OpNode.kernel_ids.
        for nid, n in out.nodes.items():
            if not n.kernel_ids:
                continue
            for kid in n.kernel_ids:
                key = (nid, kid)
                if key in seen_op_kid:
                    continue
                k = k_by_id.get(kid)
                if k is None or k.end_us <= k.start_us or k.duration_us <= 0.0:
                    continue
                if rx.search(k.name):
                    seen_op_kid.add(key)
                    matched_by_op[nid].append((k.start_us, k.end_us))

        for nid, ivs in matched_by_op.items():
            n = out.nodes.get(nid)
            if n is None or not n.is_valid:
                continue
            merged = passes._merge_intervals(ivs)
            merged_us = sum(e - s for s, e in merged)
            if merged_us <= 0.0:
                continue

            if n.comm_semantics.is_standalone_collective() and n.comm_body_us is not None:
                cur_body = max(0.0, n.comm_body_us)
                if n.rendezvous_us is not None and n.end_us is not None and n.end_us >= n.rendezvous_us:
                    body_matched = sum(
                        max(0.0, min(e, n.end_us) - max(s, n.rendezvous_us))
                        for s, e in merged
                    )
                else:
                    body_matched = merged_us
                eff_body = min(body_matched, cur_body)
                new_body = max(0.0, cur_body - eff_body + eff_body * scale_f)
                n.comm_body_us = new_body
                n.duration_us = max(0.0, (n.barrier_wait_us or 0.0) + new_body)
            else:
                cur_dur = max(0.0, n.duration_us or 0.0)
                eff_matched = min(merged_us, cur_dur)
                n.duration_us = max(0.0, cur_dur - eff_matched + eff_matched * scale_f)

        return out

    return _transform
