"""Semantic alignment & multi-backend trace loaders for MGraph (Section 2.2).

Supports three trace sources unified onto ``ExecutionInstance``:
1. PyTorch Profiler Chrome trace (``.json`` / ``.json.gz``)
2. Nsight Systems SQLite export (``.sqlite``)
3. MGraph ``EventTracker`` JSONL (single-rank or multi-rank directory/files)

Implements:
- Rate-corrected shared-clock calibration across ranks (Section 2.2.1):
    ``t = (h_start_r - min h_start) + kappa_r * t_local``, ``kappa_r = (h_end_r - h_start_r) / t_end_r``
- Deterministic submission-order KernelIR attribution via correlation IDs (Section 2.2.2)
- Collective rendezvous split ``rho_K = max s_p``, ``w_p = rho_K - s_p``, ``c_p = e_p - rho_K`` (Eq. 1),
  gracefully degrading on single-rank traces with explicit ``single_rank_no_rendezvous`` flag.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
import gzip
import heapq
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterable

from profiler_rsi import taxonomy
from profiler_rsi.mgraph.ir import (
    CommSemantics,
    CompiledGraph,
    Edge,
    EdgeKind,
    ExecutionInstance,
    KernelEvent,
    OpNode,
    PipelineUnit,
    TopologySpec,
)

# ---------- Kernel classification (shared across Chrome trace & nsys SQLite via taxonomy) ----------

def classify_kernel(name: str, cat: str = "") -> tuple[str, bool, bool, str | None]:
    """Return ``(category, is_comm, is_memcpy, memcpy_dir)`` for a GPU activity."""
    mcat, _l1, is_comm, is_memcpy, mdir = taxonomy.classify_kernel_detailed(name, cat)
    return mcat, is_comm, is_memcpy, mdir


# ---------- Cross-rank shared-clock alignment (Section 2.2.1) ----------

def calibrate_shared_clock(
    anchors_by_rank: dict[int, dict[str, float]],
    *,
    kappa_bounds: tuple[float, float] = (0.95, 1.05),
) -> tuple[dict[int, tuple[float, float]], list[int]]:
    """Compute ``(zero_shift_us, kappa_r)`` per rank on the shared cluster clock.

    Each anchor entry must contain ``h_start_us``, ``h_end_us``, ``t_end_us`` (local GPU
    elapsed time in microseconds between step-start and step-end events).
    Invalid or out-of-bounds ranks are returned in ``invalid_ranks`` rather than guessed.
    """
    valid_h_starts: list[float] = []
    prelim: dict[int, tuple[float, float]] = {}
    invalid: list[int] = []

    lo, hi = kappa_bounds
    for rank, anc in sorted(anchors_by_rank.items()):
        h_s = anc.get("h_start_us")
        h_e = anc.get("h_end_us")
        t_e = anc.get("t_end_us")
        if h_s is None or h_e is None or t_e is None or t_e <= 0.0 or h_e <= h_s:
            invalid.append(rank)
            continue
        kappa = (h_e - h_s) / t_e
        if not (lo <= kappa <= hi):
            invalid.append(rank)
            continue
        valid_h_starts.append(h_s)
        prelim[rank] = (h_s, kappa)

    if not valid_h_starts:
        return {}, sorted(set(invalid))

    min_h = min(valid_h_starts)
    cal = {r: (h_s - min_h, kappa) for r, (h_s, kappa) in prelim.items()}
    return cal, sorted(set(invalid))


def apply_shared_clock(t_local_us: float, zero_shift_us: float, kappa: float) -> float:
    """Map rank-local GPU elapsed timestamp to shared clock (Section 2.2.1)."""
    return zero_shift_us + kappa * t_local_us


# ---------- Collective rendezvous split (Eq. 1) ----------

def split_collective_rendezvous(inst: ExecutionInstance) -> None:
    """Split each collective interval [s_p, e_p] into barrier wait w_p and comm body c_p (Eq. 1)."""
    ranks_present = {n.rank for n in inst.nodes.values() if n.is_valid}
    single_rank = len(ranks_present) <= 1
    if single_rank:
        inst.flags["single_rank_no_rendezvous"] = True

    clock_residual_clips = 0
    for cid, member_ids in inst.collectives.items():
        valid_nodes = [inst.nodes[nid] for nid in member_ids if nid in inst.nodes and inst.nodes[nid].is_valid]
        if not valid_nodes:
            continue
        if len(valid_nodes) == 1:
            n = valid_nodes[0]
            n.rendezvous_us = n.start_us
            n.barrier_wait_us = 0.0
            n.comm_body_us = n.duration_us
            continue
        rho_k = max(n.start_us for n in valid_nodes)  # type: ignore[type-var]
        for n in valid_nodes:
            assert n.start_us is not None and n.end_us is not None
            n.rendezvous_us = rho_k
            if n.end_us < rho_k:
                clock_residual_clips += 1
            w_p = max(0.0, min(rho_k, n.end_us) - n.start_us)
            c_p = max(0.0, n.end_us - rho_k)
            n.barrier_wait_us = w_p
            n.comm_body_us = c_p

    if clock_residual_clips:
        inst.flags["clock_residual_clips"] = clock_residual_clips

    # Also ensure standalone single-rank comm/memcpy nodes have explicit comm_body_us.
    for n in inst.nodes.values():
        if n.is_valid and n.comm_semantics.carries_comm() and n.comm_body_us is None:
            n.rendezvous_us = n.start_us
            n.barrier_wait_us = 0.0
            n.comm_body_us = n.duration_us


# ---------- Submission-order KernelIR attribution (Section 2.2.2) ----------

def attribute_kernels_by_submission_order(
    op_brackets: Iterable[tuple[str, int, int]],
    kernels: list[KernelEvent],
) -> dict[str, list[int]]:
    """Deterministically bind KernelIR events to OperationIR nodes by correlation ID brackets.

    ``op_brackets`` yields ``(node_id, start_corr_id, end_corr_id)`` (inclusive).
    Avoids multi-stream execution-time overlap misattribution (Section 5.2).
    """
    brackets = sorted(op_brackets, key=lambda x: (x[1], -(x[2] - x[1])))
    corr_kernels = sorted(
        (k for k in kernels if k.correlation_id is not None),
        key=lambda k: k.correlation_id,  # type: ignore[arg-type]
    )
    assigned: dict[str, list[int]] = defaultdict(list)
    heap: list[tuple[int, int, str]] = []  # (span, end_corr, node_id)
    bp = 0
    nb = len(brackets)
    for k in corr_kernels:
        cid = k.correlation_id
        assert cid is not None
        while bp < nb and brackets[bp][1] <= cid:
            nid, s_c, e_c = brackets[bp]
            if e_c >= cid:
                heapq.heappush(heap, (e_c - s_c, e_c, nid))
            bp += 1
        while heap and heap[0][1] < cid:
            heapq.heappop(heap)
        if heap:
            nid = heap[0][2]
            k.op_node_id = nid
            assigned[nid].append(k.kernel_id)
    return dict(assigned)


# ---------- Helper: coarsen KernelIR into OperationIR when no explicit EventTracker exists ----------

def _classify_nccl_collective(name: str) -> str:
    """Classify an NCCL/collective GPU kernel name into a canonical collective op family."""
    low = name.lower()
    if "sendrecv" in low:
        return "SendRecv"
    if "allgather" in low or "all_gather" in low:
        return "AllGather"
    if "allreduce" in low or "all_reduce" in low:
        return "AllReduce"
    if "reducescatter" in low or "reduce_scatter" in low:
        return "ReduceScatter"
    if "broadcast" in low:
        return "Broadcast"
    if "alltoall" in low or "all_to_all" in low or "deep_ep" in low:
        return "AllToAll"
    if "multimem" in low or "nvls" in low or "symm_mem" in low:
        return "NVLS_Multimem"
    return "OtherComm"


_GTP_PG_DOMAIN_MAP: dict[str, str] = {
    "gtp_weight_remat_group": "gtp_remat",
    "gtp_weight_remat": "gtp_remat",
    "gtp_remat": "gtp_remat",
    "expert_gtp_weight_remat_group": "expt_gtp_remat",
    "expt_gtp_weight_remat_group": "expt_gtp_remat",
    "expert_gtp_weight_remat": "expt_gtp_remat",
    "expt_gtp_weight_remat": "expt_gtp_remat",
    "expert_gtp_remat": "expt_gtp_remat",
    "expt_gtp_remat": "expt_gtp_remat",
    "egtp_weight_remat": "expt_gtp_remat",
    "egtp_remat": "expt_gtp_remat",
}


def _normalize_pg_domain(pg_desc: str, pg_name: str = "") -> str:
    """Canonicalize Megatron-LM GTP weight-remat PG descriptions via exact match.

    Compound Megatron groups (e.g. ``DATA_PARALLEL_GROUP_WITH_GTP_REMAT``,
    ``DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT``,
    ``EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT``,
    ``EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP_WITH_EGTP``) are preserved
    verbatim so they never collide with ``gtp_remat`` or ``expt_gtp_remat``.
    """
    raw = (pg_desc or pg_name or "").strip()
    if not raw:
        return ""
    key = raw.lower().replace("-", "_")
    return _GTP_PG_DOMAIN_MAP.get(key, raw)


def _build_operation_ir_from_kernels(
    kernels: list[KernelEvent],
    *,
    rank: int = 0,
    host: str = "localhost",
    topology: TopologySpec | None = None,
    phase_ranges: list[tuple[float, float, str]] | None = None,
    merge_gap_us: float = 50.0,
    merge_comm: bool = True,
    t0_override: float | None = None,
    kernel_id_offset: int = 0,
    kernel_pg_meta: dict[int, dict[str, Any]] | None = None,
) -> ExecutionInstance:
    """Group KernelIR into stream-aware OperationIR nodes with stream-order & cross-stream edges."""
    topo = topology or TopologySpec(world_size=1)
    if not kernels:
        return ExecutionInstance(topology=topo, flags={"empty_trace": True, "single_rank_no_rendezvous": True})

    t0 = t0_override if t0_override is not None else min(k.start_us for k in kernels)
    # Normalize timestamps relative to trace start so replay starts near 0.
    norm_kernels: list[KernelEvent] = []
    for idx, k in enumerate(kernels):
        nk = KernelEvent(
            kernel_id=kernel_id_offset + idx,
            rank=k.rank,
            name=k.name,
            category=k.category,
            stream=k.stream,
            start_us=k.start_us - t0,
            end_us=k.end_us - t0,
            duration_us=k.duration_us,
            correlation_id=k.correlation_id,
            host_launch_us=(k.host_launch_us - t0) if k.host_launch_us is not None else None,
            host_dur_us=k.host_dur_us,
            host_tid=k.host_tid,
            op_node_id=k.op_node_id,
            is_comm=k.is_comm,
            is_memcpy=k.is_memcpy,
            memcpy_dir=k.memcpy_dir,
            callstack=k.callstack,
            device_id=k.device_id,
        )
        norm_kernels.append(nk)

    norm_phases: list[tuple[float, float, str]] = []
    phase_starts: list[float] = []
    phase_prefix_max_end: list[float] = []
    if phase_ranges:
        norm_phases = sorted((s - t0, e - t0, nm) for s, e, nm in phase_ranges)
        cur_max_e = float("-inf")
        for s, e, _nm in norm_phases:
            phase_starts.append(s)
            if e > cur_max_e:
                cur_max_e = e
            phase_prefix_max_end.append(cur_max_e)

    def _phase_of(k: KernelEvent) -> str:
        if not norm_phases:
            return ""
        # Use host_launch_us when available (submission order), else kernel start_us.
        ts = k.host_launch_us if k.host_launch_us is not None else k.start_us
        hi = bisect_right(phase_starts, ts)
        if hi <= 0 or phase_prefix_max_end[hi - 1] < ts:
            return ""
        # Return the earliest interval in sorted norm_phases containing ts (exact match to linear scan).
        lo = bisect_left(phase_prefix_max_end, ts, 0, hi)
        for idx in range(lo, hi):
            s, e, nm = norm_phases[idx]
            if s <= ts <= e:
                return nm
        return ""

    # Group kernels per stream into contiguous semantic segments of same (phase, category).
    by_stream: dict[str, list[KernelEvent]] = defaultdict(list)
    for k in norm_kernels:
        by_stream[k.stream].append(k)

    nodes: dict[str, OpNode] = {}
    edges: list[Edge] = []
    collectives: dict[str, list[str]] = {}
    stream_nodes: dict[str, list[OpNode]] = {}

    for stream, sks in sorted(by_stream.items()):
        sks.sort(key=lambda x: (x.start_us, x.end_us, x.kernel_id))
        segs: list[list[KernelEvent]] = []
        cur_seg: list[KernelEvent] = []
        cur_key: tuple[str, str] | None = None
        cur_end = 0.0

        for k in sks:
            phase = _phase_of(k)
            seg_key = (phase, k.category)
            can_merge = (
                bool(cur_seg)
                and seg_key == cur_key
                and (k.start_us - cur_end) <= merge_gap_us
                and (merge_comm or (not k.is_comm and not cur_seg[-1].is_comm))
            )
            if can_merge:
                cur_seg.append(k)
                cur_end = max(cur_end, k.end_us)
            else:
                if cur_seg:
                    segs.append(cur_seg)
                cur_seg = [k]
                cur_key = seg_key
                cur_end = k.end_us
        if cur_seg:
            segs.append(cur_seg)

        s_list: list[OpNode] = []
        prev_nid: str | None = None
        for seg_idx, seg in enumerate(segs):
            phase = _phase_of(seg[0])
            cat = seg[0].category
            is_comm = any(k.is_comm for k in seg)
            is_memcpy = any(k.is_memcpy for k in seg)
            if is_comm:
                sem = CommSemantics.STANDALONE_LOCAL
                scope = "comm"
            elif is_memcpy:
                sem = CommSemantics.LOCAL_COMPUTE
                scope = None
            else:
                sem = CommSemantics.LOCAL_COMPUTE
                scope = None

            top_k = max(seg, key=lambda k: k.duration_us).name
            op_label = f"{phase}:{cat}" if phase else cat
            nid = f"r{rank}:s{stream}:op{seg_idx}"
            s_us = min(k.start_us for k in seg)
            e_us = max(k.end_us for k in seg)
            cid = f"comm:r{rank}:s{stream}:op{seg_idx}" if is_comm else None
            meta: dict[str, Any] = {
                "kernel_count": len(seg),
                "phase": phase,
                "is_memcpy": is_memcpy,
                "memcpy_dir": seg[0].memcpy_dir,
                "top_kernel": top_k[:120],
            }
            if is_comm:
                meta["nccl_op"] = _classify_nccl_collective(top_k)
                if kernel_pg_meta:
                    pg_entries = [
                        kernel_pg_meta.get(k.kernel_id - kernel_id_offset)
                        for k in seg
                        if k.is_comm
                    ]
                    if pg_entries and all(p is not None for p in pg_entries):
                        keys = {(p["pg_ranks"], p["pg_domain"]) for p in pg_entries if p is not None}
                        if len(keys) == 1:
                            pg0 = pg_entries[0]
                            assert pg0 is not None
                            pg_ranks_t: tuple[int, ...] = pg0["pg_ranks"]
                            pg_domain = str(pg0["pg_domain"])
                            ranks_str = ",".join(str(r) for r in pg_ranks_t)
                            pg_label = f"{pg_domain}[{ranks_str}]" if pg_domain else f"pg[{ranks_str}]"
                            meta["pg_ranks"] = list(pg_ranks_t)
                            meta["pg_name"] = pg0["pg_name"]
                            meta["pg_desc"] = pg0["pg_desc"]
                            meta["pg_domain"] = pg_domain
                            meta["pg_label"] = pg_label
                            scope = pg_domain or pg_label
            node = OpNode(
                node_id=nid,
                rank=rank,
                host=host,
                pp_stage=topo.rank_coords(rank)["pp"] if rank < topo.world_size else 0,
                microbatch=0,
                chunk=0,
                layer=seg_idx,
                op=op_label,
                kind=cat,
                stream=stream,
                unit_id=f"r{rank}:step",
                comm_semantics=sem,
                comm_scope=scope,
                collective_id=cid,
                start_us=s_us,
                end_us=e_us,
                duration_us=max(0.0, e_us - s_us),
                kernel_ids=[k.kernel_id for k in seg],
                meta=meta,
            )
            for k in seg:
                k.op_node_id = nid
            nodes[nid] = node
            s_list.append(node)
            if cid is not None:
                collectives[cid] = [nid]
            if prev_nid is not None:
                edges.append(Edge(src=prev_nid, dst=nid, kind=EdgeKind.STREAM_ORDER))
            prev_nid = nid
        stream_nodes[stream] = s_list

    # Add causal cross-stream synchronization edges when a non-primary stream starts after a
    # primary stream node finished immediately before its host launch (within tight launch order).
    # Keeping edges acyclic: only connect u -> v if u.end_us <= v.start_us.
    all_nodes_sorted = sorted(nodes.values(), key=lambda n: (n.start_us or 0.0, n.end_us or 0.0))
    unit = PipelineUnit(
        unit_id=f"r{rank}:step",
        rank=rank,
        pp_stage=topo.rank_coords(rank)["pp"] if rank < topo.world_size else 0,
        microbatch=0,
        chunk=0,
        phase="steady",
        kind="fb",
        start_us=min(n.start_us for n in all_nodes_sorted) if all_nodes_sorted else 0.0,
        end_us=max(n.end_us for n in all_nodes_sorted) if all_nodes_sorted else 0.0,
        op_ids=[n.node_id for n in all_nodes_sorted],
    )

    inst = ExecutionInstance(
        topology=topo,
        units=[unit],
        nodes=nodes,
        edges=edges,
        collectives=collectives,
        kernels=norm_kernels,
        metadata={"source_kind": "kernel_trace", "trace_t0_us": t0},
    )
    split_collective_rendezvous(inst)
    inst.compute_ready_and_gaps()
    return inst


# ---------- Loader 1: PyTorch Profiler Chrome trace (.json / .json.gz) ----------

_INTERESTING_PHASES = (
    "optimizer.step",
    "forward_backward",
    "backward",
    "forward",
    "allreduce",
    "all_gather",
    "all_to_all",
    "prepare_grads",
    "offload_master",
    "reload_master",
)


_DEVICE_SWITCH_APIS = (
    "cudasetdevice",
    "cuctxsetcurrent",
    "cuctxpushcurrent",
    "cuctxpopcurrent",
)


def _parse_optional_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _record_unique_dev(mapping: dict[int, int | None], key: int | None, dev: int | None) -> None:
    if key is None or dev is None:
        return
    if key not in mapping:
        mapping[key] = dev
    elif mapping[key] != dev:
        mapping[key] = None


def _infer_thread_device(
    launch_ts: list[float],
    launch_devs: list[int],
    switch_ts: list[float],
    sync_ts: float,
) -> int | None:
    """Infer calling host thread's active CUDA device at ``sync_ts`` if unambiguous.

    Uses the most recent correlated GPU launch on the same thread at or before
    ``sync_ts``, and returns ``None`` (fail-closed) if any device/context-switch
    call occurred in ``[last_launch_ts, sync_ts]`` or if tied launches disagree.
    """
    if not launch_ts:
        return None
    idx = bisect_right(launch_ts, sync_ts) - 1
    if idx < 0:
        return None
    last_ts = launch_ts[idx]
    devs_at_last = {launch_devs[idx]}
    j = idx - 1
    while j >= 0 and launch_ts[j] == last_ts:
        devs_at_last.add(launch_devs[j])
        j -= 1
    if len(devs_at_last) != 1:
        return None
    if switch_ts:
        sw_idx = bisect_left(switch_ts, last_ts)
        if sw_idx < len(switch_ts) and switch_ts[sw_idx] <= sync_ts:
            return None
    return next(iter(devs_at_last))


def _sort_device_ids(devs: set[int | None]) -> list[int | None]:
    return sorted(devs, key=lambda d: (0, d) if d is not None else (1, 0))


_RANK_FILENAME_RE = re.compile(r"(?:^|[^0-9])rank[-_]?(\d+)(?:[^0-9]|$)", re.IGNORECASE)
_NON_COLLECTIVE_RPC_NAMES = frozenset({"", "wait", "_wait", "init"})


def _parse_pg_ranks(raw: Any) -> tuple[int, ...] | None:
    """Parse PyTorch Kineto ``Process Group Ranks`` (list or string like ``'[0, 1]'``) into sorted unique ints."""
    if raw is None or isinstance(raw, bool):
        return None
    seq: Any = raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            seq = json.loads(s)
        except Exception:
            return None
    if not isinstance(seq, (list, tuple)) or not seq:
        return None
    parsed: list[int] = []
    for item in seq:
        iv = _parse_optional_int(item)
        if iv is None or iv < 0:
            return None
        parsed.append(iv)
    return tuple(sorted(set(parsed)))


def _infer_rank_from_trace(data: Any, path: Path) -> int | None:
    if isinstance(data, dict):
        dist_info = data.get("distributedInfo")
        if isinstance(dist_info, dict):
            r = _parse_optional_int(dist_info.get("rank"))
            if r is not None:
                return r
    m = _RANK_FILENAME_RE.search(path.name)
    if m:
        return int(m.group(1))
    return None


def _parse_chrome_trace_raw(
    path: str | Path,
    *,
    rank_override: int | None = None,
    host_override: str | None = None,
) -> dict[str, Any]:
    """Parse one PyTorch Chrome trace into raw timestamps, kernels, phases, and device-attributed syncs."""
    p = Path(path)
    opener = gzip.open if p.name.endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    events = data.get("traceEvents", []) if isinstance(data, dict) else data

    inferred_rank = _infer_rank_from_trace(data, p)
    rank = rank_override if rank_override is not None else inferred_rank
    host = host_override
    if host is None:
        raw_host = data.get("host_name") if isinstance(data, dict) else None
        host = str(raw_host) if raw_host else "localhost"
    base_ns = _parse_optional_int(data.get("baseTimeNanoseconds")) if isinstance(data, dict) else None

    # Pass 1: collect cuda_runtime launches, device-wide sync barriers, GPU kernels, CPU ops, and phases.
    runtime_by_corr: dict[int, tuple[float, float, str | None]] = {}
    runtime_launches: list[tuple[tuple[Any, Any], float, int]] = []
    thread_switches: dict[tuple[Any, Any], list[float]] = defaultdict(list)
    raw_sync_entries: list[tuple[float, float, tuple[Any, Any] | None, int | None, int | None]] = []
    raw_stream_sync_entries: list[tuple[float, float, tuple[Any, Any] | None, int | None, int | None, str, str | None]] = []
    raw_cpu_ops: list[tuple[float, float, str, str, str | None]] = []
    sync_act_dev_by_corr: dict[int, int | None] = {}
    sync_act_ctx_by_corr: dict[int, int | None] = {}
    context_to_dev: dict[int, int | None] = {}
    corr_to_dev: dict[int, int | None] = {}
    phase_ranges: list[tuple[float, float, str]] = []
    raw_kernels: list[KernelEvent] = []
    rpc_by_ext: dict[int, dict[str, Any] | None] = {}
    kernel_ext_ids: list[tuple[int, int]] = []
    eff_rank = rank if rank is not None else 0

    for ev in events:
        if ev.get("ph") != "X" or "dur" not in ev or "ts" not in ev:
            continue
        dur = float(ev["dur"])
        ts = float(ev["ts"])
        if dur < 0:
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", "<unknown>"))
        args = ev.get("args") or {}

        if cat in ("cuda_runtime", "cuda_driver", "runtime"):
            pid = ev.get("pid")
            tid = ev.get("tid")
            tkey = (pid, tid) if (pid is not None or tid is not None) else None
            tkey_str = f"{pid}:{tid}" if tkey is not None else None
            low_name = name.lower()
            if tkey is not None and any(api in low_name for api in _DEVICE_SWITCH_APIS):
                thread_switches[tkey].append(ts)
            if dur <= 0:
                continue
            if dur >= 50.0:
                raw_cpu_ops.append((ts, ts + dur, name, cat, tkey_str))
            corr_int = _parse_optional_int(args.get("correlation"))
            if corr_int is not None:
                runtime_by_corr[corr_int] = (ts, dur, tkey_str)
                if tkey is not None and "peer" not in low_name:
                    runtime_launches.append((tkey, ts, corr_int))
            if "cudadevicesynchronize" in low_name:
                explicit_dev = _parse_optional_int(args.get("device"))
                if explicit_dev is None:
                    explicit_dev = _parse_optional_int(args.get("deviceId"))
                raw_sync_entries.append((ts, dur, tkey, corr_int, explicit_dev))
            elif (
                "streamsynchronize" in low_name
                or "eventsynchronize" in low_name
                or low_name in ("cudamemcpy", "cudamemcpy2d", "cumemcpydtoh", "cumemcpyhtod")
            ):
                explicit_dev = _parse_optional_int(args.get("device"))
                if explicit_dev is None:
                    explicit_dev = _parse_optional_int(args.get("deviceId"))
                raw_stream_sync_entries.append((ts, dur, tkey, corr_int, explicit_dev, name, tkey_str))
        elif dur <= 0:
            continue
        elif cat in ("cuda_sync", "gpu_sync", "sync"):
            corr_int = _parse_optional_int(args.get("correlation"))
            if corr_int is not None:
                dev = _parse_optional_int(args.get("device"))
                if dev is None:
                    dev = _parse_optional_int(args.get("deviceId"))
                if dev is not None:
                    _record_unique_dev(sync_act_dev_by_corr, corr_int, dev)
                else:
                    ctx = _parse_optional_int(args.get("context"))
                    if ctx is None:
                        ctx = _parse_optional_int(args.get("contextId"))
                    if ctx is not None:
                        _record_unique_dev(sync_act_ctx_by_corr, corr_int, ctx)
        elif cat in ("user_annotation", "cpu_op"):
            low = name.lower()
            if dur >= 50.0:
                pid = ev.get("pid")
                tid = ev.get("tid")
                tkey_str = f"{pid}:{tid}" if (pid is not None or tid is not None) else None
                raw_cpu_ops.append((ts, ts + dur, name, cat, tkey_str))
            if cat == "cpu_op" and low == "record_param_comms":
                coll_name = str(args.get("Collective name") or "").strip().lower()
                ext_id = _parse_optional_int(args.get("External id"))
                if ext_id is not None and coll_name not in _NON_COLLECTIVE_RPC_NAMES:
                    pg_ranks = _parse_pg_ranks(args.get("Process Group Ranks"))
                    group_size = _parse_optional_int(args.get("Group size"))
                    if pg_ranks is not None and group_size is not None and len(pg_ranks) != group_size:
                        pg_ranks = None
                    pg_name = str(args.get("Process Group Name") or "").strip()
                    pg_desc = str(args.get("Process Group Description") or "").strip()
                    pg_domain = _normalize_pg_domain(pg_desc, pg_name)
                    if pg_ranks is not None:
                        entry = {
                            "pg_ranks": pg_ranks,
                            "pg_name": pg_name,
                            "pg_desc": pg_desc,
                            "pg_domain": pg_domain,
                            "collective_name": coll_name,
                        }
                        if ext_id not in rpc_by_ext:
                            rpc_by_ext[ext_id] = entry
                        else:
                            prev = rpc_by_ext[ext_id]
                            if prev is None or (prev["pg_ranks"], prev["pg_domain"]) != (pg_ranks, pg_domain):
                                rpc_by_ext[ext_id] = None
                    elif ext_id in rpc_by_ext:
                        rpc_by_ext[ext_id] = None
            for tag in _INTERESTING_PHASES:
                if tag in low and dur >= 500.0:
                    phase_ranges.append((ts, ts + dur, tag))
                    break
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            kcat, is_comm, is_memcpy, mdir = classify_kernel(name, cat)
            stream = str(args.get("stream", ev.get("tid", "0")))
            corr_int = _parse_optional_int(args.get("correlation"))
            ext_id = _parse_optional_int(args.get("External id"))
            dev = _parse_optional_int(args.get("device"))
            if dev is None:
                dev = _parse_optional_int(args.get("deviceId"))
            ctx = _parse_optional_int(args.get("context"))
            if ctx is None:
                ctx = _parse_optional_int(args.get("contextId"))
            _record_unique_dev(context_to_dev, ctx, dev)
            _record_unique_dev(corr_to_dev, corr_int, dev)
            local_kid = len(raw_kernels)
            if is_comm and ext_id is not None:
                kernel_ext_ids.append((local_kid, ext_id))
            raw_kernels.append(
                KernelEvent(
                    kernel_id=local_kid,
                    rank=eff_rank,
                    name=name,
                    category=kcat,
                    stream=stream,
                    start_us=ts,
                    end_us=ts + dur,
                    duration_us=dur,
                    correlation_id=corr_int,
                    is_comm=is_comm,
                    is_memcpy=is_memcpy,
                    memcpy_dir=mdir,
                    device_id=dev,
                )
            )

    launch_tid_counts: dict[str, int] = defaultdict(int)
    for k in raw_kernels:
        if k.correlation_id is not None and k.correlation_id in runtime_by_corr:
            hts, hdur, htkey = runtime_by_corr[k.correlation_id]
            k.host_launch_us = hts
            k.host_dur_us = hdur
            k.host_tid = htkey
            if htkey is not None:
                launch_tid_counts[htkey] += 1
    primary_launch_tid = (
        max(launch_tid_counts.items(), key=lambda kv: kv[1])[0] if launch_tid_counts else None
    )

    kernel_devs: set[int | None] = {k.device_id for k in raw_kernels}
    resolved_syncs: list[tuple[float, float, int | None]] = []
    resolved_stream_syncs: list[tuple[float, float, int | None, str, str | None]] = []
    if raw_kernels and (raw_sync_entries or raw_stream_sync_entries):
        # Build sorted per-thread launch timelines (Chrome traceEvents may be unsorted).
        launches_by_thread_raw: dict[tuple[Any, Any], list[tuple[float, int, int]]] = defaultdict(list)
        for tkey, l_ts, corr_int in runtime_launches:
            dev = corr_to_dev.get(corr_int)
            if dev is not None:
                launches_by_thread_raw[tkey].append((l_ts, corr_int, dev))
        launches_by_thread: dict[tuple[Any, Any], tuple[list[float], list[int]]] = {}
        for tkey, items in launches_by_thread_raw.items():
            items.sort(key=lambda x: (x[0], x[1]))
            launches_by_thread[tkey] = ([x[0] for x in items], [x[2] for x in items])
        for tkey in thread_switches:
            thread_switches[tkey].sort()

        single_rank_dev = next(iter(kernel_devs)) if len(kernel_devs) == 1 else None

        def _resolve_sync_dev(
            ts: float, tkey: tuple[Any, Any] | None, corr_int: int | None, explicit_dev: int | None
        ) -> int | None:
            dev = explicit_dev
            if dev is None and corr_int is not None:
                dev = sync_act_dev_by_corr.get(corr_int)
                if dev is None:
                    dev = corr_to_dev.get(corr_int)
                if dev is None:
                    ctx = sync_act_ctx_by_corr.get(corr_int)
                    if ctx is not None:
                        dev = context_to_dev.get(ctx)
            if dev is None and tkey is not None and tkey in launches_by_thread:
                l_ts_list, l_dev_list = launches_by_thread[tkey]
                dev = _infer_thread_device(l_ts_list, l_dev_list, thread_switches.get(tkey, []), ts)
            if dev is None and len(kernel_devs) == 1:
                dev = single_rank_dev
            return dev

        for ts, dur, tkey, corr_int, explicit_dev in sorted(raw_sync_entries, key=lambda x: (x[0], x[1])):
            resolved_syncs.append((ts, dur, _resolve_sync_dev(ts, tkey, corr_int, explicit_dev)))
        for ts, dur, tkey, corr_int, explicit_dev, api_name, tkey_str in sorted(
            raw_stream_sync_entries, key=lambda x: (x[0], x[1])
        ):
            resolved_stream_syncs.append(
                (ts, dur, _resolve_sync_dev(ts, tkey, corr_int, explicit_dev), api_name, tkey_str)
            )

    kernel_pg_meta: dict[int, dict[str, Any]] = {}
    if rpc_by_ext and kernel_ext_ids:
        for local_kid, ext_id in kernel_ext_ids:
            pg_entry = rpc_by_ext.get(ext_id)
            if pg_entry is not None:
                kernel_pg_meta[local_kid] = pg_entry

    return {
        "path": str(p),
        "rank": rank,
        "host": host,
        "base_ns": base_ns,
        "raw_kernels": raw_kernels,
        "phase_ranges": phase_ranges,
        "resolved_syncs": resolved_syncs,
        "resolved_stream_syncs": resolved_stream_syncs,
        "raw_cpu_ops": raw_cpu_ops,
        "primary_launch_tid": primary_launch_tid,
        "kernel_devs": kernel_devs,
        "kernel_pg_meta": kernel_pg_meta,
    }


def load_chrome_trace(
    path: str | Path,
    *,
    topology: TopologySpec | None = None,
    rank: int = 0,
    host: str = "localhost",
    merge_gap_us: float = 50.0,
) -> ExecutionInstance:
    """Load a single-rank PyTorch Profiler Chrome trace (.json or .json.gz) into an ExecutionInstance."""
    parsed = _parse_chrome_trace_raw(path, rank_override=rank, host_override=host)
    raw_kernels: list[KernelEvent] = parsed["raw_kernels"]
    inst = _build_operation_ir_from_kernels(
        raw_kernels,
        rank=rank,
        host=host,
        topology=topology,
        phase_ranges=parsed["phase_ranges"],
        merge_gap_us=merge_gap_us,
        kernel_pg_meta=parsed["kernel_pg_meta"],
    )
    kernel_devs: set[int | None] = parsed["kernel_devs"]
    if kernel_devs:
        inst.metadata["rank_device_ids"] = {rank: _sort_device_ids(kernel_devs)}
    if raw_kernels:
        t0 = min(k.start_us for k in raw_kernels)
        if parsed["resolved_syncs"]:
            inst.metadata["device_sync_events_us"] = [
                {
                    "rank": rank,
                    "device_id": dev,
                    "start_us": ts - t0,
                    "end_us": (ts + dur) - t0,
                    "dur_us": dur,
                }
                for ts, dur, dev in parsed["resolved_syncs"]
            ]
        if parsed["resolved_stream_syncs"]:
            inst.metadata["stream_sync_events_us"] = [
                {
                    "rank": rank,
                    "device_id": dev,
                    "start_us": ts - t0,
                    "end_us": (ts + dur) - t0,
                    "dur_us": dur,
                    "api": api_name,
                    "host_tid": tkey_str,
                }
                for ts, dur, dev, api_name, tkey_str in parsed["resolved_stream_syncs"]
            ]
        if parsed["raw_cpu_ops"]:
            inst.metadata["cpu_op_spans_by_rank"] = {
                rank: [
                    (s - t0, e - t0, nm, c, tk)
                    for s, e, nm, c, tk in parsed["raw_cpu_ops"]
                ]
            }
        if parsed["primary_launch_tid"] is not None:
            inst.metadata["primary_launch_tid_by_rank"] = {rank: parsed["primary_launch_tid"]}
    inst.metadata["trace_path"] = parsed["path"]
    inst.metadata["source_kind"] = "chrome_trace"
    inst.metadata["trace_kind"] = "torch_chrome"
    inst.metadata["rank_trace_paths"] = {rank: parsed["path"]}
    t0_val = float(inst.metadata.get("trace_t0_us", 0.0))
    inst.metadata["rank_ts_offset_us"] = {rank: -t0_val}
    if parsed["phase_ranges"]:
        inst.metadata["phase_ranges_by_rank"] = {
            rank: [(s - t0_val, e - t0_val, nm) for s, e, nm in parsed["phase_ranges"]]
        }
    return inst


def load_chrome_traces(
    paths: str | Path | Iterable[str | Path],
    *,
    topology: TopologySpec | None = None,
    merge_gap_us: float = 50.0,
) -> ExecutionInstance:
    """Load multi-rank PyTorch Profiler Chrome traces (.json/.json.gz) with shared-clock rendezvous alignment.

    - Uses exact Python-``int`` subtraction on ``baseTimeNanoseconds`` before converting offsets to
      microseconds (avoiding float64 cancellation on ~1.8e18 ns wall-clock epochs).
    - Fails closed to ``clock_alignment_mode="unaligned"`` (skipping cross-rank rendezvous pairing)
      whenever any rank is missing ``baseTimeNanoseconds`` (never defaults missing anchors to 0).
    - Pairs cross-rank NCCL collectives by ``(nccl_op, seq_idx)`` only when every rank observes the
      exact same invocation count for ``nccl_op``; mismatched op families fail closed into
      ``flags["unmatched_collective_ops"]``.
    """
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        if p.is_dir():
            file_list = sorted(p.glob("*.json.gz")) + sorted(p.glob("*.json"))
        else:
            file_list = [p]
    else:
        file_list = [Path(x) for x in paths]

    if not file_list:
        return ExecutionInstance(
            topology=topology or TopologySpec(world_size=1),
            flags={"empty_trace": True, "single_rank_no_rendezvous": True},
        )
    if len(file_list) == 1:
        parsed_one = _parse_chrome_trace_raw(file_list[0])
        r0 = parsed_one["rank"] if parsed_one["rank"] is not None else 0
        return load_chrome_trace(
            file_list[0],
            topology=topology,
            rank=r0,
            host=parsed_one["host"],
            merge_gap_us=merge_gap_us,
        )

    if len(file_list) > 1 and (os.cpu_count() or 1) > 1:
        max_workers = min(len(file_list), 8, max(1, os.cpu_count() or 1))
        try:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                parsed_list = list(pool.map(_parse_chrome_trace_raw, file_list))
        except Exception:
            parsed_list = [_parse_chrome_trace_raw(fp) for fp in file_list]
    else:
        parsed_list = [_parse_chrome_trace_raw(fp) for fp in file_list]
    explicit_ranks = [x["rank"] for x in parsed_list if x["rank"] is not None]
    if explicit_ranks and len(explicit_ranks) != len(parsed_list):
        missing = [x["path"] for x in parsed_list if x["rank"] is None]
        raise ValueError(f"Some Chrome traces lack rank metadata/filename rank: {missing}")

    seen_ranks: dict[int, str] = {}
    for idx, item in enumerate(parsed_list):
        r = item["rank"] if item["rank"] is not None else idx
        if r in seen_ranks:
            raise ValueError(f"Duplicate rank {r} across Chrome traces: {seen_ranks[r]!r} and {item['path']!r}")
        seen_ranks[r] = item["path"]
        item["rank"] = r
        for k in item["raw_kernels"]:
            k.rank = r

    parsed_list.sort(key=lambda x: int(x["rank"]))
    ranks = [int(x["rank"]) for x in parsed_list]
    hosts = {int(x["rank"]): str(x["host"]) for x in parsed_list}
    world_size = max(len(ranks), max(ranks) + 1)
    topo = topology or TopologySpec(world_size=world_size, dp=world_size, rank_to_host=hosts)

    all_have_base = all(x["base_ns"] is not None for x in parsed_list)
    if all_have_base:
        min_base_ns = min(int(x["base_ns"]) for x in parsed_list)
        clock_alignment_mode = "base_time_ns"
        for item in parsed_list:
            shift_us = (int(item["base_ns"]) - min_base_ns) / 1000.0
            item["clock_shift_us"] = shift_us
            if shift_us != 0.0:
                for k in item["raw_kernels"]:
                    k.start_us += shift_us
                    k.end_us += shift_us
                    if k.host_launch_us is not None:
                        k.host_launch_us += shift_us
                item["phase_ranges"] = [(s + shift_us, e + shift_us, nm) for s, e, nm in item["phase_ranges"]]
                item["resolved_syncs"] = [(ts + shift_us, dur, dev) for ts, dur, dev in item["resolved_syncs"]]
                item["resolved_stream_syncs"] = [
                    (ts + shift_us, dur, dev, api_name, tkey_str)
                    for ts, dur, dev, api_name, tkey_str in item["resolved_stream_syncs"]
                ]
                item["raw_cpu_ops"] = [
                    (s + shift_us, e + shift_us, nm, c, tk) for s, e, nm, c, tk in item["raw_cpu_ops"]
                ]
        all_starts = [k.start_us for item in parsed_list for k in item["raw_kernels"]]
        global_t0: float | None = min(all_starts) if all_starts else 0.0
    else:
        clock_alignment_mode = "unaligned"
        global_t0 = None

    units: list[PipelineUnit] = []
    nodes: dict[str, OpNode] = {}
    edges: list[Edge] = []
    collectives: dict[str, list[str]] = {}
    all_kernels: list[KernelEvent] = []
    rank_device_ids: dict[int, list[int | None]] = {}
    all_syncs: list[dict[str, Any]] = []
    all_stream_syncs: list[dict[str, Any]] = []
    cpu_op_spans_by_rank: dict[int, list[tuple[float, float, str, str, str | None]]] = {}
    primary_launch_tid_by_rank: dict[int, str] = {}
    per_rank_comm_by_op: dict[int, dict[str, list[OpNode]]] = {r: defaultdict(list) for r in ranks}
    rank_trace_paths: dict[int, str] = {}
    rank_ts_offset_us: dict[int, float] = {}
    phase_ranges_by_rank: dict[int, list[tuple[float, float, str]]] = {}

    for item in parsed_list:
        r = int(item["rank"])
        raw_kernels: list[KernelEvent] = item["raw_kernels"]
        if not raw_kernels:
            continue
        t0_r = global_t0 if global_t0 is not None else min(k.start_us for k in raw_kernels)
        rank_trace_paths[r] = str(item["path"])
        rank_ts_offset_us[r] = float(item.get("clock_shift_us", 0.0)) - float(t0_r)
        if item["phase_ranges"]:
            phase_ranges_by_rank[r] = [(s - t0_r, e - t0_r, nm) for s, e, nm in item["phase_ranges"]]
        sub = _build_operation_ir_from_kernels(
            raw_kernels,
            rank=r,
            host=hosts[r],
            topology=topo,
            phase_ranges=item["phase_ranges"],
            merge_gap_us=merge_gap_us,
            merge_comm=False,
            t0_override=t0_r,
            kernel_id_offset=len(all_kernels),
            kernel_pg_meta=item["kernel_pg_meta"],
        )
        units.extend(sub.units)
        nodes.update(sub.nodes)
        edges.extend(sub.edges)
        all_kernels.extend(sub.kernels)
        if item["kernel_devs"]:
            rank_device_ids[r] = _sort_device_ids(item["kernel_devs"])
        for ts, dur, dev in item["resolved_syncs"]:
            all_syncs.append(
                {
                    "rank": r,
                    "device_id": dev,
                    "start_us": ts - t0_r,
                    "end_us": (ts + dur) - t0_r,
                    "dur_us": dur,
                }
            )
        for ts, dur, dev, api_name, tkey_str in item["resolved_stream_syncs"]:
            all_stream_syncs.append(
                {
                    "rank": r,
                    "device_id": dev,
                    "start_us": ts - t0_r,
                    "end_us": (ts + dur) - t0_r,
                    "dur_us": dur,
                    "api": api_name,
                    "host_tid": tkey_str,
                }
            )
        if item["raw_cpu_ops"]:
            cpu_op_spans_by_rank[r] = [
                (s - t0_r, e - t0_r, nm, c, tk) for s, e, nm, c, tk in item["raw_cpu_ops"]
            ]
        if item["primary_launch_tid"] is not None:
            primary_launch_tid_by_rank[r] = item["primary_launch_tid"]
        comm_nodes = sorted(
            (n for n in sub.nodes.values() if n.comm_semantics.carries_comm()),
            key=lambda n: (n.start_us or 0.0, n.kernel_ids[0] if n.kernel_ids else 0),
        )
        for cn in comm_nodes:
            nccl_op = str(cn.meta.get("nccl_op", "OtherComm"))
            per_rank_comm_by_op[r][nccl_op].append(cn)

    flags: dict[str, Any] = {}
    unmatched_collective_ops: dict[str, dict[int, int]] = {}
    incomplete_pg_groups: dict[str, dict[str, Any]] = {}
    matched_collective_counts: dict[str, int] = {}
    pg_matching_mode = "none"

    def _keep_local(cn_list: Iterable[OpNode]) -> None:
        for cn in cn_list:
            if cn.collective_id is not None:
                collectives[cn.collective_id] = [cn.node_id]

    if clock_alignment_mode == "base_time_ns" and len(ranks) > 1:
        has_any_pg = any(
            cn.meta.get("pg_ranks") is not None
            for r in ranks
            for op_nodes in per_rank_comm_by_op[r].values()
            for cn in op_nodes
        )
        if has_any_pg:
            pg_matching_mode = "process_group"
            loaded_ranks_set = set(ranks)
            # Group annotated comm ops by (pg_ranks_tuple, pg_domain, nccl_op) -> rank -> list[OpNode].
            pg_buckets: dict[tuple[tuple[int, ...], str, str], dict[int, list[OpNode]]] = defaultdict(
                lambda: defaultdict(list)
            )
            unannotated_by_op: dict[str, dict[int, list[OpNode]]] = defaultdict(lambda: defaultdict(list))
            for r in ranks:
                for nccl_op, op_nodes in per_rank_comm_by_op[r].items():
                    for cn in op_nodes:
                        raw_pgr = cn.meta.get("pg_ranks")
                        if raw_pgr:
                            pgr_t = tuple(int(x) for x in raw_pgr)
                            pg_dom = str(cn.meta.get("pg_domain") or "")
                            pg_buckets[(pgr_t, pg_dom, nccl_op)][r].append(cn)
                        else:
                            unannotated_by_op[nccl_op][r].append(cn)

            # Mixed annotated + unannotated comm ops fail closed (never guess world membership).
            for nccl_op, by_r in sorted(unannotated_by_op.items()):
                unmatched_collective_ops[f"unannotated:{nccl_op}"] = {
                    r: len(by_r.get(r, ())) for r in ranks
                }
                for cn_list in by_r.values():
                    _keep_local(cn_list)

            for (pgr_t, pg_dom, nccl_op), by_r in sorted(pg_buckets.items()):
                ranks_str = ",".join(str(x) for x in pgr_t)
                pg_label = f"{pg_dom}[{ranks_str}]" if pg_dom else f"pg[{ranks_str}]"
                bucket_key = f"{pg_label}:{nccl_op}"
                if len(pgr_t) <= 1:
                    for cn_list in by_r.values():
                        _keep_local(cn_list)
                    continue
                member_set = set(pgr_t)
                if not member_set.issubset(loaded_ranks_set):
                    missing = sorted(member_set - loaded_ranks_set)
                    incomplete_pg_groups[pg_label] = {
                        "expected_ranks": list(pgr_t),
                        "missing_ranks": missing,
                    }
                    for cn_list in by_r.values():
                        _keep_local(cn_list)
                    continue
                stray_ranks = [r for r in by_r if r not in member_set]
                counts = {r: len(by_r.get(r, ())) for r in pgr_t}
                unique_counts = set(counts.values())
                if not stray_ranks and len(unique_counts) == 1 and next(iter(unique_counts)) > 0:
                    n_calls = next(iter(unique_counts))
                    matched_collective_counts[bucket_key] = n_calls
                    for seq_idx in range(n_calls):
                        cid = f"nccl:{pg_label}:{nccl_op}:{seq_idx}"
                        member_ids: list[str] = []
                        for r in pgr_t:
                            cn = by_r[r][seq_idx]
                            cn.collective_id = cid
                            cn.comm_semantics = CommSemantics.STANDALONE_BARRIER
                            cn.comm_scope = pg_dom or pg_label
                            cn.op = f"nccl:{nccl_op}"
                            cn.layer = seq_idx
                            cn.meta["collective_seq"] = seq_idx
                            member_ids.append(cn.node_id)
                        collectives[cid] = member_ids
                else:
                    if stray_ranks:
                        for sr in stray_ranks:
                            counts[sr] = len(by_r[sr])
                    unmatched_collective_ops[bucket_key] = counts
                    for cn_list in by_r.values():
                        _keep_local(cn_list)
        else:
            pg_matching_mode = "world_fallback"
            all_ops = sorted({op for r in ranks for op in per_rank_comm_by_op[r]})
            for nccl_op in all_ops:
                counts = {r: len(per_rank_comm_by_op[r].get(nccl_op, [])) for r in ranks}
                unique_counts = set(counts.values())
                if len(unique_counts) == 1 and next(iter(unique_counts)) > 0:
                    n_calls = next(iter(unique_counts))
                    matched_collective_counts[nccl_op] = n_calls
                    for seq_idx in range(n_calls):
                        cid = f"nccl:{nccl_op}:{seq_idx}"
                        member_ids = []
                        for r in ranks:
                            cn = per_rank_comm_by_op[r][nccl_op][seq_idx]
                            cn.collective_id = cid
                            cn.comm_semantics = CommSemantics.STANDALONE_BARRIER
                            cn.comm_scope = "world"
                            cn.op = f"nccl:{nccl_op}"
                            cn.layer = seq_idx
                            cn.meta["collective_seq"] = seq_idx
                            member_ids.append(cn.node_id)
                        collectives[cid] = member_ids
                else:
                    unmatched_collective_ops[nccl_op] = counts
                    for r in ranks:
                        _keep_local(per_rank_comm_by_op[r].get(nccl_op, []))

        if incomplete_pg_groups:
            flags["partial_collective_matching"] = True
            flags["incomplete_pg_groups"] = incomplete_pg_groups
        if unmatched_collective_ops:
            flags["partial_collective_matching"] = True
            flags["unmatched_collective_ops"] = unmatched_collective_ops
    else:
        if len(ranks) > 1:
            flags["clock_unaligned_no_rendezvous"] = True
        for r in ranks:
            for op_nodes in per_rank_comm_by_op[r].values():
                _keep_local(op_nodes)

    if not all_kernels:
        flags["empty_trace"] = True
    inst = ExecutionInstance(
        topology=topo,
        units=units,
        nodes=nodes,
        edges=edges,
        collectives=collectives,
        kernels=all_kernels,
        flags=flags,
        metadata={
            "source_kind": "chrome_trace_multi_rank",
            "trace_kind": "torch_chrome",
            "trace_paths": [str(x["path"]) for x in parsed_list],
            "rank_trace_paths": rank_trace_paths,
            "rank_ts_offset_us": rank_ts_offset_us,
            "clock_alignment_mode": clock_alignment_mode,
            "pg_matching_mode": pg_matching_mode,
            "matched_collective_counts": matched_collective_counts,
            "rank_device_ids": rank_device_ids,
            "device_sync_events_us": all_syncs,
            "stream_sync_events_us": all_stream_syncs,
            "cpu_op_spans_by_rank": cpu_op_spans_by_rank,
            "phase_ranges_by_rank": phase_ranges_by_rank,
            "primary_launch_tid_by_rank": primary_launch_tid_by_rank,
        },
    )
    split_collective_rendezvous(inst)
    inst.compute_ready_and_gaps()
    return inst


# ---------- Loader 2: Nsight Systems SQLite / .nsys-rep (single-rank & multi-rank) ----------

_RSI_CLOCK_ANCHOR_RE = re.compile(r"^rsi:clock_anchor(?:[:=](?:wall_ns=)?)(\d+)(?::|$)", re.IGNORECASE)


def _parse_rsi_comm_nvtx(text: str) -> dict[str, Any] | None:
    """Parse structured ``rsi:comm:pg=<desc>:op=<op>[:ranks=0,1][:bytes=...]`` NVTX marker."""
    s = text.strip()
    if not s.lower().startswith("rsi:comm:"):
        return None
    kv: dict[str, str] = {}
    for part in s[len("rsi:comm:") :].split(":"):
        if "=" in part:
            k, v = part.split("=", 1)
            kv[k.strip().lower()] = v.strip()
    pg_dom = kv.get("pg", "")
    op_nm = kv.get("op", "").lower()
    raw_ranks = kv.get("ranks", "")
    if not raw_ranks:
        return None
    if not raw_ranks.startswith("["):
        raw_ranks = f"[{raw_ranks}]"
    pg_ranks = _parse_pg_ranks(raw_ranks)
    if pg_ranks is None:
        return None
    return {
        "pg_ranks": pg_ranks,
        "pg_name": pg_dom,
        "pg_desc": pg_dom,
        "pg_domain": pg_dom,
        "collective_name": op_nm,
    }


def _resolve_nsys_sqlite_path(path: str | Path) -> tuple[Path, Path]:
    """Return ``(orig_path, sqlite_path)``, converting ``.nsys-rep`` via ``tools.ensure_sqlite``."""
    p = Path(path)
    if p.suffix == ".nsys-rep":
        from profiler_rsi import tools

        return p, tools.ensure_sqlite(p)
    return p, p


def _parse_nsys_sqlite_raw(
    path: str | Path,
    *,
    rank_override: int | None = None,
    host_override: str | None = None,
    window_s: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Parse one nsys ``.sqlite`` (or ``.nsys-rep``) into raw kernels, NVTX scopes, syncs & clock anchors."""
    orig_p, sq_p = _resolve_nsys_sqlite_path(path)
    inferred_rank = _infer_rank_from_trace(None, orig_p)
    rank = rank_override if rank_override is not None else inferred_rank
    eff_rank = rank if rank is not None else 0
    host = host_override or "localhost"

    raw_kernels: list[KernelEvent] = []
    phase_ranges: list[tuple[float, float, str]] = []
    raw_cpu_ops: list[tuple[float, float, str, str, str | None]] = []
    raw_sync_entries: list[tuple[int, float, float, int | None, int | None, int | None]] = []
    raw_stream_sync_entries: list[tuple[int, float, float, int | None, int | None, int | None, str]] = []
    runtime_launches: list[tuple[int, int, int]] = []
    thread_switches: dict[int, list[int]] = defaultdict(list)
    context_to_dev: dict[int, int | None] = {}
    corr_to_dev: dict[int, int | None] = {}
    sync_corr_to_dev: dict[int, int | None] = {}
    trace_all_devs: set[int | None] = set()
    clock_anchors_ns: list[tuple[int, int]] = []  # (local_nvtx_ns, wall_ns)
    nvtx_comm_spans: dict[str | None, list[tuple[float, float, dict[str, Any]]]] = defaultdict(list)

    if window_s is not None and float(window_s[1]) <= float(window_s[0]):
        return {
            "path": str(orig_p),
            "sqlite_path": str(sq_p),
            "rank": rank,
            "host": host,
            "empty_window": True,
            "raw_kernels": [],
            "phase_ranges": [],
            "raw_cpu_ops": [],
            "resolved_syncs": [],
            "resolved_stream_syncs": [],
            "primary_launch_tid": None,
            "kernel_devs": set(),
            "kernel_pg_meta": {},
            "clock_anchors_ns": [],
        }

    with closing(sqlite3.connect(str(sq_p))) as con:
        cur = con.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables or "StringIds" not in tables:
            return {
                "path": str(orig_p),
                "sqlite_path": str(sq_p),
                "rank": rank,
                "host": host,
                "empty_window": False,
                "raw_kernels": [],
                "phase_ranges": [],
                "raw_cpu_ops": [],
                "resolved_syncs": [],
                "resolved_stream_syncs": [],
                "primary_launch_tid": None,
                "kernel_devs": set(),
                "kernel_pg_meta": {},
                "clock_anchors_ns": [],
            }

        strings = dict(cur.execute("SELECT id, value FROM StringIds").fetchall())
        win_ns: tuple[int, int] | None = None
        if window_s is not None:
            w_lo_s, w_hi_s = float(window_s[0]), float(window_s[1])
            base = cur.execute("SELECT MIN(start) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
            if base is not None:
                win_ns = (base + int(round(w_lo_s * 1e9)), base + int(round(w_hi_s * 1e9)))

        def _cols(tbl: str) -> set[str]:
            return {r[1] for r in cur.execute(f"PRAGMA table_info({tbl})")}

        # Full-trace device mappings before window filtering so multi-GPU detection never aliases.
        for tbl in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if tbl not in tables:
                continue
            cols = _cols(tbl)
            if "deviceId" not in cols:
                continue
            has_ctx = "contextId" in cols
            has_corr = "correlationId" in cols
            sel = ["deviceId"]
            if has_ctx:
                sel.append("contextId")
            if has_corr:
                sel.append("correlationId")
            for row in cur.execute(f"SELECT {', '.join(sel)} FROM {tbl}"):
                dev = _parse_optional_int(row[0])
                trace_all_devs.add(dev)
                pos = 1
                if has_ctx:
                    ctx = _parse_optional_int(row[pos])
                    _record_unique_dev(context_to_dev, ctx, dev)
                    pos += 1
                if has_corr:
                    cid = _parse_optional_int(row[pos])
                    _record_unique_dev(corr_to_dev, cid, dev)

        if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" in tables:
            scols = _cols("CUPTI_ACTIVITY_KIND_SYNCHRONIZATION")
            if "correlationId" in scols and ("deviceId" in scols or "contextId" in scols):
                has_sdev = "deviceId" in scols
                has_sctx = "contextId" in scols
                ssel = ["correlationId"]
                if has_sdev:
                    ssel.append("deviceId")
                if has_sctx:
                    ssel.append("contextId")
                for row in cur.execute(f"SELECT {', '.join(ssel)} FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"):
                    cid = _parse_optional_int(row[0])
                    if cid is None:
                        continue
                    pos = 1
                    dev = None
                    if has_sdev:
                        dev = _parse_optional_int(row[pos])
                        pos += 1
                    if dev is None and has_sctx:
                        ctx = _parse_optional_int(row[pos])
                        if ctx is not None:
                            dev = context_to_dev.get(ctx)
                    _record_unique_dev(sync_corr_to_dev, cid, dev)

        runtime_by_corr: dict[int, tuple[float, float, str | None]] = {}
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            rt_cols = _cols("CUPTI_ACTIVITY_KIND_RUNTIME")
            has_name = "nameId" in rt_cols
            has_gtid = "globalTid" in rt_cols
            has_rdev = "deviceId" in rt_cols
            rsel = ["correlationId", "start", "end"]
            if has_name:
                rsel.append("nameId")
            if has_gtid:
                rsel.append("globalTid")
            if has_rdev:
                rsel.append("deviceId")
            for row in cur.execute(f"SELECT {', '.join(rsel)} FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
                cid_raw, s, e = row[0], row[1], row[2]
                if s is None:
                    continue
                pos = 3
                nm_id = row[pos] if has_name else None
                if has_name:
                    pos += 1
                gtid = _parse_optional_int(row[pos]) if has_gtid else None
                if has_gtid:
                    pos += 1
                explicit_dev = _parse_optional_int(row[pos]) if has_rdev else None

                nm_raw = strings.get(nm_id, "") if nm_id is not None else ""
                nm_low = nm_raw.lower()
                gtid_str = str(gtid) if gtid is not None else None
                if gtid is not None and nm_low and any(api in nm_low for api in _DEVICE_SWITCH_APIS):
                    thread_switches[gtid].append(int(s))
                if e is None or e <= s:
                    continue

                cid = _parse_optional_int(cid_raw)
                s_us, d_us = s / 1e3, (e - s) / 1e3
                if d_us >= 50.0 and nm_raw:
                    raw_cpu_ops.append((s_us, e / 1e3, nm_raw, "cuda_runtime", gtid_str))
                if cid is not None:
                    runtime_by_corr[cid] = (s_us, d_us, gtid_str)
                    if gtid is not None and "peer" not in nm_low:
                        runtime_launches.append((gtid, int(s), cid))
                if nm_low and "cudadevicesynchronize" in nm_low:
                    if win_ns is not None:
                        if e > win_ns[0] and s < win_ns[1]:
                            cs = max(s, win_ns[0])
                            ce = min(e, win_ns[1])
                            if ce > cs:
                                raw_sync_entries.append((int(s), cs / 1e3, (ce - cs) / 1e3, gtid, cid, explicit_dev))
                    else:
                        raw_sync_entries.append((int(s), s_us, d_us, gtid, cid, explicit_dev))
                elif nm_low and (
                    "streamsynchronize" in nm_low
                    or "eventsynchronize" in nm_low
                    or nm_low in ("cudamemcpy", "cudamemcpy2d", "cumemcpydtoh", "cumemcpyhtod")
                ):
                    if win_ns is not None:
                        if e > win_ns[0] and s < win_ns[1]:
                            cs = max(s, win_ns[0])
                            ce = min(e, win_ns[1])
                            if ce > cs:
                                raw_stream_sync_entries.append(
                                    (int(s), cs / 1e3, (ce - cs) / 1e3, gtid, cid, explicit_dev, nm_raw)
                                )
                    else:
                        raw_stream_sync_entries.append((int(s), s_us, d_us, gtid, cid, explicit_dev, nm_raw))

        launch_tid_counts: dict[str, int] = defaultdict(int)

        def _append_gpu_event(
            s_ns: int,
            e_ns: int,
            sid: Any,
            cid_raw: Any,
            name: str,
            cat_hint: str,
            dev: int | None,
        ) -> None:
            if win_ns is not None:
                s_ns = max(s_ns, win_ns[0])
                e_ns = min(e_ns, win_ns[1])
                if e_ns <= s_ns:
                    return
            kcat, is_comm, is_memcpy, mdir = classify_kernel(name, cat_hint)
            cid_i = _parse_optional_int(cid_raw)
            hts, hdur, htid = runtime_by_corr.get(cid_i, (None, None, None)) if cid_i is not None else (None, None, None)
            if htid is not None:
                launch_tid_counts[htid] += 1
            raw_kernels.append(
                KernelEvent(
                    kernel_id=len(raw_kernels),
                    rank=eff_rank,
                    name=name,
                    category=kcat,
                    stream=str(sid),
                    start_us=s_ns / 1e3,
                    end_us=e_ns / 1e3,
                    duration_us=(e_ns - s_ns) / 1e3,
                    correlation_id=cid_i,
                    host_launch_us=hts,
                    host_dur_us=hdur,
                    host_tid=htid,
                    is_comm=is_comm,
                    is_memcpy=is_memcpy,
                    memcpy_dir=mdir,
                    device_id=dev,
                )
            )

        kcols = _cols("CUPTI_ACTIVITY_KIND_KERNEL")
        k_has_dev = "deviceId" in kcols
        q = (
            "SELECT start, end, streamId, correlationId, COALESCE(demangledName, shortName)"
            + (", deviceId" if k_has_dev else "")
            + " FROM CUPTI_ACTIVITY_KIND_KERNEL"
        )
        q_args: tuple[Any, ...] = ()
        if win_ns is not None:
            q += " WHERE end > ? AND start < ?"
            q_args = win_ns
        for row in cur.execute(q, q_args):
            s, e, sid, cid, nm_id = row[0], row[1], row[2], row[3], row[4]
            if s is None or e is None or e <= s:
                continue
            dev = _parse_optional_int(row[5]) if k_has_dev else None
            name = strings.get(nm_id, str(nm_id))
            _append_gpu_event(int(s), int(e), sid, cid, name, "kernel", dev)

        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            mcols = _cols("CUPTI_ACTIVITY_KIND_MEMCPY")
            m_has_dev = "deviceId" in mcols
            mq = (
                "SELECT start, end, streamId, correlationId, copyKind"
                + (", deviceId" if m_has_dev else "")
                + " FROM CUPTI_ACTIVITY_KIND_MEMCPY"
            )
            m_args: tuple[Any, ...] = ()
            if win_ns is not None:
                mq += " WHERE end > ? AND start < ?"
                m_args = win_ns
            kind_map = {1: "Memcpy HtoD", 2: "Memcpy DtoH", 8: "Memcpy DtoD", 10: "Memcpy PtoP"}
            for row in cur.execute(mq, m_args):
                s, e, sid, cid, ckind = row[0], row[1], row[2], row[3], row[4]
                if s is None or e is None or e <= s:
                    continue
                dev = _parse_optional_int(row[5]) if m_has_dev else None
                name = kind_map.get(ckind, f"Memcpy kind={ckind}")
                _append_gpu_event(int(s), int(e), sid, cid, name, "gpu_memcpy", dev)

        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
            mscols = _cols("CUPTI_ACTIVITY_KIND_MEMSET")
            ms_has_dev = "deviceId" in mscols
            ms_has_stream = "streamId" in mscols
            ms_has_corr = "correlationId" in mscols
            msel = ["start", "end"]
            if ms_has_stream:
                msel.append("streamId")
            if ms_has_corr:
                msel.append("correlationId")
            if ms_has_dev:
                msel.append("deviceId")
            msq = f"SELECT {', '.join(msel)} FROM CUPTI_ACTIVITY_KIND_MEMSET"
            ms_args: tuple[Any, ...] = ()
            if win_ns is not None:
                msq += " WHERE end > ? AND start < ?"
                ms_args = win_ns
            for row in cur.execute(msq, ms_args):
                s, e = row[0], row[1]
                if s is None or e is None or e <= s:
                    continue
                pos = 2
                sid = row[pos] if ms_has_stream else 0
                if ms_has_stream:
                    pos += 1
                cid = row[pos] if ms_has_corr else None
                if ms_has_corr:
                    pos += 1
                dev = _parse_optional_int(row[pos]) if ms_has_dev else None
                _append_gpu_event(int(s), int(e), sid, cid, "Memset (Device)", "gpu_memset", dev)

        if "NVTX_EVENTS" in tables:
            ncols = _cols("NVTX_EVENTS")
            has_ngtid = "globalTid" in ncols
            has_ntext = "text" in ncols
            has_ntid = "textId" in ncols
            nsel = ["eventType", "start", "end"]
            if has_ntext:
                nsel.append("text")
            if has_ntid:
                nsel.append("textId")
            if has_ngtid:
                nsel.append("globalTid")
            for row in cur.execute(f"SELECT {', '.join(nsel)} FROM NVTX_EVENTS WHERE start IS NOT NULL"):
                ev_type, s, e = row[0], row[1], row[2]
                pos = 3
                txt = row[pos] if has_ntext else None
                if has_ntext:
                    pos += 1
                tid_id = row[pos] if has_ntid else None
                if has_ntid:
                    pos += 1
                ngtid = _parse_optional_int(row[pos]) if has_ngtid else None
                nm = str(txt) if txt is not None else str(strings.get(tid_id, ""))
                if not nm:
                    continue
                # Check structured rsi:clock_anchor mark or range (eventType 34=mark, 59=push/pop, 60=start/end)
                m_anc = _RSI_CLOCK_ANCHOR_RE.match(nm.strip())
                if m_anc:
                    clock_anchors_ns.append((int(s), int(m_anc.group(1))))
                    continue
                if ev_type not in (59, 60) or e is None or e <= s:
                    continue
                s_us, e_us = s / 1e3, e / 1e3
                dur_us = e_us - s_us
                low = nm.lower()
                ngtid_str = str(ngtid) if ngtid is not None else None
                # Structured rsi:* NVTX contract
                if low.startswith("rsi:phase="):
                    phase_val = low.split("=", 1)[1].split(":", 1)[0].strip()
                    phase_ranges.append((s_us, e_us, f"rsi:phase={phase_val}"))
                    raw_cpu_ops.append((s_us, e_us, nm, "user_annotation", ngtid_str))
                    continue
                if low.startswith("rsi:mod="):
                    raw_cpu_ops.append((s_us, e_us, nm, "user_annotation", ngtid_str))
                    continue
                if low.startswith("rsi:comm:"):
                    pg_entry = _parse_rsi_comm_nvtx(nm)
                    if pg_entry is not None:
                        nvtx_comm_spans[ngtid_str].append((s_us, e_us, pg_entry))
                    raw_cpu_ops.append((s_us, e_us, nm, "user_annotation", ngtid_str))
                    continue
                # General NVTX ranges -> cpu_op_spans_by_rank + phase_ranges_by_rank
                if dur_us >= 50.0:
                    raw_cpu_ops.append((s_us, e_us, nm, "user_annotation", ngtid_str))
                if dur_us >= 500.0:
                    for tag in _INTERESTING_PHASES:
                        if tag in low:
                            phase_ranges.append((s_us, e_us, tag))
                            break

    primary_launch_tid = (
        max(launch_tid_counts.items(), key=lambda kv: kv[1])[0] if launch_tid_counts else None
    )

    # Resolve device_ids for device syncs & stream syncs
    all_devs: set[int | None] = set(trace_all_devs) | {k.device_id for k in raw_kernels}
    resolved_syncs: list[tuple[float, float, int | None]] = []
    resolved_stream_syncs: list[tuple[float, float, int | None, str, str | None]] = []
    if raw_kernels and (raw_sync_entries or raw_stream_sync_entries):
        launches_by_gtid_raw: dict[int, list[tuple[float, int, int]]] = defaultdict(list)
        for gtid, s_ns, cid in runtime_launches:
            dev = corr_to_dev.get(cid)
            if dev is not None:
                launches_by_gtid_raw[gtid].append((float(s_ns), cid, dev))
        launches_by_gtid: dict[int, tuple[list[float], list[int]]] = {}
        for gtid, items in launches_by_gtid_raw.items():
            items.sort(key=lambda x: (x[0], x[1]))
            launches_by_gtid[gtid] = ([x[0] for x in items], [x[2] for x in items])
        switches_by_gtid: dict[int, list[float]] = {
            gtid: [float(x) for x in sorted(ts_list)] for gtid, ts_list in thread_switches.items()
        }
        single_rank_dev = next(iter(all_devs)) if len(all_devs) == 1 else None

        def _resolve_nsys_sync_dev(
            orig_s_ns: int, gtid: int | None, cid: int | None, explicit_dev: int | None
        ) -> int | None:
            dev = explicit_dev
            if dev is None and cid is not None:
                dev = sync_corr_to_dev.get(cid)
                if dev is None:
                    dev = corr_to_dev.get(cid)
            if dev is None and gtid is not None and gtid in launches_by_gtid:
                l_ts_list, l_dev_list = launches_by_gtid[gtid]
                dev = _infer_thread_device(
                    l_ts_list, l_dev_list, switches_by_gtid.get(gtid, []), float(orig_s_ns)
                )
            if dev is None and len(all_devs) == 1:
                dev = single_rank_dev
            return dev

        for orig_s_ns, ts_us, dur_us, gtid, cid, explicit_dev in sorted(
            raw_sync_entries, key=lambda x: (x[1], x[2])
        ):
            resolved_syncs.append((ts_us, dur_us, _resolve_nsys_sync_dev(orig_s_ns, gtid, cid, explicit_dev)))
        for orig_s_ns, ts_us, dur_us, gtid, cid, explicit_dev, api_name in sorted(
            raw_stream_sync_entries, key=lambda x: (x[1], x[2])
        ):
            gtid_str = str(gtid) if gtid is not None else None
            resolved_stream_syncs.append(
                (ts_us, dur_us, _resolve_nsys_sync_dev(orig_s_ns, gtid, cid, explicit_dev), api_name, gtid_str)
            )

    # Associate rsi:comm NVTX PG metadata with comm kernels launched inside those ranges
    kernel_pg_meta: dict[int, dict[str, Any]] = {}
    if nvtx_comm_spans and raw_kernels:
        all_comm_spans = [
            item for slist in nvtx_comm_spans.values() for item in slist
        ]
        for k_spans in nvtx_comm_spans.values():
            k_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        all_comm_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        for k in raw_kernels:
            if not k.is_comm:
                continue
            q_ts = k.host_launch_us if k.host_launch_us is not None else k.start_us
            cands = nvtx_comm_spans.get(k.host_tid) if k.host_tid is not None else None
            if not cands:
                cands = all_comm_spans
            best: tuple[float, dict[str, Any]] | None = None
            for cs, ce, meta in cands:
                if cs > q_ts:
                    break
                if cs <= q_ts <= ce:
                    dur = ce - cs
                    if best is None or dur < best[0]:
                        best = (dur, meta)
            if best is not None:
                kernel_pg_meta[k.kernel_id] = best[1]

    return {
        "path": str(orig_p),
        "sqlite_path": str(sq_p),
        "rank": rank,
        "host": host,
        "empty_window": False,
        "raw_kernels": raw_kernels,
        "phase_ranges": phase_ranges,
        "raw_cpu_ops": raw_cpu_ops,
        "resolved_syncs": resolved_syncs,
        "resolved_stream_syncs": resolved_stream_syncs,
        "primary_launch_tid": primary_launch_tid,
        "kernel_devs": all_devs,
        "kernel_pg_meta": kernel_pg_meta,
        "clock_anchors_ns": clock_anchors_ns,
    }


def load_nsys_sqlite(
    path: str | Path,
    *,
    topology: TopologySpec | None = None,
    rank: int = 0,
    host: str = "localhost",
    window_s: tuple[float, float] | None = None,
    merge_gap_us: float = 50.0,
) -> ExecutionInstance:
    """Load an nsys ``.sqlite`` (or ``.nsys-rep``) into an ExecutionInstance (pure stdlib sqlite3)."""
    parsed = _parse_nsys_sqlite_raw(path, rank_override=rank, host_override=host, window_s=window_s)
    raw_kernels: list[KernelEvent] = parsed["raw_kernels"]
    inst = _build_operation_ir_from_kernels(
        raw_kernels,
        rank=rank,
        host=host,
        topology=topology,
        phase_ranges=parsed["phase_ranges"],
        merge_gap_us=merge_gap_us,
        kernel_pg_meta=parsed["kernel_pg_meta"],
    )
    all_devs: set[int | None] = parsed["kernel_devs"]
    if all_devs:
        inst.metadata["rank_device_ids"] = {rank: _sort_device_ids(all_devs)}
    if raw_kernels:
        t0 = min(k.start_us for k in raw_kernels)
        if parsed["resolved_syncs"]:
            inst.metadata["device_sync_events_us"] = [
                {
                    "rank": rank,
                    "device_id": dev,
                    "start_us": ts - t0,
                    "end_us": (ts + dur) - t0,
                    "dur_us": dur,
                }
                for ts, dur, dev in parsed["resolved_syncs"]
            ]
        if parsed["resolved_stream_syncs"]:
            inst.metadata["stream_sync_events_us"] = [
                {
                    "rank": rank,
                    "device_id": dev,
                    "start_us": ts - t0,
                    "end_us": (ts + dur) - t0,
                    "dur_us": dur,
                    "api": api_name,
                    "host_tid": tkey_str,
                }
                for ts, dur, dev, api_name, tkey_str in parsed["resolved_stream_syncs"]
            ]
        if parsed["raw_cpu_ops"]:
            inst.metadata["cpu_op_spans_by_rank"] = {
                rank: [(s - t0, e - t0, nm, c, tk) for s, e, nm, c, tk in parsed["raw_cpu_ops"]]
            }
        if parsed["primary_launch_tid"] is not None:
            inst.metadata["primary_launch_tid_by_rank"] = {rank: parsed["primary_launch_tid"]}
    inst.metadata["trace_path"] = parsed["path"]
    inst.metadata["sqlite_path"] = parsed["sqlite_path"]
    inst.metadata["source_kind"] = "nsys_sqlite"
    inst.metadata["trace_kind"] = "nsys"
    inst.metadata["rank_trace_paths"] = {rank: parsed["path"]}
    t0_val = float(inst.metadata.get("trace_t0_us", 0.0))
    inst.metadata["rank_ts_offset_us"] = {rank: -t0_val}
    if parsed["phase_ranges"] and raw_kernels:
        inst.metadata["phase_ranges_by_rank"] = {
            rank: [(s - t0_val, e - t0_val, nm) for s, e, nm in parsed["phase_ranges"]]
        }
    if parsed["clock_anchors_ns"]:
        inst.metadata["clock_anchors_ns"] = {rank: parsed["clock_anchors_ns"]}
    if window_s is not None:
        inst.metadata["window_s_applied"] = [float(window_s[0]), float(window_s[1])]
    return inst


def load_nsys_sqlites(
    paths: str | Path | Iterable[str | Path],
    *,
    topology: TopologySpec | None = None,
    window_s: tuple[float, float] | None = None,
    merge_gap_us: float = 50.0,
) -> ExecutionInstance:
    """Load multi-rank nsys ``.sqlite`` / ``.nsys-rep`` traces with optional ``rsi:clock_anchor`` alignment."""
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        if p.is_dir():
            # Prefer .nsys-rep when sibling .sqlite also exists (deduplicate by stem)
            by_stem: dict[str, Path] = {}
            for fp in sorted(p.glob("*.sqlite")):
                if fp.name.startswith(".") or fp.name == "timeline.sqlite":
                    continue
                by_stem[fp.stem] = fp
            for fp in sorted(p.glob("*.nsys-rep")):
                if fp.name.startswith("."):
                    continue
                by_stem[fp.stem] = fp
            file_list = [by_stem[k] for k in sorted(by_stem)]
        else:
            file_list = [p]
    else:
        file_list = [Path(x) for x in paths]

    if not file_list:
        return ExecutionInstance(
            topology=topology or TopologySpec(world_size=1),
            flags={"empty_trace": True, "single_rank_no_rendezvous": True},
            metadata={"source_kind": "nsys_sqlite_multi_rank", "trace_kind": "nsys"},
        )
    if len(file_list) == 1:
        r0 = _infer_rank_from_trace(None, file_list[0])
        return load_nsys_sqlite(
            file_list[0],
            topology=topology,
            rank=r0 if r0 is not None else 0,
            window_s=window_s,
            merge_gap_us=merge_gap_us,
        )

    parsed_list = [_parse_nsys_sqlite_raw(fp, window_s=window_s) for fp in file_list]
    explicit_ranks = [x["rank"] for x in parsed_list if x["rank"] is not None]
    if explicit_ranks and len(explicit_ranks) != len(parsed_list):
        missing = [x["path"] for x in parsed_list if x["rank"] is None]
        raise ValueError(f"Some nsys traces lack filename rank: {missing}")

    seen_ranks: dict[int, str] = {}
    for idx, item in enumerate(parsed_list):
        r = item["rank"] if item["rank"] is not None else idx
        if r in seen_ranks:
            raise ValueError(f"Duplicate rank {r} across nsys traces: {seen_ranks[r]!r} and {item['path']!r}")
        seen_ranks[r] = item["path"]
        item["rank"] = r
        for k in item["raw_kernels"]:
            k.rank = r

    parsed_list.sort(key=lambda x: int(x["rank"]))
    ranks = [int(x["rank"]) for x in parsed_list]
    hosts = {int(x["rank"]): str(x["host"]) for x in parsed_list}
    world_size = max(len(ranks), max(ranks) + 1)
    topo = topology or TopologySpec(world_size=world_size, dp=world_size, rank_to_host=hosts)

    all_have_anchor = all(bool(x["clock_anchors_ns"]) for x in parsed_list)
    if all_have_anchor:
        # Exact int64 wall-clock offset: wall_ns(t_local) = t_local + (wall_anc - local_anc)
        offsets_ns = {int(x["rank"]): int(x["clock_anchors_ns"][0][1]) - int(x["clock_anchors_ns"][0][0]) for x in parsed_list}
        min_off_ns = min(offsets_ns.values())
        clock_alignment_mode = "rsi_clock_anchor"
        for item in parsed_list:
            r = int(item["rank"])
            shift_us = (offsets_ns[r] - min_off_ns) / 1000.0
            item["clock_shift_us"] = shift_us
            if shift_us != 0.0:
                for k in item["raw_kernels"]:
                    k.start_us += shift_us
                    k.end_us += shift_us
                    if k.host_launch_us is not None:
                        k.host_launch_us += shift_us
                item["phase_ranges"] = [(s + shift_us, e + shift_us, nm) for s, e, nm in item["phase_ranges"]]
                item["resolved_syncs"] = [(ts + shift_us, dur, dev) for ts, dur, dev in item["resolved_syncs"]]
                item["resolved_stream_syncs"] = [
                    (ts + shift_us, dur, dev, api_name, tkey_str)
                    for ts, dur, dev, api_name, tkey_str in item["resolved_stream_syncs"]
                ]
                item["raw_cpu_ops"] = [
                    (s + shift_us, e + shift_us, nm, c, tk) for s, e, nm, c, tk in item["raw_cpu_ops"]
                ]
        all_starts = [k.start_us for item in parsed_list for k in item["raw_kernels"]]
        global_t0: float | None = min(all_starts) if all_starts else 0.0
    else:
        clock_alignment_mode = "unaligned"
        global_t0 = None

    units: list[PipelineUnit] = []
    nodes: dict[str, OpNode] = {}
    edges: list[Edge] = []
    collectives: dict[str, list[str]] = {}
    all_kernels: list[KernelEvent] = []
    rank_device_ids: dict[int, list[int | None]] = {}
    all_syncs: list[dict[str, Any]] = []
    all_stream_syncs: list[dict[str, Any]] = []
    cpu_op_spans_by_rank: dict[int, list[tuple[float, float, str, str, str | None]]] = {}
    primary_launch_tid_by_rank: dict[int, str] = {}
    per_rank_comm_by_op: dict[int, dict[str, list[OpNode]]] = {r: defaultdict(list) for r in ranks}
    rank_trace_paths: dict[int, str] = {}
    rank_ts_offset_us: dict[int, float] = {}
    phase_ranges_by_rank: dict[int, list[tuple[float, float, str]]] = {}

    for item in parsed_list:
        r = int(item["rank"])
        raw_kernels = item["raw_kernels"]
        if not raw_kernels:
            continue
        t0_r = global_t0 if global_t0 is not None else min(k.start_us for k in raw_kernels)
        rank_trace_paths[r] = str(item["path"])
        rank_ts_offset_us[r] = float(item.get("clock_shift_us", 0.0)) - float(t0_r)
        if item["phase_ranges"]:
            phase_ranges_by_rank[r] = [(s - t0_r, e - t0_r, nm) for s, e, nm in item["phase_ranges"]]
        sub = _build_operation_ir_from_kernels(
            raw_kernels,
            rank=r,
            host=hosts[r],
            topology=topo,
            phase_ranges=item["phase_ranges"],
            merge_gap_us=merge_gap_us,
            merge_comm=False,
            t0_override=t0_r,
            kernel_id_offset=len(all_kernels),
            kernel_pg_meta=item["kernel_pg_meta"],
        )
        units.extend(sub.units)
        nodes.update(sub.nodes)
        edges.extend(sub.edges)
        all_kernels.extend(sub.kernels)
        if item["kernel_devs"]:
            rank_device_ids[r] = _sort_device_ids(item["kernel_devs"])
        for ts, dur, dev in item["resolved_syncs"]:
            all_syncs.append({"rank": r, "device_id": dev, "start_us": ts - t0_r, "end_us": (ts + dur) - t0_r, "dur_us": dur})
        for ts, dur, dev, api_name, tkey_str in item["resolved_stream_syncs"]:
            all_stream_syncs.append(
                {
                    "rank": r,
                    "device_id": dev,
                    "start_us": ts - t0_r,
                    "end_us": (ts + dur) - t0_r,
                    "dur_us": dur,
                    "api": api_name,
                    "host_tid": tkey_str,
                }
            )
        if item["raw_cpu_ops"]:
            cpu_op_spans_by_rank[r] = [(s - t0_r, e - t0_r, nm, c, tk) for s, e, nm, c, tk in item["raw_cpu_ops"]]
        if item["primary_launch_tid"] is not None:
            primary_launch_tid_by_rank[r] = item["primary_launch_tid"]
        comm_nodes = sorted(
            (n for n in sub.nodes.values() if n.comm_semantics.carries_comm()),
            key=lambda n: (n.start_us or 0.0, n.kernel_ids[0] if n.kernel_ids else 0),
        )
        for cn in comm_nodes:
            nccl_op = str(cn.meta.get("nccl_op", "OtherComm"))
            per_rank_comm_by_op[r][nccl_op].append(cn)

    flags: dict[str, Any] = {}
    unmatched_collective_ops: dict[str, dict[int, int]] = {}
    incomplete_pg_groups: dict[str, dict[str, Any]] = {}
    matched_collective_counts: dict[str, int] = {}
    pg_matching_mode = "none"

    def _keep_local(cn_list: Iterable[OpNode]) -> None:
        for cn in cn_list:
            if cn.collective_id is not None:
                collectives[cn.collective_id] = [cn.node_id]

    if clock_alignment_mode == "rsi_clock_anchor" and len(ranks) > 1:
        has_any_pg = any(
            cn.meta.get("pg_ranks") is not None
            for r in ranks
            for op_nodes in per_rank_comm_by_op[r].values()
            for cn in op_nodes
        )
        if has_any_pg:
            pg_matching_mode = "process_group"
            loaded_ranks_set = set(ranks)
            pg_buckets: dict[tuple[tuple[int, ...], str, str], dict[int, list[OpNode]]] = defaultdict(lambda: defaultdict(list))
            unannotated_by_op: dict[str, dict[int, list[OpNode]]] = defaultdict(lambda: defaultdict(list))
            for r in ranks:
                for nccl_op, op_nodes in per_rank_comm_by_op[r].items():
                    for cn in op_nodes:
                        raw_pgr = cn.meta.get("pg_ranks")
                        if raw_pgr:
                            pg_buckets[(tuple(int(x) for x in raw_pgr), str(cn.meta.get("pg_domain") or ""), nccl_op)][r].append(cn)
                        else:
                            unannotated_by_op[nccl_op][r].append(cn)
            for nccl_op, by_r in sorted(unannotated_by_op.items()):
                unmatched_collective_ops[f"unannotated:{nccl_op}"] = {r: len(by_r.get(r, ())) for r in ranks}
                for cn_list in by_r.values():
                    _keep_local(cn_list)
            for (pgr_t, pg_dom, nccl_op), by_r in sorted(pg_buckets.items()):
                ranks_str = ",".join(str(x) for x in pgr_t)
                pg_label = f"{pg_dom}[{ranks_str}]" if pg_dom else f"pg[{ranks_str}]"
                bucket_key = f"{pg_label}:{nccl_op}"
                if len(pgr_t) <= 1:
                    for cn_list in by_r.values():
                        _keep_local(cn_list)
                    continue
                member_set = set(pgr_t)
                if not member_set.issubset(loaded_ranks_set):
                    incomplete_pg_groups[pg_label] = {
                        "expected_ranks": list(pgr_t),
                        "missing_ranks": sorted(member_set - loaded_ranks_set),
                    }
                    for cn_list in by_r.values():
                        _keep_local(cn_list)
                    continue
                stray_ranks = [r for r in by_r if r not in member_set]
                counts = {r: len(by_r.get(r, ())) for r in pgr_t}
                unique_counts = set(counts.values())
                if not stray_ranks and len(unique_counts) == 1 and next(iter(unique_counts)) > 0:
                    n_calls = next(iter(unique_counts))
                    matched_collective_counts[bucket_key] = n_calls
                    for seq_idx in range(n_calls):
                        cid = f"nccl:{pg_label}:{nccl_op}:{seq_idx}"
                        member_ids: list[str] = []
                        for r in pgr_t:
                            cn = by_r[r][seq_idx]
                            cn.collective_id = cid
                            cn.comm_semantics = CommSemantics.STANDALONE_BARRIER
                            cn.comm_scope = pg_dom or pg_label
                            cn.op = f"nccl:{nccl_op}"
                            cn.layer = seq_idx
                            cn.meta["collective_seq"] = seq_idx
                            member_ids.append(cn.node_id)
                        collectives[cid] = member_ids
                else:
                    for sr in stray_ranks:
                        counts[sr] = len(by_r[sr])
                    unmatched_collective_ops[bucket_key] = counts
                    for cn_list in by_r.values():
                        _keep_local(cn_list)
        else:
            pg_matching_mode = "world_fallback"
            all_ops = sorted({op for r in ranks for op in per_rank_comm_by_op[r]})
            for nccl_op in all_ops:
                counts = {r: len(per_rank_comm_by_op[r].get(nccl_op, [])) for r in ranks}
                unique_counts = set(counts.values())
                if len(unique_counts) == 1 and next(iter(unique_counts)) > 0:
                    n_calls = next(iter(unique_counts))
                    matched_collective_counts[nccl_op] = n_calls
                    for seq_idx in range(n_calls):
                        cid = f"nccl:{nccl_op}:{seq_idx}"
                        member_ids = []
                        for r in ranks:
                            cn = per_rank_comm_by_op[r][nccl_op][seq_idx]
                            cn.collective_id = cid
                            cn.comm_semantics = CommSemantics.STANDALONE_BARRIER
                            cn.comm_scope = "world"
                            cn.op = f"nccl:{nccl_op}"
                            cn.layer = seq_idx
                            cn.meta["collective_seq"] = seq_idx
                            member_ids.append(cn.node_id)
                        collectives[cid] = member_ids
                else:
                    unmatched_collective_ops[nccl_op] = counts
                    for r in ranks:
                        _keep_local(per_rank_comm_by_op[r].get(nccl_op, []))
        if incomplete_pg_groups:
            flags["partial_collective_matching"] = True
            flags["incomplete_pg_groups"] = incomplete_pg_groups
        if unmatched_collective_ops:
            flags["partial_collective_matching"] = True
            flags["unmatched_collective_ops"] = unmatched_collective_ops
    else:
        if len(ranks) > 1:
            flags["clock_unaligned_no_rendezvous"] = True
        for r in ranks:
            for op_nodes in per_rank_comm_by_op[r].values():
                _keep_local(op_nodes)

    if not all_kernels:
        flags["empty_trace"] = True

    inst = ExecutionInstance(
        topology=topo,
        units=units,
        nodes=nodes,
        edges=edges,
        collectives=collectives,
        kernels=all_kernels,
        flags=flags,
        metadata={
            "source_kind": "nsys_sqlite_multi_rank",
            "trace_kind": "nsys",
            "trace_paths": [str(x["path"]) for x in parsed_list],
            "rank_trace_paths": rank_trace_paths,
            "rank_ts_offset_us": rank_ts_offset_us,
            "clock_alignment_mode": clock_alignment_mode,
            "pg_matching_mode": pg_matching_mode,
            "matched_collective_counts": matched_collective_counts,
            "rank_device_ids": rank_device_ids,
            "device_sync_events_us": all_syncs,
            "stream_sync_events_us": all_stream_syncs,
            "cpu_op_spans_by_rank": cpu_op_spans_by_rank,
            "phase_ranges_by_rank": phase_ranges_by_rank,
            "primary_launch_tid_by_rank": primary_launch_tid_by_rank,
        },
    )
    if window_s is not None:
        inst.metadata["window_s_applied"] = [float(window_s[0]), float(window_s[1])]
    split_collective_rendezvous(inst)
    inst.compute_ready_and_gaps()
    return inst


def _is_raw_chrome_file(p: Path) -> bool:
    nm = p.name
    if nm.startswith(".") or nm == "run_meta.json":
        return False
    if nm.endswith(".mgraph.json") or nm.endswith(".rsi-analysis.json"):
        return False
    if ".mgraph-overlay" in nm:
        return False
    return nm.endswith(".json") or nm.endswith(".json.gz")


def load_auto(
    path: str | Path,
    *,
    topology: TopologySpec | None = None,
    window_s: tuple[float, float] | None = None,
    merge_gap_us: float = 50.0,
) -> ExecutionInstance:
    """Auto-detect trace format (`.nsys-rep`, `.sqlite`, Chrome `.json[.gz]`, `.jsonl`, or multi-rank dir)."""
    p = Path(path)
    if p.is_dir():
        jsonls = sorted(f for f in p.glob("*.jsonl") if not f.name.startswith("."))
        if jsonls:
            return load_event_tracker_jsonl(jsonls, topology=topology)
        nsys_reps = sorted(f for f in p.glob("*.nsys-rep") if not f.name.startswith("."))
        sqlites = sorted(
            f for f in p.glob("*.sqlite") if not f.name.startswith(".") and f.name != "timeline.sqlite"
        )
        if nsys_reps or sqlites:
            return load_nsys_sqlites(p, topology=topology, window_s=window_s, merge_gap_us=merge_gap_us)
        chromes = sorted(f for f in p.iterdir() if f.is_file() and _is_raw_chrome_file(f))
        if chromes:
            return load_chrome_traces(chromes, topology=topology, merge_gap_us=merge_gap_us)
        raise FileNotFoundError(f"No supported trace files found in directory: {p}")

    if p.suffix == ".nsys-rep" or p.suffix == ".sqlite":
        r0 = _infer_rank_from_trace(None, p)
        return load_nsys_sqlite(
            p,
            topology=topology,
            rank=r0 if r0 is not None else 0,
            window_s=window_s,
            merge_gap_us=merge_gap_us,
        )
    if p.suffix == ".jsonl":
        return load_event_tracker_jsonl(p, topology=topology)
    if _is_raw_chrome_file(p):
        r0 = _infer_rank_from_trace(None, p)
        return load_chrome_trace(
            p,
            topology=topology,
            rank=r0 if r0 is not None else 0,
            merge_gap_us=merge_gap_us,
        )
    raise ValueError(f"Unsupported trace file format: {p}")


# ---------- Loader 3: MGraph EventTracker JSONL (single-rank or multi-rank) ----------

def load_event_tracker_jsonl(
    paths: str | Path | Iterable[str | Path],
    *,
    compiled: CompiledGraph | None = None,
    topology: TopologySpec | None = None,
    step: int | None = None,
    kappa_bounds: tuple[float, float] = (0.95, 1.05),
) -> ExecutionInstance:
    """Bind EventTracker JSONL records onto an ExecutionInstance with shared-clock calibration."""
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        file_list = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    else:
        file_list = [Path(x) for x in paths]

    anchors: dict[int, dict[str, float]] = {}
    records: list[dict[str, Any]] = []
    hosts: dict[int, str] = {}
    topo_meta: dict[str, Any] = {}
    seen_steps: set[int] = set()

    for fp in file_list:
        with open(fp, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rtype = rec.get("type")
                rec_step = rec.get("step")
                if rec_step is not None:
                    seen_steps.add(int(rec_step))
                if step is not None and rec_step is not None and int(rec_step) != step:
                    continue
                if rtype == "step_anchor":
                    r = int(rec["rank"])
                    anchors[r] = {
                        "h_start_us": float(rec["h_start_us"]),
                        "h_end_us": float(rec["h_end_us"]),
                        "t_end_us": float(rec["t_end_us"]),
                    }
                    if "host" in rec:
                        hosts[r] = str(rec["host"])
                    if "topology" in rec and not topo_meta:
                        topo_meta = dict(rec["topology"])
                elif rtype == "op":
                    records.append(rec)

    if step is None and len(seen_steps) > 1:
        # Filter to the latest step deterministically.
        latest = max(seen_steps)
        return load_event_tracker_jsonl(
            file_list,
            compiled=compiled,
            topology=topology,
            step=latest,
            kappa_bounds=kappa_bounds,
        )

    cal, invalid_ranks = calibrate_shared_clock(anchors, kappa_bounds=kappa_bounds)
    invalid_set = set(invalid_ranks)

    if compiled is not None:
        inst = compiled.materialize()
        topo = compiled.topology
    else:
        ranks_seen = sorted({int(r["rank"]) for r in records} | set(anchors.keys()))
        if topology is not None:
            topo = topology
        elif topo_meta:
            topo = TopologySpec(
                world_size=int(topo_meta.get("world_size", max(len(ranks_seen), 1))),
                tp=int(topo_meta.get("tp", 1)),
                cp=int(topo_meta.get("cp", 1)),
                pp=int(topo_meta.get("pp", 1)),
                ep=int(topo_meta.get("ep", 1)),
                etp=int(topo_meta.get("etp", 1)),
                dp=int(topo_meta.get("dp", max(len(ranks_seen), 1))),
                num_microbatches=int(topo_meta.get("num_microbatches", 1)),
                num_layers=int(topo_meta.get("num_layers", 1)),
                rank_to_host=hosts,
            )
        else:
            ws = max(len(ranks_seen), 1)
            topo = TopologySpec(world_size=ws, dp=ws, rank_to_host=hosts)
        inst = ExecutionInstance(topology=topo)

    # Bind records by semantic identity onto compiled nodes, or create dynamic nodes if uncompiled.
    sem_index: dict[tuple[int, int, int, int, str], str] = {
        (n.rank, n.microbatch, n.chunk, n.layer, n.op): nid for nid, n in inst.nodes.items()
    }
    unmatched: list[dict[str, Any]] = []
    last_on_rank_stream: dict[tuple[int, str], str] = {}
    last_on_rank_layer: dict[tuple[int, int, int, int], str] = {}
    collectives_dyn: dict[str, list[str]] = defaultdict(list)

    for idx, rec in enumerate(records):
        r = int(rec["rank"])
        if r in invalid_set:
            continue
        shift, kappa = cal.get(r, (0.0, 1.0))
        s_us = apply_shared_clock(float(rec["start_local_us"]), shift, kappa)
        e_us = apply_shared_clock(float(rec["end_local_us"]), shift, kappa)
        dur_us = max(0.0, e_us - s_us)

        mb = int(rec.get("microbatch", 0))
        chunk = int(rec.get("chunk", 0))
        layer = int(rec.get("layer", 0))
        op = str(rec["op"])
        key = (r, mb, chunk, layer, op)

        if compiled is not None:
            nid = sem_index.get(key)
            if nid is None:
                unmatched.append(rec)
                continue
            node = inst.nodes[nid]
            node.start_us = s_us
            node.end_us = e_us
            node.duration_us = dur_us
            if "workload" in rec and rec["workload"] is not None:
                node.workload = float(rec["workload"])
            if "gpu_clock_mhz" in rec and rec["gpu_clock_mhz"] is not None:
                node.gpu_clock_mhz = float(rec["gpu_clock_mhz"])
        else:
            stream = str(rec.get("stream", "compute"))
            kind = str(rec.get("kind", op))
            sem = CommSemantics(rec.get("comm_semantics", CommSemantics.LOCAL_COMPUTE.value))
            scope = rec.get("comm_scope")
            nid = f"r{r}:mb{mb}:c{chunk}:l{layer}:{op}:{idx}"
            cid = rec.get("collective_id")
            if cid is None and sem.carries_comm() and scope:
                peers = topo.parallel_group(r, str(scope)) if r < topo.world_size else (r,)
                cid = f"{scope}:{peers[0]}-{peers[-1]}:mb{mb}:c{chunk}:l{layer}:{op}"
            node = OpNode(
                node_id=nid,
                rank=r,
                host=hosts.get(r, topo.host_of(r)),
                pp_stage=topo.rank_coords(r)["pp"] if r < topo.world_size else 0,
                microbatch=mb,
                chunk=chunk,
                layer=layer,
                op=op,
                kind=kind,
                stream=stream,
                unit_id=str(rec.get("unit_id", f"r{r}:mb{mb}")),
                comm_semantics=sem,
                comm_scope=scope,
                collective_id=cid,
                start_us=s_us,
                end_us=e_us,
                duration_us=dur_us,
                workload=float(rec["workload"]) if rec.get("workload") is not None else None,
                gpu_clock_mhz=float(rec["gpu_clock_mhz"]) if rec.get("gpu_clock_mhz") is not None else None,
            )
            inst.nodes[nid] = node
            if cid is not None:
                collectives_dyn[cid].append(nid)
            prev = last_on_rank_stream.get((r, stream))
            if prev is not None:
                inst.edges.append(Edge(src=prev, dst=nid, kind=EdgeKind.STREAM_ORDER))
            prev_layer = last_on_rank_layer.get((r, mb, chunk, layer))
            if prev_layer is not None and prev_layer != prev:
                pnode = inst.nodes[prev_layer]
                if pnode.end_us is not None and pnode.end_us <= s_us + 100.0:
                    inst.edges.append(Edge(src=prev_layer, dst=nid, kind=EdgeKind.DATAFLOW))
            last_on_rank_stream[(r, stream)] = nid
            last_on_rank_layer[(r, mb, chunk, layer)] = nid

    if compiled is None and collectives_dyn:
        inst.collectives.update(collectives_dyn)

    unresolved = [nid for nid, n in inst.nodes.items() if not n.is_valid]
    inst.unresolved_nodes = sorted(unresolved)
    if unresolved:
        inst.flags["partial_binding"] = True
    if invalid_ranks:
        inst.flags["invalid_clock_ranks"] = invalid_ranks
    if unmatched:
        inst.flags["unmatched_record_count"] = len(unmatched)

    # Update PipelineUnit intervals from bound ops.
    for u in inst.units:
        bound_ops = [inst.nodes[oid] for oid in u.op_ids if oid in inst.nodes and inst.nodes[oid].is_valid]
        if bound_ops:
            u.start_us = min(o.start_us for o in bound_ops)  # type: ignore[type-var]
            u.end_us = max(o.end_us for o in bound_ops)  # type: ignore[type-var]

    split_collective_rendezvous(inst)
    inst.compute_ready_and_gaps()
    inst.metadata["source_kind"] = "event_tracker_jsonl"
    inst.metadata["trace_kind"] = "mgraph_tracker"
    inst.metadata["clock_calibration"] = {r: {"shift_us": sh, "kappa": kp} for r, (sh, kp) in cal.items()}
    return inst
