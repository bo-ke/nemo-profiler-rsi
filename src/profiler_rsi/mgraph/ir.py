"""MGraph multi-level execution dependency IR (arXiv:2612.11421v1, Section 2.1).

Pure Python stdlib data structures for:
- ``TopologySpec`` & ``OpSpec`` (declarative static specification)
- ``PipelineIR`` (scheduling units: warm-up / steady / cool-down)
- ``OperationIR`` (typed dependency graph with collective rendezvous groups)
- ``KernelIR`` (low-level GPU kernels, memcpy, memset + host launch timestamps)
- ``CompiledGraph`` (pattern-reused per-PP-stage structure)
- ``ExecutionInstance`` (immutable-by-convention bound step snapshot)
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable


class CommSemantics(str, Enum):
    """Four communication-interval semantics from MGraph Section 2.1.2."""

    LOCAL_COMPUTE = "local_compute"
    COMPOSITE_COMM = "composite_comm"
    STANDALONE_LOCAL = "standalone_local"
    STANDALONE_BARRIER = "standalone_barrier"

    def carries_comm(self) -> bool:
        return self is not CommSemantics.LOCAL_COMPUTE

    def is_standalone_collective(self) -> bool:
        return self in (CommSemantics.STANDALONE_LOCAL, CommSemantics.STANDALONE_BARRIER)


class EdgeKind(str, Enum):
    """Typed directed dependency edges (Section 2.1.2), ordered by priority."""

    DATAFLOW = "dataflow"
    CROSS_STREAM_WAIT = "cross_stream_wait"
    CROSS_RANK_TRANSFER = "cross_rank_transfer"
    STREAM_ORDER = "stream_order"


_EDGE_PRIORITY = {
    EdgeKind.DATAFLOW: 3,
    EdgeKind.CROSS_STREAM_WAIT: 2,
    EdgeKind.CROSS_RANK_TRANSFER: 2,
    EdgeKind.STREAM_ORDER: 1,
}


@dataclass(frozen=True)
class TopologySpec:
    """Static parallelism and pipeline schedule specification (Section 2.1.3)."""

    world_size: int = 1
    tp: int = 1
    cp: int = 1
    pp: int = 1
    ep: int = 1
    etp: int = 1
    dp: int = 1
    num_microbatches: int = 1
    num_layers: int = 1
    vpp: int = 1
    schedule: str = "1f1b"
    rank_to_host: dict[int, str] = field(default_factory=dict)

    def validate(self) -> None:
        for name in ("world_size", "tp", "cp", "pp", "ep", "etp", "dp", "num_microbatches", "num_layers", "vpp"):
            val = getattr(self, name)
            if val < 1:
                raise ValueError(f"TopologySpec.{name} must be >= 1, got {val}")
        expected = self.tp * self.cp * self.pp * self.dp
        if expected != self.world_size:
            raise ValueError(
                f"Invalid topology: tp({self.tp})*cp({self.cp})*pp({self.pp})*dp({self.dp})="
                f"{expected} != world_size({self.world_size})"
            )
        if self.num_layers % (self.pp * self.vpp) != 0:
            raise ValueError(
                f"num_layers({self.num_layers}) must be divisible by pp*vpp({self.pp * self.vpp})"
            )
        if self.world_size % (self.pp * self.ep * self.etp) != 0:
            raise ValueError(
                f"world_size({self.world_size}) must be divisible by pp*ep*etp({self.pp * self.ep * self.etp})"
            )

    def rank_coords(self, rank: int) -> dict[str, int]:
        """Map global rank -> (tp, cp, dp, pp, ep) coordinates in Megatron order (tp-cp-dp-pp)."""
        tp_rank = rank % self.tp
        rem = rank // self.tp
        cp_rank = rem % self.cp
        rem //= self.cp
        dp_rank = rem % self.dp
        pp_rank = rem // self.dp
        # Expert-parallel rank within the same PP stage.
        stage_local = rank % (self.tp * self.cp * self.dp)
        etp_rank = stage_local % self.etp
        ep_rank = (stage_local // self.etp) % self.ep
        edp_rank = stage_local // (self.etp * self.ep)
        return {
            "tp": tp_rank,
            "cp": cp_rank,
            "dp": dp_rank,
            "pp": pp_rank,
            "ep": ep_rank,
            "etp": etp_rank,
            "edp": edp_rank,
        }

    def host_of(self, rank: int) -> str:
        return self.rank_to_host.get(rank, f"host-{rank // 8}")

    def parallel_group(self, rank: int, scope: str) -> tuple[int, ...]:
        """Return sorted ranks participating in ``scope`` collective with ``rank``."""
        c0 = self.rank_coords(rank)
        peers = []
        for r in range(self.world_size):
            c = self.rank_coords(r)
            if scope == "tp":
                same = (c["pp"], c["dp"], c["cp"]) == (c0["pp"], c0["dp"], c0["cp"])
            elif scope == "cp":
                same = (c["pp"], c["dp"], c["tp"]) == (c0["pp"], c0["dp"], c0["tp"])
            elif scope == "dp":
                same = (c["pp"], c["cp"], c["tp"]) == (c0["pp"], c0["cp"], c0["tp"])
            elif scope == "dp_cp":
                same = (c["pp"], c["tp"]) == (c0["pp"], c0["tp"])
            elif scope == "ep":
                same = (c["pp"], c["edp"], c["etp"]) == (c0["pp"], c0["edp"], c0["etp"])
            elif scope == "pp":
                same = (c["dp"], c["cp"], c["tp"]) == (c0["dp"], c0["cp"], c0["tp"])
            elif scope == "world":
                same = True
            else:
                same = r == rank
            if same:
                peers.append(r)
        return tuple(peers)


@dataclass(frozen=True)
class OpSpec:
    """Declarative operation specification for OperationIR lowering (Section 2.1.3)."""

    name: str
    kind: str
    stream: str = "compute"
    pass_dir: str = "fwd"  # "fwd" | "bwd" | "step"
    comm_semantics: CommSemantics = CommSemantics.LOCAL_COMPUTE
    comm_scope: str | None = None
    deps: tuple[str, ...] = ()  # predecessor op names within same layer/unit


@dataclass
class PipelineUnit:
    """PipelineIR scheduling unit (Section 2.1.1 / Algorithm 1)."""

    unit_id: str
    rank: int
    pp_stage: int
    microbatch: int
    chunk: int = 0
    phase: str = "steady"  # "warm" | "steady" | "cool"
    kind: str = "fwd"  # "fwd" | "bwd" | "fb" | "step"
    start_us: float | None = None
    end_us: float | None = None
    op_ids: list[str] = field(default_factory=list)

    @property
    def duration_us(self) -> float | None:
        if self.start_us is None or self.end_us is None:
            return None
        return max(0.0, self.end_us - self.start_us)


@dataclass
class OpNode:
    """OperationIR node carrying semantic identity, timings, and multi-layer bindings."""

    node_id: str
    rank: int
    host: str
    pp_stage: int
    microbatch: int
    chunk: int
    layer: int
    op: str
    kind: str
    stream: str = "compute"
    unit_id: str = ""
    comm_semantics: CommSemantics = CommSemantics.LOCAL_COMPUTE
    comm_scope: str | None = None
    collective_id: str | None = None

    # Shared-clock timings (microseconds)
    start_us: float | None = None
    end_us: float | None = None
    duration_us: float | None = None
    ready_us: float | None = None
    start_gap_us: float | None = None

    # Collective rendezvous split (Eq. 1)
    rendezvous_us: float | None = None
    barrier_wait_us: float | None = None
    comm_body_us: float | None = None

    # Workload / hardware / kernel layer attachments (Section 2.2.2)
    workload: float | None = None
    gpu_clock_mhz: float | None = None
    kernel_ids: list[int] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def semantic_id(self) -> tuple[int, int, int, str]:
        return (self.microbatch, self.chunk, self.layer, self.op)

    @property
    def is_valid(self) -> bool:
        return self.start_us is not None and self.end_us is not None and self.duration_us is not None

    def copy(self) -> "OpNode":
        return OpNode(
            node_id=self.node_id,
            rank=self.rank,
            host=self.host,
            pp_stage=self.pp_stage,
            microbatch=self.microbatch,
            chunk=self.chunk,
            layer=self.layer,
            op=self.op,
            kind=self.kind,
            stream=self.stream,
            unit_id=self.unit_id,
            comm_semantics=self.comm_semantics,
            comm_scope=self.comm_scope,
            collective_id=self.collective_id,
            start_us=self.start_us,
            end_us=self.end_us,
            duration_us=self.duration_us,
            ready_us=self.ready_us,
            start_gap_us=self.start_gap_us,
            rendezvous_us=self.rendezvous_us,
            barrier_wait_us=self.barrier_wait_us,
            comm_body_us=self.comm_body_us,
            workload=self.workload,
            gpu_clock_mhz=self.gpu_clock_mhz,
            kernel_ids=list(self.kernel_ids),
            meta=dict(self.meta),
        )


@dataclass(frozen=True)
class Edge:
    """Directed edge in OperationIR."""

    src: str
    dst: str
    kind: EdgeKind = EdgeKind.DATAFLOW


@dataclass
class KernelEvent:
    """KernelIR low-level GPU activity with host launch correlation (Section 2.1.1 / 2.2.2)."""

    kernel_id: int
    rank: int
    name: str
    category: str
    stream: str
    start_us: float
    end_us: float
    duration_us: float
    correlation_id: int | None = None
    host_launch_us: float | None = None
    host_dur_us: float | None = None
    op_node_id: str | None = None
    is_comm: bool = False
    is_memcpy: bool = False
    memcpy_dir: str | None = None  # "HtoD" | "DtoH" | "DtoD" | None
    callstack: str | None = None
    device_id: int | None = None
    host_tid: str | None = None


@dataclass(frozen=True)
class RankPattern:
    """Reusable per-PP-stage operation structure shared by symmetric replicas (Section 2.1.3)."""

    pp_stage: int
    unit_templates: tuple[dict[str, Any], ...]
    op_templates: tuple[dict[str, Any], ...]
    intra_edges: tuple[tuple[str, str, EdgeKind], ...]


@dataclass
class CompiledGraph:
    """All-rank compiled static topology with replica pattern reuse."""

    topology: TopologySpec
    patterns: dict[int, RankPattern]  # pp_stage -> RankPattern
    rank_to_pattern: dict[int, int]  # rank -> pp_stage

    def pattern_stats(self) -> dict[str, int]:
        nodes_per_pattern = sum(len(p.op_templates) for p in self.patterns.values())
        total_logical_nodes = sum(len(self.patterns[s].op_templates) for s in self.rank_to_pattern.values())
        return {
            "num_ranks": len(self.rank_to_pattern),
            "num_patterns": len(self.patterns),
            "pattern_template_nodes": nodes_per_pattern,
            "logical_all_rank_nodes": total_logical_nodes,
        }

    def materialize(self, ranks: Iterable[int] | None = None) -> "ExecutionInstance":
        """Materialize an ExecutionInstance for the requested ranks (or all ranks)."""
        topo = self.topology
        selected = sorted(set(range(topo.world_size) if ranks is None else ranks))
        nodes: dict[str, OpNode] = {}
        units: list[PipelineUnit] = []
        edge_map: dict[tuple[str, str], EdgeKind] = {}
        collectives: dict[str, list[str]] = defaultdict(list)

        def _add_edge(u: str, v: str, kind: EdgeKind) -> None:
            if u == v:
                return
            cur = edge_map.get((u, v))
            if cur is None or _EDGE_PRIORITY[kind] > _EDGE_PRIORITY[cur]:
                edge_map[(u, v)] = kind

        for r in selected:
            stage = self.rank_to_pattern[r]
            pat = self.patterns[stage]
            host = topo.host_of(r)
            for ut in pat.unit_templates:
                uid = f"r{r}:{ut['local_unit_id']}"
                units.append(
                    PipelineUnit(
                        unit_id=uid,
                        rank=r,
                        pp_stage=stage,
                        microbatch=ut["microbatch"],
                        chunk=ut["chunk"],
                        phase=ut["phase"],
                        kind=ut["kind"],
                        op_ids=[f"r{r}:{lid}" for lid in ut["local_op_ids"]],
                    )
                )
            for ot in pat.op_templates:
                nid = f"r{r}:{ot['local_id']}"
                cid = None
                if ot["comm_scope"] and ot["comm_semantics"].carries_comm():
                    peers = topo.parallel_group(r, ot["comm_scope"])
                    cid = f"{ot['comm_scope']}:{peers[0]}-{peers[-1]}:mb{ot['microbatch']}:c{ot['chunk']}:l{ot['layer']}:{ot['op']}"
                    collectives[cid].append(nid)
                nodes[nid] = OpNode(
                    node_id=nid,
                    rank=r,
                    host=host,
                    pp_stage=stage,
                    microbatch=ot["microbatch"],
                    chunk=ot["chunk"],
                    layer=ot["layer"],
                    op=ot["op"],
                    kind=ot["kind"],
                    stream=ot["stream"],
                    unit_id=f"r{r}:{ot['local_unit_id']}",
                    comm_semantics=ot["comm_semantics"],
                    comm_scope=ot["comm_scope"],
                    collective_id=cid,
                )
            for src_l, dst_l, ek in pat.intra_edges:
                _add_edge(f"r{r}:{src_l}", f"r{r}:{dst_l}", ek)

        # Cross-rank PP transfer edges (stage s -> s+1 for fwd, s+1 -> s for bwd).
        if topo.pp > 1:
            selected_set = set(selected)
            unit_bounds: dict[tuple[int, str, int, int], tuple[str, str]] = {}
            for stage, pat in self.patterns.items():
                for ut in pat.unit_templates:
                    lops = ut.get("local_op_ids") or ()
                    if lops:
                        unit_bounds[(stage, ut["kind"], ut["microbatch"], ut["chunk"])] = (lops[0], lops[-1])
            for r in selected:
                c = topo.rank_coords(r)
                s = c["pp"]
                pp_peers = topo.parallel_group(r, "pp")
                stage_to_rank = {topo.rank_coords(p)["pp"]: p for p in pp_peers}
                if s + 1 in stage_to_rank and stage_to_rank[s + 1] in selected_set:
                    nxt = stage_to_rank[s + 1]
                    for mb in range(topo.num_microbatches):
                        fwd_s = unit_bounds.get((s, "fwd", mb, 0))
                        fwd_n = unit_bounds.get((s + 1, "fwd", mb, 0))
                        src_id = f"r{r}:{fwd_s[1]}" if fwd_s else f"r{r}:mb{mb}:c0:fwd_end"
                        dst_id = f"r{nxt}:{fwd_n[0]}" if fwd_n else f"r{nxt}:mb{mb}:c0:fwd_start"
                        if src_id in nodes and dst_id in nodes:
                            _add_edge(src_id, dst_id, EdgeKind.CROSS_RANK_TRANSFER)
                        bwd_n = unit_bounds.get((s + 1, "bwd", mb, 0))
                        bwd_s = unit_bounds.get((s, "bwd", mb, 0))
                        b_src = f"r{nxt}:{bwd_n[1]}" if bwd_n else f"r{nxt}:mb{mb}:c0:bwd_end"
                        b_dst = f"r{r}:{bwd_s[0]}" if bwd_s else f"r{r}:mb{mb}:c0:bwd_start"
                        if b_src in nodes and b_dst in nodes:
                            _add_edge(b_src, b_dst, EdgeKind.CROSS_RANK_TRANSFER)

        edges = [Edge(src=u, dst=v, kind=k) for (u, v), k in edge_map.items()]
        return ExecutionInstance(
            topology=topo,
            units=units,
            nodes=nodes,
            edges=edges,
            collectives=dict(collectives),
        )


@dataclass
class ExecutionInstance:
    """Immutable-by-convention bound execution snapshot for one sampled step (Section 2.3)."""

    topology: TopologySpec
    units: list[PipelineUnit] = field(default_factory=list)
    nodes: dict[str, OpNode] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    collectives: dict[str, list[str]] = field(default_factory=dict)
    kernels: list[KernelEvent] = field(default_factory=list)
    unresolved_nodes: list[str] = field(default_factory=list)
    flags: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def preds_map(self) -> dict[str, list[str]]:
        preds: dict[str, list[str]] = {nid: [] for nid in self.nodes}
        for e in self.edges:
            if e.src in self.nodes and e.dst in self.nodes:
                preds[e.dst].append(e.src)
        return preds

    def succs_map(self) -> dict[str, list[str]]:
        succs: dict[str, list[str]] = {nid: [] for nid in self.nodes}
        for e in self.edges:
            if e.src in self.nodes and e.dst in self.nodes:
                succs[e.src].append(e.dst)
        return succs

    def topo_order(self) -> list[str]:
        """Deterministic Kahn topological ordering of OperationIR nodes."""
        indeg: dict[str, int] = {nid: 0 for nid in self.nodes}
        succs: dict[str, list[str]] = {nid: [] for nid in self.nodes}
        for e in self.edges:
            if e.src in self.nodes and e.dst in self.nodes:
                succs[e.src].append(e.dst)
                indeg[e.dst] += 1
        q = deque(sorted(nid for nid, d in indeg.items() if d == 0))
        order: list[str] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in sorted(succs[u]):
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if len(order) != len(self.nodes):
            # Cycle fallback: append remaining nodes ordered by measured start time.
            seen = set(order)
            rem = [nid for nid in self.nodes if nid not in seen]
            rem.sort(key=lambda nid: (self.nodes[nid].start_us if self.nodes[nid].start_us is not None else float("inf"), nid))
            order.extend(rem)
            self.flags["cycle_detected_fallback"] = True
        return order

    def compute_ready_and_gaps(self) -> None:
        """Compute Eq. (2): r_v = max_{u in pred(v)} e_u, g_v = s_v - r_v."""
        preds = self.preds_map()
        for nid, node in self.nodes.items():
            if not node.is_valid:
                node.ready_us = None
                node.start_gap_us = None
                continue
            valid_pred_ends = [
                self.nodes[u].end_us
                for u in preds.get(nid, ())
                if u in self.nodes and self.nodes[u].end_us is not None
            ]
            if valid_pred_ends:
                r_v = max(valid_pred_ends)
                node.ready_us = r_v
                node.start_gap_us = node.start_us - r_v
            else:
                node.ready_us = node.start_us
                node.start_gap_us = 0.0

    def step_end_us(self) -> float:
        end = max((n.end_us for n in self.nodes.values() if n.end_us is not None), default=None)
        if end is not None:
            return end
        if self.kernels:
            return max(k.end_us for k in self.kernels)
        return 0.0

    def step_start_us(self) -> float:
        start = min((n.start_us for n in self.nodes.values() if n.start_us is not None), default=None)
        if start is not None:
            return start
        if self.kernels:
            return min(k.start_us for k in self.kernels)
        return 0.0

    def step_span_us(self) -> float:
        return max(0.0, self.step_end_us() - self.step_start_us())

    def clone(self) -> "ExecutionInstance":
        """Copy-on-write clone for transformation and simulation passes (Section 2.3)."""
        return ExecutionInstance(
            topology=self.topology,
            units=[
                PipelineUnit(
                    unit_id=u.unit_id,
                    rank=u.rank,
                    pp_stage=u.pp_stage,
                    microbatch=u.microbatch,
                    chunk=u.chunk,
                    phase=u.phase,
                    kind=u.kind,
                    start_us=u.start_us,
                    end_us=u.end_us,
                    op_ids=list(u.op_ids),
                )
                for u in self.units
            ],
            nodes={nid: n.copy() for nid, n in self.nodes.items()},
            edges=list(self.edges),
            collectives={cid: list(members) for cid, members in self.collectives.items()},
            kernels=list(self.kernels),
            unresolved_nodes=list(self.unresolved_nodes),
            flags=dict(self.flags),
            metadata=dict(self.metadata),
        )


def default_moe_layer_ops(topo: TopologySpec) -> list[OpSpec]:
    """Default declarative Megatron-LM / Qwen4 MoE layer operation catalog."""
    attn_sem = CommSemantics.COMPOSITE_COMM if (topo.cp > 1 or topo.tp > 1) else CommSemantics.LOCAL_COMPUTE
    attn_scope = "cp" if topo.cp > 1 else ("tp" if topo.tp > 1 else None)
    moe_sem = CommSemantics.STANDALONE_LOCAL if topo.ep > 1 else CommSemantics.LOCAL_COMPUTE
    moe_scope = "ep" if topo.ep > 1 else None
    return [
        OpSpec("attn_fwd", "attn_fwd", stream="compute", pass_dir="fwd", comm_semantics=attn_sem, comm_scope=attn_scope),
        OpSpec("moe_dispatch_fwd", "moe_dispatch_fwd", stream="comm", pass_dir="fwd", comm_semantics=moe_sem, comm_scope=moe_scope, deps=("attn_fwd",)),
        OpSpec("expert_mlp_fwd", "expert_mlp_fwd", stream="compute", pass_dir="fwd", comm_semantics=CommSemantics.LOCAL_COMPUTE, deps=("moe_dispatch_fwd",)),
        OpSpec("moe_combine_fwd", "moe_combine_fwd", stream="comm", pass_dir="fwd", comm_semantics=moe_sem, comm_scope=moe_scope, deps=("expert_mlp_fwd",)),
        OpSpec("moe_combine_bwd", "moe_combine_bwd", stream="comm", pass_dir="bwd", comm_semantics=moe_sem, comm_scope=moe_scope),
        OpSpec("expert_mlp_bwd", "expert_mlp_bwd", stream="compute", pass_dir="bwd", comm_semantics=CommSemantics.LOCAL_COMPUTE, deps=("moe_combine_bwd",)),
        OpSpec("moe_dispatch_bwd", "moe_dispatch_bwd", stream="comm", pass_dir="bwd", comm_semantics=moe_sem, comm_scope=moe_scope, deps=("expert_mlp_bwd",)),
        OpSpec("attn_bwd", "attn_bwd", stream="compute", pass_dir="bwd", comm_semantics=attn_sem, comm_scope=attn_scope, deps=("moe_dispatch_bwd",)),
    ]


def compile_topology(
    topo: TopologySpec,
    op_catalog: list[OpSpec] | None = None,
    include_optimizer: bool = True,
) -> CompiledGraph:
    """Compile an all-rank execution dependency graph with per-PP-stage pattern reuse (Section 2.1.3)."""
    topo.validate()
    catalog = default_moe_layer_ops(topo) if op_catalog is None else list(op_catalog)
    fwd_ops = [o for o in catalog if o.pass_dir == "fwd"]
    bwd_ops = [o for o in catalog if o.pass_dir == "bwd"]
    layers_per_stage = topo.num_layers // topo.pp

    patterns: dict[int, RankPattern] = {}
    for stage in range(topo.pp):
        layer_lo = stage * layers_per_stage
        layer_hi = layer_lo + layers_per_stage

        # 1F1B unit schedule per PP stage.
        warmup_mbs = min(topo.num_microbatches, topo.pp - stage - 1) if topo.pp > 1 else 0
        unit_seq: list[tuple[str, int, str]] = []  # (kind, mb, phase)
        if topo.pp == 1:
            for mb in range(topo.num_microbatches):
                unit_seq.append(("fwd", mb, "steady"))
                unit_seq.append(("bwd", mb, "steady"))
        else:
            for mb in range(warmup_mbs):
                unit_seq.append(("fwd", mb, "warm"))
            bwd_mb = 0
            for mb in range(warmup_mbs, topo.num_microbatches):
                unit_seq.append(("fwd", mb, "steady"))
                unit_seq.append(("bwd", bwd_mb, "steady"))
                bwd_mb += 1
            while bwd_mb < topo.num_microbatches:
                unit_seq.append(("bwd", bwd_mb, "cool"))
                bwd_mb += 1

        unit_templates: list[dict[str, Any]] = []
        op_templates: list[dict[str, Any]] = []
        intra_edges: list[tuple[str, str, EdgeKind]] = []
        last_on_stream: dict[str, str] = {}

        def _register_op(
            local_id: str,
            unit_id: str,
            mb: int,
            layer: int,
            spec: OpSpec,
            explicit_preds: list[tuple[str, EdgeKind]],
        ) -> None:
            op_templates.append(
                {
                    "local_id": local_id,
                    "local_unit_id": unit_id,
                    "microbatch": mb,
                    "chunk": 0,
                    "layer": layer,
                    "op": spec.name,
                    "kind": spec.kind,
                    "stream": spec.stream,
                    "comm_semantics": spec.comm_semantics,
                    "comm_scope": spec.comm_scope,
                }
            )
            prev_s = last_on_stream.get(spec.stream)
            if prev_s is not None:
                intra_edges.append((prev_s, local_id, EdgeKind.STREAM_ORDER))
            for p_id, ek in explicit_preds:
                intra_edges.append((p_id, local_id, ek))
            last_on_stream[spec.stream] = local_id

        for u_idx, (ukind, mb, phase) in enumerate(unit_seq):
            l_uid = f"u{u_idx}:{ukind}:mb{mb}"
            local_op_ids: list[str] = []
            ops_for_unit = fwd_ops if ukind == "fwd" else bwd_ops
            layer_iter = range(layer_lo, layer_hi) if ukind == "fwd" else range(layer_hi - 1, layer_lo - 1, -1)

            # Anchor start/end ids for cross-rank PP transfer wiring.
            prev_layer_last: str | None = None
            for l_idx in layer_iter:
                layer_name_to_id: dict[str, str] = {}
                layer_name_to_stream: dict[str, str] = {}
                for o_idx, spec in enumerate(ops_for_unit):
                    lid = f"mb{mb}:c0:l{l_idx}:{spec.name}"
                    preds: list[tuple[str, EdgeKind]] = []
                    if o_idx == 0 and prev_layer_last is not None:
                        preds.append((prev_layer_last, EdgeKind.DATAFLOW))
                    for dep_name in spec.deps:
                        if dep_name in layer_name_to_id:
                            dep_stream = layer_name_to_stream.get(dep_name, ops_for_unit[0].stream)
                            ek = EdgeKind.CROSS_STREAM_WAIT if spec.stream != dep_stream else EdgeKind.DATAFLOW
                            preds.append((layer_name_to_id[dep_name], ek))
                    _register_op(lid, l_uid, mb, l_idx, spec, preds)
                    layer_name_to_id[spec.name] = lid
                    layer_name_to_stream[spec.name] = spec.stream
                    local_op_ids.append(lid)
                if local_op_ids:
                    prev_layer_last = local_op_ids[-1]

            # Add virtual boundary aliases via first/last op if PP > 1 by storing metadata.
            unit_templates.append(
                {
                    "local_unit_id": l_uid,
                    "microbatch": mb,
                    "chunk": 0,
                    "phase": phase,
                    "kind": ukind,
                    "local_op_ids": local_op_ids,
                }
            )

        if include_optimizer:
            opt_uid = "u_step:optimizer"
            opt_spec = OpSpec("optimizer_step", "optimizer", stream="compute", pass_dir="step")
            opt_lid = "mb-1:c0:l-1:optimizer_step"
            preds = [(lid, EdgeKind.CROSS_STREAM_WAIT) for s, lid in last_on_stream.items() if s != "compute"]
            _register_op(opt_lid, opt_uid, -1, -1, opt_spec, preds)
            unit_templates.append(
                {
                    "local_unit_id": opt_uid,
                    "microbatch": -1,
                    "chunk": 0,
                    "phase": "cool",
                    "kind": "step",
                    "local_op_ids": [opt_lid],
                }
            )

        patterns[stage] = RankPattern(
            pp_stage=stage,
            unit_templates=tuple(unit_templates),
            op_templates=tuple(op_templates),
            intra_edges=tuple(intra_edges),
        )

    rank_to_pattern = {r: topo.rank_coords(r)["pp"] for r in range(topo.world_size)}
    return CompiledGraph(topology=topo, patterns=patterns, rank_to_pattern=rank_to_pattern)
