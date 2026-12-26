"""Unit tests for GTP distributed profiling support in nemo-profiler-rsi."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from profiler_rsi import taxonomy
from profiler_rsi.execution_graph import align, ir, passes, simulate


def test_align_normalize_pg_domain_exact_megatron_names():
    # Canonical dense and expert GTP weight-remat groups
    assert align._normalize_pg_domain("GTP_WEIGHT_REMAT_GROUP", "pg0") == "gtp_remat"
    assert align._normalize_pg_domain("gtp_weight_remat", "") == "gtp_remat"
    assert align._normalize_pg_domain("GTP-REMAT", "") == "gtp_remat"
    assert align._normalize_pg_domain("EXPERT_GTP_WEIGHT_REMAT_GROUP", "pg1") == "expt_gtp_remat"
    assert align._normalize_pg_domain("expt_gtp_weight_remat", "") == "expt_gtp_remat"
    assert align._normalize_pg_domain("egtp_remat", "") == "expt_gtp_remat"

    # Compound Megatron-LM groups MUST stay strictly distinct from gtp_remat / expt_gtp_remat
    for compound in (
        "DATA_PARALLEL_GROUP_WITH_GTP_REMAT",
        "DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT",
        "EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT",
        "EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP_WITH_EGTP",
        "DATA_PARALLEL_GROUP",
        "DATA_PARALLEL_GROUP_WITH_CP",
        "EXPERT_MODEL_PARALLEL_GROUP",
        "EXPERT_DATA_PARALLEL_GROUP",
    ):
        assert align._normalize_pg_domain(compound, "pg") == compound

    assert align._normalize_pg_domain("", "GTP_WEIGHT_REMAT_GROUP") == "gtp_remat"
    assert align._normalize_pg_domain("", "") == ""


def test_taxonomy_and_align_nvls_symmetric_memory_kernels():
    for name in (
        "ncclDevKernel_AllGather_NVLS_multimem_ring",
        "multimem_all_gather",
        "triton_nvls_copy",
        "symm_mem_reduce_scatter",
    ):
        mcat, l1, is_comm, is_memcpy, _ = taxonomy.classify_kernel_detailed(name, "kernel")
        assert (mcat, l1, is_comm, is_memcpy) == ("Comm", "comm", True, False)

    # Non-comm kernel containing "gtp_remat" must NOT be falsely classified as Comm
    mcat, l1, is_comm, _im, _ = taxonomy.classify_kernel_detailed("gtp_remat_pad_kernel", "kernel")
    assert is_comm is False
    assert l1 != "comm"

    assert taxonomy.short_kernel_label("ncclDevKernel_AllGather_NVLS_multimem_ring") == "nvlsAllGather"
    assert taxonomy.short_kernel_label("symm_mem_reduce_scatter") == "nvlsReduceScatter"
    assert taxonomy.short_kernel_label("triton_nvls_copy") == "nvlsMultimem"
    assert taxonomy.short_kernel_label("ncclDevKernel_AllGather_RING_LL") == "ncclAllGather"

    assert align._classify_nccl_collective("triton_nvls_copy") == "NVLS_Multimem"
    assert align._classify_nccl_collective("symm_mem_barrier") == "NVLS_Multimem"
    assert align._classify_nccl_collective("ncclDevKernel_AllGather_NVLS_multimem") == "AllGather"


def test_load_chrome_traces_gtp_dp1_non_collision_and_comm_by_pg(tmp_path: Path):
    """On dp=1, GTP_WEIGHT_REMAT_GROUP and DATA_PARALLEL_GROUP_WITH_GTP_REMAT share identical ranks.

    They must remain strictly separate buckets in ``inst.collectives`` and ``comm_by_pg``.
    """
    base = 1790857026000000000

    def _rpc(ext_id: int, pg_name: str, pg_desc: str, ranks: list[int], coll: str, ts: float) -> dict:
        return {
            "ph": "X",
            "cat": "cpu_op",
            "name": "record_param_comms",
            "ts": ts,
            "dur": 10.0,
            "args": {
                "External id": ext_id,
                "Process Group Name": pg_name,
                "Process Group Description": pg_desc,
                "Process Group Ranks": str(ranks),
                "Group size": len(ranks),
                "Collective name": coll,
            },
        }

    def _kern(name: str, ts: float, dur: float, stream: int, dev: int, ext_id: int | None = None) -> dict:
        args: dict[str, object] = {"stream": stream, "device": dev}
        if ext_id is not None:
            args["External id"] = ext_id
        return {"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur, "args": args}

    # Two ranks (dp=1, gtp_remat=2, egtp_remat=2): all 3 groups have identical ranks [0, 1].
    # Compute kernel runs [100, 700] on stream 7; GTP AG runs overlapped on stream 20;
    # DP_WITH_GTP_REMAT AllReduce runs exposed [900, 1400] with 100us wait on rank 0;
    # EXPERT_GTP_WEIGHT_REMAT_GROUP RS runs exposed [1600, 1900].
    traces = {
        0: [
            _kern("nvjet_sm90_gemm", 100.0, 600.0, 7, 0),
            _rpc(1, "pg_gtp", "GTP_WEIGHT_REMAT_GROUP", [0, 1], "_allgather_base", 150.0),
            _kern("ncclDevKernel_AllGather_NVLS_multimem", 200.0, 300.0, 20, 0, ext_id=1),
            _rpc(2, "pg_dp_gtp", "DATA_PARALLEL_GROUP_WITH_GTP_REMAT", [0, 1], "allreduce", 850.0),
            _kern("ncclDevKernel_AllReduce_Sum_bf16", 900.0, 500.0, 21, 0, ext_id=2),
            _rpc(3, "pg_egtp", "EXPERT_GTP_WEIGHT_REMAT_GROUP", [0, 1], "_reduce_scatter_base", 1550.0),
            _kern("ncclDevKernel_ReduceScatter_NVLS", 1600.0, 300.0, 22, 0, ext_id=3),
        ],
        1: [
            _kern("nvjet_sm90_gemm", 100.0, 600.0, 7, 1),
            _rpc(1, "pg_gtp", "GTP_WEIGHT_REMAT_GROUP", [0, 1], "_allgather_base", 150.0),
            _kern("ncclDevKernel_AllGather_NVLS_multimem", 200.0, 300.0, 20, 1, ext_id=1),
            _rpc(2, "pg_dp_gtp", "DATA_PARALLEL_GROUP_WITH_GTP_REMAT", [0, 1], "allreduce", 950.0),
            _kern("ncclDevKernel_AllReduce_Sum_bf16", 1000.0, 400.0, 21, 1, ext_id=2),
            _rpc(3, "pg_egtp", "EXPERT_GTP_WEIGHT_REMAT_GROUP", [0, 1], "_reduce_scatter_base", 1550.0),
            _kern("ncclDevKernel_ReduceScatter_NVLS", 1600.0, 300.0, 22, 1, ext_id=3),
        ],
    }

    paths = []
    for r, evts in traces.items():
        p = tmp_path / f"rank-{r}.json"
        p.write_text(json.dumps({"baseTimeNanoseconds": base, "distributedInfo": {"rank": r}, "traceEvents": evts}))
        paths.append(p)

    inst = align.load_chrome_traces(paths)
    assert inst.metadata["pg_matching_mode"] == "process_group"
    assert not inst.flags.get("partial_collective_matching", False)

    assert "nccl:gtp_remat[0,1]:AllGather:0" in inst.collectives
    assert "nccl:DATA_PARALLEL_GROUP_WITH_GTP_REMAT[0,1]:AllReduce:0" in inst.collectives
    assert "nccl:expt_gtp_remat[0,1]:ReduceScatter:0" in inst.collectives

    obs = passes.observe(inst)
    comm_by_pg = obs["comm_overlap"]["comm_by_pg"]
    assert "gtp_remat[0,1]" in comm_by_pg
    assert "DATA_PARALLEL_GROUP_WITH_GTP_REMAT[0,1]" in comm_by_pg
    assert "expt_gtp_remat[0,1]" in comm_by_pg

    # GTP AG [200, 500] is fully overlapped with compute [100, 700]
    assert comm_by_pg["gtp_remat[0,1]"]["coverage_pct"] == pytest.approx(100.0)
    assert comm_by_pg["gtp_remat[0,1]"]["exposed_per_rank_ms"] == pytest.approx(0.0)
    # DP_WITH_GTP_REMAT AllReduce has 100us wait on rank 0 (50us/rank), 400us exposed body
    assert comm_by_pg["DATA_PARALLEL_GROUP_WITH_GTP_REMAT[0,1]"]["barrier_wait_per_rank_ms"] == pytest.approx(0.05)
    assert comm_by_pg["DATA_PARALLEL_GROUP_WITH_GTP_REMAT[0,1]"]["exposed_per_rank_ms"] == pytest.approx(0.4)
    # EGTP RS [1600, 1900] is fully exposed
    assert comm_by_pg["expt_gtp_remat[0,1]"]["coverage_pct"] == pytest.approx(0.0)
    assert comm_by_pg["expt_gtp_remat[0,1]"]["exposed_per_rank_ms"] == pytest.approx(0.3)

    # Scoped what-if hiding only expt_gtp_remat reduces step end by 0.3ms without touching DP_WITH_GTP_REMAT
    sim_res = simulate.symmetric_experiment(
        inst,
        candidate_transform=simulate.hide_comm_or_memcpy("Comm", overlap_ratio=1.0, comm_scopes=("expt_gtp_remat",)),
    )
    assert sim_res["saved_ms"] == pytest.approx(0.3)


def test_simulate_hide_comm_with_comm_scopes_and_validation():
    topo = ir.TopologySpec(world_size=1, num_layers=1)
    n_ep = ir.OpNode(
        node_id="r0:ep",
        rank=0,
        host="h0",
        pp_stage=0,
        microbatch=0,
        chunk=0,
        layer=0,
        op="moe_a2a",
        kind="Comm",
        stream="comm",
        comm_semantics=ir.CommSemantics.STANDALONE_LOCAL,
        comm_scope="EXPERT_MODEL_PARALLEL_GROUP",
        start_us=0.0,
        end_us=1000.0,
        duration_us=1000.0,
        rendezvous_us=0.0,
        barrier_wait_us=0.0,
        comm_body_us=1000.0,
    )
    n_gtp = ir.OpNode(
        node_id="r0:gtp",
        rank=0,
        host="h0",
        pp_stage=0,
        microbatch=0,
        chunk=0,
        layer=0,
        op="gtp_ag",
        kind="Comm",
        stream="ag",
        comm_semantics=ir.CommSemantics.STANDALONE_LOCAL,
        comm_scope="gtp_remat",
        start_us=1000.0,
        end_us=1500.0,
        duration_us=500.0,
        rendezvous_us=1000.0,
        barrier_wait_us=0.0,
        comm_body_us=500.0,
    )
    inst = ir.ExecutionInstance(
        topology=topo,
        nodes={"r0:ep": n_ep, "r0:gtp": n_gtp},
        edges=[ir.Edge(src="r0:ep", dst="r0:gtp", kind=ir.EdgeKind.DATAFLOW)],
    )
    res_gtp_only = simulate.symmetric_experiment(
        inst,
        candidate_transform=simulate.hide_comm_or_memcpy("Comm", overlap_ratio=1.0, comm_scopes=("gtp_remat",)),
    )
    assert res_gtp_only["baseline_value"] == pytest.approx(1500.0)
    assert res_gtp_only["candidate_value"] == pytest.approx(1000.0)
    assert res_gtp_only["saved_ms"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="comm_scopes"):
        simulate.hide_comm_or_memcpy("Comm", overlap_ratio=1.0, comm_scopes="")
    with pytest.raises(ValueError, match="comm_scopes"):
        simulate.hide_comm_or_memcpy("Comm", overlap_ratio=1.0, comm_scopes=())
