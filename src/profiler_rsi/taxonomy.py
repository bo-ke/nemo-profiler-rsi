"""Canonical GPU kernel taxonomy & short-label helpers for ``profiler_rsi``.

Single source of truth shared across ``align.py``, ``passes.py``,
``timeline_index.py``, ``analyze.py``, ``report.py``, and the UI workbench.
Pure Python stdlib (zero external dependencies).
"""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Any

# Canonical 8+1 L1 categories matching unified NVIDIA × Cauldron architectural palette (Contract A).
L1_CATEGORIES: list[dict[str, str]] = [
    {
        "key": "attn",
        "label_en": "Attention",
        "label_zh": "注意力",
        "color_light": "#1d5fa7",
        "color_dark": "#4c89d1",
    },
    {
        "key": "comm",
        "label_en": "Communication",
        "label_zh": "集合通信",
        "color_light": "#c23333",
        "color_dark": "#d95353",
    },
    {
        "key": "gemm",
        "label_en": "GEMM / FP8",
        "label_zh": "GEMM / 线性",
        "color_light": "#5b9400",
        "color_dark": "#76b900",
    },
    {
        "key": "gdn",
        "label_en": "GDN / FLA",
        "label_zh": "GDN / 线性注意力",
        "color_light": "#0d7a5f",
        "color_dark": "#1fa884",
    },
    {
        "key": "moe",
        "label_en": "MoE",
        "label_zh": "MoE 路由/专家",
        "color_light": "#4e5a9e",
        "color_dark": "#6b77c7",
    },
    {
        "key": "norm",
        "label_en": "Norm",
        "label_zh": "归一化",
        "color_light": "#4b7a57",
        "color_dark": "#6e9b78",
    },
    {
        "key": "elementwise",
        "label_en": "Elementwise",
        "label_zh": "逐元素/访存",
        "color_light": "#5a6370",
        "color_dark": "#717b8a",
    },
    {
        "key": "dma",
        "label_en": "DMA / Memcpy",
        "label_zh": "DMA 拷贝",
        "color_light": "#2a6f8e",
        "color_dark": "#4b93b3",
    },
    {
        "key": "other",
        "label_en": "Other",
        "label_zh": "其它",
        "color_light": "#9898a0",
        "color_dark": "#4b525e",
    },
]

L1_KEYS: tuple[str, ...] = tuple(c["key"] for c in L1_CATEGORIES)
L1_KEY_TO_ID: dict[str, int] = {k: i for i, k in enumerate(L1_KEYS)}
L1_ID_TO_KEY: tuple[str, ...] = L1_KEYS
L1_BY_KEY: dict[str, dict[str, str]] = {c["key"]: c for c in L1_CATEGORIES}

_CATEGORY_TO_L1: dict[str, str] = {
    "attn": "attn",
    "attention": "attn",
    "qsa/attn": "attn",
    "comm": "comm",
    "communication": "comm",
    "gemm": "gemm",
    "gemm/fp8": "gemm",
    "gdn": "gdn",
    "gdn/fla": "gdn",
    "moe": "moe",
    "norm": "norm",
    "elementwise": "elementwise",
    "elementwise/mem": "elementwise",
    "dma": "dma",
    "memcpy": "dma",
    "memcpy_htod": "dma",
    "memcpy_dtoh": "dma",
    "memcpy_dtod": "dma",
    "memset": "dma",
    "crossentropy": "other",
    "other": "other",
}


def l1_to_zh(key: str) -> str:
    """Return Chinese display label for an L1 category key."""
    row = L1_BY_KEY.get(key)
    if row is not None:
        return row["label_zh"]
    mapped = _CATEGORY_TO_L1.get(str(key).lower(), "other")
    return L1_BY_KEY[mapped]["label_zh"]


def l1_to_en(key: str) -> str:
    """Return English display label for an L1 category key."""
    row = L1_BY_KEY.get(key)
    if row is not None:
        return row["label_en"]
    mapped = _CATEGORY_TO_L1.get(str(key).lower(), "other")
    return L1_BY_KEY[mapped]["label_en"]


def l1_from_category(category: str) -> str:
    """Map any legacy / execution_graph category string onto a canonical L1 key."""
    if not category:
        return "other"
    if category in L1_BY_KEY:
        return category
    return _CATEGORY_TO_L1.get(category.strip().lower(), "other")


@lru_cache(maxsize=8192)
def classify_kernel_detailed(name: str, cat: str = "") -> tuple[str, str, bool, bool, str | None]:
    """Return ``(execution_graph_category, l1_key, is_comm, is_memcpy, memcpy_dir)`` for a GPU activity."""
    low = (name or "").lower()
    cat_low = (cat or "").lower()

    if "memcpy" in low or cat_low == "gpu_memcpy":
        if "htod" in low or "h2d" in low or "host to device" in low or "pinned -> device" in low:
            return "Memcpy_HtoD", "dma", False, True, "HtoD"
        if "dtoh" in low or "d2h" in low or "device to host" in low or "device -> pinned" in low:
            return "Memcpy_DtoH", "dma", False, True, "DtoH"
        if "dtod" in low or "d2d" in low or "device to device" in low:
            return "Memcpy_DtoD", "dma", False, True, "DtoD"
        return "Memcpy", "dma", False, True, "Other"

    if "memset" in low or cat_low == "gpu_memset":
        return "Memset", "dma", False, True, None

    if any(
        k in low
        for k in (
            "nccl",
            "deep_ep",
            "alltoall",
            "all_to_all",
            "allreduce",
            "all_reduce",
            "allgather",
            "all_gather",
            "reducescatter",
            "reduce_scatter",
            "nvshmem",
            "multimem",
            "symm_mem",
            "nvls",
        )
    ):
        return "Comm", "comm", True, False, None

    if any(
        k in low
        for k in (
            "qsa",
            "gqak",
            "_gqa_",
            "gqa_",
            "indexer",
            "radix",
            "flash",
            "fmha",
            "sdpa",
            "attention",
            "attn",
            "sparse",
            "score_recompute",
            "dot_do_o",
        )
    ):
        return "QSA/Attn", "attn", False, False, None

    if any(
        k in low
        for k in (
            "gated_delta",
            "chunk_h",
            "chunk_o",
            "chunk_dhu",
            "chunk_dqkwg",
            "chunk_bwd",
            "chunk_fwd_kernel",
            "chunk_bwd_kernel",
            "chunk_local_cumsum",
            "gdn",
            "fla_",
            "wy_repr",
            "prepare_wy",
            "recompute_w_u",
            "l2norm",
            "solve_tril",
            "merge_16x16_to_64x64",
            "_conv_silu_project",
            "causal_conv1d",
            "fused_recurrent",
        )
    ):
        return "GDN/FLA", "gdn", False, False, None

    if any(
        k in low
        for k in (
            "sonic",
            "moe",
            "permute",
            "unpermute",
            "scatter",
            "gather",
            "router",
            "topk",
            "mla_rope",
            "hadamard",
            "dedup",
            "quack",
        )
    ):
        return "MoE", "moe", False, False, None

    if any(k in low for k in ("cross_entropy", "xentropy")):
        return "CrossEntropy", "other", False, False, None

    if any(
        k in low
        for k in (
            "layernorm",
            "rmsnorm",
            "rms_norm",
            "layer_norm",
            "_norm_",
            "norm",
            "rsqrt",
            "mean_mul_pow",
            "_gr_inject",
            "_gr_mix",
            "fusedgr",
            "gatedresidual",
            "gated_residual",
        )
    ):
        return "Norm", "norm", False, False, None

    if any(
        k in low
        for k in (
            "gemm",
            "nvjet",
            "cutlass",
            "cublas",
            "xmma",
            "wgrad",
            "dgrad",
            "fprop",
            "fp8",
            "cast_transpose",
            "quantize",
        )
    ):
        return "GEMM/FP8", "gemm", False, False, None

    if any(
        k in low
        for k in (
            "elementwise",
            "unrolled_element",
            "vectorized",
            "copy",
            "cat_",
            "_cat",
            "cat",
            "fill",
            "triton_poi",
            "triton_red",
            "triton_per",
        )
    ):
        return "Elementwise/Mem", "elementwise", False, False, None

    return "Other", "other", False, False, None


def classify_kernel_l1(name: str, is_comm: bool = False, is_memcpy: bool = False) -> str:
    """Classify a kernel name into one of the 9 canonical L1 keys (Contract A)."""
    if is_comm:
        return "comm"
    if is_memcpy:
        return "dma"
    _mcat, l1, _ic, _im, _mdir = classify_kernel_detailed(name)
    return l1


def classify_kernel_legacy(name: str, is_comm: bool = False, is_memcpy: bool = False) -> str:
    """Return Contract A legacy category label for backward compatibility."""
    if is_comm:
        return "Comm"
    mcat, l1, ic, im, mdir = classify_kernel_detailed(name)
    if ic:
        return "Comm"
    if is_memcpy or im:
        if mcat in ("Memcpy_HtoD", "Memcpy_DtoH", "Memcpy_DtoD", "Memset"):
            return mcat
        if mdir == "HtoD":
            return "Memcpy_HtoD"
        if mdir == "DtoH":
            return "Memcpy_DtoH"
        if mdir == "DtoD":
            return "Memcpy_DtoD"
        return "Memcpy_DtoD" if "dtod" in (name or "").lower() else "Memset" if "memset" in (name or "").lower() else "Other"
    mapping = {
        "attn": "Attention",
        "comm": "Comm",
        "gemm": "GEMM",
        "gdn": "GDN/FLA",
        "moe": "MoE",
        "norm": "Norm",
        "elementwise": "Elementwise",
        "dma": "Memcpy_DtoD",
        "other": "Other",
    }
    return mapping.get(l1, "Other")


_RE_STRIP_PREFIX = re.compile(
    r"^(?:void\s+|__global__\s+|static\s+|at::native::|at::cuda::|c10::|cutlass::|nvjet_|cublasLt|cublas)"
)
_RE_TEMPLATE = re.compile(r"<[^<>]*>")


def _clean_identifier(raw: str) -> str:
    s = raw.strip()
    if "(" in s:
        s = s.split("(", 1)[0].strip()
    # Strip nested C++ templates iteratively
    for _ in range(4):
        ns = _RE_TEMPLATE.sub("", s)
        if ns == s:
            break
        s = ns
    # Take last namespace component if present
    if "::" in s:
        s = s.rsplit("::", 1)[-1]
    if " " in s:
        s = s.rsplit(" ", 1)[-1]
    s = s.strip("_ ")
    return s


@lru_cache(maxsize=8192)
def short_kernel_label(name: str, category: str = "", op_name: str = "") -> str:
    """Return a concise (<=28-char) human-readable label for inline swimlane blocks."""
    raw = (name or op_name or category or "kernel").strip()
    low = raw.lower()
    cat_low = (category or "").lower()

    # DMA / Memcpy
    if "memcpy" in low or cat_low.startswith("memcpy"):
        if "htod" in low or "h2d" in low or "host to device" in low or "pinned -> device" in low or "htod" in cat_low:
            return "H2D"
        if "dtoh" in low or "d2h" in low or "device to host" in low or "device -> pinned" in low or "dtoh" in cat_low:
            return "D2H"
        if "dtod" in low or "d2d" in low or "device to device" in low or "dtod" in cat_low:
            return "D2D"
        return "Memcpy"
    if "memset" in low or cat_low == "memset":
        return "Memset"

    # Collectives / NCCL / DeepEP
    if "deep_ep" in low:
        if "dispatch" in low:
            return "MoE_Dispatch"
        if "combine" in low:
            return "MoE_Combine"
        return "MoE_A2A"
    is_nvls = "multimem" in low or "symm_mem" in low or "nvls" in low
    if "nccl" in low or is_nvls or cat_low == "comm":
        if "sendrecv" in low:
            return "ncclSendRecv"
        if "allreduce" in low or "all_reduce" in low:
            return "nvlsAllReduce" if is_nvls else "ncclAllReduce"
        if "allgather" in low or "all_gather" in low:
            return "nvlsAllGather" if is_nvls else "ncclAllGather"
        if "reducescatter" in low or "reduce_scatter" in low:
            return "nvlsReduceScatter" if is_nvls else "ncclReduceScatter"
        if "alltoall" in low or "all_to_all" in low:
            return "ncclAllToAll"
        if "broadcast" in low:
            return "ncclBroadcast"
        return "nvlsMultimem" if is_nvls else "ncclComm"

    # Attention / QSA / Flash
    if "gqa" in low or "qsa" in low:
        if "bwd" in low and "dkv" in low:
            return "QSA_bwd_dkv"
        if "bwd" in low and "dq" in low:
            return "QSA_bwd_dq"
        if "bwd" in low:
            return "QSA_bwd"
        if "fwd" in low:
            return "QSA_fwd"
        return "QSA_attn"
    if "indexer" in low:
        return "QSA_indexer"
    if "flash" in low or "fmha" in low or "sdpa" in low:
        if "bwd" in low:
            return "Flash_bwd"
        if "fwd" in low:
            return "Flash_fwd"
        return "FlashAttn"

    # GDN / FLA
    if any(
        k in low
        for k in (
            "gated_delta",
            "gdn",
            "fla_",
            "chunk_h",
            "chunk_o",
            "chunk_dhu",
            "chunk_dqkwg",
            "chunk_fwd_kernel",
            "chunk_bwd_kernel",
            "chunk_local_cumsum",
            "wy_repr",
            "prepare_wy",
            "recompute_w_u",
            "solve_tril",
            "merge_16x16_to_64x64",
            "_conv_silu_project",
            "causal_conv1d",
            "fused_recurrent",
        )
    ):
        if "_conv_silu_project" in low:
            return "GDN_conv_silu"
        if "causal_conv1d" in low:
            return "GDN_conv1d_bwd" if "bwd" in low else "GDN_conv1d"
        if "recompute_w_u" in low:
            return "GDN_recomp_wu"
        if "merge_16x16_to_64x64" in low:
            return "GDN_inv_merge"
        if "dqkwg" in low:
            return "GDN_bwd_dqkwg"
        if "dhu" in low:
            return "GDN_bwd_dhu"
        if "chunk_h" in low:
            return "GDN_fwd_h"
        if "chunk_o" in low or "chunk_fwd_kernel_o" in low:
            return "GDN_fwd_o"
        if "wy_repr" in low or "prepare_wy" in low:
            return "GDN_wy"
        if "solve_tril" in low:
            return "GDN_tril"
        return "GDN_bwd" if "bwd" in low else "GDN_fwd"

    # MoE
    if "sonic" in low:
        return "MoE_sonic"
    if "unpermute" in low:
        return "MoE_unperm"
    if "permute" in low:
        return "MoE_perm"
    if "router" in low or "topk" in low:
        return "MoE_router"
    if "moe" in low:
        return "MoE_op"

    # GEMM / FP8
    if "nvjet" in low:
        if "wgrad" in low:
            return "nvjet_wgrad"
        if "dgrad" in low:
            return "nvjet_dgrad"
        return "nvjet_gemm"
    if "cutlass" in low or "cublas" in low or "xmma" in low or "gemm" in low:
        if "wgrad" in low:
            return "GEMM_wgrad"
        if "dgrad" in low:
            return "GEMM_dgrad"
        if "fprop" in low:
            return "GEMM_fprop"
        return "cutlass_gemm" if "cutlass" in low else "GEMM"
    if "cast_transpose" in low or "quantize" in low or "fp8" in low:
        return "FP8_cast"

    # Norm / Loss / Optimizer
    if "_gr_inject" in low:
        return "GR_inject_bwd" if "bwd" in low else "GR_inject_fwd"
    if "_gr_mix" in low:
        return "GR_mix_bwd" if "bwd" in low else "GR_mix_fwd"
    if "rmsnorm" in low or "rms_norm" in low:
        return "RMSNorm"
    if "layernorm" in low or "layer_norm" in low:
        return "LayerNorm"
    if "fusedgr" in low or "gatedresidual" in low or "gated_residual" in low:
        return "GatedResidual"
    if "cross_entropy" in low or "xentropy" in low:
        return "CrossEntropy"
    if "multi_tensor_adam" in low or "fusedadam" in low:
        return "FusedAdam"
    if "muon" in low:
        return "Muon"

    # Fallback: clean C++ identifier or op_name, strictly <= 28 chars
    cleaned = _clean_identifier(raw)
    if not cleaned and op_name:
        cleaned = _clean_identifier(op_name)
    if not cleaned:
        cleaned = category or "kernel"
    if len(cleaned) > 28:
        cleaned = cleaned[:27] + "…"
    return cleaned


def category_palette() -> dict[str, dict[str, str]]:
    """Return ``{key: {label_en, label_zh, color_light, color_dark}}``."""
    return {c["key"]: dict(c) for c in L1_CATEGORIES}


__all__ = [
    "L1_CATEGORIES",
    "L1_KEYS",
    "L1_KEY_TO_ID",
    "L1_ID_TO_KEY",
    "L1_BY_KEY",
    "category_palette",
    "classify_kernel_detailed",
    "classify_kernel_l1",
    "classify_kernel_legacy",
    "l1_from_category",
    "l1_to_en",
    "l1_to_zh",
    "short_kernel_label",
]
