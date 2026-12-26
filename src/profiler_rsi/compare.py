"""Unified data layer for the comparison & workbench product (library · compare · experiment).

Merges curated *manifest* entries (JSON, read+write) with auto-discovered traces under
``base_dir`` (``.nsys-rep``, ``.sqlite``, ``.json[.gz]``, ``.jsonl``, multi-rank dirs, and
``.rsi/summary.json`` / legacy ``.execution_graph.json`` caches).

All read paths are strictly **non-blocking** (never run ``nsys export`` or parse raw traces
synchronously): unindexed traces return ``indexed: False`` so ``profiler_rsi view`` stays
instantaneous and lets users trigger async background analysis via ``POST /api/jobs/analyze``.
Pure Python stdlib.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from profiler_rsi import cache
from profiler_rsi.execution_graph import cache as eg_cache
from profiler_rsi.execution_graph import passes as eg_passes

_FALLBACK_L1_CATEGORIES = [
    {"key": "attn", "label_en": "Attention", "label_zh": "注意力", "color_light": "#1d5fa7", "color_dark": "#4c89d1"},
    {"key": "comm", "label_en": "Comm", "label_zh": "集合通信", "color_light": "#c23333", "color_dark": "#d95353"},
    {"key": "gemm", "label_en": "GEMM", "label_zh": "GEMM", "color_light": "#5b9400", "color_dark": "#76b900"},
    {"key": "gdn", "label_en": "GDN/FLA", "label_zh": "GDN/线性注意力", "color_light": "#0d7a5f", "color_dark": "#1fa884"},
    {"key": "moe", "label_en": "MoE", "label_zh": "MoE 路由/置换", "color_light": "#4e5a9e", "color_dark": "#6b77c7"},
    {"key": "norm", "label_en": "Norm", "label_zh": "归一化", "color_light": "#4b7a57", "color_dark": "#6e9b78"},
    {"key": "elementwise", "label_en": "Elementwise", "label_zh": "逐元素/访存", "color_light": "#5a6370", "color_dark": "#717b8a"},
    {"key": "dma", "label_en": "DMA", "label_zh": "DMA 拷贝", "color_light": "#2a6f8e", "color_dark": "#4b93b3"},
    {"key": "other", "label_en": "Other", "label_zh": "其它", "color_light": "#9898a0", "color_dark": "#4b525e"},
]

_LEGACY_ZH_TO_L1 = {
    "注意力": "attn",
    "MoE a2a 通信": "comm",
    "集合通信": "comm",
    "GEMM": "gemm",
    "GDN/线性注意力": "gdn",
    "MLA/rope/permute": "moe",
    "MoE 路由/置换": "moe",
    "norm": "norm",
    "归一化": "norm",
    "elementwise/copy": "elementwise",
    "逐元素/访存": "elementwise",
    "DMA 拷贝": "dma",
    "cross entropy": "other",
    "其它": "other",
}

# key, label, python fmt, direction, src, help
#   direction: +1 higher better / -1 lower better / 0 descriptive (no good/bad colour)
#   src: "measured" from the trace (authoritative) / "declared" hand-curated in manifest/run_meta
_METRICS = [
    ("tok_s", "tok/s/GPU", "{:,.0f}", +1, "declared", "每 GPU 吞吐（manifest / run_meta）"),
    ("tflops", "TFLOP/s/GPU", "{:.1f}", +1, "declared", "每 GPU 算力（manifest / run_meta）"),
    ("mfu", "MFU", "{:.1%}", +1, "declared", "算力利用率（manifest / run_meta）"),
    ("idle_pct", "GPU idle", "{:.1f}%", -1, "measured", "墙钟里所有流都没 kernel 的占比（实测）"),
    ("comm_exposed_pct", "暴露通信", "{:.1f}%", -1, "measured", "未被计算掩盖的通信占墙钟比例（实测）"),
    ("span_s", "捕获时长", "{:.2f}", 0, "measured", "这段 trace 的墙钟长度（s）"),
    ("launches", "kernel 启动", "{:,.0f}", 0, "measured", "每 rank kernel 启动总数（描述）"),
    ("avg_us", "avg µs/kernel", "{:,.0f}", 0, "measured", "平均 kernel 粒度（描述）"),
    ("concurrency", "流占用×", "{:.2f}", 0, "measured", "Σ每流忙时/span（描述）"),
    ("gpu_s", "GPU-active s", "{:.2f}", 0, "measured", "GPU 有 kernel 的总秒数（描述）"),
]
_CONFIG_ROWS = [
    ("model", "模型类"), ("attn", "注意力"), ("experts", "专家数"),
    ("moe_ffn", "MoE ffn"), ("topk", "top-k"), ("moe_layers", "MoE 层"),
    ("shared", "shared"), ("mbs", "mbs"),
    ("tp", "TP"), ("pp", "PP"), ("ep", "EP"), ("dp", "DP"), ("cp", "CP"),
]
TOP_KERNELS = 12


def _l1_categories() -> list[dict[str, str]]:
    try:
        from profiler_rsi import taxonomy

        cats = getattr(taxonomy, "L1_CATEGORIES", None)
        if isinstance(cats, list) and cats:
            return [dict(c) for c in cats]
    except Exception:
        pass
    return [dict(c) for c in _FALLBACK_L1_CATEGORIES]


def palette() -> dict[str, Any]:
    """Single source of the unified 8+1 L1 category colour map + fixed order."""
    cats = _l1_categories()
    order = [c["label_zh"] for c in cats]
    hue: dict[str, str] = {}
    hue_dark: dict[str, str] = {}
    for c in cats:
        hue[c["label_zh"]] = c["color_light"]
        hue[c["key"]] = c["color_light"]
        hue[c["label_en"]] = c["color_light"]
        hue_dark[c["label_zh"]] = c["color_dark"]
        hue_dark[c["key"]] = c["color_dark"]
        hue_dark[c["label_en"]] = c["color_dark"]
    # Legacy Chinese aliases so older payloads still resolve cleanly
    for leg_zh, l1_key in _LEGACY_ZH_TO_L1.items():
        if leg_zh not in hue and l1_key in hue:
            hue[leg_zh] = hue[l1_key]
            hue_dark[leg_zh] = hue_dark[l1_key]
    return {
        "categories": cats,
        "keys": [c["key"] for c in cats],
        "order": order,
        "hue": hue,
        "hue_dark": hue_dark,
    }


def load_manifest(path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    if not isinstance(m.get("strategies"), list):
        raise ValueError(f"manifest {path} has no 'strategies' list")
    m["strategies"].sort(key=lambda s: s.get("order", 0))
    return m


def load_manifest_safe(path) -> dict[str, Any]:
    """Load manifest or return an empty manifest dict if the file is missing."""
    try:
        return load_manifest(path)
    except FileNotFoundError:
        return {"title": "profiler_rsi", "subtitle": "", "baseline": None, "strategies": []}


def save_manifest(path, manifest: dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(out.parent),
            prefix=f".{out.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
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


def _safe_trace_path(base_dir: Path, trace) -> Path | None:
    if not trace or not isinstance(trace, str) or "\x00" in trace:
        return None
    if Path(trace).is_absolute():
        return None
    try:
        base = Path(base_dir).resolve()
        cand = (base / trace).resolve()
    except (ValueError, OSError):
        return None
    if cand == base or base in cand.parents:
        return cand
    return None


def _norm_rel(base_dir: Path, target: Path) -> str:
    base = Path(base_dir).resolve()
    res = target.resolve()
    if res == base:
        return "."
    return str(res.relative_to(base))


def _trace_kind(trace, base_dir: Path, payload: dict[str, Any] | None = None) -> str:
    if isinstance(payload, dict) and payload.get("trace_kind") in ("nsys", "torch_chrome", "execution_graph_tracker"):
        return str(payload["trace_kind"])
    if isinstance(payload, dict):
        sk = str(((payload.get("observe") or {}).get("summary") or {}).get("source_kind") or "")
        if sk:
            return eg_cache._source_kind_to_trace_kind(sk, trace or "")
    if not trace:
        return "none"
    tp = _safe_trace_path(base_dir, trace)
    if tp is None:
        return "none"
    low = str(trace).lower()
    if low.endswith(".nsys-rep") or low.endswith(".sqlite"):
        return "nsys"
    if low.endswith(".jsonl"):
        return "execution_graph_tracker"
    if low.endswith(".json") or low.endswith(".json.gz"):
        return "torch_chrome"
    if tp.is_dir():
        try:
            entries = list(tp.iterdir())
        except OSError:
            return "none"
        if any(f.is_file() and not f.name.startswith(".") and f.name.lower().endswith(".jsonl") for f in entries):
            return "execution_graph_tracker"
        if any(eg_cache.is_raw_chrome_trace_file(f) for f in entries):
            return "torch_chrome"
        if any(f.is_file() and not f.name.startswith(".") and (f.name.lower().endswith(".nsys-rep") or f.name.lower().endswith(".sqlite")) for f in entries):
            return "nsys"
    return "none"


def _make_discovered_id(rel_path: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", rel_path.strip("./") or "root").strip("_")
    return f"auto:{slug or 'root'}"


def discover_traces(
    base_dir: Path,
    manifest: dict[str, Any] | None = None,
    *,
    cache_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Auto-discover trace sessions & files under ``base_dir`` not already in ``manifest``."""
    base = Path(base_dir).resolve()
    if not base.is_dir():
        return []

    seen_rel: set[str] = set()
    if isinstance(manifest, dict):
        for s in manifest.get("strategies", []):
            tr = s.get("trace")
            if tr:
                tp = _safe_trace_path(base, tr)
                if tp is not None:
                    seen_rel.add(_norm_rel(base, tp))

    discovered: list[dict[str, Any]] = []

    def _add(target: Path, label: str) -> None:
        try:
            rel = _norm_rel(base, target)
        except ValueError:
            return
        if rel in seen_rel:
            return
        seen_rel.add(rel)
        rm = eg_cache.load_run_meta(target)
        cfg = rm.get("config") or rm.get("model_config") or rm.get("topology") or {}
        if not isinstance(cfg, dict):
            cfg = {}
        perf = rm.get("perf") or {}
        if not isinstance(perf, dict):
            perf = {}
        discovered.append({
            "id": _make_discovered_id(rel),
            "label": str(rm.get("label") or rm.get("run_id") or label or rel),
            "sub": str(rm.get("sub") or rm.get("notes") or rel),
            "order": 10000 + len(discovered),
            "config": cfg,
            "perf": perf,
            "trace": rel,
            "source_origin": "discovered",
            "_run_meta": rm,
        })

    def _walk(cur: Path, depth: int) -> None:
        if depth > 4 or not cur.is_dir():
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return

        has_dir_cache = (cur / eg_cache.RSI_DIR_NAME / eg_cache.SUMMARY_NAME).is_file() or (
            cur / eg_cache.DIR_CACHE_NAME
        ).is_file()
        raw_chrome = [e for e in entries if not e.is_symlink() and eg_cache.is_raw_chrome_trace_file(e)]
        raw_nsys = [e for e in entries if e.is_file() and not e.is_symlink() and not e.name.startswith(".") and e.name.lower().endswith(".nsys-rep")]
        raw_sqlite = [
            e for e in entries
            if e.is_file() and not e.is_symlink() and not e.name.startswith(".")
            and e.name != eg_cache.TIMELINE_INDEX_NAME and e.name.lower().endswith(".sqlite")
        ]
        raw_jsonl = [e for e in entries if e.is_file() and not e.is_symlink() and not e.name.startswith(".") and e.name.lower().endswith(".jsonl")]

        nsys_stems = {f.stem for f in raw_nsys}

        is_multi_dir = (
            has_dir_cache
            or len(raw_chrome) >= 2
            or len(raw_nsys) >= 2
            or len(raw_jsonl) >= 2
        )
        if is_multi_dir:
            lbl = f"{cur.name} (multi-rank)" if cur != base else "root (multi-rank)"
            _add(cur, lbl)

        for e in entries:
            if e.is_symlink():
                continue
            if e.is_dir():
                if e.name.startswith(".") or e.name.endswith(".rsi"):
                    continue
                _walk(e, depth + 1)
                continue
            if not e.is_file():
                continue
            if eg_cache.is_overlay_file(e) or e.name.lower().endswith(".rsi-analysis.json"):
                continue
            if eg_cache.is_legacy_cache_file(e) and e.name != eg_cache.DIR_CACHE_NAME:
                raw_name = e.name[: -len(eg_cache.CACHE_SUFFIX)]
                raw_p = e.with_name(raw_name)
                target = raw_p if raw_p.is_file() else e
                _add(target, target.name)
                continue
            if e.name.startswith("."):
                continue
            low = e.name.lower()
            if low.endswith(".nsys-rep"):
                if not is_multi_dir or len(raw_nsys) == 1:
                    _add(e, e.name)
            elif low.endswith(".sqlite"):
                # Skip .sqlite exported from a sibling .nsys-rep to avoid duplicate entries
                if e.stem in nsys_stems:
                    continue
                if not is_multi_dir:
                    _add(e, e.name)
            elif low.endswith(".json.gz") or low.endswith(".jsonl"):
                if eg_cache.is_overlay_file(e):
                    continue
                if not is_multi_dir or e.name in ("rank-0.json.gz", "rank0.json.gz"):
                    _add(e, e.name)

    _walk(base, 0)
    return discovered


def _extract_measured(
    payload: dict[str, Any] | None,
    legacy_an: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, int]:
    """Return ``(measured_kpis, legacy_analysis_view, rank_count)`` from unified or legacy cache."""
    cats_meta = _l1_categories()
    zh_by_key = {c["key"]: c["label_zh"] for c in cats_meta}

    if isinstance(payload, dict):
        ac = eg_cache.ensure_analysis_compat(payload)
        obs = payload.get("observe") if isinstance(payload.get("observe"), dict) else {}
        summ = obs.get("summary") if isinstance(obs.get("summary"), dict) else {}
        kh = obs.get("kernel_hotspots") if isinstance(obs.get("kernel_hotspots"), dict) else {}
        mo = obs.get("module_overlap") if isinstance(obs.get("module_overlap"), dict) else {}
        wo = mo.get("wall_overlap") if isinstance(mo.get("wall_overlap"), dict) else {}
        ranks = summ.get("ranks") if isinstance(summ.get("ranks"), list) else []
        n_ranks = max(1, int(ac.get("rank_count") or len(ranks) or 1))

        total_ms = float(wo.get("span_ms") if wo.get("span_ms") is not None else (ac.get("total_ms") or 0.0))
        span_s = total_ms / 1e3
        if wo:
            idle_ms = float(wo.get("gpu_idle_ms") or 0.0)
            gpu_active_ms = max(0.0, total_ms - idle_ms)
            gpu_busy_pct = float(wo.get("gpu_busy_pct") if wo.get("gpu_busy_pct") is not None else (100.0 * gpu_active_ms / total_ms if total_ms > 0 else 0.0))
            comm_total_ms = float(wo.get("comm_total_union_ms") or 0.0)
            comm_exposed_ms = float(wo.get("comm_only_exposed_ms") or 0.0)
            comm_overlap_pct = float(wo.get("comm_overlap_ratio_pct") or 0.0)
            compute_only_ms = float(wo.get("compute_only_ms") or 0.0)
            compute_comm_overlap_ms = float(wo.get("compute_comm_overlap_ms") or 0.0)
            compute_dma_overlap_ms = float(wo.get("compute_dma_overlap_ms") or 0.0)
            dma_exposed_ms = float(wo.get("dma_only_exposed_ms") or 0.0)
        else:
            gpu_active_ms = float(ac.get("gpu_active_ms") or 0.0)
            gpu_busy_pct = float(ac.get("gpu_busy_pct") or 0.0)
            idle_ms = float(ac.get("idle_ms") or 0.0)
            comm_total_ms = float(ac.get("comm_total_ms") or 0.0)
            comm_exposed_ms = float(ac.get("comm_exposed_ms") or 0.0)
            comm_overlap_pct = float(ac.get("comm_overlap_pct") or 0.0)
            compute_only_ms = float(ac.get("compute_only_ms") or 0.0)
            dma_exposed_ms = float(ac.get("dma_exposed_ms") or 0.0)
            compute_comm_overlap_ms = float(
                ac.get("compute_comm_overlap_ms")
                if ac.get("compute_comm_overlap_ms") is not None
                else max(0.0, comm_total_ms - comm_exposed_ms)
            )
            compute_dma_overlap_ms = float(ac.get("compute_dma_overlap_ms") or 0.0)
        overlap_ms = compute_comm_overlap_ms + compute_dma_overlap_ms
        idle_pct = round(100.0 * idle_ms / total_ms, 2) if total_ms > 0 else round(max(0.0, 100.0 - gpu_busy_pct), 2)
        comm_exposed_pct = round(100.0 * comm_exposed_ms / total_ms, 2) if total_ms > 0 else 0.0

        raw_launches = int(summ.get("kernel_events") or 0)
        launches = max(1, round(raw_launches / n_ranks)) if raw_launches > 0 else 0
        total_kernel_s = float(kh.get("total_kernel_ms") or 0.0) / (1e3 * n_ranks)
        if total_kernel_s <= 0.0 and gpu_active_ms > 0.0:
            total_kernel_s = gpu_active_ms / 1e3
        avg_us = round(1e6 * total_kernel_s / launches, 1) if launches > 0 else 0.0
        distinct = int(kh.get("unique_kernels") or len(ac.get("top_kernels") or []))

        sts = ac.get("streams") if isinstance(ac.get("streams"), list) else []

        def _stream_s(x: dict[str, Any]) -> float:
            if x.get("gpu_time_s") is not None:
                return float(x.get("gpu_time_s") or 0.0)
            return float(x.get("gpu_time_ms") or 0.0) / 1e3

        stream_secs = [_stream_s(x) for x in sts if isinstance(x, dict)]
        busy_sum = sum(stream_secs)
        if busy_sum <= 0.0:
            busy_sum = total_kernel_s
        concurrency = round(busy_sum / span_s, 2) if span_s > 0 else 0.0
        main_stream_s = max(stream_secs, default=total_kernel_s)
        if main_stream_s <= 0.0:
            main_stream_s = total_kernel_s
        main_stream_pct = round(100.0 * main_stream_s / span_s, 1) if span_s > 0 else 0.0

        # Build unified L1 category breakdown (by_category + categories_l1)
        by_category: dict[str, float] = {}
        categories_l1: list[dict[str, Any]] = []
        raw_cats = ac.get("categories") if isinstance(ac.get("categories"), list) else []
        if raw_cats:
            for c in raw_cats:
                if not isinstance(c, dict):
                    continue
                k = str(c.get("key") or "other")
                zh = str(c.get("label_zh") or zh_by_key.get(k, k))
                pct_gpu = float(c.get("pct_of_gpu") or c.get("pct_of_span") or 0.0)
                by_category[zh] = round(pct_gpu, 2)
                categories_l1.append({
                    "key": k,
                    "label_en": str(c.get("label_en") or k),
                    "label_zh": zh,
                    "total_ms": float(c.get("total_ms") or 0.0),
                    "pct_of_span": float(c.get("pct_of_span") or 0.0),
                    "pct_of_gpu": round(pct_gpu, 2),
                    "count": int(c.get("count") or 0),
                })

        # Wall-clock budget (strictly 100%-conserved Venn partition of span_ms)
        pc = (lambda x: round(100.0 * x / total_ms, 2)) if total_ms > 0 else (lambda x: 0.0)
        budget = {
            "compute": pc(compute_only_ms),
            "overlap_comm": pc(compute_comm_overlap_ms),
            "overlap_dma": pc(compute_dma_overlap_ms),
            "exposed_comm": pc(comm_exposed_ms),
            "exposed_dma": pc(dma_exposed_ms),
            "idle": idle_pct,
        }

        top_kernels = []
        for r in (ac.get("top_kernels") or [])[:TOP_KERNELS]:
            if not isinstance(r, dict):
                continue
            raw_cnt = int(r.get("count") or 0)
            active_rk = max(1, int(r.get("active_ranks") or n_ranks))
            pct = r.get("pct_of_gpu")
            if pct is None:
                pct = r.get("pct_of_total_kernel_ms")
            if pct is None:
                pct = r.get("pct_of_total")
            if pct is None:
                pct = r.get("time_pct")
            cat_l1 = str(r.get("l1") or r.get("category_l1") or "")
            cat_zh = str(r.get("label_zh") or r.get("category_zh") or zh_by_key.get(cat_l1) or r.get("category") or "其它")
            avg_u = float(r.get("mean_us") or r.get("avg_us") or 0.0)
            per_rk_ms = r.get("per_rank_ms")
            if per_rk_ms is None:
                tot_k_ms = float(r.get("total_ms") or 0.0)
                per_rk_ms = (tot_k_ms / active_rk) if tot_k_ms > 0 else (raw_cnt * avg_u / (1e3 * active_rk))
            top_kernels.append({
                "name": str(r.get("name") or ""),
                "count": max(1, round(raw_cnt / active_rk)) if raw_cnt > 0 else 0,
                "avg_us": avg_u,
                "per_rank_ms": round(float(per_rk_ms or 0.0), 3),
                "time_pct": float(pct or 0.0),
                "cat": cat_zh,
                "cat_l1": cat_l1,
            })

        measured = {
            "total_ms": round(total_ms, 3),
            "gpu_active_ms": round(gpu_active_ms, 3),
            "gpu_busy_pct": round(gpu_busy_pct, 2),
            "idle_pct": idle_pct,
            "idle_ms": round(idle_ms, 3),
            "comm_total_ms": round(comm_total_ms, 3),
            "comm_exposed_ms": round(comm_exposed_ms, 3),
            "comm_exposed_pct": comm_exposed_pct,
            "comm_overlap_pct": round(comm_overlap_pct, 2),
            "compute_only_ms": round(compute_only_ms, 3),
            "compute_comm_overlap_ms": round(compute_comm_overlap_ms, 3),
            "compute_dma_overlap_ms": round(compute_dma_overlap_ms, 3),
            "overlap_ms": round(overlap_ms, 3),
            "dma_exposed_ms": round(dma_exposed_ms, 3),
            "span_s": round(span_s, 3),
            "gpu_s": round(total_kernel_s, 3),
            "launches": launches,
            "avg_us": avg_us,
            "concurrency": concurrency,
            "distinct": distinct,
            "n_streams": max(1, len(sts)),
            "main_stream_pct": main_stream_pct,
        }
        legacy_view = {
            "idle_pct": idle_pct,
            "exposed_of_span_pct": comm_exposed_pct,
            "comm_exposed_pct": comm_exposed_pct,
            "launches": launches,
            "gpu_s": round(total_kernel_s, 3),
            "distinct": distinct,
            "by_category": by_category,
            "categories_l1": categories_l1,
            "span_s": round(span_s, 2),
            "budget": budget,
            "avg_us": avg_us,
            "concurrency": concurrency,
            "n_streams": max(1, len(sts)),
            "main_stream_pct": main_stream_pct,
            "top_kernels": top_kernels,
        }
        return measured, legacy_view, n_ranks

    if isinstance(legacy_an, dict):
        k = legacy_an.get("kernels") or {}
        ov = legacy_an.get("overlap") or {}
        sp = float(ov.get("span_s") or 0.0)
        total_ms = sp * 1e3
        idle_pct = round(float(ov.get("idle_pct") or 0.0), 2)
        busy_s = float(ov.get("busy_s") or 0.0)
        comm_s = float(ov.get("comm_total_s") or 0.0)
        exp_s = float(ov.get("exposed_s") or 0.0)
        hid_s = float(ov.get("hidden_s") or 0.0)
        comp_s = max(0.0, busy_s - comm_s)
        pc = (lambda x: round(100.0 * x / sp, 2)) if sp > 0 else (lambda x: 0.0)
        by_cat = {c["category"]: c["time_pct"] for c in (k.get("by_category") or []) if isinstance(c, dict)}
        sts = (legacy_an.get("streams") or {}).get("streams") or []
        busy_sum = sum(float(x.get("gpu_time_s") or 0.0) for x in sts if isinstance(x, dict))
        launches = int(k.get("total_count") or 0)
        gpu_s = float(k.get("total_time_s") or 0.0)
        avg_us = round(1e6 * gpu_s / launches, 1) if launches > 0 else 0.0
        concurrency = round(busy_sum / sp, 2) if sp > 0 else 0.0
        main_stream_pct = (
            round(100.0 * max((float(x.get("gpu_time_s") or 0.0) for x in sts if isinstance(x, dict)), default=0.0) / sp, 1)
            if sp > 0
            else 0.0
        )
        measured = {
            "total_ms": round(total_ms, 3),
            "gpu_active_ms": round(busy_s * 1e3, 3),
            "gpu_busy_pct": round(max(0.0, 100.0 - idle_pct), 2),
            "idle_pct": idle_pct,
            "idle_ms": round(total_ms * idle_pct / 100.0, 3),
            "comm_total_ms": round(comm_s * 1e3, 3),
            "comm_exposed_ms": round(exp_s * 1e3, 3),
            "comm_exposed_pct": round(float(ov.get("exposed_of_span_pct") or pc(exp_s)), 2),
            "comm_overlap_pct": round(100.0 * hid_s / comm_s, 2) if comm_s > 0 else 0.0,
            "compute_only_ms": round(comp_s * 1e3, 3),
            "compute_comm_overlap_ms": round(hid_s * 1e3, 3),
            "compute_dma_overlap_ms": 0.0,
            "overlap_ms": round(hid_s * 1e3, 3),
            "dma_exposed_ms": 0.0,
            "span_s": round(sp, 3),
            "gpu_s": round(gpu_s, 3),
            "launches": launches,
            "avg_us": avg_us,
            "concurrency": concurrency,
            "distinct": int(k.get("distinct") or 0),
            "n_streams": len(sts),
            "main_stream_pct": main_stream_pct,
        }
        top_kernels = [
            {
                "name": x["name"],
                "count": x["count"],
                "avg_us": x.get("avg_us", 0),
                "per_rank_ms": round(
                    float(x.get("total_s") or 0.0) * 1e3
                    if x.get("total_s") is not None
                    else float(x.get("count") or 0) * float(x.get("avg_us") or 0.0) / 1e3,
                    3,
                ),
                "time_pct": x["time_pct"],
                "cat": x.get("category") or _classify_name(x["name"]),
            }
            for x in (k.get("by_time") or [])[:TOP_KERNELS]
            if isinstance(x, dict)
        ]
        legacy_view = {
            "idle_pct": idle_pct,
            "exposed_of_span_pct": measured["comm_exposed_pct"],
            "comm_exposed_pct": measured["comm_exposed_pct"],
            "launches": launches,
            "gpu_s": round(gpu_s, 3),
            "distinct": int(k.get("distinct") or 0),
            "by_category": by_cat,
            "categories_l1": [],
            "span_s": round(sp, 2),
            "budget": {
                "compute": pc(comp_s),
                "overlap_comm": pc(hid_s),
                "overlap_dma": 0.0,
                "exposed_comm": pc(exp_s),
                "exposed_dma": 0.0,
                "idle": idle_pct,
            },
            "avg_us": avg_us,
            "concurrency": concurrency,
            "n_streams": len(sts),
            "main_stream_pct": main_stream_pct,
            "top_kernels": top_kernels,
        }
        ranks_list = legacy_an.get("ranks") if isinstance(legacy_an.get("ranks"), list) else []
        return measured, legacy_view, max(1, len(ranks_list))

    return None, None, 0


def _merge_one(
    s: dict[str, Any],
    base_dir: Path,
    with_kernels: bool,
    *,
    cache_root: str | Path | None = None,
    include_payload: bool = False,
) -> dict[str, Any]:
    """Merge a strategy/discovered entry with its non-blocking cached summary -> one unified record."""
    trace = s.get("trace")
    tp = _safe_trace_path(base_dir, trace) if trace else None
    run_meta = s.get("_run_meta") if isinstance(s.get("_run_meta"), dict) else (eg_cache.load_run_meta(tp) if tp is not None and tp.exists() else {})

    cfg = dict(run_meta.get("config") or run_meta.get("model_config") or {})
    if isinstance(s.get("config"), dict):
        cfg.update(s["config"])
    declared = dict(run_meta.get("perf") or {})
    if isinstance(s.get("perf"), dict):
        declared.update(s["perf"])

    status_info = (
        cache.load_summary_nonblocking(tp, cache_root=cache_root)
        if tp is not None
        else {"status": "missing", "payload": None, "legacy_analysis": None, "has_timeline_index": False, "stale": False, "error": None}
    )
    payload = status_info.get("payload")
    legacy_an = status_info.get("legacy_analysis")
    st = status_info["status"]

    tkind = _trace_kind(trace, base_dir, payload)
    indexed = st == "indexed"
    legacy_cache = st == "legacy"
    has_tidx = bool(status_info.get("has_timeline_index"))
    has_execution_graph = payload is not None

    rec: dict[str, Any] = {
        "id": s["id"],
        "name": s.get("label") or s["id"],
        "label": s.get("label") or s["id"],
        "sub": s.get("sub", ""),
        "order": s.get("order", 0),
        "source_origin": s.get("source_origin", "manifest"),
        "target": trace,
        "trace": trace,
        "trace_kind": tkind,
        "rank_count": 0,
        "indexed": indexed,
        "legacy_cache": legacy_cache,
        "stale": bool(status_info.get("stale")),
        "stale_reason": status_info.get("stale_reason"),
        "cache_rev": int(status_info.get("cache_rev") or 0),
        "has_timeline_index": has_tidx,
        "has_trace": False,
        "has_execution_graph": has_execution_graph,
        "run_meta": run_meta,
        "config": cfg,
        "declared": declared,
        "perf": declared,
        "measured": None,
        "flags": [],
        "analysis": None,
    }

    if st == "missing":
        rec["flags"].append("无 trace")
        return rec
    if st == "unindexed":
        rec["has_trace"] = True
        rec["flags"].append("待索引分析")
        rec["analysis"] = {"execution_graph_uncached": True}
        return rec
    if st == "error":
        rec["has_trace"] = bool(tp is not None and tp.exists())
        rec["flags"].append("缓存读取失败")
        rec["analysis"] = {"error": status_info.get("error")}
        return rec

    rec["has_trace"] = True
    measured, legacy_view, n_ranks = _extract_measured(payload, legacy_an)
    rec["rank_count"] = n_ranks
    rec["measured"] = measured
    if legacy_view is not None:
        if not with_kernels:
            legacy_view = {k: v for k, v in legacy_view.items() if k != "top_kernels"}
        rec["analysis"] = legacy_view
        if (legacy_view.get("idle_pct") or 0) >= 35:
            rec["flags"].append("idle 高")
    if legacy_cache:
        rec["flags"].append("旧缓存")
    if include_payload:
        rec["_payload"] = payload
    return rec


def _all_entries(
    manifest: dict[str, Any],
    base_dir: Path,
    *,
    include_discovered: bool = True,
    cache_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    entries = [dict(s, source_origin="manifest") for s in manifest.get("strategies", [])]
    if include_discovered:
        entries.extend(discover_traces(base_dir, manifest, cache_root=cache_root))
    return entries


def _categories_present(records: list[dict[str, Any]]) -> list[str]:
    pal = palette()
    cat_order = pal["order"]
    seen: set[str] = set()
    for r in records:
        an = r.get("analysis")
        if isinstance(an, dict):
            seen.update((an.get("by_category") or {}).keys())
    return [c for c in cat_order if c in seen] + sorted(c for c in seen if c not in cat_order)


def _frame(manifest: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    pal = palette()
    cats = _categories_present(records)
    return {
        "title": manifest.get("title", "策略对比"),
        "subtitle": manifest.get("subtitle", ""),
        "baseline": manifest.get("baseline", records[0]["id"] if records else None),
        "categories": cats,
        "l1_categories": pal["categories"],
        "category_hue": {c: pal["hue"].get(c, "#9ca3af") for c in cats},
        "palette": pal,
        "metrics": [{"key": k, "label": lab, "dir": d, "src": src, "help": hlp}
                    for k, lab, _, d, src, hlp in _METRICS],
        "metric_fmt": {k: f for k, _, f, _, _, _ in _METRICS},
        "config_rows": [{"key": k, "label": lab} for k, lab in _CONFIG_ROWS],
        "strategies": records,
        "items": records,
    }


def _compute_causal_waterfall(base_rec: dict[str, Any], cand_rec: dict[str, Any]) -> dict[str, Any] | None:
    """Compute Execution Graph step-span causal delta waterfall between ``base_rec`` and ``cand_rec``."""
    bm = base_rec.get("measured")
    cm = cand_rec.get("measured")
    if not isinstance(bm, dict) or not isinstance(cm, dict):
        return None

    def _wait_body(rec: dict[str, Any]) -> tuple[float, float]:
        pl = rec.get("_payload")
        if isinstance(pl, dict):
            co = (pl.get("observe") or {}).get("comm_overlap") or {}
            cbk = co.get("comm_by_kind") or {}
            if isinstance(cbk, dict) and cbk:
                wait = sum(float(v.get("barrier_wait_per_rank_ms") or 0.0) for v in cbk.values() if isinstance(v, dict))
                body = sum(float(v.get("comm_body_per_rank_ms") or 0.0) for v in cbk.values() if isinstance(v, dict))
                return wait, body
        m = rec.get("measured") or {}
        return 0.0, float(m.get("comm_exposed_ms") or 0.0)

    b_wait, b_body = _wait_body(base_rec)
    c_wait, c_body = _wait_body(cand_rec)

    def _overlap_ms(m: dict[str, Any]) -> float:
        if m.get("overlap_ms") is not None:
            return float(m.get("overlap_ms") or 0.0)
        tot = float(m.get("total_ms") or 0.0)
        return max(
            0.0,
            tot
            - float(m.get("compute_only_ms") or 0.0)
            - float(m.get("comm_exposed_ms") or 0.0)
            - float(m.get("dma_exposed_ms") or 0.0)
            - float(m.get("idle_ms") or 0.0),
        )

    b_step = float(bm.get("total_ms") or 0.0)
    c_step = float(cm.get("total_ms") or 0.0)
    b_comp = float(bm.get("compute_only_ms") or 0.0)
    c_comp = float(cm.get("compute_only_ms") or 0.0)
    b_ov = _overlap_ms(bm)
    c_ov = _overlap_ms(cm)
    b_ec = float(bm.get("comm_exposed_ms") or 0.0)
    c_ec = float(cm.get("comm_exposed_ms") or 0.0)
    b_dma = float(bm.get("dma_exposed_ms") or 0.0)
    c_dma = float(cm.get("dma_exposed_ms") or 0.0)
    b_idle = float(bm.get("idle_ms") or 0.0)
    c_idle = float(cm.get("idle_ms") or 0.0)
    return {
        "base_id": base_rec["id"],
        "cand_id": cand_rec["id"],
        "base_label": base_rec["label"],
        "cand_label": cand_rec["label"],
        "base_step_ms": round(b_step, 3),
        "cand_step_ms": round(c_step, 3),
        "delta_step_ms": round(c_step - b_step, 3),
        "delta_compute_ms": round(c_comp - b_comp, 3),
        "delta_overlap_ms": round(c_ov - b_ov, 3),
        "delta_exposed_comm_ms": round(c_ec - b_ec, 3),
        "delta_dma_ms": round(c_dma - b_dma, 3),
        "delta_idle_ms": round(c_idle - b_idle, 3),
        "delta_comm_wait_ms": round(c_wait - b_wait, 3),
        "delta_comm_body_ms": round(c_body - b_body, 3),
    }


def _compute_category_diffs(base_rec: dict[str, Any], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cats = _l1_categories()
    rows = []
    for c in cats:
        key = c["key"]
        zh = c["label_zh"]
        vals: dict[str, dict[str, float]] = {}
        any_nz = False
        for r in records:
            an = r.get("analysis") or {}
            l1_list = an.get("categories_l1") or []
            found = next((x for x in l1_list if x.get("key") == key), None)
            if found is not None:
                ms = float(found.get("total_ms") or 0.0)
                pct = float(found.get("pct_of_gpu") or 0.0)
            else:
                pct = float((an.get("by_category") or {}).get(zh) or 0.0)
                ms = 0.0
            if ms > 0 or pct > 0:
                any_nz = True
            vals[r["id"]] = {"ms": round(ms, 3), "pct": round(pct, 2)}
        if any_nz:
            b_val = vals.get(base_rec["id"], {"ms": 0.0, "pct": 0.0})
            rows.append({
                "key": key,
                "label_en": c["label_en"],
                "label_zh": zh,
                "color_light": c["color_light"],
                "color_dark": c["color_dark"],
                "base_ms": b_val["ms"],
                "base_pct": b_val["pct"],
                "values": vals,
            })
    return rows


def build_comparison(
    manifest: dict[str, Any],
    base_dir,
    ids=None,
    *,
    base_id: str | None = None,
    include_discovered: bool = True,
    cache_root: str | Path | None = None,
) -> dict[str, Any]:
    base_path = Path(base_dir)
    all_strats = _all_entries(manifest, base_path, include_discovered=include_discovered, cache_root=cache_root)
    if ids:
        order = {i: n for n, i in enumerate(ids)}
        # Allow matching by id OR by target rel_path
        matched = []
        seen_ids: set[str] = set()
        by_id = {s["id"]: s for s in all_strats}
        by_target = {s.get("trace"): s for s in all_strats if s.get("trace")}
        for wanted in ids:
            cand = by_id.get(wanted) or by_target.get(wanted)
            if cand is not None and cand["id"] not in seen_ids:
                seen_ids.add(cand["id"])
                matched.append(cand)
        strat = matched
    else:
        strat = all_strats

    records = [_merge_one(s, base_path, with_kernels=True, cache_root=cache_root, include_payload=True) for s in strat]
    frame = _frame(manifest, records)

    # Resolve baseline record
    chosen_base_id = base_id if (base_id and any(r["id"] == base_id for r in records)) else (
        frame["baseline"] if any(r["id"] == frame["baseline"] for r in records) else (records[0]["id"] if records else None)
    )
    frame["baseline"] = chosen_base_id
    base_rec = next((r for r in records if r["id"] == chosen_base_id), records[0] if records else None)

    waterfalls: dict[str, dict[str, Any]] = {}
    execution_graph_compares: dict[str, dict[str, Any]] = {}
    primary_waterfall = None
    primary_execution_graph_compare = None
    if base_rec is not None:
        base_pl = base_rec.get("_payload")
        for r in records:
            if r["id"] == base_rec["id"]:
                continue
            wf = _compute_causal_waterfall(base_rec, r)
            if wf is not None:
                waterfalls[r["id"]] = wf
                if primary_waterfall is None:
                    primary_waterfall = wf
            cand_pl = r.get("_payload")
            if isinstance(base_pl, dict) and isinstance(cand_pl, dict):
                mc = eg_passes.compare_observations(
                    base_pl.get("observe") or {},
                    cand_pl.get("observe") or {},
                )
                execution_graph_compares[r["id"]] = mc
                if primary_execution_graph_compare is None:
                    primary_execution_graph_compare = mc
        frame["category_diffs"] = _compute_category_diffs(base_rec, records)
    else:
        frame["category_diffs"] = []

    frame["causal_waterfall"] = primary_waterfall
    frame["causal_waterfalls"] = waterfalls
    frame["execution_graph_compare"] = primary_execution_graph_compare
    frame["execution_graph_compares"] = execution_graph_compares

    # Strip heavy internal _payload before returning JSON
    for r in records:
        r.pop("_payload", None)
    return frame


def library(
    manifest: dict[str, Any],
    base_dir,
    *,
    include_discovered: bool = True,
    cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Unified non-blocking library list merging manifest + auto-discovered traces."""
    base_path = Path(base_dir)
    entries = _all_entries(manifest, base_path, include_discovered=include_discovered, cache_root=cache_root)
    records = [_merge_one(s, base_path, with_kernels=False, cache_root=cache_root) for s in entries]
    return _frame(manifest, records)


def exp(
    manifest: dict[str, Any],
    base_dir,
    exp_id: str | None = None,
    *,
    target: str | None = None,
    include_discovered: bool = True,
    cache_root: str | Path | None = None,
    include_summary: bool = False,
) -> dict[str, Any] | None:
    """Resolve one experiment by manifest ID, auto-discovered ID, or relative ``target`` path."""
    base_path = Path(base_dir)
    entries = _all_entries(manifest, base_path, include_discovered=include_discovered, cache_root=cache_root)
    found: dict[str, Any] | None = None
    if exp_id:
        for s in entries:
            if s["id"] == exp_id:
                found = s
                break
        if found is None:
            # Also match exp_id directly as relative trace path
            tp = _safe_trace_path(base_path, exp_id)
            if tp is not None:
                norm = _norm_rel(base_path, tp)
                for s in entries:
                    if s.get("trace") == norm:
                        found = s
                        break
                if found is None and (tp.exists() or eg_cache.find_existing_cache_path(tp, cache_root=cache_root)[0] is not None):
                    found = {
                        "id": exp_id,
                        "label": tp.name or norm,
                        "sub": norm,
                        "trace": norm,
                        "source_origin": "discovered",
                        "config": {},
                        "perf": {},
                    }
    elif target:
        tp = _safe_trace_path(base_path, target)
        if tp is not None:
            norm = _norm_rel(base_path, tp)
            for s in entries:
                if s.get("trace") == norm:
                    found = s
                    break
            if found is None and (tp.exists() or eg_cache.find_existing_cache_path(tp, cache_root=cache_root)[0] is not None):
                found = {
                    "id": _make_discovered_id(norm),
                    "label": tp.name or norm,
                    "sub": norm,
                    "trace": norm,
                    "source_origin": "discovered",
                    "config": {},
                    "perf": {},
                }
    if found is None:
        return None
    rec = _merge_one(found, base_path, with_kernels=True, cache_root=cache_root, include_payload=include_summary)
    if include_summary:
        payload = rec.pop("_payload", None)
        rec["summary"] = payload
    return rec


def add_strategy(manifest_path, entry: dict) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError("entry must be a JSON object")
    m = load_manifest_safe(manifest_path)
    eid = entry.get("id")
    if not isinstance(eid, str) or not eid.strip():
        raise ValueError("entry.id required")
    entry["id"] = eid.strip()
    if any(s["id"] == entry["id"] for s in m["strategies"]):
        raise ValueError(f"id '{entry['id']}' already exists")
    entry.setdefault("order", max((s.get("order", 0) for s in m["strategies"]), default=-1) + 1)
    m["strategies"].append(entry)
    save_manifest(manifest_path, m)
    return m


def remove_strategy(manifest_path, exp_id: str) -> dict[str, Any]:
    m = load_manifest(manifest_path)
    n = len(m["strategies"])
    m["strategies"] = [s for s in m["strategies"] if s["id"] != exp_id]
    if len(m["strategies"]) == n:
        raise ValueError(f"id '{exp_id}' not found")
    if m.get("baseline") == exp_id and m["strategies"]:
        m["baseline"] = m["strategies"][0]["id"]
    save_manifest(manifest_path, m)
    return m


def _classify_name(n: str) -> str:
    try:
        from profiler_rsi import taxonomy

        return taxonomy.l1_to_zh(taxonomy.classify_kernel_l1(n))
    except Exception:
        pass
    try:
        from profiler_rsi.analyze import _classify

        return _classify(n)
    except Exception:
        return "其它"
