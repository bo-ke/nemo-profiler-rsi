"""analyze_all(trace) — run the fixed analysis engine over one trace (or a rank
session directory), cache the result JSON next to it, return it.

Single-file trace: overlap + kernels + streams (on its .sqlite) + traceshot info/gaps.
Directory (rank session): traceshot info/imbalance/gaps on the whole session, plus
overlap/kernels/streams on rank0 as the representative (avoids converting 8× to sqlite).
"""

import json
from pathlib import Path

from profiler_rsi import analyze, tools
from profiler_rsi.mgraph import cache as mgraph_cache


def _is_chrome_or_mgraph(trace: Path) -> bool:
    if mgraph_cache.is_cache_file(trace):
        return True
    if trace.is_file():
        nm = trace.name.lower()
        return nm.endswith(".json") or nm.endswith(".json.gz") or nm.endswith(".jsonl")
    if trace.is_dir():
        has_nsys = any(trace.glob("*.nsys-rep")) or any(trace.glob("*.sqlite"))
        if has_nsys:
            return False
        if (trace / mgraph_cache.DIR_CACHE_NAME).is_file():
            return True
        return any(
            f.is_file() and (f.name.endswith(".json") or f.name.endswith(".json.gz"))
            for f in trace.iterdir()
        )
    return False


_MGRAPH_CAT_MAP = {
    "QSA/Attn": "注意力",
    "Comm": "MoE a2a 通信",
    "GEMM/FP8": "GEMM",
    "Elementwise/Mem": "elementwise/copy",
    "Memcpy_DtoH": "elementwise/copy",
    "Memcpy_HtoD": "elementwise/copy",
    "Memcpy_DtoD": "elementwise/copy",
    "Memset": "elementwise/copy",
    "GDN/FLA": "MLA/rope/permute",
    "MoE": "MLA/rope/permute",
    "Norm": "norm",
    "CrossEntropy": "cross entropy",
}


def mgraph_to_analysis_dict(payload: dict, trace_name: str = "") -> dict:
    """Adapt an ``mgraph.v1`` cache payload into the legacy ``.rsi-analysis.json`` shape."""
    obs = payload.get("observe") or {}
    summ = obs.get("summary") or {}
    hs = obs.get("host_submission_stalls") or {}
    co = obs.get("comm_overlap") or {}
    kh = obs.get("kernel_hotspots") or {}
    ranks = summ.get("ranks") or [0]
    n_ranks = max(1, len(ranks))

    span_s = float(summ.get("step_span_ms") or 0.0) / 1e3
    busy_pct = float(hs.get("gpu_busy_pct") or 0.0)
    idle_pct = round(max(0.0, 100.0 - busy_pct), 2) if hs.get("applicable") else 0.0
    busy_s = span_s * (1.0 - idle_pct / 100.0)

    comm_rec = (co.get("comm_by_kind") or {}).get("Comm")
    if not comm_rec and isinstance(co.get("comm_by_kind"), dict) and co["comm_by_kind"]:
        comm_rec = next(iter(co["comm_by_kind"].values()))
    comm_raw_s = float((comm_rec or {}).get("raw_per_rank_ms") or 0.0) / 1e3
    exposed_s = float(co.get("total_exposed_comm_ms") or 0.0) / 1e3
    hidden_s = float((comm_rec or {}).get("covered_per_rank_ms") or 0.0) / 1e3
    exposed_of_span_pct = round(100.0 * exposed_s / span_s, 2) if span_s > 0 else 0.0

    # Kernel breakdown (per-rank normalized)
    hotspots = kh.get("hotspots") or []
    total_kernel_s = float(kh.get("total_kernel_ms") or 0.0) / (1e3 * n_ranks)
    total_launches = int(summ.get("kernel_events") or 0) // n_ranks

    cat_ms: dict[str, float] = {}
    for row in hotspots:
        c = _MGRAPH_CAT_MAP.get(str(row.get("category") or ""), "其它")
        cat_ms[c] = cat_ms.get(c, 0.0) + float(row.get("per_rank_ms") or 0.0)
    sum_hot_ms = sum(cat_ms.values())
    rem_ms = max(0.0, total_kernel_s * 1e3 - sum_hot_ms)
    if rem_ms > 0.1:
        cat_ms["其它"] = cat_ms.get("其它", 0.0) + rem_ms
    denom_ms = max(sum(cat_ms.values()), 1e-6)
    by_category = [
        {"category": c, "time_pct": round(100.0 * v / denom_ms, 2)}
        for c, v in sorted(cat_ms.items(), key=lambda kv: kv[1], reverse=True)
    ]
    by_time = [
        {
            "name": str(r.get("name") or ""),
            "count": int(r.get("count") or 0) // n_ranks,
            "avg_us": float(r.get("mean_us") or 0.0),
            "time_pct": float(r.get("pct_of_total") or 0.0),
            "category": _MGRAPH_CAT_MAP.get(str(r.get("category") or ""), "其它"),
        }
        for r in hotspots[:20]
    ]

    return {
        "trace": trace_name or (payload.get("title") or ""),
        "session": n_ranks > 1,
        "source_engine": "mgraph",
        "overlap": {
            "span_s": round(span_s, 3),
            "busy_s": round(busy_s, 3),
            "idle_pct": idle_pct,
            "comm_total_s": round(comm_raw_s, 3),
            "exposed_s": round(exposed_s, 3),
            "hidden_s": round(hidden_s, 3),
            "exposed_of_span_pct": exposed_of_span_pct,
        },
        "kernels": {
            "total_count": total_launches,
            "total_time_s": round(total_kernel_s, 3),
            "distinct": int(kh.get("unique_kernels") or len(hotspots)),
            "by_category": by_category,
            "by_time": by_time,
        },
        "streams": {
            "streams": [{"stream": "gpu_total", "gpu_time_s": round(total_kernel_s, 3)}],
        },
    }


def cache_path(trace: Path) -> Path:
    trace = Path(trace)
    if trace.is_dir():
        return trace / ".rsi-analysis.json"
    return trace.with_name(trace.name + ".rsi-analysis.json")


def _src_mtime(trace: Path) -> float:
    trace = Path(trace)
    if trace.is_dir():
        files = (
            list(trace.glob("*.nsys-rep"))
            + list(trace.glob("*.sqlite"))
            + [
                f for f in trace.iterdir()
                if f.is_file()
                and not mgraph_cache.is_cache_file(f)
                and (f.name.endswith(".json") or f.name.endswith(".json.gz"))
            ]
        )
        return max((f.stat().st_mtime for f in files), default=0.0)
    return trace.stat().st_mtime


def is_fresh(trace) -> bool:
    trace = Path(trace)
    if _is_chrome_or_mgraph(trace):
        cp = mgraph_cache.default_cache_path(trace)
        if mgraph_cache.is_cache_file(trace):
            return trace.is_file()
        return mgraph_cache.is_cache_fresh(cp, trace) is not None
    cp = cache_path(trace)
    return cp.exists() and cp.stat().st_mtime >= _src_mtime(trace)


def analyze_all(trace, force: bool = False) -> dict:
    trace = Path(trace)
    if _is_chrome_or_mgraph(trace):
        if mgraph_cache.is_cache_file(trace):
            return mgraph_to_analysis_dict(mgraph_cache.load_cache(trace), trace.name)
        mcp = mgraph_cache.default_cache_path(trace)
        cached = None if force else mgraph_cache.is_cache_fresh(mcp, trace)
        if cached is not None:
            return mgraph_to_analysis_dict(cached, trace.name)
        from profiler_rsi.mgraph import cli as mgraph_cli

        inst = mgraph_cli.load_auto(trace)
        payload = mgraph_cache.build_cache_payload(inst, trace_path=trace)
        try:
            mgraph_cache.save_cache(payload, mcp)
        except OSError:
            pass
        return mgraph_to_analysis_dict(payload, trace.name)
    cp = cache_path(trace)
    if not force and is_fresh(trace):
        return json.loads(cp.read_text())
    res = _compute(trace)
    try:
        cp.write_text(json.dumps(res))
    except Exception as e:
        res["_cache_write_error"] = str(e)
    return res


def _compute(trace: Path) -> dict:
    res = {"trace": trace.name, "session": trace.is_dir()}
    if trace.is_dir():
        reps = sorted(trace.glob("*.nsys-rep"))
        res["ranks"] = [r.name for r in reps]
        res["traceshot"] = {sub: tools.traceshot(sub, trace) for sub in ("info", "imbalance", "gaps")}
        if reps:
            res["representative"] = reps[0].name
            try:
                sq = str(tools.ensure_sqlite(reps[0]))
                res["overlap"] = analyze.overlap(sq)
                res["kernels"] = analyze.kernels(sq)
                res["streams"] = analyze.streams(sq)
            except Exception as e:
                res["analyze_error"] = str(e)
    else:
        try:
            sq = str(tools.ensure_sqlite(trace))
            res["overlap"] = analyze.overlap(sq)
            res["kernels"] = analyze.kernels(sq)
            res["streams"] = analyze.streams(sq)
        except Exception as e:
            res["analyze_error"] = str(e)
        res["traceshot"] = {sub: tools.traceshot(sub, trace) for sub in ("info", "gaps")}
    return res
