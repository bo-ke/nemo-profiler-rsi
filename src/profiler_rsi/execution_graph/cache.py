"""Unified on-disk cache (``.rsi/summary.json`` + ``.rsi/timeline.sqlite``) for Execution Graph & profiler_rsi.

Layout:
- Multi-rank / session directory ``<dir>`` -> ``<dir>/.rsi/{summary.json, timeline.sqlite}``
- Single trace file ``<dir>/<name>``       -> ``<dir>/.<name>.rsi/{summary.json, timeline.sqlite}``
- Read-only / explicit ``--cache-dir``     -> ``<cache_dir>/<slug>_<hash>.rsi/{summary.json, timeline.sqlite}``

Backward-compatible reader also loads legacy ``*.execution_graph.json`` / ``.execution_graph.json`` (``execution_graph.v1``/``execution_graph.v2``).
Pure Python stdlib (zero external dependencies).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable

from profiler_rsi.execution_graph.ir import ExecutionInstance
from profiler_rsi.execution_graph import passes, simulate

SCHEMA_VERSION = "rsi.v3"
CACHE_REV = 5  # Monotonic cache content revision; bump whenever summary/execution_graph_view/passes add fields
EXECUTION_GRAPH_VERSION = "3.0"
SUPPORTED_SCHEMA_VERSIONS = frozenset({"execution_graph.v1", "execution_graph.v2", "rsi.v3"})
REQUIRED_OBSERVE_KEYS = (
    "summary",
    "critical_path",
    "comm_overlap",
    "timeline_buckets",
    "module_overlap",
    "overlap_swimlane",
    "execution_graph_view",
)

# Unified hidden cache directory layout
RSI_DIR_NAME = ".rsi"
SUMMARY_NAME = "summary.json"
TIMELINE_INDEX_NAME = "timeline.sqlite"

# Legacy sidecar cache names (kept for read fallback & auxiliary filtering)
CACHE_SUFFIX = ".execution_graph.json"
DIR_CACHE_NAME = ".execution_graph.json"

_NON_TRACE_JSON_NAMES = frozenset({"run_meta.json", "manifest.json", "summary.json"})


def has_cache_name(path: str | Path) -> bool:
    p = Path(path)
    name = p.name
    if name == DIR_CACHE_NAME or name.endswith(CACHE_SUFFIX):
        return True
    if name == SUMMARY_NAME and (p.parent.name == RSI_DIR_NAME or p.parent.name.endswith(".rsi")):
        return True
    return False


def is_legacy_cache_file(path: str | Path) -> bool:
    p = Path(path)
    return p.is_file() and (p.name == DIR_CACHE_NAME or p.name.endswith(CACHE_SUFFIX))


def is_cache_file(path: str | Path) -> bool:
    p = Path(path)
    return p.is_file() and has_cache_name(p)


def is_overlay_file(path: str | Path) -> bool:
    name = Path(path).name
    low = name.lower()
    return (
        low.startswith(".execution-graph-overlay")
        or ".execution-graph-overlay." in low
        or low.endswith(".execution-graph-overlay.json")
        or low.endswith(".execution-graph-overlay.json.gz")
    )


def is_raw_chrome_trace_file(path: str | Path) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    name = p.name
    low = name.lower()
    if name.startswith("."):
        return False
    if low in _NON_TRACE_JSON_NAMES or low.endswith(".run_meta.json"):
        return False
    if has_cache_name(p) or is_overlay_file(p) or low.endswith(".rsi-analysis.json"):
        return False
    return low.endswith(".json") or low.endswith(".json.gz")


def _safe_slug(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name or "trace").strip("._")
    return (cleaned or "trace")[:48]


def inplace_rsi_dir(trace_path: str | Path) -> Path:
    p = Path(trace_path)
    if has_cache_name(p):
        if p.name == SUMMARY_NAME:
            return p.parent
        # Legacy .execution_graph.json -> sibling .rsi dir
        if p.name == DIR_CACHE_NAME:
            return p.parent / RSI_DIR_NAME
        raw_name = p.name[: -len(CACHE_SUFFIX)]
        return p.parent / f".{raw_name}.rsi"
    if p.is_dir():
        return p / RSI_DIR_NAME
    return p.parent / f".{p.name}.rsi"


def fallback_rsi_dir(trace_path: str | Path, *, cache_root: str | Path | None = None) -> Path:
    p = Path(trace_path)
    env_root = os.environ.get("PROFILER_RSI_CACHE_DIR", "").strip()
    base = Path(cache_root) if cache_root else (Path(env_root) if env_root else (Path.home() / ".cache" / "profiler_rsi"))
    try:
        resolved = str(p.resolve())
    except OSError:
        resolved = str(p)
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    return base / f"{_safe_slug(p.name)}_{digest}.rsi"


def legacy_cache_path(trace_path: str | Path) -> Path:
    p = Path(trace_path)
    if p.name == DIR_CACHE_NAME or p.name.endswith(CACHE_SUFFIX):
        return p
    if p.is_dir():
        return p / DIR_CACHE_NAME
    return Path(f"{p}{CACHE_SUFFIX}")


def default_cache_path(trace_path: str | Path, *, cache_root: str | Path | None = None) -> Path:
    """Return canonical unified cache summary path (``.rsi/summary.json``)."""
    p = Path(trace_path)
    if has_cache_name(p):
        return p
    if cache_root:
        return fallback_rsi_dir(p, cache_root=cache_root) / SUMMARY_NAME
    return inplace_rsi_dir(p) / SUMMARY_NAME


def timeline_index_path(trace_path: str | Path, *, cache_root: str | Path | None = None) -> Path:
    """Return canonical SQLite R-Tree timeline index path (``.rsi/timeline.sqlite``)."""
    p = Path(trace_path)
    if cache_root:
        return fallback_rsi_dir(p, cache_root=cache_root) / TIMELINE_INDEX_NAME
    return inplace_rsi_dir(p) / TIMELINE_INDEX_NAME


def find_existing_cache_path(
    trace_path: str | Path,
    *,
    cache_root: str | Path | None = None,
) -> tuple[Path | None, bool]:
    """Locate an existing cache for ``trace_path``: ``(path, is_legacy)``."""
    p = Path(trace_path)
    if is_cache_file(p):
        return p, is_legacy_cache_file(p)
    if has_cache_name(p):
        return None, False

    # 1. Explicit cache_root if provided
    if cache_root:
        c = fallback_rsi_dir(p, cache_root=cache_root) / SUMMARY_NAME
        if c.is_file():
            return c, False

    # 2. In-place unified .rsi/summary.json
    inplace = inplace_rsi_dir(p) / SUMMARY_NAME
    if inplace.is_file():
        return inplace, False

    # 3. Default fallback ~/.cache/profiler_rsi/
    fb = fallback_rsi_dir(p, cache_root=None) / SUMMARY_NAME
    if fb.is_file():
        return fb, False

    # 4. Legacy .execution_graph.json sidecar fallback
    leg = legacy_cache_path(p)
    if leg.is_file():
        return leg, True

    return None, False


def find_timeline_index_path(
    trace_path: str | Path,
    *,
    cache_root: str | Path | None = None,
) -> Path | None:
    """Locate an existing ``timeline.sqlite`` index for ``trace_path``, or ``None``."""
    p = Path(trace_path)
    candidates: list[Path] = []
    if p.name == SUMMARY_NAME and p.is_file():
        candidates.append(p.with_name(TIMELINE_INDEX_NAME))
    if cache_root:
        candidates.append(fallback_rsi_dir(p, cache_root=cache_root) / TIMELINE_INDEX_NAME)
    candidates.append(inplace_rsi_dir(p) / TIMELINE_INDEX_NAME)
    candidates.append(fallback_rsi_dir(p, cache_root=None) / TIMELINE_INDEX_NAME)
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
        except OSError:
            continue
    return None


def _resolve_writable_rsi_dir(trace_path: str | Path, *, cache_root: str | Path | None = None) -> Path:
    """Return a writable ``.rsi`` cache directory, falling back on read-only source roots."""
    if cache_root:
        d = fallback_rsi_dir(trace_path, cache_root=cache_root)
        d.mkdir(parents=True, exist_ok=True)
        return d
    inplace = inplace_rsi_dir(trace_path)
    try:
        inplace.mkdir(parents=True, exist_ok=True)
        if os.access(str(inplace), os.W_OK):
            return inplace
    except OSError:
        pass
    fb = fallback_rsi_dir(trace_path, cache_root=None)
    fb.mkdir(parents=True, exist_ok=True)
    return fb


def load_run_meta(trace_path: str | Path) -> dict[str, Any]:
    """Read sibling ``run_meta.json`` if present; fail-open returning ``{}``."""
    p = Path(trace_path)
    candidates: list[Path] = []
    if p.is_dir():
        candidates.append(p / "run_meta.json")
        if p.name in ("torch_profile", "nsys_profile", "profiles", "traces"):
            candidates.append(p.parent / "run_meta.json")
    else:
        candidates.append(p.parent / f"{p.stem}.run_meta.json")
        candidates.append(p.parent / "run_meta.json")
    for cand in candidates:
        try:
            if cand.is_file():
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            continue
    return {}


def _source_kind_to_trace_kind(source_kind: str, trace_path: str | Path = "") -> str:
    sk = (source_kind or "").lower()
    if "nsys" in sk or "sqlite" in sk:
        return "nsys"
    if "chrome" in sk or "torch" in sk:
        return "torch_chrome"
    if "tracker" in sk or "jsonl" in sk:
        return "execution_graph_tracker"
    low = str(trace_path).lower()
    if low.endswith(".nsys-rep") or low.endswith(".sqlite"):
        return "nsys"
    if low.endswith(".jsonl"):
        return "execution_graph_tracker"
    if low.endswith(".json") or low.endswith(".json.gz"):
        return "torch_chrome"
    return "torch_chrome"


def _source_fingerprint(trace_path: str | Path) -> dict[str, Any]:
    p = Path(trace_path)
    if p.is_dir():
        # Match load_auto directory precedence: .jsonl -> Chrome .json[.gz] -> .nsys-rep -> .sqlite
        try:
            entries = sorted(p.iterdir())
        except OSError:
            return {"is_dir": True, "file_count": 0, "total_bytes": 0, "max_mtime_ns": 0, "file_names": []}
        jsonls = [f for f in entries if f.is_file() and not f.name.startswith(".") and f.name.lower().endswith(".jsonl")]
        if jsonls:
            files = jsonls
        else:
            chrome = [f for f in entries if is_raw_chrome_trace_file(f)]
            if chrome:
                files = chrome
            else:
                nsys_reps = [f for f in entries if f.is_file() and not f.name.startswith(".") and f.name.lower().endswith(".nsys-rep")]
                if nsys_reps:
                    files = nsys_reps
                else:
                    files = [
                        f for f in entries
                        if f.is_file()
                        and not f.name.startswith(".")
                        and f.name != TIMELINE_INDEX_NAME
                        and f.name.lower().endswith(".sqlite")
                    ]
        total_bytes = sum(f.stat().st_size for f in files)
        max_mtime = max((f.stat().st_mtime_ns for f in files), default=0)
        return {
            "is_dir": True,
            "file_count": len(files),
            "total_bytes": total_bytes,
            "max_mtime_ns": max_mtime,
            "file_names": [f.name for f in files],
        }
    if p.is_file():
        st = p.stat()
        return {
            "is_dir": False,
            "file_count": 1,
            "total_bytes": st.st_size,
            "max_mtime_ns": st.st_mtime_ns,
            "file_names": [p.name],
        }
    return {"is_dir": False, "file_count": 0, "total_bytes": 0, "max_mtime_ns": 0, "file_names": []}


def _select_what_if_presets(obs: dict[str, Any], rank_count: int) -> list[tuple[str, str, simulate.TransformFn]]:
    """Derive 4-5 high-signal, trace-adaptive what-if presets from ``observe()``."""
    presets: list[tuple[str, str, simulate.TransformFn]] = []

    comm = obs.get("comm_overlap") or {}
    memcpy_map = comm.get("memcpy_by_kind") or {}
    d2h_exp = float((memcpy_map.get("Memcpy_DtoH") or {}).get("exposed_per_rank_ms") or 0.0)
    h2d_exp = float((memcpy_map.get("Memcpy_HtoD") or {}).get("exposed_per_rank_ms") or 0.0)
    comm_exp = float(comm.get("total_exposed_comm_ms") or 0.0)

    if d2h_exp >= 5.0:
        presets.append((
            "Hide exposed Memcpy_DtoH (85%)",
            "hide(Memcpy_DtoH@0.85)",
            simulate.hide_comm_or_memcpy("Memcpy_DtoH", overlap_ratio=0.85),
        ))
    if h2d_exp >= 5.0:
        presets.append((
            "Hide exposed Memcpy_HtoD (85%)",
            "hide(Memcpy_HtoD@0.85)",
            simulate.hide_comm_or_memcpy("Memcpy_HtoD", overlap_ratio=0.85),
        ))
    if comm_exp >= 10.0:
        presets.append((
            "Overlap 50% exposed Comm",
            "hide(Comm@0.50)",
            simulate.hide_comm_or_memcpy("Comm", overlap_ratio=0.50),
        ))
        presets.append((
            "Speed up Comm transfer 30%",
            "scale(Comm*0.70)",
            simulate.scale_op_kind("Comm", 0.70),
        ))

    # Pick top-2 compute hotspot kernels (excluding Comm/Memcpy/Memset) for -30% kernel speedup
    hotspots = (obs.get("kernel_hotspots") or {}).get("hotspots") or []
    compute_picked = 0
    for row in hotspots:
        if compute_picked >= 2:
            break
        cat = str(row.get("category") or "")
        name = str(row.get("name") or "")
        if not name or cat in ("Comm", "Memcpy_DtoH", "Memcpy_HtoD", "Memcpy_DtoD", "Memset"):
            continue
        short = name if len(name) <= 38 else name[:35] + "..."
        presets.append((
            f"Speed up {short} (-30%)",
            f"scale_kernel({short}*0.70)",
            simulate.scale_kernel_pattern(re.escape(name), 0.70),
        ))
        compute_picked += 1

    # Fallback when trace has no KernelIR (e.g. EventTracker JSONL)
    if not presets:
        cp_kinds = (obs.get("critical_path") or {}).get("kind_shares") or {}
        for kind, _row in list(cp_kinds.items())[:3]:
            presets.append((
                f"Speed up {kind} (-30%)",
                f"scale({kind}*0.70)",
                simulate.scale_op_kind(kind, 0.70),
            ))

    if rank_count > 1:
        cp_kinds = (obs.get("critical_path") or {}).get("kind_shares") or {}
        if "MoE" in cp_kinds:
            presets.append((
                "Equalize MoE load across EP",
                "equalize(MoE,scope=ep)",
                simulate.equalize_group("MoE", scope="ep"),
            ))

    return presets[:6]


def run_what_if_presets(
    inst: ExecutionInstance,
    obs: dict[str, Any],
    *,
    max_drift_pct: float = 0.5,
) -> list[dict[str, Any]]:
    """Run trace-adaptive what-if presets safely; returns sorted list by ``saved_ms``."""
    ranks = (obs.get("summary") or {}).get("ranks") or []
    presets = _select_what_if_presets(obs, rank_count=len(ranks))
    results: list[dict[str, Any]] = []
    for label, spec, fn in presets:
        try:
            rep = simulate.symmetric_experiment(
                inst,
                candidate_transform=fn,
                metric="step_end_us",
                max_drift_pct=max_drift_pct,
            )
            results.append(
                {
                    "label": label,
                    "transform": spec,
                    "saved_ms": rep["saved_ms"],
                    "delta_pct": rep["delta_pct"],
                    "estimated_mfu_relative_gain_pct": rep["estimated_mfu_relative_gain_pct"],
                    "self_consistency_drift_pct": rep["self_consistency_drift_pct"],
                    "baseline_ms": round(float(rep["baseline_value"]) / 1e3, 3),
                    "candidate_ms": round(float(rep["candidate_value"]) / 1e3, 3),
                    "ok": True,
                }
            )
        except Exception as exc:  # pragma: no cover - defensive guard for noisy traces
            results.append(
                {
                    "label": label,
                    "transform": spec,
                    "saved_ms": 0.0,
                    "delta_pct": 0.0,
                    "estimated_mfu_relative_gain_pct": 0.0,
                    "self_consistency_drift_pct": None,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    results.sort(key=lambda r: float(r.get("saved_ms") or 0.0), reverse=True)
    return results


def _fallback_build_analysis_compat(obs: dict[str, Any]) -> dict[str, Any]:
    """Fallback ``analysis_compat`` builder if ``passes.build_analysis_compat`` is unavailable."""
    summ = obs.get("summary") or {}
    hs = obs.get("host_submission_stalls") or {}
    co = obs.get("comm_overlap") or {}
    kh = obs.get("kernel_hotspots") or {}
    mo = obs.get("module_overlap") or {}
    wo = mo.get("wall_overlap") if isinstance(mo.get("wall_overlap"), dict) else {}
    ranks = summ.get("ranks") or [0]
    n_ranks = max(1, len(ranks))

    total_ms = float(wo.get("span_ms") if wo.get("span_ms") is not None else (summ.get("step_span_ms") or 0.0))
    if wo:
        idle_ms = float(wo.get("gpu_idle_ms") or 0.0)
        gpu_active_ms = max(0.0, total_ms - idle_ms)
        compute_only_ms = float(wo.get("compute_only_ms") or 0.0)
        comm_exposed_ms = float(wo.get("comm_only_exposed_ms") or 0.0)
        comm_overlap_ms = float(wo.get("compute_comm_overlap_ms") or 0.0)
        dma_overlap_ms = float(wo.get("compute_dma_overlap_ms") or 0.0)
        dma_exposed_ms = float(wo.get("dma_only_exposed_ms") or 0.0)
        comm_total_ms = comm_exposed_ms + comm_overlap_ms
        comm_overlap_pct = float(wo.get("comm_overlap_ratio_pct") or 0.0)
    else:
        busy_pct = max(0.0, min(100.0, float(hs.get("gpu_busy_pct") or 0.0))) if hs.get("applicable") else 100.0
        gpu_active_ms = total_ms * busy_pct / 100.0
        idle_ms = max(0.0, total_ms - gpu_active_ms)
        comm_by_kind = co.get("comm_by_kind") if isinstance(co.get("comm_by_kind"), dict) else {}
        comm_total_ms = sum(float(v.get("raw_per_rank_ms") or 0.0) for v in comm_by_kind.values() if isinstance(v, dict))
        comm_exposed_ms = float(co.get("total_exposed_comm_ms") or 0.0)
        comm_cov_ms = sum(float(v.get("covered_per_rank_ms") or 0.0) for v in comm_by_kind.values() if isinstance(v, dict))
        comm_overlap_ms = max(0.0, comm_total_ms - comm_exposed_ms)
        dma_overlap_ms = 0.0
        comm_overlap_pct = round(100.0 * comm_cov_ms / comm_total_ms, 2) if comm_total_ms > 0 else 0.0
        compute_only_ms = max(0.0, gpu_active_ms - comm_total_ms)
        dma_exposed_ms = float(co.get("total_exposed_memcpy_ms") or 0.0)
    gpu_busy_pct = round(100.0 * gpu_active_ms / total_ms, 2) if total_ms > 0 else 0.0
    hotspots = kh.get("hotspots") if isinstance(kh.get("hotspots"), list) else []
    return {
        "total_ms": round(total_ms, 3),
        "gpu_active_ms": round(gpu_active_ms, 3),
        "gpu_busy_pct": gpu_busy_pct,
        "comm_total_ms": round(comm_total_ms, 3),
        "comm_exposed_ms": round(comm_exposed_ms, 3),
        "comm_overlap_pct": round(comm_overlap_pct, 2),
        "compute_only_ms": round(compute_only_ms, 3),
        "compute_comm_overlap_ms": round(comm_overlap_ms, 3),
        "compute_dma_overlap_ms": round(dma_overlap_ms, 3),
        "dma_exposed_ms": round(dma_exposed_ms, 3),
        "idle_ms": round(idle_ms, 3),
        "rank_count": n_ranks,
        "streams": [],
        "categories": [],
        "top_kernels": hotspots[:20],
        "top_comm": list((co.get("comm_by_pg") or {}).items())[:12],
        "module_top": (mo.get("module_breakdown") or [])[:12],
    }


def ensure_analysis_compat(payload: dict[str, Any]) -> dict[str, Any]:
    """Return ``payload['analysis_compat']``, computing it from ``observe`` for legacy payloads."""
    existing = payload.get("analysis_compat")
    if isinstance(existing, dict) and existing:
        return existing
    obs = payload.get("observe") if isinstance(payload.get("observe"), dict) else {}
    builder = getattr(passes, "build_analysis_compat", None)
    if callable(builder):
        try:
            return builder(obs)
        except Exception:
            pass
    return _fallback_build_analysis_compat(obs)


def build_cache_payload(
    inst: ExecutionInstance,
    *,
    trace_path: str | Path,
    window_s: tuple[float, float] | None = None,
    merge_gap_us: float = 50.0,
    run_diagnose: bool = True,
    tau_ms: float = 0.1,
    theta_ms: float = 2.0,
    what_if_mode: str = "auto",  # "auto" | "on" | "off"
    top_k: int = 40,
    num_bins: int = 250,
    title: str | None = None,
    has_timeline_index: bool = False,
) -> dict[str, Any]:
    """Compute a compact (<220 KB) unified ``rsi.v3`` summary bundle for caching & HTML reports."""
    obs = passes.observe(
        inst,
        window_s=window_s,
        top_k=top_k,
        include_path_ids=True,
        include_timeline=True,
        include_execution_graph_view=(not run_diagnose),
        num_bins=num_bins,
    )
    # Extract ordered CP node IDs for execution_graph_view enrichment, then strip from cached summary
    cp = obs.get("critical_path")
    cp_path_list: list[str] = []
    if isinstance(cp, dict):
        raw_pids = cp.pop("path_node_ids", None)
        if isinstance(raw_pids, list):
            cp_path_list = raw_pids
        if isinstance(cp.get("outliers_on_path"), list):
            cp["outliers_on_path"] = cp["outliers_on_path"][:30]

    sw = obs.get("overlap_swimlane")
    if isinstance(sw, dict) and "has_live_index" in sw:
        sw["has_live_index"] = bool(has_timeline_index)

    diag: dict[str, Any] | None = None
    if run_diagnose:
        raw_diag = passes.diagnose(inst, tau_ms=tau_ms, theta_ms=theta_ms)
        diag = dict(raw_diag)
        if isinstance(diag.get("root_causes"), list):
            diag["root_causes"] = diag["root_causes"][:40]
        obs["execution_graph_view"] = passes.build_execution_graph_view(
            inst,
            obs,
            diag=diag,
            cp_path_ids=cp_path_list,
        )

    ranks = (obs.get("summary") or {}).get("ranks") or []
    rank_count = len(ranks)
    n_op_nodes = len(inst.nodes)
    should_run_what_if = (
        what_if_mode == "on"
        or (what_if_mode == "auto" and rank_count <= 1 and n_op_nodes <= 15_000)
    )
    what_if_rows: list[dict[str, Any]] = []
    what_if_skipped_reason: str | None = None
    if should_run_what_if:
        what_if_rows = run_what_if_presets(inst, obs)
    elif what_if_mode == "auto" and rank_count > 1:
        what_if_skipped_reason = (
            f"Skipped automatic What-If presets for {rank_count}-rank trace "
            f"(pass --what-if-presets to compute)"
        )
    elif what_if_mode == "auto" and n_op_nodes > 15_000:
        what_if_skipped_reason = (
            f"Deferred What-If presets for large graph ({n_op_nodes:,} OpNodes; "
            f"use interactive Execution Graph What-If slider or --what-if-presets)"
        )
    else:
        what_if_skipped_reason = "Disabled (--no-what-if)"

    tp = Path(trace_path)
    fp = _source_fingerprint(tp)
    src_kind = str((obs.get("summary") or {}).get("source_kind") or "unknown")
    t_kind = _source_kind_to_trace_kind(src_kind, tp)
    run_meta = load_run_meta(tp)

    builder = getattr(passes, "build_analysis_compat", None)
    if callable(builder):
        analysis_compat = builder(obs)
    else:
        analysis_compat = _fallback_build_analysis_compat(obs)

    return {
        "schema_version": SCHEMA_VERSION,
        "cache_rev": CACHE_REV,
        "execution_graph_version": EXECUTION_GRAPH_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": title or run_meta.get("label") or tp.name or str(tp),
        "trace_kind": t_kind,
        "has_timeline_index": bool(has_timeline_index),
        "run_meta": run_meta,
        "fingerprint": fp,
        "source": {
            "path": str(tp.resolve()) if tp.exists() else str(tp),
            "kind": src_kind,
            "trace_kind": t_kind,
            "ranks": ranks,
            "window_s": [float(window_s[0]), float(window_s[1])] if window_s is not None else None,
            "merge_gap_us": float(merge_gap_us),
            "fingerprint": fp,
        },
        "analysis_compat": analysis_compat,
        "observe": obs,
        "diagnose": diag,
        "what_if": what_if_rows,
        "what_if_presets": what_if_rows,
        "what_if_meta": {
            "mode": what_if_mode,
            "ran": should_run_what_if,
            "skipped_reason": what_if_skipped_reason,
        },
        "compare": None,
    }


def save_cache(payload: dict[str, Any], cache_path: str | Path) -> Path:
    out = Path(cache_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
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
    return out


def load_cache(cache_path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported or corrupt Execution Graph cache at {cache_path}: "
            f"expected schema_version in {sorted(SUPPORTED_SCHEMA_VERSIONS)!r}"
        )
    return data


def cache_freshness_status(
    cache_path: str | Path,
    trace_path: str | Path,
    *,
    payload: dict[str, Any] | None = None,
    window_s: tuple[float, float] | None = None,
    merge_gap_us: float = 50.0,
    require_diagnose: bool = False,
    require_what_if: bool = False,
    require_timeline_index: bool = False,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Check whether a cache is fresh and return ``(is_fresh, stale_reason, payload)``.

    Accepts an already-loaded ``payload`` to avoid double JSON parsing on hot paths.
    """
    cp = Path(cache_path)
    if payload is None:
        if not cp.is_file():
            return False, "missing", None
        try:
            payload = load_cache(cp)
        except Exception:
            return False, "corrupt", None
    if payload.get("schema_version") != SCHEMA_VERSION:
        return False, "schema_version_outdated", payload
    try:
        rev = int(payload.get("cache_rev") or 0)
    except (TypeError, ValueError):
        rev = 0
    if rev < CACHE_REV:
        return False, "cache_rev_outdated", payload
    obs = payload.get("observe")
    if not isinstance(obs, dict) or not all(k in obs for k in REQUIRED_OBSERVE_KEYS):
        return False, "missing_observe_keys", payload
    sw = obs.get("overlap_swimlane")
    if not isinstance(sw, dict) or (sw.get("applicable", True) and sw.get("schema") != "swimlane.v2"):
        return False, "swimlane_outdated", payload
    if "analysis_compat" not in payload:
        return False, "missing_analysis_compat", payload
    src = payload.get("source") or {}
    want_win = [float(window_s[0]), float(window_s[1])] if window_s is not None else None
    if src.get("window_s") != want_win:
        return False, "window_mismatch", payload
    if abs(float(src.get("merge_gap_us", 50.0)) - float(merge_gap_us)) > 1e-6:
        return False, "merge_gap_mismatch", payload
    tp = Path(trace_path)
    if tp.exists() and src.get("fingerprint") != _source_fingerprint(tp):
        return False, "fingerprint_mismatch", payload
    if require_diagnose and not payload.get("diagnose"):
        return False, "missing_diagnose", payload
    if require_what_if and not ((payload.get("what_if_meta") or {}).get("ran")):
        return False, "missing_what_if", payload
    if require_timeline_index:
        tidx = cp.with_name(TIMELINE_INDEX_NAME)
        if not payload.get("has_timeline_index") or not tidx.is_file():
            return False, "missing_timeline_index", payload
    return True, None, payload


def is_cache_fresh(
    cache_path: str | Path,
    trace_path: str | Path,
    *,
    payload: dict[str, Any] | None = None,
    window_s: tuple[float, float] | None = None,
    merge_gap_us: float = 50.0,
    require_diagnose: bool = False,
    require_what_if: bool = False,
    require_timeline_index: bool = False,
) -> dict[str, Any] | None:
    """Return cached payload if fresh (``rsi.v3`` + ``CACHE_REV``) and matching query parameters, else ``None``."""
    fresh, _reason, loaded = cache_freshness_status(
        cache_path,
        trace_path,
        payload=payload,
        window_s=window_s,
        merge_gap_us=merge_gap_us,
        require_diagnose=require_diagnose,
        require_what_if=require_what_if,
        require_timeline_index=require_timeline_index,
    )
    return loaded if fresh else None


def ingest_trace(
    trace_path: str | Path,
    *,
    window_s: tuple[float, float] | None = None,
    merge_gap_us: float = 50.0,
    run_diagnose: bool = True,
    tau_ms: float = 0.1,
    theta_ms: float = 2.0,
    what_if_mode: str = "auto",
    build_timeline: bool = True,
    force: bool = False,
    cache_root: str | Path | None = None,
    explicit_cache_path: str | Path | None = None,
    write_cache: bool = True,
    title: str | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    """Unified ingest pipeline: load trace -> run Execution Graph passes -> build ``timeline.sqlite`` -> save ``summary.json``."""
    def _prog(stage: str, pct: int, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(stage, pct, msg)
            except Exception:
                pass

    p = Path(trace_path)
    if is_cache_file(p):
        payload = load_cache(p)
        if title:
            payload = dict(payload)
            payload["title"] = title
        tidx = find_timeline_index_path(p, cache_root=cache_root)
        _prog("done", 100, "Loaded existing cache")
        return {
            "payload": payload,
            "summary_path": p,
            "timeline_path": tidx,
            "cached": True,
        }

    _prog("check_cache", 5, "Checking .rsi cache...")
    if write_cache and not force:
        check_paths: list[Path] = []
        if explicit_cache_path:
            check_paths.append(Path(explicit_cache_path))
        elif cache_root:
            check_paths.append(fallback_rsi_dir(p, cache_root=cache_root) / SUMMARY_NAME)
        else:
            check_paths.append(inplace_rsi_dir(p) / SUMMARY_NAME)
            check_paths.append(fallback_rsi_dir(p, cache_root=None) / SUMMARY_NAME)
        for cp in check_paths:
            cached = is_cache_fresh(
                cp,
                p,
                window_s=window_s,
                merge_gap_us=merge_gap_us,
                require_diagnose=run_diagnose,
                require_what_if=(what_if_mode == "on"),
                require_timeline_index=build_timeline and explicit_cache_path is None,
            )
            if cached is not None:
                if title:
                    cached = dict(cached)
                    cached["title"] = title
                tidx = cp.with_name(TIMELINE_INDEX_NAME)
                _prog("done", 100, "Cache hit")
                return {
                    "payload": cached,
                    "summary_path": cp,
                    "timeline_path": tidx if tidx.is_file() else None,
                    "cached": True,
                }

    from profiler_rsi.execution_graph import cli as eg_cli

    _prog("load", 20, f"Loading trace {p.name}...")
    inst = eg_cli.load_auto(p, merge_gap_us=merge_gap_us, window_s=window_s)

    _prog("observe", 55, "Running Execution Graph analysis & diagnosis...")
    payload = build_cache_payload(
        inst,
        trace_path=p,
        window_s=window_s,
        merge_gap_us=merge_gap_us,
        run_diagnose=run_diagnose,
        tau_ms=tau_ms,
        theta_ms=theta_ms,
        what_if_mode=what_if_mode,
        title=title,
        has_timeline_index=False,
    )

    saved_summary: Path | None = None
    saved_timeline: Path | None = None
    if write_cache:
        try:
            if explicit_cache_path:
                saved_summary_target = Path(explicit_cache_path)
                out_dir = saved_summary_target.parent
                out_dir.mkdir(parents=True, exist_ok=True)
            else:
                out_dir = _resolve_writable_rsi_dir(p, cache_root=cache_root)
                saved_summary_target = out_dir / SUMMARY_NAME

            if build_timeline:
                # Two-phase commit: persist summary.json immediately so UI renders without waiting on SQLite R-Tree
                _prog("save_summary", 72, "Writing summary.json (phase 1)...")
                tidx_target = out_dir / TIMELINE_INDEX_NAME
                had_existing_tidx = tidx_target.is_file() and tidx_target.stat().st_size > 0
                if had_existing_tidx:
                    payload["has_timeline_index"] = True
                    sw = payload.get("observe", {}).get("overlap_swimlane")
                    if isinstance(sw, dict):
                        sw["has_live_index"] = True
                saved_summary = save_cache(payload, saved_summary_target)

                _prog("timeline_index", 82, "Building SQLite R-Tree timeline index...")
                try:
                    from profiler_rsi.execution_graph import timeline_index as tidx_mod

                    tidx_mod.build_timeline_index(
                        inst,
                        payload["observe"],
                        tidx_target,
                        payload["fingerprint"],
                    )
                    if tidx_target.is_file():
                        saved_timeline = tidx_target
                        payload["has_timeline_index"] = True
                        sw = payload.get("observe", {}).get("overlap_swimlane")
                        if isinstance(sw, dict):
                            sw["has_live_index"] = True
                except ImportError:
                    pass

            _prog("save", 95, "Finalizing summary.json...")
            saved_summary = save_cache(payload, saved_summary_target)
        except OSError:
            saved_summary = None

    _prog("done", 100, "Ingest complete")
    return {
        "payload": payload,
        "summary_path": saved_summary,
        "timeline_path": saved_timeline,
        "cached": False,
    }
