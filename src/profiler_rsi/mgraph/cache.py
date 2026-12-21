"""Lightweight on-disk cache (``*.mgraph.json``, <300 KB) for MGraph diagnosis & visualization.

Decouples heavy trace parsing/replay (e.g. ~94s for 8x25MB gzipped Chrome traces) from
interactive report generation and future ``profiler_rsi view`` integration. Pure stdlib.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from profiler_rsi.mgraph.ir import ExecutionInstance
from profiler_rsi.mgraph import passes, simulate

SCHEMA_VERSION = "mgraph.v1"
CACHE_SUFFIX = ".mgraph.json"
DIR_CACHE_NAME = ".mgraph.json"


def is_cache_file(path: str | Path) -> bool:
    p = Path(path)
    return p.is_file() and (p.name == DIR_CACHE_NAME or p.name.endswith(CACHE_SUFFIX))


def default_cache_path(trace_path: str | Path) -> Path:
    p = Path(trace_path)
    if is_cache_file(p):
        return p
    if p.is_dir():
        return p / DIR_CACHE_NAME
    return Path(f"{p}{CACHE_SUFFIX}")


def _source_fingerprint(trace_path: str | Path) -> dict[str, Any]:
    p = Path(trace_path)
    if p.is_dir():
        files = sorted(
            f for f in p.iterdir()
            if f.is_file()
            and not is_cache_file(f)
            and not f.name.startswith(".mgraph")
            and (f.name.endswith(".json") or f.name.endswith(".json.gz"))
        )
        total_bytes = sum(f.stat().st_size for f in files)
        max_mtime = max((f.stat().st_mtime_ns for f in files), default=0)
        return {
            "is_dir": True,
            "file_count": len(files),
            "total_bytes": total_bytes,
            "max_mtime_ns": max_mtime,
        }
    if p.is_file():
        st = p.stat()
        return {
            "is_dir": False,
            "file_count": 1,
            "total_bytes": st.st_size,
            "max_mtime_ns": st.st_mtime_ns,
        }
    return {"is_dir": False, "file_count": 0, "total_bytes": 0, "max_mtime_ns": 0}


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
) -> dict[str, Any]:
    """Compute a compact (<300 KB) MGraph analysis bundle suitable for caching & HTML reports."""
    obs = passes.observe(
        inst,
        window_s=window_s,
        top_k=top_k,
        include_path_ids=False,
        include_timeline=True,
        num_bins=num_bins,
    )
    # Trim oversized outlier lists if any
    cp = obs.get("critical_path")
    if isinstance(cp, dict) and isinstance(cp.get("outliers_on_path"), list):
        cp["outliers_on_path"] = cp["outliers_on_path"][:30]

    diag: dict[str, Any] | None = None
    if run_diagnose:
        raw_diag = passes.diagnose(inst, tau_ms=tau_ms, theta_ms=theta_ms)
        diag = dict(raw_diag)
        if isinstance(diag.get("root_causes"), list):
            diag["root_causes"] = diag["root_causes"][:40]

    ranks = (obs.get("summary") or {}).get("ranks") or []
    rank_count = len(ranks)
    should_run_what_if = (
        what_if_mode == "on"
        or (what_if_mode == "auto" and rank_count <= 1)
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
    else:
        what_if_skipped_reason = "Disabled (--no-what-if)"

    tp = Path(trace_path)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": title or tp.name or str(tp),
        "source": {
            "path": str(tp.resolve()) if tp.exists() else str(tp),
            "kind": (obs.get("summary") or {}).get("source_kind", "unknown"),
            "ranks": ranks,
            "window_s": [float(window_s[0]), float(window_s[1])] if window_s is not None else None,
            "merge_gap_us": float(merge_gap_us),
            "fingerprint": _source_fingerprint(tp),
        },
        "observe": obs,
        "diagnose": diag,
        "what_if": what_if_rows,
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
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(out)
    return out


def load_cache(cache_path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported or corrupt MGraph cache at {cache_path}: "
            f"expected schema_version={SCHEMA_VERSION!r}"
        )
    return data


def is_cache_fresh(
    cache_path: str | Path,
    trace_path: str | Path,
    *,
    window_s: tuple[float, float] | None = None,
    merge_gap_us: float = 50.0,
    require_diagnose: bool = False,
    require_what_if: bool = False,
) -> dict[str, Any] | None:
    """Return cached payload if fresh and matching query parameters, else ``None``."""
    cp = Path(cache_path)
    if not cp.is_file():
        return None
    try:
        payload = load_cache(cp)
    except Exception:
        return None
    src = payload.get("source") or {}
    want_win = [float(window_s[0]), float(window_s[1])] if window_s is not None else None
    if src.get("window_s") != want_win:
        return None
    if abs(float(src.get("merge_gap_us", 50.0)) - float(merge_gap_us)) > 1e-6:
        return None
    if src.get("fingerprint") != _source_fingerprint(trace_path):
        return None
    if require_diagnose and not payload.get("diagnose"):
        return None
    if require_what_if and not ((payload.get("what_if_meta") or {}).get("ran")):
        return None
    return payload
