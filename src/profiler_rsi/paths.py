"""Output-path and cache-path policy for profiler_rsi.

CLAUDE.md forbids training/profiling output on ``/`` or ``/tmp`` (small shared
filesystems). This module is stdlib-only so the pre-torch shim can import it.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

logger = logging.getLogger("profiler_rsi")

WORKSPACE_ROOT = "/root/paddlejob/workspace"
DEFAULT_OUT_DIR = "/root/paddlejob/workspace/env_run/outputs/profiler_rsi"
DEFAULT_CACHE_DIR = os.path.expanduser("~/.cache/profiler_rsi")
RUN_META_FILENAME = "run_meta.json"
CACHE_DIR_NAME = ".rsi"


def resolve_out_dir(out_dir: str | None) -> str:
    """Return an absolute output dir guaranteed under the workspace.

    Rejects ``/tmp`` and bare ``/`` roots, falling back to DEFAULT_OUT_DIR.
    """
    if not out_dir:
        return DEFAULT_OUT_DIR
    ap = os.path.abspath(out_dir)
    if ap == "/" or ap.startswith("/tmp") or not ap.startswith(WORKSPACE_ROOT):
        logger.warning(
            "[profiler_rsi] out_dir %r is outside %s (or on /tmp); redirecting to %s",
            out_dir,
            WORKSPACE_ROOT,
            DEFAULT_OUT_DIR,
        )
        return DEFAULT_OUT_DIR
    return ap


def run_output_dir(out_dir: str | None, run_tag: str = "", *, create: bool = True) -> str:
    """Return the workspace-enforced output directory for a profiling run."""
    base = resolve_out_dir(out_dir)
    sub = os.path.join(base, run_tag) if run_tag else base
    if create:
        os.makedirs(sub, exist_ok=True)
    return sub


def nsys_output_path(out_dir: str | None, rank: int, run_tag: str = "") -> str:
    """Per-rank nsys ``-o`` stem under a safe dir. ``%p`` (pid) kept distinct."""
    sub = run_output_dir(out_dir, run_tag, create=True)
    return os.path.join(sub, f"rank{rank}_%p")


def run_meta_path(out_dir: str | None, run_tag: str = "") -> str:
    """Return the sibling ``run_meta.json`` path for a profiling run directory."""
    sub = run_output_dir(out_dir, run_tag, create=False)
    return os.path.join(sub, RUN_META_FILENAME)


def cache_dir_for(target: str | Path, *, cache_dir: str | Path | None = None) -> Path:
    """Return the unified hidden cache directory for a trace file or session directory.

    - Directory trace -> ``<dir>/.rsi``
    - Single file trace -> ``<parent>/.<filename>.rsi``
    - Explicit ``cache_dir`` (or read-only fallback) -> ``<cache_dir>/<sha1_12>_<name>.rsi``
    """
    p = Path(target)
    if cache_dir is not None:
        resolved = str(p.resolve()) if p.exists() else str(p)
        digest = hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]
        safe_name = (p.name or "trace").replace(os.sep, "_")
        return Path(cache_dir).expanduser() / f"{digest}_{safe_name}{CACHE_DIR_NAME}"
    if p.is_dir():
        return p / CACHE_DIR_NAME
    return p.parent / f".{p.name}{CACHE_DIR_NAME}"
