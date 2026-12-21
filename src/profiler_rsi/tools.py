"""Discovery + wrappers for the EXTERNAL analysis tools (tracelight / traceshot) and
nsys. These are prebuilt binaries we only invoke, never vendor.

tracelight / traceshot live under outputs/tools/<name>/<name> (or on PATH). traceshot
reads .nsys-rep (and directories of ranks) natively; its info/imbalance/gaps text output
is surfaced raw by the dashboard. analyze() needs a .sqlite, so ensure_sqlite() converts
a .nsys-rep via `nsys export` (cached as a sibling .sqlite).
"""

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

TOOLS_DIR = Path("/root/paddlejob/workspace/env_run/outputs/tools")
_NSYS_FALLBACKS = ("/usr/local/bin/nsys", "/opt/nvidia/nsight-systems/2025.1.3/target-linux-x64/nsys")


def find_tool(name: str) -> str | None:
    cand = TOOLS_DIR / name / name
    if cand.exists() and os.access(cand, os.X_OK):
        return str(cand)
    return shutil.which(name)


def nsys_bin() -> str | None:
    env_bin = os.environ.get("NSYS_BIN")
    if env_bin and os.path.exists(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin
    return shutil.which("nsys") or next((p for p in _NSYS_FALLBACKS if os.path.exists(p)), None)


def _fallback_sqlite_path(p: Path, out_dir: str | Path | None = None) -> Path:
    base = Path(out_dir) if out_dir else Path(os.environ.get("PROFILER_RSI_CACHE_DIR") or (Path.home() / ".cache" / "profiler_rsi")) / "sqlite"
    key = hashlib.sha256(str(p.resolve()).encode("utf-8")).hexdigest()[:16]
    return base / f"{p.stem}_{key}.sqlite"


def ensure_sqlite(path, timeout: int = 900, *, out_dir: str | Path | None = None) -> Path:
    """Return a .sqlite for the trace, converting a .nsys-rep via `nsys export` (cached, atomic).

    Falls back to ``out_dir`` / ``~/.cache/profiler_rsi/sqlite/`` when the source directory is read-only.
    """
    p = Path(path)
    if p.suffix == ".sqlite":
        return p
    if p.suffix != ".nsys-rep":
        raise ValueError(f"not a convertible trace: {path}")
    src_mtime = p.stat().st_mtime
    sibling = p.with_suffix(".sqlite")
    if sibling.is_file() and sibling.stat().st_mtime >= src_mtime and sibling.stat().st_size > 0:
        return sibling
    fallback = _fallback_sqlite_path(p, out_dir=out_dir)
    if fallback.is_file() and fallback.stat().st_mtime >= src_mtime and fallback.stat().st_size > 0:
        return fallback

    nsys = nsys_bin()
    if nsys is None:
        raise RuntimeError("nsys not found (needed to convert .nsys-rep → .sqlite); see install-nsys skill")

    # Prefer sibling .sqlite if writable and no explicit out_dir was forced; else fallback cache dir
    target = sibling if (out_dir is None and os.access(str(p.parent), os.W_OK)) else fallback
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".sqlite.tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
        subprocess.run(
            [nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", str(tmp_path), str(p)],
            check=True, capture_output=True, text=True, timeout=timeout,
        )
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return target


def traceshot(subcmd: str, target, timeout: int = 600) -> dict:
    """Run `traceshot <subcmd> <target>` and return its text output (raw, surfaced as-is)."""
    ts = find_tool("traceshot")
    if ts is None:
        return {"ok": False, "error": "traceshot 未安装(见 install skill)", "raw": ""}
    try:
        r = subprocess.run(
            [ts, subcmd, str(target)], capture_output=True, text=True, timeout=timeout,
            env=dict(os.environ, PATH="/usr/local/bin:" + os.environ.get("PATH", "")),
        )
        return {"ok": r.returncode == 0, "raw": (r.stdout or r.stderr or "").rstrip()}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "raw": ""}
