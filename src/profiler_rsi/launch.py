"""Pre-torch nsys self-reexec shim + fail-open capture metadata & NVTX contract.

``maybe_reexec()`` runs at the very top of ``pretrain.py``, before ``import torch``.
If the resolved profiling config asks for nsys on this rank, it re-execs the process
under ``nsys profile ...``; the re-exec'd process re-enters this shim, sees the
sentinel env, and returns immediately. For torch/nvtx/none backends it is a no-op.
Everything is wrapped fail-open: a profiler error must never kill a training run.

Phase 3 Capture Metadata Contract (pure stdlib at import time, zero overhead when off):
- ``write_run_meta()`` / ``read_run_meta()``: atomic sibling ``run_meta.json`` writer
  carrying topology, model config, declared/measured perf, step window, rank hosts,
  and git SHA so ``profiler_rsi view`` auto-discovers rich metadata without hand-editing
  manifests.
- ``rsi_phase`` / ``rsi_module`` / ``rsi_comm`` / ``rsi_clock_anchor``: opt-in,
  fail-open structured ``rsi:*`` NVTX helpers giving ``.nsys-rep`` traces 100% parity
  with PyTorch Chrome traces (phase/module attribution, multi-PG ``w_p``/``c_p`` split,
  and multi-rank shared-clock alignment).

Stdlib-only at import time; hydra/omegaconf and torch/nvtx are imported lazily so
importing this module stays cheap and torch-free.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterator, Sequence

logger = logging.getLogger("profiler_rsi")

_SENTINEL = "_PROFILER_RSI_UNDER_NSYS"
_NVTX_CONTRACT_ENV = "PROFILER_RSI_NVTX_CONTRACT"
RUN_META_SCHEMA_VERSION = "rsi.run_meta.v1"

_NVTX_CONTRACT_ENABLED: bool = False
_NVTX_EMITTER_INITIALIZED: bool = False
_NVTX_PUSH: Callable[[str], Any] | None = None
_NVTX_POP: Callable[[], Any] | None = None
_NVTX_MARK: Callable[[str], Any] | None = None
_WARNED_ONCE: set[str] = set()


def _warn_once(key: str, msg: str, *args: Any) -> None:
    if key not in _WARNED_ONCE:
        _WARNED_ONCE.add(key)
        logger.warning(msg, *args)


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


_NVTX_CONTRACT_ENABLED = _truthy(os.environ.get(_NVTX_CONTRACT_ENV, ""))


def set_nvtx_contract_enabled(enabled: bool) -> None:
    """Globally toggle ``rsi:*`` NVTX contract emission for this process."""
    global _NVTX_CONTRACT_ENABLED
    _NVTX_CONTRACT_ENABLED = bool(enabled)


def is_nvtx_contract_enabled() -> bool:
    """Return True if ``rsi:*`` NVTX contract helpers are enabled by default."""
    return _NVTX_CONTRACT_ENABLED


def _set_nvtx_emitter(
    push_fn: Callable[[str], Any] | None,
    pop_fn: Callable[[], Any] | None,
    mark_fn: Callable[[str], Any] | None = None,
) -> None:
    """Inject or reset custom NVTX push/pop/mark callables (for tests or custom backends)."""
    global _NVTX_EMITTER_INITIALIZED, _NVTX_PUSH, _NVTX_POP, _NVTX_MARK
    if push_fn is None and pop_fn is None and mark_fn is None:
        _NVTX_EMITTER_INITIALIZED = False
        _NVTX_PUSH = None
        _NVTX_POP = None
        _NVTX_MARK = None
        return
    _NVTX_EMITTER_INITIALIZED = True
    _NVTX_PUSH = push_fn
    _NVTX_POP = pop_fn
    _NVTX_MARK = mark_fn


def _resolve_nvtx_emitter() -> tuple[
    Callable[[str], Any] | None,
    Callable[[], Any] | None,
    Callable[[str], Any] | None,
]:
    """Lazily resolve ``torch.cuda.nvtx`` or ``nvtx`` package; fail-open to no-op."""
    global _NVTX_EMITTER_INITIALIZED, _NVTX_PUSH, _NVTX_POP, _NVTX_MARK
    if _NVTX_EMITTER_INITIALIZED:
        return _NVTX_PUSH, _NVTX_POP, _NVTX_MARK
    _NVTX_EMITTER_INITIALIZED = True
    try:
        import torch  # type: ignore

        nvtx_mod = getattr(getattr(torch, "cuda", None), "nvtx", None)
        if nvtx_mod is not None and hasattr(nvtx_mod, "range_push") and hasattr(nvtx_mod, "range_pop"):
            _NVTX_PUSH = nvtx_mod.range_push
            _NVTX_POP = nvtx_mod.range_pop
            _NVTX_MARK = getattr(nvtx_mod, "mark", None)
            return _NVTX_PUSH, _NVTX_POP, _NVTX_MARK
    except Exception:
        pass
    try:
        import nvtx  # type: ignore

        if hasattr(nvtx, "push_range") and hasattr(nvtx, "pop_range"):
            _NVTX_PUSH = nvtx.push_range
            _NVTX_POP = nvtx.pop_range
            _NVTX_MARK = getattr(nvtx, "mark", None)
            return _NVTX_PUSH, _NVTX_POP, _NVTX_MARK
    except Exception:
        pass
    return None, None, None


def _sanitize_token(val: Any) -> str:
    return str(val).strip().replace(":", "_").replace("=", "_").replace("\n", " ")


def format_rsi_phase(
    phase: str,
    *,
    step: int | None = None,
    microbatch: int | None = None,
) -> str:
    """Format canonical ``rsi:phase=...`` NVTX range name."""
    parts = [f"rsi:phase={_sanitize_token(phase)}"]
    if step is not None:
        parts.append(f"step={int(step)}")
    if microbatch is not None:
        parts.append(f"mb={int(microbatch)}")
    return ":".join(parts)


def format_rsi_module(
    module: str,
    *,
    layer: int | None = None,
    phase: str | None = None,
) -> str:
    """Format canonical ``rsi:mod=...`` NVTX range name."""
    parts = [f"rsi:mod={_sanitize_token(module)}"]
    if layer is not None:
        parts.append(f"layer={int(layer)}")
    if phase:
        parts.append(f"phase={_sanitize_token(phase)}")
    return ":".join(parts)


def format_rsi_comm(
    op: str,
    *,
    pg: str = "default",
    ranks: Sequence[int] | None = None,
    bytes: int | None = None,
) -> str:
    """Format canonical ``rsi:comm:pg=...:op=...`` NVTX range name."""
    parts = [f"rsi:comm:pg={_sanitize_token(pg)}", f"op={_sanitize_token(op)}"]
    if ranks is not None:
        r_str = ",".join(str(int(r)) for r in ranks)
        if r_str:
            parts.append(f"ranks={r_str}")
    if bytes is not None:
        parts.append(f"bytes={int(bytes)}")
    return ":".join(parts)


def format_rsi_clock_anchor(
    *,
    wall_ns: int | None = None,
    rank: int | None = None,
    edge: str = "start",
    step: int | None = None,
) -> str:
    """Format canonical ``rsi:clock_anchor=<wall_ns>:rank=<r>:edge=<edge>`` marker."""
    ts_ns = int(time.time_ns() if wall_ns is None else wall_ns)
    r = _current_rank() if rank is None else int(rank)
    parts = [f"rsi:clock_anchor={ts_ns}", f"rank={r}", f"edge={_sanitize_token(edge)}"]
    if step is not None:
        parts.append(f"step={int(step)}")
    return ":".join(parts)


@contextmanager
def _nvtx_range(label_fn: Callable[[], str], enabled: bool | None) -> Iterator[None]:
    active = _NVTX_CONTRACT_ENABLED if enabled is None else bool(enabled)
    if not active:
        yield
        return
    push_fn, pop_fn, _ = _resolve_nvtx_emitter()
    if push_fn is None or pop_fn is None:
        yield
        return
    pushed = False
    try:
        push_fn(label_fn())
        pushed = True
    except Exception as exc:
        _warn_once("nvtx_push", "[profiler_rsi] nvtx range_push skipped (%s: %s)", type(exc).__name__, exc)
    try:
        yield
    finally:
        if pushed:
            try:
                pop_fn()
            except Exception as exc:
                _warn_once("nvtx_pop", "[profiler_rsi] nvtx range_pop skipped (%s: %s)", type(exc).__name__, exc)


@contextmanager
def rsi_phase(
    phase: str,
    *,
    step: int | None = None,
    microbatch: int | None = None,
    enabled: bool | None = None,
) -> Iterator[None]:
    """Zero-overhead opt-in NVTX range for training phases (``fwd``/``bwd``/``recompute``/``grad_sync``/``opt``)."""
    with _nvtx_range(lambda: format_rsi_phase(phase, step=step, microbatch=microbatch), enabled):
        yield


@contextmanager
def rsi_module(
    module: str,
    *,
    layer: int | None = None,
    phase: str | None = None,
    enabled: bool | None = None,
) -> Iterator[None]:
    """Zero-overhead opt-in NVTX range for coarse model modules (``attn``/``gdn``/``moe``/``mlp``/``norm``/``loss``)."""
    with _nvtx_range(lambda: format_rsi_module(module, layer=layer, phase=phase), enabled):
        yield


@contextmanager
def rsi_comm(
    op: str,
    *,
    pg: str = "default",
    ranks: Sequence[int] | None = None,
    bytes: int | None = None,
    enabled: bool | None = None,
) -> Iterator[None]:
    """Zero-overhead opt-in NVTX range tagging collectives with process-group metadata."""
    with _nvtx_range(lambda: format_rsi_comm(op, pg=pg, ranks=ranks, bytes=bytes), enabled):
        yield


def rsi_clock_anchor(
    *,
    step: int | None = None,
    edge: str = "start",
    rank: int | None = None,
    wall_ns: int | None = None,
    enabled: bool | None = None,
) -> str | None:
    """Emit a wall-clock ``rsi:clock_anchor=...`` NVTX marker for multi-rank nsys alignment.

    Returns the emitted marker string when active, or ``None`` when disabled/unavailable.
    Fail-open: never raises.
    """
    active = _NVTX_CONTRACT_ENABLED if enabled is None else bool(enabled)
    if not active:
        return None
    push_fn, pop_fn, mark_fn = _resolve_nvtx_emitter()
    if mark_fn is None and (push_fn is None or pop_fn is None):
        return None
    marker = format_rsi_clock_anchor(wall_ns=wall_ns, rank=rank, edge=edge, step=step)
    try:
        if mark_fn is not None:
            mark_fn(marker)
        elif push_fn is not None and pop_fn is not None:
            push_fn(marker)
            pop_fn()
        return marker
    except Exception as exc:
        _warn_once("nvtx_mark", "[profiler_rsi] nvtx clock anchor skipped (%s: %s)", type(exc).__name__, exc)
        return None


def _detect_git_sha(cwd: str | Path | None = None) -> str | None:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if r.returncode == 0:
            sha = r.stdout.strip()
            return sha or None
    except Exception:
        pass
    return None


def _clean_dict(d: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(d, dict):
        return {}
    return {str(k): v for k, v in d.items() if v is not None}


def read_run_meta(path_or_dir: str | Path) -> dict[str, Any]:
    """Read sibling ``run_meta.json`` from a trace path or run directory. Fail-open -> ``{}``."""
    try:
        from profiler_rsi.paths import RUN_META_FILENAME

        p = Path(path_or_dir)
        if p.name == RUN_META_FILENAME:
            cand = p
        elif p.is_dir():
            cand = p / RUN_META_FILENAME
        else:
            cand = p.parent / RUN_META_FILENAME
        if not cand.is_file():
            return {}
        data = json.loads(cand.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def write_run_meta(
    out_dir: str | Path,
    *,
    run_id: str | None = None,
    label: str | None = None,
    sub: str | None = None,
    trace_kind: str | None = None,
    topology: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    perf: dict[str, Any] | None = None,
    step_window: Sequence[int] | None = None,
    rank_hosts: dict[Any, str] | None = None,
    git_sha: str | None = None,
    extra: dict[str, Any] | None = None,
    rank_zero_only: bool = True,
    merge: bool = True,
) -> Path | None:
    """Atomically write/merge ``run_meta.json`` into ``out_dir``. Fail-open, pure stdlib."""
    try:
        if rank_zero_only and _current_rank() != 0:
            return None
        from profiler_rsi.paths import RUN_META_FILENAME

        out_path = Path(out_dir)
        if out_path.name == RUN_META_FILENAME:
            target = out_path
            target.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            target = out_path / RUN_META_FILENAME

        payload: dict[str, Any] = read_run_meta(target) if (merge and target.is_file()) else {}
        payload["schema_version"] = RUN_META_SCHEMA_VERSION
        payload["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        payload.setdefault("host", socket.gethostname())
        if run_id:
            payload["run_id"] = str(run_id)
        else:
            payload.setdefault("run_id", target.parent.name or "run")
        if label:
            payload["label"] = str(label)
        if sub is not None:
            payload["sub"] = str(sub)
        if trace_kind:
            payload["trace_kind"] = str(trace_kind)

        sha = git_sha if git_sha is not None else payload.get("git_sha") or _detect_git_sha()
        if sha:
            payload["git_sha"] = str(sha)

        if step_window is not None:
            sw = [int(x) for x in step_window]
            if sw:
                payload["step_window"] = sw

        for key, incoming in (
            ("topology", topology),
            ("config", config),
            ("perf", perf),
        ):
            cleaned = _clean_dict(incoming)
            if cleaned:
                cur = dict(payload.get(key)) if isinstance(payload.get(key), dict) else {}
                cur.update(cleaned)
                payload[key] = cur

        if rank_hosts:
            cur_rh = dict(payload.get("rank_hosts")) if isinstance(payload.get("rank_hosts"), dict) else {}
            for rk, hv in rank_hosts.items():
                if hv is not None:
                    cur_rh[str(rk)] = str(hv)
            payload["rank_hosts"] = cur_rh
        else:
            cur_rh = dict(payload.get("rank_hosts")) if isinstance(payload.get("rank_hosts"), dict) else {}
            cur_rh.setdefault(str(_current_rank()), socket.gethostname())
            payload["rank_hosts"] = cur_rh

        if extra and isinstance(extra, dict):
            for k, v in extra.items():
                if v is not None and k not in ("schema_version",):
                    payload[str(k)] = v

        raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(target.parent),
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tf:
                tmp_path = Path(tf.name)
                tf.write(raw)
                tf.flush()
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return target
    except Exception as exc:
        _warn_once("write_run_meta", "[profiler_rsi] write_run_meta skipped (%s: %s)", type(exc).__name__, exc)
        return None


def spawn_background_ingest(
    target_path: str | Path,
    *,
    cache_dir: str | Path | None = None,
    rank_zero_only: bool = True,
) -> bool:
    """Spawn a detached, fail-open ``profiler_rsi ingest`` right after capture finishes."""
    try:
        if rank_zero_only and _current_rank() != 0:
            return False
        tp = Path(target_path)
        if not tp.exists():
            return False
        cmd = [sys.executable, "-m", "profiler_rsi", "ingest", str(tp)]
        if cache_dir:
            cmd.extend(["--cache-dir", str(cache_dir)])
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True
    except Exception as exc:
        _warn_once("spawn_background_ingest", "[profiler_rsi] background ingest skipped (%s: %s)", type(exc).__name__, exc)
        return False


def maybe_reexec() -> None:
    """Re-exec under nsys when configured; otherwise return. Never raises."""
    try:
        if os.environ.get(_SENTINEL):
            return  # already running under nsys (post-reexec)

        prof = _read_profiling_cfg()
        if not prof or not _truthy(prof.get("use_nsys_profiler")):
            return  # torch/nvtx/none → bridge handles it in-process

        rank = _current_rank()
        ranks = prof.get("profile_ranks") or [0]
        try:
            ranks = [int(r) for r in ranks]
        except TypeError:
            ranks = [0]
        if ranks and rank not in ranks:
            return  # this rank is not being profiled

        import shutil

        if shutil.which("nsys") is None:
            logger.warning("[profiler_rsi] nsys not on PATH; skipping nsys profiling, training continues")
            return

        from profiler_rsi.paths import nsys_output_path

        run_tag = str(prof.get("nsys_run_tag") or "")
        out_stem = nsys_output_path(prof.get("nsys_out_dir"), rank, run_tag)
        if _truthy(prof.get("emit_run_meta", True)) and run_tag and (rank == 0 or (ranks and rank == ranks[0])):
            sw_s = prof.get("profile_step_start")
            sw_e = prof.get("profile_step_end")
            step_win = [int(sw_s), int(sw_e)] if (sw_s is not None and sw_e is not None) else None
            write_run_meta(
                Path(out_stem).parent,
                run_id=run_tag,
                trace_kind="nsys",
                step_window=step_win,
                extra={"profile_ranks": list(ranks)},
                rank_zero_only=False,
            )

        trace = prof.get("nsys_trace") or ["nvtx", "cuda"]
        cmd = [
            "nsys",
            "profile",
            "-s",
            "none",
            "-t",
            ",".join(trace),
            "--capture-range=cudaProfilerApi",
            f"--capture-range-end={prof.get('nsys_capture_range_end') or 'stop'}",
            "--force-overwrite",
            "true",
            "-o",
            out_stem,
        ]
        if _truthy(prof.get("nsys_gpu_metrics")):
            cmd.append("--gpu-metrics-device=all")
        cmd.extend(prof.get("nsys_extra_args") or [])
        cmd.extend([sys.executable, "-u", *sys.argv])  # sys.argv[0] == ./pretrain.py

        os.environ[_SENTINEL] = "1"
        if _truthy(prof.get("nvtx_contract")):
            os.environ[_NVTX_CONTRACT_ENV] = "1"
        logger.warning("[profiler_rsi] rank %d re-exec under nsys → %s", rank, out_stem)
        os.execvp("nsys", cmd)
    except Exception as e:  # fail-open: never break training
        logger.warning("[profiler_rsi] maybe_reexec skipped (%s: %s)", type(e).__name__, e)


def _current_rank() -> int:
    for k in ("RANK", "OMPI_COMM_WORLD_RANK", "LOCAL_RANK"):
        v = os.environ.get(k)
        if v is not None:
            try:
                return int(v)
            except ValueError:
                pass
    return 0


def _read_profiling_cfg() -> dict | None:
    """Resolve the `profiling` block before torch. Hydra compose first, env fallback."""
    cfg = _compose_profiling()
    if cfg is not None:
        return cfg
    return _env_profiling()


def _compose_profiling() -> dict | None:
    try:
        config_path, config_name, overrides = _parse_argv(sys.argv[1:])
        if not config_name:
            return None
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from omegaconf import OmegaConf

        config_dir = os.path.abspath(config_path or "conf")
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            composed = compose(config_name=config_name, overrides=overrides)
        if "profiling" not in composed:
            return None
        # resolve=False avoids pulling in unrelated interpolations (bos:// etc.).
        block = OmegaConf.to_container(composed.profiling, resolve=False)
        return block if isinstance(block, dict) else None
    except Exception as e:
        logger.warning("[profiler_rsi] hydra compose for profiling failed (%s); trying env fallback", e)
        return None


def _env_profiling() -> dict | None:
    if not _truthy(os.environ.get("PROFILER_RSI_NSYS")):
        return None
    ranks_raw = os.environ.get("PROFILER_RSI_RANKS", "0")
    try:
        ranks = [int(r) for r in ranks_raw.replace(",", " ").split()]
    except ValueError:
        ranks = [0]
    return {
        "use_nsys_profiler": True,
        "profile_ranks": ranks,
        "nsys_out_dir": os.environ.get("PROFILER_RSI_OUT_DIR"),
        "nsys_run_tag": os.environ.get("PROFILER_RSI_RUN_TAG", ""),
        "emit_run_meta": _truthy(os.environ.get("PROFILER_RSI_EMIT_RUN_META", "1")),
        "nvtx_contract": _truthy(os.environ.get(_NVTX_CONTRACT_ENV, "0")),
    }


def _parse_argv(argv: list[str]) -> tuple[str | None, str | None, list[str]]:
    """Extract --config-path/-cp, --config-name/-cn, and hydra key=value overrides."""
    config_path = None
    config_name = None
    overrides: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--config-path", "-cp", "--config-dir", "-cd") and i + 1 < len(argv):
            config_path = argv[i + 1]
            i += 2
            continue
        if a in ("--config-name", "-cn") and i + 1 < len(argv):
            config_name = argv[i + 1]
            i += 2
            continue
        if a.startswith("--config-path=") or a.startswith("--config-dir="):
            config_path = a.split("=", 1)[1]
            i += 1
            continue
        if a.startswith("--config-name="):
            config_name = a.split("=", 1)[1]
            i += 1
            continue
        # hydra override tokens: `key=value`, `+group=opt`, `++k=v`, `~k`
        if not a.startswith("-") and ("=" in a or a.startswith("+") or a.startswith("~")):
            overrides.append(a)
        i += 1
    return config_path, config_name, overrides
