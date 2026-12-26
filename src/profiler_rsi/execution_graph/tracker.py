"""Lightweight opt-in EventTracker & StepTracker for Execution Graph runtime collection.

Pure stdlib at import time (lazy ``torch`` import only when GPU sampling is active).
Integrates cleanly with ``RsiProfilingConfig`` (``use_execution_graph_tracker``, ``emit_run_meta``,
``nvtx_contract``, ``execution_graph_tracker_interval``), ``run_meta.json``, and step-windowed
JSONL emission.

Design invariants:
- Disabled by default (``enabled=False``): zero overhead on non-sampled steps.
- No mid-step host-device synchronization: records pooled ``torch.cuda.Event`` pairs on
  the current stream and queries elapsed times ONLY once at ``end_step()``.
- Records host wall-clock step anchors (``h_start_us``, ``h_end_us``) paired with GPU step
  span ``t_end_us`` so ``align.calibrate_shared_clock`` eliminates oscillator drift.
- Fail-open: any exception is logged once and suppressed so profiling never kills training.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import socket
import tempfile
import time
from typing import Any, Iterator, Sequence

from profiler_rsi.execution_graph.ir import CommSemantics

logger = logging.getLogger(__name__)


class EventTracker:
    """Step-sampled GPU event tracker emitting compact per-rank JSONL for Execution Graph."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        out_dir: str | Path | None = None,
        sample_steps: set[int] | None = None,
        sample_interval: int = 20,
        rank: int | None = None,
        host: str | None = None,
        topology: dict[str, Any] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.sample_steps = set(sample_steps) if sample_steps is not None else None
        self.sample_interval = max(1, int(sample_interval))
        self.rank = int(os.environ.get("RANK", "0")) if rank is None else int(rank)
        self.host = host or socket.gethostname()
        self.topology = dict(topology) if topology is not None else {}

        self._active_step: int | None = None
        self._step_start_evt: Any = None
        self._step_end_evt: Any = None
        self._h_start_us: float = 0.0
        self._last_step_ms: float | None = None
        self._event_pool: dict[str, tuple[Any, Any]] = {}
        self._step_records: list[dict[str, Any]] = []
        self._call_seq: int = 0
        self._warned = False

    def _warn_once(self, msg: str, exc: Exception) -> None:
        if not self._warned:
            self._warned = True
            logger.warning("[profiler_rsi.execution_graph.EventTracker] %s: %s (fail-open)", msg, exc)

    def should_sample(self, step: int) -> bool:
        if not self.enabled:
            return False
        if self.sample_steps is not None:
            return step in self.sample_steps
        return step > 0 and (step % self.sample_interval == 0)

    def start_step(self, step: int) -> bool:
        """Begin sampling ``step`` if selected. Returns True iff sampling is active."""
        self._active_step = None
        self._step_records.clear()
        self._call_seq = 0
        if not self.should_sample(step):
            return False
        try:
            import torch

            if not torch.cuda.is_available():
                return False
            if self._step_start_evt is None:
                self._step_start_evt = torch.cuda.Event(enable_timing=True)
                self._step_end_evt = torch.cuda.Event(enable_timing=True)
            self._step_start_evt.record()
            # Anchor host wall clock right after recording step-start.
            self._h_start_us = time.time() * 1e6
            self._active_step = step
            return True
        except Exception as exc:
            self._warn_once("start_step failed", exc)
            return False

    @contextmanager
    def track(
        self,
        op: str,
        *,
        kind: str | None = None,
        microbatch: int = 0,
        chunk: int = 0,
        layer: int = 0,
        stream: str = "compute",
        comm_semantics: str = CommSemantics.LOCAL_COMPUTE.value,
        comm_scope: str | None = None,
        workload: float | None = None,
    ) -> Iterator[None]:
        """Record start/end CUDA events around an operation (zero-cost no-op when inactive)."""
        if self._active_step is None:
            yield
            return
        seq = self._call_seq
        self._call_seq += 1
        key = f"{microbatch}:{chunk}:{layer}:{op}:{seq}"
        try:
            import torch

            pair = self._event_pool.get(key)
            if pair is None:
                pair = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                self._event_pool[key] = pair
            ev_s, ev_e = pair
            ev_s.record()
        except Exception as exc:
            self._warn_once("track enter failed", exc)
            yield
            return
        try:
            yield
        finally:
            try:
                ev_e.record()
                self._step_records.append(
                    {
                        "op": op,
                        "kind": kind or op,
                        "microbatch": microbatch,
                        "chunk": chunk,
                        "layer": layer,
                        "stream": stream,
                        "comm_semantics": comm_semantics,
                        "comm_scope": comm_scope,
                        "workload": workload,
                        "ev_s": ev_s,
                        "ev_e": ev_e,
                    }
                )
            except Exception as exc:
                self._warn_once("track exit failed", exc)

    def _write_jsonl_atomic(self, out_path: Path, lines: list[dict[str, Any]]) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in lines)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(out_path.parent),
                prefix=f".{out_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tf:
                tmp_path = Path(tf.name)
                tf.write(raw)
                tf.flush()
            os.replace(tmp_path, out_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return out_path

    def end_step(self) -> Path | None:
        """Finalize active step, query deferred GPU elapsed times once, and flush JSONL."""
        if self._active_step is None:
            return None
        step = self._active_step
        self._active_step = None
        try:
            import torch

            self._step_end_evt.record()
            torch.cuda.synchronize()
            h_end_us = time.time() * 1e6
            t_end_us = float(self._step_start_evt.elapsed_time(self._step_end_evt)) * 1e3
            self._last_step_ms = round(max(t_end_us, 0.0) / 1e3, 3)

            lines: list[dict[str, Any]] = [
                {
                    "type": "step_anchor",
                    "step": step,
                    "rank": self.rank,
                    "host": self.host,
                    "h_start_us": self._h_start_us,
                    "h_end_us": h_end_us,
                    "t_end_us": max(t_end_us, 1.0),
                    "topology": self.topology,
                }
            ]
            for rec in self._step_records:
                s_local = float(self._step_start_evt.elapsed_time(rec["ev_s"])) * 1e3
                e_local = float(self._step_start_evt.elapsed_time(rec["ev_e"])) * 1e3
                lines.append(
                    {
                        "type": "op",
                        "step": step,
                        "rank": self.rank,
                        "microbatch": rec["microbatch"],
                        "chunk": rec["chunk"],
                        "layer": rec["layer"],
                        "op": rec["op"],
                        "kind": rec["kind"],
                        "stream": rec["stream"],
                        "comm_semantics": rec["comm_semantics"],
                        "comm_scope": rec["comm_scope"],
                        "start_local_us": s_local,
                        "end_local_us": max(s_local, e_local),
                        "workload": rec["workload"],
                    }
                )
            self._step_records.clear()

            if self.out_dir is None:
                return None
            out_path = self.out_dir / f"execution_graph_rank{self.rank}_step{step}.jsonl"
            return self._write_jsonl_atomic(out_path, lines)
        except Exception as exc:
            self._warn_once("end_step failed", exc)
            self._step_records.clear()
            return None


class StepTracker(EventTracker):
    """High-level trainer step tracker integrating step-window JSONL, NVTX contract, and ``run_meta.json``.

    Supports:
    - Bounded ``step_window=(start, end)`` (half-open ``[start, end)``) OR periodic
      ``sample_interval`` / explicit ``sample_steps``.
    - Rank gating via ``profile_ranks`` (empty/``None`` = all ranks).
    - Optional ``rsi:*`` NVTX markers on step boundaries (``rsi_clock_anchor``) and tracked ops.
    - Automatic atomic ``run_meta.json`` emission (rank 0 only, fail-open).
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        out_dir: str | Path | None = None,
        step_window: tuple[int, int] | Sequence[int] | None = None,
        sample_steps: set[int] | None = None,
        sample_interval: int = 10,
        profile_ranks: Sequence[int] | None = None,
        rank: int | None = None,
        host: str | None = None,
        topology: dict[str, Any] | None = None,
        model_config: dict[str, Any] | None = None,
        perf: dict[str, Any] | None = None,
        run_id: str | None = None,
        label: str | None = None,
        sub: str | None = None,
        trace_kind: str = "execution_graph_tracker",
        emit_run_meta: bool = True,
        nvtx_contract: bool = False,
    ) -> None:
        super().__init__(
            enabled=enabled,
            out_dir=out_dir,
            sample_steps=sample_steps,
            sample_interval=sample_interval,
            rank=rank,
            host=host,
            topology=topology,
        )
        self.step_window: tuple[int, int] | None = None
        if step_window is not None:
            sw = [int(x) for x in step_window]
            if len(sw) == 2 and sw[1] > sw[0]:
                self.step_window = (sw[0], sw[1])
        self.profile_ranks: set[int] | None = (
            {int(r) for r in profile_ranks} if profile_ranks else None
        )
        self.model_config: dict[str, Any] = dict(model_config) if model_config else {}
        self.perf: dict[str, Any] = dict(perf) if perf else {}
        self.run_id = run_id
        self.label = label
        self.sub = sub
        self.trace_kind = trace_kind
        self.emit_run_meta = bool(emit_run_meta)
        self.nvtx_contract = bool(nvtx_contract)
        self._emitted_steps: list[int] = []
        self._meta_written = False

    @classmethod
    def from_config(
        cls,
        cfg: Any,
        *,
        topology: dict[str, Any] | None = None,
        model_config: dict[str, Any] | None = None,
        perf: dict[str, Any] | None = None,
        run_id: str | None = None,
        label: str | None = None,
        sub: str | None = None,
        rank: int | None = None,
        host: str | None = None,
    ) -> "StepTracker":
        """Build a ``StepTracker`` from an ``RsiProfilingConfig`` (or duck-typed object/dict)."""
        def _get(name: str, default: Any = None) -> Any:
            if isinstance(cfg, dict):
                return cfg.get(name, default)
            return getattr(cfg, name, default)

        from profiler_rsi.paths import run_output_dir

        enabled = bool(_get("use_execution_graph_tracker", False))
        interval = max(1, int(_get("execution_graph_tracker_interval", 10) or 10))
        explicit_dir = str(_get("execution_graph_tracker_out_dir", "") or "")
        nsys_out = _get("nsys_out_dir", None)
        run_tag = str(_get("nsys_run_tag", "") or "")
        out_dir = (
            run_output_dir(explicit_dir, "", create=False)
            if explicit_dir
            else run_output_dir(nsys_out, run_tag, create=False)
        )
        step_s = _get("profile_step_start", None)
        step_e = _get("profile_step_end", None)
        use_nsys = bool(_get("use_nsys_profiler", False))
        use_torch = bool(_get("use_pytorch_profiler", False))
        trace_kind = "nsys" if use_nsys else ("torch_chrome" if use_torch else "execution_graph_tracker")
        step_window = (
            (int(step_s), int(step_e))
            if (step_s is not None and step_e is not None and int(step_e) > int(step_s))
            else None
        )
        ranks = _get("profile_ranks", None)
        return cls(
            enabled=enabled,
            out_dir=out_dir,
            step_window=step_window if (use_nsys or use_torch) else None,
            sample_interval=interval,
            profile_ranks=ranks if ranks else None,
            rank=rank,
            host=host,
            topology=topology,
            model_config=model_config,
            perf=perf,
            run_id=run_id or run_tag or None,
            label=label,
            sub=sub,
            trace_kind=trace_kind,
            emit_run_meta=bool(_get("emit_run_meta", True)),
            nvtx_contract=bool(_get("nvtx_contract", False)),
        )

    def should_sample(self, step: int) -> bool:
        if not self.enabled:
            return False
        if self.profile_ranks is not None and self.rank not in self.profile_ranks:
            return False
        if self.sample_steps is not None:
            return step in self.sample_steps
        if self.step_window is not None:
            return self.step_window[0] <= step < self.step_window[1]
        return step > 0 and (step % self.sample_interval == 0)

    def record_perf(
        self,
        *,
        tok_s: float | None = None,
        tflops: float | None = None,
        mfu: float | None = None,
        step_ms: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Record declared/measured performance metrics to include in ``run_meta.json``."""
        for k, v in (("tok_s", tok_s), ("tflops", tflops), ("mfu", mfu), ("step_ms", step_ms)):
            if v is not None:
                self.perf[k] = float(v)
        if extra:
            for k, v in extra.items():
                if v is not None:
                    self.perf[str(k)] = v

    def flush_run_meta(self, *, extra: dict[str, Any] | None = None, rank_zero_only: bool = True) -> Path | None:
        """Atomically write/update sibling ``run_meta.json``. Fail-open."""
        if not self.emit_run_meta or self.out_dir is None:
            return None
        if rank_zero_only and self.rank != 0:
            return None
        from profiler_rsi.launch import write_run_meta

        perf = dict(self.perf)
        if self._last_step_ms is not None and "step_ms" not in perf:
            perf["step_ms"] = self._last_step_ms
        sw: list[int] | None = None
        if self.step_window is not None:
            sw = [self.step_window[0], self.step_window[1]]
        elif self._emitted_steps:
            sw = [min(self._emitted_steps), max(self._emitted_steps) + 1]
        merged_extra = dict(extra) if extra else {}
        if self._emitted_steps:
            merged_extra.setdefault("sampled_steps", list(self._emitted_steps))
        out = write_run_meta(
            self.out_dir,
            run_id=self.run_id,
            label=self.label,
            sub=self.sub,
            trace_kind=self.trace_kind,
            topology=self.topology,
            config=self.model_config,
            perf=perf or None,
            step_window=sw,
            rank_hosts={str(self.rank): self.host},
            extra=merged_extra or None,
            rank_zero_only=False,
        )
        if out is not None:
            self._meta_written = True
        return out

    @contextmanager
    def step(self, step: int) -> Iterator[bool]:
        """Step lifecycle context manager yielding whether this step is actively sampled."""
        from profiler_rsi.launch import rsi_clock_anchor

        nvtx_on = self.nvtx_contract
        if nvtx_on:
            rsi_clock_anchor(step=step, edge="start", rank=self.rank, enabled=True)
        active = self.start_step(step)
        try:
            yield active
        finally:
            if active:
                flushed = self.end_step()
                if flushed is not None:
                    self._emitted_steps.append(step)
            if nvtx_on:
                rsi_clock_anchor(step=step, edge="end", rank=self.rank, enabled=True)
            if self.emit_run_meta and (active or not self._meta_written):
                self.flush_run_meta()

    @contextmanager
    def track(
        self,
        op: str,
        *,
        kind: str | None = None,
        microbatch: int = 0,
        chunk: int = 0,
        layer: int = 0,
        stream: str = "compute",
        comm_semantics: str = CommSemantics.LOCAL_COMPUTE.value,
        comm_scope: str | None = None,
        workload: float | None = None,
    ) -> Iterator[None]:
        """Track an op with GPU events (when sampled) and optional ``rsi:*`` NVTX markers."""
        if not self.nvtx_contract:
            with super().track(
                op,
                kind=kind,
                microbatch=microbatch,
                chunk=chunk,
                layer=layer,
                stream=stream,
                comm_semantics=comm_semantics,
                comm_scope=comm_scope,
                workload=workload,
            ):
                yield
            return

        from profiler_rsi.launch import rsi_comm, rsi_module

        is_comm = comm_semantics != CommSemantics.LOCAL_COMPUTE.value
        nvtx_cm = (
            rsi_comm(op, pg=comm_scope or "default", enabled=True)
            if is_comm
            else rsi_module(kind or op, layer=layer, enabled=True)
        )
        with nvtx_cm:
            with super().track(
                op,
                kind=kind,
                microbatch=microbatch,
                chunk=chunk,
                layer=layer,
                stream=stream,
                comm_semantics=comm_semantics,
                comm_scope=comm_scope,
                workload=workload,
            ):
                yield
