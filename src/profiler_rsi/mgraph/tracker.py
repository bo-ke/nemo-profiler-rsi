"""[Experimental SDK] Lightweight opt-in EventTracker for MGraph runtime collection (Section 4.1).

Note: Standalone zero-dependency SDK reserved for future always-on training-loop integration;
not wired into training recipes or ``RsiProfilingConfig`` by default.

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
import time
from typing import Any, Iterator

from profiler_rsi.mgraph.ir import CommSemantics

logger = logging.getLogger(__name__)


class EventTracker:
    """Step-sampled GPU event tracker emitting compact per-rank JSONL for MGraph."""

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
        self._event_pool: dict[str, tuple[Any, Any]] = {}
        self._step_records: list[dict[str, Any]] = []
        self._warned = False

    def _warn_once(self, msg: str, exc: Exception) -> None:
        if not self._warned:
            self._warned = True
            logger.warning("[profiler_rsi.mgraph.EventTracker] %s: %s (fail-open)", msg, exc)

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
            # Anchor host wall clock right after recording step-start (Section 2.2.1).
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
        key = f"{microbatch}:{chunk}:{layer}:{op}:{len(self._step_records)}"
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

    def end_step(self) -> Path | None:
        """Finalize active step, query deferred GPU elapsed times once, and flush JSONL."""
        if self._active_step is None:
            return None
        step = self._active_step
        self._active_step = None
        try:
            import torch

            self._step_end_evt.record()
            self._step_end_evt.synchronize()
            h_end_us = time.time() * 1e6
            t_end_us = float(self._step_start_evt.elapsed_time(self._step_end_evt)) * 1e3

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
            self.out_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.out_dir / f"mgraph_rank{self.rank}_step{step}.jsonl"
            with open(out_path, "wt", encoding="utf-8") as f:
                for row in lines:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return out_path
        except Exception as exc:
            self._warn_once("end_step failed", exc)
            self._step_records.clear()
            return None
