"""RsiProfilingConfig: the single config source for profiler_rsi.

Subclasses Megatron-LM's ProfilingConfig so the training loop reads it as the
base type (use_nsys_profiler / use_pytorch_profiler / profile_step_* / profile_ranks
/ nvtx_ranges / record_memory_history all work unchanged). The extra fields here are
read only by the launch-layer shim and optional Phase-3 capture helpers, never by
the core training loop unless opted in.

Imports Megatron-LM, so this module is only imported at instantiate() time
(well after torch) — NOT from the pre-torch shim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

try:
    from megatron.training.config import ProfilingConfig
except ImportError:  # pragma: no cover - legacy Megatron-Bridge fallback
    from megatron.bridge.training.config import ProfilingConfig

from profiler_rsi.paths import DEFAULT_OUT_DIR


@dataclass(kw_only=True)
class RsiProfilingConfig(ProfilingConfig):
    """ProfilingConfig + launch-layer & metadata-contract knobs for profiler_rsi."""

    nsys_trace: list[str] = field(default_factory=lambda: ["nvtx", "cuda"])
    """nsys `-t` trace selectors."""

    nsys_out_dir: str = DEFAULT_OUT_DIR
    """Directory for .nsys-rep (forced under the workspace by paths.resolve_out_dir)."""

    nsys_run_tag: str = ""
    """Optional subdir under nsys_out_dir, e.g. 'dsv4_l12'."""

    nsys_gpu_metrics: bool = False
    """Pass --gpu-metrics-device=all (needs a recent nsys)."""

    nsys_extra_args: list[str] = field(default_factory=list)
    """Extra raw args appended to the nsys command line."""

    nsys_capture_range_end: str = "stop"
    """nsys --capture-range-end. 'stop' keeps the app running past the window (report
    flushed at process exit); 'stop-shutdown' ends the app at window end and flushes
    immediately — use for bounded profile runs so no final-save or external kill is needed."""

    # --- Phase 3 Capture Metadata Contract (opt-in, zero breaking changes) ---

    emit_run_meta: bool = True
    """Emit sibling ``run_meta.json`` (topology/config/perf/git_sha/rank_hosts) next to traces."""

    nvtx_contract: bool = False
    """Enable structured ``rsi:*`` NVTX markers (phase/mod/comm/clock_anchor) via launch helpers."""

    use_execution_graph_tracker: bool = False
    """Enable lightweight step-sampled Execution Graph ``StepTracker`` JSONL emission (orthogonal to nsys/torch)."""

    execution_graph_tracker_interval: int = 10
    """Sampling step interval for ``StepTracker`` when ``use_execution_graph_tracker=True`` (>= 1)."""

    execution_graph_tracker_out_dir: str = ""
    """Optional explicit output dir for tracker JSONL; defaults to resolved ``nsys_out_dir[/nsys_run_tag]``."""

    def validate(self) -> None:
        from profiler_rsi.paths import resolve_out_dir

        assert self.execution_graph_tracker_interval >= 1, (
            f"execution_graph_tracker_interval must be >= 1, got {self.execution_graph_tracker_interval}"
        )
        if self.memory_snapshot_path.startswith("/nemo_run") or self.memory_snapshot_path == "snapshot.pickle":
            self.memory_snapshot_path = f"{resolve_out_dir(self.nsys_out_dir)}/snapshot.pickle"
        super().validate()

    def resolved_run_dir(self, *, create: bool = False) -> str:
        """Return the resolved workspace output directory for this profiling config."""
        from profiler_rsi.paths import run_output_dir

        base = self.execution_graph_tracker_out_dir or self.nsys_out_dir
        tag = "" if self.execution_graph_tracker_out_dir else self.nsys_run_tag
        return run_output_dir(base, tag, create=create)

    def configure_runtime(self) -> None:
        """Apply process-level runtime toggles (currently ``nvtx_contract``). Fail-open."""
        from profiler_rsi.launch import set_nvtx_contract_enabled

        set_nvtx_contract_enabled(self.nvtx_contract)

    def build_step_tracker(
        self,
        *,
        topology: dict[str, Any] | None = None,
        model_config: dict[str, Any] | None = None,
        run_id: str | None = None,
        label: str | None = None,
        sub: str | None = None,
        rank: int | None = None,
        host: str | None = None,
    ):
        """Construct a ``StepTracker`` bound to this config (lazy import, zero overhead when disabled)."""
        from profiler_rsi.execution_graph.tracker import StepTracker

        return StepTracker.from_config(
            self,
            topology=topology,
            model_config=model_config,
            run_id=run_id,
            label=label,
            sub=sub,
            rank=rank,
            host=host,
        )
