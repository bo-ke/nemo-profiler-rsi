"""profiler_rsi: unified profiling capture, Execution Graph analysis & visualization workbench.

Top-level exports are resolved lazily via ``__getattr__`` so importing ``profiler_rsi``
from the pre-torch shim never pulls in ``torch`` or ``megatron.bridge``.
"""

__all__ = [
    "maybe_reexec",
    "RsiProfilingConfig",
    "write_run_meta",
    "read_run_meta",
    "rsi_phase",
    "rsi_module",
    "rsi_comm",
    "rsi_clock_anchor",
    "set_nvtx_contract_enabled",
    "is_nvtx_contract_enabled",
    "EventTracker",
    "StepTracker",
]

_LAUNCH_EXPORTS = frozenset(
    {
        "maybe_reexec",
        "write_run_meta",
        "read_run_meta",
        "rsi_phase",
        "rsi_module",
        "rsi_comm",
        "rsi_clock_anchor",
        "set_nvtx_contract_enabled",
        "is_nvtx_contract_enabled",
    }
)


def __getattr__(name):
    # Lazy so importing the top-level package stays torch-free and Megatron-Bridge-free.
    if name in _LAUNCH_EXPORTS:
        from profiler_rsi import launch

        return getattr(launch, name)
    if name == "RsiProfilingConfig":
        from profiler_rsi.config import RsiProfilingConfig

        return RsiProfilingConfig
    if name in ("EventTracker", "StepTracker"):
        from profiler_rsi.execution_graph import tracker

        return getattr(tracker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
