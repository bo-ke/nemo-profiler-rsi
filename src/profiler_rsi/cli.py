"""Unified `profiler_rsi` entry point.

    profiler_rsi ingest <trace|dir> [--summary-only] [--force] [--cache-dir DIR]
    profiler_rsi brief <trace|dir> [--json | --md] [--top N] [--max-chars 8000] [--ingest]
    profiler_rsi query <trace|dir> [--window LO HI] [--rank R] [--lane ...] [--op REGEX] [--summary] [--json | --md]
    profiler_rsi diff <base> <cand> [--json | --md] [--gate-pct 0.80] [--cache-dir DIR]
    profiler_rsi analyze {streams,overlap,kernels,attribute} <trace.sqlite> [...]
    profiler_rsi analyze --all <trace|session-dir>     # aliases unified ingest
    profiler_rsi execution-graph {analyze,diagnose,simulate,compare,report,export-trace} <trace|dir> [...]
    profiler_rsi view [--dir ... --host ... --port ...]
    profiler_rsi report <chrome_trace.json[.gz]>

`python -m profiler_rsi.{analyze,view,report,execution_graph.cli}` keep working unchanged.
"""

import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: profiler_rsi {ingest|brief|query|diff|analyze|execution-graph|view|report} ...", file=sys.stderr)
        return 2
    if argv[0] in ("-h", "--help"):
        print(
            "usage: profiler_rsi {ingest|brief|query|diff|analyze|execution-graph|view|report} ...\n"
            "  ingest   Build unified .rsi/ cache (summary.json + timeline.sqlite R-Tree index)\n"
            "  brief    Token-budgeted RSI diagnostic brief from .rsi/summary.json (--json | --md)\n"
            "  query    Sub-50ms windowed drill-down & aggregation over .rsi/timeline.sqlite\n"
            "  diff     Baseline-vs-candidate keep/discard diff with causal waterfall & regressions\n"
            "  analyze  Deterministic nsys SQLite analysis or --all unified ingest\n"
            "  execution-graph Execution Graph dependency-graph analyze/diagnose/simulate/compare/report/export-trace\n"
            "  view     Launch unified interactive workbench SPA server\n"
            "  report   Summarize PyTorch Chrome trace per-op Top-N"
        )
        return 0
    cmd, rest = argv[0], argv[1:]

    if cmd == "ingest":
        from profiler_rsi.execution_graph import cli as eg_cli
        return eg_cli.main(["ingest", *rest])
    if cmd == "brief":
        from profiler_rsi import agent_rsi
        return agent_rsi.main_brief(rest)
    if cmd == "query":
        from profiler_rsi import agent_rsi
        return agent_rsi.main_query(rest)
    if cmd == "diff":
        from profiler_rsi import agent_rsi
        return agent_rsi.main_diff(rest)
    if cmd == "analyze":
        if "--all" in rest:
            from profiler_rsi.cache import analyze_all
            summary_only = "--summary-only" in rest
            cache_dir = None
            traces = []
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok in ("--all", "--summary-only"):
                    i += 1
                    continue
                if tok == "--cache-dir" and i + 1 < len(rest):
                    cache_dir = rest[i + 1]
                    i += 2
                    continue
                if tok.startswith("--cache-dir="):
                    cache_dir = tok.split("=", 1)[1]
                    i += 1
                    continue
                if not tok.startswith("-"):
                    traces.append(tok)
                i += 1
            if not traces:
                print("usage: profiler_rsi analyze --all <trace|dir> [--summary-only] [--cache-dir DIR]", file=sys.stderr)
                return 2
            for t in traces:
                analyze_all(t, force=True, summary_only=summary_only, cache_root=cache_dir)
                print(f"analyzed: {t}")
            return 0
        from profiler_rsi import analyze
        return analyze.main(rest)
    if cmd == "execution-graph":
        from profiler_rsi.execution_graph import cli as eg_cli
        return eg_cli.main(rest)
    if cmd == "view":
        from profiler_rsi import view
        return view.main(rest)
    if cmd == "report":
        from profiler_rsi import report
        return report.main(rest)
    print(f"unknown command: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
