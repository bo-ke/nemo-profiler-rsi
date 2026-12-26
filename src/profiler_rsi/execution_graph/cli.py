"""CLI for ``profiler_rsi execution-graph {analyze,diagnose,simulate,compare,report,export-trace}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from profiler_rsi.execution_graph import align as malign
from profiler_rsi.execution_graph.align import (
    load_chrome_trace,
    load_chrome_traces,
    load_event_tracker_jsonl,
    load_nsys_sqlite,
)
from profiler_rsi.execution_graph import cache as mcache
from profiler_rsi.execution_graph import export_trace as mexport
from profiler_rsi.execution_graph.ir import ExecutionInstance
from profiler_rsi.execution_graph import passes, report_html, simulate
from profiler_rsi import tools


def load_auto(
    target: str | Path,
    *,
    merge_gap_us: float = 50.0,
    window_s: tuple[float, float] | None = None,
) -> ExecutionInstance:
    """Auto-detect trace format (.nsys-rep, .sqlite, .json/.json.gz, .jsonl, or multi-rank dir)."""
    p = Path(target)
    if mcache.has_cache_name(p):
        raise ValueError(
            f"{p} is an Execution Graph cache file, not a raw trace "
            "(pass the raw trace path, or use `execution_graph report` / `execution_graph compare` on caches)"
        )
    # Delegate to align.load_auto if available (unified multi-rank nsys/chrome/jsonl loader)
    align_load_auto = getattr(malign, "load_auto", None)
    if callable(align_load_auto) and not p.is_dir():
        return align_load_auto(p, merge_gap_us=merge_gap_us, window_s=window_s)

    if p.is_dir():
        jsonls = sorted(f for f in p.glob("*.jsonl") if f.is_file() and not f.name.startswith("."))
        if jsonls:
            return load_event_tracker_jsonl(jsonls)
        traces = [
            f for f in (sorted(p.glob("*.json.gz")) + sorted(p.glob("*.json")))
            if mcache.is_raw_chrome_trace_file(f)
        ]
        if traces:
            return load_chrome_traces(traces, merge_gap_us=merge_gap_us)
        nsys_reps = sorted(f for f in p.glob("*.nsys-rep") if f.is_file() and not f.name.startswith("."))
        if nsys_reps:
            sqlites = [tools.ensure_sqlite(r) for r in nsys_reps]
            load_multi_sq = getattr(malign, "load_nsys_sqlites", None)
            if len(sqlites) > 1 and callable(load_multi_sq):
                return load_multi_sq(sqlites, window_s=window_s, merge_gap_us=merge_gap_us)
            return load_nsys_sqlite(sqlites[0], window_s=window_s, merge_gap_us=merge_gap_us)
        sqlites = sorted(
            f for f in p.glob("*.sqlite")
            if f.is_file() and not f.name.startswith(".") and f.name != mcache.TIMELINE_INDEX_NAME
        )
        if sqlites:
            load_multi_sq = getattr(malign, "load_nsys_sqlites", None)
            if len(sqlites) > 1 and callable(load_multi_sq):
                return load_multi_sq(sqlites, window_s=window_s, merge_gap_us=merge_gap_us)
            return load_nsys_sqlite(sqlites[0], window_s=window_s, merge_gap_us=merge_gap_us)
        raise FileNotFoundError(
            f"No supported trace files (.nsys-rep/.sqlite/.json/.json.gz/.jsonl) found in {p}"
        )

    name = p.name.lower()
    if name.endswith(".nsys-rep"):
        sq = tools.ensure_sqlite(p)
        return load_nsys_sqlite(sq, window_s=window_s, merge_gap_us=merge_gap_us)
    if name.endswith(".jsonl"):
        return load_event_tracker_jsonl(p)
    if name.endswith(".sqlite"):
        return load_nsys_sqlite(p, window_s=window_s, merge_gap_us=merge_gap_us)
    if name.endswith(".json") or name.endswith(".json.gz"):
        return load_chrome_trace(p, merge_gap_us=merge_gap_us)
    raise ValueError(f"Unsupported trace format: {p}")


def _print_analyze(report: dict[str, Any]) -> None:
    s = report["summary"]
    cp = report["critical_path"]
    ov = report["comm_overlap"]
    hs = report["host_submission_stalls"]
    print(
        f"[Execution Graph Observe] source={s['source_kind']} ranks={len(s['ranks'])} "
        f"ops={s['op_nodes']} kernels={s['kernel_events']} step_span={s['step_span_ms']:.2f} ms"
    )
    if s["flags"]:
        print(f"  flags: {s['flags']}")

    print(
        f"\n=== Critical Path ===\n"
        f"  |P| = {cp['path_length_ms']:.2f} ms  gap+skew = {cp['gap_and_skew_ms']:.2f} ms  "
        f"Tukey outlier impact Omega_P = {cp['outlier_impact_ms']:.2f} ms ({cp['outlier_impact_pct']:.1f}%)"
    )
    print(f"  {'kind':<22} {'share%':>7} {'ms':>10} {'count':>8}")
    for k, v in list(cp["kind_shares"].items())[:12]:
        print(f"  {k:<22} {v['share_pct']:>7.2f} {v['total_ms']:>10.2f} {v['count']:>8}")

    print(f"\n=== Comm & Memcpy Overlap (Eq. 5) ===")
    if ov["single_rank_no_rendezvous"]:
        print("  note: single-rank trace (single_rank_no_rendezvous=True; barrier wait w_p not separable)")
    elif ov.get("clock_unaligned_no_rendezvous"):
        print("  note: multi-rank traces missing baseTimeNanoseconds (clock_unaligned_no_rendezvous=True; skipped w_p split)")
    if ov["comm_by_kind"]:
        print("  Comm:")
        for k, v in ov["comm_by_kind"].items():
            print(
                f"    {k:<18} raw={v['raw_per_rank_ms']:.2f}ms wait={v['barrier_wait_per_rank_ms']:.2f}ms "
                f"body={v['comm_body_per_rank_ms']:.2f}ms cov={v['coverage_pct']:.1f}% "
                f"exposed={v['exposed_per_rank_ms']:.2f}ms"
            )
    if ov.get("comm_by_op"):
        print("  Comm by NCCL Op:")
        for k, v in ov["comm_by_op"].items():
            print(
                f"    {k:<18} raw={v['raw_per_rank_ms']:.2f}ms wait={v['barrier_wait_per_rank_ms']:.2f}ms "
                f"body={v['comm_body_per_rank_ms']:.2f}ms cov={v['coverage_pct']:.1f}% "
                f"exposed={v['exposed_per_rank_ms']:.2f}ms (cnt={v['count']})"
            )
    if ov.get("comm_by_pg"):
        print("  Comm by Process Group:")
        for k, v in ov["comm_by_pg"].items():
            print(
                f"    {k:<28} raw={v['raw_per_rank_ms']:.2f}ms wait={v['barrier_wait_per_rank_ms']:.2f}ms "
                f"body={v['comm_body_per_rank_ms']:.2f}ms cov={v['coverage_pct']:.1f}% "
                f"exposed={v['exposed_per_rank_ms']:.2f}ms (cnt={v['count']})"
            )
    if ov["memcpy_by_kind"]:
        print("  Memcpy (DtoH/HtoD/DtoD):")
        for k, v in ov["memcpy_by_kind"].items():
            print(
                f"    {k:<18} total={v['total_per_rank_ms']:.2f}ms cov={v['coverage_pct']:.1f}% "
                f"exposed={v['exposed_per_rank_ms']:.2f}ms (cnt={v['count']})"
            )

    if hs.get("applicable"):
        print(
            f"\n=== Host-Submission Stalls (Sec 3.2) ===\n"
            f"  GPU busy = {hs['gpu_busy_ms']:.2f} ms ({hs['gpu_busy_pct']:.1f}%)  "
            f"GPU idle = {hs['gpu_idle_ms']:.2f} ms ({hs['gpu_idle_pct']:.1f}%)\n"
            f"  host_submission_stall = {hs['host_submission_stall_ms']:.2f} ms "
            f"({hs['host_submission_stall_pct_of_span']:.1f}% of span)  "
            f"device_sync_idle = {hs['device_sync_idle_ms']:.2f} ms"
        )
        for row in hs["host_stall_by_category"][:8]:
            print(f"    {row['category']:<20} stall={row['host_stall_ms']:.2f}ms (cnt={row['count']})")
        cpu_causes = hs.get("top_cpu_stall_causes") or []
        if cpu_causes:
            print(f"  Top CPU-Op Stall Causes (attributed={hs.get('cpu_attributed_idle_ms', 0.0):.2f} ms):")
            for row in cpu_causes[:8]:
                print(
                    f"    {row['op'][:44]:<44} stall={row['stall_ms']:.2f}ms "
                    f"(cnt={row['count']}, max={row['max_ms']:.2f}ms, ranks={len(row['ranks'])})"
                )

    ds = report.get("device_sync_serialization") or {}
    if ds.get("applicable") and ds.get("total_device_sync_ms", 0.0) > 0.0:
        unres = ds.get("unresolved_device_sync_count", 0)
        unres_note = f"  unresolved_device={unres}" if unres else ""
        print(
            f"\n=== Cross-Stream Device-Sync Serialization ===\n"
            f"  cudaDeviceSynchronize total = {ds['total_device_sync_ms']:.2f} ms "
            f"(blocking={ds['blocking_sync_count']}/{ds['total_sync_count']})  "
            f"serialized_async_streams = {ds['serialized_async_ms']:.2f} ms{unres_note}"
        )
        for row in ds.get("side_stream_breakdown", [])[:6]:
            dev_tag = f" dev={row['device_id']}" if row.get("device_id") is not None else ""
            print(
                f"    stream={row['stream']:<6}{dev_tag} {row['category']:<18} "
                f"serialized={row['serialized_ms']:.2f}ms (syncs={row['sync_count']})"
            )

    dma = report.get("dma_window_analysis") or {}
    if dma.get("applicable") and (dma.get("total_h2d_ms", 0.0) > 0.0 or dma.get("total_d2h_ms", 0.0) > 0.0):
        unattr = dma.get("hol_unattributable_count", 0)
        unattr_note = f"  unattributable={unattr}" if unattr else ""
        print(
            f"\n=== DMA Contention, HoL Blocking & Safe Compute Windows ===\n"
            f"  H2D = {dma['total_h2d_ms']:.2f} ms  D2H = {dma['total_d2h_ms']:.2f} ms  "
            f"bidir_overlap = {dma['bidir_dma_overlap_ms']:.2f} ms "
            f"({dma['bidir_dma_overlap_pct_of_min']:.1f}% of min)\n"
            f"  D2H HoL blocked = {dma['hol_blocked_ms']:.2f} ms "
            f"(events={dma['hol_blocked_count']}){unattr_note}  "
            f"d2h_free_windows = {dma['d2h_free_window_count']} ({dma['d2h_free_window_total_ms']:.2f} ms)  "
            f"h2d_free_windows = {dma['h2d_free_window_count']} ({dma['h2d_free_window_total_ms']:.2f} ms)"
        )

    kh = report.get("kernel_hotspots") or {}
    if kh.get("applicable") and kh.get("hotspots"):
        print(
            f"\n=== Top Kernel Hotspots (total={kh['total_kernel_ms']:.2f} ms, "
            f"on_cp={kh['total_on_critical_path_ms']:.2f} ms, unique={kh['unique_kernels']}) ==="
        )
        print(f"  {'kernel':<44} {'cat':<14} {'ms/rk':>8} {'pct%':>6} {'cp_ms':>8} {'cnt':>6} {'cv':>6} {'skew':>6}")
        for row in kh["hotspots"][:10]:
            print(
                f"  {str(row['name'])[:44]:<44} {str(row['category'])[:14]:<14} "
                f"{row['per_rank_ms']:>8.2f} {row['pct_of_total_kernel_ms']:>6.2f} "
                f"{row['on_critical_path_ms']:>8.2f} {row['count']:>6d} "
                f"{row['cv']:>6.2f} {row['rank_skew_ratio']:>6.2f}"
            )

    sb = report.get("sync_bubbles") or {}
    if sb.get("applicable") and (sb.get("sync_bubble_ms", 0.0) > 0.0 or sb.get("sync_drain_bubble_ms", 0.0) > 0.0):
        unres = sb.get("unresolved_sync_bubble_count", 0)
        unres_note = f"  unresolved_device={unres}" if unres else ""
        print(
            f"\n=== Stream-Sync GPU Idle Bubbles ===\n"
            f"  sync_bubble = {sb['sync_bubble_ms']:.2f} ms  "
            f"drain_refill_bubble = {sb['sync_drain_bubble_ms']:.2f} ms  "
            f"(gpu_idle={sb['gpu_idle_ms']:.2f} ms, syncs={sb['bubble_sync_count']}/{sb['total_stream_sync_count']}){unres_note}"
        )
        for row in sb.get("by_cpu_op", [])[:8]:
            print(
                f"    {str(row['op'])[:44]:<44} direct={row['bubble_ms']:>7.2f}ms "
                f"drain={row['drain_bubble_ms']:>7.2f}ms (cnt={row['count']}, max={row['max_drain_ms']:.2f}ms)"
            )


def _print_diagnose(rep: dict[str, Any]) -> None:
    print(
        f"[Execution Graph Diagnose] blocking={rep['blocking_count']} anomalous={rep['anomalous_count']} "
        f"root_causes={rep['root_cause_count']} (tau={rep['tau_ms']}ms, theta={rep['theta_ms']}ms)"
    )
    if rep["machines"]:
        print("\n=== Ranked Suspect Hosts ===")
        for m in rep["machines"][:10]:
            print(
                f"  host={m['host']:<20} roots={m['root_cause_count']} anom={m['anomalous_count']} "
                f"delay={m['total_root_delay_ms']:.2f}ms class={m['fault_class']} ranks={m['affected_ranks']}"
            )
    if rep["root_causes"]:
        print("\n=== Top Root-Cause Graph Nodes ===")
        for rc in rep["root_causes"][:10]:
            print(
                f"  {rc['node_id']:<36} host={rc['host']} ev={rc['evidence_ms']:.2f}ms "
                f"(dd={rc['delta_d_ms']:+.2f}ms, dg={rc['delta_g_ms']:+.2f}ms) sig={rc['dominant_signal']}"
            )


def _parse_kv_float(spec: str) -> tuple[str, float]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"Expected KIND=FLOAT, got {spec!r}")
    k, v = spec.rsplit("=", 1)
    return k.strip(), float(v)


def _opt_window(raw: list[float] | None) -> tuple[float, float] | None:
    if not raw:
        return None
    lo, hi = float(raw[0]), float(raw[1])
    if hi <= lo:
        raise ValueError(f"--window requires LO_S < HI_S, got [{lo}, {hi}]")
    return (lo, hi)


def cmd_analyze(args: argparse.Namespace) -> int:
    win = _opt_window(args.window)
    inst = load_auto(args.trace, merge_gap_us=args.merge_gap_us, window_s=win)
    rep = passes.observe(inst, window_s=win)
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        _print_analyze(rep)
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    win = _opt_window(args.window)
    inst = load_auto(args.trace, merge_gap_us=args.merge_gap_us, window_s=win)
    rep = passes.diagnose(inst, tau_ms=args.tau_ms, theta_ms=args.theta_ms)
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        _print_diagnose(rep)
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    win = _opt_window(args.window)
    inst = load_auto(args.trace, merge_gap_us=args.merge_gap_us, window_s=win)
    transforms = []
    labels = []
    for item in args.scale or []:
        kinds, factor = _parse_kv_float(item)
        transforms.append(simulate.scale_op_kind(kinds, factor))
        labels.append(f"scale({kinds}*{factor})")
    for item in args.kernel_pattern or []:
        if "=" in item and args.factor is None:
            pat, factor = _parse_kv_float(item)
        elif args.factor is not None:
            pat, factor = item, float(args.factor)
        else:
            print(
                f"--kernel-pattern {item!r} requires --factor FLOAT or REGEX=FACTOR syntax",
                file=sys.stderr,
            )
            return 2
        transforms.append(simulate.scale_kernel_pattern(pat, factor))
        labels.append(f"scale_kernel({pat}*{factor})")
    for item in args.hide or []:
        kinds, ratio = _parse_kv_float(item)
        transforms.append(simulate.hide_comm_or_memcpy(kinds, overlap_ratio=ratio))
        labels.append(f"hide({kinds}@{ratio:.2f})")
    for kinds in args.equalize or []:
        transforms.append(simulate.equalize_group(kinds, scope=args.scope))
        labels.append(f"equalize({kinds},scope={args.scope})")

    if not transforms:
        print(
            "Specify at least one transform: --scale KIND=FACTOR, --kernel-pattern REGEX --factor F, "
            "--hide KIND=RATIO, or --equalize KIND",
            file=sys.stderr,
        )
        return 2

    def _composed(x: ExecutionInstance) -> ExecutionInstance:
        cur = x
        for fn in transforms:
            cur = fn(cur)
        return cur

    rep = simulate.symmetric_experiment(
        inst,
        candidate_transform=_composed,
        metric=args.metric,
        include_observations=args.include_obs,
    )
    rep["transforms"] = labels
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(
            f"[Execution Graph Simulate] transforms={', '.join(labels)} metric={rep['metric']} "
            f"(replay_drift={rep['self_consistency_drift_pct']:.4f}%)\n"
            f"  baseline = {rep['baseline_value']:.2f}  candidate = {rep['candidate_value']:.2f}  "
            f"saved = {rep['saved_ms']:.2f} ms  delta = {rep['delta_pct']:+.2f}%  "
            f"est_mfu_rel_gain = {rep['estimated_mfu_relative_gain_pct']:+.2f}%"
        )
    return 0


def _fmt_opt_num(val: float | None, *, signed: bool = False, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return (f"{val:+.2f}{suffix}" if signed else f"{val:.2f}{suffix}")


def _print_compare(rep: dict[str, Any]) -> None:
    b = rep.get("baseline") or {}
    c = rep.get("candidate") or {}
    print(
        f"[Execution Graph Compare] baseline={b.get('source_kind') or 'n/a'} (ranks={b.get('rank_count', 0)})  vs  "
        f"candidate={c.get('source_kind') or 'n/a'} (ranks={c.get('rank_count', 0)})"
    )
    print(f"\n=== Headline Metrics (ms) ===")
    print(f"  {'metric':<26} {'base':>10} {'cand':>10} {'delta':>10} {'delta%':>9}")
    for name, row in (rep.get("metrics") or {}).items():
        if not isinstance(row, dict):
            continue
        print(
            f"  {name:<26} {_fmt_opt_num(row.get('base')):>10} {_fmt_opt_num(row.get('cand')):>10} "
            f"{_fmt_opt_num(row.get('delta'), signed=True):>10} "
            f"{_fmt_opt_num(row.get('delta_pct'), signed=True, suffix='%'):>9}"
        )
    kd = rep.get("kind_deltas") or []
    if kd:
        print(f"\n=== Critical-Path Op-Kind Deltas (ms) ===")
        print(f"  {'kind':<22} {'base':>10} {'cand':>10} {'delta':>10} {'delta%':>9}")
        for row in kd[:12]:
            print(
                f"  {str(row.get('kind', '')):<22} {_fmt_opt_num(row.get('base_ms')):>10} "
                f"{_fmt_opt_num(row.get('cand_ms')):>10} "
                f"{_fmt_opt_num(row.get('delta_ms'), signed=True):>10} "
                f"{_fmt_opt_num(row.get('delta_pct'), signed=True, suffix='%'):>9}"
            )
    pgd = rep.get("comm_pg_deltas") or []
    if pgd:
        print(f"\n=== Process-Group Collective Deltas (per-rank ms) ===")
        print(f"  {'pg':<28} {'base_raw':>10} {'cand_raw':>10} {'d_raw':>10} {'d_wait':>10}")
        for row in pgd[:10]:
            print(
                f"  {str(row.get('pg', ''))[:28]:<28} {_fmt_opt_num(row.get('base_raw_ms')):>10} "
                f"{_fmt_opt_num(row.get('cand_raw_ms')):>10} "
                f"{_fmt_opt_num(row.get('delta_raw_ms'), signed=True):>10} "
                f"{_fmt_opt_num(row.get('delta_wait_ms'), signed=True):>10}"
            )
    knd = rep.get("kernel_deltas") or []
    if knd:
        print(f"\n=== Top Kernel Hotspot Deltas (per-rank ms) ===")
        print(f"  {'kernel':<44} {'base':>9} {'cand':>9} {'delta':>9} {'delta%':>8}")
        for row in knd[:10]:
            print(
                f"  {str(row.get('name', ''))[:44]:<44} {_fmt_opt_num(row.get('base_ms')):>9} "
                f"{_fmt_opt_num(row.get('cand_ms')):>9} "
                f"{_fmt_opt_num(row.get('delta_ms'), signed=True):>9} "
                f"{_fmt_opt_num(row.get('delta_pct'), signed=True, suffix='%'):>8}"
            )


def _load_obs_for_compare(
    target: str | Path,
    *,
    merge_gap_us: float,
    window_s: tuple[float, float] | None,
) -> dict[str, Any]:
    p = Path(target)
    if mcache.is_cache_file(p):
        return (mcache.load_cache(p).get("observe") or {})
    inst = load_auto(p, merge_gap_us=merge_gap_us, window_s=window_s)
    return passes.observe(inst, window_s=window_s)


def cmd_compare(args: argparse.Namespace) -> int:
    win = _opt_window(args.window)
    rep = passes.compare_observations(
        _load_obs_for_compare(args.baseline, merge_gap_us=args.merge_gap_us, window_s=win),
        _load_obs_for_compare(args.candidate, merge_gap_us=args.merge_gap_us, window_s=win),
    )
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        _print_compare(rep)
    return 0


def _load_or_build_report_payload(
    target: str | Path,
    *,
    window_s: tuple[float, float] | None,
    merge_gap_us: float,
    run_diagnose: bool,
    tau_ms: float,
    theta_ms: float,
    what_if_mode: str,
    cache_path: str | Path | None,
    use_cache: bool,
    force: bool,
    build_timeline: bool = True,
    cache_dir: str | Path | None = None,
    title: str | None = None,
) -> tuple[dict[str, Any], Path | None]:
    res = mcache.ingest_trace(
        target,
        window_s=window_s,
        merge_gap_us=merge_gap_us,
        run_diagnose=run_diagnose,
        tau_ms=tau_ms,
        theta_ms=theta_ms,
        what_if_mode=what_if_mode,
        build_timeline=build_timeline,
        force=force,
        cache_root=cache_dir,
        explicit_cache_path=cache_path,
        write_cache=use_cache,
        title=title,
    )
    return res["payload"], res["summary_path"]


def cmd_ingest(args: argparse.Namespace) -> int:
    win = _opt_window(args.window)
    what_if_mode = "on" if args.what_if_presets else ("off" if args.no_what_if else "auto")
    res = mcache.ingest_trace(
        args.trace,
        window_s=win,
        merge_gap_us=args.merge_gap_us,
        run_diagnose=not args.no_diagnose,
        tau_ms=args.tau_ms,
        theta_ms=args.theta_ms,
        what_if_mode=what_if_mode,
        build_timeline=not args.summary_only,
        force=args.force,
        cache_root=args.cache_dir,
        title=args.title,
    )
    out_info = {
        "target": str(args.trace),
        "cached": bool(res["cached"]),
        "schema_version": res["payload"].get("schema_version"),
        "trace_kind": res["payload"].get("trace_kind"),
        "summary_path": str(res["summary_path"]) if res["summary_path"] else None,
        "timeline_path": str(res["timeline_path"]) if res["timeline_path"] else None,
        "has_timeline_index": bool(res["payload"].get("has_timeline_index")),
    }
    if args.json:
        print(json.dumps(out_info, ensure_ascii=False, indent=2))
    else:
        status = "cached" if out_info["cached"] else "built"
        tidx = f" | timeline={out_info['timeline_path']}" if out_info["timeline_path"] else ""
        print(f"[profiler_rsi ingest] {status} {out_info['summary_path']}{tidx}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    win = _opt_window(args.window)
    what_if_mode = "on" if args.what_if_presets else ("off" if args.no_what_if else "auto")

    if args.compare:
        if args.trace:
            print("Specify either <trace> or --compare BASE CAND, not both", file=sys.stderr)
            return 2
        base_target, cand_target = args.compare
        base_payload, _ = _load_or_build_report_payload(
            base_target,
            window_s=win,
            merge_gap_us=args.merge_gap_us,
            run_diagnose=not args.no_diagnose,
            tau_ms=args.tau_ms,
            theta_ms=args.theta_ms,
            what_if_mode="off",
            cache_path=None,
            use_cache=not args.no_cache,
            force=args.force,
            build_timeline=not args.summary_only,
            cache_dir=args.cache_dir,
        )
        cand_payload, saved_cache = _load_or_build_report_payload(
            cand_target,
            window_s=win,
            merge_gap_us=args.merge_gap_us,
            run_diagnose=not args.no_diagnose,
            tau_ms=args.tau_ms,
            theta_ms=args.theta_ms,
            what_if_mode=what_if_mode,
            cache_path=args.cache,
            use_cache=not args.no_cache,
            force=args.force,
            build_timeline=not args.summary_only,
            cache_dir=args.cache_dir,
            title=args.title,
        )
        payload = dict(cand_payload)
        payload["compare"] = passes.compare_observations(
            base_payload.get("observe") or {},
            cand_payload.get("observe") or {},
        )
        if not args.title:
            payload["title"] = f"{Path(base_target).name} vs {Path(cand_target).name}"
    else:
        if not args.trace:
            print("Provide <trace|dir|cache.execution_graph.json> or --compare BASE CAND", file=sys.stderr)
            return 2
        payload, saved_cache = _load_or_build_report_payload(
            args.trace,
            window_s=win,
            merge_gap_us=args.merge_gap_us,
            run_diagnose=not args.no_diagnose,
            tau_ms=args.tau_ms,
            theta_ms=args.theta_ms,
            what_if_mode=what_if_mode,
            cache_path=args.cache,
            use_cache=not args.no_cache,
            force=args.force,
            build_timeline=not args.summary_only,
            cache_dir=args.cache_dir,
            title=args.title,
        )

    out_path = report_html.write_html_report(payload, args.output, title=args.title)
    size_kb = out_path.stat().st_size / 1024.0
    cache_note = f" | cache={saved_cache}" if saved_cache else ""
    print(f"[Execution Graph Report] wrote {out_path} ({size_kb:.1f} KB){cache_note}")
    return 0


def cmd_export_trace(args: argparse.Namespace) -> int:
    win = _opt_window(args.window)
    inst = load_auto(args.trace, merge_gap_us=args.merge_gap_us, window_s=win)
    out_path, counts = mexport.write_perfetto_overlay(
        inst,
        args.output,
        run_diagnose=args.diagnose,
        window_s=win,
        merge_rank=args.merge_rank,
        min_cp_dur_us=args.min_cp_us,
    )
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"[Execution Graph Export-Trace] wrote {out_path} ({size_kb:.1f} KB) "
        f"events={counts}"
    )
    return 0


def build_parser(ap: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    ap = ap or argparse.ArgumentParser(prog="profiler_rsi execution-graph")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("analyze", help="Observation passes (critical path, overlap, host/sync/DMA stalls, hotspots)")
    p1.add_argument("trace", help="Trace file (.json/.json.gz/.sqlite/.jsonl) or multi-rank trace directory")
    p1.add_argument(
        "--window",
        nargs=2,
        type=float,
        metavar=("LO_S", "HI_S"),
        default=None,
        help="Optional relative time window [LO_S, HI_S] in seconds",
    )
    p1.add_argument("--merge-gap-us", type=float, default=50.0)
    p1.add_argument("--json", action="store_true")
    p1.set_defaults(func=cmd_analyze)

    p2 = sub.add_parser("diagnose", help="Root-cause straggler & fault localization")
    p2.add_argument("trace")
    p2.add_argument("--window", nargs=2, type=float, metavar=("LO_S", "HI_S"), default=None)
    p2.add_argument("--tau-ms", type=float, default=0.1)
    p2.add_argument("--theta-ms", type=float, default=2.0)
    p2.add_argument("--merge-gap-us", type=float, default=50.0)
    p2.add_argument("--json", action="store_true")
    p2.set_defaults(func=cmd_diagnose)

    p3 = sub.add_parser("simulate", help="Gap-preserving symmetric what-if replay")
    p3.add_argument("trace")
    p3.add_argument("--window", nargs=2, type=float, metavar=("LO_S", "HI_S"), default=None)
    p3.add_argument("--scale", action="append", metavar="KIND=FACTOR", help="Scale op kind duration by factor")
    p3.add_argument(
        "--kernel-pattern",
        action="append",
        metavar="REGEX[=FACTOR]",
        help="Scale matched KernelIR duration inside OpNodes (pair with --factor or use REGEX=FACTOR)",
    )
    p3.add_argument("--factor", type=float, default=None, help="Scale factor for --kernel-pattern")
    p3.add_argument("--hide", action="append", metavar="KIND=RATIO", help="Hide exposed comm/memcpy (0..1)")
    p3.add_argument("--equalize", action="append", metavar="KIND", help="Equalize op kind across parallel group")
    p3.add_argument("--scope", default="ep", help="Parallel group scope for --equalize (default: ep)")
    p3.add_argument("--metric", default="step_end_us", choices=("step_end_us", "step_span_us", "critical_path_ms"))
    p3.add_argument("--merge-gap-us", type=float, default=50.0)
    p3.add_argument("--include-obs", action="store_true")
    p3.add_argument("--json", action="store_true")
    p3.set_defaults(func=cmd_simulate)

    p4 = sub.add_parser("compare", help="Compare two traces (baseline vs candidate) across Execution Graph metrics")
    p4.add_argument("baseline", help="Baseline trace file or multi-rank directory")
    p4.add_argument("candidate", help="Candidate trace file or multi-rank directory")
    p4.add_argument("--window", nargs=2, type=float, metavar=("LO_S", "HI_S"), default=None)
    p4.add_argument("--merge-gap-us", type=float, default=50.0)
    p4.add_argument("--json", action="store_true")
    p4.set_defaults(func=cmd_compare)

    p5 = sub.add_parser(
        "report",
        help="Generate standalone offline HTML diagnosis/compare report (with <300KB .execution_graph.json cache)",
    )
    p5.add_argument("trace", nargs="?", default=None, help="Trace file, multi-rank directory, or .execution_graph.json cache")
    p5.add_argument("-o", "--output", default="execution_graph_report.html", help="Output HTML file path")
    p5.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASE", "CAND"),
        default=None,
        help="Generate A/B comparison waterfall report from two traces or .execution_graph.json caches",
    )
    p5.add_argument("--window", nargs=2, type=float, metavar=("LO_S", "HI_S"), default=None)
    p5.add_argument("--title", default=None, help="Optional custom report title")
    p5.add_argument("--no-diagnose", action="store_true", help="Skip root-cause diagnosis")
    p5.add_argument("--tau-ms", type=float, default=0.1)
    p5.add_argument("--theta-ms", type=float, default=2.0)
    wf_grp = p5.add_mutually_exclusive_group()
    wf_grp.add_argument(
        "--what-if-presets",
        action="store_true",
        help="Force running automatic what-if presets (enabled by default on 1-rank, opt-in on multi-rank)",
    )
    wf_grp.add_argument("--no-what-if", action="store_true", help="Skip automatic what-if presets")
    p5.add_argument("--cache", default=None, help="Explicit summary.json / .execution_graph.json cache file path")
    p5.add_argument("--cache-dir", default=None, help="Override fallback cache root directory")
    p5.add_argument("--summary-only", action="store_true", help="Skip building timeline.sqlite R-Tree index")
    p5.add_argument("--no-cache", action="store_true", help="Do not read or write .rsi cache")
    p5.add_argument("--force", action="store_true", help="Ignore existing cache and recompute")
    p5.add_argument("--merge-gap-us", type=float, default=50.0)
    p5.set_defaults(func=cmd_report)

    p7 = sub.add_parser(
        "ingest",
        help="Ingest a trace/dir (.nsys-rep/.sqlite/.json.gz/.jsonl) into unified .rsi/ cache (summary.json + timeline.sqlite)",
    )
    p7.add_argument("trace", help="Trace file or multi-rank directory")
    p7.add_argument("--window", nargs=2, type=float, metavar=("LO_S", "HI_S"), default=None)
    p7.add_argument("--title", default=None, help="Optional custom title")
    p7.add_argument("--no-diagnose", action="store_true", help="Skip root-cause diagnosis")
    p7.add_argument("--tau-ms", type=float, default=0.1)
    p7.add_argument("--theta-ms", type=float, default=2.0)
    wf_ing = p7.add_mutually_exclusive_group()
    wf_ing.add_argument("--what-if-presets", action="store_true", help="Force running automatic what-if presets")
    wf_ing.add_argument("--no-what-if", action="store_true", help="Skip automatic what-if presets")
    p7.add_argument("--summary-only", action="store_true", help="Write summary.json only; skip timeline.sqlite")
    p7.add_argument("--cache-dir", default=None, help="Override cache root directory")
    p7.add_argument("--force", action="store_true", help="Ignore existing cache and recompute")
    p7.add_argument("--merge-gap-us", type=float, default=50.0)
    p7.add_argument("--json", action="store_true")
    p7.set_defaults(func=cmd_ingest)

    p6 = sub.add_parser(
        "export-trace",
        help="Export lightweight Perfetto/Chrome Trace overlay tracks (optionally merged with 1 windowed rank)",
    )
    p6.add_argument("trace", help="Trace file or multi-rank directory")
    p6.add_argument("-o", "--output", default="execution_graph_overlay.json.gz", help="Output .json or .json.gz trace path")
    p6.add_argument("--diagnose", action="store_true", help="Include root-cause track")
    p6.add_argument("--window", nargs=2, type=float, metavar=("LO_S", "HI_S"), default=None)
    p6.add_argument(
        "--merge-rank",
        type=int,
        default=None,
        help="Optional rank ID whose raw Chrome trace events (clipped to --window) are fused alongside overlay tracks",
    )
    p6.add_argument("--min-cp-us", type=float, default=50.0, help="Min critical-path slice duration to emit (us)")
    p6.add_argument("--merge-gap-us", type=float, default=50.0)
    p6.set_defaults(func=cmd_export_trace)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
