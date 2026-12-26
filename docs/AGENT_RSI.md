# Agent-RSI Playbook & Programmatic Interface

`profiler_rsi` provides a **4-command, zero-dependency (pure Python stdlib), sub-second programmatic interface** built directly on the unified `.rsi/{summary.json, timeline.sqlite}` cache for autonomous LLM performance-optimization agents (Agent-RSI).

## 1. Canonical RSI Closed Loop

```bash
# Step 0: Index raw trace once (writes .rsi/summary.json + .rsi/timeline.sqlite)
profiler_rsi ingest <base_trace_or_dir>

# Step 1: Read token-budgeted diagnostic brief (<= 8 KB / ~1.5k tokens, pure JSON on stdout)
profiler_rsi brief <base_trace_or_dir> --json --top 6

# Step 2: Sub-50ms drill-down on specific window/op/lane/rank (never re-parses raw traces)
profiler_rsi query <base_trace_or_dir> --window 132 232 --lane comm --json
profiler_rsi query <base_trace_or_dir> --window 1500 1700 --lane compute --summary --json

# Step 3: Verify projected savings before coding (optional What-If counterfactual replay)
profiler_rsi execution-graph simulate <base_trace_or_dir> --kernel-pattern '_gqa_bwd_dkv' --factor 0.70 --json

# Step 4: Implement optimization -> re-profile -> index candidate -> run keep/discard diff
profiler_rsi ingest <cand_trace_or_dir>
profiler_rsi diff <base_trace_or_dir> <cand_trace_or_dir> --gate-pct 0.80 --json
```

Use `--md` instead of `--json` when injecting diagnostics directly into an LLM prompt or human summary.

## 2. Exit Code Contract

All Agent-RSI commands strictly separate machine output (`stdout`) from progress/diagnostics/errors (`stderr`):

| Exit Code | Meaning | Agent Action |
|---:|---|---|
| `0` | Success (`stdout` is 100% pure JSON when `--json` is passed) | Parse `stdout` directly |
| `2` | Invalid arguments, nonexistent path, invalid regex/window, or corrupt cache | Fix invocation arguments; do not retry blindly |
| `3` | Target exists but is **not indexed** (or missing `.rsi/timeline.sqlite`) | Inspect `stderr` hint and explicitly run `profiler_rsi ingest <target>` (or pass `--ingest` on `brief`/`query`/`diff` to opt in) |

> **Small-trace convenience vs. Fail-fast guarantee**:
> - For small raw traces (`<= 20 MB` on disk), `brief`, `query`, and `diff` automatically run fast ingest on first read unless `--no-ingest` is passed (which always enforces strict exit code `3`).
> - For large traces (`> 20 MB`), commands NEVER silently stall for minutes parsing raw multi-GB traces unless `--ingest` is explicitly passed.
> - When an existing cache is outdated (`cache_rev < CACHE_REV` or trace files changed), `brief`/`query`/`diff` still return fast from cache with `meta.cache_stale: true` (and `stale_reason`), or refresh cleanly when `--ingest` is passed.

## 3. Command Reference & JSON Schemas

### 3.1 `profiler_rsi ingest <target> [--summary-only] [--force] [--cache-dir DIR]`
Parses `.nsys-rep`, `.sqlite`, `.json[.gz]`, `.jsonl`, or multi-rank session directories into `.rsi/{summary.json, timeline.sqlite}`.
- Do **not** pass `--summary-only` if the agent plans to use `profiler_rsi query`.
- Read-only source directories automatically fall back to `--cache-dir` or `~/.cache/profiler_rsi/`.

### 3.2 `profiler_rsi brief <target> [--json | --md] [--top 6] [--max-chars 8000] [--cache-dir DIR] [--ingest | --no-ingest]`
Emits **`schema_version = "rsi.brief.v1"`** (guaranteed valid JSON within `--max-chars`):

```json
{
  "schema_version": "rsi.brief.v1",
  "meta": {
    "target": "<path>",
    "trace_kind": "torch_chrome | nsys | execution_graph_tracker",
    "n_ranks": 8,
    "step_span_ms": 21860.46,
    "clock_alignment_mode": "base_time_ns | nvtx_clock_anchor | single_rank | unaligned",
    "has_timeline_index": true,
    "run_meta": {}
  },
  "wall_clock_budget": {
    "step_ms": 21860.46,
    "gpu_busy_pct": 95.38,
    "pure_compute_ms": 16306.436,
    "overlap_ms": 493.63,
    "exposed_comm_ms": 2801.461,
    "comm_wait_ms": 1134.384,
    "comm_body_ms": 1855.123,
    "exposed_dma_ms": 1248.361,
    "host_sync_stall_ms": 835.449,
    "idle_ms": 1010.572
  },
  "opportunities": [
    {
      "rank": 1,
      "id": "compute:qsa_bwd_dkv",
      "kind": "compute_kernel | comm_wait_straggler | comm_body_exposed | device_sync_serialization | dma_hol_blocking | dma_exposed_offload | host_submission_stall",
      "title": "...",
      "target_symbol": "...",
      "current_ms": 2777.858,
      "pct_of_step": 12.71,
      "estimated_save_ms": 833.357,
      "estimated_speedup_pct": 3.81,
      "confidence": "high | medium | low",
      "evidence": {},
      "window_ms": [0.0, 971.58],
      "next_probe_cmd": "profiler_rsi query ..."
    }
  ],
  "top_kernels": [
    {
      "short_label": "QSA_bwd_dkv",
      "raw_name": "...",
      "l1": "attn",
      "total_ms": 2777.858,
      "calls_per_rank": 320,
      "mean_us": 8680.81,
      "pct_gpu": 12.68,
      "cp_share": 15.0,
      "skew": 1.05,
      "what_if_2x_save_ms": 1388.929
    }
  ],
  "comm_pgs": [
    {
      "pg": "EXPERT_MODEL_PARALLEL_GROUP[0..7]",
      "wait_ms": 551.813,
      "body_ms": 1145.654,
      "wait_ratio": 0.325,
      "exposed_ms": 993.878,
      "straggler_rank": 3
    }
  ],
  "graph_skeleton": {
    "critical_nodes": [
      {
        "id": "backward:comp:attn",
        "phase": "backward",
        "label": "QSA Attention",
        "l1": "attn",
        "per_rank_ms": 4012.5,
        "cp_ms": 4012.5,
        "is_root_cause": false
      }
    ],
    "critical_edges": [
      {
        "src": "backward:comp:moe",
        "dst": "backward:comm:ep",
        "kind": "collective",
        "pg": "EXPERT_MODEL_PARALLEL_GROUP[0..7]",
        "wait_ms": 380.2,
        "exposed_ms": 620.4,
        "on_cp": true
      }
    ],
    "top_causal_chain": "r4:H2D(+Δg=62.2ms) -> collective(EP, w_p=100.0ms) -> r4:QSA_bwd(12.4ms)"
  },
  "caveats": ["..."]
}
```

**Conservation identity**: `pure_compute_ms + overlap_ms + exposed_comm_ms + exposed_dma_ms + idle_ms == step_ms` (100% wall-clock conserved, per-rank mean). `comm_wait_ms + comm_body_ms` decomposes total comm union, and `host_sync_stall_ms <= idle_ms` is the host/sync-attributed share of GPU idle.

**Execution Graph Dependency Skeleton (`graph_skeleton`, `< 1.5 KB`)**: Summarizes the folded `execution_graph_view.v1` execution DAG directly inside `brief` (auto-trimmed cleanly under tight `--max-chars`):
- `critical_nodes`: top 6 folded semantic nodes on global critical path `P` (`cp_ms` is global critical-path contribution, never divided by `n_ranks`; `per_rank_ms` is strictly per-rank).
- `critical_edges`: top 6 collective / sync-DMA / serial bottleneck edges.
- `top_causal_chain`: 1-line Root-cause propagation chain (or critical-path backbone on single-rank / unaligned traces). Also rendered as `## Execution Graph Dependency Skeleton` in `brief --md`.

### 3.3 `profiler_rsi query <target> [--window LO HI] [--rank R] [--lane all|compute|comm|h2d|d2h|dma|sync|nvtx] [--op REGEX] [--category L1] [--min-dur-ms F] [--limit 30] [--summary] [--ingest | --no-ingest] [--json | --md]`
Emits **`schema_version = "rsi.query.v1"`** directly over `.rsi/timeline.sqlite` R-Tree in `<50 ms` for windowed queries:
- Default mode returns chronological `events[]` (with `rank`, `lane`, `l1`, `stream_id`, `start_ms`, `end_ms`, `dur_ms`, `short_label`, `raw_name`, plus `pg`/`wait_ms`/`body_ms`/`is_straggler` for comm), exact `window_stats` (concurrent compute/comm/DMA overlap & active streams), and contextual `barriers[]`, `syncs[]`, `nvtx[]`.
- `--summary` mode aggregates matched events by `(raw_name, l1, stream_id)` returning `count`, `sum_ms`, `avg_ms`, `p95_ms`, `max_ms`, and `rank_count`.

### 3.4 `profiler_rsi diff <base> <cand> [--json | --md] [--gate-pct 0.80] [--cache-dir DIR] [--ingest | --no-ingest]`
Emits **`schema_version = "rsi.diff.v1"`** (supports cross-format `.nsys-rep` vs `.json.gz`):
- `verdict`: `{base_step_ms, cand_step_ms, delta_step_ms, speedup_pct, gate_pct, passes_gate, summary}`
- `causal_waterfall`: `{delta_compute_ms, delta_overlap_ms, delta_exposed_comm_ms, delta_dma_ms, delta_idle_ms}` (strictly conserves `delta_step_ms` within `<= 0.1 ms`), plus total-comm sub-attribution metadata `{delta_comm_wait_ms, delta_comm_body_ms}`.
- `wins[]`: top negative-delta improvements across kernels, L1 categories, comm PGs, and system stalls/syncs
- `regressions[]`: top positive-delta regressions (catches hidden sync/DMA/memory side effects immediately)
- `caveats[]`: flags rank-count mismatch, cross-format comparisons, step-span ratio skew, clock alignment gaps, high GPU idle, or stale caches.

### 3.5 Bidirectional Human ↔ Agent-RSI Deep-Link URLs (`profiler_rsi view`)

Both the Web UI (`profiler_rsi view`) and Agent-RSI CLI share an identical step-relative coordinate space `[0, step_span_ms]` so humans and agents can hand off exact time windows losslessly:

```text
#/exp/{id}?lo=<lo_ms>&hi=<hi_ms>&rank=<r>&mode=<single|multi>&spot=<op_pattern>
```

| Query Param | Meaning |
|---|---|
| `lo`, `hi` | Swimlane viewport bounds in step-relative milliseconds (`[lo, hi]`) |
| `rank` | Selected rank index (`0..N-1`) in `single` mode |
| `mode` | Swimlane layout: `multi` (all-rank overview) or `single` (per-rank CUDA/NCCL/DMA streams) |
| `spot` | Optional kernel/op substring or regex to highlight on the swimlane |

- **UI → Agent**: Click **复制 RSI Probe** on the swimlane toolbar / caliper / inspector to copy a runnable `profiler_rsi query <target> --window <lo> <hi> [--rank <r>] [--lane ...] [--op ...] --json` command, or **复制链接** to share the exact deep-link URL.
- **Agent → UI**: Construct `#/exp/{id}?lo=<w0>&hi=<w1>&mode=multi` directly from any `opportunity.window_ms` or `query` event interval.
- **Module invocation**: `python3 -m profiler_rsi {ingest|brief|query|diff|...}` is supported identically to the `profiler_rsi` console script.

## 4. Anti-Hallucination Rules for RSI Agents

1. **Read `caveats[]` before forming hypotheses**:
   - If `clock_alignment_mode` is `"single_rank"` or `"unaligned"`, NEVER claim a rank is a straggler or quote `comm_wait_ms` savings.
   - If `caveats[]` flags `partial_collective_matching`, do not assume `wait_ms == 0` means balanced ranks for unmatched collectives.
   - If `caveats[]` flags high `other` kernel share (`>=8%`), run `profiler_rsi query <target> --category other --summary --json` before dismissing compute hotspots.
   - If `caveats[]` flags high GPU idle (`>=50%`), verify active compute windows via `profiler_rsi query --window` before optimizing init/teardown artifacts.
2. **Ground every target in observed data**:
   - Select targets from `opportunities[]` / `top_kernels[]` / `comm_pgs[]` and inspect the exact `next_probe_cmd` before modifying code.
   - Treat `estimated_save_ms` as an analytical upper bound unless `evidence.what_if` is present; confirm critical-path impact with `profiler_rsi execution-graph simulate` when unsure.
3. **Enforce gate + regression check on every iteration**:
   - Only keep a candidate change when `diff.verdict.passes_gate == true` **and** `diff.regressions[]` contains no unexplained sync/DMA/comm regression **and** `diff.caveats[]` does not invalidate comparability (e.g., different rank counts or step counts).
