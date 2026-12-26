# profiler_rsi

配置驱动的训练 profiling 采集、零依赖 Execution Graph 依赖图诊断引擎、R-Tree 窗口索引与统一交互工作台（作为 `nemo_erniebot` 的 `third_party` 子模块独立维护）。

核心采集层与分析引擎**纯 Python stdlib（含内建 `sqlite3` R-Tree），零外部依赖**；Web 工作台 `view` 仅在安装 `[view]` 可选依赖时按需使用。

## 1. 端到端统一架构

```
Capture / Monitoring                  Unified Analysis & Index                 Unified Workbench (view)
────────────────────                  ────────────────────────                 ────────────────────────
• nsys (.nsys-rep / .sqlite)   ──┐                                        ┌──▶ 实验库 (#/)
• torch.profiler (.json[.gz])  ──┼──▶ ExecutionInstance IR ──▶ .rsi/      ├──▶ 单实验工作台 (#/exp/{id})
• StepTracker (.jsonl)         ──┘      (taxonomy + passes)    ├─ summary.json   (Nsight 级 Minimap + 泳道)
• run_meta.json + rsi:* NVTX                                   └─ timeline.sqlite ──▶ /api/timeline (<50ms)
                                                                          └──▶ 跨实验对比 (#/compare)
```

- **统一隐藏缓存目录（`.rsi/`）**：目录型 trace 落在 `<dir>/.rsi/`，单文件 trace 落在 `<parent>/.<name>.rsi/`（只读目录自动 fallback 到 `--cache-dir` / `~/.cache/profiler_rsi/`），绝不污染原始 trace 扫描：
  - `summary.json`（Schema `rsi.v3`，`<220 KB`）：含 KPI、100% 墙钟守恒 Overlap、Phase/Module 拆解、Kernel Hotspots、PG `w_p`/`c_p`、Sync/DMA 气泡、Critical Path、Diagnose、What-If Presets、全步 Minimap 及默认 1s 高清焦点窗口（`swimlane.v2`）。
  - `timeline.sqlite`（纯 stdlib `sqlite3` R-Tree 索引，可用 `--summary-only` 关闭）：支持任意时间窗口 `<50ms` 按需流式拉取未合并的单核/通信块与短标签，无需常驻多 GB 内存或重复解析大 trace。

## 2. 采集与监控层（Capture & Monitoring）

在环路里的采集机制（PyTorch Profiler / NVTX / nsys 开始-停止窗口 / memory snapshot）复用 Megatron-Bridge 的实现，由单一配置源 `config.profiling`（`RsiProfilingConfig`）驱动：

- `launch.maybe_reexec()`：在 `import torch` 前运行的 nsys self-reexec shim，按 `profile_ranks` 门控并 fail-open（绝不中断训练）。
- `config.RsiProfilingConfig`：继承 Bridge `ProfilingConfig`，除 nsys 启动参数外，提供 Phase-3 元数据契约选项（均向后兼容、默认零侵入）：
  - `emit_run_meta: bool = True`：自动落盘同目录 `run_meta.json`（topology / model config / perf / step_window / rank_hosts / git_sha），供 `view` 自动发现并填充实验信息。
  - `nvtx_contract: bool = False`：启用轻量结构化 `rsi:*` NVTX 标记（`rsi_phase` / `rsi_module` / `rsi_comm` / `rsi_clock_anchor`），使 `.nsys-rep` 与 Chrome Trace 获得 100% 对等的阶段/模块归因、多 PG `w_p`/`c_p` 拆分与多卡时钟对齐。
  - `use_execution_graph_tracker: bool = False` & `execution_graph_tracker_interval: int = 10`：可选轻量级常驻采样 `StepTracker`，每 N 步在步末单次 sync 写出几十 KB JSONL，并自动维护 `run_meta.json`。
- `paths`：产出路径策略，强制落 workspace，禁 `/tmp`、`/`。

### 常用启动示例（在 `nemo_erniebot` 里）

```bash
# nsys（kernel 级，self-reexec）
bash script/train.sh --config-path conf/mai_ladder --config-name dsv4/l12_nsys

# PyTorch Profiler（多卡 PG 通信 / Chrome Trace）
bash script/train.sh --config-path conf/mai_ladder --config-name dsv4/l12_torch
```

命令行可覆盖步窗与 rank：`profiling.profile_step_start=10 profiling.profile_step_end=12 profiling.profile_ranks=[0]`。

### 在训练脚本中按需接入元数据与 NVTX 契约（可选，零开销）

```python
from profiler_rsi import (
    StepTracker,
    rsi_clock_anchor,
    rsi_comm,
    rsi_module,
    rsi_phase,
    write_run_meta,
)

# 1. 写出 run_meta.json（rank0 原子写入，fail-open）
write_run_meta(out_dir, run_id="qwen4_ep8", topology={"tp": 1, "ep": 8, "dp": 1}, perf={"tok_s": 75000})

# 2. 结构化 NVTX 标记（默认关闭零开销；传 enabled=True 或设 PROFILER_RSI_NVTX_CONTRACT=1 开启）
with rsi_phase("fwd", step=step), rsi_module("moe", layer=layer_id):
    with rsi_comm("all_to_all", pg="EXPERT_MODEL_PARALLEL_GROUP", ranks=range(8)):
        ...

# 3. 轻量 StepTracker（自动步窗/间隔采样 + JSONL + run_meta.json）
tracker = cfg.profiling.build_step_tracker(topology={"world_size": 8, "ep": 8})
with tracker.step(step):
    with tracker.track("moe_dispatch_fwd", comm_semantics="standalone_local", comm_scope="ep"):
        ...
```

## 3. 统一 CLI

```bash
# 一键索引（构建 .rsi/{summary.json, timeline.sqlite}，支持 .nsys-rep/.sqlite/.json[.gz]/.jsonl 与多卡目录）
profiler_rsi ingest <trace|dir> [--summary-only] [--cache-dir DIR] [--force]
profiler_rsi analyze --all <trace|dir>                                  # 等价于统一 ingest

# Agent-RSI 自动化性能调优四命令闭环（纯 stdlib，<=8KB token 预算，<50ms 窗口钻取，stdout 纯 JSON）
profiler_rsi brief <trace|dir> [--json | --md] [--top 6] [--max-chars 8000] [--ingest]
profiler_rsi query <trace|dir> [--window LO HI] [--rank R] [--lane compute|comm|h2d|d2h|sync|nvtx|all] [--op REGEX] [--summary] [--json | --md]
profiler_rsi diff <base> <cand> [--json | --md] [--gate-pct 0.80] [--cache-dir DIR]

# 确定性无头分析（统一底层引擎与 8+1 分类词表，纯 stdlib）
profiler_rsi analyze overlap|kernels|streams|attribute <trace.sqlite> [--window LO HI]
profiler_rsi report <chrome_trace.json[.gz]> [--top 30]

# Execution Graph 深度诊断、对比、What-If 与离线导出
profiler_rsi execution-graph analyze <trace|dir> [--window LO HI] [--json]
profiler_rsi execution-graph diagnose <trace_dir> [--tau-ms 0.1 --theta-ms 2.0]
profiler_rsi execution-graph simulate <trace> --kernel-pattern 'REGEX' --factor 0.6
profiler_rsi execution-graph compare <base_trace> <cand_trace> [--window LO HI]
profiler_rsi execution-graph report <trace|dir|summary.json> -o report.html      # 离线单文件交互 HTML 报告
profiler_rsi execution-graph export-trace <trace|dir> -o overlay.json.gz [--diagnose --window LO HI --merge-rank 0]

# 统一交互工作台（需安装 optional extra: uv pip install -e 'third_party/nemo-profiler-rsi[view]'）
profiler_rsi view --dir <trace_root> [--manifest <ladder.json>] [--host 0.0.0.0 --port 8351]
```

> **Agent-RSI 规范与闭环手册**：详见 [docs/AGENT_RSI.md](docs/AGENT_RSI.md)（含 `ingest -> brief -> query -> diff` 闭环、退出码契约 `0/2/3`、`rsi.{brief,query,diff}.v1` JSON Schema 与防幻觉护栏）。

`python -m profiler_rsi` 及 `python -m profiler_rsi.{analyze,view,report,execution_graph.cli}` 全部保持向后兼容。

## 4. 统一交互工作台（`profiler_rsi view`）

基于 Starlette + Uvicorn（本机 stdlib `http.server` 有 ACL 补丁，不使用）与 Cauldron/EDF 设计语言，纯原生 JS/Canvas/SVG，零 CDN 与外网依赖：

- **实验库（`#/`）**：自动融合 manifest 策展实验（如 `examples/dsv4_ladder.json`）与 `--dir` 下自动发现的 `.nsys-rep` / `.sqlite` / 多卡 `rank-*.json.gz` / `.jsonl`（附带 `run_meta.json`）；非阻塞 秒开，未索引实验一键后台异步分析（`POST /api/jobs/analyze`）。
- **单实验工作台（`#/exp/{id}`）**：统一 KPI 条 + **内置 Nsight 风格交互重叠泳道**（顶部 44px 全步 Minimap/Phase 带 + 默认 1s 高清焦点 + 内联标签 + 缩放时经 `/api/timeline` 实时拉取 `timeline.sqlite` 微秒级块）+ 100% 墙钟守恒 Overlap / Phase / Module 拆解 + 可折叠深层诊断抽屉（PG Wait/Body、DMA HoL、Kernel 四象限、关键路径、慢卡根因、What-If 仿真）。
  - `tracelight` 为**可选外部深度工具**（仅当 `.nsys-rep` 且 `tracelight` 在线时显示次级跳转按钮，未安装绝不留空框）；支持导出轻量增强轨 `.json.gz` 供离线 Perfetto 工具查看（零外网链接）。
- **跨实验对比（`#/compare`）**：支持 `.nsys-rep` 与 `.json.gz` 跨格式同台对比，呈现核心指标矩阵（Δ vs 基准）、100% 墙钟预算、Execution Graph 步长因果瀑布图、统一 8 槽 Kernel 构成与配置 Diff。

## 5. 性能优化 Skills（`.claude/skills/`）

本仓自维护的训练性能优化 skill 位于 `.claude/skills/`（与只读上游 `third_party/kda/skills/` 互补）：

- `perf-tuning-loop`：端到端训练性能调优总控闭环与实验纪律（主入口）。
- `train-memory-topology`：显存账本、并行拓扑（TP/CP/EP/PP/SP）选型、重算粒度与 CPU Offload 量化决策。
- `nsys-trace-diagnosis`：基于 `profiler_rsi analyze` / `execution-graph` 的诊断、NVTX 归因与瓶颈指纹库。
- `kernel-fusion-playbook`：训练侧 PyTorch/Triton 算子融合、后端选型与四级 Loss Parity 验证门禁。
- `install-nsys`：nsys 安装与 `profiler_rsi` 采集配置排障。
- 底层单核微架构分析（只读上游，勿修改）：`third_party/kda/skills/{ncu-report-skill,KernelWiki}`。
