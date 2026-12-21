# profiler_rsi

配置驱动的训练 profiling 接入，单独维护、作为 `nemo_erniebot` 的 third_party 子模块使用。

在环路里的采集机制（PyTorch Profiler / NVTX / nsys 开始-停止窗口 / memory snapshot）复用
Megatron-Bridge 的实现，由 `config.profiling` 驱动。本模块只负责 **启动层**：

- `launch.maybe_reexec()`：在 `import torch` 之前运行的 nsys self-reexec shim。按 `profile_ranks`
  门控，把进程 `os.execvp` 成 `nsys profile ... python ./pretrain.py`。非 nsys 后端为 no-op，
  任何异常 fail-open（绝不杀训练）。
- `config.RsiProfilingConfig`：Bridge `ProfilingConfig` 的子类，加 nsys 启动层字段。单一配置源。
- `paths`：产出路径策略，强制落 workspace，禁 `/tmp`、`/`。
- `report`：把 PyTorch Profiler 的 Chrome trace 聚成 per-op 耗时 Top-N（`python -m profiler_rsi.report`）。

## 用法（在 nemo_erniebot 里）

用一个薄 leaf config 选后端（`defaults:` 列表里拉可复用的 `_profiler_*` 片段，与 `_muon`/`_sigmoid`
同套路）。启动命令只换 `--config-name`：

```bash
# nsys（kernel 级，self-reexec）
bash script/train.sh --config-path conf/mai_ladder --config-name dsv4/l12_nsys

# PyTorch Profiler（纯进程内，导 chrome trace）
bash script/train.sh --config-path conf/mai_ladder --config-name dsv4/l12_torch
```

步窗/rank/trace 可命令行覆盖，如 `profiling.profile_step_start=10 profiling.profile_step_end=12
profiling.profile_ranks=[0]`。给别的档/数据版本加 profiling，仿照 `l12_nsys.yaml` 新建 leaf 即可。

`.nsys-rep` 导出 `.sqlite` 后可直接用下文 `profiler_rsi analyze` 确定性 CLI 分析（详见 `.claude/skills/nsys-trace-diagnosis/SKILL.md`）。

## 前端：产出索引页（可选）

不渲染 trace（交给 Nsight GUI / Perfetto / TensorBoard），只做"索引 + 下载 + Top-N 摘要 + Perfetto 跳转"。
栈用 uvicorn+starlette（本机 stdlib `http.server` 被打了 ACL 补丁，不能用）：

```bash
python -m profiler_rsi.view --dir /root/paddlejob/workspace/env_run/outputs/profiler_rsi \
    --host 0.0.0.0 --public-host <节点对外IP> --port 8351
```

- `--host 0.0.0.0` 绑所有网卡；`--public-host` 是写进下载/Perfetto 链接的**具体可达 IP**（不能是 0.0.0.0）。
- `.nsys-rep` → 下载后用 Nsight Systems 打开；`.json(.gz)` → Top-N 表 + Perfetto 一键打开；`.pickle` → 下载。
- 依赖按需装：`uv pip install -e 'third_party/nemo-profiler-rsi[view]'`。

## 分析 CLI(确定性、headless、我们自己维护)

查看器(tracelight / nsys-ai)是外部工具,只调用不 vendor。可复用的确定性分析放这里:

```bash
python -m profiler_rsi.analyze streams <trace.sqlite>        # 每条 CUDA stream 的角色(COMM/compute)与 GPU 占用
python -m profiler_rsi.analyze overlap <trace.sqlite>        # 通信/计算 overlap% + GPU 空转(bubble)
python -m profiler_rsi.analyze overlap <trace.sqlite> --window 20 40   # 只看相对起点 20-40s(避开 warmup)
python -m profiler_rsi.analyze kernels <trace.sqlite>       # kernel 启动分布:最耗时 / 最多次 / 按类别
python -m profiler_rsi.analyze attribute <trace.sqlite> --kernel indexFuncLargeIndex  # 按 NVTX(aten+shape)归因指定 kernel
```

通信 kernel 按名字识别(deep_ep / nccl),其余 GPU kernel 记为 compute。纯 stdlib sqlite3,无依赖。

## 分析仪表盘(view 的 /analyze)

`profiler_rsi view` 除了产出索引,还给每条 trace 一个**分析仪表盘** `/analyze?path=<trace|session-dir>`:
跑固定分析引擎(analyze 的 overlap/kernels/streams + traceshot 的 info/imbalance/gaps),把结果渲成表,
顶部一个**「在 tracelight 打开交互时间线」**按钮(新 tab,默认 `--tracelight-url http://<host>:8737`)。
开页现算 + 落盘缓存(`<trace>.rsi-analysis.json`),首次显示「分析中」自动刷新,之后秒开。多 rank session 额外出
imbalance/straggler 表。

## 统一 CLI

```bash
profiler_rsi analyze overlap|kernels|streams|attribute <trace.sqlite>   # 确定性分析
profiler_rsi analyze --all <trace|session-dir>                          # 跑全套、写缓存 JSON
profiler_rsi mgraph analyze <trace|dir> [--window LO HI] [--json]       # MGraph 依赖图深度观测
profiler_rsi mgraph diagnose <trace_dir> [--tau-ms 0.1 --theta-ms 2.0]  # MGraph 多卡 straggler 根因回溯
profiler_rsi mgraph simulate <trace> --kernel-pattern 'REGEX' --factor 0.6  # MGraph 保间隙 what-if 仿真
profiler_rsi mgraph compare <base_trace> <cand_trace> [--window LO HI]  # MGraph 优化前后结构化对比
profiler_rsi mgraph report <trace|dir|cache.mgraph.json> -o report.html # 生成离线单文件 HTML 交互报告（+ .mgraph.json 缓存）
profiler_rsi mgraph export-trace <trace|dir> -o overlay.json.gz [--diagnose --window LO HI --merge-rank 0]  # 导出 Perfetto 5 轨增强视图
profiler_rsi view --dir <out_dir> --tracelight-url http://<host>:8737
profiler_rsi report <chrome_trace.json.gz>
```
`python -m profiler_rsi.{analyze,view,report,mgraph.cli}` 仍可用。tracelight/traceshot 是外部预编译工具
(`tools.find_tool` 在 `outputs/tools/` 或 PATH 里找),不 vendor;nsys-ai 不接。

## MGraph 离线依赖图诊断与 What-If 仿真（`profiler_rsi.mgraph`）

借鉴 MGraph（arXiv:2612.11421v1）依赖图建模与统一计时模型，**零外部依赖（纯 Python stdlib）**，直接复用现有 PyTorch Profiler（单卡 `.json[.gz]` 或多卡 `rank-*.json.gz` 目录）与 nsys `.sqlite` 产物，无需修改训练循环即可做跨卡因果诊断：

- **多源加载与对齐（`align.py`）**：单/多卡 Chrome Trace（`int64` `baseTimeNanoseconds` 共享时钟 + Kineto `record_param_comms` 多 PG 感知集合通信配对 + Eq.1 `w_p` barrier wait / `c_p` comm body 拆分）、nsys SQLite（`window_s` 裁剪 + 5 级 GPU `device_id` 隔离）。
- **只读观测与硬件诊断 Pass（`passes.py`）**：
  - 论文核心：Pipeline 气泡（Alg.1）、关键路径与 Tukey 异常影响 $\Omega_P$（Alg.2）、通信/Memcpy overlap（Eq.5，`comm_by_kind`/`comm_by_op`/`comm_by_pg`）、主机发射卡顿（含最内层 `cpu_op` 归因）、负载-时长线性拟合、多卡 straggler 回溯与 2×2 故障分类（Alg.3）。
  - 实战诊断：`device_sync_serialization`（`cudaDeviceSynchronize` 击穿侧流异步拷贝/通信）、`dma_window_analysis`（双向 H2D/D2H 争抢、单 FIFO D2H HoL 队头阻塞与 DMA-free 活跃计算窗口）、`kernel_hotspot_summary`（核级耗时/CV/rank 偏斜/关键路径占比）、`sync_bubble_analysis`（`.item()`/`cudaStreamSynchronize` 空转微气泡归因）与 `compare_observations`（基线 vs 候选结构化 diff）。
- **保间隙 What-If 仿真（`simulate.py`）**：Algorithm 4 保间隙重放（强制 `<=0.1%` 自洽校验）+ Eq.7 对称 A/B 实验，支持 `--scale KIND=F`、`--kernel-pattern REGEX --factor F`、`--hide KIND=RATIO`、`--equalize KIND`。
- **离线可视化报告 & Perfetto 增强轨（`cache.py` / `report_html.py` / `export_trace.py` / `viewer/static/mgraph_charts.js`）**：
  - 轻量缓存（`<trace>.mgraph.json`，<300 KB）：剥离大数组，跨命令复用分析结果免重复加载；单卡默认自动跑 4–5 组 What-If presets，多卡按需 `--what-if-presets`。
  - 单文件离线 HTML 报告（`mgraph report`）：纯原生 JS + 内联 SVG，复用 `base.css` 明暗主题与色盲安全色板，提供 5 大核心视图（Step 解剖 + Idle 因果、PG 通信 Wait/Exposed/Covered 拆解、Kernel 热点×关键路径×偏斜四象限散点、250-bin 宏观时间态势带 + 异常锚点、Compare 瀑布图 / Diagnose 根因 / What-If 排行）。
  - Perfetto 增强轨导出（`mgraph export-trace`）：输出 1–5 MB 轻量 `.json.gz`（含 Critical Path、Collective Wait/Body、Sync Bubbles、DMA HoL & Safe Windows、Root Causes 5 条独立高亮轨），支持 `--window LO HI --merge-rank R` 按窗口切片融合原始 Chrome trace 做微秒级精查。
- **Experimental SDK（`tracker.py` / `compile_topology`）**：保留轻量零依赖 `EventTracker` 与静态拓扑编译器作为实验性 SDK，暂不侵入训练循环，留待后续在线常驻采集接入。

## 性能优化 Skills（`.claude/skills/`）

本仓自维护的训练性能优化 skill 位于 `.claude/skills/`（按分层拆分，与只读上游 `third_party/kda/skills/` 互补不重叠）：

- `perf-tuning-loop`：端到端训练性能调优总控闭环与实验纪律（主入口）。
- `train-memory-topology`：显存账本、并行拓扑（TP/CP/EP/PP/SP）选型、重算粒度与 CPU Offload 量化决策。
- `nsys-trace-diagnosis`：基于 `profiler_rsi analyze` 的 nsys `.sqlite` 诊断、NVTX 归因与瓶颈指纹库。
- `kernel-fusion-playbook`：训练侧 PyTorch/Triton 算子融合、后端选型与四级 Loss Parity 验证门禁。
- `install-nsys`：nsys 安装与 `profiler_rsi` 采集配置排障。
- 底层单核微架构分析（只读上游，勿修改）：`third_party/kda/skills/{ncu-report-skill,KernelWiki}`。
