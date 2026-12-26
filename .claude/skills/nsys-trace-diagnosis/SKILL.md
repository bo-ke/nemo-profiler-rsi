---
name: nsys-trace-diagnosis
description: >
  使用 profiler_rsi 对 nsys 产出的 .nsys-rep / .sqlite 做确定性、无头（headless）深度性能诊断：
  量化 GPU 空转气泡、通信/计算 overlap、按类别拆解耗时、用 O(N log M) NVTX 归因定位神秘 CUDA kernel
  背后的 PyTorch aten 算子与张量形状，并提供常见瓶颈指纹对照表。当用户需要分析 nsys trace、找气泡、
  查慢 kernel 来源或对比优化前后 profile 时使用。
---

# nsys Trace 深度诊断与瓶颈归因指南

拿到 `.nsys-rep` / `.sqlite` 后，不要凭感觉翻时间线——先用 `profiler_rsi` 确定性 CLI 跑完四步诊断，30 秒内锁定真正拖慢墙钟的头号瓶颈。

## 1. 导出 SQLite（如尚无 `.sqlite`）

```bash
nsys export --type sqlite --force-overwrite true -o <out>.sqlite <trace>.nsys-rep
```

> 采集步骤与 nsys 安装见 [install-nsys](../install-nsys/SKILL.md)。若 `.nsys-rep` 含多步，用 `--window LO_S HI_S` 切出稳态单步。

## 2. 四步确定性诊断 CLI（纯 stdlib，秒级出结果）

```bash
# Step 1: 宏观气泡与通信暴露（先看 GPU 是真忙还是在等 CPU/通信！）
profiler_rsi analyze overlap <trace.sqlite> [--window LO_S HI_S]

# Step 2: 算子耗时 Top-N、启动次数 Top-N（发现海量小 kernel）、按类别占比
profiler_rsi analyze kernels <trace.sqlite> --top 25

# Step 3: CUDA Stream 角色与占用（确认 compute / comm 流是否分离）
profiler_rsi analyze streams <trace.sqlite>

# Step 4: 显微镜归因 —— 把神秘底层 kernel 精准映射回 PyTorch aten 算子 + 张量 shape！
profiler_rsi analyze attribute <trace.sqlite> --kernel indexFuncLargeIndex --top 10
profiler_rsi analyze attribute <trace.sqlite> --kernel vectorized_elementwise_kernel --top 15
profiler_rsi analyze attribute <trace.sqlite> --kernel CatArrayBatchedCopy --top 10
```

> [!TIP]
> **为什么必须用 `profiler_rsi analyze attribute` 而不是手写 SQL `JOIN`？**
> 在 SQLite 里直接写 `CUPTI_ACTIVITY_KIND_RUNTIME JOIN NVTX_EVENTS ON r.start >= n.start AND r.end <= n.end` 是 $O(N \times M)$ 范围连接，面对 65k kernel × 100k NVTX 事件会直接卡死。`profiler_rsi analyze attribute` 内部先筛选命中的 kernel，再按 `globalTid` 做精确的 $O((K + M) \log M)$ 排序扫描线 + 最小堆匹配（不丢任意深度的外层 NVTX 区间），并自动清洗 `seq=` / `op_id=` 聚合同类算子与形状，2–3 秒即可出结果。

## 3. 先分清两大类瓶颈：气泡（Idle）vs 算力/通信（Busy）

看 Step 1 `overlap` 的输出：
- **`idle_pct > 10%`（大段 GPU 空转气泡）**：**优先治气泡！** 气泡往往零风险且单点收益极大（常见 +10%~25%）。
  - 检查训练日志各 timer 差值：`step_total - (fwd + bwd + grad_sync + optimizer)` 往往暴露步末 `empty_cache()` 或 dataloader/GC 停顿。
  - 在 `.sqlite` 中查 `CUPTI_ACTIVITY_KIND_RUNTIME`（`cudaDeviceSynchronize` / `cudaStreamSynchronize` / `cudaMemcpyAsync`）和 `CUPTI_ACTIVITY_KIND_MEMCPY`（PCIe D2H/H2D 总字节数与耗时）定位大洞来源。
- **`exposed_of_span_pct > 15%`（通信暴露高）**：优先看通信能否通过拓扑重构（减少 TP/CP 通信量）、overlap（`moe_shared_expert_overlap` / `overlap_grad_reduce`）或更换分发器解决。
- **`busy_pct > 85%` 且非 GEMM/Attention 占比高**：重点查 `elementwise/copy`、`其它`、`norm` 类占比，用 `attribute` 逐个剥皮！

## 4. 高频瓶颈指纹库（症状 → 根因 → 处方）

| `nsys` 看到的症状 | 常见根因 | 验证方式与处方 |
|---|---|---|
| **步末出现 2–5 s 大段 GPU 空转** | `train.empty_unused_memory_level >= 1` 每步调 `torch.cuda.empty_cache()` 触发全卡同步整理 | 设为 `0`（若首步 NCCL 懒初始化缺显存，仅在首次 `finish_grad_sync` 前做一次性 flush） |
| **`indexFuncLargeIndex` + `aten::fill_` 耗时数百 ms** | 代码对双射排列调了 `x.index_select(dim, perm)`，PyTorch 反向默认退化为带全局原子的慢速 `index_add_` | 用 `attribute --kernel indexFuncLargeIndex` 确认形状；改写为无原子双射 `autograd.Function`（反向 `index_select(dim, inv_perm)`）或 `split+view+cat` |
| **数万次 `15~25 us` 的 `vectorized_elementwise_kernel` + `optimizer` 偏慢** | 优化器（如 Muon）逐参数循环发射 Newton-Schulz 或逐参数 `non_blocking=False` 搬运 CPU Offload | 增大优化器 batch 粒度（如 `muon_ns_batch_size=32`）；把 `offload_master` / `reload_master` 改为批量 `non_blocking=True` + 末尾单次 `synchronize()`；流水化 D2H（如 `MUON_D2H_MAX_INFLIGHT=4`） |
| **`ncclDevKernel_SendRecv` 占 GPU 时间第一** | MoE AllToAll + 线性注意力 CP All-to-All | 核对 `moe_shared_expert_overlap=true`；显存充裕（如多机 EP16）时对比 DeepEP；跳过部分层重算减少 1/3 的 A2A 次数 |
| **多个大形状（如 `32768×8192`）的 `add` / `mul` / `where` / `rmsnorm`** | 残差流（mHC / GatedResidual）或 Norm+Gate 未融合，反复读写大激活张量 | 走 Triton 融合内核（见 [kernel-fusion-playbook](../kernel-fusion-playbook/SKILL.md)） |
| **`CatArrayBatchedCopy` 耗时数百 ms** | `torch.cat` 拼接多个非连续或高频小切片张量 | 用 `attribute --kernel CatArrayBatchedCopy` 查调用点，能 `view/reshape` 或融合进上游/下游 kernel 则消除拷贝 |
| **单卡/多卡出现随机 200–800 ms 抖动气泡** | `mem-alloc-retires > 0`（显存触顶触发缓存池同步整理）或 MoE 路由严重倾斜导致 straggler | 查日志 `mem-alloc-retires`；多 rank session 用 `profiler_rsi analyze --all <session-dir>` 生成 `.rsi-analysis.json`（含 `traceshot.imbalance`）或在 `profiler_rsi view` 中查看跨 rank imbalance |

## 5. Execution Graph 离线依赖图深度诊断与 What-If 仿真（多卡 Chrome Trace / SQLite）

当传统单卡扁平统计看不清 **“通信慢 vs 等慢卡（$w_p$ vs $c_p$）”**、**跨流 `cudaDeviceSynchronize` 击穿异步拷贝**、**单 FIFO D2H 队头阻塞（HoL）**、**`.item()` 微气泡**，或想在改代码前先估算关键路径净收益时，直接用 `profiler_rsi execution-graph`（纯 stdlib，支持多卡 `rank-*.json.gz` 目录和 `.sqlite`）：

```bash
# 1. 全套图观测（关键路径 + Tukey 异常 + 多 PG w_p/c_p + 同步击穿 + DMA/HoL + 核级热点 + sync 微气泡）
profiler_rsi execution-graph analyze <trace_dir_or_sqlite> [--window LO_S HI_S] [--json]

# 2. 多卡慢卡根因回溯（Root-Cause 跳过 barrier 等待者，定位源头慢机与 2x2 故障分类）
profiler_rsi execution-graph diagnose <multi_rank_chrome_dir> [--tau-ms 0.1 --theta-ms 2.0]

# 3. 改代码前保间隙 What-If 仿真（强制 <=0.1% 自洽校验，过滤非关键路径伪收益）
profiler_rsi execution-graph simulate <trace> --kernel-pattern '_gqa_bwd_dkv' --factor 0.62
profiler_rsi execution-graph simulate <trace> --hide Memcpy_HtoD,Memcpy_DtoH=0.8

# 4. 优化前后结构化对比（自动输出关键路径、PG w_p/c_p、Top Kernel、同步/DMA 指标 delta）
profiler_rsi execution-graph compare <baseline_trace_or_dir> <candidate_trace_or_dir> [--window LO_S HI_S]
```

> 关键判读口诀：先看 `comm_by_pg` 的 `wait (w_p)` vs `body (c_p)` 占比——`wait` 占主导先治慢卡/上游负载不均，`body` 暴露占主导再调通信；再看 `device_sync_serialization`、`dma_window_analysis`（HoL 与 DMA-free 计算窗口）和 `sync_bubbles`（`.item()` / `nonzero` 同步气泡），往往能挖出零风险高收益的隐藏串行化瓶颈。

## 6. 优化前后量化复盘

每完成一轮重大改动，重新抓同一步数的 `.nsys-rep` 或多卡 PyTorch Chrome trace，可用 `profiler_rsi execution-graph compare` 一键对比，重点核验四项核心指标：
1. `span_s`（单步墙钟）、`busy_s`（活跃计算）、`idle_s`（气泡）；
2. `exposed_s`（暴露通信）；
3. 目标算子的绝对耗时（ms）是否如期下降，以及是否引入了新的次生热点（例如多流 offload 引发 alloc retry 或拷贝膨胀）。
