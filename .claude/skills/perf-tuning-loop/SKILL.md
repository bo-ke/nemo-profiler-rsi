---
name: perf-tuning-loop
description: >
  大模型训练端到端性能调优的总控编排与实验纪律（从基线测速、显存/拓扑算账、nsys 剖析、
  单变量 A/B 迭代到 Loss Parity 与真实权重验收）。当用户说“做性能调优”“把吞吐打上去”
  “提速”“perf tuning”“MFU 太低”“256k/长序列太慢”时首先加载本 skill，再按瓶颈类型路由到
  同目录的 train-memory-topology、nsys-trace-diagnosis、kernel-fusion-playbook。
---

# 大模型训练性能调优总控闭环

本 skill 是 `nemo-profiler-rsi` 性能优化体系的**总入口**。核心原则：**先算账再改代码，先看 trace 再猜瓶颈，每次只改一个变量，数值等价是不可妥协的红线**。

## 1. 技能路由地图（按瓶颈层按需加载）

| 当前卡点 / 问题 | 应加载的 Skill | 典型收益量级 |
|---|---|---|
| OOM、并行拓扑（TP/CP/EP/PP）选型、重算粒度、CPU Offload 权衡 | [train-memory-topology](../train-memory-topology/SKILL.md) | **2× – 4×**（先解决结构性浪费） |
| nsys 装不上、trace 采不出来 | [install-nsys](../install-nsys/SKILL.md) | 采集前置 |
| 已有 `.nsys-rep` / `.sqlite` 或多卡 PyTorch Chrome trace，找气泡/慢卡/同步击穿/DMA 争抢/做 What-If 预测 | [nsys-trace-diagnosis](../nsys-trace-diagnosis/SKILL.md)（含 `profiler_rsi execution-graph`） | **+10% – +40%**（消灭气泡与隐藏开销） |
| 已锁定具体热点算子（Norm/Gate/Residual/Attention/MoE/LM-Head） | [kernel-fusion-playbook](../kernel-fusion-playbook/SKILL.md) | **+15% – +50%**（融合与访存重构） |
| 单个自定义 CUDA/Triton kernel 触及硬件微架构极限（TMA/SMEM/Warp Stall） | [ncu-report-skill](../../../third_party/kda/skills/ncu-report-skill/SKILL.md) + [KernelWiki](../../../third_party/kda/skills/KernelWiki/SKILL.md) | 单核微架构榨干 |

## 2. 标准六步调优闭环

按顺序推进，**禁止跳过前两步直接写 kernel**：

1. **第一性原理算账（零 GPU 耗时）**
   - 读模型 `config.json`：层数与混合结构（Attention / Linear-Attn / MoE / mHC / PLE）、`num_key_value_heads`、`hidden_size`、`vocab_size`、冻结大表。
   - 算清 **显存账本** 与 **TP/CP/EP 通信量**（细节见 `train-memory-topology`）。如果当前拓扑存在明显的结构性浪费（例如 `TP > num_kv_heads` 复制 KV 头、未用 CP 切长序列、LM-Head 未分块），**先改拓扑与内存架构**。
2. **确立干净基线（Baseline）**
   - 测 4–6 步（`train_iters=4~6`），**跳过 iter 1**（含冷编译、首次 NCCL 懒初始化、Adam 懒分配），取 iter 2+ 稳态 `tok/s/GPU`、`TFLOP/s/GPU`、单步时间、各阶段 timer（`forward-compute` / `backward-compute` / `all-grads-sync` / `optimizer`）和峰值显存（`max_allocated` / `max_reserved` / `mem-alloc-retires`）。
   - 记录 iter 1–4 的 `lm loss` 与 `grad norm` 作为数值基准。
3. **采集并剖析 Trace（Data-Driven）**
   - 用 `profiler_rsi` 抓**稳态单步**（如 step 3）的 `.nsys-rep` 并导出 `.sqlite`。
   - 用 `nsys-trace-diagnosis` 算清三件事：① **GPU 活跃占比 vs 空转气泡**；② **通信暴露比例**；③ **Top-N 耗时与高频启动 kernel 的 NVTX 归因**。
4. **按收益/复杂度排序，严格单变量 A/B 迭代**
   - 优先级：**消除大段 CPU/Sync 气泡（0 风险） → 拓扑与显存墙 → 免费零风险融合/去原子 → 重算/Offload 权衡 → 替换后端（DeepEP / SonicMoE / cuDNN）**。
   - **每次实验只改一个核心变量**（或明确捆绑的最小因果组）；失败/负向实验必须记录精确现象与根因（例如 OOM 时的 PyTorch vs 非 PyTorch 字节数），避免重复踩坑。
5. **双重验证门禁（不可省略）**
   - **单算子 + 分布式单测**：所有新融合算子先过单机/多卡 parity（含边界条件如空行、短文档、`pos=0,1,2`、stride view）。
   - **端到端 Loss Parity**：同 seed、同数据对比“关全部自定义融合的参考组”与“全开优化组”的 4 步 `lm loss` / `grad norm`（BF16 下相对误差应 `< 0.01%`，`nan=0`）。
   - **真实权重验收（`warm_start=true`）**：随机初始化的 MoE 路由近乎均匀，而**真实预训练权重存在路由倾斜**且稀疏注意力呈聚类分布，必须用真实权重实测吞吐与峰值显存安全余量。
6. **沉淀与收尾**
   - 把最优组合固化为自包含 YAML 配置（减少手工环境变量依赖）；不修改 `third_party/` 下游子模块（用 monkey-patch 隔离）。
   - 产出完整复盘报告（正负向实验表 + 显存账本 + 多节点扩展建议）；如有跨机同步需求校验 `md5sum`；清理残留进程与临时资源。

## 3. 实验与测速铁律（防踩坑 Checklist）

- **输出路径**：所有 `output_dir`、logs、`.nsys-rep`、Triton cache 必须落在 workspace 数据盘，严禁写 `/` 或 `/tmp`。
- **跳过末尾 Checkpoint 落盘**：短跑 A/B 测速时务必禁用末尾存盘（如 `+checkpoint.save=""`），避免每轮白等 2–3 分钟存盘。
- **警惕“iter 1 过、iter 2 炸 OOM”**：iter 1 结束时才会触发：① Adam 状态懒分配；② 首次 `dp_cp` NCCL 通信组懒初始化（+2~3 GiB 非 PyTorch 显存）。**任何配置必须至少跑过 iter 2 才算真正不 OOM**。
- **紧盯 `mem-alloc-retires`**：即使没 OOM，一旦 `mem-alloc-retires > 0`，每次缓存池整理都会触发全卡同步停顿（直接拖慢 10%–30%）。生产配置必须追求 `mem-alloc-retires == 0`。
- **单机测多机**：当 `TP × CP × EP` 封闭在单节点 8 卡内时，单机 `DP=1` 的前反向显存与计算特征与 N 节点 `DP=N` 一致；但注意单机 `DP=1` 下优化器不分片 FP32 Master（显存最严），多机 `DP>=2` 时单卡 Master 减半、往往能解锁更多提速开关（如关 master offload、关冻结大表 offload、跳过更多层重算）。
- **外部后端冷预热**：测试带 autotune 的后端（如 SonicMoE / Triton autotune）时至少跑 6–8 步，取末尾稳态步对比，不要拿包含冷编译的 iter 1 下结论。
