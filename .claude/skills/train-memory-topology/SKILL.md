---
name: train-memory-topology
description: >
  大模型（尤其是长序列 128k/256k、混合注意力 GDN/QSA、MoE、mHC/GatedResidual）训练的
  第一性原理显存账本、并行拓扑（TP/CP/EP/PP/SP）选型、OOM 根因拆解，以及重算粒度与 CPU Offload
  量化权衡。当用户排查 OOM、计算显存占用、设计并行拓扑、决定是否开重算/Offload/DeepEP/UB 时使用。
---

# 训练显存账本与并行拓扑选型指南

在大模型长序列训练中，**拓扑选型 + 显存墙突破**往往决定 2×–4× 的基础性能上限。本 skill 给出可量化、可验算的算账方法。

## 1. 第一性原理：并行拓扑（TP × CP × PP × EP × DP）选型

先从模型 `config.json` 抽出硬约束，再按以下四条原则锁定拓扑：

1. **KV 头匹配原则（决定 TP 上限）**：
   - 令 `TP <= num_key_value_heads`。一旦 `TP > num_kv_heads`，KV 头被迫在各卡重复存储与计算，GQA 复用度 `R = H_q / H_kv` 折损，访存带宽利用率大跌。
   - 同时检查所有混合层整除约束（例如线性注意力 GDN 的 head-parallel CP 要求 `num_k_heads % (TP * CP) == 0`，packed 数据集要求 `pad_to_mult % (TP * CP) == 0`）。
2. **用 CP 替代大 TP 切长序列**：
   - 将 `TP8×CP1` 改为 `TP2×CP4`：TP+SP 跨卡通信量通常下降 **3× 左右**，且保留完整 GQA 复用。
   - **前提**：确保所有序列相关模块（稀疏注意力 QSA、线性注意力 GDN、词表/n-gram 卷积 PLE）都真正做到 CP 本地分片——只通信必要的 K/V 或边界 halo，绝不能在 CP 下全量 all-gather 完整 hidden states。
3. **节点内 NVLink 封闭原则**：
   - 优先把高频小延迟通信（`TP`、`CP`、以及尽量多的 `EP`）封闭在**单节点 8 卡 NVLink** 内；跨节点 IB/RoCE 优先留给低频可重叠的 `DP`（或显存吃紧时再跨机做 `EP16`）。
4. **切块消灭单点峰值显存墙**：
   - 长序列下 LM-Head logits `[S_local, vocab/TP]` 动辄 15–30 GiB（如 `65536 × 124160 × 2B = 15.2 GiB`），必须采用 **Chunked LM-Head + Fused CE**（如 `chunk=8192`），直省十余 GiB。

## 2. 六项精确显存账本（排查 OOM 的手术刀）

遇到 OOM 不要盲猜，把 PyTorch 报错行拆成两半看：
- `non_pytorch = process_in_use - pytorch_allocated - pytorch_unallocated_reserved`
- `usable_pytorch_budget = gpu_capacity - non_pytorch`

| 账目 | 计算方式 | 常见隐蔽陷阱 |
|---|---|---|
| ① 非 PyTorch 显存 | CUDA Context + cuBLAS/Triton + NCCL 缓冲 + NVSHMEM/UB | **Iter 1→2 突增**：`dp_cp` 通信组常在 iter 1 末首次 `grad_sync` 时懒初始化（+2~3 GiB），且若 PyTorch 缓存池占满会报 `CUDA calloc async` 失败（需首步 `finish_grad_sync` 前做一次 `empty_cache`）。DeepEP NVSHMEM 额外占 +4~5 GiB；TP UserBuffers 长序列额外占 +6 GiB |
| ② 模型 BF16 权重 | `local_params × 2B` | MoE 模型按 `EP` 分片专家参数，单机 `EP8` 是 `EP16` 的 2 倍 |
| ③ DDP 梯度缓冲 | BF16: `local_params × 2B`；FP32: `local_params × 4B` | **高频静默覆盖坑**：框架层 `mixed_precision`（如 `bf16-mixed`）可能静默把 `ddp.grad_reduce_in_fp32` 覆写回 `True`，白吃 ~10 GiB！必须核对日志里最终生效的 `DistributedDataParallelConfig` |
| ④ Adam 懒分配状态 | 非 Muon 参数（Embedding / LM-Head / 1D）× `8B` | iter 1 结束后才首次分配；LayerWise 优化器按层分片时，各 `dp_cp` rank 的参数量可能不均（差 2–3 GiB），需看**最大 rank** 而非 rank 0 |
| ⑤ 检查点边界激活 | `N_ckpt_layers × S_sp × H_boundary × 2B` | **mHC / GatedResidual 放大器**：`hc_count=4` 时层间隐状态宽度是 `4 × hidden`，单层边界就高达 512 MiB，40 层即 **20 GiB**！ |
| ⑥ 阶段峰值（互斥） | **窗口 A (fwd/bwd)**：边界 + 未重算层激活 + 单层工作缓冲<br>**窗口 B (optimizer.step)**：此时激活已释，但 `reload_master` (+FP32 master) + `main_param.grad` (+FP32 grad) + `allgather_params` 临时拼接同时在卡 | 用显存探针（如 `MUON_OFFLOAD_VRAM_PROBE=1`）分开打印 `[fwd/bwd peak]` 与 `[step peak]`，立刻分清是前反向炸还是优化器炸！ |

## 3. 重算（Recompute）与 CPU Offload 量化决策

### 3.1 选择性重算按 `ms / GiB` 性价比排序
不要笼统地“全重算或全不重算”，按模块算清**每花 1 GiB 显存能省多少毫秒**：
- 保留整层 MoE+GR+Attn 激活往往耗费极大（如 256k 下单层 ~8 GiB），其中 **MoE permute/FC1/unpermute 占大半显存**。
- **细粒度重算策略**：对高耗时低显存的 Attention 模块（如稀疏注意力 QSA，仅占 ~2–3.5 GiB）跳过重算，而把层内 `_forward_mlp`（MoE）单独包进 `checkpoint` —— 单位显存换取的速度收益可达整层跳过的 **~2×**。

### 3.2 CPU Offload 的“带宽反噬”红线
决定是否做激活 / 参数 CPU Offload 时，**必须按 8 卡并发总带宽算账，不能按单卡 PCIe 理论峰值算**：
- 单卡 PCIe Gen5 看似 ~50 GB/s，但 **8 卡同时读写共享主机 PCIe Switch / 双路 NUMA 内存**，单卡实际有效带宽往往只有 15–20 GB/s。
- **适合 Offload 的对象**：
  - 冻结查表大参数（如 40 GB Engram/PLE 表，单步仅查少量 token 索引，总开销 < 0.4 s）；
  - 单机 `DP=1` 放不下的优化器 FP32 Master / Momentum（务必用**批量 `non_blocking=True` + 单次 sync**，绝不能在循环里逐参数 `non_blocking=False`！）。
- **慎用 Offload 的对象**：
  - 逐层检查点边界激活（例如每层 512 MiB × 36 层 × 4 mb × 8 卡 = **单向 576 GiB/step，D2H+H2D 往返 1.13 TiB/step**）：虽能省下十几 GiB 显存，但极易打穿共享主机总线并因多流 `record_stream` 引发大量 `mem-alloc-retires`，导致端到端反慢 20%–30%。

## 4. 单机 vs 多机 & 真实权重余量检查清单

- **真实权重 MoE 路由倾斜**：from-scratch 随机路由极度均匀，真实预训练权重路由存在热点倾斜，单卡峰值显存常额外浮高 0.5–2 GiB；单机生产配置应比 from-scratch 极限多留 **5–10 GiB** 余量，保证 `mem-alloc-retires == 0`。
- **单机 `DP=1, EP=8` → 多机 `DP>=2 / EP=16` 升级路径**：多机分片后单卡 Master 与专家权重骤降 10–18 GiB，此时可依次解锁：① 关 FP32 Master Offload（如 `muon_master_cpu_offload=false`）；② 关冻结大表 Offload（如 `engram_offload=false`）；③ 扩大 Attention-only 跳过重算层数；④ 重新评估 DeepEP 收益。
