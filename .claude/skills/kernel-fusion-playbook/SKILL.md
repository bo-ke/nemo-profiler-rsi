---
name: kernel-fusion-playbook
description: >
  大模型训练侧算子融合、PyTorch autograd 改造、Triton 内核编写与外部高速后端（MoE/GDN/Attention）
  选型实战手册，以及从单算子到端到端 Loss Parity 的严格验证门禁。当 nsys 已定位具体热点算子、
  需要写 Triton 融合、消除原子开销、选型 MoE/GDN 后端或做数值校验时使用；若需深入单核微架构
  （TMA/SMEM/Warp Stall）则交棒 third_party/kda。
---

# 训练侧算子融合与后端选型手册

当 [nsys-trace-diagnosis](../nsys-trace-diagnosis/SKILL.md) 已经锁定具体热点算子时，按本手册决定：**写轻量 autograd 补丁、写 Triton 融合、还是切成熟外部后端**，并严格执行数值验证门禁。

## 1. 六类高 ROI 训练侧算子优化模式

| 模式 | 适用场景 | 核心做法 | 实测典型收益 |
|---|---|---|---|
| **① 双射排列去原子** | `indexFuncLargeIndex` 出现在 CP/TP/序列重排反向中 | 用自定义 `torch.autograd.Function` 在反向直接 `grad_out.index_select(dim, inv_idx)`；若排列是规则分块（如按 `cp_size` 交错），直接 `split + view + cat` | 零原子、零 `fill_`，反向 **2.5×+**，100% `torch.equal` bit-exact |
| **② Strided-View 融合 Norm+Gate / 残差流** | 大张量 `[S, H]` 上串联 RMSNorm + Sigmoid/SiLU Gate 或多流加权残差（如 GDN Norm、GatedResidual） | Triton 单 pass 完成加载→归一化→激活→写出；显式支持任意 stride view 避免 `.contiguous()` 拷贝；**在融合前保留与 TE 一致的 BF16 舍入边界** | **2× – 13.7×**，临时显存降 90%+ |
| **③ 2-Pass 倒排 CSR 消高频原子冲突** | 稀疏注意力反向 `dK/dV` 多 query 命中同一热点 KV 块（sink / 局部块），`atomic_add` 串行拥堵 | Pass 1 纯无原子算 `dQ`；Pass 2 按 `Q_WAVE` 分波建倒排 CSR + super-block 合并（如 4 块=16 token 对齐）并行累加 `dK/dV` | 较 `atomic` 反向 **1.8× – 2.85×**，聚类模式下更优 |
| **④ Radix Histogram TopK** | 超长序列稀疏 Indexer 需要每 token 从数万块选 Top-K（如 `K=512`）且 `torch.topk` 慢 | 4-pass 8-bit Radix-Histogram Triton TopK，天然输出升序 block ID（兼顾下游 L2 局部性） | 较 `torch.topk` **2.4×+** |
| **⑤ 重算 TLS 缓存冻结计算** | Full Recompute 下存在**冻结无梯度**的重算开销（如冻结 Indexer 选块、冻结 n-gram/PLE 查表） | Hook `CheckpointFunction.forward/backward`，用 thread-local `ctx` 缓存前向紧凑结果（如 `int16` 索引），反向重算直接命中并清理 | Indexer / 冻结查表开销**直接减半** |
| **⑥ 分块 LM-Head + Fused CE** | 大词表长序列 logits `[S_local, V/TP]` 突破显存墙 | 按 token 维分块（如 `chunk=8192`）前反向计算 fused CE，并在 FP32 中精确累加 `grad_weight` | 省 **10–25 GiB** 峰值显存 |

## 2. 外部高速后端选型反直觉清单（先探测再测速）

不要默认“新后端一定更快”，动手前先做 30 秒前置检查：

1. **硬件架构 & CUDA 版本前置探测**：
   - 切 cuDNN / CUTLASS / Flash / TE 线性注意力等后端前，先确认本机 SM 架构与 CUDA 版本（例如 TE cuDNN GDN 的 `GdnFrostEngine` 仅支持 SM100+ Blackwell、`GdnCuTileEngine` 要求 CUDA 13.3+，在 Hopper SM90 + CUDA 13.0 上必然回退/报错）。
2. **MoE 后端饱和度与 `gradient_accumulation_fusion` 权衡**：
   - 当每局部专家 token 数 `M` 较大且 `H / I` 规整时（如 256k 下 `M ≈ 8192`），原生 TE GroupedGEMM + `gradient_accumulation_fusion=true` 往往已接近硬件上限；
   - 若外部 MoE 后端（如 SonicMoE）要求强制关闭 `gradient_accumulation_fusion=false` 且需数分钟冷 JIT 预热，可能反而在前向略慢且增加显存，必须跑满 7+ 步做稳态 A/B 裁决。
3. **通信分发器（AllToAll vs DeepEP）显存账**：
   - 节点内 NVLink 显存吃紧时优先 `alltoall`；DeepEP 需预留 +4~5 GiB NVSHMEM 与更高反向 permute 缓冲，更适合多机高 EP（如 `EP16`）场景。
4. **Triton 核超参扫频（10 秒独立微基准）**：
   - 上端到端前，先在真实张量形状下用独立脚本扫 `(BLOCK_B, num_warps, num_stages)`，同时覆盖**均匀随机**与**真实聚类**两种输入分布，避免调出只对随机初始化有利的假最优。

## 3. 严格的四级正确性验证门禁

任何融合算子或自定义 `autograd.Function` 合入前，必须依次通过四级验证：

1. **边界条件覆盖（专门防静默 NaN）**：
   - 空因果行 / 文档开头前几个 token（`pos=0, 1, 2`，极易出现 `(-inf) - (-inf) = NaN` 并经 `atomic_add` 污染 sink token 梯度）；
   - 非对齐 packed THD 多文档、超短文档（`doc_len < halo` 或 `doc_len < block_size`）；
   - 非连续 strided view 输入、batch > 1、全选/零选边界。
2. **单算子数值对齐**：
   - 纯排列/搬运/重排类：强制 `torch.equal` **100% bit-exact**；
   - 浮点融合类（BF16）：对比精确 PyTorch/TE 参考实现的前向输出、输入梯度、权重梯度，确认误差在 BF16 预期 ULP 内且无 NaN/Inf。
3. **多卡分布式 Parity**：
   - 涉及 CP / TP / SP 的算子，必须用 `torchrun --nproc_per_node=4` 验证 `CP=4` 与 `CP=1`（及 `CP=2×TP=2×SP`）输出与梯度一致，包括开启 `recompute=True` 重算缓存的路径。
4. **端到端多步 Loss Parity**：
   - 固定 seed 与真实数据集，关闭所有新融合作为参考组，对比前 4 步 `lm loss` 与 `grad norm`（BF16 下相对误差 `< 0.01%`、`nan=0`）。

## 4. 何时交棒给底层 `kda`（微架构深挖）

当单个自定义 kernel 已经完成算法级优化（无多余拷贝、无原子冲突、融合到位），但在 `nsys` 中仍占总时长 `> 10%` 且带宽/算力利用率明显低于硬件天花板时，转交同仓库的第三方工具链做硬件级剖析（**勿修改 `third_party/kda` 源码**）：
- 采集与解读 Nsight Compute 报告：[ncu-report-skill](../../../third_party/kda/skills/ncu-report-skill/SKILL.md)
- 检索 GPU 硬件特性与底层 kernel 技巧：[KernelWiki](../../../third_party/kda/skills/KernelWiki/SKILL.md)
