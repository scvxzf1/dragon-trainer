# SM86 可组合 INT8 训练反证实验方案（2027-01-01）

状态：执行中（隔离分支 `codex/sm86-composable-int8`，基线 `dev @ 5e7b4a81`）。

## 1. 背景与五项反证审查

| 审查项 | 本轮明确回答的问题 |
| --- | --- |
| **必要性** | 在 SM86 成熟软件生态下，手写 CUDA K32 Block INT8 相对原厂库 / Triton 3.7 / TileLang 0.1.16 到底还保留多少不可替代的端到端收益？ |
| **简单基线** | 以最少代码组合（`torch._int_mm`、cuBLASLt、Triton 融合逐行 INT8、TileLang 融合 INT8）在同一 42L MOSS 训练步上能跑多少？ |
| **算法契约** | 性能差有多少来自实现效率（CUDA vs Triton/TileLang），有多少来自量化语义（K32 E8M0+FP32+SR vs 逐行 RTN/SR vs K128 分组/ConvRot）？ |
| **端到端上限** | 结合 `block` 与 `retain_attention`、126 处非线性融合、attention 后端与反向 `dX`（含 `W_T` 布局），组合路线真实可达到的最低稳态步时是多少？ |
| **维护成本** | 每条路线的新增代码行数（LOC）、是否包含手写 CUDA/C++、冷启动/JIT 耗时与跨架构（SM75/gfx936）可迁移性如何？ |

## 2. 事前锁定的实验矩阵（禁止事后移动门柱）

### 固定基准环境
- 硬件：GA102 (`GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`)，RTX 3080 Ti 20 GiB 改卡，82 SM，350 W；开机清洁状态（无 Xid）。
- 软件：Python 3.13.18 / PyTorch 2.12.0+cu130 / CUDA 13.0 / Triton 3.7.0 / TileLang 0.1.16（外置 deps）。
- 工作负载：MOSS-Image-DiT-heal，42 层，LoRA 16/16（252 层，37,158,912 可训练参数），896×1200（4539 tokens），BF16 autocast，FP32 可训练参数，fused AdamW。
- 磁盘隔离：代码仅位于 `.worktrees/sm86-composable-int8`；所有产物、日志、调优缓存置于 `/mnt/nvme512-nv2/sm86_composable_int8_20270101/`。

### 对照臂（全部在重启后同会话重测）
- **A (`bf16`)**：Dragon BF16 Dense（`block` 与 `retain_attention` 双轨，及 attention 后端检查）。
- **B (`k32_cuda`)**：现行 Dragon Jetfire K32 Block INT8 CUDA（E8M0/FP32+SR，126 处非线性融合，`block` 与 `retain_attention` 双轨）。
- **C (`int_mm`)**：逐行 INT8 + `torch._int_mm` + Triton epilogue（量化 HBM INT32 往返税下界）。
- **D (`cublaslt`)**：cuBLASLt INT8 调优 / 原生融合 epilogue 可行性探测。
- **E (`triton_rowwise`)**：深度调优的 Triton 3.7 融合逐行 INT8 GEMM（**前向 + 反向 `dX` 全融合**，含零显存 `W` 转置加载 vs 预打包 `W_T`、单遍 `quant_rows`、非线性 producer 融合、RTN vs SR 对比、**多 tile/split-K/persistent 广泛搜索**）。
- **F (`tilelang_int8`)**：TileLang 0.1.16 融合 INT8 GEMM（逐行 fwd+dX，及 **K32 Block INT8 fwd+dX** 等算法对照）。
- **G (`groupwise_k128` / `rowwise_convrot`)**：若逐行 RTN/SR 出现收敛偏移或离群值敏感，立即测算中间粒度（K128/K256 或 ConvRot/Hadamard）。

## 3. 事前锁定的裁决标准

### 质量门槛（有资格替代 K32 的前提）
- 真实 50 样本缓存 **200–300 步**配对训练：无 NaN/Inf，252/252 层每步有效更新。
- 相对于同种子 BF16 参考，loss 均值/尾段偏差不劣于 K32 基准 + `0.005`（或相对 1%），且报告梯度范数、ΔW 余弦相似度及极端离群值压测结果。

### 性能门槛（相对同会话重测的 `T_k32`）
- **绝对超越**：`< 0.96 × T_k32`（整步提速 ≥4%）
- **追平**：`≤ 1.01 × T_k32`
- **显著简化胜出**：`≤ 1.03 × T_k32` 且专属后端代码明显减少、零手写 CUDA、可迁移性显著提升
- **未达标**：`> 1.03 × T_k32` 或未通过质量门槛（如实记录瓶颈与失败原因）

## 4. 防偏纪律
- 主动穷尽 Triton 3.7、TileLang 0.1.16、cuBLASLt、反向融合、producer 融合、`W_T` 布局、`retain_attention` 与 attention 后端选择，**绝不为了照顾现有手写 CUDA 而缩小组合路线的搜索空间**。
- 任何失败配置、负收益或未测边界全部原样留痕。
