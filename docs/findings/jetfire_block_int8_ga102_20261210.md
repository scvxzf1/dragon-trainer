# Jetfire 32×32 2D Per-Block INT8 与 E8M0/FP32 Scale（GA102 实测报告，2026-12-10）

状态：阶段快照（GA102 20 GiB 三组受控热测已完成：真机实证原论文 FP16 block scale 在 `1e-9–1e-7` 微小 `dY` 下 100% 下溢清零，而 E8M0/FP32 保持 `cos > 0.9995` 且 LoRA 5 步轨迹与 BF16 重合；GA102 原生 `torch._int_mm` 实测比 BF16 快 `3.02×–3.10×`，但纯 PyTorch 分块参考慢 `66×–140×` 且带来额外临时显存，需后续融合内核兑现收益）

## 1. 目标与背景

检验 Jetfire 2D Per-Block INT8（arXiv:2403.12422）+ E8M0/FP32 block scale 改造在 GA102（sm86）上的三项关键边界：
1. **数值可靠性**：真实 Krea-2 13B Block 0 权重（`attn.wq`、`mlp.gate`）在 `1e-9–1e-7` 微小 `dY` 与 `100×` 离群值下，`fp16` / `e8m0` / `fp32` 块 scale 与双档 autograd（`forward_int8_backward_bf16` vs `bidirectional_int8`）的梯度保真度与冻结底模 LoRA 更新一致性。
2. **真实 CUDA 激活显存账本**：关闭 gradient checkpointing 时，实测保存激活驻留增量与全步峰值分配显存。
3. **算力天花板与参考路径成本**：实测典型 DiT 矩阵（`4096×4096×4096`、`4096×4096×12288`）下 `BF16` vs 原生 INT8 Tensor Core（`torch._int_mm`）vs 当前纯 PyTorch 分块参考的延迟差异。

## 2. 环境快照与固定条件

- **采样时间**：`2026-12-10T16:37:45+08:00`（`tasks.py env-snapshot`）
- **源码基线**：分支 `codex/jetfire-block-int8-ref`（基于 `dev` `3f3a6ee03b93273b3d5a4209a514ed0dc0dc26a8`）
- **软件栈**：Python `3.13.9`、PyTorch `2.10.0+cu129`、CUDA build `12.9`、NVIDIA Driver `580.196.07`
- **硬件与环境**：GPU 0 `NVIDIA Graphics Device`（GA102 20 GiB，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，空载 48/20480 MiB，24 °C；`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`）
- **产物目录**：`output/tests/jetfire_block_int8_ga102_20261210/`（含 `env_snapshot.txt`、`jetfire_ga102_probe.json`、`jetfire_ga102_probe.md`）

## 3. 实验 A：真实 Krea-2 权重数值可靠性与 LoRA 5 步更新

从 `krea2_raw_bf16.safetensors` 抽取 `blocks.0.attn.wq.weight` 与 `blocks.0.mlp.gate.weight`（`[256, 256]` 切片），以禁用 TF32 的 FP32 线性参考对比（每格为 `rel_l2 / cosine`）：

| 权重切片 | 场景 | Mode | Scale | `dX` (`rel_l2 / cos`) | `dW` (`rel_l2 / cos`) | Finite |
| --- | --- | --- | --- | ---: | ---: | --- |
| `blocks.0.attn.wq` | `normal` | `bidirectional_int8` | `fp16` | 0.02135 / 0.99977 | 0.01130 / 0.99994 | True |
| `blocks.0.attn.wq` | `normal` | `bidirectional_int8` | `e8m0` | 0.03094 / 0.99952 | 0.01425 / 0.99990 | True |
| `blocks.0.attn.wq` | `normal` | `bidirectional_int8` | `fp32` | 0.02136 / 0.99977 | 0.01131 / 0.99994 | True |
| `blocks.0.attn.wq` | `dy_1e-09` | `forward_int8_backward_bf16` | `fp16` | 0.01986 / 0.99980 | 0.00820 / 0.99997 | True |
| `blocks.0.attn.wq` | `dy_1e-09` | `bidirectional_int8` | **`fp16`** | **1.00000 / —（下溢清零）** | **1.00000 / —（下溢清零）** | True |
| `blocks.0.attn.wq` | `dy_1e-09` | `bidirectional_int8` | **`e8m0`** | **0.03132 / 0.99951** | **0.01481 / 0.99989** | True |
| `blocks.0.attn.wq` | `dy_1e-09` | `bidirectional_int8` | **`fp32`** | **0.02138 / 0.99977** | **0.01132 / 0.99994** | True |
| `blocks.0.mlp.gate` | `dy_1e-07` | `bidirectional_int8` | **`fp16`** | **1.00000 / —（下溢清零）** | **1.00000 / —（下溢清零）** | True |
| `blocks.0.mlp.gate` | `dy_1e-07` | `bidirectional_int8` | **`e8m0`** | **0.02398 / 0.99971** | **0.01586 / 0.99987** | True |
| `blocks.0.mlp.gate` | `dy_1e-07` | `bidirectional_int8` | **`fp32`** | **0.01612 / 0.99987** | **0.01129 / 0.99994** | True |
| `blocks.0.mlp.gate` | `outlier_100x` | `bidirectional_int8` | `e8m0` / `fp32` | 0.02351 / 0.01610 | 0.08256 / 0.05973 | True |

**冻结底模 + rank-16 LoRA 5 步更新（`e8m0`）**：

| 臂 | 5 步 Loss 轨迹 | 单调下降 | 冻结底模逐字节不变 | 有效更新 L2 |
| --- | --- | --- | --- | ---: |
| `bf16_linear` | `0.126673 → 0.117803 → 0.107419 → 0.096484 → 0.086964 → 0.080257` | True | True | 1.98555 |
| `jetfire_fwd_int8_bwd_bf16` | `0.126718 → 0.117882 → 0.107470 → 0.096541 → 0.086994 → 0.080281` | True | True | 1.98708 |
| `jetfire_bidirectional_int8` | `0.126718 → 0.117884 → 0.107468 → 0.096552 → 0.087003 → 0.080296` | True | True | 1.98698 |

## 4. 实验 B：8 层串联线性栈真实 CUDA 激活显存

配置：8 层 `2048×2048` 可训练权重、`X=(4096, 2048)`、关闭 checkpointing、每臂 1 步预热：

| 臂 | 前向保存增量实测 (MiB) | 理论保存增量 (MiB) | 实测 − 理论 (MiB) | 全步峰值分配显存 (MiB) |
| --- | ---: | ---: | ---: | ---: |
| `bf16_linear` | 128.000 | 128.000 | 0.000 | 272.250 |
| `jetfire_fwd_int8_bwd_bf16` (`e8m0`) | 112.094 | 112.094 | 0.000 | 546.000 |
| `jetfire_bidirectional_int8` (`e8m0`) | 112.094 | 112.094 | 0.000 | 565.996 |

注：可训练权重模式下 `ctx` 同时保存了打包后的权重副本 `Q_W`，故总前向保存增量较 `bf16_linear` 降低 `15.9 MiB`（`12.4%`）；若在冻结常驻 INT8 权重路径下不重复保存 `Q_W`，激活保存本身可降约 `47%`。当前纯 PyTorch 参考实现因反量化与分块临时张量，全步峰值高于 `bf16_linear`（`546–566 MiB` vs `272 MiB`）。

## 5. 实验 C：GA102 原生 INT8 Tensor Core 天花板 vs 纯 PyTorch 参考延迟

`cuda_event` 计时，5 次预热 + 20 次采样：

| 矩阵形状 (`M×K×N`) | 算子 | Median (ms) | Mean (ms) | 相对同形状 BF16 倍率 |
| --- | --- | ---: | ---: | ---: |
| `4096 × 4096 × 4096` | `bf16_mm` | 2.00653 | 2.01961 | 1.00× |
| `4096 × 4096 × 4096` | **`native_int8_mm` (`torch._int_mm`)** | **0.64768** | **0.65245** | **0.323×（快 3.10×）** |
| `4096 × 4096 × 12288` | `bf16_mm` | 5.40101 | 5.40803 | 1.00× |
| `4096 × 4096 × 12288` | **`native_int8_mm` (`torch._int_mm`)** | **1.78893** | **1.79682** | **0.331×（快 3.02×）** |
| `1024 × 1024 × 1024` | `jetfire_block_int8_ref_mm` vs `bf16` | 9.78163 vs 0.06963 | 9.67808 | **140.48×（参考慢）** |
| `341 × 341 × 1024` | `jetfire_block_int8_ref_mm` vs `bf16` | 3.46581 vs 0.05222 | 3.48773 | **66.36×（参考慢）** |

## 6. 结论、工程边界与后续方向

- **已证实事实**：
  1. 原始 Jetfire `fp16` block scale 在 `1e-9–1e-7` 微小 `dY` 的双向 INT8 反向中会彻底下溢清零；**`e8m0` 与 `fp32` block scale 完全解决该下溢问题**，且 `forward_int8_backward_bf16` 与 `bidirectional_int8 (e8m0)` 在 LoRA 5 步训练中均与 BF16 轨迹高度吻合。
  2. GA102 原生 INT8 Tensor Core（`torch._int_mm`）在 DiT 典型大矩阵上实测达到 **`3.02×–3.10×`** 相对 BF16 的底层算力加速。
  3. 当前纯 PyTorch 分块参考仅用于数学、autograd 与显存账本验证，不可直接用于生产提速或降峰值显存。
- **待验证项**：基于 Triton / CUTLASS 的融合 32×32 per-block INT8（带 E8M0/FP32 epilogue）前反向内核在 sm80–sm120 实机上的端到端训练提速、峰值显存与长训画质对照。

## 7. 复现命令

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  /mnt/ssd/训练器相关/dragon-trainer/.venv/bin/python \
  scripts/quantization/probe_jetfire_ga102.py \
    --device cuda:0 \
    --source /mnt/ssd/训练器相关/dragon-trainer/models/diffusion_models/krea2_raw_bf16.safetensors \
    --run-dir /mnt/ssd/训练器相关/dragon-trainer/output/tests/jetfire_block_int8_ga102_20261210 \
    --warmup 5 --iters 20
```
