# Anima 整块检查点边界激活 INT8/INT4 量化实测（2026-12-10）

状态：否定结果（保留）。4200-token CUDA 跑通但梯度保真未通过，ROI 偏低已止损；实验原型封存于分支 `codex/agoq-ckpt-act-quant`，未合入 `dev`。

## 1. 背景与实验原型摘要

本实验借鉴 [AGoQ（arXiv:2605.00539）](https://arxiv.org/abs/2605.00539) 按层选择低位宽激活存储的思路，验证在 Anima eager 整块 non-reentrant gradient checkpointing 下，对各块入口残差激活 `x_B_T_H_W_D` 实施对称分组量化（INT8 与 packed INT4，每组保存 1 个 FP32 absmax）的可行性与真实收益。

原型通过 `torch.autograd.graph.saved_tensors_hooks` 拦截 `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` 的首参数激活；前向使用原始输入，反向重放时解包近似激活重算块体。原型包含以下安全与边界处理：

- 豁免 Norm / Softmax 模块与函数、元素数少于 `min_numel` 的小张量、非连续张量、非有限值、数据类型不受支持、压缩后字节数无净收益以及显式 `preserve_input=True` 输入，均走无损保留；
- 检测额外位置参数（含嵌套 tuple/list/dict）是否与边界激活共享存储，发生别名时保留原精度；
- 通过 `weakref` 避免额外引用滞留显存，并以 `_version` 校验阻止保存后原地改写；
- 明确与 CPU/Unsloth checkpoint offload 及 Anima block compile 互斥。

原型代码（`CheckpointActivationCompressor` 与 `Block` 接入）及 32 项 CPU 单元测试已作为研究快照封存于历史分支 `codex/agoq-ckpt-act-quant`（提交 `11b9ea1e`），**未合入 `dev`**。

## 2. 环境与口径

- **代码基线**：`codex/agoq-ckpt-act-quant`（基于 `e711cec6`），实际代码差异与文件校验和保存在证据目录 `source.patch` 与 `fingerprints.txt`。
- **软件栈**：Python 3.13.9、PyTorch 2.10.0+cu129、NVIDIA Driver 580.196.07。
- **硬件与热环境**：单张 GA102 / `sm_86` 20 GiB（UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，bus `00000000:04:00.0`，PCIe Gen3 ×16）。启动前整卡约 48 MiB；高负载采样落在 38–55 °C、1890–1935 MHz、241–345 W。
- **模型与数据口径**：复用[历史 BF16 参考](anima_precision_delivery_batch1_90hx_20261001.md)的固定输入口径，使用已校验的真实 **896×1200 / 4200 token** latent（`[1, 16, 1, 150, 112]`）、固定噪声及 512-token max-padded 文本（`[1, 512, 1024]`）。Anima base v1.0 共 28 块（685 个 BF16 张量）；Batch 1，196 个 rank/alpha 4/4 LoRA 模块（5,160,960 个 FP32 可训练参数）；BF16 autocast、`torch` attention、eager full checkpoint、`swap=0`，AdamW `lr=1e-4`，关闭采样、保存与梯度裁剪。
- **实验流程与容差**：按 `普通 A → INT8 → INT4 → 普通 B` 顺序各执行 4 次有效更新（相同初始权重，seed `20261210`）。首步 `σ=0.5` 用于前向预测与 LoRA 梯度的 A/B 对照；第 2–4 步依次取 `σ = 0.2 / 0.5 / 0.8` 统计步时（含前向、反向、AdamW，CUDA 同步后读墙钟）与显存峰值（PyTorch allocated/reserved 每步重置统计，整卡读数取 500 ms NVML 采样）。事前设定整体 LoRA 梯度相对 L2 容差：INT8 ≤ 5%、INT4 ≤ 25%、A/A ≤ 0.5%。

## 3. GA102 实测结果

| 配置（每组 4 次有效更新） | 步时原值（第 2–4 步，秒） | allocated 峰值（MiB） | reserved 峰值（MiB） | 整卡采样最高（MiB） | 首步 LoRA 梯度整体相对 L2 |
| --- | --- | ---: | ---: | ---: | ---: |
| 普通 A | 1.511 / 1.514 / 1.513 | 5307.4 | 5542 | 5922 | 参考（norm `0.00738`） |
| INT8（28 块，group 128） | 1.557 / 1.556 / 1.559 | 5116.3 | 5312 | 5692 | **48.49%**（单张量最差 127.00%） |
| INT4（28 块，group 128） | 1.575 / 1.575 / 1.571 | 5001.6 | 5228 | 5608 | **2029.15×**（单张量最差 18536.84×） |
| 普通 B | 1.521 / 1.521 / 1.519 | 5307.4 | 5542 | 5922 | 0.77%（单张量最差 1.74%） |

关键观测：

- 四组退出码均为 `0`，各有 4 次有效更新，首步前向预测逐位一致（`prediction_max_abs = 0.0`），loss 均为 `0.101264127`。
- 两档量化每步均完成 28 次打包与解包：28 个 BF16 边界输入原占 `481,689,600 B`（459.4 MiB），INT8 payload 为 `248,371,200 B`，INT4 payload 为 `127,948,800 B`（均含 FP32 absmax）。步峰值分别减少 **191.2 MiB（3.6%）** 和 **305.8 MiB（5.8%）**，但步时分别增加约 +3% 和 +4%。
- INT4 首步梯度范数从普通 A 的 `0.00738` 增至 `14.98`，四步最高达 `60.55`；有限 loss 仅说明短步未 NaN，梯度方向已被严重破坏。普通 B（0.77%）也高于事前预设的 0.5% A/A 严苛阈值，但两档有损误差高出基线噪声 2–5 个数量级。

## 4. 敏感性扫描与无损对照

在同一初始 LoRA 状态、`σ=0.5` 下做无更新的前向与反向诊断：

- **缩小分组粒度（全 28 块）**：INT8 的 `group_size` 从 32 降到 16、8 时，LoRA 梯度相对 L2 依次为 **32.94% / 25.41% / 19.43%**（仍远超 5% 门槛）；INT4 在 `group_size=8` 下仍为 **72.05%**。
- **分段只压连续 7 块（`group_size=128`）**：INT8 四段（`0–6` / `7–13` / `14–20` / `21–27`）依次为 **23.17% / 31.94% / 35.20% / 21.78%**；INT4 四段依次为 **31.44% / 96.30% / 33.59× / 173.29%**（`14–20` 块单张量最差 `365.72×`）。所有已测有损方案均未达标。
- **同 hooks 无损对照**：启用相同 `saved_tensors_hooks` 但 28 块均保留原 BF16 边界张量，在 `σ = 0.2 / 0.5 / 0.8` 下的梯度相对 L2 分别为 **0.98% / 0.85% / 0.70%**，与同轮普通 A/A 对照（**1.34% / 0.98% / 0.70%**）基本一致，从而将超差根因精确锁定在有损激活重放路径，排除了 hook 接线问题。

## 5. 归因、跨容量 ROI 评估与止损结论

### 5.1 数值归因

Anima `Block._forward` 拿到边界残差 `x_B_T_H_W_D` 后立即进入 `LayerNorm + AdaLN` 与注意力层。DiT 深层（尤其是中后段 blocks 14–20）残差流普遍存在显著的通道离群值；连续通道共享单个对称 FP32 absmax 会把同组内大量小幅值通道压成 0 或粗糙量化台阶，反向重算经过 `LayerNorm`（含 `1/std` 缩放）时误差被急剧放大，INT4 直接触发梯度爆炸。

### 5.2 Anima 与大容量模型（Krea-2）ROI 评估

- **Anima（28 层 × `dim=2048`）**：一旦启用 full gradient checkpointing，显存大头是冻结权重与单块重算工作区，28 个边界激活总量仅 **459 MiB**（占整步峰值 5307 MiB 的 **8.6%**），INT8/INT4 实际仅省 **191–306 MiB**，却要承担 48%–2029× 的梯度误差、+3–4% 步时开销以及与 `torch.compile` / offload / PP 互斥的代价。仓库现有的无损 `unsloth_offload` 可异步省下完整边界激活且零误差，完全压倒当前方向。
- **大容量模型评估（以 Krea-2 为例：28 层 × `features=6144`，SingleStream）**：虽然 Krea-2 边界激活放大约 3×（batch=1 下 28 块总计约 **1.5 GiB**，INT8/INT4 理论可省约 **0.7–1.0 GiB**，接近单个 BF16 block 约 0.8 GiB 权重），但依然不具备逆转 ROI 的条件：
  1. 同样针对这 ~1.5 GiB 边界激活，给 Krea-2 补接无损 `unsloth_offload` 就能省下完整 ~1.45 GiB 且数值零误差，接入风险和工程成本远低于激活量化；
  2. Krea-2 `SingleStreamBlock` 与 SwiGLU 已深度采用三层嵌套 checkpoint、fixed resident compile 与 `blocks_to_swap` / PP swap，与当前 `saved_tensors_hooks` 方案高度冲突；
  3. 6144 维大模型的通道离群值只会比 2048 维更重，若无 Hadamard 旋转 / outlier-split 等复杂方案及自定义 Triton 融合内核，几乎必崩。
  4. 仅在“重度 BF16 `block_swap` 打满 PCIe 与主机 RAM + 大 batch/长序列（边界激活 ≥ 2–4 GiB）”的极窄场景下，片上激活压缩才有独特意义；即便在该场景，工程优先级仍明显低于主干权重量化与无损 CPU offload。

### 5.3 结论

否决“整块边界激活朴素对称分组量化”合入主干，正式止损归档。如后续因超大 batch 或长视频训练重启激活压缩研究，应绕开整块 `LayerNorm` 入口的朴素对称 absmax，转向免重算块内算子压缩（如 HyC-LoRA / Jetfire 2D 方向）或离散离群值处理。

## 6. 证据目录

原始输出与复现脚本保存在 `output/runs/anima-agoq-20261210-4kh1SK`（约 142 MiB，含 `source.patch`、`fingerprints.txt`、`assets.stat`、`commands.log`、`off-a/result.json`、`int8/result.json`、`int4/result.json`、`off-b/result.json`、`scan/result.json`、`lossless/result.json` 及 `probe.py`、`scan.py`、`lossless_control.py`）。
