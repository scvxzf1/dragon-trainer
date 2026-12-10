# Jetfire Triton M2.2（双向全 INT8 反向 + 除微调试护栏 + Krea-2 公平对照）GA102 实测报告（2026-12-11）

状态：阶段快照（GA102 20 GiB 全部验收通过：120 项 CPU+CUDA 单测 0 失败；4 个 DiT 线性形状下 `op` 完整前反向加速比由 M2.1 的 `1.0897×–1.2524×` 提升至 **`1.3423×–1.5255×`**；`trainable_linear` 前向保存激活字节降低 **`49.95%`**，冻结 LoRA 场景消除反量化临时权重后单层峰值分配下降 `31.73 MiB`；Krea-2 前 6 块 `swap=0 vs 0` 公平对照中，M2.2 不仅以 **`1.1818×`** 领先 M2.1 并首次追平且微超同 `swap=0` BF16（`1.0298×`，峰值较 BF16 降 `2281.1 MiB`、较 M2.1 再降 `459.9 MiB`）；全 28 块 4200-token 满血 Krea-2 稳态步时由 M2.1 的 `11118.46 ms` 降至 **`9400.77 ms`**（同 `swap=0` 快 **`1.1827×`**），前向 `rel_l2 = 0.008603`、步 0 `grad_cos = 0.463194`、196 个冻结层逐字节不变）

## 1. 背景与定位

承接 [Jetfire Triton M2.1 实测报告](jetfire_triton_m21_ga102_20261210.md) 与既定局限，M2.2 重点解决三类问题并补齐实验边界：
1. **双向全 INT8 反向与零反量化梯度流**：`JetfireTritonLinearFunction` 新增 `mode="bidirectional_int8"` 与独立 `backward_scale_format`（默认 `"fp32"`），需要 `dW` 时前向仅保存压缩 `q_x`（冻结层零激活保存），反向由 `_jetfire_block_int8_gemm_kernel`（拆分为 `LEFT_IS_E8M0` / `RIGHT_IS_E8M0` 与转置感知 autotune key）直接计算 `dX = dY @ W` 与 `dW = dY^T @ X`，彻底移除 `_dequantize_weight`。
2. **去除默认调试断言与 E8M0 `254` 倒数边界修复**：`_quantize_block_int8_2d_kernel` 增设 `CHECK_FINITE: tl.constexpr = False`（默认关闭 `tl.device_assert` 与 `debug=True`），并修复 `encoded == 254` 倒数由 `0.0` 改为精确次正规数 `2^-127`（`0x00400000`）。
3. **非侵入挂接与同 Swap 公平口径**：新增 `library/quantization/jetfire_runtime.py`（`replace_linear_with_jetfire_triton`），同时补跑 `krea2_sub`（前 6 块 `swap=0 vs swap=0`）揭露 M2.1 在无 swap 时因反量化权重其实慢于 BF16（`0.8713×`）的真实基线，验证 M2.2 实际修复了这笔反向开销。接口契约详见 [Jetfire Triton M2.2 实验文档](../experimental/jetfire-triton-m22.md)。

## 2. 环境快照与证据目录

- **采样时间**：`2026-12-11T04:12:51+08:00`（`tasks.py env-snapshot`）
- **源码基线**：分支 `codex/jetfire-triton-m22`（基于 `dev @ ffdf9215`）
- **软件栈**：Python `3.13.9`、PyTorch `2.10.0+cu129`、CUDA `12.9`、Triton `3.6.0`、Driver `580.196.07`
- **硬件状态**：GPU 0 `NVIDIA Graphics Device`（GA102 20 GiB / `20052.9 MiB`，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，PCIe `00000000:04:00.0`，测前占用 `48 / 20480 MiB`，`25 °C`，`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`）
- **原始证据目录**（未受 Git 跟踪）：
  - `output/tests/jetfire_triton_m22_ga102_20261211/`（含 `env_snapshot.txt`、`pytest_cuda.log`、`bench_all.log`、`jetfire_triton_m22.json`、`jetfire_triton_m22.csv`）

## 3. 单测验证（CPU + CUDA 全量）

执行 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 timeout 300 .venv/bin/python -m pytest tests/test_jetfire_triton.py tests/test_jetfire_triton_m22.py tests/test_jetfire_block_int8.py -q`（注：首次运行因新增转置/混合 scale 维度触发 Triton 冷编译，180s 超时未收尾；放宽至 300s 并以 `set -o pipefail` 复核）：
- **结果**：**`120 passed, 1 warning in 125.28s`**（0 失败、0 skip），完整覆盖 `encoded=254` 倒数 `0x00400000`、隔离进程 `check_finite=True` NaN/Inf 断言、4 种转置方向 + 混合 `e8m0 × fp32`（含非 32 整除 `(37, 65, 99)`）、`dy=1e-9` / `100×` 离群值反向对齐、`saved_tensors_hooks` 激活保存字节对比及 5 步冻结 `LoRAModule` 不变性。

## 4. Benchmark 1（`op`）：完整前反向算子级延迟、显存与精度

固定条件：在线权重前向 + `dX` + `dW` 完整 VJP，5 次预热 + 20 次 CUDA event 中位数，BF16 输入，禁用 TF32；参考真值为同形状禁用 TF32 的 FP32 `F.linear`。

| 矩阵形状 (`M×K×N`) | 臂 | 中位延迟 (ms) | 相对 BF16 加速 ↑ | 峰值 alloc / res (MiB) | `fwd` `rel_l2` ↓ | `dX` `rel_l2` ↓ | `dW` `rel_l2` ↓ | 最小余弦 `cos` ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096×4096×4096` | `bf16_mm` | 6.5920 | 1.0000× | 208.2 / 212.0 | 0.001661 | 0.001662 | 0.001662 | 0.999999 |
| `4096×4096×4096` | `jetfire_m21_fwd_int8` | 5.2634 | 1.2524× | 208.2 / 438.0 | 0.013338 | 0.001662 | 0.001662 | 0.999911 |
| `4096×4096×4096` | **`jetfire_m22_bidir_int8`** | **4.3213** | **1.5255×** | 256.3 / 742.0 | 0.013338 | 0.011946 | 0.011940 | 0.999911 |
| `4096×4096×12288` | `bf16_mm` | 16.9513 | 1.0000× | 464.3 / 502.0 | 0.001662 | 0.001657 | 0.001661 | 0.999999 |
| `4096×4096×12288` | `jetfire_m21_fwd_int8` | 15.3969 | 1.1010× | 464.3 / 662.0 | 0.013338 | 0.001657 | 0.001661 | 0.999911 |
| `4096×4096×12288` | **`jetfire_m22_bidir_int8`** | **12.6290** | **1.3423×** | 576.5 / 998.0 | 0.013338 | 0.011949 | 0.011943 | 0.999911 |
| `6144×6144×6144` | `bf16_mm` | 19.2389 | 1.0000× | 448.3 / 526.0 | 0.001661 | 0.001661 | 0.001661 | 0.999999 |
| `6144×6144×6144` | `jetfire_m21_fwd_int8` | 17.3809 | 1.1069× | 448.3 / 674.0 | 0.013333 | 0.001661 | 0.001661 | 0.999911 |
| `6144×6144×6144` | **`jetfire_m22_bidir_int8`** | **14.0831** | **1.3661×** | 556.5 / 1038.0 | 0.013333 | 0.011943 | 0.011944 | 0.999911 |
| `4200×6144×16384` | `bf16_mm` | 35.1002 | 1.0000× | 762.7 / 804.0 | 0.001661 | 0.001662 | 0.001662 | 0.999998 |
| `4200×6144×16384` | `jetfire_m21_fwd_int8` | 32.2104 | 1.0897× | 762.0 / 940.0 | 0.013337 | 0.001662 | 0.001662 | 0.999911 |
| `4200×6144×16384` | **`jetfire_m22_bidir_int8`** | **25.8140** | **1.3597×** | 949.9 / 1312.0 | 0.013337 | 0.011941 | 0.011942 | 0.999911 |

## 5. Benchmark 2（`vram`）：激活保存字节 vs 整步显存峰值拆分裁定

`4096×4096` Linear（`4096` 行输入，BF16，E8M0 量化）：如实区分“前向图保存字节”与“单层完整前反向瞬时峰值”两项指标：

| 场景 | 臂 | 前向保存激活字节 ↓ | 相对 M2.1 降幅 | 中位步时 (ms) | 基线 alloc (MiB) | 峰值 alloc (MiB) | 峰值增量 delta (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trainable_linear` | `bf16_linear` | 33,554,432 B | — | 6.1501 | 112.2 | 208.2 | 96.0 |
| `trainable_linear` | `jetfire_m21_fwd_int8` | 33,554,432 B | 基线 | 5.2567 | 112.2 | 208.2 | 96.0 |
| `trainable_linear` | `jetfire_m22_bidir_int8` | **16,793,600 B** | **-49.95%** | **4.3832** | 112.2 | 256.3 | 144.1 (+48.1) |
| `frozen_rank16_lora` | `bf16_linear` | 33,685,504 B | — | 4.5783 | 112.5 | 208.8 | 96.2 |
| `frozen_rank16_lora` | `jetfire_m21_fwd_int8` | 33,685,504 B | 基线 | 4.1754 | 96.5 | 256.8 | 160.3 |
| `frozen_rank16_lora` | **`jetfire_m22_bidir_int8`** | 33,685,504 B | 0.0%（均只存 `LoRAModule` 激活） | **3.2983** | 112.8 | **225.1** | **112.3 (-48.0 vs M2.1)** |

- **解释**：全可训练单层下，M2.2 确实削去 `49.95%` 的前向图激活常驻；但单层 `torch.autograd.grad` 内核同时存在 `q_dy` 打包输出及 `dX`/`dW` 中间缓冲，使单层峰值高 `48.1 MiB`（多层网络激活累积时压缩红利才会跨层叠加）。而在实际冻结 LoRA 模式下，M2.2 去掉了每层 `_dequantize_weight`，直接把单层峰值分配压低 **`31.73 MiB`**（delta 降 `48.0 MiB`）。

## 6. Benchmark 3（`edge`）：`254` 倒数、极端 VJP 与 LoRA 5 步对齐

- **`encoded = 254` 实测**：`scale = 1.70141183e38`（`2^127`）、`inverse = 5.87747175e-39`（IEEE-754 位型 `4194304 = 0x00400000`）、`scale * inverse = 1.0`。
- **`dy=1e-9`、`dy=1e-7`、`outlier_100x`（`fp32` 与 `e8m0` 两档反向 scale）**：全部 VJP 项 `all_finite=True` 且非零（`nonzero_all=True`）。相对 CPU `jetfire_autograd` 参考 `rel_l2 = 0–1.64e-5`（`cos = 1.000000`）；`dy=1e-9` 下 `dX/dW` 相对 GPU BF16 基准：`"fp32"` 仅 `rel_l2 = 0.01209 / 0.01216`（`cos = 0.999927 / 0.999926`），`"e8m0"` 为 `0.01615 / 0.01625`（`cos = 0.999870 / 0.999868`）。`outlier_100x` `dW` 相对 BF16 为 `0.08217–0.08237`（`cos = 0.9966`），相对参考 `0–1.44e-6`。
- **5 步 rank-16 LoRA 训练**：`bf16_linear` loss `0.233841 → 0.178199`（`delta_l2 = 1.50567`），`M2.1` `0.233970 → 0.178522`（逐步 `min_cos = 0.999200`），`M2.2 (fp32)` `0.233970 → 0.178552`（`min_cos = 0.999174`、`delta_l2 = 1.50455`），`M2.2 (e8m0)` `0.233970 → 0.178531`（`min_cos = 0.999194`、`delta_l2 = 1.50480`），三组 INT8 臂 `base_unchanged=True`、`base_grad_tensors=0`。

## 7. Benchmark 4 & 5（`krea2_sub` / `krea2_full`）：同 Swap 公平实测与 28 块满血验证

固定配置：真实 `krea2_raw_bf16.safetensors` 与 `post_image_dataset/lora` 缓存，`rank=alpha=16` FP32 LoRA（每块 7 投影），`AdamW lr=1e-4`，`σ=0.5`，`torch` attention，完整块 gradient checkpointing，无 compile，2 步预热 + 10 个稳态优化步。

| 规模 / 样本 | 臂 | Swap | 稳态步时 median (ms) | 同 Swap 相对 BF16 | 相对 M2.1 加速 ↑ | 峰值 alloc / res (MiB) | 步 0 前向 `rel_l2` ↓ | 步 0 LoRA `grad_cos` ↑ | 步 11 Loss（起→终） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **前 6 块** `1024 tokens` | `bf16` | 0 | 1248.83 | 1.0000× | — | 6879.1 / 7124.0 | — | — | 226.909 → 215.943 |
| **前 6 块** `1024 tokens` | `jetfire_m21_fwd_int8` | 0 | 1433.27 | **0.8713×** | 1.0000× | 5057.9 / 5336.0 | 0.007943 | 1.000000 | 228.060 → 217.095 |
| **前 6 块** `1024 tokens` | **`jetfire_m22_bidir_int8`** | **0** | **1212.74** | **1.0298×** | **1.1818×** | **4598.0 / 4952.0** | 0.007943 | **1.000000** | 228.060 → 217.023 |
| **全 28 块** `4200 tokens` | `bf16`（仅数值参考） | 20 | 13200.17 | — | — | 11169.0 / 12250.0 | — | — | 0.07543 → 0.07401 |
| **全 28 块** `4200 tokens` | `jetfire_m21_fwd_int8` | 0 | 11118.46 | — | 1.0000× | 17120.5 / 18004.0 | 0.008603 | 0.472557 | 0.07550 → 0.07408 |
| **全 28 块** `4200 tokens` | **`jetfire_m22_bidir_int8`** | **0** | **9400.77** | — | **1.1827×** | **17114.6 / 18310.0** | 0.008603 | **0.463194** | 0.07550 → 0.07413 |

- **核心结论**：
  1. **`krea2_sub` 消除混杂后的真实画像**：在同等 `swap=0` 下，M2.1 其实比 BF16 慢 `12.9%`（`0.8713×`），此前 M2.1 报告的加速红利主要是避免了 `swap=20` 的 PCIe 搬运；M2.2 用反向分块 INT8 GEMM 抹平反量化惩罚，实现 **真实算力加速（`1.0298×` vs BF16 `swap=0`、`1.1818×` vs M2.1）** 并将 6 块峰值显存进一步降至 **`4598.0 MiB`**（较 BF16 省 `2281.1 MiB`，较 M2.1 再省 `459.9 MiB`）。
  2. **`krea2_full` 满血 Krea-2 13B 稳态收益**：`swap=0` 常驻跑 4200-token 1MP 训练，稳态步时从 M2.1 的 `11.12 s` 降到 **`9.40 s`（快 `1.1827×`）**；步 0 M2.2 相对 M2.1 的 LoRA 梯度余弦为 `1.0`（`max_abs = 7.09e-6`），相对 BF16 参考 `grad_cos = 0.463194`（与 M2.1 `0.472557` 同水平），196 个冻结主块 INT8 载荷经训练后逐字节不变、`optimizer_is_lora_only = True`、`invariants_passed = True`。

## 8. 边界与后续演进

- **仍未包含项**：本阶段聚焦核心反向算子、挂载辅助函数与真机基准，未接入 `train.py` CLI/TOML 配置或 `networks/` 自动发现链路（`LoRAModule` 仍显式挂载），未执行百步以上长程出图评测，未做多卡/非 GA102 硬件实测。
- **下一步建议**：若决定产品化接入，可在独立工作树中将 `replace_linear_with_jetfire_triton` 按显式开关接入目标模型族预装流程，并针对 4200-token 常见形状进一步细化 Triton GEMM autotune/epilogue 融合。
