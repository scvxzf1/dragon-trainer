# MOSS-Image-Base 与五族在海光 BW 上的验收报告

> 状态：已归档（由 [three_family_bw_validation.md](../../../docs/hygon_bw/three_family_bw_validation.md)、[native_int8_gfx936.md](../../../docs/hygon_bw/native_int8_gfx936.md) 与 [pareto_16_64gb_gfx936.md](../../../docs/hygon_bw/pareto_16_64gb_gfx936.md) 吸收取代）。原记录状态：MOSS-Image-Base 42L 基线、Phase 2 Triton 融合 A/B、千步真实训练+续训+双种子出图，以及五族真卡合成冒烟（`9/9`）均已完成。

测试硬件：海光 **BW**（`gfx936:sramecc+:xnack-` / 64 GiB / 80 CU / `warp_size=64` / DTK 26.04 / `torch 2.9.0+das.opt1.dtk2604` / `flash-attn 2.8.3` / `triton 3.3.0` / `diffusers 0.38.0` / `transformers 5.27.1`）。

## 1. MOSS-Image-Base 42L 基线矩阵（`M0..M6`）

测试条件：`1024×1024`（`latent=64×64`），`txt_len=256`，BF16，252 个 LoRA 模块（`lora_target_preset="attn_mlp"`）。

| 实验臂 | `attn` | `fusion` | `gckpt` | `bs` | 状态 | 步时 (ms) | 吞吐 (img/s) | 显存 (GiB, alloc/res) | Active | 说明 |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `M2` | `torch` | `off` | True | 1 | ok | 4161.15 | 0.240 | 27.64 / 30.68 | 99.34% | `GEMM=39.4%`、`Other=35.81%`、`Copy_Elem=24.74%` |
| `M0` | `flash` | `off` | True | 1 | ok | **2008.85** | **0.498** | 21.77 / 22.81 | 98.62% | **FA2 提速 2.07×**；`Copy_Elem=30.84%` |
| `M5` | `flash` | `off` | True | 2 | ok | 3728.69 | 0.536 | 24.32 / 25.76 | 98.66% | `Copy_Elem=31.79%` |
| `M3` | `flash` | `off` | False | 1 | **OOM** | — | — | 61.11 / 63.98 | — | 未融合 `_situ` 处触发 `HIP out of memory` |
| `M1/M4/M6` | `flash` | `all` | True/False | 1/2 | **修复前崩溃** | — | — | — | — | 触发 `__nv_tanhf` 隐式转换报错，已在 `18bc8277` + `af12b35e` 修复 |

## 2. Phase 2 MOSS Triton 融合 A/B（`hip.libdevice.tanh` 修复后）

启用 `DRAGON_MOSS_HIP_TRITON_FUSION=1` 与 `triton.language.extra.hip.libdevice.tanh` 后，原始备份 JSON 实测结果如下：

| 实验臂 | `fusion` | `bs` | 步时 (ms) | 吞吐 (img/s) | 相对 `M0` | 显存 (GiB, alloc/res) | Active | `GEMM` | `Copy_Elem` | `Triton_fused` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P2_moss_flash_situ_gckpt_bs1` | `situ` | 1 | 1854.25 | 0.539 | +8.3% | 21.50 / 22.68 | 98.56% | 33.59% | 24.86% | 3.24% |
| `P2_moss_flash_norm_gckpt_bs1` | `norm` | 1 | 1686.16 | 0.593 | +19.1% | 21.27 / 22.22 | 99.39% | 36.86% | 20.23% | — |
| **`P2_moss_flash_all_gckpt_bs1`** | **`all`** | **1** | **1540.38** | **0.649** | **+30.4%** | **21.00 / 22.06** | **99.35%** | **40.67%** | **11.91%** | **3.92%** |
| `P2_moss_flash_all_gckpt_bs1_notune` | `all` (无 warp 调优) | 1 | 1533.14 | 0.652 | +31.0% | 21.00 / 22.06 | 99.29% | 40.65% | 11.92% | 3.94% |
| **`P2_moss_flash_all_gckpt_bs2`** | **`all`** | **2** | **2772.67** | **0.721** | **+44.8%**（vs `M2` **3.00×**） | **22.77 / 24.22** | **99.34%** | **43.01%** | **11.80%** | **4.27%** |

核心结论：
- `Copy_Elem` 从基线 `M0` 的 **`30.84%`** 骤降至 **`11.91%`**，`GEMM` 占比从 `30.95%` 提升至 **`40.67%`–`43.01%`**。
- `all` 与 `all_notune` 步时几乎一致（`1540.38` vs `1533.14 ms`），证明主要收益来自 `hip.libdevice.tanh` **解锁 Triton 融合**，而非 `D=3072` 的 warp 调优。

## 3. Phase 3：MOSS-Image-Base 1000 步真实训练 + `--resume` + 双种子出图

- **数据集**：`shiratama_92_1000`（`91` 对完整二次元图+tag）。
- **预处理**：
  - MOSS Flux2 VAE（`AutoencoderKLFlux2`, `diffusers 0.38.0`）：**`91 / 91` 耗时 `15s`（`8.9 it/s`）**；
  - MOSS BF16 9B TE（`Qwen3_5Model`, `transformers 5.27.1` + `51e43037` SDPA 护卫）：**`91 / 91` 耗时 `54s`**（`cache_moss` 共 182 个文件）。
- **训练配置**：真实 42L `MOSS-Image-DiT`、252 LoRA（`dim=16, alpha=16, attn_mlp`）、`mixed_precision=bf16`、`base_compute=bf16`、`moss_te_quantization=bf16`、`moss_triton_fusion=all`、`attn_mode=flash`、`gradient_checkpointing`、`bs=1`、`timestep_sampling=logit_normal`、`discrete_flow_shift=1.0`、`weighting_scheme=none`、`loss_type=l2`、`lr=5e-5`（cosine, warmup 50）。
- **阶段实测**：
  - **`0 → 500`（`--save_state`）**：`04:11:26 → 04:24:52`（**13m26s**），`avr_loss=0.365`，稳态 `recent_s_per_step=1.33s`，峰值显存 **`11.8 GiB alloc / 12.1 GiB reserved`**（`hy-smi` `12945 / 65520 MiB`，温度 `59–60°C`），产出 `moss_shiratama_1000-step00000500.safetensors`（142M）与 `-state`。
  - **`--resume 500 → 1000`**：`04:24:52 → 04:37:00`（**12m08s**），从 `moss_shiratama_1000-state` 无缝接续（`epoch 7/11` 起步），`avr_loss=0.362`，稳态 `recent_s_per_step=1.34s`，峰值显存保持 **`11.8 GiB alloc / 12.1 GiB reserved`**，**跨续训零漂移、零报错**。
  - 最终产物：`moss_shiratama_1000.safetensors`（`142M`），两份 `precision_report.*.json` 均为 `status='completed'`。
- **双种子出图验收**（`inference.py`, `1024×1024`, 20 步, `cfg=4.0`, `flow_shift=1.0`, `moss_triton_fusion=all`）：
  - `seed=42`（`moss_image_42.png`, `1015 KB`）与 `seed=123`（`moss_image_123.png`, `867 KB`）均以 `RC=0` 完成（单张采样+保存约 `27s`，提示可选探针告警后回退 native PyTorch attention）；
  - 目视核验：双图构图清晰、无花图/噪点/色块，呈明显 `shiratama` 柔和粉彩白裙画风（高光偏柔亮属高键提示词与 `flow_shift=1.0` 组合特征）。
- **历史备份标识**：`20261231_10h/runs/moss_1000`（`145 MiB`，不含 `-state` 优化器目录）。

## 4. Phase 4：五族真卡合成冒烟（`five_family_bw_smoke.py` V2）

在真实海光 BW（`gfx936` / `hip=6.3.26093`）上无额外底模下载实跑：**`9 / 9 passed, 0 failed`**。

| 检查项 | 实测结论 |
| --- | --- |
| `device_backend` | `BW`、`cap=[9, 3]`、`warp_size=64`、`hip=6.3.26093`、原生 BF16 `True`、cuDNN/TF32/pre-Ampere 均为 `False` |
| `anima_sdpa_and_fa2` | `sdpa_backend_context("torch")` 与 `dispatch_attention(flash)` 前反向有限，`cos=0.999996` |
| `ops_wave64` | `fused_situ_glu` 与 `fused_rmsnorm_mod` 前反向有限 |
| `moss_guards` | MOSS `fused_situ_glu` 前反向有限；`moss_te_quantization="nf4"` 显式 fail-closed（1 条错误） |
| `krea2_sdpa_and_guards` | `_cudnn_attention` 在 HIP 下路由 `_torch_sdpa`（GQA 前反向有限）；`set_krea2_attn_fp16(True)` 显式拒绝 |
| `z_image_sdpa_and_compile_guard` | `torch`/`flash` 模式规范化与 `sdpa_backend_context("torch")` 前反向有限 |
| `qwen21_ops_and_sdpa` | 4D `[1, 64, 32, 32]` `native_silu` + `native_layer_norm` 与 `_dispatch_native_attention` 前反向有限 |
| `jetfire_hip_kernels` | `_jetfire_cuda_ops` 跳过编译（`None`）；绑定 **`triton.language.extra.hip.libdevice`**；真卡执行 `quantize_block_int8_2d` 返回 `codes=[4,4,32,32] torch.int8`、`scales=[4,4]` |
| `pp_gate_hip` | `pipeline_parallel_runtime_issue` 显式 fail-closed（`pipeline_parallel_runtime_unavailable`，提示双卡 RCCL 限制） |

> 边界说明：`krea2_raw`、`z_image`、`qwen_image_2_1` 未下载真实大模型权重，本节仅代表离线契约 + 真卡合成算子层验收通过。
