# Jetfire Triton `w8a8_jetfire` 三模型族解锁与 GA102 验收报告

状态：阶段快照

本报告记录将 `z_image`、`qwen_image_2_1` 与 `moss_image` 从 `runtime_base_compute={"bf16"}` 解锁至 `{"bf16", "w8a8_jetfire"}` 后的静/动态回归、GA102 CUDA 单测、MOSS-Image 真实 42 层（`512×512` 与 `1024×1024 bs=1/bs=2`）与 Anima Base v1.0 完整 28 层（含 `adaln`/调制层过滤前后对照）的 `train.py` 端到端冒烟，以及 Z-Image / Qwen Image 2.1 官方宽度 4 层 Diffusers 架构 GA102 探针结果。

## 1. 环境快照

- 采样来源：`output/tests/jetfire_three_families_ga102_20261211/env_snapshot.txt`
- 采样时间：`2026-12-11T12:32:59+08:00`
- GPU：`GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`（`00000000:04:00.0`，GA102 `sm86`，`20480 MiB` / 可用 `20052.9 MiB`，驱动 `580.196.07`）
- 软件环境：Python `3.13.9`、PyTorch `2.10.0+cu129`、CUDA `12.9`

## 2. 静态契约、单测与 HTTP 预检

- **GA102 CUDA 单测**（`tests/test_jetfire_three_families.py`、`tests/test_jetfire_m23_wiring.py`、`tests/test_jetfire_triton_m22.py`）：`145 passed, 14 warnings`（`53.33s`，`0 skipped`）。
- **后端 CPU 回归**（11 个测试文件）：`351 passed, 5 skipped`。
- **前端检查与单测**：`tsc -b` 与 `vitest`（`src/features/training-config/`）`43` 个测试文件 / `274` 项全绿；`field-help-summary.js` 与 `resources.js` 保持对齐。
- **实时 HTTP 接口校验**（`aiohttp` `TestClient`）：`/api/config/model-families` 返回全部 5 个模型族的 `ui_constraints.runtime_base_compute` 均包含 `w8a8_jetfire`；`/api/training/preflight` 对 `z_image`、`qwen_image_2_1`、`moss_image` + `w8a8_jetfire` 均返回 `base_compute_errors=[]`，而 `z_image` + `nf4` 继续返回 `z_image_base_compute` 中文报错；`mixed-NF4` + `w8a8_jetfire`、`qwen_fused_projections` + `w8a8_jetfire` 与 `PP v0` + `w8a8_jetfire` 均保持 fail-closed。

## 3. MOSS-Image 真实 42 层 10 GB DiT `train.py` 对照冒烟

- 模型与配置：`models/moss_image/MOSS-Image-DiT`（`--method moss_image_lora_t512`），隔离数据集为 `512x512` 2 图 × 3 repeats × 3 epochs = 18 步，`seed=42`，`blocks_to_swap=0`，`network_dim=16`，`network_alpha=16`，命中 100% 磁盘缓存（`output/tests/jetfire_three_families_ga102_20261211/moss_tmp_dataset/`），运行日志与 LoRA 产物保存在 `output/tests/jetfire_three_families_ga102_20261211/{moss_jetfire,moss_bf16}/`。

| 运行臂 | `base_compute` | 峰值 Alloc / Reserved | 稳态 Alloc | `recent_s_per_step` | `avr_loss`（step 2 → 18） | LoRA 产物校验 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `moss_jetfire` | `w8a8_jetfire`（`bidirectional_int8` / `main_blocks` / `fp32`） | `6.02 GiB` / `6.16 GiB` | `5.24 GiB` | `0.98–1.00 s/step` | `0.473 -> 0.695` | `504` tensors、`168/168` 非零 `lora_up`、`nonfinite=0`、`mean_up_norm=0.040774` |
| `moss_bf16` | `bf16` | `10.3 GiB` / `10.4 GiB` | `9.67 GiB` | `0.97–0.99 s/step` | `0.472 -> 0.694` | `504` tensors、`168/168` 非零 `lora_up`、`nonfinite=0`、`mean_up_norm=0.041611` |

- Jetfire 挂载日志：`lora_patched=168`、`module_replaced=84`、`skipped=17`、`freed_base_bytes=9512681472`（`9.51 GB`）→ `packed_bytes=4760985600`（`4.76 GB`）；产物元数据记录 `ss_base_compute=w8a8_jetfire`、`ss_model_family=moss_image`。
- 对照结论：MOSS-Image 在 `512x512` 下步速与 BF16 基本持平，峰值分配显存直降 **`4.28 GiB`（`-41.6%`）**（预留显存降 `4.24 GiB`），18 步 `lora_up` 余弦相似度为 `0.5869`。

### 3.2 MOSS-Image 42 层 `1024×1024`（`4096` 图像 token，`bs=1` 与 `bs=2`）GA102 对照

- 模型与数据：同源 2 张图经 `scripts/preprocess/cache_latents.py` + `MOSS-Image-VAE` 编码为 `1024×1024`（`latents_64x64`，`(128, 64, 64)`），复用同源 `moss_image_te_nf4` 缓存（`max_text_tokens=512`），`--method moss_image_lora`、`blocks_to_swap=0`、`network_dim=16`、`network_alpha=16`、`seed=42`。证据目录：`output/tests/moss_1024_jetfire_ga102_20261211/`（均退出码 `0`）。
- Jetfire 挂载统计（`bs=1` / `bs=2` 一致）：`lora_patched=168`、`module_replaced=84`、`skipped=17`、`freed_base_bytes=9512681472` → `packed_bytes=4760985600`。

| 批次 / 对比臂 | `base_compute` | 峰值 Alloc / Reserved | 稳态 Alloc | 稳态 `recent_s_per_step` | `avr_loss` | LoRA 校验与跨臂余弦 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `bs=1`（12 步）`bs1_bf16` | `bf16` | `11.9 GB` / `12.0 GB` | `9.67 GB` | `3.39–3.40 s/step` | `0.705 -> 0.509` | `504` tensors、`168/168` 非零、`nonfinite=0`、`mean_norm=0.050911` |
| `bs=1`（12 步）**`bs1_jetfire`** | `w8a8_jetfire` | **`7.52 GB` / `7.78 GB`**（**`-36.8%`**） | **`5.25 GB`** | **`2.92–2.93 s/step`（`1.160×` 提速）** | `0.703 -> 0.511` | `168/168` 非零、`nonfinite=0`、vs BF16 `global_cos=0.630353` |
| `bs=2`（10 步）`bs2_bf16` | `bf16` | `14.3 GB` / `14.5 GB` | `9.67 GB` | `6.95–7.08 s/step` | `0.656 -> 0.516` | `504` tensors、`168/168` 非零、`nonfinite=0`、`mean_norm=0.046441` |
| `bs=2`（10 步）**`bs2_jetfire`** | `w8a8_jetfire` | **`9.96 GB` / `10.1 GB`**（**`-30.3%`**） | **`5.25 GB`** | **`6.09–6.10 s/step`（`1.161×` 提速，step 7–10）** | `0.741 -> 0.519` | `168/168` 非零、`nonfinite=0`、vs BF16 `global_cos=0.616094` |

- 规模拐点结论：在 `512×512`（`1024` 图像 token）下 Jetfire 与 BF16 步速基本持平；当图像分辨率升至 MOSS 生产主档 **`1024×1024`（`4096` 图像 token）** 时，无论 `bs=1` 还是 `bs=2`（step 1–5 跳过前段 autotune 后稳态 `6.09–6.10 s/step`），Jetfire 均实现约 **`1.16×` 真实加速**并稳定削减 **`4.34–4.38 GB`** 峰值显存。

## 4. Anima Base v1.0 真实 28 层（4200 token）`train.py` 对照与调制层过滤修复

- 模型与数据：真实全权重 `anima-base-v1.0.safetensors`（28 层，`dim=2048`），隔离复用 4 张 `896×1200`（`4200` token）`_anima.npz` 与 `512`-token max-padded `crossattn_emb`，`num_repeats=3` 共 `12` 步（1 epoch），`network_dim=16`、`network_alpha=16`、`blocks_to_swap=0`、`seed=42`。证据目录：`output/tests/anima_jetfire_ga102_20261211/`（3 臂退出码均为 `0`）。
- 调制层过滤补丁：`library/quantization/jetfire_wiring.py` 在 `main_blocks` / `mlp` 中追加排除 `"adaln"`、`"modulation"` 与路径段 `{"mod", "img_mod", "txt_mod"}`（跳过 `M=1` 时间步调制线性层，保留 `scope="all"` 不变）。

| 运行臂 | 挂载统计 | 峰值 Alloc / Reserved | 稳态 Alloc | 稳态 `recent_s_per_step` | 总耗时（含 JIT） | LoRA 校验与跨臂余弦 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `anima_bf16` | — | `5.3 GB` / `5.55 GB` | `4.16 GB` | `1.54–1.55 s/step` | `20s` | `840` tensors、`280/280` 非零、`avr_loss=0.159` |
| `anima_jetfire`（改前，含 112 层 `adaln`） | `lora_patched=196, module_replaced=112`（`3.88→1.94 GB`） | `4.15 GB` / `5.01 GB` | `2.36 GB` | `1.87–1.91 s/step` | `53s` | `280/280` 非零、`nonfinite=0`、vs BF16 `global_cos=0.682585` |
| **`anima_jetfire_no_adaln`**（改后） | **`lora_patched=196, module_replaced=0, skipped=181`**（`3.52→1.76 GB`） | **`4.31 GB` / `5.18 GB`**（**`-18.7%`**） | **`2.52 GB`**（**`-39.4%`**） | **`1.80–1.81 s/step`**（step 5–12） | **`35s`** | `280/280` 非零、`nonfinite=0`、vs BF16 `global_cos=0.672803` |

- 小结：跳过 112 层 `M=1` 的 `adaln` 调制层后，稳态步时由 `1.87–1.91 s` 降至 `1.80–1.81 s`、12 步总耗时由 `53s` 缩至 `35s`，并保持时间步调制向量为原生 BF16。因 Anima 本身为 `2048` 维较小模型且含 `M=512` cross-attn，eager 模式下单算子量化/反量化调度仍略慢于原生 BF16（`1.81s` vs `1.55s`），其主要价值在于压低约 `39%` 底模常驻显存。

## 5. Z-Image 与 Qwen Image 2.1 官方宽度 4 层 Diffusers 架构 GA102 探针

因存储盘 `/home/scv/nvme0n1p1` 未在本机挂载，本地缺少两族完整预训练权重，本次使用官方 Diffusers 构造器 + 官方 LoRA 目标注入 + `TrainingBootstrap.maybe_apply_jetfire_base` + 梯度检查点 + 6 步 AdamW 在 GA102 上做架构级实测（结果保存在 `output/tests/jetfire_three_families_ga102_20261211/zimage_qwen_probe.json`）。6 个实验臂全部满足 `all_finite=True`、`base_grad_tensors=0` 与 `frozen_bytes_unchanged=True`。

| 模型族（配置） | 实验臂 | 峰值 Alloc / Reserved | 稳态步耗时 | `rel_l2` | `grad_cos` | Loss（step 0 → 5） | `lora_delta_l2` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Z-Image（4 层，`dim=3840` / `30h` / `cap=2560`，32 LoRA） | `bf16` | `2961.36 MiB` / `3048.0 MiB` | `159.07 ms` | — | — | `1.33817 -> 1.31917` | `0.97695` |
| Z-Image（`lora_patched=32, replaced=16`） | `jetfire_main_blocks` | `2491.03 MiB` / `2708.0 MiB`（`-470.3 MiB`） | `172.03 ms` | `0.013772` | `0.999714` | `1.33848 -> 1.31912` | `0.97640` |
| Z-Image（`lora_patched=32, replaced=12`） | `jetfire_mlp` | `3196.31 MiB` / `3320.0 MiB` | `159.79 ms` | `0.011262` | `0.999969` | `1.33818 -> 1.31934` | `0.97679` |
| Qwen Image 2.1（4 层，16 LoRA） | `bf16` | `3686.89 MiB` / `3840.0 MiB` | `77.89 ms` | — | — | `1.35190 -> 1.35185` | `0.62922` |
| Qwen Image 2.1（`lora_patched=16, replaced=12`） | `jetfire_main_blocks` | `2775.73 MiB` / `3266.0 MiB`（`-911.2 MiB`） | `109.70 ms` | `0.005518` | `0.999762` | `1.35182 -> 1.35174` | `0.62921` |
| Qwen Image 2.1（`lora_patched=16, replaced=12`） | `jetfire_mlp` | `3073.34 MiB` / `3228.0 MiB` | `84.51 ms` | `0.005388` | `0.999971` | `1.35185 -> 1.35173` | `0.62922` |

## 6. 边界与待验收项

- **Z-Image 30 层与 Qwen Image 2.1 32 层完整权重 `train.py` 端到端冒烟**：待补跑完整预训练权重真实训练器冒烟（本轮仅跑通官方宽度 4 层 Diffusers 架构探针）。
- **400 步 Dr.Relax 长程出图质量对比**：Krea-2 / MOSS-Image / Anima / Z-Image / Qwen 2.1 均待后续真机验收补齐。
