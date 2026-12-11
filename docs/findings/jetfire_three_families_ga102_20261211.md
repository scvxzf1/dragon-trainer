# Jetfire Triton `w8a8_jetfire` 三模型族解锁与 GA102 验收报告

状态：阶段快照

本报告记录将 `z_image`、`qwen_image_2_1` 与 `moss_image` 从 `runtime_base_compute={"bf16"}` 解锁至 `{"bf16", "w8a8_jetfire"}` 后的静/动态回归、GA102 CUDA 单测、MOSS-Image 真实 42 层 `train.py` 端到端冒烟，以及 Z-Image / Qwen Image 2.1 官方宽度 4 层 Diffusers 架构 GA102 探针结果。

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

## 4. Z-Image 与 Qwen Image 2.1 官方宽度 4 层 Diffusers 架构 GA102 探针

因存储盘 `/home/scv/nvme0n1p1` 未在本机挂载，本地缺少两族完整预训练权重，本次使用官方 Diffusers 构造器 + 官方 LoRA 目标注入 + `TrainingBootstrap.maybe_apply_jetfire_base` + 梯度检查点 + 6 步 AdamW 在 GA102 上做架构级实测（结果保存在 `output/tests/jetfire_three_families_ga102_20261211/zimage_qwen_probe.json`）。6 个实验臂全部满足 `all_finite=True`、`base_grad_tensors=0` 与 `frozen_bytes_unchanged=True`。

| 模型族（配置） | 实验臂 | 峰值 Alloc / Reserved | 稳态步耗时 | `rel_l2` | `grad_cos` | Loss（step 0 → 5） | `lora_delta_l2` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Z-Image（4 层，`dim=3840` / `30h` / `cap=2560`，32 LoRA） | `bf16` | `2961.36 MiB` / `3048.0 MiB` | `159.07 ms` | — | — | `1.33817 -> 1.31917` | `0.97695` |
| Z-Image（`lora_patched=32, replaced=16`） | `jetfire_main_blocks` | `2491.03 MiB` / `2708.0 MiB`（`-470.3 MiB`） | `172.03 ms` | `0.013772` | `0.999714` | `1.33848 -> 1.31912` | `0.97640` |
| Z-Image（`lora_patched=32, replaced=12`） | `jetfire_mlp` | `3196.31 MiB` / `3320.0 MiB` | `159.79 ms` | `0.011262` | `0.999969` | `1.33818 -> 1.31934` | `0.97679` |
| Qwen Image 2.1（4 层，16 LoRA） | `bf16` | `3686.89 MiB` / `3840.0 MiB` | `77.89 ms` | — | — | `1.35190 -> 1.35185` | `0.62922` |
| Qwen Image 2.1（`lora_patched=16, replaced=12`） | `jetfire_main_blocks` | `2775.73 MiB` / `3266.0 MiB`（`-911.2 MiB`） | `109.70 ms` | `0.005518` | `0.999762` | `1.35182 -> 1.35174` | `0.62921` |
| Qwen Image 2.1（`lora_patched=16, replaced=12`） | `jetfire_mlp` | `3073.34 MiB` / `3228.0 MiB` | `84.51 ms` | `0.005388` | `0.999971` | `1.35185 -> 1.35173` | `0.62922` |

## 5. 边界与待验收项

- **Z-Image 30 层与 Qwen Image 2.1 32 层完整权重 `train.py` 端到端冒烟**：受限于 `/home/scv/nvme0n1p1` 未挂载，待磁盘就绪后补跑。
- **Anima 全权重 `train.py` 冒烟与 400 步 Dr.Relax 出图质量对比**：均待后续真机验收补齐。
