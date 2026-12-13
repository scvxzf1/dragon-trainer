# QTIP 1MAD × AQLoRA v2 多模型族全量离线转换与 GA102 真机 `train.py` 冒烟验收

状态：已实证（GA102 20 GiB 上完成 `moss_image`、`z_image`、`qwen_image_2_1` 三族全尺寸 BF16 底座的 4-bit `L=10` 离线 `convert-qtip` 转换、`--verify-only` 校验与真实 `train.py` 10 步 `blocks_to_swap=0` 训练冒烟，含 `moss_image` 的 `MOSS_TRITON_FUSION=0/1` 对照；仅限短训冒烟，不含长训生成质量或独立推理评测）

日期 / 分支：2026-12-13，`codex/qtip-m24-family-smoke`（基于 `dev @ a5acf5d9`）
硬件与环境：GA102 20 GiB（20480 MiB / `19.583 GiB` PyTorch 可见），PyTorch `2.10.0+cu129`，Python 3.13.9
证据目录（未跟踪运行目录）：`output/tests/qtip_m24_multi_family_20261213/`（含 `configs/`、`logs/`、`train/`、`cache_moss/`、`cache_z_image/`、`cache_qwen/`、`quantized/`；前序 Krea-2 基线见 [qtip_1mad_triton_m22_ga102_20261212.md](qtip_1mad_triton_m22_ga102_20261212.md)）

---

## 1. 结论摘要

继 M2.2 在 `krea2_raw` 上打通离线 QTIP 1MAD × AQLoRA v2 与 400 步质量对照后，本轮对 M2.3 已接线的其余三个模型族（`moss_image`、`z_image`、`qwen_image_2_1`）在 GA102 20 GiB 单卡上完成全权重离线转换、完整性校验与端到端 `train.py` 10 步冒烟（`blocks_to_swap=0`、`torch_compile=false`、plain LoRA `dim=16 / alpha=16`、`bs=1`）：

1. **三族全尺寸 4-bit `L=10` 离线转换与 `--verify-only` 全部一次性通过**：
   - **`moss_image`**：252 候选 / 201 量化 + 51 保留主块 BF16（`bf16_attn_frac=0.7794`），导出体积 **`3.743 GiB`**（`4,019,352,096` B，`6.3266 bpw`），转换耗时 `623.019 s`。
   - **`z_image`**：240 候选 / 200 量化 + 40 保留主块 BF16（`bf16_attn_frac=0.6974`），导出体积 **`4.946 GiB`**（`5,310,765,488` B，`6.9026 bpw`），转换耗时 `912.049 s`。
   - **`qwen_image_2_1`**：224 候选 / 182 量化 + 42 保留主块 BF16（`bf16_attn_frac=0.8400`），导出体积 **`4.853 GiB`**（`5,210,492,768` B，`5.8584 bpw`），转换耗时 `739.183 s`。
2. **GA102 20 GiB `blocks_to_swap=0` 常驻训练全部轻松落盘（零 OOM、零非有限值）**：
   - **`moss_image`（`MOSS_TRITON_FUSION=0`）**：峰值 **`6.349 GiB` alloc / `6.572 GiB` reserved**，稳态步时 **`3.628 s/step`**，`168/168` `lora_up` 非零更新。
   - **`moss_image`（`MOSS_TRITON_FUSION=1`）**：峰值降至 **`5.614 GiB` alloc / `5.828 GiB` reserved**（再省 **`0.735 GiB`**），稳态步时降至 **`2.972 s/step`**（整体中位 `3.006 s/step`，较融合关闭提速 **~18%**），step-10 平均 loss 与基线几乎完全重合（`0.611090` vs `0.611188`）。
   - **`z_image`**：峰值 **`7.356 GiB` alloc / `7.537 GiB` reserved**，中位步时 **`3.860 s/step`**，`136/136` `lora_up` 非零更新。
   - **`qwen_image_2_1`**：`qwen_fused_projections=off`、`torch_compile=false`、`blocks_to_swap=0` 下峰值仅 **`7.710 GiB` alloc / `7.889 GiB` reserved**（远低于 20 GiB 上限，无需退档 3-bit 或换块），中位步时 **`6.288 s/step`**（steps 2–10 中位 `6.309 s/step`），`128/128` `lora_up` 非零更新。

---

## 2. 实验条件与数据源说明

- **数据集与缓存**：统一从公开插画风格图集中抽取 4 张 `1024` 档常驻 token 桶图片（`sample_01`–`sample_04`，`num_repeats=3`，每 epoch 12 样本），各自预处理到隔离缓存目录：
  - `moss_image`：`896×1200`（×2）、`768×1344`（×1）、`1008×1024`（×1），VAE float32 + NF4 TE（`max_token_length=4096`）写入 `output/tests/qtip_m24_multi_family_20261213/cache_moss/`。
  - `z_image`：同 4 张桶分辨率，Flux VAE bf16 + Qwen3-4B TE bf16 写入 `output/tests/qtip_m24_multi_family_20261213/cache_z_image/`。
  - `qwen_image_2_1`：经 `scripts.preprocess.resize_images --model_family qwen_image_2_1` 对齐 32px 桶步长至 `896×1184`（×2）、`768×1344`（×1）、`992×1024`（×1）（对应 `4144 / 4032 / 3968` tokens），Qwen 64ch VAE bf16 + Qwen3-VL-8B TE bf16 写入 `output/tests/qtip_m24_multi_family_20261213/cache_qwen/`。
- **训练超参**：`model_family` 分别为 `moss_image` / `z_image` / `qwen_image_2_1`；`network_module="networks.lora_anima"`（`dim=16, alpha=16, network_train_unet_only=true`）；`mixed_precision="bf16"`、`base_compute="bf16"`、`attn_mode="torch"`、`gradient_checkpointing=true`、`torch_compile=false`、`blocks_to_swap=0`、`AdamW(weight_decay=0)`、`lr_scheduler="constant"`、`max_train_steps=10`、`seed=20261213`；MOSS `lr=5e-5`，Z-Image 与 Qwen 2.1 `lr=1e-4`。
- **本地权重来源与盘位注记**：
  - MOSS-Image 在对外部 USB 盘读取时触发 `OSError: [Errno 5]`（后续内核记录 `usb 1-2: USB disconnect`），因此通过 `rsync --partial --bwlimit=30000` 暂存至本地 SSD 临时目录后完成转换与校验（随后立即清理临时源与中间缓存以保留 SSD 空间）。
  - Z-Image 最初仅在常规目录发现 FP8 权重（不可直接用于 QTIP BF16 转换），随后在本地 `/mnt/3t/10_备份/nvme0n1p1-backup-20260721/Z-Image/` 找到完整 Diffusers BF16 套件（`transformer/` 2 分片、`text_encoder/`、`vae/`）并直接完成全流程。
  - Qwen-Image-2.1 完整套件位于本地 `/mnt/3t/nvme-rescue-20261126/ComfyUI/local_models/`（`qwen_image_2.1_bf16.safetensors`、`qwen3vl_8b_bf16.safetensors`、`qwen_image_2.1_vae_bf16.safetensors`）。

---

## 3. 全量离线转换与 `--verify-only` 结果（4-bit `L=10`）

命令行统一采用 [convert_qtip_1mad.py](../../scripts/quantization/convert_qtip_1mad.py)（`--bits 4 --L 10 --aqlora-scope main-blocks --aqlora-metric rel_l2 --aqlora-budget-mode param_ratio --keep-bf16-ratio 0.103 --alpha-attn 2.0 --score-quant-format nf4 --score-device cuda --quantize-device cuda`）：

| 模型族 | 候选 / 量化 / 保留主块 BF16 | Attention BF16 占比 | 原始量化段字节 | 打包量化段字节 | 导出总体积 (`effective_bpw`) | 转换耗时 (s) | `--verify-only` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `moss_image` | 252 / 201 / 51 | `0.7794` | `8,550,088,704` | `2,404,712,448` | **`3.743 GiB`** (`6.3266`) | `623.019` | 通过 (`c467069ebc11...`) |
| `z_image` | 240 / 200 / 40 | `0.6974` | `9,737,994,240` | `2,738,810,880` | **`4.946 GiB`** (`6.9026`) | `912.049` | 通过 (`5f0f2affed94...`) |
| `qwen_image_2_1` | 224 / 182 / 42 | `0.8400` | `12,549,357,568` | `3,529,506,816` | **`4.853 GiB`** (`5.8584`) | `739.183` | 通过 (`89f4158d066c...`) |

注：上述转换耗时均包含 CPU/盘读取整模计算 `source_sha256`、AQLoRA 评分与 GPU Trellis 编码写盘；Z-Image 的 2 分片读自机械盘 `/mnt/3t`，故耗时高于 SSD 暂存后的 MOSS-Image。

---

## 4. `train.py` 10 步真机冒烟实测汇总（`blocks_to_swap=0`）

各臂均通过 `qtip_training_errors()` 零报错预检并生成完整 `progress.jsonl` 与 step-10 LoRA `.safetensors`（`ss_model_family` 标签精确匹配）：

| 模型族 / 变体 | `run_start → step1` (s) | 峰值 Alloc / Reserved (GiB) | 稳态 Alloc (GiB) | 全部 `recent_s_per_step` 中位 / 稳态中位 (s) | Step-1 → Avg-10 Loss | `lora_up` 非零 | 非有限张量 / Loss |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `moss_image` (`MOSS_TRITON_FUSION=0`) | `21.683` | `6.349` / `6.572` | `3.948` | `3.629` / `3.628` | `0.890313 → 0.611188` | `168/168` | `0` / `0` |
| `moss_image` (`MOSS_TRITON_FUSION=1`) | `19.832` | **`5.614`** / **`5.828`** | `3.948` | **`3.006`** / **`2.972`** | `0.890405 → 0.611090` | `168/168` | `0` / `0` |
| `z_image` | `25.489` | `7.356` / `7.537` | `5.154` | `3.860` / `3.860` | `0.358289 → 0.545469` | `136/136` | `0` / `0` |
| `qwen_image_2_1` (`qwen_fused_projections=off`) | `29.672` | `7.710` / `7.889` | `5.062` | `6.288` / `6.309` | `0.290873 → 0.286790` | `128/128` | `0` / `0` |

关键观察：

1. **快速加载路径一致兑现**：从各日志时间戳核对，Z-Image DiT 加载至注意力就绪耗时约 `6 s`（`11:21:40 → 11:21:46`），MOSS 与 Qwen 2.1 从 `run_start` 至完成 `load_qtip_into` + LoRA 注入 + 优化器就绪 + step-1 前反向也仅 `19.8–29.7 s`（全流程总墙钟 `54.7–93.9 s`）。
2. **`moss_image` 上 QTIP × Triton Fusion 叠加正向收益**：开启 `MOSS_TRITON_FUSION=1`（融合 `situ_glu` 与 `rms_norm_mod`）后，在不改变稳态权重常驻显存（同为 `3.948 GiB`）的前提下，把激活峰值由 `6.349 GiB` 压低至 `5.614 GiB`（**−0.735 GiB / −11.6%**），同时稳态步速由 `3.628 s` 缩短到 `2.972 s`（**+18.1% 吞吐**），且 10 步平均 loss 与基线仅差 `9.8e-5`。
3. **`qwen_image_2_1` 的 20 GiB 容量余量充足**：Qwen Image 2.1 4-bit L10 导出权重 `4.853 GiB`（原始参数约 7B 级、32 个主块），在 `1024` 档常驻 token 桶下即使 `blocks_to_swap=0` 也仅占用 `7.710 GiB` 峰值 alloc（不足 20 GiB 卡容量的 40%），与同族需要换块的 24 GB+ 全精度 / 高激活负载形成鲜明对比；在 12 GB 显卡上也具备无需 swap 或极少 swap 运行的潜力。

---

## 5. 证据文件索引与未覆盖边界

- **转换与校验日志**：
  - `output/tests/qtip_m24_multi_family_20261213/logs/convert_moss_4b_l10.log`、`verify_moss_4b_l10.log`
  - `output/tests/qtip_m24_multi_family_20261213/logs/convert_z_image_4b_l10.log`、`verify_z_image_4b_l10.log`
  - `output/tests/qtip_m24_multi_family_20261213/logs/convert_qwen_4b_l10.log`、`verify_qwen_4b_l10.log`
- **10 步训练日志与进度回执**：
  - `output/tests/qtip_m24_multi_family_20261213/logs/smoke_moss_qtip_4b_l10.log`、`train/smoke_moss_qtip_4b_l10/progress.jsonl`
  - `output/tests/qtip_m24_multi_family_20261213/logs/smoke_moss_qtip_4b_l10_fusion.log`、`train/smoke_moss_qtip_4b_l10_fusion/progress.jsonl`
  - `output/tests/qtip_m24_multi_family_20261213/logs/smoke_z_image_qtip_4b_l10.log`、`train/smoke_z_image_qtip_4b_l10/progress.jsonl`
  - `output/tests/qtip_m24_multi_family_20261213/logs/smoke_qwen_qtip_4b_l10.log`、`train/smoke_qwen_qtip_4b_l10/progress.jsonl`
- **明确边界（不外推）**：
  - 本次仅验证了 4-bit `L=10`、`blocks_to_swap=0` 下的 10 步 `train.py` 数值有限性与收敛启动，未覆盖三族各自的长训（200–400 步）出图质量、独立 `inference.py` E2E 采样或 `qwen_image_2_1` Edit 任务链路；如需在三族上验证 `blocks_to_swap > 0`，需结合已合入 `dev` 的 P0-1 补丁再行实测。
