# 海光 BW（`gfx936`）三模型族 LoRA 与全量微调实测总表

状态：P0/P1/P2 全部完成，P4 完成 `anima` / `z_image` / `qwen_image_2_1`（`krea2_raw` 512 桶待远端 SSH 恢复后补跑，详见 §4）；未合并 `dev`、未推送。

测试硬件：单卡海光 **BW**（`gfx936` / 80 CU / 64 GiB HBM / DTK 26.04 / `torch 2.9.0+das.opt1.dtk2604` / `flash-attn 2.8.3` / `triton 3.3.0` / Host RAM `503 GiB`，可用 `433 GiB`）。
代码基线：`codex/hygon-dcu-dtk-merge-dev-20261231`（含 P1 `734dd54d`、P4 入口 `21018f45`、修复 `3987c470` / `d063651b` / `a36b7324`）。数据集：`kayou_42`（离线缓存置于远端 `/tmp/caches/<family>/cache`）。

相关静态审计与代码：
- [krea2_bw_static_audit.md](krea2_bw_static_audit.md)、[z_image_bw_static_audit.md](z_image_bw_static_audit.md)、[qwen21_bw_static_audit.md](qwen21_bw_static_audit.md)
- `library/training/full_ft_core/{__init__,optim,io}.py`、`scripts/{anima,z_image,qwen_image_2_1,krea2}/train_full_ft.py`
- `scripts/hygon_bw/run_{krea2,z_image,qwen21}_bw_opt.sh`

---

## 1. P0 环境与前置修复

| 模型族 | `/tmp/models/` 落盘 | 离线缓存（`/tmp/caches/`） | 实测解决的关键依赖/缓存问题 |
| :--- | :--- | :--- | :--- |
| **`krea2_raw`** | `2` 文件 + VAE 软链（`35.16 GB`） | `42 _anima.npz` + `42 _krea2_te.safetensors` | 删旧 `family=anima` 软链，按 `family=krea2_raw` 重建 latent `cache_identity` |
| **`z_image`** | `19` 文件（`20.55 GB`） | `42 _z_image.npz` + `42 _z_image_te.safetensors` | `diffusers 0.38.0` 报 `_wrapped_flash_attn_backward` 缺失，P2 先走 HIP 护卫 `attn_mode=torch` |
| **`qwen_image_2_1`** | `27` 文件（`33.13 GB`） | `42 _qwen_image_2_1.npz` + `42 _qwen_image_2_1_te.safetensors` | 远端 `diffusers 0.38.0` 缺 `AutoencoderKLQwenImage21` → 隔离纯 Python `diffusers 0.41.0.dev0`（`e0118ade`）overlay `/tmp/py_qwen21`（`36M`）；补 `processor→tokenizer` 软链；3 张非 32px 对齐图重缩放至独立目录 |

注：远端 `repo/models/` 中已无 `MOSS-Image` 权重，按 24h 计划跳过 MOSS 补账。

---

## 2. P2 三族 LoRA `B0 / B1 / B2` 真卡实测（`bs=1`、25 步、`seed=936`）

全部使用 `network_dim=16`、`lora_target_preset=attn_mlp`、`mixed_precision=bf16`、`blocks_to_swap=0`、`torch_compile=false`、`DRAGON_BW_INT8_FUSE_LORA=1` / `LORA_BWD=1` / `v4_lds16`。

| 模型族（注意力） | Arm | `recent_s_per_step` | `end s/it` | 峰值 `alloc / res` (GiB) | `avr_loss` | `fused_r16` | 相对 `B0` | 裁决 |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- | :---: |
| **`krea2_raw`** (12.9B, `flash`) | `B0` (`BF16 eager`, `gckpt=1`) | `5.08 s` | `5.76 s/it` | `26.9 / 27.3` | `0.148` | — | `1.00×` | 基线 |
| **`krea2_raw`** (12.9B, `flash`) | `B1` (`BF16 + Triton`, `gckpt=1`) | `3.74 s` | `4.81 s/it` | `26.8 / 27.2` | `0.148` | — | `1.36×` | `GO` |
| **`krea2_raw`** (12.9B, `flash`) | **`B2` (`rocblas INT8`, `gckpt=1`)** | **`2.71 s`** | **`3.48 s/it`** | **`16.6 / 17.1`** | **`0.148`** | **`196/196`** | **`1.87×` + `-10.3 GiB`** | **`GO`** |
| **`krea2_raw`** (12.9B, `flash`) | **`B2_nogckpt` (`gckpt=0`)** | **`1.71 s`** | **`2.69 s/it`** | **`45.8 / 47.1`** | **`0.148`** | **`196/196`** | **`2.97×`** | **`GO`（推荐高吞吐档）** |
| **`z_image`** (6.15B, `torch`) | `B0` (`BF16 eager`, `gckpt=1`) | `3.66 s` | `4.04 s/it` | `21.6 / 36.2` | `0.451` | — | `1.00×` | 基线 |
| **`z_image`** (6.15B, `torch`) | `B1` (`BF16 + Triton`, `gckpt=1`) | `3.04 s` | `3.93 s/it` | `21.5 / 36.2` | `0.451` | — | `1.20×` | `GO` |
| **`z_image`** (6.15B, `torch`) | **`B2` (`rocblas INT8`, `gckpt=1`)** | **`2.89 s`** | **`3.22 s/it`** | **`16.4 / 31.0`** | **`0.455`** | **`210/210`** | **`1.27×` + `-5.2 GiB`** | **`GO`（推荐）** |
| **`z_image`** (6.15B, `torch`) | `B2_nogckpt` (`gckpt=0`) | OOM | — | `61.89 / 63.98` | — | `210/210` | `torch` SDPA 禁 `nogckpt` | `ARCHIVE` |
| **`qwen_image_2_1`** (7B, `flash`) | `B0` (`BF16 eager`, `gckpt=1`) | `1.69 s` | `2.26 s/it` | `16.4 / 17.3` | `0.364` | — | `1.00×` | 基线 |
| **`qwen_image_2_1`** (7B, `flash`) | `B1` (`BF16 + Triton`, `gckpt=1`) | `1.69 s` | `2.33 s/it` | `16.4 / 17.3` | `0.364` | — | `1.00×` | `FREEZE` |
| **`qwen_image_2_1`** (7B, `flash`) | **`B2` (`rocblas INT8`, `gckpt=1`)** | **`1.49 s`** | **`1.95 s/it`** | **`9.93 / 10.8`** | **`0.36`** | **`224/224`** | **`1.13×` + `-6.5 GiB`** | **`GO`（低显存档）** |
| **`qwen_image_2_1`** (7B, `flash`) | **`B2_nogckpt` (`gckpt=0`)** | **`1.06 s`** | **`1.83 s/it`** | **`44.9 / 51.6`** | **`0.36`** | **`224/224`** | **`1.59×`** | **`GO`（推荐高吞吐档）** |

**本阶段修复的真实 Bug（`3987c470`）**：`qwen_image_2_1 B2` 首次报 `Flash varlen does not support dtype=torch.float32`，根因是 `library/quantization/_jetfire_hip_ops.py` 在 AMP `autocast` 下将 `fp32` LayerNorm 输出算完后再 `.to(x.dtype)` 转回 `fp32`。新增 `_bw_output_dtype(x)` 对齐 `F.linear` autocast 输出 dtype 后立即解锁 `224/224`。

---

## 3. P4 四族全量微调冒烟、`--resume` 与冷启出图实测

| 模型族 | 配方（`full gckpt`, `grad_accum=2`） | 训练 & `--resume` | 关键校验与冷启 `inference.py`（`stats.json`） | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **`anima`** (2B) | `bf16_adamw_sr`, `lr=5e-6`, `llm_adapter` 冻结 | **`0→5` + `5→10` 通过**（`4.84–5.26 s/step`） | **`llm_adapter_changed=0`**（5 与 10 步均零变动）；`er_sde`/24 步/CFG 4.5：`finite=true`, `clip_hi=0.018%`, **`MAE=67.494, PSNR=10.13 dB, corr=0.3855`** | **全绿 ✅** |
| **`z_image`** (6.15B) | `muon_adamw`, `lr=1e-5`, `flow_shift=6.0` | **`0→5` + `5→10` 通过** | `changed_count=7`, `zero_delta_names=[]`, `max_abs_delta=0.25`, `header-only` 校验通过；冷启 `inference.py` 因 `library/models/z_image/inference_runner.py` 硬编码 `device="cpu"` 跑 8 GB Qwen3 TE 超 300s（**已在本地修复为默认 GPU、`--text_encoder_cpu` 退回 CPU**，待重测） | **训练/续训通过**（冷启已修，待重测） |
| **`qwen_image_2_1`** (7.11B) | `muon_adamw`, `lr=2e-6`, **`cfg_dropout=0.0`**<br>*(对照：`bf16_adamw_sr` OOM `58.50+4.34 GiB`)* | **`0→5`（3m51s）+ `5→10` 通过**<br>(`loss 0.342→0.284 / 0.241→0.354`) | **双 CFG 冷启均通过**：<br>`CFG=1.0`：`finite=true`, `clip_hi=0.007%`, **`MAE=2.34, PSNR=31.57 dB, corr=0.9921`**（原生蒸馏保住）；<br>`CFG=3.0`（对照 `base CFG=1.0`）：`finite=true`, `clip_hi=0.148%`, **`MAE=17.045, PSNR=20.31 dB, corr=0.9229`** | **全绿 ✅** |
| **`krea2_raw`** (12.82B) | 常驻 `bf16_adamw_sr`（`95.52 GiB`）；`--cpu_offload_optimizer`（1024 / 512 桶） | 常驻被预检正确拒绝；1024 桶 `--cpu_offload_optimizer` **OOM（`56.83+4.40 GiB`，试图分配 `3.80 GiB`）**——日志证实 `scripts/krea2/train_full_ft.py` 硬编码 `set_attention_mode("torch")` 回落稠密 SDPA（**已在本地修复为 `--attn_mode auto`：GPU 默认 `flash`**，待重测 1024 与 512 桶）；512 桶已建缓存并启动 `0→3`，`07:16` 遇远端 `RC: 137` 中断 | 待远端 SSH 恢复后优先重测 `flash` 模式下 1024/512 桶 `0→3→5` 与冷启 | **边界与根因已定位，待重测** |

**本阶段修复的真实 Bug（`d063651b`）**：`library/training/full_ft_core/io.py` 原先先将 7B–13B 参数 `.cpu()` 再按 `1M` 分块执行 CPU `torch.isfinite().all().item()`，在 12 核容器上引发 7,000 次 OpenMP 屏障耗时 12+ 分钟。改为在 GPU 上做 post-cast `isfinite`（毫秒级）后再拷回 CPU，`qwen_image_2_1` 导出与续训总耗时压至 `3m51s`。

---

## 4. 待续项与安全边界

- **远端 SSH 状态**：`07:16` `task-4304` 收到 `RC: 137`，`07:26` 后台 `hygon-bw-sync-assets.service` 亦报 `rc=137` 及连续 `rc=5 Permission denied`（疑容器重启或口令轮换，已停止重试）。**所有持久日志、`STATUS.json` 与 `eval_infer/*.png` 位于 NFS `/root/private_data/dragon-dtk/runs/`**，且已于 `07:17` 前被本地 `systemd` 自动同步至 `/mnt/ssd/hygon_bw_backups/zone_a_runs/`（同时发现自动同步器已误拉回约 `102 GB` 全量 `.safetensors`/`*-state/` 至 `/mnt/ssd` `20G` 与 `/mnt/3t` `81.7G`，导致 `/mnt/ssd` 仅余 `12G`、`/mnt/3t` 仅余 `52G`，须由用户确认清理策略或更新排除规则）。
- **未完成项（待远端 SSH 恢复）**：
  1. `krea2_raw` 同步本地 `--attn_mode auto`（`flash`）修复后，重测 `--cpu_offload_optimizer` 下 1024 / 512 桶 `0→3→5` + 冷启；
  2. `z_image` 同步本地 TE 设备修复后，重测 GPU-TE 冷启出图验收，及评估解锁 `flash_varlen`（补 `_wrapped_flash_attn_backward` 垫片）；
  3. `qwen_image_2_1` RGBA `.png` 原始 Alpha 通道出图验收（避开 `preview_decode.py:27`）；
  4. 三族单步 Kineto `Core%` 归因与可选 P3 `bw_swiglu_quant` 评估；
  5. 千步收敛与双种子画质对比。
- **Git / 合入边界**：全部改动保留在 `codex/hygon-dcu-dtk-merge-dev-20261231`，未合并 `dev`、未 `git push`。
