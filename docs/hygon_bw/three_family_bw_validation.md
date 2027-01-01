# 海光 BW（`gfx936`）三模型族 LoRA 与全量微调实测总表

状态：P0/P1/P2/P4 四族闭环与 ROI-3/ROI-4、五族 `gckpt=1` / `every_other` 复测及 `krea2_raw` `every_other` 修复验证全部通过（见 §3–§8）；已合入 `dev` 并推送 `origin/dev`。

测试硬件：单卡海光 **BW**（`gfx936` / 80 CU / 64 GiB HBM / DTK 26.04 / `torch 2.9.0+das.opt1.dtk2604` / `flash-attn 2.8.3`（重拉容器内报 `2.6.1`） / `triton 3.3.0` / 宿主机 `503 GiB` RAM，**容器 cgroup v2 硬上限 `59.0 GiB`**）。
代码基线：`codex/hygon-dcu-dtk-merge-dev-20261231`（含 P1 `734dd54d`、P4 入口 `21018f45`、修复 `3987c470` / `d063651b` / `a36b7324` / `ed4222ac`）。数据集：`kayou_42`（离线缓存置于远端 `/tmp/caches/<family>/cache`）。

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
| **`z_image`** (6.15B) | `muon_adamw`, `lr=1e-5`, `flow_shift=6.0` | **`0→5` + `5→10` 通过** | `changed_count=7`, `zero_delta_names=[]`, `max_abs_delta=0.25`, `header-only` 校验通过；修复 `a36b7324`（TE 默认 GPU）后重测冷启 `inference.py`（`1024×1024`, 20 步, `CFG=4.0`）：**`rc=0`，耗时 `127s`**（修复前 CPU TE 超 `300s`），`finite=true`, `mean=131.45`, `std=63.24`, `clip_hi=0.029%` | **全绿 ✅** |
| **`qwen_image_2_1`** (7.11B) | `muon_adamw`, `lr=2e-6`, **`cfg_dropout=0.0`**<br>*(对照：`bf16_adamw_sr` OOM `58.50+4.34 GiB`)* | **`0→5`（3m51s）+ `5→10` 通过**<br>(`loss 0.342→0.284 / 0.241→0.354`) | **双 CFG 冷启均通过**：<br>`CFG=1.0`：`finite=true`, `clip_hi=0.007%`, **`MAE=2.34, PSNR=31.57 dB, corr=0.9921`**（原生蒸馏保住）；<br>`CFG=3.0`（对照 `base CFG=1.0`）：`finite=true`, `clip_hi=0.148%`, **`MAE=17.045, PSNR=20.31 dB, corr=0.9229`** | **全绿 ✅** |
| **`krea2_raw`** (12.82B) | **`muon_adamw` + `--cpu_offload_optimizer --offload_mode state_only` + `--attn_mode auto`（`flash`）+ `full gckpt`**（1024 桶）<br>*(对照：旧 `bf16_adamw_sr + replica` 需 `95.52/119.40 GiB` 打爆 `59.0 GiB` cgroup → `ed4222ac` 预检以 `rc=2` fail-closed 拦住)* | **`0→3` + `--resume 3→5` 全通过**<br>(`loss 0.151→0.140→0.252 / 0.114→0.162`, **`oom 0 / oom_kill 0`**) | 预检 `device_min=47.76 GiB, host_train=25.12 GiB, host_export=49.00 GiB, host_limit=59.00 GiB`；`weight_delta.json`：`changed_count=3`, `max_abs_delta=3.8147e-05`；冷启 `inference.py`（`1024×1024`, 28 步, `CFG=3.5`, `flash`, `timeout 720s`）：`base rc=0 (421s)`、`ft rc=0 (414s)`，`finite=true`, `clip_hi=4.054%→3.998%`, **`MAE=1.842, PSNR=32.42 dB, corr=0.9965`** | **全绿 ✅** |

**本阶段修复的真实 Bug**：
- **`d063651b`**：`library/training/full_ft_core/io.py` 原先先将 7B–13B 参数 `.cpu()` 再按 `1M` 分块执行 CPU `torch.isfinite().all().item()`，在 12 核容器上引发 7,000 次 OpenMP 屏障耗时 12+ 分钟。改为在 GPU 上做 post-cast `isfinite`（毫秒级）后再拷回 CPU，`qwen_image_2_1` 导出与续训总耗时压至 `3m51s`。
- **`a36b7324`**：① `scripts/krea2/train_full_ft.py` 改为 `--attn_mode auto`（GPU 默认 `flash`），解决硬编码 `torch` 回落稠密 SDPA 导致的 `56.83+4.40 GiB` OOM；② `library/models/z_image/inference_runner.py` 取消硬编码 `device="cpu"`，默认用推理 `device` 跑 8 GB Qwen3 TE，冷启从超时 `300s` 降至 **`127s`**。
- **`ed4222ac`**：远端容器 `free -h` 显示宿主机 `503 GiB`，实际 `/sys/fs/cgroup/memory.max` 硬上限仅 **`59.0 GiB`**，旧版 `copy.deepcopy(model)` + 全量 `host.grad` + CPU `bf16_adamw_sr`（`95.52 GiB`）直接触发容器 OOM-kill（`RC: 137`）。新增 cgroup v2/v1 内存预检与 `--offload_mode state_only`（逐参搬运单参最大 `432 MiB` 上 GPU 更新），将 `muon_adamw` 训练/导出 Host RAM 压至 **`25.12 / 49.00 GiB`** 并跑通 `krea2_raw` 1024 桶 `0→3→5` + 冷启。

---

## 4. 后续优化线索与收口边界

- **本地轻资产归档**：新增 `20270101_krea2_full_ft_retest`（`2.0M`）与 `20270101_z_image_gpu_te_retest`（`1.4M`）轻资产已拉回 `/mnt/ssd/hygon_bw_backups/zone_a_runs/`（仅含日志、`STATUS.json`、`weight_delta.json` 与 `eval_infer/` PNG/`stats.json`，零权重/零 state）；远端 `/tmp/runs/` 临时大权重已清理。
- **高 ROI 后续改进线索（不阻塞本轮收口）**：
  1. `library/models/krea2_raw/strategy.py:309` 在 CPU 上先随机初始化 FP32 `Qwen3VLForConditionalGeneration`（`17.75 GiB`）再 `load_state_dict` 无 `assign=True` 逐张量拷贝，单次冷启加载文本编码器耗时 **`286s`**（26 GB DiT 仅 `6s`）；改为 `meta` 初始化 + `assign=True` 可显著提速并降低容器峰值内存；
  2. `qwen_image_2_1` RGBA `.png` 原始 Alpha 通道出图验收（避开 `preview_decode.py:27`）；
  3. `z_image` 评估解锁 `flash_varlen`（`diffusers 0.38.0` 缺 `_wrapped_flash_attn_backward`）；
  4. 三族单步 Kineto `Core%` 归因与千步收敛/双种子画质对比；
  5. 若继续运行 `krea2_raw` 全量微调，建议平台将容器内存上限从 `59 GiB` 提至 `≥ 128 GiB`。
- **本地与主线状态**：核心代码与修复（含 `a36b7324` / `ed4222ac`）已通过 `--no-ff` 合入 `dev` 并推送至 `origin/dev`（`5e896703`）；本地自动同步器凭据（`SSH_USER` + `SSHPASS`）与 `hygon_bw_sync.py` 排除规则均已校验通过。

---

## 5. 五族 5×2（10/10）视觉对比矩阵补齐与 `luke` MOSS 1000 步实测

在完成主线合并后，利用剩余卡时补齐了全部缺失的 LoRA / Full FT 视觉对比格，并完成 `luke.zip`（61 张图、0 重复、64px/`CONSTANT_TOKEN_BUCKETS` 对齐）的 MOSS-Image BW INT8 1000 步加练。

| 运行目录 | 族 / 类型 / 配方 | 训练指标 | 冷启对比出图（`finite=true`） |
| :--- | :--- | :--- | :--- |
| `20270101_krea2_lora_eval` | `krea2_raw` LoRA `200 步`（`B2_nogckpt`） | `6m27s`（`recent=1.68 s/step`），`44.7/46.1 GiB`，`avr_loss=0.137`，`92M` | `1024×1024` / 28 步 / `CFG=3.5`：**`MAE=26.184, PSNR=15.99 dB, corr=0.8507`**, `clip_hi=4.054%→3.546%` |
| `20270101_z_image_ft50_eval` | `z_image` Full FT `50 步`（`muon_adamw lr=2e-6`）<br>*(对照：`lr=1e-5` 在 `step 38–50` `grad_norm` 飙至 `5.19e7`)* | `lr=2e-6` `grad_norm=84.8`（稳定），`loss=1.19` | `1024×1024` / 20 步 / `CFG=4.0`（GPU-TE `111s`）：**`MAE=91.252, PSNR=7.53 dB, corr=0.3729`**, `clip_hi=3.188%` |
| `20270101_z_image_lora_eval` | `z_image` LoRA `200 步`（`B2` INT8, `attn_mode=torch`） | `9m26s`（`2.83 s/it`），`16.4/31.0 GiB`，`avr_loss=0.489`，`76M` | `1024×1024` / 20 步 / `CFG=4.0`（`115s`）：**`MAE=50.333, PSNR=11.54 dB, corr=0.5568`**, `clip_hi=0.554%` |
| `20270101_qwen21_lora_eval` | `qwen_image_2_1` LoRA `200 步`（`B2_nogckpt`） | `3m53s`（`recent=1.08 s/step`），`44.9/51.6 GiB`，`avr_loss=0.323`，`81M` | `1024×1024` / 28 步 / `CFG=1.0`：**`MAE=40.049, PSNR=13.85 dB, corr=0.7677`**, `clip_hi=0.479%→0.096%` |
| **`20270101_luke_moss_bw_1000`** | **`moss_image` INT8 LoRA `1000 步`**（`MODE=speed`, `luke_61`, `lr=5e-5 cosine`, `SAVE_EVERY=500`） | **`12m32s`**（`1.33 it/s`，尾段 **`0.68 s/step`**），`25.0/26.7 GiB`，`avr_loss=0.306`，`fused_r16=252`，`500/1000` 各 `142M` | 官方 `50 步 / CFG=3.0 / shift=5.0` 双提示词 6 图 + 2 张三联拼图：<br>`p1`：`s500 MAE=4.989 (PSNR 20.31, clip 0.469%)` → `s1000 MAE=7.090 (PSNR 18.20, clip 1.225%)`<br>`p2`：`s500 MAE=20.039 (PSNR 13.96, clip 5.988%)` → `s1000 MAE=27.648 (PSNR 12.31, clip 4.906%)` |

**5×2 结论**：至此 `anima`、`moss_image`、`krea2_raw`、`z_image`、`qwen_image_2_1` **全部 10 格（LoRA + Full FT）均具备 Base vs 微调/LoRA 同提示词同种子冷启对比图、`stats.json` 与拼接图，并已全部拉回本地 `/mnt/ssd/hygon_bw_backups/`**。

---

## 6. 三项高 ROI 优化与三族 Kineto 核级归因（`20270101_roi3_opt`）

在隔离分支 `codex/bw-roi3-opt`（基于 `1093b7be`）完成两处修复并通过 `67 passed` CPU 单测，随后在海光 BW 完成全套真卡 A/B 与三族单步 Kineto（`warmup=2, active=1`）剖析；轻资产（`540K`，零权重）已归档于 ``/mnt/ssd/hygon_bw_backups/zone_a_runs/20270101_roi3_opt/``。

### 6.1 `krea2_raw` 文本编码器冷启加速（`init_empty_weights + assign=True`）

修复 `library/models/krea2_raw/strategy.py::load_krea2_text_encoder`，以 `init_empty_weights(include_buffers=False)` + `load_state_dict(..., strict=False, assign=True)` + `tie_weights()` 替代 CPU 上约 `17.75 GiB` FP32 随机初始化与逐张量拷贝。远端探针确认 `qwen3vl_4b_bf16.safetensors` 共 `713` 个全 BF16 键（`language_model=398`, `visual=315`, `lm_head=False`, `inv_freq=False`）。

| 同窗对照臂 | `load_s` | `fwd_s` | `max_rss_gib` | `meta_params / bufs` | `max_abs_diff` | `bitwise_equal` |
| :--- | ---: | ---: | ---: | :---: | ---: | :---: |
| `before_cpu_fp32`（`5e896703`） | `279.956 s` | `5.192 s` | `19.905 GiB` | `0 / 0` | — | — |
| **`after_meta_assign`** | **`21.741 s`** (**`12.88×`**) | **`4.082 s`** | **`10.938 GiB`** (**`-8.97 GiB`**) | `0 / 0` | **`0.0`** | **`true`** |

### 6.2 `z_image` 解锁本仓 `flash` / `flash_varlen`

远端 `flash_attn 2.6.1` 实际提供 `flash_attn_func` 与 `flash_attn_varlen_func`，仅缺 Diffusers `0.38.0` 检查所需的 `_wrapped_flash_attn_backward`。在 `library/models/z_image/attention_backend.py` 与 `eager_fusion.py` 增加 ROCm fallback：检查失败时直接路由至 `networks.attention_dispatch`（无 mask 走 `flash_attn_func`，bool padding mask 走 `flash_varlen_with_bool_mask`）。

- **单块真卡校验**（`ZImageTransformerBlock`, `dim=3840, heads=30, L=4096, BF16`）：
  - 无 mask：`73.33 → 37.40 ms`（**`1.96×`**），峰值显存 `9.253 → 2.462 GiB`（**`-73.4%`**）；
  - 含 padding mask：`80.83 → 38.46 ms`（**`2.10×`**），峰值显存 `9.356 → 2.562 GiB`（**`-72.6%`**）；
  - 精度对齐：`y cos=0.999993`、`dx cos=0.999983`、`dcond cos=0.999976`、`dq_w cos=0.999976`，`finite=true`，命中 FA2。
- **真实 30L `train.py` 25 步**（`kayou_42`, `bs=1`, `seed=936`）：

| `z_image` Arm | `recent_s_per_step` | 25 步耗时 | `img/s` | `B·img/s` | 峰值 `alloc / res` (GiB) | `avr_loss` | `fused_r16` | 相对 `B0_torch` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| 旧 `B0_torch` (`gckpt=1`) | `3.66 s` | — | `0.27` | `1.68` | `21.6 / 36.2` | `0.451` | — | `1.00×` |
| 旧 `B2_torch` (`gckpt=1`) | `2.89 s` | — | `0.35` | `2.13` | `16.4 / 31.0` | `0.455` | `210` | `1.27×` |
| 旧 `B2_torch_nogckpt` | OOM | — | — | — | `61.89 / 63.98` | — | `210` | 不可用 |
| **`B0_flash` (`gckpt=1`)** | **`1.71 s`** | `47s` | `0.58` | `3.60` | **`14.4 / 16.0`** | `0.451` | — | **`2.14×`** (`-20.2 GiB`) |
| **`B2_flash` (`gckpt=1`)** | **`0.96 s`** | `29s` | `1.04` | `6.41` | **`8.89 / 10.2`** | `0.454` | `210/210` | **`3.81×`** (`-26.0 GiB`) |
| **`B2_flash_nogckpt` (`gckpt=0`)** | **`0.72 s`** | **`23s`** | **`1.39`** | **`8.54`** | **`27.0 / 36.1`** | `0.454` | `210/210` | **`5.08×`（vs `B2_torch` `4.01×`）** |

### 6.3 三族单步 Kineto `Active%` 与算子占比归因

| 配置 | `wall_ms` | `active_ms` | `total_k` (ms) | `Active%` | `Bubble%` | Top 3 类别（耗时 / 占比） | 峰值 `alloc / res` (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `z_image` `B2_torch` (`gckpt=1`) | `2943.36` | `2868.99` | `2870.51` | `97.63%` | `2.37%` | `BF16_GEMM` `1043.36 (36.35%)` · `Copy_Elem` `776.52 (27.05%)` · `SDPA_Softmax` `533.79 (18.60%)` | `16.43 / 31.03` |
| `z_image` `B2_flash` (`gckpt=1`) | `1089.17` | `932.77` | `934.28` | `86.01%` | `13.99%` | `FA2` `323.05 (34.58%)` · `INT8_GEMM` `252.58 (27.03%)` · `BF16_GEMM` `89.73 (9.60%)` | `8.89 / 10.21` |
| `z_image` `B2_flash_nogckpt` | `881.60` | `711.42` | `712.94` | `81.12%` | **`18.88%`** | `FA2` `271.72 (38.11%)` · `INT8_GEMM` `170.10 (23.86%)` · `BF16_GEMM` `66.59 (9.34%)` | `26.95 / 36.14` |
| `qwen21` `B2_flash_nogckpt` | `1005.04` | `968.23` | `969.04` | `96.81%` | `3.19%` | **`Copy_Elem` `352.76 (36.40%)`** · `FA2` `257.48 (26.57%)` · `INT8_GEMM` `198.41 (20.48%)` | `39.55 / 39.87` |
| `krea2_raw` `B2_flash_nogckpt` | `1817.35` | `1650.76` | `1652.84` | `91.16%` | `8.84%` | `INT8_GEMM` `496.00 (30.01%)` · **`BF16_GEMM` `376.72 (22.79%)`** · `FA2` `371.69 (22.49%)` | `44.67 / 46.13` |

**下一轮高价值线索（源自本轮 Kineto 实锤）**：
1. **`qwen_image_2_1`（最高收益）**：`B2_nogckpt` 当前仅开 `dit_triton_fusion=pack`，`Copy_Elem` 高达 **`352.76 ms (36.40%)`**（`direct_copy` `72.10`、`bf16_copy` `43.37`、`mul` `56.98`、`add` `22.35`），另 `layer_norm_grad_input` `19.74 ms`；接入 `norm/act/rope` 融合与 `CACHE_WT=1`（`Alik` 反向 `101.52 ms`）具备显著提速空间。
2. **`krea2_raw`**：`Cijk_Alik_Bljk_BBH` (`×38`) 独占 **`289.25 ms (17.50%)`**（疑似未量化大投影或反向 `dW`），另 `INT8` 反向 `Alik` 占 **`260.17 ms (15.74%)`**、Triton `_rope_kernel` 占 `26.27 ms`（可评估切 HIP `rope_v3` 与 `CACHE_WT=1`）。
3. **`z_image`**：`B2_flash_nogckpt` 已有 `18.88%` 主机发射空泡，且 `INT8` 反向 `Alik` 占 **`67.28 ms (9.44%)`**（`CACHE_WT=1` 有现成收益）。

*状态说明：以上 3 个代码修复当前位于隔离工作树分支 `codex/bw-roi3-opt`，尚未合入 `dev` 或推送。*

---

## 7. 第四轮优化：`qwen_image_2_1` 融合解锁、`CACHE_WT=1` 与 `krea2_raw` `BBH ×38` 定位（`20270101_roi4_opt`）

轻资产（`500K`，零权重）已归档于 ``/mnt/ssd/hygon_bw_backups/zone_a_runs/20270101_roi4_opt/``。

### 7.1 `qwen_image_2_1` 解除遗留 ROCm 融合封锁

将 `library/models/qwen_image_2_1/{eager_fusion,packed_qkv,fused_mlp}.py` 中旧的 `is_rocm_backend()` 硬拦截替换为安全的 `triton.language.extra.hip.libdevice` 探测；本地 `tests/test_qwen21_eager_fusion.py` **`34 passed in 53.03s`**。真卡 25 步同窗 A/B（`kayou_42`, `bs=1`, `B2_nogckpt`）：

| `qwen21` Arm | `recent_s_per_step` | `img/s` | `B·img/s` | 峰值 `alloc / res` (GiB) | `avr_loss` | Kineto `total_k` / `Copy_Elem` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `Q0`（`pack` 对照） | `1.03 s` | `0.97` | `6.90` | `39.5 / 39.9` | `0.353` | `969.04 ms` / **`352.76 ms (36.40%)`** |
| **`Q1`（`norm,act,rope` Triton）** | **`0.81 s`** (`1.27×`) | `1.23` | `8.78` | **`31.1 / 31.4`** (`-8.5 GiB`) | `0.353` | — |
| **`Q2`（`+ HIP rope_v3` 推荐）** | **`0.80 s`** (**`1.29×`**) | **`1.25`** | **`8.89`** | **`31.1 / 31.4`** | `0.353` | — |
| `Q3`（`+ CACHE_WT=1`） | `0.80 s` | `1.25` | `8.89` | `37.6 / 38.1` (`+6.5 GiB`) | `0.353` | **`741.42 ms`** / **`108.63 ms (-69.2%)`** |

Kineto 实锤 `Copy_Elem` 净砍 **`244.13 ms (-69.2%)`**，`INT8_GEMM` 因 `CACHE_WT=1` 由 `198.41 → 191.38 ms`（仅省 `7 ms`，故默认推荐 `Q2`）；`Norm_Act_RoPE` 中 `_rope_kernel`（`×128`, `24.82 ms`）仍走 Triton（原因：`library/ops/rope.py:381-387` 的 HIP `rope_v3` 仅支持 `not interleaved` 且 `width=128` 重复双半表，而 `qwen_image_2_1` 使用 `interleaved=True` + compact `width=64`）。

### 7.2 `z_image` 与 `krea2_raw` `CACHE_WT=1` 及 `--jetfire_scope all` 实测

| 模型族 / Arm | `recent_s_per_step` | 25 步耗时 | `B·img/s` | 峰值 `alloc / res` (GiB) | `avr_loss` | 结论 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `z_image` `B2_flash_nogckpt` `WT=0` | `0.72 s` | `24s` | `8.54` | `27.0 / 36.1` | `0.454` | 显存更宽裕 |
| `z_image` `B2_flash_nogckpt` `WT=1` | **`0.71 s`** | `23s` | `8.66` | `31.9 / 41.1` | `0.454` | `+1.4%`，多占 `+5.0 GiB` |
| `krea2_raw` `main_blocks` `WT=0` | `1.71 s` | — | `7.50` | `44.7 / 46.1` | `0.148` | 对照 |
| `krea2_raw` `main_blocks` `WT=1` | `1.63 s` (`-80 ms`, `+4.9%`) | `45s` | `7.87` | `56.0 / 57.5` | `0.148` | 装入 64 GiB |
| **`krea2_raw` `scope=all` `WT=0`（推荐）** | **`1.40 s`** (`-310 ms`, **`1.22×`**) | **`40s`** | **`9.16`** | **`44.1 / 45.7`** (`-0.4 GiB`) | **`0.148`** | **`fused=196, plain=67, skipped=1`, 五族第一** |
| `krea2_raw` `scope=all` `WT=1`（step 8–9） | **`1.36 s`** (`-350 ms`, `1.26×`) | *(timeout 150 于 step 9)* | `9.43` | `56.0 / 57.6` | `0.139–0.152` | 较 `WT=0` 仅省 `40 ms`，多占 `+11.9 GiB` |

- **`krea2_raw` `BBH ×38`（`289.25 ms / 17.50%`）审计真身**（`krea2_bf16_mm_audit.json`）：
  1. `linear | (512, 2, 2560) | (6912, 2560)` `×24`（`0.870 TFLOPs`）
  2. `linear | (512, 12, 2560) | (2560, 2560)` `×10`（`0.805 TFLOPs`）
  3. `linear | (512, 2, 6912) | (2560, 6912)` `×12`（`0.435 TFLOPs`）
  三项合计 **`2.11 TFLOPs`**，全部来自未纳入 `scope="main_blocks"` 的 **`dit.txtfusion.{layerwise,refiner}_blocks`**（32 个冻结大线性层，权重合计约 `0.7 GiB` BF16）。切换 **`--jetfire_scope all`**（`20270101_krea2_scope_all`）后，`module_replaced` 由 `28 → 67`（`freed` `22.64 → 23.88 GB`），净省 **`-310 ms/step`** 且 `avr_loss=0.148` 精确一致。

### 7.3 最新五族 LoRA 效率总榜（海光 BW 64 GiB）

| 排名 | 模型族 | 参数量 | 主推配置 | 稳态 `s/step` | 单图 `img/s` | **`B·img/s`** | 峰值 `alloc / res` (GiB) |
| :---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **1** | **`krea2_raw`** | `12.82B` | **`scope=all` + `WT=0`** (`GCKPT=0`, `plain=67`) | **`1.40 s`** *(极限 `WT=1`: `1.36 s`)* | `0.71` | **`9.16`** | **`44.1 / 45.7`** |
| **2** | **`qwen_image_2_1`** | `7.11B` | `Q2` (`B2_nogckpt` + `norm,act,rope`) | **`0.80 s`** | `1.25` | **`8.89`** | **`31.1 / 31.4`** |
| **3** | **`z_image`** | `6.15B` | `B2_flash_nogckpt` (`WT=0/1`) | **`0.71–0.72 s`** | `1.39–1.41` | **`8.54–8.66`** | `27.0–31.9 / 36.1–41.1` |
| **4** | **`moss_image`** | `5.08B` | `MODE=speed` (`bs=1`, INT8, `fused=252`) | **`0.68–0.72 s`** | `1.39–1.47` | **`7.06–7.47`** | `25.0 / 26.7` |
| **5** | **`anima`** | `2.10B` | `W25` (`bs=2`, INT8, `chunk`, `fused=196`) | **`0.718–0.719 s`** | **`2.78`** | `5.83` | `27.7 / 34.5` |

*状态说明：ROI-3/ROI-4 与文档已合入 `dev`（`4549e018`）并推送至 `origin/dev`。*

---

## 8. 五族省显存优选复测（`gckpt=1` 与 `every_other`，`20270101_gckpt_matrix`）与 `krea2_raw` 修复验证

轻资产（零权重）归档于 ``/mnt/ssd/hygon_bw_backups/zone_a_runs/20270101_gckpt_matrix/``（`392K`，11 臂全绿 `rc=0, oom=false`）与 ``/mnt/ssd/hygon_bw_backups/zone_a_runs/20270101_krea2_every_other_fix/``（`24K`，`rc=0, oom=false`）。统一口径：25 步、`seed=936`、`rocBLAS INT8`、`attn_mode=flash`。

### 8.1 全量 11 臂 + 修复复测对照表

| Arm | 模型族 | 数据集 / `bs` | 关键配置 | `recent_s` | `img/s` | `B·img/s` | 峰值 `alloc / res` (GiB) | `avr_loss` | `fused / plain / skipped` | 结论 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `k_main_gckpt` | `krea2_raw` | `kayou_42` / `1` | `scope=main_blocks`, `WT=0`, `gckpt=1` | `2.64 s` | `0.379` | `4.86` | `15.6 / 16.0` | `0.148` | `196 / 28 / 40` | 对照 |
| **`k_all_gckpt`** | **`krea2_raw`** | `kayou_42` / `1` | **`scope=all`, `WT=0`, `gckpt=1`** | **`2.41 s`** | `0.415` | `5.32` | **`15.0 / 15.7`** | `0.148` | `196 / 67 / 1` | **推荐极低显存** |
| `k_all_every_other` *(修复前)* | `krea2_raw` | `kayou_42` / `1` | `scope=all`, `WT=0`, `every_other` | `1.41 s` | `0.709` | `9.09` | `44.1 / 45.7` | `0.148` | `196 / 67 / 1` | **异常：等同 `nogckpt`** |
| **`k_all_every_other_fixed`** *(修复后)* | **`krea2_raw`** | `kayou_42` / `1` | **`scope=all`, `WT=0`, `every_other`** | **`1.86 s`** | `0.538` | **`6.89`** | **`29.3 / 30.4`** | `0.148` | `196 / 67 / 1` | **推荐甜点**（居中） |
| `q_pack_gckpt` | `qwen_image_2_1` | `kayou_42` / `1` | `pack`, `WT=0`, `gckpt=1` | `1.42 s` | `0.704` | `5.01` | `9.58 / 9.84` | `0.353` | `128 / 96 / 8` | 对照 |
| **`q_fused_gckpt`** | **`qwen_image_2_1`** | `kayou_42` / `1` | **`norm,act,rope`, `WT=0`, `gckpt=1`** | **`1.08 s`** | `0.926` | `6.58` | **`9.12 / 9.33`** | `0.353` | `128 / 96 / 8` | **推荐（`1.31×` / `-340 ms`）** |
| **`z_flash_gckpt_wt0`** | **`z_image`** | `kayou_42` / `1` | **`flash`, `WT=0`, `gckpt=1`** | **`0.96 s`** | `1.042` | `6.41` | **`8.89 / 10.2`** | `0.454` | `210 / 0 / 66` | **推荐极低显存** |
| `z_flash_gckpt_wt1` | `z_image` | `kayou_42` / `1` | `flash`, `WT=1`, `gckpt=1` | `0.95 s` | `1.053` | `6.47` | `13.8 / 15.2` | `0.454` | `210 / 0 / 66` | 多占 `+5.0 GiB` 仅 `-10 ms` |
| **`m_gckpt_wt0`** | **`moss_image`** | `luke_61` / `1` | **`situ_quant=1`, `WT=0`, `gckpt=1`** | **`0.94 s`** | `1.064` | `5.40` | **`7.28 / 8.41`** | `0.344` | `252 / 0 / 17` | **推荐极低显存** |
| **`m_every_other_wt0`** | **`moss_image`** | `luke_61` / `1` | **`situ_quant=1`, `WT=0`, `every_other`** | **`0.79 s`** | `1.266` | **`6.43`** | **`15.9 / 17.3`** | `0.344` | `252 / 0 / 17` | **推荐甜点** |
| **`a_bs2_gckpt_wt0`** | **`anima`** | `kayou_42` / `2` | **`WT=0`, `gckpt=1`** | **`0.95 s`** | **`2.105`** | `4.42` | **`4.75 / 5.31`** | `0.142` | `196 / 0 / 181` | **推荐极低显存** |
| `a_bs2_gckpt_wt1` | `anima` | `kayou_42` / `2` | `WT=1`, `gckpt=1` | `0.95 s` | `2.105` | `4.42` | `6.39 / 6.94` | `0.142` | `196 / 0 / 181` | 多占 `+1.63 GiB` 零提速 |

### 8.2 `krea2_raw` `every_other` 未生效根因与修复

- **根因**：`library/training/bootstrap.py`（原第 989–993 行，由 `0ed25451` 引入）在 `args.gradient_checkpointing=False` 时仅对 `selective_checkpoint == "split_attention"` 保持 `unet.train()`，其余所有选择性重算模式均被调用 `unet.eval()`。而 `library/models/krea2_raw/dit.py` 的 `SingleStreamBlock.forward()`（第 680 行）和 `_forward()` 嵌套注意力重算（第 653 行）均检查 `self.training`，导致 14 个偶数块的重算被静默跳过（`moss_image/math.py` 未检查 `self.training`，因此未受影响；`anima/models.py` 多处同样检查 `self.training`，修复一并覆盖）。
- **修复**：将 `bootstrap.py` 的判定放宽为 `selective_mode != "off"`（核查 `krea2_raw` 与 `moss_image` 无 `Dropout` / `BatchNorm`，`anima` 的 `output_dropout` 默认 `0.0` 即 `nn.Identity()`）；补充 `tests/test_krea2_selective_checkpoint.py` 单测（11 passed in 6.59s）。
- **真卡复核**（`20270101_krea2_every_other_fix`）：`k_all_every_other_fixed` 落于 **`1.86 s` / `29.3 / 30.4 GiB`**（`avr_loss=0.148` 完全一致），较修复前 `1.41 s / 44.1 / 45.7 GiB` 精确节省 **`-14.8 GiB` alloc / `-15.3 GiB` res**，恰位于 `nogckpt`（`1.40 s / 45.7 GiB`）与 `gckpt=1`（`2.41 s / 15.7 GiB`）中点（理论均值为 `1.905 s / 30.7 GiB`）。
- **低显存统一铁律**：五族在 `gckpt=1` 下均应设置 **`CACHE_WT=0`**（`anima` 省 `1.63 GiB`、`z_image` 省 `5.0 GiB`，步时损失 `0–10 ms`）。

*状态说明：本修复与 §8 文档随 `codex/bw-krea2-every-other` 合入 `dev` 并推送 `origin/dev`。*
