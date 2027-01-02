# 海光 BW3000（`gfx936`）一键训练脚本说明

> 导航：[返回海光 BW3000 专项引导](../../docs/hygon_bw/README.md) · [环境搭建](../../docs/hygon_bw/environment.md) · [踩坑与排障](../../docs/hygon_bw/pitfalls.md)

适用于 **海光 BW3000（设备名 BW / 架构 gfx936 / 64 GiB / 软件栈 DTK 26.04）**。本目录共 7 个脚本，按定位分为两类：

| 类别 | 脚本 | CLI 透传 / 自定义路径 | 定位说明 |
| :--- | :--- | :---: | :--- |
| **便携式通用启动器** | `hygon_bw_env.sh`、`run_anima_bw_opt.sh`、`run_moss_bw_opt.sh` | 支持 `EXTRA_ARGS` 与 CLI 透传 | 日常 Anima / MOSS LoRA 训练与环境变量档位切换 |
| **便携式全参启动器** | `run_moss_full_ft_opt.sh` | 支持 `EXTRA_ARGS` 与 CLI 透传 | 日常 MOSS-Image 5.08B 单卡全量微调（含 `STAGE_CACHE=1`） |
| **新三族 LoRA 启动器** | `run_krea2_bw_opt.sh`、`run_z_image_bw_opt.sh`、`run_qwen21_bw_opt.sh` | 支持 CLI 透传（直接附加或 `-- <args...>`）与全环境变量路径覆写 | 已升级内置 ROI-3/ROI-4 真卡最优默认参数（`MODE=bf16|bf16-fuse|int8`，默认保守 `GCKPT=1`，见 §3） |

---

## 1. Anima / MOSS LoRA 启动器与环境档位（`hygon_bw_env.sh`、`run_{anima,moss}_bw_opt.sh`）

下表为 `hygon_bw_env.sh` 各档位的**实际环境变量定义**及对应 [Wave 1–4 真卡基准](../../docs/hygon_bw/native_int8_gfx936.md)（30 步短窗基线；MOSS `bs=1`，Anima `bs=2`；显存为 allocated / reserved 峰值）：

| Profile | 启动器 / `MODE` | 脚本默认 `CACHE_WT` | 脚本默认 `SITU_QUANT` | 30 步基准 `s/step` | 30 步吞吐 / `s/it` | 峰值显存（GiB） | `avr_loss` |
| --- | --- | :---: | :---: | --- | --- | --- | --- |
| `moss` | `run_moss_bw_opt.sh` / `speed`（默认） | `0` | `1` | `0.72` | `1.01 s/it` | `25.1 / 26.7` | `0.354` |
| `moss-wt` | `run_moss_bw_opt.sh` / `wt` | `1` | `1` | `0.72` | `1.01 s/it` | `29.5 / 31.1` | `0.354` |
| `moss-gckpt` | `run_moss_bw_opt.sh` / `gckpt` | `0` | **`0`** *(见下方覆盖建议)* | `0.95–0.96` | `1.16 s/it` | `7.29 / 8.13` | `0.354` |
| `anima` | `run_anima_bw_opt.sh` / `speed`（默认） | **`1`** *(硬编码)* | `0` | `0.72` | `2.78 img/s` | `27.8 / 28.1` | `0.0931` |
| `anima-gckpt` | `run_anima_bw_opt.sh` / `gckpt` | **默认 `1`** *(支持 `CACHE_WT=0`)* | `0` | `0.95` | `1.18 s/it` | `6.38 / 6.65` | `0.0931` |
| `off` | 仅环境回退 | `0` | `0` | — | — | — | — |

> **千步长训与最新省显存覆盖建议（重要）**：
> - Anima（`kayou_anima_1000_ab`）与 MOSS（`20261231_kayou_moss_1000_ab`、`20270101_luke_moss_bw_1000`）均已完成 **1000 步长程收敛、BF16 vs INT8 同窗 A/B 与冷启出图验证**（详见 [native_int8_gfx936.md](../../docs/hygon_bw/native_int8_gfx936.md) 与 [three_family_bw_validation.md](../../docs/hygon_bw/three_family_bw_validation.md)）；上表 30 步数据仅保留作档位基准对照。
> - **`anima-gckpt` 手动覆盖 `CACHE_WT=0`**：脚本内 `anima-gckpt` 默认 `CACHE_WT=1`（`6.38 / 6.65 GiB`），但最新五族复测确立 **`gckpt=1` 统一设 `CACHE_WT=0`** 铁律（`4.75 / 5.31 GiB`，省 `1.63 GiB` 且零步时损失）。低显存运行 Anima 时务必显式传入 **`CACHE_WT=0 MODE=gckpt`**。另注：`anima`（`speed`）档在 `hygon_bw_env.sh` 中硬编码 `wt=1`，如需关闭须在 `source` 后单独 `export DRAGON_BW_INT8_CACHE_WT=0`。
> - **`moss-gckpt` 手动覆盖 `SITU_QUANT=1`**：脚本内 `moss-gckpt` 将 `DRAGON_BW_HIP_FUSE_SITU_QUANT` 设为 `0`，最新省显存复测表明 `situ_quant=1` 在 `gckpt`（`0.94 s / 8.41 GiB`）与 `every_other`（`0.79 s / 17.3 GiB`）下表现更优，可在 `source` 后手动 `export DRAGON_BW_HIP_FUSE_SITU_QUANT=1` 或直接调用 `train.py`。
> - **`ANIMA_EXPANDABLE_SEGMENTS=0`**：`hygon_bw_env.sh` 未显式导出该变量（`allocator.py` 已在导入 Torch 前屏蔽注入），建议在 shell 中仍显式 `export ANIMA_EXPANDABLE_SEGMENTS=0`。
> - **`every_other` / `retain_attention` 甜点档**：两脚本未内置对应 `MODE`。MOSS 的 `MODE=speed` 默认即为 `CACHE_WT=0`，可直接透传 `--selective_checkpoint every_other` 或 `--selective_checkpoint retain_attention`（配合 `--train_batch_size 2`）；Anima 的 `MODE=speed` 硬编码 `wt=1`（无法由外层 `CACHE_WT=0` 覆盖），直接透传 `--selective_checkpoint every_other` 会保留 `WT=1`，如需 `every_other + CACHE_WT=0` 请先 `source scripts/hygon_bw/hygon_bw_env.sh anima` 再覆写 `export DRAGON_BW_INT8_CACHE_WT=0` 并直接调用 `train.py`。

### 启动示例（Bash 4.3+，仓库根目录执行）

```bash
# MOSS 速度档（先加 --dry-run 可跳过路径检查仅打印命令）
DIT='<PATH_TO_MOSS_DIT>' TE='<PATH_TO_MOSS_TE>' VAE='<PATH_TO_MOSS_VAE>' \
  DATASET='<PATH_TO_MOSS_DATASET.toml>' scripts/hygon_bw/run_moss_bw_opt.sh

# MOSS 低显存档
DIT='<PATH_TO_MOSS_DIT>' TE='<PATH_TO_MOSS_TE>' VAE='<PATH_TO_MOSS_VAE>' \
  DATASET='<PATH_TO_MOSS_DATASET.toml>' MODE=gckpt scripts/hygon_bw/run_moss_bw_opt.sh

# Anima 速度档（bs=2）
DIT='<PATH_TO_ANIMA_DIT>' TE='<PATH_TO_ANIMA_TE>' VAE='<PATH_TO_ANIMA_VAE>' \
  DATASET='<PATH_TO_ANIMA_DATASET.toml>' BS=2 scripts/hygon_bw/run_anima_bw_opt.sh

# Anima 低显存档（推荐显式加 CACHE_WT=0 省 1.63 GiB）
DIT='<PATH_TO_ANIMA_DIT>' TE='<PATH_TO_ANIMA_TE>' VAE='<PATH_TO_ANIMA_VAE>' \
  DATASET='<PATH_TO_ANIMA_DATASET.toml>' BS=2 MODE=gckpt CACHE_WT=0 scripts/hygon_bw/run_anima_bw_opt.sh
```

- 两启动器均支持 `-h`、`--help`、`--dry-run` 与 `DRY_RUN=1`；默认选用仓库 `.venv/bin/python`，缺失时回退 `python3`，可用 `PY` 指定。
- 默认 `STEPS=1000`、`SAVE_EVERY=500`、`RANK=16`、`ALPHA` 跟随 rank，MOSS `LR=5e-5`，Anima `LR=1e-4`，默认输出目录 `output/hygon_bw`。
- `EXTRA_ARGS` 按空白分词，命令行直接传入的 `train.py` 参数排在最后覆盖默认值（含空格的值请直接在命令行加引号传入）。

### 环境脚本与通用护栏

- Bash 下用 `source scripts/hygon_bw/hygon_bw_env.sh moss` 应用环境、`source scripts/hygon_bw/hygon_bw_env.sh off` 回退；直接执行仅打印 `export` 语句。
- MOSS 必须保持 `--moss_triton_fusion off --dit_triton_fusion all` 与 `MOSS_TRITON_FUSION=off`，避免静默关闭 HIP `rope_v3`。
- BW3000 原生 INT8 建议 eager（`torch_compile=false`）；启动后检查日志 `mode=bw_rocblas_rowwise` 与 `fused_r16`，对照实验前清空残留 `DRAGON_JETFIRE_K128_BLOCKS` / `DRAGON_BW_INT8_SKIP`。
- `TLORA=1` 或透传 `--network_args use_timestep_mask=true` / `--method tlora` 会置 `DRAGON_BW_INT8_FUSE_LORA=0`；仅在训练 TOML 中启用时间步掩码时也请显式传 `TLORA=1`。非 `rank=16` 层自动跳过 LoRA16 融合尾声。

---

## 2. MOSS 5.08B 全量微调启动器（`run_moss_full_ft_opt.sh`）与其余四族全参入口

`run_moss_full_ft_opt.sh` 调用 [scripts/moss_image/train_full_ft.py](../../scripts/moss_image/train_full_ft.py)，内置全部 18 项安全 BF16 融合与环境开关（含 `ANIMA_EXPANDABLE_SEGMENTS=0`、`DRAGON_HIP_FA2_CUSTOMOP=1`，强制关闭 INT8 与 LoRA 融合），环境变量与 [moss_full_ft_validation.md](../../docs/hygon_bw/moss_full_ft_validation.md) 逐项一致。

| `MODE` | 对应实验 | 优化器 | 梯度重算 | 吞吐（`ga=4`, img/s） | 峰值 `alloc / res`（GiB） |
| --- | --- | --- | --- | ---: | ---: |
| `safe`（默认） | A8 | `adafactor_fp32`（FP32 主权重） | `full` | `0.580` | `45.91 / 49.66`（100 步实训峰值 `50.33 GiB`） |
| `muon-balanced` | A6 | `muon_adamw` | `every_other` | `0.535` | `38.54 / 45.10` |
| `muon-fast` | A7 | `muon_adamw` | `off` | `0.553` | `48.17 / 60.13`（4214 tok 余量紧） |

主推 `safe`（A8）：不仅整步吞吐最高且 FP32 主权重有效 ΔW RMS 为 BF16 Muon 的 `5.26×`，并已完成 100 步完整实训、`10.16 GB` 两次原子导出与 `2×5` 冷启对比验证（`20261231_moss_full_ft_a8_kayou`）。更长序列选 `muon-balanced` 或 `safe`。

```bash
# 干跑查看完整命令（跳过路径检查和缓存复制）
scripts/hygon_bw/run_moss_full_ft_opt.sh --dry-run

# 从仓库根目录启动，建议开启 STAGE_CACHE=1 消除 NFS 读取开销（每 4 样本省 ~1.37–1.53 s）
MODE=safe STAGE_CACHE=1 DIT='<PATH_TO_MOSS_DIT>' CACHE_DIR='<PATH_TO_MOSS_CACHE>' \
  VAE='<PATH_TO_MOSS_VAE>' scripts/hygon_bw/run_moss_full_ft_opt.sh
```

- 默认 `FREEZE_TEXT=1`、`STEPS=100`、`SAVE_EVERY=50`、`GRAD_ACCUM=4`、`LR=1e-5`，输出至 `output/hygon_bw_full_ft`。支持 `DATASET_CONFIG`、`SAVE_STATE=1`、`RESUME=<state-stepXXXXXXXX>`（可省略 `DIT`）、`NO_VERIFY_EXPORT=1`。
- `STAGE_CACHE=1` 暂存到 `STAGE_DIR`（默认 `/tmp/moss_full_ft_cache`），非空目录直接复用不核对来源；若同时传 `DATASET_CONFIG`，TOML 内 `cache_dir` 须匹配 `STAGE_DIR`（或省略 TOML 改传 `--vae`）。
- `full_ft_io.py` 默认导出校验仅检查 safetensors 头部与精确字节布局，避免从 NFS 全量回读约 `10 GB` 权重。
- **其余四族全量微调入口现状**：`scripts/hygon_bw/` 当前仅封装了 MOSS 全参脚本；Anima、Z-Image、Qwen Image 2.1、Krea-2 的全量微调请直接调用对应主脚本 `scripts/anima/train_full_ft.py`、`scripts/z_image/train_full_ft.py`、`scripts/qwen_image_2_1/train_full_ft.py`、`scripts/krea2/train_full_ft.py`（推荐配方与 Krea-2 `state_only` 约束见 [海光 BW3000 专项引导 §3.2](../../docs/hygon_bw/README.md) 与 [three_family_bw_validation.md](../../docs/hygon_bw/three_family_bw_validation.md)）。

---

## 3. 新三族 LoRA 启动器（`krea2_raw` / `z_image` / `qwen_image_2_1`）

三套脚本均已升级至最新 ROI-3/ROI-4 真卡最优默认参数，保留 `--dry-run`（及 `DRY_RUN=1`）和 `-h`/`--help`，并统一支持 **CLI 透传**：除 `--dry-run` / `-h` / `--help` 外的全部额外参数（支持直接附加或 `-- <extra...>`，含带空格参数）均收集到 `EXTRA_TRAIN_ARGS` 数组并原样追加到 `train.py` 末尾，按 last-flag-wins 自由覆写 `--selective_checkpoint every_other`、`--jetfire_scope`、`--dit_triton_fusion`、`--lora_target_preset`、`--max_train_steps`、`--qwen_fused_projections` 等（注：三脚本统一使用 CLI 透传，未设 `EXTRA_ARGS` 环境变量）。三者均默认保守 `MODE=bf16`、`GCKPT=1`、`CACHE_WT=0`，并显式导出 `ANIMA_EXPANDABLE_SEGMENTS=0` 与 `DRAGON_HIP_FA2_CUSTOMOP=1`。

| 脚本 | 默认参数与内置最优开关（已核实） | 可覆写环境变量与路径 | 实测最优成绩（`kayou_42` 变长桶） |
| :--- | :--- | :--- | :--- |
| **`run_qwen21_bw_opt.sh`** | • 默认 `MODE=bf16`、`STEPS=30`、`BS=1`、`GCKPT=1`、`CACHE_WT=0`、`LORA_TARGET_PRESET=attn`（对齐 ROI-4 与 `three_family_bw_validation.md` §8 / `pareto_16_64gb_gfx936.md` 口径；`three_family_bw_validation.md` §2 对比曾用 `attn_mlp`）<br>• **`MODE=int8` 与 `bf16-fuse` 默认启用 `DIT_TRITON_FUSION=norm,act,rope`**（同步设 `DRAGON_DIT_TRITON_FUSION`、`DRAGON_DIT_TRITON_HIP_WAVE64=1`、`DRAGON_HIP_WARP_TUNE=1`，保持 `DRAGON_BW_HIP_FUSE_ROPE=0` 因 Qwen 2.1 为 `interleaved=True + width=64` 不命中 `rope_v3`，且默认 `--qwen_fused_projections off` 走 eager fusion；如需 packing 可经 CLI 透传 `--qwen_fused_projections all`）<br>• `MODE=bf16` 保持 `--dit_triton_fusion off` 纯对照基线 | • `MODEL`（默认 `/tmp/models/qwen_image_2_1/Qwen-Image-2.1`）、`QWEN3_PATH`（默认 `$MODEL/text_encoder`，兼容目录或单文件）、`CACHE_DIR`（默认 `/tmp/caches/qwen_image_2_1`）、`IMAGE_DIR`、`RUN_ROOT`、`TMP_ROOT`、`RUN_NAME`<br>• `PY`（默认容器 venv，缺失依次回退 `.venv/bin/python` / `python3`）<br>• `LORA_TARGET_PRESET`（`attn|attn_mlp|all`）、`DIT_TRITON_FUSION`<br>• `QWEN21_EXTRA_PYTHONPATH`（未设置且本地存在 `/tmp/py_qwen21` 时自动前置到 `PYTHONPATH` 并去重；显式设为空串 `""` 禁用自动前置；设为自定义路径则前置该路径） | `MODE=int8 GCKPT=0`：**`0.80 s`**（`8.89 B·img/s`, `31.1/31.4 GiB`, `Copy_Elem -69.2%`）<br>`MODE=int8 GCKPT=1`：**`1.08 s`**（`9.12/9.33 GiB`） |
| **`run_krea2_bw_opt.sh`** | • 默认 `MODE=bf16`、`STEPS=50`、`BS=1`、`GCKPT=1`、`CACHE_WT=0`、`ATTN_MODE=flash`、`LR=2e-4`、`SEED=936`、`--network_alpha 8`（其余四族为 `16`）、`--lora_target_preset attn_mlp`<br>• **`MODE=int8` 默认 `JETFIRE_SCOPE=all`、`DRAGON_BW_INT8_SKIP=""`**（量化 `txtfusion` 等冻结层净省 `-310 ms/step`，支持显式覆写；`bf16`/`bf16-fuse` 恒清空）<br>• **变长桶默认 `CACHE_WT=0` 防 OOM**（`scope=all + WT=1` 在变长桶实测 OOM，仅严格 `≤1MP` 固定桶可试 `CACHE_WT=1`） | • `DIT`、`TE`、`VAE`、`CACHE_DIR`、`DATASET`、`RUN_NAME`、`RUN_ROOT`、`TMP_ROOT`、`PY`<br>• `JETFIRE_SCOPE`（`all|main_blocks|mlp`）、`DRAGON_BW_INT8_SKIP`、`CACHE_WT`、`ATTN_MODE`、`GCKPT`、`BS`、`STEPS`、`LR`、`SEED` | `MODE=int8 GCKPT=0`（`scope=all WT=0`）：**`1.40 s`**（`9.16 B·img/s`, `44.1/45.7 GiB`）<br>`GCKPT=0` 透传 `--selective_checkpoint every_other`：**`1.86 s`**（`29.3/30.4 GiB`）<br>`GCKPT=1`：**`2.41 s`**（`15.0/15.7 GiB`） |
| **`run_z_image_bw_opt.sh`** | • 默认 `MODE=bf16`、`STEPS=20`、`BS=1`、`GCKPT=1`、`CACHE_WT=0`、`ATTN_MODE=flash`、`SEED=936`、`--lora_target_preset attn_mlp`<br>• 在 `source hygon_bw_env.sh off` 后已显式回置 `ANIMA_EXPANDABLE_SEGMENTS=0` 与 `DRAGON_HIP_FA2_CUSTOMOP=1`<br>• 本仓 `attention_dispatch` 已合入 `dev` 绕开 `diffusers 0.38.0` 缺失 `_wrapped_flash_attn_backward`，直接走 `flash` / `flash_varlen` | • `MODEL_ROOT`（默认 `/tmp/models/z_image/Z-Image`）、`CACHE_DIR`（默认 `/tmp/caches/z_image`）、`IMAGE_DIR`、`RUN_NAME`、`RUNS_ROOT`、`TMP_RUNS_ROOT`、`PY`<br>• `ATTN_MODE`（`flash|torch`）、`CACHE_WT`（`0|1`）、`GCKPT`、`BS`、`STEPS`、`SEED`（确保 `--vae` 与 `cache_identity` 一致） | `MODE=int8 GCKPT=0`：**`0.71–0.72 s`**（`8.54–8.66 B·img/s`, `27.0–31.9 / 36.1–41.1 GiB`）<br>`MODE=int8 GCKPT=1 WT=0`：**`0.96 s`**（`8.89/10.2 GiB`） |

```bash
# 查看三族干跑命令（不启动训练；示例含直接透传与 -- 透传）
MODE=int8 GCKPT=0 CACHE_WT=0 bash scripts/hygon_bw/run_qwen21_bw_opt.sh --dry-run --max_train_steps 200
MODE=int8 GCKPT=0 ATTN_MODE=flash bash scripts/hygon_bw/run_z_image_bw_opt.sh --dry-run
MODE=int8 GCKPT=0 CACHE_WT=0 bash scripts/hygon_bw/run_krea2_bw_opt.sh --dry-run -- --selective_checkpoint every_other
```

---

## 4. 五族省显存优选档速查（`gckpt=1` 与 `every_other`）

基于 25 步同窗复测（`seed=936`、`rocBLAS INT8`、`attn_mode=flash`，详见 [three_family_bw_validation.md](../../docs/hygon_bw/three_family_bw_validation.md)）。**通用铁律**：`gckpt=1` 下统一设 **`CACHE_WT=0`**（`anima` 省 `1.63 GiB`、`z_image` 省 `5.0 GiB`，步时损失 `0–10 ms`）。

| 模型族 | 档位 | `BS` | 推荐关键开关 | 稳态 `s/step` | `img/s` | `B·img/s` | 峰值 `alloc / res` (GiB) | `avr_loss` |
| :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **`krea2_raw`** (`12.82B`) | 极低显存 | `1` | `--jetfire_scope all`、`WT=0`、`gckpt=1` | **`2.41 s`** | `0.415` | `5.32` | **`15.0 / 15.7`** | `0.148` |
| **`krea2_raw`** (`12.82B`) | **甜点** | `1` | `--jetfire_scope all`、`WT=0`、`--selective_checkpoint every_other` | **`1.86 s`** | `0.538` | **`6.89`** | **`29.3 / 30.4`** | `0.148` |
| **`qwen_image_2_1`** (`7.11B`) | 极低显存 | `1` | `dit_triton_fusion=norm,act,rope`、`WT=0`、`gckpt=1` | **`1.08 s`** | `0.926` | `6.58` | **`9.12 / 9.33`** | `0.353` |
| **`z_image`** (`6.15B`) | 极低显存 | `1` | `attn_mode=flash`、`WT=0`、`gckpt=1` | **`0.96 s`** | `1.042` | `6.41` | **`8.89 / 10.2`** | `0.454` |
| **`moss_image`** (`5.08B`) | 极低显存 | `1` | `luke_61`、`situ_quant=1`、`WT=0`、`gckpt=1` | **`0.94 s`** | `1.064` | `5.40` | **`7.28 / 8.41`** | `0.344` |
| **`moss_image`** (`5.08B`) | **甜点** | `1` | `luke_61`、`situ_quant=1`、`WT=0`、`--selective_checkpoint every_other` | **`0.79 s`** | `1.266` | **`6.43`** | **`15.9 / 17.3`** | `0.344` |
| **`anima`** (`2.10B`) | 极低显存 | `2` | `WT=0`、`gckpt=1` | **`0.95 s`** | **`2.105`** | `4.42` | **`4.75 / 5.31`** | `0.142` |

> 注：`selective_checkpoint` 支持边界为 `anima`（多模式）、`krea2_raw`（`off` / `every_other`）、`moss_image`（`off` / `every_other` / `retain_attention`）；`z_image` 与 `qwen_image_2_1` 仅支持 `off`。此前 `bootstrap.py` 仅对 `split_attention` 保持 `unet.train()` 导致 `every_other` 在 `krea2_raw` 被静默关闭的问题已修复（`c4fda3b5`）。
