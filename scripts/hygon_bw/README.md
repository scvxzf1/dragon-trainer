# 海光 BW 一键训练

适用于 gfx936、64 GiB、DTK 26.04。下表摘自 `3974d257` 的 [Wave 1–4 真卡记录](../../docs/hygon_bw/native_int8_gfx936.md)，窗口为 30 步。MOSS 批量为 1，Anima 批量为 2。显存两列数值依次为 allocated / reserved 峰值。

| Profile | 启动器 / MODE | 权重转置缓存 | SiTU 量化融合 | s/step | s/it 或吞吐 | 显存 GiB | avr_loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `moss` | MOSS / `speed`（默认） | 关 | 开 | 0.72 | 1.01 s/it | 25.1 / 26.7 | 0.354 |
| `moss-wt` | MOSS / `wt` | 开 | 开 | 0.72 | 1.01 s/it | 29.5 / 31.1 | 0.354 |
| `moss-gckpt` | MOSS / `gckpt` | 关 | 关 | 0.95–0.96 | 1.16 s/it | 7.29 / 8.13 | 0.354 |
| `anima` | Anima / `speed`（默认） | 开 | 关 | 0.72 | 2.78 img/s | 27.8 / 28.1 | 0.0931 |
| `anima-gckpt` | Anima / `gckpt` | 默认开 | 关 | 0.95 | 1.18 s/it | 6.38 / 6.65 | 0.0931 |
| `off` | 仅环境回退 | 关 | 关 | — | — | — | — |

日常优先选 `speed`，显存紧张选 `gckpt` 启用梯度重算。`moss-wt` 的预转置微基准节省 6.7 ms/42 层，额外占用 4.4 GiB。`anima-gckpt` 可用 `CACHE_WT=0` 关闭缓存。

## 三个启动示例

启动器使用 Bash 4.3 或更新版本。以下示例从仓库根目录执行。先按对应模型族完成预处理，提供匹配的 latent 和文本缓存。将占位符替换为真实路径，`DATASET` 指向数据集 TOML 或 JSON。先加 `--dry-run` 可以跳过路径检查，只查看档位和命令。

```bash
# MOSS 速度档
DIT='<PATH_TO_MOSS_DIT>' TE='<PATH_TO_MOSS_TE>' VAE='<PATH_TO_MOSS_VAE>' \
  DATASET='<PATH_TO_MOSS_DATASET.toml>' scripts/hygon_bw/run_moss_bw_opt.sh

# MOSS 低显存档
DIT='<PATH_TO_MOSS_DIT>' TE='<PATH_TO_MOSS_TE>' VAE='<PATH_TO_MOSS_VAE>' \
  DATASET='<PATH_TO_MOSS_DATASET.toml>' MODE=gckpt scripts/hygon_bw/run_moss_bw_opt.sh

# Anima 速度档
DIT='<PATH_TO_ANIMA_DIT>' TE='<PATH_TO_ANIMA_TE>' VAE='<PATH_TO_ANIMA_VAE>' \
  DATASET='<PATH_TO_ANIMA_DATASET.toml>' BS=2 scripts/hygon_bw/run_anima_bw_opt.sh
```

- 两个启动器都支持 `-h`、`--help` 和 `DRY_RUN=1`。默认用仓库的 `.venv/bin/python`，缺失时用 `python3`，可用 `PY` 指定。自填相对路径按调用目录解析。
- 默认 `STEPS=1000`、`SAVE_EVERY=500`、`RANK=16`、`ALPHA` 跟随 rank，MOSS 的 `LR=5e-5`，Anima 的 `LR=1e-4`。默认 `OUT_DIR` 为仓库下的 `output/hygon_bw`，`OUT_NAME` 为档位名。重复实验请指定独立输出名。
- `EXTRA_ARGS` 按空白分词。直接传入的 `train.py` 参数保留原分组并排在最后，可覆盖默认值，如 `--max_train_steps 30`。含空格的值请直接通过命令行传入并加引号。

## 环境与边界

- Bash 下用 `source scripts/hygon_bw/hygon_bw_env.sh moss` 应用环境，用 `source scripts/hygon_bw/hygon_bw_env.sh off` 回退。直接执行脚本仅打印 `export` 语句。档位按位置参数、`DRAGON_BW_PROFILE`、`moss` 的顺序选择。启动器独立按 `MODE` 选档，环境脚本本身不添加训练参数。
- MOSS 保持 `--moss_triton_fusion off --dit_triton_fusion all`，并将旧变量 `MOSS_TRITON_FUSION` 置为 `off`，避免覆盖 RoPE v3。BW INT8 建议 eager。CLI 的 `--torch_compile` 只能开启编译，启动器默认省略。另传训练 TOML 或 `--method` 时请确认最终 `torch_compile=false`。
- 真机启动后检查日志中的 `mode=bw_rocblas_rowwise` 和 `fused_r16`。如有实验遗留的 `DRAGON_JETFIRE_K128_BLOCKS` 或 `DRAGON_BW_INT8_SKIP`，请在对照前清空。
- `TLORA=1` 或透传 `--network_args use_timestep_mask=true` 会关闭 `DRAGON_BW_INT8_FUSE_LORA`。`TLORA=1` 只控制融合，不启用 T-LoRA。仅在训练 TOML 中配置掩码时也要指定 `TLORA=1`。MOSS 兼容检查仍限制时间步掩码。实际 rank 非 16 的层自动跳过 LoRA16 融合尾声。
- 30 步数据仅反映短跑表现，长程收敛、出图质量和验证采样仍待验收。

## MOSS 5.08B 全量微调（`run_moss_full_ft_opt.sh`）

单卡启动器直接调用 `scripts/moss_image/train_full_ft.py`，独立设置 BF16 融合环境，关闭 INT8 和 LoRA 融合。请准备未量化的 DiT、配对的 MOSS latent 与 BF16 文本缓存。下表为 [海光 BW 全量微调实测](../../docs/hygon_bw/moss_full_ft_validation.md)，批量为 1，梯度累积 4 次。

| MODE | 实验 | 优化器 | 梯度重算 | 吞吐（img/s） | 峰值 allocated / reserved（GiB） |
| --- | --- | --- | --- | ---: | ---: |
| `safe`（默认） | A8 | Adafactor，FP32 主权重 | 全部 | 0.580 | 45.91 / 49.66 |
| `muon-balanced` | A6 | Muon + AdamW | 隔层 | 0.535 | 38.54 / 45.10 |
| `muon-fast` | A7 | Muon + AdamW | 关闭 | 0.553 | 48.17 / 60.13 |

推荐 `safe`，A8 的 FP32 主权重有效更新量为 BF16 Muon 的 5.26 倍。显存紧张时选 `muon-balanced`。`muon-fast` 实测每微步 975.8 ms，4214 tokens 时已预留 60.13/64 GiB，更长序列建议切回 `muon-balanced` 或 `safe`。

```bash
# 只打印命令，跳过路径检查和复制
scripts/hygon_bw/run_moss_full_ft_opt.sh --dry-run

# 从仓库根目录启动，VAE 用于核对缓存身份
MODE=safe DIT='<PATH_TO_MOSS_DIT>' CACHE_DIR='<PATH_TO_MOSS_CACHE>' \
  VAE='<PATH_TO_MOSS_VAE>' scripts/hygon_bw/run_moss_full_ft_opt.sh
```

- 也可用 `DATASET_CONFIG` 指向匹配缓存的 TOML。默认 `FREEZE_TEXT=1` 冻结文本嵌入层，`STEPS=100`、`SAVE_EVERY=50`，输出到 `output/hygon_bw_full_ft`。需要续训时先用 `SAVE_STATE=1` 保存状态，之后可用 `RESUME` 指向 `state-stepXXXXXXXX` 目录并省略 `DIT`。保持缓存路径和训练参数一致，`STEPS` 填目标总步数。
- 远端 NFS 逐微步读取缓存每 4 个样本额外耗时约 1.37–1.53 秒。可用 `STAGE_CACHE=1` 暂存到本地 `STAGE_DIR`（默认 `/tmp/moss_full_ft_cache`）。目录不存在或为空时优先用 `rsync -a`，缺少 rsync 时用 `cp -a`。非空目录直接复用，不核对来源。请按数据集指定独立目录，刷新时换新目录或手动清理。
- **暂存与 TOML** 同用时，训练入口按最终的 `--cache_dir` 匹配唯一子集。若 TOML 写死原 `cache_dir`，请在临时副本中改为暂存路径、关闭 `STAGE_CACHE`，或仅提供 `--vae` 并省略 TOML。
- `full_ft_io.py` 默认导出校验只检查 safetensors 头部与精确字节布局，避免从 NFS 全量回读约 10 GB 权重。需要落盘后 payload 有限性复查时调用 `readback_finite=True`；`NO_VERIFY_EXPORT=1` 可显式跳过校验。

## 新三族 LoRA 启动器（`krea2_raw` / `z_image` / `qwen_image_2_1`）

三套脚本与 `MOSS` / `Anima` 同样支持 `--dry-run`、`-h`/`--help` 与 `MODE=bf16|bf16-fuse|int8`。最新实测参数与收益见 [three_family_bw_validation.md §6–§7](../../docs/hygon_bw/three_family_bw_validation.md) 与 [gfx936_dev_manual.md](../../docs/hygon_bw/gfx936_dev_manual.md)。

| 模型族 | 启动脚本 | 最新推荐配置 | 稳态 `s/step` | `B·img/s` | 峰值 `alloc / res` (GiB) | 关键注意 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **`qwen_image_2_1`** (`7.11B`) | `run_qwen21_bw_opt.sh` | `MODE=int8`、`GCKPT=0`、`CACHE_WT=0`、`dit_triton_fusion=norm,act,rope`、`DRAGON_BW_HIP_FUSE_ROPE=1` | **`0.80 s`** | **`8.89`** | **`31.1 / 31.4`** | 依赖 `/tmp/py_qwen21`（`diffusers 0.41.0.dev0`）；`--qwen3` 须与 `cache_identity` 一致（传根目录） |
| **`z_image`** (`6.15B`) | `run_z_image_bw_opt.sh` | `MODE=int8`、`ATTN_MODE=flash`、`GCKPT=0`、`CACHE_WT=0`（或 `1`） | **`0.71–0.72 s`** | **`8.54–8.66`** | `27.0–31.9 / 36.1–41.1` | 已在 `codex/bw-roi3-opt` 绕开 `diffusers 0.38.0` 缺失 `_wrapped_flash_attn_backward`；`--vae` 须与 `cache_identity` 一致 |
| **`krea2_raw`** (`12.82B`) | `run_krea2_bw_opt.sh` | `MODE=int8`、`GCKPT=0`、`CACHE_WT=0`、**`--jetfire_scope all`** | **`1.40 s`** *(极限 `WT=1`: `1.36 s`)* | **`9.16`** | **`44.1 / 45.7`** | `scope=all` 多量化 39 个冻结层（含 `txtfusion`），省 `-310 ms` 且 `loss` 不变；`WT=1` 升至 `57.6 GiB` |

```bash
# 查看三族干跑命令（不启动训练）
MODE=int8 GCKPT=0 CACHE_WT=0 bash scripts/hygon_bw/run_qwen21_bw_opt.sh --dry-run
MODE=int8 GCKPT=0 ATTN_MODE=flash bash scripts/hygon_bw/run_z_image_bw_opt.sh --dry-run
MODE=int8 GCKPT=0 CACHE_WT=1 bash scripts/hygon_bw/run_krea2_bw_opt.sh --dry-run
```

> 提醒：如 `run_qwen21_bw_opt.sh` 内部仍默认传 `dit_triton_fusion=pack`，可改传 `norm,act,rope` 获取 `-230 ms` 与 `-8.5 GiB` 收益（`gckpt=1` 下 `-340 ms`、`1.31×`）。

## 五族省显存优选档（`gckpt=1` 与 `every_other`）

基于 25 步同窗复测（`seed=936`、`rocBLAS INT8`、`attn_mode=flash`），明细与 `krea2_raw` `every_other` 修复验证见 [three_family_bw_validation.md §8](../../docs/hygon_bw/three_family_bw_validation.md)。**通用铁律**：`gckpt=1` 下统一设 **`CACHE_WT=0`**（`anima` 省 `1.63 GiB`、`z_image` 省 `5.0 GiB`，步时损失 `0–10 ms`）。

| 模型族 | 档位 | `BS` | 推荐关键开关 | 稳态 `s/step` | `img/s` | `B·img/s` | 峰值 `alloc / res` (GiB) | `avr_loss` |
| :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **`krea2_raw`** (`12.82B`) | 极低显存 | `1` | `--jetfire_scope all`、`WT=0`、`gckpt=1` | **`2.41 s`** | `0.415` | `5.32` | **`15.0 / 15.7`** | `0.148` |
| **`krea2_raw`** (`12.82B`) | **甜点** *(修复后)* | `1` | `--jetfire_scope all`、`WT=0`、`--selective_checkpoint every_other` | **`1.86 s`** | `0.538` | **`6.89`** | **`29.3 / 30.4`** | `0.148` |
| **`qwen_image_2_1`** (`7.11B`) | 极低显存 | `1` | `dit_triton_fusion=norm,act,rope`、`WT=0`、`gckpt=1` | **`1.08 s`** | `0.926` | `6.58` | **`9.12 / 9.33`** | `0.353` |
| **`z_image`** (`6.15B`) | 极低显存 | `1` | `attn_mode=flash`、`WT=0`、`gckpt=1` | **`0.96 s`** | `1.042` | `6.41` | **`8.89 / 10.2`** | `0.454` |
| **`moss_image`** (`5.08B`) | 极低显存 | `1` | `luke_61`、`situ_quant=1`、`WT=0`、`gckpt=1` | **`0.94 s`** | `1.064` | `5.40` | **`7.28 / 8.41`** | `0.344` |
| **`moss_image`** (`5.08B`) | **甜点** | `1` | `luke_61`、`situ_quant=1`、`WT=0`、`--selective_checkpoint every_other` | **`0.79 s`** | `1.266` | **`6.43`** | **`15.9 / 17.3`** | `0.344` |
| **`anima`** (`2.10B`) | 极低显存 | `2` | `WT=0`、`gckpt=1` | **`0.95 s`** | **`2.105`** | `4.42` | **`4.75 / 5.31`** | `0.142` |

> 注：`selective_checkpoint` 支持边界为 `anima`（多模式）、`krea2_raw`（`off` / `every_other`）、`moss_image`（`off` / `every_other` / `retain_attention`）；`z_image` 与 `qwen_image_2_1` 仅支持 `off`。此前 `bootstrap.py:989-993` 仅对 `split_attention` 保持 `unet.train()`，导致 `krea2_raw` 等 `every_other` 被 `unet.eval()` 静默关闭；已修复并放宽为 `selective_mode != "off"`。
