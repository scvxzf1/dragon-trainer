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
