# 海光 BW 64 GiB 单卡 MOSS-Image 5.08B 全量微调实测

状态：2026-12-31，真卡完成 `0→25` 步训练，导出权重冷启推理 `2/2` 成功。`A0..A8` 中仅 `A2` 显存不足。导出回读被中止，`25→50` 步 `--resume` 尚未验证。

## 如何选档

在 `kayou_42` 的短跑中，**默认选 A8**。它保留全层梯度检查点，微步比 A7 慢，但优化器耗时更短，整步吞吐最高。需要继续用 Muon 时，按序列长度和显存余量选 A7 或 A6。

| 档位（`MODE`） | 适用场景 | 实测吞吐 | 显存峰值 allocated / reserved |
| --- | --- | ---: | ---: |
| **`safe` · A8** | Adafactor FP32 主权重，优先考虑整步吞吐和低学习率下的有效更新 | `0.580 img/s` | `45.91 / 49.66 GiB` |
| **`muon-fast` · A7** | Muon 关闭梯度检查点，微步最快（`975.8 ms`），显存余量较紧 | `0.553 img/s` | `48.17 / 60.13 GiB` |
| **`muon-balanced` · A6** | Muon 隔层重算，给更长序列留出显存 | `0.535 img/s` | `38.54 / 45.10 GiB` |

联合序列超过本次上限 `4214 tokens` 时，建议先试 A6 或 A8。更长序列的容量和长程收敛仍需实测。下文的 25 步权重与冷启样图来自关闭可选融合的 Muon 冒烟，A7 和 A8 仅做了短跑消融。

一键入口为 [run_moss_full_ft_opt.sh](../../scripts/hygon_bw/run_moss_full_ft_opt.sh)，参数见 [scripts/hygon_bw/README.md](../../scripts/hygon_bw/README.md)。算子兼容性与 BF16 舍入风险见[静态审计](moss_full_ft_static_audit.md)。

## 硬件、模型与数据

- 单卡海光 BW（`gfx936`，80 CU，64 GiB HBM，`warp_size=64`），DTK 26.04，`torch 2.9.0+das.opt1.dtk2604`，`flash-attn 2.8.3`，`triton 3.3.0`。
- 分支 `codex/hygon-dcu-dtk-sync-dev-20261231`，提交 `b9b234da`（含 `aa165c35`）。训练入口为 [train_full_ft.py](../../scripts/moss_image/train_full_ft.py)。
- `MOSS-Image-DiT` 共 `5,082,308,608` 个参数。冻结 `text_embedder` 的 `239,154,688` 个参数后，`trainable=4,843,153,920`。冒烟时分组为 `muon=4,756,340,736`、`adamw_decay=11,010,048`、`adamw_nodecay=75,803,136`。
- 使用 `kayou_42` 离线 BF16 缓存，`cache_pairs=42`，`max_joint_tokens=4214`。

## 端到端冒烟与冷启推理

### 训练配置与第 25 步权重变化

| 配置项 | 生效值 |
| --- | --- |
| 优化器 | `muon_adamw`，`momentum_dtype=bf16`，`muon_ns_steps=5`，`lr=1e-5`，`adamw_lr=5e-6` |
| 正则与裁剪 | `weight_decay=0.01`，`max_grad_norm=1.0`，`final_qk_norm_decay=1e-3` |
| 训练 | `dtype=bf16`，`freeze_text_embedder`，`grad_accum=2`，`gradient_checkpointing=full`，`attn_mode=flash` |
| 采样 | `timestep_sampling=logit_normal`，`discrete_flow_shift=1.0`，`seed=936` |
| 融合 | 关闭全部可选融合，仅保留 `DRAGON_HIP_FA2_CUSTOMOP=1` |

25 步训练耗时 **`4m20s`**，整卡 `VRAM% = 52%`（约 `33.3 / 64 GiB`），`HCU% = 97.5%`。未出现 `NaN/Inf`，`loss` 为 `0.3746–0.6956`，裁剪前 `grad_norm` 为 `0.2766–1.9285`。

第 25 步相对初始权重的抽查结果为 `changed_count=7/7`、`zero_delta_names=[]`、`max_abs_delta=0.21875`。下表的 RMS 均取权重差值。

| 张量 | ΔW RMS | 末层增益变化元素 | 末层增益最大绝对变化 |
| --- | ---: | ---: | ---: |
| `video_embedder.weight` | `7.36e-6` | — | — |
| `final_linear_video.weight` | `8.46e-6` | — | — |
| `layers.0.proj.q.weight` | `2.82e-8` | — | — |
| `layers.21.proj.q.weight` | `9.13e-8` | — | — |
| `layers.41.proj.q.weight` | `6.80e-8` | — | — |
| `layers.41.q_norm.weight` | `0.05075` | `121/128` | `0.21875` |
| `layers.41.k_norm.weight` | `0.05325` | `121/128` | `0.1875` |

### 权重导出与冷启

旧版 [full_ft_io.py](../../library/models/moss_image/full_ft_io.py) 在写盘前已由 `collect_moss_export_state_dict` 逐张量检查 `isfinite`。写盘后 `verify=True` 又通过 mmap 回读全部 `10.16 GB`，NFS 读取速度仅约 `3.1 MB/s`，预计超过 40 分钟。现场先为已完整写盘的 `.tmp` 建立硬链接，再中止回读并核验文件头。

保留的 `kayou_moss_full_muon_step25.safetensors` 含 `463` 个键，共 `10,164,664,560` 字节，元数据格式为 `moss_full_ft_v1`。回读阻塞发生在保存续训状态之前，**未完成 `25→50` 步 `--resume`**。

用 [inference.py](../../inference.py) 分别冷启加载该文件，固定 `CFG=3.0`、`flow_shift=5.0`、`24 steps`、`1024×1024`、`seed=42`、`euler`、`attn_mode=torch`。两次均 `rc=0`，目视清晰、无明显伪影。末三列与各自的基模图比较，仅反映图像差异，无法据此判定质量提升。

| 提示词 | mean | std | clip_hi_pct | finite | MAE vs base | PSNR vs base | corr vs base |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `p1_neutral` | `162.16` | `42.88` | `0.85%` | `true` | `48.65` | `12.15 dB` | `0.2878` |
| `p2_dark` | `47.72` | `46.91` | `0.0%` | `true` | `34.42` | `14.16 dB` | `0.4953` |

## A0..A8 全量消融

消融脚本复用 `train_full_ft.py` 的缓存、前后向和更新逻辑，固定 `seed=936`，跳过约 10 GB 的权重导出。`gckpt` 表示梯度检查点策略，`ga` 表示 `grad_accum`。A0..A5 计划各跑 5 步（`ga=2`），A6..A8 各跑 4 步（`ga=4`）。

计时跳过首步预热，分别取设备事件耗时的中位数。`micro_ms` 计单个样本的前后向，`opt_ms` 计一次 `_update`，`step_ms` 还包括逐微步读取缓存，`img/s = ga × 1000 / step_ms`。显存为 PyTorch 训练循环的 allocated / reserved 峰值，A2 取 OOM 时读数。两列 RMS 分别为 `layers.21.proj.q.weight` 和 `layers.41.q_norm.weight` 在各组结束时相对初值的变化。

| Arm | Optimizer | `gckpt` | `ga` | Fusion | `micro_ms` | `opt_ms` | `step_ms` | `img/s` | `alloc / res` (GiB) | `proj.q[21]` rms | `q_norm[41]` rms | 状态 |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `A0_base_full_off` | `muon_adamw` | `full` | 2 | off | `1796.8` | `1965.6` | `6171.2` | `0.324` | `30.16 / 32.99` | `2.03e-8` | `0.01184` | OK |
| `A1_every_other_off` | `muon_adamw` | `every_other` | 2 | off | `1579.5` | `1974.1` | `5919.4` | `0.338` | `53.26 / 63.38` | `2.03e-8` | `0.01184` | OK |
| `A2_nogckpt_off` | `muon_adamw` | `off` | 2 | off | — | — | — | — | `60.86 / 63.37` | — | — | OOM |
| `A3_full_situ_v4` | `muon_adamw` | `full` | 2 | `SiTU v4` | `1626.5` | `1961.4` | `5848.2` | `0.342` | `29.81 / 33.21` | `2.04e-8` | `0.01184` | OK |
| `A4_full_norm_act_rope_res` | `muon_adamw` | `full` | 2 | full safe | `1198.9` | `1965.5` | `5266.4` | `0.380` | `29.36 / 32.02` | `2.01e-8` | `0.01184` | OK |
| `A5_adafactor_fp32_full` | `adafactor_fp32` | `full` | 2 | off | `1820.6` | `536.2` | `5042.1` | `0.397` | `45.91 / 49.36` | `1.01e-7` | `0.01145` | OK |
| `A6_best_combo_ga4` | `muon_adamw` | `every_other` | 4 | full safe | `1016.6` | `1965.5` | `7471.6` | `0.535` | `38.54 / 45.10` | `1.71e-8` | `0.01182` | OK |
| `A7_fused_nogckpt_muon_ga4` | `muon_adamw` | `off` | 4 | full safe | `975.8` | `1963.1` | `7232.5` | `0.553` | `48.17 / 60.13` | `1.64e-8` | `0.01182` | OK |
| `A8_fused_full_adafactor_ga4` | `adafactor_fp32` | `full` | 4 | full safe | `1206.7` | `533.0` | `6892.8` | `0.580` | `45.91 / 49.66` | `8.64e-8` | `0.00687` | OK |

所有完成的组均为 `changed_count=7`、`zero_delta_names=[]`。保留六位小数时，`rms_q_norm_41` 在 A0、A1、A3、A4 为 `0.011840`，A5 为 `0.011451`，A6、A7 为 `0.011820`，A8 为 `0.006871`。A2 没有有效的更新统计。

### 融合配置

A4、A6、A7、A8 的 `full safe` 配置完全一致。所有 INT8、LoRA、pack 和 quant 开关均为 `off` 或 `0`。

```text
DRAGON_DIT_TRITON_FUSION=norm,act,rope
MOSS_TRITON_FUSION=off
DRAGON_MOSS_HIP_TRITON_FUSION=1
DRAGON_BW_HIP_FUSE_SITU=1
DRAGON_BW_HIP_SITU_VARIANT=v4
DRAGON_BW_HIP_FUSE_RESIDUAL=1
DRAGON_BW_HIP_FUSE_ROPE=1
DRAGON_BW_HIP_ROPE_VARIANT=v3
DRAGON_HIP_FA2_CUSTOMOP=1
DRAGON_HIP_WARP_TUNE=1
DRAGON_DIT_TRITON_HIP_WAVE64=1
ANIMA_EXPANDABLE_SEGMENTS=0
```

### 吞吐、显存与有效更新

- **A8 整步吞吐最高**，达到 A0 的 **1.79×**（`0.580 / 0.324`）。同为 `ga=4`，A7 的 Muon NS-5 更新耗时是 A8 的 **3.68×**（`1963.1 / 533.0`），足以抵消 A8 的微步耗时劣势。
- **A8 的 Q 投影更新更大**。按 JSONL 未舍入值计算，采用 FP32 主权重的 A8 在 `proj.q[21]` 上的 ΔW RMS 为相同融合配置下 A7（BF16 Muon）的 **5.26×**（表中为 `8.64e-8` 与 `1.64e-8`）。关闭融合时 A5 对 A0 也约为 **5.0×**（`1.01e-7 / 2.03e-8`）。同时更换了优化器，无法单独量化主权重精度的贡献。
- **A7 的微步最快**，相对 A0 加速 **1.84×**（`1796.8 / 975.8`）。同样关闭梯度检查点，未融合的 A2 出现 OOM，启用全套安全融合的 A7 可容纳所需激活。两组 `ga` 不同，结论限于上述组合。若扩大到 `ga≥8`，有望进一步摊薄每次约 `1.96 s` 的 Muon NS-5 开销，尚未实测。

## I/O 瓶颈与待验证项

- **NFS 读取占用整步时间**。脚本在微步计时前逐样本从 NFS 读取离线 sidecar。在 `ga=4` 下，`step_ms − (ga × micro_ms + opt_ms)` 约为每 4 个样本 `1.37–1.53 s`（每样本约 `350–380 ms`）。中位数之差只能估算开销。可用 `run_moss_full_ft_opt.sh` 的 `STAGE_CACHE=1` 将 `kayou_42` 暂存至本地 NVMe 的 `/tmp`，再对照测量 `step_ms` 降幅。
- **导出校验修复后需补跑续训**。`full_ft_io.py` 已将默认 `verify=True` 限定为 safetensors 头部与精确字节布局校验，避免回读约 10 GB 张量数据（需要全量回读检查有限性时显式指定 `readback_finite=True`）。仍需在 BW 上重新保存续训状态，补跑 `25→50` 步 `--resume`。
- **低学习率下可试验随机舍入（SR）**。在 `lr=1e-5` 下对比 `MuonAdamW` 启用 SR 写回前后的有效更新和长程收敛。

## 证据位置

日志、运行脚本、消融 JSONL 与冷启评测图已备份至本地 `/mnt/ssd/hygon_bw_backups/20261231_moss_ft_and_anima_logs/`。

- `moss_full_ft_smoke_b9b234da/` 下的 `logs/muon_0_25.log` 记录训练与权重差值，`INFER_STATUS.txt` 和 `eval_infer/stats.json` 记录冷启退出码和图像指标。
- `moss_full_ft_ablate_b9b234da/` 下的 `ablate_moss_full_ft.py` 定义计时窗口，`results.jsonl` 已包含 `results_a7_a8.jsonl` 中的 A7、A8，统计时只计一次。
- 约 `9.5 GiB` 的 `kayou_moss_full_muon_step25.safetensors` 仍在远端持久化盘，未自动拉回。
