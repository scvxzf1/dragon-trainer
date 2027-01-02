# 海光 BW3000（gfx936）64 GiB 单卡 MOSS-Image 5.08B 全量微调实测

> 状态：已完成（2026-12-31，完成 Muon `0→25` 步冒烟、`A0..A8` 消融，以及 `A8` 100 步真机闭环、两次 `10.16 GB` 原子导出与 `2×5` 冷启出图评测；MOSS Full-FT `--resume` 仍待补测）
> 导航：返回 [海光 BW3000 专项引导](README.md) · 相关专题：[pareto_16_64gb_gfx936.md](pareto_16_64gb_gfx936.md)（五族 `16–64 GiB` FFT Pareto） · [three_family_bw_validation.md](three_family_bw_validation.md)（其余四族 FFT 与 `--resume` 验收）

## 如何选档

在 `kayou_42` 的消融与 100 步实训中，**默认选 A8（`MODE=safe`）**。它保留全层梯度检查点，微步比 A7 慢，但优化器耗时更短，整步吞吐最高，且已完成 100 步真机训练、两次原子导出与 `2×5` 冷启评测。需要继续用 Muon 时，按序列长度和显存余量选 A7 或 A6。

| 档位（`MODE`） | 适用场景 | 实测吞吐 | 显存峰值 allocated / reserved |
| --- | --- | ---: | ---: |
| **`safe` · A8** | Adafactor FP32 主权重，优先考虑整步吞吐和低学习率下的有效更新（**已完成 100 步真机闭环**） | `0.580 img/s` | `45.91 / 49.66 GiB`（100 步实训 `50.33 GiB`） |
| **`muon-fast` · A7** | Muon 关闭梯度检查点，微步最快（`975.8 ms`），显存余量较紧 | `0.553 img/s` | `48.17 / 60.13 GiB` |
| **`muon-balanced` · A6** | Muon 隔层重算，给更长序列留出显存 | `0.535 img/s` | `38.54 / 45.10 GiB` |

联合序列超过本次上限 `4214 tokens` 时，建议先试 A6 或 A8；超过 100 步的长程收敛与更长序列容量仍需实测。A7 仅做了短跑消融；A8 与早期 Muon 25 步冒烟均已完成权重导出与冷启评测（分见下文）。

一键入口为 [run_moss_full_ft_opt.sh](../../scripts/hygon_bw/run_moss_full_ft_opt.sh)，参数见 [scripts/hygon_bw/README.md](../../scripts/hygon_bw/README.md)。算子兼容性与 BF16 舍入风险见归档[静态审计](../../_archive/docs/hygon_bw/moss_full_ft_static_audit.md)；五族 `16–64 GiB` FFT 选型见 [pareto_16_64gb_gfx936.md](pareto_16_64gb_gfx936.md)，其余四族 FFT 与 `--resume` 闭环见 [three_family_bw_validation.md](three_family_bw_validation.md)。

## 硬件、模型与数据

- 单卡海光 BW3000（设备名 BW / `gfx936`，80 CU，64 GiB HBM，`warp_size=64`），DTK 26.04，`torch 2.9.0+das.opt1.dtk2604`，`flash-attn 2.8.3`（部分重拉容器模块 `__version__` 报 `2.6.1`），`triton 3.3.0`。
- 代码基线：25 步冒烟与 `A0..A8` 消融基于 `b9b234da`（含 `aa165c35`）；A8 100 步真机闭环基于 `3e977571`（含 `full_ft_io.py` 导出校验修复）。训练入口为 [train_full_ft.py](../../scripts/moss_image/train_full_ft.py)。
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

## A8 100 步实训闭环与 `2×5` 冷启评测（`20261231_moss_full_ft_a8_kayou`）

在修复 [full_ft_io.py](../../library/models/moss_image/full_ft_io.py) 默认导出校验（头部 + 精确字节布局校验，跳过 10 GB NFS 全量回读）后，通过 [run_moss_full_ft_opt.sh](../../scripts/hygon_bw/run_moss_full_ft_opt.sh)（`MODE=safe`、`STAGE_CACHE=1`，提交 `3e977571`）在 `kayou_42`（暂存本地 `/tmp`）上完成了 **100 步完整真机闭环**与 **`2×5` 冷启评测**：

- **训练配置**：`adafactor_fp32`、`gradient_checkpointing=full`、`ga=4`（有效批大小 4）、`steps=100`、`save_every=50`、`save_state=false`、`lr=1e-5`、`weight_decay=0.01`、`max_grad_norm=1.0`、`final_qk_norm_decay=1e-3`、`seed=936`、18 项安全融合全开（INT8/LoRA/量化/pack 全关）。
- **实训与导出实测**：
  - **总耗时**：**`wall=1581s`（`26m21s`）**（含 `step 50` 与 `step 100` 两次 `9.5 GiB` 原子落盘）；
  - **显存与硬件稳定性**：峰值 VRAM **`51541 MiB`（`50.33 / 63.98 GiB`）**，活跃采样均 HCU **`88.8%`**，零 `NaN/Inf`、零显存泄漏；
  - **Loss 与梯度收敛**：分段均值 **`0.5565`（steps 1–20）→ `0.5664`（21–50）→ `0.5404`（51–80）→ `0.5450`（81–100）**，`grad_norm` 均值 `0.6210 → 0.5091`；
  - **权重有效更新（`changed_count=7/7`）**：`@100` 时 `q_norm[41]` `128/128`（`rms=0.17233`, `max=0.59375`）、`k_norm[41]` `128/128`（`rms=0.18379`, `max=0.625`）、`proj.q[0/21/41]` `rms=9.32e-7 / 1.10e-6 / 4.28e-6`、`video_embedder` `4.87e-6`、`final_linear_video` `2.45e-6`；
  - **两次原子导出零卡死**：`step 50` 与 `step 100` 均完整落盘 **`10,164,664,568 B`**（`463` 键，`moss_full_ft_v1` metadata，零 `.tmp` 残留），彻底验证旧版 NFS 10 GB 回读 `>40 min` 阻塞问题已消除。
- **`2×5` Base vs A8（step 100）冷启评测**（`1024×1024`、`24 steps`、`CFG=3.0`、`flow_shift=5.0`、`euler`、`attn_mode=torch`、`bf16`、`seed=42`，总耗时 **`718s`**，10 图全清无过曝/无崩坏/`finite=true`）：

| Prompt | Base `mean / std` | Base `clip_hi` | A8 `mean / std` | A8 `clip_hi` | `MAE` | `PSNR` | `corr` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p1_neutral` | `164.10 / 43.25` | `2.46%` | `163.79 / 38.85` | **`0.21%`** | `9.04` | **`24.66 dB`** | **`0.9397`** |
| `p2_dark` | `46.47 / 42.54` | `0.01%` | `56.45 / 52.18` | `0.00%` | `17.25` | `19.11 dB` | `0.8635` |
| `p3_sunlit` | `203.25 / 33.03` | `0.71%` | `197.56 / 33.06` | `0.43%` | `11.20` | `23.87 dB` | `0.8926` |
| `p4_indoor` | `103.36 / 55.00` | `0.09%` | `106.28 / 60.52` | `0.43%` | `28.56` | `16.01 dB` | `0.7614` |
| `p5_cyber` | `112.57 / 73.78` | `1.34%` | `111.92 / 74.52` | `1.39%` | `15.81` | `19.95 dB` | **`0.9402`** |

## I/O 瓶颈与待验证项

- **NFS 读取占用与本地暂存验证**：在 `A0..A8` 消融中直接从 NFS 读取 sidecar 时，`ga=4` 下 `step_ms − (ga × micro_ms + opt_ms)` 约为每 4 个样本 `1.37–1.53 s`（每样本约 `350–380 ms`）。后续 100 步实训已启用 `run_moss_full_ft_opt.sh` 的 `STAGE_CACHE=1` 将 `kayou_42` 暂存本地 `/tmp` 并跑通 `wall=1581s` 闭环；日常在 NFS 容器下全量微调默认建议开启 `STAGE_CACHE=1`。
- **MOSS Full-FT `--resume` 仍待补测**：`full_ft_io.py` 默认 `verify=True`（头部与精确字节布局校验，需全量回读有限性时显式设 `readback_finite=True`）已在上述 100 步实训的两次 `10,164,664,568 B` 原子导出中真机闭环；但该次实训配置了 `save_state=false`，因此 **MOSS Full-FT 自身的 `--resume` 续训闭环仍待补测**（其余四族 FFT 的 `--resume` 与冷启出图已全部通过，见 [three_family_bw_validation.md](three_family_bw_validation.md) §3；五族 `16–64 GiB` FFT 选型见 [pareto_16_64gb_gfx936.md](pareto_16_64gb_gfx936.md) §3）。
- **低学习率下可试验随机舍入（SR）**：在 `lr=1e-5` 下对比 `MuonAdamW` 启用 SR 写回前后的有效更新和长程收敛。

## 证据位置（逻辑 Run ID）

轻量日志、运行脚本、消融 JSONL 与冷启评测图（不含约 `9.5 GiB` 单份远端全参权重）按以下逻辑 Run ID 归档：

- `20261231_moss_full_ft_a8_kayou`：`SUMMARY.md`、`STATUS.txt`、`EVAL_STATUS.txt`、`logs/train_a8_100.log` 与 `eval_2x5/` 10 图冷启评测产物。
- `20261231_moss_ft_and_anima_logs`：`moss_full_ft_smoke_b9b234da/`（`logs/muon_0_25.log`、`INFER_STATUS.txt`、`eval_infer/stats.json`）与 `moss_full_ft_ablate_b9b234da/`（`ablate_moss_full_ft.py`、`results.jsonl`，已合并 `results_a7_a8.jsonl` 的 A7/A8 仅计一次）。
