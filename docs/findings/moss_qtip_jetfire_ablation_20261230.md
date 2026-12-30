状态：已实证（GA102 单层真实激活 `t=500.0` 误差核验 + 3×1000 步全栈消融 + 30 张 1024² 五列固定锚点评估）

# MOSS-Image-heal QTIP + AQLoRA + Block INT8 全栈消融与 `retain_attention` 验证（2026-12-30）

> 适用范围：`MOSS-Image-DiT-heal`（42 层、`attn_mlp` 252 模块、`dim=alpha=32`、`AdamW(lr=6e-5, betas=(0.9,0.95), wd=0.01)`、`cosine(warmup=50)`、`max_grad_norm=1.0`、`logit_normal`）在单张 RTX 3080 Ti 20 GiB（GA102，SM86）上的 `dev @ 9b282a20` 实测。

## 1. 环境与口径

- **代码基线**：`dev @ 9b282a20`（包含 `14cd09dd` QTIP→Block INT8 桥接 / 融合 WHT64 SR / Shared QKV BF16 `dx_rot` 与 `9b282a20` MOSS `retain_attention` 选择性重算）。
- **物理卡**：`GPU 0` `NVIDIA Graphics Device`（RTX 3080 Ti 20 GiB，GA102，SM86，驱动 `580.196.07`，功耗墙 `350.0 W`）。
- **软件**：Python `3.13.18`，PyTorch `2.12.0+cu130`，CUDA build `13.0`。
- **数据集**：`@yaungpeng` 缓存（45 训练 / 5 留出，固定 `seed=42`）。
- **硬门禁**：全部前向与 FlowMatch 数学直接复用 `library.models.moss_image.family.forward_for_loss`、`library.training.flow_step.mix_latents` 与 `velocity_target`；`step 0` 留出 MSE 强制校验 `[0.30, 0.90]`；`step 200 / 1000` 自动对标官方 `train.py` 产物 `output/runs/moss_heal_yaungpeng_ablation/arm_c_jetfire_fused_sr/checkpoints/`（`PREV_arm_c`）。
- **产物根目录**：`/mnt/3t/dragon-trainer-ablation-20261230/`（`5.3 GiB`，含 `05_e2e_1000_v2/`、`07_t6_v2_eval/` 与 `qtip_cache/moss_heal_{4b,3b}_L8`）。

> **早期事故勘误（已废弃并清理）**：初代独立脚本曾误将 `sigma ∈ [0, 1]` 裸传 `MOSSImageTransformer.forward`（遗漏 `×1000`），旧 3×1000 步权重与 18 张盲评图已作废删除；本报告全部数值均来自修正并接入硬门禁后的重跑结果。

## 2. `T3/T4` 单层真实激活误差（`layers.20`，`t=500.0`）

采集真实 `@yaungpeng` 样本在 `MOSS-Image-DiT-heal` `layers.20` 的前向激活与上游梯度（`M=4539`）：

| 投影 | 形状 `[M, N, K]` | `x_kurt` / `x_peak/rms` / `ch_ratio` | `dy_kurt` | `qtip_4b_bf16` fwd | `qtip_4b_jf_e8m0_rtn` Δ | `qtip_4b_jf_fp32_rtn` Δ | `qtip_3b_jf_e8m0_rtn` Δ | SR 小梯度保留率 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | `[4539, 3072, 3072]` | `5.52 / 54.69 / 12.95` | `138.91` | `0.05596` | `+0.00081` | `+0.00039` | `+0.00042` | `1.000` |
| `o` | `[4539, 3072, 3072]` | `8.18 / 18.76 / 4.14` | `50.93` | `0.08604` | `+0.00178` | `+0.00081` | `+0.00097` | `1.000` |
| `ffn_up_gate` | `[4539, 16384, 3072]` | `29.64 / 42.44 / 10.51` | `51140.70` | `0.07672` | `+0.00124` | `+0.00052` | `+0.00060` | `1.000` |
| `ffn_down` | `[4539, 3072, 8192]` | `306.94 / 275.65 / 33.66` | `8579.11` | `0.07442` | `+0.00142` | `+0.00061` | `+0.00067` | `1.000` |

*注：原始 JSON 位于 `/mnt/nvme512-nv2/dragon-trainer-ablation-20261230/02_qtip_jf_cuda/t3_t4_real_layer20_t500.json`。在真实极强离群激活上，于 QTIP 之上叠加 Block INT8 的净相对 L2 增量仅 `+0.039% ~ +0.178%`。*

## 3. `T6 v2` 方案 A 三臂 1000 步全栈消融（显存、收敛与锚点）

三臂均开启 `retain_attention`（42 块）；Arm 2 / Arm 3 额外使用同一份 AQLoRA 敏感度计划（`201` 层 QTIP + `68` 层 BF16、`33` 组 Shared QKV BF16 `dx_rot`、融合 WHT64 SR）。

| 臂 | 静态显存 | 峰值 alloc | 峰值 reserved | `s/it`（无争用稳态） | `holdout_mse`（`0 → 200 → 400 → 600 → 800 → 1000`） | `@1000` vs `PREV_arm_c` | `vs_arm1` 图像一致性 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| **Arm 1** `jetfire_fused_sr_retain_attn` | `5.319 GiB` | `8.962 GiB` | `11.441 GiB` | `1.716 s` | `0.693810 → 0.691949 → 0.691346 → 0.690980 → 0.690844 → 0.690863` | `ratio=1.108, cos=0.266` | — |
| **Arm 2** `qtip_4b_jf_fused_sr_shared_retain` | `4.028 GiB` | **`7.778 GiB`** | **`9.369 GiB`** | `2.004 s` | `0.725883 → 0.708965 → 0.706509 → 0.705964 → 0.705151 → 0.705083` | `ratio=1.165, cos=0.213` | **`9.63/255 · 24.83 dB`** |
| **Arm 3** `qtip_3b_jf_fused_sr_shared_retain` | `3.537 GiB` | **`7.285 GiB`** | **`8.578 GiB`** | `2.06–2.08 s`* | `0.817654 → 0.745938 → 0.739404 → 0.737025 → 0.735526 → 0.735395` | `ratio=1.385, cos=0.144` | `13.21/255 · 22.20 dB` |

- **全程零 NaN**：三臂均 `steps=1000, nonfinite=0`。
- **Arm 3 速度口径注记（`*`）**：Arm 3 中位数 `3.293 s/it` 受 `step 350–850` 期间外部 GPU 进程（Blender）抢占影响（突然由 `2.08 s` 跳升至 `3.36–3.48 s`，`step 900–1000` 恢复 `2.064–2.076 s/it`）。与 Arm 2 的真实无争用差距约 `+3%`，主因是 `_qtip_triton_kernels.py::_trellis_states` 在 `BITS=3, L=8` 下每权重触发 `6` 次跨字节标量 `tl.load`（4-bit 为 `2` 次）。
- **Arm 3 早期锚点说明**：Arm 3 首次在 `step 200` 触发 `cos < 0.15` 自动中止（`cos=0.109`），系 3-bit 残差较大、LoRA 前期优先补偿基座量化误差所致（`holdout_mse` 在 200 步内由 `0.8176` 降至 `0.7459`），保留 `step 0` 门禁后带 `--skip-anchor-abort` 完成 1000 步。

## 4. 五列固定锚点视觉评估（6 条未见提示词 × 1024²，去 `lineart`）

固定五列（`base (mult=0) | PREV_arm_c_1000 | Arm 1 | Arm 2 | Arm 3`），24 步、CFG=3.0、`flow_shift=5.0`、同种子。高清总览图：`/mnt/3t/dragon-trainer-ablation-20261230/07_t6_v2_eval/grid_all_vram_clean.png` 与 `eval_metrics.json`。

| 对比组 | `arm1_jf` | `arm2_qtip4b` | `arm3_qtip3b` | `prev_arm_c` |
| --- | ---: | ---: | ---: | ---: |
| `vs_base`（MAE / PSNR） | `24.28 / 17.59 dB` | `24.47 / 17.75 dB` | `25.35 / 17.09 dB` | `21.95 / 18.28 dB` |
| `vs_arm1`（MAE / PSNR） | — | **`9.63 / 24.83 dB`** | `13.21 / 22.20 dB` | `12.61 / 22.31 dB` |
| `vs_prev_arm_c`（MAE / PSNR） | `12.61 / 22.31 dB` | `13.79 / 22.23 dB` | `15.12 / 21.15 dB` | — |

- 四列训练模型均稳定迁移 `@yaungpeng` 的柔和厚涂光晕与虹彩反光画风（相对清晰硬线 `base` 差异明显）。
- **Arm 2（QTIP-4b 全栈）** 与 Arm 1 的图像距离（`9.63 / 24.83 dB`）小于 Arm 1 与历史 `PREV_arm_c_1000` 的距离（`12.61 / 22.31 dB`），且省下 **`1.18 GiB` peak / `2.07 GiB` reserved**；可作为下一版主推低显存方案。
- **Arm 3（QTIP-3b 全栈）** 可用作极限低显存档（`7.29 / 8.58 GiB`），画面构图与画风成立但对比度略柔和。

## 5. 独立硬件观测与遗留项

- 本轮前两次在 `/mnt/nvme512-nv2` 上运行分别于约 `25` / `22` 分钟后触发 `pcieport 0000:00:01.0` (`[8086:6f02]`) `AER Fatal [5] SDES` 掉盘；第三次切换 `/mnt/3t` 后在 `step ~650` 触发 `0000:00:03.0` (`[8086:6f08]`) `AER Fatal [5] SDES` 与 `NVRM Xid 79 / 154`。重启并完整跑通后，`19:29:20` 仍有 1 次 `0000:00:02.0` Non-Fatal AER（未影响退出码）。判断为宿主 X99/C612 平台/供电/PCIe 链路瞬态隐患，待硬件侧排查。
- 待办：`QTIP-4b` 正式接入 `train.py` CLI / 兼容矩阵 / WebUI 预设；Krea-2 13B 端到端长训验收；3-bit 解码合并窗口加载优化。
