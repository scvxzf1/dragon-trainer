# 海光 BW3000（gfx936）五模型族 `16–64 GiB`（8 GiB 步进）LoRA 与全量微调 Pareto 总表

> 状态：已完成真卡全量采集（`161` 个唯一实测点：`LoRA 81` + `FFT 80`；含 `113` 条有效运行、`39` 条 OOM 边界、`7` 条 cgroup/显存预检拒绝、`2` 条修复前 `retain_attention` 失败对照）；配套 Wave 3 理论拟合与精度对照（`52` 臂）已完成，见 [wave3_theory_gfx936.md](wave3_theory_gfx936.md)
> 导航：返回 [海光 BW3000 专项引导](README.md) · 相关专题：[wave3_theory_gfx936.md](wave3_theory_gfx936.md) · [gfx936_dev_manual.md](gfx936_dev_manual.md) · [three_family_bw_validation.md](three_family_bw_validation.md) · [moss_full_ft_validation.md](moss_full_ft_validation.md) · [scripts/hygon_bw/README.md](../../scripts/hygon_bw/README.md)

测试硬件：单卡海光 **BW3000（设备名 BW / `gfx936` / 80 CU / 64 GiB HBM / DTK 26.04 / `torch 2.9.0+das.opt1.dtk2604` / `flash-attn 2.6.1` / `triton 3.3.0` / 容器 cgroup v2 硬上限 `59.0 GiB`）**。
代码基线：`c4fda3b5`（含 Bug #1 `selective_checkpoint` `unet.train()` 修复）与 `5e7b4a81`（含 Bug #2 `moss_image retain_attention` `flash_attn 2.6.1` 兼容修复）。

---

## 1. 实验口径与数据来源声明

- **显存档位**：`16 / 24 / 32 / 40 / 48 / 56 / 64 GiB`（8 GiB 颗粒度）。
- **止血规则**：仅保留 `blocks_to_swap <= 50% × total_blocks` 的配置（上限：`anima` `≤14`、`moss_image` `≤21`、`z_image` `≤15`、`qwen_image_2_1` `≤16`、`krea2_raw` `≤14`）；本轮所有有效 LoRA 臂均为 **`swap=0` + `rocBLAS INT8`**，避免跨回 BF16 swap 降速。
- **固定桶缓存**：`1MP` = `1024×1024`（`1.05 MP`），`1.5MP` = `1216×1216`（`1.48 MP`），16 张/桶，`bucket_no_upscale=true`。**注意**：TE sidecar 软链复用原缓存，仅对缓存 latent 做双线性缩放至目标桶尺寸，**严格用于吞吐、显存与激活缩放基准测试，不代表画质或收敛结论**。
- **步数窗口**：LoRA `12` 步（取稳态 `recent_s_per_step` 与全日志样本分布 `median/mean/std/p10/p90/CV%`）；FFT `5` 步（非侵入式包装器跳过 10–26 GB 落盘写，同步抓取每步耗时、稳态/峰值显存与参数组；剔除 step 1 warmup 取中位数）。
- **轻资产归档（逻辑 Run ID，零权重，共 `4.9 MB`）**：
  - `20270101_pareto_lora`
  - `20270101_pareto_lora_anima`
  - `20270101_moss_retain_fa261_fix`
  - `20270101_pareto_fft`
  - 合并富字段总表：`20270101_pareto_merged`（`all_pareto_rich.jsonl`）
- **复核说明**：4 条 `z_image` FFT 记录（`1MP` 的 `adafactor_fp32` / `bf16_adamw_sr` / `muon_adamw` 与 `1.5MP` 的 `muon_adamw`，均 `full`）已完成全部 `5/5` 训练步且 `finite=True`、指标与曲线完整；其原始 `rc=1` 仅因包装器 `_noop_save` 返回 `None` 导致循环外 `_finish` 报 `TypeError`，合并表中已标注 `note` 并纳入有效曲线。

---

## 2. `LoRA` 最优吞吐调优表（`rocBLAS INT8`, `res_gib <= tier`）

### 2.1 `1MP`（`1024×1024`）

| 模型族（总块 / swap 上限） | ≤16G | ≤24G | ≤32G | ≤40G | ≤48G | ≤56G | ≤64G |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anima` (`28` / `≤14`) | `2.53 img/s`<br>`bs=2 every_other`<br>`14.9G` | `2.53 img/s`<br>`bs=2 every_other`<br>`14.9G` | `2.94 img/s`<br>`bs=2 off WT1`<br>`27.4G` | `2.94 img/s`<br>`bs=2 off WT1`<br>`27.4G` | `2.94 img/s`<br>`bs=2 off WT1`<br>`27.4G` | `2.94 img/s`<br>`bs=2 off WT1`<br>`27.4G` | `2.94 img/s`<br>`bs=2 off WT1`<br>`27.4G` |
| `moss_image` (`42` / `≤21`) | `1.13 img/s`<br>`bs=2 retain_attention`<br>`11.5G` | `1.27 img/s`<br>`bs=1 every_other`<br>`16.9G` | `1.47 img/s`<br>`bs=1 off`<br>`26.9G` | `1.47 img/s`<br>`bs=1 off`<br>`26.9G` | `1.47 img/s`<br>`bs=1 off`<br>`26.9G` | `1.49 img/s`<br>`bs=2 off`<br>`52.6G` | `1.49 img/s`<br>`bs=2 off`<br>`52.6G` |
| `z_image` (`30` / `≤15`) | `1.17 img/s`<br>`bs=2 full`<br>`12.3G` | `1.17 img/s`<br>`bs=2 full`<br>`12.3G` | `1.43 img/s`<br>`bs=1 off`<br>`27.9G` | `1.45 img/s`<br>`bs=1 off WT1`<br>`32.9G` | `1.56 img/s`<br>`bs=2 off`<br>`47.7G` | `1.57 img/s`<br>`bs=2 off WT1`<br>`52.7G` | `1.57 img/s`<br>`bs=2 off WT1`<br>`52.7G` |
| `qwen_image_2_1` (`32` / `≤16`) | `1.01 img/s`<br>`bs=4 full`<br>`15.9G` | `1.01 img/s`<br>`bs=4 full`<br>`15.9G` | `1.27 img/s`<br>`bs=1 off`<br>`31.2G` | `1.27 img/s`<br>`bs=1 off`<br>`31.2G` | `1.27 img/s`<br>`bs=1 off`<br>`31.2G` | `1.34 img/s`<br>`bs=2 off`<br>`54.7G` | `1.34 img/s`<br>`bs=2 off`<br>`54.7G` |
| `krea2_raw` (`28` / `≤14`) | `0.42 img/s`<br>`bs=1 full`<br>`15.7G` | `0.50 img/s`<br>`bs=4 full`<br>`22.4G` | `0.52 img/s`<br>`bs=1 every_other`<br>`29.2G` | `0.52 img/s`<br>`bs=1 every_other`<br>`29.2G` | `0.72 img/s`<br>`bs=1 off`<br>`43.5G` | `0.75 img/s`<br>`bs=1 off WT1`<br>`55.5G` | `0.75 img/s`<br>`bs=1 off WT1`<br>`55.5G` |

### 2.2 `1.5MP`（`1216×1216`）

| 模型族（总块 / swap 上限） | ≤16G | ≤24G | ≤32G | ≤40G | ≤48G | ≤56G | ≤64G |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anima` (`28` / `≤14`) | `1.47 img/s`<br>`bs=1 every_other`<br>`11.3G` | `1.70 img/s`<br>`bs=1 off WT1`<br>`20.7G` | `1.70 img/s`<br>`bs=1 off WT1`<br>`20.7G` | `1.89 img/s`<br>`bs=2 off WT1`<br>`36.8G` | `1.89 img/s`<br>`bs=2 off WT1`<br>`36.8G` | `1.89 img/s`<br>`bs=2 off WT1`<br>`36.8G` | `1.89 img/s`<br>`bs=2 off WT1`<br>`36.8G` |
| `moss_image` (`42` / `≤21`) | `0.57 img/s`<br>`bs=1 full`<br>`9.0G` | `0.81 img/s`<br>`bs=1 every_other`<br>`21.1G` | `0.81 img/s`<br>`bs=1 every_other`<br>`21.1G` | `0.94 img/s`<br>`bs=1 off`<br>`35.1G` | `0.94 img/s`<br>`bs=1 off`<br>`35.1G` | `0.94 img/s`<br>`bs=1 off`<br>`35.1G` | `0.94 img/s`<br>`bs=1 off`<br>`35.1G` |
| `z_image` (`30` / `≤15`) | `0.76 img/s`<br>`bs=2 full`<br>`13.0G` | `0.76 img/s`<br>`bs=4 full`<br>`21.5G` | `0.76 img/s`<br>`bs=4 full`<br>`21.5G` | `0.94 img/s`<br>`bs=1 off`<br>`35.9G` | `0.95 img/s`<br>`bs=1 off WT1`<br>`40.9G` | `0.95 img/s`<br>`bs=1 off WT1`<br>`40.9G` | `0.95 img/s`<br>`bs=1 off WT1`<br>`40.9G` |
| `qwen_image_2_1` (`32` / `≤16`) | `0.64 img/s`<br>`bs=2 full`<br>`13.3G` | `0.65 img/s`<br>`bs=4 full`<br>`19.5G` | `0.65 img/s`<br>`bs=4 full`<br>`19.5G` | `0.65 img/s`<br>`bs=4 full`<br>`19.5G` | `0.83 img/s`<br>`bs=1 off`<br>`40.5G` | `0.83 img/s`<br>`bs=1 off`<br>`40.5G` | `0.83 img/s`<br>`bs=1 off`<br>`40.5G` |
| `krea2_raw` (`28` / `≤14`) | — | `0.33 img/s`<br>`bs=2 full`<br>`19.5G` | `0.33 img/s`<br>`bs=2 full`<br>`19.5G` | `0.36 img/s`<br>`bs=1 every_other`<br>`35.7G` | `0.36 img/s`<br>`bs=1 every_other`<br>`35.7G` | `0.47 img/s`<br>`bs=1 off`<br>`55.9G` | `0.47 img/s`<br>`bs=1 off`<br>`55.9G` |

---

## 3. 全量微调（`FFT`）最优吞吐调优表（BF16 稠密，`bs=1`）

### 3.1 `1MP`（`1024×1024`）

| 模型族 | ≤16G | ≤24G | ≤32G | ≤40G | ≤48G | ≤56G | ≤64G |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anima` (`2.10B`) | — | `0.425 img/s`<br>`adafactor_fp32 full`<br>`20.6G` | `0.425 img/s`<br>`adafactor_fp32 full`<br>`20.6G` | `0.532 img/s`<br>`bf16_adamw_sr every_other`<br>`38.3G` | `0.532 img/s`<br>`bf16_adamw_sr every_other`<br>`38.3G` | `0.532 img/s`<br>`bf16_adamw_sr every_other`<br>`38.3G` | `0.579 img/s`<br>`adafactor_fp32 off`<br>`60.7G` |
| `moss_image` (`5.08B`) | — | — | `0.302 img/s`<br>`muon_adamw full`<br>`29.6G` | `0.418 img/s`<br>`bf16_adamw_sr full`<br>`39.0G` | `0.515 img/s`<br>`muon_adamw every_other ga=4`<br>`44.7G` | `0.521 img/s`<br>`adafactor_fp32 full ga=4`<br>`48.3G` | `0.522 img/s`<br>`adafactor_fp32 off`<br>`61.7G` |
| `z_image` (`6.15B`) | — | — | — | — | `0.177 img/s`<br>`muon_adamw full`<br>`47.3G` | `0.250 img/s`<br>`bf16_adamw_sr full`<br>`55.3G` | `0.279 img/s`<br>`adafactor_fp32 full`<br>`61.0G` |
| `qwen_image_2_1` (`7.11B`) | — | — | — | — | — | `0.138 img/s`<br>`muon_adamw full`<br>`51.1G` | `0.194 img/s`<br>`bf16_adamw_sr full`<br>`62.4G` |
| `krea2_raw` (`12.82B`) | — | — | — | — | — | — | `0.068 img/s`<br>`muon_adamw every_other state_only`<br>`63.4G` |

### 3.2 `1.5MP`（`1216×1216`）

| 模型族 | ≤16G | ≤24G | ≤32G | ≤40G | ≤48G | ≤56G | ≤64G |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anima` (`2.10B`) | — | `0.231 img/s`<br>`muon_adamw full`<br>`20.3G` | `0.264 img/s`<br>`bf16_adamw_sr full`<br>`24.3G` | `0.264 img/s`<br>`bf16_adamw_sr full`<br>`24.3G` | `0.264 img/s`<br>`bf16_adamw_sr full`<br>`24.3G` | `0.276 img/s`<br>`muon_adamw every_other`<br>`54.2G` | `0.294 img/s`<br>`adafactor_fp32 every_other`<br>`59.5G` |
| `moss_image` (`5.08B`) | — | — | `0.240 img/s`<br>`muon_adamw full`<br>`31.4G` | `0.240 img/s`<br>`muon_adamw full`<br>`31.4G` | `0.302 img/s`<br>`adafactor_fp32 full`<br>`47.7G` | `0.388 img/s`<br>`adafactor_fp32 every_other`<br>`53.9G` | `0.388 img/s`<br>`adafactor_fp32 every_other`<br>`53.9G` |
| `z_image` (`6.15B`) | — | — | — | — | — | — | `0.117 img/s`<br>`muon_adamw full`<br>`58.0G` |
| `qwen_image_2_1` (`7.11B`) | — | — | — | — | — | — | `0.091 img/s`<br>`muon_adamw full`<br>`62.0G` |
| `krea2_raw` (`12.82B`) | — | — | — | — | — | `0.056 img/s`<br>`muon_adamw full state_only`<br>`55.0G` | `0.063 img/s`<br>`muon_adamw every_other state_only`<br>`63.3G` |

> `krea2_raw` 预检拒绝边界（`59.0 GiB` cgroup 硬上限）：`bf16_adamw_sr state_only` 需 `train=47.76 / export=71.64 GiB`；`bf16_adamw_sr none` 需 `device_min=95.52 GiB`。因此单卡 `59 GiB` cgroup 下仅 `muon_adamw + state_only` 可跑。

---

## 4. 理论建模汇总（动态激活斜率与算力利用率）

下表从 `all_pareto_rich.jsonl` 汇总 `1MP` 下每图动态激活增量（`(peak_alloc - post_step_alloc) / bs`）及相对 **BF16 `320 TF/s` 基准**的估算 MFU 区间（注意：INT8 `rocBLAS` 屋顶约 `600 TOPS`，故 LoRA 实际 INT8 算力利用率约为下表数值的一半左右）。

| 模式 | 模型族 | `1MP` 最优吞吐 | `1.5MP` 最优吞吐 | `act`（`full` / `off`） | 相对 BF16 `320 TF/s` 估算 MFU |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `LoRA` | `anima` | `2.94 img/s (27.4G)` | `1.89 img/s (36.8G)` | `1.04` / `11.46 GiB/img` (`11.0×`) | `44.2–57.9%` |
| `LoRA` | `moss_image` | `1.49 img/s (52.6G)` | `0.94 img/s (35.1G)` | `1.73` / `19.44 GiB/img` (`11.2×`) | `26.7–68.5%` |
| `LoRA` | `z_image` | `1.57 img/s (52.7G)` | `0.95 img/s (40.9G)` | `1.78` / `19.26 GiB/img` (`10.8×`) | `67.8–84.4%` |
| `LoRA` | `qwen_image_2_1` | `1.34 img/s (54.7G)` | `0.83 img/s (40.5G)` | `2.04` / `23.49 GiB/img` (`11.5×`) | `72.3–81.2%` |
| `LoRA` | `krea2_raw` | `0.75 img/s (55.5G)` | `0.47 img/s (55.9G)` | `2.23` / `29.65 GiB/img` (`13.3×`) | `58.6–78.0%` |
| `FFT` | `anima` | `0.58 img/s (60.7G)` | `0.29 img/s (59.5G)` | `7.79` / `48.02 GiB/img` | `8.3–12.0%` |
| `FFT` | `moss_image` | `0.52 img/s (61.7G)` | `0.39 img/s (53.9G)` | `14.07` / `21.16 GiB/img` | `13.8–32.5%` |
| `FFT` | `z_image` | `0.28 img/s (61.0G)` | `0.12 img/s (58.0G)` | `20.55 GiB/img` / — | `12.4–20.1%` |
| `FFT` | `qwen_image_2_1` | `0.19 img/s (62.4G)` | `0.09 img/s (62.0G)` | `21.65 GiB/img` / — | `10.7–15.6%` |
| `FFT` | `krea2_raw` | `0.07 img/s (63.4G)` | `0.06 img/s (63.3G)` | `25.02 GiB/img` / — | `8.3–11.4%` |

---

## 5. 关键工程发现与后续方向

1. **选择性重算两项真机修复收益显著**：
   - Bug #1（`bootstrap.py`, `c4fda3b5`）：解锁 `anima` `bs=2 every_other`（`2.532 img/s @ 14.9G`，较 `full` `+14%`）与 `krea2_raw` `bs=1 every_other`（`0.524 img/s @ 29.2G`）。
   - Bug #2（`moss_image/retain_attention.py`, `5e7b4a81`）：适配 `flash_attn 2.6.1` 后 `bs=1` `2/2` 全绿（`loss` 精确一致），同时揭示 `bs=2 retain_attention`（`1.13 img/s @ 11.5G`）反超 `bs=2 full`（`0.707 img/s`）**`+59.8%`**，而 `bs=1` 反而慢于 `full`（`1.72` vs `1.42 s`）。
2. **LoRA 全族 `off` 相对 `full` 激活膨胀规律高度一致**：五族在 `1MP` 下普遍位于 **`10.8×–13.3×`**，可直接作为单卡显存容量估算系数。
3. **FFT `anima` / `krea2_raw` 仍有巨大优化空间**：`moss_image` FFT 接入 BF16 融合后估算 MFU 最高达 **`32.5%`**，而 `anima` FFT 仅 `8.3–12.0%`（主要受 `torch` SDPA 与 `ga=1` 每步优化器开销拖累；`moss` 实测 `ga=4` 可从 `0.302–0.418` 拉升至 `0.515–0.521 img/s`）。
4. **配套 Wave 3 理论拟合与精度对照（已完成）**：`512²..1536²` 分辨率/token 缩放回归（动态激活线性拟合 `R²_M=1.0000`）、LoRA `rank={8,16,32,64}` 融合低谷实测（`r=16` 独占 `v4_lds16`）及五族同种子 `BF16 vs INT8` 精度对照（含 `anima int8` 首步 CPU/CUDA RNG 分叉定位）已全部完成并收口于 [wave3_theory_gfx936.md](wave3_theory_gfx936.md)。
