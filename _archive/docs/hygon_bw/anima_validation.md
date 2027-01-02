# Anima 模型族在海光 BW 上的全链路验收报告

> 状态：已归档（由 [three_family_bw_validation.md](../../../docs/hygon_bw/three_family_bw_validation.md)、[native_int8_gfx936.md](../../../docs/hygon_bw/native_int8_gfx936.md) 与 [pareto_16_64gb_gfx936.md](../../../docs/hygon_bw/pareto_16_64gb_gfx936.md) 吸收取代）。原记录状态：首轮 S1 / S2 / S3、GPU 剖析、`suite_v2`、Phase 2 集成 A/B、远端 `223 passed` 回归、千步真实训练与双种子出图验收均已完成。

测试硬件：海光 **BW**（`gfx936:sramecc+:xnack-` / 64 GiB / 80 CU / `warp_size=64` / DTK 26.04 / `torch 2.9.0+das.opt1.dtk2604` / `flash-attn 2.8.3` / `triton 3.3.0`）。

§1–4 保留首轮验收记录。[§5 的 suite_v2](#5-suite_v2-实测) 单独编号，其中 Stage 1 测 FA2，Stage 2/3 比较整模步时与吞吐。

## 1. Stage 1：合成全路径深测（零下载）

- **`LLMAdapter`（`use_llm_adapter=True`, varlen FA2）**：前反向有限；BF16 vs FP32 余弦相似度 `pred=0.99997`、`grad_x=0.99350`、`grad_qwen=0.99904`。
- **方法矩阵**（4L, `dim=1024`, FA2, BF16）：`lora` / `loha` / `lokr`（PyTorch 回退）/ `full_ft`（80.2M params）全通过。
- **优化器矩阵**：`AdamW(fused=True)`、`Adafactor`、`Lion`、`Prodigy` 全通过。
- **20 步 BF16 稳定性**：`finite=True`，loss `2.2201 → 1.2689`，`grad_norm` `[0.244, 0.961]`。
- **单测**：`pytest tests/test_device_backend_hip.py` 本地与远端均 **7 passed**。

### 满血 28L Anima 1MP（`dim=2048`, 196 LoRA, `4096 tok`, BF16）吞吐与显存扫描

| 模式 | `attn_mode` | `grad_ckpt` | `bs` | 耗时 (`ms/step`) | 吞吐 (`img/s`) | 峰值显存 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| eager | `torch` | True | 1 | 1992.4 | 0.50 | 25.84 GiB |
| eager | `flash` | True | 1 | 936.4 | 1.07 | 9.57 GiB |
| eager | `flash` | False | 1 | 671.0 | 1.49 | 35.63 GiB |
| eager | `flash` | True | 2 | 1620.0 | 1.23 | 21.46 GiB |
| eager | `flash` | True | 4 | 3128.6 | 1.28 | 19.46 GiB |
| eager | `flash` | False | 2 | 1232.7 | 1.62 | 56.29 GiB |
| **`compile_blocks`** | **`flash`** | **True** | **1** | **616.8** | **1.62** | **8.47 GiB** |

关键结论：
- FA2 相比 `torch`（MATH）：提速 **2.13×**，省显存 **16.3 GiB**；
- `compile_blocks`（首次编译 `61.2s`）相比 eager：提速 **1.52×**，峰值显存再降 `1.1 GiB`。

## 2. Stage 2：真实 `train.py` 端到端与 `--resume` 验收

使用符合 `inspect_anima_checkpoint` 真实几何的 28L split 权重（692 keys / 3.66 GiB，含 `llm_adapter.*` 与 `pos_embedder.seq=(256,)`）及原生 `1008×1024`（`latents_128x126` / `4032 tok`）合成缓存：

- **Run 1（step 0 → 4，`--save_state`）**：`status="completed"`，`mixed_precision="bf16"`，`attempted=4 / effective=4 / skipped=0`，`recent_s_per_step=0.70s`，`max_memory_allocated=5.15 GiB`、`reserved=5.33 GiB`；产物 44M / 840 keys，`ss_optimizer=torch.optim.adamw.AdamW(fused=True)`。
- **Run 2（`--resume` step 4 → 6）**：`status="completed"`，`inherited_global_step=4`，`total_global_step=6`，`recent_s_per_step=0.72s`，`max_memory_allocated=5.15 GiB`；续训产物 `ss_steps=6`、`ss_epoch=2`。

## 3. Stage 3：真实权重 + 二次元 tag 数据集 + `inference.py` 出图验收

- **权重**：`anima-base-v1.0.safetensors` + `qwen_3_06b_base.safetensors` + `qwen_image_vae.safetensors`（ModelScope ~72–79 MiB/s）。
- **数据**：`lforya/lora-datasets` (`shiratama/`) 抽取 24 对完整配对图+tag，经 `CONSTANT_TOKEN_BUCKETS` 分为 `4032`（1 张）与 `4200`（23 张）双桶。
- **Preprocess**：
  - `resize_images`：`3s`（`7.21 it/s`）
  - `Qwen Image VAE`（BF16）：`12s`（`1.92 img/s`）
  - `Qwen3-0.6B + Anima LLM Adapter`（BF16）：`~1.08s/张`，24 张全部缓存成功。
- **60 步真实 LoRA 训练**（`torch_compile` + `compile_dynamic_seq` + `FA2` + `AdamW(fused=True)` + `gradient_checkpointing`）：
  - 稳态速度：**`recent_s_per_step = 0.60s`（`1.67 img/s`）**
  - 峰值显存：**`5.20 GiB`**（`reserved = 5.44 GiB`）
  - 总耗时（含首次 28L Inductor 编译 + 3 epoch）：`1m 46s`
  - Loss：`0.0998 → 0.0922`
- **`inference.py` 出图验收**（`1200×800`, 20 步, `cfg=4.5`, `seed=42`, `FA2`, `BF16`）：
  - 采样速度：**`3.43 it/s`**（20 步仅 `5s`）
  - 像素统计：Base `mean=230.6 std=28.8` / LoRA `mean=232.6 std=27.2`，`mean_abs_diff=12.06`（`max_diff=244`）
  - 目视结果：两图均无花图、无噪点、无偏色；仅 60 步已明显向 `shiratama` 画风（圆润脸型、半眯眼神、柔和高光、纤细线稿）偏移。

## 4. GPU 利用率与 Kineto 剖析（真实权重 + `800×1344` / `4200 tok`）

采集环境：`anima-base-v1.0.safetensors` + 真实缓存样本 `anime_000_0800x1344_anima.npz`（`4200 tok`）+ `compile_blocks`（`dynamic_seq=True`, `triton 3.3.0`）+ `FA2` + `AdamW(fused=True)`。Perfetto trace 存于远端 `/root/private_data/dragon-dtk/profiles/`（`compiled_gckpt_bs1.json` 51M、`compiled_nogckpt_bs1.json` 37M、`compiled_nogckpt_bs2.json` 37M）。

| 配置 | 稳态 (`ms/step`) | 吞吐 (`img/s`) | 峰值显存 (alloc / reserved) | `hy-smi` HCU% (avg / max) | Kineto GPU Active% | Idle/Bubble | Launches/step | 温度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `compiled_gckpt_bs1` | 605.9 | 1.65 | 8.81 / 9.01 GiB (15%) | 89.2% / 100.0% | **87.4%** | **12.6%** | 6,712 | 70.1°C |
| `compiled_nogckpt_bs1` | 466.3 | 2.14 | 27.35 / 27.98 GiB (45%) | 87.4% / 100.0% | **95.8%** | **4.2%** | 5,256 | 70.2°C |
| **`compiled_nogckpt_bs2`** | **824.7** | **2.43** | **32.03 / 34.14 GiB (54%)** | 87.0% / 100.0% | **`99.8%`** | **`0.2%`** | 5,199 | 71.6°C |

### 算子家族耗时分布（3 步 Kineto 总 kernel 时间）

| 类别 | `gckpt=True, bs=1` (1796.0 ms) | `gckpt=False, bs=1` (1401.4 ms) | `gckpt=False, bs=2` (2457.4 ms) |
| --- | ---: | ---: | ---: |
| **GEMM (`hipBLAS/Tensile` `_BW_`)** | 40.7% | 38.8% | **40.5%** |
| **FlashAttention2** | 31.3% | 33.5% | **36.3%** |
| **Inductor/Triton fused** | 25.5% | 24.4% | **21.0%** |
| Copy / Layout / Elem | 2.3% | 3.0% | 2.0% |
| Optimizer (`AdamW(fused=True)`) | 0.2% | 0.2% | 0.1% |
| Norm / Act / RoPE / Memcpy | <0.1% | <0.1% | <0.1% |

### 核心结论与优化抓手

> **口径补充（2026-12-30）** · 下列建议限于首轮三个配置。GPU Active 衡量设备活跃时间，单凭该值无法判定算力饱和。显存受限时可参考 §5 的全量与仅 MLP 重算对照。

1. **BW 算力吃满，默认建议关 `grad_ckpt`**：`gckpt=True, bs=1` 因重算与调度多出 ~1,450 launches/step，空泡率 `12.6%`；在 64 GiB 显存上改用 `grad_ckpt=False, bs=2`（峰值仅 `32.03 GiB` / `54%`），**GPU 活跃度飙至 `99.8%`（空泡 `0.2%`），吞吐提升 `+47%`（`1.65 → 2.43 img/s`）**。
2. **Tensile 已针对 BW 专属调优**：GEMM 内核为 `Cijk_*_MT256x256x16_*_BW_*` 大 tile，整体占 `~40%`，符合预期。
3. **两个主要继续优化点**：
   - **FlashAttention2 占比 `36.3%`**：其中单个 `flash_bwd_dk_dv_trans_16x64_prefetch` 独占 `18.7%`（`flash_bwd_dq` `9.7%`、`flash_fwd` `7.1%`），且 `flash_attn_2_cuda.fwd` 触发 Inductor graph break。
   - **Inductor/Triton fused 占比 `21.0%–25.5%`**：偏高（重点是 `triton_red_fused__to_copy_mul_sum_1` 与 `triton_poi_fused_add_gelu_gelu_backward_view_4` 等），值得后续排查 `64-wide wavefront` 归约与多余 cast 开销。
4. **Optimizer 无瓶颈**：`AdamW(fused=True)` 仅占 `0.1%–0.2%`。

## 5. suite_v2 实测

本节转引海光 BW 上 `suite_v2` 已核验的阶段汇总。**端到端 16 / 16 完成，0 失败**（A0–A6、B1–B7、C1–C2）。汇总未列预热步数、统计窗口与重复间波动，以下差异仅描述本轮观测。

### Stage 0 Dynamo 审计

| 静态配置 | graphs | breaks | ops | Triton 文件数 |
| --- | ---: | ---: | ---: | ---: |
| `base_static` | 10 | 9 | 127 | 66 |
| `customop_static` | 1 | 0 | 137 | 38 |

基线 9 处断图均来自 `flash_attn_2_cuda.fwd`。用 `custom_op` 封装 FA2 后，静态审计捕获单图，`out/dq/dk/dv` 对原版 FA2（stock）逐项位级误差均为 `0.0`。

### Stage 1 FA2 微基准

`bs=1`、16 heads、`D=128`，除标明 FP16 的对照外均为 BF16。BF16 对 FP32 参考的 `out/dq/dk/dv` 余弦相似度均为 `0.999997`。

| 用例 | 耗时 (ms) | TF/s |
| --- | ---: | ---: |
| `self_b1_4032_blhd` | 4.272 | 109.1 |
| `self_b1_4200_blhd` | 4.641 | 109.0 |
| `self_b1_4224_blhd` | 4.527 | 113.0 |
| `self_b1_4200_bhsd` | 4.519 | 111.9 |
| `cross_b1_4200x512_blhd` | 0.946 | 65.2 |
| `self_b1_4200_fp16_blhd` | 4.729 | — |

以 4200 token 的 BF16 BLHD 自注意力为基准，4224 多 24 token，耗时反降约 **2.5%**。同长度下 BF16 略快于 FP16。BHSD 单算子用时更短，计入往返 transpose 后升至 **4.881 ms**，慢于 BLHD。

### Stage 2/3 端到端对照

28 层 Anima，真实权重，196 个 LoRA 模块，`4200 tok`。A、B 组使用 `gckpt=True`，C 组仅对 MLP 做 checkpoint。Active 为 GPU 活跃时间占比，Triton 为 Triton 内核耗时占比，first 单列首步耗时。表中 `—` 表示汇总未提供该值。

| 实验臂 | ms/step | img/s | 显存 (GiB，alloc / reserved) | Active | Triton | Launches/step | first (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A0_base_gckpt_bs1` | 620.1 | 1.61 | 8.79 / 8.98 | 87.36% | 23.94% | 6557 | — |
| `A1_customop_gckpt_bs1` | 606.9 | 1.65 | 8.78 / 8.98 | **93.28%** | 23.63% | 6501 | — |
| `A2_base_static_gckpt_bs1` | 613.2 | — | — | 83.49% | 21.43% | — | 43.9 |
| `A3_customop_static_gckpt_bs1` | 635.1 | — | — | 93.63% | 21.16% | — | 44.6 |
| `A4_base_gckpt_bs2` | 1043.0 | 1.92 | 9.74 / 9.94 | 99.83% | — | — | — |
| `A5_customop_gckpt_bs2` | 1045.4 | 1.91 | 9.71 / 9.84 | 99.71% | — | — | 80.0 |
| `A6_customop_bhsd_gckpt_bs1` | 630.3 | — | — | — | — | 6949 | — |
| `B1_persistent_red_off` | 621.6 | — | — | — | 26.65% | — | — |
| `B2_persistent_red_on` | 601.0 | 1.66 | — | 94.48% | — | — | — |
| `B3_rmsnorm_bf16` | 602.7 | 1.66 | — | — | — | — | — |
| `B4_gelu_tanh` | 599.2 | 1.67 | — | — | 23.17% | — | — |
| `B5_rmsnorm_bf16_gelu_tanh` | 598.3 | 1.67 | — | — | 23.13% | — | — |
| `B6_combo_gckpt_bs2` | 1039.1 | 1.93 | — | 99.71% | 20.64% | — | — |
| `B7_max_autotune_pt_gckpt_bs1` | **586.3** | **1.71** | 8.78 / 8.96 | 90.78% | **21.06%** | — | 83.0 |
| `C1_mlp_ckpt_customop_bs1` | **496.4** | **2.01** | 15.58 / 16.21 | 98.0% | 21.84% | 5381 | — |
| `C2_mlp_ckpt_customop_bs2` | **873.2** | **2.29** | 23.40 / 23.87 | **99.67%** | **18.51%** | 5327 | — |

- **消除断图后的收益随配置变化**。A1 相比 A0 的 Active 提高 5.92 个百分点，步时缩短约 2.1%。A3 比 A2 慢，单步抖动待排查。A5 与 A4 步时接近。A6 独立转置比 A1 每步多 448 次启动，整步也更慢。
- **全量重算且 `bs=1` 时，B7 步时最短**。相比 A0，步时缩短约 **5.5%**，Triton 占比下降 **2.9 个百分点**，首步耗时 **83.0 s**。B2 比 B1 快，本轮支持保留 `persistent_reductions=True`。
- **仅重算 MLP 的两组配置以更多显存换取更高吞吐**。按 `吞吐 = bs × 1000 / 步时(ms)` 计算，C1、C2 相对 A0 分别提升约 **25%**、**42%**。C2 还将批量从 1 提到 2。与同为 `bs=2` 的 A4 比，C2 吞吐提升约 **19%**（`1043.0 / 873.2 − 1`）。相对各自同批量的基线，C1、C2 都改变了 FA2 封装和重算范围。

### Stage 4 Wavefront-64 微基准

| 算子 | 形状 | BW 实测 |
| --- | --- | --- |
| Reduction | `4200×2048` | PyTorch BF16 `0.0368 ms`，FP32 累加 `0.1277 ms`。Triton `num_warps=1` 为 `0.1855 ms`，`num_warps=8/16` 为 `0.429–0.763 ms` |
| GELU | `4200×8192` | PyTorch exact `0.291 ms`，tanh `0.2636 ms`，耗时缩短约 `9.4%` |
| RMSNorm | `67200×128` | 已测配置中 `num_warps=1` 最快，`0.2274 ms` |
| Cast | `(1,4200,16,128)` | BF16 → FP32 `0.0778 ms`（`663.5 GB/s`），FP32 → BF16 `0.0417 ms`（`1237.3 GB/s`） |

该形状下，单 wavefront 归约快于多 wavefront 的 Triton 对照，仍慢于表中两种 PyTorch 实现。

## 6. Phase 2 集成 A/B（Wave 1 合入后真卡复测）

数据源于本地备份盘 `benchmarks/phase2_ab/case_P2_*.json`（28L 真实权重、`4200 tok`、Kineto 统计）：

| 实验臂 | `bs` | 中位数 (ms) | 均值 (ms) | 吞吐 (中位数 img/s) | 首次 (s) | 显存 (GiB, alloc/res) | Active | Launches/step | 原始步时列表 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `P2_anima_customop_off` | 1 | 627.27 | 627.62 | 1.594 | 74.2 | 8.79 / 8.98 | 85.5% | 6557 | `[627.28, 626.02, 627.26, 627.31, 627.26, 630.57]` |
| **`P2_anima_customop_on`** | **1** | **596.00** | 659.33 | **1.678** | **53.6** | 8.81 / 8.95 | **99.6%** | **6305** | `[595.62, 975.81*, 595.87, 595.77, 596.12, 596.80]` |
| `P2_anima_bs2_customop_on` | 2 | 1042.88 | 1042.77 | 1.918 | 57.0 | 9.75 / 9.95 | 99.87% | 6251 | `[1042.05, 1042.08, 1042.71, 1043.04, 1043.20, 1043.53]` |
| **`P2_anima_mlpckpt_bs2_customop_on`** | **2** | **867.74** | 890.37 | **2.305** | 56.5 | **24.30 / 24.80** | **99.87%** | **5103** | `[867.18, 1004.53*, 867.62, 866.96, 867.85, 868.06]` |

注：带 `*` 为单步尖峰；`customop_on` 相对 `customop_off` 中位数缩短 **5.0%**、Active 提升 **+14.1 pp**、首次编译从 `74.2s` 降至 `53.6s`、启动次数减 `252`。`mlpckpt+bs=2` 相对 `customop_off` 吞吐提升 **+44.6%**，启动次数减 `1454`。

## 7. 远端真卡回归测试（Wave 1 + Wave 3）

在海光 BW 128 核环境执行 `ANIMA_TEST_GPU=1 DRAGON_HIP_FA2_CUSTOMOP=1 pytest`（6 套测试：`test_device_backend_hip`、`test_flash_attn_hip_compat`、`test_ops_wavefront_hip`、`test_moss_hip_compat`、`test_allocator_hip`、`test_rocm_five_family_contracts`）：

- **结果**：**`223 passed, 0 failed, 0 skipped in 57.10s`**（零新增失败）。

## 8. Phase 3：1000 步真实训练 + `--resume` + 双种子出图验收

- **数据集与缓存**：`shiratama_92_1000`（91 对完整二次元图+tag），`resize` `18s`、Anima VAE `54s`、Anima TE `2m24s`。
- **`0 → 500`（`--save_state`）**：`03:27:17 → 03:33:21`（6m04s，含首编 `44.3s`），`avr_loss=0.0936`，`recent_s_per_step=0.53s`，峰值显存 **`5.21 GiB alloc / 5.31 GiB reserved`**。
- **`--resume 500 → 1000`**：`03:33:21 → 03:38:59`（5m38s），`1.70 it/s`，`recent_s_per_step=0.53s`，`avr_loss=0.0916`，峰值显存 **`5.21 GiB alloc / 5.38 GiB reserved`**，跨续训 11 epoch 零漂移、零 `expandable_segments` 告警。
- **双种子出图验收**：`anima_1000_seed42.png`（`800×1200`, `772 KB`）与 `anima_1000_seed123.png`（`800×1200`, `758 KB`）均清晰锐利、无伪影，呈鲜明 `shiratama` 画风。
- **历史备份标识**：`20261231_10h/runs/anima_1000`（`178 MiB`）。
