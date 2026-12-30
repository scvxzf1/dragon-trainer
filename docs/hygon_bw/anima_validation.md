# Anima 模型族在海光 BW 上的全链路验收报告

> 状态：已完成（S1 / S2 / S3 与 GPU 利用率剖析均已完成）

测试硬件：海光 **BW**（`gfx936:sramecc+:xnack-` / 64 GiB / 80 CU / `warp_size=64` / DTK 26.04 / `torch 2.9.0+das.opt1.dtk2604` / `flash-attn 2.8.3` / `triton 3.3.0`）。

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

1. **BW 算力吃满，默认建议关 `grad_ckpt`**：`gckpt=True, bs=1` 因重算与调度多出 ~1,450 launches/step，空泡率 `12.6%`；在 64 GiB 显存上改用 `grad_ckpt=False, bs=2`（峰值仅 `32.03 GiB` / `54%`），**GPU 活跃度飙至 `99.8%`（空泡 `0.2%`），吞吐提升 `+47%`（`1.65 → 2.43 img/s`）**。
2. **Tensile 已针对 BW 专属调优**：GEMM 内核为 `Cijk_*_MT256x256x16_*_BW_*` 大 tile，整体占 `~40%`，符合预期。
3. **两个主要继续优化点**：
   - **FlashAttention2 占比 `36.3%`**：其中单个 `flash_bwd_dk_dv_trans_16x64_prefetch` 独占 `18.7%`（`flash_bwd_dq` `9.7%`、`flash_fwd` `7.1%`），且 `flash_attn_2_cuda.fwd` 触发 Inductor graph break。
   - **Inductor/Triton fused 占比 `21.0%–25.5%`**：偏高（重点是 `triton_red_fused__to_copy_mul_sum_1` 与 `triton_poi_fused_add_gelu_gelu_backward_view_4` 等），值得后续排查 `64-wide wavefront` 归约与多余 cast 开销。
4. **Optimizer 无瓶颈**：`AdamW(fused=True)` 仅占 `0.1%–0.2%`。
