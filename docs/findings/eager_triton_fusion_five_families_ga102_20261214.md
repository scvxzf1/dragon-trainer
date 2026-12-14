# Eager-First 通用 Triton 融合层（五族 GA102 实测报告）

状态：阶段实测（已完成 L2 五族单块对照 + L3 五族 BF16 50 步对照 + L3 Batch-2 `flash_attn`/Qwen 2.1 `pack+swap`/量化叠加免 swap 50 步对照 + `dev @ 5e30099c` 修复后 MOSS `w8a8_jetfire` 超级核 50 步复测；400+ 步长程出图质量评测待后续按需补测）
测试类型与证据层级：L1 CPU/契约与前端校验 + L2 GA102 五族共享 Triton 算子核前后向数值对齐与单块 ABBA 性能基准 + L3 GA102 五族 50 步 `train.py` 端到端对照（含 Batch-1 `off` vs `auto`、Batch-2 `flash_attn`/`pack+swap`/NF4+mixed-NF4+Jetfire 免 swap 叠 Buff 及 `5e30099c` 缺陷修复后 MOSS 复测）
基线与分支：`dev @ 5e30099c`（Batch-1 L3 基于 `dev @ 1d9cccd8`，L2 基于 `dev @ ab6dbed3`；Batch-2 基于 `dev @ a4790ae7`；MOSS `w8a8_jetfire` 超级核复测基于 `dev @ 5e30099c`）
证据产物：`output/tests/eager_triton_five_families_20261214/bench_results.json`（L2）｜`output/tests/l3_eager_triton_50step_20261214/summary.json`（L3 Batch-1）｜`output/tests/l3_flash_quant_pack_50step_20261214/summary.json`（L3 Batch-2）｜`output/tests/l3_moss_jetfire_superkernel_50step_20261214/summary.json`（`5e30099c` MOSS 复测）

## 1. 目标与总体架构

在不开启 `torch_compile` 的纯 Eager 路径下，跨五个 DiT 模型族（`anima`、`krea2_raw`、`moss_image`、`z_image`、`qwen_image_2_1`）消除逐元素读写与细碎核发射开销，并保留完整 `autograd`、gradient checkpointing、`blocks_to_swap` 与拆分 LoRA 兼容性。

共享原语集中于 `library/ops/`（统一配置开关 `--dit_triton_fusion`：`off` / `auto` / `all` / `norm` / `act` / `rope` / `pack`，默认 `off`；`moss_triton_fusion` 为显式设置时优先，否则回退继承 `dit_triton_fusion`）：

- [norm_mod.py](../../library/ops/norm_mod.py)：`fused_rmsnorm`、`fused_rmsnorm_mod`、`fused_layernorm_mod`、`fused_residual_gate`、`fused_residual_gate_rmsnorm` 及跨子层超级核 `fused_residual_gate_norm_mod`（含完整 Triton 反向核与零拷贝 `dx` 透传）。
- [activations.py](../../library/ops/activations.py)：`fused_swiglu`、`fused_swiglu_packed`、`fused_situ_glu`、`fused_sigmoid_gate_mul`。
- [rope.py](../../library/ops/rope.py)：`fused_qknorm_rope_2x2`（Krea-2 3D RoPE，消除 FP32 临时大张量并绕过 `Attention.forward` 原 4-chunk 嵌套 `torch_checkpoint`）、`fused_qknorm_rope_cos_sin`（基于原始 4D stride 直接读写，支持 `bhsd` / `bshd` / `sbhd` 零 `permute().contiguous()` 拷贝与 split-half/interleaved 复数旋转）。
- [packed_linear.py](../../library/ops/packed_linear.py) & [fusion_config.py](../../library/ops/fusion_config.py)：`FrozenPackedLinear` 水平打包冻结基座并按原独立 `BaseLoRAModule` 路由 `compute_delta`，保持原 LoRA 参数名与状态字典格式不变。

## 2. 软硬件与统一基准口径

- **测试设备**：GA102 20 GiB（`sm_86`，系统枚举 GPU 1 `NVIDIA Graphics Device`；环境另有 `sm_61` GTX 1050 未参与计算）。
- **软件栈**：PyTorch `2.10.0+cu129`、Triton `3.6.0`；当前环境 `flash_attn` 不可用，Attention 统一走原生 PyTorch SDPA。
- **脚本入口**：[bench_eager_triton_five_families.py](../../scripts/benchmarks/bench_eager_triton_five_families.py)（BF16、单 Block 前向+反向、开启梯度检查点（若支持）、冻结基座输入求导、交替 3 轮 repeats、`warmup=4, iters=10`，取中位步时）。

## 3. GA102 五族统一 A/B 实测结果

以下数值直接引自 `output/tests/eager_triton_five_families_20261214/bench_results.json`：

| 模型族 | 代表规格 | 模式 | 中位步时 (ms) | 提速比 | 峰值 Alloc (MiB) | 峰值 Reserved (MiB) | 前向 `rel_l2` | 输入梯度 `rel_l2` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `anima` | `dim=2048, heads=16, seq=4032` | `off` | 30.526 | 1.000× | 661.0 | 730.0 | 0 | 0 |
| `anima` | `dim=2048, heads=16, seq=4032` | `auto` | 22.857 | 1.336× | 608.8 | 664.0 | 0.00495 | 0.00451 |
| `anima` | `dim=2048, heads=16, seq=4032` | `all` | **22.685** | **1.346×** | **608.8** | **664.0** | 0.00495 | 0.00451 |
| `krea2_raw` | `features=6144, 48:12 GQA, seq=2048` | `off` | 107.865 | 1.000× | 1304.2 | 1400.0 | 0 | 0 |
| `krea2_raw` | `features=6144, 48:12 GQA, seq=2048` | `auto` | **71.089** | **1.517×** | **1262.1** | **1316.0** | 0.00107 | 0.00124 |
| `krea2_raw` | `features=6144, 48:12 GQA, seq=2048` | `all` | 72.395 | 1.490× | 1286.1 | 1478.0 | 0.00107 | 0.00123 |
| `moss_image` | `dim=3072, ffn=8192, bs=2, seq=1024` | `off` | 25.759 | 1.000× | 871.1 | 1020.0 | 0 | 0 |
| `moss_image` | `dim=3072, ffn=8192, bs=2, seq=1024` | `auto` | 16.148 | 1.595× | **526.6** | **630.0** | 0.00357 | 0.00410 |
| `moss_image` | `dim=3072, ffn=8192, bs=2, seq=1024` | `all` | **16.112** | **1.599×** | **526.6** | 640.0 | 0.00357 | 0.00410 |
| `z_image` | `dim=3840, heads=30, seq=1024` | `off` | 19.302 | 1.000× | 698.0 | 760.0 | 0 | 0 |
| `z_image` | `dim=3840, heads=30, seq=1024` | `auto` | **14.509** | **1.330×** | 548.7 | **626.0** | 0.00640 | 0.00989 |
| `z_image` | `dim=3840, heads=30, seq=1024` | `all` | 14.773 | 1.307× | **547.7** | 642.0 | 0.00632 | 0.00969 |
| `qwen_image_2_1` | `dim=4096, seq=1024` | `off` | 17.668 | 1.000× | 722.5 | 800.0 | 0 | 0 |
| `qwen_image_2_1` | `dim=4096, seq=1024` | `auto` | 16.387 | 1.078× | **650.3** | **680.0** | 0.00208 | 0.00259 |
| `qwen_image_2_1` | `dim=4096, seq=1024` | `all` | **14.327** | **1.233×** | **650.3** | 716.0 | 0.00208 | 0.00260 |

## 4. 关键结论与工程定标

1. **五族全绿正收益**：在统一 GA102 口径下，五族 Eager 单块均实现 **1.23×–1.60×** 加速与 **42.1–344.5 MiB** 峰值激活显存下降，BF16 前向与梯度相对 L2 误差全部控制在 `0.11%–0.99%` 以内。
2. **`auto` 与 `all` 分档合理性验证**：
   - `auto`（`norm + act + rope`）不改变模块权重拓扑，天然兼容 `blocks_to_swap`，且在 `krea2_raw`（**1.517×**）、`z_image`（**1.330×**）上略快于 `all`。
   - `qwen_image_2_1` 依赖水平打包解除小投影切分瓶颈，`all`（`+pack`）将其加速比从 `1.078×` 推升至 **1.233×**。
3. **关键演进实证**：Wave 2 初版因 `norm_mod` 反向走 eager PyTorch 碎核与 `index_add_` 导致 `anima`/`qwen_image_2_1` 慢 `10%–14%`；Wave 3–4 补齐全 Triton 反向核、零拷贝 `dx` 透传、跨布局零重排 stride RoPE 及跨子层超级核 `fused_residual_gate_norm_mod` 后全面反超基线。

## 5. L3 五族真实完整权重 50 步端到端 A/B 实测（`dev @ 1d9cccd8`）

在合并进 `dev @ 1d9cccd8` 后，使用真实完整底座权重与 8 张真实训练样本（匿名化软链至 `sample_01..sample_08`，统一 `batch_size=1`、`enable_bucket=true`、`bucket_no_upscale=true`、`1024` 恒定 token 桶）在 `train.py` 端到端跑满 `max_train_steps=50` 对照 `dit_triton_fusion="off"` vs `"auto"`：

- **物理环境与负载快照**：GA102 20 GiB（`sm_86`，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，PCI-e `0000:04:00.0`，驱动 `580.196.07`；空载 Gen 1 → 负载下 `z_image`/`moss_image`/`qwen_image_2_1` 升至 PCIe Gen 3 ×16；系统另有 GTX 1050 `sm_61` 已通过 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` 隔离）。快照见 `output/tests/l3_eager_triton_50step_20261214/env_snapshot.json`。
- **公共控制变量**：`seed=42`、`mixed_precision="bf16"`、`base_compute="bf16"`、`torch_compile=false`、`attn_mode="torch"`（环境 `flash_attn` 不可用）、`gradient_checkpointing=true`、`selective_checkpoint="off"`、`network_module="networks.lora_anima"`（plain LoRA，`dim=16, alpha=16`）、`AdamW` + `constant` LR、`skip_cache_check=false`。每臂均验证 `run_end status="ok"`、`final_step=50`、非空 `.safetensors` 落盘与前 5 步预热排除后的 step 6–50（45 步）真实墙钟步时（`ts[i] - ts[i-1]`）。
- **权重来源与预处理**：Anima（`anima-base-v1.0.safetensors`）、Z-Image（Diffusers 全套）与 Qwen Image 2.1（`qwen_image_2.1_bf16.safetensors` + `qwen3vl_8b_bf16.safetensors` + `qwen_image_2.1_vae_bf16.safetensors`，32px VAE 桶对齐 `896x1184`）读取自 `/mnt/nvme512-nv2/`；MOSS-Image（`MOSS-Image-DiT` + NF4 TE，开启 `blocks_to_swap=12`）读取自修复后的 `models/moss_image`；Krea-2（`krea2_raw_bf16.safetensors`，26.28 GB，`blocks_to_swap=18`）读取自本地 `models/`。

| 模型族 | `blocks_to_swap` | `off` 中位/均值步时 (s) | `auto` 中位/均值步时 (s) | 端到端提速 | 峰值 Alloc `off → auto` (GiB) | 峰值 Reserved `off → auto` (GiB) | `mean_loss` (`off → auto`) | NaN / Keys |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `anima` | 0 | `1.202 / 1.225` | `0.881 / 0.906` | **1.364×** | `5.267 → 5.153` | `5.416 → 5.279` | `0.16766 → 0.16767` | `0 / 840` |
| `z_image` | 0 | `2.924 / 2.911` | `2.176 / 2.186` | **1.344×** | `13.874 → 13.389` | `13.998 → 13.547` | `0.46576 → 0.46560` | `0 / 408` |
| `moss_image` | 12 | `2.629 / 2.642` | `1.791 / 1.938` | **1.468×** | `9.454 → 8.774` | `9.596 → 8.969` | `0.63600 → 0.63591` | `0 / 504` |
| `qwen_image_2_1` | 16 | `5.100 / 5.113` | `4.839 / 4.887` | **1.054×** | `9.421 → 8.936` | `9.543 → 9.186` | `0.36332 → 0.36397` | `0 / 384` |
| `krea2_raw` | 18 | `8.858 / 8.891` | `7.576 / 7.683` | **1.169×** | `12.495 → 12.455` | `12.938 → 12.742` | `0.16641 → 0.16641` | `0 / 588` |

L3 裁定：

1. **运行与兼容稳定性**：五族 10 臂全部退出码 `0` 跑满 50 步，包含 `moss_image`（`swap=12`）、`qwen_image_2_1`（`swap=16`）与 `krea2_raw`（`swap=18`）三种 `blocks_to_swap > 0` 真实场景，无 OOM、无冲突，且 `off` 与 `auto` 导出的 LoRA `safetensors` 键集合完全一致、全为有限值。
2. **整网性能与显存**：在开启完整梯度检查点、`AdamW` 更新与实际块交换的端到端条件下，`auto` 在五族全部保持正收益（**1.054×–1.468×**），峰值已分配显存全部低于或持平于 `off`（最多再省 **0.680 GiB**）；`qwen_image_2_1` 受 `swap=16` 与 `auto` 不包含水平投影打包共同约束，`auto` 提速受限于 `1.054×`（无打包 L2 单块 `auto` 也仅 `1.078×`）。
3. **数值对齐**：五族 50 步 `mean_loss` 与第 50 步损失均紧贴 `off` 基线，无发散或 NaN。

## 6. L3 Batch-2：`flash_attn`、Qwen 2.1 `pack+swap` 与量化免 swap 叠 Buff 实测（`dev @ a4790ae7`）

在修复本地 Python 3.13 环境并切换 `.venv -> .venv-cu130`（`torch 2.12.0+cu130`、`triton 3.7.0`、`flash_attn 2.8.3`、`bitsandbytes 0.49.2`）后，合入量化+融合解耦与 Qwen 2.1 `pack+swap` 兼容分支，并在 GA102 上先跑通 12 份相关测试文件（**374 passed, 0 failed, 0 skipped**, 92.08s），随后沿用 `output/tests/l3_eager_triton_50step_20261214/data/` 的相同 8 样本缓存执行三组（10 臂）50 步端到端对照，结果记于 `output/tests/l3_flash_quant_pack_50step_20261214/summary.json`。

### 6.1 Group A：`flash_attn` + Eager `auto`（`blocks_to_swap=0`）

| 模型族 | 试验臂 | 中位/均值步时 (s) | 对比 Batch-1 `torch+off` | 峰值 Alloc / Reserved (GiB) | `step1 → step50` 损失（`mean_loss`） | NaN / Keys |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `anima` | `anima_flash_auto` | `0.849 / 0.872` | **1.416×**（vs `1.202s`） | `5.152 / 5.277` | `0.16793 → 0.17637` (`0.18484`) | `0 / 840` |
| `z_image` | `z_image_flash_auto` | `2.206 / 2.200` | **1.325×**（vs `2.924s`） | `13.388 / 13.604` | `0.42877 → 0.47555` (`0.47211`) | `0 / 408` |

- `anima` 在 `auto`（`0.881s`）基础上开启 `flash_attn` 再降至 `0.849s`（+3.8%）。
- `z_image` 的 Diffusers `flash_varlen` 与原生 PyTorch cuDNN SDPA 基本持平（`2.206s` vs `2.176s`），主要提速仍来自 `dit_triton_fusion="auto"`。

### 6.2 Group B：Qwen Image 2.1 `pack`（`dit_triton_fusion="all"`）+ `blocks_to_swap=16`

| 试验臂 | Attention | `dit_triton_fusion` | `swap` | 中位/均值步时 (s) | 对比 Batch-1 `torch+off` | 峰值 Alloc / Reserved (GiB) | `mean_loss` | NaN / Keys |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen21_torch_all_s16` | `torch` | `all` | 16 | `4.622 / 4.672` | **1.103×**（vs `5.100s`） | `8.936 / 9.186` | `0.36094` | `0 / 384` |
| `qwen21_flash_all_s16` | `flash` | `all` | 16 | **`2.571 / 2.723`** | **1.984×**（vs `5.100s`） | `8.968 / 9.264` | `0.36098` | `0 / 384` |

- [qwen_image_2_1/eager_fusion.py](../../library/models/qwen_image_2_1/eager_fusion.py) 与 [qwen_image_2_1/training_blocks.py](../../library/models/qwen_image_2_1/training_blocks.py) 在 `offloader` 捕获 CPU master 权重前完成 `FrozenPackedQKV` 与 `FrozenQwenImage21SwiGLU` 打包并适配 `foreach` / `slab` 回填后，`dit_triton_fusion="all"` 与 `blocks_to_swap=16` 已可稳定跑满 50 步（注：Batch-2 时 `compat_matrix.py` 仍会发出通用的 `dit_triton_fusion_pack_block_swap` 提示，`dev @ 5e30099c` 已为 `qwen_image_2_1` BF16 底模 + BF16 swap 传输豁免该误告警）。
- `torch` 下 `all` 相比 `off`（`5.100s`）提速至 `4.622s`（1.103×）；叠加 `flash` 后从 `4.622s` 骤降至 **`2.571s`**（较 Batch-1 `torch+off` **1.984×**），显存与 `auto` 持平（Alloc `8.968` vs `8.936 GiB`）。

### 6.3 Group C：量化底座 + Eager 融合免 `blocks_to_swap` 叠 Buff（全员 `swap=0`）

解耦非打包融合（`norm + act + rope`）与水平线性打包（`pack`）的准入条件后，NF4 / mixed-NF4 / `w8a8_jetfire` 均可在 `blocks_to_swap=0` 下直接叠加 `dit_triton_fusion="auto"`（6 臂全部一次通过，MOSS 无需回退 `swap=4`）：

| 模型族与量化配置 | `swap` | `off` 中位/均值 (s) | `auto` 中位/均值 (s) | `auto` / `off` | 对比 BF16+swap `off` | 峰值 Alloc `off → auto` (GiB) | 峰值 Reserved (GiB) | `mean_loss` (`off → auto`) | NaN / Keys |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `krea2_raw` (`nf4` + `flash`) | 0 | `9.323 / 9.388` | `7.698 / 7.758` | **1.211×** | `8.858s → 7.698s` (**1.151×**, swap `18→0`) | `9.172 → 9.076`（vs BF16 `12.495` 降 **27.4%**） | `9.484 → 9.367` | `0.18579 → 0.18577` | `0 / 588` |
| `qwen_image_2_1` (`mixed-NF4` + `flash`) | 0 | `3.108 / 3.120` | **`2.622 / 2.646`** | **1.185×** | `5.100s → 2.622s` (**1.945×**, swap `16→0`) | `6.212 → 5.634`（vs BF16 `9.421` 降 **40.2%**） | `6.406 → 5.953` | `0.35805 → 0.35789` | `0 / 384` |
| `moss_image` (`w8a8_jetfire` + `torch`) | 0 | `2.760 / 3.354` | **`2.019 / 2.662`** | **1.367×**（均值 `1.260×`） | `2.629s → 2.019s` (**1.302×**, swap `12→0`) | `7.592 → 7.084`（vs BF16 `9.454` 降 **25.1%**） | `7.859 → 7.410` | `0.62151 → 0.62138` | `0 / 504` |

- 每对 `off` vs `auto` 导出的 `.safetensors` 键集合完全一致、全为有限值（`nan=0/0`），`mean_loss` 差值在 `2e-5 ~ 1.6e-4` 之间。
- `krea2_raw` NF4 在无 swap（Alloc `9.076 GiB`）下，`dit_triton_fusion="auto"` 仍稳定带来 **1.211×** 端到端提速；若目标为纯速度且能接受 `swap=18`，BF16 + `auto`（`7.576s`、`torch`）仍与 NF4+Flash+`auto`（`7.698s`）相近，NF4 主要价值在于免 swap 并释放近 3.4 GiB 峰值显存。
- `qwen_image_2_1` 使用预量化 `main-mlp-nf4-v1`（`qwen_image_2.1_nf4.safetensors` + `base_compute="bf16"`）叠加 `flash` + `auto` 后，**同时实现 `swap=16→0`、峰值显存降 40.2%（`5.634 GiB`）与 1.945× 步时提速**；与全精度 BF16 `flash+all+swap=16`（`2.571s`, `8.968 GiB`）速度几乎打平且省下 `3.33 GiB`。
- `moss_image` 通过 `w8a8_jetfire` + `dit_triton_fusion="auto"` 在 `swap=0` 稳定跑满 50 步（`7.084 / 7.410 GiB`），免去 12 块 PCIe swap 且比原 BF16 `swap=12 off` 快 **1.302×**。

### 6.4 缺陷修复后复测：MOSS `w8a8_jetfire` 恢复 `_ffn_input` 超级核（`dev @ 5e30099c`）

审计发现原 Batch-2（`dev @ a4790ae7`）运行期间，[moss_image/math.py](../../library/models/moss_image/math.py) 的 `_ffn_input` 额外检查了 `all(type(layer) is nn.Linear and not hasattr(layer, "_jetfire_base_forward") for layer in self.proj.values())`，导致不触碰 `self.proj` 的跨子层超级核 `fused_residual_gate_norm_mod` 在非融合 `w8a8_jetfire`（与 QTIP）下被误跳过、回退为拆分的 `_residual` + `_modulate` 两个独立 Triton 核。`dev @ 5e30099c` 移除该误限（仅当 `_jetfire_fused_enabled=True` 走 `moss_ffn` 时跳过）后，于相同 GA102、相同 8 样本缓存、相同 `swap=0` 协议下独立成对复测 50 步（`output/tests/l3_moss_jetfire_superkernel_50step_20261214/summary.json`）：

| 试验臂（`dev @ 5e30099c`） | `dit_triton_fusion` | 中位 / 均值步时 (s) | min–max 步时 / 总训练 (s) | `off / auto` 提速 | 对比修复前 `a4790ae7` | 峰值 Alloc / Reserved (GiB) | `step1 → step50` (`mean_loss`) | NaN / Keys |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| `moss_jetfire_torch_off_s0` | `off` | `2.748 / 3.339` | `2.710–9.295 / 174.17` | 1.000× | `2.760 → 2.748s` (-0.43%) | `7.592 / 7.859` | `0.73792 → 0.64359` (`0.62152`) | `0 / 504` |
| `moss_jetfire_torch_auto_s0` | `auto` | **`2.008 / 2.653`** | `2.000–9.095 / 141.21` | **1.369×**（均值 `1.259×`） | `2.019 → 2.008s` (-0.54%) | `7.084 / 7.410` | `0.73734 → 0.64347` (`0.62137`) | `0 / 504` |

复测裁定：

1. **端到端结果**：恢复 `_ffn_input` `fused_residual_gate_norm_mod` 超级核后，`auto` 稳定跑满 50 步（`rc=0`, `nan=0/0`, `504` 键完全一致），中位步时从 `2.748s` 降至 **`2.008s`**（`auto/off = 1.369×`，相比 Batch-1 BF16 `swap=12 off` `2.629s` 快 **1.309×**），`mean_loss` 差值仅 `-1.5e-4`，峰值显存保持 `7.084 / 7.410 GiB`。
2. **与修复前对比的客观归因**：相对 Batch-2 修复前 `auto`（`2.019 / 2.662s`），本次 `2.008 / 2.653s` 仅快约 `11 ms`（`-0.54%`，与同期 `off` 基线的 `-0.43%` 同量级）。主要原因是修复前拆开的 `_residual`（`fused_residual_gate`）与 `_modulate`（`fused_rms_norm_mod`）本身已是 Triton 融合核，而 `w8a8_jetfire` 下 MOSS 42 层耗时主导项是 W8A8 量化 GEMM 与激活量化核，合并该边界核主要消除每次前/反向各 1 次核发射与 1 次残差写回，在真实整网端到端中属于微幅正收益；该修复的价值主要是打通 QTIP/非融合 Jetfire 的超级核一致性并消除错误回退分支。

## 7. GA102 20 GiB 推荐组合与覆盖边界

| 模型族 | GA102 20 GiB Eager-First 推荐配置 | 实测步时 / 峰值 Alloc（`swap`） |
| --- | --- | --- |
| `anima` | `base_compute="bf16"` + `attn_mode="flash"` + `dit_triton_fusion="auto"` | `0.849s` / `5.152 GiB`（`swap=0`） |
| `z_image` | `base_compute="bf16"` + `attn_mode="flash"` 或 `"torch"` + `dit_triton_fusion="auto"` | `2.176–2.206s` / `13.388 GiB`（`swap=0`） |
| `moss_image` | BF16：`dit_triton_fusion="auto"` + `swap=12`；免 swap 省显存：`w8a8_jetfire` + `dit_triton_fusion="auto"` | `1.791s` / `8.774 GiB`（`swap=12`）或 `2.008s` / `7.084 GiB`（`swap=0`，`5e30099c` 复测） |
| `qwen_image_2_1` | BF16 最高兼容：`attn_mode="flash"` + `dit_triton_fusion="all"` + `swap=16`；省显存首选：`main-mlp-nf4-v1` + `flash` + `auto` | `2.571s` / `8.968 GiB`（`swap=16`）或 `2.622s` / `5.634 GiB`（`swap=0`） |
| `krea2_raw` | BF16：`dit_triton_fusion="auto"` + `swap=18`；免 swap 省显存：NF4 + `attn_mode="flash"` + `auto` | `7.576s` / `12.455 GiB`（`swap=18`）或 `7.698s` / `9.076 GiB`（`swap=0`） |

- **已覆盖**：L1 CPU/前端校验、L2 GA102 单块数值对齐与性能对照、L3 GA102 五族 50 步 BF16 `off` vs `auto`、`flash_attn`、`qwen_image_2_1` `all+swap=16`，以及 `krea2_raw` NF4 / `qwen_image_2_1` mixed-NF4 / `moss_image` `w8a8_jetfire` 在 `swap=0` 下叠加 `dit_triton_fusion="auto"`。
- **仍待按需补测**：400+ 步长程出图主观质量评测（尤其是量化+融合叠 Buff 与 `qwen21` `pack+swap` 组合），以及 `krea2_raw` BF16 `flash+auto` 组合。
- **已知组合边界**（[compat_matrix.py](../../library/training/compat_matrix.py)）：启用 `pack`（`all` 或包含 `pack`）时对 `anima`/`krea2_raw`/`z_image` 仍受 `blocks_to_swap=0` 约束，而量化线性层（NF4/mixed-NF4/QTIP/Jetfire）在 `auto`/`all` 下会自动跳过线性打包并继续启用 `norm`/`act`/`rope` Eager Triton 融合；默认 `dit_triton_fusion="off"` 完全保持原始路径。
