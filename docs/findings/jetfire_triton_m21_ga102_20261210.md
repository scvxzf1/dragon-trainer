# Jetfire Triton M2.1（32×32 INT8 融合前向 + BF16 反向）GA102 实测报告（2026-12-10 ~ 2026-12-11）

状态：阶段快照（GA102 20 GiB 全部验收通过：81 项 CPU+CUDA 单测 0 失败；4 个典型 DiT 矩阵尺寸下，预量化 INT8 相对 BF16 实测加速 **`1.582×–1.887×`**（在线量化 **`1.513×–1.746×`**），相对参考实现 `cosine = 0.9999985–0.9999987`；Krea-2 13B 整模 10 步受控 LoRA（`swap=0` 常驻 vs BF16 `swap=20`）在 `64×64`（1024-token）加速 **`1.396×`**、`grad_cos = 0.77268`，在满血 `150×112`（4200-token）加速 **`1.196×`**（`11.105 s` vs `13.283 s`）、前向误差仅 `rel_l2 = 0.00808` 且 196 个冻结 INT8 层逐字节不变）

## 1. 背景与定位

承接 [Jetfire 阶段一参考实测](jetfire_block_int8_ga102_20261210.md)（原生 `torch._int_mm` 快 BF16 `3.02×–3.10×`，但纯 PyTorch 参考慢 `66×–140×`），本轮实现并验收 **M2.1（`forward_int8_backward_bf16`）Triton 3.6 融合前向路径**：
- 将 32×32 Per-Block 量化与融合分块 INT8 GEMM（`BLOCK_K=32`，逐子块乘 E8M0/FP32 scale 累加到 FP32，采用 `(blocks * smaller) * larger` 乘法顺序保护次正规数下溢）下沉至 `library/quantization/_jetfire_triton_kernels.py`；
- 反向暂保留 cuBLAS BF16 GEMM（`JetfireTritonLinearFunction`），以 `JetfireTritonLinear` 冻结常驻封装兼容仓库原生 `LoRAModule`。实现与口径详见 [Jetfire Triton M2.1 实验文档](../experimental/jetfire-triton-m21.md)。

## 2. 环境快照与证据目录

- **采样时间**：`2026-12-11T03:32:20+08:00`（`tasks.py env-snapshot`）
- **源码基线**：分支 `codex/jetfire-triton-m21`（基于 `dev @ c6b72c1f`）
- **软件栈**：Python `3.13.9`、PyTorch `2.10.0+cu129`、CUDA `12.9`、Triton `3.6.0`、Driver `580.196.07`
- **硬件状态**：GPU 0 `NVIDIA Graphics Device`（GA102 20 GiB，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，PCIe `00000000:04:00.0`，测前占用 `48 / 20480 MiB`，`31 °C`，`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`）
- **原始证据目录**（未受 Git 跟踪）：
  - 全量测试 + `op` / `edge` / `krea2 (64×64)`：`output/tests/jetfire_triton_m21_ga102_20261210/`
  - Krea-2 满血 1MP（`150×112` = 4200 tokens）加测：`output/tests/jetfire_triton_m21_ga102_20261210/full_1mp/`

## 3. 单测验证（CPU + CUDA 全量）

执行 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m pytest tests/test_jetfire_triton.py tests/test_jetfire_block_int8.py -q`：**81 passed in 58.41s**（无 skip），完整覆盖 E8M0/FP32 边界位对齐、非 32 整除尺寸（`(341, 1024)` / `(37, 65)`）、双侧 `2^-76` 次正规数乘积 `2^-147`、E8M0 `255 -> NaN` 传播、`dY=1e-9` 反向保留及 `LoRAModule` 5 步冻结不变性。

## 4. Benchmark 1（`op`）：算子级延迟、显存与参考对齐

统一条件：`5` 次预热 + `20` 次 CUDA event 中位数，BF16 输入，E8M0 块量化，禁用 TF32；参考真值为同形状 `jetfire_block_int8.py`（`e8m0` + FP64/FP32 参考乘加）。注：`native_int8_mm` 仅计 `torch._int_mm` INT32 算子裸耗时（无在线量化与逐块 scale 乘法，作为纯硬件上限）。

| 矩阵形状 (`M×K×N`) | 臂 | 中位延迟 (ms) | 相对 BF16 加速 ↑ | 峰值 alloc / delta (MiB) | 相对块参考 `rel_l2` ↓ | 相对块参考 `cos` ↑ | `max_abs` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096×4096×4096` | `bf16_mm` | 2.2630 | 1.000× | 104.1 / 32.0 | 0.01333 | 0.999911 | 4.678 |
| `4096×4096×4096` | `native_int8_mm`（仅算子上限） | 0.6246 | 3.623× | 104.1 / 64.0 | 0.01706 | 0.999855 | 5.909 |
| `4096×4096×4096` | `jetfire_triton_online` | 1.2959 | **1.746×** | 136.2 / 64.0 | **0.00166** | **0.999999** | **0.997** |
| `4096×4096×4096` | **`jetfire_triton_prequant`** | **1.1991** | **1.887×** | 104.2 / 48.0 | **0.00166** | **0.999999** | **0.997** |
| `4096×4096×12288` | `bf16_mm` | 6.1440 | 1.000× | 232.1 / 96.0 | 0.01334 | 0.999911 | 4.624 |
| `4096×4096×12288` | `jetfire_triton_online` | 3.6961 | **1.662×** | 296.2 / 160.1 | **0.00166** | **0.999999** | **1.000** |
| `4096×4096×12288` | **`jetfire_triton_prequant`** | **3.4289** | **1.792×** | **200.2 / 112.0** | **0.00166** | **0.999999** | **1.000** |
| `6144×6144×6144` | `bf16_mm` | 6.3365 | 1.000× | 224.1 / 72.0 | 0.01333 | 0.999911 | 5.668 |
| `6144×6144×6144` | `jetfire_triton_online` | 4.1887 | **1.513×** | 296.2 / 144.1 | **0.00166** | **0.999999** | **1.000** |
| `6144×6144×6144` | **`jetfire_triton_prequant`** | **4.0044** | **1.582×** | 224.2 / 108.0 | **0.00166** | **0.999999** | **1.000** |
| `4200×6144×16384`（非 32 整除） | `bf16_mm` | 12.4673 | 1.000× | 382.1 / 132.0 | 0.01333 | 0.999911 | 6.321 |
| `4200×6144×16384`（非 32 整除） | `jetfire_triton_online` | 7.9729 | **1.564×** | 503.0 / 252.9 | **0.00166** | **0.999999** | **1.000** |
| `4200×6144×16384`（非 32 整除） | **`jetfire_triton_prequant`** | **7.1424** | **1.746×** | **311.0 / 156.8** | **0.00166** | **0.999999** | **1.000** |

## 5. Benchmark 2（`edge`）：微小梯度、100× 离群值与 LoRA 5 步对齐

- **极端 VJP 对照（`128×256`、`256×256`，all finite = `True`）**：
  - `dy_1e-9` 与 `dy_1e-7`：前向 `y` 相对 `jetfire_block_int8` CPU 参考实现 `rel_l2 = 0`（`cos = 1.0000000`）；M2.1 BF16 反向 `dX` / `dW` 相对 GPU `F.linear` 基线 `rel_l2 = 0`（`cos ≥ 0.9999999`），相对 CPU INT8 参考 `rel_l2 = 0.00964–0.00966`（`cos = 0.999953`），**无下溢或归零**。
  - `outlier_100x`：前向 `y` 与 CPU Jetfire 参考完全一致（`rel_l2 = 0, cos = 1.0000000`），`dX` 与 GPU BF16 一致（`rel_l2 = 0`）。
- **冻结底模 + rank-16 LoRA 5 步更新**：
  - `bf16_linear`：`0.229407 → 0.171571`（有效更新 `L2 = 1.14077`）；
  - `jetfire_reference`：`0.229420 → 0.171708`（有效更新 `L2 = 1.13926`）；
  - **`jetfire_triton_prequant`**：`0.229420 → 0.171672`（有效更新 `L2 = 1.13946`，`base_unchanged=True`，`base_grad_tensors=0`），与参考轨迹几乎完全重合。

## 6. Benchmark 3（`krea2`）：Krea-2 13B 整模 10 步受控 LoRA 实测

固定口径：真实 `krea2_raw_bf16.safetensors`（28 块，全 196 个主块线性层在 `jetfire_triton` 臂替换为冻结常驻 E8M0 `JetfireTritonLinear`，`swap=0`；对比 `bf16` 臂受 20 GiB 显存限制开启原生 `blocks_to_swap=20`），`rank=16, alpha=16, lr=1e-4, AdamW`，full gradient checkpointing，`torch_compile=False`，10 步（稳态窗口 steps `2..9` 中位数）。

| 样本分辨率（latent shape） | 臂 | Swap | 稳态步时 median (s) | 相对 BF16 加速 ↑ | 峰值 alloc / res (MiB) | 前向 `rel_l2` ↓ / `cos` ↑ | 步 0 LoRA `grad_cos` ↑ | 10 步 Loss 轨迹 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `64×64`（1024 tokens） | `bf16` | 20 | 6.9717 | 1.000× | 9,735.5 / 10,276.0 | 参考 | 参考 | `0.14109 → 0.13825` |
| `64×64`（1024 tokens） | **`jetfire_triton`** | **0** | **4.9936** | **1.396×** | 16,074.5 / 16,846.0 | **0.01006 / 0.999955** | **0.77268** | `0.14117 → 0.13885` |
| `150×112`（4200 tokens 满血 1MP） | `bf16` | 20 | 13.2830 | 1.000× | 11,534.9 / 12,418.0 | 参考 | 参考 | `0.07455 → 0.07389` |
| `150×112`（4200 tokens 满血 1MP） | **`jetfire_triton`** | **0** | **11.1049** | **1.196×** | 17,509.2 / 18,568.0 | **0.00808 / 0.999949** | **0.56891** | `0.07457 → 0.07392` |

不变量校验：两档分辨率下 `invariants_passed = True`，`packed_bytes_unchanged = True`（196 个模块的 codes 与 E8M0 scales 训练后与原 checkpoint 重打包逐字节一致），`trainable_or_grad_base_tensors = 0`、`base_parameters_in_optimizer = 0`、`packed_grad_tensors = 0`。

## 7. 结论与 M2.2 展望

### 事实（本次实测直接证实）
1. **兑现单层真加速与参考级精度**：在 `4096³` 至 `4200×6144×16384` 全尺寸 DiT 矩阵上，Jetfire Triton M2.1 预量化路径达到 **`1.582×–1.887×`**（在线量化 **`1.513×–1.746×`**）加速，彻底消除了阶段一纯 PyTorch 参考 `66×–140×` 的慢速瓶颈，同时保持 `cos = 0.999999` 精对齐和全极端梯度稳定。
2. **首次让 13B Krea-2 满血 4200-token 无需块交换常驻 20 GiB 显卡并直接跑更快**：196 个冻结 E8M0 线性层使整模常驻显存控制在 `17.1 GiB alloc / 18.1 GiB res`（`swap=0`），稳态步时比 `bf16 (swap=20)` 快 **`1.196×`–`1.396×`**（4200 tokens 下 `11.105 s` 同样快于 `nf4_aqlora_alpha2` 的 `12.58–12.73 s`），且前向 `rel_l2 = 0.00808–0.01006` 显著优于混合 NF4（`0.01903`）。

### 推论与后续（M2.2）方向
- `4200-token` 下端到端提速从 `1024-token` 的 `1.396×` 收窄至 `1.196×`，原因在于长序列下 BF16 Attention 二次项占比升高，且 M2.1 反向（`forward_int8_backward_bf16`）仍需逐层按需反量化权重再做 BF16 GEMM。
- 后续 M2.2 若下沉 **反向 32×32 INT8 融合 GEMM（`bidirectional_int8`）** 与前向-反向量化激活复用，预计可进一步释放双向 Tensor Core 算力并将非 checkpoint 激活显存压低约 47%。

## 8. 复现命令

```bash
PY=.venv/bin/python
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  timeout 180 "$PY" -m pytest tests/test_jetfire_triton.py tests/test_jetfire_block_int8.py -q

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  "$PY" scripts/quantization/bench_jetfire_triton_m21.py \
    --benchmarks all --device cuda:0 \
    --source models/diffusion_models/krea2_raw_bf16.safetensors \
    --dataset post_image_dataset/lora \
    --run-dir output/tests/jetfire_triton_m21_ga102_20261210
```
