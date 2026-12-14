# Eager-First 通用 Triton 融合层（五族 GA102 实测报告）

状态：阶段实测（L2 五族单块 GA102 统一对照；五族真实整模端到端长训待后续按需补测）
测试类型与证据层级：L1 CPU/契约与前端校验 + L2 GA102 五族共享 Triton 算子核前后向数值对齐与单块 ABBA 性能基准
基线与分支：`codex/eager-triton-fusion-integ`（基于 `dev @ ab6dbed3`，集成提交 `cd6b1dac`）
证据产物：`output/tests/eager_triton_five_families_20261214/bench_results.json`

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

## 5. 覆盖边界与待验证项

- 本报告核心性能数据为 GA102（`sm_86`）单 Block 合成张量 A/B 实测与各族单元测试（含 LoRA 梯度与重算一致性）；五族完整大模型端到端多步真实训练吞吐与出图对比、以及 `blocks_to_swap > 0` 整网长程稳定性仍待按需真机补测。
- 已知组合边界（[compat_matrix.py](../../library/training/compat_matrix.py)）：启用 `pack`（`all` 或包含 `pack`）时与 `blocks_to_swap > 0` / `fp32_residual` 等限制遵循各族兼容检查，默认 `dit_triton_fusion="off"` 完全保持原始路径。
