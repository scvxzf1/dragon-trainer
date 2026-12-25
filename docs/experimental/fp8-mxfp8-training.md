# 冻结底模 LoRA 训练的 FP8 与 MXFP8

状态：实验，默认关闭。五族接入普通训练，目标 GPU 的性能、显存与长训质量待逐族验收。

在 WebUI 的「底模计算路径」选择一种配方，或在训练配置中设置 `base_compute`。两条路径只量化冻结 DiT 主块中符合条件的线性层。LoRA 参数和优化器仍沿用训练配置的精度。

| `base_compute` | 探测脚本配方 | 目标设备 | 权重缩放方式 |
| --- | --- | --- | --- |
| `w8a8_fp8` | `rowwise` | Ada 起（`sm_89+`） | 每个输出通道一个 FP32 scale |
| `w8a8_mxfp8` | `mxfp8_2d` | Blackwell（`sm_100` / `sm_120`） | 每个 32×32 块共享一个 E8M0 scale |

架构代号只用于选取候选配方。训练在加载目标模型前调用 `require_fp8_hardware_support`，要求当前 CUDA 设备上前向、反向的 `scaled_mm` 均成功且结果有限。任一方向失败都会报错，不能自动改用其他配方。建议先在目标机器上运行下方探针。

## 配置与预检

先按[训练参考](../guidelines/training.md)准备本族缓存，在已有 LoRA 配置中覆盖这些键。试用 MXFP8 时只需将 `base_compute` 改为 `"w8a8_mxfp8"`。

```toml
base_compute = "w8a8_fp8"
mixed_precision = "bf16"
full_fp16 = false
torch_compile = false
dit_triton_fusion = "off"
moss_triton_fusion = "off"
pipeline_parallel = false
blocks_to_swap = 0
block_swap_transfer_dtype = "bf16"
```

CLI 使用 `--base_compute w8a8_fp8` 或 `--base_compute w8a8_mxfp8`。WebUI 和 CLI 共用 `check_training_compat`，以下冲突在所有[兼容预检策略](../configuration/model-training-capabilities.md)下均拦截。

| 检查项 | 要求与处理 |
| --- | --- |
| 精度与执行方式 | 外层 BF16、eager，关闭 `full_fp16`、`torch_compile` 和流水线并行。检查合并后的值，尤其是预设继承的编译开关。 |
| 融合 | 两个 Triton 融合开关都设为 `off`。同时清除或关闭 `DRAGON_DIT_TRITON_FUSION`，MOSS-Image 还要检查 `MOSS_TRITON_FUSION`。Qwen 关闭 `qwen_fused_projections`。 |
| 底模与适配器 | 使用未量化的冻结底模，关闭 DoRA、解冻底模选项和 `nf4_dir1`。清除 NF4 / ConvRot 预量化路径，勿使用 `convrot_weight_source="prequant_checkpoint"`、mixed-NF4 或 QTIP 权重。检查 `network_args` 中的 DoRA 和解冻标志。 |
| 普通块交换 | `blocks_to_swap > 0` 时只允许 `block_swap_transfer_dtype="bf16"`。`BlockSwapManagedTensor` 原样搬运打包的码值与 scale，反向按需重新获取。`int8` 或 `fp8_e4m3` 会再次压缩载荷。 |

## 训练接入与计算原理

在 `network.apply_to` 和可选权重加载之后、块交换建立 CPU 主副本之前，`TrainingBootstrap.maybe_apply_fp8_base` 委托 [bootstrap_helpers.py](../../library/training/bootstrap_helpers.py) 中的同名函数调用 `apply_fp8_to_training_model`。`main_blocks` 选择 Anima、Krea-2 的 `blocks`，Z-Image、MOSS-Image 的 `layers`，以及 Qwen Image 2.1 的 `transformer_blocks`。目标为输入、输出维度均至少 32 的冻结 `nn.Linear`，跳过嵌入、归一化、调制和输出头等路径。各族原有任务、缓存和适配器约束见[多模型支持现状](../multi_model_support.md)。

已挂 LoRA 的层只替换最内层 `org_forward` 指向的底模计算，保留叠加的适配器调用链。其余命中层直接替换为 `Fp8Linear`。若没有可打包层则报错。可核对启动日志 `[fp8]` 和保存的 `ss_fp8_recipe`、`ss_fp8_packed_layers`、`ss_fp8_packed_bytes`。打包字节数只统计载荷，不能据此推算训练峰值显存。

两条路径都用 PyTorch 2.12 原生 `torch.nn.functional.scaled_mm`，操作数为 `float8_e4m3fn`，输出 BF16，`use_fast_accum=False`。CUDA 上的动态量化由 `fp8_triton.py` 完成，独立于前面要求关闭的 DiT 融合开关。对 `Y = X Wᵀ + b`，冻结分支反向只需计算 `dX = dY W`，不计算 `dW`。

### RowWise FP8

权重逐行打包一次，令 `W ≈ diag(s) Q`。前向按 token 对 `X` 逐行量化，`ScalingType.RowWise` 分别使用输入行 scale 和权重行 scale。反向将乘法改写为 `dX ≈ (dY diag(s)) Q`，先把每个输出通道的 `s` 乘到 `dY` 对应列，再逐行量化梯度。此时右侧 scale 全为 1，可直接复用权重码，避免对转置后的权重重新量化。

### MXFP8 2D

权重两个维度补齐到 128 的倍数，再按 32×32 块取绝对值最大值，生成共享的 E8M0 二次幂 scale。沿行展开 scale 网格得到前向布局，转置网格再展开得到反向布局。两份 scale 都预排为 `SWIZZLE_32_4_4`，分别保存在 `fwd_scales_u8` 与 `bwd_scales_u8`。激活和梯度按 1×32 动态量化，矩阵乘使用 `ScalingType.BlockWise1x32`。

正反向共享一份 `q_u8` 权重码。反向逐层临时转置以满足矩阵布局要求，避免常驻第二份转置权重。可用探针的 `transpose_ms` 单独观察这项成本。

## 远端 GPU 一键探测

在目标机仓库根目录，按 [GPU 实验流程](../../.agents/skills/gpu-experiment/SKILL.md) 选定空闲卡，将其 UUID 放入 `GPU_UUID`。以下命令无需模型权重，结果写入当前目录的 `fp8-probe.json`。只测单个配方时将 `--recipes` 改为 `rowwise` 或 `mxfp8_2d`。

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUID:?请先指定空闲 GPU 的 UUID}" \
  .venv/bin/python scripts/quantization/probe_fp8.py \
  --recipes rowwise,mxfp8_2d --suite capability,correctness,linear,train \
  --tokens 1024,4032,4200 --warmup 10 --repeat 50 --json-out fp8-probe.json
```

先核对 `environment` 中的 UUID、SM、驱动、CUDA、PyTorch 和 Triton 版本，再逐项查看 `recipes.<配方>`。**单看退出码 0 无法判定通过**。不支持的配方会记录 `capability.supported=false`、`reason` 和 `skipped`，只有阶段出现 `error` 时脚本才将该配方计作运行失败。

| 阶段 | 验收与解释 |
| --- | --- |
| `capability` | 目标配方 `supported=true`，所请求阶段均无 `error` 或 `skipped`。 |
| `correctness` | 对照同配方的 FP32 参考实现，`forward_rel_l2` 和 `dx_rel_l2` 分别严格小于 `0.02`，且 `frozen_payload_unchanged=true`。`weight_rel_l2` 是补充诊断。 |
| `linear` | 确认三个 token 档均返回 4096 宽线性层的量化、转置、GEMM、正反向总耗时和 `peak_allocated_bytes`。脚本未设加速比或显存阈值。 |
| `train` | `kind="synthetic_adapter"`、`steps=1`，`update_norm` 有限且非零。该项只检查合成适配器的梯度更新。 |

脚本通过后，仍需用目标族真实权重与缓存验证训练、换块和 LoRA 保存回载。质量和吞吐结论需要同设备、同配置的 BF16 对照。
