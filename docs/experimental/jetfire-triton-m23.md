# Jetfire Triton M2.3：训练器与 WebUI 接线

状态：已在 WebUI 暴露实验选项。GA102 上 Krea-2 13B 的 CLI/训练器通过 eager、`swap=0` 的 6 步冒烟（见 [M2.3 实测报告](../findings/jetfire_m23_wiring_ga102_20261211.md)）；400 步 Dr.Relax 出图质量评测待完成。

M2.3 将 [M2.2](jetfire-triton-m22.md) 的 32×32 分块 INT8 线性层接入普通训练入口。仅 Anima 和 Krea-2 注册此实验能力，首轮验收用 plain LoRA。默认 `base_compute=bf16` 不加载或应用 Jetfire。

## CLI

在模型权重及配套的 latent、文本磁盘缓存就绪后，向原有 LoRA 训练命令追加：

```bash
python tasks.py lora --base_compute w8a8_jetfire \
  --jetfire_mode bidirectional_int8 --jetfire_scope main_blocks \
  --jetfire_backward_scale fp32
```

Krea-2 使用原有 Krea-2 LoRA 方法配置和缓存；Jetfire 路径先在 CPU 装载完整 BF16 底模，再逐层打包，避免把尚未量化的 13B 底模整份搬上训练设备。需为装载阶段预留足够主机内存。

| 选项 | 默认值 | 可选值与语义 |
| --- | --- | --- |
| `--jetfire_mode` | `bidirectional_int8` | `forward_int8_backward_bf16` 保留 INT8 前向，反向从冻结载荷恢复 BF16 权重计算输入梯度 |
| `--jetfire_scope` | `main_blocks` | 在 `blocks` / `layers` / `transformer_blocks` / `single_blocks` / `double_blocks` 中选择冻结 Linear，跳过 norm、embed、time、final、head；`mlp` 进一步只选 MLP 投影；`all` 不按名称筛选 |
| `--jetfire_backward_scale` | `fp32` | `e8m0` 可用于双向 INT8 的梯度 scale；前向 scale 按 E8M0 打包 |

## WebUI

Anima 和 Krea-2 可在「资源 → 精度与计算后端」的「底模计算路径」中选用「W8A8 Jetfire 量化（实验）」；`base_compute=w8a8_jetfire` 会展开 `jetfire_mode`、`jetfire_scope` 和 `jetfire_backward_scale`。导入的 `jetfire` 别名也会展开这些字段，保存时统一写为 `w8a8_jetfire`。Z-Image、Qwen Image 2.1 与 MOSS-Image 不开放此选项。

WebUI 沿用训练器预检：Jetfire 与 `block_swap_transfer_dtype=int8` 互斥，`blocks_to_swap > 0` 或 `torch_compile=True` 则提示未验收，不因 Jetfire 组合本身阻断。建议先用 `blocks_to_swap=0`、`torch_compile=false` 做 eager 对照；短程冒烟不代表 400 步 Dr.Relax 出图质量已通过。

## 运行边界

- 在 `network.apply_to` 和 adapter 权重加载之后、投影打包与块编译之前挂载。符合维度门槛（输入、输出均至少 32）的冻结 Linear 每层只打包一次；有 LoRA 的层保留 adapter 链与 bias，释放原权重存储，无 LoRA 的层就地替换。`[jetfire]` 启动日志列出模式、覆盖计数及权重字节。
- 已编译模型与 DoRA 不可挂载。`block_swap_transfer_dtype=int8` 与 Jetfire 互斥；普通 `blocks_to_swap > 0` 和 `torch_compile=True` 仍可尝试，但预检会警告且未经 M2.3 真机验收。打包 buffer 不受普通权重块交换管理，可能常驻训练设备。
- 保留既有模型子变体与 PP 限制，例如 Anima 40 层的底模精度门禁。首轮用 BF16 eager、`main_blocks`；`all` 不适用于在前向直接读取稠密 `.weight` 的路径（如 Anima 的 FP32 residual 输出投影）。
- 打包载荷不进入 LoRA safetensors。回载时仍使用相同的原生 BF16 底模及原有 LoRA 格式；换回 BF16 底模不等于逐位重现 Jetfire 前向。

## 验证

CPU 单测覆盖 CLI、预检、真实 `LoRANetwork` 挂载、冻结载荷、dtype 移动和原生 BF16 回载；CPU 只能打包，实际 Triton 前反向需要 CUDA。

```bash
CUDA_VISIBLE_DEVICES="" timeout 90 python -m pytest \
  tests/test_jetfire_m23_wiring.py tests/test_jetfire_triton.py \
  tests/test_jetfire_triton_m22.py tests/test_training_compat_matrix.py \
  tests/test_compat_unverified_policy.py -q
```

GA102 真机 CLI 冒烟验收结果见 [M2.3 实测报告](../findings/jetfire_m23_wiring_ga102_20261211.md)。后续如推进 400 步长程出图评测，请按 [GPU 实验规范](../../.agents/skills/gpu-experiment/SKILL.md) 保留设备快照与生成对照。
