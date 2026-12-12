# Jetfire Triton M2.3：训练器与 WebUI 接线

状态：五个模型族的 CLI 和 WebUI 均开放实验选项。GA102 上 Krea-2 13B、MOSS-Image 42 层（`512×512` 与 `1024×1024 bs=1/2`）与 Anima 28 层已通过 eager、`swap=0` 的真实 `train.py` 冒烟，Z-Image 与 Qwen Image 2.1 已通过官方宽度 4 层 Diffusers 架构探针（见 [M2.3 实测报告](../findings/jetfire_m23_wiring_ga102_20261211.md) 与 [多族实测报告](../findings/jetfire_three_families_ga102_20261211.md)）。Z-Image 与 Qwen Image 2.1 完整权重训练器冒烟及各族 400 步 Dr.Relax 出图质量评测仍待完成。

M2.3 将 [M2.2](jetfire-triton-m22.md) 的 32×32 分块 INT8 线性层接入普通训练入口。首轮验收用 plain LoRA，目标硬件为 `sm80+`，不是已验收矩阵。默认 `base_compute=bf16` 不加载或应用 Jetfire。

## CLI

在模型权重及配套的 latent、文本磁盘缓存就绪后，向原有 LoRA 训练命令追加：

```bash
python tasks.py lora --base_compute w8a8_jetfire \
  --jetfire_mode bidirectional_int8 --jetfire_scope main_blocks \
  --jetfire_backward_scale fp32
```

沿用各族原有 LoRA 配置和磁盘缓存。Krea-2、Z-Image、Qwen Image 2.1、MOSS-Image 的 Jetfire 路径先在 CPU 装载未量化底模，再逐层打包；不开块交换时，共享训练流程将剩余参数和打包载荷一并迁移至训练设备。需为装载阶段预留足够主机内存。

| 选项 | 默认值 | 可选值与语义 |
| --- | --- | --- |
| `--jetfire_mode` | `bidirectional_int8` | `forward_int8_backward_bf16` 保留 INT8 前向，反向从冻结载荷恢复 BF16 权重计算输入梯度 |
| `--jetfire_scope` | `main_blocks` | 在 `blocks` / `layers` / `transformer_blocks` / `single_blocks` / `double_blocks` 中选择冻结 Linear，跳过 norm、embed、time、final、head、adaln 与调制层；`mlp` 进一步只选 MLP 投影（含 MOSS-Image 的 `ffn_up_gate` / `ffn_down`）；`all` 扩展到主干之外的合格 Linear |
| `--jetfire_backward_scale` | `fp32` | `e8m0` 可用于双向 INT8 的梯度 scale；前向 scale 按 E8M0 打包 |
| `--jetfire_fused_nonlinear` | 关闭 | CLI 实验项，在 Anima、MOSS-Image 和 Krea-2 的受支持投影前融合非线性与 32×32 量化。可用 `--no-jetfire_fused_nonlinear` 显式关闭 |

### 融合非线性

使用 `--base_compute w8a8_jetfire --jetfire_fused_nonlinear` 启用。模型先挂载适配器、打包冻结投影，再绑定融合路径并按原门禁编译。Anima 融合 LayerNorm、AdaLN 与 GELU，MOSS-Image 融合 RMSNorm、调制与 SiTU-GLU，Krea-2 融合 RMSNorm、调制与 SwiGLU。Krea-2 在每个原始序列切片内重新划分量化块，MOSS 打包序列按样本 ID 选取调制参数。其他模型族沿用线性层路径。

冻结投影共享编码和缩放张量。仅有冻结消费者时，浮点载体保留形状与梯度，内容未初始化，禁止读取。普通或串联 LoRA 读取真实浮点激活。需要分段计算的 FP32 LoRA 和不支持预量化的投影按原路径执行。调整投影或适配器后需要在编译前重新绑定。融合激活内部以 FP32 计算，低精度路径可能与逐算子舍入产生差异。

`tests/test_jetfire_fused_nonlinear.py` 仅需 CPU 和本机 Triton 编译工具链。离线 `sm_86` 汇编检查不能证明真机数值或加速。待有空闲设备时，在已分配的 GPU 环境运行 `python scripts/quantization/bench_jetfire_fused_nonlinear.py --device cuda --family all --benchmark all`。脚本按相同种子生成冻结块，测量前向与输入梯度，逐行输出 JSON 记录，包含预热次数、各次耗时、峰值显存、相对未融合 Jetfire 的速度和抽样数值误差。可追加 `--reverse` 对照执行顺序。Anima 另测未融合 Jetfire 编译组、融合 Jetfire 编译组及 BF16 编译组。MOSS 的 16384 是拼接后的上投影宽度，SiTU-GLU 输出 8192。

## WebUI

五个模型族均可在「资源 → 精度与计算后端」选用「W8A8 Jetfire 量化（实验）」；`base_compute=w8a8_jetfire` 会展开 `jetfire_mode`、`jetfire_scope` 和 `jetfire_backward_scale`。导入的 `jetfire` 别名也会展开这些字段，保存时统一写为 `w8a8_jetfire`。

WebUI 沿用训练器预检。`blocks_to_swap > 0` 或在支持编译的家族启用 `torch_compile` 时，会提示尚未验收；Z-Image 和 MOSS-Image 仍禁止编译。建议先用 `blocks_to_swap=0`、`torch_compile=false` 做 eager 对照。

## 运行边界

- 在 `network.apply_to` 和 adapter 权重加载之后、投影打包与块编译之前挂载。符合维度门槛（输入、输出均至少 32）的冻结 Linear 每层只打包一次；有 LoRA 的层保留 adapter 链与 bias，释放原权重存储，无 LoRA 的层就地替换。`[jetfire]` 启动日志列出模式、覆盖计数及权重字节。
- Jetfire 与 DoRA、`block_swap_transfer_dtype=int8`、PP v0 互斥。预量化 mixed-NF4 权重与 `qwen_fused_projections` 均要求 `base_compute=bf16`，不能与 Jetfire 同用。运行期 `nf4` 仍仅限 Krea-2，ConvRot 仍仅限 Anima / Krea-2。
- 已编译模型不可挂载。保留既有模型子变体限制（如 Anima 40 层的底模精度门禁）。打包 buffer 不受普通权重块交换管理，可能常驻训练设备。
- 首轮用 BF16 eager、`main_blocks`。`all` 保留 Z-Image 的 `t_embedder.mlp.0` 为稠密 Linear，因为上游前向直接读取其 `.weight.dtype`；仍不适用于 Anima 的 FP32 residual 输出投影等直接消费稠密权重的路径。
- 打包载荷不进入 LoRA safetensors。回载时仍使用相同的原生 BF16 底模及原有 LoRA 格式；换回 BF16 底模不等于逐位重现 Jetfire 前向。

## 验证

CPU 单测覆盖 CLI/WebUI 预检、CPU 优先加载、LoRA 挂载、打包范围、dtype 移动和原生 BF16 回载。小型模型用 CPU INT8 参考算子检查前反向接口；真实 Triton 核心和生产权重仍需 GPU 验收。

```bash
CUDA_VISIBLE_DEVICES="" timeout 90 python -m pytest \
  tests/test_jetfire_three_families.py tests/test_jetfire_m23_wiring.py \
  tests/test_webui_jetfire_m23_wiring.py tests/test_jetfire_triton.py \
  tests/test_jetfire_triton_m22.py tests/test_training_compat_matrix.py \
  tests/test_compat_unverified_policy.py -q
```

GA102 真机 CLI 冒烟与架构探针验收结果见 [M2.3 实测报告](../findings/jetfire_m23_wiring_ga102_20261211.md) 与 [多族实测报告](../findings/jetfire_three_families_ga102_20261211.md)。后续如推进 Z-Image / Qwen 2.1 完整权重补测或 400 步长程出图评测，请按 [GPU 实验规范](../../.agents/skills/gpu-experiment/SKILL.md) 保留设备快照与生成对照。
