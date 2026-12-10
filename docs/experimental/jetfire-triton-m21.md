# Jetfire Triton M2.1

状态：阶段快照（GA102 20 GiB 验收已完成，81 项 CPU+CUDA 单测全过，单层预量化提速 `1.582×–1.887×`、Krea-2 13B 整模提速 `1.196×–1.396×`，详见 [Jetfire Triton M2.1 GA102 实测报告](../findings/jetfire_triton_m21_ga102_20261210.md)）

M2.1 将 32×32 分块量化和 INT8 GEMM 接入 Triton 3.6，提供 `forward_int8_backward_bf16` 线性层。此前 GA102 测到的原生 INT8 上限与 PyTorch 参考开销见[阶段一报告](../findings/jetfire_block_int8_ga102_20261210.md)。下列探针用于验证融合实现的数值与实测收益。

## 数据与计算

- `PackedBlockInt8Matrix` 保存行主序 INT8 codes。行与列均补齐到 32，填充值为精确的零。每个 32×32 块有一个 E8M0 字节或 FP32 scale。`pack_reference_to_triton` 与 `unpack_triton_to_reference` 仅转换布局，保留 codes 和 scale 位模式。
- 量化将最后一个轴作为 K，将其余轴展平。E8M0 正常正 scale 向上取二的幂，零块用字节 `0`。非零 `absmax / 127` 舍入为零时沿用参考的 `frexp(0)` 口径，写字节 `127`，其 codes 仍为零。FP32 正 scale 以最小次正规数为下界。
- GEMM 以 32 为 K 步长，每步独立做 INT32 dot，按输出行和列各自所属的 32 元素子块缩放，再用 FP32 累加，最后加 bias 并转换输出 dtype。乘法先施加两侧中较小的 scale，保留可由整数 dot 放大回 FP32 可表示范围的次正规数。FP32 累加的舍入与极值范围按 FP32 评估，参考实现使用 FP64 累加。
- `jetfire_triton_linear` 在线量化激活，可复用冻结权重的 `prequantized_weight`。反向使用 `dY @ W` 和 `dY.T @ X` 的 BF16 GEMM。在线权重的 `dX` 使用原权重，冻结权重的 `dX` 使用按需反量化权重或传入的后向权重。冻结路径无需为 `dW` 保存激活。`dBias` 用 FP32 求和。
- 冻结 `JetfireTritonLinear` 的 codes、scale 字节和可选后向权重以 buffer 保存，可随模块迁移。显式用 `LoRAModule(..., org_module=layer)` 和 `apply_to()` 挂接增量。仓库自动靶点发现仍针对原有线性层类型。

## 验收命令

由主控在空闲 GPU 上选卡。每次使用一个新运行目录，保留设备环境快照和脚本写出的 `jetfire_triton_m21.json`。

```bash
python scripts/quantization/bench_jetfire_triton_m21.py \
  --benchmarks all --device cuda:0 --run-dir output/tests/jetfire-triton-m21

python -m pytest tests/test_jetfire_triton.py -q
```

| 探针 | 对照与测量 |
| --- | --- |
| `op` | 四个完整 M×K×N 形状。对比 BF16、原生 `torch._int_mm`、在线量化和冻结预量化。每臂默认 5 次预热及 20 个 CUDA event 样本，记录中位数、相对 BF16 倍率、显存基线与峰值。原生 INT8 计时只计 INT32 算子，数值对照另施加整矩阵 scale。四臂均报告相对同形状 E8M0 分块参考的 `max_abs`、`rel_l2` 和 `cosine`。 |
| `edge` | 固定种子的 `dy_1e-9`、`dy_1e-7` 和 `outlier_100x`。GPU BF16 与 CPU Jetfire 参考对照 `y`、`dX`、`dW`。另做 rank-16 LoRA 5 步训练，记录梯度范数、有效更新和冻结字节。 |
| `krea2` | 真实 Krea-2 BF16 checkpoint，全 28 块训练路径、梯度 checkpointing。按路径排序选择真实 latent / Krea-2 文本缓存配对，默认中心裁剪到最多 64×64 latent，固定同一份噪声与 `sigma=0.5`。两臂共用 rank-16 LoRA 靶点、初始化和 10 步 AdamW，记录步 0 前向漂移、LoRA `grad_cos`、逐步 loss 与步 2–9 的中位数和显存峰值。 |

在 20 GiB 卡上，Krea-2 默认 BF16 臂通过仓库原生机制交换 20 个块，Triton 臂常驻主块的七个标准投影的 INT8 权重，其余模块使用 BF16。步时包含各自的数据搬运，属于两种可装入显存的配置对照。前两步含 Triton autotune 或冷启动，报告保留原始样本。冻结检查在计时后从同一 checkpoint 逐层重建打包权重，逐字节比较 codes 和 E8M0 scale，并检查 optimizer 参数归属与底模梯度。

默认 checkpoint 为 `models/diffusion_models/krea2_raw_bf16.safetensors`，数据从 `post_image_dataset/lora` 读取。独立 worktree 可通过 `--source` 和 `--dataset` 指向已有本地资产。`op` 和 `edge` 使用合成输入。测量前后记录物理卡、PCIe 链路、占用、温度和频率，保留原始样本、异常与退出码。按[GPU 实验规范](../../.agents/skills/gpu-experiment/SKILL.md)归档真机结果。

## CPU 校验

```bash
CUDA_VISIBLE_DEVICES="" timeout 60 python -m pytest \
  tests/test_jetfire_triton.py tests/test_jetfire_block_int8.py \
  tests/test_documentation_integrity.py -q
```

该命令覆盖懒导入、布局及位模式互转、API 校验、E8M0 边界、CLI 和缓存读取，CUDA 用例在隐藏设备时跳过。
