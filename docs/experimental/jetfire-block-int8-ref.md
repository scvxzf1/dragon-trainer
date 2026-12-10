# Jetfire 2D Per-Block INT8 CPU 参考

状态：实验，CPU 静态数值闭环

参考 [Jetfire（arXiv:2403.12422）](https://arxiv.org/abs/2403.12422) 的二维块乘法。默认将输入的前导维展平为行，沿行和列补零至 32 的倍数，每个 `32×32` 块独立量化到 `[-127, 127]`。反量化和线性层输出均裁回原逻辑形状。

## Scale 与块乘

各块先计算 `absmax / 127`，按所选格式存储 scale，再使用解码后的 scale 做就近舍入和截断。

| 格式 | 每块字节 | 编码 |
| --- | ---: | --- |
| `fp16` | 2 | 转为 FP16，保留可表示的 subnormal。`2⁻²⁵` 舍入为零，`2⁻²⁴` 为最小正 subnormal，`2⁻¹⁴` 为最小正规数。scale 转为 FP16 后若为无穷则报错。 |
| `e8m0` | 1 | 向上取到可表示的 2 的幂。参考编码以 `0` 表示全零块，`1..254` 表示 `2^(e-127)`，`255` 保留为 NaN。 |
| `fp32` | 4 | 以 FP32 存储 scale。非零块的 scale 最低保留 FP32 最小正 subnormal。 |

`block_int8_matmul` 在每个归约块内先做整数点积，再乘两侧各自的 scale，沿归约轴累加。CPU 默认块的点积使用 INT32，缩放及跨块累加使用 FP64，结果默认转成 FP32。转置同时交换块网格和块内的行列。量化输入以有限 FP32 值为域。需要检查超出 FP32 范围的反量化结果时，可指定 `dtype=torch.float64`。

## 一阶 Autograd

```python
from library.quantization import jetfire_linear

output = jetfire_linear(
    x, weight, bias,
    mode="bidirectional_int8",
    scale_format="fp32",
    backward_scale_format="e8m0",
)
```

- `forward_int8_backward_bf16` 使用前向保存的 INT8 包反量化，默认以 FP32 和原始 `dY` 计算 `dX`、`dW`。FP64 梯度路径直接用宽精度，FP32 中间结果出现非有限值时用 FP64 复算。
- `bidirectional_int8` 另行量化 `dY`，以块乘计算 `dX = dY @ W` 和 `dW = dY.T @ X`。`backward_scale_format` 缺省时沿用 `scale_format`，两档的 `dbias` 均直接对原始 `dY` 求和，默认用 FP32 累加。
- 输出沿用输入 dtype，各梯度转回对应参数的 dtype。只有 `dW` 需要保存输入包，只有 `dX` 需要保存权重包。冻结基座时，基座线性层可把 `dX` 传回上游，同时与可训练 LoRA 分支组合。

## CPU 复现

```bash
python scripts/quantization/compare_jetfire_scales.py --output-json jetfire-scales.json
python -m pytest tests/test_jetfire_block_int8.py tests/test_documentation_integrity.py -q
```

文档链接校验要求本页出现在 `git ls-files` 中。首次提交前可用工作树内的备用索引执行 `git add -N` 后复跑。

脚本以固定种子生成正常尺度输入、峰值为 `1e-9`、`1e-8`、`1e-7` 的 `dY`，以及一个注入 `100×` 块峰值的样本。Markdown 和 JSON 都报告相对 L2 与余弦相似度，零重建的余弦记为 `—` 或 `null`。保存字节通过 autograd hooks 读取张量存储，BF16 基线为原始元素数乘 2。`estimate_block_int8_bytes` 可独立核算任意输入或权重形状的补齐成本，小矩阵的补齐可能使打包超过 BF16。

梯度用原始浮点输入、权重和 `dY` 的密集乘法作基线。每列使用同一前向和后向 scale 格式，档 B 的误差同时包含操作数与 `dY` 的量化误差。

| `dY` 峰值 `1e-9` 至 `1e-7` | `fp16` | `e8m0` | `fp32` |
| --- | ---: | ---: | ---: |
| `dY` 重建相对 L2 | 100% | 0.89%–1.14% | 0.70% |
| 档 A 的 `dX` / `dW` 相对 L2 | 0.79%–0.81% | 1.02%–1.04% | 0.79%–0.81% |
| 档 B 的 `dX` / `dW` 相对 L2 | 100% | 1.34%–1.53% | 1.06%–1.07% |
| 两档保存的 `93×125` 激活字节 | 12,312 B | 12,300 B | 12,336 B |

三种格式的非离群块重建变化均为 0。样本激活的 BF16 基线为 23,250 B，INT8 打包节省约 47%。

对应的 CPU 数值和保存字节只适用于此参考实现及合成样本。GPU、Triton、CUTLASS 吞吐和峰值显存留待真机验证。

## GA102 热测探针

宿主核对目标卡 UUID 和占用后，用其 UUID 设置 `CUDA_VISIBLE_DEVICES`。进程内的 `cuda:0` 对应这张卡。每轮指定新的 `--run-dir`，收集 `jetfire_ga102_probe.json` 和 `jetfire_ga102_probe.md`。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GA102_UUID" \
  python scripts/quantization/probe_jetfire_ga102.py --device cuda:0 \
  --run-dir "output/jetfire-ga102-$(date +%Y%m%d-%H%M%S)"
```

- **数值与 LoRA**。默认从 Krea-2 Block 0 的 `attn.wq` 和 `mlp.gate` 读取前 `256×256` BF16 切片。三种 scale 和两档 autograd 共用 BF16 输入与 `dY`，以关闭 TF32 的 FP32 密集乘法对照。两个离群用例分别把 `X` 或 `dY` 第一块的一个元素设为原块峰值的 `100×`。LoRA 挂在两层冻结 Linear 的第一层，第二层的 `dX` 驱动 adapter 更新。记录五次更新前后的六个 loss 点、底模逐字节比较和有效 `BA` 更新范数。
- **显存**。默认串联 8 层、4096 tokens、2048 维，权重参与求梯度。CUDA 在采样前对三臂各预热一个完整步骤。`saved_delta_mib` 是末层输出仍在时相对驻留基线的分配增量，包含输出和 Jetfire 为反向保存的额外打包权重。`peak_allocated_mib` 是从前向开始到反向结束的绝对分配峰值。理论账本单列打包输入和额外打包权重，使用 `estimate_block_int8_bytes` 计入分块补齐。
- **延迟**。默认用两个完整 DiT 形状测 BF16 和原生 INT8，参考块乘限制单轴最多 1024，通过 `--ref-max-dim` 调整。JSON 记录每次采样和实际形状，参考延迟比用实际形状的 BF16 中位数作分母。量化打包在计时窗口外，原生 INT8 的输出为 INT32。

CPU 可用 `--device cpu --synthetic --numeric-dim 64 --numeric-tokens 48 --mem-layers 2 --mem-tokens 48 --mem-dim 64 --mm-shape 64 64 64 --warmup 1 --iters 2` 验证完整流程。CUDA 分配量和原生 INT8 臂在 CPU 产物中标记为 `skipped_not_cuda`。探针记录各臂的数值与更新状态，运行退出码用于判断采集过程是否完成。
