# QTIP Trellis 2/3/4-bit 参考实现

状态：已完成静态参考实现与 GA102 全尺寸实测及去 `/1.244` 复测（见 [GA102 实测报告](../findings/qtip_trellis_ref_ga102_20261210.md)）

PyTorch 参考实现面向冻结的二维权重矩阵。`QtipReferenceLinear` 以 packed buffer 存储底座，每次前向重建 FP32 权重、转成输入 dtype，再交给 `F.linear`。它是独立实验入口，可与 LoRA 旁路组合，适合比较量化误差、存储成本和梯度对齐。QTIP 论文使用 Hessian 加权编码、环形 trellis 与融合 GPU 解码。本实验采用欧氏误差、固定起点分段、缩小的寄存器及通用 PyTorch 算子，论文的模型质量及内核性能结果适用于论文设置。见 [QTIP 论文 §3](https://arxiv.org/html/2406.11235)。

## 变换、编码与存储

- 默认 `L=8, V=1, bits=4, decoder_mode="1mad"`。每步消耗 `K = bits × V` 位，输出 `V` 个标量。状态更新为 `((old_state << K) | code) & (2**L - 1)`，跨步保留 `L - K` 位。`V=1` 在三档位宽均保留记忆。`V=2, bits=4, L=8` 等价于无记忆二维 VQ。增大 `L` 可恢复记忆，参考实现支持 `K <= L <= 12`。
- 默认每行按 64 列分块，先用固定种子的 ±1 符号翻转，再做正交归一化 Sylvester Hadamard。`two_sided=True` 或 `--two-sided` 额外启用独立种子的行轴变换，此时两轴均补齐到块边界。`V` 单独控制码字维度。逆变换按相反顺序执行，最后移除零填充。
- 每个列轴块保存一个 FP32 RMS。按行主序将归一化旋转后的值拼成流。每 `seq_len=256` 步归零一次，末段按实际步数编码。Viterbi 合并具有相同保留位的前驱，保存最优前驱供回溯。终点自由，固定零起点无需额外存储状态，也会限制每段前几步的候选。
- 1MAD 用整数乘加混合状态，再将四个字节加总、中心化并标准化。3INST 按论文原始公式用整数乘加、AND 和 XOR 构造两个 FP16 半字并按 FP16 舍入求和（不额外除以 `1.244`，避免压缩高斯尾部导致低状态宽度下 4-bit 误差显著放大）。`V=2` 的第二坐标用偏移后的状态作为哈希输入。Viterbi 编码时批量生成候选码字，前向解码从 packed stream 恢复状态并直接计算码字。
- 码流按低位优先紧凑存储，支持 `K=2/3/4/6/8`，末字节不足时补零。`estimate_qtip_bytes` 统计实际码流与 FP32 scale 两块 payload，包含两轴适用的补齐和字节对齐。每个原始权重的有效位数为 `8 × total_bytes / (rows × cols)`。默认 64 列整块时，2/3/4-bit 分别为 2.5/3.5/4.5 bpw。配置、容器和可选偏置另计。`QtipReferenceLinear.state_dict()` 保存形状和配置，加载前校验与目标模块一致。
- 双边模式用 FP64 执行行轴变换，防止蝶形中间值超出 FP32。块 RMS 超出 FP32 scale 范围时编码报错。重建值饱和到 FP32 可表示范围。

## 复现实验

从仓库根目录运行：

```bash
QTIP_PY='.venv/bin/python'
"$QTIP_PY" scripts/quantization/compare_qtip_rd.py --device cpu
"$QTIP_PY" scripts/quantization/compare_qtip_rd.py --device cpu --state-bits 10
"$QTIP_PY" scripts/quantization/compare_qtip_rd.py --device cpu \
  --checkpoint /path/to/krea2_raw_bf16.safetensors --layer blocks.0.attn.wq \
  --rows 256 --cols 256
"$QTIP_PY" scripts/quantization/probe_qtip_ga102.py --device cpu --synthetic \
  --output-dir output/qtip-cpu-001
```

`--checkpoint` 从 safetensors 取所选矩阵的左上切片。显式层名支持 `.weight` 后缀、唯一 checkpoint 前缀和常用投影别名。`--layers` 可用空格或逗号分隔。报告记录请求层名、实际键、数据类型、原始尺寸与切片尺寸。缺层、歧义或非浮点权重会报告具体键。

| 实验 | 测量口径 |
| --- | --- |
| A · 率失真 | 六个 QTIP 臂与仓库 HIGGS 2D 4-bit、NF4 4-bit 重建同一权重切片。`rel_l2 = ||Ŵ−W||₂ / ||W||₂`，`SQNR = 10 log₁₀(mean(W²)/MSE)`。两种块旋转的默认块尺寸均为 64，NF4 使用仓库 64 元素 absmax 块。尺寸或末块补齐不同时以实测 payload 为准。编码与解码用各一次同步墙钟计时。 |
| B · LoRA 对齐 | Attention 与 MLP 各取一个代表切片。共享 BF16 输入、BF16 oracle 加固定低秩增量生成的目标、FP32 LoRA 初始化与 AdamW 参数。记录步 0 对 oracle 的 LoRA 梯度余弦、五步 loss、梯度有限性和底座逐字节比较。真实权重配合合成输入和目标。 |
| C · 吞吐 | 权重形状按 `out_features × in_features` 记录。CUDA 默认 `4096×4096`、`4096×12288`，CPU 默认 `256×256`。QTIP 使用种子固定的 packed 码流和单位 scale，测解码与 Linear 前向。BF16 对照直接调用 `F.linear`。默认 32 tokens、预热 2 次、测量 5 次，报告所有样本及中位数。CUDA 记录 PyTorch allocator 的基线、峰值 allocated、峰值增量和 peak reserved。CPU 显存字段为 `null`。 |

探针在新目录写 `results.json` 和 `summary.md`。Exp C 的绝对峰值包含该臂常驻 payload，增量用于看操作临时开销。全精度重建、dtype 转换及纯 PyTorch 临时张量均计入参考前向。`peak_reserved` 受进程内缓存历史影响。

## 2026-12-10 CPU 实测

Xeon E5-2686 v4，Python 3.13，PyTorch `2.10.0+cu129`，单线程。合成权重为 `128×512` 标准高斯，seed 0，`V=1`，块长 64，每段 256 步。

| 编码 | 2-bit SQNR (dB) | 3-bit SQNR (dB) | 4-bit SQNR (dB) | 4-bit MSE |
| --- | ---: | ---: | ---: | ---: |
| 1MAD, L=8 | 10.50 | 15.74 | 21.17 | 0.00762331 |
| 3INST, L=8 | 10.24 | 14.80 | 18.14 | 0.01529025 |
| 1MAD, L=10 | 10.90 | 16.39 | 22.04 | 0.00623698 |
| 3INST, L=10 | 10.98 | 16.39 | 21.52 | 0.00702333 |
| HIGGS 2D | — | — | 21.16 | 0.00764535 |
| NF4 | — | — | 20.72 | 0.00844433 |

2/3/4-bit 的有效存储分别为 2.5/3.5/4.5 bpw，两个基线均为 4.5 bpw。上表中的 `3INST` 为历史初测（含额外 `/ 1.244` 缩放）；2026-12-10 19:20 移除 `/ 1.244` 恢复论文原版 `3INST` 并将默认 `decoder_mode` 切换为 `1mad` 后，同批 `128×512` 高斯矩阵上 `3INST, L=8` 2/3/4-bit 提升至 **10.29 / 15.47 / 19.99 dB**（4-bit 提升 `+1.85 dB`，MSE `0.015290 → 0.009999`），`3INST, L=10` 4-bit 提升至 **21.81 dB**（`+0.29 dB`，MSE `0.007023 → 0.006569`）。`L=10` 时两种 4-bit 解码均显著超过 NF4 与 HIGGS 2D，保持同样的 payload。

同一 CPU 还对 `krea2_raw_bf16.safetensors` 的默认四层执行了 `256×256` 左上切片探针。`L=8` 的 4-bit 1MAD 得到 21.19–21.30 dB，HIGGS 为 21.10–21.27 dB，NF4 为 19.89–20.55 dB。4-bit 1MAD 的步 0 LoRA 梯度余弦在 `attn.wq` 为 0.9890，在 `mlp.gate` 为 0.9538。两层各臂完成五步更新，底座 payload 逐位一致。合成和真实切片的 JSON 与 Markdown 产物位于 `output/qtip-trellis-ref-20261210/`。

## GA102 热测入口

先按 [GPU 热测协议](../../.agents/skills/gpu-experiment/references/hot-test-protocol.md) 核对空闲物理卡、UUID、进程和驱动。使用获配卡的 UUID 和新的输出目录。支持 `--rows` 与 `--cols` 缩放真实切片，Exp C 的 CUDA 权重尺寸固定。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES='GPU-<uuid>' \
  timeout 180 "$QTIP_PY" scripts/quantization/probe_qtip_ga102.py --device cuda:0 \
  --checkpoint /path/to/krea2_raw_bf16.safetensors \
  --output-dir output/qtip-ga102-001
```

GA102 20 GiB 真机全尺寸四层（`6144×6144` 与 `16384×6144`）`L=8`/`L=10` 初测及移除 `/1.244` 后的原版 `3INST` 复测均已完成，完整数值、LoRA 对齐与解码延迟见 [GA102 实测报告](../findings/qtip_trellis_ref_ga102_20261210.md)。当前待验证项为融合 Triton/CUDA 解码-GEMM 内核与全模型 13B 多步训练出图对照。
