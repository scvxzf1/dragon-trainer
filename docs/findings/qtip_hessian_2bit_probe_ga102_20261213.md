# QTIP 1MAD 对角 Hessian 加权、Block-LDLQ 与 2-bit GA102 探针

状态：已实证（GA102 真实 Krea-2 13B Block-14 留出集消融与离线编码接入完成；待整模型 28 块导出与独立推理出图对比）

**主题**：在不改变运行时格式 `qtip_format` v1 与 [`QtipTritonLinear`](../../library/quantization/qtip_triton.py) 零额外运行时开销的前提下，验证离线数据感知编码器（Scale Refit、对角 Hessian `diag_h`、Rotated Block-LDLQ `block_ldlq`）对 Krea-2 13B 3-bit / 2-bit QTIP 1MAD 量化误差的真实留出集收益，并将离线编码模式接入 [`convert_qtip_1mad.py`](../../scripts/quantization/convert_qtip_1mad.py)。

---

## 1. 离线数据感知编码器与格式隔离

- [`library/quantization/qtip_trellis.py`](../../library/quantization/qtip_trellis.py)：
  - 为 `_encode_batch` 与 `viterbi_encode_trellis` 增加可选非负步骤权重 `weights`（支持 `[batch, steps]` 与 `[steps]`），提取旋转流复用入口 `encode_rotated_stream(..., weights=None, pack=True)`；不传入权重时与原无权重 Viterbi 逐字节等价。
- [`library/quantization/qtip_hessian.py`](../../library/quantization/qtip_hessian.py)：
  - `HessianAccumulator`：增量累加与运行时完全一致的 Hadamard-64 旋转域二阶矩 $H_{\text{rot}} = X_{\text{rot}}^T X_{\text{rot}}$ 及对角 $\text{diag}(H_{\text{rot}})$；CUDA 下先用 FP32 `x_rot.T @ x_rot` 再按 4096 行条带累加进 FP64 累加器，避免 GA102（1/64 FP64 吞吐）与双份 FP64 缓冲区冲突。
  - `quantize_qtip_scale_refit`（`scale_refit` / `diag_h`）：基于加权 Viterbi 与每 64 列闭式加权尺度更新迭代精修（默认 `iters=2`）。
  - `block_ldlt_decompose` 与 `quantize_qtip_block_ldlq`（`block_ldlq`）：按 `seq_len * V = 256` 对 $H_{\text{rot}}$ 做块前向 $L D L^T$ 分解（带自升级阻尼，且 `eye` 原地对角加阻尼降低临时显存），在反向块循环中以原始未补偿目标相对量化误差 $\Delta_b = W_{\text{orig}, b} - \hat{W}_b$ 通过 $L_{b, :b}$ 回传误差，并支持复用 `precomputed_ldlt`。
  - 统一入口 `quantize_qtip_with_mode`（`base` / `scale_refit` / `diag_h` / `block_ldlq`）与沙盒化 `.safetensors` 读写 `save_qtip_hessian` / `load_qtip_hessian` / `resolve_hessian_file`。
- [`library/quantization/qtip_checkpoint.py`](../../library/quantization/qtip_checkpoint.py) 与 [`scripts/quantization/convert_qtip_1mad.py`](../../scripts/quantization/convert_qtip_1mad.py)：
  - 保持 [`library/quantization/qtip_format.py`](../../library/quantization/qtip_format.py) canonical v1 manifest 不变；非 `base` 模式仅在 safetensors header 写入 `diffusion.qtip_1mad.encoder` 审计元数据，CLI 新增 `--encoder-mode`、`--scale-refit-iters`、`--hessian-damp` 与 `--hessian-dir`（缺失目录/模块 fail-closed）。

---

## 2. Krea-2 13B Block-14 留出集八臂消融（GA102 20 GiB）

- **测试协议**（结果落盘于 `output/tests/qtip_p1_2_hessian_2bit/layer_ablation.json`，脚本位于 `output/tests/qtip_p1_2_hessian_2bit/probe_krea2_hessian_2bit.py`）：
  - 真实底模 `models/diffusion_models/krea2_raw_bf16.safetensors` 在 CPU 加载后流式前向通过 `blocks.0..13`（Phase 1 峰值 `1749.36 MiB`），在中间层 `blocks.14` 采集 8 个核心 Linear（`attn.{wq, wk, wv, gate, wo}`、`mlp.{gate, up, down}`）；
  - 12 条校准样本 × $t \in \{0.2, 0.5, 0.8\}$（共 36 次调用）收集 `cal` Hessian；4 条严格留出样本 × $t \in \{0.2, 0.5, 0.8\}$（共 12 次调用）收集 `val` Hessian；
  - 代数交叉校验：`attn.wo` 在 `2b_l10_block_ldlq` 下通过旋转域迹 $\operatorname{tr}(\Delta W_{\text{rot}} H_{\text{val,rot}} \Delta W_{\text{rot}}^T)$ 与直接验证激活前向 $\| X_{\text{val}} \Delta W^T \|_F^2$ 的相对差异仅 `5.84e-08`；全部 64 个指标无 NaN/Inf；Phase 2 / Phase 3 峰值显存分别为 `5360.62 MiB` / `8481.51 MiB`，总耗时 `576.25 s`。

### 2.1 八层宏平均汇总（`arm_summary`）

| 实验臂 | 配置与编码器 | 平均输出 `rel_l2` | 平均输出 SQNR (dB) | 相对基线增益 | 平均权重 SQNR (dB) | 8 层总编码耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| `3b_l8_base` | 3-bit `L=8` 基线 | `0.09638` | `20.64 dB` | — | `15.78 dB` | `6.13 s` |
| `3b_l8_diag_h` | 3-bit `L=8` 对角 Hessian | `0.09073` | `21.23 dB` | `+0.59 dB` | `15.95 dB` | `15.54 s` |
| **`3b_l8_block_ldlq`** | **3-bit `L=8` Block-LDLQ** | **`0.06073`** | **`25.04 dB`** | **`+4.40 dB`** | `13.62 dB` | `69.85 s` |
| `2b_l8_base` | 2-bit `L=8` 基线 | `0.18649` | `14.81 dB` | — | `10.52 dB` | `8.82 s` |
| `2b_l10_base` | 2-bit `L=10` 基线 | `0.17553` | `15.36 dB` | `+0.55 dB` | `10.93 dB` | `34.58 s` |
| `2b_l10_scale_refit` | 2-bit `L=10` 尺度重拟合 | `0.17112` | `15.60 dB` | `+0.79 dB` | `11.03 dB` | `77.88 s` |
| `2b_l10_diag_h` | 2-bit `L=10` 对角 Hessian | `0.16910` | `15.72 dB` | `+0.91 dB` | `10.98 dB` | `77.21 s` |
| **`2b_l10_block_ldlq`** | **2-bit `L=10` Block-LDLQ** | **`0.11139`** | **`19.72 dB`** | **`+4.91 dB` vs `2b_l8` / `+4.37 dB` vs `2b_l10`** | `8.60 dB` | `121.98 s` |

### 2.2 逐层留出集输出 SQNR 与关键层对比

| 层名 | 形状 | `3b_l8_base` | `3b_l8_diag_h` | `3b_l8_block_ldlq` | `2b_l8_base` | `2b_l10_base` | `2b_l10_diag_h` | `2b_l10_block_ldlq` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `attn.wq` | `(6144, 6144)` | `23.85 dB` | `24.80 dB` | `29.63 dB` | `17.48 dB` | `18.21 dB` | `18.75 dB` | **`24.20 dB`** |
| `attn.wk` | `(768, 6144)` | `24.30 dB` | `25.32 dB` | `30.24 dB` | `17.77 dB` | `18.39 dB` | `19.04 dB` | **`24.77 dB`** |
| `attn.wv` | `(768, 6144)` | `20.16 dB` | `20.64 dB` | `25.00 dB` | `14.49 dB` | `15.00 dB` | `15.29 dB` | `19.55 dB` |
| `attn.gate` | `(6144, 6144)` | `21.60 dB` | `22.27 dB` | `26.80 dB` | `15.66 dB` | `16.25 dB` | `16.69 dB` | `21.44 dB` |
| `attn.wo` | `(6144, 6144)` | `17.38 dB` | `17.72 dB` | `20.63 dB` | `12.00 dB` | `12.43 dB` | `12.67 dB` | `15.51 dB` |
| `mlp.gate` | `(16384, 6144)` | `20.23 dB` | `20.73 dB` | `24.33 dB` | `14.55 dB` | `15.08 dB` | `15.37 dB` | `19.01 dB` |
| `mlp.up` | `(16384, 6144)` | `19.93 dB` | `20.40 dB` | `23.98 dB` | `14.28 dB` | `14.81 dB` | `15.06 dB` | `18.64 dB` |
| `mlp.down` | `(6144, 16384)` | `17.64 dB` | `17.94 dB` | `19.74 dB` | `12.25 dB` | `12.69 dB` | `12.85 dB` | `14.65 dB` |

---

## 3. 核心发现与后续范围

1. **Block-LDLQ 收益显著大于仅对角加权**：仅做尺度重拟合与对角 Hessian 在 8 层平均上分别带来 `+0.24 dB` 与 `+0.36 dB`（`2b_l10`）/`+0.59 dB`（`3b_l8`）；加入旋转域跨块相关性误差补偿 `block_ldlq` 后，`3b_l8` 跳升 **`+4.40 dB`**（相对 L2 误差 `0.0964 -> 0.0607`），`2b_l10` 跳升 **`+4.37 dB`**（相对 `2b_l8_base` 提升 **`+4.91 dB`**），在 `attn.wq` 与 `attn.wk` 上 2-bit `block_ldlq` 反超未校准 3-bit 基线 `3b_l8_base`，全块平均距 `3b_l8_base` 仅差 `0.92 dB`。
2. **注意敏感投影仍是 2-bit 短板**：`attn.wo` 与 `mlp.down` 即便经过 `block_ldlq`，在 2-bit 下仍分别为 `15.51 dB` 与 `14.65 dB`；结合既有 AQLoRA 混合保留策略（优先保留高敏感 `attn.wo` / `mlp.down` 为 BF16），可为全模型 2-bit / 3-bit 混合配置提供明确分层依据。
3. **离线耗时与待验收边界**：按 Block-14 编码耗时外推至全模型，AQLoRA 保留后 `3b_l8_block_ldlq` 离线导出约需 ~30 分钟、`2b_l10_block_ldlq` 约需 ~55 分钟（同输入组共享 $L D L^T$ 分解可进一步缩短）；整模型 28 块导出、`inference.py` 多图视觉对比与 LoRA 短训冒烟留待独立 GPU 空闲窗口推进。

---

## 4. CPU 校准与离线导出 CLI

先收集与转换分离的 Hessian sidecar，再执行 canonical QTIP 导出：

```bash
python tasks.py collect-qtip-hessian -- \
  --family krea2_raw --source models/diffusion_models/model.safetensors \
  --synthetic --output-dir output/qtip-hessian --mode diag_h
python tasks.py convert-qtip -- \
  --family krea2_raw --source models/diffusion_models/model.safetensors \
  --output output/qtip/model_diag.safetensors \
  --encoder-mode diag_h --hessian-dir output/qtip-hessian
```

需要完整旋转 Hessian 时，将两条命令中的 `diag_h` / `--mode` 替换为
`block_ldlq`，并保持相同的 `--hessian-dir`。针对 13B / 42 层大模型在 20 GiB 显卡上做 CUDA 采集，可追加 `--device cuda --stream-blocks` 逐块流式搬运主干层以控峰值显存。
