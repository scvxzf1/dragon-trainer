# Jetfire 全链路 INT8 数据流演进：开源源码调研与纯 CPU 静态方案提案

状态：含勘误提案（Order 2 已证伪，Order 1/2 运行期已复位，原型封存于 `420a2d99`）
分支：`codex/jetfire-int8-dataflow-survey`
基线：`dev @ c9c138ac`
关联文档：[Jetfire Triton M2.3](../experimental/jetfire-triton-m23.md) · [多族 GA102 实测](../findings/jetfire_three_families_ga102_20261211.md) · [Order 1/2 否定与边界复测](../findings/jetfire_order12_ga102_20261211.md) · [MOSS Triton 融合 A/B](../findings/moss_ga102_triton_fusion_ab_20261210.md)
静态产出：[jetfire_dataflow.py](../../library/quantization/jetfire_dataflow.py) · [analyze_jetfire_dataflow_static.py](../../scripts/quantization/analyze_jetfire_dataflow_static.py) · [test_jetfire_dataflow_static.py](../../tests/test_jetfire_dataflow_static.py)

> [!WARNING]
> **2026-12-11 GA102 真机勘误**（依据 [jetfire_order12_ga102_20261211.md](../findings/jetfire_order12_ga102_20261211.md)）：
> 1. **§1.3 / §3 `M3` / §5 Phase C 宽 K（`BLOCK_K=64/128`）假设已证伪**：GA102 实测 9/9 形状上 `BK=64/128` 虽与 `BK=32` 逐元素等效（`max_abs_diff=0.0`），但因高寄存器占用与子块拆分反而慢 `24%–100%+`、冷启动 JIT 翻倍且 `0/9` 被 autotuner 选中。
> 2. **§1.1 / §3 `M2` 扇出假设修订**：`MOSS-Image` 与 `Anima` 模型内部已融合 `qkv_proj` / `ffn_up_gate`，消费侧单靠同输入缓存（Order 1）命中率接近 `0%`，真实 `train.py` 端到端无加速（`+0.03–0.04 s/step` 查表开销）；消费端扇出缓存仅在未融合 `q/k/v` / `SwiGLU` 族（如 Z-Image / Qwen 2.1）前向提速 `1.047×–1.329×`。Order 1/2 运行期已复位回 `dev @ c9c138ac`，验证原型封存于 `codex/jetfire-int8-dataflow-survey @ 420a2d99`；若继续推进 `MOSS-Image` 端到端提速，需转向 §5 Phase A（Producer 核内侧写）。

---

## 1. 调研背景与“通用 Linear 外挂”瓶颈

目前 `dragon-trainer` 的 M2.3 路线（[jetfire_triton.py](../../library/quantization/jetfire_triton.py) + [_jetfire_triton_kernels.py](../../library/quantization/_jetfire_triton_kernels.py)）采用**逐层无侵入 `BF16 -> INT8 -> BF16` Linear 包装器**：虽然 GEMM 内部已跑真实 INT8 Tensor Core（`tl.dot(..., out_dtype=tl.int32)`），但每次调用仍需先从 HBM 读入 BF16、额外启动 `_quantize_block_int8_2d_kernel` 写出 INT8 与 block scale，再由 GEMM 读入计算并写回 BF16。

结合已落地 GA102 20 GiB 实测（[多族实测](../findings/jetfire_three_families_ga102_20261211.md)）与本次纯 CPU Roofline 静态剖析，小/中矩阵“吃掉加速红利”的根源有三条：

1. **同输入扇出重复量化**：MOSS `proj.q/k/v`、Z-Image `to_q/k/v`、Qwen `to_q/k/v`、Krea-2 `wq/wk/wv/gate` 与 `gate/up` 等共享同一个 `Norm+Mod` 输出，当前逐层包装对同一张量重复量化 2–4 次（计入 `gradient_checkpointing` 重计算后，单步额外量化 launch 达 `588–756` 次）。
2. **Producer 缺融合与额外 HBM 往返**：上游 `RMSNorm+AdaLN`、`SiTU-GLU`、`SwiGLU`、`GELU` 在算完后写出 BF16，紧接着被下游量化 kernel 重新读回、归约再写 INT8，导致额外量化带宽占到单步 `6–63 GB`（见 §3）。
3. **小 `BLOCK_K=32` 内循环缩放损耗**：当前 Triton GEMM 在 `K` 维每 32 步打断一次 `tl.dot` 累加器执行 FP32 逐块缩放与 `tl.reshape`，在 Anima（`dim=2048`）等中小矩阵上算术效率明显低于 cuBLAS BF16。

---

## 2. 开源参考实现源码级拆解（只读调研）

通过只读核对 4 个目标开源仓库源码，可直接借鉴“**Triton 融合非线性 Producer + 分组缩放宽 K GEMM**”设计，同时明确其无法直接照搬到我们“冻结底座 + 可训练 BF16 LoRA + 5 族 DiT”场景的边界：

| 仓库 | 许可协议 | 核心源码位置 | 关键工程范式与可复制部分 | 与 `dragon-trainer` 的差异与注意项 |
| --- | --- | --- | --- | --- |
| **thu-ml/Jetfire-INT8Training**<br>*(ICML 2024)* | MIT (`INT8_GPT2/LICENSE`) | `Jetfire/Nonlinear/{layernorm,gelu_fwd,gelu_bwd,quantize}.py`<br>`Jetfire/Linear/{linear_fwd,linear_bwd}.py`<br>`JetfireGEMMKernel/.../igemm_BlockSquare32*.cu` | ① Triton 非线性层接收 `(X_int8, S_x)` 在寄存器内反量化、完成 LayerNorm/GELU 后直接重定量化写出 `(Y_int8, S_y)`；<br>② CUDA `igemm_BlockSquare32OutputIntQuantizeBiasRowCol.cu` 将 32×32 GEMM 输出直接在 epilogue 重定量化输出，省去中间 FP16 写回；<br>③ 反向梯度 `dX` 使用 stochastic rounding 重定量化以保低比特收敛（`igemm_BlockSquare32OutputIntQuantizeStochastic.cu`）。 | 仅面向 GPT-2 全参训练（无 LoRA 旁路、无 RMSNorm+AdaLN、无 SwiGLU/SiTU-GLU）；CUDA GEMM 需按 `sm_arch` 单独编译 C++ 扩展，跨 `sm80–sm120` 维护成本高于纯 Triton。 |
| **inclusionAI/linghe** | Apache-2.0 | `linghe/facade/{norm,silu}.py`<br>`linghe/utils/{norm,silu}.py` | ① `rms_norm_and_block_quant_forward_n_kernel` 与 `silu_and_block_quant_forward_kernel` 将 Norm / 门控激活与 1D/blockwise 量化融合进单次 SRAM 扫描，并支持按需同时产出转置副本（供反向 `dW` 使用）；<br>② `ROUND` 开关用 `tl.exp2(tl.ceil(tl.log2(scale)))` 直接对齐 2 的幂次 scale（等价于我们的 E8M0 编码）；<br>③ `silu_and_block_quant_backward` 把激活反向导数与下一级梯度重定量化合二为一。 | 原实现面向 Megatron FP8 (`float8_e4m3fn`, `max=448`) + 全参 `dW`；迁移到 `dragon-trainer` 时把量化上限改为 `127` / `int8`、去掉冻结底座不需要的转置 `dW` 支路即可大幅简化。 |
| **NVlabs/COAT**<br>*(ICLR 2025)* | Apache-2.0 | `coat/activation/real_quantization/{func_rmsnorm,silu_fwd,linear}.py` | ① 为 Triton 编写了完整的“低比特输入 → 反量化 → RMSNorm/SiLU 前向与 `dx`/`dw` 反向 → 低比特写出”模板；<br>② 针对不支持低比特直出的模块（如 FlashAttention），`linear.py` 明确切换 `output=BF16` 边界。 | 默认混合使用了 `per-tensor` 缩放 + `division_transpose`，在 DiT 大幅面激活离群值下稳定性不如 Jetfire 32×32 二维块量化。 |
| **IST-DASLab/HALO**<br>*(arXiv:2501.02625)* | MIT | `qllmt/nn/jetfire_linear.py`<br>`qllmt/nn/halo_linear.py` | ① `JetfireFn` 直接在 `torch.autograd.Function` 间传递量化张量+scale，把 `int8` 伪装为 1-byte `float8_e4m3fn` 张量穿过 PyTorch autograd；<br>② 验证了消费卡（RTX 4090 `sm89`）INT8 双向训练实机提速路径。 | 同样耦合 C++ `BlockQuantizeCUDA` 且面向全参微调与 Hadamard 旋转；我们已通过 ConvRot 探针验证在线 Hadamard 会增加额外矩阵乘法与显存压力。 |

---

## 3. 五模型族静态 Roofline / HBM 量化字节与 Launch 收益

由 [analyze_jetfire_dataflow_static.py](../../scripts/quantization/analyze_jetfire_dataflow_static.py) 在纯 CPU 下对仓库内 5 个模型族真实主干线性投影（计入 `gradient_checkpointing=True` 前向重计算 2 次 + 反向 `dX` 1 次，GA102 类硬件口径）统计如下：

- `M0_bf16`：全 BF16 基线；
- `M1`：当前 Jetfire M2.3 通用 `Linear` 外挂（逐层前向+重计算+反向独立量化）；
- `M2`（Phase A/B）：**共享输入扇出只量化 1 次 + 上游 `Norm+Mod` / `GatedAct` Producer 直出 `PreQuantizedBlockInt8`**；
- `M3`（Phase C）：在 `M2` 基础上叠加 **宽 K（`BLOCK_K=64/128`）分组缩放 GEMM + 部分反向/输出 Epilogue 融合**（含 `linear_stack_ms` 为解析估算，与 GA102 实测“Anima/MOSS-512 持平或略慢、MOSS-1024/Krea-2 大幅受益”的拐点规律一致）。

| 模型族与规格 | `M0_bf16` 线性栈 (ms) | `M1` 外挂 量化量/launch/耗时 | `M2` Producer+扇出 量化量/launch/耗时 | `M2` 量化字节降幅 | `M3` 宽K+Epilogue 相对 `M0` 加速 |
| --- | ---: | --- | --- | ---: | ---: |
| Anima 28L (dim=2048, 4200 tok, bs=1) | 369.5 | 21.25 GB / 588 / 412.4 ms | 14.50 GB / 364 / 383.4 ms | -31.7% (launch -38.1%) | 1.51x (244.1 ms) |
| Krea-2 13B 28L (dim=6144, 4200 tok, bs=1) | 2642.7 | 63.30 GB / 672 / 2790.0 ms | 32.45 GB / 280 / 2620.7 ms | -48.7% (launch -58.3%) | 1.63x (1624.8 ms) |
| Z-Image 30L (dim=3840, 4096 tok, bs=1) | 1131.7 | 39.22 GB / 630 / 1214.1 ms | 21.90 GB / 270 / 1133.9 ms | -44.1% (launch -57.1%) | 1.60x (706.1 ms) |
| Qwen Image 2.1 32L (dim=4096, 4096 tok, bs=1) | 1485.2 | 46.77 GB / 672 / 1585.4 ms | 26.36 GB / 288 / 1484.2 ms | -43.6% (launch -57.1%) | 1.61x (922.7 ms) |
| MOSS-Image 42L (512x512, 1024 tok, bs=1) | 264.6 | 10.19 GB / 756 / 295.6 ms | 6.13 GB / 336 / 271.4 ms | -39.8% (launch -55.6%) | 1.51x (175.0 ms) |
| MOSS-Image 42L (1024x1024, 4096 tok, bs=1) | 1017.5 | 40.75 GB / 756 / 1100.9 ms | 24.53 GB / 336 / 1026.5 ms | -39.8% (launch -55.6%) | 1.59x (641.0 ms) |

> [!NOTE]
> 上表中 `extra_quant_hbm_gb` 与 `quant_launches` 为确定性代数统计；`linear_stack_ms` 为分析型 Roofline 估算。核心工程结论是：**仅靠 Producer+扇出（`M2`）可把每步独立量化内核启动砍掉 `38%–58%`、量化带宽砍掉 `32%–49%`，先把中矩阵从“净亏”拉回“追平/微赢”；要让 Anima（`dim=2048`）和 MOSS 512 这类中等矩阵真正跑出 `1.3×–1.5×` 实测提速，必须同步落地下一步 `M3` 的宽 K（`BLOCK_K=64/128`）分组缩放 GEMM。**

---

## 4. `dragon-trainer` 冻结底座 + LoRA 旁路的 CPU 数据流原型与验证

原版 Jetfire/HALO 面向全参训练，而我们需要保留 **冻结底座 INT8 GEMM + 可训练低秩 BF16 LoRA**。为此在 [jetfire_dataflow.py](../../library/quantization/jetfire_dataflow.py) 中验证了 `PreQuantizedBlockInt8` 契约：

1. **双路消费协议**：Producer（如 `ref_fused_rms_norm_mod_int8`、`ref_fused_situ_glu_int8`、`ref_fused_swiglu_int8`）产出 `PreQuantizedBlockInt8(packed, dtype, scale_format, block_size, raw_fp, _autograd_carrier)`。
   - **冻结大矩阵（`jetfire_prequantized_linear`）**：直接读取 `prequant.packed` 进 INT8 GEMM，跳过前向激活量化；反向梯度 `dY_base` 通过 `_autograd_carrier` 传回 Producer。
   - **低秩 LoRA（`apply_lora_with_prequantized_base`）**：在 `keep_raw_for_lora=True` 时读取同一 `prequant.raw_fp` 走轻量 BF16 `lora_B(lora_A(raw_fp))`（避免低秩分支被 INT8 量化损伤）；PyTorch Autograd 自动把 `dY_base + dY_lora` 汇合后传回 `RMSNorm+AdaLN`。
   - **纯无 LoRA 层（`keep_raw_for_lora=False`）**：不暴露 `raw_fp`（为 `None`），仍可通过 `_AttachPackedProducerFn` 精确反传 `dX` 与归一化参数梯度。

2. **纯 CPU 静态测试闭环（[test_jetfire_dataflow_static.py](../../tests/test_jetfire_dataflow_static.py)）**：
   - `RMSNorm+AdaLN -> PreQuantizedBlockInt8` 在 `e8m0`/`fp32` × `forward_int8_backward_bf16`/`bidirectional_int8` × `keep_raw_for_lora={True, False}` 共 8 组组合下，前向与 `dX / dNormWeight / dScale / dShift / dLoRA_A / dLoRA_B` 与未融合参考逐元素吻合（`atol=1e-5, rtol=1e-5`）。
   - MOSS `SiTU-GLU` 与 `SwiGLU` Producer 前向/反向梯度与未融合基线一致。
   - 3 路 `Q/K/V` 扇出经 `monkeypatch` 计次验证：**前向 `quantize_block_int8_2d` 严格只调用 `1` 次（而非 `3` 次）**，输出与多路汇合梯度完全一致。
   - 非 32 倍数形状（`M=37, K=96`）、`1e-8` 微小反向梯度（`backward_scale_format="fp32"`）、全零输入及 `100×` 通道离群值均有限通过。

---

## 5. GPU 空闲后的分阶段真机落地路线

1. **Phase A（MOSS 最快验证点）**：扩展刚合入 `dev` 的 MOSS [triton_ops.py](../../library/models/moss_image/triton_ops.py)（`fused_rms_norm_mod` 与 `fused_situ_glu`），参照 `inclusionAI/linghe` 尾部分块量化写法在激活末尾同步写出 32×32 `(codes, scales)`，并让 [jetfire_triton.py](../../library/quantization/jetfire_triton.py) 识别预量化输入跳过重复量化 kernel；在 GA102 实测 `MOSS_TRITON_FUSION=1` + `w8a8_jetfire` 在 `512×512` 与 `1024×1024` 上的真实拐点提升。
2. **Phase B（跨族共享扇出，零结构入侵）**：在 Krea-2 / Z-Image / Qwen 2.1 的 `Q/K/V(/Gate)` 与 `Gate/Up` 扇出点接入轻量化 `prequantize_shared_activation` 复用，把 `M1 -> M2` 的启动削减落地到全 5 族。
3. **Phase C（攻克 `dim=2048` 算子本征速度）**：重构 [_jetfire_triton_kernels.py](../../library/quantization/_jetfire_triton_kernels.py) 的主循环，探索 `BLOCK_K=64/128` 内部以 `2×32` 或 `4×32` 子块分摊缩放累加与流水线隐藏，以及参照 `JetfireGEMMKernel` 在无 LoRA 旁路节点试验 output-INT8 epilogue。
