# QTIP 1MAD Triton M2.1 × AQLoRA v2

状态：GA102 单机算子与 28 块探针验收通过（[实测报告](../findings/qtip_1mad_triton_m21_ga102_20261211.md)；离线打包导出与 400 步出图质量待验收）

本实验把 [QTIP Trellis 参考](qtip-trellis-ref.md) 的 PyTorch 逐层解码 + 权重逆 Hadamard 替换为「激活侧 WHT64 + Triton 旋转域单遍合并 1MAD 解码 + cuBLAS 矩阵乘」双向链路，并沿用 [Krea-2 AQLoRA v2](../findings/krea2_aqlora_mixed_nf4_ga102_20261207.md) 的分层预算。历史 GA102 结果验证的是参考编码的率失真，不代表本实现已经测得速度、显存或训练质量收益。M2.1 不接入正式训练选项或 ComfyUI vendor。

## 数学与接口

- 只读复用 `QtipTrellisTensor`：单边 64 列块、`V=1`、`decoder_mode="1mad"`、`bits=2/3/4`、`bits <= L <= 12`。序列按补齐后的权重矩阵行优先展开，每 `seq_len` 步从状态零开始；序列可跨行及跨块。
- 对每块计算 `X̃ = (X_pad ⊙ σ) H64`，用真实输入列数掩码隐式补零。前向用单遍合并 Triton 内核在旋转域解码 `S ⊙ C` 为计算 dtype 临时张量（立即送 cuBLAS `F.linear` 并释放，不做权重侧 Hadamard），反向在旋转域算 `dX̃_pad = dY @ (S ⊙ C)` 后逆变换 `((dX̃_pad H64) ⊙ σ)[:, :cols]`。两边均无权重侧 Hadamard、无码字 LUT，且不保存稠密权重进 autograd。
- 整数状态和哈希要求位级对齐。浮点则用容差判断：FP32 乘倒数和除法可以相差末位；BF16/FP16 在旋转域舍入，与参考先逆旋转再 cast 的顺序不同。算子探针针对**同一 packed 权重**检查前向和 `dX` 的 `rel_l2 ≤ 0.006`、`cosine ≥ 0.9999`，不把量化误差算作融合误差。
- `QtipTritonLinear` 在 CUDA 上接收 BF16/FP16/FP32 输入，支持 CUDA autocast。`state_dict` 沿用参考布局；载荷为 `packed_codes`、FP32 `scales`、可选冻结 `bias`。反向不保存输入或权重副本，仅在需要 `dX` 时保存 packed buffers。先替换冻结底座，再显式 `LoRAModule.apply_to()`；不支持求底座 `dW` 或向 packed 层 merge。
- `plan_qtip_aqlora_layers` 从 CPU 原始 Linear 复用 NF4 `rel_l2` 排名，`main-blocks` 内按候选参数字节预算保留 `0.103`，注意力投影权重 `alpha_attn=2.0`；`min_weight_elements` 可排除小层。NF4 与 QTIP 探针臂共享分区。`apply_qtip_aqlora_to_model` 保留原生 BF16 层对象和值，摘要只统计被替换层的原始权重与 packed 权重字节，不计偏置或保留层。
- `--cache-dir` 按模块名、源权重字节/形状/dtype 和完整 `QtipConfig` 生成独立 `.safetensors`；只缓存 `packed_codes` 和 `scales`，用原子替换发布。不同源权重或配置不会串缓存。QTIP 4-bit 的子集与全模型可复用相同层缓存；不缓存 NF4 和打分结果。

## GA102 验收计划

由主控按 [GPU 热测协议](../../.agents/skills/gpu-experiment/references/hot-test-protocol.md) 确认可用物理卡、UUID、进程、PCIe 与驱动。先做 CUDA 单测，再分组执行 `op`、`krea2_sub`、`krea2_full`。本轮开发只允许运行屏蔽 CUDA 的 CPU 校验。第一次编码不属于稳态计时；预留至少两倍预计缓存空间，写入新的运行目录。

| 选择 | 固定负载 | 对照与测量窗口 |
| --- | --- | --- |
| `op` | BF16 合成输入/权重，`(M,K,N)=(4096,6144,6144)/(4096,6144,16384)` | BF16、可用时 bnb NF4、各配置的 QTIP 参考与融合 4b L10 / 4b L8 / 3b L8。默认预热 5、测量 20；参考预热 1、测量 2。记录 CUDA event 的前向、前向+仅 `dX`、单独旋转、allocator 峰值及同载荷参考偏差。BF16/NF4 的 QTIP 偏差以 4b L10 为分母，SQNR 始终相对同源 FP32 GEMM（禁用 TF32）。 |
| `krea2_sub` | 真实缓存，前 6 块，裁切到 1024 图像 tokens，全部 `swap=0` | BF16、NF4 AQLoRA α2、QTIP 4b L10 / 3b L8 AQLoRA α2。共 10 步，前两步含预热，稳态统计步 2–9。 |
| `krea2_full` | 真实 `0896x1200` 缓存，全 28 块，4200 图像 tokens | QTIP 4b L10 和 NF4 AQLoRA α2 均 `swap=0`；BF16 `swap=20` 固定 BF16 传输，只当质量/资源锚点，不报同 swap 加速。 |

两组 Krea-2 使用相同 LoRA 目标、rank=16/alpha=8、AdamW `lr=1e-4`、BF16、torch attention、梯度 checkpoint 和固定 σ=0.5；同组各臂共享缓存样本、噪声与 LoRA 初始化。输出所有步时/损失、稳态显存、相对 BF16 的步 0 前向 `rel_l2` 与 LoRA 梯度 `grad_cos`。编码与冻结载荷检查不计入训练窗口。前后对参数、QTIP buffers 和 NF4 量化状态张量的字节做 SHA-256 对照，并检查有效 LoRA 更新及底座无梯度；完整 loss 不等于长训质量验收。

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests/test_qtip_triton_m21.py -q

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES='GPU-<uuid>' \
  .venv/bin/python scripts/quantization/bench_qtip_triton_m21.py \
  --benchmarks krea2_full --device cuda:0 --source "$KREA2_BF16" --dataset "$KREA2_DATASET" \
  --cache-dir "$QTIP_CACHE" --run-dir "$NEW_RUN_DIR"
```

`--benchmarks all` 顺序执行三个工作负载；独立验收时优先分组，保留各组日志和退出码。结果文件为 `qtip_triton_m21.json`（原始采样与配置）及 `qtip_triton_m21.csv`（摘要）。可选依赖 bnb 缺失时 `op` 标记 NF4 跳过，Krea-2 NF4 对照需要该依赖。首次 OOM/NaN/编译异常要记录具体臂和阶段，不据此推测性能。

## 证据边界

CPU 校验覆盖参考旋转、非整除列的代数恒等式、分层、缓存与 CLI；GA102（sm86，20 GiB）真机已完成 164 项单测、`op_v2` 算子探针（`13.14×–14.94×` 前向加速）及 Krea-2 13B 6 块/全 28 块 10 步训练探针（详见 [GA102 真机验收报告](../findings/qtip_1mad_triton_m21_ga102_20261211.md)）。当前尚未覆盖 `sm80` 以外架构、离线 `.safetensors` 预量化权重导出、`train.py` 训练接线或 400 步生成质量对照。
