# Jetfire Triton M2.2

状态：GA102 真机 M2.2 验收通过（见 [M2.2 实测报告](../findings/jetfire_triton_m22_ga102_20261211.md)；120 项 CPU+CUDA 单测全过，`krea2_full` 稳态较 M2.1 快 `1.183×`）

M2.2 在 [M2.1](jetfire-triton-m21.md) 的 32×32 INT8 线性层上增加可选 INT8 反向。它是显式实验接口，不自动替换训练入口或模型族默认配置；不按 GPU 架构做 Python 拦截，`sm80–sm120` 是目标范围，并非已验收矩阵。

## 反向与挂载

- `JetfireTritonLinear` 和 `jetfire_triton_linear` 默认仍为 `forward_int8_backward_bf16`。选 `mode="bidirectional_int8"` 后，`dY @ W` 和 `dY.T @ X` 直接使用分块 INT8 GEMM，不构造稠密反量化权重。`dBias` 仍使用 FP32 求和。
- 启用双向 INT8 后，只在需要 `dW` 时保存 INT8 激活和块 scale，在需要 `dX` 时保存打包权重。冻结层不保存激活，也不默认保留额外的 BF16 权重。反向 `dY` 默认用 FP32 scale；可切换到 E8M0。左右 scale 格式互相独立，GEMM autotune 区分两侧转置。
- 默认量化不启用 `device_assert`，输入必须有限。定位 NaN/Inf 时，仅在独立进程显式传 `triton_quantize_block_int8_2d(..., check_finite=True)`，因为 CUDA 断言可能使该进程的 CUDA 上下文失效。对 `encoded=254`，逆缩放使用精确次正规数 `2^-127`（FP32 位型 `0x00400000`）；有效 FP32 输入经 `absmax / 127` 最多产生编码 `249`，所以验收直接注入编码 `254`。
- `replace_linear_with_jetfire_triton(model, include_patterns="blocks.*", exclude_patterns=...)` 就地转换匹配的冻结子 `nn.Linear`，返回转换数、跳过数及不计 bias 的字节估算。既有 `forward` 补丁不会被替换；共享层只有在所有别名匹配时才转换，且只计一次。可以在 CPU 打包，实际 Triton 前向仍需 CUDA。先转换，再显式用 `LoRAModule` 和 `apply_to()` 挂接；不接入自动靶点发现，也不支持把 LoRA 权重合并进这个冻结打包层。

## 探针与公平口径

入口 `scripts/quantization/bench_jetfire_triton_m22.py` 支持 `all` 或逗号分隔的子集。使用独立的 `--run-dir` 保留原始 JSON 与 CSV；已存在的同名文件不覆盖。

| 探针 | 固定工作量和验收指标 |
| --- | --- |
| `op` | 四个 `M×K×N`：`4096×4096×4096`、`4096×4096×12288`、`6144×6144×6144`、`4200×6144×16384`。三臂均在线训练权重，含前向、`dX`、`dW`。默认 5 次预热、20 次 CUDA event 采样；加速以 BF16 为分母，`rel_l2` 与余弦以禁用 TF32 的 FP32 为数值参考。 |
| `vram` | 比较 BF16、M2.1、M2.2 的 `4096×4096` Linear，输入 4096 行。可训练臂用只需 `dW` 的独立前向钩子将激活与权重隔开；冻结 rank-16 LoRA 臂用 BF16 adapter 参数，钩子扣除常驻权重/缓冲。完整前反向峰值另测，两种场景都计算 `dX`；保留 allocated 基线、峰值、净增量与 reserved 峰值。对齐尺寸下，单份 E8M0 激活去掉约一半保存字节，不等于整步峰值必降；两者分别裁定。 |
| `edge` | 直接测 `254` 的解码和逆缩放；对 `dY=1e-9`、`1e-7`、`outlier_100x` 分别比较两种反向 scale。要求结果有限且非零，`rel_l2` 对 CPU INT8 参考 `<0.006`，对 BF16 微梯度 `<0.05`、100× 离群值 `<0.10`（CPU 参考自身约 `0.08`）。rank-16 LoRA 两层探针训练 5 步，要求 loss 下降、逐步梯度余弦 `>0.99`、有效更新与冻结载荷逐字节不变。 |
| `krea2_sub` | 从真实 BF16 checkpoint 只读前 6 个主块与公共模块。真实缓存中心裁剪为 `64×64` latent（1024 图像 token），三臂均 `swap=0`。 |
| `krea2_full` | 真实 28 块，使用 `post_image_dataset/lora` 中配对的 `896×1200` 缓存，校验 latent `150×112`（4200 图像 token），不裁剪。M2.1 与 M2.2 均 `swap=0`；BF16 默认 `swap=20` 仅作数值参考，不将其步时作为同 swap 加速分母。 |

两个 Krea-2 探针使用相同 checkpoint、样本、噪声、`σ=0.5`、`torch` attention、完整块 checkpointing、无 compile，以及相同 seed 初始化的 FP32 LoRA（每块 7 个投影，`rank=alpha=16`，AdamW `lr=1e-4`）。步 `0–1` 为预热，步 `2–11` 的 10 个完整优化步计墙钟及显存峰值。记录步 0 前向 `rel_l2` 和 LoRA `grad_cos`、损失和更新量；计时后从原 checkpoint 逐层重打包检查冻结 codes / E8M0 scale，确认 optimizer 和状态仅包含 LoRA 参数。

## 验证入口

本轮 Codex 仅做 CPU 检查。GPU 验收由主控选卡并记录环境；在独立 worktree 可用 `--source` 和 `--dataset` 指向主仓已有资产，不下载或改写资产。

```bash
CUDA_VISIBLE_DEVICES="" timeout 60 python -m pytest \
  tests/test_jetfire_triton.py tests/test_jetfire_triton_m22.py \
  tests/test_jetfire_block_int8.py tests/test_documentation_integrity.py -q

python scripts/quantization/bench_jetfire_triton_m22.py \
  --benchmarks all --device cuda:0 --run-dir output/tests/jetfire_triton_m22
```

真机另运行 CUDA 单测，并按 [GPU 实验规范](../../.agents/skills/gpu-experiment/SKILL.md) 保留设备快照、原始样本、退出码与失败证据。本轮 GA102 验收结果详见 [M2.2 实测报告](../findings/jetfire_triton_m22_ga102_20261211.md)，历史基线见 [M2.1 实测报告](../findings/jetfire_triton_m21_ga102_20261210.md)。
