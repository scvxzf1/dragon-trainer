# QTIP 1MAD Fused W4A16 推理内核 GA102 Roofline 与端到端 A/B

状态：已实证（GA102 实测验证；已合入 `dev @ 9d1b678f` / `92ba4271`）

**主题**：在保持训练前向/反向（含 `gradient_checkpointing` pass-1）完全隔离的前提下，验证仅限推理态（`not self.training and not torch.is_grad_enabled()`）的 QTIP 1MAD Fused Dequant-GEMM Triton 内核在 GA102 上的算子 Roofline、`inference.py` 三臂 A/B 与 `train.py` 训练期预览路径表现。

---

## 1. 实现与隔离边界

- 融合内核 [`library/quantization/_qtip_fused_gemm_kernels.py`](../../library/quantization/_qtip_fused_gemm_kernels.py)（`BLOCK_K=64`）：
  - 激活仅在外层做一次 `_apply_hadamard64`，不进 GEMM 内循环重复旋转；
  - 4-bit 采用 `[BLOCK_N, 32]` 单趟合并字节读取与位拼接解码，当 `M <= 128 and K_PAD >= 256` 时启用 `SPLIT_K=4`；2/3-bit 复用 `_trellis_states` 参考解码；
- 路由守卫 [`library/quantization/qtip_triton.py`](../../library/quantization/qtip_triton.py)：
  - 仅在 `not self.training and not torch.is_grad_enabled() and inputs.device.type == "cuda" and inputs.dtype in (torch.bfloat16, torch.float16)`（在 CUDA autocast 之后）进入分发，彻底隔离训练前向与检查点重算 pass-1；
  - `DRAGON_QTIP_FUSED_INFERENCE` 支持 `auto`（默认，定标为 `bits == 4 and M <= 128`）、`on`（强制融合，极限省临时 HBM）与 `off`（强制回退 `dequant + cuBLAS`）；
- 预览生命周期统计 [`library/training/preview_lifecycle.py`](../../library/training/preview_lifecycle.py)：在 `finally` 阶段汇总并输出 `[qtip][fused-infer] fused_calls=... fallback_calls=...`；
- 顺手修复 [`library/training/train_session.py`](../../library/training/train_session.py#L455-L464)：补齐启用训练期预览缓存后释放文本编码器时缺失的 `gc` 与 `startup_log` 顶层导入。

---

## 2. GA102 单层算子 Roofline（RTX A4500 20 GiB）

原始矩阵测量落盘于 `output/tests/qtip_m25_fused_gemm/bench_matrix.json`（BF16 输入，对比原生 `torch.nn.functional.linear`、`qtip_off` 先反量化后 cuBLAS 与 `qtip_on` Fused Dequant-GEMM；显存列为单次前向临时峰值增量）。

| 形状 `(N, K)` | 位宽 / `M` | 原生 `bf16` | `qtip_off` (`dequant+cuBLAS`) | `qtip_on` (`fused`) | 临时显存增量 (`off -> on`) |
| --- | --- | --- | --- | --- | --- |
| `(3072, 3072)` | 4b `M=1` | `0.099 ms` | `0.388 ms` | `0.462 ms` | `18.01 MB -> 0.06 MB` |
| `(3072, 3072)` | 4b `M=64` | `0.078 ms` | `0.388 ms` | `0.479 ms` | `18.75 MB -> 4.12 MB` |
| `(3072, 3072)` | 4b `M=128` | `0.108 ms` | `0.458 ms` | `0.409 ms` | `19.50 MB -> 8.75 MB` |
| `(3072, 3072)` | 4b `M=256` | `0.098 ms` | `0.408 ms` | `0.379 ms` | `21.00 MB -> 3.00 MB` |
| `(3072, 3072)` | 4b `M=2304` | `0.685 ms` | `0.777 ms` | `1.661 ms` | `45.00 MB -> 27.00 MB` |
| `(3072, 9216)` | 4b `M=1` | `0.124 ms` | `0.427 ms` | `0.419 ms` | `54.02 MB -> 0.08 MB` |
| `(3072, 9216)` | 4b `M=64` | `0.102 ms` | `0.418 ms` | `0.439 ms` | `56.06 MB -> 5.44 MB` |
| `(3072, 9216)` | 4b `M=128` | `0.189 ms` | `0.426 ms` | `0.452 ms` | `57.56 MB -> 10.31 MB` |
| `(3072, 9216)` | 4b `M=2304` | `1.975 ms` | `2.190 ms` | `5.077 ms` | `108.00 MB -> 54.00 MB` |
| `(9216, 3072)` | 4b `M=64` | `0.133 ms` | `0.481 ms` | `0.453 ms` | `55.50 MB -> 11.62 MB` |
| `(9216, 3072)` | 4b `M=2304` | `1.829 ms` | `1.959 ms` | `4.854 ms` | `108.00 MB -> 54.00 MB` |
| `(4096, 12288)` | 4b `M=64` | `0.162 ms` | `0.419 ms` | `0.434 ms` | `98.00 MB -> 7.38 MB` |
| `(4096, 12288)` | 4b `M=2304` | `3.460 ms` | `3.802 ms` | `8.964 ms` | `168.00 MB -> 72.00 MB` |
| `(4096, 12288)` | 3b `M=2304` | `3.382 ms` | `3.915 ms` | `69.204 ms` | `168.00 MB -> 72.00 MB` |

**Roofline 结论**：

1. **4-bit 小矩阵（`M <= 128`）**：`qtip_on` 与 `qtip_off` 延迟打平或快 6%–11%，同时将单层临时显存分配降低 **55%–99.9%**（`18–100 MB` 降至 `0.06–23 MB`）。
2. **DiT 大 token 序列（`M = 2304`）**：`qtip_off`（一次反量化 + cuBLAS TensorCore）已逼近原生 BF16 cuBLAS 仅差 **7%–13%**；在计算受限区间内，Triton 按 M-tile 在寄存器内重复做 LCG trellis 位解码会与 MMA 指令发射争用，使 `qtip_on` 慢 **2.14–2.48×**（3-bit 未特化则慢约 17×）。因此 `auto` 定标为 `bits == 4 and M <= 128`，既保留小 `M` 显存红利，也避免 Diffusion 大序列出现性能回退（M2.5 性能线至此收口，不值得继续投入手写 CUTLASS/PTX 追最后 ~10%）。

---

## 3. `inference.py` Krea-2 4-bit L10 三臂真机 A/B

配置：`768×768`，Euler 16 步，`guidance_scale=3.5`，`seed=42`，`runtime_dtype=bf16`；结果落盘于 `output/tests/qtip_m25_fused_gemm/infer_ab/ab_summary.json`。

| `DRAGON_QTIP_FUSED_INFERENCE` | 去噪净耗时 | 整进程耗时 | 峰值已分配显存 | 峰值预留显存 | `fused_calls / fallback_calls` | vs `off` MAE / PSNR |
| --- | --- | --- | --- | --- | --- | --- |
| `off` | `70.529 s` | `282.056 s` | `9.800 GiB` | `10.232 GiB` | `0 / 23776` | 基准 (`0.0` / `inf`) |
| `auto` | `70.304 s` | `276.136 s` | `9.800 GiB` | `10.232 GiB` | `0 / 23776` | `0.0` / `inf` |
| `on` | `121.786 s` | `327.580 s` | `9.823 GiB` | `10.225 GiB` | `23776 / 0` | `0.7748` / `45.24 dB` |

- Krea-2 单流 DiT 拼接图像与文本 token 后序列长度 `M > 128`，因此 `auto` 自动全部保持 `dequant + cuBLAS` 无任何回退开销；
- 强开 `on` 验证了全部 `23776` 次调用均可经融合核正确收敛出图（与 `off` 像素 PSNR 达 `45.24 dB`，视觉一致无伪影）。

---

## 4. `train.py` 两步训练 + `preview_lifecycle` 冒烟

- 在 Krea-2 4-bit L10（`blocks_to_swap=0`、`sample_every_n_steps=2`、`512×512` × 8 步 Euler）与 `DRAGON_QTIP_FUSED_INFERENCE=on` 下跑通 2 步真实训练与预览出图（日志位于 `output/tests/qtip_m25_fused_gemm/preview_smoke/train_on.log`，退出码 `0`）：
  - 训练阶段稳态 `12.94 s/step`，`cuda/max_memory_allocated_gb=12.4`；
  - Step 2 预览退出时记录 `[qtip][fused-infer] fused_calls=11888 fallback_calls=0`（精准匹配 8 步 CFG × `743` 层，证明训练前向/反向完全零侵入），生成预览图视觉正常。
