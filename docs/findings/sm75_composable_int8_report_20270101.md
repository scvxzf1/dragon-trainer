# SM75 可组合 INT8 与最小原生补充报告（2027-01-01）

状态：已完成（隔离分支 `codex/sm86-composable-int8`，Tesla T10 / SM75 真机实测；零手写 INT8 CUDA GEMM）。

> [!IMPORTANT]
> **核心裁决：SM75 与 SM86 的软件栈断层完全不同，但结论同样出人意料——手写 INT8 GEMM（`sm75_t` + `U3`）并不是 SM75 上真正不可替代的原生资产，`sm75_fa2` 才是。**
> - Triton 3.7.0 在 `sm_75` 上编译 `tl.dot(i8, i8, i32)` 会触发 MLIR 内部崩溃；TileLang 0.1.16 在 `sm_75` 上无 `mma.sync`（仅 30.3–46.6 TOPS，慢于 FP16 cuBLAS 47.8–55.5 TFLOPS）；`cuBLASLt` 13.01.01 的 scaled FP16 epilogue 返回 `cublasStatus=15`。
> - **但纯原厂 `cuBLASLt` TN INT8→INT32 + 2D Triton FP16 LoRA epilogue（`_epi_2d_lora`，零手写 INT8 CUDA）在 MOSS 42L 与 Anima 28L 上全面击败了现行 Dragon 手写 `sm75_t` K32 CUDA**：
>   - MOSS 42L `retain_attention`：**`3699.61 ms`** vs `k32_retain` **`3863.84 ms`**（**-4.25%**、预留显存 **-0.563 GiB**、末步 loss 距 FP16 仅 **`+0.00029`** vs K32 `+0.00290`）；
>   - 甚至纯 PyTorch `torch._int_mm` + `_epi_2d_lora`：**`3816.11 ms`**，也快于 `k32_retain`（**-47.73 ms**、预留显存 **-0.594 GiB**）；
>   - MOSS 42L `block`：**`5258.70 ms`** vs `k32_block` **`5581.16 ms`**（**-5.78%**、预留显存 **-0.156 GiB**）；
>   - Anima 28L `block`：**`2468.26 ms`** vs `anima_k32` **`3228.05 ms`**（**-23.5%**、分配/预留均更低，相对 `anima_fp16` `2440.81 ms` 省 **`1.455 GiB`**）；
>   - 禁用 `sm75_fa2` 对照（`cublaslt_retain_flora_nofa2`）：**`4811.40 ms`**（**+1111.79 ms / +30.05%**），量化证明 **`sm75_fa2` 是 SM75 上唯一不可替代的最小原生内核**。

---

## 1. SM75 软件生态探测（Tesla T10，56 SM，15.56 GiB）

硬件与栈：`Tesla T10`（`GPU-82301866-a770-fb04-0535-9a40fa990311`），CC `7.5`，`smem_per_block=49152` / `optin=65536` / `smem_per_sm=65536`；PyTorch `2.12.0+cu130`，Triton `3.7.0`，CUDA `13.0`，`cuBLASLt 130101`，TileLang `0.1.16`（CUDA 12.8 + GCC 13）。

注意：`torch.cuda.is_bf16_supported()` 在 PyTorch 2.12 Turing 上默认返回 `True`（含模拟支持），因此 `_anima_block.py` 改为按 `get_device_capability()[0] >= 8` 选择 BF16 / FP16。

| 路径 | 探测结果 | 代表性能 / 错误 |
| --- | --- | --- |
| Triton 3.7.0 `tl.dot(i8, i8, i32)` | **编译失败** | `TritonGPUAccelerateMatmul`: `'arith.extf' op operand #0 must be floating-point-like, but got 'tensor<64x64xi8,...>'`（13 个 SM75 tile 全挂） |
| Triton 3.7.0 `tl.dot(fp16, fp16, fp32)` | **可用** | `_epi_2d_lora` 融合 LoRA + H32 + dequant 提速 `-31.5%`～`-55.9%` |
| TileLang 0.1.16 `T.gemm(i8, i8, i32)` | **无 `mma.sync`** | 6 组形状均 `mma=[]`，`30.29`～`46.62 TOPS`（慢于 FP16 cuBLAS `47.82`～`55.52 TFLOPS`） |
| `cuBLASLt 130101` scaled FP16 epilogue | **不支持** | `I32_F32_F16_scaled` 与 `I32_I32_F16_scaled` 均返回 `cublasStatus=15` |
| `cuBLASLt 130101` INT8→INT32 (`TRANSA=N`) | **不支持** | `wt_mode="none"` 返回 `cublasStatus=15`（必须配合 `scratch`/`prepacked` 的 TN 布局） |
| `cuBLASLt 130101` INT8→INT32 (`TRANSA=T, TN`) | **可用** | 裸 `82.34`～`109.71 TOPS`（CUTLASS `i8816gemm_s8_{128,256}x128_tn_align16`），无需 `M` padding |
| `torch._int_mm` (`wt_mode="none"`) | **慢路径退化** | dX `none` 仅 `3.717` / `24.082` / `9.245 ms`（比 TN 慢 `2.9×`～`3.7×`） |
| `torch._int_mm` (`wt_mode="prepacked"/"scratch"`) | **可用** | 裸含 epilogue `67.43`～`80.36 TOPS` |

T10 INT8 转置微基准（`16384×3072`）：`d.copy_` 为 `0.2783 ms`（`361.7 GB/s`）；GA102 冠军 `(32, 256, warps=4)` 在 T10 为 `0.3766 ms`（`267.3 GB/s`），改用 **`(32, 128, warps=4)`** 达 **`0.3321 ms`（`303.1 GB/s`，83.8% roof，+13.4%）**，已在 `_transpose.py` 按 `cc < 8` 分派。

---

## 2. 算子微基准（Tesla T10，`M=4539`，FP16）

原始产物：`/mnt/nvme512-nv2/sm86_composable_int8_20270101/bench/sm75_microbench.json` 与 `sm75_tilelang_probe.json`（均未入库）。

| 形状 | `fp16_cublas` | TileLang `i8` | `int_mm` + epi（`wt`, +Q） | `cuBLASLt` + epi 裸 | `cuBLASLt` + epi（+Q） | `cuBLASLt` + H32 裸 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qkvo_fwd` (3072→3072) | 1.5628 ms (54.8 TFLOPS) | 1.8839 ms (45.5 TOPS) | 1.3752 ms | 1.1880 ms (72.1 TOPS) | **1.2784 ms** | — |
| `upgate_fwd` (3072→16384) | 8.2696 ms (55.3 TFLOPS) | 13.9991 ms (32.6 TOPS) | 6.1255 ms | 5.9124 ms (77.3 TOPS) | **6.0076 ms** | — |
| `down_fwd` (8192→3072) | 4.2211 ms (54.1 TFLOPS) | 4.9009 ms (46.6 TOPS) | 3.0965 ms | 2.5969 ms (88.0 TOPS) | **2.8466 ms** | — |
| `qkvo_dx` (3072→3072) | 1.5710 ms (54.5 TFLOPS) | 2.8279 ms (30.3 TOPS) | 1.3700 ms | 1.1862 ms (72.2 TOPS) | **1.2740 ms** | **1.1151 ms** |
| `upgate_dx` (16384→3072) | 8.4922 ms (53.8 TFLOPS) | 12.1898 ms (37.5 TOPS) | 6.9374 ms | 5.8012 ms (78.8 TOPS) | **6.5686 ms** | **5.7576 ms** |
| `down_dx` (3072→8192) | 4.0225 ms (56.8 TFLOPS) | 7.4056 ms (30.9 TOPS) | 3.2180 ms | 2.9755 ms (76.8 TOPS) | **3.0918 ms** | **2.9982 ms** |

2D Triton FP16 LoRA epilogue（`_epi_2d_lora`，`R=16`，`(32×128, warps=4)` vs 未融合 `epilogue + (h @ u)`）：
- `qkvo_fwd`：`0.5649 ms → 0.3871 ms`（**-31.5%**，`max_err=0.00012`）
- `upgate_fwd`：`2.9258 ms → 1.7578 ms`（**-39.9%**，`max_err=0.00024`）
- `down_dx`（H32）：`1.4278 ms → 0.6300 ms`（**-55.9%**，`max_err=0.00195`）

---

## 3. MOSS-Image 42 层端到端训练对照（T10，FP16 + GradScaler 128）

配置：`MOSS-Image-DiT-heal`，`896×1200`（`4539` tokens），LoRA rank 16/16（252 模块），`attn_mode=mem_efficient`（在 `retain_attention` 下自动调用 `sm75_fa2`），`fusion=all`，`steps=10 / warmup=3`（`block` 为 `steps=8 / warmup=2`），全部稳态步梯度有限、`scale=128→128` 零跳步。

| 运行 | 方案 | 中位 ms | CV | 分配 GiB | 预留 GiB | 首步 loss | 末步 loss | 末步 gn | 有效步 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16_retain` | Dragon FP16 + `sm75_fa2` | 4457.81 | 0.37% | 12.636 | 13.199 | 0.47207 | 0.45340 | 0.01914 | 7/7 |
| `k32_retain` | Dragon `sm75_t` + `U3` + `sm75_fa2` | 3863.84 | 0.26% | **8.263** | 9.625 | 0.47511 | 0.45630 | 0.01945 | 7/7 |
| `int_mm_retain` | `torch._int_mm` + `scratch` + H32 + SR + 126 prod | 4094.60 | 0.28% | 8.445 | 9.168 | 0.47310 | 0.45393 | 0.01842 | 7/7 |
| `cublaslt_retain` | `cuBLASLt` TN + `scratch` + H32 + SR + 126 prod | 4002.61 | 0.25% | 8.463 | 9.199 | 0.47310 | 0.45393 | 0.01842 | 7/7 |
| `int_mm_retain_flora` | `torch._int_mm` + `_epi_2d_lora` | **3816.11** | 0.32% | 8.446 | **9.031** | 0.47310 | 0.45369 | 0.02034 | 7/7 |
| **`cublaslt_retain_flora`** | **`cuBLASLt` TN + `_epi_2d_lora`** | **3699.61** | 0.43% | 8.464 | **9.062** | 0.47310 | **0.45369** | 0.02034 | 7/7 |
| `cublaslt_retain_flora_nofa2` | 同上，禁用 `sm75_fa2`（回退 SDPA） | 4811.40 | 0.22% | 8.464 | 9.062 | 0.47302 | 0.46579 | 0.07493 | 7/7 |
| `k32_block` | Dragon `sm75_t` + `block` | 5581.16 | 0.57% | **7.272** | 8.107 | 0.47500 | 0.46717 | 0.05662 | 6/6 |
| `cublaslt_block` | `cuBLASLt` TN（未融合 LoRA）+ `block` | 5538.60 | 0.27% | 7.380 | 8.225 | 0.47302 | 0.46729 | 0.06628 | 6/6 |
| **`cublaslt_block_flora`** | **`cuBLASLt` TN + `_epi_2d_lora` + `block`** | **5258.70** | 0.34% | 7.380 | **7.951** | 0.47302 | 0.46700 | 0.06312 | 6/6 |

### Profiler 关键拆解（最后 1 步 GPU 核时间）

| 组件 | `k32_retain` | `cublaslt_retain`（未融合 LoRA） | `cublaslt_retain_flora` |
| --- | ---: | ---: | ---: |
| 主干 INT8 GEMM | `jf_sm75_lora_u3` 1118.58 + `jf_sm75_fp` 594.02 = **1712.60 ms**（含 LoRA 与量化） | `cutlass_75_i8816` 846.67 + 488.69 = **1335.36 ms** | `cutlass_75_i8816` 832.83 + 490.95 = **1323.78 ms** |
| Epilogue (`INT32→FP16` + H32 + LoRA) | 已融于上行 | `_epilogue` **269.45 ms** | `_epi_2d_lora` **339.07 ms** |
| GEMM + Epilogue 小计 | **1712.60 ms** | 1604.81 ms | **1662.85 ms** |
| 独立 FP16 残差/LoRA Add | `BinaryFunctor` 106.72 ms | **`CUDAFunctor_add` 361.19 ms** | **`CUDAFunctor_add` 94.12 ms**（-267.07 ms） |
| `sm75_fa2`（fwd + bwd） | 260.21 + 579.30 + 391.82 = **1231.33 ms** | 249.49 + 558.59 + 381.13 = **1189.21 ms** | 251.62 + 562.96 + 382.52 = **1197.10 ms** |

**数值观察（待单独核查）**：使用 `sm75_fa2` 的 4 组末步 loss 落在 `0.45340`–`0.45630`（`gn≈0.019`），而走 PyTorch `mem_efficient` SDPA 的 4 组（含 `k32_block`、`cublaslt_block`、`cublaslt_block_flora` 与 `cublaslt_retain_flora_nofa2`）均落在 `0.46579`–`0.46729`（`gn≈0.057`–`0.075`）。同一注意力路径下 `cublaslt_int8` 紧密贴合参照（`sm75_fa2` 下距 FP16 仅 `+0.00029`，`mem_efficient` 下与 `k32_block` 相差 `-0.00017`），该分歧来自 `sm75_fa2` 与 PyTorch `mem_efficient` SDPA 的数值差异，而非 `cublaslt_int8`。

---

## 4. Anima 28 层交叉验证（T10，FP16 + GradScaler 128）

配置：`anima-base-v1.0`，`896×1200`（`150×112` latent），LoRA rank 32/32（196 模块，112 producer 站点），`block` 检查点，`attn_mode=mem_efficient`，`steps=12 / warmup=3`。

| 运行 | 中位 ms | CV | 分配 GiB | 预留 GiB | 首步 loss | 末步 loss | 有效步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anima_fp16` | **2440.81** | 2.12% | 5.944 | 6.252 | 0.05461 | 0.04253 | 9/9 |
| `anima_k32` (`sm75_t` + `fused_nonlinear=112`) | 3228.05 | 2.33% | 4.514 | 4.814 | 0.05482 | 0.04314 | 9/9 |
| **`anima_cublaslt_flora`** | **2468.26** | 3.78% | **4.409** | **4.797** | 0.05461 | **0.04283** | 9/9 |
| **`anima_int_mm_flora`** | **2476.98** | 0.88% | **4.378** | **4.766** | 0.05461 | **0.04289** | 9/9 |

- 在 Anima 28L（rank 32）上，`cublaslt_int8` + `_epi_2d_lora` 较 `anima_k32` 快 **`-759.79 ms`（-23.5%）**、分配/预留均更低、末步 loss 距 FP16 偏差减半（`+0.00030` vs `+0.00061`）。
- 客观边界：在 `mem_efficient` SDPA 下，Anima 28L 的 `anima_fp16` 仍比 INT8 快 **1.1%**（INT8 兑现的是 **-1.455 GiB** 显存收益而非速度），说明 Anima 在 SM75 上仍受注意力与小维度 GEMM 主导，而现行 `anima_k32` 存在明显的 rank 32 / `block` 路径退化（具体内核归因待单独 profile）。

---

## 5. 代码变更与验证边界

- `library/quantization/composable_int8/`：
  - 新增 `_cublaslt_runner.py`（缓存 handle / descriptor / algo / 32 MiB workspace，按 `atexit` 释放）；
  - 扩展 FP16 支持（`triton_gemm.py`、`vendor_gemm.py`、`tilelang_gemm.py`、`_linear.py`、`_tuning.py`、`_anima_block.py`），保持 SM86 BF16 默认行为与缓存签名完全不变；
  - `vendor_gemm.py` 新增 `cublaslt_int8_*`、`int_mm_*_lora` 与 2D Triton `_epi_2d_lora`（复用 `_fwht_rows`）；
  - `_transpose.py` 按 `cc < 8` 选择 SM75 最优 tile `(32, 128, warps=4)`。
- 验证状态：
  - 已通过：`tests/test_composable_int8_cpu.py` **69 passed**（修复了 W4 `_transpose_kernel` 测试参数及 `_fits_sm86` 别名兼容）；T10 MOSS 42L 10 臂 + Anima 28L 4 臂真机实测零 NaN / 零跳步。
  - 待验收：SM75 上长期（200–1000 步）收敛与生成质量对照；主干 `train.py` CLI 接线（目前仅在隔离分支 `codex/sm86-composable-int8`）；`anima_k32` 的 FP32 类型泄漏修复（见 §6.3）。

---

## 6. 调优轮次：`u_t` 单位步幅 + L2 驱逐策略 + `init_scale=65536` 闭环（2027-01-02）

### 6.1 `0.453` vs `0.467` 分歧根因：`init_scale=128` 触发 FP16 `dO` 下溢

抓取真实 MOSS L41 的 `(q, k, v, dO)`（`B=1, S=4539, H=24, D=128`）并与 FP32 `MATH` SDPA 逐头核对：
- 未缩放时 **`dO` 仅 `std=8.63e-9, max=1.19e-7`**（落入 FP16 非规格化区；即使 `init_scale=128` 也只有 `~1.1e-6`，远低于 FP16 最小正规数 `6.10e-5`）。
- 合成 `randn` `S=4539`（无掩码、无下溢）下 `sm75_fa2` 与 `mem_efficient` 对 FP32 误差均仅 `0.00029`–`0.00037`（含 tail）。
- 真实 L41 激活 `scale` 扫描（`rel_l2` vs FP32 `MATH`）：

| `GradScaler` scale | `mem_eff` `dq` | `sm75_fa2` `dq` | `dk` (`me / fa2`) | `dv` | `fa2_vs_me` `dq` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | **0.68555** | 0.06808 | 0.07123 / 0.00752 | 0.02170 | 0.55411 |
| 1024 | 0.13448 | 0.01507 | 0.02188 / 0.00101 | 0.00289 | 0.12830 |
| 4096 | 0.06807 | 0.00426 | 0.00749 / 0.00033 | 0.00076 | 0.06686 |
| 16384 | 0.02808 | 0.01165 | 0.00198 / 0.00083 | 0.00030 | 0.02566 |
| **65536** | **0.00710** | **0.00707** | **0.00054 / 0.00053** | **0.00026** | **0.00174** |

结论：**两个注意力内核均无 bug**；主仓 `native_precision.py` 默认 `adaptive_loss_scale=1024.0` 在真实 MOSS L41 `mem_efficient` 下仍有 `13.4%` `dq` 误差。提高至 **`init_scale=65536`** 后全程零溢出（`65536→65536`），`sm75_fa2` 与 `mem_efficient` 的 10 步 loss/gn 完全合拢。

### 6.2 `_epi_2d_lora` 调优：流式 L2 提示 + 前向 `u_t`（`[R, N]` 单位步幅）

在 `vendor_gemm.py` 中对大流式 `acc` 与 `Y` 标 `eviction_policy="evict_first"`、对小 LoRA 因子 `LH`/`LU` 标 `"evict_last"`，并将前向 `lu` 预转置为 `[R, N]` 单位步幅（`lu_rn = lu if dx else lu.t().contiguous()`），`rank <= 16` 用 `tl.dot (16, 128, 4)`、`rank > 16` 用寄存器外积 FMA `(64, 128, 8)`。微基准提升：
- `moss_qkvo_fwd`（`R=16`）：`0.3878 → 0.2474 ms`（`338.2 GB/s`, **-36.2%**）
- `moss_upgate_fwd`（`R=16`）：`2.0000 → 1.2392 ms`（`360.1 GB/s`, **-38.0%**, **99.6% T10 带宽屋顶**）
- `moss_down_dx`（`R=16, H=32`）：`0.6715 → 0.6163 ms`（`362.0 GB/s`, **100.1% T10 带宽屋顶**）
- `anima_qkv_fwd`（`R=32`）：`1.7401 → 0.4569 ms`（`338.9 GB/s` + `triton_tr 0.0841 ms`）
- `anima_mlp1_fwd`（`R=32`）：`2.3519 → 0.5751 ms`（`359.0 GB/s`, **99.3% roof** + `aten_tr 0.0592 ms`）
- `anima_mlp2_dx`（`R=32, H=32`）：`2.3600 → 0.7461 ms`（`276.7 GB/s`, **-68.4%**）

T10 `MOSS-Image 42L` 复测：

| 运行 | 中位 ms | CV | 分配 / 预留 GiB | 末步 loss | 末步 gn | `scale` | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cublaslt_retain_flora_ut_s128` | **3636.71** | 0.33% | 8.464 / **9.062** | 0.45369 | 0.02034 | 128→128 | `_epi_2d_lora` `339.07 → 279.09 ms`，较 `k32_retain` **-227.13 ms (-5.88%)** |
| **`cublaslt_retain_flora_ut_s65536`** | **3671.73** | 0.28% | 8.464 / **9.062** | **0.45384** | **0.01890** | 65536→65536 | 较 `k32_retain` **-192.11 ms (-4.97%)** |
| `cublaslt_retain_flora_ut_nofa2_s65536` | 4768.77 | 0.37% | 8.464 / 9.062 | **0.45398** | **0.02004** | 65536→65536 | 与 `sm75_fa2` loss 完全合拢，仅慢 **+1097 ms (+29.9%)** |
| `int_mm_retain_flora_ut_s65536` | 3837.13 | 0.34% | 8.446 / **9.031** | 0.45384 | 0.01890 | 65536→65536 | 纯 PyTorch `_int_mm` 亦快于 `k32_retain` |
| `cublaslt_block_flora_ut_s65536` | **5258.07** | 0.36% | 7.380 / **7.951** | **0.45837** | **0.02196** | 65536→65536 | `block` 8 步较 `k32_block` **-323.09 ms (-5.79%)** |

### 6.3 Anima 28L 调优复测与 `anima_k32` 退化根因

T10 `Anima 28L` profiler（`total_gpu_ms`）：
- `anima_fp16`：`2418.79 ms`（主干 `turing_fp16_s1688gemm` 合计 `642.14 ms`）
- `anima_k32`：`3165.78 ms` — **存在严重 FP32 类型泄漏与 DtoD 拷贝**：`jf_sm75_e8_e8_fp32` `313.15 ms` + `jf_sm75_fp_e8_fp32` `164.34 ms` + `CUDAFunctor_add<float>` `440.46 ms`（vs `87.06 ms`）+ `Memcpy DtoD` `272.67 ms` + `BinaryFunctor<float>` `249.24 ms`（vs `113.64 ms`）。
- `anima_cublaslt_flora`（`u_t` 前）：`2456.27 ms`（`cutlass_75_i8816` `407.02 ms`，`_epi_2d_lora` **`433.93 ms`**）
- **`anima_cublaslt_flora_ut`（`u_t` + FMA 后）**：**`2219.90 ms`**（`_epi_2d_lora` 降至 **`144.91 ms`，提速 `3.00×` / `-289.02 ms`！**）

Anima 28L 端到端中位步时（T10，12 步 / warmup 3，`init_scale=128`）：

| 运行 | 中位 ms | CV | 分配 / 预留 GiB | 末步 loss | 相对 FP16 | 相对 `anima_k32` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `anima_fp16` | 2440.81 | 2.12% | 5.944 / 6.252 | 0.04253 | 基线 | -24.4% |
| `anima_k32` | 3228.05 | 2.33% | 4.514 / 4.814 | 0.04314 | +32.3% | 基线 |
| **`anima_cublaslt_flora_ut`** | **2217.83** | 2.67% | **4.409 / 4.797** | **0.04283** | **`-9.1%` (-222.98 ms)** | **`-31.3%` (-1010.22 ms)** |
| **`anima_int_mm_flora_ut`** | **2227.52** | 0.87% | **4.378 / 4.766** | 0.04294 | **`-8.7%` (-213.29 ms)** | **`-31.0%` (-1000.53 ms)** |

说明：`cuBLASLt` `AlgoGetIds` 已确认返回 11 个 ID（`[6,7,11,20,21,23,39,41,64,70,71]`），但 CUDA 13 下的 `AlgoConfigSetAttribute` 枚举脚本因属性枚举偏移未通过 `AlgoCheck`（`tested=0`），故本报告不宣称 `heur_0` 为最优 cuBLASLt tile。
