# 海光 BW（`gfx936`）原生 Matrix Core / Rowwise INT8 实验与落地

> 状态：已完成（分支：`codex/hygon-dcu-dtk-sync-dev-20261231`，实测通过 42L MOSS `train.py` 端到端 30 步与 14/14 精度校验）

本页记录在 **海光 BW（`gfx936` / 80 CU / 64 GiB / DTK 26.04 / HBM 实测 `1345.6 GB/s`）** 上围绕 `v_mmac_i32_16x16x32_i8` 原生矩阵核与 `rocBLAS` INT8 后端的系统性探索、瓶颈消融与端到端实现。

## 1. 关键硅片屋顶线（`gfx936`，640 blocks × 256 thr）

| 指令 / 量化粒度 | 实测耗时 | 实测峰值 T(FL)OPS | 相对 BF16 峰值（`434.7 TF/s`） | 结论 |
| --- | ---: | ---: | ---: | --- |
| `bf16_16x16x16` (`v_mmac_f32_16x16x16_bf16`) | `0.790 ms` | `434.7 TF/s` | `1.00×` | 硬件 BF16 屋顶（`hipBLAS` 实测 `290–324 TF/s`） |
| `i8` `K=32` scaled（每 32 通道 `cvt+FMA`） | `3.996 ms` | `172.0 TOPS` | `0.40×` | **受 VALU 墙限制，物理上无法超过 BF16** |
| `i8` `K=128` scaled | `6.091 ms` | `451.3 TOPS` | `1.04×` | 75% 效率下仅与 BF16 打平 |
| `i8` `K=256` scaled | `8.896 ms` | `618.0 TOPS` | `1.42×` | 可超过 BF16 |
| `i8` `K=512` scaled | `14.493 ms` | `758.6 TOPS` | `1.75×` | 接近纯 `i8` 屋顶 |
| `i8_16x16x32_pure` | `0.964 ms` | `712.8 TOPS` | `1.64×` | `rocBLAS _int_mm` 实测达 `461–614 TOPS` |
| `i4_16x16x64_pure` (`v_mmac_i32_16x16x64_i4`) | `0.964 ms` | `1425.6 TOPS` | `3.28×` | 未来 INT4 探索空间 |
| `fp8_16x16x32` (`__builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts`) | — | — | — | **`gfx936` 编译报错：缺少 `hcu-mmop4-insts`** |

同时实测确认：
- `torch._scaled_mm`（FP8）在 `gfx936` 上不可用；
- DTK 26.04 的 `hipBLASLt` 不支持 `I8→BF16` 与 `OUTER_VEC_32F`（`GetHeuristic returned=0`），其 `I8→I32` 仅 `48–80 TOPS`；
- `rocBLAS`（`torch._int_mm`）在 `M=33, 256, 512, 1024, 4032, 4200` 均精确通过（`exact=True`），但对 `MOSS_ffn_up` 布局敏感：
  - 将 `W_q` 以 **`[K, N]` 行主序**单份存储时，`MOSS_ffn_up` 前向 `_int_mm(X, W_qt)` **`0.773 ms`**、反向 `_int_mm(dY, W_qt.T)` **`0.860 ms`**（合计 `1.633 ms` vs BF16 `3.140 ms` = **`1.92×`**，且零额外显存）。

## 2. 手写原生 `gfx936` `v_mmac_i32_16x16x32_i8` 内核演进（`MOSS_ffn_dn` `4096×3072×8192`）

| 迭代 | 关键优化 / 诊断发现 | 实测 TOPS | 相对 `jf_triton` | 相对 BF16 (`303.6 TF/s`) |
| --- | --- | ---: | ---: | ---: |
| `jf_triton` | 现有 Triton fallback（`BLOCK_K=32`） | `61.6` | `1.00×` | `0.20×` |
| V1 | 初版 `du_mma.hpp` `mmac_i32_16x16x32i8`（`max_abs_err=0`） | `77.9` | `1.26×` | `0.26×` |
| V3 | `PAD=0` + XOR，仍为 `K=32` epilogue，4 VGPR 溢出 | `88.2` | `1.43×` | `0.29×` |
| V4 | 纯 `int32` 内循环 + `ScratchSize=0`（`128×128×32`） | `169.4` | `2.75×` | `0.56×` |
| V5 | 发现 LDS 读 Bank 冲突倍增律（`BK=32/64/128` → 4/8/16-way） | `87.1` / `49.5` | — | — |
| V6 | `[K/8][M]` `uint64_t` 零读冲突布局 | `230.9` | `3.75×` | `0.76×` |
| V7 | 双向零读写冲突置换 `r_sw = r ^ (((kc>>1)&3)<<2)`（消融 `dsw` 从 `306.5 → 415.4`） | `290.6` | `4.72×` | `0.96×` |
| **V8** | **复用 `As` LDS 的 `uint4` (16B) 合并 BF16 尾声（0 `int32` HBM 往返）** | **`312.1`** | **`5.07×`** | **`1.03×`（反超 BF16）** |

## 3. 代码落地与开关

- 内核实现：`library/quantization/csrc/hip/jetfire_bw_kernels.hip`
  - 单遍寄存器缓存 `BF16→INT8` 量化（覆盖 `K≤16384`，含反向 `dY * s_w` 融合缩放）与通用 2-pass fallback；
  - `int4` 向量化 `int32→bf16` 尾声（支持可选 `bias` 与反向行缩放）；
  - 手写零读写冲突 `v_mmac_i32_16x16x32_i8` V8 内核（`128×128×64` 对齐形状启用）。
- Python 封装与懒编译：`library/quantization/_jetfire_hip_ops.py`
  - **关键护栏**：FP32 权重缩放缓冲以 `torch.int32`（`_bw_i8_scale_bits`）存储，防止模型加载后的 `.to(dtype=torch.bfloat16)` 静默截断导致越界 `VMFault`。
- 显式 opt-in 入口：`library/quantization/jetfire_wiring.py`
  - 通过环境变量 `DRAGON_BW_INT8_BACKEND=rocblas|mmac|off` 启用（默认 `off`，不影响现有 `BlockInt8Tensor` 契约与 CUDA SM75/SM86 路径）。

## 4. 校验与 42L MOSS-Image-Base `train.py` 端到端实测

- **前反向精度校验**：`rocblas` 与 `mmac` 双后端在 7 组形状（`MOSS_qkv/q_o/ffn_up/ffn_dn`、`MOSS_up_bwd (K=16384)`、`Anima_4032`、`Tiny_33x65`）共 **14/14 全部通过**：`cos_y ≥ 0.999908`、`cos_dx ≥ 0.999910`、`finite=True`、权重显存比 **`0.500×–0.501×`**（小形状 `0.531×`）。
- **真实 42L MOSS `train.py`（30 步，1MP 真实变长分桶，同窗口对照，`252` 个冻结线性层 `8.86 GB → 4.43 GB`）**：

| 配置 | `recent_s_per_step` | `end s/it` | 静态 `alloc` | 峰值 `alloc / res` | `avr_loss` | 相对原 `jf_triton` | 相对 `BF16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原 `w8a8_jetfire`（`jf_triton`） | `8.46 s` | `8.46 s/it` | `5.52 GiB` | `7.41 / 8.15 GiB` | `0.354` | `1.00×` | `0.12×` |
| `bf16_nogckpt_r2`（对照） | `1.01 s` | `1.20 s/it` | `9.95 GiB` | `30.6 / 31.8 GiB` | `0.353` | `8.38×` | `1.00×` |
| **`bw_rocblas_nogck`** | **`0.97 s`** | **`1.15 s/it`** | **`5.52 GiB`** | **`26.2 / 27.8 GiB`** | **`0.355`** | **`8.72×`** | **`1.04×` 更快 + `-4.4 GiB`** |
| `bw_mmac_nogck` | `1.00 s` | `1.20 s/it` | `5.52 GiB` | `26.2 / 27.7 GiB` | `0.355` | `8.46×` | `1.01×` + `-4.4 GiB`（注：非 128 对齐 `M≈4370` 自动走 `rocblas`） |
| **`bw_rocblas_gckpt`** | **`1.32 s`** | **`1.53 s/it`** | **`5.52 GiB`** | **`7.34 / 8.31 GiB`** | **`0.355`** | **`6.41×`** | `-76%` 峰值显存 |

## 5. 待验收边界

- `bw_mmac_nogck` 仅对 `M%128==0 && N%128==0 && K%64==0` 的切片走手写 `v_mmac` V8；真实变长分桶（如 `M≈4370`）自动回退 `rocblas`。后续可为 `mmac` 增加尾部/对齐垫片。
- 尚未跑千步收敛与双种子出图画质对比（当前已完成 30 步端到端 loss 对齐：`0.355` vs `0.353`）。
- 未覆盖 `block_swap` 与 `jetfire_fused_nonlinear` 组合（当前显式保留原路径）。
