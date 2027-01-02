# 海光 BW3000（gfx936）原生 Matrix Core / Rowwise INT8 实验与落地

> 状态：已完成（含 Wave 1–4 HIP 融合与 MOSS / Anima 1000 步 BF16 vs INT8 A/B 实测验收）
> 导航：返回 [海光 BW3000 专项引导](README.md) · 相关专题：[gfx936_dev_manual.md](gfx936_dev_manual.md) · [pareto_16_64gb_gfx936.md](pareto_16_64gb_gfx936.md) · [wave3_theory_gfx936.md](wave3_theory_gfx936.md) · [three_family_bw_validation.md](three_family_bw_validation.md)

本页记录在 **海光 BW3000（设备名 BW / `gfx936` / 80 CU / 64 GiB / DTK 26.04 / HBM 实测 `1345.6 GB/s`）** 上围绕 `v_mmac_i32_16x16x32_i8` 原生矩阵核与 `rocBLAS` INT8 后端的系统性探索、瓶颈消融与端到端实现。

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
| `bf16_rope3`（+三合一 RoPE） | `1.00 s` | `1.18 s/it` | `9.95 GiB` | `30.6 / 31.8 GiB` | `0.353` | `8.46×` | `1.01×` |
| **`bw_rocblas_fuse_lora16`**（**+硬件 `v_mmac` 融合 `LoRA(r=16)` 尾声 + 三合一 RoPE**，`fused_r16=252`） | **`0.93–0.94 s`** | **`1.11 s/it`** | **`5.52 GiB`** | **`26.2 / 27.5 GiB`** | **`0.354`** | **`9.00×–9.10×`** | **`1.08×` 更快 + `-4.4 GiB`** |
| `bw_rocblas_fuse_skip_o`（跳过 `.o`） | `0.94 s` | `1.15 s/it` | `5.82 GiB` | `26.5 / 27.8 GiB` | `0.354` | `9.00×` | `1.07×`（融合 LoRA 后 `.o` 不再倒挂） |
| `bf16_r2_fused`（BF16 + `situ v4` + `rope v3` + `residual`） | **`0.98 s`** | `1.17 s/it` | `9.95 GiB` | `30.6 / 31.8 GiB` | `0.353` | `8.63×` | `1.03×` |
| `all_r2_no_rope`（旧推荐，`--moss_triton_fusion all` 静默关闭 `rope`） | `0.85 s` | `1.02 s/it` | `5.52 GiB` | `25.1 / 26.4 GiB` | `0.354` | `9.95×` | `1.19×` 更快 + `-5.5 GiB` |
| `E_bf16_dit_all_hip_rope_v3`（同口径 BF16 + `--dit_triton_fusion all` + `rope v3`） | `0.86–0.87 s` | `1.06 s/it` | `9.95 GiB` | `30.5 / 34.0 GiB` | `0.353` | `9.78×` | 较旧 BF16（`1.01 s`）快 `-145 ms` |
| **`B_dit_all_triton_rope`**（`--moss_triton_fusion off --dit_triton_fusion all` + Triton RoPE） | **`0.74 s`** | `1.04 s/it` | `5.52 GiB` | `25.0 / 26.5 GiB` | `0.354` | `11.43×` | 解锁 RoPE 净省 `-110 ms` |
| **`M1_ctrl_rope_v3`**（**+ HIP `rope v3` 解锁命中 `86×`**） | **`0.72–0.73 s`** | **`1.01 s/it`** | **`5.52 GiB`** | **`25.1 / 26.4 GiB`** | **`0.354`** | **`11.67×`** | 较同口径 BF16 快 **`1.19×` + `-5.4 GiB`** |
| **`M3_situ_quant`**（**主推：+ `DRAGON_BW_HIP_FUSE_SITU_QUANT=1`**） | **`0.72 s`** | **`1.01 s/it`** | **`5.52 GiB`** | **`25.1 / 26.7 GiB`** | **`0.354`** | **`11.75×`** | 零额外显存全稳 **`0.72 s`** |
| `M2_cache_wt` / `M4_both_wt_situq`（+ `DRAGON_BW_INT8_CACHE_WT=1`） | **`0.72 s`** | **`1.01 s/it`** | — | `29.5 / 30.9–31.1 GiB` | `0.354` | `11.75×` | 预转置 `W_nk` 微基准省 `-6.7 ms`（`+4.4 GiB`） |
| **`D_dit_all_hip_rope_v3_gckpt`**（低显存档：`CACHE_WT=0` + `gckpt`） | **`0.95–0.96 s`** | **`1.16 s/it`** | **`5.52 GiB`** | **`7.29 / 8.13 GiB`** | **`0.354`** | **`8.91×`** | **比旧无重算 BF16（`1.01 s`）更快且少 `-76%` 显存** |

### 4.1 深度剖析结论：为何仍停在 `~0.93–0.94 s/step`（历史基线）

- **Kineto 单步净耗时分解（42L MOSS `bw_rocblas_nogck`，`M≈4370`）**：
  - **FA2 注意力：`301.8 ms`（31.1%）** — 前向 `59.3 ms`（`165.6 TF/s`）、`dQ` `81.2 ms`（`121.2 TF/s`，按完整 3-matmul `352.0 GFLOP` 口径为 `182.1 TF/s`）、**`dK/dV` `161.3 ms`（原早期按半量 FLOP 口径记为 `60.9 TF/s`；按完整 4-matmul `469.3 GFLOP` 口径复核实为 `115.0 TF/s`，详见归档 [fa2_bwd_gfx936.md](../../_archive/docs/hygon_bw/fa2_bwd_gfx936.md)）**；
  - `_int_mm`（42 层冻结基座）：`166.4 ms`（`17.2%`，较 BF16 `283.0 ms` 快 **`1.70×`**）；
  - LoRA `aten::mm`（1511 次）：`71.7 ms`（`7.4%`）；未融合 `add/mul/cat`：`65.9 + 39.1 + 32.2 = 137.2 ms`；
  - `RMSNorm` 前反向：`59.8 ms`；`BW_I8_Epilogue`：`49.1 ms`；`BW_I8_Quant`：`31.4 ms`。
- **已验证并淘汰的路线**：
  - `torch.addmm` 融合 LoRA：`ffn_up` `0.471 → 0.502 ms`（倒退 6%）；
  - `flash_attn_2_cuda.so` 隐藏环境变量（`force_blockm128/64`、`FWD_PREFETCH`、`prefix_cache_force_use_128`）：均不影响 `dK/dV` 反向（恒为 `5.846 ms`）；
  - DTK `flash_attn_triton`：`VMFault` 崩溃；自写 Triton 3.3 `dK/dV` 扫参：全部仅 `1.7–6.9 TF/s`（DTK Triton 3.3 未将 `tl.dot` 降级至 `gfx936` `v_mmac`）；
  - 标量 FMA 版 `k_epi_lora_tiled2`：`92.9 ms`（受 VALU 限制，改用 `v_mmac_f32_16x16x16bf16` 后降至 **`47.0 ms`**，`1.52×` 胜出 `71.5 ms` 分离版）。
- **已验证并保留的两项优化**：
  - `library/models/moss_image/math.py` 三合一 `fused_qknorm_rope_cos_sin(..., q_weight, k_weight)`：真实 `_Block` `22.152 → 21.021 ms/层`（42L 净省 `47.5 ms`，`cos=0.999996`）；
  - `bw_epilogue_i32_bf16_lora16`（硬件 BF16 `v_mmac` + LDS 合并写）：`y/dx/d_down/d_up` 四张量校验全 **`cos=1.000000`**，端到端 `252/252` 全命中。

### 4.2 Wave 1–2 多路 Codex HIP 融合迭代（2026-12-31）

通过 5 个独立隔离工作树（`bw-fuse-situ`、`bw-fuse-rope`、`bw-fuse-lora-bwd`、`bw-fuse-norm-quant`、`bw-mmac-tail`）并发交付与 R2 迭代，全部通过真卡校验（`cos ≥ 0.99999`）并按实测择优合入：

| 算子（MOSS `M=4370`，42L 口径） | 原始基线 | R1 最佳 | **R2 最佳（已接线）** | 加速比 | ×42 层净省 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `SiTU-GLU` fwd+bwd（`bw_situ_kernels.hip`） | `1.048 ms` | `hip_v2` `0.809 ms` | **`hip_v4` `0.234 + 0.331 = 0.564 ms`** | **`1.86×`** | `-20.3 ms` | `LDS=0` / `Scratch=0`，`75.4%` HBM 屋顶（bwd `80.7%`） |
| `QKNorm+RoPE` fwd+bwd（`bw_rope_kernels.hip`） | `1.127 ms`（`bhsd` `1.231`） | `v2` `0.475 ms` | **`v3` `0.217 + 0.243 = 0.460 ms`** | **`2.45×`** | `-28.0 ms` | 支持 `bshd`/`bhsd`；可训 bwd `2.641 → 0.330 ms`（`8.0×`） |
| `LoRA16` FWD epilogue（`bw_lora_epilogue_kernels.hip`） | `1.121 ms` | `v3_lds8` `1.119 ms` | **`v4_lds16` `0.837 ms`** | **`1.34×`** | `-11.9 ms` | `64×128` 两段复用 `12.8 KB` LDS（4 CTA/CU） |
| `LoRA16` BWD epilogue（`bw_lora_epilogue_kernels.hip`） | `1.189 ms` | `bwd_v3_lds8` `0.672 ms` | **`bwd_v4_lds16` `0.632 ms`** | **`1.88×`** | `-23.4 ms` | 融合 `c_i32*s + d_lx@dw`（`12.3 KB` LDS） |
| `norm_mod_fwd+quant` / `res_gate_norm_mod_fwd+quant` | `0.205 / 0.237 ms` | **`0.145 / 0.191 ms`** | 同 R1（反向保留 Triton） | **`1.41× / 1.24×`** | `-4.4 ms` | 同步消除 Q/K/V 3 次重复 `quant`（`cos=1.000000`） |
| `residual_fwd / bwd` | `0.107 / 0.060 ms` | **`0.064 / 0.055 ms`** | 同 R1 | **`1.67× / 1.10×`** | `-2.0 ms` | `cos=1.000000` |
| *淘汰项*：`bw-mmac-tail`（`12 VGPR spill`） | `rocBLAS` `0.236–1.433 ms` | `0.431–1.913 ms` | 未合入 | `0.50–0.94×` | — | 诚实淘汰 |
| *淘汰项*：`HIP norm_mod_bwd` / `res_gate_norm_mod_bwd` | Triton `0.100 / 0.129 ms` | `0.122 / 0.181 ms` | 未启用 | `0.72–0.82×` | — | 反向保留 Triton `_norm_mod_bwd_dx` |

- **单层真实 MOSS `_Block` 消融（`M=4370`, 冻结 `norm/mod`）**：`baseline d58fb494` `18.797 ms` → **`ALL_R2_FUSED` `17.064 ms`（`1.102×`, `×42` 净省 `72.8 ms`）**，`cos_y=0.999999`、`cos_dx=0.999985`、`min_lora_g=0.999001`、`finite=True`；`k_bw_quant_rw_1pass<256, false>`（原 6 次）清零；`FA2 + _int_mm + LoRA epilogue + LoRA BF16 mm` 现占整层设备时间的 **`81.3%`**。
- **真实 42L `train.py` 15 步逐开关二分**：`A_ctrl` `0.94 s` → `B_situ` `0.92 s`（`-20 ms`）、`C_rope` `0.94 s`、`D_lfwd` `0.93 s`（`-10 ms`）、`E_lbwd` `0.91 s`（`-30 ms`）、`F_normq` `0.90 s`（`-40 ms`, `-1.0 GiB`）。
- **启用环境变量**（全部 opt-in，零影响默认/CUDA 路径）：
  `DRAGON_BW_INT8_BACKEND=rocblas DRAGON_BW_INT8_FUSE_LORA=1 DRAGON_BW_INT8_FUSE_LORA_BWD=1 DRAGON_BW_HIP_LORA_FWD_VARIANT=v4_lds16 DRAGON_BW_HIP_LORA_BWD_VARIANT=v4_lds16 DRAGON_BW_HIP_FUSE_SITU=1 DRAGON_BW_HIP_SITU_VARIANT=v4 DRAGON_BW_HIP_FUSE_ROPE=1 DRAGON_BW_HIP_ROPE_VARIANT=v3 DRAGON_BW_HIP_FUSE_RESIDUAL=1 DRAGON_BW_HIP_FUSE_NORM_QUANT=1 DRAGON_BW_HIP_SHARE_QKV_QUANT=1`。
- **同口径对比 GA102**：按 `bf16_eager` 等效口径，`MOSS_TRITON_FUSION`（`1.304×`）× `M3_situ_quant`（`1.01 / 0.72 = 1.403×`）≈ **`1.83×`**，已显著超过 GA102 的 **`1.567×`**（`1.291× × 1.214×`）。

### 4.3 Wave 3–4 关键突破：解锁 `rope_v3`（`-125 ms`）+ `situ_quant` + `CACHE_WT` + Anima 迁移（2026-12-31）

1. **核心根因发现**：`library/training/model_loading.py:215-225` 的 `resolve_moss_fusion_args` 在 `--moss_triton_fusion all` 时按既有契约（见 `tests/test_dit_triton_fusion_wiring.py:297-314`）将 `dit_triton_fusion` 设为 `"norm,act"`，导致过往所有 MOSS `train.py` 跑次里 `rope_fusion_enabled()` 均为 `False`（整步 Kineto 实锤：`rope_kernel_v3` 命中 **`0`** 次，PyTorch `_fused_rms_norm` `30.21 ms` + `_fused_rms_norm_backward` `29.98 ms` + `CatArrayBatchedCopy` `32.67 ms` + `aten::mul` `30.97 ms` 合计 **`~124 ms/step`**）。
   - **零侵入正确用法**：传入 **`--moss_triton_fusion off --dit_triton_fusion all`**（配合 `DRAGON_MOSS_HIP_TRITON_FUSION=1 DRAGON_BW_HIP_FUSE_ROPE=1 DRAGON_BW_HIP_ROPE_VARIANT=v3`）。复测 Kineto：`rope_kernel_v3` 命中 **`86`** 次（`15.92 ms`），`_fused_rms_norm` 降至 `0.19 ms`、`cuComputeGradInput` 清零、`CatArrayBatchedCopy` 降至 `0.21 ms`，端到端墙钟 **`850 ms → 724.5 ms`**（`-125 ms/step`）。
2. **`_int_mm` 反向预转置 `W_nk`（`DRAGON_BW_INT8_CACHE_WT=1`）**：逐投影剖析确认 `0.485 ms` 慢核为 `ffn_down` 反向（非对齐问题，前向 `K=8192` 已达 `650.3 TOPS`），且全 6 投影改用连续 `W_nk [N, K]`（`Ailk`）均显著快于 `Wq.T`（`Alik`）：`M=4370` 净省 **`-6.7 ms/42L`**、`M=8740` 净省 **`-11.7 ms/42L`**（额外 `+4.43 GiB` 显存，低显存 `gckpt` 档建议保持关闭）。
3. **融合 `SiTU-GLU + rowwise INT8 quant`（`DRAGON_BW_HIP_FUSE_SITU_QUANT=1`）**：新增 `bw_situ_quant_kernels.hip` / `bw_hip_situ_quant.py`（`threads=256, emit_y=True`），真卡逐位精确（`cos_y=1.000000000`、`q_diff=0`、`max_abs_s=0`），`M=4200, K=8192` `0.317 → 0.269 ms`（**`1.177×`, `-2.0 ms/42L`**），MOSS 端到端全稳 `0.72 s/step`（`25.1 / 26.7 GiB`）。
4. **诚实记录与边界**：
   - MOSS `--train_batch_size 2` 须按分辨率与分桶口径区分：早期变长桶组合下曾测得 `2.69 s/step`（`1.345 s/img`, `46.7 / 49.0 GiB`），显著慢于 `bs=1`（`0.72 s/img`），且 `1.5MP` 固定桶 `bs=2 off` 会 OOM（`61.3 / 63.4 GiB`）；但在后续固定 `1MP`（`1024×1024`）Pareto 全量采集（见 [pareto_16_64gb_gfx936.md](pareto_16_64gb_gfx936.md)）中，`bs=2 off` 实测达 **`1.34 s/step`（`1.493 img/s`, `45.7 / 52.6 GiB`）**，微幅领先 `bs=1 off`（`1.47 img/s`, `26.9 GiB`），且修复 Bug #2 后的 `bs=2 retain_attention` 达 **`1.77 s/step`（`1.13 img/s`, `9.0 / 11.5 GiB`）** 为 `≤16 GiB` 档最优。因此不再一刀切淘汰 `bs=2`：变长桶与 `1.5MP` 保持 `bs=1`，严格 `1MP` 固定桶可按显存预算选用 `bs=2 off` 或 `bs=2 retain_attention`。
   - `bw-w3-bhsd-vo` 实测 `B=2` **`GO`**（`-6.3 ms/42L`）、`B=1` **`NO-GO`**（HIP 转置 `0.095 ms` 慢于 PyTorch `0.055 ms`），暂不合入主路径（保留于独立实验线 `bw-w3-bhsd-vo`）。
   - `probe_bw_qkv_lora.py` 显示 Q/K/V `d_down` 融合 `0.098 → 0.045 ms`（`2.188×`, `-2.2 ms/42L`），`stack_sum` 淘汰（`0.918 ms`），审计见归档 [w3_intmm_lora_audit.md](../../_archive/docs/hygon_bw/w3_intmm_lora_audit.md)。
5. **Anima 28L 真实 `train.py` 端到端迁移实测（`bs=2`, `4200 tok`, `fused_r16=196`）**：审计见归档 [anima_bw_int8_audit.md](../../_archive/docs/hygon_bw/anima_bw_int8_audit.md)。
   - 单层真卡 `bench_anima_bw_int8.py`：4 档 `M` 全部 `accuracy_passed=True`、`kernel_counts_passed=True`（`cos_y=0.999991`, `cos_dx=0.999987`, `min_lora_g=0.99958`），提速 `1.054×–1.062×`。
   - 真实 28L `train.py` 30 步（`--dit_triton_fusion norm,act,rope` + `rope v3`）：
     - 历史 `compiled_nogckpt_bs2`：`0.825 s/step`（`2.43 img/s`）| `32.03 / 34.14 GiB`
     - `A_bf16_eager_bs2`：`0.78 s/step`（`2.56 img/s`）| `27.7 / 28.2 GiB` | `avr_loss=0.0991`
     - **`A1_int8_norm_act_rope_wt_bs2`**：**`0.72 s/step`（`2.78 img/s`，较历史编译版 `+14.4%` 且 `-4.2 GiB`）** | `27.8 / 28.1 GiB` | `avr_loss=0.0931`
     - `D_bf16_eager_bs2_gckpt`：`1.03 s/step` | `6.26 / 6.39 GiB`
     - **`A2_int8_norm_act_rope_wt_bs2_gckpt`**：**`0.95 s/step`（`1.08×` vs BF16 `gckpt`）** | `6.38 / 6.65 GiB` | `avr_loss=0.0931`
   - *注*：1000 步 BF16 vs INT8 A/B 实训与冷启出图复核已补齐（见 §4.4 `kayou_anima_1000_ab`），上述 `avr_loss` 偏移已由 [wave3_theory_gfx936.md](wave3_theory_gfx936.md) 证毕为 CPU vs CUDA 初始化 RNG 分叉（与 INT8 算子精度无关）；若使用 T-LoRA 动态掩码须关闭 `DRAGON_BW_INT8_FUSE_LORA`（见归档审计文档风险项）。
6. **Anima 28L Wave 2 / 2.5 非 FA2 收口（`0de952c6`）**：详见归档 [anima_bw_opt_wave2_plan.md §5](../../_archive/docs/hygon_bw/anima_bw_opt_wave2_plan.md#5-真卡实测收口wave-2--wave-25gfx936--dtk-2604)。
   - `unbind(-3) → chunk(N, -3) + squeeze(-3)` 清零 `CatArrayBatchedCopy_contig`（`56 → 0` 次/步，真实 Block `bwd −167.6 µs/层 ≈ −4.69 ms/28L`）。
   - 新增 opt-in `GELU+quant` 混合路径（`DRAGON_BW_ANIMA_GELU_QUANT=1`，逐位精确，ATen 反向）与居中 `LayerNorm+quant` 混合路径（`DRAGON_BW_ANIMA_LN_QUANT=1`，`M≤4224 && frozen` 走 HIP bwd，其余走 Triton `_norm_mod_bwd_dx`）。
   - 真实 28L `train.py`（`bs=2`, `kayou_42`）：`A0_ctrl 0.729 s` → `W25_chunk_only 0.719 s` / `W25_ln_q 0.718 s` / `W25_gelu_ln_q 0.719 s`（`27.7 / 34.5 GiB`，同窗 loss 完全一致）。

### 4.4 千步同窗收敛与冷启出图 A/B 验收（MOSS & Anima）

在 `kayou_42` 真实变长分桶下完成了 MOSS 与 Anima 的 **1000 步 BF16 vs `rocBLAS INT8` 同窗对照**、在线推理/T-LoRA 护栏校验与 `eval_fixed` 冷启出图对比：

| Run ID（数据集 / `bs`） | 对照臂 | 稳态 `recent_s_per_step` | `end it/s` | 峰值 `alloc / res` (GiB) | 1000 步 `avr_loss` | 核命中 / 护栏 | `eval_fixed` 冷启对照（`bf16_1000 vs bw_1000`） |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **`20261231_kayou_moss_1000_ab`**（MOSS, `kayou_42`, `bs=1`） | `BF16` (`moss_bf16_1000`) | `0.78–0.79 s` | `1.23 it/s` | `29.6 / 39.6` | `0.521` | — | `1024×1024`, 24 步, `CFG=3.0`, `shift=5.0`, `seed=42`：<br>`p1_neutral`：`MAE=17.91`, **`PSNR=18.05 dB`**, **`corr=0.8746`**（`@500`: `18.25 dB / 0.8836`）<br>`p2_dark`：`MAE=10.79`, **`PSNR=22.40 dB`**, **`corr=0.9226`**（`@500`: `23.36 dB / 0.9398`） |
| **`20261231_kayou_moss_1000_ab`**（MOSS, `kayou_42`, `bs=1`） | **`INT8` (`moss_bw_speed_1000`)** | **`0.66–0.68 s`** | **`1.43 it/s`** | **`24.2 / 27.9`**（`-11.7 GiB`） | **`0.522`**（`Δ=+0.001`） | `fused_r16=252`；`gpu_guard` **`LIVE_GPU_GUARD_PASS=True`**（`eval_layer_vs_lora_max=0.000000`） | 同上（相对 Base 偏移幅度一致：`p1 corr=0.5316 vs 0.5357`、`p2 corr=0.6287 vs 0.6397`） |
| **`kayou_anima_1000_ab`**（Anima, `kayou_42`, `bs=2`） | `BF16` (`anima_bf16_1000`) | `0.78 s` | `1.24 it/s` | `27.7 / 28.2` | `0.221` | — | `896×1152`, 24 步, `CFG=4.0`, `shift=3.0`, `seed=42`（10 图全过）：<br>`p1_neutral`：`MAE=18.36`, **`PSNR=19.06 dB`**, **`corr=0.6129`**<br>`p2_dark`：`MAE=8.55`, **`PSNR=23.81 dB`**, **`corr=0.9447`** |
| **`kayou_anima_1000_ab`**（Anima, `kayou_42`, `bs=2`） | **`INT8` (`anima_bw_speed_1000`)** | **`0.69–0.72 s`** | **`1.30 it/s`** | `27.7 / 34.5` | `0.171` *(见下)* | `fused_r16=196`（`bw_rocblas_rowwise`） | 同上（10 图均 `finite=true`，`p1 clip_hi` 均由 `10.46%` 压至 `0.01%–0.06%`） |

> **Anima 千步 `avr_loss`（`0.221 vs 0.171`）根因互证**：该差异并非 `bw_rocblas_rowwise` 量化数值偏差，已由 [wave3_theory_gfx936.md](wave3_theory_gfx936.md)（`20270101_wave3_followup`）实证为 `requires_post_apply_packing("w8a8_jetfire")` 导致 `_load_anima_dit` 在 CPU 而非 CUDA 初始化、进而触发 `lora_down` 初始化与噪声/时间步采样 RNG 分叉所致（同张量前向对齐 `Δloss=+0.000215`、`cos=0.999889`）。

## 5. 待验收边界

- 手写原生 `v_mmac_f32_16x16x16bf16` FA2 反向 V1→V15 攻坚已完成并归档于 [fa2_bwd_gfx936.md](../../_archive/docs/hygon_bw/fa2_bwd_gfx936.md)：拆分 `dV+dK`（`3.972 ms`）已反超原厂 `flash_bwd_dk_dv`（`4.082 ms`，按完整 4-matmul 口径为 `115.0 TF/s`），但受限于无 `dQ`-only 入口，全路径（`6.336 ms`）暂慢于原厂 `5.845 ms`，故当前不合入主路径。
- `bw_mmac_nogck` 仅对 `M%128==0 && N%128==0 && K%64==0` 的切片走手写 `v_mmac` V8；真实变长分桶（如 `M≈4370`）自动回退 `rocblas`。后续可为 `mmac` 增加尾部/对齐垫片。
- MOSS 与 Anima 已完成 1000 步 BF16 vs INT8 A/B 收敛与冷启出图验证（见 §4.4，`20261231_kayou_moss_1000_ab`、`kayou_anima_1000_ab`），MOSS 另完成 `20270101_luke_moss_bw_1000` 千步实训（见 [three_family_bw_validation.md](three_family_bw_validation.md)）；`krea2_raw` / `z_image` / `qwen_image_2_1` 当前已完成 200 步 LoRA 冷启对比与 12 步同种子精度校验（见 [wave3_theory_gfx936.md](wave3_theory_gfx936.md)），千步长程 A/B 留作按需补测。
- 未覆盖 `block_swap` 与 `jetfire_fused_nonlinear` 组合（当前显式保留原路径）。
