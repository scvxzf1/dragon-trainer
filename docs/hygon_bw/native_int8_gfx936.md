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
| `bf16_rope3`（+三合一 RoPE） | `1.00 s` | `1.18 s/it` | `9.95 GiB` | `30.6 / 31.8 GiB` | `0.353` | `8.46×` | `1.01×` |
| **`bw_rocblas_fuse_lora16`**（**+硬件 `v_mmac` 融合 `LoRA(r=16)` 尾声 + 三合一 RoPE**，`fused_r16=252`） | **`0.93–0.94 s`** | **`1.11 s/it`** | **`5.52 GiB`** | **`26.2 / 27.5 GiB`** | **`0.354`** | **`9.00×–9.10×`** | **`1.08×` 更快 + `-4.4 GiB`** |
| `bw_rocblas_fuse_skip_o`（跳过 `.o`） | `0.94 s` | `1.15 s/it` | `5.82 GiB` | `26.5 / 27.8 GiB` | `0.354` | `9.00×` | `1.07×`（融合 LoRA 后 `.o` 不再倒挂） |
| `bf16_r2_fused`（BF16 + `situ v4` + `rope v3` + `residual`） | **`0.98 s`** | `1.17 s/it` | `9.95 GiB` | `30.6 / 31.8 GiB` | `0.353` | `8.63×` | `1.03×` |
| **`all_r2_no_rope`**（**+ Wave 1/2 全量 HIP 融合：`situ v4` + `lora_fwd/bwd v4_lds16` + `res` + `norm_quant` + `share_qkv`**） | **`0.85 s`** | **`1.02 s/it`** | **`5.52 GiB`** | **`25.1 / 26.4 GiB`** | **`0.354`** | **`9.95×`** | **`1.19×` 更快 + `-5.5 GiB`** |
| **`all_r2_rope_v3`**（再加 `rope v3`） | **`0.85 s`** | `1.03 s/it` | **`5.52 GiB`** | **`25.1 / 26.4 GiB`** | **`0.354`** | **`9.95×`** | **`1.19×` 更快 + `-5.5 GiB`** |
| **`all_r2_rope_v3_gckpt`**（+ `--gradient_checkpointing`） | **`1.14 s`** | **`1.32 s/it`** | **`5.52 GiB`** | **`7.34 / 8.18 GiB`** | **`0.354`** | **`7.42×`** | 较旧 `bw_rocblas_gckpt`（`1.32 s`）快 **`1.16×`（`-180 ms`）**，峰值 `-76%` |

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
- **同口径对比 GA102**：按 `bf16_eager` 等效口径，`MOSS_TRITON_FUSION`（`1.304×`）× `all_r2` INT8（`1.01 / 0.85 = 1.188×`）≈ **`1.55×`**，已逼近 GA102 的 **`1.567×`**（`1.291× × 1.214×`）。

### 4.1 深度剖析结论：为何仍停在 `~0.93–0.94 s/step`（历史基线）

- **Kineto 单步净耗时分解（42L MOSS `bw_rocblas_nogck`，`M≈4370`）**：
  - **FA2 注意力：`301.8 ms`（31.1%）** — 前向 `59.3 ms`（`165.6 TF/s`）、`dQ` `81.2 ms`（`121.2 TF/s`）、**`dK/dV` `161.3 ms`（仅 `60.9 TF/s`）**；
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

## 5. 待验收边界

- 手写原生 `v_mmac_f32_16x16x16bf16` FA2 反向 V1→V15 攻坚已完成并记录于 [fa2_bwd_gfx936.md](fa2_bwd_gfx936.md)：拆分 `dV+dK`（`3.972 ms`）已反超原厂 `flash_bwd_dk_dv`（`4.082 ms`，按完整 4-matmul 口径为 `115.0 TF/s`），但受限于无 `dQ`-only 入口，全路径（`6.336 ms`）暂慢于原厂 `5.845 ms`，故当前不合入主路径。
- `bw_mmac_nogck` 仅对 `M%128==0 && N%128==0 && K%64==0` 的切片走手写 `v_mmac` V8；真实变长分桶（如 `M≈4370`）自动回退 `rocblas`。后续可为 `mmac` 增加尾部/对齐垫片。
- 尚未跑千步收敛与双种子出图画质对比（当前已完成 30 步端到端 loss 对齐：`0.354` vs `0.353`）。
- 未覆盖 `block_swap` 与 `jetfire_fused_nonlinear` 组合（当前显式保留原路径）。
