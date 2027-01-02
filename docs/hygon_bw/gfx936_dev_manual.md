# 海光 BW3000（gfx936）指令规范与内核开发手册

> 状态：活跃维护（基于 DTK 26.04 `/opt/dtk/include/du_mma.hpp` 与本仓实测汇总；适用海光 BW3000 / `gfx936` / 80 CU / 64 GiB HBM）
> 导航：返回 [海光 BW3000 专项引导](README.md) · 相关专题：[environment.md](environment.md) · [native_int8_gfx936.md](native_int8_gfx936.md) · [pareto_16_64gb_gfx936.md](pareto_16_64gb_gfx936.md) · [three_family_bw_validation.md](three_family_bw_validation.md)

本手册将散落在各篇实测报告中的 **海光 BW3000（设备名 BW / `gfx936`）** 硬件指令边界、HIP/Triton 编写铁律、已知淘汰/暂缓路线与核验收流程收口为一页式参考。环境锁定与安装见 [environment.md](environment.md)，一键启动见 [scripts/hygon_bw/README.md](../../scripts/hygon_bw/README.md)，完整实验原始数据见 [native_int8_gfx936.md](native_int8_gfx936.md)、归档 [fa2_bwd_gfx936.md](../../_archive/docs/hygon_bw/fa2_bwd_gfx936.md) 与 [three_family_bw_validation.md](three_family_bw_validation.md)。

---

## 1. `du_mma.hpp` 指令集真相（`__gfx936__` vs `__gfx938__`）

海光 BW 公开网页无完整 ISA 手册，本机 DTK 26.04 的 `/opt/dtk/include/du_mma.hpp` 与 `/opt/dtk/dcc/include/wmma.h` 是事实上的官方指令接口定义。实测第 50–123 行明确划出两代架构边界：

| 宏定义 | `__gfx936__`（海光 BW，可用） | `__gfx938__`（新一代，BW 不可用） | 备注 |
| :--- | :--- | :--- | :--- |
| `__DU_MMA_F32_16x16x4F64` | `__builtin_amdgcn_mmac_f64_16x16x4f64_vstep` | `__builtin_hcu_mmac_16x16x4_f64_vstep_lts` | FP64 |
| `__DU_MMA_F32_16x16x4F32` | `__builtin_amdgcn_mmac_f32_16x16x4f32` | `__builtin_hcu_mmac_16x16x4_f32_vstep_lts` | FP32 |
| `__DU_MMA_F32_16x16x8F32` | `__builtin_amdgcn_mmac_f32_16x16x8f32` | `__builtin_hcu_mmac_16x16x8_f32_lit_lts` | FP32 |
| `__DU_MMA_F32_16x16x8TF32` | `__builtin_amdgcn_mmac_f32_16x16x8tf32` | `__builtin_hcu_mmac_f32_16x16x8_tf32_lit_lts` | TF32 |
| `__DU_MMA_F32_16x16x16F16` | `__builtin_amdgcn_mmac_f32_16x16x16f16` | `__builtin_hcu_mmac_f32_16x16x16_f16_lit_lts` | FP16 |
| `__DU_MMA_F32_16x16x16BF16` | `__builtin_amdgcn_mmac_f32_16x16x16bf16` | `__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts` | BF16 主力 |
| `__DU_MMA_I32_16x16x32I8` | `__builtin_amdgcn_mmac_i32_16x16x32i8` | `__builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts` | **INT8 主力** |
| `__DU_MMA_I32_16x16x32U8` | `__builtin_amdgcn_mmac_i32_16x16x32u8` | `__builtin_hcu_mmac_i32_16x16x32_u8_lit_clamp_lts` | UINT8 |
| `__DU_MMA_I32_16x16x64I4` | `__builtin_amdgcn_mmac_i32_16x16x64i4` | `__builtin_hcu_mmac_i32_16x16x64_i4_lit_clamp_lts` | 未来 INT4 |
| `__DU_MMA_I32_16x16x64U4` | `__builtin_amdgcn_mmac_i32_16x16x64u4` | `__builtin_hcu_mmac_i32_16x16x64_u4_lit_clamp_lts` | 未来 UINT4 |
| `__DU_MMA_F32_16x16x32_{FP8,BF8}_{FP8,BF8}` | **不存在（报错缺 `hcu-mmop4-insts`）** | `__builtin_hcu_mmac_f32_16x16x32_*_lit_lts` | **BW 禁用 FP8** |

---

## 2. 硅片实测屋顶线（`gfx936`，80 CU，HBM `1345.6 GB/s`）

| 口径 / 指令 | 实测峰值 | 相对 BF16 硬件屋顶 | 工程结论 |
| :--- | ---: | ---: | :--- |
| `hipBLAS` BF16 `4096³` | `290–324 TF/s` | `0.67–0.75×` | 原生 BF16 与 FP16 等速（`~320 TF/s`） |
| `v_mmac_f32_16x16x16_bf16` | `434.7 TF/s` | `1.00×` | BF16 理论屋顶 |
| `i8` `K=32` 块缩放（`cvt+FMA`） | `172.0 TOPS` | `0.40×` | **受 VALU 墙限制，物理上不如 BF16** |
| `i8` `K=128` 块缩放 | `451.3 TOPS` | `1.04×` | 仅与 BF16 打平 |
| `i8` `K=256 / 512` 块缩放 | `618.0 / 758.6 TOPS` | `1.42× / 1.75×` | 超过 BF16 |
| `i8` 纯 `16×16×32`（`rowwise`） | `712.8 TOPS` | `1.64×` | **`rocBLAS _int_mm` 实测 `461–614 TOPS`（前向 `K=8192` 可达 `650.3 TOPS`）** |
| 手写 `v_mmac_i32_16x16x32_i8` V8 | `312.1 TOPS` | `0.72×` | 反超 `jf_triton` (`61.6`) **`5.07×`** 与 BF16 (`303.6`)，但慢于 `rocBLAS` |
| `i4` 纯 `16×16×64` | `1425.6 TOPS` | `3.28×` | 潜在 INT4 探索空间 |

### 2.1 实测未公开硅片硬事实（源自归档 [fa2_bwd_gfx936.md](../../_archive/docs/hygon_bw/fa2_bwd_gfx936.md)）

1. **`16 KiB LDS` 4 CTA/CU 并发悬崖（`hipcc -Rpass-analysis` 误报）**：编译器对 `220–255 VGPRs` 统一报告 `Occupancy: 1 wave/SIMD`；但同代码、同 `220 VGPRs`、`0 spill` 仅改 `__shared__` 大小的受控实测证实，该区间真实并发由 LDS 严格决定：
   - `> 32 KiB`（如 `33,024 B`，仅多 `256 B`）：`1 CTA/CU`，触发 **`2.07×` 性能悬崖**；
   - `≤ 32 KiB`（`32,768 B`）：`2 CTAs/CU`（提速 `1.44×`）；
   - **`≤ 16 KiB`（`16,384 B`）：`4 CTAs/CU`**（再快 `1.44×`，`dV/dK/dQ` 全面达最优）。
   - 同时 `__launch_bounds__(256, minBlk > 1)` 会诱导 `hipcc` 按错误的 256-VGPR/SIMD 上限截断寄存器（触发 `484–702` VGPR 溢出）；重寄存器手写核应始终使用 **`__launch_bounds__(256, 1)` 并手动控 LDS `≤ 16,384 B`**。
2. **`global_atomic_add_f32` `240 GB/s` 封顶 + 无 `pk_add_bf16`**：`atomicAdd` 与 `unsafeAtomicAdd`（`-munsafe-fp-atomics`）均编译为 `global_atomic_add_f32`，在 L2（`2.24 MB`）与全头 HBM（`53.7 MB`）均封顶 **`240.0 GB/s`**；`global_atomic_pk_add_bf16` 在 `gfx936` 编译报错 `instruction not supported on this GPU`。因此 5-matmul 融合 `dK+dV+atomic dQ`（约 `3.7 GB` 原子写，含争用实测 `69.77 ms`）物理不可行。

---

## 3. 编写 HIP / Triton / PyTorch 代码的 10 条铁律

1. **禁止用 `major >= 8` 判定 NVIDIA Ampere+**：`gfx936` 的 `get_device_capability()` 返回 `(9, 3)`。统一使用 `library/runtime/device_backend.py`（`is_rocm_backend()`、`device_supports_native_bf16()`、`device_supports_cudnn_attention()`、`device_supports_tf32()`、`is_wavefront64()`）。
2. **SDPA 必须显式护卫**：DTK `torch 2.9.0` 的 `flash_sdp_enabled()` / `mem_efficient_sdp_enabled()` / `cudnn_sdp_enabled()` 均虚高返回 `True`。任何直接调 `F.scaled_dot_product_attention` 的路径必须包裹 `sdpa_backend_context("torch")`，否则报 `No matching libraries found for flash_attn_2_cuda*.so`。
3. **FA2 调用优先走本仓 `networks.attention_dispatch`**：远端 `flash_attn 2.6.1` 提供 `flash_attn_func` / `flash_attn_varlen_func`，但缺 Diffusers `0.38.0` 检查的 `_wrapped_flash_attn_backward`。如 `z_image` 已实证：切回 `attention_dispatch` 后提速 **`4×–5×`**。
4. **Triton 锁死 `3.3.0` + `hip.libdevice`**：`triton 3.5.1` 生成 LLVM 18/19 `nuw` IR，在 DTK 26.04（LLVM 17）直接段错误。数学函数必须从 `triton.language.extra.hip.libdevice` 导入，不得硬编码 `cuda.libdevice`；新模型族的 `eager_fusion.py` 探测 `hip.libdevice`，不要直接 `if is_rocm_backend(): return None`。
5. **FP32 缩放缓冲必须用 `torch.int32` 位存储**：如 `_bw_i8_scale_bits`，防止模型加载后 `.to(dtype=torch.bfloat16)` 将 FP32 scale 静默截断为 BF16 导致越界 `VMFault`。
6. **AMP `autocast` 下对齐 `F.linear` 输出 dtype**：自定义 `autograd.Function` 在 `autocast` 下需通过 `_bw_output_dtype(x)` 返回目标 dtype（修复 `fp32 LayerNorm -> bf16 linear -> flash_varlen` 崩溃）。
7. **LDS 读写 bank 冲突、16 KiB 并发门槛与 wave64**：`warp_size=64` 下 `BK=32/64/128` 易触发 4/8/16-way 读冲突；手写 `mmac` 必须使用 `[K/8][M]` `uint64_t` 或 XOR swizzle（`r_sw = r ^ (((kc>>1)&3)<<2)`），避免 VGPR 溢出（保持 `ScratchSize=0`），重寄存器核遵循 `__launch_bounds__(256, 1)` + LDS `≤ 16,384 B`（见 §2.1）。
8. **容器 cgroup 内存是硬天花板**：宿主机 `free -h` 可能显示 `503 GiB`，必须读取 `/sys/fs/cgroup/memory.max`（当前容器硬上限 **`59.0 GiB`**）。大模型加载一律使用 `init_empty_weights(include_buffers=False)` + `load_state_dict(..., assign=True)`（`krea2_raw` TE 实测 **`279.96 s → 21.74 s`、`19.9 → 10.9 GiB`、逐位一致**）。
9. **全量微调导出 `isfinite` 必须在 GPU 做**：先 `.cpu()` 再分块检查 `isfinite` 会在 12 核容器触发数千次 OpenMP 屏障耗时十余分钟；默认 `verify=True` 只校验 safetensors 头部与精确字节布局。
10. **分配器与环境变量清理**：启动训练前保持 `ANIMA_EXPANDABLE_SEGMENTS=0`（HIP 下不启用 `expandable_segments`），对照实验前清空残留 `DRAGON_JETFIRE_K128_BLOCKS` / `DRAGON_BW_INT8_SKIP`；MOSS 必须传 `--moss_triton_fusion off --dit_triton_fusion all` 防止静默关闭 `rope_v3`。

---

## 4. `CACHE_WT=1` 权衡表（预转置 `W_nk [N, K]`）

| 模型族 | 额外显存 | 步时收益 | 推荐默认值 |
| :--- | ---: | :--- | :---: |
| `anima` (`bs=2`) | `+~2.2 GiB` | 净省显著，含入默认 `anima` 档 | **开 (`1`)** |
| `moss_image` (`bs=1`) | `+4.4 GiB` | 微基准 `-6.7 ms/42L`，端到端持平 `0.72 s` | 关 (`0`) |
| `krea2_raw` (`B2_nogckpt`) | `+11.3 GiB` (`45.7 → 57.6 GiB`) | 严格 `1MP` 固定桶 `1.34 s`；变长桶大桶易 OOM（`47.67 GiB alloc`） | **变长桶推 `scope=all` + `WT=0`；`WT=1` 仅限严格 `≤1MP` 固定桶** |
| `qwen_image_2_1` (`B2_nogckpt`) | `+6.5 GiB` (`31.4 → 38.1 GiB`) | 仅省 `7 ms`，步时持平 `0.80 s` | 关 (`0`) |
| `z_image` (`B2_flash_nogckpt`) | `+5.0 GiB` (`36.1 → 41.1 GiB`) | `0.72 → 0.71 s`（`+1.4%`） | 按显存选开 |

---

## 5. 已实测淘汰与暂缓路线（避免重复踩坑）

- **`torch._scaled_mm` / FP8（淘汰）**：`gfx936` 无 `hcu-mmop4-insts`，不可用。
- **DTK 26.04 `hipBLASLt` INT8（淘汰）**：`I8→BF16` 启发式返回 0，`I8→I32` 仅 `48–80 TOPS`。
- **`jf_triton` `BLOCK_K=32` / 自写 Triton `dK/dV`（淘汰）**：DTK Triton 3.3 未将 `tl.dot` 降级至 `v_mmac`（`dK/dV` 仅 `1.7–6.9 TF/s`）。
- **DTK `flash_attn_triton`（淘汰）**：触发 `VMFault` 崩溃。
- **标量 FMA LoRA epilogue / `bw-mmac-tail` / `torch.addmm` 融合 LoRA（淘汰）**：`bw-mmac-tail` 因 `12 VGPR spill` 实测 `0.431–1.913 ms` 慢于 `rocBLAS`（`0.50–0.94×`），与标量 FMA / `addmm` 路线均已淘汰未合入。
- **HIP 版 `norm_mod_bwd` / `res_gate_norm_mod_bwd`（淘汰）**（及 `M=8400` 居中 LN HIP bwd）：慢于 Triton `_norm_mod_bwd_dx`，反向保留 Triton。
- **`bw-w3-bhsd-vo`（暂缓）**：`B=2` 下净省 `-6.3 ms/42L`（`GO`），但 `B=1` 下 HIP 转置 `0.095 ms` 慢于 PyTorch `0.055 ms`（`NO-GO`），故暂缓未合入主路径。
- **自研原生 `v_mmac` FA2 反向 V11（暂缓）**：拆分 `dV+dK`（`3.972 ms`）已反超原厂 `4.082 ms`，但受限于无独立 `dQ`-only 入口，全路径 `6.336 ms` 慢于原厂 `5.845 ms`，暂不合入（详见归档 [fa2_bwd_gfx936.md](../../_archive/docs/hygon_bw/fa2_bwd_gfx936.md)）。
- **`MOSS` `bs=2` INT8（按分辨率/桶口径界定，不再一刀切淘汰）**：早期变长桶组合下曾测得 `2.69 s/step`（`1.345 s/img`）慢于 `bs=1`（`0.72 s/img`），且 `1.5MP` 固定桶 `bs=2 off` OOM（`61.3 / 63.4 GiB`）；但在严格 `1MP`（`1024×1024`）固定桶实测中（见 [pareto_16_64gb_gfx936.md](pareto_16_64gb_gfx936.md)），`bs=2 off` 达 `1.34 s/step`（`1.493 img/s`, `52.6 GiB`），`bs=2 retain_attention` 达 `1.77 s/step`（`1.13 img/s`, `11.5 GiB`，`≤16 GiB` 档最优）。变长桶与 `1.5MP` 保持 `bs=1`，严格 `1MP` 固定桶可按显存预算选用 `bs=2`。
- **`krea2_raw` `replica` CPU offload（淘汰）**：需 `95.52 / 119.40 GiB` Host RAM，直接打爆 `59 GiB` cgroup；改用 `state_only`（`25.12 / 49.00 GiB`）。

---

## 6. 算子与单块微基准索引（`bench/hygon_bw/`）

`bench/hygon_bw/` 收录 **15 个**已跟踪的海光 BW3000（`gfx936`）零权重合成微基准与探针脚本（均无需下载底模或真实数据集），供核开发、消融复现与回归验收直接调用：

### 6.1 模型族合成单块基准与 CPU 探针（5 个）

| 脚本 | 一句话用途 |
| :--- | :--- |
| [bench_anima_bw_int8.py](../../bench/hygon_bw/bench_anima_bw_int8.py) | 合成 Anima Block（可选 `--layers 28 --m 8400`）+ LoRA16 的 BF16 vs `bw_rocblas` INT8 精度、计时与 Kineto 基准 |
| [bench_krea2_bw_int8.py](../../bench/hygon_bw/bench_krea2_bw_int8.py) | 合成 Krea-2 `SingleStreamBlock` + LoRA16 的 BF16 vs `bw_rocblas` / `v4_lds16` 精度、计时与 Kineto `Core%` 基准 |
| [bench_qwen21_bw_int8.py](../../bench/hygon_bw/bench_qwen21_bw_int8.py) | 合成 Qwen Image 2.1 Block（attention LoRA16）的 BF16 vs `bw_rocblas` 精度、计时与 Kineto `Core%` 基准 |
| [bench_z_image_bw_int8.py](../../bench/hygon_bw/bench_z_image_bw_int8.py) | 合成 Z-Image 主块 + LoRA16 的 BF16 vs `bw_rocblas` 精度、计时与 Kineto `Core%` 基准 |
| [probe_moss_full_ft_cpu.py](../../bench/hygon_bw/probe_moss_full_ft_cpu.py) | 纯 CPU（无权重）MOSS-Image DiT 全量微调可训性与 checkpoint 回放探针 |

### 6.2 底层算子微基准与核探针（10 个）

| 脚本 | 一句话用途 |
| :--- | :--- |
| [bench_bw_lora_epilogue.py](../../bench/hygon_bw/bench_bw_lora_epilogue.py) | `gfx936` BF16 `LoRA(r=16)` 尾声核（baseline / v3 / `v4_lds16`，支持 `--audit-spills` 查 VGPR 溢出与 `--dry-run`） |
| [bench_bw_norm_quant.py](../../bench/hygon_bw/bench_bw_norm_quant.py) | Wave64 `norm_mod` / `res_gate_norm_mod` 融合量化前反向精度与事件计时基准 |
| [bench_bw_rope.py](../../bench/hygon_bw/bench_bw_rope.py) | Triton vs `gfx936` 原生 HIP `QKNorm + split-half RoPE`（v2/v3，支持 `bshd`/`bhsd` 与 `--graph`）精度与有效带宽基准 |
| [bench_bw_situ.py](../../bench/hygon_bw/bench_bw_situ.py) | Triton vs `gfx936` 原生 BF16 `SiTU-GLU`（含 v4）前反向精度与有效带宽基准 |
| [bench_bw_situ_quant.py](../../bench/hygon_bw/bench_bw_situ_quant.py) | MOSS `SiTU-GLU v4 + rowwise INT8 quant` 融合单发射对比分离实现（支持 `--audit-spills` 与 42 层净省估算） |
| [bench_anima_cat_copy.py](../../bench/hygon_bw/bench_anima_cat_copy.py) | Anima 投影梯度拷贝归因（对比 `unbind`/`split`/`chunk`/`slice` 消除 `CatArrayBatchedCopy`） |
| [bench_anima_gelu_quant.py](../../bench/hygon_bw/bench_anima_gelu_quant.py) | Anima 28L 精确 `GELU + rowwise INT8 quant` 融合前反向微基准（支持 `--emit-y 1,0` 与 28 层净省估算） |
| [bench_anima_ln_quant.py](../../bench/hygon_bw/bench_anima_ln_quant.py) | Anima 28L 居中 `LayerNorm + quant` 前反向（Triton vs HIP 混合路径）精度与计时基准 |
| [probe_bw_intmm_tiles.py](../../bench/hygon_bw/probe_bw_intmm_tiles.py) | MOSS `rocBLAS _int_mm` tile 扫描（含 `W_qt` vs 预转置 `W_nk`）与可选单层合成剖面探针 |
| [probe_bw_qkv_lora.py](../../bench/hygon_bw/probe_bw_qkv_lora.py) | MOSS BF16 Q/K/V `rank=16` LoRA 投影融合（`d_down` 等）对比探针 |

---

## 7. 新算子 / 新优化标准验收清单

1. **数值精度**：单算子/单块对照参考实现，记录 `cos_sim`、`rel_l2`、`max_abs_err` 与 `finite=True`（纯布局/加载优化要求 `bitwise_equal=True`）；端到端对照同窗 `avr_loss`。
2. **真卡核命中**：确认日志打印预期 backend（如 `mode=bw_rocblas_rowwise`、`fused_r16=<expected>`、`plain=<expected>`）与 Kineto 真实核计数。
3. **Kineto 归因口径**：固定 `warmup=2, active=1`，按设备事件区间合并计算真实 `Active%` / `Bubble%`，禁止父子事件耗时重复相加；仅保留紧凑 `kineto_summary.json`（不回传数百 MB raw trace）。
4. **轻量归档与红线**：严禁将全量微调 `.safetensors`（10–26 GB）或优化器 `*-state/` 拉回本地；本地备份仅保留 JSON、日志、对比图与小 LoRA（`≤ 200 MB`）。
5. **远端命令防挂死**：SSH 探测与基准必须带 `timeout`、`ServerAliveInterval=15`，长任务走 `nohup` + `STATUS.json` + `.READY`，避免并发多条 SSH 会话。
