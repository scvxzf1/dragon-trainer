# 海光 BW（`gfx936`）指令规范与内核开发手册

> 状态：活跃维护（基于 DTK 26.04 `/opt/dtk/include/du_mma.hpp` 与本仓实测汇总；适用 `gfx936` / 80 CU / 64 GiB HBM）

本手册将散落在各篇实测报告中的 `gfx936` 硬件指令边界、HIP/Triton 编写铁律、已知淘汰路线与核验收流程收口为一页式参考。环境锁定与安装见 [environment.md](environment.md)，一键启动见 [scripts/hygon_bw/README.md](../../scripts/hygon_bw/README.md)，完整实验原始数据见 [native_int8_gfx936.md](native_int8_gfx936.md)、[fa2_bwd_gfx936.md](fa2_bwd_gfx936.md) 与 [three_family_bw_validation.md](three_family_bw_validation.md)。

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

---

## 3. 编写 HIP / Triton / PyTorch 代码的 10 条铁律

1. **禁止用 `major >= 8` 判定 NVIDIA Ampere+**：`gfx936` 的 `get_device_capability()` 返回 `(9, 3)`。统一使用 `library/runtime/device_backend.py`（`is_rocm_backend()`、`device_supports_native_bf16()`、`device_supports_cudnn_attention()`、`device_supports_tf32()`、`is_wavefront64()`）。
2. **SDPA 必须显式护卫**：DTK `torch 2.9.0` 的 `flash_sdp_enabled()` / `mem_efficient_sdp_enabled()` / `cudnn_sdp_enabled()` 均虚高返回 `True`。任何直接调 `F.scaled_dot_product_attention` 的路径必须包裹 `sdpa_backend_context("torch")`，否则报 `No matching libraries found for flash_attn_2_cuda*.so`。
3. **FA2 调用优先走本仓 `networks.attention_dispatch`**：远端 `flash_attn 2.6.1` 提供 `flash_attn_func` / `flash_attn_varlen_func`，但缺 Diffusers `0.38.0` 检查的 `_wrapped_flash_attn_backward`。如 `z_image` 已实证：切回 `attention_dispatch` 后提速 **`4×–5×`**。
4. **Triton 锁死 `3.3.0` + `hip.libdevice`**：`triton 3.5.1` 生成 LLVM 18/19 `nuw` IR，在 DTK 26.04（LLVM 17）直接段错误。数学函数必须从 `triton.language.extra.hip.libdevice` 导入，不得硬编码 `cuda.libdevice`；新模型族的 `eager_fusion.py` 探测 `hip.libdevice`，不要直接 `if is_rocm_backend(): return None`。
5. **FP32 缩放缓冲必须用 `torch.int32` 位存储**：如 `_bw_i8_scale_bits`，防止模型加载后 `.to(dtype=torch.bfloat16)` 将 FP32 scale 静默截断为 BF16 导致越界 `VMFault`。
6. **AMP `autocast` 下对齐 `F.linear` 输出 dtype**：自定义 `autograd.Function` 在 `autocast` 下需通过 `_bw_output_dtype(x)` 返回目标 dtype（修复 `fp32 LayerNorm -> bf16 linear -> flash_varlen` 崩溃）。
7. **LDS 读写 bank 冲突与 wave64**：`warp_size=64` 下 `BK=32/64/128` 易触发 4/8/16-way 读冲突；手写 `mmac` 必须使用 `[K/8][M]` `uint64_t` 或 XOR swizzle（`r_sw = r ^ (((kc>>1)&3)<<2)`），避免 VGPR 溢出（保持 `ScratchSize=0`）。
8. **容器 cgroup 内存是硬天花板**：宿主机 `free -h` 可能显示 `503 GiB`，必须读取 `/sys/fs/cgroup/memory.max`（当前容器硬上限 **`59.0 GiB`**）。大模型加载一律使用 `init_empty_weights(include_buffers=False)` + `load_state_dict(..., assign=True)`（`krea2_raw` TE 实测 **`279.96 s → 21.74 s`、`19.9 → 10.9 GiB`、逐位一致**）。
9. **全量微调导出 `isfinite` 必须在 GPU 做**：先 `.cpu()` 再分块检查 `isfinite` 会在 12 核容器触发数千次 OpenMP 屏障耗时十余分钟；默认 `verify=True` 只校验 safetensors 头部与精确字节布局。
10. **分配器与环境变量清理**：启动训练前保持 `ANIMA_EXPANDABLE_SEGMENTS=0`（HIP 下不启用 `expandable_segments`），对照实验前清空残留 `DRAGON_JETFIRE_K128_BLOCKS` / `DRAGON_BW_INT8_SKIP`；MOSS 必须传 `--moss_triton_fusion off --dit_triton_fusion all` 防止静默关闭 `rope_v3`。

---

## 4. `CACHE_WT=1` 权衡表（预转置 `W_nk [N, K]`）

| 模型族 | 额外显存 | 步时收益 | 推荐默认值 |
| :--- | ---: | :--- | :---: |
| `anima` (`bs=2`) | `+~2.2 GiB` | 净省显著，含入默认 `anima` 档 | **开 (`1`)** |
| `moss_image` (`bs=1`) | `+4.4 GiB` | 微基准 `-6.7 ms/42L`，端到端持平 `0.72 s` | 关 (`0`) |
| `krea2_raw` (`B2_nogckpt`) | `+11.3 GiB` (`45.7 → 57.6 GiB`) | `scope=all`: `1.40 → 1.36 s`（`-40 ms`）；`main_blocks`: `1.71 → 1.63 s` | **推荐 `scope=all` + `WT=0`** |
| `qwen_image_2_1` (`B2_nogckpt`) | `+6.5 GiB` (`31.4 → 38.1 GiB`) | 仅省 `7 ms`，步时持平 `0.80 s` | 关 (`0`) |
| `z_image` (`B2_flash_nogckpt`) | `+5.0 GiB` (`36.1 → 41.1 GiB`) | `0.72 → 0.71 s`（`+1.4%`） | 按显存选开 |

---

## 5. 已实测淘汰路线（避免重复踩坑）

- **`torch._scaled_mm` / FP8**：`gfx936` 无 `hcu-mmop4-insts`，不可用。
- **DTK 26.04 `hipBLASLt` INT8**：`I8→BF16` 启发式返回 0，`I8→I32` 仅 `48–80 TOPS`。
- **`jf_triton` `BLOCK_K=32` / 自写 Triton `dK/dV`**：DTK Triton 3.3 未将 `tl.dot` 降级至 `v_mmac`（`dK/dV` 仅 `1.7–6.9 TF/s`）。
- **DTK `flash_attn_triton`**：触发 `VMFault` 崩溃。
- **标量 FMA LoRA epilogue / `bw-mmac-tail`（12 VGPR spill） / `torch.addmm` 融合 LoRA**：全部慢于分离或硬件 `v_mmac` V4 方案。
- **HIP 版 `norm_mod_bwd` / `res_gate_norm_mod_bwd`（及 `M=8400` 居中 LN HIP bwd）**：慢于 Triton `_norm_mod_bwd_dx`，反向保留 Triton。
- **`MOSS` `bs=2` INT8**：`2.69 s/step`（`1.345 s/img`），慢于 `bs=1`（`0.72 s/img`）`1.87×`。
- **`krea2_raw` `replica` CPU offload**：需 `95.52 / 119.40 GiB` Host RAM，直接打爆 `59 GiB` cgroup；改用 `state_only`（`25.12 / 49.00 GiB`）。

---

## 6. 新算子 / 新优化标准验收清单

1. **数值精度**：单算子/单块对照参考实现，记录 `cos_sim`、`rel_l2`、`max_abs_err` 与 `finite=True`（纯布局/加载优化要求 `bitwise_equal=True`）；端到端对照同窗 `avr_loss`。
2. **真卡核命中**：确认日志打印预期 backend（如 `mode=bw_rocblas_rowwise`、`fused_r16=<expected>`、`plain=<expected>`）与 Kineto 真实核计数。
3. **Kineto 归因口径**：固定 `warmup=2, active=1`，按设备事件区间合并计算真实 `Active%` / `Bubble%`，禁止父子事件耗时重复相加；仅保留紧凑 `kineto_summary.json`（不回传数百 MB raw trace）。
4. **轻量归档与红线**：严禁将全量微调 `.safetensors`（10–26 GB）或优化器 `*-state/` 拉回本地；本地备份仅保留 JSON、日志、对比图与小 LoRA（`≤ 200 MB`）。
5. **远端命令防挂死**：SSH 探测与基准必须带 `timeout`、`ServerAliveInterval=15`，长任务走 `nohup` + `STATUS.json` + `.READY`，避免并发多条 SSH 会话。
