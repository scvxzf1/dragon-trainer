# 海光 BW（`gfx936`）手写原生 `v_mmac_bf16` FA2 反向攻坚记录

> 状态：已归档（由 [gfx936_dev_manual.md](../../../docs/hygon_bw/gfx936_dev_manual.md) 吸收取代）。原记录状态：已完成实验并暂不合入主路径（分支：`codex/hygon-dcu-dtk-sync-dev-20261231`，保留生产 `d58fb494` `0.93–0.94 s/step`）

本页记录在 **海光 BW（`gfx936` / 80 CU / 64 GiB / DTK 26.04）** 上使用原生 `__builtin_amdgcn_mmac_f32_16x16x16bf16` 指令手写 FlashAttention-2 反向核（`dK` / `dV` / `dQ` 及 5-matmul 融合原型）的完整 V1→V15 演进、未公开硅片特性实测，以及为何当前暂不替换官方 `flash_attn_2_cuda.bwd`。

## 1. 基线修正与原厂内核剖析（`B=1, S=4370, H=24, D=128, BF16`, non-causal）

通过 `torch.profiler` 与 `flash_attn_2_cuda.so` 直接调用（`flash_attn 2.6.1 / 2.8.3+das.opt1.dtk2604`），测得精确原厂内核与 FLOP 口径（`4 * 2*B*H*S^2*D` = `469.3 GFLOP` for `dK/dV`，`3 * 2*B*H*S^2*D` = `352.0 GFLOP` for `dQ`）：

| 原厂内核 / 调用 | `grid` / `block` | 单层耗时 | ×42 层 | 有效算力 |
| --- | --- | ---: | ---: | ---: |
| `flash_attn_cuda.fwd`（`bhsd=False`） | — | `1.411 ms` | `59.3 ms` | `166.3 TF/s` |
| `flash_attn_cuda.fwd`（`bhsd=True`） | — | `1.387 ms` | `58.3 ms` | `169.1 TF/s` |
| `flash_bwd_dot_do_o_kernel` | `[35, 1, 24]` / `[256]` | `0.071 ms` | `3.0 ms` | — |
| `flash_bwd_dk_dv_trans_16x64_prefetch` | `[69, 24, 1]` / `[256]` | **`4.082 ms`** | **`171.4 ms`** | `115.0 TF/s` |
| `flash_bwd_dq_loop_16x64_prefetch_seqq_parallel` | `[35, 24, 1]` / `[256]` | **`1.933 ms`** | **`81.2 ms`** | `182.1 TF/s` |
| `flash_attn_cuda.bwd` 端到端（`bhsd=False`） | — | **`5.845 ms`** | **`245.5 ms`** | — |
| `flash_attn_cuda.bwd` 端到端（`bhsd=True`） | — | **`5.652 ms`** | **`237.4 ms`** | `-8.1 ms` |

注：早期 `native_int8_gfx936.md` 中 `dK/dV` `60.9 TF/s` 为按半量 FLOP 口径计算；按完整 4 次 matmul（`469.3 GFLOP`）换算实际为 **`115.0 TF/s`**，而原厂 `dQ`（`352.0 GFLOP`）已高达 **`182.1 TF/s`**。此外 `lse` 格式经实测为 `(B, H, S)` FP32 连续张量、**精确自然对数 `ln`**（`diff ln = 0.0`）。

## 2. 本轮实测发现的 3 个关键 `gfx936` 硬件事实

1. **`hipcc -Rpass-analysis` 误报并发，真实受 LDS 门槛严格限制**
   - 编译器对 `220–255 VGPRs` 统一报告 `Occupancy: 1 wave/SIMD`；但受控实测（相同代码、相同 `220 VGPRs`、`0 spill`，仅改变 `__shared__` 分配大小）证明 **`gfx936` 可在 `220–255 VGPRs` 下并发 2–4 CTAs/CU**：
     - `33,024 B`（`> 32 KiB`，1 CTA/CU）：`dV 3.161 ms` / `dK 5.225 ms` / `dQ 4.688 ms`（仅多 `256 B` 触发 **2.07× 悬崖**）
     - `32,768 B`（`≤ 32 KiB`，2 CTAs/CU）：`dV 2.194 ms` / `dK 3.526 ms` / `dQ 3.254 ms`（**`1.44×`**）
     - **`16,384 B`（`≤ 16 KiB`，4 CTAs/CU）：`dV 1.526 ms` / `dK 2.446 ms` / `dQ 2.267 ms`（再快 `1.44×`）**
     - `8,192 B`（`BM=16`）：`dV 1.879 ms` / `dK 2.864 ms` / `dQ 2.732 ms`（受 2× 循环与屏障开销拖累，不及 `BM=32`）
   - 且 `__launch_bounds__(256, minBlk > 1)` 会诱导 `hipcc` 按错误的 256-VGPR/SIMD 上限强制截断寄存器（触发 `484–702` VGPR 溢出）；应始终使用 `__launch_bounds__(256, 1)` 并手动控 LDS `≤ 16,384 B`。
2. **原生 `global_atomic_add_f32` 带宽上限仅 `240 GB/s`，`pk_add_bf16` 不支持**
   - `probe_at2` 实测 `atomicAdd` 与 `unsafeAtomicAdd`（`-munsafe-fp-atomics`）均编译为 `global_atomic_add_f32`，在 `2.24 MB`（L2 内）与 `53.7 MB`（全头）均封顶 **`240.0 GB/s`**；`global_atomic_pk_add_bf16` 在 `gfx936` 编译报错 `instruction not supported on this GPU`。因此 5-matmul 融合 `dK+dV+atomic dQ` 写入 `3.7 GB` 至少耗 `~15.4 ms`（含 4-wave 同行争用实测 `69.77 ms`），路线不可行。
3. **`bhsd=True` 单独收益被朴素转置吃掉**
   - `bhsd=True` 使 `FA2 fwd+bwd` 净快 `9.4 ms`（`5.845 → 5.652 ms` + `fwd -1.0 ms`），但 4 次 `transpose(1,2).contiguous()` 耗时 `0.291 ms/层`（×42 = **`12.2 ms`**），净收益为负。

## 3. 核心技巧与 V1→V15 演进（全版本 `cos=0.999993`）

- **零 Shuffle `m_perm` 布局**：利用 `mmac_bf16(A, B, C)` 对 `K=16` 内维任意置换不变性，`P`/`dS` 直接在 `C`-layout 打包 `shortx4`，仅在加载 `Q_col`/`dO_col`/`K_col` 时做 `4×4` 寄存器转置。
- **双向零 Bank 冲突置换**：
  - `row_s[d4][m ^ (d4 >> 1)]`（消除 `16-way` `ds_write_b64` 冲突，单行带来 **`1.40×–1.62×`** 提速）；
  - `col_t[cr][d ^ ((d >> 4) & 3)]`（零额外 LDS 字节）。

| 版本 | 架构与关键改动 | `LDS` / `VGPR` / `Spill` | `dV` | `dK` | `dK+dV` | `dQ` | 总计（含 `pre 0.096 ms`） |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| V1 | 合并 `BM=32, BN=64`（存在 16-way 写冲突） | `32K / 168 / 0` | — | — | `8.874 ms` (`52.9 TF/s`) | — | — |
| V3 | 拆分 `dV`/`dK`/`dQ` `MI=2` | `16.5–24.8K / 169–247 / 0` | `2.613 ms` | `4.435 ms` | `7.048 ms` | `4.337 ms` | — |
| V5 | 加入 `row_s` `^(d4>>1)` 零冲突置换 | `16.5–24.8K / 219–230 / 0` | `1.555 ms` (`MI=3`) | `2.888 ms` | `4.443 ms` | `2.676 ms` | — |
| V6 | 双缓冲（`>32K` 触发 1 CTA/CU 悬崖） | `33–49.6K / 219–230 / 0` | `3.161 ms` | `5.225 ms` | `8.386 ms` | `4.688 ms` | — |
| V7 roof | `dv_mi3_lds`（纯 LDS+`v_mmac` 算力屋顶） | `33K / 242 / 0` | **`0.667 ms`** (`351.6 TF/s`) | — | — | — | **81% 硅片峰** |
| V7 roof | `dv_mi3_nohbm`（`+ exp2 + lse + pack`） | `33K / 252 / 0` | **`0.825 ms`** (`284.5 TF/s`) | — | — | — | — |
| V9 | 去掉 `lse_s` 锁精确 `16,384 B` + 寄存器预取 | `16,384 B / 246 / 0` | **`1.526 ms`** (`153.7 TF/s`) | `2.657 ms` | `4.183 ms` | `2.350 ms` | — |
| V10 | `dQ` 2-phase 复用 `KV_row` 降至 `16,384 B` | `16,384 B / 218 / 0` | — | — | — | `2.318 ms` | — |
| **V11** | **2-phase 精确 `16,384 B` + 寄存器预取（最佳）** | **`16,384 B / 226–246 / 0`** | **`1.526 ms`** (`153.7 TF/s`) | **`2.446 ms`** (`143.9 TF/s`) | **`3.972 ms` (`1.028×` vs 原厂 `4.082`)** | **`2.267 ms`** (`155.2 TF/s`) | **`6.336 ms`** (`+0.49 ms` vs 原厂 `5.845`) |
| V12 | 5-matmul 融合 `dK+dV+atomic dQ` | `16,384 B / 207 / 0` | — | — | `5.406`（无 atomic）/ `69.77 ms`（含 atomic） | — | 淘汰 |
| V14 | `BM=64` 2-phase 精确 `32,768 B` | `32,768 B / 252–255 / 0` | `2.194 ms` | `3.526 ms` | `5.720 ms` | `3.254 ms` | — |
| V15 | `BM=16` 2-phase 精确 `8,192 B` | `8,192 B / 195–220 / 0` | `1.879 ms` | `2.864 ms` | `4.743 ms` | `2.732 ms` | — |

## 4. 消融结论与不合入原因

- 对最佳 `V11 dQ`（`2.267 ms`）消融：`compute_only` **`1.592 ms`**（`221.0 TF/s`）、`no_K_load` `1.910 ms`（`+0.318 ms` `V_row` + 屏障）、`no_V_load` `2.057 ms`（`+0.465 ms` `K_col` 4× `shortx4` 转置）。
- 虽然 **V11 拆分 `dV + dK`（`3.972 ms`）已以 `1.028×` 反超原厂 `flash_bwd_dk_dv_trans_16x64_prefetch`（`4.082 ms`）**，但 DTK `flash_attn_2_cuda.so` 未导出独立的 `dQ`-only 入口（`dK/dV` 与 `dQ` 绑定在单次 `bwd` 调用内），且我们全自研 `pre + dV + dK + dQ`（`6.336 ms`）比原厂 `bwd`（`5.845 ms`）慢 **`+20.6 ms` / 42 层**。
- **工程决策**：遵循诚实与零倒退原则，**暂不将自定义 FA2 反向核接入生产 `library/`**，保持 `d58fb494`（`bw_rocblas_fuse_lora16`，`0.93–0.94 s/step`、`26.2 / 27.5 GiB`、`loss=0.354`）作为当前海光 BW 最优路径。
- **后续突破方向**：
  - 将 `QKNorm + RoPE` 与 `V/O` 重排融合为原生 `BHSD` 布局（消除 `12.2 ms` 转置开销，吃到 `FA2 bhsd=True` 的 `-9.4 ms` 净收益）；
  - 若未来获得原厂 `dQ`-only 入口或找到不依赖 `atomicAdd_f32` 的 `dQ` 归约方案，可直接启用 `V11 dV+dK`（`3.972 ms`）替换原厂 `dK/dV`（`4.082 ms`）。
