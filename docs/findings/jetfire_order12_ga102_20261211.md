# Jetfire Order 1（激活 sidecar 缓存）与 Order 2（宽 K GEMM）GA102 实测报告

状态：否定与边界结果（保留）

本报告记录分支 `codex/jetfire-int8-dataflow-survey` 在 `ad7f02ca` 基础上实现 Order 1（零侵入每线程单槽激活 sidecar 缓存）与 Order 2（`BLOCK_K=32/64/128` 分组缩放 Triton GEMM 内核）后的 GA102 20GB 全量 CUDA 单测、因素隔离微基准，以及 `MOSS-Image`（42 层 `512×512` 与 `1024×1024`）和 `Anima Base v1.0`（28 层 `4200` token）真实 `train.py` 端到端 A/B 验收结果。

## 1. 环境与基线指纹

- 环境快照：`output/tests/jetfire_order12_ga102_20261211/env_snapshot.json`（采样于 `2026-12-11T19:32:44+08:00`）。
- 物理设备：`GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`（`00000000:04:00.0`，GA102 `sm_86`，`20480 MiB`，驱动 `580.196.07`，空载 `24 °C` / `51 MiB`，测试窗口仅桌面合成器 `kwin_wayland` 占 `14 MiB`）。
- 软件栈：Python `3.13.9`、PyTorch `2.10.0+cu129`、CUDA `12.9`、Triton `3.6.0`。
- 代码状态：实测时基于 `codex/jetfire-int8-dataflow-survey @ ad7f02ca` 叠加 Order 1 + Order 2 原型补丁（完整原型与 GA102 用例已固化封存于提交 `420a2d99`：含 `_jetfire_cache.py`、`jetfire_triton.py`、`_jetfire_triton_kernels.py` 16 配置、`__init__.py`、`tests/test_jetfire_act_cache_and_widek.py`、`docs/experimental/jetfire-triton-m23.md`）。本轮整理复位后，运行期与实验文档已完整回退至 `dev @ c9c138ac` 基线，仅保留本报告与调研静态资产。

## 2. GA102 CUDA 数值与契约门禁（0 失败 / 0 跳过）

全部 5 个 Jetfire 测试文件在 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` 下真机通过（`559 passed, 0 failed, 0 skipped`）：

| 测试文件 | 结果 | 耗时 | 证据日志 |
| :--- | :--- | :--- | :--- |
| `tests/test_jetfire_act_cache_and_widek.py` | `378 passed` | `10.29s` | `output/tests/jetfire_order12_ga102_20261211/pytest_cuda_widek.log` |
| `tests/test_jetfire_triton.py` | `36 passed` | `32.15s` | `output/tests/jetfire_order12_ga102_20261211/pytest_test_jetfire_triton.log` |
| `tests/test_jetfire_triton_m22.py` | `39 passed` | `162.19s` | `output/tests/jetfire_order12_ga102_20261211/pytest_test_jetfire_triton_m22.log` |
| `tests/test_jetfire_m23_wiring.py` | `45 passed` | `14.88s` | `output/tests/jetfire_order12_ga102_20261211/pytest_test_jetfire_m23_wiring.log` |
| `tests/test_jetfire_three_families.py` | `61 passed` | `11.17s` | `output/tests/jetfire_order12_ga102_20261211/pytest_test_jetfire_three_families.log` |

- 说明：`test_jetfire_act_cache_and_widek.py` 实测覆盖 `BLOCK_K in (32, 64, 128)` 在 `K in (32, 33, 65, 96, 97, 129, 256)`、4 种转置组合、4 种 scale 组合及 3 个极端用例 `(51,51,1)->2^-147`、`(197,197,0)->0.0`、`(255,127,1)->NaN` 与参考实现精确对齐；另 4 个文件合并首次运行因 autotune 扩展到 16 配置在 240s/300s 窗口触发超时（`exit 124`），拆文件重跑后全量通过。

## 3. 因素隔离微基准（`output/tests/jetfire_order12_ga102_20261211/microbench.json`）

### 3.1 Order 2：纯 GEMM `BLOCK_K=32` vs `64` vs `128` vs `cuBLAS BF16`

口径：预先完成 `triton_quantize_block_int8_2d(..., e8m0)`，剥离量化耗时，直接遍历 `_CONFIGS` 按 `BLOCK_K` 分组取最优核（10 warmup + 40 CUDA event 中位数），输出为 `BF16`：

| 形状（模型族典型层） | `(M, K, N)` | `cuBLAS BF16` | `BK=32` 最优 | `BK=64` 最优 | `BK=128` 最优 | `Autotuned` 选中配置 | `Autotuned` vs `BF16` | `BK64/128` `max_abs_diff` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `anima_attn` | `(4200, 2048, 2048)` | `0.6656 ms` | **`0.3011 ms`** `(64,128,32) w=4 s=4` | `0.4803 ms` `(64,128,64) w=8 s=3` | `0.7880 ms` `(64,64,128) w=4 s=2` | `0.2990 ms` (`BK=32`) | **`2.226×`** | `0.0` / `0.0` |
| `anima_qkv` | `(4200, 2048, 6144)` | `1.4653 ms` | **`0.9298 ms`** `(64,128,32) w=4 s=4` | `1.3353 ms` `(128,128,64) w=8 s=3` | `2.0925 ms` `(64,64,128) w=4 s=2` | `0.8929 ms` `(128,64,32) w=4 s=3` | **`1.641×`** | `0.0` / `0.0` |
| `anima_mlp_up` | `(4200, 2048, 8192)` | `1.9814 ms` | **`1.2728 ms`** `(64,128,32) w=4 s=4` | `1.7500 ms` `(128,128,64) w=8 s=3` | `2.7827 ms` `(64,64,128) w=4 s=2` | `1.3025 ms` `(128,64,32) w=4 s=3` | **`1.521×`** | `0.0` / `0.0` |
| `moss512_attn` | `(1024, 3072, 3072)` | `0.3389 ms` | **`0.1772 ms`** `(64,128,32) w=4 s=4` | `0.2847 ms` `(64,128,64) w=8 s=3` | `0.4506 ms` `(64,64,128) w=4 s=2` | `0.2085 ms` `(64,128,32) w=4 s=4` | **`1.626×`** | `0.0` / `0.0` |
| `moss512_mlp_up` | `(1024, 3072, 16384)` | `1.5022 ms` | **`0.9196 ms`** `(64,128,32) w=4 s=4` | `1.2882 ms` `(128,128,64) w=8 s=3` | `2.0326 ms` `(64,64,128) w=4 s=2` | `0.9124 ms` `(128,64,32) w=4 s=3` | **`1.646×`** | `0.0` / `0.0` |
| `moss1024_attn` | `(4096, 3072, 3072)` | `1.1930 ms` | **`0.7107 ms`** `(64,128,32) w=4 s=4` | `0.9994 ms` `(128,128,64) w=8 s=3` | `1.5452 ms` `(64,64,128) w=4 s=2` | `0.6595 ms` `(64,128,32) w=4 s=4` | **`1.809×`** | `0.0` / `0.0` |
| `moss1024_mlp_up` | `(4096, 3072, 16384)` | `5.4789 ms` | **`3.7315 ms`** `(128,64,32) w=4 s=3` | `5.0048 ms` `(128,128,64) w=8 s=3` | `8.0266 ms` `(64,64,128) w=4 s=2` | `3.7437 ms` `(128,64,32) w=4 s=3` | **`1.463×`** | `0.0` / `0.0` |
| `zimage_mlp_up` | `(4096, 3840, 10240)` | `4.3679 ms` | **`2.9527 ms`** `(64,128,32) w=4 s=4` | `3.9506 ms` `(128,128,64) w=8 s=3` | `6.2536 ms` `(64,64,128) w=4 s=2` | `2.9706 ms` `(128,64,32) w=4 s=3` | **`1.470×`** | `0.0` / `0.0` |
| `krea2_mlp_up` | `(4200, 6144, 16384)` | `11.1718 ms` | **`7.9007 ms`** `(128,64,32) w=4 s=3` | `10.3613 ms` `(128,128,64) w=8 s=3` | `16.4834 ms` `(64,64,128) w=4 s=2` | `7.9693 ms` `(128,64,32) w=4 s=3` | **`1.402×`** | `0.0` / `0.0` |

- **Order 2 实证否定结论**：`BLOCK_K=64` 与 `128` 数值与 `BLOCK_K=32` 完全逐元素对齐（`max_abs_diff = 0.0`），但因每 32 宽子块仍需独立 `tl.reshape/permute/split` 与高寄存器占用（`154–255` 寄存器压缩 SM 并发），GA102 上 `BLOCK_K=64` 仅达 `BK=32` 速度的 `0.622×–0.763×`、`BLOCK_K=128` 慢 `2×` 以上，**9/9 形状均被 autotuner 淘汰并自动回选 `BLOCK_K=32`**；将 `8` 组宽 K 配置保留在默认 `_CONFIGS` 仅会无收益地翻倍冷启动 autotune 编译耗时，后续收敛时建议从 `_CONFIGS` 移除宽 K 条目（仅在有 `tensor-core` 内积直接累加路径或更大 GPU SM 配置时再重启）。

### 3.2 Order 1：同输入扇出单槽激活缓存 A/B（交替测量 `bf16` / `off` / `on` / `off` / `on`）

口径：`JetfireTritonLinear(mode="bidirectional_int8", scale_format="e8m0", backward_scale_format="fp32")`，全部 5 组工作负载在前向输出与 `x.grad` 上 `cache_on` 与 `cache_off` 均通过 `atol=0.0, rtol=0.0` 逐位一致性检验：

| 工作负载（共享输入扇出） | 形状 `(M, K, N) × fanout` | Fwd `BF16` | Fwd `Off` | Fwd `On` | Fwd 缓存提速（`On` vs `BF16`） | Fwd+Bwd `BF16` | Fwd+Bwd `Off` | Fwd+Bwd `On` | Fwd+Bwd 缓存提速（`On` vs `BF16`） | 峰值 Alloc（`Fwd` / `Fwd+Bwd` `MiB`） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `anima_qkv_3x` | `(4200, 2048, 2048) × 3` | `1.7818 ms` | `1.3535 ms` | **`1.0545 ms`** | **`1.283×`**（`1.690×`） | `5.5757 ms` | `7.1507 ms` | `6.8774 ms` | `1.040×`（`0.811×`） | `224.83` / `405.30` |
| `moss512_qkv_3x` | `(1024, 3072, 3072) × 3` | `0.9339 ms` | `1.3214 ms` | **`0.9946 ms`** | **`1.329×`**（`0.939×`） | `2.9875 ms` | `6.9524 ms` | `6.6618 ms` | `1.044×`（`0.448×`） | `161.25` / `227.25` |
| `moss1024_qkv_3x` | `(4096, 3072, 3072) × 3` | `3.3065 ms` | `2.3324 ms` | **`2.1471 ms`** | **`1.086×`**（`1.540×`） | `9.8499 ms` | `8.2550 ms` | **`8.1170 ms`** | `1.017×`（**`1.213×`**） | `349.29` / `613.29` |
| `zimage_qkv_3x` | `(4096, 3840, 3840) × 3` | `4.9920 ms` | `3.6314 ms` | **`3.4360 ms`** | `1.057×`（`1.453×`） | `13.9151 ms` | `11.8364 ms` | **`11.6603 ms`** | `1.015×`（**`1.193×`**） | `458.03` / `788.03` |
| `zimage_swiglu_2x` | `(4096, 3840, 10240) × 2` | `8.6738 ms` | `6.1760 ms` | **`5.8975 ms`** | `1.047×`（`1.471×`） | `24.7040 ms` | `20.2097 ms` | **`20.1257 ms`** | `1.004×`（**`1.227×`**） | `727.34` / `1527.34` |

- 观察：在分离 `Q/K/V` 或双投影 `SwiGLU` 等消费端扇出场景下，Order 1 前向稳定省下冗余量化，带来 `1.047×–1.329×` 前向加速且不抬高前向峰值显存；但双向 `bidirectional_int8` 在反向仍需对每个投影独立量化 `dy` 并执行 `dy @ W`，故 Fwd+Bwd 端到端收益被压缩到 `1.004×–1.044×`。

## 4. `train.py` 端到端六臂 A/B 实测（MOSS 512 / MOSS 1024 / Anima 28L）

全部 6 臂均复用隔离磁盘缓存、`seed=42`、`blocks_to_swap=0`、`network_dim=16`、`network_alpha=16`、`w8a8_jetfire`（`bidirectional_int8` / `main_blocks` / `e8m0` / `fp32`），退出码均为 `0`（证据：`output/tests/jetfire_order12_ga102_20261211/train_ab_summary.json`）：

| 模型 / 规模 | 对比臂（`JETFIRE_DISABLE_ACT_CACHE`） | 步数 | 墙钟总耗时 | 稳态 `recent_s_per_step`（step ≥ 6） | 峰值 Alloc / Reserved | 末步 `avr_loss` | LoRA 产物与 `On vs Off` FP64 一致性 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| MOSS-Image 42L (`512×512`) | `moss512_cache_on` (`0`) | `18` | `77.86s` | `1.04–1.06 s`（末步 `1.05s`） | `6.02 / 6.16 GB` | `0.695` | `504` tensors、`168/168` 非零、`nonfinite=0` |
| MOSS-Image 42L (`512×512`) | `moss512_cache_off` (`1`) | `18` | `77.19s` | `1.00–1.01 s`（末步 `1.01s`） | `6.02 / 6.16 GB` | `0.695` | `cos_f64=0.99999663`, `rel_l2=0.002597`, `max_diff=0.000628` |
| MOSS-Image 42L (`1024×1024`) | `moss1024_cache_on` (`0`) | `36` | `172.81s` | `3.06–3.10 s`（末步 `3.10s`） | `7.52 / 7.80 GB` | `0.452` | `504` tensors、`168/168` 非零、`nonfinite=0` |
| MOSS-Image 42L (`1024×1024`) | `moss1024_cache_off` (`1`) | `36` | `174.00s` | `3.08–3.11 s`（末步 `3.11s`） | `7.52 / 7.80 GB` | `0.452` | `cos_f64=0.99999713`, `rel_l2=0.002396`, `max_diff=0.001091` |
| Anima Base v1.0 28L (`4200 tok`) | `anima_cache_on` (`0`) | `12` | `96.75s`（含冷 JIT） | `1.87–1.90 s`（末步 `1.87s`） | `4.32 / 5.07 GB` | `0.159` | `840` tensors、`280/280` 非零、`nonfinite=0` |
| Anima Base v1.0 28L (`4200 tok`) | `anima_cache_off` (`1`) | `12` | `75.81s`（热缓存） | `1.84–1.85 s`（末步 `1.85s`） | `4.31 / 5.18 GB` | `0.159` | `cos_f64=0.99998636`, `rel_l2=0.005224`, `max_diff=0.001782` |

## 5. 事实归因、封存与复位结论

1. **Order 2（`BLOCK_K=64/128` 宽 K GEMM）证伪结论**：GA102 实测证实，由于每 32 宽子块仍需独立 `tl.reshape/permute/split` 并伴随高寄存器压力（`154–255` 寄存器），`BLOCK_K=64`（慢 `24%–38%`）与 `BLOCK_K=128`（慢 `2×` 以上）在 **9/9** 典型形状上均被 autotuner 淘汰并回选 `BLOCK_K=32`，且使冷启动 autotune 编译耗时翻倍，因此确认证伪并已从运行期回退。
2. **Order 1（单槽激活 sidecar 缓存）边界与端到端无效归因**：
   - 在分离 `Q/K/V` / `SwiGLU` 扇出微基准上，Order 1 前向输出与 `x.grad` 与禁用缓存逐位一致且前向提速 `1.047×–1.329×`（计入反向后 Fwd+Bwd 为 `1.004×–1.044×`）。
   - 但在真实 `MOSS-Image` 与 `Anima` 的 `train.py` 中，`MOSS-Image` 内部已融合 `qkv_proj` 与 `ffn_up_gate`，`Anima` 亦默认融合自注意力 `qkv_proj` 且交叉注意力输入不同、MLP 为单路 `fc1 -> fc2`，消费侧几乎**没有同输入多路扇出**。因此 Order 1 单独开启的命中率接近 `0%`，`moss1024` 稳态持平（`3.06–3.10s` vs `3.08–3.11s`），`moss512` 与 `anima` 反多约 `0.03–0.04 s/step` 查表开销。
3. **原型封存与运行期复位**：
   - 为保持运行期 `jetfire_triton` 零额外开销并清除无收益内核分支，Order 1 与 Order 2 的运行期代码与实验边界改动已全部复位至 `dev @ c9c138ac` 基线。
   - 经完整 GA102 验证（CUDA `559 passed, 0 failed`）的 Order 1 + Order 2 代码与测试用例完整封存于 git 历史提交 `codex/jetfire-int8-dataflow-survey @ 420a2d99`；若后续按方案推进 **Order 3**（MOSS Triton Producer 核内产出 `(y_bf16, codes, scales)` 并侧写单槽缓存以消除 `RMSNorm+AdaLN` / `SiTU-GLU` 下游量化），可直接从 `420a2d99` 恢复 `library/quantization/_jetfire_cache.py` 及其轻量 hook，不再携带 `BLOCK_K=64/128`。
