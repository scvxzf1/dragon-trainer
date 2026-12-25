# Track H · LoRA 谱梯度白化的批量极分解

状态：CPU 单测与微基准通过；R35 GA102 实测表明 `eigh_tiered` 在病态工况明显胜出、良态接近 `eigh`，综合结果支持 R36 将其设为默认后端。尚未完成多种子 400+ 步长训画质验收；历史五族 SM86 结果保留如下。
2026-12-24（纽约），`codex/wave3-fast-whitening`，基线 `5fee2585`。L1 单算子、L2 五族小模型训练钩子、L3 单线程 CPU 微基准。

[Track F 记录](moss_anima_energy_equalization_20261211.md)中，Anima 的 Eq 相对 Layer 每步多 514.83 ms，首步记录到 392 次 FP32 薄 SVD。早期记录默认选 Gram-`eigh`，R36 改为分层 `eigh_tiered`，先走 FP32 `eigh`，只对未通过残差检查的子批升级 FP64，再对剩余失败项使用薄 SVD。

## 实现和数值边界

[训练钩子](../../networks/lora_anima/energy_eq.py)沿用累积同步后、有限性检查和裁剪前的调用点。五族普通 DiT LoRA 共用该入口。默认 `lora_grad_spectral_beta=0` 时不挂钩，直接调用也原样返回。正值时按原形状、dtype 和设备分组，关闭 autocast，在 FP32 中逐矩阵计算，按原 dtype 写回原 grad。

对矮胖矩阵 $G=U\Sigma V^T$，$C=GG^T=U\Sigma^2 U^T$，满行秩时 $Q=C^{-1/2}G=UV^T$。高瘦矩阵取 $C=G^TG$，右乘逆平方根。输出为 $(1-\beta)G+\beta\lVert G\rVert_F Q/\lVert Q\rVert_F$。只有极因子项事先匹配范数，混合后范数随谱变化。

- `DRAGON_ENERGY_EQ_WHITEN_BACKEND=eigh_tiered` 为默认后端。Gram 把条件数平方，先按 $\lambda_{min}>10^{-4}\lambda_{max}$ 采用 FP32 特征分解，对残差不合格的子批使用 FP64 `eigh`，仍失败的项再使用薄 SVD。`eigh`、`eigh_fp64` 和 `eigh_tiered` 均可通过环境变量显式选择。
- `ns` 用最大绝对行和 $s$ 归一化，$Y=C/s, Z=I$。做 7 次 $T=(3I-ZY)/2, Y\gets YT, Z\gets TZ$，取 $Z/\sqrt{s}$。$ZY-I$ 的最大绝对元素须小于 `1e-5`。
- 两种批量方案都将同一块中未达标的非零矩阵按原朝向合并做一次薄 SVD。秩亏时伪逆会舍弃零奇异值方向，原 SVD 会补齐这些方向，旧测试要求抬升它们。`svd` 显式逐矩阵运行，作为对照。
- 每块最多 64 个矩阵，按 8 份同形 FP32 缓冲估算，CPU 16 MiB，其他设备 64 MiB。下限为单矩阵，求解器工作区另计。极小或极大输入用最大绝对值缩放并还原。零梯度、零极因子、含 NaN/Inf 或写回溢出的矩阵保留原值，原有非有限检查仍能看到异常。

## 单线程 CPU 微基准

Intel Xeon E5-2686 v4，Python 3.13.18，PyTorch 2.12.0+cu130，seed 42。每层按 SA 的 QKV/O、CA 的 Q/KV/O 和 MLP 两层生成独立标准正态 FP32 梯度，28 层、rank 16、196 对、20,643,840 个元素，7 种形状。每臂预热 1 次，轮换顺序测 6 次。计时包括分解、混合和写回，批量臂含分组与堆叠。输入恢复和误差计算在窗口外。基线复现原逐层 FP32 计算。加速比取基线中位数除以本臂中位数。

| β=0.35 | 原始耗时 ms | 中位 ms | 加速 | 最大 rel_L2 | 最小 cosine | 最大相对范数误差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 逐层 SVD | 834.26 757.78 754.08 779.17 731.04 798.66 | 768.47 | 1.00× | 0 | 1 | 0 |
| Gram-eigh | 382.13 281.08 318.83 279.39 348.28 302.87 | 310.85 | 2.47× | 3.528e-7 | 0.99999999999990 | 6.825e-8 |
| NS-7 | 280.70 379.65 273.32 319.53 330.63 309.84 | 314.68 | 2.44× | 2.429e-7 | 0.99999999999993 | 7.390e-8 |

同输入另行计数，`svd` 调用 392 次。两条批量路径各 41 批、0 个回退矩阵。上表误差逐矩阵对照原 SVD 混合输出。良态随机单测覆盖 rank 8/16/32/64，要求 rel_L2 < 1e-5、cosine > 0.999999、相对范数误差 < 2e-6。

## 宽谱与秩亏

β=1，rank 16/32/64，长边 2048，取两种朝向和各 rank 的最大 rel_L2。用正交基和对数等距奇异值构造。原始 `eigh` 按 FP32 epsilon × 最大特征值截断，原始 NS 固定 7 步。后两列为带回退的实际实现，0 表示该组 CPU 结果与参考逐元素相同。

| 条件数或结构 | 原始 eigh | 原始 NS | 实际 eigh | 实际 NS |
| --- | ---: | ---: | ---: | ---: |
| 1 | 8.015e-7 | 6.028e-7 | 8.015e-7 | 6.051e-7 |
| 10 | 1.864e-6 | 4.331e-2 | 1.834e-6 | 0 |
| 100 | 3.887e-5 | 4.522e-1 | 3.599e-5 | 0 |
| 1e3 | 2.784e-2 | 6.976e-1 | 0 | 0 |
| 1e6 | 7.153e-1 | 9.559e-1 | 0 | 0 |
| rank-1 | 1.323 | 1.323 | 0 | 0 |
| 零行或零列 | 2.520e-1 | 2.520e-1 | 0 | 0 |

条件数 100 位于阈值附近，FP32 舍入会影响回退选择。[单测](../../tests/test_fast_spectral_whitening.py)另核对非有限值批内隔离、极端量级、FP16/BF16、梯度引用、分块、条件数及有效秩。[方法入口](../methods/channel_scaling.md)和[基准脚本](../../bench/energy_equalization/bench_fast_whitening.py)提供开关与复现方式。

## 复现与历史 SM86

`PY` 指向项目 Python。下列三条命令均退出 0，四个测试文件 144 项通过，vendor 一致。另跑 [Track G](energy_eq_multi_family_20261225.md) 的注册与持久化、族适配、训练兼容三组 363 项通过，合计 478 项旧契约和 29 项新增测试。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout 60 "$PY" -u -m bench.energy_equalization.bench_fast_whitening
timeout 60 "$PY" -m pytest -q --tb=short -p no:cacheprovider tests/test_fast_spectral_whitening.py tests/test_lora_energy_equalization.py tests/test_energy_eq_multi_family.py tests/test_per_channel_scaling_roundtrip.py
timeout 60 "$PY" tasks.py vendor-sync --check
```

待 GPU 窗口按项目门控选卡，`GPU_UUID` 指定所选卡，`EQ_TOML` 指向已准备的 Track F B_Eq 配置（BF16 eager、rank/alpha 16、层幂 0.5、β=0.35、seed 42、同一缓存），`RUN_ROOT` 指向新的实验目录。逐臂运行以下生产入口。

```bash
for backend in svd eigh eigh_tiered ns
do
  CUDA_VISIBLE_DEVICES="${GPU_UUID:?}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 MAX_JOBS=2 \
    DRAGON_ENERGY_EQ_WHITEN_BACKEND="$backend" timeout 300 "$PY" train.py \
    --config_file "${EQ_TOML:?}" --max_train_steps 12 --output_name "$backend" \
    --output_dir "${RUN_ROOT:?}/$backend" --progress_jsonl "$RUN_ROOT/$backend/progress.jsonl" || break
done
```

复用 Track F 的同步计时探针，预热 1–4 步，保留 5–12 步，补测 Layer 对照。核对真实梯度的 SVD 回退比例、`eigh_tiered` 和动态索引同步成本、有效更新、loss、导出一致性及峰值 allocated/reserved。

## SM86 生产路径实测（Wave 4 Track J）

2026-12-25（UTC+8），分支 `codex/wave4-energy-eq-gpu`（基线 `99a37926`），物理卡 0（SM86，20480 MiB，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`）。复用 Track F 的 Anima BF16 eager 配置与缓存（896×1200、rank/alpha 16、seed 42、batch 1、累积 1），每臂 12 步、预热第 1–4 步、保留第 5–12 步；探针额外以 CUDA Event 记录 `whiten_lora_gradients` 子阶段耗时与 `_batched_polar` 内 `_svd_polar` 回退矩阵数。五臂均 `12/12` 有效更新、0 跳步、0 OOM、840 keys / 280 非零 `up` / 0 非有限、折叠校验全部一致（`mismatch=[]`）。证据根 `output/runs/wave4-energy-eq-gpu-20261225/`（gitignore）。

| 臂 | 第 5–12 步原始 ms | 中位 ms | 白化子阶段中位 ms | vs Base | vs Layer | 峰值 A / R / 整卡 (MiB) | SVD 回退矩阵 | 平均 / 末步 loss | SHA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Base | 914.03, 893.67, 888.55, 946.21, 884.97, 898.61, 906.92, 917.07 | 902.76 | 0.00 | 0.00% | — | 5330.20 / 5442.0 / 5824 | 0 / 0 | 0.192602 / 0.092122 | `6c232036ca7e` |
| Layer | 953.34, 912.92, 909.10, 910.72, 902.96, 925.89, 939.06, 885.62 | 911.82 | 0.00 | +9.05 ms (+1.00%) | 0.00% | 5330.20 / 5442.0 / 5824 | 0 / 0 | 0.191238 / 0.091188 | `0577d012ed82` |
| Eq_svd | 1547.38, 1488.51, 1538.96, 1569.53, 1580.38, 1650.40, 1474.64, 1537.74 | 1543.17 | 654.05 | +640.41 ms (+70.94%) | +631.35 ms (+69.24%) | 5330.20 / 5444.0 / 5838 | 0 / 4704 | 0.192822 / 0.092201 | `29785128bcf6` |
| Eq_eigh | 1132.46, 1164.39, 1143.86, 1105.67, 1085.26, 1103.47, 1156.16, 1126.82 | 1129.64 | 217.29 | +226.88 ms (+25.13%) | +217.82 ms (+23.89%) | 5330.20 / 5446.0 / 5840 | 3734 / 4704 (79.38%) | 0.192851 / 0.092193 | `ad2d4d9e6fad` |
| Eq_ns | 1206.51, 1207.52, 1188.47, 1227.42, 1165.31, 1168.67, 1227.97, 1220.91 | 1207.01 | 281.07 | +304.25 ms (+33.70%) | +295.19 ms (+32.37%) | 5330.20 / 5442.0 / 5836 | 4508 / 4704 (95.83%) | 0.192849 / 0.092194 | `759a37269830` |

关键结论：

- 相比逐层 `Eq_svd`，历史 `Eq_eigh` 基线将白化子阶段从 `654.05 ms` 降至 `217.29 ms`（**`3.01×`**），整步时间缩短 **`413.53 ms`**（相对 `Layer` 的增量由 `+631.35 ms / +69.24%` 降至 `+217.82 ms / +23.89%`），峰值 allocated 零额外增长（`5330.20 MiB`）。`Eq_ns` 白化子阶段为 `281.07 ms`（`2.33×`），整步缩短 `336.16 ms`。
- 12 步 loss 差异极小：`max|Eq_svd - Eq_eigh| = 1.282e-4`（末步 `7.235e-6`），`max|Eq_svd - Eq_ns| = 1.281e-4`（末步 `7.018e-6`）。
- 真实 Anima LoRA 梯度条件数显著差于合成正态矩阵：`Eq_eigh` 有 `3734/4704`（79.38%）触发批量 SVD 回退，`Eq_ns` 有 `4508/4704`（95.83%）触发回退；即便如此，分块批量回退仍显著快于 392 次逐层 SVD。
- 本轮未包含 400+ 步长训画质/CMMD 评估，仅覆盖 SM86 单卡短窗口性能与数值一致性。

## `batched_svd` vs `eigh` 头对头 SM86 实测（Wave 5 Track L / M3）

2026-12-25（UTC+8），分支 `codex/wave5-batched-svd-and-drift`（commit `e8966225`），物理卡 0（SM86，20480 MiB，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`）。新增 `DRAGON_ENERGY_EQ_WHITEN_BACKEND=batched_svd`（跳过前置 Gram-`eigh`/`ns`，直接对分块堆叠张量调用 `torch.linalg.svd`），在相同配置文件与缓存下复测高回退率（Anima 28L，12 步，测量第 5–12 步）与低回退率（MOSS-Image 42L，8 步，测量第 4–8 步）两族。证据根 `output/runs/wave5-batched-svd-gpu-20261225/`（gitignore）。

| 臂 | 测量步原始 ms | 中位 ms | 白化子阶段中位 ms | 峰值 A / R (MiB) | 回退 / 直接 SVD 矩阵 | 平均 / 末步 loss | SHA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| anima_eigh | 1155.22, 1173.88, 1188.95, 1171.16, 1116.49, 1115.60, 1059.87, 1079.98 | 1135.85 | **221.04** | 5330.2 / 5446.0 | 3730/4704 (79.29%) / 0 | 0.192841 / 0.092179 | `2052bbf8a217` |
| anima_batched_svd | 1134.51, 1102.39, 1101.42, 1143.45, 1131.62, 1088.89, 1101.59, 1079.66 | 1101.99 | 239.87 | 5330.2 / 5442.0 | 0/4704 / 4704 | 0.192829 / 0.092171 | `eea95c1311a5` |
| moss_eigh | 2696.81, 2696.62, 2690.01, 2683.86, 2692.97 | **2692.97** | **41.07** | 9759.3 / 10502.0 | 189/2688 (7.03%) / 0 | 0.611719 / 0.632515 | `ff130dbb38da` |
| moss_batched_svd | 2873.25, 2878.89, 2891.94, 2882.66, 2882.05 | 2882.05 | 220.50 | 9759.3 / 10500.0 | 0/2688 / 2688 | 0.611683 / 0.632496 | `33a4a4146abc` |

关键结论：

- **数值一致性**：`anima_eigh` vs `anima_batched_svd` 的 12 步 `max|Δloss| = 1.006e-4`（末步 `7.883e-6`）；`moss_eigh` vs `moss_batched_svd` 的 8 步 `max|Δloss| = 1.189e-4`（末步 `1.901e-5`）。四份 `probe.safetensors` 全部 0 非有限张量、Anima `280/280` 与 MOSS `168/168` `lora_up` 非零（注：Anima 通用探针未按融合 `qkv_proj`/`kv_proj` 拆键映射且 Anima checkpoint 默认不写 `ss_model_family`，退出码为 1 但训练、保存与独立权重校验均完整通过）。
- **Wave 5 当时保持 `eigh` 为默认后端**：低回退率 MOSS 42L 上 `eigh` 白化子阶段比 `batched_svd` 快 **`5.37×`**（`41.07` vs `220.50 ms`，整步快 `189.08 ms`）；即便在 `79.29%` 极端回退率的 Anima 28L 上，`eigh` 的白化子阶段（`221.04 ms`）仍快于 `batched_svd`（`239.87 ms`），整步时间窗口基本重叠。该历史结论已由 R35 GA102 分层实测覆盖，`batched_svd` 仍保留为显式环境变量对比选项。
- CPU 单线程微基准（Intel Xeon E5-2686 v4，合成 392 矩阵，6 轮中位）：`eigh 219.34 ms`、`ns 221.41 ms`、`legacy 635.32 ms`、`batched_svd 663.94 ms`（`rel_L2=0`）、`svd 686.50 ms`。

## Anima 回退根因诊断与 `eigh_fp64` 五族 SM86 实测（Wave 6 Track O / P）

2026-12-25（UTC+8），分支 `codex/integration-wave6`，物理卡 0（SM86，20480 MiB，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`）。证据根 `output/runs/wave6-anima-fallback-diag/`、`output/runs/wave6-eigh-fp64-ab/`、`output/runs/wave6-track-p-gpu/`（gitignore）。

### 1. 放宽 FP32 Gram 阈值不安全（Anima 12 步分层诊断）

Gram 矩阵平方了条件数，在 Anima 第 2/6/10 步共 `1176` 个真实梯度矩阵上对比 exact `_svd_polar`：

| FP32 阈值 (`λ_min/λ_max`) | 通过比例 | `max_rel_err` | `p99_rel_err` |
| --- | ---: | ---: | ---: |
| `> 1e-4`（tiered 首层） | 17.01% (`200/1176`) | `1.304e-3` | `7.884e-4` |
| `> 1e-5` | 42.09% (`495/1176`) | `1.144e-2` | `6.865e-3` |
| `> 1e-6` | 59.78% (`703/1176`) | `8.550e-2` | `6.499e-2` |
| `> 1e-7` | 70.07% (`824/1176`) | `3.375e-1` | `1.732e-1` |
| **FP64 `> 1e-11`** | **83.33% (`980/1176`)** | **`1.441e-4`** | — |

分层检查表明：Anima 14 个参数组中有 10 组在 FP64 `eigh` 下回退率为 **`0.0%`**，`cross_out.down` 由 `100.0%` 降至 `7.1%`；仅 `cross_kv.{down,up}`（`90.5% / 69.0%`）与 `cross_out.up`（`65.5%`）存在真实秩亏或近零特征值，继续交由 `_svd_polar` 处理。第 6 步真实梯度块（13 chunks / 392 矩阵）单独计时：`eigh_1e4 209.53 ms`、`eigh_1e5 142.69 ms`、`eigh_1e6 102.94 ms`、`eigh_fp64_1e12 66.87 ms`、`batched_svd 208.91 ms`。

### 2. 五族生产训练端到端对比（`eigh` FP32 vs opt-in `eigh_fp64`）

`DRAGON_ENERGY_EQ_WHITEN_BACKEND=eigh_fp64`（`rel_tol=1e-11`，Gram 与 `matrix @ inverse64` 全程 FP64，CPU 验证 `logspace(0, -3)` 与 FP64 SVD 误差仅 `7.45e-9`，MPS 显式报错拒绝）。端到端 SM86 实测：

| 模型族 | `eigh` (FP32) 白化 ms | `eigh` 回退率 | `eigh_fp64` 白化 ms | `eigh_fp64` 回退率 | `eigh_fp64` 整步 ms | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Anima 28L (12 步) | 225.12 | 79.21% (`3726/4704`) | **81.86** (**`2.75×` 快**) | **15.54%** (`731/4704`) | **932.00**（vs `1107.00`，`-175 ms`） | FP64 完胜，显存 `+0.00 MiB`，`max|Δloss|=1.370e-4` |
| MOSS 42L (8 步) | 39.73 | 6.92% (`186/2688`) | **27.65** (**`1.44×` 快**) | **0.00%** (`0/2688`) | **2674.50**（vs `2712.50`，`-38 ms`） | FP64 完胜，显存 `-2.0 MiB`，`max|Δloss|=1.947e-4` |
| Z-Image 30L (8 步)¹ | 59.45 | 16.08% (`350/2176`) | **32.02** (**`1.86×` 快**) | **0.00%** (`0/2176`) | 2947.50（含校准） | FP64 完胜，0 回退 |
| Qwen 2.1 32L (8 步)¹ | 33.11 | 6.98% (`143/2048`) | **32.19** (`1.03×` 快) | **0.00%** (`0/2048`) | 3126.50（含校准） | FP64 持平略快，0 回退 |
| Krea-2 28L (8 步)¹ | **76.11** | **0.83%** (`26/3136`) | 151.98 (`2.00×` 慢) | **0.00%** (`0/3136`) | 9903.00（含 2 次 ~11s 抖动） | **SM86 下 FP32 更快** |

¹ 三族 `eigh` 基线取自 Wave 5 Track M2（`channel_scaling_alpha=0.0`），`eigh_fp64` 取自 Wave 6 Track P（启用 `calibrate_channel_stats.py` 生成的 RMS 校准三元联合均衡，`channel_scaling_alpha=1.0`）。

### 3. Wave 6 的历史默认后端决策

- Wave 6 当时维持 `eigh`（FP32），原因是 Krea-2 的 MLP 矩阵宽达 `16384`，在消费级 SM86 上全量 FP64 `bmm` 反而比 FP32 `eigh` 慢一倍。分级回退是后续方向，已在 R35 实现并由 GA102 表验证。

## R36 默认切换与 R35 GA102 实测

R35 在 GA102 上完成 `eigh_tiered`、FP32 `eigh` 与 FP64 `eigh` 的白化子阶段对比。形状按模型族实测矩阵给出，`20% 病态` 表示合成批中约五分之一矩阵进入病态分层路径。以下数值沿用 R35 实测记录，本轮无 GPU，未重复测量。

| 模型族 | 矩阵形状 | 工况 | `eigh_tiered` ms | `eigh` ms | `eigh_fp64` ms | SVD 回退 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Anima | `[28,64,2048]` | 良态 | 2.44 | **2.17** | 6.16 | 0 | tiered 接近 `eigh` |
| Anima | `[28,64,2048]` | 20% 病态 | **5.14** | 10.77 | 5.41 | 5 | tiered 胜过 `eigh`，接近 FP64 |
| MOSS-Image | `[42,64,3072]` | 20% 病态 | **6.37** | 14.96 | 10.32 | 8 | tiered 胜过两种全量 `eigh` |
| Krea-2 | `[28,128,16384]` | 良态 | 13.79 | **13.31** | 77.84 | 0 | tiered 与 `eigh` 同量级 |
| Krea-2 | `[28,128,16384]` | 20% 病态 | **34.74** | 38.14 | 77.56 | 5 | tiered 胜过 `eigh` 与 FP64 |

GA102 表覆盖静态白化子阶段，不能替代生产训练验收。尚未跑多种子 400+ 步长训画质验收，R36 默认切换仍需上卡完成画质、loss 漂移、显存与真实训练稳定性复核。
