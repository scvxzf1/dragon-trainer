# Krea-2 13B AQLoRA × HIGGS 正交融合与注意力敏感度加权（GA102 实测报告，2026-12-10）

状态：阶段快照（GA102 20 GiB 五臂受控热测已完成：同预算下 NF4 引入 `alpha_attn=2.0` 将步 0 LoRA 梯度 `global_cos` 推升至 `0.64948` 且消除负余弦层；HIGGS 2D 4-bit `W_eff` 在 `alpha_attn=1.0` 下步 0 `global_cos` 已达 `0.52039`，但 `alpha_attn=2.0` 未进一步提升梯度余弦；长训画质与真实 packed HIGGS 训练显存仍待验证）

## 1. 目标与历史背景

承接 [krea2_aqlora_mixed_nf4_ga102_20261207.md](krea2_aqlora_mixed_nf4_ga102_20261207.md) 的阶段结论，本轮在分支 `codex/aqlora-higgs-hybrid` 检验两个具体问题：

1. **注意力敏感度加权项 $\alpha_{\text{attn}}$ 能否解决步 0 梯度方向退化**：在同显存/字节预算与 `scope="main-blocks"` 条件主干保护下，把 `alpha_attn` 从 `1.0` 提升至 `2.0`，能否显著提升步 0 LoRA 梯度 `global_cos`（对照历史 `dit_aqlora_main_blocks` 的 `0.39976` 与偏注意力保护的 `0.510`）而不牺牲峰值显存与步时？
2. **HIGGS 2D 4-bit 与 NF4 在同预算下的数值保真与梯度对照**：在真实 Krea-2 13B 整模权重与同 `scope="main-blocks"` 下，评估 `higgs_2d4b`（`alpha_attn=1.0 / 2.0`，`h=64`）相对 `nf4` 的前向漂移与步 0 梯度一致性。

## 2. 环境快照与固定控制条件

- **采样时间**：`2026-12-10T14:02:04+08:00`（`tasks.py env-snapshot`）
- **源码基线**：分支 `codex/aqlora-higgs-hybrid`（基于 `dev` `e711cec6cf7cbe25b14188a36a8ffea17d0b4bad`，含本分支新增多格式评分器、混合 manifest、五臂探针及 CUDA 分块修复）
- **软件栈**：Python `3.13.9`、PyTorch `2.10.0+cu129`、CUDA build `12.9`、`bitsandbytes 0.49.2`、NVIDIA Driver `580.196.07`
- **硬件与链路**：GPU 0 `NVIDIA Graphics Device`（GA102 20 GiB，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，PCIe Gen3 ×16 满载，空载 48 / 20480 MiB，25 °C；运行环境变量 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`）
- **固定资产与超参**：
  - 源权重：`krea2_raw_bf16.safetensors`（SHA-256 `f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7`）
  - 数据集：`post_image_dataset/lora` 中 6 个真实 `896×1200` 缓存样本（4 训 + 2 留出），4 个固定 $\sigma \in \{0.15, 0.35, 0.65, 0.85\}$，步 0 梯度评估 $\sigma=0.5$
  - 训练配置：plain LoRA `rank=16, alpha=8.0, lr=1e-4, AdamW`、`gradient_checkpointing=full`、`torch_compile=False`、`attn_mode=torch`、`seed=20261207`、`scope="main-blocks"`、`keep_bf16_ratio=0.15`、`budget_mode="param_ratio"`
  - 运行隔离：每臂独立子进程；产物与日志保存在 `output/tests/aqlora_higgs_hybrid_ga102_20261210/`

## 3. 五臂受控实测原始指标

`bf16_oracle`（`blocks_to_swap=20`，峰值 `15,481.2 / 16,064.0 MiB`）参考指标：`all_pre_mse = 0.182204`、`val_pre_mse = 0.207593`、`step0_grad_tensors = 196`。

| 臂 | 显存与执行口径 | $\alpha_{\text{attn}}$ | 候选保留 / 候选 Attn 保留 | 产物或估算 packed (MiB) / bpw | 前向 `mean_rel_l2` ↓ / `cos` ↑ | 步 0 LoRA 梯度 `global_cos` ↑ / `mean_layer_cos` ↑ / `min_layer_cos` ↑ | 峰值 alloc / res (MiB) | 稳态步时 median (s, steps 2..9) | 留出集 `val_pre → val_post` MSE ↓ |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `nf4_aqlora_alpha1` | 真实 packed bnb NF4（swap=0，10 步） | 1.0 | 57/224 \| 44/112 (39.3%) | 9,822.2 / 6.426 | **0.01362** / **0.99986** | -0.08711 / 0.54169 / -0.80117 | 12,747.3 / 13,400.0 | 12.564 | 0.207936 → 0.207931 |
| **`nf4_aqlora_alpha2`** | **真实 packed bnb NF4（swap=0，10 步）** | **2.0** | **90/224 \| 90/112 (80.4%)** | **9,813.2 / 6.420** | 0.01903 / 0.99976 | **0.64948** / **0.72118** / **+0.22254** | **12,734.5 / 13,380.0** | **12.560** | 0.208111 → 0.208106 |
| `higgs_weff_alpha1` | `W_eff` BF16 模拟（swap=20，仅前向+步 0 梯度） | 1.0 | 33/224 \| 23/112 (20.5%) | 10,278.6* / 6.726* | 0.02619 / 0.99978 | 0.52039 / 0.67526 / -0.22012 | 非 packed 口径 | 未短训 | — |
| `higgs_weff_alpha2` | `W_eff` BF16 模拟（swap=20，仅前向+步 0 梯度） | 2.0 | 61/224 \| 61/112 (54.5%) | 10,282.9* / 6.729* | 0.02550 / 0.99979 | 0.48954 / 0.63043 / -0.31835 | 非 packed 口径 | 未短训 | — |

\* 注：`higgs_weff_*` 的字节与 bpw 为按 `h=64`（FP32 block scale）估算的 packed 存储口径，并非运行期真实 packed VRAM；前向与步 0 梯度通过 `W_eff` 解码权重在 BF16 + `blocks_to_swap=20` 下测得。

分噪声档位前向相对误差（`per_sigma_mean_rel_l2`）：
- `nf4_aqlora_alpha1`：`σ=0.15: 0.02487`、`σ=0.35: 0.01304`、`σ=0.65: 0.00891`、`σ=0.85: 0.00768`（`max_abs=0.3760`）
- `nf4_aqlora_alpha2`：`σ=0.15: 0.03360`、`σ=0.35: 0.01760`、`σ=0.65: 0.01291`、`σ=0.85: 0.01200`（`max_abs=0.4062`）
- `higgs_weff_alpha1`：`σ=0.15: 0.03286`、`σ=0.35: 0.02268`、`σ=0.65: 0.02440`、`σ=0.85: 0.02481`（`max_abs=0.3799`）
- `higgs_weff_alpha2`：`σ=0.15: 0.03154`、`σ=0.35: 0.02188`、`σ=0.65: 0.02408`、`σ=0.85: 0.02449`（`max_abs=0.4297`）

## 4. 工程插曲与性能修复记录

首轮运行 `higgs_weff_alpha1` 时，由于 `hybrid_codecs.py` 原 `chunk_size = max(1, 16384 // size)` 与 `hybrid_scorer.py` 原 `262144` 元素分块过细，对 13B 权重触发了数十万次 Python 循环小核发射，导致单核 CPU 100%、GPU 0% 且耗时超过 27 分钟未完成（已终止）。将 CUDA 路径调整为 `chunk_elems = 524_288`、`tile_elems = 4_194_304` 后，整模 13B HIGGS 评分耗时降至 `44.6–44.8 s`，`apply_higgs_weff` 准备耗时降至 `59.6–61.3 s`，两臂均顺利完成且 95 项单测零回归。

## 5. 事实、推论与待验证假设

### 事实（本次实测直接证实）
1. **NF4 路径上 `alpha_attn=2.0` 在零额外显存成本下显著修复步 0 梯度方向**：与 `nf4_aqlora_alpha1` 相比，`nf4_aqlora_alpha2` 产物略少 9 MiB、峰值显存略低 13 MiB、稳态步时持平（`12.560 s` vs `12.564 s`），但候选 Attention 保留率从 `39.3%` 升至 `80.4%`，步 0 梯度 `global_cos` 从 `-0.08711` 跃升至 `0.64948`、`mean_layer_cos` 从 `0.54169` 升至 `0.72118`、`min_layer_cos` 从 `-0.80117` 翻正至 `+0.22254`（同步伴随前向 `mean_rel_l2` 从 `0.01362` 小幅回调至 `0.01903`）。
2. **无注意力加权时，HIGGS 2D 4-bit 的步 0 梯度显著稳于 NF4**：同样 `alpha_attn=1.0` 下，`higgs_weff_alpha1` 仅保留 `20.5%` 候选 Attention 层，步 0 `global_cos` 已达 `0.52039`（`mean_layer_cos = 0.67526`），远高于 `nf4_aqlora_alpha1`（`-0.08711` / `0.54169`）。
3. **HIGGS 在 `alpha_attn=2.0` 下出现梯度轻微回调**：`higgs_weff_alpha2` 改善了前向 `mean_rel_l2`（`0.02619 → 0.02550`）和 `global_rel_l2`（`1.249 → 1.186`），但 `global_cos` 从 `0.52039` 微降至 `0.48954`，且整体前向 `mean_rel_l2` 仍高于 `nf4_aqlora_alpha2`（`0.01903`）。

### 推论与待验证假设（尚未实证，不可外推为定论）
- **推论**：对 NF4 而言，Attention 投影层的标量量化误差是步 0 反向梯度失真的主要来源，因此 `alpha_attn=2.0` 收益巨大；而 HIGGS 2D 4-bit 通过 Hadamard 旋转与二维联合格点天然降低了 Attention 层梯度失真，继续用 `alpha_attn=2.0` 挤占 MLP BF16 预算反而可能削弱部分 MLP 梯度保真。
- **待验证假设**：
  1. `nf4_aqlora_alpha2` 在 400 步长训下的留出集 MSE 与生成图像视觉还原（尤其是发色一致性）是否同步优于 `dit_aqlora_main_blocks`；
  2. 将 HIGGS 码本切换为上游 Pagès-Printems 原始 256×2 表并增大 `hadamard_size`（256/1024）、配合更温和的 `alpha_attn ∈ [1.2, 1.5]` 后，前向 `mean_rel_l2` 与步 0 `grad_cos` 能否全面反超 `nf4_aqlora_alpha2`；
  3. 真实 packed HIGGS 4-bit 训练路径（非 `W_eff` BF16 模拟）在 SM80–SM120 上的真实峰值显存与步时。

## 6. 复现命令

```bash
PY="/mnt/ssd/训练器相关/dragon-trainer/.venv/bin/python"
SRC="/mnt/ssd/训练器相关/dragon-trainer/models/diffusion_models/krea2_raw_bf16.safetensors"
DS="/mnt/ssd/训练器相关/dragon-trainer/post_image_dataset/lora"
RUN_DIR="/mnt/ssd/训练器相关/dragon-trainer/output/tests/aqlora_higgs_hybrid_ga102_20261210"

for ARM in bf16_oracle nf4_aqlora_alpha1 nf4_aqlora_alpha2 higgs_weff_alpha1 higgs_weff_alpha2; do
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
    "$PY" scripts/quantization/probe_krea2_hybrid_ab.py \
      --arm "$ARM" --run-dir "$RUN_DIR" --source "$SRC" --dataset-dir "$DS" \
      --scope main-blocks --keep-bf16-ratio 0.15 --budget-mode param_ratio \
      --steps 10 --warmup-steps 2 --score-device cuda:0
done
```
