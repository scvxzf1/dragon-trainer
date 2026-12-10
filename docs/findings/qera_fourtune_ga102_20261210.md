# Krea-2 13B QERA / FourTune 冻结低秩量化误差补偿 GA102 实测（2026-12-10）

状态：边界结果（已止损封存）。五臂受控 GA102 20 GiB 热测已完成：无权重 `exact_svd`（`rank=32`）反而导致步 0 LoRA 全局梯度余弦从 `0.64889` 暴跌至 `0.01043`；激活感知 `diag_scale` 将前向漂移降低 `8.8%`（`0.01903 → 0.01735`）、留出集 `val_post_mse` 降至 `0.208016`，但步 0 全局梯度余弦（`0.63487`）仍未追平 `nf4_aqlora_alpha2`（`0.64889`）且带来 `+157 MiB` 峰值显存与 `+3.3%` 步时及校准开销。当前 ROI 不支持合入默认训练主链，代码原型与实验脚本封存于分支 `codex/qera-fourtune-stabilizer`。

## 1. 背景与实验口径

- **研究问题**：在 `nf4_aqlora_alpha2`（`scope="main-blocks"`、`keep_bf16_ratio=0.15`、`alpha_attn=2.0`）的基础上，给冻结 NF4 线性层挂载无参数（`register_buffer(..., persistent=False)`）的 rank-32 BF16 低秩残差修正 $W_{\text{eff}} \approx \widehat{W} + AB$（QERA / FourTune 闭式方案），能否：(1) 进一步改善前向与步 0 LoRA 梯度对齐；(2) 在 `keep_bf16_ratio=0.0`（224 个主块全量化）更低显存下逼近 15% 预算基线。
- **环境快照**：采样时间 `2026-12-10T22:40:49+08:00`（续跑采样 `2026-12-10T23:17:30+08:00`）；源码基线 `codex/qera-fourtune-stabilizer`（基于 `dev @ 33178fb3`）；Python `3.13.9`、PyTorch `2.10.0+cu129`、CUDA `12.9`、Driver `580.196.07`、`bitsandbytes 0.49.2`；GPU 0 `NVIDIA Graphics Device`（GA102 20 GiB，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，空载 `48 / 20480 MiB`，负载 PCIe Gen3 ×16，`342.9–346.7 W`，`75–76 °C`）。
- **固定对照组**：Krea-2 13B `krea2_raw_bf16.safetensors`、`post_image_dataset/lora` 中 6 个真实 `896×1200` 缓存样本（4 训 + 2 留出）、$\sigma \in \{0.15, 0.35, 0.65, 0.85\}$（步 0 梯度 $\sigma=0.50$）、plain LoRA `rank=16, alpha=8.0, lr=1e-4, AdamW`、full gradient checkpointing、`torch_compile=False`、`attn_mode=torch`、`10` 步（前 2 步预热，稳态窗口 `[2, 9]`）。`bf16_oracle` 使用 `blocks_to_swap=20`，其余四臂 `blocks_to_swap=0`。
- **原始证据目录**（未受 Git 跟踪）：`output/tests/qera_fourtune_ga102_20261210_run2/`。
- **历史中断记录**：首次序列跑第 3 臂时因外部并发训练任务（`PID 77320`）抢占 `15.4 GiB` 显存触发 OOM 退出；待卡完全空闲（`48 MiB`）后，完整重采 `env_snapshot_resume.txt` 并连续无中断跑完第 3–5 臂（复用同一 `oracle_ref.pt` 与 `mixed_nf4` 缓存），5 臂退出码均为 `0`。

## 2. GA102 五臂受控实测结果

| 臂 | 底座 / Stabilizer 字节 (MiB) | 峰值 alloc / res (MiB) | 稳态步时 median (s) | 前向 `mean_rel_l2` ↓ / `cos` ↑ | 步 0 LoRA 梯度 `global` / `mean_layer` / `min_layer` cos ↑ | 步 0 `global_rel_l2` ↓ | 留出集 MSE (`pre → post`) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_oracle`（swap=20） | 24,452.3 / 0 | 10,905.2 / 11,756.0 | 11.3816 | `0` / `0.999981` | 参考 | `0` | `0.207593 → 0.207607` |
| **`nf4_aqlora_alpha2`**（基线） | 9,813.0 / 0 | 12,746.5 / 13,380.0 | **12.5810** | `0.019028` / `0.999761` | **`0.64889`** / `0.72097` / **`+0.22336`** | **`0.80618`** | `0.208111 → 0.208098` |
| `nf4_aqlora_alpha2_qera_svd`（`exact_svd`） | 9,813.0 / 153.0 | 12,899.9 / 13,478.0 | 13.0738 | `0.018054` / `0.999782` | **0.01043** / `0.54187` / `-0.36253` | 1.69551 | `0.208045 → 0.208048` |
| `nf4_aqlora_alpha2_qera_act`（`diag_scale`） | 9,813.0 / 153.0 | 12,903.3 / 13,460.0 | 12.9950 | **`0.017351`** / **`0.999793`** | `0.63487` / **`0.72747`** / `+0.21423` | `0.81845` | **`0.208027 → 0.208016`** |
| `non_block_nf4_qera_svd`（0% 主块 BF16） | **7,248.5** / 204.8 | **10,418.2 / 11,050.0** | 13.3180 | `0.021890` / `0.999694` | `0.32809` / `0.62228` / `-0.37492` | 1.17422 | `0.208311 → 0.208306` |

分噪声档位前向相对 L2 误差（`per_sigma_mean_rel_l2`）：
- `nf4_aqlora_alpha2`：`0.15: 0.03360`、`0.35: 0.01760`、`0.65: 0.01291`、`0.85: 0.01200`（`max_abs=0.40625`）；
- `nf4_aqlora_alpha2_qera_svd`：`0.15: 0.03205`、`0.35: 0.01672`、`0.65: 0.01220`、`0.85: 0.01124`（`max_abs=0.375`）；
- `nf4_aqlora_alpha2_qera_act`：**`0.15: 0.03156`、`0.35: 0.01604`、`0.65: 0.01137`、`0.85: 0.01042`**（`max_abs=0.3535`）；
- `non_block_nf4_qera_svd`：`0.15: 0.03839`、`0.35: 0.02037`、`0.65: 0.01479`、`0.85: 0.01401`（`max_abs=0.4453`）。

全部 3 个 QERA 臂均满足冻结隔离契约：`stabilizer_parameters_in_lora = 0`，10 步训练后 `stabilizer_bitwise_unchanged = True`。全模 134 层（`auto` 走 randomized low-rank SVD）QERA 求解耗时仅 `10.27 s`（无权重）或 `15.87 s 校准 + 13.80 s 求解`（`diag_scale`）。

## 3. 机制归因与 ROI 止损结论

### 事实（本次实测直接证实）
1. **无激活加权的 `exact_svd`（`rank=32`）严重破坏全局 LoRA 梯度方向**：虽然 134 层 Frobenius 残差均有微弱下降（均值 `1.0000 → 0.9917`）且前向相对 L2 下降 `5.1%`，但步 0 `global_cosine` 从 `0.64889` 跌至 `0.01043`、`global_rel_l2` 升至 `1.69551`、最小层余弦跌至 `-0.36253`，且 10 步留出集 MSE 未降反微升（`0.208045 → 0.208048`）。`0%` 主块 BF16 臂虽省下 `2.33 GiB` 显存，但全局梯度余弦仅 `0.32809`、前向与留出集全面落后，不能替代 15% 混合精度保护。
2. **激活感知 `diag_scale` 验证了数学对齐但不构成正 ROI**：通过 4 样本输入 RMS 加权（`mean_weighted_after = 0.9470`），`nf4_aqlora_alpha2_qera_act` 完全消除了 `exact_svd` 的梯度崩溃（最小层余弦保持 `+0.21423`，`mean_layer_cosine` 微升至 `0.72747`），并取得全场最低非 Oracle 前向漂移（`0.017351`，降 `8.8%`）与留出集 `val_post_mse`（`0.208016`）；但核心 `global_cosine`（`0.63487`）仍略低于 `nf4_aqlora_alpha2`（`0.64889`），同时增加 `153 MiB` buffer、约 `30 s` 准备耗时与 `+0.41 s/step`（`+3.3%`）前反向双线性分支开销。
3. **代码实现正确性排除 Bug 怀疑**：三臂共用同一 `FrozenQeraStabilizer` 挂载、非方阵 `bitsandbytes` 反量化校准和 `gradient_checkpointing` 链路，仅 `exact_svd` 崩而 `diag_scale` 恢复（`mean_layer_cosine = 0.72747`），证明现象源于 NF4 块量化近似各向同性残差在无输入尺度加权时仅靠 `rank=32` 吸收了低频误差、反而扰动高激活幅度方向。

### 结论
- **不合入 `dev` 训练主链**：在 Krea-2 13B NF4 上，额外 `153 MiB` 显存与 `+3.3%` 步时花在 rank-32 冻结低秩修正上的收益明显不如直接用 [AQLoRA × HIGGS GA102 实测](aqlora_higgs_hybrid_ga102_20261210.md) 中的 `nf4_aqlora_alpha2`（保留更多关键 BF16 层、零额外运行时线性层开销）。
- **资产封存**：QERA 闭式求解器（`library/quantization/qera_stabilizer.py`）、冻结挂载与 sidecar（`library/quantization/qera_mount.py`）、探针与 CPU 单测（33 项）及实验文档完整封存于分支 `codex/qera-fourtune-stabilizer`，主干 `dev` 仅合入本 findings 结论。

## 4. 复现命令（位于 `codex/qera-fourtune-stabilizer` 分支）

```bash
PY=.venv/bin/python
SRC=models/diffusion_models/krea2_raw_bf16.safetensors
DS=post_image_dataset/lora
RUN_DIR=output/tests/qera_fourtune_ga102_20261210_run2

for ARM in bf16_oracle nf4_aqlora_alpha2 nf4_aqlora_alpha2_qera_svd \
  nf4_aqlora_alpha2_qera_act non_block_nf4_qera_svd; do
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
    "$PY" scripts/quantization/probe_krea2_qera_ab.py \
      --arm "$ARM" --run-dir "$RUN_DIR" --source "$SRC" --dataset-dir "$DS" \
      --qera-rank 32 --qera-dtype bfloat16 --qera-svd-method auto \
      --steps 10 --warmup-steps 2 --score-device cuda:0
done
```
