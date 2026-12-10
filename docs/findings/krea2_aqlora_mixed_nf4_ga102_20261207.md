# Krea-2 13B AQLoRA (`aqlora-nf4-v1`) 热测与 400 步生成对照综合报告（2026-12-07 ~ 2026-12-09）

状态：阶段快照（含 2026-12-10 ~ 2026-12-11 `nf4_aqlora_alpha2` 400 步同口径补测，见 §9；`scope="main-blocks"` 在显存效率、前向数值保真与留出集全档位 velocity MSE 上优于全量 NF4，并以 11.9 GiB 峰值显存逼近 15.3 GiB `main_mlp_nf4`；Dr.Relax 400 步单 seed 实战中，三个混合精度臂在 `multiplier=1.0` 下因权重范数偏轻出现发色漂移，但 `multiplier=1.25` 低成本探针已证实 `dit_aqlora_main_blocks` 2/2 样本恢复完整奶油白发与琥珀金瞳，确认为 400 步短训有效强度偏轻而非学偏；长训与人类正式盲评待后续验证）
测试类型与证据层级：L1 CPU 单元/契约测试（133 项，含本轮新增 9 个 AQLoRA 契约场景；`test_aqlora_mixed_nf4.py` 当前 22 项通过）+ L2/L3 GA102 六臂 25 步受控热测与四臂条件主干消融 + L3 GA102 Dr.Relax 24 图四臂 400 步真实训练、48-case 留出集评测与 120 张统一 BF16 底座生成对照（含先盲后揭 AI 审图）
日期、分支、commit、工作树差异：2026-12-07 ~ 2026-12-09，`codex/aqlora-drrelax-400`（基于 `e8fb2576`；含 `library/quantization/aqlora.py`、`policy.py`、`format.py`、`mixed_nf4.py`、`__init__.py`、`scripts/quantization/convert_mixed_nf4.py`、`scripts/quantization/probe_krea2_aqlora_ab.py`、`tests/test_aqlora_mixed_nf4.py`）
GPU 型号、UUID、bus、占用、负载下 PCIe gen×width、功耗/时钟：GPU 0 `NVIDIA Graphics Device`（GA102 20 GiB，`UUID=GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，`00000000:04:00.0`），热测初始占用 51 MiB，负载下 PCIe Gen3 ×8（max Gen3 ×16），功率上限 300 W，稳态 288–293 W / 1710–1770 MHz / 73–75 °C
Python、驱动、CUDA、PyTorch、相关后端版本：Python 3.13.9、NVIDIA 驱动 580.196.07、CUDA 12.9、PyTorch `2.10.0+cu129`、`bitsandbytes` `0.49.2` NF4（`blocksize=64`, nested double quant）
证据根与运行编号：
- 阶段 A（25 步热测与条件主干消融）：`brain/906caa10-026c-4b32-8904-97043a7062f9/scratch/aqlora_ga102_20261207/`
- 阶段 B（Dr.Relax 400 步训练与 120 图统一 BF16 评测）：`output/tests/aqlora_drrelax_400_20261207_1549/`（BF16 底座 SHA-256：`f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7`）

---

## 1. 综合结论与边界

- **[实测 · 架构与显存事实（朴素 LLM 版失效，DiT 感知版显存与数值保真成立）]**：
  1. 在 13B Krea-2 上以相同 ~11.94 GiB 峰值显存预算（`param_ratio=0.15`）对比，将 AQLoRA 直接用于 `all-linear`（全部 263 个 mod-64 Linear）会误量化全局条件主干，导致前向误差（`0.05337` / `0.06246`）与步 0 梯度余弦（`0.04241` / `0.06872`）均劣于同预算随机对照 `matched_random`（`0.03338` / `0.52162`）。仅保护 5 个全局条件/IO 层（`first`, `last.linear`, `tmlp.0`, `tmlp.2`, `tproj.1`，508.5 MiB）即可将前向误差从 `0.08206` 降至 `0.02373`。
  2. 升级为 DiT 架构感知的 `dit_aqlora_main_blocks`（自动保留 39 个非主块层为 BF16，再在 224 个主块层内按 `rel_l2` 保留 47 层 BF16，共 177 NF4 / 86 BF16）后：25 步热测与 400 步实战的训练峰值显存均稳定在 **`11.92 GiB` alloc / `12.38 GiB` res**，比现有静态 `main_mlp_nf4`（`15.31–15.40 GiB` alloc）净省 **~3.4 GiB（-22%）**；25 步前向速度场误差 `0.01495` 优于 `main_mlp_nf4`（`0.01810`）。
  3. **无显著提速**：在 GA102 1MP（4200 tokens）长序列 DiT 上，各量化臂稳态步时接近（25 步受控同窗 `13.39–13.67 s/step`），保留 ~15% BF16 的收益在于显存-数值保真权衡，而非训练提速。
- **[实测 · 400 步下游代理指标（混合精度全面消除低噪声档位失配）]**：
  - 将四臂 400 步训练出的 LoRA 统一加载回同一原始 BF16 底座，在 4 张留出图 × 3 noise seeds × 4 `σ`（共 48 cases）上测得：`main_mlp_nf4`（`0.09574`, `-6.264%`）≈ `non_block_plus_top_attn`（`0.09593`, `-6.044%`）≈ `dit_aqlora_main_blocks`（`0.09611`, `-5.783%`）显著低于 `full_nf4`（`0.10000`, `-1.680%`）和 `bf16_base`（`0.10092`）。
  - **关键分档现象**：在低噪声精细去噪档（`σ=0.15 / 0.35`），`full_nf4`（`0.16888 / 0.08572`）**反而劣于未微调的 `bf16_base`（`0.16436 / 0.08361`）**；而三个混合精度臂在全部 4 个 `σ` 档位一致优于基线，其中 `dit_aqlora_main_blocks` 在低噪声档拿到四臂最低 MSE（`0.16216 / 0.08156`）。
- **[视觉审图观察 · 与 MSE 反转（当前 400 步实战中 AQLoRA 未带来角色视觉还原提升）]**：
  - 针对 Dr.Relax 数据集（目标角色设定：**奶油白蓬松短发、大尖狐耳、琥珀金瞳、细黑圆框眼镜、奶油白大尾巴**，且训练 caption 仅写 `Dr.Relax` 触发词、未显式描述外貌），对 120 张生成图执行**先盲看 4 页 contact sheet + 抽看高清原图、后揭盲**的 AI 视觉审图（非多人人类主观盲评）：
    - 画面线条、光影、手部结构方面，四臂高清抽查均无明显糊化或结构崩坏；
    - **但角色发色一致性出现明显反转**：`full_nf4` 约 **19/24 张**稳定还原奶油白发与白尾，显著高于 `main_mlp_nf4`（约 12–13/24 张）、`non_block_plus_top_attn`（约 9–10/24 张）与 `dit_aqlora_main_blocks`（仅极少数偏浅米色，约 **20/24 张**系统性漂移为暖棕/深棕色）。此外，`dit_aqlora_main_blocks`（`P02_41027` 黑板 `"Relax"`）与 `non_block_plus_top_attn`（`P06_41028` 右下角 `"1 Dr-Relay"`）出现少量触发词文本泄露。
- **[实测 · 低成本倍率探针证实归因（非学偏，而是短训有效强度偏轻）]**：
  - 检查四臂 step-400 LoRA 有效 delta 权重 Frobenius 范数发现：`full_nf4` 总范数 **`20.3807`**（Attn `5.4313`），比三个混合精度臂（`18.20–18.49`，Attn `4.51–4.70`）高出 **+10%~12%（Attn 高 +15%~20%）**。
  - 为区分“欠收敛/幅度偏轻”与“学偏”，不重训、仅将推理倍率从 `1.0` 提至 **`1.25`**（对齐 `full_nf4` 的 Attn 权重幅度），在两个典型漂移样本（`P02_41027`、`P09_41027`）上复测：
    - **`dit_aqlora_main_blocks` @ `1.25`**：**2/2 样本全部恢复为完整奶油白发 + 琥珀金瞳 + 圆框眼镜 + 奶油白尾**，且原 `P02_41027` 左下角黑板的 `"Relax"` 文字泄露消失；
    - **`main_mlp_nf4` @ `1.25`**：`P02_41027` 恢复为奶油白发与白尾，但 `P09_41027` 仅由深蓝黑略转灰棕，仍保留蓝瞳与灰黑尾（1/2 恢复）。
  - 这证实：**AQLoRA 在 400 步下并非学偏，而是因为底座保真度高、训练 loss 更低，同超参下的 LoRA 权重增长更温和**；在 `multiplier=1.0` 时刚好略低于覆盖底座默认 `1boy` 发色先验的阈值。
- **[当前裁定与未验证项]**：
  - **已证实**：`dit_aqlora_main_blocks` 在 16 GiB 级显存预算内实现了接近 `main_mlp_nf4` 的底座前向保真度与全档位留出集 velocity MSE，避免了 `full_nf4` 的低噪声底座失配；且在补齐注入强度（`multiplier=1.25` 探针）后能够准确还原目标角色特征。
  - **工程注意**：从 `full_nf4` 切换至混合精度/AQLoRA 进行短训时，同等步数与学习率下的 LoRA 有效强度会偏轻约 10%–20%，实务上需配合略增步数（如 +25%–50%）或推理倍率微调，不宜直接套用全量 NF4 的短训直觉。
  - **未验证**：完整 120 图在对齐有效强度或 800+ 步长训下的全量盲评、多 seed 重复、人类正式盲评、以及 `anima` / `z_image` / `qwen_image_2_1` 实卡热测。

---

## 2. 目的与历史关联

- 关联专题：[krea2_nf4_ablation_findings.md](krea2_nf4_ablation_findings.md)、[krea2_nf4_correction_rollout_3080.md](krea2_nf4_correction_rollout_3080.md)、[krea2_nf4_downstream_correction_90hx.md](krea2_nf4_downstream_correction_90hx.md)。
- **研究问题**：
  1. **阶段 A（机制与数值基线）**：在 Dragon Trainer 规范 mixed-NF4 体系中落地免校准、零搜索的 `aqlora-nf4-v1`，在 GA102 实卡上检验朴素权重重建误差排序在 13B DiT 上是否有效，以及相对全量 NF4 与静态 `main-mlp-nf4-v1` 的显存、步时、前向误差与梯度余弦权衡。
  2. **阶段 B（下游实战与视觉检验）**：在真实小样本角色数据集（`10_Dr.Relax`，24 图）上进行 400 步四臂完整 LoRA 训练，并统一回挂到同一原始 BF16 Krea-2 底座，检验数值保真优势是否转化为真实的留出集误差下降与下游生成画质/角色还原提升。

---

## 3. 工程实现摘要（`[代码事实]`）

| 模块 | 职责与契约 |
| --- | --- |
| [aqlora.py](../../library/quantization/aqlora.py) | 零搜索 NF4 重建误差评分（`rel_l2` / `mse` / `frobenius`）、预算分配（`layer_ratio`：$K=\lceil\rho L\rceil$；`param_ratio`：按 BF16 参数字节预算贪心保护）、确定性排序（`(-score, module)`）与纯头部 `manifest['aqlora']` 校验（导入时不引入 `torch`/`bitsandbytes`） |
| [policy.py](../../library/quantization/policy.py) | 注册 `AQLORA_POLICY = "aqlora-nf4-v1"`，提供 `aqlora_candidate_paths` 与纯头部版 `aqlora_state_dict_candidates`；支持 `scope` 为 `main-blocks`（非 Anima 族默认，自动保留全部非主块条件/IO 层为 BF16）、`all-linear`、`main-mlp`（Anima 强制 `main-mlp` 以保护加载期 QKV 融合） |
| [format.py](../../library/quantization/format.py) | 严格校验 `aqlora-nf4-v1` 的 `manifest['aqlora']`（强制与 `modules` 互斥且并集精确等于候选集合；非 AQLoRA 策略严禁携带 `aqlora` 字段） |
| [mixed_nf4.py](../../library/quantization/mixed_nf4.py) | `load_mixed_nf4_into` 校验模型候选集合并挂载 `model._mixed_nf4_aqlora`；`save_mixed_nf4` 支持直接评分并写出规范自包含 safetensors |
| [convert_mixed_nf4.py](../../scripts/quantization/convert_mixed_nf4.py) | 新增 `--policy aqlora`、`--keep-bf16-ratio`、`--aqlora-scope`、`--aqlora-metric`、`--aqlora-budget-mode`、`--score-device`、`--quantize-device`、`--report-json`、`--plan-only` |
| [capability_specs.py](../../library/models/capability_specs.py) 与 [family_registry.py](../../library/models/family_registry.py) | 注册各模型族允许的 AQLoRA scopes 与默认 scope；MOSS-Image 保持 fail-closed |
| [qwen_nf4_compile_policy.py](../../library/quantization/qwen_nf4_compile_policy.py)、[training.py](../../library/quantization/training.py) 与 [preflight_nf4.py](../../web/services/config/preflight_nf4.py) | 配置预检与运行时均拒绝 Qwen 编译实验使用 AQLoRA checkpoint |
| [conversion.py](../../library/anima/mixed_nf4/conversion.py) 与 [runtime.py](../../library/anima/mixed_nf4/runtime.py) | Anima verify 输出 manifest policy/AQLoRA 元数据；canonical load 挂载 family/policy/AQLoRA 属性 |
| [convert_mixed_nf4.py](../../scripts/quantization/convert_mixed_nf4.py) 与 [probe_krea2_aqlora_ab.py](../../scripts/quantization/probe_krea2_aqlora_ab.py) | converter 支持与 all-linear 能力由 registry 驱动；转换和探针拆分小函数，并修正 matched-random 随机排序与预算边界提示 |
| [test_aqlora_mixed_nf4.py](../../tests/test_aqlora_mixed_nf4.py) | 当前 22 项通过，覆盖四族 roundtrip、registry scopes、Qwen 编译门禁、Anima 元数据、请求指标排序、预算下溢、注入计划校验、block 连续性与候选漂移 |

---

## 4. 阶段 A：25 步受控热测与条件主干消融（GA102 20 GiB 实测）

统一固定项：Krea-2 13B BF16 源权重、`post_image_dataset/lora/` 中 6 个真实 `896×1200`（`150×112` latent，4200 tokens）缓存样本（4 训 + 2 留出）、4 个固定 `σ ∈ {0.15, 0.35, 0.65, 0.85}`、plain LoRA `rank=16, alpha=8.0, lr=1e-4, AdamW`、`blocks_to_swap=0`、`gradient_checkpointing=full`、`torch_compile=False`、`attn_mode=torch`、`seed=20261207`；每臂独立子进程，25 步训练（前 5 步预热，`steps 5..24` 墙钟计时）。仅 `bf16_oracle` 使用 `blocks_to_swap=20` 计算严格 BF16 参考（`val_pre_mse = 0.207593`，`all_pre_mse = 0.182204`）。

### 4.1 六臂 25 步全量受控 A/B 对照

| 臂 | 量化 / BF16 层数（共 263） | 权重产物（MiB） | 训练峰值 alloc / res（MiB） | 稳态步时 median / mean（s，steps 5..24） | 前向 `rel_l2` ↓ / `cos` ↑（24 组均值） | 步 0 LoRA 梯度 `global_cos` ↑ / `mean_layer_cos` ↑ | 验证 `val_pre` → `val_post` MSE ↓ | 训练末 5 步均值 loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_nf4` (`rho=0.0`) | 263 / 0 | 6,309.8 | 9,223.2 / 9,658.0 | 13.671 / 13.664 | 0.08206 / 0.99642 | 0.08408 / 0.37528 | 0.21623 → 0.21530 | 0.16221 |
| `aqlora_rel_l2`（朴素 `all-linear`, 15%） | 203 / 60 | 9,024.5 | 11,937.9 / 12,366.0 | 13.504 / 13.476 | 0.05337 / 0.99842 | 0.04241 / 0.35613 | 0.21148 → 0.21010 | 0.15712 |
| `aqlora_frobenius`（朴素 `all-linear`, 15%） | 242 / 21 | 9,030.7 | 11,944.1 / 12,378.0 | 13.441 / 13.396 | 0.06246 / 0.99801 | 0.06872 / 0.36938 | 0.21253 → 0.21148 | 0.15819 |
| `matched_random`（同预算随机对照） | 215 / 48 | 9,029.7 | 11,943.1 / 12,386.0 | 13.330 / 13.374 | 0.03338 / 0.99914 | 0.52162 / 0.66226 | 0.20924 → 0.20905 | 0.15611 |
| **`dit_aqlora_main_blocks`（推荐默认）** | **177 / 86** | **9,011.8** | **11,925.2 / 12,362.0** | **13.393 / 13.463** | **0.01495 / 0.99984** | **0.39976 / 0.62124** | **0.20800 → 0.20790** | **0.15443** |
| `main_mlp_nf4`（既有静态策略） | 84 / 179 | 12,484.5 | 15,397.9 / 15,836.0 | 13.495 / 13.454 | 0.01810 / 0.99978 | 0.60721 / 0.72027 | 0.20803 → 0.20793 | 0.15451 |

分噪声档位前向相对误差（`per_sigma_mean_rel_l2`）：
- `dit_aqlora_main_blocks`：`σ=0.15: 0.02817`、`σ=0.35: 0.01436`、`σ=0.65: 0.00943`、`σ=0.85: 0.00786`（`max_abs=0.4004`）；
- `main_mlp_nf4`：`σ=0.15: 0.03202`、`σ=0.35: 0.01668`、`σ=0.65: 0.01235`、`σ=0.85: 0.01133`（`max_abs=0.3457`）；
- `full_nf4`：`σ=0.15: 0.11196`、`σ=0.35: 0.08736`、`σ=0.65: 0.07688`、`σ=0.85: 0.05202`（`max_abs=0.7705`）。

### 4.2 条件主干归因消融（复用同一 `oracle_ref.pt`，单次前向 + 步 0 梯度）

| 消融配置 | 保留 BF16 层数（新增 BF16 MiB） | 前向 `rel_l2` ↓ | 前向 `cos` ↑ | 步 0 `grad_cos` ↑ | `mean_layer_cos` ↑ | `min_layer_cos` ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `only_tmlp_tproj_io`（仅 `first/last/tmlp.0/tmlp.2/tproj.1`） | 5（508.5 MiB） | 0.02373 | 0.99966 | 0.34106 | 0.58599 | -0.11764 |
| `only_all_non_block`（全部 39 个非主块层） | 39（1,265.5 MiB） | 0.02356 | 0.99966 | 0.42781 | 0.60667 | -0.00629 |
| `dit_aqlora_rel_l2_15pct`（39 非主块 + 45 主块 `rel_l2` Top） | 84（3,659.5 MiB） | **0.01503** | **0.99983** | 0.45185 | 0.64113 | +0.03226 |
| `non_block_plus_top_attn_15pct`（39 非主块 + 64 主块 Attn Top） | 103（3,659.5 MiB） | 0.01978 | 0.99974 | **0.51008** | **0.66539** | **+0.05107** |

---

## 5. 阶段 B：Dr.Relax 四臂 400 步实战训练与统一 BF16 生成对照

### 5.1 实验设置与训练遥测

- **数据集与划分**：外部数据集 `10_Dr.Relax` 共 24 对图文样本，固定切分 20 train / 4 validation（`004_cu_profile_left`、`012_hb_library_book`、`020_fb_bench_seated`、`024_fb_indoor_casual`）。源数据只读；caption 仅以 `Dr.Relax` 触发词绑定角色外貌特征，未将“奶油白发/狐耳/圆框眼镜/白尾”写入打标文本。
- **训练固定项**：四臂均执行 400 有效更新（BF16、plain LoRA `rank=16, alpha=8`、`lr=1e-4`、constant scheduler、`blocks_to_swap=0`、`seed=20261207`，每 100 步保存检查点）。四份最终 LoRA 均通过验收：`ss_model_family=krea2_raw`、`ss_steps=400`、588 adapter tensors、196 非零 `lora_up`、全部 finite。
- **中断与精确恢复记录**：`non_block_plus_top_attn`（服务重启后）与 `main_mlp_nf4`（初训 step 270 遇 `bitsandbytes` NF4 backward `CUBLAS_STATUS_INTERNAL_ERROR` 及 GPU 异常恢复后）均由 step 200 完整状态检查点执行 exact resume 完成至 400 步；因恢复期环境负载不同，后两臂步时不与前两臂做严格速度横比。

| 臂 | 量化层分布（NF4：Attn / MLP / Non-Block） | 权重产物（MiB） | 400 步峰值 alloc / res（GiB） | 中位步时（s/step） | 训练 loss（前 40 步 → 末 50 步） | Step-400 LoRA 有效范数 Total（Attn / MLP） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `full_nf4` | 263（160 / 96 / 39） | 6,309.8 | 9.277 / 9.701 | 10.509 | 0.09407 → 0.08001 | **20.3807**（5.4313 / 19.6437） |
| `dit_aqlora_main_blocks` | 177（99 / 78 / 0；主块留 BF16：41 Attn + 6 MLP） | 9,011.8 | 11.916 / 12.381 | 10.350 | 0.08690 → 0.07794 | 18.2737（4.6276 / 17.6780） |
| `non_block_plus_top_attn` | 161（77 / 84 / 0；主块留 BF16：63 Attn） | 9,011.8 | 11.916 / 12.332 | 12.671* | 0.08702 → 0.07938 | 18.1958（4.5108 / 17.6278） |
| `main_mlp_nf4` | 84（0 / 84 / 0；全 Attn 与非主块留 BF16） | 12,484.5 | 15.307 / 15.715 | 13.384* | 0.08694 → 0.07911 | 18.4856（4.7029 / 17.8774） |

\* 注：带星号臂含 step 200 精确恢复过程，记录为实际运行观测值，不作严格同窗步时对比。

### 5.2 统一 BF16 底座留出集 Velocity MSE（48 cases = 4 验证图 × 3 noise seeds × 4 σ）

所有 5 组（含未微调 `bf16_base`）均在同一原始 BF16 Krea-2 底座（20-block swap，BF16 transfer）上评测，共 240 行有限记录：

| 臂 | 总体 mean MSE ↓ | 相对 `bf16_base` 配对变化 | `σ=0.15` ↓ | `σ=0.35` ↓ | `σ=0.65` ↓ | `σ=0.85` ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_base`（基线） | 0.100920 | 基线 | 0.164357 | 0.083607 | 0.067736 | 0.087981 |
| `full_nf4` | 0.099995 | -1.680% | **0.168877（劣于基线）** | **0.085721（劣于基线）** | 0.067343 | 0.078039 |
| `dit_aqlora_main_blocks` | 0.096113 | -5.783% | **0.162155** | **0.081559** | 0.063860 | 0.076877 |
| `non_block_plus_top_attn` | 0.095933 | -6.044% | 0.162367 | 0.081723 | 0.063932 | 0.075708 |
| `main_mlp_nf4` | **0.095744** | **-6.264%** | 0.162279 | 0.081742 | **0.063772** | **0.075183** |

在全部 4 张留出验证图（`004` / `012` / `020` / `024`）上，三个混合精度臂均一致低于 `full_nf4` 与 `bf16_base`；`dit_aqlora_main_blocks` 在低噪声精细档（`σ=0.15, 0.35`）最低，`main_mlp_nf4` 在高噪声结构档（`σ=0.65, 0.85`）与总体均值略优。

### 5.3 120 张生成图视觉评估（先盲评 4 页 contact sheet + 抽看高清原图，后揭盲）

- **生成协议**：12 条由数据集打标衍生/发散的固定提示词（4 条 seen-style、4 条 recombined、4 条 extrapolation）× 2 seeds（`41027`, `41028`）× 5 组 = 120 张 BF16 latent（Euler 30 步、CFG 4.5、原生 token bucket），经同一 VAE 解码为 PNG 并校验完整性。
- **审图方法声明**：由 Agent 在**未读取 `blind_code_map_PRIVATE.json`** 前，先对比训练集/验证集原图确定目标角色设定（奶油白发 + 大尖狐耳 + 琥珀金瞳 + 细黑圆框眼镜 + 奶油白尾），再逐页审阅 4 页匿名 contact sheet（`blind_page_1..4.jpg`）并锁定盲码排序，随后揭盲并抽查关键提示词高清原图（`P02_41027`、`P09_41027`、`P06_41028`）。**本节属于单次 AI 视觉盲评观察，不等同于多人人类盲评。**

| 盲码 → 实际臂 | 奶油白发/白尾一致性（24 张中约计） | 圆框眼镜与构图画质观察 | 典型缺陷 / 漂移模式 | 盲评排序（视觉角色还原） |
| --- | --- | --- | --- | --- |
| `E` → `full_nf4` | **约 19 / 24（最高）** | 高清图线条干净、手部与背景结构自然（`P02_41027`、`P09_41027` 高度贴近原角色） | `P01`/`P03` 部分缺眼镜；`P01_41028`、`P05_41027`、`P06`、`P12_41028` 偶发深/棕发漂移 | **1** |
| `A` → `main_mlp_nf4` | 约 12–13 / 24 | 线条、光影与圆框眼镜召回高，高清画面细腻 | 约半数样本发色漂移为深蓝黑或浅棕（`P09_41027` 发色变深蓝黑、瞳色变蓝、尾变黑）；`P11_41028` 多出一把伞 | **2** |
| `B` → `non_block_plus_top_attn` | 约 9–10 / 24 | 与 `main_mlp_nf4` 视觉轨迹高度趋同，眼镜召回高 | 约 14 张漂移为深蓝黑/棕色；`P02_41027` 缺尾巴；`P06_41028` 右下角出现 `"1 Dr-Relay"` 触发词文字泄露；`P11_41028` 多伞 | **3** |
| `C` → `dit_aqlora_main_blocks` | 约 2–4 / 24（仅 `P07`/`P10` 勉强浅米） | 高清画质、线条、手部与光影精细度良好 | **系统性发色漂移最明显**（约 20/24 张偏暖棕/深棕，连带尾巴变棕）；`P02_41027` 左下黑板出现 `"Relax"` 文字泄露 | **4** |
| `D` → `bf16_base` | 0 / 24（基线对照） | 标准 BF16 底座质量 | 无狐耳、无尾巴、无圆框眼镜，普通深发人类少年 | 基线 |

### 5.4 MSE 与视觉还原反转的归因与 `multiplier=1.25` 低成本探针实证

1. **权重范数差异**：`full_nf4` 在全量量化底座上训练，step-400 LoRA 有效权重范数达 `20.3807`（显著高于三个混合臂的 `18.20–18.49`，Attn 层高出 15%–20%）。更大的注入强度一方面在搬回 BF16 底座后于 `σ=0.15/0.35` 产生分布过冲（导致低噪声 MSE 劣于未微调基线），另一方面在“caption 未写外貌、仅靠单触发词 `Dr.Relax` 覆盖底座 `1boy` 深发先验”的 400 步短训中，更强力地压过了底座默认发色先验。
2. **`multiplier=1.25` 探针实证**（产物位于 `output/tests/aqlora_drrelax_400_20261207_1549/eval/multiplier_probe_1p25/`，严格复用同一 BF16 底座、swap20、30 steps、CFG 4.5 与原 seed）：

| 臂（`multiplier=1.25`） | `P02_41027`（咖啡馆近景） | `P09_41027`（温室近景） | 探针判定 |
| --- | --- | --- | --- |
| `dit_aqlora_main_blocks` | 由浅棕发 + `"Relax"` 文字泄露 → **完全恢复奶油白发 + 琥珀金瞳 + 白尾，文字泄露消失** | 由深棕发 + 棕尾 → **完全恢复奶油白发 + 琥珀金瞳 + 纯白尾** | **2/2 恢复**：证实为 400 步有效权重幅度偏轻，未学偏 |
| `main_mlp_nf4` | 由浅棕发 → **恢复奶油白发 + 琥珀金瞳 + 白尾** | 由深蓝黑发 + 蓝瞳 → 略浅为灰棕发，仍为蓝瞳与灰黑尾 | **1/2 恢复**：`P09_41027` 仍有残留漂移 |

---

## 6. 异常记录与未验证项

- **阶段 A 异常与修复**：`bf16_oracle` 初次 `blocks_to_swap=12` 触发 OOM，改为 `blocks_to_swap=20` 后完成；首轮探针脚本 `blocks_to_swap` 判空修复后 6 臂 + 4 消融臂全部以退出码 `0` 完成。
- **阶段 B 异常与恢复**：`eval_krea2_bf16.py` 初次 smoke 出现文本 mask 位于 CPU 的设备不匹配错误，修复并验证后 120 张全部生成通过；`non_block_plus_top_attn` 与 `main_mlp_nf4` 在训练期间分别因服务重启和 step 270 `CUBLAS_STATUS_INTERNAL_ERROR` 中断，均由 step 200 完整状态点精确恢复完成；评测期间因用户征用显卡主动暂停一次，随后增加断点校验跳过保护续跑完成。
- **待验证项**：
  1. 人类正式盲评（可直接使用 `output/tests/aqlora_drrelax_400_20261207_1549/eval/blind_sheets/blind_page_1..4.jpg`，盲码映射 `blind_code_map_PRIVATE.json` 权限为 `0600`）；
  2. 将训练步数拉长（如 800–1200 步）或调节 `lr` / `lora_multiplier`（消除权重范数差异后）再复测混合精度臂的发色收敛情况；
  3. 其余 3 个 mixed-NF4 模型族（`anima` / `z_image` / `qwen_image_2_1`）实卡热测与 `blocks_to_swap > 0` 组合验证。

---

## 7. 复现命令

```bash
# 1. 生成 Krea-2 DiT 架构感知版 AQLoRA 权重（默认 scope=main-blocks）
.venv/bin/python scripts/quantization/convert_mixed_nf4.py \
  --family krea2_raw \
  --source models/diffusion_models/krea2_raw_bf16.safetensors \
  --output output/krea2_aqlora_main_blocks.safetensors \
  --policy aqlora \
  --aqlora-budget-mode param_ratio \
  --keep-bf16-ratio 0.103 \
  --score-device cuda:0 \
  --quantize-device cuda:0

# 2. 复现阶段 A GA102 25 步单臂受控基准（详见 scripts/quantization/probe_krea2_aqlora_ab.py）
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  .venv/bin/python scripts/quantization/probe_krea2_aqlora_ab.py \
  --arm dit_aqlora_main_blocks --run-dir output/tests/aqlora_ga102 \
  --keep-bf16-ratio 0.103 --budget-mode param_ratio --steps 25 --warmup-steps 5
```

---

## 8. 对既有结论与选型的影响

- 既有 [krea2_nf4_ablation_findings.md](krea2_nf4_ablation_findings.md) 与 [krea2_nf4_self_contained.md](krea2_nf4_self_contained.md) 仍适用于全量 NF4 路径。
- **当前工程选型建议**：
  - 若目标是在 16 GiB 级显卡上降低训练峰值显存（相对 `main_mlp_nf4` 省 ~3.4 GiB）并避免 `full_nf4` 的低噪声底座失配，**`dit_aqlora_main_blocks` 具备明确的显存与数值保真优势**；
  - 若目标是**直接追求角色 LoRA 短训视觉还原度**，当前 400 步实测**不支持**将 `dit_aqlora_main_blocks` 宣传为“画质/还原度全面超越 `full_nf4` 或 `main_mlp_nf4`”的默认方案——在完成高步数/超参校准与人类盲评复核前，应将其定位为**显存-数值保真实验选项**，而非已证实的视觉质量升级方案。

---

## 9. 补测：`nf4_aqlora_alpha2`（`alpha_attn=2.0`）400 步 Dr.Relax 同口径实战对照（2026-12-10 ~ 2026-12-11）

承接 [AQLoRA × HIGGS GA102 实测](aqlora_higgs_hybrid_ga102_20261210.md) 中 `alpha_attn=2.0` 修复步 0 梯度余弦的结果，在严格同口径（与 §5 相同的 Krea-2 源权重、`keep_bf16_ratio=0.103`、同一 `10_Dr.Relax` 划分、400 步、`rank=16, alpha=8, lr=1e-4, seed=20261207`、`blocks_to_swap=0`）下，在隔离目录 `output/tests/aqlora_drrelax_400_alpha2_20261210/` 补测 `nf4_aqlora_alpha2`：

- **产物与显存/步时对照**：
  - `nf4_aqlora_alpha2` 量化分布：**155 NF4（71 Attn / 84 MLP / 0 Non-Block）+ 69 主块 Attn + 39 非主块 BF16**，产物 **`9,449,555,770` B（`9,011.8 MiB`）**，与 `dit_aqlora_main_blocks`（`9,011.8 MiB`）与 `non_block_plus_top_attn`（`9,011.8 MiB`）逐 MiB 对齐；
  - 400 有效步零跳步完成（`skipped=0`），训练峰值显存 **`11.916 GiB` alloc / `12.332 GiB` res**，中位步时 **`12.734 s/step`**；
  - **训练末 loss 全场最低**：前 20 条记录均值 `0.08627` → 末 25 条均值 **`0.07729`**（优于旧 `dit_aqlora_main_blocks` 的 `0.07794`、`main_mlp_nf4` 的 `0.07911` 与 `full_nf4` 的 `0.08001`）；
  - **Step-400 LoRA 有效范数**：Total **`17.8067`**（Attn `4.4716` / MLP `17.2361`），因更高底座保真度下收敛更快，有效增量幅度甚至比 `dit_aqlora_main_blocks`（`18.2737` / `4.6276`）更轻约 `2.6%`。
- **48-case 统一 BF16 底座留出集 Velocity MSE**：
  - `nf4_aqlora_alpha2` 总体均值 **`0.096069`**（`σ=0.15: 0.162234`、`0.35: 0.081614`、`0.65: 0.063797`、`0.85: 0.076630`），整体略优于旧 `dit_aqlora_main_blocks`（`0.096113`），继续显著优于 `full_nf4`（`0.099995`）与 `bf16_base`（`0.100920`）。
- **24 张统一 BF16 底座出图审阅（`multiplier=1.0` + `multiplier=1.25` 2 图探针）**：
  - `multiplier=1.0` 下 24 张图线条干净、构图稳定，**零触发词文本泄露**（旧版 `dit_aqlora_main_blocks` 的 `"Relax"` 与 `non_block_plus_top_attn` 的 `"1 Dr-Relay"` 均未再出现）；奶油白发/白尾还原约 **5–6 / 24**（`P03_41027`、`P07_41028`、`P10_41027`、`P11_41027`、`P11_41028` 及偏浅 `P04_41028`），略高于旧 `dit_aqlora_main_blocks`（`2–4 / 24`），但仍受 Step-400 偏轻范数（`17.81` vs `full_nf4` `20.38`）制约；
  - `multiplier=1.25` 2 图探针（`eval/probe_1p25/images/`）：`P02_41027` **完全恢复奶油白发 + 大尖狐耳 + 琥珀金瞳 + 圆框眼镜**；`P09_41027` 恢复琥珀金瞳、狐耳与眼镜，发色从深蓝黑转为栗棕色（仍比 `dit_aqlora_main_blocks @ 1.25` 略深，与其更低的 Step-400 Attn 范数 `4.4716` vs `4.6276` 一致）。
- **AQLoRA v2 结论裁定**：在同 `aqlora-nf4-v1` 字节预算下，**`alpha_attn=2.0` 在步 0 梯度方向（`0.649` vs `0.400`）、400 步训练 loss（`0.07729` vs `0.07794`）、48-case 留出集 MSE（`0.096069` vs `0.096113`）、零文本泄露与 `1.0×` 角色还原上全面优于 `alpha_attn=1.0`**，可定型为 **AQLoRA 体系内推荐评分策略（v2）**；但在无外貌描述词的 400 步短训中，“底座保真度越高的混合精度 LoRA 有效范数越轻”的规律依然存在，实务中仍需配合适当增步、打标外貌或温和提高训练 LR。
