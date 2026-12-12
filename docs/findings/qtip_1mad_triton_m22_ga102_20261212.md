# QTIP 1MAD Triton M2.2（离线预量化 × AQLoRA v2 × `train.py` 端到端 × Krea-2 400 步质量验收）

状态：已实证（GA102 20 GiB 离线 `.safetensors` 转换与快加载、`train.py` 端到端接入、`compat_matrix`/runtime fail-closed 门禁、Krea-2 13B `swap=0` 4-bit L10 与 3-bit L8 双档 400 步实战训练、48-case 留出集 MSE 与各 24 图同协议视觉核验已完成；多族 `load_qtip_into` 扩展与 WebUI 入口待后续按需推进）

日期 / 分支：2026-12-12，`codex/qtip-1mad-m22`（基于 `dev @ 942a2b51`）
硬件与环境：GA102 20 GiB（`GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，sm86，20480 MiB），Python 3.13.9、PyTorch `2.10.0+cu129`、Triton `3.6.0`、CUDA `12.9`、驱动 `580.196.07`
证据目录（未跟踪运行目录）：`output/tests/qtip_1mad_m22_krea2_400_20261212/`（对照基线：`output/tests/aqlora_drrelax_400_20261207_1549/`、`output/tests/aqlora_drrelax_400_alpha2_20261210/`、`output/tests/qtip_1mad_triton_m21_ga102_20261211/`）

---

## 1. 结论摘要

M2.2 将 [QTIP 1MAD Triton M2.1](qtip_1mad_triton_m21_ga102_20261211.md) 从实验探针升级为完整的离线预量化 `.safetensors` 格式、`train.py` 原生加载与 fail-closed 训练链路，并在 Krea-2 13B 上完成与 `nf4_aqlora_alpha2` 同协议的 400 步实战质量对照：

1. **离线打包与快加载闭环**：通过 `scripts/quantization/convert_qtip_1mad.py` 将 Krea-2 13B BF16（`26,283,332,608` B，SHA-256 `f99bb0ff...03d7`）按 `aqlora-qtip-1mad-v1`（`scope=main-blocks`, `param_ratio`, `keep_bf16_ratio=0.103`, `alpha_attn=2.0`, `bits=4, L=10`）导出为自包含 `.safetensors`（`9,958,006,704` B / **`9.27 GiB`**，`effective_bpw=6.2139`，量化 155 层、保留 69 个主块 Attention 层 + 39 个非主块层为 BF16）；同架构 **3-bit `L=8`** 导出为 **`8,594,333,616` B / `8.00 GiB`**（`effective_bpw=5.3630`）。真实 `train.py` 走 `meta` model `load_qtip_into` 磁盘加载至注意力就绪仅 **`~7 秒`**（4-bit，`18:42:58 → 18:43:05`；3-bit 从进程启动到加载就绪仅 `~9 秒`（`23:57:01 → 23:57:10`）），相对 M2.1 在线 trellis 编码（`447.55 s`）启动提速 **> 60×**。
2. **10 步冒烟与 400 步 `train.py` 稳定性**：在 GA102 20 GiB 上以 `blocks_to_swap=0` 稳定跑通 4-bit L10（10 步冒烟 + 400 步）与 3-bit L8（400 步无中断全程）。4-bit L10 峰值显存 **`12.389 GiB` alloc / `12.807 GiB` reserved**、中位步时 **`12.801 s/step`**（与 `nf4_aqlora_alpha2` `12.734 s/step` 差 `0.5%`）；**3-bit L8 将峰值显存再降至 `11.119 GiB` alloc / `11.537 GiB` reserved**（较 `nf4_aqlora_alpha2` 净省 **`0.80 GiB`**、较 4-bit L10 省 **`1.27 GiB`**），中位步时 `13.702 s/step`（+7.0%，反映 Triton 3-bit 跨字节解包税）；两档均 196/196 `lora_up` 全非零更新、0 个非有限张量。
3. **400 步下游生成与 48-case 留出集 MSE**：回挂同一 BF16 Krea-2 底座（`block_swap=20`）评测，**`qtip_4b_l10_aqlora_alpha2` 48-case 留出集均值 MSE 达 `0.095947`**，优于同协议 **`nf4_aqlora_alpha2`（`0.096069`）**、`dit_aqlora_main_blocks`（`0.096113`）、`full_nf4`（`0.099995`）与未微调 `bf16_base`（`0.100920`），接近保留全部 112 层 Attention BF16 的 `main_mlp_nf4`（`0.095744`）。**`qtip_3b_l8_aqlora_alpha2` 留出集均值 MSE 为 `0.096561`**（仅比 NF4 4-bit 高 `+0.00049` / `+0.51%`，且四档 `σ` 全线显著优于 `full_nf4` 的 `0.099995` 与 `bf16_base`，未出现低噪声失配）。
4. **双档各 24 张同提示词出图人工视觉核验**：4-bit L10 与 3-bit L8 共 48 张图（P01–P12 × seeds `41027`/`41028`）全部干净无量化伪影或崩坏、**零触发词文字泄露**；`multiplier=1.0` 下角色特征（浅奶油/金白发与白尾）在 4-bit L10 恢复约 **6/24**、在 3-bit L8 恢复约 **6–7/24**（均与 `nf4_aqlora_alpha2` 的 `5–6/24` 持平或略高），步 400 LoRA delta Frobenius 范数分别为 `17.868`（4b L10）与 `18.627`（3b L8），与“中等量化噪声下 LoRA 更新幅度略增、同时受 AQLoRA v2 高保真底座保护未过冲”的规律完全自洽。

---

## 2. M2.2 工程架构与不变量（`[代码事实]`）

| 模块 | 核心职责与 Fail-Closed 边界 |
| --- | --- |
| [qtip_format.py](../../library/quantization/qtip_format.py) | 规范 manifest 键 `diffusion.qtip_1mad.manifest` 与策略 `aqlora-qtip-1mad-v1`；仅读 header 校验 `qtip_config`、`aqlora` 互斥分区、`source_tensors` 完整清单与 `.packed_codes`/`.scales` 维度类型（不导入 `bitsandbytes`），对未打标 `.packed_codes` 一律 fail-closed 拒载 |
| [qtip_checkpoint.py](../../library/quantization/qtip_checkpoint.py) | `save_qtip_checkpoint` 原子写盘并复用每层 `cache_dir`；`load_qtip_into` 校验 `meta` 模型与 `dtype=bfloat16`，先加载 retained BF16 张量再挂接 `QtipTritonLinear`，严禁跨 `assign=True` 静默漏载 |
| [qtip_linear.py](../../library/quantization/qtip_linear.py)、[targeting.py](../../networks/lora_anima/targeting.py)、[module_builders.py](../../networks/lora_anima/module_builders.py)、[lora.py](../../networks/lora_modules/lora.py)、[merge.py](../../networks/lora_anima/merge.py) | 在 `QtipReferenceLinear` 上标记 `_is_lora_linear_target=True`（不伪装继承 `nn.Linear` 以防污染 Parameter/optim/swap）；LoRA 目标发现与 `LoRANetwork.apply_to` 自动命中；显式拒绝 `down_init='weight_svd'`、权重融合及 `merge`（`is_mergeable=False`） |
| [weights.py](../../library/models/krea2_raw/weights.py)、[training.py](../../library/quantization/training.py)、[model_loading.py](../../library/training/model_loading.py)、[compat_matrix.py](../../library/training/compat_matrix.py)、[bootstrap.py](../../library/training/bootstrap.py) | `load_krea2_dit` 自动识别 `inspect_qtip_checkpoint`；`compat_matrix` 预检与 `validate_qtip_training` 运行时门禁严格锁定 `krea2_raw` + `base_compute=bf16` + `mixed_precision=bf16` + `torch_compile=False` + `blocks_to_swap=0` + `pipeline_parallel=False` + plain LoRA（`compat_unverified_policy` 三档恒为硬 error）；启动日志输出 `[qtip]` 摘要 |
| [convert_qtip_1mad.py](../../scripts/quantization/convert_qtip_1mad.py) | 离线 CLI，支持 `--bits {2,3,4}`、`--L`、AQLoRA v2 参数、`--cache-dir`、`--plan-only`、`--verify-only` |
| [test_qtip_1mad_m22_checkpoint.py](../../tests/test_qtip_1mad_m22_checkpoint.py) | 覆盖 header 篡改拒载、CUDA `load_qtip_into` vs 在线 QTIP 逐位输出一致性、12 层真实 `SingleStreamBlock` LoRA 反向梯度与冻结字节不变、`merge`/`weight_svd` 拒载、`compat_matrix` 硬拦截、离线 CLI 与 cache 往返 |

---

## 3. GA102 实测汇总与同协议 400 步横向对照

### 3.1 单元测试与 10 步真实 `train.py` 冒烟

- **离线 + CUDA + 兼容回归单测**：`CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m pytest tests/test_qtip_1mad_m22_checkpoint.py tests/test_qtip_triton_m21.py tests/test_mixed_nf4_family_loading.py tests/test_training_compat_matrix.py tests/test_compat_unverified_policy.py -q` → **`210 passed in 29.65s`**（零跳过）；`scripts/sync_vendor.py --check` → `vendor trees fresh.`。
- **10 步冒烟**（`output/tests/qtip_1mad_m22_krea2_400_20261212/logs/smoke_10.log`）：
  - 启动加载：`Loading Krea-2 DiT ...` (`18:42:58`) → `Krea-2 attention mode: torch` (`18:43:05`，约 **7 s**)；
  - 日志摘要：`[qtip] family=krea2_raw policy=aqlora-qtip-1mad-v1 bits=4 L=10 quantized=155 kept_bf16=69`，`create LoRA for Anima DiT: 196 modules`；
  - 训练结果：`status="ok"`, `final_step=10`, `nonzero_up=196/196`, `nonfinite_tensors=0`, 峰值显存 `12.389 GiB` alloc / `12.807 GiB` reserved，末步 `recent_s_per_step=12.697 s`。

### 3.2 Krea-2 13B 400 步同协议全臂对比（`blocks_to_swap=0`、rank=16 / alpha=8、lr=1e-4、seed=20261207）

| 臂 | 权重尺寸 | 峰值 Alloc / Res (GiB) | 中位步时 (s/step) | Loss（前 20 → 末 25） | Step-400 Δ‖W‖_F（Total / Attn / MLP） | 48-case 留出 MSE ↓ | `σ=0.15` / `0.35` / `0.65` / `0.85` MSE ↓ |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| `bf16_base`（未微调基线） | 24.48 GiB | — | — | — | — | 0.100920 | 0.164357 / 0.083607 / 0.067736 / 0.087981 |
| `full_nf4` | 6.16 GiB | 9.277 / 9.701 | 10.509 | 0.09407 → 0.08001* | 20.381（5.431 / 19.644） | 0.099995 | 0.168877 / 0.085721 / 0.067343 / 0.078039 |
| `dit_aqlora_main_blocks` (`alpha=1`) | 8.80 GiB | 11.916 / 12.381 | 10.350 | 0.08690 → 0.07794* | 18.274（4.628 / 17.678） | 0.096113 | 0.162155 / 0.081559 / 0.063860 / 0.076877 |
| `main_mlp_nf4`（全 Attn 留 BF16） | 12.19 GiB | 15.307 / 15.715 | 13.384 | 0.08694 → 0.07911* | 18.486（4.703 / 17.877） | **0.095744** | 0.162279 / 0.081742 / **0.063772** / **0.075183** |
| `nf4_aqlora_alpha2` (`alpha=2`) | 8.80 GiB | 11.916 / 12.332 | **12.734** | **0.08627 → 0.07729** | 17.807（4.472 / 17.236） | 0.096069 | **0.162234** / **0.081614** / 0.063797 / 0.076630 |
| **`qtip_4b_l10_aqlora_alpha2` (M2.2, 6.21 bpw)** | 9.27 GiB | 12.389 / 12.807 | 12.801 | 0.08611 → 0.07914 | 17.868（4.396 / 17.319） | **0.095947** | 0.162327 / 0.081771 / 0.063948 / **0.075742** |
| **`qtip_3b_l8_aqlora_alpha2` (M2.2, 5.36 bpw)** | **8.00 GiB** | **11.119 / 11.537** | 13.702 | 0.08693 → 0.07737 | 18.627（4.773 / 18.005） | 0.096561 | 0.163152 / 0.082175 / 0.064085 / 0.076833 |

\* 注：旧批次 4 臂（2026-12-07）loss 统计窗口为前 40 / 末 50 条记录；`nf4_aqlora_alpha2`、`qtip_4b_l10_aqlora_alpha2` 与 `qtip_3b_l8_aqlora_alpha2` 为每 2 步一条的 200 条完整记录（前 20 / 末 25 条）。`qtip_4b_l10_aqlora_alpha2` 在 348/400 步遭遇服务重启后由 `step00000300-state` 精确 `--resume` 完成（合并 1–300 与 302–400 步记录，共 200 条无重复）；`qtip_3b_l8_aqlora_alpha2` 全程 400 步无中断一次跑完，且 `[qtip] family=krea2_raw policy=aqlora-qtip-1mad-v1 bits=3 L=8 quantized=155 kept_bf16=69`、`196/196` `lora_up` 全非零、0 非有限张量。

---

## 4. 双档 24 张出图视觉核验摘要

对 `output/tests/qtip_1mad_m22_krea2_400_20261212/eval/qtip_4b_l10_aqlora_alpha2/sheets/qtip_4b_l10_aqlora_alpha2_page_{1,2}.jpg` 与 `eval/qtip_3b_l8_aqlora_alpha2/sheets/qtip_3b_l8_aqlora_alpha2_page_{1,2}.jpg`（各 P01–P12 × seeds `41027`/`41028`）与 `nf4_aqlora_alpha2` 同页 contact sheet 对照核验：

- **画面与结构稳定性**：4-bit L10 与 3-bit L8 全部 48 张生成图线条清晰、透视/手部与光影正常，**无量化块效应、色偏或坍缩伪影，且 0 例触发词文字泄露**。
- **角色外观特征（`multiplier=1.0`）**：在无外貌描述词的 400 步短训中，4-bit L10 约 **6/24** 样本（`P03_41027`、`P04_41027`、`P07_41028`、`P10_41027`、`P11_41027`、`P11_41028`）呈现奶油/浅金发与浅色尾巴；3-bit L8 约 **6–7/24** 样本（`P03_41027`、`P04_41027`、`P07_41028`、`P08_41027`、`P10_41027`、`P10_41028`、`P11_41028`）呈现奶油/浅金发与浅色尾巴，两者均与 `nf4_aqlora_alpha2`（`5–6/24`）一致或略高；其余样本保留清晰主体结构但发色倾向暖棕/深色，这与其高底座保真下温和的 LoRA 范数（4b `17.868`、3b `18.627` vs `full_nf4` `20.381`）一致。

---

## 5. 选型定位与待办边界

1. **已兑现定位**：
   - **`QTIP 4-bit (L=10) × AQLoRA v2`**：同显存档位下在留出集 MSE 上优于 `nf4_aqlora_alpha2`（`0.095947` vs `0.096069`）、步速几乎持平（`12.801s` vs `12.734s`）、出图质量干净；
   - **`QTIP 3-bit (L=8) × AQLoRA v2`**：在 **11.12 GiB** 峰值显存（比 NF4 AQLoRA 再省 **~0.80 GiB**）与 **8.00 GiB** 权重体积下仍保持完整可用画质、零低噪声失配（`0.096561`，大幅优于 `full_nf4` 的 `0.099995`），仅步时慢约 7%，非常适合 12 GB 显存卡或追求极小磁盘占用的 Krea-2 13B 训练。
2. **可选下一阶段**：
   - 如确认合入主干并开放用户使用，可评估将 `convert_qtip_1mad.py` 注册进 `tasks.py`、补充 WebUI 预量化导入说明以及将其余模型族（`anima` / `z_image` / `qwen_image_2_1` / `moss_image`）接入 `load_qtip_into`。
