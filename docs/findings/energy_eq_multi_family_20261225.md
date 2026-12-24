# 五族 plain DiT LoRA 能量均衡与权重折叠

状态：五族稠密底模通过 L1 CPU 验证；**五族全部完成 SM86 生产短训冒烟**（含 Anima 与 MOSS / Z-Image / Qwen 2.1 / Krea-2 真实 RMS 校准三元联合均衡）；五族多种子 400+ 步长训画质与 CMMD 评估待验收。

Track G，基线 `codex/integration-wave1@118d5107`，分支 `codex/wave2-energy-eq-xfam`。验证日期为 2026-12-24（美国东部时间），报告文件按 UTC 日期 20261225 命名。

## 训练准入

[训练工厂参数](../../library/training/bootstrap.py)按族注入容器和排除规则。下表列出默认目标和本次 CPU 验证范围。模型族的通用能力以[多模型支持表](../multi_model_support.md)为准。

| 模型族 | energy_eq | 容器和投影 | 保存与打包 |
| --- | --- | --- | --- |
| `anima` | 开放 | `Block` 的 `blocks.i.self_attn.qkv_proj`、`cross_attn.kv_proj`、MLP 等 | 自注意力拆 Q/K/V，交叉注意力拆 K/V |
| `krea2_raw` | 开放 | `SingleStreamBlock` 的 `blocks.i.attn.{wq,wk,wv,wo}` 与 `mlp.{gate,up,down}`，排除 `attn.gate` | GQA 的 K/V 可较窄，QKVG 和 gate/up 运行时可打包，磁盘各自独立 |
| `z_image` | 开放 | `ZImageTransformerBlock` 的 `attention.{to_q,to_k,to_v,to_out.0}`，含 `layers`、`context_refiner` 和 `noise_refiner` | QKV 打包保留三个 adapter，排除 FFN 与调制层 |
| `qwen_image_2_1` | 开放 | `QwenImage21TransformerBlock` 的 `transformer_blocks.i.attn.{to_q,to_k,to_v,to_out.0}` | 应用 LoRA 后可打包底模 QKV，保存仍分三路，合并使用新建的未打包底模 |
| `moss_image` | 开放 | `_Block` 的 `layers.i.proj.{q,k,v,o}`，42 层共 168 个默认目标 | QKV 运行时可打包。默认排除 `ffn_up_gate`，显式豁免时保留一个完整矩阵 |

仅限显式 rank 的 plain LoRA。MOSS 的 `plain_lora_only` 只允许 LoRA。Qwen T2I 在族级允许的 LoKr、LoHa 仍受本功能的 plain 限制。其他三族的普通变体许可同样受此限制。未知族、空目标、PP v0、TE-only、LLM adapter、MoE、Ortho、DoRA、T-LoRA、ReFT、寄存器、LoKr、LoHa 和 `dim_from_weights` 均拒绝。直接调用 `create_network` 时，非 Anima 需传入本族 `lora_targets` 的参数，或使用 `TrainingBootstrap.build_net_kwargs`。

## 校准口径和启用条件

[配置示例](../methods/channel_scaling.md#opt-in-energy-equalization)中的 `lora_safe_channel_scaling=true`、正 `lora_layer_wfrob_power`、正 `lora_grad_spectral_beta` 任一项开启安全模式。三项默认值依次为 `false`、`0`、`0`。仅有正 `channel_scaling_alpha` 时沿用旧的均值归一化、down 吸收和缺键处理，MOSS 原有预检仍拒绝该组合。

- 安全模式下，`channel_scaling_alpha=0` 跳过校准读取，可单独启用层均衡或梯度白化。正值要求每个目标都有同名向量，每个输入通道一个有限非负值。键由 `lora_unet_` 加运行时路径并把点换成下划线组成，例如 `lora_unet_layers_0_proj_q`。融合层使用融合键。缺键、错宽和非有限值均报错。
- 仓库内置的 `networks/calibration/channel_stats.safetensors` 来自 Anima 的 token 平均绝对值。其他四族用 `lora_channel_stats_path` 指定自己的 safetensors，相对路径由 `resolve_under_home` 解析。文件带 `ss_model_family` 时先校验族。历史无戳校准文件通过键和宽度校验，使用者需确认来源底模与统计口径。
- [MOSS 诊断脚本](../../bench/energy_equalization/diagnose_pathology.py)分别写出 `moss_channel_rms.safetensors` 的 `sqrt(mean(x²))` 和 `moss_channel_mean_abs.safetensors` 的 `mean(abs(x))`。[MOSS A/B](../../bench/energy_equalization/run_moss_ab.py)从 `--rms_stats` 读取向量，复现该口径应选 RMS 文件。`compute_safe_channel_scales` 的形参沿用 `mean_abs`，实际对输入幅值直接做幂变换，两类统计均可计算，数值结果一般不同。文件内应统一口径。
- 生产安全公式取层内中位数的 0.25 倍作下限，至少为 `1e-6`，中位数为零时取正值子集，全零返回恒等。对截断后相对下限的幅值取负幂，限制动态范围后将逆乘子归一到单位 RMS。MOSS 脚本的局部缩放臂用 `s / mean(s)`，其 `safe_inv_norm` 字段未参与 `_attach_arm`。历史 30 步结果只作实验背景，本次仅验证数值契约。

## 折叠与重加载

令 A 为 down，B 为 up，D 为 `diag(inv_scale)`，r 为 rank，a 为基础 alpha，m 为 multiplier。每个实际注入的 Linear 独立取底模 Frobenius 范数。层因子 t 取 `(norm / median(norms))^power` 并限于 `[0.25, 4]`，偶数个样本取中间两数均值。全零和零中位数使用既有保护。训练时缓存 `scale = a t / r`，有效增量为

```text
ΔW = m (a/r) (t B) (A D)
Pᵢ ΔW = m (a/r) (Pᵢ (t B)) (A D)
```

Pᵢ 表示取连续输出行。保存时先把 t 折入 B，恢复基础 a，再按 [ATTN_FUSE_SPECS](../../networks/attn_fuse.py) 切分 B、复制 A 与逆乘子，最后逐份将 D 折入 A 的列。每份 down 和 alpha 相同，重载只需拼回 up，rank 不膨胀。无法等分的融合输出在构造时拒绝。MOSS 的 `ffn_up_gate` 在前向按输出维切两半，磁盘保持整块，同一等式分别适用于两半。

非 Anima 的底模横向打包沿用各分支的 `compute_delta`，每路保留各自 A、B、D、t。Qwen 安装 `FrozenPackedQKV` 后，原位 fuse/merge 会拒绝。导出的标准 LoRA 可经 `create_network_from_weights` 重建并在稠密底模上调用 `network.merge_to`。独立 `python tasks.py merge` 的入口仍限 Anima。

`load_weights` 热启动按当前 D 反吸收已折叠的 down，再按 `saved_alpha / current_alpha` 换算 up。测试覆盖变更基础 alpha 同时将层幂改为 0 或 0.75。四个非 Anima 族导出 `ss_model_family` 与目标容器，Anima 兼容无戳。两种加载入口都在注入外族权重前拒绝跨族 safetensors。

## 量化边界与源码修改

- [能量均衡](../../networks/lora_anima/energy_eq.py)与[模块构造](../../networks/lora_anima/module_builders.py)在 `lora_layer_wfrob_power > 0` 时只读已物化、形状等于 `(out_features, in_features)` 的稠密 FP32、FP16、BF16 标准 Linear，范数在 FP32 中计算。量化容器、打包字节、FP8、稀疏、meta、缺失或错形权重均拒绝。依赖权重的 SVD 初始化也先检查。层幂为零时跳过底模范数，其他功能仍受模型族自身量化门禁约束。
- [共享预检](../../library/training/compat_matrix.py)与[训练入口](../../networks/lora_anima/network.py)识别 NF4、Jetfire、FP8、MXFP8 和 ConvRot 配方，覆盖 apply 之后才打包的路径。对声明 BF16 的离线 NF4/QTIP 文件还检查头信息和模型标记，即使只有 MLP 被量化也拒绝层均衡。MOSS 的 TE 缓存量化独立于 DiT 权重。
- [注册表](../../networks/registry_api.py)接入 TOML 与 `network_args`，[MOSS 预检](../../library/training/moss_compat.py)按有效配置放行安全模式。[工厂](../../networks/lora_anima/factory.py)加载外部统计，[配置](../../networks/lora_anima/config.py)隔离插件参数，[持久化](../../networks/lora_anima/persistence.py)修正关闭层均衡但保留安全模式时的热启动换算。梯度白化沿用两微批累积同步后、裁剪前的训练钩子。

## CPU 验收

Python 3.13.18，PyTorch 2.12.0+cu130，CPU 单线程，合成输入和随机初始化权重。Anima 使用合成 Block，Krea-2 使用小型 SingleStreamBlock，MOSS、Z-Image、Qwen 使用单主层小模型。每族对两次 backward 累积的梯度与 A/B 薄 SVD 参考式逐参数比对，执行一次 SGD 更新。逐位比较关闭时的初始化、输出、梯度及 FP32 导出因子。重载、热启动和合并输出容差为 `atol=3e-6, rtol=1e-5`。

| 检查 | 退出码 | 结果 |
| --- | --- | --- |
| [跨族用例](../../tests/test_energy_eq_multi_family.py) | 0 | 76 passed，含 CPU bitsandbytes NF4 真打包拒绝 |
| 原能量均衡与通道缩放 | 0 | 39 passed |
| 注册、构造、读写、注意力融合及族隔离 | 0 | 159 passed |
| MOSS、Qwen、Z-Image、Krea-2 adapter 与推理兼容 | 0 | 41 passed |
| 训练预检、兼容策略、PP 与参数转发 | 0 | 163 passed |
| `vendor-sync --check` | 0 | vendor trees fresh |
| 文档完整性 | 1 | 12 passed，1 failed。分区索引检查要求 `docs/findings/README.md` 直接收录本页，该文件由 Track F 管理，待集成时补链。总索引可达性和本地链接检查通过 |

五组 CPU 功能测试共 478 项通过。PyTorch 与 bitsandbytes 发出弃用提醒。以下命令在工作树根目录执行，`PY` 指向指定的 Python 3.13 虚拟环境解释器。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 60 "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/test_energy_eq_multi_family.py
timeout 60 "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/test_lora_energy_equalization.py \
  tests/test_per_channel_scaling_roundtrip.py
timeout 60 "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/test_network_registry.py \
  tests/test_lora_network_construction.py \
  tests/test_lora_save_pipeline.py \
  tests/test_lora_loading_keys.py \
  tests/test_attn_fuse_pipeline.py \
  tests/test_adapter_family_isolation.py
timeout 60 "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/test_moss_image_family.py::test_plain_lora_attention_only_and_checkpoint_roundtrip \
  tests/test_qwen_image_2_1_adapter_plugins.py \
  tests/test_qwen_image_2_1_packed_qkv.py \
  tests/test_qwen_image_2_1_family.py::test_plain_lora_targets_only_four_attention_linears \
  tests/test_z_image_family.py::test_official_transformer_has_136_attention_only_targets \
  tests/test_krea2_nf4_adapter_persistence.py \
  tests/test_family_plain_lora_inference.py
timeout 60 "$PY" -m pytest -q --tb=short -p no:cacheprovider \
  tests/test_training_compat_matrix.py \
  tests/test_compat_unverified_policy.py \
  tests/test_moss_image_pp_wiring.py \
  tests/test_training_bootstrap.py::test_bootstrap_forwards_top_level_network_kwargs_with_cli_precedence
timeout 60 "$PY" tasks.py vendor-sync --check
timeout 60 "$PY" -m pytest tests/test_documentation_integrity.py -q --tb=short
```

## SM86 生产短训冒烟：MOSS-Image 42 层（Wave 4 Track J）

2026-12-25（UTC+8），分支 `codex/wave4-energy-eq-gpu`（基线 `99a37926`），物理卡 0（SM86，20480 MiB，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`）。复用只读权重 `models/moss_image/MOSS-Image-DiT` 与缓存 `dataset_moss_image.toml`（896×1200、BF16 eager、`blocks_to_swap=12`、rank/alpha 16、seed 42、batch 1、累积 1、uniform）。证据根 `output/runs/wave4-energy-eq-gpu-20261225/`（gitignore）。

- **RMS 校准产物**：仅加载已缓存 latent 与 TE（`hiddens` + `mask`）与 42 层 DiT（9.5 GiB，无 TE/VAE 常驻），采样 4 份样本 × 3 个 sigma（`0.25, 0.5, 0.75`）生成 `moss_calib/moss_channel_rms.safetensors`（168 keys，元数据 `ss_model_family="moss_image"`, `stat_kind="rms"`，`min_rms=0.01493`, `max_rms=74.23122`，SHA 前 12 位 `0bf780d956b5`，峰值 `10273.84 / 10498.0 MiB`，耗时 `126.13 s`）。
- **两臂 8 步对照**（预热第 1–3 步，保留第 4–8 步，`moss_triple` 启用 `lora_safe_channel_scaling=true`, `channel_scaling_alpha=1.0`, `lora_channel_stats_path`, `lora_layer_wfrob_power=0.5`, `lora_grad_spectral_beta=0.35`, 默认 `eigh`）：

| 臂 | 第 4–8 步原始 ms | 中位 ms | 白化子阶段中位 ms | 峰值 A / R / 整卡 (MiB) | SVD 回退矩阵 | 平均 / 末步 loss | 导出与 CPU 重载 | SHA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| moss_plain | 2627.04, 2616.40, 2610.18, 2613.42, 2623.32 | 2616.40 | 0.00 | 9682.01 / 10396.0 / 10820 | 0 / 0 | 0.611706 / 0.632467 | 504 keys, 168/168 非零, `cpu_reload_ok=true` | `47594c4ae6dc` |
| moss_triple | 2698.82, 2703.69, 2684.83, 2698.38, 2698.63 | 2698.63 | 38.25 | 9759.32 / 10502.0 / 10938 | 190 / 2688 (7.07%) | 0.611732 / 0.632633 | 504 keys, 168/168 非零, `cpu_reload_ok=true` | `41c3925e23d9` |

- 两臂均完成 `8/8` 有效更新、0 跳步、0 OOM、0 非有限张量；`ss_model_family` 均为 `"moss_image"`，168 个默认 `layers.{0..41}.proj.{q,k,v,o}` 前缀完整匹配，并经真实 42 层 `_Block` meta `MOSSImageTransformer` 调用 `create_network_from_weights` 完成 CPU 重载验证。
- `moss_triple` 相对 `moss_plain` 中位步时仅增加 **`+82.23 ms (+3.14%)`**（白化子阶段中位 `38.25 ms`），allocated 增加 `+77.31 MiB`、reserved 增加 `+106.0 MiB`。MOSS 真实梯度仅 `7.07%`（`190/2688`）触发 SVD 回退，条件数明显优于 Anima（`79.38%`）。
- 运行说明：训练均已成功完成并保存 `probe.safetensors`；首轮探针脚本末尾的轻量 `_Stub` 未复用 `factory` 导入路径与真实 `_Block` 容器名导致后置校验报错，随后已在 CPU 上使用真实 `MOSSImageTransformer` meta 结构完成双臂独立审计与重载验证，结果写入各臂 `audit.json`。

## SM86 生产短训冒烟：Z-Image / Qwen 2.1 / Krea-2（Wave 5 Track M2）

2026-12-25（UTC+8），分支 `codex/wave5-qwen-compile-and-energy-eq-gpu`（基线 `cb5ecce6`），物理卡 0（SM86，20480 MiB，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`）。复用 L3 缓存与 BF16 eager 配置（Flash、rank/alpha 16、seed 42、batch 1、8 步，预热第 1–3 步、测量第 4–8 步）。`*_eq` 臂启用 `lora_layer_wfrob_power=0.5`, `lora_grad_spectral_beta=0.25`, `channel_scaling_alpha=0.0`（默认 `eigh` 白化后端，免除额外统计校准步）。证据根 `output/runs/wave5-xfam-gpu-20261225/`（gitignore）。

| 臂 | 退出码 | 中位步时 ms (4–8) | 增量 | 白化子阶段中位 ms | SVD 回退矩阵 | 峰值 A / R (MiB) | 平均 / 末步 loss | `nonunit` / 总数 | 折叠校验 | SHA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| z_image_plain | 0 | 2893.51 | — | 0.00 | 0 / 0 | 14321.6 / 15850.0 | 0.436304 / 0.281610 | 0 / 136 | `[]` | `64e04fed7d9f` |
| z_image_eq | 0 | 2965.46 | +2.49% | 59.45 | 350 / 2176 (16.08%) | 14321.6 / 15850.0 | 0.436098 / 0.281536 | 136 / 136 | `[]` | `814396df9c19` |
| qwen21_plain | 0 | 3023.26 | — | 0.00 | 0 / 0 | 9671.7 / 10190.0 | 0.382169 / 0.343665 | 0 / 128 | `[]` | `2077ba02edcf` |
| qwen21_eq | 0 | 3065.25 | +1.39% | 33.11 | 143 / 2048 (6.98%) | 9671.7 / 10190.0 | 0.382202 / 0.344106 | 128 / 128 | `[]` | `2aec6dba6831` |
| krea2_plain | 0 | 8397.52 | — | 0.00 | 0 / 0 | 12611.6 / 13050.0 | 0.151529 / 0.194927 | 0 / 196 | `[]` | `a9faf85c4d01` |
| krea2_eq | 124¹ | 8663.76 | +3.17% | 76.11 | 26 / 3136 (0.83%) | 12611.6 / 13052.0 | 0.151527 / 0.194903 | 196 / 196 | `[]` | `dddac49d4172` |

- ¹ `krea2_eq` 已完整完成 `8/8` 有效更新、checkpoint 保存与 `audit.json` 输出（`mismatch=[]`、`nonfinite=[]`、`zeros=[]`），仅在脚本结束后进程退出收尾阶段触发 `timeout 240`（`exit=124`），GPU 已完全释放回空闲 `53 MiB / 0%`。
- **五族 SM86 总结**：至此 `anima`、`moss_image`、`z_image`、`qwen_image_2_1`、`krea2_raw` 全部完成 SM86 真实 `train.py` 短训与导出折叠验证。除 Anima 真实梯度回退率异常偏高（`79.3%`，白化 `217–221 ms`）外，其余四族在默认 `eigh` 后端下的白化开销仅 `33–76 ms`，总步时增量 **`+1.39%` 至 `+3.17%`**，显存峰值几乎零增长。

## SM86 校准 CLI 与三元联合均衡冒烟：Z-Image / Qwen 2.1 / Krea-2（Wave 6 Track N / P）

2026-12-25（UTC+8），分支 `codex/integration-wave6`，物理卡 0（SM86，20480 MiB，UUID `GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`）。使用新增五族通用校准 CLI `bench/energy_equalization/calibrate_channel_stats.py`（只读预处理缓存与 DiT，绝不加载 TE/VAE；对超显存底模支持 `--cpu-offload-blocks` 逐块流式卸载）生成三族 RMS 统计 safetensors。证据根 `output/runs/wave6-track-p-gpu/`（gitignore）。

### 1. RMS 统计校准（全部 `exit=0`）

| 模型族 | `--cpu-offload-blocks` | 样本 × sigma | 键数 | `min / median / max` | 峰值 A / R (MiB) | 耗时 (s) | SHA12 |
| --- | :---: | :---: | ---: | --- | ---: | ---: | --- |
| `z_image` | 否 | `4 × 3` | 136 | `6.27e-10 / 0.294 / 2166.28` | 12352.78 / 13292.0 | 22.62 | `7a2173961291` |
| `qwen_image_2_1` | 是 | `2 × 3` | 128 | `1.25e-3 / 0.343 / 18.34` | **1294.10 / 1526.0** | 81.81 | `a949ecb46750` |
| `krea2_raw` | 是 | `2 × 3` | 196 | `2.46e-7 / 0.276 / 588.33` | **2883.34 / 3178.0** | 152.49 | `63e9ee7fb46f` |

注：Z-Image 校准统计存在 `~3.5e12` 动态范围，进一步验证 `lora_safe_channel_scaling` 相对下限 `max(0.25*median, 1e-6)` 与单位 RMS 归一的必要性。

### 2. 三族 8 步三元联合均衡冒烟（`channel_scaling_alpha=1.0`, `wfrob=0.5`, `beta=0.25`, `eigh_fp64`）

| 臂 | 退出码 | 中位步时 ms (4–8) | 白化子阶段中位 ms | SVD 回退 | 峰值 A / R (MiB) | 平均 / 末步 loss | 导出检查 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `z_image_triple_fp64` | 0 | 2947.50 | **32.02** | **0 / 2176 (0.00%)** | 14302.95 / 14492.0 | 0.436095 / 0.281550 | `408 keys, 136 up, 0 zeros/nonfinite, ss_model_family="z_image"` |
| `qwen21_triple_fp64` | 0 | 3126.50 | **32.19** | **0 / 2048 (0.00%)** | 9647.80 / 9874.0 | 0.382231 / 0.344210 | `384 keys, 128 up, 0 zeros/nonfinite, ss_model_family="qwen_image_2_1"` |
| `krea2_triple_fp64` | 0 | 9903.00¹ | 151.98 | **0 / 3136 (0.00%)** | 12656.86 / 12994.0 | 0.151532 / 0.194931 | `588 keys, 196 up, 0 zeros/nonfinite, ss_model_family="krea2_raw"` |

¹ `krea2_triple_fp64` 第 4–8 步原始毫秒为 `[10944, 11185, 8862, 8585]`（含两次 ~11s 抖动），白化耗时升高源自 SM86 FP64 吞吐限制与 `16384` 宽 MLP 矩阵，详见 [快速白化实验](energy_eq_fast_whitening_20261225.md)。

## 待 GPU 验收

五族均已完成带校准或层均衡+白化的 SM86 生产短训闭环；后续待验收项为五族多种子 400+ 步长训画质与 CMMD 评估。
