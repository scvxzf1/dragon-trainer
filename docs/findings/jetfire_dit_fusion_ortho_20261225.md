# Jetfire 与 DiT Triton 融合的五族接线

状态：五族 CPU 分派与前反向通过（L1）。2026-12-25 Anima SM86 完整重算整步功能与显存通过（L3），双开步时未通过，长训及其余四族 GPU 待验收。

核对日期为 2026-12-24，基线为 `codex/jetfire-dit-fusion-ortho` 的 `1d410517`。文件名沿用 Track A 任务编号。下文的“双开”指使用 Jetfire 线性层、`jetfire_fused_nonlinear=true` 和 `dit_triton_fusion=auto`，且处于 eager 路径。

## 五族重叠矩阵

[代码事实] [训练挂载](../../library/quantization/jetfire_wiring.py)先处理冻结 Linear 和 LoRA，再由[分组绑定](../../library/quantization/jetfire_fused_wiring.py)检查各投影能否消费预量化输入。关闭非线性融合时仍绑定共享输入消费者。双开时下表按主干、标准模块、满足 dtype 及形状条件的情形列出。每组独立判断，LoRA 或混合消费者需要浮点值时另写浮点载体。

| 模型及接线 | Norm / AdaLN → INT8 | DiT 残差门控 | DiT Q/K 与 RoPE | 激活 → INT8 |
| --- | --- | --- | --- | --- |
| [Anima](../../library/anima/models.py) · [eager](../../library/anima/eager_fusion.py) | LayerNorm + scale/shift，分别接自注意力 QKV、交叉 Q、MLP Up | 后继组直供时单独门控，浮点组可合并下次归一化 | 自注意力 QK-Norm + RoPE，交叉 Q/K 各做 RMSNorm | Jetfire GELU → layer2，DiT 无对应 GELU |
| [Krea-2](../../library/models/krea2_raw/dit.py) · [eager](../../library/models/krea2_raw/eager_fusion.py) | 主干 RMSNorm + scale/shift，按原切片接 QKVG 和 gate/up | MLP 直供时拆开，另保留注意力 sigmoid 门 | CUDA 条件下 QK-Norm + 2×2 RoPE | Jetfire 按片 SwiGLU → Down，替代 DiT SwiGLU |
| [Z-Image](../../library/models/z_image/jetfire_hooks.py) · [eager](../../library/models/z_image/eager_fusion.py) | 输入 RMSNorm + 可选 scale，噪声掩码选行 | 常规调制保留分支输出 RMSNorm + tanh 门控，噪声掩码走逐 token 门控 | QK-Norm + 交错 RoPE | Jetfire SwiGLU → W2，先对脱离梯度的 SwiGLU 取[逐行尺度](../../library/quantization/jetfire_rowwise.py) |
| [Qwen Image 2.1](../../library/models/qwen_image_2_1/jetfire_hooks.py) · [eager](../../library/models/qwen_image_2_1/eager_fusion.py) | LayerNorm + scale，目标掩码选样本或共享行 | MLP 直供时单独 tanh 门控，否则可合并下一次 LayerNorm | 兼容的复数旋转表走 QK-Norm + 交错 RoPE | Jetfire SwiGLU → out，未绑定时可走 DiT 激活 |
| [MOSS-Image](../../library/models/moss_image/math.py) · [开关](../../library/models/moss_image/triton_ops.py) | RMSNorm + scale/shift，打包序列按 sample ID 选行 | Jetfire FFN 路径单独门控，普通 FFN 可与下一次 RMSNorm 合并 | Q/K 先独立归一化，再对无梯度表做 split-half RoPE | Jetfire SiTU-GLU → Down，未绑定时可走 DiT SiTU |

[代码事实] `auto` 启用 norm、act、rope，`all` 另尝试 pack。pack 管理投影布局，各族按兼容性跳过已量化投影。MOSS 专属模式在[加载时](../../library/training/model_loading.py)映射到 norm 和/或 act，优先于共享设置。Z-Image 的额外 SwiGLU 用于确定 W2 行尺度，直接删除会改变量化输入。Krea-2 需要保留原切片的量化网格。

## Anima 的两处交界

[代码事实] `Block._forward_to_mlp` 在自注意力和交叉注意力之后分别以 `cross`、`mlp` 调用 `residual_gate_norm_mod`。DiT 合并算子返回残差和浮点调制结果。下游组绑定 Jetfire 时，独立门控先更新残差，随后 `anima_norm` 生成载体、INT8 codes 和 scales 直供投影。强制合并会绕过预量化直供，重新量化还需核对舍入与梯度。仅选 `jetfire_scope=mlp` 时，交叉注意力前仍可合并。

[转引] [Wave 1–2 §16、§17](jetfire_wave12_ga102_20261212.md) 的 §16 在 SM86 上以 4200 图像 token、512 文本位置、固定权重和完整重算做 9 次交错 CUDA Graph 回放。两项都关为 966.35 ms，单开 Jetfire 非线性为 855.00 ms，单开 DiT auto 为 653.40 ms，双开为 656.27 ms。四组都使用 Jetfire 线性层。双开增加 2.87 ms，建图前 eager 峰值减少 33.18 MiB。双开与 Jetfire + norm 相差 142.10 ms，包含布局、重算和反向成本。六组拆分只有一个有效进程，原始日志本次未复查，单个算子对 2.87 ms 的贡献无法判定。

§17 的生产 Down 免重算依赖 Jetfire GELU 直供。其两轮含 AdamW 耗时降幅为 7.00% 和 1.16%，对照双方都开了两类融合。该实验缺少单开 DiT auto 的同口径对照。

## 本次变更

- Anima 已绑定下一组时提前跳过浮点调制资格检查。MOSS 批次及打包前向把 SiTU 选择延迟到需要浮点激活的分支。沿用各组的量化格式、舍入、反向和 Down 免重算条件。
- Track A 交付时，WebUI 仅在 Anima 未编译且 DiT 含 norm（含 auto、all 和组合）时，切入 Jetfire 或应用显存预设保留非线性开关原值。常规初值为关。单独编辑 DiT 保留用户选择，显式补丁和撤销优先。后端显存规划器为 Anima eager + auto 推荐关闭非线性融合。Wave 4 根据 [Z-Image W2 六臂短训](jetfire_xfam_compile_zimage_20261225.md)将同一联动规则扩展到 Z-Image，详见[使用说明](../experimental/jetfire-triton-m23.md)。
- 预检按规范化配置判断潜在重叠。五族均检查 norm，除 Anima 外还检查 act。仅 rope/pack、编译或流水线已有旁路提示、MOSS 专属开关覆盖共享设置时，省去 Jetfire 优先级提示。WebUI 依据草稿判断，运行时环境变量和实际投影覆盖率需结合日志确认。
- 五族前端回退表的 `runtime_base_compute` 顺序对齐后端注册表。界面选项顺序由字段目录控制。

## CPU 验证

Python 3.13.18、PyTorch 2.12.0+cu130、Node 24.22.2，`CUDA_VISIBLE_DEVICES=""`，`torch.cuda.is_available()` 为 false。下表各组通过 `timeout 60 python -m pytest -q --tb=short` 运行。

| 范围 | 结果 |
| --- | --- |
| DiT 接线、WebUI Jetfire 预检、显存规划 | 106 通过，退出 0 |
| [五族真实小块算子计数及反向](../../tests/test_jetfire_dit_fusion.py) | 7 通过，退出 0 |
| Anima/MOSS、三族 Jetfire 接线、真实块和 Anima/Krea/Z 定向 eager 用例 | 131 通过，退出 0 |
| Qwen 量化投影和 MOSS 归一化、打包及钩子用例 | 10 通过，排除 3 个 CUDA 用例，退出 0 |
| 前端目录对照、Jetfire M2.3 CLI 与训练入口 | 53 通过，排除 1 个 CUDA 用例，退出 0 |

合计 307 通过，4 个 CUDA 用例排除。前端 `pnpm --dir web/frontend-next test` 定向运行表单、显存预设、显存视图、字段目录、字段层级和模型族兼容共 6 文件，138 通过。`pnpm --dir web/frontend-next typecheck`、`node web/frontend-next/scripts/generate-field-help-summary.mjs`（299 条）和 `python tasks.py vendor-sync --check` 均退出 0。

Anima 单开 DiT auto 与双开时，每块合并门控及下一次归一化分别为 2 / 0 次，独立门控为 1 / 3 次。两组各调用一次自注意力旋转融合、两次交叉 RMSNorm。Krea-2 的测试固定 8 个 MLP 切片，MOSS 测试覆盖常规和打包输入，Z-Image 覆盖主块和两个 refiner，Qwen 覆盖联合序列。以上均为 CPU 函数调用计数。

`timeout 60 python -m pytest -q --tb=short tests/test_documentation_integrity.py` 退出 1，12 项通过。唯一失败为 `test_section_indexes_list_every_document`，新报告待主代理合入时登记到 Findings 分区索引。实验说明已链接本报告，文档可达性、链接与状态检查通过。

复验时在工作树根目录将 `PY` 指向项目虚拟环境解释器。

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
timeout 60 "$PY" -m pytest -q --tb=short \
  tests/test_dit_triton_fusion_wiring.py \
  tests/test_webui_jetfire_m23_wiring.py \
  tests/test_vram_planner.py
timeout 60 "$PY" -m pytest -q --tb=short \
  tests/test_jetfire_dit_fusion.py
timeout 60 "$PY" -m pytest -q --tb=short \
  tests/test_jetfire_anima_moss_opt.py \
  tests/test_jetfire_three_families.py \
  tests/test_jetfire_fused_nonlinear.py::test_real_blocks \
  tests/test_anima_eager_fusion.py::test_residual_gate_norm_mod_uses_only_relevant_jetfire_group \
  tests/test_krea2_eager_fusion.py::test_jetfire_fused_projections_keep_non_colliding_activation_fusions \
  tests/test_z_image_eager_fusion.py::test_jetfire_marked_projections_skip_packing_and_keep_eager_fusions
timeout 60 "$PY" -m pytest -q --tb=short \
  tests/test_qwen21_eager_fusion.py::test_quantized_projection_keeps_activation_and_rope_fusion \
  tests/test_moss_triton_ops.py::test_moss_quantized_qkv_and_jetfire_norm_fallback \
  tests/test_moss_triton_ops.py::test_moss_block_all_fusions_bf16 \
  tests/test_moss_triton_ops.py::test_moss_norm_hooks_preserve_module_calls -k 'not cuda'
timeout 60 "$PY" -m pytest -q --tb=short \
  tests/test_dragon_config_stage_catalog_frontend.py \
  tests/test_jetfire_m23_wiring.py -k 'not cuda'
timeout 60 pnpm --dir web/frontend-next test \
  trainingForm.test.ts memoryOptimization.test.ts TrainingMemoryOptimizationView.test.tsx \
  configCatalog.test.tsx fieldHierarchy.test.tsx legacyFamilyParity.test.ts
timeout 60 pnpm --dir web/frontend-next typecheck
node web/frontend-next/scripts/generate-field-help-summary.mjs
timeout 60 "$PY" tasks.py vendor-sync --check
```

## 待 GPU 验收项

固定相同输入、权重、优化器和有效更新次数，交错比较 Anima 单开 DiT auto、双开完整重算、双开且命中 Down 免重算。分别记录含 AdamW 的稳态步时、峰值 allocated、loss 和 LoRA 梯度偏差。另验五族实际 CUDA/Triton 分派、Krea-2 的 CUDA 旋转融合、不同序列长度和换块场景。CPU 证据只覆盖分派和参考路径。

## 2026-12-25 · SM86 真机验收

[实测] L3，04:39–04:43（UTC+8）。`codex/wave2-anima-gpu-accept@118d5107`，启动时工作树干净。物理卡 0（NVIDIA Graphics Device，SM86），`GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，`00000000:04:00.0`，20480 MiB，功耗上限 350 W，空闲 53 MiB（桌面计算进程 14 MiB），负载 PCIe 3×16。Python 3.13.18、PyTorch 2.12.0+cu130、CUDA 13.0、驱动 580.196.07、Triton 3.7.0。

[实测] Jetfire 在 CPU 加载底模后打包。A_A1 编译时出现一次 `_POSIX_C_SOURCE` 重定义警告，原生扩展加载成功。底模日志均报缺 7 键。核对权重头与模型键集，缺项均在加载器允许范围内（`pooled_text_proj` 4 项、`pos_embedder` 3 项，见 `base_keys.json`）。三组共享 25 分钟预算，首进程启动至末进程退出共 840.34 秒。

`anima-base-v1.0.safetensors`，复用 `blockint8-native-20261220-zVgAlCFO` 的 4 份 latent / TE 缓存副本（无来源戳），896×1200、4200 图像 token、512 文本位置，batch / 累积均 1，seed 42，普通 LoRA rank / alpha 16（196 模块、20,643,840 参数），BF16 eager、torch SDPA、DiT `auto`、换块 0、sigmoid / shift 1、fused AdamW 恒定 1e-4。原生 CUDA Jetfire `118c4047df6a`，`main_blocks`、双向 K32/E8M0、FP32 dY、关 SR。A 关、B 开 `jetfire_fused_nonlinear`。两边均 `gradient_checkpointing=true`、`selective_checkpoint="off"`。双开自动装配 Down 免重算，故探针在 B 首步前将 28 块 `_jetfire_down_checkpoint` 置 false，隔离完整重算下的融合差异。双开保留 Down 免重算的实测见[自注意力验收](anima_split_attention_wiring_20261225.md) D2。

各进程由 `launch.py` 按 UUID 检查空闲后串行启动，`timeout 300`、`OMP_NUM_THREADS=4`、`MAX_JOBS=2`。`probe.py` 经 `runpy` 调用 `train.py --config_file <进程目录>/case.toml`。按相邻 `_log_step` 末端 CUDA 同步墙钟计取数、前后向、AdamW 和日志，排除读数与最终保存，每步重置峰值。四臂各从相同种子启动，latent 前 256 值指纹逐步相同。首步计数和梯度探针随后撤销。预热 1–4，保留 5–12 全部窗口。

| 进程 / 臂 | 稳态原始步时（ms，按步序） | 中位数（范围）ms | 样本标准差 ms | 稳态峰值 allocated / reserved MiB |
| --- | --- | ---: | ---: | ---: |
| A_A1 | 925.65 1027.27 972.57 951.95 1037.53 924.27 1027.04 921.62 | 962.26（921.62–1037.53） | 50.32 | 3624.21 / 3794 |
| A_B1 | 984.55 971.79 1025.26 1064.24 1064.47 1022.39 1062.81 969.59 | 1023.82（969.59–1064.47） | 41.27 | 3588.37 / 3790 |
| A_B2 | 808.99 931.15 950.77 947.31 965.69 890.44 905.03 951.19 | 939.23（808.99–965.69） | 51.11 | 3588.37 / 3790 |
| A_A2 | 942.42 938.63 953.20 962.64 827.12 960.83 1039.68 1001.33 | 957.01（827.12–1039.68） | 61.14 | 3624.21 / 3794 |

[算术推导] 按 `bench/jetfire_acceptance/audit.py::abba` 先取每臂中位，再取同字母两次中位。A 959.64 → B 981.53 ms（+21.89 ms），`1 − B/A` 为 −2.28%，两对分别 −6.40%、+1.86%。B 最大 allocated 减少 35.84 MiB。按验收脚本默认降幅 ≥ 0%、增量 ≤ 0 MiB，显存通过，速度未通过。此前 §16 回放与本次整步的分母不同。

[实测] 每臂首步 Flash SDPA 自注意力及交叉注意力各 56 次。A → B 的 DiT `fused_residual_gate_norm_mod` 入口 112 → 0，Jetfire Norm / GELU 量化 0 / 0 → 168 / 56，QK 旋转均 56，B 的 Down 每块 2 次。四进程退出均 0，尝试 / 有效 / 跳步 48 / 48 / 0，loss 0.09123–0.40596，每份 840 张量全有限、280/280 up 非零。无 OOM、超时或剔除。稳态 67 次采样，1710–1935 MHz、281.71–324.95 W、35–48 °C、利用率 26–100%、整卡 4174–4178 MiB。

[实测] `gradients.json` 记录首步 AdamW 更新前 392 份梯度拼接结果。两对相对 L2（分母为 A 的 L2）6.156% / 6.157%，余弦 0.99845 / 0.99847，同臂两次相对 L2 为 0.848% / 0.854%。采用常规非确定性后端，未设梯度等价容差。[未验证] 长训质量、其他分辨率、卡型及其余四族。

证据根 `output/runs/wave2-anima-gpu-20261225/`，复现参数 `launch.py A_A1 A_B1 A_B2 A_A2`。根下 `plan.txt`、`env_snapshot.json`、`inputs.sha256`、`summary.json`，各进程下 `gate.jsonl`、`card.jsonl`、`model/probe.snapshot.toml`、`runtime.json`、`train.log`、`ops.jsonl`、`steps.jsonl`、`progress.jsonl`、`exit.json`、`audit.json` 与 `model/probe.safetensors`。

## 2026-12-25 · R35 上游移植补记

[源码诊断] R35（`c0701999`）在 `library/quantization/jetfire_triton.py` 修复了融合 LoRA 反向在特定非连续布局下重复物化 dY 的问题。新增的 `_lora_grad_matrix` 先将 dY 展平一次，随后由底层反向、LoRA 上投影梯度和权重梯度共享同一矩阵，并按保存的 hidden shape 还原形状。R35 回归覆盖常规与 H/W 交换的非连续布局、常驻与 provider、预量化与非预量化路径，梯度保持逐位一致。

[诊断] SM86 双开步时相对单开变慢 `2.28%` 的主因收窄为融合拆分。首步计数显示，原本 `112` 次合并残差/归一化被拆成 `168` 次 Jetfire Norm 加 `56` 次 GELU 量化。该结论解释了调用数增加与整步回退的对应关系，不能替代单算子耗时剖析。

[R35 回归] GA102 回归记录为 `162 passed, 2 skipped`。该项结果仅作 R35 历史回归记录，GA102 步时仍待单独复测。

## R2 边界审计与 CPU 断言

[断言 1] `_lora_grad_matrix`（源码 `library/quantization/jetfire_triton.py:669-671`）必须保持 dY 的 dtype 与 device，单维 dY 要变为一行矩阵，末维为零时仍保留展平后的行数。`tests/test_r35_jetfire_fusion_perf.py::test_flat_lora_hidden_gradient_with_frozen_up` 的 `width=0` 分支覆盖空特征轴，`test_fused_lora_shares_flattened_gradient` 的 H/W 交换分支覆盖非连续布局，并以精确梯度比较确认结果。

[断言 2] 共享的 dY 还必须同时满足 LoRA 隐藏梯度恢复为 `ctx.hidden_shape`、底层输入梯度恢复为 `grad_output.shape[:-1] + (in_features,)`，且 dY 只产生一个共享展平载体。对应源码为 `674-691`、`754-767` 和 `857-898`，现有 CPU 用例以 `torch.testing.assert_close(..., rtol=0, atol=0)` 及 data pointer 断言覆盖 resident、provider、prequantized 和 standalone 路径。

[ROI 排序] 优先级最高是非连续 dY 的单次展平，它避免按输出元素规模重复复制。其次是空特征轴和已扁平 LoRA 分支的形状恢复，它们防止边界输入触发 `reshape(-1, 0)` 歧义或错误还原。dtype/device 由输入张量同设备契约保持，跨设备输入仍交由 PyTorch matmul 立即报错。
