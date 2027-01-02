# 多模型支持现状

状态：稳定架构说明
适用版本：当前 `dev` / `main` 工作树
相关代码：`library/models/family_registry.py`、`library/models/capability_specs.py`、`library/models/family_plugins.py`、`library/training/compat_matrix.py`、`library/training/compat/`、`library/training/moss_compat.py`、`library/training/pp/`、`library/models/<family>/`

本文是仓库多模型能力边界、跨族隔离契约与耦合现状的**唯一文档事实源**。其他文档（`AGENTS.md`、根 `README.md`、各功能与配置页）仅作摘要引用；若发生冲突，以实时源码（`MODEL_FAMILY_REGISTRY` 与兼容门禁）及本文为准。

## 当前已注册模型族总表

`library/models/family_registry.py::MODEL_FAMILY_REGISTRY` 静态注册全部支持的模型族。所有跨族分派（`dispatch_model_family`）要求完整覆盖全部已注册模型族；未知模型族、缺失 handler、未注册推理模式/采样器或跨族权重一律 fail-closed 报错，绝不静默回退 Anima。

| 模型族 (`model_family`) | 别名 | 训练任务与定位 | Adapter 范围 | 训练预览 | 独立 CLI 推理 (`inference.py`) | Attention 后端 | 双卡 PP v0 (`1f1b`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `anima` | `anima` | 默认生产模型族（T2I） | 完整 LoRA 家族 + Method Adapters | 支持（T2I） | `single` / `batch` / `interactive`；`euler` / `er_sde` / `lcm` | `flash` / `torch` / `mem_efficient` / `sageattn` / `flex` / `xformers` / `sdpa` | **已接线**（28/40 `blocks` 均分） |
| `krea2_raw` | `krea2`, `krea2_raw` | 第二生产模型族（T2I） | 开放网络变体选择（禁用 Method Adapters） | 支持（T2I） | `single` / `batch` + `euler` | `flash` / `torch` / `sdpa`（含 `cudnn` 别名） | **已接线**（28 `blocks` 13/15 切分，支持 `pipeline_parallel_blocks_to_swap`） |
| `z_image` | `zimage`, `z_image` | 训练与训练预览 v1（T2I） | 开放网络变体选择（禁用 Method Adapters；真机证据以 plain LoRA 为主） | 支持（T2I） | `single` / `batch` + `euler`（最多 1 个 plain LoRA） | `flash`（无掩码且未配置并行时走稠密核，其余走 `flash_varlen`）/ `torch` / `sdpa`（BF16） | 仅拓扑规划（`runtime_available=False`，入口拒绝） |
| `qwen_image_2_1` | `qwen_image_2_1`, `qwen_image_21`, `qwen21` | T2I / Edit 训练与预览（Edit 支持 1–4 张参考图） | `plain_lora_only=True`：T2I / Edit 与独立推理均支持 `lora`/`lokr`/`loha`（支持多权重叠加） | 支持（T2I / Edit，最多 4 图） | `single` / `batch`（T2I / Edit）+ `euler` | `torch` / `sdpa` / `flash`（BF16，默认 `torch`） | 未声明（`None`，入口拒绝） |
| `moss_image` | `moss`, `moss_image` | 文生图 LoRA / LoKr / LoHa（T2I） | `plain_lora_only=True`：支持 `lora`/`lokr`/`loha`（禁用 Method Adapters） | 支持（T2I，Euler shift=5） | `single` / `batch` + `euler`（`lora`/`lokr`/`loha`，支持多权重叠加） | `torch` / `sdpa` / `mem_efficient` / `flash`（BF16 varlen） | **已接线**（42 `layers` 21/21 均分） |

说明：
- 独立 CLI 推理的 `single` 与 `batch`（`--mode batch --from_file`）已覆盖全部 5 个模型族：Anima 保留 `library/inference/batch_runner.py` 向量化分组路径，`krea2_raw` / `z_image` / `qwen_image_2_1`（T2I 与 Edit）/ `moss_image` 通过 `library/inference/family_batch.py` 共享 TE →（可选 ref-VAE）→ DiT → VAE 分阶段隔离执行器（`--infer_batch_size 1`）；`interactive` 仍仅 Anima 支持，走入口内 legacy `process_interactive`。
- WebUI 模型选择下拉框暴露全部 5 个模型族。Next `ImageTestPage` 通过 `/api/config/model-families` 获取 `supported_inference_modes`、`supported_inference_samplers`、`supported_attention_modes`、`inference_lora_policy`、`image_test_flow_shift_default`、`automatic_flow_shift` 与 `flash_runtime_dtypes`。`z_image` / `moss_image` / `qwen_image_2_1` 独立推理共享 `library/inference/plain_lora.py`，现已按注册表 `supported_network_specs` 支持 `lora`/`lokr`/`loha` 与多权重叠加（挂载前完成全量 `ss_model_family`/`ss_network_spec`/键与形状预检，拒绝 Method Adapters）。
- 生图测试后端由 [image_test_request.py](../web/services/image_test_request.py) 规范化请求，按模型族校验采样器、注意力后端、精度、`flow_shift` 和专属选项。Qwen T2I 不接受参考图，Edit 需要 1–4 张，MOSS 的 `moss_te_quantization` 可选 `nf4`/`bf16`/`auto`。[image_test_service.py](../web/services/image_test_service.py) 负责解析权重路径、构造命令和管理推理进程。Qwen T2I、Qwen Edit 双参考图与 MOSS-Image T2I 已在 GA102 20GB 上通过隔离 WebUI 在线 HTTP + 真实权重端到端验收（记录见 [五模型族审计与验收 §10](findings/five_family_model_audit_20261210.md)）。
- Anima、Krea-2 与 Z-Image 的 `supported_network_specs=None` 表示接口层允许尝试网络变体（不套用“非 Anima 仅 plain LoRA”白名单），不代表所有变体组合已完成长训质量验收；`supports_method_adapters=False` 仍拦截 IP-Adapter、EasyControl、BYG 等依赖专属训练 hook 的方法。
- **海光 BW3000（`gfx936` / DTK 26.04）平台专项**：五个模型族在海光 DCU / ROCm 栈上的环境部署、LoRA / Full-FT 显存选型、原生 INT8 / HIP 融合路径与真卡验收边界统一见 [海光 BW3000 专项引导与分区索引](hygon_bw/README.md)。

### 拓扑与文本缓存能力

#### 五族 LoRA 注入范围预设（`lora_target_preset`）

五族统一通过 `--lora_target_preset`（`attn` / `attn_mlp` / `all`，**默认 `attn_mlp`**，源码/CLI/TOML/WebUI 全打通）控制 DiT 块内注入范围；显式 `network_args` 中的 `exclude_patterns` / `include_patterns` 仍优先于 preset：

| 模型族 | `attn` | `attn_mlp`（默认） | `all`（块内线性层） |
| --- | --- | --- | --- |
| `anima` | `self_attn` / `cross_attn`（排除 `.mlp.`） | `self_attn` / `cross_attn` + `mlp.{layer1,layer2}` | `attn_mlp` + `blocks.\d+\.adaln_.*` |
| `krea2_raw` | `attn.{wq,wk,wv,wo}` | `attn.{wq,wk,wv,wo}` + `mlp.{up,down,gate}`（196 模块） | `attn_mlp` + `attn.gate` |
| `z_image` | `attention.{to_q,to_k,to_v,to_out.0}` | Attention + `feed_forward.{w1,w2,w3}` | `attn_mlp` + `adaLN_modulation` |
| `qwen_image_2_1` | `attn.*` | `attn.*` + `img_mlp.*` | `attn_mlp` + `img_mod.*` |
| `moss_image` | `proj.{q,k,v,o}`（旧 168 模块） | `proj.{q,k,v,o,ffn_up_gate,ffn_down}`（**252 模块**，93.6% 参数） | 同 `attn_mlp`（`_Block` 无其他 Linear） |

`ModelFamilySpec.topology` 采用 [TopologyCapabilitySpec](../library/models/capability_specs.py)，`text_cache` 采用 [TextCacheSpec](../library/models/family_registry.py)。下表按注册表列出各字段生效的范围。

| 能力字段 | 启用的模型族 | 使用边界 |
| --- | --- | --- |
| `supports_energy_eq` | 全部五族 | 非流水线 plain DiT LoRA 可显式启用能量均衡，层均衡要求稠密底模。见[配置示例](methods/channel_scaling.md#opt-in-energy-equalization)与[跨族折叠和 CPU 验收](findings/energy_eq_multi_family_20261225.md) |
| `has_vendored_channel_stats` | 仅 Anima | 启用能量均衡且 `channel_scaling_alpha > 0` 时，其余四族须通过 `lora_channel_stats_path` 提供本族校准统计 |
| `energy_eq_requires_target_containers` | 除 Anima 外的四族 | 能量均衡要求 `unet_target_replace_modules` 指定 DiT 目标容器 |
| `supports_adaptive_swap_capacity` | Anima、Krea-2、Z-Image | 支持自适应换块容量探测，按实际主干块数计算上限 |
| `supports_auto_swap_ram_preference`、`supports_dynamic_auto_swap` | 仅 Krea-2 | 启用 `auto_block_swap` 时，分别控制 `auto_block_swap_preference="ram"` 与 `auto_block_swap_mode="dynamic"` |
| `supports_selective_nf4_policy` | 仅 Anima | 允许混合 NF4 文件的 `anima-selective-mlp-nf4-v1` 策略，运行时仍拒绝 `base_compute="nf4"` |
| `supports_all_linear_nf4` | 仅 Qwen Image 2.1 | 允许混合 NF4 文件的 `all-linear-nf4-v1` 策略 |
| `quantization_variants` | 仅 MOSS-Image 非空 | TE 缓存区分 `nf4`、`bf16`、`auto`、`w4a8`。其中 `w4a8` 由权重自动识别，`moss_te_quantization` 只接受前三项 |
| `supports_pe_cache`、`supports_uncond_te` | 仅 Anima | 缓存审计分别识别 PE 缓存和全局无条件文本缓存 `_anima_uncond_te.safetensors` |

`model_family_capability_catalog()` 在 `ui_constraints` 中按原名发布上述三个换块字段，并从 `quantization_variants` 派生 `supports_quantized_text_cache` 和 `text_cache_quantization_variants`。表中其余字段供后端使用。

## Pipeline Parallel（PP v0）现状与契约

`library/models/pipeline_parallel.py` 负责静态拓扑规划，`library/training/pp/`（门禁集中在 `gate.py` 与 `trainer_admission.py`）承载 stage-local 1F1B 运行时与专用训练会话：

- **已接线生产入口的 3 个模型族**（`TRAINER_PP_WIRED_FAMILIES = {"anima", "krea2_raw", "moss_image"}`）：
  `runtime_backend = "torch_pipelining_1f1b"`（`runtime_available = True`），`train_session._run_training_session` 在进入普通 Accelerate DDP 路径前将其分派至专用 PP 会话，分阶段构建 optimizer 与 per-rank checkpoint 包（`pp_checkpoint.json`）。
- **未接线模型族**：`z_image` 仅保留 30 层拓扑规划（`runtime_backend = None`），`qwen_image_2_1` 未声明 PP；在 CLI、WebUI 预检、队列与续训入口均以 `pipeline_parallel_runtime_unavailable` / `pp_trainer_path_unavailable` 具名拒绝，**绝不静默回退为普通 DDP**。
- **共同硬约束**：
  - 固定 `stages = 2`（`world_size == 2`）、`schedule = "1f1b"`、`mixed_precision = "fp16"` + `GradScaler`（拒绝 `bf16`/`fp32`、任何基座量化与 `torch_compile`）。
  - 要求预先完成磁盘 VAE/TE 缓存（`use_vae_cache=true`、`use_text_cache=true`）、`gradient_accumulation_steps=1`、`loss_type="l2"`、`weighting_scheme="none"`、关闭训练内 sample preview 与阶段调度。
  - **显式整数 `seed` 必填**：PP 新训准入对缺失、`bool`、非整数或超出 `0..2**32-1` 的 seed 按 `pp_config_invalid` 具名拒绝；Web 续训门禁在启动前以 `ValueError` 拒绝同类配置。`derive_run_id` 将 seed 纳入 run identity，per-rank trainer payload 也校验 seed 一致。
  - **PP checkpoint 入口**：`resume` 指向 PP 包根目录，默认要求各 rank 的 trainer state 齐全并匹配当前运行身份。`pipeline_parallel_resume_weights_only=true` 或 CLI `--pipeline_parallel_resume_weights_only` 只加载阶段 LoRA，从 step 0 开始。历史 `seed=None` 的包可用显式整数 seed 热启动，源包仍须满足同族拓扑和适配器校验。详见 [PP 保存与恢复](experimental/moss_image_pp_trainer_wiring.md#保存与恢复)。
  - 普通 `blocks_to_swap` 必须为 `0`。**仅 `krea2_raw` PP 额外支持每 stage 块交换参数 `pipeline_parallel_blocks_to_swap`**（设为 `0` 时保留 `KREA2_PP_SWAP_BLOCKS` 环境变量兼容回退，非 Krea-2 族设非零直接拒绝），且要求 `train_batch_size` 被 `pipeline_parallel_microbatches` 整除。
  - WebUI 交互与选卡诊断见 [分布式训练卡片说明](experimental/distributed-training-card.md) 及 [PP v0 前置契约](experimental/pipeline_parallel_v0_prerequisites.md)。

## 跨族路由、精度与缓存隔离契约

### 1. 预处理先行与训练加载路由
- `train.py` 保留 `AnimaTrainer` 兼容门面。`library/training/model_loading.py` 按需通过 `training` 插件能力加载文本编码器和 VAE，DiT 仍由 `load_unet_lazily()` 按族分派。`batch_step.py::_get_noise_pred_and_target` 使用 `flow` 能力。
- **Anima 变体门禁**：`library/anima/compat.py::require_training_compatibility` 对 28 层保留 `legacy_28` 兼容放行，仅对 40 层等新变体应用严格配置分类器。Anima 的 `attn_mode="flex"` 不使用 cross-attention padding 掩码，保留 max-padded 文本的 softmax sinks。
- **强制磁盘缓存**：`library/training/train_session.py` 要求训练启动前已由 `preprocess` 生成完整的 latent 与 text cache；常规缓存齐备且不开启采样预览或 CMMD 时，`train.py` 跳过加载文本编码器与 VAE。缓存失效规则与独立模块接线状态见 [R36–R49 治理总账](findings/cpu_static_hardening_r36_r49_20261226.md)。
- **采样批次块交换生命周期**：训练预览在一批样张进出时统一切换块交换并恢复 adapter 状态与 RNG（见 [采样生命周期验收](findings/sampling_batch_lifecycle_20261002.md)）；通用预览 VAE 分块解码策略 `sample_vae_decode` 覆盖全部 5 个模型族（见 [训练预览显存策略](configuration/sample-preview-memory.md)）。

### 2. 精度改写与 NF4 边界
- **五族 Eager Triton 融合**：`--dit_triton_fusion` 默认 `off`（仍读取 `DRAGON_DIT_TRITON_FUSION`）。`auto` 在各族支持的路径启用 `norm`、`act`、`rope`，`all` 额外尝试 `pack`。CLI 也可单选或用逗号组合这四项。MOSS-Image 训练先读 `moss_triton_fusion`，为 `off` 时读 `MOSS_TRITON_FUSION`。两者均关闭时继承完整共享设置。专属模式 `all`、`norm` 或 `situ` 生效时接管 `norm/act` 并排除 `pack`，同时保留 `dit_triton_fusion` 显式请求的 `rope`（包括 `auto`、`all` 和含 `rope` 的逗号组合）。此时仅设置 `DRAGON_DIT_TRITON_FUSION` 不会启用 RoPE 融合。参见[五族 BF16 单块基准](../scripts/benchmarks/bench_eager_triton_five_families.py)。
- **Pre-Ampere（`sm<80`）精度复检**：`library/training/precision_policy.py::resolve_mixed_precision` 在不支持原生 BF16 Tensor Core 的设备（如 V100 `sm70`、Turing `sm75`）上会将默认 `bf16` 改写为 `fp16`，随后 `train_session.py` 强制执行 `recheck_compat_after_precision_resolve` 二次门禁，确保改写后的精度仍满足目标模型族契约。
- **NF4 路径区分**：
  - Krea-2 支持 `base_compute="nf4"`（外层 `compute_dtype` 恒为 BF16）；在 `sm<80` 上可通过显式实验开关 `--nf4_dir1` + `--krea2_attn_fp16`（`configs/methods/krea2_lora_nf4_fp16.toml`）启用外层 BF16 + 内层 FP16 逐层缩放路径（豁免全局 `bf16->fp16` 改写）。
  - Anima 拒绝通用 `base_compute="nf4"`。**全部 5 个模型族**另支持按权重文件自动识别的预量化主干 MLP 混合 BF16/NF4 实验格式（限 BF16 eager + full checkpoint，不等同于开放 `base_compute="nf4"`，详见 [多模型族混合 NF4](experimental/multi-family-mixed-nf4.md)）；MOSS-Image 的 `mixed_nf4` 已开放离线导出（支持单文件与 3-shard Diffusers 目录，实测 9.5G → 5.084 GiB / 峰值 `5492.6 MB`），仍不支持在线 `base_compute="nf4"`。
- **QTIP 1MAD 离线预量化（实验）**：通过 `python tasks.py convert-qtip`（[`scripts/quantization/convert_qtip_1mad.py`](../scripts/quantization/convert_qtip_1mad.py)）导出自包含 `aqlora-qtip-1mad-v1` `.safetensors` 文件（其中 `z_image`/`moss_image` 亦支持本地 Diffusers `transformer/` 目录作为源输入）；训练与独立推理 `inference.py` 时均直接填入权重路径并保持 `base_compute="bf16"`（按文件头 manifest 自动识别，无需额外 WebUI 开关）。当前开放 `krea2_raw`、`z_image`、`qwen_image_2_1`、`moss_image`（`anima` 维持 fail-closed）：
  - **训练边界**：统一要求 `mixed_precision="bf16"`、`torch_compile=false` 与 plain LoRA（拒绝 `weight_svd` 与 `merge`）。默认使用 full checkpoint，MOSS 的 `qtip_jetfire=true` 也可在无换块时选 `retain_attention`。完整重算支持 `blocks_to_swap > 0`（须 `block_swap_transfer_dtype="bf16"`，通过 `BlockSwapManagedTensor` 搬运打包码本与 int32 位保护的 FP32 scales，并由 `offloading.py` 处理 AQLoRA 异构块 CPU-master park/restore，拒绝 `int8`/`fp8_e4m3`）；`qwen_image_2_1` 另禁 `qwen_fused_projections`、分段训练与预览 KV cache。
  - **独立推理 `inference.py`**：四族均由 `library/quantization/qtip_inference.py` 在加载前执行 header 预检并接入（含 `moss_image` 单文件放行），要求 `runtime_dtype="bf16"`、`compile=false`、`blocks_to_swap=0`、禁用在线 NF4。
  - **验收边界**：`krea2_raw` 已完成 GA102 400 步质量对照（见 [QTIP 1MAD M2.2 实测](findings/qtip_1mad_triton_m22_ga102_20261212.md)，Krea-2 13B `swap=0` 下 4-bit L10 落盘 `9.27 GiB` / 峰值 `12.39 GiB`，3-bit L8 落盘 `8.00 GiB` / 峰值 `11.12 GiB`），以及 `blocks_to_swap=12` 10 步冒烟（峰值降至 `9.16 GiB`、`12.66 s/step` 零步时税）与 4-bit L10 免 swap 独立推理双图验收（裸底座 `9.80 GiB` / 挂 LoRA `9.89 GiB`）；`moss_image`（`3.74 GiB`，常规 `6.35 GiB` / `3.63 s/step`，叠 `MOSS_TRITON_FUSION=1` `5.61 GiB` / `3.01 s/step`）、`z_image`（`4.95 GiB`，`7.36 GiB` / `3.86 s/step`）、`qwen_image_2_1`（`4.85 GiB`，`7.71 GiB` / `6.29 s/step`）三族均已完成 GA102 全尺寸 BF16 权重离线转制、`--verify-only` 与 10 步 `train.py` 真机冒烟（见 [QTIP 1MAD 多族真机实测](findings/qtip_1mad_multi_family_ga102_20261213.md)）。
- **Phase 1 基座量化导出与工作台**：统一入口为 `python tasks.py convert-base`（实现：`scripts/quantization/convert_base_model.py`），通过 `--format qtip_1mad|mixed_nf4`、`--action plan|convert|verify` 选择格式与阶段，`--print-catalog` 输出当前族/格式兼容目录。保留两个直接入口用于脚本化或排障：`python tasks.py convert-qtip`（`scripts/quantization/convert_qtip_1mad.py`）与 `python tasks.py convert-mixed-nf4`（`scripts/quantization/convert_mixed_nf4.py`）；后者的 `--plan-only` 覆盖 `main-mlp`、`all-linear`、`aqlora` 三种 policy。

  | 格式 | 支持的模型族 | 变体与边界 |
  | --- | --- | --- |
  | `qtip_1mad` | `krea2_raw`、`z_image`、`qwen_image_2_1`、`moss_image`（不含 `anima`） | 2/3/4-bit、AQLoRA；encoder mode 为 `base`、`scale_refit`、`diag_h`、`block_ldlq`。`diag_h`/`block_ldlq` 执行 `convert` 时必须提供 `--hessian-dir`。 |
  | `mixed_nf4` | `anima`、`krea2_raw`、`z_image`、`qwen_image_2_1`、`moss_image` | `main-mlp` 与 `aqlora` 适用于全部五族（`moss_image` 同时支持单文件与 Diffusers 分片目录）；`all-linear` 仅适用于 `qwen_image_2_1`。 |

  `/next` 的侧边栏工具进入独立页面 **「基座量化」**（`/base-quantize`）。工作台提供预设选择、格式/族/策略等变体参数、Plan 预览、带磁盘空间与 GPU 冲突保护的异步 subprocess 转换、自动 verify 与历史日志；它只负责导出与核验，不改变训练配置合并链。
- **FP8 / MXFP8（实验）**：`anima`、`krea2_raw`、`z_image`、`qwen_image_2_1`、`moss_image` 的普通冻结底模 LoRA 训练支持 `base_compute="w8a8_fp8"`（RowWise）或 `"w8a8_mxfp8"`（32×32 共享 scale）。首版要求 BF16 eager、关闭融合与 PP，换块仅用 BF16 传输。设备须通过双向 `scaled_mm` 探测，逐族真机质量待验收。详见[配置、接入点与 GPU 探针](experimental/fp8-mxfp8-training.md)。
- **Jetfire INT8（五族主推 8-bit 方案）**：全部 5 个模型族的普通训练入口开放实验参数 `--base_compute w8a8_jetfire`；`w8a8_convrot` / `w8a16_convrot` 保留为 Anima / Krea-2 兼容对照方案。
  - **Eager**：Krea-2 13B、MOSS-Image 42 层（`512×512` 与 `1024×1024 bs=1/2`，早期 1024 档 Jetfire 单独提速 `1.16×`）与 Anima 28 层已在 GA102 通过无换块 `train.py` 冒烟；Z-Image 与 Qwen Image 2.1 已通过[官方宽度 4 层架构探针](findings/jetfire_three_families_ga102_20261211.md)。[整模短训](findings/five_family_attention_20261223.md)中，Qwen Image 2.1 完成 5 步更新，Z-Image 的 `main_blocks` 在 W2 逐行缩放修复后，双向 INT8 在融合开启、关闭和换出 3 块的配置下均完成 5 次有效更新。MOSS-Image 1024 两个 batch 档也已验证 Fusion 与 Jetfire 可叠加，数据见 [Wave 1–2 实测](findings/jetfire_wave12_ga102_20261212.md)。
  - **选层 K128**：五族均已在 SM86 完成指定主干 FFN 下投影使用 K128 前向、K32 dY 的 [5 步功能短训](findings/five_family_attention_20261223.md)。该实验默认关闭，选层和限制见 [Jetfire 训练说明](experimental/jetfire-triton-m23.md)。
  - **块交换**：五族接入 `block_swap_transfer_dtype=bf16` 的原样搬运路径，不支持 Jetfire 与 INT8/FP8 量化传输叠加。端到端短训已覆盖 GA102 上的 Krea-2 13B `blocks_to_swap=8` 和 SM86 上的 Z-Image `blocks_to_swap=3`。
  - **编译**：Anima 常驻 Jetfire 已在 GA102 通过 `torch_compile=True` 真机短训；预检仍发通用 Jetfire 编译警告。Krea-2 与 Qwen Image 2.1 已通过 [SM86 单块动态全图捕获](findings/jetfire_wave12_ga102_20261212.md)（§14），完整模型编译短训待验收；Z-Image 与 MOSS-Image 仍由族级门禁拒绝编译。
  - **参数与限制**：`--jetfire_stochastic_rounding` 与 `--jetfire_fused_nonlinear`（五族可用）均已接入 CLI 与 WebUI。CLI 默认关闭这两项，WebUI 切换到 Jetfire 时通常自动开启融合非线性，Anima eager 已启用 DiT 归一化融合时保留原选择。Anima 2B 400 步长训质量对照实测：启用 SR 后留出 MSE `0.097687` 追平 BF16（`0.097693`），再叠加 `--jetfire_fused_nonlinear` 后稳态步时降至 `0.963 s/step`（比 BF16 快 `18.3%`、比同口径最新版 `w8a8_convrot` `1.418 s/step` 快 `47.3%`）、峰值显存 `3.92 GiB`、留出 MSE `0.097567`。预量化 mixed-NF4 与 `qwen_fused_projections` 仍只接受 `base_compute=bf16`，PP v0 不接受 Jetfire。其余四族 400 步出图评测待完成。配置与运行边界见 [Jetfire Triton M2.3](experimental/jetfire-triton-m23.md)。
- **Composable INT8（实验）**：全部 5 个模型族的普通训练入口已接线 opt-in 参数 `--base_compute composable_int8`（别名：`w8a8_composable`、`composableint8`、`composable-int8`），通过 `library/quantization/composable_int8/` 在 `apply_to` 之后将冻结主干 Linear 打包为逐行/分组 INT8 并保留浮点适配器。默认 `composable_int8_backend="auto"` 按架构自动分派：SM80+ 选 `triton_rowwise`，SM75 选 `cublaslt_int8`（缺库回退 `int_mm`），SM<75 拒绝。支持复用 `BlockSwapManagedTensor` 配合 `blocks_to_swap` / `auto_block_swap`（含 Qwen 预览换块，传输精度须保持 `block_swap_transfer_dtype="bf16"`，禁止 `int8` / `fp8` 块交换传输）；硬门禁要求 eager（`torch_compile=false`）、禁用 PP v0 / DoRA / 解冻底模 / NF4 / ConvRot / QTIP / ROCm-HIP；`cublaslt_int8`（含 SM75 `auto`）拒绝 `wt_mode="none"`；MOSS-Image 在 SM80+ 支持模型加载期异步预编译（`--composable_int8_async_precompile`）；MOSS-Image 与 Krea-2 配合 `--composable_int8_weight_cache_dir`（拒绝 `..`）时，冷启动自动落盘 v2 预量化缓存与 `_source_index` 源索引，热启动通过 `meta` 骨架直载缓存跳过全量 BF16/FP16 权重读盘与内存常驻（源变更或缓存损坏自动回退全量加载并自愈）。完整 CLI 接线与 schema 见 `library/training/cli_args.py` 与 `library/training/compat/quant_checks.py`；SM86/SM75 实测与消融见 [SM86 可组合 INT8 报告](findings/sm86_composable_int8_report_20270101.md) 和 [SM75 可组合 INT8 报告](findings/sm75_composable_int8_report_20270101.md)（主线真实大模型长训端到端验收待补）。

### 3. 跨族产物严格隔离
不同模型族的权重、缓存与 adapter 无兼容面（回归测试见 `tests/test_adapter_family_isolation.py`）：

| 模型族 | 训练 `forward_for_loss` 输入形状 | Latent Cache 后缀 | Text Cache 后缀与 Schema |
| --- | --- | --- | --- |
| `anima` | 5D `(B, 16, 1, H/8, W/8)` | `_anima.npz` | `_anima_te.safetensors` (`anima_te_v1`，max-padded) |
| `krea2_raw` | 5D `(B, 16, 1, H/8, W/8)` | `_anima.npz`（共用 Qwen VAE 空间） | `_krea2_te.safetensors` (`krea2_te_v1`, width=2560) |
| `z_image` | 5D `(B, 16, 1, H/8, W/8)` | `_z_image.npz`（Flux 仿射 `(x-0.1159)*0.3611`） | `_z_image_te.safetensors` (`z_image_te_v1`, 512 tokens) |
| `qwen_image_2_1` | 4D `[B, 64, H/16, W/16]` | `_qwen_image_2_1.npz`（64ch RGBA VAE 逐通道归一化） | `_qwen_image_2_1_te.safetensors` (`qwen_image_2_1_te_v1`, width=4096) |
| `moss_image` | 4D `[B, 128, H/16, W/16]` | `_moss_image.npz`（stride 16 packed BN） | `_moss_image_te_{nf4,bf16,auto,w4a8}.safetensors` (`moss_image_te_v2`，按真实长度缓存，`max_text_tokens` 记录上限) |

LoRA checkpoint 通过 `ss_model_family` metadata stamp（未标记旧权重视为 `anima`）由 `networks/lora_anima/factory.py::require_adapter_family` 在加载张量前严格校验，防止跨族“零模块命中却静默放行”。

## 各非默认模型族关键边界摘要

### Krea-2 (`krea2_raw`)
- 起始配置：`configs/methods/krea2_lora.toml`（`sm<80` NF4 内层 FP16 为 `configs/methods/krea2_lora_nf4_fp16.toml`）。
- 单流 28-block MMDiT + Qwen3-VL 文本缓存；默认 full checkpoint、fixed resident block compile（拒绝 dynamic-seq 与 CUDA Graph compile 模式）及 `flash`/`torch`/`sdpa` attention。
- `blocks_to_swap` 上限为 `26`（28 块中至少 2 块常驻）。`attn_mode="flash"` 不允许 `caption_dropout_rate > 0`（预检报 `krea2_flash_caption_dropout`）；需要整句 dropout 时使用 `torch` 或 `sdpa`。
- 独立推理走 `library/models/krea2_raw/inference_runner.py`（`single` / `batch` + `euler`，自动 flow shift；`batch` 走三阶段复用执行器，暂仅支持 `--infer_batch_size 1`），拒绝 `interactive` 与 Anima 专属增强参数。性能与显存消融结论见 [Krea-2 速度总结](findings/krea2_3080_speed_final.md) 及 [PP 显存与 WebUI 验收](findings/krea2_pp_webui_acceptance_20261117.md)。

### Z-Image (`z_image`)
- 起始配置：`configs/methods/z_image_lora.toml`。
- 官方 Diffusers 30-layer transformer + Qwen3 ChatML 倒数第二层 512-token 缓存 + Flux VAE（shift `6`）；`blocks_to_swap` 支持 `0` 或 `1..28`（仅交换 30 个 main layers，refiner 与首尾层常驻）。
- 要求所有层级 `caption_dropout_rate = 0`；不支持 `torch.compile`、selective/offloaded checkpoint、运行期 NF4 或 ConvRot；预量化 mixed-NF4 只在 `base_compute="bf16"` 下加载。独立 CLI 推理与 WebUI `image-test` 走 `library/models/z_image/inference_runner.py`，支持 `single` / `batch` + `euler` 与最多 1 个 plain LoRA（共享 `library/inference/plain_lora.py` 严格校验 `ss_model_family=z_image`）；`interactive`、`--infer_batch_size > 1` 及非 plain LoRA 仍拒绝。

### Qwen Image 2.1 (`qwen_image_2_1`)
- 起始配置：`configs/methods/qwen_image_2_1_lora.toml`。组件为 32-block DiT、Qwen3-VL 8B 与 64-channel RGBA VAE。单文件 TE 需同级或上层存在匹配的 Qwen3-VL `tokenizer/` 目录（ComfyUI `qwen25_tokenizer` 仅作词表不等价的兼容回退）。
- 支持 `qwen_image_2_1_task = "t2i" | "edit"`：
  - **训练**：BF16、full checkpoint、`torch`/`sdpa`（默认 `torch`）或 opt-in packed varlen `flash`、`transformer_blocks` 块交换与 apply 后 per-block `torch.compile`（GA102 已完成整模 32 层 BF16 与 Jetfire `blocks_to_swap=16`、`16/32` 常驻块编译动态序列短训冒烟）。T2I 与 Edit 均已开放 `lora`/`lokr`/`loha`（Edit `lokr`/`loha` 已通过 GA102 真实 32 层训练与 128 模块重载验收）；Edit 数据集按同配对名“编辑前/编辑后”子集一对一配对，要求 `batch_size=1`、关闭随机几何/颜色增强（见 [模型训练能力与编辑数据集](configuration/model-training-capabilities.md)）。受限 NF4 Edit 编译实验开关见 [Qwen NF4 编译实验](experimental/qwen-nf4-compile.md)。
  - **训练预览与独立推理**：预览块交换覆盖与 VAE 解码见 [训练预览显存策略](configuration/sample-preview-memory.md#qwen-预览块交换覆盖)，可选 `use_kv_cache=true` 前缀缓存见 [A/B/C 验收](findings/qwen_sampling_kv_abc_90hx_20261002.md)。独立 CLI 推理（`library/models/qwen_image_2_1/inference_runner.py`）支持 `single` 与 `batch` + `euler` 的 T2I/Edit（1–4 张参考图；`batch` 经 TE → ref-VAE → DiT → VAE 分阶段隔离与 `(ref_paths, image_size)` 去重）、`lora`/`lokr`/`loha` 与多权重叠加及 `--latent_path` 再解码（[独立推理验收](findings/qwen_standalone_inference_20261005.md)）；不支持 `interactive` 与 `--infer_batch_size > 1`。
  - **WebUI `image-test`**：前后端已接入 `qwen_image_2_1_task`（`t2i`/`edit`）、有序 1–4 张 `reference_images`（复用 `/api/config/sample-references` 上传/路径导入与预览）、Euler + BF16 + 32 对齐校验与自动 `flow_shift`；Qwen T2I 与双参考图 Edit 已通过 GA102 隔离 WebUI 在线 HTTP + 真权重端到端验收（`wall_s ≈ 42.1 s`，见 [五模型族审计与验收 §10](findings/five_family_model_audit_20261210.md)）。

### MOSS-Image (`moss_image`)
- 起始配置：`configs/methods/moss_image_lora.toml`（及分辨率/文本上限档位 `_t768`、`_t512`、`_tecap1024`，完整使用说明见 [MOSS-Image 配置](configuration/moss-image.md)）。
- 42-layer 4D DiT（training shift=1，预览 Euler shift=5），支持文生图 `lora`/`lokr`/`loha`（禁用 Method Adapters）、`torch`/`sdpa`/`mem_efficient`/`flash`（BF16 varlen `head_dim=128`，GA102 42 层实测 `layer0_rel_l2=0.000504`、`out_cos=0.999646`、跨样本隔离 `0.0`）、full checkpoint、`blocks_to_swap = 0..40` 及全层级 `caption_dropout_rate = 0`。
- `selective_checkpoint=retain_attention` 在 CUDA FP16/BF16 稠密路径保留注意力输出和 FP32 LSE，反向时省去注意力前向重算。普通 BF16、Jetfire 和 QTIP + Jetfire 均可使用。关闭 `gradient_checkpointing`、自动换块和 PP，设置 `blocks_to_swap=0`，留空 `selective_checkpoint_blocks`。SM75 FP16 选 `attn_mode=mem_efficient`，前向使用 PyTorch 省显存注意力。
- 文本编码器默认 `moss_te_quantization="nf4"`（可选 `"bf16"`、`"auto"`），[ComfyUI Qwen3.5 9B W4A8 单文件](configuration/moss-image.md) 自动按原生格式加载，缓存保存真实 token 长度并将 `max_token_length`（`1..4096`）写入 `moss_image_te_v2` 身份；切换量化方式或 `max_token_length` 必须重建文本缓存。支持双卡 1F1B PP 训练会话与离线 `mixed_nf4`（`main-mlp` / `aqlora`，不支持在线 `base_compute="nf4"`），并已开放内层块 `torch.compile`（`library/models/moss_image/compile.py::compile_moss_blocks`，仅编译 `_forward`/`_forward_packed`、默认 Inductor 模式且禁 `cudagraphs` / `compile_seq_bands`，GA102 42 层 `torch`/`flash`/`swap=16`/`lokr`/`loha`/`moss_triton_fusion="all"` 6 组均通过；独占卡对比收益基准待 `blender` 退出后补测）。可选 `moss_triton_fusion`（`off`/`all`/`situ`/`norm`，默认 `off`；CLI 与 WebUI `/next` 均已接线）开启 MOSS 专属 SiTU-GLU 与 RMSNorm/AdaLN Triton 融合算子，兼容 BF16、`w8a8_jetfire` 与 QTIP 1MAD（`off` 时仍兼容读取环境变量 `MOSS_TRITON_FUSION`）。独立 CLI 推理走 `library/models/moss_image/inference_runner.py`，支持 `single` / `batch` + `euler`、`attn_mode=flash`（限 BF16）、`lora`/`lokr`/`loha` 与多权重叠加（`lokr`/`loha` 均通过 GA102 42 层训练与 `reload_max_abs=0.0` 重载及双挂载验收；`interactive` 与 `--infer_batch_size > 1` 仍拒绝）。

#### SM75 运行时开关

以下是 [W18 生产路径](findings/jetfire_dual_arch_sm75_sm86_campaign_20261231.md)的默认值。开关控制符合条件的算子，其他架构沿用各自的分派路径。

- `DRAGON_SM75_FA2_BWD=1` 允许 MOSS `mem_efficient` + `retain_attention` 使用 SM75 FA2 反向核。要求非因果、连续对齐的 FP16 BSHD、头维 128 和 FP32 LSE。设 `0`、输入不匹配或扩展构建/加载失败时使用 PyTorch efficient SDPA 反向。已启动的核返回错误时直接报错。
- `JETFIRE_SM75_FUSED_LORA=1` 允许 SM75 FP16 eager 的 Jetfire 投影融合 LoRA 上投影（U3）。设 `0` 关闭融合。编译中、原生核不可用或权重格式、对齐、秩等条件不满足时，底模投影与 LoRA 增量分开计算。
- `JETFIRE_SM75_FUSED_LORA_MAX_K=8192` 是 U3 输入维度 K 的上限，含等号。设 `4096` 可收紧范围，设 `0` 排除全部正 K。超限或无法解析为整数时走分离计算，LoRA 仍生效。

## 仍存在的架构耦合与修改清单

| 区域 | 当前事实 | 维护要求 |
| --- | --- | --- |
| Family Registry | 静态注册 5 个模型族，`dispatch_model_family` 强制全覆盖 | 补齐全部 handler 与 fail-closed 测试；能力目录变更后按[接线规范](guidelines/backend-wiring-generalization.md)重新生成并校验前端快照 |
| 训练辅助层 | `training` 能力提供 `load_text_encoder()`、`load_vae()` 和 `default_lora_target_kwargs()`，独立推理挂载 plain LoRA 时也复用默认目标 | 新族须补齐插件契约和 DiT 加载分派，不得伪装成 Anima 5D 布局或借用 Anima fallback |
| 兼容门禁 | CLI 与 WebUI 共用 `compat_matrix.py::check_training_compat`，分项检查见 `compat/`、`moss_compat.py` 与 `pp/gate.py` | 仅按 `compat/policy.py` 的审计分类降级；WebUI 组件检查另须覆盖 [component_preflight.py](../web/services/config/component_preflight.py) 中的 `MODEL_COMPONENT_PREFLIGHT_SPECS` |
| 推理与预览 | Anima、Krea-2、Qwen、Z-Image、MOSS 各有族 runner；通用入口只通过插件构建并调用 `validate/prepare/generate_latent/save_output` | 新族必须补齐插件与 runner 方法面；`supported_inference_modes` 为空时必须拒绝，不得借用 Anima 采样器 |

相关核心回归测试：`tests/test_model_family_registry.py`、`tests/test_model_family_fail_closed.py`、`tests/test_adapter_family_isolation.py`、`tests/test_pipeline_parallel_multimodel.py`、`tests/test_compat_unverified_policy.py`。
