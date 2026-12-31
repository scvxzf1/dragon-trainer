# 模型训练能力与编辑数据集

状态：稳定

模型配置页的能力标签由后端按模型族注册信息只读派生，随 `model_family` 切换，不是可以自由填写的授权开关，也不通过模型文件名猜测能力。当前 5 个已注册模型族的训练任务与适配器能力如下：

- **Anima / Krea-2 / Z-Image**：支持普通文生图训练，开放网络变体选择（不代表所有变体组合均已完成真机质量验收）。
- **Qwen Image 2.1**：支持普通文生图（`t2i`）与编辑训练（`edit`）；其中 `t2i` 支持 plain LoRA 与实验性 LoKr / LoHa，`edit` 仅支持 plain LoRA。
- **MOSS-Image（`moss_image`）**：支持普通文生图训练，仅支持 plain LoRA。

这些标签表示本训练器已接入的训练能力，不代表该模型在所有推理工具中的能力。

训练配置中的“采样样张”能力单独由 `supported_preview_tasks` 和
`max_preview_references` 声明，不从训练标签推断。当前 Qwen Image 2.1 支持文生图和最多 4 张参考图的
编辑采样；单条样张中所有参考图按目标尺寸缩放后的总像素数不得超过 4 Mi，整份样张文件中所有参考图缩放后的累计像素数不得超过 16 Mi（16777216 像素）。参考图在启动时复制为本次运行的快照，正向/负向条件与参考 latent 由采样提示词缓存机制（`library/training/sample_prompt_cache.py`）管理并在 DiT 加载前就绪。采样使用训练中当前 LoRA 权重，输出编辑对比图并保留原始结果。此外，Qwen T2I / Edit 的 `single` + `euler` 独立 CLI 推理（`inference.py`）与采样提示词缓存均已落地，CMP 90HX 上的单 / 双 / 四参考图编辑采样热测与独立 CLI 推理验证均已通过（见 [编辑采样热测](../findings/qwen_edit_sampling_hot_20260928.md) 与 [独立推理记录](../findings/qwen_standalone_inference_20261005.md)）。

WebUI 通用 `image-test` 与训练预览是不同入口。前后端基于 `/api/config/model-families` 的推理能力目录与注册表门禁联动：对全部 5 个模型族动态约束采样器、注意力后端、推理精度、默认/自动 `flow_shift`、Qwen Image 2.1 `t2i`/`edit`（有序 1–4 张参考图）及 MOSS-Image `moss_te_quantization`（`nf4`/`bf16`，禁用 LoRA）并向 `inference.py` 透传对应参数；Qwen T2I、Qwen Edit 双参考图与 MOSS-Image T2I 的在线 WebUI HTTP + 真实权重端到端联调已通过 GA102 验收（详情见 [五模型族审计与验收 §10](../findings/five_family_model_audit_20261210.md) 与 [多模型支持现状](../multi_model_support.md)）。

## 使用流程

1. 在模型配置页选择模型族和组件路径，可按训练能力筛选模型组合。
2. 数据集页以同一配对名称关联“编辑前”和“编辑后”子集，可保存多组配对。
   数据集编辑本身不要求当前选中某一模型。
3. 应用数据集时，后端检查目标模型能力和任务契约，再写入对应运行参数。
   未通过校验不会写入目标训练配置。
4. 训练配置预检查显示当前模型、支持任务、当前任务和数据集任务。
   外部 `dataset_config` 优先于内嵌数据集参与任务检查。
5. 启动与 CLI 数据集加载阶段仍执行共享兼容检查，不能通过手改标签绕过。

普通预处理流程允许数据集 TOML 尚未生成，此时显示警告和“尚未确认”，不假称已识别数据任务。
显式编辑训练的关联数据集缺失、无法解析或为空时会阻止启动。

## 兼容与边界

- **五族统一 LoRA 注入范围 (`lora_target_preset`)**：CLI、TOML 与 WebUI `/next` 均已接入 `lora_target_preset`（`attn` / `attn_mlp` / `all`，默认 `attn_mlp`），避免 `moss_image`、`z_image`、`qwen_image_2_1` 默默排除 FFN/MLP；五族精确目标见 [多模型支持总表](../multi_model_support.md#五族-lora-注入范围预设lora_target_preset)。

- 保留 `qwen_image_2_1_task = "t2i" / "edit"`，缺省仍为 `t2i`。
  发现参考图不会静默切换任务；应用编辑预设时会显式写入 `edit`。
- `qwen21` 和 `qwen_image_21` 别名在 Apply 与预检查入口统一规范化。
- Qwen 编辑训练继续要求条件/latent 缓存、batch size 1、完整配对和确定性变换；
  能力标签不解除 adapter、精度、正则或增强限制。
- 模型库 API 中 `training_tasks`、`capability_labels` 仅为响应字段，
  不写回模型库 TOML。旧配置不需要迁移，也不依赖模型库 ID 才能预检查。
- 模型识别以最终训练配置的 `model_family` 为准；本功能不新增权重内容鉴定。
- 编辑采样样张使用现有提示词文件的单行 JSON 记录。多参考图通过有序数组 `reference_images` 指定，
  最多 4 张；顺序会保留。旧字段 `reference_image`（单一路径）继续兼容，但同一条记录不能同时填写
  `reference_image` 和 `reference_images`。例如：
  `{"prompt":"给照片上色","sample_task":"edit","reference_images":["data/ref-a.png","data/ref-b.png"],"width":512,"height":512,"seed":42,"sample_steps":28,"guidance_scale":1}`。
  缩放到样张目标尺寸后，数组中参考图的总像素数最多为 4 Mi；超过会在启动预检查时拒绝。旧的纯文本提示词行继续有效；路径导入会复制到配置根的 `sample-references/`，不会改动数据集目录。
- 采样多参考图只影响训练过程中的编辑预览，不改变编辑训练数据集的配对契约：目标图仍与其训练参考图一对一配对。

## 兼容预检策略（`--compat_unverified_policy`）

训练启动前 `library/training/compat_matrix.py::check_training_compat` 会做跨族兼容预检；
WebUI 预检查、CLI 启动和 `bootstrap` 共用同一份判定。2026-11 起默认 `warn`：

| 档位 | 语义 | 放行范围 |
| --- | --- | --- |
| `strict` | 复现旧版判定，排障与回退用 | 受该策略管理的未验证组合均为 error（与旧版差异见策略文档 §1） |
| `warn`（默认） | 只放行“实现会生效、仅缺真机验收”的组合 | 审计 C1 的 7 个 code → warning |
| `allow` | 额外放行族内从未读取、放行即 no-op 的键 | 再加 13 个 C2-ignored → warning |

- 入口：CLI `--compat_unverified_policy strict|warn|allow`，或训练配置同名键；WebUI 表单
  尚未暴露该字段，WebUI 启动沿用默认 `warn`。
- 真矛盾、输入校验和“放行即下游 raise”的拦截在任何档位都是 error，`allow` 不会绕过。
- 每条降级 warning 带 `[unverified 未验证]` 与原因；启动日志另打一条
  `compat_unverified_policy=<policy> relaxed: [codes]` 汇总，便于确认本次实际放行了什么。
- checkpoint metadata 记录 `ss_compat_unverified_policy`（档位）与
  `ss_compat_unverified_relaxed`（本次实际降级的 code 列表），事后可判断该次运行是否用过
  未验证组合。
- 逐条依据见[审计](../findings/compat_unverified_audit_20261109.md)与
  [策略文档](../findings/compat_unverified_policy_20261109.md)（含 strict 差异账与已知后续）。

### MOSS-Image 的融合与注意力

在 WebUI 中可同时选择 `dit_triton_fusion=rope` 和 `moss_triton_fusion=all`、`norm` 或 `situ`。专属选项为 `off` 时，训练进程再读 `MOSS_TRITON_FUSION`。若仍关闭，则使用共享配置及其环境回退 `DRAGON_DIT_TRITON_FUSION`。

专属融合生效时接管 `norm/act`、排除 `pack`，保留共享配置显式请求的 `rope`（含 `auto`、`all` 或带 `rope` 的列表）。仅从共享环境变量启用的 RoPE 不会保留。只选 `rope` 时无需处理重叠警告。请求被接管或排除的子项时，预检提示 `dit_triton_fusion_moss_overlap`。已排除的 `pack` 不会触发 `dit_triton_fusion_pack_block_swap`。

MOSS 支持 `torch`、`sdpa`、`mem_efficient` 和 `flash`（限 BF16）。普通 BF16、Jetfire 和 QTIP + Jetfire 训练都可选择 `selective_checkpoint=retain_attention`，保留注意力输出和 FP32 LSE。此时关闭完整梯度重算、激活卸载、换块（含自动换块）和 PP，留空重算块编号。SM75 FP16 请选择 `attn_mode=mem_efficient`。

### Jetfire 实验组合

训练默认使用 `base_compute="bf16"`。五族普通训练均可显式选择 Block INT8（Jetfire）。Linux 上的 SM75 和 SM80+ 优先使用原生 CUDA，扩展无法加载时回退 Triton。Jetfire 换块使用 `block_swap_transfer_dtype=bf16` 原样搬运打包载荷。`int8` 与 Jetfire 互斥，启用换块时也拒绝 `fp8_e4m3`；这些硬错误不能由 `--compat_unverified_policy` 放行。

**Wave 11 架构预检**覆盖 `base_compute=w8a8_jetfire` 及其别名 `blockint8`、`block_int8`、`jetfire`。WebUI 主动探测所选 GPU 的硬件信息，逐卡检查计算能力（`cap`）。相同计算能力只计一次，中文提示按警告码汇总受影响的架构。例如同时选择 SM86 和 SM89 时，只提示 SM89。

| 计算能力 | 预检码 | 运行路径 |
| --- | --- | --- |
| `cap >= (8, 0) and cap != (8, 6)`（SM80、SM89、SM90+ 等） | `jetfire_arch_unverified_sm80_plus` | 使用通用 SM80+ 原生核，未启用 SM86 专项优化。SM89 / SM90+ 可对比原生 FP8。 |
| `cap < (7, 5)`（如 SM70） | `jetfire_arch_unverified_pre_sm75` | 无法使用 Jetfire 原生 CUDA cubin，自动回退到 Triton 或 ATen。 |

两项均为**非阻断 warning**，即使 `compat_unverified_policy=strict` 也不会拦截训练。启动时 `bootstrap_helpers.py` 对当前进程的 CUDA 设备复用同一判定，命中时输出 `[jetfire]` 警告。SM75 和 SM86 各有专项核，不触发这两类警告。

**BF16 反向**要求所有选中的 GPU 均为 SM80 或更高架构。SM75 会将默认混合精度从 `bf16` 改写为 `fp16`，此时选择 `forward_int8_backward_bf16` 仍会触发硬错误 `jetfire_bf16_backward_requires_sm80`。SM75 请使用 `bidirectional_int8`。SM86 保留原生 `bf16`，支持 `S12` 滑窗和深 K 尾波分片。

SM80 以下启用 `jetfire_fused_nonlinear` 会收到非阻断提示 `jetfire_fused_nonlinear_triton`。运行时使用 Triton 融合非线性核，可继续训练。

**双向 INT8** 默认缓存 `dX` 所需的权重转置（`jetfire_dx_transpose_cache=true`）。容量上限 `jetfire_dx_transpose_cache_max_mib=384`（MiB），设为 `0` 可禁用。`--jetfire_stochastic_rounding` 默认关闭，CLI、TOML 和 WebUI 均可配置。

启用编译仍会触发 `jetfire_torch_compile` 通用警告。Anima 已通过 GA102 常驻编译短训，其他族的编译门禁与验收范围见[多模型支持现状](../multi_model_support.md)。参数与分派条件见 [Jetfire M2.3](../experimental/jetfire-triton-m23.md)，实测对照见[双架构总报告](../findings/jetfire_dual_arch_sm75_sm86_campaign_20261231.md)。

#### SM75 环境变量

这些变量由训练进程读取。排查性能时可逐项关闭并保留其余训练配置，详细条件见[多模型支持现状](../multi_model_support.md#sm75-运行时开关)。

| 默认值 | 关闭与回退 |
| --- | --- |
| `DRAGON_SM75_FA2_BWD=1` | MOSS 的 `mem_efficient` + `retain_attention` 在 SM75 FP16、非因果、头维 128 时尝试专用 FA2 反向。设 `0`、输入不匹配或扩展构建/加载失败时回退 PyTorch efficient SDPA 反向。不会切换前向后端。 |
| `JETFIRE_SM75_FUSED_LORA=1` | SM75 FP16 eager 允许 U3 融合 LoRA 上投影。设 `0`，或编译、数据格式、对齐、秩等条件不满足时，分别计算底模投影和 LoRA 增量。 |
| `JETFIRE_SM75_FUSED_LORA_MAX_K=8192` | 仅输入维度 `K <= 8192` 可进入默认 U3 路径。设 `4096` 可缩小范围，设 `0` 对全部正 K 关闭。超限或非整数值回退分离计算，不关闭 LoRA。 |

### QTIP 1MAD 离线预量化导入

离线预量化 QTIP 1MAD `.safetensors` 权重（由 `python tasks.py convert-qtip` 导出，支持单文件及 `z_image`/`moss_image` Diffusers `transformer/` 源目录）不设独立 WebUI 切换开关：直接在 `pretrained_model_name_or_path` 填写导出后的 `.safetensors` 路径，并保持 `base_compute="bf16"`，由加载器按 header manifest 自动识别（`inference.py` 独立推理四族亦已通过 `qtip_inference.py` 自动识别接入，要求 `runtime_dtype="bf16"`、`compile=false`、`blocks_to_swap=0`）。CLI 启动与 WebUI 预检共用 `check_training_compat()`：跨族错配、未开放模型族、损坏或篡改的 QTIP header（`qtip_invalid_checkpoint`）以及运行合同冲突（须 `mixed_precision="bf16"`、`torch_compile=false` 与 plain LoRA，通常使用 full checkpoint，MOSS 的 `qtip_4b_jetfire` 档位改用无换块的 `retain_attention`；完整重算支持 `blocks_to_swap > 0` 但须 `block_swap_transfer_dtype="bf16"`，拒绝 `int8`/`fp8_e4m3`；`qwen_image_2_1` 另禁融合/分段/KV 预览）在全部 `--compat_unverified_policy` 档位下均为硬错误。当前 `krea2_raw`（400 步质量对照 + `blocks_to_swap=12` 冒烟 + 独立推理真机验收）与 `moss_image`、`z_image`、`qwen_image_2_1`（三族全尺寸权重离线转制与 10 步 `train.py` 真机冒烟）均已在 GA102 实证通过；`anima` 维持拦截。

## 实现入口

- `library/models/family_registry.py`：`supported_tasks` 及旧任务键绑定。
- `library/training/task_contracts.py`：任务投影、能力门禁、模型专属编辑契约。
- `library/training/compat_matrix.py`：共享训练兼容入口。
- `web/services/config/preflight_tasks.py`：读取实际数据集及任务摘要。
- `GET /api/config/model-families`：前端只读能力来源。

新增编辑模型必须同时提供训练实现、能力声明、任务键和编辑契约；仅增加标签不会放行。
定向回归入口为 `tests/test_training_task_capabilities.py`、
`tests/test_web_qwen_image_edit_dataset.py`、`tests/test_model_config_service.py`，
前端 `ModelCapabilities.test.tsx`、`editDataset.test.ts` 和
`e2e/model-task-capabilities.spec.ts`。浏览器测试使用隔离 API fixture，不启动真实训练。
