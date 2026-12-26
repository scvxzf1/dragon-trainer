# R36–R62 静态、CPU 与单卡验收总账

状态：已按 R62 + GPU 0 端到端实测更新（常规功能/五族接线阶段收口；独占卡基准、长训质量 A/B 与双卡/V100 项仍待对应环境验收）。

初始范围从 R36 `33491040` 到 R49 后的 `36309f20`；后续补入 R50–R62 修复、五族接线解锁与本机单卡验收记录。R36 将谱梯度白化默认后端切换为 `eigh_tiered`，历史测量与长训边界见[白化报告](energy_eq_fast_whitening_20261225.md)。
R38 明确 MOSS 换块须开启 `gradient_checkpointing`，并收紧 flow 权重与 Huber 参数校验。R39 对应普通提交 `0e5900c1`，修复 Conv2d 与 4D Linear 的掩码布局及 DoRA 幅值、偏置和 FP16 边界。

## 单卡验收环境与边界

- **宿主机**：单卡可见（`GPU 0`，sm_86，`20480 MiB` 显存，`PyTorch 2.12.0+cu130` / CUDA `13.0`）。
- **显存争用说明**：验收期间 `blender` 常驻约 `1998 MiB`（`nvidia-smi` 记录 `2069 MiB` 已用 / `17984 MiB` 可用）。因此仅宣称功能与数值回归结果，不做严格吞吐、延迟或峰值显存基准结论。
- **未解锁环境**：当前无第 2 张 GPU（双卡 NCCL 与 PP v0 联机恢复无法运行），也无 `sm<80`（V100/Turing）设备；可选包 `prodigy-plus-schedule-free` 未安装。

## 8 个模块的接线状态

默认训练均未启用这 8 项。前 7 项未找到训练入口调用，BatchedMuon 可由通用优化器加载器显式选择。用例名相对 `tests/`。

| 模块与落地提交 | 当前接线边界 | CPU 用例 |
| --- | --- | --- |
| `library/models/moss_image/outline_loss.py` · R36 `33491040` | 独立轮廓损失函数。校准基 `library/models/moss_image/calibration/outline_dirs.safetensors` 由 `4aa072e6` 纳入版本库，训练 loss 未调用。 | `test_r36_moss_outline_loss.py` |
| `library/models/moss_image/sigma_schedule.py` · R37 `50eb5104`、R42 `0b01a876` | 独立低噪声占比调度与截断 logit-normal 采样，未替换训练采样器。 | `test_r37_moss_clean_end_epoch.py`、`test_r42_moss_sigma_sampler.py` |
| `library/models/moss_image/adaptive_sigma.py` · R40 `7bc64f58` | 独立 Welch z 控制器，比较同一窗口的 `native_clean` 与 `noisy` 两桶。最终 σ > 0.5 的混合样本也计入 `noisy`。未接入训练反馈。 | `test_r40_moss_adaptive_sigma.py` |
| `library/models/moss_image/residual_rotation.py` · R38 `d1d2905b` | 独立 Hadamard 正逆变换，训练和推理均未调用。 | `test_r38_moss_residual_rotation.py` |
| `library/models/moss_image/activation_offload.py` · R38 `d1d2905b`、R43 `3f190b42` | 独立队列，CPU 模拟后端覆盖槽位复用、流同步与在途拷贝竞态。`library/training/moss_compat.py` 仍拒绝开启 `activation_offload`。 | `test_r38_moss_offload_manager.py`、`test_r38_moss_compat_fixes.py` |
| `library/anima/adapter_precision.py` · R37 `50eb5104` | 需显式调用 `apply_llm_adapter_fp32_` 切换适配器前向计算精度，参数 dtype 保持原值。 | `test_r37_anima_fp32_llm_adapter.py` |
| `library/quantization/input_mean.py` · R37 `50eb5104` | 独立 INT8 输入均值加载、中心化与偏置补偿，量化路径未自动调用。 | `test_r37_int8_mean_helper.py` |
| `library/training/batched_muon.py` · R37 `50eb5104`、R42 `0b01a876` | `get_optimizer` 可按 `optimizer_type="library.training.batched_muon.BatchedMuon"` 加载。跨参数组梯度共享存储时回退父类，CPU 批处理需显式开启。 | `test_r37_batched_muon.py` |

## R40–R49 核心修复

原子写入以单个文件为单位。多个 rank 的恢复一致性仍需联机验证。

| 主题 | 提交 | 修复与核对入口 |
| --- | --- | --- |
| latent 失效 | R40 `7bc64f58`、R41 `678dbaca` | 共享预处理 `library/preprocess/latents.py` 检查 NPZ 目标键和形状，损坏则重建。按解码所用原图字节写入 `source_sha256`，同路径换图导致摘要不匹配时重建，不沿用其他分辨率。VAE 身份可含 `compute_dtype`。 |
| TE 失效 | R42 `0b01a876`、`e5a1bf6e`、R43 `3f190b42`、R44 `44dfb6c8` | `library/preprocess/text.py` 的 `caption_source_sha256()` 对生成随机变体前的解析结果求摘要，五族 TE 预处理以 `caption_sha256` 存取。提供预期摘要时，已知不匹配即重建。MOSS 专用脚本已透传 `require_cache_identity`。 |
| 取样与并发 | R40–R41、R43、R48 `db9ea79e` | `library/datasets/` 在索引桶前同步 epoch/step，隔离各加载器计数器与洗牌 RNG。MOSS 卸载队列修复见上表。`library/cache_pool/store.py` 遇到 `EEXIST` 或 `ENOTEMPTY` 时校验已发布的清单。 |
| 预处理与推理落盘 | R40、R44–R48 | 共享及各族 latent NPZ、TE/PE、Qwen Edit 缓存、DreamBooth 信息缓存、预处理 PNG、推理侧车和 latent 改用临时文件替换。R46 `90228a76` 同时修正 `library/datasets/image_utils.py` 对批内 NaN 样本的归因。 |
| 保存与恢复 | R44、R45 `a3f30b7a`、R48 | `library/training/` 中 PP 分 rank 存档、恢复状态与 `LATEST.json`、训练状态和多卡恢复文件采用原子写入，失败清理临时文件。精度记录及 Web 训练元数据、数据集与运行配置同步加固。 |
| 权重与预览 | R46、R47 `adb5ac4d` | 量化与 Forge 产物、Anima 权重、各类 adapter 的 safetensors / Torch 存档及五族预览 latent 改为原子写入。共享实现见 `library/io/cache.py` 和 `library/training/sample_preview_common.py`。 |
| LoRA 掩码与数值 | R40–R41 | 共享时间步掩码漂移后重新绑定，LoKr 掩码跟随激活 dtype，提前返回遵守 `out_dtype`。DoRA 按切片传入打包层偏置，稠密 Linear 分块求合并权重行范数。Chimera 修复窄层初始化对称性和空批次边界。 |
| 插件与 BaseLoRA | R49 `2058f65e` | VeRA 修复掩码广播，LoHa 修复标量门控，GLoRA 修复逐秩门控与 dropout。三者修复权重合并并保存融合时的增量供解融合。BaseLoRA 区分 4D 布局，处理 rank dropout 概率 ≤0 或 ≥1 的边界。 |
| daemon 与 vendor-sync | R49 `2058f65e`、`36309f20` | `scripts/daemon/` 原子发布 pidfile 与 `job.json`，退出前核对 PID 和创建时间，校验任务路径、符号链接、HTTP 消息长度与请求体。后续提交同步了 ComfyUI 训练节点的 daemon `config.py`。 |

探测缓存能否复用时，latent 需传入原图路径、TE 需传入预期文本摘要，才会执行对应的源摘要检查。若旧缓存仅缺少 `source_sha256` 或 `caption_sha256`，默认允许复用，开启 `require_cache_identity` 则重建。

## R50–R62 修复与测试补齐

| 轮次 | 提交 | 主要变更与验证 |
| --- | --- | --- |
| R50 | `2f1dd415` | 文档腐朽治理、路径与状态同步及初始 R36–R49 总账。 |
| R51 | `75f9f9b9` | `fera_fecl_weight > 0` 缺少 `z_base` 生产方时 fail-closed（`9e6c50af`），并同步 README 与结构/配置文档（`9bea4ea9`）。 |
| R52 | `49ba7d94` | LoKr Triton 反向在多组 BF16/FP16 下改用 FP32 计算一次 `grad_x`，修复低精度抵消误差（`200da005`）。 |
| 预检修正 | `3e4853c4`、`df59c2fc` | 对齐 VAE dtype 探测失败回退 FP32 契约测试；隔离 `image_test_service` 测试免受宿主模型与全局配置影响。 |
| R55 | `be860975` | FSDP2 数值任务在 CUDA 宿主上使用 Gloo 时显式绑定 `DeviceMesh`（`06e1bb4a`）。 |
| R56 | `80ad1e8e` | 修复 Batches 13–17 暴露的 3 处回归与 5 处契约漂移：恢复 `history_config_chips._infer_model_family` 的 `None -> "anima"`、`model-family.js` 将 plain-LoRA 固定门限收回 `moss_image`、`scripts/dcw/measure_bias.py` `sys.path` 引导，并同步推理/Qwen/MOSS INT8/Web GPU 仲裁测试。 |
| R57 | `27ee0121` | 补齐 `scripts/dcw/collect_fei_sidecar.py` 与 `train_fusion_head.py` 的 `sys.path` 引导（`c477db40`）；修复 `TrainingSamplePrompts.test.tsx` `/api/config/model-families` mock（`98005e00`）。 |
| R58 | `c3398936` | 修复 Batch 19 暴露的 3 处契约测试漂移：`test_dit_prefix_variants.py` 构造完整 `LLMAdapter` state dict、`test_mem_efficient_sdpa.py` stub `flash_attn_available_for_tensor`、`test_webui_jetfire_m23_wiring.py` 改为严格解析 `model-family-snapshot.generated.js`。 |
| R59 | `89c48f59` | 修复 `library/training/adaptive_runtime/islands.py` 漏检共享 `nn.Parameter` 别名（含未选中消费者），转正 `test_adaptive_precision_aliases.py` 的 3 个 strict `xfail`（`6f36d6ad`）；为 `config_compat.py`、`config_explain.py`、`edit.py`、`merge_to_dit.py` 补齐幂等 `ROOT` `sys.path` 引导并新增 `tests/test_cli_direct_syspath.py`（`d74ce04c`）。 |
| R60 | `b1f5490d` | 为 `library/inference/latent_decode.py` 与 `networks/` 下 11 处裸 `torch.load` 显式补齐 `weights_only=True` 并新增 `tests/test_torch_load_weights_only.py`（`0c9a565c`）；为 `file_group_paths.py:_read_git_head_file`、`library/config/io.py:_git_sha`、`library/training/hashing.py:get_git_revision_hash` 补齐 `timeout=5`（`_read_git_head_file` 同步严格 UTF-8 `stdout` 解码、丢弃非 UTF-8 `stderr` 并收窄异常捕获），为 `resume_{checkpoint,runtime}.py` 5 处 JSON 读取显式补齐 `encoding="utf-8"` 并新增 `tests/test_io_timeout_utf8_hardening.py`（`41d0d327`）。 |
| R61 | `fa39dff7` | 打通 `qwen_image_2_1` `batch` 模式 Edit（1–4 参考图，TE → ref-VAE → DiT → VAE 分阶段隔离与 `(ref_paths, image_size)` 去重，`353fd9b8`）；扩展共享 `library/inference/plain_lora.py` 支持多权重叠加与注册表门控下的 `lora`/`lokr`/`loha`（挂载前全量预检，`cda06bfd`）；为 `moss_image` 接入 FlashAttention-2 `flash_attn_varlen_func`（`head_dim=128`，零 padding 污染，`c32ab1a3`）。 |
| R62 | `4aa66e64` + 宿主机收口 | 统一打开 `moss_image` 的 `flash`/`mixed_nf4`/`lokr`/`loha`、Qwen Edit `lokr`/`loha` 与 3 族多权重推理门禁，支持 MOSS Diffusers 分片目录 `mixed_nf4` 导出（修复无索引目录软链接越界与 Flash 推理精度检查），重生成前端能力快照并同步 `model-family.js` 与 `/next` 构建；真机验收期间同时修复 `convert_mixed_nf4.py` 漏传 `quantize_device` 与 `moss_image/math.py` `_RoPE.__init__` 在 `meta` 设备下仍强制创建 CPU `rope.bands` 两个真 bug。 |

## 已执行的单卡与全仓验证

| 类别 | 结果与范围 |
| --- | --- |
| 静态门禁 | `tasks.py type-check`（`27ee0121`）：`0 errors, 0 warnings, 0 informations`；R59/R60 改动文件定向 `type-check`：`0 errors, 0 warnings, 0 informations`；`tasks.py vendor-sync --check`（`b1f5490d`）：`vendor trees fresh.`；`custom_nodes/` 16 个非 `_vendor` `.py` 文件 `py_compile` 通过。 |
| 前端 `/next` | `web-next-check`（`27ee0121`）：`tsc -b` 0 错误，Vitest `181/181` 文件（`1228/1228` 用例）；`web-next-build` 已发布（R58–R59 未改前端）。 |
| 文档完整性 | `tests/test_documentation_integrity.py`：将在本总账提交时复跑校验。 |
| 单卡 CUDA 与 Triton | Batch 11–18：`CONVROT_RUN_CUDA_TESTS=1`（`83 passed`）、`ANIMA_RUN_BLOCK_SWAP_CUDA_TESTS=1`（`34 passed`）、`ANIMA_RUN_SPLIT_ATTENTION_CUDA=1`（`7 passed`）、`MOSS_FP16_AMP_CUDA=1`（`7 passed`）、`test_jetfire_m23_wiring.py`（`50 passed`）、`ANIMA_HOT_COMPILE_BACKEND=inductor`（`12 passed`）、`test_moss_image_pp_checkpoint.py`（`11 passed`）、`test_moss_image_pp_trainer_checkpoint.py`（`13 passed`）、`test_qwen_nf4_compile_training.py`（`8 passed`）；独立 CUDA 冒烟 7/7 通过（其中 `activation_offload_cuda` 在小型 6 层 MLP 上记录 `slot_allocations=0`，真实 MOSS 计算图上的槽位复用仍待接线后核验）。 |
| 新增单卡补跑（本轮） | `FLOW_STEP_CUDA=1`：`24 passed`；R59 合入：`70 passed`；R60 前置 Batch 19 CUDA 5 份：`85 passed, 2 skipped`；R60 合入：`94 passed`。R61 合入 GPU 0（含真实 `flash_attn 2.8.3` varlen）：`32 passed`。R62 合入与 `/next` 重建：16 份后端回归 `292 passed, 3 skipped`（修复 `test_model_family_variant_selection.py` 旧断言后 `8 passed`），`legacyFamilyParity.test.ts` `46 passed`，`web-next-build` 已发布 `/next`，`vendor-sync --check` 为 fresh。真权重 GPU 0 冒烟（`blender` 常驻 ~`1982–1998 MiB` 仅供功能遥测）：① 42 层 `moss_flash2_real_parity` `PASS`（`peak 10096.9 MB`, `layer0_rel_l2=0.000504`, `out_cos=0.999646`, `xg_cos=0.99188`, `isolation_max_abs=0.0`）；② 真实 MOSS `_Block` `torch`/`flash` × `single`/`packed` 四组编译诊断 `PASS`（全部 `graph_count=1, graph_break_count=0`，单块 Inductor 反向通过）；③ 32 层 `qwen_bf16_full_model_compile` `PASS`（`swap=16`, `16/32` 块编译, `peak 7418.6 MB`, 3 步 `[2.923678, 2.590322, 2.197084]`）；④ 32 层 `qwen_jetfire_full_model_compile` `PASS`（`96` 层替换, `swap=16`, `16/32` 块编译, `peak 7192.9 MB`, 3 步 `[2.878645, 2.665881, 2.09905]`）；⑤ `qwen_edit_lokr_loha_roundtrip` `PASS`（`peak 14568.5 MB`, `lokr`/`loha` 均重载 128 模块）；⑥ `moss_lokr_loha_roundtrip` `PASS`（`peak 10014.2 MB`, `lokr`/`loha` 均 `reload_max_abs=0.0` / 168 模块，`lokr+loha` 双挂载通过）；⑦ `moss_mixed_nf4_e2e` `PASS`（3-shard → `5.084 GiB` / `84` 权重 / `verify_rc=0`, `peak 5492.6 MB`, 3 步 `[1.378805, 1.379301, 1.356463]`）。 |
| Batch 19 全量未扫集 | CPU 模式（`CUDA_VISIBLE_DEVICES=""`）扫完此前未记录的 470 个测试文件：Batch 19A `2675 passed`、19B-00 `1765 passed, 1 skipped, 4 failed`、19B-01 `1848 passed, 1 failed`、19C `758 passed, 3 xfailed`（合计 `7046 passed, 1 skipped, 3 xfailed, 5 failed`）。5 处失败已在 R58 修复并验证 `54 passed`；19C 的 3 处 `xfail` 已在 R59 转为正式通过用例。 |

## 待后续环境验收

以下项仍未在目标环境中验证，不计入已通过范围。

| 环境 | 待验项目 | 观察项 / 阻塞原因 |
| --- | --- | --- |
| 独占 GPU 0（无 `blender` + 锁频） | R52 LoKr FP32 `grad_x` 开销、Jetfire `dY` 复用与 `split_attention` SAC 基准、`eigh_tiered` 与 `eigh` 多种子 400+ 步 A/B、R38 异步检查与 DoRA 分块 ROI | `blender` 常驻占用约 `1998 MiB`，当前未做严格吞吐或显存基准。 |
| 真实 MOSS 接线后（CUDA 多流） | MOSS 激活卸载真实 D2H/H2D、预取、槽位复用与关闭；轮廓损失、低噪声调度与自适应采样、残差旋转 A/B | 独立冒烟在小图上 `slot_allocations=0`；默认训练尚未接入这 5 项及 Anima 适配器 FP32、INT8 输入中心化。 |
| 可选依赖 | `tests/test_training_optimizers.py` 的 3 项 skip | 本机未安装 `prodigy-plus-schedule-free`。 |
| `sm<80`（V100/Turing） | `test_krea2_nf4_dir1.py`、`test_krea2_attention_backend.py`、`test_webui_krea2_fp16_wiring.py`、`test_flash_attn_v100_compile.py` 中 `sm<80` / `flash-attention-v100` 相关 skip | 本机为 `sm_86`，不满足硬件前提。 |
| 双卡 NCCL / 双 V100 | `test_anima_pp_trainer_hot.py`、`test_moss_image_pp_trainer_hot.py`、`test_family_inference_runner_hot.py`、`test_fp16_transaction_cuda.py`、`test_multigpu_reference_hot.py`、`test_multigpu_pinned_*.py` 及 PP 分 rank 保存/续训/`LATEST.json` 一致性 | 宿主机仅 1 张可见 GPU。 |
