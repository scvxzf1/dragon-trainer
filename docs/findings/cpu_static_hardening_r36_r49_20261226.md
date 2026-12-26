# R36–R49 静态与 CPU 治理总账

状态：已按 `36309f20` 核对源码、提交与 CPU 用例（L0）。本轮未运行模块单测或 GPU 回归，表中用例仅标示覆盖范围。

范围从 R36 `33491040` 到 R49 后的 `36309f20`。R36 将谱梯度白化默认后端切换为 `eigh_tiered`，历史测量与长训边界见[白化报告](energy_eq_fast_whitening_20261225.md)。
R38 明确 MOSS 换块须开启 `gradient_checkpointing`，并收紧 flow 权重与 Huber 参数校验。R39 对应普通提交 `0e5900c1`，修复 Conv2d 与 4D Linear 的掩码布局及 DoRA 幅值、偏置和 FP16 边界。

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

## 待 GPU 集中验收

以下均为本轮未运行项。独立模块先做算子对照，训练 A/B 以完成接线并通过相应门禁为前提。

| 环境 | 待验项目 | 观察项 |
| --- | --- | --- |
| CUDA 多流 | MOSS 激活卸载真实 D2H/H2D、预取、槽位复用与关闭 | 事件顺序、梯度一致性、峰值显存及在途拷贝是否完成 |
| CUDA 混合精度 | LoRA 插件掩码、融合与解融合、DoRA 分块、BatchedMuon 对照父类 | FP16/BF16 前反向、梯度与更新误差、别名回退 |
| GA102 训练 A/B | `eigh_tiered` 与 `eigh` 多种子 400+ 步对照 | 画质、loss 漂移、稳定性、步时与峰值显存 |
| GA102 分项 A/B | MOSS 轮廓损失、低噪声调度与自适应采样、残差旋转，Anima 适配器 FP32、INT8 输入中心化 | 各自对照基线，核对采样分布、数值误差或训练质量及开销 |
| 双卡 NCCL | PP 分 rank 保存、中断续训、`LATEST.json` 发布和多卡恢复 | 各 rank 的步数、状态与恢复后更新一致性，故障时能否拒绝不完整存档 |
