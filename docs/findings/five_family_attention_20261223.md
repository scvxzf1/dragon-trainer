# 五模型族 Attention 掩码、打包与 RoPE 复用（2026-12-23）

状态：原 Attention 性能对照部分通过。Z-Image 的 Jetfire `main_blocks` 在修复前两臂均因非有限梯度跳步。W2 修复及五族 K128 功能短训已通过。

> **2026-12-24 补测** · 选层 K128 在五族完成短训，Anima 与 MOSS 另在 `630fb639` 复验。提交、分派和回归见文末「Jetfire K128 与五族 Attention 整合」。

> **2026-12-23 补测** · `409d26d2` 修复 W2 量化后，Z-Image 原 Jetfire 配置完成 5 次有效更新。见文末「Z-Image W2 双向逐行缩放」。原 A/B 步时对应修复前的版本。

## 范围和结论

本轮接续[五族 Eager Triton 对照](eager_triton_fusion_five_families_ga102_20261214.md)，单独测量注意力路径。历史报告的训练步时适用于其原版本和配置。模型族可选后端见[多模型支持表](../multi_model_support.md)。

- **Anima** 的 LLM Adapter 按 Q、KV 各自的掩码选取 token，允许整行空 KV。DiT 交叉注意力仍使用 max-padded 文本。
- **Krea-2** 的 Flash 路径在单体和两个 PP 阶段直接使用二维有效位，共用 Q/K/V 的打包索引。测试输入为 2 × 1024，布尔掩码存储从 2,097,152 B 降至 2,048 B。SDPA 使用原外积掩码，原因见下文。
- **Qwen Image 2.1** 的图像查询保持稠密，KV 按真实位置打包。Edit 中的四个参考图前缀和全长视图可同时复用。文本段使用带前缀偏移的因果 SDPA。
- **Z-Image** 在标准处理器、无掩码且无并行配置时选择稠密 Flash，带掩码调用保留变长核。测试检查实际调用的核以及重算后的 LoRA 梯度。
- **MOSS-Image** 继续逐样本隔离 SDPA。无掩码时直接取文本，在联合块序列复用旋转表，并为需要分段归一化的路径复用样本索引。

[打包实现](../../networks/_flash_packing.py)按 CUDA 张量版本、流、视图形状、步长和偏移管理缓存。掩码原地修改会使旧结果失效。推理模式、无版本计数的张量和 CPU 路径每次重算，独立推理的耗时需另测。

## 设备与方法

2026-12-23，基线 `dev@e7b60dde`，候选 `codex/five-family-attention`。按路径排序拼接本轮变更的 13 个 `library/`、`networks/` 源文件，SHA-256 为 `15b7ee674fe1e677def577c28b1ef318805d9eb786cda4310be9fe9f227b1af6`。基线工作区的训练兼容矩阵有本地改动，探针直接调用下表的模型组件。

- NVIDIA Graphics Device，SM86，20 GiB，`GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，`00000000:04:00.0`。环境快照占用 53 MiB，功耗上限 350 W。ABBA 窗口末采样均为 PCIe Gen3 ×16、1665 MHz、22–27 °C、86–103 W、整卡 435–513 MiB。早期 `dev.log` 整卡占用波动至 2.8 GiB，仅用于生成数值参考。
- Python 3.13.18，驱动 580.196.07，PyTorch 2.12.0+cu130，CUDA 13.0，FlashAttention 2.8.3，Diffusers 0.41.0.dev0，`OMP_NUM_THREADS=2`。
- 按仓库 GPU 实验分级为 L2 单卡组件探针。使用 BF16 合成输入，种子 428，冻结权重，eager，关闭融合与换块。每次计算前向和输入梯度，使用固定上游梯度。每臂每条路径预热 8 次，随后 5 个窗口各 20 次，两端 CUDA 同步，记录平均墙钟毫秒。按 A/B/B/A 独立进程运行，合计 2,400 次计时前反向。每臂合并 10 个窗口取中位。无优化器更新。
- 判据为输出、输入梯度均非零且有限，相对已保存的同输入基线逐张量 `rel_l2 ≤ 0.03`。分母为参考张量 FP32 范数，下限 `1e-8`。显存为预热后重置 PyTorch allocated 峰值减窗口前 allocated，已驻留的输入、掩码和打包缓存排除在增量之外。

## 四轮原始结果

下表 A₁、B₁、B₂、A₂ 为各进程 5 个窗口的中位数，单位 ms。最后两列分别为两臂合并中位数和两臂峰值增量。全部 24 组前向相对 L2 为 0，输入梯度相对 L2 最高 `2.5271e-4`，基线重复测量也达到此值。

| 路径及输入 | A₁ | B₁ | B₂ | A₂ | 中位 ms，A → B | 峰值 MiB，A → B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Anima Adapter，B=2，Q 256 / KV 384，8×64 | 8.1613 | 7.3821 | 6.0753 | 7.0393 | 7.6003 → 6.3613 | 12.266 → 12.266 |
| Krea-2 Flash，B=2，1024，8/2 头，D=64 | 3.4580 | 2.3757 | 2.1524 | 2.6698 | 3.2138 → 2.1589 | 19.724 → 19.908 |
| Krea-2 SDPA，同上，原实现对照 | 1.0421 | 0.7263 | 0.8465 | 0.9260 | 0.9391 → 0.7739 | 23.339 → 23.339 |
| Qwen 图像，B=2，Q 768 / KV 1024，8×64 | 3.2895 | 1.4832 | 1.6068 | 3.5792 | 3.4099 → 1.5718 | 20.473 → 14.640 |
| Z-Image，B=2，768，无掩码，8×64 | 7.0238 | 5.5879 | 5.7472 | 8.8576 | 7.4453 → 5.6676 | 27.650 → 26.188 |
| MOSS，512+544，3 层，宽 256，4 头 | 35.9427 | 36.1835 | 39.7899 | 41.0014 | 36.5335 → 38.4004 | 60.719 → 60.060 |

两个顺序下，Qwen 图像和 Krea-2 Flash 都观察到较短的时间。原实现对照 Krea-2 SDPA 也有 17.6% 的中位差，Anima 的变化落在这一波动量级。Z-Image 的两臂窗口有重叠。MOSS 两轮分别慢 0.67% 和快 2.95%，合并中位数慢 5.11%，峰值增量少 0.659 MiB。上述计时覆盖重复使用同一掩码的热路径，实际训练会在批次间重建掩码。

## MOSS 同进程交替复核

为减少进程间波动，`moss_pair.py` 在同一进程加载基线和候选的 `math.py`，复用相同权重、输入与上游梯度。维度同上，种子 428，每臂预热 8 次，按 AB/BA 交替 10 轮，每窗口 12 次。输出和两份输入梯度的相对 L2 均为 0。启动前 Blender 在后台占用 1,982 MiB，整卡利用率 0%，功耗 16.98 W。各轮末采样为 PCIe Gen3 ×16、1665 MHz、22–23 °C、89–91 W、整卡 2,486 MiB。日志 `moss_interleaved.log`，退出码 0。

| 实现 | 10 个窗口各自的均值，ms | 中位 ms | 峰值增量 MiB |
| --- | --- | ---: | ---: |
| 基线 | 36.7081、39.2971、45.9253、39.8963、43.3019、36.2284、38.3687、36.4358、36.1844、38.2291 | 38.2989 | 61.078 |
| 候选 | 39.5120、35.1353、38.0880、38.1784、42.3422、38.4640、36.2893、39.3235、36.4879、37.4090 | 38.1332 | 59.789 |

候选在 10 轮中有 6 轮耗时较短，中位数下降 0.43%。两种测法的速度方向相反，MOSS 提速仍无法判定。两次实验的峰值分配增量分别下降 0.659 和 1.289 MiB。

## Krea-2 SDPA 否决实验

另一版草稿使用广播键掩码，随后用 `masked_fill` 将无效查询的输出清零。种子 908，每臂预热 5 次，按 AB/BA 交替 6 轮，每窗口 10 次，包含掩码构建。两种形状的输出相对 L2 均为 0，输入梯度最大相对 L2 为 `2.53e-5`。每行按窗口中位数汇总，原始值在 `krea_sdpa.log`。

| BF16 输入 | 外积 → 广播，ms | 峰值增量，MiB |
| --- | ---: | ---: |
| B=2，1024，8/2 头，D=64 | 0.8579 → 1.0798 | 23.126 → 21.130 |
| B=1，4352，48/12 头，D=128 | 23.6608 → 21.6146 | 491.283 → 539.104 |

长序列多分配 47.821 MiB，短序列变慢。最终仅在 Flash 使用紧凑掩码。表中广播实现只存在于中间实验，最终版本运行 `krea_sdpa.py` 时两臂都会取外积。

## 复核入口

工作树内的本地证据目录为 `output/runs/five-family-attention-20261223/`。环境见 `env_snapshot.json`，基线值见 `*_reference.pt`。使用仓库 Python 环境，固定上述设备 UUID 与 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，分别将 `PYTHONPATH` 指向基线或候选源码，运行 `python output/runs/five-family-attention-20261223/probe.py <arm>`。四臂顺序为 `base_ab`、`final_ab`、`final_ba`、`base_ba`，同名 `.log` 保存逐窗口数值，退出码均为 0。

定向回归由仓库环境执行 `python -m pytest -q`。主组 `finalpaths.log` 为 145 通过、1 项限 sm<80 跳过。扩展组首次组合运行超时（124），拆分后 Anima 37 项、Krea-2 和 Qwen CPU 43 项及 CUDA 24 项通过。CPU 组标为 CUDA 专用的 10 项在 CUDA 组执行。推理接线用例补齐 LoRA 加载返回值中的 `missing_keys` 后，接线与加载失败用例共 7 项通过。各组有重叠，按日志分别计数。

单卡小模型覆盖了 Flash 重算、LoRA 梯度、掩码修改、五个交替视图、PP 切分和 MOSS 换块。MOSS 官方源码对照使用本机 `pipeline_moss_image.py`（SHA-256 `1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31`），三项 CPU 差分通过。整模训练见下节。

## 与 Jetfire 合并后的五族整模训练（2026-12-23）

### 对照与计量

[实测] L3 单卡短训。A 为独立检出的 `06aba764`，B 为 `codex/five-family-attention-int8@96175f3e`（父提交 `34b40486`、`06aba764`）。各训练臂启动前核对工作树 HEAD 和训练源码状态。W2 诊断只豁免了测试文件 `tests/test_flash_attn_eager_fusion.py` 的改动。MOSS 在 Jetfire 分组路径复用 RoPE 表与样本索引，Z-Image 在共享输入投影后按掩码选择 Flash 核。两版使用相同的 Jetfire 内核源码。此对照衡量两次提交之间的整体差异。

沿用本页的 SM86、UUID、总线、驱动和 Python 环境，物理显存 20480 MiB，功率上限 350 W。按 UUID 固定设备，`OMP_NUM_THREADS=4`，设备空闲连续采样三次后串行启动。下表各臂初始占用约 2055 MiB，含空闲 Blender 与桌面。有效窗口内的整卡采样为 PCIe Gen3 ×16、1545–1935 MHz、36–53 °C、231.84–351.11 W。

- 复用 12 月 14 日五族 50 步实验的每族 8 张真实图文及各自的 latent、文本缓存，配置源为 `output/tests/l3_eager_triton_50step_20261214/configs/`。A/B 逐项核对配置（忽略输出路径）和数据集配置哈希。除 Qwen 的 896×1184 外，均为 896×1200。每图重复 8 次，seed 42，单卡，累积 1，数据加载 worker 0。Anima 在线执行 LLM Adapter。MOSS 用 NF4 文本缓存，`max_token_length=4096`，batch 2。其余 batch 1。
- `train.py --config_file`，BF16、完整梯度检查点、eager、`dit_triton_fusion=auto`，LoRA rank/alpha 16/16，fused AdamW、恒定学习率，关闭预览和 CMMD。MOSS 用 Torch SDPA 和 5e-5，其他族用 Flash 和 1e-4。Anima、Krea-2 用 sigmoid，其余 uniform。仅 Krea-2 换出 8 块。
- 四族运行 `w8a8_jetfire`、`main_blocks`、`bidirectional_int8`、前向 E8M0、反向 FP32 尺度、关闭随机舍入、开启融合非线性。两版均命中 CUDA，预检均提示 Jetfire 在重叠层优先。Z-Image 的 Jetfire 失败样本详见下节，其性能对照两边同时使用 BF16 底模。
- 每臂独立进程，限时 600 秒，5 次有效更新。首步统计分派后立即还原计数包装。每步日志后同步 CUDA，从第 2 步结束计到第 5 步结束，取三个完整步间隔，排除启动、预热两步与最终保存。出现跳步、非有限 loss、后端不符即中止。每轮取各臂中位数，变化为 `(B/A − 1) × 100%`，负值代表步时缩短。峰值为训练进度累计的 PyTorch allocated / reserved，整卡按约 1 秒间隔采样，含桌面。监控采样和真实峰值可能有差异。

### 步时和峰值显存

[实测] 每族各保留 AB、BA 两轮，合并每臂 6 个步时再取中位数。各臂的训练显存峰值在两次运行中一致。整卡列给出各进程运行期间的采样峰值。

| 模型族 | 秒/步 A → B | 步时变化 | allocated GiB A → B | 差值 MiB | reserved GiB A → B | 整卡 MiB A → B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Anima | 1.345255 → 0.980495 | -27.11% | 3.5127 → 3.5127 | +0.00 | 3.6602 → 3.6602 | 6134 → 6134 |
| Krea-2 | 5.891465 → 5.567540 | -5.50% | 12.2612 → 12.2391 | -22.59 | 12.5156 → 12.4961 | 15254 → 15234 |
| Z-Image BF16 | 2.213495 → 2.123650 | -4.06% | 13.3880 → 13.3880 | -0.01 | 13.6016 → 13.5449 | 16312 → 16254 |
| Qwen Image 2.1 | 1.882175 → 1.836210 | -2.44% | 8.8767 → 8.8451 | -32.41 | 9.1348 → 9.0762 | 11742 → 11680 |
| MOSS-Image | 3.173815 → 3.123610 | -1.58% | 8.6130 → 8.6130 | +0.00 | 9.0371 → 9.0371 | 11638 → 11638 |

[算术推导] Anima、Krea-2 和 Z-Image BF16 的两轮中位步时均缩短。Anima 的基线轮间差约 0.24 秒，收益幅度对窗口敏感。Qwen 和 MOSS 两轮方向相反，提速仍无法判定。Krea-2 和 Qwen 的峰值分配分别减少 22.59 和 32.41 MiB。MOSS 的局部探针节省未体现为整模峰值下降。

| 运行组 | 顺序 | A 第 3–5 步，秒 | B 第 3–5 步，秒 | 中位秒/步 A → B | 步时变化 |
| --- | --- | --- | --- | ---: | ---: |
| `anima` | AB | 1.51741 / 1.46600 / 1.44212 | 0.98081 / 1.05836 / 0.92552 | 1.46600 → 0.98081 | -33.10% |
| `anima_repeat` | BA | 1.24839 / 1.19730 / 1.22265 | 0.97255 / 0.98018 / 1.08082 | 1.22265 → 0.98018 | -19.83% |
| `krea2_raw` | AB | 6.11681 / 5.86543 / 5.98490 | 5.49273 / 5.64235 / 5.88693 | 5.98490 → 5.64235 | -5.72% |
| `krea2_raw_clean` | BA | 5.74444 / 5.62319 / 5.91750 | 5.46073 / 5.47348 / 5.78648 | 5.74444 → 5.47348 | -4.72% |
| `z_image_bf16` | AB | 2.21613 / 2.23552 / 2.20649 | 2.12418 / 2.12797 / 2.11950 | 2.21613 → 2.12418 | -4.15% |
| `z_image_bf16_repeat` | BA | 2.21437 / 2.21153 / 2.21262 | 2.11941 / 2.12745 / 2.12312 | 2.21262 → 2.12312 | -4.04% |
| `qwen_image_2_1` | BA | 1.88153 / 1.88282 / 1.82498 | 1.90014 / 1.94124 / 1.88937 | 1.88153 → 1.90014 | +0.99% |
| `qwen_image_2_1_repeat` | AB | 1.88940 / 1.91715 / 1.84345 | 1.77810 / 1.78305 / 1.73273 | 1.88940 → 1.77810 | -5.89% |
| `moss_image_recheck` | BA | 3.17446 / 3.17291 / 3.17317 | 3.15707 / 3.32706 / 3.21596 | 3.17317 → 3.21596 | +1.35% |
| `moss_image_clean` | AB | 3.17234 / 3.36007 / 3.17970 | 3.07836 / 3.09015 / 3.08516 | 3.17970 → 3.08516 | -2.97% |

两组计时受到干扰，整对剔除并重测。MOSS 首轮 B 有第二个 Python 进程，整卡峰值 18725 MiB，A/B 中位数 3.17800 / 4.21389 秒。Krea-2 的 `_repeat` 在 A 第 5 步结束前约 0.99 秒出现新 Blender 进程，该步用时 6.96343 秒，A/B 中位数 5.75707 / 5.61557 秒。两组的更新及 checkpoint 仍计入执行记录。

### 分派与数值复核

- 首步含梯度重算。B 上 Anima、Krea-2、Qwen 分别调用变长 Flash 12、88、64 次，分别进入 `_masked_packing` 2、2、1 次。MOSS 的两个联合序列长度为 4264、4285，分段调用 84 次，`build_span_sample_ids` 从 84 次降至 1 次。Z-Image BF16 的 68 次分派从 `FLASH_VARLEN` 切至 `FLASH`。
- [实测] 上述 10 对、20 个进程各完成 5 次有效更新，均正常退出，跳步 0。各对首步 loss 相同。逐张量核对 checkpoint 的键、shape、dtype、有限性和每个 LoRA up 矩阵至少含一个非零元素。Anima 按配置识别旧格式缺省族。下表将全部 `lora_up.weight` 拼接后以 FP64 累计，误差为 `‖Y−X‖₂ / ‖X‖₂`。跨版取 X=A、Y=B，同版取 X=第一轮、Y=第二轮。逐步 loss 差按同一轮、同一步配对。

| 模型族 | 每份非零 up 数 | 最大绝对 loss 差 | A/B 相对 L2 第一轮 / 第二轮 | 同版相对 L2 A/A / B/B |
| --- | ---: | ---: | ---: | ---: |
| Anima | 280 | 0.0001687 | 0.6718 / 0.4226 | 0.5414 / 0.5439 |
| Krea-2 | 196 | 0.0000886 | 0.3720 / 0.3268 | 0.3700 / 0.3447 |
| Z-Image BF16 | 136 | 0.0001759 | 0.3902 / 0.4214 | 0.4054 / 0.4487 |
| Qwen Image 2.1 | 128 | 0.0009350 | 0.2502 / 0.2510 | 0.2802 / 0.2597 |
| MOSS-Image | 168 | 0.0006091 | 0.7946 / 0.7877 | 0.7585 / 0.8222 |

[无法判定] 同一版本重复也出现明显的权重差异。训练未强制确定性反向，未记录逐步样本 ID、噪声、时间步与 SDPA 实际内核。短训支持判断更新是否成功及观测步时，训练等价性、长期收敛及出图质量仍待验证。

### Z-Image Jetfire 首步失败与 W2 对照

[实测] 原始 `main_blocks` 配置在 A、B 均失败。首个批次各尝试 2 次，非有限梯度使优化器跳过更新并丢弃窗口，观测器在第一个丢弃窗口停止，退出码 1。两版均为 0/5 次有效更新。重试后日志的 loss 同为 0.3266599476，均调用共享投影 240 次，A 用变长核、B 用稠密核，各 136 次。两臂在失败前均分配约 8.312 GiB，此值仅描述失败现场。

在 B 的独立进程对首批反向挂钩。两个早期探针 `trace1`、`trace_bfback` 在残差 RMSNorm 分支分别达到 2.42e16、2.91e16 时触发诊断阈值，张量元素仍有限。改为仅在非有限时停止后，以下四组均在第 31 次残差归一化反向后首次于 Jetfire 预量化线性层的输入梯度捕获 Inf，退出码 1。表中的传入峰值是该线性层收到的输出梯度绝对最大值。

| 探针 | 相对原配置的改动 | 传入峰值 | 输入梯度 Inf 数 |
| --- | --- | ---: | ---: |
| `trace_main` | 原配置 | 6.414e37 | 202 |
| `trace_unfused` | 关闭 Jetfire 融合非线性 | 4.486e37 | 41 |
| `trace_mlp` | 仅量化 MLP，90 个投影、0 个量化 LoRA 基座 | 2.908e37 | 17 |
| `trace_bfback_finite` | INT8 前向、BF16 反向 | 4.951e37 | 348 |

`trace_densefp` 使用 BF16 底模，完整反向结束，退出码 0。仅量化 MLP 即可复现，且使用 BF16 反向仍然溢出。首个 Inf 的位置不足以判定根因。

`trace_rows_main` 在独立进程中记录首次反向前的 loss 为 0.4360878766，上述失败臂的 0.3266599476 来自重试后的窗口日志。逐层观察 4288 个 token。30 个主干 MLP 中，第 11–29 层（从 0 计）均出现 SwiGLU 量化码整行全零，各层数量与 W2 输出 RMS 为零的行数相同，按层累加共 342 行。第 28 层有 28 行，归一化逆均方根最大 316.23。30 个注意力输出均无全零行。此次探针在反向捕获 118 个 Inf 后退出，退出码 1。`trace_rows_bfw2` 在打包时只排除 30 个 `layers.*.feed_forward.w2`，保留其 BF16 权重和浮点输入，其他主干投影维持 Jetfire。MLP 零行总数降至 0，最小 RMS 为 0.04688，反向正常完成，退出码 0。该对照同时改变了 W2 的权重和输入量化，二者的独立影响仍需验证。

[实测] 用同一临时排除规则在 A 和 B 各跑 5 步，退出码均为 0，跳步 0。两臂均有 120 个量化 LoRA 基座、60 个普通量化投影，首步分别命中 68 次变长、稠密 Flash。两臂初始整卡占用 3999 MiB，计时内 PCIe Gen3 ×16、1605–1710 MHz、40–44 °C、331.84–347.88 W，allocated 峰值均约 9.547 GiB。A 的三个步时为 1.80394、1.79446、1.81258 秒，B 为 1.75468、1.76120、1.74898 秒。每份 checkpoint 的 408 个张量均有限，136 个 up 均非零。该混合精度对照仅由本地诊断脚本启用，原始 Jetfire 配置仍判失败。

### 回归、证据与复现

[实测] CPU 定向组分别为 109 通过、91 通过且 9 跳过。Vendor 一致性检查通过。合并后的 CUDA 组首轮 26 通过，1 项 Z-Image 的 `off` 对 `auto` 比较相对 L2 为 0.03135，超过 0.03。用 0–31 号种子分别固定输入与权重，种子 3、9 的 LoRA down 梯度在两种 Flash 路径上均超差，分别为 0.03357 和 0.04683。跨融合测试沿用 Z-Image 夹具种子 319，保留 0.03 阈值。对 3、9 新增同一融合模式下稠密核与全有效掩码变长核的逐项比较。真实调用和重算均命中预期核，输出、输入梯度、LoRA 梯度逐项相等。最终 CUDA 组 29 项通过。两个种子的跨融合差异仍存在。

证据根为集成工作树内的 `output/runs/attn-int8-full-20261223/`。环境和输入见 `env_snapshot.json`、`assets.json`、`inputs_v2.log`。运行组在族名后插入 `_A` 或 `_B` 即为目录名。各臂的 `run.json` 记录工作树、命令、时间与退出码，`case.toml`、`dataset.toml`、`train.log`、`updates.jsonl`、`gpu.jsonl` 和 `dispatch.json` 包含配置与逐步读数。原始失败臂为 `z_image_A` 和 `z_image_B`。追踪见各探针的 `trace.jsonl`、`residual.jsonl`、`rows.jsonl`。汇总及 checkpoint SHA-256 见 `full_summary.json` 和 `bfw2_summary.json`。

复现实验时将本地脚本复制到新的 `output/runs/<name>/`，用对应提交的干净检出和同一 Python 环境，按实际检出位置设置脚本中的 `baseline` 与 `merged`。由 `paired.py` 的 `run_arm(family, arm, suffix)` 按表中顺序生成配置并调用 `observed_train.py`。Z-Image BF16 使用 `bf16.py` 的同名函数，W2 对照使用 `w2_pair.py`。单批反向用 `python target.py trace_main trace_unfused trace_mlp trace_bfback_finite trace_densefp`，逐行诊断用 `python audit_rows.py trace_rows_main trace_rows_bfw2`。

CPU 汇总脚本 `python final_audit.py` 读取全部 12 对标准训练目录，包含被剔除的 MOSS 首轮和 Krea-2 的 `_repeat`。在证据副本中运行该脚本会重建 `full_summary.json`。仅复跑表中 10 对时，逐组调用 `final_audit.compare(family, suffix)`，例如 `compare("moss_image", "_clean")`。W2 诊断用 `compare("z_image", "_bfw2_diagnostic")`。回归记录在 `fusion_cpu.log`、`auto_merge_cpu.log`、`vendor_check.log`、`cuda_integrated.log`、`zmatrix.log` 和 `cuda_recheck.log`。

本轮 24 个成功的标准训练进程共 120 次有效更新，其中两对共 20 次因干扰移出性能统计。另有 W2 诊断 10 次有效更新、原始 Jetfire 失败 2 臂、单批诊断 9 次。37 个进程累计墙钟约 68.8 分钟，含装载和保存，未计排队及单测，运行目录约 1.3 GiB。以上数据只覆盖指定的单卡版本、缓存和短窗口。多卡、SM70 与后续 Jetfire 内核版本留待独立验收。

## Z-Image W2 双向逐行缩放（2026-12-23）

状态：L3 单卡整模短训通过。基线为 `c941b334`，修复为 `codex/five-family-attention-int8@409d26d2`。原失败配置的量化范围、权重精度和训练参数均沿用，30 个主干 W2 均保留 W8A8。各次训练在提交前执行，已逐份核对运行时保存的 `library.patch` 和 `jetfire_rowwise.py` 与提交源码一致。

### 首批定位

[实测] `trace_original` 的 30 层各有 4288 个 token，19 层的 SwiGLU 量化码出现整行全零，按层累加 342 行。这些行在量化前的绝对峰值范围为 0.046875–66，全部行的最大峰值达 481280。W2 输出也有 342 行全零，后续 RMSNorm 的逆均方根最高为 316.23。本次反向首次捕获到非有限值时，MLP 投影的输入梯度含 224 个 Inf，探针退出码 1。

[代码事实] 32×32 分块共享尺度，较大行可以把同块小行的全部元素舍入为零。[W2 逐行缩放](../../library/quantization/jetfire_rowwise.py)在打包前按 token 峰值选取二的幂次尺度，线性投影后恢复幅度。融合路径先缩放 SwiGLU 的 up 分支，并限制预除法幅度。双向 INT8 反向按收到的梯度重新计算逐行尺度。块交换的反向从当前槽位重新获取权重。

[实测] 仅前向缩放的 `trace_grad` 和双向缩放的 `trace_bidir` 均消除了量化码和 W2 输出全零行。最小输出 RMS 为 0.06642，最大逆均方根为 15.04。两次均有 88 行上游梯度已全零。另计上游非零而 W2 输入梯度全零的行数，分别为 29 和 0。双向探针挂接 2304 个反向节点，完整反向通过有限值检查。探针在首批反向后主动退出，计 0 次更新。

### 真实训练与复核

[实测] 沿用本页 SM86、UUID、软件版本及合并后五族训练的计时方法。8 张图及 Z-Image 专属缓存，896×1200，seed 42，batch 1，BF16 eager、完整梯度检查点、Flash、LoRA 16/16、AdamW、学习率 1e-4。原配置为 `main_blocks`、双向 INT8、E8M0 前向与 FP32 反向尺度，融合非线性开启，随机舍入关闭，换块 0。与原失败臂 `z_image_B` 逐项比对，除运行路径外配置相同。首步均命中 68 次稠密 Flash。原配置有 120 个量化 LoRA 基座和 90 个普通量化投影。

每组一次独立进程，限时 600 秒。通过条件为训练进程退出码 0、连续提交 5 次更新、零跳步、loss 和保存的权重均有限、全部 LoRA up 权重非零。四组均通过。下表按运行目录 `z_image_B_` 后缀索引，步时单位为秒，峰值取训练进度的 PyTorch allocated / reserved。

| 目录后缀 | 相对原配置的改动 | 第 3–5 步 | 中位数 | 峰值 GiB | checkpoint SHA-256 前 12 位 |
| --- | --- | --- | ---: | ---: | --- |
| `fused` | 原配置 | 1.63158 / 1.63808 / 1.61383 | 1.63158 | 8.532 / 8.627 | `8a881bb34f8f` |
| `unfused` | 关闭 Jetfire 融合非线性 | 1.59744 / 1.59950 / 1.59661 | 1.59744 | 8.449 / 8.686 | `b8d93ec57598` |
| `swap_clean` | 换出 3 块，传输配置 BF16 | 1.63065 / 1.62924 / 1.62862 | 1.62924 | 8.015 / 8.117 | `a617df281b48` |
| `mlp_bfback` | 仅 MLP，BF16 反向 | 2.00337 / 2.00616 / 1.98878 | 2.00337 | 10.172 / 10.363 | `1223a39bf2b4` |

四组启动前整卡占用 2011–2053 MiB，含桌面和空闲 Blender。窗口内采样为 PCIe Gen3 ×16、1590–1920 MHz、40–55 °C、335.05–349.29 W。首次 `swap` 遇到另一进程占用 9.49 GiB，申请 84 MiB 时 OOM，退出码 1，0 次更新。`swap_retry` 完成 5 次更新，但计时期间另有 Python 进程占用 4832–6884 MiB，中位 2.72648 秒，移出性能统计。表中采用同配置再次实测的 `swap_clean`。

五个成功进程共 25 次有效更新，保存的每份 checkpoint 均有 408 个有限张量、136 个非零 `lora_up.weight`，元数据 `ss_steps=5`。4 次单批探针与 6 次训练进程合计约 399 秒，含装载与保存，另计排队与单测，证据约 161 MiB。单次短窗口仅用于功能验收。多种子长训质量、K128 及修复前后同配置的速度变化仍待验证。

### 证据与复现

证据根为 `output/runs/z-image-jetfire-w2-20261223/`。设备见 `env_snapshot.json`，逐行记录见各探针的 `rows.jsonl`、`grads.jsonl` 与失败样本的 `trace.jsonl`。各训练目录保存 `case.toml`、`dataset.toml`、`run.json`、`updates.jsonl`、`progress.jsonl`、`gpu.jsonl`、`dispatch.json`、`train.log` 和 `model/probe.safetensors`。CPU 复核脚本 `audit.py` 汇总至 `audit_complete.json`。

复跑时从修复提交检出，使用相同权重和缓存。将所需训练目录内两份 TOML 复制到新目录，更新 `dataset_config`、`output_dir`、`logging_dir` 和 `progress_jsonl` 后执行 `python train.py --config_file <新目录>/case.toml`。采集逐步提交状态与首步分派时使用证据根内的 `observed_train.py` 代替命令中的 `train.py`，该脚本在同一进程调用训练入口。

CPU 定向测试共 184 项通过，日志为 `tiny_cpu.log`、`rest_cpu.log` 和 `floor_cpu.log`。CUDA 组 18 项通过，覆盖 W2 普通 LoRA、混合尺度、极端门控、钩子、随机舍入、预量化载体及换块，见 `cuda_checks.py`、`test_w2_cuda.py` 和 `cuda.log`。`python tasks.py vendor-sync --check` 通过。

## Jetfire K128 与五族 Attention 整合（2026-12-23 至 24 日）

状态：SM86 五族 L3 功能短训通过。10 个训练进程均退出 0，每组尝试 5 步、有效 5 步、跳过 0 步。选层 K128 共 45 次有效更新，Z-Image 默认 K32 对照另有 5 次。累计训练进程墙钟 1291.09 秒（含装载和保存，另计等卡和单测），证据约 405 MiB。

### 版本和测量范围

- [代码事实] `codex/five-family-attention-int8` 的 `b775c6f6` 合入 `5df97ac6`。Z-Image 的 [W2 融合前向](../../library/models/z_image/eager_fusion.py) 在逐行缩放后按各层选定的格式量化，投影后恢复幅度。`9b5c807a` 修复 `base_compute="jetfire"` 别名在直接调用训练引导时遗漏元数据的问题。`630fb639` 继续合入 `725fcd01`、`e00c1b45`，加入冻结门控的分支释放及 Anima 常驻 K32 Down 免重算。表中按每次运行的 `run.json` 标明版本。
- [实测] 沿用本页 SM86（20 GiB，`GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，`00000000:04:00.0`，350 W）、驱动 580.196.07、Python 3.13.18、PyTorch 2.12.0+cu130、CUDA 13.0、FlashAttention 2.8.3 和 Diffusers 0.41.0.dev0。`OMP_NUM_THREADS=4`，`MAX_JOBS=2`，离线加载。按 UUID 绑定，启动前连续 3 次检查空闲。首批整卡占用 3997–4013 MiB，补测 53 MiB。第 2–5 步窗口内采样为 PCIe Gen3 ×16、1575–1935 MHz、34–53 °C、250.59–349.61 W。`z_image_fused` 窗口内另有 Python 进程，整次运行整卡占用最高达 20048 MiB。下表显存按训练进程的 PyTorch allocated / reserved 峰值记录。
- 每族复用上文 8 张图文和对应缓存，seed 42，Qwen 896×1184，其余 896×1200。MOSS 使用 batch 2、torch SDPA、NF4 文本缓存和学习率 5e-5，其余使用 batch 1、Flash 和学习率 1e-4。均为 AdamW、LoRA 16/16、BF16 eager、全层梯度检查点、原生 CUDA Jetfire、`main_blocks`、双向 INT8、前向 E8M0、反向 FP32 尺度、关闭随机舍入。除 `z_image_unfused` 外均启用融合非线性，换块使用 BF16 传输。按配置和数据集逐项对照各自参考臂，差异限于运行路径及表中由环境变量选择的层。
- 每进程限时 500 秒。通过条件包括完整提交、零跳步、有限 loss 和 checkpoint、LoRA up 非零、K128 层清单与实际分派匹配。表中调用数为首步选中下投影的前向次数，含检查点重算和序列切片。

| 运行目录 | 提交 | K128 块号 | 换块 | K128 调用 | 非零 LoRA up | 峰值 GiB | 墙钟秒 | SHA-256 前 12 位 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `anima_fused` | 9b5c807a | 0,3 | 0 | 4 | 280 | 3.513 / 3.660 | 106.01 | `8ab5e2c848ba` |
| `anima_fused_post` | 630fb639 | 0,3 | 0 | 4 | 280 | 3.486 / 3.621 | 41.54 | `83287e030343` |
| `krea2_raw_swap` | 9b5c807a | 0,3 | 8 | 48 | 196 | 12.239 / 12.496 | 288.55 | `647e87c64041` |
| `moss_image_fused` | 9b5c807a | 0,3 | 0 | 4 | 168 | 8.613 / 9.037 | 132.03 | `9c1a2b5af639` |
| `moss_image_fused_post` | 630fb639 | 0,3 | 0 | 4 | 168 | 8.564 / 9.037 | 138.54 | `d768ec50d61d` |
| `qwen_image_2_1_fused` | 9b5c807a | 0,3 | 0 | 4 | 128 | 8.845 / 9.076 | 174.58 | `ea111f663e9e` |
| `z_image_default` | 9b5c807a | 默认 K32 | 0 | 0 | 136 | 8.532 / 8.686 | 104.86 | `8c17fd7cb272` |
| `z_image_fused` | 9b5c807a | 0,3,29 | 0 | 6 | 136 | 8.532 / 8.686 | 102.98 | `9d13d0409be1` |
| `z_image_swap` | 9b5c807a | 0,3,29 | 3 | 6 | 136 | 8.015 / 8.176 | 110.47 | `baff0fee7fec` |
| `z_image_unfused` | 9b5c807a | 0,3,29 | 0 | 6 | 136 | 8.449 / 8.686 | 91.53 | `bbcc049a6900` |

### 分派与保存结果

- [实测] Z-Image 四组首步均调用 68 次稠密 Flash、60 次 W2 前向、30 次 W2 反向。选中第 0、3、29 层后，前向按 K128 / K32 分别命中 6 / 54 次，反向按权重格式分别命中 3 / 27 次。四组 W2 输出全零行和非零 dY 对应的全零 dX 行均为 0。三组开启融合的运行另检查了激活编码，整行全零数均为 0。融合关闭时只采集 W2 输出与梯度。[定向测试](../../tests/test_jetfire_k128.py) 用同一行内跨 K32 区间的大小值及相邻小行验证 K128 生效、逐行保护和反向 dY 独立 K32 分块。
- [实测] 其余四族首步均核对了预量化激活每四个相邻 K32 尺度相等、权重格式为 K128。Krea-2 的切片调用共 48 次。Anima 补测的 28 层 Up 共执行 56 次，第 0、3 层 K128 Down 各执行两次，其余 26 层 K32 Down 各执行一次。Anima 和 MOSS 分别记录到 142 和 168 次冻结门控。MOSS 的联合块首步按两个样本区间执行了 84 次打包注意力。
- [实测] 10 份 `model/probe.safetensors` 共 5292 个张量，全部有限，键名、形状和 dtype 与对应参考文件相符，1764 个 `lora_up.weight` 全部非零。逐份核对 `ss_steps=5`、`ss_base_compute=w8a8_jetfire`、`ss_jetfire_backend=cuda`。选层时 `ss_jetfire_k128_projections` 精确记录排序后的路径，默认组省略该字段。
- [实测] 比较两次 Anima 和两次 MOSS 的同配置运行，各自首步 loss 相同，五步内最大绝对差分别为 0.00009662 和 0.00069535。各自 checkpoint 中逐位相同的张量为 280/840 和 168/504，均为 alpha。整模短训采用常规训练设置，缺少确定性配对和预设误差阈值。跨提交数值等价、稳定吞吐收益、多卡和长训质量仍待验证。K128 默认关闭，SM86 性能历史见 [Jetfire 实测 §15](jetfire_wave12_ga102_20261212.md)。

### 回归与复现入口

- [实测] 首批别名回归首次失败 1 项（`test_initial.log`），修复后 CPU 两组分别通过 341、76 项（`cpu_jetfire.log`、`k128_cpu.log`）。原生组合测试首次超时（200 秒，退出 124），拆分后通过 32、88 项，SM86 离线编译通过 18 项，强制 Triton 通过 20 项。详见 `native_k128.log`、`native_reg.log`、`sm86_offline.log` 和 `triton.log`。各组覆盖有重叠。
- [实测] 第二次合并后 CUDA 门控与重算组通过 17 项。CPU 首轮 60 秒超时（退出 124），拆分后模型组通过 66 项。CPU 和 CUDA 全图组各有 1 项首次捕获失败，源分支 `e00c1b45` 单独复现。Dynamo 在 checkpoint 中拒绝首次写入模块全局缓存，见 `cold_upstream.log`、`cpu_graph_diagnose.log`、`cuda_post_mix.log`。`b84b6fd4` 将 [LoRA 懒加载缓存](../../networks/lora_modules/base.py) 的写入限定在 eager，编译时直接使用局部引用。该提交用 L1/L2 定向回归验收，表中 L3 运行在这次修复前完成。
- [实测] 修复后 CPU 冷启动单项、全图与真实块组 37 项、接线组 205 项、适配器与融合组 206 项通过。原生 CUDA Inductor 2 项、混合重算等 11 项、Qwen Edit / Krea-2 / LoRA 组 30 项和原组合复测 41 项通过。`DRAGON_JETFIRE_DISABLE_CUDA_EXT=1` 的 K128 与编译回退通过 22 项。[两层 Anima 测试](../../tests/test_jetfire_fused_nonlinear_cuda.py) 在 batch 2、dropout 0.15、固定数学 SDPA 下逐层核对 K128/K32 重算次数，相对相同量化格式的完整重算，输出、输入梯度、LoRA 梯度和 CUDA RNG 状态逐位相同。各通过组及 `python tasks.py vendor-sync --check` 均退出 0，见 `cold_fix.log`、`cpu_graph_fix.log`、`cpu_wiring_final.log`、`cpu_adapter_final.log`、`cuda_graph_fix.log`、`cuda_mixed_down.log`、`cuda_family_final.log`、`cuda_mix_final.log`、`fallback_post.log` 与 `vendor_final.log`。

本地证据根为 `output/runs/jetfire-k128-integration-20261223/`。计划和快照见 `plan.txt`、`plan_post.txt`、`env_snapshot.json`、`env_snapshot_post.json`。首份快照采于合并期间，实际提交和启动命令以每组 `run.json` 为准。复跑时在对应检出中复制 `case.toml` 和 `dataset.toml` 至新目录，更新 `dataset_config`、`output_dir`、`logging_dir` 和 `progress_jsonl`，按表设置 `DRAGON_JETFIRE_K128_BLOCKS`（默认组取消该变量），执行 `python train.py --config_file <新目录>/case.toml`。

采集首步分派时，Z-Image、其余四族、两组补测分别用 `observed_train.py`、`observed_others.py`、`observed_post.py` 调用同一入口。各组保留 `train.log`、`updates.jsonl`、`progress.jsonl`、`gpu.jsonl`、`dispatch.json` 和 `summary.json`。首批 8 组汇总见 `audit_complete.json`，全部 10 组复核见 `post_audit.py`、`audit_post.json` 和 `compare_post.json`。

### 2026-12-24 · dev 合并候选复验

[代码事实] 候选以本地 `dev` 的 `78800fa3` 为第一父提交，合入包含冷启动修复 `b84b6fd4` 和 Jetfire `e00c1b45` 的 `9a2ebcfb`。与 GPU 实测提交 `9a2ebcfb` 比较，候选差异仅涉及 `web/` 和 `docs/`。

[实测] 在同一张 SM86（UUID 末段 `f2dc0b8e`）上用 `train.py` 复验五族完整权重。沿用各自参考组的数据集和缓存，使用 BF16 eager、原生 CUDA 双向 INT8、`main_blocks`、融合非线性、K32 dY 的 FP32 缩放，关闭随机舍入。每族 5 步，5 个训练进程均退出 0。25 次更新全部提交，跳步为 0，loss 全部有限。下表的 K128 次数统计首步前向调用，含重算和切片。

| 模型族 | K128 层 | 交换层数 | K128 次数 | 非零 LoRA up | 峰值 allocated / reserved (GiB) | 进程墙钟 (s) | 权重 SHA-256 前 12 位 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Anima | 0,3 | 0 | 4 | 280/280 | 3.486 / 3.621 | 61.75 | `2dd948d1f400` |
| Krea-2 | 0,3 | 8 | 48 | 196/196 | 12.239 / 12.496 | 292.63 | `4647497ed5ad` |
| MOSS-Image | 0,3 | 0 | 4 | 168/168 | 8.564 / 9.037 | 63.05 | `825d984c31e4` |
| Qwen Image 2.1 | 0,3 | 0 | 4 | 128/128 | 8.813 / 9.037 | 133.45 | `80345a6346af` |
| Z-Image | 0,3,29 | 0 | 6 | 136/136 | 8.532 / 8.686 | 49.59 | `ac8d33400c47` |

[实测] 五个训练进程合计 600.47 秒，含加载和保存。逐份检查保存的 K128 投影路径，2724 个张量均有限，键名、形状和 dtype 与对应参考文件一致。908 个 LoRA up 权重张量均有非零值。首步 Anima 的 26 个 K32 Down 各执行一次，两层 K128 Down 各执行两次。Z-Image 的 60 次 W2 前向中，K128 / K32 各 6 / 54 次，反向按权重格式各 3 / 27 次。全零激活编码行、全零输出行、非零 dY 对应全零 dX 行均为 0。

[实测] 首次汇总时 `quick.py` 对 Z-Image 额外要求通用投影计数，退出 1。`resume.py` 按 W2 专用计数复核同一份日志和权重，`audit.py` 再次核对五族，均退出 0。CUDA 定向用例通过 42 项，候选 CPU 接线、编译图、WebUI 后端与预检各通过 205、37、40 项。前端初测失败 5 项，更新五族联动和 Qwen 预设断言、修正 V2 帮助并重新生成摘要后，9 个文件 159 项全部通过。类型检查、生产构建、299 项摘要一致性和 `vendor-sync --check` 均退出 0。

本轮证据保存在 `codex/five-family-attention-int8` 工作树的 `output/runs/jetfire-dev-ready-20261224-z0X2mwIn/`。复现方式同上，Z-Image 使用 `observed_train.py`，其余四族使用 `observed_post.py`。各组 `run.json` 记录命令、版本和退出码，汇总见 `audit.json` 与 `audit.log`，测试见 `gpu_initial.log`、`candidate_cpu.log`、`graph_cpu.log`、`web_py_final.log` 和 `web_final.log`。本轮覆盖单卡短训功能，K128 的稳态吞吐和长训质量仍待对照。

### 2026-12-24 · 合入 dev 后的 WebUI 端到端复验

[实测] 本地 `dev` 从 `78800fa3` 快进至 `b5fc3a15`。主工作树的 4 处本地修改在合并前后 SHA-256 一致，指纹见 `local-before.sha256`。`python tasks.py web-next-build` 发布新页面。为隔离训练历史和队列，在同一提交的干净工作树启动独立的 aiohttp 实例，使用相同的前端入口与工作台资源。Chromium 159 逐族从 BF16 切换到 Jetfire，检查融合开关自动开启及手动切换，确认五份配置保存、回读及 HTTP 预检成功。每份预检均有一条融合优先级提示。

[实测] L3，SM86 单卡（UUID 末段 `f2dc0b8e`，20 GiB，PyTorch 2.12.0+cu130）。测试服务设置 `DRAGON_JETFIRE_K128_BLOCKS=0,3,29`，从 `/next/training` 启动 Z-Image 普通 LoRA，rank 16、BF16 eager、Flash、双向 INT8、`main_blocks`、FP32 反向缩放、关闭随机舍入。一次启动请求完成单图 896×1200（4200 tokens）缩放、VAE 与文本缓存、运行配置复检、自动启动 `train.py`、两步训练及权重保存。预处理 61.12 秒，训练 102.33 秒，均退出 0。总耗时 163.56 秒，峰值分配 8.532 GiB。首步和次步 loss 分别为 0.355796 和 0.280564，WebSocket、监控接口与历史记录的末步平均 loss 均为 0.318180。

[实测] 启动日志记录 3 个 K128 W2 投影、`fused_producers=90` 和 `backend=cuda`。保存的 `k128_z_image.safetensors`（SHA-256 前 12 位 `192a810c94fb`）含 408 个有限张量，136 个 LoRA up 张量均有非零值。`ss_jetfire_k128_projections` 精确覆盖第 0、3、29 层。合并后的主工作树通过热启动权重检查及带 `network_weights` 的预检（HTTP 200）。用 `train.py` 读取同一份权重并以 `dim_from_weights=true` 训练一步，全部键匹配，91.80 秒后退出 0，loss 为 0.355738。新权重的 408 个张量均有限，136/136 个 LoRA up 张量发生变化，三层选层元数据一致。

[实测] 浏览器探针先后修正了跨页字段定位和空响应字段的日志处理。`start_z.cjs` 在收到 HTTP 200 后误要求弹窗关闭，退出 1。成功状态会显示「查看当前监控」链接，见 [TrainingLaunchDialog](../../web/frontend-next/src/features/training-config/TrainingLaunchDialog.tsx)。保留原任务，通过独立浏览器检查监控和历史页，并逐项比对结构化进度、WebSocket 与保存结果，均退出 0。另测外置输出目录时，隔离服务对项目外的同一份权重执行热启动检查，返回 HTTP 400「路径超出允许范围」。[热启动入口](../../web/services/training/launch_support.py) 与 [network_weights 预检](../../web/services/config/preflight_compat.py) 都只传项目根，这两处在本次合并前后代码相同。主仓使用项目内的 `output/runs`。

证据根为主工作树的 `output/runs/jetfire-dev-e2e-20261224-66zUKSr2/`。环境和配置见 `env_snapshot.json`、`runs/k128_z_image-20261224-122352/config.runtime.toml`。浏览器与训练记录见 `ui_flow_z_image_patch.json`、`browser_all.log`、`start_z_started.json`、`obs_start_z_ws.jsonl`、`history/20261224-122453-training-imported-k128_z_image/progress.jsonl` 和 `audit.json`。热启动见 `detail_continue.json`、`reload/inspect.json`、`reload/preflight.json`、`reload/train.log` 和 `reload/audit.json`。本轮用 Z-Image 验证浏览器到权重的完整流程，其他四族的整模实测见上一节。
