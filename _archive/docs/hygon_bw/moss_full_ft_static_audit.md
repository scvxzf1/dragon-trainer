# 海光 BW 单卡 MOSS-Image 全量微调静态审计

状态：已归档（由 [moss_full_ft_validation.md](../../../docs/hygon_bw/moss_full_ft_validation.md) 吸收取代）。原记录：2026-12-31，源码 `8925b1de`，L0 静态审计和 L1 CPU 探针通过。下文保留 gfx936、64 GiB、DTK 26.04 原生 BF16 的初始方案。

> 后续 [BW 真卡实测](../../../docs/hygon_bw/moss_full_ft_validation.md)（`b9b234da`）完成 25 步训练与冷启推理。默认选 `A8`（`safe`，吞吐最高 `0.580 img/s`），追求最快微步选 `A7`（`muon-fast`，`975.8 ms`）。全量微调续训仍待验证。

**建议先跑稠密 BF16 DiT、FP32 主权重、分解二阶矩、全层非重入检查点，单样本，关闭量化和可选融合。** 最大风险是沿用冻结基座的打包逻辑、BF16 写回吞掉小更新，以及优化器首步耗尽显存。`docs/hygon_bw/moss_validation.md:41-45` 的 252 个 LoRA 和 11.8 GiB 峰值仅适用于冻结基座。

本文的 `M/`、`O/`、`Q/` 分别指 `library/models/moss_image/`、`library/ops/`、`library/quantization/`。行号对应上述版本。外部本地资产另标来源。

## 1. CPU 复现与证据

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  timeout 60 .venv/bin/python bench/hygon_bw/probe_moss_full_ft_cpu.py
```

本轮退出码 0，墙钟 14.56 秒。`bench/hygon_bw/probe_moss_full_ft_cpu.py:21-78,81-115,118-188` 固定种子 936，使用 3 层、宽 64、FFN 128、2 头、文本宽 64、频率宽 32、16 通道。两步分别跑 B=1 和 B=2（有效文本长 7、4），复用 FP32 噪声、插值和速度目标。每步清空梯度、检查所有参数、记录 Q 投影调用次数并执行 SGD。各策略从相同初值独立运行，按名称对齐后比较拼接梯度，要求同精度逐元素相等。

```text
device=cpu torch=2.12.0+cu130 seed=936 fusion=off
meta 42L tensors=462 params=5082308608 text_embedder=239154688 without_text=4843153920 bf16_GiB=9.467
layers[-1].q_norm.weight -> layers.41.q_norm.weight shape=(128,) requires_grad=True
layers[-1].k_norm.weight -> layers.41.k_norm.weight shape=(128,) requires_grad=True
torch.bfloat16 freeze_text_embedder=False ckpt=full step=1 loss=2.2937791 q_calls=[2, 2, 2] grads=72 frozen=0 zero=[]
torch.bfloat16 freeze_text_embedder=False ckpt=full step=1 SGD_changed_tensors=48/72 joint_qk_norm_changed=0/6
torch.bfloat16 freeze_text_embedder=False ckpt=full step=2 SGD_changed_tensors=46/72 joint_qk_norm_changed=0/6
torch.bfloat16 freeze_text_embedder=True ckpt=full step=2 loss=2.5384536 q_calls=[4, 4, 4] grads=42 frozen=30 zero=[]
torch.bfloat16 freeze=False off_vs_full step=2 cos=1.0000000000 max_abs=0
fp32_vs_bf16 freeze=False step=1 cos=0.9999780983 max_abs=0.0013056137
fp32_vs_bf16 freeze=False step=2 cos=0.9999795388 max_abs=0.0010573864
PASS cases=16 backwards=32 checkpoint_pairs=24 missing=0 nonfinite=0 frozen_grads=0 zero=[]
```

- FP32/BF16 × 冻结/训练 `text_embedder` × `off/full/every_other/retain_attention`。全部 24 对相对 off 的余弦为 1，最大绝对差 0。冻结组 FP32 对 BF16 两步余弦为 0.9999782629、0.9999797271。第二步已含第一步的更新差异。
- CPU 的 `retain_attention` 走普通检查点，meta 只确认 42 个联合块各有 6 个前段和 4 个后段参数槽。CPU 多样本逐段循环，未覆盖 HIP 变长打包、Flash/LSE 或任何设备核。
- 42 层只在 meta 构造。另只读检查本机 `models/moss_image/MOSS-Image-DiT` 和 `MOSS-Image-DiT-heal` 的配置、分片头及末层 Q/K 增益。两套各 463 键与 meta 形状一致，462 BF16、1 FP32。见两目录 `config.json:2-11`、`diffusion_pytorch_model.safetensors.index.json`（前者 `:3,368,377,428`，后者 `:3,38,457-458`）。同形状不能证明检查点血缘，复验需记来源与哈希。

## 2. 算子兼容性矩阵

“可试”表示源码存在所需的一阶梯度通路，须在 BW 上与稠密参考逐参数对照。下面区分上层分派与直接调用底层核。

| 路径 | LoRA 冻结基座 | Full FT 可训行为与处置 | 源码证据 |
|---|---|---|---|
| 稠密投影、QKV pack | 三个无偏置冻结 Linear 可拼接并共享切片 | Q/K/V 任一可训，`_packed_qkv` 返回 None，逐层 Linear 计算 dW。O、FFN 两矩阵也保留原生反向。**关闭 pack**，直接调用打包器默认会冻结，`freeze=False` 遇可训参数报错 | `M/math.py:261-302,350-371,427-451,475-487`，`O/packed_linear.py:87-117` |
| `bw_rocblas_rowwise` / MMAC / LoRA16 | 仅打包冻结层，权重替换为空参数或释放存储，反向返回 dX，LoRA16 另算上下投影梯度 | **禁止**。先解冻会被安装器跳过。先打包再解冻，原矩阵和 bias 无梯度，非持久缓冲也无法导出完整基座。短行回退 BF16 仍被自定义反向包围。Jetfire 预打包权重与可训 dense 同传会报错 | `Q/jetfire_wiring.py:255-279`，`Q/frozen_linear_wiring.py:49-56`，`Q/_jetfire_hip_ops.py:271-277,348-366,413-424,507-535,605-609,652-678`，`Q/jetfire_triton.py:509-513` |
| `bw_qkv_prequant` | 全部带 `_bw_i8_backend` 才共享行码，部分打包走各层。未对齐、M<17、已有共享码或关闭时可跳过 | **关闭**。共享上下文只复用 INT8 码和尺度，无 dW 实现。纯稠密不进入该分支，单关共享不能恢复已打包权重 | `M/math.py:350-367`，`Q/_jetfire_hip_ops.py:214-250` |
| `norm_quant` 与门控残差合并量化 | BF16、BW 投影、两 norm 和 modulation 均冻结等条件下可用 | **关闭**。任一 norm 可训或 modulation 需梯度时上层绕过，包装器也拒绝可训 weight/scale/shift/gate 并返回 None。强行调用 `_BWNormModQuant` 只回 dX/dOut，四项静默丢失。底层手动 bwd 有 FP32 累加器，未接入该 autograd，求 dGate 必须传 out | `M/math.py:394-416,439-451`，`O/norm_mod.py:329-381`，`O/bw_hip_norm_quant.py:1-9,194-237` |
| `fuse_qk_norm` 与 HIP RoPE v3 | 冻结 Q/K norm，BF16 BSHD、头宽 128、重复半表等条件满足时可进 HIP | **联合层可训时静默转 Triton**。外层 fuse 只查设备、融合开关、固定 RoPE 和普通 norm，跳过独立 norm 并传入两权重。任一个需梯度即排除 HIP，Triton 归约 FP32 partials 返回 dW。直接 HIP v3 也有 dW 原子分支，不能据此认定分派命中。文本块先独立归一化，纯旋转仍可进 HIP。基线关全局 rope | `M/math.py:97-122,233-237,368-371,417-431,501-510`，`O/rope.py:81-95,137-180,317-344`，`O/bw_hip_rope.py:178-216,241-271`，`Q/csrc/hip/bw_rope_kernels.hip:297-306` |
| 非量化 Triton norm/mod 与 residual+norm2 | 冻结参数省去局部梯度 | **可试**。按需算 dW、dScale、dShift、dGate、dOut 和 dX。浮点运算顺序变化，多个完整 FP32 临时张量提高峰值。packed 按样本索引归约 | `M/math.py:203-212,373-387`，`O/norm_mod.py:45-69,103-130,243-262,306-326,521-546` |
| HIP SiTU v4 与 SiTU quant | v4 可给上游激活回传梯度，量化版供 BW down 使用 | **非量化 v4 可试**。无独立参数，保存 combined，反向写 hidden、gate 两半，前后 Linear 自算 dW。近似 exp2/倒数及截断需对照。前向加载失败可告警回退，反向失败会报错。**关量化版**，裸核在 grad 模式遇可训输入报错，包装器仅 BF16 Y 可微，无法恢复 down 的 dW | `M/math.py:452-486`，`O/activations.py:218-289`，`O/bw_hip_situ.py:111-147`，`Q/csrc/hip/bw_situ_kernels.hip:58-80`，`O/bw_hip_situ_quant.py:92-93,114-143` |
| `bw_hip_residual` | 冻结 gate 时可省 out | **可试**。实际入口在 norm_mod，独立 BF16 gate 可训会保存 out，dX 直通，回传 dOut、FP32 原子累加 dGate 后转回原类型。缺 out 报错，包装层捕获指定异常后告警转 Triton。普通 norm2 合并路径另走 Triton residual+norm2 | `M/math.py:186-194,378-387,487`，`O/norm_mod.py:384-445`，`O/bw_hip_norm_quant.py:240-264`，`Q/csrc/hip/bw_norm_quant_kernels.hip:211-222` |
| SDPA / FA2 | 冻结基座仍需 dQ/dK/dV 供适配器 | **先用 torch 对照，再试 FA2**。HIP torch 限 efficient/math，math 有二次内存风险。flash 要求 varlen 入口、受支持设备和类型，头宽 ≤256。dense 可走 DTK 包装，签名不合回原生 FA2，异长 packed 直接调 varlen，分别验反向 | `M/dit.py:101-108`，`M/math.py:125-148,164-183,575-610`，`networks/attention_dispatch.py:54-64,109-126`，`networks/flash_attn_hip_compat.py:213-245,299-312` |
| `gradient_checkpointing` / `every_other` | 支持无梯度输入的非重入重算 | **推荐 full**，联合块和两个文本块均启用。选择模式先清空原策略，`every_other` 仅偶数联合层，保留其余激活会放大峰值。不要在 full 后调用 selective off。训练禁 skip_layers，否则被跳过块无梯度 | `M/dit.py:52-99,118-125`，`M/math.py:228-231,304-345,540-573`，`M/integration.py:58-65` |
| `retain_attention` | 发现附着的适配器，保存输出和 LSE | **首轮关闭**。只在无 spans 的 GPU 半精度检查点分支命中，HIP 配 torch 在此报错，需 flash。文本块未开启检查点。直接调 Flash 私有接口，重算收集 norm、Q/K/V、O、FFN，参数身份变化报错，`allow_unused=True` 可能留下 None。走独立 Q/K norm，不能外推普通融合命中率 | `M/dit.py:89-99`，`M/math.py:304-345`，`M/retain_attention.py:34-38,83-117,142-154,212-246,275-324` |

## 3. 精度与有效更新

| 观察 | 影响与证据 |
|---|---|
| 时间与位置 | `t=1000σ` 先 FP32，频率、相位及 sin/cos 用 FP64，拼接后转 FP32，再按首层 dtype 输入 MLP。BF16 权重下 MLP 输入为 BF16，输出转 FP32 后又按两路调制层 dtype 转换。不能先把时间取整或将相位降为 BF16。RoPE bands 重建为 FP32，表按 video dtype 使用。`M/family.py:187-199`、`M/math.py:70-81,613-650`、`M/dit.py:135-141,166-172` |
| RMSNorm | eager 以 FP32 求平方均值和 rsqrt，ε=1e-6，归一化后转回 x.dtype 再乘增益。fast 先把增益转输入类型再调 F.rms_norm。若仅将 norm 改为 FP32，eager 可能提升输出类型，后继 BF16 Linear 有类型冲突风险，尤其文本块。`M/math.py:47-56,233-245`、`M/triton_ops.py:149-152` |
| 梯度非零但写回不变 | SGD 步长 0.01 下 FP32 两步全开均改变 72/72、联合 Q/K 6/6。BF16 两步改变 48/72、46/72，冻结文本后均 29/42，联合 Q/K 均 0/6。在 1 上方 BF16 相邻间距为 2⁻⁷，小增量可舍回原值。两套实权重末层 Q/K 各 128 元素在 FP32 加减 1e-5 后转 BF16，改变均 0。此处为加法舍入，未见梯度指数下溢。记录主权重和计算副本各自变化，不能只看 grad。`bench/hygon_bw/probe_moss_full_ft_cpu.py:81-115` |
| Base 与 heal | 本机 `models/moss_image/MOSS-Image-DiT-heal/README.md:18-25,66-85` 报告 6 样本 BF16 前向，Base/heal 残差峰值 58,411/3,083，平均 RMS 27.75/3.70。两者均在 BF16 指数范围内，Base 大残差处的小写入更易被舍去。heal 改变了权重，可单独对照，不能据此承诺 BW 收敛、吞吐或显存优势。共享 TE、VAE，见 `configs/methods/moss_image_heal_lora.toml:1-8` |

## 4. 只读复用 kayou_42

未读取到目标缓存实物。以下是准入检查，不能从目录名推断数量、分辨率或文本上限。

| 对象 | 读取契约 | 证据 |
|---|---|---|
| 索引 | 按相对目录和 stem 配对，保留原图尺寸与目标桶。`{stem}_{W:04d}x{H:04d}_moss_image.npz` 文件名为宽×高，内部后缀为桶对应 latent 高×宽。拒绝重名歧义、缺失和不匹配，禁止改名复用 | `library/io/cache.py:76-98`，`library/strategies/latent_cache.py:74-115,277-319` |
| 图像 | 用 `MossImageLatentCache` 配置同源 VAE identity，先 `is_disk_cached_latents_expected` 再 `load_latents_from_disk`。检查 `latents_hxw`、`original_size_hxw`、`crop_ltrb_hxw` 及启用的 flip/alpha。FP32 数组堆叠为 `[B,128,H/16,W/16]`，已做 32 通道 2×2 打包和 BN 归一化，不重复变换 | `M/plugin.py:112-125`，`M/strategy.py:261-290`，`M/latent.py:8-16,36-42`，`library/models/latent_space.py:142-149`，`library/strategies/latent_cache.py:138-174,338-346,462-467` |
| 文本 | `MossImageTextCache(True,1,False,quantization="bf16",max_text_tokens=cap)`，逐个校验 `{stem}_moss_image_te_bf16.safetensors`。`cap=resolve_text_token_cap(max_token_length)`，1–4096。必须 `model_family=moss_image`、`cache_schema=moss_image_te_v2`、`quantization=bf16`、`compute_dtype=bfloat16`、匹配 tokenizer/template，磁盘主键 `max_text_tokens=str(cap)`。若另有 `max_token_length` 也必须一致，短文本不能豁免，BF16 拒绝 v1 | `M/cache_policy.py:9-20,78-129`，`M/strategy.py:30-58,134-164` |
| 条件 | `is_disk_cached_outputs_expected` 核验 caption 哈希及变体，再 `load_outputs_npz` 读 BF16 `hiddens[S,4096]`、BOOL `mask[S]` 和 FP32 标量 dropout。变体按策略选取，检查有限、至少一个有效 token，批内补齐后按 mask 还原真实长度。正 dropout 需同档无条件缓存，最小入口未接入时拒绝。训练只加载 sidecar，解冻 DiT 内文本投影不需要重跑外部 TE | `M/strategy.py:59-99,184-210`，`M/family.py:240-278`，`M/dit.py:159-172` |

## 5. 独立训练入口蓝图与显存

`scripts/moss_image/train_full_ft.py` 为拟议入口。通用路径调用 `network.apply_to`、按 `network` 建优化器、执行 `unet.requires_grad_(False)` 并将 `network` 作为训练对象。仅翻转冻结标志仍会漏优化器参数。见 `library/training/bootstrap.py:540-561,797-803,923-931,968-976`。避免继承 `M/defaults.py:14-26` 的 Jetfire 默认配置。

| 模块 | 最小参数与操作 |
|---|---|
| 预检与数据 | `--dit --cache_dir --dataset_config --vae --max_token_length --output_dir --seed 936 --batch_size 1 --max_steps 100`。VAE 路径仅做身份检查。显式单卡，预扫所有配对、最大联合序列及缓存身份。拒绝量化、LoRA、PP、compile、swap。现有换块会替换 weight.data，未覆盖全参优化器同步，见 `library/runtime/offloading.py:136-150,1783-1816` |
| 模型 | `--dtype bf16 --attn_mode torch --checkpoint full`，默认全训，另设 `--freeze_text_embedder` 对照。先验稠密键、形状和非空存储，用 `load_moss_transformer` 后 `train().requires_grad_(True)`，再按需冻结文本。完成设备迁移再按名称建主权重，核对 462/432 个可训张量。拒绝 meta 残留、packed 标记、缺失和重复参数。`M/weights.py:33-67,70-118`、`M/dit.py:29-58` |
| 流匹配 | `--timestep_sampling uniform --discrete_flow_shift 1.0`。调用 `sample_moss_flow(x0.float())` 和 `forward_for_loss(dit,z,(h,mask),sigma)`。`z=(1-σ)x0+σε`，FP32 MSE 对 `velocity_target(ε,x0)=ε−x0`，无额外加权或跳层。`M/family.py:100-112,156-199`、`library/training/flow_step.py:276-305` |
| 更新 | 提议 `--optimizer adafactor --lr 1e-4 --max_grad_norm 1 --weight_decay 0`，烟雾初值。每步清两份 grad，反向后先查每项，再逐张量 `master.grad=p.grad.float()` 并立即释放 p.grad。FP32 主参数裁剪并更新，`torch.optim.Adafactor(foreach=False,eps=(1e-16,1e-3))`，无梯度上下文逐项 copy_ 回 BF16，释放 master.grad。该实现 lr 限制相对步长，需核对 DTK 版本。勿在每步从 BF16 重建主权重 |
| 保存 | `--save_every 50 --resume`。新目录、临时文件原子发布，保存 CPU 上完整稠密推理权重，另存主权重、优化器、步数、RNG、数据游标和配置。冻结项也进入推理文件。先核对磁盘余量 ≥ 预计写入两倍，避免在卡上复制整份 state |

补充 L1 小实验（独立于固定探针）在 CPU 将 tiny 改为 128 通道，用上述 family 接口、FP32 master 和 Adafactor 跑两步，主参数均改变 72/72，联合 Q/K 均 6/6。内存 safetensors 序列化、三层 QKV 拼接再拆分、严格回读后，同输入速度最大绝对差 0。未测试真实磁盘冷启动。

### 推荐环境与 64 GiB 预算

下列为未来 BW 进程的基线环境。静态探针始终屏蔽 GPU。局部 off 仍可继承全局开关，HIP Triton 3.3.x 的保护只覆盖 SiTU/norm。记录生效的四项融合标志。见 `O/fusion_config.py:63-105,140-153`、`M/triton_ops.py:53-69,91-115`、`library/training/model_loading.py:215-225`、`docs/hygon_bw/environment.md:24-29,77-93`。

```text
ANIMA_EXPANDABLE_SEGMENTS=0
DRAGON_DIT_TRITON_FUSION=off    MOSS_TRITON_FUSION=off    DRAGON_MOSS_HIP_TRITON_FUSION=0
DRAGON_BW_INT8_BACKEND=off      DRAGON_BW_HIP_SHARE_QKV_QUANT=0
DRAGON_BW_INT8_FUSE_LORA=0      DRAGON_BW_INT8_FUSE_LORA_BWD=0
DRAGON_BW_HIP_FUSE_NORM_QUANT=0 DRAGON_BW_HIP_FUSE_SITU_QUANT=0
DRAGON_BW_HIP_FUSE_ROPE=0       DRAGON_BW_HIP_FUSE_SITU=0    DRAGON_BW_HIP_FUSE_RESIDUAL=0
```

FA2 对照单独设 `DRAGON_HIP_FA2_CUSTOMOP=1` 和 `attn_mode=flash`。后续单测 v4 时显式开 `DRAGON_MOSS_HIP_TRITON_FUSION=1 MOSS_TRITON_FUSION=situ DRAGON_BW_HIP_FUSE_SITU=1 DRAGON_BW_HIP_SITU_VARIANT=v4`。不要同时改变优化器和融合开关。

以 P=5,082,308,608，GiB=2³⁰ 字节估算。下表不含激活、分配器、临时区与运行时。

| 方案 | 常驻及梯度估算 | 裁定 |
|---|---:|---|
| BF16 权重和梯度，两个 BF16 矩 | 8P = 37.87 GiB | 直接低精度更新存在舍入风险 |
| BF16 权重和梯度，两个 FP32 矩 | 12P = 56.80 GiB | 仅剩 7.20 GiB，仍缺主权重 |
| 再加 FP32 主权重，或全 FP32 AdamW | 16P = 75.73 GiB | 单卡超限，冻结文本后仍超限 |
| BF16 副本 + FP32 master + 分解二阶矩 | 反向 8P = 37.87 GiB，转交后 10P = 47.33 GiB，另加约 10.93 MiB 矩状态 | 优先试验，约余 16.66 GiB。若同时保留两套梯度则升至 56.80 GiB |

分解矩按矩阵行数加列数、向量按全长，共 2,865,664 个 FP32 元素，另有步计数和单矩阵临时区。依据本地 venv `torch/optim/_adafactor.py:99-113,246-252,366-416`。B=1、总序列 S=4096 时，42 份 BF16 块输入约 0.98 GiB，retain 另存 O/LSE 约 1 GiB，单份 FP32 norm 局部梯度 48 MiB。若 math attention 物化 `[1,24,S,S]` FP32 得分，单份 1.5 GiB，S=8192 达 6 GiB。S 必须计入文本，以上不可当峰值承诺。

## 6. 100 步 BW 验收与冷加载

1. 按项目选卡流程确认单卡空闲、gfx936、DTK 与原生 BF16，核实磁盘、缓存、模型哈希。固定 seed、样本顺序和 sigma。先用短序列做两步稠密 off/full 对照，再用最大实际桶测试 full 的首次优化器分配。显存不足先减联合序列或验证 FA2，不能静默截断缓存。
2. 同权重同输入，逐项查梯度集合、有限性、整张量零梯度、余弦和最大绝对差。建议相同路径重算余弦 ≥0.99999，候选核 ≥0.999，近零张量单看绝对误差并复查。重点查每层 Q/K 增益、gate 对应调制、六个投影及文本块。BF16 副本与主权重分别记变化率。
3. B=1 连跑 100 次有效更新，前 10 步预热，11–100 步记录 loss、梯度范数、步时、allocated/reserved 和设备占用。分别记录加载、反向、首步更新、保存峰值。缺梯度、非有限、主权重持续不变或 OOM 立即停并留样。第 50 步保存，独立恢复复算第 51 步，与连续运行比较样本、loss 和参数增量。第 100 步导出，释放训练进程再冷启。
4. 单文件使用原生 `layers.i.proj.{q,k,v}.weight`，保留 `rope.bands`。`M/weights.py:19-30,95-115` 用 meta 构造、去一层已知前缀、assign 加载并校验，允许缺派生 bands 和已知量化辅助键。保存时坚持原生完整键，防止前缀清洗后重名。`--dit` 指向新文件，无需 LoRA 参数。示例已在 CPU 通过参数解析和 runner 校验。

```bash
python inference.py --model_family moss_image --dit full_ft.safetensors \
  --text_encoder models/moss_image/MOSS-Image-TextEncoder-BF16 \
  --vae models/moss_image/MOSS-Image-VAE --moss_te_quantization bf16 \
  --text_encoder_dtype bf16 --runtime_dtype bf16 --attn_mode torch \
  --sampler euler --infer_steps 50 --guidance_scale 3.0 --flow_shift 5.0 \
  --image_size 1024 1024 --seed 42 --prompt test --save_path new_images
```

- CLI 默认 CFG 3.5，须显式给 3.0。推理 shift 5.0 后就近对齐训练网格，勿重复平移。runner 默认 `uncond_skip_layers=(22,)`，只在负分支跳过零基第 22 层，CLI 未注册同名参数。TE、DiT、VAE 分阶段运行。固定正负提示、种子，对比保存前后同一速度输出与解码图。见 `inference.py:230-291,925-957`、`M/inference_runner.py:29-55,235-305`、`M/sampling.py:14-45,71-84,104-135`。
- ComfyUI 本地 `6fe8a3463` 的 `comfy/model_detection.py:1058-1066` 按第 0 层检测 fused。若另导 Comfy-Org 版，42 层统一把 Q、K、V 顺序沿 dim=0 拼成 `layers.i.proj.qkv.weight[9216,3072]`，移除对应三键。文本 `qkv` 已融合，FFN 和独立 Q/K norm 不变。该版也支持分离键并移除 `rope.bands`。见 `comfy/ldm/moss_image/model.py:92-102,125-155`、`comfy/supported_models.py:2088-2110`。拼接版必须反拆核对，不能直接给本仓原生加载器。
