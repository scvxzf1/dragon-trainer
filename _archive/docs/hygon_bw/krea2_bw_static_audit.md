# Krea-2 Raw 单卡海光 BW 静态审计与 P2 基线

状态：已归档（由 [three_family_bw_validation.md](../../../docs/hygon_bw/three_family_bw_validation.md) 吸收取代）。原记录状态：P1 静态审计完成，CPU / meta 局部核对通过。P2 真权重、gfx936 核命中、性能和数值待验收。

基线 `b394f73d`。目标为单卡海光 BW，`gfx936`、80 CU、64 GiB、DTK 26.04，Host RAM 503 GiB，规划时可用 433 GiB。设备信息来自任务规格。[既有 BW 验证范围](../../../docs/hygon_bw/README.md) 未覆盖本轮 Krea-2 真权重训练。

**P2 先跑 B0，再对照 B1、B2。** 首要风险是 BF16 varlen GQA 的反向和实际使用的内核。B2 只量化 196 个带 LoRA 的基座投影，预计常驻基座从 23.88 降至 13.55 GiB。P4 的两种全参优化器若保持全部状态常驻，都超过 64 GiB。

## P2 启动与验收

[启动器](../../../scripts/hygon_bw/run_krea2_bw_opt.sh) 直接调用 `train.py`。先检查三档命令。确认模型、缓存和空闲的目标卡后，去掉 `--dry-run` 逐档运行，每次使用新 `RUN_NAME`。

```bash
MODE=bf16      RUN_NAME=krea2_B0 STEPS=50 BS=1 bash scripts/hygon_bw/run_krea2_bw_opt.sh --dry-run
MODE=bf16-fuse RUN_NAME=krea2_B1 STEPS=50 BS=1 bash scripts/hygon_bw/run_krea2_bw_opt.sh --dry-run
MODE=int8      RUN_NAME=krea2_B2 STEPS=50 BS=1 CACHE_WT=0 bash scripts/hygon_bw/run_krea2_bw_opt.sh --dry-run
```

| 档位 | 冻结基座 | `dit_triton_fusion` | 验收重点 |
| --- | --- | --- | --- |
| B0 `bf16` | BF16 | `off` | 原生路径、有效更新、Flash 前反向 |
| B1 `bf16-fuse` | BF16 | `norm,act,rope` | Krea eager RMSNorm、门控、SwiGLU 和 2×2 RoPE |
| B2 `int8` | `w8a8_jetfire`，BW rocBLAS | 同 B1 | `bw_rocblas_rowwise`、双向 LoRA16 v4、字节账 |

- 固定 `krea2_raw`、plain LoRA `attn_mlp`、rank 16、alpha 8、AdamW、`LR=2e-4`、`SEED=936`、BF16、`attn_mode=flash`、`torch_compile=false`、`blocks_to_swap=0`、`GCKPT=1`。`DRY_RUN=1` 等同 `--dry-run`。对齐 [krea2_lora.toml](../../../configs/methods/krea2_lora.toml) 第 20–48、59–66、101 行。该方法文件打开编译，CLI 的编译和重算选项都是 `store_true`，故不加载训练 TOML，直接传参，见 `library/training/cli_args.py:548–551,703–706`、`library/config/io.py:708–726,751–770`。
- 默认 DiT 为 `/tmp/models/krea2/diffusion_models/krea2_raw_bf16.safetensors`，TE 为 `/tmp/models/krea2/text_encoders/qwen3vl_4b_bf16.safetensors`，VAE 为 `/tmp/models/krea2/vae/qwen_image_vae.safetensors`。可分别用 `DIT`、`TE`、`VAE` 覆盖。
- 默认 `DATASET=/tmp/caches/krea2/dataset.toml`。准备好已预处理的数据集 TOML/JSON，子集 `cache_dir` 指向 `/tmp/caches/krea2`，包含 `{stem}_{WxH}_anima.npz` 和 `{stem}_krea2_te.safetensors`。`CACHE_DIR` 决定默认配置文件位置，实际缓存目录由数据集配置给出。训练不代做预处理，缺缓存会报错。见 `library/training/train_session.py:321–344`、`library/models/family_registry.py:244–254`、`library/models/krea2_raw/strategy.py:223–241`。
- 日志、`metrics.jsonl`、最终小 LoRA 和 `STATUS.json` 在 `/root/private_data/dragon-dtk/runs/${RUN_NAME}/`。训练输出与 `TMPDIR` 在 `/tmp/runs/${RUN_NAME}/`。运行目录独占，成功复制非空最终 LoRA 后标记 `done` 并创建 `.READY`。建好持久目录后，输入缺失、训练或复制失败写 `failed`，不发布就绪标记。同步状态由外部管理。最终文件命名见 `library/training/checkpoints.py:921–926`。
- `GCKPT=1` 开启整块和 MLP 重算。长序列未走融合旋转且输入需要梯度时，QKV 准备还可能四分重算。`GCKPT=0` 时训练框架将冻结 DiT 置为 eval，跳过这层重算，MLP 仍默认八分。单独构造处于 train 模式的块时要显式关闭 `Attention.gradient_checkpointing`。见 `library/training/bootstrap.py:549–561,975–993` 和 `dit.py:41–42,331–356,373–378,420–452,600–610,675–691`。变更 GCKPT 或 WT 均另开对照。

固定缓存、桶、批量和 seed，记录版本、设备负载、首步延迟、预热 5 步后逐步耗时和中位数、离散度、峰值 allocated/reserved、整卡峰值、loss、梯度范数及实际权重变化。遇非有限、OOM、无更新或错误后端停止该臂，保留日志与退出码。核命中还要看 Kineto。

## 结构核对

模型文件简写均相对于 `library/models/krea2_raw/`。在 CPU 上用 `torch.device("meta")` 构造 [dit.py](../../../library/models/krea2_raw/dit.py) 中的 `SingleStreamDiT(SingleMMDiTConfig.krea2_raw())`，合计 **12,820,073,036** 个参数，约 12.8B，未读 checkpoint。

| 项目 | 可执行代码及行号 |
| --- | --- |
| 单流主干 | `dit.py:156–177,726–737,955–981`。28 个 `SingleStreamBlock`，`dim=6144`、patch 2、16 通道，文本在前、图像在后，联合长度向上补齐到 256 倍数，再截取图像输出。 |
| 文本深度 | “28 主块 + 12 文本块”中的 12 对应 `txtlayers=12` 个 Qwen3-VL-4B 隐藏层输出。`strategy.py:50–63,188–202` 选 2、5、…、35 层，去前缀并保留布尔 mask。`dit.py:516–541,558–571,743–756` 实际构造 **2 个 layerwise + 2 个 refiner**，20:20 头，宽 2560，中间 `Linear(12,1)` 汇合。 |
| GQA 48:12 | `dit.py:359–373,398–410,454–458`。`headdim=128`，每 4 个 Q 头共享 1 个 KV 头。独立 `attn.gate` 产生 6144 维 sigmoid 门，乘注意力输出后走 `wo`，见 `eager_fusion.py:155–158`。 |
| 归一化与 FFN | `dit.py:193–204,224–257,279–314,587–592`。前后 RMSNorm，QKNorm 仅归一化 Q/K，FP32 计算，`eps=1e-5`、权重 `1+scale`。SwiGLU 为 `down(silu(gate(x))*up(x))`，中间宽 16384。 |
| 3D RoPE | `dit.py:16` 的注释写 `[96,16,16]`。`dit.py:710–721` 实际以 `128//16=8` 得到 **`[32,48,48]`**，`theta=1000`，meta 实例 `posemb.axdims` 一致。`family.py:60–66` 中图像坐标写入第 1、2 轴，文本坐标全零。基准按实际构造。 |

## GQA 的 Flash 契约与回退风险

1. `attention_backend.py:172–213,240–261,488–550` 先检查 provider 和 dtype，要求同设备、同 dtype、同 B/L/D、`Hk=Hv>0`、`Hq % Hk=0`。`run_krea2_attention` 在 `flash` 下调用 `_flash_varlen_attention`，将 BHLD 转 BLHD。布尔 `[B,L]` 有效位经 `_flash_varlen_with_masks` 同时用于 Q/K，其余情况走 `flash_varlen_with_bool_mask`。Flash 通过 Q/K 的头数表达 48:12，调用端不展开 KV，也不传 `enable_gqa`。`dit.py:112–116,544–556` 和 `library/training/compat/family_contracts.py:36–46` 要求避免整条文本被 mask，关闭 whole-caption dropout。
2. `networks/_flash_packing.py:15–41`、`networks/attention_dispatch.py:423–502` 复用索引和 int32 累积长度。设有效 token 共 T，`flash_attn_varlen_func` 接收 `[T,48,128]` 与两份 `[T,12,128]`、`cu_q/cu_k`、两个补齐上界 L 和 `softmax_scale`。结果散回无效行补零，再展平 `[B,L,6144]`。HIP 对 `flash_attn_func` 的包装见 `networks/attention_dispatch.py:55–62`，仅看包装标志无法确认 varlen GQA 可用。
3. P2 必须检查 BF16 短/长文本、非全有效 mask、图像尾补齐、重算时 dQ/dK/dV 的形状和有限性，尤其 4 组共享 KV 梯度归约。用 `flash_fwd*`、`flash_bwd_dot_do_o_kernel`、`flash_bwd_dk_dv_trans_16x64_prefetch`、`flash_bwd_dq_loop_16x64_prefetch_seqq_parallel` 或 DTK 的 varlen / FMHA 等价核检索。核名来自[历史 FA2 剖析](fa2_bwd_gfx936.md)第 9–19 行及 [Anima 剖析](anima_validation.md)第 84–86 行，需保存本机实际符号。检查有无 KV 展开、复制、`nonzero` 与同步开销。
4. Flash provider 缺失或不支持 GQA 时该路径会报错。另跑 `ATTN_MODE=torch` 诊断，HIP 经 `enable_gqa=True` 和外积 mask 走 EFFICIENT/MATH，见 `attention_backend.py:264–285`、`networks/attention_dispatch.py:124–131`。若出现 `aten::_scaled_dot_product_attention_math`、大 `bmm`/softmax，按 O(L²) 显存风险处理。L=4608、B=1 时仅一张 FP32 48 头分数矩阵就约 3.80 GiB。`krea2_attn_fp16` 在 HIP 被拒绝，见 `attention_backend.py:82–101`。

## 旋转融合与 P3 边界

- `eager_fusion.py:14–37,46–50,70–107,109–158` 检查 HIP libdevice、未编译、非分布式、非 FP32 residual 等条件。依赖缺失或条件不符可能走普通算子。Krea 的 `fused_qknorm_rope_2x2(q,k,freqs,q_weight,k_weight,eps,weight_offset)` 分别处理 BHLD 的 Q/K，允许头数不同。相邻维配对，旋转矩阵为无梯度的 FP32 `[B,L,64,2,2]`，两侧传入各自的 RMSNorm 权重、相同的 `eps=1e-5` 与 `weight_offset=1.0`，V 原样通过。见 `dit.py:53–73`、[rope.py](../../../library/ops/rope.py)第 287–319 行。
- **`bw_rope_v3` 无法直接复用**。[bw_hip_rope.py](../../../library/ops/bw_hip_rope.py)第 219–271 行的 `bw_fused_qknorm_rope_cos_sin(q,k,cos,sin,...,variant="v3")` 要求等形 BF16 BSHD、D=128、split-half、两张 `[1或B,L,64或128]` 表。输出布局可选 BSHD/BHSD，接口默认 `eps=1e-6`、`weight_offset=0.0`，移植时需显式对齐 Krea 的取值。`library/ops/rope.py:381–400` 自动分派还要求重复的 128 宽表、冻结权重等。只提取 cos/sin 或切换环境变量不能解决头数与配对差异。
- B1/B2 均关闭 `DRAGON_BW_HIP_FUSE_ROPE`，保留 Krea 2×2 Triton 请求。列为 **P3 条件候选**，仅在剖析显示明显热点后，为独立头数、相邻配对和 FP32 矩阵实现专用前反向，对齐输出、dQ/dK 以及需要的 norm 梯度。避免把 KV 扩为 48 头。`pack` 不在基线中，见 `eager_fusion.py:61–67,206–218`。

## BW INT8 接线与常驻字节

[LoRA 目标](../../../library/models/krea2_raw/lora_targets.py)第 42–76、105–134 行限定 `SingleStreamBlock`，`attn_mlp` 每块 7 个无 bias 投影，排除 `attn.gate`、mod、norm 和文本栈。`library/quantization/jetfire_wiring.py:70–89` 把 Krea 的 down 映射成 `blocks.i.mlp.down`，对应 `library/models/family_registry.py:266–271`。该映射用于可选 K128 名单，B2 必须清空 `DRAGON_JETFIRE_K128_BLOCKS`。

| 投影 | K → N | 每块权重元素 |
| --- | --- | ---: |
| `attn.wq`、`attn.wo` | 6144 → 6144，各一 | 75,497,472 |
| `attn.wk`、`attn.wv` | 6144 → 1536，各一 | 18,874,368 |
| `mlp.gate`、`mlp.up` | 6144 → 16384，各一 | 201,326,592 |
| `mlp.down` | 16384 → 6144 | 100,663,296 |

`library/training/bootstrap_helpers.py:415–453` 冻结基座，适配器挂载后打包。`library/quantization/jetfire_wiring.py:217–279` 要求 HIP、`DRAGON_BW_INT8_BACKEND=rocblas`、`bidirectional_int8`、无 swap、无 K128、`jetfire_fused_nonlinear=false`。不满足条件可能转入通用 Jetfire。`main_blocks` 本身会包含 28 个普通 `attn.gate`，见 `library/quantization/frozen_linear_wiring.py:13–38`。B2 用 `DRAGON_BW_INT8_SKIP=attn.gate` 固定 196 个目标。

下文行号对应 [library/quantization/_jetfire_hip_ops.py](../../../library/quantization/_jetfire_hip_ops.py)。

- 第 162–179、272–301、305–345、398–425 行。按输出通道量化，前向存连续 INT8 `[K,N]` 和 FP32 scale `[N]`，`torch._int_mm` 产生 INT32，尾声回 BF16。dX 对 dY 预乘列尺度并按行量化。WT=0 用转置视图，WT=1 额外保存连续 `[N,K]`，不复制 scale。
- 第 540–568、580–609、677–715 行。单一 `LoRAModule`，训练且启用、未合并，rank 16，无 bias 的 down/up Linear，三类 dropout 均为 `None`，无通道缩放、门控、实例 `_forward` 覆盖或 FP32 compute。禁用时间步 mask，已有 mask 必须非 meta 且全 1。须启用 `DRAGON_BW_INT8_FUSE_LORA=1` 和 `DRAGON_BW_INT8_FUSE_LORA_BWD=1`，前反向变体各指定 `v4_lds16`。
- 第 428–449、475–503、517–530 行。前向 M≥17、K/N 均为 8 的倍数、up 为 `[N,16]`。融合 dX 还需输入梯度、down 为 `[16,K]` 且前向未跳过。小 M 或不对齐可退回反量化 BF16，v4 加载失败可退回旧尾声或分开相加。第 660–664 行的基础 HIP 库缺失会直接报错。`library/quantization/csrc/hip/bw_lora_epilogue_kernels.hip:308–320` 的 v4 输出宽度未对齐 8 时转 v3。

196 个投影共有 `W=28×396,361,728=11,098,128,384` 个元素，输出通道数 `NΣ=28×54,272=1,519,616`，scale 占 `4NΣ=6,078,464` 字节。以下按 `1 GiB=2³⁰ B`，不含 LoRA、梯度、打包临时量、激活和 allocator。

| 基座存储 | 196 个投影字节 | 投影 GiB | 其余保持 BF16 时整 DiT GiB |
| --- | ---: | ---: | ---: |
| BF16 `2W` | 22,196,256,768 | 20.6719 | 23.8792 |
| INT8 WT=0 `W+4NΣ` | 11,104,206,848 | 10.3416 | 13.5490 |
| INT8 WT=1 `2W+4NΣ` | 22,202,335,232 | 20.6775 | 23.8849 |

B2 应在日志看到 `mode=bw_rocblas_rowwise`、`lora_bases=196`、`fused_r16=196`、`plain=0` 及对应 `packed_bytes`。若未跳过 `attn.gate`，则打包 224 层 Linear，WT=0/1 分别为 12,161,859,584 / 24,316,952,576 字节。WT=1 仅作为 dX 速度消融，默认 WT=0。

## 独立单块与 Kineto

[合成基准](../../../bench/hygon_bw/bench_krea2_bw_int8.py) 与训练分开运行。先用小桶确认，再跑长序列。在 CPU 上可直接查看 `--help`。

```bash
python bench/hygon_bw/bench_krea2_bw_int8.py --m 1536 --warmup 3 --iters 10
python bench/hygon_bw/bench_krea2_bw_int8.py --m 4608 4864 --valid-text 256 --cache-wt 0
```

- B=1，联合长度 M 包含 512 个文本位、图像及 256 对齐的尾补齐。M=1536/4352/4608/4864 对应 32×32、60×64、64×64、60×70 图像网格。只给图像行提供 dY。相同 seed 重建冻结 BF16 单块和非零 LoRA16，保留八分 MLP，关闭嵌套重算和额外 DiT 融合。三臂依次为 BF16、未融合 `bw_rocblas`、双向 v4，独立考察量化与尾声误差。
- 复用 [Anima 基准](../../../bench/hygon_bw/bench_anima_bw_int8.py)第 158–224 行的前反向、计时及比较。JSONL 输出 `cos_y`、`cos_dx` 和 14 份参数梯度中的 `min_lora_g`，探索阈值为 0.99、0.99、0.95。缺失、全零或非有限均失败。计时给出设备事件原始值、中位数、标准差及峰值显存，排除初始化和额外一次 Kineto 采样。
- 本脚本 `Core%` 即 `core_pct`，按 [Anima Wave 2](anima_bw_opt_wave2_plan.md) 第 307 行与 [BW INT8](../../../docs/hygon_bw/native_int8_gfx936.md) 第 89、121–125 行，分子为 **FA2 + `_int_mm` + LoRA16 v4 尾声 + BF16 GEMM** 的设备耗时，分母为本次单块前反向全部设备事件耗时之和。行量化、非融合尾声和拷贝只进分母。FA2 和 v4 按设备核名识别，GEMM 用 Kineto 关联 ID 区分 `aten::_int_mm` 与 `aten::mm`/`aten::addmm`。每个设备事件只计一次，CPU 耗时不参与。归因不全或核数异常时 `core_pct=null`。此占比不代表硬件利用率。每个 INT8 臂预期 `_int_mm`、`k_bw_quant_rw_*` 各 `2×(4+3×8)=56` 次，融合臂还应有 56 个 `k_bw_epilogue_i32_bf16_lora16_v4_lds16`。核数或识别异常检查 `profile_failed`、`flash_kernels_ms` 和 `top_kernels_ms`。`--no-profile` 跳过核验证。单块结果不外推真实训练吞吐。

## P4 全参预算与冷启推理

以全 DiT 的 12,820,073,036 个参数计算，**BF16 权重 23.88 GiB + BF16 梯度 23.88 GiB = 47.76 GiB**。约 49 GiB 可作粗预算，实际静态余量约 16.24 GiB，尚未扣除激活、运行时、碎片、临时更新和保存峰值。下表以 [MOSS 全参优化器接线](../../../scripts/moss_image/train_full_ft.py)第 420–445、454–479 行为参照，Krea P4 需要独立适配。

| 全参方案 | 64 GiB 单卡判定 |
| --- | --- |
| `adafactor_fp32` | 保留完整 FP32 master，额外 47.76 GiB。仅 BF16 权重与 master 已达 71.64 GiB，GPU 全驻必 OOM。禁止在本卡常驻全量 FP32 master。矩阵二阶矩分解不能消除此项。 |
| `bf16_adamw_sr` | 无 FP32 master，但仍有两份同形 BF16 矩，另需 47.76 GiB。权重、梯度、双矩全驻共 95.52 GiB，即使释放全部梯度也需 71.64 GiB。首个 optimizer step 建齐双矩前必须卸载。见 `library/models/moss_image/full_ft_optim.py:213–237,377–395`。 |

**P4 优先验证 `bf16_adamw_sr + full gckpt + 512 桶`，双矩分块卸载到 Host RAM。** BS=1，宽高 64px 对齐，避开 768 桶，`lr 5e-6~1e-5`，禁用 FP8、EMA、编译和量化。`weights.py:185–189` 与 `native_precision.py:10–18` 会拒绝 HIP FP8 输入。整块重算和小桶只能降低激活。先验证小段前反向，再验证含首次建状态的连续更新、权重变化、保存和恢复。

Host RAM 可用 433 GiB，优先把两份 BF16 矩卸载到主机并分块更新。备选为 CPU 端 FP32 master + Adafactor，另给梯度、临时量、页锁定缓冲和 checkpoint 留余量。若每步传回整份 BF16 梯度并回写 BF16 权重，双向合计至少约 47.76 GiB/步。需测链路、RSS、锁页、设备峰值和实际步时。现有 LoRA 启动器不提供全参 offload，普通 block swap 也不负责同步优化器状态。

冷启对照固定同 prompt、seed、尺寸和 BF16 基座，用 `single`、`euler`、**52 步、CFG 3.5–4.5**。`automatic_flow_shift=True` 由注册表指定，保留 `flow_shift=3.0` 兼容值，按纯图像 token 数自动算 μ。见 `library/models/family_registry.py:258–264`、`inference_runner.py:211–221,468–505`、`sampling.py:45–72,85–88`。52 步是本次显式对照值，底层 `sample` 默认 28 步。
