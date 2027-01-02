# Wave 3 · MOSS 单层 INT8 tile 与 LoRA 加法审计

状态：已归档（由 [native_int8_gfx936.md](../../../docs/hygon_bw/native_int8_gfx936.md) 吸收取代；原初轮真卡实测见 [native_int8_gfx936.md §4.3](../../../docs/hygon_bw/native_int8_gfx936.md)）

本页是 `9b44e48b` 的 L0 源码审计。目标为海光 BW `gfx936`、MOSS-Image-Base、单层 `ALL_R2_FUSED`，固定 `B=1, M=4370, D=3072, H=24, r=16`，六个投影均训练两块 LoRA 权重，冻结 norm、modulation、基座，FA2，无 checkpoint。模型尺寸见 [dit.py](../../../library/models/moss_image/dit.py#L30)，历史开关与吞吐见 [原生 INT8 实验 §1、§4.2](../../../docs/hygon_bw/native_int8_gfx936.md)。

任务摘要转引 `task-2240.log` 的前向 6 次合计 1.864 ms、反向 5 次合计 1.586 ms 和另 1 次 0.485 ms、15 次 BF16 add 共 0.247 ms、22 次小 BF16 GEMM 共 0.937 ms。此工作树未提供原始事件及其调用栈。不能从聚合值还原每次耗时、完整符号或对应投影。下文给出按代码可核的调用点、计数差异及复测方法。乘 42 只得到累计开销估算，不能作为净收益。

## 真卡入口与读表

从已同步的仓库根目录运行，使用 [DTK 环境](../../../docs/hygon_bw/environment.md) 的 Python，先确认所选卡空闲。默认逻辑卡 0，可加 `--device I`。两项微基准只需 ROCm PyTorch。单层另需仓库运行依赖、hipcc、Triton 与 DTK FA2，首次会编译项目已有 HIP 算子。所有输入和参数均为合成数据，无下载、训练器或优化器更新。

```bash
python bench/hygon_bw/probe_bw_intmm_tiles.py --profile
python bench/hygon_bw/probe_bw_intmm_tiles.py --profile-layer
python bench/hygon_bw/probe_bw_qkv_lora.py --profile
```

前两条可合为 `--profile --profile-layer`。缩小排查范围可用 `--profile --m 4370 --projections ffn_up_gate ffn_down`。单层窗口始终固定 M=4370、六投影。记录版本、设备占用、完整标准输出、标准错误及退出码。TSV 首列区分记录，`#` 行给出环境、汇总及进程分配器峰值。

- 两个微基准默认 seed 936。INT8 预热 5 轮，5 组各 15 次。QKV 预热 10 轮，5 组各 40 次。可用 `--warmup`、`--repeats`、`--iters` 修改。每组打乱方案顺序，当前流设备事件计时，包含发射间隙和方案内显式复制。输出每组单次均值、这些均值的中位数和总体标准差。反复使用相同输入，不能据此外推跨层冷缓存步时。
- `--profile` 在计时外另采一遍。按相同 M、投影、方向、方案、Mp 或 QKV 分组对齐 `time` 与 `kernel`。核名保留完整字符串，`dt_us` 是该设备事件时长。多核调用逐核列出。禁止将一次带 profiler 的采样当作稳态时间。
- `--profile-layer` 用 [真实 _Block](../../../library/models/moss_image/math.py#L388) 和 [BW Function](../../../library/quantization/_jetfire_hip_ops.py#L437)。在合成实例上直接接线 `make_bw_rowwise_forward` 的打包缓冲与 `_BWRowwiseLoRA16Fn.apply`，LoRA scale=1。绕过训练器的适配器发现与装配。预热一次后采两次独立前反向，`cleared` 将 12 个 BF16 参数的梯度置空，`retained` 保留上次参数梯度。两次均清空输入梯度。
- `op` 列出窗口内事件号、所属投影或叶参数、静态行号、ATen 操作、输入 shape、设备耗时、核名、CPU 父调用链及可用的 Python 栈。前向标记投影，反向用节点 hook 标记对应的引擎调用，避免按 Q/K/V 的形状或调度顺序猜测。DTK 未提供 Python 栈时显示 `-`。按 `group` 中的核名和事件号回查原行，分别统计 ATen 调用与设备发射。出现 `UNLINKED`、归属缺失、非预期 GEMM 计数或目标融合回退时检查错误，不能把缺失耗时记成 0。

## 冻结基座与慢核

记 W 为 [bw_pack_weight_rowwise](../../../library/quantization/_jetfire_hip_ops.py#L162) 的 **rocblas** 输出，连续 INT8 `[K,N]`，步长 `(N,1)`，缩放为 FP32 `[N]`。原 Linear 权重和 `mmac` 打包方向均为 `[N,K]`。这里仅比较 `torch._int_mm`。普通基座前向在 [L292–293](../../../library/quantization/_jetfire_hip_ops.py#L292)，融合 LoRA 在 [L468–470](../../../library/quantization/_jetfire_hip_ops.py#L468)，均为 `Xq[M,K] @ W`。反向 [L304–308](../../../library/quantization/_jetfire_hip_ops.py#L304) 先将 `dY * w_scale` 逐行量化为 G，再算 `G[M,N] @ W.T[N,K]`，右侧步长 `(1,N)`。量化、缩放及尾声不在 tile 微基准窗口内。

| 方案 | 实际矩阵乘或变更 | 上线需核算的成本 |
| --- | --- | --- |
| current | 前向 Xq @ W，反向 G @ W.T | 每个方向以未补齐行数为基准 |
| pre_NK | 预存 P = W.T.contiguous()，前向 Xq @ P.T，反向 G @ P | 计时外预排。只存 P 须复核前向，同时存两份每层额外约 108 MiB INT8 |
| swap_view | 反向 (W @ G.T).T | 结果步长 (1,Mp)，不能直接交给连续 INT32 尾声 |
| swap_contig | 交换左右矩阵后把转置结果恢复连续 | 计时含 INT32 读写。交换后输出宽为 Mp，若后端拒绝则记 unsupported |
| current_pad_each | 每次对未补齐的 Xq 或 G 补零，再按 current 计算 | 包含运行时 pad，与预补齐分开看。只取前 M 行可用视图 |

其余方案共用预先清零的尾行。每个 M 均测原长及向上补到 64/128/256 的结果，相同 Mp 合并标注。默认扫 `4032, 4200, 4224, 4370, 4416, 8740`。4370 对应 `4416 / 4480 / 4608`。仅在微基准中补行，不改变 MOSS 有效序列或 attention。每组先以 INT64 点积抽查基准，再逐元素验证各方案的有效 INT32 结果及零尾。有效 TOPS = `2 M K N / (ms × 10^9)`，执行 TOPS 以 Mp 替换 M。比较收益用相同 M 的有效吞吐和时间，不能把填充算量视为收益。

| 投影 | K → N | M=4370 单向 GOP | 假定耗时 0.485 ms 的 TOPS |
| --- | --- | ---: | ---: |
| q、k、v、o 各自 | 3072 → 3072 | 82.48 | 170.1 |
| ffn_up_gate | 3072 → 16384 | 439.90 | 907.0 |
| ffn_down | 8192 → 3072 | 219.95 | 453.5 |

历史 rocBLAS 记录约 461–614 TOPS，故优先核对 `ffn_down`，并保留方阵低效或单次调用含多个核的可能。先在单层 `op` 中核对六个 `*.bwd` 的 `aten::_int_mm` 和实际设备事件，再与微基准比。核名须比较 `Cijk_Alik_Bljk_I8II_BH_MT256x256x32` 或 `Cijk_Ailk_Bljk_I8II_BH_MT256x256x32` 之后的完整后缀。只在固定投影、布局下改 Mp 才能考察尾块，固定投影和 Mp 改布局才能考察 stride。若完整符号不变，只能报告相同核的效率差异。单次耗时大也可能由算量解释。

## BF16 mm 的调用点与数量

[math.py L268–272](../../../library/models/moss_image/math.py#L268) 定义六个投影。Q/K/V 在 [L349–361](../../../library/models/moss_image/math.py#L349) 共用 y 和量化缓存，但各自调用一次 Linear。O 在 L426，FFN 上投影在 L446，下投影在 L457。每次进入 [LoRA16 forward/backward](../../../library/quantization/_jetfire_hip_ops.py#L437)，记 A 为 down 权重 `[16,K]`、U 为 up 权重 `[N,16]`，s 为各投影缩放。表中列号均指 `_jetfire_hip_ops.py`，M=4370。

| 投影 | L447 · lx = X @ A.T | L498 · d_up = (dY.T @ lx) × s | L499 · d_lx = (dY @ U) × s | L500 · d_down = d_lx.T @ X |
| --- | --- | --- | --- | --- |
| q | M×3072 · 3072×16 | 3072×M · M×16 | M×3072 · 3072×16 | 16×M · M×3072 |
| k | M×3072 · 3072×16 | 3072×M · M×16 | M×3072 · 3072×16 | 16×M · M×3072 |
| v | M×3072 · 3072×16 | 3072×M · M×16 | M×3072 · 3072×16 | 16×M · M×3072 |
| o | M×3072 · 3072×16 | 3072×M · M×16 | M×3072 · 3072×16 | 16×M · M×3072 |
| ffn_up_gate | M×3072 · 3072×16 | 16384×M · M×16 | M×16384 · 16384×16 | 16×M · M×3072 |
| ffn_down | M×8192 · 8192×16 | 3072×M · M×16 | M×3072 · 3072×16 | 16×M · M×8192 |

完整梯度下为 **6 + 18 = 24 次 ATen mm**。L475 的 up 和 L512 的 `d_lx @ A` 在 v4 尾声内完成。L515 仅在反向回退时增加一次 mm 和一次加法。摘要的 **22** 不能直接等同于上述 24 次。应核对是否仅统计某些核名、是否有未关联事件、哪些参数求梯度以及采样窗口边界。两个窗口都会列出全部 mm，并按完整设备符号汇总，便于查出落在其他核组的投影。

## BF16 add 的调用点与数量

[math.py L407–446](../../../library/models/moss_image/math.py#L407) 的第一处残差已并入 `bw_frozen_norm_mod_quant`，其反向通过 [norm_mod.py L120–127、L356–368](../../../library/ops/norm_mod.py#L356) 在同一核内合并 `dx_next`。第二处残差由 [math.py L458](../../../library/models/moss_image/math.py#L458) 进入 [L185–187](../../../library/models/moss_image/math.py#L185)，走 [HIP residual gate](../../../library/ops/norm_mod.py#L384)。两处前向均不预期独立 ATen add。

| 来源 | BF16 操作数 shape | 预期调用数 | 识别依据 |
| --- | --- | ---: | --- |
| Q/K/V 三路完整 dx 汇入共享 y | [1,4370,3072] | 2 | `_BWRowwiseLoRA16FnBackward` 返回 L516–518 后由引擎 InputBuffer 累加，消费者见 math.py L361 |
| norm1 分支与残差分支汇入原始 x | [1,4370,3072] | 1 | x 同时进入 math.py L408、L440，两个 `_BWNormModQuantBackward` 各返回 dx |
| q/k/v/o 各自 A.grad 与 U.grad | [16,3072] 与 [3072,16] | 4×2 | 已有同 dtype 梯度时，经 L519–520 返回给各自 AccumulateGrad |
| ffn_up_gate 的 A.grad 与 U.grad | [16,3072] 与 [16384,16] | 2 | 同上 |
| ffn_down 的 A.grad 与 U.grad | [16,8192] 与 [3072,16] | 2 | 同上 |

**3 + 12 = 15** 是保留 12 个 BF16 参数梯度、每步重置 x.grad 时的可检验解释。清空参数梯度后预期只剩 3 次图内合流。若保留 x.grad、使用 FP32 主参数、改变求导范围或实际触发回退，计数和 dtype 都可能变化。逐个对照 `cleared` 与 `retained` 的 `aten::add`、`aten::add_`、设备 `CUDAFunctor_add<BFloat16>` 和 `grad.<投影>.<参数>`。以各自的 dt 求和，大张量与小梯度不能按次数均摊 0.247 ms。

## 融合决策与 QKV 探针

[独立 QKV 探针](../../../bench/hygon_bw/probe_bw_qkv_lora.py) 默认 M=4370，可用 `--m` 给多个长度。各组以分离 BF16 运算为参照，逐元素计算 FP32 乘积与 FP64 归约，分别列 Q/K/V 或总和的 cosine、相对 L2、最大绝对误差及是否完全相等。非有限值、形状或 dtype 不一致、cos 低于 `--min-cos`（默认 0.9999）即失败。合并规约改变 BF16 舍入点，cos 通过不保证逐位相同。

| 路径 | 无手写核能测的方案 | 限制与下一步 |
| --- | --- | --- |
| down | 共享 y，三块 A 按行拼为 [48,3072]，一次 [M,3072] @ [3072,48]，或 bmm | `split` 的行步长为 48，[v4 包装器](../../../library/quantization/_bw_lora_epilogue_ops.py#L86) 要求连续 [M,16]。比较预排视图、三次 contiguous、每次 cat 加 contiguous 与预排 bmm。训练更新后必须刷新权重。若拆分抵消收益，再评估直接写三块输出的 HIP `fused_qkv_lora_down` 或修改尾声读步长 |
| d_down | 拼接 H = [d_lx_q, d_lx_k, d_lx_v]，一次 H.T @ y 后切行 | 必须同时拿到三路 H。d_up 与 d_lx 各自的两端都不同，可评估分组 bmm，需计入打包和同步 |
| dx_lora | 分离 3 mm + 2 add、out 缓冲、mm + 2 addmm、bmm、一次 H @ A_cat | 只测 LoRA 项。R2 的三路尾声已各自输出基座加 LoRA 的完整 dx。若拆出 LoRA，仍须合并三路基座，不能直接认领消除两次整图 add 的收益 |
| dx_add_only | 对已就绪的三路完整 dx 测两次 add、out、stack 加 sum | out 仅复用存储。若要一次读入三路且只写一次，可评估 HIP add3 或让最后一个尾声吸收另外两路，需协调反向依赖和舍入顺序 |

`out=` 仅在无梯度微基准或受控自定义反向中使用，不能直接替换常规可微前向。参数梯度累加有跨微批语义，只有原本允许丢弃旧梯度的边界才可置空。单层输入 x 的两路合流可另评估在 norm1 反向吸收残差梯度。上述改造均未接入训练路径，微基准收益还需以完整层数值与步时复测。
