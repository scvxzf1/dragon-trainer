# Anima 28L 在海光 BW 上的非 FA2 优化与归因计划

状态：已归档（由 [native_int8_gfx936.md](../../../docs/hygon_bw/native_int8_gfx936.md) 吸收取代）。原记录状态：已完成 Wave 2（`5c971e34`）与 Wave 2.5（`0de952c6`）真卡验收，收益已基本认可，待合并（详见 §5）。

基线 `cc911805`，Linux DTK、gfx936 Wave64、BF16 激活、冻结 rocBLAS INT8 基座、普通 LoRA16、eager、无重算。图像 `B=2, T=1, S=4200, H=16 heads, D=128`，文本保留全部 512 个位置。下文 `M` 为合并 batch 后的行数。代码位置均按此工作树核对。

- **优先取证**。每层有两处投影拆分，各自都需要把梯度写回连续投影布局。最吻合的解释是反向 self QKV 和 cross KV 各一次。单凭 56 次累计无法确定来源、单次时长或可节省的时间。
- **先做低风险对照**。独立测 `CACHE_WT` 对容量的影响，再测跨层文本量化。后者只省 27 次小矩阵的行量化。融合候选先做 GELU，再做居中 LayerNorm，最后考虑改 RoPE 反向写回。
- **转引边界**。题给 `12.20 ms ×56` 按 **56 次合计 12.20 ms** 理解，`34.5 / 27.95 GiB` 按两组 reserved 理解。未取得原始 trace、桶序列和内存快照。[原生 INT8 记录](../../../docs/hygon_bw/native_int8_gfx936.md) 第 105–113 行另载 Anima A1 的 30 步 `0.72 s/step`、`27.8 / 28.1 GiB`，不能拼作同一窗口。[目标环境](../../../docs/hygon_bw/environment.md) 第 22–29 行为 `torch 2.9.0+das.opt1.dtk2604`。本地指定解释器的包元数据为 2.12.0，未获取 DAS 2.9 的 ATen 实现。下文区分仓库源码、ATen 路径推断和待测结果。

## 1. 追到产生拷贝的操作

### 1.1 代码事实

下文 `models` 指 [library/anima/models.py](../../../library/anima/models.py)，`eager` 指 [eager_fusion.py](../../../library/anima/eager_fusion.py)，`HIP` 指 [_jetfire_hip_ops.py](../../../library/quantization/_jetfire_hip_ops.py)。

| 位置 | 当前路径和可排除项 |
| --- | --- |
| `models:683–694,727–759,775,817–831` | self 用一次 `qkv_proj(x)`，`739` 展成 `[2,4200,3,16,128]` 后 `unbind(-3)`。cross Q 独立，`742–743` 将一次 `kv_proj(context)` 展成 `[2,512,2,16,128]` 后 `unbind(-3)`。这两组前向均为 view，沿 token 的 stride 分别是 6144、4096，末维 stride 均为 1。V 经过 Identity。传给分派器的是 Python 列表。 |
| `models:1396–1419,1654–1666,1707–1717,1942–1952,2033–2047` | 每块各调用一次 self 和 cross。28 层共 56 个拆分点。文本冻结只免 dContext，KV LoRA 的 dUp、dDown 仍需 dKV，参见 `HIP:504–528`。若 KV 基座、输入和适配器全冻结，无需回传该拆分。 |
| `eager:73–106`、[bw_hip_rope.py](../../../library/ops/bw_hip_rope.py) `116–128,178–216,241–271` | self V3 允许满足对齐和 stride 条件的 packed Q/K，失败时可 clone。前向分配新 YQ/YK，反向分配新 dQ/dK，均无 cat/stack。cross 只做 Q/K RMSNorm。V 仍是原投影视图，dV 的布局由上游决定。 |
| [rope.py](../../../library/ops/rope.py) `124–139,246–280,373–419` | 双半表检查用 chunk/equal。冻结 QK 权重、重复半表、BSHD、开关满足时调用 HIP，失败可回退 Triton。`276–280` 的 stack/cat 位于 GPU 快路返回之后的张量参考实现。`250` 连续化小权重，`419` 仅显式换输出布局时对 Q/K 各 contiguous 一次，Anima 未请求该转换。 |
| [attention_dispatch.py](../../../networks/attention_dispatch.py) `55–62,790–806,859–892,939–947` | dense flash 保持 BLHD，必要时转 dtype，末尾 flatten 头维。无显式 cat/stack/contiguous。非连续 flatten 可能复制，须看 clone/copy 事件。 |
| [flash_attn_hip_compat.py](../../../networks/flash_attn_hip_compat.py) `103–104,125–145,181–204,231–260,276–312` | D=128 跳过 pad。仅末维 stride 非 1 时复制 Q/K/V 或 dOut。反向分别 empty_like 并接收扩展返回的 dQ/dK/dV。没有拼接。未注册或参数不匹配会调用原 provider，不能由 Python 源码排除外部实现内部的复制。 |
| `models:508–556,747–757,1005–1016,1586–1612,2496,2690–2699` | 需防误判。若整个 QK 融合未命中，普通 split-half RoPE 的 `_rotate_half(..., False)` 对 Q 和 K **前向各 cat 一次**，chunk 的反向也可能 cat。D=128 全宽时跳过尾拼接。位置表和 padding 拼接在栈外。AdaLN 的 chunk 若需梯度会有小型拼接，按形状区分，不能按次数剔除。 |

### 1.2 PyTorch 2.9 eager 路径推断与可证伪条件

用于核查目标构建的符号为 `tools/autograd/derivatives.yaml`、`torch/csrc/autograd/FunctionsManual.cpp` 中的 `unbind_backward`、`split_backward`，`aten/src/ATen/native/TensorShape.cpp` 的 `stack`、`chunk` 和 `native/cuda/Shape.cu` 的 cat 分派及其 HIP 移植。只对普通稠密张量、全部分支有梯度讨论。算子语义无法保证特定 DTK 内核名。

| 5D 张量 t，N 为 3 或 2 | 预期反向 | 判断 |
| --- | --- | --- |
| `t.unbind(-3)` | `UnbindBackward0 → aten::stack(dim=2) → aten::cat → view`。4D 的 N 路 `[B,S,16,128]` 可沿 heads 维先合成 `[B,S,N×16,128]`，再 view 回 5D。 | 连续 dQ/dK/dV 满足批量拼接的典型布局。self 的中间态应是 `[2,4200,48,128]`，cross 是 `[2,512,32,128]`。每个 stack 可能发射零个、一个或多个目标 kernel。 |
| `t.split(1, dim=-3)` 或 `t.chunk(N, dim=-3)` 后逐个 `squeeze(-3)` | squeeze 反向恢复单例维，等分通常经 `SplitBackward0 → aten::cat`，输入变为 N 个 `[B,S,1,16,128]`。 | 仍需重排。若该构建的批量 cat 快路限 rank ≤4，5D 会改走逐片 copy 等实现。即便目标名消失也可能更慢。对原始 3D 投影按 2048 split 则仍可能命中低维 cat。 |
| `t[:, :, i]` | `SelectBackward` 加可能的 `SliceBackward`，通常分配全尺寸零梯度、写回对应切片、累加。 | 通常不经 stack/cat，代价可能变成多次清零和读写。对比反向 Event 全窗及 copy、zero、add 计数。 |

### 1.3 带宽账本与候选修复

按题给 `1345 GB/s`，十进制 MB、GB。假设数据都经过显存且每个元素恰好读写各一次。缓存、额外访存、发射和并发都会影响比较。

| 一次 BF16 合并 | 单向 B | 读 + 写 MB | 理想时间 µs |
| --- | ---: | ---: | ---: |
| self，`2×4200×3×16×128×2` | 103,219,200 | 206.4384 | 153.49 |
| cross，`2×512×2×16×128×2` | 8,388,608 | 16.777216 | 12.47 |

cross KV 单向 **8 MiB**。12 MiB 对应同长度三路，实际 cross 的 Q 长度为 4200 且独立。混合均值 `12200/56=217.86 µs`。假设各 28 次，则 `t_self + t_cross = 435.71 µs/层`，两者合计的理想时间约 165.96 µs/层、4.65 ms/28 层。即使全部时间都属于这两次重排，单纯提高拷贝带宽的理想差额也只有约 7.55 ms。若 56 次全为 self 同尺寸拷贝，均值才对应约 948 GB/s，理想差额约 3.61 ms。两种口径都不能当作实测加速。

1. 先保留 unbind。确认大头后试自定义 `autograd.Function`，前向返回原 views，反向每次新建一个连续 `[M,N,2048]`，按行、分支和列向量化 pack。按实测源 stride 取数，缺梯度分支写零。预分配加 N 次 `copy_` 仅作对照。避免复用活跃图、微批或不同流的共享缓冲，训练图中不能直接依赖 `stack(out=...)` 的自动求导。
2. 真正省流量需要改变生产者。self 可将拆分与 V3 包成一个反向边界，先分配 dQKV，V3 反向直接将 dQ/dK 写至偏移 0/2048、行距 6144 的输出，另写 dV 至 4096。现有 [bw_hip_rope.py](../../../library/ops/bw_hip_rope.py) `31–44,157–174,203–215` 只有输入 token stride，直接传非连续输出指针不成立，需新增输出寻址。独立 dV 复制仍有 68.81 MB 读写。cross 先不改，避免为 8 MiB 单独引入复杂路径。
3. `HIP:310–314,509–526` 的 dY 同时供应 LoRA 梯度和 INT8 反向。只做 pack+量化仍要保留 BF16 dY，跨 6144/4096 全行使用同一行尺度和列尺度。不得把三个独立行量化结果拼成一个。保留原投影、adapter 命名与权重格式。

### 1.4 真卡裁定步骤

在已分配且空闲的 gfx936 上检查 `hy-smi`、DTK/hipcc、可用显存和 Kineto 设备事件，记录 UUID、软件版本、HEAD、每条命令的 stdout JSONL、stderr 与退出码。使用[归因脚本](../../../bench/hygon_bw/bench_anima_cat_copy.py)，各命令分进程运行。

```bash
python bench/hygon_bw/bench_anima_cat_copy.py --help
python bench/hygon_bw/bench_anima_cat_copy.py
python bench/hygon_bw/bench_anima_cat_copy.py --case self --with-rope
python bench/hygon_bw/bench_anima_cat_copy.py --case cross --method unbind
python bench/hygon_bw/bench_anima_cat_copy.py --block-layers 1
python bench/hygon_bw/bench_anima_cat_copy.py --block-layers 28 --warmup 1 --iters 1
```

- 前四条覆盖帮助、四种拆分及真实 V3。微基准使用独立连续 BF16 上游梯度，校验各路梯度写回相等。V3 直接调用原生接口，检查 Q/K 新存储和 V 原视图。cross 微基准只拆 KV。默认预热 3 次、计时 5 次，可用 `--warmup`、`--iters` 调整。以 `timing.samples.backward` 原值、中位数和总体标准差比较，另看 total。Event 间隔可能包含主机发射空隙。
- 最后两条独立复用 [INT8 基准](../../../bench/hygon_bw/bench_anima_bw_int8.py) `55–73,99–155` 的真实 Block、权重打包、LoRA16 与输入，显式重开 norm/act/rope、V3、WT 和 dense flash。合成权重，固定文本，无 optimizer。先过单层再按余量决定 28 层，profile 额外持有张量可能提高峰值。OOM、缺失内核、未激活目标 provider 或梯度错误时停下记录失败。28 层短窗只做计数。
- 计时外只采一次前反向。CPU/CUDA activities、`record_shapes`、`with_stack` 配合仅采样期的 `TorchDispatchMode` 补齐 TensorList。每条 `copy` 记录直接关联内核、`duration_us`、由内到外的 `cpu_parents`、可用的 Python 栈及逻辑 `join` 的输入形状、stride、维度和输出形状。`stack_view_inputs` 是可见的 view 操作数，不能把逻辑 5D 输出冒充底层 cat 的物理形状。CPU 事件嵌套或重复时，以 `triggering_cpu_calls` 计触发调用，以设备事件计内核。禁止父子 time_total 重复相加。
- `profile` 分列所有 CatArray 和 `_contig`。用直接关联核对设备事件，缺失时尝试 Kineto correlation id，不按相邻时间猜测。无设备事件、缺失关联、形状标记或 V3 数量异常须检查错误或 `attribution_complete=false`。脚本退出 0 仅代表采样检查通过。比较 `kernel_us` 各组总和，另用 `copy` 行看分布。
- **归属判据**。28 层同一 VJP 中必须有 56 个 contig，前向为 0，`contig_unbind_backward` 为 self 28、cross 28。按前向 unbind 的 sequence 与反向父节点匹配每层，`one_contig_per_unbind_per_block=true` 才支持每层各一个。缺 sequence 只能给总数。若只见 self，则按 `forward_unbind`、`cpu_id` 和 phase 区分同次 stack 多发射、两次反向或前向 RoPE。若 `rope_kernel_v3` 未命中先查回退。最终须与原训练同配置单步 trace 对比，合成 Block 不能单独证明历史窗口。

## 2. 在块栈外共享 cross 文本量化

### 2.1 身份、版本和作用域

[训练入口](../../../library/anima/noise_target.py) `122–144,170–205` 先准备条件，再调用 Anima。`models:2846–2902` 的 adapter 输出可能被就地清零，缓存分支直接引用原文本。另一路 `2652–2659` 也可能先清零。两处都在栈前。`2713–2723` 的池化只读，`2746–2751` 保留 padding sinks。应在 `2775–2782` 使用处理完的 `crossattn_emb`。

`models:2570–2599` 改动的是图像的梯度标志及逐层时间条件。循环中的 `crossattn_emb` 没有重新绑定。普通 eager 的 `1910–1918 → 1772–1774 → 1712–1717 → 775 → 742` 原样传递，`HIP:455–472` 只读输入。标准无重算、无第三方 hook 路径可推导 28 次收到同一对象且版本不变。该结论不涵盖自定义原地操作、裸指针写入、重算或 offload。验收时在栈入口和每个 KV 投影前记录 `id(x), x.data_ptr(), x.shape, x.stride(), x._version`，再核对退出版本，勿在计时窗挂 hook。

- `HIP:198–210` 的 `_prequant_key` 明确拒绝 `x.ndim not in (2, 3)`、非连续、非 BF16、空、inference tensor 和负视图。键为 `(device, data_ptr, shape, _version)`，未比较 Python id。不同形状的同址 view 不匹配。普通 PyTorch 原地修改会使旧键失效，未递增版本的外部写入不受保护。
- `HIP:213–234` 对无效键直接 yield，**给 5D 输入建立作用域会静默不命中**。有效键要求同设备连续 INT8 `[M,K]` 和 FP32 `[M]`。线程局部只有一个 slot，内层暂时遮住外层，finally 恢复。生产量化结果与建立作用域之间也要验证版本，否则可能用更新后的键登记旧码。保持同流、短生命周期，禁止跨批次缓存。
- `HIP:237–250` 的 `bw_qkv_prequant` 还要求 ROCm GPU、K 被 8 整除、M≥17、未命中已有 slot、开关和原生库可用。该函数**调用时即量化**，判断条件必须在调用前。普通基座的 `356–357,279` 与 LoRA16 的 `456–472,482` 都按原始 x 查键。保留 BF16 激活给 LoRA，不能只交付 INT8 码。
- `models:1441–1452,1776–1785,1831–1908` 有多种重算。外层 slot 在 backward 重放时已退出，不能承诺重算仍共享，且部分路径可能重新物化输入。仅 MLP 重算理论上不重放 KV，首版仍统一绕过所有重算及 swap。普通 eval tensor 可能有版本，`is_inference()` 不能代替训练判定，详见第 4 节。

### 2.2 收益上限与最小 diff

[jetfire_bw_kernels.hip](../../../library/quantization/csrc/hip/jetfire_bw_kernels.hip) `42–63,90–118,492–501` 对 K=1024 使用 256 线程单遍行量化。每次读 BF16、写 INT8 和行尺度，理想流量 `1024×1024×3 + 1024×4 = 3,149,824 B`。文本每批额外持有约 1.004 MiB 的码和尺度。27 次共 85.05 MB，按峰值带宽折合 **63.23 µs**，这是纯传输理想用时。若每次实测为 5/10/20 µs，毛节省上限分别为 135/270/540 µs，扣除查键、作用域和原有重叠后更低。相对 720 ms 仅作量级参照，三档均不足 0.1%。真正的上限是同窗重复量化的实测耗时，不能用峰值带宽反推上限。

以下 `plan` 来自第 4 节的训练门控。`DRAGON_BW_ANIMA_SHARE_CONTEXT=1` 为拟新增的显式开关，另需已有 `DRAGON_BW_HIP_SHARE_QKV_QUANT=1`。两个 launcher 档位都会重写后者为 0。在独立进程中先 `source scripts/hygon_bw/hygon_bw_env.sh anima`，再设两个变量并直调等效 `train.py`，不要再次 source。集成时可在 profile 组装处仅为显式 opt-in 的 anima 放开对应值。

```diff
@@ Anima.forward_mini_train_dit  (models:2775–2782)
-        with sdpa_scope:
+        text_scope = nullcontext()
+        if not torch.compiler.is_compiling() and plan_allows(self, "context"):
+            from library.quantization._jetfire_hip_ops import bw_qkv_prequant
+            if eligible_context(self, crossattn_emb):
+                text_scope = bw_qkv_prequant(crossattn_emb)
+        with sdpa_scope, text_scope:
             x_B_T_H_W_D = self._run_blocks(
```

`eligible_context` 限冻结、连续、有效键的 `[B,512,1024]`，逐层确认至少两个同设备原生 KV 消费者，目标臂须满 28 层。用实际 `_bw_i8_backend`、`_bw_i8_weight` 和权重形状确认，不能只看环境变量。验证按形状统计 `bw_quantize_rowwise` 与 `_shared_prequant_for` 命中。目标为文本量化 28→1、KV 消费者命中 28、KV GEMM 仍 28。只开此项时七投影前向独立量化 196→169，冻结文本的基座 dX 量化仍为 168。按 `_int_mm` 形状及调用点复核，不混入其他模型组件。

## 3. reserved 差额与常驻权重

### 3.1 启动脚本与分配器

- [run_anima_bw_opt.sh](../../../scripts/hygon_bw/run_anima_bw_opt.sh) `6–22` 默认 `MODE=speed` → `anima`，`MODE=gckpt` → `anima-gckpt` 并追加 `--gradient_checkpointing`。默认 BS=2、main_blocks、双向 INT8、norm/act/rope。[hygon_bw_env.sh](../../../scripts/hygon_bw/hygon_bw_env.sh) `4–23,34–54,133–156` 设 rocBLAS、V3、v4_lds16。Anima 的共享 QKV、MOSS norm_quant、独立 HIP residual、SiTU 均为 0。TLORA=1 会关 LoRA16 融合，脚本只提示确认 eager，仍需核对合并配置。
- **speed 固定 wt=1**。预先设 `CACHE_WT=0` 或 `DRAGON_BW_INT8_CACHE_WT=0` 都会被覆盖。只有 gckpt 读取 `CACHE_WT`，优先于继承的原生开关，干净环境默认 1，校验 0/1。隔离 WT 变量时取 `--dry-run` 的同一训练命令，分别在新进程 source 同一 profile 后覆盖 `DRAGON_BW_INT8_CACHE_WT=0/1` 再直接运行。不要把 speed 与 gckpt 的差值归给 WT。
- 两脚本都未设置 `ANIMA_EXPANDABLE_SEGMENTS`。[train.py](../../../train.py) `6–14` 在导入 torch 前调用 [allocator.py](../../../library/runtime/allocator.py) `12–15,38–64`。Linux 上 `0/false` 可禁默认注入，有任一 allocator 配置或识别为 HIP 也跳过。设 `1` 无法强制在 BW 开启。[bootstrap_helpers.py](../../../library/training/bootstrap_helpers.py) `27–48` 在 HIP 下还会剔除 `PYTORCH_CUDA_ALLOC_CONF`、`PYTORCH_ALLOC_CONF` 中的 `expandable_segments:True`，未处理 `PYTORCH_HIP_ALLOC_CONF`。不建议绕过保护，也不能把无告警当作启用证据。

### 3.2 七投影的字节账

`models:591–593,683–693,1396–1419,1943–1947` 给出每层 (K,N)。下表不含 LoRA、激活、临时张量、优化器、栈外模块与分配器对齐。

| 投影 | (K,N) | 每层一份 INT8 |
| --- | --- | ---: |
| self QKV、输出 | (2048,6144)、(2048,2048) | 12 + 4 MiB |
| cross Q、KV、输出 | (2048,2048)、(1024,4096)、(2048,2048) | 4 + 4 + 4 MiB |
| MLP 上、下投影 | (2048,8192)、(8192,2048) | 16 + 16 MiB |

`HIP:161–178,304–314,397–424,652–686` 在打包时创建连续 `[K,N]`，WT=1 额外注册连续 `[N,K]`，关闭时 dX 用转置 view。每层 60 MiB，28×7=196 个投影。原 BF16 共 3360 MiB。每份 INT8 共 1680 MiB，即 1.640625 GiB。行尺度只存一次，`28×26624×4 B=2.84375 MiB`。因此 WT=0 约 1.6434 GiB，WT=1 两份权重合计 3.28125 GiB，加尺度约 **3.2840 GiB**。关闭 WT 理论只回收 1.640625 GiB 常驻量。若文本一直冻结，单独略过 28 个 KV 转置副本可另测 112 MiB，须保留后续需 dContext 时的转置 view 回退。

### 3.3 判别碎片

`34.5 − 27.95 = 6.55 GiB` 只是 reserved 差额。相同 WT 档的常驻副本是共同项。reserved 包含活跃分配和可复用缓存，单凭两峰值无法把差额全归为碎片，尤其不能相减两个不同时间的 allocated/reserved 峰值。

1. 同卡、同权重和训练参数、同预热、同 batch/步数、同 WT，各进程独立测固定 4200、固定 4032、两桶交替及同一变长序列按桶分组。保留原生长度和每步桶次序。单独再做 WT=0/1 交叉对照，保持 checkpoint 一致。
2. 打包后、首个优化器步后、每次换桶前后和稳态步末，在相同同步点采 `memory_stats()` 的 `allocated_bytes.all.current`、`reserved_bytes.all.current`、`active_bytes.all.current`、`inactive_split_bytes.all.current`、`num_alloc_retries`、`num_ooms`，另列统一窗口峰值和整卡占用。DTK 未暴露字段记为缺失。有支持时比较 `memory_snapshot()` 的 segment、空闲块大小、邻接活跃块和等待其他 stream 的块。
3. 若活跃量相近且换桶后不可合并空闲块及重试同步增加，才支持碎片假设。若主要是可释放整段，优先评估桶顺序与容量余量。诊断进程可在固定边界单次清空空闲缓存后重测，勿在训练热环逐步清理。先试 WT=0，再评估重算的步时代价。分桶调度会改变训练顺序，不能直接改默认值。

## 4. Anima 训练专用的 GELU 和居中 LayerNorm 接线

以下是函数级草案。新增帮助函数名与开关均为提案，当前没有这两个融合核。优先复用 [norm_mod.py](../../../library/ops/norm_mod.py) 的居中前反向，以及现有 HIP 行量化和预量化消费契约。保持公开 forward 参数、权重布局、adapter 路由和注意力调用不变。

### 4.1 只在目标训练调用内启用

容易漏掉的条件是 **无重算训练可能让冻结的 DiT 保持 eval**。[bootstrap.py](../../../library/training/bootstrap.py) `975–999` 仅在重算或 split_attention 时调用 `unet.train()`，普通速度档调用 `unet.eval()`。[LoRA 网络](../../../networks/lora_anima/network.py) `318–322` 独立进入 train。`HIP:544–567,574–606` 用适配器的 training、enabled、merge 和动态 mask 条件保护融合，单看 `block.training` 会错过目标臂。也不能仅用 grad enabled 代替训练身份。

建议在 [noise_target.py](../../../library/anima/noise_target.py) `170–205` 的已缓存文本主调用加一个私有训练作用域。只包 `197–200`，不覆盖额外前向、adapter 现算、验证与采样。[flow_step.py](../../../library/training/flow_step.py) `111–118,196–199` 提供 `context.is_train` 并设置梯度模式。显式 eval 调用、适配器 eval、no_grad 和 inference_mode 一律走原路径。保留训练器对冻结基座的模式选择。

```diff
@@ forward_anima_velocity  (noise_target.py:197–200)
-        prediction = anima(
-            noisy_5d, timesteps, forward.crossattn_emb,
-            padding_mask=padding_mask, **forward.kw,
-        )
+        with bw_train_scope(context, anima):
+            prediction = anima(
+                noisy_5d, timesteps, forward.crossattn_emb,
+                padding_mask=padding_mask, **forward.kw,
+            )
```

`bw_train_scope` 在 `eager_fusion.py` 旁实现，未启用时返回 `nullcontext()`。通过私有 `ContextVar` 传递本次调用允许的模块身份和功能集合，不在模型保存激活或码，退出时 finally reset。生产接线需满足以下全部门控。

1. 拟新增 `DRAGON_BW_ANIMA_GELU_QUANT=1`、`DRAGON_BW_ANIMA_LN_QUANT=1`、`DRAGON_BW_ANIMA_SHARE_CONTEXT=1` 各自独立，未设或其他值均关闭。GELU 还要求 `act_fusion_enabled()`，LN 要求 `norm_fusion_enabled()`，文本开关见第 2 节。默认启动档不自动启用。
2. 先短路 `torch.compiler.is_compiling()`，再查开关及 scope，禁用 torch_compile、图捕获、swap、PP、所有 checkpoint、`fp32_residual`、`use_fp32`、peak probe、forward 覆写或相关 hooks。检查 `models:2393–2404` 的 `_anima_compile_base_forward`，即使栈外仍在 eager 也要识别已编译块。不得改现有 tuple Jetfire 分支。新核和 HIP 依赖在通过门控后惰性加载。
3. 限单卡 gfx936 Wave64、`base_compute=w8a8_jetfire`、`mode=bidirectional_int8`、`main_blocks`、rocBLAS、BF16 激活、普通单 LoRA16。检查 `context.is_train`、grad enabled、非 inference、解包后网络和目标适配器均 training、enabled 且未 merge。排除 `use_timestep_mask`、T-LoRA、路由、dropout、通道缩放和非标准包装。纯 BF16 基座、NVIDIA CUDA 和未知状态直接回退。
4. [jetfire_wiring.py](../../../library/quantization/jetfire_wiring.py) `259–274` 已从 network/cfg 传递 `use_timestep_mask`。`HIP:647–678` 在 T-LoRA 下仍可打包基座，因此只认 `_bw_i8_weight` 不足。建议在 `HIP:663–667` 确认普通融合安装成功后，仅为 opt-in Anima 保存 layer → adapter 的弱引用及绑定 forward 身份。每次训练主调用校验映射，沿用原有拒绝条件，禁止每个 forward 重跑含 `.item()` 的打包检查。不支持的投影原样调用，不能绕开 `layer(...)`。

### 4.2 统一 3D 消费点

采用只在无 hooks、无 checkpoint 的私有分支中传递的 `BWRows` 数据类，不能是 tuple 或 NamedTuple。原 tuple 会走 `models:615–617,733–735` 的另一套协议。字段为 `y3, q, s, key, target, grid`，其中 grid 是原始 5D shape 或 None。每次仅绑定紧随其后的一个 Linear，`y3` 必须是 autograd.Function 返回的可微 BF16 张量。生产时预检布局，拒绝需要复制的 view。以下为帮助函数伪码。

```python
def make_rows(layer, y3, q, s, grid=None):
    key = _prequant_key(y3)
    if y3.ndim != 3 or key is None:
        raise RuntimeError("invalid fused BW activation")
    return BWRows(y3, q, s, key, layer, grid)

def project_rows(layer, rows):
    y3 = rows.y3
    if layer is not rows.target or _prequant_key(y3) != rows.key:
        return layer(y3)  # 当前值重新量化，禁止登记旧码
    with shared_bw_prequant(y3, rows.q, rows.s):
        return layer(y3)
```

`x_B_T_H_W_D` 在 `models:1627` 是 5D。限定连续、T=1，将它 view 成 `[B,H×W,2048]` 后进入生产核。**登记和 Linear 必须用同一个 y3**。把 5D 交给 Linear 后再指望其内部 reshape 命中无效，`HIP:357,472` 查的是原 x。2D 和 3D 也不能混登。生产前检查设备、dtype、对齐、形状、版本和核可用性。校验失败走原分支，发射后错误需显式上报，不能重跑带副作用的 Linear。

```diff
@@ Attention.compute_qkv  (models:733–743)
-        if isinstance(x, tuple):
+        if not torch.compiler.is_compiling() and isinstance(x, BWRows):
+            projected = project_rows(self.qkv_proj if self.is_selfattn else self.q_proj, x)
+        elif isinstance(x, tuple):
             from library.quantization.jetfire_fused_wiring import project
             projected = project(self.qkv_proj if self.is_selfattn else self.q_proj, x)
         else:
             projected = self.qkv_proj(x) if self.is_selfattn else self.q_proj(x)
```

保持 `738–759` 原样。self 的 context 形参未用，cross 的 context 始终是原文本。**在 cross 的 Q 返回时必须退出内层 slot**，随后 `742` 的 `kv_proj(context)` 才能看见外层文本码。把内层 scope 包在整个 `self.cross_attn(...)` 外会遮住文本 slot，导致重复量化。若模块依赖 Tensor hooks 或有自定义 forward，禁止创建载体。

### 4.3 GELU + quant，消费点为 MLP layer2

`models:589–594,610–627` 使用 `nn.GELU()` 的默认 exact 语义，普通路径没有消费 act 融合开关。保留已有 Jetfire 和 layer1 checkpoint 优先级。仅在下列新分支用 3D Linear，返回前恢复原 5D，使 `models:1795–1797` 的 residual 不发生错误广播。

```diff
@@ GPT2FeedForward.forward  (models:614–627)
         if fuse and (getattr(self, "_jetfire_fused_enabled", False) or isinstance(x, tuple)):
             from library.quantization.jetfire_fused_wiring import anima_mlp
             return anima_mlp(self, x)
+        if (not torch.compiler.is_compiling() and fuse and not self.layer1_checkpointing
+                and (isinstance(x, BWRows) or plan_allows(self, "gelu"))):
+            return bw_mlp(self, x)
         if self.training and self.layer1_checkpointing:
```

```python
def bw_mlp(mlp, x):
    if isinstance(x, BWRows):  # 来自居中 LN
        grid = x.grid
        h = project_rows(mlp.layer1, x)
    else:
        grid = x.shape
        h = mlp.layer1(x)  # 仅开 GELU 时保留原 layer1 调用
    act = try_gelu_quant(mlp, h)  # 不满足条件返回 None，不能重复执行 layer1
    if act is None:
        out = mlp.layer2(mlp.activation(h))
    else:
        out = project_rows(mlp.layer2, act)
    return out.view(grid)
```

`try_gelu_quant` 先检查 GELU 开关、原生 layer2、`type(activation) is nn.GELU`、`approximate=="none"`、无 hooks 和有效布局。把 h view 到 `[B,S,8192]`。新 HIP Function 一次生成 exact GELU 的 BF16 Y、INT8 Q 和 FP32 s。先用 `0.5*h*(1+erf(h/sqrt(2)))`，按原算子舍入为 BF16 后再做行量化。保存 h，Q/s 标为不可微，反向用 `torch.ops.aten.gelu_backward.default(dy, h, approximate="none")`，沿 view 自动还原形状。无需 SiTU、tanh 或新增直通梯度。

两种生产核都须与 `jetfire_bw_kernels.hip:90–118` 一致。对**已舍入的 Y** 求行绝对最大值 a，正值行 `s=a/127, inv=127/a`，零行 s、inv 与码均为 0。按 FP32 `rintf(Y*inv)` 舍入并截至 [-127,127]。Q/s 分别是连续 `[M,K]`、`[M]`。保留 BF16 Y 用于 `HIP:461–464,512–514` 的 LoRA down 与梯度。仅省去量化对 Y 的一次回读，理论流量 `137.63 MB/层`，28 层约 3.85 GB，峰值带宽折合 2.87 ms。寄存器压力、额外归约和 exact GELU 的实现可能抵消收益。

### 4.4 居中 LayerNorm + mod + quant，保留已融合的 residual

`models:1396–1419` 三处都是无仿射、eps=1e-6 的 LayerNorm。[bw_hip_norm_quant.py](../../../library/ops/bw_hip_norm_quant.py) `123–140,154–176` 限 2D/3D 且使用 RMS，`weight=None` 仅取消增益。`norm_mod.py:329–381` 的冻结反向也按 RMS 处理。不能通过打开 MOSS 开关复用。建议给现有居中 Triton fwd 加可选行量化尾部，或实现同契约的独立 HIP fwd，先复用现成居中 bwd。

| group | 生产位置 | 紧邻的消费者 |
| --- | --- | --- |
| `qkv` | `models:1632–1642,1654–1666` 的独立调制 | self `qkv_proj` |
| `cross` | `1678–1682` 的 self residual + 下一 LN，只有返回 None 才走 `1707–1711` | cross `q_proj`，文本仍交给另一个 slot |
| `mlp` | `1727–1731` 的 cross residual + 下一 LN，只有返回 None 才走 `1756–1759` | `mlp.layer1`，保存 grid 用于恢复输出 |

```diff
@@ Block._forward_to_mlp._adaln_fn  (models:1632–1642)
             if fuse and getattr(self, f"_jetfire_{group}_ok", False):
                 from library.quantization.jetfire_fused_wiring import anima_norm
                 return anima_norm(self, _x, _norm_layer, _scale, _shift, group)
+            if not bypass and not torch.compiler.is_compiling() and plan_allows(self, "ln"):
+                rows = try_ln_rows(self, group, _x, _norm_layer,
+                                   _scale[:, 0, 0, 0], _shift[:, 0, 0, 0])
+                if rows is not None:
+                    return rows
             from library.anima.eager_fusion import layernorm_mod

@@ residual_gate_norm_mod  (eager:44–58，原有拒绝条件全部保留)
         return block._gated_residual_add(x, gate, branch), None
+    if not torch.compiler.is_compiling() and plan_allows(block, "ln"):
+        pair = try_ln_rows(block, group, x, norm, scale[:, 0], shift[:, 0],
+                           branch=branch, gate=gate[:, 0, 0, 0])
+        if pair is not None:
+            return pair
     x_next, normalized = fused_residual_gate_norm_mod(
```

- `try_ln_rows` 沿用 `eager:22–41` 的 `_can_modulate`，检查目标投影已打包，x/branch 同形同 dtype，B、T=1、K=2048，scale/shift/gate 规整为连续 `[B,K]`，注意 chunk 后的 stride。独立路径输入调制是 5D，组合路径是 `[B,1,K]`。目标映射严格限定表内三项。缺少组合核时返回 None，原组合逻辑继续执行，避免为了命中量化拆掉现有 residual 融合。
- 独立核返回 `(y3,q,s)`，包装为 `make_rows(target,y3,q,s,x.shape)`。组合核在 `x3=x.view(B,-1,K)`、同形 branch 上返回 `(x_next3,y3,q,s)`，外层返回 `(x_next3.view_as(x), rows)`。不让程序再做一次 residual。MLP 尾部的 `models:1795–1797` 保持不变。
- 对齐 `norm_mod.py:35–69` 的舍入位置。组合时先 `r=bf16(fp32(x)+fp32(gate)*fp32(branch))`，独立时 r=x。按行 FP32 计算 `μ=mean(r)`、`inv=rsqrt(mean((r−μ)²)+eps)`、`z=(r−μ)*inv`，输出 `Y=bf16(z*(1+scale)+shift)` 后再量化。保存 FP32 `stats[M,2]=[inv,μ]`、r、scale，按需保存 gate/branch。只有 Y 和可选的 r 参与求导。
- 对齐 `norm_mod.py:72–130,253–262,273–326,486–546,567–575,595–618` 的梯度契约。令 `u=dY*(1+scale)`，`dr=inv*(u−mean(u)−z*mean(u*z))+dX_next`。缺失的输出梯度按零处理。dX=dr，dBranch=dr×gate，dGate=Σ(dr×branch)，dScale=Σ(dY×z)，dShift=ΣdY，按样本跨 token 做 FP32 求和并还原输入形状和 dtype。新 Function 要标记 Q/s 不可微，不能直接把多输出接到旧的单输出 backward。首版若只支持冻结调制，凡 scale、shift 或 gate 需要梯度均回退。
- 每个归一化点省一次 `8400×2048×2=34.4064 MB` 的 Y 回读。三处共 84 次，峰值带宽折合约 2.15 ms/步。只改 `_adaln_fn` 通常只覆盖 self 的 28 次。

### 4.5 集成验收与回滚

1. 分臂固定权重、输入、dY、种子、桶序列、WT 和无重算，分别比较原生 BW、仅文本、仅 GELU、仅 self LN、三个 LN 和组合。对照既有 BF16 与未融合 BW，先逐点核对 BF16 Y、重复量化所得 Q/s、前向和 dX、各 LoRA up/down 梯度、残差及调制梯度。纯共享和 pack 要求逐位相等。新核以原 Y 重量化作为精确对照，码差和尺度最大绝对差目标均为 0。另报对原始算子的最大绝对误差和余弦，超差不自动放宽。覆盖零行、舍入边界、非零均值、4032/4200、版本变化、嵌套作用域和异常退出。
2. 生产调用核对每个形状的原生独立量化数。若四个图像生产点全部命中，前向 196−112=84，再共享文本为 57（56 次输出投影加 1 次文本）。投影 GEMM 数、梯度数不变。禁用开关、纯 BF16、CUDA、compile、T-LoRA、验证、推理、重算各臂要求新增核零命中，原逻辑及动态 mask 不变。单独检查训练后 eval 再恢复训练。
3. 真实 `train.py` 配对复核完整步时、波动、有效更新、loss、allocated/reserved 峰值和整卡占用。性能接受条件是收益超过同窗 A/A 噪声且满足数值与显存预算。退出码、内核命中和训练效果分别裁定。回滚只需关闭新增开关并重启进程。

## 5. 真卡实测收口（Wave 2 + Wave 2.5，`gfx936` / DTK 26.04）

历史归档日志标识：`20270101_anima_w2_5c971e34`（`312K`）与 `20270101_anima_w25_0de952c6`（`192K`）。

### 5.1 微基准与单层实锤结果

- **`CatArrayBatchedCopy_contig ×56` 归因与消除**：
  - `bench_anima_cat_copy.py --block-layers 1`（真实 Block + FA2 + INT8 + LoRA16 + `rope_v3`）：修正前 `unbind(-3)` 为 `cat=2, contig=2`（`self=393.8 µs/层`、`cross=43.7 µs/层`，合计 `≈12.25 ms/28L`），`bwd=16113.0 µs`；改为 `chunk(N, -3) + squeeze(-3)`（`0de952c6`）后为 **`cat=0, contig=0`**，`bwd=15945.4 µs`（**`−167.6 µs/层` ≈ `−4.69 ms/28L`**）。
  - 独立 `self` + `rope_v3` 微基准：`unbind 648.2 µs` → `split 475.4 µs` / **`chunk 474.1 µs`**；`slice 1211.0 µs`（淘汰）。
- **`GELU + rowwise INT8 quant`**（`M=8400, K=8192`）：
  - **逐位精确**：`y_bitwise_equal=True, q_y_max_diff=0, s_y_max_abs_err=0.0, dx_vs_torch_max_abs_err=0.0`。
  - `fwd`（`threads=256, emit_y=True`）：`0.757 → 0.702 ms`（**`−1.54 ms/28L`**）；HIP `bwd 0.828 ms` 微慢于 PyTorch `0.818 ms`，故 Wave 2.5 切回 `torch.ops.aten.gelu_backward.default`。
- **居中 `LayerNorm + mod + quant` 混合路径**（`D=2048`）：
  - 原版 HIP `fwd` 全面胜出：`M=4200` `0.084/0.208 ms`（**`2.48×`**）、`res 0.099/0.239 ms`（**`2.42×`**）；`M=8400` `0.132/0.210 ms`（`1.58×`）、`res 0.172/0.237 ms`（`1.38×`）。
  - 但原版 HIP `bwd` 在 `M=8400` 慢于 Triton（`0.148/0.222 ms` vs `0.104/0.149 ms`），在 `trn=1` 更因 `atomicAdd` 竞争退化至 `1.383/1.924 ms` vs `0.310/0.534 ms`（`0.22–0.28×`）。
  - Wave 2.5 改为混合反向（`rows <= 4224 && frozen` 走 HIP，其余走 Triton `_norm_mod_bwd_dx`）：对比 **不含 quant 的 Triton**，`M=4200` 为 `plain 0.329 vs 0.401 ms`、`res 0.394 vs 0.494 ms`；`M=8400` 为 `plain 0.410 vs 0.403 ms`、`res 0.473 vs 0.491 ms`。

### 5.2 真实 28L Anima `train.py`（`bs=2`, `kayou_42`）

| 阶段 / 实验臂 | `recent_s_per_step` 均值 | 显存 (`alloc / res`) | `avr_loss` | 备注 |
| --- | ---: | ---: | ---: | --- |
| Wave 2 `A0_ctrl`（25 步，`unbind`） | `0.729 s` | `27.7 / 34.5 GiB` | `0.154` | 全关基线（`fused_r16=196`） |
| Wave 2 `A1_gelu_q`（25 步） | `0.721 s` | `27.7 / 34.5 GiB` | `0.154` | 逐位精确 |
| Wave 2 `A2_ln_q`（25 步，旧 HIP bwd） | `0.738 s` | `27.7 / 34.5 GiB` | `0.154` | `M=8400` 慢反向 `+9 ms` |
| Wave 2 `A3_gelu_ln_q`（25 步） | `0.719 s` | `27.7 / 34.5 GiB` | `0.154` | 零抖动 |
| Wave 2 `A4_all_ctx_share`（25 步） | `0.721 s` | `27.7 / 34.5 GiB` | `0.154` | 文本共享无额外收益 |
| Wave 2.5 `W25_chunk_only`（30 步） | **`0.719 s`** | `27.7 / 34.5 GiB` | `0.164` | 零开关、零风险 `−10 ms` |
| Wave 2.5 `W25_gelu_q`（30 步） | **`0.719 s`** | `27.7 / 34.5 GiB` | `0.164` | ATen 反向 |
| Wave 2.5 `W25_ln_q`（30 步，混合反向） | **`0.718 s`** | `27.7 / 34.5 GiB` | `0.164` | 救回旧 `A2` **`−20 ms`** |
| Wave 2.5 `W25_gelu_ln_q`（30 步） | **`0.719 s`** | `27.7 / 34.5 GiB` | `0.164` | `steps 5..30` 墙钟最快（`0.720 s/it`） |

*口径说明*：25 步与 30 步窗口末尾对应不同 epoch，故 `0.154` 与 `0.164` 不跨窗直比；同窗内各臂 loss 精确到 3 位小数一致。`bs=2` 下 `FA2`（`44.5%`）+ `_int_mm`（`17.6%`）+ `LoRA16 v4`（`8.9%`）+ `BF16 GEMM`（`6.4%`）占整步 `77.4%`，常规非 FA2 优化已近上限。

### 5.3 待后续验证项

- `W25_gelu_ln_q` 在 `bs=1`（`M=4200`）下的真实 `train.py` 收益（微基准估算 `+13 ms/28L`）。
- 变长分桶 `reserved=34.5 GiB` vs 单桶 `27.95 GiB` 的碎片诊断与 `0de952c6` 千步收敛复核。
- 若需继续大幅提速，下一大项为 `FA2 dK/dV`（`153.16 ms / 22.9%`）或 `torch_compile` 整图化（需将 `ctypes` 调用包为 `custom_op`）。
