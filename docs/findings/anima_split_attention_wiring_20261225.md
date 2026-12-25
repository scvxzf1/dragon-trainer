# Anima 选择性重算缓存自注意力

状态：2026-12-24 CPU L1 接线通过。2026-12-25 SM86 L3 三组 Flash SDPA 复用、有限性与显存通过，三组均未连续两轮达到步时门槛。逐位复核与长训待验收。文件名沿用 Track D 编号。

基线 `codex/anima-split-attention@995bc17e`。在原训练 TOML 中设置以下字段，或在关闭全重算、编译和换块的配置上追加 `--selective_checkpoint split_attention --attn_mode torch`。默认仍为 `off`。WebUI 在「选择性重算」中选择「缓存自注意力」。

```toml
model_family = "anima"
selective_checkpoint = "split_attention"
gradient_checkpointing = false
attn_mode = "torch"
blocks_to_swap = 0
auto_block_swap = false
torch_compile = false
```

## 依据和接线

[历史记录](jetfire_wave12_ga102_20261212.md) §16 的 28 层、896×1200、4200 token、双融合 SM86 CUDA Graph 实验中，完整重算为 656.72 / 657.66 ms，Down 免重算为 630.12 / 629.88 ms，叠加缓存自注意力为 590.22 / 590.36 ms。最后一组相对完整重算的 eager 峰值增加 457.67 MiB。回放窗口内优化器更新为零。§17–18 的 Down 免重算整步对照有波动。以上数据来自历史实验，本次只执行 CPU 测试。

- 现有 `off`、`every_other`、`mlp_only`、`mlp_layer1_only`、`adapter_aware` 与三种 `peak_blocks_*` 的选择入口在 [Anima 模型](../../library/anima/models.py) 的 `enable_selective_checkpointing`。`adapter_aware` 按投影规模保存小型 adapter/router 结果。新增枚举复用同一开关和非重入 checkpoint，每块独立缓存，`selective_checkpoint_blocks` 仍只控制定点模式。
- [CLI](../../library/training/cli_args.py) 的 choices 由 [schema](../../library/config/schema.py) 动态读取。[模型族注册表](../../library/models/family_registry.py)、[兼容矩阵](../../library/training/compat_matrix.py)、WebUI 选项、能力表、字段帮助和中文错误同步更新。现有 `model_loading._load_anima_dit` 负责启用选择性模式。[训练准备](../../library/training/bootstrap.py) 在该模式下调用 `unet.train()`，确保全重算开关关闭时仍能进入训练分支。
- [回放脚本](../../scripts/quantization/bench_jetfire_anima_replay.py) 的 `_attention_policy` 仅按 CUDA Flash SDPA 和 Q/K 等长匹配。[正式策略](../../library/anima/selective_checkpoint.py) 用 `create_selective_checkpoint_contexts` 为每次 checkpoint 创建一对模式，通过 `ContextVar` 绑定当前前向或重算，在退出及异常时重置。只有 `self_attn` 调用 [dispatch_attention](../../networks/attention_dispatch.py) 时进入模式。等长 cross-attention 仍重算，保留所有文本 padding。命中算子返回 `MUST_SAVE`，缓存整个返回结构（包括反向需要的辅助张量），其余算子采用 `PREFER_RECOMPUTE`。
- 普通 BF16、Jetfire 单开 DiT `auto` 及 Down 不满足分拆条件时，`Block.forward` 将 `context_fn` 传给 `torch_checkpoint(self._forward, ...)`。[Jetfire 打包](../../library/quantization/jetfire_wiring.py) 允许新模式参与既有 Down 优化。[checkpoint_anima_down](../../library/quantization/jetfire_fused_wiring.py) 在 `_anima_down_prefix` 上使用同一策略。二者均为 `use_reentrant=False`，关闭新模式后的普通完整重算与 Down 分拆调用均省略 `context_fn`。评估和无梯度前向跳过缓存。
- `can_defer_anima_down` 仍要求原生 CUDA、BF16、常驻双向 K32/E8M0、FP32 dY、关闭 SR、非线性融合和可用的单 LoRA Down。K128、`use_fp32`、`fp32_residual`、`debug_finite_checks`、算子探针、MLP hook 或嵌套 MLP/layer1 重算阻止 Down 分拆。切换到新模式会先清除旧 MLP/layer1 模式。可训练末端门控在前缀内执行完整 MLP，避免多存门控分支。上述 Down 回退均保留自注意力缓存。具体条件见 [Jetfire 说明](../experimental/jetfire-triton-m23.md)。

## 后端与边界

| 路径 | 处理方式 | 证据 |
| --- | --- | --- |
| `torch`（CLI 别名 `sdpa`） | 匹配 ATen `_scaled_dot_product_flash_attention_for_cpu.default` | CPU float32 / bfloat16 实测 |
| `torch` CUDA | 匹配 ATen `_scaled_dot_product_{flash,efficient,cudnn}_attention.default` 中实际选中的算子 | 本地 PyTorch schema 核查，待 GPU |
| `mem_efficient` | dispatcher 按调用限定 PyTorch efficient SDPA | 预检通过，待 GPU |
| 数学分解或未暴露目标算子 | 未命中即报错。重复命中、重算时切换融合算子也报错 | CPU 强制 MATH 验证 |
| 外部 `flash`、xFormers、Flex、Sage、自定义 Triton/Autograd 包装 | 仅允许上述 PyTorch SDPA 入口。包装器若绕过已知 op 则无法复用 | 预检和运行期保护 |

Anima 传给 SDPA 的 `drop_rate` 默认为零。策略拒绝非零算子内 dropout，避免取缓存时少消耗 RNG。投影和 LoRA dropout 保留 checkpoint 原生 RNG 恢复。按 SAC 的单次反向约束使用，每次前向对应一次反向。

非 Anima、手动或自动换块、编译、替换块前向的 EasyControl / BYG 走硬错误 `split_attention_contract`。PP v0、全重算、CPU / Unsloth 激活卸载沿用现有互斥门禁。`compat_unverified_policy=allow` 下仍拒绝。

## CPU 验证记录

Python 3.13.18、PyTorch 2.12.0+cu130，CPU、OMP/MKL 各 2 线程。所有 pytest 前置 `CUDA_VISIBLE_DEVICES=""` 和 `timeout 60`。以下 `PY` 为项目 Python，路径相对本工作树。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
timeout 60 "$PY" -m pytest tests/test_anima_split_attention.py -q --tb=short
timeout 60 "$PY" -m pytest tests/test_config.py tests/test_training_compat_matrix.py tests/test_compat_unverified_policy.py tests/test_model_family_registry.py -q --tb=short
timeout 60 "$PY" -m pytest tests/test_web_preflight_compat.py tests/test_web_config_preflight.py tests/test_dragon_config_stage_catalog_frontend.py tests/test_dragon_config_disclosure_frontend.py -q --tb=short
timeout 60 "$PY" -m pytest tests/test_training_bootstrap.py tests/test_jetfire_anima_moss_opt.py tests/test_jetfire_m23_wiring.py tests/test_pipeline_parallel_multimodel.py -q --tb=short
timeout 60 "$PY" -m pytest tests/test_block_swapping.py tests/test_anima_pp_mini_forward.py -k 'selective_checkpoint or adapter_aware or checkpointing or block_swap_allows or mini_forward' -q --tb=short
timeout 60 "$PY" -m pytest tests/test_webui_jetfire_m23_wiring.py tests/test_dit_triton_fusion_wiring.py tests/test_jetfire_dit_fusion.py tests/test_mem_efficient_sdpa.py -q --tb=short
node web/frontend-next/scripts/generate-field-help-summary.mjs
"$PY" tasks.py vendor-sync --check
timeout 60 "$PY" -m pytest tests/test_documentation_integrity.py -q --tb=short
```

| 按命令顺序 | 退出码 | 结果 |
| --- | ---: | --- |
| [新模式定向用例](../../tests/test_anima_split_attention.py) | 0 | 40 通过 |
| 配置、兼容策略、注册表 | 0 | 228 通过 |
| Web 预检和前端目录 | 0 | 82 通过 |
| Bootstrap、Jetfire、PP | 0 | 105 通过，1 项 CUDA 跳过 |
| 选择性检查点及小模型 | 0 | 38 通过，63 排除 |
| WebUI、融合、SDPA 扩展回归 | 1 | 79 通过，2 项历史失败。追加 `-k 'not flash_mode'` 后退出 0，79 通过，2 排除 |
| 帮助摘要、vendor 检查 | 0 / 0 | 299 项摘要，`vendor trees fresh.` |
| 文档完整性 | 1 | 12 通过，1 失败。分区索引缺 Track A 的 `jetfire_dit_fusion_ortho_20261225.md` 与本报告两条直链。按任务约束留给集成时补录，文档总入口可达性与链接检查通过 |

外层 `TorchDispatchMode` 独立统计 CPU Flash SDPA。每块完整重算的自注意力和交叉注意力各执行 2 次；开启后分别为 1、2 次，策略记录 save=1 / reuse=1。两块小型 Anima 经 5D 输入、RoPE、FP32 残差前后向验证了缓存隔离，文本有效长度 2、3 均保留 7 个位置。普通块和模拟延后 Down 都使用真实 SDPA、LoRA（dropout 0.15）和反向，float32 / bfloat16 的输出、输入梯度、投影和 LoRA 梯度、CPU RNG 状态均与完整重算逐位一致。模拟只替代 CUDA 准入、激活打包和原生投影接口。另以真实 CPU Jetfire 参考路径覆盖非线性开关及 K128。

排查记录：CPU Flash 内核在 PyTorch 前向策略回调之前拒绝非零 dropout。负例改为正常前向、重算请求非零 dropout，验证策略在复用前拒绝。扩展回归的 `test_flash_mode_casts_fp32_qkv_to_half` 与 `test_flash_mode_preserves_existing_half_dtype` 只替换外部 Flash 函数，CPU 在 dispatcher 设备门禁被拒绝。工作树内从 `995bc17e` 导出的隔离源码运行 `tests/test_mem_efficient_sdpa.py -k flash_mode` 同样退出 1，2 失败、5 排除。

## 待 GPU 验收项

以下命令仅通过 Bash 语法、Python 语法和训练参数解析检查（退出 0）。先按[选卡协议](../../.agents/skills/gpu-experiment/references/hot-test-protocol.md)核对空闲 SM86 的物理编号、UUID、计算进程、磁盘预算及负载下 PCIe 链路。固定同一 28 层权重、896×1200 单桶（4200 图像 token、512 文本位置）和预处理缓存，普通 LoRA rank/alpha 16、BF16 AMP、batch/累积 1、种子 42、常数学习率 1e-4、fused AdamW。使用独立单文件 `CASE`，设 `gradient_checkpointing=false`，关闭编译、换块、SR、offload、采样、验证、续训、按 epoch 限步和中途保存。保持确定的取数次序，确认输出和日志写入新目录。

| 臂 | DiT auto 下的投影 | 重算范围 |
| --- | --- | --- |
| A / B | Jetfire，关闭非线性融合 | 完整 / 缓存自注意力 |
| C / D | Jetfire，开启非线性融合 | Down 免重算 / Down 免重算加自注意力缓存 |
| E | 同 C | 关闭私有 Down 标记，双融合完整重算 |
| F / G | 普通 BF16 | 完整 / 缓存自注意力 |

优先比较 A/B 和 C/D，E/D 对齐历史回放，F/G 验收普通 BF16。先用相同初始参数、输入、噪声、种子、优化器状态和确定性算法逐对核验输出、loss、输入及全部 LoRA 梯度、CUDA RNG、一次有效更新后的权重。目标逐位一致。前向至反向保持相同 SDPA 后端，分别检查 Flash、efficient 和设备支持的 cuDNN。另用独立计数窗口核实每步缓存臂 28 次保存、28 次复用、交叉注意力 56 次执行，C/D 的 Down 前向 28 次、E 为 56 次。补测 LoRA dropout 0.15、K128、可训练门控与有限值检查回退。

交替热测通过正式 CLI 进入缓存模式。下列临时驱动在每个 microbatch 前切换两处已安装的运行标记，保持同一进程连续更新，每步实效以 JSONL 的 arm 为准。每对两轮反转顺序，分别按 ABBA 和 BAAB 模式重复六次。每轮前 4 步预热，5–24 步每臂 10 个窗口。按日志末端 CUDA 同步墙钟计入取数、前后向、AdamW 和日志，保留跨 epoch 慢步。单独监控卡态，出现新计算进程、OOM、非有限值、跳步或超时，停止本次探针并记录失败窗口。

```bash
set -eu
: "${PY:?}" "${CASE:?}" "${GPU_UUID:?}" "${GPU_INDEX:?}" "${RUN_PARENT:?}"
run_dir=$(mktemp -d "$RUN_PARENT/anima-split-XXXXXXXX")
"$PY" tasks.py env-snapshot -- --gpu "$GPU_INDEX" --json --out "$run_dir/env.json"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID" OMP_NUM_THREADS=4 MAX_JOBS=2
unset DRAGON_JETFIRE_K128_BLOCKS
for order in ABBA BAAB CDDC DCCD EDDE DEED FGGF GFFG
do
  arm_dir="$run_dir/$order"
  mkdir "$arm_dir"
  compute=w8a8_jetfire
  nonlinear=--no-jetfire_fused_nonlinear
  case "$order" in
    *D*) nonlinear=--jetfire_fused_nonlinear ;;
    *G*) compute=bf16 ;;
  esac
  ORDER="$order" timeout 150 "$PY" - --config_file "$CASE" --output_dir "$arm_dir" \
    --output_name probe --progress_jsonl "$arm_dir/progress.jsonl" --max_train_steps 24 \
    --seed 42 --mixed_precision bf16 --gradient_accumulation_steps 1 --model_family anima \
    --attn_mode torch --dit_triton_fusion auto --selective_checkpoint split_attention \
    --base_compute "$compute" --jetfire_mode bidirectional_int8 --jetfire_backward_scale fp32 \
    "$nonlinear" > "$arm_dir/train.log" 2>&1 <<'PY' || { rc=$?; echo "$rc" > "$arm_dir/exit"; exit "$rc"; }
import json, os, runpy, time
from pathlib import Path
import torch
from library.training import loop

order = os.environ["ORDER"] * 6
step, log = loop._run_microbatch, loop._log_step
previous = None

def alternate(trainer, state, batch, **kwargs):
    arm = order[state.global_step]
    blocks = state.accelerator.unwrap_model(state.unet).blocks
    assert len(blocks) == 28 and all(b.training and b.gradient_checkpointing for b in blocks)
    if state.global_step == 0:
        assert all(b.self_attn.cache_sdpa for b in blocks)
        if "D" in order:
            assert all(b._jetfire_down_checkpoint for b in blocks)
    for block in blocks:
        block.self_attn.cache_sdpa = arm in "BDG"
        block._jetfire_down_checkpoint = arm in "CD"
    return step(trainer, state, batch, **kwargs)

def record(trainer, state, **kwargs):
    global previous
    log(trainer, state, **kwargs)
    torch.cuda.synchronize()
    now = time.perf_counter()
    n = state.global_step
    assert n == state.step_updates_applied == state.step_attempts and not state.window_replays
    row = dict(step=n, arm=order[n-1], loss=float(kwargs["loss"]), updates=state.step_updates_applied,
               ms=None if previous is None else 1000 * (now - previous),
               allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
               reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    with (Path(state.args.output_dir) / "steps.jsonl").open("a") as out:
        print(json.dumps(row, allow_nan=False), file=out)
    torch.cuda.reset_peak_memory_stats()
    previous = time.perf_counter()

loop._run_microbatch, loop._log_step = alternate, record
runpy.run_path("train.py", run_name="__main__")
PY
  echo 0 > "$arm_dir/exit"
done
```

保留环境快照、提交、实际配置、输入指纹、原始日志、尝试/有效/跳过步数、频率和功耗。每轮分别计算各臂稳态中位数、范围、峰值 allocated / reserved 与整卡峰值。沿用历史门槛，两轮各自的 `1 − 候选中位步时 / 对照中位步时` 至少 3%，额外峰值 allocated 至多 1 GiB。多分辨率、长训质量和其他卡型另验。

## 2026-12-25 · SM86 真机验收

[实测] L3，04:43–04:49（UTC+8）。`codex/wave2-anima-gpu-accept@118d5107`，训练源码与该提交一致，期间仅回填报告。物理卡 0（NVIDIA Graphics Device，SM86），`GPU-9bbe681a-4cef-322d-bac9-bc67f2dc0b8e`，`00000000:04:00.0`，20480 MiB，功耗上限 350 W，空闲 53 MiB（桌面计算进程 14 MiB），负载 PCIe 3×16。Python 3.13.18、PyTorch 2.12.0+cu130、CUDA 13.0、驱动 580.196.07、Triton 3.7.0。

[实测] D1、D2 在 CPU 加载底模后打包，D3 在 CUDA 加载。底模日志均报缺 7 键。核对权重头与模型键集，缺项均在加载器允许范围内（`pooled_text_proj` 4 项、`pos_embedder` 3 项，见 `base_keys.json`）。

`anima-base-v1.0.safetensors`，复用 `blockint8-native-20261220-zVgAlCFO` 的 4 份 latent / TE 缓存副本（无来源戳），896×1200、4200 图像 token、512 文本位置，batch / 累积均 1，seed 42，普通 LoRA rank / alpha 16（196 模块、20,643,840 参数），BF16 eager、torch SDPA、DiT `auto`、换块 0、sigmoid / shift 1、fused AdamW 恒定 1e-4。D1 / D2 使用原生 CUDA Jetfire `118c4047df6a`、`main_blocks`、双向 K32/E8M0、FP32 dY、关 SR，分别关闭 / 打开非线性融合。D3 为普通 BF16。

各进程由 `launch.py` 按 UUID 检查空闲后串行启动，`timeout 300`、`OMP_NUM_THREADS=4`、`MAX_JOBS=2`。`probe.py` 经 `runpy` 调用 `train.py --config_file <进程目录>/case.toml`。按相邻 `_log_step` 末端 CUDA 同步墙钟计取数、前后向、AdamW 和日志，排除读数与最终保存，每步重置峰值。沿用上文交替法，CLI 以 `gradient_checkpointing=false`、`selective_checkpoint="split_attention"` 启动，28 块均启用非重入重算。O 是块内 `cache_sdpa=false` 的重算对照，S 是 `true` 的缓存臂，按 `steps.jsonl` 识别。直接把 CLI 两个开关都关闭会取消块重算。D2 两臂均保留 Down 免重算。每组两进程，各自连续更新 24 步，OSSO / SOOS 各重复 6 次，预热 1–4，5–24 每臂 10 步。每组两轮 latent 前 256 值指纹逐步相同，D3 与 Jetfire 取数顺序不同，按组内对照。

[实测] 每进程仅在第 1、2 步用外层 `TorchDispatchMode` 计实际 SDPA 执行，并记录缓存策略返回值，随后撤销。12 个探针步均命中 `aten._scaled_dot_product_flash_attention.default`。每块自注意力 O 执行 2 次，S 执行 1 次、保存 1 次、复用 1 次（全模型执行 56 → 28，保存 / 复用 28 / 28）。交叉注意力两臂均执行 56 次，文本保留 512 位。D2 的 Down 两臂均每块 1 次。

| 进程 / 臂 | 稳态原始步时（ms，按步序） | 中位数（范围）ms | 样本标准差 ms | 稳态峰值 allocated / reserved MiB |
| --- | --- | ---: | ---: | ---: |
| D1_OSSO / O | 837.61 954.23 1046.36 840.59 850.48 925.28 1066.94 978.27 1001.87 950.86 | 952.54（837.61–1066.94） | 82.57 | 3623.33 / 4244 |
| D1_OSSO / S | 864.91 909.38 1136.48 1090.37 888.17 1263.98 990.81 890.39 1102.62 1032.75 | 1011.78（864.91–1263.98） | 131.77 | 4075.87 / 4244 |
| D1_SOOS / O | 899.31 958.08 1019.07 902.82 1371.29 975.32 928.76 896.05 995.70 1003.23 | 966.70（896.05–1371.29） | 139.77 | 3624.08 / 4238 |
| D1_SOOS / S | 937.93 811.60 909.87 941.24 1038.33 918.52 922.54 976.32 903.90 1003.65 | 930.23（811.60–1038.33） | 61.80 | 4076.62 / 4238 |
| D2_OSSO / O | 910.19 854.89 1102.89 871.25 933.47 1125.45 1026.59 1040.24 1052.70 858.06 | 980.03（854.89–1125.45） | 103.64 | 3593.74 / 4252 |
| D2_OSSO / S | 1101.39 963.43 1082.72 988.68 819.92 1018.46 963.91 1533.84 1018.49 939.16 | 1003.57（819.92–1533.84） | 189.50 | 4045.15 / 4252 |
| D2_SOOS / O | 1058.45 907.81 959.27 929.65 892.27 962.36 914.72 1259.71 983.16 1029.17 | 960.82（892.27–1259.71） | 108.70 | 3595.61 / 4212 |
| D2_SOOS / S | 1077.88 992.51 855.69 1110.31 831.67 1093.64 1024.37 962.19 1025.92 1051.07 | 1025.14（831.67–1110.31） | 95.13 | 4047.37 / 4212 |
| D3_OSSO / O | 987.04 980.25 929.55 933.28 963.10 881.33 1141.74 934.48 915.71 993.34 | 948.79（881.33–1141.74） | 71.01 | 5329.69 / 5904 |
| D3_OSSO / S | 1090.11 1042.89 891.19 934.99 881.24 892.89 876.00 855.70 967.33 1124.70 | 913.94（855.70–1124.70） | 97.07 | 5781.86 / 5904 |
| D3_SOOS / O | 1003.62 909.93 911.21 944.10 913.52 968.21 952.77 967.35 921.96 947.40 | 945.75（909.93–1003.62） | 30.60 | 5330.75 / 5906 |
| D3_SOOS / S | 1024.60 946.95 873.16 994.22 956.18 999.31 1407.96 853.40 909.27 914.43 | 951.57（853.40–1407.96） | 157.58 | 5782.92 / 5906 |

[算术推导] 每轮按 `1 − S 中位数 / O 中位数`，顺序 OSSO / SOOS。预设两轮各降 ≥ 3%、额外 allocated ≤ 1024 MiB。reserved 反映进程内两臂共享的缓存池。计入预热后，仅 D1_OSSO 和 D2_OSSO 的 S 峰值 allocated 各增加 0.375 MiB，分别为 4076.24、4045.53 MiB，仍达标。

| 对照 | 两轮降幅 | 两轮 allocated 增量 MiB | 整卡采样峰值 MiB | 裁定 |
| --- | ---: | ---: | ---: | --- |
| D1 单开 DiT | −6.22% / +3.77% | +452.54 / +452.54 | 4628 / 4622 | 显存通过，第 1 轮步时未通过 |
| D2 双融合 | −2.40% / −6.69% | +451.42 / +451.76 | 4636 / 4596 | 显存通过，两轮步时未通过 |
| D3 普通 BF16 | +3.67% / −0.61% | +452.17 / +452.17 | 6286 / 6288 | 显存通过，第 2 轮步时未通过 |

[实测] 六进程均退出 0，尝试 / 有效 / 跳步 144 / 144 / 0，loss 0.08552–0.40608，每份 840 张量全有限、280/280 up 非零。无 OOM、超时或剔除，保留跨 epoch 与 D2_OSSO 第 19 步 S 的 1533.84 ms。稳态 257 次采样，1710–1935 MHz、213.71–334.32 W、42–59 °C、利用率 0–100%。[未验证] 确定性梯度及 RNG 逐位等价、efficient / cuDNN、其他回退组合、长训和其他卡型。历史回放收益未在本次两轮整步中稳定复现。

证据根 `output/runs/wave2-anima-gpu-20261225/`，复现参数 `launch.py D1_OSSO D1_SOOS D2_OSSO D2_SOOS D3_OSSO D3_SOOS`。根下 `plan.txt`、`env_snapshot.json`、`inputs.sha256`、`summary.json`，各进程下 `gate.jsonl`、`card.jsonl`、`model/probe.snapshot.toml`、`runtime.json`、`train.log`、`ops.jsonl`、`steps.jsonl`、`progress.jsonl`、`exit.json`、`audit.json` 与 `model/probe.safetensors`。

## 2026-12-25 · R35 上游移植补记

[源码诊断] R35（`c0701999`）收窄了 `library/anima/models.py` 的 SAC 缓存策略，使模式只包住 SDPA 调用，并保留原有 dispatcher 的后端选择。这样消掉了每块 `10/12` 次无谓的转置/视图回调，同时继续缓存自注意力 SDPA 的返回值。

[分析] 该接线带来的理论节省约 `39 ms`。它与历史整步样本的标准差区间 `30.6–189.5 ms` 重叠，因此现有历史数据不足以把这项节省识别为稳定的端到端步时收益。当前 SM86 三组整步结果仍按上文记录，未连续达到步时门槛。

## R2 边界审计与 CPU 断言

[断言 3] 缓存只应在 `cache_sdpa`、训练态和启用梯度三个条件同时满足时进入，且 `attn_mode` 只能是 `torch` 或 `mem_efficient`。源码位置为 `library/anima/models.py:819-825`。`test_split_attention_policy_skips_layout_views`、`test_cached_flash_backward_reuses_storage_and_matches_recompute` 和 `test_wrapped_sdpa_keeps_unmasked_padding_and_strided_values` 分别覆盖单次保存/复用、dtype 与布局一致性、wrapper 及未屏蔽 padding。

[代码一致性修正] `library/anima/models.py:642-651` 有两个分支。内建 `F.scaled_dot_product_attention` 可被 `TorchFunctionMode` 拦截时，SAC 只包住 SDPA 调用。TorchFunction 被禁用或 SDPA 被 Python wrapper 替换时，fallback 会在 dispatcher 外保留 `self_sdpa_mode`，这是兼容性保护，不能表述为所有路径都只包住 SDPA。`test_cached_flash_when_torch_function_is_disabled` 与 wrapper 用例覆盖这两个 fallback 边界。

[ROI 排序] 首要断言是保存与重算必须命中同一个 SDPA backend，并且只发生一次保存和一次复用。其次是 wrapper、TorchFunction 禁用和 strided V 的兼容性，它们决定优化是否会静默退化。理论 `39 ms` 节省仍需独立 GPU 步时数据确认，不能由这些 CPU 断言外推。
