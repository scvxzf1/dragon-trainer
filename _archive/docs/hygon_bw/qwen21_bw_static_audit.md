# Qwen Image 2.1 在海光 BW 上的静态审计

状态：已归档（由 [three_family_bw_validation.md](../../../docs/hygon_bw/three_family_bw_validation.md) 与 [pitfalls.md](../../../docs/hygon_bw/pitfalls.md) 吸收取代）。原记录状态：L0 源码审计、L1 本地 CPU 检查。远端 DTK 依赖阻塞，单卡 gfx936 真权重训练、测速和 RGBA 验收待做。

范围为 64 GiB 单卡、T2I、冻结 DiT 的 attention LoRA16。先验证 B0，再分别对照投影打包 B1 与原生 INT8 B2。三档都不训练全参。通用能力见[多模型支持](../../../docs/multi_model_support.md)，设备栈见 [BW 环境](../../../docs/hygon_bw/environment.md)。

## 前置条件与风险

| 关口 | 证据与影响 | 放行条件 |
| --- | --- | --- |
| **阻塞 · 远端 DTK venv 的 diffusers 版本** | 已知远端报错 `ImportError: cannot import name 'AutoencoderKLQwenImage21' from 'diffusers'`。本轮未远端复测。见 `library/models/qwen_image_2_1/weights.py:248–261`，加载 VAE 时在路径解析前就会失败。 | [环境记录](../../../docs/hygon_bw/environment.md) 第 31 行的 `diffusers 0.38.0` 用于 MOSS。对照 `pyproject.toml:12–13` 锁定的 Git 提交 `e0118ade2f60234c41bacf40330a7e2f61108849`，在隔离 DTK 环境保留厂商 torch，验证下列导入、组件加载及缓存预处理。 |
| 模型目录与分词器 | `library/models/qwen_image_2_1/weights.py:224,251,274` 将路径交给 `library/models/component_loader_utils.py:15–27`。可直接传 `Qwen-Image-2.1` 根目录，优先找组件子目录中的 `config.json`，其次找当前目录中的同名文件。 | 启动脚本第 61–69、81–83、137–142 行显式指定 `transformer`、`text_encoder`、`vae`。核对三份配置、完整权重及 Qwen3-VL 分词器。路径合法不代表文件齐全。 |
| 缓存与设备 | 数据按族隔离。训练只消费已生成的 `{stem}_{WxH}_qwen_image_2_1.npz` 和 `{stem}_qwen_image_2_1_te.safetensors`。 | 确认单张 gfx936 可见，逐样本检查缓存与图像匹配、latent 为 `[B,64,H/16,W/16]`。TE、VAE 和 DiT 分阶段使用显存。 |
| FlashAttention | BF16 varlen 提供方缺失会使三档启动失败。单块基准也依赖 Diffusers 的 Qwen 2.1 内部接口。 | 单独核验 BF16 前反向和左填充掩码。以 `torch` 作独立参考，记录实际后端。 |
| **阻塞 · 透明度** | `library/models/qwen_image_2_1/preview_decode.py:21–28` 用 `[0, :3, 0]` 截去第 4 通道。独立推理也复用该解码器。 | 保留 VAE 输出的真实 A 通道后再验收。RGB PNG 或人工补全不透明 A 通道均不能证明透明度正确。 |

在目标解释器先做只读导入检查，记录版本和退出码。仅本地 `diffusers 0.41.0.dev0` 环境已通过下列模型接口导入。

```bash
CUDA_VISIBLE_DEVICES="" python - <<'PY'
import diffusers
print(diffusers.__version__)
from diffusers import AutoencoderKLQwenImage21, QwenImage21Transformer2DModel
from diffusers.loaders.single_file_utils import convert_qwen_image21_transformer_checkpoint_to_diffusers
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock, QwenImage21Rope
PY
```

## 64 GiB 单卡全参显存账

用本地 `torch.device("meta")` 构建默认 `QwenImage21Transformer2DModel()`，按 `sum(p.numel() for p in model.parameters())` 得 32 层、7,115,124,736 参数。按参数个数乘单参数字节数再除以 `2**30`。下表只算 DiT，目标权重的实际配置需复核。

| 全参状态假设 | 字节/参数 | GiB | 64 GiB 余量 |
| --- | ---: | ---: | ---: |
| BF16 权重 | 2 | 13.25 | 50.75 |
| 加 BF16 梯度 | 4 | 26.51 | 37.49 |
| 权重、梯度、双矩均为 BF16 | 8 | 53.01 | 10.99 |
| BF16 权重和梯度，AdamW 双矩为 FP32 | 12 | 79.52 | −15.52 |
| 上一行再保留 FP32 主权重 | 16 | 106.02 | −42.02 |

FP32 双矩方案单卡放不下。低精度双矩仅为容量假设，剩余 10.99 GiB 还要容纳激活、注意力及优化器工作区、临时拷贝和分配器开销。梯度检查点主要减少激活。全参可用性和数值稳定性均未实测。B2 只量化合资格的冻结投影，另有行缩放和可选转置缓存，不能把节省量抵扣全参梯度和优化器。HIP 禁用 bitsandbytes 优化器，见 `library/training/compat/quant_checks.py:94–101`。

## 三档对照与分派依据

[小卡配置](../../../configs/methods/qwen_image_2_1_lora.toml) 第 10、16、21、25 行为 `attn_mlp`、`attn_mode="torch"`、`torch_compile=true`、`blocks_to_swap=24`。启动脚本 `scripts/hygon_bw/run_qwen21_bw_opt.sh` 第 71–91 行使用独立 TOML 和 CLI，固定 `attn`、`attn_mode=flash`、`torch_compile=false`、`blocks_to_swap=0`，关闭自动换块。三档共用 BF16 外层、LoRA rank/alpha 16/16、seed 936，默认 BS=1、30 步、全量梯度检查点。

| 档位 | MODE | 请求的执行路径 | 真机需核对 |
| --- | --- | --- | --- |
| B0 | `bf16` | BF16 基线，关闭显式投影打包与 Jetfire | 记录有效更新、峰值显存、稳态步时及损失 |
| B1 | `bf16-fuse` | `GCKPT=1` 时 `qwen_fused_projections=all`，打包 QKV 与 MLP 的 gate/up。关闭检查点时仅请求 `dit_triton_fusion=pack` | 对照 `training_blocks.py:59–74,108–133` 核对实际覆盖。两种检查点设置分开比较 |
| B2 | `int8` | `w8a8_jetfire`、`main_blocks`、`bidirectional_int8`、rocBLAS、LoRA16 前反向 `v4_lds16` | 核对 `ss_jetfire_backend=bw_rocblas_rowwise`、日志 `fused_r16` 及核调用。另测 `CACHE_WT=1` 的显存代价 |

下列仅标文件名的源码均位于 `library/models/qwen_image_2_1/`。

- **注意力**。`attention_backend.py:14,25–34,235–266` 将 `sdpa` 和 `native` 归一为 `torch`，HIP 上为匹配的处理器安装作用域内 SDPA 分派。`flash` 要求 BF16 兼容的 FlashAttention 2 varlen。第 111、137–152、205–221 行对文本前缀和不支持的掩码保留原生路径，合资格的 key padding mask 进入 `flash_varlen_with_bool_mask`。
- **SwiGLU**。`fused_mlp.py:24–34` 在 ROCm 跳过 `fused_swiglu_packed`。已打包的 `gate_up` 仍可一次投影，拆分后计算 `out(silu(gate) * up)`。
- **Q/K 与旋转位置编码**。`eager_fusion.py:18–25,35–54` 在 ROCm 令 `_triton_ops()` 返回 `None`，不调用共享 Triton 核。可用时调用 `fused_qknorm_rope_cos_sin(query, key, rotary_emb.real, rotary_emb.imag, attn.norm_q.weight, attn.norm_k.weight, eps=attn.norm_q.eps, interleaved=True, layout="bshd")`。两路 RMSNorm 须有 weight、无 bias、eps 相同。通用签名见 `library/ops/rope.py:339–351`。
- **LayerNorm 调制**。`eager_fusion.py:151–167` 调用形式为 `fused_layernorm_mod(inputs, scale, shift, norm.weight, norm.bias, eps=norm.eps, out_dtype=...)`。第 4、5 项为可选仿射参数，见 `library/ops/norm_mod.py:567–570`。本地默认块的 `img_norm1/2` 均无仿射，weight 和 bias 都为 `None`。ROCm 走 `norm(states) * (1 + scale)`。
- **Jetfire**。`library/quantization/jetfire_wiring.py:70–89` 的 `"qwen_image_2_1": "out"` 定位可选 K128 的 `transformer_blocks.<i>.img_mlp.out`。第 256–279 行的 BW 原生路径要求 HIP、后端开启、双向 INT8、无换块、无 fused nonlinear、无 K128 指定层。
- **LoRA16 资格**。`library/quantization/_jetfire_hip_ops.py:545–568,619–629,677–712` 要求冻结投影仅挂一个普通 `LoRAModule`，rank 16、上下投影均为无偏置 Linear，三种 dropout 为 `None`，无通道缩放、门控、实例覆盖的 `_forward`、FP32 计算或动态时间步掩码。已有静态掩码须全一。还需开融合并保持有效训练绑定。未命中时底座仍可量化，不能据此认定 LoRA 已融合。

## 验收顺序

1. **先看计划**。在仓库根目录执行 `CUDA_VISIBLE_DEVICES="" MODE=bf16 bash scripts/hygon_bw/run_qwen21_bw_opt.sh --dry-run`，依次替换为 `bf16-fuse` 和 `int8`。确认三档采用同一批预处理样本。正式运行使用新目录，持久目录记录配置、日志和 `STATUS.json`。只有末步、适配器元数据及复制成功后才生成 `.READY`，脚本不写 `.SYNC_STATE`。CPU 计划测试见 `tests/test_qwen21_bw_audit_assets_cpu.py`。
2. **合成块验收**。单块基准 `bench/hygon_bw/bench_qwen21_bw_int8.py` 默认 64×64 latent、75 文本 token、预热 3 次、测量 10 次。以 BF16 为参考，输出与 dX 余弦均须 ≥0.99，8 个 LoRA 梯度各 ≥0.95，所有张量有限且非全零。Kineto 核对每档 14 次投影和 B2 的 8 次 LoRA16 尾处理。记录 HIP 事件步时、峰值和 Core%。`--no-profile` 会跳过核验，合成块不覆盖优化器更新。
3. **保蒸馏与训练**。采用 `cfg_dropout=0`，实际通过 CLI 和数据子集的 `caption_dropout_rate=0.0` 落地，见 `library/training/compat/qwen_contract.py:86–88`。保持 `uniform`、`weighting_scheme=none`。三档短测固定 `1e-4`，保蒸馏的独立微调试验建议 `lr 5e-6~1e-5`，需单独配置。记录有效更新和稳定窗口，遇到 OOM、非有限值、后端偏离或无更新即停止。
4. **CFG 双测**。固定提示词、负提示、种子、分辨率、Euler 步数和适配器权重，底模与微调后都测 `CFG=1.0` 和 `CFG=2.5-4.0`（至少取 2.5、4.0）。记录主体一致性、细节、过饱和及透明边缘。按 `sampling.py:29–41` 确认高 CFG 有负条件，低 CFG 保持单分支。
5. **RGBA 验收**。用有已知透明背景和不透明主体的样例检查原始 `.png`。要求 PIL 的 `image.mode == "RGBA"`、`"A" in image.getbands()`，记录 `image.getchannel("A").getextrema()` 和透明像素占比。核对 A 非恒定、背景和主体区域正确，在黑白底上分别检查边缘。禁止先 `convert("RGBA")` 再判定。当前 `inference_runner.py:502–511` 直接保存上述三通道解码结果，此项仍阻塞。
