# 海光 BW 环境搭建、软件栈锁定与分析工具

> 状态：活跃维护（适用：海光 BW / `gfx936` / DTK 26.04 / Python 3.11.9）

## 1. 远端持久化目录布局

远端容器根文件系统 `/` 为 `overlay`（重启可能还原），`/root/private_data` 挂载在 `scnet.hx` 网络存储（持久化，重启不丢）。所有环境、源码、wheel、数据集与权重统一放在 `/root/private_data/dragon-dtk/`：

| 路径 | 用途 |
| --- | --- |
| `/root/private_data/dragon-dtk/venv` | `--system-site-packages` 隔离虚拟环境（**不覆盖系统 `torch`**） |
| `/root/private_data/dragon-dtk/wheels/` | 已归档的光合生态 `DAS1.8` 预编译 wheel |
| `/root/private_data/dragon-dtk/constraints-dtk.txt` | pip 约束文件，防止依赖安装时被 PyPI 覆盖 |
| `/root/private_data/dragon-dtk/repo/` | `codex/hygon-dcu-dtk` 同步工作区（本地 Git 主控 + 增量同步） |
| `/root/private_data/dragon-dtk/datasets/` | `lforya_shiratama/`（91 对二次元 tag 图）与 `anima_s3_24/` 实验集 |
| `/root/private_data/dragon-dtk/profiles/` | Kineto / Perfetto trace 输出目录 |
| `/root/private_data/dragon-dtk/downloads/` | 下载脚本与日志（`download_anima_ms.log`、`download_moss_ms.log`） |

## 2. 已锁定的黄金软件栈

光合生态源 `https://download.sourcefind.cn:65024/directlink/4/*/DAS1.8/` 是本机 `dtk2604 + torch290 + cp311` **唯一精确匹配**的版本线（`DAS1.8.1+` 主要是 `cp310`，`DAS2.0` 是 `dtk2610 + cp312`）。

| 包 | 锁定版本 | 来源与说明 |
| --- | --- | --- |
| `torch` | `2.9.0+das.opt1.dtk2604` | 系统预装（`USE_ROCM=ON`, `USE_CUDA=0`, `USE_CUDNN=OFF`, `USE_NCCL=1`, `hip=6.3.26093`） |
| `torchvision` | `0.24.0+das.opt1.dtk2604.torch290` | 光合 `DAS1.8/vision` |
| `flash-attn` | `2.8.3+das.opt1.dtk2604.torch290` | 光合 `DAS1.8/flash_attn`（模块 `__version__` 内部仍写 `2.6.1`；需 `einops` + `pytest`） |
| `triton` | **`3.3.0+das.opt1.dtk2604.torch290`** | 光合 `DAS1.8/triton`（**严禁装 `3.5.1`**，见 [pitfalls.md](pitfalls.md)） |
| `numpy` | **`1.26.4`**（约束 `numpy<2`） | DTK `torch 2.9.0` 按 NumPy 1.x ABI 编译 |
| `diffusers` | `0.35.2` | 匹配预装 `transformers 4.57.6` + `huggingface-hub 0.36.0` + `safetensors 0.7.0` |
| `accelerate` | `1.16.0` | 清华 PyPI |

`constraints-dtk.txt` 内容：

```text
torch==2.9.0+das.opt1.dtk2604
torchvision==0.24.0+das.opt1.dtk2604.torch290
triton==3.3.0+das.opt1.dtk2604.torch290
flash-attn==2.8.3+das.opt1.dtk2604.torch290
numpy<2
```

### 缺失/不匹配包边界

- `bitsandbytes`：光合源最新仅到 `DAS1.3/`（`0.42.0+das.opt1.dtk24043`），DTK 26.04 无官方包。
- `xformers`：`DAS1.8/` 仅 `torch251`，无 `torch290` 版。
- `aiter`：`DAS1.8.1/1.8.2` 为 `torch290` 但仅 `cp310`。
- `sageattention`：光合源无对应目录。

## 3. 下载源实测速度对比

| 链路 | 实测速度 | 建议 |
| --- | --- | --- |
| 远端 → **ModelScope**（`modelscope.cn`） | **`54–79 MiB/s`** | **大模型权重首选**（Anima 5.1 GiB 约 70s，MOSS 25.36 GiB 约 6.8 min） |
| 远端代理 → 清华 PyPI | `~1.9 MiB/s` | 纯 Python 依赖常规源 |
| 远端代理 → `hf-mirror.com` | `~1.6 MiB/s`（易遇共享出口 429） | 仅用于 ModelScope 无镜像的小数据集 |
| 远端代理 → `sourcefind.cn` | `~0.4–0.5 MiB/s`（本地直连 `~6.1 MiB/s`） | 大 wheel 若遇限速可考虑本地中转 |

已落地权重路径：
- Anima：`models/diffusion_models/anima-base-v1.0.safetensors`（3.89 GiB）、`models/text_encoders/qwen_3_06b_base.safetensors`（1.11 GiB）、`models/vae/qwen_image_vae.safetensors`（0.24 GiB）
- MOSS-Image-Base：`models/moss_image/MOSS-Image-Base/`（25.36 GiB），并建软链 `MOSS-Image-DiT` / `MOSS-Image-TextEncoder-BF16` / `MOSS-Image-VAE` 对齐 `configs/methods/moss_image_lora.toml`

## 4. 性能剖析工具对照（对标 NVIDIA `nsys` / `ncu`）

| NVIDIA | DTK 26.04 实装工具 | 位置 | 用途 |
| --- | --- | --- | --- |
| `nsys` | **`hipprof`** | `/opt/dtk/bin/hipprof` | 全栈 API/HIP/HSA/RCCL/MPI/Stream 时间线，支持 `--hiptx-trace`、`--stats`、`--group-stream`；默认导出 `.pftrace`（Perfetto UI 可开），也支持 `0=json` / `1=html` |
| `ncu` | **`rocprof` / `rocprofv2`**（+ `rocsys`） | `/opt/dtk/rocprofiler/bin/` | 硬件性能计数器（PMC）与 kernel 级采集（命令行导出 CSV/JSON，无 `ncu` 同级完整 GUI Roofline） |
| PyTorch Kineto | **`torch.profiler`** | venv 内置 | 实测 `kineto_available=True`，`supported_activities=['CPU', 'CUDA']`，导出 Chrome/Perfetto JSON 最方便 |
| `nvidia-smi` | **`hy-smi` / `rocm-smi`** | `/opt/hyhal/bin/hy-smi` | 实时显存、HCU 利用率、温度与功耗监控 |
| 调试 / 带宽 | `hipgdb` / `rocm-bandwidth-test` | `/opt/dtk/bin/` | GPU 调试与 H2D/D2H/P2P 带宽测速 |

常用 `hipprof` 命令示例：

```bash
hipprof --hip-trace --rccl-trace --group-stream --stats \
  -o /tmp/anima_prof --output-type 2 \
  /root/private_data/dragon-dtk/venv/bin/python train.py ...
```

## 5. HIP 分配器启动配置

在 BW / DTK 26.04 上遇到 [HIP 分配器告警](pitfalls.md#8-硬件与驱动级已知限制--无害告警) 时，可在启动训练前设 `ANIMA_EXPANDABLE_SEGMENTS=0`，关闭训练入口的默认注入。排查时要区分两个时点。

1. **导入 Torch 前**，[train.py](../../train.py) 调用 [allocator.py](../../library/runtime/allocator.py) 的 `default_expandable_segments()`。在 Linux 上，若未关闭默认注入且 `PYTORCH_CUDA_ALLOC_CONF` 为空或未设置，函数会写入 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。此时尚未区分 HIP 与 CUDA，单独设置 `PYTORCH_ALLOC_CONF` 也不会阻止该写入。
2. **导入 Torch 后**，`f9740a88` 中的 [bootstrap_helpers.py](../../library/training/bootstrap_helpers.py) 调用 `_filter_hip_allocator_config()`。仅在 HIP 后端，它从上述两个变量中移除 `expandable_segments:True`（包括显式设置），保留其余选项，删除过滤后为空的变量。

过滤面向延迟初始化的分配器和后续子进程。启动日志可能先打印默认值，需在 BW 上复测实际告警和生效时点。

## 6. MOSS-Image 文本缓存

在 BW 上用原始 BF16 权重生成文本缓存时，预处理和训练配置都应显式设置 `moss_te_quantization="bf16"`。[LoRA 方法配置](../../configs/methods/moss_image_lora.toml)默认使用 `"nf4"`，依赖当前 DTK 栈缺少的 `bitsandbytes`，加载失败不会自动切换精度。仅设 `mixed_precision="bf16"` 无法改变文本编码器的量化方式。

切换量化方式或 `max_token_length` 后，重新生成对应文本缓存或选择匹配的独立缓存目录。保留真实文本长度，不混用 NF4 与 BF16 缓存。详见 [MOSS-Image 配置](../configuration/moss-image.md)。[M0 首跑](README.md#moss-image-base-42l-首跑)中的 `txt_len=256` 仅描述本次输入长度，未给出缓存上限。
