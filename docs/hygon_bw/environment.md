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
| `/root/private_data/dragon-dtk/datasets/` | `lforya_shiratama/`、`anima_s3_24/`、`shiratama_92_1000/`（91 对二次元 tag 图 + 双族缓存） |
| `/root/private_data/dragon-dtk/profiles/` | Kineto / Perfetto trace、`gckpt_opt_suite`、`moss_baseline`、`five_family_bw_smoke.{py,json}` |
| `/root/private_data/dragon-dtk/runs/phase3_1000/` | Anima 与 MOSS 千步真实训练、续训与出图产物 |
| `/root/private_data/dragon-dtk/downloads/` | 下载脚本与日志（`download_anima_ms.log`、`download_moss_ms.log`） |

## 2. 已锁定的黄金软件栈

光合生态源 `https://download.sourcefind.cn:65024/directlink/4/*/DAS1.8/` 是本机 `dtk2604 + torch290 + cp311` **唯一精确匹配**的版本线（`DAS1.8.1+` 主要是 `cp310`，`DAS2.0` 是 `dtk2610 + cp312`）。

| 包 | 当前实装版本 | 来源与说明 |
| --- | --- | --- |
| `torch` | `2.9.0+das.opt1.dtk2604` | 系统预装（`USE_ROCM=ON`, `USE_CUDA=0`, `USE_CUDNN=OFF`, `USE_NCCL=1`, `hip=6.3.26093`） |
| `torchvision` | `0.24.0+das.opt1.dtk2604.torch290` | 光合 `DAS1.8/vision` |
| `flash-attn` | `2.8.3+das.opt1.dtk2604.torch290` | 光合 `DAS1.8/flash_attn`（模块 `__version__` 内部仍写 `2.6.1`；需 `einops` + `pytest`） |
| `triton` | **`3.3.0+das.opt1.dtk2604.torch290`** | 光合 `DAS1.8/triton`（**严禁装 `3.5.1`**，原生数学库在 `triton.language.extra.hip.libdevice`） |
| `numpy` | **`1.26.4`**（约束 `numpy<2`） | DTK `torch 2.9.0` 按 NumPy 1.x ABI 编译 |
| `diffusers` | **`0.38.0`** | 支撑 MOSS `AutoencoderKLFlux2`（原 `0.35.2` 缺失该类） |
| `transformers` | **`5.27.1`** | 支撑 MOSS `Qwen3_5Model`（原 `4.57.6` 缺失该类） |
| `safetensors` | `0.9.0-rc.1` | 随 `transformers 5.27.1` 在 `-c constraints-dtk.txt` 下安装 |
| `huggingface-hub` | `2.9.0` | **注意**：`diffusers 0.38.0` 声明 `<2.0,>=0.34.0`，存在 pip peer 告警（当前 MOSS VAE/TE 导入与实训均无异常；如遇兼容性问题可回退 `transformers==5.17.0` + `huggingface-hub<2.0`） |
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
- MOSS-Image-Base：`models/moss_image/MOSS-Image-Base/`（25.36 GiB），并建软链 `MOSS-Image-DiT` / `MOSS-Image-TextEncoder-BF16` / `MOSS-Image-VAE` / **`tokenizer`**（指向 `MOSS-Image-Base/tokenizer`，见 [pitfalls.md](pitfalls.md)）对齐 `configs/methods/moss_image_lora.toml`

## 4. 性能剖析工具对照（对标 NVIDIA `nsys` / `ncu`）

| NVIDIA | DTK 26.04 实装工具 | 位置 | 用途 |
| --- | --- | --- | --- |
| `nsys` | **`hipprof`** | `/opt/dtk/bin/hipprof` | 全栈 API/HIP/HSA/RCCL/MPI/Stream 时间线，支持 `--hiptx-trace`、`--stats`、`--group-stream`；默认导出 `.pftrace`（Perfetto UI 可开），也支持 `0=json` / `1=html` |
| `ncu` | **`rocprof` / `rocprofv2`**（+ `rocsys`） | `/opt/dtk/rocprofiler/bin/` | 硬件性能计数器（PMC）与 kernel 级采集（命令行导出 CSV/JSON，无 `ncu` 同级完整 GUI Roofline） |
| PyTorch Kineto | **`torch.profiler`** | venv 内置 | 实测 `kineto_available=True`，`supported_activities=['CPU', 'CUDA']`，导出 Chrome/Perfetto JSON 最方便 |
| `nvidia-smi` | **`hy-smi` / `rocm-smi`** | `/opt/hyhal/bin/hy-smi` | 实时显存（注意字段名为小写 `vram Total Used Memory (MiB)`）、HCU 利用率、温度与功耗监控 |
| 调试 / 带宽 | `hipgdb` / `rocm-bandwidth-test` | `/opt/dtk/bin/` | GPU 调试与 H2D/D2H/P2P 带宽测速 |

## 5. HIP 分配器启动配置

在 BW / DTK 26.04 上训练建议显式设置以下环境变量（已写入 Phase 3 千步脚本，实测零 `expandable_segments` 告警）：

```bash
export ANIMA_EXPANDABLE_SEGMENTS=0
export DRAGON_HIP_FA2_CUSTOMOP=1
export DRAGON_HIP_WARP_TUNE=1
export DRAGON_DIT_TRITON_HIP_WAVE64=1
export DRAGON_MOSS_HIP_TRITON_FUSION=1
```

Wave 1 合入的 [allocator.py](../../library/runtime/allocator.py)（`38ebc3fc`）与 [bootstrap_helpers.py](../../library/training/bootstrap_helpers.py)（`9ac67a95`）已分别在**导入 Torch 前**跳过 `expandable_segments:True` 默认注入、在**导入 Torch 后**对 HIP 过滤残留配置。

## 6. MOSS-Image 文本缓存

在 BW 上用原始 BF16 权重生成文本缓存时，预处理和训练配置都应显式设置 `moss_te_quantization="bf16"`。[LoRA 方法配置](../../configs/methods/moss_image_lora.toml)默认使用 `"nf4"`，依赖当前 DTK 栈缺少的 `bitsandbytes`，HIP 下已在 `moss_compat.py` 强制 fail-closed。切换量化方式或 `max_token_length` 后必须使用独立匹配的缓存目录，严禁混用 NF4 与 BF16 缓存。详见 [MOSS-Image 配置](../configuration/moss-image.md)。

## 7. 容器 cgroup 约束、临时盘分层与官方头文件

- **cgroup v2 内存硬上限（关键）**：宿主机 `free -h` 可能显示 `503 GiB`，但容器 `/sys/fs/cgroup/memory.max` 硬上限实测仅为 **`59.0 GiB`（`63,350,767,616` bytes）**。运行 `krea2_raw` 全量微调等高内存任务前必须先检查 `memory.max` 并使用 `state_only` 卸载（详见 [three_family_bw_validation.md §3](three_family_bw_validation.md)）。
- **存储分层规范**：
  - 持久资产（日志、指标、`STATUS.json`、对比图、小 LoRA）：`/root/private_data/dragon-dtk/runs/<run_name>/`（50G 配额）。
  - 大权重与临时输出（不占 50G 配额，不自动回拉本地）：`/tmp/runs/<run_name>/`。
  - 基座权重与隔离依赖：`/tmp/models/{krea2,z_image,qwen_image_2_1,moss_image}/` 与 `/tmp/py_qwen21/`（纯 Python `diffusers 0.41.0.dev0` overlay，保留系统 DTK `torch`）。
  - 完成标记：写入 `STATUS.json`（`{"state":"done","rc":0}`）并 `touch .READY`。
- **本机官方矩阵接口头文件**：`/opt/dtk/share/doc/` 仅含组件 `LICENSE`，无手册 PDF；指令级真相源以 `/opt/dtk/include/du_mma.hpp`、`/opt/dtk/include/du_mma.h` 与 `/opt/dtk/dcc/include/wmma.h` 为准（整理见 [gfx936_dev_manual.md](gfx936_dev_manual.md)）。
