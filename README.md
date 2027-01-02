# Dragon Trainer

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/badge/Python-3.13-3776AB.svg" alt="Python 3.13 + uv"></a>
  <a href="web/frontend-next/README.md"><img src="https://img.shields.io/badge/WebUI-Next%20React-orange.svg" alt="Next React WebUI"></a>
  <a href="#"><img src="https://img.shields.io/badge/QQ%E7%BE%A4-1104879801-0099FF.svg" alt="QQ 群"></a>
</p>

**Dragon Trainer**（原名 Anima LoRA WebUI，社区简称 ALW，2026-10-19 随仓库更名为 `dragon-trainer`）是一个支持 Anima、Krea-2、Z-Image、Qwen Image 2.1 和 MOSS-Image 的训练与 WebUI 项目。

从 [sorryhyun/anima_lora](https://github.com/sorryhyun/anima_lora) 起源，后经历小巧思大幅度魔改，现状已经无法直接合并了。

旧仓库地址、旧 clone 链接与 Issue 链接由 GitHub 自动重定向；内部包名 `anima_lora`、`ANIMA_*` 环境变量与 `.anima-webui-settings.toml` 是兼容契约，沿用旧名字不代表还归谁管。不同模型族的训练、预览、推理和 adapter 能力，以模型族 registry 与配置预检为准。

感谢你选择我们的全绊屎山项目。它一定不优雅，但目标也不一定明确，项目尽量还能跑通，喜欢折腾，每天都在debug。

源码部署目前还没发行版。下面的界面截图来自当前 Next WebUI 的本地只读预览，统一使用 1920×1080 视口；当前代码会继续向前维护，谨慎更新 pull，随时做好回滚的准备。

交流QQ群:1104879801

本项目按自己的节奏走，不承诺跟上游的接口、行为、发布节奏对齐。起点是别人的，路是自己走的，谢谢一路上给过起点、补丁和想法的人。

## 快速开始

```bash
git clone https://github.com/scvxzf1/dragon-trainer.git
cd dragon-trainer
git lfs pull
uv sync
./webui.sh   # 构建 Next 前端 -> 等待就绪 -> 打开 http://127.0.0.1:20203/next
```

- 快捷脚本需要 Node.js 24.13+（`<25`）和 pnpm 11.9 来构建前端；`webui.sh` 会优先使用 nvm 下的 Node 24。
- 已有前端构建产物、只想启动后端：`ANIMA_WEB_BUILD_FRONTEND=0 ./webui.sh`。
- 只启动服务、不打开浏览器：`ANIMA_WEB_OPEN_BROWSER=0 ./webui.sh`。
- 逐步安装、V100 专属环境和局域网访问见下文「Linux 部署启动」「Windows 部署启动」与 [Linux 部署指南](docs/guidelines/linux-deployment.zh.md)。

## 文档入口

完整文档从 [docs/README.md](docs/README.md) 进入；这里会按“安装使用、训练推理、方法说明、实验记录、配置、归档”分好路。

常用入口：

- 新手部署和 WebUI 使用：[Linux 部署启动](#linux-部署启动)、[Windows 部署启动](#windows-部署启动)
- Next WebUI 使用与维护入口：[web/frontend-next/README.md](web/frontend-next/README.md)
- Next 训练配置支持“分组视图 / 积木流视图”切换，连续浏览参数并通过阶段栏快速定位，见 [配置工作台](docs/features/config-workbench.md#next-react-配置工作台)。
- 训练页模型路径与缓存卡片适配宽窄屏，路径旁可浏览服务器模型目录；目录选择需更新后端接口，选择只改草稿，见 [配置工作台](docs/features/config-workbench.md#next-react-配置工作台)。
- 训练预检会提前识别新 NF4 权重与编译的冲突；可在启动确认中勾选风险确认后继续尝试，见[训练预检与风险确认](docs/features/config-workbench.md#训练预检与风险确认)。
- Next 数据集图片工作台：在 `/next/datasets` 对应子集进入「图片工作台」，统一提供图片预览、手动蒙版编辑和打标，见 [蒙版使用说明](docs/features/manual-mask-editor.md)。
- Linux 部署：[docs/guidelines/linux-deployment.zh.md](docs/guidelines/linux-deployment.zh.md)
- 海光 BW3000（`gfx936` / DTK 26.04）专项引导：[docs/hygon_bw/README.md](docs/hygon_bw/README.md)
- 训练参考：[docs/guidelines/training.md](docs/guidelines/training.md)
- 多模型能力边界：[docs/multi_model_support.md](docs/multi_model_support.md)
- 模型训练能力矩阵：[docs/configuration/model-training-capabilities.md](docs/configuration/model-training-capabilities.md)
- 项目血缘与上游政策：[docs/project-lineage.md](docs/project-lineage.md)
- MOSS-Image 配置：[docs/configuration/moss-image.md](docs/configuration/moss-image.md)
- CLI 命令总览：`.venv/bin/python tasks.py --help`；配置诊断可用 `print-config`、`explain-config`、`config-compat`。
- AUTO 块交换（实验，默认关闭）：在 Next「设备与性能」配置，先独立预热再固定交换数；限制和验证状态见 [配置说明](docs/configuration/auto-block-swap.md)。
- 推理参考：[docs/guidelines/inference.md](docs/guidelines/inference.md)
- 文档归档：[docs/archive-index.md](docs/archive-index.md)

## 项目内容物预览：当前 Next WebUI

以下截图来自当前 Next WebUI 的实际运行界面，统一按 16:9（1920×1080）视口只读采集，使用真实数据集与真实训练历史展示主要工作区与交互布局。

<table>
  <tr>
    <td width="33%">
      <img src="image/README/project-preview/next-training-1920x1080.png" alt="Next 训练配置工作台" width="100%">
      <br><sub>训练配置工作台</sub>
    </td>
    <td width="33%">
      <img src="image/README/project-preview/next-datasets-1920x1080.png" alt="数据集蓝图工作台" width="100%">
      <br><sub>数据集蓝图工作台</sub>
    </td>
    <td width="33%">
      <img src="image/README/project-preview/next-dataset-workspace-1920x1080.png" alt="数据集图片工作台" width="100%">
      <br><sub>数据集图片工作台</sub>
    </td>
  </tr>
  <tr>
    <td width="33%">
      <img src="image/README/project-preview/next-dataset-mask-1920x1080.png" alt="手动蒙版编辑器" width="100%">
      <br><sub>手动蒙版编辑器</sub>
    </td>
    <td width="33%">
      <img src="image/README/project-preview/next-history-1920x1080.png" alt="历史任务总览" width="100%">
      <br><sub>历史任务总览</sub>
    </td>
    <td width="33%">
      <img src="image/README/project-preview/next-history-metrics-1920x1080.png" alt="训练指标与 GPU 监控" width="100%">
      <br><sub>训练指标与 GPU 监控</sub>
    </td>
  </tr>
  <tr>
    <td width="33%">
      <img src="image/README/project-preview/next-history-artifacts-1920x1080.png" alt="训练样张与权重产物" width="100%">
      <br><sub>训练样张与权重产物</sub>
    </td>
    <td width="33%">
      <img src="image/README/project-preview/next-models-1920x1080.png" alt="模型配置与能力库" width="100%">
      <br><sub>模型配置与能力库</sub>
    </td>
    <td width="33%">
      <img src="image/README/project-preview/next-data-1920x1080.png" alt="数据与空间管理" width="100%">
      <br><sub>数据与空间管理</sub>
    </td>
  </tr>
</table>

## 当前模型与能力

模型族由 `library/models/family_registry.py` 统一注册，未知组合会在配置预检或运行时明确拒绝，不会静默回退到 Anima：

- **Anima**：默认生产族，支持完整训练与 `single` / `batch` / `interactive` 推理。
- **Krea-2 Raw**：支持训练与训练预览，网络变体和显存策略以兼容矩阵为准。
- **Z-Image**：支持训练与训练预览。
- **Qwen Image 2.1**：支持 T2I/Edit 训练与训练预览，Edit 支持 1–4 张参考图。T2I 以 plain LoRA 为稳定边界并开放实验 LoKr/LoHa，Edit 与独立推理仅支持 plain LoRA。
- **MOSS-Image**：支持文生图 plain LoRA 训练与训练预览，支持 BF16/NF4 文本编码器缓存路径。组件与精度要求见 [MOSS-Image 配置](docs/configuration/moss-image.md)。

此外，项目提供：

1. WebUI 提供 LoRA、LoKr、LoHa、VeRA 和 GLoRA 变体，可用范围受模型族和任务限制。详见[方法索引](docs/methods/README.md)。
2. WebUI 中的训练方法、硬件预设、数据集配置、模型路径和 sample prompts 管理。
3. 图片 resize、VAE latent 缓存、文本编码缓存、Anima PE 特征缓存和 caption index 构建。
4. 训练队列、任务日志、历史任务分组、失败/中断任务续训和运行状态查看。
5. 训练结果预览、权重选择、prompt 预览和按模型族隔离的推理入口。
6. 命令行自动化、实验 bench、ComfyUI custom nodes、结构文档和 pytest 测试。

五个模型族均已接入 WebUI 生图测试和 `inference.py` 的 `single` / `batch` 模式。Qwen Edit 仅支持 `single`。Anima 另支持 `interactive`，其余四族仅支持 Euler 采样。各族的权重限制见[模型族能力总表](docs/multi_model_support.md)，命令示例见[推理参考](docs/guidelines/inference.md)。

## 致谢与来源

这项目不是从石头里蹦出来的。从谁那儿起步、抄了谁的东西，都摆在下面；对应的提交在[项目血缘与上游政策](docs/project-lineage.md)里能查到。不会做还不会抄吗？问题不大的啦：

- [sorryhyun/anima_lora](https://github.com/sorryhyun/anima_lora)：**起点**。2026-03-27 的初始提取、早期 Anima LoRA 训练管线和旧 WebUI 来自这里；上游作者在本仓历史里的提交停于 2026-05-27，之后的四个模型族和 Next 工作台都是自己加的。现在把上游当可选补丁来源，谈不上对齐义务。
- [WhitecrowAurora/lulynx-trainer](https://github.com/WhitecrowAurora/lulynx-trainer)：本项目非常重要的优化来源。
- [LingyeSoul/MonadForge](https://github.com/LingyeSoul/MonadForge)：lokr 换血优化，提升 450% 速度，伟大的 G8 炉。
- [Moeblack/AnimaLoraToolkit](https://github.com/Moeblack/AnimaLoraToolkit)：参考了 Anima LoRA 训练工具链、lokr 支持，配置组织和使用体验。
- [huggingface/peft](https://github.com/huggingface/peft)：loha 兼容支持。
- [DNPMBHC/DiffPipeForge](https://github.com/DNPMBHC/DiffPipeForge)：dpf 的一个分支，从中抄袭了块交换缓存和环境检测。
- [TianDongL/DiffPipeForge](https://github.com/TianDongL/DiffPipeForge)：参考了数据处理、训练流程和部分工程组织思路。
- [LoganBooker/prodigy-plus-schedule-free](https://github.com/LoganBooker/prodigy-plus-schedule-free)：用于 Prodigy Plus Schedule-Free 优化器支持。
- [kozistr/pytorch_optimizer](https://github.com/kozistr/pytorch_optimizer)：用于 CAME 等 `pytorch-optimizer` 优化器支持。

MIT 只管这堆代码；Anima 权重受 CircleStone NCL 约束，训出来的东西算权重衍生品，别拿 MIT 当挡箭牌。细节在 [NOTICE](NOTICE)。

## Linux 部署启动

Linux 按显卡架构分为两条独立路线，**不要混用**（完整步骤与排障见 [Linux 部署指南](docs/guidelines/linux-deployment.zh.md)）：

- **标准方案（CUDA 13.0 / `cu130`，推荐 Ampere+ 显卡：RTX 30/40/50 系、A100/L40S/H100 等）**：`uv sync` 自动安装 Python 3.13、`torch 2.12+cu130`、预编译 `flash-attn 2.8.3+cu130torch2.12` 与 `bitsandbytes>=0.49.2`。不要解析到 CUDA 13.2（`bitsandbytes` 尚无 `cu132` 二进制）。
- **Tesla V100 专用方案（CUDA 12.9 / `cu129`，Volta `sm_70`）**：运行 `./setup-v100-linux.sh` 安装 Python 3.13 + `torch==2.10.0+cu129` + `requirements-v100.txt`，**严禁在 V100 环境中运行普通 `uv sync`**。

先确认 NVIDIA 驱动与支持的 CUDA 版本可用：

```bash
nvidia-smi
```

安装基础工具：

```bash
sudo apt update
sudo apt install -y git git-lfs curl wget build-essential python3 python3-venv python3-pip libgl1 libglib2.0-0
git lfs install
```

安装 `uv`：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
uv --version
```

克隆项目并按显卡安装依赖：

```bash
git clone https://github.com/scvxzf1/dragon-trainer.git
cd dragon-trainer
git lfs pull

# 路线 A：Ampere+ 显卡（CUDA 13.0）
uv sync
# 如需本地 ONNX 打标（WD14 / CLTagger），可选追加：
# uv sync --extra onnx-cuda   # 或 --extra onnx-cpu

# 路线 B：Tesla V100（CUDA 12.9，独立脚本，不要再跑 uv sync）
# ./setup-v100-linux.sh
# 同机双环境共存可指定：ANIMA_VENV_DIR=.venv-v100 ./setup-v100-linux.sh
```

检查 CUDA 与核心依赖：

```bash
.venv/bin/python -c "import torch, bitsandbytes, anima_lora; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

标准路线应输出 `2.12.x+cu130 13.0 True`；V100 路线应输出 `2.10.0+cu129 12.9 True`。

登录 Hugging Face 并下载默认模型：

```bash
.venv/bin/hf auth login
.venv/bin/python tasks.py download-models
```

需要 Krea-2 时，再执行：

```bash
.venv/bin/python tasks.py download-krea2
```

启动 WebUI：

```bash
./webui.sh
```

`webui.sh` 默认会构建 Next 前端，因此需要 Node.js 24.13+（`<25`）和 pnpm 11.9（以 `web/frontend-next/package.json` 的 `engines` 为准），脚本会优先使用 nvm 下的 Node 24。若已有构建产物、只想启动后端，可跳过构建：

```bash
ANIMA_WEB_BUILD_FRONTEND=0 ./webui.sh
```

当前代码中的快捷脚本 `webui.sh` 默认监听 `127.0.0.1:20203`，等待 Next 就绪后打开 `/next`；这是本仓库脚本行为，不代表线上该端口已部署或切换。只启动服务、不打开浏览器时使用 `ANIMA_WEB_OPEN_BROWSER=0 ./webui.sh`。

直接运行 `./start_webui.sh` 时默认端口是 `20103`；手动运行 `tasks.py web` 时默认端口是 `20102`。日常使用优先选择 `./webui.sh`，它会先构建前端并等待 Next 页面就绪。

也可以手动指定监听地址和端口：

```bash
.venv/bin/python tasks.py web --host 127.0.0.1 --port 20102
```

浏览器打开：

```text
http://127.0.0.1:20102/
```

访问根路径会进入 Next UI。首次启动加载后端依赖时可能需要等待约 10–40 秒。旧 `/?ui=dragon` 和 `/?ui=classic` 地址目前仅作为兼容输入重定向到 Next，不会启动旧界面。

需要局域网访问时：

```bash
export ANIMA_WEBUI_TOKEN='替换为足够长的随机令牌'
.venv/bin/python tasks.py web --host 0.0.0.0 --port 20102
```

非本机回环地址必须设置 `ANIMA_WEBUI_TOKEN` 或传入 `--token`，否则服务会拒绝启动。首次从其他机器访问时可使用 `?token=...` 完成认证；不要把真实令牌提交到仓库或写进共享文档。

### Tesla V100（CUDA 12.9）补充说明

- V100 使用 `./setup-v100-linux.sh`（固定 `torch==2.10.0+cu129` + `requirements-v100.txt` + `uv pip install --no-deps -e .`），更新代码后按 [Linux 部署指南](docs/guidelines/linux-deployment.zh.md#16-更新项目) 的 V100 命令同步依赖，**不要执行普通 `uv sync`**。
- V100 无原生 BF16，生产训练须显式使用 `mixed_precision="fp16"` 与 `attn_mode="torch"`（SDPA，因 `configs/base.toml` 默认 `flash`）；可选先实机验证 `mem_efficient`。
- 源码版 V100 FlashAttention（`.venv/bin/python tasks.py v100-flash-install` / `v100-flash-validate`）仅用于诊断和严格验收，详见 [V100 FlashAttention 支持边界](docs/findings/v100_flash_attention_support.md)。

## Windows 部署启动

建议使用 PowerShell。先安装：

- NVIDIA 显卡驱动，并确认 `nvidia-smi` 可用。
- Git for Windows，安装后执行 `git lfs install`。
- Python 不需要手动单独管理，项目依赖优先交给 `uv`。

安装 `uv`：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv --version
```

克隆项目并安装依赖：

```powershell
git clone https://github.com/scvxzf1/dragon-trainer.git
cd dragon-trainer
git lfs pull
uv sync
```

检查 CUDA：

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

登录 Hugging Face 并下载默认模型：

```powershell
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\python.exe tasks.py download-models
```

启动 WebUI：

```powershell
.\.venv\Scripts\python.exe tasks.py web --host 127.0.0.1 --port 20102
```

浏览器打开：

```text
http://127.0.0.1:20102/
```

默认进入 Next UI。旧 `/?ui=dragon` 和 `/?ui=classic` 地址仅会重定向到 Next，不提供旧界面。

如果 PowerShell 禁止激活脚本，不需要激活虚拟环境，直接使用上面的 `.\.venv\Scripts\python.exe` 命令即可。

也可以直接双击快捷脚本：`setup_and_start.bat` 负责首次安装并启动，`start_webui.bat` 只启动已装环境，两者默认端口都是 `20103`。

## 启动后怎么用

当前用户界面为 Next。Next 页面中的错误恢复入口用于返回训练配置；界面使用说明和开发、验收命令见 [Next 前端 README](web/frontend-next/README.md)。旧版 Dragon/classic 的实现记录已归档至 [退役指南](_archive/docs/features/dragon-ui.md)，仅供维护历史参考。

1. 在 WebUI 里确认基础模型、文本编码器和 VAE 路径。
2. 导入或创建数据集配置。
3. 先执行预处理，生成对应模型族的 latent 和文本缓存。缓存命名与复用边界见[模型族能力总表](docs/multi_model_support.md)。
4. 选择训练方法和硬件预设。
5. 加入训练队列或直接启动训练。
6. 在历史任务里查看日志、曲线、预览图和续训入口。

默认模型路径：

```text
models/diffusion_models/anima-base-v1.0.safetensors
models/text_encoders/qwen_3_06b_base.safetensors
models/vae/qwen_image_vae.safetensors
```

上述路径对应默认 Anima 配置。Krea-2、Z-Image、Qwen Image 2.1 和 MOSS-Image 使用各自方法配置中的组件路径，请以 `configs/methods/` 和对应配置文档为准。如果模型放在别处，可以在 WebUI 的 **全局模型配置** 中改成实际路径。

## 常用命令

完整命令面以 `.venv/bin/python tasks.py --help` 为准，下表只列高频入口：

| 目的 | 命令 |
| --- | --- |
| 启动 WebUI（默认端口 20102） | `.venv/bin/python tasks.py web --host 127.0.0.1 --port 20102` |
| 构建并发布 Next 前端 | `.venv/bin/python tasks.py web-next-build` |
| Next 前端类型检查与单测 | `.venv/bin/python tasks.py web-next-check` |
| 预览线上更新计划 | `.venv/bin/python tasks.py update --dry-run` |
| 检查 ComfyUI 节点内置副本与源码的差异 | `.venv/bin/python tasks.py vendor-sync --check` |
| 下载默认模型 / Krea-2 | `.venv/bin/python tasks.py download-models`、`download-krea2` |
| 查看合并后的训练配置 | `.venv/bin/python tasks.py print-config METHOD=<name> PRESET=<name>` |
| 快速冒烟测试 | `timeout 60 .venv/bin/python tasks.py test-fast` |
