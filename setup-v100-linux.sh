#!/usr/bin/env bash
# ============================================================
# Dragon Trainer — Tesla V100 (sm_70) 专用安装脚本 (Linux / CUDA 12.9)
# ============================================================
# 使用 Python 3.13 + torch==2.10.0+cu129 + torchvision==0.25.0+cu129；
# 基础依赖阶段不从索引安装 flash-attn（避免安装不兼容的 Ampere wheel）。
# 如需测试源码版 V100 FlashAttention，可在安装后通过
# `tasks.py v100-flash-install` + `tasks.py v100-flash-validate` 单独构建并验收。
#
# 用法:
#   chmod +x setup-v100-linux.sh
#   ./setup-v100-linux.sh
#
# 可选环境变量:
#   ANIMA_VENV_DIR=.venv-v100    指定虚拟环境目录（默认 .venv）
#   ANIMA_SKIP_CUDA=1            跳过系统 CUDA 12.x nvcc 检查
#   ANIMA_INSTALL_V100_FLASH=1   安装后额外从固定源码构建 flash-attention-v100
#   V100_FLASH_CUDA_HOME=...     显式指定 CUDA 12.9 toolkit 目录
#   ANIMA_V100_ONNX=cuda|cpu     可选安装本地打标 ONNX Runtime（默认不装）
# ============================================================

set -euo pipefail

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

say()  { echo -e "${CYAN}==>${NC} $*"; }
ok()   { echo -e "${GREEN}✓${NC} $*"; }
warn() { echo -e "${YELLOW}警告:${NC} $*"; }
die()  { echo -e "${RED}错误:${NC} $*" >&2; exit 1; }

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# ============================================================
# 1. 检查系统依赖
# ============================================================
say "检查系统依赖 ..."

command -v curl >/dev/null 2>&1 || die "需要 curl"
command -v tar >/dev/null 2>&1 || die "需要 tar"
command -v git >/dev/null 2>&1 || die "需要 git（diffusers / sam3 等依赖从 Git 拉取）"

if command -v gcc >/dev/null 2>&1; then
    ok "C 编译器已就绪: $(gcc --version | head -1)"
else
    warn "未检测到 gcc（建议安装 build-essential，用于 Triton / torch.compile 与部分扩展）"
fi

# ============================================================
# 2. 安装 / 检查 uv
# ============================================================
say "检查 uv ..."

if ! command -v uv >/dev/null 2>&1; then
    say "安装 uv (https://astral.sh/uv)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    if [ -f "$HOME/.local/bin/env" ]; then
        # shellcheck disable=SC1091
        . "$HOME/.local/bin/env"
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi
fi

if command -v uv >/dev/null 2>&1; then
    UV_VERSION=$(uv --version 2>&1 | awk '{print $2}')
    ok "uv 已安装: $UV_VERSION"
else
    die "uv 安装失败；请打开新终端并重新运行"
fi

# ============================================================
# 3. 检查 NVIDIA 驱动与 CUDA 12.x Toolkit
# ============================================================
say "检查 NVIDIA 驱动与 CUDA 12.x 兼容性 ..."

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 4 || true
else
    warn "未检测到 nvidia-smi，请确认宿主机 NVIDIA 驱动已正确安装"
fi

find_cuda12_nvcc() {
    for n in \
        "${V100_FLASH_CUDA_HOME:-}/bin/nvcc" \
        "${CUDA_HOME:-}/bin/nvcc" \
        /usr/local/cuda-12.9/bin/nvcc \
        /usr/local/cuda-12.*/bin/nvcc \
        /usr/local/cuda/bin/nvcc \
        "$(command -v nvcc 2>/dev/null || true)"; do
        [ -n "$n" ] && [ -x "$n" ] || continue
        if "$n" --version 2>/dev/null | grep -qE 'release 12\.[0-9]'; then
            echo "$n"
            return 0
        fi
    done
    return 1
}

CUDA12_NVCC="$(find_cuda12_nvcc || true)"
if [ -n "$CUDA12_NVCC" ]; then
    CUDA_VERSION=$("$CUDA12_NVCC" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | head -1)
    ok "CUDA 12 toolkit 检测成功: $CUDA_VERSION ($CUDA12_NVCC)"
elif [ -n "${ANIMA_SKIP_CUDA:-}" ]; then
    say "ANIMA_SKIP_CUDA 已设置 — 跳过 CUDA toolkit 检查"
else
    warn "未检测到 CUDA 12.x toolkit (nvcc)"
    warn "torch==2.10.0+cu129 自带 CUDA 12.9 runtime，常规训练可直接运行；"
    warn "但 torch.compile/Triton 或源码构建 flash-attention-v100 需要系统 CUDA 12.9 toolkit。"
    warn "下载地址: https://developer.nvidia.com/cuda-12-9-0-download-archive"
    warn "或设置 ANIMA_SKIP_CUDA=1 跳过此检查继续安装"
    read -p "是否继续安装？(y/N) " -n 1 -r
    echo
    [[ $REPLY =~ ^[Yy]$ ]] || die "安装已取消"
fi

# ============================================================
# 4. 创建 V100 专用 Python 3.13 虚拟环境
# ============================================================
VENV_DIR="${ANIMA_VENV_DIR:-.venv}"
say "准备 V100 专用虚拟环境 ($VENV_DIR) ..."

if [ -d "$VENV_DIR" ]; then
    warn "$VENV_DIR 已存在"
    read -p "是否删除并重新创建？(y/N) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf "$VENV_DIR"
        say "已删除旧的虚拟环境"
    else
        say "复用现有虚拟环境"
    fi
fi

if [ ! -d "$VENV_DIR" ]; then
    uv venv "$VENV_DIR" --python 3.13
    ok "已创建 $VENV_DIR (Python 3.13)"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
PY="$VENV_DIR/bin/python"
ok "虚拟环境已激活: $VIRTUAL_ENV ($("$PY" --version))"

# ============================================================
# 5. 安装 V100 兼容依赖（cu129，不安装默认 Ampere flash-attn）
# ============================================================
say "安装 V100 兼容依赖 (CUDA 12.9) ..."

export UV_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu129"
export UV_INDEX_STRATEGY="unsafe-best-match"

say "安装 torch==2.10.0+cu129 和 torchvision==0.25.0+cu129 ..."
uv pip install torch==2.10.0+cu129 torchvision==0.25.0+cu129 \
    --index-url https://download.pytorch.org/whl/cu129 \
    --quiet
ok "torch 和 torchvision 安装完成"

say "验证 torch 安装 ..."
"$PY" -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, 可用: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

say "安装项目依赖 (requirements-v100.txt) ..."
if [ -f "requirements-v100.txt" ]; then
    uv pip install -r requirements-v100.txt \
        --extra-index-url https://download.pytorch.org/whl/cu129 \
        --index-strategy unsafe-best-match \
        --quiet
    ok "依赖安装完成"
else
    die "未找到 requirements-v100.txt，请确保在项目根目录执行"
fi

say "以 editable 模式注册本仓库包（不覆盖已锁定的 torch 版本） ..."
uv pip install --no-deps -e . --quiet
ok "项目包注册完成"

if [ "${ANIMA_V100_ONNX:-}" = "cuda" ]; then
    say "安装可选本地打标依赖: onnxruntime-gpu ..."
    uv pip install "onnxruntime-gpu>=1.20.0,<2.0" --quiet
    ok "onnxruntime-gpu 安装完成"
elif [ "${ANIMA_V100_ONNX:-}" = "cpu" ]; then
    say "安装可选本地打标依赖: onnxruntime ..."
    uv pip install "onnxruntime>=1.20.0,<2.0" --quiet
    ok "onnxruntime 安装完成"
fi

# ============================================================
# 6. 配置 V100 环境变量
# ============================================================
say "配置 V100 运行环境变量 ..."

ENV_FILE="$VENV_DIR/bin/activate"
if ! grep -q "# anima_lora V100 optimizations" "$ENV_FILE" 2>/dev/null; then
    cat >> "$ENV_FILE" << 'EOF'

# anima_lora V100 optimizations
export ANIMA_V100_FLASH_STABILITY="off"
export ANIMA_DEBUG_FINITE="0"
EOF
    ok "已写入 V100 环境变量到 $ENV_FILE"
else
    say "环境变量已配置"
fi

# ============================================================
# 6.1 可选：从固定源码构建 V100 FlashAttention（实验/诊断用）
# ============================================================
if [ "${ANIMA_INSTALL_V100_FLASH:-0}" = "1" ]; then
    V100_FLASH_CUDA_HOME="${V100_FLASH_CUDA_HOME:-${CUDA_HOME:-}}"
    if [ -z "$V100_FLASH_CUDA_HOME" ] && [ -n "$CUDA12_NVCC" ]; then
        V100_FLASH_CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$CUDA12_NVCC")")")"
    fi
    [ -n "$V100_FLASH_CUDA_HOME" ] || die "无法定位 CUDA 12.9 toolkit；请设置 V100_FLASH_CUDA_HOME"
    say "构建 flash-attention-v100 c91cad40 (cp313) ..."
    "$PY" tasks.py v100-flash-install --cuda-home "$V100_FLASH_CUDA_HOME"
    warn "Flash wheel 已安装但尚未验收；请按 docs/findings/v100_flash_attention_support.md 运行 v100-flash-validate"
else
    say "未安装 V100 FlashAttention（生产默认推荐 attn_mode=torch；显式源码构建请设 ANIMA_INSTALL_V100_FLASH=1）"
fi

# ============================================================
# 7. 验证安装
# ============================================================
say "验证关键包 ..."

"$PY" << 'EOF'
import sys
import importlib

packages = [
    ('torch', 'PyTorch'),
    ('torchvision', 'TorchVision'),
    ('accelerate', 'Accelerate'),
    ('transformers', 'Transformers'),
    ('diffusers', 'Diffusers'),
    ('safetensors', 'SafeTensors'),
    ('einops', 'Einops'),
    ('bitsandbytes', 'BitsAndBytes'),
    ('aiohttp', 'aiohttp'),
    ('toml', 'toml'),
    ('anima_lora', 'anima_lora'),
]

print("\n已安装的关键包:")
print("-" * 55)
all_ok = True
for pkg, name in packages:
    try:
        mod = importlib.import_module(pkg)
        version = getattr(mod, '__version__', 'editable/ok')
        print(f"  ✓ {name:20} {version}")
    except ImportError:
        print(f"  ✗ {name:20} 未安装")
        all_ok = False

print("-" * 55)
if not all_ok:
    print("错误: 部分关键包未安装")
    sys.exit(1)
print("所有关键包验证通过！")
EOF

# ============================================================
# 完成
# ============================================================
echo
echo -e "${GREEN}============================================================${NC}"
echo -e "${GREEN}  V100 (CUDA 12.9) 环境安装完成！${NC}"
echo -e "${GREEN}============================================================${NC}"
echo
echo "  重要注意事项："
echo "  ---------------------------------------------------------"
echo "  1. 严禁在 V100 环境中执行普通 \`uv sync\`（会覆盖为 cu130 + Ampere flash-attn）。"
echo "     更新依赖请重新运行 \`./setup-v100-linux.sh\` 或："
echo "     uv pip install -r requirements-v100.txt --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match"
echo ""
echo "  2. V100 生产训练推荐参数（注意 configs/base.toml 默认 attn_mode=\"flash\"，需显式覆盖）："
echo "     mixed_precision = \"fp16\""
echo "     attn_mode = \"torch\"        # SDPA；可按需实机验证 mem_efficient"
echo "     torch_compile = true       # 支持编译的模型族可开启"
echo "     gradient_checkpointing = true"
echo ""
echo "  3. 源码版 V100 FlashAttention（仅实验/诊断）："
echo "     $PY tasks.py v100-flash-install"
echo "     $PY tasks.py v100-flash-validate"
echo ""
echo "  4. 启动训练或 WebUI："
echo "     $PY tasks.py lora --mixed_precision fp16 --attn_mode torch"
echo "     $PY tasks.py web --host 127.0.0.1 --port 20102"
echo "  ---------------------------------------------------------"
echo
