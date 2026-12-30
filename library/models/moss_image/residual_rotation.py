"""MOSS 残差流在线正交旋转。

移植自上游 ``moss-image-lora-trainer`` revision ``c3182c0``。该模块只提供
独立的坐标变换，不修改底模权重，也不连接 MOSS 的训练或推理入口。

Hadamard 模式构造 ``Q = (Q3 ⊗ H) · diag(signs) · P``。支持的隐藏维为
``2^k`` 或 ``3×2^k``，所有因子都是正交的。低精度输入在 FP32 中计算，
输出恢复输入 dtype 和 device。
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

__all__ = [
    "RESIDUAL_ROTATION_MODES",
    "apply_residual_rotation",
    "normalize_residual_rotation_mode",
    "validate_residual_rotation_dim",
]

RESIDUAL_ROTATION_MODES = ("none", "hadamard")
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_ROTATION_PARAM_CACHE: dict[tuple[int, str, torch.dtype], "_RotationParams"] = {}


class _RotationParams(NamedTuple):
    groups: int
    block: int
    perm: torch.Tensor
    inv_perm: torch.Tensor
    signs: torch.Tensor
    q3: torch.Tensor | None


def normalize_residual_rotation_mode(mode: object) -> str:
    """归一化残差旋转模式，未知值直接拒绝。"""
    normalized = "none" if mode is None else str(mode).strip().lower()
    if normalized not in RESIDUAL_ROTATION_MODES:
        raise ValueError(
            f"未知残差旋转模式: {mode!r}（支持 {' / '.join(RESIDUAL_ROTATION_MODES)}）"
        )
    return normalized


def _factorize_dim(dim: int) -> tuple[int, int]:
    """返回 ``(groups, block)``，其中 ``dim = groups × block``。"""
    if type(dim) is not int or dim < 2:
        raise ValueError(f"残差旋转通道数必须为不小于 2 的整数，收到 {dim!r}")
    groups = dim
    block = 1
    while groups % 2 == 0:
        groups //= 2
        block *= 2
    if groups not in (1, 3):
        raise ValueError(f"Hadamard 残差旋转仅支持 dim=2^k 或 3×2^k，收到 dim={dim}")
    return groups, block


def validate_residual_rotation_dim(dim: int) -> None:
    """校验隐藏维是否支持 Hadamard 旋转构造。"""
    _factorize_dim(dim)


def _validate_input(x: object) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise ValueError("残差旋转输入必须是 torch.Tensor")
    if x.ndim == 0 or x.shape[-1] <= 0:
        raise ValueError("残差旋转输入必须至少有一维且最后一维为正通道数")
    if x.dtype not in _SUPPORTED_DTYPES:
        supported = ", ".join(str(dtype).removeprefix("torch.") for dtype in _SUPPORTED_DTYPES)
        raise ValueError(f"残差旋转不支持输入 dtype={x.dtype}，支持 {supported}")
    if x.layout != torch.strided:
        raise ValueError("残差旋转输入必须是稠密 strided 张量")
    return x


def _fwht_last_dim(tensor: torch.Tensor, size: int) -> torch.Tensor:
    """对最后一维执行规范化 Walsh-Hadamard 变换。"""
    if size == 1:
        return tensor
    h = tensor
    step = 1
    while step < size:
        h = h.reshape(*tensor.shape[:-1], -1, 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.cat((a + b, a - b), dim=-1)
        step *= 2
    return h.reshape(*tensor.shape) * (1.0 / math.sqrt(size))


def _build_params(dim: int, device: torch.device, compute_dtype: torch.dtype) -> _RotationParams:
    groups, block = _factorize_dim(dim)
    positions = torch.arange(dim, dtype=torch.long, device="cpu")
    if groups == 1:
        perm = positions
    else:
        group_index = positions // block
        block_index = positions % block
        # 将相邻输入通道轮流分配到各个块，形成 Q3 的三组输入。
        perm = block_index * groups + group_index
    inv_perm = torch.argsort(perm)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(0x4D4F5353)
    signs = torch.where(torch.rand(dim, generator=generator, device="cpu") > 0.5, 1.0, -1.0)

    q3: torch.Tensor | None = None
    if groups == 3:
        root2 = math.sqrt(2.0)
        root3 = math.sqrt(3.0)
        root6 = math.sqrt(6.0)
        q3 = torch.tensor(
            [
                [1.0 / root3, 1.0 / root3, 1.0 / root3],
                [1.0 / root2, -1.0 / root2, 0.0],
                [1.0 / root6, 1.0 / root6, -2.0 / root6],
            ],
            dtype=compute_dtype,
            device=device,
        )
    return _RotationParams(
        groups=groups,
        block=block,
        perm=perm.to(device=device),
        inv_perm=inv_perm.to(device=device),
        signs=signs.to(device=device, dtype=compute_dtype),
        q3=q3,
    )


def _get_params(dim: int, device: torch.device, compute_dtype: torch.dtype) -> _RotationParams:
    key = (dim, str(device), compute_dtype)
    params = _ROTATION_PARAM_CACHE.get(key)
    if params is None:
        params = _build_params(dim, device, compute_dtype)
        _ROTATION_PARAM_CACHE[key] = params
    return params


def _apply_q3(q3: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    # 保持 Q3 与 Hadamard 使用相同计算精度，避免 autocast 将 einsum 降为 BF16。
    with torch.autocast(device_type=h.device.type, enabled=False):
        return torch.einsum("ij,...jk->...ik", q3, h)


def apply_residual_rotation(
    x: torch.Tensor,
    *,
    inverse: bool = False,
    mode: object = "hadamard",
) -> torch.Tensor:
    """对张量最后一维施加 ``Q`` 或 ``Qᵀ``，输入张量不会被修改。

    ``mode='none'`` 是经过校验的恒等变换，``mode='hadamard'`` 执行在线
    正交旋转。隐藏维的限制只适用于 Hadamard 模式。
    """
    tensor = _validate_input(x)
    if type(inverse) is not bool:
        raise ValueError(f"inverse 必须是 bool，收到 {inverse!r}")
    normalized_mode = normalize_residual_rotation_mode(mode)
    if normalized_mode == "none":
        return tensor

    dim = tensor.shape[-1]
    original_dtype = tensor.dtype
    compute_dtype = original_dtype if original_dtype in (torch.float32, torch.float64) else torch.float32
    params = _get_params(dim, tensor.device, compute_dtype)
    shape = tensor.shape
    h = tensor.to(dtype=compute_dtype)
    if not inverse:
        h = (h[..., params.perm] * params.signs).reshape(*shape[:-1], params.groups, params.block)
        h = _fwht_last_dim(h, params.block)
        if params.q3 is not None:
            h = _apply_q3(params.q3, h)
    else:
        h = h.reshape(*shape[:-1], params.groups, params.block)
        if params.q3 is not None:
            h = _apply_q3(params.q3.T, h)
        h = _fwht_last_dim(h, params.block)
        h = h.reshape(*shape) * params.signs
        h = h[..., params.inv_perm]
    return h.reshape(*shape).to(dtype=original_dtype)
