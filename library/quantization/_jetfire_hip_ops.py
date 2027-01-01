"""Lazy native Hygon BW (gfx936) HIP backend for fast rowwise INT8 training."""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import weakref
from contextlib import contextmanager, nullcontext
from functools import cache, partial
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from library.runtime.device_backend import is_rocm_backend

logger = logging.getLogger(__name__)

_HIP_SRC = Path(__file__).resolve().parent / "csrc" / "hip" / "jetfire_bw_kernels.hip"
_BACKEND_ENV = "DRAGON_BW_INT8_BACKEND"
_VALID_MODES = {"rocblas", "mmac", "off"}

_LOCK = threading.RLock()
_LIB: Any = None
_LOAD_FAILED: str | None = None
_STREAM_CACHE: dict[int, int] = {}
_SHARED_PREQUANT = threading.local()


def bw_int8_backend_mode() -> str:
    """Return 'off', 'rocblas', or 'mmac' (explicit opt-in on Hygon BW ROCm)."""
    raw = os.environ.get(_BACKEND_ENV, "").strip().lower()
    if not raw or raw in {"0", "false", "no", "off", "none"}:
        return "off"
    if raw in {"1", "true", "yes", "on", "auto", "rocblas"}:
        return "rocblas"
    if raw in {"mmac", "v_mmac"}:
        return "mmac"
    logger.warning("Unknown %s=%r, disabling BW native INT8 backend", _BACKEND_ENV, raw)
    return "off"


def _find_hipcc() -> str | None:
    for cand in (
        "/opt/dtk/bin/hipcc",
        "/opt/rocm/bin/hipcc",
        shutil.which("hipcc"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _detect_offload_arch(device: torch.device | int | None = None) -> str | None:
    try:
        if isinstance(device, str):
            device = torch.device(device)
        if isinstance(device, torch.device) and device.type != "cuda":
            device = None
        props = torch.cuda.get_device_properties(device)
        gcn = str(getattr(props, "gcnArchName", "") or "")
        arch = gcn.split(":", 1)[0].strip()
        return arch if arch.startswith("gfx") else None
    except Exception:
        return None


def _cache_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    d = base / "dragon_trainer" / "hip"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _bind_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.bw_quant_rw_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.bw_quant_rw_bf16.restype = ctypes.c_int
    lib.bw_epilogue_i32_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.bw_epilogue_i32_bf16.restype = ctypes.c_int
    lib.bw_epilogue_i32_bf16_lora16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.bw_epilogue_i32_bf16_lora16.restype = ctypes.c_int
    lib.bw_mmac_rw_128x128_k64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.bw_mmac_rw_128x128_k64.restype = ctypes.c_int
    return lib


def ensure_bw_hip_loaded(device: torch.device | int | None = None) -> ctypes.CDLL | None:
    """Lazily compile and load the native gfx936 HIP INT8 library."""
    global _LIB, _LOAD_FAILED
    if _LIB is not None:
        return _LIB
    if _LOAD_FAILED is not None:
        return None
    if not is_rocm_backend() or sys.platform != "linux" or not torch.cuda.is_available():
        return None
    if not _HIP_SRC.is_file():
        _LOAD_FAILED = f"Missing HIP source: {_HIP_SRC}"
        return None
    with _LOCK:
        if _LIB is not None:
            return _LIB
        if _LOAD_FAILED is not None:
            return None
        hipcc = _find_hipcc()
        if not hipcc:
            _LOAD_FAILED = "hipcc not found"
            logger.warning("BW native INT8 disabled: hipcc not found")
            return None
        arch = _detect_offload_arch(device)
        if not arch:
            _LOAD_FAILED = "Unable to detect ROCm gfx arch"
            return None
        try:
            digest = hashlib.sha256(_HIP_SRC.read_bytes()).hexdigest()[:12]
            so_path = _cache_dir() / f"jetfire_bw_{arch}_{digest}.so"
            if not so_path.is_file():
                with tempfile.TemporaryDirectory(dir=so_path.parent) as tmp:
                    tmp_so = Path(tmp) / so_path.name
                    cmd = [
                        hipcc, "-O3", f"--offload-arch={arch}",
                        "-std=c++17", "-shared", "-fPIC",
                        str(_HIP_SRC), "-o", str(tmp_so),
                    ]
                    subprocess.run(cmd, check=True, capture_output=True, text=True)
                    tmp_so.replace(so_path)
            _LIB = _bind_symbols(ctypes.CDLL(str(so_path)))
            logger.info("Loaded Hygon BW native INT8 HIP backend: %s (arch=%s)", so_path.name, arch)
            return _LIB
        except Exception as exc:
            _LOAD_FAILED = str(exc)
            logger.warning("Failed to build/load BW native INT8 HIP backend: %s", exc)
            return None


def _current_stream_ptr(device: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)


@torch.no_grad()
def bw_pack_weight_rowwise(
    weight: torch.Tensor, *, backend: str = "rocblas", pack_device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack BF16 weight [N, K] into per-out-channel INT8 + FP32 scale [N].

    ``rocblas`` stores ``W_qt [K, N]`` contiguous (1.92x faster on MOSS_ffn_up!).
    ``mmac`` stores ``W_q [N, K]`` contiguous for the native v_mmac kernel.
    """
    dev = pack_device if pack_device is not None else weight.device
    w = weight.detach().to(device=dev, dtype=torch.float32)
    amax = w.abs().amax(dim=1)
    scale = (amax / 127.0).clamp_min(0.0).to(torch.float32)
    inv_s = torch.where(amax > 0, 127.0 / amax.clamp_min(1e-30), torch.zeros_like(amax))
    q = (w * inv_s[:, None]).round().clamp(-127.0, 127.0).to(torch.int8)
    if backend == "rocblas":
        return q.T.contiguous(), scale.contiguous()
    return q.contiguous(), scale.contiguous()


def bw_quantize_rowwise(
    x_2d: torch.Tensor, lib: ctypes.CDLL, *, col_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x_2d.shape
    q = torch.empty((m, k), dtype=torch.int8, device=x_2d.device)
    s = torch.empty((m,), dtype=torch.float32, device=x_2d.device)
    cs_ptr = ctypes.c_void_p(col_scale.data_ptr()) if col_scale is not None else ctypes.c_void_p(0)
    rc = lib.bw_quant_rw_bf16(
        ctypes.c_void_p(x_2d.data_ptr()), cs_ptr,
        ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(s.data_ptr()),
        m, k, _current_stream_ptr(x_2d.device),
    )
    if rc != 0:
        raise RuntimeError(f"bw_quant_rw_bf16 failed with HIP error {rc}")
    return q, s


def _prequant_key(x: torch.Tensor):
    # Inference tensors have no version counter, so mutations cannot be detected.
    if (x.ndim not in (2, 3) or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or not x.numel() or x.is_inference() or x.is_neg()):
        return None
    return x.device, x.data_ptr(), x.shape, x._version


def _shared_prequant_for(x: torch.Tensor):
    slot = getattr(_SHARED_PREQUANT, "slot", None)
    if slot is not None and slot[0] == _prequant_key(x):
        return slot[1]
    return None


@contextmanager
def shared_bw_prequant(x: torch.Tensor, q_x: torch.Tensor, s_x: torch.Tensor):
    """Expose rowwise codes only to matching projections in this forward scope."""
    key = _prequant_key(x)
    if key is None:
        yield
        return
    k = x.shape[-1]
    m = x.numel() // k
    if (q_x.shape != (m, k) or s_x.shape != (m,) or q_x.device != x.device or s_x.device != x.device
            or q_x.dtype != torch.int8 or s_x.dtype != torch.float32
            or not q_x.is_contiguous() or not s_x.is_contiguous()):
        raise ValueError("Expected contiguous BW rowwise INT8 [M,K] and FP32 [M] on the input device")
    previous = getattr(_SHARED_PREQUANT, "slot", None)
    _SHARED_PREQUANT.slot = key, (q_x, s_x)
    try:
        yield
    finally:
        if previous is None:
            del _SHARED_PREQUANT.slot
        else:
            _SHARED_PREQUANT.slot = previous


def bw_qkv_prequant(x: torch.Tensor):
    """Quantize once for three native projections unless norm1 already supplied the codes."""
    if (not x.is_cuda or not is_rocm_backend() or _prequant_key(x) is None
            or _shared_prequant_for(x) is not None or x.shape[-1] % 8 or x.numel() // x.shape[-1] < 17):
        return nullcontext()
    switch = os.environ.get("DRAGON_BW_HIP_SHARE_QKV_QUANT")
    enabled = bw_int8_backend_mode() != "off" if switch is None else switch == "1"
    if not enabled:
        return nullcontext()
    lib = ensure_bw_hip_loaded(x.device)
    if lib is None:
        return nullcontext()
    q_x, s_x = bw_quantize_rowwise(x.view(-1, x.shape[-1]), lib)
    return shared_bw_prequant(x, q_x, s_x)


def _bw_fwd_2d(
    x_2d: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    backend: str,
    lib: ctypes.CDLL,
    prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    m, k = x_2d.shape
    n = w_packed.shape[1] if backend == "rocblas" else w_packed.shape[0]
    stream = _current_stream_ptr(x_2d.device)
    if x_2d.dtype != torch.bfloat16 or not x_2d.is_contiguous():
        x_2d = x_2d.to(torch.bfloat16).contiguous()
    if bias is not None and (bias.dtype != torch.bfloat16 or not bias.is_contiguous()):
        bias = bias.to(torch.bfloat16).contiguous()
    b_ptr = ctypes.c_void_p(bias.data_ptr()) if bias is not None else ctypes.c_void_p(0)

    # Small M or unaligned shapes fall back cleanly to BF16 dequant linear.
    if m < 17 or (k & 7) != 0 or (n & 7) != 0:
        if backend == "rocblas":
            w_bf = (w_packed.T.to(torch.float32) * w_scale[:, None]).to(torch.bfloat16)
        else:
            w_bf = (w_packed.to(torch.float32) * w_scale[:, None]).to(torch.bfloat16)
        return F.linear(x_2d, w_bf, bias)

    q_x, s_x = prequant if prequant is not None else bw_quantize_rowwise(x_2d, lib)
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x_2d.device)

    if backend == "mmac" and (m & 127) == 0 and (n & 127) == 0 and (k & 63) == 0:
        rc = lib.bw_mmac_rw_128x128_k64(
            ctypes.c_void_p(q_x.data_ptr()), ctypes.c_void_p(w_packed.data_ptr()),
            ctypes.c_void_p(s_x.data_ptr()), ctypes.c_void_p(w_scale.data_ptr()),
            b_ptr, ctypes.c_void_p(y.data_ptr()), m, n, k, stream,
        )
        if rc != 0:
            raise RuntimeError(f"bw_mmac_rw_128x128_k64 failed with HIP error {rc}")
        return y

    w_rhs = w_packed if backend == "rocblas" else w_packed.T
    c_i32 = torch._int_mm(q_x, w_rhs)
    rc = lib.bw_epilogue_i32_bf16(
        ctypes.c_void_p(c_i32.data_ptr()),
        ctypes.c_void_p(s_x.data_ptr()), ctypes.c_void_p(w_scale.data_ptr()),
        b_ptr, ctypes.c_void_p(y.data_ptr()), m, n, stream,
    )
    if rc != 0:
        raise RuntimeError(f"bw_epilogue_i32_bf16 failed with HIP error {rc}")
    return y


def _bw_bwd_weight(w_packed, backend, w_packed_t):
    if backend != "rocblas":
        return w_packed
    return w_packed_t if w_packed_t is not None else w_packed.T


def _bw_bwd_mm(dy_2d, w_packed, w_scale, backend, lib, w_packed_t=None):
    # dX = (dY * w_scale[None, :]) @ W_q. Both epilogues use only the row scale.
    q_dy, s_dy = bw_quantize_rowwise(dy_2d, lib, col_scale=w_scale)
    w_mat = _bw_bwd_weight(w_packed, backend, w_packed_t)
    return torch._int_mm(q_dy, w_mat), s_dy


def _bw_bwd_2d(
    dy_2d: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    backend: str,
    lib: ctypes.CDLL,
    w_packed_t: torch.Tensor | None = None,
) -> torch.Tensor:
    m, n = dy_2d.shape
    k = w_packed.shape[0] if backend == "rocblas" else w_packed.shape[1]
    stream = _current_stream_ptr(dy_2d.device)
    if dy_2d.dtype != torch.bfloat16 or not dy_2d.is_contiguous():
        dy_2d = dy_2d.to(torch.bfloat16).contiguous()

    if m < 17 or (n & 7) != 0 or (k & 7) != 0:
        w_mat = _bw_bwd_weight(w_packed, backend, w_packed_t)
        w_bf = (w_mat.to(torch.float32) * w_scale[:, None]).to(torch.bfloat16)
        return dy_2d @ w_bf

    c_i32, s_dy = _bw_bwd_mm(dy_2d, w_packed, w_scale, backend, lib, w_packed_t)
    dx = torch.empty((m, k), dtype=torch.bfloat16, device=dy_2d.device)
    rc = lib.bw_epilogue_i32_bf16(
        ctypes.c_void_p(c_i32.data_ptr()),
        ctypes.c_void_p(s_dy.data_ptr()), ctypes.c_void_p(0),
        ctypes.c_void_p(0), ctypes.c_void_p(dx.data_ptr()), m, k, stream,
    )
    if rc != 0:
        raise RuntimeError(f"bw_epilogue_i32_bf16(row) failed with HIP error {rc}")
    return dx


def _bw_output_dtype(x: torch.Tensor) -> torch.dtype:
    """Match F.linear output dtype under AMP autocast (e.g. Qwen 2.1 fp32 LayerNorm->bf16 linear)."""
    if x.is_cuda and torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type)
    return x.dtype


class _BWRowwiseLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_packed, w_scale, bias, backend, lib, w_packed_t=None):
        ctx.save_for_backward(w_packed, w_scale, w_packed_t)
        ctx.backend = backend
        ctx.lib = lib
        ctx.orig_dtype = x.dtype
        ctx.orig_shape = x.shape
        out_dtype = _bw_output_dtype(x)
        x_2d = x.reshape(-1, x.shape[-1])
        out = _bw_fwd_2d(x_2d, w_packed, w_scale, bias, backend, lib, _shared_prequant_for(x))
        return out.reshape(*x.shape[:-1], out.shape[-1]).to(out_dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        w_packed, w_scale, w_packed_t = ctx.saved_tensors
        dy_2d = dy.reshape(-1, dy.shape[-1])
        dx = _bw_bwd_2d(dy_2d, w_packed, w_scale, ctx.backend, ctx.lib, w_packed_t)
        return (dx.reshape(ctx.orig_shape).to(ctx.orig_dtype),) + (None,) * (len(ctx.needs_input_grad) - 1)


def bw_rowwise_linear(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    backend: str = "rocblas",
    lib: ctypes.CDLL | None = None,
    w_packed_t: torch.Tensor | None = None,
) -> torch.Tensor:
    if lib is None:
        lib = ensure_bw_hip_loaded(x.device)
        if lib is None:
            raise RuntimeError("Hygon BW native HIP INT8 backend is unavailable")
    if w_scale.dtype == torch.int32:
        w_scale = w_scale.view(torch.float32)
    elif w_scale.dtype != torch.float32:
        w_scale = w_scale.to(torch.float32)
    if w_packed.device != x.device:
        w_packed = w_packed.to(x.device)
        w_scale = w_scale.to(x.device)
    if w_packed_t is not None and w_packed_t.device != x.device:
        w_packed_t = w_packed_t.to(x.device)
    if bias is not None and bias.device != x.device:
        bias = bias.to(x.device)
    return _BWRowwiseLinearFn.apply(x, w_packed, w_scale, bias, backend, lib, w_packed_t)


def make_bw_rowwise_forward(
    layer: nn.Linear, *, backend: str, pack_device: torch.device | str | None = None,
):
    """Pack a frozen nn.Linear into BW rowwise INT8 and return (forward, freed_bytes, packed_bytes)."""
    lib = ensure_bw_hip_loaded(pack_device)
    if lib is None:
        raise RuntimeError("Hygon BW native HIP INT8 backend unavailable")
    freed = int(layer.weight.numel() * layer.weight.element_size())
    w_packed, w_scale = bw_pack_weight_rowwise(layer.weight, backend=backend, pack_device=pack_device)
    packed = int(w_packed.numel() * w_packed.element_size() + w_scale.numel() * w_scale.element_size())
    # rocBLAS uses [K, N] for forward and optionally a contiguous [N, K] for dX.
    w_packed_t = None
    if backend == "rocblas" and os.environ.get("DRAGON_BW_INT8_CACHE_WT", "0") == "1":
        w_packed_t = w_packed.T.contiguous()
        packed += w_packed_t.numel() * w_packed_t.element_size()
    # Store FP32 scale bits as int32 so model.to(bf16/fp16) never truncates scale precision or size.
    layer.register_buffer("_bw_i8_weight", w_packed, persistent=False)
    layer.register_buffer("_bw_i8_weight_t", w_packed_t, persistent=False)
    layer.register_buffer("_bw_i8_scale_bits", w_scale.view(torch.int32), persistent=False)
    layer._bw_i8_backend = backend

    def forward(inputs: torch.Tensor) -> torch.Tensor:
        return bw_rowwise_linear(
            inputs, layer._bw_i8_weight, layer._bw_i8_scale_bits, layer.bias,
            backend=backend, lib=lib, w_packed_t=layer._bw_i8_weight_t,
        )

    return forward, freed, packed


@cache
def _bw_lora16_epilogue(device: torch.device, variant: str, *, backward: bool):
    """Resolve the optional BW library once, including failed builds on unsupported devices."""
    if device.type != "cuda" or not is_rocm_backend():
        return None
    name = "bw_epilogue_i32_bf16_lora16_bwd" if backward else "bw_epilogue_i32_bf16_lora16"
    try:
        from . import _bw_lora_epilogue_ops as ops

        # The Wave 1 wrapper exports *_v3 for the benchmark's v3_lds8 arm.
        suffix = {"v3_lds8": "v3", "v4_lds16": "v4"}.get(variant)
        if suffix is None:
            raise ValueError(f"Unsupported BW LoRA16 variant {variant!r}")
        fn = getattr(ops, f"{name}_{variant}", None) or getattr(ops, f"{name}_{suffix}", None)
        if fn is None:
            fn = partial(getattr(ops, name), variant=variant)
        if ops.ensure_bw_lora_epilogue_loaded(device) is None:
            return None
        return fn
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        logger.warning("%s (%s) unavailable, using original BW path: %s", name, variant, exc)
        return None


class _BWRowwiseLoRA16Fn(torch.autograd.Function):
    """Fuse base BW_I8 epilogue + LoRA(r=16) up + scale + add in one kernel."""

    @staticmethod
    def forward(ctx, x, w_packed, w_scale, bias, down_w, up_w, lora_scale, backend, lib, w_packed_t=None):
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != torch.bfloat16 or not x_2d.is_contiguous():
            x_2d = x_2d.to(torch.bfloat16).contiguous()
        dw = down_w.to(torch.bfloat16).contiguous()
        uw = up_w.to(torch.bfloat16).contiguous()
        lx = F.linear(x_2d, dw)  # [M, 16]
        m, k = x_2d.shape
        n = w_packed.shape[1] if backend == "rocblas" else w_packed.shape[0]
        ctx.save_for_backward(w_packed, w_scale, x_2d, lx, dw, uw, w_packed_t)
        ctx.lora_scale = float(lora_scale)
        ctx.backend = backend
        ctx.lib = lib
        ctx.orig_dtype = x.dtype
        ctx.orig_shape = x.shape
        ctx.down_dtype = down_w.dtype
        ctx.up_dtype = up_w.dtype
        prequant = _shared_prequant_for(x)

        out_dtype = _bw_output_dtype(x)
        if m < 17 or (k & 7) != 0 or (n & 7) != 0 or (n & 3) != 0 or uw.shape != (n, 16):
            ctx.skip_lora_bwd_fuse = True
            y = _bw_fwd_2d(x_2d, w_packed, w_scale, bias, backend, lib, prequant)
            y = y + F.linear(lx, uw) * float(lora_scale)
            return y.reshape(*x.shape[:-1], n).to(out_dtype)

        if bias is not None and (bias.dtype != torch.bfloat16 or not bias.is_contiguous()):
            bias = bias.to(torch.bfloat16).contiguous()
        q_x, s_x = prequant if prequant is not None else bw_quantize_rowwise(x_2d, lib)
        w_rhs = w_packed if backend == "rocblas" else w_packed.T
        c_i32 = torch._int_mm(q_x, w_rhs)
        variant = os.environ.get("DRAGON_BW_HIP_LORA_FWD_VARIANT", "orig")
        if variant != "orig":
            epilogue = _bw_lora16_epilogue(x.device, variant, backward=False)
            if epilogue is not None:
                y = epilogue(c_i32, s_x, w_scale, bias, lx, uw, ctx.lora_scale)
                return y.reshape(*x.shape[:-1], n).to(out_dtype)
        b_ptr = ctypes.c_void_p(bias.data_ptr()) if bias is not None else ctypes.c_void_p(0)
        y = torch.empty((m, n), dtype=torch.bfloat16, device=x_2d.device)
        rc = lib.bw_epilogue_i32_bf16_lora16(
            ctypes.c_void_p(c_i32.data_ptr()),
            ctypes.c_void_p(s_x.data_ptr()), ctypes.c_void_p(w_scale.data_ptr()),
            b_ptr, ctypes.c_void_p(lx.data_ptr()), ctypes.c_void_p(uw.data_ptr()),
            ctypes.c_float(float(lora_scale)),
            ctypes.c_void_p(y.data_ptr()), m, n, _current_stream_ptr(x_2d.device),
        )
        if rc != 0:
            raise RuntimeError(f"bw_epilogue_i32_bf16_lora16 failed with HIP error {rc}")
        return y.reshape(*x.shape[:-1], n).to(out_dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        w_packed, w_scale, x_2d, lx, dw, uw, w_packed_t = ctx.saved_tensors
        ls = ctx.lora_scale
        dy_2d = dy.reshape(-1, dy.shape[-1])
        if dy_2d.dtype != torch.bfloat16 or not dy_2d.is_contiguous():
            dy_2d = dy_2d.to(torch.bfloat16).contiguous()
        d_up = (dy_2d.T @ lx) * ls if ctx.needs_input_grad[5] else None
        d_lx = (dy_2d @ uw) * ls if (ctx.needs_input_grad[0] or ctx.needs_input_grad[4]) else None
        d_down = (d_lx.T @ x_2d) if ctx.needs_input_grad[4] else None
        dx = None
        if ctx.needs_input_grad[0]:
            k = x_2d.shape[1]
            epilogue = None
            if (dy_2d.shape[0] >= 17 and k % 4 == 0 and dw.shape == (16, k)
                    and not getattr(ctx, "skip_lora_bwd_fuse", False)
                    and os.environ.get("DRAGON_BW_INT8_FUSE_LORA_BWD", "1") == "1"):
                variant = os.environ.get("DRAGON_BW_HIP_LORA_BWD_VARIANT", "v3_lds8")
                epilogue = _bw_lora16_epilogue(dy.device, variant, backward=True)
            if epilogue is not None:
                c_i32, s_dy = _bw_bwd_mm(dy_2d, w_packed, w_scale, ctx.backend, ctx.lib, w_packed_t)
                dx = epilogue(c_i32, s_dy, d_lx, dw)
            else:
                dx_base = _bw_bwd_2d(dy_2d, w_packed, w_scale, ctx.backend, ctx.lib, w_packed_t)
                dx = dx_base + d_lx @ dw
            dx = dx.reshape(ctx.orig_shape).to(ctx.orig_dtype)
        return (
            dx, None, None, None,
            d_down.to(ctx.down_dtype) if d_down is not None else None,
            d_up.to(ctx.up_dtype) if d_up is not None else None,
            None, None, None, None,
        )[:len(ctx.needs_input_grad)]


def _lora16_fusion_enabled() -> bool:
    value = os.environ.get("DRAGON_BW_INT8_FUSE_LORA", "1").strip().lower()
    return value not in {"0", "false", "no", "off"}


def _is_fusable_lora16(lora: nn.Module, *, use_timestep_mask: bool = False) -> bool:
    # T-LoRA can rebind an initially all-ones mask after packing. The fused
    # kernel bypasses _gate, so decide once here, outside the forward path.
    if use_timestep_mask or not _lora16_fusion_enabled():
        return False
    mask = getattr(lora, "_timestep_mask", None)
    return (
        type(lora).__name__ == "LoRAModule"
        and getattr(lora, "lora_dim", None) == 16
        and isinstance(getattr(lora, "lora_down", None), nn.Linear)
        and isinstance(getattr(lora, "lora_up", None), nn.Linear)
        and getattr(lora.lora_down, "bias", None) is None
        and getattr(lora.lora_up, "bias", None) is None
        and getattr(lora, "dropout", None) is None
        and getattr(lora, "rank_dropout", None) is None
        and getattr(lora, "module_dropout", None) is None
        and not getattr(lora, "_has_channel_scale", False)
        and not getattr(lora, "_has_gate", False)
        and "_forward" not in vars(lora)
        and not getattr(lora, "_uses_fp32_compute", lambda: False)()
        # _uses_fp32_compute() is inactive if packed in eval mode.
        and not getattr(lora, "fp32_compute", False)
        and (mask is None or (not mask.is_meta and bool((mask == 1).all().item())))
    )


def _install_fused_lora16(
    layer: nn.Linear, lora: nn.Module, base_forward, *, backend: str, lib, record_binding: bool = True,
) -> int:
    """Bind both entry points to this layer and keep the original adapter for eval."""
    from library.runtime.convrot.free_base import free_linear_weight_storage

    orig_lora_fwd = lora.forward
    lora.org_forward = base_forward

    def _fused_forward(inputs: torch.Tensor) -> torch.Tensor:
        if not lora.enabled or getattr(lora, "_fused", False):
            return base_forward(inputs)
        if not lora.training:
            return orig_lora_fwd(inputs)
        ws = layer._bw_i8_scale_bits.view(torch.float32)
        bias = layer.bias
        if bias is not None and bias.device != inputs.device:
            bias = bias.to(inputs.device)
        wp = layer._bw_i8_weight
        if wp.device != inputs.device:
            wp = wp.to(inputs.device)
            ws = ws.to(inputs.device)
        wp_t = layer._bw_i8_weight_t
        if wp_t is not None and wp_t.device != inputs.device:
            wp_t = wp_t.to(inputs.device)
        ls = float(lora.multiplier) * float(lora.scale)
        return _BWRowwiseLoRA16Fn.apply(
            inputs, wp, ws, bias,
            lora.lora_down.weight, lora.lora_up.weight,
            ls, backend, lib, wp_t,
        )

    def _bypass(x: torch.Tensor) -> torch.Tensor:
        if lora.enabled and lora.training and not getattr(lora, "_fused", False):
            return _fused_forward(x)
        return orig_lora_fwd(x)

    layer.forward = _fused_forward
    lora.forward = _bypass
    freed = free_linear_weight_storage(layer)
    layer.weight.untyped_storage().resize_(0)
    # Only the single-adapter installer has verified the static rank/mask contract.
    if record_binding:
        layer._bw_r16_lora_ref = weakref.ref(lora)
        layer._bw_r16_forward = _fused_forward
    return freed


def _is_bw_r16_layer_eligible(layer: nn.Module) -> bool:
    """Check the live binding without re-reading the device mask checked at pack time."""
    ref = getattr(layer, "_bw_r16_lora_ref", None)
    lora = ref() if ref is not None else None
    return (
        lora is not None and layer.forward is getattr(layer, "_bw_r16_forward", None)
        and hasattr(layer, "_bw_i8_weight") and getattr(layer, "_bw_i8_backend", None) == "rocblas"
        and lora.training and getattr(lora, "enabled", True)
        and not getattr(lora, "_fused", False) and not getattr(lora, "merged", False)
        and not getattr(lora, "use_timestep_mask", False)
    )


def _skip_suffixes() -> tuple[str, ...]:
    raw = os.environ.get("DRAGON_BW_INT8_SKIP", "").strip()
    if not raw:
        return ()
    return tuple(s.strip() for s in raw.split(",") if s.strip())


def apply_bw_rowwise_to_training_model(
    *,
    unet: nn.Module,
    aliases: tuple[tuple[str, ...], ...],
    loras_by_linear: dict[int, list[nn.Module]],
    in_scope_fn,
    is_frozen_fn,
    install_lora_fn,
    min_features: int,
    scope: str,
    pack_device: torch.device | str | None,
    backend: str,
    mode: str,
    scale_format: str,
    backward_scale_format: str,
    use_timestep_mask: bool = False,
) -> tuple[int, int, int, int, int]:
    """Pack all eligible frozen linears for Hygon BW native rowwise INT8.

    Returns ``(lora_patched, module_replaced, skipped, freed_bytes, packed_bytes)``.
    """
    lib = ensure_bw_hip_loaded(pack_device)
    if lib is None:
        raise RuntimeError(
            f"DRAGON_BW_INT8_BACKEND={backend!r} requested, but Hygon BW HIP INT8 backend failed to load"
        )
    lora_patched = module_replaced = patched_bases = fused_loras = freed_bytes = packed_bytes = 0
    skip_suffixes = _skip_suffixes()
    record_binding = False
    if type(unet).__name__ == "Anima" and backend == "rocblas" and scope == "main_blocks":
        from library.anima.bw_fusion import requested_features

        record_binding = any(requested_features())
    if use_timestep_mask and loras_by_linear and _lora16_fusion_enabled():
        logger.info(
            "T-LoRA dynamic timestep mask disables LoRA16 fusion. "
            "Hygon BW native INT8 remains enabled for base projections."
        )
    for paths in aliases:
        if not all(in_scope_fn(name, scope) for name in paths):
            continue
        if skip_suffixes and any(name.endswith(skip_suffixes) for name in paths):
            continue
        layer = unet.get_submodule(paths[0])
        if not is_frozen_fn(layer, min_features):
            continue
        forward, freed, packed = make_bw_rowwise_forward(layer, backend=backend, pack_device=pack_device)
        loras = loras_by_linear.get(id(layer))
        if loras:
            if len(loras) == 1 and _is_fusable_lora16(  # guard-ok: Once per 1x16 mask at pack time only.
                loras[0], use_timestep_mask=use_timestep_mask,
            ):
                freed = _install_fused_lora16(
                    layer, loras[0], forward, backend=backend, lib=lib, record_binding=record_binding,
                )
                fused_loras += 1
            else:
                freed = install_lora_fn(layer, loras, forward)
            lora_patched += len(loras)
            patched_bases += 1
        else:
            layer.weight = nn.Parameter(
                torch.empty(0, dtype=layer.weight.dtype, device=layer.weight.device),
                requires_grad=False,
            )
            layer.forward = forward
            module_replaced += 1
        freed_bytes += freed
        packed_bytes += packed
    skipped = len(aliases) - patched_bases - module_replaced
    logger.info(
        "Hygon BW native INT8 (%s) applied: lora_bases=%d (fused_r16=%d) plain=%d skipped=%d freed=%.2fGB packed=%.2fGB",
        backend, patched_bases, fused_loras, module_replaced, skipped,
        freed_bytes / (1024 ** 3), packed_bytes / (1024 ** 3),
    )
    _ = (mode, scale_format, backward_scale_format)
    return lora_patched, module_replaced, skipped, freed_bytes, packed_bytes
