"""INT8 packing. All device entry points consume [rows, width] matrices."""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from . import _reference

GROUPS = (32, 64, 128, 256)
Packed = tuple[Tensor, Tensor]


def _sr_code(stochastic: bool, sr_mode: str) -> int:
    """Specialize the existing SR constexpr: 0 = nearest, 1 = hash, 2 = Philox."""
    if sr_mode not in ("fast_hash", "philox"):
        raise ValueError("sr_mode must be fast_hash or philox")
    return (2 if sr_mode == "philox" else 1) if stochastic else 0


@triton.jit
def _fwht(x, SIZE: tl.constexpr, H: tl.constexpr):
    # Split adjacent butterflies without constructing a dense H x H matrix.
    if H:
        for i in tl.static_range(0, 5 if H == 32 else 6):
            v = tl.reshape(x, (SIZE // (2 << i), 2, 1 << i))
            a, b = tl.split(tl.permute(v, (0, 2, 1)))
            v = tl.permute(tl.join(a + b, a - b), (0, 2, 1))
            x = tl.reshape(v, x.shape)
        x *= 0.1767766952966369 if H == 32 else 0.125
    return x


@triton.jit
def _round(z, offsets, seed, SR: tl.constexpr):
    if SR == 2:
        z = tl.floor(z + tl.rand(seed, offsets.to(tl.uint32)))
    elif SR:
        h = offsets.to(tl.uint32) ^ tl.cast(seed, tl.uint32)
        h = (h ^ (h >> 16)) * 0x45D9F3B
        h = (h ^ (h >> 16)) * 0x45D9F3B
        h = h ^ (h >> 16)
        u = (h & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
        # floor(z + u) without FP32 addition rounding up just below an integer.
        lo = tl.floor(z)
        z = lo + (u >= 1.0 - (z - lo)).to(tl.float32)
    else:
        z = libdevice.rint(z)
    return tl.clamp(z, -127.0, 127.0).to(tl.int8)


@triton.jit(do_not_specialize_on_alignment=["TOKENS", "seed"])
def _rows(X, UP, W, CS, MOD, SHIFT, IDS, STATS, Y, Q, S, seed, eps,
          K: tl.constexpr, BLOCK: tl.constexpr, SX: tl.constexpr, SU: tl.constexpr,
          TOKENS, H: tl.constexpr, G: tl.constexpr, SR: tl.constexpr,
          GELU: tl.constexpr, SM: tl.constexpr, SS: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    off = row * K + c
    mask = c < K
    v = tl.load(X + row * SX + c, mask, 0).to(tl.float32)
    if W is not None:
        inv = tl.rsqrt(tl.sum(v * v, 0) / K + eps)
        if STATS is not None:
            tl.store(STATS + row, inv)
        v = v * inv * tl.load(W + c, mask, 0).to(tl.float32)
    elif MOD is not None:
        # Non-affine Anima LayerNorm. Keep padding zero through the rotation.
        mean = tl.sum(v, 0) / K
        v = tl.where(mask, v - mean, 0.0)
        inv = tl.rsqrt(tl.sum(v * v, 0) / K + eps)
        if STATS is not None:
            tl.store(STATS + row * 2, inv)
            tl.store(STATS + row * 2 + 1, mean)
        v *= inv
    if MOD is not None:
        sample = tl.load(IDS + row) if IDS is not None else row // TOKENS
        v *= 1.0 + tl.load(MOD + sample * SM + c, mask, 0).to(tl.float32)
        v += tl.load(SHIFT + sample * SS + c, mask, 0).to(tl.float32)
    if GELU:
        v = 0.5 * v * (1.0 + tl.erf(v * 0.7071067811865475))
    if UP is not None:
        u = tl.load(UP + row * SU + c, mask, 0).to(tl.float32)
        v = (4.0 * libdevice.tanh(v * 0.25) * tl.sigmoid(v)) * (25.0 * libdevice.tanh(u / 25.0))
    if Y is not None:
        # The adapter needs the actual activation. No readback for quantization.
        y = v.to(Y.dtype.element_ty)
        tl.store(Y + off, y, mask)
        v = y.to(tl.float32)
    v = _fwht(v, BLOCK, H)
    if CS is not None:
        v *= tl.load(CS + c, mask, 0).to(tl.float32)
    if G:
        vals = tl.reshape(v, (BLOCK // G, G))
        scales = tl.maximum(tl.max(tl.abs(vals), 1), 1.e-12) / 127.0
        idx = tl.arange(0, BLOCK // G)
        tl.store(S + row * (K // G) + idx, scales, idx < K // G)
        z = tl.reshape(vals / scales[:, None], (BLOCK,))
    else:
        scale = tl.maximum(tl.max(tl.abs(v), 0), 1.e-12) / 127.0
        tl.store(S + row, scale)
        z = v / scale
    tl.store(Q + off, _round(z, off, seed, SR), mask)


@triton.jit
def _wide(X, CS, Q, S, seed, K: tl.constexpr, SX: tl.constexpr, H: tl.constexpr,
          SR: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    peak = 0.0
    for start in range(0, K, B):
        c = start + tl.arange(0, B)
        v = _fwht(tl.load(X + row * SX + c, c < K, 0).to(tl.float32), B, H)
        if CS is not None:
            v *= tl.load(CS + c, c < K, 0).to(tl.float32)
        peak = tl.maximum(peak, tl.max(tl.abs(v), 0))
    s = tl.maximum(peak, 1.e-12) / 127.0
    tl.store(S + row, s)
    for start in range(0, K, B):
        c = start + tl.arange(0, B)
        v = _fwht(tl.load(X + row * SX + c, c < K, 0).to(tl.float32), B, H)
        if CS is not None:
            v *= tl.load(CS + c, c < K, 0).to(tl.float32)
        tl.store(Q + row * K + c, _round(v / s, row * K + c, seed, SR), c < K)


@triton.jit
def _groups(X, Q, S, seed, COUNT, G: tl.constexpr, SR: tl.constexpr, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    off = rows[:, None] * G + tl.arange(0, G)[None, :]
    x = tl.load(X + off, rows[:, None] < COUNT, 0).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x), 1), 1.e-12) / 127.0
    tl.store(S + rows, s, rows < COUNT)
    tl.store(Q + off, _round(x / s[:, None], off, seed, SR), rows[:, None] < COUNT)


@triton.jit
def _square(X, Q, S, seed, M, K: tl.constexpr, SR: tl.constexpr, POW2: tl.constexpr,
            UP=None, Y=None):
    i, j = tl.program_id(0), tl.program_id(1)
    r = i * 32 + tl.arange(0, 32)
    off = r[:, None] * K + j * 32 + tl.arange(0, 32)[None, :]
    if UP is None:
        v = tl.load(X + off, r[:, None] < M, 0).to(tl.float32)
    else:
        src = off + r[:, None] * K
        h = tl.load(UP + src, r[:, None] < M, 0).to(tl.float32)
        g = tl.load(X + src, r[:, None] < M, 0).to(tl.float32)
        v = (4.0 * libdevice.tanh(g * 0.25) * tl.sigmoid(g)) * (25.0 * libdevice.tanh(h / 25.0))
        y = v.to(Y.dtype.element_ty)
        tl.store(Y + off, y, r[:, None] < M)
        v = y.to(tl.float32)
    peak = tl.max(tl.abs(v))
    raw = tl.div_rn(peak, 127.0)
    bits = raw.to(tl.uint32, bitcast=True)
    if POW2:
        exponent = (bits >> 23) + ((bits & 0x7fffff) != 0).to(tl.uint32)
        s = (tl.clamp(exponent.to(tl.int32), 1, 254) << 23).to(tl.float32, bitcast=True)
    else:
        s = tl.maximum(bits, 1).to(tl.float32, bitcast=True)
    tl.store(S + i * (K // 32) + j, tl.where(peak == 0, 0.0, s))
    tl.store(Q + off, _round(tl.div_rn(v, tl.where(peak == 0, 1.0, s)), off, seed, SR), r[:, None] < M)


def _matrix(x: Tensor) -> Tensor:
    if x.ndim != 2 or not x.size(1) or not x.is_floating_point():
        raise ValueError("expected floating [R, K] with K > 0")
    return x if x.stride(1) == 1 else x.contiguous()


def _launch_rows(x: Tensor, *, up: Tensor | None = None, weight: Tensor | None = None,
                 eps: float = 1e-6, col_scale: Tensor | None = None, sr: int = 0,
                 seed: int = 0, hadamard_group: int = 0, group: int = 0,
                 mod: Tensor | None = None, shift: Tensor | None = None, tokens: int = 1,
                 ids: Tensor | None = None, stats: Tensor | None = None, carrier: Tensor | None = None,
                 gelu: bool = False) -> Packed:
    r, k = x.shape
    q = torch.empty((r, k), dtype=torch.int8, device=x.device)
    s = torch.empty((r, k // group) if group else (r,), dtype=torch.float32, device=x.device)
    if r:
        block = triton.next_power_of_2(k)
        with torch.cuda.device(x.device):
            if block > 16384 and weight is None and up is None and mod is None and not gelu and not group:
                _wide[(r,)](x, col_scale, q, s, seed, k, x.stride(0), hadamard_group, sr,
                            2048, num_warps=4)
            else:
                _rows[(r,)](x, up, weight, col_scale, mod, shift, ids, stats, carrier, q, s, seed, eps,
                            k, block, x.stride(0), up.stride(0) if up is not None else 0, tokens,
                            hadamard_group, group, sr, gelu, mod.stride(0) if mod is not None else 0,
                            shift.stride(0) if shift is not None else 0, num_warps=min(16, max(4, block // 1024)))
    return q, s


def quant_rows(x: Tensor, *, stochastic: bool = False, seed: int = 0,
               col_scale: Tensor | None = None, hadamard_group: int = 0, sr_mode: str = "fast_hash") -> Packed:
    """Rotate, multiply by optional column scales, then quantize each row."""
    sr = _sr_code(stochastic, sr_mode)
    x = _matrix(x)
    if hadamard_group not in (0, 32, 64) or x.size(1) % (hadamard_group or 1):
        raise ValueError("hadamard_group must be 0, 32 or 64 and divide K when enabled")
    if col_scale is not None:
        if col_scale.shape != (x.size(1),) or col_scale.device != x.device:
            raise ValueError("col_scale must be [K] on the input device")
        col_scale = col_scale.contiguous()
    if x.device.type == "cpu":
        v = _reference.hadamard(x.float(), hadamard_group)
        return _reference.quantize(v if col_scale is None else v * col_scale.float(), stochastic, seed,
                                   sr_mode=sr_mode)
    return _launch_rows(x, col_scale=col_scale, sr=sr, seed=seed, hadamard_group=hadamard_group)


def quant_groupwise(x: Tensor, *, group_size: int = 128, stochastic: bool = False, seed: int = 0,
                    sr_mode: str = "fast_hash") -> Packed:
    sr = _sr_code(stochastic, sr_mode)
    x = _matrix(x).contiguous()
    if group_size not in GROUPS or x.size(1) % group_size:
        raise ValueError("group_size must be 32, 64, 128 or 256 and divide K")
    if x.device.type == "cpu":
        return _reference.quantize(x, stochastic, seed, group_size, sr_mode=sr_mode)
    q = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty((x.size(0), x.size(1) // group_size), dtype=torch.float32, device=x.device)
    rows = 2048 // group_size
    if s.numel():
        with torch.cuda.device(x.device):
            _groups[(triton.cdiv(s.numel(), rows),)](x, q, s, seed, s.numel(), group_size, sr, rows)
    return q, s


def quant_block32(x: Tensor, *, stochastic: bool = False, seed: int = 0, pow2: bool = False,
                  sr_mode: str = "fast_hash") -> Packed:
    """One FP32 scale per 32x32 tile. Optionally use Jetfire's power-of-two forward ranges."""
    sr = _sr_code(stochastic, sr_mode)
    x = _matrix(x).contiguous()
    m, k = x.shape
    if k % 32:
        raise ValueError("K32 requires width divisible by 32")
    if x.device.type == "cpu":
        return _reference.quantize(x, stochastic, seed, square=True, pow2=pow2, sr_mode=sr_mode)
    q = torch.empty_like(x, dtype=torch.int8)
    s = torch.empty((triton.cdiv(m, 32), k // 32), dtype=torch.float32, device=x.device)
    if m:
        with torch.cuda.device(x.device):
            _square[tuple(s.shape)](x, q, s, seed, m, k, sr, pow2)
    return q, s


def quant_weight_per_channel(w: Tensor) -> Packed:
    return quant_rows(w)


def quant_weight_groupwise(w: Tensor, group_size: int = 128) -> Packed:
    return quant_groupwise(w, group_size=group_size)


def _producer_input(x: Tensor, carrier: Tensor | None, h: int, group: int) -> Tensor:
    x = _matrix(x)
    if h not in (0, 32, 64) or x.size(1) % (h or 1):
        raise ValueError("hadamard_group must be 0, 32 or 64 and divide K when enabled")
    if group and (group not in GROUPS or x.size(1) % group or h):
        raise ValueError("group must divide K and cannot be combined with Hadamard")
    if carrier is not None and (carrier.shape != x.shape or carrier.device != x.device
                                or not carrier.is_contiguous() or not carrier.is_floating_point()):
        raise ValueError("carrier must be a contiguous floating output matching x")
    return x


def _pack_cpu(y, carrier, h, group, stochastic, seed, sr_mode):
    if carrier is not None:
        y = carrier.copy_(y)
    return _reference.quantize(_reference.hadamard(y.detach().float(), h), stochastic, seed, group,
                               sr_mode=sr_mode)


def fused_layernorm_mod_quant_rows(x: Tensor, scale: Tensor, shift: Tensor, eps: float, *,
                                   hadamard_group: int = 0, carrier: Tensor | None = None,
                                   stats: Tensor | None = None, stochastic: bool = False, seed: int = 0,
                                   sr_mode: str = "fast_hash", group: int = 0) -> Packed:
    """Pack [R,K] AdaLN with one modulation per contiguous span of rows. Stats are [inv, mean]."""
    x = _producer_input(x, carrier, hadamard_group, group)
    sr = _sr_code(stochastic, sr_mode)
    r, k = x.shape
    if (scale.shape != shift.shape or not scale.ndim or scale.size(-1) != k
            or any(t.device != x.device or not t.is_floating_point() for t in (scale, shift))):
        raise ValueError("scale and shift must match and have width K on the input device")
    scale, shift = (_matrix(t.reshape(-1, k)) for t in (scale, shift))
    if not scale.size(0) or r % scale.size(0):
        raise ValueError("modulation count must divide the row count")
    if stats is not None and (stats.shape != (r, 2) or stats.device != x.device
                              or stats.dtype != torch.float32 or not stats.is_contiguous()):
        raise ValueError("stats must be contiguous FP32 [R,2] on the input device")
    tokens = r // scale.size(0)
    if x.device.type == "cpu":
        z, mean, inv = torch.native_layer_norm(x.float(), (k,), None, None, eps)
        if stats is not None:
            stats.copy_(torch.cat((inv, mean), dim=1))
        y = z.view(scale.size(0), tokens, k) * (1 + scale.float()[:, None]) + shift.float()[:, None]
        return _pack_cpu(y.view(r, k), carrier, hadamard_group, group, stochastic, seed, sr_mode)
    return _launch_rows(x, eps=eps, mod=scale, shift=shift, tokens=tokens, stats=stats, carrier=carrier,
                        hadamard_group=hadamard_group, group=group, sr=sr, seed=seed)


def fused_gelu_quant_rows(x: Tensor, *, hadamard_group: int = 0, carrier: Tensor | None = None,
                          stochastic: bool = False, seed: int = 0, sr_mode: str = "fast_hash",
                          group: int = 0) -> Packed:
    """Pack Anima's exact erf GELU. The LoRA carrier precedes the optional rotation."""
    x = _producer_input(x, carrier, hadamard_group, group)
    sr = _sr_code(stochastic, sr_mode)
    if x.device.type == "cpu":
        y = torch.nn.functional.gelu(x.float(), approximate="none")
        return _pack_cpu(y, carrier, hadamard_group, group, stochastic, seed, sr_mode)
    return _launch_rows(x, gelu=True, carrier=carrier, hadamard_group=hadamard_group,
                        group=group, sr=sr, seed=seed)


def fused_rmsnorm_quant_rows(x: Tensor, weight: Tensor, eps: float, *,
                             stochastic: bool = False, seed: int = 0, sr_mode: str = "fast_hash") -> Packed:
    x = _matrix(x)
    if weight.shape != (x.size(1),) or weight.device != x.device:
        raise ValueError("weight must be [K] on the input device")
    if x.device.type == "cpu":
        v = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
        return quant_rows(v * weight.float(), stochastic=stochastic, seed=seed, sr_mode=sr_mode)
    return _launch_rows(x, weight=weight.contiguous(), eps=eps, sr=_sr_code(stochastic, sr_mode), seed=seed)


def fused_swiglu_quant_rows(gate: Tensor, up: Tensor, *, stochastic: bool = False, seed: int = 0,
                           sr_mode: str = "fast_hash") -> Packed:
    """MOSS uses SiTU-GLU, with bounded gate and hidden branches."""
    gate, up = _matrix(gate), _matrix(up)
    if gate.shape != up.shape or up.device != gate.device:
        raise ValueError("gate and up must match")
    if gate.device.type == "cpu":
        v = 4 * (gate.float() / 4).tanh() * gate.float().sigmoid() * (25 * (up.float() / 25).tanh())
        return quant_rows(v, stochastic=stochastic, seed=seed, sr_mode=sr_mode)
    return _launch_rows(gate, up=up, sr=_sr_code(stochastic, sr_mode), seed=seed)
