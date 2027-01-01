"""CPU packing and arithmetic oracle. Never used to replace a failed device kernel."""
from __future__ import annotations

import math

import torch
from torch import Tensor


def hadamard(x: Tensor, group: int) -> Tensor:
    if not group:
        return x
    if group not in (32, 64) or x.shape[-1] % group:
        raise ValueError("Hadamard groups must be 32 or 64 and divide the width")
    y = x.float()
    step = 1
    while step < group:
        a, b = y.reshape(-1, 2, step).unbind(1)
        y = torch.stack((a + b, a - b), 1)
        step *= 2
    return y.reshape_as(x) / math.sqrt(group)


def _hash_uniform(count: int, seed: int) -> Tensor:
    # Emulate unsigned 32-bit wrap and logical shifts on CPU.
    h = torch.arange(count, dtype=torch.int64, device="cpu") ^ (seed & 0xFFFFFFFF)
    for _ in range(2):
        h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0x00FFFFFF).float() * (1.0 / 16777216.0)


def quantize(x: Tensor, stochastic: bool, seed: int, group: int = 0,
             *, square: bool = False, pow2: bool = False, sr_mode: str = "fast_hash") -> tuple[Tensor, Tensor]:
    rows, width = x.shape
    if square:
        padded = torch.nn.functional.pad(x, (0, 0, 0, -rows % 32))
        values = padded.reshape(padded.shape[0] // 32, 32, width // 32, 32).transpose(1, 2)
        axes = (-1, -2)
    else:
        values = x.reshape(rows, width // group, group) if group else x
        axes = (-1,)
    peak = values.float().abs().amax(axes, keepdim=True)
    scale = peak.clamp_min(1e-12) / 127.0
    if square:
        scale = (peak / 127.0).clamp_min(2.0 ** -149)
        if pow2:
            mantissa, exp = torch.frexp(scale)
            scale = torch.exp2((exp - (mantissa == 0.5).int()).clamp(-126, 127).float())
        scale = torch.where(peak == 0, 0.0, scale)
    z = values.float() / (scale.masked_fill(scale == 0, 1) if square else scale)
    if stochastic and sr_mode == "fast_hash":
        u = _hash_uniform(z.numel(), seed)
        if square:
            u = u.view(-1, 32, width // 32, 32).transpose(1, 2)
        lo = z.floor()
        codes = lo + (u.reshape_as(z) >= 1.0 - (z - lo))
    elif stochastic:
        # Preserve the previous CPU distribution oracle for the device Philox path.
        rng = torch.Generator(device="cpu").manual_seed(seed)
        codes = (z + torch.rand(z.shape, generator=rng)).floor()
    else:
        codes = z.round()
    if square:
        codes = codes.transpose(1, 2).reshape(-1, width)[:rows]
    return codes.reshape_as(x).clamp_(-127, 127).to(torch.int8).contiguous(), scale.flatten(-len(axes) - 1)


def dequantize(q: Tensor, s: Tensor, square: bool = False) -> Tensor:
    if s.ndim == 1:
        return q.float() * s[:, None]
    if square:
        s = s.repeat_interleave(32, 0)[:q.size(0)]
    return (q.float().reshape(*s.shape, q.size(1) // s.size(1)) * s[..., None]).reshape_as(q)


def grouped_dx(dy: Tensor, w: Tensor, sw: Tensor, group: int, stochastic: bool, seed: int,
               sr_mode: str = "fast_hash") -> Tensor:
    """On-chip INT8 dX model. One dY range per output group and 64 reduction columns."""
    out = []
    for g, weights in enumerate(w.split(group, dim=1)):
        scaled = dy.float() * sw[:, g]
        padded = torch.nn.functional.pad(scaled, (0, -scaled.size(1) % 64))
        q, s = quantize(padded, stochastic, seed + g, 64, sr_mode=sr_mode)
        out.append(dequantize(q, s)[:, :dy.size(1)] @ weights.float())
    return torch.cat(out, dim=1)
