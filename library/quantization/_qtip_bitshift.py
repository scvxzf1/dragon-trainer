"""Arithmetic state decoding and LSB-first packing for the QTIP reference."""
from __future__ import annotations

import math

import torch
from torch.nn.functional import pad

_TRANSITION_BITS = (2, 3, 4, 6, 8)
_UINT32_MASK = (1 << 32) - 1


def gaussian_codewords(states: torch.Tensor, mode: str, lanes: int) -> torch.Tensor:
    """Apply the QTIP scalar bitshift formulas without a lookup table.

    Lane 2 uses a separate LCG input domain. 1MAD standardizes its uniform-byte
    sum to unit variance; 3INST returns the raw FP16 halfword sum from the paper
    so Gaussian tails are not clipped by an extra shrink factor.
    """
    values = states.to(torch.int64).unsqueeze(-1)
    if lanes == 2:
        values = torch.cat((values, values + 0x9E37), dim=-1)
    if mode == "1mad":
        hashed = (values * 34038481 + 76625530) & _UINT32_MASK
        byte_sum = (hashed & 255) + ((hashed >> 8) & 255) + ((hashed >> 16) & 255) + (hashed >> 24)
        return (byte_sum - 510).float() / 147.800537109375

    hashed = values * 89226354 + 64248484
    halves = (hashed & 0x8FFF8FFF) ^ 0x3B603B60
    low = halves.to(torch.int16).view(torch.float16)
    high = (halves >> 16).to(torch.int16).view(torch.float16)
    return (low + high).float()


def _check_width(K: int) -> None:
    if K not in _TRANSITION_BITS:
        raise ValueError(f"K must be one of {_TRANSITION_BITS}")


def pack_kbit_codes(codes: torch.Tensor, K: int) -> torch.Tensor:
    """Pack unsigned K-bit codes in row-major order, with low bits first in each byte."""
    _check_width(K)
    flat = codes.reshape(-1).to(torch.uint8)
    if K == 8 or not flat.numel():
        return flat.clone()
    group_size = 8 // math.gcd(K, 8)
    byte_count = (flat.numel() * K + 7) // 8
    tail = -flat.numel() % group_size
    groups = (pad(flat, (0, tail)) if tail else flat).reshape(-1, group_size).int()
    shifts = torch.arange(group_size, device=flat.device, dtype=torch.int32) * K
    words = ((groups & ((1 << K) - 1)) << shifts).sum(dim=1, dtype=torch.int32)
    byte_shifts = torch.arange(group_size * K // 8, device=flat.device, dtype=torch.int32) * 8
    return (words[:, None] >> byte_shifts).to(torch.uint8).flatten()[:byte_count].clone()


def read_kbit_codes(packed: torch.Tensor, K: int, start: int, stop: int) -> torch.Tensor:
    if K == 8:
        return packed[start:stop]
    offsets = torch.arange(start, stop, device=packed.device) * K
    byte = offsets >> 3
    values = packed[byte].int()
    if 8 % K:
        values |= packed[(byte + 1).clamp_max(packed.numel() - 1)].int() << 8
    return ((values >> (offsets & 7)) & ((1 << K) - 1)).to(torch.uint8)


def unpack_kbit_codes(packed: torch.Tensor, K: int, count: int) -> torch.Tensor:
    """Unpack count codes, ignoring unused high bits of the last byte."""
    _check_width(K)
    if packed.ndim != 1 or packed.dtype != torch.uint8:
        raise ValueError("Expected a flat uint8 byte buffer")
    if not 0 <= count <= packed.numel() * 8 // K:
        raise ValueError("Code count exceeds the packed buffer")
    return read_kbit_codes(packed, K, 0, count)


def states_from_packed(
    packed: torch.Tensor, K: int, L: int, seq_len: int, start: int, stop: int,
) -> torch.Tensor:
    history = (L - 1) // K
    read_start = max(0, start - history)
    codes = read_kbit_codes(packed, K, read_start, stop).int()
    states = codes[start - read_start:].clone()
    position = torch.arange(start, stop, device=packed.device) % seq_len
    for lag in range(1, history + 1):
        first = max(start, lag)
        if first < stop:
            previous = codes[first - lag - read_start:stop - lag - read_start]
            states[first - start:] |= (previous << (lag * K)).masked_fill(position[first - start:] < lag, 0)
    return states & ((1 << L) - 1)
