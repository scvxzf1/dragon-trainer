"""Fused QTIP 1MAD dequantization and GEMM Triton kernels."""
from __future__ import annotations

import triton
import triton.language as tl
import torch

from ._qtip_triton_kernels import _trellis_states, _codewords_1mad


def _configs():
    return [
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                      num_warps=warps, num_stages=stages)
        for bm, bn, warps, stages in (
            (16, 64, 4, 2), (16, 128, 4, 3), (32, 64, 4, 3),
            (32, 128, 4, 4), (64, 64, 4, 3), (64, 128, 8, 3),
            (128, 64, 8, 3), (128, 128, 8, 4),
        )
    ]


@triton.autotune(configs=_configs()[:5], key=["M_BUCKET", "BITS"])
@triton.jit
def _fused_kernel(
    X, P, S, B, Y, M, N: tl.constexpr, K_PAD: tl.constexpr,
    PACKED_BYTES: tl.constexpr, BITS: tl.constexpr, L: tl.constexpr,
    SEQ_LEN: tl.constexpr, HAS_BIAS: tl.constexpr, M_BUCKET: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pid_n = (pid % num_pid_in_group) // group_size_m

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for kb in range(pid_k, K_PAD // BLOCK_K, SPLIT_K):
        kvals = kb * BLOCK_K + ks
        x = tl.load(X + rows[:, None].to(tl.int64) * K_PAD + kvals[None, :],
                    (rows[:, None] < M) & (kvals[None, :] < K_PAD), other=0)
        K_ALIGNED_TO_SEQ: tl.constexpr = (K_PAD % SEQ_LEN == 0)
        IS_POW2_SEQ: tl.constexpr = (SEQ_LEN & (SEQ_LEN - 1)) == 0
        if BITS == 4:
            bs = tl.arange(0, 32)
            base_byte = cols.to(tl.int64) * (K_PAD // 2) + kb * 32
            byte_offsets = base_byte[:, None] + bs[None, :]
            byte_valid = (cols[:, None] < N) & (byte_offsets < PACKED_BYTES)
            u = tl.load(P + byte_offsets, byte_valid, other=0).to(tl.uint32)
            if L > 4:
                prev_byte = byte_offsets - 1
                u_prev = tl.load(P + prev_byte, (cols[:, None] < N) & (prev_byte >= 0) & (prev_byte < PACKED_BYTES), other=0).to(tl.uint32)
            else:
                u_prev = tl.full((BLOCK_N, 32), 0, tl.uint32)
            if K_ALIGNED_TO_SEQ:
                pos_even = (kb * 64 + bs * 2) % SEQ_LEN
                pos_odd = pos_even + 1
                if IS_POW2_SEQ:
                    pos_even = (kb * 64 + bs * 2) & (SEQ_LEN - 1)
                    pos_odd = (pos_even + 1) & (SEQ_LEN - 1)
            else:
                abs_even = cols.to(tl.int64)[:, None] * K_PAD + kb * 64 + bs[None, :] * 2
                pos_even = abs_even % SEQ_LEN
                pos_odd = (pos_even + 1) % SEQ_LEN
            idx_even = cols.to(tl.int64)[:, None] * K_PAD + kb * 64 + bs[None, :] * 2
            c_e, c_m1, c_m2 = u & 15, (u_prev >> 4) & 15, u_prev & 15
            even = c_e | (tl.where((pos_even >= 1) & (idx_even >= 1), c_m1, 0) << 4)
            if L > 8:
                even |= tl.where((pos_even >= 2) & (idx_even >= 2), c_m2, 0) << 8
            c_o = (u >> 4) & 15
            odd = c_o | (tl.where((pos_odd >= 1) & (idx_even + 1 >= 1), c_e, 0) << 4)
            if L > 8:
                odd |= tl.where((pos_odd >= 2) & (idx_even + 1 >= 2), c_m1, 0) << 8
            mask = (1 << L) - 1
            states = tl.reshape(tl.join(even & mask, odd & mask), (BLOCK_N, 64))
        else:
            indices = cols[:, None].to(tl.int64) * K_PAD + kvals[None, :].to(tl.int64)
            valid = (cols[:, None] < N) & (kvals[None, :] < K_PAD)
            states = _trellis_states(P, indices, valid, PACKED_BYTES, BITS, L, SEQ_LEN)
        scale = tl.load(S + cols.to(tl.int64) * (K_PAD // 64) + kb, cols < N, other=0)
        w = (_codewords_1mad(states) * scale[:, None]).to(x.dtype)
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.float32)
    if HAS_BIAS and SPLIT_K == 1:
        bias = tl.load(B + cols, cols < N, other=0).to(tl.float32)
        acc += bias[None, :]
    output_base = pid_k * M * N if SPLIT_K > 1 else 0
    tl.store(Y + output_base + rows[:, None].to(tl.int64) * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))


def fused_qtip_dequant_gemm(x_rot: torch.Tensor, qweight, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Multiply rotated activations by packed QTIP weights without a dense weight buffer."""
    m, k_pad = x_rot.shape
    n, _ = qweight.shape
    if not m or not n:
        return x_rot.new_empty((m, n))
    split_k = 4 if m <= 128 and k_pad >= 256 else 1
    output = torch.empty((split_k, m, n), dtype=torch.float32, device=x_rot.device) if split_k > 1 else x_rot.new_empty((m, n))
    bucket = min(4096, max(16, triton.next_power_of_2(m)))
    config = qweight.config
    _fused_kernel[(lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]), split_k))](
        x_rot, qweight.packed_codes, qweight.scales, bias, output,
        m, n, k_pad, qweight.packed_codes.numel(), config.bits, config.L,
        config.seq_len, bias is not None, bucket, split_k,
    )
    if split_k > 1:
        output = output.sum(dim=0)
        if bias is not None:
            output = output + bias.to(torch.float32)
        output = output.to(x_rot.dtype)
    return output
