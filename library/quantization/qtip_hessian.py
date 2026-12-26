"""Data-aware diagonal Hessian and Block-LDLQ offline encoders for QTIP 1MAD."""
from __future__ import annotations

from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from torch.nn.functional import pad

from library.io.cache import atomic_save_safetensors

from ._hybrid_spec import ceil_div
from ._qtip_bitshift import pack_kbit_codes, states_from_packed
from .hybrid_codecs import _float_matrix
from .qtip_trellis import (
    QtipConfig,
    QtipTrellisTensor,
    _hadamard_signs,
    _normalized_blocks,
    _padded_cols,
    _rotate_blocks,
    decode_qtip_states,
    encode_rotated_stream,
    quantize_qtip_trellis,
)

QTIP_ENCODER_MODES = ("base", "scale_refit", "diag_h", "block_ldlq")


def _validate_hessian_config(config: QtipConfig) -> None:
    if config.two_sided:
        raise ValueError("QTIP Hessian/scale-refit encoders require one-sided QTIP (two_sided=False)")


def rotate_activations_qtip(x: torch.Tensor, config: QtipConfig) -> torch.Tensor:
    """Zero-pad and apply the same signed Hadamard block transform used at runtime."""
    _validate_hessian_config(config)
    if not isinstance(x, torch.Tensor) or x.ndim < 1 or not x.is_floating_point():
        raise ValueError("Expected a floating-point activation tensor with ndim >= 1")
    cols = x.shape[-1]
    padded_cols = ceil_div(cols, config.hadamard_block_size) * config.hadamard_block_size
    flat = x.detach().reshape(-1, cols).to(torch.float32)
    if padded_cols > cols:
        flat = pad(flat, (0, padded_cols - cols))
    signs = _hadamard_signs(config, flat.device)
    blocks = flat.reshape(-1, config.hadamard_block_size)
    return _rotate_blocks(blocks, signs).reshape(flat.shape)


class HessianAccumulator:
    """Incrementally accumulate rotated-domain diagonal and optional full activation Hessians."""

    def __init__(
        self,
        in_features: int,
        config: QtipConfig,
        *,
        full: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        _validate_hessian_config(config)
        self.in_features = int(in_features)
        self.config = config
        self.padded_cols = ceil_div(self.in_features, config.hadamard_block_size) * config.hadamard_block_size
        target_device = torch.device(device)
        self.diag_h = torch.zeros(self.padded_cols, dtype=torch.float64, device=target_device)
        self.h_rot = (
            torch.zeros((self.padded_cols, self.padded_cols), dtype=torch.float64, device=target_device)
            if full else None
        )
        self.n_tokens = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected last dim {self.in_features}, got {x.shape[-1]}")
        x_rot = rotate_activations_qtip(x, self.config)
        self.diag_h.add_(
            (x_rot.to(torch.float64).square().sum(dim=0)).to(self.diag_h.device)
        )
        if self.h_rot is not None:
            if x_rot.device.type == "cuda":
                gram = x_rot.T @ x_rot
                if self.h_rot.device == gram.device:
                    dim = gram.shape[0]
                    for r0 in range(0, dim, 4096):
                        r1 = min(r0 + 4096, dim)
                        self.h_rot[r0:r1].add_(gram[r0:r1].to(torch.float64))
                else:
                    self.h_rot.add_(gram.to(device=self.h_rot.device, dtype=torch.float64))
                del gram
            else:
                x_f64 = x_rot.to(torch.float64)
                self.h_rot.add_((x_f64.T @ x_f64).to(self.h_rot.device))
        self.n_tokens += int(x_rot.shape[0])

    def finalize(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        denom = float(max(1, self.n_tokens))
        diag = self.diag_h / denom
        full = self.h_rot / denom if self.h_rot is not None else None
        return diag, full


def _normalize_curvature(diag_h: torch.Tensor | None, cols: int, device: torch.device, damp: float) -> torch.Tensor:
    if diag_h is None:
        return torch.ones(cols, device=device, dtype=torch.float32)
    vec = diag_h.detach().reshape(-1).to(device=device, dtype=torch.float64)
    if vec.shape[0] != cols:
        raise ValueError(f"Expected diag_h length {cols}, got {vec.shape[0]}")
    vec = torch.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    mean = float(vec.mean().item())
    if mean > 0.0:
        vec = vec / mean
    return (vec + max(float(damp), 1e-12)).to(torch.float32)


def _decode_symbols(symbols: torch.Tensor, config: QtipConfig) -> torch.Tensor:
    packed = pack_kbit_codes(symbols, config.K)
    states = states_from_packed(packed, config.K, config.L, config.seq_len, 0, int(symbols.numel()))
    return decode_qtip_states(states, config).reshape(-1)


def _refit_encode_rotated_slice(
    target_rot: torch.Tensor,
    config: QtipConfig,
    col_weights: torch.Tensor,
    *,
    iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run weighted Viterbi + closed-form 64-block scale updates on a rotated slice."""
    rows, span_cols = target_rot.shape
    block = config.hadamard_block_size
    n_blocks = span_cols // block
    target_blocks = target_rot.reshape(rows * n_blocks, block)
    _, scales = _normalized_blocks(target_blocks)
    scales = scales.to(torch.float32)
    w_blocks = col_weights.reshape(1, n_blocks, block).expand(rows, -1, -1).reshape(-1, block)

    symbols = torch.empty(0, device=target_rot.device, dtype=torch.uint8)
    q_blocks = torch.zeros_like(target_blocks)
    for _ in range(max(1, int(iters))):
        safe_scales = scales.masked_fill(scales == 0, 1.0)
        norm_target = (target_blocks / safe_scales[:, None]).reshape(rows, span_cols)
        emit_weights = (w_blocks * scales[:, None].square()).reshape(rows, span_cols)
        symbols = encode_rotated_stream(norm_target, config, weights=emit_weights, pack=False)
        q_blocks = _decode_symbols(symbols, config).reshape(rows * n_blocks, block)
        den = (w_blocks * q_blocks * q_blocks).sum(dim=1)
        num = (w_blocks * target_blocks * q_blocks).sum(dim=1)
        scales = torch.where(den > 1e-12, num / (den + 1e-12), torch.zeros_like(num))

    w_hat_rot = (q_blocks * scales[:, None]).reshape(rows, span_cols)
    return symbols.reshape(rows, span_cols // config.V), scales.reshape(rows, n_blocks).to(torch.float32), w_hat_rot


@torch.no_grad()
def quantize_qtip_scale_refit(
    weight: torch.Tensor,
    config: QtipConfig | None = None,
    *,
    diag_h: torch.Tensor | None = None,
    iters: int = 2,
    damp: float = 1e-4,
) -> QtipTrellisTensor:
    """Encode QTIP 1MAD with optional diagonal Hessian weights and closed-form scale refit."""
    config = config if config is not None else QtipConfig()
    _validate_hessian_config(config)
    matrix = _float_matrix(weight)
    rows, cols = matrix.shape
    padded_cols = _padded_cols(cols, config)
    padded = pad(matrix, (0, padded_cols - cols)) if padded_cols > cols else matrix
    signs = _hadamard_signs(config, matrix.device)
    target_rot = _rotate_blocks(padded.reshape(-1, config.hadamard_block_size), signs).reshape(rows, padded_cols)
    col_weights = _normalize_curvature(diag_h, padded_cols, matrix.device, damp)
    symbols, scales, _ = _refit_encode_rotated_slice(target_rot, config, col_weights, iters=iters)
    return QtipTrellisTensor(
        (rows, cols), pack_kbit_codes(symbols.reshape(-1), config.K), scales.reshape(-1), config,
    )


def block_ldlt_decompose(
    h_rot: torch.Tensor,
    block_size: int,
    *,
    damp: float = 0.01,
    compute_device: torch.device | str | None = None,
) -> tuple[list[torch.Tensor], list[list[torch.Tensor | None]]]:
    """Compute forward block LDL^T of damped Hessian ``H = L @ diag(D) @ L.T``."""
    if h_rot.ndim != 2 or h_rot.shape[0] != h_rot.shape[1] or not h_rot.numel():
        raise ValueError("h_rot must be a non-empty square matrix")
    dim = h_rot.shape[0]
    if dim % block_size != 0:
        raise ValueError(f"h_rot size {dim} must be divisible by block_size={block_size}")
    num_blocks = dim // block_size
    store_device = h_rot.device
    target_device = store_device if compute_device is None else torch.device(compute_device)
    h_det = h_rot.detach().to(torch.float64)
    base = 0.5 * (h_det + h_det.T)
    mean_diag = float(base.diagonal().mean().item())
    scale = mean_diag if mean_diag > 0.0 else 1.0

    for factor in (damp, max(damp * 2.0, 0.02), max(damp * 10.0, 0.05), max(damp * 100.0, 0.25)):
        schur = base.to(device=target_device, dtype=torch.float64, copy=True)
        schur.diagonal().add_(factor * scale)
        d_blocks: list[torch.Tensor] = []
        l_lower: list[list[torch.Tensor | None]] = [[None] * num_blocks for _ in range(num_blocks)]
        ok = True
        for b in range(num_blocks):
            s, e = b * block_size, (b + 1) * block_size
            d_b = 0.5 * (schur[s:e, s:e] + schur[s:e, s:e].T)
            if int(torch.linalg.cholesky_ex(d_b).info.item()) != 0:
                ok = False
                break
            d_blocks.append(d_b.to(store_device))
            if b + 1 < num_blocks:
                tail_s = e
                l_tail = torch.linalg.solve(d_b, schur[s:e, tail_s:]).T
                for k in range(b + 1, num_blocks):
                    ks, ke = k * block_size, (k + 1) * block_size
                    l_lower[k][b] = l_tail[ks - tail_s:ke - tail_s].to(store_device)
                schur[tail_s:, tail_s:] -= l_tail @ schur[s:e, tail_s:]
                del l_tail
        del schur
        if ok:
            return d_blocks, l_lower
    raise RuntimeError("block_ldlt_decompose failed to produce SPD blocks even after damping escalation")


@torch.no_grad()
def quantize_qtip_block_ldlq(
    weight: torch.Tensor,
    config: QtipConfig,
    h_rot: torch.Tensor | None = None,
    *,
    damp: float = 0.01,
    scale_iters: int = 2,
    precomputed_ldlt: tuple[list[torch.Tensor], list[list[torch.Tensor | None]]] | None = None,
) -> QtipTrellisTensor:
    """Encode QTIP 1MAD using block LDL^T error feedback aligned to ``seq_len`` chunks."""
    _validate_hessian_config(config)
    matrix = _float_matrix(weight)
    rows, cols = matrix.shape
    padded_cols = _padded_cols(cols, config)
    block_len = config.seq_len * config.V
    if padded_cols % block_len != 0:
        raise ValueError(f"padded_cols={padded_cols} must be divisible by seq_len*V={block_len}")
    num_blocks = padded_cols // block_len
    if precomputed_ldlt is not None:
        d_blocks, l_lower = precomputed_ldlt
        if len(d_blocks) != num_blocks or len(l_lower) != num_blocks:
            raise ValueError(
                f"precomputed_ldlt block count {len(d_blocks)}/{len(l_lower)} does not match {num_blocks}"
            )
    else:
        if h_rot is None:
            raise ValueError("h_rot or precomputed_ldlt is required for block_ldlq")
        if h_rot.shape != (padded_cols, padded_cols):
            raise ValueError(f"Expected h_rot shape {(padded_cols, padded_cols)}, got {tuple(h_rot.shape)}")
        d_blocks, l_lower = block_ldlt_decompose(h_rot, block_len, damp=damp, compute_device=matrix.device)

    padded = pad(matrix, (0, padded_cols - cols)) if padded_cols > cols else matrix
    signs = _hadamard_signs(config, matrix.device)
    orig_rot = _rotate_blocks(padded.reshape(-1, config.hadamard_block_size), signs).reshape(rows, padded_cols)

    work = orig_rot.clone()
    codes_out: list[torch.Tensor | None] = [None] * num_blocks
    scales_out: list[torch.Tensor | None] = [None] * num_blocks
    for b in range(num_blocks - 1, -1, -1):
        s, e = b * block_len, (b + 1) * block_len
        col_w = _normalize_curvature(d_blocks[b].diagonal(), block_len, matrix.device, damp=1e-6)
        codes_b, scales_b, w_hat_b = _refit_encode_rotated_slice(work[:, s:e], config, col_w, iters=scale_iters)
        codes_out[b] = codes_b
        scales_out[b] = scales_b
        if b > 0:
            delta_b = (orig_rot[:, s:e] - w_hat_b).to(torch.float64)
            l_row = torch.cat([l_lower[b][j] for j in range(b)], dim=1).to(matrix.device)
            work[:, :s].add_((delta_b @ l_row).to(work.dtype))

    packed = pack_kbit_codes(torch.cat(codes_out, dim=1).reshape(-1), config.K)
    scales = torch.cat(scales_out, dim=1).reshape(-1)
    return QtipTrellisTensor((rows, cols), packed, scales, config)


def resolve_hessian_file(hessian_dir: str | Path, module_name: str) -> Path:
    """Resolve and sandbox ``<hessian_dir>/<module_name>.safetensors``."""
    if (
        not isinstance(module_name, str)
        or not module_name
        or "/" in module_name
        or "\\" in module_name
        or ".." in module_name
        or module_name == "."
    ):
        raise ValueError(f"Illegal Hessian module name: {module_name!r}")
    base = Path(hessian_dir).expanduser().resolve()
    target = (base / f"{module_name}.safetensors").resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Hessian path escapes directory: {module_name!r}")
    return target


def save_qtip_hessian(
    path: str | Path,
    *,
    diag_h: torch.Tensor,
    h_rot: torch.Tensor | None = None,
    n_tokens: int | None = None,
) -> Path:
    """Save rotated-domain Hessian tensors in a canonical safetensors file."""
    if not isinstance(diag_h, torch.Tensor) or diag_h.ndim != 1 or not diag_h.numel():
        raise ValueError("diag_h must be a non-empty 1D tensor")
    if not torch.isfinite(diag_h).all():
        raise ValueError("diag_h contains non-finite values")
    payload = {"diag_h": diag_h.detach().cpu().to(torch.float64).contiguous()}
    if h_rot is not None:
        if (
            not isinstance(h_rot, torch.Tensor)
            or h_rot.ndim != 2
            or h_rot.shape[0] != h_rot.shape[1]
            or h_rot.shape[0] != diag_h.shape[0]
        ):
            raise ValueError(f"h_rot must be square {(diag_h.shape[0], diag_h.shape[0])}")
        if not torch.isfinite(h_rot).all():
            raise ValueError("h_rot contains non-finite values")
        payload["h_rot"] = h_rot.detach().cpu().to(torch.float64).contiguous()
    metadata = {"format": "qtip-hessian-v1"}
    if n_tokens is not None:
        metadata["n_tokens"] = str(int(n_tokens))
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_save_safetensors(payload, target, metadata=metadata, save_fn=save_file)
    return target


def load_qtip_hessian(path: str | Path) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Load and validate rotated-domain Hessian tensors from safetensors."""
    target = Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"Hessian file not found: {target}")
    tensors = load_file(str(target), device="cpu")
    diag_h = tensors.get("diag_h")
    h_rot = tensors.get("h_rot")
    if diag_h is None and h_rot is None:
        raise ValueError(f"Hessian file contains neither diag_h nor h_rot: {target}")
    if diag_h is not None:
        if diag_h.ndim != 1 or not diag_h.numel() or not torch.isfinite(diag_h).all():
            raise ValueError(f"Invalid diag_h tensor in {target}")
        diag_h = diag_h.to(torch.float64)
    if h_rot is not None:
        if (
            h_rot.ndim != 2
            or h_rot.shape[0] != h_rot.shape[1]
            or not h_rot.numel()
            or not torch.isfinite(h_rot).all()
        ):
            raise ValueError(f"Invalid h_rot tensor in {target}")
        h_rot = h_rot.to(torch.float64)
    if diag_h is not None and h_rot is not None and h_rot.shape[0] != diag_h.shape[0]:
        raise ValueError(f"Mismatched diag_h/h_rot dimensions in {target}")
    return diag_h, h_rot


@torch.no_grad()
def quantize_qtip_with_mode(
    weight: torch.Tensor,
    config: QtipConfig,
    *,
    encoder_mode: str = "base",
    diag_h: torch.Tensor | None = None,
    h_rot: torch.Tensor | None = None,
    scale_refit_iters: int = 2,
    hessian_damp: float = 0.01,
    precomputed_ldlt: tuple[list[torch.Tensor], list[list[torch.Tensor | None]]] | None = None,
) -> QtipTrellisTensor:
    """Dispatch QTIP 1MAD offline encoding across supported encoder modes."""
    if encoder_mode not in QTIP_ENCODER_MODES:
        raise ValueError(f"Unsupported QTIP encoder_mode {encoder_mode!r}; expected one of {QTIP_ENCODER_MODES}")
    if int(scale_refit_iters) < 1:
        raise ValueError("scale_refit_iters must be >= 1")
    if float(hessian_damp) <= 0.0:
        raise ValueError("hessian_damp must be > 0")
    if encoder_mode == "base":
        return quantize_qtip_trellis(weight, config)
    if encoder_mode == "scale_refit":
        return quantize_qtip_scale_refit(weight, config, diag_h=None, iters=int(scale_refit_iters))
    if encoder_mode == "diag_h":
        if diag_h is None:
            raise ValueError("diag_h is required for encoder_mode='diag_h'")
        return quantize_qtip_scale_refit(
            weight, config, diag_h=diag_h, iters=int(scale_refit_iters), damp=float(hessian_damp)
        )
    if h_rot is None and precomputed_ldlt is None:
        raise ValueError("h_rot or precomputed_ldlt is required for encoder_mode='block_ldlq'")
    return quantize_qtip_block_ldlq(
        weight,
        config,
        h_rot,
        damp=float(hessian_damp),
        scale_iters=int(scale_refit_iters),
        precomputed_ldlt=precomputed_ldlt,
    )
