"""Training-only energy equalization for plain DiT LoRA projections."""

from __future__ import annotations

import logging
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from typing import Mapping

import torch

from library.config.normalize import is_flag_enabled, normalize_base_compute
from networks.attn_fuse import match_fused_spec

_NON_PLAIN_FLAGS = (
    "use_dora", "use_ortho", "use_moe_style", "use_timestep_mask",
    "add_reft", "train_llm_adapter", "num_registers",
)


def _energy_eq_topology(family: str):
    from library.models.family_registry import MODEL_FAMILY_REGISTRY

    spec = MODEL_FAMILY_REGISTRY.get(family)
    return spec.topology if spec is not None else None


def _require_plain_lora(family, module_class, options):
    from networks.lora_modules import LoRAModule

    topology = _energy_eq_topology(family)
    if (
        topology is None
        or not topology.supports_energy_eq
        or module_class is not LoRAModule
        or options.get("network_module") not in (None, "", "networks.lora_anima")
        or any(is_flag_enabled(options.get(key)) for key in _NON_PLAIN_FLAGS)
    ):
        raise ValueError("lora_safe_channel_scaling and energy equalization require plain DiT LoRA")


def _nonnegative(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value}")
    return value


def _spectral_beta(value: float) -> float:
    beta = _nonnegative(value, "lora_grad_spectral_beta")
    if beta > 1:
        raise ValueError("lora_grad_spectral_beta must be in [0, 1]")
    return beta


@dataclass(frozen=True)
class EnergyEq:
    safe_channel_scaling: bool = False
    layer_wfrob_power: float = 0.0
    grad_spectral_beta: float = 0.0

    @classmethod
    def from_kwargs(cls, kwargs: Mapping[str, object]) -> EnergyEq:
        safe = str(kwargs.get("lora_safe_channel_scaling", False)).strip().lower()
        if safe not in ("true", "false", "1", "0"):
            raise ValueError("lora_safe_channel_scaling must be true or false")
        power = _nonnegative(kwargs.get("lora_layer_wfrob_power", 0), "lora_layer_wfrob_power")
        beta = _spectral_beta(kwargs.get("lora_grad_spectral_beta", 0))
        return cls(safe in ("true", "1") or power > 0 or beta > 0, power, beta)

    def validate_training(self, args) -> None:
        """Check the training recipe before post-apply base packing can hide it."""
        from library.training.pp.gate import pipeline_parallel_enabled

        options = args if isinstance(args, Mapping) else vars(args)
        if pipeline_parallel_enabled(args) or is_flag_enabled(options.get("network_train_text_encoder_only")):
            raise ValueError("Energy equalization requires non-pipeline DiT training")
        if is_flag_enabled(options.get("dim_from_weights")):
            raise ValueError("Energy equalization requires explicit ranks (disable dim_from_weights)")
        if self.layer_wfrob_power and normalize_base_compute(options.get("base_compute")) != "bf16":
            raise ValueError("lora_layer_wfrob_power requires dense Linear weights (disable base quantization)")

    def validate_options(self, options: Mapping[str, object], family: str, module_class: type) -> None:
        """Shared by preflight and the factory after network_args resolution."""
        self.validate_training(options)
        _require_plain_lora(family, module_class, options)
        alpha = _nonnegative(options.get("channel_scaling_alpha") or 0, "channel_scaling_alpha")
        topology = _energy_eq_topology(family)
        if alpha and not topology.has_vendored_channel_stats and not options.get("lora_channel_stats_path"):
            raise ValueError(f"{family} requires its own lora_channel_stats_path for channel scaling")

    def validate(self, cfg, unet=None) -> None:
        _require_plain_lora(cfg.model_family, cfg.module_class, vars(cfg))
        if cfg.modules_dim is not None:
            raise ValueError("Energy equalization requires explicit ranks (disable dim_from_weights)")
        topology = _energy_eq_topology(cfg.model_family)
        if topology.energy_eq_requires_target_containers and not cfg.unet_target_replace_modules:
            raise ValueError(f"Energy equalization requires {cfg.model_family} DiT target containers")
        # A mixed checkpoint can leave every *selected* attention projection
        # dense while packing the MLP. Its base_compute is still 'bf16'.
        if self.layer_wfrob_power and (
            getattr(unet, "_qtip_family", None) or getattr(unet, "_mixed_nf4_family", None)
        ):
            raise ValueError("lora_layer_wfrob_power requires dense Linear weights (QTIP/mixed NF4 detected)")

    def configure(self, network) -> None:
        loras = network.unet_loras
        if not loras or any(lora.lora_down.weight.ndim != 2 for lora in loras):
            raise ValueError(
                f"lora_safe_channel_scaling requires DiT Linear projections matching {network.cfg.model_family}"
            )
        for lora in loras:
            spec = match_fused_spec(lora.lora_name)
            if spec and lora.lora_up.out_features % len(spec.component_letters):
                raise ValueError(f"Cannot split {lora.lora_name} into equal attention projections")
        if self.layer_wfrob_power:
            _scale_layer_alphas(loras, self.layer_wfrob_power)
        if self.grad_spectral_beta:
            network.transform_optimizer_gradients = partial(
                whiten_lora_gradients, loras, self.grad_spectral_beta
            )


def _validate_vector(values: torch.Tensor, name: str) -> None:
    if values.ndim != 1 or not values.numel():
        raise ValueError(f"{name} must be a non-empty vector")
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{name} must be finite and non-negative")


def compute_safe_channel_scales(mean_abs: torch.Tensor, alpha: float) -> torch.Tensor:
    """Return forward scales s. The input multiplier 1/s has unit RMS.

    Anima supplies token-averaged |x|. MOSS A/B supplies per-channel RMS.
    Both are nonnegative magnitudes, used as supplied without conversion.
    Normalize relative to the floor before exponentiation so even
    tiny inputs do not overflow. Bound the dynamic range for FP16 consumers.
    """
    alpha = _nonnegative(alpha, "channel_scaling_alpha")
    if alpha == 0:
        return torch.ones_like(mean_abs, dtype=torch.float32)
    values = mean_abs.float()
    _validate_vector(values, "channel magnitude")
    median = values.median()
    if median == 0:
        positive = values[values > 0]
        if not positive.numel():
            return torch.ones_like(values)
        median = positive.median()
    floor = (0.25 * median).clamp_min(1e-6)
    relative = values.clamp_min(floor) / floor
    inv = relative.pow(-alpha).clamp_min(1.0 / 4096)
    return inv.square().mean().sqrt() / inv


def compute_weight_frob_layer_scales(norms: torch.Tensor, power: float) -> torch.Tensor:
    """One Frobenius norm per adapted Linear, with the A/B midpoint median."""
    power = _nonnegative(power, "lora_layer_wfrob_power")
    values = norms.float()
    _validate_vector(values, "weight Frobenius norms")
    if power == 0 or not values.any():
        return torch.ones_like(values)
    median = torch.quantile(values, 0.5)
    if median == 0:
        median = torch.quantile(values[values > 0], 0.5)
    return (values / median.clamp_min(1e-6)).pow(power).clamp(0.25, 4.0)


# Smaller chunks improve CPU cache locality. These are scratch estimates,
# excluding solver workspaces and the minimum of one complete projection.
_WHITEN_CPU_BATCH_BYTES = 16 * 1024**2
_WHITEN_BATCH_BYTES = 64 * 1024**2
_WHITEN_BACKEND_ENV = "DRAGON_ENERGY_EQ_WHITEN_BACKEND"
_WHITEN_STATS_ENV = "DRAGON_ENERGY_EQ_WHITEN_STATS"


def _whitening_backend() -> str:
    backend = os.getenv(_WHITEN_BACKEND_ENV, "eigh_tiered").strip().lower()
    if backend not in ("eigh", "eigh_fp64", "eigh_tiered", "ns", "svd", "batched_svd"):
        raise ValueError(
            f"{_WHITEN_BACKEND_ENV} must be eigh, eigh_fp64, eigh_tiered, ns, svd or batched_svd, got {backend!r}"
        )
    return backend


def _check_matrix(grad: torch.Tensor) -> None:
    if grad.ndim != 2 or not grad.is_floating_point():
        raise ValueError("spectral whitening requires a floating-point matrix")


def _svd_polar(matrix: torch.Tensor) -> torch.Tensor:
    u, _, vh = torch.linalg.svd(matrix, full_matrices=False)
    return u @ vh


def _eigh_inv_sqrt(gram: torch.Tensor, rel_tol: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    values, vectors = torch.linalg.eigh(gram)
    # Forming the Gram squares the condition number. Reject the entire
    # matrix when the small eigenvalues lose precision, including nulls.
    reliable = values[:, 0] > rel_tol * values[:, -1]
    weights = values.masked_fill(~reliable[:, None], 1.0).rsqrt()
    return torch.bmm(vectors * weights.unsqueeze(1), vectors.mT), reliable


def _ns_inv_sqrt(gram: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Seven coupled Newton-Schulz steps on the small Gram for A/B runs."""
    # The maximum absolute row sum bounds the spectral radius.
    scale = gram.abs().sum(-1, keepdim=True).amax(-2, keepdim=True).clamp_min(1e-30)
    identity = torch.eye(gram.size(-1), device=gram.device, dtype=gram.dtype).expand_as(gram)
    y, z = gram / scale, identity
    for _ in range(7):
        factor = torch.baddbmm(identity, z, y, beta=1.5, alpha=-0.5)
        y, z = torch.bmm(y, factor), torch.bmm(factor, z)
    residual = (torch.bmm(z, y) - identity).abs().amax(dim=(-2, -1))
    return z * scale.rsqrt(), residual < 1e-5


def _gram_polar(
    matrix: torch.Tensor, backend: str, *, check_residual: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return polar candidates and the batch indices that need a stronger solver."""
    # Rebuild the Gram from the original gradients and keep the product in FP64.
    work = matrix.double() if backend == "eigh_fp64" else matrix
    tall = matrix.size(1) > matrix.size(2)
    wide = work.mT if tall else work
    gram = torch.bmm(wide, wide.mT)
    if backend == "eigh_fp64":
        inverse, reliable = _eigh_inv_sqrt(gram, rel_tol=1e-11)
    else:
        inverse, reliable = _ns_inv_sqrt(gram) if backend == "ns" else _eigh_inv_sqrt(gram)
    polar = (torch.bmm(work, inverse) if tall else torch.bmm(inverse, work)).to(matrix.dtype)
    if check_residual:
        # ||I - R G R||_F / ||I||_F checks orthogonality on the small Gram
        # without another product over the long dimension of the projection.
        rank = gram.size(-1)
        identity = torch.eye(rank, dtype=gram.dtype, device=gram.device)
        residual = torch.baddbmm(identity, torch.bmm(inverse, gram), inverse, alpha=-1)
        reliable &= torch.linalg.matrix_norm(residual) <= 1e-4 * math.sqrt(rank)
        reliable &= torch.isfinite(polar.norm(dim=(-2, -1)))
    nonzero = gram.diagonal(dim1=-2, dim2=-1).amax(-1) > 0
    return polar, (nonzero & ~reliable).nonzero(as_tuple=True)[0]


def _batched_polar(
    matrix: torch.Tensor, backend: str, stats: Counter[str] | None = None
) -> torch.Tensor:
    tiered = backend == "eigh_tiered"
    if (tiered or backend == "eigh_fp64") and matrix.device.type == "mps":
        raise ValueError(f"{backend} whitening is not supported on MPS devices")
    polar, indices = _gram_polar(matrix, backend, check_residual=tiered)
    fp64_count = matrix.size(0) if backend == "eigh_fp64" else 0
    if tiered and indices.numel():
        fp64_count = indices.numel()
        # A wide projection may fill a chunk by itself. For a full retry,
        # release the rejected output and avoid a full-size gather and scatter.
        if fp64_count == matrix.size(0):
            del polar
            polar, indices = _gram_polar(matrix, "eigh_fp64", check_residual=True)
        else:
            retry, failed = _gram_polar(matrix.index_select(0, indices), "eigh_fp64", check_residual=True)
            polar.index_copy_(0, indices, retry)
            del retry
            indices = indices.index_select(0, failed)
    # A pseudoinverse drops null directions that the original thin SVD
    # completes. Keep the original orientation even for a partial retry.
    if indices.numel():
        if tiered and indices.numel() == matrix.size(0):
            del polar
            polar = _svd_polar(matrix)
        else:
            polar.index_copy_(0, indices, _svd_polar(matrix.index_select(0, indices)))
    if stats is not None:
        stats.update(total=matrix.size(0), fp64=fp64_count, svd=indices.numel())
    return polar


def _whiten_batch(
    grad: torch.Tensor, beta: float, backend: str, stats: Counter[str] | None = None
) -> torch.Tensor:
    """Whiten independent matrices, keeping invalid inputs visible to GradScaler."""
    with torch.autocast(device_type=grad.device.type, enabled=False):
        matrix = grad.float()
        peak = matrix.abs().amax(dim=(-2, -1), keepdim=True)
        active = torch.isfinite(peak) & (peak > 0)
        # Rescale only extreme magnitudes to keep FP32 sums of squares in range.
        scale = torch.where(active & ((peak < 1e-12) | (peak > 1e12)), peak, 1.0)
        matrix = torch.where(active, matrix, 0.0).div_(scale)
        if backend in ("svd", "batched_svd"):
            polar = _svd_polar(matrix)
        elif stats is None:
            polar = _batched_polar(matrix, backend)
        else:
            polar = _batched_polar(matrix, backend, stats)
        norm = matrix.norm(dim=(-2, -1), keepdim=True)
        polar_norm = polar.norm(dim=(-2, -1), keepdim=True)
        polar.mul_(norm / polar_norm.clamp_min(1e-12))
        # Both operands are private scratch. Reuse them for the original blend.
        blended = matrix.mul_(1 - beta).add_(polar.mul_(beta))
        blended = blended.mul_(scale).to(grad.dtype)
        # A finite FP32 result can overflow on the way back to FP16.
        valid = active & (polar_norm > 0) & torch.isfinite(blended.abs().amax(dim=(-2, -1), keepdim=True))
        return torch.where(valid, blended, grad)


@torch.no_grad()
def apply_spectral_grad_whitening(grad: torch.Tensor, beta: float) -> torch.Tensor:
    """Blend a gradient with its norm-matched polar factor without mutating it."""
    beta = _spectral_beta(beta)
    if beta == 0:
        return grad
    _check_matrix(grad)
    if not grad.numel():
        return grad
    backend = _whitening_backend()
    if backend == "svd":
        return _whiten_batch(grad, beta, backend)
    return _whiten_batch(grad.unsqueeze(0), beta, backend).squeeze(0)


@torch.no_grad()
def whiten_lora_gradients(loras, beta: float) -> None:
    """Transform synchronized DiT gradients once before clipping.

    DRAGON_ENERGY_EQ_WHITEN_STATS=1 logs per-hook FP64 and SVD usage for
    the eigh backends. Both percentages use the full matrix count.
    """
    beta = _spectral_beta(beta)
    if beta == 0:
        return
    backend = _whitening_backend()
    stats = Counter() if backend.startswith("eigh") and os.getenv(_WHITEN_STATS_ENV) == "1" else None
    whiten_batch = _whiten_batch if stats is None else partial(_whiten_batch, stats=stats)
    groups = defaultdict(list)
    for lora in loras:
        for projection in (lora.lora_down, lora.lora_up):
            grad = projection.weight.grad
            if grad is None:
                continue
            _check_matrix(grad)
            if grad.numel():
                groups[grad.shape, grad.dtype, grad.device].append(grad)
    for group in groups.values():
        if backend == "svd":
            for grad in group:
                grad.copy_(_whiten_batch(grad, beta, backend))
            continue
        budget = _WHITEN_CPU_BATCH_BYTES if group[0].device.type == "cpu" else _WHITEN_BATCH_BYTES
        # Allow eight FP32 matrix-sized buffers for stacking, factors and output.
        chunk_size = max(1, min(64, budget // (8 * 4 * group[0].numel())))
        for start in range(0, len(group), chunk_size):
            chunk = group[start:start + chunk_size]
            result = whiten_batch(torch.stack(chunk), beta, backend)
            torch._foreach_copy_(chunk, result.unbind())
            del result
    if stats:
        # Count all submitted matrices, including zero/invalid inputs, as in the A/B probe.
        total, fp64, svd = stats["total"], stats["fp64"], stats["svd"]
        logging.getLogger(__name__).info(
            "whiten backend=%s total=%d fp64=%d (%.2f%%) svd=%d (%.2f%%)",
            backend, total, fp64, 100 * fp64 / total, svd, 100 * svd / total,
        )


def require_dense_weight(module, name: str) -> torch.Tensor:
    """Reject packed targets before any weight-dependent initialization."""
    error = f"lora_layer_wfrob_power requires dense Linear weights: {name}"
    if (
        type(module) is not torch.nn.Linear
        or getattr(module, "_is_lora_linear_target", False)
        or hasattr(module, "_jetfire_base_forward")
    ):
        raise ValueError(error)
    weight = getattr(module, "weight", None)
    if (
        type(weight) not in (torch.Tensor, torch.nn.Parameter)
        or getattr(weight, "quant_state", None) is not None
        or weight.is_meta
        or weight.layout != torch.strided
        or weight.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or weight.shape != (module.out_features, module.in_features)
    ):
        raise ValueError(error)
    return weight


@torch.no_grad()
def _scale_layer_alphas(loras, power: float) -> None:
    """Keep the live alpha buffer and the cached forward/merge scale in sync."""
    norms = []
    for lora in loras:
        weight = require_dense_weight(lora.org_module_ref[0], lora.lora_name)
        norms.append(torch.linalg.vector_norm(weight, dtype=torch.float32).item())
    scales = compute_weight_frob_layer_scales(torch.tensor(norms, dtype=torch.float32), power)
    for lora, scale in zip(loras, scales.tolist(), strict=True):
        lora.base_alpha = float(lora.alpha)
        lora.alpha = lora.alpha.float() * scale
        lora.scale = float(lora.alpha) / lora.lora_dim


def bake_layer_scales(loras, weights: dict[str, torch.Tensor]) -> None:
    """Export ordinary LoRA up weights, even for metadata-free .pt files."""
    for lora in loras:
        alpha_key = f"{lora.lora_name}.alpha"
        up_key = f"{lora.lora_name}.lora_up.weight"
        up = weights[up_key]
        factor = lora.scale * lora.lora_dim / lora.base_alpha
        weights[up_key] = (up.float() * factor).to(up.dtype)
        weights[alpha_key] = weights[alpha_key].new_tensor(lora.base_alpha)


def match_training_alphas(loras, weights: dict[str, torch.Tensor]) -> None:
    """Keep the incoming delta when warm-starting with different layer factors.

    Loading a buffer does not change the Python scale cached by LoRAModule.
    Express the saved up projection in the new scale before loading either.
    """
    for lora in loras:
        alpha_key = f"{lora.lora_name}.alpha"
        up_key = f"{lora.lora_name}.lora_up.weight"
        if up_key not in weights or alpha_key not in weights:
            continue
        saved_alpha = float(weights[alpha_key]) or lora.lora_dim
        current_alpha = lora.scale * lora.lora_dim
        if saved_alpha != current_alpha:
            weights[up_key] = weights[up_key].float() * (saved_alpha / current_alpha)
            weights[alpha_key] = lora.alpha.detach().clone()
