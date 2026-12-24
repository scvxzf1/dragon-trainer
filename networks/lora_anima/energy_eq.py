"""Training-only energy equalization for plain DiT LoRA projections."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Mapping

import torch

from library.config.normalize import is_flag_enabled, normalize_base_compute
from networks.attn_fuse import match_fused_spec

_SUPPORTED_FAMILIES = frozenset({"anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"})
_NON_PLAIN_FLAGS = (
    "use_dora", "use_ortho", "use_moe_style", "use_timestep_mask",
    "add_reft", "train_llm_adapter", "num_registers",
)


def _require_plain_lora(family, module_class, options):
    from networks.lora_modules import LoRAModule

    if (
        family not in _SUPPORTED_FAMILIES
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
        if alpha and family != "anima" and not options.get("lora_channel_stats_path"):
            raise ValueError(f"{family} requires its own lora_channel_stats_path for channel scaling")

    def validate(self, cfg, unet=None) -> None:
        _require_plain_lora(cfg.model_family, cfg.module_class, vars(cfg))
        if cfg.modules_dim is not None:
            raise ValueError("Energy equalization requires explicit ranks (disable dim_from_weights)")
        if cfg.model_family != "anima" and not cfg.unet_target_replace_modules:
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


@torch.no_grad()
def apply_spectral_grad_whitening(grad: torch.Tensor, beta: float) -> torch.Tensor:
    """Blend a gradient with its norm-matched thin-SVD polar factor."""
    beta = _spectral_beta(beta)
    if beta == 0:
        return grad
    if grad.ndim != 2 or not grad.is_floating_point():
        raise ValueError("spectral whitening requires a floating-point matrix")
    with torch.autocast(device_type=grad.device.type, enabled=False):
        matrix = grad.float()
        # Keep overflow visible to the trainer's finite guard / GradScaler.
        # SVD itself must never receive NaN/Inf, even on a dropped step.
        norm = matrix.norm()
        finite = torch.isfinite(norm)
        matrix = torch.where(finite, matrix, 0.0)
        u, _, vh = torch.linalg.svd(matrix, full_matrices=False)
        polar = u @ vh
        polar = polar * (norm / polar.norm().clamp_min(1e-12))
        blended = (1 - beta) * matrix + beta * polar
        return torch.where(finite, blended.to(grad.dtype), grad)


@torch.no_grad()
def whiten_lora_gradients(loras, beta: float) -> None:
    """Transform accumulated, synchronized DiT gradients once before clipping."""
    for lora in loras:
        for projection in (lora.lora_down, lora.lora_up):
            grad = projection.weight.grad
            if grad is not None:
                grad.copy_(apply_spectral_grad_whitening(grad, beta))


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
