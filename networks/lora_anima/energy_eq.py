"""Training-only energy equalization for dense Anima LoRA projections."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Mapping

import torch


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

    def validate(self, cfg) -> None:
        from networks.lora_modules import LoRAModule

        if (
            cfg.model_family != "anima"
            or cfg.module_class is not LoRAModule
            or cfg.use_timestep_mask
            or cfg.add_reft
            or cfg.num_registers
            or cfg.train_llm_adapter
        ):
            raise ValueError("Energy equalization requires plain Anima LoRA")

    def configure(self, network) -> None:
        loras = network.unet_loras
        if not loras or any(lora.lora_down.weight.ndim != 2 for lora in loras):
            raise ValueError("Energy equalization requires DiT Linear projections")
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

    Anima calibration stores token-averaged |x|, called 'rms' in the A/B
    harness. Normalize relative to the floor before exponentiation so even
    tiny inputs do not overflow. Bound the dynamic range for FP16 consumers.
    """
    alpha = _nonnegative(alpha, "channel_scaling_alpha")
    if alpha == 0:
        return torch.ones_like(mean_abs, dtype=torch.float32)
    values = mean_abs.float()
    _validate_vector(values, "channel mean_abs")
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


@torch.no_grad()
def _scale_layer_alphas(loras, power: float) -> None:
    """Keep the live alpha buffer and the cached forward/merge scale in sync."""
    norms = []
    for lora in loras:
        module = lora.org_module_ref[0]
        weight = getattr(module, "weight", None)
        if (
            not isinstance(module, torch.nn.Linear)
            or not isinstance(weight, torch.Tensor)
            or weight.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or weight.shape != (module.out_features, module.in_features)
        ):
            raise ValueError(f"lora_layer_wfrob_power requires dense Linear weights: {lora.lora_name}")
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
