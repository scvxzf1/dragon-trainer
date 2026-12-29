"""Real-length MOSS empty-prompt cache and whole-caption dropout."""

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open

from library.io.cache import atomic_save_safetensors
from . import cache_policy

MOSS_UNCOND_CACHE_PREFIX = "_moss_image_uncond_te"
_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)


def moss_uncond_cache_filename(quantization: str) -> str:
    if quantization not in cache_policy.MOSS_CACHE_QUANTIZATIONS:
        raise ValueError("Invalid MOSS uncond cache quantization")
    return f"{MOSS_UNCOND_CACHE_PREFIX}_{quantization}.safetensors"


def _checked_path(path: str | Path, quantization: str) -> Path:
    path = Path(path).expanduser()
    if ".." in path.parts or path.is_symlink():
        raise ValueError("MOSS uncond cache path cannot traverse parents or point to a symlink")
    if path.name.startswith(f"{MOSS_UNCOND_CACHE_PREFIX}_"):
        expected = moss_uncond_cache_filename(quantization)
        if path.name != expected:
            raise ValueError(f"MOSS uncond cache filename must match effective quantization: {expected}")
    return path


def resolve_moss_uncond_path(
    base_dir: str | Path, quantization: str, max_text_tokens=cache_policy.MOSS_MAX_LENGTH,
) -> Path:
    """Pass cache_policy.effective_quantization(encoder_path, requested) here and to save/load.

    For auto, a ComfyUI W4A8 encoder uses w4a8. Other encoders retain auto.
    The length cap is bound in metadata.
    """
    cache_policy.resolve_text_token_cap(max_text_tokens)
    return _checked_path(Path(base_dir) / moss_uncond_cache_filename(quantization), quantization)


def _validate_condition(hiddens, mask, *, batched: bool, cap: int = cache_policy.MOSS_MAX_LENGTH) -> None:
    name = "batch" if batched else "uncond"
    if not isinstance(hiddens, torch.Tensor) or hiddens.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"MOSS {name} hiddens must be floating-point tensors")
    if (hiddens.ndim != (3 if batched else 2) or hiddens.shape[-1] != cache_policy.MOSS_HIDDEN_SIZE
            or not 0 < hiddens.shape[-2] <= cap or not hiddens.numel()):
        shape = "[B,S,4096]" if batched else "[L,4096]"
        raise ValueError(f"MOSS {name} hiddens require {shape} with sequence length in [1, {cap}]")
    if (not isinstance(mask, torch.Tensor) or mask.shape != hiddens.shape[:-1]
            or mask.device != hiddens.device):
        raise ValueError(f"MOSS {name} mask must match hiddens shape and device")
    if mask.dtype != torch.bool and (mask.is_complex() or not ((mask == 0) | (mask == 1)).all()):
        raise ValueError(f"MOSS {name} mask must be binary")
    if not mask.bool().any(dim=-1).all():
        raise ValueError(f"MOSS {name} mask requires at least one valid token per sample")
    # Reduce first to avoid materializing a full [B,S,4096] finiteness mask.
    low, high = torch.aminmax(hiddens.detach())
    if not (low.isfinite() & high.isfinite()):
        raise ValueError(f"MOSS {name} hiddens must be finite")


def _validate_sidecar(hiddens, mask, cap: int) -> None:
    if not isinstance(hiddens, torch.Tensor) or hiddens.dtype != torch.bfloat16:
        raise ValueError("MOSS uncond cache hiddens must be BF16")
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise ValueError("MOSS uncond cache mask must be bool")
    _validate_condition(hiddens, mask, batched=False, cap=cap)


def save_moss_uncond_cache(
    path: str | Path, hiddens: torch.Tensor, mask: torch.Tensor, *,
    quantization: str, max_text_tokens: int, encoder_path: str | Path | None = None,
) -> None:
    """Publish one encoding. If given a requested mode, supply encoder_path for detection."""
    cap = cache_policy.resolve_text_token_cap(max_text_tokens)
    if quantization != cache_policy.COMFY_W4A8:
        quantization = cache_policy.effective_quantization(encoder_path, quantization)
    path = _checked_path(path, quantization)
    _validate_sidecar(hiddens, mask, cap)
    atomic_save_safetensors(
        {"hiddens": hiddens.detach().cpu().contiguous(), "mask": mask.detach().cpu().contiguous()},
        path, metadata=cache_policy.text_cache_metadata(quantization, cap),
    )


def load_moss_uncond_cache(
    path: str | Path, *, quantization: str, max_text_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read both tensors and their identity from the same CPU file handle."""
    path = _checked_path(path, quantization)
    cap = cache_policy.resolve_text_token_cap(max_text_tokens)
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            # Ordinary TE caches tolerate v1. Uncond caches always require a cap.
            if metadata.get("cache_schema") != cache_policy.MOSS_TEXT_CACHE_SCHEMA:
                raise ValueError("Missing or incompatible MOSS uncond cache_schema")
            cache_policy.validate_cache_metadata(metadata, quantization, str(path), cap)
            if set(handle.keys()) != {"hiddens", "mask"}:
                raise ValueError("MOSS uncond cache must contain exactly hiddens and mask")
            hiddens, mask = handle.get_tensor("hiddens"), handle.get_tensor("mask")
    except (OSError, SafetensorError, RuntimeError) as exc:
        raise ValueError(f"Cannot read MOSS uncond cache at {path}") from exc
    _validate_sidecar(hiddens, mask, cap)
    return hiddens, mask


def _as_rate_tensor(values) -> torch.Tensor:
    try:
        return torch.as_tensor(values)
    except (TypeError, RuntimeError) as exc:
        raise ValueError("MOSS caption dropout rates must be a floating-point vector") from exc


def apply_moss_caption_dropout(
    hiddens: torch.Tensor, mask: torch.Tensor, dropout_rates,
    uncond_hidden: torch.Tensor | None = None, uncond_mask: torch.Tensor | None = None, *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Require floating rates [B]. All-zero rates leave the uncond pair unused."""
    rates = _as_rate_tensor(dropout_rates)
    if rates.ndim != 1 or not rates.numel() or rates.dtype not in _FLOAT_DTYPES:
        raise ValueError("MOSS caption dropout rates require a floating-point vector [B]")
    if not ((rates >= 0) & (rates <= 1)).all():
        raise ValueError("MOSS caption dropout rates must be finite and in [0, 1]")
    _validate_condition(hiddens, mask, batched=True)
    if rates.shape[0] != hiddens.shape[0]:
        raise ValueError("MOSS caption dropout requires one rate per batch row")
    if not rates.any():
        return hiddens, mask
    if uncond_hidden is None or uncond_mask is None:
        raise ValueError("MOSS caption_dropout_rate > 0 requires uncond_embeds (hiddens, mask)")
    _validate_condition(uncond_hidden, uncond_mask, batched=False)

    device = generator.device if generator is not None else rates.device
    draws = torch.rand(rates.shape, device=device, generator=generator)
    rows = (draws < rates.to(device)).nonzero(as_tuple=True)[0]
    if not rows.numel():
        return hiddens, mask

    rows = rows.to(hiddens.device)
    valid = uncond_hidden[uncond_mask.bool()].to(hiddens)
    if uncond_hidden.dtype != hiddens.dtype and not torch.isfinite(valid).all():
        raise ValueError("MOSS uncond hiddens must remain finite in the batch dtype")
    length = valid.shape[0]
    extra = length - hiddens.shape[1]
    if extra > 0:
        out_hiddens = F.pad(hiddens, (0, 0, 0, extra))
        out_mask = F.pad(mask, (0, extra))
    else:
        out_hiddens, out_mask = hiddens.clone(), mask.clone()
    out_hiddens[rows, :length] = valid
    out_hiddens[rows, length:] = 0
    out_mask[rows, :length] = True
    out_mask[rows, length:] = False
    return out_hiddens, out_mask


def apply_moss_caption_dropout_inplace(
    caption_dropout_rates, *, text_encoder_outputs=None, uncond_embeds=None, generator=None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compatibility hook. Callers must use the returned pair because S can grow."""
    rates = _as_rate_tensor(caption_dropout_rates)
    if text_encoder_outputs is None:
        if not rates.ne(0).any():
            return None
        missing = "uncond_embeds" if uncond_embeds is None else "text_encoder_outputs"
        raise ValueError(f"MOSS caption_dropout_rate > 0 requires {missing} (hiddens, mask)")
    if not isinstance(text_encoder_outputs, (list, tuple)) or len(text_encoder_outputs) != 2:
        raise ValueError("MOSS text_encoder_outputs must be a (hiddens, mask) pair")
    # Legacy scalar zero disables dropout even when both pairs are supplied.
    if rates.ndim == 0 and rates == 0:
        return tuple(text_encoder_outputs)
    # The core requires a complete pair only when at least one rate is positive.
    if not isinstance(uncond_embeds, (list, tuple)) or len(uncond_embeds) != 2:
        uncond_embeds = (None, None)
    return apply_moss_caption_dropout(
        *text_encoder_outputs, rates, *uncond_embeds, generator=generator,
    )
