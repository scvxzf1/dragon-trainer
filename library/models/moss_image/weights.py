"""Local Diffusers, single-file, prequantized, and QTIP 1MAD component loading for MOSS."""

from __future__ import annotations

import logging
from pathlib import Path
import torch

from library.models.component_loader_utils import (
    hf_pretrained_load_kwargs,
    is_prequantized_hf_dir,
    is_quant_aux_key,
    load_state_dict_from_path,
    place_loaded_module,
    validate_loaded_state_dict,
)

logger = logging.getLogger(__name__)
_DIT_PREFIXES = ("model.diffusion_model.", "transformer.", "net.")


def _strip_dit_prefixes(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        for prefix in _DIT_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        cleaned[key] = value
    return cleaned


def _load_component(cls, path, component, *, dtype, device):
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("MOSS components require BF16, FP16 or FP32")
    root = Path(path).expanduser()
    if (root / component / "config.json").is_file():
        root = root / component
    if not (root / "config.json").is_file():
        raise ValueError(f"Missing local MOSS {component}/config.json: {root}")
    prequantized = is_prequantized_hf_dir(root, component=component)
    kwargs = hf_pretrained_load_kwargs(
        root,
        dtype=dtype,
        device=device if prequantized else None,
        component=component,
        dtype_kwarg="torch_dtype",
        low_cpu_mem_usage=True,
    )
    kwargs["output_loading_info"] = True
    model, info = cls.from_pretrained(str(root), **kwargs)
    if prequantized:
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
            if info.get(key):
                logger.warning("MOSS %s %s during prequantized load: %s", component, key, info[key][:5])
        if info.get("error_msgs"):
            raise ValueError(f"MOSS {component} strict load failed: {info['error_msgs']}")
        return place_loaded_module(model, device=device, dtype=None).eval()

    if info.get("unexpected_keys"):
        logger.warning("MOSS %s unexpected keys ignored: %s", component, info["unexpected_keys"][:5])
    errors = {key: info.get(key) for key in (
        "missing_keys", "mismatched_keys", "error_msgs"
    ) if info.get(key)}
    if errors:
        raise ValueError(f"MOSS {component} strict load failed: {errors}")
    return place_loaded_module(model, device=device, dtype=dtype).eval()


def load_moss_transformer(path, *, dtype, device="cpu", config=None):
    from .dit import MOSSImageTransformer
    from library.quantization.format import inspect_mixed_nf4
    from library.quantization.qtip_format import inspect_qtip_checkpoint

    candidate = Path(path).expanduser()
    is_st_candidate = candidate.is_file() and candidate.suffix.lower() not in {".pt", ".pth", ".bin", ".ckpt"}
    if is_st_candidate and inspect_qtip_checkpoint(candidate, family="moss_image") is not None:
        from library.quantization.qtip_checkpoint import load_qtip_into

        if dtype != torch.bfloat16:
            raise ValueError("QTIP 1MAD checkpoint requires BF16 compute")
        with torch.device("meta"):
            model = MOSSImageTransformer(**config) if config is not None else MOSSImageTransformer()
        load_qtip_into(model, candidate, family="moss_image", dtype=dtype, device=device)
        return model.eval()
    if is_st_candidate and inspect_mixed_nf4(candidate, family="moss_image") is not None:
        from library.quantization.mixed_nf4 import load_mixed_nf4_into

        if dtype != torch.bfloat16:
            raise ValueError("Mixed NF4 checkpoint requires BF16 compute")
        with torch.device("meta"):
            model = MOSSImageTransformer(**config) if config is not None else MOSSImageTransformer()
        load_mixed_nf4_into(model, candidate, family="moss_image", dtype=dtype, device=device)
        return model.eval()
    if candidate.is_file():
        if dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError("MOSS components require BF16, FP16 or FP32")
        with torch.device("meta"):
            model = MOSSImageTransformer(**config) if config is not None else MOSSImageTransformer()
        state_dict = _strip_dit_prefixes(load_state_dict_from_path(candidate, device="cpu"))
        expected_keys = set(model.state_dict())
        matched = expected_keys & set(state_dict)
        if not matched:
            raise ValueError(f"MOSS transformer checkpoint matched 0 parameters: {candidate}")
        validate_loaded_state_dict(model, state_dict, None, component="MOSS transformer", path=candidate)
        info = model.load_state_dict(state_dict, strict=False, assign=True)
        validate_loaded_state_dict(
            model, state_dict, info, component="MOSS transformer", path=candidate,
            allowed_missing_fn=lambda key: key == "rope.bands",
            allowed_unexpected_fn=is_quant_aux_key,
        )
        if hasattr(model, "rope") and getattr(model.rope, "bands", None) is not None:
            if model.rope.bands.is_meta:
                model.rope.bands = model.rope._default_bands(torch.device(device))
        return place_loaded_module(model, device=device, dtype=dtype).eval()
    return _load_component(
        MOSSImageTransformer, path, "transformer", dtype=dtype, device=device
    )


def load_moss_vae(path, *, dtype, device="cpu"):
    from diffusers import AutoencoderKLFlux2

    candidate = Path(path).expanduser()
    if candidate.is_file():
        if dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError("MOSS components require BF16, FP16 or FP32")
        try:
            vae = AutoencoderKLFlux2.from_single_file(
                str(candidate), torch_dtype=dtype, local_files_only=True
            )
            vae = place_loaded_module(vae, device=device, dtype=dtype).eval()
        except (ValueError, KeyError, TypeError) as primary_exc:
            try:
                vae = AutoencoderKLFlux2()
                state_dict = load_state_dict_from_path(candidate, device="cpu")
                if not (set(vae.state_dict()) & set(state_dict)):
                    raise ValueError(f"MOSS VAE checkpoint matched 0 parameters: {candidate}")
                validate_loaded_state_dict(vae, state_dict, None, component="MOSS VAE", path=candidate)
                info = vae.load_state_dict(state_dict, strict=False, assign=True)
                validate_loaded_state_dict(
                    vae, state_dict, info, component="MOSS VAE", path=candidate,
                    allowed_unexpected_fn=is_quant_aux_key,
                )
                vae = place_loaded_module(vae, device=device, dtype=dtype).eval()
            except Exception as fallback_exc:
                raise ValueError(
                    f"MOSS VAE single-file load failed: primary={primary_exc}; fallback={fallback_exc}"
                ) from fallback_exc
    else:
        vae = _load_component(
            AutoencoderKLFlux2, path, "vae", dtype=dtype, device=device
        )
    if vae.config.latent_channels != 32 or vae.bn.num_features != 128:
        raise ValueError("MOSS requires FLUX.2 VAE with native 32c / packed 128c")
    if tuple(vae.config.patch_size) != (2, 2):
        raise ValueError("MOSS requires FLUX.2 VAE patch_size=(2,2)")
    return vae.requires_grad_(False)
