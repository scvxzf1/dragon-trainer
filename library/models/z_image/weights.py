"""Official Diffusers and ComfyUI single-file loading for Z-Image."""

from __future__ import annotations

import logging
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Iterable

import torch

from library.models.component_loader_utils import (
    hf_pretrained_load_kwargs,
    is_quant_aux_key,
    load_state_dict_from_path,
    place_loaded_module,
    read_hf_quantization_config,
    resolve_weight_files_in_dir,
    validate_loaded_state_dict,
)
from library.models.latent_space import Z_IMAGE_F8C16_P2
from library.runtime import device_backend

logger = logging.getLogger(__name__)


CONFIG_ROOT = Path(__file__).with_name("configs")
_SAFETENSOR_SUFFIX = ".safetensors"
Z_IMAGE_TEXT_WIDTH = 2560


class ZImageCheckpointError(ValueError):
    """Raised when a Z-Image component or its precision is unsupported."""


def _check_hip_precision(
    device: torch.device | str | int | None, dtype: torch.dtype
) -> torch.device | str | int | None:
    """Return the device used for both the HIP capability check and placement."""
    if not device_backend.is_rocm_backend():
        return device
    if str(dtype).startswith("torch.float8_"):
        raise ZImageCheckpointError("Z-Image FP8 is unsupported on HIP/DTK")
    if device is None:
        return None
    target = torch.device(device)
    # PyTorch exposes HIP through the CUDA namespace. Preserve an explicit ordinal.
    if target.type == "hip":
        target = torch.device("cuda", target.index)
    if target.type != "cuda" or dtype != torch.bfloat16:
        return target
    # The HIP BF16 probe inspects the current device, including on multi-GPU hosts.
    scope = nullcontext()
    if target.index is not None and torch.cuda.is_available():
        scope = torch.cuda.device(target)
    with scope:
        if not device_backend.device_supports_native_bf16(target):
            raise ZImageCheckpointError(f"Z-Image requires native BF16 on HIP/DTK device {target}")
    return target


def _check_hip_weight(key: str, dtype: str) -> None:
    if (
        dtype.startswith(("F8_", "torch.float8_"))
        or "quant_state.bitsandbytes" in key
        or key.endswith(".SCB")
    ):
        raise ZImageCheckpointError(
            f"Z-Image BNB/NF4 and FP8 weights are unsupported on HIP/DTK: {key} ({dtype})"
        )


def _require_config_value(model, key: str, expected, *, component: str) -> None:
    actual = getattr(getattr(model, "config", None), key, None)
    matches = (
        abs(float(actual) - expected) <= 1e-7
        if isinstance(expected, float) and actual is not None
        else actual == expected
    )
    if not matches:
        raise ZImageCheckpointError(
            f"Z-Image {component} config mismatch: {key}={actual!r}, "
            f"expected {expected!r}"
        )


def validate_z_image_component_config(model, component: str) -> None:
    """Validate only the cross-component geometry required by training."""
    if component == "text_encoder":
        cfg = getattr(model, "config", None)
        actual = getattr(cfg, "hidden_size", None)
        if actual is None and getattr(cfg, "text_config", None) is not None:
            actual = getattr(cfg.text_config, "hidden_size", None)
        if actual != Z_IMAGE_TEXT_WIDTH:
            raise ZImageCheckpointError(
                f"Z-Image {component} config mismatch: hidden_size={actual!r}, "
                f"expected {Z_IMAGE_TEXT_WIDTH!r}"
            )
        return
    if component == "vae":
        _require_config_value(
            model,
            "latent_channels",
            Z_IMAGE_F8C16_P2.latent_channels,
            component=component,
        )
        _require_config_value(
            model,
            "shift_factor",
            float(Z_IMAGE_F8C16_P2.shift_factor),
            component=component,
        )
        _require_config_value(
            model,
            "scaling_factor",
            float(Z_IMAGE_F8C16_P2.scaling_factor),
            component=component,
        )
        return
    if component == "transformer":
        _require_config_value(
            model,
            "in_channels",
            Z_IMAGE_F8C16_P2.latent_channels,
            component=component,
        )
        _require_config_value(
            model, "cap_feat_dim", Z_IMAGE_TEXT_WIDTH, component=component
        )
        return
    raise ValueError(f"Unknown Z-Image component: {component}")


def _component_location(path: str, component: str) -> tuple[str, str | None]:
    root = Path(path).expanduser()
    if (root / component / "config.json").is_file():
        return str(root), component
    return str(root), None


def _check_hip_hf_weights(path: str, component: str, quantization: dict) -> None:
    method = str(quantization.get("quant_method", "")).strip().lower()
    bnb_flags = ("load_in_4bit", "load_in_8bit", "_load_in_4bit", "_load_in_8bit", "bnb_4bit_quant_type")
    if (
        method.startswith(("bitsandbytes", "bnb", "nf4"))
        or "fp8" in method
        or "float8" in method
        or any(quantization.get(key) for key in bnb_flags)
    ):
        raise ZImageCheckpointError(
            f"Z-Image {component} BNB/NF4 and FP8 are unsupported on HIP/DTK"
        )
    # A local checkpoint can contain FP8 tensors without a quantization_config.
    for shard in resolve_weight_files_in_dir(path, component=component):
        _safetensor_keys(shard)


def _from_pretrained(
    model_cls, path: str, component: str, dtype: torch.dtype, *, device=None, fallback_cls=None
):
    root, subfolder = _component_location(path, component)
    hip = device_backend.is_rocm_backend()
    quantization = read_hf_quantization_config(path, component=component, strict=hip)
    if hip:
        _check_hip_hf_weights(path, component, quantization or {})
    kwargs = hf_pretrained_load_kwargs(
        path,
        dtype=dtype,
        device=device if quantization else None,
        component=component,
        dtype_kwarg="torch_dtype",
        low_cpu_mem_usage=True,
    )
    if subfolder is not None:
        kwargs["subfolder"] = subfolder
    try:
        return model_cls.from_pretrained(root, **kwargs)
    except (ValueError, KeyError) as exc:
        if fallback_cls is None or _is_fatal_load_error(exc):
            raise
        logger.warning(
            "Z-Image %s %s load failed for %s; falling back to %s: %s",
            component, model_cls.__name__, root, fallback_cls.__name__, exc,
        )
        return fallback_cls.from_pretrained(root, **kwargs)


def _single_file(path: str) -> Path | None:
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return candidate
    return None


def _safetensor_keys(path: Path) -> set[str]:
    if path.suffix.lower() != _SAFETENSOR_SUFFIX:
        hip = device_backend.is_rocm_backend()
        state = load_state_dict_from_path(path, device="meta" if hip else "cpu")
        if hip:
            for key, value in state.items():
                _check_hip_weight(key, str(getattr(value, "dtype", None)))
        return set(state)
    from safetensors import safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            if device_backend.is_rocm_backend():
                for key in keys:
                    _check_hip_weight(key, handle.get_slice(key).get_dtype())
            return keys
    except ZImageCheckpointError:
        raise
    except Exception as exc:
        raise ZImageCheckpointError(
            f"Cannot read Z-Image safetensors header: {path}: {exc}"
        ) from exc


def _count_indexed_blocks(keys: Iterable[str], prefix: str) -> int:
    indices: set[int] = set()
    for key in keys:
        if not key.startswith(prefix):
            continue
        value = key[len(prefix) :].split(".", 1)[0]
        if value.isdigit():
            indices.add(int(value))
    return len(indices)


def validate_z_image_single_file(path: str, component: str) -> None:
    """Validate architecture markers without materializing checkpoint tensors."""
    candidate = _single_file(path)
    if candidate is None:
        raise ZImageCheckpointError(
            f"Z-Image {component} single-file checkpoint must be a .safetensors file"
        )
    keys = _safetensor_keys(candidate)
    if component == "transformer":
        required = {
            "cap_embedder.1.weight",
            "noise_refiner.0.attention.qkv.weight",
            "context_refiner.0.attention.qkv.weight",
            "layers.0.attention.qkv.weight",
        }
        layer_count = _count_indexed_blocks(keys, "layers.")
        has_final_layer = bool(
            {
                "final_layer.linear.weight",
                "all_final_layer.2-1.linear.weight",
            }
            & keys
        )
        if not required <= keys or not has_final_layer or layer_count != 30:
            raise ZImageCheckpointError(
                "Z-Image transformer checkpoint must use the official 30-layer "
                "Diffusers/ComfyUI architecture"
            )
        return
    if component == "text_encoder":
        required = {
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.35.self_attn.q_proj.weight",
            "model.norm.weight",
        }
        layer_count = _count_indexed_blocks(keys, "model.layers.")
        if not required <= keys or layer_count != 36:
            raise ZImageCheckpointError(
                "Z-Image text encoder checkpoint must be the official Qwen3-4B model"
            )
        return
    if component == "vae":
        required = {
            "encoder.conv_in.weight",
            "encoder.mid.attn_1.q.weight",
            "decoder.mid.attn_1.q.weight",
            "decoder.conv_out.weight",
        }
        if not required <= keys:
            raise ZImageCheckpointError(
                "Z-Image VAE checkpoint must use the official Flux Autoencoder layout"
            )
        return
    raise ValueError(f"Unknown Z-Image component: {component}")


def _is_fatal_load_error(exc: BaseException) -> bool:
    fatal_types = (ZImageCheckpointError, MemoryError, getattr(torch, "OutOfMemoryError", MemoryError))
    # A model loader may wrap an accelerator error in a generic config error.
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, fatal_types):
            return True
        if isinstance(exc, (RuntimeError, ValueError)) and re.search(
            r"cuda|\b(?:hip|rocm|dtk|rocblas|miopen)", str(exc), re.IGNORECASE
        ):
            return True
        exc = exc.__cause__
    return False


def _from_single_file(model_cls, path: Path, component: str, dtype: torch.dtype):
    validate_z_image_single_file(str(path), component)
    try:
        return model_cls.from_single_file(
            str(path),
            config=str(CONFIG_ROOT),
            subfolder=component,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
    except Exception as primary_exc:
        if _is_fatal_load_error(primary_exc):
            raise
        logger.warning(
            "Z-Image %s primary single-file load failed for %s; falling back to state_dict load: %s",
            component,
            path,
            primary_exc,
        )
        try:
            config = model_cls.load_config(str(CONFIG_ROOT / component))
            model = model_cls.from_config(config)
            state_dict = load_state_dict_from_path(path, device="cpu")
            if not (set(model.state_dict()) & set(state_dict)):
                raise ZImageCheckpointError(f"Z-Image {component} checkpoint matched 0 parameters: {path}")
            validate_loaded_state_dict(model, state_dict, None, component=f"Z-Image {component}", path=path)
            info = model.load_state_dict(state_dict, strict=False, assign=True)
            validate_loaded_state_dict(
                model, state_dict, info, component=f"Z-Image {component}", path=path,
                allowed_missing_fn=lambda key: key.endswith((
                    "rotary_emb.inv_freq", "original_inv_freq", "rope", "rope.bands",
                )),
                allowed_unexpected_fn=is_quant_aux_key,
            )
            return model.to(dtype=dtype)
        except Exception as fallback_exc:
            if _is_fatal_load_error(fallback_exc):
                raise
            raise ZImageCheckpointError(
                f"Z-Image {component} single-file load failed: primary={primary_exc}; fallback={fallback_exc}"
            ) from fallback_exc


def load_z_image_text_encoder(path: str, *, dtype: torch.dtype, device="cpu"):
    device = _check_hip_precision(device, dtype)
    from transformers import AutoModel, Qwen3Config, Qwen3Model

    checkpoint = _single_file(path)
    if checkpoint is None:
        model = _from_pretrained(
            Qwen3Model, path, "text_encoder", dtype, device=device, fallback_cls=AutoModel
        )
    else:
        validate_z_image_single_file(str(checkpoint), "text_encoder")
        state_dict = load_state_dict_from_path(checkpoint, device="cpu")
        config = Qwen3Config.from_pretrained(
            str(CONFIG_ROOT / "text_encoder"), local_files_only=True
        )
        try:
            model = Qwen3Model.from_pretrained(
                None,
                config=config,
                state_dict=state_dict,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
        except Exception as primary_exc:
            if _is_fatal_load_error(primary_exc):
                raise
            logger.warning(
                "Z-Image text_encoder primary load failed for %s; falling back to state_dict load: %s",
                checkpoint,
                primary_exc,
            )
            try:
                model = Qwen3Model(config)
                if not (set(model.state_dict()) & set(state_dict)):
                    raise ZImageCheckpointError(f"Z-Image text_encoder matched 0 parameters: {checkpoint}")
                validate_loaded_state_dict(model, state_dict, None, component="Z-Image text encoder", path=checkpoint)
                info = model.load_state_dict(state_dict, strict=False, assign=True)
                validate_loaded_state_dict(
                    model, state_dict, info, component="Z-Image text encoder", path=checkpoint,
                    allowed_missing_fn=lambda key: key.endswith((
                        "rotary_emb.inv_freq", "original_inv_freq", "rope",
                    )),
                    allowed_unexpected_fn=is_quant_aux_key,
                )
                model = model.to(dtype=dtype)
            except Exception as fallback_exc:
                if _is_fatal_load_error(fallback_exc):
                    raise
                raise ZImageCheckpointError(
                    f"Z-Image text encoder load failed: primary={primary_exc}; fallback={fallback_exc}"
                ) from fallback_exc
    validate_z_image_component_config(model, "text_encoder")
    model.config.use_cache = False
    return place_loaded_module(model, device=device, dtype=None).eval().requires_grad_(False)


def load_z_image_vae(path: str, *, dtype: torch.dtype, device="cpu"):
    device = _check_hip_precision(device, dtype)
    from diffusers import AutoencoderKL

    checkpoint = _single_file(path)
    model = (
        _from_single_file(AutoencoderKL, checkpoint, "vae", dtype)
        if checkpoint is not None
        else _from_pretrained(AutoencoderKL, path, "vae", dtype, device=device)
    )
    validate_z_image_component_config(model, "vae")
    return place_loaded_module(model, device=device, dtype=None).eval().requires_grad_(False)


def load_z_image_transformer(path: str, *, dtype: torch.dtype, device="cpu"):
    device = _check_hip_precision(device, dtype)
    from diffusers import ZImageTransformer2DModel

    from library.quantization.format import inspect_mixed_nf4

    skip_st_probe = Path(path).expanduser().suffix.lower() in {".pt", ".pth", ".bin", ".ckpt"}
    if not skip_st_probe and inspect_mixed_nf4(path, family="z_image") is not None:
        # Block swap stages weights on CPU first. Reject before importing bitsandbytes.
        if device_backend.is_rocm_backend():
            raise ZImageCheckpointError("Z-Image mixed NF4 (bitsandbytes) is unsupported on HIP/DTK")
        if dtype != torch.bfloat16:
            raise ValueError("Mixed NF4 requires BF16 compute")
        from library.quantization.mixed_nf4 import load_mixed_nf4_into

        config = ZImageTransformer2DModel.load_config(str(CONFIG_ROOT / "transformer"))
        with torch.device("meta"):
            model = ZImageTransformer2DModel.from_config(config)
        load_mixed_nf4_into(model, path, family="z_image", dtype=dtype, device=device)
        # The official rope embedder computes CPU frequencies lazily, outside meta.
        validate_z_image_component_config(model, "transformer")
        return model

    from library.quantization.qtip_format import inspect_qtip_checkpoint

    if not skip_st_probe and inspect_qtip_checkpoint(path, family="z_image") is not None:
        from library.quantization.qtip_checkpoint import load_qtip_into

        if dtype != torch.bfloat16:
            raise ValueError("QTIP 1MAD checkpoint requires BF16 compute")
        config = ZImageTransformer2DModel.load_config(str(CONFIG_ROOT / "transformer"))
        with torch.device("meta"):
            model = ZImageTransformer2DModel.from_config(config)
        load_qtip_into(model, path, family="z_image", dtype=dtype, device=device)
        validate_z_image_component_config(model, "transformer")
        return model

    checkpoint = _single_file(path)
    model = (
        _from_single_file(ZImageTransformer2DModel, checkpoint, "transformer", dtype)
        if checkpoint is not None
        else _from_pretrained(ZImageTransformer2DModel, path, "transformer", dtype, device=device)
    )
    validate_z_image_component_config(model, "transformer")
    return place_loaded_module(model, device=device, dtype=None)


def resolve_z_image_tokenizer_path(path: str) -> str:
    """Resolve an official pipeline root, component dir, or sibling tokenizer."""
    candidate = Path(path).expanduser()
    if candidate.is_file():
        candidate = candidate.parent
    if (candidate / "tokenizer" / "tokenizer_config.json").is_file():
        return str(candidate / "tokenizer")
    if (candidate / "tokenizer_config.json").is_file():
        return str(candidate)
    for sibling_name in ("tokenizer", "qwen25_tokenizer"):
        sibling = candidate.parent / sibling_name
        if (sibling / "tokenizer_config.json").is_file():
            return str(sibling)
    for ancestor in (candidate, *candidate.parents):
        if ancestor.name != "models":
            continue
        comfy_tokenizer = (
            ancestor.parent / "comfy" / "text_encoders" / "qwen25_tokenizer"
        )
        if (comfy_tokenizer / "tokenizer_config.json").is_file():
            return str(comfy_tokenizer)
    return str(candidate)
