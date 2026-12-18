"""Strict loading of the three Qwen Image 2.1 ComfyUI components."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from library.models.component_loader_utils import (
    hf_pretrained_load_kwargs,
    load_state_dict_from_path,
    place_loaded_module,
    resolve_hf_component_dir,
    is_quant_aux_key,
    validate_loaded_state_dict,
)

logger = logging.getLogger(__name__)


class QwenImage21CheckpointError(ValueError):
    pass


def _single_file(path: str, component: str) -> Path:
    file = Path(path).expanduser()
    if not file.is_file():
        raise QwenImage21CheckpointError(
            f"Qwen Image 2.1 {component} requires a local checkpoint file or HF directory: {path}"
        )
    return file


def _text_config():
    from transformers import Qwen3VLConfig

    return Qwen3VLConfig(
        text_config={
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 151936,
            "max_position_embeddings": 262144,
            "rope_theta": 5000000,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default"},
        },
        vision_config={
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "depth": 27,
            "num_heads": 16,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "out_hidden_size": 4096,
            "deepstack_visual_indexes": [8, 16, 24],
        },
        tie_word_embeddings=False,
        image_token_id=151655,
        vision_start_token_id=151652,
        vision_end_token_id=151653,
    )


_RESIDUAL = {"0": "norm1", "2": "conv1", "3": "norm2", "6": "conv2"}


def _vae_key(key: str) -> str:
    head, dot, suffix = key.rpartition(".")
    if not dot:
        return key
    if head in {"conv1", "conv2"}:
        return {"conv1": "quant_conv", "conv2": "post_quant_conv"}[head] + dot + suffix
    for side in ("encoder", "decoder"):
        simple = {"conv1": "conv_in", "head.0": "norm_out", "head.2": "conv_out"}
        for source, target in simple.items():
            if head == f"{side}.{source}":
                return f"{side}.{target}.{suffix}"
        middle = re.fullmatch(rf"{side}\.middle\.(\d+)\.(.+)", head)
        if middle:
            index, tail = middle.groups()
            if index == "1":
                return f"{side}.mid_block.attentions.0.{tail}.{suffix}"
            residual = re.fullmatch(r"residual\.(\d+)", tail)
            if residual and residual.group(1) in _RESIDUAL:
                return f"{side}.mid_block.resnets.{int(index) // 2}.{_RESIDUAL[residual.group(1)]}.{suffix}"
        group = "downsamples" if side == "encoder" else "upsamples"
        block = re.fullmatch(rf"{side}\.{group}\.(\d+)\.{group}\.(\d+)\.(.+)", head)
        if not block:
            continue
        level, item, tail = block.groups()
        if side == "encoder":
            base = f"encoder.down_blocks.{level}"
            if tail.startswith("residual."):
                field = _RESIDUAL[tail.split(".")[1]]
                return f"{base}.resnets.{item}.{field}.{suffix}"
            if tail == "shortcut":
                return f"{base}.resnets.{item}.conv_shortcut.{suffix}"
            return f"{base}.downsampler.{tail}.{suffix}"
        base = f"decoder.up_blocks.{level}"
        if tail.startswith("residual."):
            field = _RESIDUAL[tail.split(".")[1]]
            return f"{base}.resnets.{item}.{field}.{suffix}"
        if tail == "shortcut":
            return f"{base}.resnets.{item}.conv_shortcut.{suffix}"
        return f"{base}.upsampler.{tail}.{suffix}"
    return key


def _text_key(key: str) -> str:
    if key.startswith("model.") and not key.startswith("model.visual."):
        return "model.language_model." + key[len("model.") :]
    return key


def _vae_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    return shape[:2] + shape[3:] if len(shape) == 5 and shape[2] == 1 else shape


def _validate_header(path: Path, model, key_map, *, component: str, shape_map=None) -> None:
    expected = model.state_dict()
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        actual: dict[str, tuple[int, ...]] = {}
        for source in handle.keys():
            target = key_map(source)
            if target in actual:
                raise QwenImage21CheckpointError(f"Duplicate mapped {component} key: {target}")
            shape = tuple(handle.get_slice(source).get_shape())
            actual[target] = shape_map(shape) if shape_map is not None else shape
    def _derived(key: str) -> bool:
        return key.endswith((".original_inv_freq", ".freqs", ".inv_freq"))

    actual = {key: shape for key, shape in actual.items() if not is_quant_aux_key(key) and not _derived(key)}
    expected = {key: value for key, value in expected.items() if not is_quant_aux_key(key) and not _derived(key)}
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))[:5]
        extra = sorted(set(actual) - set(expected))[:5]
        raise QwenImage21CheckpointError(
            f"Qwen Image 2.1 {component} checkpoint keys mismatch: missing={missing}, extra={extra}"
        )
    mismatch = [key for key, shape in actual.items() if shape != tuple(expected[key].shape)]
    if mismatch:
        raise QwenImage21CheckpointError(f"Qwen Image 2.1 {component} shape mismatch: {mismatch[:5]}")


def _materialize_qwen_derived_tensors(model) -> None:
    """Rebuild non-checkpoint frequencies left meta by low-memory construction."""
    from diffusers.models.transformers.transformer_qwenimage21 import (
        QwenImage21Rope,
        QwenImage21TemporalTimesteps,
    )
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    for module in model.modules():
        inv_freq = getattr(module, "inv_freq", None)
        original_inv_freq = getattr(module, "original_inv_freq", None)
        if isinstance(inv_freq, torch.Tensor) and inv_freq.is_meta:
            compute_axial = getattr(module, "compute_axial_rope_parameters", None)
            if callable(compute_axial):
                inv_freq, attention_scaling = compute_axial(module.config, device="cpu")
            else:
                rope_type = getattr(module, "rope_type", "default")
                if rope_type == "default":
                    initialize_rope = module.compute_default_rope_parameters
                else:
                    initialize_rope = ROPE_INIT_FUNCTIONS[rope_type]
                inv_freq, attention_scaling = initialize_rope(module.config, device="cpu")
            module.inv_freq = inv_freq
            module.attention_scaling = attention_scaling
            original_inv_freq = getattr(module, "original_inv_freq", None)
        if (
            isinstance(original_inv_freq, torch.Tensor)
            and original_inv_freq.is_meta
            and isinstance(inv_freq, torch.Tensor)
            and not inv_freq.is_meta
        ):
            module.original_inv_freq = inv_freq.clone()

        freqs = getattr(module, "freqs", None)
        if isinstance(module, QwenImage21TemporalTimesteps) and freqs.is_meta:
            type(module).__init__(
                module,
                timestep_dim=module.timestep_dim,
                time_factor=module.time_factor,
            )
        elif isinstance(module, QwenImage21Rope) and any(freq.is_meta for freq in freqs):
            type(module).__init__(module, theta=module.theta, axes_dim=module.axes_dim)


def _load_mapped(path: str, model, key_map, *, component: str, device, shape_map=None):
    file = _single_file(path, component)
    if file.suffix.lower() == ".safetensors":
        _validate_header(file, model, key_map, component=component, shape_map=shape_map)
    raw = load_state_dict_from_path(file, device="cpu")
    state = {
        key_map(key): value.squeeze(2) if shape_map is not None and value.ndim == 5 else value
        for key, value in raw.items()
    }
    if not (set(model.state_dict()) & set(state)):
        raise QwenImage21CheckpointError(f"Qwen Image 2.1 {component} matched 0 parameters: {file}")
    validate_loaded_state_dict(model, state, None, component=f"Qwen Image 2.1 {component}", path=file)
    info = model.load_state_dict(state, strict=False, assign=True)
    validate_loaded_state_dict(
        model, state, info, component=f"Qwen Image 2.1 {component}", path=file,
        allowed_missing_fn=lambda key: key.endswith((
            ".original_inv_freq", ".freqs", ".inv_freq",
        )),
        allowed_unexpected_fn=is_quant_aux_key,
    )
    _materialize_qwen_derived_tensors(model)
    return model.to(device)


def load_qwen_image_2_1_text_encoder(path: str, *, dtype: torch.dtype, device="cpu"):
    from transformers import AutoModel, Qwen3VLForConditionalGeneration

    component_dir = resolve_hf_component_dir(path, "text_encoder")
    if component_dir is not None:
        load_kwargs = hf_pretrained_load_kwargs(
            component_dir,
            dtype=dtype,
            device=device,
            component="text_encoder",
            dtype_kwarg="torch_dtype",
            low_cpu_mem_usage=True,
        )
        try:
            model = Qwen3VLForConditionalGeneration.from_pretrained(str(component_dir), **load_kwargs)
        except (ValueError, KeyError):
            model = AutoModel.from_pretrained(str(component_dir), **load_kwargs)
        model.config.use_cache = False
        return place_loaded_module(model, device=device, dtype=dtype).eval().requires_grad_(False)

    with torch.device("meta"):
        model = Qwen3VLForConditionalGeneration(_text_config())
    model = _load_mapped(path, model, _text_key, component="text encoder", device=device)
    model.config.use_cache = False
    return place_loaded_module(model, device=None, dtype=dtype).eval().requires_grad_(False)


def load_qwen_image_2_1_vae(path: str, *, dtype: torch.dtype, device="cpu"):
    from diffusers import AutoencoderKLQwenImage21

    component_dir = resolve_hf_component_dir(path, "vae")
    if component_dir is not None:
        load_kwargs = hf_pretrained_load_kwargs(
            component_dir,
            dtype=dtype,
            device=device,
            component="vae",
            dtype_kwarg="torch_dtype",
            low_cpu_mem_usage=True,
        )
        model = AutoencoderKLQwenImage21.from_pretrained(str(component_dir), **load_kwargs)
        return place_loaded_module(model, device=device, dtype=dtype).eval().requires_grad_(False)

    with torch.device("meta"):
        model = AutoencoderKLQwenImage21()
    model = _load_mapped(path, model, _vae_key, component="VAE", device=device, shape_map=_vae_shape)
    return place_loaded_module(model, device=None, dtype=dtype).eval().requires_grad_(False)


def load_qwen_image_2_1_transformer(path: str, *, dtype: torch.dtype, device="cpu"):
    from diffusers import QwenImage21Transformer2DModel
    from diffusers.loaders.single_file_utils import convert_qwen_image21_transformer_checkpoint_to_diffusers

    component_dir = resolve_hf_component_dir(path, "transformer")
    if component_dir is not None:
        load_kwargs = hf_pretrained_load_kwargs(
            component_dir,
            dtype=dtype,
            device=device,
            component="transformer",
            dtype_kwarg="torch_dtype",
            low_cpu_mem_usage=True,
        )
        model = QwenImage21Transformer2DModel.from_pretrained(str(component_dir), **load_kwargs)
        _materialize_qwen_derived_tensors(model)
        return place_loaded_module(model, device=device, dtype=dtype)

    file = _single_file(path, "transformer")
    is_st_file = file.suffix.lower() not in {".pt", ".pth", ".bin", ".ckpt"}
    with torch.device("meta"):
        model = QwenImage21Transformer2DModel()
    from library.quantization.format import inspect_mixed_nf4

    if is_st_file and inspect_mixed_nf4(file, family="qwen_image_2_1") is not None:
        from library.quantization.mixed_nf4 import load_mixed_nf4_into

        load_mixed_nf4_into(model, file, family="qwen_image_2_1", dtype=dtype, device=device)
        _materialize_qwen_derived_tensors(model)
        # Mixed loading installs packed and retained tensors directly on the
        # requested device.  Derived RoPE/timestep buffers are rebuilt on CPU;
        # move those buffers as well before exposing the model to forward.
        return model.to(device=device)

    from library.quantization.qtip_format import inspect_qtip_checkpoint

    if is_st_file and inspect_qtip_checkpoint(file, family="qwen_image_2_1") is not None:
        from library.quantization.qtip_checkpoint import load_qtip_into

        if dtype != torch.bfloat16:
            raise ValueError("QTIP 1MAD checkpoint requires BF16 compute")
        load_qtip_into(model, file, family="qwen_image_2_1", dtype=dtype, device=device)
        _materialize_qwen_derived_tensors(model)
        return model.to(device=device, dtype=dtype)

    raw_sd = load_state_dict_from_path(file, device="cpu")
    keys = set(raw_sd)
    model_state = model.state_dict()
    expected = set(model_state)
    packed = {f"transformer_blocks.{i}.img_mlp.gate_up.weight" for i in range(32)}
    if packed <= keys:
        state = convert_qwen_image21_transformer_checkpoint_to_diffusers(raw_sd)
    else:
        state = {
            (k[len("model.diffusion_model."):] if k.startswith("model.diffusion_model.") else k): v
            for k, v in raw_sd.items()
        }
    if not (expected & set(state)):
        raise QwenImage21CheckpointError(f"Qwen Image 2.1 transformer matched 0 parameters: {file}")
    validate_loaded_state_dict(model, state, None, component="Qwen Image 2.1 transformer", path=file)
    info = model.load_state_dict(state, strict=False, assign=True)
    validate_loaded_state_dict(
        model, state, info, component="Qwen Image 2.1 transformer", path=file,
        allowed_missing_fn=lambda key: key.endswith((
            ".original_inv_freq", ".freqs", ".inv_freq",
        )),
        allowed_unexpected_fn=is_quant_aux_key,
    )
    _materialize_qwen_derived_tensors(model)
    return place_loaded_module(model, device=device, dtype=dtype)
