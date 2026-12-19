"""Frozen Qwen3.5 text tower from the Comfy-Org MOSS W4A8 checkpoint."""

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as functional

from library.runtime.convrot.rht import normalized_hadamard

from .cache_policy import (
    COMFY_GROUP as GROUP, COMFY_PREFIX as PREFIX, COMFY_ROTATION as ROTATION,
    check_comfy_descriptor,
)


def _rotate(values, *, inverse=False):
    matrix = normalized_hadamard(ROTATION, device=values.device, dtype=values.dtype, kind="regular")
    groups = values.reshape(-1, values.shape[-1] // ROTATION, ROTATION)
    return (groups @ (matrix.t() if inverse else matrix)).reshape_as(values)


class ComfyEmbedding(nn.Module):
    def __init__(self, weight, scale):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale)

    def forward(self, indices):
        rows = functional.embedding(indices, self.weight).float()
        return _rotate(rows * functional.embedding(indices, self.scale), inverse=True).bfloat16()


class ComfyW4A8Linear(nn.Module):
    def __init__(self, weight, relative, channel, codebook):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("relative", relative)
        self.register_buffer("channel", channel)
        self.register_buffer("codebook", codebook)

    def _decode(self):
        codes = torch.stack((self.weight & 15, (self.weight >> 4) & 15), dim=-1)
        values = self.codebook[codes.int()].reshape(*self.relative.shape, GROUP)
        values.mul_(self.relative.float().unsqueeze(-1))
        return values.round_().clamp_(-127, 127).to(torch.int8).flatten(1)

    def forward(self, inputs):
        rows = _rotate(inputs).flatten(0, -2)
        scales = (rows.abs().amax(-1, keepdim=True).float() / 127).clamp_min_(1e-30)
        codes = (rows / scales.to(rows.dtype)).round_().clamp_(-128, 127).to(torch.int8)
        weights = self._decode()
        if codes.is_cuda:
            padding = max(32 - codes.shape[0], (-codes.shape[0]) % 16)
            if padding:
                codes = functional.pad(codes, (0, 0, 0, padding))
            products = torch._int_mm(codes, weights.t())[:rows.shape[0]]
        else:
            products = codes.int() @ weights.int().t()
        output = products.float() * (scales * self.channel)
        return output.to(inputs.dtype).reshape(*inputs.shape[:-1], -1)


def _text_model():
    from accelerate import init_empty_weights
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    config = Qwen3_5TextConfig(
        vocab_size=248320, hidden_size=4096, intermediate_size=12288, num_hidden_layers=32,
        num_attention_heads=16, num_key_value_heads=4, head_dim=256, max_position_embeddings=262144,
        use_cache=False, dtype=torch.bfloat16,
        rope_parameters={
            "rope_type": "default", "rope_theta": 10_000_000, "partial_rotary_factor": 0.25,
            "mrope_interleaved": True, "mrope_section": [11, 11, 10],
        },
    )
    with init_empty_weights(include_buffers=False):
        return Qwen3_5TextModel(config)


def _quantized_shapes(name, shape):
    rows, width = shape
    if name == "embed_tokens":
        return {"weight": ("I8", shape), "weight_scale": ("F32", (rows, 1))}
    return {
        "weight": ("I8", (rows, width // 2)),
        "weight_s_rel": ("F8_E4M3", (rows, width // GROUP)),
        "weight_s_channel": ("F32", (rows,)),
        "weight_codebook": ("F32", (16,)),
    }


def _validate_tower(handle, model):
    keys = {key for key in handle.keys() if key.startswith(PREFIX)}
    expected = {}
    replacements = {}
    for name, parameter in model.named_parameters():
        module, _, field = name.rpartition(".")
        shape = tuple(parameter.shape)
        prefix = PREFIX + module + "."
        if field == "weight" and len(shape) == 2 and not module.endswith((".in_proj_a", ".in_proj_b")):
            parts = _quantized_shapes(module, shape)
            replacements[module] = tuple(parts)
            expected.update({prefix + part: layout for part, layout in parts.items()})
            expected[prefix + "comfy_quant"] = None
        else:
            dtype = "F32" if name.endswith((".A_log", ".linear_attn.norm.weight")) else "BF16"
            expected[PREFIX + name] = (dtype, shape)
    if keys != expected.keys():
        raise ValueError(f"MOSS W4A8 text tower key mismatch: {sorted(keys ^ expected.keys())[:5]}")
    for key, layout in expected.items():
        if layout is None:
            check_comfy_descriptor(handle, key)
            continue
        tensor = handle.get_slice(key)
        if (tensor.get_dtype(), tuple(tensor.get_shape())) != layout:
            raise ValueError(f"Invalid MOSS W4A8 tensor {key}, expected {layout}")
    return replacements


def load_comfy_w4a8(path, device):
    model = _text_model()
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        replacements = _validate_tower(handle, model)
        for name, parts in replacements.items():
            layer = ComfyEmbedding if name == "embed_tokens" else ComfyW4A8Linear
            tensors = [handle.get_tensor(PREFIX + name + "." + part).to(device) for part in parts]
            model.set_submodule(name, layer(*tensors))
        for name, _parameter in list(model.named_parameters()):
            module, _, field = name.rpartition(".")
            tensor = handle.get_tensor(PREFIX + name).to(device)
            setattr(model.get_submodule(module), field, nn.Parameter(tensor, requires_grad=False))
    return model.to(device=device).eval().requires_grad_(False)
