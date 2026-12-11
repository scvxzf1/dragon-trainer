"""Apply the shared AQLoRA v2 retention plan with a frozen QTIP payload."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from .hybrid_scorer import HybridQuantPlan, HybridWeightSource, plan_hybrid_quantization
from .policy import static_scope_candidates
from .qtip_trellis import QtipConfig, QtipTrellisTensor, quantize_qtip_trellis
from .qtip_triton import QtipTritonLinear, _check_config


_FAMILY = "krea2_raw"
_SCOPE = "main-blocks"
_KEEP_RATIO = 0.103
_ALPHA_ATTN = 2.0


@dataclass(frozen=True)
class QtipAqloraSummary:
    """Bytes count weights only, over the replaced layers (not retained layers or bias)."""

    family: str
    scope: str
    keep_bf16_ratio: float
    alpha_attn: float
    kept_bf16_modules: tuple[str, ...]
    quantized_modules: tuple[str, ...]
    original_bytes: int
    packed_bytes: int
    qtip_config: QtipConfig


def plan_qtip_aqlora_layers(
    model: nn.Module,
    *,
    family: str = _FAMILY,
    scope: str = _SCOPE,
    keep_bf16_ratio: float = _KEEP_RATIO,
    alpha_attn: float = _ALPHA_ATTN,
    quant_format: str = "nf4",
    min_weight_elements: int = 0,
) -> HybridQuantPlan:
    """Rank original CPU Linear weights by the shared relative-L2, parameter-budget scorer."""
    if type(min_weight_elements) is not int or min_weight_elements < 0:
        raise ValueError("min_weight_elements must be a nonnegative integer")
    weights = {
        name: module.weight.detach() for name, module in model.named_modules()
        if name and type(module) is nn.Linear
    }
    shapes = {name: tuple(weight.shape) for name, weight in weights.items()}
    source = HybridWeightSource(
        shapes, weights.__getitem__, frozenset(name for name, weight in weights.items() if weight.dtype == torch.bfloat16),
    )
    candidates = tuple(
        name for name in static_scope_candidates(shapes, family, scope)
        if weights[name].numel() >= min_weight_elements
    )
    return plan_hybrid_quantization(
        source, family=family, scope=scope, quant_format=quant_format, budget_mode="param_ratio",
        keep_bf16_ratio=keep_bf16_ratio, alpha_attn=alpha_attn, candidate_modules=candidates,
    )


def _snapshot_to_cpu(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Stage tensors on the same device; fence an actual CUDA readback before CPU access."""
    device = tensors[0].device
    if device.type == "cpu":
        return tuple(tensor.detach() for tensor in tensors)
    host = tuple(
        torch.empty_like(tensor, device="cpu", pin_memory=True).copy_(tensor.detach(), non_blocking=True)
        for tensor in tensors
    )
    torch.cuda.current_stream(device).synchronize()
    return host


def _tensor_sha256(tensor: torch.Tensor) -> str:
    (host,) = _snapshot_to_cpu(tensor)
    data = host.contiguous().reshape(-1).view(torch.uint8)
    digest = hashlib.sha256(f"{host.dtype}:{tuple(host.shape)}:".encode())
    digest.update(memoryview(data.numpy()))
    return digest.hexdigest()


def _cache_path(cache_dir: Path, name: str, weight: torch.Tensor, config: QtipConfig) -> Path:
    identity = ("qtip-trellis-v1", name, _tensor_sha256(weight), asdict(config))
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return cache_dir / f"{key}.safetensors"


def _move_qweight(qweight: QtipTrellisTensor, device: torch.device) -> QtipTrellisTensor:
    if device.type == "cpu":
        codes, scales = _snapshot_to_cpu(qweight.packed_codes, qweight.scales)
    else:
        codes, scales = qweight.packed_codes.to(device), qweight.scales.to(device)
    return QtipTrellisTensor(qweight.shape, codes, scales, qweight.config)


def _encode_qweight(weight: torch.Tensor, config: QtipConfig, quant_device) -> QtipTrellisTensor:
    device = torch.device(quant_device) if quant_device is not None else weight.device
    source = _snapshot_to_cpu(weight)[0] if device.type == "cpu" else weight.to(device)
    return quantize_qtip_trellis(source, config)


def _cached_qweight(
    weight: torch.Tensor, config: QtipConfig, *, name: str, cache_dir: Path | None, quant_device,
    target_device: torch.device,
) -> QtipTrellisTensor:
    if cache_dir is None:
        return _move_qweight(_encode_qweight(weight, config, quant_device), target_device)

    from safetensors.torch import load_file, save_file

    path = _cache_path(cache_dir, name, weight, config)
    if path.is_file():
        payload = load_file(path)
        if set(payload) != {"packed_codes", "scales"}:
            raise ValueError(f"Invalid QTIP cache payload: {path}")
        qweight = QtipTrellisTensor(tuple(weight.shape), payload["packed_codes"], payload["scales"], config)
        return _move_qweight(qweight, target_device)

    qweight = _encode_qweight(weight, config, quant_device)
    host = _move_qweight(qweight, torch.device("cpu"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".qtip-") as staging:
        staged_path = Path(staging) / path.name
        save_file({"packed_codes": host.packed_codes, "scales": host.scales}, staged_path)
        staged_path.replace(path)
    return host if target_device.type == "cpu" else _move_qweight(qweight, target_device)


def _frozen_linear(model: nn.Module, name: str) -> nn.Linear:
    module = model.get_submodule(name)
    if not name or type(module) is not nn.Linear or "forward" in module.__dict__:
        raise ValueError(f"Expected an ordinary unpatched Linear: {name}")
    if module.weight.requires_grad or (module.bias is not None and module.bias.requires_grad):
        raise ValueError(f"QTIP replacement requires frozen Linear parameters: {name}")
    return module


@torch.no_grad()
def apply_qtip_aqlora_to_model(
    model: nn.Module,
    *,
    kept_bf16_modules: Sequence[str],
    quantized_modules: Sequence[str],
    qtip_config: QtipConfig | None = None,
    cache_dir: str | Path | None = None,
    quant_device: str | torch.device | None = None,
    target_device: str | torch.device | None = None,
    family: str = _FAMILY,
    scope: str = _SCOPE,
    keep_bf16_ratio: float = _KEEP_RATIO,
    alpha_attn: float = _ALPHA_ATTN,
) -> QtipAqloraSummary:
    """Mount on a frozen base before LoRA; retained modules are left untouched."""
    config = qtip_config if qtip_config is not None else QtipConfig(L=10)
    _check_config(config)
    kept, quantized = tuple(kept_bf16_modules), tuple(quantized_modules)
    if set(kept).intersection(quantized) or len(set(quantized)) != len(quantized):
        raise ValueError("QTIP quantized modules must be unique and disjoint from kept BF16 modules")
    for name in quantized:
        _frozen_linear(model, name)

    directory = Path(cache_dir).expanduser() if cache_dir is not None else None
    original_bytes = packed_bytes = 0
    for name in quantized:
        module = model.get_submodule(name)
        weight = module.weight.detach()
        destination = torch.device(target_device) if target_device is not None else weight.device
        payload = _cached_qweight(
            weight, config, name=name, cache_dir=directory, quant_device=quant_device, target_device=destination,
        )
        bias = module.bias
        if bias is not None:
            bias = _snapshot_to_cpu(bias)[0] if destination.type == "cpu" else bias.to(destination)
        replacement = QtipTritonLinear.from_qtip_tensor(payload, bias, compute_dtype=weight.dtype)
        model.set_submodule(name, replacement.train(module.training))
        original_bytes += weight.nbytes
        packed_bytes += payload.packed_codes.nbytes + payload.scales.nbytes
    return QtipAqloraSummary(family, scope, keep_bf16_ratio, alpha_attn, kept, quantized,
                             original_bytes, packed_bytes, config)
