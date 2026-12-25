"""Opt-in FP32 LLM adapter compute, port(upstream): sorryhyun/anima_lora@dbbe6a2.

Call apply_llm_adapter_fp32_ explicitly after loading the model. Only forward
methods on this adapter are patched. Parameters and state_dict stay unchanged.
"""

from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


def _fp32(tensor):
    if tensor is None:  # Optional affine weight or bias.
        return None
    if not tensor.is_floating_point():
        raise TypeError(
            f"LLM adapter expected a floating-point tensor, got {tensor.dtype}"
        )
    return tensor.float()


def _linear(self, input):
    return F.linear(_fp32(input), _fp32(self.weight), _fp32(self.bias))


def _layer_norm(self, input):
    return F.layer_norm(
        _fp32(input),
        self.normalized_shape,
        _fp32(self.weight),
        _fp32(self.bias),
        self.eps,
    )


def _embedding(self, input):
    # Only cast the selected rows, never the full vocabulary.
    return _fp32(nn.Embedding.forward(self, input))


def _rms_norm(self, hidden_states):
    x = _fp32(hidden_states)
    variance = x.square().mean(-1, keepdim=True)
    return _fp32(self.weight) * (x * torch.rsqrt(variance + self.variance_epsilon))


_FORWARDS = {nn.Linear: _linear, nn.LayerNorm: _layer_norm, nn.Embedding: _embedding}


def _get_adapter(model):
    # A DiT without llm_adapter must never be patched as a whole.
    if hasattr(model, "llm_adapter") or hasattr(model, "use_llm_adapter"):
        return getattr(model, "llm_adapter", None)
    if not isinstance(model, nn.Module):
        return None
    if isinstance(model, nn.Sequential) or type(model) in _FORWARDS:
        return model
    if type(model).__name__ in ("LLMAdapter", "LLMAdapterRMSNorm"):
        return model
    if any(type(m).__name__ == "LLMAdapterRMSNorm" for m in model.children()):
        return model
    return None


def _adapter_forward(self, *args, **kwargs):
    # Cover SDPA and other functional calls between the patched layers too.
    devices = {
        x.device for x in (*args, *kwargs.values()) if isinstance(x, torch.Tensor)
    }
    if len(devices) != 1:
        raise ValueError("LLM adapter expects tensor inputs on a single device")
    with torch.autocast(devices.pop().type, enabled=False):
        return self._dragon_fp32_inner(*args, **kwargs)


def apply_llm_adapter_fp32_(dit_or_adapter) -> bool:
    """Enable FP32 compute on a DiT's llm_adapter or a standalone adapter.

    Return True only when newly enabled. No parameters are replaced or cached.
    Apply before installing other forward overrides and undo those first.
    """
    adapter = _get_adapter(dit_or_adapter)
    if not isinstance(adapter, nn.Module) or getattr(
        adapter, "_dragon_fp32_compute", False
    ):
        return False

    patches = {}
    for module in adapter.modules():
        if type(module) in _FORWARDS:
            if type(module) is nn.Embedding and module.max_norm is not None:
                raise ValueError("Embedding max_norm would modify the stored weights")
            patches[module] = _FORWARDS[type(module)]
        elif isinstance(module, tuple(_FORWARDS)):
            raise TypeError(
                f"Unsupported adapter layer subclass: {type(module).__name__}"
            )
        elif type(module).__name__ == "LLMAdapterRMSNorm":
            patches[module] = _rms_norm
    if not patches:
        return False

    # LoRA and other instance overrides must never be silently bypassed.
    if any("forward" in vars(m) for m in (adapter, *patches)):
        raise RuntimeError("LLM adapter already has a forward override")
    for module, forward in patches.items():
        module.forward = MethodType(forward, module)
    adapter._dragon_fp32_inner = adapter.forward
    adapter.forward = MethodType(_adapter_forward, adapter)
    adapter._dragon_fp32_forwards = {m: m.forward for m in (adapter, *patches)}
    adapter._dragon_fp32_compute = True
    return True


def restore_llm_adapter_dtype_(dit_or_adapter) -> bool:
    """Undo only our own overrides. Refuse to remove a subsequently installed one."""
    adapter = _get_adapter(dit_or_adapter)
    if not getattr(adapter, "_dragon_fp32_compute", False):
        return False
    installed = adapter._dragon_fp32_forwards
    if any(m.forward is not forward for m, forward in installed.items()):
        raise RuntimeError("LLM adapter forward changed since FP32 was enabled")
    for module in installed:
        del module.forward
    del adapter._dragon_fp32_inner
    del adapter._dragon_fp32_forwards
    del adapter._dragon_fp32_compute
    return True
