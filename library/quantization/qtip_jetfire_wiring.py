"""Install the QTIP 1MAD Jetfire training backend before or after plain LoRA."""
from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from functools import wraps
from types import MethodType

import torch
from torch import nn

from library.models.family_registry import dispatch_model_family, get_model_family_spec
from library.runtime.block_swap_payload import BlockSwapManagedTensor

from . import qtip_jetfire_shared as shared
from .jetfire_runtime import _check_jetfire_uncompiled, _has_hooks
from .qtip_jetfire import (
    QtipJetfireLinear,
    _check_qtip_jetfire_config,
    _check_scale_format,
    _check_stochastic_rounding,
    qtip_jetfire_linear,
)
from .qtip_triton import QtipTritonLinear, _packed_for_input

_Group = tuple[str, tuple[str, ...]]
_QKV = ("to_q", "to_k", "to_v")
_TRITON_FORWARD = QtipTritonLinear.forward
_SWAP_GROUP = ContextVar("qtip_swap_group", default=None)


@dataclass(frozen=True)
class QtipJetfireWiringSummary:
    """Count unique linears and logical groups, including eligible groups when disabled."""

    family: str
    converted_layers: int
    skipped_non_qtip_layers: int
    shared_groups_eligible: int
    shared_groups_wrapped: int
    scale_format: str
    backward_scale_format: str
    stochastic_rounding: bool
    shared_qkv: bool


def resolve_qtip_jetfire_groups(model: nn.Module, family: str) -> list[_Group]:
    """Return (projection owner path, ordered child names) for complete main-stack groups."""
    specs = dispatch_model_family(
        family,
        operation="QTIP Jetfire shared input",
        handlers={
            "anima": None,
            "moss_image": (("proj", ("q", "k", "v")),),
            "krea2_raw": (("attn", ("wq", "wk", "wv", "gate")), ("mlp", ("gate", "up"))),
            "z_image": (("attention", _QKV), ("feed_forward", ("w1", "w3"))),
            "qwen_image_2_1": (("attn", _QKV), ("attn", ("add_q_proj", "add_k_proj", "add_v_proj"))),
        },
    )
    if specs is None:
        raise ValueError("QTIP Jetfire does not support anima")
    root = get_model_family_spec(family).topology.block_container
    groups = []
    for index, block in enumerate(getattr(model, root, ())):
        for attr, names in specs:
            owner = getattr(block, attr, None)
            if all(isinstance(getattr(owner, name, None), nn.Module) for name in names):
                groups.append((f"{root}.{index}.{attr}", names))
    return groups


def _group_key(layer: QtipJetfireLinear) -> tuple:
    return (
        layer.in_features, shared._rotation_key(layer.config), layer.scale_format,
        layer.backward_scale_format, layer.stochastic_rounding, layer.scales.device,
    )


def _eligible(projections: Sequence[nn.Module]) -> bool:
    seen = set()
    for layer in projections:
        if type(layer) is not QtipJetfireLinear:
            continue
        key = _group_key(layer)
        if key in seen:
            return True
        seen.add(key)
    return False


def project_family_qtip_group(
    projections: Sequence[nn.Module], x: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Explicit entry point for split consumers, including custom block implementations."""
    if not projections:
        raise ValueError("Expected a non-empty group of projections")
    if not _eligible(projections) or any(
        type(layer) is QtipJetfireLinear and (
            getattr(layer, "_qtip_shared_disabled", False)
            or (layer.bias is not None and layer.bias.dtype != x.dtype)
        )
        for layer in projections
    ):
        return tuple(layer(x) for layer in projections)
    swapped = [m for m in projections if type(m) is QtipJetfireLinear and m.is_block_swap_enabled]
    if len(swapped) < 2 or len(set(swapped)) != len(swapped) or nn.modules.module._has_any_global_hook():
        return shared.project_qtip_shared_input(projections, x)
    # The shared helper deliberately delegates custom base forwards to the
    # original module. Give those swap-aware bases a call-local group, so that
    # hooks and LoRA run in order, even when just one projection falls back.
    groups = {}
    for layer in swapped:
        if not _has_hooks(layer):
            groups.setdefault(_group_key(layer), []).append(layer)
    token = _SWAP_GROUP.set((x, groups, {}))
    try:
        return shared.project_qtip_shared_input(projections, x)
    finally:
        _SWAP_GROUP.reset(token)


class _SplitProjection:
    """A single call-local slot. Metadata reads still see the live split projection."""

    def __init__(self, layer, project, index):
        self.layer = layer
        self.project = project
        self.index = index

    def __getattr__(self, name):
        return getattr(self.layer, name)

    def __call__(self, x):
        return self.project(self.index, x)


class _SplitGroup:
    """Serve consecutive calls in one native invocation, including repeated Krea chunks."""

    def __init__(self, owner, names):
        self.names = names
        self.layers = tuple(getattr(owner, name) for name in names)
        self.clear()

    def clear(self):
        self.source = None
        self.pending = []

    def slots(self):
        return {name: _SplitProjection(self.layers[i], self, i) for i, name in enumerate(self.names)}

    def __call__(self, index, x):
        if index == 0:
            self.clear()
            outputs = project_family_qtip_group(self.layers, x)
            self.source = x
            self.pending = list(reversed(outputs))
        elif not self.pending:
            return self.layers[index](x)
        if self.source is not x or index != len(self.layers) - len(self.pending):
            self.clear()
            raise RuntimeError(f"Unexpected split projection inputs or order for {self.names}")
        result = self.pending.pop()
        if not self.pending:
            self.clear()
        return result


def _wrap_split_method(owner: nn.Module, method: str, groups: list[tuple[str, ...]], *, moss: bool) -> int:
    """Run the native method on a shallow, per-invocation view of its projection owner.

    Only the attribute lookups inside the split consumer change. The registered
    modules, forward chains, hooks, processors and checkpoint/swap dispatch stay
    on the originals. Nothing is installed on a projection or a global class.
    """
    original = getattr(owner, method)
    if not isinstance(original, MethodType) or original.__self__ is not owner:
        return 0
    func = original.__func__
    if func is nn.Module.forward or getattr(func, "_qtip_shared_wrapper", False):
        return 0

    @wraps(func)
    def wrapped(self, *args, **kwargs):
        view = copy(self)
        calls = [_SplitGroup(self.proj if moss else self, names) for names in groups]
        if moss:
            # _Block._qkv indexes a ModuleDict. Retained attention already
            # calls project_qtip_shared_input directly and skips this method.
            proj = copy(self.proj)
            proj._modules = {**proj._modules, **calls[0].slots()}
            vars(view)["proj"] = proj
        else:
            for call in calls:
                vars(view).update(call.slots())
        try:
            return func(view, *args, **kwargs)
        finally:
            # Checkpoint replay may stop a forward before all outputs are consumed.
            for call in calls:
                call.clear()

    wrapped._qtip_shared_wrapper = True
    setattr(owner, method, MethodType(wrapped, owner))
    return len(groups)


def _members(model: nn.Module, path: str, names: tuple[str, ...]) -> tuple[nn.Module, ...]:
    owner = model.get_submodule(path)
    return tuple(getattr(owner, name) for name in names)


def install_shared_input_wrappers(model: nn.Module, family: str) -> int:
    """Bind eligible split consumers once. Structural containers can use the explicit helper."""
    groups = resolve_qtip_jetfire_groups(model, family)
    owners = {}
    for path, names in groups:
        if _eligible(_members(model, path, names)):
            owners.setdefault(path, []).append(names)
    wrapped = 0
    for path, names in owners.items():
        moss = path.endswith(".proj")
        owner = model.get_submodule(path.rsplit(".", 1)[0] if moss else path)
        method = "forward"
        if moss and hasattr(owner, "_qkv"):
            method = "_qkv"
        elif path.endswith(".mlp") and hasattr(owner, "_mlp_chunk"):
            method = "_mlp_chunk"
        wrapped += _wrap_split_method(owner, method, names, moss=moss)
    return wrapped


def _lora_chain(layer: QtipTritonLinear, path: str) -> list[nn.Module]:
    """Verify the whole chain before changing a single adapter reference."""
    if type(layer) is not QtipTritonLinear or _has_hooks(layer) or any((
        "_call_impl" in vars(layer), "_pack" in vars(layer),
        layer._state_dict_hooks, layer._state_dict_pre_hooks,
        layer._load_state_dict_pre_hooks, layer._load_state_dict_post_hooks,
    )):
        raise RuntimeError(f"Unsupported QTIP subclass or hook at {path}")
    forward = layer.forward
    chain = []
    while not (isinstance(forward, MethodType) and forward.__self__ is layer
               and forward.__func__ is _TRITON_FORWARD):
        from networks.lora_modules.lora import LoRAModule

        adapter = getattr(forward, "__self__", None)
        if (
            type(adapter) is not LoRAModule or not isinstance(forward, MethodType)
            or forward.__func__ is not LoRAModule.forward or adapter in chain
            or getattr(adapter, "org_module_ref", None) != [layer] or _has_hooks(adapter)
        ):
            raise RuntimeError(f"Unsupported QTIP forward wrapper or LoRA chain at {path}")
        chain.append(adapter)
        forward = getattr(adapter, "org_forward", None)
    chain.reverse()
    registered = getattr(layer, "_qtip_lora_modules", None)
    if registered and list(registered) != chain:
        raise RuntimeError(f"QTIP LoRA registration disagrees with forward chain at {path}")
    return chain


def _convert(layer, path, scale_format, backward_scale_format, stochastic_rounding):
    chain = _lora_chain(layer, path)
    _check_qtip_jetfire_config(layer.config)
    new = QtipJetfireLinear.from_qtip_triton_linear(
        layer, scale_format=scale_format, backward_scale_format=backward_scale_format,
        stochastic_rounding=stochastic_rounding,
    )
    new.training = layer.training
    if layer._parameters or layer._buffers.keys() != new._buffers.keys():
        raise RuntimeError(f"Unexpected QTIP parameter or buffer at {path}")
    # The offloader may already hold the carriers by identity, including active placement.
    for name, payload in layer.named_children():
        if not isinstance(payload, BlockSwapManagedTensor) or name not in new._modules:
            raise RuntimeError(f"Unknown QTIP payload at {path}.{name}")
        setattr(new, name, payload)
    return new, chain


def _swap_forward(self: QtipJetfireLinear, inputs: torch.Tensor) -> torch.Tensor:
    """Fetch active swap slots again in backward instead of saving a borrowed view."""
    scope = _SWAP_GROUP.get()
    if scope is not None and scope[0] is inputs:
        _, groups, pending = scope
        if self in pending:
            return pending.pop(self)
        key = _group_key(self)
        group = groups.get(key, ())
        if len(group) > 1 and group[0] is self:
            del groups[key]
            pending.update(zip(group, shared._project_group(group, inputs), strict=True))
            return pending.pop(self)
    packed = _packed_for_input(self, self._pack, inputs.device)
    bias = self.bias
    return qtip_jetfire_linear(
        inputs, packed, bias.to(inputs.device) if bias is not None else None,
        scale_format=self.scale_format, backward_scale_format=self.backward_scale_format,
        stochastic_rounding=self.stochastic_rounding,
    )


def apply_qtip_jetfire_to_training_model(
    model: nn.Module,
    *,
    family: str,
    scale_format: str = "e8m0",
    backward_scale_format: str = "fp32",
    stochastic_rounding: bool = True,
    shared_qkv: bool = True,
    strict_empty: bool = True,
) -> QtipJetfireWiringSummary:
    """Convert once after enabling any block-swap carriers and before compile.

    Install before constructing adapters or after applying them. With
    strict_empty=False an empty model is left untouched.
    """
    groups = resolve_qtip_jetfire_groups(model, family)
    family = get_model_family_spec(family).name
    if getattr(model, "_qtip_family", family) != family:
        raise ValueError(f"QTIP checkpoint family does not match {family}")
    if hasattr(model, "_qtip_config"):
        _check_qtip_jetfire_config(model._qtip_config)
    _check_scale_format(scale_format)
    _check_scale_format(backward_scale_format, backward=True)
    _check_stochastic_rounding(stochastic_rounding)
    if type(shared_qkv) is not bool or type(strict_empty) is not bool:
        raise ValueError("shared_qkv and strict_empty must be bools")
    if getattr(model, "_qtip_jetfire_enabled", False) or any(
        isinstance(layer, QtipJetfireLinear) for layer in model.modules()
    ):
        raise RuntimeError("QTIP Jetfire is already installed or partially converted")
    _check_jetfire_uncompiled(model)

    # Stage every conversion first. A malformed late projection must not leave
    # either the model or an external LoRA network partly rebound.
    replacements = {}
    chains = {}
    skipped = 0
    for path, layer in model.named_modules():
        if isinstance(layer, nn.Linear):
            skipped += 1
        elif path and isinstance(layer, QtipTritonLinear):
            replacements[layer], chains[layer] = _convert(
                layer, path, scale_format, backward_scale_format, stochastic_rounding,
            )
    if not replacements and strict_empty:
        raise ValueError(f"No QtipTritonLinear submodules in {family} model")

    eligible = sum(
        _eligible(tuple(replacements.get(layer, layer) for layer in _members(model, path, names)))
        for path, names in groups
    )
    wrapped = 0
    if replacements:
        # Visit every registration, including aliases, but rebind each chain once.
        links = [(parent, name, child) for parent in model.modules()
                 for name, child in parent._modules.items() if child in replacements]
        for old, new in replacements.items():
            new._qtip_shared_disabled = not shared_qkv
            if new.is_block_swap_enabled:
                new.forward = MethodType(_swap_forward, new)
            for adapter in chains[old]:
                adapter.org_module_ref[0] = new
                adapter.org_forward = new.forward
                new.forward = adapter.forward
        for parent, name, old in links:
            setattr(parent, name, replacements[old])
        if shared_qkv:
            wrapped = install_shared_input_wrappers(model, family)
        if family == "moss_image":
            for block in getattr(model, "layers", ()):
                block._qtip_shared_disabled = not shared_qkv
        model._qtip_jetfire_enabled = True
        model._qtip_jetfire_config = dict(
            family=family, scale_format=scale_format, backward_scale_format=backward_scale_format,
            stochastic_rounding=stochastic_rounding, shared_qkv=shared_qkv,
        )
        model._qtip_shared_qkv_enabled = shared_qkv
    return QtipJetfireWiringSummary(
        family, len(replacements), skipped, eligible, wrapped,
        scale_format, backward_scale_format, stochastic_rounding, shared_qkv,
    )


__all__ = [
    "QtipJetfireWiringSummary",
    "apply_qtip_jetfire_to_training_model",
    "install_shared_input_wrappers",
    "project_family_qtip_group",
    "resolve_qtip_jetfire_groups",
]
