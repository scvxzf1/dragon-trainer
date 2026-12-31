# SPDX-License-Identifier: Apache-2.0
"""Single-device MOSS full fine-tuning utilities. No master weights or extensions."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

_NamedParams = tuple[tuple[str, nn.Parameter], ...]
_Group = dict[str, Any]
_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
_GIB = 1 << 30


def _state_dtype(name: str) -> torch.dtype:
    if not isinstance(name, str) or name not in _DTYPES:
        raise ValueError("State dtype must be 'bf16' or 'fp32'.")
    return _DTYPES[name]


def _nonnegative(name: str, value: float) -> None:
    if type(value) not in (int, float) or not 0 <= value <= torch.finfo(torch.float32).max:
        raise ValueError(f"{name} must be finite, non-negative and within FP32 range.")


def _positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True)
class MossParamGroups:
    """Disjoint named parameters in model order within each group."""

    muon_params: _NamedParams
    adamw_decay_params: _NamedParams
    adamw_nodecay_params: _NamedParams
    frozen_params: _NamedParams

    @property
    def counts(self) -> dict[str, int]:
        """Count scalar elements, including frozen weights in the total only."""
        counts = {
            "muon": sum(p.numel() for _, p in self.muon_params),
            "adamw_decay": sum(p.numel() for _, p in self.adamw_decay_params),
            "adamw_nodecay": sum(p.numel() for _, p in self.adamw_nodecay_params),
            "frozen": sum(p.numel() for _, p in self.frozen_params),
        }
        counts["trainable"] = counts["muon"] + counts["adamw_decay"] + counts["adamw_nodecay"]
        counts["total"] = counts["trainable"] + counts["frozen"]
        return counts


def _classify(model: nn.Module, name: str, p: nn.Parameter, frozen: tuple[str, ...]) -> str:
    if name.split(".", 1)[0] in frozen:
        return "frozen"
    if p.dtype not in _DTYPES.values():
        raise ValueError(f"{name} requires a BF16 or FP32 trainable weight.")
    if p.ndim < 2 or any(tag in name for tag in ("bias", "norm", "modulation")):
        return "adamw_nodecay"
    for prefix in ("layers.", "text_embedder.blocks."):
        if name.startswith(prefix):
            relative = name[len(prefix) :]
            excluded = "embed" in relative or "final_linear_video" in relative
            if p.ndim == 2 and relative.endswith(".weight") and not excluded:
                if isinstance(model.get_submodule(name.rsplit(".", 1)[0]), nn.Linear):
                    return "muon"
    return "adamw_decay"


def partition_moss_full_ft_params(
    model: nn.Module, *, freeze_text_embedder: bool = True, freeze_rope: bool = True
) -> MossParamGroups:
    """Set trainability after checking all aliases for conflicting policies.

    Only block linear weights use Muon. Scalars, vectors, bias, norm and
    modulation use AdamW without decay. Other trainable weights use AdamW decay.
    RoPE bands in the standard model are buffers and never enter this partition.
    """
    if not isinstance(model, nn.Module) or not all(isinstance(x, bool) for x in (freeze_text_embedder, freeze_rope)):
        raise ValueError("Expected a module and boolean freeze flags.")
    flags = {"text_embedder": freeze_text_embedder, "rope": freeze_rope}
    frozen = tuple(name for name, flag in flags.items() if flag)
    groups: dict[str, list[tuple[str, nn.Parameter]]] = {
        "muon": [],
        "adamw_decay": [],
        "adamw_nodecay": [],
        "frozen": [],
    }
    seen: dict[nn.Parameter, str] = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        kind = _classify(model, name, p, frozen)
        if p in seen:
            if seen[p] != kind:
                raise ValueError(f"Conflicting policies for shared parameter {name}.")
            continue
        seen[p] = kind
        groups[kind].append((name, p))
    if not seen:
        raise ValueError("Cannot partition an empty model.")
    for p, kind in seen.items():
        p.requires_grad_(kind != "frozen")
    return MossParamGroups(
        tuple(groups["muon"]),
        tuple(groups["adamw_decay"]),
        tuple(groups["adamw_nodecay"]),
        tuple(groups["frozen"]),
    )


def _check_tensor(x: Tensor, name: str) -> None:
    if not isinstance(x, Tensor) or x.dtype not in _DTYPES.values() or x.layout != torch.strided:
        raise ValueError(f"{name} must be a dense BF16 or FP32 tensor.")
    if x.is_meta or x.numel() == 0:
        raise ValueError(f"{name} must contain materialized elements.")


def _quintic(G: Tensor, steps: int, eps: float) -> Tensor:
    """Iterate on the smaller Gram matrix. The optimizer checks inputs in bulk."""
    a, b, c = 3.4445, -4.7750, 2.0315
    transpose = G.size(0) > G.size(1)
    x = G.mT if transpose else G
    with torch.autocast(device_type=x.device.type, enabled=False):
        # Rescale first to avoid overflow in the Frobenius norm of finite inputs.
        scale = torch.linalg.vector_norm(x, ord=math.inf).float().clamp_min(eps)
        x = x / scale
        x = x / (torch.linalg.vector_norm(x, dtype=torch.float32) + eps / scale)
        for _ in range(steps):
            gram = x @ x.mT
            poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.addmm(x, poly, x, beta=a)
    return x.mT if transpose else x


def newton_schulz_5(G: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Approximate the polar factor of a matrix with quintic Newton–Schulz steps."""
    _check_tensor(G, "G")
    _positive_int("steps", steps)
    _nonnegative("eps", eps)
    if G.ndim != 2 or eps < torch.finfo(torch.float32).tiny:
        raise ValueError("Expected a matrix and positive eps.")
    result = _quintic(G, steps, eps)
    if not torch.isfinite(result).all():
        raise FloatingPointError("Non-finite Newton-Schulz result.")
    return result


def _round_bf16(x: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """Carry into the retained bits with probability equal to the discarded fraction."""
    bits = torch.randint(1 << 16, x.shape, dtype=torch.int32, device=x.device, generator=generator)
    bits.add_(x.view(torch.int32)).bitwise_and_(-65536)
    return bits.view(torch.float32).bfloat16()


def stochastic_round_fp32_to_bf16(tensor: Tensor, *, generator: torch.Generator | None = None) -> Tensor:
    """Unbiased BF16 rounding for finite, BF16-range FP32 values of either sign."""
    if (
        not isinstance(tensor, Tensor)
        or tensor.dtype != torch.float32
        or tensor.layout != torch.strided
        or tensor.is_meta
    ):
        raise ValueError("Stochastic rounding requires a dense FP32 tensor.")
    if tensor.numel() and not torch.linalg.vector_norm(tensor, ord=math.inf) <= torch.finfo(torch.bfloat16).max:
        raise FloatingPointError("Cannot round a non-finite or out-of-range value to BF16.")
    return _round_bf16(tensor, generator)


def _validate_group(group: _Group) -> None:
    """Also check runtime overrides from schedulers or restored groups."""
    _state_dtype(group["state_dtype"])
    _nonnegative("lr", group["lr"])
    _nonnegative("weight_decay", group["weight_decay"])
    if group["kind"] == "muon":
        _positive_int("ns_steps", group["ns_steps"])
        _nonnegative("momentum", group["momentum"])
        if group["momentum"] >= 1 or not isinstance(group["nesterov"], bool):
            raise ValueError("Muon requires momentum < 1 and boolean nesterov.")
    elif group["kind"] == "adamw":
        _nonnegative("eps", group["eps"])
        betas = group["betas"]
        if group["eps"] < torch.finfo(torch.float32).tiny or not isinstance(betas, (tuple, list)) or len(betas) != 2:
            raise ValueError("AdamW requires positive eps and two betas.")
        for beta in betas:
            _nonnegative("beta", beta)
            if beta >= 1:
                raise ValueError("AdamW betas must be < 1.")
    else:
        raise ValueError("Unknown optimizer group.")


def _muon_update(p: Tensor, grad: Tensor, state: _Group, group: _Group) -> None:
    """One EMA buffer. Apply aspect scaling to the update, not the weight decay."""
    if not state:
        state["m"] = torch.zeros_like(p, dtype=_state_dtype(group["state_dtype"]))
    m = state["m"]
    momentum, lr = group["momentum"], group["lr"]
    g = grad.to(m.dtype)
    m.lerp_(g, 1 - momentum)
    direction = g.lerp(m, momentum) if group["nesterov"] else m
    update = _quintic(direction, group["ns_steps"], 1e-7)
    scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
    value = p.float().mul_(1 - lr * group["weight_decay"]).add_(update, alpha=-lr * scale)
    if p.dtype == torch.bfloat16:
        p.copy_(value)


def _adamw_update(p: Tensor, grad: Tensor, state: _Group, group: _Group, stochastic: bool) -> None:
    """Compute in FP32 per tensor, retaining only the two configured moments."""
    if not state:
        dtype = _state_dtype(group["state_dtype"])
        state["step"] = 0
        state["exp_avg"] = torch.zeros_like(p, dtype=dtype)
        state["exp_avg_sq"] = torch.zeros_like(p, dtype=dtype)
    state["step"] += 1
    t = state["step"]
    lr, (beta1, beta2) = group["lr"], group["betas"]
    g = grad.float()
    first = state["exp_avg"].float().lerp_(g, 1 - beta1)
    second = state["exp_avg_sq"].float().mul_(beta2).addcmul_(g, g, value=1 - beta2)
    del g
    if state["exp_avg"].dtype == torch.bfloat16:
        state["exp_avg"].copy_(first)
        state["exp_avg_sq"].copy_(second)
        denom = second.sqrt_()
    else:
        denom = second.sqrt()
    denom.div_(math.sqrt(1 - beta2**t)).add_(group["eps"])
    value = p.float().mul_(1 - lr * group["weight_decay"])
    value.addcdiv_(first, denom, value=-lr / (1 - beta1**t))
    if p.dtype == torch.bfloat16:
        p.copy_(_round_bf16(value) if stochastic else value)


def _validate_checkpoint_entry(entry: _Group, group: _Group, p: Tensor) -> None:
    """Reject corrupt moments before replacing any live state."""
    if group["kind"] == "muon":
        names = ("m",)
        expected = {"m"}
    else:
        names = ("exp_avg", "exp_avg_sq")
        expected = {*names, "step"}
        _positive_int("AdamW step", entry.get("step"))
    if entry.keys() != expected:
        raise ValueError("Unexpected optimizer state keys.")
    for name in names:
        buf = entry[name]
        _check_tensor(buf, name)
        if buf.shape != p.shape or buf.dtype != _state_dtype(group["state_dtype"]):
            raise ValueError(f"Invalid checkpoint buffer shape or dtype for {name}.")
        low, high = torch.aminmax(buf)
        if not (torch.isfinite(low) & torch.isfinite(high)):
            raise FloatingPointError(f"Non-finite checkpoint buffer {name}.")
        if name == "exp_avg_sq" and low < 0:
            raise ValueError("Negative AdamW second moment.")


class _MossOptimizer(torch.optim.Optimizer):
    """Share gradient preflight, closure support and precision-safe restoration."""

    _stochastic = False

    def _validate_params(self) -> None:
        seen: set[Tensor] = set()
        for group in self.param_groups:
            _validate_group(group)
            for p in group["params"]:
                _check_tensor(p, "parameter")
                if p in seen:
                    raise ValueError("Duplicate optimizer parameter.")
                seen.add(p)
                if group["kind"] == "muon" and p.ndim != 2:
                    raise ValueError("Muon requires matrix parameters.")
        if not seen:
            raise ValueError("No trainable parameters.")

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore moments from the original tensors when PyTorch casts them to weight dtype."""
        saved = state_dict["param_groups"]
        for src, dst in zip(saved, self.param_groups, strict=True):
            if src["kind"] != dst["kind"] or src.get("param_names") != dst.get("param_names"):
                raise ValueError("Optimizer groups or parameter ordering differ from checkpoint.")
            _validate_group(src)
            for key, p in zip(src["params"], dst["params"], strict=True):
                entry = state_dict["state"].get(key)
                if entry:
                    _validate_checkpoint_entry(entry, src, p)
        super().load_state_dict(state_dict)
        for src, dst in zip(saved, self.param_groups, strict=True):
            dtype = _state_dtype(src["state_dtype"])
            for key, p in zip(src["params"], dst["params"], strict=True):
                for name, buffer in state_dict["state"].get(key, {}).items():
                    if isinstance(buffer, Tensor) and self.state[p][name].dtype != dtype:
                        self.state[p][name] = buffer.to(device=p.device, dtype=dtype)

    def _preflight(self) -> None:
        """Reject a bad late gradient before changing any parameter or allocating state."""
        checks: dict[torch.device, list[Tensor]] = {}
        for group in self.param_groups:
            _validate_group(group)
            # AdamW squares gradients before accumulating the second moment.
            limit = torch.finfo(_state_dtype(group["state_dtype"])).max
            if group["kind"] == "adamw":
                limit = math.sqrt(limit)
            for p in group["params"]:
                if p.grad is None:
                    continue
                _check_tensor(p.grad, "gradient")
                valid = checks.setdefault(p.device, [])
                valid.append(torch.linalg.vector_norm(p.grad, ord=math.inf).float() <= limit)
                valid.append(torch.isfinite(torch.linalg.vector_norm(p, ord=math.inf)))
        for values in checks.values():
            if not torch.stack(values).all():
                raise FloatingPointError("Non-finite or out-of-range gradient or parameter. No updates applied.")

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        """Run an optional closure and one full update, skipping absent gradients."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._preflight()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if group["kind"] == "muon":
                    _muon_update(p, p.grad, self.state[p], group)
                else:
                    _adamw_update(p, p.grad, self.state[p], group, self._stochastic)
        return loss


class MuonAdamW(_MossOptimizer):
    """Muon on block matrices and AdamW elsewhere, with a common state precision."""

    def __init__(
        self,
        groups: MossParamGroups,
        *,
        lr: float,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        momentum_dtype: str = "bf16",
        weight_decay: float = 0.01,
        adamw_lr: float | None = None,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
    ) -> None:
        if not isinstance(groups, MossParamGroups):
            raise ValueError("MuonAdamW requires MossParamGroups.")
        defaults = dict(lr=lr, weight_decay=weight_decay, state_dtype=momentum_dtype)
        muon = dict(kind="muon", momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
        adamw = dict(kind="adamw", lr=lr if adamw_lr is None else adamw_lr, betas=adamw_betas, eps=adamw_eps)
        _validate_group(defaults | muon)
        _validate_group(defaults | adamw)
        params = []
        for named, options in (
            (groups.muon_params, muon),
            (groups.adamw_decay_params, adamw),
            (groups.adamw_nodecay_params, adamw | {"weight_decay": 0.0}),
        ):
            if named:
                names, tensors = zip(*named, strict=True)
                params.append(dict(options, params=list(tensors), param_names=list(names)))
        super().__init__(params, defaults)
        self._validate_params()


class BF16AdamWSR(_MossOptimizer):
    """AdamW with stochastic BF16 writeback. FP32 parameters keep their full update."""

    _stochastic = True

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[_Group],
        *,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        state_dtype: str = "bf16",
    ) -> None:
        defaults = dict(kind="adamw", lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, state_dtype=state_dtype)
        _validate_group(defaults)
        super().__init__(params, defaults)
        self._validate_params()


@torch.no_grad()
def apply_final_qk_norm_decay_to_one(
    model: nn.Module, *, decay: float = 1e-3, lr: float | None = None
) -> dict[str, float]:
    """Pull only the final Q/K gains towards one, after validating both weights.

    The per-step coefficient is decay, or lr * decay if explicitly scaled.
    BF16 writeback is stochastic so sub-ULP corrections remain effective.
    """
    _nonnegative("decay", decay)
    if lr is not None:
        _nonnegative("lr", lr)
    rate = decay if lr is None else decay * lr
    if decay > 1 or rate > 1:
        raise ValueError("Decay and effective decay must be in [0, 1].")
    layers = getattr(model, "layers", None)
    if not isinstance(layers, (nn.ModuleList, nn.Sequential, list, tuple)) or len(layers) == 0:
        raise ValueError("MOSS requires non-empty layers.")
    weights = {}
    for name in ("q_norm", "k_norm"):
        w = getattr(getattr(layers[-1], name, None), "weight", None)
        _check_tensor(w, f"layers[-1].{name}.weight")
        if not torch.isfinite(w).all():
            raise FloatingPointError(f"Non-finite {name} weight.")
        weights[name] = w
    if weights["q_norm"] is weights["k_norm"]:
        raise ValueError("Final Q/K norm weights must be distinct.")
    stats = {"effective_decay": rate}
    for name, w in weights.items():
        before = w.float()
        stats[f"{name}_mean_before"] = before.mean().item()
        stats[f"{name}_mae_before"] = (before - 1).abs().mean().item()
        if rate:
            updated = torch.lerp(before, torch.ones_like(before), rate)
            w.copy_(_round_bf16(updated) if w.dtype == torch.bfloat16 else updated)
        stats[f"{name}_mean_after"] = w.float().mean().item()
        stats[f"{name}_mae_after"] = (w.float() - 1).abs().mean().item()
    return stats


def _memory_budget(
    weights: int,
    grads: int,
    trainable: int,
    muon: int,
    optim_mode: str,
    state_dtype: str,
    ema_mode: str,
    gckpt: bool,
) -> dict[str, int | float | bool]:
    """Count persistent tensor bytes separately from the assumed activation reserve."""
    if optim_mode in ("adamw", "adamw_sr", "bf16_adamw_sr"):
        muon = 0
    elif optim_mode != "muon_adamw":
        raise ValueError("Expected AdamW or MuonAdamW.")
    if ema_mode not in ("host", "gpu", "off", "none") or not isinstance(gckpt, bool):
        raise ValueError("Expected host, gpu or off EMA and boolean gckpt.")
    state_size = _state_dtype(state_dtype).itemsize
    state = (muon + 2 * (trainable - muon)) * state_size
    ema_gpu = trainable * 4 if ema_mode == "gpu" else 0
    persistent = weights + grads + state + ema_gpu
    activation = (8 if gckpt else 32) * _GIB
    total = persistent + activation
    report: dict[str, int | float | bool] = {
        "trainable_params": trainable,
        "muon_params": muon,
        "fits_64gib": total <= 64 * _GIB,
    }
    for field, size in (
        ("weights", weights),
        ("grads", grads),
        ("optim_state", state),
        ("ema_gpu", ema_gpu),
        ("persistent", persistent),
        ("activation_est", activation),
        ("total", total),
    ):
        report[f"{field}_bytes"] = size
        report[f"{field}_gib"] = size / _GIB
    return report


def estimate_moss_full_ft_memory(
    num_params: int = 5_080_000_000,
    *,
    muon_param_fraction: float = 0.92,
    optim_mode: str = "muon_adamw",
    state_dtype: str = "bf16",
    ema_mode: str = "host",
    gckpt: bool = True,
) -> dict[str, int | float | bool]:
    """Budget BF16 weights and gradients for a fully trainable model, without masters.

    AdamW uses two state tensors, Muon one. GPU EMA uses a trainable FP32 shadow.
    Activation allowances (8 GiB checkpointed, 32 GiB otherwise) are planning
    assumptions, not measured peaks. No allocator slack, workspaces or temporary
    optimizer tensors are included. fits_64gib tests this budget alone.
    """
    _positive_int("num_params", num_params)
    _nonnegative("muon_param_fraction", muon_param_fraction)
    if muon_param_fraction > 1:
        raise ValueError("muon_param_fraction cannot exceed one.")
    muon = round(num_params * muon_param_fraction)
    return _memory_budget(2 * num_params, 2 * num_params, num_params, muon, optim_mode, state_dtype, ema_mode, gckpt)


def estimate_moss_param_group_bytes(
    groups: MossParamGroups,
    *,
    optim_mode: str = "muon_adamw",
    state_dtype: str = "bf16",
    ema_mode: str = "host",
    gckpt: bool = True,
) -> dict[str, int | float | bool]:
    """Use actual parameter sizes, excluding frozen gradients, state and EMA.

    Counts all trainable gradients and fully initialized optimizer buffers.
    The activation allowance follows estimate_moss_full_ft_memory.
    """
    frozen = sum(p.numel() * p.element_size() for _, p in groups.frozen_params)
    trainable = groups.muon_params + groups.adamw_decay_params + groups.adamw_nodecay_params
    grads = sum(p.numel() * p.element_size() for _, p in trainable)
    counts = groups.counts
    return _memory_budget(
        frozen + grads, grads, counts["trainable"], counts["muon"], optim_mode, state_dtype, ema_mode, gckpt
    )
