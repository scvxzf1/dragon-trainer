"""Batched Muon for LoRA matrices.

port(upstream): cnmlgbdrnm-prog/moss-image-lora-trainer@19dee7c
"""

import torch
from pytorch_optimizer import Muon
from pytorch_optimizer.base.exception import (
    NoComplexParameterError,
    NoSparseGradientError,
)
from pytorch_optimizer.optimizer.muon import get_adjusted_lr
from pytorch_optimizer.optimizer.shampoo_utils import (
    get_newton_schulz_weights,
    zero_power_via_newton_schulz_5,
)

# Limit the input to ~16 MiB of bf16 per chunk, apart from a single larger matrix.
_MUON_CHUNK_ELEMENTS = 8_000_000


def _batched_newton_schulz(
    x: torch.Tensor, coeff_sequence: list[tuple[float, float, float]]
) -> torch.Tensor:
    """Muon dispatches [batch, rows, cols] to the bf16 baddbmm quintic kernel."""
    if x.ndim != 3:
        raise ValueError("expected a batch of matrices [B, M, N]")
    if not x.is_floating_point() or x.layout != torch.strided:
        raise TypeError("expected dense floating-point matrices")
    return zero_power_via_newton_schulz_5(
        x, num_steps=len(coeff_sequence), weights=coeff_sequence
    )


def _muon_groups(params):
    """Route untagged matrices and higher ranks to Muon, vectors/scalars to AdamW."""
    if isinstance(params, (torch.Tensor, set)):
        raise TypeError(
            "expected an ordered iterable of parameters or parameter groups"
        )
    groups = list(params)
    if groups and not isinstance(groups[0], dict):
        groups = [{"params": groups}]
    for group in groups:
        if "use_muon" in group:
            yield group
            continue
        entries = group["params"]
        if isinstance(entries, torch.Tensor):
            entries = [entries]
        elif isinstance(entries, set):
            raise TypeError("optimizer parameters must be ordered")
        # Let Optimizer.add_param_group unpack (name, tensor) after splitting.
        if "param_names" in group:
            entries = zip(group["param_names"], entries, strict=True)
        buckets = {}
        for entry in entries:
            p = entry[1] if isinstance(entry, tuple) else entry
            if not isinstance(p, torch.Tensor):
                raise TypeError("expected a tensor or a (name, tensor) pair")
            buckets.setdefault(p.ndim >= 2, []).append(entry)
        if not buckets:
            # Retain the group's position and main learning rate for schedulers.
            buckets[True] = []
        for use_muon, tensors in buckets.items():
            yield {**group, "params": tensors, "use_muon": use_muon}


class BatchedMuon(Muon):
    """Batch homogeneous CUDA matrices. CPU batching is opt-in for verification."""

    def __init__(
        self,
        params,
        *args,
        enable_batched: bool = True,
        enable_cpu_batched: bool = False,
        **kwargs,
    ):
        if not isinstance(enable_batched, bool) or not isinstance(
            enable_cpu_batched, bool
        ):
            raise TypeError("enable_batched and enable_cpu_batched must be booleans")
        super().__init__(list(_muon_groups(params)), *args, **kwargs)
        self.enable_batched = enable_batched
        self.enable_cpu_batched = enable_cpu_batched

    def _can_use_batched_path(self) -> bool:
        # Validate all active groups before either implementation mutates state.
        can_batch = self.enable_batched
        signature = None
        has_matrix = False
        seen_grads = set()
        seen_grad_storages = set()
        for group in self.param_groups:
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.layout != torch.strided:
                    raise NoSparseGradientError(str(self))
                if p.is_complex():
                    raise NoComplexParameterError(str(self))
                if not p.is_floating_point() or p.layout != torch.strided:
                    raise TypeError("Muon requires dense floating-point parameters")
                if group["use_muon"] and p.ndim < 2:
                    raise ValueError(
                        "Muon requires at least two dimensions. Set use_muon=False for biases."
                    )
                # Foreach writes mutate every gradient, so aliases across any groups
                # must use the parent's sequential implementation.
                if grad.numel():
                    grad_id = id(grad)
                    grad_storage = (grad.device, grad.untyped_storage().data_ptr())
                    if grad_id in seen_grads or grad_storage in seen_grad_storages:
                        can_batch = False
                    seen_grads.add(grad_id)
                    seen_grad_storages.add(grad_storage)
                if not can_batch:
                    continue
                if p.device.type != "cuda" and not (
                    self.enable_cpu_batched and p.device.type == "cpu"
                ):
                    can_batch = False
                    continue
                if grad.device != p.device or grad.dtype != p.dtype:
                    can_batch = False
                    continue
                if signature is None:
                    signature = (p.device, p.dtype)
                elif signature != (p.device, p.dtype):
                    can_batch = False
                if group["use_muon"]:
                    if (
                        p.ndim != 2
                        or not p.numel()
                        or group.get("cautious")
                    ):
                        can_batch = False
                    has_matrix = True
        return can_batch and has_matrix

    def _step_parent(self, groups) -> None:
        # PyTorch wraps each optimizer class on first use. Only the outer step
        # should fire hooks, and hooks must always see the complete group list.
        step = Muon.step
        if getattr(step, "hooked", False):
            step = step.__wrapped__
        original = self.param_groups
        try:
            self.param_groups = groups
            step(self)
        finally:
            self.param_groups = original

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Inspect the gradients produced by the closure, and never run it twice.
        if not self._can_use_batched_path():
            self._step_parent(self.param_groups)
            return loss

        for group in self.param_groups:
            if not group["use_muon"]:
                # Keep AdamW state and bias correction entirely in the parent.
                self._step_parent([group])
                continue
            self.init_group(group)
            group["step"] += 1
            params = [p for p in group["params"] if p.grad is not None]
            if params:
                self._apply_muon_update(params, group)
        return loss

    def _apply_muon_update(self, params: list[torch.Tensor], group: dict) -> None:
        grads = [p.grad for p in params]
        if self.maximize:
            torch._foreach_neg_(grads)
        decay = group["weight_decay"]
        if group["weight_decouple"]:
            factor = 1.0 - decay * group["lr"]
            if factor != 1.0:
                torch._foreach_mul_(params, factor)
        elif decay > 0.0:
            torch._foreach_add_(grads, params, alpha=decay)

        buffers = [self.state[p]["momentum_buffer"] for p in params]
        momentum = group["momentum"]
        torch._foreach_lerp_(buffers, grads, 1.0 - momentum)
        if group["nesterov"]:
            torch._foreach_lerp_(grads, buffers, momentum)
        updates = grads if group["nesterov"] else buffers

        schedule = get_newton_schulz_weights(group["ns_coeffs"])
        coeffs = [schedule[min(i, len(schedule) - 1)] for i in range(group["ns_steps"])]
        buckets = {}
        for p, update in zip(params, updates, strict=True):
            buckets.setdefault((p.shape, p.dtype), []).append((p, update))

        for (shape, _), bucket in buckets.items():
            lr = get_adjusted_lr(group["lr"], shape, group["use_adjusted_lr"])
            chunk_size = max(1, _MUON_CHUNK_ELEMENTS // shape.numel())
            for start in range(0, len(bucket), chunk_size):
                matrices, directions = zip(
                    *bucket[start : start + chunk_size], strict=True
                )
                batch = torch.empty(
                    (len(matrices), *shape),
                    device=matrices[0].device,
                    dtype=torch.bfloat16,
                )
                torch._foreach_copy_(batch.unbind(), directions)
                update = _batched_newton_schulz(batch, coeffs)
                torch._foreach_add_(matrices, update.unbind(), alpha=-lr)
