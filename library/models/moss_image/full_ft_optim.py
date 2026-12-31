# SPDX-License-Identifier: Apache-2.0
"""MOSS policy and compatibility names for the shared single-device full FT core."""

from __future__ import annotations

# Preserve the original module's implicit wildcard exports.
import math as math
from collections.abc import Callable as Callable, Iterable as Iterable
from dataclasses import dataclass
from typing import Any as Any

import torch as torch
from torch import Tensor as Tensor, nn

from library.training.full_ft_core import optim as _core
from library.training.full_ft_core.optim import (
    BF16AdamWSR as BF16AdamWSR,
    newton_schulz_5 as newton_schulz_5,
    stochastic_round_fp32_to_bf16 as stochastic_round_fp32_to_bf16,
)


# dataclasses resolves inherited annotations in the generated initializer's module.
_NamedParams = _core._NamedParams


@dataclass(frozen=True)
class MossParamGroups(_core.FullFtParamGroups):
    """Disjoint MOSS parameters in model order within each group."""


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
    policy = _core.full_ft_policy("moss_image")
    flags = {"text_embedder": freeze_text_embedder, "rope": freeze_rope}
    policy["frozen_prefixes"] = tuple(name for name, flag in flags.items() if flag)
    # The original MOSS API only checks precision for trainable parameters.
    groups = _core._partition(model, **policy, validate_frozen=False)
    return MossParamGroups(
        groups.muon_params, groups.adamw_decay_params, groups.adamw_nodecay_params, groups.frozen_params,
    )


class MuonAdamW(_core.MuonAdamW):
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
        super().__init__(
            groups, lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, momentum_dtype=momentum_dtype,
            weight_decay=weight_decay, adamw_lr=adamw_lr, adamw_betas=adamw_betas, adamw_eps=adamw_eps,
        )


def apply_final_qk_norm_decay_to_one(
    model: nn.Module, *, decay: float = 1e-3, lr: float | None = None
) -> dict[str, float]:
    """Pull only the final Q/K gains towards one, after validating both weights.

    The per-step coefficient is decay, or lr * decay if explicitly scaled.
    BF16 writeback is stochastic so sub-ULP corrections remain effective.
    """
    return _core.apply_final_qk_norm_decay_to_one(model, decay=decay, lr=lr, model_label="MOSS")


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
    return _core.estimate_full_ft_memory(
        num_params, muon_param_fraction=muon_param_fraction, optim_mode=optim_mode, state_dtype=state_dtype,
        ema_mode=ema_mode, gckpt=gckpt,
    )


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
    return _core.estimate_param_group_bytes(
        groups, optim_mode=optim_mode, state_dtype=state_dtype, ema_mode=ema_mode, gckpt=gckpt,
    )
