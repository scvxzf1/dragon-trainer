"""Checkpoint inspection and channel calibration for the LoRA factory.

Resolve the factory's patchable names at call time so existing overrides
also apply to the helpers re-exported from factory.py.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from networks.lora_anima.energy_eq import EnergyEq


def _load_channel_scales(
    kwargs: Dict[str, object],
    energy_eq: Optional[EnergyEq] = None,
) -> Optional[Dict[str, torch.Tensor]]:
    """Load per-channel input pre-scaling stats, gated on ``channel_scaling_alpha``.

    SmoothQuant-style, with opt-in dead-channel protection:
    0.0 (default) disables; 0.5 = sqrt balance; 1.0 fully flattens. The
    vendored calibration covers Anima. Other families supply their own
    ``lora_channel_stats_path`` when opting into energy equalization.
    See ``bench/channel_stats/channel_dominance_analysis.md`` for motivation.
    """
    from .factory import (
        _CHANNEL_STATS_PATH,
        EnergyEq,
        compute_safe_channel_scales,
        logger,
        require_adapter_family,
        resolve_under_home,
        torch,
    )

    raw_alpha = kwargs.get("channel_scaling_alpha", 0.0)
    channel_scaling_alpha = float(raw_alpha) if raw_alpha is not None else 0.0
    if channel_scaling_alpha == 0.0:
        return None
    if not 0 < channel_scaling_alpha < float("inf"):
        raise ValueError("channel_scaling_alpha must be finite and non-negative")
    energy_eq = energy_eq or EnergyEq.from_kwargs(kwargs)

    stats_path = _CHANNEL_STATS_PATH
    if energy_eq.safe_channel_scaling and kwargs.get("lora_channel_stats_path"):
        from safetensors import safe_open

        stats_path = resolve_under_home(kwargs["lora_channel_stats_path"])
        with safe_open(str(stats_path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            # The original MOSS calibration harness emits unstamped files.
            if "ss_model_family" in metadata:
                raw_family = kwargs.get("model_family")
                require_adapter_family(
                    metadata,
                    "anima" if raw_family is None else raw_family,
                    checkpoint=str(stats_path),
                )
            raw_stats = {name: handle.get_tensor(name) for name in handle.keys()}
    elif not stats_path.is_file():
        raise FileNotFoundError(
            f"vendored channel stats missing at {stats_path}. "
            f"Regenerate with:\n"
            f"  python bench/channel_stats/analyze_lora_input_channels.py "
            f"--per_artist --dump_channel_stats {stats_path}"
        )
    else:
        from safetensors.torch import load_file as _load_channel_stats_file

        raw_stats = _load_channel_stats_file(str(stats_path))
    out: Dict[str, torch.Tensor] = {}
    for name, mean_abs in raw_stats.items():
        if energy_eq.safe_channel_scaling:
            out[name] = compute_safe_channel_scales(mean_abs, channel_scaling_alpha)
        else:
            # Preserve existing presets and exact legacy resume behavior.
            scale = mean_abs.float().clamp_min(1e-6).pow(channel_scaling_alpha)
            out[name] = scale / scale.mean().clamp_min(1e-12)
            if not torch.isfinite(out[name]).all() or (out[name] <= 0).any():
                raise ValueError(f"Invalid channel scale for {name}")
    logger.info(
        f"channel_scaling: alpha={channel_scaling_alpha}, safe={energy_eq.safe_channel_scaling}, "
        f"stats={stats_path.name} ({len(out)} calibrated modules)"
    )
    return out


@dataclass
class _CheckpointKeyScan:
    modules_dim: Dict[str, int] = field(default_factory=dict)
    modules_alpha: Dict[str, torch.Tensor] = field(default_factory=dict)
    train_llm_adapter: bool = False
    has_ortho: bool = False
    has_ortho_hydra: bool = False
    has_stacked_experts: bool = False
    hydra_num_experts: int = 0
    has_reft: bool = False
    has_dora: bool = False
    reft_dim: Optional[int] = None
    reft_block_indices: set[int] = field(default_factory=set)
    hydra_module_names: set[str] = field(default_factory=set)
    plain_module_names: set[str] = field(default_factory=set)
    chimera_dual_a_modules: set[str] = field(default_factory=set)


@dataclass
class _RouterFeatureScan:
    new_router_source: str = ""
    use_fei_router_meta: bool = False
    fei_feature_dim_detected: Optional[int] = None
    fei_sigma_low_div_meta: Optional[float] = None
    sigma_feature_dim_detected: Optional[int] = None
    sigma_router_names: List[str] = field(default_factory=list)


def _scan_lora_checkpoint_keys(
    weights_sd: Dict[str, torch.Tensor],
) -> _CheckpointKeyScan:
    from .factory import _CheckpointKeyScan, re

    scan = _CheckpointKeyScan()
    # Block-level ReFT key pattern: reft_unet_blocks_<idx>.<...>
    reft_block_re = re.compile(r"^reft_unet_blocks_(\d+)$")

    for key, value in weights_sd.items():
        if "." not in key:
            continue

        lora_name = key.split(".")[0]

        # Old-format global HydraLoRA router — incompatible with per-module routing.
        if key.startswith("_hydra_router"):
            raise RuntimeError(
                "This checkpoint uses the old global HydraLoRA router "
                "(_hydra_router.*). The router is now per-module and layer-local; "
                "the old format cannot be loaded. Retrain the LoRA to get the new "
                "per-module router weights."
            )

        # ReFT keys use "reft_" prefix (block-level: reft_unet_blocks_<idx>.*)
        if lora_name.startswith("reft_"):
            scan.has_reft = True
            match = reft_block_re.match(lora_name)
            if match is None:
                raise RuntimeError(
                    f"ReFT key {key!r} does not match the block-level scheme "
                    "'reft_unet_blocks_<idx>.*'. This checkpoint was likely trained "
                    "with the old per-Linear ReFT wiring and cannot be loaded by the "
                    "current block-level implementation."
                )
            scan.reft_block_indices.add(int(match.group(1)))
            if "rotate_layer" in key and "weight" in key:
                scan.reft_dim = value.size()[0]
            continue

        if "alpha" in key:
            scan.modules_alpha[lora_name] = value
        elif key.endswith(".magnitude"):
            scan.has_dora = True
        elif key.endswith(".lora_up_c_weight") or key.endswith(".lora_up_f_weight"):
            # Chimera dual-A per-pool stacked ups (post-stack form). r is
            # the last dim; out_dim of this side is dim 1; pool size is
            # dim 0. Track for the post-loop chimera detection — modules_dim
            # is filled by the matching ``.lora_down_{c,f}.weight`` branch
            # below (same r, same prefix).
            scan.chimera_dual_a_modules.add(lora_name)
        elif (
            key.endswith(".lora_down_c.weight")
            or key.endswith(".lora_down_f.weight")
        ):
            # Chimera dual-A per-pool down. Same r as the matching ups; the
            # pair (down_c, down_f) lives under one prefix. Both keys hit
            # this branch and overwrite modules_dim with the same r → safe.
            scan.chimera_dual_a_modules.add(lora_name)
            scan.modules_dim[lora_name] = value.size(0)
        elif key.endswith(".lora_down_weight") and value.dim() == 3:
            # StackedExperts (independent-A) per-expert lora_down.
            # Shape: (E, r, in). Discriminator vs Hydra (whose down is the
            # 2-D shared ``lora_down.weight``) — flips the spec resolver
            # below to ``stacked_experts_global_fei``.
            scan.has_stacked_experts = True
            scan.hydra_num_experts = max(scan.hydra_num_experts, value.size(0))
            scan.modules_dim[lora_name] = value.size(1)
            scan.hydra_module_names.add(lora_name)
        elif "lora_up_weight" in key:
            # Stacked-3-D in both Hydra and StackedExperts; the
            # discriminator is the down (handled above for SE, below for
            # Hydra). Defer the has_hydra decision until after the loop.
            scan.hydra_num_experts = max(scan.hydra_num_experts, value.size(0))
            scan.hydra_module_names.add(lora_name)
        elif key.endswith(".lora_up.weight"):
            # Plain (non-stacked) LoRA up — either vanilla LoRA or the
            # plain-fallback leg of a mixed router_targets checkpoint.
            scan.plain_module_names.add(lora_name)
        elif "lora_down" in key:
            scan.modules_dim[lora_name] = value.size()[0]
        elif key.endswith(".S_p"):
            if value.dim() == 3:
                # OrthoHydraLoRA: S_p is (num_experts, r, r)
                scan.has_ortho_hydra = True
                scan.hydra_num_experts = max(scan.hydra_num_experts, value.size(0))
                scan.modules_dim[lora_name] = value.size(1)
                scan.hydra_module_names.add(lora_name)
            else:
                # OrthoLoRA: S_p is (r, r) — either pure ortho or the
                # plain-fallback leg of a mixed ortho_hydra checkpoint.
                scan.has_ortho = True
                scan.modules_dim[lora_name] = value.size(0)
                scan.plain_module_names.add(lora_name)
        if "llm_adapter" in lora_name:
            scan.train_llm_adapter = True

    return scan


def _scan_router_feature_metadata_and_names(
    weights_sd: Dict[str, torch.Tensor],
    modules_dim: Dict[str, int],
    file_metadata: Dict[str, str],
    *,
    has_hydra_or_ortho_hydra: bool,
) -> _RouterFeatureScan:
    """Recover router feature dims and routed module names from checkpoint keys."""
    from .factory import _RouterFeatureScan

    new_router_source = str(file_metadata.get("ss_router_source", "")).strip()
    use_fei_router_meta = new_router_source == "fei"
    fei_feature_dim_detected: Optional[int] = (
        int(file_metadata["ss_fei_feature_dim"])
        if use_fei_router_meta and "ss_fei_feature_dim" in file_metadata
        else None
    )
    fei_sigma_low_div_meta: Optional[float] = (
        float(file_metadata["ss_fei_sigma_low_div"])
        if use_fei_router_meta and "ss_fei_sigma_low_div" in file_metadata
        else None
    )
    sigma_feature_dim_detected: Optional[int] = None

    if has_hydra_or_ortho_hydra:
        _SIGMA_FEATURE_CAP = 1024
        fei_slice = int(fei_feature_dim_detected or 0)
        for key, value in weights_sd.items():
            if not key.endswith(".router.weight"):
                continue
            lora_name = key[: -len(".router.weight")]
            expected_rank = modules_dim.get(lora_name)
            if expected_rank is None or value.ndim != 2:
                continue
            width = value.size(1)
            if width < expected_rank:
                raise RuntimeError(
                    f"router.weight at {key!r} has width {width} < expected "
                    f"rank {expected_rank}; checkpoint is malformed."
                )
            extra = width - expected_rank - fei_slice
            if extra < 0:
                raise RuntimeError(
                    f"router.weight at {key!r} has width {width}; expected "
                    f"rank {expected_rank} + fei_feature_dim {fei_slice}. "
                    "Metadata fei_feature_dim does not match the saved router "
                    "shape — checkpoint is malformed."
                )
            if extra == 0:
                continue
            if extra > _SIGMA_FEATURE_CAP:
                raise RuntimeError(
                    f"router.weight at {key!r} has shape {tuple(value.shape)}; "
                    f"expected rank {expected_rank} with optional σ features "
                    f"appended (≤ {_SIGMA_FEATURE_CAP}). The excess width "
                    f"{extra} is most likely an old-format router trained "
                    "on raw layer input (see docs/methods/hydra-lora.md "
                    "§Fixes). There is no salvage path — retrain the LoRA."
                )
            if sigma_feature_dim_detected is None:
                sigma_feature_dim_detected = extra
            elif sigma_feature_dim_detected != extra:
                raise RuntimeError(
                    f"Inconsistent σ-feature dims across modules: expected "
                    f"{sigma_feature_dim_detected}, found {extra} at {key!r}."
                )

    sigma_router_names: List[str] = []
    if has_hydra_or_ortho_hydra and sigma_feature_dim_detected is not None:
        for key, value in weights_sd.items():
            if not key.endswith(".router.weight") or value.ndim != 2:
                continue
            lora_name = key[: -len(".router.weight")]
            expected_rank = modules_dim.get(lora_name)
            if expected_rank is None:
                continue
            if value.size(1) - expected_rank == sigma_feature_dim_detected:
                sigma_router_names.append(lora_name)

    return _RouterFeatureScan(
        new_router_source=new_router_source,
        use_fei_router_meta=use_fei_router_meta,
        fei_feature_dim_detected=fei_feature_dim_detected,
        fei_sigma_low_div_meta=fei_sigma_low_div_meta,
        sigma_feature_dim_detected=sigma_feature_dim_detected,
        sigma_router_names=sigma_router_names,
    )
