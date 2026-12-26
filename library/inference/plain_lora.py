"""Shared strict plain-LoRA attachment for standalone family inference."""

from __future__ import annotations

import logging
from typing import Optional

import torch

from library.env import normalize_model_family
from library.models.family_registry import (
    ModelFamilyHandlerError,
    dispatch_model_family,
    get_model_family_spec,
)

logger = logging.getLogger(__name__)


def _default_unet_target_replace_modules(family: str) -> list[str] | None:
    from library.models.family_plugins import FamilyPluginContractError, get_family_plugin

    try:
        plugin = get_family_plugin(family, capability="training")
    except (ValueError, FamilyPluginContractError) as exc:
        raise ModelFamilyHandlerError(str(exc)) from exc
    target_kwargs = plugin.default_lora_target_kwargs()
    if target_kwargs is None:
        return None
    return list(target_kwargs["unet_target_replace_modules"])


def _normalize_lora_weights(raw_paths) -> list[str]:
    if not raw_paths:
        return []
    if isinstance(raw_paths, str):
        return [raw_paths] if raw_paths.strip() else []
    return [str(path) for path in raw_paths if str(path or "").strip()]


def _validate_lora_checkpoint(
    args,
    path: str,
    *,
    canonical_family: str,
    display_name: str,
    require_family_stamp: bool,
    allowed_specs: set[str],
    inference_models,
):
    metadata = dict(inference_models._read_lora_metadata(path) or {})
    declared_spec = metadata.get("ss_network_spec")
    raw_stamped_family = metadata.get("ss_model_family")
    if require_family_stamp and not str(raw_stamped_family or "").strip():
        raise ValueError(
            f"{display_name} inference requires checkpoint {path} stamped "
            f"ss_model_family={canonical_family}"
        )
    if str(raw_stamped_family or "").strip():
        stamped_family = normalize_model_family(
            raw_stamped_family, source=f"{path} ss_model_family"
        )
        if stamped_family != canonical_family:
            raise ValueError(
                f"{display_name} inference requires checkpoint {path} stamped "
                f"ss_model_family={canonical_family}, got {stamped_family!r}"
            )

    lora_sd = inference_models._load_lora_state_dict_for_inference(args, path)
    unsupported_keys = sorted(
        key for key in lora_sd if not key.startswith("lora_unet_")
    )
    if unsupported_keys:
        raise ValueError(
            f"{display_name} LoRA checkpoint {path}: unexpected keys "
            f"({len(unsupported_keys)}): {unsupported_keys[:5]}"
        )
    if not lora_sd:
        raise ValueError(f"{display_name} LoRA has no DiT tensors: {path}")

    detected_specs = set()
    if any(".lokr_" in key for key in lora_sd):
        detected_specs.add("lokr")
    if any(".hada_" in key for key in lora_sd):
        detected_specs.add("loha")
    if any(".lora_down." in key or ".lora_up." in key for key in lora_sd):
        detected_specs.add("lora")
    stamped_spec = (
        next(iter(detected_specs), "lora")
        if declared_spec is None
        else str(declared_spec).strip().lower() or "lora"
    )
    if stamped_spec not in allowed_specs:
        raise ValueError(
            f"{display_name} inference does not allow checkpoint {path} "
            f"ss_network_spec={stamped_spec!r}; allowed={sorted(allowed_specs)}"
        )
    if len(detected_specs) > 1 or (
        declared_spec is not None
        and detected_specs
        and detected_specs != {stamped_spec}
    ):
        raise ValueError(
            f"{display_name} LoRA checkpoint {path}: ss_network_spec="
            f"{stamped_spec!r} disagrees with tensor keys {sorted(detected_specs)}"
        )
    if stamped_spec == "lora":
        missing_alpha = sorted(
            key.removesuffix(".lora_down.weight") + ".alpha"
            for key in lora_sd
            if key.endswith(".lora_down.weight")
            and key.removesuffix(".lora_down.weight") + ".alpha" not in lora_sd
        )
        if missing_alpha:
            raise ValueError(
                f"{display_name} LoRA checkpoint {path}: missing keys "
                f"({len(missing_alpha)}): {missing_alpha[:5]}"
            )
    return metadata, stamped_spec, lora_sd


def _prepare_lora_network(
    args,
    dit: torch.nn.Module,
    path: str,
    index: int,
    *,
    canonical_family: str,
    display_name: str,
    require_family_stamp: bool,
    allowed_specs: set[str],
    inference_models,
    lora_anima,
):
    metadata, stamped_spec, lora_sd = _validate_lora_checkpoint(
        args,
        path,
        canonical_family=canonical_family,
        display_name=display_name,
        require_family_stamp=require_family_stamp,
        allowed_specs=allowed_specs,
        inference_models=inference_models,
    )

    effective_metadata = dict(metadata)
    effective_metadata.setdefault("ss_model_family", canonical_family)
    effective_metadata.setdefault("ss_network_spec", stamped_spec)
    if not str(effective_metadata.get("ss_unet_target_replace_modules") or "").strip():
        default_targets = _default_unet_target_replace_modules(canonical_family)
        if default_targets:
            import json

            effective_metadata["ss_unet_target_replace_modules"] = json.dumps(default_targets)

    multiplier = inference_models._resolve_lora_multiplier_for_index(
        getattr(args, "lora_multiplier", 1.0), index
    )
    network, weights_sd = lora_anima.create_network_from_weights(
        multiplier=multiplier,
        file=path,
        ae=None,
        text_encoders=[],
        unet=dit,
        weights_sd=lora_sd,
        metadata=effective_metadata,
        for_inference=True,
        model_family=canonical_family,
    )
    if getattr(getattr(network, "cfg", None), "model_family", None) != canonical_family:
        raise ValueError(
            f"{display_name} inference requires checkpoint {path} stamped "
            f"ss_model_family={canonical_family}"
        )
    if not getattr(network, "unet_loras", None):
        raise ValueError(
            f"{display_name} LoRA checkpoint {path} matched 0 DiT target modules"
        )

    expected = dict(network.state_dict())
    for lora in network.unet_loras:
        expected.update(
            {
                f"{lora.lora_name}.{key}": value
                for key, value in lora.state_dict().items()
                if not key.startswith("org_module.")
            }
        )
    weights_sd = dict(weights_sd)
    missing = sorted(expected.keys() - weights_sd.keys())
    unexpected = sorted(weights_sd.keys() - expected.keys())
    mismatched = sorted(
        key
        for key in expected.keys() & weights_sd.keys()
        if expected[key].shape != weights_sd[key].shape
    )
    if missing or unexpected or mismatched:
        raise ValueError(
            f"{display_name} LoRA checkpoint {path}: "
            f"missing keys ({len(missing)}): {missing[:5]}; "
            f"unexpected keys ({len(unexpected)}): {unexpected[:5]}; "
            f"shape mismatches ({len(mismatched)}): {mismatched[:5]}"
        )
    return network, weights_sd, path, multiplier


def attach_plain_lora(
    args,
    dit: torch.nn.Module,
    *,
    family: str,
    device: torch.device,
    dtype: torch.dtype,
    require_family_stamp: bool = True,
    allowed_network_specs=None,
) -> Optional[torch.nn.Module]:
    """Attach strictly validated DiT LoRA-family checkpoints."""
    paths = _normalize_lora_weights(getattr(args, "lora_weight", None))
    if not paths:
        return None
    canonical_family = normalize_model_family(
        family, source="standalone inference family"
    )
    family_spec = get_model_family_spec(canonical_family)
    display_name = family_spec.display_name
    allowed_specs = (
        family_spec.supported_network_specs
        if allowed_network_specs is None
        and family_spec.supported_network_specs is not None
        else allowed_network_specs
    )
    if allowed_specs is None:
        allowed_specs = {"lora", "lokr", "loha"}
    allowed_specs = {str(spec).strip().lower() for spec in allowed_specs}
    known_specs = {"lora", "lokr", "loha"}
    if not allowed_specs or not allowed_specs <= known_specs:
        raise ValueError(
            f"{display_name} inference allowed_network_specs must be a non-empty "
            f"subset of {sorted(known_specs)}"
        )

    from library.inference import models as inference_models
    from networks import lora_anima

    prepared = []
    for index, path in enumerate(paths):
        prepared.append(
            _prepare_lora_network(
                args,
                dit,
                path,
                index,
                canonical_family=canonical_family,
                display_name=display_name,
                require_family_stamp=require_family_stamp,
                allowed_specs=allowed_specs,
                inference_models=inference_models,
                lora_anima=lora_anima,
            )
        )

    networks = []
    for network, weights_sd, path, multiplier in prepared:
        network.apply_to([], dit, apply_text_encoder=False, apply_unet=True)
        try:
            network.load_state_dict(weights_sd, strict=True)
        except RuntimeError as exc:
            raise ValueError(
                f"{display_name} LoRA checkpoint {path} failed strict loading: {exc}"
            ) from exc
        network.to(device=device, dtype=dtype).eval().requires_grad_(False)
        networks.append(network)
        logger.info(
            "%s LoRA attached: %s (multiplier=%s)", display_name, path, multiplier
        )
    if len(networks) == 1:
        return networks[0]
    return torch.nn.ModuleList(networks).to(device=device, dtype=dtype).eval().requires_grad_(False)
