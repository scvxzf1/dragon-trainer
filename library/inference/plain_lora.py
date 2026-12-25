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
    def z_image_targets() -> dict:
        from library.models.z_image.lora_targets import z_image_target_kwargs

        return z_image_target_kwargs()

    def qwen_image_targets() -> dict:
        from library.models.qwen_image_2_1.lora_targets import (
            qwen_image_2_1_target_kwargs,
        )

        return qwen_image_2_1_target_kwargs()

    def moss_image_targets() -> dict:
        from library.models.moss_image.lora_targets import moss_image_target_kwargs

        return moss_image_target_kwargs()

    try:
        target_factory = dispatch_model_family(
            family,
            operation="plain LoRA default targets",
            handlers={
                "anima": None,
                "krea2_raw": None,
                "z_image": z_image_targets,
                "qwen_image_2_1": qwen_image_targets,
                "moss_image": moss_image_targets,
            },
        )
    except ValueError as exc:
        raise ModelFamilyHandlerError(str(exc)) from exc
    if target_factory is None:
        return None
    return list(target_factory()["unet_target_replace_modules"])


def _normalize_lora_weights(raw_paths) -> list[str]:
    if not raw_paths:
        return []
    if isinstance(raw_paths, str):
        return [raw_paths] if raw_paths.strip() else []
    return [str(path) for path in raw_paths if str(path or "").strip()]


def attach_plain_lora(
    args,
    dit: torch.nn.Module,
    *,
    family: str,
    device: torch.device,
    dtype: torch.dtype,
    require_family_stamp: bool = True,
) -> Optional[torch.nn.Module]:
    """Attach at most one strictly validated plain DiT LoRA checkpoint."""
    paths = _normalize_lora_weights(getattr(args, "lora_weight", None))
    if not paths:
        return None
    canonical_family = normalize_model_family(
        family, source="standalone inference family"
    )
    display_name = get_model_family_spec(canonical_family).display_name
    if len(paths) > 1:
        raise ValueError(
            f"{display_name} standalone inference supports at most one plain LoRA "
            f"checkpoint (got {len(paths)})"
        )

    from library.inference import models as inference_models
    from networks import lora_anima

    path = paths[0]
    metadata = dict(inference_models._read_lora_metadata(path) or {})
    stamped_spec = str(metadata.get("ss_network_spec", "lora")).strip().lower() or "lora"
    if stamped_spec != "lora":
        raise ValueError(
            f"{display_name} standalone inference currently supports plain LoRA only; "
            f"checkpoint {path} declares ss_network_spec={stamped_spec!r}"
        )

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
    unsupported_keys = sorted(key for key in lora_sd if not key.startswith("lora_unet_"))
    if unsupported_keys:
        raise ValueError(
            f"{display_name} LoRA checkpoint {path}: unexpected keys "
            f"({len(unsupported_keys)}): {unsupported_keys[:5]}"
        )
    if not lora_sd:
        raise ValueError(f"{display_name} LoRA has no DiT tensors: {path}")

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

    effective_metadata = dict(metadata)
    if not str(effective_metadata.get("ss_unet_target_replace_modules") or "").strip():
        default_targets = _default_unet_target_replace_modules(canonical_family)
        if default_targets:
            import json

            effective_metadata["ss_unet_target_replace_modules"] = json.dumps(default_targets)

    multiplier = inference_models._resolve_lora_multiplier_for_index(
        getattr(args, "lora_multiplier", 1.0), 0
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

    # Validate state dict shapes/keys before apply_to mutates DiT forward methods.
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

    network.apply_to([], dit, apply_text_encoder=False, apply_unet=True)
    try:
        network.load_state_dict(weights_sd, strict=True)
    except RuntimeError as exc:
        raise ValueError(
            f"{display_name} LoRA checkpoint {path} failed strict loading: {exc}"
        ) from exc
    network.to(device=device, dtype=dtype).eval().requires_grad_(False)
    logger.info("%s plain LoRA attached: %s (multiplier=%s)", display_name, path, multiplier)
    return network
