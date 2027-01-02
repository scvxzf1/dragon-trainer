"""Canonical MOSS-Image training compute defaults and preset profiles."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from library.config.normalize import is_flag_enabled, normalize_base_compute

MOSS_FAMILY_ALIASES = frozenset({"moss", "moss_image", "moss-image"})

MOSS_RECOMMENDED_JETFIRE_DEFAULTS: dict[str, Any] = {
    "jetfire_mode": "bidirectional_int8",
    "jetfire_scope": "main_blocks",
    "jetfire_backward_scale": "fp32",
    "jetfire_stochastic_rounding": True,
    "jetfire_fused_nonlinear": True,
}

MOSS_RECOMMENDED_COMPUTE_DEFAULTS: dict[str, Any] = {
    "base_compute": "w8a8_jetfire",
    **MOSS_RECOMMENDED_JETFIRE_DEFAULTS,
    "moss_triton_fusion": "all",
}

MOSS_COMPUTE_PROFILE_CHOICES: tuple[str, ...] = (
    "jetfire_fused_sr",
    "qtip_4b_jetfire",
    "jetfire_pure",
    "bf16",
    "custom",
)

MOSS_COMPUTE_PROFILES: dict[str, dict[str, Any]] = {
    "jetfire_fused_sr": {
        "base_compute": "w8a8_jetfire",
        "qtip_jetfire": False,
        "jetfire_mode": "bidirectional_int8",
        "jetfire_scope": "main_blocks",
        "jetfire_backward_scale": "fp32",
        "jetfire_stochastic_rounding": True,
        "jetfire_fused_nonlinear": True,
        "moss_triton_fusion": "all",
    },
    "qtip_4b_jetfire": {
        "base_compute": "bf16",
        "qtip_jetfire": True,
        "qtip_jetfire_scale": "e8m0",
        "qtip_jetfire_backward_scale": "fp32",
        "qtip_jetfire_stochastic_rounding": True,
        "qtip_jetfire_shared_qkv": True,
        "moss_triton_fusion": "all",
        "gradient_checkpointing": False,
        "selective_checkpoint": "retain_attention",
    },
    "jetfire_pure": {
        "base_compute": "w8a8_jetfire",
        "qtip_jetfire": False,
        "jetfire_mode": "bidirectional_int8",
        "jetfire_scope": "main_blocks",
        "jetfire_backward_scale": "fp32",
        "jetfire_stochastic_rounding": False,
        "jetfire_fused_nonlinear": False,
        "moss_triton_fusion": "off",
    },
    "bf16": {
        "base_compute": "bf16",
        "qtip_jetfire": False,
        "jetfire_mode": "bidirectional_int8",
        "jetfire_scope": "main_blocks",
        "jetfire_backward_scale": "fp32",
        "jetfire_stochastic_rounding": False,
        "jetfire_fused_nonlinear": False,
        "moss_triton_fusion": "off",
    },
}


def is_moss_family(value: Any) -> bool:
    return str(value or "").strip().lower() in MOSS_FAMILY_ALIASES


def normalize_moss_compute_profile(value: Any) -> str:
    if value is None:
        return "custom"
    raw = str(value).strip().lower()
    if not raw:
        return "custom"
    if raw in MOSS_COMPUTE_PROFILE_CHOICES:
        return raw
    raise ValueError(
        f"Unsupported moss_compute_profile={value!r}; "
        f"expected one of {', '.join(MOSS_COMPUTE_PROFILE_CHOICES)}"
    )


def infer_moss_compute_profile(values: Mapping[str, Any]) -> str:
    """Return the matching compute profile name, or ``custom`` if modified."""
    if is_flag_enabled(values.get("qtip_jetfire", False)):
        qtip_preset = MOSS_COMPUTE_PROFILES["qtip_4b_jetfire"]
        for key, expected in qtip_preset.items():
            raw = values.get(key)
            if isinstance(expected, bool):
                if key not in values or is_flag_enabled(raw) is not expected:
                    return "custom"
            elif str(raw or "").strip().lower() != expected:
                return "custom"
        return "qtip_4b_jetfire"
    raw_compute = values.get("base_compute", "bf16")
    try:
        compute = normalize_base_compute(raw_compute)
    except ValueError:
        return "custom"
    fusion = str(values.get("moss_triton_fusion", "off") or "off").strip().lower()
    if compute == "bf16":
        return "bf16" if fusion == "off" else "custom"
    if compute != "w8a8_jetfire":
        return "custom"
    mode = str(values.get("jetfire_mode", "bidirectional_int8") or "bidirectional_int8").strip().lower()
    scope = str(values.get("jetfire_scope", "main_blocks") or "main_blocks").strip().lower()
    bscale = str(values.get("jetfire_backward_scale", "fp32") or "fp32").strip().lower()
    if mode != "bidirectional_int8" or scope != "main_blocks" or bscale != "fp32":
        return "custom"
    sr = is_flag_enabled(values.get("jetfire_stochastic_rounding", False))
    fused = is_flag_enabled(values.get("jetfire_fused_nonlinear", False))
    if sr and fused and fusion == "all":
        return "jetfire_fused_sr"
    if (not sr) and (not fused) and fusion == "off":
        return "jetfire_pure"
    return "custom"


def explicit_cli_dests(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
) -> set[str]:
    """Return argparse dest names whose option flags appear explicitly in argv."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    opt_to_dest: dict[str, str] = {}
    for action in parser._actions:
        for opt in action.option_strings:
            opt_to_dest[opt] = action.dest
    explicit: set[str] = set()
    for token in tokens:
        if token == "--":
            break
        if not token.startswith("-"):
            continue
        flag = token.split("=", 1)[0]
        dest = opt_to_dest.get(flag)
        if dest:
            explicit.add(dest)
    return explicit


def apply_moss_default_compute(
    args: argparse.Namespace,
    *,
    explicit_keys: Iterable[str] = (),
    cli_explicit_keys: Iterable[str] | None = None,
    toml_explicit_keys: Iterable[str] | None = None,
    provenance: dict[str, str] | None = None,
    source_label: str = "moss_image_default",
) -> dict[str, Any]:
    """Expand ``moss_compute_profile`` or apply MOSS-Image default compute settings.

    Precedence:
    1. Explicit individual CLI flags always win.
    2. An explicit CLI ``--moss_compute_profile`` overrides TOML compute keys
       for all keys not individually overridden on the CLI.
    3. A TOML ``moss_compute_profile`` fills compute keys omitted in TOML/CLI.
    4. If no profile is set (and not ``pipeline_parallel``), fill omitted keys
       with ``jetfire_fused_sr`` defaults and infer ``moss_compute_profile``.
    """
    if not is_moss_family(getattr(args, "model_family", None)):
        return {}
    if is_flag_enabled(getattr(args, "pipeline_parallel", False)):
        return {}

    cli_explicit = set(cli_explicit_keys or ())
    if toml_explicit_keys is None:
        toml_explicit = set(explicit_keys) - cli_explicit
    else:
        toml_explicit = set(toml_explicit_keys)
    all_explicit = toml_explicit | cli_explicit | set(explicit_keys)

    applied: dict[str, Any] = {}
    raw_profile = getattr(args, "moss_compute_profile", "custom")
    try:
        profile = normalize_moss_compute_profile(raw_profile)
    except ValueError:
        profile = "custom"

    if "moss_compute_profile" in cli_explicit and profile in MOSS_COMPUTE_PROFILES:
        preset = MOSS_COMPUTE_PROFILES[profile]
        args.moss_compute_profile = profile
        label = f"moss_compute_profile:{profile}"
        for key, value in preset.items():
            if key not in cli_explicit:
                setattr(args, key, value)
                applied[key] = value
                if provenance is not None:
                    provenance[key] = label
        if provenance is not None:
            provenance["moss_compute_profile"] = label
        return applied

    if "moss_compute_profile" in toml_explicit and profile in MOSS_COMPUTE_PROFILES:
        preset = MOSS_COMPUTE_PROFILES[profile]
        args.moss_compute_profile = profile
        label = f"moss_compute_profile:{profile}"
        for key, value in preset.items():
            if key not in all_explicit:
                setattr(args, key, value)
                applied[key] = value
                if provenance is not None:
                    provenance[key] = label
        return applied

    if "base_compute" not in all_explicit:
        args.base_compute = "w8a8_jetfire"
        applied["base_compute"] = "w8a8_jetfire"

    try:
        effective_compute = normalize_base_compute(getattr(args, "base_compute", "bf16"))
    except ValueError:
        effective_compute = str(getattr(args, "base_compute", "") or "").strip().lower()

    if effective_compute == "w8a8_jetfire":
        for key, value in MOSS_RECOMMENDED_JETFIRE_DEFAULTS.items():
            if key not in all_explicit:
                setattr(args, key, value)
                applied[key] = value

    if "moss_triton_fusion" not in all_explicit and effective_compute in {"bf16", "w8a8_jetfire", "composable_int8"}:
        args.moss_triton_fusion = "all"
        applied["moss_triton_fusion"] = "all"

    if "moss_compute_profile" not in all_explicit:
        inferred = infer_moss_compute_profile(vars(args))
        args.moss_compute_profile = inferred
        applied["moss_compute_profile"] = inferred

    if provenance is not None:
        for key in applied:
            provenance[key] = source_label
    return applied


def resolve_moss_family_defaults(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Pure mapping helper returning MOSS default compute settings for omitted keys."""
    if not config or not is_moss_family(config.get("model_family")):
        return {}
    if is_flag_enabled(config.get("pipeline_parallel", False)):
        return {}
    out: dict[str, Any] = {}
    raw_profile = config.get("moss_compute_profile")
    try:
        profile = normalize_moss_compute_profile(raw_profile)
    except ValueError:
        profile = "custom"
    if profile in MOSS_COMPUTE_PROFILES:
        for key, value in MOSS_COMPUTE_PROFILES[profile].items():
            if config.get(key) in (None, ""):
                out[key] = value
        return out
    has_compute = config.get("base_compute") not in (None, "")
    if not has_compute:
        out["base_compute"] = "w8a8_jetfire"
    raw_compute = config.get("base_compute") if has_compute else "w8a8_jetfire"
    try:
        effective_compute = normalize_base_compute(raw_compute)
    except ValueError:
        effective_compute = str(raw_compute or "").strip().lower()
    if effective_compute == "w8a8_jetfire":
        for key, value in MOSS_RECOMMENDED_JETFIRE_DEFAULTS.items():
            if config.get(key) in (None, ""):
                out[key] = value
    if config.get("moss_triton_fusion") in (None, "") and effective_compute in {"bf16", "w8a8_jetfire", "composable_int8"}:
        out["moss_triton_fusion"] = "all"
    if config.get("moss_compute_profile") in (None, ""):
        merged = dict(config)
        merged.update(out)
        out["moss_compute_profile"] = infer_moss_compute_profile(merged)
    return out
