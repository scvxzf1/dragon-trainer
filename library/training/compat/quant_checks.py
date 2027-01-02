"""Quantization, EnergyEq, QTIP, FP8, Jetfire, and disk-slab compat checks."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from library.config.normalize import (
    COMPOSABLE_INT8_BACKENDS,
    COMPOSABLE_INT8_DEFAULTS,
    COMPOSABLE_INT8_GROUP_SIZES,
    COMPOSABLE_INT8_HADAMARD_GROUPS,
    COMPOSABLE_INT8_SR_MODES,
    COMPOSABLE_INT8_WT_MODES,
    FP8_BASE_RECIPES,
    JETFIRE_DX_CACHE_DEFAULTS,
    normalize_jetfire_dx_cache_option,
    resolve_composable_int8_weight_cache_dir,
)
from library.models.family_registry import ModelFamilySpec
from library.training.compat.policy import (
    _bool_value,
    _CompatBuilder,
    _get,
)

# These are loader-owned header formats.  ``supports_mixed_nf4_export`` is a
# broader capability and also covers the canonical manifest used by Z-Image and
# Qwen, so it cannot identify these legacy/self-contained metadata stamps.
_LEGACY_FAMILY_NF4_FORMATS = frozenset({"anima", "krea2_raw"})

# These families already run the shared base-compute check from their own
# family contracts before this FP8 helper.  No capability field describes that
# delegation, and removing this set would duplicate compatibility issues.
_FP8_FAMILY_CONTRACTS = frozenset({"z_image", "qwen_image_2_1"})
_FP8_TRANSFER_DTYPES = frozenset({"fp8_e4m3", "float8_e4m3", "float8_e4m3fn", "e4m3"})


def _loads_mixed_nf4_weights(config: Mapping[str, Any] | object, family: str) -> bool:
    """Return whether the configured checkpoint is a pre-quantized mixed-NF4 file.

    Mirrors ``library/quantization/training.py`` (a mixed-NF4 model is BF16-only)
    without materializing weights: only the safetensors header is inspected.
    Missing/unreadable paths count as "not mixed NF4" so preflight stays usable
    for not-yet-downloaded checkpoints; the loader still validates later.
    """

    path = _get(config, "pretrained_model_name_or_path", None)
    if not path:
        return False
    from safetensors import SafetensorError

    try:
        from library.quantization.format import inspect_mixed_nf4

        return inspect_mixed_nf4(str(path), family=family) is not None
    except (OSError, ValueError, SafetensorError):
        return False


def _loads_family_nf4_weights(config: Mapping[str, Any] | object, family: str) -> bool:
    """Detect legacy Anima and self-contained Krea weights outside the shared manifest."""
    path = _get(config, "pretrained_model_name_or_path")
    if not path or family not in _LEGACY_FAMILY_NF4_FORMATS:
        return False
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(Path(path).expanduser()), framework="np") as checkpoint:
            metadata = checkpoint.metadata() or {}
        return "anima.mixed_nf4.manifest" in metadata or metadata.get("krea2_nf4_format") == "krea2_raw_nf4"
    except (OSError, ValueError, SafetensorError):
        return False


def _check_hip_quantization(
    out: _CompatBuilder,
    config: Mapping[str, Any] | object,
    family: str,
    base_compute: str | None,
    *,
    block_swap_enabled: bool,
    transfer_dtype: str,
) -> None:
    """Reject unsupported HIP training paths before loading weights or optimizers."""
    if base_compute in FP8_BASE_RECIPES:
        out.error("hip_fp8", "base_compute", f"ROCm/HIP does not support base_compute={base_compute}. Use bf16.")
    if base_compute == "composable_int8":
        out.error(
            "hip_composable_int8",
            "base_compute",
            "ROCm/HIP support for base_compute=composable_int8 is not yet validated. Use base_compute=bf16 or w8a8_jetfire.",
        )
    if block_swap_enabled and transfer_dtype in _FP8_TRANSFER_DTYPES:
        out.error("hip_fp8_transfer", "block_swap_transfer_dtype",
                  "ROCm/HIP does not support FP8 block swap. Use block_swap_transfer_dtype=bf16.")
    if base_compute == "nf4":
        out.error("hip_nf4", "base_compute", "NF4 requires bitsandbytes on CUDA. Use base_compute=bf16 on ROCm/HIP.")
    elif _loads_mixed_nf4_weights(config, family) or _loads_family_nf4_weights(config, family):
        out.error("hip_nf4_weights", "pretrained_model_name_or_path",
                  "Pre-quantized NF4 weights require bitsandbytes. Use unquantized weights on ROCm/HIP.")
    if _bool_value(_get(config, "qwen_nf4_compile_experiment")):
        out.error("hip_qwen_nf4_compile", "qwen_nf4_compile_experiment",
                  "The Qwen NF4 compile experiment requires bitsandbytes and is unsupported on ROCm/HIP.")

    # Match the bitsandbytes branches in training/optimizers.py, including
    # paged 32-bit optimizers and fully qualified optimizer class names.
    optimizer = str(_get(config, "optimizer_type") or "").strip().lower()
    legacy_adam = _bool_value(_get(config, "use_8bit_adam"))
    if (legacy_adam or optimizer.endswith("8bit") or optimizer in {"pagedadamw", "pagedadamw32bit"}
            or optimizer.startswith("bitsandbytes.")):
        out.error("hip_bnb_optimizer", "use_8bit_adam" if legacy_adam else "optimizer_type",
                  "bitsandbytes optimizers are unsupported on ROCm/HIP. Use AdamW without use_8bit_adam.")


def _inspect_qtip_weights_manifest(config: Mapping[str, Any] | object) -> tuple[dict | None, str | None]:
    path = _get(config, "pretrained_model_name_or_path", None)
    if not path:
        return None, None
    from safetensors import SafetensorError

    try:
        target = Path(str(path)).expanduser()
        if not target.is_file() or target.suffix.lower() != ".safetensors":
            return None, None
    except (OSError, ValueError):
        return None, None

    try:
        from library.quantization.qtip_format import inspect_qtip_checkpoint

        return inspect_qtip_checkpoint(str(target), family=None), None
    except ValueError as exc:
        if "QTIP" in str(exc):
            return None, str(exc)
        return None, None
    except (OSError, SafetensorError):
        return None, None


def _check_energy_eq(out: _CompatBuilder, config, family: str) -> bool:
    """Check effective network arguments before model load, including packed checkpoints."""
    keys = ("lora_safe_channel_scaling", "lora_layer_wfrob_power", "lora_grad_spectral_beta")
    if not any(_get(config, key) is not None for key in keys):
        return False
    from library.training.pp.errors import PipelineParallelError
    from networks.lora_anima.energy_eq import EnergyEq
    from networks.registry import resolve_network_spec

    try:
        energy_eq = EnergyEq.from_kwargs(config)
        if not energy_eq.safe_channel_scaling:
            return False
        spec = resolve_network_spec(config)
        energy_eq.validate_options(config, family, spec.module_class)
        if energy_eq.layer_wfrob_power and (
            _loads_family_nf4_weights(config, family)
            or _loads_mixed_nf4_weights(config, family)
            or _inspect_qtip_weights_manifest(config)[0] is not None
        ):
            raise ValueError("lora_layer_wfrob_power requires dense Linear weights (NF4/QTIP detected)")
    except (TypeError, ValueError, PipelineParallelError) as exc:
        out.error("lora_energy_eq_contract", "lora_safe_channel_scaling", str(exc))
        return False
    return True


def _check_qtip_checkpoint_compat(
    out: _CompatBuilder,
    config: Mapping[str, Any] | object,
    spec: ModelFamilySpec | None,
) -> None:
    from library.quantization.training import qtip_jetfire_enabled, qtip_training_errors

    try:
        jetfire = qtip_jetfire_enabled(config)
    except ValueError as exc:
        out.error("invalid_qtip_jetfire", "qtip_jetfire", str(exc))
        return
    manifest, invalid_reason = _inspect_qtip_weights_manifest(config)
    if invalid_reason is not None:
        out.error(
            "qtip_invalid_checkpoint",
            "pretrained_model_name_or_path",
            f"Invalid QTIP 1MAD checkpoint: {invalid_reason}.",
        )
    if manifest is None:
        if not jetfire:
            return
        out.error(
            "qtip_jetfire_requires_qtip_checkpoint",
            "qtip_jetfire",
            "--qtip_jetfire requires a prequantized qtip_1mad_v1 safetensors checkpoint "
            "with a valid QTIP 1MAD manifest. Check --pretrained_model_name_or_path.",
        )
    if spec is None:
        out.error(
            "qtip_unsupported_family",
            "pretrained_model_name_or_path",
            "Missing model family capability spec; refusing pre-quantized QTIP 1MAD training weights.",
        )
        return
    if manifest is not None and manifest["family"] != spec.name:
        out.error(
            "qtip_family_mismatch",
            "pretrained_model_name_or_path",
            f"QTIP 1MAD checkpoint belongs to family={manifest['family']!r}, "
            f"not {spec.name!r}.",
        )
        if not jetfire:
            return
    if not spec.quantization.supports_qtip_runtime:
        out.error(
            "qtip_unsupported_family",
            "pretrained_model_name_or_path",
            f"{spec.display_name} does not support pre-quantized QTIP 1MAD training weights yet.",
        )
        return
    errors = qtip_training_errors(spec.name, config)
    if errors:
        field = "qtip_jetfire" if jetfire else "pretrained_model_name_or_path"
        if str(_get(config, "base_compute", "bf16") or "bf16").strip().lower() != "bf16":
            field = "base_compute"
        elif str(_get(config, "block_swap_transfer_dtype", "bf16") or "bf16").strip().lower() != "bf16":
            field = "block_swap_transfer_dtype"
        out.error(
            "qtip_training_contract",
            field,
            f"{spec.display_name} pre-quantized QTIP 1MAD weights require: "
            + "; ".join(errors) + ".",
        )


def _check_family_base_compute(
    out: _CompatBuilder,
    config: Mapping[str, Any] | object,
    spec: ModelFamilySpec,
    base_compute: str | None,
) -> None:
    if base_compute is None:
        return
    if base_compute not in spec.quantization.runtime_base_compute:
        out.error(
            f"{spec.name}_base_compute",
            "base_compute",
            f"{spec.display_name} has no runtime NF4/ConvRot base quantization; "
            "use base_compute=bf16, w8a8_jetfire, composable_int8, w8a8_fp8 or w8a8_mxfp8 "
            "(pre-quantized mixed-NF4 weights load only with base_compute=bf16).",
        )
    elif (
        str(_get(config, "base_compute", "bf16") or "bf16").strip().lower() != "bf16"
        and (_loads_mixed_nf4_weights(config, spec.name)
             or (base_compute in (*FP8_BASE_RECIPES, "composable_int8")
                 and _loads_family_nf4_weights(config, spec.name)))
    ):
        out.error(
            f"{spec.name}_mixed_nf4_base_compute",
            "base_compute",
            f"{spec.display_name} pre-quantized mixed-NF4 weights require "
            f"base_compute=bf16 and cannot be combined with base_compute={base_compute}.",
        )


def _check_fp8_compat(
    out: _CompatBuilder,
    config: Mapping[str, Any] | object,
    spec: ModelFamilySpec,
    base_compute: str,
    *,
    block_swap_enabled: bool,
    transfer_dtype: str,
    torch_compile: bool,
    pipeline_parallel: bool,
    dit_fusion: str,
    moss_fusion: str,
) -> None:
    from library.ops.fusion_config import (
        dit_triton_fusion_mode,
        effective_moss_fusion_flags,
    )

    def reject(key, detail, *, field=None):
        out.error(f"fp8_{key}", field or key, f"base_compute={base_compute} {detail}.")

    if spec.name not in _FP8_FAMILY_CONTRACTS:
        _check_family_base_compute(out, config, spec, base_compute)
    if str(_get(config, "mixed_precision", "bf16")).strip().lower() != "bf16" or _bool_value(_get(config, "full_fp16")):
        reject("mixed_precision", "requires mixed_precision=bf16 and full_fp16=false")
    if torch_compile:
        reject("torch_compile", "requires torch_compile=false")
    if pipeline_parallel:
        reject("pipeline_parallel", "does not support pipeline_parallel")
    if block_swap_enabled and transfer_dtype != "bf16":
        reject("block_swap_transfer_dtype", "requires block_swap_transfer_dtype=bf16 when swapping blocks")
    if dit_fusion == "off":
        try:
            dit_fusion = dit_triton_fusion_mode()
        except ValueError as exc:
            reject("dit_triton_fusion", str(exc))
            dit_fusion = None
    if dit_fusion and dit_fusion != "off":
        reject("dit_triton_fusion", "requires dit_triton_fusion and DRAGON_DIT_TRITON_FUSION to be off")
    if moss_fusion != "off":
        reject("moss_triton_fusion", "requires moss_triton_fusion=off")
    elif (
        spec.vram_planner is not None
        and spec.vram_planner.planner_forces_eager_fusion_off
        and dit_fusion == "off"
    ):
        try:
            if any(effective_moss_fusion_flags()):
                reject("moss_triton_fusion", "requires MOSS_TRITON_FUSION=off")
        except ValueError as exc:
            reject("moss_triton_fusion", str(exc))
    if _get(config, "nf4_prequantized_path") or _bool_value(_get(config, "nf4_dir1")):
        reject("nf4", "cannot be combined with nf4_prequantized_path or nf4_dir1", field="base_compute")
    if _get(config, "convrot_prequant_path") or _get(config, "convrot_weight_source") == "prequant_checkpoint":
        reject("convrot", "cannot use ConvRot pre-quantized weights", field="base_compute")

    arguments = _get(config, "network_args") or ()
    if isinstance(arguments, Mapping):
        options = arguments
    else:
        options = {}
        for item in arguments:
            key, sep, value = str(item).partition("=")
            if sep:
                options[key.strip().lower()] = value

    def enabled(key):
        return _bool_value(_get(config, key)) or _bool_value(options.get(key))

    if any(enabled(key) for key in ("dora", "dora_wd", "use_dora")):
        reject("dora", "does not support DoRA adapters", field="dora_wd")
    if any(enabled(key) for key in ("train_base", "unfreeze_base", "unfrozen")):
        reject("train_base", "requires frozen DiT base weights")


_JETFIRE_DENSE_REQUIREMENT = (
    "forward_int8_backward_bf16 requires SM80+ for dense BF16 backward, even with FP16 autocast. "
    "On SM75 use --jetfire_mode bidirectional_int8 with --mixed_precision fp16."
)


def jetfire_backward_error(mode: str, capability: tuple[int, int] | None) -> str | None:
    """Match adaptive dispatch: BF16 output promotion cannot enable dense BF16 backward."""
    if mode == "forward_int8_backward_bf16" and capability is not None and capability < (8, 0):
        return f"Jetfire SM{capability[0]}{capability[1]}: {_JETFIRE_DENSE_REQUIREMENT}"
    return None


def _jetfire_arch_warnings(
    capabilities: tuple[tuple[int, int] | None, ...],
) -> Iterator[tuple[str, str]]:
    """Group selected GPUs by dispatch path, including mixed generations."""
    generic, fallback = [], []
    for cap in sorted({cap for cap in capabilities if cap is not None}):
        label = f"SM{cap[0]}{cap[1]}"
        if cap >= (8, 0) and cap != (8, 6):
            generic.append(label)
        elif cap < (7, 5):
            fallback.append(label)
    if generic:
        message = (
            f"{', '.join(generic)}: Jetfire has tuned kernels only for SM75 and SM86. "
            "These GPUs safely use generic SM80+ native CUDA kernels without SM86 S12, "
            "tail-wave splitting or K128 optimizations. Performance is untested on these "
            "architectures. On SM89/SM90+, consider benchmarking native FP8 as well."
        )
        yield "jetfire_arch_unverified_sm80_plus", message
    if fallback:
        message = (
            f"{', '.join(fallback)}: Jetfire cannot use the native SM75/SM86 CUDA cubins "
            "on GPUs below SM75 and automatically falls back to Triton or ATen. "
            "Dense BF16 backward still requires SM80+."
        )
        yield "jetfire_arch_unverified_pre_sm75", message


def jetfire_arch_warning(capability: tuple[int, int] | None) -> tuple[str, str] | None:
    """Return the preflight hint for a single worker's device."""
    return next(_jetfire_arch_warnings((capability,)), None)


def _check_jetfire_compat(
    out: _CompatBuilder,
    config: Mapping[str, Any] | object,
    *,
    active: bool,
    block_swap_enabled: bool,
    transfer_dtype: str,
    torch_compile: bool,
    is_hip: bool = False,
    device_capability: tuple[int, int] | None = None,
    selected_device_capabilities: tuple[tuple[int, int], ...] | None = None,
) -> None:
    for key, choices in (
        ("jetfire_mode", ("bidirectional_int8", "forward_int8_backward_bf16")),
        ("jetfire_scope", ("main_blocks", "mlp", "all")),
        ("jetfire_backward_scale", ("fp32", "e8m0")),
    ):
        value = _get(config, key, choices[0])
        if value not in choices:
            out.error(f"invalid_{key}", key, f"Expected {' | '.join(choices)}, got {value!r}.")
    for key in ("jetfire_stochastic_rounding", "jetfire_fused_nonlinear"):
        value = _get(config, key, False)
        if not isinstance(value, bool):
            out.error(f"invalid_{key}", key, f"Expected a boolean, got {value!r}.")
    for key, default in JETFIRE_DX_CACHE_DEFAULTS.items():
        try:
            normalize_jetfire_dx_cache_option(key, _get(config, key, default))
        except ValueError as exc:
            out.error(f"invalid_{key}", key, str(exc))
    if not active:
        return
    if not is_hip:
        for code, message in _jetfire_arch_warnings(selected_device_capabilities or (device_capability,)):
            out.warning(code, "base_compute", message)
        mode = _get(config, "jetfire_mode", "bidirectional_int8")
        # All selected workers need dense BF16 support. Without a hardware snapshot
        # the worker checks its own resolved accelerator before packing weights.
        capability = min(selected_device_capabilities or (), default=device_capability)
        if _get(config, "jetfire_fused_nonlinear", False) is True and capability is not None and capability < (8, 0):
            out.warning(
                "jetfire_fused_nonlinear_triton", "jetfire_fused_nonlinear",
                f"Jetfire SM{capability[0]}{capability[1]} has no native CUDA BF16 fused nonlinear kernels (SM80+). "
                "Runtime automatically uses Triton fused kernels. For maximum stability or a plain INT8 baseline, "
                "disable --jetfire_fused_nonlinear.",
            )
        error = jetfire_backward_error(mode, capability)
        if error:
            out.error("jetfire_bf16_backward_requires_sm80", "jetfire_mode", error)
        elif mode == "forward_int8_backward_bf16" and capability is None:
            out.info("jetfire_bf16_backward_requires_sm80", "jetfire_mode", _JETFIRE_DENSE_REQUIREMENT)
    if transfer_dtype in {"int8", "int8_linear", "i8"}:
        out.error(
            "jetfire_block_swap_int8_mutex", "block_swap_transfer_dtype",
            "base_compute=w8a8_jetfire is incompatible with block_swap_transfer_dtype=int8. "
            "Use block_swap_transfer_dtype=bf16 with Jetfire.",
        )
    if block_swap_enabled and transfer_dtype in _FP8_TRANSFER_DTYPES:
        out.error(
            "jetfire_block_swap_fp8_mutex", "block_swap_transfer_dtype",
            "FP8 block-swap transfer would alter Jetfire's packed codes and scale bits. "
            "Use block_swap_transfer_dtype=bf16 with Jetfire.",
        )
    if torch_compile:
        out.warning(
            "jetfire_torch_compile", "torch_compile",
            "Jetfire with torch_compile=True is unverified. Use eager mode for the initial run.",
        )


def _check_composable_int8_compat(
    out: _CompatBuilder,
    config: Mapping[str, Any] | object,
    spec: ModelFamilySpec,
    *,
    active: bool,
    block_swap_enabled: bool,
    transfer_dtype: str = "bf16",
    torch_compile: bool,
    pipeline_parallel: bool,
    is_hip: bool = False,
    device_capability: tuple[int, int] | None = None,
    selected_device_capabilities: tuple[tuple[int, int], ...] | None = None,
) -> None:
    for key, choices in (
        ("composable_int8_backend", COMPOSABLE_INT8_BACKENDS),
        ("composable_int8_wt_mode", COMPOSABLE_INT8_WT_MODES),
        ("composable_int8_sr_mode", COMPOSABLE_INT8_SR_MODES),
    ):
        value = _get(config, key, COMPOSABLE_INT8_DEFAULTS[key])
        if value not in choices:
            out.error(f"invalid_{key}", key, f"Expected {' | '.join(choices)}, got {value!r}.")
    for key, choices in (
        ("composable_int8_hadamard_group", COMPOSABLE_INT8_HADAMARD_GROUPS),
        ("composable_int8_group_size", COMPOSABLE_INT8_GROUP_SIZES),
    ):
        value = _get(config, key, COMPOSABLE_INT8_DEFAULTS[key])
        if isinstance(value, bool) or not isinstance(value, int) or value not in choices:
            out.error(f"invalid_{key}", key, f"Expected one of {list(choices)}, got {value!r}.")
    for key in (
        "composable_int8_stochastic_dy",
        "composable_int8_fuse_producers",
        "composable_int8_fuse_lora",
        "composable_int8_async_precompile",
    ):
        value = _get(config, key, COMPOSABLE_INT8_DEFAULTS[key])
        if not isinstance(value, bool):
            out.error(f"invalid_{key}", key, f"Expected a boolean, got {value!r}.")
    try:
        resolve_composable_int8_weight_cache_dir(_get(config, "composable_int8_weight_cache_dir", ""))
    except ValueError as exc:
        out.error("invalid_composable_int8_weight_cache_dir", "composable_int8_weight_cache_dir", str(exc))

    if not active:
        return

    def reject(code_suffix: str, detail: str, *, field: str | None = None) -> None:
        out.error(f"composable_int8_{code_suffix}", field or code_suffix, f"base_compute=composable_int8 {detail}.")

    if spec.name not in _FP8_FAMILY_CONTRACTS:
        _check_family_base_compute(out, config, spec, "composable_int8")
    mixed_precision = str(_get(config, "mixed_precision", "bf16") or "bf16").strip().lower()
    if mixed_precision not in {"bf16", "fp16"}:
        reject("mixed_precision", "requires mixed_precision in ('bf16', 'fp16')")
    if torch_compile:
        reject("torch_compile", "requires torch_compile=false")
    if pipeline_parallel:
        reject("pipeline_parallel", "does not support pipeline_parallel")
    qwen_custom_sample_swap = False
    if spec.name == "qwen_image_2_1":
        sample_swap_mode = str(_get(config, "qwen_sample_swap_mode", "inherit") or "inherit").strip().lower()
        sample_swap_blocks = _get(config, "qwen_sample_blocks_to_swap", 0)
        qwen_custom_sample_swap = (
            sample_swap_mode == "custom"
            and isinstance(sample_swap_blocks, int)
            and not isinstance(sample_swap_blocks, bool)
            and sample_swap_blocks > 0
        )
    swap_transfer_active = block_swap_enabled or qwen_custom_sample_swap
    if transfer_dtype in {"int8", "int8_linear", "i8"}:
        out.error(
            "composable_int8_block_swap_int8_mutex",
            "block_swap_transfer_dtype",
            "base_compute=composable_int8 is incompatible with block_swap_transfer_dtype=int8. "
            "Use block_swap_transfer_dtype=bf16 with Composable INT8.",
        )
    if swap_transfer_active and transfer_dtype in _FP8_TRANSFER_DTYPES:
        out.error(
            "composable_int8_block_swap_fp8_mutex",
            "block_swap_transfer_dtype",
            "FP8 block-swap transfer would alter Composable INT8 packed weights and scale bits. "
            "Use block_swap_transfer_dtype=bf16 with Composable INT8.",
        )
    if _get(config, "nf4_prequantized_path") or _bool_value(_get(config, "nf4_dir1")):
        reject("nf4", "cannot be combined with nf4_prequantized_path or nf4_dir1", field="base_compute")
    if _get(config, "convrot_prequant_path") or _get(config, "convrot_weight_source") == "prequant_checkpoint":
        reject("convrot", "cannot use ConvRot pre-quantized weights", field="base_compute")

    arguments = _get(config, "network_args") or ()
    if isinstance(arguments, Mapping):
        options = arguments
    else:
        options = {}
        for item in arguments:
            key, sep, value = str(item).partition("=")
            if sep:
                options[key.strip().lower()] = value

    def enabled(key: str) -> bool:
        return _bool_value(_get(config, key)) or _bool_value(options.get(key))

    if any(enabled(key) for key in ("dora", "dora_wd", "use_dora")):
        reject("dora", "does not support DoRA adapters", field="dora_wd")
    if any(enabled(key) for key in ("train_base", "unfreeze_base", "unfrozen")):
        reject("train_base", "requires frozen DiT base weights")

    backend = str(_get(config, "composable_int8_backend", "auto") or "auto").strip().lower()
    wt_mode = str(_get(config, "composable_int8_wt_mode", "scratch") or "scratch").strip().lower()
    hadamard_group = _get(config, "composable_int8_hadamard_group", COMPOSABLE_INT8_DEFAULTS["composable_int8_hadamard_group"])
    if hadamard_group in (32, 64) and backend not in {"auto", "triton_rowwise", "cublaslt_int8", "int_mm"}:
        reject(
            "hadamard_backend",
            "Hadamard rotation requires composable_int8_backend in ('auto', 'triton_rowwise', 'cublaslt_int8', 'int_mm')",
            field="composable_int8_hadamard_group",
        )
    if backend == "cublaslt_int8" and wt_mode == "none":
        reject(
            "cublaslt_wt_mode",
            "with composable_int8_backend='cublaslt_int8' requires composable_int8_wt_mode in ('scratch', 'prepacked')",
            field="composable_int8_wt_mode",
        )
    if not is_hip:
        caps = [cap for cap in (selected_device_capabilities or (device_capability,)) if cap is not None]
        if caps:
            min_cap = min(caps)
            if min_cap < (7, 5):
                reject("requires_sm75", f"requires SM75+ CUDA (got SM{min_cap[0]}{min_cap[1]})", field="base_compute")
            elif min_cap < (8, 0):
                if backend in {"triton_rowwise", "triton_groupwise"}:
                    reject(
                        "triton_gemm_requires_sm80",
                        f"with composable_int8_backend={backend!r} requires SM80+ CUDA (got SM{min_cap[0]}{min_cap[1]})",
                        field="composable_int8_backend",
                    )
                elif backend == "auto" and wt_mode == "none":
                    reject(
                        "cublaslt_wt_mode",
                        "on SM75 with composable_int8_backend='auto' requires composable_int8_wt_mode in ('scratch', 'prepacked')",
                        field="composable_int8_wt_mode",
                    )


def _check_block_swap_disk_slab_compat(
    out: _CompatBuilder,
    config: Mapping[str, Any] | object,
    *,
    block_swap_enabled: bool,
    restore_mode: str,
    transfer_dtype: str,
    base_compute: str | None,
    adaptive_precision: str,
) -> None:
    from library.runtime.block_swap_config import (
        normalize_block_swap_disk_evict_page_cache,
        normalize_block_swap_disk_ring_size,
        resolve_block_swap_disk_slab_dir,
    )

    for key, normalize in (
        ("block_swap_disk_ring_size", normalize_block_swap_disk_ring_size),
        ("block_swap_disk_evict_page_cache", normalize_block_swap_disk_evict_page_cache),
    ):
        value = _get(config, key, None)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        try:
            normalize(value)
        except ValueError as exc:
            out.error(f"invalid_{key}", key, str(exc))

    try:
        disk_slab_dir = resolve_block_swap_disk_slab_dir(
            _get(config, "block_swap_disk_slab_dir", None)
        )
    except ValueError as exc:
        out.error("invalid_block_swap_disk_slab_dir", "block_swap_disk_slab_dir", str(exc))
        return

    if not disk_slab_dir:
        return

    if _bool_value(_get(config, "auto_block_swap")) and _get(config, "auto_block_swap_mode") == "dynamic":
        out.error(
            "block_swap_disk_slab_dynamic", "auto_block_swap_mode",
            "Disk slab offloading does not support dynamic auto_block_swap.",
        )

    if not block_swap_enabled:
        out.warning(
            "block_swap_disk_slab_ignored",
            "block_swap_disk_slab_dir",
            "block_swap_disk_slab_dir is set, but blocks_to_swap=0 so disk slab offloading will not activate.",
        )
        return

    if restore_mode != "slab" or adaptive_precision == "fp16_fp32":
        out.error(
            "block_swap_disk_slab_restore_mode",
            "block_swap_restore_mode",
            "block_swap_disk_slab_dir requires block_swap_restore_mode='slab' "
            "(and cannot be used with adaptive_precision='fp16_fp32').",
        )

    if transfer_dtype != "bf16":
        out.error(
            "block_swap_disk_slab_transfer_dtype",
            "block_swap_transfer_dtype",
            "block_swap_disk_slab_dir currently requires block_swap_transfer_dtype='bf16'.",
        )

    if base_compute is not None and base_compute not in {"bf16", "none", "off"}:
        out.warning(
            "block_swap_disk_slab_non_bf16_base",
            "block_swap_disk_slab_dir",
            f"block_swap_disk_slab_dir is running with base_compute={base_compute!r}; "
            "packed non-BF16 / int8 blocks automatically fall back to CPU RAM while uniform BF16 slabs offload to disk.",
        )

    _warn_disk_slab_storage(out, config, disk_slab_dir)


def _warn_disk_slab_storage(out: _CompatBuilder, config: Mapping[str, Any] | object, disk_slab_dir: str) -> None:
    if disk_slab_dir == "source":
        src_path = str(_get(config, "pretrained_model_name_or_path", "") or "").strip()
        if not src_path:
            out.warning(
                "block_swap_disk_slab_experimental",
                "block_swap_disk_slab_dir",
                "block_swap_disk_slab_dir='source' uses zero-write direct pread from "
                "pretrained_model_name_or_path (.safetensors), but no source path is currently set; "
                "requires fast NVMe storage.",
            )
            return
        out.warning(
            "block_swap_disk_slab_experimental",
            "block_swap_disk_slab_dir",
            "Experimental zero-write disk slab mode ('source') streams immutable blocks directly "
            "from source .safetensors via preadv into the pinned ring with zero temp disk writes; "
            "requires fast NVMe storage — SATA SSDs severely bottleneck step throughput.",
        )
        return

    out.warning(
        "block_swap_disk_slab_experimental",
        "block_swap_disk_slab_dir",
        "Experimental disk slab offloading direct-preads matching blocks from source .safetensors first "
        "and lazily writes a temp slab file under block_swap_disk_slab_dir only for fallback blocks; "
        "requires fast NVMe storage — SATA SSDs severely bottleneck step throughput.",
    )
