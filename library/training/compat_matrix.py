"""Shared training compatibility checks for optimization flags.

Compatibility facade. Submodules live under ``library/training/compat/``:

- ``policy``: unverified-combination tables, result types, value readers
- ``quant_checks``: EnergyEq, QTIP, NF4, FP8, Jetfire, and disk-slab checks
- ``fp16_inner``: pre-Ampere (sm<80) inner FP16 path checks
- ``qwen_contract``: Qwen Image 2.1 training contract checks
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping

from library.config.normalize import FP8_BASE_RECIPES, normalize_base_compute
from library.models.family_registry import (
    ModelFamilySpec,
    get_model_family_spec,
    normalize_registered_family,
)
from library.models.pipeline_parallel import (
    PipelineParallelConfig,
    validate_pipeline_parallel_config,
)
from library.training.compat.fp16_inner import (
    KREA2_ATTENTION_TORCH_ALIASES,
    NATIVE_BF16_TENSOR_CORE_MIN_MAJOR,
    NON_BF16_COMPUTE_PRECISIONS,
    _FP16_ATTENTION_INERT_REASONS,
    _FP16_INNER_PATH_GATES,
    _check_fp16_inner_path_flags,
    _fp16_inner_path_hardware_verdict,
    _fp16_inner_path_issue,
    _krea2_attn_fp16_inert_reason,
    _normalized_capability,
    _normalized_krea2_attention_mode,
)
from library.training.compat.policy import (
    ALWAYS_ERROR_CODES,
    COMPAT_UNVERIFIED_POLICIES,
    COMPAT_UNVERIFIED_POLICY_KEY,
    DEFAULT_COMPAT_UNVERIFIED_POLICY,
    EXTRA_HARD_CODES,
    HARD_BLOCK_CODES,
    KREA2_ATTN_MODES,
    KREA2_SELECTIVE_CHECKPOINTS,
    KREA2_UNSUPPORTED_ADAPTER_FLAGS,
    RELAXABLE_UNWIRED_CODES,
    UNVERIFIED_C1_CODES,
    UNVERIFIED_C1_REASONS,
    UNVERIFIED_C2_CODES,
    UNVERIFIED_C2_IGNORED_CODES,
    UNVERIFIED_C2_RAISE_CODES,
    UNVERIFIED_C3_CODES,
    UNVERIFIED_MARKER,
    UNWIRED_NOTE,
    VALID_SELECTIVE_CHECKPOINTS,
    TrainingCompatIssue,
    TrainingCompatMutation,
    TrainingCompatResult,
    _COMPAT_CHECKED_KEYS,
    _CompatBuilder,
    _KREA2_SPEC,
    _NETWORK_ARGS_EXTRA_KEYS,
    _NETWORK_ARGS_PROTECTED_KEYS,
    _POLICY_ALIASES,
    _bool_value,
    _float_value,
    _get,
    _int_value,
    _nested_caption_dropout_enabled,
    _with_network_args,
    resolve_unverified_policy,
)
from library.training.compat.quant_checks import (
    _check_block_swap_disk_slab_compat,
    _check_energy_eq,
    _check_family_base_compute,
    _check_fp8_compat,
    _check_jetfire_compat,
    _check_qtip_checkpoint_compat,
    _inspect_qtip_weights_manifest,
    _loads_family_nf4_weights,
    _loads_mixed_nf4_weights,
    _warn_disk_slab_storage,
)
from library.training.compat.qwen_contract import _check_qwen_image_2_1_contract

logger = logging.getLogger(__name__)

def check_training_compat(  # guard-ok: preserve established validation ordering; this task adds focused checks only.
    config: Mapping[str, Any] | object,
    *,
    world_size: int | None = None,
    unverified_policy: str | None = None,
    cuda_available: bool | None = None,
    device_capability: tuple[int, int] | None = None,
    selected_device_capabilities: tuple[tuple[int, int], ...] | None = None,
    selection_unresolved: bool = False,
) -> TrainingCompatResult:
    """Validate optimization-flag combinations used by training and Web preflight.

    ``cuda_available`` / ``device_capability`` carry the caller's hardware
    context for the sm<80-only switches (``nf4_dir1`` / ``krea2_attn_fp16``).
    Leaving them ``None`` means "no hardware context": the architecture rule is
    skipped and the runtime ``set_*`` gate still fails closed.

    ``selected_device_capabilities`` is the capability of every GPU the
    training subprocess will actually see (physical ``CUDA_VISIBLE_DEVICES``
    indices); all of them must be sm<80. ``selection_unresolved`` marks a
    selection whose capability could not be resolved, which downgrades the
    architecture rule to a warning instead of a hard block.

    ``unverified_policy`` (or the ``compat_unverified_policy`` config key)
    selects how audited unverified combinations are reported: ``strict``
    (origin/dev behavior), ``warn`` (default; the seven audited C1 codes become
    warnings) or ``allow`` (the audited C2-*ignored* codes become warnings too).
    C2-raise/C3-raise codes, input validation and semantic-conflict codes stay
    errors under every policy.
    """

    policy, policy_error = resolve_unverified_policy(config, unverified_policy)
    out = _CompatBuilder(policy)
    if policy_error is not None:
        out.error(
            "invalid_compat_unverified_policy",
            COMPAT_UNVERIFIED_POLICY_KEY,
            policy_error,
        )
    # huber/smooth_l1 + huber_schedule=snr needs noise_scheduler.alphas_cumprod,
    # but get_noise_scheduler() always returns FlowMatchEulerDiscreteScheduler,
    # so losses.py raises NotImplementedError at the first step. The CLI default
    # for huber_schedule is "snr", so --loss_type huber alone is a hard error.
    loss_type = str(_get(config, "loss_type", "l2") or "l2").strip().lower()
    huber_schedule = str(_get(config, "huber_schedule", "snr") or "snr").strip().lower()
    if loss_type in {"huber", "smooth_l1"} and huber_schedule == "snr":
        out.error(
            "loss_type_huber_schedule_unsupported",
            "huber_schedule",
            f"loss_type={loss_type!r} with huber_schedule='snr' raises "
            "NotImplementedError in library/training/losses.py: the SNR schedule "
            "needs noise_scheduler.alphas_cumprod, which FlowMatchEulerDiscreteScheduler "
            "does not provide. Use huber_schedule='constant' or 'exponential'.",
        )
    from library.quantization.qwen_nf4_compile_policy import qwen_nf4_compile_experiment_errors

    for message in qwen_nf4_compile_experiment_errors(_get(config, "model_family"), config):
        out.error("qwen_nf4_compile_experiment", "qwen_nf4_compile_experiment", message)
    if _get(config, "qwen_nf4_compile_experiment") is True and world_size not in (None, 1):
        out.error("qwen_nf4_compile_experiment", "qwen_nf4_compile_experiment", "single-process training required")
    config = _with_network_args(config)

    from library.training.auto_block_swap.config import configuration_errors

    for message in configuration_errors(config, world_size=world_size or 1):
        out.error("auto_block_swap_contract", "auto_block_swap", message)

    from library.training.adaptive_runtime.training_config import configuration_errors as precision_errors
    for message in precision_errors(config, world_size=world_size or 1):
        out.error("adaptive_precision_contract", "adaptive_precision", message)

    raw_base_compute = _get(config, "base_compute", "bf16")
    try:
        base_compute = normalize_base_compute(raw_base_compute)
    except ValueError:
        base_compute = None

    selective_checkpoint = (
        str(_get(config, "selective_checkpoint", "off") or "off").strip().lower()
    )
    gradient_checkpointing = _bool_value(_get(config, "gradient_checkpointing"), False)
    cpu_offload_checkpointing = _bool_value(
        _get(config, "cpu_offload_checkpointing"), False
    )
    unsloth_offload_checkpointing = _bool_value(
        _get(config, "unsloth_offload_checkpointing"), False
    )
    blocks_to_swap = _int_value(_get(config, "blocks_to_swap"), 0)
    if _bool_value(_get(config, "auto_block_swap"), False):
        blocks_to_swap = 1  # Check enabled-swap contracts before calibration.
    torch_compile = _bool_value(_get(config, "torch_compile"), False)
    use_lokr = _bool_value(_get(config, "use_lokr"), False)
    network_module = str(_get(config, "network_module", "") or "")
    functional_loss_weight = _float_value(_get(config, "functional_loss_weight"), 0.0)
    dynamo_backend = str(_get(config, "dynamo_backend", "") or "")
    compile_inductor_mode = _get(config, "compile_inductor_mode", None)
    raw_family = _get(config, "model_family", None)
    model_family = "anima" if raw_family is None else str(raw_family).strip().lower()
    try:
        canonical_family = normalize_registered_family(
            model_family,
            source="training compatibility model_family",
            allow_aliases=True,
        )
        family_spec = get_model_family_spec(canonical_family)
    except ValueError as exc:
        out.error("invalid_model_family", "model_family", str(exc))
        return out.build()
    from library.training.task_contracts import check_training_task

    check_training_task(out, config, family_spec)
    energy_eq_enabled = _check_energy_eq(out, config, family_spec.name)
    krea2_family = family_spec.name == "krea2_raw"
    z_image_family = family_spec.name == "z_image"
    qwen_image_2_1_family = family_spec.name == "qwen_image_2_1"
    from library.models.qwen_image_2_1.preview_memory import configuration_errors as preview_memory_errors

    for key, message in preview_memory_errors(config, family=family_spec.name):
        code = "sample_vae_decode_contract" if key == "sample_vae_decode" else "qwen_preview_memory_contract"
        out.error(code, key, message)
    fused_projections = str(_get(config, "qwen_fused_projections", "off") or "off").strip().lower()
    saved_blocks = _get(config, "qwen_saved_projection_blocks", 0) or 0
    projection_budget = _get(config, "qwen_projection_budget_mib", 0) or 0
    if not isinstance(saved_blocks, int) or isinstance(saved_blocks, bool) or saved_blocks < 0:
        out.error("invalid_qwen_saved_projection_blocks", "qwen_saved_projection_blocks", "Expected a nonnegative integer")
    if not isinstance(projection_budget, int) or isinstance(projection_budget, bool) or projection_budget < 0:
        out.error("invalid_qwen_projection_budget_mib", "qwen_projection_budget_mib", "Expected a nonnegative integer")
    if isinstance(saved_blocks, int) and isinstance(projection_budget, int) and (
        bool(saved_blocks) != bool(projection_budget) or (saved_blocks > 0 and fused_projections != "all")
    ):
        out.error("qwen_saved_projection_contract", "qwen_saved_projection_blocks", "Saved projections require mode=all, a positive block count and MiB budget")
    if fused_projections not in {"off", "mlp", "qkv", "all"}:
        out.error("invalid_qwen_fused_projections", "qwen_fused_projections", "Expected off, mlp, qkv, or all")
    elif fused_projections != "off":
        if not qwen_image_2_1_family:
            out.error("qwen_fused_projections_family", "qwen_fused_projections", "Projection packing requires qwen_image_2_1")
        elif _bool_value(_get(config, "use_lokr")) or _bool_value(_get(config, "use_loha")):
            out.error("qwen_fused_projections_plain_lora", "qwen_fused_projections", "Projection packing requires plain LoRA; LoKr and LoHa are unsupported")
        for key, active, detail in (
            ("mixed_precision", str(_get(config, "mixed_precision", "bf16") or "bf16").lower() != "bf16", "BF16 mixed precision"),
            ("base_compute", str(_get(config, "base_compute", "bf16") or "bf16").lower() != "bf16", "BF16 base compute"),
            ("block_swap_transfer_dtype", str(_get(config, "block_swap_transfer_dtype", "bf16") or "bf16").lower() != "bf16", "BF16 block-swap transfer"),
            ("gradient_checkpointing", not gradient_checkpointing, "full gradient checkpointing"),
            ("selective_checkpoint", selective_checkpoint != "off", "selective checkpoint off"),
            ("cpu_offload_checkpointing", cpu_offload_checkpointing or unsloth_offload_checkpointing, "checkpoint offload disabled"),
        ):
            if active:
                out.error("qwen_fused_projections_" + key, key, "Experimental projection packing requires " + detail)
    raw_dit_fusion = _get(config, "dit_triton_fusion", "off")
    dit_fusion = "off"
    if raw_dit_fusion != "off":
        from library.ops.fusion_config import (
            dit_triton_fusion_includes_pack,
            normalize_dit_triton_fusion,
        )

        try:
            dit_fusion = normalize_dit_triton_fusion(raw_dit_fusion)
        except ValueError as exc:
            out.error("invalid_dit_triton_fusion", "dit_triton_fusion", str(exc))
    raw_moss_fusion = _get(config, "moss_triton_fusion", "off")
    if raw_moss_fusion is None:
        moss_fusion = "off"
    elif isinstance(raw_moss_fusion, str) and raw_moss_fusion.strip().lower() in {"off", "all", "situ", "norm"}:
        moss_fusion = raw_moss_fusion.strip().lower()
    else:
        out.error(
            "invalid_moss_triton_fusion",
            "moss_triton_fusion",
            f"Expected off | all | situ | norm, got {raw_moss_fusion!r}.",
        )
        moss_fusion = "off"
    if moss_fusion != "off" and family_spec.name != "moss_image":
        out.error(
            "moss_triton_fusion_family",
            "moss_triton_fusion",
            "moss_triton_fusion is only supported when model_family=moss_image.",
        )
    pipeline_parallel_error: ValueError | None = None
    try:
        pipeline_parallel = PipelineParallelConfig.from_config(config).enabled
    except ValueError as exc:
        pipeline_parallel = False
        pipeline_parallel_error = exc
    compile_dynamic_seq = _bool_value(_get(config, "compile_dynamic_seq"), False)
    compile_seq_bands = _bool_value(_get(config, "compile_seq_bands"), False)
    if dit_fusion != "off":
        if torch_compile:
            out.warning(
                "dit_triton_fusion_compile_bypass", "dit_triton_fusion",
                "torch_compile takes precedence and bypasses eager Triton fusion on compiled blocks.",
            )
        qwen_pack_swap_supported = (
            qwen_image_2_1_family
            and base_compute == "bf16"
            and str(_get(config, "block_swap_transfer_dtype", "bf16") or "bf16").lower() == "bf16"
        )
        if (
            dit_triton_fusion_includes_pack(dit_fusion)
            and (blocks_to_swap > 0 or _bool_value(_get(config, "auto_block_swap"), False))
            and not qwen_pack_swap_supported
        ):
            out.warning(
                "dit_triton_fusion_pack_block_swap", "dit_triton_fusion",
                "Projection packing (pack) is skipped or incompatible with block swap; use dit_triton_fusion=auto.",
            )
        moss_override = family_spec.name == "moss_image" and moss_fusion != "off"
        # Anima's GELU has no DiT act counterpart. RoPE and projection packing
        # never compete with an INT8 nonlinear producer.
        subsets = dit_fusion.split(",")
        nonlinear_overlap = (
            dit_fusion in {"auto", "all"} or "norm" in subsets
            or (family_spec.name != "anima" and "act" in subsets)
        )
        if (
            base_compute == "w8a8_jetfire" and _bool_value(_get(config, "jetfire_fused_nonlinear"), False)
            and nonlinear_overlap and not (torch_compile or pipeline_parallel or moss_override)
        ):
            out.warning(
                "dit_triton_fusion_jetfire_fused_overlap", "dit_triton_fusion",
                "Jetfire takes precedence for overlapping norm or activation inputs to INT8 projections. "
                "DiT can still fuse supported residual gates and Q/K rotation.",
            )
        if moss_override:
            out.warning(
                "dit_triton_fusion_moss_overlap", "moss_triton_fusion",
                "moss_triton_fusion overrides dit_triton_fusion on MOSS; set moss_triton_fusion=off to use the shared setting.",
            )
        if pipeline_parallel:
            out.warning(
                "dit_triton_fusion_pipeline_parallel", "dit_triton_fusion",
                "Eager Triton fusion is disabled under distributed/pipeline-parallel runtime.",
            )
    v100_flash_stability = (
        str(_get(config, "v100_flash_stability", "off") or "off").strip().lower()
    )

    if pipeline_parallel_error is not None:
        out.error(
            "pipeline_parallel_config",
            "pipeline_parallel",
            str(pipeline_parallel_error),
        )
    elif pipeline_parallel:
        try:
            validate_pipeline_parallel_config(config, world_size=world_size)
        except ValueError as exc:
            out.error(
                "pipeline_parallel_config",
                "pipeline_parallel",
                str(exc),
            )
        else:
            from library.training.pp.gate import (
                pipeline_parallel_runtime_issue,
                trainer_pp_wired,
            )

            issue = pipeline_parallel_runtime_issue(config, world_size=world_size)
            if issue is not None:
                out.error(issue.code, "pipeline_parallel", issue.message)
            elif trainer_pp_wired(config):
                out.warning(
                    "pipeline_parallel_experimental_runtime",
                    "pipeline_parallel",
                    f"{family_spec.display_name} pipeline_parallel resolves to the "
                    "experimental stage-local PP v0 runtime (2 stages, 1F1B, fp16 "
                    "transaction). It is served by the family's dedicated PP trainer "
                    "session in library.training.pp (train_session dispatches it "
                    "before the accelerate data-parallel path); unwired families keep "
                    "the pp_trainer_path_unavailable refusal instead of silently "
                    "falling back to DDP.",
                )
            else:
                out.warning(
                    "pipeline_parallel_experimental_runtime",
                    "pipeline_parallel",
                    f"{family_spec.display_name} pipeline_parallel resolves to the "
                    "experimental stage-local PP v0 runtime (2 stages, 1F1B, fp16 "
                    "transaction). It is served by library.training.pp, not by the "
                    "Accelerate trainer: the trainer entry refuses a "
                    "pipeline_parallel run with pp_trainer_path_unavailable instead "
                    "of silently falling back to DDP.",
                )

    # Krea-2 gets a family-specific message/mutation below. Avoid emitting a
    # duplicate generic mutation when its fixed-padded gate is the real cause.
    if (
        compile_seq_bands
        and not compile_dynamic_seq
        and family_spec.name == "anima"
    ):
        message = (
            "compile_seq_bands only applies with compile_dynamic_seq; "
            "compile_seq_bands will be disabled."
        )
        out.warning(
            "compile_seq_bands_requires_dynamic_seq",
            "compile_seq_bands",
            message,
        )
        out.mutate(
            "compile_seq_bands_requires_dynamic_seq",
            "compile_seq_bands",
            False,
            message,
        )

    if selective_checkpoint not in VALID_SELECTIVE_CHECKPOINTS:
        out.error(
            "invalid_selective_checkpoint",
            "selective_checkpoint",
            "--selective_checkpoint must be one of: "
            + ", ".join(sorted(VALID_SELECTIVE_CHECKPOINTS)),
        )
    elif selective_checkpoint == "split_attention":
        attention = str(_get(config, "attn_mode", "") or "").strip().lower()
        # These two-stream adapters replace Block.forward and own their checkpoints.
        two_stream = _bool_value(_get(config, "use_easycontrol")) or _bool_value(_get(config, "use_byg"))
        if (canonical_family != "anima" or blocks_to_swap or torch_compile or two_stream
                or attention not in {"torch", "sdpa", "mem_efficient"}):
            out.error(
                "split_attention_contract", "selective_checkpoint",
                "selective_checkpoint=split_attention requires Anima without EasyControl/BYG, "
                "attn_mode=torch/sdpa or mem_efficient, torch_compile=false, blocks_to_swap=0 "
                "and auto_block_swap=false.",
            )

    if family_spec.plain_lora_only:
        adapter_conflicts = []
        network_spec_name = None
        if network_module not in {"", "networks.lora_anima"}:
            adapter_conflicts.append(f"network_module={network_module!r}")
        if family_spec.supported_network_specs is not None:
            from networks.registry import resolve_network_spec

            try:
                network_spec = resolve_network_spec(config)
            except ValueError as exc:
                adapter_conflicts.append(f"network_args ({exc})")
            else:
                network_spec_name = network_spec.name
                if network_spec.name not in family_spec.supported_network_specs:
                    adapter_conflicts.append(f"network_spec={network_spec.name!r}")
        allowed_flags = {"use_lokr", "use_loha"} if qwen_image_2_1_family else set()
        adapter_conflicts.extend(
            flag
            for flag in KREA2_UNSUPPORTED_ADAPTER_FLAGS
            if flag not in allowed_flags
            if _bool_value(_get(config, flag), False)
        )
        qwen_task = str(_get(config, "qwen_image_2_1_task", "t2i") or "t2i").strip().lower()
        if qwen_image_2_1_family and qwen_task == "edit":
            if network_spec_name in {"lokr", "loha"} or any(
                _bool_value(_get(config, flag), False) for flag in ("use_lokr", "use_loha")
            ):
                adapter_conflicts.append("qwen_image_2_1_task=edit requires plain LoRA")
        moe_style = (
            str(_get(config, "use_moe_style", "false") or "false").strip().lower()
        )
        if moe_style not in {"", "0", "false", "none", "off"}:
            adapter_conflicts.append(f"use_moe_style={moe_style!r}")
        if _bool_value(_get(config, "route_per_layer"), False):
            adapter_conflicts.append("route_per_layer")
        router_source = (
            str(_get(config, "router_source", "none") or "none").strip().lower()
        )
        if router_source != "none":
            adapter_conflicts.append(f"router_source={router_source!r}")
        if _bool_value(_get(config, "dora_wd"), False):
            adapter_conflicts.append("dora_wd")
        if _int_value(_get(config, "step_expert_K"), 0) > 1:
            adapter_conflicts.append("step_expert_K")
        if _bool_value(_get(config, "train_adaln"), False):
            adapter_conflicts.append("train_adaln")
        if _int_value(_get(config, "num_registers"), 0) > 0:
            adapter_conflicts.append("num_registers")
        if functional_loss_weight > 0:
            adapter_conflicts.append("functional_loss_weight")
        if adapter_conflicts:
            # krea2_raw sets plain_lora_only=False, so the historical
            # "krea2_plain_lora_only" branch was unreachable dead code.
            spec_labels = (("lora", "plain LoRA"), ("lokr", "LoKr"), ("loha", "LoHa"))
            allowed_specs = family_spec.supported_network_specs or frozenset({"lora"})
            ordered = [label for key, label in spec_labels if key in allowed_specs]
            if len(ordered) > 1:
                allowed_text = ", ".join(ordered[:-1]) + ", or " + ordered[-1]
            else:
                allowed_text = ordered[0] if ordered else "plain LoRA"
            out.error(
                "family_plain_lora_only",
                "network_module",
                f"{family_spec.display_name} training supports only {allowed_text}"
                + "; unsupported: " + ", ".join(adapter_conflicts),
            )

    if family_spec.name == "moss_image":
        from library.training.moss_compat import check_moss_training_contract

        check_moss_training_contract(out, config, energy_eq_enabled=energy_eq_enabled)

    if qwen_image_2_1_family:
        _check_qwen_image_2_1_contract(
            out, config,
            base_compute=base_compute,
            selective_checkpoint=selective_checkpoint,
            blocks_to_swap=blocks_to_swap,
            torch_compile=torch_compile,
            cpu_offload_checkpointing=cpu_offload_checkpointing,
            unsloth_offload_checkpointing=unsloth_offload_checkpointing,
            loads_mixed_nf4_fn=_loads_mixed_nf4_weights,
        )

    if krea2_family:
        krea2_attn_mode = str(_get(config, "attn_mode", "") or "").strip().lower()
        if krea2_attn_mode not in KREA2_ATTN_MODES:
            out.error(
                "krea2_invalid_attn_mode",
                "attn_mode",
                "Krea-2 attn_mode supports torch and flash; sdpa/cudnn/cudnn_sdpa "
                f"are torch aliases; got {krea2_attn_mode!r}.",
            )
        if krea2_attn_mode == "flash" and (
            _float_value(_get(config, "caption_dropout_rate"), 0.0) > 0
            or _nested_caption_dropout_enabled(config)
        ):
            out.error(
                "krea2_flash_caption_dropout",
                "caption_dropout_rate",
                "Krea-2 attn_mode='flash' cannot process empty text sequences from "
                "whole-caption dropout; disable caption_dropout_rate or switch to "
                "attn_mode='torch'.",
            )
        if compile_dynamic_seq:
            message = (
                "Krea-2 compile uses two fixed padded token-family graphs; "
                "compile_dynamic_seq will be disabled."
            )
            out.warning(
                "krea2_compile_dynamic_seq",
                "compile_dynamic_seq",
                message,
            )
            out.mutate(
                "krea2_compile_dynamic_seq",
                "compile_dynamic_seq",
                False,
                message,
            )
        if compile_seq_bands:
            message = (
                "Krea-2 compile uses fixed padded token-family graphs; "
                "compile_seq_bands will be disabled."
            )
            out.warning(
                "krea2_compile_seq_bands",
                "compile_seq_bands",
                message,
            )
            out.mutate(
                "krea2_compile_seq_bands",
                "compile_seq_bands",
                False,
                message,
            )
        normalized_inductor_mode = (
            str(compile_inductor_mode or "default").strip().lower()
        )
        if normalized_inductor_mode != "default":
            out.error(
                "krea2_compile_inductor_mode",
                "compile_inductor_mode",
                "Krea-2 compile supports only compile_inductor_mode=default; "
                f"got {compile_inductor_mode!r}.",
            )
        if selective_checkpoint not in KREA2_SELECTIVE_CHECKPOINTS:
            out.error(
                "krea2_selective_checkpoint",
                "selective_checkpoint",
                "Krea-2 selective_checkpoint supports only off or every_other; "
                f"got {selective_checkpoint!r}.",
            )
        if v100_flash_stability != "off":
            out.error(
                "krea2_v100_flash_stability",
                "v100_flash_stability",
                "v100_flash_stability is Anima-only and must be off for Krea-2.",
            )

    if z_image_family:
        if compile_seq_bands:
            message = (
                "compile_seq_bands is Anima-only; Z-Image does not use "
                "native-flatten dynamic sequence bands, so it will be disabled."
            )
            out.warning(
                "z_image_compile_seq_bands",
                "compile_seq_bands",
                message,
            )
            out.mutate(
                "z_image_compile_seq_bands",
                "compile_seq_bands",
                False,
                message,
            )
        attn_mode = str(_get(config, "attn_mode", "flash") or "flash").strip().lower()
        if attn_mode not in family_spec.attention.accepted_modes or (
            family_spec.attention.forbids_xformers_flag
            and _bool_value(_get(config, "xformers"), False)
        ):
            out.error(
                "z_image_attention_mode",
                "attn_mode",
                "Z-Image supports attn_mode=torch, sdpa and native (sdpa/native "
                "are torch aliases) plus flash; xformers must be disabled.",
            )
        mixed_precision = (
            str(_get(config, "mixed_precision", "bf16") or "bf16").strip().lower()
        )
        from library.training.adaptive_runtime.training_config import islands_enabled
        adaptive_islands = islands_enabled(config)
        if mixed_precision != "bf16" and not (
            (adaptive_islands and mixed_precision == "fp16" or mixed_precision == "no")
            and attn_mode in {"torch", "sdpa", "native"}
        ):
            out.error(
                "z_image_bf16_only",
                "mixed_precision",
                "Z-Image v1 is validated with mixed_precision=bf16; adaptive "
                "FP16/FP32 or pure FP32 paths require torch/sdpa attention.",
            )
        _check_family_base_compute(out, config, family_spec, base_compute)
        if torch_compile:
            out.error(
                "z_image_torch_compile",
                "torch_compile",
                "Z-Image torch.compile has not been validated; keep torch_compile=false.",
            )
        max_z_swap = family_spec.topology.max_blocks_to_swap
        if blocks_to_swap > max_z_swap:
            out.error(
                "z_image_block_swap_range",
                "blocks_to_swap",
                f"Z-Image has {family_spec.topology.default_num_blocks} main layers and "
                "requires at least two resident layers; "
                f"use blocks_to_swap between 0 and {max_z_swap}.",
            )
        if selective_checkpoint != "off":
            out.error(
                "z_image_selective_checkpoint",
                "selective_checkpoint",
                "Z-Image v1 supports full gradient checkpointing only.",
            )
        if cpu_offload_checkpointing or unsloth_offload_checkpointing:
            out.error(
                "z_image_checkpoint_offload",
                "gradient_checkpointing",
                "Z-Image v1 does not support CPU/Unsloth activation offload.",
            )
        if (
            _get(config, "layer_start") is not None
            or _get(config, "layer_end") is not None
        ):
            out.error(
                "z_image_layer_range",
                "layer_start",
                "Z-Image layer_start/layer_end is not implemented for layers.N and "
                "refiner blocks; remove the layer range.",
            )
        if _bool_value(_get(config, "weighted_captions"), False):
            out.error(
                "z_image_weighted_captions",
                "weighted_captions",
                "Z-Image weighted captions are not implemented in v1.",
            )
        loss_type = str(_get(config, "loss_type", "l2") or "l2").strip().lower()
        if loss_type != "l2":
            out.unverified(
                "z_image_loss_type",
                "loss_type",
                "Z-Image official recipe uses the L2 flow-matching loss only.",
            )
        if _get(config, "t_min") is not None or _get(config, "t_max") is not None:
            out.error(
                "z_image_timestep_range",
                "t_min",
                "Z-Image v1 samples the complete official scheduler grid; "
                "t_min/t_max are not supported.",
            )
        sampler = str(_get(config, "sampler", "default") or "default").strip().lower()
        if sampler != "default":
            out.error(
                "z_image_training_sampler",
                "sampler",
                "Z-Image v1 supports only the official default training sampler.",
            )
        if v100_flash_stability != "off":
            out.error(
                "z_image_v100_flash_stability",
                "v100_flash_stability",
                "v100_flash_stability is Anima-only and must be off for Z-Image.",
            )
        flow_shift = _float_value(_get(config, "discrete_flow_shift"), 6.0)
        if abs(flow_shift - 6.0) > 1e-7:
            out.unverified(
                "z_image_flow_shift",
                "discrete_flow_shift",
                "Z-Image official recipe uses discrete_flow_shift=6.0.",
            )
        timestep_sampling = (
            str(_get(config, "timestep_sampling", "uniform") or "uniform")
            .strip()
            .lower()
        )
        if timestep_sampling != "uniform":
            out.error(
                "z_image_timestep_sampling",
                "timestep_sampling",
                "Z-Image v1 uses the official shifted-uniform sigma schedule.",
            )
        weighting_scheme = (
            str(_get(config, "weighting_scheme", "none") or "none").strip().lower()
        )
        if weighting_scheme != "none":
            out.unverified(
                "z_image_weighting_scheme",
                "weighting_scheme",
                "Z-Image official recipe uses weighting_scheme=none.",
            )
        caption_dropout_rate = _float_value(_get(config, "caption_dropout_rate"), 0.0)
        if caption_dropout_rate > 0 or _nested_caption_dropout_enabled(config):
            out.error(
                "z_image_caption_dropout",
                "caption_dropout_rate",
                "Z-Image caption dropout requires cached empty-prompt embeddings and "
                "is not supported in v1.",
            )

    if blocks_to_swap < 0:
        out.error(
            "negative_blocks_to_swap",
            "blocks_to_swap",
            "blocks_to_swap must be greater than or equal to 0.",
        )

    block_swap_enabled = blocks_to_swap > 0
    selective_enabled = selective_checkpoint != "off"

    if selective_enabled and gradient_checkpointing:
        out.error(
            "selective_full_gradient_checkpointing",
            "gradient_checkpointing",
            "--selective_checkpoint is a selective DiT checkpoint mode; "
            "do not combine it with full --gradient_checkpointing.",
        )
    if selective_enabled and cpu_offload_checkpointing:
        out.error(
            "selective_cpu_offload",
            "cpu_offload_checkpointing",
            "--selective_checkpoint does not support CPU activation offload.",
        )
    if selective_enabled and unsloth_offload_checkpointing:
        out.error(
            "selective_unsloth_offload",
            "unsloth_offload_checkpointing",
            "--selective_checkpoint cannot be combined with "
            "--unsloth_offload_checkpointing.",
        )

    if block_swap_enabled and cpu_offload_checkpointing:
        out.error(
            "block_swap_cpu_offload",
            "cpu_offload_checkpointing",
            "blocks_to_swap supports standard gradient_checkpointing, but is "
            "not supported with cpu_offload_checkpointing",
        )

    if unsloth_offload_checkpointing:
        if not gradient_checkpointing and not selective_enabled:
            out.warning(
                "unsloth_enables_gradient_checkpointing",
                "gradient_checkpointing",
                "unsloth_offload_checkpointing is enabled, so gradient_checkpointing is also enabled",
            )
            out.mutate(
                "unsloth_enables_gradient_checkpointing",
                "gradient_checkpointing",
                True,
                "unsloth_offload_checkpointing is enabled, so gradient_checkpointing is also enabled",
            )
        if cpu_offload_checkpointing:
            out.error(
                "unsloth_cpu_offload",
                "cpu_offload_checkpointing",
                "Cannot use both --unsloth_offload_checkpointing and --cpu_offload_checkpointing",
            )
        if block_swap_enabled:
            out.error(
                "block_swap_unsloth_offload",
                "unsloth_offload_checkpointing",
                "blocks_to_swap supports standard gradient_checkpointing, but is "
                "not supported with unsloth_offload_checkpointing",
            )

    if cpu_offload_checkpointing and not gradient_checkpointing:
        out.warning(
            "cpu_offload_without_gradient_checkpointing",
            "cpu_offload_checkpointing",
            "cpu_offload_checkpointing only affects activation checkpointing; "
            "enable gradient_checkpointing or disable cpu_offload_checkpointing.",
        )

    if use_lokr and gradient_checkpointing and torch_compile:
        out.warning(
            "lokr_full_checkpoint_compile",
            "torch_compile",
            "LoKr with full gradient_checkpointing under torch_compile is "
            "experimental. Training keeps torch_compile enabled, pins larger "
            "Dynamo graph budgets, and traces the factorized LoKr forward "
            "in-graph; blocks_to_swap remains independent.",
        )

    block_swap_transfer_dtype = (
        str(_get(config, "block_swap_transfer_dtype", "bf16") or "bf16").strip().lower()
    )
    if block_swap_transfer_dtype == "bfloat16":
        block_swap_transfer_dtype = "bf16"
    raw_restore_mode = str(_get(config, "block_swap_restore_mode", "slab") or "slab").strip().lower()
    block_swap_restore_mode = "foreach" if raw_restore_mode in {"default", "loop"} else raw_restore_mode
    adaptive_precision = str(_get(config, "adaptive_precision", "off") or "off").strip().lower()
    convrot_active = base_compute in {"w8a16_convrot", "w8a8_convrot"}
    nf4_active = base_compute == "nf4"
    if base_compute in FP8_BASE_RECIPES:
        _check_fp8_compat(
            out, config, family_spec, base_compute,
            block_swap_enabled=block_swap_enabled, transfer_dtype=block_swap_transfer_dtype,
            torch_compile=torch_compile, pipeline_parallel=pipeline_parallel,
            dit_fusion=dit_fusion, moss_fusion=moss_fusion,
        )
    _check_jetfire_compat(
        out, config, active=base_compute == "w8a8_jetfire",
        block_swap_enabled=block_swap_enabled, transfer_dtype=block_swap_transfer_dtype,
        torch_compile=torch_compile,
    )
    _check_block_swap_disk_slab_compat(
        out,
        config,
        block_swap_enabled=block_swap_enabled,
        restore_mode=block_swap_restore_mode,
        transfer_dtype=block_swap_transfer_dtype,
        base_compute=base_compute,
        adaptive_precision=adaptive_precision,
    )
    _check_qtip_checkpoint_compat(out, config, family_spec)
    if family_spec.name == "anima" and nf4_active:
        out.error(
            "anima_base_compute_nf4",
            "base_compute",
            "Anima does not support generic base_compute='nf4'; "
            "pre-quantized mixed-NF4 weights load under base_compute='bf16'.",
        )
    if convrot_active and block_swap_transfer_dtype in {"int8", "int8_linear", "i8"}:
        out.error(
            "convrot_block_swap_int8_mutex",
            "base_compute",
            "base_compute ConvRot paths are mutually exclusive with "
            "block_swap_transfer_dtype=int8 (double dequant / confused semantics). "
            "Use block_swap_transfer_dtype=bf16 when enabling ConvRot.",
        )
    # NF4 与 ConvRot 的真实互斥由 base_compute 单值枚举保证: convrot_active 与
    # nf4_active 都从同一个 base_compute 字符串派生, 因此历史上那条
    # "nf4 + ConvRot" 互斥检查恒假, 已删除 (审计文档 §8/§9).
    # NF4 × block_swap 已验证通过 (方向 A: deepcopy master + Params4bit.to() 整体
    # 搬运, offloading.py isinstance 分流不碰 bf16/int8/fp8 路径). 端到端探针
    # (probe_nf4_blockswap.py, PG199, 1024, swap=4, 30 步): host RAM 18.18GB
    # (bf16 路径 22.64GB master 单项超它曾在 62GB 机宕机), GPU 10.26GB, loss
    # 0.0084->0.0017 单调下降, LoRA grad 非零, DiT frozen 不变. 保留 warning:
    # NF4 block swap 主战场是 host RAM (master 5.66GB) 而非 GPU, 提醒用户关注
    # pinned master 内存预算.
    if nf4_active and block_swap_enabled:
        out.warning(
            "nf4_block_swap_host_ram",
            "base_compute",
            "base_compute=nf4 + blocks_to_swap verified (offloader NF4 path "
            "via Params4bit integral transport, end-to-end probe green). "
            "Main constraint is host RAM: pinned NF4 masters ~5.7GB (bf16 "
            "path 22.64GB), watch pinned-master memory budget on low-RAM hosts.",
        )
    # nf4_prequantized_path: 只在 base_compute=nf4 时生效. 给了路径但 base_compute
    # 不是 nf4 → 路径被静默忽略, 提醒用户 (常见于从 NF4 配置切回 bf16 忘删路径).
    nf4_path = _get(config, "nf4_prequantized_path", None)
    if nf4_path and not nf4_active:
        out.warning(
            "nf4_path_ignored",
            "nf4_prequantized_path",
            "--nf4_prequantized_path only takes effect with --base_compute nf4; "
            "ignored under current base_compute. Drop the path or switch to nf4.",
        )
    # nf4_dir1 / krea2_attn_fp16: 两个"无原生 bf16 tensor core"内层 fp16 开关.
    # 架构 blocker、忽略提示与 sm70/sm75 双开建议统一在 helper 内处理, 条件与
    # set_dir1_enabled / set_krea2_attn_fp16 的运行时抛错严格对齐.
    _check_fp16_inner_path_flags(
        out,
        config,
        family_name=family_spec.name,
        nf4_active=nf4_active,
        cuda_available=cuda_available,
        device_capability=device_capability,
        selected_device_capabilities=selected_device_capabilities,
        selection_unresolved=selection_unresolved,
    )
    if base_compute is None:
        unknown_base_compute = str(raw_base_compute or "bf16").strip().lower()
        out.error(
            "invalid_base_compute",
            "base_compute",
            f"unknown base_compute={unknown_base_compute!r}; expected bf16 | fp16 | "
            "none | off | w8a16_convrot | w8a8_convrot | w8a16 | w8a8 | nf4 | w8a8_jetfire | jetfire | "
            "blockint8 | block_int8 | w8a8_fp8 | fp8 | w8a8_mxfp8 | mxfp8",
        )

    # ConvRot on attention linears + flash + torch.compile can materialize
    # float32 Q/K/V into FlashAttention (FA only accepts fp16/bf16). The
    # dispatcher now hard-casts at the flash entry, so this is informational
    # rather than a hard block — still surface so operators know the combo is
    # on the known-risk path.
    attn_mode = str(_get(config, "attn_mode", "") or "").strip().lower()
    convrot_scope = str(_get(config, "convrot_scope", "mlp") or "mlp").strip().lower()
    convrot_touches_attn = False
    if convrot_active:
        scope_tokens = {
            item.strip() for item in convrot_scope.split(",") if item.strip()
        }
        attn_scope_tokens = {
            "all",
            "attention",
            "attn",
            "self",
            "self_attn",
            "self_attn_qkv",
            "self_qkv",
            "self_attn_out",
            "self_out",
            "cross",
            "cross_attn",
            "cross_attn_q",
            "cross_q",
            "cross_attn_kv",
            "cross_kv",
            "cross_attn_out",
            "cross_out",
            "attention_out",
            "attn_out",
        }
        convrot_touches_attn = bool(scope_tokens & attn_scope_tokens)
    if (
        convrot_active
        and convrot_touches_attn
        and attn_mode in {"flash", "flash4"}
        and torch_compile
    ):
        out.warning(
            "convrot_attn_flash_compile_dtype",
            "base_compute",
            "base_compute ConvRot with convrot_scope covering attention "
            f"({convrot_scope!r}) + attn_mode={attn_mode!r} + torch_compile can "
            "materialize float32 Q/K/V; FlashAttention only accepts fp16/bf16. "
            "The flash dispatcher hard-casts at entry as a safety net. Prefer "
            "convrot_scope=mlp to avoid the cast tax if attention quant is not required.",
        )

    if block_swap_enabled:
        if torch_compile and dynamo_backend == "cudagraphs":
            out.warning(
                "block_swap_cudagraphs_disable_compile",
                "torch_compile",
                "blocks_to_swap moves DiT block weights between CPU/GPU, "
                "so dynamo_backend='cudagraphs' is unsafe. Disabling torch_compile.",
            )
            out.mutate(
                "block_swap_cudagraphs_disable_compile",
                "torch_compile",
                False,
                "blocks_to_swap moves DiT block weights between CPU/GPU, "
                "so dynamo_backend='cudagraphs' is unsafe. Disabling torch_compile.",
            )
            torch_compile = False

        if torch_compile and compile_inductor_mode in {
            "reduce-overhead",
            "max-autotune",
        }:
            safe_mode = (
                "max-autotune-no-cudagraphs"
                if compile_inductor_mode == "max-autotune"
                else None
            )
            out.warning(
                "block_swap_compile_mode_cudagraphs",
                "compile_inductor_mode",
                "blocks_to_swap is incompatible with Inductor CUDAGraph modes "
                f"({compile_inductor_mode!r}); using {safe_mode or 'default'} mode instead.",
            )
            out.mutate(
                "block_swap_compile_mode_cudagraphs",
                "compile_inductor_mode",
                safe_mode,
                "blocks_to_swap is incompatible with Inductor CUDAGraph modes "
                f"({compile_inductor_mode!r}); using {safe_mode or 'default'} mode instead.",
            )

        if network_module == "networks.methods.soft_tokens":
            out.error(
                "block_swap_soft_tokens",
                "blocks_to_swap",
                "blocks_to_swap is not supported with soft_tokens. "
                "Keep blocks_to_swap=0 for this multi-forward method.",
            )
        if functional_loss_weight > 0.0:
            out.error(
                "block_swap_functional_loss",
                "blocks_to_swap",
                "blocks_to_swap is not supported with functional_loss_weight > 0. "
                "Disable block swap for postfix/functional multi-forward training.",
            )

    result = out.build()
    if result.relaxed:
        # One summary line per check so the training bootstrap path (which only
        # raises on errors) cannot silently drop the relaxed-combination record.
        logger.warning(
            "compat_unverified_policy=%s relaxed: %s",
            result.unverified_policy,
            sorted(result.relaxed),
        )
    return result


def apply_training_compat_mutations(
    target: Mapping[str, Any] | object,
    result: TrainingCompatResult,
) -> None:
    """Apply suggested mutations and stamp the policy record on *target*.

    The stamp keeps ``compat_unverified_policy`` and the actual relaxed code
    list (``compat_unverified_relaxed``) on the training args so metadata can
    record which unverified combinations a run actually used.
    """

    for mutation in result.mutations:
        if isinstance(target, dict):
            target[mutation.key] = mutation.value
        else:
            setattr(target, mutation.key, mutation.value)
    stamped = {
        COMPAT_UNVERIFIED_POLICY_KEY: result.unverified_policy,
        "compat_unverified_relaxed": sorted(set(result.relaxed)),
    }
    for key, value in stamped.items():
        if isinstance(target, dict):
            target[key] = value
        else:
            setattr(target, key, value)
