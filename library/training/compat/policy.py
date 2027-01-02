"""Unverified-combination policy tables, result dataclasses, and config readers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping

from library.models.family_registry import get_model_family_spec

logger = logging.getLogger(__name__)

VALID_SELECTIVE_CHECKPOINTS = {
    "off",
    "adapter_aware",
    "split_attention",
    "every_other",
    "retain_attention",
    "mlp_only",
    "mlp_layer1_only",
    "peak_blocks_adapter_aware",
    "peak_blocks_mlp",
    "peak_blocks_mlp_layer1",
}
#: ``sdpa``/``cudnn``/``cudnn_sdpa`` 与 ``normalize_krea2_attention_mode`` 同口径
#: 都是 ``torch`` 的别名（cli_entry 会把 sdpa 归一成 torch），预检必须放行。
#: 直接由 ``MODEL_FAMILY_REGISTRY`` 派生，消除多轨漂移。
_KREA2_SPEC = get_model_family_spec("krea2_raw")
KREA2_ATTN_MODES = {"", *_KREA2_SPEC.attention.accepted_modes}
KREA2_SELECTIVE_CHECKPOINTS = set(_KREA2_SPEC.quantization.selective_checkpoint_modes)
KREA2_UNSUPPORTED_ADAPTER_FLAGS = (
    "use_ip_adapter",
    "use_easycontrol",
    "use_byg",
    "use_lokr",
    "use_loha",
    "use_glora",
    "use_vera",
    "use_ortho",
    "use_chimera_hydra",
    "use_timestep_mask",
    "add_reft",
    "train_llm_adapter",
)


# ---------------------------------------------------------------------------
# Unverified-combination policy
#
# Classification source: docs/findings/compat_unverified_audit_20261109.md
# (52 ``out.error`` sites -> 77 codes; the two always-false sites are deleted).
# Round-2 refinement (t5 review): the C2/C3 tables are split by *what happens
# when the gate is bypassed*.
#
# * ``strict``: every audited site is an error again (origin/dev behavior,
#               except the intentionally documented whitelist/message fixes).
# * ``warn``  : only the audited C1 codes (implementation exists and takes
#               effect, real-machine acceptance missing) degrade to warnings.
# * ``allow`` : additionally the C2-*ignored* codes (the family never reads the
#               key, so bypassing only makes the flag a no-op) degrade; the
#               C2-raise / C3-raise codes and A/B/mixed input-validation codes
#               stay hard errors under every policy.
#
# A gate that would turn into a downstream raise must never be relaxed by
# ``allow``: that would replace a clear preflight error with a harder-to-debug
# crash later in startup.
# ---------------------------------------------------------------------------

COMPAT_UNVERIFIED_POLICY_KEY = "compat_unverified_policy"
COMPAT_UNVERIFIED_POLICIES = ("strict", "warn", "allow")
DEFAULT_COMPAT_UNVERIFIED_POLICY = "warn"
UNVERIFIED_MARKER = "[unverified 未验证]"
UNWIRED_NOTE = (
    "该键在本族未接线/会被忽略（放行不会改变训练行为，也不会在下游 raise）；"
    "allow 档仅放行这一类无效果开关。"
)

# C1: the implementation path exists and consumes the flag; only the
# real-machine/numeric acceptance is missing.
UNVERIFIED_C1_CODES = frozenset({
    "qwen_image_2_1_mixed_precision",
    "qwen_image_2_1_masked_loss",
    "qwen_image_2_1_loss_type",
    "qwen_image_2_1_weighting_scheme",
    "z_image_loss_type",
    "z_image_flow_shift",
    "z_image_weighting_scheme",
})

# Per-code C1 evidence: why relaxing to a warning is safe (the flag is read).
UNVERIFIED_C1_REASONS = {
    "qwen_image_2_1_mixed_precision": (
        "the qwen torch/sdpa path has no fp16 guard (only flash requires bf16); "
        "qwen fp16 has no accepted real-machine run"
    ),
    "qwen_image_2_1_masked_loss": (
        "the shared masked flow-matching loss applies to qwen's [B,64,H,W] "
        "target; only the data/quality acceptance is missing"
    ),
    "qwen_image_2_1_loss_type": (
        "library/training/losses.py applies l1/huber on the qwen path; only the "
        "official L2 recipe has been accepted"
    ),
    "qwen_image_2_1_weighting_scheme": (
        "library/training/noise_target.py consumes args.weighting_scheme on the "
        "qwen path"
    ),
    "z_image_loss_type": (
        "library/training/losses.py applies l1/huber on the z_image path; only "
        "the official L2 recipe has been accepted"
    ),
    "z_image_flow_shift": (
        "library/models/z_image/family.py feeds args.discrete_flow_shift into "
        "shifted_uniform_sigmas, so non-6.0 values take effect"
    ),
    "z_image_weighting_scheme": (
        "library/training/noise_target.py consumes args.weighting_scheme on the "
        "z_image path"
    ),
}

# C2-ignored: the family never reads the key (or the loader explicitly clears
# the switch), so bypassing the gate leaves training behaviour unchanged. These
# are the only codes ``allow`` may relax.
UNVERIFIED_C2_IGNORED_CODES = frozenset({
    "qwen_image_2_1_base_compute",           # qwen loader does not support runtime NF4/ConvRot
    "qwen_image_2_1_selective_checkpoint",   # selective checkpoint is anima/krea2 only
    "qwen_image_2_1_timestep_sampling",      # qwen uses fixed dynamic-shift sigmas
    "qwen_image_2_1_layer_start",            # no layer-range targeting for qwen
    "qwen_image_2_1_t_min",                  # qwen uses the full sigma range
    "krea2_v100_flash_stability",            # Anima-only diagnostic, never read by krea2
    "z_image_base_compute",                  # Z-Image loader does not support runtime NF4/ConvRot
    "z_image_selective_checkpoint",          # selective checkpoint is anima/krea2 only
    "z_image_layer_range",                   # no layer-range targeting for z_image
    "z_image_timestep_range",                # fixed official scheduler grid
    "z_image_training_sampler",              # sampler is not read on the z_image path
    "z_image_v100_flash_stability",          # Anima-only diagnostic, never read by z_image
    "z_image_timestep_sampling",             # fixed shifted-uniform sigma schedule
})

# C2-raise: no code path *and* bypassing the gate raises later in startup (or
# silently produces an AttributeError inside the loss/preview path). Always an
# error, under every policy.
UNVERIFIED_C2_RAISE_CODES = frozenset({
    "qwen_image_2_1_adaptive_precision",  # adaptive_runtime/training_config.py rejects unsupported family
    "qwen_image_2_1_compile_backend",        # compile.py raises for cudagraphs
    "qwen_image_2_1_compile_mode",           # compile.py accepts only None/default
    "qwen_image_2_1_auto_block_swap",        # capacity.py raises for unknown family
    "qwen_image_2_1_cpu_offload_checkpointing",  # bootstrap enable_gradient_checkpointing(cpu_offload=) TypeError
    "qwen_image_2_1_network_train_unet_only",    # extra_args assert (TE caching)
    "qwen_image_2_1_weighted_captions",      # no encode_tokens_with_weights on qwen
    "qwen_image_2_1_caption_dropout_rate",   # strategy/family raise
    "qwen_image_2_1_preview_text_cache",     # training_preview raises without cached TE
    "qwen_fused_projections_family",         # training_blocks raises
    "qwen_fused_projections_plain_lora",     # training_blocks raises
    "qwen_fused_projections_mixed_precision",  # training_blocks raises
    "qwen_fused_projections_base_compute",   # training_blocks raises
    "qwen_fused_projections_block_swap_transfer_dtype",  # training_blocks raises
    "qwen_fused_projections_gradient_checkpointing",     # training_blocks raises
    "qwen_fused_projections_selective_checkpoint",       # training_blocks raises
    "qwen_fused_projections_cpu_offload_checkpointing",  # training_blocks raises
    "pipeline_parallel_runtime_unavailable",  # pp gate fails closed
    "krea2_compile_inductor_mode",           # dit.py raises
    "krea2_selective_checkpoint",            # dit.py raises
    "z_image_torch_compile",                 # unet.compile_blocks() missing -> AttributeError
    "z_image_checkpoint_offload",            # bootstrap enable_gradient_checkpointing(cpu_offload=) TypeError
    "z_image_weighted_captions",             # no encode_tokens_with_weights on z_image
    "z_image_caption_dropout",               # strategy raises
    "family_plain_lora_only",                # method adapters raise; split per conflict first
})

# C3: runnable, but departs from the official recipe or the VRAM policy, or the
# bypassed gate turns into a runtime raise/TypeError. Always an error.
UNVERIFIED_C3_CODES = frozenset({
    "qwen_image_2_1_block_swap_checkpoint",  # swap without checkpointing exhausts VRAM
    "qwen_nf4_compile_experiment",           # qwen_nf4_compile_policy rejects the config
    "z_image_bf16_only",                     # non-bf16 rejected unless adaptive fp16_fp32 islands or pure fp32
    "block_swap_cpu_offload",                # non-Anima unet.enable_gradient_checkpointing(cpu_offload=) TypeError
    "block_swap_unsloth_offload",            # swap and unsloth offload are mutually exclusive
})

# Kept for readability/tests: the audited C2 set is the union of both classes.
UNVERIFIED_C2_CODES = UNVERIFIED_C2_IGNORED_CODES | UNVERIFIED_C2_RAISE_CODES

# A (semantic conflict / structural), B (input validation) and B+C2 mixed.
# These stay hard errors under every policy; ``allow`` must not turn a typo or
# a silently overridden switch into a warning.
HARD_BLOCK_CODES = frozenset({
    "selective_full_gradient_checkpointing",
    "selective_cpu_offload",
    "selective_unsloth_offload",
    "unsloth_cpu_offload",
    "convrot_block_swap_int8_mutex",
    "block_swap_soft_tokens",
    "block_swap_functional_loss",
    "qwen_image_2_1_attn_mode",
    "qwen_image_2_1_blocks_to_swap",
    "invalid_qwen_saved_projection_blocks",
    "invalid_qwen_projection_budget_mib",
    "invalid_qwen_fused_projections",
    "invalid_selective_checkpoint",
    "invalid_model_family",
    "pipeline_parallel_config",
    "negative_blocks_to_swap",
    "invalid_base_compute",
    "krea2_invalid_attn_mode",
    "z_image_attention_mode",
    "z_image_block_swap_range",
    "auto_block_swap_contract",
    "adaptive_precision_contract",
    "sample_vae_decode_contract",
    "qwen_preview_memory_contract",
    "qwen_saved_projection_contract",
})

# Codes added after the audit by the round-2 review: always hard errors.
EXTRA_HARD_CODES = frozenset({
    # huber/smooth_l1 + huber_schedule=snr raises NotImplementedError because
    # get_noise_scheduler always returns FlowMatchEulerDiscreteScheduler (no
    # alphas_cumprod). CLI default huber_schedule is "snr".
    "loss_type_huber_schedule_unsupported",
    # qwen mixed_precision subconditions that raise regardless of policy.
    "qwen_image_2_1_mixed_precision_flash",
    "qwen_image_2_1_mixed_precision_nf4",
})

# ``allow`` may relax only C2-ignored codes. Unknown/new codes are never relaxed.
RELAXABLE_UNWIRED_CODES = UNVERIFIED_C2_IGNORED_CODES

# Every code that must stay an error under all three policies.
ALWAYS_ERROR_CODES = (
    HARD_BLOCK_CODES
    | UNVERIFIED_C2_RAISE_CODES
    | UNVERIFIED_C3_CODES
    | EXTRA_HARD_CODES
)

_POLICY_ALIASES = {
    "strict": "strict",
    "error": "strict",
    "off": "strict",
    "none": "strict",
    "warn": "warn",
    "warning": "warn",
    "default": "warn",
    "allow": "allow",
    "permissive": "allow",
}


def resolve_unverified_policy(
    config: Mapping[str, Any] | object | None = None,
    override: str | None = None,
) -> tuple[str, str | None]:
    """Resolve the unverified policy from an explicit override or the config.

    Returns ``(policy, invalid_message)``. An explicit keyword wins over the
    ``compat_unverified_policy`` config key; an unknown value falls back to the
    default and reports a message the caller turns into a hard error.
    """

    raw = override if override is not None else _get(config, COMPAT_UNVERIFIED_POLICY_KEY, None)
    if raw is None:
        return DEFAULT_COMPAT_UNVERIFIED_POLICY, None
    text = str(raw).strip().lower()
    if not text:
        return DEFAULT_COMPAT_UNVERIFIED_POLICY, None
    policy = _POLICY_ALIASES.get(text)
    if policy is None:
        return DEFAULT_COMPAT_UNVERIFIED_POLICY, (
            f"unknown {COMPAT_UNVERIFIED_POLICY_KEY}={raw!r}; expected "
            + " | ".join(COMPAT_UNVERIFIED_POLICIES)
            + f" (using {DEFAULT_COMPAT_UNVERIFIED_POLICY!r})"
        )
    return policy, None


@dataclass(frozen=True)
class TrainingCompatIssue:
    code: str
    key: str
    message: str


@dataclass(frozen=True)
class TrainingCompatMutation:
    code: str
    key: str
    value: Any
    message: str


@dataclass(frozen=True)
class TrainingCompatResult:
    errors: tuple[TrainingCompatIssue, ...]
    warnings: tuple[TrainingCompatIssue, ...]
    mutations: tuple[TrainingCompatMutation, ...]
    unverified_policy: str = DEFAULT_COMPAT_UNVERIFIED_POLICY
    # Codes that the policy downgraded from error to warning in this call.
    relaxed: tuple[str, ...] = ()
    #: 非阻断建议（Web 预检渲染为 info）。默认空元组，保持既有调用方兼容。
    infos: tuple[TrainingCompatIssue, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


class _CompatBuilder:
    def __init__(self, unverified_policy: str = DEFAULT_COMPAT_UNVERIFIED_POLICY) -> None:
        self.unverified_policy = unverified_policy
        self.errors: list[TrainingCompatIssue] = []
        self.warnings: list[TrainingCompatIssue] = []
        self.mutations: list[TrainingCompatMutation] = []
        self.relaxed: list[str] = []
        self.infos: list[TrainingCompatIssue] = []

    def error(self, code: str, key: str, message: str) -> None:
        # ``allow`` relaxes only C2-ignored sites (the family never reads the
        # key); raise-class, A/B codes and any code outside the audited tables
        # stay hard errors under every policy.
        if self.unverified_policy == "allow" and code in RELAXABLE_UNWIRED_CODES:
            self.warnings.append(
                TrainingCompatIssue(
                    code,
                    key,
                    f"{UNVERIFIED_MARKER}[allow] {message} {UNWIRED_NOTE}",
                )
            )
            self.relaxed.append(code)
            return
        self.errors.append(TrainingCompatIssue(code, key, message))

    def unverified(self, code: str, key: str, message: str) -> None:
        """Report an audited C1 site: unvalidated but effective implementation.

        ``strict`` keeps the historical verdict (an error) and the audited
        message; ``warn`` (default) and ``allow`` report a warning carrying the
        未验证 marker and the per-code reason.
        """

        reason = UNVERIFIED_C1_REASONS[code]
        if self.unverified_policy == "strict":
            self.errors.append(TrainingCompatIssue(code, key, message))
            return
        self.warnings.append(
            TrainingCompatIssue(
                code,
                key,
                f"{UNVERIFIED_MARKER} {message} Reason: {reason}. "
                "Downgraded to a warning by "
                f"{COMPAT_UNVERIFIED_POLICY_KEY}={self.unverified_policy}; set "
                f"{COMPAT_UNVERIFIED_POLICY_KEY}=strict to reject this combination.",
            )
        )
        self.relaxed.append(code)

    def warning(self, code: str, key: str, message: str) -> None:
        self.warnings.append(TrainingCompatIssue(code, key, message))

    def info(self, code: str, key: str, message: str) -> None:
        self.infos.append(TrainingCompatIssue(code, key, message))

    def mutate(self, code: str, key: str, value: Any, message: str) -> None:
        self.mutations.append(TrainingCompatMutation(code, key, value, message))

    def build(self) -> TrainingCompatResult:
        return TrainingCompatResult(
            errors=tuple(self.errors),
            warnings=tuple(self.warnings),
            mutations=tuple(self.mutations),
            unverified_policy=self.unverified_policy,
            relaxed=tuple(self.relaxed),
            infos=tuple(self.infos),
        )


def _get(config: Mapping[str, Any] | object, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


_COMPAT_CHECKED_KEYS = frozenset({"dit_triton_fusion", "moss_triton_fusion", "moss_compute_profile"})

_NETWORK_ARGS_PROTECTED_KEYS = frozenset({
    "model_family", "network_module", "network_args",
    "torch_compile", "compile_dynamic_seq", "compile_seq_bands",
    "compile_block_scope", "compile_inductor_mode", "dynamo_backend",
    "mixed_precision", "full_fp16", "full_bf16", "adaptive_precision",
    "base_compute", "attn_mode", "blocks_to_swap", "auto_block_swap",
    "gradient_checkpointing", "selective_checkpoint", "cpu_offload_checkpointing",
    "unsloth_offload_checkpointing", "pipeline_parallel",
    "caption_dropout_rate", "weighted_captions", COMPAT_UNVERIFIED_POLICY_KEY,
    "nf4_prequantized_path", "nf4_dir1", "krea2_attn_fp16",
    "jetfire_mode", "jetfire_scope", "jetfire_backward_scale", "jetfire_stochastic_rounding",
    "jetfire_fused_nonlinear",
    "composable_int8_backend", "composable_int8_wt_mode", "composable_int8_hadamard_group",
    "composable_int8_group_size", "composable_int8_stochastic_dy", "composable_int8_sr_mode",
    "composable_int8_fuse_producers", "composable_int8_fuse_lora",
    "composable_int8_weight_cache_dir", "composable_int8_async_precompile",
    "qwen_image_2_1_task", "moss_te_quantization", *_COMPAT_CHECKED_KEYS,
})

_NETWORK_ARGS_EXTRA_KEYS = frozenset({
    "lora_adapter_kind",
    "network_alpha", "network_dim",
    "network_train_text_encoder_only", "network_train_unet_only",
    "pgraft", "use_byg", "use_controlnet", "use_dora",
    "use_easycontrol", "use_ip_adapter", "use_repa",
})


def _with_network_args(config: Mapping[str, Any] | object) -> Mapping[str, Any] | object:
    """Overlay adapter options for preflight without changing trainer settings."""
    if isinstance(config, Mapping):
        values = dict(config)
    else:
        try:
            values = vars(config).copy()
        except TypeError:
            return config
    arguments = values.get("network_args")
    if not isinstance(arguments, (list, tuple)) or not arguments:
        return values

    from networks import all_network_kwargs

    overlay_keys = _NETWORK_ARGS_EXTRA_KEYS.union(all_network_kwargs()) - _NETWORK_ARGS_PROTECTED_KEYS
    for argument in arguments:
        if not isinstance(argument, str) or "=" not in argument:
            continue
        key, value = argument.split("=", 1)
        if key in overlay_keys:
            values[key] = value
    return values


def _bool_value(value: Any, fallback: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return fallback
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", "none", ""}:
        return False
    return fallback


def _int_value(value: Any, fallback: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _float_value(value: Any, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _nested_caption_dropout_enabled(config: Mapping[str, Any] | object) -> bool:
    if not isinstance(config, Mapping):
        return False
    datasets = config.get("datasets")
    if not isinstance(datasets, (list, tuple)):
        return False
    for dataset in datasets:
        if not isinstance(dataset, Mapping):
            continue
        if _float_value(dataset.get("caption_dropout_rate"), 0.0) > 0:
            return True
        subsets = dataset.get("subsets")
        if not isinstance(subsets, (list, tuple)):
            continue
        if any(
            isinstance(subset, Mapping)
            and _float_value(subset.get("caption_dropout_rate"), 0.0) > 0
            for subset in subsets
        ):
            return True
    return False
