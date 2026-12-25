"""Shared training compatibility checks for optimization flags.

The helpers here are pure decision functions: they inspect a mapping/object and
return errors, warnings, and suggested mutations. CLI and Web preflight consume
the same rules without importing each other. The single side effect is one
summary log line when the unverified policy downgraded codes (see
``check_training_compat``), so the training bootstrap path cannot silently drop
the relaxed-combination record.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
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


logger = logging.getLogger(__name__)


VALID_SELECTIVE_CHECKPOINTS = {
    "off",
    "adapter_aware",
    "split_attention",
    "every_other",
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
#: sm>=80 有原生 BF16 Tensor Core。``nf4_dir1`` / ``krea2_attn_fp16`` 只服务
#: sm<80（sm70 V100、sm75 2080Ti/T4），与 ``set_dir1_enabled`` /
#: ``set_krea2_attn_fp16`` 的运行时抛错条件一一对应。
NATIVE_BF16_TENSOR_CORE_MIN_MAJOR = 8
#: 两个"内层 fp16"实验开关的运行时门禁文案；preflight 只复用这里的判断。
#: ``nf4_dir1`` 无 CUDA 时运行时直接抛 RuntimeError（error）；``krea2_attn_fp16``
#: 无 CUDA 时只是把全局 flag 置真后空转（runtime gate 不抛），故 preflight 只给
#: warning，避免把「Web 进程看不到 CUDA」误判成训练会崩。架构读不到时两者都只
#: 给 warning（无法证明 sm70/sm75，运行时门禁仍然在 set_* 处 fail-closed）。
_FP16_INNER_PATH_GATES: dict[str, dict[str, str]] = {
    "nf4_dir1": {
        "no_cuda": "set_dir1_enabled(True) raises RuntimeError without a CUDA device",
        "no_cuda_severity": "error",
        "newer_arch": "set_dir1_enabled(True) raises ValueError",
    },
    "krea2_attn_fp16": {
        "no_cuda": (
            "set_krea2_attn_fp16(True) only sets the global flag and is a no-op "
            "without CUDA"
        ),
        "no_cuda_severity": "warning",
        "newer_arch": "set_krea2_attn_fp16(True) raises ValueError",
    },
}
#: ``attn_mode`` 与 cli_entry / normalize_krea2_attention_mode 同口径的别名。
KREA2_ATTENTION_TORCH_ALIASES = dict(_KREA2_SPEC.attention.mode_aliases)
#: 让 ``krea2_attn_fp16`` 空转的非 bf16 计算精度（q.dtype != bfloat16）。
NON_BF16_COMPUTE_PRECISIONS = {"fp16", "no", "fp32"}
#: 会触发第 5 类告警的 inert 原因集合（flash 死开关 / 非 bf16 compute）。
_FP16_ATTENTION_INERT_REASONS = frozenset(
    {"flash"} | {f"compute={item}" for item in NON_BF16_COMPUTE_PRECISIONS}
)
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


_COMPAT_CHECKED_KEYS = frozenset({"dit_triton_fusion", "moss_triton_fusion"})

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
    if not path or family not in {"anima", "krea2_raw"}:
        return False
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(Path(path).expanduser()), framework="np") as checkpoint:
            metadata = checkpoint.metadata() or {}
        return "anima.mixed_nf4.manifest" in metadata or metadata.get("krea2_nf4_format") == "krea2_raw_nf4"
    except (OSError, ValueError, SafetensorError):
        return False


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
    spec: ModelFamilySpec,
) -> None:
    manifest, invalid_reason = _inspect_qtip_weights_manifest(config)
    if invalid_reason is not None:
        out.error(
            "qtip_invalid_checkpoint",
            "pretrained_model_name_or_path",
            f"Invalid QTIP 1MAD checkpoint: {invalid_reason}.",
        )
        return
    if manifest is None:
        return
    if manifest["family"] != spec.name:
        out.error(
            "qtip_family_mismatch",
            "pretrained_model_name_or_path",
            f"QTIP 1MAD checkpoint belongs to family={manifest['family']!r}, "
            f"not {spec.name!r}.",
        )
        return
    from library.quantization.qtip_format import QTIP_RUNTIME_FAMILIES
    from library.quantization.training import qtip_training_errors

    if spec.name not in QTIP_RUNTIME_FAMILIES:
        out.error(
            "qtip_unsupported_family",
            "pretrained_model_name_or_path",
            f"{spec.display_name} does not support pre-quantized QTIP 1MAD training weights yet.",
        )
        return
    errors = qtip_training_errors(spec.name, config)
    if errors:
        field = (
            "block_swap_transfer_dtype"
            if str(_get(config, "base_compute", "bf16") or "bf16").strip().lower() == "bf16"
            and str(_get(config, "block_swap_transfer_dtype", "bf16") or "bf16").strip().lower() != "bf16"
            else (
                "base_compute"
                if str(_get(config, "base_compute", "bf16") or "bf16").strip().lower() != "bf16"
                else "pretrained_model_name_or_path"
            )
        )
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
            "use base_compute=bf16, w8a8_jetfire, w8a8_fp8 or w8a8_mxfp8 (pre-quantized "
            "mixed-NF4 weights load only with base_compute=bf16).",
        )
    elif (
        str(_get(config, "base_compute", "bf16") or "bf16").strip().lower() != "bf16"
        and (_loads_mixed_nf4_weights(config, spec.name)
             or (base_compute in FP8_BASE_RECIPES and _loads_family_nf4_weights(config, spec.name)))
    ):
        out.error(
            f"{spec.name}_mixed_nf4_base_compute",
            "base_compute",
            f"{spec.display_name} pre-quantized mixed-NF4 weights require "
            f"base_compute=bf16 and cannot be combined with base_compute={base_compute}.",
        )


def _normalized_capability(value: Any) -> tuple[int, int] | None:
    if value is None:
        return None
    try:
        major, minor = value
        return int(major), int(minor)
    except (TypeError, ValueError):
        return None


def _fp16_inner_path_hardware_verdict(
    *,
    cuda_available: bool | None,
    capability: tuple[int, int] | None,
    selected_capabilities: tuple[tuple[int, int], ...],
    selection_unresolved: bool,
) -> tuple[str, tuple[int, int] | None]:
    """Collapse the caller's hardware context into one verdict.

    ``selected_capabilities`` describes every GPU the training subprocess will
    actually see (physical ``CUDA_VISIBLE_DEVICES`` indices). All of them must
    be sm<80; one sm80+ device is enough to make the switch raise at runtime.
    """
    if selected_capabilities:
        offending = [
            item
            for item in selected_capabilities
            if item[0] >= NATIVE_BF16_TENSOR_CORE_MIN_MAJOR
        ]
        if offending:
            return "newer_arch", offending[0]
        if selection_unresolved:
            # 白名单里还有设备没解析出来：已知的都是 sm<80，但不能证明全部，
            # 按「无法确认」降级为 warning，而不是假装放行。
            return "unresolved", selected_capabilities[0]
        return "ok", selected_capabilities[0]
    if selection_unresolved:
        return "unresolved", None
    if cuda_available is None and capability is None:
        return "unknown_context", None
    if cuda_available is False:
        return "no_cuda", None
    if capability is None:
        return "unresolved", None
    if capability[0] >= NATIVE_BF16_TENSOR_CORE_MIN_MAJOR:
        return "newer_arch", capability
    return "ok", capability


def _fp16_inner_path_issue(
    flag: str,
    verdict: str,
    offending: tuple[int, int] | None,
    *,
    selected_capabilities: tuple[tuple[int, int], ...] = (),
) -> tuple[bool, TrainingCompatIssue] | None:
    """Build the issue for one switch; ``(severity_is_error, issue)`` or ``None``.

    Severity mirrors the runtime gate: sm80+ raises for both switches, a missing
    CUDA device raises only for ``nf4_dir1`` and is a silent no-op for
    ``krea2_attn_fp16``, and an unreadable architecture is never a hard block
    because the runtime gate still fails closed on its own.
    """
    if verdict == "ok" or verdict == "unknown_context":
        return None
    gates = _FP16_INNER_PATH_GATES[flag]
    if verdict == "newer_arch":
        major, minor = offending or (0, 0)
        if selected_capabilities:
            device_detail = "selected device(s) " + ", ".join(
                f"sm{item[0]}{item[1]}" for item in selected_capabilities
            )
        else:
            device_detail = f"detected device sm{major}{minor}"
        return True, TrainingCompatIssue(
            f"{flag}_requires_pre_ampere",
            flag,
            f"--{flag} only targets sm70/sm75 devices (V100 / 2080Ti / T4) "
            f"without native BF16 tensor cores; {device_detail} already runs "
            f"BF16 on tensor cores and {gates['newer_arch']}. Training start is "
            "blocked instead of silently downgrading; keep the flag off on sm80+ "
            "to use native BF16.",
        )
    if verdict == "no_cuda":
        severity_is_error = gates["no_cuda_severity"] == "error"
        return severity_is_error, TrainingCompatIssue(
            f"{flag}_requires_cuda",
            flag,
            f"--{flag} only targets sm70/sm75 devices (V100 / 2080Ti / T4) "
            f"without native BF16 tensor cores and needs a CUDA device; "
            f"{gates['no_cuda']}. "
            + (
                "Training start is blocked instead of silently downgrading; "
                "keep the flag off."
                if severity_is_error
                else "Preflight cannot give the switch its SDPA kernels, so "
                "treat it as disabled; the runtime flag stays a silent no-op."
            ),
        )
    return False, TrainingCompatIssue(
        f"{flag}_architecture_unknown",
        flag,
        f"--{flag} could not confirm a sm70/sm75 device: the compute capability "
        "of the training device could not be resolved. Preflight keeps going "
        "with a warning; the runtime set_* gate still fails closed if the "
        "device turns out to be sm80+.",
    )


def _normalized_krea2_attention_mode(config: Mapping[str, Any] | object) -> str:
    """Normalize ``attn_mode`` the same way the runtime does (aliases → torch)."""
    raw_mode = str(_get(config, "attn_mode", "") or "").strip().lower()
    return KREA2_ATTENTION_TORCH_ALIASES.get(
        raw_mode.replace("-", "_"), raw_mode
    )


def _krea2_attn_fp16_inert_reason(config: Mapping[str, Any] | object) -> str | None:
    """Return why ``krea2_attn_fp16`` cannot take effect, or ``None``.

    Runtime consumers of ``_ATTN_FP16_ENABLED`` are the cuDNN SDPA branch only
    (``attention_backend._cudnn_attention``: ``if _ATTN_FP16_ENABLED and
    q.dtype == torch.bfloat16``). ``mode="flash"`` returns early through the
    packed Flash varlen path in its own dtype, and a non-bf16 compute dtype
    skips the branch as well. An unset ``attn_mode`` is treated as unspecified
    here (production configs always inherit ``flash`` from ``base.toml``).
    """
    mode = _normalized_krea2_attention_mode(config)
    if mode == "flash":
        return "flash"
    if mode not in {"", "torch"}:
        # Unsupported values already fail with krea2_invalid_attn_mode; never
        # recommend the pairing switch on top of an unloadable configuration.
        return "invalid"
    mixed_precision = (
        str(_get(config, "mixed_precision", "") or "").strip().lower()
    )
    if mixed_precision in NON_BF16_COMPUTE_PRECISIONS:
        return f"compute={mixed_precision}"
    return None


def _check_fp16_inner_path_flags(
    out: _CompatBuilder,
    config: Mapping[str, Any] | object,
    *,
    family_name: str,
    nf4_active: bool,
    cuda_available: bool | None,
    device_capability: tuple[int, int] | None,
    selected_device_capabilities: tuple[tuple[int, int], ...] | None = None,
    selection_unresolved: bool = False,
) -> None:
    """Check ``nf4_dir1`` / ``krea2_attn_fp16`` against runtime semantics.

    Five distinct branches, aligned with ``set_dir1_enabled``,
    ``set_krea2_attn_fp16`` and ``run_krea2_attention``:

    1. blocker: either switch on with a sm80+ device, or ``nf4_dir1`` without a
       CUDA device (its runtime gate raises); ``krea2_attn_fp16`` without CUDA
       and an unresolvable architecture only warn;
    2. warning: ``nf4_dir1`` without ``base_compute=nf4`` (no NF4 Linear);
    3. warning: ``krea2_attn_fp16`` outside ``model_family=krea2_raw``;
    4. info: sm70/sm75 + Krea-2 + NF4 with only one of the two switches on;
    5. warning: ``krea2_attn_fp16`` with ``attn_mode=flash`` or non-bf16
       compute, where the runtime never reads the switch (dead switch).
    """
    nf4_dir1 = _bool_value(_get(config, "nf4_dir1", False), False)
    attn_fp16 = _bool_value(_get(config, "krea2_attn_fp16", False), False)
    # 双关也不是无事可做：Krea-2 + NF4 在 sm<80 上用默认 bf16 时，每个 bf16 GEMM
    # 都落到 MAGMA 软件模拟（V100 实测 44.8 vs 11.06 s/step），需要一条 info 告诉
    # 用户有可开的内层 fp16 路径。其它组合仍然早退，避免为一条提示让所有训练都去
    # 探测 GPU。
    if (
        not nf4_dir1
        and not attn_fp16
        and (family_name != "krea2_raw" or not nf4_active)
    ):
        return
    capability = _normalized_capability(device_capability)
    selected_capabilities = tuple(
        item
        for item in (_normalized_capability(entry) for entry in selected_device_capabilities or ())
        if item is not None
    )
    verdict, offending = _fp16_inner_path_hardware_verdict(
        cuda_available=cuda_available,
        capability=capability,
        selected_capabilities=selected_capabilities,
        selection_unresolved=selection_unresolved,
    )

    blocked: set[str] = set()
    for flag, enabled in (("nf4_dir1", nf4_dir1), ("krea2_attn_fp16", attn_fp16)):
        if not enabled:
            continue
        issue = _fp16_inner_path_issue(
            flag,
            verdict,
            offending,
            selected_capabilities=selected_capabilities,
        )
        if issue is None:
            continue
        severity_is_error, item = issue
        if severity_is_error:
            out.error(item.code, item.key, item.message)
            blocked.add(flag)
        else:
            out.warning(item.code, item.key, item.message)

    # Branch 5: the runtime only consumes the attention switch inside the cuDNN
    # SDPA branch for bf16 inputs. Flash / non-bf16 compute makes it a dead
    # switch, so warn instead of silently accepting it (and never recommend
    # turning it on in that configuration).
    inert_reason = _krea2_attn_fp16_inert_reason(config)
    if (
        attn_fp16
        and inert_reason in _FP16_ATTENTION_INERT_REASONS
        and "krea2_attn_fp16" not in blocked
    ):
        if inert_reason == "flash":
            message = (
                "--krea2_attn_fp16 only takes effect on the Krea-2 attention "
                "path with attn_mode=torch/sdpa (cuDNN SDPA) and bf16 compute; "
                "attn_mode='flash' runs the packed Flash varlen path in its own "
                "dtype and never reads the switch, so enabling it is a no-op. "
                "Set attn_mode=torch (sdpa is a torch alias) and keep "
                "mixed_precision=bf16 to get the inner fp16 SDPA with GQA "
                "expansion."
            )
        else:
            message = (
                "--krea2_attn_fp16 only takes effect on the Krea-2 attention "
                "path with attn_mode=torch/sdpa (cuDNN SDPA) and bf16 compute; "
                f"current mixed_precision={inert_reason.split('=', 1)[-1]!r} "
                "already runs attention outside bf16, and the switch only "
                "rewrites bf16 inputs, so it is a no-op. Keep "
                "mixed_precision=bf16 to use it or turn the switch off."
            )
        out.warning(
            "krea2_attn_fp16_requires_torch_attention",
            "krea2_attn_fp16",
            message,
        )

    # Only mention "ignored" when the combination is actually reachable; a
    # blocked flag would otherwise produce a second, useless message.
    if nf4_dir1 and not nf4_active and "nf4_dir1" not in blocked:
        out.warning(
            "nf4_dir1_ignored",
            "nf4_dir1",
            "--nf4_dir1 only takes effect with --base_compute nf4; there is no "
            "NF4 Linear to accelerate under current base_compute. Drop the flag "
            "or switch to nf4.",
        )
    if attn_fp16 and family_name != "krea2_raw" and "krea2_attn_fp16" not in blocked:
        out.warning(
            "krea2_attn_fp16_ignored",
            "krea2_attn_fp16",
            "--krea2_attn_fp16 only takes effect on the Krea-2 attention path "
            f"(model_family=krea2_raw); current model_family={family_name!r} "
            "never runs Krea-2 attention, so the flag is ignored. Drop the flag "
            "or switch the family.",
        )

    supported_architecture = verdict == "ok" and not blocked
    if (
        supported_architecture
        and family_name == "krea2_raw"
        and nf4_active
        and nf4_dir1 != attn_fp16
        # Never recommend the attention switch when the current attention
        # configuration makes it dead (flash / non-bf16 compute).
        and inert_reason is None
    ):
        enabled_flag, missing_flag = (
            ("nf4_dir1", "krea2_attn_fp16") if nf4_dir1 else ("krea2_attn_fp16", "nf4_dir1")
        )
        representative = offending or capability or (0, 0)
        if selected_capabilities:
            device_detail = "/".join(
                f"sm{major}{minor}" for major, minor in selected_capabilities
            )
            lead = (
                f"Training devices {device_detail} have no native BF16 "
                "tensor cores."
            )
        else:
            lead = (
                f"sm{representative[0]}{representative[1]} has no native BF16 "
                "tensor cores."
            )
        out.info(
            "nf4_fp16_inner_pairing",
            missing_flag,
            f"{lead} Under Krea-2 + "
            "base_compute=nf4, --nf4_dir1 covers the NF4 Linear inner GEMM in "
            "fp16 and --krea2_attn_fp16 covers the attention inner SDPA in fp16 "
            f"(GQA expanded to MHA); only --{enabled_flag} is enabled. Enable "
            "both for the complete inner-fp16 path.",
        )

    # 双关：Krea-2 + NF4 在 sm<80 上用默认 bf16，两个内层 fp16 开关都没开。
    # 这不是错误（bf16 数值正确），但每个 bf16 GEMM 都会落到 MAGMA 软件模拟，
    # V100 实测 44.8 vs 11.06 s/step。只做 info，不做 warning：bf16 是 base.toml
    # 的生产默认，把它标成"有问题的配置"会制造噪音。
    # 也绝不建议把 compute 改成 fp16 —— 那条路已被
    # krea2_nf4_fp16_grad_underflow_20261108.md 的 35.65% 梯度偏差否决。
    if (
        supported_architecture
        and family_name == "krea2_raw"
        and nf4_active
        and not nf4_dir1
        and not attn_fp16
        # 只在 bf16 compute 下提示：两个开关都要求 compute=bf16，用户已经是
        # fp16/fp32 时建议开启它们同样不生效，属于误导。
        and str(_get(config, "mixed_precision", "bf16") or "bf16").strip().lower()
        == "bf16"
    ):
        device_detail = "/".join(
            f"sm{major}{minor}" for major, minor in selected_capabilities
        ) or f"sm{(offending or capability or (0, 0))[0]}{(offending or capability or (0, 0))[1]}"
        attention_hint = (
            " --krea2_attn_fp16 additionally moves the attention inner SDPA to "
            "fp16 (GQA expanded to MHA) and needs attn_mode=torch/sdpa; it is "
            "inert under attn_mode=flash."
            if inert_reason is None
            else ""
        )
        out.info(
            "nf4_fp16_inner_available",
            "nf4_dir1",
            f"Training devices {device_detail} have no native BF16 tensor "
            "cores, so every bf16 GEMM falls back to a software emulation path "
            "(V100 measured 44.8 vs 11.06 s/step). Neither inner-fp16 switch is "
            "enabled. Enabling --nf4_dir1 moves the NF4 Linear inner GEMM to "
            f"fp16 (about 4x on those GEMMs).{attention_hint} Both keep "
            "compute_dtype=bfloat16; do not switch mixed_precision to fp16 "
            "instead — that path is rejected for gradient underflow.",
        )


def _check_qwen_image_2_1_contract(out: _CompatBuilder, config, *,
                                   base_compute: str | None,
                                   selective_checkpoint: str, blocks_to_swap: int,
                                   torch_compile: bool, cpu_offload_checkpointing: bool,
                                   unsloth_offload_checkpointing: bool) -> None:
    def forbid(flag: str, active: bool, message: str) -> None:
        if active:
            out.error(f"qwen_image_2_1_{flag}", flag, message)

    def unverified(flag: str, active: bool, message: str) -> None:
        # Audited C1: the qwen path consumes the flag; only real-machine
        # acceptance is missing. Relaxed by compat_unverified_policy.
        if active:
            out.unverified(f"qwen_image_2_1_{flag}", flag, message)

    task = str(_get(config, "qwen_image_2_1_task", "t2i") or "t2i").strip().lower()
    family = "Qwen Image 2.1 Edit adapter" if task == "edit" else "Qwen Image 2.1 T2I adapter"
    mixed_precision = str(_get(config, "mixed_precision", "bf16") or "bf16").lower()
    qwen_attn_mode = str(_get(config, "attn_mode", "torch") or "torch").lower()
    if mixed_precision != "bf16":
        # Two subconditions raise regardless of policy: flash attention is
        # bf16-only (attention_backend raises for any other dtype) and mixed NF4
        # weights require bf16 compute (quantization/training raises). Only the
        # remaining fp16 combinations are C1 (implemented, unvalidated).
        if qwen_attn_mode == "flash":
            forbid("mixed_precision_flash", True,
                   f"{family} attn_mode=flash is validated for bf16 compute only; "
                   "fp16 raises RuntimeError in the attention backend")
        elif _loads_mixed_nf4_weights(config, "qwen_image_2_1"):
            forbid("mixed_precision_nf4", True,
                   f"{family} pre-quantized mixed-NF4 weights require BF16 compute; "
                   "fp16 raises in the mixed-NF4 loader")
        else:
            unverified("mixed_precision", True,
                       f"{family} requires mixed_precision=bf16")
    qwen_spec = get_model_family_spec("qwen_image_2_1")
    _check_family_base_compute(out, config, qwen_spec, base_compute)
    forbid("adaptive_precision", str(_get(config, "adaptive_precision", "off") or "off").lower() != "off",
           f"{family} does not support adaptive precision")
    mode = str(_get(config, "attn_mode", "torch") or "torch").lower()
    forbid(
        "attn_mode",
        mode not in qwen_spec.attention.accepted_modes
        or (qwen_spec.attention.forbids_xformers_flag and _bool_value(_get(config, "xformers"))),
        f"{family} supports torch, sdpa and native (sdpa/native are torch "
        "aliases) plus bf16 FlashAttention varlen",
    )
    max_qwen_swap = qwen_spec.topology.max_blocks_to_swap
    forbid("blocks_to_swap", blocks_to_swap > max_qwen_swap,
           f"{family} blocks_to_swap must be between 0 and {max_qwen_swap}")
    forbid("block_swap_checkpoint", blocks_to_swap > 0 and not _bool_value(_get(config, "gradient_checkpointing")),
           f"{family} block swap requires full gradient_checkpointing")
    forbid("compile_backend", torch_compile and str(_get(config, "dynamo_backend", "inductor") or "inductor") == "cudagraphs",
           f"{family} block compile does not support CUDA Graphs")
    forbid("compile_mode", torch_compile and _get(config, "compile_inductor_mode") not in (None, "default"),
           f"{family} block compile supports only default Inductor mode")
    forbid("auto_block_swap", _bool_value(_get(config, "auto_block_swap")),
           f"{family} AUTO block swap is not implemented")
    forbid("selective_checkpoint", selective_checkpoint != "off",
           f"{family} supports only full gradient checkpointing")
    forbid("cpu_offload_checkpointing", cpu_offload_checkpointing or unsloth_offload_checkpointing,
           f"{family} checkpoint offload is not implemented")
    forbid("network_train_unet_only", not _bool_value(_get(config, "network_train_unet_only"), True),
           f"{family} cannot train the text encoder")
    forbid("weighted_captions", _bool_value(_get(config, "weighted_captions")),
           f"{family} weighted captions are not implemented")
    forbid("caption_dropout_rate", _float_value(_get(config, "caption_dropout_rate")) > 0
           or _nested_caption_dropout_enabled(config),
           f"{family} requires caption_dropout_rate=0")
    unverified("masked_loss", _bool_value(_get(config, "masked_loss")),
               f"{family} masked loss has no accepted real-machine run")
    unverified("loss_type", str(_get(config, "loss_type", "l2") or "l2").lower() != "l2",
               f"{family} official recipe uses the L2 flow-matching loss only")
    forbid("timestep_sampling", str(_get(config, "timestep_sampling", "uniform") or "uniform").lower() != "uniform",
           f"{family} uses uniformly sampled dynamic-shift sigmas")
    unverified("weighting_scheme", str(_get(config, "weighting_scheme", "none") or "none").lower() != "none",
               f"{family} official recipe uses weighting_scheme=none")
    sampling = any(_bool_value(_get(config, key)) if key == "sample_at_first"
                   else _int_value(_get(config, key)) > 0
                   for key in ("sample_at_first", "sample_every_n_steps", "sample_every_n_epochs"))
    text_cache_enabled = _get(
        config, "use_text_cache", _get(config, "cache_text_encoder_outputs")
    )
    forbid("preview_text_cache", sampling and not _bool_value(text_cache_enabled),
           f"{family} preview requires cached text encoder outputs")
    forbid("layer_start", _get(config, "layer_start") is not None or _get(config, "layer_end") is not None,
           f"{family} layer-range targeting is not implemented")
    forbid("t_min", _get(config, "t_min") is not None or _get(config, "t_max") is not None,
           f"{family} uses the full sigma range")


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

    if spec.name not in {"z_image", "qwen_image_2_1"}:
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
    elif spec.name == "moss_image" and dit_fusion == "off":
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


def _check_jetfire_compat(
    out: _CompatBuilder,
    config: Mapping[str, Any] | object,
    *,
    active: bool,
    block_swap_enabled: bool,
    transfer_dtype: str,
    torch_compile: bool,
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
    if not active:
        return
    if transfer_dtype in {"int8", "int8_linear", "i8"}:
        out.error(
            "jetfire_block_swap_int8_mutex", "block_swap_transfer_dtype",
            "base_compute=w8a8_jetfire is incompatible with block_swap_transfer_dtype=int8. "
            "Use block_swap_transfer_dtype=bf16 with Jetfire.",
        )
    if block_swap_enabled and transfer_dtype in {"fp8_e4m3", "float8_e4m3", "float8_e4m3fn", "e4m3"}:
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
            out.error(
                "family_plain_lora_only",
                "network_module",
                f"{family_spec.display_name} training supports only "
                + ("plain LoRA, LoKr, or LoHa" if qwen_image_2_1_family else "plain LoRA")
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
