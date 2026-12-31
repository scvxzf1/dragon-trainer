"""Fail-closed contracts for the first MOSS-Image text-to-image LoRA path."""

from collections.abc import Mapping
import logging
import math

from library.config.normalize import is_flag_enabled, normalize_base_compute
from library.models.family_registry import get_model_family_spec


logger = logging.getLogger(__name__)


def _get(config, key, default=None):
    return config.get(key, default) if isinstance(config, Mapping) else getattr(config, key, default)


def _enabled(value):
    return is_flag_enabled(value)


def _number(value, default=0):
    try:
        return float(value) if value is not None else float(default)
    except (OverflowError, ValueError, TypeError):
        return float("nan")


def _dataset_rows(config):
    general = _get(config, "general", {})
    if isinstance(general, Mapping):
        yield general
    for dataset in _get(config, "datasets", []) or []:
        if not isinstance(dataset, Mapping):
            continue
        yield dataset
        for subset in dataset.get("subsets", []) or []:
            if isinstance(subset, Mapping):
                yield subset


def check_moss_training_contract(out, config, *, energy_eq_enabled=False):  # guard-ok: existing gate, only channel eligibility changes
    """Append errors to the shared compatibility builder; never mutate settings."""
    moss_spec = get_model_family_spec("moss_image")

    def reject(key, active, detail):
        if active:
            out.error(f"moss_image_{key}", key, f"MOSS-Image v1 {detail}")

    for key, default, accepted in (
        ("mixed_precision", "bf16", set(moss_spec.quantization.mixed_precisions)),
        ("base_compute", "bf16", set(moss_spec.quantization.runtime_base_compute)),
        ("moss_te_quantization", "nf4", {"nf4", "bf16", "auto"}),
        ("attn_mode", "torch", set(moss_spec.attention.accepted_modes)),
        ("selective_checkpoint", "off", set(moss_spec.quantization.selective_checkpoint_modes)),
        ("adaptive_precision", "off", {"off"}),
        ("timestep_sampling", "uniform", {"uniform", "shift", "logit_normal", "clean_end"}),
        ("weighting_scheme", "none", {"none", "sigma_sqrt", "cosmap", "min_snr", "p2"}),
        ("loss_type", "l2", {"l2", "huber", "smooth_l1"}),
        ("sampler", "default", {"default"}),
        ("sample_sampler", "euler", {"euler"}),
        ("block_swap_transfer_dtype", "bf16", set(moss_spec.quantization.block_swap_transfer_dtypes)),
        ("v100_flash_stability", "off", {"off"}),
    ):
        raw_value = _get(config, key, default)
        value = str(raw_value or default).strip().lower()
        if key == "base_compute":
            try:
                value = normalize_base_compute(raw_value)
            except ValueError:
                pass
        reject(key, value not in accepted, f"requires {key} in {sorted(accepted)}; got {value!r}.")
        if key == "moss_te_quantization" and value == "nf4":
            from library.runtime.device_backend import is_rocm_backend

            if is_rocm_backend():
                # A native Comfy W4A8 file overrides the CLI's NF4 default.
                from library.models.moss_image.cache_policy import effective_quantization

                try:
                    effective = effective_quantization(_get(config, "qwen3"), value)
                except (OSError, ValueError) as exc:
                    reject(key, True, f"cannot determine text encoder quantization: {exc}")
                else:
                    reject(key, effective == "nf4",
                           "NF4 text encoding requires bitsandbytes. Set moss_te_quantization=bf16 on ROCm/HIP.")
        if key == "block_swap_transfer_dtype" and value == "int8":
            warning = (
                "MOSS-Image int8 block-swap transfer is experimental: observed "
                "per-step loss shifts are approximately 0.3%-2.0% versus the "
                "unquantized path; validate quality before production use."
            )
            logger.warning(warning)
            out.warning("moss_image_int8_experimental", key, warning)

    if _enabled(_get(config, "torch_compile")):
        backend = str(_get(config, "dynamo_backend", "inductor") or "inductor").strip().lower()
        reject("dynamo_backend", backend == "cudagraphs",
               "block compile does not support CUDA Graphs.")
        inductor_mode = _get(config, "compile_inductor_mode")
        reject("compile_inductor_mode", inductor_mode not in (None, "", "default"),
               "block compile supports only default Inductor mode.")
    if str(_get(config, "attn_mode", "torch")).strip().lower() == "flash":
        precision = str(_get(config, "mixed_precision", "bf16")).strip().lower()
        reject("mixed_precision", precision not in moss_spec.flash_runtime_dtypes,
               "attn_mode=flash requires mixed_precision=bf16.")

    for key in (
        "network_train_unet_only", "use_vae_cache", "use_text_cache",
    ):
        # Config-facing cache flags imply disk caching in CLI normalization.
        reject(key, not _enabled(_get(config, key, True)), f"requires {key}=true.")
    for legacy, canonical in (
        ("cache_latents", "use_vae_cache"),
        ("cache_latents_to_disk", "use_vae_cache"),
        ("cache_text_encoder_outputs", "use_text_cache"),
        ("cache_text_encoder_outputs_to_disk", "use_text_cache"),
    ):
        value = _get(config, legacy)
        reject(legacy, value is not None and not _enabled(value), f"requires disk caches ({canonical}=true).")

    for key in (
        "compile_seq_bands",
        "activation_offload", "cpu_offload_checkpointing", "unsloth_offload_checkpointing",
        "network_train_text_encoder_only", "train_llm_adapter", "weighted_captions",
        "cache_llm_adapter_outputs", "xformers", "mem_eff_attn",
        "use_ip_adapter", "use_easycontrol", "use_byg", "use_glora",
        "use_vera", "use_ortho", "use_chimera_hydra", "use_timestep_mask", "add_reft",
        "use_moe_style", "route_per_layer", "dora_wd", "train_adaln",
        "scale_v_pred_loss_like_noise_pred", "v_pred_like_loss", "debiased_estimation_loss",
        "blank_prompt_preservation", "adaptive_personalization_observe",
        "adaptive_personalization_loss_weighting", "adaptive_personalization_affine",
        "qwen_nf4_compile_experiment", "adaptive_oom_retry",
    ):
        reject(key, _enabled(_get(config, key)), f"does not support {key}; disable it.")
    # ``pipeline_parallel`` is no longer blanket-rejected: MOSS-Image publishes a
    # stage-local PP v0 runtime backend and wired trainer session, so the shared
    # compatibility matrix and ``library.training.pp.gate`` decide whether the
    # requested PP config is servable. Block swap remains MOSS-legal alone and
    # the PP config validation rejects the combination.
    reject("network_module", _get(config, "network_module", "networks.lora_anima") not in
           {"", "networks.lora_anima"}, "supports only networks.lora_anima (LoRA, LoKr or LoHa).")
    reject("router_source", str(_get(config, "router_source", "none") or "none").lower() != "none",
           "supports router_source=none only.")
    for key in (
        "functional_loss_weight", "multiscale_loss_weight", "vr_loss_weight",
        "velocity_direction_loss_weight", "prior_preservation_weight", "inverted_mask_prior_weight",
        "balance_loss_weight", "fera_fecl_weight", "contrastive_loss_weight",
        "num_registers", "channel_scaling_alpha",
    ):
        if key == "channel_scaling_alpha" and energy_eq_enabled:
            continue
        reject(key, _number(_get(config, key)) != 0, f"does not support {key}; set it to 0.")
    weighting_scheme = str(_get(config, "weighting_scheme", "none") or "none").strip().lower()
    if weighting_scheme == "min_snr":
        min_snr_gamma = _number(_get(config, "min_snr_gamma"), 5.0)
        reject("min_snr_gamma", not (math.isfinite(min_snr_gamma) and min_snr_gamma > 0),
               "requires a finite positive min_snr_gamma when weighting_scheme=min_snr.")
    if weighting_scheme == "p2":
        p2_gamma = _number(_get(config, "p2_gamma"), 1.0)
        reject("p2_gamma", not (math.isfinite(p2_gamma) and p2_gamma >= 0),
               "requires a finite nonnegative p2_gamma when weighting_scheme=p2.")
    raw_step_expert_k = _get(config, "step_expert_K")
    if raw_step_expert_k in (None, ""):
        invalid_step_expert_k = False
    else:
        step_expert_k = _number(raw_step_expert_k)
        # 0 is the historical disabled sentinel. Any configured value
        # otherwise has to be a finite integer in the single-expert range.
        invalid_step_expert_k = (
            not math.isfinite(step_expert_k)
            or isinstance(raw_step_expert_k, bool)
            or not step_expert_k.is_integer()
            or (step_expert_k != 0 and step_expert_k < 1)
            or step_expert_k > 1
        )
    reject("step_expert_K", invalid_step_expert_k,
           "requires a finite integer sentinel 0 or single expert value 1; "
           f"got {raw_step_expert_k!r}.")
    for key in ("layer_start", "layer_end", "nf4_prequantized_path"):
        reject(key, _get(config, key) not in (None, ""), f"does not support {key}.")
    raw_t_min = _get(config, "t_min")
    raw_t_max = _get(config, "t_max")
    t_min = 0.0 if raw_t_min in (None, "") else _number(raw_t_min)
    t_max = 1.0 if raw_t_max in (None, "") else _number(raw_t_max)
    reject("t_min/t_max", not (0 <= t_min <= t_max <= 1),
           "requires 0 <= t_min <= t_max <= 1.")
    ts_mode = str(_get(config, "timestep_sampling", "uniform") or "uniform").strip().lower()
    raw_shift = _get(config, "discrete_flow_shift", 1.0)
    flow_shift = 1.0 if raw_shift in (None, "") else _number(raw_shift, float("nan"))
    reject("discrete_flow_shift", not (math.isfinite(flow_shift) and flow_shift > 0),
           "requires a finite positive discrete_flow_shift.")
    reject("discrete_flow_shift", ts_mode != "shift" and flow_shift != 1.0,
           'requires timestep_sampling="shift" when discrete_flow_shift != 1.')
    raw_clean_end = _get(config, "clean_end_share")
    if raw_clean_end not in (None, ""):
        clean_end = _number(raw_clean_end, float("nan"))
        reject("clean_end_share", ts_mode != "clean_end" or not (0.0 <= clean_end <= 1.0),
               'requires timestep_sampling="clean_end" and 0 <= clean_end_share <= 1.')
    length = _number(_get(config, "max_token_length"), 4096)
    reject("max_token_length", not (1 <= length <= 4096 and length.is_integer()),
           "requires an integer max_token_length between 1 and 4096.")
    max_swap = moss_spec.topology.max_blocks_to_swap
    swap = _number(_get(config, "blocks_to_swap"))
    reject("blocks_to_swap", not (0 <= swap <= max_swap and float(swap).is_integer()),
           f"requires an integer blocks_to_swap between 0 and {max_swap}.")
    reject("gradient_checkpointing", swap > 0 and not _enabled(_get(config, "gradient_checkpointing", False)),
           "requires gradient_checkpointing=true when blocks_to_swap is enabled.")
    rows = list(_dataset_rows(config))
    caption_dropouts = [_number(_get(config, "caption_dropout_rate"))]
    caption_dropouts.extend(_number(row.get("caption_dropout_rate")) for row in rows)
    reject("caption_dropout_rate", any(not (0 <= rate <= 1) for rate in caption_dropouts),
           "requires caption_dropout_rate between 0 and 1 at every dataset level.")
    reject("caption_dropout_every_n_epochs", _number(_get(config, "caption_dropout_every_n_epochs")) != 0 or
           any(_number(row.get("caption_dropout_every_n_epochs")) != 0 for row in rows),
           "requires caption_dropout_every_n_epochs=0 at every dataset level.")
    tag_dropouts = [_number(_get(config, "caption_tag_dropout_rate"))]
    tag_dropouts.extend(_number(row.get("caption_tag_dropout_rate")) for row in rows)
    reject("caption_tag_dropout_rate", any(not 0 <= rate <= 1 for rate in tag_dropouts),
           "requires caption_tag_dropout_rate between 0 and 1 at every dataset level.")
    reject("caption_tag_dropout_variants", any(rate > 0 for rate in tag_dropouts)
           and not _enabled(_get(config, "use_shuffled_caption_variants")),
           "requires use_shuffled_caption_variants=true when tag dropout is nonzero.")
    for key in ("weighted_captions", "shuffle_caption"):
        reject(key, any(_enabled(row.get(key)) for row in rows), f"does not support dataset {key}.")
