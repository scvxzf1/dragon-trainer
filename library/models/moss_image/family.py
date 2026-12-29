"""MOSS 4D flow-matching training contract.

Uniform sampling of the official training_shift=1 grid remains the default.
The opt-in training distributions are independent of inference shift=5.
"""
from __future__ import annotations

from collections.abc import Mapping
import sys
import warnings

import torch

from . import sigma_schedule

MOSS_NUM_TRAIN_TIMESTEPS = 1000
MOSS_TRAINING_SHIFT = 1.0
MOSS_TIMESTEP_SAMPLING_MODES = ("uniform", "shift", "logit_normal", "clean_end")


def _sigma_bounds(t_min, t_max):
    low = 0.0 if t_min is None else t_min
    high = 1.0 if t_max is None else t_max
    if (
        type(low) not in (int, float)
        or type(high) not in (int, float)
        or not 0.0 <= low <= high <= 1.0
    ):
        raise ValueError("MOSS sigma range must satisfy 0 <= t_min <= t_max <= 1")
    return float(low), float(high)


def _scale_sigmas(sigmas, low, high):
    if low == high:
        return torch.full_like(sigmas, low)
    # The float32 sum at u=1 can exceed high by one ULP (e.g. [0.1, 0.9]).
    return (low + (high - low) * sigmas).clamp_(low, high)


def _check_flow_shift(flow_shift):
    if type(flow_shift) not in (int, float) or not 0 < flow_shift <= sys.float_info.max:
        raise ValueError("MOSS discrete_flow_shift must be positive and finite")


def _validate_sigma_policy(mode, flow_shift, t_min, t_max, clean_end_share):
    if not isinstance(mode, str) or mode not in MOSS_TIMESTEP_SAMPLING_MODES:
        raise ValueError(f"MOSS timestep_sampling must be one of {MOSS_TIMESTEP_SAMPLING_MODES}")
    _check_flow_shift(flow_shift)
    if mode != "shift" and flow_shift != MOSS_TRAINING_SHIFT:
        raise ValueError('MOSS discrete_flow_shift != 1 requires timestep_sampling="shift"')
    if clean_end_share is not None:
        if mode != "clean_end":
            raise ValueError('MOSS clean_end_share requires timestep_sampling="clean_end"')
        if type(clean_end_share) not in (int, float) or not 0 <= clean_end_share <= 1:
            raise ValueError("MOSS clean_end_share must be a finite number in [0, 1]")
    return _sigma_bounds(t_min, t_max)


def resolve_moss_sigma_policy(args):
    """Return validated sampling kwargs for a training namespace or config mapping.

    As in MOSS preflight, None means unset and mode names are stripped and
    lowercased. Empty strings and unknown names are invalid.
    Legacy callers lacking the mode field used the unshifted grid even when
    carrying a shared shift setting. Warn on that case. An explicit uniform
    mode always requires shift=1.
    """
    def get(key, default=None):
        return args.get(key, default) if isinstance(args, Mapping) else getattr(args, key, default)

    missing = object()
    mode = get("timestep_sampling", missing)
    shift = get("discrete_flow_shift")
    if shift is None:
        shift = MOSS_TRAINING_SHIFT
    if mode is missing:
        _check_flow_shift(shift)
        if shift != MOSS_TRAINING_SHIFT:
            warnings.warn(
                'MOSS ignores discrete_flow_shift when legacy args omit timestep_sampling. '
                'Set timestep_sampling="shift" to apply it.',
                stacklevel=2,
            )
            shift = MOSS_TRAINING_SHIFT
    if mode is missing or mode is None:
        mode = "uniform"
    elif isinstance(mode, str):
        mode = mode.strip().lower()
    policy = dict(
        mode=mode,
        flow_shift=shift,
        t_min=get("t_min"),
        t_max=get("t_max"),
        clean_end_share=get("clean_end_share"),
    )
    _validate_sigma_policy(**policy)
    return policy


def uniform_grid_sigmas(
    batch_size, *, device, dtype=torch.float32, generator=None, t_min=None, t_max=None
):
    indices = torch.randint(
        MOSS_NUM_TRAIN_TIMESTEPS,
        (batch_size,),
        device=device,
        generator=generator,
    )
    sigmas = 1.0 - indices.float() / MOSS_NUM_TRAIN_TIMESTEPS
    if t_min is not None or t_max is not None:
        sigmas = _scale_sigmas(sigmas, *_sigma_bounds(t_min, t_max))
    return sigmas.to(dtype=dtype)


def sample_moss_sigmas(
    batch_size, *, device, dtype=torch.float32, generator=None, mode="uniform",
    flow_shift=MOSS_TRAINING_SHIFT, t_min=None, t_max=None, clean_end_share=None,
):
    """Draw one sigma per sample, then linearly map [0, 1] to [t_min, t_max].

    Shift acts on the full grid before scaling. For logit_normal and clean_end
    the same scaling follows the native draw, so clean_end_share refers to the
    unscaled distribution before the 1% uniform replacement. Equal bounds pin
    validation sigmas while preserving each sampler's random draw order.
    """
    low, high = _validate_sigma_policy(mode, flow_shift, t_min, t_max, clean_end_share)
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError("MOSS sigma dtype must be floating point")
    if mode == "uniform" or (mode == "shift" and flow_shift == 1.0):
        return uniform_grid_sigmas(
            batch_size, device=device, dtype=dtype, generator=generator, t_min=t_min, t_max=t_max
        )
    if mode == "shift":
        u = uniform_grid_sigmas(batch_size, device=device, generator=generator)
        # s*u / (1 + (s-1)*u), avoiding cancellation at the u=1 grid point.
        limits = torch.finfo(u.dtype)
        if not limits.tiny <= flow_shift <= limits.max:
            u = u.double()
        numerator = float(flow_shift) * u
        sigmas = numerator / ((1.0 - u) + numerator)
    elif mode == "logit_normal":
        sigmas = sigma_schedule.sample_moss_logit_normal(
            batch_size, device=device, generator=generator
        )
    else:  # clean_end, validated above
        sigmas = sigma_schedule.sample_clean_end_sigmas(
            batch_size, device=device, generator=generator, clean_end_share=clean_end_share
        )
    if t_min is not None or t_max is not None:
        sigmas = _scale_sigmas(sigmas, low, high)
    return sigmas.to(dtype=dtype)


def sample_moss_flow(
    latents, *, generator=None, t_min=None, t_max=None, mode="uniform",
    flow_shift=MOSS_TRAINING_SHIFT, clean_end_share=None,
):
    """The MOSS flow-matching training inputs from clean latents.

    Returns ``(noise, sigmas, noisy_input)``. This is the exact input/noise
    policy of :func:`compute_noise_pred_and_target`, extracted so the PP trainer
    can reuse it (and synchronize it across stages) without re-implementing the
    math. Pass ``**resolve_moss_sigma_policy(args)`` for the plugin's policy.
    With ``generator=None`` the draws use the default global RNG.
    """

    noise = (
        torch.randn_like(latents)
        if generator is None
        else torch.randn(
            latents.shape, generator=generator, device=latents.device, dtype=latents.dtype
        )
    )
    sigmas = sample_moss_sigmas(
        latents.shape[0], device=latents.device, generator=generator,
        mode=mode, flow_shift=flow_shift, t_min=t_min, t_max=t_max,
        clean_end_share=clean_end_share,
    )
    from library.training.flow_step import mix_latents

    noisy_input = mix_latents(latents, noise, sigmas)
    return noise, sigmas, noisy_input


def forward_for_loss(dit, latents, text_emb, sigmas, **kwargs):
    """4D [B,128,H,W] + (hiddens, binary mask) + sigma → 4D velocity."""
    if latents.ndim != 4 or latents.shape[1] != 128:
        raise ValueError("MOSS forward_for_loss requires [B,128,H,W]")
    if hasattr(text_emb, "hiddens"):
        hiddens, mask = text_emb.hiddens, text_emb.mask
    else:
        hiddens, mask = text_emb
    output = dit(
        hidden_states=latents, timestep=sigmas.reshape(-1).float() * 1000,
        encoder_hidden_states=hiddens, encoder_attention_mask=mask, **kwargs
    )
    return output.sample if hasattr(output, "sample") else output[0]


_MOSS_UNCOND_CACHE: dict[tuple[str, int, str, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _resolve_moss_uncond_cache_path(args, quantization: str, max_text_tokens: int) -> Path:
    from pathlib import Path
    from .caption_dropout import moss_uncond_cache_filename, resolve_moss_uncond_path

    explicit = getattr(args, "moss_uncond_cache_path", None)
    if explicit:
        path = Path(explicit).expanduser()
        if ".." in path.parts or path.is_symlink():
            raise ValueError("MOSS uncond cache path cannot traverse parents or point to a symlink")
        return path
    filename = moss_uncond_cache_filename(quantization)
    candidates = [resolve_moss_uncond_path("post_image_dataset", quantization, max_text_tokens)]
    dataset_config = getattr(args, "dataset_config", None)
    if dataset_config:
        try:
            import tomllib
            data = tomllib.loads(Path(dataset_config).read_text(encoding="utf-8"))
            for ds in data.get("datasets", []) or []:
                for sub in ds.get("subsets", []) or []:
                    cache_dir = sub.get("cache_dir") or ds.get("cache_dir")
                    if cache_dir:
                        candidates.append(resolve_moss_uncond_path(cache_dir, quantization, max_text_tokens))
        except (OSError, ValueError):
            pass
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ValueError(
        f"MOSS caption_dropout_rate > 0 requires uncond cache {filename}; "
        f"checked {[str(c) for c in candidates]}. "
        "Generate it with `python -m scripts.moss_image.preprocess_te_cache --write_uncond_cache ...` "
        "or pass --moss_uncond_cache_path."
    )


def _load_moss_uncond_cached(args):
    from .cache_policy import effective_quantization, resolve_text_token_cap
    from .caption_dropout import load_moss_uncond_cache

    cap = resolve_text_token_cap(int(getattr(args, "max_token_length", None) or 4096))
    quantization = effective_quantization(
        getattr(args, "qwen3", None), getattr(args, "moss_te_quantization", "nf4")
    )
    path = _resolve_moss_uncond_cache_path(args, quantization, cap)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, quantization, cap)
    cached = _MOSS_UNCOND_CACHE.get(key)
    if cached is None:
        cached = load_moss_uncond_cache(path, quantization=quantization, max_text_tokens=cap)
        _MOSS_UNCOND_CACHE[key] = cached
    return cached


def _maybe_apply_train_caption_dropout(ctx, batch, conditions):
    if not conditions or len(conditions) < 2:
        return conditions
    hiddens, mask = conditions[0], conditions[1]
    batch_rates = batch.get("caption_dropout_rates") if isinstance(batch, dict) else None
    cli_rate = float(getattr(ctx.args, "caption_dropout_rate", 0.0) or 0.0)
    rates = None
    if batch_rates is not None:
        rates = torch.as_tensor(batch_rates, dtype=torch.float32).reshape(-1)
        if rates.numel() == hiddens.shape[0] and not rates.gt(0).any() and cli_rate > 0:
            rates = torch.full((hiddens.shape[0],), cli_rate, dtype=torch.float32)
    elif cli_rate > 0:
        rates = torch.full((hiddens.shape[0],), cli_rate, dtype=torch.float32)
    if rates is not None and rates.gt(0).any():
        uncond_embeds = _load_moss_uncond_cached(ctx.args)
        hiddens, mask = ctx.text_encoding_strategy.apply_caption_dropout_inplace(
            rates,
            text_encoder_outputs=(hiddens, mask),
            uncond_embeds=uncond_embeds,
        )
    return hiddens, mask


def _prepare_text_conditions(trainer, ctx, batch, conditions):
    if not conditions or conditions[0] is None:
        tokens = [value.to(ctx.accelerator.device) for value in batch["input_ids_list"]]
        with torch.no_grad(), ctx.accelerator.autocast():
            conditions = ctx.text_encoding_strategy.encode_tokens(
                ctx.tokenize_strategy,
                trainer.get_models_for_text_encoding(ctx.args, ctx.accelerator, ctx.text_encoders),
                tokens,
            )
    return (
        conditions[0].to(device=ctx.accelerator.device, dtype=ctx.weight_dtype),
        conditions[1].to(device=ctx.accelerator.device),
    )


def compute_noise_pred_and_target(
    trainer, ctx, latents, batch, text_encoder_conds, *, is_train=True
):
    from library.models.family_registry import get_family_plugin
    from library.training.flow_step import run_family_flow_step

    return run_family_flow_step(
        trainer,
        ctx,
        get_family_plugin("moss_image", capability="flow"),
        latents,
        batch,
        text_encoder_conds,
        is_train=is_train,
    )
