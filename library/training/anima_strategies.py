"""Family dispatch and text / latent strategy factories used by AnimaTrainer."""

from __future__ import annotations

import os
import sys

import torch

from library.env import resolve_model_family
from library.models.family_registry import get_family_plugin, get_model_family_spec


def __getattr__(name: str):
    # Preserve the old module attribute without importing the Anima backend
    # during family validation or non-Anima model loading.
    if name == "strategy_anima":
        from library.anima import strategy

        return strategy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def resolve_training_family(args, *, resolver=None) -> str:
    """Keep the shared resolver's defaults only for omitted training families."""
    raw = getattr(args, "model_family", None)
    if raw is not None and (not isinstance(raw, str) or not raw.strip()):
        raise ValueError("args.model_family must be a non-empty string")
    if resolver is None:
        resolver = resolve_model_family
    family = resolver(args)
    # resolve_model_family loads .env and treats an empty string as unset.
    if raw is None and os.environ.get("ANIMA_MODEL_FAMILY") == "":
        raise ValueError("ANIMA_MODEL_FAMILY cannot be blank")
    return family


def require_cache_identity(args) -> bool:
    """Whether unstamped (pre-identity) caches must be rebuilt for this run."""
    return bool(getattr(args, "require_cache_identity", False))


def _krea2_tokenize_strategy(args):
    from library.models.krea2_raw.strategy import Krea2TokenizeStrategy

    return Krea2TokenizeStrategy()


def _z_image_tokenize_strategy(args):
    from library.models.z_image.strategy import ZImageTokenizeStrategy

    return ZImageTokenizeStrategy(args.qwen3)


def _moss_tokenize_strategy(args):
    from library.models.moss_image.strategy import MossImageTokenizeStrategy

    return MossImageTokenizeStrategy(args.qwen3, int(getattr(args, "max_token_length", None) or 4096))


def _qwen_image_2_1_tokenize_strategy(args):
    from library.models.qwen_image_2_1.strategy import (
        QwenImage21EditTokenizeStrategy,
        QwenImage21TokenizeStrategy,
    )

    if getattr(args, "qwen_image_2_1_task", "t2i") == "edit":
        return QwenImage21EditTokenizeStrategy(args.qwen3)
    return QwenImage21TokenizeStrategy(args.qwen3)


def _anima_tokenize_strategy(args):
    return sys.modules[__name__].strategy_anima.AnimaTokenizeStrategy(
        qwen3_path=args.qwen3,
        t5_tokenizer_path=args.t5_tokenizer_path,
        qwen3_max_length=args.qwen3_max_token_length,
        t5_max_length=args.t5_max_token_length,
    )


def get_tokenize_strategy(args):
    return get_family_plugin(resolve_training_family(args), capability="cache").build_tokenize_strategy(args)


def get_tokenizers(tokenize_strategy):
    if isinstance(tokenize_strategy, sys.modules[__name__].strategy_anima.AnimaTokenizeStrategy):
        return [tokenize_strategy.qwen3_tokenizer]
    from library.models.krea2_raw.strategy import Krea2TokenizeStrategy

    if isinstance(tokenize_strategy, Krea2TokenizeStrategy):
        return [tokenize_strategy.tokenizer]
    from library.models.z_image.strategy import ZImageTokenizeStrategy

    if isinstance(tokenize_strategy, ZImageTokenizeStrategy):
        return [tokenize_strategy.tokenizer]
    from library.models.qwen_image_2_1.strategy import QwenImage21TokenizeStrategy

    if isinstance(tokenize_strategy, QwenImage21TokenizeStrategy):
        return [tokenize_strategy.tokenizer]
    from library.models.moss_image.strategy import MossImageTokenizeStrategy

    if isinstance(tokenize_strategy, MossImageTokenizeStrategy):
        return [tokenize_strategy.tokenizer]
    raise TypeError(
        f"Unsupported tokenize strategy: {type(tokenize_strategy).__name__}"
    )


def get_latents_caching_strategy(args):
    family = resolve_training_family(args)
    return get_family_plugin(family, capability="cache").build_latent_cache_strategy(args)


def get_text_encoding_strategy(args):
    return get_family_plugin(resolve_training_family(args), capability="cache").build_text_encoding_strategy(args)


def get_text_encoder_outputs_caching_strategy(args, weight_dtype: torch.dtype):
    family = resolve_training_family(args)
    if not args.cache_text_encoder_outputs:
        spec = get_model_family_spec(family)
        # Edit support alone does not imply Qwen's paired Qwen3-VL cache format.
        if (
            spec.name == "qwen_image_2_1"
            and "edit" in spec.supported_tasks
            and spec.training_task_key is not None
            and getattr(args, spec.training_task_key, "t2i") == "edit"
        ):
            raise ValueError("Qwen Image 2.1 Edit requires cached Qwen3-VL outputs")
        return None
    return get_family_plugin(family, capability="cache").build_text_cache_strategy(args, weight_dtype)


def _z_image_latents_caching_strategy(*args, **kwargs):
    from library.models.z_image.strategy import ZImageLatentsCachingStrategy

    return ZImageLatentsCachingStrategy(*args, **kwargs)


def _qwen_image_2_1_latents_caching_strategy(*args, **kwargs):
    from library.models.qwen_image_2_1.strategy import QwenImage21LatentCache

    return QwenImage21LatentCache(*args, **kwargs)


def _moss_latents_caching_strategy(*args, **kwargs):
    from library.models.moss_image.strategy import MossImageLatentCache

    return MossImageLatentCache(*args, **kwargs)


def get_models_for_text_encoding(args, accelerator, text_encoders):
    if args.cache_text_encoder_outputs:
        return None  # no text encoders needed for encoding
    return text_encoders
