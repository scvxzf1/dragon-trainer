"""Verify cache_audit delegates strategy construction to the training plugins."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from web.services.config import cache_audit


class _RecordingPlugin:
    def __init__(self, family: str) -> None:
        self.family = family
        self.latent_calls: list[SimpleNamespace] = []
        self.text_calls: list[tuple[SimpleNamespace, torch.dtype]] = []

    def build_latent_cache_strategy(self, args: SimpleNamespace):
        self.latent_calls.append(args)
        return SimpleNamespace(kind="latent", family=self.family, args=args)

    def build_text_cache_strategy(self, args: SimpleNamespace, weight_dtype: torch.dtype):
        self.text_calls.append((args, weight_dtype))
        return SimpleNamespace(kind="text", family=self.family, args=args, weight_dtype=weight_dtype)


@pytest.mark.parametrize(
    "family",
    ["anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"],
)
def test_latent_and_text_strategies_delegate_to_family_plugin(
    monkeypatch: pytest.MonkeyPatch,
    family: str,
) -> None:
    plugin = _RecordingPlugin(family)
    monkeypatch.setattr(
        cache_audit,
        "get_family_plugin",
        lambda requested, capability: plugin if requested == family and capability == "cache" else None,
    )
    cfg = {
        "vae": "models/vae.safetensors",
        "qwen3": "models/te.safetensors",
        "tokenizer_path": "models/tok",
        "t5_tokenizer_path": "models/t5_tok",
        "vocab_pack_path": "models/vocab.json",
        "pretrained_model_name_or_path": "models/dit.safetensors",
        "require_cache_identity": True,
        "use_shuffled_caption_variants": True,
        "cache_llm_adapter_outputs": True,
        "moss_te_quantization": "bf16",
        "max_token_length": 2048,
        "mixed_precision": "fp16",
        "qwen_image_2_1_task": "edit",
    }

    latent = cache_audit._latent_strategy(family, skip_check=True, cfg=cfg)
    text = cache_audit._text_strategy(family, skip_check=False, cfg=cfg)

    assert latent.family == family
    assert len(plugin.latent_calls) == 1
    l_args = plugin.latent_calls[0]
    assert l_args.vae == "models/vae.safetensors"
    assert l_args.skip_cache_check is True
    assert l_args.require_cache_identity is True

    assert text.family == family
    assert len(plugin.text_calls) == 1
    t_args, dtype = plugin.text_calls[0]
    assert dtype == torch.float16
    assert t_args.skip_cache_check is False
    assert t_args.require_cache_identity is True
    assert t_args.use_shuffled_caption_variants is True
    assert t_args.cache_llm_adapter_outputs is True
    assert t_args.qwen3 == "models/te.safetensors"
    assert t_args.tokenizer_path == "models/tok"
    assert t_args.t5_tokenizer_path == "models/t5_tok"
    assert t_args.vocab_pack_path == "models/vocab.json"
    assert t_args.pretrained_model_name_or_path == "models/dit.safetensors"
    assert t_args.moss_te_quantization == "bf16"
    assert t_args.max_token_length == 2048
    assert t_args.qwen_image_2_1_task == ("edit" if family == "qwen_image_2_1" else "t2i")


@pytest.mark.parametrize("use_variants", [False, True])
def test_moss_text_strategy_forwards_caption_variants_and_identity(
    use_variants: bool,
) -> None:
    cfg = {
        "qwen3": "models/moss_te",
        "moss_te_quantization": "nf4",
        "max_token_length": 1024,
        "require_cache_identity": True,
        "use_shuffled_caption_variants": use_variants,
        "mixed_precision": "bf16",
    }
    strategy = cache_audit._text_strategy("moss_image", skip_check=False, cfg=cfg)
    assert strategy.use_shuffled_caption_variants is use_variants
    assert strategy.max_text_tokens == 1024
    assert strategy.quantization == "nf4"


def test_real_plugins_build_expected_identity_and_require_flags() -> None:
    cfg = {
        "vae": "models/example_vae.safetensors",
        "qwen3": "models/example_qwen3",
        "t5_tokenizer_path": "models/example_t5_tok",
        "vocab_pack_path": "models/example_vocab.json",
        "require_cache_identity": True,
        "mixed_precision": "bf16",
    }
    anima_text = cache_audit._text_strategy("anima", skip_check=False, cfg=cfg)
    assert anima_text.require_cache_identity is True
    assert anima_text.identity_inputs["vocab_pack"] == "models/example_vocab.json"
    assert anima_text.identity_inputs["t5_tokenizer"] == "models/example_t5_tok"

    krea_latent = cache_audit._latent_strategy("krea2_raw", skip_check=False, cfg=cfg)
    assert krea_latent.require_cache_identity is True
    assert krea_latent.cache_identity["family"] == "krea2_raw"

    z_text = cache_audit._text_strategy("z_image", skip_check=False, cfg=cfg)
    assert z_text.require_cache_identity is True
    assert z_text.identity_inputs["text_encoder"] == "models/example_qwen3"
    assert z_text.identity_inputs["compute_dtype"] == torch.bfloat16
