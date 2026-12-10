from __future__ import annotations

from functools import partial

import pytest
import torch

from library.models.krea2_raw import attention_backend
from library.models.krea2_raw.dit import TextFusionTransformer, _mask
from library.training.compat_matrix import check_training_compat


def _codes(items) -> set[str]:
    return {item.code for item in items}


@pytest.mark.parametrize("attn_mode", [None, "torch", "flash", "sdpa", "cudnn", "cudnn_sdpa"])
def test_krea2_compat_accepts_supported_attention_modes(attn_mode) -> None:
    result = check_training_compat(
        {
            "model_family": "krea2_raw",
            "attn_mode": attn_mode,
            "compile_dynamic_seq": False,
            "compile_inductor_mode": "default",
            "selective_checkpoint": "off",
            "v100_flash_stability": "off",
        }
    )

    assert result.ok


@pytest.mark.parametrize("policy", ["strict", "warn", "allow"])
@pytest.mark.parametrize(
    "dropout_config",
    [
        {"caption_dropout_rate": "0.25"},
        {"datasets": [{"caption_dropout_rate": 0.25}]},
        {"datasets": [{"subsets": [{"caption_dropout_rate": 0.25}]}]},
    ],
    ids=["top-level", "dataset", "subset"],
)
def test_krea2_compat_rejects_flash_with_whole_caption_dropout(policy, dropout_config) -> None:
    result = check_training_compat(
        {"model_family": "krea2_raw", "attn_mode": " FLASH ", **dropout_config},
        unverified_policy=policy,
    )

    assert ("krea2_flash_caption_dropout", "caption_dropout_rate") in {
        (issue.code, issue.key) for issue in result.errors
    }


@pytest.mark.parametrize("attn_mode", ["", "torch", "sdpa"])
def test_krea2_compat_preserves_caption_dropout_without_explicit_flash(attn_mode) -> None:
    result = check_training_compat(
        {"model_family": "krea2_raw", "attn_mode": attn_mode, "caption_dropout_rate": 0.25}
    )

    assert result.ok


@pytest.mark.parametrize(
    ("attn_mode", "second_sample_has_text"),
    [("flash", False), ("flash", True), ("torch", False)],
)
def test_krea2_text_refiner_rejects_only_empty_flash_sequences(
    monkeypatch, attn_mode, second_sample_has_text
) -> None:
    fusion = TextFusionTransformer(num_txt_layers=1, txt_dim=8, heads=2, multiplier=1)
    for block in fusion.refiner_blocks:
        block.attn.attn_mode = attn_mode
    monkeypatch.setattr(
        attention_backend,
        "_flash_varlen_attention",
        partial(attention_backend._cudnn_attention, gqa=False),
    )
    context = torch.ones(2, 3, 1, 8)
    mask = _mask(torch.tensor([[True, False, True], [False, second_sample_has_text, False]]))

    if attn_mode == "flash" and not second_sample_has_text:
        with pytest.raises(ValueError, match="all-masked empty text sequence"):
            fusion(context, mask=mask)
    else:
        assert fusion(context, mask=mask).shape == (2, 3, 8)


def test_krea2_text_refiner_accepts_2d_mask_check() -> None:
    fusion = TextFusionTransformer(num_txt_layers=1, txt_dim=8, heads=2, multiplier=1)
    for block in fusion.refiner_blocks:
        block.attn.attn_mode = "flash"
    context = torch.ones(2, 3, 1, 8)
    empty_2d_mask = torch.tensor([[True, False, True], [False, False, False]])

    with pytest.raises(ValueError, match="all-masked empty text sequence"):
        fusion(context, mask=empty_2d_mask)


@pytest.mark.parametrize(
    ("patch", "code"),
    [
        ({"attn_mode": "xformers"}, "krea2_invalid_attn_mode"),
        ({"attn_mode": "native"}, "krea2_invalid_attn_mode"),
        ({"compile_inductor_mode": "reduce-overhead"}, "krea2_compile_inductor_mode"),
        ({"selective_checkpoint": "mlp_only"}, "krea2_selective_checkpoint"),
        ({"v100_flash_stability": "safe"}, "krea2_v100_flash_stability"),
    ],
)
def test_krea2_compat_rejects_unsupported_family_options(patch, code) -> None:
    config = {
        "model_family": "krea2_raw",
        "attn_mode": "torch",
        "compile_dynamic_seq": False,
        "compile_inductor_mode": "default",
        "selective_checkpoint": "off",
        "v100_flash_stability": "off",
    }
    config.update(patch)

    result = check_training_compat(config)

    assert code in _codes(result.errors)


def test_krea2_compat_disables_dynamic_sequence_inherited_from_base() -> None:
    result = check_training_compat(
        {
            "model_family": "krea2_raw",
            "attn_mode": "flash",
            "compile_dynamic_seq": True,
            "compile_inductor_mode": "default",
            "selective_checkpoint": "off",
            "v100_flash_stability": "off",
        }
    )

    assert result.ok
    assert "krea2_compile_dynamic_seq" in _codes(result.warnings)
    assert [(item.key, item.value) for item in result.mutations] == [
        ("compile_dynamic_seq", False)
    ]


def test_krea2_compat_disables_per_band_sequence() -> None:
    result = check_training_compat(
        {
            "model_family": "krea2_raw",
            "attn_mode": "flash",
            "compile_dynamic_seq": False,
            "compile_seq_bands": True,
            "compile_inductor_mode": "default",
            "selective_checkpoint": "off",
            "v100_flash_stability": "off",
        }
    )

    assert result.ok
    assert "krea2_compile_seq_bands" in _codes(result.warnings)
    assert [(item.key, item.value) for item in result.mutations] == [
        ("compile_seq_bands", False)
    ]


def test_anima_keeps_general_attention_and_compile_options() -> None:
    result = check_training_compat(
        {
            "model_family": "anima",
            "attn_mode": "xformers",
            "compile_dynamic_seq": True,
            "compile_inductor_mode": "max-autotune",
            "selective_checkpoint": "mlp_only",
            "v100_flash_stability": "safe",
        }
    )

    assert not {code for code in _codes(result.errors) if code.startswith("krea2_")}
