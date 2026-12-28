from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from library.anima.lora_targets import anima_target_kwargs
from library.config.schema import get_schema, populate_schema
from library.models.family_plugins import get_family_plugin
from library.models.krea2_raw.lora_targets import krea2_target_kwargs
from library.models.lora_target_presets import (
    DEFAULT_LORA_TARGET_PRESET,
    LORA_TARGET_PRESETS,
    normalize_lora_target_preset,
)
from library.models.moss_image.lora_targets import moss_image_target_kwargs
from library.models.qwen_image_2_1.lora_targets import qwen_image_2_1_target_kwargs
from library.models.z_image.lora_targets import z_image_target_kwargs
from library.training import bootstrap
from library.training.cli_args import setup_parser
from networks.lora_anima import create_network


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.ModuleDict({name: nn.Linear(4, 4) for name in "qkvo"})
        self.cross_attn = nn.ModuleDict({name: nn.Linear(4, 4) for name in "qkvo"})
        self.mlp = nn.ModuleDict({"layer1": nn.Linear(4, 4), "layer2": nn.Linear(4, 4)})
        self.adaln_fused_down = nn.Sequential(nn.Identity(), nn.Linear(4, 4))
        self.adaln_up_self_attn = nn.Linear(4, 4)
        self.adaln_modulation_self_attn = nn.Sequential(nn.Identity(), nn.Linear(4, 4))


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)


class FinalLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)


class TimestepEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)


class SingleStreamBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.ModuleDict({name: nn.Linear(4, 4) for name in ("wq", "wk", "wv", "wo", "gate")})
        self.mlp = nn.ModuleDict({name: nn.Linear(4, 4) for name in ("up", "down", "gate")})


class ZImageTransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.ModuleDict({
            "to_q": nn.Linear(4, 4),
            "to_k": nn.Linear(4, 4),
            "to_v": nn.Linear(4, 4),
            "to_out": nn.Sequential(nn.Linear(4, 4)),
        })
        self.feed_forward = nn.ModuleDict({name: nn.Linear(4, 4) for name in ("w1", "w2", "w3")})
        self.adaLN_modulation = nn.Linear(4, 4)


class QwenImage21TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.ModuleDict({name: nn.Linear(4, 4) for name in ("to_q", "to_k", "to_v", "to_out")})
        self.img_mlp = nn.ModuleDict({name: nn.Linear(4, 4) for name in ("gate_layer", "proj", "out")})
        self.img_mod = nn.Linear(4, 4)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.ModuleDict({
            name: nn.Linear(4, 4)
            for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
        })


def _model_for(family: str) -> nn.Module:
    if family == "anima":
        model = nn.Module()
        model.blocks = nn.ModuleList([Block()])
        model.x_embedder = PatchEmbed()
        model.t_embedder = TimestepEmbedding()
        model.final_layer = FinalLayer()
        return model
    if family == "krea2_raw":
        model = nn.Module()
        model.blocks = nn.ModuleList([SingleStreamBlock()])
        return model
    if family == "z_image":
        model = nn.Module()
        model.transformer_blocks = nn.ModuleList([ZImageTransformerBlock()])
        return model
    if family == "qwen_image_2_1":
        model = nn.Module()
        model.transformer_blocks = nn.ModuleList([QwenImage21TransformerBlock()])
        return model
    if family == "moss_image":
        model = nn.Module()
        model.layers = nn.ModuleList([_Block()])
        return model
    raise AssertionError(family)


FACTORIES = {
    "anima": anima_target_kwargs,
    "krea2_raw": krea2_target_kwargs,
    "z_image": z_image_target_kwargs,
    "qwen_image_2_1": qwen_image_2_1_target_kwargs,
    "moss_image": moss_image_target_kwargs,
}


@pytest.mark.parametrize("value, expected", [("attn", "attn"), (" ATTN_MLP ", "attn_mlp"), ("ALL", "all")])
def test_normalize_lora_target_preset(value, expected):
    assert normalize_lora_target_preset(value) == expected


@pytest.mark.parametrize("value", [None, "", "attn-mlp", "unknown", 1])
def test_normalize_lora_target_preset_rejects_invalid(value):
    with pytest.raises(ValueError, match="lora_target_preset"):
        normalize_lora_target_preset(value)


@pytest.mark.parametrize("family", tuple(FACTORIES))
@pytest.mark.parametrize("preset", LORA_TARGET_PRESETS)
def test_real_lora_network_attaches_each_family_preset(family, preset):
    network = create_network(
        1.0,
        2,
        2,
        None,
        [],
        _model_for(family),
        model_family=family,
        **FACTORIES[family](preset),
    )
    names = {module.lora_name for module in network.unet_loras}
    assert names
    if family == "anima":
        assert any("self_attn" in name for name in names)
        assert (any("mlp" in name for name in names)) is (preset != "attn")
        assert (any("adaln" in name for name in names)) is (preset == "all")
        assert all(not any(part in name for part in ("patch_embed", "t_embedder", "final_layer")) for name in names)
    elif family == "krea2_raw":
        assert sum("attn_" in name and "gate" not in name for name in names) == 4
        assert sum("mlp_" in name for name in names) == (0 if preset == "attn" else 3)
        assert ("lora_unet_blocks_0_attn_gate" in names) is (preset == "all")
    elif family == "z_image":
        assert sum("attention_" in name for name in names) == 4
        assert sum("feed_forward_" in name for name in names) == (0 if preset == "attn" else 3)
        assert any("adaLN_modulation" in name for name in names) is (preset == "all")
    elif family == "qwen_image_2_1":
        assert sum("attn_" in name for name in names) == 4
        assert sum("img_mlp_" in name for name in names) == (0 if preset == "attn" else 3)
        assert any("img_mod" in name for name in names) is (preset == "all")
    else:
        expected = 4 if preset == "attn" else 6
        assert len(names) == expected
        assert sum("ffn_" in name for name in names) == (0 if preset == "attn" else 2)


@pytest.mark.parametrize("factory", tuple(FACTORIES.values()))
def test_target_factories_default_to_attn_mlp(factory):
    assert factory() == factory(DEFAULT_LORA_TARGET_PRESET)


@pytest.mark.parametrize("family", tuple(FACTORIES))
def test_plugins_keep_zero_argument_default(family):
    assert get_family_plugin(family, capability="training").default_lora_target_kwargs() == FACTORIES[family]()


def test_cli_and_schema_expose_normalized_preset():
    parser = setup_parser()
    args = parser.parse_args(["--lora_target_preset", " ALL "])
    assert args.lora_target_preset == "all"
    populate_schema(parser)
    schema = get_schema()["lora_target_preset"]
    assert schema.default == DEFAULT_LORA_TARGET_PRESET
    assert schema.choices == LORA_TARGET_PRESETS


def test_bootstrap_explicit_network_args_override_preset_defaults():
    args = SimpleNamespace(
        model_family="z_image",
        lora_target_preset="all",
        network_args=['exclude_patterns=["custom"]'],
    )
    kwargs = bootstrap.TrainingBootstrap.build_net_kwargs(args)
    assert kwargs["exclude_patterns"] == '["custom"]'
    assert "adaLN_modulation" in kwargs["include_patterns"]
