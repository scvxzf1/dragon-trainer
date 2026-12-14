"""CPU contracts for eager DiT fusion across CLI, WebUI and family loading."""

from ast import literal_eval
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch

import inference
from library import ops
from library.models.moss_image import triton_ops
from library.models.moss_image.dit import MOSSImageTransformer
from library.training import model_loading
from library.training.cli_args import setup_parser
from library.training.compat_matrix import _COMPAT_CHECKED_KEYS, check_training_compat
from web.services.config import metadata, schema_gate
from web.services.config.compat_messages_zh import STATIC_COMPAT_MESSAGES_ZH


KEY = "dit_triton_fusion"
INFER_ARGS = ["--text_encoder", "te", "--save_path", "out", "--prompt", "a tree", "--device", "cpu"]
FAMILIES = ("anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image")


@pytest.fixture(autouse=True)
def isolate_modes(monkeypatch):
    monkeypatch.delenv("DRAGON_DIT_TRITON_FUSION", raising=False)
    monkeypatch.delenv("MOSS_TRITON_FUSION", raising=False)
    ops.set_dit_triton_fusion_mode(None)
    triton_ops.set_moss_triton_fusion_mode(None)
    yield
    ops.set_dit_triton_fusion_mode(None)
    triton_ops.set_moss_triton_fusion_mode(None)


def test_cli_and_schema_modes():
    parser = setup_parser()
    assert parser.parse_args([]).dit_triton_fusion == "off"
    assert inference.parse_args(INFER_ARGS).dit_triton_fusion == "off"
    spec = schema_gate.ensure_schema_populated()[KEY]
    assert (spec.type, spec.default) == ("str", "off")
    cases = {mode: mode for mode in ops.DIT_TRITON_FUSION_CHOICES}
    cases.update({"1": "auto", "on": "auto", "true": "auto", "0": "off", "false": "off",
                  "RoPE, norm,rope": "norm,rope", "pack,act": "act,pack"})
    for raw, expected in cases.items():
        flags = ["--dit_triton_fusion", raw]
        assert parser.parse_args(flags).dit_triton_fusion == expected
        assert inference.parse_args([*INFER_ARGS, *flags]).dit_triton_fusion == expected
        assert schema_gate.normalize_patch_values({KEY: raw}) == ({KEY: expected}, [], [])
    for raw, expected in ((True, "auto"), (False, "off"), (1, "auto"), (0, "off")):
        assert schema_gate.normalize_patch_values({KEY: raw}) == ({KEY: expected}, [], [])
    for raw in ("auto,pack", "norm,", "unknown"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--dit_triton_fusion", raw])
        with pytest.raises(SystemExit):
            inference.parse_args([*INFER_ARGS, "--dit_triton_fusion", raw])
        assert schema_gate.validate_patch_values({KEY: raw})[0]


@pytest.mark.parametrize("family", FAMILIES)
def test_compat_across_families(family):
    assert KEY in _COMPAT_CHECKED_KEYS
    for mode in (*ops.DIT_TRITON_FUSION_CHOICES, "on", "norm,act"):
        result = check_training_compat({"model_family": family, KEY: mode})
        assert all(issue.key != KEY for issue in result.errors)
    for policy in ("strict", "warn", "allow"):
        result = check_training_compat({"model_family": family, KEY: "auto,pack"}, unverified_policy=policy)
        assert "invalid_dit_triton_fusion" in {issue.code for issue in result.errors}
    assert "invalid_dit_triton_fusion" in STATIC_COMPAT_MESSAGES_ZH


def test_webui_options_match_ops():
    assert KEY in metadata.get_groups()["groups"]["Performance"]
    assert all(metadata.FIELD_HELP[KEY][lang] for lang in ("en", "ko"))
    domain = Path(__file__).resolve().parents[1] / "web/frontend-next/src/features/training-config/domain"
    labels = (domain / "labels-options.js").read_text(encoding="utf-8")
    choices = re.search(rf"^\s*{KEY}: (\[[^\n]+\]),", labels, re.MULTILINE)
    assert choices and tuple(literal_eval(choices[1])) == ops.DIT_TRITON_FUSION_CHOICES
    resources = (domain / "help/resources.js").read_text(encoding="utf-8")
    entry = re.search(rf"^  {KEY}: \{{\n(.*?)^  \}},", resources, re.MULTILINE | re.DOTALL)
    assert entry and tuple(re.findall(r"\{\s*value: '([^']+)'", entry[1])) == ops.DIT_TRITON_FUSION_CHOICES


@pytest.mark.parametrize("family", FAMILIES)
def test_training_configures_before_dispatch_and_resets(monkeypatch, family):
    modes = []

    def load(*args):
        modes.append(ops.dit_triton_fusion_mode())
        return torch.nn.Identity(), []

    loader = {"krea2_raw": "krea2", "moss_image": "moss"}.get(family, family)
    monkeypatch.setattr(model_loading, f"_load_{loader}_dit", load)
    monkeypatch.setenv("DRAGON_DIT_TRITON_FUSION", "act")
    for mode in ("pack,norm", "off", None):
        args = SimpleNamespace(model_family=family)
        if mode is not None:
            args.dit_triton_fusion = mode
        model_loading.load_unet_lazily(None, args, torch.float32, None, [])
    assert modes == ["norm,pack", "act", "act"]


def _moss_model():
    return MOSSImageTransformer(dim=64, ffn_dim=128, num_heads=4, num_layers=1, text_dim=32).eval()


@pytest.mark.parametrize("local,env,expected", [
    ("off", "off", (True, True, True, True)),
    ("off", "situ", (True, False, False, False)),
    ("norm", "situ", (False, True, False, False)),
    ("all", "off", (True, True, False, False)),
])
def test_moss_loader_priority(monkeypatch, local, env, expected):
    from library.models.moss_image import weights

    monkeypatch.setenv("MOSS_TRITON_FUSION", env)
    monkeypatch.setenv("DRAGON_DIT_TRITON_FUSION", "all")
    monkeypatch.setattr(weights, "load_moss_transformer", lambda *args, **kwargs: _moss_model())
    args = SimpleNamespace(model_family="moss_image", pretrained_model_name_or_path="unused",
                           moss_triton_fusion=local, dit_triton_fusion="all")
    model_loading.load_unet_lazily(SimpleNamespace(), args, torch.float32, SimpleNamespace(device="cpu"), [])
    assert args.dit_triton_fusion == "all"
    assert (triton_ops.situ_fusion_enabled(), triton_ops.norm_fusion_enabled(),
            ops.rope_fusion_enabled(), ops.pack_fusion_enabled()) == expected


@pytest.mark.parametrize("family", ["qwen_image_2_1", "moss_image"])
def test_inference_configures_pack_before_generation(monkeypatch, family):
    args = inference.parse_args([*INFER_ARGS, "--model_family", family, "--dit_triton_fusion", "pack"])
    monkeypatch.setattr(inference, "parse_args", lambda: args)
    modes = []

    def generate(args, settings):
        modes.append(ops.dit_triton_fusion_mode())

    runner = SimpleNamespace(generate_latent=generate, save_output=lambda *args: None)
    monkeypatch.setattr(inference, "prepare_inference_family", lambda *args: runner)
    inference.main()
    assert modes == ["pack"]


@pytest.mark.parametrize("mode", ["off", "pack"])
@torch.no_grad()
def test_qwen_runner_installs_fusion_after_lora(monkeypatch, mode):
    from diffusers import QwenImage21Transformer2DModel
    from library.models.qwen_image_2_1 import inference_runner as qwen_runner
    from library.models.qwen_image_2_1.family import forward_for_loss
    from library.models.qwen_image_2_1.fused_mlp import FrozenQwenImage21SwiGLU

    dit = QwenImage21Transformer2DModel(
        num_layers=1, attention_head_dim=16, num_attention_heads=4, axes_dims_rope=(4, 6, 6),
    )
    original_mlp = dit.transformer_blocks[0].img_mlp
    adapter = object()

    def attach_lora(args, model, device, dtype):
        assert model.transformer_blocks[0].img_mlp is original_mlp
        return adapter

    monkeypatch.setattr(qwen_runner, "load_qwen_image_2_1_transformer", lambda *args, **kwargs: dit)
    monkeypatch.setattr(qwen_runner, "_load_plain_lora", attach_lora)
    ops.configure_dit_triton_fusion(mode)
    loaded, network = qwen_runner.load_qwen_image_2_1_dit_for_inference(
        SimpleNamespace(dit="dit"), torch.device("cpu"), torch.float32
    )

    assert loaded is dit
    assert network is adapter
    if mode == "pack":
        assert isinstance(loaded.transformer_blocks[0].img_mlp, FrozenQwenImage21SwiGLU)
    else:
        assert loaded.transformer_blocks[0].img_mlp is original_mlp
    latent = forward_for_loss(loaded, torch.randn(1, 64, 2, 4), torch.randn(1, 6, 4096),
                              torch.ones(1, 6, dtype=torch.bool), torch.tensor([0.5]))
    assert torch.isfinite(latent).all()


@pytest.mark.parametrize("mode,qtip,packed", [
    ("off", False, False), ("pack", True, False), ("pack", False, True),
])
@torch.no_grad()
def test_moss_runner_freezes_non_qtip_dit_for_pack_fusion(monkeypatch, mode, qtip, packed):
    from library.models.moss_image import inference_runner as moss_runner

    dit = _moss_model()
    if qtip:
        dit._qtip_family = "moss_image"
    monkeypatch.setattr(moss_runner, "load_moss_transformer", lambda *args, **kwargs: dit)
    ops.configure_dit_triton_fusion(mode)
    loaded = moss_runner._load_moss_dit(
        SimpleNamespace(dit="dit"), torch.float32, torch.device("cpu")
    )

    assert loaded is dit
    assert loaded.layers[0].proj["q"].weight.requires_grad is not packed
    latent = loaded(torch.randn(1, 128, 2, 2), torch.tensor([0.5]), torch.randn(1, 3, 32)).sample
    assert torch.isfinite(latent).all()
    assert (loaded.layers[0]._qkv_cache is not None) is packed
