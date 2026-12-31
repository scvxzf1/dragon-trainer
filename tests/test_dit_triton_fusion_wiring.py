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


def test_compat_fusion_warnings_and_chinese_messages():
    cases = [
        ({"torch_compile": True}, "dit_triton_fusion_compile_bypass"),
        ({"blocks_to_swap": 2}, "dit_triton_fusion_pack_block_swap"),
        ({"model_family": "moss_image", "moss_triton_fusion": "all"},
         "dit_triton_fusion_moss_overlap"),
        ({"pipeline_parallel": True}, "dit_triton_fusion_pipeline_parallel"),
    ]
    for values, code in cases:
        config = {"model_family": values.pop("model_family", "anima"), KEY: "pack"}
        config.update(values)
        result = check_training_compat(config)
        assert code in {issue.code for issue in result.warnings}
        assert code in STATIC_COMPAT_MESSAGES_ZH
        assert STATIC_COMPAT_MESSAGES_ZH[code]


@pytest.mark.parametrize("moss,env", [
    ("all", "off"), ("norm", "situ"), ("situ", "norm"),
    ("off", "all"), ("off", "norm"), ("off", "situ"), ("off", "1"),
])
@pytest.mark.parametrize("dit,keep_rope,overlap", [
    ("rope", True, False), ("RoPE, rope", True, False), ("off", False, False),
    ("auto", True, True), ("all", True, True), ("norm,rope", True, True),
    ("act,rope", True, True), ("rope,pack", True, True),
    ("pack", False, True), ("norm", False, True), ("act", False, True),
])
def test_moss_fusion_resolution_and_compat_warnings(monkeypatch, moss, env, dit, keep_rope, overlap):
    monkeypatch.setenv("MOSS_TRITON_FUSION", env)
    monkeypatch.setenv("DRAGON_DIT_TRITON_FUSION", "all")
    args = SimpleNamespace(model_family="moss_image", moss_triton_fusion=moss, dit_triton_fusion=dit,
                           blocks_to_swap=2, gradient_checkpointing=True)
    result = check_training_compat(args)
    codes = {issue.code for issue in result.warnings}
    assert ("dit_triton_fusion_moss_overlap" in codes) == overlap
    assert "dit_triton_fusion_pack_block_swap" not in codes
    assert all(issue.key not in {KEY, "moss_triton_fusion"} for issue in result.errors)

    resolved = model_loading.resolve_moss_fusion_args(args)
    local = moss if moss != "off" else env
    expected = {"all": "norm,act", "1": "norm,act", "norm": "norm", "situ": "act"}[local]
    if keep_rope:
        expected += ",rope"
    assert resolved.dit_triton_fusion == expected
    assert args.dit_triton_fusion == dit


@pytest.mark.parametrize("dit,env,swap,warning", [
    ("off", "all", {"blocks_to_swap": 2}, True),
    ("off", "pack", {"auto_block_swap": True}, True),
    ("off", "auto", {"blocks_to_swap": 2}, False),
    ("rope", "pack", {"blocks_to_swap": 2}, False),
    ("pack,rope", "off", {"blocks_to_swap": 2}, True),
    ("all", "off", {"blocks_to_swap": 0}, False),
    ("pack", "off", {"blocks_to_swap": 2, "pipeline_parallel": True}, False),
])
def test_pack_warning_uses_shared_fallback_without_changing_runtime(monkeypatch, dit, env, swap, warning):
    monkeypatch.setenv("MOSS_TRITON_FUSION", "false")
    monkeypatch.setenv("DRAGON_DIT_TRITON_FUSION", env)
    ops.set_dit_triton_fusion_mode("norm")
    triton_ops.set_moss_triton_fusion_mode("situ")
    result = check_training_compat({"model_family": "moss_image", KEY: dit, **swap})
    codes = {issue.code for issue in result.warnings}
    assert ("dit_triton_fusion_pack_block_swap" in codes) == warning
    assert "dit_triton_fusion_moss_overlap" not in codes
    assert ops.dit_triton_fusion_mode() == "norm"
    assert triton_ops.moss_triton_fusion_mode() == "situ"


def test_auto_block_swap_warns_only_when_moss_keeps_pack():
    config = {"model_family": "moss_image", KEY: "pack", "blocks_to_swap": 0,
              "auto_block_swap": True, "gradient_checkpointing": True}
    code = "dit_triton_fusion_pack_block_swap"
    shared = check_training_compat({**config, "moss_triton_fusion": "off"})
    overridden = check_training_compat({**config, "moss_triton_fusion": "all"})
    assert code in {issue.code for issue in shared.warnings}
    assert code not in {issue.code for issue in overridden.warnings}


def test_moss_env_only_overrides_moss_and_suppresses_jetfire_overlap(monkeypatch):
    monkeypatch.setenv("MOSS_TRITON_FUSION", "on")
    config = {KEY: "all", "blocks_to_swap": 2, "base_compute": "jetfire", "jetfire_fused_nonlinear": True}
    for family, expected in (
        ("moss_image", {"dit_triton_fusion_moss_overlap"}),
        ("anima", {"dit_triton_fusion_pack_block_swap", "dit_triton_fusion_jetfire_fused_overlap"}),
    ):
        result = check_training_compat({**config, "model_family": family})
        assert {issue.code for issue in result.warnings if issue.code.startswith(KEY)} == expected


def test_jetfire_triton_fallback_has_nonblocking_chinese_message():
    result = check_training_compat(
        {"base_compute": "jetfire", "jetfire_fused_nonlinear": True, "mixed_precision": "fp16"},
        device_capability=(7, 5), unverified_policy="strict",
    )
    code = "jetfire_fused_nonlinear_triton"
    assert code in {issue.code for issue in result.warnings}
    assert result.ok and not result.errors
    assert "Triton" in STATIC_COMPAT_MESSAGES_ZH[code]
    assert "qtip_4b_jetfire" in STATIC_COMPAT_MESSAGES_ZH["invalid_moss_compute_profile"]
    for family in ("moss_image", "qwen_image_2_1", "z_image"):
        message = STATIC_COMPAT_MESSAGES_ZH[f"{family}_base_compute"]
        assert "w8a8_fp8" in message and "w8a8_mxfp8" in message


@pytest.mark.parametrize("family", FAMILIES)
def test_jetfire_overlap_tracks_only_competing_eager_producers(family):
    code = "dit_triton_fusion_jetfire_fused_overlap"
    config = {"model_family": family, "base_compute": "block_int8", "jetfire_fused_nonlinear": True}

    def overlaps(mode, **overrides):
        result = check_training_compat({**config, KEY: mode, **overrides})
        return code in {issue.code for issue in result.warnings}

    for mode in ("auto", "all", "norm", "RoPE, Norm", "on"):
        assert overlaps(mode), mode
    for mode in ("off", "pack", "rope", "rope,pack"):
        assert not overlaps(mode), mode
    for mode in ("act", "act,rope"):
        assert overlaps(mode) == (family != "anima"), mode
    assert not overlaps("auto", jetfire_fused_nonlinear=False)
    assert not overlaps("auto", base_compute="bf16")
    assert not overlaps("auto", torch_compile=True)
    assert not overlaps("auto", pipeline_parallel=True)
    if family == "moss_image":
        assert not overlaps("auto", moss_triton_fusion="situ")


def test_compat_qwen_pack_block_swap_exemption():
    for transfer in ("bf16", "bfloat16"):
        supported = check_training_compat({
            "model_family": "qwen_image_2_1",
            KEY: "all",
            "blocks_to_swap": 16,
            "base_compute": "bf16",
            "block_swap_transfer_dtype": transfer,
        })
        assert "dit_triton_fusion_pack_block_swap" not in {issue.code for issue in supported.warnings}

    for overrides in ({"block_swap_transfer_dtype": "fp8"}, {"base_compute": "w8a8_jetfire"}):
        result = check_training_compat({
            "model_family": "qwen_image_2_1",
            KEY: "all",
            "blocks_to_swap": 16,
            **overrides,
        })
        assert "dit_triton_fusion_pack_block_swap" in {issue.code for issue in result.warnings}


def test_fusion_summary_logging_for_each_family(caplog):
    from library.ops.fusion_config import log_dit_triton_fusion_summary

    caplog.set_level("INFO")
    ops.configure_dit_triton_fusion("norm,pack")
    for family in FAMILIES:
        summary = log_dit_triton_fusion_summary(family, installed=2, packed=3)
        assert summary == {
            "family": family, "mode": "norm,pack", "norm": True, "act": False,
            "rope": False, "pack": True, "installed": 2, "packed": 3,
        }
    assert sum(
        "[dit_triton_fusion][inference] family=" in record.message
        for record in caplog.records
    ) == len(FAMILIES)


@pytest.mark.parametrize("with_lora", [False, True])
def test_krea2_inference_installs_pack_and_logs_after_lora(monkeypatch, caplog, with_lora):
    from library.inference import models
    from library.models.krea2_raw import eager_fusion
    from library.models.krea2_raw import inference_runner as runner
    from library.ops import fusion_config
    from networks import lora_anima

    dit = torch.nn.Linear(2, 2)
    events = []
    network = SimpleNamespace(
        cfg=SimpleNamespace(model_family="krea2_raw"),
        apply_to=lambda *args, **kwargs: events.append("apply"),
        load_state_dict=lambda *args, **kwargs: events.append("load_state_dict") or SimpleNamespace(
            missing_keys=[], unexpected_keys=[],
        ),
        to=lambda *args, **kwargs: network,
        eval=lambda: network,
    )
    monkeypatch.setattr(runner, "load_krea2_dit", lambda *args, **kwargs: dit)
    monkeypatch.setattr(runner, "prepare_krea2_attention", lambda *args, **kwargs: "torch")
    monkeypatch.setattr(
        "library.quantization.qtip_inference.log_qtip_inference_summary",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(eager_fusion, "install_krea2_packed_projections", lambda model: events.append("pack") or 1)
    original_summary = fusion_config.log_dit_triton_fusion_summary

    def log_summary(*args, **kwargs):
        events.append("summary")
        return original_summary(*args, **kwargs)

    monkeypatch.setattr(fusion_config, "log_dit_triton_fusion_summary", log_summary)
    caplog.set_level("INFO")
    if with_lora:
        monkeypatch.setattr(
            models, "_load_lora_state_dict_for_inference",
            lambda *args: {"lora_unet_x": torch.ones(1)},
        )
        monkeypatch.setattr(models, "_read_lora_metadata", lambda *args: {})
        monkeypatch.setattr(models, "_resolve_lora_multiplier_for_index", lambda *args: 1.0)
        monkeypatch.setattr(lora_anima, "create_network_from_weights", lambda **kwargs: (network, {}))
    args = SimpleNamespace(
        dit="dit", lora_weight=["adapter"] if with_lora else None,
        compile=False, compile_blocks=False, attn_mode="torch",
        lora_multiplier=[1.0],
    )
    ops.configure_dit_triton_fusion("pack")
    loaded, attached = runner.load_krea2_dit_for_inference(args, torch.device("cpu"), torch.float32)
    assert loaded is dit
    assert attached is (network if with_lora else None)
    assert events == (["apply", "load_state_dict", "pack", "summary"] if with_lora else ["pack", "summary"])
    assert any("family=krea2_raw" in record.message for record in caplog.records)


@pytest.mark.parametrize("swap_marker", ["blocks_to_swap", "_z_image_block_swap_adapter"])
def test_z_image_skips_pack_when_block_swap_is_active(monkeypatch, swap_marker):
    from library.models.z_image import eager_fusion

    class FakeFeedForward:
        def forward(self, value):
            return value

    class FakeAttention:
        processor = object()

    class FakeBlock:
        modulation = False

        def __init__(self):
            self.feed_forward = FakeFeedForward()
            self.attention = FakeAttention()

    class FakeModel:
        def modules(self):
            return [block]

    block = FakeBlock()
    model = FakeModel()
    setattr(model, swap_marker, 1 if swap_marker == "blocks_to_swap" else object())
    monkeypatch.setattr(eager_fusion, "ZImageTransformerBlock", FakeBlock)
    monkeypatch.setattr(eager_fusion, "FeedForward", FakeFeedForward)
    ops.configure_dit_triton_fusion("act,pack")

    assert eager_fusion.install_z_image_eager_fusion(model) == 1
    assert block.feed_forward._z_act is True
    assert block.feed_forward._z_pack is False


def test_webui_options_match_ops():
    assert KEY in metadata.get_groups()["groups"]["Performance"]
    for lang in ("zh", "en", "ko"):
        for field in (KEY, "moss_triton_fusion"):
            assert "rope" in metadata.FIELD_HELP[field][lang] and "pack" in metadata.FIELD_HELP[field][lang]
        assert "mem_efficient" in metadata.FIELD_HELP["attn_mode"][lang]
        assert "retain_attention" in metadata.FIELD_HELP["selective_checkpoint"][lang]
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


def test_moss_resolved_fusion_args_reach_qtip_before_swap(monkeypatch):
    from library.quantization import qtip_linear

    args = SimpleNamespace(
        model_family="moss_image", moss_triton_fusion="situ", dit_triton_fusion="all", auto_block_swap=True
    )
    model = SimpleNamespace(_qtip_family="moss_image")
    events = []

    def load(trainer, resolved, dtype, accelerator, encoders):
        events.append(("load", ops.dit_triton_fusion_mode(), resolved.dit_triton_fusion))
        return model, encoders

    def validate(loaded, resolved):
        events.append(("validate", loaded, resolved.dit_triton_fusion))

    monkeypatch.setattr(model_loading, "_load_moss_dit", load)
    monkeypatch.setattr(model_loading, "validate_qtip_training", validate)
    monkeypatch.setattr(qtip_linear, "enable_qtip_block_swap", lambda m: events.append(("swap", m)))
    model_loading.load_unet_lazily(None, args, torch.float32, None, [])
    assert events == [("load", "act,rope", "act,rope"), ("validate", model, "act,rope"), ("swap", model)]
    assert args.dit_triton_fusion == "all"


def _moss_model():
    return MOSSImageTransformer(dim=64, ffn_dim=128, num_heads=4, num_layers=1, text_dim=32).eval()


@pytest.mark.parametrize("local,env,dit_mode,expected", [
    ("off", "off", "all", (True, True, True, True)),
    ("off", "situ", "all", (True, False, True, False)),
    ("norm", "situ", "all", (False, True, True, False)),
    ("all", "off", "all", (True, True, True, False)),
    ("all", "off", "rope", (True, True, True, False)),
    ("all", "off", "pack", (True, True, False, False)),
    ("all", "off", "off", (True, True, False, False)),
])
def test_moss_loader_priority(monkeypatch, local, env, dit_mode, expected):
    from library.models.moss_image import weights

    monkeypatch.setenv("MOSS_TRITON_FUSION", env)
    monkeypatch.setenv("DRAGON_DIT_TRITON_FUSION", "all")
    monkeypatch.setattr(weights, "load_moss_transformer", lambda *args, **kwargs: _moss_model())
    args = SimpleNamespace(model_family="moss_image", pretrained_model_name_or_path="unused",
                           moss_triton_fusion=local, dit_triton_fusion=dit_mode)
    model_loading.load_unet_lazily(SimpleNamespace(), args, torch.float32, SimpleNamespace(device="cpu"), [])
    assert args.dit_triton_fusion == dit_mode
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
    ).to(dtype=torch.bfloat16)
    original_mlp = dit.transformer_blocks[0].img_mlp
    adapter = object()

    def attach_lora(args, model, device, dtype):
        assert model.transformer_blocks[0].img_mlp is original_mlp
        return adapter

    monkeypatch.setattr(qwen_runner, "load_qwen_image_2_1_transformer", lambda *args, **kwargs: dit)
    monkeypatch.setattr(qwen_runner, "_load_plain_lora", attach_lora)
    ops.configure_dit_triton_fusion(mode)
    loaded, network = qwen_runner.load_qwen_image_2_1_dit_for_inference(
        SimpleNamespace(dit="dit"), torch.device("cpu"), torch.bfloat16
    )

    assert loaded is dit
    assert network is adapter
    if mode == "pack":
        assert isinstance(loaded.transformer_blocks[0].img_mlp, FrozenQwenImage21SwiGLU)
    else:
        assert loaded.transformer_blocks[0].img_mlp is original_mlp
    latent = forward_for_loss(
        loaded,
        torch.randn(1, 64, 2, 4, dtype=torch.bfloat16),
        torch.randn(1, 6, 4096, dtype=torch.bfloat16),
        torch.ones(1, 6, dtype=torch.bool),
        torch.tensor([0.5]),
    )
    assert torch.isfinite(latent).all()


@torch.no_grad()
@torch.random.fork_rng(devices=[])
def test_qwen_runner_packs_qkv_when_plain_lora_attached(monkeypatch):
    from diffusers import QwenImage21Transformer2DModel
    from library.models.qwen_image_2_1 import inference_runner as qwen_runner
    from library.models.qwen_image_2_1.family import forward_for_loss
    from library.models.qwen_image_2_1.fused_mlp import FrozenQwenImage21SwiGLU
    from networks.lora_modules.lora import LoRAModule

    torch.manual_seed(42)
    dit = QwenImage21Transformer2DModel(
        num_layers=1, attention_head_dim=16, num_attention_heads=4, axes_dims_rope=(4, 6, 6),
    ).to(dtype=torch.bfloat16).requires_grad_(False).eval()
    block = dit.transformer_blocks[0]
    inputs = (
        torch.randn(1, 64, 2, 4, dtype=torch.bfloat16),
        torch.randn(1, 6, 4096, dtype=torch.bfloat16),
        torch.ones(1, 6, dtype=torch.bool),
        torch.tensor([0.5]),
    )
    # Check each adapter before downstream layers attenuate its BF16 delta.
    probe = inputs[0].flatten(2).transpose(1, 2).contiguous()
    eager_qkv = []
    loras = []
    for name in ("to_q", "to_k", "to_v"):
        projection = getattr(block.attn, name)
        base = projection(probe)
        lora = LoRAModule(name, projection, lora_dim=4, alpha=4).to(dtype=torch.bfloat16).eval()
        lora.lora_up.weight.normal_(std=0.1)
        lora.apply_to()
        adapted = projection(probe)
        assert not torch.allclose(adapted, base, rtol=0.016, atol=0.016), name
        eager_qkv.append(adapted)
        loras.append(lora)
    network = SimpleNamespace(unet_loras=loras)
    eager = forward_for_loss(dit, *inputs)

    monkeypatch.setattr(qwen_runner, "load_qwen_image_2_1_transformer", lambda *args, **kwargs: dit)
    monkeypatch.setattr(qwen_runner, "_load_plain_lora", lambda *args, **kwargs: network)
    ops.configure_dit_triton_fusion("pack")
    loaded, attached = qwen_runner.load_qwen_image_2_1_dit_for_inference(
        SimpleNamespace(dit="dit"), torch.device("cpu"), torch.bfloat16
    )

    assert loaded is dit
    assert attached is network
    assert isinstance(block.img_mlp, FrozenQwenImage21SwiGLU)
    assert "packed_qkv" in block.attn._modules
    torch.testing.assert_close(block.attn.packed_qkv(probe), tuple(eager_qkv))
    latent = forward_for_loss(loaded, *inputs)
    assert torch.isfinite(latent).all()
    torch.testing.assert_close(latent, eager)


@pytest.mark.parametrize("mode,qtip,packed", [
    ("off", False, False), ("pack", True, False), ("pack", False, True),
])
@torch.no_grad()
def test_moss_runner_freezes_non_qtip_dit_for_pack_fusion(monkeypatch, mode, qtip, packed):
    from library.models.moss_image import inference_runner as moss_runner

    dit = _moss_model()
    if qtip:
        dit._qtip_family = "moss_image"
    inputs = (torch.randn(1, 128, 2, 2), torch.tensor([0.5]), torch.randn(1, 3, 32))
    eager = dit(*inputs).sample
    assert dit.layers[0]._qkv_cache is None
    monkeypatch.setattr(moss_runner, "load_moss_transformer", lambda *args, **kwargs: dit)
    ops.configure_dit_triton_fusion(mode)
    loaded = moss_runner._load_moss_dit(
        SimpleNamespace(dit="dit"), torch.float32, torch.device("cpu")
    )

    assert loaded is dit
    assert loaded.layers[0].proj["q"].weight.requires_grad is not packed
    latent = loaded(*inputs).sample
    assert torch.isfinite(latent).all()
    torch.testing.assert_close(latent, eager, rtol=1e-5, atol=1e-6)
    assert (loaded.layers[0]._qkv_cache is not None) is packed
