"""Real miniature-model plain LoRA tests for Z-Image and MOSS-Image inference."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from library import ops
from library.inference.plain_lora import attach_plain_lora
from library.models.moss_image import inference_runner as moss_runner
from library.models.moss_image.dit import MOSSImageTransformer
from library.models.moss_image.lora_targets import moss_image_target_kwargs
from library.models.z_image import inference_runner as z_image_runner
from library.models.z_image.lora_targets import z_image_target_kwargs
from networks.lora_anima import create_network


def _mini_z_image():
    return ZImageTransformer2DModel(
        all_patch_size=(2,),
        all_f_patch_size=(1,),
        in_channels=16,
        dim=64,
        n_layers=1,
        n_refiner_layers=1,
        n_heads=2,
        n_kv_heads=2,
        norm_eps=1e-5,
        qk_norm=True,
        cap_feat_dim=32,
        axes_dims=[8, 12, 12],
        axes_lens=[64, 64, 64],
    ).to(dtype=torch.float32).eval().requires_grad_(False)


def _mini_moss():
    return MOSSImageTransformer(
        dim=64,
        ffn_dim=128,
        num_heads=2,
        num_layers=1,
        text_dim=32,
        latent_channels=128,
    ).to(dtype=torch.float32).eval().requires_grad_(False)


def _forward_sample(family: str, model: torch.nn.Module):
    torch.manual_seed(17)
    if family == "z_image":
        latent = torch.randn(16, 1, 4, 4, dtype=torch.float32)
        cap = torch.randn(4, 32, dtype=torch.float32)
        return model(x=[latent], t=torch.tensor([0.5]), cap_feats=[cap]).sample[0]
    latent = torch.randn(1, 128, 2, 2, dtype=torch.float32)
    cap = torch.randn(1, 3, 32, dtype=torch.float32)
    return model(latent, torch.tensor([0.5]), cap).sample


def _save_plain_lora(tmp_path, family: str, model: torch.nn.Module, *, drop_targets: bool = False, spec="lora"):
    kwargs = z_image_target_kwargs() if family == "z_image" else moss_image_target_kwargs()
    if spec != "lora":
        kwargs[f"use_{spec}"] = True
    network = create_network(
        multiplier=1.0,
        network_dim=4,
        network_alpha=4,
        vae=None,
        text_encoders=[],
        unet=model,
        model_family=family,
        **kwargs,
    )
    assert network.unet_loras
    network.apply_to([], model, False, True)
    with torch.no_grad():
        for name, param in network.named_parameters():
            if "lora_down" in name:
                param.fill_(0.25)
            else:
                param.fill_(0.125)
    ckpt = tmp_path / f"{family}_{spec}.safetensors"
    network.save_weights(str(ckpt), torch.float32, metadata={})
    if drop_targets:
        with safe_open(str(ckpt), framework="pt") as handle:
            meta = dict(handle.metadata() or {})
        meta.pop("ss_unet_target_replace_modules", None)
        save_file(load_file(str(ckpt)), str(ckpt), metadata=meta)
    return ckpt


@pytest.mark.parametrize("family", ["z_image", "moss_image"])
@pytest.mark.parametrize("drop_targets", [False, True])
def test_plain_lora_multiplier_and_target_fallback(tmp_path, family, drop_targets):
    base = _mini_z_image() if family == "z_image" else _mini_moss()
    baseline_out = _forward_sample(family, deepcopy(base))
    ckpt = _save_plain_lora(tmp_path, family, deepcopy(base), drop_targets=drop_targets)

    zero_model = deepcopy(base)
    zero_net = attach_plain_lora(
        SimpleNamespace(lora_weight=[str(ckpt)], lora_multiplier=[0.0]),
        zero_model,
        family=family,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert zero_net is not None and not zero_net.training
    torch.testing.assert_close(_forward_sample(family, zero_model), baseline_out)

    active_model = deepcopy(base)
    active_net = attach_plain_lora(
        SimpleNamespace(lora_weight=[str(ckpt)], lora_multiplier=[1.0]),
        active_model,
        family=family,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert active_net is not None and len(active_net.unet_loras) > 0
    active_out = _forward_sample(family, active_model)
    assert not torch.allclose(active_out, baseline_out, atol=1e-5)


@pytest.mark.parametrize("family", ["z_image", "moss_image"])
@pytest.mark.parametrize("bad_case", ["missing_family", "wrong_family", "bad_spec", "te_key", "missing_alpha"])
def test_plain_lora_fail_closed_guards(tmp_path, family, bad_case):
    base = _mini_z_image() if family == "z_image" else _mini_moss()
    ckpt = _save_plain_lora(tmp_path, family, deepcopy(base))
    with safe_open(str(ckpt), framework="pt") as handle:
        meta = dict(handle.metadata() or {})
    weights = load_file(str(ckpt))

    if bad_case == "missing_family":
        meta.pop("ss_model_family", None)
    elif bad_case == "wrong_family":
        meta["ss_model_family"] = "anima"
    elif bad_case == "bad_spec":
        meta["ss_network_spec"] = "lokr"
    elif bad_case == "te_key":
        weights["lora_te_extra.lora_up.weight"] = torch.zeros(4, 4)
    elif bad_case == "missing_alpha":
        weights = {k: v for k, v in weights.items() if not k.endswith(".alpha")}
    broken = tmp_path / "broken.safetensors"
    save_file(weights, str(broken), metadata=meta)
    args = SimpleNamespace(lora_weight=[str(ckpt), str(broken)], lora_multiplier=[1.0, 1.0])

    target = deepcopy(base)
    with pytest.raises(ValueError) as exc_info:
        attach_plain_lora(args, target, family=family, device=torch.device("cpu"), dtype=torch.float32)
    expected_token = {
        "missing_family": "ss_model_family",
        "wrong_family": "ss_model_family",
        "bad_spec": "disagrees with tensor keys",
        "te_key": "unexpected keys",
        "missing_alpha": "missing keys",
    }[bad_case]
    assert expected_token in str(exc_info.value)
    torch.testing.assert_close(_forward_sample(family, target), _forward_sample(family, base))


def test_z_image_and_moss_runners_accept_single_lora_and_qtip_or_fusion(monkeypatch, tmp_path):
    z_base = _mini_z_image()
    z_ckpt = _save_plain_lora(tmp_path, "z_image", deepcopy(z_base))
    z_args = SimpleNamespace(
        dit="dit",
        text_encoder="te",
        sampler="euler",
        image_size=[64, 64],
        lora_weight=[str(z_ckpt)],
        lora_multiplier=[1.0],
        attn_mode="torch",
    )
    z_image_runner.ZImageInferenceRunner.validate(z_args)
    monkeypatch.setattr(z_image_runner, "load_z_image_transformer", lambda *a, **k: deepcopy(z_base))
    ops.configure_dit_triton_fusion("auto")
    try:
        z_dit, z_net = z_image_runner._load_z_image_dit_with_lora(z_args, torch.float32, torch.device("cpu"))
        assert z_net is not None and not z_dit.training
        assert all(not p.requires_grad for p in z_dit.parameters())
        assert torch.isfinite(_forward_sample("z_image", z_dit)).all()
    finally:
        ops.set_dit_triton_fusion_mode(None)

    m_base = _mini_moss()
    m_ckpt = _save_plain_lora(tmp_path, "moss_image", deepcopy(m_base))
    # MOSS pack/eager fusion with plain LoRA attached must still run and preserve LoRA delta.
    ops.configure_dit_triton_fusion("all")
    try:
        m_packed_args = SimpleNamespace(
            dit="dit",
            text_encoder="te",
            sampler="euler",
            image_size=[64, 64],
            lora_weight=[str(m_ckpt)],
            lora_multiplier=[1.0],
            moss_triton_fusion="all",
            moss_te_quantization="bf16",
            runtime_dtype="bf16",
            text_encoder_dtype="bf16",
            device=torch.device("cpu"),
        )
        monkeypatch.setattr(moss_runner, "load_moss_transformer", lambda *a, **k: deepcopy(m_base))
        m_fused_dit, m_fused_net = moss_runner._load_moss_dit_with_lora(m_packed_args, torch.float32, torch.device("cpu"))
        assert m_fused_net is not None
        assert torch.isfinite(_forward_sample("moss_image", m_fused_dit)).all()
    finally:
        moss_runner.configure_moss_triton_fusion("off")
        ops.set_dit_triton_fusion_mode(None)

    m_base._qtip_family = "moss_image"
    m_args = SimpleNamespace(
        dit="dit",
        text_encoder="te",
        sampler="euler",
        image_size=[64, 64],
        lora_weight=[str(m_ckpt)],
        lora_multiplier=[1.0],
        moss_triton_fusion="off",
        moss_te_quantization="bf16",
        runtime_dtype="bf16",
        text_encoder_dtype="bf16",
        device=torch.device("cpu"),
    )
    moss_runner.MossImageInferenceRunner.validate(m_args)
    monkeypatch.setattr(moss_runner, "load_moss_transformer", lambda *a, **k: deepcopy(m_base))
    m_dit, m_net = moss_runner._load_moss_dit_with_lora(m_args, torch.float32, torch.device("cpu"))
    assert m_net is not None
    assert torch.isfinite(_forward_sample("moss_image", m_dit)).all()


@pytest.mark.parametrize("family", ["z_image", "moss_image"])
def test_runners_attach_multiple_variants(monkeypatch, tmp_path, family):
    if family == "moss_image":
        base, runner = _mini_moss(), moss_runner.MossImageInferenceRunner()
        monkeypatch.setattr(moss_runner, "load_moss_transformer", lambda *a, **k: base)
    else:
        base, runner = _mini_z_image(), z_image_runner.ZImageInferenceRunner()
        monkeypatch.setattr(z_image_runner, "load_z_image_transformer", lambda *a, **k: base)
    paths = [str(_save_plain_lora(tmp_path, family, deepcopy(base), spec=spec)) for spec in ("lokr", "loha")]
    args = SimpleNamespace(dit="dit", image_size=[64, 64], lora_weight=paths, lora_multiplier=[0.5, 0.25])
    runner.validate(args, mode="batch")
    dit, networks = runner.load_batch_dit(args, SimpleNamespace(device=torch.device("cpu"), runtime_dtype=torch.float32))
    assert len(networks) == 2
    assert torch.isfinite(_forward_sample(family, dit)).all()


def test_moss_flash_validation_and_dispatch(monkeypatch):
    import inference
    from networks import attention_dispatch

    args = inference.parse_args([
        "--model_family", "moss_image", "--dit", "dit", "--text_encoder", "te",
        "--prompt", "test", "--save_path", "out", "--attn_mode", "flash", "--runtime_dtype", "fp16",
    ])
    with pytest.raises(SystemExit, match="BF16"):
        moss_runner.MossImageInferenceRunner.validate(args)
    args.runtime_dtype = "bf16"
    moss_runner.MossImageInferenceRunner.validate(args)
    dit = _mini_moss()
    monkeypatch.setattr(moss_runner, "load_moss_transformer", lambda *a, **k: dit)
    monkeypatch.setattr(attention_dispatch, "flash_attn_varlen_func", pytest.fail)
    moss_runner._load_moss_dit(args, torch.bfloat16, torch.device("cpu"))
    assert dit.attn_mode == "flash"
    assert all(block.attn_mode == "flash" for block in (*dit.layers, *dit.text_embedder.blocks))


def test_moss_flash_rejects_fp16_without_runtime_dtype():
    args = SimpleNamespace(attn_mode="flash", mixed_precision="fp16", image_size=[64, 64])
    with pytest.raises(SystemExit, match="BF16"):
        moss_runner.MossImageInferenceRunner.validate(args)


def test_moss_flash_rejects_fp16_batch_settings_before_load(monkeypatch):
    args = SimpleNamespace(dit="dit", attn_mode="flash", runtime_dtype="bf16", image_size=[64, 64])
    runner = moss_runner.MossImageInferenceRunner()
    runner.validate(args, mode="batch")
    monkeypatch.setattr(moss_runner, "load_moss_transformer", lambda *a, **k: pytest.fail("unexpected load"))
    settings = SimpleNamespace(device=torch.device("cpu"), runtime_dtype=torch.float16)
    with pytest.raises(SystemExit, match="BF16"):
        runner.load_batch_dit(args, settings)
