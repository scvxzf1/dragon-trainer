"""Unit and numerical parity tests for opt-in MOSS Triton fusion kernels."""

from __future__ import annotations

from ast import literal_eval
from pathlib import Path
import re

import pytest
import torch

import inference
from library.models.moss_image.math import _Block, _RMSNorm, _situ
from library.models.moss_image.triton_ops import (
    MOSS_TRITON_FUSION_CHOICES,
    build_span_sample_ids,
    configure_moss_triton_fusion,
    fast_rms_norm,
    fused_rms_norm_mod,
    fused_situ_glu,
    moss_triton_fusion_mode,
    norm_fusion_enabled,
    normalize_moss_triton_fusion,
    set_moss_triton_fusion_mode,
    situ_fusion_enabled,
)
from library.training.cli_args import setup_parser
from library.training.compat_matrix import check_training_compat
from web.services.config import metadata, schema_gate
from web.services.config.compat_messages_zh import STATIC_COMPAT_MESSAGES_ZH


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    denom = bf.norm().clamp_min(1e-12)
    return float((af - bf).norm() / denom)


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for MOSS Triton op tests")


def test_fused_situ_glu_fp32_and_bf16_fwd_bwd():
    _require_cuda()
    torch.manual_seed(42)
    x_fp32 = torch.randn((2, 512, 16384), device="cuda", dtype=torch.float32, requires_grad=True)
    x_ref = x_fp32.detach().clone().requires_grad_(True)
    dy_fp32 = torch.randn((2, 512, 8192), device="cuda", dtype=torch.float32)

    h_ref, g_ref = x_ref.chunk(2, -1)
    y_ref = _situ(h_ref, g_ref)
    y_ref.backward(dy_fp32)

    y_fused = fused_situ_glu(x_fp32)
    y_fused.backward(dy_fp32)

    assert torch.allclose(y_fused, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_fp32.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

    # BF16 parity against FP32 reference (compare fused vs eager bf16)
    x_bf16 = x_ref.detach().to(torch.bfloat16).requires_grad_(True)
    x_bf16_eager = x_ref.detach().to(torch.bfloat16).requires_grad_(True)
    dy_bf16 = dy_fp32.to(torch.bfloat16)

    y_bf16_fused = fused_situ_glu(x_bf16)
    y_bf16_fused.backward(dy_bf16)

    hb, gb = x_bf16_eager.chunk(2, -1)
    y_bf16_eager = _situ(hb, gb)
    y_bf16_eager.backward(dy_bf16)

    rel_y_fused = _rel_l2(y_bf16_fused, y_ref)
    rel_y_eager = _rel_l2(y_bf16_eager, y_ref)
    rel_dx_fused = _rel_l2(x_bf16.grad, x_ref.grad)
    rel_dx_eager = _rel_l2(x_bf16_eager.grad, x_ref.grad)
    print(
        f"[situ_glu bf16 vs fp32] y_rel_l2: fused={rel_y_fused:.6e} eager={rel_y_eager:.6e} | "
        f"dx_rel_l2: fused={rel_dx_fused:.6e} eager={rel_dx_eager:.6e}"
    )
    assert rel_y_fused < 1e-2
    assert rel_dx_fused < 1e-2


@pytest.mark.parametrize("packed", [False, True])
def test_fused_rms_norm_mod_batched_and_packed_fwd_bwd(packed: bool):
    _require_cuda()
    torch.manual_seed(7)
    batch, seq_len, dim = 2, 512, 3072
    if packed:
        spans = ((0, 480), (480, 1024))
        x_shape = (1, 1024, dim)
        sample_ids = build_span_sample_ids(spans, torch.device("cuda"))
    else:
        spans = None
        x_shape = (batch, seq_len, dim)
        sample_ids = None

    x0 = torch.randn(x_shape, device="cuda", dtype=torch.float32)
    w0 = torch.randn((dim,), device="cuda", dtype=torch.float32)
    sc0 = torch.randn((batch, dim), device="cuda", dtype=torch.float32)
    sh0 = torch.randn((batch, dim), device="cuda", dtype=torch.float32)
    dy0 = torch.randn(x_shape, device="cuda", dtype=torch.float32)

    # Eager FP32 reference
    x_ref = x0.clone().requires_grad_(True)
    norm = _RMSNorm(dim).cuda()
    with torch.no_grad():
        norm.weight.copy_(w0)
    sc_ref = sc0.clone().requires_grad_(True)
    sh_ref = sh0.clone().requires_grad_(True)
    if packed:
        normed = norm(x_ref)
        y_ref = torch.cat(
            [normed[:, s:e] * (1 + sc_ref[i : i + 1, None]) + sh_ref[i : i + 1, None] for i, (s, e) in enumerate(spans)],
            dim=1,
        )
    else:
        y_ref = norm(x_ref) * (1 + sc_ref[:, None]) + sh_ref[:, None]
    y_ref.backward(dy0)

    # Fused FP32
    x_f = x0.clone().requires_grad_(True)
    w_f = w0.clone().requires_grad_(True)
    sc_f = sc0.clone().requires_grad_(True)
    sh_f = sh0.clone().requires_grad_(True)
    y_f = fused_rms_norm_mod(x_f, w_f, sc_f, sh_f, torch.float32, sample_ids=sample_ids)
    y_f.backward(dy0)

    assert torch.allclose(y_f, y_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(x_f.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(w_f.grad, norm.weight.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(sc_f.grad, sc_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(sh_f.grad, sh_ref.grad, atol=1e-4, rtol=1e-4)

    # BF16 parity on dx
    x_bf = x0.to(torch.bfloat16).requires_grad_(True)
    w_bf = w0.to(torch.bfloat16)
    sc_bf = sc0.to(torch.bfloat16)
    sh_bf = sh0.to(torch.bfloat16)
    dy_bf = dy0.to(torch.bfloat16)
    y_bf = fused_rms_norm_mod(x_bf, w_bf, sc_bf, sh_bf, torch.bfloat16, sample_ids=sample_ids)
    y_bf.backward(dy_bf)
    rel_y = _rel_l2(y_bf, y_ref)
    rel_dx = _rel_l2(x_bf.grad, x_ref.grad)
    print(f"[rms_norm_mod packed={packed} bf16 vs fp32] y_rel_l2={rel_y:.6e}, dx_rel_l2={rel_dx:.6e}")
    assert rel_y < 1e-2
    assert rel_dx < 1e-2


def test_fast_rms_norm_bf16_parity():
    _require_cuda()
    torch.manual_seed(11)
    x = torch.randn((2, 64, 24, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    norm = _RMSNorm(128).cuda().to(torch.bfloat16)
    dy = torch.randn_like(x)

    y_ref = norm(x_ref)
    y_ref.backward(dy)
    y_fast = fast_rms_norm(x, norm.weight)
    y_fast.backward(dy)
    assert _rel_l2(y_fast, y_ref) < 1e-2
    assert _rel_l2(x.grad, x_ref.grad) < 1e-2


@pytest.mark.parametrize("packed", [False, True])
def test_moss_block_eager_vs_fused_parity(monkeypatch, packed: bool):
    _require_cuda()
    torch.manual_seed(123)
    block = _Block(dim=3072, ffn_dim=8192, heads=24).cuda().to(torch.bfloat16)
    block.gradient_checkpointing = True
    # Only input requires grad during LoRA-style frozen-block test; check input grad parity
    for p in block.parameters():
        p.requires_grad_(False)

    if packed:
        spans = ((0, 128), (128, 256))
        x0 = torch.randn((1, 256, 3072), device="cuda", dtype=torch.bfloat16)
        rope = torch.randn((1, 256, 128), device="cuda", dtype=torch.bfloat16)
        mod = torch.randn((2, 6, 3072), device="cuda", dtype=torch.bfloat16)
    else:
        spans = None
        x0 = torch.randn((2, 128, 3072), device="cuda", dtype=torch.bfloat16)
        rope = torch.randn((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        mod = torch.randn((2, 6, 3072), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x0)

    monkeypatch.setenv("MOSS_TRITON_FUSION", "0")
    x_eager = x0.clone().requires_grad_(True)
    y_eager = block(x_eager, rope, mod, spans=spans)
    y_eager.backward(dy)

    monkeypatch.setenv("MOSS_TRITON_FUSION", "1")
    x_fused = x0.clone().requires_grad_(True)
    y_fused = block(x_fused, rope, mod, spans=spans)
    y_fused.backward(dy)

    rel_y = _rel_l2(y_fused, y_eager)
    rel_dx = _rel_l2(x_fused.grad, x_eager.grad)
    print(f"[_Block packed={packed} bf16 fused vs eager] y_rel_l2={rel_y:.6e}, dx_rel_l2={rel_dx:.6e}")
    assert rel_y < 1e-2
    assert rel_dx < 1e-2


def test_moss_triton_fusion_mode_resolution(monkeypatch):
    try:
        set_moss_triton_fusion_mode(None)
        monkeypatch.delenv("MOSS_TRITON_FUSION", raising=False)
        assert moss_triton_fusion_mode() == "off"
        assert not situ_fusion_enabled()
        assert not norm_fusion_enabled()

        assert normalize_moss_triton_fusion(True) == "all"
        assert normalize_moss_triton_fusion("1") == "all"
        assert normalize_moss_triton_fusion("on") == "all"
        assert normalize_moss_triton_fusion(False) == "off"
        assert normalize_moss_triton_fusion("0") == "off"
        assert normalize_moss_triton_fusion(None) == "off"

        monkeypatch.setenv("MOSS_TRITON_FUSION", "1")
        assert configure_moss_triton_fusion("off") == "all"
        assert moss_triton_fusion_mode() == "all"
        assert situ_fusion_enabled() and norm_fusion_enabled()

        monkeypatch.setenv("MOSS_TRITON_FUSION", "0")
        assert configure_moss_triton_fusion("situ") == "situ"
        assert moss_triton_fusion_mode() == "situ"
        assert situ_fusion_enabled() and not norm_fusion_enabled()

        assert configure_moss_triton_fusion("norm") == "norm"
        assert not situ_fusion_enabled() and norm_fusion_enabled()

        monkeypatch.setenv("MOSS_TRITON_FUSION", "bogus")
        set_moss_triton_fusion_mode(None)
        with pytest.raises(ValueError, match="MOSS_TRITON_FUSION"):
            moss_triton_fusion_mode()

        with pytest.raises(ValueError, match="moss_triton_fusion"):
            normalize_moss_triton_fusion("bogus")
    finally:
        set_moss_triton_fusion_mode(None)


def test_moss_triton_fusion_cli_and_compat_matrix():
    train_parser = setup_parser()
    assert train_parser.parse_args([]).moss_triton_fusion == "off"
    assert train_parser.parse_args(["--moss_triton_fusion", "all"]).moss_triton_fusion == "all"
    infer_base = ["--text_encoder", "te.safetensors", "--save_path", "out.png", "--prompt", "a cat"]
    assert inference.parse_args(infer_base).moss_triton_fusion == "off"
    assert inference.parse_args([*infer_base, "--moss_triton_fusion", "situ"]).moss_triton_fusion == "situ"

    base_moss = {
        "model_family": "moss_image",
        "mixed_precision": "bf16",
        "base_compute": "bf16",
        "network_module": "networks.lora_anima",
        "network_train_unet_only": True,
        "use_vae_cache": True,
        "use_text_cache": True,
        "gradient_checkpointing": True,
    }
    for mode in MOSS_TRITON_FUSION_CHOICES:
        res = check_training_compat({**base_moss, "moss_triton_fusion": mode})
        assert all(i.code not in {"invalid_moss_triton_fusion", "moss_triton_fusion_family"} for i in res.errors)

    res_jetfire = check_training_compat({**base_moss, "base_compute": "w8a8_jetfire", "moss_triton_fusion": "all"})
    assert all(i.code not in {"invalid_moss_triton_fusion", "moss_triton_fusion_family"} for i in res_jetfire.errors)

    for policy in ("strict", "warn", "allow"):
        bad_family = check_training_compat(
            {"model_family": "anima", "moss_triton_fusion": "all"},
            unverified_policy=policy,
        )
        assert "moss_triton_fusion_family" in {i.code for i in bad_family.errors}
        bad_value = check_training_compat(
            {**base_moss, "moss_triton_fusion": "bogus"},
            unverified_policy=policy,
        )
        assert "invalid_moss_triton_fusion" in {i.code for i in bad_value.errors}

    assert "invalid_moss_triton_fusion" in STATIC_COMPAT_MESSAGES_ZH
    assert "moss_triton_fusion_family" in STATIC_COMPAT_MESSAGES_ZH


def test_moss_triton_fusion_schema_and_webui_parity():
    schema = schema_gate.ensure_schema_populated()
    assert schema["moss_triton_fusion"].default == "off"
    assert tuple(schema["moss_triton_fusion"].choices) == MOSS_TRITON_FUSION_CHOICES

    for raw, expected in (("1", "all"), ("on", "all"), (True, "all"), ("0", "off"), ("false", "off"), (False, "off"), ("situ", "situ"), ("norm", "norm")):
        normalized, errors, _warnings = schema_gate.normalize_patch_values({"moss_triton_fusion": raw})
        assert not errors
        assert normalized["moss_triton_fusion"] == expected

    _normalized, bad_errors, _ = schema_gate.normalize_patch_values({"moss_triton_fusion": "invalid_mode"})
    assert bad_errors

    key = "moss_triton_fusion"
    assert key in metadata.FORM_GROUPS["Performance"]
    assert key in metadata.get_groups()["groups"]["Performance"]
    assert metadata.FIELD_HELP[key]["en"].strip()
    assert metadata.FIELD_HELP[key]["ko"].strip()

    domain = Path(__file__).resolve().parents[1] / "web/frontend-next/src/features/training-config/domain"
    catalog = (domain / "config-field-catalog.js").read_text(encoding="utf-8")
    labels = (domain / "labels-options.js").read_text(encoding="utf-8")
    summaries = (domain / "field-help-summary.js").read_text(encoding="utf-8")
    help_resources = (domain / "help/resources.js").read_text(encoding="utf-8")

    assert re.search(rf"^\s*'{key}',", catalog, re.MULTILINE)
    assert re.search(rf"^\s*{key}: '[^']+'", labels, re.MULTILINE)
    assert re.search(rf'^\s*"{key}": ".+"', summaries, re.MULTILINE)
    choices_match = re.search(rf"^\s*{key}: (\[[^\n]+\]),", labels, re.MULTILINE)
    assert choices_match is not None
    assert tuple(literal_eval(choices_match[1])) == MOSS_TRITON_FUSION_CHOICES
    help_entry = re.search(rf"^  {key}: \{{\n(.*?)^  \}},", help_resources, re.MULTILINE | re.DOTALL)
    assert help_entry is not None
    assert tuple(re.findall(r"\{\s*value: '([^']+)'", help_entry[1])) == MOSS_TRITON_FUSION_CHOICES
