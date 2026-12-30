"""CPU-only five-family contracts for a simulated Hygon BW (gfx936) device."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch._inductor.config as inductor_config
from torch.nn.attention import SDPBackend, sdpa_kernel

from library.anima.models import Anima
from library.models.family_registry import (
    MODEL_FAMILY_REGISTRY,
    ModelFamilyHandlerError,
    dispatch_model_family,
)
from library.models.moss_image import text_encoder_runtime
from library.quantization import fp8_linear
from library.runtime import device_backend, dynamo
from library.training.compat_matrix import check_training_compat
from library.training.precision_policy import resolve_mixed_precision
from library.training.train_session import _load_target_model
from networks import attention_dispatch


FAMILIES = ("anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image")
DEVICE = torch.device("cuda:0")


@pytest.fixture(autouse=True)
def gfx936(monkeypatch):
    props = SimpleNamespace(gcnArchName="gfx936", warp_size=64, major=9, minor=3)
    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: props)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 3))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", Mock(return_value=True))


def _compat(family, **overrides):
    config = dict(
        model_family=family, mixed_precision="bf16", base_compute="bf16",
        attn_mode="torch", torch_compile=False, moss_te_quantization="bf16",
    )
    config.update(overrides)
    return check_training_compat(
        config, cuda_available=torch.cuda.is_available(),
        device_capability=torch.cuda.get_device_capability(DEVICE),
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_registered_family_dispatch_and_bf16_eager_training(family):
    handlers = {name: object() for name in FAMILIES}
    assert MODEL_FAMILY_REGISTRY[family].name == family
    assert dispatch_model_family(family, operation="train", handlers=handlers) is handlers[family]

    args = SimpleNamespace(model_family=family, mixed_precision="bf16", base_compute="bf16")
    resolve_mixed_precision(args)
    assert args.mixed_precision == "bf16"
    result = _compat(family)
    assert result.ok, result.errors


def test_dispatch_rejects_unknown_family_and_incomplete_or_extra_handlers():
    handlers = {name: object() for name in FAMILIES}
    with pytest.raises(ValueError, match="unknown_family"):
        dispatch_model_family("unknown_family", operation="train", handlers=handlers)
    with pytest.raises(ModelFamilyHandlerError, match="unknown=unknown_family"):
        dispatch_model_family(
            "anima", operation="train", handlers={**handlers, "unknown_family": object()}
        )
    # A valid selected handler cannot hide missing coverage for another family.
    del handlers["moss_image"]
    with pytest.raises(ModelFamilyHandlerError, match="missing=moss_image"):
        dispatch_model_family("anima", operation="train", handlers=handlers)


def test_gfx936_native_bf16_without_nvidia_capabilities():
    assert device_backend.get_device_backend(DEVICE) == "hip"
    assert device_backend.format_device_tag(DEVICE) == "hip/gfx936"
    assert device_backend.device_supports_native_bf16(DEVICE)
    torch.cuda.is_bf16_supported.assert_called_with(including_emulation=False)
    assert not device_backend.device_is_pre_ampere_cuda(DEVICE)
    assert not device_backend.device_supports_cudnn_attention(DEVICE)
    assert not device_backend.device_supports_tf32(DEVICE)


def test_gfx936_bf16_flash_requires_a_non_v100_provider(monkeypatch):
    monkeypatch.setattr(attention_dispatch, "flash_attn_func", Mock())
    monkeypatch.setattr(attention_dispatch, "flash_attn_varlen_func", Mock())
    monkeypatch.setattr(attention_dispatch, "flash_attn_v100_provider", False)
    assert device_backend.device_supports_native_bf16(DEVICE)
    assert attention_dispatch.flash_attn_device_supported(DEVICE)
    assert attention_dispatch.flash_attn_available_for_dtype(torch.bfloat16, DEVICE)

    monkeypatch.setattr(attention_dispatch, "flash_attn_v100_provider", True)
    assert not attention_dispatch.flash_attn_device_supported(DEVICE)
    assert not attention_dispatch.flash_attn_available_for_dtype(torch.bfloat16, DEVICE)


def test_dtk_situ_selects_hip_libdevice_and_rejects_a_generic_stub(monkeypatch):
    hip = pytest.importorskip("triton.language.extra.hip.libdevice")
    from library.ops import activations

    if not hasattr(activations, "_situ_libdevice"):
        pytest.skip("5c085289 predates the SiTU HIP libdevice resolver")
    assert activations._situ_libdevice() is hip

    # With the HIP module missing, a Python stub cannot substitute for a
    # Triton builtin. CUDA libdevice must remain ineligible on HIP.
    monkeypatch.setitem(sys.modules, "triton.language.extra.hip.libdevice", None)
    monkeypatch.setitem(sys.modules, "triton.language.extra.libdevice", SimpleNamespace(tanh=lambda x: x))
    assert activations._situ_libdevice() is None


def test_anima_dynamic_seq_tolerates_missing_dtk_mix_order_reduction(monkeypatch):
    # DTK Torch 2.9 lacks this option even for token ranges crossing 4096.
    monkeypatch.setitem(vars(inductor_config), "triton", SimpleNamespace())
    monkeypatch.setattr(dynamo, "pin_dynamo_limit", lambda name, value: value)
    pin_flag = Mock()
    monkeypatch.setattr(dynamo, "pin_inductor_flag", pin_flag)
    compile_block = Mock(side_effect=lambda fn, **kwargs: fn)
    monkeypatch.setattr(torch, "compile", compile_block)
    model = SimpleNamespace(
        patch_spatial=2, vae_spatial_compression=8, blocks_to_swap=0,
        num_blocks=2, blocks=[SimpleNamespace(_forward=Mock()) for _ in range(2)],
    )
    Anima.compile_blocks(model, dynamic_seq=True, seq_range=(4032, 4200))
    assert model._dynamic_seq_bands == [(4032, 4200)]
    assert compile_block.call_count == model.num_blocks
    pin_flag.assert_not_called()


@pytest.mark.parametrize("mode", ["torch", "mem_efficient"])
def test_hip_sdpa_excludes_flash_and_cudnn_only_inside_context(mode):
    # DTK can advertise both kernels even when neither is compiled in.
    cuda = torch.backends.cuda
    with sdpa_kernel([
        SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH,
    ]):
        with attention_dispatch.sdpa_backend_context(mode):
            assert not cuda.flash_sdp_enabled()
            assert not cuda.cudnn_sdp_enabled()
            assert cuda.mem_efficient_sdp_enabled()
            assert cuda.math_sdp_enabled()
        assert cuda.flash_sdp_enabled()
        assert cuda.cudnn_sdp_enabled()


@pytest.mark.parametrize("family", ["krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])
@pytest.mark.parametrize("mode", ["xformers", "sageattn"])
def test_family_preflight_rejects_unsupported_attention(family, mode):
    result = _compat(family, attn_mode=mode)
    assert "attn_mode" in {error.key for error in result.errors}


@pytest.mark.parametrize("mode,missing_error", [("xformers", AttributeError), ("sageattn", TypeError)])
def test_anima_missing_attention_provider_never_falls_back_to_sdpa(monkeypatch, mode, missing_error):
    # Anima accepts both names. Missing imports leave None in the dispatcher
    # on 5c085289. Also accept an explicit provider diagnostic from a guard.
    monkeypatch.setattr(attention_dispatch, "xops", None)
    monkeypatch.setattr(attention_dispatch, "sageattn", None)
    monkeypatch.setattr(attention_dispatch, "sageattn_varlen", None)
    sdpa = Mock(side_effect=AssertionError("unexpected SDPA fallback"))
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", sdpa)
    q = torch.zeros((1, 2, 1, 8), device="cpu", dtype=torch.bfloat16)
    params = attention_dispatch.AttentionParams(attn_mode=mode)
    with pytest.raises((missing_error, ImportError, RuntimeError, ValueError), match=f"(?i){mode}|NoneType"):
        attention_dispatch.dispatch_attention(q, q, q, attn_params=params)
    sdpa.assert_not_called()


@pytest.mark.parametrize("mode,recipe", [("w8a8_fp8", "rowwise"), ("w8a8_mxfp8", "mxfp8_2d")])
def test_failed_fp8_probe_stops_before_model_load(monkeypatch, mode, recipe):
    probe = Mock(return_value=(False, "scaled_mm unavailable on gfx936"))
    monkeypatch.setattr(fp8_linear, "probe_fp8_hardware_support", probe)
    trainer = SimpleNamespace(load_target_model=Mock())
    with pytest.raises(RuntimeError, match=f"FP8 {recipe} unsupported.*gfx936"):
        _load_target_model(
            trainer, SimpleNamespace(base_compute=mode), torch.bfloat16,
            SimpleNamespace(device=DEVICE), load_qwen3=False, load_vae=False,
        )
    probe.assert_called_once_with(recipe, DEVICE)
    trainer.load_target_model.assert_not_called()


def test_moss_nf4_without_bitsandbytes_cannot_fall_back_to_bf16(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)
    monkeypatch.setattr(text_encoder_runtime, "resolve_text_encoder_path", lambda path: path)
    encoder = text_encoder_runtime.load_moss_text_encoder(
        str(tmp_path), dtype=torch.bfloat16, device="cpu", quantization="nf4",
    )
    # Keep the lazy encoder's anchor on CPU while exercising its HIP placement gate.
    monkeypatch.setattr(type(encoder), "device", property(lambda self: DEVICE))
    model_cls = Mock()
    monkeypatch.setattr(encoder, "_resolve_model_cls", lambda cfg: model_cls)
    with pytest.raises(RuntimeError, match="NF4 requires bitsandbytes"):
        encoder()
    model_cls.from_pretrained.assert_not_called()


def test_z_image_rejects_torch_compile():
    assert not MODEL_FAMILY_REGISTRY["z_image"].compile_spec.supported
    result = _compat("z_image", torch_compile=True)
    assert "z_image_torch_compile" in {error.code for error in result.errors}


@pytest.mark.parametrize("key,value", [
    ("dynamo_backend", "cudagraphs"),
    ("compile_inductor_mode", "reduce-overhead"),
    ("compile_seq_bands", True),
])
def test_moss_rejects_unsupported_compile_options(key, value):
    # 5c085289 permits default Inductor block compilation for MOSS-Image.
    result = _compat("moss_image", torch_compile=True, **{key: value})
    assert f"moss_image_{key}" in {error.code for error in result.errors}
