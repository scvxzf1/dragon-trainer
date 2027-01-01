"""Anima self-attention routing with CPU tensors and mocked CUDA entry points."""

from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F

from library.anima.models import Attention
from library.ops import sm75_fa2
from networks import attention_dispatch as dispatch


@pytest.fixture
def sm75(monkeypatch):
    monkeypatch.delenv("DRAGON_SM75_FA2_FWD", raising=False)
    monkeypatch.delenv("DRAGON_SM75_FA2_BWD", raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", Mock(return_value=(7, 5)))
    monkeypatch.setattr(dispatch, "_SM75_FA2_BY_DEVICE", {})
    monkeypatch.setattr(dispatch.device_backend, "is_rocm_backend", lambda: False)
    monkeypatch.setattr(dispatch, "flash_attn_v100_provider", False)
    monkeypatch.setattr(dispatch, "flash_attn", None)
    monkeypatch.setattr(dispatch, "flash_attn_func", None)
    monkeypatch.setattr(dispatch, "flash_attn_varlen_func", None)
    for module in (sm75_fa2._fwd, sm75_fa2._bwd):
        monkeypatch.setattr(module, "_build_or_load_lib", Mock(return_value=object()))
    probe = Mock(wraps=sm75_fa2.can_use_sm75_fa2_bshd)
    monkeypatch.setattr(sm75_fa2, "can_use_sm75_fa2_bshd", probe)
    monkeypatch.setattr(sm75_fa2, "sm75_fa2_attention", Mock(side_effect=lambda q, k, v: v))
    return torch.randn(1, 7, 2, 128, dtype=torch.float16)


def _self_params(mode):
    shared = dispatch.AttentionParams.create_attention_params(mode)
    params = shared.for_attention_kind(is_selfattn=True)
    assert not shared._anima_self_attn
    assert params._anima_self_attn and params.attn_mode == mode
    return params


@pytest.mark.parametrize("mode", ["flash", "torch", "sdpa", "mem_efficient"])
def test_sm75_preserves_bshd_before_backend_selection(sm75, mode):
    q, k, v = sm75, sm75 + 1, sm75 + 2
    out = dispatch.dispatch_attention([q, k, v], attn_params=_self_params(mode))
    sm75_fa2.can_use_sm75_fa2_bshd.assert_called_once_with(q, k, v, attn_mask=None, dropout_p=0.0, scale=None)
    sm75_fa2.sm75_fa2_attention.assert_called_once_with(q, k, v)
    torch.testing.assert_close(out, v.flatten(2))


@pytest.mark.parametrize("installed", [False, True])
def test_anima_layer_bypasses_missing_or_incompatible_flash(sm75, monkeypatch, installed):
    if installed:
        monkeypatch.setattr(dispatch, "flash_attn", object())
        monkeypatch.setattr(dispatch, "flash_attn_func", Mock(side_effect=AssertionError))
        monkeypatch.setattr(dispatch, "flash_attn_varlen_func", Mock(side_effect=AssertionError))
    layer = Attention(16, n_heads=2, head_dim=128).half()
    x = torch.randn(1, 7, 16, dtype=torch.float16, requires_grad=True)
    shared = dispatch.AttentionParams.create_attention_params("flash")
    out = layer(x, shared, x)
    sm75_fa2.sm75_fa2_attention.assert_called_once()
    torch.testing.assert_close(out, layer.output_proj(layer.compute_qkv(x, x)[2].flatten(2)))
    assert not shared._anima_self_attn


@pytest.mark.parametrize("capability", [(7, 0), (8, 0), (8, 6), (8, 9), (9, 0)])
@pytest.mark.parametrize("mode", ["flash", "torch", "sdpa", "mem_efficient"])
def test_other_devices_keep_original_backend(sm75, monkeypatch, capability, mode):
    torch.cuda.get_device_capability.return_value = capability
    params = _self_params(mode)
    if mode == "flash":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(dispatch, "flash_attn_func", Mock(return_value=sm75))
        monkeypatch.setattr(dispatch, "flash_attn_varlen_func", Mock())
        if capability == (7, 0):
            with pytest.raises(RuntimeError, match="does not support"):
                dispatch.dispatch_attention(sm75, sm75, sm75, params)
            dispatch.flash_attn_func.assert_not_called()
        else:
            dispatch.dispatch_attention(sm75, sm75, sm75, params)
            dispatch.flash_attn_func.assert_called_once_with(sm75, sm75, sm75, 0.0, softmax_scale=None)
    elif mode == "sdpa":
        # The CLI normally converts this legacy spelling to torch before dispatch.
        with pytest.raises(ValueError, match="Unsupported attention mode: sdpa"):
            dispatch.dispatch_attention(sm75, sm75, sm75, params)
    else:
        sdpa = Mock(side_effect=lambda q, *args, **kwargs: q)
        monkeypatch.setattr(F, "scaled_dot_product_attention", sdpa)
        dispatch.dispatch_attention(sm75, sm75, sm75, params)
        sdpa.assert_called_once()
        assert sdpa.call_args.args[0].shape == (1, 2, 7, 128)
    sm75_fa2.can_use_sm75_fa2_bshd.assert_not_called()
    sm75_fa2.sm75_fa2_attention.assert_not_called()


def test_device_probe_is_per_cuda_index_and_retries_failed_queries(sm75):
    other, target = torch.device("cuda:0"), torch.device("cuda:1")
    capability = torch.cuda.get_device_capability
    capability.side_effect = [RuntimeError("unknown device"), (7, 5), (8, 6)]
    assert not dispatch._is_sm75_fa2_device(target)
    assert dispatch._is_sm75_fa2_device(target)
    assert not dispatch._is_sm75_fa2_device(other)
    assert not dispatch._is_sm75_fa2_device(other)
    assert dispatch._is_sm75_fa2_device(target)
    assert [call.args[0] for call in capability.call_args_list] == [target, target, other]


@pytest.mark.parametrize("reason", ["cpu", "rocm", "v100", "compile", "cross", "seqlens", "cu_seqlens"])
def test_excluded_flash_calls_skip_device_and_kernel_probes(sm75, monkeypatch, reason):
    params = _self_params("flash")
    if reason == "cpu":
        monkeypatch.setattr(torch.Tensor, "is_cuda", False)
    elif reason == "rocm":
        monkeypatch.setattr(dispatch.device_backend, "is_rocm_backend", lambda: True)
    elif reason == "v100":
        monkeypatch.setattr(dispatch, "flash_attn_v100_provider", True)
    elif reason == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif reason == "cross":
        params = params.for_attention_kind(is_selfattn=False)
    elif reason == "seqlens":
        params.seqlens = torch.tensor([7])
    else:
        params.cu_seqlens = torch.tensor([0, 7])
    variant = "varlen" if reason == "cu_seqlens" else "dense"
    with pytest.raises(RuntimeError, match=f"FlashAttention {variant} provider is unavailable"):
        dispatch.dispatch_attention(sm75, sm75, sm75, params)
    torch.cuda.get_device_capability.assert_not_called()
    sm75_fa2.can_use_sm75_fa2_bshd.assert_not_called()
    sm75_fa2.sm75_fa2_attention.assert_not_called()


def test_rejected_sm75_flash_keeps_incompatible_provider_error(sm75, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(dispatch, "flash_attn_func", Mock())
    monkeypatch.setattr(dispatch, "flash_attn_varlen_func", Mock())
    sm75_fa2.can_use_sm75_fa2_bshd.return_value = False
    with pytest.raises(RuntimeError, match="FlashAttention provider does not support"):
        dispatch.dispatch_attention(sm75, sm75, sm75, _self_params("flash"))
    sm75_fa2.can_use_sm75_fa2_bshd.assert_called_once()
    sm75_fa2.sm75_fa2_attention.assert_not_called()
    dispatch.flash_attn_func.assert_not_called()


@pytest.mark.parametrize("reason", ["mask", "dropout", "scale", "bf16", "fp32", "dim", "off"])
def test_ineligible_sm75_flash_keeps_provider_error(sm75, monkeypatch, reason):
    params = _self_params("flash")
    q = sm75
    if reason == "mask":
        params.attention_mask = torch.ones(7, 7, dtype=torch.bool)
    elif reason == "scale":
        params.softmax_scale = 0.5
    elif reason == "bf16":
        q = q.bfloat16()
    elif reason == "fp32":
        q = q.float()
    elif reason == "dim":
        q = q[..., :64]
    elif reason == "off":
        monkeypatch.setenv("DRAGON_SM75_FA2_FWD", "0")
    with pytest.raises(RuntimeError, match="FlashAttention dense provider is unavailable"):
        dispatch.dispatch_attention(q, q, q, params, drop_rate=0.1 if reason == "dropout" else 0.0)
    sm75_fa2.sm75_fa2_attention.assert_not_called()


@pytest.mark.parametrize(
    ("capability", "is_pp", "is_rocm", "expected"),
    [
        ((7, 5), False, False, "mem_efficient"),
        ((7, 5), True, False, "flash"),
        ((7, 5), False, True, "flash"),
        ((8, 6), False, False, "flash"),
        ((8, 9), False, False, "flash"),
        ((7, 0), False, False, "flash"),
    ],
)
def test_load_anima_dit_promotes_flash_only_on_non_pp_sm75(
    monkeypatch, capability, is_pp, is_rocm, expected
):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import library.anima.checkpoint as anima_ckpt
    import library.anima.compat as anima_compat
    import library.training.model_loading as model_loading
    import library.training.pp.gate as pp_gate

    logs: list[str] = []

    class _Stop(Exception):
        pass

    args = SimpleNamespace(
        base_compute="w8a8_jetfire",
        xformers=False,
        attn_mode=None,
        pretrained_model_name_or_path="dummy",
        v100_flash_stability="safe",
        debug_finite_checks=False,
        force_flash_attn=False,
    )
    trainer = SimpleNamespace(is_swapping_blocks=False)
    accelerator = SimpleNamespace(device=torch.device("cuda", 0))

    monkeypatch.setattr(dispatch, "_SM75_FA2_BY_DEVICE", {})
    monkeypatch.setattr(dispatch, "flash_attn_v100_provider", False)
    monkeypatch.setattr(dispatch.device_backend, "is_rocm_backend", lambda: is_rocm)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(pp_gate, "pipeline_parallel_enabled", lambda _args: is_pp)
    monkeypatch.setattr(dispatch, "flash_attn_func", MagicMock())
    monkeypatch.setattr(dispatch, "flash_attn", MagicMock(__version__="2.x"))
    monkeypatch.setattr(
        dispatch,
        "resolve_sm75_sdpa_mode",
        lambda m, device=None: "mem_efficient" if (not is_rocm and capability == (7, 5)) else m,
    )
    monkeypatch.setattr(model_loading, "flash_attn_v100_doc", lambda _m: ("", False))
    monkeypatch.setattr(model_loading, "resolve_v100_flash_stability", lambda _a: "off")
    monkeypatch.setattr(model_loading, "resolve_debug_finite_checks", lambda _a, _v: False)
    monkeypatch.setattr(anima_ckpt, "anima_checkpoint_sha256", lambda _p: "0")
    monkeypatch.setattr(anima_ckpt, "inspect_anima_checkpoint", lambda _p: {})
    monkeypatch.setattr(anima_ckpt, "apply_layout_to_args", lambda *_a, **_kw: None)
    monkeypatch.setattr(anima_compat, "require_training_compatibility", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        model_loading.logger,
        "info",
        lambda msg, *a: logs.append(msg % a if a else msg),
    )

    with pytest.raises(Exception):
        model_loading._load_anima_dit(trainer, args, torch.float16, accelerator, [])
    promoted = any("promoting attn_mode=flash -> mem_efficient" in s for s in logs)
    assert promoted is (expected == "mem_efficient")
    assert args.attn_mode is None
