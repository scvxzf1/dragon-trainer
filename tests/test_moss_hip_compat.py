"""Offline HIP policy tests. All tensors and numerical checks stay on CPU."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend

from library.models.moss_image import math as moss_math
from library.models.moss_image import triton_ops
from library.models.moss_image.dit import MOSSImageTransformer
from library.ops import fusion_config
from networks import attention_dispatch


@pytest.fixture(autouse=True)
def _hip_33(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    monkeypatch.setattr(triton_ops, "triton", SimpleNamespace(__version__="3.3.0"))
    monkeypatch.setattr(triton_ops, "_RUNTIME_FUSION_MODE", None)
    monkeypatch.setattr(fusion_config, "_RUNTIME_FUSION_MODE", None)
    monkeypatch.delenv("MOSS_TRITON_FUSION", raising=False)
    monkeypatch.delenv("DRAGON_MOSS_HIP_TRITON_FUSION", raising=False)
    monkeypatch.delenv("DRAGON_DIT_TRITON_FUSION", raising=False)
    triton_ops._log_hip_fusion.cache_clear()
    yield
    triton_ops._log_hip_fusion.cache_clear()


def _model():
    return MOSSImageTransformer(
        dim=32, ffn_dim=64, num_heads=2, num_layers=1, text_dim=16, freq_dim=8,
    )


@pytest.mark.parametrize("config,env,global_mode,requested", [
    (True, "off", "off", "all"),
    (" SiTu ", "norm", "off", "situ"),
    ("off", "norm", "off", "norm"),
    (False, "0", "auto", "off"),
])
def test_hip_fusion_fallback_after_inheritance(monkeypatch, caplog, config, env, global_mode, requested):
    monkeypatch.setenv("MOSS_TRITON_FUSION", env)
    fusion_config.configure_dit_triton_fusion(global_mode)
    assert triton_ops.configure_moss_triton_fusion(config) == "off"
    assert not triton_ops.situ_fusion_enabled()
    assert not triton_ops.norm_fusion_enabled()
    assert caplog.text.count("HIP Triton 3.3.0") == 1
    assert f"moss_triton_fusion={requested}" in caplog.text
    assert "effective=off" in caplog.text
    # The guard must not mutate config or suppress other backends on Triton 3.3.
    monkeypatch.setattr(torch.version, "hip", None)
    assert triton_ops.moss_triton_fusion_mode() == requested
    assert (triton_ops.situ_fusion_enabled(), triton_ops.norm_fusion_enabled()) == (
        requested != "norm", requested != "situ",
    )


@pytest.mark.parametrize("mode,expected", [
    ("off", (False, False)),
    ("all", (True, True)),
    ("situ", (True, False)),
    ("norm", (False, True)),
])
def test_hip_experiment_permits_only_requested_fusion(monkeypatch, caplog, mode, expected):
    monkeypatch.setenv("DRAGON_MOSS_HIP_TRITON_FUSION", "1")
    caplog.set_level("INFO", logger=triton_ops.__name__)
    assert triton_ops.configure_moss_triton_fusion(mode) == mode
    assert (triton_ops.situ_fusion_enabled(), triton_ops.norm_fusion_enabled()) == expected
    assert caplog.text.count("experimental DRAGON_MOSS_HIP_TRITON_FUSION=1") == int(any(expected))
    assert "effective=off" not in caplog.text


@pytest.mark.parametrize("disabled", ["0", "", "invalid"])
def test_hip_experiment_cannot_leave_inherited_fusion_enabled(monkeypatch, caplog, disabled):
    fusion_config.configure_dit_triton_fusion("act,rope")
    monkeypatch.setenv("DRAGON_MOSS_HIP_TRITON_FUSION", "1")
    triton_ops.configure_moss_triton_fusion("off")
    assert triton_ops.situ_fusion_enabled() and not triton_ops.norm_fusion_enabled()
    monkeypatch.setenv("DRAGON_MOSS_HIP_TRITON_FUSION", disabled)
    assert not triton_ops.situ_fusion_enabled() and not triton_ops.norm_fusion_enabled()
    assert fusion_config.rope_fusion_enabled()
    assert caplog.text.count("effective=off") == 1


def test_hip_fusion_off_and_invalid_values(monkeypatch, caplog):
    assert triton_ops.configure_moss_triton_fusion("0") == "off"
    assert "HIP Triton" not in caplog.text
    with pytest.raises(ValueError, match="moss_triton_fusion"):
        triton_ops.configure_moss_triton_fusion("bogus")
    monkeypatch.setenv("MOSS_TRITON_FUSION", "bogus")
    with pytest.raises(ValueError, match="MOSS_TRITON_FUSION"):
        triton_ops.configure_moss_triton_fusion("off")


@pytest.mark.parametrize("mode", ["torch", "sdpa"])
def test_hip_every_sdpa_call_is_scoped(monkeypatch, mode):
    kernel = attention_dispatch.sdpa_kernel
    sdpa = F.scaled_dot_product_attention
    lengths = []
    active = False

    @contextmanager
    def scoped(backends):
        nonlocal active
        assert set(backends) == {SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH}
        with kernel(backends):
            active = True
            try:
                yield
            finally:
                active = False

    def checked_sdpa(q, k, v, **kwargs):
        assert active, "MOSS called SDPA outside sdpa_backend_context"
        lengths.append(q.shape[-2])
        return sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(attention_dispatch, "sdpa_kernel", scoped)
    monkeypatch.setattr(F, "scaled_dot_product_attention", checked_sdpa)
    model = _model()
    model.set_attn_mode(mode)
    model.enable_gradient_checkpointing()
    mask = torch.tensor([[True, False, True]])
    sample = model(torch.randn(1, 128, 2, 2), 1, torch.randn(1, 3, 16), mask).sample
    assert lengths == [2, 2, 6]
    sample.sum().backward()
    assert lengths[3:] == [6, 2, 2]
    x = torch.randn(1, 5, 32)
    moss_math._attention_packed(x, x, x, torch.randn(1, 5, 16), 2, ((0, 2), (2, 5)))
    assert lengths[-2:] == [2, 3] and not active


class _AcceleratorView(torch.Tensor):
    """Expose the accelerator branch predicate without moving CPU storage."""

    @property
    def is_cuda(self):
        return True


def test_hip_flash_dense_and_varlen_do_not_fall_back_to_sdpa(monkeypatch):
    calls = []

    def dense(q, k, v, dropout, softmax_scale):
        calls.append(("dense", q.shape, q.dtype))
        return v

    def varlen(q, k, v, cu_q, cu_k, max_q, max_k, dropout, softmax_scale):
        calls.append(("varlen", cu_q.tolist(), q.dtype))
        return v

    model = _model()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 3))
    monkeypatch.setattr(attention_dispatch, "flash_attn_v100_provider", False)
    monkeypatch.setattr(attention_dispatch, "flash_attn_func", dense)
    monkeypatch.setattr(attention_dispatch, "flash_attn_varlen_func", varlen)
    monkeypatch.setattr(F, "scaled_dot_product_attention", pytest.fail)
    model.set_attn_mode("flash")
    assert all(block.attn_mode == "flash" for block in (*model.layers, *model.text_embedder.blocks))
    x = torch.randn(1, 5, 32, dtype=torch.bfloat16)
    v = x.as_subclass(_AcceleratorView)
    rope = torch.randn(1, 5, 16, dtype=x.dtype)
    moss_math._attention(x, x, v, rope, 2, use_flash=True)
    moss_math._attention_packed(x, x, v, rope, 2, ((0, 2), (2, 5)), use_flash=True)
    assert calls == [("dense", (1, 5, 2, 16), x.dtype), ("varlen", [0, 2, 5], x.dtype)]
    monkeypatch.setattr(attention_dispatch, "flash_attn_varlen_func", None)
    with pytest.raises(RuntimeError, match="flash_attn_varlen_func"):
        moss_math._attention(x, x, v, rope, 2, use_flash=True)


def test_hip_retention_cannot_force_aten_flash_in_torch_mode():
    model = _model()
    model.enable_selective_checkpointing("retain_attention")
    x = torch.randn(1, 5, 32, dtype=torch.bfloat16).as_subclass(_AcceleratorView)
    with pytest.raises(RuntimeError, match="retain_attention on HIP requires attn_mode='flash'"):
        model.layers[0](x, torch.randn(1, 5, 16), torch.randn(1, 6, 32))


def test_hip_retention_uses_flash_wrappers_without_sdpa_fallback(monkeypatch):
    from library.models.moss_image import retain_attention

    # Autograd can restore saved CPU tensors without the _AcceleratorView subclass.
    # The separate dense/varlen test exercises the actual device guard.
    def check_cpu_flash(head_dim, tensor):
        assert head_dim == 16 and tensor.dtype == torch.bfloat16

    calls = []

    def flash_forward(q, k, v, *args, **kwargs):
        calls.append("forward")
        lse = q.new_zeros((1, 2, 5), dtype=torch.float32)
        return v.clone(), lse, None, None

    def flash_backward(dout, q, k, v, out, lse, dq, dk, dv, *args, **kwargs):
        calls.append("backward")
        assert lse.dtype == torch.float32 and lse.shape == (1, 2, 5)
        dq.zero_()
        dk.zero_()
        dv.copy_(dout)

    monkeypatch.setattr(attention_dispatch, "flash_attn_varlen_func", pytest.fail)
    monkeypatch.setattr(moss_math, "_check_flash", check_cpu_flash)
    monkeypatch.setattr(retain_attention, "_flash_backend", lambda: (flash_forward, flash_backward))
    monkeypatch.setattr(F, "scaled_dot_product_attention", pytest.fail)
    model = _model().bfloat16().requires_grad_(False)
    model.set_attn_mode("flash")
    model.enable_selective_checkpointing("retain_attention")
    x = torch.randn(1, 5, 32, dtype=torch.bfloat16).as_subclass(_AcceleratorView).requires_grad_()
    rope = torch.randn(1, 5, 16, dtype=x.dtype)
    mod = torch.randn(1, 6, 32, dtype=x.dtype)
    model.layers[0](x, rope, mod).sum().backward()
    assert calls == ["forward", "backward"]

    def missing_backend():
        raise RuntimeError("Flash wrappers unavailable")

    monkeypatch.setattr(retain_attention, "_flash_backend", missing_backend)
    with pytest.raises(RuntimeError, match="Flash wrappers unavailable"):
        model.layers[0](x, rope, mod)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fast_rms_norm_matches_moss_reference(dtype):
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(2, 5, 4, 128, generator=generator, dtype=dtype, requires_grad=True)
    norm = moss_math._RMSNorm(128).to(dtype)
    with torch.no_grad():
        norm.weight.uniform_(0.75, 1.25, generator=generator)
    grad = torch.randn(x.shape, generator=generator, dtype=dtype)
    expected = norm(x)
    actual = triton_ops.fast_rms_norm(x, norm.weight)
    reference_grads = torch.autograd.grad(expected, (x, norm.weight), grad)
    actual_grads = torch.autograd.grad(actual, (x, norm.weight), grad)
    for result, reference in zip((actual, *actual_grads), (expected, *reference_grads)):
        assert result.dtype == reference.dtype == dtype
        if dtype == torch.float32:
            torch.testing.assert_close(result, reference)
        else:
            assert (result.float() - reference.float()).norm() < 0.01 * reference.float().norm()


def test_hip_moss_fallback_preserves_jetfire_and_propagates_projection_failure(monkeypatch):
    from library.quantization import jetfire_triton
    from library.quantization.jetfire_wiring import apply_jetfire_to_training_model

    monkeypatch.setenv("DRAGON_JETFIRE_DISABLE_CUDA_EXT", "1")
    model = _model().bfloat16().requires_grad_(False)
    assert triton_ops.configure_moss_triton_fusion("all") == "off"
    summary = apply_jetfire_to_training_model(model, torch.nn.Module(), pack_device="cpu")
    assert summary.module_replaced == 6
    block = model.layers[0]
    assert all(isinstance(p, jetfire_triton.JetfireTritonLinear) for p in block.proj.values())
    x = torch.randn(1, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    qkv = block._qkv(x)
    assert all(t.shape == x.shape for t in qkv)
    sum(t.float().sum() for t in qkv).backward()
    assert x.grad.isfinite().all() and x.grad.count_nonzero()

    # Shared QKV uses this entry before CPU reference and accelerator GEMM diverge.
    def failed_projection(*args, **kwargs):
        raise RuntimeError("Jetfire projection failed")

    monkeypatch.setattr(jetfire_triton, "jetfire_triton_prequantized_linear", failed_projection)
    with pytest.raises(RuntimeError, match="Jetfire projection failed"):
        block._qkv(x)
