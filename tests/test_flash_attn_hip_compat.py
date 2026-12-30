"""Offline DTK FA2 contract tests and an opt-in hardware comparison."""

import importlib.util
import os
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from library.runtime import device_backend
from networks import attention_dispatch, flash_attn_hip_compat as compat


class _Extension(ModuleType):
    """Small differentiable surrogate with the DTK argument and alias contracts."""

    def fwd(
        self,
        q,
        k,
        v,
        out,
        alibi_slopes,
        dropout_p,
        scale,
        causal,
        left,
        right,
        softcap,
        return_softmax,
        generator,
        bhsd,
        s_aux,
        extra,
    ):
        self.fwd_args = (
            q,
            k,
            v,
            out,
            alibi_slopes,
            dropout_p,
            scale,
            causal,
            left,
            right,
            softcap,
            return_softmax,
            generator,
            bhsd,
            s_aux,
            extra,
        )
        self.out = q + 2 * k.sum() + 3 * v.sum()
        heads, length = q.shape[1:3] if bhsd else q.shape[1:3][::-1]
        self.lse = torch.ones(q.shape[0], heads, length, dtype=torch.float32)
        # Make checkpoint replay observable without implementing a dropout kernel.
        self.rng = torch.randint(2**31, (2,)) if dropout_p else torch.tensor([23, 42])
        # DTK returns both an alias and its base, plus aliases of the inputs.
        return (
            self.out.view_as(self.out),
            q,
            k,
            v,
            self.out,
            self.lse,
            None,
            self.rng,
            None,
        )

    def bwd(
        self,
        dout,
        q,
        k,
        v,
        out_padded,
        lse,
        dq,
        dk,
        dv,
        alibi_slopes,
        dropout_p,
        scale,
        causal,
        left,
        right,
        softcap,
        deterministic,
        generator,
        rng_state,
        bhsd,
    ):
        self.bwd_args = (
            dout,
            q,
            k,
            v,
            out_padded,
            lse,
            dq,
            dk,
            dv,
            alibi_slopes,
            dropout_p,
            scale,
            causal,
            left,
            right,
            softcap,
            deterministic,
            generator,
            rng_state,
            bhsd,
        )
        dq.copy_(dout)
        dk.fill_(2 * dout.sum())
        dv.fill_(3 * dout.sum())
        return dq, dk, dv, torch.empty_like(lse)


@pytest.fixture(scope="module")
def extension():
    # Never overwrite a real provider's operators, even on a DTK test host.
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("DRAGON_HIP_FA2_CUSTOMOP", raising=False)
        patch.setattr(compat, "_OP_NAMESPACE", "test_hip_fa2")
        patch.setattr(compat, "_registered", None)
        yield _Extension("flash_attn_cuda")


@pytest.fixture
def interface(extension):
    module = ModuleType("flash_attn.flash_attn_interface")
    module.flash_attn_cuda = extension
    module.flash_attn_func = Mock(__module__="flash_attn.flash_attn_interface")
    module.flash_attn_varlen_func = Mock()
    return module


def _load_dispatch(monkeypatch, interface, *, hip, v100=False):
    package = ModuleType("flash_attn", "Tesla V100" if v100 else "FA2")
    package.flash_attn_interface = interface
    monkeypatch.setitem(sys.modules, "flash_attn", package)
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    monkeypatch.setattr(device_backend, "is_rocm_backend", lambda: hip)
    spec = importlib.util.spec_from_file_location(
        "_hip_dispatch_test", attention_dispatch.__file__
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("bhsd", [False, True])
def test_idempotent_registration_fake_metadata_and_no_alias(extension, bhsd):
    op = compat.register_ops(extension)
    assert op is not None and compat.register_ops(extension) is op
    assert compat.register_ops(_Extension("other_provider")) is None
    shape = (2, 3, 5, 8) if bhsd else (2, 5, 3, 8)
    q, k, v = (torch.randn(shape, dtype=torch.float16) for _ in range(3))
    args = (q, k, v, 0.0, 0.25, False, -1, -1, 0.0, bhsd)
    out, lse, rng = op(*args)
    assert len({x.data_ptr() for x in (q, k, v, out, lse, rng)}) == 6
    assert out.data_ptr() == extension.out.data_ptr()
    assert lse.shape == (2, 3, 5) and lse.dtype == torch.float32
    assert rng.shape == (2,) and rng.dtype == torch.int64
    torch.library.opcheck(op, args, test_utils=("test_schema", "test_faketensor"))


@pytest.mark.parametrize("width,bhsd", [(8, False), (11, True)])
def test_dense_forward_and_backward_contract(interface, extension, width, bhsd):
    wrapped = compat.wrap_flash_attn_func(interface)
    q_shape = (1, 4, 5, width) if bhsd else (1, 5, 4, width)
    kv_shape = (1, 2, 3, width) if bhsd else (1, 3, 2, width)
    q = torch.ones(q_shape, requires_grad=True)
    k = torch.full(kv_shape, 2.0, requires_grad=True)
    v = torch.full(kv_shape, 3.0, requires_grad=True)
    out = wrapped(
        q, k, v, 0.125, causal=True, window_size=(7, 3), softcap=4.0, bhsd=bhsd
    )
    torch.testing.assert_close(out, q + 2 * k.sum() + 3 * v.sum())
    out.sum().backward()

    fwd, bwd = extension.fwd_args, extension.bwd_args
    params = (0.125, width**-0.5, True, 7, 3, 4.0)
    assert fwd[3:] == (None, None, *params, False, None, bhsd, None, 0.0)
    assert bwd[9:18] == (None, *params, False, None)
    assert bwd[18].data_ptr() == extension.rng.data_ptr() and bwd[19] is bhsd
    assert bwd[4].data_ptr() == extension.out.data_ptr()
    assert bwd[5].data_ptr() == extension.lse.data_ptr()
    assert bwd[0].stride(-1) == 1 and bwd[0].shape == extension.out.shape
    assert bwd[0][..., width:].count_nonzero() == 0
    for i, tensor in enumerate((q, k, v)):
        assert fwd[i].shape[-1] == (width + 7) // 8 * 8
        torch.testing.assert_close(fwd[i][..., :width], tensor)
        assert fwd[i].data_ptr() == bwd[1 + i].data_ptr()
        assert bwd[6 + i].shape == fwd[i].shape
    torch.testing.assert_close(q.grad, torch.ones_like(q))
    torch.testing.assert_close(k.grad, torch.full_like(k, 2 * out.numel()))
    torch.testing.assert_close(v.grad, torch.full_like(v, 3 * out.numel()))
    interface.flash_attn_func.assert_not_called()


@pytest.mark.parametrize("width", [8, 11])
def test_strided_qkv_and_dout_preserve_gradients(interface, extension, width):
    wrapped = compat.wrap_flash_attn_func(interface)
    base = torch.randn(3, 1, 5, 2, 2 * width, requires_grad=True)
    q, k, v = base[..., ::2].unbind(0)
    # Exact sums keep the reference independent of the padded reduction order.
    upstream = torch.arange(base[0].numel(), dtype=base.dtype).view_as(base[0])
    dout = upstream[..., ::2]
    assert all(x.stride(-1) == 2 for x in (q, k, v, dout))

    out = wrapped(q, k, v)
    (grad,) = torch.autograd.grad(out, base, dout)
    kernel_dout = extension.bwd_args[0]
    assert all(x.stride(-1) == 1 for x in (*extension.fwd_args[:3], kernel_dout))
    assert kernel_dout.shape == extension.out.shape
    torch.testing.assert_close(kernel_dout[..., :width], dout)
    assert kernel_dout[..., width:].count_nonzero() == 0
    assert grad[..., 1::2].count_nonzero() == 0
    dq, dk, dv = grad[..., ::2].unbind(0)
    torch.testing.assert_close(dq, dout)
    torch.testing.assert_close(dk, (2 * dout.sum()).expand_as(k))
    torch.testing.assert_close(dv, (3 * dout.sum()).expand_as(v))


@pytest.mark.parametrize(
    "extra",
    [
        {"alibi_slopes": torch.ones(2)},
        {"s_aux": torch.ones(2)},
        {"deterministic": True},
        {"return_attn_probs": True},
    ],
)
def test_advanced_arguments_pass_through_unmodified(interface, extra):
    wrapped = compat.wrap_flash_attn_func(interface)
    q = torch.zeros(1, 2, 3, 8)
    assert (
        wrapped(q, q, q, bhsd=True, **extra) is interface.flash_attn_func.return_value
    )
    interface.flash_attn_func.assert_called_once_with(q, q, q, bhsd=True, **extra)


def test_positional_alibi_passes_through(interface):
    wrapped = compat.wrap_flash_attn_func(interface)
    q = torch.zeros(1, 2, 3, 8)
    args = (q, q, q, 0.0, None, False, (-1, -1), 0.0, torch.ones(3))
    assert wrapped(*args) is interface.flash_attn_func.return_value
    interface.flash_attn_func.assert_called_once_with(*args)


@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_pybind_doc_signature_and_incompatible_abis(monkeypatch, interface, error):
    signature = Mock(side_effect=error("no signature found for builtin"))
    monkeypatch.setattr(compat, "inspect", SimpleNamespace(signature=signature))

    def native(name, types):
        fields = ", ".join(f"arg{i}: {kind}" for i, kind in enumerate(types))
        return Mock(
            __doc__=f"{name}({fields}) -> list[torch.Tensor]",
            side_effect=AssertionError("ABI detection must not launch a kernel"),
        )

    options = [
        "float",
        "float",
        "bool",
        "int",
        "int",
        "float",
        "bool",
        "Optional[Generator]",
    ]
    fwd_types = ["Tensor"] * 5 + options + ["bool", "torch.Tensor | None"]
    fwd = native("fwd", fwd_types + ["typing.SupportsFloat"])
    bwd = native("bwd", ["Tensor"] * 10 + options + ["Optional[torch.Tensor]", "bool"])
    interface.flash_attn_cuda = SimpleNamespace(fwd=fwd, bwd=bwd)
    assert compat._supports_dtk(interface.flash_attn_cuda)
    assert signature.call_count == 2
    for provider in (
        None,
        SimpleNamespace(fwd=fwd),
        SimpleNamespace(fwd=lambda *args: None, bwd=bwd),
        SimpleNamespace(fwd=fwd, bwd=native("bwd", ["Tensor"] * 20)),
        SimpleNamespace(fwd=native("fwd", fwd_types + ["Tensor"]), bwd=bwd),
        SimpleNamespace(
            fwd=native("fwd", ["Tensor"] * 13 + ["bool", "Tensor", "float"]), bwd=bwd
        ),
        SimpleNamespace(fwd=native("fwd", ["Tensor"] * 13), bwd=bwd),
    ):
        assert not compat._supports_dtk(provider)
    fwd.__doc__ = None
    with pytest.warns(RuntimeWarning, match="DTK.*signature"):
        assert compat.wrap_flash_attn_func(interface) is interface.flash_attn_func


@pytest.mark.parametrize("reason", ["disabled", "incompatible", "missing_op"])
def test_hip_falls_back_to_provider(monkeypatch, interface, reason):
    diagnostic = nullcontext()
    if reason == "disabled":
        monkeypatch.setenv("DRAGON_HIP_FA2_CUSTOMOP", "0")
    elif reason == "missing_op":
        monkeypatch.setattr(torch.library, "custom_op", None)
    else:
        interface.flash_attn_cuda = SimpleNamespace(fwd=lambda q: q, bwd=lambda q: q)
        diagnostic = pytest.warns(RuntimeWarning, match="DTK.*signature")
    with diagnostic:
        dispatch = _load_dispatch(monkeypatch, interface, hip=True)
    assert not dispatch.flash_attn_hip_compat_active
    assert dispatch.flash_attn_func is interface.flash_attn_func
    assert dispatch.flash_attn_varlen_func is interface.flash_attn_varlen_func


def test_registration_failure_warns_and_preserves_provider(monkeypatch, interface):
    monkeypatch.setattr(compat, "_registered", None)
    monkeypatch.setattr(
        compat, "_define_ops", Mock(side_effect=RuntimeError("unsupported torch"))
    )
    with pytest.warns(RuntimeWarning, match="unsupported torch"):
        assert compat.wrap_flash_attn_func(interface) is interface.flash_attn_func


@pytest.mark.parametrize("hip,v100", [(False, False), (False, True), (True, True)])
def test_cuda_and_v100_bypass_hip(monkeypatch, interface, hip, v100):
    v100_compat = SimpleNamespace(flash_attn_func=Mock(), flash_attn_varlen_func=Mock())
    monkeypatch.setitem(sys.modules, "networks.flash_attn_v100_compat", v100_compat)
    monkeypatch.setattr(
        compat, "wrap_flash_attn_func", Mock(side_effect=AssertionError)
    )
    dispatch = _load_dispatch(monkeypatch, interface, hip=hip, v100=v100)
    provider = v100_compat if v100 else interface
    assert not dispatch.flash_attn_hip_compat_active
    assert dispatch.flash_attn_v100_compat_active is v100
    assert dispatch.flash_attn_func is provider.flash_attn_func
    assert dispatch.flash_attn_varlen_func is provider.flash_attn_varlen_func


def test_dense_dispatch_fullgraph_backward(monkeypatch, interface, extension):
    dispatch = _load_dispatch(monkeypatch, interface, hip=True)
    assert dispatch.flash_attn_hip_compat_active
    assert dispatch.flash_attn_varlen_func is interface.flash_attn_varlen_func
    monkeypatch.setattr(
        dispatch, "flash_attn_available_for_tensor", lambda tensor: True
    )
    params = dispatch.AttentionParams.create_attention_params(
        "flash", softmax_scale=0.25
    )

    def block(q, k, v):
        return dispatch.dispatch_attention(q, k, v, attn_params=params)

    q, k, v = (
        torch.ones(1, 5, 2, 8, dtype=torch.bfloat16, requires_grad=True)
        for _ in range(3)
    )
    report = torch._dynamo.explain(block)(q, k, v)
    assert (report.graph_count, report.graph_break_count) == (1, 0)
    compiled = torch.compile(block, backend="aot_eager", fullgraph=True)
    out = compiled(q, k, v)
    assert out.shape == (1, 5, 16)
    out.sum().backward()
    assert extension.fwd_args[0].shape == q.shape
    assert extension.fwd_args[6] == 0.25 and extension.fwd_args[13] is False
    assert extension.bwd_args[19] is False
    torch.testing.assert_close(q.grad, torch.ones_like(q))
    interface.flash_attn_func.assert_not_called()


def test_checkpoint_replays_dropout_rng_and_gradients(interface, extension):
    from torch.utils.checkpoint import checkpoint

    wrapped = compat.wrap_flash_attn_func(interface)
    inputs = tuple(torch.randn(1, 5, 2, 11, requires_grad=True) for _ in range(3))
    dout = torch.randn_like(inputs[0])
    with torch.random.fork_rng(devices=[]):
        expected = wrapped(*inputs, dropout_p=0.25)
        expected_grads = torch.autograd.grad(expected, inputs, dout)
        expected_rng = extension.rng.clone()

    out = checkpoint(wrapped, *inputs, dropout_p=0.25, use_reentrant=False)
    first_rng = extension.rng
    grads = torch.autograd.grad(out, inputs, dout)
    assert extension.rng is not first_rng  # the forward kernel ran again
    assert extension.bwd_args[10] == 0.25
    assert torch.equal(first_rng, expected_rng)
    assert torch.equal(extension.bwd_args[18], expected_rng)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(grads, expected_grads)


def test_checkpointed_packed_qkv_dynamic_length(interface):
    from torch.utils.checkpoint import checkpoint

    wrapped = compat.wrap_flash_attn_func(interface)

    def block(packed):
        q, k, v = packed.unbind(2)
        return checkpoint(wrapped, q, k, v, use_reentrant=False)

    compiled = torch.compile(block, backend="aot_eager", fullgraph=True)
    for length in (5, 9):
        packed = torch.ones(1, length, 3, 2, 8, requires_grad=True)
        torch._dynamo.mark_dynamic(packed, 1, min=2, max=16)
        output = compiled(packed)
        assert output.shape == (1, length, 2, 8)
        output.sum().backward()
        dq, dk, dv = packed.grad.unbind(2)
        torch.testing.assert_close(dq, torch.ones_like(dq))
        torch.testing.assert_close(dk, torch.full_like(dk, 2 * output.numel()))
        torch.testing.assert_close(dv, torch.full_like(dv, 3 * output.numel()))
    interface.flash_attn_func.assert_not_called()


@pytest.mark.hardware
@pytest.mark.skipif(
    os.getenv("ANIMA_TEST_GPU") != "1" or os.getenv("DRAGON_HIP_FA2_CUSTOMOP") != "1",
    reason="requires explicit DTK FA2 hardware opt-in",
)
def test_dtk_fullgraph_matches_native_fa2():
    assert device_backend.is_rocm_backend() and torch.cuda.is_available()
    assert attention_dispatch.flash_attn_hip_compat_active
    from flash_attn.flash_attn_interface import flash_attn_func as native

    params = attention_dispatch.AttentionParams.create_attention_params("flash")

    def block(q, k, v):
        return attention_dispatch.dispatch_attention(q, k, v, attn_params=params)

    generator = torch.Generator(device="cuda").manual_seed(42)
    inputs = tuple(
        torch.randn(
            1,
            256,
            4,
            64,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
            requires_grad=True,
        )
        for _ in range(3)
    )
    report = torch._dynamo.explain(block)(*inputs)
    assert (report.graph_count, report.graph_break_count) == (1, 0), (
        report.break_reasons
    )
    expected = native(*inputs).flatten(2)
    dout = torch.randn(
        expected.shape, device="cuda", dtype=expected.dtype, generator=generator
    )
    expected_grads = torch.autograd.grad(expected, inputs, dout)
    actual = torch.compile(block, fullgraph=True)(*inputs)
    actual_grads = torch.autograd.grad(actual, inputs, dout)
    for name, result, reference in zip(
        ("out", "dq", "dk", "dv"),
        (actual, *actual_grads),
        (expected, *expected_grads),
    ):
        assert torch.isfinite(result).all(), name
        assert torch.equal(result.view(torch.int16), reference.view(torch.int16)), name
