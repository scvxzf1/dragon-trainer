"""CPU checks for MOSS QK normalization, weighted split-half RoPE and retained attention."""

import pytest
import torch

from library.models.moss_image import math as moss
from library.models.moss_image import retain_attention, triton_ops
from library.ops import fusion_config, norm_mod, rope


@pytest.fixture(autouse=True)
def _isolate_fusion(monkeypatch):
    monkeypatch.delenv("DRAGON_DIT_TRITON_FUSION", raising=False)
    monkeypatch.setattr(fusion_config, "_RUNTIME_FUSION_MODE", None)
    monkeypatch.setattr(triton_ops, "_RUNTIME_FUSION_MODE", "off")
    torch.manual_seed(73)


@pytest.fixture
def rope_calls(monkeypatch):
    calls = []

    def record(q, k, cos, sin, **kwargs):
        calls.append(kwargs)
        return rope.fused_qknorm_rope_cos_sin(q, k, cos, sin, **kwargs)

    monkeypatch.setattr(moss, "fused_qknorm_rope_cos_sin", record)
    return calls


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_preserves_activation_dtype(dtype):
    norm = moss._RMSNorm(16)
    torch.nn.init.uniform_(norm.weight, 0.5, 1.5)
    x = torch.randn(2, 7, 3, 16, dtype=dtype, requires_grad=True)
    ref = torch.nn.functional.rms_norm(x.float(), (16,), norm.weight, eps=1e-6).to(dtype)
    actual = norm(x)
    assert actual.dtype == dtype and norm.weight.dtype == torch.float32
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    dx, dw = torch.autograd.grad(actual.sum(), (x, norm.weight))
    expected = torch.autograd.grad(ref.sum(), (x, norm.weight))
    torch.testing.assert_close((dx, dw), expected, rtol=0, atol=0)
    assert dx.dtype == dtype and dw.dtype == torch.float32
    assert dx.isfinite().all() and dw.isfinite().all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_rmsnorm_triton_preserves_low_precision_storage(monkeypatch, dtype):
    from triton.runtime.interpreter import InterpretedFunction

    # Exercise the CUDA branch and the actual Triton bodies on CPU storage.
    for name in ("_sample", "_norm_grad", "_norm_mod_fwd", "_norm_mod_bwd_dx"):
        monkeypatch.setattr(norm_mod, name, InterpretedFunction(getattr(norm_mod, name).fn))
    monkeypatch.setattr(norm_mod.tl, "sum", InterpretedFunction(norm_mod.tl.sum.fn))
    monkeypatch.setattr(moss, "norm_fusion_enabled", lambda: True)
    norm = moss._RMSNorm(16)
    # The CPU interpreter truncates BF16 stores. Use binary-exact non-unit
    # scales and unit normalized values to isolate storage and dW reduction.
    with torch.no_grad():
        norm.weight.copy_(torch.arange(8, 24) / 16)
    x = torch.full((1, 8, 16), 8., dtype=dtype, requires_grad=True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: tensor is x))
    out = norm(x)
    assert out.dtype == dtype
    assert out.grad_fn.saved_tensors[0] is x
    assert out.grad_fn.saved_tensors[1] is norm.weight
    grad = torch.full_like(out, 16384)
    dx, dw = torch.autograd.grad(out, (x, norm.weight), grad)
    ref = torch.nn.functional.rms_norm(x.float(), (16,), norm.weight, eps=1e-6).to(dtype)
    expected_dw, = torch.autograd.grad(ref, norm.weight, grad)
    assert dx.dtype == dtype and dx.isfinite().all()
    assert dw.dtype == torch.float32 and dw.min() > 65504
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(dw, expected_dw, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_weighted_split_half_rope_outputs_and_gradients(dtype):
    # Strided packed Q/K, broadcast tables and a non-default epsilon.
    q, k, v = torch.randn(2, 7, 3, 3, 16, dtype=dtype).unbind(2)
    q.requires_grad_()
    k.requires_grad_()
    qw, kw = (torch.randn(16, requires_grad=True) for _ in range(2))
    positions = moss._RoPE(16, 10000)(2, 2, 3, "cpu").to(dtype)
    eps = 0.0125
    actual = rope.fused_qknorm_rope_cos_sin(
        q, k, *moss._rope_tables(positions), q_weight=qw, k_weight=kw, eps=eps,
        interleaved=False, layout="bshd",
    )
    expected = tuple(
        moss._rotate(torch.nn.functional.rms_norm(x.float(), (16,), w, eps), positions.float()).to(dtype)
        for x, w in ((q, qw), (k, kw))
    )
    inputs, upstream = (q, k, qw, kw), (v, torch.randn_like(k))
    grads = torch.autograd.grad(actual, inputs, upstream)
    ref_grads = torch.autograd.grad(expected, inputs, upstream)
    for result, ref in zip(actual + grads, expected + ref_grads, strict=True):
        torch.testing.assert_close(result, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("train_weights,used", [(False, "qk"), (True, "qk"), (True, "q"), (True, "k")])
def test_paired_triton_cpu_interpreter(monkeypatch, train_weights, used):
    # Execute the same Triton bodies on CPU, including the two-dimensional grid.
    interpreter = pytest.importorskip("triton.runtime.interpreter")
    # tl.sum is itself a JIT function when Triton was imported in normal mode.
    monkeypatch.setattr(rope.tl, "sum", interpreter.InterpretedFunction(rope.tl.sum.fn))
    for name in ("_load_coeff", "_row_base", "_rope_kernel", "_paired_rope_kernel"):
        monkeypatch.setattr(rope, name, interpreter.InterpretedFunction(getattr(rope, name).fn))
    q, k, v = torch.randn(2, 5, 3, 3, 16, dtype=torch.float16).unbind(2)
    q.requires_grad_()
    k.requires_grad_()
    qw, kw = (torch.randn(16, requires_grad=train_weights) for _ in range(2))
    cos, sin = torch.randn(2, 2, 5, 8, dtype=q.dtype).unbind()
    options = (1e-6, 0.0, False, False, (0, 2, 1, 3))
    actual = rope._PairedRotary.apply(q, qw, k, kw, options, cos, sin, sin, cos)
    expected = rope.fused_qknorm_rope_cos_sin(
        q, k, cos.repeat(1, 1, 2), sin.repeat(1, 1, 2), qw, kw, layout="bshd",
    )
    inputs = (q, k, qw, kw) if train_weights else (q, k)
    upstream = (v, torch.randn_like(k))

    def gradients(outputs):
        selected = [i for i, side in enumerate("qk") if side in used]
        return torch.autograd.grad(
            [outputs[i] for i in selected], inputs, [upstream[i] for i in selected], allow_unused=True,
        )

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(gradients(actual), gradients(expected), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", ["joint", "packed", "text"])
@pytest.mark.parametrize("train_weights", [False, True])
def test_blocks_fuse_both_norms_and_rope(kind, train_weights, rope_calls):
    cls = moss._TextBlock if kind == "text" else moss._Block
    dtype = torch.float32 if train_weights else torch.float16
    block = cls(32, 64, 2).to(dtype).requires_grad_(False)
    weights = block.q_norm.float().weight, block.k_norm.float().weight
    for w in weights:
        w.uniform_(0.5, 1.5).requires_grad_(train_weights)
    x = torch.randn(1 if kind == "packed" else 2, 7, 32, dtype=dtype, requires_grad=True)
    positions = moss._RoPE(16, 10000)(2, 2, 3, "cpu").to(dtype)
    modulation = torch.randn(2, 6, 32, dtype=dtype)
    inputs = (x, *weights) if train_weights else (x,)
    upstream = torch.randn_like(x)

    def run(mode):
        fusion_config.set_dit_triton_fusion_mode(mode)
        if kind == "text":
            out = block._forward(x, positions)
        elif kind == "packed":
            out = block._forward_packed(x, positions, modulation, ((0, 3), (3, 7)), moss._rope_tables(positions))
        else:
            out = block._forward(x, positions, modulation)
        return out, *torch.autograd.grad(out, inputs, upstream)

    expected = run("off")
    actual = run("rope")
    call, = rope_calls
    assert call["q_weight"] is weights[0] and call["k_weight"] is weights[1]
    assert call["eps"] == 1e-6 and call["layout"] == "bshd" and not call["interleaved"]
    for result, ref in zip(actual, expected, strict=True):
        # The fused path rounds only after RoPE, eager also rounds after RMSNorm.
        if dtype == torch.float16:
            assert result.dtype == dtype
            assert (result.float() - ref.float()).norm() < 0.003 * ref.float().norm()
        else:
            torch.testing.assert_close(result, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("reason", ["hook", "child", "patched_forward", "rope_grad"])
def test_normalization_fallbacks(reason, rope_calls):
    block = moss._Block(32, 64, 2)
    x = torch.randn(1, 7, 32)
    positions = moss._RoPE(16, 10000)(2, 2, 3, "cpu").requires_grad_(reason == "rope_grad")
    modulation = torch.randn(1, 6, 32)
    if reason == "hook":
        block.k_norm.register_forward_hook(lambda module, args, out: out * 0.5)
    elif reason == "child":
        block.q_norm.extra = torch.nn.Identity()
    elif reason == "patched_forward":
        block.q_norm.forward = lambda value: value * 0.5
    expected = block(x, positions, modulation)
    fusion_config.set_dit_triton_fusion_mode("rope")
    actual = block(x, positions, modulation)
    torch.testing.assert_close(actual, expected)
    if positions.requires_grad:
        assert not rope_calls
        grad, = torch.autograd.grad(actual.sum(), positions)
        assert grad.isfinite().all() and grad.count_nonzero()
    else:
        call, = rope_calls
        assert call["q_weight"] is None and call["k_weight"] is None


def test_retained_qkv_is_normalized_once(rope_calls):
    block = moss._Block(32, 64, 2)
    for norm in (block.q_norm, block.k_norm):
        torch.nn.init.uniform_(norm.weight, 0.5, 1.5)
    x = torch.randn(1, 7, 32)
    positions = moss._RoPE(16, 10000)(2, 2, 3, "cpu")
    modulation = torch.zeros(1, 6, 32)
    y = block.norm1(x)
    q = block.q_norm(block.proj["q"](y).unflatten(-1, (2, 16)))
    k = block.k_norm(block.proj["k"](y).unflatten(-1, (2, 16)))
    v = block.proj["v"](y)
    fusion_config.set_dit_triton_fusion_mode("rope")
    torch.testing.assert_close(block._qkv(y), (q.flatten(2), k.flatten(2), v))
    actual = retain_attention._pre_attn(block, x, positions, modulation, None, use_flash=False)
    expected = moss._rotate(q, positions), moss._rotate(k, positions), v.unflatten(-1, (2, 16))
    torch.testing.assert_close(actual, expected)
    call, = rope_calls
    assert call["q_weight"] is block.q_norm.weight and call["k_weight"] is block.k_norm.weight
    weights = block.q_norm.weight, block.k_norm.weight
    upstream = tuple(torch.randn_like(t) for t in actual[:2])
    dw = torch.autograd.grad(actual[:2], weights, upstream)
    ref = torch.autograd.grad(expected[:2], weights, upstream)
    torch.testing.assert_close(dw, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["off", "rope"])
def test_long_sequence_fp32_norm_weight_reduction(dtype, mode):
    fusion_config.set_dit_triton_fusion_mode(mode)
    norms = moss._RMSNorm(16), moss._RMSNorm(16)
    for norm in norms:
        torch.nn.init.uniform_(norm.weight, 0.5, 1.5)
    # Identity rotation isolates the norm. A reduction over 4200 tokens
    # with upstream 16 exceeds FP16 even though every activation is finite.
    shape = (1, 4200, 16)
    q, k = (torch.full(shape, value, dtype=dtype, requires_grad=True) for value in (1., -1.))
    positions = torch.cat((torch.zeros(1, 4200, 8), torch.ones(1, 4200, 8)), -1)
    actual = moss._attention_heads(q, k, torch.ones_like(q), positions, 1, qk_norms=norms)[:2]
    expected = tuple(
        torch.nn.functional.rms_norm(t.float(), (16,), norm.weight, eps=1e-6).to(dtype).unsqueeze(2)
        for t, norm in zip((q, k), norms, strict=True)
    )
    params = (q, k, norms[0].weight, norms[1].weight)
    upstream = tuple(torch.full_like(t, 16) for t in actual)
    grads = torch.autograd.grad(actual, params, upstream)
    ref_grads = torch.autograd.grad(expected, params, upstream)
    for dw in grads[2:]:
        assert dw.dtype == torch.float32 and dw.isfinite().all() and dw.abs().min() > 65504
    torch.testing.assert_close(actual + grads, expected + ref_grads, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["off", "rope"])
@pytest.mark.parametrize("promoted", [0, 1])
def test_heterogeneous_norm_hook_rounds_after_rope(dtype, mode, promoted):
    fusion_config.set_dit_triton_fusion_mode(mode)
    norms = moss._RMSNorm(16), moss._RMSNorm(16)
    for norm in norms:
        torch.nn.init.uniform_(norm.weight, 0.5, 1.5)
    calls = []

    def hook(module, args, out):
        calls.append(module)
        return out.float() + 0.00123

    norms[promoted].register_forward_hook(hook)
    q, k, v = (torch.randn(2, 7, 32, dtype=dtype, requires_grad=True) for _ in range(3))
    positions = moss._RoPE(16, 10000)(2, 2, 3, "cpu").to(dtype)
    actual = moss._attention_heads(q, k, v, positions, 2, qk_norms=norms)
    assert calls == [norms[promoted]] and all(t.dtype == v.dtype for t in actual)
    expected = []
    for i, t in enumerate((q, k)):
        normalized = torch.nn.functional.rms_norm(
            t.unflatten(-1, (2, 16)).float(), (16,), norms[i].weight, eps=1e-6,
        ).to(dtype).float()
        if i == promoted:
            normalized = normalized + 0.00123
        expected.append(moss._rotate(normalized, positions.float()).to(dtype))
    expected = (*expected, v.unflatten(-1, (2, 16)))
    upstream = tuple(torch.randn_like(t) for t in actual)
    params = (q, k, v, norms[0].weight, norms[1].weight)
    grads = torch.autograd.grad(actual, params, upstream)
    ref_grads = torch.autograd.grad(expected, params, upstream)
    torch.testing.assert_close(actual + grads, expected + ref_grads, rtol=0, atol=0)
