"""Dual carrier gradients for the Jetfire SiTU and Norm+Mod producers."""
from __future__ import annotations

import inspect
import re
from contextlib import nullcontext
from unittest.mock import MagicMock

import pytest
import torch

from library.quantization import jetfire_fused_nonlinear as fused


_DTYPES = (torch.float16, torch.bfloat16)


def _assert_bits(actual, expected, name="gradient"):
    assert (actual.dtype, actual.shape, actual.device) == (expected.dtype, expected.shape, expected.device)
    # Include signed zero in the comparison.
    a = actual.contiguous().view(torch.uint8)
    b = expected.contiguous().view(torch.uint8)
    if not torch.equal(a, b):
        changed = (a != b).reshape(-1, actual.element_size()).any(-1).sum().item()
        max_abs = (actual.float() - expected.float()).abs().max().item()
        pytest.fail(f"{name} differs in {changed}/{actual.numel()} elements, max_abs={max_abs}")


def _grads(shape, dtype, device="cpu"):
    a = torch.randn(shape, dtype=dtype, device=device)
    b = torch.randn(shape, dtype=dtype, device=device)
    eps = torch.finfo(dtype).eps
    # Opposite ties, cancellation, negative zero and the smallest subnormal.
    a[..., :5] = a.new_tensor([1, 1 + eps, 1, -0.0, torch.finfo(dtype).tiny * eps])
    b[..., :5] = b.new_tensor([eps / 2, eps / 2, -1, -0.0, 0])
    return a, b


@pytest.mark.parametrize("dtype", _DTYPES)
def test_situ_cpu_rounds_before_derivative(dtype):
    torch.manual_seed(20)
    x = torch.randn(2, 7, 134, dtype=dtype, requires_grad=True)
    g0, g1 = _grads((2, 7, 67), dtype)
    g1 = g1.transpose(0, 1).contiguous().transpose(0, 1)
    carrier = fused.fused_situ_glu_quantize_block_int8_2d(x)[0]
    expected, = torch.autograd.grad(carrier, x, g0 + g1)
    actual = fused.fused_situ_glu_quantize_bwd_sum(x, g0, g1)
    _assert_bits(actual, expected)
    _assert_bits(fused.fused_situ_glu_quantize_bwd_sum(x, g0 + g1), expected)
    late = fused.fused_situ_glu_quantize_bwd_sum(x, g0.float() + g1.float())
    assert not torch.equal(actual, late)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("layernorm,rounding", [(False, "input"), (True, "affine"), (True, "float")])
def test_norm_cpu_all_grads_and_residual(dtype, layernorm, rounding):
    torch.manual_seed(21)
    args = [torch.randn(shape, dtype=dtype, requires_grad=True)
            for shape in ((2, 7, 67), (67,), (67,), (2, 67), (2, 67))]
    x, weight, bias, scale, _ = args
    ids = torch.arange(14) % 2 if layernorm else None
    options = dict(sample_ids=ids, is_layernorm=layernorm, rounding=rounding)
    carrier = fused.fused_norm_mod_quantize_block_int8_2d(*args, **options)[0]
    g0, g1 = _grads(x.shape, dtype)
    expected = torch.autograd.grad(carrier, args, g0 + g1)
    _, rstd, mean = fused._cpu_stats(x, layernorm, 1e-6)
    actual = fused.fused_norm_mod_quantize_bwd_sum(
        x, g0, g1, rstd=rstd, mean=mean if layernorm else None, weight=weight, bias=bias,
        scale=scale, sample_ids=ids, mask=31, rounding=rounding,
    )
    for grad, reference in zip(actual, expected, strict=True):
        _assert_bits(grad, reference)

    (base, extra), codes, scales = fused.fused_norm_mod_quantize_block_int8_2d(*args, split_grad=True, **options)
    assert base.data_ptr() == extra.data_ptr() and not codes.requires_grad and not scales.requires_grad
    seed = torch.randn_like(x)
    grads = torch.autograd.grad((base, extra, x), args, (g0, g1, seed))
    for grad, reference in zip(grads, (seed + expected[0], *expected[1:]), strict=True):
        _assert_bits(grad, reference)


@pytest.mark.parametrize("active", [(0,), (1,), (0, 1)])
def test_split_carrier_passes_separate_grads(monkeypatch, active):
    x = torch.randn(3, 130, dtype=torch.float16, requires_grad=True)
    pair, codes, scales = fused.fused_situ_glu_quantize_block_int8_2d(x, split_grad=True)
    assert pair[0] is not pair[1] and pair[0].data_ptr() == pair[1].data_ptr()
    assert not codes.requires_grad and not scales.requires_grad
    grads = _grads(pair[0].shape, x.dtype)
    selected = tuple(grads[i] for i in active)
    expected = fused._situ_backward(selected[0] if len(selected) == 1 else grads[0] + grads[1], x)
    calls = MagicMock(wraps=fused.fused_situ_glu_quantize_bwd_sum)
    monkeypatch.setattr(fused, "fused_situ_glu_quantize_bwd_sum", calls)
    actual, = torch.autograd.grad(tuple(pair[i] for i in active), x, selected)
    _assert_bits(actual, expected)
    calls.assert_called_once()
    _, grad_out, grad_extra = calls.call_args.args
    _assert_bits(grad_out, selected[0])
    if len(selected) == 2:
        _assert_bits(grad_extra, selected[1])
    else:
        assert grad_extra is None


@pytest.mark.parametrize("dtype", _DTYPES)
def test_cpu_ffn_with_prequantized_lora_consumers(dtype):
    from library.quantization import JetfireTritonLinear
    from networks.lora_modules.lora import LoRAModule

    torch.manual_seed(24)
    projections = [JetfireTritonLinear(torch.randn(shape) * 0.1, mode="bidirectional_int8")
                   for shape in ((128, 32), (32, 64))]
    adapters = [LoRAModule(f"ffn_{i}", layer, lora_dim=4, alpha=4) for i, layer in enumerate(projections)]
    with torch.no_grad():
        for adapter in adapters:
            adapter.lora_up.weight.normal_(std=0.1)
    x, weight, scale, shift = (torch.randn(shape, dtype=dtype, requires_grad=True)
                               for shape in ((1, 17, 32), (32,), (1, 32), (1, 32)))
    params = [p for adapter in adapters for p in (adapter.lora_down.weight, adapter.lora_up.weight)]
    seed = torch.randn_like(x)

    def project(i, payload):
        carrier, codes, scales = payload
        base, lora = carrier if isinstance(carrier, tuple) else (carrier, carrier)
        hidden, up = adapters[i]._prepare_fused_epilogue_inputs(lora)
        return projections[i].forward_prequantized_lora(base, codes, scales, "e8m0", hidden, up)

    def run(split):
        value = fused.fused_norm_mod_quantize_block_int8_2d(
            x, weight, scale=scale, shift=shift, rounding="input", split_grad=split,
        )
        hidden = fused.fused_situ_glu_quantize_block_int8_2d(project(0, value), split_grad=split)
        result = x + project(1, hidden)
        return result, *torch.autograd.grad(result, (x, weight, scale, shift, *params), seed)

    for actual, expected in zip(run(True), run(False), strict=True):
        assert expected.isfinite().all() and expected.count_nonzero()
        _assert_bits(actual, expected)


@pytest.mark.parametrize("bad", [torch.empty(1, 32), torch.empty(3, 32, dtype=torch.float16),
                                 torch.empty(3, 32, device="meta")])
def test_no_broadcast_promotion_or_device_mismatch(bad):
    g = torch.randn(3, 32)
    with pytest.raises(ValueError, match="grad_extra"):
        fused.fused_situ_glu_quantize_bwd_sum(torch.randn(3, 64), g, bad)
    with pytest.raises(ValueError, match="grad_extra"):
        fused.fused_norm_mod_quantize_bwd_sum(g, g, bad, rstd=torch.ones(3))


@pytest.mark.parametrize("width", [3072, 8192])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_dual_launch_arguments_on_cpu_storage(monkeypatch, width, dtype):
    from library.quantization import _jetfire_fused_nonlinear_kernels as kernels

    # Only inspect dispatch. Numerical coverage comes from the CPU and CUDA cases.
    g0, g1 = _grads((1, 3, width), dtype)
    combined = torch.empty(1, 3, width * 2, dtype=dtype)
    x, w, s = torch.empty_like(g0), torch.ones(width, dtype=dtype), torch.zeros(1, width, dtype=dtype)
    rstd = torch.ones(3)
    monkeypatch.setattr(torch.Tensor, "device", torch.device("cuda:0"))
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(fused, "_cuda_fused_nonlinear_ext", lambda *args: pytest.fail("single-gradient extension"))
    launches = []
    for name in ("_fused_situ_glu_bwd_kernel", "_norm_mod_bwd_row_kernel" if width <= 4096
                 else "_fused_norm_mod_bwd_dx_kernel", "_fused_norm_mod_bwd_params_kernel"):
        kernel = MagicMock(name=name)
        monkeypatch.setattr(kernels, name, kernel)
        launches.append(kernel.__getitem__.return_value)
    fused.fused_situ_glu_quantize_bwd_sum(combined, g0, g1)
    fused.fused_norm_mod_quantize_bwd_sum(x, g0, g1, rstd=rstd, weight=w, scale=s, mask=27, rounding="input")
    for launch in launches:
        launch.assert_called_once()
        assert launch.call_args.args[1] is g0
        assert launch.call_args.kwargs["grad_extra_ptr"] is g1
        assert launch.call_args.kwargs["HAS_GRAD_EXTRA"] is True


@pytest.mark.parametrize("sm,dtype", [(75, "fp16"), (86, "bf16")])
@pytest.mark.parametrize("extra", [False, True])
def test_offline_triton_grad_specializations(sm, dtype, extra):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    from library.quantization import _jetfire_fused_nonlinear_kernels as kernels

    norm = dict(IS_LAYERNORM=False, HAS_WEIGHT=True, HAS_MOD=True, HAS_SAMPLE_IDS=False,
                ROUND_INPUT=True, ROUND_AFFINE=False, MEAN=None, SAMPLE_IDS=None)
    types = {"M": "i32", "D": "i32", "SEQ_LEN": "i32", "RSTD": "*fp32",
             "DW": "*fp32", "DB": "*fp32", "DSCALE": "*fp32", "DSHIFT": "*fp32"}
    for kernel, flags, reads in (
        (kernels._fused_situ_glu_bwd_kernel, dict(K=8192, BLOCK=1024), 1),
        (kernels._norm_mod_bwd_row_kernel, dict(norm, BLOCK_D=4096), 1),
        (kernels._fused_norm_mod_bwd_dx_kernel, dict(norm, BLOCK_K=128), 2),
        (kernels._fused_norm_mod_bwd_params_kernel, dict(norm, BLOCK_K=64, ROW_BLOCK=64, HAS_BIAS=True), 1),
    ):
        params = inspect.signature(kernel.fn).parameters
        assert params["grad_extra_ptr"].default is None
        assert params["HAS_GRAD_EXTRA"].default is False
        assert kernel.arg_names.index("HAS_GRAD_EXTRA") in kernel.constexprs
        flags["HAS_GRAD_EXTRA"] = extra
        if not extra:
            flags["grad_extra_ptr"] = None
        sig = {name: "constexpr" if name in flags else types.get(name, "*" + dtype) for name in kernel.arg_names}
        attrs = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(sig.values()) if ty.startswith("*")}
        compiled = triton_compile(
            ASTSource(kernel, sig, constexprs=flags, attrs=attrs), target=GPUTarget("cuda", sm, 32),
            options={"num_warps": 4, "ptx_options": "--warn-on-spills --warning-as-error"},
        )
        assert compiled.asm["cubin"].startswith(b"\x7fELF")
        # Check the result type of the actual adds, including BOTH passes of streaming dx.
        low = "f16" if dtype == "fp16" else "bf16"
        adds = re.findall(rf"arith\.addf [^\n]*x{low}>", compiled.asm["ttir"])
        assert len(adds) == (reads if extra else 0), kernel.__name__
        if extra and dtype == "fp16":
            assert re.search(r"\badd(?:\.rn)?\.f16(?:x2)?\s", compiled.asm["ptx"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("seq", [1, 63, 4925])
@pytest.mark.parametrize("width", [3072, 8192])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_cuda_situ_bitwise(seq, width, dtype):
    from library.quantization._jetfire_fused_nonlinear_kernels import _fused_situ_glu_bwd_kernel

    torch.manual_seed(22)
    combined = torch.randn(1, seq, 2 * width, device="cuda", dtype=dtype)
    g0, g1 = _grads((1, seq, width), dtype, "cuda")
    # Explicit single-input Triton baseline even on devices with a native BF16 extension.
    expected = torch.empty_like(combined)
    _fused_situ_glu_bwd_kernel[(seq, width // 1024)](
        combined, g0 + g1, expected, width, BLOCK=1024, num_warps=4,
    )
    _assert_bits(fused.fused_situ_glu_quantize_bwd_sum(combined, g0, g1), expected, "d_combined")


def _exact_atomic_inputs(x, weight, bias, scale):
    # Multiple row blocks update the same FP32 buffers in unspecified order.
    # Keep all 4925 rows active, using common binary units so every partial
    # sum fits in 24 bits (4925 * 2048 < 2**24). Half-ULP ties still require
    # rounding before the reductions. Rounded norm and weight are +/-1,
    # affine is 0 or 2 and the modulation factor is 1/2.
    x.bernoulli_().mul_(2).sub_(1)
    weight.bernoulli_().mul_(2).sub_(1)
    bias.fill_(1)
    scale.fill_(-0.5)
    steps = int(1 / torch.finfo(x.dtype).eps)
    g0 = torch.randint(steps, 2 * steps, x.shape, device=x.device, dtype=torch.int16).to(x.dtype)
    g0.mul_(1 / steps)
    g0[:, 1::2].neg_()
    return g0, torch.full_like(g0, 0.5 / steps)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("seq", [1, 63, 4925])
@pytest.mark.parametrize("width", [3072, 8192])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_cuda_norm_bitwise(seq, width, dtype):
    torch.manual_seed(23)
    x = torch.randn(1, seq, width, device="cuda", dtype=dtype)
    weight, bias, scale = (torch.randn(shape, device="cuda", dtype=dtype)
                           for shape in ((width,), (width,), (1, width)))
    g0, g1 = _grads(x.shape, dtype, "cuda")
    for mask in ([1, 31] if seq > 64 else [31]):
        if seq > 64 and mask == 31:
            g0, g1 = _exact_atomic_inputs(x, weight, bias, scale)
        rstd = torch.rsqrt(x.float().square().mean(-1) + 1e-6).flatten()
        expected = fused._cuda_norm_gradients(g0 + g1, x, weight, bias, scale, rstd, None, None, mask, "input")
        actual = fused.fused_norm_mod_quantize_bwd_sum(
            x, g0, g1, rstd=rstd, weight=weight, bias=bias, scale=scale, mask=mask, rounding="input",
        )
        names = ("d_x", "d_weight", "d_bias", "d_scale", "d_shift")
        for name, grad, reference in zip(names, actual, expected, strict=True):
            if reference is None:
                assert grad.numel() == 0
            else:
                _assert_bits(grad, reference, name)
