"""Exercise Jetfire dispatch with CPU storage and mocked CUDA/Triton launches."""
from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import MagicMock, Mock, call

import pytest
import torch

from library.quantization import jetfire_fused_nonlinear as fused
from library.training.compat_matrix import check_training_compat

FP16, BF16 = torch.float16, torch.bfloat16
SM75, SM86 = (7, 5), (8, 6)
ROUTES = [
    (SM75, FP16, FP16, False),
    (SM75, BF16, BF16, False),
    (SM86, FP16, FP16, False),
    (SM86, BF16, BF16, True),
    (SM86, BF16, FP16, False),
    (SM86, FP16, BF16, False),
]


@pytest.fixture
def cuda(monkeypatch):
    # Tensor subclasses would miss the exact-type check. Only change Python
    # metadata, leaving allocation, dispatcher keys and autograd on the CPU.
    from library.quantization import _jetfire_fused_nonlinear_kernels as kernels

    fused._clear_fused_cuda_cap_cache()
    probe = Mock(return_value=SM75)
    loader = Mock(return_value=Mock())
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.Tensor, "device", torch.device("cuda:2"))
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "get_device_capability", probe)
    monkeypatch.setattr(fused, "ensure_jetfire_cuda_loaded", loader)

    def kernel(name):
        mock = MagicMock(name=name)
        monkeypatch.setattr(kernels, name, mock)
        return mock

    yield probe, loader, kernel
    fused._clear_fused_cuda_cap_cache()


@pytest.mark.parametrize("cap,dtype,out_dtype,native", ROUTES + [((8, 0), BF16, None, True)])
def test_extension_guard(cuda, cap, dtype, out_dtype, native):
    probe, loader, _ = cuda
    probe.return_value = cap
    x = torch.empty(1, dtype=dtype)
    assert fused._cuda_fused_nonlinear_ext(x, out_dtype) is (loader.return_value if native else None)
    if native:
        loader.assert_called_once_with(device=x.device)
    else:
        loader.assert_not_called()


def test_probe_failure_cached_until_reset(cuda):
    probe, loader, _ = cuda
    probe.side_effect = RuntimeError("capability unavailable")
    x = torch.empty(1, dtype=BF16)
    for _ in range(2):
        assert fused._cuda_fused_nonlinear_ext(x) is None
    probe.assert_called_once_with(2)
    loader.assert_not_called()
    fused._clear_fused_cuda_cap_cache()
    probe.side_effect = None
    probe.return_value = SM86
    assert fused._cuda_fused_nonlinear_ext(x) is loader.return_value


def test_capability_and_warning_per_device(cuda, monkeypatch, caplog):
    probe, loader, _ = cuda
    probe.side_effect = {2: SM75, 3: SM86}.__getitem__
    for index in (2, 3, 2, 3):
        monkeypatch.setattr(torch.Tensor, "device", torch.device(f"cuda:{index}"))
        assert fused._cuda_fused_nonlinear_ext(torch.empty(1, dtype=FP16)) is None
        ext = fused._cuda_fused_nonlinear_ext(torch.empty(1, dtype=BF16))
        assert ext is (loader.return_value if index == 3 else None)
    assert probe.call_args_list == [call(2), call(3)]
    messages = [record.getMessage() for record in caplog.records if record.name == fused.__name__]
    assert messages == [
        f"Jetfire CUDA fused nonlinear kernels are SM80+ BF16 only; routing cuda:{index}/torch.float16 "
        "to Triton fused kernels to avoid unfused FP32 ATen fallback."
        for index in (2, 3)
    ]


def test_cpu_and_tensor_subclass_do_not_probe(monkeypatch):
    probe, loader = Mock(), Mock()
    monkeypatch.setattr(torch.cuda, "get_device_capability", probe)
    monkeypatch.setattr(fused, "ensure_jetfire_cuda_loaded", loader)
    x = torch.empty(1, dtype=BF16)
    assert fused._cuda_fused_nonlinear_ext(x) is None
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    assert fused._cuda_fused_nonlinear_ext(torch.nn.Parameter(x)) is None
    probe.assert_not_called()
    loader.assert_not_called()


@pytest.mark.parametrize("cap,dtype,out_dtype,native", ROUTES)
@pytest.mark.parametrize("kind", ["gelu", "swiglu", "situ_glu"])
def test_elementwise_forward_backward(cuda, cap, dtype, out_dtype, native, kind):
    probe, loader, kernel = cuda
    probe.return_value = cap
    ext = loader.return_value
    fwd = kernel(f"_fused_{kind}_quantize_block_int8_2d_kernel")
    bwd = kernel(f"_fused_{kind}_bwd_kernel")
    rows, width = 33, 256
    x = torch.empty(rows, width * (2 if kind == "situ_glu" else 1), dtype=dtype, requires_grad=True)
    inputs = (x, torch.empty_like(x, requires_grad=True)) if kind == "swiglu" else (x,)
    dy = torch.empty(rows, width, dtype=out_dtype)
    approx = ("tanh",) if kind == "gelu" else ()
    native_fwd = getattr(ext, f"jf_fused_{kind}_quant")
    native_bwd = getattr(ext, f"jf_fused_{kind}_bwd")
    native_fwd.return_value = fused._outputs(x, dy.shape, out_dtype, "e8m0")
    grads = tuple(torch.empty_like(value) for value in inputs)
    native_bwd.return_value = grads if kind == "swiglu" else grads[0]

    producer = getattr(fused, f"fused_{kind}_quantize_block_int8_2d")
    outputs = producer(*inputs, out_dtype=out_dtype, write_fp=False, **({"approximate": "tanh"} if approx else {}))
    dx = torch.autograd.grad(outputs[0], inputs, dy)
    assert outputs[0].dtype == out_dtype and outputs[0].shape == dy.shape
    assert all(g.shape == value.shape and g.dtype == dtype for g, value in zip(dx, inputs, strict=True))
    if native:
        native_fwd.assert_called_once_with(*inputs, *approx, out_dtype, "e8m0", False)
        native_bwd.assert_called_once_with(dy, *inputs, *approx)
        assert not fwd.mock_calls and not bwd.mock_calls
        return

    loader.assert_not_called()
    assert not ext.mock_calls
    options = {"APPROX_TANH": True} if approx else {}
    fwd.__getitem__.assert_called_once_with((2, 2))
    fwd.__getitem__.return_value.assert_called_once_with(
        *inputs, *outputs, rows, width, ROW_TILES=1, COL_TILES=4, IS_E8M0=True, K128=False,
        WRITE_FP=False, num_warps=8, **options,
    )
    grid, size = ((rows, 1), width) if kind == "situ_glu" else ((9,), rows * width)
    bwd.__getitem__.assert_called_once_with(grid)
    bwd.__getitem__.return_value.assert_called_once_with(*inputs, dy, *dx, size, BLOCK=1024, num_warps=4, **options)


@pytest.mark.parametrize("cap,dtype,out_dtype,native", ROUTES)
@pytest.mark.parametrize("width,layernorm", [(128, True), (4224, False)])
def test_norm_forward_backward(cuda, cap, dtype, out_dtype, native, width, layernorm):
    probe, loader, kernel = cuda
    probe.return_value = cap
    ext = loader.return_value
    fwd = kernel("_fused_norm_mod_quantize_block_int8_2d_kernel")
    row = kernel("_norm_mod_bwd_row_kernel")
    tiled = kernel("_fused_norm_mod_bwd_dx_kernel")
    params = kernel("_fused_norm_mod_bwd_params_kernel")
    x = torch.empty(2, 3, width, dtype=dtype, requires_grad=True)
    w, b = (torch.empty(width, requires_grad=True) for _ in range(2))
    scale, shift = (torch.empty(2, width, dtype=dtype, requires_grad=True) for _ in range(2))
    inputs = (x, w, b, scale, shift)
    dy = torch.empty_like(x, dtype=out_dtype)
    args = (*inputs, None, 1e-5, layernorm, out_dtype, "fp32", True, "affine")
    stats = fused._norm_stats_fake(*args)
    ext.jf_norm_mod_fwd.return_value = stats
    ext.jf_norm_mod_bwd.side_effect = fused._norm_backward_fake
    outputs = fused.fused_norm_mod_quantize_block_int8_2d(
        *inputs, eps=1e-5, is_layernorm=layernorm, out_dtype=out_dtype, scale_format="fp32", rounding="affine",
    )
    dx, dw, db, ds, dshift = torch.autograd.grad(outputs[0], inputs, dy)
    assert dx.shape == x.shape and dw.shape == db.shape == w.shape and ds.shape == dshift.shape == scale.shape
    if native:
        ext.jf_norm_mod_fwd.assert_called_once_with(*args)
        ext.jf_norm_mod_bwd.assert_called_once_with(
            dy, x, w, b, scale, stats[3], stats[4] if layernorm else None, None, 31, "affine",
        )
        assert not any(k.mock_calls for k in (fwd, row, tiled, params))
        return

    loader.assert_not_called()
    assert not ext.mock_calls
    fwd.__getitem__.assert_called_once_with((1,))
    launch = fwd.__getitem__.return_value
    rstd, mean = launch.call_args.args[9:11]
    assert rstd.shape == (6,) and mean.numel() == (6 if layernorm else 0)
    common = {
        "IS_LAYERNORM": layernorm, "HAS_WEIGHT": True, "HAS_MOD": True, "HAS_SAMPLE_IDS": False,
        "ROUND_INPUT": False, "ROUND_AFFINE": True,
    }
    launch.assert_called_once_with(
        *inputs, None, *outputs, rstd, mean, 6, width, 3, 1e-5, BLOCK_K=128, HAS_BIAS=True, HAS_SHIFT=True,
        IS_E8M0=False, WRITE_FP=True, num_warps=8, enable_fp_fusion=False, **common,
    )
    dx_kernel, grid, block = (row, (6,), {"BLOCK_D": 128}) if width == 128 else (tiled, (1,), {"BLOCK_K": 128})
    dx_kernel.__getitem__.assert_called_once_with(grid)
    dx_kernel.__getitem__.return_value.assert_called_once_with(
        x, dy, w, scale, None, rstd, mean if layernorm else None, dx, 6, width, 3, num_warps=4, **block, **common,
    )
    params.__getitem__.assert_called_once_with((2, width // 64))
    launch = params.__getitem__.return_value
    buffers = launch.call_args.args[8:12]
    assert all(buf.dtype == torch.float32 for buf in buffers)
    launch.assert_called_once_with(
        x, dy, w, b, scale, None, rstd, mean if layernorm else None, *buffers, 6, width, 3,
        BLOCK_K=64, ROW_BLOCK=64, HAS_BIAS=True, num_warps=4, **common,
    )


@pytest.mark.parametrize("cap,dtype", [(SM75, FP16), (SM86, BF16)])
def test_norm_inference_and_saved_stats_bypass_native_registration(cuda, monkeypatch, cap, dtype):
    probe, loader, kernel = cuda
    probe.return_value = cap
    # FP16 affine parameters also disqualify an otherwise native SM86 norm.
    x = torch.empty(4, 128, dtype=dtype, requires_grad=True)
    weight = torch.empty(128, dtype=FP16)
    fwd = kernel("_fused_norm_mod_quantize_block_int8_2d_kernel")
    bwd = kernel("_norm_mod_bwd_row_kernel")
    for name in ("fused_norm_mod_quant_fwd", "_norm_mod_with_stats", "fused_norm_mod_quant_bwd"):
        monkeypatch.setattr(torch.ops.dragon_jetfire, name, None)
    with torch.no_grad():
        fused.fused_norm_mod_quantize_block_int8_2d(x, weight)
    outputs = fused._fused_ops(x)._norm_mod_with_stats.default(
        x, weight, None, None, None, None, 1e-6, False, dtype, "e8m0", True, "input",
    )
    torch.autograd.grad(outputs[0], x, torch.ones_like(x))
    assert fwd.__getitem__.return_value.call_count == 2
    assert bwd.__getitem__.return_value.call_args.args[5] is outputs[3]
    assert not loader.return_value.mock_calls
    loader.assert_not_called()


def test_guarded_ops_fullgraph_cpu(monkeypatch):
    # Exercise the CUDA graph's private schemas and fake implementations with
    # CPU tensors. The public CPU graph continues to use dragon_jetfire.
    monkeypatch.setattr(fused, "_fused_ops", lambda _: torch.ops._dragon_jetfire_fused)
    probe, loader = Mock(), Mock()
    monkeypatch.setattr(torch.cuda, "get_device_capability", probe)
    monkeypatch.setattr(fused, "ensure_jetfire_cuda_loaded", loader)

    def forward(x):
        a = fused.fused_gelu_quantize_block_int8_2d(x)[0]
        b = fused.fused_swiglu_quantize_block_int8_2d(a, x)[0]
        c = fused.fused_situ_glu_quantize_block_int8_2d(b)[0]
        return fused.fused_norm_mod_quantize_block_int8_2d(c)[0]

    x = torch.randn(4, 128, requires_grad=True)
    reference = forward(x)
    result = torch.compile(forward, backend="aot_eager", fullgraph=True)(x)
    torch.testing.assert_close(result, reference)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), x), torch.autograd.grad(reference.sum(), x))
    probe.assert_not_called()
    loader.assert_not_called()


@pytest.mark.parametrize("cap,selected,enabled,base,warn", [
    (SM75, None, True, "w8a8_jetfire", True),
    (SM86, (SM86, SM75), True, "w8a8_jetfire", True),
    (SM75, (SM86,), True, "w8a8_jetfire", False),
    (SM86, None, True, "w8a8_jetfire", False),
    (None, None, True, "w8a8_jetfire", False),
    (SM75, None, False, "w8a8_jetfire", False),
    (SM75, None, True, "bf16", False),
])
def test_preflight_warning(cap, selected, enabled, base, warn):
    result = check_training_compat(
        {"base_compute": base, "mixed_precision": "fp16", "jetfire_fused_nonlinear": enabled},
        device_capability=cap, selected_device_capabilities=selected, unverified_policy="strict",
    )
    assert result.ok and not result.errors
    warnings = [issue for issue in result.warnings if issue.key == "jetfire_fused_nonlinear"]
    assert len(warnings) == int(warn)
    if warn:
        assert warnings[0].code == "jetfire_fused_nonlinear_triton"
        for text in ("SM75", "CUDA BF16", "SM80+", "Triton", "plain INT8", "disable --jetfire_fused_nonlinear"):
            assert text in warnings[0].message
