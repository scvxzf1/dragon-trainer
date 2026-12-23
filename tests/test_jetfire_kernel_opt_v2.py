import os
import re

import pytest
import torch
from torch import nn

from library.quantization import jetfire_triton, jetfire_wiring
from library.quantization.jetfire_block_int8 import block_int8_matmul, quantize_block_int8_2d
from library.quantization.jetfire_triton import PackedBlockInt8Matrix, pack_reference_to_triton


requires_cuda = pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available(),
    reason="CUDA required",
)

_DENSE_BACKWARD = "forward_int8_backward_bf16"
_INT8_BACKWARD = "bidirectional_int8"
_SHAPES = (
    pytest.param((64, 96, 128), id="aligned"),
    pytest.param((37, 65, 97), id="tail"),
    pytest.param((4200, 2048, 2048), id="anima_2048"),
    pytest.param((4200, 2048, 8192), id="anima_8192"),
    pytest.param((1024, 3072, 3072), id="moss512_3072"),
    pytest.param((1024, 3072, 16384), id="moss512_16384"),
    pytest.param((4096, 3072, 3072), id="moss1024_3072"),
    pytest.param((4096, 3072, 16384), id="moss1024_16384"),
    pytest.param((4200, 6144, 16384), id="krea2_16384"),
)


def test_packed_public_validation_and_trusted_factory(monkeypatch):
    shape = (37, 65)
    codes = torch.zeros((64, 96), dtype=torch.int8)
    scales = torch.ones((2, 3))
    packed = PackedBlockInt8Matrix(shape, codes, scales, "fp32")
    for bad_codes, bad_scales, error in (
        (codes.float(), scales, "int8 codes"),
        (codes[:, :64], scales, "int8 codes"),
        (codes.T.contiguous().T, scales, "int8 codes"),
        (codes, scales.T.contiguous().T, "scales"),
        (codes, scales.byte(), "scales"),
        (codes, scales[:1], "scales"),
        (codes, torch.empty_like(scales, device="meta"), "same device"),
    ):
        with pytest.raises(ValueError, match=error):
            PackedBlockInt8Matrix(shape, bad_codes, bad_scales, "fp32")
    with pytest.raises(ValueError, match="scale_format"):
        PackedBlockInt8Matrix(shape, codes, scales, "bad")
    with pytest.raises(ValueError, match="block size"):
        PackedBlockInt8Matrix(shape, codes, scales, "fp32", block_size=16)

    def unexpected_validation(*args):
        pytest.fail("Trusted construction repeated public payload validation")

    monkeypatch.setattr(PackedBlockInt8Matrix, "__post_init__", unexpected_validation)
    trusted = PackedBlockInt8Matrix._from_trusted(shape, codes, scales, "fp32")
    assert trusted.shape == packed.shape and trusted.block_size == packed.block_size
    assert trusted.scale_format == packed.scale_format
    assert trusted.codes is packed.codes and trusted.scales is packed.scales


def test_kernel_references_are_cached():
    load = jetfire_triton._triton_kernels
    load.cache_clear()
    try:
        quantize, gemm = kernels = load()
        assert load() is kernels
        assert load.cache_info().misses == 1 and load.cache_info().hits == 1
        assert quantize.__name__ == "_quantize_block_int8_2d_kernel"
        assert gemm.fn.__name__ == "_jetfire_block_int8_gemm_kernel"
    finally:
        load.cache_clear()


@pytest.mark.parametrize("scale_format", ["e8m0", "fp32"])
@pytest.mark.parametrize("wrapper", ["wiring", "module"])
def test_frozen_wrappers_move_only_between_devices(monkeypatch, scale_format, wrapper):
    base = nn.Linear(65, 37).requires_grad_(False)
    payload = pack_reference_to_triton(quantize_block_int8_2d(base.weight, scale_format=scale_format))
    if wrapper == "wiring":
        bits = payload.scales.view(torch.int32) if scale_format == "fp32" else payload.scales
        base.register_buffer("_jetfire_codes", payload.codes)
        base.register_buffer("_jetfire_scale_bits", bits)
        forward = jetfire_wiring._make_base_forward(base, scale_format, _INT8_BACKWARD, "fp32")
        namespace = jetfire_wiring
        codes_attr = "_jetfire_codes"
    else:
        base = jetfire_triton.JetfireTritonLinear(payload, base.bias, mode=_INT8_BACKWARD)
        forward = base
        namespace = jetfire_triton
        codes_attr = "codes"

    calls, moves = [], []
    tensor_to = torch.Tensor.to

    def track_move(tensor, *args, **kwargs):
        moves.append((tensor, kwargs.get("device")))
        return tensor_to(tensor, *args, **kwargs)

    def capture(inputs, weight, bias, *, prequantized_weight, **kwargs):
        calls.append((inputs, bias, prequantized_weight))
        return inputs

    inputs = torch.zeros(3, 65)
    meta_inputs = torch.empty_like(inputs, device="meta")
    monkeypatch.setattr(namespace, "jetfire_triton_linear", capture)
    monkeypatch.setattr(torch.Tensor, "to", track_move)
    assert forward(inputs) is inputs
    assert len(moves) == 0
    captured_inputs, bias, packed = calls[-1]
    assert captured_inputs is inputs and bias is base.bias
    assert packed.codes is payload.codes
    assert packed.scales.untyped_storage().data_ptr() == payload.scales.untyped_storage().data_ptr()

    replacement = payload.codes.clone()
    setattr(base, codes_attr, replacement)
    assert forward(inputs) is inputs
    assert calls[-1][2].codes is replacement and len(moves) == 0

    assert forward(meta_inputs) is meta_inputs
    _, bias, packed = calls[-1]
    assert len(moves) == 3 and all(device == meta_inputs.device for _, device in moves)
    assert packed.codes.device == packed.scales.device == bias.device == meta_inputs.device
    assert getattr(base, codes_attr) is replacement and base.bias.device == inputs.device


def test_frozen_module_rejects_noncontiguous_assigned_buffer():
    source = quantize_block_int8_2d(torch.ones(37, 65), scale_format="fp32")
    layer = jetfire_triton.JetfireTritonLinear(pack_reference_to_triton(source))
    state = layer.state_dict()
    state["scale_bits"] = state["scale_bits"].T.contiguous().T
    layer.load_state_dict(state, assign=True)
    with pytest.raises(ValueError, match="scales"):
        layer(torch.zeros(3, 65))


def test_gemm_autotune_k_and_config_budget():
    _, gemm = jetfire_triton._triton_kernels()
    assert 1 <= len(gemm.configs) <= 10
    assert all(config.kwargs["BLOCK_K"] == 32 for config in gemm.configs)


@pytest.fixture(scope="module")
def compile_sm86(tmp_path_factory):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    def assemble(fn, pointers, constants, *, multiples=(), options, strict_spills=True):
        signature = {
            name: pointers.get(name, "constexpr" if name in constants else "i32")
            for name in fn.arg_names
        }
        attrs = {
            (fn.arg_names.index(name),): [["tt.divisibility", 16]]
            for name in (*pointers, *multiples)
        }
        compile_options = dict(options)
        if strict_spills:
            compile_options["ptx_options"] = "--warn-on-spills --warning-as-error"
        compiled = triton_compile(
            ASTSource(fn, signature, constexprs=constants, attrs=attrs),
            target=GPUTarget("cuda", 86, 32),
            options=compile_options,
        )
        assert compiled.metadata.shared <= 101376
        ptx = compiled.asm["ptx"]
        assert ".target sm_86" in ptx
        assert not re.search(r"\.local\b", ptx)
        assert compiled.asm["cubin"].startswith(b"\x7fELF")
        return ptx

    with pytest.MonkeyPatch.context() as env:
        env.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.mktemp("jetfire_sm86")))
        yield assemble


@pytest.mark.parametrize("scale_format", ["e8m0", "fp32"])
@pytest.mark.parametrize("layout", ["row_major", "column_major", "strided_debug"])
def test_sm86_quantizer_resources(compile_sm86, scale_format, layout):
    quantize, _ = jetfire_triton._triton_kernels()
    transposed = layout == "column_major"
    debug = layout == "strided_debug"
    tiles = jetfire_triton._QUANT_TILES_PER_CTA
    constants = dict(
        ROW_TILES=tiles if transposed else 1, COL_TILES=1 if transposed else tiles,
        IS_E8M0=scale_format == "e8m0", CHECK_FINITE=debug, K128=False,
    )
    if not debug:
        constants["STRIDE_M" if transposed else "STRIDE_K"] = 1
    compile_sm86(
        quantize,
        {"X": "*fp32" if debug else "*bf16", "Q": "*i8", "S": "*u8" if constants["IS_E8M0"] else "*fp32"},
        constants,
        multiples=("STRIDE_K", "M") if transposed else (("STRIDE_M", "K") if not debug else ()),
        options={"num_warps": jetfire_triton._QUANT_WARPS, "debug": debug},
    )


@pytest.mark.parametrize("scale_formats", [("e8m0", "e8m0"), ("fp32", "fp32"), ("fp32", "e8m0")])
@pytest.mark.parametrize("trans_a,trans_b", [(False, True), (False, False), (True, False), (True, True)])
def test_sm86_gemm_configs_fit_without_spills(compile_sm86, scale_formats, trans_a, trans_b):
    _, gemm = jetfire_triton._triton_kernels()
    left_e8m0, right_e8m0 = (fmt == "e8m0" for fmt in scale_formats)
    pointers = {
        "A": "*i8", "B": "*i8", "SA": "*u8" if left_e8m0 else "*fp32",
        "SB": "*u8" if right_e8m0 else "*fp32", "Y": "*bf16",
    }
    bias = {"HAS_BIAS": True} if trans_b else {"HAS_BIAS": False, "BIAS": None, "BIAS_STRIDE": 0}
    if trans_b:
        pointers["BIAS"] = "*bf16"
    strides = {
        ("AM" if trans_a else "AK"): 1,
        ("SAM" if trans_a else "SAK"): 1,
        ("BK" if trans_b else "BN"): 1,
        ("SBK" if trans_b else "SBN"): 1,
    }
    for config in gemm.configs:
        constants = dict(
            config.kwargs, **bias, **strides, TRANS_A=trans_a, TRANS_B=trans_b,
            LEFT_IS_E8M0=left_e8m0, RIGHT_IS_E8M0=right_e8m0,
        )
        ptx = compile_sm86(
            gemm.fn, pointers, constants, multiples=("N", "K") if not trans_a else (),
            options={"num_warps": config.num_warps, "num_stages": config.num_stages},
            strict_spills=False,
        )
        assert re.search(r"mma\.sync.*\.s8\.s8", ptx)


@requires_cuda
@pytest.mark.parametrize("scale_format", ["e8m0", "fp32"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["row_major", "column_major", "strided"])
def test_cuda_coarsened_quantizer_exact_tiles_and_padding(scale_format, dtype, layout):
    row_ids, col_ids = torch.arange(133)[:, None], torch.arange(165)[None, :]
    tensor = ((row_ids + col_ids).remainder(15).float() - 7) * 0.5
    tensor[:, ::32] = 127
    tensor *= torch.exp2((row_ids // 32 - col_ids // 32 - 6).float())
    tensor[:32, :32] = 0
    tensor[32:64, :32] *= 1e-8
    tensor[0, 32] *= -100
    tensor[64, :] = 0
    values = tensor.to(dtype)
    if layout == "column_major":
        inputs = values.T.contiguous().cuda().T
    elif layout == "strided":
        inputs = torch.empty((266, 330), dtype=dtype, device="cuda")[::2, ::2]
        inputs.copy_(values)
    else:
        inputs = values.cuda()
    actual = jetfire_triton.triton_quantize_block_int8_2d(inputs, scale_format=scale_format)
    reference = pack_reference_to_triton(quantize_block_int8_2d(values, scale_format=scale_format))
    assert torch.equal(actual.codes.cpu(), reference.codes)
    assert torch.equal(actual.scales.cpu().view(torch.uint8), reference.scales.view(torch.uint8))


def _edge_indices(length):
    if length <= 128:
        return torch.arange(length)
    return torch.cat((torch.arange(32), torch.arange(((length - 1) // 32) * 32, length)))


def _slice_matrix(matrix, rows, columns):
    return matrix.index_select(0, rows).index_select(1, columns)


def _linear_reference(activation, weight, bias, dy, indices, mode, scale_formats):
    """Sample complete output tiles while keeping each contraction axis intact."""
    rows, inner, columns = indices
    scale_format, grad_format = scale_formats
    x_rows, x_inner = activation.index_select(0, rows), activation.index_select(1, inner)
    w_rows, w_inner = weight.index_select(0, columns), weight.index_select(1, inner)
    dy_rows, dy_cols = dy.index_select(0, rows), dy.index_select(1, columns)

    def pack(matrix, fmt=scale_format):
        return quantize_block_int8_2d(matrix, scale_format=fmt)

    output = block_int8_matmul(pack(x_rows), pack(w_rows), transpose_right=True, dtype=torch.float64)
    output = (output + bias[columns]).to(activation.dtype)
    if mode == _INT8_BACKWARD:
        grad_pack = pack(dy_rows, grad_format)
        dx = block_int8_matmul(grad_pack, pack(w_inner), dtype=activation.dtype)
        dw = block_int8_matmul(pack(dy_cols, grad_format), pack(x_inner), transpose_left=True, dtype=weight.dtype)
    else:
        grad_pack = None
        dx = (dy_rows.float() @ w_inner.float()).to(activation.dtype)
        dw = (dy_cols.float().T @ x_inner.float()).to(weight.dtype)
    db = dy.sum(dim=0, dtype=torch.float32).to(bias.dtype)
    return (output, dx, dw, db), grad_pack


def _assert_relative_error(actual, expected):
    actual, expected = actual.cpu().float(), expected.float()
    error = (actual - expected).norm()
    assert error <= 0.006 * expected.norm(), f"relative L2 error: {error / expected.norm():.6g}"


@requires_cuda
@pytest.mark.parametrize("mkn", _SHAPES)
@pytest.mark.parametrize("mode", [_DENSE_BACKWARD, _INT8_BACKWARD])
@pytest.mark.parametrize("scale_formats", [("e8m0", "fp32"), ("fp32", "e8m0")])
def test_cuda_linear_and_gradients_match_reference(mkn, mode, scale_formats):
    rows, inner, columns = mkn
    rng = torch.Generator().manual_seed(83)
    activation = torch.randn(rows, inner, generator=rng, dtype=torch.bfloat16)
    weight = torch.randn(columns, inner, generator=rng, dtype=activation.dtype)
    bias = torch.randn(columns, generator=rng, dtype=activation.dtype)
    dy = torch.randn(columns, rows, generator=rng, dtype=activation.dtype).T
    activation[:32, :32] = 0
    activation[32, -1] *= 100
    dy.mul_(1e-8)
    weight[0, 0] *= 100
    scale_format, grad_format = scale_formats
    gpu_x, gpu_weight, gpu_bias = (tensor.cuda().requires_grad_() for tensor in (activation, weight, bias))
    gpu_dy = dy.T.contiguous().cuda().T
    output = jetfire_triton.jetfire_triton_linear(
        gpu_x, gpu_weight, gpu_bias, scale_format=scale_format, mode=mode, backward_scale_format=grad_format,
    )
    dx, dw, db = torch.autograd.grad(output, (gpu_x, gpu_weight, gpu_bias), gpu_dy)
    shapes = ((rows, columns), activation.shape, weight.shape, bias.shape)
    for actual, shape in zip((output, dx, dw, db), shapes, strict=True):
        assert actual.shape == shape and actual.dtype == activation.dtype
        assert torch.isfinite(actual).all() and torch.count_nonzero(actual)

    indices = tuple(_edge_indices(length) for length in mkn)
    refs, grad_pack = _linear_reference(activation, weight, bias, dy, indices, mode, scale_formats)
    gpu_rows, gpu_inner, gpu_cols = (index.cuda() for index in indices)
    slices = (_slice_matrix(output, gpu_rows, gpu_cols), _slice_matrix(dx, gpu_rows, gpu_inner),
              _slice_matrix(dw, gpu_cols, gpu_inner), db)
    for actual, expected in zip(slices, refs, strict=True):
        _assert_relative_error(actual, expected)
    torch.testing.assert_close(db, gpu_dy.sum(dim=0, dtype=torch.float32).to(gpu_bias.dtype), atol=0, rtol=0)

    if grad_pack is not None:
        packed_dy = jetfire_triton.triton_quantize_block_int8_2d(gpu_dy, scale_format=grad_format)
        ref_dy = pack_reference_to_triton(grad_pack)
        assert torch.equal(packed_dy.scales.index_select(0, gpu_rows[::32] // 32).cpu(), ref_dy.scales)
        actual = packed_dy.codes.index_select(0, gpu_rows).cpu()
        diff = (actual.short() - ref_dy.codes[:gpu_rows.numel()].short()).abs()
        assert diff.max() <= (0 if grad_format == "e8m0" else 1)
        assert diff.count_nonzero() <= diff.numel() // 1000
