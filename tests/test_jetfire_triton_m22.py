import os
import subprocess
import sys
from functools import partial

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from library.quantization import (
    JetfireReplaceSummary,
    JetfireTritonLinear,
    JetfireTritonLinearFunction,
    PackedBlockInt8Matrix,
    block_int8_matmul,
    dequantize_block_int8_2d,
    jetfire_linear,
    jetfire_triton_linear,
    pack_reference_to_triton,
    quantize_block_int8_2d,
    replace_linear_with_jetfire_triton,
    triton_block_int8_matmul,
    triton_quantize_block_int8_2d,
    unpack_triton_to_reference,
)
from library.quantization.jetfire_block_int8 import _decode_scales, _encode_scales


M21 = "forward_int8_backward_bf16"
M22 = "bidirectional_int8"
requires_cuda = pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available(),
    reason="CUDA required",
)


def test_runtime_exports_are_lazy():
    check = """
import sys
import library.quantization as quant
assert not {'torch', 'triton', 'library.quantization.jetfire_runtime'} & sys.modules.keys()
assert {'JetfireReplaceSummary', 'replace_linear_with_jetfire_triton'} <= set(quant.__all__)
assert callable(quant.replace_linear_with_jetfire_triton)
assert 'triton' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", check], check=True)


def test_e8m0_254_reference_inverse_is_subnormal():
    peak = torch.tensor([127 * 2.0**127], dtype=torch.float64)
    encoded = _encode_scales(peak, torch.uint8)
    assert encoded[0] == 254
    scale = _decode_scales(encoded)
    assert scale[0] == 2.0**127
    reciprocal = scale.reciprocal()
    assert reciprocal[0] == 2.0**-127 < torch.finfo(torch.float32).tiny
    assert reciprocal.view(torch.int32)[0] == 0x00400000
    max_finite = torch.tensor([torch.finfo(torch.float32).max])
    assert _encode_scales(max_finite, torch.uint8)[0] == 249


@pytest.mark.parametrize("options,key", [
    ({"mode": "forward_int8"}, "mode"),
    ({"backward_scale_format": "fp16"}, "backward_scale_format"),
    ({"backward_scale_format": None}, "backward_scale_format"),
])
def test_invalid_backward_options_fail_before_cuda(options, key):
    weight = torch.zeros(32, 32)
    for call in (
        lambda: jetfire_triton_linear(weight, weight, **options),
        lambda: JetfireTritonLinear(weight, **options),
        lambda: replace_linear_with_jetfire_triton(nn.Sequential(), **options),
    ):
        with pytest.raises(ValueError, match=key):
            call()


def test_replace_frozen_linears_and_attach_lora_on_cpu():
    from networks.lora_modules.lora import LoRAModule

    base = nn.Linear(67, 64, dtype=torch.bfloat16).requires_grad_(False).eval()
    models = nn.ModuleDict({
        "keep": base,
        "skip_by_name": nn.Linear(64, 64).requires_grad_(False),
        "small": nn.Linear(16, 64).requires_grad_(False),
        "trainable": nn.Linear(64, 64),
        "bias_trainable": nn.Linear(64, 64),
        "existing_adapter": nn.Linear(64, 64).requires_grad_(False),
    })
    models["bias_trainable"].weight.requires_grad_(False)
    existing = LoRAModule("existing", models["existing_adapter"], lora_dim=16, alpha=16)
    existing.apply_to()
    root = nn.ModuleDict({"stack": models, "outside": nn.Linear(64, 64).requires_grad_(False)})
    summary = replace_linear_with_jetfire_triton(
        root, include_patterns="stack.*", exclude_patterns=["skip_by_name"],
    )
    candidate = models["keep"]
    assert isinstance(candidate, JetfireTritonLinear)
    assert summary == JetfireReplaceSummary(1, 6, base.weight.nbytes, 64 * 96 + 6)
    assert summary.saved_weight_bytes == base.weight.nbytes - 64 * 96 - 6
    assert all(isinstance(layer, nn.Linear) for name, layer in models.items() if name != "keep")
    assert root["outside"].weight.requires_grad is False
    assert models["existing_adapter"].forward == existing.forward
    assert candidate.mode == M22 and candidate.backward_scale_format == "fp32"
    assert candidate.compute_dtype == torch.bfloat16 and not candidate.training
    assert list(candidate.parameters()) == [] and candidate.weight_bf16_for_backward is None
    reference = quantize_block_int8_2d(base.weight, scale_format="e8m0")
    packed = unpack_triton_to_reference(candidate.packed_weight)
    assert torch.equal(packed.codes, reference.codes) and torch.equal(packed.scales, reference.scales)
    torch.testing.assert_close(candidate.bias, base.bias)

    lora = LoRAModule("manual", candidate, lora_dim=16, alpha=16)
    lora.apply_to()
    assert lora.org_forward.__self__ is candidate
    assert lora.org_module_ref[0] is candidate
    dense = dequantize_block_int8_2d(packed, dtype=torch.bfloat16)
    lora.org_forward = partial(F.linear, weight=dense, bias=candidate.bias)
    x = torch.randn(5, 67, dtype=torch.bfloat16)
    output = candidate(x)
    torch.testing.assert_close(output, F.linear(x, dense, candidate.bias))
    output.float().square().mean().backward()
    assert lora.lora_up.weight.grad.norm() > 0


def test_probe_args(tmp_path):
    from scripts.quantization.bench_jetfire_triton_m22 import BENCHMARKS, DEFAULT_RUN_DIR, DEFAULT_SOURCE, parse_args

    defaults = parse_args([])
    assert defaults.benchmarks == tuple(BENCHMARKS)
    assert defaults.run_dir == DEFAULT_RUN_DIR and defaults.source == DEFAULT_SOURCE
    assert defaults.full_bf16_swap == 20
    for name in BENCHMARKS:
        assert parse_args(["--benchmarks", name]).benchmarks == (name,)
    args = parse_args(["--benchmarks", "op, edge,krea2_sub", "--run-dir", str(tmp_path), "--full-bf16-swap", "0"])
    assert args.benchmarks == ("op", "edge", "krea2_sub")
    assert args.run_dir == tmp_path and args.full_bf16_swap == 0
    for options in (
        ["--benchmarks", "all,op"], ["--benchmarks", "op,other"], ["--benchmarks", "op,"],
        ["--device", "cpu"], ["--iters", "0"], ["--full-bf16-swap", "-1"],
    ):
        with pytest.raises(SystemExit, match="2"):
            parse_args(options)


def test_replacement_preserves_shared_linears_and_counts_storage_once():
    shared = nn.Linear(32, 32).requires_grad_(False)
    root = nn.ModuleDict({"first": shared, "second": shared})
    skipped = replace_linear_with_jetfire_triton(root, exclude_patterns="second")
    assert skipped == JetfireReplaceSummary(0, 1, 0, 0)
    assert root["first"] is root["second"] is shared
    converted = replace_linear_with_jetfire_triton(root, scale_format="fp32")
    assert converted == JetfireReplaceSummary(1, 0, shared.weight.nbytes, 32 * 32 + 4)
    assert isinstance(root["first"], JetfireTritonLinear) and root["first"] is root["second"]


def test_report_keeps_numerical_failures_as_valid_json():
    import io
    import json

    from scripts.quantization.bench_jetfire_triton_m22 import _write_report

    stream = io.StringIO('{"prior": "longer report that should not survive the second write"}')
    _write_report(stream, {"loss": [float("nan"), float("inf"), 0.2], "invariants_passed": False})
    assert json.loads(stream.getvalue()) == {"loss": [None, None, 0.2], "invariants_passed": False}


def test_krea_full_selects_exact_cache_and_sub_crops(tmp_path):
    import numpy as np
    from safetensors.torch import save_file

    from scripts.quantization._jetfire_m22_krea import _cached_inputs

    text = {"hiddens": torch.zeros(3, 12, 2560, dtype=torch.bfloat16), "mask": torch.ones(3, dtype=torch.bool)}
    np.savez(tmp_path / "a_0896x1200_anima.npz", latents_62x62=np.ones((16, 62, 62), dtype=np.float32))
    np.savez(tmp_path / "b_0896x1200_anima.npz", latents_150x112=np.ones((16, 150, 112), dtype=np.float32))
    save_file(text, str(tmp_path / "a_krea2_te.safetensors"))
    save_file(text, str(tmp_path / "b_krea2_te.safetensors"))
    for full, expected in ((False, (64, 64, 1024)), (True, (150, 112, 4200))):
        (x, (hidden, mask), target), source = _cached_inputs(tmp_path, torch.Generator().manual_seed(10), full=full)
        assert x.shape == target.shape == (1, 16, 1, *expected[:2])
        assert hidden.shape == (1, 3, 12, 2560) and mask.shape == (1, 3)
        assert source["image_tokens"] == expected[2] and source["latent"].endswith("b_0896x1200_anima.npz")


@requires_cuda
def test_cuda_default_quantizer_needs_no_debug():
    activation = torch.arange(37 * 65, dtype=torch.float32, device="cuda").reshape(37, 65) / 2048
    default = triton_quantize_block_int8_2d(activation)
    strict = triton_quantize_block_int8_2d(activation, check_finite=True)
    assert torch.equal(default.codes, strict.codes)
    assert torch.equal(default.scales, strict.scales)


@requires_cuda
@pytest.mark.parametrize("nonfinite", ("nan", "inf"))
def test_cuda_finite_assert_isolated(nonfinite):
    check = """
import sys
import torch
from library.quantization import triton_quantize_block_int8_2d
activation = torch.tensor([[float(sys.argv[1])]], device="cuda")
triton_quantize_block_int8_2d(activation, check_finite=True)
torch.cuda.synchronize()
"""
    result = subprocess.run(
        [sys.executable, "-c", check, nonfinite],
        env={**os.environ, "CUDA_LAUNCH_BLOCKING": "1"},
        capture_output=True, text=True, timeout=90, check=False,
    )
    assert result.returncode != 0 and (
        "device-side assert" in result.stderr or "Jetfire input must be finite" in result.stderr
    ), result.stderr


@requires_cuda
def test_cuda_e8m0_254_scale_roundtrip_and_rescale():
    from scripts.quantization._jetfire_m22_helpers import probe_e8m0_reciprocal

    values = probe_e8m0_reciprocal(torch.device("cuda"))
    expected = torch.tensor([2.0**127, 2.0**-127, 1.0], device="cuda")
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    assert values.view(torch.int32)[1] == 0x00400000
    codes = torch.zeros(32, 32, dtype=torch.int8, device="cuda")
    codes[0, 0] = 1
    high = PackedBlockInt8Matrix((1, 1), codes, torch.full((1, 1), 254, device="cuda", dtype=torch.uint8), "e8m0")
    low = PackedBlockInt8Matrix((1, 1), codes, expected[1].reshape(1, 1), "fp32")
    torch.testing.assert_close(triton_block_int8_matmul(high, low), expected[2].reshape(1, 1), atol=0, rtol=0)


def _packed_cuda(reference):
    packed = pack_reference_to_triton(reference)
    return PackedBlockInt8Matrix(packed.shape, packed.codes.cuda(), packed.scales.cuda(), packed.scale_format)


@requires_cuda
@pytest.mark.parametrize("mkn", [(37, 65, 99), (64, 96, 128)])
@pytest.mark.parametrize("transpose_left,transpose_right", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("formats", [("e8m0", "fp32"), ("fp32", "e8m0")])
def test_cuda_gemm_mixed_scale_and_transposes(mkn, transpose_left, transpose_right, formats):
    rows, inner, cols = mkn
    rng = torch.Generator().manual_seed(29)
    left = torch.randn(rows, inner, generator=rng) * (1 + torch.arange(rows) // 32)[:, None]
    right = torch.randn(inner, cols, generator=rng) * (1 + torch.arange(cols) // 32)[None, :]
    left = quantize_block_int8_2d(left.T if transpose_left else left.unsqueeze(0), scale_format=formats[0])
    right = quantize_block_int8_2d(right.T if transpose_right else right, scale_format=formats[1])
    flags = {"transpose_left": transpose_left, "transpose_right": transpose_right}
    bias = torch.randn(cols, generator=rng)
    result = triton_block_int8_matmul(_packed_cuda(left), _packed_cuda(right), bias=bias.cuda(), **flags)
    expected = block_int8_matmul(left, right, **flags) + bias
    torch.testing.assert_close(result.cpu(), expected, rtol=3e-5, atol=3e-5)


def _linear_grads(linear, x, weight, bias, dy):
    inputs = tuple(tensor.detach().requires_grad_() for tensor in (x, weight, bias))
    result = linear(*inputs)
    grads = torch.autograd.grad(result, inputs, dy)
    return tuple(tensor.detach() for tensor in (result, *grads))


@requires_cuda
@pytest.mark.parametrize("backward_format", ["fp32", "e8m0"])
@pytest.mark.parametrize("case", ["dy_1e-9", "dy_1e-7", "outlier_100x"])
def test_cuda_bidir_vjp_against_reference_and_bf16(case, backward_format):
    rng = torch.Generator().manual_seed(55)
    x = torch.randn(2, 19, 65, generator=rng, dtype=torch.bfloat16)
    weight = torch.randn(47, 65, generator=rng, dtype=x.dtype) / 8
    bias = torch.randn(47, generator=rng, dtype=x.dtype) / 8
    dy = torch.randn(2, 19, 47, generator=rng, dtype=x.dtype)
    if case == "outlier_100x":
        x[0, 0, 0] = x.abs().amax() * 100
    else:
        dy = (dy.float() * (float(case.removeprefix("dy_")) / dy.float().abs().amax())).bfloat16()
    options = dict(mode=M22, scale_format="e8m0", backward_scale_format=backward_format)
    reference = _linear_grads(partial(jetfire_linear, **options), x, weight, bias, dy)
    gpu = tuple(tensor.cuda() for tensor in (x, weight, bias, dy))
    dense = _linear_grads(F.linear, *gpu)
    actual = _linear_grads(partial(jetfire_triton_linear, **options), *gpu)
    bf16_limit = 0.12 if case == "outlier_100x" else 0.07
    actual_dims = tuple(tensor.float() for tensor in actual)
    relative_limits = []
    for values, tolerance in ((tuple(tensor.cuda() for tensor in reference), 0.006), (dense, bf16_limit)):
        expected_dims = tuple(tensor.float() for tensor in values)
        errors = torch.stack(tuple((a - b).norm() / b.norm() for a, b in zip(actual_dims, expected_dims, strict=True)))
        relative_limits.append(errors.max() / tolerance)
    assert torch.stack(relative_limits).max() < 1
    assert torch.stack(tuple(tensor.isfinite().all() & tensor.ne(0).any() for tensor in actual[1:])).all()
    torch.testing.assert_close(actual[-1], gpu[-1].flatten(0, 1).sum(0, dtype=torch.float32).bfloat16())


@requires_cuda
def test_cuda_legacy_autograd_apply_accepts_six_arguments():
    x = torch.ones(2, 32, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    weight = torch.ones(32, 32, dtype=x.dtype, device=x.device)
    output = JetfireTritonLinearFunction.apply(x, weight, None, "e8m0", None, None)
    (dx,) = torch.autograd.grad(output, x, torch.ones_like(output))
    torch.testing.assert_close(dx, torch.full_like(x, 32), rtol=0, atol=0)


def _saved_layout(layer, x):
    saved = []

    def pack(tensor):
        saved.append((tensor.shape, tensor.dtype, tensor.nbytes))
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        result = layer(x)
    result.backward(torch.randn_like(result))
    return saved


@requires_cuda
def test_cuda_bidir_saves_packed_x_only_for_weight_grad():
    x = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(96, 128, device="cuda", dtype=x.dtype)
    dense = JetfireTritonLinear(weight, trainable=True, mode=M21)
    bidir = JetfireTritonLinear(weight, trainable=True, mode=M22)
    frozen = JetfireTritonLinear(weight, mode=M22)
    previous, actual, no_dw = (_saved_layout(layer, x) for layer in (dense, bidir, frozen))
    assert (x.shape, x.dtype, x.nbytes) in previous
    assert not any(dtype in (torch.bfloat16, torch.float16) for _, dtype, _ in actual)
    saved_x = {(128, 128), (4, 4)}
    saved_bytes = sum(size for shape, _, size in actual if shape in saved_x)
    assert saved_bytes == 128 * 128 + 4 * 4
    assert 0.47 <= 1 - saved_bytes / x.nbytes <= 0.51
    assert no_dw == [(torch.Size((96, 128)), torch.int8, 96 * 128), (torch.Size((3, 4)), torch.uint8, 12)]
    assert frozen.weight_bf16_for_backward is None


@requires_cuda
def test_cuda_bidir_frozen_lora_five_steps(monkeypatch):
    from copy import deepcopy

    from library.quantization import jetfire_triton
    from networks.lora_modules.lora import LoRAModule

    def forbid_dequantize(*_):
        raise AssertionError("M2.2 must not dequantize a frozen weight")

    monkeypatch.setattr(jetfire_triton, "_dequantize_weight", forbid_dequantize)
    torch.random.default_generator.manual_seed(19)
    dense = nn.Sequential(nn.Linear(64, 96), nn.Linear(96, 64)).bfloat16().requires_grad_(False).cuda()
    packed = deepcopy(dense)
    assert replace_linear_with_jetfire_triton(packed).converted == 2
    adapters = [LoRAModule(name, model[0], lora_dim=16, alpha=16)
                for name, model in (("dense", dense), ("packed", packed))]
    for adapter in adapters:
        adapter.apply_to()
        adapter.cuda()
    adapters[1].load_state_dict(adapters[0].state_dict())
    optimizers = [torch.optim.AdamW(adapter.parameters(), lr=0.01) for adapter in adapters]
    buffers = dict(packed.named_buffers())
    snapshots = {name: tensor.view(torch.uint8).clone() for name, tensor in buffers.items()}
    rng = torch.Generator().manual_seed(20)
    x = torch.randn(64, 64, generator=rng, dtype=torch.bfloat16).cuda()
    target = torch.randn(64, 64, generator=rng).cuda()
    cosine, losses = [], []
    for _ in range(5):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        ref_loss, loss = (F.mse_loss(model(x).float(), target) for model in (dense, packed))
        ref_loss.backward()
        loss.backward()
        first, candidate = (adapter.lora_up.weight.grad.flatten() for adapter in adapters)
        cosine.append(F.cosine_similarity(first, candidate, dim=0))
        losses.append(loss.detach())
        for optimizer in optimizers:
            optimizer.step()
    assert torch.stack(cosine).min() > 0.98
    assert torch.isfinite(torch.stack(losses)).all() and losses[-1] < losses[0]
    assert adapters[1].lora_up.weight.count_nonzero() > 0
    assert list(packed.parameters()) == []
    assert all(tensor.grad is None for tensor in buffers.values())
    assert torch.stack([tensor.view(torch.uint8).eq(snapshots[name]).all() for name, tensor in buffers.items()]).all()
