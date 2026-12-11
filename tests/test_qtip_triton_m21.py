from __future__ import annotations

import copy
import os
import subprocess
import sys
from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from library.quantization import (
    QtipConfig,
    QtipReferenceLinear,
    QtipTritonLinear,
    apply_qtip_aqlora_to_model,
    plan_qtip_aqlora_layers,
    qtip_triton_linear,
)
from library.quantization._qtip_bitshift import pack_kbit_codes, states_from_packed
from library.quantization.hybrid_codecs import _normalized_hadamard
from library.quantization.qtip_trellis import (
    QtipTrellisTensor,
    _hadamard_signs,
    decode_qtip_states,
    dequantize_qtip_trellis,
    estimate_qtip_bytes,
    quantize_qtip_trellis,
)
from library.quantization.qtip_triton import _apply_hadamard64, _hadamard64_matrix
from scripts.quantization.bench_qtip_triton_m21 import parse_args


requires_cuda = pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available(), reason="CUDA required",
)


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _random_payload(config, shape, *, device="cpu"):
    generator = torch.Generator().manual_seed(31)
    sizes = estimate_qtip_bytes(shape, config)
    num_codes = sizes["code_bytes"] * 8 // config.bits
    codes = pack_kbit_codes(torch.randint(0, 1 << config.bits, (num_codes,), generator=generator), config.bits)
    scales = torch.rand(sizes["scale_bytes"] // 4, generator=generator)
    scales[0] = 0
    return QtipTrellisTensor(shape, codes.to(device), scales.to(device), config)


def test_package_import_does_not_require_heavy_dependencies(repo_root):
    subprocess.run(
        [
            sys.executable, "-S", "-c",
            """
import sys
import library.quantization as quantization
assert {'QtipTritonLinear', 'qtip_triton_linear', 'QtipAqloraSummary',
        'plan_qtip_aqlora_layers', 'apply_qtip_aqlora_to_model'} <= set(quantization.__all__)
assert not {'torch', 'triton', 'bitsandbytes', 'safetensors'} & sys.modules.keys()
""",
        ],
        cwd=repo_root, check=True, timeout=15,
    )


@pytest.mark.parametrize("changes", [
    {"V": 2}, {"decoder_mode": "3inst"}, {"two_sided": True}, {"hadamard_block_size": 32},
])
def test_unsupported_triton_options(changes):
    valid = _random_payload(QtipConfig(), (4, 7))
    with pytest.raises(ValueError, match="one-sided 1mad"):
        QtipTritonLinear(replace(valid, config=replace(valid.config, **changes)))
    with pytest.raises(ValueError, match="one-sided 1mad"):
        QtipTritonLinear.from_linear(nn.Linear(7, 4), replace(valid.config, **changes))


@pytest.mark.parametrize("changes", [{"bits": 1}, {"bits": 3, "L": 2}, {"L": 13}, {"seq_len": 0}])
def test_invalid_trellis_parameters(changes):
    with pytest.raises(ValueError):
        QtipConfig(**changes)


def test_payload_shape_dtype_and_bias_validation():
    packed = _random_payload(QtipConfig(bits=3), (5, 130))
    with pytest.raises(ValueError, match="packed_codes"):
        QtipTritonLinear(replace(packed, packed_codes=packed.packed_codes[:-1]))
    with pytest.raises(ValueError, match="FP32 scales"):
        QtipTritonLinear(replace(packed, scales=packed.scales.bfloat16()))
    with pytest.raises(ValueError, match="bias"):
        QtipTritonLinear(packed, torch.zeros(1, 5))
    with pytest.raises(ValueError, match="in_features"):
        qtip_triton_linear(torch.empty(1, 128), packed)
    with pytest.raises(ValueError, match="requires CUDA"):
        qtip_triton_linear(torch.empty(1, 130), packed)


def test_reference_compatible_state_dict_and_scale_bits():
    original = nn.Linear(43, 21, dtype=torch.float32)
    layer = QtipTritonLinear.from_linear(original, QtipConfig(bits=3, L=5))
    reference = QtipReferenceLinear(layer.qweight, layer.bias)
    before = layer.scales.view(torch.int32).clone()
    layer.load_state_dict(reference.state_dict())
    layer.to(dtype=torch.bfloat16)
    assert layer.compute_dtype == torch.bfloat16 and layer.bias.dtype == torch.bfloat16
    assert torch.equal(before, layer.scales.view(torch.int32))
    assert not tuple(layer.parameters())
    assert set(dict(layer.named_buffers())) == {"bias", "scales", "packed_codes"}


def test_sylvester_matches_butterfly_with_signed_padding_and_inverse_crop():
    generator = torch.Generator().manual_seed(10)
    config = QtipConfig(seed=42)
    inputs = torch.randn((130, 37), generator=generator).T
    matrix = _hadamard64_matrix()
    identity = torch.eye(64)
    torch.testing.assert_close(matrix @ matrix, identity, atol=0, rtol=0)
    torch.testing.assert_close(matrix, _normalized_hadamard(identity), atol=0, rtol=0)
    padded = F.pad(inputs, (0, 62)).reshape(-1, 64)
    expected = _normalized_hadamard(padded * _hadamard_signs(config, inputs.device)).reshape(37, 192)
    rotated = _apply_hadamard64(inputs, config, 192, torch.float32)
    torch.testing.assert_close(rotated, expected, atol=1e-5, rtol=0)
    restored = _apply_hadamard64(rotated, config, 130, torch.float32, inverse=True)
    torch.testing.assert_close(restored, inputs, atol=1e-5, rtol=0)


@pytest.mark.parametrize("bits", (2, 3, 4))
def test_padded_forward_and_input_vjp_algebra(bits):
    config = QtipConfig(bits=bits, L=10, seq_len=77, seed=5)
    packed = _random_payload(config, (99, 130))
    states = states_from_packed(packed.packed_codes, bits, config.L, config.seq_len, 0, 99 * 192)
    scaled_codes = (
        decode_qtip_states(states, config).reshape(-1, 64) * packed.scales[:, None]
    ).reshape(99, 192)
    generator = torch.Generator().manual_seed(21)
    inputs = torch.randn((37, 130), generator=generator)
    upstream = torch.randn((37, 99), generator=generator)
    weight = dequantize_qtip_trellis(packed)
    forward = _apply_hadamard64(inputs, config, 192, torch.float32) @ scaled_codes.T
    dx = _apply_hadamard64(upstream @ scaled_codes, config, 130, torch.float32, inverse=True)
    torch.testing.assert_close(forward, inputs @ weight.T, atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(dx, upstream @ weight, atol=3e-5, rtol=1e-5)


def _toy_partition():
    generator = torch.Generator().manual_seed(31)
    shared = torch.randn((16, 64), generator=generator, dtype=torch.bfloat16)
    model = nn.Module()
    model.blocks = nn.ModuleList()
    for _ in range(5):
        block = nn.Module()
        block.attn = nn.Module()
        block.attn.wq = nn.Linear(64, 16, bias=False, dtype=torch.bfloat16)
        block.mlp = nn.Module()
        block.mlp.up = nn.Linear(64, 16, bias=True, dtype=torch.bfloat16)
        block.attn.wq.weight = nn.Parameter(shared.clone(), requires_grad=False)
        block.mlp.up.weight = nn.Parameter(shared.clone(), requires_grad=False)
        model.blocks.append(block)
    model.blocks[0].tiny = nn.Linear(2, 3, dtype=torch.bfloat16)
    model.head = nn.Linear(64, 16, dtype=torch.bfloat16)
    return model.requires_grad_(False)


def test_alpha2_partition_reuses_attention_ranking_and_excludes_small_layers():
    model = _toy_partition()
    plan = plan_qtip_aqlora_layers(model, min_weight_elements=64)
    assert (plan.family, plan.scope, plan.alpha_attn, plan.keep_bf16_ratio) == ("krea2_raw", "main-blocks", 2.0, 0.103)
    assert plan.budget_mode == "param_ratio"
    assert plan.kept_bf16_modules == ("blocks.0.attn.wq", "blocks.0.tiny", "head")
    assert set(plan.candidate_modules) - set(plan.kept_bf16_modules) == set(plan.quantized_modules)
    attention, mlp = plan.layer_scores[0], plan.layer_scores[-1]
    assert attention.is_attention and not mlp.is_attention
    assert attention.raw_score == mlp.raw_score
    assert attention.weighted_score == 2 * mlp.weighted_score


def _mount_one(model, cache_dir, *, config=None, device="cpu"):
    return apply_qtip_aqlora_to_model(
        model, kept_bf16_modules=("head",), quantized_modules=("blocks.0.mlp.up",),
        cache_dir=cache_dir, qtip_config=config, quant_device="cpu", target_device=device,
    )


def test_cache_roundtrip_keeps_native_bf16_and_skips_viterbi(tmp_path, monkeypatch):
    from library.quantization import qtip_aqlora

    model = _toy_partition()
    old_weight = model.blocks[0].mlp.up.weight
    old_head = model.head
    duplicate = copy.deepcopy(model)
    summary = _mount_one(model, tmp_path)
    packed = model.blocks[0].mlp.up
    assert model.head is old_head and model.head.weight.dtype == torch.bfloat16
    assert summary.original_bytes == old_weight.nbytes
    assert summary.packed_bytes == packed.packed_codes.nbytes + packed.scales.nbytes
    assert len(list(tmp_path.glob("*.safetensors"))) == 1

    def unexpected_encode(*args, **kwargs):
        pytest.fail("Re-encoded a cache hit")

    monkeypatch.setattr(qtip_aqlora, "quantize_qtip_trellis", unexpected_encode)
    assert _mount_one(duplicate, tmp_path) == summary
    restored = duplicate.blocks[0].mlp.up
    assert torch.equal(restored.packed_codes, packed.packed_codes)
    assert torch.equal(restored.scales.view(torch.int32), packed.scales.view(torch.int32))


def test_cache_key_changes_with_config_and_source_bytes(tmp_path):
    model = _toy_partition()
    first, second, updated = copy.deepcopy(model), copy.deepcopy(model), copy.deepcopy(model)
    updated.blocks[0].mlp.up.weight.mul_(2)
    _mount_one(first, tmp_path, config=QtipConfig(bits=3))
    _mount_one(second, tmp_path, config=QtipConfig(bits=4))
    _mount_one(updated, tmp_path, config=QtipConfig(bits=3))
    assert len(list(tmp_path.glob("*.safetensors"))) == 3
    assert torch.equal(updated.blocks[0].mlp.up.scales, 2 * first.blocks[0].mlp.up.scales)


def test_mount_rejects_unfrozen_or_overlapping_targets(tmp_path):
    model = _toy_partition()
    model.blocks[0].mlp.up.weight.requires_grad_()
    with pytest.raises(ValueError, match="frozen"):
        _mount_one(model, tmp_path)
    with pytest.raises(ValueError, match="disjoint"):
        apply_qtip_aqlora_to_model(model, kept_bf16_modules=("head",), quantized_modules=("head",))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("selection", ("all", "op", "krea2_sub", "krea2_full"))
def test_probe_cli_parses_without_cuda(selection, tmp_path):
    cache, run = tmp_path / "cache", tmp_path / "run"
    args = parse_args(["--benchmarks", selection, "--cache-dir", str(cache), "--run-dir", str(run)])
    assert (args.benchmarks, args.cache_dir, args.run_dir) == (selection, cache, run)
    assert args.device == torch.device("cuda:0")
    assert not run.exists() and not cache.exists()


@pytest.mark.parametrize("arguments", [("--benchmarks", "edge"), ("--device", "cpu"), ("--iters", "0")])
def test_probe_cli_rejects_invalid_options(arguments, tmp_path):
    with pytest.raises(SystemExit, match="2"):
        parse_args(["--run-dir", str(tmp_path), *arguments])


@requires_cuda
@pytest.mark.parametrize(("bits", "state_bits", "seq_len"), [
    (2, 8, 1), (2, 10, 65), (3, 8, 7), (3, 10, 257), (4, 8, 128), (4, 10, 77),
])
def test_cuda_forward_dx_and_bias_match_padded_reference(bits, state_bits, seq_len, monkeypatch):
    from library.quantization import qtip_linear, qtip_trellis

    config = QtipConfig(bits=bits, L=state_bits, seq_len=seq_len, seed=7)
    packed = _random_payload(config, (99, 130), device="cuda")
    generator = torch.Generator().manual_seed(60)
    inputs = torch.randn((130, 37), generator=generator).to("cuda").T.requires_grad_()
    bias = torch.randn(198, generator=generator).to("cuda")[::2].requires_grad_()
    upstream = torch.randn((37, 99), generator=generator).to("cuda")
    weight = dequantize_qtip_trellis(packed)
    reference = QtipReferenceLinear(packed, bias)

    def no_dense_decode(*args, **kwargs):
        pytest.fail("Runtime called a dense weight decoder")

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        expected = reference(inputs)
        (dx_expected,) = torch.autograd.grad(expected, inputs, upstream)
        torch.testing.assert_close(expected, F.linear(inputs, weight, bias))

        for module in (qtip_linear, qtip_trellis):
            monkeypatch.setattr(module, "dequantize_qtip_trellis", no_dense_decode)
            monkeypatch.setattr(module, "_rotate_blocks", no_dense_decode, raising=False)
        saved = []

        def save_tensor(tensor):
            saved.append(tensor.data_ptr())
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(save_tensor, lambda tensor: tensor):
            actual = qtip_triton_linear(inputs, packed, bias)
            dx, db = torch.autograd.grad(actual, (inputs, bias), upstream)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    assert saved == [packed.packed_codes.data_ptr(), packed.scales.data_ptr()]
    torch.testing.assert_close(actual, expected, atol=7e-5, rtol=2e-5)
    torch.testing.assert_close(dx, dx_expected, atol=7e-5, rtol=2e-5)
    torch.testing.assert_close(db, upstream.sum(0))


@requires_cuda
@pytest.mark.parametrize(("dtype", "rel_l2_limit"), [(torch.bfloat16, 0.006), (torch.float16, 0.001)])
def test_cuda_low_precision_and_batched_input(dtype, rel_l2_limit):
    config = QtipConfig(bits=3, L=8, seq_len=93)
    packed = _random_payload(config, (33, 70), device="cuda")
    inputs = torch.randn(2, 9, 70, dtype=dtype, device="cuda", requires_grad=True)
    upstream = torch.randn(2, 9, 33, dtype=dtype, device="cuda")
    reference = QtipReferenceLinear(packed)(inputs)
    actual = QtipTritonLinear(packed)(inputs)
    (dx_ref,) = torch.autograd.grad(reference, inputs, upstream)
    (dx,) = torch.autograd.grad(actual, inputs, upstream)
    for value, expected in ((actual, reference), (dx, dx_ref)):
        assert value.dtype == dtype and value.shape == expected.shape
        assert (value.float() - expected.float()).norm() <= rel_l2_limit * expected.float().norm()
    with torch.autocast("cuda", dtype=dtype):
        autocast = qtip_triton_linear(inputs.float(), packed)
    assert torch.equal(autocast, actual)


@requires_cuda
def test_cuda_five_lora_steps_keep_base_bytes_unchanged():
    from networks.lora_modules.lora import LoRAModule

    packed = _random_payload(QtipConfig(bits=4, L=8), (32, 70), device="cuda")
    layer = QtipTritonLinear(packed, torch.zeros(32, device="cuda")).to(dtype=torch.bfloat16)
    snapshots = [value.view(torch.uint8).clone() for value in layer.buffers()]
    adapter = LoRAModule("qtip_lora", layer, lora_dim=4, alpha=4)
    adapter.apply_to()
    adapter.to("cuda")
    params = tuple(adapter.parameters())
    before = [param.detach().clone() for param in params]
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    inputs = torch.randn(8, 70, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    target = torch.randn(8, 32, device="cuda")
    finite = []
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(layer(inputs).float(), target)
        loss.backward()
        optimizer.step()
        finite.append(loss.isfinite() & inputs.grad.isfinite().all())
    assert torch.stack(finite).all()
    assert all(param.grad is not None for param in params)
    assert all(not torch.equal(param, initial) for param, initial in zip(params, before, strict=True))
    assert all(
        value.grad is None and torch.equal(value.view(torch.uint8), original)
        for value, original in zip(layer.buffers(), snapshots, strict=True)
    )


@requires_cuda
def test_cuda_mount_reloads_cache_and_matches_reference(tmp_path, monkeypatch):
    from library.quantization import qtip_aqlora

    model = _toy_partition()
    repeated = copy.deepcopy(model)
    config = QtipConfig(bits=3, L=8, seq_len=69)
    source = model.blocks[0].mlp.up
    packed = quantize_qtip_trellis(source.weight, config)
    reference = QtipReferenceLinear(packed, source.bias).to("cuda")
    _mount_one(model, tmp_path, config=config, device="cuda")

    def unexpected_encode(*args, **kwargs):
        pytest.fail("Re-encoded a cache hit")

    monkeypatch.setattr(qtip_aqlora, "quantize_qtip_trellis", unexpected_encode)
    _mount_one(repeated, tmp_path, config=config, device="cuda")
    inputs = torch.randn(7, 64, device="cuda")
    actual = model.blocks[0].mlp.up(inputs)
    torch.testing.assert_close(actual, reference(inputs), atol=7e-5, rtol=2e-5)
    torch.testing.assert_close(actual, repeated.blocks[0].mlp.up(inputs), atol=0, rtol=0)
