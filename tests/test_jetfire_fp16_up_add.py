"""Standalone SM75 LoRA up-add. Only the hardware tests require a GPU."""

import re
import subprocess
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from library.quantization import _jetfire_cuda_ops as ops
from library.quantization import jetfire_fused_wiring as wiring
from library.quantization import jetfire_triton as jt
from library.quantization.jetfire_adaptive_policy import DeviceProfile
from networks.lora_modules.lora import LoRAModule
from scripts.quantization import audit_sm75_cubin as audit
from scripts.quantization import run_jetfire_accept as runner

_NAME = "jf_lora_up_add_fp16"
_MMA = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
_SM75 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 5)


def test_fp16_up_add_source_contract():
    source = ops._KERNEL_CU.read_text(encoding="utf-8")
    prefix, kernel = source.split(f'extern "C" __global__ void {_NAME}(', 1)
    assert "__CUDA_ARCH__ == 750" in prefix.rsplit("#if ", 1)[1]
    kernel = kernel.split("\n}", 1)[0]
    row = kernel.index("row_tile = blockIdx.z * gridDim.y + blockIdx.y")
    guard = kernel.index("if (row_tile >= (M + BM - 1) / BM) return")
    assert row < guard < kernel.index("bm = row_tile * BM") < kernel.index("__syncthreads()")
    assert "jf_sm75_lora::load_panel(sH, H, bm, M, R, k)" in kernel
    assert "jf_sm75_lora::load_panel(sW, W, bn, N, R, k)" in kernel
    assert "float acc[2][4][4]" in kernel and "jf_mma_f16_m16n8k8(" in kernel
    assert "bf16" not in kernel and _MMA in ops._ARCH_TRAITS.read_text(encoding="utf-8")
    assert "jf_float_to_fp16(jf_fp16_to_float(BASE[idx]) + delta[0])" in kernel
    assert "col + 1 < N" in kernel and "int64_t(row) * N + col" in kernel

    host = " ".join(ops._HOST_CPP.read_text(encoding="utf-8").split())
    sm75_load = host.split("if (ds.is_sm75) { for (size_t i", 1)[1].split("if (cubin_path)", 1)[0]
    assert "auto& up_add = ds.fns[FN_LORA_UP_ADD_FP16]" in sm75_load
    assert f'cuModuleGetFunction(&up_add, ds.mod, "{_NAME}")' in sm75_load
    assert "checked_fn(ds, FN_LORA_UP_ADD_FP16), grid.x, grid.y, grid.z, 128, 1, 1, 0" in host
    assert 'm.impl("_lora_up_add_any", &cuda_lora_up_add_any)' in host
    op = host.split("torch::Tensor cuda_lora_up_add_any(", 1)[1].split("return jf_lora_up_add_internal", 1)[0]
    assert "base.scalar_type() == torch::kBFloat16 || base.scalar_type() == torch::kHalf" in op
    assert "hidden.scalar_type() == torch::kHalf && weight.scalar_type() == torch::kHalf" in op


def test_fp16_up_add_sm75_ptx(tmp_path):
    nvcc = audit.BIN / "nvcc"
    if not (nvcc.is_file() and audit.HOST.is_file()):
        pytest.skip("requires nvcc and its host compiler")
    output = tmp_path / "sm75.ptx"
    subprocess.run(
        [nvcc, *audit.CCBIN, "-O3", "-std=c++17", "-arch=sm_75", "-ptx", ops._KERNEL_CU, "-o", output],
        check=True, timeout=60,
    )
    ptx = output.read_text(encoding="utf-8")
    assert ".target sm_75" in ptx and "jf_lora_up_add_bf16" not in ptx
    entry = ptx.split(f".entry {_NAME}(", 1)[1].split("\n}", 1)[0]
    assert re.findall(r"\.param\s+\.u(\d+)", entry.split(")", 1)[0]) == ["64"] * 4 + ["32"] * 3
    assert _MMA in entry and "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in entry
    assert "%ctaid.z" in entry and "%nctaid.y" in entry
    assert "cvt.f32.f16" in entry and "cvt.rn.f16.f32" in entry
    assert "bf16" not in entry and "cp.async" not in entry


def test_fp16_up_add_host_syntax():
    if not (audit.HOST.is_file() and (audit.CUDA_INCLUDE / "cuda.h").is_file()):
        pytest.skip("requires CUDA headers and the host compiler")
    cmd = runner.host_command(audit.HOST)
    cmd[1:1] = ["-fPIC", "-DTORCH_EXTENSION_NAME=jetfire_up_add"]
    subprocess.run(cmd, cwd=runner.ROOT, check=True, timeout=60)


class _CudaMetadata(torch.Tensor):
    """Route with a CUDA device identity while all math runs on CPU."""

    device = torch.device("cuda:0")
    is_cuda = True


def _reference(base, hidden, weight):
    delta = nn.functional.linear(hidden.float(), weight.float())
    return (base.float() + delta.reshape_as(base)).to(base.dtype)


@pytest.mark.parametrize("rank,case", [
    (1, "enabled"), (7, "enabled"), (16, "fp16_amp"), (17, "enabled"), (32, "enabled"), (64, "enabled"),
    (128, "rank"), (16, "bias"), (16, "fp32_compute"), (16, "bf16_amp"), (16, "no_ext"), (16, "sm86"),
])
def test_fp16_rest_chain_dispatch(monkeypatch, rank, case):
    cap = (8, 6) if case == "sm86" else (7, 5)
    amp = {"fp16_amp": torch.float16, "bf16_amp": torch.bfloat16}.get(case)
    profile = DeviceProfile(cap, native_loaded=True)
    monkeypatch.setattr(wiring, "is_jetfire_cuda_loaded", lambda device: case != "no_ext")
    monkeypatch.setattr(wiring, "_dispatch_profile", lambda device, native_loaded: (profile, False))
    if amp is not None:
        monkeypatch.setattr(torch, "is_autocast_enabled", lambda device: device == "cuda")
        monkeypatch.setattr(torch, "get_autocast_dtype", lambda device: amp)
    up_add = Mock(side_effect=_reference)
    monkeypatch.setattr(torch.ops.dragon_jetfire._lora_up_add_any, "default", up_add)
    triton = Mock(side_effect=AssertionError("rank-16 Triton up-add is BF16-only"))
    monkeypatch.setattr(torch.ops.dragon_jetfire._lora_up_add, "default", triton)

    layer = nn.Linear(8, 9, bias=False)
    adapter = LoRAModule("rest", layer, multiplier=0.5, lora_dim=rank, alpha=rank)
    adapter.fp32_compute = case == "fp32_compute"
    if case == "bias":
        adapter.lora_up.bias = nn.Parameter(torch.ones(9))
    with torch.no_grad():
        adapter.lora_down.weight.fill_(0.125)
        adapter.lora_up.weight.fill_(0.25)
    x = torch.ones(2, 3, 8, dtype=torch.float16).as_subclass(_CudaMetadata)
    base = torch.full((2, 3, 9), -1.0, dtype=x.dtype).as_subclass(_CudaMetadata)
    layer._jetfire_adapters = (adapter,)
    layer._jetfire_prequant_base_forward = Mock(return_value=base)
    adapter.forward_with_base = Mock(wraps=adapter.forward_with_base)
    actual = wiring.invoke_jetfire_prequantized(layer, x, None, None, "e8m0")
    if case in ("enabled", "fp16_amp"):
        adapter.forward_with_base.assert_not_called()
        up_add.assert_called_once()
        residual, hidden, weight = up_add.call_args.args
        assert residual is base and hidden.dtype == weight.dtype == torch.float16
        assert hidden.shape == (2, 3, rank) and weight.shape == (9, rank)
        assert torch.all(actual == -1.0 + rank / 8)
    else:
        adapter.forward_with_base.assert_called_once_with(x, base)
        up_add.assert_not_called()
    triton.assert_not_called()


def test_fp16_rest_chain_after_first_epilogue(monkeypatch):
    layer = nn.Linear(8, 8, bias=False)
    first = LoRAModule("first", layer, lora_dim=16)
    rest = LoRAModule("rest", layer, lora_dim=17)
    with torch.no_grad():
        rest.lora_down.weight.fill_(0.125)
        rest.lora_up.weight.fill_(0.25)
    layer._jetfire_adapters = (first, rest)
    x = torch.ones(2, 3, 8, dtype=torch.float16).as_subclass(_CudaMetadata)
    first_out = x * 3
    layer._jetfire_prequant_fused_lora_forward = Mock(return_value=first_out)
    monkeypatch.setattr(wiring, "is_jetfire_cuda_loaded", lambda device: True)
    monkeypatch.setattr(wiring, "_allows_fused_lora", lambda *args: True)
    profile = DeviceProfile((7, 5), native_loaded=True)
    monkeypatch.setattr(wiring, "_dispatch_profile", lambda device, native_loaded: (profile, False))
    up_add = Mock(side_effect=_reference)
    monkeypatch.setattr(torch.ops.dragon_jetfire._lora_up_add_any, "default", up_add)
    actual = wiring.invoke_jetfire_prequantized(layer, x, None, None, "e8m0")
    layer._jetfire_prequant_fused_lora_forward.assert_called_once()
    up_add.assert_called_once()
    residual, hidden, weight = up_add.call_args.args
    assert residual is first_out and hidden.shape[-1] == 17 and weight.shape == (8, 17)
    assert torch.all(actual == 3.25)


@pytest.mark.parametrize("loaded", [False, True])
def test_bf16_rank16_rest_chain_keeps_native_and_triton_paths(monkeypatch, loaded):
    layer = nn.Linear(8, 8, bias=False)
    layer._jetfire_adapters = (LoRAModule("bf16", layer, lora_dim=16),)
    x = torch.ones(2, 8, dtype=torch.bfloat16).as_subclass(_CudaMetadata)
    layer._jetfire_prequant_base_forward = Mock(return_value=x)
    monkeypatch.setattr(wiring, "is_jetfire_cuda_loaded", lambda device: loaded)
    native, triton = Mock(return_value=x), Mock(return_value=x)
    monkeypatch.setattr(torch.ops.dragon_jetfire._lora_up_add_any, "default", native)
    monkeypatch.setattr(torch.ops.dragon_jetfire._lora_up_add, "default", triton)
    assert wiring.invoke_jetfire_prequantized(layer, x, None, None, "e8m0") is x
    assert (native.call_count, triton.call_count) == ((1, 0) if loaded else (0, 1))


@pytest.fixture(scope="module")
def sm75():
    device = torch.device("cuda", torch.cuda.current_device())
    assert ops.ensure_jetfire_cuda_loaded(device=device) is not None, ops._FAILED_REASON
    return device


@pytest.mark.hardware
@pytest.mark.skipif(not _SM75, reason="requires CUDA SM75")
@pytest.mark.parametrize("m", [1, 63, 129, 4608])
@pytest.mark.parametrize("n", [64, 65, 3072])
@pytest.mark.parametrize("rank", [1, 7, 16, 17, 32, 64])
def test_fp16_up_add_forward_backward(sm75, m, n, rank):
    rng = torch.Generator(device=sm75).manual_seed(7500 + rank)

    def sample(*shape):
        # Dyadic products keep even the long gradient reductions exact in FP32.
        return torch.randint(-3, 4, shape, device=sm75, generator=rng, dtype=torch.int8).half() / 32

    base = sample(1, m, n).requires_grad_()
    hidden = sample(m, rank).requires_grad_()
    weight = sample(n, rank).requires_grad_()
    inputs = (base, hidden, weight)
    actual = torch.ops.dragon_jetfire._lora_up_add_any.default(*inputs)
    expected = _reference(*inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dy = sample(n, m).t().unsqueeze(0)
    grads = torch.autograd.grad(actual, inputs, dy)
    refs = torch.autograd.grad(expected, inputs, dy)
    for gradient, ref in zip(grads, refs, strict=True):
        torch.testing.assert_close(gradient, ref, rtol=0, atol=0)


@pytest.mark.hardware
@pytest.mark.skipif(not _SM75, reason="requires CUDA SM75")
@pytest.mark.parametrize("offset", [0, 1])
def test_fp16_up_add_single_rounding(sm75, offset):
    def matrix(rows, cols):
        data = torch.zeros(rows * cols + offset, device=sm75, dtype=torch.float16)
        return data[offset:].view(rows, cols)

    # (8 + 2^-7) * (8 - 2^-7) - 64 = -2^-14. Rounding the product
    # to either FP16 or BF16 before the add would return zero.
    base = matrix(63, 64).fill_(-64)
    hidden, weight = matrix(63, 16), matrix(64, 16)
    hidden[:, -1] = 8 + 2**-7
    weight[:, -1] = 8 - 2**-7
    out = torch.ops.dragon_jetfire._lora_up_add_any.default(base, hidden, weight)
    assert torch.all(out == -(2**-14)) and torch.all(base == -64)


@pytest.mark.hardware
@pytest.mark.skipif(not _SM75, reason="requires CUDA SM75")
def test_fp16_up_add_long_row_grid(sm75):
    rows = 65535 * 64 + 1
    base = torch.ones(rows, 1, dtype=torch.float16, device=sm75)
    hidden = torch.full_like(base, 2)
    hidden[-1] = 4
    weight = torch.ones(1, 1, dtype=torch.float16, device=sm75)
    out = torch.ops.dragon_jetfire._lora_up_add_any.default(base, hidden, weight)
    assert torch.all(out[:-1] == 3) and out[-1].item() == 5


@pytest.mark.hardware
@pytest.mark.skipif(not _SM75, reason="requires CUDA SM75")
@pytest.mark.parametrize("index", [0, 1, 2])
def test_fp16_up_add_rejects_wrong_dtype(sm75, index):
    inputs = [torch.ones(2, 2, device=sm75, dtype=torch.float16) for _ in range(3)]
    inputs[index] = inputs[index].float()
    with pytest.raises((ValueError, RuntimeError), match="_lora_up_add_any requires"):
        torch.ops.dragon_jetfire._lora_up_add_any.default(*inputs)


@pytest.mark.hardware
@pytest.mark.skipif(not _SM75, reason="requires CUDA SM75")
def test_fp16_stacked_lora_with_jetfire_base(sm75, monkeypatch):
    monkeypatch.setenv("JETFIRE_SM75_FUSED_LORA", "1")
    monkeypatch.setenv("JETFIRE_SM75_FUSED_LORA_MAX_K", "8192")
    rng = torch.Generator(device=sm75).manual_seed(7519)

    def sample(*shape):
        return torch.randint(-2, 3, shape, device=sm75, generator=rng, dtype=torch.int8).half() / 16

    # Identity and dyadic inputs are E8M0-exact. The first U3 epilogue
    # therefore sees the same base as the separate FP32 reference.
    layer = jt.JetfireTritonLinear(
        torch.eye(128, device=sm75, dtype=torch.float16), mode="bidirectional_int8", backward_scale_format="e8m0",
    )
    adapters = []
    for rank in (16, 17):
        adapter = LoRAModule(f"r{rank}", layer, multiplier=0.5, lora_dim=rank, alpha=rank)
        adapter.apply_to()
        adapter.to(sm75)
        with torch.no_grad():
            adapter.lora_down.weight.copy_(sample(rank, 128))
            adapter.lora_up.weight.copy_(sample(128, rank))
            adapter._timestep_mask[..., ::3] = 0
        adapters.append(adapter)
    assert wiring.bind_jetfire_consumers(layer) == 1
    x = sample(2, 64, 128).requires_grad_()
    packed = jt._linear_quantize(x.detach(), scale_format="e8m0")
    args = (x, packed.codes, packed.scales, "e8m0")
    expected = layer.forward_prequantized(*args)
    torch.testing.assert_close(expected, x, rtol=0, atol=0)
    for adapter in adapters:
        hidden = nn.functional.linear(x, adapter.lora_down.weight.half())
        hidden = hidden * adapter._timestep_mask.half() * adapter.multiplier
        expected = _reference(expected, hidden, adapter.lora_up.weight.half())
    before = ops.get_native_dispatch_stats(sm75.index)
    actual = wiring.invoke_jetfire_prequantized(layer, *args)
    after = ops.get_native_dispatch_stats(sm75.index)
    for key in ("sm75_u3", "lora_up_fallback"):
        assert after[key] == before[key] + 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    targets = (x, *(p for adapter in adapters for p in adapter.parameters()))
    dy = sample(*x.shape)
    grads = torch.autograd.grad(actual, targets, dy)
    refs = torch.autograd.grad(expected, targets, dy)
    for gradient, ref in zip(grads, refs, strict=True):
        torch.testing.assert_close(gradient, ref, rtol=0, atol=0)
