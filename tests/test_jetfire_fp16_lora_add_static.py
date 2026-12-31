"""CPU routing, autograd and source contracts for the SM75 U3 LoRA epilogue."""

from unittest.mock import Mock

import pytest
import torch
from torch import nn

from library.quantization import _jetfire_cuda_ops as ops
from library.quantization import jetfire_fused_wiring as wiring
from library.quantization import jetfire_triton as jt
from library.quantization.jetfire_adaptive_policy import DeviceProfile
from library.runtime.block_swap_payload import set_block_swap_payload_placement
from networks.lora_modules import base
from networks.lora_modules.lora import LoRAModule


class _CudaFlag(torch.Tensor):
    """Exercise Python routing only. Storage and device stay on CPU."""

    is_cuda = True


@pytest.mark.parametrize("dtype,amp,allowed", [
    (torch.float16, None, True),
    (torch.float16, torch.float16, True),
    (torch.bfloat16, None, True),
    (torch.bfloat16, torch.bfloat16, True),
    (torch.float32, None, False),
    (torch.float16, torch.bfloat16, False),
    (torch.bfloat16, torch.float16, False),
])
def test_adapter_dtype_gate(monkeypatch, dtype, amp, allowed):
    adapter = LoRAModule("first", nn.Linear(64, 128), lora_dim=32)
    x = torch.empty(128, 64, dtype=dtype)
    assert not adapter._can_fuse_epilogue_up(x)
    x = x.as_subclass(_CudaFlag)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device: device == "cuda" and amp is not None)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda device: amp)
    assert adapter._can_fuse_epilogue_up(x) is allowed
    assert adapter._can_fuse_epilogue_up(x, target_dtype=torch.float16) is (allowed and dtype == torch.float16)


@pytest.fixture
def sm75_runtime(monkeypatch):
    profile = DeviceProfile((7, 5), native_loaded=True)
    monkeypatch.delenv("JETFIRE_SM75_FUSED_LORA", raising=False)
    monkeypatch.delenv("JETFIRE_SM75_FUSED_LORA_MAX_K", raising=False)
    monkeypatch.setattr(wiring, "_dispatch_profile", lambda device, native_loaded: (profile, False))
    monkeypatch.setattr(wiring, "is_jetfire_cuda_loaded", lambda device: True)


@pytest.fixture
def projection(sm75_runtime):
    layer = nn.Linear(128, 128, bias=False)
    layer._jetfire_codes = torch.empty(128, 128, dtype=torch.int8)
    layer._jetfire_scale_format = "e8m0"
    adapter = LoRAModule("first", layer, lora_dim=32, alpha=16)
    layer._jetfire_adapters = (adapter,)
    x = torch.ones(2, 64, 128, dtype=torch.float16).as_subclass(_CudaFlag)
    return layer, adapter, x


@pytest.mark.parametrize("k,max_k,allowed", [
    (3072, None, True),
    (4096, None, True),
    (4160, None, False),  # next aligned K above the default limit
    (8192, None, False),
    (8192, "8192", True),
    (3072, "invalid", False),
    (3072, "-1", False),
])
def test_sm75_fp16_u3_max_k(monkeypatch, sm75_runtime, k, max_k, allowed):
    if max_k is not None:
        monkeypatch.setenv("JETFIRE_SM75_FUSED_LORA_MAX_K", max_k)
    layer = nn.Linear(k, 128, bias=False)
    layer._jetfire_codes = torch.empty(128, k, dtype=torch.int8)
    adapter = LoRAModule("first", layer, lora_dim=32)
    x = torch.empty(128, k, dtype=torch.float16).as_subclass(_CudaFlag)
    codes = torch.empty_like(layer._jetfire_codes)
    assert wiring._allows_fused_lora(layer, x, codes, "e8m0", adapter) is allowed
    assert adapter._can_fuse_direct_epilogue(x, layer) is allowed


@pytest.mark.parametrize("rank,scale", [
    (1, "e8m0"), (16, "e8m0"), (32, "e8m0"), (32, "fp32"), (32, "e8m0_k128"), (64, "e8m0"),
])
def test_prequantized_fp16_fuses_only_first_adapter(projection, rank, scale):
    layer, _, x = projection
    layer.bias = nn.Parameter(torch.zeros(128, dtype=x.dtype), requires_grad=False)
    first = LoRAModule("first", layer, lora_dim=rank, alpha=rank, dropout=0.25)
    rest = LoRAModule("rest", layer, lora_dim=16)
    layer._jetfire_adapters = (first, rest)
    layer._jetfire_scale_format = "e8m0_k128" if scale == "e8m0_k128" else "e8m0"
    layer._jetfire_prequant_fused_lora_forward = Mock(return_value=x)
    rest._forward_with_base = Mock(wraps=rest._forward_with_base)
    codes = torch.empty_like(layer._jetfire_codes)
    scales = torch.ones(4, 4, dtype=jt._scale_dtype(scale))
    with torch.random.fork_rng(devices=[]):
        nn.functional.dropout(torch.ones(2, 64, rank, dtype=x.dtype), p=first.dropout)
        expected_rng = torch.get_rng_state()
    wiring._project_prequantized(layer, x, codes, scales, scale, defer_down=False)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    launch = layer._jetfire_prequant_fused_lora_forward
    launch.assert_called_once()
    hidden, weight = launch.call_args.args[-2:]
    assert hidden.dtype == weight.dtype == torch.float16
    assert hidden.shape == (2, 64, rank) and weight.shape == (128, rank)
    rest._forward_with_base.assert_called_once_with(x, x)  # no standalone up_add


@pytest.mark.parametrize("case", [
    "off", "sm86", "dense_backward", "weight_fp32", "bad_scale", "bad_k128", "offset_x", "offset_w",
    "padded", "rank_zero", "rank_65", "up_bias", "mixed_bias", "fp32_compute", "module_dropout", "rowwise",
])
def test_ineligible_fp16_uses_plain_adapter_before_preparation(monkeypatch, projection, case):
    layer, adapter, x = projection
    codes = torch.empty_like(layer._jetfire_codes)
    scale = "e8m0"
    if case == "off":
        monkeypatch.setenv("JETFIRE_SM75_FUSED_LORA", "0")
    elif case == "sm86":
        profile = DeviceProfile((8, 6), native_loaded=True)
        monkeypatch.setattr(wiring, "_dispatch_profile", lambda device, native_loaded: (profile, False))
    elif case == "dense_backward":
        layer.mode = "forward_int8_backward_bf16"
    elif case == "weight_fp32":
        layer._jetfire_scale_format = "fp32"
    elif case == "bad_scale":
        scale = "unknown"
    elif case == "bad_k128":
        x = x[..., :64]
        scale = "e8m0_k128"
    elif case in ("offset_x", "offset_w"):
        offset = torch.empty(codes.numel() + 1, dtype=torch.int8)[1:].view_as(codes)
        if case == "offset_x":
            codes = offset
        else:
            layer._jetfire_codes = offset
    elif case == "padded":
        x = x[:, :32]
    elif case in ("rank_zero", "rank_65"):
        adapter.lora_dim = 0 if case == "rank_zero" else 65
    elif case == "up_bias":
        adapter.lora_up.bias = nn.Parameter(torch.zeros(128))
    elif case == "mixed_bias":
        layer.bias = nn.Parameter(torch.zeros(128), requires_grad=False)
    elif case == "fp32_compute":
        adapter.fp32_compute = True
    elif case == "module_dropout":
        adapter.module_dropout = 0.25
    elif case == "rowwise":
        layer._jetfire_rowwise = True
    layer._jetfire_prequant_fused_lora_forward = Mock()
    layer._jetfire_prequant_base_forward = Mock(return_value=x)
    adapter._prepare_fused_epilogue_inputs = Mock()
    adapter.forward_with_base = Mock(return_value=x)
    assert wiring.invoke_jetfire_prequantized(layer, x, codes, torch.ones(4, 4, dtype=torch.uint8), scale) is x
    adapter._prepare_fused_epilogue_inputs.assert_not_called()
    layer._jetfire_prequant_fused_lora_forward.assert_not_called()
    adapter.forward_with_base.assert_called_once_with(x, x)


@pytest.mark.parametrize("case", ["eligible", "qtip", "rowwise", "other_device", "weight_fp32"])
def test_direct_fp16_uses_native_gate(monkeypatch, projection, case):
    layer, adapter, x = projection
    layer.forward = layer._jetfire_base_forward = Mock(return_value=x)
    layer._jetfire_fused_lora_forward = Mock(return_value=x)
    layer._is_qtip_jetfire_linear = case == "qtip"
    layer._jetfire_rowwise = case == "rowwise"
    if case == "weight_fp32":
        layer._jetfire_scale_format = "fp32"
    monkeypatch.setattr(base, "_jetfire_triton_helpers", (lambda: True, jt._autocast_linear_input))
    monkeypatch.setattr(wiring, "is_jetfire_cuda_loaded", lambda device: case != "other_device")
    adapter.apply_to()
    layer(x)
    assert layer._jetfire_fused_lora_forward.call_count == int(case == "eligible")
    assert layer._jetfire_base_forward.call_count == int(case != "eligible")


@pytest.mark.parametrize("prequantized", [False, True])
@pytest.mark.parametrize("provider", [False, True])
def test_cpu_fp16_custom_op_matches_plain_dx_and_adapter_grads(prequantized, provider):
    torch.random.default_generator.manual_seed(7532)
    layer = jt.JetfireTritonLinear(torch.randn(128, 64) * 0.1, mode="bidirectional_int8", block_swap=provider)
    set_block_swap_payload_placement(layer, active=provider)
    adapter = LoRAModule("first", layer, lora_dim=32, alpha=16)
    with torch.no_grad():
        adapter.lora_up.weight.normal_(std=0.05)
    x = torch.randn(2, 64, 64, dtype=torch.float16, requires_grad=True)
    hidden, weight = adapter._prepare_fused_epilogue_inputs(x)
    assert hidden.dtype == weight.dtype == x.dtype
    if prequantized:
        packed = jt._linear_quantize(x.detach(), scale_format="e8m0")
        args = (x, packed.codes, packed.scales, "e8m0")
        result = layer.forward_prequantized_lora(*args, hidden, weight)
        plain = layer.forward_prequantized(*args)
    else:
        result = layer._jetfire_fused_lora_forward(x, hidden, weight)
        plain = layer(x)
    expected = adapter.forward_with_base(x, plain)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    dy = torch.randn(2, 64, 256, dtype=x.dtype)[..., ::2]
    targets = (x, adapter.lora_down.weight, adapter.lora_up.weight)
    grads = torch.autograd.grad(result, targets, dy)
    assert all(g.isfinite().all() and g.count_nonzero() for g in grads)
    torch.testing.assert_close(grads, torch.autograd.grad(expected, targets, dy), atol=0, rtol=0)


def test_host_fp16_cannot_launch_bf16_up_add():
    host = " ".join(ops._HOST_CPP.read_text(encoding="utf-8").split())
    body = host.split("static torch::Tensor jf_lora_up_add_internal(", 1)[1].split("static torch::Tensor", 1)[0]
    guard = body.index("base.scalar_type() != torch::kBFloat16 || !ds.has_bf16_kernel(FN_LORA_UP_ADD_BF16)")
    fallback = body.index("return base + delta.to(base.scalar_type());")
    assert guard < body.index("at::matmul(") < fallback < body.index("checked_fn(ds, FN_LORA_UP_ADD_BF16)")
    assert "return !is_sm75 && fns[id] != nullptr;" in host
    assert "hidden.to(torch::kBFloat16)" in body and "weight.to(torch::kBFloat16)" in body
    kernels = ops._KERNEL_CU.read_text(encoding="utf-8")
    guard = kernels.split("void jf_lora_up_add_bf16(", 1)[0].rsplit("#if ", 1)[-1]
    assert guard.startswith("!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800")


def test_sm75_u3_fp16_host_table_and_launch_signature():
    host = " ".join(ops._HOST_CPP.read_text(encoding="utf-8").split())
    header = " ".join(ops._SM75_LORA.read_text(encoding="utf-8").replace("\\\n", "").split())
    assert '#include "jetfire_sm75_lora.cuh"' in ops._KERNEL_CU.read_text(encoding="utf-8")
    assert "jf_sm75_lora::names[i]" in host and "sm75_lora_fn = ds.sm75_lora_fns[idx]" in host
    assert "jf_sm75_lora::index(R, left_e8m0, right_e8m0, out_dtype == torch::kFloat32)" in host
    assert "lora_dtype = ds.is_sm75 ? torch::kHalf : torch::kBFloat16" in host
    assert "if (!right_e8 || rank < 1 || rank > 64) return -1;" in header
    assert "(rank <= 16 ? 0 : rank <= 32 ? 4 : 8) + 2 * int(promote) + int(!left_e8)" in header
    for rank in (16, 32, 64):
        assert f"JF_LORA_U3({rank})" in header and f"JF_LORA_NAMES({rank})" in header
    for scale, flag in (("e8", "true"), ("fp", "false")):
        name = f"jf_sm75_lora_u3_{scale}_e8_fp16_r"
        assert f"JF_LORA_ENTRY({name}##R, R, {flag}, false, 4)" in header
        assert f'"{name}" #R' in header
    assert ("void NAME( const int8_t* A, const int8_t* B, const void* SA, const void* SB, const void* bias, "
            "void* out, int M, int N, int K, int Mp, int Np, int Kp, int Mt, int Nt, int Kt, "
            "const uint16_t* hidden, const uint16_t* up, int rank)") in header
    assert ("void* params[] = { &a_ptr, &rc_ptr, &sa_ptr, &rs_ptr, &bias_ptr, &y_ptr, "
            "&m, &n, &k, &mp, &np, &kp, &mt, &nt, &kt, &lh_ptr, &lw_ptr, &r_arg }") in host
    assert "cuLaunchKernel( sm75_lora_fn, jf_sm75_lora::grid_size(mp, np)" in host
