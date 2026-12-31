"""CPU routing, autograd and source contracts for the SM75 U3 LoRA epilogue."""

from unittest.mock import Mock

import pytest
import torch
from torch import nn

from library.quantization import _jetfire_cuda_ops as ops
from library.quantization import jetfire_fused_wiring as wiring
from library.quantization import jetfire_triton as jt
from library.quantization.jetfire_adaptive_policy import DeviceProfile, GemmRequest, decide_dispatch
from library.quantization.jetfire_wiring import apply_jetfire_to_training_model
from library.runtime.block_swap_payload import set_block_swap_payload_placement
from networks.lora_modules import base
from networks.lora_modules.lora import LoRAModule


class _CudaFlag(torch.Tensor):
    """Exercise Python routing only. Storage and device stay on CPU."""

    is_cuda = True


@pytest.mark.parametrize("shape", [(2, 7), (2, 5, 7), (2, 3, 4, 5, 7), (2, 3, 1, 4, 5, 7)])
def test_linear_rank_dropout_shares_one_mask_across_all_token_axes(shape):
    adapter = LoRAModule("rank", nn.Linear(7, 7), lora_dim=7, alpha=7, rank_dropout=0.5)
    hidden = torch.ones(shape)
    with torch.random.fork_rng(devices=[]):
        keep = torch.rand(2, 7) > 0.5
        expected_rng = torch.get_rng_state()
    dropped, scale = adapter._apply_rank_dropout(hidden)
    assert scale == 2.0 and torch.equal(torch.get_rng_state(), expected_rng)
    expected = keep.reshape(2, *([1] * (len(shape) - 2)), 7).expand_as(hidden)
    torch.testing.assert_close(dropped, expected.float())


def test_failed_fused_shape_check_precedes_both_dropout_draws(monkeypatch):
    adapter = LoRAModule("rank", nn.Linear(7, 7), dropout=0.25, rank_dropout=0.5)
    x = torch.ones(2, 3, 4, 5, 7)
    monkeypatch.setattr(adapter, "_gate", lambda lx, work: lx[:, :1])
    before = torch.get_rng_state()
    assert adapter._prepare_fused_epilogue_inputs(x) is None
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize("skip", [False, True])
def test_fp32_chunks_share_module_and_rank_dropout(monkeypatch, skip):
    layer = nn.Linear(4, 4, bias=False, dtype=torch.float16)
    adapter = LoRAModule("chunk", layer, lora_dim=4, alpha=4, module_dropout=0.5, rank_dropout=0.5)
    adapter.fp32_compute = True
    with torch.no_grad():
        layer.weight.zero_()
        adapter.lora_down.weight.copy_(torch.eye(4))
        adapter.lora_up.weight.copy_(torch.eye(4))
    adapter.apply_to()
    adapter.org_forward = Mock(wraps=adapter.org_forward)
    draw = Mock(return_value=0.25 if skip else 0.75)
    monkeypatch.setattr(base.random, "random", draw)
    x = torch.ones(2, 2048, 4, dtype=torch.float16, requires_grad=True)
    with torch.random.fork_rng(devices=[]):
        keep = torch.zeros(2, 4) if skip else torch.rand(2, 4) > 0.5
        expected_rng = torch.get_rng_state()
    result = layer(x)
    draw.assert_called_once_with()
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert [call.args[0].shape[-2] for call in adapter.org_forward.call_args_list] == [256] * 8
    expected = (2 * keep[:, None, :]).to(x.dtype).expand_as(x)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), x)[0], expected)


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
    (8192, None, True),
    (8256, None, False),  # next aligned K above the default limit
    (8256, "8256", True),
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


@pytest.mark.parametrize("value", ["invalid", "1.5", "", "-1", "0"])
def test_sm75_invalid_max_k_is_explicit(monkeypatch, projection, value):
    layer, adapter, x = projection
    monkeypatch.setenv("JETFIRE_SM75_FUSED_LORA_MAX_K", value)
    message = "JETFIRE_SM75_FUSED_LORA_MAX_K.*JETFIRE_SM75_FUSED_LORA=0"
    with pytest.raises(ValueError, match=message):
        adapter._can_fuse_direct_epilogue(x, layer)
    with pytest.raises(ValueError, match=message):
        wiring._allows_fused_lora(layer, x, torch.empty_like(layer._jetfire_codes), "e8m0", adapter)


def test_sm75_max_k_default_and_explicit_disable(monkeypatch, projection):
    layer, adapter, x = projection
    assert wiring._sm75_fused_lora_max_k() == 8192
    monkeypatch.setenv("JETFIRE_SM75_FUSED_LORA", "0")
    assert not adapter._can_fuse_direct_epilogue(x, layer)
    assert not wiring._allows_fused_lora(layer, x, torch.empty_like(layer._jetfire_codes), "e8m0", adapter)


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
    loaded = Mock(return_value=case != "other_device")
    monkeypatch.setattr(base, "_jetfire_triton_helpers", (loaded, jt._autocast_linear_input))
    monkeypatch.setattr(wiring, "is_jetfire_cuda_loaded", loaded)
    adapter.apply_to()
    layer(x)
    loaded.assert_called_once_with(device=x.device)
    assert layer._jetfire_fused_lora_forward.call_count == int(case == "eligible")
    assert layer._jetfire_base_forward.call_count == int(case != "eligible")


@pytest.mark.parametrize("mode,allowed", [("bidirectional_int8", True), ("forward_int8_backward_bf16", False)])
def test_patched_linear_binds_actual_mode_for_direct_and_prequant(sm75_runtime, mode, allowed):
    layer = nn.Linear(128, 128, bias=False).requires_grad_(False)
    adapter = LoRAModule("first", layer, lora_dim=16)
    adapter.apply_to()
    network = nn.Module()
    network.unet_loras = nn.ModuleList([adapter])
    summary = apply_jetfire_to_training_model(nn.Sequential(layer), network, mode=mode, scope="all")
    assert summary.lora_patched == 1 and layer._jetfire_mode == mode
    x = torch.ones(128, 128, dtype=torch.float16).as_subclass(_CudaFlag)
    codes = torch.empty_like(layer._jetfire_codes)
    assert adapter._can_fuse_direct_epilogue(x, layer) is allowed
    assert wiring._allows_fused_lora(layer, x, codes, "e8m0", adapter) is allowed


def test_direct_checks_packed_weight_but_not_fp_input_alignment(projection):
    layer, adapter, x = projection
    x = torch.ones(x.numel() + 1, dtype=x.dtype)[1:].view(x.shape).as_subclass(_CudaFlag)
    assert x.is_contiguous() and x.data_ptr() % 16
    assert adapter._can_fuse_direct_epilogue(x, layer)
    codes = layer._jetfire_codes
    layer._jetfire_codes = torch.empty(codes.numel() + 1, dtype=torch.int8)[1:].view_as(codes)
    assert not adapter._can_fuse_direct_epilogue(x, layer)


@pytest.mark.parametrize("loaded", [False, True])
def test_bf16_direct_and_prequant_query_input_device(monkeypatch, projection, loaded):
    layer, adapter, x = projection
    x = x.bfloat16()
    layer.forward = layer._jetfire_base_forward = Mock(return_value=x)
    layer._jetfire_fused_lora_forward = Mock(return_value=x)
    layer._jetfire_prequant_base_forward = Mock(return_value=x)
    layer._jetfire_prequant_fused_lora_forward = Mock(return_value=x)
    adapter.apply_to()
    direct, prequant = Mock(return_value=loaded), Mock(return_value=loaded)
    monkeypatch.setattr(base, "_jetfire_triton_helpers", (direct, jt._autocast_linear_input))
    monkeypatch.setattr(wiring, "is_jetfire_cuda_loaded", prequant)
    profile = DeviceProfile((8, 9), native_loaded=loaded)
    monkeypatch.setattr(wiring, "_dispatch_profile", lambda device, native_loaded: (profile, False))
    layer(x)
    direct.assert_called_once_with(device=x.device)
    assert layer._jetfire_fused_lora_forward.call_count == int(loaded)
    codes = torch.empty_like(layer._jetfire_codes)
    wiring.invoke_jetfire_prequantized(layer, x, codes, torch.ones(4, 4, dtype=torch.uint8), "e8m0")
    prequant.assert_called_once_with(device=x.device)
    layer._jetfire_prequant_fused_lora_forward.assert_not_called()


@pytest.mark.parametrize("cap,n,dtype,tier", [
    ((7, 5), 127, "fp16", "native_sm75_padded"),
    ((8, 6), 127, "bf16", "native_sm86_general"),
    ((8, 9), 128, "bf16", "native_sm86_general"),
])
def test_prequant_general_and_padded_tiers_keep_fusion_off(cap, n, dtype, tier):
    request = GemmRequest(128, n, 128, out_dtype=dtype, has_lora=True, lora_rank=16, ptr_aligned16=True)
    decision = decide_dispatch(DeviceProfile(cap, native_loaded=True), request)
    assert decision.tier == tier and not decision.allow_fused_lora


@pytest.mark.parametrize("rank,right_scale,allowed", [
    (64, "e8m0", True), (64, "e8m0_k128", True), (65, "e8m0", False), (64, "fp32", False),
])
def test_sm75_u3_adapter_and_weight_contract(projection, rank, right_scale, allowed):
    layer, _, x = projection
    layer._jetfire_scale_format = right_scale
    adapter = LoRAModule("first", layer, lora_dim=rank)
    assert adapter._can_fuse_direct_epilogue(x, layer) is allowed


def test_sm75_padded_offsets_use_logical_rows_and_physical_stride():
    profile = DeviceProfile((7, 5), native_loaded=True)
    request = GemmRequest(131071, 16383, 64, ptr_aligned16=True)
    decision = decide_dispatch(profile, request)
    assert decision.tier == "native_sm75_padded"
    assert decision.pad_shape == (131072, 16384, 64)
    # Crossing the int32 limit in the output, packed A or packed B is still unsafe.
    for shape in ((131072, 16383, 64), (131071, 128, 16321), (128, 131071, 16321)):
        decision = decide_dispatch(profile, GemmRequest(*shape, ptr_aligned16=True))
        assert (decision.tier, decision.reason) == ("triton_int8", "padded_offset_overflow")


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


def test_up_add_and_transpose_spill_long_row_grids_into_z():
    host = " ".join(ops._HOST_CPP.read_text(encoding="utf-8").split())
    assert "dim3(col_tiles, std::min<int64_t>(row_tiles, 65535), (row_tiles + 65534) / 65535)" in host
    assert "tile_grid((M + 63) / 64, (N + 63) / 64)" in host
    assert "tile_rows = use_ilp2 ? 128 : 64" in host
    assert "tile_grid((K_pad + tile_rows - 1) / tile_rows, (N_pad + 63) / 64)" in host
    for fn in ("FN_LORA_UP_ADD_BF16", "FN_TR_128X64_U8", "right_e8m0 ? FN_TR_U8 : FN_TR_F32"):
        assert f"checked_fn(ds, {fn}), grid.x, grid.y, grid.z" in host

    kernels = ops._KERNEL_CU.read_text(encoding="utf-8")
    for fn, extent, start, scales in (
        ("jf_transpose_impl", "(R_pad + 63) / 64", "br = row_tile * 64", 2),
        ("jf_tr_128x64_u8", "(R_pad + 127) / 128", "br_base = row_tile * 128", 4),
        ("jf_lora_up_add_bf16", "(M + BM - 1) / BM", "bm = row_tile * BM", None),
    ):
        body = kernels.split(f"void {fn}(", 1)[1].split("\n}", 1)[0]
        row = body.index("row_tile = blockIdx.z * gridDim.y + blockIdx.y")
        guard = body.index(f"if (row_tile >= {extent}) return")
        assert row < guard < body.index(start) < body.index("__syncthreads()")
        if scales:
            assert f"sr = (row_tile * {scales})" in body


def test_sm75_host_checks_realigned_codes_and_scalar_bias():
    host = " ".join(ops._HOST_CPP.read_text(encoding="utf-8").split())
    gemm = host.split("static torch::Tensor jf_gemm_internal(", 1)[1]
    check = gemm.index("uintptr_t(a_ptr) | uintptr_t(rc_ptr)")
    assert gemm.index("auto aligned_codes =") < gemm.index("auto lc_c =") < check
    assert gemm.index("lc_c = lc_c.clone()") < gemm.index("a_ptr = lc_c.data_ptr") < check
    assert "uintptr_t(left_codes.data_ptr()) | uintptr_t(right_codes.data_ptr())" not in gemm
    assert "scalar_alignment = out_dtype == torch::kFloat32 ? 4u : 2u" in gemm
    assert "uintptr_t(Y.data_ptr()) & (2 * scalar_alignment - 1)" in gemm
    assert "uintptr_t(bias_ptr) & (scalar_alignment - 1)" in gemm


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
