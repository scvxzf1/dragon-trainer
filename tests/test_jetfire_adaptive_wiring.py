"""Exercise the Python dispatch boundaries with CPU storage and mock CUDA launches."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from library.quantization import _jetfire_cuda_ops as ops
from library.quantization import jetfire_fused_wiring as fused
from library.quantization import jetfire_triton as jt
from library.quantization.jetfire_adaptive_policy import (
    AdaptiveCircuitBreaker,
    DeviceProfile,
)
from library.quantization.jetfire_block_int8 import _K128
from networks.lora_modules.lora import LoRAModule

SM75, SM86 = (7, 5), (8, 6)
DEVICE = torch.device("cuda:0")


@pytest.fixture
def runtime(monkeypatch):
    state = SimpleNamespace(now=0.0, caps=[SM75, SM86, SM75], ext=Mock(), init_cubin=ops._init_cubin)
    state.init = Mock(return_value=state.ext)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: state.caps[idx])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("unexpected CUDA initialization"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: pytest.fail("unexpected CUDA synchronization"))
    monkeypatch.delenv(ops._DISABLE_ENV, raising=False)
    monkeypatch.setattr(ops, "_init_cubin", state.init)
    monkeypatch.setattr(ops, "_EXT_MODULE", None)
    monkeypatch.setattr(ops, "_FAILED_REASON", None)
    monkeypatch.setattr(ops, "_LOADED_CAPS", set())
    monkeypatch.setattr(ops, "_LOADED_PROFILES", {})
    monkeypatch.setattr(ops, "_FAILED_CAPS", {})
    monkeypatch.setattr(ops, "_FAILED_DEVICES", {})
    monkeypatch.setattr(ops, "_BREAKER", AdaptiveCircuitBreaker(clock=lambda: state.now))
    monkeypatch.setattr(ops, "monotonic", lambda: state.now)
    monkeypatch.setattr(jt, "_DISPATCH_TELEMETRY", jt._DispatchCounters())
    return state


def test_breaker_isolates_device_and_capability_and_recovers(runtime):
    runtime.init.side_effect = RuntimeError("cubin unavailable")
    for count in (1, 2, 3):
        assert ops.ensure_jetfire_cuda_loaded(DEVICE) is None
        assert ops._BREAKER.failure_count(0, SM75) == count
        assert ops._BREAKER.is_open(0, SM75) == (count == 3)
    assert ops._FAILED_CAPS == {SM75: "cubin unavailable"}
    runtime.init.side_effect = None
    for idx in (1, 2):
        assert ops.ensure_jetfire_cuda_loaded(idx) is runtime.ext
        assert ops.is_jetfire_cuda_loaded(idx)
    assert not ops.is_jetfire_cuda_loaded(0)
    assert ops._LOADED_CAPS == {SM75, SM86}
    runtime.now = 29.999
    assert ops.ensure_jetfire_cuda_loaded(0) is None
    assert runtime.init.call_count == 5
    runtime.now = 30.0
    assert ops.ensure_jetfire_cuda_loaded(DEVICE) is runtime.ext
    assert ops.ensure_jetfire_cuda_loaded() is runtime.ext
    assert runtime.init.call_count == 6
    assert ops._BREAKER.failure_count(0, SM75) == 0
    assert ops._FAILED_REASON is None and not ops._FAILED_CAPS


def test_success_clears_partial_streak_and_implicit_miss_expires(runtime):
    runtime.init.side_effect = [RuntimeError("first"), RuntimeError("second"), runtime.ext]
    assert ops.ensure_jetfire_cuda_loaded(0) is None
    assert ops.ensure_jetfire_cuda_loaded() is None
    assert ops._BREAKER.failure_count(0, SM75) == 1
    runtime.now += 1
    assert ops.ensure_jetfire_cuda_loaded() is None
    assert ops._BREAKER.failure_count(0, SM75) == 2
    assert ops.ensure_jetfire_cuda_loaded(0) is runtime.ext
    assert ops._BREAKER.failure_count(0, SM75) == 0
    assert not ops._FAILED_CAPS


def test_same_cap_recovery_keeps_other_devices_diagnostics(runtime):
    runtime.init.side_effect = [RuntimeError("device zero"), RuntimeError("device two"), runtime.ext]
    assert ops.ensure_jetfire_cuda_loaded(0) is None
    assert ops.ensure_jetfire_cuda_loaded(2) is None
    assert ops.ensure_jetfire_cuda_loaded(2) is runtime.ext
    assert ops._FAILED_CAPS == {SM75: "device zero"}
    assert ops._BREAKER.failure_count(0, SM75) == 1
    assert ops._BREAKER.failure_count(2, SM75) == 0


def test_warm_hit_cannot_erase_a_concurrent_load_error(runtime, monkeypatch):
    assert ops.ensure_jetfire_cuda_loaded(1) is runtime.ext
    runtime.init.side_effect = RuntimeError("cuModuleLoad failed")
    record_failure = ops._BREAKER.record_failure

    def interleave(idx, cap):
        assert ops.ensure_jetfire_cuda_loaded(1) is runtime.ext
        record_failure(idx, cap)

    monkeypatch.setattr(ops._BREAKER, "record_failure", interleave)
    assert ops.ensure_jetfire_cuda_loaded(0) is None
    assert ops._FAILED_REASON == ops._FAILED_CAPS[SM75] == "cuModuleLoad failed"


def test_skips_do_not_count_as_load_failures(runtime, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setenv(ops._DISABLE_ENV, "true")
        assert ops.ensure_jetfire_cuda_loaded(0) is None
    with monkeypatch.context() as patch:
        patch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert ops.ensure_jetfire_cuda_loaded(0) is None
    with monkeypatch.context() as patch:
        patch.setattr(ops, "_LOADING", True)
        assert ops.ensure_jetfire_cuda_loaded(0) is None
    assert ops.ensure_jetfire_cuda_loaded(torch.device("cpu")) is None
    runtime.caps[1] = (7, 0)
    assert ops.ensure_jetfire_cuda_loaded(1) is None
    runtime.init.assert_not_called()
    runtime.init.return_value = None
    assert ops.ensure_jetfire_cuda_loaded(0) is None
    assert ops._BREAKER.failure_count(0, SM75) == 0
    assert ops._BREAKER.failure_count(1, (7, 0)) == 0
    assert not ops._FAILED_CAPS


class _CudaMetadata(torch.Tensor):
    """Advertise CUDA to the dispatch code while keeping actual tensors on CPU."""

    device = DEVICE
    is_cuda = True


def _tensor(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype, device="cpu").as_subclass(_CudaMetadata)


def _packed(rows, cols, fmt="e8m0"):
    mt, kt = (rows + 31) // 32, (cols + 31) // 32
    return jt.PackedBlockInt8Matrix._from_trusted(
        (rows, cols), _tensor(mt * 32, kt * 32, dtype=torch.int8),
        _tensor(mt, kt, dtype=jt._scale_dtype(fmt)), fmt,
    )


@pytest.fixture
def kernels(monkeypatch):
    quant, gemm = MagicMock(), MagicMock()
    monkeypatch.setattr(jt, "_triton_kernels", lambda: (quant, gemm))
    allocate = torch.empty

    def empty(*shape, **kwargs):
        if kwargs.get("device") == DEVICE:
            kwargs["device"] = "cpu"
        return allocate(*shape, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    return quant.__getitem__.return_value, gemm.__getitem__.return_value


@pytest.mark.parametrize("fmt", ["e8m0", _K128])
def test_check_finite_never_loads_native(runtime, kernels, fmt):
    quant, _ = kernels
    result = jt.triton_quantize_block_int8_2d(_tensor(17, 128), scale_format=fmt, check_finite=True)
    runtime.init.assert_not_called()
    assert result.scale_format == fmt
    assert quant.call_args.kwargs["CHECK_FINITE"] and quant.call_args.kwargs["debug"]
    assert quant.call_args.kwargs["K128"] == (fmt == _K128)
    assert jt.get_jetfire_dispatch_telemetry()["fallback_reasons"] == {"check_finite": 1}


def test_transpose_left_and_tiny_gemm_bypass_native_and_report_waste(runtime, kernels):
    _, gemm = kernels
    jt.triton_block_int8_matmul(_packed(64, 128), _packed(64, 128), transpose_left=True)
    runtime.init.assert_not_called()
    assert gemm.call_args.kwargs["TRANS_A"]
    result = jt.triton_block_int8_matmul(_packed(1, 32), _packed(64, 32), transpose_right=True)
    runtime.ext.jf_gemm.assert_not_called()
    assert result.shape == (1, 64) and gemm.call_args.args[6:9] == (1, 64, 32)
    snapshot = jt.get_jetfire_dispatch_telemetry()
    assert json.loads(json.dumps(snapshot, allow_nan=False)) == {
        "tier_hits": {"triton_int8": 2},
        "fallback_reasons": {"transpose_left": 1, "pad_waste_exceeded": 1},
        "max_pad_waste_ratio": 512.0, "rejects": 0,
    }
    snapshot["tier_hits"].clear()
    assert jt.get_jetfire_dispatch_telemetry()["tier_hits"] == {"triton_int8": 2}


@pytest.mark.parametrize("rows, tier", [(128, "native_sm75_champion"), (64, "native_sm75_padded")])
@pytest.mark.parametrize("fmt", ["e8m0", _K128])
def test_sm75_promotion_and_paired_k128(runtime, rows, tier, fmt):
    left, right = _packed(rows, 128, fmt), _packed(128, 128, _K128)
    bias = _tensor(128)
    native = torch.full((rows, 128), 1.125)
    runtime.ext.jf_gemm.return_value = native
    result = jt.triton_block_int8_matmul(left, right, dtype=torch.bfloat16, bias=bias, transpose_right=True)
    call = runtime.ext.jf_gemm.call_args
    assert call.args[0] is left.codes and call.args[2] is right.codes and call.args[4] is bias
    assert call.args[5:] == (rows, 128, 128, True, True, True, 2)
    assert call.kwargs["k128"] == (fmt == _K128)
    torch.testing.assert_close(result, native.bfloat16())
    assert jt.get_jetfire_dispatch_telemetry()["tier_hits"] == {tier: 1}


def test_invalid_paired_k128_rejected_before_kernel(runtime):
    with pytest.raises(ValueError, match="k128_requires_multiple_of_128"):
        jt.triton_block_int8_matmul(_packed(128, 64, _K128), _packed(128, 64, _K128), transpose_right=True)
    runtime.ext.jf_gemm.assert_not_called()
    assert jt.get_jetfire_dispatch_telemetry()["rejects"] == 1
    assert ops._BREAKER.failure_count(0, SM75) == 0


def test_native_availability_reasons_are_device_local(runtime, kernels, monkeypatch):
    left, right = _packed(128, 64), _packed(128, 64)
    runtime.init.side_effect = RuntimeError("driver error")
    jt.triton_block_int8_matmul(left, right, transpose_right=True)
    for _ in range(2):
        assert ops.ensure_jetfire_cuda_loaded(0) is None
    jt.triton_block_int8_matmul(left, right, transpose_right=True)
    monkeypatch.setenv(ops._DISABLE_ENV, "1")
    jt.triton_block_int8_matmul(left, right, transpose_right=True)
    assert runtime.init.call_count == 3
    assert jt.get_jetfire_dispatch_telemetry()["fallback_reasons"] == {
        "native_load_failed": 1, "native_cooldown": 1, "native_not_loaded": 1,
    }


def test_probe_error_keeps_triton_fallback_without_charging_breaker(runtime, kernels, monkeypatch):
    runtime.init.side_effect = RuntimeError("other device failed")
    assert ops.ensure_jetfire_cuda_loaded(1) is None
    monkeypatch.setattr(torch.cuda, "get_device_capability", Mock(side_effect=RuntimeError("probe failed")))
    jt.triton_block_int8_matmul(_packed(128, 64), _packed(64, 128))
    assert ops._BREAKER.failure_count(0, SM75) == 0
    assert jt.get_jetfire_dispatch_telemetry()["fallback_reasons"] == {"native_not_loaded": 1}
    kernels[1].assert_called_once()


def test_rejected_cubin_preserves_triton_dispatch(runtime, kernels, monkeypatch, tmp_path):
    # Exercise the real Python loader through the cpp_load / init_cubin boundary.
    runtime.caps[0] = SM86
    runtime.ext.init_cubin.side_effect = RuntimeError("cuModuleLoad failed: 200")
    cpp = SimpleNamespace(_get_build_directory=lambda *a, **kw: str(tmp_path), load=lambda **kw: runtime.ext)
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", cpp)
    monkeypatch.setattr(ops, "_has_cuda_driver_lib", lambda: True)
    monkeypatch.setattr(ops, "_compile_cubin", lambda *a: tmp_path / "incomplete.cubin")
    monkeypatch.setattr(ops, "_init_cubin", runtime.init_cubin)
    assert ops.ensure_jetfire_cuda_loaded() is None
    assert "cuModuleLoad" in ops._FAILED_REASON
    jt.triton_quantize_block_int8_2d(_tensor(64, 128))
    left, right = _packed(64, 128), _packed(96, 128)
    for _ in range(2):
        jt.triton_block_int8_matmul(left, right, transpose_right=True, dtype=torch.bfloat16)
    assert runtime.ext.init_cubin.call_count == 3
    assert ops._BREAKER.is_open(0, SM86)
    assert not ops.is_jetfire_cuda_loaded() and not ops.is_jetfire_cuda_loaded(DEVICE)
    assert "cuModuleLoad" in ops._FAILED_REASON
    assert kernels[0].call_count == 1 and kernels[1].call_count == 2
    runtime.ext.jf_gemm.assert_not_called()


@pytest.mark.parametrize("cap, dtype", [(SM86, torch.bfloat16), (SM75, torch.float16)])
def test_warm_matmul_only_reads_metadata_and_counts_every_hit(runtime, cap, dtype):
    class NoTensorOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            pytest.fail(f"unexpected tensor operation during dispatch: {func}")

    runtime.caps[0] = cap
    assert ops.ensure_jetfire_cuda_loaded(DEVICE) is runtime.ext
    left, right = _packed(128, 128), _packed(128, 128)
    output = torch.empty(128, 128, dtype=dtype)
    runtime.ext.jf_gemm.return_value = output
    jt._gemm_dispatch.cache_clear()
    with NoTensorOps():
        for _ in range(3):
            assert jt.triton_block_int8_matmul(left, right, dtype=dtype, transpose_right=True) is output
    assert jt._gemm_dispatch.cache_info().hits == 2
    assert sum(jt.get_jetfire_dispatch_telemetry()["tier_hits"].values()) == 3
    runtime.init.assert_called_once()


def test_warm_workers_do_not_wait_for_another_devices_loader(runtime):
    assert ops.ensure_jetfire_cuda_loaded(DEVICE) is runtime.ext
    runtime.ext.jf_gemm.return_value = torch.empty(128, 128)
    packed = _packed(128, 128)
    workers = 4
    start = Barrier(workers)

    def launch():
        start.wait(timeout=5)
        for _ in range(10):
            jt.triton_block_int8_matmul(packed, packed, transpose_right=True)

    with ThreadPoolExecutor(max_workers=workers) as pool, ops._LOCK:
        futures = [pool.submit(launch) for _ in range(workers)]
        for future in futures:
            future.result(timeout=5)
    assert jt.get_jetfire_dispatch_telemetry()["tier_hits"] == {"native_sm75_champion": workers * 10}


def test_cached_shape_still_checks_current_code_pointers(runtime, kernels):
    left, right = _packed(128, 128), _packed(128, 128)
    runtime.ext.jf_gemm.return_value = torch.empty(128, 128)
    jt.triton_block_int8_matmul(left, right, transpose_right=True)
    offset = _tensor(128 * 128 + 1, dtype=torch.int8)[1:].view(128, 128)
    other = jt.PackedBlockInt8Matrix._from_trusted(left.shape, offset, left.scales, "e8m0")
    jt.triton_block_int8_matmul(other, right, transpose_right=True)
    runtime.ext.jf_gemm.assert_called_once()
    kernels[1].assert_called_once()
    assert jt.get_jetfire_dispatch_telemetry()["fallback_reasons"] == {"unaligned_pointer": 1}


def test_compiled_bf16_eligibility_is_traceable_with_dynamic_rows(monkeypatch):
    # Match the 2x65-token stacked adapter shape from test_jetfire_cuda_ext.
    layer = nn.Linear(256, 384, dtype=torch.bfloat16)
    layer._jetfire_codes = torch.empty(384, 256, dtype=torch.int8)
    first = LoRAModule("first", layer, lora_dim=32)
    profile = DeviceProfile(SM86, native_loaded=True)
    monkeypatch.setattr(fused, "_dispatch_profile", lambda device, native_loaded: (profile, False))

    def branch(x, codes):
        if fused._allows_fused_lora(layer, x, codes, "e8m0", first):
            return x + 1
        return x - 1

    compiled = torch.compile(branch, backend="eager", fullgraph=True, dynamic=True)
    for length in (65, 128):
        x = torch.zeros(2, length, 256, dtype=torch.bfloat16)
        codes = torch.empty(((2 * length + 31) // 32) * 32, 256, dtype=torch.int8)
        torch.testing.assert_close(compiled(x, codes), torch.ones_like(x))
        torch.testing.assert_close(compiled(x, codes.t().contiguous().t()), -torch.ones_like(x))


def test_standalone_fused_lora_retains_eligible_k128_forward(runtime):
    runtime.caps[0] = SM86
    assert ops.ensure_jetfire_cuda_loaded(DEVICE) is runtime.ext
    weight = _packed(128, 128, _K128)
    layer = jt.JetfireTritonLinear(weight, mode="bidirectional_int8", stochastic_rounding=True)
    first = LoRAModule("first", layer, lora_dim=16)
    layer._jetfire_adapters = (first,)
    layer.forward_prequantized_lora = Mock()
    x = _tensor(128, 128).zero_()
    packed = _packed(128, 128, _K128)
    result = fused.invoke_jetfire_prequantized(layer, x, packed.codes, packed.scales, _K128)
    assert result is layer.forward_prequantized_lora.return_value
    layer.forward_prequantized_lora.assert_called_once()


@pytest.mark.parametrize("case", [
    "eligible", "swapped", "sm75", "rowwise", "fp32_bias", "fp32_scale", "unaligned",
    "small_m", "adapter_disabled", "prepare_none", "fp16", "sm75_fp16", "unknown_pointer",
])
def test_fused_policy_precedes_dropout_and_preserves_chain(runtime, monkeypatch, case):
    runtime.caps[0] = SM75 if case.startswith("sm75") else SM86
    assert ops.ensure_jetfire_cuda_loaded(DEVICE) is runtime.ext
    layer = nn.Linear(128, 128, bias=case == "fp32_bias")
    first = LoRAModule("first", layer, lora_dim=16, dropout=0.25)
    first.enabled = case != "adapter_disabled"
    rest = Mock()
    layer._jetfire_adapters = (first, rest)
    layer._jetfire_rowwise = case == "rowwise"
    layer._jetfire_input_format = "e8m0"
    layer._jetfire_scale_format = "fp32" if case == "fp32_scale" else "e8m0"
    weight = _packed(128, 128, layer._jetfire_scale_format)
    if case == "swapped":
        layer._jetfire_codes_payload = jt.BlockSwapManagedTensor(weight.codes)
    else:
        layer._jetfire_codes = weight.codes
    length = 16 if case == "small_m" else 64
    x = _tensor(2, length, 128, dtype=torch.float16 if case.endswith("fp16") else torch.bfloat16).zero_()
    packed = _packed(2 * length, 128)
    codes = packed.codes
    if case == "unaligned":
        codes = _tensor(codes.numel() + 1, dtype=torch.int8)[1:].view_as(codes)
    if case == "unknown_pointer":
        monkeypatch.setattr(codes, "data_ptr", Mock(side_effect=RuntimeError("no storage")))
    base = torch.zeros(x.shape, dtype=x.dtype)
    layer._jetfire_prequant_base_forward = Mock(return_value=base)
    layer._jetfire_prequant_fused_lora_forward = Mock(return_value=base)
    prepare = Mock(return_value=None) if case == "prepare_none" else Mock(wraps=first._prepare_fused_epilogue_inputs)
    monkeypatch.setattr(first, "_prepare_fused_epilogue_inputs", prepare)
    # Tensor subclasses can re-enter F.dropout via __torch_function__. Compare
    # the actual RNG consumption against exactly one ordinary CPU dropout.
    with torch.random.fork_rng(devices=[]):
        if first.enabled:
            nn.functional.dropout(torch.ones(2, length, first.lora_dim, dtype=x.dtype), p=first.dropout)
        expected_rng = torch.get_rng_state()

    result = fused.invoke_jetfire_prequantized(layer, x, codes, packed.scales, "e8m0")
    eligible = case in ("eligible", "swapped")
    assert prepare.call_count == int(eligible or case == "prepare_none")
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert layer._jetfire_prequant_fused_lora_forward.call_count == int(eligible)
    assert layer._jetfire_prequant_base_forward.call_count == int(not eligible)
    rest.forward_with_base.assert_called_once()
    assert result is rest.forward_with_base.return_value
