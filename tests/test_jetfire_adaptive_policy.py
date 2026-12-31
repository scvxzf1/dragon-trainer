"""CPU-only contract tests for Jetfire tier selection and recovery."""

import importlib.util
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from threading import Barrier

import pytest

# Skip the quantization package initializer and its optional runtime imports.
_PATH = Path(__file__).resolve().parents[1] / "library/quantization/jetfire_adaptive_policy.py"
_SPEC = importlib.util.spec_from_file_location("jetfire_adaptive_policy", _PATH)
assert _SPEC and _SPEC.loader
policy = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(policy)

SM75 = policy.DeviceProfile((7, 5), 40, 4 << 20, True, None)
SM86 = policy.DeviceProfile((8, 6), 82, 6 << 20, True, None)
ALIGNED = policy.GemmRequest(128, 128, 64, out_dtype="bf16", ptr_aligned16=True)
TINY = replace(ALIGNED, m=1, n=64, k=32)
DENSE = "forward_int8_backward_bf16"
BAD_NUMBERS = (math.nan, math.inf, -math.inf, -1, True, False)


def test_immutable_snapshots_and_repeatability():
    decision = policy.decide_dispatch(SM86, ALIGNED)
    assert decision == policy.decide_dispatch(SM86, ALIGNED)
    for obj, field in ((SM86, "native_loaded"), (ALIGNED, "k"), (decision, "tier")):
        with pytest.raises(FrozenInstanceError, match=field):
            setattr(obj, field, None)


@pytest.mark.parametrize(
    "cap, changes, tier",
    [
        ((8, 6), {}, "native_sm86_aligned"),
        ((8, 6), {"m": 97, "bias_dtype": "bf16", "mode": DENSE}, "native_sm86_aligned"),
        ((8, 6), {"m": 96}, "native_sm86_general"),
        ((8, 6), {"n": 127}, "native_sm86_general"),
        ((8, 6), {"k": 63}, "native_sm86_general"),
        ((8, 6), {"ptr_aligned16": False}, "native_sm86_general"),
        ((8, 6), {"out_dtype": "fp16"}, "native_sm86_general"),
        ((8, 6), {"bias_dtype": "fp32"}, "native_sm86_general"),
        ((8, 6), {"left_scale": "fp32"}, "native_sm86_general"),
        ((8, 6), {"right_scale": "fp32"}, "native_sm86_general"),
        ((8, 0), {}, "native_sm86_general"),
        ((9, 0), {}, "native_sm86_general"),
        ((7, 5), {"m": 97}, "native_sm75_champion"),
        ((7, 5), {"m": 96}, "native_sm75_padded"),
        ((7, 5), {"ptr_aligned16": False}, "triton_int8"),
        ((7, 0), {}, "triton_int8"),
    ],
)
def test_tier_boundaries(cap, changes, tier):
    device = replace(SM86, cap=cap)
    decision = policy.decide_dispatch(device, replace(ALIGNED, **changes))
    assert decision.tier == tier
    assert decision.reason
    assert not decision.allow_fused_lora


@pytest.mark.parametrize("out_dtype", ["bf16", "fp16", "fp32"])
@pytest.mark.parametrize("n, tier", [(128, "native_sm75_champion"), (127, "native_sm75_padded")])
def test_sm75_native_promotion(out_dtype, n, tier):
    req = replace(ALIGNED, n=n, out_dtype=out_dtype, bias_dtype="bf16", right_scale="fp32")
    decision = policy.decide_dispatch(SM75, req)
    assert decision.tier == tier
    assert ("promote_output_bf16_to_fp32" in decision.warnings) == (out_dtype == "bf16")
    assert "promote_bias_bf16_to_fp32" in decision.warnings
    assert req.out_dtype == out_dtype


@pytest.mark.parametrize(
    "device, changes, fused",
    [
        (SM86, {}, True),
        (SM75, {"out_dtype": "fp16"}, True),
        (SM75, {}, False),
        (SM75, {"out_dtype": "fp16", "n": 120}, False),
        (SM86, {"transpose_right": False}, False),
        (SM86, {"ptr_aligned16": False}, False),
        (replace(SM86, native_loaded=False), {}, False),
    ],
)
def test_lora_fusion_only_on_eligible_native_paths(device, changes, fused):
    request = replace(ALIGNED, has_lora=True, lora_rank=16, **changes)
    assert policy.decide_dispatch(device, request).allow_fused_lora is fused


@pytest.mark.parametrize(
    "m, n, k, padded",
    [
        (64, 128, 64, (128, 128, 64)),
        (95, 113, 59, (128, 128, 64)),
        (129, 224, 112, (160, 256, 128)),
        (256, 257, 127, (256, 384, 128)),
    ],
)
def test_padding_shape_ratio_and_inclusive_budget(m, n, k, padded):
    req = replace(ALIGNED, m=m, n=n, k=k)
    expected = math.prod(padded) / (m * n * k)
    result = policy.decide_dispatch(SM75, req)
    assert result.tier == "native_sm75_padded"
    assert result.pad_shape == padded
    assert result.pad_waste_ratio == expected
    assert policy.decide_dispatch(SM75, req, max_pad_waste=expected) == result
    below = policy.decide_dispatch(SM75, req, max_pad_waste=math.nextafter(expected, 0))
    assert (below.tier, below.reason) == ("triton_int8", "pad_waste_exceeded")
    assert below.pad_shape is None
    assert below.pad_waste_ratio == expected


def test_tiny_shape_bypasses_512x_work_even_when_triton_is_missing():
    result = policy.decide_dispatch(SM75, TINY)
    assert (result.tier, result.reason) == ("triton_int8", "pad_waste_exceeded")
    assert result.pad_waste_ratio == 512
    assert result.pad_shape is None
    assert policy.decide_dispatch(SM75, policy.GemmRequest(1, 64, 32)).pad_waste_ratio == 512
    aten = policy.decide_dispatch(SM75, TINY, triton_available=False)
    assert (aten.tier, aten.reason) == ("aten_fallback", "triton_unavailable")
    assert "pad_waste_exceeded" in aten.warnings
    assert aten.pad_shape is None and aten.pad_waste_ratio == 512
    overridden = policy.decide_dispatch(SM75, TINY, max_pad_waste=512)
    assert overridden.pad_shape == (128, 128, 64)


@pytest.mark.parametrize("budget", (*BAD_NUMBERS, 10**400))
def test_invalid_budget_cannot_silently_enable_padding(budget):
    with pytest.raises(ValueError, match="max_pad_waste"):
        policy.decide_dispatch(SM75, TINY, max_pad_waste=budget)


@pytest.mark.parametrize("axis", ["m", "n", "k"])
@pytest.mark.parametrize("value", BAD_NUMBERS)
def test_non_dimensions_cannot_reach_shape_math_or_empty_fast_path(axis, value):
    req = replace(ALIGNED, **{axis: value})
    result = policy.decide_dispatch(SM75, req, native_in_cooldown=True)
    assert (result.tier, result.reason) == ("reject", "invalid_shape")
    assert result.pad_shape is None


def test_zero_budget_and_zero_dimensions_are_distinct():
    padded = replace(ALIGNED, m=64)
    assert policy.decide_dispatch(SM75, padded, max_pad_waste=0).reason == "pad_waste_exceeded"
    assert policy.decide_dispatch(SM75, ALIGNED, max_pad_waste=0).tier == "native_sm75_champion"
    oversized = replace(ALIGNED, m=65536, n=32768, k=0)
    assert policy.decide_dispatch(SM75, oversized).reason == "offset_overflow"


@pytest.mark.parametrize("dim", ["m", "n", "k"])
def test_empty_gemm_no_launch_or_division(dim):
    result = policy.decide_dispatch(SM75, replace(ALIGNED, **{dim: 0}))
    assert (result.tier, result.reason) == ("aten_fallback", "empty_gemm")
    assert result.pad_shape is None


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"mode": "unknown"}, "unsupported_mode"),
        ({"out_dtype": "int8"}, "unsupported_dtype"),
        ({"bias_dtype": "fp64"}, "unsupported_dtype"),
        ({"left_scale": "fp16"}, "unsupported_scale"),
        ({"right_scale": "bogus"}, "unsupported_scale"),
        ({"m": -1}, "invalid_shape"),
        ({"n": 1.5}, "invalid_shape"),
        ({"k": 2**31}, "offset_overflow"),
        ({"has_lora": True, "lora_rank": 0}, "invalid_lora_rank"),
        ({"has_lora": True, "lora_rank": 1.5}, "invalid_lora_rank"),
        ({"k128": True}, "k128_requires_multiple_of_128"),
        ({"k": 128, "k128": True, "left_scale": "fp32"}, "k128_layout_mismatch"),
        ({"k": 128, "k128": True, "right_scale": "fp32"}, "k128_layout_mismatch"),
        ({"k": 128, "k128": True, "transpose_right": False}, "k128_layout_mismatch"),
    ],
)
def test_invalid_inputs_rejected_before_any_backend(changes, reason):
    req = replace(ALIGNED, **changes)
    for device, options in (
        (SM86, {}), (SM75, {"check_finite": True}),
        (replace(SM75, native_loaded=False), {"triton_available": False}),
    ):
        result = policy.decide_dispatch(device, req, **options)
        assert (result.tier, result.reason) == ("reject", reason)
        assert result.pad_shape is None and not result.allow_fused_lora


@pytest.mark.parametrize("cap", [(7, 0), (7, 5), (7, 9)])
def test_dense_backward_never_downgrades_on_pre_ampere(cap):
    req = replace(ALIGNED, mode=DENSE)
    for loaded in (True, False):
        device = replace(SM75, cap=cap, native_loaded=loaded)
        decision = policy.decide_dispatch(device, req, check_finite=True)
        assert (decision.tier, decision.reason) == ("reject", "bf16_backward_requires_sm80")


def test_k128_validated_before_stochastic_or_finite_dispatch():
    req = replace(ALIGNED, k128=True, k=128)
    assert policy.decide_dispatch(SM86, req).tier == "native_sm86_aligned"
    assert policy.decide_dispatch(SM86, req, check_finite=True).tier == "triton_int8"
    denied = policy.decide_dispatch(SM86, req, stochastic_rounding=True, check_finite=True)
    assert (denied.tier, denied.reason) == ("reject", "k128_stochastic_rounding")
    assert policy.decide_dispatch(SM75, ALIGNED, stochastic_rounding=True).tier == "native_sm75_champion"


def test_padded_only_offset_overflow_uses_original_triton_shape():
    req = replace(ALIGNED, m=131072, n=16352)
    decision = policy.decide_dispatch(SM75, req)
    assert (decision.tier, decision.reason) == ("triton_int8", "padded_offset_overflow")
    assert decision.pad_shape is None


def test_offset_limit_distinguishes_packed_codes_from_logical_output():
    # 65535*32768 fits int32 while 65536*32768 does not.
    original = replace(ALIGNED, m=65535, n=32768, k=64)
    assert policy.decide_dispatch(SM86, original).tier == "native_sm86_aligned"
    assert policy.decide_dispatch(SM86, replace(original, m=65536)).reason == "offset_overflow"
    packed = replace(original, n=64, k=32768)
    assert policy.decide_dispatch(SM86, packed).reason == "offset_overflow"


@pytest.mark.parametrize("device", [SM75, SM86])
@pytest.mark.parametrize("scales", [("e8m0", "fp32"), ("fp32", "e8m0"), ("e8m0", "e8m0"), ("fp32", "fp32")])
def test_finite_quantization_requires_triton_and_retains_scale_contract(device, scales):
    req = replace(ALIGNED, left_scale=scales[0], right_scale=scales[1])
    decision = policy.decide_dispatch(device, req, check_finite=True)
    assert (decision.tier, decision.reason) == ("triton_int8", "check_finite")
    assert ("preserve_e8m0_255_nan" in decision.warnings) == ("e8m0" in scales)
    missing = policy.decide_dispatch(device, req, check_finite=True, triton_available=False)
    assert (missing.tier, missing.reason) == ("reject", "check_finite_requires_triton")


def test_native_availability_and_explicit_aten_last_resort():
    for device in (SM75, SM86):
        missing = replace(device, native_loaded=False)
        triton = policy.decide_dispatch(missing, ALIGNED)
        assert (triton.tier, triton.reason) == ("triton_int8", "native_not_loaded")
        failed = replace(missing, failed_reason="driver error")
        assert policy.decide_dispatch(failed, ALIGNED).reason == "native_load_failed"
        aten = policy.decide_dispatch(failed, ALIGNED, triton_available=False)
        assert (aten.tier, aten.reason) == ("aten_fallback", "triton_unavailable")
        assert "native_load_failed" in aten.warnings
        assert "preserve_e8m0_255_nan" in aten.warnings
        native = policy.decide_dispatch(device, ALIGNED, triton_available=False)
        assert native.tier.startswith("native_")


def test_triton_without_nan_sentinel_support_cannot_consume_e8m0():
    device = replace(SM75, native_loaded=False)
    mixed = replace(ALIGNED, left_scale="fp32")
    opts = {"triton_preserves_e8m0_nan": False}
    result = policy.decide_dispatch(device, mixed, **opts)
    assert (result.tier, result.reason) == ("aten_fallback", "triton_e8m0_255_unsupported")
    assert "preserve_e8m0_255_nan" in result.warnings
    assert policy.decide_dispatch(device, mixed, check_finite=True, **opts).tier == "reject"
    fp32 = replace(mixed, right_scale="fp32")
    assert policy.decide_dispatch(device, fp32, **opts).tier == "triton_int8"


def _matmul_request(**changes):
    # The caller supplies the packed-format token. No Jetfire runtime import is needed.
    metadata = dict(
        rows=128, columns=256, inner=128, dtype="torch.bfloat16", left_scale="e8m0",
        right_scale="e8m0", k128_format="grouped-test-format", mode="bidirectional_int8",
        ptr_aligned16=True,
    )
    return policy.GemmRequest.from_matmul(**(metadata | changes))


@pytest.mark.parametrize(
    "profile, dtype, expected_code",
    [(SM86, "torch.bfloat16", 0), (SM75, "torch.bfloat16", 2),
     (SM75, "torch.float16", 1), (SM86, "torch.float32", 2)],
)
def test_jf_gemm_output_code_and_bias_mapping(profile, dtype, expected_code):
    req = _matmul_request(dtype=dtype, bias_dtype="torch.bfloat16", transpose_right=True, lora_rank=16)
    assert (req.m, req.n, req.k) == (128, 256, 128)
    assert req.has_lora and req.lora_rank == 16 and req.bias_dtype == "bf16"
    decision = policy.decide_dispatch(profile, req)
    assert decision.native_out_code(req) == expected_code
    assert ("promote_bias_bf16_to_fp32" in decision.warnings) == (profile == SM75)


def test_packed_formats_and_gradient_transposes_match_matmul():
    grouped = "grouped-test-format"
    forward = _matmul_request(left_scale=grouped, right_scale=grouped, transpose_right=True)
    assert forward.k128 and forward.left_scale == forward.right_scale == "e8m0"
    assert policy.decide_dispatch(SM86, forward).tier == "native_sm86_aligned"
    dx = _matmul_request(left_scale="fp32", right_scale=grouped, inner=96)
    assert not dx.k128 and not dx.transpose_right and dx.right_scale == "e8m0"
    assert policy.decide_dispatch(SM86, dx, stochastic_rounding=True).tier == "native_sm86_general"
    dw = _matmul_request(transpose_left=True, right_scale=grouped)
    for profile in (SM75, SM86):
        result = policy.decide_dispatch(profile, dw)
        assert (result.tier, result.reason) == ("triton_int8", "transpose_left")
        assert not result.allow_fused_lora
        with pytest.raises(ValueError, match="native decision"):
            result.native_out_code(dw)
        aten = policy.decide_dispatch(profile, dw, triton_available=False)
        assert aten.tier == "aten_fallback" and "transpose_left" in aten.warnings


def test_matmul_adapter_cannot_bypass_contract_guards():
    for token in ("e8m0", "fp16", "fp32", "torch.float16", None):
        with pytest.raises(ValueError, match="k128_format"):
            _matmul_request(k128_format=token, left_scale=token)
    for changes, reason in (
        ({"mode": DENSE}, "bf16_backward_requires_sm80"),
        ({"left_scale": "fp16"}, "unsupported_scale"),
        ({"dtype": "torch.int32"}, "unsupported_dtype"),
        ({"bias_dtype": "torch.float64"}, "unsupported_dtype"),
    ):
        result = policy.decide_dispatch(SM75, _matmul_request(**changes))
        assert (result.tier, result.reason) == ("reject", reason)


def test_skipped_load_and_exception_without_message_have_distinct_reasons():
    skipped = replace(SM75, native_loaded=False)
    failed = replace(skipped, failed_reason="")
    assert policy.decide_dispatch(skipped, ALIGNED).reason == "native_not_loaded"
    assert policy.decide_dispatch(failed, ALIGNED).reason == "native_load_failed"
    assert policy.decide_dispatch(failed, ALIGNED, native_in_cooldown=True).reason == "native_cooldown"


def test_device_and_capability_isolation_cooldown_expiry_and_recovery():
    now = 100.0
    breaker = policy.AdaptiveCircuitBreaker(failure_threshold=2, cooldown_s=5, clock=lambda: now)

    def dispatch(idx, device):
        cooling = breaker.is_open(idx, device.cap)
        return policy.decide_dispatch(device, ALIGNED, native_in_cooldown=cooling)

    breaker.record_failure(0, SM75.cap)
    assert breaker.failure_count(0, SM75.cap) == 1
    assert dispatch(0, SM75).tier == "native_sm75_champion"
    breaker.record_failure(0, SM75.cap)
    blocked = dispatch(0, SM75)
    assert (blocked.tier, blocked.reason) == ("triton_int8", "native_cooldown")
    assert dispatch(1, SM86).tier == "native_sm86_aligned"
    assert dispatch(1, SM75).tier == "native_sm75_champion"
    assert dispatch(0, SM86).tier == "native_sm86_aligned"
    now = 104.999
    breaker.record_failure(0, SM75.cap)
    assert breaker.failure_count(0, SM75.cap) == 3
    assert breaker.is_open(0, SM75.cap)
    now = 105.0
    assert dispatch(0, SM75).tier == "native_sm75_champion"
    assert breaker.failure_count(0, SM75.cap) == 0
    breaker.record_failure(0, SM75.cap)
    assert not breaker.is_open(0, SM75.cap)


def test_breaker_expired_state_and_scoped_reset():
    now = 0
    breaker = policy.AdaptiveCircuitBreaker(failure_threshold=1, cooldown_s=2, clock=lambda: now)
    breaker.record_failure(0, SM75.cap)
    breaker.record_failure(1, SM86.cap)
    with pytest.raises(ValueError, match="both device_idx and cap"):
        breaker.reset(0)
    breaker.reset(0, SM75.cap)
    assert not breaker.is_open(0, SM75.cap)
    assert breaker.is_open(1, SM86.cap)
    now = 3
    breaker.record_failure(1, SM86.cap)
    assert breaker.failure_count(1, SM86.cap) == 1
    assert breaker.is_open(1, SM86.cap)
    breaker.reset()
    assert breaker.failure_count(1, SM86.cap) == 0
    assert not breaker.is_open(1, SM86.cap)


@pytest.mark.parametrize("threshold", [0, -1, 0.5, True])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="failure_threshold"):
        policy.AdaptiveCircuitBreaker(failure_threshold=threshold)


@pytest.mark.parametrize("cooldown", [0, -1, math.nan, math.inf, True])
def test_invalid_cooldown(cooldown):
    with pytest.raises(ValueError, match="cooldown_s"):
        policy.AdaptiveCircuitBreaker(cooldown_s=cooldown)


@pytest.mark.parametrize("idx", [False, True, None, -1, 0.0, "cuda:0"])
def test_invalid_device_index_cannot_alias_a_valid_device(idx):
    breaker = policy.AdaptiveCircuitBreaker(failure_threshold=1)
    breaker.record_failure(0, SM75.cap)
    with pytest.raises(ValueError, match="device_idx"):
        breaker.record_failure(idx, SM75.cap)
    with pytest.raises(ValueError, match="device_idx"):
        breaker.reset(idx, SM75.cap)
    assert breaker.failure_count(0, SM75.cap) == 1
    assert breaker.failure_count(1, SM75.cap) == 0


@pytest.mark.parametrize("cap", [(7,), (8, False), (7, -1), (7.0, 5), [7, 5]])
def test_invalid_capability_cannot_create_device_state(cap):
    breaker = policy.AdaptiveCircuitBreaker()
    with pytest.raises(ValueError, match="cap"):
        policy.DeviceProfile(cap)
    with pytest.raises(ValueError, match="cap"):
        breaker.record_failure(0, cap)


def test_clock_rollback_cannot_backdate_deadline_or_reopen_expired_state():
    now = 100.0
    breaker = policy.AdaptiveCircuitBreaker(failure_threshold=2, cooldown_s=5, clock=lambda: now)
    breaker.record_failure(0, SM75.cap)
    now = 20.0
    breaker.record_failure(0, SM75.cap)
    now = 104.0
    assert breaker.is_open(0, SM75.cap)
    now = 105.0
    assert breaker.failure_count(0, SM75.cap) == 0
    now = 10.0
    assert not breaker.is_open(0, SM75.cap)
    breaker.record_failure(1, SM86.cap)
    breaker.record_failure(1, SM86.cap)
    now = 109.0
    assert breaker.is_open(1, SM86.cap)
    now = 110.0
    assert not breaker.is_open(1, SM86.cap)


@pytest.mark.parametrize("bad_time", [math.nan, math.inf, -math.inf, False])
def test_invalid_clock_does_not_poison_recovery(bad_time):
    now = 0.0
    breaker = policy.AdaptiveCircuitBreaker(failure_threshold=1, cooldown_s=1, clock=lambda: now)
    breaker.record_failure(0, SM75.cap)
    now = bad_time
    with pytest.raises(ValueError, match="clock"):
        breaker.record_failure(0, SM75.cap)
    now = 0.5
    assert breaker.failure_count(0, SM75.cap) == 1
    now = 1.0
    assert not breaker.is_open(0, SM75.cap)


def test_unrepresentable_deadline_never_creates_a_stuck_breaker():
    breaker = policy.AdaptiveCircuitBreaker(failure_threshold=1, cooldown_s=1e308, clock=lambda: 1e308)
    with pytest.raises(ValueError, match="deadline"):
        breaker.record_failure(0, SM75.cap)
    assert breaker.failure_count(0, SM75.cap) == 0


def test_concurrent_heterogeneous_failures_snapshots_and_single_device_reset():
    breaker = policy.AdaptiveCircuitBreaker(failure_threshold=2, clock=lambda: 50.0)
    stats = policy.DispatchTelemetry()
    workers, steps = 8, 100
    start = Barrier(workers, timeout=10)

    def record_batch(worker):
        index = worker % 2
        device = (SM75, SM86)[index]
        result = policy.decide_dispatch(device, ALIGNED, native_in_cooldown=True)
        start.wait()
        for step in range(steps):
            breaker.record_failure(index, device.cap)
            stats.record(result)
            if step % 10 == 0:
                snap = stats.summary()
                assert snap["tier_hits"]["triton_int8"] == snap["fallback_reasons"]["native_cooldown"]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(record_batch, range(workers)))
    assert stats.summary()["tier_hits"] == {"triton_int8": workers * steps}
    for index, device in enumerate((SM75, SM86)):
        assert breaker.is_open(index, device.cap)
        assert breaker.failure_count(index, device.cap) == workers * steps // 2
    breaker.reset(0, SM75.cap)
    assert not breaker.is_open(0, SM75.cap)
    assert breaker.is_open(1, SM86.cap)
    assert breaker.failure_count(1, SM86.cap) == workers * steps // 2


def test_telemetry_independent_json_snapshots_include_avoided_work():
    stats = policy.DispatchTelemetry()
    failed = replace(SM86, native_loaded=False, failed_reason="arbitrary compiler stderr")
    for result in (
        policy.decide_dispatch(SM86, ALIGNED),
        policy.decide_dispatch(SM75, replace(ALIGNED, m=64)),
        policy.decide_dispatch(SM75, TINY),
        policy.decide_dispatch(SM75, TINY),
        policy.decide_dispatch(failed, ALIGNED),
        policy.decide_dispatch(failed, ALIGNED, triton_available=False),
        policy.decide_dispatch(SM75, replace(ALIGNED, mode=DENSE)),
    ):
        stats.record(result)
    snapshot = stats.summary()
    assert json.loads(json.dumps(snapshot, allow_nan=False)) == {
        "tier_hits": {
            "native_sm86_aligned": 1, "native_sm75_padded": 1, "triton_int8": 3,
            "aten_fallback": 1, "reject": 1,
        },
        "fallback_reasons": {"pad_waste_exceeded": 2, "native_load_failed": 1, "triton_unavailable": 1},
        "max_pad_waste_ratio": 512.0,
        "rejects": 1,
    }
    snapshot["tier_hits"].clear()
    snapshot["fallback_reasons"].clear()
    assert stats.summary()["tier_hits"]["triton_int8"] == 3
    assert stats.summary()["fallback_reasons"]["pad_waste_exceeded"] == 2


def test_telemetry_cardinality_is_independent_of_shape_and_failure_text():
    stats = policy.DispatchTelemetry()
    for m in range(1, 4097):
        req = replace(TINY, m=m)
        stats.record(policy.decide_dispatch(SM75, req))
        stats.record(policy.decide_dispatch(replace(SM86, native_loaded=False, failed_reason=str(m)), req))
        stats.record(policy.DispatchDecision("aten_fallback", f"external failure for shape {m}"))
    snapshot = json.loads(json.dumps(stats.summary(), allow_nan=False))
    assert snapshot["tier_hits"] == {"triton_int8": 8192, "aten_fallback": 4096}
    assert snapshot["fallback_reasons"] == {
        "pad_waste_exceeded": 4096, "native_load_failed": 4096, "other": 4096,
    }
    assert snapshot["max_pad_waste_ratio"] == 512.0


def test_malformed_telemetry_never_partially_updates_counters():
    stats = policy.DispatchTelemetry()
    original = stats.summary()
    with pytest.raises(ValueError, match="unknown dispatch tier"):
        stats.record(policy.DispatchDecision("unknown", "bad_tier"))
    with pytest.raises(ValueError, match="dispatch reason"):
        stats.record(policy.DispatchDecision("triton_int8", []))
    for ratio in BAD_NUMBERS:
        with pytest.raises(ValueError, match="pad_waste_ratio"):
            stats.record(policy.DispatchDecision("triton_int8", "check_finite", pad_waste_ratio=ratio))
    assert stats.summary() == original
    json.dumps(stats.summary(), allow_nan=False)
