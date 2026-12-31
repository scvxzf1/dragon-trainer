"""Offline Jetfire dispatch. Callers supply device and availability snapshots.

Scale names describe storage (e8m0 or fp32). Set k128 only for paired,
validated K128 groups. Keep packed E8M0 bytes unchanged across backends:
0 is zero and 255 is NaN, including on the Triton and ATen paths.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from sys import float_info
from threading import Lock
from time import monotonic
from typing import Literal, Self, get_args

Capability = tuple[int, int]
Shape = tuple[int, int, int]
Tier = Literal[
    "native_sm86_aligned", "native_sm86_general", "native_sm75_champion",
    "native_sm75_padded", "triton_int8", "aten_fallback", "reject",
]
_OUT_CODES = {"bf16": 0, "fp16": 1, "fp32": 2}
_TORCH_DTYPES = {"torch.bfloat16": "bf16", "torch.float16": "fp16", "torch.float32": "fp32"}
_SCALES = ("e8m0", "fp32")
_DENSE_BACKWARD = "forward_int8_backward_bf16"
_INT8_BACKWARD = "bidirectional_int8"


def _finite_number(value: float) -> bool:
    # Direct bounds also reject bool and integers too large for float conversion.
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def _check_cap(cap: Capability) -> None:
    if type(cap) is not tuple or len(cap) != 2 or any(type(x) is not int or x < 0 for x in cap):
        raise ValueError("cap must be a pair of nonnegative integers")


@dataclass(frozen=True, slots=True)
class DeviceProfile:
    """Use the resolved device's load result. A skipped load has failed_reason=None."""

    cap: Capability
    sm_count: int = 0
    l2_bytes: int = 0
    native_loaded: bool = False
    failed_reason: str | None = None

    def __post_init__(self) -> None:
        _check_cap(self.cap)


@dataclass(frozen=True, slots=True)
class GemmRequest:
    """Logical dimensions before 32x32 packing. Alignment must be confirmed."""

    m: int
    n: int
    k: int
    out_dtype: str = "fp32"
    bias_dtype: str | None = None
    has_lora: bool = False
    lora_rank: int = 0
    left_scale: str = "e8m0"
    right_scale: str = "e8m0"
    mode: str = _INT8_BACKWARD
    k128: bool = False
    transpose_right: bool = True
    ptr_aligned16: bool = False
    transpose_left: bool = False

    @classmethod
    def from_matmul(
        cls, rows: int, columns: int, inner: int, *, dtype: object, bias_dtype: object | None = None,
        left_scale: str, right_scale: str, k128_format: str, mode: str, transpose_left: bool = False,
        transpose_right: bool = False, ptr_aligned16: bool = False, lora_rank: int = 0,
    ) -> Self:
        """Adapt validated matmul metadata. Pass the runtime's _K128 and the linear's actual mode.

        Use post-transpose dimensions. A lone K128 operand (e.g. dX) has
        replicated E8M0 scales and uses ordinary K32 dots.
        """
        if (type(k128_format) is not str or not k128_format or k128_format in _SCALES
                or k128_format in _OUT_CODES or k128_format in _TORCH_DTYPES):
            raise ValueError("k128_format must identify a distinct packed format")
        left_grouped, right_grouped = left_scale == k128_format, right_scale == k128_format
        out = str(dtype)
        bias = None if bias_dtype is None else str(bias_dtype)
        return cls(
            rows, columns, inner, out_dtype=_TORCH_DTYPES.get(out, out),
            bias_dtype=None if bias is None else _TORCH_DTYPES.get(bias, bias),
            left_scale="e8m0" if left_grouped else left_scale, right_scale="e8m0" if right_grouped else right_scale,
            k128=not transpose_left and transpose_right and left_grouped and right_grouped,
            mode=mode, transpose_left=transpose_left, transpose_right=transpose_right,
            ptr_aligned16=ptr_aligned16, has_lora=lora_rank != 0, lora_rank=lora_rank,
        )


@dataclass(frozen=True, slots=True)
class DispatchDecision:
    """Only the padded tier requests allocation. Ratios include bypassed candidates.

    reason is a bounded telemetry key. Promotion warnings require a native
    FP32 intermediate and conversion back to the requested output dtype.
    allow_fused_lora is conditional on the first adapter passing the existing
    non-rowwise and _can_fuse_epilogue_up gates before dropout preparation.
    On SM75 the caller also verifies the U3 contract (rank 1..64 and
    E8M0 right scales, including replicated K128). The tier flag alone
    does not validate the adapter or select a U3 kernel.
    tail_hint is advisory only. It never selects a tier or authorizes a launch.
    """

    tier: Tier
    reason: str
    pad_shape: Shape | None = None
    pad_waste_ratio: float = 1.0
    allow_fused_lora: bool = False
    warnings: tuple[str, ...] = ()
    tail_hint: str | None = None

    def native_out_code(self, request: GemmRequest) -> int:
        """Return jf_gemm's output code, including the SM75 intermediate."""
        if not self.tier.startswith("native_"):
            raise ValueError("native output code requires a native decision")
        dtype = "fp32" if "promote_output_bf16_to_fp32" in self.warnings else request.out_dtype
        return _OUT_CODES[dtype]


def _round_up(value: int, tile: int) -> int:
    return (value + tile - 1) // tile * tile


def _fits_offsets(m: int, n: int, k: int, *, padded_shape: Shape | None = None) -> bool:
    # jf_gemm_internal allocates only M output rows, even when SM75 pads A.
    if padded_shape is not None:
        mp, np, kp = padded_shape
        output = m * np
    else:
        mp, np, kp = _round_up(m, 32), _round_up(n, 32), _round_up(k, 32)
        output = m * n
    return max(mp * kp, np * kp, output) <= 2**31 - 1


def _invalid_request(cap: Capability, req: GemmRequest, stochastic_rounding: bool) -> str | None:
    if req.mode not in (_INT8_BACKWARD, _DENSE_BACKWARD):
        return "unsupported_mode"
    if req.mode == _DENSE_BACKWARD and cap < (8, 0):
        return "bf16_backward_requires_sm80"
    if req.left_scale not in _SCALES or req.right_scale not in _SCALES:
        return "unsupported_scale"
    if req.out_dtype not in _OUT_CODES or (req.bias_dtype is not None and req.bias_dtype not in _OUT_CODES):
        return "unsupported_dtype"
    if any(type(dim) is not int or dim < 0 for dim in (req.m, req.n, req.k)):
        return "invalid_shape"
    if type(req.lora_rank) is not int or req.lora_rank < 0 or req.has_lora != (req.lora_rank > 0):
        return "invalid_lora_rank"
    if req.k128:
        if req.k % 128:
            return "k128_requires_multiple_of_128"
        if stochastic_rounding:
            return "k128_stochastic_rounding"
        if req.transpose_left or not req.transpose_right or req.left_scale != "e8m0" or req.right_scale != "e8m0":
            return "k128_layout_mismatch"
    return None


def _fallback(
    req: GemmRequest, reason: str, triton_blocker: str | None, ratio: float = 1.0,
) -> DispatchDecision:
    warnings = ("preserve_e8m0_255_nan",) if "e8m0" in (req.left_scale, req.right_scale) else ()
    if triton_blocker is None:
        return DispatchDecision("triton_int8", reason, pad_waste_ratio=ratio, warnings=warnings)
    return DispatchDecision(
        "aten_fallback", triton_blocker, pad_waste_ratio=ratio, warnings=(reason, *warnings),
    )


def _aligned_tail_hint(profile: DeviceProfile, req: GemmRequest) -> str | None:
    """Wave 9 candidates for validated, aligned native K32 requests only."""
    sms = profile.sm_count
    if type(sms) is not int or sms <= 0 or req.k128 or req.left_scale != "e8m0" or req.right_scale != "e8m0":
        return None
    grid_128 = ((req.m + 127) // 128) * (req.n // 128)
    if profile.cap == (7, 5):
        # The 128-thread BM64 candidate has no fused LoRA epilogue.
        return "sm75_bm64_n128" if not req.has_lora and grid_128 < sms else None
    if profile.cap != (8, 6) or req.k < 128:
        return None
    wave = 2 * sms
    if not req.has_lora:
        # The experimental BM64 epilogue does not add bias.
        return "sm86_bm64_n128_2stage" if req.bias_dtype is None and grid_128 < wave else None
    if not req.transpose_right or req.lora_rank > 64:
        return None
    if grid_128 < wave:
        return "sm86_lora_tail_bn64_full"
    # Keep the complete waves intact. Match the host's deep-K quarter-wave rule.
    if req.k >= 4096 and 0 < grid_128 % wave <= sms // 2:
        return "sm86_lora_tail_bn64_split"
    return None


def recommend_tail_kernel(profile: DeviceProfile, request: GemmRequest) -> str | None:
    """Query the hint with default eligibility checks, without probing a device.

    With dispatch overrides, read the returned decision's tail_hint directly.
    """
    return decide_dispatch(profile, request).tail_hint


def _sm75_dispatch(
    profile: DeviceProfile, req: GemmRequest, mp: int, aligned: bool, max_pad_waste: float, triton_blocker: str | None,
) -> DispatchDecision:
    shape = None
    ratio = 1.0
    if not aligned:
        # M already has 32-row packing and only needs a lower bound of 128.
        shape = (max(128, mp), _round_up(req.n, 128), _round_up(req.k, 64))
        ratio = (shape[0] * shape[1] * shape[2]) / (req.m * req.n * req.k)
        if ratio > max_pad_waste:
            return _fallback(req, "pad_waste_exceeded", triton_blocker, ratio)
        if not _fits_offsets(req.m, req.n, req.k, padded_shape=shape):
            return _fallback(req, "padded_offset_overflow", triton_blocker, ratio)
    if not req.ptr_aligned16:
        return _fallback(req, "unaligned_pointer", triton_blocker, ratio)

    warnings = ()
    if req.out_dtype == "bf16":
        warnings += ("promote_output_bf16_to_fp32",)
    if req.bias_dtype == "bf16":
        warnings += ("promote_bias_bf16_to_fp32",)
    if shape is not None:
        # Keep padded U3 fusion disabled pending a T10 benchmark of the full path.
        return DispatchDecision("native_sm75_padded", "pad_within_budget", shape, ratio, warnings=warnings)
    return DispatchDecision(
        "native_sm75_champion", "sm75_aligned", warnings=warnings,
        allow_fused_lora=req.has_lora and req.transpose_right and not warnings,
        tail_hint=_aligned_tail_hint(profile, req),
    )


def decide_dispatch(
    profile: DeviceProfile,
    request: GemmRequest,
    *,
    max_pad_waste: float = 2.0,
    stochastic_rounding: bool = False,
    check_finite: bool = False,
    triton_available: bool = True,
    triton_preserves_e8m0_nan: bool = True,
    native_in_cooldown: bool = False,
) -> DispatchDecision:
    """Select a tier without probing hardware or mutating state.

    Pass breaker.is_open(device_idx, profile.cap) as native_in_cooldown.
    check_finite and stochastic_rounding describe this quantization only.
    Do not forward a backward-only rounding flag to a K128 forward.
    Disable triton_preserves_e8m0_nan for kernels that cannot decode 255
    as NaN. ATen must use the reference decoder for those operands.
    Record the result before acting on a rejection. A padding budget of 2.0
    allows at most twice the logical M*N*K work, including packed tail rows.
    """
    cap = profile.cap
    invalid = _invalid_request(cap, request, stochastic_rounding)
    if invalid:
        return DispatchDecision("reject", invalid)
    if not _finite_number(max_pad_waste) or max_pad_waste < 0:
        raise ValueError("max_pad_waste must be finite and nonnegative")
    m, n, k = request.m, request.n, request.k
    if not _fits_offsets(m, n, k):
        return DispatchDecision("reject", "offset_overflow")
    if not (m and n and k):
        return DispatchDecision("aten_fallback", "empty_gemm")

    triton_blocker = None
    if not triton_available:
        triton_blocker = "triton_unavailable"
    elif not triton_preserves_e8m0_nan and "e8m0" in (request.left_scale, request.right_scale):
        triton_blocker = "triton_e8m0_255_unsupported"
    if check_finite:
        if triton_blocker is not None:
            return DispatchDecision("reject", "check_finite_requires_triton")
        return _fallback(request, "check_finite", triton_blocker)
    if request.transpose_left:
        return _fallback(request, "transpose_left", triton_blocker)
    if native_in_cooldown:
        return _fallback(request, "native_cooldown", triton_blocker)
    if not profile.native_loaded:
        reason = "native_load_failed" if profile.failed_reason is not None else "native_not_loaded"
        return _fallback(request, reason, triton_blocker)

    mp = _round_up(m, 32)
    aligned = mp >= 128 and n % 128 == 0 and k % 64 == 0
    if cap >= (8, 0):
        if (
            cap == (8, 6) and aligned and request.ptr_aligned16
            and request.out_dtype == "bf16" and request.bias_dtype in (None, "bf16")
            and request.left_scale == request.right_scale == "e8m0"
        ):
            return DispatchDecision(
                "native_sm86_aligned", "sm86_aligned",
                allow_fused_lora=request.has_lora and request.transpose_right,
                tail_hint=_aligned_tail_hint(profile, request),
            )
        # General SM86 and SM89 prequantized LoRA need separate benchmarks
        # before enabling fusion. Direct BF16 has its own existing route.
        return DispatchDecision("native_sm86_general", "sm80_plus_general")
    if cap == (7, 5):
        return _sm75_dispatch(profile, request, mp, aligned, max_pad_waste, triton_blocker)
    return _fallback(request, "unsupported_native_cap", triton_blocker)


def _device_key(device_idx: int, cap: Capability) -> tuple[int, Capability]:
    if type(device_idx) is not int or device_idx < 0:
        raise ValueError("device_idx must be a resolved nonnegative CUDA index")
    _check_cap(cap)
    return device_idx, cap


class AdaptiveCircuitBreaker:
    """Count actual native failures only, never skips, cached misses or request rejections.

    Pass the resolved _cuda_device_index and its capability. Reset that pair on success.
    """

    def __init__(
        self, failure_threshold: int = 3, cooldown_s: float = 30.0, *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if type(failure_threshold) is not int or failure_threshold < 1:
            raise ValueError("failure_threshold must be a positive integer")
        if not _finite_number(cooldown_s) or cooldown_s <= 0:
            raise ValueError("cooldown_s must be finite and positive")
        self._threshold = failure_threshold
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._last_now = float("-inf")
        self._lock = Lock()
        self._failures: dict[tuple[int, Capability], tuple[int, float | None]] = {}

    def _now(self) -> float:
        # Called under the lock. A regressing sample cannot backdate a new cooldown.
        now = self._clock()
        if not _finite_number(now):
            raise ValueError("clock must return finite seconds")
        self._last_now = max(self._last_now, now)
        return self._last_now

    def _state(self, key: tuple[int, Capability], now: float) -> tuple[int, float | None]:
        count, until = self._failures.get(key, (0, None))
        if until is not None and now >= until:
            del self._failures[key]
            return 0, None
        return count, until

    def record_failure(self, device_idx: int, cap: Capability) -> None:
        key = _device_key(device_idx, cap)
        with self._lock:
            now = self._now()
            count, until = self._state(key, now)
            count += 1
            # Concurrent failures during cooldown must not keep pushing expiry back.
            if count >= self._threshold and until is None:
                until = now + self._cooldown_s
                if not _finite_number(until) or until <= now:
                    raise ValueError("cooldown deadline must be finite and after clock time")
            self._failures[key] = count, until

    def is_open(self, device_idx: int, cap: Capability) -> bool:
        """True means the native backend is cooling down."""
        with self._lock:
            return self._state(_device_key(device_idx, cap), self._now())[1] is not None

    def failure_count(self, device_idx: int, cap: Capability) -> int:
        with self._lock:
            return self._state(_device_key(device_idx, cap), self._now())[0]

    def reset(self, device_idx: int | None = None, cap: Capability | None = None) -> None:
        """Clear one device/capability pair, or all pairs when called without arguments."""
        with self._lock:
            if device_idx is None and cap is None:
                self._failures.clear()
            elif device_idx is None or cap is None:
                raise ValueError("reset requires both device_idx and cap")
            else:
                self._failures.pop(_device_key(device_idx, cap), None)


class DispatchTelemetry:
    """Thread-safe counters. Never use raw compiler exceptions as aggregation keys."""

    _TIERS = frozenset(get_args(Tier))
    _REASONS = frozenset((
        "check_finite", "empty_gemm", "native_cooldown", "native_load_failed", "native_not_loaded",
        "pad_waste_exceeded", "padded_offset_overflow", "transpose_left", "triton_e8m0_255_unsupported",
        "triton_unavailable", "unaligned_pointer", "unsupported_native_cap",
    ))

    def __init__(self) -> None:
        self._lock = Lock()
        self._tier_hits: Counter[str] = Counter()
        self._fallback_reasons: Counter[str] = Counter()
        self._max_pad_waste_ratio = 0.0
        self._rejects = 0

    def record(self, decision: DispatchDecision) -> None:
        if type(decision.tier) is not str or decision.tier not in self._TIERS:
            raise ValueError("unknown dispatch tier")
        if type(decision.reason) is not str:
            raise ValueError("dispatch reason must be a string")
        ratio = decision.pad_waste_ratio
        if not _finite_number(ratio) or ratio < 0:
            raise ValueError("pad_waste_ratio must be finite and nonnegative")
        with self._lock:
            self._tier_hits[decision.tier] += 1
            if decision.tier == "reject":
                self._rejects += 1
            elif decision.tier in ("triton_int8", "aten_fallback"):
                reason = decision.reason if decision.reason in self._REASONS else "other"
                self._fallback_reasons[reason] += 1
            self._max_pad_waste_ratio = max(self._max_pad_waste_ratio, ratio)

    def summary(self) -> dict[str, object]:
        with self._lock:
            return {
                "tier_hits": dict(self._tier_hits),
                "fallback_reasons": dict(self._fallback_reasons),
                "max_pad_waste_ratio": self._max_pad_waste_ratio,
                "rejects": self._rejects,
            }
