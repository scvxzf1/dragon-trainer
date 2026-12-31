"""Process-local Jetfire summaries. Never import a backend or probe a CUDA device."""

from __future__ import annotations

import json
import logging
import sys
from contextlib import suppress
from itertools import islice

logger = logging.getLogger(__name__)
_DX_COUNTERS = ("hits", "misses", "bypasses", "evictions", "bytes_saved_est")
# jf_dispatch_stats(int device = -1) returns cumulative host counters by kernel.
# -1 aggregates all devices in this process. Only these keys contribute to native_hits.
NATIVE_DISPATCH_KEYS = (
    "sm75_t", "sm75_u3", "sm75_bm64", "sm75_general",
    "sm86_s12", "sm86_k128", "sm86_lora", "sm86_tail_split",
    "sm86_bm64_2stage", "sm86_lora_bn64", "sm80_general", "lora_up_fallback",
)


def _counter(value) -> int:
    # Never coerce arbitrary objects: even int(tensor) can synchronize a device.
    return value if type(value) is int and 0 <= value < 2**64 else 0


def _counts(values) -> dict[str, int]:
    if type(values) is not dict:
        return {}
    return {
        key: _counter(value)
        for key, value in islice(values.items(), 16)
        if type(key) is str and len(key) <= 48 and key.isascii() and key.isidentifier()
    }


def _dispatch_summary(raw) -> dict:
    if type(raw) is not dict or raw.get("available") is False or type(raw.get("tier_hits")) is not dict:
        return {"available": False}
    tiers = _counts(raw["tier_hits"])
    reasons = _counts(raw.get("fallback_reasons"))
    peak = raw.get("max_pad_waste_ratio")
    return {
        "available": True,
        "tier_hits": tiers,
        "fallback_reasons": reasons,
        # DispatchTelemetry records one reason for each Triton or ATen fallback.
        "fallback_count": sum(reasons.values()) if reasons else (
            tiers.get("triton_int8", 0) + tiers.get("aten_fallback", 0)
        ),
        "rejects": _counter(raw.get("rejects")),
        "max_pad_waste_ratio": peak if type(peak) in (int, float) and 0 <= peak <= sys.float_info.max else 0.0,
    }


def _dx_summary(raw) -> dict:
    if type(raw) is not dict or raw.get("available") is False:
        return {"available": False}
    if type(raw.get("hits")) is not int or type(raw.get("misses")) is not int:
        return {"available": False}
    counts = {key: _counter(raw.get(key)) for key in _DX_COUNTERS}
    lookups = counts["hits"] + counts["misses"]
    return {
        "available": True,
        **counts,
        "bytes_live": _counter(raw.get("bytes_live")),
        "bytes_saved_mib": counts["bytes_saved_est"] / (1024 * 1024),
        "hit_rate": counts["hits"] / lookups if lookups else 0.0,
    }


def sanitize_telemetry_for_json(snapshot) -> dict:
    """Whitelist scalar fields and bounded counter maps, dropping arbitrary payloads."""
    if type(snapshot) is not dict:
        snapshot = {}
    breaker = snapshot.get("breaker_open")
    result = {
        "dispatch": _dispatch_summary(snapshot.get("dispatch")),
        "breaker_open": breaker if type(breaker) is bool else None,
        "dx_cache": _dx_summary(snapshot.get("dx_cache")),
    }
    if type(snapshot.get("native_dispatch")) is dict:
        native = _counts(snapshot["native_dispatch"])
        result["native_dispatch"] = native
        # Python dispatch and native launches can describe the same operation.
        result["native_hits"] = sum(native.get(key, 0) for key in NATIVE_DISPATCH_KEYS)
    return result


def collect_jetfire_runtime_telemetry(*, include_dx_cache=True, include_native_dispatch: bool = True) -> dict:
    """Read detached host counters independently, including all devices in this process."""
    triton = sys.modules.get(f"{__package__}.jetfire_triton")
    ops = sys.modules.get(f"{__package__}._jetfire_cuda_ops")
    snapshot = {}
    if triton is not None:
        with suppress(Exception):
            snapshot["dispatch"] = triton.get_jetfire_dispatch_telemetry()
    if ops is not None:
        # Historical native_cooldown counts cannot tell whether cooldown expired.
        with suppress(Exception):
            snapshot["breaker_open"] = any(
                ops._BREAKER.is_open(idx, cap) for idx, cap in tuple(ops._FAILED_DEVICES)
            )
        if include_native_dispatch:
            with suppress(Exception):
                snapshot["native_dispatch"] = ops.get_native_dispatch_stats()
        if include_dx_cache:
            with suppress(Exception):
                ext = ops._EXT_MODULE
                if ext is not None:
                    snapshot["dx_cache"] = ext.jf_dx_transpose_cache_stats()
    return sanitize_telemetry_for_json(snapshot)


def compute_telemetry_delta(prev, curr) -> dict:
    """Restart each source independently. Keep live bytes, peak and breaker as gauges."""
    previous = sanitize_telemetry_for_json(prev)
    result = sanitize_telemetry_for_json(curr)

    before, after = previous["dispatch"], result["dispatch"]
    if before["available"] and after["available"]:
        fields = ("tier_hits", "fallback_reasons")
        reset = after["rejects"] < before["rejects"] or any(
            after[field].get(key, 0) < count
            for field in fields for key, count in before[field].items()
        )
        if not reset:
            for field in fields:
                for key in after[field]:
                    after[field][key] -= before[field].get(key, 0)
            after["rejects"] -= before["rejects"]
    prior_native = previous.get("native_dispatch", {})
    native = result.get("native_dispatch", {})
    for key in native:
        native[key] = max(0, native[key] - prior_native.get(key, 0))
    if "native_dispatch" in result:
        result["native_hits"] = sum(native.get(key, 0) for key in NATIVE_DISPATCH_KEYS)
    before, after = previous["dx_cache"], result["dx_cache"]
    # The extension clears all counters together. Mixing pre- and post-reset
    # denominators would skew the hit rate even if only one counter fell.
    if before["available"] and after["available"] and all(after[k] >= before[k] for k in _DX_COUNTERS):
        for key in _DX_COUNTERS:
            after[key] -= before[key]
    # Recompute derived values from interval counts, especially the hit rate.
    return sanitize_telemetry_for_json(result)


def format_jetfire_telemetry_line(snapshot) -> str:
    """Format one compact line for an epoch snapshot or an interval delta."""
    data = sanitize_telemetry_for_json(snapshot)
    dispatch, dx = data["dispatch"], data["dx_cache"]
    breaker = {True: "open", False: "closed", None: "unknown"}[data["breaker_open"]]
    tiers = ",".join(f"{k}={v}" for k, v in sorted(dispatch.get("tier_hits", {}).items()))
    summary = (
        f"[Jetfire] 分派 tiers={tiers or '-'} fallback_count={dispatch.get('fallback_count', 'n/a')} "
        f"rejects={dispatch.get('rejects', 'n/a')} 熔断 breaker={breaker}"
    )
    if dx["available"]:
        summary += (
            f" dX hits={dx['hits']} misses={dx['misses']} bypasses={dx['bypasses']} "
            f"evictions={dx['evictions']} bytes_saved_mib={dx['bytes_saved_mib']:.2f} "
            f"hit_rate={dx['hit_rate']:.1%}"
        )
    else:
        summary += " dX=n/a"
    native = data.get("native_dispatch")
    if native and data["native_hits"] > 0:
        details = ",".join(f"{key}={native[key]}" for key in NATIVE_DISPATCH_KEYS if native.get(key))
        summary += f" native={data['native_hits']}({details})"
    return summary


def report_jetfire_telemetry(metadata: dict, global_step: int, progress_sink=None) -> None:
    """Share one cumulative snapshot across the epoch log and subsequent checkpoints."""
    try:
        snapshot = collect_jetfire_runtime_telemetry()
        # A step checkpoint can carry the last completed epoch's snapshot.
        metadata["ss_jetfire_telemetry"] = json.dumps(
            {"global_step": global_step, **snapshot}, allow_nan=False, separators=(",", ":")
        )
        logger.info("%s step=%d", format_jetfire_telemetry_line(snapshot), global_step)
        # ProgressSink.log would create a duplicate step. Only use a public emitter.
        emit = getattr(progress_sink, "emit", None)
        if callable(emit):
            emit("jetfire_telemetry", global_step=global_step, **snapshot)
    except Exception:
        logger.debug("Jetfire telemetry reporting failed", exc_info=True)
