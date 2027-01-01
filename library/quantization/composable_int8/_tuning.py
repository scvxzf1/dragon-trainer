"""Per-device, per-shape tuning shared by the Triton and TileLang launchers."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import statistics
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import triton
from torch import Tensor

_DEFAULT = "/mnt/nvme512-nv2/sm86_composable_int8_20270101/bench"  # guard-ok: user-specified SM86 cache default
_LOG = logging.getLogger(__name__)
Config = tuple[int, ...]
_WINNERS: dict[tuple, Config] = {}


def bucket_m(m: int) -> int:
    """Cache granularity only. Never round the launch grid or tensor dimensions."""
    if m <= 1024:
        return max(64, triton.next_power_of_2(m))
    return ((m + 511) // 512) * 512


def tuning_shape(m: int, h: int = 0) -> tuple[int, int | None]:
    """Share rowwise tiles across rotations, keeping exact signatures opt-in."""
    if os.environ.get("SM86_COMP_TUNE_EXACT") == "1":
        return m, h
    return bucket_m(m), None


def _fits_sm86(key: tuple, cfg: Config) -> bool:
    return _fits_sm(86, key, cfg)


def _fits_sm(sm: int, key: tuple, cfg: Config) -> bool:
    """Lower bound for the staged INT8 operands, before compiler layout overhead."""
    bm, bn, bk = cfg[:3]
    stages = cfg[3] if key[0] == "tilelang" else cfg[4]
    if key[:2] == ("triton_groupwise", "dx"):
        bk = 64  # _group_dx uses a fixed reduction tile regardless of group size.
    limit = 64 * 1024 if sm == 75 else 100 * 1024
    return (bm + bn) * bk * stages <= limit


@lru_cache
def _hardware(device: torch.device) -> tuple[str, int, int]:
    props = torch.cuda.get_device_properties(device)
    return props.name, props.major * 10 + props.minor, props.multi_processor_count


def _read(path: Path) -> Config:
    try:
        return tuple(json.loads(path.read_text())["winner"])
    except (OSError, KeyError, TypeError, ValueError):
        return ()


def _write(path: Path, data: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            json.dump(data, f, indent=2)
        os.replace(f.name, path)
    except OSError as exc:
        _LOG.warning("Cannot persist INT8 tune result at %s: %s", path, exc)


def _time(launch: Callable[[], None]) -> float:
    launch()  # Include neither compilation nor module loading.
    launch()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
    events[0].record()
    for event in events[1:]:
        launch()
        event.record()
    events[-1].synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))


def tune(x: Tensor, key: tuple, candidates: Sequence[Config], launch: Callable[[Config], None],
         cache_dir: str | None, *, out_dtype: str = "bf16") -> None:
    """Time into a caller-owned output. Always replay the winner on the current stream."""
    root = cache_dir or os.environ.get("SM86_COMP_CACHE_DIR", _DEFAULT)
    hardware = _hardware(x.device)
    signature = (2, hardware, triton.__version__, torch.__version__, str(x.dtype), out_dtype, *key)
    locator = (root, signature)
    winner = _WINNERS.get(locator)
    if winner is not None:
        try:
            launch(winner)
            return
        except triton.OutOfResources as exc:
            # A different epilogue can exhaust resources even with the same K loop.
            _WINNERS.pop(locator, None)
            _LOG.warning("INT8 shared tile failed, retuning %s: %s", winner, exc)
    if hardware[1] in (75, 86):
        candidates = [cfg for cfg in candidates if _fits_sm(hardware[1], key, cfg)]
    digest = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:24]
    path = Path(root) / f"composable-{digest}.json"
    cached = _read(path) if winner is None else ()
    if cached in candidates:
        try:
            launch(cached)
        except (RuntimeError, triton.TritonError) as exc:
            _LOG.warning("INT8 cached tile failed, retuning %s: %s", cached, exc)
        else:
            _WINNERS[locator] = cached
            return
    times, failed = {}, {}
    for cfg in candidates:
        try:
            times[cfg] = _time(lambda: launch(cfg))
        except (triton.TritonError, RuntimeError, ValueError, AssertionError) as exc:
            # Compilers and launchers use different exceptions for excessive
            # dynamic shared memory. Never mask a poisoned CUDA context.
            if any(s in str(exc).lower() for s in ("illegal memory", "device-side assert", "misaligned address")):
                raise
            failed[str(cfg)] = f"{type(exc).__name__}: {exc}"[:500]
    if not times:
        raise RuntimeError(f"No viable INT8 tile for {key}: {list(failed.items())[:3]}")
    best = min(times, key=times.get)
    launch(best)
    _WINNERS[locator] = best
    _write(path, dict(key=signature, winner=best, ms={str(c): v for c, v in times.items()}, failed=failed))


def check_inputs(x: Tensor, w: Tensor, *extras: Tensor | None, wt_mode: str, dgrad: bool,
                 dense: bool = False) -> tuple[int, int, int]:
    """Return GEMM M, output width, reduction width. W is the *selected* physical layout."""
    if wt_mode not in ("none", "prepacked"):
        raise ValueError("wt_mode must be none or prepacked")
    if x.ndim != 2 or w.ndim != 2 or w.dtype != torch.int8:
        raise ValueError("expected matrices with an INT8 weight")
    if not (x.is_floating_point() if dense else x.dtype == torch.int8):
        raise TypeError("invalid activation dtype")
    if any(t.device != x.device or not t.is_contiguous() for t in (x, w, *extras) if t is not None):
        raise ValueError("all inputs must be contiguous on the same device")
    n, k = w.shape[::-1] if dgrad and wt_mode == "none" else w.shape
    if k != x.size(1) or min(k, n) < 1:
        raise ValueError("incompatible reduction width or empty weight")
    return x.size(0), n, k


def check_scales(sx: Tensor, sw: Tensor | None, bias: Tensor | None, m: int, n: int) -> None:
    if sx.shape != (m,) or (sw is not None and sw.shape != (n,)):
        raise ValueError("invalid rowwise scale dimensions")
    if bias is not None and bias.shape != (n,):
        raise ValueError("invalid bias dimensions")
