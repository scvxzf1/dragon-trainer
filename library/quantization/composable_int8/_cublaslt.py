"""Opt-in CUDA 13 cuBLASLt TN heuristic probe. No library load at import time."""
from __future__ import annotations

import ctypes as ct
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import Tensor

from ._tuning import _time, check_inputs, check_scales

_P, _I, _U, _Z = ct.c_void_p, ct.c_int, ct.c_uint64, ct.c_size_t
_F32, _I8, _I32, _BF16 = 0, 3, 10, 14
_COMPUTE_I32, _COMPUTE_F32 = 72, 68


class _Result(ct.Structure):
    _fields_ = [("algo", _U * 8), ("workspace", _Z), ("state", _I),
                ("waves", ct.c_float), ("reserved", _I * 4)]


def _load() -> ct.CDLL:
    libdir = Path(torch.__file__).resolve().parents[1] / "nvidia/cu13/lib"
    for name in ("libcublasLt.so.13", libdir / "libcublasLt.so.13", "libcublasLt.so"):
        try:
            lib = ct.CDLL(str(name))
            break
        except OSError:
            continue
    else:
        raise OSError("libcublasLt.so not found")
    lib.cublasLtGetVersion.argtypes = []
    lib.cublasLtGetVersion.restype = _Z
    version = lib.cublasLtGetVersion()
    if not 130000 <= version < 140000 or ct.sizeof(_Result) != 96:
        raise RuntimeError(f"unsupported cuBLASLt ABI (version {version})")
    signatures = {
        "Create": [_P], "MatmulDescCreate": [_P, _I, _I], "MatmulPreferenceCreate": [_P],
        "MatrixLayoutCreate": [_P, _I, _U, _U, ct.c_int64],
        "MatmulDescSetAttribute": [_P, _I, _P, _Z], "MatmulPreferenceSetAttribute": [_P, _I, _P, _Z],
        "MatmulAlgoGetHeuristic": [_P] * 7 + [_I, _P, _P],
        "Matmul": [_P] * 14 + [_Z, _P],
    }
    for kind in ("", "MatmulDesc", "MatrixLayout", "MatmulPreference"):
        signatures[kind + "Destroy"] = [_P]
    for name, sig in signatures.items():
        fn = getattr(lib, "cublasLt" + name)
        fn.argtypes, fn.restype = sig, _I
    return lib


def _call(lib: ct.CDLL, name: str, *args) -> None:
    status = getattr(lib, "cublasLt" + name)(*args)
    if status:
        raise RuntimeError(f"{name} returned cublasStatus={status}")


def _attempt(lib: ct.CDLL, x: Tensor, w: Tensor, sx: Tensor, sw: Tensor, workspace: Tensor,
             count: int, compute: int, scale_type: int, out_type: int, reference: Tensor) -> dict:
    m, k = x.shape
    n = w.size(0)
    with ExitStack() as stack:
        def create(kind: str, *args) -> ct.c_void_p:
            obj = _P()
            _call(lib, kind + "Create", ct.byref(obj), *args)
            stack.callback(getattr(lib, "cublasLt" + kind + "Destroy"), obj)
            return obj

        handle = create("")
        op = create("MatmulDesc", compute, scale_type)
        pref = create("MatmulPreference")
        # W and X are row-major. Compute W @ X.T into column-major [N,M].
        attrs = [(3, _I(1))]  # TRANSA = T
        scaled = out_type == _BF16
        if scaled:
            # OUTER_VEC_32F for both operands, followed by A/B_SCALE_POINTER.
            attrs += [(31, _I(3)), (32, _I(3)), (17, _P(sw.data_ptr())), (18, _P(sx.data_ptr()))]
        for key, val in attrs:
            _call(lib, "MatmulDescSetAttribute", op, key, ct.byref(val), ct.sizeof(val))
        size = _U(workspace.nbytes)
        _call(lib, "MatmulPreferenceSetAttribute", pref, 1, ct.byref(size), ct.sizeof(size))
        a = create("MatrixLayout", _I8, k, n, k)
        b = create("MatrixLayout", _I8, k, m, k)
        d = create("MatrixLayout", out_type, n, m, n)
        results, found = (_Result * count)(), _I()
        _call(lib, "MatmulAlgoGetHeuristic", handle, op, a, b, d, d, pref, count, results, ct.byref(found))
        if not 0 <= found.value <= count:
            raise RuntimeError("invalid cuBLASLt heuristic count")
        scalar = _I if scale_type == _I32 else ct.c_float
        alpha, beta = scalar(1), scalar(0)
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16 if scaled else torch.int32)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        timings, errors = {}, {}
        for i in range(found.value):
            r = results[i]
            if r.state or r.workspace > workspace.nbytes:
                errors[i] = f"state={r.state}, workspace={r.workspace}"
                continue
            args = (handle, op, ct.byref(alpha), w.data_ptr(), a, x.data_ptr(), b, ct.byref(beta),
                    out.data_ptr(), d, out.data_ptr(), d, ct.byref(r.algo),
                    workspace.data_ptr(), workspace.nbytes, stream)
            try:
                ms = _time(lambda: _call(lib, "Matmul", *args))
                ok = torch.allclose(out, reference, rtol=0.008, atol=0) if scaled else torch.equal(out, reference)
                if ok:
                    timings[i] = ms
                else:
                    errors[i] = "numerical mismatch"
            except RuntimeError as exc:
                errors[i] = str(exc)
        return dict(heuristics=found.value, ms=timings, errors=errors, best_ms=min(timings.values(), default=None))


def cublaslt_probe_and_bench(xq: Tensor, w: Tensor, sx: Tensor, sw: Tensor, *,
                            max_algos: int = 16, workspace_bytes: int = 32 << 20) -> dict:
    """Probe actual scales and require numerical agreement, not just descriptor acceptance."""
    report = dict(supported=False, int32_supported=False, attempts=[])
    try:
        m, n, k = check_inputs(xq, w, sx, sw, wt_mode="none", dgrad=False)
        check_scales(sx, sw, None, m, n)
        if not xq.is_cuda or not m or sx.dtype != torch.float32 or sw.dtype != torch.float32:
            raise ValueError("requires CUDA INT8 inputs and FP32 scales")
        if not 1 <= max_algos <= 128 or workspace_bytes < 0:
            raise ValueError("invalid heuristic count or workspace size")
        if any(t.data_ptr() % 256 for t in (xq, w, sx, sw)):
            raise ValueError("probe requires 256-byte aligned inputs")
        lib = _load()
        report.update(version=lib.cublasLtGetVersion(), shape=(m, n, k))
        with torch.cuda.device(xq.device):
            space = torch.empty(workspace_bytes, dtype=torch.uint8, device=xq.device)
            pad = max(24, ((m + 7) // 8) * 8) - m
            acc = torch._int_mm(torch.nn.functional.pad(xq, (0, 0, 0, pad)), w.t())[:m]
            scaled = (acc.float() * sx[:, None] * sw[None, :]).bfloat16()
            conclusive = all(not torch.allclose(scaled, (acc.float() * factor).bfloat16(), rtol=.008, atol=0)
                             for factor in (1.0, sx[:, None], sw[None, :]))
            for compute, scale, output in ((_COMPUTE_I32, _I32, _I32), (_COMPUTE_I32, _F32, _BF16),
                                           (_COMPUTE_I32, _I32, _BF16), (_COMPUTE_F32, _F32, _BF16)):
                attempt = dict(compute=compute, scale=scale, output=output)
                report["attempts"].append(attempt)
                try:
                    attempt.update(_attempt(lib, xq, w, sx, sw, space, max_algos, compute, scale,
                                            output, scaled if output == _BF16 else acc))
                except RuntimeError as exc:
                    attempt["error"] = str(exc)
                field = "int32_supported" if output == _I32 else "supported"
                report[field] |= bool(attempt.get("ms")) and (output == _I32 or conclusive)
        if not report["supported"]:
            report["reason"] = ("no numerically valid scaled BF16 algorithm" if conclusive
                                else "inputs do not distinguish both scales independently")
    except (OSError, AttributeError, ValueError, TypeError, RuntimeError, ct.ArgumentError) as exc:
        report["reason"] = str(exc)
    return report
