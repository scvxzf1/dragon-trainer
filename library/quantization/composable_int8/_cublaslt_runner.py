"""Cached cuBLASLt TN INT8->INT32 launcher with zero hand-written CUDA."""
from __future__ import annotations

import atexit
import ctypes as ct

import torch
from torch import Tensor

from ._cublaslt import (
    _COMPUTE_I32,
    _I,
    _I8,
    _I32,
    _P,
    _Result,
    _U,
    _call,
    _load,
)

_LIB: ct.CDLL | None = None
_HANDLES: dict[int, ct.c_void_p] = {}
_WORKSPACES: dict[int, Tensor] = {}
_PLANS: dict[tuple[int, int, int, int, bool], tuple] = {}
_WORKSPACE_BYTES = 32 << 20


def _get_lib() -> ct.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load()
    return _LIB


def _destroy_all() -> None:
    lib = _LIB
    if lib is None:
        return
    for _key, (op, a, b, d, _algo) in list(_PLANS.items()):
        lib.cublasLtMatrixLayoutDestroy(d)
        lib.cublasLtMatrixLayoutDestroy(b)
        lib.cublasLtMatrixLayoutDestroy(a)
        lib.cublasLtMatmulDescDestroy(op)
    _PLANS.clear()
    for _dev, handle in list(_HANDLES.items()):
        lib.cublasLtDestroy(handle)
    _HANDLES.clear()
    _WORKSPACES.clear()


atexit.register(_destroy_all)


def _get_plan(dev_idx: int, m: int, n: int, k: int, trans_a: bool):
    lib = _get_lib()
    handle = _HANDLES.get(dev_idx)
    if handle is None:
        handle = _P()
        _call(lib, "Create", ct.byref(handle))
        _HANDLES[dev_idx] = handle
    workspace = _WORKSPACES.get(dev_idx)
    if workspace is None:
        workspace = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=f"cuda:{dev_idx}")
        _WORKSPACES[dev_idx] = workspace
    key = (dev_idx, m, n, k, trans_a)
    plan = _PLANS.get(key)
    if plan is not None:
        return lib, handle, workspace, plan

    op = _P()
    _call(lib, "MatmulDescCreate", ct.byref(op), _COMPUTE_I32, _I32)
    ta = _I(1 if trans_a else 0)
    _call(lib, "MatmulDescSetAttribute", op, 3, ct.byref(ta), ct.sizeof(ta))
    pref = _P()
    _call(lib, "MatmulPreferenceCreate", ct.byref(pref))
    sz = _U(workspace.nbytes)
    _call(lib, "MatmulPreferenceSetAttribute", pref, 1, ct.byref(sz), ct.sizeof(sz))
    a_rows, a_cols = (k, n) if trans_a else (n, k)
    a, b, d = _P(), _P(), _P()
    try:
        _call(lib, "MatrixLayoutCreate", ct.byref(a), _I8, a_rows, a_cols, a_rows)
        _call(lib, "MatrixLayoutCreate", ct.byref(b), _I8, k, m, k)
        _call(lib, "MatrixLayoutCreate", ct.byref(d), _I32, n, m, n)
        results, found = (_Result * 16)(), _I()
        _call(lib, "MatmulAlgoGetHeuristic", handle, op, a, b, d, d, pref, 16, results, ct.byref(found))
        chosen = None
        for i in range(found.value):
            r = results[i]
            if r.state == 0 and r.workspace <= workspace.nbytes:
                chosen = (_U * 8)(*r.algo)
                break
        if chosen is None:
            raise RuntimeError(f"cuBLASLt found no valid INT8->INT32 algo for {(m, n, k, trans_a)}")
    except Exception:
        for ptr, name in ((d, "MatrixLayout"), (b, "MatrixLayout"), (a, "MatrixLayout"), (op, "MatmulDesc")):
            if ptr.value:
                getattr(lib, f"cublasLt{name}Destroy")(ptr)
        raise
    finally:
        lib.cublasLtMatmulPreferenceDestroy(pref)

    plan = (op, a, b, d, chosen)
    _PLANS[key] = plan
    return lib, handle, workspace, plan


_ALPHA = _I(1)
_BETA = _I(0)


def cublaslt_i32_mm(xq: Tensor, w: Tensor, *, trans_a: bool = True) -> Tensor:
    """Compute row-major INT8 [M, K] @ op(W) -> INT32 [M, N] via cuBLASLt."""
    m, k = xq.shape
    n = w.size(0) if trans_a else w.size(1)
    out = torch.empty((m, n), dtype=torch.int32, device=xq.device)
    if m == 0:
        return out
    dev_idx = xq.device.index if xq.device.index is not None else torch.cuda.current_device()
    lib, handle, workspace, (op, a, b, d, algo) = _get_plan(dev_idx, m, n, k, trans_a)
    stream = torch.cuda.current_stream(xq.device).cuda_stream
    _call(
        lib, "Matmul", handle, op, ct.byref(_ALPHA),
        w.data_ptr(), a, xq.data_ptr(), b, ct.byref(_BETA),
        out.data_ptr(), d, out.data_ptr(), d, ct.byref(algo),
        workspace.data_ptr(), workspace.nbytes, stream,
    )
    return out
