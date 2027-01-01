"""Lazy TileLang 0.1.16 JIT. K32 uses square tiles, distinct from per-row K groups."""
from functools import lru_cache
from typing import Any

import torch
import triton
from torch import Tensor

from ._tuning import Config, _hardware, check_inputs, check_scales, tune


@lru_cache
def _tilelang() -> tuple[Any, Any]:
    try:
        import tilelang
        import tilelang.language as T
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError("TileLang 0.1.16 and its dependencies must be on PYTHONPATH") from exc
    return tilelang, T


@lru_cache(maxsize=512)
def _compile(sm: int, n: int, k: int, dx: bool, trans: bool, square: bool,
             bias: bool, cfg: Config, dtype_name: str = "bfloat16") -> Any:
    tilelang, T = _tilelang()
    bm, bn, bk, stages, threads = cfg
    m = T.dynamic("m")
    wshape = (n, k) if trans else (k, n)
    tile = (bn, bk) if trans else (bk, bn)
    xshape = (T.ceildiv(m, 32), k // 32) if square else (m,)
    wscales = ((k // 32, n // 32) if dx else (n // 32, k // 32)) if square else ((1,) if dx else (n,))
    bsize = n if bias else 1

    @T.prim_func
    def main(  # guard-ok: nested TileLang loops are the GEMM schedule
        a: T.Tensor((m, k), "int8"),
        w: T.Tensor(wshape, "int8"),
        sx: T.Tensor(xshape, "float32"),
        sw: T.Tensor(wscales, "float32"),
        b: T.Tensor((bsize,), "float32"),
        y: T.Tensor((m, n), dtype_name),
    ):
        with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm), threads=threads) as (bx, by):
            ax = T.alloc_shared((bm, bk), "int8")
            wt = T.alloc_shared(tile, "int8")
            acc = T.alloc_fragment((bm, bn), "int32")
            total = T.alloc_fragment((bm, bn), "float32")
            if square:
                T.clear(total)
            else:
                T.clear(acc)
            for kk in T.Pipelined(T.ceildiv(k, bk), num_stages=stages):
                T.copy(a[by * bm, kk * bk], ax)
                if trans:
                    T.copy(w[bx * bn, kk * bk], wt)
                else:
                    T.copy(w[kk * bk, bx * bn], wt)
                T.gemm(ax, wt, acc, transpose_B=trans, clear_accum=square)
                if square:
                    for i, j in T.Parallel(bm, bn):
                        ri = T.min(by * bm + i, m - 1) // 32
                        cj = T.min(bx * bn + j, n - 1) // 32
                        if dx:
                            total[i, j] += T.cast(acc[i, j], "float32") * sx[ri, kk] * sw[kk, cj]
                        else:
                            total[i, j] += T.cast(acc[i, j], "float32") * sx[ri, kk] * sw[cj, kk]
            for i, j in T.Parallel(bm, bn):
                r = by * bm + i
                c = bx * bn + j
                if r < m and c < n:
                    if not square:
                        total[i, j] = T.cast(acc[i, j], "float32") * sx[r]
                        if not dx:
                            total[i, j] *= sw[c]
                    if bias:
                        total[i, j] += b[c]
                    y[r, c] = T.cast(total[i, j], dtype_name)

    return tilelang.compile(main, target={"kind": "cuda", "arch": f"sm_{sm}"},
                            pass_configs={"tl.disable_warp_specialized": True})


def _candidates(square: bool) -> list[Config]:
    shapes = ((64, 64, 128), (64, 128, 128), (128, 64, 128), (128, 128, 256),
              (128, 128, 128), (128, 256, 256), (256, 128, 256), (64, 256, 256))
    sizes = ((32, 2), (32, 3), (32, 4)) if square else ((64, 2), (64, 3), (64, 4), (128, 2))
    return [(bm, bn, bk, stages, threads) for bm, bn, threads in shapes for bk, stages in sizes
            if (bm + bn) * bk * stages <= 96 * 1024]


def _run(x: Tensor, w: Tensor, sx: Tensor, sw: Tensor | None, bias: Tensor | None,
         mode: str, dx: bool, square: bool, cache_dir: str | None,
         out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    m, n, k = check_inputs(x, w, sx, sw, bias, wt_mode=mode, dgrad=dx)
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("out_dtype must be BF16 or FP16")
    if sx.dtype != torch.float32 or (sw is not None and sw.dtype != torch.float32):
        raise ValueError("TileLang requires FP32 scales")
    if square:
        expected = (k // 32, n // 32) if dx else (n // 32, k // 32)
        if (n % 32 or k % 32 or sw is None or sw.shape != expected
                or sx.shape != (triton.cdiv(m, 32), k // 32) or (bias is not None and bias.shape != (n,))):
            raise ValueError("invalid K32 shapes or scales")
    else:
        check_scales(sx, sw, bias, m, n)
    dtype_name = "bfloat16" if out_dtype == torch.bfloat16 else "float16"
    dtype_tag = "bf16" if out_dtype == torch.bfloat16 else "fp16"
    y = torch.empty((m, n), device=x.device, dtype=out_dtype)
    if m == 0:
        return y
    with torch.cuda.device(x.device):
        tilelang, _ = _tilelang()
        arch = _hardware(x.device)[1]
        args = (x, w, sx, sw if sw is not None else sx[:1], bias.float() if bias is not None else sx.reshape(-1)[:1], y)

        def launch(cfg: Config) -> None:
            try:
                kernel = _compile(arch, n, k, dx, not dx or mode == "prepacked", square, bias is not None, cfg,
                                  dtype_name)
            except Exception as exc:
                # TVM and the optional runtime use several non-RuntimeError exception classes.
                raise RuntimeError(f"TileLang failed to lower tile {cfg}: {exc}") from exc
            kernel(*args)

        key = ("tilelang", tilelang.__version__, "dx" if dx else "fwd", m, n, k, mode, square, bias is not None)
        tune(x, key, _candidates(square), launch, cache_dir, out_dtype=dtype_tag)
    return y


def tilelang_rowwise_fwd(xq: Tensor, w: Tensor, sx: Tensor, sw: Tensor, bias: Tensor | None = None,
                         *, tuner_cache_dir: str | None = None,
                         out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    return _run(xq, w, sx, sw, bias, "none", False, False, tuner_cache_dir, out_dtype=out_dtype)


def tilelang_rowwise_dgrad(dyq: Tensor, w: Tensor, sdy: Tensor, *, wt_mode: str = "none",
                           tuner_cache_dir: str | None = None,
                           out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """dY must have absorbed the weight scales before row quantization."""
    return _run(dyq, w, sdy, None, None, wt_mode, True, False, tuner_cache_dir, out_dtype=out_dtype)


def tilelang_k32_fwd(xq: Tensor, w: Tensor, sx: Tensor, sw: Tensor, bias: Tensor | None = None,
                     *, tuner_cache_dir: str | None = None,
                     out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    return _run(xq, w, sx, sw, bias, "none", False, True, tuner_cache_dir, out_dtype=out_dtype)


def tilelang_k32_dgrad(dyq: Tensor, w: Tensor, sdy: Tensor, sw: Tensor, *, wt_mode: str = "none",
                       tuner_cache_dir: str | None = None,
                       out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """Only codes are transposed for prepacked. Scales always index the original weight tiles."""
    return _run(dyq, w, sdy, sw, None, wt_mode, True, True, tuner_cache_dir, out_dtype=out_dtype)
