"""CPU only. Run with python -m bench.energy_equalization.bench_fast_whitening."""

import os
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from networks.lora_anima import energy_eq as eq


def _legacy(grad, beta):
    """FP32 per-projection reference from 5fee2585, including the finite guard."""
    with torch.autocast(device_type="cpu", enabled=False):
        matrix = grad.float()
        norm = matrix.norm()
        finite = torch.isfinite(norm)
        matrix = torch.where(finite, matrix, 0.0)
        u, _, vh = torch.linalg.svd(matrix, full_matrices=False)
        polar = u @ vh
        polar = polar * (norm / polar.norm().clamp_min(1e-12))
        blended = (1 - beta) * matrix + beta * polar
        return torch.where(finite, blended.to(grad.dtype), grad)


def _projection(rows, cols, rng):
    weight = torch.nn.Parameter(torch.empty(rows, cols))
    weight.grad = torch.randn(rows, cols, generator=rng)
    return SimpleNamespace(weight=weight)


def _anima():
    rng = torch.Generator().manual_seed(42)
    # Self-attention QKV/O, cross-attention Q/KV/O, MLP in/out.
    widths = [(2048, 6144), (2048, 2048), (2048, 2048), (1024, 4096),
              (2048, 2048), (2048, 8192), (8192, 2048)]
    return [
        SimpleNamespace(lora_down=_projection(16, inputs, rng), lora_up=_projection(outputs, 16, rng))
        for _ in range(28) for inputs, outputs in widths
    ]


def _errors(results, refs):
    relative, cosine, frobenius = [], [], []
    for result, ref in zip(results, refs, strict=True):
        x, y = result.double().flatten(), ref.double().flatten()
        relative.append(float((x - y).norm() / y.norm()))
        cosine.append(float(torch.cosine_similarity(x, y, dim=0)))
        frobenius.append(float((x.norm() / y.norm() - 1).abs()))
    return f"rel_l2_max={max(relative):.3e} cos_min={min(cosine):.14f} norm_err_max={max(frobenius):.3e}"


@torch.no_grad()
def _benchmark():
    loras = _anima()
    grads = [p.weight.grad for layer in loras for p in (layer.lora_down, layer.lora_up)]
    inputs = [g.clone() for g in grads]
    print(f"{len(grads)} FP32 grads, {sum(g.numel() for g in grads)} elements, beta=0.35")
    arms = ["legacy", "eigh", "ns", "svd", "batched_svd"]
    times = {arm: [] for arm in arms}
    for repeat in range(7):
        # Warm up once, then rotate order across six timed repetitions.
        start = repeat % len(arms)
        for arm in arms[start:] + arms[:start]:
            torch._foreach_copy_(grads, inputs)
            os.environ[eq._WHITEN_BACKEND_ENV] = arm
            before = perf_counter()
            if arm == "legacy":
                for grad in grads:
                    grad.copy_(_legacy(grad, 0.35))
            else:
                eq.whiten_lora_gradients(loras, 0.35)
            elapsed_ms = (perf_counter() - before) * 1000
            if repeat:
                times[arm].append(elapsed_ms)
            elif arm == "legacy":
                refs = [g.clone() for g in grads]
            else:
                print(arm, _errors(grads, refs))
    for arm, samples in times.items():
        speedup = median(times["legacy"]) / median(samples)
        print(arm, [round(t, 2) for t in samples], f"median={median(samples):.2f}ms speedup={speedup:.2f}x")


def _spectra(rank, rng):
    u = torch.linalg.qr(torch.randn(rank, rank, generator=rng)).Q
    v = torch.linalg.qr(torch.randn(2048, rank, generator=rng)).Q
    cases = {f"1e{p}": (u * torch.logspace(0, -p, rank)) @ v.T for p in (0, 1, 2, 3, 6)}
    cases["rank-1"] = torch.outer(u[:, 0], v[:, 0])
    cases["zero-row"] = torch.cat([v.T[:-1], torch.zeros(1, 2048)])
    return cases


def _compare_spectra():
    """Measure both unguarded approximations and the actual guarded blend at beta=1."""
    rng = torch.Generator().manual_seed(42)
    errors = {}
    for rank in (16, 32, 64):
        cases = _spectra(rank, rng)
        batch = torch.stack(list(cases.values()))
        gram = batch @ batch.mT
        values, vectors = torch.linalg.eigh(gram)
        keep = values > torch.finfo(torch.float32).eps * values[:, -1:]
        weights = torch.where(keep, values.rsqrt(), 0.0)
        eigh = (vectors * weights.unsqueeze(1)) @ vectors.mT
        ns, _ = eq._ns_inv_sqrt(gram)
        for tall in (False, True):
            matrices = batch.mT.contiguous() if tall else batch
            ref = torch.stack([_legacy(g, 1.0) for g in matrices])
            results = []
            for inverse in (eigh, ns):
                polar = matrices @ inverse if tall else inverse @ matrices
                results.append(polar * (matrices.norm(dim=(1, 2)) / polar.norm(dim=(1, 2)))[:, None, None])
            results.extend(eq._whiten_batch(matrices, 1.0, arm) for arm in ("eigh", "ns", "batched_svd"))
            relative = (torch.stack(results) - ref).norm(dim=(-2, -1)) / ref.norm(dim=(-2, -1))
            for label, row in zip(cases, relative.T, strict=True):
                errors[label] = torch.maximum(errors.get(label, row), row)
    print("beta=1 max rel_l2: raw-eigh raw-ns guarded-eigh guarded-ns batched_svd")
    for label, row in errors.items():
        print(label, *(f"{value:.3e}" for value in row))


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(torch.__version__, "CPU threads:", torch.get_num_threads())
    _compare_spectra()
    _benchmark()
