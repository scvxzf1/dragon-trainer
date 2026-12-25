from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from networks.lora_anima import energy_eq as eq


@pytest.fixture(autouse=True)
def _default_backend(monkeypatch):
    # Exercise the implementation default in tests that do not select a backend.
    monkeypatch.delenv("DRAGON_ENERGY_EQ_WHITEN_BACKEND", raising=False)


def _reference(grad, beta, *, double: bool = False):
    matrix = grad.double() if double else grad.float()
    u, _, vh = torch.linalg.svd(matrix, full_matrices=False)
    polar = u @ vh
    polar = polar * (matrix.norm() / polar.norm().clamp_min(1e-12))
    return ((1 - beta) * matrix + beta * polar).to(grad.dtype)


def _projection(grad):
    weight = torch.nn.Parameter(torch.empty_like(grad))
    weight.grad = grad
    return SimpleNamespace(weight=weight)


def _lora(down, up):
    return SimpleNamespace(lora_down=_projection(down), lora_up=_projection(up))


@pytest.mark.parametrize("rank", [8, 16, 32, 64])
@pytest.mark.parametrize("tall", [False, True])
@pytest.mark.parametrize("beta", [0.35, 1.0])
def test_random_polar_and_blend_match_thin_svd(rank, tall, beta):
    grad = torch.randn(rank, 513, generator=torch.Generator().manual_seed(rank))
    if tall:
        grad = grad.T
    original = grad.clone()
    expected = _reference(grad, beta).double()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = eq.apply_spectral_grad_whitening(grad, beta)
    assert torch.equal(grad, original)
    assert actual.dtype == grad.dtype and actual.device == grad.device
    result = actual.double()
    assert (result - expected).norm() / expected.norm() < 1e-5
    assert torch.cosine_similarity(result.flatten(), expected.flatten(), dim=0) > 0.999999
    assert (result.norm() / expected.norm() - 1).abs() < 2e-6
    if beta == 1:
        assert (result.norm() / original.double().norm() - 1).abs() < 2e-6


@pytest.mark.parametrize(
    "grad",
    [
        torch.ones(3),
        torch.ones(1, 2, 3),
        torch.ones(2, 2, dtype=torch.int64),
    ],
    ids=["vector", "rank3", "integer"],
)
def test_active_whitening_requires_2d_floating_matrix(grad):
    with pytest.raises(ValueError, match="floating-point matrix"):
        eq.apply_spectral_grad_whitening(grad, 0.35)


@pytest.mark.parametrize("backend", ["eigh", "eigh_fp64", "eigh_tiered", "ns"])
@pytest.mark.parametrize("rank", [16, 64])
@pytest.mark.parametrize("tall", [False, True])
def test_only_unsafe_spectra_need_svd(monkeypatch, backend, rank, tall):
    monkeypatch.setenv(eq._WHITEN_BACKEND_ENV, backend)
    rng = torch.Generator().manual_seed(rank)
    u = torch.linalg.qr(torch.randn(rank, rank, generator=rng)).Q
    v = torch.linalg.qr(torch.randn(257, rank, generator=rng)).Q
    matrices = [
        u @ v.T,
        (u * torch.logspace(0, -3, rank)) @ v.T,
        (u * torch.logspace(0, -6, rank)) @ v.T,
        torch.outer(u[:, 0], v[:, 0]),
        torch.cat([v.T[:-2], torch.zeros(2, 257)]),
        torch.zeros(rank, 257),
    ]
    if tall:
        matrices = [g.T.contiguous() for g in matrices]
    loras = [_lora(a, b) for a, b in zip(matrices[::2], matrices[1::2], strict=True)]
    # Matrix 1 (logspace(0, -3)) is solved directly in FP64 by the FP64-aware
    # backends (7.45e-9 vs FP64 SVD). The remaining unsafe matrices fall back
    # to FP32 _svd_polar.
    expected = [
        _reference(g, 0.35, double=(backend in ("eigh_fp64", "eigh_tiered") and i == 1))
        for i, g in enumerate(matrices)
    ]
    calls = []
    svd = torch.linalg.svd

    def record_svd(x, **kwargs):
        calls.append(x.shape)
        return svd(x, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", record_svd)
    eq.whiten_lora_gradients(loras, 0.35)
    # With rel_tol=1e-11, the FP64-aware backends accurately solve logspace(0, -3)
    # (Gram ratio 1e-6) and fall back only on logspace(0, -6), outer, and
    # rank-deficient matrices (3 total).
    expected_fallbacks = 3 if backend in ("eigh_fp64", "eigh_tiered") else 4
    assert calls == [(expected_fallbacks, *matrices[0].shape)]
    for result, ref in zip(matrices, expected, strict=True):
        assert result.isfinite().all()
        torch.testing.assert_close(result, ref, rtol=1e-5, atol=1e-6)
        assert torch.linalg.matrix_rank(result) == torch.linalg.matrix_rank(ref)
        if ref.any():
            torch.testing.assert_close(torch.linalg.cond(result), torch.linalg.cond(ref), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend", ["eigh", "eigh_fp64", "ns", "svd", "batched_svd"])
def test_nonfinite_isolation_extreme_scales_and_empty(monkeypatch, backend):
    monkeypatch.setenv(eq._WHITEN_BACKEND_ENV, backend)
    base = torch.tensor([[1.0, 0.5, 0.0], [0.0, 0.125, 0.25]])
    invalid = [base.clone() for _ in range(3)]
    for matrix, value in zip(invalid, [torch.nan, torch.inf, -torch.inf], strict=True):
        matrix[0, 0] = value
    inputs = [*invalid, base, base * 1e-30, base * 1e30, torch.zeros_like(base), base * 2]
    copies = [g.clone() for g in inputs]
    loras = [_lora(a, b) for a, b in zip(copies[::2], copies[1::2], strict=True)]
    eq.whiten_lora_gradients(loras, 0.35)
    for original, result in zip(inputs[:3], copies[:3], strict=True):
        torch.testing.assert_close(result, original, equal_nan=True, atol=0, rtol=0)
    for result, scale in zip(copies[3:], [1, 1e-30, 1e30, 0, 2], strict=True):
        assert result.isfinite().all()
        torch.testing.assert_close(result, _reference(base, 0.35) * scale, atol=0, rtol=1e-5)
    for size in (0.0, -2.0, 1e-35):
        grad = torch.tensor([[size]])
        torch.testing.assert_close(eq.apply_spectral_grad_whitening(grad, 1.0), grad, atol=0, rtol=1e-6)
    # Norm matching would push the last element above the FP16 maximum.
    large = torch.tensor([[60000, 60000, 0], [0, 0, 60000]], dtype=torch.float16)
    assert torch.equal(eq.apply_spectral_grad_whitening(large, 1.0), large)
    assert eq.apply_spectral_grad_whitening(torch.empty(0, 3), 0.35).shape == (0, 3)


@pytest.fixture
def svd_shapes(monkeypatch):
    shapes = []
    svd_polar = eq._svd_polar

    def record_svd(matrix):
        shapes.append(matrix.shape)
        return svd_polar(matrix)

    def reject_gram(*args, **kwargs):
        pytest.fail("Direct SVD must bypass the Gram path")

    monkeypatch.setattr(eq, "_svd_polar", record_svd)
    for name in ("_batched_polar", "_eigh_inv_sqrt", "_ns_inv_sqrt"):
        monkeypatch.setattr(eq, name, reject_gram)
    return shapes


@pytest.mark.parametrize("beta", [0.35, 1.0])
def test_batched_svd_chunks_match_per_matrix_svd(monkeypatch, svd_shapes, beta):
    base = torch.randn(4, 17, generator=torch.Generator().manual_seed(42))
    rank_one = base[:, :1] @ base[:1, :]
    inputs = [base, rank_one, torch.zeros_like(base), base * 1e-20, base * 1e20]
    for value in (torch.nan, torch.inf, -torch.inf):
        invalid = base.clone()
        invalid[0, 0] = value
        inputs.append(invalid)
    loras = [_lora(g, g.T.contiguous()) for g in inputs]
    grads = [p.weight.grad for lora in loras for p in (lora.lora_down, lora.lora_up)]
    monkeypatch.setenv(eq._WHITEN_BACKEND_ENV, "svd")
    expected = [eq.apply_spectral_grad_whitening(g, beta) for g in grads]
    assert svd_shapes == [g.shape for g in grads]
    svd_shapes.clear()

    # Three matrices per chunk, with a two-matrix tail in each orientation.
    monkeypatch.setattr(eq, "_WHITEN_CPU_BATCH_BYTES", 3 * 8 * 4 * base.numel())
    monkeypatch.setenv(eq._WHITEN_BACKEND_ENV, "batched_svd")
    eq.whiten_lora_gradients(loras, beta)
    assert Counter(svd_shapes) == Counter(
        (size, *shape) for shape in (base.shape, base.T.shape) for size in (3, 3, 2)
    )
    for grad, ref in zip(grads, expected, strict=True):
        torch.testing.assert_close(grad, ref, rtol=1e-5, atol=0, equal_nan=True)


def test_batched_svd_single_matrix(monkeypatch, svd_shapes):
    monkeypatch.setenv(eq._WHITEN_BACKEND_ENV, "batched_svd")
    grad = torch.randn(8, 65, generator=torch.Generator().manual_seed(19)).T
    original = grad.clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = eq.apply_spectral_grad_whitening(grad, 0.35)
    assert svd_shapes == [(1, *grad.shape)]
    assert torch.equal(grad, original)
    torch.testing.assert_close(result, _reference(original, 0.35))


def test_mixed_projection_groups_chunk_and_copy_back(monkeypatch):
    rng = torch.Generator().manual_seed(42)
    widths = [(64, 192), (64, 64), (64, 64), (32, 128), (64, 64), (64, 256), (256, 64)]
    loras = []
    for layer in range(28):
        dtype = torch.bfloat16 if layer % 3 == 0 else torch.float32
        for inputs, outputs in widths:
            down = torch.randn(8, inputs, generator=rng).to(dtype)
            up = torch.randn(8, outputs, generator=rng).to(dtype).T
            loras.append(_lora(down, up))
    weights = [proj.weight for lora in loras for proj in (lora.lora_down, lora.lora_up)]
    weights[-1].grad = None
    grads = [p.grad for p in weights[:-1]]
    expected = [_reference(g, 0.35) for g in grads]
    budget = 8 * 4 * 8 * 64 * 9
    monkeypatch.setattr(eq, "_WHITEN_CPU_BATCH_BYTES", budget)
    sizes = Counter((g.shape, g.dtype) for g in grads)
    batches = []
    eigh = torch.linalg.eigh

    def record_eigh(gram):
        batches.append(len(gram))
        assert gram.dtype == torch.float32 and gram.shape[1:] == (8, 8)
        return eigh(gram)

    monkeypatch.setattr(torch.linalg, "eigh", record_eigh)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        eq.whiten_lora_gradients(loras, 0.35)
    expected_batches = []
    for (shape, _), count in sizes.items():
        limit = max(1, budget // (8 * 4 * shape.numel()))
        expected_batches.extend(min(limit, count - i) for i in range(0, count, limit))
    assert sorted(batches) == sorted(expected_batches)
    assert weights[-1].grad is None
    for param, grad, ref in zip(weights[:-1], grads, expected, strict=True):
        assert param.grad is grad
        torch.testing.assert_close(param.grad, ref)


def test_disabled_identity_and_explicit_svd(monkeypatch):
    grad = torch.randn(8, 65, generator=torch.Generator().manual_seed(19))
    lora = _lora(grad, grad.T.clone())
    version = grad._version
    monkeypatch.setenv(eq._WHITEN_BACKEND_ENV, "typo")
    assert eq.apply_spectral_grad_whitening(grad, 0) is grad
    eq.whiten_lora_gradients([lora], 0)
    assert grad._version == version
    with pytest.raises(ValueError, match=rf"{eq._WHITEN_BACKEND_ENV}.*batched_svd"):
        eq.whiten_lora_gradients([lora], 0.35)
    monkeypatch.setenv(eq._WHITEN_BACKEND_ENV, "svd")
    expected = _reference(grad, 0.35)
    assert torch.equal(eq.apply_spectral_grad_whitening(grad, 0.35), expected)
    eq.whiten_lora_gradients([lora], 0.35)
    assert lora.lora_down.weight.grad is grad and torch.equal(grad, expected)
