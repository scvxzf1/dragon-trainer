from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from networks.lora_anima import energy_eq as eq


def _reference(matrix, beta):
    u, _, vh = torch.linalg.svd(matrix, full_matrices=False)
    polar = u @ vh
    return ((1 - beta) * matrix + beta * polar * (matrix.norm() / polar.norm())).float()


@pytest.mark.parametrize("tall", [False, True])
def test_only_failed_rows_advance_to_each_solver(monkeypatch, tall):
    rng = torch.Generator().manual_seed(35)
    u = torch.linalg.qr(torch.randn(16, 16, generator=rng)).Q
    v = torch.linalg.qr(torch.randn(257, 16, generator=rng)).Q
    normal = u @ v.T
    deficient = normal.clone()
    deficient[-1].zero_()
    matrices = torch.stack([
        normal,
        (u * torch.logspace(0, -6, 16)) @ v.T,
        torch.zeros_like(normal),
        (u * torch.logspace(0, -3, 16)) @ v.T,
        deficient,
        torch.full_like(normal, torch.nan),
    ])
    if tall:
        matrices = matrices.mT.contiguous()

    calls = []
    eigh, svd = torch.linalg.eigh, torch.linalg.svd

    def record_eigh(gram):
        calls.append(("eigh", gram.dtype, gram.shape))
        return eigh(gram)

    def record_svd(batch, **kwargs):
        calls.append(("svd", batch.dtype, batch.shape))
        assert torch.equal(batch, matrices[[1, 4]])
        return svd(batch, **kwargs)

    # The middle spectrum needs a fresh FP64 Gram. The other two failures
    # need the original FP32 thin SVD, including its null-space completion.
    expected = matrices.clone()
    for i in (0, 1, 3, 4):
        expected[i] = _reference(matrices[i].double() if i == 3 else matrices[i], 0.35)
    monkeypatch.setattr(torch.linalg, "eigh", record_eigh)
    monkeypatch.setattr(torch.linalg, "svd", record_svd)
    counts = Counter()
    result = eq._whiten_batch(matrices, 0.35, "eigh_tiered", counts)
    assert calls == [
        ("eigh", torch.float32, (6, 16, 16)),
        ("eigh", torch.float64, (3, 16, 16)),
        ("svd", torch.float32, (2, *matrices.shape[1:])),
    ]
    assert counts == {"total": 6, "fp64": 3, "svd": 2}
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6, equal_nan=True)


def test_healthy_wide_batch_stays_in_fp32():
    batch = torch.randn(2, 16, 16384, generator=torch.Generator().manual_seed(35))
    counts = Counter()
    result = eq._whiten_batch(batch, 1.0, "eigh_tiered", counts)
    assert counts == {"total": 2, "fp64": 0, "svd": 0}
    assert torch.equal(result, eq._whiten_batch(batch, 1.0, "eigh"))


def test_full_chunk_reuses_wide_input_at_both_retries(monkeypatch):
    # At rank 128 and width 16384 the GPU chunk budget fits just one projection.
    batch = torch.eye(128, 16384).unsqueeze(0)
    batch[0, -1].zero_()
    gram_polar, svd_polar = eq._gram_polar, eq._svd_polar
    calls = []

    def record_gram(matrix, backend, **kwargs):
        calls.append((backend, matrix.data_ptr() == batch.data_ptr()))
        return gram_polar(matrix, backend, **kwargs)

    def record_svd(matrix):
        calls.append(("svd", matrix.data_ptr() == batch.data_ptr()))
        return svd_polar(matrix)

    monkeypatch.setattr(eq, "_gram_polar", record_gram)
    monkeypatch.setattr(eq, "_svd_polar", record_svd)
    counts = Counter()
    result = eq._batched_polar(batch, "eigh_tiered", counts)
    assert calls == [("eigh_tiered", True), ("eigh_fp64", True), ("svd", True)]
    assert counts == {"total": 1, "fp64": 1, "svd": 1}
    torch.testing.assert_close(result @ result.mT, torch.eye(128).unsqueeze(0))


def test_full_fp64_retry_then_partial_svd_across_extreme_scales():
    base = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.001, 0.0]])
    deficient = base.clone()
    deficient[1].zero_()
    batch = torch.stack([base * 1e-30, deficient, base * 1e30]).mT
    counts = Counter()
    result = eq._whiten_batch(batch, 0.35, "eigh_tiered", counts)
    assert counts == {"total": 3, "fp64": 3, "svd": 1}
    expected = _reference(base.T.double(), 0.35)
    torch.testing.assert_close(result[0] / 1e-30, expected)
    torch.testing.assert_close(result[1], _reference(deficient.T, 0.35))
    torch.testing.assert_close(result[2] / 1e30, expected)


def test_fp16_overflow_after_fp64_retry_preserves_only_unsafe_gradient():
    large = torch.tensor([[60000, 60000, 60000, 0], [0, 0, 0, 60]], dtype=torch.float16)
    batch = torch.stack([large, large / 4, torch.full_like(large, torch.inf)])
    counts = Counter()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = eq._whiten_batch(batch, 1.0, "eigh_tiered", counts)
    assert counts == {"total": 3, "fp64": 2, "svd": 0}
    assert result.dtype == torch.float16
    assert torch.equal(result[0], large)
    torch.testing.assert_close(result[1], _reference(batch[1].double(), 1.0).half())
    assert torch.equal(result[2], batch[2])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tall", [False, True])
def test_opt_in_preserves_shape_dtype_and_norm(monkeypatch, dtype, tall):
    monkeypatch.setenv(eq._WHITEN_BACKEND_ENV, "eigh_tiered")
    grad = torch.tensor([[1, 0.5, 0], [0.001, 0, 0.001]], dtype=dtype)
    if tall:
        grad = grad.T
    original = grad.clone()
    result = eq.apply_spectral_grad_whitening(grad, 1.0)
    assert torch.equal(grad, original)
    assert (result.shape, result.dtype, result.device) == (grad.shape, grad.dtype, grad.device)
    torch.testing.assert_close(result, _reference(grad.double(), 1.0).to(dtype))
    tol = max(2e-6, torch.finfo(dtype).eps)
    torch.testing.assert_close(result.float().norm(), grad.float().norm(), atol=0, rtol=tol)


def test_residual_rejects_bad_factors_despite_healthy_spectrum(monkeypatch):
    solve = eq._eigh_inv_sqrt

    def corrupt_first_factor(gram, **kwargs):
        inverse, reliable = solve(gram, **kwargs)
        assert reliable.all()
        inverse[0, 0, 0] = 2 if gram.dtype == torch.float32 else torch.nan
        return inverse, reliable

    monkeypatch.setattr(eq, "_eigh_inv_sqrt", corrupt_first_factor)
    batch = torch.eye(3).repeat(2, 1, 1)
    counts = Counter()
    result = eq._whiten_batch(batch, 1.0, "eigh_tiered", counts)
    assert counts == {"total": 2, "fp64": 1, "svd": 1}
    assert torch.equal(result, batch)


def test_default_is_tiered_and_explicit_overrides_remain(monkeypatch):
    monkeypatch.delenv(eq._WHITEN_BACKEND_ENV, raising=False)
    grad = torch.tensor([[1.0, 0.25, 0.0], [0.001, 0.0, 0.001]])
    assert eq._whitening_backend() == "eigh_tiered"
    default = eq.apply_spectral_grad_whitening(grad, 0.35)
    monkeypatch.setenv(eq._WHITEN_BACKEND_ENV, "eigh_tiered")
    assert torch.equal(default, eq.apply_spectral_grad_whitening(grad, 0.35))
    for configured, backend in (
        ("eigh", "eigh"),
        (" EIGH_FP64 ", "eigh_fp64"),
        ("EIGH_TIERED", "eigh_tiered"),
    ):
        monkeypatch.setenv(eq._WHITEN_BACKEND_ENV, configured)
        assert eq._whitening_backend() == backend
    assert eq.apply_spectral_grad_whitening(grad, 0) is grad


@pytest.mark.parametrize(
    "backend,first,second",
    [
        ("eigh", "fp64=0 (0.00%) svd=2 (100.00%)", "fp64=0 (0.00%) svd=0 (0.00%)"),
        ("eigh_fp64", "fp64=2 (100.00%) svd=1 (50.00%)", "fp64=2 (100.00%) svd=0 (0.00%)"),
        ("eigh_tiered", "fp64=2 (100.00%) svd=1 (50.00%)", "fp64=0 (0.00%) svd=0 (0.00%)"),
    ],
)
def test_hook_stats_are_opt_in_and_accumulate_across_chunks(monkeypatch, caplog, backend, first, second):
    monkeypatch.setenv(eq._WHITEN_BACKEND_ENV, backend)
    monkeypatch.delenv(eq._WHITEN_STATS_ENV, raising=False)
    monkeypatch.setattr(eq, "_WHITEN_CPU_BATCH_BYTES", 1)
    caplog.set_level("INFO", logger=eq.__name__)

    def projection(scale):
        weight = torch.nn.Parameter(torch.eye(2))
        weight.grad = torch.diag(torch.tensor([1.0, scale]))
        return SimpleNamespace(weight=weight)

    lora = SimpleNamespace(lora_down=projection(0.001), lora_up=projection(0.0))
    grads = [lora.lora_down.weight.grad, lora.lora_up.weight.grad]
    eq.whiten_lora_gradients([lora], 1.0)
    assert not caplog.messages
    assert grads[0] is lora.lora_down.weight.grad and grads[1] is lora.lora_up.weight.grad
    monkeypatch.setenv(eq._WHITEN_STATS_ENV, "1")
    eq.whiten_lora_gradients([SimpleNamespace(lora_down=projection(0.001), lora_up=projection(0.0))], 1.0)
    eq.whiten_lora_gradients([lora], 1.0)
    assert caplog.messages == [f"whiten backend={backend} total=2 {usage}" for usage in (first, second)]
