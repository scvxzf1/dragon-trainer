import copy
import importlib
from types import SimpleNamespace

import pytest
import torch
from pytorch_optimizer import Muon
from pytorch_optimizer.base.exception import (
    NoComplexParameterError,
    NoSparseGradientError,
)
from pytorch_optimizer.optimizer.shampoo_utils import zero_power_via_newton_schulz_5

from library.training import batched_muon
from library.training.batched_muon import BatchedMuon
from library.training.optimizers import get_optimizer


def test_dotted_class_in_trainer():
    path = "library.training.batched_muon.BatchedMuon"
    module, name = path.rsplit(".", 1)
    assert getattr(importlib.import_module(module), name) is BatchedMuon
    assert issubclass(BatchedMuon, Muon)
    args = SimpleNamespace(
        optimizer_type=path,
        optimizer_args=["enable_cpu_batched=True"],
        learning_rate=0.01,
        use_8bit_adam=False,
        use_lion_optimizer=False,
        fused_backward_pass=False,
    )
    matrix, bias = (
        torch.nn.Parameter(torch.ones(3, 5)),
        torch.nn.Parameter(torch.ones(3)),
    )
    optimizer_name, _, opt = get_optimizer(
        args, [{"params": [matrix, bias], "lr": 0.02}]
    )
    assert optimizer_name == path
    assert opt.enable_cpu_batched
    assert [(g["use_muon"], g["lr"]) for g in opt.param_groups] == [
        (True, 0.02),
        (False, 0.02),
    ]
    assert opt.param_groups[0]["params"][0] is matrix
    assert opt.param_groups[1]["params"][0] is bias


def test_untagged_groups_preserve_names_and_single_matrix():
    matrix, bias, other = torch.ones(2, 3), torch.ones(2), torch.ones(3, 2)
    opt = BatchedMuon(
        [
            {"params": [matrix, bias], "param_names": ["weight", "bias"]},
            {"params": other, "param_names": ["other"]},
        ]
    )
    groups = opt.param_groups
    assert [g["use_muon"] for g in groups] == [True, False, True]
    assert [g["param_names"] for g in groups] == [["weight"], ["bias"], ["other"]]
    assert groups[2]["params"][0] is other


@pytest.mark.parametrize("case", ["sparse", "complex"])
def test_invalid_late_group_fails_before_first_update(case):
    matrix = torch.ones(2, 3)
    matrix.grad = torch.ones_like(matrix)
    bias = torch.ones(2, dtype=torch.complex64 if case == "complex" else torch.float32)
    bias.grad = (
        torch.ones_like(bias) if case == "complex" else torch.ones(2).to_sparse()
    )
    opt = BatchedMuon(
        [matrix, bias], enable_cpu_batched=False, maximize=True, weight_decay=0.1
    )
    error = NoComplexParameterError if case == "complex" else NoSparseGradientError
    with pytest.raises(error, match=f"does not support {case}"):
        opt.step()
    torch.testing.assert_close(matrix, torch.ones_like(matrix))
    torch.testing.assert_close(matrix.grad, torch.ones_like(matrix))
    assert not opt.state and all("step" not in g for g in opt.param_groups)


def test_late_one_dimensional_muon_is_checked_after_batch_disabled():
    matrix = torch.ones(2, 3)
    vector = torch.ones(3)
    matrix.grad = torch.ones_like(matrix)
    vector.grad = torch.ones_like(vector)
    opt = BatchedMuon(
        [
            {"params": [matrix], "use_muon": True},
            {"params": [vector], "use_muon": True},
        ],
        enable_cpu_batched=False,
    )
    with pytest.raises(ValueError, match="at least two dimensions"):
        opt.step()
    assert not opt.state and all("step" not in g for g in opt.param_groups)


def test_empty_grad_storage_pointer_is_not_an_alias():
    empty_a = torch.ones(0, 3)
    empty_b = torch.ones(0, 3)
    matrix = torch.ones(3, 3)
    empty_a.grad = torch.empty_like(empty_a)
    empty_b.grad = torch.empty_like(empty_b)
    matrix.grad = torch.ones_like(matrix)
    opt = BatchedMuon(
        [
            {"params": [empty_a], "use_muon": False},
            {"params": [empty_b], "use_muon": False},
            {"params": [matrix], "use_muon": True},
        ],
        enable_cpu_batched=True,
    )
    assert opt._can_use_batched_path()


def test_shared_gradient_preserves_sequential_updates():
    ref = [torch.eye(3), torch.arange(9, dtype=torch.float32).view(3, 3)]
    actual = copy.deepcopy(ref)
    options = dict(weight_decay=0.1, weight_decouple=False)
    baseline = Muon([{"params": ref, "use_muon": True}], **options)
    opt = BatchedMuon(actual, enable_cpu_batched=True, **options)
    for optimizer, params in ((baseline, ref), (opt, actual)):
        params[0].grad = params[1].grad = torch.ones_like(params[0])
        optimizer.step()
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(opt.state_dict(), baseline.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("alias", ["object", "storage"])
@pytest.mark.parametrize(
    "use_muon_groups", [(True, True), (False, True), (True, False)]
)
def test_cross_group_gradient_alias_falls_back_to_parent(
    monkeypatch, alias, use_muon_groups
):
    ref = [torch.nn.Parameter(torch.randn(3, 3, generator=torch.Generator().manual_seed(7))) for _ in range(2)]
    actual = copy.deepcopy(ref)
    options = dict(
        lr=0.013,
        momentum=0.83,
        maximize=True,
        weight_decouple=False,
        weight_decay=0.1,
    )

    def groups(params):
        return [
            {
                "params": [params[0]],
                "use_muon": use_muon_groups[0],
                "lr": 0.013,
                "weight_decay": 0.1,
            },
            {
                "params": [params[1]],
                "use_muon": use_muon_groups[1],
                "lr": 0.017,
                "weight_decay": 0.1,
            },
        ]

    baseline = Muon(groups(ref), **options)
    opt = BatchedMuon(groups(actual), enable_cpu_batched=True, **options)

    def aliased_grad():
        if alias == "object":
            shared = torch.randn(3, 3, generator=torch.Generator().manual_seed(11))
            return [shared, shared]
        storage = torch.randn(9, generator=torch.Generator().manual_seed(11))
        return [storage.view(3, 3), storage.view(3, 3)]

    for params in (ref, actual):
        params[0].grad, params[1].grad = aliased_grad()

    assert not opt._can_use_batched_path()

    def unexpected_batch(*args):
        pytest.fail("aliased gradients reached the batched path")

    monkeypatch.setattr(batched_muon, "_batched_newton_schulz", unexpected_batch)
    baseline.step()
    opt.step()
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close([p.grad for p in actual], [p.grad for p in ref], rtol=0, atol=0)
    torch.testing.assert_close(opt.state_dict(), baseline.state_dict(), rtol=0, atol=0)


def test_different_shape_shared_storage_falls_back_to_parent(monkeypatch):
    shapes = [(2, 6), (3, 4)]
    ref = [
        torch.nn.Parameter(torch.randn(shape, generator=torch.Generator().manual_seed(71 + i)))
        for i, shape in enumerate(shapes)
    ]
    actual = copy.deepcopy(ref)
    options = dict(maximize=True, weight_decouple=False, weight_decay=0.1)
    baseline = Muon([{"params": ref, "use_muon": True}], **options)
    opt = BatchedMuon(
        [{"params": actual, "use_muon": True}],
        enable_cpu_batched=True,
        **options,
    )

    def aliased_grads():
        storage = torch.randn(12, generator=torch.Generator().manual_seed(73))
        return [storage.view(*shape) for shape in shapes]

    for params in (ref, actual):
        params[0].grad, params[1].grad = aliased_grads()
    assert not opt._can_use_batched_path()

    monkeypatch.setattr(
        batched_muon,
        "_batched_newton_schulz",
        lambda *args: pytest.fail("aliased gradients reached the batched path"),
    )
    baseline.step()
    opt.step()
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(opt.state_dict(), baseline.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "options",
    [
        {"maximize": True},
        {"weight_decouple": False, "weight_decay": 0.1},
        {"maximize": True, "weight_decouple": False, "weight_decay": 0.1},
    ],
)
def test_batched_gradient_mutation_matches_parent(options):
    ref = torch.nn.Parameter(torch.randn(3, 3, generator=torch.Generator().manual_seed(13)))
    actual = copy.deepcopy(ref)
    baseline = Muon([{"params": [ref], "use_muon": True}], **options)
    opt = BatchedMuon(
        [{"params": [actual], "use_muon": True}],
        enable_cpu_batched=True,
        **options,
    )
    ref.grad = torch.randn(3, 3, generator=torch.Generator().manual_seed(17))
    actual.grad = ref.grad.clone()
    grad_before = actual.grad.clone()
    grad_object = actual.grad

    baseline.step()
    opt.step()

    assert actual.grad is grad_object
    assert not torch.equal(actual.grad, grad_before)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(actual.grad, ref.grad, rtol=0, atol=0)
    torch.testing.assert_close(opt.state_dict(), baseline.state_dict(), rtol=0, atol=0)


def test_empty_muon_group_step_matches_parent():
    ref = [torch.nn.Parameter(torch.ones(3, 3)), torch.nn.Parameter(torch.ones(3, 3))]
    actual = copy.deepcopy(ref)

    def groups(params):
        return [
            {"params": [params[0]], "use_muon": True},
            {"params": [params[1]], "use_muon": True},
        ]

    baseline = Muon(groups(ref))
    opt = BatchedMuon(groups(actual), enable_cpu_batched=True)
    ref[0].grad = torch.ones(3, 3)
    actual[0].grad = ref[0].grad.clone()
    assert opt._can_use_batched_path()

    baseline.step()
    opt.step()

    assert [group["step"] for group in opt.param_groups] == [1, 1]
    assert actual[1] not in opt.state
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(opt.state_dict(), baseline.state_dict(), rtol=0, atol=0)


def test_state_dict_resume_matches_parent():
    ref = [
        torch.nn.Parameter(torch.randn(3, 3, generator=torch.Generator().manual_seed(19))),
        torch.nn.Parameter(torch.randn(3, 3, generator=torch.Generator().manual_seed(23))),
    ]
    actual = copy.deepcopy(ref)
    options = dict(
        lr=0.013,
        momentum=0.83,
        nesterov=True,
        maximize=True,
        weight_decouple=False,
        weight_decay=0.1,
    )
    baseline = Muon([{"params": ref, "use_muon": True}], **options)
    opt = BatchedMuon([{"params": actual, "use_muon": True}], enable_cpu_batched=True, **options)

    first_grads = [torch.randn(3, 3, generator=torch.Generator().manual_seed(29 + i)) for i in range(2)]
    for params in (ref, actual):
        for p, grad in zip(params, first_grads, strict=True):
            p.grad = grad.clone()
    baseline.step()
    opt.step()

    baseline_checkpoint = copy.deepcopy(baseline.state_dict())
    opt_checkpoint = copy.deepcopy(opt.state_dict())
    ref_resumed = [torch.nn.Parameter(p.detach().clone()) for p in ref]
    actual_resumed = [torch.nn.Parameter(p.detach().clone()) for p in actual]
    baseline_resumed = Muon([{"params": ref_resumed, "use_muon": True}], **options)
    opt_resumed = BatchedMuon(
        [{"params": actual_resumed, "use_muon": True}],
        enable_cpu_batched=True,
        **options,
    )
    baseline_resumed.load_state_dict(baseline_checkpoint)
    opt_resumed.load_state_dict(opt_checkpoint)

    second_grads = [torch.randn(3, 3, generator=torch.Generator().manual_seed(31 + i)) for i in range(2)]
    for params in (ref_resumed, actual_resumed):
        for p, grad in zip(params, second_grads, strict=True):
            p.grad = grad.clone()
    baseline_resumed.step()
    opt_resumed.step()

    torch.testing.assert_close(actual_resumed, ref_resumed, rtol=0, atol=0)
    torch.testing.assert_close(opt_resumed.state_dict(), baseline_resumed.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("batched", [False, True])
def test_one_step_for_matrix_and_bias(batched):
    # PyTorch installs step hooks on each optimizer class on first construction.
    Muon([{"params": [torch.ones(2, 2)], "use_muon": True}])
    params = [torch.ones(3, 4), torch.ones(3)]
    opt = BatchedMuon(params, enable_cpu_batched=batched)
    steps = []
    opt.register_step_post_hook(
        lambda optimizer, *_: steps.append(len(optimizer.param_groups))
    )
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    assert steps == [2]
    assert [g["step"] for g in opt.param_groups] == [1, 1]


@pytest.mark.parametrize("shape", [(3, 5), (5, 3), (4, 4)])
def test_batched_newton_schulz(shape):
    x = torch.randn(3, *shape, generator=torch.Generator().manual_seed(37))
    x[0].zero_()
    coeffs = [(3.4445, -4.775, 2.0315), (2.0, -1.5, 0.5)]
    expected = torch.stack(
        [zero_power_via_newton_schulz_5(m, num_steps=2, weights=coeffs) for m in x]
    )
    actual = batched_muon._batched_newton_schulz(x, coeffs)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _groups(params):
    return [
        {"params": params[:-1], "use_muon": True},
        {"params": params[-1:], "use_muon": False},
    ]


@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("adjusted", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_batched_steps_and_resume(monkeypatch, nesterov, adjusted, dtype):
    monkeypatch.setattr(batched_muon, "_MUON_CHUNK_ELEMENTS", 31)
    calls = []
    kernel = batched_muon._batched_newton_schulz

    def record_batch(batch, coeffs):
        assert batch.device.type == "cpu" and batch.dtype == torch.bfloat16
        calls.append(tuple(batch.shape))
        return kernel(batch, coeffs)

    monkeypatch.setattr(batched_muon, "_batched_newton_schulz", record_batch)
    rng = torch.Generator().manual_seed(37)
    shapes = [(3, 5), (5, 3), (6, 6), (5, 3)] + [(3, 5)] * 4 + [(3,)]
    ref = [
        torch.nn.Parameter(torch.randn(shape, generator=rng, dtype=dtype))
        for shape in shapes
    ]
    actual = copy.deepcopy(ref)
    options = dict(
        lr=0.013,
        momentum=0.83,
        weight_decay=0.07,
        weight_decouple=adjusted,
        nesterov=nesterov,
        use_adjusted_lr=adjusted,
        maximize=not nesterov,
        adamw_lr=0.003,
        adamw_wd=0.04,
        adamw_betas=(0.8, 0.92),
    )
    baseline = Muon(_groups(ref), **options)
    opt = BatchedMuon(_groups(actual), enable_cpu_batched=True, **options)
    for step in range(4):
        if step == 2:
            checkpoint = copy.deepcopy(opt.state_dict())
            actual = [torch.nn.Parameter(p.detach().clone()) for p in actual]
            opt = BatchedMuon(
                _groups(actual), enable_cpu_batched=True, maximize=options["maximize"]
            )
            opt.load_state_dict(checkpoint)
        gradients = [torch.randn(shape, generator=rng, dtype=dtype) for shape in shapes]
        if step == 1:
            gradients[0] = gradients[-1] = None
        calls.clear()
        for optimizer, params in ((baseline, ref), (opt, actual)):
            optimizer.zero_grad(set_to_none=True)
            losses = []

            def closure():
                loss = sum(
                    (p * g).sum()
                    for p, g in zip(params, gradients, strict=True)
                    if g is not None
                )
                loss.backward()
                losses.append(loss)
                return loss

            result = optimizer.step(closure)
            assert len(losses) == 1 and result is losses[0]
        assert (2, 3, 5) in calls
        if step == 0:
            assert sorted(calls) == sorted(
                [(2, 3, 5)] * 2 + [(1, 3, 5), (2, 5, 3), (1, 6, 6)]
            )
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        torch.testing.assert_close(
            [p.grad for p in actual], [p.grad for p in ref], rtol=0, atol=0
        )
        torch.testing.assert_close(
            opt.state_dict(), baseline.state_dict(), rtol=0, atol=0
        )


@pytest.mark.parametrize("case", ["default_cpu", "disabled", "mixed", "3d", "cautious"])
def test_parent_fallback(monkeypatch, case):
    def unexpected_batch(*args):
        pytest.fail("unsupported parameters reached the batched path")

    monkeypatch.setattr(batched_muon, "_batched_newton_schulz", unexpected_batch)
    shape = (2, 3, 4) if case == "3d" else (3, 4)
    dtype = torch.float64 if case == "mixed" else torch.float32
    ref = [torch.ones(3, 4), torch.ones(shape, dtype=dtype)]
    actual = copy.deepcopy(ref)
    options = (
        {}
        if case == "default_cpu"
        else {"enable_cpu_batched": True, "enable_batched": case != "disabled"}
    )
    baseline = Muon([{"params": ref, "use_muon": True, "cautious": case == "cautious"}])
    opt = BatchedMuon(
        [{"params": actual, "use_muon": True, "cautious": case == "cautious"}],
        **options,
    )
    for p in ref + actual:
        p.grad = torch.ones_like(p)
    assert baseline.step() is None
    assert opt.step() is None
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(opt.state_dict(), baseline.state_dict(), rtol=0, atol=0)
