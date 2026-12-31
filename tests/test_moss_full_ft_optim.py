# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for MOSS full fine-tuning optimizers and tensor budgets."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from library.models.moss_image.dit import MOSSImageTransformer
from library.models.moss_image.full_ft_optim import (
    BF16AdamWSR,
    MuonAdamW,
    apply_final_qk_norm_decay_to_one,
    estimate_moss_full_ft_memory,
    estimate_moss_param_group_bytes,
    newton_schulz_5,
    partition_moss_full_ft_params,
    stochastic_round_fp32_to_bf16,
)


@pytest.fixture(autouse=True)
def _cpu_seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        yield


def _tiny_moss() -> MOSSImageTransformer:
    return MOSSImageTransformer(
        dim=16, ffn_dim=32, num_heads=2, num_layers=2, text_dim=16, freq_dim=8, latent_channels=4
    )


@pytest.mark.parametrize("freeze_text", [True, False])
def test_partition_covers_real_moss_once(freeze_text: bool) -> None:
    model = _tiny_moss().requires_grad_(False)
    groups = partition_moss_full_ft_params(model, freeze_text_embedder=freeze_text)
    trainable = groups.muon_params + groups.adamw_decay_params + groups.adamw_nodecay_params
    all_named = trainable + groups.frozen_params
    assert len({id(p) for _, p in all_named}) == len(all_named) == len(list(model.parameters()))
    assert dict(all_named) == dict(model.named_parameters())
    assert all(p.requires_grad for _, p in trainable)
    assert all(not p.requires_grad for _, p in groups.frozen_params)
    assert dict(groups.frozen_params) == {
        name: p for name, p in model.named_parameters() if freeze_text and name.startswith("text_embedder.")
    }
    expected = {
        f"layers.{i}.proj.{proj}.weight" for i in range(2) for proj in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
    }
    if not freeze_text:
        expected.update(
            f"text_embedder.blocks.{i}.{proj}.weight"
            for i in range(2)
            for proj in ("qkv", "proj", "ffn_gate", "ffn_up", "ffn_down")
        )
        assert "text_embedder.proj.weight" in dict(groups.adamw_decay_params)
    assert set(dict(groups.muon_params)) == expected
    assert {"video_embedder.weight", "final_linear_video.weight", "time_embedding.0.weight"} <= set(
        dict(groups.adamw_decay_params)
    )
    assert {
        "shared_block_modulation.weight",
        "video_head_modulation.weight",
        "layers.1.q_norm.weight",
        "layers.0.k_norm.weight",
        "final_norm_video.weight",
        "time_embedding.2.bias",
    } <= set(dict(groups.adamw_nodecay_params))
    assert groups.counts["total"] == sum(p.numel() for p in model.parameters())
    assert groups.counts["trainable"] == sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_freeze_rope_and_reject_conflicting_alias_before_changing_flags() -> None:
    model = _tiny_moss()
    model.rope.gain = nn.Parameter(torch.ones(8))
    model.layers[0].embedding = nn.Linear(2, 3)
    frozen = partition_moss_full_ft_params(model)
    assert not model.rope.gain.requires_grad
    assert "layers.0.embedding.weight" in dict(frozen.adamw_decay_params)
    groups = partition_moss_full_ft_params(model, freeze_rope=False)
    assert model.rope.gain.requires_grad and "rope.gain" in dict(groups.adamw_nodecay_params)
    model.text_embedder.alias = model.layers[0].proj["q"]
    with pytest.raises(ValueError, match="shared"):
        partition_moss_full_ft_params(model)
    assert model.rope.gain.requires_grad and model.layers[0].proj["q"].weight.requires_grad


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_newton_schulz_quintic_spectrum_and_transpose(dtype: torch.dtype) -> None:
    x = torch.randn(16, 32, dtype=dtype)
    original = x.clone()
    result = newton_schulz_5(x)
    assert result.dtype == dtype and torch.isfinite(result).all()
    torch.testing.assert_close(x, original)
    torch.testing.assert_close(newton_schulz_5(x.mT), result.mT)
    # The quintic oscillates around one, even with perfect arithmetic.
    error = (torch.linalg.svdvals(result.float()) - 1).abs()
    assert error.max() < 0.36 and error.mean() < 0.23
    zeros = torch.zeros_like(x)
    torch.testing.assert_close(newton_schulz_5(zeros), zeros)
    assert torch.isfinite(newton_schulz_5(torch.full_like(x, torch.finfo(dtype).max))).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_muon_tiny_moss_real_forward_backward_and_group_bytes(dtype: torch.dtype) -> None:
    model = _tiny_moss().to(dtype)
    groups = partition_moss_full_ft_params(model)
    opt = MuonAdamW(groups, lr=0.01)
    image, text = torch.randn(1, 4, 2, 2), torch.randn(1, 4, 16)
    frozen = {n: p.detach().clone() for n, p in groups.frozen_params}

    def closure() -> torch.Tensor:
        opt.zero_grad()
        output = model(image, torch.tensor([0.2]), text).sample
        loss = output.square().mean()
        loss.backward()
        return loss

    losses = [opt.step(closure).item() for _ in range(4)]
    assert losses[1] < losses[0] and losses[-1] < 0.5 * losses[0]
    for name, p in groups.frozen_params:
        assert p.grad is None and p not in opt.state
        torch.testing.assert_close(p, frozen[name])
    for _, p in groups.muon_params:
        assert set(opt.state[p]) == {"m"}
        assert opt.state[p]["m"].dtype == torch.bfloat16
    for _, p in groups.adamw_decay_params + groups.adamw_nodecay_params:
        assert set(opt.state[p]) == {"exp_avg", "exp_avg_sq", "step"}
    budget = estimate_moss_param_group_bytes(groups)
    assert budget["weights_bytes"] == sum(p.nbytes for p in model.parameters())
    assert budget["grads_bytes"] == sum(p.grad.nbytes for p in model.parameters() if p.grad is not None)
    assert budget["optim_state_bytes"] == sum(
        buf.nbytes for state in opt.state.values() for buf in state.values() if isinstance(buf, torch.Tensor)
    )


def _small_module(dtype: torch.dtype = torch.float32) -> nn.Module:
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Linear(3, 6)])
    model.video_embedder = nn.Linear(2, 3)
    return model.to(dtype)


def test_muon_aspect_decay_and_adamw_lr() -> None:
    model = _small_module()
    groups = partition_moss_full_ft_params(model)
    opt = MuonAdamW(
        groups, lr=0.05, momentum=0.0, nesterov=False, momentum_dtype="fp32", weight_decay=0.2, adamw_lr=0.02
    )
    before = deepcopy(model.state_dict())
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    p = model.layers[0].weight
    expected = before["layers.0.weight"] * 0.99 - 0.05 * 2**0.5 * newton_schulz_5(p.grad)
    torch.testing.assert_close(p, expected)
    torch.testing.assert_close(model.video_embedder.weight, before["video_embedder.weight"] * 0.996 - 0.02)
    torch.testing.assert_close(model.layers[0].bias, before["layers.0.bias"] - 0.02)


@pytest.mark.parametrize(("weight_dtype", "state_dtype"), [(torch.bfloat16, "fp32"), (torch.float32, "bf16")])
def test_muon_checkpoint_restores_original_precision_and_next_step(weight_dtype: torch.dtype, state_dtype: str) -> None:
    model = _small_module(weight_dtype)
    opt = MuonAdamW(partition_moss_full_ft_params(model), lr=0.01, momentum_dtype=state_dtype)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    clone = deepcopy(model)
    restored = MuonAdamW(partition_moss_full_ft_params(clone), lr=0.5)
    restored.load_state_dict(deepcopy(opt.state_dict()))
    for p, q in zip(model.parameters(), clone.parameters(), strict=True):
        torch.testing.assert_close(opt.state[p], restored.state[q], rtol=0, atol=0)
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
    opt.step()
    restored.step()
    assert opt.state_dict()["param_groups"] == restored.state_dict()["param_groups"]
    torch.testing.assert_close(opt.state_dict()["state"], restored.state_dict()["state"], rtol=0, atol=0)
    torch.testing.assert_close(model.state_dict(), clone.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("use_muon", [True, False])
def test_nonfinite_last_gradient_aborts_entire_step(bad: float, use_muon: bool) -> None:
    model = _small_module()
    if use_muon:
        opt = MuonAdamW(partition_moss_full_ft_params(model), lr=0.1)
    else:
        opt = BF16AdamWSR(model.parameters(), lr=0.1)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    before, state = deepcopy(model.state_dict()), deepcopy(opt.state_dict())
    opt.param_groups[-1]["params"][-1].grad[0] = bad
    with pytest.raises(FloatingPointError, match="Non-finite"):
        opt.step()
    torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)
    assert opt.state_dict()["param_groups"] == state["param_groups"]
    torch.testing.assert_close(opt.state_dict()["state"], state["state"], rtol=0, atol=0)


def test_adamw_preflight_rejects_finite_gradient_that_overflows_second_moment() -> None:
    p = nn.Parameter(torch.ones(5, dtype=torch.bfloat16))
    opt = BF16AdamWSR([p], lr=1e-3)
    p.grad = torch.full_like(p, 1e30)
    with pytest.raises(FloatingPointError, match="out-of-range gradient"):
        opt.step()
    assert not opt.state and torch.all(p == 1)


def test_corrupt_checkpoint_does_not_replace_live_buffers() -> None:
    model = _small_module()
    opt = MuonAdamW(partition_moss_full_ft_params(model), lr=0.01)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    original = deepcopy(opt.state_dict())
    broken = deepcopy(original)
    first = broken["param_groups"][0]["params"][0]
    last = broken["param_groups"][-1]["params"][-1]
    broken["state"][first]["m"].fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="Non-finite checkpoint buffer m"):
        opt.load_state_dict(broken)
    broken["state"][first]["m"].zero_()
    broken["state"][last]["exp_avg_sq"].fill_(-1)
    with pytest.raises(ValueError, match="Negative AdamW second moment"):
        opt.load_state_dict(broken)
    broken["state"][last]["exp_avg_sq"] = torch.zeros(1)
    with pytest.raises(ValueError, match="shape or dtype"):
        opt.load_state_dict(broken)
    torch.testing.assert_close(opt.state_dict()["state"], original["state"], rtol=0, atol=0)


def test_stochastic_rounding_unbiased_for_both_signs_and_reproducible() -> None:
    values = torch.tensor([1.001, -1.003, 0.0, 1.5, -0.499])
    samples = values.expand(250_000, -1)
    rounded = stochastic_round_fp32_to_bf16(samples, generator=torch.Generator().manual_seed(17))
    repeat = stochastic_round_fp32_to_bf16(samples, generator=torch.Generator().manual_seed(17))
    assert rounded.dtype == torch.bfloat16 and torch.equal(rounded, repeat)
    torch.testing.assert_close(rounded.float().mean(dim=0), values, atol=3e-5, rtol=0)
    assert torch.all(rounded[:, 2] == 0) and torch.all(rounded[:, 3] == 1.5)
    assert torch.unique(rounded[:, 0]).numel() == 2
    with pytest.raises(ValueError, match="FP32"):
        stochastic_round_fp32_to_bf16(values.bfloat16())
    with pytest.raises(FloatingPointError, match="non-finite"):
        stochastic_round_fp32_to_bf16(torch.tensor([float("inf")]))


@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_adamw_sr_bf16_converges_without_master(dtype: str) -> None:
    p = nn.Parameter(torch.full((128,), 1.5, dtype=torch.bfloat16))
    opt = BF16AdamWSR([p], lr=0.03, state_dtype=dtype)
    for _ in range(80):
        opt.zero_grad()
        (p.float() - 0.25).square().mean().backward()
        opt.step()
    assert (p.float() - 0.25).square().mean() < 0.002
    assert set(opt.state[p]) == {"exp_avg", "exp_avg_sq", "step"}
    for key in ("exp_avg", "exp_avg_sq"):
        assert opt.state[p][key].dtype == (torch.bfloat16 if dtype == "bf16" else torch.float32)
    restored = BF16AdamWSR([p], lr=0.2)
    restored.load_state_dict(deepcopy(opt.state_dict()))
    torch.testing.assert_close(restored.state[p], opt.state[p], rtol=0, atol=0)


def test_adamw_sr_sub_ulp_and_fp32_reference() -> None:
    p = nn.Parameter(torch.ones(8192, dtype=torch.bfloat16))
    p.grad = torch.ones_like(p)
    BF16AdamWSR([p], lr=1e-4, weight_decay=0).step()
    # Deterministic BF16 casting would lose every update at this scale.
    assert p.float().mean().item() == pytest.approx(0.9999, abs=3e-5)
    x = nn.Parameter(torch.randn(32))
    y = deepcopy(x)
    opt = BF16AdamWSR([x], lr=0.01, state_dtype="fp32")
    ref = torch.optim.AdamW([y], lr=0.01, betas=(0.9, 0.95), weight_decay=0.01)
    for _ in range(8):
        x.grad = torch.randn_like(x)
        y.grad = x.grad.clone()
        opt.step()
        ref.step()
    torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-7)


def test_qk_decay_only_final_pair_and_convergence() -> None:
    model = _tiny_moss()
    q, k = model.layers[-1].q_norm.weight, model.layers[-1].k_norm.weight
    with torch.no_grad():
        model.layers[0].q_norm.weight.fill_(3)
        q.fill_(2)
        k.zero_()
    before = deepcopy(model.state_dict())
    stats = apply_final_qk_norm_decay_to_one(model, decay=0.5, lr=0.5)
    assert stats["effective_decay"] == 0.25
    assert stats["q_norm_mean_before"] == 2 and stats["q_norm_mean_after"] == 1.75
    assert stats["k_norm_mean_before"] == 0 and stats["k_norm_mean_after"] == 0.25
    for _ in range(24):
        apply_final_qk_norm_decay_to_one(model, decay=0.5)
    torch.testing.assert_close(q, torch.ones_like(q))
    torch.testing.assert_close(k, torch.ones_like(k))
    for name, p in model.named_parameters():
        if p is not q and p is not k:
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)


def test_qk_decay_sub_ulp_bf16() -> None:
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module()])
    for name in ("q_norm", "k_norm"):
        norm = nn.RMSNorm(8192, dtype=torch.bfloat16)
        with torch.no_grad():
            norm.weight.fill_(2)
        setattr(model.layers[0], name, norm)
    stats = apply_final_qk_norm_decay_to_one(model)
    for name in ("q_norm", "k_norm"):
        assert stats[f"{name}_mean_after"] == pytest.approx(1.999, abs=0.00012)


def test_qk_decay_validates_both_weights_before_modifying() -> None:
    model = _tiny_moss()
    q = model.layers[-1].q_norm.weight
    with torch.no_grad():
        q.fill_(2)
    del model.layers[-1].k_norm.weight
    with pytest.raises(ValueError, match="k_norm"):
        apply_final_qk_norm_decay_to_one(model)
    assert torch.all(q == 2)
    del model.layers[-1].q_norm
    with pytest.raises(ValueError, match="q_norm"):
        apply_final_qk_norm_decay_to_one(model)
    model.layers = nn.ModuleList()
    with pytest.raises(ValueError, match="layers"):
        apply_final_qk_norm_decay_to_one(model)
    with pytest.raises(ValueError, match="layers"):
        apply_final_qk_norm_decay_to_one(nn.Module())


@pytest.mark.parametrize(
    ("mode", "dtype", "state_bytes", "fits"),
    [
        ("adamw", "fp32", 40_640_000_000, False),
        ("adamw", "bf16", 20_320_000_000, True),
        ("muon_adamw", "bf16", 10_972_800_000, True),
        ("muon_adamw", "fp32", 21_945_600_000, True),
    ],
)
def test_5080m_memory_tiers(mode: str, dtype: str, state_bytes: int, fits: bool) -> None:
    budget = estimate_moss_full_ft_memory(optim_mode=mode, state_dtype=dtype)
    gib = 1 << 30
    assert budget["weights_bytes"] == budget["grads_bytes"] == 10_160_000_000
    assert budget["optim_state_bytes"] == state_bytes
    assert budget["ema_gpu_bytes"] == 0
    assert budget["persistent_bytes"] == 20_320_000_000 + state_bytes
    assert budget["total_bytes"] == budget["persistent_bytes"] + 8 * gib
    for field in ("weights", "grads", "optim_state", "ema_gpu", "activation_est", "total"):
        assert budget[f"{field}_gib"] == budget[f"{field}_bytes"] / gib
    assert budget["fits_64gib"] is fits
    assert (budget["total_gib"] < 64) is fits


def test_default_model_meta_counts_and_frozen_ema() -> None:
    with torch.device("meta"):
        model = MOSSImageTransformer().bfloat16()
    groups = partition_moss_full_ft_params(model)
    assert groups.counts["total"] == 5_082_308_608
    assert groups.counts["frozen"] == 239_154_688
    assert groups.counts["muon"] == 4_756_340_736
    budget = estimate_moss_param_group_bytes(groups, optim_mode="adamw_sr", ema_mode="gpu", gckpt=False)
    assert budget["weights_bytes"] == 2 * groups.counts["total"]
    assert budget["grads_bytes"] == 2 * groups.counts["trainable"]
    assert budget["ema_gpu_bytes"] == budget["optim_state_bytes"] == 4 * groups.counts["trainable"]
    assert budget["activation_est_gib"] == 32
    assert not budget["fits_64gib"]


def test_invalid_settings_fail_closed() -> None:
    groups = partition_moss_full_ft_params(_small_module())
    for options, message in (
        ({"momentum": 1}, "momentum"),
        ({"ns_steps": 0}, "ns_steps"),
        ({"nesterov": 1}, "nesterov"),
        ({"momentum_dtype": "fp16"}, "dtype"),
        ({"adamw_lr": -1}, "lr"),
        ({"adamw_betas": (0.9, 1.0)}, "betas"),
        ({"adamw_eps": 0}, "eps"),
        ({"weight_decay": -0.1}, "weight_decay"),
    ):
        with pytest.raises(ValueError, match=message):
            MuonAdamW(groups, lr=0.01, **options)
    with pytest.raises(ValueError, match="lr"):
        BF16AdamWSR(_small_module().parameters(), lr=float("nan"))
    with pytest.raises(ValueError, match="matrix"):
        newton_schulz_5(torch.ones(8))
    with pytest.raises(ValueError, match="steps"):
        newton_schulz_5(torch.ones(8, 4), steps=-1)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        newton_schulz_5(torch.full((4, 2), float("nan")))
    with pytest.raises(ValueError, match="Decay"):
        apply_final_qk_norm_decay_to_one(_tiny_moss(), decay=1.1)
    for options, message in (
        ({"num_params": 0}, "num_params"),
        ({"muon_param_fraction": 1.1}, "muon_param_fraction"),
        ({"optim_mode": "unknown"}, "AdamW"),
        ({"state_dtype": "invalid"}, "dtype"),
        ({"ema_mode": "invalid"}, "EMA"),
        ({"gckpt": 1}, "gckpt"),
    ):
        with pytest.raises(ValueError, match=message):
            estimate_moss_full_ft_memory(**options)
