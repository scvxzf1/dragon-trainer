# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for policy-driven full fine-tuning, restart and atomic exports."""

from __future__ import annotations

import math
import random
from argparse import Namespace
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import fields
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from library.training import full_ft_core as ft
from library.training.full_ft_core import io


@pytest.fixture(autouse=True)
def _isolate_random_streams():
    previous = random.getstate()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(47)
        try:
            yield
        finally:
            random.setstate(previous)


def _model(dtype=torch.float32):
    model = nn.Module()
    model.input = nn.Linear(4, 4)
    block = nn.Module()
    block.proj = nn.Linear(4, 6)
    block.q_norm = nn.RMSNorm(4)
    block.k_norm = nn.RMSNorm(4)
    block.embed = nn.Linear(4, 4)
    block.modulation = nn.Linear(4, 4)
    model.layers = nn.ModuleList([block])
    model.text_embedder = nn.Linear(4, 4)
    return model.to(dtype)


def test_policy_groups_and_aliases():
    model = _model().requires_grad_(False)
    model.layers[0].alias = model.layers[0].proj
    model.text_embedder_extra = nn.Linear(2, 2)
    groups = ft.partition_full_ft_params(model, **ft.full_ft_policy("moss_image"))
    assert [f.name for f in fields(groups)] == [
        "muon_params", "adamw_decay_params", "adamw_nodecay_params", "frozen_params",
    ]
    assert list(dict(groups.muon_params)) == ["layers.0.proj.weight"]
    assert set(dict(groups.adamw_decay_params)) == {"input.weight", "layers.0.embed.weight", "text_embedder_extra.weight"}
    assert "layers.0.modulation.weight" in dict(groups.adamw_nodecay_params)
    assert groups.counts["total"] == sum(p.numel() for p in model.parameters())
    assert groups.counts["trainable"] == sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert groups.counts["frozen"] == 20
    assert all(not p.requires_grad for _, p in groups.frozen_params)
    assert not ft.partition_full_ft_params(model).muon_params
    model.text_embedder.alias = model.layers[0].proj
    flags = [p.requires_grad for p in model.parameters()]
    with pytest.raises(ValueError, match="shared parameter"):
        ft.partition_full_ft_params(model, frozen_prefixes=("text_embedder",))
    assert flags == [p.requires_grad for p in model.parameters()]


@pytest.mark.parametrize("frozen", [True, False])
def test_invalid_dtype_never_partially_changes_flags(frozen):
    model = _model().requires_grad_(False)
    model.text_embedder.half()
    with pytest.raises(ValueError, match="text_embedder.weight.*BF16 or FP32"):
        ft.partition_full_ft_params(model, frozen_prefixes=("text_embedder",) if frozen else ())
    assert not any(p.requires_grad for p in model.parameters())
    with pytest.raises(ValueError, match="empty"):
        ft.partition_full_ft_params(nn.Module())


@pytest.mark.parametrize(("family", "blocks", "modulation"), [
    ("anima", "blocks", "adaln_modulation"),
    ("z_image", "layers", "adaLN_modulation"),
    ("qwen_image_2_1", "transformer_blocks", "img_mod"),
    ("krea2_raw", "blocks", "mod"),
])
def test_family_policies(family, blocks, modulation):
    model = nn.Module()
    layer = nn.Module()
    layer.proj = nn.Linear(2, 2)
    setattr(layer, modulation, nn.Linear(2, 2))
    setattr(model, blocks, nn.ModuleList([layer]))
    model.llm_adapter = nn.Linear(2, 2)
    model.llm_adapter_extra = nn.Linear(2, 2)
    groups = ft.partition_full_ft_params(model, **ft.full_ft_policy(family))
    assert list(dict(groups.muon_params)) == [f"{blocks}.0.proj.weight"]
    assert f"{blocks}.0.{modulation}.weight" in dict(groups.adamw_nodecay_params)
    assert model.llm_adapter_extra.weight.requires_grad
    assert model.llm_adapter.weight.requires_grad == (family != "anima")
    assert groups.counts["frozen"] == (6 if family == "anima" else 0)


@pytest.mark.parametrize("kind", ["muon_adamw", "bf16_adamw_sr", "adafactor_fp32"])
def test_anima_frozen_qk_rejected_before_grad_transfer_or_update(kind):
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Linear(2, 2)])
    model.llm_adapter = nn.ModuleDict({"q_norm": nn.RMSNorm(2), "k_norm": nn.RMSNorm(2)})
    model.llm_adapter.q_norm.weight.detach().fill_(2)
    groups = ft.partition_full_ft_params(model, **ft.full_ft_policy("anima"))
    optimizer, masters = ft.build_full_ft_optimizer(model, groups, optimizer=kind, lr=0.01)
    for p in model.blocks.parameters():
        p.grad = torch.ones_like(p)
    original, original_masters = deepcopy(model.state_dict()), deepcopy(masters)
    with pytest.raises(ValueError, match="distinct trainable"):
        ft.step_full_ft_optimizer(
            model, optimizer, masters, final_qk_norm_decay=0.25,
            qk_names=("llm_adapter.q_norm.weight", "llm_adapter.k_norm.weight"),
        )
    assert not optimizer.state and all(p.grad is None for p in masters.values())
    assert all(p.grad is not None and torch.all(p.grad == 1) for p in model.blocks.parameters())
    torch.testing.assert_close(model.state_dict(), original, rtol=0, atol=0)
    torch.testing.assert_close(masters, original_masters, rtol=0, atol=0)


def test_anima_unsafe_lr_and_unknown_family_rejected():
    with pytest.raises(ValueError, match="llm_adapter_lr"):
        ft.full_ft_policy("anima", llm_adapter_lr=1e-6)
    with pytest.raises(ValueError, match="prefixes"):
        ft.partition_full_ft_params(_model(), frozen_prefixes="llm_adapter")
    with pytest.raises(ValueError, match="family"):
        ft.full_ft_policy("other")


def _step(model, optimizer, masters):
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.randn_like(p)
    return ft.step_full_ft_optimizer(model, optimizer, masters, max_grad_norm=0.9, final_qk_norm_decay=0.01)


@pytest.mark.parametrize("kind", ["muon_adamw", "bf16_adamw_sr", "adafactor_fp32"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_match_moss_step_and_exact_resume(kind, dtype, tmp_path):
    """Compare against the unchanged runner, including FP32 master order and stochastic writes."""
    from scripts.moss_image import train_full_ft as runner

    model = _model(dtype)
    reference = deepcopy(model)
    options = dict(
        optimizer=kind, lr=0.01, weight_decay=0.03, adamw_lr=0.003 if kind == "muon_adamw" else None,
        momentum_dtype="fp32", state_dtype="bf16", muon_ns_steps=3,
    )
    args = Namespace(**options, final_qk_norm_decay=0.01, max_grad_norm=0.9)
    moss_groups = runner.partition_moss_full_ft_params(reference)
    params = {n: p for n, p in reference.named_parameters() if p.requires_grad}
    baseline, ref_masters = runner._optimizer(args, moss_groups, params)
    groups = ft.partition_full_ft_params(model, **ft.full_ft_policy("moss_image"))
    optimizer, masters = ft.build_full_ft_optimizer(model, groups, **options)
    rng = torch.get_rng_state()
    for p in params.values():
        p.grad = torch.randn_like(p)
    norm = runner._update(args, reference, baseline, params, ref_masters)
    after = torch.get_rng_state()
    torch.set_rng_state(rng)
    assert _step(model, optimizer, masters) == norm
    assert torch.equal(torch.get_rng_state(), after)
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(masters, ref_masters, rtol=0, atol=0)
    assert optimizer.state_dict()["param_groups"] == baseline.state_dict()["param_groups"]
    torch.testing.assert_close(optimizer.state_dict()["state"], baseline.state_dict()["state"], rtol=0, atol=0)

    path = tmp_path / "model.safetensors"
    ft.save_full_ft_safetensors(model, path)
    torch.save(ft.full_ft_state_dict(model, optimizer, masters), tmp_path / "resume.pt")
    next_norm = _step(model, optimizer, masters)
    restored = _model(dtype)
    restored.load_state_dict(load_file(path))
    groups = ft.partition_full_ft_params(restored, **ft.full_ft_policy("moss_image"))
    opt, copies = ft.build_full_ft_optimizer(restored, groups, **options)
    state = torch.load(tmp_path / "resume.pt", map_location="cpu", weights_only=True)
    ft.load_full_ft_state_dict(state, restored, opt, copies)
    assert _step(restored, opt, copies) == next_norm
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(copies, masters, rtol=0, atol=0)
    torch.testing.assert_close(opt.state_dict()["state"], optimizer.state_dict()["state"], rtol=0, atol=0)


def test_reject_bad_gradient_and_restart_before_master_changes():
    model = _model(torch.bfloat16)
    groups = ft.partition_full_ft_params(model)
    optimizer, masters = ft.build_full_ft_optimizer(model, groups, optimizer="adafactor_fp32", lr=0.01)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    model.text_embedder.bias.grad[-1] = torch.inf
    with pytest.raises(FloatingPointError, match="gradient"):
        ft.step_full_ft_optimizer(model, optimizer, masters)
    assert not optimizer.state and all(p.grad is None for p in masters.values())
    _step(model, optimizer, masters)
    state = deepcopy(ft.full_ft_state_dict(model, optimizer, masters))
    state["master_params"]["text_embedder.bias"][-1] = torch.nan
    before = deepcopy(masters)
    with pytest.raises(ValueError, match="Invalid resume FP32"):
        ft.load_full_ft_state_dict(state, model, optimizer, masters)
    torch.testing.assert_close(masters, before, rtol=0, atol=0)


def test_absolute_learning_rate_and_custom_final_norm_paths():
    assert [ft.full_ft_lr(0.1, step=i, max_steps=2) for i in range(3)] == [0.1] * 3
    assert [ft.full_ft_lr(0.1, step=i, max_steps=2, schedule="cosine") for i in range(3)] == pytest.approx(
        [0.1, 0.05, 0.0]
    )
    with pytest.raises(ValueError, match="schedule"):
        ft.full_ft_lr(1.0, step=0, max_steps=1, schedule="bad")
    block = nn.ModuleDict({"norm_q": nn.RMSNorm(4), "norm_k": nn.RMSNorm(4)})
    with torch.no_grad():
        block.norm_q.weight.fill_(2)
        block.norm_k.weight.zero_()
    stats = ft.apply_final_qk_norm_decay_to_one(block, decay=0.25, qk_names=("norm_q.weight", "norm_k.weight"))
    assert stats["q_norm_mean_after"] == 1.75 and stats["k_norm_mean_after"] == 0.25


def test_export_schema_and_buffer_omission(tmp_path):
    model = _model()
    model.register_buffer("position_ids", torch.arange(8))
    model.input.weight = nn.Parameter(model.input.weight.T)
    expected = model.state_dict()
    path = tmp_path / "nested" / "step.safetensors"
    tags = {"ss_model_family": "z_image", "step": 7}
    state = ft.collect_export_state_dict(model, expected_shapes=expected, exclude_buffers="position_ids")
    assert state.keys() == expected.keys() - {"position_ids"}
    assert all(t.device.type == "cpu" and t.is_contiguous() and t.dtype == torch.bfloat16 for t in state.values())
    info = ft.save_full_ft_safetensors(model, path, metadata=tags, expected_shapes=state, exclude_buffers=("position_ids",))
    assert info["num_bytes"] == path.stat().st_size
    assert info["verify_report"] == ft.verify_safetensors_header(path, expected_shapes=state, metadata=tags)
    assert info["verify_report"]["metadata"]["step"] == "7"
    torch.testing.assert_close(load_file(path), state, rtol=0, atol=0)
    with pytest.raises(ValueError, match="metadata"):
        ft.verify_safetensors_header(path, metadata={"step": 8})
    with pytest.raises(ValueError, match="dtype mismatch"):
        ft.verify_safetensors_header(path, expected_dtype=torch.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        ft.save_full_ft_safetensors(state, path, expected_shapes=state | {"input.weight": (3,)}, verify=False)
    with pytest.raises(ValueError, match="exclude"):
        ft.collect_export_state_dict(model, exclude_buffers="input.weight")
    with pytest.raises(ValueError, match="requires verify"):
        ft.save_full_ft_safetensors(state, path, verify=False, readback_finite=True)


@pytest.mark.parametrize("key", ["LoRA_up", "weight_scale", "quant_state", "extra_quant_scale", "quant_map", "nested_absmax", "secret"])
def test_forbidden_even_if_excluded_or_verification_disabled(tmp_path, key):
    model = nn.Linear(4, 4)
    model.register_buffer(key, torch.ones(1))
    path = tmp_path / "bad.safetensors"
    with pytest.raises(ValueError, match=key):
        ft.save_full_ft_safetensors(model, path, exclude_buffers=key, forbidden_prefixes=("secret",), verify=False)
    assert not path.exists()
    save_file(model.bfloat16().state_dict(), path)
    with pytest.raises(ValueError, match=key):
        ft.verify_safetensors_header(path, forbidden_prefixes=("secret",))


@pytest.mark.parametrize("prefix", ["model.diffusion_model.", "transformer.", "net."])
def test_default_wrapper_prefixes_rejected_on_export_and_header_read(tmp_path, prefix):
    path = tmp_path / "wrapped.safetensors"
    state = {prefix + "proj.weight": torch.ones(2, dtype=torch.bfloat16)}
    with pytest.raises(ValueError, match="Forbidden"):
        ft.save_full_ft_safetensors(state, path, verify=False)
    assert not path.exists()
    save_file(state, path)
    with pytest.raises(ValueError, match="Forbidden"):
        ft.verify_safetensors_header(path)
    assert ft.verify_safetensors_header(path, forbidden_prefixes=())["num_tensors"] == 1


def test_default_verification_avoids_payload_and_checks_exact_length(tmp_path, monkeypatch):
    path = tmp_path / "weights.safetensors"
    reads = []

    @contextmanager
    def tracked_open(*args, **kwargs):
        with safe_open(*args, **kwargs) as handle:
            class Reader:
                keys = handle.keys
                metadata = handle.metadata
                get_slice = handle.get_slice

                @staticmethod
                def get_tensor(name):
                    reads.append(name)
                    return handle.get_tensor(name)

            yield Reader()

    monkeypatch.setattr(io, "safe_open", tracked_open)
    monkeypatch.setattr(io, "_CHUNK", 3)
    model = nn.Linear(7, 5)
    ft.save_full_ft_safetensors(model, path)
    assert reads == []
    ft.save_full_ft_safetensors(model, path, readback_finite=True)
    assert sorted(reads) == ["bias", "weight"]
    with path.open("ab") as out:
        out.write(b"extra")
    with pytest.raises(ValueError, match="header|size mismatch"):
        ft.verify_safetensors_header(path)


@pytest.mark.parametrize("fault", [torch.nan, torch.inf, -torch.inf])
def test_finite_after_narrowing_and_failed_readback_are_atomic(tmp_path, monkeypatch, fault):
    path = tmp_path / "keep.safetensors"
    state = {"proj": torch.ones(32)}
    ft.save_full_ft_safetensors(state, path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="NaN/Inf"):
        ft.save_full_ft_safetensors({"proj": torch.full((1,), torch.finfo(torch.float32).max)}, path, verify=False)

    def corrupt(weights, staged, *, metadata):
        assert Path(staged).parent == path.parent and Path(staged) != path
        assert path.read_bytes() == original
        bad = weights["proj"].clone()
        bad[-1] = fault
        save_file({"proj": bad}, staged, metadata=metadata)

    monkeypatch.setattr(io, "save_file", corrupt)
    monkeypatch.setattr(io, "_CHUNK", 5)
    with pytest.raises(ValueError, match="NaN/Inf.*proj"):
        ft.save_full_ft_safetensors(state, path, readback_finite=True)
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]


def test_chunked_element_weighted_delta_and_reference_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "_CHUNK", 3)
    before, after = tmp_path / "before.safetensors", tmp_path / "after.safetensors"
    state = {"a": torch.zeros(9), "b": torch.zeros(1), "c": torch.zeros(6)}
    ft.save_full_ft_safetensors(state, before)
    state["a"][-1], state["b"][0] = -3, 4
    ft.save_full_ft_safetensors(state, after)
    delta = ft.compute_weight_delta_summary(after, before, sample_names=["a"])
    assert delta["changed_tensors"] == 2 and delta["unchanged_tensors"] == 1
    assert delta["rms_delta"] == 5 / math.sqrt(16) and delta["max_abs_delta"] == 4
    assert delta["sample_deltas"] == {"a": {"rms_delta": 1.0, "max_abs_delta": 3.0}}
    ft.save_full_ft_safetensors({"a": torch.ones(9)}, before)
    with pytest.raises(ValueError, match="mismatch"):
        ft.compute_weight_delta_summary(after, before)
