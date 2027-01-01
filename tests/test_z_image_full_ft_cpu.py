# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the standalone Z-Image full-FT entry point."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from library.models.family_registry import get_model_family_spec
from library.training import full_ft_core as ft
from library.training.full_ft_core import io
from scripts.z_image import train_full_ft as runner


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_workload():
    previous = torch.get_num_threads()
    original_rng = random.getstate()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(previous)
    random.setstate(original_rng)


def test_help():
    result = subprocess.run(
        [sys.executable, runner.__file__, "--help"], capture_output=True, text=True, timeout=40, check=True,
    )
    for option in ("--dry_run_cpu", "--resume", "--export_dir", "--gradient_checkpointing", "--max_train_steps"):
        assert option in result.stdout


def test_dry_run_partitions_production_geometry(tmp_path, capsys):
    dest = tmp_path / "unused"
    assert runner.main(["--dry_run_cpu", "--export_dir", str(dest)]) == 0
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert result["layers"] == 30
    assert result["total"] == result["trainable"] == 6_154_908_736
    assert result["muon"] > result["adamw_nodecay"] > result["adamw_decay"] > 0
    assert result["frozen"] == 0
    assert not dest.exists()
    assert runner._parser().parse_args([]).discrete_flow_shift == 6.0


@pytest.fixture(scope="module")
def tiny_dit(tmp_path_factory):
    from diffusers import ZImageTransformer2DModel

    torch.random.default_generator.manual_seed(37)
    # Retain all 30+2+2 blocks and the real text/latent contract, shrink only the hidden width.
    model = ZImageTransformer2DModel(
        dim=32, n_heads=2, n_kv_heads=2, n_layers=30, n_refiner_layers=2,
        axes_dims=[4, 6, 6], axes_lens=[128, 64, 64],
    ).bfloat16()
    with torch.no_grad():
        for layer in model.layers:
            layer.attention.norm_q.weight.fill_(1.5)
            layer.attention.norm_k.weight.fill_(0.75)
    path = tmp_path_factory.mktemp("source")
    model.save_pretrained(path, safe_serialization=True)
    return path


def _reload(path: Path):
    return runner.weights.load_z_image_transformer(str(path), device="cpu", dtype=torch.bfloat16)


def test_partition_and_explicit_freeze(tiny_dit):
    model = _reload(tiny_dit)
    groups = runner._partition(model)
    assert not groups.frozen_params and all(p.requires_grad for p in model.parameters())
    for stack in ("layers", "noise_refiner", "context_refiner"):
        assert f"{stack}.0.attention.to_q.weight" in dict(groups.muon_params)
    assert "all_x_embedder.2-1.weight" in dict(groups.adamw_decay_params)
    nodecay = dict(groups.adamw_nodecay_params)
    assert "all_x_embedder.2-1.bias" in nodecay
    assert "layers.0.adaLN_modulation.0.weight" in nodecay
    assert runner._qk_names(model) == ("layers.29.attention.norm_q.weight", "layers.29.attention.norm_k.weight")
    assert all(key in nodecay for key in runner._qk_names(model))

    policy = ft.full_ft_policy("z_image")
    policy["frozen_prefixes"] = ("context_refiner",)
    frozen = ft.partition_full_ft_params(model, **policy)
    assert frozen.counts["frozen"] == sum(p.numel() for p in model.context_refiner.parameters())
    assert all(not p.requires_grad for _, p in frozen.frozen_params)
    assert all(p.requires_grad for _, p in frozen.muon_params)


def _make_pair(root: Path, index: int, *, dropout: float = 0) -> None:
    root.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(index)
    latent = torch.randn(16, 8, 16, generator=generator)
    if index % 2:
        latent = latent.unsqueeze(1)
    np.savez(
        root / f"photo_{index}_0192x0096_z_image.npz", latents_8x16=latent.numpy(),
        original_size_8x16=[192, 96], crop_ltrb_8x16=[0, 0, 192, 96],
    )
    save_file(
        {
            "hiddens": torch.randn(32, 2560, generator=generator).bfloat16(),
            "mask": torch.arange(32) < 32 - index,
            "caption_dropout_rate": torch.tensor(dropout, dtype=torch.float32),
        },
        root / f"photo_{index}_z_image_te.safetensors",
        metadata=get_model_family_spec("z_image").text_cache.metadata("z_image"),
    )


@pytest.fixture
def cache(tmp_path):
    root = tmp_path / "cache"
    for index in range(3):
        _make_pair(root / "nested", index)
    return root


def test_paired_sidecars_and_caption_contract(cache):
    data = runner.OfflineCache(cache)
    for cursor in range(4):
        batch, prompts = data[cursor]
        assert batch.shape == (1, 16, 1, 8, 16)
        assert prompts[0].shape == (32 - cursor % 3, 2560)
    _make_pair(cache / "nested", 0, dropout=0.1)
    with pytest.raises(ValueError, match="caption_dropout_rate"):
        data[0]
    np.savez(cache / "orphan_0192x0096_z_image.npz", latents_8x16=np.zeros((16, 8, 16)))
    with pytest.raises(ValueError, match="Missing paired"):
        runner.OfflineCache(cache)


def _args(cache: Path, dest: Path, *, steps=1, optimizer="muon_adamw", checkpointing="full"):
    return [
        "--device", "cpu", "--cache_dir", str(cache), "--export_dir", str(dest),
        "--optimizer", optimizer, "--gradient_checkpointing", checkpointing,
        "--lr", "0.01", "--max_train_steps", str(steps),
    ]


@pytest.mark.parametrize(("optimizer", "checkpointing"), [
    ("muon_adamw", "full"), ("bf16_adamw_sr", "every_other"), ("adafactor_fp32", "off"),
])
def test_update_export_and_cold_inference(tiny_dit, cache, tmp_path, monkeypatch, optimizer, checkpointing):
    checks = []
    verify = io.verify_safetensors_header

    def observe_header(path, **kwargs):
        result = verify(path, **kwargs)
        checks.append((kwargs["readback_finite"], result["metadata"]))
        return result

    monkeypatch.setattr(io, "verify_safetensors_header", observe_header)
    dest = tmp_path / "run"
    args = _args(cache, dest, optimizer=optimizer, checkpointing=checkpointing)
    assert runner.main([*args, "--dit", str(tiny_dit), "--final_qk_norm_decay", "1", "--no-save_state"]) == 0
    assert len(checks) == 1 and checks[0][0] is False
    assert checks[0][1]["optimizer"] == optimizer
    status = json.loads((dest / "STATUS.json").read_text())
    assert status["status"] == "completed" and status["step"] == status["data_cursor"] == 1
    assert status["resume"] is None
    assert status["verification"] == "header-only" and status["grad_norm"] > 0
    delta = json.loads((dest / "weight_delta.json").read_text())
    assert delta["changed_count"] > 0 and delta["max_abs_delta"] > 0
    assert delta["rms_delta_by_name"]["layers.0.attention.to_q.weight"] > 0

    model = _reload(Path(status["dit"])).eval()
    for name in runner._qk_names(model):
        assert torch.all(model.get_parameter(name) == 1)
    assert not torch.all(model.layers[0].attention.norm_q.weight == 1)
    latent, prompts = runner.OfflineCache(cache)[0]
    with torch.no_grad():
        pred = runner.family.forward_for_loss(model, latent.bfloat16(), prompts, torch.tensor([0.5]))
    assert pred.shape == latent.shape and torch.isfinite(pred).all()


@pytest.mark.parametrize("optimizer", ["muon_adamw", "bf16_adamw_sr", "adafactor_fp32"])
def test_resume_exact_accumulated_step_and_original_delta(tiny_dit, cache, tmp_path, capsys, optimizer):
    uninterrupted, restarted = tmp_path / "full", tmp_path / "restart"
    options = ["--grad_accum", "2", "--final_qk_norm_decay", "0.1", "--save_every_n_steps", "1"]

    def train_to_two(dest, *source):
        args = _args(cache, dest, steps=2, optimizer=optimizer, checkpointing="every_other")
        return runner.main(args + options + list(source))

    assert train_to_two(uninterrupted, "--dit", str(tiny_dit)) == 0
    state = uninterrupted / "state-step00000001"
    assert train_to_two(restarted, "--resume", str(state)) == 0
    reference = json.loads((uninterrupted / "STATUS.json").read_text())
    resumed = json.loads((restarted / "STATUS.json").read_text())
    assert resumed["step"] == 2 and resumed["data_cursor"] == 4
    assert reference["loss"] == resumed["loss"] and reference["grad_norm"] == resumed["grad_norm"]
    expected = load_file(Path(reference["dit"]) / runner._WEIGHTS)
    actual = load_file(Path(resumed["dit"]) / runner._WEIGHTS)
    assert expected.keys() == actual.keys()
    assert all(torch.equal(expected[name], actual[name]) for name in expected)
    assert (uninterrupted / "weight_delta.json").read_bytes() == (restarted / "weight_delta.json").read_bytes()

    args = _args(cache, restarted, steps=3, optimizer=optimizer, checkpointing="every_other")
    with pytest.raises(SystemExit) as exc:
        runner.main(args + options + ["--resume", str(state), "--grad_accum", "1"])
    assert exc.value.code == 2
    assert "Resume training config" in capsys.readouterr().err
