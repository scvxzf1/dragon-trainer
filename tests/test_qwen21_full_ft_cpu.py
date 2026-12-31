# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the standalone Qwen Image 2.1 full-FT entry point."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import diffusers
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from library.models.qwen_image_2_1.weights import load_qwen_image_2_1_transformer
from library.training import full_ft_core as ft
from library.training.full_ft_core import io
from scripts.qwen_image_2_1 import train_full_ft as runner


@pytest.fixture(scope="module", autouse=True)
def cpu_context():
    threads = torch.get_num_threads()
    rng, python_rng = torch.get_rng_state(), random.getstate()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(rng)
        random.setstate(python_rng)


def _tiny():
    return diffusers.QwenImage21Transformer2DModel(**runner.TINY_CONFIG).bfloat16()


def _run(root: Path, steps: int, *extra: str):
    assert runner.main([
        "--dry_run_cpu", "--export_dir", str(root), "--max_train_steps", str(steps), *extra,
    ]) == 0
    return json.loads((root / "STATUS.json").read_text())


def test_standalone_help_and_defaults():
    proc = subprocess.run(
        [sys.executable, runner.__file__, "--help"], capture_output=True, text=True, timeout=45, check=True,
    )
    for option in ("--dry_run_cpu", "--cfg_dropout", "--resume", "--max_train_steps", *runner.OPTIMIZERS):
        assert option in proc.stdout
    args = runner._parser().parse_args(["--dry_run_cpu"])
    runner._validate(args)
    assert args.cfg_dropout == 0.0
    assert args.lr == 5e-6
    assert args.gradient_checkpointing == "full"
    assert args.export_dir.is_relative_to("/tmp/runs")


@pytest.mark.parametrize("flags", [
    ["--cfg_dropout", "0.1"], ["--caption_dropout_rate", "nan"], ["--torch_compile"],
    ["--grad_accum", "0"], ["--max_train_steps", "0"], ["--final_qk_norm_decay", "1.1"],
])
def test_invalid_flags_fail_before_training(tmp_path, flags):
    with pytest.raises(SystemExit) as error:
        runner.main(["--dry_run_cpu", "--export_dir", str(tmp_path), *flags])
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_native_32_layer_partition_and_rgba_projections():
    with torch.device("meta"):
        model = diffusers.QwenImage21Transformer2DModel()
    groups = ft.partition_full_ft_params(model, **ft.full_ft_policy(runner.FAMILY))
    assert groups.counts["trainable"] == groups.counts["total"] > 7_000_000_000
    assert len(model.transformer_blocks) == 32
    assert runner._qk_names(model) == (
        "transformer_blocks.31.attn.norm_q.weight", "transformer_blocks.31.attn.norm_k.weight",
    )
    assert set(runner._qk_names(model)) <= dict(groups.adamw_nodecay_params).keys()
    assert "modulation.1.weight" in dict(groups.adamw_nodecay_params)
    assert "transformer_blocks.31.attn.to_q.weight" in dict(groups.muon_params)
    assert {"img_in.weight", "proj_out.weight", "txt_in.in_layer.weight"} <= dict(groups.adamw_decay_params).keys()
    shapes = runner._shapes(model)
    assert shapes["img_in.weight"] == (4096, 64)
    assert shapes["proj_out.weight"] == (64, 4096)
    assert not any("gate_up" in key for key in shapes)


@pytest.mark.parametrize(("optimizer_name", "mode"), [
    ("muon_adamw", "full"), ("bf16_adamw_sr", "every_other"), ("adafactor_fp32", "off"),
])
def test_tiny_update_and_final_gain_decay(optimizer_name, mode):
    model = _tiny()
    runner._checkpointing(model, mode)
    assert model.gradient_checkpointing == (mode != "off")
    first, last = model.transformer_blocks
    visits = Counter()

    def count_block(block, _inputs):
        visits[block] += 1

    for block in model.transformer_blocks:
        block.register_forward_pre_hook(count_block)
    with torch.no_grad():
        for block in (first, last):
            block.attn.norm_q.weight.fill_(2)
            block.attn.norm_k.weight.fill_(2)
    before = first.attn.to_q.weight.detach().clone()
    groups = ft.partition_full_ft_params(model, **ft.full_ft_policy(runner.FAMILY))
    optimizer, masters = ft.build_full_ft_optimizer(model, groups, optimizer=optimizer_name, lr=1e-2)
    assert runner._backward(model, runner._synthetic_batch(), grad_accum=1) > 0
    assert (visits[first], visits[last]) == {"full": (2, 2), "every_other": (2, 1), "off": (1, 1)}[mode]
    assert all(p.grad is not None for p in model.parameters())
    assert ft.step_full_ft_optimizer(
        model, optimizer, masters, final_qk_norm_decay=1, qk_names=runner._qk_names(model),
    ) > 0
    assert not torch.equal(first.attn.to_q.weight, before)
    assert all(p.grad is None for p in model.parameters())
    for name in runner._qk_names(model):
        assert torch.all(model.get_parameter(name) == 1)
        if masters:
            assert torch.all(masters[name] == 1)
    assert torch.all(first.attn.norm_q.weight > 1.5)
    assert torch.all(first.attn.norm_k.weight > 1.5)


def _write_pair(root, *, rate=0.0, family=runner.FAMILY):
    latent = runner.QwenImage21LatentCache(True, 1, False)
    latent.save_latents_to_disk(
        str(root / "a_b_0128x0112_qwen_image_2_1.npz"), torch.randn(64, 4, 6),
        (128, 112), (0, 0, 96, 64), key_reso_suffix="_4x6", cache_identity={"family": family},
    )
    save_file(
        {"hiddens": torch.randn(5, 4096).bfloat16(), "mask": torch.ones(5, dtype=torch.bool),
         "caption_dropout_rate": torch.tensor(rate)},
        root / "a_b_qwen_image_2_1_te.safetensors",
        metadata=runner.QwenImage21TextCache()._cache_metadata(),
    )


def test_native_cache_and_flow_on_non_square_bucket(tmp_path):
    _write_pair(tmp_path)
    data = runner.OfflineCache(tmp_path)
    x, hidden, mask = data[0]
    assert x.shape == (1, 64, 4, 6)
    assert hidden.shape == (1, 5, 4096)
    assert mask.shape == (1, 5)
    assert runner._backward(_tiny(), data[1], grad_accum=2) > 0


def test_reject_cached_caption_dropout_and_wrong_family(tmp_path):
    _write_pair(tmp_path, rate=0.1)
    with pytest.raises(ValueError, match="caption_dropout_rate=0"):
        runner.OfflineCache(tmp_path)
    _write_pair(tmp_path, family="moss_image")
    with pytest.raises(ValueError, match="Wrong latent cache family"):
        runner.OfflineCache(tmp_path)


def test_export_header_only_preserves_rgba_and_measures_delta(tmp_path, monkeypatch):
    reads = []

    @contextmanager
    def descriptors_only(*args, **kwargs):
        with safe_open(*args, **kwargs) as handle:
            reads.append(handle.keys())
            # Expose only descriptors from the real staged file. Payload reads must fail.
            yield SimpleNamespace(keys=handle.keys, metadata=handle.metadata, get_slice=handle.get_slice)

    monkeypatch.setattr(io, "safe_open", descriptors_only)
    status = _run(tmp_path, 1, "--no_save_state")
    assert status["status"] == "completed"
    assert status["verified"] == "header-only"
    assert status["cfg_dropout"] == 0.0
    assert status["resume"] is None
    assert ".SYNC_STATE" not in {file.name for file in tmp_path.iterdir()}
    expected = runner._shapes(_tiny())
    assert len(reads) == 1 and set(reads[0]) == expected.keys()
    info = ft.verify_safetensors_header(tmp_path / runner.FINAL_NAME, expected_shapes=expected)
    assert info["metadata"]["caption_dropout_rate"] == "0.0"
    assert info["metadata"]["ss_model_family"] == runner.FAMILY
    assert info["num_tensors"] == status["num_tensors"] == len(expected)
    delta = json.loads((tmp_path / "weight_delta.json").read_text())
    assert delta["changed_count"] > 0 and delta["max_abs_delta"] > 0
    assert {"img_in.weight", "proj_out.weight"} <= delta["rms_delta_by_name"].keys()
    broken = load_file(tmp_path / runner.FINAL_NAME)
    del broken["proj_out.weight"]
    save_file(broken, tmp_path / "incomplete.safetensors")
    with pytest.raises(ValueError, match=r"missing=.*proj_out\.weight"):
        ft.verify_safetensors_header(tmp_path / "incomplete.safetensors", expected_shapes=expected)


def test_export_preserves_additional_rgba_keys(tmp_path):
    # The native model encodes RGBA via the VAE. Exercise the exporter with extra
    # named tensors as well to catch filtering based on a hard-coded DiT key list.
    model = _tiny()
    model.rgba = torch.nn.Linear(64, 64, dtype=torch.bfloat16)
    shapes = runner._shapes(model)
    tracker = runner._tracker(model)
    tracker.capture(model)
    args = runner._parser().parse_args([
        "--dry_run_cpu", "--export_dir", str(tmp_path), "--max_train_steps", "1", "--no_save_state",
    ])
    runner._save(args, runner._config(args, None), model, None, {}, tracker, shapes, {"step": 1})
    exported = load_file(tmp_path / runner.FINAL_NAME)
    assert exported.keys() == shapes.keys()
    assert torch.equal(exported["rgba.weight"], model.rgba.weight)
    assert torch.equal(exported["rgba.bias"], model.rgba.bias)


def test_single_file_inference_loader_and_diffusers_directory(tmp_path, monkeypatch):
    _run(tmp_path, 1)
    path = tmp_path / runner.FINAL_NAME
    # Only scale down the no-argument constructor used for a single file. Keep the
    # actual family loader, validation, meta materialization and tensor reads.
    cls = diffusers.QwenImage21Transformer2DModel
    with monkeypatch.context() as patch:
        patch.setattr(diffusers, "QwenImage21Transformer2DModel", partial(cls, **runner.TINY_CONFIG))
        model = load_qwen_image_2_1_transformer(str(path), dtype=torch.bfloat16, device="cpu")
    weights = load_file(path)
    assert model.state_dict().keys() == weights.keys()
    assert all(torch.equal(tensor, weights[key]) for key, tensor in model.state_dict().items())
    root = tmp_path / "diffusers"
    model.save_pretrained(root / "transformer")
    runner._check_dense_source(root, runner._shapes(model))
    reloaded = load_qwen_image_2_1_transformer(str(root), dtype=torch.bfloat16, device="cpu")
    assert all(torch.equal(tensor, weights[key]) for key, tensor in reloaded.state_dict().items())
    assert runner._backward(reloaded.train(), runner._synthetic_batch(), 1) > 0


@pytest.mark.parametrize("optimizer", runner.OPTIMIZERS)
def test_resume_matches_uninterrupted_including_delta(tmp_path, optimizer, capsys):
    options = ("--grad_accum", "2", "--optimizer", optimizer, "--lr", "0.001",
               "--gradient_checkpointing", "every_other", "--final_qk_norm_decay", "0.01")
    split, direct = tmp_path / "split", tmp_path / "direct"
    first = _run(split, 1, *options)
    second = _run(split, 2, *options, "--resume", first["resume"])
    full = _run(direct, 2, *options, "--save_every", "1")
    assert second["step"] == 2 and second["data_cursor"] == 4
    assert second["loss"] == full["loss"]
    assert second["grad_norm"] == full["grad_norm"]
    assert (split / "weight_delta.json").read_bytes() == (direct / "weight_delta.json").read_bytes()
    actual, expected = load_file(second["model"]), load_file(full["model"])
    assert actual.keys() == expected.keys()
    assert all(torch.equal(actual[key], expected[key]) for key in expected)
    assert (Path(first["resume"]) / "model.safetensors").is_file()
    with pytest.raises(SystemExit) as error:
        _run(tmp_path / "invalid", 2, *options, "--resume", first["resume"], "--grad_accum", "1")
    assert error.value.code == 2
    assert "Resume training options or cache manifest mismatch" in capsys.readouterr().err


def test_resume_rejects_mixed_checkpoints_from_the_same_step(tmp_path, capsys):
    left = Path(_run(tmp_path / "left", 1)["resume"])
    right = Path(_run(tmp_path / "right", 1)["resume"])
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    (mixed / "trainer_state.pt").hardlink_to(left / "trainer_state.pt")
    (mixed / "model.safetensors").hardlink_to(right / "model.safetensors")
    with pytest.raises(SystemExit) as error:
        _run(tmp_path / "restarted", 2, "--resume", str(mixed))
    assert error.value.code == 2
    assert "metadata mismatch" in capsys.readouterr().err
