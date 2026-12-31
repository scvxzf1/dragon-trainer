# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the standalone Anima dense training path and checkpoint contract."""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from library.models.family_registry import get_model_family_spec
from scripts.anima import train_full_ft as ft


@pytest.fixture(scope="module", autouse=True)
def _cpu_threads_and_rng():
    threads = torch.get_num_threads()
    rng = random.getstate()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(rng)
        torch.set_num_threads(threads)


def test_cli_help_and_safe_defaults():
    result = subprocess.run(
        [sys.executable, str(Path(ft.__file__).resolve()), "--help"], timeout=45, check=True,
        capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    for flag in ("--allow_unfreeze_llm_adapter", "--dry_run_cpu", "--resume", "--final_qk_norm_decay"):
        assert flag in result.stdout
    parser = ft._parser()
    args = parser.parse_args([])
    assert not args.allow_unfreeze_llm_adapter
    assert args.optimizer == "bf16_adamw_sr" and args.lr == 5e-6
    assert ft._config(args, None)["llm_adapter_lr"] == 0
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--allow_unfreeze"])
    assert exc.value.code == 2
    with pytest.raises(ValueError, match="cannot use real"):
        ft._validate(parser.parse_args(["--dry_run_cpu", "--dit", "model.safetensors"]))


@pytest.mark.parametrize("optimizer,mode,flags", [
    ("bf16_adamw_sr", "full", [True, True]),
    ("muon_adamw", "every_other", [True, False]),
    ("adafactor_fp32", "off", [False, False]),
])
def test_one_step_preserves_adapter_and_decays_final_gains(optimizer, mode, flags):
    torch.default_generator.manual_seed(17)
    args = ft._parser().parse_args(["--dry_run_cpu", "--gradient_checkpointing", mode])
    model = ft._load_model(args)
    assert [b.gradient_checkpointing for b in model.blocks] == flags
    groups = ft._partition(model)
    opt, masters = ft.core.build_full_ft_optimizer(model, groups, optimizer=optimizer, lr=1e-2)
    assert all(not name.startswith("llm_adapter.") for g in opt.param_groups for name in g["param_names"])
    assert not any(name.startswith("llm_adapter.") for name in masters)
    adapter = {k: v.clone() for k, v in model.llm_adapter.named_parameters()}
    assert adapter and all(not p.requires_grad for p in model.llm_adapter.parameters())
    old = model.final_layer.linear.weight.detach().clone()
    qk = ft._qk_names(model)
    with torch.no_grad():
        for key in qk:
            model.get_parameter(key).fill_(1.25)
            if masters:
                masters[key].fill_(1.25)
    tracker = ft._tracker(model)
    tracker.capture(model)
    assert ft._backward(model, ft._synthetic_batch(17, 0), 1) > 0
    assert all(p.grad is None for p in model.llm_adapter.parameters())
    norm = ft.core.step_full_ft_optimizer(model, opt, masters, final_qk_norm_decay=1, qk_names=qk)
    assert norm > 0 and not torch.equal(old, model.final_layer.linear.weight)
    for key in qk:
        assert torch.all(model.get_parameter(key) == 1)
        if masters:
            assert torch.all(masters[key] == 1)
    for key, weight in model.llm_adapter.named_parameters():
        assert torch.equal(weight, adapter[key])
    report = ft._delta(model, tracker, False)
    assert report["llm_adapter_checked"] == len(adapter) and report["llm_adapter_changed"] == 0
    with torch.no_grad():
        model.llm_adapter.embed.weight[0, 0] += 1
    with pytest.raises(RuntimeError, match="llm_adapter_changed=1"):
        ft._delta(model, tracker, False)


def _train(root, steps, *extra):
    argv = ["--dry_run_cpu", "--export_dir", str(root), "--max_train_steps", str(steps), *extra]
    assert ft.main(argv) == 0
    status = json.loads((root / "STATUS.json").read_text())
    assert status["status"] == "completed" and status["step"] == steps
    assert not (root / ".SYNC_STATE").exists()
    return status, json.loads((root / "weight_delta.json").read_text())


def test_explicit_unfreeze_and_resume_policy_guard(tmp_path):
    status, delta = _train(tmp_path, 1, "--allow_unfreeze_llm_adapter", "--lr", "0.01")
    assert status["config"]["llm_adapter_lr"] == 0.01
    assert delta["llm_adapter_changed"] == status["llm_adapter_changed"] > 0
    args = ft._parser().parse_args([
        "--dry_run_cpu", "--lr", "0.01", "--max_train_steps", "2", "--resume", str(tmp_path),
    ])
    ft._validate(args)
    with pytest.raises(ValueError, match="freeze policy"):
        ft._load_state(args, ft._config(args, None))


@pytest.mark.parametrize("with_time", [True, False])
def test_cache_preserves_padding_through_anima_cross_attention(tmp_path, with_time):
    x = np.ones((16, 1, 4, 6) if with_time else (16, 4, 6), dtype=np.float32)
    np.savez(
        tmp_path / "sample_0048x0032_anima.npz", latents_4x6=x,
        original_size_4x6=[48, 32], crop_ltrb_4x6=[0, 0, 48, 32],
    )
    source = (torch.arange(9) < 2).int()
    target = (torch.arange(12) < 3).int()
    spec = get_model_family_spec("anima")
    save_file({
        "prompt_embeds": (source[:, None] * torch.ones(9, 1024)).bfloat16(),
        "attn_mask": source, "t5_input_ids": target.long(), "t5_attn_mask": target,
        "caption_dropout_rate": torch.tensor(0.0),
    }, tmp_path / "sample_anima_te.safetensors", metadata=spec.text_cache.metadata(spec.name))
    batch = ft.OfflineCache(tmp_path)[0]
    assert batch.latents.shape == (1, 16, 4, 6)
    assert batch.prompt.shape == (1, 9, 1024) and torch.equal(batch.source_mask[0], source)
    assert batch.t5_ids.shape == (1, 12) and torch.equal(batch.t5_mask[0], target)
    # Only the feature width changes for the tiny model. Observe the actual DiT attention inputs.
    batch = batch._replace(prompt=batch.prompt[..., :32])
    model = ft._tiny_model().eval()
    seen = []
    hook = model.blocks[0].cross_attn.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[2]))
    with torch.no_grad(), hook:
        pred = ft.forward_for_loss(model, batch.latents.unsqueeze(2), batch, torch.tensor([0.5]))
    assert pred.shape == batch.latents.shape
    assert len(seen) == 1 and seen[0].shape == (1, 12, 32)
    assert torch.count_nonzero(seen[0][:, 3:]) == 0
    with pytest.raises(ValueError, match="Anima expects"):
        ft.forward_for_loss(model, batch.latents, batch, torch.tensor([0.5]))


def test_dense_28_block_geometry_and_loader_keys_on_meta():
    from library.anima import checkpoint
    from library.anima.models import Anima
    from library.anima.weights import _transform_anima_state_dict

    with torch.device("meta"):
        model = Anima(512, 512, 128, 16, 16, 2, 1).bfloat16()
        disk = ft._export_weights(model)
        shapes = {key: tuple(value.shape) for key, value in disk.items()}
        prefix = checkpoint._resolve_block_prefix(list(shapes))
        indices = checkpoint._block_indices(shapes, prefix)
        assert prefix == "" and indices == list(range(28))
        assert checkpoint._derive_model_geometry(shapes, prefix, indices) == (2048, 16)
        runtime = _transform_anima_state_dict(disk, dit_weight_dtype=torch.bfloat16, target_device="meta")
        assert {k: p.shape for k, p in runtime.items()} == {
            k: p.shape for k, p in model.named_parameters() if not k.startswith("pooled_text_proj.")
        }
        assert "llm_adapter.embed.weight" in disk
        assert "blocks.27.adaln_modulation_cross_attn.2.weight" in disk


def test_export_uses_header_only_and_splits_projections(tmp_path, monkeypatch):
    from library.training.full_ft_core import io

    opened = []

    class HeaderOnly:
        """Use safetensors descriptors and fail on any request for tensor payloads."""

        def __init__(self, *args, **kwargs):
            self.file = ft.safe_open(*args, **kwargs)

        def __enter__(self):
            opened.append(self.file.__enter__())
            return self

        def __exit__(self, *exc):
            return self.file.__exit__(*exc)

        def __getattr__(self, name):
            assert name != "get_tensor", "unexpected payload readback"
            return getattr(self.file, name)

    monkeypatch.setattr(io, "safe_open", HeaderOnly)
    status, delta = _train(tmp_path, 1, "--no_save_state")
    assert opened and status["verification"] == "header-only"
    assert delta["changed_count"] > 0 and delta["llm_adapter_changed"] == 0
    weights = load_file(tmp_path / status["export"])
    assert len(weights) == status["num_tensors"]
    assert "blocks.0.self_attn.q_proj.weight" in weights and "blocks.0.cross_attn.k_proj.weight" in weights
    assert all("qkv_proj" not in k and "adaln_fused" not in k for k in weights)
    assert all(t.dtype == torch.bfloat16 for t in weights.values())
    with pytest.raises(ValueError, match="key mismatch"):
        ft.core.verify_safetensors_header(tmp_path / status["export"], expected_shapes={"bad": (1,)})


@pytest.mark.parametrize("optimizer", ["bf16_adamw_sr", "muon_adamw", "adafactor_fp32"])
def test_resume_matches_uninterrupted_with_accumulation(tmp_path, optimizer):
    full, split = tmp_path / "full", tmp_path / "split"
    options = ("--optimizer", optimizer, "--grad_accum", "2", "--final_qk_norm_decay", "0.05", "--lr", "0.001")
    reference, reference_delta = _train(full, 2, *options, "--no_save_state")
    first, _ = _train(split, 1, *options)
    state = split / first["resume"]
    assert (state / "trainer_state.pt").is_file() and first["data_cursor"] == 2
    before = load_file(state / "model.safetensors")
    resumed, delta = _train(split, 2, *options, "--resume", str(split))
    assert resumed["data_cursor"] == reference["data_cursor"] == 4
    assert resumed["loss"] == reference["loss"] and resumed["grad_norm"] == reference["grad_norm"]
    assert delta == reference_delta and delta["llm_adapter_changed"] == 0
    actual = load_file(split / resumed["export"])
    expected = load_file(full / reference["export"])
    assert actual.keys() == expected.keys()
    for name, weight in actual.items():
        assert torch.equal(weight, expected[name]), name
        if name.startswith("llm_adapter."):
            assert torch.equal(weight, before[name]), name
    assert not (state / "model.safetensors").samefile(split / resumed["export"])


def test_resume_rejects_adapter_drift_before_training(tmp_path):
    status, _ = _train(tmp_path, 1)
    state = tmp_path / status["resume"]
    path = state / "model.safetensors"
    with ft.safe_open(path, "pt", device="cpu") as handle:
        metadata = handle.metadata()
    weights = {k: v.clone() for k, v in load_file(path).items()}
    weights["llm_adapter.embed.weight"][0, 0] += 1
    save_file(weights, path, metadata=metadata)
    with pytest.raises(RuntimeError, match="llm_adapter_changed=1"):
        ft.main(["--dry_run_cpu", "--resume", str(state), "--export_dir", str(tmp_path / "next"),
                 "--max_train_steps", "2"])
    assert not (tmp_path / "next" / "STATUS.json").exists()
