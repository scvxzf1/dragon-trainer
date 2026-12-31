"""Real CPU flow, optimizer, cache and restart tests for the standalone MOSS entry."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from library import cache_identity
from library.models.moss_image.cache_policy import text_cache_metadata
from library.models.moss_image.dit import MOSSImageTransformer
from library.models.moss_image.full_ft_io import save_moss_full_ft_checkpoint, verify_moss_full_ft_checkpoint
from library.models.moss_image.strategy import MossImageLatentCache
from library.models.moss_image.weights import load_moss_transformer
from scripts.moss_image import train_full_ft as runner

OPTIMIZERS = ("muon_adamw", "bf16_adamw_sr", "adafactor_fp32")
QK = tuple(f"layers.{runner.TINY_CONFIG['num_layers'] - 1}.{kind}_norm.weight" for kind in ("q", "k"))


@pytest.fixture(autouse=True)
def _preserve_random_streams() -> Iterator[None]:
    """Do not leak the runner's process-level seeds into other CPU tests."""
    state = random.getstate()
    with torch.random.fork_rng(devices=[]):
        try:
            yield
        finally:
            random.setstate(state)


def _args(root: Path, opt: str, steps: int = 4) -> list[str]:
    """Common synthetic invocation at a nontrivial accumulation boundary."""
    return [
        "--device", "cpu", "--synthetic_dry_run", "--optimizer", opt, "--dtype", "bf16",
        "--grad_accum", "2", "--final_qk_norm_decay", "1e-2", "--max_steps", str(steps),
        "--output_dir", str(root), "--output_name", "smoke", "--save_state", "--seed", "936",
    ]


def _state(root: Path, step: int) -> dict[str, Any]:
    """Read the published restart object using the restricted loader."""
    return torch.load(root / f"state-step{step:08d}" / "trainer_state.pt", weights_only=True, map_location="cpu")


def _run(args: list[str], capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    """Exercise argparse and main in process, returning structured progress records."""
    assert runner.main(args) == 0
    out = capsys.readouterr().out
    assert "memory_estimate_gib" in out and "disabled=quantization,LoRA,PP,compile,block_swap" in out
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")]


@pytest.mark.parametrize("opt", OPTIMIZERS)
def test_four_steps_export_and_exact_resume(
    opt: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """0→4 and 0→2→4 must be bitwise identical, including stochastic BF16 writes."""
    full, split = tmp_path / "continuous", tmp_path / "split"
    log = _run(_args(full, opt) + ["--save_every", "2"], capsys)
    losses = [row for row in log if "loss" in row]
    assert [row["data_cursor"] for row in losses] == [2, 4, 6, 8]
    assert all(math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"]) for row in losses)
    assert (full / "smoke-step00000002.safetensors").is_file()
    report = log[-1]
    assert report["changed_count"] > 0 and report["max_abs_delta"] > 0
    for key in QK:
        assert key not in report["zero_delta_names"] and report["rms_delta_by_name"][key] > 0
        assert report["final_qk_norm"][key]["changed_elements"] > 0

    export = full / "smoke.safetensors"
    info = verify_moss_full_ft_checkpoint(export)
    assert info["metadata"]["step"] == "4"
    model = load_moss_transformer(export, dtype=torch.bfloat16, device="cpu", config=runner.TINY_CONFIG)
    weights = load_file(full / "smoke-step00000004.safetensors")
    torch.testing.assert_close(model.state_dict(), weights, rtol=0, atol=0)
    state = _state(full, 4)
    for key in QK:
        assert not torch.equal(weights[key], state["delta_snapshot"][key])
        if opt == "adafactor_fp32":
            assert report["final_qk_norm"][key]["master_changed_elements"] > 0
            master = state["master_params"][key]
            assert master.dtype == torch.float32 and torch.equal(master.bfloat16(), weights[key])
            assert not torch.equal(master, weights[key].float())
        else:
            assert not state["master_params"]

    _run(_args(split, opt, 2), capsys)
    halfway = split / "state-step00000002"
    assert verify_moss_full_ft_checkpoint(halfway / "model.safetensors")["metadata"]["step"] == "2"
    assert _state(split, 2)["data_cursor"] == 4
    tail = _run(_args(split, opt) + ["--resume", str(halfway)], capsys)
    assert tail == log[-3:]
    restored = _state(split, 4)
    assert restored["step"] == state["step"] == 4
    assert restored["data_cursor"] == state["data_cursor"] == 8
    assert restored["optimizer_state"]["param_groups"] == state["optimizer_state"]["param_groups"]
    torch.testing.assert_close(
        restored["optimizer_state"]["state"], state["optimizer_state"]["state"], rtol=0, atol=0,
    )
    assert restored["rng_state"]["python"] == state["rng_state"]["python"]
    assert torch.equal(restored["rng_state"]["torch"], state["rng_state"]["torch"])
    for key in ("master_params", "delta_snapshot"):
        torch.testing.assert_close(restored[key], state[key], rtol=0, atol=0)
    torch.testing.assert_close(load_file(split / "smoke.safetensors"), weights, rtol=0, atol=0)
    assert not list(split.rglob("*.tmp"))


def test_decay_is_applied_in_fp32_before_cast(tmp_path: Path) -> None:
    """Compare two identical first updates to isolate the sub-BF16 decay term."""
    for label, rate in (("control", "0"), ("decay", "0.01")):
        assert runner.main(_args(tmp_path / label, "adafactor_fp32", 1) + ["--final_qk_norm_decay", rate]) == 0
    control = _state(tmp_path / "control", 1)["master_params"]
    actual = _state(tmp_path / "decay", 1)["master_params"]
    for key in QK:
        expected = torch.lerp(control[key], torch.ones_like(control[key]), 0.01)
        assert not torch.equal(expected, control[key])
        torch.testing.assert_close(actual[key], expected, rtol=0, atol=0)


@pytest.mark.parametrize("freeze", [True, False])
def test_text_embedder_training_policy(tmp_path: Path, freeze: bool) -> None:
    """Check actual text weights against the deterministic initialization."""
    torch.manual_seed(936)
    initial = MOSSImageTransformer(**runner.TINY_CONFIG).bfloat16()
    flag = "--freeze_text_embedder" if freeze else "--no_freeze_text_embedder"
    args = _args(tmp_path, "muon_adamw", 2)
    assert runner.main(args + [
        flag, "--momentum_dtype", "fp32", "--adamw_lr", "0.005", "--muon_ns_steps", "3",
        "--gradient_checkpointing", "every_other", "--attn_mode", "sdpa",
    ]) == 0
    trained = load_file(tmp_path / "smoke.safetensors")
    text = [name for name in trained if name.startswith("text_embedder.")]
    assert text and all(torch.equal(trained[n], initial.get_parameter(n)) for n in text) == freeze
    assert not torch.equal(trained["video_embedder.weight"], initial.video_embedder.weight)


def test_exact_fp32_resume(tmp_path: Path) -> None:
    """BF16 inference exports must not truncate FP32 training around a restart."""
    full, split = tmp_path / "full", tmp_path / "split"
    extra = ["--dtype", "fp32", "--state_dtype", "fp32", "--gradient_checkpointing", "off",
             "--timestep_sampling", "logit_normal", "--tiny_config", '{"num_layers":1}']
    assert runner.main(_args(full, "bf16_adamw_sr", 2) + extra) == 0
    assert runner.main(_args(split, "bf16_adamw_sr", 1) + extra) == 0
    assert runner.main(_args(split, "bf16_adamw_sr", 2) + extra + [
        "--resume", str(split / "state-step00000001"),
    ]) == 0
    expected = _state(full, 2)["fp32_params"]
    assert expected and all(v.dtype == torch.float32 for v in expected.values())
    torch.testing.assert_close(_state(split, 2)["fp32_params"], expected, rtol=0, atol=0)
    verify_moss_full_ft_checkpoint(split / "smoke.safetensors")


def _cache_pair(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Write an asymmetric bucket whose original WH differs from the cached HW."""
    root = tmp_path / "cache"
    folder = root / "nested"
    folder.mkdir(parents=True)
    vae = tmp_path / "vae"
    vae.mkdir()
    (vae / "config.json").write_text("{}", encoding="utf-8")
    identity = cache_identity.latent_cache_identity(family="moss_image", vae=vae)
    latent = MossImageLatentCache(True, 1, False, cache_identity=identity, require_cache_identity=True)
    latent.save_latents_to_disk(
        str(folder / "img_0096x0064_moss_image.npz"), torch.randn(128, 2, 3), (96, 64), (0, 0, 48, 32),
        key_reso_suffix="_2x3", cache_identity=identity,
    )
    path = folder / "img_moss_image_te_bf16.safetensors"
    save_file({
        "hiddens": torch.randn(3, 4096, dtype=torch.bfloat16),
        "mask": torch.tensor([True, True, False]),
        "caption_dropout_rate": torch.tensor(0.0),
    }, path, metadata=text_cache_metadata("bf16", 16))
    return root, vae, path


def test_offline_pair_and_real_runner(tmp_path: Path) -> None:
    """Read an authentic v2 pair and train a local 4096-wide text input without TE or VAE."""
    root, vae, _ = _cache_pair(tmp_path)
    data = runner.OfflineCache(root, vae=vae, max_token_length=16)
    x, h, mask = data[0]
    assert x.shape == (1, 128, 2, 3) and x.dtype == torch.float32
    assert h.shape == (1, 3, 4096) and h.dtype == torch.bfloat16
    assert mask.tolist() == [[True, True, False]]
    toml = tmp_path / "dataset.toml"
    toml.write_text(f'[[datasets]]\nresolution=[48,32]\n[[datasets.subsets]]\ncache_dir="{root}"\n', "utf-8")
    dit = tmp_path / "source.safetensors"
    model = MOSSImageTransformer(**(runner.TINY_CONFIG | {"text_dim": 4096}))
    save_moss_full_ft_checkpoint(model, dit)
    assert runner.main([
        "--device", "cpu", "--cache_dir", str(root), "--dataset_config", str(toml),
        "--max_token_length", "16", "--dit", str(dit), "--output_dir", str(tmp_path / "out"),
        "--max_steps", "1", "--lr", "0.01", "--freeze_text_embedder",
    ]) == 0
    report = verify_moss_full_ft_checkpoint(
        tmp_path / "out/moss_full_ft.safetensors", reference_path=dit, compute_delta=True,
    )
    assert report["changed_tensors"] > 0
    with pytest.raises(ValueError, match="max_token_length"):
        runner.OfflineCache(root, vae=vae, max_token_length=32)
    (vae / "config.json").write_text('{"modified":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="VAE identity"):
        runner.OfflineCache(root, vae=vae, max_token_length=16)


@pytest.mark.parametrize("error", ["schema", "missing_cap", "wrong_alias", "mask", "dropout", "nan"])
def test_bad_text_cache_is_rejected(tmp_path: Path, error: str) -> None:
    """Short texts still require the BF16 v2 cap and all usable conditions."""
    root, vae, path = _cache_pair(tmp_path)
    tensors = {k: v.clone() for k, v in load_file(path).items()}
    metadata = text_cache_metadata("bf16", 16)
    if error == "schema":
        metadata["cache_schema"] = "moss_image_te_v1"
    elif error == "missing_cap":
        del metadata["max_text_tokens"]
    elif error == "wrong_alias":
        metadata["max_token_length"] = "128"
    elif error == "mask":
        tensors["mask"].zero_()
    elif error == "dropout":
        tensors["caption_dropout_rate"].fill_(0.1)
    else:
        tensors["hiddens"][0, 0] = torch.nan
    save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError, match="text|dropout"):
        runner.OfflineCache(root, vae=vae, max_token_length=16)


@pytest.mark.parametrize("flags", [
    ["--batch_size", "2"], ["--grad_accum", "0"], ["--optimizer", "adam"],
    ["--quantization", "nf4"], ["--lr", "nan"], ["--final_qk_norm_decay", "inf"],
    ["--discrete_flow_shift", "3"], ["--output_name", "../escape"], ["--max_grad", "1"],
])
def test_reject_invalid_arguments(tmp_path: Path, flags: list[str]) -> None:
    """Reject unsupported or abbreviated options before any output is written."""
    with pytest.raises(SystemExit) as exc:
        runner.main(_args(tmp_path, "muon_adamw") + flags)
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_reject_resume_mismatch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Do not silently change trainable sets or optimizer on a restart."""
    assert runner.main(_args(tmp_path, "muon_adamw", 1)) == 0
    path = tmp_path / "state-step00000001"
    for flags, name in [(["--optimizer", "bf16_adamw_sr"], "optimizer"),
                        (["--freeze_text_embedder"], "freeze_text_embedder")]:
        with pytest.raises(SystemExit) as exc:
            runner.main(_args(tmp_path, "muon_adamw") + ["--resume", str(path), *flags])
        assert exc.value.code == 2 and f"Resume {name} mismatch" in capsys.readouterr().err
    assert not (tmp_path / "state-step00000004").exists()


def test_nonfinite_loss_and_grad_abort_before_update(tmp_path: Path) -> None:
    """A nonfinite late gradient must not partially change any FP32 master."""
    args = runner._parser().parse_args(_args(tmp_path, "adafactor_fp32"))
    runner._validate(args)
    model = runner._model(args, runner.TINY_CONFIG)
    groups = runner.partition_moss_full_ft_params(model, freeze_text_embedder=False)
    params = dict(model.named_parameters())
    optimizer, masters = runner._optimizer(args, groups, params)
    x, h, mask = runner._synthetic_batch(args, 0, model.config.text_dim)
    with pytest.raises(FloatingPointError, match="loss"):
        runner._backward(args, model, (x * torch.nan, h, mask))
    runner._backward(args, model, (x, h, mask))
    params[next(reversed(params))].grad.fill_(torch.inf)
    with pytest.raises(FloatingPointError, match="gradient"):
        runner._update(args, model, optimizer, params, masters)
    assert all(p.grad is None and torch.equal(p, params[n].float()) for n, p in masters.items())
    assert not optimizer.state
