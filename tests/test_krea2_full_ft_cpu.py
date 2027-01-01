# SPDX-License-Identifier: Apache-2.0
"""CPU-only Krea full FT tests using the native tiny transformer and real checkpoint I/O."""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from library.models.krea2_raw.weights import load_krea2_dit
from library.training.full_ft_core import io
from scripts.krea2 import train_full_ft as ft


@pytest.fixture(scope="module", autouse=True)
def small_cpu_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def test_cli_help_and_defaults():
    result = subprocess.run([sys.executable, str(Path(ft.__file__).resolve()), "--help"],
                            capture_output=True, text=True, check=True, timeout=45)
    for option in ("--cpu_offload_optimizer", "--dry_run_cpu", "--max_train_steps", "--resume", "--strict_buckets", "--attn_mode"):
        assert option in result.stdout
    args = ft._parser().parse_args([])
    assert args.optimizer == "bf16_adamw_sr"
    assert args.gradient_checkpointing == "full"
    assert args.attn_mode == "auto"
    assert args.lr == 5e-6
    assert not args.cpu_offload_optimizer and not args.strict_buckets


def test_attn_mode_auto_uses_flash_on_gpu_and_torch_on_cpu(monkeypatch, tmp_path):
    from library.models.krea2_raw import weights as krea_weights

    seen = []

    def fake_prepare(model, mode, *, dtype, device):
        seen.append((mode, dtype, device))
        model.set_attention_mode("torch")
        return mode

    monkeypatch.setattr(ft, "prepare_krea2_attention", fake_prepare)
    cpu_args = ft._parser().parse_args(["--dry_run_cpu"])
    ft._model(cpu_args)

    fake_dit = tmp_path / "krea.safetensors"
    fake_dit.write_bytes(b"")
    monkeypatch.setattr(ft, "_check_input", lambda _path: None)
    monkeypatch.setattr(
        krea_weights,
        "load_krea2_dit",
        lambda *_a, **_kw: ft.SingleStreamDiT(ft.TINY_CONFIG).bfloat16(),
    )
    gpu_args = ft._parser().parse_args(["--dit", str(fake_dit)])
    ft._model(gpu_args)
    assert seen == [("torch", torch.bfloat16, "cpu"), ("flash", torch.bfloat16, "cuda")]

    explicit = ft._parser().parse_args(["--dry_run_cpu", "--attn_mode", "torch"])
    ft._model(explicit)
    assert seen[-1] == ("torch", torch.bfloat16, "cpu")


@pytest.mark.parametrize("offload_flags", [[], ["--cpu_offload_optimizer", "--offload_mode", "state_only"],
                                         ["--cpu_offload_optimizer", "--offload_mode", "replica"]])
def test_bf16_adamw_sr_step(offload_flags):
    replica = "replica" in offload_flags
    args = ft._parser().parse_args(["--dry_run_cpu", *offload_flags])
    torch.random.default_generator.manual_seed(42)
    update = ft.Update(ft._model(args), args)
    assert isinstance(update.optimizer, ft.core.BF16AdamWSR)
    assert not update.masters
    assert (update.target is not update.model) == replica
    assert all(block.gradient_checkpointing and block.attn.gradient_checkpointing for block in update.model.blocks)
    gate = update.model.blocks[-1].attn.gate.weight
    before = gate.detach().clone()
    assert math.isfinite(ft._backward(update.model, ft._synthetic_batch(), 1))
    assert all(p.grad is not None for p in update.model.parameters())
    assert 0 < update.step() < math.inf
    assert not torch.equal(before, gate)
    for param, target in zip(update.model.parameters(), update.target.parameters(), strict=True):
        assert param.grad is target.grad is None
        assert torch.equal(param, target)
        assert (param.data_ptr() != target.data_ptr()) == replica
        state = update.optimizer.state[target]
        assert state["step"] == 1
        for key in ("exp_avg", "exp_avg_sq"):
            assert state[key].device.type == "cpu"
            assert state[key].dtype == torch.bfloat16


def test_host_memory_preflight_blocks_59gib_container_oom(monkeypatch):
    class FakeProps:
        total_memory = 64 * 2**30

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: FakeProps())
    monkeypatch.setattr(ft, "_read_host_memory_limit_bytes", lambda: 63350767616)  # 59.0 GiB cgroup v2 cap

    class FakeParam:
        def __init__(self, n, d=2):
            self._n = n
            self._d = d

        def numel(self):
            return self._n

        def element_size(self):
            return 2

        @property
        def ndim(self):
            return self._d

    class FakeGroups:
        muon_params = [("b.0.weight", FakeParam(12_155_092_992))]
        adamw_decay_params = [("a.weight", FakeParam(663_486_476))]
        adamw_nodecay_params = [("n.weight", FakeParam(1_493_568, 1))]
        frozen_params = []
        counts = {
            "muon": 12_155_092_992,
            "adamw_decay": 663_486_476,
            "adamw_nodecay": 1_493_568,
            "frozen": 0,
            "trainable": 12_820_073_036,
            "total": 12_820_073_036,
        }

    monkeypatch.setattr(ft, "_partition", lambda _model: FakeGroups())
    model = object()

    for bad_flags in (
        ["--dit", "x.safetensors", "--optimizer", "bf16_adamw_sr", "--cpu_offload_optimizer", "--offload_mode", "replica"],
        ["--dit", "x.safetensors", "--optimizer", "bf16_adamw_sr", "--cpu_offload_optimizer", "--offload_mode", "state_only"],
        ["--dit", "x.safetensors", "--optimizer", "muon_adamw", "--cpu_offload_optimizer", "--offload_mode", "replica"],
    ):
        args = ft._parser().parse_args(bad_flags)
        with pytest.raises(ValueError, match="container/host RAM"):
            ft._check_memory(args, model)

    good = ft._parser().parse_args(
        ["--dit", "x.safetensors", "--optimizer", "muon_adamw", "--cpu_offload_optimizer"]
    )
    assert ft._check_memory(good, model) == "state_only"


def test_state_only_muon_resume_matches_uninterrupted(tmp_path):
    split, whole = tmp_path / "split", tmp_path / "whole"
    args = ["--optimizer", "muon_adamw", "--cpu_offload_optimizer", "--offload_mode", "state_only",
            "--grad_accum", "2", "--final_qk_norm_decay", "0.02"]
    first = _run(split, "--save_state", *args)
    saved = Path(first["resume"])
    _run(split, "--resume", str(saved), "--max_train_steps", "2", *args)
    _run(whole, "--max_train_steps", "2", *args)
    actual, expected = load_file(split / ft.EXPORT_NAME), load_file(whole / ft.EXPORT_NAME)
    assert actual.keys() == expected.keys()
    for name in expected:
        assert torch.equal(actual[name], expected[name]), name


@pytest.mark.parametrize(("optimizer", "checkpoint", "flags"), [
    ("muon_adamw", "every_other", []),
    ("adafactor_fp32", "off", ["--cpu_offload_optimizer"]),
])
def test_selective_checkpoint_and_final_gain(optimizer, checkpoint, flags):
    args = ft._parser().parse_args(["--dry_run_cpu", "--optimizer", optimizer, "--gradient_checkpointing", checkpoint,
                                    "--final_qk_norm_decay", "1", *flags])
    model = ft._model(args)
    assert [block.gradient_checkpointing for block in model.blocks] == [checkpoint == "every_other", False]
    for block in model.blocks:
        assert block.attn.gradient_checkpointing == block.mlp.gradient_checkpointing == block.gradient_checkpointing
        for norm in (block.attn.qknorm.qnorm, block.attn.qknorm.knorm):
            torch.nn.init.constant_(norm.scale, 0.5)
    update = ft.Update(model, args)
    ft._backward(model, ft._synthetic_batch(), 1)
    update.step()
    for name in ft._qk_names(model):
        assert model.get_parameter(name).count_nonzero() == 0
        assert model.get_parameter(name.replace("blocks.1.", "blocks.0.")).count_nonzero() > 0
        if update.masters:
            assert update.masters[name].count_nonzero() == 0


def _run(root, *flags):
    assert ft.main(["--dry_run_cpu", "--export_dir", str(root), *flags]) == 0
    return json.loads((root / "STATUS.json").read_text())


def test_header_only_export_delta_and_native_cold_start(tmp_path, monkeypatch):
    # Exercise the real safetensors header reader and forbid payload reads by the export verifier.
    class HeaderOnly:
        def __init__(self, *args, **kwargs):
            self.file = real_open(*args, **kwargs)

        def __enter__(self):
            self.file.__enter__()
            return self

        def __exit__(self, *args):
            return self.file.__exit__(*args)

        def __getattr__(self, attr):
            assert attr != "get_tensor", "Export must never read tensor payloads back"
            return getattr(self.file, attr)

    real_open = io.safe_open
    with monkeypatch.context() as patch:
        patch.setattr(io, "safe_open", HeaderOnly)
        status = _run(tmp_path)
    assert status["status"] == "completed" and status["step"] == 1
    assert status["export"]["sha256"] is None
    path = tmp_path / ft.EXPORT_NAME
    header = io.verify_safetensors_header(path)
    assert status["export"]["verify_report"] == header
    assert header["metadata"]["ss_model_family"] == "krea2_raw"
    delta = json.loads((tmp_path / status["weight_delta"]).read_text())
    assert delta["max_abs_delta"] > 0 and delta["changed_count"] > 0
    assert "blocks.0.attn.gate.weight" in delta["rms_delta_by_name"]
    model = load_krea2_dit(path, device="cpu", config=ft.TINY_CONFIG)
    state = load_file(path)
    assert set(state) == set(model.state_dict())
    assert set(ft._qk_names(model)) <= state.keys()
    for key, param in model.named_parameters():
        assert param.dtype == torch.bfloat16 and torch.equal(param, state[key])


@pytest.mark.parametrize("flags", [[], ["--cpu_offload_optimizer"]])
def test_resume_exactly_matches_uninterrupted(tmp_path, flags):
    split, whole = tmp_path / "split", tmp_path / "whole"
    args = ["--grad_accum", "2", "--final_qk_norm_decay", "0.02", *flags]
    first = _run(split, "--save_state", *args)
    saved = Path(first["resume"])
    assert (saved / "model.safetensors").samefile(split / ft.EXPORT_NAME)
    state = torch.load(saved / "trainer_state.pt", weights_only=True, map_location="cpu")
    assert state["data_cursor"] == 2 and not state["master_params"]
    second = _run(split, "--resume", str(saved), "--max_train_steps", "2", *args)
    assert second["step"] == 2
    assert not (saved / "model.safetensors").samefile(split / ft.EXPORT_NAME)
    _run(whole, "--max_train_steps", "2", *args)
    actual, expected = load_file(split / ft.EXPORT_NAME), load_file(whole / ft.EXPORT_NAME)
    assert actual.keys() == expected.keys()
    for name in expected:
        assert torch.equal(actual[name], expected[name]), name
    assert (split / "weight_delta.json").read_bytes() == (whole / "weight_delta.json").read_bytes()


def test_reject_mismatched_resume(tmp_path):
    checkpoint = _run(tmp_path, "--save_state")["resume"]
    args = ft._parser().parse_args(["--dry_run_cpu", "--resume", checkpoint, "--max_train_steps", "2"])
    ft._validate(args)
    args.grad_accum = 2
    with pytest.raises(ValueError, match="configuration"):
        ft._load_state(args, ft._config(args, None))
    args.grad_accum = 1
    args.max_train_steps = 1
    with pytest.raises(ValueError, match="resume step"):
        ft._load_state(args, ft._config(args, None))


def test_reject_fp8_even_in_mixed_checkpoint(tmp_path):
    path = tmp_path / "mixed.safetensors"
    save_file({"first.weight": torch.ones(4, dtype=torch.bfloat16),
               "blocks.0.attn.gate.weight": torch.zeros(4).to(torch.float8_e4m3fn)}, path)
    with pytest.raises(ValueError, match="FP8"):
        ft._check_input(path)


def _cache(root, h, w, *, time_axis=False):
    shape = (16, 1, h, w) if time_axis else (16, h, w)
    np.savez(root / "img_a_1600x0900_anima.npz", **{f"latents_{h}x{w}": np.ones(shape, np.float32)})
    save_file({"hiddens": torch.ones(4, 12, 2560, dtype=torch.bfloat16),
               "mask": torch.tensor([True, True, False, False])}, root / "img_a_krea2_te.safetensors")


@pytest.mark.parametrize(("h", "w", "time_axis"), [(64, 64, False), (128, 128, True), (96, 168, False)])
def test_cache_geometry_uses_tensor_bucket_and_preserves_mask(tmp_path, h, w, time_axis):
    _cache(tmp_path, h, w, time_axis=time_axis)
    data = ft.OfflineCache(tmp_path, strict=True)
    latents, hidden, mask = data[1]
    assert latents.shape == (1, 16, 1, h, w)
    assert hidden.shape == (1, 4, 12, 2560) and hidden.dtype == torch.bfloat16
    assert mask.tolist() == [[True, True, False, False]]
    assert hidden[0, 3].count_nonzero() > 0


def test_768_warns_by_default_strict_refuses(tmp_path):
    _cache(tmp_path, 96, 96)
    with pytest.warns(UserWarning, match="512/1024"):
        ft.OfflineCache(tmp_path)
    with pytest.raises(ValueError, match="768"):
        ft.OfflineCache(tmp_path, strict=True)


def test_reject_cross_family_sidecar(tmp_path):
    np.savez(tmp_path / "item_0512x0512_anima.npz", latents_64x64=np.zeros((16, 64, 64), np.float32))
    save_file({"hiddens": torch.zeros(1)}, tmp_path / "item_anima_te.safetensors")
    with pytest.raises(ValueError, match="Missing paired Krea"):
        ft.OfflineCache(tmp_path)
