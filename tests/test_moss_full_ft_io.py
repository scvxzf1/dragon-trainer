"""Small, real CPU checkpoints for the MOSS full fine-tune contract."""

import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from library.models.moss_image import full_ft_io
from library.models.moss_image.dit import MOSSImageTransformer
from library.models.moss_image.full_ft_io import (
    WeightDeltaTracker,
    collect_moss_export_state_dict,
    save_moss_full_ft_checkpoint,
    verify_moss_full_ft_checkpoint,
)
from library.models.moss_image.weights import load_moss_transformer

CONFIG = dict(dim=64, ffn_dim=128, num_heads=2, num_layers=2, text_dim=64, freq_dim=32, latent_channels=16)
Q0 = "layers.0.proj.q.weight"
Q1 = "layers.1.proj.q.weight"


@pytest.fixture
def model() -> MOSSImageTransformer:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        return MOSSImageTransformer(**CONFIG).bfloat16().eval()


@torch.no_grad()
def test_bf16_cold_load_and_forward(model, tmp_path):
    path = tmp_path / "nested" / "step.safetensors"
    rng = torch.Generator().manual_seed(42)
    inputs = (
        torch.randn(2, 16, 3, 4, dtype=torch.bfloat16, generator=rng),
        torch.tensor([0.2, 0.7]),
        torch.randn(2, 5, 64, dtype=torch.bfloat16, generator=rng),
        torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool),
    )
    before = model(*inputs).sample
    report = save_moss_full_ft_checkpoint(model, path, metadata={"step": 9, "ema": False}, compute_sha256=True)
    assert report["path"] == report["verify_report"]["path"] == str(path)
    assert report["num_tensors"] == len(model.state_dict())
    assert report["num_bytes"] == path.stat().st_size
    assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert verify_moss_full_ft_checkpoint(path) == report["verify_report"]
    with safe_open(path, framework="pt", device="cpu") as handle:
        expected = {
            "ss_model_family": "moss_image",
            "ss_training_kind": "full_finetune",
            "format": "moss_full_ft_v1",
            "step": "9",
            "ema": "False",
        }
        assert expected.items() <= handle.metadata().items()
        assert handle.get_tensor("rope.bands").dtype == torch.float32
        assert torch.equal(handle.get_tensor("rope.bands"), model.rope.bands)
    restored = load_moss_transformer(path, dtype=torch.bfloat16, device="cpu", config=CONFIG)
    original = model.state_dict()
    assert restored.state_dict().keys() == original.keys()
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(value, original[key], rtol=0, atol=0)
    assert torch.equal(before, restored(*inputs).sample)


def test_collect_cast_contiguous_and_explicit_buffer_omission(model, tmp_path):
    model.float()
    model.layers[0].proj.q.weight = torch.nn.Parameter(model.layers[0].proj.q.weight.T)
    assert not model.layers[0].proj.q.weight.is_contiguous()
    state = collect_moss_export_state_dict(model, exclude_buffers=("rope.bands",))
    assert set(state) == set(model.state_dict()) - {"rope.bands"}
    for tensor in state.values():
        assert tensor.is_contiguous() and tensor.device.type == "cpu"
        assert tensor.dtype == torch.bfloat16 and not tensor.requires_grad
    assert torch.equal(state[Q0], model.layers[0].proj.q.weight.bfloat16())
    path = tmp_path / "no-rope.safetensors"
    save_file(state, path)
    restored = load_moss_transformer(path, dtype=torch.bfloat16, device="cpu", config=CONFIG)
    assert torch.equal(restored.rope.bands, model.rope.bands)
    with pytest.raises(ValueError, match="exclude"):
        collect_moss_export_state_dict(model, exclude_buffers=(Q0,))


def test_invalid_live_model_cannot_define_its_own_contract(model, tmp_path):
    path = tmp_path / "broken.safetensors"
    del model.layers[1]
    with pytest.raises(ValueError, match="missing.*layers.1"):
        save_moss_full_ft_checkpoint(model, path, verify=False)
    assert not path.exists()


@pytest.mark.parametrize("key", ["lora_down", "weight_scale"])
def test_collect_rejects_contamination_even_if_excluded(model, key):
    model.video_embedder.register_buffer(key, torch.ones(1))
    with pytest.raises(ValueError, match=key):
        collect_moss_export_state_dict(model, exclude_buffers=(f"video_embedder.{key}",))


@torch.no_grad()
def test_collect_rejects_meta_narrowing_overflow_and_modified_rope(model):
    model.rope.bands.mul_(2)
    with pytest.raises(ValueError, match="rope.bands"):
        collect_moss_export_state_dict(model)
    model.float()
    model.video_embedder.weight[0, 0] = torch.finfo(torch.float32).max
    with pytest.raises(ValueError, match="NaN/Inf.*video_embedder.weight"):
        collect_moss_export_state_dict(model)
    model.to("meta")
    with pytest.raises(ValueError, match="meta"):
        collect_moss_export_state_dict(model)


@pytest.mark.parametrize("readback", [False, True])
def test_save_checks_all_tensors_before_write_and_only_rereads_on_request(model, tmp_path, monkeypatch, readback):
    names = sorted(model.state_dict())
    expected_reads = names if readback else []
    check = Mock(wraps=full_ft_io._check_finite)
    verify = Mock(wraps=verify_moss_full_ft_checkpoint)

    def checked_names(spy):
        return sorted(call.args[0] for call in spy.call_args_list)

    def write(state, filename, *, metadata):
        assert checked_names(check) == sorted(state) == names
        check.reset_mock()
        save_file(state, filename, metadata=metadata)

    @contextmanager
    def track_reads(*args, **kwargs):
        with safe_open(*args, **kwargs) as handle:
            reader = Mock(wraps=handle)
            yield reader
            assert checked_names(reader.get_tensor) == expected_reads

    monkeypatch.setattr(full_ft_io, "_check_finite", check)
    monkeypatch.setattr(full_ft_io, "save_file", write)
    monkeypatch.setattr(full_ft_io, "safe_open", track_reads)
    monkeypatch.setattr(full_ft_io, "verify_moss_full_ft_checkpoint", verify)
    options = {"readback_finite": True} if readback else {}
    save_moss_full_ft_checkpoint(model, tmp_path / "step.safetensors", **options)
    verify.assert_called_once()
    assert verify.call_args.kwargs["check_finite"] is readback
    assert checked_names(check) == expected_reads


def test_readback_finite_requires_verification(model, tmp_path):
    path = tmp_path / "step.safetensors"
    with pytest.raises(ValueError, match="readback_finite requires verify=True"):
        save_moss_full_ft_checkpoint(model, path, readback_finite=True, verify=False)
    assert not path.exists()


def _write_raw_checkpoint(path, header, payload_bytes):
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(payload_bytes))


def test_fast_verify_uses_reference_rope_dtype_and_optional_metadata(tmp_path):
    path = tmp_path / "step.safetensors"
    reference = tmp_path / "bare.safetensors"
    state = {"rope.bands": torch.zeros(8, dtype=torch.float32)}
    save_file(state, path, metadata={})
    header = {"__metadata__": None, "rope.bands": {"dtype": "BF16", "shape": [8], "data_offsets": [0, 16]}}
    _write_raw_checkpoint(reference, header, 16)
    report = verify_moss_full_ft_checkpoint(
        path, expected_state_shapes=state, reference_path=reference, check_finite=False
    )
    assert report["metadata"] == {}
    assert report["num_bytes"] == path.stat().st_size
    _write_raw_checkpoint(reference, header, 8)
    with pytest.raises(ValueError, match="Invalid safetensors header|size mismatch"):
        verify_moss_full_ft_checkpoint(path, expected_state_shapes=state, reference_path=reference, check_finite=False)


@pytest.mark.parametrize(
    ("offsets", "payload_bytes", "error"),
    [
        ([16, 32], 16, "size mismatch"),  # truncated by 16 bytes
        ([16, 32], 40, "size mismatch"),  # 8 trailing bytes
        ([8, 24], 24, "overlap"),
        ([18, 34], 34, "Gap"),
        ([16, 30], 30, "byte count"),
    ],
)
def test_fast_verify_rejects_bad_layout(tmp_path, offsets, payload_bytes, error):
    path = tmp_path / "bad.safetensors"
    header = {
        Q0: {"dtype": "BF16", "shape": [8], "data_offsets": [0, 16]},
        Q1: {"dtype": "BF16", "shape": [8], "data_offsets": offsets},
    }
    _write_raw_checkpoint(path, header, payload_bytes)
    shapes = {name: torch.Size([8]) for name in header}
    with pytest.raises(ValueError, match=f"Invalid safetensors header|{error}"):
        verify_moss_full_ft_checkpoint(path, expected_state_shapes=shapes, check_finite=False)
    # Rust may reject the file at open time. Exercise our independent layout check too.
    with pytest.raises(ValueError, match=error):
        full_ft_io._verify_safetensors_layout(path, shapes, dict.fromkeys(shapes, "BF16"), {})


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("nan", "NaN/Inf"),
        ("inf", "NaN/Inf"),
        ("missing", "missing.*layers.0.proj.q.weight"),
        ("extra", "unexpected.*extra"),
        ("lora", "lora_down"),
        ("prefix", "model.diffusion_model"),
        ("scale", "weight_scale"),
        ("quant_state", "quant_state"),
        ("shape", "shape mismatch"),
        ("dtype", "dtype mismatch"),
    ],
)
def test_reject_corrupt_file(model, tmp_path, fault, error):
    state = model.state_dict()
    expected = {name: value.shape for name, value in state.items()}
    if fault in ("nan", "inf"):
        state[Q0][-1, -1] = float(fault)
    elif fault == "missing":
        del state[Q0]
    elif fault == "shape":
        state[Q0] = state[Q0][:-1]
    elif fault == "dtype":
        state[Q0] = state[Q0].float()
    else:
        injected = {
            "extra": "extra.weight",
            "lora": "layers.0.proj.q.lora_down.weight",
            "prefix": f"model.diffusion_model.{Q0}",
            "scale": "layers.0.proj.q.weight_scale",
            "quant_state": f"{Q0}.quant_state.bitsandbytes__nf4",
        }
        state[injected[fault]] = torch.zeros(1, dtype=torch.bfloat16)
    path = tmp_path / "bad.safetensors"
    save_file(state, path)
    with pytest.raises(ValueError, match=error):
        verify_moss_full_ft_checkpoint(path, expected_state_shapes=expected)
    if fault in ("nan", "inf"):
        verify_moss_full_ft_checkpoint(path, expected_state_shapes=expected, check_finite=False)


def test_header_contract_and_alternate_dtype(model, tmp_path):
    path = tmp_path / "fp32.safetensors"
    with pytest.raises(ValueError, match="ss_model_family"):
        save_moss_full_ft_checkpoint(model, path, metadata={"ss_model_family": "anima"})
    report = save_moss_full_ft_checkpoint(model, path, dtype=torch.float32, verify=False)
    assert report["verify_report"] is report["sha256"] is None
    with pytest.raises(ValueError, match="dtype"):
        verify_moss_full_ft_checkpoint(path)
    tags = verify_moss_full_ft_checkpoint(path, expected_dtype=torch.float32)["metadata"]
    incomplete = model.state_dict()
    del incomplete["rope.bands"]
    save_file(incomplete, path, metadata=tags)
    with pytest.raises(ValueError, match="missing.*rope.bands"):
        verify_moss_full_ft_checkpoint(path)
    incomplete["rope.bands"] = model.rope.bands.bfloat16()
    save_file(incomplete, path, metadata=tags)
    with pytest.raises(ValueError, match="dtype.*rope.bands"):
        verify_moss_full_ft_checkpoint(path)
    tags["ss_model_family"] = "anima"
    save_file(model.state_dict(), path, metadata=tags)
    with pytest.raises(ValueError, match="ss_model_family"):
        verify_moss_full_ft_checkpoint(path)


def test_failed_readback_preserves_old_checkpoint(model, tmp_path, monkeypatch):
    path = tmp_path / "keep.safetensors"
    save_moss_full_ft_checkpoint(model, path)
    original = path.read_bytes()

    def write_incomplete(state, filename, *, metadata):
        assert Path(filename).parent == path.parent and Path(filename).suffix == ".tmp"
        assert path.read_bytes() == original
        save_file({k: v for k, v in state.items() if k != Q1}, filename, metadata=metadata)

    monkeypatch.setattr(full_ft_io, "save_file", write_incomplete)
    with pytest.raises(ValueError, match="missing.*layers.1.proj.q.weight"):
        save_moss_full_ft_checkpoint(model, path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@torch.no_grad()
def test_streamed_reference_delta_counts_and_element_weighting(model, tmp_path, monkeypatch):
    monkeypatch.setattr(full_ft_io, "_CHUNK", 1024)
    reference = tmp_path / "reference.safetensors"
    path = tmp_path / "updated.safetensors"
    model.layers[0].proj.q.weight.zero_()
    model.video_embedder.bias.zero_()
    save_moss_full_ft_checkpoint(model, reference)
    state = model.state_dict()
    same = verify_moss_full_ft_checkpoint(reference, reference_path=reference, compute_delta=True)
    assert same["changed_tensors"] == 0
    assert same["unchanged_tensors"] == len(state)
    assert same["rms_delta"] == same["max_abs_delta"] == 0
    model.layers[0].proj.q.weight[-1, -1] = -3
    model.video_embedder.bias[0] = 4
    save_moss_full_ft_checkpoint(model, path)
    delta = verify_moss_full_ft_checkpoint(path, reference_path=reference, compute_delta=True)
    assert delta["changed_tensors"] == 2
    assert delta["unchanged_tensors"] == len(state) - 2
    assert delta["max_abs_delta"] == 4
    assert delta["rms_delta"] == pytest.approx(5 / math.sqrt(sum(v.numel() for v in state.values())))
    assert delta["sample_deltas"][Q0] == {"max_abs_delta": 3, "rms_delta": 3 / 64}
    assert delta["sample_deltas"][Q1] == {"max_abs_delta": 0, "rms_delta": 0}
    with pytest.raises(ValueError, match="reference_path"):
        verify_moss_full_ft_checkpoint(path, compute_delta=True)
    del state[Q0]
    save_file(state, reference)
    with pytest.raises(ValueError, match="mismatch"):
        verify_moss_full_ft_checkpoint(path, reference_path=reference, compute_delta=True)


def test_bare_files_require_independent_schema(model, tmp_path):
    path = tmp_path / "raw.safetensors"
    state = model.state_dict()
    save_file(state, path, metadata={"format": "pt"})
    report = verify_moss_full_ft_checkpoint(path, expected_state_shapes=state, reference_path=path, compute_delta=True)
    assert report["changed_tensors"] == 0
    del state[Q1]
    save_file(state, path)
    with pytest.raises(ValueError, match="missing"):
        verify_moss_full_ft_checkpoint(path, reference_path=path)


def test_reject_invalid_reference_metadata_and_nonfinite_delta(model, tmp_path):
    path = tmp_path / "step.safetensors"
    reference = tmp_path / "base.safetensors"
    save_moss_full_ft_checkpoint(model, path)
    state = model.state_dict()
    save_file(state, reference, metadata={"ss_model_family": "anima"})
    with pytest.raises(ValueError, match="ss_model_family"):
        verify_moss_full_ft_checkpoint(path, reference_path=reference)
    state[Q1][0, 0] = float("inf")
    save_file(state, reference)
    with pytest.raises(ValueError, match="NaN/Inf.*layers.1"):
        verify_moss_full_ft_checkpoint(path, reference_path=reference, compute_delta=True, check_finite=False)


@torch.no_grad()
def test_tracker_baseline_prefixes_and_limits(model):
    model.layers[0].proj.q.weight.zero_()
    tracker = WeightDeltaTracker(names=[Q0], prefixes=("layers.1.proj.q.",))
    with pytest.raises(RuntimeError, match="capture"):
        tracker.report(model)
    tracker.capture(model)
    assert tracker.report(model)["changed_count"] == 0
    model.layers[0].proj.q.weight[0, 0] = -2
    model.final_linear_video.weight.zero_()
    expected = {
        "changed_count": 1,
        "zero_delta_names": [Q1],
        "max_abs_delta": 2.0,
        "rms_delta_by_name": {Q0: 2 / 64, Q1: 0.0},
    }
    assert tracker.report(model) == tracker.report(model) == expected
    tracker.capture(model)
    assert tracker.report(model)["zero_delta_names"] == [Q0, Q1]
    with pytest.raises(ValueError, match="budget"):
        WeightDeltaTracker(max_snapshot_bytes=8).capture(model)
    with pytest.raises(ValueError, match="unmatched"):
        WeightDeltaTracker(prefixes=["layers.99."]).capture(model)
    model.layers[1].proj.q.weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN/Inf"):
        tracker.report(model)


def test_default_tracker_samples_first_middle_last_only():
    model = MOSSImageTransformer(**{**CONFIG, "num_layers": 5}).bfloat16()
    tracker = WeightDeltaTracker()
    tracker.capture(model)
    report = tracker.report(model)
    assert set(report["zero_delta_names"]) == {
        "video_embedder.weight",
        Q0,
        "layers.2.proj.q.weight",
        "layers.4.proj.q.weight",
        "final_linear_video.weight",
    }
