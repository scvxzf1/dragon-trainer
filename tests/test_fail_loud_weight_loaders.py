from pathlib import Path

import pytest
import torch

from library.models.component_loader_utils import (
    is_quant_aux_key,
    load_state_dict_from_path,
    validate_loaded_state_dict,
)


def test_index_errors_fail_closed(tmp_path: Path):
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {"x": "missing.safetensors"}}')
    with pytest.raises(FileNotFoundError, match="missing shard"):
        load_state_dict_from_path(tmp_path)


def test_index_path_escape_is_rejected(tmp_path: Path):
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {"x": "../outside.safetensors"}}')
    with pytest.raises(ValueError, match="escapes"):
        load_state_dict_from_path(tmp_path)


def test_invalid_index_does_not_fall_back_to_glob(tmp_path: Path):
    (tmp_path / "model.safetensors.index.json").write_text("not json")
    with pytest.raises(ValueError, match="Invalid checkpoint index JSON"):
        load_state_dict_from_path(tmp_path)


def test_state_dict_validation_checks_shapes_and_unknown_keys():
    model = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_loaded_state_dict(
            model, {"weight": torch.ones(3, 2), "bias": model.bias.detach()},
            {"missing_keys": [], "unexpected_keys": []}, component="unit", path="fixture",
        )
    info = model.load_state_dict({"weight": model.weight.detach(), "bias": model.bias.detach(), "unknown": torch.ones(1)}, strict=False)
    with pytest.raises(ValueError, match="unexpected"):
        validate_loaded_state_dict(
            model, {"weight": model.weight.detach(), "bias": model.bias.detach(), "unknown": torch.ones(1)},
            info, component="unit", path="fixture",
        )


@pytest.mark.parametrize("key", [
    "layer.weight_scale", "layer.input_scale", "layer.weight_packed",
    "layer.weight_zero_point", "layer.weight_g_idx", "layer.quant_state.foo",
    "extra_quant_scale",
])
def test_quant_aux_keys_are_explicit(key):
    assert is_quant_aux_key(key)


def test_arbitrary_quant_word_is_not_auxiliary():
    assert not is_quant_aux_key("layer.quantized_weight")


@pytest.mark.parametrize("suffix", [".pt", ".pth", ".bin", ".ckpt"])
def test_latent_reader_supports_torch_extensions(tmp_path: Path, suffix: str):
    from library.models.qwen_image_2_1.inference_latents import _read_latent

    path = tmp_path / f"latent{suffix}"
    torch.save(torch.ones(1, 64, 2, 3), path)
    latent, _ = _read_latent(path)
    assert tuple(latent.shape) == (1, 64, 2, 3)


def test_latent_reader_rejects_unknown_extension(tmp_path: Path):
    from library.models.qwen_image_2_1.inference_latents import _read_latent

    path = tmp_path / "latent.npy"
    path.write_bytes(b"not a torch checkpoint")
    with pytest.raises(ValueError, match="must use"):
        _read_latent(path)


@pytest.mark.parametrize("flow_shift", [1.0, 3.0])
def test_qwen_inference_rejects_explicit_flow_shift(monkeypatch, flow_shift):
    from types import SimpleNamespace

    from library.models.qwen_image_2_1 import inference_runner

    monkeypatch.setattr(
        "library.quantization.qtip_inference.validate_qtip_inference_args",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "library.models.qwen_image_2_1.inference_conditions.validate_task",
        lambda _args: None,
    )
    args = SimpleNamespace(
        qwen_image_2_1_task="t2i", runtime_dtype="bf16", sampler="euler",
        flow_shift=flow_shift, infer_steps=1, image_size=(32, 32),
    )
    with pytest.raises(SystemExit, match="automatic token-count flow shift"):
        inference_runner.validate_qwen_image_2_1_inference_args(args)


def test_qwen_inference_accepts_unset_flow_shift(monkeypatch):
    from types import SimpleNamespace

    from library.models.qwen_image_2_1 import inference_runner

    monkeypatch.setattr(
        "library.quantization.qtip_inference.validate_qtip_inference_args",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "library.models.qwen_image_2_1.inference_conditions.validate_task",
        lambda _args: None,
    )
    args = SimpleNamespace(
        qwen_image_2_1_task="t2i", runtime_dtype="bf16", sampler="euler",
        infer_steps=1, image_size=(32, 32),
    )
    inference_runner.validate_qwen_image_2_1_inference_args(args)
