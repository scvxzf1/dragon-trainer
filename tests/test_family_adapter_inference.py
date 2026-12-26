"""Focused CPU contracts for shared family adapter inference."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from library.inference.plain_lora import attach_plain_lora
from networks.lora_anima import create_network


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.proj(x)


class LinearDiT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block()

    def forward(self, x):
        return self.block(x)


def _network_kwargs(spec):
    return {
        "model_family": "qwen_image_2_1",
        "unet_target_replace_modules": ["Block"],
        "text_encoder_target_replace_modules": [],
        "include_patterns": None,
        "exclude_patterns": [],
        "train_text_encoder": False,
        **({} if spec == "lora" else {f"use_{spec}": True}),
    }


def _make_checkpoint(tmp_path, name, spec="lora", fill=0.25, family="qwen_image_2_1"):
    torch.manual_seed(4)
    model = LinearDiT()
    kwargs = _network_kwargs(spec)
    kwargs["model_family"] = family
    network = create_network(1.0, 2, 2, None, [], model, **kwargs)
    network.apply_to([], model, False, True)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.fill_(fill)
    path = tmp_path / f"{name}.safetensors"
    network.save_weights(str(path), torch.float32, metadata={})
    return path, model


def _args(*paths, multipliers=None):
    return SimpleNamespace(
        lora_weight=[str(path) for path in paths],
        lora_multiplier=multipliers if multipliers is not None else [1.0],
    )


def _rewrite_metadata(source, target, **updates):
    with safe_open(str(source), framework="pt") as handle:
        metadata = dict(handle.metadata() or {})
    metadata.update(updates)
    save_file(load_file(str(source)), str(target), metadata=metadata)


@pytest.mark.parametrize("spec", ["lora", "lokr", "loha"])
def test_single_variant_round_trip(spec, tmp_path):
    checkpoint, reference = _make_checkpoint(tmp_path, spec, spec=spec)
    sample = torch.randn(3, 4)
    expected = reference(sample)
    torch.manual_seed(4)
    loaded = LinearDiT()
    network = attach_plain_lora(
        _args(checkpoint), loaded, family="qwen_image_2_1",
        device=torch.device("cpu"), dtype=torch.float32,
    )
    assert isinstance(network, torch.nn.Module)
    torch.testing.assert_close(loaded(sample), expected)


def test_multiple_lora_weights_add_with_indexed_multipliers(tmp_path):
    first, _ = _make_checkpoint(tmp_path, "first", fill=0.15)
    second, _ = _make_checkpoint(tmp_path, "second", fill=0.35)
    sample = torch.randn(3, 4)
    base = LinearDiT()
    one = deepcopy(base)
    two = deepcopy(base)
    both = deepcopy(base)
    attach_plain_lora(_args(first, multipliers=[0.5]), one, family="qwen_image_2_1", device=torch.device("cpu"), dtype=torch.float32)
    attach_plain_lora(_args(second, multipliers=[0.25]), two, family="qwen_image_2_1", device=torch.device("cpu"), dtype=torch.float32)
    stacked = attach_plain_lora(_args(first, second, multipliers=[0.5, 0.25]), both, family="qwen_image_2_1", device=torch.device("cpu"), dtype=torch.float32)
    assert isinstance(stacked, torch.nn.ModuleList) and len(stacked) == 2
    expected = base(sample) + (one(sample) - base(sample)) + (two(sample) - base(sample))
    torch.testing.assert_close(both(sample), expected)


@pytest.mark.parametrize("spec", ["lokr", "loha"])
def test_variant_multiplier_scales_alpha_preserving_delta(spec, tmp_path):
    checkpoint, _ = _make_checkpoint(tmp_path, spec, spec=spec)
    base = LinearDiT()
    full = deepcopy(base)
    half = deepcopy(base)
    sample = torch.randn(3, 4)
    attach_plain_lora(_args(checkpoint), full, family="qwen_image_2_1", device=torch.device("cpu"), dtype=torch.float32)
    attach_plain_lora(_args(checkpoint, multipliers=[0.5]), half, family="qwen_image_2_1", device=torch.device("cpu"), dtype=torch.float32)
    plain = base(sample)
    torch.testing.assert_close(half(sample), plain + 0.5 * (full(sample) - plain))


@pytest.mark.parametrize("failure", ["missing_family", "wrong_family", "shape"])
def test_second_file_is_preflighted_before_first_apply(tmp_path, failure):
    first, _ = _make_checkpoint(tmp_path, "first")
    second, _ = _make_checkpoint(tmp_path, "second")
    tensors = load_file(str(second))
    with safe_open(str(second), framework="pt") as handle:
        metadata = dict(handle.metadata() or {})
    if failure == "missing_family":
        metadata.pop("ss_model_family", None)
    elif failure == "wrong_family":
        metadata["ss_model_family"] = "moss_image"
    else:
        key = next(key for key in tensors if key.endswith(".lora_up.weight"))
        tensors[key] = torch.zeros(*tensors[key].shape[:-1], tensors[key].shape[-1] + 1)
    bad = tmp_path / f"bad_{failure}.safetensors"
    save_file(tensors, str(bad), metadata=metadata)
    target = LinearDiT()
    baseline = target(torch.ones(1, 4)).detach()
    expected_error = "shape mismatches" if failure == "shape" else "ss_model_family"
    with pytest.raises(ValueError, match=expected_error):
        attach_plain_lora(_args(first, bad), target, family="qwen_image_2_1", device=torch.device("cpu"), dtype=torch.float32)
    torch.testing.assert_close(target(torch.ones(1, 4)), baseline)


@pytest.mark.parametrize("spec", ["lokr", "loha"])
def test_moss_default_network_spec_gate_rejects_variants(tmp_path, spec):
    source, _ = _make_checkpoint(tmp_path, spec, spec=spec)
    moss_checkpoint = tmp_path / f"moss_{spec}.safetensors"
    _rewrite_metadata(
        source,
        moss_checkpoint,
        ss_model_family="moss_image",
        ss_network_spec=spec,
    )
    with pytest.raises(ValueError, match="ss_network_spec"):
        attach_plain_lora(
            _args(moss_checkpoint),
            LinearDiT(),
            family="moss_image",
            device=torch.device("cpu"),
            dtype=torch.float32,
        )


def test_spec_family_and_second_file_fail_closed(tmp_path):
    good, _ = _make_checkpoint(tmp_path, "good")
    lokr, _ = _make_checkpoint(tmp_path, "lokr", spec="lokr")
    with pytest.raises(ValueError, match="ss_model_family"):
        attach_plain_lora(_args(good), LinearDiT(), family="moss_image", device=torch.device("cpu"), dtype=torch.float32)

    with safe_open(str(lokr), framework="pt") as handle:
        lokr_metadata = dict(handle.metadata() or {})
    lokr_metadata.update({"ss_model_family": "moss_image", "ss_network_spec": "lokr"})
    moss_lokr = tmp_path / "moss_lokr.safetensors"
    save_file(load_file(str(lokr)), str(moss_lokr), metadata=lokr_metadata)
    with pytest.raises(ValueError, match="ss_network_spec"):
        attach_plain_lora(_args(moss_lokr), LinearDiT(), family="moss_image", device=torch.device("cpu"), dtype=torch.float32)

    tensors = load_file(str(good))
    with safe_open(str(good), framework="pt") as handle:
        metadata = dict(handle.metadata() or {})
    metadata["ss_network_spec"] = "ip_adapter"
    method_path = tmp_path / "method.safetensors"
    save_file(tensors, str(method_path), metadata=metadata)
    with pytest.raises(ValueError, match="ss_network_spec"):
        attach_plain_lora(_args(method_path), LinearDiT(), family="qwen_image_2_1", device=torch.device("cpu"), dtype=torch.float32)

    bad_tensors = dict(tensors)
    bad_tensors.pop(next(iter(bad_tensors)))
    bad_path = tmp_path / "bad.safetensors"
    save_file(bad_tensors, str(bad_path), metadata={"ss_model_family": "qwen_image_2_1", "ss_network_spec": "lora", "ss_unet_target_replace_modules": '["Block"]'})
    target = LinearDiT()
    baseline = target(torch.ones(1, 4)).detach()
    with pytest.raises(ValueError, match="missing keys"):
        attach_plain_lora(_args(good, bad_path), target, family="qwen_image_2_1", device=torch.device("cpu"), dtype=torch.float32)
    torch.testing.assert_close(target(torch.ones(1, 4)), baseline)
