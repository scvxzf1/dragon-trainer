import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from library.config.loader import BlueprintGenerator, ConfigSanitizer
from library.datasets.cache_governance import audit_cache_directory
from library.io.cache_names import text_cache_suffix
from library.models.moss_image.cache_policy import (
    effective_quantization,
    resolve_tokenizer_path,
    text_cache_metadata,
)
from library.models.moss_image.comfy_w4a8 import (
    ComfyEmbedding,
    ComfyW4A8Linear,
    _validate_tower,
)
from library.models.moss_image.plugin import PLUGIN
from library.models.moss_image.strategy import MossImageTextCache
from library.models.moss_image.text_encoder_runtime import load_moss_text_encoder
from web.services.config.cache_audit import audit_dataset_row_caches


PROJECTION = "model.language_model.layers.0.mlp.up_proj."


def _projection(group_size=16):
    descriptor = {
        "format": "asym_w4a8_int8",
        "convrot": True,
        "convrot_groupsize": 256,
        "group_size": group_size,
    }
    return {
        PROJECTION + "comfy_quant": torch.tensor(
            list(json.dumps(descriptor).encode()), dtype=torch.uint8
        ),
        PROJECTION + "weight": torch.full((32, 128), -15, dtype=torch.int8),
        PROJECTION + "weight_s_rel": torch.ones(32, 16).to(torch.float8_e4m3fn),
        PROJECTION + "weight_s_channel": torch.full((32,), 0.5),
        PROJECTION + "weight_codebook": torch.arange(16, dtype=torch.float32) - 8,
    }


def test_comfy_tower_checks_keys_layout_and_descriptor(tmp_path):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].mlp = torch.nn.Module()
    model.layers[0].mlp.up_proj = torch.nn.Linear(256, 32, bias=False)
    path = tmp_path / "renamed.safetensors"
    for changes, error in [
        ({}, None),
        (
            {PROJECTION + "weight": torch.zeros(32, 256, dtype=torch.int8)},
            "Invalid MOSS W4A8 tensor",
        ),
        ({PROJECTION + "extra": torch.tensor(1)}, "key mismatch"),
        (_projection(32), "descriptor"),
    ]:
        save_file({**_projection(), **changes}, path)
        with safe_open(path, framework="pt") as handle:
            if error:
                with pytest.raises(ValueError, match=error):
                    _validate_tower(handle, model)
            else:
                assert list(_validate_tower(handle, model)) == ["layers.0.mlp.up_proj"]
    with pytest.raises(ValueError, match="descriptor"):
        effective_quantization(path, "auto")
    save_file({"model.layers.0.qweight": torch.tensor(1)}, path)
    with pytest.raises(ValueError, match="AutoGPTQ"):
        effective_quantization(path, "nf4")


def test_comfy_short_prompt_int8_math():
    parts = _projection()
    linear = ComfyW4A8Linear(
        *(
            parts[PROJECTION + key]
            for key in (
                "weight",
                "weight_s_rel",
                "weight_s_channel",
                "weight_codebook",
            )
        )
    )
    assert linear._decode()[0, :4].tolist() == [-7, 7, -7, 7]
    embedding = ComfyEmbedding(
        torch.ones(2, 256, dtype=torch.int8), torch.tensor([[1.0], [2.0]])
    )
    inputs = embedding(torch.tensor([[1, 0]]))
    assert inputs.dtype == torch.bfloat16 and inputs[0, 0].eq(2).all()
    linear.weight.fill_(0x11)
    values = linear(inputs)
    assert values.shape == (1, 2, 32)
    assert values[0, 0].eq(-1792).all() and values[0, 1].eq(-896).all()
    assert linear(torch.zeros_like(inputs)).eq(0).all()


def test_comfy_cache_shared_by_preprocess_training_and_audit(tmp_path):
    path = tmp_path / "models/text_encoders/renamed.safetensors"
    path.parent.mkdir(parents=True)
    save_file(_projection(), path)
    tokenizer = tmp_path / "comfy/text_encoders/qwen35_tokenizer"
    for directory in (tokenizer, tokenizer.with_name("qwen25_tokenizer")):
        directory.mkdir(parents=True)
        (directory / "tokenizer_config.json").write_text("{}")
    assert resolve_tokenizer_path(path) == str(tokenizer)
    for requested in ("auto", "nf4", "bf16"):
        assert effective_quantization(path, requested) == "w4a8"
    encoder = load_moss_text_encoder(path, dtype=torch.bfloat16)
    assert encoder.quantization == "w4a8" and encoder._encoder is None
    args = SimpleNamespace(
        qwen3=path,
        cache_text_encoder_outputs_to_disk=True,
        text_encoder_batch_size=1,
        skip_cache_check=True,
    )
    training = PLUGIN.build_text_cache_strategy(args, torch.bfloat16)
    preprocess = MossImageTextCache(
        True, 1, False, encoder_path=path, quantization="auto"
    )
    image = tmp_path / "example.png"
    cache = Path(preprocess.get_outputs_npz_path(str(image)))
    assert cache.name == "example_moss_image_te_w4a8.safetensors"
    assert training.cache_suffix == text_cache_suffix(
        "moss_image", moss_te_quantization="w4a8"
    )
    save_file(
        {
            "hiddens": torch.ones(2, 4096, dtype=torch.bfloat16),
            "mask": torch.ones(2, dtype=torch.bool),
            "caption_dropout_rate": torch.tensor(0.0),
        },
        cache,
        metadata=text_cache_metadata("w4a8"),
    )
    assert training.load_outputs_npz(training.get_outputs_npz_path(str(image)))[
        0
    ].shape == (2, 4096)
    assert not MossImageTextCache(True, 1, True).is_disk_cached_outputs_expected(cache)
    config = {"model_family": "moss_image", "qwen3": str(path), "use_text_cache": True}
    namespace = argparse.Namespace(**config, moss_te_quantization="nf4")
    blueprint = BlueprintGenerator(ConfigSanitizer(support_dropout=True)).generate(
        {"datasets": [{"subsets": [{"image_dir": str(tmp_path)}]}]},
        namespace,
    )
    assert (
        blueprint.dataset_group.datasets[0].subsets[0].params.moss_te_quantization
        == "w4a8"
    )
    assert namespace.moss_te_quantization == "nf4"
    report = audit_dataset_row_caches(
        config, {"image_dir": str(tmp_path)}, [image], resolve_path=Path
    )
    assert report[0]["valid"] == 1
    audit = audit_cache_directory(
        tmp_path, active_family="moss_image", moss_te_quantization="w4a8"
    )
    assert audit["by_status"]["valid_active"]["count"] == 1
