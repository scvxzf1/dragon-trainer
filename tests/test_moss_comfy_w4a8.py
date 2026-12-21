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
from library.preprocess.caption_cache_settings import resolve_caption_cache_settings
from library.training.compat_matrix import check_training_compat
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


def test_moss_no_implicit_caption_variants_or_tag_dropout():
    config = {"model_family": "moss_image"}
    assert resolve_caption_cache_settings(config, {}) == (0, 0.0)
    assert resolve_caption_cache_settings(
        {**config, "use_shuffled_caption_variants": True}, {}
    ) == (4, 0.0)
    assert resolve_caption_cache_settings({"model_family": "anima"}, {}) == (4, 0.1)
    assert resolve_caption_cache_settings(
        config, {"CAPTION_TAG_DROPOUT_RATE": "0.2"}
    ) == (0, 0.2)
    report = check_training_compat(
        {
            **config,
            "use_shuffled_caption_variants": True,
            "caption_tag_dropout_rate": 0.1,
        }
    )
    assert not any(
        issue.code == "moss_image_caption_tag_dropout_rate" for issue in report.errors
    )
    report = check_training_compat({**config, "caption_tag_dropout_rate": 0.1})
    assert any(
        issue.code == "moss_image_caption_tag_dropout_variants"
        for issue in report.errors
    )
    report = check_training_compat(
        {
            **config,
            "datasets": [
                {
                    "subsets": [
                        {"caption_tag_dropout_rate": 0.1},
                    ]
                }
            ],
        }
    )
    assert any(
        issue.code == "moss_image_caption_tag_dropout_variants"
        for issue in report.errors
    )


def test_moss_variants_encode_and_cache_each_real_sequence_length(
    tmp_path, monkeypatch
):
    cache = MossImageTextCache(True, 1, False, use_shuffled_caption_variants=True)
    info = SimpleNamespace(
        caption="pristine",
        caption_variants=["pristine", "short", "medium"],
        cache_caption_variants=True,
        caption_shuffle_variants=3,
        caption_tag_dropout_rate=0.25,
        caption_dropout_rate=0,
        text_encoder_outputs_npz=str(tmp_path / "variant.safetensors"),
        keep_tokens_separator="",
    )

    class Tokenizer:
        def tokenize(self, captions):
            lengths = [len(caption) for caption in captions]
            tokens = torch.zeros((len(captions), max(lengths)), dtype=torch.long)
            mask = torch.zeros_like(tokens, dtype=torch.bool)
            for row, length in enumerate(lengths):
                tokens[row, :length] = row + 1
                mask[row, :length] = True
            return [tokens, mask]

    class Encoder:
        def encode_tokens(self, _tokenizer, _models, tokens):
            ids, mask = tokens
            hidden = ids[..., None].expand(-1, -1, 4096).to(torch.bfloat16)
            return hidden, mask

    monkeypatch.setattr(cache, "_select_variant_index", lambda count, **_kwargs: 1)
    cache.cache_batch_outputs(
        Tokenizer(), [SimpleNamespace(quantization="nf4")], Encoder(), [info]
    )
    with safe_open(info.text_encoder_outputs_npz, framework="pt") as handle:
        assert int(handle.get_tensor("num_variants")) == 3
        assert handle.get_slice("hiddens_v0").get_shape() == [8, 4096]
        assert handle.get_slice("hiddens_v1").get_shape() == [5, 4096]
        assert handle.get_slice("hiddens_v2").get_shape() == [6, 4096]
    assert cache.is_disk_cached_outputs_expected(
        info.text_encoder_outputs_npz,
        expected_num_variants=3,
        expected_caption_shuffle_variants=3,
        expected_caption_tag_dropout_rate=0.25,
    )
    assert not cache.is_disk_cached_outputs_expected(
        info.text_encoder_outputs_npz,
        expected_num_variants=4,
    )
    assert cache.load_outputs_npz(info.text_encoder_outputs_npz)[0].shape == (5, 4096)


def test_moss_compat_zh_messages_match_error_codes():
    from web.services.config.compat_messages_zh import STATIC_COMPAT_MESSAGES_ZH

    assert "0" in STATIC_COMPAT_MESSAGES_ZH["moss_image_caption_tag_dropout_rate"]
    assert "1" in STATIC_COMPAT_MESSAGES_ZH["moss_image_caption_tag_dropout_rate"]
    assert (
        "use_shuffled_caption_variants"
        not in STATIC_COMPAT_MESSAGES_ZH["moss_image_caption_tag_dropout_rate"]
    )
    assert (
        "use_shuffled_caption_variants"
        in STATIC_COMPAT_MESSAGES_ZH["moss_image_caption_tag_dropout_variants"]
    )


def test_moss_run_task_preserves_explicit_zero_overrides(monkeypatch):
    from scripts.moss_image import preprocess_te_cache
    from scripts.tasks import preprocess as tasks

    captured = []
    monkeypatch.setenv("CAPTION_SHUFFLE_VARIANTS", "4")
    monkeypatch.setenv("CAPTION_TAG_DROPOUT_RATE", "0.2")
    monkeypatch.setattr(tasks, "_path_overrides_value", lambda: {})
    monkeypatch.setattr(tasks, "_resolve_lowres_filter", lambda extra: ([], extra))
    monkeypatch.setattr(tasks, "_text_cache_dir_for_row", lambda _row: "/tmp/cache")
    monkeypatch.setattr(tasks, "_keep_tokens_args_for_row", lambda _row: [])
    monkeypatch.setattr(tasks, "_caption_source_args", lambda *_args: [])
    monkeypatch.setattr(tasks, "_caption_extension_args_for_row", lambda _row: [])
    monkeypatch.setattr(tasks, "_recursive_args", lambda _row: [])
    monkeypatch.setattr(tasks, "_path_pattern_args", lambda _row: [])
    monkeypatch.setattr(tasks, "_reuse_overwrite_args", lambda _row, kind=None: [])
    monkeypatch.setattr(tasks, "run", captured.append)

    preprocess_te_cache.run_task({}, [], shuffle_variants=0, tag_dropout_rate=0.0)
    cmd = captured[0]
    assert cmd[cmd.index("--caption_shuffle_variants") + 1] == "0"
    assert cmd[cmd.index("--caption_tag_dropout_rate") + 1] == "0.0"


def test_moss_single_variant_cache_checks_variant_expectations(tmp_path):
    cache = MossImageTextCache(True, 1, False)
    path = tmp_path / "single.safetensors"
    save_file(
        {
            "hiddens": torch.ones(2, 4096, dtype=torch.bfloat16),
            "mask": torch.ones(2, dtype=torch.bool),
            "caption_dropout_rate": torch.tensor(0.0),
        },
        path,
        metadata=text_cache_metadata("nf4"),
    )
    assert cache.is_disk_cached_outputs_expected(
        path,
        expected_num_variants=0,
        expected_caption_shuffle_variants=0,
        expected_caption_tag_dropout_rate=0.1,
    )
    assert cache.is_disk_cached_outputs_expected(
        path,
        expected_caption_shuffle_variants=0,
        expected_caption_tag_dropout_rate=0.0,
        expected_multi_source=False,
    )
    assert not cache.is_disk_cached_outputs_expected(
        path,
        expected_caption_shuffle_variants=4,
    )
    assert not cache.is_disk_cached_outputs_expected(
        path,
        expected_caption_tag_dropout_rate=0.1,
    )
    assert not cache.is_disk_cached_outputs_expected(
        path,
        expected_multi_source=True,
    )
