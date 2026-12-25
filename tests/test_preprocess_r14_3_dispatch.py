"""Pin the task-level argv and runner contracts without starting cache workers."""

import sys
from contextlib import nullcontext
from importlib.util import find_spec, module_from_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from library.models import family_registry
from scripts.tasks import _common, preprocess

FAMILIES = ("anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image")
ROW = {
    "source_image_dir": "src",
    "resized_image_dir": "images",
    "lora_cache_dir": "latents",
    "text_cache_dir": "text",
    "resolution": 768,
    "caption_extension": ".caption",
    "keep_tokens": 2,
    "path_pattern": "*.png",
}
FILTERS = ["--recursive", "--path_pattern", "*.png"]
REBUILD = ["--overwrite", "--require_cache_identity"]
CONFIG_ARGS = ["--dataset_config", "dataset.toml", "--src", "src", "--extra"]


@pytest.fixture
def commands(monkeypatch):
    for key in ("CAPTION_PREFER_JSON", "CAPTION_SOURCE_MODE", "KEEP_TOKENS", "KEEP_TOKENS_SEPARATOR"):
        monkeypatch.delenv(key, raising=False)
    overrides = {
        "preprocess_precision_preference": "fp16",
        "vae": "vae",
        "qwen3": "encoder",
        "pretrained_model_name_or_path": "dit",
        "vocab_pack_path": "pack",
        "diff_output_preservation_trigger": "trigger",
        "min_pixels": 150,
    }
    subset = {
        "image_dir": "images", "cache_dir": "latents", "text_cache_dir": "text",
        "path_pattern": "*.png", "caption_extension": ".caption", "keep_tokens": 2,
    }
    argv = []
    moss = Mock()
    monkeypatch.setattr(_common, "_path_overrides", lambda: overrides)
    monkeypatch.setattr(preprocess, "_load_toml_file", lambda path: {"datasets": [{"subsets": [subset]}]})
    monkeypatch.setattr(preprocess, "_preprocess_cache_batch_sizes", lambda: (3, 7))
    monkeypatch.setattr(preprocess, "_reuse_overwrite_args", lambda row, *, kind: REBUILD)
    monkeypatch.setattr(preprocess, "run", argv.append)
    monkeypatch.setitem(sys.modules, "scripts.moss_image.preprocess_te_cache", SimpleNamespace(run_task=moss))
    return overrides, argv, moss


@pytest.mark.parametrize("family", FAMILIES)
def test_resize_and_vae_argv(commands, family):
    overrides, argv, _ = commands
    overrides["model_family"] = family
    preprocess._run_preprocess_resize(ROW, ["--extra"])
    preprocess._run_preprocess_vae(ROW, ["--extra"])

    resize_family = ["--model_family", "qwen_image_2_1"] if family == "qwen_image_2_1" else []
    dtype = "float32" if family == "moss_image" else "float16"
    assert argv == [
        [
            preprocess.PY, "-m", "scripts.preprocess.resize_images",
            "--src", "src", "--dst", "images", "--no_copy_captions", *FILTERS,
            *resize_family, "--resolution", "768", "--min_pixels", "150", "--extra",
        ],
        [
            preprocess.PY, "-m", "scripts.preprocess.cache_latents",
            "--dir", "images", "--cache_dir", "latents", "--vae", "vae",
            "--model_family", family, "--batch_size", "3", "--dtype", dtype,
            "--chunk_size", "64", *FILTERS, *REBUILD, "--extra",
        ],
    ]


@pytest.mark.parametrize("family", FAMILIES)
def test_te_runner_and_argv(commands, family):
    overrides, argv, moss = commands
    overrides["model_family"] = family
    plugin_imports = nullcontext()
    if family == "z_image" and find_spec("torch") is None:
        # Load the real plugin without importing the package's training functions.
        package = "library.models.z_image"
        plugin_imports = patch.dict(sys.modules, {package: module_from_spec(find_spec(package))})

    with plugin_imports:
        preprocess._run_preprocess_te(ROW, ["--no_drop_lowres"], "2", "0", backup_captions=False)
    if family == "moss_image":
        assert argv == []
        moss.assert_called_once_with(ROW, ["--no_drop_lowres"], "2", "0")
        return

    moss.assert_not_called()
    module = {
        "anima": "scripts.preprocess.cache_text_embeddings",
        "krea2_raw": "scripts.krea2.preprocess_te_cache",
        "z_image": "scripts.z_image.preprocess_te_cache",
        "qwen_image_2_1": "scripts.qwen_image_2_1.preprocess_te_cache",
    }[family]
    qwen = family == "qwen_image_2_1"
    anima = family == "anima"
    assert argv == [[
        preprocess.PY, "-m", module, *(["--cache_policy", "auto"] if qwen else []),
        "--dir", "src", "--cache_dir", "text", "--qwen3", "encoder",
        *(["--dit", "dit"] if anima else []),
        "--batch_size", "7", "--dtype", "float16", "--caption_shuffle_variants", "2",
        *([] if qwen else ["--caption_tag_dropout_rate", "0"]),
        "--caption_extension", ".caption", "--keep_tokens", "2", *FILTERS, "--min_pixels", "0",
        *(["--diff_output_preservation_trigger", "trigger", "--vocab_pack_path", "pack"] if anima else []),
        *REBUILD,
    ]]


@pytest.mark.parametrize("family", FAMILIES)
def test_preprocess_config_argv(commands, family):
    overrides, argv, moss = commands
    overrides["model_family"] = family
    preprocess.cmd_preprocess_config(CONFIG_ARGS)

    is_moss = family == "moss_image"
    expected = [
        [
            preprocess.PY, "-m", "scripts.preprocess.resize_images", "--src", "src", "--dst", "images",
            "--no_copy_captions", "--min_pixels", "0", "--bucket_reso_steps", "64", *FILTERS, "--extra",
        ],
        [
            preprocess.PY, "-m", "scripts.preprocess.cache_latents",
            "--dir", "images", "--cache_dir", "latents", "--vae", "vae",
            *(["--model_family", "moss_image"] if is_moss else []),
            "--batch_size", "3", "--dtype", "float32" if is_moss else "float16",
            "--chunk_size", "64", *FILTERS,
        ],
    ]
    if is_moss:
        moss.assert_called_once_with(
            {
                "recursive": True, "path_pattern": "*.png", "source_image_dir": "src",
                "text_cache_dir": "text", "prefer_json_caption": False, "caption_source_mode": None,
                "caption_extension": ".caption", "keep_tokens": 2, "keep_tokens_separator": None,
            },
            ["--qwen3", "encoder", "--min_pixels", "0"], None, None,
        )
    else:
        moss.assert_not_called()
        expected.append([
            preprocess.PY, "-m", "scripts.preprocess.cache_text_embeddings",
            "--dir", "src", "--cache_dir", "text", "--qwen3", "encoder", "--dit", "dit",
            "--batch_size", "7", "--dtype", "float16", "--caption_extension", ".caption",
            "--keep_tokens", "2", "--diff_output_preservation_trigger", "trigger", *FILTERS,
        ])
    assert argv == expected


@pytest.mark.parametrize("invoke", [
    lambda: preprocess._run_preprocess_resize(ROW, []),
    lambda: preprocess._run_preprocess_vae(ROW, []),
    lambda: preprocess._run_preprocess_te(ROW, [], backup_captions=False),
    lambda: preprocess.cmd_preprocess_config(CONFIG_ARGS),
], ids=["resize", "vae", "te", "config"])
def test_unknown_family_fails_before_launch(commands, invoke):
    overrides, argv, moss = commands
    overrides["model_family"] = "synthetic_sixth"
    with pytest.raises(family_registry.ModelFamilyHandlerError, match="synthetic_sixth"):
        invoke()
    assert argv == []
    moss.assert_not_called()


def test_unknown_plugin_family_cannot_use_common_te_runner(commands):
    _, argv, _ = commands
    plugin = SimpleNamespace(
        family="synthetic_sixth",
        text_preprocess_spec=family_registry.get_family_plugin("anima", capability="cache").text_preprocess_spec,
    )
    with pytest.raises(family_registry.ModelFamilyHandlerError, match="synthetic_sixth"):
        preprocess._run_preprocess_te_from_plugin(ROW, [], "2", "0", plugin=plugin)
    assert argv == []
