"""Preprocess task wrappers honor VAE/TE reuse overwrite flags."""

from __future__ import annotations

import pytest

from library.models import family_registry
from scripts.tasks import _common
from scripts.tasks import preprocess as preprocess_task


def test_vae_overwrite_when_reuse_disabled(monkeypatch):
    captured: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        captured.append(list(cmd))
        return 0

    monkeypatch.setattr(preprocess_task, "run", fake_run)
    monkeypatch.setattr(preprocess_task, "_preprocess_cache_batch_sizes", lambda: (1, 1))
    monkeypatch.setattr(preprocess_task, "_preprocess_precision_dtype", lambda: "bfloat16")
    monkeypatch.setattr(preprocess_task, "_path", lambda key, default: default)
    monkeypatch.setattr(preprocess_task, "_recursive_args", lambda row: [])
    monkeypatch.setattr(preprocess_task, "_path_pattern_args", lambda row: [])

    row = {
        "resized_image_dir": "post_image_dataset/resized",
        "lora_cache_dir": "post_image_dataset/lora",
        "reuse_vae_latents": False,
        "reuse_text_encoder_cache": True,
    }
    preprocess_task._run_preprocess_vae(row, [])
    assert captured, "expected cache_latents invocation"
    assert "--overwrite" in captured[0]


def test_te_overwrite_when_force_rebuild(monkeypatch):
    captured: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        captured.append(list(cmd))
        return 0

    monkeypatch.setattr(preprocess_task, "run", fake_run)
    monkeypatch.setattr(preprocess_task, "_preprocess_cache_batch_sizes", lambda: (1, 1))
    monkeypatch.setattr(preprocess_task, "_preprocess_precision_dtype", lambda: "bfloat16")
    monkeypatch.setattr(preprocess_task, "_path", lambda key, default: default)
    monkeypatch.setattr(preprocess_task, "_recursive_args", lambda row: [])
    monkeypatch.setattr(preprocess_task, "_path_pattern_args", lambda row: [])
    monkeypatch.setattr(preprocess_task, "_resolve_lowres_filter", lambda extra: ([], extra))
    monkeypatch.setattr(preprocess_task, "_caption_source_args", lambda *a, **k: [])
    monkeypatch.setattr(preprocess_task, "_caption_extension_args_for_row", lambda row: [])
    monkeypatch.setattr(preprocess_task, "_diff_output_preservation_args", lambda extra: [])
    monkeypatch.setattr(preprocess_task, "_run_caption_backup", lambda row: None)
    monkeypatch.setattr(preprocess_task, "_truthy", lambda v: bool(v))

    row = {
        "source_image_dir": "image_dataset",
        "lora_cache_dir": "post_image_dataset/lora",
        "force_rebuild_preprocess_cache": True,
    }
    preprocess_task._run_preprocess_te(row, [], "0", "0.0", backup_captions=False)
    assert captured, "expected cache_text_embeddings invocation"
    assert "--overwrite" in captured[0]


def test_no_overwrite_when_reuse_enabled(monkeypatch):
    captured: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        captured.append(list(cmd))
        return 0

    monkeypatch.setattr(preprocess_task, "run", fake_run)
    monkeypatch.setattr(preprocess_task, "_preprocess_cache_batch_sizes", lambda: (1, 1))
    monkeypatch.setattr(preprocess_task, "_preprocess_precision_dtype", lambda: "bfloat16")
    monkeypatch.setattr(preprocess_task, "_path", lambda key, default: default)
    monkeypatch.setattr(preprocess_task, "_recursive_args", lambda row: [])
    monkeypatch.setattr(preprocess_task, "_path_pattern_args", lambda row: [])

    row = {
        "resized_image_dir": "post_image_dataset/resized",
        "lora_cache_dir": "post_image_dataset/lora",
        "reuse_vae_latents": True,
    }
    preprocess_task._run_preprocess_vae(row, [])
    assert captured
    assert "--overwrite" not in captured[0]


def test_te_dispatches_to_krea2_script_when_model_family_krea2_raw(monkeypatch):
    """model_family=krea2_raw routes TE caching to scripts.krea2.preprocess_te_cache
    (writes ``_krea2_te.safetensors``); anima stays on cache_text_embeddings."""
    captured: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        captured.append(list(cmd))
        return 0

    monkeypatch.setattr(preprocess_task, "run", fake_run)
    monkeypatch.setattr(preprocess_task, "_preprocess_cache_batch_sizes", lambda: (1, 2))
    monkeypatch.setattr(preprocess_task, "_preprocess_precision_dtype", lambda: "bfloat16")
    monkeypatch.setattr(preprocess_task, "_path", lambda key, default: default)
    monkeypatch.setattr(preprocess_task, "_recursive_args", lambda row: ["--recursive"])
    monkeypatch.setattr(preprocess_task, "_resolve_lowres_filter", lambda extra: ([], extra))
    monkeypatch.setattr(preprocess_task, "_model_family", lambda: "krea2_raw")
    monkeypatch.setattr(preprocess_task, "_run_caption_backup", lambda row: None)

    row = {
        "source_image_dir": "image_dataset",
        "resized_image_dir": "post_image_dataset/resized",
        "lora_cache_dir": "post_image_dataset/lora",
        "caption_source_mode": "captions_json",
        "caption_extension": ".caption",
        "path_pattern": "portraits/*",
        "force_rebuild_preprocess_cache": True,
    }
    preprocess_task._run_preprocess_te(
        row,
        ["--diff_output_preservation_trigger", "class"],
        "4",
        "0.25",
        backup_captions=False,
    )
    assert captured, "expected krea2 TE invocation"
    cmd = captured[0]
    assert "scripts.krea2.preprocess_te_cache" in cmd
    # Krea-2 TE runs on the source dir (captions.json master lives there; the
    # resize step does not mirror captions.json into the resized dir).
    assert "--dir" in cmd and cmd[cmd.index("--dir") + 1] == "image_dataset"
    assert cmd[cmd.index("--caption_shuffle_variants") + 1] == "4"
    assert cmd[cmd.index("--caption_tag_dropout_rate") + 1] == "0.25"
    assert cmd[cmd.index("--caption_source_mode") + 1] == "captions_json"
    assert cmd[cmd.index("--caption_extension") + 1] == ".caption"
    assert cmd[cmd.index("--path_pattern") + 1] == "portraits/*"
    assert "--overwrite" in cmd
    # T5/LLM-adapter inputs remain anima-only.
    assert "--dit" not in cmd
    assert "--diff_output_preservation_trigger" not in cmd
    assert "--batch_size" in cmd and cmd[cmd.index("--batch_size") + 1] == "2"


def test_te_dispatches_to_anima_script_by_default(monkeypatch):
    captured: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        captured.append(list(cmd))
        return 0

    monkeypatch.setattr(preprocess_task, "run", fake_run)
    monkeypatch.setattr(preprocess_task, "_preprocess_cache_batch_sizes", lambda: (1, 1))
    monkeypatch.setattr(preprocess_task, "_preprocess_precision_dtype", lambda: "bfloat16")
    monkeypatch.setattr(preprocess_task, "_path", lambda key, default: default)
    monkeypatch.setattr(preprocess_task, "_recursive_args", lambda row: [])
    monkeypatch.setattr(preprocess_task, "_path_pattern_args", lambda row: [])
    monkeypatch.setattr(preprocess_task, "_resolve_lowres_filter", lambda extra: ([], extra))
    monkeypatch.setattr(preprocess_task, "_caption_source_args", lambda *a, **k: [])
    monkeypatch.setattr(preprocess_task, "_caption_extension_args_for_row", lambda row: [])
    monkeypatch.setattr(preprocess_task, "_diff_output_preservation_args", lambda extra: [])
    monkeypatch.setattr(preprocess_task, "_truthy", lambda v: bool(v))
    monkeypatch.setattr(preprocess_task, "_path_overrides_value", lambda: {})
    monkeypatch.setattr(preprocess_task, "_run_caption_backup", lambda row: None)

    row = {"source_image_dir": "image_dataset", "lora_cache_dir": "post_image_dataset/lora"}
    preprocess_task._run_preprocess_te(row, [], "0", "0.0", backup_captions=False)
    assert captured
    assert "scripts.preprocess.cache_text_embeddings" in captured[0]


def test_preprocess_model_family_rejects_unknown_value(monkeypatch):
    monkeypatch.setattr(
        preprocess_task,
        "_path_overrides_value",
        lambda: {"model_family": "unknown"},
    )

    with pytest.raises(family_registry.ModelFamilyHandlerError, match="preprocess model_family") as exc:
        preprocess_task._model_family()
    assert isinstance(exc.value, ValueError)
    assert isinstance(exc.value.__cause__, ValueError)


@pytest.mark.parametrize("overrides", [{}, {"model_family": None}])
def test_preprocess_model_family_defaults_to_anima_when_missing_or_none(monkeypatch, overrides):
    monkeypatch.setattr(preprocess_task, "_path_overrides_value", lambda: overrides)

    assert preprocess_task._model_family() == "anima"


def test_preprocess_config_rejects_falsy_model_family_before_loading_config(monkeypatch):
    monkeypatch.setattr(_common, "_path_overrides", lambda: {"model_family": False})
    monkeypatch.setattr(
        preprocess_task,
        "_load_toml_file",
        lambda path: pytest.fail(f"unexpected config load: {path}"),
    )

    with pytest.raises(family_registry.ModelFamilyHandlerError, match="preprocess model_family") as exc:
        preprocess_task.cmd_preprocess_config(
            ["--dataset_config", "missing.toml", "--src", "src"]
        )
    assert isinstance(exc.value, ValueError)


@pytest.mark.parametrize(
    "entry", [preprocess_task.cmd_preprocess, preprocess_task.cmd_preprocess_vae]
)
@pytest.mark.parametrize("family", ["", "  \t", "unknown", False, 0, [], {}])
def test_invalid_family_stops_before_dataset_discovery(monkeypatch, entry, family):
    monkeypatch.setattr(_common, "_path_overrides", lambda: {"model_family": family})
    monkeypatch.setattr(preprocess_task, "_preprocess_rows", lambda: pytest.fail("unexpected dataset lookup"))
    monkeypatch.setattr(preprocess_task, "run", lambda cmd: pytest.fail("launch attempted"))

    with pytest.raises(family_registry.ModelFamilyHandlerError, match="preprocess model_family") as exc:
        entry([])
    assert repr(family) in str(exc.value)
    assert isinstance(exc.value, ValueError)
    assert isinstance(exc.value.__cause__, ValueError)


@pytest.mark.parametrize(
    ("reuse_key", "vae_count", "te_count"),
    [("reuse_vae_latents", 0, 1), ("reuse_text_encoder_cache", 1, 0)],
)
def test_family_alias_preserves_per_cache_reuse_overrides(monkeypatch, reuse_key, vae_count, te_count):
    commands = []
    monkeypatch.setattr(_common, "_path_overrides", lambda: {"model_family": "  KrEa2  "})
    monkeypatch.setattr("library.config.io.load_path_overrides", lambda: {})
    monkeypatch.setattr(preprocess_task, "run", commands.append)
    monkeypatch.setattr(preprocess_task, "_run_caption_backup", lambda row: pytest.fail("unexpected backup"))
    row = {
        "source_image_dir": "source",
        "resized_image_dir": "resized",
        "lora_cache_dir": "cache",
        "settings": {"reuse_vae_latents": False, "reuse_text_encoder_cache": False},
        reuse_key: True,
    }

    preprocess_task._run_preprocess_vae(row, [])
    preprocess_task._run_preprocess_te(row, [], backup_captions=False)

    vae, te = commands
    assert vae[vae.index("--model_family") + 1] == "krea2_raw"
    assert "scripts.krea2.preprocess_te_cache" in te
    assert vae.count("--overwrite") == vae_count
    assert te.count("--overwrite") == te_count
