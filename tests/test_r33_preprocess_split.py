"""R33 contract checks for the configuration preprocessing split."""

from __future__ import annotations

from pathlib import Path

from scripts.tasks import preprocess, preprocess_config


def test_config_symbols_are_implemented_and_facaded() -> None:
    expected = set(preprocess_config.CONFIG_PREPROCESS_SYMBOLS)

    assert expected.issubset(preprocess_config.__all__)
    assert all(callable(getattr(preprocess_config, name)) for name in expected)
    assert all(callable(getattr(preprocess, name)) for name in expected)
    assert preprocess.CONFIG_PREPROCESS_SYMBOLS == preprocess_config.CONFIG_PREPROCESS_SYMBOLS
    assert preprocess.PreprocessConfigDependencies is preprocess_config.PreprocessConfigDependencies


def test_config_module_does_not_import_the_facade() -> None:
    source = Path(preprocess_config.__file__).read_text(encoding="utf-8")

    assert "scripts.tasks.preprocess" not in source
    assert "from . import preprocess" not in source


def test_dataset_rows_keep_relative_path_and_custom_attribute_contract(tmp_path, monkeypatch) -> None:
    dataset = tmp_path / "configs" / "dataset.toml"
    dataset.parent.mkdir()
    dataset.write_text(
        "\n".join(
            [
                "[[datasets]]",
                'caption_source_mode = "txt"',
                "",
                "[[datasets.subsets]]",
                'image_dir = "images/{split}"',
                'cache_dir = "cache/{split}"',
                'custom_attributes = {source_dir = "source/{split}", preprocess = {resolution = 768, bucket_no_upscale = true}}',
                "",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(preprocess, "ROOT", tmp_path)

    rows = preprocess._dataset_rows(
        "configs/dataset.toml",
        {"split": "demo"},
    )

    assert rows == [
        {
            "caption_source_mode": "txt",
            "resolution": 768,
            "bucket_no_upscale": True,
            "source_image_dir": "source/demo",
            "resized_image_dir": "images/demo",
            "lora_cache_dir": "cache/demo",
            "text_cache_dir": "",
            "cond_cache_dir": "",
            "recursive": True,
            "path_pattern": "*",
        }
    ]


def test_preprocess_config_uses_patched_facade_dependencies(monkeypatch, tmp_path) -> None:
    config = tmp_path / "dataset.toml"
    calls: list[list[str]] = []
    loaded: list[Path] = []

    monkeypatch.setattr(preprocess, "PY", "patched-python")
    monkeypatch.setattr(preprocess, "_model_family", lambda: "anima")
    monkeypatch.setattr(preprocess, "_path", lambda key, default: f"patched-{key}")
    monkeypatch.setattr(preprocess, "_preprocess_cache_batch_sizes", lambda: (3, 7))
    monkeypatch.setattr(preprocess, "_preprocess_precision_dtype", lambda: "float32")
    monkeypatch.setattr(preprocess, "run", calls.append)

    def load_config(path: Path):
        loaded.append(path)
        return {
            "general": {"caption_source_mode": "txt"},
            "datasets": [{"subsets": [{"image_dir": "images", "cache_dir": "latents"}]}],
        }

    monkeypatch.setattr(preprocess, "_load_toml_file", load_config)

    preprocess.cmd_preprocess_config(["--dataset_config", str(config), "--src", "source"])

    assert loaded == [config]
    assert calls[0][:5] == [
        "patched-python",
        "-m",
        "scripts.preprocess.resize_images",
        "--src",
        "source",
    ]
    assert calls[1][0:3] == [
        "patched-python",
        "-m",
        "scripts.preprocess.cache_latents",
    ]
    assert calls[1][calls[1].index("--vae") + 1] == "patched-vae"
    assert calls[1][calls[1].index("--batch_size") + 1] == "3"
    assert calls[1][calls[1].index("--dtype") + 1] == "float32"
    assert calls[2][0:3] == [
        "patched-python",
        "-m",
        "scripts.preprocess.cache_text_embeddings",
    ]
    assert calls[2][calls[2].index("--cache_dir") + 1] == "latents"
    assert calls[2][calls[2].index("--caption_source_mode") + 1] == "txt"
    assert calls[2][calls[2].index("--batch_size") + 1] == "7"


def test_caption_index_facade_keeps_path_and_callback_monkeypatches(monkeypatch, tmp_path) -> None:
    vocab = tmp_path / "vocab.json"
    vocab.write_text("{}", encoding="utf-8")
    calls: list[list[str]] = []

    monkeypatch.setattr(
        preprocess,
        "_path",
        lambda key, default: str(vocab) if key == "caption_index_vocab" else default,
    )
    monkeypatch.setattr(preprocess, "cmd_caption_index", calls.append)

    preprocess._build_caption_index_best_effort()

    assert calls == [[]]
