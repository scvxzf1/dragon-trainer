"""CPU checks for family resolution before loading weights or building caches."""

from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from library.models.family_registry import MODEL_FAMILY_REGISTRY, get_family_plugin
from library.quantization.qwen_nf4_compile_policy import qwen_nf4_compile_experiment_errors
from library.training import anima_block_freeze, anima_strategies, model_loading
from library.training.adaptive_runtime import native_family
from networks.lora_anima.config import LoRANetworkCfg
from networks.lora_anima.persistence import load_lora_network_weights, stamp_lora_save_metadata
from networks.registry import NETWORK_REGISTRY
from scripts.tasks.qwen_edit_preprocess import uses_qwen_edit


FAMILIES = [
    ("anima", " AnImA "),
    ("krea2_raw", "krea2"),
    ("z_image", "zimage"),
    ("qwen_image_2_1", " QWEN21 "),
    ("moss_image", "moss"),
]


def _stamp(family, metadata):
    stamp_lora_save_metadata(metadata, LoRANetworkCfg(model_family=family), NETWORK_REGISTRY["lora"])


def _freeze(family):
    args = SimpleNamespace(model_family=family, network_module="networks.lora_anima")
    anima_block_freeze._validate_experiment(args, torch.nn.Identity(), fused=False)


@pytest.mark.parametrize("family,alias", FAMILIES)
def test_checkpoint_and_resume_boundaries(family, alias):
    for value in (family, alias):
        metadata = {}
        _stamp(value, metadata)
        if family == "anima":
            assert "ss_model_family" not in metadata
            _freeze(value)
        else:
            assert metadata["ss_model_family"] == family
            with pytest.raises(ValueError, match="model_family='anima'"):
                _freeze(value)


@pytest.mark.parametrize("family,alias", FAMILIES)
def test_loader_and_cache_dispatch(family, alias, monkeypatch):
    args = SimpleNamespace(model_family=alias, blocks_to_swap=0, cache_text_encoder_outputs=True)
    loaded = model_loading.load_target_model(SimpleNamespace(), args, None, None, False, False)
    assert loaded == (family, [None], None, None)

    plugin = get_family_plugin(family, capability="cache")
    monkeypatch.setattr(plugin, "build_text_cache_strategy", lambda config, dtype: (config, dtype))
    cache = anima_strategies.get_text_encoder_outputs_caching_strategy
    assert cache(args, torch.bfloat16) == (args, torch.bfloat16)
    args.cache_text_encoder_outputs = False
    assert cache(args, torch.bfloat16) is None
    args.qwen_image_2_1_task = "edit"
    if family == "qwen_image_2_1":
        with pytest.raises(ValueError, match="cached Qwen3-VL"):
            cache(args, torch.bfloat16)
    else:
        assert cache(args, torch.bfloat16) is None


@pytest.mark.parametrize("family,alias", FAMILIES)
def test_edit_preprocessing_and_nf4_owner(family, alias, tmp_path):
    dataset = tmp_path / "dataset.toml"
    dataset.write_text('[[datasets]]\n[[datasets.subsets]]\nreference_image_dir = "ref"\n', encoding="utf-8")
    qwen = family == "qwen_image_2_1"
    assert uses_qwen_edit(alias, {"dataset_config": str(dataset)}) is qwen
    assert not uses_qwen_edit(family, {})
    config = {"qwen_nf4_compile_experiment": True}
    errors = qwen_nf4_compile_experiment_errors(family, config)
    assert ("model_family=qwen_image_2_1" in errors) is (not qwen)
    assert qwen_nf4_compile_experiment_errors(alias, config) == errors


def test_edit_preprocessing_requires_all_pairs(tmp_path):
    overrides = {"qwen_image_2_1_task": " EDIT "}
    with pytest.raises(ValueError, match="dataset_config"):
        uses_qwen_edit("qwen21", overrides)
    dataset = tmp_path / "dataset.toml"
    dataset.write_text(
        '[[datasets]]\n[[datasets.subsets]]\nreference_image_dir = "ref"\n[[datasets.subsets]]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="every subset"):
        uses_qwen_edit("qwen21", {**overrides, "dataset_config": str(dataset)})


def test_edit_checks_follow_registered_key_without_claiming_other_families(monkeypatch):
    qwen = replace(MODEL_FAMILY_REGISTRY["qwen_image_2_1"], training_task_key="paired_task")
    other = replace(qwen, name="other_edit", aliases=frozenset({"other_edit"}))
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, qwen.name, qwen)
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, other.name, other)
    overrides = {"paired_task": "edit"}
    args = SimpleNamespace(model_family=qwen.name, cache_text_encoder_outputs=False, **overrides)
    cache = anima_strategies.get_text_encoder_outputs_caching_strategy
    with pytest.raises(ValueError, match="cached Qwen3-VL"):
        cache(args, torch.bfloat16)
    with pytest.raises(ValueError, match="dataset_config"):
        uses_qwen_edit(qwen.name, overrides)
    args.model_family = other.name
    assert cache(args, torch.bfloat16) is None
    assert not uses_qwen_edit(other.name, overrides)


@pytest.mark.parametrize("family,alias", FAMILIES)
def test_native_guard_admission(family, alias, monkeypatch):
    calls = []
    monkeypatch.setattr(native_family, "install_guards", lambda model, name: calls.append(name))
    args = SimpleNamespace(model_family=alias, adaptive_precision="off")
    model_loading._install_adaptive_precision(None, args, None, alias)
    assert calls == []
    args.adaptive_precision = "native_fp16"
    if family in {"anima", "krea2_raw"}:
        model_loading._install_adaptive_precision(None, args, None, alias)
    else:
        with pytest.raises(ValueError, match="native FP16"):
            model_loading._install_adaptive_precision(None, args, None, alias)
    assert calls == (["krea2_raw"] if family == "krea2_raw" else [])


def test_native_installation_follows_guard_policy(monkeypatch):
    spec = MODEL_FAMILY_REGISTRY["krea2_raw"]
    future = replace(spec, name="future_native", aliases=frozenset({"future_native"}))
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, future.name, future)
    calls = []
    monkeypatch.setattr(native_family, "install_guards", lambda model, name: calls.append(name))
    args = SimpleNamespace(model_family=future.name, adaptive_precision="native_fp16")
    model_loading._install_adaptive_precision(None, args, None, future.name)
    assert calls == [future.name]


@pytest.mark.parametrize("invalid", ["", " \t ", "unregistered", False, 0])
def test_invalid_family_fails_before_dispatch_or_mutation(invalid, monkeypatch):
    monkeypatch.setenv("ANIMA_MODEL_FAMILY", "anima")
    monkeypatch.setattr(
        anima_strategies, "get_family_plugin", lambda *a, **kw: pytest.fail("invalid family reached plugin")
    )
    metadata = {"existing": "preserved"}
    with pytest.raises(ValueError, match="LoRA checkpoint model_family"):
        _stamp(invalid, metadata)
    assert metadata == {"existing": "preserved"}
    with pytest.raises(ValueError, match="model_family"):
        _freeze(invalid)
    with pytest.raises(ValueError, match="model_family"):
        uses_qwen_edit(invalid, {"dataset_config": "must-not-open.toml"})
    assert qwen_nf4_compile_experiment_errors(
        invalid, {"qwen_nf4_compile_experiment": True}
    ) == [f"unknown model_family={invalid!r}"]

    args = SimpleNamespace(model_family=invalid, cache_text_encoder_outputs=False)
    for factory in (
        anima_strategies.get_tokenize_strategy,
        anima_strategies.get_latents_caching_strategy,
        anima_strategies.get_text_encoding_strategy,
    ):
        with pytest.raises(ValueError, match="args.model_family"):
            factory(args)
    with pytest.raises(ValueError, match="args.model_family"):
        anima_strategies.get_text_encoder_outputs_caching_strategy(args, torch.bfloat16)
    with pytest.raises(ValueError, match="args.model_family"):
        model_loading.load_target_model(None, args, None, None)
    with pytest.raises(ValueError, match="args.model_family"):
        model_loading.load_unet_lazily(None, args, None, None, [])
    with pytest.raises(ValueError, match="model_family"):
        model_loading._install_adaptive_precision(None, args, None, invalid)


def test_missing_family_preserves_checkpoint_and_environment_defaults(monkeypatch):
    monkeypatch.setenv("ANIMA_MODEL_FAMILY", "krea2")
    metadata = {}
    _stamp(None, metadata)
    assert "ss_model_family" not in metadata
    _freeze(None)
    assert anima_strategies.resolve_training_family(SimpleNamespace()) == "krea2_raw"
    monkeypatch.setenv("ANIMA_MODEL_FAMILY", "")
    with pytest.raises(ValueError, match="ANIMA_MODEL_FAMILY"):
        anima_strategies.resolve_training_family(SimpleNamespace(model_family=None))


def test_loader_resolver_patch_reaches_both_entry_points(monkeypatch):
    loading = import_module("library.training.model_loading")
    args = SimpleNamespace(blocks_to_swap=0)
    monkeypatch.setenv("ANIMA_MODEL_FAMILY", "anima")
    monkeypatch.setattr(loading, "resolve_model_family", lambda _: "krea2_raw")
    monkeypatch.setattr("library.ops.fusion_config.configure_dit_triton_fusion", lambda _: None)
    model = torch.nn.Identity()
    monkeypatch.setattr(loading, "_load_krea2_dit", lambda *a: (model, []))
    trainer = SimpleNamespace()
    assert loading.load_target_model(trainer, args, None, None, False, False)[0] == "krea2_raw"
    load_dit = getattr(loading, "load_unet_lazily")
    assert load_dit(trainer, args, None, None, []) == (model, [])
    assert anima_strategies.resolve_training_family(args) == "anima"
    args.model_family = ""
    with pytest.raises(ValueError, match="args.model_family"):
        load_dit(trainer, args, None, None, [])


def test_lazy_anima_strategy_alias_remains_patchable(monkeypatch):
    from library import anima

    # Exercise the compatibility alias without importing a tokenizer backend.
    original = SimpleNamespace()
    monkeypatch.setattr(anima, "strategy", original, raising=False)
    assert getattr(anima_strategies, "strategy_anima") is original
    replacement = SimpleNamespace(AnimaTokenizeStrategy=SimpleNamespace)
    monkeypatch.setitem(vars(anima_strategies), "strategy_anima", replacement)
    args = SimpleNamespace(
        qwen3="q", t5_tokenizer_path="t", qwen3_max_token_length=8, t5_max_token_length=8
    )
    strategy = anima_strategies._anima_tokenize_strategy(args)
    strategy.qwen3_tokenizer = object()
    assert anima_strategies.get_tokenizers(strategy) == [strategy.qwen3_tokenizer]


@pytest.mark.parametrize("stamp", ["", " \t ", "unregistered", "moss_image"])
def test_save_rejects_invalid_or_conflicting_existing_stamp(stamp):
    metadata = {"ss_model_family": stamp}
    with pytest.raises(ValueError, match="ss_model_family|cross-family"):
        _stamp("anima", metadata)
    assert metadata == {"ss_model_family": stamp}


@pytest.mark.parametrize("target", ["anima", None])
@pytest.mark.parametrize("stamp", ["", " \t ", "unregistered"])
def test_resume_validates_present_stamp_before_loading_tensors(tmp_path, monkeypatch, target, stamp):
    path = str(tmp_path / "adapter.safetensors")
    save_file({"weight": torch.ones(1)}, path, metadata={"ss_model_family": stamp})
    network = SimpleNamespace(cfg=SimpleNamespace(model_family=target))
    monkeypatch.setattr("safetensors.torch.load_file", lambda *_: pytest.fail("read invalid weights"))
    with pytest.raises(ValueError, match="ss_model_family"):
        load_lora_network_weights(network, path)


@pytest.mark.parametrize("family,stamp", [("anima", None), ("krea2_raw", "krea2")])
def test_resume_accepts_legacy_and_matching_metadata(tmp_path, family, stamp):
    metadata = {} if stamp is None else {"ss_model_family": stamp}
    _stamp(family, metadata)
    assert metadata.get("ss_model_family") == (None if stamp is None else family)
    path = str(tmp_path / "valid.safetensors")
    expected = torch.full((1, 1), 2.0)
    save_file({"weight": expected}, path, metadata=metadata)
    network = torch.nn.Linear(1, 1, bias=False)
    network.cfg = LoRANetworkCfg(model_family=family)
    network.unet_loras = []
    network.text_encoder_loras = []
    load_lora_network_weights(network, path)
    torch.testing.assert_close(network.weight, expected)
