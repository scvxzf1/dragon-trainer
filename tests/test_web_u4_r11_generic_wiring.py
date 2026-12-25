"""Regression coverage for family dispatch in cache audits and weight analysis."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from library.models import family_registry
from web.services.config import cache_audit
from web.services.weight_analysis import topology

FAMILIES = tuple(family_registry.MODEL_FAMILY_REGISTRY)


@pytest.mark.parametrize("family", FAMILIES)
def test_edit_task_precedence(family):
    edit = family == "qwen_image_2_1"
    assert cache_audit._is_qwen_edit({"task": " EDIT "}, family) is edit
    assert cache_audit._is_qwen_edit({"qwen_image_2_1_task": "edit"}, family) is edit
    assert cache_audit._is_qwen_edit({"qwen_image_2_1_task": "", "task": "edit"}, family) is edit
    assert not cache_audit._is_qwen_edit({"qwen_image_2_1_task": "t2i", "task": "edit"}, family)
    assert not cache_audit._is_qwen_edit({}, family)


def test_edit_detection_follows_spec_instead_of_family_or_key_name(monkeypatch):
    spec = replace(
        family_registry.get_model_family_spec("anima"),
        supported_tasks=frozenset({"t2i", "edit"}),
        training_task_key="custom_task",
    )
    monkeypatch.setattr(cache_audit, "get_model_family_spec", lambda family: spec)
    cfg = {"custom_task": " Edit ", "qwen_image_2_1_task": "t2i", "task": "t2i"}
    assert cache_audit._is_qwen_edit(cfg, "anima")
    spec = replace(spec, supported_tasks=frozenset({"t2i"}))
    assert not cache_audit._is_qwen_edit(cfg, "anima")
    spec = replace(spec, supported_tasks=frozenset({"edit"}), training_task_key=None)
    assert not cache_audit._is_qwen_edit({"task": "edit"}, "anima")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("encoder", ["  encoders/qwen3  ", "  ", None])
def test_only_moss_resolves_nonempty_encoder_paths(monkeypatch, family, encoder):
    resolved = []
    forwarded = []

    def resolve_path(value):
        resolved.append(value)
        return Path("resolved") / value

    plugin = SimpleNamespace(build_text_cache_strategy=lambda args, dtype: forwarded.append(args.qwen3))
    monkeypatch.setattr(cache_audit, "get_family_plugin", lambda family, capability: plugin)
    monkeypatch.setattr(cache_audit, "_cache_weight_dtype", lambda cfg: None)
    cache_audit.audit_dataset_row_caches(
        {"model_family": family, "use_text_cache": True, "qwen3": encoder},
        {"image_dir": "images"},
        [],
        resolve_path=resolve_path,
    )
    should_resolve = family == "moss_image" and bool((encoder or "").strip())
    assert ("encoders/qwen3" in resolved) is should_resolve
    assert forwarded == [Path("resolved/encoders/qwen3") if should_resolve else encoder]


@pytest.mark.parametrize("family", FAMILIES)
def test_bucket_alignment_with_and_without_manager(family):
    qwen = family == "qwen_image_2_1"
    size = (1001, 771)
    for settings in ({}, {"bucket_no_upscale": True}):
        select = cache_audit._row_bucket_selector({"settings": settings}, family)
        assert select(size) == ((992, 768) if qwen else size)
    fixed = {"settings": {"enable_bucket": False, "resolution": 1001}}
    assert cache_audit._row_bucket_selector(fixed, family)(size) == ((992, 992) if qwen else (1001, 1001))
    managed = {"settings": {"resolution": 512, "bucket_reso_steps": 16}}
    select = cache_audit._row_bucket_selector(managed, family)
    assert select((321, 777)) == ((320, 768) if qwen else (336, 800))


def test_bucket_dispatch_rejects_unhandled_sixth_family(monkeypatch):
    registry = family_registry.MODEL_FAMILY_REGISTRY
    extra = replace(registry["anima"], name="synthetic")
    monkeypatch.setattr(family_registry, "MODEL_FAMILY_REGISTRY", {**registry, extra.name: extra})
    for family in (extra.name, "anima"):
        with pytest.raises(family_registry.ModelFamilyHandlerError, match="missing=synthetic"):
            cache_audit._row_bucket_selector({}, family)


def test_latent_validation_errors_keep_invalid_status_and_path(monkeypatch):
    def fail(*args):
        raise ValueError("malformed data")

    image = Path("images/sample.png")
    kwargs = {
        "image_dir": image.parent,
        "cache_dir": Path("cache"),
        "suffix": "_anima.npz",
        "strategy": SimpleNamespace(is_disk_cached_latents_expected=fail),
        "flip_aug": False,
        "bucket_reso": (512, 768),
    }
    monkeypatch.setattr(cache_audit, "_image_size", fail)
    assert cache_audit._validate_latent(image, embedded_alpha=False, **kwargs) == ("invalid", str(image))
    monkeypatch.setattr(Path, "is_file", lambda path: True)
    latent = cache_audit._validate_latent(image, embedded_alpha=False, image_size=(600, 800), **kwargs)
    assert latent == ("invalid", str(Path("cache/sample_0600x0800_anima.npz")))
    condition = cache_audit._validate_condition_latent(image, **kwargs)
    assert condition == ("invalid", str(Path("cache/sample_0512x0768_anima.npz")))


@pytest.mark.parametrize(
    "name, family, depth",
    [
        ("lora_unet_blocks_27_mlp_layer_1", "anima", 28),
        ("blocks_39_cross_attn_k", "anima", 40),
        ("blocks_27_attn_wq", "krea2_raw", 28),
        ("layers_29_feed_forward_w1", "z_image", 30),
        ("lora_transformer_transformer_blocks_31_attn", "qwen_image_2_1", 32),
        ("diffusion_model_layers_41_proj_v", "moss_image", 42),
        ("blocks_0_unrecognized", "unknown", None),
    ],
)
def test_topology_from_weight_signatures(name, family, depth):
    actual = topology.resolve_topology({}, [f"{name}.lora_down.weight"])
    assert actual == topology.Topology(family, family, depth)
    assert actual.heuristic_supported is ((family, depth) == ("anima", 28))


@pytest.mark.parametrize(
    "metadata, expected",
    [
        ({"ss_anima_arch": "legacy-40"}, ("anima", "legacy-40", 40)),
        ({"ss_base_model_version": " Anima "}, ("anima", "anima", 28)),
        ({"ss_anima_num_blocks": " 40 "}, ("anima", "anima", 40)),
        ({"ss_anima_num_blocks": "28x"}, ("anima", "anima", None)),
        ({"modelspec.architecture": "unrecognized"}, ("unknown", "unrecognized", None)),
        ({"ss_model_family": "unregistered", "ss_anima_arch": "anima"}, ("unknown", "anima", None)),
        ({"ss_model_family": "moss", "modelspec.architecture": "anima"}, ("moss_image", "anima", 42)),
        ({"modelspec.architecture": "Krea-2", "ss_anima_arch": "legacy"}, ("krea2_raw", "Krea-2", 28)),
        ({"modelspec.architecture": "custom", "ss_anima_arch": "legacy"}, ("anima", "custom", 28)),
        ({"ss_base_model_version": "z-image", "ss_anima_num_blocks": "40"}, ("z_image", "z_image", 30)),
    ],
)
def test_metadata_precedes_weight_signatures(metadata, expected):
    actual = topology.resolve_topology(metadata, ["transformer_blocks_0_attn"])
    assert actual == topology.Topology(*expected)
    assert actual.heuristic_supported is ((actual.family, actual.depth) == ("anima", 28))


def test_contradicted_depth_stamp_does_not_guess():
    actual = topology.resolve_topology({"ss_anima_num_blocks": "28"}, ["blocks_28_self_attn_q"])
    assert actual == topology.Topology("anima", "anima", None)
    assert not actual.heuristic_supported


def test_unique_container_precedence_and_auxiliary_branches():
    keys = ["layers_0_proj_q", "blocks_0_mlp_gate", "llm_adapter_blocks_1_proj"]
    assert topology.resolve_topology({}, keys).family == "anima"
    adapter = topology.parse_layer_name(keys[-1])
    assert (adapter["branch"], adapter["block"], adapter["component"]) == ("llm_adapter", 1, "proj")
    for container in ("noise_refiner", "context_refiner"):
        keys.append(f"{container}_2_proj")
        assert topology.resolve_topology({}, keys).family == "z_image"
        refiner = topology.parse_layer_name(keys[-1])
        assert (refiner["branch"], refiner["refiner_block"], refiner["component"]) == (
            "refiner", 2, f"{container}_proj",
        )
    keys.append("transformer_blocks_0_attn")
    assert topology.resolve_topology({}, keys).family == "qwen_image_2_1"


def test_shared_container_matches_follow_sorted_layer_names():
    keys = ["layers_0_proj_q", "layers_0_attention_to_k"]
    assert topology.resolve_topology({}, keys).family == "z_image"
    keys.extend(["blocks_1_self_attn_q", "blocks_0_mlp_gate"])
    assert topology.resolve_topology({}, keys).family == "krea2_raw"


def test_topology_rule_families_must_be_registered(monkeypatch):
    rules = topology._FAMILY_TOPOLOGY_RULES
    assert set(rules) == set(FAMILIES)
    monkeypatch.setitem(rules, "unregistered", rules["anima"])
    with pytest.raises(ValueError, match="unregistered"):
        topology._index_signatures()
