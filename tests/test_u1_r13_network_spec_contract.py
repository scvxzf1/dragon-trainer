"""Contract coverage for adding a dynamic thirteenth NetworkSpec."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Mapping

import pytest
import torch
from safetensors.torch import save_file

from networks import NetworkSpec


registry = importlib.import_module("networks.registry")

SYNTHETIC_NAME = "synthetic_13"
SYNTHETIC_SELECTOR = "synthetic_13_enabled"
SYNTHETIC_CONFIG = "synthetic_13_config"
SYNTHETIC_WEIGHT_SUFFIX = ".synthetic_13.weight"
SYNTHETIC_KIND = "Synthetic13"


@pytest.fixture
def synthetic_spec(monkeypatch: pytest.MonkeyPatch) -> NetworkSpec:
    """Install one spec without importing or mutating a plugin package."""

    monkeypatch.setattr(registry, "ensure_builtin_plugins_loaded", lambda: None)

    def selector(kwargs: Mapping[str, Any]) -> bool:
        return bool(kwargs.get(SYNTHETIC_SELECTOR))

    def preprocess(weights_sd: dict[str, Any]) -> dict[str, Any]:
        weights_sd["synthetic_13.preprocessed"] = True
        return weights_sd

    def detect(ctx: Any) -> bool:
        if (
            ctx.key.endswith(SYNTHETIC_WEIGHT_SUFFIX)
            and ctx.metadata.get("ss_network_spec") == SYNTHETIC_NAME
        ):
            ctx.state["synthetic_13_seen"] = True
            ctx.modules_dim[ctx.lora_name] = 13
            ctx.modules_alpha[ctx.lora_name] = 13
            ctx.plain_module_names.add(ctx.lora_name)
            return True
        return False

    def finish(
        state: dict[str, Any],
        modules_dim: dict[str, int],
        modules_alpha: dict[str, Any],
    ) -> dict[str, Any]:
        del modules_dim, modules_alpha
        if state.get("synthetic_13_seen"):
            return {"detected_spec": SYNTHETIC_NAME}
        return {}

    def continue_kind(ctx: Any) -> str | None:
        if ctx.metadata.get("ss_network_spec") == SYNTHETIC_NAME:
            return SYNTHETIC_KIND
        if any(SYNTHETIC_WEIGHT_SUFFIX in key for key in ctx.lowered_keys):
            return SYNTHETIC_KIND
        return None

    spec = NetworkSpec(
        name=SYNTHETIC_NAME,
        module_class=object,
        kwarg_flags=(SYNTHETIC_SELECTOR, SYNTHETIC_CONFIG),
        selector=selector,
        preprocess_weights=preprocess,
        detect_from_weights=detect,
        finish_weight_detection=finish,
        continue_weight_kind=continue_kind,
    )
    monkeypatch.setitem(registry.NETWORK_REGISTRY, spec.name, spec)
    return spec


def test_synthetic_spec_is_dynamic_across_kwargs_and_resolution(
    synthetic_spec: NetworkSpec,
) -> None:
    all_kwargs = set(registry.all_network_kwargs())
    assert {SYNTHETIC_SELECTOR, SYNTHETIC_CONFIG} <= all_kwargs

    selected = registry.resolve_network_spec(
        {SYNTHETIC_SELECTOR: True, SYNTHETIC_CONFIG: "configured"}
    )
    assert selected is synthetic_spec

    # A registered spec with a false selector must leave the existing plain
    # LoRA default intact.
    assert (
        registry.resolve_network_spec(
            {SYNTHETIC_SELECTOR: False, SYNTHETIC_CONFIG: "configured"}
        ).name
        == "lora"
    )


def test_synthetic_spec_rejects_ambiguous_selector_collision(
    synthetic_spec: NetworkSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    del synthetic_spec
    collision = NetworkSpec(
        name="synthetic_13_collision",
        module_class=object,
        kwarg_flags=("synthetic_13_collision_enabled",),
        selector=lambda kwargs: bool(kwargs.get("synthetic_13_collision_enabled")),
    )
    monkeypatch.setitem(registry.NETWORK_REGISTRY, collision.name, collision)

    with pytest.raises(ValueError, match="multiple mutually exclusive network selectors"):
        registry.resolve_network_spec(
            {
                SYNTHETIC_SELECTOR: True,
                "synthetic_13_collision_enabled": True,
            }
        )


def test_synthetic_spec_dispatches_weight_detection_and_plugin_hooks(
    synthetic_spec: NetworkSpec,
) -> None:
    del synthetic_spec
    key = f"lora_unet_blocks_0_q_proj{SYNTHETIC_WEIGHT_SUFFIX}"
    weights = {key: object()}
    metadata = {"ss_network_spec": SYNTHETIC_NAME}

    modules_dim: dict[str, int] = {}
    modules_alpha: dict[str, Any] = {}
    plain_module_names: set[str] = set()
    detected = registry.detect_network_spec_from_weights(
        weights,
        metadata,
        modules_dim,
        modules_alpha,
        plain_module_names,
    )

    assert detected["detected_spec"] == SYNTHETIC_NAME
    assert modules_dim == {"lora_unet_blocks_0_q_proj": 13}
    assert plain_module_names == {"lora_unet_blocks_0_q_proj"}

    unmatched = registry.detect_network_spec_from_weights(
        weights,
        {},
        {},
        {},
        set(),
    )
    assert "detected_spec" not in unmatched

    preprocessed = registry.preprocess_weights_from_plugins({"unrelated": object()})
    assert preprocessed["synthetic_13.preprocessed"] is True

    assert (
        registry.continue_weight_kind_from_plugins([key], metadata)
        == SYNTHETIC_KIND
    )
    assert (
        registry.continue_weight_kind_from_plugins([key], {})
        == SYNTHETIC_KIND
    )


@pytest.mark.parametrize("declared_spec", [SYNTHETIC_NAME, "unregistered_network_spec"])
def test_merge_rejects_undeclared_network_spec(
    tmp_path: Path, synthetic_spec: NetworkSpec, declared_spec: str
) -> None:
    del synthetic_spec
    from scripts.merge_to_dit import scan_non_bakeable_adapter

    adapter = tmp_path / f"{declared_spec}.safetensors"
    weights = {
        "lora_unet_blocks_0_q_proj.lora_down.weight": torch.ones(2, 4),
        "lora_unet_blocks_0_q_proj.lora_up.weight": torch.ones(6, 2),
    }
    save_file(weights, str(adapter), metadata={"ss_network_spec": declared_spec})

    with pytest.raises(ValueError, match="unsupported ss_network_spec"):
        scan_non_bakeable_adapter(adapter, weights)
