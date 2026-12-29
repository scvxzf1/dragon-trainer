"""Local MOSS capacity and CPU contracts for the AUTO inventory and probe."""

from contextlib import contextmanager
from dataclasses import replace
import json
from types import SimpleNamespace as NS

import pytest
import safetensors
from safetensors.torch import save_file
import torch

from library.models.family_registry import MODEL_FAMILY_REGISTRY
from library.models.moss_image.dit import MOSSImageTransformer
from library.runtime.offloading import ModelOffloader
from library.training.auto_block_swap import capacity, probe, resources
from library.training.auto_block_swap.process import ProbeComplete
from library.training.auto_block_swap.resources import GIB, HostMemory


FAMILY = "moss_image"
DEPTH = 42


def _capacity(path):
    return capacity._moss_image_capacity(path, FAMILY, MODEL_FAMILY_REGISTRY[FAMILY])


def _preload(path):
    return capacity.preload_model_capacity(
        NS(model_family=FAMILY, pretrained_model_name_or_path=str(path))
    )


def _write_config(root, count):
    (root / "config.json").write_text(json.dumps({"num_layers": count}), encoding="utf-8")


def _checkpoint(root, indices, prefix="", extra_keys=()):
    path = root / "moss.safetensors"
    keys = [f"{prefix}layers.{i}.proj.q.weight" for i in indices]
    save_file({key: torch.zeros(1) for key in [*keys, *extra_keys]}, str(path))
    return path


@pytest.mark.parametrize("nested", [False, True])
def test_moss_directory_capacity(tmp_path, nested):
    root = tmp_path
    if nested:
        _write_config(root, 3)  # The component config takes precedence.
        root = tmp_path / "transformer"
        root.mkdir()
    _write_config(root, DEPTH)
    assert _capacity(tmp_path) == DEPTH
    assert _preload(tmp_path) == {
        "model_family": FAMILY, "block_count": DEPTH, "model_limit": DEPTH - 2,
    }


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model.", "transformer.", "net."])
def test_moss_single_file_uses_only_header_keys(tmp_path, monkeypatch, prefix):
    path = _checkpoint(
        tmp_path, range(DEPTH), prefix,
        extra_keys=[f"{prefix}layers.0.norm1.weight", "text_embedder.layers.99.weight"],
    )
    real_open = safetensors.safe_open
    opened = []

    @contextmanager
    def keys_only(filename, **kwargs):
        assert kwargs["framework"] == "np"
        with real_open(filename, **kwargs) as handle:
            opened.append(filename)
            yield NS(keys=handle.keys)  # No tensor or slice access.

    monkeypatch.setattr(safetensors, "safe_open", keys_only)
    assert _preload(path) == {
        "model_family": FAMILY, "block_count": DEPTH, "model_limit": DEPTH - 2,
    }
    assert opened == [str(path)]


@pytest.mark.parametrize("path", [None, "", "   "])
def test_moss_empty_path_fails_closed(path):
    with pytest.raises(ValueError, match="path is required"):
        _capacity(path)


def test_moss_missing_or_unreadable_structure(tmp_path):
    with pytest.raises(ValueError, match="Expected a local MOSS-Image"):
        _preload(tmp_path / "missing.safetensors")
    with pytest.raises(ValueError, match="config"):
        _capacity(tmp_path)
    for name, error in (("broken.safetensors", "header"), ("unsupported.pt", "Expected a local")):
        path = tmp_path / name
        path.write_bytes(b"invalid")
        with pytest.raises(ValueError, match=error):
            _capacity(path)


@pytest.mark.parametrize("data", [b"", (32).to_bytes(8, "little") + b'{"layers.0'])
def test_moss_empty_or_truncated_header(tmp_path, data):
    path = tmp_path / "broken.safetensors"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="safetensors header"):
        _capacity(path)


@pytest.mark.parametrize("layout", ["root", "transformer", "both"])
def test_moss_corrupt_config_propagates_strict_parse_error(tmp_path, layout):
    root = tmp_path
    if layout == "both":
        _write_config(root, DEPTH)
    if layout != "root":
        root = tmp_path / "transformer"
        root.mkdir()
    (root / "config.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt HF config") as error:
        _capacity(tmp_path)
    assert isinstance(error.value.__cause__, json.JSONDecodeError)


@pytest.mark.parametrize("content", ["[]", "{}", '{"n_layers": 42}'])
def test_moss_malformed_nested_config_never_falls_back(tmp_path, content):
    _write_config(tmp_path, DEPTH)
    transformer = tmp_path / "transformer"
    transformer.mkdir()
    (transformer / "config.json").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="config"):
        _capacity(tmp_path)


@pytest.mark.parametrize("count", [None, True, "42", 42.0, 0, -1, 1, 2, 4, 41, 43])
def test_moss_invalid_or_unregistered_depth(tmp_path, count):
    _write_config(tmp_path, count)
    with pytest.raises(ValueError, match="Invalid swappable model block count|Unsupported moss_image"):
        _capacity(tmp_path)


@pytest.mark.parametrize(
    "indices,extra_keys,error",
    [
        ([], ["text_embedder.blocks.0.weight"], "contiguous layers"),
        (range(1, DEPTH), [], "contiguous layers"),
        ([i for i in range(DEPTH) if i != 13], [], "contiguous layers"),
        (range(2), [], "Invalid swappable model block count"),
        (range(DEPTH - 1), [], "Unsupported moss_image"),
        (range(DEPTH), ["layers.invalid.weight"], "layer key"),
        (range(DEPTH), ["layers.-1.weight"], "layer key"),
        (range(DEPTH), ["layers.00.weight"], "layer key"),
        (range(DEPTH), ["net.layers.0.proj.q.weight"], "duplicate"),
        (range(DEPTH), ["layers.0.x", "model.diffusion_model.layers.0.x"], "duplicate"),
    ],
)
def test_moss_unknown_or_incomplete_layer_keys(tmp_path, indices, extra_keys, error):
    path = _checkpoint(tmp_path, indices, extra_keys=extra_keys)
    with pytest.raises(ValueError, match=error):
        _capacity(path)


def test_moss_preload_uses_registered_depths_not_a_hardcoded_default(tmp_path, monkeypatch):
    spec = MODEL_FAMILY_REGISTRY[FAMILY]
    topology = replace(spec.topology, known_num_blocks=frozenset({4, DEPTH}))
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, FAMILY, replace(spec, topology=topology))
    _write_config(tmp_path, 4)
    assert _preload(tmp_path)["model_limit"] == 2
    assert _preload(_checkpoint(tmp_path, range(4)))["block_count"] == 4


@pytest.fixture
def moss_base(monkeypatch):
    spec = MODEL_FAMILY_REGISTRY[FAMILY]
    topology = replace(spec.topology, supports_adaptive_swap_capacity=True)
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, FAMILY, replace(spec, topology=topology))
    monkeypatch.delenv("ANIMA_BLOCK_SWAP_DISK_SLAB_DIR", raising=False)
    model = MOSSImageTransformer(
        dim=16, ffn_dim=32, num_heads=2, num_layers=DEPTH, text_dim=16, freq_dim=8,
    ).bfloat16().requires_grad_(False)
    model.enable_gradient_checkpointing()
    return model


@pytest.fixture
def moss_model(moss_base):
    model = moss_base
    model.enable_block_swap(1, torch.device("cpu"), transfer_dtype="bf16", profile_jsonl="off")
    assert isinstance(model.offloader, ModelOffloader)
    return model


def test_moss_zero_swap_without_offloader(moss_base, tmp_path, monkeypatch):
    model = moss_base
    assert model.enable_block_swap(0, torch.device("cpu")) is None
    assert model.blocks_to_swap == 0 and model.offloader is None
    _write_config(tmp_path, DEPTH)
    expected = _preload(tmp_path)
    # With no spare RAM even a one-block swap would exceed the budget.
    memory = HostMemory(16 * GIB, 2 * GIB, 0, 0, 0, 0)
    monkeypatch.setattr(resources, "host_memory", lambda: memory)
    monkeypatch.setattr(probe, "host_memory", lambda: memory)
    args = NS(model_family=FAMILY, blocks_to_swap=0, _auto_swap_probe={"inventory": False})
    measured = capacity.loaded_host_capacity(args, model, expected)
    assert measured["host_limit"] == 0
    assert measured["host_budget_reason"] == "measured_cpu_model"
    probe.after_model_load(args, model)
    args.auto_block_swap_preference = "ram"
    args._auto_swap_probe = {"inventory": True}
    with pytest.raises(ProbeComplete) as inventory:
        probe.after_model_load(args, model)
    assert inventory.value.result["status"] == "inventory"
    assert inventory.value.result["host_swap_limit"] == 0
    assert model.offloader is None

    args._auto_swap_probe = None
    args._auto_swap_resolved = True
    monkeypatch.setattr(probe, "host_memory", lambda: pytest.fail("unexpected budget check"))
    probe.after_model_load(args, model)


def test_moss_loaded_capacity_and_probe_inventory(moss_model, tmp_path, monkeypatch):
    model = moss_model
    _write_config(tmp_path, DEPTH)
    expected = _preload(tmp_path)
    assert capacity.loaded_blocks(model, FAMILY) is model.layers
    assert capacity.loaded_model_limit(model, FAMILY) == expected["model_limit"]
    sizes = [sum(p.nbytes for p in layer.parameters()) for layer in model.layers]
    assert len(sizes) == DEPTH and min(sizes) > 0
    assert probe.model_block_bytes(model, FAMILY) == sizes

    # Leave exactly enough space for all masters, two scratch blocks and one tail.
    available = 2 * GIB + sum(sizes) + 2 * max(sizes) + sizes[-1]
    memory = HostMemory(16 * GIB, available, 0, 0, 0, 0)
    monkeypatch.setattr(resources, "host_memory", lambda: memory)
    monkeypatch.setattr(probe, "host_memory", lambda: memory)
    args = NS(model_family=FAMILY, blocks_to_swap=1, _auto_swap_probe={"inventory": True})
    assert capacity.loaded_host_capacity(args, model, expected) == {
        "host_limit": 1, "host_budget_reason": "measured_cpu_model",
        "host_after_model_load": memory.to_dict(),
    }
    with pytest.raises(ValueError, match="structure drifted"):
        capacity.loaded_host_capacity(args, model, {**expected, "block_count": DEPTH - 1})
    with pytest.raises(ProbeComplete) as inventory:
        probe.after_model_load(args, model)
    assert inventory.value.result == {
        "status": "inventory", "block_count": DEPTH, "block_bytes": sizes,
        "model_swap_limit": DEPTH - 2, "host_swap_limit": 1,
        "host_after_model_load": memory.to_dict(),
    }
    args._auto_swap_probe = {"inventory": False}
    probe.after_model_load(args, model)
    args.blocks_to_swap = 2
    with pytest.raises(ProbeComplete) as limited:
        probe.after_model_load(args, model)
    assert limited.value.result["status"] == "host_limit"
    assert getattr(model.offloader, "master_scope", "all") == "all"
    model.prepare_block_swap_before_forward(free_cache=False)
    assert model.offloader._frozen_weight_bytes_by_block == sizes
    assert model.offloader._frozen_weight_master_bytes == sum(sizes)


def test_moss_participating_masters_and_probe_report(moss_model, monkeypatch):
    model = moss_model
    # Exercise the offloader contract directly, independent of the CLI RAM gate.
    args = NS(model_family=FAMILY, blocks_to_swap=1, auto_block_swap_preference="ram",
              _auto_swap_probe={"inventory": False})
    monkeypatch.setattr(probe, "host_memory", lambda: HostMemory(16 * GIB, 8 * GIB, 0, 0, 0, 0))
    probe.after_model_load(args, model)
    assert model.offloader.master_scope == "participating"
    sizes = probe.model_block_bytes(model, FAMILY)
    model.prepare_block_swap_before_forward(free_cache=False)
    active = [sizes[0], *([0] * (DEPTH - 2)), sizes[-1]]
    assert model.offloader._frozen_weight_bytes_by_block == active
    assert model.offloader._frozen_weight_master_bytes == sum(active) > 0
    with pytest.raises(ValueError, match="training only"):
        model.switch_block_swap_for_inference()

    # CPU-only report wiring. Timings and device capacity are synthetic.
    accelerator = NS(device=torch.device("cpu"), num_processes=1, unwrap_model=lambda m: m)
    group = NS(set_current_epoch=lambda epoch: None)
    state = NS(
        args=args, accelerator=accelerator, train_ctx=NS(train_text_encoder=False),
        train_dataloader=NS(dataset=group), current_epoch=NS(value=0),
        network=NS(on_epoch_start=lambda *a: None), unet=model, text_encoder=None,
        optimizer_train_fn=lambda: None,
    )
    with pytest.raises(ValueError, match="single-process CUDA"):
        probe.run_probe(None, state)
    accelerator.device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: NS(total_memory=16 * GIB))
    monkeypatch.setattr(probe, "representative_batches", lambda _: [{"weight": 1}])
    samples = [{"case": 0, "update": i, "seconds": 1.0, "headroom": 3 * GIB} for i in range(3)]
    monkeypatch.setattr(probe, "_probe_updates", lambda *a: samples)
    with pytest.raises(ProbeComplete) as report:
        probe.run_probe(None, state)
    assert report.value.result["cpu_master_bytes"] == sum(active)
    assert report.value.result["cpu_master_bytes_by_block"] == active
