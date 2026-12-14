from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from tests.test_weight_analysis_service import _patch_weight_analysis_root, _training_output
from web.routes.analysis import handle_analysis_inspect
from web.services import preview_service, settings_service, weight_analysis_service
from web.services.weight_analysis.cache import inspect_cached
from web.services.weight_analysis.diagnostics import export_safe_metadata
from web.services.weight_analysis.layers import _compute_layers, _finalize_layer_contributions, _linear_stats, _lokr_stats
from web.services.weight_analysis.topology import resolve_topology


@pytest.mark.parametrize(
    "metadata,name,depth,branch,block,heuristic",
    [
        ({"ss_model_family": "anima"}, "lora_unet_blocks_2_mlp_layer1", 28, "main", 2, True),
        ({"ss_model_family": "anima"}, "lora_unet_llm_adapter_blocks_2_mlp_layer1", 28, "llm_adapter", 2, True),
        ({"ss_model_family": "anima", "ss_anima_num_blocks": "40"}, "lora_unet_blocks_2_mlp_layer1", 40, "main", 2, False),
        ({"ss_model_family": "krea2_raw"}, "lora_unet_blocks_2_attn_wq", 28, "main", 2, False),
        ({"ss_model_family": "z_image"}, "lora_unet_layers_2_attention_to_q", 30, "main", 2, False),
        ({"ss_model_family": "z_image"}, "lora_unet_noise_refiner_0_attention_to_q", 30, "refiner", None, False),
        ({"ss_model_family": "qwen_image_2_1"}, "lora_unet_transformer_blocks_2_attn", 32, "main", 2, False),
        ({"ss_model_family": "moss_image"}, "lora_unet_layers_2_proj_q", 42, "main", 2, False),
    ],
)
def test_registered_topologies(metadata, name, depth, branch, block, heuristic):
    topology = resolve_topology(metadata, [name])
    from web.services.weight_analysis.topology import parse_layer_name

    layer = parse_layer_name(name, topology)
    assert topology.depth == depth
    assert topology.heuristic_supported is heuristic
    assert layer["branch"] == branch and layer["block"] == block


def test_gram_and_lokr_factor_statistics_are_exact():
    torch.manual_seed(13)
    down = torch.randn(37, 1200, dtype=torch.float16)
    up = torch.randn(900, 37, dtype=torch.bfloat16)
    scale = 0.17
    row = _linear_stats("blocks_0_mlp_layer1", up.float(), down.float(), scale * 37, 37)
    dense = (up.float() @ down.float()) * scale
    assert math.isclose(row["fro_norm"] ** 2, dense.square().sum().item(), rel_tol=1e-5)
    assert math.isclose(row["mean_abs"], dense.abs().mean().item(), rel_tol=1e-5)
    a, b = torch.randn(8, 7), torch.randn(11, 6)
    lokr = _lokr_stats("blocks_0_proj", {".lokr_w1": a, ".lokr_w2": b}, 0.0, 8)
    dense_kron = torch.kron(a, b) * 0
    assert lokr["status"] == "zero"
    assert lokr["delta_param_count"] == dense_kron.numel()


def test_missing_shape_nonfinite_and_zero_statuses():
    prefix = "lora_unet_blocks_0_mlp_layer1"
    rows = _compute_layers({f"{prefix}.lora_down.weight": torch.ones(2, 3)}, "LoRA", {})
    assert rows[0]["status"] == "missing_pair"
    rows = _compute_layers({
        f"{prefix}.lora_down.weight": torch.ones(2, 3),
        f"{prefix}.lora_up.weight": torch.ones(4, 3),
    }, "LoRA", {})
    assert rows[0]["status"] == "invalid_shape" and rows[0]["error"]
    rows = _compute_layers({
        f"{prefix}.lora_down.weight": torch.ones(1, 2),
        f"{prefix}.lora_up.weight": torch.tensor([[float("nan")]]),
    }, "LoRA", {})
    assert rows[0]["status"] == "nonfinite"
    rows = _compute_layers({
        f"{prefix}.lora_down.weight": torch.ones(1, 2),
        f"{prefix}.lora_up.weight": torch.zeros(3, 1),
        f"{prefix}.alpha": torch.tensor(0.),
    }, "LoRA", {})
    assert rows[0]["status"] == "zero" and rows[0]["alpha"] == 0
    finalized = _finalize_layer_contributions(rows)
    assert weight_analysis_service._heatmap(finalized)["zero_cells_count"] == 1


def test_lokr_w2_decomposition_is_supported():
    prefix = "lora_unet_blocks_0_proj"
    state = {
        f"{prefix}.lokr_w1": torch.eye(2),
        f"{prefix}.lokr_w2_a": torch.ones(3, 2),
        f"{prefix}.lokr_w2_b": torch.ones(2, 4),
        f"{prefix}.alpha": torch.tensor(1.0),
    }
    row = _compute_layers(state, "LoKr", {"ss_network_dim": "2"})[0]
    expected = torch.kron(torch.eye(2), torch.ones(3, 2) @ torch.ones(2, 4)) / 2
    assert math.isclose(row["fro_norm"] ** 2, expected.square().sum().item(), rel_tol=1e-5)

    w1_decomp = {
        f"{prefix}.lokr_w1_a": torch.ones(2, 1),
        f"{prefix}.lokr_w1_b": torch.ones(1, 2),
        f"{prefix}.lokr_w2": torch.ones(2, 3),
    }
    row2 = _compute_layers(w1_decomp, "LoKr", {})[0]
    expected2 = torch.kron(torch.ones(2, 1) @ torch.ones(1, 2), torch.ones(2, 3))
    assert math.isclose(row2["fro_norm"] ** 2, expected2.square().sum().item(), rel_tol=1e-5)


def test_export_metadata_drops_paths_and_private_fields():
    safe = export_safe_metadata({
        "ss_network_dim": "16", "ss_network_spec": "lora", "ss_model_family": "anima",
        "ss_dataset_dir": "/secret", "ss_tag_frequency": "private", "modelspec.architecture": "z_image",
    })
    assert safe == {"ss_network_dim": "16", "ss_network_spec": "lora", "ss_model_family": "anima",
                    "modelspec.architecture": "z_image"}


def test_list_task_identity_and_training_service_allowlist(tmp_path, monkeypatch):
    root = _patch_weight_analysis_root(tmp_path, monkeypatch)
    output = _training_output(root)
    path = output / "task.safetensors"
    save_file({"lora_unet_blocks_0_mlp_layer1.lora_down.weight": torch.ones(1, 2),
               "lora_unet_blocks_0_mlp_layer1.lora_up.weight": torch.ones(2, 1)}, str(path))

    class Service:
        def list_history_tasks(self, **kwargs):
            return [{"id": "task-a", "job": "training", "output_dir": str(output)}]

        def get_history_task_summary(self, task_id):
            return {"task": {"id": task_id, "job": "training", "output_dir": str(output)}}

    service = Service()
    listing = weight_analysis_service.list_analysis_weights(training_service=service)
    assert listing["weights"][0]["task_id"] == "task-a"
    assert weight_analysis_service.inspect_weight(str(path), training_service=service)["ok"]
    with pytest.raises(ValueError):
        weight_analysis_service.inspect_weight("../task.safetensors", training_service=service)

    async def route_check():
        request = SimpleNamespace(
            app={"training_service": service}, query={}, json=lambda: asyncio.sleep(0, result={"path": str(path), "task_id": "task-a"})
        )
        response = await handle_analysis_inspect(request)
        assert response.status == 200

    asyncio.run(route_check())


def test_cache_invalidation_by_mtime(tmp_path, monkeypatch):
    _patch_weight_analysis_root(tmp_path, monkeypatch)
    path = _training_output(weight_analysis_service.ROOT) / "cache.safetensors"
    save_file({"x": torch.ones(1)}, str(path))
    first = inspect_cached(path)
    time.sleep(0.002)
    save_file({"x": torch.zeros(2)}, str(path))
    second = inspect_cached(path)
    assert first["file"]["mtime"] != second["file"]["mtime"]


def test_inspect_route_moves_work_off_event_loop(monkeypatch):
    import web.routes.analysis as route

    original = route.inspect_weight

    def slow_inspect(*args, **kwargs):
        time.sleep(0.05)
        return {"ok": True}

    monkeypatch.setattr(route, "inspect_weight", slow_inspect)

    async def run():
        request = SimpleNamespace(app={}, query={}, json=lambda: asyncio.sleep(0, result={"path": "unused"}))
        handler = asyncio.create_task(handle_analysis_inspect(request))
        await asyncio.sleep(0.005)
        assert not handler.done()
        assert await handler

    asyncio.run(run())
    monkeypatch.setattr(route, "inspect_weight", original)
