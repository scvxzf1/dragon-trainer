from __future__ import annotations

import asyncio
import json
import math
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from aiohttp import web
from safetensors.torch import save, save_file

from tests.test_weight_analysis_service import _patch_weight_analysis_root, _training_output
from web.routes import analysis
from web.services import weight_analysis_service as service
from web.services.weight_analysis import compare


PREFIX = "lora_unet_blocks_0_mlp_layer1"


def _lora(name=PREFIX, value=1.0, *, width=3, alpha=1.0):
    return {
        f"{name}.lora_down.weight": torch.ones(1, width),
        f"{name}.lora_up.weight": torch.full((2, 1), float(value)),
        f"{name}.alpha": torch.tensor(alpha),
    }


def _upload(state, **metadata):
    return {"bytes": save(state, metadata=metadata), "filename": "test.safetensors"}


@pytest.mark.parametrize("sign", [1, -1])
def test_identical_and_opposite_weights(sign):
    result = service.compare_weight_sources(_upload(_lora()), _upload(_lora(value=sign)))
    assert result["ok"] and result["schema_version"] == 2
    assert set(result) == {"ok", "schema_version", "primary", "comparison", "compatibility", "coverage",
                           "summary", "layers", "component_diff", "block_diff", "heatmap"}
    layer, = result["layers"]
    assert layer["match_status"] == "matched"
    assert layer["norm_delta"] == layer["energy_share_delta"] == 0
    assert layer["rms_a"] == pytest.approx(1.0)
    assert layer["cosine_similarity"] == pytest.approx(sign)
    assert layer["delta_distance"] == pytest.approx((1 - sign) * layer["fro_a"])
    assert layer["relative_distance"] == pytest.approx(1 - sign)
    summary = result["summary"]
    assert summary["flipped_layer_count"] == int(sign < 0)
    assert summary["global_cosine"] == summary["mean_cosine"] == layer["cosine_similarity"]
    assert summary["global_distance"] == pytest.approx(layer["delta_distance"])
    assert result["heatmap"]["cosine_matrix"] == [[layer["cosine_similarity"]]]
    assert result["heatmap"]["max_distance"] == layer["delta_distance"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("perturbation", [0.0, 1e-6])
def test_different_ranks_scaled_qr_distance(perturbation):
    generator = torch.Generator().manual_seed(42)
    up = torch.randn(19, 4, generator=generator, dtype=torch.float64)
    down = torch.randn(4, 23, generator=generator, dtype=torch.float64)
    up_b = torch.cat((up, up), dim=1)
    down_b = torch.cat((down, down), dim=0)
    up_b[0, 1] += perturbation

    def factors(left, right):
        return _upload({f"{PREFIX}.lora_up.weight": left, f"{PREFIX}.lora_down.weight": right,
                        f"{PREFIX}.alpha": torch.tensor(2.0)})

    result = service.compare_weight_sources(factors(up, down), factors(up_b, down_b))
    layer, = result["layers"]
    expected = torch.linalg.vector_norm((up_b @ down_b) / 4 - (up @ down) / 2).item()
    assert layer["delta_distance"] == pytest.approx(expected, abs=1e-13, rel=1e-8)
    assert layer["delta_distance"] < 1e-5
    assert layer["cosine_similarity"] == pytest.approx(1.0)


def test_partial_coverage_invalid_zero_and_heatmap():
    only_a = "lora_unet_blocks_1_mlp_layer1"
    only_b = "lora_unet_blocks_1_mlp_layer2"
    conflict = "lora_unet_blocks_2_mlp_layer2"
    zero = "lora_unet_blocks_3_mlp_layer1"
    invalid = "lora_unet_blocks_4_mlp_layer1"
    left = _lora(value=3) | _lora(only_a, 4) | _lora(conflict) | _lora(zero, alpha=0.0) | _lora(invalid)
    right = _lora(value=3) | _lora(only_b) | _lora(conflict, width=4) | _lora(zero, 0)
    right[f"{invalid}.lora_down.weight"] = torch.ones(1, 3)
    result = service.compare_weight_sources(_upload(left), _upload(right))
    rows = {row["name"]: row for row in result["layers"]}
    for name, status, missing in ((only_a, "only_a", "fro_b"), (only_b, "only_b", "fro_a")):
        assert rows[name]["match_status"] == status
        assert all(rows[name][key] is None for key in (missing, "norm_delta", "delta_distance", "cosine_similarity",
                                                       "relative_distance", "energy_share_delta"))
    for name in (conflict, invalid):
        assert rows[name]["match_status"] == "incompatible" and rows[name]["reason"]
        assert rows[name]["delta_distance"] is None
    assert rows[zero]["cosine_similarity"] is rows[zero]["relative_distance"] is None
    assert rows[zero]["match_status"] == "matched" and rows[zero]["delta_distance"] == 0
    assert result["coverage"]["matched"] == result["coverage"]["incompatible"] == 2
    assert result["summary"]["global_distance"] == pytest.approx(0.0)
    assert result["summary"]["global_cosine"] == pytest.approx(1.0)
    group = result["component_diff"][0]
    assert group["fro_a"] == group["fro_b"] == pytest.approx(math.sqrt(54))
    assert group["norm_delta"] == 0
    assert result["heatmap"]["status_matrix"] == [
        ["matched", "missing"], ["only_a", "only_b"], ["missing", "incompatible"],
        ["zero", "missing"], ["incompatible", "missing"],
    ]
    assert result["heatmap"]["distance_matrix"][1] == [None, None]


def test_same_cell_distinct_layers_and_weighted_cosine():
    alias = PREFIX.removeprefix("lora_unet_")
    left = _lora() | _lora(alias, 2)
    right = _lora(value=-3) | _lora(alias, 1)
    result = service.compare_weight_sources(_upload(left), _upload(right))
    assert result["coverage"]["matched"] == 2
    expected = -1 / math.sqrt(50)
    assert result["summary"]["global_cosine"] == pytest.approx(expected)
    assert result["summary"]["global_distance"] == pytest.approx(math.sqrt(102))
    assert result["summary"]["relative_distance"] == pytest.approx(math.sqrt(17 / 5))
    assert result["summary"]["mean_cosine"] == pytest.approx(0)
    assert result["heatmap"]["cosine_matrix"][0][0] == pytest.approx(expected)
    assert result["block_diff"][0]["delta_distance"] == pytest.approx(math.sqrt(102))
    assert result["block_diff"][0]["label"] == "0"
    assert result["block_diff"][0]["only_a"] == 0 and result["block_diff"][0]["only_b"] == 0
    assert result["component_diff"][0]["label"] == "mlp_layer1"


def test_normalized_prefix_and_one_zero_scale():
    left = _upload(_lora(alpha=0.0))
    right = _upload(_lora(PREFIX.removeprefix("lora_unet_")))
    result = service.compare_weight_sources(left, right)
    layer, = result["layers"]
    assert layer["match_status"] == "matched"
    assert layer["delta_distance"] == layer["fro_b"] == pytest.approx(math.sqrt(6))
    assert layer["cosine_similarity"] is layer["relative_distance"] is None
    assert result["summary"]["global_cosine"] is None
    assert result["heatmap"]["status_matrix"] == [["zero"]]


def test_tiled_loha_against_linear_lora_and_duplicate_prefix():
    loha = {
        f"{PREFIX}.hada_w1_a": torch.ones(2, 1), f"{PREFIX}.hada_w1_b": torch.ones(1, 513),
        f"{PREFIX}.hada_w2_a": torch.ones(2, 1), f"{PREFIX}.hada_w2_b": torch.ones(1, 513),
    }
    loha[f"{PREFIX}.hada_w2_b"][0, -1] += 1e-6
    linear = _lora(width=513)
    result = service.compare_weight_sources(_upload(linear), _upload(loha))
    expected = math.sqrt(2) * (loha[f"{PREFIX}.hada_w2_b"][0, -1].item() - 1)
    assert result["layers"][0]["delta_distance"] == pytest.approx(expected, abs=1e-14)
    mixed = service.compare_weight_sources(_upload(linear | loha), _upload(loha))
    assert mixed["coverage"]["matched"] == mixed["coverage"]["only_a"] == 1
    assert mixed["summary"]["global_distance"] == 0


def test_tiled_convolution_against_lokr():
    down = torch.arange(36, dtype=torch.float64).reshape(1, 4, 3, 3)
    up = torch.tensor([2.0, -3.0], dtype=torch.float64).reshape(2, 1, 1, 1)
    left = {f"{PREFIX}.lora_down.weight": down, f"{PREFIX}.lora_up.weight": up}
    outer = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    inner = torch.arange(36, dtype=torch.float64).reshape(2, 2, 3, 3)
    right = {f"{PREFIX}.lokr_w1": outer, f"{PREFIX}.lokr_w2": inner}
    result = service.compare_weight_sources(_upload(left), _upload(right))
    dense_a, dense_b = (up * down).flatten(), torch.cat((inner, -inner), dim=1).flatten()
    assert result["summary"]["global_distance"] == pytest.approx(torch.linalg.vector_norm(dense_a - dense_b).item())
    assert result["summary"]["global_cosine"] == pytest.approx(torch.cosine_similarity(dense_a, dense_b, dim=0).item())


@pytest.mark.parametrize("metadata", [{"ss_model_family": "moss_image"}, {"ss_network_spec": "dora"}])
def test_gate_skips_pairing_for_cross_family_or_unsupported(metadata, monkeypatch):
    monkeypatch.setattr(compare, "_aligned_layers", lambda *_: pytest.fail("gate must precede layer matching"))
    result = service.compare_weight_sources(_upload(_lora(), ss_model_family="anima"), _upload(_lora(), **metadata))
    assert result["compatibility"]["comparable"] is False
    assert result["compatibility"]["reason"]
    assert result["summary"]["global_distance"] is result["summary"]["global_cosine"] is None
    assert result["layers"] == result["component_diff"] == result["block_diff"] == []
    for key in ("blocks", "components", "norm_delta_matrix", "distance_matrix", "cosine_matrix", "status_matrix"):
        assert result["heatmap"][key] == []


def test_family_depth_and_base_version_flags():
    state = _lora("blocks_2_custom")
    first = _upload(state, ss_model_family="anima", ss_base_model_version="v1")
    second = _upload(state, ss_model_family="anima", ss_base_model_version="v2", ss_anima_num_blocks="40")
    flags = service.compare_weight_sources(first, second)["compatibility"]
    assert flags["same_family"] and not flags["same_architecture"] and flags["comparable"]
    assert flags["base_model_match"] == "mismatch"
    assert service.compare_weight_sources(first, first)["compatibility"]["base_model_match"] == "matched"
    unknown = _upload(state)
    flags = service.compare_weight_sources(first, unknown)["compatibility"]
    assert not flags["same_family"] and flags["base_model_match"] == "unknown" and flags["comparable"]
    assert service.compare_weight_sources(unknown, unknown)["compatibility"]["same_family"]


@pytest.fixture
def tasks(tmp_path, monkeypatch):
    root = _patch_weight_analysis_root(tmp_path, monkeypatch)
    output = _training_output(root)
    other = tmp_path / "external"
    other.mkdir()
    save_file(_lora(), output / "model.safetensors")
    save_file(_lora(value=-1), other / "model.safetensors")
    return {name: {"job": "training", "output_dir": str(path), "id": name}
            for name, path in (("first", output.parent), ("second", other))}


def test_task_relative_paths_and_bounds(tasks, tmp_path):
    def run(path):
        return service.compare_weights(path, "model.safetensors", task_a=tasks["first"], task_b=tasks["second"])

    assert run("model.safetensors")["summary"]["global_cosine"] == pytest.approx(-1)
    outside = tmp_path / "outside.safetensors"
    save_file(_lora(), outside)
    (service.ROOT / "output/runs/001-demo/link.safetensors").symlink_to(outside)
    for path in ("../outside.safetensors", "%2e%2e/model.safetensors", str(outside), "link.safetensors", "model.txt"):
        with pytest.raises(ValueError):
            run(path)
    with pytest.raises(FileNotFoundError):
        run("missing.safetensors")


def _request(tasks, **kwargs):
    training = SimpleNamespace(get_history_task_summary=lambda task_id: {"task": tasks.get(task_id)})
    return SimpleNamespace(app={"training_service": training}, query={}, **kwargs)


def test_compare_route_and_registration(tasks):
    app = web.Application()
    analysis.setup_analysis_routes(app)
    routes = {(route.method, route.resource.canonical) for route in app.router.routes()}
    assert {("POST", "/api/analysis/compare"), ("POST", "/api/analysis/compare-upload")} <= routes

    def post(body):
        return asyncio.run(analysis.handle_analysis_compare(_request(tasks, json=AsyncMock(return_value=body))))

    body = {"a": {"path": "model.safetensors", "task_id": "first"},
            "b": {"path": "model.safetensors", "task_id": "second"}}
    response = post(body)
    assert response.status == 200
    assert json.loads(response.text)["summary"]["flipped_layer_count"] == 1
    assert post({"a": body["a"]}).status == 400
    assert post({**body, "mode": "invalid"}).status == 400
    body["b"]["path"] = "missing.safetensors"
    assert post(body).status == 404
    body["b"]["path"] = "../model.safetensors"
    assert post(body).status == 400


def _multipart(tasks, **fields):
    parts = []
    for name, value in fields.items():
        if isinstance(value, bytes):
            chunks = [value[:20], value[20:], b""]
            parts.append(SimpleNamespace(name=name, filename="upload.safetensors", read_chunk=AsyncMock(side_effect=chunks)))
        else:
            parts.append(SimpleNamespace(name=name, read_chunk=AsyncMock(side_effect=[value.encode(), b""])))
    reader = SimpleNamespace(next=AsyncMock(side_effect=[*parts, None]))
    request = _request(tasks, multipart=AsyncMock(return_value=reader))
    return asyncio.run(analysis.handle_analysis_compare_upload(request))


def test_mixed_upload_decoded_once_and_two_uploads(tasks, monkeypatch):
    decode = Mock(wraps=service._load_safetensors_tensors_bytes)
    monkeypatch.setattr(service, "_load_safetensors_tensors_bytes", decode)
    data = save(_lora())
    response = _multipart(tasks, file_a=data, task_id_b="second", path_b="model.safetensors", mode="basic")
    assert response.status == 200
    result = json.loads(response.text)
    assert result["primary"]["file"]["source"] == "upload"
    assert result["summary"]["global_cosine"] == pytest.approx(-1)
    decode.assert_called_once_with(data)
    assert _multipart(tasks, file_a=data, file_b=data).status == 200
    assert decode.call_count == 3
    assert _multipart(tasks, file_b=data, task_id_a="first", path_a="absent.safetensors").status == 404
    assert _multipart(tasks, file_a=data, file_b=b"").status == 400
    assert _multipart(tasks, file_a=data, file_b=data, path_b="model.safetensors").status == 400
    assert _multipart(tasks, file_a=data, file_b=data, mode="x" * 16385).status == 400
    monkeypatch.setattr(analysis, "MAX_UPLOAD_WEIGHT_BYTES", 2 * len(data) - 1)
    assert _multipart(tasks, file_a=data, file_b=data).status == 400
    assert decode.call_count == 3
