from __future__ import annotations

import asyncio
import json
import math
import re
import shlex
import tomllib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from safetensors.torch import save, save_file

from library.inference import selective_lora as selective
from tests.test_weight_analysis_service import _patch_weight_analysis_root, _training_output
from web.routes import analysis
from web.services import preview_service, weight_analysis_service as service


PREFIX = "lora_unet_blocks_13_mlp_layer1"


def _pair(name=PREFIX):
    return {f"{name}.lora_up.weight": torch.diag(torch.tensor([3.0, 1.0])),
            f"{name}.lora_down.weight": torch.eye(2), f"{name}.alpha": torch.tensor(1.0)}


def test_spectrum_and_mode_cache(tmp_path, monkeypatch):
    path = _training_output(_patch_weight_analysis_root(tmp_path, monkeypatch)) / "model.safetensors"
    save_file(_pair(), path)
    with monkeypatch.context() as guard:
        for operation in ("qr", "svdvals", "svd"):
            guard.setattr(torch.linalg, operation, lambda *_args, **_kwargs: pytest.fail("unexpected factorization"))
        result = service.compare_weights(str(path), str(path))
        assert result["primary"]["summary"]["spectral_summary"] is None
        assert "spectral" not in result["primary"]["layers"][0]
    result = service.compare_weights(str(path), str(path), mode="spectral")
    layer = result["primary"]["layers"][0]
    spectrum = layer["spectral"]
    assert spectrum == result["layers"][0]["spectral_b"]
    assert spectrum["singular_values_top8"] == pytest.approx([1.5, 0.5])
    effective = math.exp(-0.75 * math.log(0.75) - 0.25 * math.log(0.25))
    assert spectrum["effective_rank"] == pytest.approx(effective)
    assert spectrum["rank_utilization"] == pytest.approx(effective / 2)
    assert spectrum["stable_rank"] == pytest.approx(10 / 9)
    assert spectrum["top1_energy_ratio"] == pytest.approx(0.9)
    assert (spectrum["rank_90"], spectrum["rank_95"]) == (1, 2)
    assert result["comparison"]["summary"]["spectral_summary"] == pytest.approx({
        "layer_count": 1, "mean_stable_rank": 10 / 9, "mean_effective_rank": effective,
        "mean_rank_utilization": effective / 2, "median_rank_90": 1, "mean_top1_energy_ratio": 0.9,
    })
    assert service.inspect_weight(str(path))["summary"]["spectral_summary"] is None


def test_only_small_cpu_core_and_valid_linear_layers(monkeypatch):
    generator = torch.Generator().manual_seed(71)
    up = torch.randn(25, 10, generator=generator)
    down = torch.randn(10, 33, generator=generator)
    reference = torch.linalg.svdvals(up.double() @ down.double())
    original = torch.linalg.svdvals
    calls = []

    def checked(core):
        calls.append((core.device.type, tuple(core.shape)))
        return original(core)

    monkeypatch.setattr(torch.linalg, "svdvals", checked)
    data = save({"linear.lora_up.weight": up, "linear.lora_down.weight": down,
                 **_pair("zero"), "zero.alpha": torch.tensor(0.), "missing.lora_up.weight": up.clone(),
                 "conv.lora_up.weight": torch.ones(1, 1, 1, 1), "conv.lora_down.weight": torch.ones(1, 1, 1, 1)})
    result = service.inspect_weight_bytes(data, mode="spectral")
    assert calls == [("cpu", (10, 10))]
    rows = {row["name"]: row for row in result["layers"]}
    assert rows["linear"]["spectral"]["singular_values_top8"] == pytest.approx(reference[:8].tolist())
    assert not rows["missing"].get("spectral") and not rows["conv"].get("spectral")
    assert all(not value for key, value in rows["zero"]["spectral"].items() if key != "singular_values_top8")
    assert result["summary"]["spectral_summary"]["layer_count"] == 2
    json.dumps(result, allow_nan=False)


def test_partial_adapter_diagnostics(monkeypatch):
    monkeypatch.setattr(service, "_load_safetensors_tensors_bytes", lambda *_: pytest.fail("eager decode"))
    payload = service.inspect_weight_bytes(save({**_pair(), f"{PREFIX}.dora_scale": torch.tensor([1., 3.])}))
    assert payload["analysis_level"] == "partial" and payload["unsupported"]["unsupported"]
    assert payload["layers"] == [] and payload["heatmap"] == service._empty_heatmap()
    details = payload["adapter_details"]["dora"]
    assert details["scale_stats"] == {"count": 2, "mean": 2., "std": 1., "min": 1., "max": 3.}
    top, = details["direction_norm_summary"]["top_layers"]
    assert top["block"] == 13 and top["scale_mean"] == 2
    assert top["direction_fro_norm"] == pytest.approx(math.sqrt(2.5))
    vera = service.inspect_weight_bytes(save({"first.vera_lambda_b": torch.tensor([-1., 3.]),
                                              "first.vera_lambda_d": torch.tensor([4.])}))
    assert vera["analysis_level"] == "partial" and vera["layers"] == []
    assert vera["adapter_details"]["vera"] == {
        "kind": "vera", "layer_count": 1, "lambda_b_count": 2, "lambda_d_count": 1,
        "lambda_b_mean_abs": 2., "lambda_d_mean_abs": 4.,
    }
    reft = service.inspect_weight_bytes(save({"reft_unet_blocks_3.learned_source.weight": torch.ones(2)}))
    assert reft["analysis_level"] == "metadata_only"
    assert reft["adapter_details"]["reft"] == {"kind": "reft", "tensor_count": 1}
    assert service.inspect_weight_bytes(save({}, metadata={"ss_network_spec": "vera"}))["analysis_level"] == "metadata_only"


@pytest.mark.parametrize("layout", ["shared", "independent", "stacked"])
def test_moe_expert_cosine_and_zero(layout):
    state = {"freq_router.weight": torch.ones(3), "content_router.bias": torch.zeros(3)}
    ups = torch.tensor([1., -1., 0.]).reshape(3, 1, 1)
    if layout == "stacked":
        state["layer.lora_up_weight"] = ups
        state["layer.lora_down_weight"] = torch.ones(3, 1, 4)
    else:
        for index in range(3):
            state[f"layer.lora_ups.{index}.weight"] = ups[index].clone()
            if layout == "independent":
                state[f"layer.lora_downs.{index}.weight"] = torch.ones(1, 4)
        if layout == "shared":
            state["layer.lora_down.weight"] = torch.ones(1, 4)
    result = service.inspect_weight_bytes(save(state))
    assert result["analysis_level"] == "partial" and result["layers"] == []
    details = result["adapter_details"]["moe"]
    assert details["layer_count"] == 1 and details["expert_count"] == 3
    assert details["mean_expert_cosine"] == pytest.approx(-1)
    assert details["router_summary"]["key_count"] == 2
    assert [row["fro_norm"] for row in details["experts"]] == [2., 2., 0.]
    json.dumps(result, allow_nan=False)


def test_moe_discovery_does_not_change_preview(tmp_path, monkeypatch):
    directory = _training_output(_patch_weight_analysis_root(tmp_path, monkeypatch))
    task = {"job": "training", "output_dir": str(directory)}
    save_file(_pair(), directory / "base.safetensors")
    path = directory / "base_moe.safetensors"
    save_file({"layer.lora_down.weight": torch.ones(1, 2), "layer.lora_ups.0.weight": torch.zeros(3, 1)}, path)
    assert preview_service.list_training_weights(task)["count"] == 1
    assert service.list_analysis_weights(task=task)["count"] == 2
    details = service.inspect_weight(str(path))["adapter_details"]["moe"]
    assert details["mean_expert_cosine"] is None
    assert details["experts"][0]["fro_norm"] == 0


def test_extended_blocks_keep_presets_and_order():
    assert selective.blocks_for_anima_depth() == selective.ANIMA_MAIN_BLOCKS
    assert selective.blocks_for_anima_depth(40)[-1] == "block_39"
    assert "block_28" not in selective.normalize_anima_selective_block_strengths(None)
    assert selective.normalize_anima_selective_blocks("block_39,block_28,block_40") == ["block_28", "block_39"]
    assert selective.enabled_blocks_from_anima_selective_strengths("block_39=1,block_28=0.5") == ["block_28", "block_39"]
    key = "lora_unet_blocks_39_mlp_layer1.lora_up.weight"
    state = {key: torch.ones(1)}
    assert not selective.apply_anima_selective_lora(state, None)
    assert selective.apply_anima_selective_lora(state, ["block_39"])[key].item() == 1
    assert selective.apply_anima_selective_lora(state, None, block_strengths="block_39=0.5")[key].item() == 0.5


@pytest.mark.parametrize("family,container", [("anima", "blocks"), ("krea2_raw", "blocks"), ("moss_image", "layers"),
                                             ("z_image", "layers"), ("qwen_image_2_1", "transformer_blocks")])
def test_draft_patterns(family, container):
    draft = service.generate_analysis_draft(model_family=family, selected_blocks=[13, 1, 1], target_dim=8, target_lr=2e-4)
    assert draft["selective_lora"]["supported"] == (family == "anima")
    toml = tomllib.loads(draft["training_override"]["toml_snippet"])
    for key, value in (("network_reg_dims", 8), ("network_reg_lrs", 2e-4)):
        rules = dict(pair.split("=") for pair in toml[key].split(","))
        assert len(rules) == 2
        assert all(float(setting) == value for setting in rules.values())
        assert any(re.fullmatch(pattern, f"{container}.1.mlp.proj") for pattern in rules)
        assert not any(re.fullmatch(pattern, f"{container}.10.mlp.proj") for pattern in rules)


@pytest.mark.parametrize("bad", [{"selected_blocks": [True]}, {"selected_blocks": [-1]}, {"selected_blocks": [40]},
                                 {"selected_blocks": [3.0]}, {"strength": float("nan")}, {"strength": 2.1},
                                 {"target_dim": 0}, {"target_lr": -1}, {"num_blocks": 1}])
def test_invalid_drafts(bad):
    with pytest.raises(ValueError):
        service.generate_analysis_draft({"model_family": "anima", "selected_blocks": [1], **bad})


def _post(handler, body):
    request = SimpleNamespace(app={}, query={}, json=AsyncMock(return_value=body))
    return asyncio.run(handler(request))


def test_draft_route():
    app = analysis.web.Application()
    analysis.setup_analysis_routes(app)
    assert any(route.resource.canonical == "/api/analysis/draft" for route in app.router.routes())
    response = _post(analysis.handle_analysis_draft, {"model_family": "anima", "num_blocks": 40,
                                                     "selected_blocks": [39, 13], "strength": 0.5})
    assert response.status == 200
    payload = json.loads(response.text)["selective_lora"]
    assert payload["blocks"] == ["block_13", "block_39"] and "strength²" in payload["scaling_note"]
    assert payload["cli_snippet"] == ("--anima_selective_lora --anima_selective_preset custom "
                                      "--anima_selective_blocks block_13 block_39 --anima_selective_strength 0.5")
    assert _post(analysis.handle_analysis_draft, {}).status == 400


@pytest.mark.parametrize("strength", [0.0, 0.5])
def test_explicit_cli_applies_only_selected_block(strength):
    from inference import parse_args
    from library.inference.models import _apply_selective_lora_controls

    draft = service.generate_analysis_draft(model_family="anima", selected_blocks=[39], strength=strength)
    options = shlex.split(draft["selective_lora"]["explicit_cli_snippet"])
    args = parse_args(["--text_encoder", "unused", "--prompt", "test", "--save_path", "unused", *options])
    key = "lora_unet_blocks_39_mlp_layer1.lora_up.weight"
    state = {key: torch.ones(1), f"{PREFIX}.lora_up.weight": torch.ones(1)}
    result = _apply_selective_lora_controls(args, state, path="sample.safetensors")
    assert result == ({key: torch.tensor([strength])} if strength else {})


def _upload(handler, **fields):
    parts = [SimpleNamespace(name=name, filename="sample.safetensors", read_chunk=AsyncMock(side_effect=[data, b""]))
             for name, data in fields.items()]
    reader = SimpleNamespace(next=AsyncMock(side_effect=[*parts, None]))
    return asyncio.run(handler(SimpleNamespace(app={}, query={}, multipart=AsyncMock(return_value=reader))))


def test_spectral_routes(tmp_path, monkeypatch):
    path = _training_output(_patch_weight_analysis_root(tmp_path, monkeypatch)) / "weight.safetensors"
    data = save(_pair())
    path.write_bytes(data)
    source = {"path": str(path)}
    for response in (
        _post(analysis.handle_analysis_inspect, {**source, "mode": "spectral"}),
        _post(analysis.handle_analysis_compare, {"a": source, "b": source, "mode": "spectral"}),
        _upload(analysis.handle_analysis_inspect_upload, file=data, mode=b"spectral"),
        _upload(analysis.handle_analysis_compare_upload, mode=b"spectral", file_a=data, file_b=data),
    ):
        assert response.status == 200
        payload = json.loads(response.text)
        assert payload.get("primary", payload)["summary"]["spectral_summary"]["layer_count"] == 1
    assert _upload(analysis.handle_analysis_inspect_upload, mode=b"bogus", file=data).status == 400
    assert _post(analysis.handle_analysis_inspect, {**source, "mode": []}).status == 400
