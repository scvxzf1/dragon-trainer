from __future__ import annotations

from collections import deque
import io
from pathlib import Path

import pytest
import torch

from web.services import path_safety, preview_service, settings_service, weight_analysis_service
from web.services import continue_lora_service, image_test_service, model_config_service
from web.services.base_quantize_service import BaseQuantizeService
from web.services.model_block_inventory import inspect_model_blocks
from web.services.preview import images as preview_images
from web.services.preview import weights as preview_weights
from web.services.weight_analysis import adapters as weight_adapters
from web.services.weight_analysis import paths as weight_paths


def test_model_block_inventory_loads_pt_keys_and_reports_source(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    torch.save({"layers.0.weight": torch.ones(1), "layers.1.weight": torch.ones(1)}, checkpoint)

    result = inspect_model_blocks("z_image", str(checkpoint))

    assert result["block_count"] == 2
    assert result["source"] == "state_dict_keys"


def test_continue_lora_pt_reports_missing_metadata(tmp_path: Path) -> None:
    checkpoint = tmp_path / "adapter.ckpt"
    torch.save({"layer.lora_down.weight": torch.ones(1, 2), "layer.lora_up.weight": torch.ones(2, 1)}, checkpoint)

    result = continue_lora_service.inspect_continue_lora_weight(
        str(checkpoint), root=tmp_path, allowed_dirs=[tmp_path],
        cfg={"network_module": "networks.lora_anima.lora"},
    )

    assert result["kind"] == "LoRA"
    assert result["metadata_source"] == "unavailable"
    assert result["metadata_available"] is False


def test_analysis_pt_upload_is_loaded_with_unavailable_metadata() -> None:
    stream = io.BytesIO()
    torch.save({"linear.lora_down.weight": torch.ones(1, 2), "linear.lora_up.weight": torch.ones(2, 1)}, stream)

    result = weight_analysis_service.inspect_weight_bytes(stream.getvalue(), filename="adapter.pt")

    assert result["metadata_source"] == "unavailable"
    assert result["analysis_level"] == "full"
    assert result["layers"]


def test_safetensors_metadata_error_includes_path(tmp_path: Path) -> None:
    broken = tmp_path / "broken.safetensors"
    broken.write_bytes(b"broken")

    with pytest.raises(ValueError, match=str(broken)):
        path_safety.read_safetensors_metadata(broken)


def test_preview_weight_metadata_error_is_visible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weight = tmp_path / "broken.safetensors"
    weight.write_bytes(b"broken")
    monkeypatch.setattr(preview_service, "_read_safetensors_metadata", lambda _path: (_ for _ in ()).throw(ValueError("bad header")))
    monkeypatch.setattr(preview_service, "_display_path", lambda path: str(path))
    monkeypatch.setattr(preview_service, "_int_or_none", lambda value: None)
    monkeypatch.setattr(preview_service, "_float_or_none", lambda value: None)

    result = preview_weights._weight_meta(weight)

    assert result["metadata_source"] == "error"
    assert "bad header" in result["metadata_error"]


def test_prompt_file_error_is_returned_as_image_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "missing.txt"
    monkeypatch.setattr(preview_images, "call", lambda name, *args, **kwargs: missing if name == "_resolve_display_path" else None)

    entries = preview_images._load_sample_prompt_entries({"sample_prompts": str(missing)})
    assert "不存在" in entries[0]["metadata_error"]


def test_analysis_history_failure_is_marked_degraded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(weight_paths, "_root", lambda: tmp_path)
    monkeypatch.setattr(preview_service, "get_preview_settings", lambda: {})
    monkeypatch.setattr(preview_service, "list_training_weights", lambda *args, **kwargs: {"weights": [], "directory_exists": False, "total": 0})
    monkeypatch.setattr(settings_service, "resolve_output_root", lambda: tmp_path / "output")

    class TrainingService:
        current_output_dir = ""

        @staticmethod
        def list_history_tasks(**_kwargs):
            raise OSError("history unavailable")

    payload = weight_paths.list_analysis_weights(training_service=TrainingService())

    assert payload["ok"] is False
    assert payload["degraded"] is True
    assert any("history unavailable" in error for error in payload["errors"])


def test_dora_invalid_layer_count_and_reason() -> None:
    details = weight_adapters._dora({"layer.dora_scale": torch.ones(1)}, {})

    assert details["failed_layer_count"] == 1
    assert details["failure_level"] == "warning"
    assert details["failure_reasons"][0]["layer"] == "layer"


def test_gpu_selection_rejects_index_when_probe_returns_empty() -> None:
    with pytest.raises(ValueError, match="未检测到 GPU"):
        image_test_service._normalize_image_test_gpu_selection("0", available_gpus=[])


def test_model_settings_toml_error_is_not_downgraded(tmp_path: Path) -> None:
    base = tmp_path / "base.toml"
    base.write_text("[broken", encoding="utf-8")

    with pytest.raises(model_config_service.ModelConfigFileError, match="基础配置 TOML 已损坏"):
        model_config_service._load_base_settings(base)


def test_quantize_plan_missing_report_fails_loud(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    service = object.__new__(BaseQuantizeService)
    service._stop_requested = False
    service.status = "running"
    service.error = None
    service.action = "plan"
    service._report_path = None
    service.plan_report = None
    service.result = None
    service.verify_result = None
    service.logs = deque()
    service.started_at = 1.0
    service.finished_at = None
    service.running = True
    service.process = None
    service._gpu_lease_id = None
    service._job_dir = None
    service._history_action = "plan"
    service.format = "test"
    service.family = "test"
    service.last_request = {}
    async def consume() -> int:
        return 0
    async def release() -> None:
        return None
    service._consume_process = consume
    service._release_gpu_lease = release
    service._persist_history = lambda: None
    monkeypatch.setattr(BaseQuantizeService, "_read_json", staticmethod(lambda _path: None))

    asyncio.run(service._monitor("plan", [], {}, False))

    assert service.status == "failed"
    assert "缺少有效 plan_report JSON" in service.error
