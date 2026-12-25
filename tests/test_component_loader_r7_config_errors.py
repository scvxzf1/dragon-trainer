"""Verify HF config.json parsing distinguishes missing files from corrupt/unreadable ones."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from library.models.component_loader_utils import (
    is_prequantized_hf_dir,
    read_hf_config,
    read_hf_quantization_config,
)


def test_missing_config_returns_none_without_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="library.models.component_loader_utils"):
        assert read_hf_config(tmp_path) is None
        assert read_hf_quantization_config(tmp_path, strict=True) is None
        assert is_prequantized_hf_dir(tmp_path, strict=True) is False
    assert not caplog.records


def test_valid_config_reads_quantization_metadata(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        '{"quantization_config": {"quant_method": "bitsandbytes"}}',
        encoding="utf-8",
    )
    assert read_hf_config(tmp_path) == {"quantization_config": {"quant_method": "bitsandbytes"}}
    assert is_prequantized_hf_dir(tmp_path) is True


def test_corrupt_json_warns_and_raises_when_strict(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "config.json").write_text("{broken", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="library.models.component_loader_utils"):
        assert read_hf_config(tmp_path) is None
    assert any("Failed to parse HF config" in rec.message for rec in caplog.records)
    with pytest.raises(ValueError, match="Corrupt HF config"):
        is_prequantized_hf_dir(tmp_path, strict=True)


def test_non_object_json_warns_and_raises_when_strict(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "config.json").write_text("[1, 2, 3]", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="library.models.component_loader_utils"):
        assert read_hf_config(tmp_path) is None
    assert any("must be a JSON object" in rec.message for rec in caplog.records)
    with pytest.raises(ValueError, match="expected JSON object"):
        read_hf_quantization_config(tmp_path, strict=True)


def test_os_error_warns_and_raises_when_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")

    def _deny(self, *_a, **_kw):
        if self == config:
            raise PermissionError("permission denied")
        raise AssertionError(f"unexpected read: {self}")

    monkeypatch.setattr(Path, "read_text", _deny)
    with caplog.at_level(logging.WARNING, logger="library.models.component_loader_utils"):
        assert read_hf_config(tmp_path) is None
    assert any("Failed to read HF config" in rec.message for rec in caplog.records)
    with pytest.raises(ValueError, match="Unreadable HF config"):
        read_hf_config(tmp_path, strict=True)
