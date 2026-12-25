import logging

import pytest
from safetensors import SafetensorError

from library.models.moss_image.cache_policy import is_comfy_w4a8
from tests.nf4_preflight_test_support import write_ordinary_checkpoint


def test_missing_or_unrelated_file_is_ignored(tmp_path, caplog):
    assert is_comfy_w4a8(tmp_path / "missing.safetensors") is False
    other = tmp_path / "w4a8.bin"
    other.write_bytes(b"invalid")
    assert is_comfy_w4a8(other) is False
    assert not caplog.records


def test_valid_ordinary_checkpoint_is_quiet(tmp_path, caplog):
    path = tmp_path / "encoder.safetensors"
    write_ordinary_checkpoint(path)
    assert is_comfy_w4a8(path) is False
    assert not caplog.records


def test_corrupt_checkpoint_warns_for_web_preflight(tmp_path, caplog):
    path = tmp_path / "te.safetensors"
    path.write_bytes(b"single-te")
    assert is_comfy_w4a8(path) is False
    assert any(
        record.levelno == logging.WARNING
        and f"Invalid MOSS safetensors file: {path}" in record.getMessage()
        for record in caplog.records
    )


def test_corrupt_w4a8_checkpoint_raises_with_cause(tmp_path):
    path = tmp_path / "encoder-W4A8.safetensors"
    path.write_bytes(b"single-te")
    with pytest.raises(ValueError) as error:
        is_comfy_w4a8(path)
    assert str(error.value) == f"Invalid MOSS W4A8 safetensors file: {path}"
    assert isinstance(error.value.__cause__, SafetensorError)
