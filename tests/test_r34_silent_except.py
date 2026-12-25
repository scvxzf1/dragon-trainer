from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from library.runtime import block_swap_auto, block_swap_profiler, peak_probe
from library.training import loop_reporting, progress
from web.services import image_size
from web.services.config import cache_audit
from web.services.tagging import download_jobs


def _raises(error):
    def raise_error(*_args, **_kwargs):
        raise error

    return raise_error


def test_block_swap_cuda_free_probe_keeps_normal_and_runtime_fallback(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (1234, 5678))
    assert block_swap_auto.cuda_free_bytes("cuda:0") == 1234

    monkeypatch.setattr(torch.cuda, "mem_get_info", _raises(RuntimeError("CUDA probe failed")))
    assert block_swap_auto.cuda_free_bytes("cuda:0") is None


@pytest.mark.parametrize(
    "probe, fallback",
    [
        (block_swap_auto.cuda_free_bytes, None),
        (block_swap_auto.measure_link_bytes_per_s, None),
        (peak_probe._cuda_memory_snapshot, {}),
        (loop_reporting._cuda_memory_logs, {}),
    ],
)
def test_cuda_probes_degrade_on_unavailability_but_propagate_oom(monkeypatch, probe, fallback):
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", _raises(RuntimeError("CUDA unavailable")))
    assert probe(device) == fallback

    fail = _raises(torch.cuda.OutOfMemoryError("allocation failed"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", fail)
    monkeypatch.setattr(torch.cuda, "memory_allocated", fail)
    monkeypatch.setattr(torch, "empty", fail)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="allocation failed"):
        probe(device)


def test_peak_probe_keeps_normal_snapshot_and_expected_fallback(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _idx: (2 * 1024**3, 8 * 1024**3))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _idx: 1024)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _idx: 2048)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _idx: 4096)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _idx: 8192)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx: "test-cuda")
    snapshot = peak_probe._cuda_memory_snapshot("cuda:2")
    assert snapshot["cuda_device"] == 2
    assert snapshot["cuda_name"] == "test-cuda"
    assert snapshot["cuda_allocated_gb"] == 1024 / 1024**3

    assert peak_probe._cuda_memory_snapshot("bad") == {}

    monkeypatch.setattr(torch.cuda, "memory_allocated", _raises(RuntimeError("memory API failed")))
    assert peak_probe._cuda_memory_snapshot("cuda:2") == {}


def test_block_swap_profiler_writes_and_logs_serialization_failure(tmp_path, caplog) -> None:
    path = tmp_path / "profile.jsonl"
    profiler = block_swap_profiler.BlockSwapProfiler(str(path))
    profiler.write({"kind": "transfer", "bytes": 4})
    assert path.read_text(encoding="utf-8").count("\n") == 1

    with caplog.at_level(logging.DEBUG, logger=block_swap_profiler.logger.name):
        profiler.write_many([{"bad": object()}, {"kind": "wait"}])
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [event["kind"] for event in events] == ["transfer", "wait"]
    assert "profiler write failed" in caplog.text


def test_loop_reporting_cuda_probe_accepts_missing_device() -> None:
    assert loop_reporting._cuda_memory_logs(None) == {}


def test_loop_reporting_cuda_memory_probe_falls_back_for_runtime_error(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_allocated", _raises(RuntimeError("memory API failed")))
    assert loop_reporting._cuda_memory_logs("cuda:0") == {}


def test_progress_pid_probe_handles_os_error_and_normal_pid(monkeypatch) -> None:
    assert progress._pid_alive(os.getpid()) is True
    monkeypatch.setattr(progress.os, "kill", _raises(OSError("permission probe failed")))
    assert progress._pid_alive(123) is None

    monkeypatch.setattr(progress.os, "kill", _raises(RuntimeError("programming error")))
    with pytest.raises(RuntimeError, match="programming error"):
        progress._pid_alive(123)


def test_image_size_narrows_pillow_fallback_and_propagates_unexpected_error(monkeypatch) -> None:
    monkeypatch.setattr(image_size.Image, "open", _raises(OSError("broken image")))
    assert image_size._pil_image_size(Path("broken.png")) == (None, None)

    monkeypatch.setattr(image_size.Image, "open", _raises(RuntimeError("unexpected image bug")))
    with pytest.raises(RuntimeError, match="unexpected image bug"):
        image_size._pil_image_size(Path("broken.png"))


def test_download_error_body_keeps_expected_fallback_and_normal_text() -> None:
    class Response:
        async def read(self, _size):
            return b"  upstream failed  "

    assert asyncio.run(download_jobs._read_response_error(Response())) == "upstream failed"

    class OSErrorResponse:
        async def read(self, _size):
            raise OSError("connection closed")

    assert asyncio.run(download_jobs._read_response_error(OSErrorResponse())) == ""

    class BuggyResponse:
        async def read(self, _size):
            raise RuntimeError("response programming error")

    with pytest.raises(RuntimeError, match="response programming error"):
        asyncio.run(download_jobs._read_response_error(BuggyResponse()))


def test_bad_image_does_not_abort_row_or_hide_missing_caches(tmp_path, monkeypatch) -> None:
    broken, good = tmp_path / "broken.png", tmp_path / "good.png"
    broken.write_bytes(b"broken")
    Image.new("RGB", (32, 64)).save(good)
    monkeypatch.setattr(cache_audit, "_latent_strategy", lambda *args, **kwargs: None)
    results = cache_audit.audit_dataset_row_caches(
        {"use_vae_cache": True},
        {"image_dir": str(tmp_path), "cond_cache_dir": str(tmp_path / "cond"), "mask_mode": "none"},
        [broken, good],
        resolve_path=Path,
    )
    name = "good_0032x0064_anima.npz"
    assert [(row["invalid"], row["missing"]) for row in results] == [
        ([str(broken)], [str(tmp_path / name)]),
        ([str(broken)], [str(tmp_path / "cond" / name)]),
    ]


def test_cache_audit_keeps_valid_latent_and_exposes_unexpected_size_error(
    tmp_path: Path, monkeypatch
) -> None:
    image = tmp_path / "sample.png"
    image.write_bytes(b"placeholder")
    cache_path = tmp_path / "cache" / "sample_0600x0800_anima.npz"
    cache_path.parent.mkdir()
    cache_path.write_bytes(b"cache")
    strategy = SimpleNamespace(is_disk_cached_latents_expected=lambda *_args: True)
    kwargs = {
        "image_dir": tmp_path,
        "cache_dir": tmp_path / "cache",
        "suffix": "_anima.npz",
        "strategy": strategy,
        "flip_aug": False,
        "embedded_alpha": False,
        "bucket_reso": (512, 768),
        "image_size": (600, 800),
    }
    assert cache_audit._validate_latent(image, **kwargs) == ("valid", str(cache_path))

    monkeypatch.setattr(
        cache_audit,
        "_image_size",
        _raises(RuntimeError("unexpected image-size bug")),
    )
    kwargs.pop("image_size")
    with pytest.raises(RuntimeError, match="unexpected image-size bug"):
        cache_audit._validate_latent(image, **kwargs)
