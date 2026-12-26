from __future__ import annotations

from pathlib import Path

import pytest
import safetensors.torch as safetensors_torch
import torch
from safetensors import safe_open

import library.io.cache as cache
from networks.lora_save import save_network_weights
from networks.methods.base import save_safetensors_with_hashes
from networks.methods.turbo_dmd import TurboDMDNetwork
from networks.plugins.glora.save import save_glora_weights
from networks.plugins.loha.save import save_loha_weights
from networks.plugins.lokr.save import save_lokr_weights
from networks.plugins.vera.save import save_vera_weights


def _state_dict() -> dict[str, torch.Tensor]:
    prefix = "lora_unet_blocks_0_mlp"
    return {
        f"{prefix}.lora_down.weight": torch.arange(8, dtype=torch.float32).reshape(2, 4),
        f"{prefix}.lora_up.weight": torch.arange(8, dtype=torch.float32).reshape(4, 2),
        f"{prefix}.alpha": torch.tensor(2.0),
    }


def _tmp_files(path: Path) -> list[Path]:
    return list(path.parent.glob(f".{path.name}.*.tmp"))


def _read_safetensors(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        state = {key: handle.get_tensor(key) for key in handle.keys()}
        metadata = dict(handle.metadata() or {})
    return state, metadata


def _save_lora(path: Path):
    return save_network_weights(
        _state_dict(),
        file=str(path),
        dtype=torch.float32,
        metadata={"marker": "r47"},
        save_variant="standard",
    )


def _save_base(path: Path):
    return save_safetensors_with_hashes(
        _state_dict(), str(path), metadata={"marker": "r47"}
    )


def _save_turbo(path: Path):
    network = object.__new__(TurboDMDNetwork)
    network.student_step_expert_K = 2
    return TurboDMDNetwork._save_student_step_expert(
        network, _state_dict(), str(path), torch.float32, {"marker": "r47"}
    )


def _save_loha(path: Path):
    return save_loha_weights(_state_dict(), str(path), torch.float32, {"marker": "r47"})


def _save_lokr(path: Path):
    return save_lokr_weights(_state_dict(), str(path), torch.float32, {"marker": "r47"})


def _save_vera(path: Path):
    return save_vera_weights(_state_dict(), str(path), torch.float32, {"marker": "r47"})


def _save_glora(path: Path):
    return save_glora_weights(_state_dict(), str(path), torch.float32, {"marker": "r47"})


SAFE_TENSOR_WRITERS = [
    pytest.param(_save_base, id="base"),
    pytest.param(_save_lora, id="lora"),
    pytest.param(_save_turbo, id="turbo_dmd"),
    pytest.param(_save_loha, id="loha"),
    pytest.param(_save_lokr, id="lokr"),
    pytest.param(_save_vera, id="vera"),
    pytest.param(_save_glora, id="glora"),
]

PT_WRITERS = [
    pytest.param(_save_base, id="base"),
    pytest.param(_save_lora, id="lora"),
    pytest.param(_save_loha, id="loha"),
    pytest.param(_save_lokr, id="lokr"),
    pytest.param(_save_vera, id="vera"),
    pytest.param(_save_glora, id="glora"),
]


def test_atomic_save_torch_roundtrip_relative_path_and_parent_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    target = Path("nested") / "weights.pt"
    payload = {"weight": torch.arange(6).reshape(2, 3)}

    cache.atomic_save_torch(payload, target)

    loaded = torch.load(target, map_location="cpu", weights_only=True)
    torch.testing.assert_close(loaded["weight"], payload["weight"])
    assert target.is_file()
    assert not _tmp_files(target.absolute())


def test_atomic_save_torch_resolves_target_before_save_fn_changes_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    relative_target = Path("cwd-shifted") / "weights.pt"

    def save_fn(payload, filename: str) -> None:
        monkeypatch.chdir(tmp_path.parent)
        assert Path(filename).is_absolute()
        torch.save(payload, filename)

    cache.atomic_save_torch({"value": torch.tensor(7)}, relative_target, save_fn=save_fn)

    target = tmp_path / relative_target
    assert torch.load(target, map_location="cpu", weights_only=True)["value"].item() == 7
    assert not _tmp_files(target)


@pytest.mark.parametrize(
    ("writer", "suffix", "expected"),
    [
        pytest.param(_save_base, ".safetensors", None, id="base-safe"),
        pytest.param(_save_base, ".pt", None, id="base-pt"),
        pytest.param(_save_lora, ".safetensors", None, id="lora-safe"),
        pytest.param(_save_lora, ".pt", None, id="lora-pt"),
        pytest.param(_save_turbo, ".safetensors", None, id="turbo-safe"),
        pytest.param(_save_loha, ".safetensors", True, id="loha-safe"),
        pytest.param(_save_loha, ".pt", True, id="loha-pt"),
        pytest.param(_save_lokr, ".safetensors", True, id="lokr-safe"),
        pytest.param(_save_lokr, ".pt", True, id="lokr-pt"),
        pytest.param(_save_vera, ".safetensors", True, id="vera-safe"),
        pytest.param(_save_vera, ".pt", True, id="vera-pt"),
        pytest.param(_save_glora, ".safetensors", True, id="glora-safe"),
        pytest.param(_save_glora, ".pt", True, id="glora-pt"),
    ],
)
def test_adapter_save_return_contract(tmp_path: Path, writer, suffix, expected) -> None:
    assert writer(tmp_path / f"return{suffix}") is expected


def test_atomic_save_torch_uses_save_fn_and_preserves_existing_file_on_write_error(
    tmp_path: Path,
) -> None:
    target = tmp_path / "weights.pt"
    target.write_bytes(b"old checkpoint")
    old_bytes = target.read_bytes()
    calls: list[str] = []

    def save_fn(payload, filename: str) -> None:
        calls.append(filename)
        torch.save(payload, filename)

    cache.atomic_save_torch({"value": torch.tensor(3)}, target, save_fn=save_fn)
    assert calls and calls[0].endswith(".tmp")
    assert torch.load(target, map_location="cpu", weights_only=True)["value"].item() == 3
    assert target.read_bytes() != old_bytes
    assert not _tmp_files(target)

    target.write_bytes(old_bytes)

    def fail_save(_payload, _filename: str) -> None:
        raise RuntimeError("simulated torch write failure")

    with pytest.raises(RuntimeError, match="simulated torch write failure"):
        cache.atomic_save_torch({"value": torch.tensor(4)}, target, save_fn=fail_save)
    assert target.read_bytes() == old_bytes
    assert not _tmp_files(target)


def test_atomic_save_torch_replace_error_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "weights.pt"
    target.write_bytes(b"old checkpoint")
    old_bytes = target.read_bytes()

    def fail_replace(_source, _destination) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(cache.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        cache.atomic_save_torch({"value": torch.tensor(5)}, target)
    assert target.read_bytes() == old_bytes
    assert not _tmp_files(target)


def test_atomic_save_torch_cleanup_failure_adds_note_to_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "weights.pt"
    original_unlink = Path.unlink

    def fail_unlink(path: Path, *args, **kwargs):
        if path.name.endswith(".tmp"):
            raise OSError("simulated cleanup failure")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_unlink)

    def fail_save(_payload, _filename: str) -> None:
        raise ValueError("original save failure")

    with pytest.raises(ValueError, match="original save failure") as exc_info:
        cache.atomic_save_torch({"value": torch.tensor(6)}, target, save_fn=fail_save)

    assert any("simulated cleanup failure" in note for note in exc_info.value.__notes__)
    for temp_path in _tmp_files(target):
        original_unlink(temp_path)


@pytest.mark.parametrize("writer", SAFE_TENSOR_WRITERS)
def test_adapter_safetensors_write_and_metadata_roundtrip(
    tmp_path: Path, writer
) -> None:
    target = tmp_path / "nested" / "adapter.safetensors"

    writer(target)

    saved, metadata = _read_safetensors(target)
    expected = _state_dict()
    assert metadata["marker"] == "r47"
    assert metadata["sshs_model_hash"]
    assert metadata["sshs_legacy_hash"]
    assert saved.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(saved[key], expected[key], rtol=0, atol=0)
    assert not _tmp_files(target)


@pytest.mark.parametrize("writer", PT_WRITERS)
def test_adapter_pt_write_roundtrip(tmp_path: Path, writer) -> None:
    target = tmp_path / "nested" / "adapter.pt"

    writer(target)

    saved = torch.load(target, map_location="cpu", weights_only=True)
    expected = _state_dict()
    assert saved.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(saved[key], expected[key], rtol=0, atol=0)
    assert not _tmp_files(target)


@pytest.mark.parametrize("writer", SAFE_TENSOR_WRITERS)
@pytest.mark.parametrize("failure_kind", ["write", "replace"])
def test_adapter_safetensors_failure_preserves_old_file_and_cleans_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    writer,
    failure_kind: str,
) -> None:
    target = tmp_path / "adapter.safetensors"
    target.write_bytes(b"previous complete checkpoint")
    old_bytes = target.read_bytes()

    if failure_kind == "write":
        def fail_save_file(_tensors, _filename: str, **_kwargs) -> None:
            raise OSError("simulated safetensors write failure")

        monkeypatch.setattr(safetensors_torch, "save_file", fail_save_file)
    else:
        def fail_replace(_source, _destination) -> None:
            raise OSError("simulated safetensors replace failure")

        monkeypatch.setattr(cache.os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated safetensors (write|replace) failure"):
        writer(target)
    assert target.read_bytes() == old_bytes
    assert not _tmp_files(target)


@pytest.mark.parametrize("writer", PT_WRITERS)
@pytest.mark.parametrize("failure_kind", ["write", "replace"])
def test_adapter_pt_failure_preserves_old_file_and_cleans_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    writer,
    failure_kind: str,
) -> None:
    target = tmp_path / "adapter.pt"
    target.write_bytes(b"previous complete checkpoint")
    old_bytes = target.read_bytes()

    if failure_kind == "write":
        def fail_torch_save(_payload, _filename: str, **_kwargs) -> None:
            raise OSError("simulated torch write failure")

        monkeypatch.setattr(torch, "save", fail_torch_save)
    else:
        def fail_replace(_source, _destination) -> None:
            raise OSError("simulated torch replace failure")

        monkeypatch.setattr(cache.os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated torch (write|replace) failure"):
        writer(target)
    assert target.read_bytes() == old_bytes
    assert not _tmp_files(target)
