"""Offline coverage for the allocator hook called before train.py imports torch."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from library.runtime import allocator


ALLOC_KEYS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")


@pytest.fixture
def environ(monkeypatch):
    # Isolate writes and module lookups even when other tests imported torch.
    path = SimpleNamespace(isdir=lambda path: False, exists=lambda path: False)
    monkeypatch.setattr(allocator, "os", SimpleNamespace(environ={}, path=path))
    monkeypatch.setattr(allocator, "sys", SimpleNamespace(platform="linux", modules={}))
    return allocator.os.environ


@pytest.mark.parametrize(
    "source, expected",
    [
        ("hip: Optional[str] = '6.3.0'\ncuda = None", False),
        ('hip = "dtk"\ncuda = "12.0"', False),
        ("rocm = '7.0'\nhip = None", False),
        ("hip = None\ncuda: Optional[str] = '13.0'", True),
    ],
)
def test_preimport_wheel_markers(monkeypatch, environ, source, expected):
    if expected:
        environ["ROCM_HOME"] = "/opt/rocm"

    def find_spec(name):
        assert name == "torch"
        return SimpleNamespace(origin="/wheel/torch/__init__.py")

    def read_text(path, **kwargs):
        assert path == Path("/wheel/torch/version.py")
        return "raise AssertionError('must not execute version.py')\n" + source

    monkeypatch.setattr(allocator, "find_spec", find_spec)
    monkeypatch.setattr(Path, "read_text", read_text)
    assert allocator.default_expandable_segments() is expected
    if expected:
        assert environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
        assert not allocator.default_expandable_segments()
    else:
        assert environ == {}


@pytest.mark.parametrize("hip, cuda, expected", [("6.3", None, False), (None, "12.9", True)])
def test_loaded_torch_wins_over_toolkit(environ, hip, cuda, expected):
    version = SimpleNamespace(hip=hip, cuda=cuda)
    allocator.sys.modules["torch"] = SimpleNamespace(version=version)
    if cuda:
        allocator.os.path.isdir = lambda path: path == "/opt/dtk"
    assert allocator.default_expandable_segments() is expected


@pytest.mark.parametrize("hint", ["DTK_HOME", "HIP_PATH", "ROCR_VISIBLE_DEVICES", "/opt/dtk", "/opt/rocm", None])
def test_unknown_build_fallback(monkeypatch, environ, hint):
    monkeypatch.setattr(allocator, "find_spec", lambda name: None)
    allocator.os.path.isdir = lambda path: path == hint
    if hint and not hint.startswith("/"):
        environ[hint] = "0" if hint == "ROCR_VISIBLE_DEVICES" else "/toolkit"
    assert allocator.default_expandable_segments() is (hint is None)
    if hint:
        assert all(key not in environ for key in ALLOC_KEYS)


@pytest.mark.parametrize("node", ["/dev/nvidia0", "/dev/nvidiactl"])
@pytest.mark.parametrize("hip", [None, "26.04"])
def test_nvidia_node_outweighs_toolkit_but_not_hip_build(monkeypatch, environ, node, hip):
    monkeypatch.setattr(allocator, "_torch_build_versions", lambda: {"hip": hip})
    allocator.os.path.isdir = lambda path: path == "/opt/dtk"
    allocator.os.path.exists = lambda path: path == node
    assert allocator.default_expandable_segments() is (hip is None)
    assert ("PYTORCH_CUDA_ALLOC_CONF" in environ) is (hip is None)


@pytest.mark.parametrize("key", ALLOC_KEYS)
@pytest.mark.parametrize(
    "value",
    ["", "max_split_size_mb:128", "expandable_segments:True,roundup_power2_divisions:[64:8,256:4,>:1]"],
)
def test_explicit_config_is_never_rewritten(monkeypatch, environ, key, value):
    environ[key] = value
    monkeypatch.setattr(allocator, "_is_hip_runtime", lambda: pytest.fail("unnecessary probe"))
    assert not allocator.default_expandable_segments()
    assert environ == {key: value}


@pytest.mark.parametrize("platform, flag", [("win32", "1"), ("linux", "0"), ("linux", " False ")])
def test_platform_and_opt_out(monkeypatch, environ, platform, flag):
    allocator.sys.platform = platform
    environ["ANIMA_EXPANDABLE_SEGMENTS"] = flag
    monkeypatch.setattr(allocator, "_is_hip_runtime", lambda: pytest.fail("unnecessary probe"))
    assert not allocator.default_expandable_segments()
    assert all(key not in environ for key in ALLOC_KEYS)


def test_fresh_process_does_not_import_torch(monkeypatch):
    for key in (*ALLOC_KEYS, "ANIMA_EXPANDABLE_SEGMENTS"):
        monkeypatch.delenv(key, raising=False)
    script = """
import sys
assert 'torch' not in sys.modules
from library.runtime.allocator import default_expandable_segments
default_expandable_segments()
assert 'torch' not in sys.modules and 'torch.version' not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True, timeout=10)


@pytest.mark.parametrize("suffix", ["safetensors", "pt"])
@pytest.mark.parametrize(
    "device, loading, current, calc, direct",
    [
        ("cuda", "cuda:0", 0, "cuda:0", True),
        ("cuda:0", "cuda", 0, "cuda:0", True),
        ("cuda", "cuda:2", 2, "cuda:2", True),
        ("cuda:2", "cuda", 2, "cuda:2", True),
        ("cuda", "cuda:0", 2, "cuda:2", False),
        ("cuda:0", "cuda", 2, "cuda:0", False),
        ("cuda:1", "cuda:0", None, "cuda:1", False),
        ("cuda:1", "cuda:1", None, "cuda:1", True),
        ("cuda", "cuda", None, "cuda", True),
        ("cuda", "cpu", None, "cuda", False),
        ("cpu", "cpu", None, "cpu", True),
    ],
)
def test_anima_load_device_routing(monkeypatch, suffix, device, loading, current, calc, direct):
    import torch
    from library.anima import weights

    # Exercise both real loader branches without allocating weights or opening a GPU.
    current_device = Mock(return_value=current)
    load_safe = Mock(return_value={})
    transform = Mock(return_value={})
    monkeypatch.setattr(torch.cuda, "current_device", current_device)
    monkeypatch.setattr(weights.anima_models, "Anima", lambda **kwargs: torch.nn.Module())
    monkeypatch.setattr(weights, "load_safetensors_with_lora", load_safe)
    monkeypatch.setattr(weights, "load_state_dict_from_path", lambda *args, **kwargs: {})
    monkeypatch.setattr(weights, "_transform_anima_state_dict", transform)

    weights.load_anima_model(
        torch.device(device), f"unused.{suffix}", "torch", loading, torch.bfloat16,
        checkpoint_layout=SimpleNamespace(num_blocks=28),
    )
    if suffix == "safetensors":
        assert load_safe.call_args.kwargs["move_to_device"] is direct
        assert load_safe.call_args.kwargs["calc_device"] == torch.device(calc)
    else:
        assert transform.call_args.kwargs["target_device"] == torch.device(calc if direct else "cpu")
    assert current_device.call_count == (0 if current is None else 1)
