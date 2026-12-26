import ast
import pickle
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from library.inference.latent_decode import _read_latent_file
from networks.methods.base import AdapterNetworkBase


@pytest.mark.parametrize("source", [
    "library/inference/latent_decode.py",
    "networks/lora_anima/factory.py",
    "networks/lora_anima/persistence.py",
    "networks/methods/base.py",
    "networks/methods/easycontrol.py",
    "networks/methods/ip_adapter.py",
    "networks/methods/register.py",
    "networks/methods/soft_tokens.py",
])
def test_torch_load_requires_explicit_weights_only(source):
    path = Path(__file__).resolve().parents[1] / source
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=source)
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute) and node.func.attr == "load"
        and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"
    ]
    assert calls, source
    for call in calls:
        assert any(
            kw.arg == "weights_only"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
            for kw in call.keywords
        ), f"{source}:{call.lineno} must pass weights_only=True"


def test_load_latent_tensor(tmp_path):
    path = tmp_path / "latent.pt"
    expected = torch.arange(4).reshape(1, 1, 2, 2)
    torch.save(expected, path)
    with patch.object(torch, "load", wraps=torch.load) as load:
        latent, metadata = _read_latent_file(path)
    load.assert_called_once_with(path, map_location="cpu", weights_only=True)
    torch.testing.assert_close(latent, expected)
    assert metadata == {}


def test_load_adapter_state_dict(tmp_path):
    path = tmp_path / "adapter.pt"
    expected = torch.tensor([1.0, 2.0])
    torch.save({"weight": expected}, path)
    adapter = AdapterNetworkBase()
    adapter.register_buffer("weight", torch.zeros_like(expected))
    with patch.object(torch, "load", wraps=torch.load) as load:
        adapter.load_weights(path)
    load.assert_called_once_with(path, map_location="cpu", weights_only=True)
    torch.testing.assert_close(adapter.weight, expected)


class _NonTensor:
    pass


@pytest.mark.parametrize("entry", ["latent", "adapter"])
def test_rejects_pickled_object(tmp_path, entry):
    path = tmp_path / "unsupported.pt"
    torch.save({"weight": _NonTensor()}, path)
    read = _read_latent_file if entry == "latent" else AdapterNetworkBase().load_weights
    with pytest.raises(pickle.UnpicklingError, match="_NonTensor"):
        read(path)
