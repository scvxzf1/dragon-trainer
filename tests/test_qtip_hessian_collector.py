from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
from safetensors.torch import save_file
import torch
from torch import nn

from library.quantization.qtip_hessian import load_qtip_hessian
from library.quantization.qtip_hessian_collect import collect_qtip_hessian


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(64, 64, bias=False)
        self.b = nn.Linear(64, 64, bias=False)

    def forward(self, x):
        return self.b(torch.tanh(self.a(x)))


class _Tiny(nn.Module):
    def __init__(self, family: str):
        super().__init__()
        root = {"krea2_raw": "blocks", "z_image": "layers",
                "qwen_image_2_1": "transformer_blocks", "moss_image": "layers"}[family]
        setattr(self, root, nn.ModuleList([_Block(), _Block()]))
        self._root = root

    def forward(self, x):
        for block in getattr(self, self._root):
            x = block(x)
        return x


@pytest.mark.parametrize("family", ["krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])
@pytest.mark.parametrize("mode", ["diag_h", "block_ldlq"])
def test_collect_cpu_modes_and_resume(monkeypatch, tmp_path, family, mode):
    model = _Tiny(family).to(dtype=torch.bfloat16)
    module = importlib.import_module("library.quantization.qtip_hessian_collect")
    monkeypatch.setattr(
        module,
        "_family_forward",
        lambda _family, current, _latent, _text, _sigma: current(
            torch.randn((8, 64), dtype=torch.bfloat16)
        ),
    )
    result = collect_qtip_hessian(
        model=model,
        family=family,
        output_dir=tmp_path,
        mode=mode,
        synthetic=True,
        num_samples=1,
        timesteps="0.5",
        seq_len=64,
        max_modules_per_pass=2,
    )
    assert result["collected"] == 4
    files = list(tmp_path.glob("*.safetensors"))
    assert len(files) == 4
    for path in files:
        diag, full = load_qtip_hessian(path)
        assert diag is not None
        assert (full is not None) == (mode == "block_ldlq")
    skipped = collect_qtip_hessian(
        model=model, family=family, output_dir=tmp_path, mode=mode,
        synthetic=True, num_samples=1, timesteps="0.5", seq_len=64, resume=True,
    )
    assert skipped["skipped"] == 4
    if mode == "diag_h":
        upgraded = collect_qtip_hessian(
            model=model, family=family, output_dir=tmp_path, mode="block_ldlq",
            synthetic=True, num_samples=1, timesteps="0.5", seq_len=64, resume=True,
        )
        assert upgraded["collected"] == 4


def test_cache_sidecar_loading(tmp_path, monkeypatch):
    family = "moss_image"
    model = _Tiny(family).to(dtype=torch.bfloat16)
    latent = np.zeros((128, 8, 8), dtype=np.float32)
    np.savez(tmp_path / "sample_0128x0128_moss_image.npz", latents_8x8=latent)
    save_file(
        {
            "hiddens": torch.zeros((4, 4096), dtype=torch.bfloat16),
            "mask": torch.ones(4, dtype=torch.bool),
        },
        str(tmp_path / "sample_moss_image_te_nf4.safetensors"),
    )
    module = importlib.import_module("library.quantization.qtip_hessian_collect")
    monkeypatch.setattr(
        module,
        "_family_forward",
        lambda _family, current, _latent, _text, _sigma: current(
            torch.randn((8, 64), dtype=torch.bfloat16)
        ),
    )
    result = collect_qtip_hessian(
        model=model, family=family, output_dir=tmp_path / "out",
        cache_dir=tmp_path, num_samples=1, timesteps="0.5", seq_len=64,
    )
    assert result["num_samples"] == 1


def test_fail_closed_and_registration(tmp_path):
    model = _Tiny("moss_image").to(dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        collect_qtip_hessian(model=model, family="anima", output_dir=tmp_path, synthetic=True)
    with pytest.raises(ValueError):
        collect_qtip_hessian(model=model, family="moss_image", output_dir=tmp_path, timesteps="0,1")
    with pytest.raises(ValueError):
        collect_qtip_hessian(model=model, family="moss_image", output_dir=tmp_path)
    import tasks
    assert "collect-qtip-hessian" in tasks.COMMANDS
