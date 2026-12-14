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


@pytest.mark.parametrize("family,latent_name,te_name,hidden_shape,expected_shape", [
    ("krea2_raw", "sample_512x512_anima.npz", "sample_krea2_te.safetensors", (5, 12, 2560), (1, 5, 12, 2560)),
    ("z_image", "sample_768x1024_z_image.npz", "sample_z_image_te.safetensors", (6, 32), (3, 32)),
])
def test_cache_sidecar_ranks_masks_and_three_digit_buckets(
    tmp_path, monkeypatch, family, latent_name, te_name, hidden_shape, expected_shape,
):
    model = _Tiny(family).to(dtype=torch.bfloat16)
    np.savez(tmp_path / latent_name, latents_8x8=np.zeros((16, 8, 8), dtype=np.float32))
    mask = torch.tensor([True, True, True] + [False] * (hidden_shape[0] - 3), dtype=torch.bool)
    save_file({"hiddens": torch.randn(hidden_shape, dtype=torch.bfloat16), "mask": mask}, str(tmp_path / te_name))
    seen_shapes = []
    module = importlib.import_module("library.quantization.qtip_hessian_collect")

    def fake_forward(_family, current, _latent, text, _sigma):
        tensor = text[0] if isinstance(text, list) else text[0]
        seen_shapes.append(tuple(tensor.shape))
        return current(torch.randn((4, 64), dtype=torch.bfloat16))

    monkeypatch.setattr(module, "_family_forward", fake_forward)
    result = collect_qtip_hessian(
        model=model, family=family, output_dir=tmp_path / "out",
        cache_dir=tmp_path, num_samples=1, timesteps="0.5", seq_len=64,
    )
    assert result["collected"] == 4
    assert seen_shapes == [expected_shape]


def test_e2e_collect_convert_and_load_on_cpu(tmp_path, monkeypatch):
    from library.quantization import dequantize_qtip_trellis, load_qtip_into
    from library.quantization.qtip_triton import QtipTritonLinear
    from scripts.quantization.convert_qtip_1mad import convert

    class _E2EBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = nn.Linear(256, 256, bias=False)
            self.wo = nn.Linear(256, 256, bias=False)

        def forward(self, x):
            return self.wo(torch.tanh(self.wq(x)))

    class _TinyKrea(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([_E2EBlock()])

        def forward(self, x):
            return self.blocks[0](x)

    model = _TinyKrea().to(dtype=torch.bfloat16)
    src_path = tmp_path / "tiny_krea_bf16.safetensors"
    save_file(model.state_dict(), str(src_path))
    module = importlib.import_module("library.quantization.qtip_hessian_collect")
    monkeypatch.setattr(
        module, "_family_forward",
        lambda _family, current, _latent, _text, _sigma: current(torch.randn((8, 256), dtype=torch.bfloat16)),
    )

    for mode in ("diag_h", "block_ldlq"):
        h_dir = tmp_path / f"hessian_{mode}"
        collected = collect_qtip_hessian(
            model=model, family="krea2_raw", output_dir=h_dir,
            mode=mode, synthetic=True, num_samples=1, timesteps="0.5", seq_len=256,
        )
        assert collected["collected"] == 2
        out_ckpt = tmp_path / f"qtip_{mode}.safetensors"
        convert(
            family="krea2_raw", source=src_path, output=out_ckpt,
            bits=2, L=8, seq_len=256, keep_bf16_ratio=0.0,
            encoder_mode=mode, hessian_dir=h_dir, model=model,
        )
        with torch.device("meta"):
            restored = _TinyKrea()
        load_qtip_into(restored, out_ckpt, family="krea2_raw", dtype=torch.bfloat16, device="cpu")
        q_mod = restored.blocks[0].wq
        assert isinstance(q_mod, QtipTritonLinear)
        w_hat = dequantize_qtip_trellis(q_mod.qweight).to(torch.bfloat16)
        out = torch.randn((4, 256), dtype=torch.bfloat16) @ w_hat.T
        assert torch.isfinite(out).all()


def test_fail_closed_and_registration(tmp_path):
    model = _Tiny("moss_image").to(dtype=torch.bfloat16)
    out_dir = tmp_path / "hess"
    dry = collect_qtip_hessian(
        model=model, family="moss_image", output_dir=out_dir, dry_run=True, synthetic=True, seq_len=64,
    )
    assert dry["dry_run"] is True and dry["collected"] == 0 and dry["total_modules"] == 4
    save_file({"diag_h": torch.ones(64, dtype=torch.float64)}, str(out_dir / "layers.0.a.safetensors"))
    with pytest.raises(FileExistsError):
        collect_qtip_hessian(
            model=model, family="moss_image", output_dir=out_dir, synthetic=True, seq_len=64, resume=False,
        )
    with pytest.raises(ValueError):
        collect_qtip_hessian(model=model, family="anima", output_dir=tmp_path, synthetic=True)
    with pytest.raises(ValueError):
        collect_qtip_hessian(model=model, family="moss_image", output_dir=tmp_path, timesteps="0,1")
    with pytest.raises(ValueError):
        collect_qtip_hessian(model=model, family="moss_image", output_dir=tmp_path)
    import tasks
    assert "collect-qtip-hessian" in tasks.COMMANDS
