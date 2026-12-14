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
    assert dry["num_samples"] == 12 and not out_dir.exists()
    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir()
    with pytest.raises(FileNotFoundError):
        collect_qtip_hessian(
            model=model, family="moss_image", output_dir=out_dir, cache_dir=empty_cache, dry_run=True, seq_len=64,
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({"diag_h": torch.ones(64, dtype=torch.float64)}, str(out_dir / "layers.0.a.safetensors"))
    with pytest.raises(FileExistsError):
        collect_qtip_hessian(
            model=model, family="moss_image", output_dir=out_dir, synthetic=True, seq_len=64, resume=False,
        )
    with pytest.raises(ValueError, match="dtype"):
        collect_qtip_hessian(
            model=model, family="moss_image", output_dir=tmp_path, synthetic=True, dtype=torch.float32,
        )
    with pytest.raises(ValueError):
        collect_qtip_hessian(model=model, family="anima", output_dir=tmp_path, synthetic=True)
    with pytest.raises(ValueError):
        collect_qtip_hessian(model=model, family="moss_image", output_dir=tmp_path, timesteps="0,1")
    with pytest.raises(ValueError):
        collect_qtip_hessian(model=model, family="moss_image", output_dir=tmp_path)
    import tasks
    assert "collect-qtip-hessian" in tasks.COMMANDS


def test_npz_excludes_flipped_latents_and_dry_run_counts_cache(tmp_path):
    from library.quantization.qtip_hessian_collect import _load_cache_sample

    for index in range(2):
        np.savez(
            tmp_path / f"sample_{index}_512x512_moss_image.npz",
            latents_8x8=np.zeros((128, 8, 8), dtype=np.float32),
            latents_flipped_8x8=np.full((128, 8, 8), 999.0, dtype=np.float32),
        )
        save_file(
            {"hiddens": torch.ones((4, 64), dtype=torch.bfloat16), "mask": torch.ones(4, dtype=torch.bool)},
            str(tmp_path / f"sample_{index}_moss_image_te_bf16.safetensors"),
        )
    latent, _ = _load_cache_sample(tmp_path / "sample_0_512x512_moss_image.npz", "moss_image")
    assert torch.count_nonzero(latent) == 0
    model = _Tiny("moss_image").to(dtype=torch.bfloat16)
    dry = collect_qtip_hessian(
        model=model, family="moss_image", output_dir=tmp_path / "dry_out",
        cache_dir=tmp_path, num_samples=12, dry_run=True, seq_len=64,
    )
    assert dry["num_samples"] == 2 and not (tmp_path / "dry_out").exists()


def test_comma_module_filter_and_synthetic_determinism(tmp_path):
    from library.models.krea2_raw.dit import SingleMMDiTConfig, SingleStreamDiT
    from library.quantization.qtip_hessian_collect import _synthetic_samples

    model = _Tiny("moss_image").to(dtype=torch.bfloat16)
    dry = collect_qtip_hessian(
        model=model, family="moss_image", output_dir=tmp_path / "filtered",
        synthetic=True, module_filter=["layers.0.a,layers.1.b"], dry_run=True, seq_len=64,
    )
    assert dry["module_names"] == ["layers.0.a", "layers.1.b"]

    custom_krea = SingleStreamDiT(SingleMMDiTConfig(
        features=64, tdim=64, txtdim=128, heads=1, multiplier=1, layers=1,
        patch=2, channels=8, txtlayers=3, txtheads=1, txtkvheads=1,
    )).to(dtype=torch.bfloat16)
    run_a = _synthetic_samples(custom_krea, "krea2_raw", count=2, dtype=torch.bfloat16, seed=11)
    run_b = _synthetic_samples(custom_krea, "krea2_raw", count=2, dtype=torch.bfloat16, seed=11)
    assert tuple(run_a[0][0].shape) == (1, 8, 1, 8, 8)
    assert tuple(run_a[0][1][0].shape) == (1, 8, 3, 128)
    assert torch.equal(run_a[0][0], run_b[0][0]) and torch.equal(run_a[0][1][0], run_b[0][1][0])
    assert not torch.equal(run_a[0][1][0], run_a[1][1][0])


def _real_tiny_model(family: str) -> torch.nn.Module:
    if family == "krea2_raw":
        from library.models.krea2_raw.dit import SingleMMDiTConfig, SingleStreamDiT
        return SingleStreamDiT(SingleMMDiTConfig(
            features=64, tdim=64, txtdim=64, heads=1, multiplier=1, layers=1,
            patch=2, channels=16, txtlayers=2, txtheads=1, txtkvheads=1,
        )).to(dtype=torch.bfloat16)
    if family == "z_image":
        from diffusers import ZImageTransformer2DModel
        return ZImageTransformer2DModel(
            dim=64, n_layers=1, n_refiner_layers=1, n_heads=2, n_kv_heads=2,
            in_channels=16, cap_feat_dim=64, axes_dims=(8, 12, 12),
        ).to(dtype=torch.bfloat16)
    if family == "qwen_image_2_1":
        from diffusers import QwenImage21Transformer2DModel
        return QwenImage21Transformer2DModel(
            num_layers=1, num_attention_heads=1, attention_head_dim=64,
            context_in_dim=4096, axes_dims_rope=(16, 24, 24), mlp_ratio=1,
        ).to(dtype=torch.bfloat16)
    from library.models.moss_image.dit import MOSSImageTransformer
    return MOSSImageTransformer(
        dim=64, ffn_dim=64, num_heads=1, num_layers=1, text_dim=64, freq_dim=64,
    ).to(dtype=torch.bfloat16)


@pytest.mark.parametrize("family", ["krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])
def test_real_forward_for_loss_four_families_bf16_deterministic(tmp_path, family):
    model = _real_tiny_model(family)
    res_a = collect_qtip_hessian(
        model=model, family=family, output_dir=tmp_path / "run_a",
        synthetic=True, num_samples=2, timesteps="0.5", seq_len=64, seed=7,
    )
    res_b = collect_qtip_hessian(
        model=model, family=family, output_dir=tmp_path / "run_b",
        synthetic=True, num_samples=2, timesteps="0.5", seq_len=64, seed=7,
    )
    assert res_a["collected"] >= 4 and res_a["collected"] == res_b["collected"]
    for rel_name in res_a["module_names"]:
        diag_a, _ = load_qtip_hessian((tmp_path / "run_a") / f"{rel_name}.safetensors")
        diag_b, _ = load_qtip_hessian((tmp_path / "run_b") / f"{rel_name}.safetensors")
        assert diag_a is not None and torch.isfinite(diag_a).all() and torch.equal(diag_a, diag_b)


def test_collect_cli_validation_and_dry_run(tmp_path, monkeypatch, capsys):
    import json
    from scripts.quantization import collect_qtip_hessian as cli

    src_file = tmp_path / "krea_dummy.safetensors"
    model = _Tiny("krea2_raw").to(dtype=torch.bfloat16)
    save_file(model.state_dict(), str(src_file))
    with pytest.raises(SystemExit):
        cli.main(["--family", "krea2_raw", "--source", str(src_file), "--output-dir", str(tmp_path), "--dtype", "fp32"])
    with pytest.raises(ValueError):
        cli.main(["--family", "krea2_raw", "--source", str(tmp_path / "missing.safetensors"), "--output-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="Diffusers directory"):
        cli.main(["--family", "moss_image", "--source", str(src_file), "--output-dir", str(tmp_path)])
    monkeypatch.setattr(cli, "_load_source_model", lambda *_args: model)
    report_path = tmp_path / "report.json"
    cli.main([
        "--family", "krea2_raw", "--source", str(src_file), "--output-dir", str(tmp_path / "out"),
        "--synthetic", "--dry-run", "--module-filter", "blocks.0.a,blocks.0.b",
        "--threads", "2", "--interop-threads", "1",
        "--stream-blocks", "--report-json", str(report_path),
    ])
    captured_io = capsys.readouterr()
    stdout_payload = json.loads(captured_io.out)
    assert stdout_payload["module_names"] == ["blocks.0.a", "blocks.0.b"]
    assert stdout_payload["stream_blocks"] is True
    assert json.loads(report_path.read_text(encoding="utf-8")) == stdout_payload

    out_live = tmp_path / "live_progress"
    real_krea = _real_tiny_model("krea2_raw")
    real_src = tmp_path / "krea_real_tiny.safetensors"
    save_file(real_krea.state_dict(), str(real_src))
    monkeypatch.setattr(cli, "_load_source_model", lambda *_args: real_krea)
    cli.main([
        "--family", "krea2_raw", "--source", str(real_src), "--output-dir", str(out_live),
        "--synthetic", "--num-samples", "1", "--timesteps", "0.5", "--seq-len", "64",
        "--module-filter", "blocks.0.attn.wq",
    ])
    live_io = capsys.readouterr()
    assert json.loads(live_io.out)["collected"] == 1
    assert "[qtip-hessian] pass 1/1 saved 1 modules (1/1)" in live_io.err


def test_stream_blocks_hook_lifecycle_and_error_cleanup(monkeypatch):
    from library.quantization.qtip_hessian_collect import _prepare_model_device

    class _SpyModule(nn.Module):
        def __init__(self, label: str, log: list[tuple[str, str]]):
            super().__init__()
            self.label = label
            self.log = log
            self.proj = nn.Linear(8, 8, bias=False)

        def to(self, *args, **kwargs):
            device = kwargs.get("device") if "device" in kwargs else (args[0] if args else None)
            if device is not None:
                dev_type = torch.device(device).type
                self.log.append((self.label, dev_type))
                if dev_type != "cpu":
                    return self
            return super().to(*args, **kwargs)

        def forward(self, x):
            return self.proj(x)

    log: list[tuple[str, str]] = []
    model = nn.Module()
    model.prefix = _SpyModule("prefix", log)
    model.layers = nn.ModuleList([_SpyModule("layer0", log), _SpyModule("layer1", log)])
    x = torch.randn((2, 8), dtype=torch.bfloat16)
    with _prepare_model_device(model, "moss_image", "meta", torch.bfloat16, stream_blocks=True):
        log.clear()
        model.layers[0](x)
    assert log == [("layer0", "meta"), ("layer0", "cpu"), ("layer0", "cpu"), ("layer1", "cpu")]
    log.clear()
    with pytest.raises(RuntimeError):
        with _prepare_model_device(model, "moss_image", "meta", torch.bfloat16, stream_blocks=True):
            log.clear()
            raise RuntimeError("boom")
    assert log == [("layer0", "cpu"), ("layer1", "cpu")]
    assert not model.layers[0]._forward_pre_hooks and not model.layers[0]._forward_hooks


class _CudaStreamBlock(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.a = nn.Linear(dim, dim, bias=False)
        self.b = nn.Linear(dim, dim, bias=True)
        self.register_buffer("scale", torch.full((dim,), 0.75, dtype=torch.bfloat16))
        self.register_buffer("opt_none", None)
        self.empty_param = nn.Parameter(torch.empty(0, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(torch.tanh(self.a(x))) * self.scale


class _CudaStreamModel(nn.Module):
    def __init__(self, num_layers: int = 3, dim: int = 64):
        super().__init__()
        self.prefix = nn.Linear(dim, dim, bias=False)
        self.layers = nn.ModuleList([_CudaStreamBlock(dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.prefix(x)
        for layer in self.layers:
            h = layer(h)
        return h


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_async_stream_blocks_block_ldlq_parity_and_restore(monkeypatch, tmp_path):
    torch.manual_seed(42)
    base_model = _CudaStreamModel(num_layers=3, dim=64).to(dtype=torch.bfloat16)
    sync_model = _CudaStreamModel(num_layers=3, dim=64).to(dtype=torch.bfloat16)
    sync_model.load_state_dict(base_model.state_dict())

    module = importlib.import_module("library.quantization.qtip_hessian_collect")
    fixed_inputs = [
        torch.randn((8, 64), dtype=torch.bfloat16),
        torch.randn((8, 64), dtype=torch.bfloat16),
    ]
    call_idx = {"n": 0}

    def _fake_forward(_family, current, _latent, _text, _sigma):
        idx = call_idx["n"] % len(fixed_inputs)
        call_idx["n"] += 1
        return current(fixed_inputs[idx].to(device="cuda", dtype=torch.bfloat16))

    monkeypatch.setattr(module, "_family_forward", _fake_forward)
    sync_dir = tmp_path / "sync"
    async_dir = tmp_path / "async"

    sync_res = collect_qtip_hessian(
        model=sync_model,
        family="moss_image",
        output_dir=sync_dir,
        mode="block_ldlq",
        synthetic=True,
        num_samples=2,
        timesteps="0.2,0.8",
        seq_len=64,
        device="cuda",
        dtype=torch.bfloat16,
        stream_blocks=False,
    )

    orig_ptrs = [layer.a.weight.data.data_ptr() for layer in base_model.layers]
    orig_buf_ptrs = [layer.scale.data_ptr() for layer in base_model.layers]
    orig_to_calls: list[str] = []
    for i, layer in enumerate(base_model.layers):
        orig_to = layer.to

        def _guarded_to(*args, _orig=orig_to, _i=i, **kwargs):
            # Track any .to() after initial CPU staging in _prepare_model_device.
            if base_model.layers[0]._forward_pre_hooks:
                orig_to_calls.append(f"layer{_i}")
            return _orig(*args, **kwargs)

        monkeypatch.setattr(layer, "to", _guarded_to)

    call_idx["n"] = 0
    async_res = collect_qtip_hessian(
        model=base_model,
        family="moss_image",
        output_dir=async_dir,
        mode="block_ldlq",
        synthetic=True,
        num_samples=2,
        timesteps="0.2,0.8",
        seq_len=64,
        max_modules_per_pass=3,
        device="cuda",
        dtype=torch.bfloat16,
        stream_blocks=True,
    )

    assert not orig_to_calls
    assert sync_res["collected"] == 6 and async_res["collected"] == 6
    sync_files = sorted(p.name for p in sync_dir.glob("*.safetensors"))
    async_files = sorted(p.name for p in async_dir.glob("*.safetensors"))
    assert sync_files == async_files
    for name in sync_files:
        d_sync, h_sync = load_qtip_hessian(sync_dir / name)
        d_async, h_async = load_qtip_hessian(async_dir / name)
        assert d_sync is not None and d_async is not None
        assert h_sync is not None and h_async is not None
        torch.testing.assert_close(d_async, d_sync, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(h_async, h_sync, atol=1e-5, rtol=1e-5)

    for layer, w_ptr, b_ptr in zip(base_model.layers, orig_ptrs, orig_buf_ptrs):
        assert layer.a.weight.device.type == "cpu"
        assert layer.a.weight.data.data_ptr() == w_ptr
        assert not layer.a.weight.is_pinned()
        assert layer.scale.device.type == "cpu"
        assert layer.scale.data_ptr() == b_ptr
        assert layer.opt_none is None
        assert layer.empty_param.device.type == "cpu"
        assert not layer._forward_pre_hooks and not layer._forward_hooks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_async_stream_blocks_mid_forward_error_recovery():
    from library.quantization.qtip_hessian_collect import _prepare_model_device

    model = _CudaStreamModel(num_layers=3, dim=64).to(dtype=torch.bfloat16)
    orig_ptrs = [layer.a.weight.data.data_ptr() for layer in model.layers]
    orig_buf_ptrs = [layer.scale.data_ptr() for layer in model.layers]
    x = torch.randn((4, 64), device="cuda", dtype=torch.bfloat16)

    def _boom_forward(_x):
        raise RuntimeError("mid-forward boom")

    model.layers[1].forward = _boom_forward  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="mid-forward boom"):
        with _prepare_model_device(model, "moss_image", "cuda", torch.bfloat16, stream_blocks=True):
            _ = model(x)

    for layer, w_ptr, b_ptr in zip(model.layers, orig_ptrs, orig_buf_ptrs):
        assert layer.a.weight.device.type == "cpu"
        assert layer.a.weight.data.data_ptr() == w_ptr
        assert layer.scale.device.type == "cpu"
        assert layer.scale.data_ptr() == b_ptr
        assert layer.opt_none is None
        assert not layer._forward_pre_hooks and not layer._forward_hooks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_async_stream_blocks_nonlinear_and_multipass():
    from library.quantization.qtip_hessian_collect import _prepare_model_device

    torch.manual_seed(7)
    stream_model = _CudaStreamModel(num_layers=4, dim=64).to(dtype=torch.bfloat16)
    ref_model = _CudaStreamModel(num_layers=4, dim=64).to(device="cuda", dtype=torch.bfloat16)
    ref_model.load_state_dict(stream_model.state_dict())

    def _run_sequence(mod: _CudaStreamModel, x: torch.Tensor) -> torch.Tensor:
        h = mod.prefix(x)
        for idx in (0, 2, 1, 3):
            h = mod.layers[idx](h)
        h = mod.layers[0](mod.layers[0](h))
        h = mod.layers[3](mod.layers[1](h))
        return h

    x = torch.randn((4, 64), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        ref_out = _run_sequence(ref_model, x)
        with _prepare_model_device(stream_model, "moss_image", "cuda", torch.bfloat16, stream_blocks=True):
            stream_out = _run_sequence(stream_model, x)

    torch.testing.assert_close(stream_out, ref_out, atol=0.0, rtol=0.0)
    for layer in stream_model.layers:
        assert layer.a.weight.device.type == "cpu"
        assert layer.scale.device.type == "cpu"
        assert not layer._forward_pre_hooks and not layer._forward_hooks
