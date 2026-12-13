from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn

from library.quantization import (
    inspect_qtip_checkpoint,
    load_qtip_into,
    save_qtip_checkpoint,
    validate_qtip_payload,
)
from library.quantization.qtip_hessian import (
    QTIP_ENCODER_MODES,
    HessianAccumulator,
    block_ldlt_decompose,
    load_qtip_hessian,
    quantize_qtip_block_ldlq,
    quantize_qtip_scale_refit,
    quantize_qtip_with_mode,
    resolve_hessian_file,
    rotate_activations_qtip,
    save_qtip_hessian,
)
from library.quantization.qtip_trellis import (
    QtipConfig,
    _hadamard_signs,
    _rotate_blocks,
    dequantize_qtip_trellis,
    quantize_qtip_trellis,
    viterbi_encode_trellis,
)
from library.quantization.qtip_triton import QtipTritonLinear
from scripts.quantization.convert_qtip_1mad import main as convert_qtip_main

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _correlated_inputs(n: int, dim: int, *, seed: int, cov_seed: int = 1234) -> torch.Tensor:
    cov_gen = torch.Generator(device="cpu").manual_seed(cov_seed)
    col_scales = torch.exp(torch.linspace(-1.5, 2.5, dim))
    rank = max(8, dim // 16)
    basis = torch.randn((rank, dim), generator=cov_gen) / (rank ** 0.5)

    sample_gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn((n, dim), generator=sample_gen)
    latent = torch.randn((n, rank), generator=sample_gen)
    return (z * col_scales + 8.0 * (latent @ basis)) / (dim ** 0.25)


def test_viterbi_default_matches_unweighted_quantizer():
    gen = torch.Generator(device="cpu").manual_seed(11)
    weight = torch.randn((16, 256), generator=gen, dtype=torch.bfloat16)
    cfg = QtipConfig(bits=2, L=8, seq_len=256)
    a = quantize_qtip_trellis(weight, cfg)
    b = quantize_qtip_trellis(weight, cfg)
    assert torch.equal(a.packed_codes, b.packed_codes)
    assert torch.equal(a.scales, b.scales)

    seq = torch.randn((4, 64), generator=gen)
    codes_none = viterbi_encode_trellis(seq, QtipConfig(bits=2, L=6, seq_len=64))
    codes_ones = viterbi_encode_trellis(
        seq, QtipConfig(bits=2, L=6, seq_len=64), weights=torch.ones_like(seq),
    )
    assert torch.equal(codes_none, codes_ones)


def test_viterbi_weights_accept_step_priorities():
    gen = torch.Generator(device="cpu").manual_seed(19)
    seq = torch.randn((8, 64), generator=gen) * 1.5
    cfg = QtipConfig(bits=2, L=6, seq_len=64)
    weights = torch.cat([torch.full((8, 16), 100.0), torch.full((8, 48), 0.01)], dim=1)
    codes_unweighted = viterbi_encode_trellis(seq, cfg)
    codes_weighted = viterbi_encode_trellis(seq, cfg, weights=weights)
    assert not torch.equal(codes_unweighted, codes_weighted)


def test_block_ldlt_decompose_reconstructs_damped_hessian():
    x = _correlated_inputs(1024, 512, seed=7)
    cfg = QtipConfig(bits=2, L=8, seq_len=256)
    acc = HessianAccumulator(512, cfg, full=True)
    acc.update(x[:512])
    acc.update(x[512:])
    diag_h, h_rot = acc.finalize()
    assert h_rot is not None
    assert torch.allclose(diag_h, h_rot.diagonal(), rtol=1e-12, atol=1e-12)

    d_blocks, l_lower = block_ldlt_decompose(h_rot, 256, damp=0.01)
    dim = 512
    num_blocks = len(d_blocks)
    L_full = torch.eye(dim, dtype=torch.float64)
    D_full = torch.zeros((dim, dim), dtype=torch.float64)
    for b in range(num_blocks):
        s, e = b * 256, (b + 1) * 256
        D_full[s:e, s:e] = d_blocks[b]
        for k in range(b + 1, num_blocks):
            ks, ke = k * 256, (k + 1) * 256
            L_full[ks:ke, s:e] = l_lower[k][b]

    base = 0.5 * (h_rot + h_rot.T)
    mean_diag = float(base.diagonal().mean().item())
    h_damped = base + 0.01 * mean_diag * torch.eye(dim, dtype=torch.float64)
    reconstructed = L_full @ D_full @ L_full.T
    rel_err = (reconstructed - h_damped).norm() / h_damped.norm()
    assert rel_err < 1e-9

    delta = torch.randn((12, dim), dtype=torch.float64)
    lhs = ((delta @ h_damped) * delta).sum()
    dl = delta @ L_full
    rhs = ((dl @ D_full) * dl).sum()
    assert torch.isclose(lhs, rhs, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("bits,length", [(2, 8), (3, 8)])
def test_correlated_activation_mse_hierarchy(bits, length):
    gen = torch.Generator(device="cpu").manual_seed(42 + bits)
    cfg = QtipConfig(bits=bits, L=length, seq_len=256, seed=3)
    weight = torch.randn((64, 512), generator=gen, dtype=torch.float32).bfloat16()
    x_cal = _correlated_inputs(2048, 512, seed=101)
    x_val = _correlated_inputs(512, 512, seed=202)

    acc = HessianAccumulator(512, cfg, full=True)
    acc.update(x_cal)
    diag_h, h_rot = acc.finalize()
    assert h_rot is not None

    q_base = quantize_qtip_trellis(weight, cfg)
    q_refit = quantize_qtip_scale_refit(weight, cfg, diag_h=None, iters=2)
    q_diag = quantize_qtip_scale_refit(weight, cfg, diag_h=diag_h, iters=2)
    q_ldlq = quantize_qtip_block_ldlq(weight, cfg, h_rot, damp=0.01, scale_iters=2)

    y_ref = x_val @ weight.float().T
    def output_mse(qweight):
        w_hat = dequantize_qtip_trellis(qweight)
        return float(((x_val @ w_hat.T) - y_ref).square().mean().item())

    mse_base = output_mse(q_base)
    mse_refit = output_mse(q_refit)
    mse_diag = output_mse(q_diag)
    mse_ldlq = output_mse(q_ldlq)

    assert mse_refit <= mse_base * 1.001
    assert mse_diag < mse_base
    assert mse_ldlq < mse_diag


@requires_cuda
@pytest.mark.parametrize("mode", ["off", "on"])
def test_cuda_triton_compatibility_with_hessian_encoders(monkeypatch, mode):
    monkeypatch.setenv("DRAGON_QTIP_FUSED_INFERENCE", mode)
    gen = torch.Generator(device="cpu").manual_seed(77)
    cfg = QtipConfig(bits=2, L=8, seq_len=256, seed=5)
    weight = torch.randn((32, 512), generator=gen, dtype=torch.bfloat16)
    x_cal = _correlated_inputs(512, 512, seed=88).cuda()

    acc = HessianAccumulator(512, cfg, full=True, device="cpu")
    acc.update(x_cal)
    diag_h, h_rot = acc.finalize()

    for qweight in (
        quantize_qtip_scale_refit(weight.cuda(), cfg, diag_h=diag_h, iters=2),
        quantize_qtip_block_ldlq(weight.cuda(), cfg, h_rot, damp=0.01, scale_iters=2),
    ):
        linear = QtipTritonLinear(qweight).cuda().eval()
        x = torch.randn((16, 512), generator=gen, dtype=torch.bfloat16).cuda()
        with torch.no_grad():
            actual = linear(x)
        expected = x @ dequantize_qtip_trellis(qweight).to(x.dtype).T
        cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
        assert cos >= 0.9999
        torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=3e-1)


class _TinyHessianAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wo(self.wq(x) + self.wk(x) + self.wv(x))


class _TinyHessianMlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(torch.nn.functional.silu(self.w1(x)))


class _TinyHessianBlock(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.attn = _TinyHessianAttn(dim)
        self.mlp = _TinyHessianMlp(dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)
        return x + self.mlp(x)


class _TinyHessianKreaModel(nn.Module):
    def __init__(self, dim: int = 256, hidden: int = 512, num_blocks: int = 2) -> None:
        super().__init__()
        self.proj_in = nn.Linear(dim, dim, bias=True)
        self.blocks = nn.ModuleList([_TinyHessianBlock(dim, hidden) for _ in range(num_blocks)])
        self.proj_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x)
        for blk in self.blocks:
            h = blk(h)
        return self.proj_out(h)


def _make_tiny_hessian_model(seed: int = 19) -> _TinyHessianKreaModel:
    torch.manual_seed(seed)
    return _TinyHessianKreaModel().to(dtype=torch.bfloat16).eval()


def _tiny_aqlora_meta(kept: list[str], quantized: list[str]) -> dict:
    return {
        "scope": "main-blocks",
        "metric": "rel_l2",
        "budget_mode": "param_ratio",
        "keep_bf16_ratio": 0.25,
        "alpha_attn": 2.0,
        "score_quant_format": "nf4",
        "candidate_count": len(kept) + len(quantized),
        "kept_bf16_count": len(kept),
        "quantized_count": len(quantized),
        "kept_bf16_modules": sorted(kept),
    }


def _build_hessian_dir(
    model: nn.Module,
    modules: list[str],
    cfg: QtipConfig,
    hessian_dir: Path,
    *,
    n_samples: int = 1024,
) -> Path:
    hessian_dir.mkdir(parents=True, exist_ok=True)
    for idx, mod_name in enumerate(modules):
        mod = model.get_submodule(mod_name)
        assert isinstance(mod, nn.Linear)
        x_cal = _correlated_inputs(n_samples, mod.in_features, seed=300 + idx)
        acc = HessianAccumulator(mod.in_features, cfg, full=True)
        acc.update(x_cal)
        diag_h, h_rot = acc.finalize()
        save_qtip_hessian(
            resolve_hessian_file(hessian_dir, mod_name),
            diag_h=diag_h,
            h_rot=h_rot,
            n_tokens=acc.n_tokens,
        )
    return hessian_dir


def test_precomputed_ldlt_matches_inline_block_ldlq():
    gen = torch.Generator(device="cpu").manual_seed(17)
    cfg = QtipConfig(bits=2, L=8, seq_len=256, seed=3)
    weight = torch.randn((32, 512), generator=gen, dtype=torch.bfloat16)
    x_cal = _correlated_inputs(1024, 512, seed=55)

    acc = HessianAccumulator(512, cfg, full=True)
    acc.update(x_cal)
    _, h_rot = acc.finalize()
    assert h_rot is not None

    d_blocks, l_lower = block_ldlt_decompose(h_rot, cfg.seq_len * cfg.V, damp=0.01)
    q_inline = quantize_qtip_block_ldlq(weight, cfg, h_rot, damp=0.01, scale_iters=2)
    q_pre = quantize_qtip_block_ldlq(
        weight, cfg, precomputed_ldlt=(d_blocks, l_lower), damp=0.01, scale_iters=2
    )
    assert torch.equal(q_inline.packed_codes, q_pre.packed_codes)
    assert torch.equal(q_inline.scales, q_pre.scales)

    with pytest.raises(ValueError, match="precomputed_ldlt block count"):
        quantize_qtip_block_ldlq(weight, cfg, precomputed_ldlt=(d_blocks[:1], l_lower[:1]))

    q_mode = quantize_qtip_with_mode(
        weight, cfg, encoder_mode="block_ldlq", precomputed_ldlt=(d_blocks, l_lower)
    )
    assert torch.equal(q_inline.packed_codes, q_mode.packed_codes)
    with pytest.raises(ValueError, match="Unsupported QTIP encoder_mode"):
        quantize_qtip_with_mode(weight, cfg, encoder_mode="invalid")


def test_hessian_io_roundtrip_and_path_safety(tmp_path: Path):
    diag = torch.rand(256, dtype=torch.float64) + 0.1
    mat = torch.eye(256, dtype=torch.float64) * 2.0
    target = resolve_hessian_file(tmp_path, "blocks.0.attn.wq")
    save_qtip_hessian(target, diag_h=diag, h_rot=mat, n_tokens=512)
    loaded_diag, loaded_h = load_qtip_hessian(target)
    assert loaded_diag is not None and loaded_h is not None
    torch.testing.assert_close(loaded_diag, diag)
    torch.testing.assert_close(loaded_h, mat)

    for bad_name in ("", ".", "..", "../escape", "a/b", r"a\b"):
        with pytest.raises(ValueError, match="Illegal Hessian"):
            resolve_hessian_file(tmp_path, bad_name)

    with pytest.raises(FileNotFoundError):
        load_qtip_hessian(tmp_path / "missing.safetensors")

    empty_file = tmp_path / "empty.safetensors"
    save_file({"other": torch.ones(4)}, str(empty_file))
    with pytest.raises(ValueError, match="neither diag_h nor h_rot"):
        load_qtip_hessian(empty_file)


def test_qtip_hessian_checkpoint_roundtrip_and_fail_closed(tmp_path: Path):
    model = _make_tiny_hessian_model(seed=23)
    cfg = QtipConfig(bits=2, L=8, seq_len=256, seed=0)
    kept = ["blocks.0.attn.wo", "blocks.1.attn.wo"]
    quantized = sorted(
        f"blocks.{i}.{sub}"
        for i in range(2)
        for sub in ("attn.wq", "attn.wk", "attn.wv", "mlp.w1", "mlp.w2")
    )
    meta = _tiny_aqlora_meta(kept, quantized)
    h_dir = _build_hessian_dir(model, quantized, cfg, tmp_path / "hessians")

    # Fail-closed checks upfront
    with pytest.raises(ValueError, match="hessians or hessian_dir is required"):
        save_qtip_checkpoint(
            model,
            tmp_path / "missing_h.safetensors",
            family="krea2_raw",
            source_sha256="b" * 64,
            qtip_config=cfg,
            kept_bf16_modules=kept,
            quantized_modules=quantized,
            aqlora_metadata=meta,
            encoder_mode="diag_h",
        )

    incomplete_dir = tmp_path / "incomplete_hessians"
    incomplete_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="Missing Hessian file"):
        save_qtip_checkpoint(
            model,
            tmp_path / "missing_file.safetensors",
            family="krea2_raw",
            source_sha256="b" * 64,
            qtip_config=cfg,
            kept_bf16_modules=kept,
            quantized_modules=quantized,
            aqlora_metadata=meta,
            encoder_mode="block_ldlq",
            hessian_dir=incomplete_dir,
        )

    with pytest.raises(ValueError, match="Unsupported QTIP encoder_mode"):
        save_qtip_checkpoint(
            model,
            tmp_path / "bad_mode.safetensors",
            family="krea2_raw",
            source_sha256="b" * 64,
            qtip_config=cfg,
            kept_bf16_modules=kept,
            quantized_modules=quantized,
            aqlora_metadata=meta,
            encoder_mode="bogus",
        )

    ckpts: dict[str, Path] = {}
    for mode in QTIP_ENCODER_MODES:
        out = tmp_path / f"tiny_{mode}.safetensors"
        info = save_qtip_checkpoint(
            model,
            out,
            family="krea2_raw",
            source_sha256="b" * 64,
            qtip_config=cfg,
            kept_bf16_modules=kept,
            quantized_modules=quantized,
            aqlora_metadata=meta,
            encoder_mode=mode,
            hessian_dir=h_dir if mode in ("diag_h", "block_ldlq") else None,
        )
        manifest = inspect_qtip_checkpoint(out, family="krea2_raw")
        assert manifest is not None
        assert validate_qtip_payload(out, family="krea2_raw", manifest=manifest) is not None
        with safe_open(str(out), framework="pt", device="cpu") as handle:
            hdr_meta = dict(handle.metadata() or {})
        if mode == "base":
            assert "encoder_mode" not in info
            assert "diffusion.qtip_1mad.encoder" not in hdr_meta
        else:
            assert info["encoder_mode"] == mode
            enc_meta = json.loads(hdr_meta["diffusion.qtip_1mad.encoder"])
            assert enc_meta["mode"] == mode
            assert enc_meta["scale_refit_iters"] == 2
        ckpts[mode] = out

    # Restore via meta-model loader and verify block_ldlq < base output error
    restored_errs: dict[str, float] = {}
    x_val = _correlated_inputs(512, 256, seed=999).bfloat16()
    ref_out = model.blocks[0].attn.wq(x_val).float()
    for mode in ("base", "block_ldlq"):
        with torch.device("meta"):
            meta_model = _TinyHessianKreaModel()
        load_qtip_into(meta_model, ckpts[mode], family="krea2_raw", dtype=torch.bfloat16, device="cpu")
        q_mod = meta_model.blocks[0].attn.wq
        assert isinstance(q_mod, QtipTritonLinear)
        if torch.cuda.is_available():
            q_mod = q_mod.cuda().eval()
            with torch.no_grad():
                pred = q_mod(x_val.cuda()).cpu().float()
        else:
            w_hat = dequantize_qtip_trellis(q_mod.qweight).to(torch.bfloat16).float()
            pred = x_val.float() @ w_hat.T
        restored_errs[mode] = float((pred - ref_out).square().mean().item())
    assert restored_errs["block_ldlq"] < restored_errs["base"]


def test_convert_qtip_1mad_cli_with_hessian_dir(tmp_path: Path, capsys):
    src_model = _make_tiny_hessian_model(seed=31)
    src_path = tmp_path / "src_bf16.safetensors"
    save_file(src_model.state_dict(), str(src_path))
    cfg = QtipConfig(bits=2, L=8, seq_len=256, seed=0)
    all_linears = [name for name, m in src_model.named_modules() if name and type(m) is nn.Linear]
    h_dir = _build_hessian_dir(src_model, all_linears, cfg, tmp_path / "cli_hessians")

    out_refit = tmp_path / "cli_refit.safetensors"
    out_ldlq = tmp_path / "cli_ldlq.safetensors"

    with mock.patch(
        "scripts.quantization.convert_qtip_1mad._load_source_model",
        side_effect=lambda family, source, dtype: _make_tiny_hessian_model(seed=31),
    ):
        convert_qtip_main([
            "--family", "krea2_raw",
            "--source", str(src_path),
            "--output", str(out_refit),
            "--bits", "2",
            "--L", "8",
            "--keep-bf16-ratio", "0.25",
            "--encoder-mode", "scale_refit",
            "--scale-refit-iters", "2",
        ])
        refit_summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert refit_summary["encoder_mode"] == "scale_refit"

        convert_qtip_main([
            "--family", "krea2_raw",
            "--source", str(src_path),
            "--output", str(out_ldlq),
            "--bits", "2",
            "--L", "8",
            "--keep-bf16-ratio", "0.25",
            "--encoder-mode", "block_ldlq",
            "--hessian-dir", str(h_dir),
            "--hessian-damp", "0.01",
        ])
        ldlq_summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert ldlq_summary["encoder_mode"] == "block_ldlq"

        with pytest.raises(ValueError, match="--hessian-dir is required"):
            convert_qtip_main([
                "--family", "krea2_raw",
                "--source", str(src_path),
                "--output", str(tmp_path / "missing_dir.safetensors"),
                "--bits", "2",
                "--L", "8",
                "--encoder-mode", "block_ldlq",
            ])

    convert_qtip_main([
        "--verify-only",
        "--family", "krea2_raw",
        "--source", str(src_path),
        "--output", str(out_ldlq),
    ])
    verify_summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert verify_summary["output"] == str(out_ldlq)
    with safe_open(str(out_ldlq), framework="pt", device="cpu") as handle:
        enc_meta = json.loads(handle.metadata()["diffusion.qtip_1mad.encoder"])
        assert enc_meta == {"hessian_damp": 0.01, "mode": "block_ldlq", "scale_refit_iters": 2}
