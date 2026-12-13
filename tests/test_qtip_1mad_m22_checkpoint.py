"""Tests for QTIP 1MAD Triton M2.2 offline checkpoints, LoRA targeting, and fail-closed gates."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from unittest import mock

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from library.models.krea2_raw.lora_targets import krea2_target_kwargs
from library.quantization import (
    QTIP_MANIFEST_KEY,
    QtipConfig,
    QtipTritonLinear,
    apply_qtip_aqlora_to_model,
    inspect_mixed_nf4,
    inspect_qtip_checkpoint,
    load_qtip_into,
    save_qtip_checkpoint,
    validate_qtip_payload,
)
from library.quantization.training import validate_qtip_training
from library.training.compat_matrix import check_training_compat
from networks.lora_anima.config import LoRANetworkCfg
from networks.lora_anima.merge import fuse_weights, is_mergeable, merge_lora_weights
from networks.lora_anima.network import LoRANetwork
from networks.lora_modules.lora import LoRAModule
from scripts.quantization.convert_qtip_1mad import convert as convert_qtip, verify as verify_qtip


class _TinyAttention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wo(self.wq(x) + self.wk(x) + self.wv(x))


class _TinyMlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(torch.nn.functional.silu(self.w1(x)))


class SingleStreamBlock(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.attn = _TinyAttention(dim)
        self.mlp = _TinyMlp(dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)
        return x + self.mlp(x)


class _TinyKreaModel(nn.Module):
    def __init__(self, dim: int = 64, hidden: int = 128, num_blocks: int = 2) -> None:
        super().__init__()
        self.proj_in = nn.Linear(dim, dim, bias=True)
        self.blocks = nn.ModuleList([SingleStreamBlock(dim, hidden) for _ in range(num_blocks)])
        self.proj_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x)
        for blk in self.blocks:
            h = blk(h)
        return self.proj_out(h)


def _make_tiny_model(seed: int = 7) -> _TinyKreaModel:
    torch.manual_seed(seed)
    return _TinyKreaModel().to(dtype=torch.bfloat16).eval()


def _aqlora_meta(kept: list[str], quantized: list[str]) -> dict:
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


def _export_tiny(tmp_path: Path, *, name: str = "tiny_qtip.safetensors") -> tuple[_TinyKreaModel, Path, dict]:
    model = _make_tiny_model()
    kept = ["blocks.0.attn.wo", "blocks.1.attn.wo"]
    quantized = sorted(
        f"blocks.{i}.{sub}"
        for i in range(2)
        for sub in ("attn.wq", "attn.wk", "attn.wv", "mlp.w1", "mlp.w2")
    )
    out = tmp_path / name
    info = save_qtip_checkpoint(
        model,
        out,
        family="krea2_raw",
        source_sha256="a" * 64,
        qtip_config=QtipConfig(bits=4, L=10),
        kept_bf16_modules=kept,
        quantized_modules=quantized,
        aqlora_metadata=_aqlora_meta(kept, quantized),
    )
    return model, out, info


def _base_config(ckpt_path: Path) -> dict:
    return {
        "model_family": "krea2_raw",
        "pretrained_model_name_or_path": str(ckpt_path),
        "base_compute": "bf16",
        "mixed_precision": "bf16",
        "adaptive_precision": "off",
        "block_swap_transfer_dtype": "bf16",
        "selective_checkpoint": "off",
        "network_module": "networks.lora_anima",
        "gradient_checkpointing": True,
        "torch_compile": False,
        "blocks_to_swap": 0,
        "pipeline_parallel": False,
        "attn_mode": "torch",
    }


def test_qtip_manifest_header_roundtrip_and_tampering(tmp_path: Path):
    _, out, info = _export_tiny(tmp_path)
    assert info["quantized_weights"] == 10
    assert info["kept_bf16_weights"] == 2
    assert inspect_mixed_nf4(out, family="krea2_raw") is None

    manifest = inspect_qtip_checkpoint(out, family="krea2_raw")
    assert manifest is not None
    assert validate_qtip_payload(out, family="krea2_raw", manifest=manifest) is not None

    with safe_open(str(out), framework="pt", device="cpu") as h:
        tensors = {k: h.get_tensor(k) for k in h.keys()}
        meta = dict(h.metadata() or {})

    # 1. Unmarked packed tensors must fail closed
    unmarked = tmp_path / "unmarked.safetensors"
    save_file(tensors, str(unmarked))
    with pytest.raises(ValueError, match="canonical QTIP manifest"):
        inspect_qtip_checkpoint(unmarked, family="krea2_raw")

    # 2. Wrong family mismatch fails closed
    with pytest.raises(ValueError, match="family"):
        inspect_qtip_checkpoint(out, family="anima")

    # 3. Extra tensor key fails closed
    extra_tensors = dict(tensors)
    extra_tensors["stray.weight"] = torch.zeros(4, dtype=torch.bfloat16)
    extra_file = tmp_path / "extra.safetensors"
    save_file(extra_tensors, str(extra_file), metadata=meta)
    with pytest.raises(ValueError, match="mismatch"):
        inspect_qtip_checkpoint(extra_file, family="krea2_raw")

    # 4. Shape tampering fails closed at header inspection
    bad_shape = dict(tensors)
    bad_shape["blocks.0.attn.wq.packed_codes"] = torch.zeros(4, dtype=torch.uint8)
    bad_shape_file = tmp_path / "bad_shape.safetensors"
    save_file(bad_shape, str(bad_shape_file), metadata=meta)
    with pytest.raises(ValueError, match="packed_codes header"):
        inspect_qtip_checkpoint(bad_shape_file, family="krea2_raw")

    # 5. Nonfinite scales fail closed in payload validation
    bad_scales = dict(tensors)
    bad_scales["blocks.0.attn.wq.scales"] = torch.full_like(tensors["blocks.0.attn.wq.scales"], float("nan"))
    bad_scales_file = tmp_path / "bad_scales.safetensors"
    save_file(bad_scales, str(bad_scales_file), metadata=meta)
    with pytest.raises(ValueError, match="nonfinite QTIP scales"):
        validate_qtip_payload(bad_scales_file, family="krea2_raw")

    # 6. Overlapping kept_bf16_modules and quantized modules fail closed
    tampered_manifest = json.loads(meta[QTIP_MANIFEST_KEY])
    tampered_manifest["aqlora"]["kept_bf16_modules"] = sorted(
        tampered_manifest["aqlora"]["kept_bf16_modules"] + ["blocks.0.attn.wq"]
    )
    bad_meta = {QTIP_MANIFEST_KEY: json.dumps(tampered_manifest, sort_keys=True)}
    bad_overlap = tmp_path / "overlap.safetensors"
    save_file(tensors, str(bad_overlap), metadata=bad_meta)
    with pytest.raises(ValueError, match="disjoint"):
        inspect_qtip_checkpoint(bad_overlap, family="krea2_raw")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for QtipTritonLinear")
def test_meta_load_matches_online_qtip_and_trains_lora_cleanly(tmp_path: Path):
    src_model, out, _ = _export_tiny(tmp_path)
    cfg = QtipConfig(bits=4, L=10)
    manifest = inspect_qtip_checkpoint(out, family="krea2_raw")
    assert manifest is not None

    with torch.device("meta"):
        loaded_model = _TinyKreaModel()
    load_qtip_into(loaded_model, out, family="krea2_raw", dtype=torch.bfloat16, device="cuda:0")
    loaded_model.eval()
    assert loaded_model._qtip_family == "krea2_raw"
    assert isinstance(loaded_model.blocks[0].attn.wq, QtipTritonLinear)
    assert type(loaded_model.blocks[0].attn.wo) is nn.Linear

    online_model = _make_tiny_model().requires_grad_(False)
    apply_qtip_aqlora_to_model(
        online_model,
        kept_bf16_modules=manifest["aqlora"]["kept_bf16_modules"],
        quantized_modules=manifest["modules"],
        qtip_config=cfg,
        quant_device="cpu",
        target_device="cuda:0",
        family="krea2_raw",
    )
    online_model.to("cuda:0").eval()

    x = torch.randn(2, 64, 64, device="cuda:0", dtype=torch.bfloat16)
    with torch.no_grad():
        y_loaded = loaded_model(x)
        y_online = online_model(x)
    assert torch.equal(y_loaded, y_online)

    # LoRA target discovery & backward gradient checks
    loaded_model.train().requires_grad_(False)
    lora_cfg = LoRANetworkCfg.from_kwargs(
        {
            **krea2_target_kwargs(),
            "model_family": "krea2_raw",
            "lora_dim": 8,
            "alpha": 4.0,
        },
        network_dim=8,
        network_alpha=4.0,
        neuron_dropout=None,
        module_class=LoRAModule,
    )
    net = LoRANetwork(text_encoders=[], unet=loaded_model, cfg=lora_cfg, multiplier=1.0)
    net.apply_to(text_encoders=[], unet=loaded_model, apply_text_encoder=False, apply_unet=True)
    # 2 SingleStreamBlock * (4 attn + 2 mlp) = 12 Linears / QtipTritonLinears
    assert len(net.unet_loras) == 12
    net.to("cuda:0", dtype=torch.bfloat16)

    q_mod = loaded_model.blocks[0].attn.wq
    codes_before = q_mod.packed_codes.detach().clone()
    scales_before = q_mod.scales.detach().clone()

    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    opt.zero_grad()
    loss = loaded_model(x).square().mean()
    loss.backward()

    for lora in net.unet_loras:
        assert lora.lora_down.weight.grad is not None
        assert lora.lora_up.weight.grad is not None
        assert torch.isfinite(lora.lora_down.weight.grad).all()
        assert torch.isfinite(lora.lora_up.weight.grad).all()
        assert lora.lora_up.weight.grad.count_nonzero().item() > 0

    opt.step()
    assert torch.equal(q_mod.packed_codes, codes_before)
    assert torch.equal(q_mod.scales, scales_before)
    assert q_mod.packed_codes.grad is None
    assert q_mod.scales.grad is None

    # Fail-closed merge / weight_svd contracts
    assert is_mergeable(net) is False
    with pytest.raises(RuntimeError, match="frozen quantized base weights"):
        fuse_weights(net)
    with pytest.raises(RuntimeError, match="frozen quantized base weights"):
        merge_lora_weights(net, [], loaded_model, net.state_dict())
    with pytest.raises(ValueError, match="down_init='weight_svd'"):
        LoRAModule("lora_unet_test", q_mod, lora_dim=4, alpha=2.0, down_init="weight_svd")


def test_qtip_compat_matrix_and_runtime_guards(tmp_path: Path):
    _, out, _ = _export_tiny(tmp_path)
    base = _base_config(out)
    ok_res = check_training_compat(base)
    assert ok_res.ok
    assert check_training_compat(dict(base, blocks_to_swap=4, block_swap_transfer_dtype="bf16")).ok

    # Incompatible combinations must fail closed as hard errors regardless of policy
    bad_cases = [
        {"base_compute": "w8a8_jetfire"},
        {"torch_compile": True},
        {"blocks_to_swap": 4, "block_swap_transfer_dtype": "int8"},
        {"blocks_to_swap": 4, "block_swap_transfer_dtype": "fp8_e4m3"},
        {"mixed_precision": "fp16"},
        {"pipeline_parallel": True},
        {"network_args": ["down_init=weight_svd"]},
        {"network_args": ["use_ortho=true"]},
    ]
    for patch in bad_cases:
        cfg = dict(base, **patch)
        res = check_training_compat(cfg, unverified_policy="allow")
        assert not res.ok, f"Expected hard error for {patch}"
        assert any(issue.code == "qtip_training_contract" for issue in res.errors)

    # Family mismatch preflight error
    wrong_family_res = check_training_compat(dict(base, model_family="anima"))
    assert any(issue.code == "qtip_family_mismatch" for issue in wrong_family_res.errors)

    # Runtime guard
    dummy = nn.Linear(16, 16)
    dummy._qtip_family = "krea2_raw"
    validate_qtip_training(dummy, base)
    with pytest.raises(ValueError, match="QTIP 1MAD training requires"):
        validate_qtip_training(dummy, dict(base, torch_compile=True))


def test_convert_qtip_1mad_cli_and_cache(tmp_path: Path):
    src_model = _make_tiny_model(seed=11)
    src_path = tmp_path / "src_bf16.safetensors"
    save_file(src_model.state_dict(), str(src_path))
    expected_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()

    out_path = tmp_path / "out_qtip_3b.safetensors"
    cache_dir = tmp_path / "cache"
    report_path = tmp_path / "plan.json"

    with mock.patch(
        "scripts.quantization.convert_qtip_1mad._load_source_model",
        side_effect=lambda family, source, dtype: _make_tiny_model(seed=11),
    ):
        res = convert_qtip(
            family="krea2_raw",
            source=src_path,
            output=out_path,
            bits=3,
            L=8,
            aqlora_scope="main-blocks",
            keep_bf16_ratio=0.25,
            alpha_attn=2.0,
            cache_dir=cache_dir,
            report_json=report_path,
            progress_every=0,
        )

    assert out_path.is_file()
    assert report_path.is_file()
    assert res["source_sha256"] == expected_sha
    assert res["qtip_config"]["bits"] == 3
    assert res["qtip_config"]["L"] == 8
    cached_files = list(cache_dir.glob("*.safetensors"))
    assert len(cached_files) == res["quantized_weights"]

    verified = verify_qtip(family="krea2_raw", output=out_path, source=src_path)
    assert verified["quantized_weights"] == res["quantized_weights"]
    assert verified["kept_bf16_weights"] == res["kept_bf16_weights"]


def test_qtip_preflight_surfaces_invalid_and_ignores_stub_checkpoints(tmp_path: Path):
    from web.services.config.preflight_compat import _check_checkpointing_config

    _, out, _ = _export_tiny(tmp_path)
    with safe_open(str(out), framework="pt", device="cpu") as h:
        tensors = {k: h.get_tensor(k) for k in h.keys()}

    unmarked = tmp_path / "unmarked_packed.safetensors"
    save_file(tensors, str(unmarked))

    # 1. Tampered/unmarked QTIP packed checkpoint must surface qtip_invalid_checkpoint
    for policy in ("strict", "warn", "allow"):
        res = check_training_compat(_base_config(unmarked), unverified_policy=policy)
        assert not res.ok
        assert any(
            issue.code == "qtip_invalid_checkpoint"
            and issue.key == "pretrained_model_name_or_path"
            for issue in res.errors
        )

    # 2. Tiny empty/stub .safetensors must NOT falsely trigger qtip_invalid_checkpoint
    stub = tmp_path / "empty_stub.safetensors"
    stub.write_bytes(b"")
    stub_res = check_training_compat(_base_config(stub))
    assert all(issue.code != "qtip_invalid_checkpoint" for issue in stub_res.errors)

    # 3. WebUI preflight_compat surfaces both invalid QTIP and runtime contract violations
    web_invalid: list[tuple[str, str, str]] = []
    _check_checkpointing_config(
        _base_config(unmarked),
        lambda level, key, msg, *_args, **_kwargs: web_invalid.append((level, key, msg)),
    )
    assert any(
        level == "error" and key == "pretrained_model_name_or_path" and "QTIP 1MAD" in msg
        for level, key, msg in web_invalid
    )

    web_contract: list[tuple[str, str, str]] = []
    _check_checkpointing_config(
        dict(_base_config(out), base_compute="nf4"),
        lambda level, key, msg, *_args, **_kwargs: web_contract.append((level, key, msg)),
    )
    assert any(
        level == "error" and key == "base_compute" and "base_compute=bf16" in msg
        for level, key, msg in web_contract
    )
