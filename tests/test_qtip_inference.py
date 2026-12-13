"""CPU and CUDA tests for QTIP 1MAD standalone inference support."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from library.inference.anima_legacy_runner import AnimaLegacyInferenceRunner
from library.inference.family_runner import FamilyInferenceRunner
from library.models.krea2_raw.dit import SingleMMDiTConfig, SingleStreamDiT
from library.models.krea2_raw.family import Krea2TextEmbedding, forward_for_loss as krea2_forward
from library.models.krea2_raw.inference_runner import (
    Krea2InferenceRunner,
    load_krea2_dit_for_inference,
)
from library.models.krea2_raw.lora_targets import krea2_target_kwargs
from library.models.moss_image.dit import MOSSImageTransformer
from library.models.moss_image.inference_runner import MossImageInferenceRunner, _load_moss_dit
from library.models.qwen_image_2_1.family import forward_for_loss as qwen_forward
from library.models.qwen_image_2_1.inference_runner import (
    QwenImage21InferenceRunner,
    load_qwen_image_2_1_dit_for_inference,
)
from library.models.qwen_image_2_1.lora_targets import qwen_image_2_1_target_kwargs
from library.models.z_image.inference_runner import ZImageInferenceRunner, _load_z_image_dit
from library.quantization import (
    QTIP_MANIFEST_KEY,
    QtipConfig,
    QtipTritonLinear,
    load_qtip_into,
    qtip_inference,
    save_qtip_checkpoint,
)
from networks.lora_anima import create_network
from scripts.quantization.convert_qtip_1mad import convert as convert_qtip

FAMILIES = ("krea2_raw", "qwen_image_2_1", "z_image", "moss_image")


def _small_krea2_config() -> SingleMMDiTConfig:
    return SingleMMDiTConfig(
        features=128,
        tdim=64,
        txtdim=64,
        heads=4,
        multiplier=1,
        layers=2,
        patch=2,
        channels=16,
        bias=False,
        theta=1e3,
        kvheads=2,
        txtlayers=2,
        txtheads=4,
        txtkvheads=2,
    )


def _build_small_official_model(family: str) -> tuple[nn.Module, object]:
    if family == "krea2_raw":
        cfg = _small_krea2_config()
        return SingleStreamDiT(cfg).to(torch.bfloat16), cfg
    if family == "z_image":
        from diffusers import ZImageTransformer2DModel

        cfg = dict(
            dim=192,
            n_layers=2,
            n_refiner_layers=1,
            n_heads=12,
            n_kv_heads=12,
            cap_feat_dim=2560,
            axes_dims=[4, 6, 6],
            axes_lens=[64, 64, 64],
        )
        return ZImageTransformer2DModel(**cfg).to(torch.bfloat16), cfg
    if family == "qwen_image_2_1":
        from diffusers import QwenImage21Transformer2DModel

        cfg = dict(
            num_layers=2,
            num_attention_heads=1,
            attention_head_dim=128,
            context_in_dim=4096,
            mlp_ratio=1,
        )
        return QwenImage21Transformer2DModel(**cfg).to(torch.bfloat16), cfg
    if family == "moss_image":
        cfg = dict(
            dim=64,
            ffn_dim=128,
            num_heads=1,
            num_layers=2,
            text_dim=64,
            freq_dim=64,
            latent_channels=128,
        )
        return MOSSImageTransformer(**cfg).to(torch.bfloat16), cfg
    raise AssertionError(f"Unexpected family: {family}")


def _write_sharded_diffusers_dir(root: Path, model: nn.Module, cfg: dict) -> Path:
    comp_dir = root / "transformer"
    comp_dir.mkdir(parents=True, exist_ok=True)
    (comp_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    state = dict(model.state_dict())
    keys = sorted(state)
    mid = max(1, len(keys) // 2)
    shard1 = {k: state[k] for k in keys[:mid]}
    shard2 = {k: state[k] for k in keys[mid:]}
    save_file(shard1, str(comp_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(comp_dir / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (comp_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return root


def _export_small_family_qtip(tmp_path: Path, family: str) -> tuple[nn.Module, object, Path]:
    src_model, cfg = _build_small_official_model(family)
    if family == "moss_image":
        source = _write_sharded_diffusers_dir(tmp_path / f"{family}_src", src_model, cfg)
    else:
        source = tmp_path / f"{family}_src.safetensors"
        save_file(src_model.state_dict(), str(source))
    out_path = tmp_path / f"{family}_qtip.safetensors"
    with mock.patch(
        "scripts.quantization.convert_qtip_1mad._load_source_model",
        return_value=src_model,
    ):
        convert_qtip(
            family=family,
            source=source,
            output=out_path,
            bits=4,
            L=10,
            aqlora_scope="main-blocks",
            keep_bf16_ratio=0.15,
            alpha_attn=2.0,
            progress_every=0,
        )
    return src_model, cfg, out_path


class _TinyQtipBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj_q = nn.Linear(64, 64, bias=False)
        self.proj_o = nn.Linear(64, 64, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_o(self.proj_q(x))


def _export_tiny_qtip(tmp_path: Path, *, family: str = "krea2_raw", name: str = "tiny.safetensors") -> Path:
    torch.manual_seed(7)
    model = _TinyQtipBlock().to(torch.bfloat16).eval()
    kept = ["proj_o"]
    quantized = ["proj_q"]
    out = tmp_path / name
    save_qtip_checkpoint(
        model,
        out,
        family=family,
        source_sha256="a" * 64,
        qtip_config=QtipConfig(bits=4, L=10),
        kept_bf16_modules=kept,
        quantized_modules=quantized,
        aqlora_metadata={
            "scope": "main-blocks",
            "metric": "rel_l2",
            "budget_mode": "param_ratio",
            "keep_bf16_ratio": 0.5,
            "alpha_attn": 2.0,
            "score_quant_format": "nf4",
            "candidate_count": 2,
            "kept_bf16_count": 1,
            "quantized_count": 1,
            "kept_bf16_modules": kept,
        },
    )
    return out


def _runner_for(family: str):
    if family == "krea2_raw":
        return Krea2InferenceRunner
    if family == "qwen_image_2_1":
        return QwenImage21InferenceRunner
    if family == "z_image":
        return ZImageInferenceRunner
    if family == "moss_image":
        return MossImageInferenceRunner
    if family == "anima":
        return AnimaLegacyInferenceRunner
    raise AssertionError(family)


def _valid_runner_args(family: str, dit_path: Path | None, **overrides) -> SimpleNamespace:
    values = {
        "dit": str(dit_path) if dit_path is not None else None,
        "sampler": "euler",
        "image_size": [64, 64],
        "infer_steps": 10,
        "lora_weight": None,
        "runtime_dtype": "bf16",
        "text_encoder_dtype": "bf16",
        "device": "cpu",
        "text_encoder": "text-encoder",
        "text_encoder_cpu": True,
        "moss_te_quantization": "bf16",
        "qwen_image_2_1_task": "t2i" if family == "qwen_image_2_1" else None,
        "reference_image": None,
        "reference_images": None,
        "compile": False,
        "compile_blocks": False,
        "nf4": False,
        "nf4_path": None,
        "blocks_to_swap": 0,
        "flow_shift": 3.0 if family in {"krea2_raw", "qwen_image_2_1"} else None,
        "smc_cfg": False,
        "smc_cfg_lambda": 5.0,
        "smc_cfg_alpha": 0.2,
        "cns": None,
        "cns_strength": 1.0,
        "attn_mode": "torch",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_real_qtip_checkpoints_accepted_and_cross_family_or_anima_rejected(tmp_path: Path):
    by_family = {fam: _export_tiny_qtip(tmp_path, family=fam, name=f"{fam}.safetensors") for fam in FAMILIES}
    for fam, ckpt in by_family.items():
        runner = _runner_for(fam)
        runner.validate(_valid_runner_args(fam, ckpt), mode="single")

        for other in FAMILIES:
            if other == fam:
                continue
            with pytest.raises(ValueError, match="belongs to family"):
                _runner_for(other).validate(_valid_runner_args(other, ckpt), mode="single")

        with pytest.raises(ValueError, match="does not support QTIP"):
            AnimaLegacyInferenceRunner.validate(_valid_runner_args("anima", ckpt), mode="single")

    # Spoofed family="anima" QTIP manifest must also fail closed
    from library.quantization.aqlora import aqlora_allowed_scopes

    with safe_open(str(by_family["krea2_raw"]), framework="pt", device="cpu") as handle:
        tensors = {k: handle.get_tensor(k) for k in handle.keys()}
        manifest = json.loads((handle.metadata() or {})[QTIP_MANIFEST_KEY])
    manifest["family"] = "anima"
    manifest["aqlora"]["scope"] = aqlora_allowed_scopes("anima")[0]
    spoofed = tmp_path / "spoofed_anima.safetensors"
    save_file(tensors, str(spoofed), metadata={QTIP_MANIFEST_KEY: json.dumps(manifest, sort_keys=True)})
    with pytest.raises(ValueError, match="does not support QTIP"):
        AnimaLegacyInferenceRunner.validate(_valid_runner_args("anima", spoofed), mode="single")


@pytest.mark.parametrize("family", FAMILIES)
def test_tampered_and_unmarked_qtip_fail_closed_before_loading(tmp_path: Path, family: str):
    ckpt = _export_tiny_qtip(tmp_path, family=family, name=f"{family}_good.safetensors")
    with safe_open(str(ckpt), framework="pt", device="cpu") as handle:
        tensors = {k: handle.get_tensor(k) for k in handle.keys()}
        meta = dict(handle.metadata() or {})

    unmarked = tmp_path / f"{family}_unmarked.safetensors"
    save_file(tensors, str(unmarked))

    bad_shape = dict(tensors)
    bad_shape["proj_q.packed_codes"] = torch.zeros(4, dtype=torch.uint8)
    tampered = tmp_path / f"{family}_tampered.safetensors"
    save_file(bad_shape, str(tampered), metadata=meta)

    runner = _runner_for(family)
    for bad_path in (unmarked, tampered):
        with pytest.raises(ValueError, match="Invalid QTIP"):
            runner.validate(_valid_runner_args(family, bad_path), mode="single")


@pytest.mark.parametrize(
    "option,value",
    [
        ("runtime_dtype", "fp16"),
        ("runtime_dtype", "fp32"),
        ("dit_weight_dtype", torch.float16),
        ("dtype", torch.float32),
        ("base_compute", "fp16"),
        ("compile", True),
        ("compile_blocks", True),
        ("nf4", True),
        ("nf4_path", "weights.safetensors"),
        ("blocks_to_swap", 1),
    ],
)
@pytest.mark.parametrize("family", FAMILIES)
def test_conflicting_runtime_options_rejected_across_families(tmp_path: Path, family: str, option: str, value):
    ckpt = _export_tiny_qtip(tmp_path, family=family, name=f"{family}.safetensors")
    runner = _runner_for(family)
    with pytest.raises((ValueError, SystemExit)):
        runner.validate(_valid_runner_args(family, ckpt, **{option: value}), mode="single")


def test_non_qtip_and_missing_files_are_ignored(tmp_path: Path):
    assert qtip_inference.inspect_qtip_inference_checkpoint(None) == (None, None)
    assert qtip_inference.inspect_qtip_inference_checkpoint(tmp_path / "missing.safetensors") == (None, None)
    plain = tmp_path / "plain.safetensors"
    plain.write_bytes(b"small")
    assert qtip_inference.inspect_qtip_inference_checkpoint(plain) == (None, None)
    normal = tmp_path / "normal.safetensors"
    save_file({"weight": torch.zeros(2, 2, dtype=torch.bfloat16)}, str(normal))
    assert qtip_inference.inspect_qtip_inference_checkpoint(normal) == (None, None)


def test_summary_and_non_qtip(caplog):
    model = torch.nn.Linear(2, 2)
    assert qtip_inference.log_qtip_inference_summary(model) is None
    model._qtip_family = "z_image"
    model._qtip_config = type("Config", (), {"bits": 4, "L": 10})()
    model._qtip_aqlora = {"quantized_count": 3, "kept_bf16_count": 2}
    with caplog.at_level(logging.INFO):
        summary = qtip_inference.log_qtip_inference_summary(model)
    assert summary == {
        "family": "z_image",
        "bits": 4,
        "L": 10,
        "quantized": 3,
        "kept_bf16": 2,
    }
    assert "[qtip][inference] family=z_image bits=4 L=10 quantized=3 kept_bf16=2" in caplog.text


def test_cpu_load_apply_and_release_preserve_fp32_scales(tmp_path: Path):
    ckpt = _export_tiny_qtip(tmp_path, family="krea2_raw", name="apply_test.safetensors")
    with torch.device("meta"):
        model = _TinyQtipBlock()
    load_qtip_into(model, ckpt, family="krea2_raw", dtype=torch.bfloat16, device="cpu")
    assert isinstance(model.proj_q, QtipTritonLinear)
    assert model.proj_q.scales.dtype == torch.float32
    assert model.proj_q.compute_dtype == torch.bfloat16

    model.to(dtype=torch.bfloat16)
    assert model.proj_q.scales.dtype == torch.float32
    assert model.proj_q.compute_dtype == torch.bfloat16

    runtime = FamilyInferenceRunner("krea2_raw", torch.device("cpu"), cleanup=lambda _dev: None)
    runtime.release(model)
    assert model.proj_q.scales.dtype == torch.float32
    assert model.proj_q.packed_codes.device.type == "cpu"


def _forward_small(model: nn.Module, family: str, device: str) -> torch.Tensor:
    if family == "krea2_raw":
        latents = torch.randn(1, 16, 1, 4, 4, device=device, dtype=torch.bfloat16)
        txt = Krea2TextEmbedding(
            hiddens=torch.randn(1, 3, 2, 64, device=device, dtype=torch.bfloat16),
            mask=torch.ones(1, 3, device=device, dtype=torch.bool),
        )
        t = torch.tensor([0.5], device=device, dtype=torch.bfloat16)
        return krea2_forward(model, latents, txt, t)
    if family == "z_image":
        x = torch.randn(16, 1, 4, 4, device=device, dtype=torch.bfloat16)
        cap = torch.randn(3, 2560, device=device, dtype=torch.bfloat16)
        t = torch.tensor([0.5], device=device, dtype=torch.bfloat16)
        return model(x=[x], t=t, cap_feats=[cap]).sample[0]
    if family == "qwen_image_2_1":
        x = torch.randn(1, 64, 2, 2, device=device, dtype=torch.bfloat16)
        txt = torch.randn(1, 3, 4096, device=device, dtype=torch.bfloat16)
        mask = torch.ones(1, 3, device=device, dtype=torch.bool)
        t = torch.tensor([0.5], device=device, dtype=torch.bfloat16)
        return qwen_forward(model, x, txt, mask, t)
    if family == "moss_image":
        z = torch.randn(1, 128, 2, 3, device=device, dtype=torch.bfloat16)
        txt = torch.randn(1, 4, 64, device=device, dtype=torch.bfloat16)
        mask = torch.tensor([[1, 1, 1, 0]], device=device, dtype=torch.bool)
        times = torch.tensor([123.25], device=device, dtype=torch.float32)
        return model(z, times, txt, mask).sample
    raise AssertionError(family)


def _load_via_inference_runner(family: str, qtip_path: Path, cfg, device: torch.device, *, lora_path: Path | None = None):
    args = _valid_runner_args(
        family,
        qtip_path,
        device=str(device),
        lora_weight=[str(lora_path)] if lora_path is not None else None,
        lora_multiplier=1.0,
    )
    _runner_for(family).validate(args, mode="single")
    if family == "krea2_raw":
        with mock.patch.object(SingleMMDiTConfig, "krea2_raw", return_value=cfg):
            dit, net = load_krea2_dit_for_inference(args, device, torch.bfloat16)
            return dit, net
    if family == "qwen_image_2_1":
        from diffusers import QwenImage21Transformer2DModel

        with mock.patch(
            "diffusers.QwenImage21Transformer2DModel",
            lambda: QwenImage21Transformer2DModel(**cfg),
        ):
            dit, net = load_qwen_image_2_1_dit_for_inference(args, device, torch.bfloat16)
            return dit, net
    if family == "z_image":
        from diffusers import ZImageTransformer2DModel

        with mock.patch.object(ZImageTransformer2DModel, "load_config", return_value=cfg):
            return _load_z_image_dit(args, torch.bfloat16, device), None
    if family == "moss_image":
        with mock.patch(
            "library.models.moss_image.inference_runner.load_moss_transformer",
            side_effect=lambda path, *, dtype, device: __import__(
                "library.models.moss_image.weights", fromlist=["load_moss_transformer"]
            ).load_moss_transformer(path, dtype=dtype, device=device, config=cfg),
        ):
            return _load_moss_dit(args, torch.bfloat16, device), None
    raise AssertionError(family)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for QTIP Triton inference")
@pytest.mark.parametrize("family", FAMILIES)
def test_qtip_inference_runner_load_forward_and_release_cuda(tmp_path: Path, caplog, family: str):
    torch.manual_seed(23)
    _, cfg, qtip_path = _export_small_family_qtip(tmp_path, family)
    device = torch.device("cuda:0")

    with caplog.at_level(logging.INFO):
        dit, _ = _load_via_inference_runner(family, qtip_path, cfg, device)

    assert getattr(dit, "_qtip_family", None) == family
    assert f"[qtip][inference] family={family}" in caplog.text
    qtip_mods = [m for m in dit.modules() if isinstance(m, QtipTritonLinear)]
    assert qtip_mods
    for mod in qtip_mods:
        assert mod.packed_codes.device.type == "cuda"
        assert mod.scales.device.type == "cuda"
        assert mod.scales.dtype == torch.float32
        assert mod.compute_dtype == torch.bfloat16

    with torch.inference_mode():
        out = _forward_small(dit, family, str(device))
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    runtime = FamilyInferenceRunner(family, device)
    runtime.release(dit)
    for mod in qtip_mods:
        assert mod.packed_codes.device.type == "cpu"
        assert mod.scales.device.type == "cpu"
        assert mod.scales.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for QTIP Triton inference")
@pytest.mark.parametrize("family", ["krea2_raw", "qwen_image_2_1"])
def test_qtip_inference_lora_attach_cuda(tmp_path: Path, family: str):
    torch.manual_seed(31)
    src_model, cfg, qtip_path = _export_small_family_qtip(tmp_path, family)
    kwargs = krea2_target_kwargs() if family == "krea2_raw" else qwen_image_2_1_target_kwargs()
    net = create_network(
        multiplier=1.0,
        network_dim=4,
        network_alpha=4.0,
        vae=None,
        text_encoders=[],
        unet=src_model,
        model_family=family,
        **kwargs,
    )
    net.apply_to([], src_model, apply_text_encoder=False, apply_unet=True)
    with torch.no_grad():
        for param in net.parameters():
            param.fill_(0.05)
    lora_path = tmp_path / f"{family}_lora.safetensors"
    net.save_weights(str(lora_path), torch.bfloat16, metadata={})

    device = torch.device("cuda:0")
    dit_base, _ = _load_via_inference_runner(family, qtip_path, cfg, device)
    torch.manual_seed(99)
    with torch.inference_mode():
        base_out = _forward_small(dit_base, family, str(device)).detach().clone()
    FamilyInferenceRunner(family, device).release(dit_base)
    del dit_base

    dit_lora, attached_net = _load_via_inference_runner(family, qtip_path, cfg, device, lora_path=lora_path)
    assert attached_net is not None
    torch.manual_seed(99)
    with torch.inference_mode():
        lora_out = _forward_small(dit_lora, family, str(device))
    assert lora_out.dtype == torch.bfloat16
    assert torch.isfinite(lora_out).all()
    assert not torch.equal(base_out, lora_out)
    FamilyInferenceRunner(family, device).release((dit_lora, attached_net))
