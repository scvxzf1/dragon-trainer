"""Multi-family QTIP 1MAD M2.3-B tests (z_image, qwen_image_2_1, moss_image + fail-closed guards)."""
from __future__ import annotations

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

from library.models.moss_image.lora_targets import moss_image_target_kwargs
from library.models.qwen_image_2_1.lora_targets import qwen_image_2_1_target_kwargs
from library.models.z_image.lora_targets import z_image_target_kwargs
from library.quantization import (
    QtipConfig,
    QtipTritonLinear,
    apply_qtip_aqlora_to_model,
    inspect_qtip_checkpoint,
)
from library.quantization.policy import qtip_candidate_paths
from library.quantization.training import validate_qtip_training
from library.training.compat_matrix import check_training_compat
from networks.lora_anima.config import LoRANetworkCfg
from networks.lora_anima.merge import fuse_weights, is_mergeable
from networks.lora_anima.network import LoRANetwork
from networks.lora_modules.lora import LoRAModule
from scripts.quantization.convert_qtip_1mad import convert as convert_qtip, verify as verify_qtip
from tests.web_config_test_support import _write_selected_checkpoint_preflight_config
from web.services import config_service


def _build_small_official_model(family: str) -> tuple[nn.Module, dict]:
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
        from library.models.moss_image.dit import MOSSImageTransformer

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


def _forward_small(model: nn.Module, family: str, device: str):
    if family == "z_image":
        x = torch.randn(16, 1, 4, 4, device=device, dtype=torch.bfloat16)
        cap = torch.randn(3, 2560, device=device, dtype=torch.bfloat16)
        t = torch.tensor([0.5], device=device, dtype=torch.bfloat16)
        return lambda m: m(x=[x], t=t, cap_feats=[cap]).sample[0]
    if family == "qwen_image_2_1":
        from library.models.qwen_image_2_1.family import forward_for_loss

        x = torch.randn(1, 64, 2, 2, device=device, dtype=torch.bfloat16)
        txt = torch.randn(1, 3, 4096, device=device, dtype=torch.bfloat16)
        mask = torch.ones(1, 3, device=device, dtype=torch.bool)
        t = torch.tensor([0.5], device=device, dtype=torch.bfloat16)
        return lambda m: forward_for_loss(m, x, txt, mask, t)
    z = torch.randn(1, 128, 2, 3, device=device, dtype=torch.bfloat16)
    txt = torch.randn(1, 4, 64, device=device, dtype=torch.bfloat16)
    mask = torch.tensor([[1, 1, 1, 0]], device=device, dtype=torch.bool)
    times = torch.tensor([123.25], device=device, dtype=torch.float32)
    return lambda m: m(z, times, txt, mask).sample


def _target_kwargs(family: str) -> dict:
    if family == "z_image":
        return z_image_target_kwargs()
    if family == "qwen_image_2_1":
        return qwen_image_2_1_target_kwargs()
    return moss_image_target_kwargs()


def _load_qtip_via_family_loader(family: str, qtip_path: Path, cfg: dict, device: str) -> nn.Module:
    if family == "z_image":
        from diffusers import ZImageTransformer2DModel
        from library.models.z_image.weights import load_z_image_transformer

        with mock.patch.object(ZImageTransformer2DModel, "load_config", return_value=cfg):
            return load_z_image_transformer(str(qtip_path), dtype=torch.bfloat16, device=device)
    if family == "qwen_image_2_1":
        from diffusers import QwenImage21Transformer2DModel
        from library.models.qwen_image_2_1.weights import load_qwen_image_2_1_transformer

        with mock.patch(
            "diffusers.QwenImage21Transformer2DModel",
            lambda: QwenImage21Transformer2DModel(**cfg),
        ):
            return load_qwen_image_2_1_transformer(str(qtip_path), dtype=torch.bfloat16, device=device)
    from library.models.moss_image.weights import load_moss_transformer

    return load_moss_transformer(qtip_path, dtype=torch.bfloat16, device=device, config=cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for QTIP Triton kernels")
@pytest.mark.parametrize("family", ["z_image", "qwen_image_2_1", "moss_image"])
def test_qtip_multi_family_export_load_parity_and_lora_cuda(family: str, tmp_path: Path):
    torch.manual_seed(17)
    src_model, cfg = _build_small_official_model(family)
    if family == "moss_image":
        source = _write_sharded_diffusers_dir(tmp_path / "moss_src", src_model, cfg)
    else:
        source = tmp_path / f"{family}_src.safetensors"
        save_file(src_model.state_dict(), str(source))

    out_path = tmp_path / f"{family}_qtip_4b.safetensors"
    with mock.patch(
        "scripts.quantization.convert_qtip_1mad._load_source_model",
        return_value=src_model,
    ):
        result = convert_qtip(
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

    assert out_path.is_file()
    verified = verify_qtip(family=family, output=out_path, source=source)
    assert verified["quantized_weights"] == result["quantized_weights"] > 0

    loaded = _load_qtip_via_family_loader(family, out_path, cfg, device="cuda:0")
    loaded.requires_grad_(False)
    assert getattr(loaded, "_qtip_family", None) == family
    assert all(
        t.device.type != "meta"
        for t in loaded.state_dict().values()
        if isinstance(t, torch.Tensor)
    )
    qtip_mods = {n for n, m in loaded.named_modules() if isinstance(m, QtipTritonLinear)}
    assert len(qtip_mods) == result["quantized_weights"]

    # Bit-exact parity vs online QTIP replacement on CUDA
    online_model, _ = _build_small_official_model(family)
    online_model.load_state_dict(src_model.state_dict())
    online_model = online_model.to("cuda:0", dtype=torch.bfloat16).requires_grad_(False)
    apply_qtip_aqlora_to_model(
        online_model,
        kept_bf16_modules=verified["aqlora"]["kept_bf16_modules"],
        quantized_modules=sorted(qtip_mods),
        qtip_config=QtipConfig(bits=4, L=10),
        quant_device="cpu",
        target_device="cuda:0",
        family=family,
    )

    loaded.eval()
    online_model.eval()
    runner = _forward_small(loaded, family, "cuda:0")
    with torch.no_grad():
        out_disk = runner(loaded)
        out_online = runner(online_model)
    torch.testing.assert_close(out_disk, out_online, rtol=0, atol=0)

    # Real family LoRA targeting, CUDA backward, frozen base invariance & merge refusal
    loaded.train()
    lora_cfg = LoRANetworkCfg.from_kwargs(
        {
            **_target_kwargs(family),
            "model_family": family,
            "lora_dim": 4,
            "alpha": 2.0,
        },
        network_dim=4,
        network_alpha=2.0,
        neuron_dropout=None,
        module_class=LoRAModule,
    )
    net = LoRANetwork(text_encoders=[], unet=loaded, cfg=lora_cfg, multiplier=1.0)
    net.apply_to(text_encoders=[], unet=loaded, apply_text_encoder=False, apply_unet=True)
    assert len(net.unet_loras) > 0
    net.to("cuda:0", dtype=torch.bfloat16)

    sample_qtip = next(m for m in loaded.modules() if isinstance(m, QtipTritonLinear))
    codes_before = sample_qtip.packed_codes.detach().clone()
    scales_before = sample_qtip.scales.detach().clone()

    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    opt.zero_grad()
    loss = runner(loaded).float().square().mean()
    loss.backward()
    for lora in net.unet_loras:
        assert lora.lora_down.weight.grad is not None
        assert lora.lora_up.weight.grad is not None
        assert torch.isfinite(lora.lora_down.weight.grad).all()
        assert torch.isfinite(lora.lora_up.weight.grad).all()
        assert lora.lora_up.weight.grad.count_nonzero().item() > 0
    opt.step()
    assert torch.equal(sample_qtip.packed_codes, codes_before)
    assert torch.equal(sample_qtip.scales, scales_before)
    assert is_mergeable(net) is False
    with pytest.raises(RuntimeError, match="frozen quantized base weights"):
        fuse_weights(net)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MOSS Triton fusion")
def test_moss_qtip_with_triton_fusion_cuda(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MOSS_TRITON_FUSION", "1")
    torch.manual_seed(29)
    src_model, cfg = _build_small_official_model("moss_image")
    source = _write_sharded_diffusers_dir(tmp_path / "moss_fusion_src", src_model, cfg)
    out_path = tmp_path / "moss_fusion_qtip.safetensors"
    with mock.patch(
        "scripts.quantization.convert_qtip_1mad._load_source_model",
        return_value=src_model,
    ):
        convert_qtip(
            family="moss_image",
            source=source,
            output=out_path,
            bits=4,
            L=10,
            keep_bf16_ratio=0.15,
            progress_every=0,
        )
    loaded = _load_qtip_via_family_loader("moss_image", out_path, cfg, device="cuda:0")
    loaded.train().requires_grad_(False)
    lora_cfg = LoRANetworkCfg.from_kwargs(
        {
            **moss_image_target_kwargs(),
            "model_family": "moss_image",
            "lora_dim": 4,
            "alpha": 2.0,
        },
        network_dim=4,
        network_alpha=2.0,
        neuron_dropout=None,
        module_class=LoRAModule,
    )
    net = LoRANetwork(text_encoders=[], unet=loaded, cfg=lora_cfg, multiplier=1.0)
    net.apply_to(text_encoders=[], unet=loaded, apply_text_encoder=False, apply_unet=True)
    net.to("cuda:0", dtype=torch.bfloat16)
    loss = _forward_small(loaded, "moss_image", "cuda:0")(loaded).float().square().mean()
    loss.backward()
    assert any(lora.lora_up.weight.grad.count_nonzero().item() > 0 for lora in net.unet_loras)


def test_qtip_z_image_diffusers_directory_export_and_verify(tmp_path: Path):
    src_model, cfg = _build_small_official_model("z_image")
    source = _write_sharded_diffusers_dir(tmp_path / "z_img_dir", src_model, cfg)
    out_path = tmp_path / "z_img_qtip.safetensors"
    with mock.patch(
        "scripts.quantization.convert_qtip_1mad._load_source_model",
        return_value=src_model,
    ):
        res = convert_qtip(
            family="z_image",
            source=source,
            output=out_path,
            bits=3,
            L=8,
            keep_bf16_ratio=0.15,
            progress_every=0,
        )
    assert res["qtip_config"]["bits"] == 3
    verified = verify_qtip(family="z_image", output=out_path, source=source)
    assert verified["family"] == "z_image"
    assert qtip_candidate_paths(src_model, "z_image", scope="main-blocks")


def test_qtip_multi_family_guards_and_anima_fail_closed(tmp_path: Path):
    src_model, cfg = _build_small_official_model("qwen_image_2_1")
    src_file = tmp_path / "qwen_src.safetensors"
    save_file(src_model.state_dict(), str(src_file))
    qwen_out = tmp_path / "qwen_qtip.safetensors"
    with mock.patch(
        "scripts.quantization.convert_qtip_1mad._load_source_model",
        return_value=src_model,
    ):
        convert_qtip(
            family="qwen_image_2_1",
            source=src_file,
            output=qwen_out,
            bits=4,
            L=10,
            keep_bf16_ratio=0.15,
            progress_every=0,
        )

    base = {
        "model_family": "qwen_image_2_1",
        "pretrained_model_name_or_path": str(qwen_out),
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
    assert check_training_compat(base).ok

    # Qwen-specific incompatible training modes must remain hard errors under allow
    for bad in (
        {"qwen_fused_projections": "all"},
        {"qwen_saved_projection_blocks": 4},
        {"qwen_segmented_training": True},
        {"qwen_nf4_compile_experiment": True},
    ):
        res = check_training_compat(dict(base, **bad), unverified_policy="allow")
        assert not res.ok
        assert any(issue.code == "qtip_training_contract" for issue in res.errors)

    # Preview KV cache refuses QTIP Qwen checkpoints
    from library.models.qwen_image_2_1.family import forward_for_loss
    from library.models.qwen_image_2_1.preview_kv import supports_preview_kv

    qwen_loaded = _load_qtip_via_family_loader("qwen_image_2_1", qwen_out, cfg, device="cpu")
    qwen_loaded.eval()
    assert supports_preview_kv(qwen_loaded, forward_for_loss) is False
    with pytest.raises(ValueError, match="qwen_fused_projections=off"):
        validate_qtip_training(qwen_loaded, dict(base, qwen_fused_projections="mlp"))

    # Anima remains fail-closed even if manifest family is spoofed to anima
    with safe_open(str(qwen_out), framework="pt", device="cpu") as h:
        tensors = {k: h.get_tensor(k) for k in h.keys()}
        manifest = json.loads((h.metadata() or {})["diffusion.qtip_1mad.manifest"])
    manifest["family"] = "anima"
    manifest["aqlora"]["scope"] = "main-mlp"
    anima_spoof = tmp_path / "anima_spoof.safetensors"
    save_file(tensors, str(anima_spoof), metadata={"diffusion.qtip_1mad.manifest": json.dumps(manifest)})
    anima_res = check_training_compat(dict(base, model_family="anima", pretrained_model_name_or_path=str(anima_spoof)))
    assert any(issue.code == "qtip_unsupported_family" for issue in anima_res.errors)

    with pytest.raises(ValueError, match="Unsupported QTIP"):
        convert_qtip(family="anima", source=src_file, output=tmp_path / "anima.safetensors")


def test_qtip_webui_preflight_z_image_and_moss_image(tmp_path: Path, monkeypatch):
    _write_selected_checkpoint_preflight_config(tmp_path, monkeypatch, [])
    configs = tmp_path / "configs"

    # Export valid QTIP checkpoints for z_image and moss_image
    z_model, _ = _build_small_official_model("z_image")
    z_src = tmp_path / "z_src.safetensors"
    save_file(z_model.state_dict(), str(z_src))
    z_qtip = tmp_path / "models" / "z_qtip.safetensors"
    with mock.patch("scripts.quantization.convert_qtip_1mad._load_source_model", return_value=z_model):
        convert_qtip(family="z_image", source=z_src, output=z_qtip, keep_bf16_ratio=0.15, progress_every=0)

    moss_model, moss_cfg = _build_small_official_model("moss_image")
    moss_src = _write_sharded_diffusers_dir(tmp_path / "moss_dir_src", moss_model, moss_cfg)
    moss_qtip = tmp_path / "models" / "moss_qtip.safetensors"
    with mock.patch("scripts.quantization.convert_qtip_1mad._load_source_model", return_value=moss_model):
        convert_qtip(family="moss_image", source=moss_src, output=moss_qtip, keep_bf16_ratio=0.15, progress_every=0)

    # Dummy TE / VAE / tokenizer fixtures
    for fam_dir in ("z", "moss"):
        base_dir = tmp_path / "models" / fam_dir
        for comp in ("text_encoder", "vae"):
            d = base_dir / comp
            d.mkdir(parents=True, exist_ok=True)
            (d / "config.json").write_text("{}", encoding="utf-8")
            (d / "model.safetensors").write_bytes(b"weights")
        tok = base_dir / "tokenizer"
        tok.mkdir(parents=True, exist_ok=True)
        (tok / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (tok / "tokenizer.json").write_text("{}", encoding="utf-8")

    def _run_preflight(family: str, dit_rel: str, asset_dir: str) -> dict:
        (configs / "imported" / "selected.toml").write_text(
            "\n".join(
                [
                    f'model_family = "{family}"',
                    'source_image_dir = "image_dataset/selected"',
                    f'pretrained_model_name_or_path = "{dit_rel}"',
                    f'qwen3 = "models/{asset_dir}/text_encoder"',
                    f'vae = "models/{asset_dir}/vae"',
                    'moss_te_quantization = "bf16"',
                    'output_name = "qtip-preflight-test"',
                    'network_module = "networks.lora_anima"',
                    "network_train_unet_only = true",
                    "gradient_checkpointing = true",
                    "use_vae_cache = true",
                    "use_text_cache = true",
                    'mixed_precision = "bf16"',
                    'base_compute = "bf16"',
                    'attn_mode = "torch"',
                    'selective_checkpoint = "off"',
                    'timestep_sampling = "uniform"',
                    'weighting_scheme = "none"',
                    'loss_type = "l2"',
                    'sample_sampler = "euler"',
                    "caption_dropout_rate = 0.0",
                    "max_train_steps = 1",
                ]
            ),
            encoding="utf-8",
        )
        return config_service.preflight_training_config(
            "lora", "default", "imported", config_file="configs/imported/selected.toml",
        )

    z_res = _run_preflight("z_image", "models/z_qtip.safetensors", "z")
    z_checks = {item["key"]: item for item in z_res["checks"]}
    assert z_checks["pretrained_model_name_or_path"]["level"] == "ok"
    assert "QTIP 1MAD" in z_checks["pretrained_model_name_or_path"]["message"]

    moss_res = _run_preflight("moss_image", "models/moss_qtip.safetensors", "moss")
    moss_checks = {item["key"]: item for item in moss_res["checks"]}
    assert moss_checks["pretrained_model_name_or_path"]["level"] == "ok"
    assert "QTIP 1MAD" in moss_checks["pretrained_model_name_or_path"]["message"]
    assert moss_res["ok"] is True

    # Tampered QTIP checkpoint surfaces qtip_invalid_checkpoint cleanly without validator noise
    with safe_open(str(z_qtip), framework="pt", device="cpu") as h:
        tampered_tensors = {k: h.get_tensor(k) for k in h.keys()}
    bad_qtip = tmp_path / "models" / "bad_qtip.safetensors"
    save_file(tampered_tensors, str(bad_qtip))
    bad_res = _run_preflight("z_image", "models/bad_qtip.safetensors", "z")
    assert bad_res["ok"] is False
    bad_msgs = [e["message"] for e in bad_res["errors"] if e["key"] == "pretrained_model_name_or_path"]
    assert any("QTIP" in m for m in bad_msgs)
    assert not any("单文件格式不兼容" in m for m in bad_msgs)
