"""CPU checks for CLI dispatch, HIGGS replacement and canonical NF4 caching."""
from __future__ import annotations

import math

import pytest
import torch
from safetensors import safe_open

from library.models.krea2_raw.dit import SingleMMDiTConfig, SingleStreamDiT
from library.quantization import STATE_KEYS, inspect_mixed_nf4, load_mixed_nf4_into
from library.quantization.hybrid_codecs import dequantize_higgs_cpu, quantize_higgs_cpu
from scripts.quantization import probe_krea2_hybrid_ab as probe


def _tiny_krea2() -> SingleStreamDiT:
    return SingleStreamDiT(SingleMMDiTConfig(
        features=64, tdim=64, txtdim=64, heads=4, multiplier=2, layers=2,
        patch=2, channels=16, txtlayers=1, txtheads=4, txtkvheads=4,
    )).bfloat16()


@pytest.mark.parametrize(("name", "format_name", "alpha", "swap", "trains"), [
    ("bf16_oracle", "bf16", None, 20, False),
    ("nf4_aqlora_alpha1", "nf4", 1.0, 0, True),
    ("nf4_aqlora_alpha2", "nf4", 2.0, 0, True),
    ("higgs_weff_alpha1", "higgs_2d4b", 1.0, 20, False),
    ("higgs_weff_alpha2", "higgs_2d4b", 2.0, 20, False),
])
def test_arm_dispatch_and_cli_defaults(tmp_path, name, format_name, alpha, swap, trains):
    args = probe.parse_args(["--arm", name, "--run-dir", str(tmp_path)])
    arm = probe.ARMS[args.arm]
    assert (arm.quant_format, args.alpha_attn, arm.blocks_to_swap, arm.trains) == (format_name, alpha, swap, trains)
    assert args.run_dir == tmp_path
    assert args.source.name == "krea2_raw_bf16.safetensors"
    assert args.dataset_dir.parts[-2:] == ("post_image_dataset", "lora")
    assert (args.scope, args.keep_bf16_ratio, args.budget_mode) == ("main-blocks", 0.15, "param_ratio")
    assert (args.steps, args.warmup_steps, args.lora_dim, args.lora_alpha, args.lr) == (10, 2, 16, 8.0, 1e-4)
    assert (args.attn_mode, args.score_device, args.higgs_hadamard_size) == ("torch", "cuda:0", 64)


def test_cli_explicit_values(tmp_path):
    source = tmp_path / "base.safetensors"
    dataset = tmp_path / "samples"
    args = probe.parse_args([
        "--arm", "higgs_weff_alpha2", "--run-dir", str(tmp_path), "--source", str(source),
        "--dataset-dir", str(dataset), "--scope", "main-mlp", "--keep-bf16-ratio", "0.25",
        "--budget-mode", "layer_ratio", "--alpha-attn", "1.65", "--steps", "3",
        "--warmup-steps", "1", "--lora-dim", "4", "--lora-alpha", "2.5", "--lr", "0.002",
        "--attn-mode", "flash", "--score-device", "cpu", "--higgs-hadamard-size", "128",
    ])
    assert (args.source, args.dataset_dir) == (source, dataset)
    assert (args.scope, args.keep_bf16_ratio, args.budget_mode, args.alpha_attn) == ("main-mlp", 0.25, "layer_ratio", 1.65)
    assert (args.steps, args.warmup_steps, args.lora_dim, args.lora_alpha, args.lr) == (3, 1, 4, 2.5, 0.002)
    assert (args.attn_mode, args.score_device, args.higgs_hadamard_size) == ("flash", "cpu", 128)


@pytest.mark.parametrize("changed_tensor", ["latents_5d", "hiddens", "mask"])
def test_oracle_config_identifies_changed_cache_with_same_stem(tmp_path, changed_tensor):
    args = probe.parse_args(["--arm", "bf16_oracle", "--run-dir", str(tmp_path)])
    sample = {
        "stem": "example", "latents_5d": torch.zeros(1, 16, 1, 4, 4, dtype=torch.bfloat16),
        "hiddens": torch.zeros(1, 3, 1, 64, dtype=torch.bfloat16), "mask": torch.ones(1, 3, dtype=torch.bool),
    }
    changed = {**sample, changed_tensor: torch.zeros_like(sample[changed_tensor]) if changed_tensor == "mask"
               else torch.ones_like(sample[changed_tensor])}
    original = probe._comparison_config(args, [sample], [], "e" * 64)
    different = probe._comparison_config(args, [changed], [], "e" * 64)
    assert original["train_stems"] == different["train_stems"]
    assert original["sample_sha256"] != different["sample_sha256"]


def test_higgs_replaces_only_quantized_weights_and_runs_full_forward(tmp_path):
    torch.manual_seed(23)
    model = _tiny_krea2()
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    args = probe.parse_args([
        "--arm", "higgs_weff_alpha2", "--run-dir", str(tmp_path), "--score-device", "cpu",
        "--budget-mode", "layer_ratio", "--higgs-hadamard-size", "128",
    ])
    plan = probe.score_model(model, args)
    report = probe._plan_report(plan)
    keep_candidates = set(plan.kept_bf16_modules).intersection(plan.candidate_modules)
    assert keep_candidates and plan.quantized_modules
    assert all(name.startswith("blocks.") for name in plan.candidate_modules)
    assert {"first", "last.linear", "tmlp.0", "tmlp.2", "tproj.1"}.issubset(plan.kept_bf16_modules)
    assert report["higgs_config"]["block_size"] == 128
    assert report["candidate_attention_count"] > 0
    assert report["effective_bpw"] == plan.estimated_bytes * 8 / sum(map(math.prod, plan.module_shapes.values()))
    assert probe.ARMS[args.arm].memory_mode == "weff_bf16_simulation_not_packed_vram"

    probe.apply_higgs_weff(model, plan, args.score_device)
    replaced = {f"{name}.weight" for name in plan.quantized_modules}
    for name, weight in model.state_dict().items():
        expected = before[name]
        if name in replaced:
            expected = dequantize_higgs_cpu(quantize_higgs_cpu(expected, plan.higgs_config)).bfloat16()
            assert torch.isfinite(weight).all()
            assert not torch.equal(weight, before[name])
        assert torch.equal(weight.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)), name

    tokens = torch.randn(1, 4, 64, dtype=torch.bfloat16)
    text = torch.randn(1, 3, 1, 64, dtype=torch.bfloat16)
    model.set_attention_mode("torch")
    with torch.inference_mode():
        output = model(tokens, text, torch.tensor([0.5]), torch.zeros(1, 7, 3), torch.ones(1, 7, dtype=torch.bool))
    assert output.shape == tokens.shape
    assert torch.isfinite(output).all()


def test_nf4_cache_roundtrip_keeps_the_hybrid_partition(tmp_path):
    torch.manual_seed(23)
    model = _tiny_krea2()
    args = probe.parse_args([
        "--arm", "nf4_aqlora_alpha2", "--run-dir", str(tmp_path), "--score-device", "cpu", "--scope", "all-linear",
    ])
    plan = probe.score_model(model, args)
    assert "txtfusion.projector" in plan.kept_bf16_modules
    assert "txtfusion.projector" not in plan.candidate_modules
    path, built = probe.prepare_nf4_bundle(model, plan, args, source_sha256="e" * 64)
    reused_path, reused = probe.prepare_nf4_bundle(model, plan, args, source_sha256="e" * 64)
    manifest = inspect_mixed_nf4(path, family=probe.FAMILY)
    assert path.is_relative_to(tmp_path / "mixed_nf4")
    assert path == reused_path and not built["cache_hit"] and reused["cache_hit"]
    assert manifest["modules"] == list(plan.quantized_modules)
    assert manifest["aqlora"]["kept_bf16_modules"] == sorted(set(plan.kept_bf16_modules) & set(plan.candidate_modules))
    assert built["effective_bpw"] < 16
    assert built["linear_payload_bytes"] < built["artifact_bytes"]
    weight_keys = [f"{name}.weight" for name in plan.module_shapes]
    state_keys = [f"{name}.weight.{suffix}" for name in plan.quantized_modules for suffix in STATE_KEYS]
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        assert built["linear_payload_bytes"] == sum(handle.get_tensor(key).nbytes for key in weight_keys + state_keys)
    with torch.device("meta"):
        restored = _tiny_krea2()
    load_mixed_nf4_into(restored, path, family=probe.FAMILY, dtype=torch.bfloat16, device="cpu")
    for name in plan.kept_bf16_modules:
        torch.testing.assert_close(restored.get_submodule(name).weight, model.get_submodule(name).weight, atol=0, rtol=0)
