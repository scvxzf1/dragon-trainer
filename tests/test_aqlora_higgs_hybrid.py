"""CPU-only checks of the hybrid codecs, planner, header, and comparison CLI."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from library.quantization import (
    HiggsConfig,
    build_hybrid_manifest,
    compare_hybrid_rd,
    estimate_weight_bytes,
    inspect_hybrid_manifest,
    is_attention_projection,
    plan_hybrid_quantization,
    save_hybrid_manifest,
    validate_hybrid_manifest,
)
from library.quantization._hybrid_codebooks import HIGGS_CENTERS
from library.quantization.hybrid_codecs import (
    dequantize_higgs_cpu,
    dequantize_nf4_cpu,
    quantize_higgs_cpu,
    quantize_nf4_cpu,
)
from scripts.quantization.compare_aqlora_higgs_rd import synthetic_fixture

_FAMILY_PATHS = {
    "anima": ("blocks.0.self_attn.qkv_proj", "blocks.0.mlp.layer1"),
    "krea2_raw": ("blocks.0.attn.wq", "blocks.0.mlp.gate"),
    "z_image": ("layers.0.attention.to_out.0", "layers.0.feed_forward.w1"),
    "qwen_image_2_1": ("transformer_blocks.0.attn.add_q_proj", "transformer_blocks.0.img_mlp.gate_layer"),
    "moss_image": ("layers.0.proj.q", "layers.0.proj.ffn_up_gate"),
}
_FORMATS = ("nf4", "higgs_2d4b")
_CONDITIONING = ("first", "last.linear", "tmlp.0", "tmlp.2", "tproj.1")
_CLI = Path("scripts/quantization/compare_aqlora_higgs_rd.py")


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _roundtrip(weight, quant_format, *, block_size=8):
    if quant_format == "nf4":
        return dequantize_nf4_cpu(quantize_nf4_cpu(weight))
    return dequantize_higgs_cpu(quantize_higgs_cpu(weight, HiggsConfig(block_size)))


def _tiny_dit(family, *, prefix="") -> dict:
    attention, mlp = _FAMILY_PATHS[family]
    paths = [attention, mlp, *_CONDITIONING]
    return {
        f"{prefix}{module}.weight": torch.arange(21, dtype=torch.float32, device="cpu").reshape(3, 7) / (index + 2)
        for index, module in enumerate(paths)
    }


def test_nf4_bit_packing_zero_block_and_odd_width():
    weight = torch.zeros((2, 35), dtype=torch.float32, device="cpu")
    weight[0, :4] = torch.tensor([-2.0, 0.0, 2.0, 2 * 0.5626170039176941])
    encoded = quantize_nf4_cpu(weight)
    assert encoded.codes.dtype == torch.uint8 and encoded.codes.shape == (2, 32)
    assert encoded.codes[0, :2].tolist() == [0x07, 0xFD]
    assert encoded.scales.tolist() == [2.0, 0.0]
    assert encoded.codes.numel() + encoded.scales.nbytes == estimate_weight_bytes((2, 35), "nf4") == 72
    restored = dequantize_nf4_cpu(encoded)
    assert torch.isfinite(restored).all()
    torch.testing.assert_close(restored, weight, atol=0, rtol=0)


def test_higgs_matches_dense_hadamard_and_nearest_grid_with_zero_padding():
    weight = torch.tensor([[2.0, -1.0, 3.0, 0.5, 4.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    config = HiggsConfig(4)
    encoded = quantize_higgs_cpu(weight, config)
    grid = torch.tensor(HIGGS_CENTERS)
    assert grid.shape == (256, 2) and grid.unique(dim=0).shape[0] == 256
    hadamard = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) * 0.5
    blocks = torch.tensor([[2.0, -1.0, 3.0, 0.5], [4.0, 0.0, 0.0, 0.0]])
    scales = blocks.square().mean(dim=1).sqrt()
    rotated = ((blocks @ hadamard) / scales[:, None]).reshape(-1, 2)
    nearest = (rotated[:, None, :] - grid).square().sum(dim=-1).argmin(dim=1).reshape(-1, 2)
    expected = ((grid[nearest].reshape(-1, 4) @ hadamard) * scales[:, None]).flatten()[:5]

    assert encoded.codes.dtype == torch.uint8 and encoded.codes.shape == (4, 2)
    assert encoded.codes.numel() + encoded.scales.nbytes == estimate_weight_bytes((2, 5), "higgs_2d4b", config) == 24
    torch.testing.assert_close(encoded.scales, torch.cat((scales, torch.zeros(2))))
    torch.testing.assert_close(encoded.codes[:2].to(torch.int64), nearest)
    restored = dequantize_higgs_cpu(encoded)
    assert restored.shape == weight.shape and torch.isfinite(restored).all()
    torch.testing.assert_close(restored[0], expected.double())
    torch.testing.assert_close(restored[1], torch.zeros(5, dtype=torch.float64), atol=0, rtol=0)
    assert not torch.signbit(restored[1]).any()


def test_higgs_projection_ignores_outer_cpu_autocast():
    weight = torch.randn(8, 1024, generator=torch.Generator().manual_seed(0))
    reference = quantize_higgs_cpu(weight)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        encoded = quantize_higgs_cpu(weight)
    assert torch.equal(encoded.codes, reference.codes)
    assert torch.equal(encoded.scales, reference.scales)


@pytest.mark.parametrize("quant_format", _FORMATS)
def test_largest_bf16_weights_remain_finite(quant_format):
    weight = torch.full((1, 2), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
    assert torch.isfinite(_roundtrip(weight, quant_format, block_size=2)).all()


@pytest.mark.parametrize("quant_format", _FORMATS)
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_source_weights_are_rejected(quant_format, bad_value):
    with pytest.raises(ValueError, match="finite"):
        _roundtrip(torch.tensor([[bad_value]]), quant_format)


@pytest.mark.parametrize("quant_format", _FORMATS)
@pytest.mark.parametrize("metric", ("rel_l2", "mse", "frobenius"))
def test_raw_selected_metric_matches_manual_error(quant_format, metric):
    weight = torch.arange(15, dtype=torch.float32).reshape(3, 5) / 13
    name = "blocks.0.attn.q_proj"
    config = HiggsConfig(8) if quant_format == "higgs_2d4b" else None
    plan = plan_hybrid_quantization(
        {name + ".weight": weight}, family="krea2_raw", quant_format=quant_format,
        metric=metric, keep_bf16_ratio=0.0, higgs_config=config, alpha_attn=2.0,
    )
    result, = plan.layer_scores
    error = weight.double() - _roundtrip(weight, quant_format)
    assert result.frobenius == pytest.approx(error.norm().item())
    assert result.rel_l2 == pytest.approx(error.norm().item() / weight.double().norm().item())
    assert result.mse == pytest.approx(error.square().mean().item())
    assert result.raw_score == getattr(result, metric)
    assert result.is_attention and result.alpha_attn == 2.0
    assert result.weighted_score == result.raw_score * 2
    assert result.quant_format == quant_format
    assert result.estimated_bytes == estimate_weight_bytes((3, 5), quant_format, config)


@pytest.mark.parametrize("quant_format", _FORMATS)
def test_tiling_matches_full_roundtrip_on_unaligned_matrix(quant_format):
    weight = torch.randn(520, 513, generator=torch.Generator().manual_seed(9))
    config = HiggsConfig(16) if quant_format == "higgs_2d4b" else None
    plan = plan_hybrid_quantization(
        {"blocks.0.mlp.up.weight": weight}, family="krea2_raw", quant_format=quant_format,
        keep_bf16_ratio=0.0, higgs_config=config,
    )
    restored = _roundtrip(weight, quant_format, block_size=16)
    expected = (weight.double() - restored).norm().item()
    assert plan.layer_scores[0].frobenius == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("bad_alpha", [0, -0.25, True, float("inf"), float("nan")])
def test_illegal_attention_alpha(bad_alpha):
    with pytest.raises(ValueError, match="alpha_attn"):
        plan_hybrid_quantization(_tiny_dit("krea2_raw"), family="krea2_raw", alpha_attn=bad_alpha)


@pytest.mark.parametrize("block_size", [0, 1, 3, True, 8.0])
def test_illegal_higgs_block_sizes(block_size):
    with pytest.raises(ValueError, match="power of two"):
        HiggsConfig(block_size)


@pytest.mark.parametrize("name", (
    "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "kv_proj", "to_q", "to_k", "to_v", "to_out.0",
    "attn", "attn.wk", "cross_attn.output_proj", "attention.qkv", "attn.to_add_out", "proj.o",
))
def test_common_attention_projection_names(name):
    assert is_attention_projection(f"blocks.0.{name}")


@pytest.mark.parametrize("name", ("proj.ffn_down", "img_mlp.proj", "adaln_up_self_attn", "attn.gate", "not_attn"))
def test_non_attention_names_are_not_weighted(name):
    assert not is_attention_projection(f"blocks.0.{name}")


def test_custom_classifier_and_lexicographic_tie_breaking():
    weight = torch.tensor([[1.0, 0.86]])
    modules = ["blocks.0.special_proj", "blocks.0.attn.wq", "blocks.0.mlp.up"]
    options = {
        "family": "krea2_raw", "keep_bf16_ratio": 0.3,
        "attention_classifier": lambda name: name.endswith(".special_proj"),
    }
    weights = {name + ".weight": weight for name in modules}
    baseline = plan_hybrid_quantization(weights, **options)
    with_alpha = plan_hybrid_quantization(weights, **options, alpha_attn=2)
    assert [item.module for item in baseline.layer_scores] == sorted(modules)
    assert baseline.kept_bf16_modules == ("blocks.0.attn.wq",)
    assert with_alpha.kept_bf16_modules == ("blocks.0.special_proj",)
    assert with_alpha.layer_scores[0].is_attention


def test_param_budget_skips_oversize_layers_and_can_underfill():
    largest = torch.full((4, 64), 0.86)
    largest[:, 0] = 1.0
    medium = torch.full((1, 64), 0.6)
    medium[:, 0] = 1.0
    modules = {
        "blocks.0.attn.wq.weight": largest,
        "blocks.0.mlp.up.weight": medium,
        "blocks.0.mlp.down.weight": torch.zeros(1, 64),
    }
    options = {"family": "krea2_raw", "budget_mode": "param_ratio"}
    plan = plan_hybrid_quantization(modules, **options, keep_bf16_ratio=0.25)
    assert plan.layer_scores[0].module == "blocks.0.attn.wq"
    assert plan.kept_bf16_modules == ("blocks.0.mlp.up",)
    report = plan.to_report_dict()
    assert report["kept_candidate_bf16_bytes"] == 128 < report["candidate_bf16_bytes"] * 0.25
    underfilled = plan_hybrid_quantization(modules, **options, keep_bf16_ratio=0.01)
    assert not underfilled.kept_bf16_modules


@pytest.mark.parametrize("family", _FAMILY_PATHS)
def test_static_scopes_keep_conditioning_outside_budget(family):
    prefix = "net."
    weights = _tiny_dit(family, prefix=prefix)
    attention, mlp = _FAMILY_PATHS[family]
    root = attention.split(".")[0]
    fake = f"{root}.pipeline_proj"
    weights[f"{prefix}{fake}.weight"] = torch.randn(2, 3)
    options = {"family": family, "keep_bf16_ratio": 0.0, "prefix": prefix}
    main = plan_hybrid_quantization(weights, **options)
    assert main.candidate_modules == main.quantized_modules == tuple(sorted((attention, mlp)))
    assert set(main.kept_bf16_modules) == {*_CONDITIONING, fake}
    mlp_only = plan_hybrid_quantization(weights, **options, scope="main-mlp")
    assert mlp_only.candidate_modules == (mlp,)
    assert attention in mlp_only.kept_bf16_modules
    all_linear = plan_hybrid_quantization(weights, **options, scope="all-linear")
    assert len(all_linear.candidate_modules) == len(weights) and not all_linear.kept_bf16_modules


def test_main_mlp_includes_qwen_native_fused_projection():
    module = "transformer_blocks.0.img_mlp.gate_up"
    plan = plan_hybrid_quantization(
        {module + ".weight": torch.randn(3, 5)}, family="qwen_image_2_1", scope="main-mlp", keep_bf16_ratio=0,
    )
    assert plan.quantized_modules == (module,)
    assert validate_hybrid_manifest(build_hybrid_manifest(plan))["candidate_modules"] == [module]


def test_bf16_retention_counts_rounding_error_against_fp32_source():
    weight = torch.full((1, 4), 1.003)
    plans = compare_hybrid_rd(
        {"first.weight": weight, "blocks.0.attn.q_proj.weight": torch.ones(1, 4)},
        family="krea2_raw", keep_bf16_ratio=0.0, higgs_config=HiggsConfig(4),
    )
    expected_error = weight.double() - weight.to(torch.bfloat16)
    for plan in plans:
        score, = plan.layer_scores
        metrics = plan.to_report_dict()["metrics"]["overall"]
        assert metrics["mean_rel_l2"] == pytest.approx(
            ((expected_error.norm() / weight.double().norm()).item() + score.rel_l2) / 2
        )
        assert metrics["mean_mse"] == pytest.approx((expected_error.square().mean().item() + score.mse) / 2)


@pytest.mark.parametrize("budget_mode", ("param_ratio", "layer_ratio"))
def test_comparison_improves_attention_error_without_extra_budget(budget_mode):
    plans = compare_hybrid_rd(
        synthetic_fixture(), family="krea2_raw", budget_mode=budget_mode, keep_bf16_ratio=0.25, alpha_attn=2.0,
    )
    for baseline, weighted in (plans[:2], plans[2:]):
        assert baseline.candidate_modules == weighted.candidate_modules
        assert baseline.estimated_bytes == weighted.estimated_bytes
        assert baseline.layer_scores == tuple(sorted(baseline.layer_scores, key=lambda score: (-score.raw_score, score.module)))
        assert all(score.raw_score == score.weighted_score and score.alpha_attn == 1 for score in baseline.layer_scores)
        for plan in (baseline, weighted):
            assert set(_CONDITIONING) <= set(plan.kept_bf16_modules)
            assert not set(_CONDITIONING).intersection(plan.candidate_modules)
        reports = [plan.to_report_dict() for plan in (baseline, weighted)]
        base_report, weighted_report = reports
        assert base_report["kept_candidate_count"] == weighted_report["kept_candidate_count"] == 4
        assert weighted_report["bf16_attention_fraction"] > base_report["bf16_attention_fraction"]
        for name in ("mean_rel_l2", "mean_mse"):
            assert weighted_report["metrics"]["attention"][name] < base_report["metrics"]["attention"][name]


@pytest.mark.parametrize("family", _FAMILY_PATHS)
@pytest.mark.parametrize("quant_format", _FORMATS)
def test_manifest_roundtrip_for_five_families(tmp_path, family, quant_format):
    config = HiggsConfig(8) if quant_format == "higgs_2d4b" else None
    plan = plan_hybrid_quantization(_tiny_dit(family), family=family, quant_format=quant_format, higgs_config=config)
    manifest = build_hybrid_manifest(plan, source_sha256="a" * 64)
    path = tmp_path / "header.json"
    save_hybrid_manifest(manifest, path)
    assert inspect_hybrid_manifest(path, expected_source_sha256="a" * 64) == manifest
    assert manifest["family"] == family and manifest["quant_format"] == quant_format
    assert manifest["higgs_config"] == (config.as_dict() if config else None)
    assert {entry["module"] for entry in manifest["kept_bf16_modules"]} >= set(_CONDITIONING)
    assert sum(entry["estimated_bytes"] for key in ("kept_bf16_modules", "quantized_modules")
               for entry in manifest[key]) == plan.estimated_bytes
    with pytest.raises(ValueError, match="source_sha256 mismatch"):
        inspect_hybrid_manifest(path, expected_source_sha256="b" * 64)


def _test_manifest():
    plan = plan_hybrid_quantization(_tiny_dit("krea2_raw"), family="krea2_raw", keep_bf16_ratio=0.0)
    return build_hybrid_manifest(plan)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"version": True}, "version"),
        ({"alpha_attn": 2.0}, "manifest_sha256"),
        ({"alpha_attn": float("nan")}, "alpha_attn"),
        ({"codebook_sha256": "b" * 64}, "codebook_sha256"),
        ({"higgs_config": {"block_size": 8}}, "higgs_config"),
        ({"keep_bf16_ratio": 0.25}, "layer count"),
        ({"scope": "all-linear"}, "declared scope"),
    ],
)
def test_tampered_manifest_metadata(change, message):
    with pytest.raises(ValueError, match=message):
        validate_hybrid_manifest(_test_manifest() | change)


def test_tampered_manifest_alignment_shapes_bytes_and_partition():
    manifest = _test_manifest()
    quantized = manifest["quantized_modules"][0]
    assert quantized["shape"] == [3, 7]
    quantized["shape"] = [True, 7]
    with pytest.raises(ValueError, match="shape"):
        validate_hybrid_manifest(manifest)
    quantized["shape"] = [10**309, 1]
    with pytest.raises(ValueError, match="shape"):
        validate_hybrid_manifest(manifest)
    quantized["shape"] = [3, 7]
    quantized["estimated_bytes"] += 1
    with pytest.raises(ValueError, match="estimated_bytes"):
        validate_hybrid_manifest(manifest)
    manifest = _test_manifest()
    manifest["candidate_modules"].pop()
    with pytest.raises(ValueError, match="partition"):
        validate_hybrid_manifest(manifest)


def test_manifest_cannot_sign_an_incomplete_plan():
    plan = plan_hybrid_quantization(_tiny_dit("krea2_raw"), family="krea2_raw")
    incomplete = replace(plan, kept_bf16_modules=tuple(name for name in plan.kept_bf16_modules if name != "first"))
    with pytest.raises(ValueError, match="cover the Linear inventory"):
        build_hybrid_manifest(incomplete)


def test_inspect_manifest_rejects_duplicate_keys_and_loads_without_site_packages(tmp_path):
    path = tmp_path / "header.json"
    manifest = _test_manifest()
    save_hybrid_manifest(manifest, path)
    result = subprocess.run(
        [sys.executable, "-S", "-c",
         ("import sys; from library.quantization import inspect_hybrid_manifest; "
          "print(inspect_hybrid_manifest(sys.argv[1])['family'])"), str(path)],
        capture_output=True, text=True, check=True, timeout=10,
    )
    assert result.stdout.strip() == "krea2_raw"
    header = path.read_text(encoding="utf-8")
    path.write_text(header.replace('"version": 1', '"version": 1, "version": 1'), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate.*version"):
        inspect_hybrid_manifest(path)


def _cli(*args):
    return subprocess.run([sys.executable, str(_CLI), *map(str, args)], check=False, capture_output=True, text=True, timeout=20)


def test_synthetic_cli_writes_four_arm_json_and_markdown(tmp_path):
    output = tmp_path / "report.json"
    result = _cli("--synthetic-fixture", "--output-json", output)
    assert result.returncode == 0, result.stderr
    assert "BF16 Attention share" in result.stdout and "Attention MSE" in result.stdout
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["source"] == "synthetic-fixture"
    assert (report["scope"], report["budget_mode"], report["keep_bf16_ratio"]) == ("main-blocks", "param_ratio", 0.25)
    arms = report["results"]
    assert [(arm["quant_format"], arm["alpha_attn"]) for arm in arms] == [(fmt, alpha) for fmt in _FORMATS for alpha in (1, 2)]
    assert {arm["kept_candidate_bf16_bytes"] for arm in arms} == {65536}
    for arm in arms:
        assert 4 < arm["effective_bpw"] < 16 and arm["estimated_bytes"] > 0
        assert 0 <= arm["bf16_attention_fraction"] <= 1
        for group in ("overall", "attention", "mlp"):
            values = arm["metrics"][group]
            assert values["count"] > 0
            assert all(math.isfinite(values[f"mean_{metric}"]) and values[f"mean_{metric}"] >= 0
                       for metric in ("rel_l2", "mse"))
    for baseline, weighted in (arms[:2], arms[2:]):
        assert weighted["metrics"]["attention"]["mean_rel_l2"] < baseline["metrics"]["attention"]["mean_rel_l2"]


def test_checkpoint_cli_reads_cpu_safetensors_and_filters_non_linear_weights(tmp_path):
    checkpoint = tmp_path / "dit.safetensors"
    output = tmp_path / "report.json"
    checkpoint_tensors = _tiny_dit("anima", prefix="net.")
    checkpoint_tensors.update({
        "net.blocks.0.embed_tokens.weight": torch.ones(8, 8),
        "net.llm_adapter.embed.weight": torch.ones(8, 8),
        "net.blocks.0.packed.weight": torch.ones(8, 8, dtype=torch.uint8),
        "net.blocks.0.norm.weight": torch.ones(8),
        "net.blocks.0.conv.weight": torch.ones(2, 2, 3, 3),
        "other.weight": torch.ones(9, 9),
    })
    save_file(checkpoint_tensors, checkpoint)
    result = _cli("--checkpoint", checkpoint, "--family", "anima", "--higgs-block-size", 8, "--output-json", output)
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["source"] == str(checkpoint)
    for arm in report["results"]:
        assert arm["quantized_modules"] == sorted(_FAMILY_PATHS["anima"])
        assert arm["kept_bf16_modules"] == sorted(_CONDITIONING)
        assert arm["metrics"]["overall"]["count"] == 7
        assert all(score["shape"] == [3, 7] for score in arm["layer_scores"])


def test_checkpoint_cli_does_not_overwrite_source_alias(tmp_path):
    checkpoint = tmp_path / "dit.safetensors"
    alias = tmp_path / "report.json"
    save_file(_tiny_dit("krea2_raw"), checkpoint)
    alias.hardlink_to(checkpoint)
    before = checkpoint.read_bytes()
    result = _cli("--checkpoint", checkpoint, "--output-json", alias)
    assert result.returncode == 2 and "must not overwrite" in result.stderr
    assert checkpoint.read_bytes() == before
