"""Unit tests for AQLoRA zero-search mixed-NF4 scoring, manifest, loading, and CLI."""
from __future__ import annotations

import json
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from library.quantization import (
    AQLORA_POLICY,
    MANIFEST_KEY,
    BF16AutocastLinear4bit,
    inspect_mixed_nf4,
    load_mixed_nf4_into,
    plan_aqlora_mixed_nf4,
    save_mixed_nf4,
    validate_mixed_nf4_payload,
)
from library.quantization.aqlora import (
    LayerErrorScore,
    select_aqlora_partition,
    validate_aqlora_params,
)
from library.quantization.policy import FAMILIES, aqlora_candidate_paths
from web.services.config.preflight_nf4 import check_mixed_nf4


def _tiny_model(family: str, *, device: str = "cpu", count: int = 3, with_unaligned: bool = False):
    model = torch.nn.Module()
    root, mlp, names = FAMILIES[family]
    blocks = torch.nn.ModuleList()
    for _ in range(count):
        block = torch.nn.Module()
        ff = torch.nn.Module()
        for idx, name in enumerate(names):
            out_dim = 128 if idx == 0 else 64
            in_dim = 64 if idx == 0 else 128
            if idx == 2:
                out_dim, in_dim = 64, 64
            setattr(
                ff,
                name,
                torch.nn.Linear(in_dim, out_dim, bias=True, device=device, dtype=torch.bfloat16),
            )
        setattr(block, mlp, ff)
        block.attn = torch.nn.Linear(64, 64, device=device, dtype=torch.bfloat16)
        block.norm = torch.nn.LayerNorm(64, device=device, dtype=torch.bfloat16)
        blocks.append(block)
    setattr(model, root, blocks)
    if with_unaligned:
        model.tiny_proj = torch.nn.Linear(12, 1, bias=False, device=device, dtype=torch.bfloat16)
        model.tmlp_global = torch.nn.Linear(64, 64, bias=True, device=device, dtype=torch.bfloat16)
    model.register_buffer("scale", torch.ones((), device=device, dtype=torch.float32))
    return model


def _mutate_manifest(path, fn):
    state = load_file(str(path))
    with safe_open(str(path), framework="pt") as f:
        manifest = json.loads(f.metadata()[MANIFEST_KEY])
    fn(state, manifest)
    save_file(state, str(path), metadata={MANIFEST_KEY: json.dumps(manifest)})


def test_aqlora_ranks_outlier_layer_highest_and_protects_it():
    torch.manual_seed(7)
    model = _tiny_model("krea2_raw", count=2, with_unaligned=True)
    # Inject worst-case mid-gap values (0.86 of block absmax, midpoint of NF4's [0.723, 1.0] gap)
    # so this layer has genuinely high relative NF4 reconstruction error.
    with torch.no_grad():
        target = model.blocks[1].attn
        target.weight.fill_(0.86)
        target.weight[:, 0] = 1.0
    candidates = aqlora_candidate_paths(model, "krea2_raw", scope="all-linear")
    assert "tiny_proj" not in candidates
    assert "tmlp_global" in candidates
    assert "blocks.1.attn" in candidates

    mb_candidates = aqlora_candidate_paths(model, "krea2_raw", scope="main-blocks")
    assert "tmlp_global" not in mb_candidates
    assert "blocks.1.attn" in mb_candidates

    plan = plan_aqlora_mixed_nf4(
        model.state_dict(),
        mb_candidates,
        family="krea2_raw",
        scope="main-blocks",
        metric="rel_l2",
        budget_mode="layer_ratio",
        keep_bf16_ratio=0.15,
    )
    assert plan.layer_scores[0].module == "blocks.1.attn"
    assert "blocks.1.attn" in plan.kept_bf16_modules
    assert "blocks.1.attn" not in plan.quantized_modules
    assert len(plan.kept_bf16_modules) == 2  # ceil(0.15 * 8) = 2
    assert len(plan.quantized_modules) == len(mb_candidates) - 2


def test_aqlora_param_ratio_budget_respects_byte_cap():
    scores = [
        LayerErrorScore("big_hi", (128, 128), 16384, 32768, 8600, 0.09, 1e-3, 1.0, 0.5, 0.09),
        LayerErrorScore("small_mid", (64, 64), 4096, 8192, 2200, 0.07, 8e-4, 0.5, 0.3, 0.07),
        LayerErrorScore("small_low", (64, 64), 4096, 8192, 2200, 0.04, 4e-4, 0.2, 0.1, 0.04),
    ]
    # Total BF16 bytes = 49152; 20% budget = 9830.4 bytes -> skips big_hi (32768), picks small_mid (8192).
    plan = select_aqlora_partition(
        scores,
        family="krea2_raw",
        scope="all-linear",
        metric="rel_l2",
        budget_mode="param_ratio",
        keep_bf16_ratio=0.20,
    )
    assert plan.kept_bf16_modules == ("small_mid",)
    assert plan.quantized_modules == ("big_hi", "small_low")
    assert plan.estimated_bf16_bytes == 8192


@pytest.mark.parametrize("family", ("krea2_raw", "z_image", "qwen_image_2_1", "anima"))
def test_aqlora_roundtrip_all_families(family, tmp_path):
    torch.manual_seed(19)
    scope = "main-mlp" if family == "anima" else "main-blocks"
    with_unaligned = family == "krea2_raw"
    source = _tiny_model(family, count=2, with_unaligned=with_unaligned)
    before = {k: v.clone() for k, v in source.state_dict().items()}
    path = tmp_path / f"{family}_aqlora.safetensors"

    result = save_mixed_nf4(
        source,
        path,
        family=family,
        source_sha256="c" * 64,
        policy=AQLORA_POLICY,
        aqlora_scope=scope,
        aqlora_metric="rel_l2",
        aqlora_budget_mode="layer_ratio",
        keep_bf16_ratio=0.25,
    )
    assert result["aqlora"]["scope"] == scope
    assert result["aqlora"]["kept_bf16_count"] >= 1
    assert result["quantized_weights"] == result["aqlora"]["quantized_count"]

    manifest = inspect_mixed_nf4(path, family=family)
    assert manifest is not None
    assert manifest["policy"] == AQLORA_POLICY
    validate_mixed_nf4_payload(path, family=family, manifest=manifest)

    restored = load_mixed_nf4_into(
        _tiny_model(family, device="meta", count=2, with_unaligned=with_unaligned),
        path,
        family=family,
        dtype=torch.bfloat16,
        device="cpu",
    )
    assert restored._mixed_nf4_family == family
    assert restored._mixed_nf4_policy == AQLORA_POLICY
    assert restored._mixed_nf4_aqlora == manifest["aqlora"]

    for kept_path in manifest["aqlora"]["kept_bf16_modules"]:
        mod = restored.get_submodule(kept_path)
        assert type(mod) is torch.nn.Linear
        torch.testing.assert_close(mod.weight, before[kept_path + ".weight"], rtol=0, atol=0)
    if with_unaligned:
        assert type(restored.tmlp_global) is torch.nn.Linear
        torch.testing.assert_close(restored.tmlp_global.weight, before["tmlp_global.weight"], rtol=0, atol=0)
    for q_path in manifest["modules"]:
        mod = restored.get_submodule(q_path)
        assert isinstance(mod, BF16AutocastLinear4bit)
        x = torch.randn(2, mod.in_features, dtype=torch.bfloat16, requires_grad=True)
        y = mod(x)
        y.float().square().sum().backward()
        assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()

    # Preflight contract must accept valid AQLoRA checkpoints with standard BF16+ckpt config.
    issues = []
    check_mixed_nf4(
        {"model_family": family, "gradient_checkpointing": True},
        path,
        lambda level, code, msg, p=None, **kw: issues.append((level, code, msg)),
    )
    assert issues == []


@pytest.mark.parametrize(
    "tamper",
    ["missing_aqlora", "overlap", "drop_kept", "bad_count", "anima_all_linear", "extra_on_static"],
)
def test_aqlora_manifest_tampering_rejected(tamper, tmp_path):
    torch.manual_seed(5)
    if tamper == "extra_on_static":
        path = tmp_path / "static.safetensors"
        save_mixed_nf4(_tiny_model("krea2_raw", count=2), path, family="krea2_raw", source_sha256="a" * 64)
        _mutate_manifest(path, lambda _s, m: m.__setitem__("aqlora", {"scope": "main-mlp"}))
        with pytest.raises(ValueError):
            inspect_mixed_nf4(path, family="krea2_raw")
        return
    if tamper == "anima_all_linear":
        with pytest.raises(ValueError, match="main-mlp"):
            validate_aqlora_params(
                family="anima",
                scope="all-linear",
                metric="rel_l2",
                budget_mode="layer_ratio",
                keep_bf16_ratio=0.1,
            )
        return

    path = tmp_path / "aqlora.safetensors"
    save_mixed_nf4(
        _tiny_model("krea2_raw", count=2),
        path,
        family="krea2_raw",
        source_sha256="b" * 64,
        policy=AQLORA_POLICY,
        keep_bf16_ratio=0.25,
    )

    def edit(_state, m):
        if tamper == "missing_aqlora":
            del m["aqlora"]
        elif tamper == "overlap":
            m["aqlora"]["kept_bf16_modules"] = sorted(m["aqlora"]["kept_bf16_modules"] + [m["modules"][0]])
            m["aqlora"]["kept_bf16_count"] = len(m["aqlora"]["kept_bf16_modules"])
        elif tamper == "drop_kept":
            m["aqlora"]["kept_bf16_modules"].pop()
            m["aqlora"]["kept_bf16_count"] -= 1
        elif tamper == "bad_count":
            m["aqlora"]["quantized_count"] += 1

    _mutate_manifest(path, edit)
    with pytest.raises(ValueError):
        inspect_mixed_nf4(path, family="krea2_raw")


def test_cli_aqlora_plan_only_and_convert_verify(tmp_path, monkeypatch):
    from scripts.quantization import convert_mixed_nf4 as cli
    from library.models.krea2_raw import weights

    torch.manual_seed(11)
    model = _tiny_model("krea2_raw", count=2, with_unaligned=True)
    source = tmp_path / "krea2_src.safetensors"
    save_file(model.state_dict(), str(source))
    monkeypatch.setattr(weights, "load_krea2_dit", lambda path, **kw: _tiny_model("krea2_raw", count=2, with_unaligned=True))

    # Deterministic weights for monkeypatched loader
    saved_state = {k: v.clone() for k, v in model.state_dict().items()}

    def _loader(path, **kw):
        m = _tiny_model("krea2_raw", count=2, with_unaligned=True)
        m.load_state_dict(saved_state)
        return m

    monkeypatch.setattr(weights, "load_krea2_dit", _loader)
    report_path = tmp_path / "plan.json"
    plan_res = cli.convert(
        family="krea2_raw",
        source=source,
        policy="aqlora",
        keep_bf16_ratio=0.25,
        aqlora_metric="rel_l2",
        aqlora_budget_mode="layer_ratio",
        report_json=report_path,
        plan_only=True,
    )
    assert plan_res["policy"] == AQLORA_POLICY
    assert report_path.is_file()
    assert len(plan_res["layer_scores"]) == 8

    out_path = tmp_path / "krea2_aqlora.safetensors"
    conv_res = cli.convert(
        family="krea2_raw",
        source=source,
        output=out_path,
        policy="aqlora",
        keep_bf16_ratio=0.25,
    )
    assert conv_res["aqlora"]["kept_bf16_count"] == 2
    ver_res = cli.verify(family="krea2_raw", output=out_path)
    assert ver_res["policy"] == AQLORA_POLICY
    assert ver_res["aqlora"]["quantized_count"] == 6


def test_registry_aqlora_scopes_and_defaults():
    from library.models.family_registry import MODEL_FAMILY_REGISTRY
    from library.quantization.aqlora import aqlora_allowed_scopes

    expected = {
        "anima": ({"main-mlp"}, "main-mlp"),
        "krea2_raw": ({"main-blocks", "all-linear", "main-mlp"}, "main-blocks"),
        "z_image": ({"main-blocks", "all-linear", "main-mlp"}, "main-blocks"),
        "qwen_image_2_1": ({"main-blocks", "all-linear", "main-mlp"}, "main-blocks"),
    }
    for family, (scopes, default) in expected.items():
        topology = MODEL_FAMILY_REGISTRY[family].topology
        assert topology.aqlora_allowed_scopes == frozenset(scopes)
        assert topology.aqlora_default_scope == default
        assert set(aqlora_allowed_scopes(family)) == scopes
    moss = MODEL_FAMILY_REGISTRY["moss_image"].topology
    assert moss.aqlora_allowed_scopes == frozenset() and moss.aqlora_default_scope is None
    with pytest.raises(ValueError):
        validate_aqlora_params(family="moss_image", scope="all-linear", metric="rel_l2", budget_mode="layer_ratio", keep_bf16_ratio=0.1)


def test_qwen_compile_experiment_rejects_aqlora(tmp_path):
    from library.quantization.qwen_nf4_compile_policy import qwen_nf4_compile_experiment_errors
    from library.quantization.training import validate_mixed_nf4_training

    model = _tiny_model("qwen_image_2_1", count=2)
    path = tmp_path / "qwen_aqlora.safetensors"
    save_mixed_nf4(model, path, family="qwen_image_2_1", source_sha256="d" * 64,
                   policy=AQLORA_POLICY, aqlora_scope="main-blocks", keep_bf16_ratio=0.25)
    cfg = {"model_family": "qwen_image_2_1", "qwen_nf4_compile_experiment": True}
    issues = []
    check_mixed_nf4(cfg, path, lambda level, code, msg, p=None, **kw: issues.append((level, code, msg)))
    assert any(code == "qwen_nf4_compile_experiment" and "AQLoRA" in msg for _, code, msg in issues)
    assert qwen_nf4_compile_experiment_errors("qwen_image_2_1", cfg, policy=AQLORA_POLICY)
    model._mixed_nf4_family = "qwen_image_2_1"
    model._mixed_nf4_policy = AQLORA_POLICY
    with pytest.raises(ValueError, match="aqlora-nf4-v1"):
        validate_mixed_nf4_training(model, cfg)


def test_anima_verify_and_load_metadata_contracts(tmp_path):
    from library.anima.mixed_nf4.conversion import verify_checkpoint
    from library.anima.mixed_nf4.runtime import load_mixed_state
    from library.quantization.policy import ANIMA_SELECTIVE_POLICY

    aql_path = tmp_path / "anima_aqlora.safetensors"
    model = _tiny_model("anima", count=2)
    save_mixed_nf4(model, aql_path, family="anima", source_sha256="e" * 64,
                   policy=AQLORA_POLICY, aqlora_scope="main-mlp", keep_bf16_ratio=0.25)
    verified = verify_checkpoint(aql_path)
    assert verified["policy"] == AQLORA_POLICY
    assert verified["source_sha256"] == "e" * 64
    assert "aqlora" in verified and "retained_layer1_hotspots" not in verified
    restored = _tiny_model("anima", count=2)
    missing, unexpected = load_mixed_state(
        restored, aql_path, dtype=torch.bfloat16, lora_weights_list=[],
        rename_hook=lambda key: key, concat_hook=lambda key, _group: (None, None), device="cpu",
    )
    assert not missing and not unexpected
    assert restored._mixed_nf4_family == "anima"
    assert restored._mixed_nf4_policy == AQLORA_POLICY
    assert restored._mixed_nf4_aqlora == verified["aqlora"]

    selective_path = tmp_path / "anima_selective.safetensors"
    save_mixed_nf4(_tiny_model("anima", count=2), selective_path, family="anima",
                   source_sha256="f" * 64, policy=ANIMA_SELECTIVE_POLICY)
    selective = verify_checkpoint(selective_path)
    assert selective["retained_layer1_hotspots"] == 7


def test_select_aqlora_partition_uses_requested_metric_and_rejects_duplicates():
    scores = [
        LayerErrorScore("metric_low", (64, 64), 4096, 8192, 2200, 0.9, 0.1, 0.1, 0.1, 9.0),
        LayerErrorScore("metric_high", (64, 64), 4096, 8192, 2200, 0.1, 0.2, 0.9, 0.1, 1.0),
        LayerErrorScore("other", (64, 64), 4096, 8192, 2200, 0.2, 0.3, 0.2, 0.1, 2.0),
    ]
    plan = select_aqlora_partition(scores, family="krea2_raw", scope="all-linear",
        metric="frobenius", budget_mode="layer_ratio", keep_bf16_ratio=0.34)
    assert plan.layer_scores[0].module == "metric_high"
    assert plan.layer_scores[0].score == 0.9
    with pytest.raises(ValueError, match="duplicate"):
        select_aqlora_partition([scores[0], scores[0]], family="krea2_raw", scope="all-linear")


def test_aqlora_param_ratio_underflow_reports_warning_and_keeps_8_key_manifest():
    scores = [
        LayerErrorScore("large", (128, 128), 16384, 32768, 8600, 0.09, 1e-3, 1.0, 0.5, 0.09),
        LayerErrorScore("small", (64, 64), 4096, 8192, 2200, 0.07, 8e-4, 0.5, 0.3, 0.07),
    ]
    plan = select_aqlora_partition(scores, family="krea2_raw", scope="all-linear",
        budget_mode="param_ratio", keep_bf16_ratio=0.01)
    report = plan.to_report_dict()
    assert not plan.kept_bf16_modules
    assert report["budget_underflow"] is True and report["budget_warning"]
    assert report["scope_ratio_basis"]
    assert len(plan.to_manifest_section()) == 8


def test_save_mixed_nf4_rejects_mismatched_supplied_plan_and_dirty_model(tmp_path):
    from dataclasses import replace

    model = _tiny_model("krea2_raw", count=2)
    candidates = aqlora_candidate_paths(model, "krea2_raw", scope="all-linear")
    plan = plan_aqlora_mixed_nf4(model.state_dict(), candidates, family="krea2_raw", scope="all-linear",
        metric="rel_l2", budget_mode="layer_ratio", keep_bf16_ratio=0.25)
    mismatch_plans = [
        replace(plan, family="z_image"), replace(plan, scope="main-blocks"),
        replace(plan, metric="mse"), replace(plan, budget_mode="param_ratio"),
        replace(plan, keep_bf16_ratio=0.5), replace(plan, candidate_modules=plan.candidate_modules[:-1]),
    ]
    for index, mismatch in enumerate(mismatch_plans):
        with pytest.raises(ValueError):
            save_mixed_nf4(model, tmp_path / f"mismatch_{index}.safetensors", family="krea2_raw",
                source_sha256="a" * 64, policy=AQLORA_POLICY, aqlora_scope="all-linear",
                aqlora_plan=mismatch, keep_bf16_ratio=0.25)
    model.blocks[0].attn.lora_down = torch.nn.Linear(64, 64, bias=False)
    with pytest.raises(ValueError, match="adapter"):
        save_mixed_nf4(model, tmp_path / "dirty.safetensors", family="krea2_raw",
            source_sha256="a" * 64, policy=AQLORA_POLICY, aqlora_scope="all-linear",
            aqlora_plan=plan, keep_bf16_ratio=0.25)


def test_aqlora_manifest_rejects_non_contiguous_blocks(tmp_path):
    for scope in ("main-blocks", "main-mlp"):
        path = tmp_path / f"{scope}.safetensors"
        save_mixed_nf4(_tiny_model("krea2_raw", count=3), path, family="krea2_raw",
            source_sha256="b" * 64, policy=AQLORA_POLICY, aqlora_scope=scope, keep_bf16_ratio=0.25)
        def remove_middle(_state, manifest):
            manifest["source_tensors"] = {
                key: value for key, value in manifest["source_tensors"].items()
                if not key.startswith("blocks.1.")
            }
        _mutate_manifest(path, remove_middle)
        with pytest.raises(ValueError, match="Incomplete mixed NF4 main block inventory"):
            inspect_mixed_nf4(path, family="krea2_raw")


def test_aqlora_candidate_paths_rejects_non_linear_2d_bf16_weight():
    model = _tiny_model("krea2_raw", count=2)
    model.embedding = torch.nn.Embedding(64, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="non-Linear"):
        aqlora_candidate_paths(model, "krea2_raw", scope="all-linear")


def test_probe_matched_random_plan_differs_from_rel_l2_order():
    from scripts.quantization.probe_krea2_aqlora_ab import build_matched_random_plan
    scores = [LayerErrorScore(f"layer_{index:02d}", (64, 64), 4096, 8192, 2200,
        float(index), float(index), float(index), 0.1, float(index)) for index in range(20)]
    random_plan = build_matched_random_plan(scores, budget_mode="layer_ratio", keep_bf16_ratio=0.25, seed=13)
    ordered_plan = select_aqlora_partition(scores, family="krea2_raw", scope="all-linear",
        metric="rel_l2", budget_mode="layer_ratio", keep_bf16_ratio=0.25)
    assert set(random_plan.kept_bf16_modules) != set(ordered_plan.kept_bf16_modules)
