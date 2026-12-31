"""CPU contracts for the SM75 hint, explicit SDPA and T10 benchmark plan."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from bench import jetfire_sm75_ablation_bench as bench
from library.models.moss_image.dit import MOSSImageTransformer
from networks import attention_dispatch as ad


def test_moss_set_attn_mode():
    model = MOSSImageTransformer(dim=32, ffn_dim=64, num_heads=2, num_layers=2, text_dim=16, freq_dim=8)
    blocks = (*model.layers, *model.text_embedder.blocks)
    for mode, expected in (("mem_efficient", "mem_efficient"), ("sdpa", "torch")):
        model.set_attn_mode(mode)
        assert model.attn_mode == expected
        assert all(block.attn_mode == expected for block in blocks)
    with pytest.raises(ValueError, match="mem_efficient"):
        model.set_attn_mode("invalid")
    assert model.attn_mode == "torch"
    assert all(block.attn_mode == "torch" for block in blocks)


@pytest.mark.parametrize("mode", ["torch", "sdpa"])
@pytest.mark.parametrize("cap", [(7, 5), (8, 6), None])
def test_opt_in_hint(monkeypatch, mode, cap):
    device = torch.device("cuda:1") if cap else None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cap is not None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: cap if dev == device else None)
    monkeypatch.setattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: True)
    assert ad.resolve_sm75_sdpa_mode(mode, device) == ("mem_efficient" if cap == (7, 5) else mode)
    assert ad.resolve_sm75_sdpa_mode("flash", device) == "flash"
    assert ad.resolve_sm75_sdpa_mode(mode, torch.device("cpu")) == mode
    monkeypatch.setattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: False)
    assert ad.resolve_sm75_sdpa_mode(mode, device) == mode


@pytest.mark.parametrize("masked", [False, True])
def test_unsupported_efficient_sdpa_keeps_error_and_restores_context(masked):
    q = torch.randn(1, 8, 2, 16)
    mask = torch.ones(1, 1, 1, 8, dtype=torch.bool) if masked else None
    params = ad.AttentionParams("mem_efficient", attention_mask=mask)
    with ad.sdpa_kernel(ad.SDPBackend.MATH):
        expected = ad.dispatch_attention(q, q, q)
        with pytest.raises(RuntimeError, match=f"EFFICIENT_ATTENTION.*attn_mask={masked}"):
            ad.dispatch_attention(q, q, q, params)
        assert torch.backends.cuda.math_sdp_enabled()
        torch.testing.assert_close(ad.dispatch_attention(q, q, q), expected)


def test_uniform_mask_trims_and_pads_without_mutating_params():
    q = torch.randn(2, 4, 2, 8)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]])
    params = ad.AttentionParams.create_attention_params_from_mask("torch", 0, mask)
    actual = ad.dispatch_attention(q, q, q, params)
    prefix = q[:, :3]
    torch.testing.assert_close(actual[:, :3], ad.dispatch_attention(prefix, prefix, prefix))
    assert not actual[:, 3].count_nonzero()
    assert params.attention_mask.shape == (2, 1, 1, 4)


def test_bench_dry_run_without_site_packages():
    script = Path(bench.__file__)
    result = subprocess.run(
        [sys.executable, "-S", str(script), "--dry-run", "--json", "--no-checkpoint"],
        text=True, capture_output=True, timeout=15, check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["status"] == "dry_run" and not report["checkpoint"]
    assert report["process_checks"] == []
    cases = report["cases"]
    assert all(not case["results"] for case in cases)
    attention = [case for case in cases if case["group"] == "attn"]
    assert [c["bhld"] for c in attention] == [[1, 24, 4608, 128], [1, 16, 4200, 128]]
    for case in attention:
        assert [a["attn"] for a in case["arms"]] == ["math", "torch", "mem_efficient"]
    blocks = [case for case in cases if case["group"] == "block"]
    assert [(c["width"], c["depth"]) for c in blocks] == [(3072, 42), (2048, 28)]
    for case in blocks:
        assert case["rank"] == 32 and case["ffn"] == 8192
        arms = case["arms"]
        assert [a["name"] for a in arms] == list("ABCDEF")
        assert [a["int8"] for a in arms] == [False] + [True] * 5
        assert [a["sr"] for a in arms] == [False, False, True, True, True, False]
        assert [a["attn"] for a in arms] == ["mem_efficient"] * 5 + ["math"]
        assert [a["producer"] for a in arms] == ["off", "off", "off", "triton_fp16", "aten_fp32", "off"]
    assert [op for _, op, _ in bench.cases("fused")] == ["norm_mod", "situ_glu", "norm_mod", "gelu"]


def test_hardware_requires_pin_before_any_probe(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(SystemExit) as exc:
        bench.parse_args(["--mode", "attn", "--expected-uuid", "GPU-12345678-1234-1234-1234-123456789012"])
    assert exc.value.code == 2


def test_attention_probe_reads_real_math_graph_after_backward():
    model = bench.Model("MOSS", 8, 2, 1, head_dim=16)
    work = bench.attention_work(model, bench.ATTENTION[0], torch.device("cpu"))
    assert all(t.shape == (1, 2, 8, 16) for t in work.leaves)
    with bench.attention_backend("math"):
        out = work.forward()
        out.backward(work.grad)
    assert out.shape == (1, 8, 32)
    assert "Softmax" in bench.sdpa_backward_node(out)


def test_block_changes_use_the_matching_control():
    rows = [{"arm": name, "total_ms": ms} for name, ms in zip("ABCDEF", (10, 8, 9, 6, 12, 20), strict=True)]
    changes = bench.block_time_changes(rows)
    assert changes["E/C"] == pytest.approx(1 / 3)
    assert changes["D/E"] == -0.5
    assert changes["F/B"] == 1.5


@pytest.mark.parametrize(("family", "count"), [("MOSS", 6), ("Anima", 7)])
def test_tiny_real_block_cpu_reference(monkeypatch, family, count):
    # Check the production block and LoRA wiring on CPU, without timing or CUDA kernels.
    monkeypatch.setenv("DRAGON_JETFIRE_DISABLE_CUDA_EXT", "1")
    monkeypatch.setattr(bench, "TEXT_TOKENS", 16)
    monkeypatch.setattr(bench, "CONTEXT_DIM", 32)
    model = bench.Model(family, 16, 2, 1, head_dim=16, ffn=64)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for arm in bench.BLOCKS[:4]:
            work = bench.block_work(model, replace(arm, attn="math"), torch.device("cpu"), checkpoint=arm.sr)
            assert work.wiring["projections"] == count
            assert len(work.leaves) == 1 + count * 2
            with bench.attention_backend("math"):
                output = work.forward()
                output.backward(work.grad)
            assert output.shape == work.grad.shape and output.dtype == torch.float16
            assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in work.leaves)
    finally:
        torch.set_num_threads(threads)
