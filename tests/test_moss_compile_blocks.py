"""Unit and optional CUDA checks for MOSS-Image inner-block torch.compile."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from library.models.family_registry import get_model_family_spec
from library.models.moss_image.compile import compile_moss_blocks
from library.models.moss_image.dit import MOSSImageTransformer
from library.training.moss_compat import check_moss_training_contract


class _Out:
    def __init__(self) -> None:
        self.errors: list[tuple[str, str, str]] = []
        self.warnings: list[tuple[str, str, str]] = []

    def error(self, code: str, key: str, message: str) -> None:
        self.errors.append((code, key, message))

    def warning(self, code: str, key: str, message: str) -> None:
        self.warnings.append((code, key, message))


def _mini_moss(*, depth: int = 4) -> MOSSImageTransformer:
    return MOSSImageTransformer(
        dim=256,
        ffn_dim=512,
        num_heads=4,
        num_layers=depth,
        text_dim=64,
        freq_dim=64,
        latent_channels=128,
    )


def test_registry_and_compat_allow_default_moss_compile() -> None:
    spec = get_model_family_spec("moss_image")
    assert spec.compile_spec.supported is True
    assert spec.compile_spec.supports_dynamic_seq is True
    assert spec.compile_spec.supports_seq_bands is False
    assert spec.compile_spec.allows_cudagraphs is False

    out = _Out()
    check_moss_training_contract(
        out,
        {
            "model_family": "moss_image",
            "torch_compile": True,
            "compile_dynamic_seq": True,
            "dynamo_backend": "inductor",
            "compile_inductor_mode": "default",
            "mixed_precision": "bf16",
            "attn_mode": "flash",
        },
    )
    assert out.errors == []

    bad = _Out()
    check_moss_training_contract(
        bad,
        {
            "model_family": "moss_image",
            "torch_compile": True,
            "dynamo_backend": "cudagraphs",
            "compile_inductor_mode": "reduce-overhead",
            "compile_seq_bands": True,
        },
    )
    codes = {code for code, _, _ in bad.errors}
    assert {
        "moss_image_dynamo_backend",
        "moss_image_compile_inductor_mode",
        "moss_image_compile_seq_bands",
    } <= codes


def test_compile_moss_blocks_scope_guards_and_double_compile(monkeypatch) -> None:
    model = _mini_moss(depth=4)
    seen: list[dict] = []

    def _fake_compile(fn, **kwargs):
        seen.append(kwargs)
        return lambda *args, **kw: fn(*args, **kw)

    monkeypatch.setattr(torch, "compile", _fake_compile)
    with pytest.raises(ValueError, match="non-CUDAGraph"):
        compile_moss_blocks(model, backend="cudagraphs")
    with pytest.raises(ValueError, match="default mode"):
        compile_moss_blocks(model, mode="reduce-overhead")
    with pytest.raises(ValueError, match="scope"):
        compile_moss_blocks(model, scope="invalid")

    model.blocks_to_swap = 1
    assert compile_moss_blocks(model, backend="inductor", mode="default", scope="resident") == 3
    assert len(seen) == 6  # 3 blocks * (_forward + _forward_packed)
    assert all(item["backend"] == "inductor" and item["mode"] == "default" and item["dynamic"] is True for item in seen)
    with pytest.raises(RuntimeError, match="already compiled"):
        compile_moss_blocks(model)


def test_compile_moss_blocks_mixed_nf4_sets_emulate_precision_casts(monkeypatch) -> None:
    model = _mini_moss(depth=2)
    model._mixed_nf4_family = "moss_image"
    seen: list[dict] = []

    def _fake_compile(fn, **kwargs):
        seen.append(kwargs)
        return fn

    monkeypatch.setattr(torch, "compile", _fake_compile)
    with pytest.raises(ValueError, match="inductor"):
        compile_moss_blocks(model, backend="eager")
    assert compile_moss_blocks(model, backend="inductor", mode="default", scope="all") == 2
    assert all(item["mode"] is None and item["options"] == {"emulate_precision_casts": True} for item in seen)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MOSS Inductor block compile")
def test_cuda_moss_compile_blocks_dynamic_packed_backward() -> None:
    torch.manual_seed(7)
    torch._dynamo.reset()
    model = _mini_moss(depth=2).to(device="cuda", dtype=torch.bfloat16)
    model.set_attn_mode("torch")
    model.enable_gradient_checkpointing()
    assert compile_moss_blocks(model, backend="inductor", mode="default", dynamic_seq=True, scope="all") == 2
    for text_len in (12, 20):
        z = torch.randn(2, 128, 2, 2, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        enc = torch.randn(2, text_len, 64, device="cuda", dtype=torch.bfloat16)
        mask = torch.ones(2, text_len, device="cuda", dtype=torch.bool)
        mask[0, text_len // 2 :] = False
        out = model(z, 120, enc, encoder_attention_mask=mask).sample
        loss = out.float().square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert z.grad is not None and torch.isfinite(z.grad).all()
