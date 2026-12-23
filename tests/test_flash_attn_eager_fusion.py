from __future__ import annotations

from contextlib import nullcontext
from enum import Enum
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from library import ops
from networks import attention_dispatch


@pytest.fixture(autouse=True)
def _reset_fusion(monkeypatch):
    monkeypatch.delenv("DRAGON_DIT_TRITON_FUSION", raising=False)
    ops.set_dit_triton_fusion_mode(None)
    yield
    ops.set_dit_triton_fusion_mode(None)


def _relative_l2(actual, expected):
    return (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)


def _assert_close_results(actual, expected):
    assert len(actual) == len(expected)
    for result, reference in zip(actual, expected, strict=True):
        assert result.shape == reference.shape
        assert torch.isfinite(result).all() and torch.isfinite(reference).all()
        error = _relative_l2(result, reference)
        assert error <= 3e-2, error.item()


def test_anima_flash_route_survives_auto_fusion(monkeypatch):
    from library.anima import eager_fusion
    from library.anima.models import Attention

    ops.set_dit_triton_fusion_mode("auto")
    params = attention_dispatch.AttentionParams.create_attention_params("flash")
    assert params.for_attention_kind(is_selfattn=True).attn_mode == "flash"
    attention = Attention(128, None, 2, 64, qkv_format="bshd")
    q = torch.randn(1, 3, 2, 64)
    k, v = torch.randn_like(q), torch.randn_like(q)
    expected = (q, k)
    monkeypatch.setattr(eager_fusion, "fused_qknorm_rope_cos_sin", lambda *a, **kw: expected)
    assert eager_fusion.qknorm_rope(attention, q, k, (torch.ones(3, 64), torch.zeros(3, 64))) == expected
    observed = []
    monkeypatch.setattr(attention_dispatch, "dispatch_attention", lambda qkv, attn_params: observed.append(attn_params.attn_mode))
    monkeypatch.setattr(attention, "compute_qkv", lambda *a, **kw: (q, k, v))
    monkeypatch.setattr(attention, "output_proj", nn.Identity())
    monkeypatch.setattr(attention, "output_dropout", nn.Identity())
    attention(q, params, q)
    assert observed == ["flash"]


def test_krea2_flash_route_survives_auto_fusion(monkeypatch):
    from library.models.krea2_raw import dit

    ops.set_dit_triton_fusion_mode("auto")
    block = dit.SingleStreamBlock(128, 4, 2, kvheads=1)
    block.attn.attn_mode = "flash"
    fusion = dit.eager_fusion.for_block(block)
    assert fusion is not None and fusion.rope
    assert block.attn.attn_mode == "flash"
    calls = []
    monkeypatch.setattr(
        dit,
        "run_krea2_attention",
        lambda *a, mode, **kw: calls.append(mode) or a[0].transpose(1, 2).flatten(2),
    )
    hidden = torch.randn(1, 2, 128)
    positions = torch.randint(0, 32, (1, 2, 3)).float()
    freqs = dit.PositionalEncoding(128, [8, 12, 12], theta=1e3)(positions)
    block(hidden, torch.randn(1, 1, 768), freqs)
    assert calls == ["flash"]


def test_z_image_flash_backend_is_copied_to_eager_processor(monkeypatch):
    from diffusers.models import AttentionBackendName
    from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock
    from library.models.z_image import attention_backend, eager_fusion

    block = ZImageTransformerBlock(0, 128, 2, 2, 1e-6, qk_norm=True)
    model = nn.Module()
    model.block = block
    monkeypatch.setattr(attention_backend, "_load_diffusers_attention_api", lambda: (
        AttentionBackendName, lambda _backend: nullcontext(), type(block.attention.processor)
    ))
    monkeypatch.setattr(ops, "dit_triton_fusion_mode", lambda: "auto")
    monkeypatch.setattr(ops, "norm_fusion_enabled", lambda: False)
    monkeypatch.setattr(ops, "act_fusion_enabled", lambda: False)
    monkeypatch.setattr(ops, "rope_fusion_enabled", lambda: True)
    assert attention_backend.prepare_z_image_attention(model, "flash", dtype=torch.bfloat16) == "flash"
    processor = block.attention.processor
    assert isinstance(processor, eager_fusion._EagerProcessor)
    assert processor._attention_backend is AttentionBackendName.FLASH_VARLEN


def test_qwen_flash_processor_keeps_split_qkv_preparation(monkeypatch):
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock
    from library.models.qwen_image_2_1 import attention_backend, eager_fusion

    class Backend(Enum):
        NATIVE = "native"
        FLASH_VARLEN = "flash_varlen"

    api = SimpleNamespace(
        backend_names=Backend,
        processor_type=object,
        prepare_qkv=lambda *args: None,
        dispatch_attention=lambda *args, **kwargs: None,
    )
    processor = attention_backend.QwenImage21FlashAttnProcessor(api)
    block = QwenImage21TransformerBlock(64, 4, 16)
    block.attn.set_processor(processor)
    model = nn.Module()
    model.transformer_blocks = nn.ModuleList([block])
    ops.set_dit_triton_fusion_mode("auto")
    monkeypatch.setattr(ops, "rope_fusion_enabled", lambda: True)
    monkeypatch.setattr(ops, "norm_fusion_enabled", lambda: False)
    monkeypatch.setattr(ops, "act_fusion_enabled", lambda: False)
    monkeypatch.setattr(eager_fusion, "_install_mlp", lambda *args: None)
    assert eager_fusion.install_qwen_image_2_1_eager_fusion(model) == 1
    assert isinstance(block.attn.processor, attention_backend.QwenImage21FlashAttnProcessor)
    assert block.attn.processor._attention_backend is Backend.FLASH_VARLEN
    assert block.attn.processor._prepare_qkv is eager_fusion._prepare_split_qkv
    states = torch.randn(1, 3, 64)
    query, key, value, length = block.attn.processor._prepare_qkv(
        block.attn, states, None, None, None, None
    )
    assert query.shape == key.shape == value.shape == (1, 3, 4, 16)
    assert length == 3


def test_moss_keeps_torch_only_attention_contract():
    from library.models.moss_image.dit import MOSSImageTransformer

    model = MOSSImageTransformer(dim=64, ffn_dim=128, num_heads=4, num_layers=1, text_dim=32, freq_dim=16, latent_channels=8)
    model.set_attn_mode("torch")
    with pytest.raises(ValueError, match="only torch/sdpa"):
        model.set_attn_mode("flash")


def _cuda_ready():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 required")
    if torch.cuda.get_device_capability() != (8, 6):
        pytest.skip("GA102 (SM86) required")
    if attention_dispatch.flash_attn_func is None or attention_dispatch.flash_attn_varlen_func is None:
        pytest.skip("FlashAttention provider unavailable")


def _attach_lora(layer, name):
    from networks.lora_modules.lora import LoRAModule

    adapter = LoRAModule(name, layer, lora_dim=4, alpha=4).to(device=layer.weight.device, dtype=layer.weight.dtype)
    adapter.apply_to()
    with torch.no_grad():
        adapter.lora_up.weight.normal_(std=0.03)
    return adapter


def _run_checkpointed(block, inputs, adapters):
    output = checkpoint(block, *inputs, use_reentrant=False)
    targets = [inputs[0], *(parameter for adapter in adapters for parameter in adapter.parameters())]
    gradients = torch.autograd.grad(output.float().square().mean(), targets)
    results = [output.detach(), *(gradient.detach() for gradient in gradients)]
    assert all(torch.isfinite(result).all() and result.count_nonzero() for result in results)
    return results


def _count_flash_calls(monkeypatch):
    calls = []
    for name in ("flash_attn_func", "flash_attn_varlen_func"):
        original = getattr(attention_dispatch, name)
        if original is None:
            continue

        def counted(*args, _original=original, **kwargs):
            calls.append(True)
            return _original(*args, **kwargs)

        monkeypatch.setattr(attention_dispatch, name, counted)
    try:
        from diffusers.models import attention_dispatch as diffusers_dispatch

        for name in ("flash_attn_func", "flash_attn_varlen_func"):
            original = getattr(diffusers_dispatch, name, None)
            if original is None:
                continue

            def counted_diffusers(*args, _original=original, _name=name, **kwargs):
                calls.append(_name)
                return _original(*args, **kwargs)

            monkeypatch.setattr(diffusers_dispatch, name, counted_diffusers)
    except (ImportError, AttributeError):
        pass
    return calls


def _z_image_case(seed):
    from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock
    from library.models.z_image import attention_backend

    device, dtype = torch.device("cuda"), torch.bfloat16
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.random.default_generator.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        block = ZImageTransformerBlock(0, 128, 2, 2, 1e-6, qk_norm=True).to(device=device, dtype=dtype).train()
        attention_backend.prepare_z_image_attention(block, "flash", dtype=dtype)
        adapter = _attach_lora(block.attention.to_q, "to_q")
        hidden = torch.randn(1, 4, 128, device=device, dtype=dtype, requires_grad=True)
        freqs = torch.polar(torch.ones(1, 4, 32, device=device), torch.randn(1, 4, 32, device=device))
        condition = torch.randn(1, 128, device=device, dtype=dtype)
    return block, adapter, hidden, freqs, condition


@pytest.mark.parametrize("seed", [3, 9])
def test_z_image_dense_matches_all_valid_varlen_at_fixed_fusion(seed, monkeypatch):
    _cuda_ready()
    from library.models.z_image.eager_fusion import install_z_image_eager_fusion

    calls = _count_flash_calls(monkeypatch)
    block, adapter, hidden, freqs, condition = _z_image_case(seed)
    valid = torch.ones(hidden.shape[:2], device=hidden.device, dtype=torch.bool)
    for mode in ("off", "auto"):
        ops.set_dit_triton_fusion_mode(mode)
        install_z_image_eager_fusion(block)
        assert block.attention.processor.rope == (mode == "auto")
        results = []
        for mask, kernel in ((None, "flash_attn_func"), (valid, "flash_attn_varlen_func")):
            calls.clear()
            results.append(_run_checkpointed(block, (hidden, mask, freqs, condition), [adapter]))
            assert len(calls) >= 2 and set(calls) == {kernel}
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("family", "fusion"),
    [("anima", "auto"), ("krea2", "auto"), ("z_image", "auto"), ("z_image_dense", "auto"), ("qwen21", "auto"), ("qwen21", "all")],
)
def test_cuda_flash_eager_fusion_forward_backward(family, fusion, monkeypatch):
    _cuda_ready()
    modes = ("off", fusion)
    device, dtype = torch.device("cuda"), torch.bfloat16
    calls = _count_flash_calls(monkeypatch)

    adapters = []
    network = None
    if family == "anima":
        from library.anima.models import Block, VideoRopePosition3DEmb

        block = Block(128, 128, 2).to(device=device, dtype=dtype).train()
        adapter = _attach_lora(block.self_attn.qkv_proj, "qkv")
        adapters = [adapter]
        x = torch.randn(1, 1, 1, 3, 128, device=device, dtype=dtype, requires_grad=True)
        emb, context = torch.randn(1, 1, 128, device=device, dtype=dtype), torch.randn(1, 4, 128, device=device, dtype=dtype)
        rope = VideoRopePosition3DEmb(head_dim=64, len_h=1, len_w=3, len_t=1).to(device).generate_embeddings(x.shape)
        params = attention_dispatch.AttentionParams.create_attention_params("flash")
        inputs = (x, emb, context, params, rope)
        invoke = lambda value, e, c, p, r: block(value, e, c, p, r)
    elif family == "krea2":
        from library.models.krea2_raw import dit

        block = dit.SingleStreamBlock(128, 4, 2, kvheads=1).to(device=device, dtype=dtype).train()
        block.attn.attn_mode = "flash"
        adapter = _attach_lora(block.attn.wq, "wq")
        adapters = [adapter]
        hidden = torch.randn(1, 4, 128, device=device, dtype=dtype, requires_grad=True)
        vec = torch.randn(1, 1, 768, device=device, dtype=dtype)
        positions = torch.randint(0, 64, (1, 4, 3), device=device).float()
        freqs = dit.PositionalEncoding(128, [8, 12, 12], theta=1e3)(positions)
        inputs = (hidden, vec, freqs)
        invoke = block
    elif family in {"z_image", "z_image_dense"}:
        # Match the Z-Image eager fusion fixture across both dispatch paths.
        block, adapter, hidden, freqs, condition = _z_image_case(seed=319)
        adapters = [adapter]
        mask = None if family == "z_image_dense" else torch.ones(1, 4, device=device, dtype=torch.bool)
        inputs = (hidden, mask, freqs, condition)
        invoke = block
    else:
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock
        from library.models.qwen_image_2_1 import attention_backend

        block = QwenImage21TransformerBlock(64, 4, 16).to(device=device, dtype=dtype).train()
        attention_backend.prepare_qwen_image_2_1_attention(block, "flash", dtype=dtype, device=device)
        adapters = [
            _attach_lora(block.attn.to_q, "to_q"),
            _attach_lora(block.attn.to_k, "to_k"),
            _attach_lora(block.attn.to_v, "to_v"),
        ]
        model = nn.Module()
        model.transformer_blocks = nn.ModuleList([block])
        network = SimpleNamespace(unet_loras=adapters)
        hidden = torch.randn(1, 4, 64, device=device, dtype=dtype, requires_grad=True)
        modulation = torch.randn(1, 256, device=device, dtype=dtype)
        rotary = torch.ones(4, 8, device=device, dtype=torch.complex64)
        inputs = (hidden, modulation, rotary)
        invoke = block

    reference = None
    for mode in modes:
        ops.set_dit_triton_fusion_mode(mode)
        if family == "qwen21":
            from library.models.qwen_image_2_1.eager_fusion import install_qwen_image_2_1_eager_fusion
            install_qwen_image_2_1_eager_fusion(model, network=network)
        elif family in {"z_image", "z_image_dense"}:
            from library.models.z_image.eager_fusion import install_z_image_eager_fusion
            install_z_image_eager_fusion(block)
        calls.clear()
        current = _run_checkpointed(invoke, inputs, adapters)
        assert calls, f"{family} did not invoke FlashAttention with fusion={mode}"
        if family in {"z_image", "z_image_dense"}:
            expected_kernel = "flash_attn_func" if mask is None else "flash_attn_varlen_func"
            assert set(calls) == {expected_kernel}
        if reference is None:
            reference = current
        else:
            _assert_close_results(current, reference)
            errors = [_relative_l2(result, expected).item() for result, expected in zip(current, reference, strict=True)]
            print(f"{family} {mode} rel_l2 output={errors[0]:.6g} input_grad={errors[1]:.6g} lora_grad={max(errors[2:]):.6g}")
