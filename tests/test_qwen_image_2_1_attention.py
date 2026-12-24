from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from library.models.qwen_image_2_1 import attention_backend


def test_flash_routes_causal_text_to_native_and_image_to_varlen(monkeypatch) -> None:
    from diffusers import QwenImage21Transformer2DModel

    real_api = attention_backend._load_diffusers_attention_api()
    routed = []

    def native_only_dispatch(query, key, value, **kwargs):
        requested_backend = kwargs["backend"]
        mask = kwargs.get("attn_mask")
        routed.append((requested_backend.value, mask))
        kwargs["backend"] = real_api.backend_names.NATIVE
        return real_api.dispatch_attention(query, key, value, **kwargs)

    def native_only_flash(query, key, value, *, mask):
        routed.append(("flash_varlen", mask))
        return real_api.dispatch_attention(
            query,
            key,
            value,
            attn_mask=mask,
            dropout_p=0.0,
            backend=real_api.backend_names.NATIVE,
        )

    test_api = SimpleNamespace(
        backend_names=real_api.backend_names,
        processor_type=real_api.processor_type,
        prepare_qkv=real_api.prepare_qkv,
        dispatch_attention=native_only_dispatch,
    )
    monkeypatch.setattr(attention_backend, "_load_diffusers_attention_api", lambda: test_api)
    monkeypatch.setattr(attention_backend, "_flash_varlen_attention", native_only_flash)
    from networks import attention_dispatch

    monkeypatch.setattr(attention_dispatch, "flash_attn_available_for_dtype", lambda dtype: True)

    model = QwenImage21Transformer2DModel(
        num_layers=1,
        num_attention_heads=1,
        attention_head_dim=128,
        context_in_dim=4096,
        mlp_ratio=1,
    )
    attn = model.transformer_blocks[0].attn
    hidden = torch.randn(1, 12, 128)
    key_valid = torch.tensor([[False, False, False, False, True, True, True, True, True, True, True, True]])
    segments = [(0, 8, True)]

    expected = attn.processor(attn, hidden, segments=segments, key_valid=key_valid)
    assert attention_backend.prepare_qwen_image_2_1_attention(
        model, "flash", dtype=torch.bfloat16
    ) == "flash"
    actual = attn.processor(attn, hidden, segments=segments, key_valid=key_valid)

    assert [backend for backend, _ in routed] == ["native", "flash_varlen"]
    text_mask = routed[0][1][0, 0]
    assert not text_mask.triu(1).any()
    flash_mask = routed[1][1][0, 0, 0]
    assert not flash_mask[:4].any() and flash_mask[4:].all()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("segments", [
    None,
    [],
    [(0, 3, True)],
    [(0, 3, True), (3, 5, False), (5, 7, True)],
], ids=["unsegmented", "target-only", "text", "edit"])
def test_attend_prepared_single_graph_matches_original(monkeypatch, segments):
    def cpu_attend(query, key, value, attn_mask, backend):
        return torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=attn_mask,
        ).transpose(1, 2)

    processor = attention_backend.QwenImage21FlashAttnProcessor(attention_backend._load_diffusers_attention_api())
    monkeypatch.setattr(processor, "_attend", cpu_attend)
    attn = SimpleNamespace(to_out=[torch.nn.Identity(), torch.nn.Identity()])
    generator = torch.Generator().manual_seed(21)
    q, k, v = (torch.randn(2, 9, 2, 8, generator=generator) for _ in range(3))
    valid = torch.ones(2, 9, dtype=torch.bool)
    valid[1, 0] = False
    mask = valid[:, None, None, :]
    key_valid = valid if segments else None
    args = (attn, q, k, v, 8, mask, segments, key_valid)

    # Reference the original eager assembly, including the separate unsegmented mask.
    if segments is None:
        expected = cpu_attend(q, k, v, mask, processor._flash_backend)
    else:
        parts = [processor._attend_prefix_segment(q, k, v, segment, key_valid) for segment in segments]
        prefix_len = segments[-1][1] if segments else 0
        target_mask = mask if key_valid is not None else None
        parts.append(cpu_attend(q[:, prefix_len:], k, v, target_mask, processor._flash_backend))
        expected = torch.cat(parts, dim=1)
    expected = expected[:, :8].flatten(2, 3)

    explanation = torch._dynamo.explain(processor.attend_prepared)(*args)
    assert explanation.graph_count == 1
    assert explanation.graph_break_count == 0, explanation.break_reasons
    compiled = torch.compile(processor.attend_prepared, backend="eager", fullgraph=True)
    assert torch.equal(processor.attend_prepared(*args), expected)
    assert torch.equal(compiled(*args), expected)


def test_attend_prepared_resumes_after_flash_boundary(monkeypatch, recwarn):
    @torch.compiler.disable(recursive=True)
    def cpu_flash(query, key, value, *, mask):
        return query.clone()

    monkeypatch.setattr(attention_backend, "_flash_varlen_attention", cpu_flash)
    processor = attention_backend.QwenImage21FlashAttnProcessor(attention_backend._load_diffusers_attention_api())
    attn = SimpleNamespace(to_out=[torch.nn.Identity(), torch.nn.Identity()])
    q = torch.randn(1, 4, 2, 8)
    valid = torch.ones(1, 4, dtype=torch.bool)
    explanation = torch._dynamo.explain(processor.attend_prepared)(attn, q, q, q, 4, None, [], valid)
    # Dynamo reports the untraceable builtin as a warning when it resumes after Flash.
    assert not any("list.append" in str(w.message) for w in recwarn)
    assert any(node.target is torch.cat for graph in explanation.graphs for node in graph.graph.nodes)


def test_flash_requires_bf16_before_provider_probe(monkeypatch) -> None:
    monkeypatch.setattr(
        attention_backend,
        "_load_diffusers_attention_api",
        lambda: pytest.fail("provider must not be probed for an unsupported dtype"),
    )
    with pytest.raises(RuntimeError, match="only for bf16"):
        attention_backend.prepare_qwen_image_2_1_attention(
            object(), "flash", dtype=torch.float16
        )


def test_flash_rejects_key_valid_mask_on_different_device() -> None:
    mask = torch.ones((1, 8), dtype=torch.bool)
    with pytest.raises(ValueError, match="same device"):
        attention_backend._normalize_key_valid_mask(
            mask,
            batch=1,
            key_length=8,
            device=torch.device("cuda"),
        )


@pytest.mark.parametrize(("value", "expected"), [(None, "torch"), ("sdpa", "torch"), ("flash", "flash")])
def test_normalize_qwen_attention_mode(value, expected) -> None:
    assert attention_backend.normalize_qwen_image_2_1_attention_mode(value) == expected


def test_causal_text_after_reference_respects_prefix_and_left_padding():
    api = attention_backend._load_diffusers_attention_api()
    processor = attention_backend.QwenImage21FlashAttnProcessor(api)
    q, k, v = (torch.randn(2, 9, 2, 8) for _ in range(3))
    valid = torch.ones(2, 9, dtype=torch.bool)
    valid[1, :2] = False
    result = processor._attend_prefix_segment(q, k, v, (3, 7, True), valid)
    causal = torch.arange(7)[None, :] <= torch.arange(3, 7)[:, None]
    expected = torch.nn.functional.scaled_dot_product_attention(
        q[:, 3:7].transpose(1, 2), k[:, :7].transpose(1, 2), v[:, :7].transpose(1, 2),
        attn_mask=causal & valid[:, None, None, :7],
    )
    torch.testing.assert_close(result, expected.transpose(1, 2))
