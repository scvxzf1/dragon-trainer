"""CPU coverage for the opt-in Anima LLM adapter precision port."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from library.anima.adapter_precision import (
    apply_llm_adapter_fp32_,
    restore_llm_adapter_dtype_,
)
from library.anima.models import LLMAdapter, LLMAdapterRMSNorm


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_adapter_keeps_parameters_and_gradients(dtype):
    torch.manual_seed(37)
    dit = nn.Module()
    dit.other = nn.Linear(8, 8).to(dtype)
    adapter = dit.llm_adapter = nn.Sequential(
        nn.Embedding(16, 8, padding_idx=0),
        nn.Linear(8, 8),
        nn.LayerNorm(8),
        LLMAdapterRMSNorm(8),
    ).to(dtype)
    ids = torch.tensor([[1, 3, 5, 0], [2, 4, 2, 6]])
    baseline = adapter(ids).detach()
    assert baseline.dtype == dtype
    reference = deepcopy(adapter).float()(ids).detach()
    parameters = dict(adapter.named_parameters())
    storage = {name: p.data_ptr() for name, p in parameters.items()}

    assert apply_llm_adapter_fp32_(dit) is True
    assert adapter._dragon_fp32_compute is True
    forward = adapter.forward
    assert apply_llm_adapter_fp32_(adapter) is False
    assert adapter.forward is forward
    assert dit.other(torch.ones(1, 8, dtype=dtype)).dtype == dtype

    result = adapter(ids)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, reference, rtol=1e-6, atol=1e-6)
    result[..., 0].sum().backward()
    assert adapter.state_dict().keys() == parameters.keys()
    for name, p in adapter.named_parameters():
        assert p is parameters[name] and p.data_ptr() == storage[name]
        assert p.dtype == dtype
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert adapter[0].weight.grad[0].count_nonzero() == 0
    assert adapter[0].weight.grad[1].count_nonzero() > 0

    assert restore_llm_adapter_dtype_(dit) is True
    assert restore_llm_adapter_dtype_(adapter) is False
    assert all("forward" not in vars(m) for m in adapter.modules())
    torch.testing.assert_close(adapter(ids), baseline, rtol=0, atol=0)


def test_real_adapter_attention_under_cpu_autocast():
    torch.manual_seed(37)
    adapter = LLMAdapter(
        source_dim=6,
        target_dim=8,
        model_dim=16,
        num_layers=1,
        num_heads=2,
        embed=nn.Embedding(16, 8),
        self_attn=True,
        layer_norm=True,
    ).bfloat16()
    source = torch.randn(1, 4, 6, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[True, True, True, False]])
    expected = deepcopy(adapter).float()(
        source.float(), ids, source_attention_mask=mask
    )

    assert apply_llm_adapter_fp32_(adapter)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = adapter(
            source_hidden_states=source,
            target_input_ids=ids,
            source_attention_mask=mask,
        )
        assert torch.is_autocast_enabled("cpu")
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-6)
    result.sum().backward()
    assert source.grad is not None and torch.isfinite(source.grad).all()


@pytest.mark.parametrize("linear", [True, False])
def test_standalone_adapter_under_autocast(linear):
    if linear:
        adapter = nn.Linear(4, 4, bias=False).bfloat16()
    else:
        adapter = nn.Sequential(nn.LayerNorm(4, elementwise_affine=False))
    x = torch.randn(2, 4, dtype=torch.bfloat16)
    expected = deepcopy(adapter).float()(x.float())
    assert apply_llm_adapter_fp32_(adapter)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = adapter(x)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_missing_adapter_leaves_dit_untouched():
    dit = nn.Module()
    dit.proj = nn.Linear(3, 4).bfloat16()
    assert apply_llm_adapter_fp32_(None) is False
    assert apply_llm_adapter_fp32_(dit) is False
    dit.use_llm_adapter = False
    assert apply_llm_adapter_fp32_(dit) is False
    dit.llm_adapter = None
    assert apply_llm_adapter_fp32_(dit) is False
    assert restore_llm_adapter_dtype_(dit) is False
    assert "forward" not in vars(dit.proj)


def test_forward_conflicts_are_atomic_on_apply_and_restore():
    adapter = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4)).bfloat16()
    other_forward = nn.Identity().forward
    adapter[1].forward = other_forward
    with pytest.raises(RuntimeError, match="forward"):
        apply_llm_adapter_fp32_(adapter)
    assert "forward" not in vars(adapter[0])
    assert adapter[1].forward is other_forward

    del adapter[1].forward
    assert apply_llm_adapter_fp32_(adapter)
    wrapped = adapter[1].forward
    adapter[1].forward = other_forward
    with pytest.raises(RuntimeError, match="forward"):
        restore_llm_adapter_dtype_(adapter)
    assert adapter[1].forward is other_forward
    adapter[1].forward = wrapped
    assert restore_llm_adapter_dtype_(adapter)


def test_invalid_activation_preserves_outer_autocast():
    adapter = nn.Linear(4, 4).bfloat16()
    assert apply_llm_adapter_fp32_(adapter)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(TypeError, match="floating"):
            adapter(torch.ones(1, 4, dtype=torch.long))
        assert torch.is_autocast_enabled("cpu")
        assert adapter(torch.ones(1, 4)).dtype == torch.float32
