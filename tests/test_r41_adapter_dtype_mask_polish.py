from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from networks.lora_modules.dora import DoRALoRAModule
from networks.lora_modules.lora import LoRAModule
from networks.plugins.loha.module import LoHaModule
from networks.plugins.lokr.module import LoKrModule
from networks.plugins.lokr import module as lokr_impl
from networks.plugins.vera.module import VeRAModule, make_projection_bank


@pytest.mark.parametrize(
    ("adapter_type", "needs_base_weight"),
    [
        (LoRAModule, False),
        (DoRALoRAModule, True),
        (VeRAModule, False),
        (LoHaModule, False),
    ],
)
@pytest.mark.parametrize("inactive_mode", ["disabled", "zero_multiplier", "skip"])
@pytest.mark.parametrize("base_layout", ["contiguous", "noncontiguous", "empty"])
@pytest.mark.parametrize(
    ("base_dtype", "out_dtype"),
    [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)],
)
def test_compute_delta_early_return_honors_out_dtype(
    adapter_type,
    needs_base_weight,
    inactive_mode,
    base_layout,
    base_dtype,
    out_dtype,
):
    base = nn.Linear(3, 2, bias=True, dtype=base_dtype)
    kwargs = {"lora_dim": 2, "alpha": 2, "module_dropout": 1.0}
    if adapter_type is VeRAModule:
        kwargs["projection_bank"] = make_projection_bank(
            rank=2,
            max_in_features=3,
            max_out_features=2,
            projection_prng_key=41,
        )
    adapter = adapter_type("r41", base, **kwargs)
    adapter.train()
    if inactive_mode == "disabled":
        adapter.enabled = False
    elif inactive_mode == "zero_multiplier":
        adapter.multiplier = 0

    x = (
        torch.empty(0, 3, dtype=base_dtype)
        if base_layout == "empty"
        else torch.randn(2, 3, dtype=base_dtype)
    )
    base_output = base(x)
    if base_layout == "noncontiguous":
        base_output = base_output.transpose(0, 1)
    delta = adapter.compute_delta(
        x,
        out_dtype=out_dtype,
        base_output=base_output,
        base_weight=base.weight if needs_base_weight else None,
    )

    assert delta.dtype == out_dtype
    assert delta.shape == base_output.shape
    assert delta.device == base_output.device
    assert torch.equal(delta, torch.zeros_like(delta))


def _make_lokr(dtype: torch.dtype, *, chunked: bool, mask: torch.Tensor):
    base = nn.Linear(4, 4, bias=False, dtype=dtype)
    adapter = LoKrModule(
        "r41",
        base,
        lora_dim=2,
        alpha=2,
        factor=2,
        lokr_use_einsum=False,
        lokr_grouped_delta_backend="eager",
        lokr_project_chunk_bytes=1 if chunked else 1 << 20,
    ).to(dtype=dtype)
    if chunked:
        adapter.use_custom_lokr_autograd = True
    with torch.no_grad():
        base.weight.copy_(torch.tensor(
            [[0.10, -0.20, 0.30, -0.40],
             [0.50, -0.60, 0.70, -0.80],
             [0.15, 0.25, -0.35, 0.45],
             [-0.55, 0.65, -0.75, 0.85]],
            dtype=dtype,
        ))
        adapter.lokr_w1.copy_(torch.tensor(
            [[0.20, -0.30], [0.40, -0.50]], dtype=dtype
        ))
        adapter.lokr_w2.copy_(torch.tensor(
            [[-0.15, 0.25], [0.35, -0.45]], dtype=dtype
        ))
    adapter.apply_to()
    adapter.train()
    adapter._timestep_mask = mask
    return adapter


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("input_layout", ["contiguous", "noncontiguous", "empty"])
def test_lokr_timestep_mask_dtype_and_gradients(
    dtype, chunked, input_layout, monkeypatch
):
    mask = torch.tensor([[0.37123456, 0.75]], dtype=torch.float32)
    adapter = _make_lokr(dtype, chunked=chunked, mask=mask)
    observed = {}
    if chunked:
        original_grouped_delta = lokr_impl.lokr_add_grouped_delta_

        def record_grouped_delta(*args, **kwargs):
            observed["gate_dtype"] = args[4].dtype
            return original_grouped_delta(*args, **kwargs)

        monkeypatch.setattr(
            lokr_impl, "lokr_add_grouped_delta_", record_grouped_delta
        )
    if input_layout == "empty":
        x = torch.empty(0, 4, dtype=dtype, requires_grad=True)
    elif input_layout == "noncontiguous":
        x = torch.randn(4, 2, dtype=dtype).transpose(0, 1).requires_grad_()
    else:
        x = torch.tensor(
            [[0.20, -0.40, 0.60, -0.80], [0.30, 0.50, -0.70, 0.90]],
            dtype=dtype,
            requires_grad=True,
        )

    output = adapter.org_module_ref[0](x)
    assert output.dtype == dtype
    assert output.shape == (0, 4) if input_layout == "empty" else output.shape == (2, 4)
    if chunked:
        assert observed["gate_dtype"] == dtype
    grad = (
        torch.empty_like(output)
        if input_layout == "empty"
        else torch.tensor(
            [[0.5, -0.25, 0.75, -0.625], [0.125, 0.875, -0.375, 0.25]],
            dtype=dtype,
        )
    )
    output.backward(grad)

    x_ref = x.detach().clone().requires_grad_()
    w1_ref = adapter.lokr_w1.detach().clone().requires_grad_()
    w2_ref = adapter.lokr_w2.detach().clone().requires_grad_()
    base_weight = adapter.org_module_ref[0].weight.detach()
    base_output = F.linear(x_ref, base_weight)
    delta = F.linear(x_ref.float(), torch.kron(w1_ref.float(), w2_ref.float()))
    gate_dtype = x_ref.dtype if chunked else delta.dtype
    expected = base_output + (
        delta * mask[:, :1].to(gate_dtype) * adapter.multiplier * adapter.scale
    ).to(dtype)
    expected.backward(grad)

    tolerance = {
        torch.float32: (1e-6, 1e-6),
        torch.bfloat16: (2e-2, 2e-3),
        torch.float16: (2e-2, 2e-3),
    }[dtype]
    torch.testing.assert_close(output, expected, rtol=tolerance[0], atol=tolerance[1])
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=tolerance[0], atol=tolerance[1])
    torch.testing.assert_close(
        adapter.lokr_w1.grad, w1_ref.grad, rtol=tolerance[0], atol=tolerance[1]
    )
    torch.testing.assert_close(
        adapter.lokr_w2.grad, w2_ref.grad, rtol=tolerance[0], atol=tolerance[1]
    )
