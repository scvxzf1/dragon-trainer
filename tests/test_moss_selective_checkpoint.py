"""CPU FP32 contracts for MOSS whole-block activation checkpointing."""

import pytest
import torch

from library.models.moss_image import math as moss_math
from library.models.moss_image.dit import MOSSImageTransformer


def _tiny_model(depth: int = 4) -> MOSSImageTransformer:
    torch.manual_seed(43)
    return MOSSImageTransformer(
        dim=16, ffn_dim=32, num_heads=1, num_layers=depth, text_dim=8, freq_dim=8,
    )


def _inputs(batch: int = 1):
    return (
        torch.randn(batch, 128, 2, 2),
        torch.tensor([250.0, 750.0])[:batch],
        torch.randn(batch, 4, 8),
        torch.tensor([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=torch.bool)[:batch],
    )


@pytest.fixture
def checkpoint_calls(monkeypatch):
    calls = []

    # Both text and joint blocks use this local import of PyTorch's checkpoint.
    def record(function, *args, **kwargs):
        calls.append(function.__self__)
        return torch.utils.checkpoint.checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(moss_math, "checkpoint", record)
    return calls


@pytest.mark.parametrize("batch", [1, 2])
def test_output_loss_and_all_parameter_gradients_match(batch, checkpoint_calls):
    model = _tiny_model()
    inputs = _inputs(batch)

    def run():
        model.zero_grad(set_to_none=True)
        checkpoint_calls.clear()
        output = model(*inputs).sample
        loss = output.square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        grads = {}
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            grads[name] = parameter.grad.clone()
        return output.detach(), loss.detach(), grads

    model.enable_selective_checkpointing("off")
    reference = run()
    assert checkpoint_calls == []

    model.enable_gradient_checkpointing()
    full = run()
    # CPU processes each sample separately, with the joint loop ordered by layer.
    assert checkpoint_calls == list(model.text_embedder.blocks) * batch + [
        layer for layer in model.layers for _ in range(batch)
    ]
    torch.testing.assert_close(full, reference, rtol=1e-6, atol=1e-7)

    model.enable_selective_checkpointing("every_other", blocks="")
    selective = run()
    assert [layer.gradient_checkpointing for layer in model.layers] == [True, False, True, False]
    assert checkpoint_calls == [model.layers[0]] * batch + [model.layers[2]] * batch
    torch.testing.assert_close(selective, reference, rtol=1e-6, atol=1e-7)


def test_last_checkpoint_policy_wins_including_explicit_off():
    model = _tiny_model(depth=3)

    def check(mode, full, indices):
        assert model.selective_checkpoint == mode
        assert model.gradient_checkpointing is full
        assert model.is_gradient_checkpointing is bool(indices)
        assert [i for i, layer in enumerate(model.layers) if layer.gradient_checkpointing] == indices
        assert all(block.gradient_checkpointing is full for block in model.text_embedder.blocks)

    check("off", False, [])
    model.enable_selective_checkpointing(" EVERY_OTHER ", blocks="  ")
    check("every_other", False, [0, 2])
    model.enable_gradient_checkpointing()
    check("off", True, [0, 1, 2])
    model.enable_selective_checkpointing("off")
    check("off", False, [])
    model.enable_gradient_checkpointing()
    model.enable_selective_checkpointing("every_other")
    check("every_other", False, [0, 2])
    model.disable_gradient_checkpointing()
    check("off", False, [])
    model.enable_selective_checkpointing("every_other")
    model.enable_selective_checkpointing()
    check("off", False, [])


@pytest.mark.parametrize(
    "mode", [None, "", True, "unknown", "blocks", "mlp_only", "peak_blocks_mlp", "split_attention"]
)
def test_invalid_mode_preserves_full_checkpointing(mode):
    model = _tiny_model()
    model.enable_gradient_checkpointing()
    with pytest.raises(ValueError, match="supports only"):
        model.enable_selective_checkpointing(mode)
    assert model.gradient_checkpointing and model.selective_checkpoint == "off"
    assert all(block.gradient_checkpointing for block in (*model.layers, *model.text_embedder.blocks))


@pytest.mark.parametrize("mode", ["off", "every_other"])
@pytest.mark.parametrize("blocks", ["0,1", "0,2", "-1", "4", "1.5", "bad", [True], 0, 1])
def test_explicit_blocks_rejected_before_policy_change(mode, blocks):
    model = _tiny_model()
    model.enable_selective_checkpointing("every_other")
    with pytest.raises(ValueError, match="selective_checkpoint_blocks"):
        model.enable_selective_checkpointing(mode, blocks=blocks)
    assert model.selective_checkpoint == "every_other"
    assert [layer.gradient_checkpointing for layer in model.layers] == [True, False, True, False]


def test_skip_layers_preserves_indices_and_inference_bypasses_checkpoint(checkpoint_calls):
    # Training bootstrap also uses eval() when full checkpointing is disabled.
    model = _tiny_model().eval()
    inputs = _inputs()
    with torch.no_grad():
        reference = model(*inputs, skip_layers=[0]).sample
        assert not torch.equal(reference, model(*inputs).sample)
        model.enable_selective_checkpointing("every_other")
        actual = model(*inputs, skip_layers=[0]).sample
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert checkpoint_calls == []

    model(*inputs, skip_layers=[0]).sample.square().mean().backward()
    assert checkpoint_calls == [model.layers[2]]
