from __future__ import annotations

import copy
import time

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from library.anima import eager_fusion
from library.anima.models import Block, VideoRopePosition3DEmb
from library.ops import set_dit_triton_fusion_mode
from networks import attention_dispatch
from networks.lora_modules.lora import LoRAModule


DIM = 2048


def _inputs(device, dtype, tokens=3):
    generator = torch.Generator(device="cpu").manual_seed(71)
    def randn(shape):
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(device, dtype)

    x = randn((1, 1, 1, tokens, DIM)).requires_grad_()
    emb = randn((1, 1, DIM))
    context = randn((1, 4, DIM))
    adaln_lora = randn((1, 1, 3 * DIM))
    rope = VideoRopePosition3DEmb(
        head_dim=128, len_h=1, len_w=tokens, len_t=1
    ).to(device).generate_embeddings(x.shape)
    return x, emb, context, adaln_lora, rope


def _block(device, dtype):
    block = Block(DIM, DIM, 16, use_adaln_lora=True, adaln_lora_dim=8)
    block.to(device=device, dtype=dtype).train()
    return block


def _run(block, inputs, mode, *, checkpointed=False):
    set_dit_triton_fusion_mode(mode)
    x, emb, context, adaln_lora, rope = inputs
    params = attention_dispatch.AttentionParams.create_attention_params("torch")
    if checkpointed:
        output = checkpoint(
            lambda value: block(
                value, emb, context, params, rope, adaln_lora
            ),
            x,
            use_reentrant=False,
        )
    else:
        output = block(x, emb, context, params, rope, adaln_lora)
    output.float().square().mean().backward()
    adapter = block._test_lora
    return output.detach(), x.grad.detach(), adapter.lora_up.weight.grad.detach()


@pytest.mark.parametrize(
    ("device", "dtype"),
    [("cpu", torch.float32), ("cuda", torch.bfloat16)],
)
@pytest.mark.parametrize("mode", ["auto", "norm,rope"])
def test_block_fused_forward_backward_matches_off(device, dtype, mode):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(71)
    reference = _block(device, dtype)
    candidate = copy.deepcopy(reference)
    reference_lora = LoRAModule("reference", reference.mlp.layer1, lora_dim=4, alpha=4).to(device=device, dtype=dtype)
    candidate_lora = LoRAModule("candidate", candidate.mlp.layer1, lora_dim=4, alpha=4).to(device=device, dtype=dtype)
    candidate_lora.load_state_dict(reference_lora.state_dict())
    reference_lora.apply_to()
    candidate_lora.apply_to()
    reference._test_lora = reference_lora
    candidate._test_lora = candidate_lora
    inputs = _inputs(device, dtype)
    candidate_inputs = tuple(value.detach().clone().requires_grad_(value.requires_grad) if isinstance(value, torch.Tensor) else value for value in inputs)

    expected = _run(reference, inputs, "off")
    actual = _run(candidate, candidate_inputs, mode)
    atol, rtol = (2e-5, 2e-5) if device == "cpu" else (8e-2, 8e-2)
    for name, got, want in zip(("output", "input gradient", "LoRA up gradient"), actual, expected):
        torch.testing.assert_close(got.float(), want.float(), atol=atol, rtol=rtol, msg=lambda detail: f"{name}: {detail}")
    torch.testing.assert_close(
        candidate_lora.lora_down.weight.grad.float(),
        reference_lora.lora_down.weight.grad.float(),
        atol=atol,
        rtol=rtol,
    )
    set_dit_triton_fusion_mode(None)


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_checkpoint_recompute_matches_direct(mode):
    block = _block("cpu", torch.float32)
    direct = copy.deepcopy(block)
    block_lora = LoRAModule("checkpoint", block.mlp.layer1, lora_dim=4, alpha=4)
    direct_lora = LoRAModule("direct", direct.mlp.layer1, lora_dim=4, alpha=4)
    direct_lora.load_state_dict(block_lora.state_dict())
    block_lora.apply_to()
    direct_lora.apply_to()
    block._test_lora = block_lora
    direct._test_lora = direct_lora
    inputs = _inputs("cpu", torch.float32)
    checkpoint_inputs = tuple(value.detach().clone().requires_grad_(value.requires_grad) if isinstance(value, torch.Tensor) else value for value in inputs)
    expected = _run(direct, inputs, mode)
    actual = _run(block, checkpoint_inputs, mode, checkpointed=True)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)
    set_dit_triton_fusion_mode(None)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_batched_adaln_boundaries_and_norm_hooks(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(31)
    block = Block(128, 128, 2, use_adaln_lora=True, adaln_lora_dim=8).to(device)
    params = attention_dispatch.AttentionParams.create_attention_params("torch")
    states = torch.randn(2, 1, 6, 1, 128, device=device, requires_grad=True)
    emb = torch.randn(2, 1, 128, device=device)
    context = torch.randn(2, 4, 128, device=device)
    adaln = torch.randn(2, 1, 384, device=device, requires_grad=True)
    calls = []
    kernel = eager_fusion.fused_residual_gate_norm_mod

    def record(*args, **kwargs):
        residual, normalized = kernel(*args, **kwargs)
        assert residual.shape == normalized.shape == states.shape
        assert residual.dtype == normalized.dtype == states.dtype
        calls.append(kwargs["is_rms"])
        return residual, normalized

    def run(mode):
        set_dit_triton_fusion_mode(mode)
        output = block(states, emb, context, params, None, adaln)
        return output, *torch.autograd.grad(output.square().mean(), (states, adaln))

    monkeypatch.setattr(eager_fusion, "fused_residual_gate_norm_mod", record)
    try:
        expected = run("off")
        torch.testing.assert_close(run("norm"), expected, atol=2e-5, rtol=2e-5)
        assert calls == [False, False]
        calls.clear()
        with block.layer_norm_cross_attn.register_forward_hook(lambda module, args, output: -output):
            hooked = run("off")
            torch.testing.assert_close(run("norm"), hooked, atol=2e-5, rtol=2e-5)
        assert calls == [False]
    finally:
        set_dit_triton_fusion_mode(None)


def test_qknorm_rope_ignores_jetfire_weight_marker(monkeypatch):
    attention = torch.nn.Module()
    attention.is_selfattn = True
    attention.qkv_format = "bshd"
    attention.qkv_proj = torch.nn.Linear(16, 48, bias=False)
    attention.qkv_proj._jetfire_input_format = "e8m0"
    attention.q_norm = torch.nn.LayerNorm(8)
    attention.k_norm = torch.nn.LayerNorm(8)
    q = torch.randn(1, 3, 2, 8)
    k = torch.randn_like(q)
    rope = (torch.ones(3, 4), torch.zeros(3, 4))
    expected = (q + 1, k + 1)
    monkeypatch.setattr(eager_fusion, "fused_qknorm_rope_cos_sin", lambda *args, **kwargs: expected)
    set_dit_triton_fusion_mode("rope")
    try:
        actual = eager_fusion.qknorm_rope(attention, q, k, rope)
        assert actual[0] is expected[0] and actual[1] is expected[1]
    finally:
        set_dit_triton_fusion_mode(None)


def test_layernorm_and_residual_fusion_allow_other_jetfire_groups(monkeypatch):
    class DummyBlock:
        _jetfire_fused_enabled = True
        fp32_residual = False

    block = DummyBlock()
    x = torch.randn(1, 1, 2, 2, 8)
    scale, shift = torch.randn(1, 1, 1, 1, 8), torch.randn(1, 1, 1, 1, 8)
    norm = torch.nn.LayerNorm(8, elementwise_affine=False)
    calls = []
    monkeypatch.setattr(eager_fusion, "fused_layernorm_mod", lambda *args, **kwargs: calls.append("norm") or x)
    monkeypatch.setattr(eager_fusion, "fused_residual_gate", lambda *args, **kwargs: calls.append("residual") or x)
    set_dit_triton_fusion_mode("norm")
    try:
        torch.testing.assert_close(
            eager_fusion.layernorm_mod(block, x, norm, scale, shift, flatten=False), x
        )
        assert eager_fusion.residual_gate(block, x, x, x) is x
    finally:
        set_dit_triton_fusion_mode(None)
    assert calls == ["norm", "residual"]


@pytest.mark.parametrize("jetfire_group", [None, "qkv", "cross"])
def test_residual_gate_norm_mod_uses_only_relevant_jetfire_group(monkeypatch, jetfire_group):
    class DummyBlock:
        _jetfire_fused_enabled = True

        def _gated_residual_add(self, x, gate, branch):
            return x + gate * branch

    block = DummyBlock()
    if jetfire_group is not None:
        setattr(block, f"_jetfire_{jetfire_group}_ok", True)
    x = torch.randn(1, 1, 2, 2, 8)
    branch = torch.randn_like(x)
    gate = torch.randn_like(x)
    norm = torch.nn.LayerNorm(8, elementwise_affine=False)
    scale, shift = torch.randn(1, 8), torch.randn(1, 8)
    calls = []

    def fused(*args, **kwargs):
        calls.append(True)
        return args[0] + args[1], args[0]

    monkeypatch.setattr(eager_fusion, "fused_residual_gate_norm_mod", fused)
    set_dit_triton_fusion_mode("norm")
    try:
        result, normalized = eager_fusion.residual_gate_norm_mod(
            block, x, gate, branch, norm, scale, shift, group="cross", bypass=False
        )
    finally:
        set_dit_triton_fusion_mode(None)
    if jetfire_group in {"qkv", "cross"}:
        assert normalized is None
        torch.testing.assert_close(result, x + gate * branch)
        assert not calls
    else:
        assert normalized is not None
        assert calls


def test_cuda_block_step_time_and_peak_memory_ab():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device does not support BF16")
    for tokens in (800, 4032):
        block = _block(device, torch.bfloat16)
        inputs = _inputs(device, torch.bfloat16, tokens)
        measurements = {}
        for mode in ("off", "auto"):
            for value in block.parameters():
                value.grad = None
            inputs[0].grad = None
            set_dit_triton_fusion_mode(mode)
            params = attention_dispatch.AttentionParams.create_attention_params("torch")
            block(inputs[0], inputs[1], inputs[2], params, inputs[4], inputs[3]).float().square().mean().backward()
            inputs[0].grad = None
            for value in block.parameters():
                value.grad = None
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            for _ in range(2):
                block(inputs[0], inputs[1], inputs[2], params, inputs[4], inputs[3]).float().square().mean().backward()
                inputs[0].grad = None
                for value in block.parameters():
                    value.grad = None
            torch.cuda.synchronize()
            measurements[mode] = (
                (time.perf_counter() - started) * 500,
                torch.cuda.max_memory_allocated() / (1024**2),
            )
        print(f"tokens={tokens} eager_ms,peak_mib={measurements}")
        del block, inputs
        torch.cuda.empty_cache()
    set_dit_triton_fusion_mode(None)
