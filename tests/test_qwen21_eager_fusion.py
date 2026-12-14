"""Real Qwen 2.1 joint-sequence block, LoRA, cache, checkpoint and CUDA A/B."""

from __future__ import annotations

import gc
from statistics import median
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from diffusers.models.transformers.transformer_qwenimage21 import (
    QwenImage21AttnProcessor,
    QwenImage21KVLayerCache,
    QwenImage21Rope,
    QwenImage21Transformer2DModel,
    QwenImage21TransformerBlock,
    apply_rotary_emb_qwen,
)
from library import ops
from library.models.qwen_image_2_1.eager_fusion import install_qwen_image_2_1_eager_fusion
from library.models.qwen_image_2_1.family import forward_for_loss
from library.models.qwen_image_2_1.fused_mlp import FrozenQwenImage21SwiGLU
from library.models.qwen_image_2_1.packed_qkv import prepare_projected_qkv
from library.models.qwen_image_2_1.training_blocks import install_training_block_projections
from networks.lora_modules.lora import LoRAModule


@pytest.fixture(autouse=True)
def _reset_mode(monkeypatch):
    monkeypatch.delenv("DRAGON_DIT_TRITON_FUSION", raising=False)
    ops.set_dit_triton_fusion_mode(None)
    yield
    ops.set_dit_triton_fusion_mode(None)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device(request.param)


def _model(device, *, mlp_lora=False, width=64, head_dim=16):
    torch.manual_seed(142)
    model = nn.Module()
    model.enable_gradient_checkpointing = lambda: None
    with torch.device(device):
        block = QwenImage21TransformerBlock(width, width // head_dim, head_dim).bfloat16()
        block.requires_grad_(False)
        block.attn.norm_q.weight.uniform_(0.5, 1.5)
        block.attn.norm_k.weight.uniform_(0.5, 1.5)
    model.transformer_blocks = nn.ModuleList([block])
    layers = [block.attn.to_q, block.attn.to_k, block.attn.to_v]
    if mlp_lora:
        layers.extend([block.img_mlp.gate_layer, block.img_mlp.proj])
    loras = []
    for index, layer in enumerate(layers):
        lora = LoRAModule(f"projection_{index}", layer, lora_dim=4, alpha=4).to(device, torch.bfloat16)
        lora.apply_to()
        with torch.no_grad():
            lora.lora_up.weight.normal_(std=0.05)
        loras.append(lora)
    return model, SimpleNamespace(unet_loras=loras)


def _install(model, network, mode, *, packed=False, **kwargs):
    args = SimpleNamespace(
        model_family="qwen_image_2_1", dit_triton_fusion=mode, gradient_checkpointing=True,
        qwen_fused_projections="all" if packed else "off", **kwargs,
    )
    counts = install_training_block_projections(args, model, network)
    assert counts == ((1, 1) if packed else (0, 0))


def _inputs(device, width=64, axes=(4, 6, 6)):
    image = torch.tensor([False] * 3 + [True] * 4 + [False] * 2 + [True] * 8, device=device)
    rotary = QwenImage21Rope(10000, list(axes))([(1, 2, 2), (1, 2, 4)], image, device)
    valid = torch.ones(2, 17, device=device, dtype=torch.bool)
    valid[1, 2] = False
    return (
        torch.randn(2, 17, width, dtype=torch.bfloat16, device=device),
        torch.randn(3, 4 * width, dtype=torch.bfloat16, device=device), rotary, valid,
    )


def _run(block, network, inputs, *, recompute=False, cached=False):
    states, modulation, rotary, valid = inputs
    states = states.detach().requires_grad_()
    modulation = modulation.detach().requires_grad_()
    mask = torch.arange(17, device=states.device) >= 9
    cache = QwenImage21KVLayerCache() if cached else None
    args = (
        states, modulation, rotary, None, mask, cache, "extract" if cached else None,
        slice(0, 9) if cached else None, [(0, 3, True), (3, 7, False), (7, 9, True)], valid,
    )
    output = checkpoint(block, *args, use_reentrant=False) if recompute else block(*args)
    results = [output[:, :9], output[:, 9:]]
    if cached:
        decoded = block(
            states[:, 9:], modulation, rotary[9:], valid[:, None, None], mask[9:], cache, "cached",
        )
        results.extend([*cache.get(), decoded])
        torch.testing.assert_close(decoded, output[:, 9:], rtol=0.02, atol=0.02)
    loss = output.float().square().sum()
    if cached:
        loss = loss + decoded.float().square().sum()
    params = [param for lora in network.unet_loras for param in lora.parameters() if param.requires_grad]
    gradients = torch.autograd.grad(loss, [states, modulation, *params])
    assert len(params) == 2 * len(network.unet_loras)
    assert all(grad.isfinite().all() and grad.count_nonzero() for grad in gradients)
    return [tensor.detach() for tensor in results], gradients


def _relative(actual, reference):
    assert len(actual) == len(reference)
    ratios = []
    for got, expected in zip(actual, reference):
        assert got.shape == expected.shape and got.dtype == expected.dtype
        ratios.append((got.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))
    return torch.stack(ratios).max().item()


@pytest.mark.parametrize("mode", ["auto", "all"])
@pytest.mark.parametrize("variant", ["split", "packed", "mlp_lora"])
def test_joint_block_and_lora_gradients(device, mode, variant):
    model, network = _model(device, mlp_lora=variant == "mlp_lora")
    block = model.transformer_blocks[0]
    inputs = _inputs(device)
    _install(model, network, "off")
    assert "forward" not in vars(block) and type(block.attn.processor) is QwenImage21AttnProcessor
    reference, grads = _run(block, network, inputs, cached=True)
    _install(model, network, mode, packed=variant == "packed")
    assert "forward" in vars(block) and type(block.attn.processor) is not QwenImage21AttnProcessor
    assert isinstance(block.img_mlp, FrozenQwenImage21SwiGLU) == (
        variant == "packed" or (variant == "split" and mode == "all")
    )
    actual, actual_grads = _run(block, network, inputs, cached=True)
    fwd_error, bwd_error = _relative(actual, reference), _relative(actual_grads, grads)
    print(f"{device} {mode} {variant} BF16 max rel_l2 fwd={fwd_error:.6f} bwd={bwd_error:.6f}")
    assert fwd_error < 0.02 and bwd_error < 0.05
    direct, direct_grads = _run(block, network, inputs)
    replay, replay_grads = _run(block, network, inputs, recompute=True)
    torch.testing.assert_close(replay, direct, rtol=0, atol=0)
    torch.testing.assert_close(replay_grads, direct_grads, rtol=0, atol=0)


def test_edit_non_power_of_two_norm_and_lora_gradients(device, monkeypatch):
    width = 3072
    model, network = _model(device, mlp_lora=True, width=width, head_dim=128)
    block = model.transformer_blocks[0]
    inputs = _inputs(device, width, (16, 56, 56))
    expected, grads = _run(block, network, inputs)
    _install(model, network, "norm")
    calls = []
    kernel = ops.fused_residual_gate_norm_mod
    first_norm = ops.fused_layernorm_mod

    def record_first(*args, **kwargs):
        calls.append("img_norm1")
        return first_norm(*args, **kwargs)

    def record(states, output, gate, weight, scale, **kwargs):
        assert gate.shape == scale.shape == (3, width)
        assert not kwargs["is_rms"] and kwargs["tanh_gate"]
        calls.append(kwargs["sample_ids"].reshape(2, 17))
        return kernel(states, output, gate, weight, scale, **kwargs)

    monkeypatch.setattr(ops, "fused_layernorm_mod", record_first)
    monkeypatch.setattr(ops, "fused_residual_gate_norm_mod", record)
    actual, actual_grads = _run(block, network, inputs)
    assert len(calls) == 2 and calls[0] == "img_norm1"
    assert calls[1][:, :9].eq(2).all()
    assert calls[1][:, 9:].eq(torch.arange(2, device=device)[:, None]).all()
    fwd_error, bwd_error = _relative(actual, expected), _relative(actual_grads, grads)
    print(f"{device} Edit D={width} BF16 max rel_l2 fwd={fwd_error:.6f} bwd={bwd_error:.6f}")
    assert fwd_error < 0.02 and bwd_error < 0.05


def test_edit_autocast_image_text_and_reference_gradients(device):
    torch.manual_seed(508)
    model = QwenImage21Transformer2DModel(
        num_layers=1, attention_head_dim=16, num_attention_heads=4, axes_dims_rope=(4, 6, 6),
    ).to(device, torch.bfloat16).requires_grad_(False)
    model.enable_gradient_checkpointing()
    latents = torch.randn(1, 64, 2, 4, device=device, requires_grad=True)
    text = torch.randn(1, 6, 4096, device=device, requires_grad=True)
    reference = torch.randn(1, 64, 2, 2, device=device, requires_grad=True)
    slots = torch.tensor([[False, False, True, False, False, False]], device=device)

    def run():
        with torch.autocast(device.type, dtype=torch.bfloat16):
            prediction = forward_for_loss(
                model, latents, text, torch.ones_like(slots), torch.tensor([0.3], device=device),
                reference_latents=reference, image_slot_mask=slots,
            )
        grads = torch.autograd.grad(prediction.float().square().sum(), [latents, text, reference])
        assert all(grad.count_nonzero() for grad in grads)
        return prediction.detach(), grads

    expected, grads = run()
    ops.set_dit_triton_fusion_mode("auto")
    install_qwen_image_2_1_eager_fusion(model)
    actual, actual_grads = run()
    assert _relative([actual], [expected]) < 0.02
    assert _relative(actual_grads, grads) < 0.05


def test_rope_adjacent_complex_pairs_and_norm_hooks(device):
    model, _ = _model(device)
    attn = model.transformer_blocks[0].attn.float()
    _, _, rotary, _ = _inputs(device)
    projected = tuple(torch.randn(2, 17, 64, device=device, requires_grad=True) for _ in range(3))
    ops.set_dit_triton_fusion_mode("rope")
    actual = prepare_projected_qkv(attn, projected, rotary, None, None, None)
    for result, raw, norm in zip(actual[:2], projected, (attn.norm_q, attn.norm_k)):
        expected = apply_rotary_emb_qwen(norm(raw.view(2, 17, 4, 16)), rotary, use_real=False)
        torch.testing.assert_close(result, expected, atol=2e-6, rtol=2e-6)
    with attn.norm_q.register_forward_hook(lambda _module, _args, output: output * 0):
        hooked = prepare_projected_qkv(attn, projected, rotary, None, None, None)
        assert hooked[0].count_nonzero() == 0


@pytest.mark.parametrize("reason", ["compile", "mixed_nf4", "qtip", "segmented"])
def test_training_exclusions(reason):
    model, network = _model("cpu")
    block = model.transformer_blocks[0]
    if reason == "mixed_nf4":
        model._mixed_nf4_family = "qwen_image_2_1"
    if reason == "qtip":
        model._qtip_family = "qwen_image_2_1"
    segmented = reason == "segmented"
    if segmented:
        model.gradient_checkpointing = True
        model._gradient_checkpointing_func = checkpoint
    _install(
        model, network, "all", packed=segmented, torch_compile=reason == "compile",
        qwen_saved_projection_blocks=int(segmented), qwen_projection_budget_mib=int(segmented),
    )
    if segmented:
        assert block._qwen_segmented_forward.original_forward.__func__ is QwenImage21TransformerBlock.forward
        assert block.attn._disable_eager_fusion and block.img_mlp._disable_eager_fusion
    elif reason in {"mixed_nf4", "qtip"}:
        assert "forward" in vars(block) and "forward" in vars(block.img_mlp)
        assert type(block.attn.processor) is not QwenImage21AttnProcessor
    else:
        assert "forward" not in vars(block) and "forward" not in vars(block.img_mlp)
        assert type(block.attn.processor) is QwenImage21AttnProcessor


@pytest.mark.parametrize("variant", ["mixed_nf4", "qtip", "jetfire"])
def test_quantized_projection_keeps_activation_and_rope_fusion(monkeypatch, variant):
    model, _ = _model("cpu")
    block = model.transformer_blocks[0]
    if variant == "mixed_nf4":
        model._mixed_nf4_family = "qwen_image_2_1"
    elif variant == "qtip":
        model._qtip_family = "qwen_image_2_1"
    else:
        block.attn.to_q._jetfire_fused_enabled = True
    calls = []
    monkeypatch.setattr(ops, "fused_swiglu", lambda gate, up: calls.append("act") or gate * up)
    ops.set_dit_triton_fusion_mode("all")
    assert install_qwen_image_2_1_eager_fusion(model, pack_linears=True) == 1
    assert "forward" in vars(block) and "forward" in vars(block.img_mlp)
    assert not isinstance(block.img_mlp, FrozenQwenImage21SwiGLU)
    assert type(block.attn.processor) is not QwenImage21AttnProcessor
    block.img_mlp(torch.randn(1, 2, 64, dtype=torch.bfloat16))
    assert calls == ["act"]


@pytest.mark.parametrize("restore_mode", ["foreach", "slab"])
def test_pack_precedes_real_swap_master_capture(restore_mode):
    from library.models.qwen_image_2_1.block_swap import enable_qwen_image_2_1_block_swap

    models = [_model("cpu") for _ in range(3)]
    model, network = models[0]
    model.transformer_blocks = nn.ModuleList([item.transformer_blocks[0] for item, _ in models])
    network.unet_loras = [lora for _, item_network in models for lora in item_network.unet_loras]
    enable_qwen_image_2_1_block_swap(model, 1, torch.device("cpu"), restore_mode=restore_mode)
    offloader = model.offloader
    assert offloader._cpu_weight_masters is None
    assert all(entry is None for entry in offloader._block_module_maps)
    args = SimpleNamespace(
        model_family="qwen_image_2_1", dit_triton_fusion="all", qwen_fused_projections="off",
        block_swap_transfer_dtype="bf16",
    )
    install_training_block_projections(args, model, network)
    assert all(isinstance(block.img_mlp, FrozenQwenImage21SwiGLU) for block in model.transformer_blocks)
    assert all("packed_qkv" in block.attn._modules for block in model.transformer_blocks)
    assert offloader._cpu_weight_masters is None
    model.offloader.prepare_block_devices_before_forward(model.transformer_blocks, free_cache=False)
    assert len(offloader._cpu_weight_masters) == 3
    for block_masters in offloader._cpu_weight_masters:
        assert "attn.packed_qkv" in block_masters
        assert "img_mlp.gate_up" in block_masters
        assert not any(name in block_masters for name in ("attn.to_q", "attn.to_k", "attn.to_v"))


def test_uninspectable_offloader_skips_pack_but_keeps_eager_fusions():
    model, network = _model("cpu")
    model.offloader = SimpleNamespace()
    ops.set_dit_triton_fusion_mode("all")

    assert install_qwen_image_2_1_eager_fusion(model, network=network) == 1
    block = model.transformer_blocks[0]
    assert not isinstance(block.img_mlp, FrozenQwenImage21SwiGLU)
    assert "packed_qkv" not in block.attn._modules
    assert "forward" in vars(block)
    assert "forward" in vars(block.img_mlp)
    assert type(block.attn.processor) is not QwenImage21AttnProcessor


def test_unsupported_qkv_adapter_skips_only_qkv_packing():
    model, network = _model("cpu")
    network.unet_loras[0].supports_packed_qkv = False
    _install(model, network, "all")
    block = model.transformer_blocks[0]
    assert "packed_qkv" not in block.attn._modules
    assert isinstance(block.img_mlp, FrozenQwenImage21SwiGLU)
    assert "forward" in vars(block)


def test_unmasked_swap_inner_forward_and_trainable_base():
    model, network = _model("cpu")
    block = model.transformer_blocks[0].float().requires_grad_(True)
    for lora in network.unet_loras:
        lora.float()
    adapter = SimpleNamespace(inner_forwards=[block.forward])
    model._qwen_image_2_1_block_swap_adapter = adapter
    states = torch.randn(2, 9, 64, requires_grad=True)
    modulation = torch.randn(2, 256, requires_grad=True)
    expected = block(states, modulation)
    ops.set_dit_triton_fusion_mode("all")
    assert install_qwen_image_2_1_eager_fusion(model) == 1
    assert "forward" not in vars(block)
    actual = adapter.inner_forwards[0](states, modulation)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert block.img_mlp.gate_layer.weight.grad is not None


def test_training_pack_precedes_base_freezing():
    model, network = _model("cpu")
    block = model.transformer_blocks[0].requires_grad_(True)
    _install(model, network, "pack")
    assert isinstance(block.img_mlp, FrozenQwenImage21SwiGLU)
    assert not any(parameter.requires_grad for parameter in block.img_mlp.parameters())
    assert "forward" not in vars(block) and type(block.attn.processor) is QwenImage21AttnProcessor
    fresh, network = _model("cpu")
    install_training_block_projections(SimpleNamespace(model_family="qwen_image_2_1"), fresh, network)
    assert ops.dit_triton_fusion_mode() == "off"


def test_shared_modulation_rows(device):
    model, _ = _model(device)
    block = model.transformer_blocks[0]
    states, modulation, _, _ = _inputs(device)
    mask = torch.arange(17, device=device) >= 9
    expected = block(states, modulation[:2], target_token_mask=mask)
    ops.set_dit_triton_fusion_mode("norm")
    install_qwen_image_2_1_eager_fusion(model)
    actual = block(states, modulation[:2], target_token_mask=mask)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _benchmark_arm(mode):
    gc.collect()
    torch.cuda.empty_cache()
    model, network = _model("cuda", width=4096, head_dim=128)
    _install(model, network, mode)
    block = model.transformer_blocks[0]
    states = torch.randn(1, 1024, 4096, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    modulation = torch.randn(2, 16384, dtype=torch.bfloat16, device="cuda")
    mask = torch.arange(1024, device="cuda") >= 64
    rotary = QwenImage21Rope(10000, [16, 56, 56])([(1, 30, 32)], mask, states.device)

    def step():
        states.grad = None
        for lora in network.unet_loras:
            lora.zero_grad(set_to_none=True)
        result = block(states, modulation, rotary, target_token_mask=mask, segments=[(0, 64, True)])
        result.float().square().mean().backward()

    for _ in range(4):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        step()
    end.record()
    end.synchronize()
    elapsed = start.elapsed_time(end) / 10
    allocated = torch.cuda.max_memory_allocated() / 2**20
    reserved = torch.cuda.max_memory_reserved() / 2**20
    assert states.grad.isfinite().all()
    print(f"{mode} {elapsed:.3f} ms/step peak_allocated={allocated:.1f} MiB peak_reserved={reserved:.1f} MiB")
    return elapsed


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_bf16_block_benchmark():
    print(torch.cuda.get_device_properties(0), torch.__version__, torch.version.cuda)
    print("BF16 Qwen block B=1 S=1024 D=4096 QKV LoRA rank=4, fwd+bwd, warmup=4 measured=10")
    samples = {"off": [], "all": []}
    for _ in range(3):
        for mode, timings in samples.items():
            timings.append(_benchmark_arm(mode))
    print(f"median off={median(samples['off']):.3f} all={median(samples['all']):.3f} ms/step")
