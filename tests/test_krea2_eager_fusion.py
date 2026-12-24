"""Krea-2 eager dispatch, adapter gradients and a single-block CUDA A/B."""

from collections import Counter
from statistics import median
from time import perf_counter

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from library import ops
from library.models.krea2_raw import dit, eager_fusion
from networks.lora_modules.lora import LoRAModule


CUDA_BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
DEVICES = ["cpu", "cuda"] if CUDA_BF16 else ["cpu"]


@pytest.fixture(autouse=True)
def reset_fusion(monkeypatch):
    monkeypatch.delenv("DRAGON_DIT_TRITON_FUSION", raising=False)
    monkeypatch.setattr(ops.fusion_config, "_RUNTIME_FUSION_MODE", None)
    torch.manual_seed(732)


def _inputs(block, length=32, batch=2):
    weight = block.attn.wq.weight
    options = dict(device=weight.device, dtype=weight.dtype)
    hidden = torch.randn(batch, length, block.features, **options).requires_grad_()
    vec = (0.3 * torch.randn(batch, 1, 6 * block.features, **options)).requires_grad_()
    width = block.attn.headdim
    spatial = 6 * (width // 16)
    position = torch.randint(0, 64, (batch, length, 3), device=weight.device).float()
    freqs = dit.PositionalEncoding(block.features, [width - 2 * spatial, spatial, spatial], theta=1e3)(position)
    return hidden, vec, freqs


def _tiny(device="cpu", bias=False):
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    block = dit.SingleStreamBlock(128, 4, 2, kvheads=1, bias=bias).to(device, dtype).requires_grad_(False)
    for norm in (block.prenorm, block.postnorm, block.attn.qknorm.qnorm, block.attn.qknorm.knorm):
        norm.scale.normal_(std=0.2).requires_grad_()
        norm.eps = 0.003
    return block


def _adapters(block):
    adapters = nn.ModuleList()
    for name in ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "mlp.gate", "mlp.up"):
        layer = block.get_submodule(name)
        adapter = LoRAModule(name, layer, lora_dim=4, alpha=4)
        adapter.apply_to()
        adapter.to(layer.weight.device)
        with torch.no_grad():
            adapter.lora_up.weight.normal_(std=0.04)
        adapters.append(adapter)
    return adapters


def _observe(monkeypatch):
    calls = Counter()

    def watch(owner, name):
        original = getattr(owner, name)

        def counted(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, counted)

    for name in ("fused_rmsnorm_mod", "fused_residual_gate", "fused_residual_gate_norm_mod", "fused_swiglu",
                 "fused_sigmoid_gate_mul", "fused_qknorm_rope_2x2"):
        watch(ops, name)
    watch(ops.FrozenPackedLinear, "forward")
    return calls


class _ProjectionStub(nn.Module):
    def __init__(self, layer, *, jetfire=False):
        super().__init__()
        self.layer = layer
        if jetfire:
            self._jetfire_base_forward = layer.forward

    @property
    def weight(self):
        return self.layer.weight

    @property
    def bias(self):
        return self.layer.bias

    def forward(self, hidden):
        return self.layer(hidden)


def _compare(actual, expected, *, bf16):
    errors = []
    for result, reference in zip(actual, expected, strict=True):
        assert result.dtype == reference.dtype and result.shape == reference.shape
        assert torch.isfinite(result).all() and reference.float().norm() > 0
        error = (result.float() - reference.float()).norm() / reference.float().norm()
        errors.append(error.item())
        if bf16:
            assert error < 0.03, errors
        else:
            torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)
    return max(errors)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["norm", "act", "rope", "auto", "pack", "all"])
def test_checkpoint_and_lora_gradients(device, mode, monkeypatch):
    block = _tiny(device, bias=True)
    adapters = _adapters(block)
    inputs = _inputs(block)
    upstream = torch.randn_like(inputs[0])
    targets = (*inputs[:2], *(param for param in block.parameters() if param.requires_grad), *adapters.parameters())
    original_keys = tuple(block.state_dict())
    calls = _observe(monkeypatch)

    def run():
        result = checkpoint(block, *inputs, use_reentrant=False)
        return result.detach(), *torch.autograd.grad(result, targets, upstream)

    expected = run()
    assert not calls
    ops.set_dit_triton_fusion_mode(mode)
    packed = mode in ("pack", "all")
    assert eager_fusion.install_krea2_packed_projections(block) == (2 if packed else 0)
    actual = run()
    error = _compare(actual, expected, bf16=device == "cuda")
    print(f"{device} {mode} max relative L2 (output and gradients)={error:.6g}")
    assert tuple(block.state_dict()) == original_keys
    assert bool(calls["forward"]) == packed
    for name in ("fused_rmsnorm_mod", "fused_residual_gate", "fused_residual_gate_norm_mod"):
        assert bool(calls[name]) == (mode in ("norm", "auto", "all"))
    for name in ("fused_swiglu", "fused_sigmoid_gate_mul"):
        assert bool(calls[name]) == (mode in ("act", "auto", "all"))
    assert bool(calls["fused_qknorm_rope_2x2"]) == (device == "cuda" and mode in ("rope", "auto", "all"))
    ops.set_dit_triton_fusion_mode("off")
    calls.clear()
    torch.testing.assert_close(block(*inputs), expected[0], atol=0, rtol=0)
    assert not calls


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("simplify", [False, True])
def test_residual_modulate_mlp_checkpoint(device, simplify, monkeypatch):
    monkeypatch.setattr(dit, "_PP_SIMPLIFY", simplify)
    monkeypatch.setattr(dit, "_PP_MLP_CKPT", True)
    monkeypatch.setattr(dit, "_PP_MLP_CHUNKS", 4)
    block = _tiny(device)
    block.enable_gradient_checkpointing()
    hidden, vec, freqs = _inputs(block)
    inputs = hidden.transpose(0, 1).contiguous().transpose(0, 1), vec, freqs
    block.attn.wo.register_forward_hook(lambda module, args, out: out.transpose(0, 1).contiguous().transpose(0, 1))
    upstream = torch.randn_like(inputs[0])

    def run():
        output = block(*inputs)
        return output.detach(), *torch.autograd.grad(output, (*inputs[:2], block.postnorm.scale), upstream)

    expected = run()
    calls = _observe(monkeypatch)
    ops.set_dit_triton_fusion_mode("norm")
    _compare(run(), expected, bf16=device == "cuda")
    assert calls["fused_residual_gate_norm_mod"] == 2
    assert calls["fused_rmsnorm_mod"] == (2 if simplify else 3)


def test_postnorm_hook_preserves_module_call(monkeypatch):
    block = _tiny()
    inputs = _inputs(block)
    hooked = []
    block.postnorm.register_forward_hook(lambda *args: hooked.append(True))
    calls = _observe(monkeypatch)
    ops.set_dit_triton_fusion_mode("norm")
    block(*inputs)
    assert hooked == [True]
    assert not calls["fused_residual_gate_norm_mod"]
    assert calls["fused_residual_gate"] == 2


@pytest.mark.parametrize("device", DEVICES)
def test_fp32_residual_keeps_original_path(device, monkeypatch):
    block = _tiny(device)
    block.fp32_residual = True
    inputs = _inputs(block)
    reference = block(*inputs)
    calls = _observe(monkeypatch)
    ops.set_dit_triton_fusion_mode("all")
    assert eager_fusion.install_krea2_packed_projections(block) == 0
    actual = block(*inputs)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert not calls


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fallback", [None, "off", "hook", "q_hook", "no_freqs"])
def test_attention_preparation_chunk_count(device, fallback, monkeypatch):
    monkeypatch.setattr(dit, "_PP_SIMPLIFY", False)
    block = _tiny(device)
    hidden, vec, freqs = _inputs(block, 2048, 1)
    lengths = []
    block.attn.wq.register_forward_pre_hook(lambda module, args: lengths.append(args[0].size(1)))
    hooked = []
    if fallback in ("hook", "q_hook"):
        target = block.attn.qknorm if fallback == "hook" else block.attn.qknorm.qnorm
        target.register_forward_hook(lambda *args: hooked.append(True))
    if fallback == "no_freqs":
        freqs = None
    ops.set_dit_triton_fusion_mode("off" if fallback == "off" else "rope")
    calls = _observe(monkeypatch)
    result = block(hidden, vec, freqs)
    fused = device == "cuda" and fallback is None
    assert lengths == ([2048] if fused else [512] * 4)
    assert calls["fused_qknorm_rope_2x2"] == int(fused)
    assert len(hooked) == (4 if fallback in ("hook", "q_hook") else 0)
    assert torch.isfinite(result).all()


def test_pack_lifetime_and_late_changes():
    block = _tiny(bias=True)
    inputs = _inputs(block)
    ops.set_dit_triton_fusion_mode("pack")
    with torch.inference_mode():
        assert eager_fusion.install_krea2_packed_projections(block) == 2
    packed = block.attn._krea_packed
    assert eager_fusion.install_krea2_packed_projections(block) == 2
    assert block.attn._krea_packed is packed
    assert block.attn.wk.weight.is_set_to(packed.weight.split(packed.split_sizes)[1])
    block(*inputs).sum().backward()
    assert inputs[0].grad is not None
    block.attn.wk.weight = nn.Parameter(torch.zeros_like(block.attn.wk.weight), requires_grad=False)
    assert eager_fusion.for_block(block).qkvg is None
    assert eager_fusion.install_krea2_packed_projections(block) == 2
    hook = block.mlp.up.register_forward_hook(lambda module, args, output: output + 1)
    assert eager_fusion.for_block(block).gate_up is None
    hook.remove()
    block.double()
    assert not hasattr(block.attn, "_krea_packed") and not hasattr(block.mlp, "_krea_packed")


def test_pack_skips_trainable_custom_and_quantized_projections():
    ops.set_dit_triton_fusion_mode("all")
    block = _tiny()
    block.attn.wk.weight.requires_grad_()
    block.mlp.up.forward = lambda hidden: hidden
    assert eager_fusion.install_krea2_packed_projections(block) == 0
    assert block.attn.wk.weight.requires_grad
    block = _tiny()
    block.attn._jetfire_fused_enabled = True
    assert eager_fusion.for_block(block) is not None
    assert eager_fusion.for_block(block).qkvg is None
    assert eager_fusion.install_krea2_packed_projections(block) == 1
    assert eager_fusion.for_block(block).gate_up is not None
    block.mlp._jetfire_fused_enabled = True
    assert eager_fusion.install_krea2_packed_projections(block) == 0
    block = _tiny()
    block.mlp.up = nn.Identity()
    assert eager_fusion.for_block(block) is not None
    assert eager_fusion.install_krea2_packed_projections(block) == 1
    assert eager_fusion.for_block(block).gate_up is None


def test_quantized_projections_keep_activation_fusions(monkeypatch):
    block = _tiny()
    for owner, names in (
        (block.attn, ("wq", "wk", "wv", "gate", "wo")),
        (block.mlp, ("gate", "up", "down")),
    ):
        for name in names:
            layer = getattr(owner, name)
            setattr(owner, name, _ProjectionStub(layer, jetfire=name == "wq"))

    ops.set_dit_triton_fusion_mode("auto")
    fusion = eager_fusion.for_block(block)
    assert fusion is not None
    assert fusion.norm and fusion.act and fusion.rope
    assert eager_fusion.install_krea2_packed_projections(block) == 0

    calls = _observe(monkeypatch)
    hidden, vec, freqs = _inputs(block)
    result = block(hidden, vec, freqs)
    assert torch.isfinite(result).all()
    assert calls["fused_residual_gate_norm_mod"] == 1


def test_jetfire_fused_projections_keep_non_colliding_activation_fusions():
    block = _tiny()
    block._jetfire_fused_enabled = True
    block.attn._jetfire_fused_enabled = True
    block.mlp._jetfire_fused_enabled = True
    ops.set_dit_triton_fusion_mode("all")
    fusion = eager_fusion.for_block(block)
    assert fusion is not None
    assert fusion.norm and fusion.act and fusion.rope
    assert fusion.qkvg is None and fusion.gate_up is None
    assert eager_fusion.install_krea2_packed_projections(block) == 0


def test_auto_install_after_lora_in_dit_loop():
    model = dit.SingleStreamDiT(dit.SingleMMDiTConfig(
        features=128, tdim=8, txtdim=32, heads=4, multiplier=2, layers=1,
        patch=2, channels=2, kvheads=1, txtheads=1, txtkvheads=1,
    )).requires_grad_(False)
    block = model.blocks[0]
    adapters = _adapters(block)
    inputs = _inputs(block)
    reference = model._run_blocks(*inputs, None)
    ops.set_dit_triton_fusion_mode("pack")
    result = model._run_blocks(*inputs, None)
    torch.testing.assert_close(result, reference)
    assert block.attn._krea_packed.split_sizes == (128, 32, 32, 128)
    assert all(grad.norm() > 0 for grad in torch.autograd.grad(result.sum(), adapters.parameters()))


@pytest.mark.skipif(not CUDA_BF16, reason="requires native CUDA BF16")
@pytest.mark.benchmark
def test_real_width_rope_checkpoint_ab(monkeypatch, capsys):
    monkeypatch.setattr(dit, "_PP_SIMPLIFY", False)
    monkeypatch.setattr(dit, "_PP_MLP_CKPT", True)
    monkeypatch.setattr(dit, "_PP_MLP_CHUNKS", 8)
    with torch.device("meta"):
        block = dit.SingleStreamBlock(6144, 48, 4, kvheads=12).bfloat16()
    block.to_empty(device="cuda").requires_grad_(False)
    for module in block.modules():
        if isinstance(module, nn.Linear):
            module.reset_parameters()
        elif isinstance(module, dit.RMSNorm):
            module.scale.normal_(std=0.1)
    block.mod.lin.zero_()
    block.enable_gradient_checkpointing()
    inputs = _inputs(block, 2048, 1)
    upstream = torch.randn_like(inputs[0])

    def step():
        output = block(*inputs)
        return output.detach(), *torch.autograd.grad(output, inputs[:2], upstream)

    modes = ("off", "rope", "rope,norm")
    errors = {}
    for mode in modes:
        ops.set_dit_triton_fusion_mode(mode)
        for _ in range(3):
            values = step()
        if mode == "off":
            reference = tuple(value.cpu() for value in values)
        else:
            errors[mode] = _compare(tuple(value.cpu() for value in values), reference, bf16=True)
        del values

    timings = {mode: [] for mode in modes}
    peaks = {mode: [] for mode in modes}
    for mode in (*modes, *reversed(modes)):
        ops.set_dit_triton_fusion_mode(mode)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(5):
            start = perf_counter()
            step()
            torch.cuda.synchronize()
            timings[mode].append((perf_counter() - start) * 1000)
        peaks[mode].append((torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20))
    with capsys.disabled():
        print(f"\n{torch.cuda.get_device_properties(0)} BF16 B=1 L=2048 D=6144 GQA=48:12 "
              f"block fwd+bwd, warmup=3, ABCCBA 5 steps/window, max relative L2={errors}")
        for mode, times in timings.items():
            print(f"{mode}: ms={[round(value, 3) for value in times]}, median={median(times):.3f} ms, "
                  f"peak MiB (allocated, reserved)={peaks[mode]}")
        for mode in modes[1:]:
            print(f"off/({mode}) speedup={median(timings['off']) / median(timings[mode]):.3f}x")
