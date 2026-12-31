"""Exercise the retained MOSS tail with real Jetfire CPU products and VJPs."""
from __future__ import annotations

import random
from collections import Counter

import pytest
import torch

from library.models.moss_image import math as moss
from library.models.moss_image import retain_attention as retain
from library.quantization import jetfire_fused_wiring as wiring
from library.quantization import jetfire_triton as jt
from library.quantization import jetfire_wiring
from library.quantization.jetfire_adaptive_policy import DeviceProfile
from library.runtime.block_swap_payload import set_block_swap_payload_placement
from networks.lora_modules.lora import LoRAModule
from tests.test_moss_retain_attention import cpu_attention as cpu_attention


class _CudaFlag(torch.Tensor):
    """Advertise CUDA only to the epilogue selector. Do not propagate the flag."""

    is_cuda = True
    __torch_function__ = torch._C._disabled_torch_function_impl


@pytest.fixture
def cpu_jetfire(monkeypatch):
    profile = DeviceProfile((7, 5), native_loaded=True)
    monkeypatch.setattr(wiring, "_dispatch_profile", lambda device, native_loaded: (profile, False))
    monkeypatch.setattr(wiring, "is_jetfire_cuda_loaded", lambda device: True)
    monkeypatch.setenv("JETFIRE_SM75_FUSED_LORA", "1")
    monkeypatch.setenv("JETFIRE_SM75_FUSED_LORA_MAX_K", "8192")
    monkeypatch.setattr(retain, "norm_fusion_enabled", lambda: True)
    project = wiring._project_prequantized

    def route(module, carrier, *args, **kwargs):
        return project(module, carrier.as_subclass(_CudaFlag), *args, **kwargs)

    monkeypatch.setattr(wiring, "_project_prequantized", route)


def _block(case, dtype, calls):
    block = moss._Block(128, 192, 4).to(dtype)
    down = block.proj["ffn_down"]
    if case == "eager":
        return block, []
    down.requires_grad_(False)
    adapters = []
    for i in range(2 if case == "stack" else 1):
        adapter = LoRAModule(f"down{i}", down, lora_dim=8, alpha=4, dropout=0.2, rank_dropout=0.25)
        torch.nn.init.normal_(adapter.lora_up.weight, std=0.05)
        adapter.apply_to()
        adapters.append(adapter)
    jetfire_wiring._patch_lora_base(
        down, adapters, mode="bidirectional_int8", scale_format="e8m0", backward_scale_format="e8m0",
        pack_device="cpu", block_swap=case == "swap", stochastic_rounding=False,
    )
    if case == "hook":
        down.register_forward_hook(lambda *_: calls.update(["hook"]))
    if case == "swap":
        set_block_swap_payload_placement(down, active=True)
    wiring._bind_group(block, "down", (down,), "e8m0")
    block._jetfire_fused_enabled = block._jetfire_down_ok
    block._jetfire_mlp_ok = False
    return block, adapters


def _count_tail(monkeypatch, calls, modulation):
    product, residual = jt._cpu_product, retain._residual

    def counted_product(left, right, **kw):
        if right.shape == (128, 192):
            calls["gemm" if kw.get("transpose_right") else "dx"] += 1
        return product(left, right, **kw)

    def counted_residual(x, out, gate, use_norm):
        # Count entry to the terminal residual only. The attention residual produces x2.
        if gate.data_ptr() == modulation[:, 5].data_ptr():
            calls["tail"] += 1
        return residual(x, out, gate, use_norm)

    monkeypatch.setattr(jt, "_cpu_product", counted_product)
    monkeypatch.setattr(retain, "_residual", counted_residual)


@pytest.mark.parametrize("case", ["fp16", "fp32", "mixed_gate", "gate", "hook", "stack", "swap", "reject", "eager"])
def test_replay_tail_gradients_and_launches(cpu_attention, cpu_jetfire, monkeypatch, case):
    torch.manual_seed(763)
    calls = Counter()
    dtype = {"fp32": torch.float32, "eager": torch.bfloat16}.get(case, torch.float16)
    block, adapters = _block(case, dtype, calls)
    if case == "fp32":
        # FP32 is a CPU numerical oracle only. Real U3 eligibility is exercised in FP16.
        monkeypatch.setattr(adapters[0], "_can_fuse_epilogue_up", lambda x: True)
        monkeypatch.setattr(wiring, "_allows_fused_lora", lambda *args: True)
    if case == "reject":
        monkeypatch.setattr(adapters[0], "_prepare_fused_epilogue_inputs", lambda x: None)
    x = torch.randn(2, 64, 128, dtype=dtype, requires_grad=True)
    rope = moss._RoPE(32, 10000)(7, 8, 8, "cpu").requires_grad_()
    mod_dtype = torch.float32 if case == "mixed_gate" else dtype
    mod = torch.randn(2, 6, 128, dtype=mod_dtype, requires_grad=case == "gate")
    upstream = torch.randn(2, 128, 64, dtype=mod_dtype).transpose(1, 2)
    params = [p for model in (block, *adapters) for p in model.parameters() if p.requires_grad]
    inputs = (x, rope, *((mod,) if mod.requires_grad else ()), *params)
    _count_tail(monkeypatch, calls, mod)

    def stochastic(module, args, out):
        return out * (0.5 + random.random()) * (torch.rand_like(out) > 0.1)

    for name in ("q", "o"):
        block.proj[name].register_forward_hook(stochastic)
    start = torch.get_rng_state(), random.getstate()
    qkv = retain._pre_attn(block, x, rope, mod, None, use_flash=False)
    flat = retain._attn_fwd_with_lse(*qkv, mode="sdpa")[0].flatten(2)
    expected = retain._post_attn(block, x, flat, mod)
    reference = torch.autograd.grad(expected, (flat, *inputs), upstream)
    assert all(g.isfinite().all() and g.count_nonzero() for g in reference)
    after = torch.get_rng_state(), random.getstate()
    torch.set_rng_state(start[0])
    random.setstate(start[1])
    calls.clear()
    actual = retain.run_retained_attention_block(block, x, rope, mod)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls["gemm"] == int(case != "eager") and calls["tail"] == 1
    assert torch.equal(torch.get_rng_state(), after[0]) and random.getstate() == after[1]
    assert len(actual.grad_fn.saved_tensors) == 5

    attention_backward = retain._attn_bwd_with_lse

    def check_dattn(dout, *args):
        torch.testing.assert_close(dout.flatten(2), reference[0], rtol=0, atol=0)
        calls["dattn"] += 1
        return attention_backward(dout, *args)

    monkeypatch.setattr(retain, "_attn_bwd_with_lse", check_dattn)
    torch.rand(13)
    random.random()
    outer = torch.get_rng_state(), random.getstate()
    skip = case in ("fp16", "fp32", "mixed_gate")
    for keep in (True, False):
        calls.clear()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            grads = torch.autograd.grad(actual, inputs, upstream, retain_graph=keep)
        assert calls["gemm"] == int(not skip and case != "eager")
        assert calls["tail"] == int(not skip)
        assert calls["dx"] == int(case != "eager") and calls["dattn"] == 1
        assert calls["hook"] == int(case == "hook")
        torch.testing.assert_close(grads, reference[1:], rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), outer[0]) and random.getstate() == outer[1]
