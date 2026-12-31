"""CPU wiring tests. Keep the real model, packing, LoRA bindings and prequant slots."""

from __future__ import annotations

import weakref
from contextlib import nullcontext
from dataclasses import FrozenInstanceError
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from library.anima import bw_fusion as bw, eager_fusion as eager, noise_target
from library.anima.models import Anima, Attention
from library.ops import bw_hip_gelu_quant as gelu, bw_hip_layernorm_quant as ln, fusion_config
from library.quantization import _jetfire_hip_ops as hip
from library.quantization import jetfire_wiring
from library.runtime import device_backend
from networks.lora_modules.lora import LoRAModule


FLAGS = {
    "ln": "DRAGON_BW_ANIMA_LN_QUANT",
    "gelu": "DRAGON_BW_ANIMA_GELU_QUANT",
    "context": "DRAGON_BW_ANIMA_SHARE_CONTEXT",
}
SHARE = "DRAGON_BW_HIP_SHARE_QKV_QUANT"
BF = torch.bfloat16
GRID = (2, 1, 3, 4, 16)


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_ops():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    for name in (*FLAGS.values(), SHARE, "DRAGON_DIT_TRITON_FUSION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DRAGON_BW_INT8_FUSE_LORA", "1")
    monkeypatch.setattr(fusion_config, "_RUNTIME_FUSION_MODE", "norm,act")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(214)
        yield
    assert bw._PLAN.get() is None
    assert getattr(hip._SHARED_PREQUANT, "slot", None) is None


def _enable(monkeypatch, *features):
    for feature in features:
        monkeypatch.setenv(FLAGS[feature], "1")
    if "context" in features:
        monkeypatch.setenv(SHARE, "1")


def _anima(depth=2, context_dim=16):
    return Anima(
        8, 8, 1, 4, 4, 1, 1, model_channels=16, num_blocks=depth, num_heads=1,
        mlp_ratio=2, crossattn_emb_channels=context_dim, adaln_lora_dim=8, use_llm_adapter=False,
    ).bfloat16().requires_grad_(False).eval()


def _targets(block):
    return (block.self_attn.qkv_proj, block.cross_attn.q_proj, block.cross_attn.kv_proj,
            block.mlp.layer1, block.mlp.layer2)


def _codes(y):
    # The production key, shape and slot logic is exercised with distinct CPU tensors.
    return (torch.zeros(y.numel() // y.shape[-1], y.shape[-1], dtype=torch.int8),
            torch.ones(y.numel() // y.shape[-1], dtype=torch.float32))


def _ln(x, scale, shift, *, eps):
    assert x.ndim == 3 and x.is_contiguous() and x.dtype == BF
    for mod in (scale, shift):
        assert mod.shape == (x.shape[0], x.shape[-1]) and mod.is_contiguous() and mod.dtype == BF
    y = F.layer_norm(x, (x.shape[-1],), eps=eps) * (1 + scale[:, None]) + shift[:, None]
    return y, *_codes(y)


def _res_ln(x, branch, gate, scale, shift, *, eps):
    assert gate.shape == scale.shape and gate.is_contiguous() and gate.dtype == BF
    assert branch.shape == x.shape and branch.is_contiguous()
    nxt = x + gate[:, None] * branch
    return nxt, *_ln(nxt, scale, shift, eps=eps)


def _gelu(h):
    assert h.ndim == 3 and h.dtype == BF and h.is_contiguous()
    y = F.gelu(h, approximate="none")
    return y, *_codes(y)


def _rig(monkeypatch, depth=2, *, pack_opt_in=True):
    model = _anima(depth)
    network = nn.Module()
    network.unet_loras = nn.ModuleList()
    args = NS(model_family="anima", base_compute="w8a8_jetfire", jetfire_mode="bidirectional_int8",
              jetfire_scope="main_blocks", torch_compile=False)
    ctx = NS(network=network, args=args, weight_dtype=BF, accelerator=NS(num_processes=1))
    context = NS(is_train=True, train_context=ctx, timesteps=None)
    calls, owners = [], {}

    def linear(x, weight, scale, bias, down, up, factor, *args):
        calls.append((owners[id(weight)], x, hip._shared_prequant_for(x)))
        base = F.linear(x, (weight.T.float() * scale[:, None]).to(x.dtype), bias)
        return base + F.linear(F.linear(x, down), up) * factor

    monkeypatch.setattr(hip, "_BWRowwiseLoRA16Fn", NS(apply=linear))
    for block in model.blocks:
        for layer in (*_targets(block), block.self_attn.output_proj, block.cross_attn.output_proj):
            adapter = LoRAModule("test", layer, lora_dim=16, alpha=8).bfloat16()
            nn.init.normal_(adapter.lora_up.weight, std=0.01)
            adapter.apply_to()
            network.unet_loras.append(adapter)

    with monkeypatch.context() as pack:
        if pack_opt_in:
            _enable(pack, *FLAGS)
        pack.setenv("DRAGON_BW_INT8_BACKEND", "rocblas")
        pack.delenv("DRAGON_BW_INT8_SKIP", raising=False)
        pack.setattr(device_backend, "is_rocm_backend", lambda: True)
        pack.setattr(jetfire_wiring, "ensure_jetfire_cuda_loaded", lambda: None)
        pack.setattr(hip, "ensure_bw_hip_loaded", lambda device: object())
        summary = jetfire_wiring.apply_jetfire_to_training_model(
            model, network, min_features=16, pack_device="cpu",
        )
        assert summary.lora_patched == 7 * depth and summary.mode == "bw_rocblas_rowwise"
    for adapter in network.unet_loras:
        layer = adapter.org_module_ref[0]
        owners[id(layer._bw_i8_weight)] = layer

    def share(x):
        return hip.shared_bw_prequant(x, *_codes(x))

    providers = NS(ln=Mock(side_effect=_ln), residual=Mock(side_effect=_res_ln),
                   gelu=Mock(side_effect=_gelu), text=Mock(side_effect=share))
    monkeypatch.setattr(gelu, "bw_gelu_quant_enabled", lambda device: True)
    monkeypatch.setattr(ln, "bw_ln_quant_enabled", lambda device: True)
    monkeypatch.setattr(gelu, "bw_fused_gelu_quant", providers.gelu)
    monkeypatch.setattr(ln, "bw_fused_ln_mod_quant", providers.ln)
    monkeypatch.setattr(ln, "bw_fused_res_gate_ln_mod_quant", providers.residual)
    monkeypatch.setattr(hip, "bw_qkv_prequant", providers.text)
    return NS(model=model, context=context, network=network, args=args, block=model.blocks[0],
              calls=calls, ops=providers, text=torch.randn(2, 18, 16, dtype=BF))


@pytest.fixture
def rig(monkeypatch):
    return _rig(monkeypatch)


def _run(rig):
    x = torch.randn(2, 4, 3, 4, dtype=BF, requires_grad=True)
    conditions = NS(crossattn_emb=rig.text, t5_attn_mask=None)
    y = noise_target.forward_anima_velocity(
        rig.model, x, conditions, torch.ones(2, dtype=BF), context=rig.context,
    )
    assert y.shape == x.shape
    return x, y


def _allowed(rig):
    return (bw.plan_allows(rig.block, "ln"), bw.plan_allows(rig.block.mlp, "gelu"),
            bw.plan_allows(rig.model, "context"))


@pytest.mark.parametrize("value", [None, "0", "true", " 1"])
def test_default_short_circuits_before_model_or_hip(rig, monkeypatch, value):
    if value is not None:
        for name in FLAGS.values():
            monkeypatch.setenv(name, value)
    monkeypatch.setenv(SHARE, "1")
    for name in ("_build_plan", "eligible_context", "make_rows"):
        monkeypatch.setattr(bw, name, Mock(side_effect=AssertionError(name)))
    assert isinstance(bw.bw_train_scope(rig.context, rig.model), nullcontext)
    assert not any(_allowed(rig))
    _run(rig)
    assert all(slot is None for _, _, slot in rig.calls)
    assert not any(op.called for op in vars(rig.ops).values())


def test_frozen_eval_unet_training_network_scoped_and_exception_safe(rig, monkeypatch):
    _enable(monkeypatch, *FLAGS)
    assert not rig.model.training and rig.network.training
    with pytest.raises(RuntimeError, match="abort"):
        with bw.bw_train_scope(rig.context, rig.model):
            assert all(_allowed(rig))
            assert not bw.plan_allows(_anima().blocks[0], "ln")
            assert not bw.plan_allows(rig.block, "gelu")
            rig.context.is_train = False
            with bw.bw_train_scope(rig.context, rig.model):
                assert not any(_allowed(rig))
            rig.context.is_train = True
            assert all(_allowed(rig))
            raise RuntimeError("abort")
    assert not any(_allowed(rig))


@pytest.mark.parametrize("mode", ["validation", "no_grad", "inference", "eval", "merged", "_fused",
                                  "disabled", "tlora", "cfg_tlora", "compile", "hardware"])
def test_training_gates(rig, mode, monkeypatch):
    _enable(monkeypatch, *FLAGS)
    guard = nullcontext()
    if mode == "validation":
        rig.context.is_train = False
    elif mode == "no_grad":
        guard = torch.no_grad()
    elif mode == "inference":
        guard = torch.inference_mode()
    elif mode == "eval":
        rig.network.eval()
    elif mode in ("merged", "_fused"):
        setattr(rig.network, mode, True)
    elif mode == "disabled":
        rig.network.enabled = False
    elif mode == "tlora":
        rig.network.use_timestep_mask = True
    elif mode == "cfg_tlora":
        rig.network.cfg = NS(use_timestep_mask=True)
    elif mode == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif mode == "hardware":
        monkeypatch.setattr(gelu, "bw_gelu_quant_enabled", lambda device: False)
        monkeypatch.setattr(ln, "bw_ln_quant_enabled", lambda device: False)
    with guard, torch.set_grad_enabled(mode != "no_grad"), bw.bw_train_scope(rig.context, rig.model):
        assert not any(_allowed(rig))


@pytest.mark.parametrize(("owner", "attr", "value"), [
    ("args", "base_compute", "bf16"), ("args", "model_family", "moss_image"),
    ("args", "jetfire_mode", "forward_int8_backward_bf16"), ("args", "jetfire_scope", "all"),
    ("args", "pipeline_parallel", True), ("args", "torch_compile", True),
    ("model", "blocks_to_swap", 1), ("model", "_peak_probe", object()),
    ("model", "selective_checkpoint", "split_attention"), ("model", "_native_flatten", True),
    ("block", "_anima_compile_base_forward", None), ("block", "_forward", lambda: None),
    ("block", "gradient_checkpointing", True), ("block", "mlp_checkpointing", True),
    ("block", "adapter_aware_checkpointing", True), ("block", "fp32_residual", True),
    ("block", "use_fp32", True), ("block", "_peak_probe", object()),
    ("mlp", "layer1_checkpointing", True), ("mlp", "_jetfire_fused_enabled", True),
])
def test_incompatible_stack_never_arms(rig, owner, attr, value, monkeypatch):
    _enable(monkeypatch, *FLAGS)
    target = rig.block.mlp if owner == "mlp" else getattr(rig, owner)
    setattr(target, attr, value)
    with bw.bw_train_scope(rig.context, rig.model):
        assert not any(_allowed(rig))


@pytest.mark.parametrize("switch", [None, "0", "true", "1 "])
def test_share_requires_explicit_existing_switch(rig, switch, monkeypatch):
    monkeypatch.setenv(FLAGS["context"], "1")
    if switch is not None:
        monkeypatch.setenv(SHARE, switch)
    with bw.bw_train_scope(rig.context, rig.model):
        assert not any(_allowed(rig))


def test_fusion_modes_independent_of_text(rig, monkeypatch):
    _enable(monkeypatch, *FLAGS)
    for mode, expected in (("off", (False, False, True)), ("norm", (True, False, True)),
                           ("act", (False, True, True)), ("norm,act", (True, True, True))):
        fusion_config.set_dit_triton_fusion_mode(mode)
        with bw.bw_train_scope(rig.context, rig.model):
            assert _allowed(rig) == expected


def test_unpacked_model_bypasses_all_producers(rig, monkeypatch):
    _enable(monkeypatch, *FLAGS)
    rig.model = _anima()
    _run(rig)
    assert not any(op.called for op in vars(rig.ops).values())


def test_default_packing_adds_no_binding_metadata(monkeypatch):
    rig = _rig(monkeypatch, pack_opt_in=False)
    for layer in _targets(rig.block):
        assert hasattr(layer, "_bw_i8_weight") and not hasattr(layer, "_bw_r16_lora_ref")
        assert not hasattr(layer, "_bw_r16_forward") and not hip._is_bw_r16_layer_eligible(layer)


def test_layer_marker_liveness_and_dynamic_guards(rig, monkeypatch):
    layer = rig.block.mlp.layer2
    lora = layer._bw_r16_lora_ref()
    assert isinstance(layer._bw_r16_lora_ref, weakref.ReferenceType)
    assert lora is rig.network.unet_loras[4] and layer.forward is layer._bw_r16_forward
    assert not any("_bw_r16" in key for key in rig.model.state_dict())
    for name in ("item", "cpu"):
        monkeypatch.setattr(torch.Tensor, name, Mock(side_effect=AssertionError(name)))
    assert hip._is_bw_r16_layer_eligible(layer)
    assert not hip._is_bw_r16_layer_eligible(nn.Linear(16, 16))
    for obj, key, value in (
        (layer, "forward", lambda x: x), (layer, "_bw_i8_backend", "mmac"),
        (lora, "training", False), (lora, "enabled", False), (lora, "merged", True),
        (lora, "_fused", True), (lora, "use_timestep_mask", True),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value, raising=False)
            assert not hip._is_bw_r16_layer_eligible(layer)
        assert hip._is_bw_r16_layer_eligible(layer)
    with monkeypatch.context() as patch:
        patch.delattr(layer, "_bw_i8_weight")
        assert not hip._is_bw_r16_layer_eligible(layer)
    layer._bw_r16_lora_ref = weakref.ref(nn.Module())
    assert layer._bw_r16_lora_ref() is None and not hip._is_bw_r16_layer_eligible(layer)


def test_rows_are_not_jetfire_tuples_and_reject_invalid_views(rig):
    y = torch.randn(2, 12, 16, dtype=BF)
    layer = rig.block.mlp.layer1
    rows = bw.make_rows(layer, y, *_codes(y), grid=GRID)
    assert not isinstance(rows, tuple) and not hasattr(rows, "__dict__")
    assert rows.y3 is y and rows.key == hip._prequant_key(y) and rows.target is layer
    assert rows.grid == GRID
    with pytest.raises(FrozenInstanceError, match="key"):
        rows.key = ()
    with torch.inference_mode():
        inference = y.clone()
    for bad in (y.view(GRID), y.view(-1, 16), y.transpose(0, 1), y._neg_view(),
                y.float(), y[:0], inference):
        with pytest.raises(RuntimeError, match="invalid fused BW activation"):
            bw.make_rows(layer, bad, *_codes(bad))


def test_project_rows_scoped_target_and_version(rig, monkeypatch):
    _enable(monkeypatch, "ln")
    layer, wrong = (block.mlp.layer1 for block in rig.model.blocks)
    y = torch.randn(2, 12, 16, dtype=BF)
    rows = bw.make_rows(layer, y, *_codes(y))
    bw.project_rows(layer, rows)
    assert rig.calls[-1][2] is None
    with bw.bw_train_scope(rig.context, rig.model):
        bw.project_rows(layer, rows)
        assert rig.calls[-1][1] is y and rig.calls[-1][2][0] is rows.q and rig.calls[-1][2][1] is rows.s
        assert hip._shared_prequant_for(y) is None
        bw.project_rows(wrong, rows)
        assert rig.calls[-1][0] is wrong and rig.calls[-1][2] is None
        y.add_(1)
        bw.project_rows(layer, rows)
        assert rig.calls[-1][1] is y and rig.calls[-1][2] is None
    assert len(rig.calls) == 4


@pytest.mark.parametrize("context_dim", [None, 12], ids=["self_attn", "cross_attn"])
def test_compute_qkv_matches_unbind_views_and_gradients(context_dim):
    # Inspect the projection views before Q/K normalization can change their strides.
    fusion_config.set_dit_triton_fusion_mode("off")
    attn = Attention(16, context_dim=context_dim, n_heads=2, head_dim=8)
    attn.q_norm, attn.k_norm = nn.Identity(), nn.Identity()
    x = torch.randn(2, 7, 16, requires_grad=True)
    if context_dim is None:
        context = x
        expected = attn.qkv_proj(x).unflatten(-1, (3, 2, 8)).unbind(-3)
        inputs = (x, attn.qkv_proj.weight)
    else:
        context = torch.randn(2, 5, context_dim, requires_grad=True)
        q = attn.q_proj(x).unflatten(-1, (2, 8))
        k, v = attn.kv_proj(context).unflatten(-1, (2, 2, 8)).unbind(-3)
        expected = q, k, v
        inputs = (x, context, attn.q_proj.weight, attn.kv_proj.weight)

    actual = attn.compute_qkv(x, context)
    for view, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(view, ref, rtol=0, atol=0, check_stride=True)
    dy = tuple(torch.randn_like(t) for t in expected)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, dy),
                               torch.autograd.grad(expected, inputs, dy), rtol=0, atol=0)


def test_cross_q_slot_pops_before_kv_and_restores_on_failure(rig, monkeypatch):
    _enable(monkeypatch, "ln")
    attn = rig.block.cross_attn
    y = torch.randn(2, 12, 16, dtype=BF)
    rows = bw.make_rows(attn.q_proj, y, *_codes(y))
    tq, ts = _codes(rig.text)
    with bw.bw_train_scope(rig.context, rig.model), hip.shared_bw_prequant(rig.text, tq, ts):
        q, k, v = attn.compute_qkv(rows, rig.text)
        assert q.shape == (2, 12, 1, 16) and k.shape == v.shape == (2, 18, 1, 16)
        q_call, kv_call = rig.calls
        assert q_call[0] is attn.q_proj and q_call[1] is y and q_call[2][0] is rows.q
        assert kv_call[0] is attn.kv_proj and kv_call[1] is rig.text and kv_call[2][0] is tq
        assert hip._shared_prequant_for(y) is None
        monkeypatch.setattr(hip._BWRowwiseLoRA16Fn, "apply", Mock(side_effect=RuntimeError("projection")))
        with pytest.raises(RuntimeError, match="projection"):
            bw.project_rows(attn.q_proj, rows)
        assert hip._shared_prequant_for(rig.text)[1] is ts


@pytest.mark.parametrize("feature", ["ln", "gelu"])
def test_mlp_single_feature_one_layer1_and_grid_restoration(rig, monkeypatch, feature):
    _enable(monkeypatch, feature)
    mlp = rig.block.mlp
    x = torch.randn(GRID, dtype=BF, requires_grad=True)
    baseline = mlp(x)
    rig.calls.clear()
    with bw.bw_train_scope(rig.context, rig.model):
        if feature == "ln":
            y = x.view(2, 12, 16)
            rows = bw.make_rows(mlp.layer1, y, *_codes(y), x.shape)
            out = mlp(rows)
        else:
            out = mlp(x)
    assert out.shape == x.shape and out.is_contiguous()
    torch.testing.assert_close(out, baseline, rtol=0, atol=0)
    first, second = rig.calls
    assert first[0] is mlp.layer1 and second[0] is mlp.layer2
    if feature == "ln":
        assert first[1] is y and first[2][0] is rows.q
        assert second[2] is None and not rig.ops.gelu.called
    else:
        assert first[1] is x and first[2] is None
        assert second[1].shape == (2, 12, 32) and second[2] is not None
        assert rig.ops.gelu.call_count == 1
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()


@pytest.mark.parametrize("reason", ["tanh", "hook", "custom", "fuse", "checkpoint", "adapter_eval",
                                    "merged", "mask", "changed_forward", "layer_hook"])
def test_mlp_gelu_fallback_does_not_replay_layer1(rig, monkeypatch, reason):
    _enable(monkeypatch, "gelu")
    mlp = rig.block.mlp
    x = torch.randn(GRID, dtype=BF)
    with bw.bw_train_scope(rig.context, rig.model):
        lora = mlp.layer2._bw_r16_lora_ref()
        if reason == "tanh":
            mlp.activation.approximate = "tanh"
        elif reason == "custom":
            mlp.activation.forward = lambda h: h + 1
        elif reason == "hook":
            mlp.activation.register_forward_hook(lambda m, args, out: -out)
        elif reason == "layer_hook":
            mlp.layer2.register_forward_pre_hook(lambda m, args: args)
        elif reason == "checkpoint":
            mlp.layer1_checkpointing = True
        elif reason == "adapter_eval":
            lora.eval()
        elif reason == "merged":
            lora.merged = True
        elif reason == "mask":
            lora.use_timestep_mask = True
        elif reason == "changed_forward":
            mlp.layer2.forward = Mock(wraps=mlp.layer2.forward)
        if reason == "adapter_eval":
            # The original eval path calls the base Linear outside the fused LoRA operator.
            monkeypatch.setattr(hip, "bw_rowwise_linear", lambda x, *a, **kw: x[..., :16])
        out = mlp(x, fuse=reason != "fuse")
    assert out.shape == x.shape and not rig.ops.gelu.called
    assert sum(layer is mlp.layer1 for layer, _, _ in rig.calls) == 1
    assert all(slot is None for _, _, slot in rig.calls)


def test_gelu_invalid_layout_and_launch_failure(rig, monkeypatch):
    _enable(monkeypatch, "gelu")
    mlp = rig.block.mlp
    h = torch.randn(2, 1, 3, 4, 32, dtype=BF)
    with bw.bw_train_scope(rig.context, rig.model):
        for bad in (h.float(), h.transpose(2, 3), h._neg_view(), h.view(2, 3, 1, 4, 32),
                    h.flatten(0, 3), h[:, :, :, :1].contiguous()):
            assert bw.try_gelu_quant(mlp, bad) is None
        assert not rig.ops.gelu.called
        rig.ops.gelu.side_effect = RuntimeError("launch failed")
        with pytest.raises(RuntimeError, match="launch failed"):
            mlp(torch.randn(GRID, dtype=BF))
    assert len(rig.calls) == 1 and rig.calls[0][0] is mlp.layer1


@pytest.mark.parametrize("group", ["qkv", "cross", "mlp"])
def test_ln_routes_and_keeps_trainable_chunk_gradients(rig, group, monkeypatch):
    _enable(monkeypatch, "ln")
    block = rig.block
    target, norm = {
        "qkv": (block.self_attn.qkv_proj, block.layer_norm_self_attn),
        "cross": (block.cross_attn.q_proj, block.layer_norm_cross_attn),
        "mlp": (block.mlp.layer1, block.layer_norm_mlp),
    }[group]
    x = torch.randn(GRID, dtype=BF, requires_grad=True)
    branch = torch.randn_like(x, requires_grad=True)
    mods = torch.randn(2, 48, dtype=BF, requires_grad=True)
    scale, shift, gate = mods.chunk(3, dim=-1)
    assert not scale.is_contiguous()
    with bw.bw_train_scope(rig.context, rig.model):
        rows = bw.try_ln_rows(block, group, x, norm, scale, shift)
        assert rows.target is target and rows.grid == x.shape and rows.y3.shape == (2, 12, 16)
        nxt, combined = bw.try_ln_rows(block, group, x, norm, scale, shift, branch=branch, gate=gate)
        assert nxt.shape == x.shape and combined.target is target and combined.grid == x.shape
        assert combined.y3.shape == (2, 12, 16)
    loss = sum(t.float().square().mean() for t in (nxt, rows.y3, combined.y3))
    dx, dbranch, dmods = torch.autograd.grad(loss, (x, branch, mods))
    for grad in (dx, dbranch, *dmods.chunk(3, dim=-1)):
        assert grad.isfinite().all() and grad.count_nonzero() > 0


def test_ln_refuses_invalid_inputs_and_hooks(rig, monkeypatch):
    _enable(monkeypatch, "ln")
    b = rig.block
    norm = b.layer_norm_self_attn
    x = torch.randn(GRID, dtype=BF)
    s = torch.randn(2, 16, dtype=BF)

    def attempt(x=x, norm=norm, scale=s, shift=s, **kw):
        return bw.try_ln_rows(b, "qkv", x, norm, scale, shift, **kw)

    with bw.bw_train_scope(rig.context, rig.model):
        for bad in (x.float(), x.transpose(2, 3), x._neg_view(), x.view(2, 3, 1, 4, 16), x.flatten(1, 3)):
            assert attempt(x=bad) is None
            assert attempt(branch=bad, gate=s) is None
        for bad in (s.float(), s[:1], s._neg_view(), s[:, :8]):
            assert attempt(scale=bad) is None and attempt(shift=bad) is None
            assert attempt(branch=x, gate=bad) is None
        assert attempt(norm=nn.LayerNorm(16)) is None
        with norm.register_forward_hook(lambda *a: None):
            assert attempt() is None
        with b.self_attn.qkv_proj.register_forward_pre_hook(lambda *a: None):
            assert attempt() is None
        with monkeypatch.context() as patch:
            patch.setattr(norm, "forward", lambda x: x)
            assert attempt() is None
        b.self_attn.qkv_proj._bw_r16_lora_ref().eval()
        assert attempt() is None
        assert not rig.ops.ln.called and not rig.ops.residual.called


def test_ineligible_combined_ln_keeps_original_residual_fusion(rig, monkeypatch):
    _enable(monkeypatch, "ln")
    b = rig.block
    x = torch.randn(GRID, dtype=BF)
    branch = torch.randn(2, 1, 4, 3, 16, dtype=BF).transpose(2, 3)
    scale, shift, gate = torch.randn(2, 1, 48, dtype=BF).chunk(3, dim=-1)
    fused = Mock(wraps=eager.fused_residual_gate_norm_mod)
    monkeypatch.setattr(eager, "fused_residual_gate_norm_mod", fused)
    with bw.bw_train_scope(rig.context, rig.model):
        nxt, y = eager.residual_gate_norm_mod(
            b, x, gate[:, :, None, None], branch, b.layer_norm_cross_attn, scale, shift,
            group="cross", bypass=False,
        )
    assert nxt.shape == x.shape and y.shape == (2, 12, 16)
    assert fused.call_count == 1 and not rig.ops.residual.called
    assert fused.call_args.kwargs["is_rms"] is False


def test_context_requires_two_matching_native_kv_consumers():
    model = _anima(context_dim=1024)
    text = torch.randn(2, 512, 1024, dtype=BF)
    kv0, kv1 = (b.cross_attn.kv_proj for b in model.blocks)
    for layer in (kv0, kv1):
        assert not bw.eligible_context(model, text)
        layer._bw_i8_weight = torch.empty(1024, 32, dtype=torch.int8)
        layer._bw_i8_backend = "rocblas"
    assert bw.eligible_context(model, text)
    with torch.inference_mode():
        inference = text.clone()
    for invalid in (inference, text.float(), text._neg_view(), text[:, :, :-1].contiguous(),
                    text.transpose(0, 1), text.view(-1, 1024), text[:1, :16],
                    text.detach().requires_grad_(), None):
        assert not bw.eligible_context(model, invalid)
    kv0._bw_i8_backend = "mmac"
    assert not bw.eligible_context(model, text)
    kv0._bw_i8_backend = "rocblas"
    for invalid in (torch.empty(32, 1024, dtype=torch.int8), torch.empty(1024, 32),
                    torch.empty(1024, 32, dtype=torch.int8, device="meta")):
        kv0._bw_i8_weight = invalid
        assert not bw.eligible_context(model, text)
    kv0._bw_i8_weight = torch.empty_like(kv1._bw_i8_weight)
    model.blocks[0].enable_mlp_checkpointing()
    assert not bw.eligible_context(model, text)
    model.blocks[0].disable_gradient_checkpointing()
    model.blocks_to_swap = 1
    assert not bw.eligible_context(model, text)


def test_text_only_arm_checks_inputs_before_quantizing(rig, monkeypatch):
    _enable(monkeypatch, "context")
    rig.text = rig.text[:1, :16].contiguous()
    assert not bw.eligible_context(rig.model, rig.text)
    _run(rig)
    assert not rig.ops.text.called
    rig.text = torch.randn(2, 18, 16, dtype=BF)
    rig.calls.clear()
    _run(rig)
    assert rig.ops.text.call_count == 1 and not rig.ops.ln.called and not rig.ops.gelu.called
    assert [layer for layer, _, slot in rig.calls if slot] == [b.cross_attn.kv_proj for b in rig.model.blocks]


def test_cached_forward_only_never_extras_or_adapter_branch(rig, monkeypatch):
    _enable(monkeypatch, *FLAGS)
    rig.context.trainer = NS()
    extras = Mock(side_effect=lambda *args: _allowed(rig))
    observed = []
    monkeypatch.setattr(noise_target, "_collect_anima_forward_extras", lambda *a: observed.append(extras(*a)))
    _run(rig)
    assert observed == [(False, False, False)]
    assert rig.ops.text.call_count == 1
    rig.context.is_train = False
    _run(rig)
    assert rig.ops.text.call_count == 1
    rig.context.is_train = True
    raw = NS(crossattn_emb=None, prompt_embeds=rig.text, t5_input_ids=None, t5_attn_mask=None, attn_mask=None)
    noise_target.forward_anima_velocity(
        rig.model, torch.randn(2, 4, 3, 4, dtype=BF), raw, torch.ones(2, dtype=BF), context=rig.context,
    )
    assert rig.ops.text.call_count == 1 and rig.ops.ln.call_count == 2 and extras.call_count == 2


def test_accelerate_native_amp_wrapper_and_custom_forward(rig, monkeypatch):
    from types import MethodType

    from accelerate.utils.operations import convert_outputs_to_fp32

    _enable(monkeypatch, "ln")
    model = rig.model
    model._original_forward = model.forward
    model.forward = MethodType(convert_outputs_to_fp32(torch.autocast("cpu", BF)(Anima.forward)), model)
    with bw.bw_train_scope(rig.context, model):
        assert bw.plan_allows(rig.block, "ln")
    model.forward = lambda *a, **kw: model._original_forward(*a, **kw)
    with bw.bw_train_scope(rig.context, model):
        assert not any(_allowed(rig))


def test_block_hooks_do_not_receive_carriers(rig, monkeypatch):
    _enable(monkeypatch, *FLAGS)
    seen = []
    with rig.block.cross_attn.register_forward_pre_hook(lambda mod, args: seen.append(args[0])):
        _run(rig)
    assert len(seen) == 1 and isinstance(seen[0], torch.Tensor)
    assert not any(op.called for op in vars(rig.ops).values())


def test_28_block_cached_training_forward_and_backward(monkeypatch):
    _enable(monkeypatch, *FLAGS)
    rig = _rig(monkeypatch, depth=28)
    tail = Mock(wraps=eager.fused_residual_gate)
    monkeypatch.setattr(eager, "fused_residual_gate", tail)
    x, y = _run(rig)
    assert not any(_allowed(rig)) and hip._shared_prequant_for(rig.text) is None
    assert rig.ops.text.call_count == 1 and rig.ops.text.call_args.args[0] is rig.text
    assert rig.ops.ln.call_count == rig.ops.gelu.call_count == tail.call_count == 28
    assert rig.ops.residual.call_count == 56
    assert len(rig.calls) == 28 * 7
    text_q = rig.calls[3][2][0]
    for i, block in enumerate(rig.model.blocks):
        calls = rig.calls[7 * i:7 * i + 7]
        assert tuple(layer for layer, _, slot in calls if slot) == _targets(block)
        for layer, value, slot in calls:
            assert value.ndim == 3
            if layer in (block.self_attn.output_proj, block.cross_attn.output_proj):
                assert slot is None
            elif layer is block.cross_attn.kv_proj:
                assert value is rig.text and slot[0] is text_q
            else:
                assert value.shape[:2] == (2, 12) and slot[0] is not text_q
        assert tail.call_args_list[i].args[0].shape == tail.call_args_list[i].args[1].shape == GRID
    y.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in rig.network.parameters())
    assert len(rig.calls) == 28 * 7
