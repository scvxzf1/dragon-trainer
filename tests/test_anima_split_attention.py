"""CPU evidence for Anima's selective self-attention checkpoint."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from library.anima import models, selective_checkpoint
from library.quantization import apply_jetfire_to_training_model, jetfire_fused_wiring as wiring
from library.training.compat_matrix import check_training_compat
from networks.attention_dispatch import AttentionParams
from networks.lora_modules.lora import LoRAModule


class _CountSDPA(TorchDispatchMode):
    """Outside SAC: observe only operators that actually reach CPU dispatch."""

    def __init__(self):
        super().__init__()
        self.lengths = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default:
            self.lengths.append(args[1].shape[-2])
        return func(*args, **(kwargs or {}))


def _watch_checkpoint(monkeypatch):
    calls, events = [], []

    def observe(function, *args, **kwargs):
        assert kwargs["use_reentrant"] is False
        calls.append((function.__name__, "context_fn" in kwargs))
        return checkpoint(function, *args, **kwargs)

    def contexts(policy):
        def trace(ctx, op, *args, **kwargs):
            decision = policy(ctx, op, *args, **kwargs)
            if decision == CheckpointPolicy.MUST_SAVE:
                events.append("reuse" if ctx.is_recompute else "save")
            return decision

        return create_selective_checkpoint_contexts(trace)

    monkeypatch.setattr(models, "torch_checkpoint", observe)
    monkeypatch.setattr(wiring, "checkpoint", observe)
    monkeypatch.setattr(selective_checkpoint, "create_selective_checkpoint_contexts", contexts)
    return calls, events


def _simulate_deferred_down(monkeypatch, block):
    # Keep the real prefix, checkpoint, attention, LoRA and residual. Replace
    # just CUDA eligibility and the packed activation / native epilogue ABI.
    block._jetfire_down_checkpoint = True
    activate = wiring._anima_activate

    def prepare(layer, carrier, codes, scales, fmt, *, defer_down):
        assert defer_down and layer is block.mlp.layer2
        return (carrier,)

    monkeypatch.setattr(wiring, "can_defer_anima_down", lambda *args: True)
    monkeypatch.setattr(wiring, "_anima_activate", lambda *args: (activate(*args), None, None))
    monkeypatch.setattr(wiring, "_project_prequantized", prepare)
    monkeypatch.setattr(block.mlp.layer2, "_jetfire_prequant_fused_lora_forward",
                        block.mlp.layer2.forward, raising=False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("path", ["ordinary", "deferred", "trainable_gate"])
@pytest.mark.parametrize("text_len", [5, 7])
def test_split_attention_reuses_only_self_and_preserves_gradients_and_rng(monkeypatch, dtype, path, text_len):
    torch.manual_seed(731)
    block = models.Block(32, 32, 2, mlp_ratio=2).to(dtype).requires_grad_(False)
    root = SimpleNamespace(blocks=[block])
    block.self_attn.output_proj.requires_grad_(True)
    adapters = nn.ModuleList()
    for name, layer in [("qkv", block.self_attn.qkv_proj), ("down", block.mlp.layer2)]:
        adapter = LoRAModule(name, layer, lora_dim=4, alpha=4, dropout=0.15).to(dtype)
        adapter.apply_to()
        nn.init.normal_(adapter.lora_up.weight, std=0.05)
        adapters.append(adapter)
    x = torch.randn(2, 1, 5, 1, 32, dtype=dtype, requires_grad=True)
    emb = torch.randn(2, 1, 32, dtype=dtype, requires_grad=path == "trainable_gate")
    text = torch.randn(2, text_len, 32, dtype=dtype, requires_grad=True)
    targets = [x, text, block.self_attn.output_proj.weight, *adapters.parameters()]
    if emb.requires_grad:
        targets.append(emb)
    calls, events = _watch_checkpoint(monkeypatch)

    def run(expected_lengths):
        torch.manual_seed(42)
        with _CountSDPA() as counter:
            result = block(x, emb, text, AttentionParams("torch"))
            grads = torch.autograd.grad(result.float().square().mean(), targets)
        assert counter.lengths == expected_lengths
        assert all(g.isfinite().all() and g.count_nonzero() for g in grads)
        return result, *grads, torch.get_rng_state()

    block.enable_gradient_checkpointing()
    reference = run([5, text_len, 5, text_len])
    assert calls.pop() == ("_forward", False)
    if path != "ordinary":
        _simulate_deferred_down(monkeypatch, block)
    name = "_forward" if path == "ordinary" else "_anima_down_prefix"
    models.Anima.enable_selective_checkpointing(root, "split_attention")
    cached = run([5, text_len, text_len])
    assert calls.pop() == (name, True)
    assert events == ["save", "reuse"]
    assert getattr(block, "_jetfire_down_logged", False) == (path == "deferred")

    models.Anima.enable_selective_checkpointing(root, "off")
    assert not block.gradient_checkpointing and not block.self_attn.cache_sdpa
    block.enable_gradient_checkpointing()
    restored = run([5, text_len, 5, text_len])
    assert calls == [(name, False)]
    assert events == ["save", "reuse"]
    for expected, actual, after in zip(reference, cached, restored, strict=True):
        assert torch.equal(expected, actual) and torch.equal(expected, after)


@pytest.mark.parametrize("fused,k128", [(False, False), (True, False), (True, True)])
def test_jetfire_cpu_fallback_still_caches_attention(monkeypatch, fused, k128):
    from library.ops import fusion_config

    monkeypatch.setattr(fusion_config, "_RUNTIME_FUSION_MODE", "auto")
    torch.manual_seed(41)
    width = 128 if k128 else 32
    block = models.Block(width, width, 2).requires_grad_(False)
    root = nn.Module()
    root.blocks = nn.ModuleList([block])
    models.Anima.enable_selective_checkpointing(root, "split_attention")
    names = frozenset({"blocks.0.mlp.layer2"}) if k128 else frozenset()
    apply_jetfire_to_training_model(root, nn.Module(), fused_nonlinear=fused, _k128_names=names)
    assert getattr(block, "_jetfire_down_checkpoint", False) == fused
    if k128:
        assert block.mlp._jetfire_layer2_format == "e8m0_k128"
    x = torch.randn(2, 1, 5, 1, width, requires_grad=True)
    emb, text = torch.randn(2, 1, width), torch.randn(2, 7, width)
    params = AttentionParams("torch", debug_finite_checks=True)
    calls, events = _watch_checkpoint(monkeypatch)
    with _CountSDPA() as counter:
        result = block(x, emb, text, params)
        grad, = torch.autograd.grad(result.square().mean(), x)
    assert calls == [("_forward", True)]
    assert events == ["save", "reuse"] and counter.lengths == [5, 7, 7]
    assert grad.isfinite().all() and grad.count_nonzero()
    block.enable_gradient_checkpointing()
    reference = block(x, emb, text, params)
    ref_grad, = torch.autograd.grad(reference.square().mean(), x)
    assert torch.equal(result, reference) and torch.equal(grad, ref_grad)


def test_two_block_anima_preserves_padding_and_isolates_caches(monkeypatch):
    torch.manual_seed(42)
    model = models.Anima(
        max_img_h=4, max_img_w=4, max_frames=1, in_channels=4, out_channels=4,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=False, model_channels=24,
        num_blocks=2, num_heads=2, crossattn_emb_channels=24, adaln_lora_dim=8, use_llm_adapter=False,
    ).requires_grad_(False)
    model.enable_fp32_residual()
    model.enable_selective_checkpointing("mlp_layer1_only")
    model.enable_selective_checkpointing("split_attention")
    assert all(not block.mlp.layer1_checkpointing for block in model.blocks)
    with pytest.raises(ValueError, match="torch_compile"):
        model.compile_blocks()
    with pytest.raises(ValueError, match="blocks_to_swap"):
        model.enable_block_swap(1, torch.device("cpu"))

    x = torch.randn(2, 4, 1, 4, 4, requires_grad=True)
    times, text = torch.rand(2), torch.randn(2, 7, 24)
    _, events = _watch_checkpoint(monkeypatch)
    with _CountSDPA() as counter:
        result = model(x, times, text, crossattn_seqlens=torch.tensor([2, 3]))
        result.square().mean().backward()
    assert result.shape == x.shape and x.grad.isfinite().all() and x.grad.count_nonzero()
    assert events == ["save", "save", "reuse", "reuse"]
    assert counter.lengths == [4, 7, 4, 7, 7, 7]


def test_math_backend_fails_closed_and_eval_bypasses_cache():
    block = models.Block(16, 16, 2)
    models.Anima.enable_selective_checkpointing(SimpleNamespace(blocks=[block]), "split_attention")
    inputs = (torch.randn(1, 1, 3, 1, 16), torch.randn(1, 1, 16), torch.randn(1, 3, 16), AttentionParams("torch"))
    with pytest.raises(ValueError, match="split_attention"):
        block(*inputs[:3], AttentionParams("flash"))
    with sdpa_kernel(SDPBackend.MATH):
        with pytest.raises(RuntimeError, match="no supported self-attention op"):
            block(*inputs)
        with torch.no_grad():
            expected = block(*inputs)
        assert torch.equal(block.eval()(*inputs), expected)


def test_replay_refuses_stochastic_sdpa():
    q = torch.randn(1, 2, 4, 8)
    op = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
    forward, replay = selective_checkpoint.split_attention_context()
    with forward, selective_checkpoint.self_sdpa_mode():
        op(q, q, q)
    with pytest.raises(RuntimeError, match="dropout_p=0"), replay, selective_checkpoint.self_sdpa_mode():
        op(q, q, q, 0.1)


@pytest.mark.parametrize("mode", ["torch", "sdpa", "mem_efficient"])
def test_resident_eager_jetfire_contract(mode):
    assert check_training_compat({
        "model_family": "anima", "attn_mode": mode, "base_compute": "w8a8_jetfire",
        "dit_triton_fusion": "auto", "selective_checkpoint": "split_attention",
    }).ok


@pytest.mark.parametrize("override,code", [
    *[({"model_family": family}, "split_attention_contract")
      for family in ("krea2_raw", "qwen_image_2_1", "moss_image", "z_image")],
    *[({"attn_mode": mode}, "split_attention_contract")
      for mode in (None, "flash", "xformers", "flex", "sageattn")],
    ({"torch_compile": True}, "split_attention_contract"),
    ({"blocks_to_swap": 1}, "split_attention_contract"),
    ({"auto_block_swap": True}, "split_attention_contract"),
    ({"use_easycontrol": True}, "split_attention_contract"),
    ({"use_byg": True}, "split_attention_contract"),
    ({"pipeline_parallel": True, "mixed_precision": "fp16", "network_train_unet_only": True},
     "pipeline_parallel_config"),
    ({"gradient_checkpointing": True}, "selective_full_gradient_checkpointing"),
    ({"cpu_offload_checkpointing": True}, "selective_cpu_offload"),
    ({"unsloth_offload_checkpointing": True}, "selective_unsloth_offload"),
])
def test_split_attention_contract_even_under_allow(override, code):
    config = {"selective_checkpoint": "split_attention", "attn_mode": "torch"} | override
    result = check_training_compat(config, world_size=2, unverified_policy="allow")
    assert code in {issue.code for issue in result.errors}


def test_split_attention_cli_toml_and_bootstrap(tmp_path, monkeypatch):
    from library.config import schema
    from library.config.io import read_config_from_file
    from library.training.bootstrap import TrainingBootstrap
    from library.training.cli_args import setup_parser

    parser = setup_parser()
    monkeypatch.setattr(schema, "CONFIG_SCHEMA", {})
    monkeypatch.setattr(schema, "ALIAS_MAP", {})
    schema.populate_schema(parser)
    assert parser.parse_args([]).selective_checkpoint == "off"
    assert parser.parse_args(["--selective_checkpoint", "split_attention"]).selective_checkpoint == "split_attention"
    path = tmp_path / "case.toml"
    path.write_text('selective_checkpoint = "split_attention"\nattn_mode = "torch"\n', encoding="utf-8")
    argv = ["--config_file", str(path), "--config-strict", "--no-config-snapshot"]
    args = read_config_from_file(parser.parse_args(argv), parser, argv=argv)
    assert args.selective_checkpoint == "split_attention" and not args.gradient_checkpointing
    assert check_training_compat(args).ok

    model = nn.Module()
    model.blocks = nn.ModuleList([models.Block(16, 16, 2)])
    models.Anima.enable_selective_checkpointing(model, args.selective_checkpoint)
    model.eval()
    trainer = SimpleNamespace(cast_unet=lambda args: False, prepare_unet_with_accelerator=lambda a, b, m: m)
    accelerator = SimpleNamespace(num_processes=1, prepare=lambda *items: items, unwrap_model=lambda m: m)
    network = SimpleNamespace(prepare_grad_etc=lambda *args: None)
    TrainingBootstrap().prepare_with_accelerator(
        trainer, args, accelerator, network, optimizer=None, train_dataloader=None,
        val_dataloader=None, lr_scheduler=None, unet=model, text_encoders=[], text_encoder=None,
        vae=None, vae_dtype=torch.float32, weight_dtype=torch.float32, train_unet=True,
        train_text_encoder=False, cache_latents=True,
    )
    assert model.blocks[0].training and model.blocks[0].gradient_checkpointing
