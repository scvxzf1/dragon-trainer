"""Offline Anima block replay, RNG and Jetfire backward dispatch checks."""

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from library.anima import block_batch_cast as casts
from library.anima.models import Anima
from library.anima.pipeline_parallel import AnimaBlockStage
from library.training.bootstrap import TrainingBootstrap
from library.training.cli_args import setup_parser
from networks.attention_dispatch import AttentionParams
from networks.lora_modules import LoRAModule, base


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.delenv("DRAGON_ANIMA_BATCH_CAST", raising=False)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield


def _model(dtype, depth=1):
    return Anima(
        max_img_h=4, max_img_w=4, max_frames=1, in_channels=4, out_channels=4,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=False, model_channels=32,
        num_blocks=depth, num_heads=2, crossattn_emb_channels=32, adaln_lora_dim=8,
        use_llm_adapter=False,
    ).to(dtype).requires_grad_(False)


def _attach(block, dropout=None):
    network = nn.Module()
    network.unet_loras = nn.ModuleList()
    for name, projection in (
        ("qkv", block.self_attn.qkv_proj),
        ("kv", block.cross_attn.kv_proj),
        ("down", block.mlp.layer2),
    ):
        adapter = LoRAModule(name, projection, lora_dim=4, alpha=4, dropout=dropout)
        nn.init.normal_(adapter.lora_up.weight, std=0.05)
        adapter.apply_to()
        network.unet_loras.append(adapter)
    return network


def _inputs(dtype):
    x = torch.randn(2, 1, 5, 1, 32, dtype=dtype, requires_grad=True)
    emb = torch.randn(2, 1, 32, dtype=dtype)
    text = torch.randn(2, 7, 32, dtype=dtype, requires_grad=True)
    modulation = torch.randn(2, 1, 96, dtype=dtype)
    return x, emb, text, AttentionParams("torch"), None, modulation


class _Trace(TorchDispatchMode):
    """Observe actual casts and SDPA calls reaching dispatch below SAC."""

    def __init__(self):
        super().__init__()
        self.casts = []
        self.sdpa = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._foreach_copy_.default:
            dst, src = args[:2]
            self.casts.append((src[0].dtype, dst[0].dtype, len(src)))
        if func is torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default:
            self.sdpa.append(args[1].shape[-2])
        return func(*args, **(kwargs or {}))


def test_install_guards_and_block_locality(monkeypatch):
    model = _model(torch.float16, depth=3)
    first, second, bare = model.blocks
    _attach(first)
    _attach(second)
    install = casts.install_anima_block_batch_cast
    keys = tuple(model.state_dict())
    assert install(model) == 0  # CPU is always a no-op in production.
    monkeypatch.setattr(casts, "_DEVICE_TYPE", "cpu")
    monkeypatch.setenv("DRAGON_ANIMA_BATCH_CAST", "0")
    assert install(model) == 0
    monkeypatch.delenv("DRAGON_ANIMA_BATCH_CAST")
    model.blocks_to_swap = 1
    assert install(model) == 0
    model.blocks_to_swap = None
    assert install(AnimaBlockStage([first])) == 0
    assert all("_forward" not in vars(b) for b in model.blocks)

    assert install(model) == 2
    assert install(model) == 0
    assert "_forward" not in vars(bare)
    assert tuple(model.state_dict()) == keys
    inputs = _inputs(torch.float16)
    with _Trace() as trace:
        for block in model.blocks:
            block(*inputs)
    assert trace.casts == [(torch.float32, torch.float16, 6)] * 2


def test_preserves_existing_inner_and_deferred_down(monkeypatch):
    monkeypatch.setattr(casts, "_DEVICE_TYPE", "cpu")
    model = _model(torch.bfloat16, depth=3)
    for block in model.blocks:
        _attach(block)
    compiled, deferred, frozen = model.blocks
    inner = torch.compile(compiled._forward, backend="eager")
    compiled._forward = inner
    deferred._jetfire_down_checkpoint = True
    for module in frozen.modules():
        adapter = getattr(module.forward, "__self__", None)
        if isinstance(adapter, LoRAModule):
            adapter.requires_grad_(False)
    assert casts.install_anima_block_batch_cast(model) == 0
    assert compiled._forward is inner
    assert "_forward" not in vars(deferred) and "_forward" not in vars(frozen)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["eager", "full", "reentrant", "split_attention"])
def test_cast_replay_gradients_sdpa_and_rng(monkeypatch, mode, dtype):
    # Exercise the real wrapper, ATen foreach, SDPA and autograd on CPU.
    monkeypatch.setattr(casts, "_DEVICE_TYPE", "cpu")
    model = _model(dtype)
    block = model.blocks[0]
    network = _attach(block, dropout=0.15)
    if mode == "full":
        model.enable_gradient_checkpointing()
    elif mode == "split_attention":
        model.enable_selective_checkpointing(mode)
    inputs = _inputs(dtype)
    targets = (inputs[0], inputs[2], *network.parameters())
    start = torch.get_rng_state()

    def run():
        torch.set_rng_state(start)
        for target in targets:
            target.grad = None
        with _Trace() as trace:
            if mode == "reentrant":
                y = checkpoint(block, *inputs, use_reentrant=True)
            else:
                y = block(*inputs)
            y.float().square().mean().backward()
        assert base._LORA_BATCH_CAST.get() is None
        gradients = [t.grad for t in targets]
        assert all(g.isfinite().all() and g.count_nonzero() for g in gradients)
        return trace, (y.detach(), *gradients, torch.get_rng_state())

    reference, expected = run()
    assert not reference.casts
    assert casts.install_anima_block_batch_cast(model) == 1
    trace, actual = run()
    for left, right in zip(actual, expected, strict=True):
        assert torch.equal(left, right)
    replay = mode != "eager"
    assert trace.casts == [(torch.float32, dtype, 6)] * (1 + replay) + [(dtype, torch.float32, 6)]
    assert trace.sdpa == reference.sdpa == ([5, 7, 7] if mode == "split_attention" else [5, 7] * (1 + replay))


def test_compile_after_install_bypasses_scope(monkeypatch):
    monkeypatch.setattr(casts, "_DEVICE_TYPE", "cpu")
    model = _model(torch.bfloat16)
    block = model.blocks[0]
    _attach(block)
    inputs = _inputs(torch.bfloat16)
    expected = block(*inputs)
    assert casts.install_anima_block_batch_cast(model) == 1
    compiled = torch.compile(block._forward, backend="eager", fullgraph=True)
    assert torch.equal(compiled(*inputs), expected)


class _BackwardTrace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.rounding = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.dragon_jetfire.linear_backward.default:
            assert args[7:9] == ("bidirectional_int8", "fp32")
            # Dispatcher omits the trailing default False.
            self.rounding.append(args[9] if len(args) > 9 else False)
        return func(*args, **(kwargs or {}))


def test_jetfire_sr_reaches_anima_dy_without_fusion(monkeypatch):
    """Packing and forward preserve RNG. CPU reference SR draws only in backward."""
    monkeypatch.delenv("DRAGON_JETFIRE_K128_BLOCKS", raising=False)
    for key in ("JETFIRE_DX_TRANSPOSE_CACHE", "JETFIRE_DX_TRANSPOSE_CACHE_MAX_BYTES"):
        monkeypatch.setenv(key, "0")
    parser = setup_parser()

    def run(*flags):
        args = parser.parse_args(["--mixed_precision", "fp16", "--base_compute", "w8a8_jetfire", *flags])
        torch.random.default_generator.manual_seed(42)
        model = _model(torch.float16)
        model.enable_fp32_residual()
        model.enable_gradient_checkpointing()
        block = model.blocks[0]
        network = _attach(block)
        before = torch.get_rng_state()
        assert TrainingBootstrap.maybe_apply_jetfire_base(args, network, unet=model)
        assert torch.equal(torch.get_rng_state(), before)
        x, *rest = _inputs(torch.float16)
        x = x.detach().float().requires_grad_()
        before = torch.get_rng_state()
        with torch.autocast("cpu", dtype=torch.float16):
            prediction = block(x, *rest)
        assert torch.equal(torch.get_rng_state(), before)
        with _BackwardTrace() as trace:
            prediction.square().mean().backward()
        assert trace.rounding == [args.jetfire_stochastic_rounding] * 7
        return prediction.detach(), x.grad

    plain, dx = run()
    sr, sr_dx = run("--jetfire_stochastic_rounding")
    fused, fused_dx = run("--jetfire_stochastic_rounding", "--jetfire_fused_nonlinear")
    assert torch.equal(plain, sr) and torch.equal(sr, fused)
    assert not torch.equal(dx, sr_dx)
    assert torch.equal(sr_dx, fused_dx)
