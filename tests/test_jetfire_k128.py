"""Asymmetric Jetfire FFN down projections, physical K32 grid and K32 dY."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from library.quantization import jetfire_triton as jt
from library.quantization.jetfire_block_int8 import _K128, estimate_block_int8_bytes
from library.quantization.jetfire_fused_nonlinear import (
    fused_gelu_quantize_block_int8_2d,
    fused_situ_glu_quantize_block_int8_2d,
    fused_swiglu_quantize_block_int8_2d,
)
from library.quantization.jetfire_fused_wiring import apply_jetfire_fused_nonlinear, moss_ffn, moss_norm, project
from library.quantization.jetfire_wiring import _k128_down_names, apply_jetfire_to_training_model
from library.training.bootstrap import TrainingBootstrap
from library.training.metadata import update_anima_metadata
from networks.lora_modules.lora import LoRAModule


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8, reason="requires SM80+",
))]


@pytest.mark.parametrize("device", DEVICES)
def test_k128_requantizes_original_values_and_pads_rows(device):
    x = torch.zeros(35, 256, device=device)
    x[:32, :32] = 1.03125
    x[:32, 96:128] = 8
    x[32:, 128:] = 127
    packed = jt._linear_quantize(x, scale_format=_K128)
    assert packed.scale_format == _K128
    assert estimate_block_int8_bytes(tuple(x.shape), scale_format=_K128).packed_bytes == (
        packed.codes.nbytes + packed.scales.nbytes
    )
    assert packed.scales.tolist() == [[124] * 4 + [0] * 4, [0] * 4 + [127] * 4]
    assert (packed.codes[:32, :32] == 8).all()
    assert (packed.codes[:32, 96:128] == 64).all()
    assert (packed.codes[32:35, 128:] == 127).all()
    assert not packed.codes[35:].count_nonzero()
    with pytest.raises(ValueError, match="K128"):
        jt._linear_quantize(x[:, :96], scale_format=_K128)


@pytest.mark.parametrize("assign", [False, True])
def test_k128_rejects_k32_checkpoint_before_copy(assign):
    w = torch.tensor([1., 2., 4., 8.]).repeat_interleave(32).expand(128, -1)
    source = jt.JetfireTritonLinear(w)
    target = jt.JetfireTritonLinear(w, scale_format=_K128)
    target.load_state_dict(target.state_dict(), assign=assign)
    original = target.codes.clone()
    with pytest.raises(ValueError, match="K128"):
        target.load_state_dict(source.state_dict(), assign=assign)
    assert torch.equal(original, target.codes)
    with pytest.raises(ValueError, match="K128"):
        jt.PackedBlockInt8Matrix(w.shape, source.codes, source.scales, _K128)


def test_k128_fullgraph_has_no_scale_value_checks():
    layer = jt.JetfireTritonLinear(torch.randn(128, 128), scale_format=_K128, mode="bidirectional_int8")
    x = torch.randn(35, 128, requires_grad=True)
    y = torch.compile(layer, backend="eager", fullgraph=True)(x)
    torch.testing.assert_close(y, layer(x), rtol=0, atol=0)
    assert torch.autograd.grad(y.sum(), x)[0].isfinite().all()


def test_k128_preflight_is_atomic_for_invalid_or_shared_layers():
    layer = nn.Linear(128, 128)
    model = nn.ModuleDict({"blocks": nn.ModuleList([nn.ModuleDict({"mlp": nn.ModuleDict({
        "layer1": nn.Linear(128, 128), "layer2": layer,
    })})]), "head": layer}).requires_grad_(False)
    with pytest.raises(ValueError, match="K128"):
        apply_jetfire_fused_nonlinear(model, scale_format=_K128)
    for requested in ("0", "1", "0,1", "-1", "0,all"):
        with pytest.raises(ValueError, match="K128"):
            apply_jetfire_to_training_model(model, nn.Module(), _k128_names=_k128_down_names("anima", requested))
        assert type(model.blocks[0].mlp.layer1) is nn.Linear
        assert model.head is model.blocks[0].mlp.layer2 and model.head.weight.numel() == 128**2


@pytest.mark.parametrize("base_compute", ["w8a8_jetfire", "jetfire"])
def test_k128_selection_and_metadata_only_include_requested_down(monkeypatch, base_compute):
    model = nn.ModuleDict({"blocks": nn.ModuleList([
        nn.ModuleDict({"mlp": nn.ModuleDict({"gate": nn.Linear(128, 128), "down": nn.Linear(128, 128)})})
        for _ in range(2)
    ])})
    args = SimpleNamespace(
        base_compute=base_compute, model_family="krea2_raw", jetfire_backward_scale="e8m0",
        weighting_scheme="none", logit_mean=0, logit_std=1, mode_scale=1, timestep_sampling="uniform",
        sigmoid_scale=1, discrete_flow_shift=1,
    )
    monkeypatch.setenv("DRAGON_JETFIRE_K128_BLOCKS", "1")
    assert TrainingBootstrap.maybe_apply_jetfire_base(args, nn.Module(), unet=model)
    assert model.blocks[0].mlp.down.scale_format == "e8m0"
    assert model.blocks[1].mlp.gate.scale_format == "e8m0"
    down = model.blocks[1].mlp.down
    assert down.scale_format == _K128 and down.backward_scale_format == "e8m0"
    metadata = {}
    update_anima_metadata(metadata, args)
    assert metadata["ss_base_compute"] == "w8a8_jetfire"
    assert metadata["ss_jetfire_k128_projections"] == "blocks.1.mlp.down"


def _family_block(family):
    if family == "moss_image":
        from library.models.moss_image.math import _Block

        return _Block(128, 256, 4), "layers", "proj.ffn_down"
    if family == "z_image":
        from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock

        return ZImageTransformerBlock(0, 384, 6, 6, 1e-5, True), "layers", "feed_forward.w2"
    if family == "qwen_image_2_1":
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock

        return QwenImage21TransformerBlock(128, 4, 32, 2), "transformer_blocks", "img_mlp.out"
    if family == "anima":
        from library.anima.models import GPT2FeedForward

        return nn.ModuleDict({"mlp": GPT2FeedForward(128, 256)}), "blocks", "mlp.layer2"
    from library.models.krea2_raw.dit import SwiGLU

    return nn.ModuleDict({"mlp": SwiGLU(128, 2)}), "blocks", "mlp.down"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", ["anima", "krea2_raw", "moss_image", "z_image", "qwen_image_2_1"])
@pytest.mark.parametrize("adapted", [False, True])
def test_k128_bootstrap_fused_down(monkeypatch, device, family, adapted):
    torch.manual_seed(731)
    block, stack, path = _family_block(family)
    model = nn.ModuleDict({stack: nn.ModuleList([block])}).to(device, torch.bfloat16).requires_grad_(False)
    base = block.get_submodule(path)
    net = nn.Module()
    if adapted:
        lora = LoRAModule("down", base, lora_dim=4, alpha=4)
        lora.apply_to()
        net.unet_loras = nn.ModuleList([lora]).to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            lora.lora_up.weight.normal_(std=0.001)
    args = SimpleNamespace(base_compute="w8a8_jetfire", model_family=family, jetfire_scope="mlp",
                           jetfire_fused_nonlinear=True, jetfire_stochastic_rounding=True)
    monkeypatch.setenv("DRAGON_JETFIRE_K128_BLOCKS", "0")
    assert TrainingBootstrap.maybe_apply_jetfire_base(args, net, unet=model)
    assert args._jetfire_k128_names == [f"{stack}.0.{path}"]
    down = block.get_submodule(path)
    assert [m for m in model.modules() if getattr(m, "_jetfire_input_format", None) == _K128] == [down]
    owner = block if family == "moss_image" else block.get_submodule(path.split(".")[0])
    group = "down" if family == "moss_image" else path.split(".")[-1]
    assert getattr(owner, f"_jetfire_{group}_ok")
    assert getattr(owner, f"_jetfire_{group}_format") == _K128
    assert getattr(owner, f"_jetfire_{group}_fp") == adapted
    x = torch.randn(1, 135, down.out_features, device=device, dtype=torch.bfloat16, requires_grad=True)
    if family == "moss_image":
        scale = torch.zeros_like(x[:, 0])
        y = moss_ffn(block, x, scale, scale, x.dtype, None)
    else:
        y = owner(x)
    assert y.isfinite().all()
    y.float().square().mean().backward()
    for param in [x, *net.parameters()]:
        assert param.grad.isfinite().all() and param.grad.count_nonzero()
    if adapted:
        before = [p.detach().clone() for p in net.parameters()]
        torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.).step()
        assert all(p.isfinite().all() and not torch.equal(p, old) for p, old in zip(net.parameters(), before))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fused", [False, True])
def test_z_image_w2_row_balance_respects_selected_k128_and_k32_dy(monkeypatch, device, fused):
    blocks = nn.ModuleList([_family_block("z_image")[0] for _ in range(2)])
    model = nn.ModuleDict({"layers": blocks}).to(device, torch.bfloat16).requires_grad_(False)
    for block in blocks:
        ffn = block.feed_forward
        for layer in (ffn.w1, ffn.w2, ffn.w3):
            nn.init.eye_(layer.weight)
    args = SimpleNamespace(base_compute="w8a8_jetfire", model_family="z_image", jetfire_scope="mlp",
                           jetfire_fused_nonlinear=fused)
    monkeypatch.setenv("DRAGON_JETFIRE_K128_BLOCKS", "1")
    assert TrainingBootstrap.maybe_apply_jetfire_base(args, nn.Module(), unet=model)

    # Both formats store uint8 scales. Distinguish them by the effect of a
    # large value on a different K32 stripe in the same row, then check that
    # the next token is protected from that value by W2 row balancing.
    x = torch.zeros(1, 33, 384, device=device, dtype=torch.bfloat16)
    x[0, 0, 0] = 64
    x[0, 0, 96] = x[0, 1, 0] = 1
    k32, k128 = (block.feed_forward(x) for block in blocks)
    assert k32[0, 0, 96] > 0 and k128[0, 0, 96] == 0
    assert k32[0, 1, 0] > 0 and k128[0, 1, 0] == k32[0, 1, 0]
    assert k128[0, 0, 0] == 4096

    w2 = blocks[1].feed_forward.w2
    hidden = x.new_zeros(2, w2.in_features, requires_grad=True)
    dy = x.new_zeros(2, w2.out_features)
    dy[0, 0] = 65536
    dy[0, 96] = dy[1, 0] = 1 / 32
    w2(hidden).backward(dy)
    torch.testing.assert_close(hidden.grad[:, :w2.out_features], dy, rtol=0, atol=0)


def test_rebinding_norm_preserves_requested_activation_format():
    block, stack, _ = _family_block("moss_image")
    root = nn.ModuleDict({stack: nn.ModuleList([block])}).requires_grad_(False)
    apply_jetfire_to_training_model(root, nn.Module(), scale_format="fp32")
    apply_jetfire_fused_nonlinear(root, scale_format="e8m0")
    x = torch.randn(1, 13, 128)
    zero = torch.zeros_like(x[:, 0])
    payload = moss_norm(block, x, block.norm1, zero, zero, x.dtype, None, "qkv")
    assert project(block.proj["q"], payload).isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["gelu", "swiglu", "situ"])
def test_fused_k128_codes_match_rounded_carrier(device, kind):
    x = torch.randn(135, 256, device=device, dtype=torch.bfloat16)
    x[:, 32:64] *= 10
    if kind == "gelu":
        value, codes, scales = fused_gelu_quantize_block_int8_2d(x, scale_format=_K128)
    elif kind == "swiglu":
        value, codes, scales = fused_swiglu_quantize_block_int8_2d(x, x, scale_format=_K128)
    else:
        value, codes, scales = fused_situ_glu_quantize_block_int8_2d(x, scale_format=_K128)
    expected = jt._quantize_reference(value.cpu(), _K128)
    assert torch.equal(codes.cpu(), expected.codes) and torch.equal(scales.cpu(), expected.scales)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows,rank,bias", [(31, 0, False), (161, 0, True), (256, 16, False), (4193, 17, True)])
def test_k128_full_grid_and_k32_backward(device, rows, rank, bias):
    torch.manual_seed(731)
    x = torch.randn(rows, 384, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(256, 384, device=device, dtype=x.dtype)
    packed = jt._linear_quantize(w, scale_format=_K128)
    b = torch.randn(256, device=device, dtype=x.dtype) if bias else None
    kwargs = dict(prequantized_weight=packed, mode="bidirectional_int8", scale_format=_K128)
    if rank:
        h = torch.randn(rows, rank, device=device, dtype=x.dtype)
        up = torch.randn(256, rank, device=device, dtype=x.dtype)
        y = jt.jetfire_triton_linear_lora(x, h, up, b, **kwargs)
    else:
        y = jt.jetfire_triton_linear(x, None, b, **kwargs)
    dy = torch.randn_like(y)
    dx, = torch.autograd.grad(y, x, dy)
    qx = jt._linear_quantize(x.detach(), scale_format=_K128)
    qdy = jt._linear_quantize(dy, scale_format="fp32")
    if device == "cuda":
        # Same codes, independent per-stripe scales force the old K32 dispatch.
        qx = jt.PackedBlockInt8Matrix(qx.shape, qx.codes, qx.scales, "e8m0")
    reference = jt._linear_product(qx, packed, transpose_right=True, dtype=torch.float32, bias=b)
    if rank:
        reference += h.float() @ up.float().T
    assert (y.float() - reference).norm() / reference.norm() < 0.006
    expected_dx = jt._linear_product(qdy, packed, dtype=x.dtype)
    torch.testing.assert_close(dx, expected_dx, rtol=0, atol=0)
