"""CPU coverage for Jetfire admission and frozen projections in three DiT families."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from library.models.moss_image.integration import load_dit as load_moss_dit
from library.models.qwen_image_2_1.training_blocks import install_training_block_projections
from library.quantization import JetfireTritonLinear, apply_jetfire_to_training_model
from library.quantization import jetfire_triton
from library.quantization.jetfire_block_int8 import block_int8_matmul, quantize_block_int8_2d
from library.quantization.training import validate_mixed_nf4_training
from library.training.compat_matrix import check_training_compat
from library.training.model_loading import _load_qwen_image_2_1_dit, _load_z_image_dit
from networks.lora_modules.lora import LoRAModule
from tests.test_webui_jetfire_m23_wiring import _web_preflight
from web.services.config.compat_messages_zh import STATIC_COMPAT_MESSAGES_ZH


FAMILIES = ("z_image", "qwen_image_2_1", "moss_image")
JETFIRE_MODES = ("w8a8_jetfire", "jetfire")


def _tiny_dit(family):
    if family == "z_image":
        from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel

        return ZImageTransformer2DModel(
            dim=32, n_layers=1, n_refiner_layers=1, n_heads=1, n_kv_heads=1,
            cap_feat_dim=32, axes_dims=[8, 12, 12], axes_lens=[128, 128, 128],
        )
    if family == "qwen_image_2_1":
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel

        return QwenImage21Transformer2DModel(
            num_layers=1, attention_head_dim=32, num_attention_heads=1,
            context_in_dim=4096, mlp_ratio=2, axes_dims_rope=(8, 12, 12),
        )
    from library.models.moss_image.dit import MOSSImageTransformer

    assert family == "moss_image"
    return MOSSImageTransformer(
        dim=32, ffn_dim=64, num_heads=1, num_layers=1,
        text_dim=32, freq_dim=32, latent_channels=32,
    )


@pytest.mark.parametrize(
    "family,stack,attention,mlp,other_mlp,main_counts,mlp_counts",
    [
        ("z_image", "layers.0", "attention.to_q", "feed_forward.w1",
         {"feed_forward.w2", "feed_forward.w3"}, (2, 5, 22), (1, 2, 26)),
        ("qwen_image_2_1", "transformer_blocks.0", "attn.to_q", "img_mlp.gate_layer",
         {"img_mlp.proj", "img_mlp.out"}, (2, 5, 8), (1, 2, 12)),
        ("moss_image", "layers.0", "proj.q", "proj.ffn_up_gate",
         {"proj.ffn_down"}, (2, 4, 17), (1, 1, 21)),
    ],
    ids=FAMILIES,
)
@pytest.mark.parametrize("scope", ["main_blocks", "mlp"])
def test_jetfire_wires_native_model_hierarchies(family, stack, attention, mlp, other_mlp, main_counts, mlp_counts, scope):
    model = _tiny_dit(family).to(dtype=torch.bfloat16).requires_grad_(False)
    block = model.get_submodule(stack)
    attention_linear = block.get_submodule(attention)
    mlp_linear = block.get_submodule(mlp)
    network = nn.Module()
    network.unet_loras = nn.ModuleList([
        LoRAModule(name, linear, lora_dim=4, alpha=4)
        for name, linear in (("attention", attention_linear), ("mlp", mlp_linear))
    ])
    for lora in network.unet_loras:
        lora.apply_to()
    original_attention_forward = network.unet_loras[0].org_forward

    summary = apply_jetfire_to_training_model(model, network, scope=scope, pack_device="cpu")

    assert (summary.lora_patched, summary.module_replaced, summary.skipped) == (
        main_counts if scope == "main_blocks" else mlp_counts
    )
    assert mlp_linear.weight.is_meta and mlp_linear._jetfire_codes.device.type == "cpu"
    assert attention_linear.weight.is_meta == (scope == "main_blocks")
    assert (network.unet_loras[0].org_forward == original_attention_forward) == (scope == "mlp")
    replaced = {
        name for name, module in model.named_modules() if isinstance(module, JetfireTritonLinear)
    }
    assert all(name.startswith(stack + ".") for name in replaced)
    mlp_paths = {f"{stack}.{name}" for name in other_mlp}
    assert mlp_paths <= replaced
    if scope == "mlp":
        assert replaced == mlp_paths
    if family == "z_image":
        assert isinstance(model.layers[0].adaLN_modulation[0], nn.Linear)


@pytest.fixture
def cpu_jetfire_kernels(monkeypatch):
    """Run the real Jetfire modules/autograd with CPU reference kernel implementations."""
    def quantize(tensor, *, scale_format, check_finite=False):
        assert tensor.device.type == "cpu"
        return jetfire_triton.pack_reference_to_triton(quantize_block_int8_2d(tensor, scale_format=scale_format))

    def matmul(left, right, *, bias=None, dtype=torch.float32, **transpose):
        result = block_int8_matmul(
            jetfire_triton.unpack_triton_to_reference(left), jetfire_triton.unpack_triton_to_reference(right),
            **transpose,
        )
        return (result if bias is None else result + bias.float()).to(dtype)

    monkeypatch.setattr(jetfire_triton, "triton_quantize_block_int8_2d", quantize)
    monkeypatch.setattr(jetfire_triton, "triton_block_int8_matmul", matmul)


def _run_forward(model, family):
    dtype = torch.bfloat16
    timestep = torch.tensor([0.5])
    if family == "z_image":
        latent = torch.randn(16, 1, 4, 4, dtype=dtype, requires_grad=True)
        prediction = model([latent], timestep, [torch.randn(3, 32, dtype=dtype)]).sample[0]
    elif family == "qwen_image_2_1":
        from library.models.qwen_image_2_1.family import forward_for_loss

        latent = torch.randn(1, 64, 2, 2, dtype=dtype, requires_grad=True)
        prediction = forward_for_loss(
            model, latent, torch.randn(1, 3, 4096, dtype=dtype),
            torch.ones(1, 3, dtype=torch.bool), timestep,
        )
    else:
        latent = torch.randn(2, 32, 2, 2, requires_grad=True)
        prediction = model(
            latent, timestep, torch.randn(2, 3, 32),
            encoder_attention_mask=torch.tensor([[True, True, True], [True, False, False]]),
        ).sample
    return latent, prediction


def _assert_backprop(prediction, latent):
    assert torch.isfinite(prediction).all()
    prediction.float().square().mean().backward()
    assert latent.grad is not None
    assert torch.isfinite(latent.grad).all() and latent.grad.count_nonzero() > 0


@pytest.mark.parametrize("family", FAMILIES)
def test_scope_all_forward_backward_with_packed_weights(family, cpu_jetfire_kernels):
    model = _tiny_dit(family).to(dtype=torch.bfloat16).requires_grad_(False)
    summary = apply_jetfire_to_training_model(model, nn.Module(), scope="all", pack_device="cpu")
    assert summary.module_replaced > 0
    if family == "z_image":
        assert summary.skipped == 1
        assert isinstance(model.t_embedder.mlp[0], nn.Linear)
        assert isinstance(model.t_embedder.mlp[2], JetfireTritonLinear)
    if family == "moss_image":
        for name in (
            "video_embedder", "text_embedder.proj", "time_embedding.0", "shared_block_modulation",
            "video_head_modulation", "layers.0.proj.q", "final_linear_video",
        ):
            projection = model.get_submodule(name)
            assert isinstance(projection, JetfireTritonLinear) and projection.weight is None
            assert projection.compute_dtype == torch.bfloat16

    latent, prediction = _run_forward(model, family)
    assert prediction.shape == latent.shape
    _assert_backprop(prediction, latent)


def test_moss_packed_block_forward_backward(cpu_jetfire_kernels):
    model = _tiny_dit("moss_image").to(dtype=torch.bfloat16).requires_grad_(False)
    apply_jetfire_to_training_model(model, nn.Module(), scope="main_blocks", pack_device="cpu")
    block = model.layers[0]
    assert isinstance(block.proj["q"], JetfireTritonLinear) and block.proj["q"].weight is None
    hidden = torch.randn(1, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    rope = torch.cat((torch.zeros(1, 5, 16), torch.ones(1, 5, 16)), dim=-1)
    modulation = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    prediction = block.forward_packed(hidden, rope, modulation, ((0, 2), (2, 5)))
    assert prediction.shape == hidden.shape
    _assert_backprop(prediction, hidden)


@pytest.mark.parametrize(
    "family,loader,weight_loader",
    [
        ("z_image", _load_z_image_dit, "load_z_image_transformer"),
        ("qwen_image_2_1", _load_qwen_image_2_1_dit, "load_qwen_image_2_1_transformer"),
        ("moss_image", load_moss_dit, "load_moss_transformer"),
    ],
    ids=FAMILIES,
)
@pytest.mark.parametrize("compute", (*JETFIRE_MODES, "bf16"))
def test_jetfire_loads_dit_on_cpu_without_swap(tmp_path, monkeypatch, family, loader, weight_loader, compute):
    model = _tiny_dit(family)
    paths = []
    accelerator = SimpleNamespace(device=torch.device("meta"))
    args = SimpleNamespace(
        pretrained_model_name_or_path=str(tmp_path / "dit"), base_compute=compute,
        model_family=family, blocks_to_swap=0, attn_mode="torch",
    )

    def load_transformer(path, *, dtype, device):
        paths.append((path, dtype, device))
        return model

    monkeypatch.setattr(f"library.models.{family}.weights.{weight_loader}", load_transformer)
    trainer = SimpleNamespace()
    text_encoders = []
    assert loader(trainer, args, torch.bfloat16, accelerator, text_encoders) == (model, text_encoders)
    assert not trainer.is_swapping_blocks
    expected_device = accelerator.device if compute == "bf16" else "cpu"
    assert paths == [(args.pretrained_model_name_or_path, torch.bfloat16, expected_device)]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("compute", JETFIRE_MODES)
def test_jetfire_passes_compat_and_web_preflight(tmp_path, monkeypatch, family, compute):
    config, web = _web_preflight(tmp_path, monkeypatch, model_family=family, base_compute=compute)
    assert check_training_compat(config).ok
    assert web["ok"], web["errors"]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("compute", ["fp16", "none", "off"])
def test_bf16_aliases_pass_family_compatibility(family, compute):
    assert check_training_compat({"model_family": family, "base_compute": compute}).ok


@pytest.mark.parametrize("family", FAMILIES)
def test_unknown_compute_has_invalid_base_compute_error(family):
    result = check_training_compat({"model_family": family, "base_compute": "unknown"}, unverified_policy="allow")
    assert any(issue.code == "invalid_base_compute" for issue in result.errors)


def _assert_web_error(web, code):
    message = STATIC_COMPAT_MESSAGES_ZH[code]
    assert not web["ok"]
    assert any("\u4e00" <= character <= "\u9fff" for character in message)
    assert {"level": "error", "key": "base_compute", "message": message} in web["errors"]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("compute", ["nf4", "w8a16_convrot", "w8a8_convrot", "w8a16", "w8a8"])
def test_legacy_quantization_stays_unsupported(tmp_path, monkeypatch, family, compute):
    config, web = _web_preflight(tmp_path, monkeypatch, model_family=family, base_compute=compute)
    code = f"{family}_base_compute"
    assert [issue.code for issue in check_training_compat(config).errors] == [code]
    _assert_web_error(web, code)


@pytest.mark.parametrize("family", ["z_image", "qwen_image_2_1"])
@pytest.mark.parametrize("compute", JETFIRE_MODES)
def test_mixed_nf4_rejects_jetfire_in_preflight_and_runtime(tmp_path, monkeypatch, family, compute):
    config, web = _web_preflight(
        tmp_path, monkeypatch, model_family=family, base_compute=compute, mixed_nf4=True,
        gradient_checkpointing=True, compat_unverified_policy="allow",
    )
    code = f"{family}_mixed_nf4_base_compute"
    for policy in ("strict", "warn", "allow"):
        result = check_training_compat(config, unverified_policy=policy)
        assert [(issue.code, issue.key) for issue in result.errors] == [(code, "base_compute")]
        assert not result.relaxed
    _assert_web_error(web, code)
    model = SimpleNamespace(_mixed_nf4_family=family)
    with pytest.raises(ValueError, match="Mixed NF4 training requires base_compute=bf16"):
        validate_mixed_nf4_training(model, config)
    validate_mixed_nf4_training(model, dict(config, base_compute="bf16"))
    for alias in ("fp16", "none", "off"):
        assert [issue.code for issue in check_training_compat(dict(config, base_compute=alias)).errors] == [code]


@pytest.mark.parametrize("compute", JETFIRE_MODES)
def test_qwen_fused_projections_reject_jetfire_in_preflight_and_runtime(tmp_path, monkeypatch, compute):
    config, web = _web_preflight(
        tmp_path, monkeypatch, model_family="qwen_image_2_1", base_compute=compute,
        qwen_fused_projections="all", gradient_checkpointing=True, compat_unverified_policy="allow",
    )
    code = "qwen_fused_projections_base_compute"
    assert [issue.code for issue in check_training_compat(config).errors] == [code]
    _assert_web_error(web, code)
    with pytest.raises(ValueError, match="qwen_fused_projections requires base_compute=bf16"):
        install_training_block_projections(SimpleNamespace(**config), nn.Module(), nn.Module())


@pytest.mark.parametrize(
    "family,code",
    [
        ("z_image", "pipeline_parallel_runtime_unavailable"),
        ("qwen_image_2_1", "pipeline_parallel_config"),
        ("moss_image", "pipeline_parallel_quantization_unsupported"),
    ],
    ids=FAMILIES,
)
def test_pipeline_parallel_rejects_jetfire(tmp_path, monkeypatch, family, code):
    config, web = _web_preflight(
        tmp_path, monkeypatch, model_family=family, base_compute="w8a8_jetfire", world_size=2,
        pipeline_parallel=True, pipeline_parallel_stages=2, pipeline_parallel_microbatches=2,
        mixed_precision="fp16", seed=1,
    )
    result = check_training_compat(config, world_size=2)
    assert any(issue.code == code and issue.key == "pipeline_parallel" for issue in result.errors)
    assert not web["ok"] and any(item["key"] == "pipeline_parallel" for item in web["errors"])


@pytest.mark.parametrize("family", ["z_image", "qwen_image_2_1"])
@pytest.mark.parametrize("scope", ["mlp", "main_blocks", "all"])
@pytest.mark.parametrize("fused", [False, True])
def test_diffusers_shared_projection_training(family, scope, fused):
    torch.manual_seed(59)
    model = _tiny_dit(family).bfloat16().requires_grad_(False)
    if family == "z_image":
        block = model.layers[0]
        projections = (block.attention.to_q, block.feed_forward.w1, block.feed_forward.w2)
    else:
        block = model.transformer_blocks[0]
        projections = (block.attn.to_q, block.img_mlp.gate_layer, block.img_mlp.out)
    network = nn.Module()
    network.unet_loras = nn.ModuleList()
    for index, layer in enumerate(projections):
        adapter = LoRAModule(f"lora_{index}", layer, lora_dim=4, alpha=4).bfloat16()
        adapter.apply_to()
        nn.init.normal_(adapter.lora_up.weight, std=0.05)
        network.unet_loras.append(adapter)
    summary = apply_jetfire_to_training_model(model, network, scope=scope, fused_nonlinear=fused)
    expected = 2 if scope == "mlp" else 3
    assert summary.fused_nonlinear_write_fp == (expected if fused else 0)
    if family == "z_image" and scope == "all":
        expected += 6  # Both the text and noise refiners have three producers.
    assert summary.fused_nonlinear_producers == (expected if fused else 0)
    latent, prediction = _run_forward(model, family)
    _assert_backprop(prediction, latent)
    for param in network.parameters():
        assert param.grad is not None and param.grad.isfinite().all() and param.grad.count_nonzero()


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("with_lora", [False, True])
def test_z_image_jetfire_w2_preserves_small_swiglu_rows(fused, with_lora):
    model = _tiny_dit("z_image").bfloat16().requires_grad_(False)
    ffn = model.layers[0].feed_forward
    for layer in (ffn.w1, ffn.w3, ffn.w2):
        nn.init.eye_(layer.weight)
    network = nn.Module()
    if with_lora:
        adapter = LoRAModule("lora_w2", ffn.w2, lora_dim=4, alpha=4).bfloat16()
        nn.init.eye_(adapter.lora_down.weight)
        nn.init.eye_(adapter.lora_up.weight)
        adapter.apply_to()
        network.unet_loras = nn.ModuleList([adapter])
    apply_jetfire_to_training_model(model, network, scope="mlp", fused_nonlinear=fused)
    assert getattr(ffn, "_jetfire_w2_ok", False) == fused
    if fused:
        assert ffn._jetfire_w2_fp == with_lora

    # W1/W3 can represent both inputs exactly. After SwiGLU the first row
    # exceeds the second by >5000x and used to wipe it out in the same tile.
    x = torch.zeros(1, 33, 32, dtype=torch.bfloat16)
    x[0, :2, 0] = torch.tensor([64.0, 1.0])
    x.requires_grad_()
    actual = ffn(x)
    expected = torch.nn.functional.silu(x.detach().float()) * x.detach().float()
    if with_lora:
        expected *= 2
    torch.testing.assert_close(actual.float(), expected, rtol=0.01, atol=0)
    actual.sum().backward()
    assert x.grad.isfinite().all() and x.grad[0, 1, 0] > 0
    for parameter in network.parameters():
        assert parameter.grad.isfinite().all() and parameter.grad.count_nonzero()


@pytest.mark.parametrize("dtype, peak", [(torch.float16, 256.0), (torch.bfloat16, 2.0**121)])
def test_z_image_jetfire_w2_closed_gate_keeps_scaled_up_finite(dtype, peak):
    from library.quantization.jetfire_rowwise import swiglu_row_scale

    # The closed channel contributes nothing to the row peak, but its up
    # value must still fit when scaled before the fused SwiGLU operation.
    gate = torch.tensor([[-100.0, 0.001]], dtype=dtype)
    up = torch.tensor([[peak, 1.0]], dtype=dtype)
    scale = swiglu_row_scale(gate, up)
    assert (up / scale).isfinite().all()


@pytest.mark.parametrize("mode", ["bidirectional_int8", "forward_int8_backward_bf16"])
def test_z_image_jetfire_w2_separate_input_weight_and_gradient_scales(mode):
    from library.quantization.jetfire_fused_wiring import apply_jetfire_fused_nonlinear

    model = _tiny_dit("z_image").bfloat16().requires_grad_(False)
    ffn = model.layers[0].feed_forward
    for layer in (ffn.w1, ffn.w2, ffn.w3):
        nn.init.eye_(layer.weight)
    apply_jetfire_to_training_model(model, nn.Module(), mode=mode, scope="mlp", scale_format="fp32")
    apply_jetfire_fused_nonlinear(model, scale_format="e8m0")
    assert ffn.w2.scale_format == "fp32" and ffn._jetfire_w2_ok
    x = torch.ones(1, 2, 32, dtype=torch.bfloat16)
    torch.testing.assert_close(ffn(x).float(), torch.nn.functional.silu(x.float()), rtol=0.01, atol=0)

    hidden = torch.zeros(3, ffn.w2.in_features, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.zeros(3, 32, dtype=hidden.dtype)
    dy[:2, 0] = torch.tensor([65536.0, 1 / 32])
    ffn.w2(hidden).backward(dy)
    torch.testing.assert_close(hidden.grad[:, :32], dy, rtol=0, atol=0)


@pytest.mark.parametrize("fused", [False, True])
def test_qwen_jetfire_dynamic_fullgraph_with_mask(fused):
    model = _tiny_dit("qwen_image_2_1").bfloat16().requires_grad_(False)
    apply_jetfire_to_training_model(model, nn.Module(), fused_nonlinear=fused)
    block = model.transformer_blocks[0]
    compiled = torch.compile(block.forward, backend="eager", dynamic=True, fullgraph=True)
    for length in (15, 33):
        x = torch.randn(2, length, 32, dtype=torch.bfloat16, requires_grad=True)
        mod = torch.randn(3, 128, dtype=torch.bfloat16, requires_grad=True)
        mask = torch.arange(length) > 4
        expected = block(x, mod, target_token_mask=mask)
        actual = compiled(x, mod, target_token_mask=mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        dy = torch.randn_like(actual)
        grads = torch.autograd.grad(actual, (x, mod), dy)
        torch.testing.assert_close(grads, torch.autograd.grad(expected, (x, mod), dy), rtol=0, atol=0)


def test_qwen_compiled_swap_rejected_before_jetfire_packing():
    model = _tiny_dit("qwen_image_2_1").requires_grad_(False)
    model._qwen_image_2_1_blocks_compiled = True
    with pytest.raises(RuntimeError, match="before Qwen Image 2.1 block compilation"):
        apply_jetfire_to_training_model(model, nn.Module(), fused_nonlinear=True)
    assert type(model.transformer_blocks[0].attn.to_q) is nn.Linear


@pytest.mark.parametrize("family", ["z_image", "qwen_image_2_1"])
@pytest.mark.parametrize("custom", ["block", "attention", "norm", "late_hooks"])
def test_diffusers_jetfire_preserves_custom_forwards_and_dense_hook_inputs(family, custom):
    model = _tiny_dit(family).bfloat16().requires_grad_(False)
    if family == "z_image":
        block = model.layers[0]
        attn, mlp, norm = block.attention, block.feed_forward, block.attention_norm1
    else:
        block = model.transformer_blocks[0]
        attn, mlp, norm = block.attn, block.img_mlp, block.img_norm1
    calls = []

    def record(module, args, kwargs):
        value = args[0] if args else kwargs["hidden_states"]
        assert isinstance(value, torch.Tensor) and value.isfinite().all()
        calls.append(module)

    if custom != "late_hooks":
        target = {"block": block, "attention": attn, "norm": norm}[custom]
        original = target.forward

        def wrapped(*args, **kwargs):
            record(target, args, kwargs)
            return original(*args, **kwargs)

        target.forward = wrapped
    apply_jetfire_to_training_model(model, nn.Module(), fused_nonlinear=True)
    if custom == "late_hooks":
        attn.register_forward_pre_hook(record, with_kwargs=True)
        mlp.register_forward_pre_hook(record, with_kwargs=True)
    latent, prediction = _run_forward(model, family)
    _assert_backprop(prediction, latent)
    assert calls == ([attn, mlp] if custom == "late_hooks" else [target])
