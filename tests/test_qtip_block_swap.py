from __future__ import annotations

import gc
import os
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from library.quantization import qtip_triton
from library.quantization.qtip_checkpoint import load_qtip_into, save_qtip_checkpoint
from library.quantization.qtip_linear import (
    QtipReferenceLinear,
    enable_qtip_block_swap,
)
from library.quantization.qtip_trellis import (
    QtipConfig,
    QtipTrellisTensor,
    dequantize_qtip_trellis,
    quantize_qtip_trellis,
)
from library.quantization.qtip_triton import QtipTritonLinear
from library.quantization.training import qtip_training_errors
from library.runtime import offloading
from library.runtime.block_swap_controller import ExplicitBlockSwapMixin
from library.runtime.block_swap_payload import (
    BlockSwapManagedTensor,
    block_swap_payload_residency,
    set_block_swap_payload_placement,
)
from library.training.bootstrap import TrainingBootstrap
from library.training.compat_matrix import check_training_compat
from library.training.unet_prepare import prepare_unet_with_accelerator
from networks.lora_modules.lora import LoRAModule


requires_cuda = pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available(),
    reason="Requires CUDA for QTIP Triton and actual pinned H2D block-swap transfers",
)
_BLOCK_COUNT = 6
_SWAP_COUNT = 3


def _qweight(seed: int = 7, shape: tuple[int, int] = (32, 64), *, bits: int = 4, L: int = 8):
    gen = torch.Generator().manual_seed(seed)
    config = QtipConfig(bits=bits, L=L, seq_len=64, seed=seed)
    weight = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25
    bias = torch.randn(shape[0], generator=gen, dtype=torch.bfloat16) * 0.1
    return quantize_qtip_trellis(weight, config), bias


def _carriers(module: nn.Module) -> dict[str, BlockSwapManagedTensor]:
    return {name: child for name, child in module.named_modules() if isinstance(child, BlockSwapManagedTensor)}


def _grads(inputs: torch.Tensor, network: nn.Module):
    return (inputs.grad, *(param.grad for param in network.parameters()))


class _TinyQtipBlock(nn.Module):
    def __init__(self, width: int, *, seed: int, proj_qtip: bool, out_qtip: bool):
        super().__init__()
        self.proj = self._make_linear(width, seed=seed, qtip=proj_qtip)
        self.out = self._make_linear(width, seed=seed + 100, qtip=out_qtip)

    @staticmethod
    def _make_linear(width: int, *, seed: int, qtip: bool) -> nn.Module:
        gen = torch.Generator().manual_seed(seed)
        linear = nn.Linear(width, width, bias=True, dtype=torch.bfloat16)
        with torch.no_grad():
            linear.weight.copy_(torch.randn((width, width), generator=gen, dtype=torch.bfloat16) * 0.2)
            linear.bias.copy_(torch.randn(width, generator=gen, dtype=torch.bfloat16) * 0.05)
        if not qtip:
            return linear
        cfg = QtipConfig(bits=4, L=8, seq_len=64, seed=seed)
        qweight = quantize_qtip_trellis(linear.weight.float(), cfg)
        return QtipTritonLinear(qweight, linear.bias.detach(), compute_dtype=torch.bfloat16)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + 0.5 * self.out(F.silu(self.proj(hidden)))


class _TinyQtipStack(ExplicitBlockSwapMixin, nn.Module):
    def __init__(self, width: int, *, heterogeneous: bool = False):
        super().__init__()
        patterns = (
            ((False, True), (True, False), (True, True), (False, False), (True, False), (False, True))
            if heterogeneous
            else ((True, True),) * _BLOCK_COUNT
        )
        self.blocks = nn.ModuleList(
            _TinyQtipBlock(width, seed=10 + idx, proj_qtip=pq, out_qtip=oq)
            for idx, (pq, oq) in enumerate(patterns)
        )
        self.blocks_to_swap = 0

    def forward(self, hidden: torch.Tensor, *, checkpointing: bool, before_block=None) -> torch.Tensor:
        for index, block in enumerate(self.blocks):
            if self.blocks_to_swap:
                self.offloader.wait_for_block(index)
            if before_block is not None:
                before_block(block)
            hidden = checkpoint(block, hidden, use_reentrant=False) if checkpointing else block(hidden)
            if self.blocks_to_swap:
                self.offloader.submit_move_blocks(self.blocks, index)
        return hidden


def _make_qtip_stack(width: int, *, heterogeneous: bool = False):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = _TinyQtipStack(width, heterogeneous=heterogeneous).requires_grad_(False)
        network = nn.Module()
        loras = []
        for idx, block in enumerate(model.blocks):
            for name in ("proj", "out"):
                lora = LoRAModule(f"b{idx}_{name}", getattr(block, name), lora_dim=4, alpha=4)
                lora.apply_to()
                with torch.no_grad():
                    lora.lora_up.weight.fill_(1 / 128)
                loras.append(lora)
        network.unet_loras = nn.ModuleList(loras)
    return model, network


@pytest.fixture
def cpu_qtip_triton(monkeypatch):
    def fake_triton_linear(x: torch.Tensor, qweight_or_provider, bias: torch.Tensor | None = None):
        class _CpuQtipFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp, qw_or_prov, b):
                provider = qw_or_prov if callable(qw_or_prov) else None
                qw = provider() if provider is not None else qw_or_prov
                ctx.config = qw.config
                ctx.qweight_shape = qw.shape
                ctx.provider = provider if ctx.needs_input_grad[0] else None
                if ctx.needs_input_grad[0] and provider is None:
                    ctx.save_for_backward(qw.packed_codes, qw.scales)
                weight = dequantize_qtip_trellis(qw).to(dtype=inp.dtype)
                b_cast = b.to(dtype=inp.dtype) if b is not None else None
                return F.linear(inp, weight, b_cast)

            @staticmethod
            def backward(ctx, grad_out):
                dx = None
                if ctx.needs_input_grad[0]:
                    qw = (
                        ctx.provider()
                        if ctx.provider is not None
                        else QtipTrellisTensor(ctx.qweight_shape, *ctx.saved_tensors, ctx.config)
                    )
                    weight = dequantize_qtip_trellis(qw).to(dtype=grad_out.dtype)
                    dx = grad_out @ weight
                return dx, None, None

        return _CpuQtipFn.apply(x, qweight_or_provider, bias)

    monkeypatch.setattr(qtip_triton, "qtip_triton_linear", fake_triton_linear)


@pytest.mark.parametrize("linear_type", [QtipReferenceLinear, QtipTritonLinear])
def test_qtip_block_swap_hosts_payload_and_excludes_state(linear_type):
    qweight, bias = _qweight()
    module = linear_type(qweight, bias, block_swap=True)
    assert isinstance(module._modules["_qtip_codes_payload"], BlockSwapManagedTensor)
    assert module.packed_codes.dtype == torch.uint8
    assert module.scale_bits.dtype == torch.int32
    assert torch.equal(module.scales, qweight.scales)
    assert isinstance(module._modules["_qtip_bias_payload"], BlockSwapManagedTensor)
    state = module.state_dict()
    assert not any(key in state for key in ("packed_codes", "scales", "bias"))
    module.set_extra_state(module.get_extra_state())
    with pytest.raises(RuntimeError, match="shape or config"):
        module.set_extra_state({"shape": (1, 2), "config": {}})


def test_enable_block_swap_and_apply_preserve_scale_bits():
    qweight, bias = _qweight()
    module = QtipReferenceLinear(qweight, bias)
    before = module.scale_bits.clone()
    module.enable_block_swap()
    assert module.enable_block_swap() is module
    assert torch.equal(module.scale_bits, before)
    module.to(dtype=torch.bfloat16)
    assert module.scales.dtype == torch.float32
    assert torch.equal(module.scale_bits, before)
    assert not any(key in module.state_dict() for key in ("packed_codes", "scales", "bias"))
    set_block_swap_payload_placement(module, active=True)
    guarded = QtipReferenceLinear(qweight)
    guarded.add_module("_qtip_codes_payload", BlockSwapManagedTensor(qweight.packed_codes))
    set_block_swap_payload_placement(guarded, active=True)
    with pytest.raises(RuntimeError, match="placement is active"):
        guarded.enable_block_swap()
    with pytest.raises(RuntimeError, match="placement is active"):
        module._load_from_state_dict(
            {"packed_codes": module.packed_codes, "scales": module.scales},
            "", {}, True, [], [], [],
        )
    assert block_swap_payload_residency(module)["total_tensors"] == 3
    set_block_swap_payload_placement(module, active=False)


def test_enable_qtip_block_swap_converts_all_supported_linears():
    qweight, _ = _qweight()
    model = nn.Sequential(QtipReferenceLinear(qweight), QtipTritonLinear(qweight))
    assert enable_qtip_block_swap(model) == 2
    assert enable_qtip_block_swap(model) == 0


def test_inactive_swap_payload_loads_legacy_tensors():
    qweight, bias = _qweight()
    original = QtipReferenceLinear(qweight, bias).state_dict()
    swapped = QtipReferenceLinear(qweight, bias, block_swap=True)
    incompatible = dict(original)
    incompatible["packed_codes"] = torch.zeros_like(original["packed_codes"])
    assert swapped.load_state_dict(incompatible, strict=True).missing_keys == []
    assert torch.count_nonzero(swapped.packed_codes) == 0


@pytest.mark.parametrize("family", ["krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])
def test_qtip_swap_training_contract_requires_bf16_transfer(family):
    valid = {
        "base_compute": "bf16",
        "mixed_precision": "bf16",
        "adaptive_precision": "off",
        "block_swap_transfer_dtype": "bf16",
        "selective_checkpoint": "off",
        "network_module": "networks.lora_anima",
        "gradient_checkpointing": True,
        "blocks_to_swap": 2,
    }
    assert qtip_training_errors(family, valid) == []
    for dtype in ("int8", "fp8_e4m3", "float8_e4m3fn"):
        assert "block_swap_transfer_dtype=bf16" in qtip_training_errors(
            family, {**valid, "block_swap_transfer_dtype": dtype},
        )


def test_qtip_swap_training_contract_rejects_negative_count():
    assert "blocks_to_swap>=0" in qtip_training_errors("krea2_raw", {"blocks_to_swap": -1})


@pytest.fixture(scope="module")
def _family_qtip_checkpoints(tmp_path_factory):
    from unittest import mock
    from safetensors.torch import save_file
    from scripts.quantization.convert_qtip_1mad import convert as convert_qtip
    from tests.test_qtip_1mad_m22_checkpoint import _make_tiny_model
    from tests.test_qtip_1mad_multi_family import _build_small_official_model, _write_sharded_diffusers_dir

    root = tmp_path_factory.mktemp("qtip_family_ckpts")
    out = {}
    for family in ("krea2_raw", "z_image", "qwen_image_2_1", "moss_image"):
        if family == "krea2_raw":
            src_model = _make_tiny_model(seed=17)
            src_path = root / f"{family}_src.safetensors"
            save_file(src_model.state_dict(), str(src_path))
        elif family == "moss_image":
            src_model, cfg = _build_small_official_model(family)
            src_path = _write_sharded_diffusers_dir(root / f"{family}_diffusers", src_model, cfg)
        else:
            src_model, _ = _build_small_official_model(family)
            src_path = root / f"{family}_src.safetensors"
            save_file(src_model.state_dict(), str(src_path))
        qtip_out = root / f"{family}_qtip.safetensors"
        with mock.patch("scripts.quantization.convert_qtip_1mad._load_source_model", return_value=src_model):
            convert_qtip(
                family=family,
                source=src_path,
                output=qtip_out,
                bits=4,
                L=10,
                keep_bf16_ratio=0.15,
                progress_every=0,
            )
        out[family] = str(qtip_out)
    return out


@pytest.mark.parametrize("family", ["krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])
@pytest.mark.parametrize("policy", ["strict", "warn", "allow"])
def test_compat_matrix_allows_qtip_bf16_swap_and_blocks_other_transfer_dtypes(
    _family_qtip_checkpoints, family, policy,
):
    base = {
        "model_family": family,
        "pretrained_model_name_or_path": _family_qtip_checkpoints[family],
        "base_compute": "bf16",
        "mixed_precision": "bf16",
        "adaptive_precision": "off",
        "block_swap_transfer_dtype": "bf16",
        "selective_checkpoint": "off",
        "network_module": "networks.lora_anima",
        "gradient_checkpointing": True,
        "torch_compile": False,
        "blocks_to_swap": 1,
        "pipeline_parallel": False,
        "attn_mode": "torch",
    }
    ok_res = check_training_compat(base, unverified_policy=policy)
    assert ok_res.ok, f"{family}/{policy} unexpected errors: {ok_res.errors}"

    for bad_transfer in ("int8", "fp8_e4m3", "float8_e4m3fn"):
        bad_res = check_training_compat({**base, "block_swap_transfer_dtype": bad_transfer}, unverified_policy=policy)
        assert not bad_res.ok
        assert any(
            issue.code == "qtip_training_contract" and issue.key == "block_swap_transfer_dtype"
            for issue in bad_res.errors
        )

    for bad_patch in (
        {"torch_compile": True},
        {"pipeline_parallel": True},
        {"mixed_precision": "fp16"},
        {"network_args": ["down_init=weight_svd"]},
        {"network_args": ["use_ortho=true"]},
    ):
        bad_res = check_training_compat({**base, **bad_patch}, unverified_policy=policy)
        assert not bad_res.ok
        assert any(issue.code == "qtip_training_contract" for issue in bad_res.errors)

    if family == "qwen_image_2_1":
        for qwen_bad in (
            {"qwen_fused_projections": "all"},
            {"qwen_saved_projection_blocks": 2},
            {"qwen_segmented_training": True},
            {"qwen_nf4_compile_experiment": True},
        ):
            res = check_training_compat({**base, **qwen_bad}, unverified_policy=policy)
            assert not res.ok
            assert any(issue.code == "qtip_training_contract" for issue in res.errors)


def test_bootstrap_enables_qtip_block_swap_before_master_capture():
    model, network = _make_qtip_stack(64, heterogeneous=True)
    model._qtip_family = "krea2_raw"
    offloader = model._init_explicit_block_swap(_SWAP_COUNT, "cpu", transfer_dtype="bf16")
    args = SimpleNamespace(
        base_compute="bf16",
        blocks_to_swap=_SWAP_COUNT,
        auto_block_swap=False,
        gradient_checkpointing=False,
        full_fp16=False,
        full_bf16=False,
    )
    accelerator = SimpleNamespace(device=torch.device("cpu"), num_processes=1, unwrap_model=lambda m: m)
    trainer = SimpleNamespace(
        is_swapping_blocks=True, _use_unsloth_offload_checkpointing=False, cast_unet=lambda _: False,
    )
    trainer.prepare_unet_with_accelerator = partial(prepare_unet_with_accelerator, trainer)
    network.prepare_grad_etc = lambda *_: None

    def prepare(*components, device_placement=None):
        if device_placement is None:
            return components
        assert device_placement == [False]
        assert components == (model,)
        assert offloader._cpu_weight_masters is None
        assert all(not c._block_swap_placement_active for c in _carriers(model).values())
        return model

    accelerator.prepare = prepare
    try:
        converted = TrainingBootstrap.maybe_enable_qtip_block_swap(args, unet=model)
        assert converted == 6
        assert block_swap_payload_residency(model)["total_tensors"] == 3 * 6
        prepared = TrainingBootstrap().prepare_with_accelerator(
            trainer, args, accelerator, network, None, None, None, None,
            model, [], None, None, torch.bfloat16, torch.bfloat16, True, False, True,
        )
        assert prepared.unet is model
        assert all(c._block_swap_placement_active for c in _carriers(model).values())
        assert offloader._cpu_weight_masters is not None
        for block, masters in zip(model.blocks, offloader._cpu_weight_masters):
            assert set(_carriers(block)) <= set(masters)
    finally:
        offloader.thread_pool.shutdown(wait=True)


def _cpu_execution_slots(model, monkeypatch):
    restore = offloading._restore_cpu_master_tensor

    def restore_into_slot(*args, **kwargs):
        return restore(*args, **kwargs).clone()

    monkeypatch.setattr(offloading, "_restore_cpu_master_tensor", restore_into_slot)
    for block in model.blocks[:-_SWAP_COUNT]:
        for carrier in _carriers(block).values():
            carrier.weight.data = carrier.weight.data.clone()
        for module in block.modules():
            if type(module) is nn.Linear and not module.weight.requires_grad:
                module.weight.data = module.weight.data.clone()


@pytest.mark.parametrize("restore_mode", ["slab", "foreach"])
@pytest.mark.parametrize("heterogeneous", [False, True], ids=["uniform", "heterogeneous"])
@pytest.mark.parametrize("checkpointing", [False, True], ids=["eager", "recompute"])
def test_cpu_swap_lifecycle_heterogeneous_and_non_pinning(
    cpu_qtip_triton, monkeypatch, restore_mode, heterogeneous, checkpointing,
):
    width = 64
    model, network = _make_qtip_stack(width, heterogeneous=heterogeneous)
    reference, ref_network = _make_qtip_stack(width, heterogeneous=heterogeneous)
    enable_qtip_block_swap(model)
    enable_qtip_block_swap(reference)
    offloader = model._init_explicit_block_swap(
        _SWAP_COUNT, "cpu", transfer_dtype="bf16", restore_mode=restore_mode,
    )
    inputs = torch.randn(4, width, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(17))
    inputs.requires_grad_(True)
    ref_inputs = inputs.detach().clone().requires_grad_(True)

    def save_hook(tensor: torch.Tensor):
        assert tensor.dtype not in (torch.uint8, torch.int32), "Offloaded QTIP codes/scale_bits must not be pinned"
        if tensor.numel() > 0 and tensor.dtype == torch.float32 and tensor.ndim == 1:
            raise AssertionError("Offloaded QTIP FP32 scales must not be saved directly")
        return tensor

    try:
        model.prepare_block_swap_before_forward(free_cache=False)
        _cpu_execution_slots(model, monkeypatch)
        with torch.autograd.graph.saved_tensors_hooks(save_hook, lambda t: t):
            actual = model(inputs, checkpointing=checkpointing)
        actual.float().square().mean().backward()

        expected = reference(ref_inputs, checkpointing=checkpointing)
        expected.float().square().mean().backward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for grad, ref_grad in zip(_grads(inputs, network), _grads(ref_inputs, ref_network)):
            assert grad.isfinite().all() and grad.count_nonzero() > 0
            torch.testing.assert_close(grad, ref_grad, rtol=0, atol=0)
    finally:
        offloader.thread_pool.shutdown(wait=True)


def _cuda_run(inputs: torch.Tensor, *, swapped: bool, heterogeneous: bool, checkpointing: bool, restore_mode: str):
    gc.collect()
    device = inputs.device
    model, network = _make_qtip_stack(inputs.shape[-1], heterogeneous=heterogeneous)
    if swapped:
        enable_qtip_block_swap(model)
    offloader = (
        model._init_explicit_block_swap(_SWAP_COUNT, device, transfer_dtype="bf16", restore_mode=restore_mode)
        if swapped
        else None
    )
    initial_snapshots = {
        name: (mod.packed_codes.detach().cpu().clone(), mod.scale_bits.detach().cpu().clone())
        for name, mod in model.named_modules()
        if isinstance(mod, QtipTritonLinear)
    }
    try:
        network.to(device)
        if offloader is None:
            model.to(device)
        else:
            total_payload_bytes = block_swap_payload_residency(model)["total_bytes"]
            assert block_swap_payload_residency(model)["bytes_by_device"] == {"cpu": total_payload_bytes}
            model.prepare_block_swap_before_forward(free_cache=False)
            assert all(
                master.is_pinned()
                for masters in offloader._cpu_weight_masters
                for master in masters.values()
                if isinstance(master, torch.Tensor)
            )
            resident_bytes = sum(block_swap_payload_residency(b)["total_bytes"] for b in model.blocks[:-_SWAP_COUNT])
            swapped_bytes = sum(block_swap_payload_residency(b)["total_bytes"] for b in model.blocks[-_SWAP_COUNT:])
            assert block_swap_payload_residency(model)["bytes_by_device"] == {
                "cpu": swapped_bytes,
                str(device): resident_bytes,
            }

        def on_device(block):
            if swapped and block_swap_payload_residency(block)["total_tensors"] > 0:
                assert set(block_swap_payload_residency(block)["bytes_by_device"]) == {str(device)}

        def save_hook(tensor: torch.Tensor):
            if swapped and tensor.device.type == "cuda":
                assert tensor.dtype not in (torch.uint8, torch.int32), "CUDA QTIP payload must not be pinned"
                if tensor.numel() > 0 and tensor.dtype == torch.float32 and tensor.ndim == 1:
                    raise AssertionError("CUDA QTIP FP32 scales must not be saved directly")
            return tensor

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        for step in range(2):
            network.zero_grad(set_to_none=True)
            activations = inputs.clone().requires_grad_(True)
            with torch.autograd.graph.saved_tensors_hooks(save_hook, lambda t: t):
                output = model(activations, checkpointing=checkpointing, before_block=on_device)
            if swapped:
                for b in model.blocks[:_SWAP_COUNT]:
                    res = block_swap_payload_residency(b)
                    if res["total_tensors"] > 0:
                        assert res["bytes_by_device"] == {"cpu": res["total_bytes"]}, (
                            f"Retired block leaked CUDA payload residency: {res}"
                        )
                    for mod in b.modules():
                        if type(mod) is nn.Linear and not mod.weight.requires_grad:
                            assert mod.weight.device.type == "cpu", "Retired BF16 linear leaked CUDA weight"
            output.float().square().mean().backward()
            torch.cuda.synchronize(device)
            if swapped:
                for b in model.blocks[-_SWAP_COUNT:]:
                    res = block_swap_payload_residency(b)
                    if res["total_tensors"] > 0:
                        assert res["bytes_by_device"] == {"cpu": res["total_bytes"]}, (
                            f"Backward-retired block leaked CUDA payload residency: {res}"
                        )
                    for mod in b.modules():
                        if type(mod) is nn.Linear and not mod.weight.requires_grad:
                            assert mod.weight.device.type == "cpu", "Backward-retired BF16 linear leaked CUDA weight"
            if step == 0:
                del output, activations

        for name, mod in model.named_modules():
            if isinstance(mod, QtipTritonLinear):
                exp_codes, exp_bits = initial_snapshots[name]
                assert torch.equal(mod.packed_codes.detach().cpu(), exp_codes)
                assert torch.equal(mod.scale_bits.detach().cpu(), exp_bits)

        values = (output.detach().cpu(), *(grad.detach().cpu() for grad in _grads(activations, network)))
        return values, torch.cuda.max_memory_allocated(device)
    finally:
        if offloader is not None:
            offloader.thread_pool.shutdown(wait=True)


@requires_cuda
@pytest.mark.parametrize("restore_mode", ["slab", "foreach"])
@pytest.mark.parametrize("heterogeneous", [False, True], ids=["uniform", "heterogeneous"])
@pytest.mark.parametrize("checkpointing", [False, True], ids=["eager", "recompute"])
def test_cuda_qtip_swap_matches_resident_and_frees_retired_blocks(restore_mode, heterogeneous, checkpointing):
    inputs = torch.randn(16, 256, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(29)).cuda()
    resident_vals, _ = _cuda_run(
        inputs, swapped=False, heterogeneous=heterogeneous, checkpointing=checkpointing, restore_mode=restore_mode,
    )
    swapped_vals, _ = _cuda_run(
        inputs, swapped=True, heterogeneous=heterogeneous, checkpointing=checkpointing, restore_mode=restore_mode,
    )
    for actual, expected in zip(swapped_vals, resident_vals):
        assert actual.isfinite().all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
