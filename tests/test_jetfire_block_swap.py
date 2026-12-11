"""Jetfire payloads participate in the existing block-swap lifecycle."""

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

from library.quantization import jetfire_triton
from library.quantization.jetfire_block_int8 import block_int8_matmul, quantize_block_int8_2d
from library.quantization.jetfire_triton import JetfireTritonLinear
from library.quantization.jetfire_wiring import apply_jetfire_to_training_model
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
    reason="Requires CUDA for Triton and actual CPU-pinned transfers",
)
_SWAP_COUNT = 3
_BLOCK_COUNT = 6
_MODES = ("bidirectional_int8", "forward_int8_backward_bf16")


class _Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.proj = nn.Linear(width, width, dtype=torch.bfloat16)
        self.out = nn.Linear(width, width, dtype=torch.bfloat16)

    def forward(self, hidden):
        return hidden + 0.5 * self.out(F.silu(self.proj(hidden)))


class _Stack(ExplicitBlockSwapMixin, nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.blocks = nn.ModuleList(_Block(width) for _ in range(_BLOCK_COUNT))
        self.blocks_to_swap = 0

    def forward(self, hidden, *, checkpointing: bool, before_block=None):
        for index, block in enumerate(self.blocks):
            if self.blocks_to_swap:
                self.offloader.wait_for_block(index)
            if before_block is not None:
                before_block(block)
            hidden = checkpoint(block, hidden, use_reentrant=False) if checkpointing else block(hidden)
            if self.blocks_to_swap:
                self.offloader.submit_move_blocks(self.blocks, index)
        return hidden


def _make_stack(width: int):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(37)
        model = _Stack(width).requires_grad_(False)
        network = nn.Module()
        network.unet_loras = nn.ModuleList(
            LoRAModule(f"proj_{index}", block.proj, lora_dim=4, alpha=4)
            for index, block in enumerate(model.blocks[:-1])
        )
        for lora in network.unet_loras:
            lora.apply_to()
            with torch.no_grad():
                lora.lora_up.weight.fill_(1 / 128)
    return model, network


def _carriers(module):
    return {name: child for name, child in module.named_modules() if isinstance(child, BlockSwapManagedTensor)}


def _grads(inputs, network):
    return (inputs.grad, *(parameter.grad for parameter in network.parameters()))


@pytest.fixture
def cpu_kernels(monkeypatch):
    def quantize(tensor, *, scale_format, check_finite=False):
        assert tensor.device.type == "cpu"
        return jetfire_triton.pack_reference_to_triton(quantize_block_int8_2d(tensor, scale_format=scale_format))

    def matmul(left, right, *, bias=None, dtype=torch.float32, **transpose):
        result = block_int8_matmul(
            jetfire_triton.unpack_triton_to_reference(left),
            jetfire_triton.unpack_triton_to_reference(right),
            **transpose,
        )
        return (result if bias is None else result + bias.float()).to(dtype)

    monkeypatch.setattr(jetfire_triton, "triton_quantize_block_int8_2d", quantize)
    monkeypatch.setattr(jetfire_triton, "triton_block_int8_matmul", matmul)


def test_placement_owns_payload_without_materializing_empty_weight():
    model, network = _make_stack(64)
    model.blocks_to_swap = _SWAP_COUNT
    apply_jetfire_to_training_model(model, network, scale_format="fp32")
    block, tail = model.blocks[0], model.blocks[-1]
    plain = block.out
    assert isinstance(block.proj, nn.Linear) and isinstance(plain, JetfireTritonLinear)
    assert plain.compute_dtype == torch.bfloat16 and not list(plain.parameters())
    assert plain.codes.dtype == torch.int8 and plain.scales.dtype == torch.float32
    assert plain.bias.dtype == torch.bfloat16 and plain.weight_bf16_for_backward is None
    scales = plain.scale_bits.clone()
    initial = block_swap_payload_residency(block)
    assert initial["total_tensors"] == 6 and not plain.state_dict()

    set_block_swap_payload_placement(block, active=True)
    block.to(dtype=torch.float16)
    assert block_swap_payload_residency(block) == initial
    assert plain.bias.dtype == torch.bfloat16
    set_block_swap_payload_placement(block, active=False)
    block.to(dtype=torch.float16)
    assert plain.bias.dtype == torch.float16
    torch.testing.assert_close(plain.scale_bits, scales, rtol=0, atol=0)

    block.to("meta")
    assert block_swap_payload_residency(block)["bytes_by_device"] == {"meta": initial["total_bytes"]}
    assert block_swap_payload_residency(tail)["bytes_by_device"] == {"cpu": initial["total_bytes"]}
    assert block.proj.weight.is_meta and block.proj.weight.untyped_storage().size() == 0


@pytest.mark.parametrize("train_unet", [True, False])
def test_bootstrap_packs_before_first_master_capture(train_unet):
    model, network = _make_stack(64)
    offloader = model._init_explicit_block_swap(_SWAP_COUNT, "cpu", transfer_dtype="bf16")
    args = SimpleNamespace(
        base_compute="jetfire", blocks_to_swap=_SWAP_COUNT, gradient_checkpointing=False,
        full_fp16=False, full_bf16=False,
    )
    accelerator = SimpleNamespace(device=torch.device("cpu"), num_processes=1, unwrap_model=lambda model: model)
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
        assert all(not carrier._block_swap_placement_active for carrier in _carriers(model).values())
        return model

    accelerator.prepare = prepare
    try:
        assert TrainingBootstrap.maybe_apply_jetfire_base(args, network, unet=model, accelerator=accelerator)
        assert isinstance(model.blocks[-1].out, JetfireTritonLinear)
        assert block_swap_payload_residency(model)["tensors_by_device"] == {"cpu": 6 * _BLOCK_COUNT}
        prepared = TrainingBootstrap().prepare_with_accelerator(
            trainer, args, accelerator, network, None, None, None, None,
            model, [], None, None, torch.bfloat16, torch.bfloat16, train_unet, False, True,
        )
        assert prepared.unet is model
        assert all(carrier._block_swap_placement_active for carrier in _carriers(model).values())
        assert offloader._cpu_weight_masters is not None
        for block, masters in zip(model.blocks, offloader._cpu_weight_masters):
            assert set(masters) == set(_carriers(block))
        assert model.blocks[0].proj.weight.untyped_storage().size() == 0
        with pytest.raises(RuntimeError, match="before block swap prepares"):
            apply_jetfire_to_training_model(model, network)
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


def _cpu_slot_bytes(model):
    return [
        sum(
            carrier.weight.nbytes
            for name, carrier in _carriers(block).items()
            if carrier.weight.data_ptr() != masters[name].data_ptr()
        )
        for block, masters in zip(model.blocks, model.offloader._cpu_weight_masters)
    ]


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("checkpointing", [False, True], ids=["eager", "recompute"])
def test_cpu_swap_forward_and_backward_use_current_payloads(cpu_kernels, monkeypatch, mode, checkpointing):
    width = 64
    model, network = _make_stack(width)
    reference, reference_network = _make_stack(width)
    offloader = model._init_explicit_block_swap(_SWAP_COUNT, "cpu", transfer_dtype="bf16")
    inputs = torch.randn(8, width, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(17))
    inputs.requires_grad_(True)
    reference_input = inputs.detach().clone().requires_grad_(True)

    def save(tensor):
        assert tensor.dtype not in (torch.int8, torch.uint8), "Managed payload must not pin a retired slot"
        assert tensor.shape != (width // 32, width // 32) or tensor.dtype != torch.float32
        return tensor

    try:
        for stack, adapters in ((model, network), (reference, reference_network)):
            apply_jetfire_to_training_model(stack, adapters, scale_format="fp32", mode=mode)
        model.prepare_block_swap_before_forward(free_cache=False)
        _cpu_execution_slots(model, monkeypatch)
        block_bytes = block_swap_payload_residency(model.blocks[0])["total_bytes"]
        assert offloader._estimate_swap_bytes(2, 5) == block_bytes
        assert 0.50 < block_bytes / (2 * (2 * width**2 + 2 * width)) < 0.51
        canonical = [block_bytes] * _SWAP_COUNT + [0] * _SWAP_COUNT
        assert _cpu_slot_bytes(model) == canonical
        with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
            actual = model(inputs, checkpointing=checkpointing)
        assert _cpu_slot_bytes(model) == canonical[::-1]
        actual.float().square().mean().backward()
        assert _cpu_slot_bytes(model) == canonical

        expected = reference(reference_input, checkpointing=checkpointing)
        expected.float().square().mean().backward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for grad, reference_grad in zip(_grads(inputs, network), _grads(reference_input, reference_network)):
            assert grad.isfinite().all() and grad.count_nonzero() > 0
            torch.testing.assert_close(grad, reference_grad, rtol=0, atol=0)
        assert model.blocks[0].proj.weight.untyped_storage().size() == 0
    finally:
        offloader.thread_pool.shutdown(wait=True)


@pytest.mark.parametrize("policy", ["strict", "warn", "allow"])
@pytest.mark.parametrize("transfer, error", [
    ("bf16", None), ("int8", "jetfire_block_swap_int8_mutex"),
    ("fp8_e4m3", "jetfire_block_swap_fp8_mutex"), ("float8_e4m3fn", "jetfire_block_swap_fp8_mutex"),
])
def test_block_swap_transfer_preserves_packed_bits_contract(policy, transfer, error):
    result = check_training_compat(
        dict(base_compute="w8a8_jetfire", blocks_to_swap=2, block_swap_transfer_dtype=transfer),
        unverified_policy=policy,
    )
    assert not result.warnings and not result.relaxed
    assert [issue.code for issue in result.errors] == ([error] if error else [])


def _cuda_arm(inputs, *, swapped, quantized, checkpointing):
    gc.collect()
    device = inputs.device
    model, network = _make_stack(inputs.shape[-1])
    offloader = (
        model._init_explicit_block_swap(_SWAP_COUNT, device, transfer_dtype="bf16", restore_mode="foreach")
        if swapped else None
    )
    try:
        if quantized:
            apply_jetfire_to_training_model(model, network, scale_format="fp32", pack_device=device)
        payload_bytes = block_swap_payload_residency(model)["total_bytes"]
        network.to(device)
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        if offloader is None:
            model.to(device)
        else:
            assert block_swap_payload_residency(model)["bytes_by_device"] == {"cpu": payload_bytes}
            model.prepare_block_swap_before_forward(free_cache=False)
            assert all(
                master.is_pinned() for masters in offloader._cpu_weight_masters for master in masters.values()
            )
            assert block_swap_payload_residency(model)["bytes_by_device"] == {
                "cpu": payload_bytes // 2, str(device): payload_bytes // 2,
            }
        torch.cuda.synchronize(device)
        allocated = torch.cuda.memory_allocated(device) - baseline

        def on_device(block):
            if swapped:
                assert set(block_swap_payload_residency(block)["bytes_by_device"]) == {str(device)}

        for step in range(2):
            network.zero_grad(set_to_none=True)
            activations = inputs.clone().requires_grad_(True)
            if step == 1:
                torch.cuda.reset_peak_memory_stats(device)
            output = model(activations, checkpointing=checkpointing, before_block=on_device)
            if swapped:
                assert block_swap_payload_residency(model.blocks[0])["bytes_by_device"] == {
                    "cpu": payload_bytes // _BLOCK_COUNT,
                }
            output.float().square().mean().backward()
            torch.cuda.synchronize(device)
            if swapped:
                assert block_swap_payload_residency(model.blocks[-1])["bytes_by_device"] == {
                    "cpu": payload_bytes // _BLOCK_COUNT,
                }
                assert model.blocks[0].proj.weight.untyped_storage().size() == 0
            if step == 0:
                del output, activations
        peak = torch.cuda.max_memory_allocated(device) - baseline
        values = (output.detach().cpu(), *(grad.detach().cpu() for grad in _grads(activations, network)))
        return values, allocated, peak, payload_bytes
    finally:
        if offloader is not None:
            offloader.thread_pool.shutdown(wait=True)


@requires_cuda
@pytest.mark.parametrize("checkpointing", [False, True], ids=["eager", "recompute"])
def test_cuda_swap_matches_resident_jetfire_and_saves_execution_memory(checkpointing):
    inputs = torch.randn(32, 1024, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(17)).cuda()
    resident, resident_bytes, resident_peak, _ = _cuda_arm(
        inputs, swapped=False, quantized=True, checkpointing=checkpointing,
    )
    bf16, _, _, _ = _cuda_arm(inputs, swapped=False, quantized=False, checkpointing=checkpointing)
    swapped, swapped_bytes, swapped_peak, payload_bytes = _cuda_arm(
        inputs, swapped=True, quantized=True, checkpointing=checkpointing,
    )
    for value, reference, dense in zip(swapped, resident, bf16):
        assert value.isfinite().all() and value.count_nonzero() > 0
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
        assert (value.float() - dense.float()).norm() / dense.float().norm() < 0.08
    saved = payload_bytes // 2
    assert resident_bytes - swapped_bytes >= saved * 0.9
    assert resident_peak - swapped_peak >= saved * 0.5
