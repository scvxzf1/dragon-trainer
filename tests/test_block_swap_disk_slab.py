"""Unit and CUDA parity tests for disk-backed block-swap slab prototype."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from library.runtime.block_swap_disk_slab import DiskSlabMasterRef, DiskSlabStore
from library.runtime.block_swap_masters import _parked_cpu_master_tensor, _restore_cpu_master_tensor
from library.runtime.offloading import ModelOffloader


class _ToyAdapterLinear(nn.Module):
    def __init__(self, dim: int, rank: int = 4) -> None:
        super().__init__()
        self.base = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.base.weight.requires_grad_(False)
        self.down = nn.Linear(dim, rank, bias=False, dtype=torch.bfloat16)
        self.up = nn.Linear(rank, dim, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.up(torch.relu(self.down(x)))


class _ToyBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = _ToyAdapterLinear(dim)
        self.fc2 = _ToyAdapterLinear(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.fc2(torch.relu(self.fc1(x)))


def _build_toy_blocks(num_blocks: int = 6, dim: int = 128, seed: int = 20261213) -> nn.ModuleList:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    blocks = nn.ModuleList([_ToyBlock(dim) for _ in range(num_blocks)])
    for block in blocks:
        for param in block.parameters():
            param.data.copy_(torch.randn(param.shape, generator=gen, dtype=torch.bfloat16) * 0.05)
    return blocks


def test_disk_slab_master_ref_placeholder_and_restore_guard() -> None:
    ref = DiskSlabMasterRef(block_idx=2, offset=16, numel_val=64 * 32, shape=(64, 32), dtype=torch.bfloat16)
    assert ref.numel() == 2048
    assert ref.stored_nbytes() == 4096
    parked = _parked_cpu_master_tensor(ref)
    assert parked.shape == (64, 32)
    assert parked.dtype == torch.bfloat16
    assert parked.device.type == "cpu"
    assert parked.untyped_storage().nbytes() == 2
    with pytest.raises(RuntimeError, match="DiskSlabStore"):
        _restore_cpu_master_tensor(ref, device=torch.device("cpu"), dtype=torch.bfloat16)


def test_disk_slab_store_roundtrip_prefetch_and_cleanup(tmp_path: Path) -> None:
    store = DiskSlabStore(tmp_path, ring_size=2, evict_page_cache=True, pin_memory=False)
    slabs = [torch.arange(i * 100, i * 100 + 256, dtype=torch.bfloat16) for i in range(5)]
    for idx, slab in enumerate(slabs):
        store.register_block(idx, slab)
    bin_path = store.file_path
    assert bin_path.exists()

    store.prefetch(0)
    t0, s0 = store.acquire(0)
    assert torch.equal(t0, slabs[0])
    store.prefetch(1)
    t1, s1 = store.acquire(1)
    assert torch.equal(t1, slabs[1])
    assert s0 != s1

    # Force ring wraparound to overwrite s0 with block 2, then miss on block 4.
    store.prefetch(2)
    t2, _ = store.acquire(2)
    assert torch.equal(t2, slabs[2])
    t4, _ = store.acquire(4)
    assert torch.equal(t4, slabs[4])

    stats = store.stats()
    assert stats["blocks_registered"] == 5
    assert stats["ring_size"] == 2
    assert stats["pinned_pool_bytes"] == 2 * slabs[0].numel() * 2
    assert stats["prefetch_hits"] + stats["prefetch_inflight_hits"] >= 3
    assert stats["prefetch_misses"] == 1
    assert stats["total_disk_read_bytes"] >= 4 * 512

    store.close()
    assert not bin_path.exists()


def test_disk_slab_offloader_fail_closed_validation(tmp_path: Path) -> None:
    blocks = _build_toy_blocks(num_blocks=4, dim=32)
    with pytest.raises(ValueError, match="ring_size"):
        DiskSlabStore(tmp_path, ring_size=1, pin_memory=False)
    with pytest.raises(ValueError, match="transfer_dtype=bf16"):
        ModelOffloader(blocks, blocks_to_swap=2, device=torch.device("cpu"), transfer_dtype="int8", disk_slab_dir=str(tmp_path))
    with pytest.raises(ValueError, match="restore_mode=slab"):
        ModelOffloader(blocks, blocks_to_swap=2, device=torch.device("cpu"), restore_mode="foreach", disk_slab_dir=str(tmp_path))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for disk slab offloader parity")
def test_disk_slab_cuda_training_bitwise_parity_and_bounded_pinned_pool(tmp_path: Path) -> None:
    device = torch.device("cuda:0")
    dim = 128
    num_blocks = 6
    blocks_to_swap = 4

    def run_two_steps(*, disk_dir: Path | None) -> tuple[list[torch.Tensor], dict[str, torch.Tensor], dict | None]:
        blocks = _build_toy_blocks(num_blocks=num_blocks, dim=dim, seed=42)
        offloader = ModelOffloader(
            blocks,
            blocks_to_swap=blocks_to_swap,
            device=device,
            supports_backward=True,
            disk_slab_dir=str(disk_dir) if disk_dir is not None else None,
            disk_ring_size=2 if disk_dir is not None else None,
            disk_evict_page_cache=True if disk_dir is not None else None,
        )
        trainable = [p for p in blocks.parameters() if p.requires_grad]
        opt = torch.optim.SGD(trainable, lr=1e-2)
        outs: list[torch.Tensor] = []
        last_grads: dict[str, torch.Tensor] = {}

        for step in range(2):
            offloader.prepare_block_devices_before_forward(blocks)
            gen = torch.Generator(device="cpu").manual_seed(100 + step)
            x = torch.randn((2, 8, dim), generator=gen, dtype=torch.bfloat16).to(device)
            h = x
            for idx, block in enumerate(blocks):
                offloader.wait_for_block(idx)
                h = checkpoint(block, h, use_reentrant=False)
                offloader.submit_move_blocks(blocks, idx)
            loss = h.float().square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            last_grads = {
                name: p.grad.detach().cpu().clone()
                for name, p in blocks.named_parameters()
                if p.requires_grad and p.grad is not None
            }
            opt.step()
            outs.append(h.detach().cpu().clone())

        stats = offloader._disk_slab_store.stats() if offloader._disk_slab_store is not None else None
        if offloader._disk_slab_store is not None:
            for block_idx in range(num_blocks):
                assert isinstance(offloader._cpu_weight_masters[block_idx]["fc1.base"], DiskSlabMasterRef)
        offloader.restore_blocks_to_device(blocks, device)
        ref_blocks = _build_toy_blocks(num_blocks=num_blocks, dim=dim, seed=42)
        for idx in range(num_blocks):
            assert torch.equal(blocks[idx].fc1.base.weight.detach().cpu(), ref_blocks[idx].fc1.base.weight)
        if offloader._disk_slab_store is not None:
            offloader._disk_slab_store.close()
        return outs, last_grads, stats

    ram_outs, ram_grads, ram_stats = run_two_steps(disk_dir=None)
    assert ram_stats is None
    disk_outs, disk_grads, disk_stats = run_two_steps(disk_dir=tmp_path)
    assert disk_stats is not None

    for o_ram, o_disk in zip(ram_outs, disk_outs):
        assert torch.equal(o_ram, o_disk)
    assert set(ram_grads.keys()) == set(disk_grads.keys())
    for name in ram_grads:
        assert torch.equal(ram_grads[name], disk_grads[name])

    assert disk_stats["blocks_registered"] == num_blocks
    assert disk_stats["pinned_pool_bytes"] < disk_stats["disk_file_bytes"]
    assert disk_stats["prefetch_hits"] + disk_stats["prefetch_inflight_hits"] > 0
    assert list(tmp_path.glob("block_swap_slabs_*.bin")) == []


def test_block_swap_disk_config_normalization_and_env_precedence(monkeypatch, tmp_path) -> None:
    from library.runtime import block_swap_config as cfg

    env_dir = str(tmp_path / "env_slabs")
    cli_dir = str(tmp_path / "cli_slabs")
    monkeypatch.setenv("ANIMA_BLOCK_SWAP_DISK_SLAB_DIR", env_dir)
    monkeypatch.setenv("ANIMA_BLOCK_SWAP_DISK_RING_SIZE", "4")
    monkeypatch.setenv("ANIMA_BLOCK_SWAP_DISK_EVICT_CACHE", "1")

    assert cfg.resolve_block_swap_disk_slab_dir(None) == env_dir
    assert cfg.resolve_block_swap_disk_slab_dir("") == env_dir
    assert cfg.resolve_block_swap_disk_slab_dir("off") is None
    assert cfg.resolve_block_swap_disk_slab_dir("FALSE") is None
    assert cfg.resolve_block_swap_disk_slab_dir(cli_dir) == cli_dir

    with pytest.raises(ValueError, match=r"\.\."):
        cfg.normalize_block_swap_disk_slab_dir("/tmp/../evil")

    assert cfg.resolve_block_swap_disk_ring_size(None) == 4
    assert cfg.resolve_block_swap_disk_ring_size("") == 4
    assert cfg.resolve_block_swap_disk_ring_size(3) == 3
    for bad_ring in (1, 0, -2, True, False, "two"):
        with pytest.raises(ValueError, match="integer >= 2"):
            cfg.normalize_block_swap_disk_ring_size(bad_ring)

    assert cfg.resolve_block_swap_disk_evict_page_cache(None) is True
    assert cfg.resolve_block_swap_disk_evict_page_cache("") is True
    assert cfg.resolve_block_swap_disk_evict_page_cache(False) is False
    assert cfg.resolve_block_swap_disk_evict_page_cache("off") is False
    with pytest.raises(ValueError, match="boolean"):
        cfg.normalize_block_swap_disk_evict_page_cache("maybe")


def test_block_swap_controller_forwards_disk_slab_kwargs() -> None:
    from types import SimpleNamespace

    from library.runtime.block_swap_controller import BlockSwapConfig, BlockSwapController

    args = SimpleNamespace(
        block_swap_profile_jsonl="off",
        block_swap_transfer_dtype="bf16",
        block_swap_restore_mode="slab",
        block_swap_int8_restore_mode=None,
        block_swap_int8_scope=None,
        block_swap_int8_staging_ring=None,
        block_swap_int8_dual_stream=None,
        block_swap_int8_restore_chunk_rows=None,
        block_swap_disk_slab_dir="/mnt/nvme/slabs",
        block_swap_disk_ring_size=3,
        block_swap_disk_evict_page_cache=True,
    )
    swap_cfg = BlockSwapConfig.from_args(args, profile_jsonl=None)
    kwargs = swap_cfg.to_offloader_kwargs()
    assert kwargs["disk_slab_dir"] == "/mnt/nvme/slabs"
    assert kwargs["disk_ring_size"] == 3
    assert kwargs["disk_evict_page_cache"] is True

    captured: dict[str, object] = {}

    class _FakeOffloader:
        def __init__(self, blocks, blocks_to_swap, device, **kw):
            captured["len_blocks"] = len(blocks)
            captured["blocks_to_swap"] = blocks_to_swap
            captured["kw"] = kw
            self.futures = {}
            self.device = device
            self.cuda_available = False

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(4)])

        def enable_gradient_checkpointing(self):
            pass

    BlockSwapController(_FakeModel(), 2, torch.device("cpu"), offloader_cls=_FakeOffloader, **kwargs)
    assert captured["blocks_to_swap"] == 2
    assert captured["kw"]["disk_slab_dir"] == "/mnt/nvme/slabs"
    assert captured["kw"]["disk_ring_size"] == 3
    assert captured["kw"]["disk_evict_page_cache"] is True


def test_compat_matrix_disk_slab_rules() -> None:
    from library.training.compat_matrix import check_training_compat

    def _codes(items):
        return {item.code for item in items}

    ok_res = check_training_compat(
        {
            "model_family": "anima",
            "blocks_to_swap": 8,
            "block_swap_restore_mode": "slab",
            "block_swap_transfer_dtype": "bf16",
            "block_swap_disk_slab_dir": "/mnt/nvme/slabs",
            "block_swap_disk_ring_size": 2,
            "block_swap_disk_evict_page_cache": True,
        },
        world_size=1,
        cuda_available=False,
    )
    assert not ok_res.errors
    assert "block_swap_disk_slab_experimental" in _codes(ok_res.warnings)

    ignored_res = check_training_compat(
        {"model_family": "anima", "blocks_to_swap": 0, "block_swap_disk_slab_dir": "/mnt/nvme/slabs"},
        world_size=1,
        cuda_available=False,
    )
    assert not ignored_res.errors
    assert "block_swap_disk_slab_ignored" in _codes(ignored_res.warnings)

    foreach_res = check_training_compat(
        {
            "model_family": "anima",
            "blocks_to_swap": 8,
            "block_swap_restore_mode": "foreach",
            "block_swap_disk_slab_dir": "/mnt/nvme/slabs",
        },
        world_size=1,
        cuda_available=False,
    )
    assert "block_swap_disk_slab_restore_mode" in _codes(foreach_res.errors)

    island_res = check_training_compat(
        {
            "model_family": "anima",
            "blocks_to_swap": 8,
            "adaptive_precision": "fp16_fp32",
            "block_swap_restore_mode": "foreach",
            "block_swap_disk_slab_dir": "/mnt/nvme/slabs",
        },
        world_size=1,
        cuda_available=False,
    )
    assert "block_swap_disk_slab_restore_mode" in _codes(island_res.errors)

    int8_res = check_training_compat(
        {
            "model_family": "anima",
            "blocks_to_swap": 8,
            "block_swap_restore_mode": "slab",
            "block_swap_transfer_dtype": "int8",
            "block_swap_disk_slab_dir": "/mnt/nvme/slabs",
        },
        world_size=1,
        cuda_available=False,
    )
    assert "block_swap_disk_slab_transfer_dtype" in _codes(int8_res.errors)

    jetfire_res = check_training_compat(
        {
            "model_family": "anima",
            "base_compute": "w8a8_jetfire",
            "torch_compile": False,
            "blocks_to_swap": 8,
            "block_swap_restore_mode": "slab",
            "block_swap_transfer_dtype": "bf16",
            "block_swap_disk_slab_dir": "/mnt/nvme/slabs",
        },
        world_size=1,
        cuda_available=False,
    )
    assert not jetfire_res.errors
    assert "block_swap_disk_slab_non_bf16_base" in _codes(jetfire_res.warnings)

    bad_inputs = check_training_compat(
        {
            "model_family": "anima",
            "blocks_to_swap": 8,
            "block_swap_disk_slab_dir": "/mnt/nvme/../bad",
            "block_swap_disk_ring_size": 1,
            "block_swap_disk_evict_page_cache": "maybe",
        },
        world_size=1,
        cuda_available=False,
    )
    assert {
        "invalid_block_swap_disk_slab_dir",
        "invalid_block_swap_disk_ring_size",
        "invalid_block_swap_disk_evict_page_cache",
    } <= _codes(bad_inputs.errors)
