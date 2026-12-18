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
    store.mark_h2d_done(s0, None)
    store.mark_h2d_done(s1, None)

    # Force ring wraparound to overwrite s0 with block 2, then miss on block 4.
    store.prefetch(2)
    t2 = store.read_block_copy(2)
    assert torch.equal(t2, slabs[2])
    t4 = store.read_block_copy(4)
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


def test_disk_slab_prefetch_wrap_and_lease(tmp_path: Path) -> None:
    store = DiskSlabStore(tmp_path, ring_size=2, pin_memory=False)
    try:
        for index in range(4):
            store.register_block(index, torch.tensor([index]))
        for index in range(3):
            store.prefetch(index)
            store._inflight[index].result(timeout=5)
        held, slot = store.acquire(0)
        assert held.item() == 0
        for index in (1, 2, 3):
            store.prefetch(index)
            assert store.read_block_copy(index).item() == index
            assert held.item() == 0
        store.mark_h2d_done(slot, None)
    finally:
        store.close()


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
            if step == 0:
                del loss, h
                assert offloader.park_blocks_on_cpu(blocks)
                assert offloader.restore_parked_blocks(blocks)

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


def test_disk_slab_env_rejects_dynamic_swap(monkeypatch) -> None:
    from library.training.compat_matrix import check_training_compat

    monkeypatch.setenv("ANIMA_BLOCK_SWAP_DISK_SLAB_DIR", "source")
    result = check_training_compat(
        {"model_family": "anima", "auto_block_swap": True, "auto_block_swap_mode": "dynamic"},
        world_size=1, cuda_available=False,
    )
    assert "block_swap_disk_slab_dynamic" in {issue.code for issue in result.errors}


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


def test_block_swap_disk_source_keyword_and_validation(monkeypatch, tmp_path: Path) -> None:
    from library.runtime import block_swap_config as cfg

    monkeypatch.setenv("ANIMA_BLOCK_SWAP_DISK_SLAB_DIR", str(tmp_path))
    assert cfg.normalize_block_swap_disk_slab_dir("SOURCE") == "source"
    assert cfg.resolve_block_swap_disk_slab_dir("Source") == "source"
    with pytest.raises(ValueError, match="source_path"):
        DiskSlabStore("source", ring_size=2, pin_memory=False)


def test_disk_slab_source_direct_pread_coalescing_sharded_and_spot_check(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    blocks = _build_toy_blocks(num_blocks=4, dim=64, seed=77)

    # Single .safetensors with contiguous block tensors -> coalesced into 1 run per block.
    single_sd = {}
    for i, block in enumerate(blocks):
        single_sd[f"blocks.{i}.fc2.base.weight"] = block.fc2.base.weight.clone()
        single_sd[f"blocks.{i}.fc1.base.weight"] = block.fc1.base.weight.clone()
    single_file = tmp_path / "single.safetensors"
    save_file(single_sd, str(single_file))

    from library.runtime.block_swap_disk_source import SafetensorsSlabSource

    src = SafetensorsSlabSource(single_file)
    try:
        plan = src.resolve_block_plan(
            0,
            {"fc1.base": blocks[0].fc1.base.weight, "fc2.base": blocks[0].fc2.base.weight},
            container_attr="blocks",
        )
        assert plan is not None
        _slab_plan, runs, total_nbytes, _total_numel, slab_dtype = plan
        assert slab_dtype == torch.bfloat16
        assert len(runs) == 1
        assert total_nbytes == blocks[0].fc1.base.weight.numel() * 2 + blocks[0].fc2.base.weight.numel() * 2
    finally:
        src.close()

    # Sharded directory with net. prefix + spot-check mismatch on block 2.
    shard_dir = tmp_path / "sharded" / "transformer"
    shard_dir.mkdir(parents=True)
    shard0 = {
        f"net.blocks.{i}.{k}.base.weight": getattr(blocks[i], k).base.weight.clone()
        for i in range(2)
        for k in ("fc1", "fc2")
    }
    shard1 = {
        f"net.blocks.{i}.{k}.base.weight": getattr(blocks[i], k).base.weight.clone()
        for i in range(2, 4)
        for k in ("fc1", "fc2")
    }
    save_file(shard0, str(shard_dir / "part-0001.safetensors"))
    save_file(shard1, str(shard_dir / "part-0002.safetensors"))
    import json

    weight_map = {k: "part-0001.safetensors" for k in shard0} | {k: "part-0002.safetensors" for k in shard1}
    (shard_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )

    blocks_mutated = _build_toy_blocks(num_blocks=4, dim=64, seed=77)
    blocks_mutated[2].fc1.base.weight.data[16, 0] += 1.0

    # Source-only mode: blocks 0,1,3 zero-write direct-pread; mutated block 2 stays in RAM (no temp file).
    off_src = ModelOffloader(
        blocks_mutated,
        blocks_to_swap=2,
        device=torch.device("cpu"),
        disk_slab_dir="source",
        disk_source_path=str(tmp_path / "sharded"),
    )
    off_src._ensure_cpu_weight_masters(blocks_mutated)
    stats_src = off_src._disk_slab_store.stats()
    assert stats_src["source_only"] is True
    assert stats_src["zero_write_blocks"] == 3
    assert stats_src["temp_file_blocks"] == 0
    assert stats_src["disk_file_bytes"] == 0
    assert off_src._disk_slab_store.file_path is None
    off_src._disk_slab_store.close()

    # Directory fallback mode: blocks 0,1,3 zero-write direct-pread; mutated block 2 writes lazy temp file.
    fallback_dir = tmp_path / "fallback_slabs"
    blocks_mutated2 = _build_toy_blocks(num_blocks=4, dim=64, seed=77)
    blocks_mutated2[2].fc1.base.weight.data[0, 0] += 1.0
    off_dir = ModelOffloader(
        blocks_mutated2,
        blocks_to_swap=2,
        device=torch.device("cpu"),
        disk_slab_dir=str(fallback_dir),
        disk_source_path=str(tmp_path / "sharded"),
    )
    off_dir._ensure_cpu_weight_masters(blocks_mutated2)
    stats_dir = off_dir._disk_slab_store.stats()
    assert stats_dir["source_only"] is False
    assert stats_dir["zero_write_blocks"] == 3
    assert stats_dir["temp_file_blocks"] == 1
    assert stats_dir["disk_file_bytes"] > 0
    temp_bin = off_dir._disk_slab_store.file_path
    assert temp_bin is not None and temp_bin.exists()
    off_dir._disk_slab_store.close()
    assert not temp_bin.exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for source direct-pread parity")
def test_disk_slab_source_direct_pread_cuda_bitwise_parity(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    device = torch.device("cuda:0")
    dim = 128
    num_blocks = 6
    blocks_to_swap = 4

    seed_blocks = _build_toy_blocks(num_blocks=num_blocks, dim=dim, seed=42)
    # Intentionally save fc2.base before fc1.base (safetensors sorts keys or preserves dict order -> disk order differs from named_modules order).
    sd = {}
    for i in range(num_blocks):
        sd[f"blocks.{i}.fc2.base.weight"] = seed_blocks[i].fc2.base.weight.clone()
        sd[f"blocks.{i}.fc1.base.weight"] = seed_blocks[i].fc1.base.weight.clone()
        sd[f"blocks.{i}.z_extra"] = torch.tensor([0.0], dtype=torch.bfloat16)
    src_file = tmp_path / "model.safetensors"
    save_file(sd, str(src_file))

    def run_two_steps(use_source: bool):
        blocks = _build_toy_blocks(num_blocks=num_blocks, dim=dim, seed=42)
        offloader = ModelOffloader(
            blocks,
            blocks_to_swap=blocks_to_swap,
            device=device,
            supports_backward=True,
            disk_slab_dir="source" if use_source else None,
            disk_ring_size=2 if use_source else None,
            disk_evict_page_cache=True if use_source else None,
            disk_source_path=str(src_file) if use_source else None,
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
        offloader.restore_blocks_to_device(blocks, device)
        if offloader._disk_slab_store is not None:
            offloader._disk_slab_store.close()
        return outs, last_grads, stats

    ram_outs, ram_grads, _ = run_two_steps(False)
    src_outs, src_grads, src_stats = run_two_steps(True)
    assert src_stats is not None
    assert src_stats["source_only"] is True
    assert src_stats["zero_write_blocks"] == num_blocks
    assert src_stats["temp_file_blocks"] == 0
    assert src_stats["disk_file_bytes"] == 0
    assert src_stats["total_disk_read_bytes"] > 0
    assert src_stats["prefetch_hits"] + src_stats["prefetch_inflight_hits"] > 0

    for o_ram, o_src in zip(ram_outs, src_outs):
        assert torch.equal(o_ram, o_src)
    for name in ram_grads:
        assert torch.equal(ram_grads[name], src_grads[name])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for reversed disk order parity")
def test_disk_slab_source_reversed_disk_offset_order_cuda_parity(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    class _ReversedOrderBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            # named_modules() visits z_first before a_second; safetensors sorts keys alphabetically (a_second < z_first).
            self.z_first = _ToyAdapterLinear(dim)
            self.a_second = _ToyAdapterLinear(dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.1 * self.a_second(torch.relu(self.z_first(x)))

    def _build_rev(num_blocks: int = 4, dim: int = 64, seed: int = 99) -> nn.ModuleList:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        blocks = nn.ModuleList([_ReversedOrderBlock(dim) for _ in range(num_blocks)])
        for block in blocks:
            for param in block.parameters():
                param.data.copy_(torch.randn(param.shape, generator=gen, dtype=torch.bfloat16) * 0.05)
        return blocks

    device = torch.device("cuda:0")
    dim = 64
    num_blocks = 4
    seed_blocks = _build_rev(num_blocks=num_blocks, dim=dim, seed=99)
    sd = {}
    for i in range(num_blocks):
        sd[f"blocks.{i}.a_second.base.weight"] = seed_blocks[i].a_second.base.weight.clone()
        sd[f"blocks.{i}.z_first.base.weight"] = seed_blocks[i].z_first.base.weight.clone()
    src_file = tmp_path / "reversed.safetensors"
    save_file(sd, str(src_file))

    def run_one_step(use_source: bool):
        blocks = _build_rev(num_blocks=num_blocks, dim=dim, seed=99)
        offloader = ModelOffloader(
            blocks,
            blocks_to_swap=2,
            device=device,
            supports_backward=True,
            disk_slab_dir="source" if use_source else None,
            disk_ring_size=2 if use_source else None,
            disk_source_path=str(src_file) if use_source else None,
        )
        offloader.prepare_block_devices_before_forward(blocks)
        x = torch.randn((2, 4, dim), generator=torch.Generator(device="cpu").manual_seed(7), dtype=torch.bfloat16).to(device)
        h = x
        for idx, block in enumerate(blocks):
            offloader.wait_for_block(idx)
            h = checkpoint(block, h, use_reentrant=False)
            offloader.submit_move_blocks(blocks, idx)
        h.float().square().mean().backward()
        grads = {
            name: p.grad.detach().cpu().clone()
            for name, p in blocks.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        stats = offloader._disk_slab_store.stats() if offloader._disk_slab_store is not None else None
        offloader.restore_blocks_to_device(blocks, device)
        if offloader._disk_slab_store is not None:
            offloader._disk_slab_store.close()
        return h.detach().cpu(), grads, stats

    ram_out, ram_grads, _ = run_one_step(False)
    src_out, src_grads, src_stats = run_one_step(True)
    assert src_stats is not None
    assert src_stats["zero_write_blocks"] == num_blocks
    assert src_stats["prefetch_hits"] + src_stats["prefetch_inflight_hits"] > 0
    assert torch.equal(ram_out, src_out)
    for name in ram_grads:
        assert torch.equal(ram_grads[name], src_grads[name])
