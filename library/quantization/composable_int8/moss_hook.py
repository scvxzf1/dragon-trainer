"""Install frozen INT8 base projections after LoRA apply_to and before training."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn

from library.runtime.block_swap_payload import BlockSwapManagedTensor
from library.runtime.convrot.checks import is_dora_module, raise_if_compiled
from ..frozen_linear_wiring import (
    collect_loras_by_linear,
    install_lora_base_forward,
    is_frozen_packable_linear,
    is_in_quant_scope,
    iter_unique_linear_aliases,
    uses_block_swap_for_packed_base,
)
from ._linear import BACKENDS, Options, bind_lora, make_base
from .quant import GROUPS, _sr_code


@dataclass(frozen=True)
class ComposableSummary:
    layer_count: int
    weight_bytes: int
    wt_bytes: int
    scale_bytes: int
    pack_ms: float
    backend: str
    wt_mode: str
    producers_fused: int
    producers_skipped: int = 0
    producer_skip_reasons: tuple[str, ...] = ()
    scratch_bytes: int = 0  # Largest lazy transpose workspace for a single stream.
    weight_cache_hit: bool = False
    block_swap: bool = False
    fast_load: bool = False


def resolve_backend(backend: str, device: str | torch.device = "cuda:0") -> str:
    """Resolve 'auto' to the verified architecture-optimal backend (fail-closed on sm<75)."""
    if backend != "auto":
        if backend not in BACKENDS:
            raise ValueError(f"Unsupported backend: {backend!r}")
        return backend
    dev = torch.device(device)
    if dev.type != "cuda":
        return "triton_rowwise"
    major, minor = torch.cuda.get_device_capability(dev)
    if (major, minor) >= (8, 0):
        return "triton_rowwise"
    if (major, minor) == (7, 5):
        try:
            from ._cublaslt import _load
            _load()
            return "cublaslt_int8"
        except (OSError, RuntimeError):
            return "int_mm"
    raise ValueError(f"Composable INT8 'auto' requires SM75+ CUDA (got SM{major}{minor})")


def _adapters(layer: nn.Linear, attached: list[nn.Module], name: str) -> list[nn.Module]:
    """Walk the actual bound chain, including predecessors owned by another network."""
    chain = []
    current = layer.forward
    while getattr(current, "__self__", None) is not layer:
        owner = getattr(current, "__self__", None)
        if (not isinstance(owner, nn.Module) or owner in chain or is_dora_module(owner)
                or not callable(getattr(owner, "org_forward", None))):
            raise ValueError(f"{name}: unsupported custom forward or adapter")
        chain.append(owner)
        current = owner.org_forward
    if getattr(current, "__func__", None) is not nn.Linear.forward or not set(attached).issubset(chain):
        raise ValueError(f"{name}: apply LoRA before installing INT8 on a plain Linear")
    return chain


def _is_fast_load_packable_linear(layer: nn.Linear, expected_shape: tuple[int, ...]) -> bool:
    weight = layer.weight
    return (
        min(layer.in_features, layer.out_features) >= 32
        and weight is not None and not weight.requires_grad and weight.is_meta
        and tuple(weight.shape) == expected_shape
        and (layer.bias is None or not layer.bias.requires_grad)
    )


def _targets(
    model: nn.Module,
    network: nn.Module,
    opt: Options,
    *,
    fast_plan=None,
) -> list[tuple[str, nn.Linear, list[nn.Module]]]:
    by_base = collect_loras_by_linear(network, method_name="Composable INT8")
    targets = []
    for paths in iter_unique_linear_aliases(model):
        if not all(is_in_quant_scope(p, "main_blocks") for p in paths):
            continue
        layer = model.get_submodule(paths[0])
        if hasattr(layer, "_ci8_w"):
            raise ValueError(f"{paths[0]} is already packed")
        if fast_plan is not None and paths[0] in fast_plan.layer_specs:
            expected_shape = fast_plan.layer_specs[paths[0]][0]
            if not _is_fast_load_packable_linear(layer, expected_shape):
                raise ValueError(f"{paths[0]}: invalid meta weight for fast-load cache")
        elif not is_frozen_packable_linear(layer, min_features=32):
            continue
        n, k = layer.weight.shape
        if not layer.weight.is_floating_point() or k % (opt.group or opt.hadamard_group or 1):
            raise ValueError(f"{paths[0]}: incompatible weight dtype or grouping")
        if opt.square and (n % 32 or k % 32):
            raise ValueError(f"{paths[0]}: K32 projections must be aligned on both axes")
        if opt.backend in ("int_mm", "cublaslt_int8") and (n % 8 or k % 8):
            raise ValueError(f"{paths[0]}: {opt.backend} requires both dimensions aligned to 8")
        targets.append((paths[0], layer, _adapters(layer, by_base.get(id(layer), []), paths[0])))
    if not targets:
        raise ValueError("No frozen main-block projections found")
    if fast_plan is not None and {p for p, _, _ in targets} != set(fast_plan.layer_specs.keys()):
        raise ValueError("Fast-load cache layer set does not match model targets")
    return targets


def _install(
    layer: nn.Linear,
    adapters: list[nn.Module],
    opt: Options,
    device: torch.device,
    *,
    cached: tuple[torch.Tensor, torch.Tensor] | None = None,
    block_swap: bool = False,
) -> tuple[int, int, int, torch.Tensor, torch.Tensor]:
    home = torch.device("cpu") if layer.weight.is_meta else layer.weight.device
    if cached is not None:
        w_cpu, sw_cpu = cached
        w_home = w_cpu.to(home)
        sw_home = sw_cpu.to(home)
        wt = w_home.t().contiguous() if opt.wt_mode == "prepacked" else None
    else:
        w, sw = opt.pack(layer.weight.detach().to(device))
        wt = w.t().contiguous().to(home) if opt.wt_mode == "prepacked" else None
        w_home = w.to(home)
        sw_home = sw.to(home)
    if block_swap:
        # Keep the _ci8_w attribute present for producer/eager-fusion discovery
        # while handing tensor placement to ModelOffloader via BlockSwapManagedTensor.
        layer.register_buffer("_ci8_w", None, persistent=False)
        layer.register_buffer("_ci8_wt", None, persistent=False)
        layer.register_buffer("_ci8_scale_bits", None, persistent=False)
        layer.add_module("_ci8_w_payload", BlockSwapManagedTensor(w_home))
        if wt is not None:
            layer.add_module("_ci8_wt_payload", BlockSwapManagedTensor(wt))
        layer.add_module("_ci8_scale_bits_payload", BlockSwapManagedTensor(sw_home.view(torch.int32)))
        if layer.bias is not None:
            layer.add_module("_ci8_bias_payload", BlockSwapManagedTensor(layer.bias))
            layer.bias = None
    else:
        layer.register_buffer("_ci8_w", w_home, persistent=False)
        layer.register_buffer("_ci8_wt", wt, persistent=False)
        # Preserve the bit pattern across model.to(dtype=...).
        layer.register_buffer("_ci8_scale_bits", sw_home.view(torch.int32), persistent=False)
    base = make_base(layer, opt)
    if not adapters:
        layer.forward = base
    install_lora_base_forward(layer, adapters, base)
    if opt.fuse_lora and opt.backend in ("triton_rowwise", "cublaslt_int8", "int_mm") and len(adapters) == 1:
        bind_lora(layer, adapters[0], opt)
    return w_home.nbytes, wt.nbytes if wt is not None else 0, sw_home.nbytes, w_home, sw_home


def _detect_block_swap(model: nn.Module, stack: nn.Module) -> bool:
    swap_owner = (
        model if (getattr(model, "blocks_to_swap", 0) or getattr(model, "offloader", None) is not None)
        else stack
    )
    if uses_block_swap_for_packed_base(swap_owner, method_name="Composable INT8"):
        return True
    offloader = getattr(swap_owner, "offloader", None)
    if offloader is not None:
        if getattr(offloader, "transfer_dtype", "bf16") != "bf16":
            raise ValueError("Composable INT8 block swap requires block_swap_transfer_dtype=bf16")
        if getattr(offloader, "_cpu_weight_masters", None) is not None:
            raise RuntimeError("Pack Composable INT8 weights before block swap prepares its CPU masters")
        return True
    return False


@torch.no_grad()
def apply_composable_int8_to_model(
    model: nn.Module, network: nn.Module, *, backend: str = "triton_rowwise",
    wt_mode: str = "prepacked", stochastic_dy: bool = False, group_size: int = 128,
    hadamard_group: int = 0, fuse_producers: bool = False, tuner_cache_dir: str | None = None,
    pack_device: str | torch.device = "cuda:0", fuse_lora: bool = False, sr_mode: str = "fast_hash",
    weight_cache_dir: str | None = None,
    source_path: str | None = None,
) -> ComposableSummary:
    """Pack resident main-block Linears with optional MOSS or Anima producers.

    With wt_mode="scratch", dX reuses one lazy INT8 transpose per device and stream.
    backend="auto" selects triton_rowwise on SM80+ and cublaslt_int8 (or int_mm) on SM75.
    weight_cache_dir persists frozen INT8 weights/scales to skip repeated packing.
    """
    _sr_code(stochastic_dy, sr_mode)
    device = torch.device(pack_device)
    backend = resolve_backend(backend, device)
    if backend not in BACKENDS or wt_mode not in ("none", "prepacked", "scratch"):
        raise ValueError(f"Unsupported backend or wt_mode: {backend!r}, {wt_mode!r}")
    if device.type == "cuda" and backend == "cublaslt_int8" and wt_mode == "none":
        raise ValueError("cublaslt_int8 requires wt_mode='scratch' or 'prepacked'")
    if group_size not in GROUPS or hadamard_group not in (0, 32, 64):
        raise ValueError("invalid group_size or hadamard_group")
    if hadamard_group and backend not in ("triton_rowwise", "int_mm", "cublaslt_int8"):
        raise ValueError("Hadamard rotation requires triton_rowwise, int_mm or cublaslt_int8")
    stack = model if hasattr(model, "blocks") else getattr(model, "net", model)
    block_swap = _detect_block_swap(model, stack)
    for root in (model, network):
        raise_if_compiled(root, context="Composable INT8")
    opt = Options(backend, wt_mode, stochastic_dy, group_size, hadamard_group, tuner_cache_dir,
                  fuse_lora=fuse_lora, sr_mode=sr_mode)
    fast_plan = getattr(model, "_ci8_fast_load_plan", None)
    if fast_plan is not None:
        if (
            fast_plan.hadamard_group != opt.hadamard_group
            or fast_plan.group != opt.group
            or fast_plan.square != opt.square
        ):
            raise ValueError("Fast-load cache specification does not match composable_int8 options")
    targets = _targets(model, network, opt, fast_plan=fast_plan)
    if backend.startswith("tilelang") and device.type == "cuda":
        from .tilelang_gemm import _tilelang
        _tilelang()
    blocks = getattr(model, "layers", getattr(stack, "blocks", ()))
    anima = False
    if fuse_producers and hasattr(stack, "blocks"):
        from library.anima.models import Block
        anima = any(isinstance(b, Block) for b in stack.blocks)
    started = perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        started = perf_counter()
    for block in blocks:
        if hasattr(block, "_qkv_cache"):
            block._qkv_cache = None
            block._allow_qkv_pack = False

    cached_map = None
    cache_key = None
    fast_load = False
    path_layers = [(p, layer) for p, layer, _ in targets]
    try:
        if fast_plan is not None:
            cached_map = fast_plan.cached_weights
            cache_key = fast_plan.key
            fast_load = True
        elif weight_cache_dir is not None:
            from ._weight_cache import compute_weight_fingerprint, load_cached_weights, save_cached_weights
            cache_key = compute_weight_fingerprint(
                path_layers, hadamard_group=opt.hadamard_group, group=opt.group, square=opt.square,
            )
            cached_map = load_cached_weights(
                weight_cache_dir, path_layers, cache_key,
                hadamard_group=opt.hadamard_group, group=opt.group, square=opt.square,
            )
        cache_hit = cached_map is not None

        # Release the original storage layer by layer to bound packing peak memory.
        sizes = []
        to_save: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for path, layer, adapters in targets:
            w_nbytes, wt_nbytes, s_nbytes, w_home, sw_home = _install(
                layer, adapters, opt, device,
                cached=cached_map[path] if cached_map is not None else None,
                block_swap=block_swap,
            )
            sizes.append((w_nbytes, wt_nbytes, s_nbytes))
            if weight_cache_dir is not None and not cache_hit:
                to_save[path] = (w_home, sw_home)
        if weight_cache_dir is not None and not cache_hit and cache_key is not None:
            save_cached_weights(
                weight_cache_dir, path_layers, to_save, cache_key,
                hadamard_group=opt.hadamard_group, group=opt.group, square=opt.square,
            )
        if not fast_load and weight_cache_dir is not None and source_path is not None and cache_key is not None:
            from ._fast_load import save_source_index
            save_source_index(
                weight_cache_dir,
                source_path,
                cache_key,
                hadamard_group=opt.hadamard_group,
                group=opt.group,
                square=opt.square,
            )
    finally:
        if fast_plan is not None and hasattr(model, "_ci8_fast_load_plan"):
            delattr(model, "_ci8_fast_load_plan")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = (perf_counter() - started) * 1000
    fused, skipped, reasons = 0, 0, ()
    if fuse_producers:
        if anima:
            from ._anima_block import bind_anima_producers
            fused, skipped, reasons = bind_anima_producers(model, opt)
        else:
            from ._producers import bind_producers
            fused, skipped, reasons = bind_producers(blocks, opt)
    weights, transposes, scales = map(sum, zip(*sizes))
    scratch = max(size[0] for size in sizes) if wt_mode == "scratch" else 0
    return ComposableSummary(len(sizes), weights, transposes, scales, ms, backend, wt_mode,
                             fused, skipped, reasons, scratch, weight_cache_hit=cache_hit,
                             block_swap=block_swap, fast_load=fast_load)


apply_composable_int8_to_moss = apply_composable_int8_to_model
