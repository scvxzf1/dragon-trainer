"""Token selection and cumulative lengths for BLHD FlashAttention inputs."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class FlashPacking:
    cumulative: Tensor
    maximum: int
    indices: Tensor | None = None

    def pack(self, tensor: Tensor) -> Tensor:
        flat = tensor.flatten(0, 1)
        if self.indices is None:
            return flat.contiguous()
        return flat.index_select(0, self.indices)

    def unpack(self, output: Tensor, batch: int, length: int) -> Tensor:
        if self.indices is not None:
            padded = output.new_zeros(batch * length, *output.shape[1:])
            output = padded.index_copy_(0, self.indices, output)
        return output.unflatten(0, (batch, length))


def _masked_packing(valid: Tensor, *, adapter: bool) -> FlashPacking:
    lengths = valid.sum(dim=1, dtype=torch.int32)
    cumulative = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    if adapter:
        # Anima's LLM adapter accepts empty rows and uses the padded upper bound.
        maximum = valid.shape[1]
    else:
        minimum, maximum = torch.stack(torch.aminmax(lengths)).tolist()
        if minimum == 0:
            raise ValueError("Flash varlen does not accept empty key sequences")
        if minimum == valid.shape[1]:
            return FlashPacking(cumulative, maximum)
    indices = valid.flatten().nonzero(as_tuple=True)[0]
    return FlashPacking(cumulative, maximum, indices)


def flash_packing(tensor: Tensor, valid: Tensor | None, *, adapter: bool = False) -> FlashPacking:
    """Share one packing per live mask across layers and checkpoint recomputation."""
    batch, length = tensor.shape[:2]
    if valid is None:
        if length == 0:
            raise ValueError("Flash varlen does not accept empty sequences")
        cumulative = torch.arange(0, (batch + 1) * length, length, device=tensor.device, dtype=torch.int32)
        return FlashPacking(cumulative, length)
    if valid.dtype != torch.bool or valid.shape != (batch, length):
        raise ValueError("Flash varlen requires a boolean mask shaped (batch, length)")
    if valid.device != tensor.device:
        raise ValueError("Flash varlen requires masks on the same device as Q/K/V")
    if not valid.is_cuda or torch.compiler.is_compiling() or valid.is_inference() or torch.is_inference_mode_enabled():
        return _masked_packing(valid, adapter=adapter)

    # Qwen Edit alternates up to four reference prefixes and the target. Views
    # are recreated each layer, so retain their metadata on the shared owner.
    owner = valid._base if valid._base is not None else valid
    generation = (valid._version, valid.device, torch.cuda.current_stream(valid.device).cuda_stream)
    cached = getattr(owner, "_dragon_flash_packing", None)
    if cached is None or cached[0] != generation:
        cached = (generation, {})
        owner._dragon_flash_packing = cached
    views = cached[1]
    key = (valid.shape, valid.stride(), valid.storage_offset(), adapter)
    if key not in views:
        packing = _masked_packing(valid, adapter=adapter)
        if len(views) >= 5:
            views.clear()
        views[key] = packing
    return views[key]
