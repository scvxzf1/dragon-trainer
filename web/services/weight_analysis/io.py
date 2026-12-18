"""Safetensors header and tensor loading helpers."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import torch

from web.services import path_safety
from web.services.weight_analysis.constants import WEIGHT_EXTS
from library.models.component_loader_utils import load_state_dict_from_path


def _read_safetensors_header(path: Path) -> tuple[dict[str, str], list[str]]:
    return path_safety.read_safetensors_header(path)


class _TensorView(Mapping[str, torch.Tensor]):
    def __init__(self, handle):
        self.handle = handle
        self.keys_set = frozenset(handle.keys())

    def __getitem__(self, key: str) -> torch.Tensor:
        if key not in self.keys_set:
            raise KeyError(key)
        try:
            return self.handle.get_tensor(key)
        except Exception as exc:
            raise ValueError(f"读取 safetensors 张量失败: {exc}") from exc

    def __contains__(self, key: object) -> bool:
        return key in self.keys_set

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys_set)

    def __len__(self) -> int:
        return len(self.keys_set)


@contextmanager
def open_tensors(path: Path) -> Iterator[_TensorView]:
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            yield _TensorView(handle)
    except SafetensorError as exc:
        raise ValueError(f"读取 safetensors 张量失败: {exc}") from exc


def _load_safetensors_tensors(path: Path) -> dict[str, torch.Tensor]:
    with open_tensors(path) as tensors:
        return dict(tensors)


def _read_safetensors_header_bytes(data: bytes) -> tuple[dict[str, str], list[str]]:
    return path_safety.read_safetensors_header_bytes(data)


def _load_safetensors_tensors_bytes(data: bytes) -> dict[str, torch.Tensor]:
    try:
        from safetensors.torch import load

        return {str(key): tensor.detach().cpu() for key, tensor in load(data).items()}
    except Exception as exc:
        raise ValueError(f"读取 safetensors 上传张量失败: {exc}") from exc


def load_weight_tensors(path: Path) -> dict[str, torch.Tensor]:
    """Load supported weight formats with a single fail loud contract."""
    if path.suffix.lower() == ".safetensors":
        return _load_safetensors_tensors(path)
    if path.suffix.lower() not in WEIGHT_EXTS:
        raise ValueError(f"不支持的权重格式: {path.suffix}")
    try:
        state = load_state_dict_from_path(path, device="cpu")
    except Exception as exc:
        raise ValueError(f"读取权重失败 ({path}): {exc}") from exc
    if not isinstance(state, dict):
        raise ValueError(f"权重必须是 state_dict 映射: {path}")
    return state

