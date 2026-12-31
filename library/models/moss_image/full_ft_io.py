"""MOSS schema and compatibility API for shared dense full fine-tune checkpoints."""

from __future__ import annotations

# Preserve the original module's implicit wildcard exports.
import hashlib as hashlib
import json
import math as math
import os as os
import tempfile as tempfile
from collections.abc import Iterable, Mapping, Sequence as Sequence
from contextlib import ExitStack as ExitStack
from pathlib import Path

import torch
from safetensors import SafetensorError as SafetensorError, safe_open
from safetensors.torch import save_file

from library.models.component_loader_utils import is_quant_aux_key
from library.training.full_ft_core import io as _core

from .dit import MOSSImageTransformer

_METADATA = {
    "ss_model_family": "moss_image",
    "ss_training_kind": "full_finetune",
    "format": "moss_full_ft_v1",
}
_SHAPE_FIELDS = ("dim", "ffn_dim", "num_heads", "num_layers", "text_dim", "freq_dim", "latent_channels")
_ROPE = "rope.bands"
_CHUNK = _core._CHUNK
_Shapes = _core._Shapes


def _check_finite(name: str, tensor: torch.Tensor) -> None:
    _core._check_finite(name, tensor, "MOSS", _CHUNK)


def _verify_safetensors_layout(
    path: Path,
    shapes: Mapping[str, torch.Size],
    expected_dtypes: Mapping[str, str],
    metadata: Mapping[str, str],
) -> int:
    return _core._verify_safetensors_layout(path, shapes, expected_dtypes, metadata, "MOSS")


def _model_shapes(config: dict[str, int]) -> dict[str, torch.Size]:
    """Build the loader's schema independently of any missing or injected live weights."""
    with torch.device("meta"):
        template = MOSSImageTransformer(**config)
    return {name: value.shape for name, value in template.state_dict().items()}


def _check_metadata(metadata: dict[str, str], shapes: Mapping[str, torch.Size]) -> None:
    """Reject conflicting tags and validate the self-described v1 architecture."""
    for key, value in _METADATA.items():
        if key == "format" and metadata.get(key) == "pt" and "moss_shape_config" not in metadata:
            continue  # Bare PyTorch safetensors can serve as a reference.
        if key in metadata and metadata[key] != value:
            raise ValueError(f"Invalid MOSS metadata {key}: {metadata[key]!r}")
    if "moss_shape_config" in metadata or metadata.get("format") == _METADATA["format"]:
        if not _METADATA.items() <= metadata.items():
            raise ValueError("Incomplete MOSS full fine-tune metadata")
    if "moss_shape_config" in metadata:
        config = json.loads(metadata["moss_shape_config"])
        if (
            not isinstance(config, dict)
            or set(config) != set(_SHAPE_FIELDS)
            or any(type(v) is not int or v <= 0 for v in config.values())
            or config["num_layers"] > len(shapes)
        ):
            raise ValueError("Invalid MOSS shape configuration")
        _core._check_shapes(shapes, _model_shapes(config), "MOSS")


def _sample_names(names: Iterable[str]) -> list[str]:
    """Select input, first/middle/last joint attention and output projections."""
    names = set(names)
    layers = sorted(int(n.split(".")[1]) for n in names if n.startswith("layers.") and n.endswith(".proj.q.weight"))
    selected = ["video_embedder.weight"]
    if layers:
        indices = dict.fromkeys((layers[0], layers[len(layers) // 2], layers[-1]))
        selected.extend(f"layers.{i}.proj.q.weight" for i in indices)
    selected.append("final_linear_video.weight")
    return [name for name in selected if name in names]


class _MossPolicy(_core._CheckpointPolicy):
    label = "MOSS"
    preserve_buffers = (_ROPE,)
    is_quant_aux = staticmethod(is_quant_aux_key)
    sample_names = staticmethod(_sample_names)
    check_metadata = staticmethod(_check_metadata)

    def check_finite(self, name: str, tensor: torch.Tensor) -> None:
        _check_finite(name, tensor)

    def delta(self, name: str, current: torch.Tensor, previous: torch.Tensor) -> tuple[float, float]:
        return _core._delta(name, current, previous, self.label, _CHUNK)

    def validate_excluded(self, model: MOSSImageTransformer, excluded: set[str]) -> None:
        if excluded != {_ROPE} or _ROPE not in dict(model.named_buffers()):
            raise ValueError(f"Cannot exclude required or unknown MOSS tensors: {sorted(excluded)}")

    def check_schema(self, model: MOSSImageTransformer, shapes: Mapping[str, torch.Size]) -> None:
        config = {key: model.config[key] for key in _SHAPE_FIELDS}
        _core._check_shapes(shapes, _model_shapes(config), self.label)

    def check_buffer(self, model: MOSSImageTransformer, name: str, tensor: torch.Tensor) -> None:
        default = model.rope._default_bands(model.rope.bands.device)
        if tensor.dtype != default.dtype or not torch.equal(tensor, default.cpu()):
            raise ValueError("Non-default rope.bands cannot round-trip through load_moss_transformer")

    def allowed_dtypes(self, name: str, dtype_code: str, metadata: dict[str, str]) -> set[str]:
        if name == _ROPE:
            return {"F32"} if "moss_shape_config" in metadata else {"F32", dtype_code}
        return {dtype_code}

    def check_reference_schema(self, shapes: Mapping[str, torch.Size], metadata_keys: set[str]) -> None:
        # Two bare files with the same missing layer are not an independent schema.
        if "moss_shape_config" not in metadata_keys:
            _core._check_shapes(shapes, _model_shapes({}), self.label)


_POLICY = _MossPolicy(("model.diffusion_model.", "transformer.", "net."))


@torch.no_grad()
def collect_moss_export_state_dict(
    model: MOSSImageTransformer,
    *,
    dtype: torch.dtype = torch.bfloat16,
    exclude_buffers: Iterable[str] = (),
) -> dict[str, torch.Tensor]:
    """Collect contiguous CPU weights. Only the loader-reconstructible RoPE buffer may be omitted.

    Preserve its FP32 frequencies even for BF16 weights. An already-contiguous CPU
    weight can share storage with the model, so pause training until saving finishes.
    """
    return _POLICY.collect(model, dtype, exclude_buffers, None)


def verify_moss_full_ft_checkpoint(
    path: str | Path,
    *,
    expected_state_shapes: _Shapes | None = None,
    expected_dtype: torch.dtype = torch.bfloat16,
    reference_path: str | Path | None = None,
    check_finite: bool = True,
    compute_delta: bool = False,
) -> dict[str, object]:
    """Check headers, metadata, shapes, dtypes and exact byte layouts for both files.

    Standalone verification defaults to reading every exported tensor for a
    finite check. Saving passes check_finite=False unless readback_finite=True,
    since collect_moss_export_state_dict already checks the cast CPU tensors.
    With check_finite=False and compute_delta=False no tensor payload is read.
    When neither file has a v1 shape config, supply expected_state_shapes for
    non-production architectures. Delta mode always rejects non-finite operands.
    """
    return _POLICY.verify(
        path, expected_shapes=expected_state_shapes, expected_dtype=expected_dtype, opener=safe_open,
        reference_path=reference_path, check_finite=check_finite, compute_delta=compute_delta,
    )


def save_moss_full_ft_checkpoint(
    model: MOSSImageTransformer,
    output_path: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    metadata: Mapping[str, object] | None = None,
    verify: bool = True,
    readback_finite: bool = False,
    compute_sha256: bool = False,
) -> dict[str, object]:
    """Publish one checkpoint atomically after optional verification and SHA-256.

    collect_moss_export_state_dict checks every CPU tensor for finite values
    after casting and before writing. The default verify=True checks the staged
    header, metadata, shapes, dtypes and exact byte layout without rereading the
    ~10 GB payload. Set readback_finite=True to repeat the full finite check
    from disk. Optional SHA-256 independently reads the entire staged file.
    """
    path = _core._output_path(output_path, verify, readback_finite, "MOSS")
    tags = {str(key): str(value) for key, value in (metadata or {}).items()}
    config = {key: model.config[key] for key in _SHAPE_FIELDS}
    for key, value in {**_METADATA, "moss_shape_config": json.dumps(config, sort_keys=True)}.items():
        if tags.setdefault(key, value) != value:
            raise ValueError(f"Cannot override reserved MOSS metadata: {key}")

    def check(staged: Path, shapes: _Shapes) -> dict[str, object]:
        return verify_moss_full_ft_checkpoint(
            staged, expected_state_shapes=shapes, expected_dtype=dtype, check_finite=readback_finite,
        )

    return _core._publish(
        collect_moss_export_state_dict(model, dtype=dtype),
        path, tags, writer=save_file, verifier=check if verify else None, compute_sha256=compute_sha256, label="MOSS",
    )


class WeightDeltaTracker(_core.WeightDeltaTracker):
    """Monitor whole selected parameters, with a CPU-only snapshot and CPU reductions.

    By default sample at most five projections (~56 MiB for the 5B BF16 model).
    Explicit names and prefixes select their union. Check the byte budget before
    copying and transfer one detached tensor at a time, without cloning on GPU.
    """

    _policy = _POLICY

    def capture(self, model: MOSSImageTransformer) -> None:
        super().capture(model)

    def report(self, model: MOSSImageTransformer) -> dict[str, object]:
        return super().report(model)
