"""Strict single-file MOSS full fine-tunes and CPU weight-change diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from library.models.component_loader_utils import is_quant_aux_key

from .dit import MOSSImageTransformer

_METADATA = {
    "ss_model_family": "moss_image",
    "ss_training_kind": "full_finetune",
    "format": "moss_full_ft_v1",
}
_SHAPE_FIELDS = ("dim", "ffn_dim", "num_heads", "num_layers", "text_dim", "freq_dim", "latent_channels")
_ROPE = "rope.bands"
_CHUNK = 1 << 20
_DTYPE_CODES = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}
_ITEM_SIZES = {code: dtype.itemsize for dtype, code in _DTYPE_CODES.items()}
_Shapes = Mapping[str, Sequence[int] | torch.Tensor]


def _check_dtype(dtype: torch.dtype) -> None:
    if dtype not in _DTYPE_CODES:
        raise ValueError(f"MOSS requires BF16, FP16 or FP32, got dtype {dtype}")


def _check_names(names: Iterable[str]) -> None:
    for name in names:
        if "lora_" in name.lower() or name.startswith(("model.diffusion_model.", "transformer.", "net.")):
            raise ValueError(f"Forbidden adapter or prefixed MOSS key: {name}")
        if is_quant_aux_key(name):
            raise ValueError(f"Forbidden quantization auxiliary key: {name}")


def _model_shapes(config: dict[str, int]) -> dict[str, torch.Size]:
    """Build the loader's schema independently of any missing or injected live weights."""
    with torch.device("meta"):
        template = MOSSImageTransformer(**config)
    return {name: value.shape for name, value in template.state_dict().items()}


def _check_shapes(actual: Mapping[str, torch.Size], expected: _Shapes) -> None:
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    if not actual or missing or extra:
        raise ValueError(f"MOSS key mismatch: missing={missing[:8]}, unexpected={extra[:8]}")
    for name, shape in actual.items():
        want = expected[name]
        want = want.shape if isinstance(want, torch.Tensor) else tuple(want)
        if shape != want:
            raise ValueError(f"MOSS shape mismatch for {name}: expected {want}, got {shape}")


def _check_finite(name: str, tensor: torch.Tensor) -> None:
    for chunk in tensor.view(-1).split(_CHUNK):
        if not torch.isfinite(chunk).all().item():
            raise ValueError(f"Non-finite MOSS tensor (NaN/Inf): {name}")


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
    _check_dtype(dtype)
    state = model.state_dict()
    _check_names(state)
    excluded = {exclude_buffers} if isinstance(exclude_buffers, str) else set(exclude_buffers)
    if excluded and (excluded != {_ROPE} or _ROPE not in dict(model.named_buffers())):
        raise ValueError(f"Cannot exclude required or unknown MOSS tensors: {sorted(excluded)}")
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Non-tensor MOSS state entry: {name}")
        if value.is_meta or not value.is_floating_point():
            raise ValueError(f"Expected materialized floating MOSS tensor, got {value.device}/{value.dtype}: {name}")
    config = {key: model.config[key] for key in _SHAPE_FIELDS}
    _check_shapes({key: value.shape for key, value in state.items()}, _model_shapes(config))
    result = {}
    for name, value in state.items():
        target = value.dtype if name == _ROPE else dtype
        # Cast on CPU and check *after* narrowing, which can overflow finite FP32 input.
        tensor = value.detach().cpu().to(dtype=target).contiguous()
        _check_finite(name, tensor)
        if name == _ROPE:
            # The loader's model.to(...) regenerates these FP32 frequencies.
            default = model.rope._default_bands(value.device)
            if value.dtype != default.dtype or not torch.equal(tensor, default.cpu()):
                raise ValueError("Non-default rope.bands cannot round-trip through load_moss_transformer")
        if name not in excluded:
            result[name] = tensor
    return result


def _read_header(
    handle: safe_open, dtype: torch.dtype
) -> tuple[dict[str, torch.Size], dict[str, str], dict[str, str]]:
    """Inspect tensor descriptors without reading tensor data."""
    names = handle.keys()
    _check_names(names)
    metadata = handle.metadata() or {}
    dtype_code = _DTYPE_CODES[dtype]
    shapes = {}
    dtypes = {}
    for name in names:
        descriptor = handle.get_slice(name)
        actual = descriptor.get_dtype()
        allowed = {dtype_code}
        if name == _ROPE:
            allowed = {"F32"} if "moss_shape_config" in metadata else {"F32", dtype_code}
        if actual not in allowed:
            raise ValueError(f"MOSS dtype mismatch for {name}: expected {sorted(allowed)}, got {actual}")
        shapes[name] = torch.Size(descriptor.get_shape())
        dtypes[name] = actual
    _check_metadata(metadata, shapes)
    return shapes, metadata, dtypes


def _verify_safetensors_layout(
    path: Path,
    shapes: Mapping[str, torch.Size],
    expected_dtypes: Mapping[str, str],
    metadata: Mapping[str, str],
) -> int:
    """Cross-check the raw header against safe_open and account for every byte without reading payload."""
    size = path.stat().st_size
    with path.open("rb", buffering=0) as stream:
        prefix = stream.read(8)
        header_len = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 0 < header_len <= min(size - 8, 100_000_000):
            raise ValueError(f"Invalid safetensors header length in {path}")
        raw = stream.read(header_len)
    if len(raw) != header_len:
        raise ValueError(f"Truncated safetensors header in {path}")
    header = json.loads(raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header in {path}")
    raw_metadata = header.pop("__metadata__", None)
    if ({} if raw_metadata is None else raw_metadata) != metadata:
        raise ValueError(f"MOSS checkpoint metadata mismatch in {path}")
    if header.keys() != shapes.keys() or expected_dtypes.keys() != shapes.keys():
        raise ValueError(f"MOSS header key mismatch in {path}")

    spans = []
    for name, shape in shapes.items():
        entry = header[name]
        dtype = expected_dtypes[name]
        if not isinstance(entry, dict) or dtype not in _ITEM_SIZES or entry.get("dtype") != dtype:
            raise ValueError(f"MOSS header dtype mismatch for {name}")
        dims = entry.get("shape")
        if dims != list(shape) or any(type(dim) is not int or dim < 0 for dim in dims):
            raise ValueError(f"MOSS header shape mismatch for {name}")
        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(offset) is not int or offset < 0 for offset in offsets)
        ):
            raise ValueError(f"Invalid safetensors data_offsets for {name}")
        start, end = offsets
        if start > end or end - start != math.prod(shape) * _ITEM_SIZES[dtype]:
            raise ValueError(f"Invalid safetensors byte count for {name}")
        spans.append((start, end, name))

    total_data_bytes = 0
    for start, end, name in sorted(spans):
        if start != total_data_bytes:
            raise ValueError(f"Gap or overlap in safetensors data_offsets for {name}")
        total_data_bytes = end
    if 8 + header_len + total_data_bytes != size:
        raise ValueError(f"Safetensors file size mismatch in {path}")
    return size


def _open_checkpoint(
    files: ExitStack, path: Path, dtype: torch.dtype
) -> tuple[safe_open, dict[str, torch.Size], dict[str, str], int]:
    try:
        handle = files.enter_context(safe_open(path, "pt", device="cpu"))
    except SafetensorError as exc:
        # Some safetensors versions reject malformed layouts before exposing descriptors.
        raise ValueError(f"Invalid safetensors header in {path}: {exc}") from exc
    shapes, metadata, dtypes = _read_header(handle, dtype)
    size = _verify_safetensors_layout(path, shapes, dtypes, metadata)
    return handle, shapes, metadata, size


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
        _check_shapes(shapes, _model_shapes(config))


def _delta(name: str, current: torch.Tensor, previous: torch.Tensor) -> tuple[float, float]:
    """Return sum of squared differences and peak magnitude with bounded FP64 workspace."""
    squared = peak = 0.0
    for left, right in zip(current.view(-1).split(_CHUNK), previous.view(-1).split(_CHUNK), strict=True):
        diff = left.to(dtype=torch.float64, copy=True).sub_(right)
        maximum = diff.abs_().max().item()
        if not math.isfinite(maximum):
            raise ValueError(f"Non-finite MOSS delta (NaN/Inf): {name}")
        peak = max(peak, maximum)
        squared += diff.square_().sum().item()
    return squared, peak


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


def _compare_files(current: safe_open, reference: safe_open, shapes: Mapping[str, torch.Size]) -> dict[str, object]:
    """Stream pairs of matching tensors and weight the overall RMS by element count."""
    samples = _sample_names(shapes)
    by_name = {}
    total = peak = 0.0
    changed = count = 0
    for name, shape in shapes.items():
        squared, maximum = _delta(name, current.get_tensor(name), reference.get_tensor(name))
        changed += int(maximum > 0)
        count += shape.numel()
        total += squared
        peak = max(peak, maximum)
        if name in samples:
            by_name[name] = {"rms_delta": math.sqrt(squared / shape.numel()), "max_abs_delta": maximum}
    return {
        "changed_tensors": changed,
        "unchanged_tensors": len(shapes) - changed,
        "max_abs_delta": peak,
        "rms_delta": math.sqrt(total / count),
        "sample_deltas": by_name,
    }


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
    _check_dtype(expected_dtype)
    if compute_delta and reference_path is None:
        raise ValueError("compute_delta requires reference_path")
    path = Path(path).expanduser()
    with ExitStack() as files:
        handle, shapes, metadata, size = _open_checkpoint(files, path, expected_dtype)
        reference = None
        ref_metadata = {}
        if expected_state_shapes is not None:
            _check_shapes(shapes, expected_state_shapes)
        if reference_path is not None:
            ref_path = Path(reference_path).expanduser()
            reference, ref_shapes, ref_metadata, _ = _open_checkpoint(files, ref_path, expected_dtype)
            _check_shapes(shapes, ref_shapes)
        # Two bare files with the same missing layer are not an independent schema.
        if expected_state_shapes is None and "moss_shape_config" not in (metadata.keys() | ref_metadata.keys()):
            _check_shapes(shapes, _model_shapes({}))
        report: dict[str, object] = {
            "path": str(path),
            "num_tensors": len(shapes),
            "num_bytes": size,
            "metadata": metadata,
        }
        if compute_delta and reference is not None:
            report.update(_compare_files(handle, reference, shapes))
        elif check_finite:
            for name in shapes:
                _check_finite(name, handle.get_tensor(name))
    return report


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
    if readback_finite and not verify:
        raise ValueError("readback_finite requires verify=True")
    path = Path(output_path).expanduser()
    if path.suffix.lower() != ".safetensors":
        raise ValueError("MOSS full fine-tune output must end in .safetensors")
    tags = {str(key): str(value) for key, value in (metadata or {}).items()}
    config = {key: model.config[key] for key in _SHAPE_FIELDS}
    for key, value in {**_METADATA, "moss_shape_config": json.dumps(config, sort_keys=True)}.items():
        if tags.setdefault(key, value) != value:
            raise ValueError(f"Cannot override reserved MOSS metadata: {key}")
    state = collect_moss_export_state_dict(model, dtype=dtype)
    shapes = {key: value.shape for key, value in state.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        save_file(state, staged, metadata=tags)
        del state
        verification = digest = None
        if verify:
            verification = verify_moss_full_ft_checkpoint(
                staged, expected_state_shapes=shapes, expected_dtype=dtype, check_finite=readback_finite
            )
            if verification["metadata"] != tags:
                raise ValueError("MOSS checkpoint metadata mismatch")
            verification["path"] = str(path)
        if compute_sha256:
            with staged.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        size = staged.stat().st_size
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return {
        "path": str(path),
        "num_tensors": len(shapes),
        "num_bytes": size,
        "sha256": digest,
        "verify_report": verification,
    }


class WeightDeltaTracker:
    """Monitor whole selected parameters, with a CPU-only snapshot and CPU reductions.

    By default sample at most five projections (~56 MiB for the 5B BF16 model).
    Explicit names and prefixes select their union. Check the byte budget before
    copying and transfer one detached tensor at a time, without cloning on GPU.
    """

    def __init__(
        self,
        names: Iterable[str] | None = None,
        *,
        prefixes: Iterable[str] = (),
        max_snapshot_bytes: int = 128 << 20,
    ) -> None:
        self.names = (names,) if isinstance(names, str) else tuple(names or ())
        self.prefixes = (prefixes,) if isinstance(prefixes, str) else tuple(prefixes)
        self.max_snapshot_bytes = max_snapshot_bytes
        self._snapshot: dict[str, torch.Tensor] = {}

    def _select(self, model: MOSSImageTransformer) -> dict[str, torch.Tensor]:
        parameters = dict(model.named_parameters())
        names = list(self.names)
        for prefix in self.prefixes:
            matches = [key for key in parameters if key.startswith(prefix)]
            if not prefix or not matches:
                raise ValueError(f"Invalid or unmatched MOSS parameter prefix: {prefix!r}")
            names.extend(matches)
        if not names:
            names = _sample_names(parameters)
        missing = set(names) - parameters.keys()
        if not names or missing:
            raise ValueError(f"Missing MOSS sample parameters: {sorted(missing)}")
        selected = {name: parameters[name].detach() for name in names}
        for name, value in selected.items():
            if value.is_meta or not value.is_floating_point():
                raise ValueError(f"Cannot sample {value.device}/{value.dtype} parameter: {name}")
        size = sum(value.nbytes for value in selected.values())
        if size > self.max_snapshot_bytes:
            raise ValueError(f"MOSS sample exceeds snapshot budget: {size} > {self.max_snapshot_bytes} bytes")
        return selected

    def capture(self, model: MOSSImageTransformer) -> None:
        """Replace the baseline only after every selected tensor passes validation."""
        snapshot = {}
        for name, value in self._select(model).items():
            tensor = value.to(device="cpu", copy=True, memory_format=torch.contiguous_format)
            _check_finite(name, tensor)
            snapshot[name] = tensor
        self._snapshot = snapshot

    def report(self, model: MOSSImageTransformer) -> dict[str, object]:
        """Measure changes since capture without advancing the baseline."""
        if not self._snapshot:
            raise RuntimeError("Call capture(model) before report(model)")
        selected = self._select(model)
        _check_shapes({name: value.shape for name, value in selected.items()}, self._snapshot)
        peak = 0.0
        rms = {}
        zeros = []
        for name, value in selected.items():
            baseline = self._snapshot[name]
            if value.dtype != baseline.dtype:
                raise ValueError(f"MOSS sample dtype changed for {name}")
            squared, maximum = _delta(name, value.cpu().contiguous(), baseline)
            rms[name] = math.sqrt(squared / value.numel())
            peak = max(peak, maximum)
            if maximum == 0:
                zeros.append(name)
        return {
            "changed_count": len(rms) - len(zeros),
            "zero_delta_names": zeros,
            "max_abs_delta": peak,
            "rms_delta_by_name": rms,
        }
