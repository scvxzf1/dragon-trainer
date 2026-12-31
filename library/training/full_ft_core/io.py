# SPDX-License-Identifier: Apache-2.0
"""Dense single-file exports, exact header verification and bounded CPU weight diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from library.models.component_loader_utils import is_quant_aux_key
from library.quantization.constants import STATE_KEYS as NF4_STATE_KEYS

_CHUNK = 1 << 20
_DEFAULT_FORBIDDEN_PREFIXES = ("model.diffusion_model.", "transformer.", "net.")
_DTYPE_CODES = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}
_ITEM_SIZES = {code: dtype.itemsize for dtype, code in _DTYPE_CODES.items()}
_Shapes = Mapping[str, Sequence[int] | torch.Tensor]
_State = Mapping[str, torch.Tensor]
_Model = torch.nn.Module | _State


def _names(values: Iterable[str]) -> tuple[str, ...]:
    return (values,) if isinstance(values, str) else tuple(values)


def _check_dtype(dtype: torch.dtype, label: str) -> None:
    if dtype not in _DTYPE_CODES:
        raise ValueError(f"{label} requires BF16, FP16 or FP32, got dtype {dtype}")


def _check_shapes(actual: Mapping[str, torch.Size], expected: _Shapes, label: str) -> None:
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    if not actual or missing or extra:
        raise ValueError(f"{label} key mismatch: missing={missing[:8]}, unexpected={extra[:8]}")
    for name, shape in actual.items():
        want = expected[name]
        want = want.shape if isinstance(want, torch.Tensor) else tuple(want)
        if shape != want:
            raise ValueError(f"{label} shape mismatch for {name}: expected {want}, got {shape}")


def _check_finite(name: str, tensor: torch.Tensor, label: str, chunk_size: int) -> None:
    for chunk in tensor.view(-1).split(chunk_size):
        if not torch.isfinite(chunk).all().item():
            raise ValueError(f"Non-finite {label} tensor (NaN/Inf): {name}")


def _verify_safetensors_layout(
    path: Path,
    shapes: Mapping[str, torch.Size],
    expected_dtypes: Mapping[str, str],
    metadata: Mapping[str, str],
    label: str = "Full FT",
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
        raise ValueError(f"{label} checkpoint metadata mismatch in {path}")
    if header.keys() != shapes.keys() or expected_dtypes.keys() != shapes.keys():
        raise ValueError(f"{label} header key mismatch in {path}")

    spans = []
    for name, shape in shapes.items():
        entry = header[name]
        dtype = expected_dtypes[name]
        if not isinstance(entry, dict) or dtype not in _ITEM_SIZES or entry.get("dtype") != dtype:
            raise ValueError(f"{label} header dtype mismatch for {name}")
        dims = entry.get("shape")
        if dims != list(shape) or any(type(dim) is not int or dim < 0 for dim in dims):
            raise ValueError(f"{label} header shape mismatch for {name}")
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


def _delta(name: str, current: torch.Tensor, previous: torch.Tensor, label: str, chunk_size: int) -> tuple[float, float]:
    """Return sum of squared differences and peak magnitude with bounded FP64 workspace."""
    squared = peak = 0.0
    for left, right in zip(current.view(-1).split(chunk_size), previous.view(-1).split(chunk_size), strict=True):
        diff = left.to(dtype=torch.float64, copy=True).sub_(right)
        maximum = diff.abs_().max().item()
        if not math.isfinite(maximum):
            raise ValueError(f"Non-finite {label} delta (NaN/Inf): {name}")
        peak = max(peak, maximum)
        squared += diff.square_().sum().item()
    return squared, peak


class _CheckpointPolicy:
    """Hooks for loader-specific shape, buffer and metadata constraints."""

    label = "Full FT"
    preserve_buffers: tuple[str, ...] = ()

    def __init__(self, forbidden_prefixes: Iterable[str] = _DEFAULT_FORBIDDEN_PREFIXES):
        self.forbidden_prefixes = _names(forbidden_prefixes)

    @staticmethod
    def is_quant_aux(name: str) -> bool:
        # The loader's suffix rules include a leading dot. Cover root buffers as well.
        return is_quant_aux_key("." + name) or name.rsplit(".", 1)[-1] in NF4_STATE_KEYS

    def check_names(self, names: Iterable[str]) -> None:
        for name in names:
            if "lora_" in name.lower() or name.startswith(self.forbidden_prefixes):
                raise ValueError(f"Forbidden adapter or prefixed {self.label} key: {name}")
            if self.is_quant_aux(name):
                raise ValueError(f"Forbidden quantization auxiliary key: {name}")

    def check_finite(self, name: str, tensor: torch.Tensor) -> None:
        _check_finite(name, tensor, self.label, _CHUNK)

    def delta(self, name: str, current: torch.Tensor, previous: torch.Tensor) -> tuple[float, float]:
        return _delta(name, current, previous, self.label, _CHUNK)

    def check_metadata(self, metadata: dict[str, str], shapes: Mapping[str, torch.Size]) -> None:
        if not shapes:
            raise ValueError("Empty full FT checkpoint")

    def allowed_dtypes(self, name: str, dtype_code: str, metadata: dict[str, str]) -> set[str]:
        return {dtype_code}

    def check_schema(self, model: _Model, shapes: Mapping[str, torch.Size]) -> None:
        if not shapes:
            raise ValueError("Cannot export an empty state dict.")

    def check_reference_schema(self, shapes: Mapping[str, torch.Size], metadata_keys: set[str]) -> None:
        """A family can require an independent schema when no expected shapes are supplied."""

    def check_buffer(self, model: _Model, name: str, tensor: torch.Tensor) -> None:
        """A loader that regenerates buffers can require exact default values."""

    def validate_excluded(self, model: _Model, excluded: set[str]) -> None:
        if not isinstance(model, torch.nn.Module) or not excluded <= dict(model.named_buffers()).keys():
            raise ValueError(f"Cannot exclude required or unknown {self.label} tensors: {sorted(excluded)}")

    def sample_names(self, names: Iterable[str]) -> list[str]:
        return list(names)[:5]

    @torch.no_grad()
    def collect(
        self, model: _Model, dtype: torch.dtype, exclude_buffers: Iterable[str], expected_shapes: _Shapes | None,
    ) -> dict[str, torch.Tensor]:
        _check_dtype(dtype, self.label)
        state = model if isinstance(model, Mapping) else model.state_dict()
        self.check_names(state)
        excluded = set(_names(exclude_buffers))
        if excluded:
            self.validate_excluded(model, excluded)
        shapes = {}
        for name, value in state.items():
            if name in excluded and name not in self.preserve_buffers:
                continue
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"Non-tensor {self.label} state entry: {name}")
            if value.is_meta or not value.is_floating_point():
                raise ValueError(
                    f"Expected materialized floating {self.label} tensor, got {value.device}/{value.dtype}: {name}"
                )
            shapes[name] = value.shape
        self.check_schema(model, shapes)
        if expected_shapes is not None:
            _check_shapes(
                {k: v for k, v in shapes.items() if k not in excluded},
                {k: v for k, v in expected_shapes.items() if k not in excluded}, self.label,
            )
        result = {}
        for name in shapes:
            value = state[name]
            target = value.dtype if name in self.preserve_buffers else dtype
            # Check *after* narrowing (on GPU when available to avoid thousands
            # of slow CPU BF16 OpenMP isfinite barriers on 7B-13B exports).
            detached = value.detach()
            if detached.is_cuda:
                cast = detached if detached.dtype == target else detached.to(dtype=target)
                if not bool(torch.isfinite(cast).all().item()):
                    raise ValueError(f"Non-finite {self.label} tensor (NaN/Inf): {name}")
                tensor = cast.cpu().contiguous()
            else:
                tensor = detached.cpu().to(dtype=target).contiguous()
                self.check_finite(name, tensor)
            if name in self.preserve_buffers:
                self.check_buffer(model, name, tensor)
            if name not in excluded:
                result[name] = tensor
        return result

    def open_checkpoint(
        self, files: ExitStack, path: Path, dtype: torch.dtype, opener: Callable,
    ) -> tuple[safe_open, dict[str, torch.Size], dict[str, str], int]:
        try:
            handle = files.enter_context(opener(path, "pt", device="cpu"))
        except SafetensorError as exc:
            raise ValueError(f"Invalid safetensors header in {path}: {exc}") from exc
        names = handle.keys()
        self.check_names(names)
        metadata = handle.metadata() or {}
        shapes = {}
        dtypes = {}
        for name in names:
            descriptor = handle.get_slice(name)
            actual = descriptor.get_dtype()
            allowed = self.allowed_dtypes(name, _DTYPE_CODES[dtype], metadata)
            if actual not in allowed:
                raise ValueError(f"{self.label} dtype mismatch for {name}: expected {sorted(allowed)}, got {actual}")
            shapes[name] = torch.Size(descriptor.get_shape())
            dtypes[name] = actual
        self.check_metadata(metadata, shapes)
        size = _verify_safetensors_layout(path, shapes, dtypes, metadata, self.label)
        return handle, shapes, metadata, size

    def verify(
        self, path: str | Path, *, expected_shapes: _Shapes | None, expected_dtype: torch.dtype,
        opener: Callable, reference_path: str | Path | None = None, check_finite: bool = False,
        compute_delta: bool = False, sample_names: Iterable[str] | None = None,
    ) -> dict[str, object]:
        _check_dtype(expected_dtype, self.label)
        if compute_delta and reference_path is None:
            raise ValueError("compute_delta requires reference_path")
        path = Path(path).expanduser()
        with ExitStack() as files:
            handle, shapes, metadata, size = self.open_checkpoint(files, path, expected_dtype, opener)
            reference = None
            ref_metadata = {}
            if expected_shapes is not None:
                _check_shapes(shapes, expected_shapes, self.label)
            if reference_path is not None:
                ref_path = Path(reference_path).expanduser()
                reference, ref_shapes, ref_metadata, _ = self.open_checkpoint(files, ref_path, expected_dtype, opener)
                _check_shapes(shapes, ref_shapes, self.label)
            if expected_shapes is None:
                self.check_reference_schema(shapes, metadata.keys() | ref_metadata.keys())
            report: dict[str, object] = {
                "path": str(path), "num_tensors": len(shapes), "num_bytes": size, "metadata": metadata,
            }
            if compute_delta and reference is not None:
                samples = self.sample_names(shapes) if sample_names is None else _names(sample_names)
                report.update(_compare_files(handle, reference, shapes, samples, self))
            elif check_finite:
                # CPU safetensors returns mmap views. Only the finite-check chunks
                # touch their pages and allocate a temporary mask.
                for name in shapes:
                    self.check_finite(name, handle.get_tensor(name))
        return report


def _compare_files(
    current: safe_open, reference: safe_open, shapes: Mapping[str, torch.Size],
    samples: Iterable[str], policy: _CheckpointPolicy,
) -> dict[str, object]:
    """Stream matching mmap views in bounded FP64 chunks, weighting RMS by element count."""
    by_name = {}
    total = peak = 0.0
    changed = count = 0
    for name, shape in shapes.items():
        squared, maximum = policy.delta(name, current.get_tensor(name), reference.get_tensor(name))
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


def _output_path(output_path: str | Path, verify: bool, readback_finite: bool, label: str) -> Path:
    if readback_finite and not verify:
        raise ValueError("readback_finite requires verify=True")
    path = Path(output_path).expanduser()
    if path.suffix.lower() != ".safetensors":
        raise ValueError(f"{label} full fine-tune output must end in .safetensors")
    return path


def _publish(
    state: dict[str, torch.Tensor], path: Path, tags: dict[str, str], *,
    writer: Callable, verifier: Callable | None, compute_sha256: bool, label: str,
) -> dict[str, object]:
    """Stage on the destination filesystem. Only publish a fully checked file."""
    shapes = {key: value.shape for key, value in state.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        writer(state, staged, metadata=tags)
        del state
        verification = digest = None
        if verifier is not None:
            verification = verifier(staged, shapes)
            if verification["metadata"] != tags:
                raise ValueError(f"{label} checkpoint metadata mismatch")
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


def collect_export_state_dict(
    model: _Model, *, dtype: torch.dtype = torch.bfloat16, expected_shapes: _Shapes | None = None,
    exclude_buffers: Iterable[str] = (), forbidden_prefixes: Iterable[str] = _DEFAULT_FORBIDDEN_PREFIXES,
) -> dict[str, torch.Tensor]:
    """Return dense contiguous CPU tensors. Pause updates while using shared CPU storage.

    Only named module buffers may be dropped. Check forbidden names before filtering.
    The expected schema may include the explicitly omitted buffers. Custom prefixes
    replace the default wrapper list. LoRA and quantization state are always forbidden.
    """
    return _CheckpointPolicy(forbidden_prefixes).collect(model, dtype, exclude_buffers, expected_shapes)


def verify_safetensors_header(
    path: str | Path, *, expected_shapes: _Shapes | None = None, expected_dtype: torch.dtype = torch.bfloat16,
    metadata: Mapping[str, object] | None = None, forbidden_prefixes: Iterable[str] = _DEFAULT_FORBIDDEN_PREFIXES,
    readback_finite: bool = False,
) -> dict[str, object]:
    """Verify descriptors and every byte span. Only readback_finite touches tensor payloads."""
    report = _CheckpointPolicy(forbidden_prefixes).verify(
        path, expected_shapes=expected_shapes, expected_dtype=expected_dtype, opener=safe_open,
        check_finite=readback_finite,
    )
    if metadata is not None and report["metadata"] != {str(k): str(v) for k, v in metadata.items()}:
        raise ValueError("Full FT checkpoint metadata mismatch")
    return report


def save_full_ft_safetensors(
    model: _Model, output_path: str | Path, *, dtype: torch.dtype = torch.bfloat16,
    metadata: Mapping[str, object] | None = None, expected_shapes: _Shapes | None = None,
    exclude_buffers: Iterable[str] = (), forbidden_prefixes: Iterable[str] = _DEFAULT_FORBIDDEN_PREFIXES,
    verify: bool = True, readback_finite: bool = False, compute_sha256: bool = False,
) -> dict[str, object]:
    """Publish atomically after finite checks on cast weights and optional header verification.

    By default no payload is reread. Finite readback and SHA-256 are independent
    opt-ins and each scans the staged data before replacing an existing file.
    """
    path = _output_path(output_path, verify, readback_finite, "Dense")
    tags = {str(k): str(v) for k, v in (metadata or {}).items()}
    prefixes = _names(forbidden_prefixes)

    def check(staged: Path, shapes: _Shapes) -> dict[str, object]:
        return verify_safetensors_header(
            staged, expected_shapes=shapes, expected_dtype=dtype, forbidden_prefixes=prefixes,
            readback_finite=readback_finite,
        )

    return _publish(
        collect_export_state_dict(
            model, dtype=dtype, expected_shapes=expected_shapes, exclude_buffers=exclude_buffers,
            forbidden_prefixes=prefixes,
        ),
        path, tags, writer=save_file, verifier=check if verify else None, compute_sha256=compute_sha256,
        label="Full FT",
    )


def compute_weight_delta_summary(
    path: str | Path, reference_path: str | Path, *, expected_shapes: _Shapes | None = None,
    expected_dtype: torch.dtype = torch.bfloat16, forbidden_prefixes: Iterable[str] = _DEFAULT_FORBIDDEN_PREFIXES,
    sample_names: Iterable[str] | None = None,
) -> dict[str, object]:
    """Compare two validated files. Reject non-finite operands and report element-weighted RMS."""
    return _CheckpointPolicy(forbidden_prefixes).verify(
        path, reference_path=reference_path, expected_shapes=expected_shapes, expected_dtype=expected_dtype,
        compute_delta=True, sample_names=sample_names, opener=safe_open,
    )


class WeightDeltaTracker:
    """Keep CPU-only snapshots of selected parameters, checking the budget before copying."""

    _policy = _CheckpointPolicy()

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

    def _select(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        parameters = dict(model.named_parameters())
        names = list(self.names)
        for prefix in self.prefixes:
            matches = [key for key in parameters if key.startswith(prefix)]
            if not prefix or not matches:
                raise ValueError(f"Invalid or unmatched {self._policy.label} parameter prefix: {prefix!r}")
            names.extend(matches)
        if not names:
            names = self._policy.sample_names(parameters)
        missing = set(names) - parameters.keys()
        if not names or missing:
            raise ValueError(f"Missing {self._policy.label} sample parameters: {sorted(missing)}")
        selected = {name: parameters[name].detach() for name in names}
        for name, value in selected.items():
            if value.is_meta or not value.is_floating_point():
                raise ValueError(f"Cannot sample {value.device}/{value.dtype} parameter: {name}")
        size = sum(value.nbytes for value in selected.values())
        if size > self.max_snapshot_bytes:
            raise ValueError(f"{self._policy.label} sample exceeds snapshot budget: {size} > {self.max_snapshot_bytes} bytes")
        return selected

    def capture(self, model: torch.nn.Module) -> None:
        """Replace the baseline only after every selected tensor passes validation."""
        snapshot = {}
        for name, value in self._select(model).items():
            tensor = value.to(device="cpu", copy=True, memory_format=torch.contiguous_format)
            self._policy.check_finite(name, tensor)
            snapshot[name] = tensor
        self._snapshot = snapshot

    def report(self, model: torch.nn.Module) -> dict[str, object]:
        """Measure changes since capture without advancing the baseline."""
        if not self._snapshot:
            raise RuntimeError("Call capture(model) before report(model)")
        selected = self._select(model)
        _check_shapes({name: value.shape for name, value in selected.items()}, self._snapshot, self._policy.label)
        peak = 0.0
        rms = {}
        zeros = []
        for name, value in selected.items():
            baseline = self._snapshot[name]
            if value.dtype != baseline.dtype:
                raise ValueError(f"{self._policy.label} sample dtype changed for {name}")
            squared, maximum = self._policy.delta(name, value.cpu().contiguous(), baseline)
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
