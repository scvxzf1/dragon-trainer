"""Calibrate independent floating-point units against an FP32 reference.

This is a local numerical gate, not a claim about end-to-end training quality.
Use representative real activations and validate the assembled model separately.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

import torch
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten


@dataclass(frozen=True)
class Tolerances:
    output_relative_l2: float = 0.01
    gradient_relative_l2: float = 0.02
    gradient_cosine: float = 0.999

    def __post_init__(self):
        values = asdict(self)
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("Numerical tolerances must be finite")
        if min(self.output_relative_l2, self.gradient_relative_l2) < 0:
            raise ValueError("Relative error tolerances cannot be negative")
        if not -1 <= self.gradient_cosine <= 1:
            raise ValueError("Cosine threshold must be in [-1, 1]")


def floating_tree(value, *, device, dtype):
    def convert(item):
        if not isinstance(item, torch.Tensor):
            return item
        return item.to(device=device, dtype=dtype if item.is_floating_point() else item.dtype)

    return tree_map(convert, value)


def vector_metrics(pairs):
    """Compare FP32 vectors with FP64 reductions and exact zero-norm semantics."""
    ref_square = actual_square = delta_square = dot = 0.0
    for reference, candidate in pairs:
        ref, actual = reference.double(), candidate.double()
        if not torch.isfinite(ref).all() or not torch.isfinite(actual).all():
            return {"finite": False, "relative_l2": None, "absolute_l2": None,
                    "reference_l2": None, "cosine": None}
        ref_square += float(ref.square().sum())
        actual_square += float(actual.square().sum())
        delta_square += float((actual - ref).square().sum())
        dot += float((ref * actual).sum())
    reference_l2, actual_l2 = math.sqrt(ref_square), math.sqrt(actual_square)
    absolute_l2 = math.sqrt(delta_square)
    if reference_l2 == 0:
        relative_l2 = 0.0 if actual_l2 == 0 else None
        cosine = 1.0 if actual_l2 == 0 else 0.0
    else:
        relative_l2 = absolute_l2 / reference_l2
        cosine = 0.0 if actual_l2 == 0 else dot / (reference_l2 * actual_l2)
    metrics = {"finite": True, "relative_l2": relative_l2,
               "absolute_l2": absolute_l2, "reference_l2": reference_l2,
               "cosine": max(-1.0, min(1.0, cosine))}
    if relative_l2 is None:
        metrics["relative_l2_undefined_reason"] = "zero_reference_nonzero_candidate"
    return metrics


def _measure(reference, candidate):
    if len(reference) != len(candidate):
        raise ValueError("Precision candidate changed the output/gradient structure")
    errors, cosines, absolute_errors, reference_norms = [], [], [], []
    undefined_relative_l2 = False
    for ref, actual in zip(reference, candidate, strict=True):
        if ref.shape != actual.shape:
            raise ValueError("Precision candidate changed tensor shapes")
        metrics = vector_metrics([(ref, actual)])
        if not metrics["finite"]:
            return metrics
        if metrics["relative_l2"] is None:
            undefined_relative_l2 = True
        else:
            errors.append(metrics["relative_l2"])
        cosines.append(metrics["cosine"])
        absolute_errors.append(metrics["absolute_l2"])
        reference_norms.append(metrics["reference_l2"])
    result = {"finite": True, "relative_l2": None if undefined_relative_l2 else max(errors, default=0.0),
              "absolute_l2": max(absolute_errors, default=0.0),
              "reference_l2": max(reference_norms, default=0.0),
              "cosine": min(cosines, default=1.0)}
    if undefined_relative_l2:
        result["relative_l2_undefined_reason"] = "zero_reference_nonzero_candidate"
    return result


def _prepare_inputs(args, kwargs, *, device, dtype, preserved):
    leaves, spec = tree_flatten((args, kwargs))
    if any(i < 0 or i >= len(leaves) for i in preserved):
        raise ValueError("Preserved input index outside flattened input tree")
    converted, targets, aliases, policies = [], [], {}, {}
    for index, value in enumerate(leaves):
        if not isinstance(value, torch.Tensor):
            converted.append(value)
            continue
        key = id(value)
        policy = index in preserved
        if key in policies and policies[key] != policy:
            raise ValueError("Aliased input has conflicting preserved precision policies")
        policies[key] = policy
        if key not in aliases:
            differentiable = value.is_floating_point() and index not in preserved
            target_dtype = dtype if differentiable else value.dtype
            tensor = value.detach().to(device=device, dtype=target_dtype).clone()
            if differentiable:
                tensor.requires_grad_(True)
                targets.append(tensor)
            aliases[key] = tensor
        converted.append(aliases[key])
    return tree_unflatten(converted, spec), targets


def _evaluate(module, args, kwargs, *, device, dtype, seed, preserved):
    cuda = torch.device(device).type == "cuda"
    index = torch.device(device).index
    devices = [torch.cuda.current_device() if index is None else index] if cuda else []
    with torch.random.fork_rng(devices=devices), torch.enable_grad():
        torch.random.default_generator.manual_seed(seed)
        if cuda:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(seed)
        unit = copy.deepcopy(module).to(device=device, dtype=dtype)
        (args, kwargs), targets = _prepare_inputs(
            args, kwargs, device=device, dtype=dtype, preserved=preserved,
        )
        targets += [p for p in unit.parameters() if p.requires_grad]
        cotangent_rng = torch.Generator(device="cpu").manual_seed(seed)
        with torch.autocast(torch.device(device).type, enabled=False):
            output = unit(*args, **kwargs)
        output_leaves, _ = tree_flatten(output)
        outputs = [x for x in output_leaves if isinstance(x, torch.Tensor) and x.is_floating_point()]
        if not outputs or not targets:
            raise ValueError("Calibration requires floating outputs and differentiable inputs/parameters")
        terms = []
        for value in outputs:
            if value.requires_grad:
                cotangent = torch.randn(value.shape, generator=cotangent_rng).to(device)
                terms.append((value.float() * cotangent).sum() / math.sqrt(value.numel()))
        if not terms:
            raise ValueError("Calibration outputs are disconnected from autograd")
        gradients = torch.autograd.grad(sum(terms), targets, allow_unused=True)
    return ([x.detach().float().cpu() for x in outputs],
            [torch.zeros_like(t, device="cpu", dtype=torch.float32) if g is None
             else g.detach().float().cpu() for t, g in zip(targets, gradients, strict=True)])


def calibrate_unit(module, cases, *, device, candidate="fp16", tolerances=None,
                   preserve_input_indices=()):
    """Cases are (positional_args, keyword_args); the caller's module is untouched.

    Preserved flattened input indices (e.g. RoPE frequencies) retain their original
    dtype and are excluded from input-gradient scoring. OOM is propagated to the
    memory planner, never misclassified as
    numerical sensitivity. Reference errors also fail closed. An FP32 candidate
    only checks reference finiteness; it does not test a low-precision alternative.
    """
    limits = tolerances or Tolerances()
    if candidate not in ("fp16", "bf16", "fp32"):
        raise ValueError("Candidate must be fp16, bf16 or fp32")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[candidate]
    evidence = []
    for index, (args, kwargs) in enumerate(cases):
        reference = _evaluate(module, args, kwargs, device=device, dtype=torch.float32,
                              seed=index, preserved=preserve_input_indices)
        if not all(torch.isfinite(t).all() for group in reference for t in group):
            raise ValueError("Nonfinite FP32 reference; calibration cannot establish safety")
        trial = reference if candidate == "fp32" else _evaluate(
            module, args, kwargs, device=device, dtype=dtype,
            seed=index, preserved=preserve_input_indices)
        output, gradient = [_measure(a, b) for a, b in zip(reference, trial, strict=True)]
        safe = (output["finite"] and gradient["finite"]
                and output["relative_l2"] is not None
                and gradient["relative_l2"] is not None
                and output["relative_l2"] <= limits.output_relative_l2
                and gradient["relative_l2"] <= limits.gradient_relative_l2
                and gradient["cosine"] >= limits.gradient_cosine)
        evidence.append({"case": index, "safe": safe, "output": output, "gradient": gradient})
    if not evidence:
        raise ValueError("At least one calibration case is required")
    return {"selected": candidate if all(e["safe"] for e in evidence) else "fp32",
            "candidate": candidate, "tolerances": asdict(limits), "cases": evidence,
            "low_precision_tested": candidate != "fp32",
            "validation_scope": ("fp32_reference_finiteness_only" if candidate == "fp32"
                                 else "local_precision_comparison"),
            "preserve_input_indices": list(preserve_input_indices)}


def preferred_candidate(capability: tuple[int, int]) -> str:
    """Default policy, not kernel compatibility or numerical certification."""
    if (not isinstance(capability, (tuple, list)) or len(capability) != 2
            or any(type(value) is not int for value in capability)
            or capability[0] < 1 or not 0 <= capability[1] <= 9):
        raise ValueError("Expected a valid CUDA compute capability")
    major, minor = capability
    if major >= 8:
        return "bf16"
    if major == 7 or (major, minor) == (6, 0):
        return "fp16"
    return "fp32"


def preferred_probe_precision(capability: tuple[int, int]) -> str:
    """Translate the shared hardware policy to existing DiT worker modes."""
    return {"bf16": "bf16", "fp16": "fp16-islands", "fp32": "fp32-reference"}[
        preferred_candidate(capability)]


def resolve_adaptive_precision(args, *, get_capability=None) -> str:
    """Resolve ``adaptive_precision=auto`` into a concrete execution mode.

    The requested value remains ``auto`` for metadata/UI purposes; the
    concrete mode is stored separately so a frozen OOM worker reproduces the
    exact parent decision.  Explicit modes are left untouched.
    """
    from .training_config import _RESOLVED_MODES, _family_spec, _require_adaptive_mode

    requested = str(getattr(args, "adaptive_precision", "off") or "off").strip().lower()
    if requested != "auto" and requested not in _RESOLVED_MODES:
        return requested
    spec = _family_spec(getattr(args, "model_family", None))
    _require_adaptive_mode(spec, requested)
    if requested != "auto":
        return requested
    cached_mode = getattr(args, "adaptive_resolved_mode", None)
    cached_candidate = getattr(args, "adaptive_candidate", None)
    if cached_mode in _RESOLVED_MODES and cached_candidate in {"bf16", "fp16", "fp32"}:
        # The parent may call this helper again while entering the supervisor.
        # A resolved request is now a frozen decision; do not probe hardware a
        # second time and risk a different device/backend identity.
        mode, candidate = cached_mode, cached_candidate
    else:
        capability = get_capability
        if capability is None:
            if not torch.cuda.is_available():
                capability = None
            else:
                try:
                    capability = torch.cuda.get_device_capability()
                except Exception as exc:
                    raise RuntimeError(
                        "Unable to determine CUDA compute capability for adaptive precision"
                    ) from exc
        elif callable(capability):
            try:
                capability = capability()
            except Exception as exc:
                raise RuntimeError(
                    "Unable to determine CUDA compute capability for adaptive precision"
                ) from exc
        if capability is None:
            mixed = str(getattr(args, "mixed_precision", "bf16") or "bf16").strip().lower()
            candidate = {"bf16": "bf16", "fp16": "fp16", "no": "fp32"}.get(mixed, "fp32")
        else:
            from library.runtime.device_backend import (
                device_supports_native_bf16,
                is_rocm_backend,
            )

            if get_capability is None and is_rocm_backend():
                candidate = "bf16" if device_supports_native_bf16() else "fp16"
            else:
                candidate = preferred_candidate(tuple(capability))
        mode = spec.adaptive_runtime.auto_fp16_mode if candidate == "fp16" else candidate
    _require_adaptive_mode(spec, mode)
    args.adaptive_resolved_mode = mode
    args.adaptive_candidate = candidate
    args.mixed_precision = {"bf16": "bf16", "native_fp16": "fp16", "fp16_fp32": "fp16", "fp32": "no"}[mode]
    if mode == "native_fp16":
        args.attn_mode = "torch"
        args.adaptive_resolution_reason = (
            f"{spec.display_name} FP16 candidate uses native AMP with torch attention; "
            "hardware routing is not numerical or training-quality certification"
        )
    if mode == "fp16_fp32" and getattr(args, "block_swap_restore_mode", None) in {None, "slab"}:
        args.block_swap_restore_mode = "foreach"
    if mode in {"fp16_fp32", "fp32"} and spec.adaptive_runtime.auto_fp16_mode == "fp16_fp32":
        # Their validated pre-Ampere paths use native SDPA; Flash is BF16-only
        # for Z-Image and the Krea mixed contract intentionally avoids it.
        args.attn_mode = "torch"
    elif mode == "fp32":
        # Native torch SDPA is the portable reference path on pre-SM70 GPUs.
        args.attn_mode = "torch"
    return mode
