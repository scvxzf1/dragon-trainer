"""Resolve adapter identity without loading the base model."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Mapping

from library.models.capability_specs import TopologyCapabilitySpec
from library.models.family_registry import MODEL_FAMILY_REGISTRY, normalize_registered_family


@dataclass(frozen=True)
class _ContainerSignature:
    family: str
    auxiliary_branch: str | None = None


# Unique containers win in this order, even when the file also has shared containers.
_CONTAINER_SIGNATURES = {
    "transformer_blocks": _ContainerSignature("qwen_image_2_1"),
    "noise_refiner": _ContainerSignature("z_image", "refiner"),
    "context_refiner": _ContainerSignature("z_image", "refiner"),
    "llm_adapter_blocks": _ContainerSignature("anima", "llm_adapter"),
}
_COMPONENT_SIGNATURES = {
    "blocks": {
        "anima": ("mlp_layer", "self_attn_", "cross_attn_"),
        "krea2_raw": ("mlp_gate", "mlp_up", "mlp_down", "attn_wq", "attn_wk", "attn_wv", "attn_wo"),
    },
    "layers": {
        "moss_image": ("proj_q", "proj_k", "proj_v", "proj_o"),
        "z_image": ("attention_to_", "feed_forward_w"),
    },
}
_DEPTH_FIELDS = {"anima": "ss_anima_num_blocks"}
_LAYER = re.compile(
    r"(" + "|".join(map(re.escape, (*_CONTAINER_SIGNATURES, *_COMPONENT_SIGNATURES))) + r")_(\d{1,9})_(.+)"
)


@dataclass(frozen=True)
class Topology:
    family: str = "unknown"
    architecture: str = "unknown"
    depth: int | None = None

    @property
    def heuristic_supported(self) -> bool:
        # The scoring windows in layers.py are calibrated only for this layout.
        return self.family == "anima" and self.depth == 28


def _normalize_component(component: str) -> str:
    value = component.strip("_")
    for prefix in ("lora_unet_", "unet_", "lora_transformer_", "diffusion_model_"):
        value = value.removeprefix(prefix)
    return value or "unknown"


def registered_family(value: str) -> str:
    try:
        return normalize_registered_family(value, allow_aliases=True)
    except ValueError:
        return "unknown"


def architecture_family(value: str) -> str:
    base = re.sub(r"[ .-]+", "_", value.lower().split("/")[0])
    base = re.sub(r"^krea_2", "krea2", base)
    for spec in MODEL_FAMILY_REGISTRY.values():
        if any(base == alias or base.startswith(alias + "_") for alias in spec.aliases):
            return spec.name
    return "unknown"


def _infer_family(matches: list[re.Match[str]]) -> str:
    containers = {match[1] for match in matches}
    for container, signature in _CONTAINER_SIGNATURES.items():
        if container in containers:
            return signature.family
    for match in matches:
        container, _, component = match.groups()
        for family, prefixes in _COMPONENT_SIGNATURES.get(container, {}).items():
            if component.startswith(prefixes):
                return family
    return "unknown"


def _resolve_depth(
    topology: TopologyCapabilitySpec, declared: str, architecture: str, last: int
) -> int | None:
    known = topology.known_num_blocks
    if declared:
        # A malformed or contradicted stamp must not fall back to a guessed depth.
        return next((size for size in known if str(size) == declared and last < size), None)
    depth = topology.default_num_blocks
    for size in sorted(known):
        if size > depth and (last >= depth or re.search(rf"(?<!\d){size}(?!\d)", architecture)):
            depth = size
    return depth if depth in known and last < depth else None


def resolve_topology(metadata: Mapping[str, str], keys: Iterable[str]) -> Topology:
    names = {_normalize_component(key.split(".", 1)[0]) for key in keys}
    matches = [match for name in sorted(names) if (match := _LAYER.fullmatch(name))]
    stamp = metadata.get("ss_model_family", "").strip()
    architecture = metadata.get("modelspec.architecture") or metadata.get("ss_anima_arch", "")
    declared = {name: metadata.get(key, "").strip() for name, key in _DEPTH_FIELDS.items()}
    family = registered_family(stamp) if stamp else architecture_family(architecture)
    base_model = metadata.get("ss_base_model_version", "")
    if family == "unknown":
        family = architecture_family(base_model)
    if not stamp and family == "unknown":
        if declared["anima"] or metadata.get("ss_anima_arch") or base_model.strip().lower() == "anima":
            family = "anima"
        elif not architecture:
            family = _infer_family(matches)
    spec = MODEL_FAMILY_REGISTRY.get(family)
    if not spec:
        return Topology(family, architecture or family)
    topology = spec.topology
    last = max((int(match[2]) for match in matches if match[1] == topology.block_container), default=-1)
    depth = _resolve_depth(topology, declared.get(family, ""), architecture, last)
    return Topology(family, architecture or family, depth)


def parse_layer_name(name: str, topology: Topology | None = None) -> dict[str, Any]:
    topology = topology or resolve_topology({}, [name])
    spec = MODEL_FAMILY_REGISTRY.get(topology.family)
    component = _normalize_component(name)
    match = _LAYER.fullmatch(component)
    branch, block, refiner_block = "other", None, None
    if match:
        container, index, part = match.groups()
        signature = _CONTAINER_SIGNATURES.get(container)
        if signature and signature.auxiliary_branch:
            branch = signature.auxiliary_branch
            if branch == "refiner":
                refiner_block, component = int(index), f"{container}_{part}"
            else:
                block, component = int(index), part
        elif not spec or container == spec.topology.block_container:
            branch, block, component = "main", int(index), part
    return {
        "family": topology.family,
        "architecture": topology.architecture,
        "original_key": name,
        "branch": branch,
        "block": block,
        "refiner_block": refiner_block,
        "block_label": str(block) if block is not None else "其他",
        "component": component,
        "component_label": component,
    }
