"""Resolve adapter identity without loading the base model."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Mapping

from library.models.capability_specs import TopologyCapabilitySpec
from library.models.family_registry import MODEL_FAMILY_REGISTRY, normalize_registered_family


@dataclass(frozen=True)
class TopologyMatchRule:
    depth_field: str | None = None
    legacy_arch_keys: tuple[str, ...] = ()
    legacy_base_names: tuple[str, ...] = ()
    container_signatures: tuple[tuple[str, str | None], ...] = ()
    component_prefixes: tuple[str, ...] = ()


# Unique containers win in declaration order. Shared containers use sorted layer names first.
_FAMILY_TOPOLOGY_RULES = {
    "qwen_image_2_1": TopologyMatchRule(container_signatures=(("transformer_blocks", None),)),
    "moss_image": TopologyMatchRule(component_prefixes=("proj_q", "proj_k", "proj_v", "proj_o")),
    "z_image": TopologyMatchRule(
        container_signatures=(("noise_refiner", "refiner"), ("context_refiner", "refiner")),
        component_prefixes=("attention_to_", "feed_forward_w"),
    ),
    "anima": TopologyMatchRule(
        depth_field="ss_anima_num_blocks",
        legacy_arch_keys=("ss_anima_arch",),
        legacy_base_names=("anima",),
        container_signatures=(("llm_adapter_blocks", "llm_adapter"),),
        component_prefixes=("mlp_layer", "self_attn_", "cross_attn_"),
    ),
    "krea2_raw": TopologyMatchRule(
        component_prefixes=("mlp_gate", "mlp_up", "mlp_down", "attn_wq", "attn_wk", "attn_wv", "attn_wo"),
    ),
}
# The scoring windows in layers.py are calibrated only for these layouts.
_HEURISTIC_SUPPORTED_LAYOUTS = frozenset({("anima", 28)})


@dataclass(frozen=True)
class _ContainerSignature:
    family: str
    auxiliary_branch: str | None = None


def _index_signatures():
    containers: dict[str, _ContainerSignature] = {}
    components: dict[str, dict[str, tuple[str, ...]]] = {}
    for family, rule in _FAMILY_TOPOLOGY_RULES.items():
        spec = MODEL_FAMILY_REGISTRY.get(family)
        if spec is None:
            raise ValueError(f"Unregistered topology signature family: {family}")
        for container, branch in rule.container_signatures:
            containers[container] = _ContainerSignature(family, branch)
        if rule.component_prefixes:
            components.setdefault(spec.topology.block_container, {})[family] = rule.component_prefixes
    # Keep shared containers in lexical order without reordering their family prefixes.
    return containers, dict(sorted(components.items()))


_CONTAINER_SIGNATURES, _COMPONENT_SIGNATURES = _index_signatures()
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
        return (self.family, self.depth) in _HEURISTIC_SUPPORTED_LAYOUTS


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


def _legacy_architecture(metadata: Mapping[str, str]) -> tuple[str, str]:
    for family, rule in _FAMILY_TOPOLOGY_RULES.items():
        for key in rule.legacy_arch_keys:
            if value := metadata.get(key):
                return family, value
    return "unknown", ""


def resolve_topology(metadata: Mapping[str, str], keys: Iterable[str]) -> Topology:
    names = {_normalize_component(key.split(".", 1)[0]) for key in keys}
    matches = [match for name in sorted(names) if (match := _LAYER.fullmatch(name))]
    stamp = metadata.get("ss_model_family", "").strip()
    legacy_family, legacy_arch = _legacy_architecture(metadata)
    architecture = metadata.get("modelspec.architecture") or legacy_arch
    declared = {
        name: metadata.get(rule.depth_field, "").strip()
        for name, rule in _FAMILY_TOPOLOGY_RULES.items()
        if rule.depth_field
    }
    family = registered_family(stamp) if stamp else architecture_family(architecture)
    base_model = metadata.get("ss_base_model_version", "")
    if family == "unknown":
        family = architecture_family(base_model)
    if not stamp and family == "unknown":
        base_name = base_model.strip().lower()
        for name, rule in _FAMILY_TOPOLOGY_RULES.items():
            if declared.get(name) or name == legacy_family or base_name in rule.legacy_base_names:
                family = name
                break
        if family == "unknown" and not architecture:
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
