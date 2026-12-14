"""Resolve adapter identity without loading the base model."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Mapping

from library.models.family_registry import MODEL_FAMILY_REGISTRY, normalize_registered_family


_LAYER = re.compile(
    r"(llm_adapter_blocks|noise_refiner|context_refiner|transformer_blocks|blocks|layers)_(\d{1,9})_(.+)"
)


@dataclass(frozen=True)
class Topology:
    family: str = "unknown"
    architecture: str = "unknown"
    depth: int | None = None

    @property
    def heuristic_supported(self) -> bool:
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
    if "transformer_blocks" in containers:
        return "qwen_image_2_1"
    if containers & {"noise_refiner", "context_refiner"}:
        return "z_image"
    if "llm_adapter_blocks" in containers:
        return "anima"
    for container, _, component in (match.groups() for match in matches):
        if container == "blocks":
            if component.startswith(("mlp_layer", "self_attn_", "cross_attn_")):
                return "anima"
            if component.startswith(("mlp_gate", "mlp_up", "mlp_down", "attn_wq", "attn_wk", "attn_wv", "attn_wo")):
                return "krea2_raw"
        if container == "layers":
            if component.startswith(("proj_q", "proj_k", "proj_v", "proj_o")):
                return "moss_image"
            if component.startswith(("attention_to_", "feed_forward_w")):
                return "z_image"
    return "unknown"


def resolve_topology(metadata: Mapping[str, str], keys: Iterable[str]) -> Topology:
    names = {_normalize_component(key.split(".", 1)[0]) for key in keys}
    matches = [match for name in sorted(names) if (match := _LAYER.fullmatch(name))]
    stamp = metadata.get("ss_model_family", "").strip()
    architecture = metadata.get("modelspec.architecture") or metadata.get("ss_anima_arch", "")
    declared = metadata.get("ss_anima_num_blocks", "").strip()
    family = registered_family(stamp) if stamp else architecture_family(architecture)
    base_model = metadata.get("ss_base_model_version", "")
    if family == "unknown":
        family = architecture_family(base_model)
    if not stamp and family == "unknown":
        if declared or metadata.get("ss_anima_arch") or base_model.strip().lower() == "anima":
            family = "anima"
        elif not architecture:
            family = _infer_family(matches)
    spec = MODEL_FAMILY_REGISTRY.get(family)
    if not spec:
        return Topology(family, architecture or family)
    topology = spec.topology
    last = max((int(match[2]) for match in matches if match[1] == topology.block_container), default=-1)
    depth = topology.default_num_blocks
    if family == "anima":
        if declared:
            depth = int(declared) if declared in {"28", "40"} else None
        elif last >= depth or re.search(r"(?:^|\D)40(?:\D|$)", architecture):
            depth = 40
    if depth is not None and (depth not in topology.known_num_blocks or last >= depth):
        depth = None
    return Topology(family, architecture or family, depth)


def parse_layer_name(name: str, topology: Topology | None = None) -> dict[str, Any]:
    topology = topology or resolve_topology({}, [name])
    spec = MODEL_FAMILY_REGISTRY.get(topology.family)
    component = _normalize_component(name)
    match = _LAYER.fullmatch(component)
    branch, block, refiner_block = "other", None, None
    if match:
        container, index, part = match.groups()
        if container == "llm_adapter_blocks":
            branch, block, component = "llm_adapter", int(index), part
        elif container.endswith("_refiner"):
            branch, refiner_block, component = "refiner", int(index), f"{container}_{part}"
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
