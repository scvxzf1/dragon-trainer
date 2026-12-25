"""Exact main-block MLP, all-linear, and AQLoRA candidate policies."""
from __future__ import annotations

from collections.abc import Iterator, Mapping

from library.models.family_registry import (
    MODEL_FAMILY_REGISTRY,
    ModelFamilyHandlerError,
    dispatch_model_family,
)

POLICY = 'main-mlp-nf4-v1'
ALL_LINEAR_POLICY = 'all-linear-nf4-v1'
ANIMA_SELECTIVE_POLICY = 'anima-selective-mlp-nf4-v1'
AQLORA_POLICY = 'aqlora-nf4-v1'


class _RegistryMixedNf4Families(Mapping[str, tuple[str, str, tuple[str, ...]]]):
    def _items(self) -> dict[str, tuple[str, str, tuple[str, ...]]]:
        return {
            name: (
                spec.topology.block_container,
                spec.topology.mixed_nf4_mlp_spec[0],
                spec.topology.mixed_nf4_mlp_spec[1],
            )
            for name, spec in MODEL_FAMILY_REGISTRY.items()
            if spec.topology.mixed_nf4_mlp_spec is not None
        }

    def __getitem__(self, key: str) -> tuple[str, str, tuple[str, ...]]:
        return self._items()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items())

    def __len__(self) -> int:
        return len(self._items())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return self._items() == dict(other)
        return NotImplemented


FAMILIES: Mapping[str, tuple[str, str, tuple[str, ...]]] = _RegistryMixedNf4Families()


def _in_main_blocks(path: str, root: str) -> bool:
    return path.startswith(f"{root}.")


def static_mlp_spec(family: str) -> tuple[str, tuple[str, ...]] | None:
    """Projection paths for the static planner, independent of NF4 runtime support."""
    spec = MODEL_FAMILY_REGISTRY.get(family)
    if spec is not None and spec.topology.mixed_nf4_mlp_spec is not None:
        return spec.topology.mixed_nf4_mlp_spec
    return {"moss_image": ("proj", ("ffn_up_gate", "ffn_down"))}.get(family)


def _extra_mlp_paths(family: str) -> tuple[str, ...]:
    try:
        return dispatch_model_family(
            family,
            operation="static quantization extra MLP paths",
            handlers={
                "anima": (),
                "krea2_raw": (),
                "z_image": (),
                "qwen_image_2_1": ("img_mlp.gate_up",),
                "moss_image": (),
            },
        )
    except ValueError as exc:
        raise ModelFamilyHandlerError(str(exc)) from exc


def static_scope_candidates(paths, family: str, scope: str) -> tuple[str, ...]:
    extra_mlp_paths = _extra_mlp_paths(family)
    if scope == "all-linear":
        return tuple(sorted(paths))
    if scope not in ("main-blocks", "main-mlp"):
        raise ValueError(f"Unsupported static scope: {scope!r}")
    spec = MODEL_FAMILY_REGISTRY.get(family)
    if spec is None:
        raise ValueError(f"No main-block topology for {family!r}")
    root = spec.topology.block_container
    mlp = static_mlp_spec(family)
    if scope == "main-mlp" and mlp is None:
        raise ValueError(f"No main-MLP topology for {family!r}")
    mlp_paths = {f"{mlp[0]}.{name}" for name in mlp[1]} if mlp is not None else set()
    mlp_paths.update(extra_mlp_paths)

    candidates = []
    for path in paths:
        if not _in_main_blocks(path, root):
            continue
        parts = path.split(".", 2)
        if len(parts) != 3 or not parts[1].isascii() or not parts[1].isdecimal():
            continue
        if scope == "main-blocks" or parts[2] in mlp_paths:
            candidates.append(path)
    return tuple(sorted(candidates))


def policy_paths(family, count, policy=POLICY):
    if family not in FAMILIES or type(count) is not int or count <= 0:
        raise ValueError('Unsupported mixed NF4 family or empty main blocks')
    root, mlp, names = FAMILIES[family]
    if policy not in (POLICY, ANIMA_SELECTIVE_POLICY):
        raise ValueError('Unsupported mixed NF4 policy')
    if policy == ANIMA_SELECTIVE_POLICY and family != 'anima':
        raise ValueError('Anima selective NF4 policy is supported only for anima')
    paths = [f'{root}.{i}.{mlp}.{name}' for i in range(count) for name in names]
    if policy == ANIMA_SELECTIVE_POLICY and count == 28:
        paths = [path for path in paths if not (
            path.endswith('.layer1') and 14 <= int(path.split('.')[1]) <= 20
        )]
    return paths


def model_linear_paths(model):
    """Return every ordinary Linear path for the Qwen Image 2.1 transformer."""
    import torch

    paths = []
    for name, module in model.named_modules():
        if not name or type(module) is not torch.nn.Linear:
            continue
        if 'forward' in module.__dict__ or hasattr(module, 'quant_state'):
            raise ValueError(f'Model already has packed weights or adapter: {name}')
        if module.in_features % 64 or module.out_features % 64:
            raise ValueError(f'NF4 dimensions must be divisible by 64: {name}')
        paths.append(name)
    if not paths:
        raise ValueError('Qwen Image 2.1 model has no ordinary Linear modules')
    return sorted(paths)


def model_paths(model, family, policy=POLICY):
    import torch

    if family not in FAMILIES:
        raise ValueError('Unsupported mixed NF4 family')
    if policy == ALL_LINEAR_POLICY:
        spec = MODEL_FAMILY_REGISTRY.get(family)
        if spec is None or not spec.topology.supports_all_linear_nf4:
            raise ValueError('All-linear NF4 policy is supported only for qwen_image_2_1')
        paths = model_linear_paths(model)
        from bitsandbytes.nn import Linear4bit, Params4bit
        for name, module in model.named_modules():
            if (isinstance(module, Linear4bit) or isinstance(getattr(module, 'weight', None), Params4bit)
                    or 'forward' in module.__dict__ or hasattr(module, 'lora_down')
                    or hasattr(module, 'lora_up')):
                raise ValueError(f'Model already has packed weights or adapter: {name}')
        return paths
    if policy == ANIMA_SELECTIVE_POLICY:
        if family != 'anima':
            raise ValueError('Anima selective NF4 policy is supported only for anima')
    elif policy != POLICY:
        raise ValueError('Unsupported mixed NF4 policy')
    root = FAMILIES[family][0]
    blocks = getattr(model, root, None)
    if not isinstance(blocks, (torch.nn.ModuleList, torch.nn.Sequential)):
        raise ValueError('Expected complete main block collection')
    paths = policy_paths(family, len(blocks), policy)
    for path in paths:
        try:
            linear = model.get_submodule(path)
        except AttributeError as exc:
            raise ValueError(f'Missing policy module: {path}') from exc
        if type(linear) is not torch.nn.Linear or 'forward' in linear.__dict__:
            raise ValueError(f'Policy target must be ordinary unpatched Linear: {path}')
        if linear.in_features % 64 or linear.out_features % 64:
            raise ValueError(f'NF4 dimensions must be divisible by 64: {path}')
    from bitsandbytes.nn import Linear4bit, Params4bit
    for name, module in model.named_modules():
        if (isinstance(module, Linear4bit) or isinstance(getattr(module, 'weight', None), Params4bit)
                or 'forward' in module.__dict__ or hasattr(module, 'quant_state')
                or hasattr(module, 'lora_down') or hasattr(module, 'lora_up')):
            raise ValueError(f'Model already has packed weights or adapter: {name}')
    return paths


def aqlora_candidate_paths(model, family, scope='main-blocks'):
    """Return sorted ordinary BF16 Linear paths eligible for AQLoRA ranking."""
    import torch
    from .aqlora import aqlora_allowed_scopes

    if family not in FAMILIES:
        raise ValueError('Unsupported mixed NF4 family')
    if scope not in aqlora_allowed_scopes(family):
        raise ValueError(f'Unsupported AQLoRA scope for {family}: {scope}')
    from bitsandbytes.nn import Linear4bit, Params4bit
    for name, module in model.named_modules():
        if (isinstance(module, Linear4bit) or isinstance(getattr(module, 'weight', None), Params4bit)
                or 'forward' in module.__dict__ or hasattr(module, 'quant_state')
                or hasattr(module, 'lora_down') or hasattr(module, 'lora_up')):
            raise ValueError(f'Model already has packed weights or adapter: {name}')
    root = FAMILIES[family][0]
    if scope == 'main-mlp':
        blocks = getattr(model, root, None)
        if not isinstance(blocks, (torch.nn.ModuleList, torch.nn.Sequential)):
            raise ValueError('Expected complete main block collection')
        paths = sorted(policy_paths(family, len(blocks), POLICY))
        for path in paths:
            try:
                linear = model.get_submodule(path)
            except AttributeError as exc:
                raise ValueError(f'Missing policy module: {path}') from exc
            if type(linear) is not torch.nn.Linear or 'forward' in linear.__dict__:
                raise ValueError(f'Policy target must be ordinary unpatched Linear: {path}')
            if linear.in_features % 64 or linear.out_features % 64:
                raise ValueError(f'NF4 dimensions must be divisible by 64: {path}')
        return paths
    paths = []
    eligible_parameters = set()
    for name, parameter in model.named_parameters():
        if (name.endswith('.weight') and len(parameter.shape) == 2
                and parameter.dtype == torch.bfloat16
                and all(int(dim) % 64 == 0 for dim in parameter.shape)
                and (scope != 'main-blocks' or _in_main_blocks(name, root))):
            eligible_parameters.add(name[:-7])
    for name, module in model.named_modules():
        if not name or type(module) is not torch.nn.Linear:
            continue
        if scope == 'main-blocks' and not _in_main_blocks(name, root):
            continue
        if module.in_features % 64 or module.out_features % 64:
            continue
        paths.append(name)
    non_linear_eligible = eligible_parameters - set(paths)
    if non_linear_eligible:
        raise ValueError(f'AQLoRA candidate inventory includes eligible non-Linear parameters: {sorted(non_linear_eligible)}')
    if not paths:
        raise ValueError(f'{family} model has no mod-64 eligible ordinary Linear modules for scope={scope}')
    return sorted(paths)


def qtip_candidate_paths(model, family: str, scope: str = "main-blocks") -> list[str]:
    """Return sorted ordinary BF16 Linear paths eligible for QTIP 1MAD AQLoRA scoring."""
    import torch
    from .aqlora import AQLORA_SCOPES, aqlora_allowed_scopes

    if family not in MODEL_FAMILY_REGISTRY:
        raise ValueError(f"Unsupported QTIP family: {family!r}")
    if scope not in AQLORA_SCOPES:
        raise ValueError(f"Unsupported QTIP AQLoRA scope: {scope!r}")
    allowed_scopes = aqlora_allowed_scopes(family)
    if allowed_scopes and scope not in allowed_scopes:
        raise ValueError(f"Unsupported AQLoRA scope for {family}: {scope}")
    for name, module in model.named_modules():
        if (
            "forward" in module.__dict__
            or hasattr(module, "packed_codes")
            or hasattr(module, "scales")
            or hasattr(module, "quant_state")
            or hasattr(module, "lora_down")
            or hasattr(module, "lora_up")
        ):
            raise ValueError(f"Model already has packed weights or adapter: {name}")
    raw_paths: list[str] = []
    for name, module in model.named_modules():
        if not name or type(module) is not torch.nn.Linear:
            continue
        weight = module.weight
        if (
            not isinstance(weight, torch.Tensor)
            or weight.ndim != 2
            or weight.dtype != torch.bfloat16
            or module.in_features % 64
            or module.out_features % 64
        ):
            continue
        raw_paths.append(name)
    candidates = static_scope_candidates(raw_paths, family, scope)
    if not candidates:
        raise ValueError(f"{family} model has no mod-64 eligible ordinary Linear modules for scope={scope}")
    return sorted(candidates)


def aqlora_state_dict_candidates(inventory, family, scope='main-blocks', prefix=''):
    """Header-only equivalent of ``aqlora_candidate_paths`` without torch/bnb."""
    from .aqlora import aqlora_allowed_scopes

    if family not in FAMILIES:
        raise ValueError('Unsupported mixed NF4 family')
    if scope not in aqlora_allowed_scopes(family):
        raise ValueError(f'Unsupported AQLoRA scope for {family}: {scope}')
    root = FAMILIES[family][0]
    normalized_keys = {
        key.removeprefix(prefix) if prefix else key for key in inventory
    }
    if scope == 'main-mlp':
        ids = {
            key.split('.')[1] for key in normalized_keys if key.startswith(root + '.')
        }
        if not ids or ids != {str(i) for i in range(len(ids))}:
            raise ValueError('Incomplete mixed NF4 main block inventory')
        candidates = policy_paths(family, len(ids), POLICY)
        return sorted(
            path for path in candidates if prefix + path + '.weight' in inventory
        )
    eligible = {
        key.removeprefix(prefix).removesuffix('.weight')
        for key, entry in inventory.items()
        if key.startswith(prefix) and key.endswith('.weight')
        and (scope != 'main-blocks' or _in_main_blocks(key.removeprefix(prefix), root))
        and len(entry['shape']) == 2 and entry['dtype'] == 'bfloat16'
        and entry['shape'][0] % 64 == 0 and entry['shape'][1] % 64 == 0
    }
    return sorted(eligible)
