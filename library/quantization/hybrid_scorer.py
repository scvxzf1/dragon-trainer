"""Data-free rate–distortion comparison and DiT BF16 protection plans."""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping
from dataclasses import asdict, dataclass, field, replace

import torch

from ._hybrid_spec import (
    HYBRID_POLICY,
    HYBRID_QUANT_FORMATS,
    HiggsConfig,
    ceil_div,
    estimate_weight_bytes,
    resolve_higgs_config,
    validate_hybrid_options,
)
from .aqlora import _select_budgeted_bf16
from .constants import NF4_BLOCKSIZE
from .hybrid_codecs import (
    dequantize_higgs,
    dequantize_nf4,
    quantize_higgs,
    quantize_nf4,
)
from .policy import static_scope_candidates

_ATTN_PROJECTIONS = frozenset({
    "q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "output_proj", "qkv_proj", "kv_proj",
    "to_q", "to_k", "to_v", "to_out", "to_qkv", "to_kv", "qkv", "kv", "wqkv",
    "wq", "wk", "wv", "wo", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
})
_ATTN_CONTAINERS = frozenset({
    "attn", "attn1", "attn2", "attention", "self_attn", "cross_attn", "self_attention", "cross_attention",
})
_MLP_CONTAINERS = frozenset({"mlp", "img_mlp", "txt_mlp", "feed_forward", "ff", "ffn"})
_MLP_PROJECTIONS = frozenset({"ffn_up", "ffn_gate", "ffn_up_gate", "ffn_down"})
_EMBEDDING_NAMES = frozenset({
    "embedding", "embeddings", "embed_tokens", "token_embedding", "token_embeddings",
    "word_embeddings", "position_embeddings", "tok_emb",
})

AttentionClassifier = Callable[[str], bool]


def is_attention_projection(module: str) -> bool:
    """Classify by exact path segments, not substrings such as ``adaln_up_self_attn``."""
    parts = module.lower().split(".")
    projection = parts[-2] if len(parts) > 1 and parts[-1].isdecimal() else parts[-1]
    if projection in _ATTN_PROJECTIONS or projection in _ATTN_CONTAINERS:
        return True
    return (
        projection in {"q", "k", "v", "o"} and "proj" in parts[:-1]
        or projection in {"q", "k", "v", "o", "proj", "out"}
        and any(part in _ATTN_CONTAINERS for part in parts[:-1])
    )


def linear_weight_module(key: str, prefix: str = "") -> str | None:
    """Map a checkpoint key to a Linear proxy; shape/dtype must be checked separately."""
    if not key.startswith(prefix) or not key.endswith(".weight"):
        return None
    module = key.removeprefix(prefix).removesuffix(".weight")
    if module == "llm_adapter.embed" or module.endswith(".llm_adapter.embed"):
        return None
    if module and not _EMBEDDING_NAMES.intersection(module.lower().split(".")):
        return module
    return None


@dataclass(frozen=True)
class HybridWeightSource:
    """Original 2D Linear shapes plus a per-module loader for streaming checkpoints."""

    shapes: Mapping[str, tuple[int, int]]
    load_weight: Callable[[str], torch.Tensor]
    bf16_modules: frozenset[str] = frozenset()

    @classmethod
    def from_state_dict(cls, weights: Mapping[str, torch.Tensor], prefix: str = "") -> HybridWeightSource:
        shapes, bf16_modules = {}, set()
        for key, tensor in weights.items():
            module = linear_weight_module(key, prefix)
            if module is None or not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or not tensor.is_floating_point():
                continue
            shapes[module] = tuple(tensor.shape)
            if tensor.dtype == torch.bfloat16:
                bf16_modules.add(module)
        return cls(shapes, lambda module: weights[f"{prefix}{module}.weight"], frozenset(bf16_modules))


@dataclass(frozen=True)
class HybridLayerScore:
    module: str
    shape: tuple[int, int]
    rel_l2: float
    mse: float
    frobenius: float
    raw_score: float
    is_attention: bool
    alpha_attn: float
    weighted_score: float
    quant_format: str
    estimated_bytes: int


@dataclass(frozen=True)
class HybridQuantPlan:
    family: str
    quant_format: str
    scope: str
    metric: str
    budget_mode: str
    keep_bf16_ratio: float
    alpha_attn: float
    higgs_config: HiggsConfig | None
    candidate_modules: tuple[str, ...]
    kept_bf16_modules: tuple[str, ...]
    quantized_modules: tuple[str, ...]
    layer_scores: tuple[HybridLayerScore, ...]
    module_shapes: Mapping[str, tuple[int, int]]
    module_groups: Mapping[str, str]
    bf16_errors: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def estimated_bytes(self) -> int:
        return sum(estimate_weight_bytes(self.module_shapes[name], "bf16") for name in self.kept_bf16_modules) + sum(
            estimate_weight_bytes(self.module_shapes[name], self.quant_format, self.higgs_config)
            for name in self.quantized_modules
        )

    @property
    def effective_bpw(self) -> float:
        return self.estimated_bytes * 8 / sum(math.prod(shape) for shape in self.module_shapes.values())

    def to_report_dict(self) -> dict:
        """Report each format's distortion against the original input tensors."""
        retained = set(self.kept_bf16_modules)
        protected = retained.intersection(self.candidate_modules)
        errors = {name: error for name, error in self.bf16_errors.items() if name in retained}
        errors.update({
            score.module: (score.rel_l2, score.mse) for score in self.layer_scores if score.module not in retained
        })
        return {
            "family": self.family,
            "policy": HYBRID_POLICY,
            "quant_format": self.quant_format,
            "scope": self.scope,
            "metric": self.metric,
            "budget_mode": self.budget_mode,
            "keep_bf16_ratio": self.keep_bf16_ratio,
            "alpha_attn": self.alpha_attn,
            "higgs_config": self.higgs_config.as_dict() if self.higgs_config is not None else None,
            "estimated_bytes": self.estimated_bytes,
            "effective_bpw": self.effective_bpw,
            "candidate_count": len(self.candidate_modules),
            "candidate_bf16_bytes": sum(
                estimate_weight_bytes(self.module_shapes[name], "bf16") for name in self.candidate_modules
            ),
            "kept_candidate_count": len(protected),
            "kept_candidate_bf16_bytes": sum(
                estimate_weight_bytes(self.module_shapes[name], "bf16") for name in protected
            ),
            "bf16_attention_fraction": (
                sum(self.module_groups[name] == "attention" for name in retained) / len(retained)
                if retained else None
            ),
            "metrics": {
                group: _mean_errors(
                    sorted(name for name, kind in self.module_groups.items() if group == "overall" or group == kind),
                    errors,
                )
                for group in ("overall", "attention", "mlp")
            },
            "kept_bf16_modules": list(self.kept_bf16_modules),
            "quantized_modules": list(self.quantized_modules),
            "layer_scores": [asdict(score) for score in self.layer_scores],
        }


def _mean_errors(modules: list[str], errors: dict[str, tuple[float, float]]) -> dict:
    return {
        "count": len(modules),
        **{
            f"mean_{metric}": (
                math.fsum(errors[name][index] for name in modules if name in errors) / len(modules)
                if modules else None
            )
            for index, metric in enumerate(("rel_l2", "mse"))
        },
    }


def _module_group(module: str, attention_classifier: AttentionClassifier) -> str:
    if attention_classifier(module):
        return "attention"
    parts = module.lower().split(".")
    if _MLP_CONTAINERS.intersection(parts[:-1]) or parts[-1] in _MLP_PROJECTIONS:
        return "mlp"
    return "other"


def _prepare_source(weights, family, scope, attention_classifier, prefix):
    source = (
        weights if isinstance(weights, HybridWeightSource) else HybridWeightSource.from_state_dict(weights, prefix)
    )
    shapes = dict(sorted(source.shapes.items()))
    for shape in shapes.values():
        estimate_weight_bytes(shape, "bf16")
    candidates = static_scope_candidates(shapes, family, scope)
    if not candidates:
        raise ValueError(f"No candidate Linear weights for {family!r} with scope={scope!r}")
    groups = {name: _module_group(name, attention_classifier) for name in shapes}
    return source, shapes, candidates, groups


def reconstruction_tiles(weight: torch.Tensor, config: HiggsConfig | None, *, tile_elems: int = 262_144):
    """Bound codec scratch space and keep each tile aligned to codec block boundaries."""
    cols = weight.shape[1]
    row_alignment = NF4_BLOCKSIZE // math.gcd(cols, NF4_BLOCKSIZE) if config is None else 1
    padded_cols = cols if config is None else ceil_div(cols, config.block_size) * config.block_size
    tile_rows = max(1, tile_elems // (padded_cols * row_alignment)) * row_alignment
    return weight.split(tile_rows)


def _reconstruction_norms(weight, quant_format, config, score_device) -> tuple[float, float]:
    """Accumulate norms in row tiles without crossing flattened NF4 block boundaries."""
    norms, errors = [], []
    tile_elems = 4_194_304 if torch.device(score_device).type == "cuda" else 262_144
    for tile in reconstruction_tiles(weight, config, tile_elems=tile_elems):
        tile = tile.to(score_device)
        if quant_format == "bf16":
            restored = tile.to(dtype=torch.bfloat16)
        elif config is None:
            restored = dequantize_nf4(quantize_nf4(tile))
        else:
            restored = dequantize_higgs(quantize_higgs(tile, config))
        original = tile.to(dtype=torch.float64)
        norms.append(torch.linalg.vector_norm(original).item())
        errors.append(torch.linalg.vector_norm(original - restored).item())
    return math.hypot(*norms), math.hypot(*errors)


def _check_weight(weight, module, shape) -> None:
    if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != shape:
        raise ValueError(f"Weight shape changed for {module}: expected {shape}")
    if weight.device.type != "cpu" or weight.layout != torch.strided or not weight.is_floating_point():
        raise ValueError(f"Expected a dense CPU floating-point weight: {module}")


def _layer_errors(weight, module, quant_format, config, score_device="cpu") -> tuple[float, float, float]:
    norm, frobenius = _reconstruction_norms(weight, quant_format, config, score_device)
    if not math.isfinite(frobenius) or not math.isfinite(norm):
        raise ValueError(f"Nonfinite reconstruction error for {module}")
    rel_l2 = frobenius / norm if norm else 0.0
    return rel_l2, frobenius**2 / weight.numel(), frobenius


def _score_weight(weight, module, shape, metric, quant_format, config, is_attention, score_device) -> HybridLayerScore:
    _check_weight(weight, module, shape)
    rel_l2, mse, frobenius = _layer_errors(weight, module, quant_format, config, score_device)
    raw_score = {"rel_l2": rel_l2, "mse": mse, "frobenius": frobenius}[metric]
    return HybridLayerScore(
        module, shape, rel_l2, mse, frobenius, raw_score, is_attention, 1.0, raw_score, quant_format,
        estimate_weight_bytes(shape, quant_format, config),
    )


@torch.no_grad()
def _add_bf16_errors(source: HybridWeightSource, plans: tuple[HybridQuantPlan, ...]) -> tuple[HybridQuantPlan, ...]:
    retained = set().union(*(plan.kept_bf16_modules for plan in plans)) - source.bf16_modules
    errors = {}
    for name in sorted(retained):
        weight = source.load_weight(name)
        _check_weight(weight, name, source.shapes[name])
        if weight.dtype != torch.bfloat16:
            rel_l2, mse, _ = _layer_errors(weight, name, "bf16", None)
            errors[name] = (rel_l2, mse)
    return tuple(replace(plan, bf16_errors=errors) for plan in plans)


@torch.no_grad()
def _score_candidates(source, shapes, candidates, groups, metric, quant_format, config, score_device="cpu"):
    return tuple(
        _score_weight(source.load_weight(name), name, shapes[name], metric, quant_format, config,
                      groups[name] == "attention", score_device)
        for name in candidates
    )


def _weighted_scores(scores, alpha_attn):
    result = []
    for score in scores:
        weighted = score.raw_score * alpha_attn if score.is_attention else score.raw_score
        if not math.isfinite(weighted):
            raise ValueError(f"Nonfinite weighted score for {score.module}")
        result.append(replace(score, alpha_attn=float(alpha_attn), weighted_score=weighted))
    return tuple(sorted(result, key=lambda item: (-item.weighted_score, item.module)))


def _build_plan(scores, *, family, quant_format, scope, metric, budget_mode, keep_bf16_ratio,
                alpha_attn, config, shapes, candidates, groups) -> HybridQuantPlan:
    ranked = _weighted_scores(scores, alpha_attn)
    kept_candidates = _select_budgeted_bf16(
        [(score.module, estimate_weight_bytes(score.shape, "bf16")) for score in ranked],
        budget_mode,
        keep_bf16_ratio,
    )
    quantized = tuple(name for name in candidates if name not in kept_candidates)
    kept = tuple(sorted(shapes.keys() - set(quantized)))
    return HybridQuantPlan(
        family, quant_format, scope, metric, budget_mode, float(keep_bf16_ratio), float(alpha_attn),
        config, candidates, kept, quantized, ranked, shapes, groups,
    )


def plan_hybrid_quantization(
    weights: Mapping[str, torch.Tensor] | HybridWeightSource,
    *,
    family: str,
    quant_format: str = "nf4",
    scope: str = "main-blocks",
    metric: str = "rel_l2",
    budget_mode: str = "layer_ratio",
    keep_bf16_ratio: float = 0.15,
    alpha_attn: float = 1.0,
    higgs_config: HiggsConfig | None = None,
    attention_classifier: AttentionClassifier = is_attention_projection,
    prefix: str = "",
    score_device: str | torch.device = "cpu",
    candidate_modules: Collection[str] | None = None,
) -> HybridQuantPlan:
    """Score CPU source weights in tiles, keeping weights outside the candidate pool in BF16."""
    validate_hybrid_options(family, scope, metric, budget_mode, keep_bf16_ratio, alpha_attn)
    config = resolve_higgs_config(quant_format, higgs_config)
    source, shapes, candidates, groups = _prepare_source(weights, family, scope, attention_classifier, prefix)
    if candidate_modules is not None:
        selected = set(candidate_modules)
        if not selected or not selected.issubset(candidates):
            raise ValueError("Candidate modules must be a non-empty subset of the selected scope")
        candidates = tuple(name for name in candidates if name in selected)
    scores = _score_candidates(source, shapes, candidates, groups, metric, quant_format, config, score_device)
    plan = _build_plan(
        scores, family=family, quant_format=quant_format, scope=scope, metric=metric, budget_mode=budget_mode,
        keep_bf16_ratio=keep_bf16_ratio, alpha_attn=alpha_attn, config=config, shapes=shapes,
        candidates=candidates, groups=groups,
    )
    return _add_bf16_errors(source, (plan,))[0]


def compare_hybrid_rd(
    weights: Mapping[str, torch.Tensor] | HybridWeightSource,
    *,
    family: str,
    scope: str = "main-blocks",
    metric: str = "rel_l2",
    budget_mode: str = "param_ratio",
    keep_bf16_ratio: float = 0.15,
    alpha_attn: float = 2.0,
    higgs_config: HiggsConfig | None = None,
    attention_classifier: AttentionClassifier = is_attention_projection,
    prefix: str = "",
) -> tuple[HybridQuantPlan, ...]:
    """Share one candidate pool and BF16 budget across four rate–distortion arms."""
    validate_hybrid_options(family, scope, metric, budget_mode, keep_bf16_ratio, alpha_attn)
    if alpha_attn <= 1.0:
        raise ValueError("The comparison requires alpha_attn > 1")
    higgs_config = resolve_higgs_config("higgs_2d4b", higgs_config)
    source, shapes, candidates, groups = _prepare_source(weights, family, scope, attention_classifier, prefix)
    plans = []
    for quant_format in HYBRID_QUANT_FORMATS:
        config = higgs_config if quant_format == "higgs_2d4b" else None
        scores = _score_candidates(source, shapes, candidates, groups, metric, quant_format, config)
        for alpha in (1.0, alpha_attn):
            plans.append(_build_plan(
                scores, family=family, quant_format=quant_format, scope=scope, metric=metric, budget_mode=budget_mode,
                keep_bf16_ratio=keep_bf16_ratio, alpha_attn=alpha, config=config, shapes=shapes,
                candidates=candidates, groups=groups,
            ))
    return _add_bf16_errors(source, tuple(plans))
