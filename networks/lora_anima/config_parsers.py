"""Parsing and validation helpers for :mod:`networks.lora_anima.config`."""

from __future__ import annotations

import ast
import logging
from typing import Any, Dict, List, Literal, Optional, Union

# Keep this logger name stable with the former implementation in config.py.
logger = logging.getLogger("networks.lora_anima.config")

MoEStyle = Union[Literal[False], Literal["shared_A"], Literal["independent_A"]]
RouterSource = Literal["input", "sigma", "fei", "crossattn_emb", "none"]


def _as_bool(value: Any, *, default: bool = False) -> bool:
    """Parse a kwarg that may arrive as ``"true"`` / ``"false"`` / bool / None."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).lower() == "true"


def _as_moe_style(value: Any) -> MoEStyle:
    """Parse the three-valued ``use_moe_style`` kwarg.

    Accepts: ``False`` / ``None`` / ``"false"`` / ``""`` → ``False``;
    the literal strings ``"shared_A"`` / ``"independent_A"`` pass through.
    """
    if value is None or value is False:
        return False
    if isinstance(value, str):
        v = value.strip()
        if v.lower() in ("false", "none", ""):
            return False
        if v in ("shared_A", "independent_A"):
            return v
    raise ValueError(
        f"use_moe_style={value!r}: expected False, 'shared_A', or 'independent_A'."
    )


def _as_router_source(value: Any) -> RouterSource:
    """Parse the ``router_source`` kwarg. Empty / None → ``"none"``.

    ``"crossattn_emb"`` routes the network-level GlobalRouter on the pooled
    post-LLM-adapter text features the DiT cross-attends to (route_per_layer
    must be False — there is no per-Linear crossattn signal).
    """
    if value is None:
        return "none"
    if isinstance(value, str):
        v = value.strip()
        if v == "":
            return "none"
        if v in ("input", "sigma", "fei", "crossattn_emb", "none"):
            return v  # type: ignore[return-value]
    raise ValueError(
        f"router_source={value!r}: expected 'input', 'sigma', 'fei', "
        "'crossattn_emb', or 'none'."
    )


def _validate_three_axis_routing(
    *,
    use_moe_style: MoEStyle,
    route_per_layer: bool,
    router_source: RouterSource,
) -> None:
    if use_moe_style is False and (
        route_per_layer or router_source != "none"
    ):
        raise ValueError(
            "Routing config requires use_moe_style != False; got "
            f"use_moe_style={use_moe_style!r}, route_per_layer={route_per_layer}, "
            f"router_source={router_source!r}."
        )
    if not route_per_layer and router_source == "input":
        raise ValueError(
            "router_source='input' requires route_per_layer=True — no "
            "network-level 'input' signal exists per DiT forward."
        )
    if route_per_layer and router_source == "crossattn_emb":
        raise ValueError(
            "router_source='crossattn_emb' requires route_per_layer=False — "
            "the pooled cross-attention text feature is a single per-sample "
            "vector routed by one network-level GlobalRouter, with no "
            "per-Linear variant."
        )


def _as_str_list(value: Any) -> Optional[List[str]]:
    """Parse a kwarg that's either a python-literal list, single string, or None."""
    if value is None:
        return None
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else value
    except (ValueError, SyntaxError):
        return [value] if isinstance(value, str) else None
    if isinstance(parsed, list):
        return parsed
    return [parsed]


def _as_float_list(value: Any) -> Optional[List[float]]:
    """Parse a kwarg that's either a TOML list, python-literal list string, or None.

    TOML arrays come through as native lists; CLI-stringified lists parse via
    ast.literal_eval. Raises on malformed input rather than silently dropping
    it, since a wrong σ-bucket boundary list would change band assignments
    without surfacing an error.
    """
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(
                f"Could not parse list-of-floats kwarg: {value!r} ({exc})"
            ) from exc
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"Expected list of floats, got {type(value).__name__}: {value!r}"
        )
    return [float(v) for v in value]


def _validate_sigma_bucket_boundaries(
    boundaries: List[float], num_sigma_buckets: int
) -> None:
    """Validate a custom σ-bucket boundary list. Raises ValueError on any
    violation: wrong length, non-zero start, non-one end, or non-strictly-
    increasing edges.
    """
    if len(boundaries) != num_sigma_buckets + 1:
        raise ValueError(
            "sigma_bucket_boundaries must have length num_sigma_buckets + 1 = "
            f"{num_sigma_buckets + 1}, got {len(boundaries)}."
        )
    if abs(boundaries[0]) > 1e-6:
        raise ValueError(
            f"sigma_bucket_boundaries[0] must be 0.0, got {boundaries[0]}."
        )
    if abs(boundaries[-1] - 1.0) > 1e-6:
        raise ValueError(
            f"sigma_bucket_boundaries[-1] must be 1.0, got {boundaries[-1]}."
        )
    for i in range(len(boundaries) - 1):
        if boundaries[i + 1] <= boundaries[i]:
            raise ValueError(
                "sigma_bucket_boundaries must be strictly increasing; "
                f"violated at index {i}: {boundaries[i]} >= {boundaries[i + 1]}."
            )


def _parse_kv_pairs(kv_pair_str: str, *, is_int: bool) -> Dict[str, Any]:
    """Parse "key1=val1,key2=val2" into a dict, casting values to int/float."""
    pairs: Dict[str, Any] = {}
    for pair in kv_pair_str.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            logger.warning(f"Invalid format: {pair}, expected 'key=value'")
            continue
        key, value = pair.split("=", 1)
        key = key.strip()
        value = value.strip()
        try:
            pairs[key] = int(value) if is_int else float(value)
        except ValueError:
            logger.warning(f"Invalid value for {key}: {value}")
    return pairs
