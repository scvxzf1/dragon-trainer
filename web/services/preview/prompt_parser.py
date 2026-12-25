"""Parse preview prompts and sample filenames without reading image or prompt files."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Any, Callable

import toml


def _parse_prompt_line(line: str) -> dict[str, Any]:
    prompt_args = line.split(" --")
    prompt = prompt_args[0].strip()
    out: dict[str, Any] = {
        "raw": line,
        "prompt": prompt,
        "parameters": {},
    }
    params = out["parameters"]
    for arg in prompt_args[1:]:
        try:
            if m := re.match(r"w (\d+)", arg, re.IGNORECASE):
                params["width"] = int(m.group(1))
                continue
            if m := re.match(r"h (\d+)", arg, re.IGNORECASE):
                params["height"] = int(m.group(1))
                continue
            if m := re.match(r"d (\-?\d+)", arg, re.IGNORECASE):
                params["seed"] = int(m.group(1))
                continue
            if m := re.match(r"s (\d+)", arg, re.IGNORECASE):
                params["sample_steps"] = max(1, min(1000, int(m.group(1))))
                continue
            if m := re.match(r"l ([\d\.]+)", arg, re.IGNORECASE):
                params["scale"] = float(m.group(1))
                continue
            if m := re.match(r"g ([\d\.]+)", arg, re.IGNORECASE):
                params["guidance_scale"] = float(m.group(1))
                continue
            if m := re.match(r"n (.+)", arg, re.IGNORECASE):
                out["negative_prompt"] = m.group(1)
                continue
            if m := re.match(r"ss (.+)", arg, re.IGNORECASE):
                params["sample_sampler"] = m.group(1)
                continue
            if m := re.match(r"fs (.+)", arg, re.IGNORECASE):
                params["flow_shift"] = m.group(1)
                continue
        except ValueError:
            continue
    return out


def parse_prompt_toml(
    text: str, *, path: Path | None, call: Callable[..., Any]
) -> list[dict[str, Any]]:
    try:
        data = toml.loads(text)
    except toml.TomlDecodeError as exc:
        location = path or "样张提示词"
        raise ValueError(f"样张提示词 TOML 无效 ({location}): {exc}") from exc
    base = data.get("prompt", {}) if isinstance(data, dict) else {}
    subsets = base.get("subset") if isinstance(base, dict) else []
    if not isinstance(subsets, list):
        return []

    entries: list[dict[str, Any]] = []
    for subset in subsets:
        if not isinstance(subset, dict):
            continue
        merged = {**base, **subset}
        merged.pop("subset", None)
        prompt = str(merged.get("prompt") or "")
        params = {
            "width": call("_int_or_none", merged.get("width")),
            "height": call("_int_or_none", merged.get("height")),
            "seed": call("_int_or_none", merged.get("seed")),
            "sample_steps": call("_int_or_none", merged.get("sample_steps")),
            "scale": call("_float_or_none", merged.get("scale")),
            "guidance_scale": call("_float_or_none", merged.get("guidance_scale")),
            "sample_sampler": str(merged.get("sample_sampler") or ""),
            "flow_shift": merged.get("flow_shift"),
        }
        entries.append(
            {
                "raw": prompt,
                "prompt": prompt,
                "negative_prompt": str(merged.get("negative_prompt") or ""),
                "parameters": {k: v for k, v in params.items() if v not in (None, "")},
            }
        )
    return entries


def parse_sample_image_name(
    path: Path, *, call: Callable[..., Any], get: Callable[[str], Any]
) -> dict[str, Any] | None:
    stem = path.stem
    match = get("SAMPLE_NAME_RE").match(stem)
    if not match:
        return None

    tag = match.group("tag")
    epoch = call("_int_or_none", tag[1:]) if tag.startswith("e") else None
    step = None if tag.startswith("e") else call("_int_or_none", tag)
    prompt_index = call("_int_or_none", match.group("prompt_index"))
    timestamp = match.group("timestamp")
    generated_at = None
    generated_at_text = ""
    try:
        generated_at = datetime.strptime(timestamp, "%Y%m%d%H%M%S").timestamp()
        generated_at_text = datetime.strptime(timestamp, "%Y%m%d%H%M%S").strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        generated_at = None
    seed = call("_int_or_none", match.group("seed"))
    return {
        "epoch": epoch,
        "step": step,
        "prompt_index": prompt_index,
        "generated_at": generated_at,
        "generated_at_text": generated_at_text,
        "seed": seed,
    }
