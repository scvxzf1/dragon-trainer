"""Shared staged batch inference execution across non-Anima model families."""

from __future__ import annotations

import copy
from collections.abc import Callable, Hashable
from dataclasses import fields as dataclass_fields, is_dataclass, replace
import logging
from typing import Any, Protocol

import torch

from library.inference import output
from library.inference.family_runner import FamilyInferenceRunner
from library.runtime.device import clean_memory_on_device

logger = logging.getLogger(__name__)


class FamilyBatchOps(Protocol):
    """Per-family hooks required by ``run_family_batch_prompts``."""

    family: str

    def validate(self, args: Any, *, mode: str = "single") -> None: ...

    def batch_condition_key(self, args: Any) -> Hashable: ...

    def load_batch_text(self, args: Any, gen_settings: Any) -> Any: ...

    def encode_batch_condition(self, encoder: Any, args: Any, gen_settings: Any) -> Any: ...

    def load_batch_dit(self, args: Any, gen_settings: Any) -> Any: ...

    def sample_batch_latent(
        self, loaded: Any, args: Any, condition: Any, gen_settings: Any
    ) -> torch.Tensor: ...

    def load_batch_vae(self, args: Any, gen_settings: Any) -> Any: ...

    def decode_batch_item(
        self, vae: Any, args: Any, latent: torch.Tensor, gen_settings: Any
    ) -> None: ...


def _to_cpu_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, tuple):
        return tuple(_to_cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [_to_cpu_tree(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_cpu_tree(item) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        updates = {
            field.name: _to_cpu_tree(getattr(value, field.name))
            for field in dataclass_fields(value)
        }
        return replace(value, **updates)
    return value


def _to_device_tree(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    if isinstance(value, tuple):
        return tuple(_to_device_tree(item, device) for item in value)
    if isinstance(value, list):
        return [_to_device_tree(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _to_device_tree(item, device) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        updates = {
            field.name: _to_device_tree(getattr(value, field.name), device)
            for field in dataclass_fields(value)
        }
        return replace(value, **updates)
    return value


def _prepare_batch_references(
    runner: FamilyBatchOps,
    unique_pairs: list[tuple[Hashable, Any]],
    encoded_conditions: dict[Hashable, Any],
    gen_settings: Any,
    runtime: FamilyInferenceRunner,
) -> dict[Hashable, Any]:
    encode_references = getattr(runner, "encode_batch_references", None)
    edit_pairs = [
        (key, sample_args)
        for key, sample_args in unique_pairs
        if str(getattr(sample_args, "qwen_image_2_1_task", None) or "t2i").lower()
        == "edit"
    ]
    if not edit_pairs or not callable(encode_references):
        return {}
    return runtime.run_stage(
        "ref_vae",
        lambda: None,
        lambda _: encode_references(edit_pairs, encoded_conditions, gen_settings),
        max_oom_retries=0,
    )


def _sample_batch_latents(
    runner: FamilyBatchOps,
    prompt_args_list: list[Any],
    item_keys: list[Hashable],
    encoded_conditions: dict[Hashable, Any],
    encoded_references: dict[Hashable, Any],
    loaded: Any,
    gen_settings: Any,
) -> list[tuple[Any, torch.Tensor]]:
    latents: list[tuple[Any, torch.Tensor]] = []
    with torch.no_grad():
        for prompt_args, key in zip(prompt_args_list, item_keys):
            condition = _to_device_tree(encoded_conditions[key], gen_settings.device)
            if key in encoded_references:
                condition = (*condition, _to_device_tree(
                    encoded_references[key], gen_settings.device
                ))
            latent = runner.sample_batch_latent(loaded, prompt_args, condition, gen_settings)
            latents.append((prompt_args, latent.detach().cpu()))
    return latents


def run_family_batch_prompts(
    runner: FamilyBatchOps,
    prompts_data: list[dict[str, Any]],
    args: Any,
    *,
    apply_overrides: Callable[[Any, dict[str, Any]], Any],
    get_generation_settings: Callable[[Any], Any],
    resolve_seed: Callable[[Any], int],
) -> None:
    """Execute TE -> DiT -> VAE in isolated stages with CPU condition handoff."""
    if not prompts_data:
        logger.warning("No valid prompts found")
        return
    if int(getattr(args, "infer_batch_size", 1) or 1) != 1:
        raise SystemExit(
            f"{runner.family} batch inference currently supports --infer_batch_size 1 only."
        )

    prompt_args_list = [apply_overrides(args, data) for data in prompts_data]
    for prompt_args in prompt_args_list:
        if int(getattr(prompt_args, "infer_batch_size", 1) or 1) != 1:
            raise SystemExit(
                f"{runner.family} batch inference currently supports --infer_batch_size 1 only."
            )
        runner.validate(prompt_args, mode="batch")
        prompt_args.seed = resolve_seed(prompt_args)

    gen_settings = get_generation_settings(args)
    runtime = FamilyInferenceRunner(
        runner.family,
        gen_settings.device,
        cleanup=clean_memory_on_device,
    )

    unique_pairs: list[tuple[Hashable, Any]] = []
    seen_keys: set[Hashable] = set()
    item_keys: list[Hashable] = []
    for prompt_args in prompt_args_list:
        key = runner.batch_condition_key(prompt_args)
        item_keys.append(key)
        if key not in seen_keys:
            seen_keys.add(key)
            unique_pairs.append((key, prompt_args))

    def _encode_with(active_encoder: Any) -> dict[Hashable, Any]:
        encoded: dict[Hashable, Any] = {}
        for key, sample_args in unique_pairs:
            cond = runner.encode_batch_condition(active_encoder, sample_args, gen_settings)
            encoded[key] = _to_cpu_tree(cond)
        return encoded

    def encode_unique(encoder: Any) -> dict[Hashable, Any]:
        if hasattr(encoder, "__enter__") and hasattr(encoder, "__exit__"):
            with encoder as active_encoder:
                return _encode_with(active_encoder)
        return _encode_with(encoder)

    encoded_conditions = runtime.run_text(
        lambda: runner.load_batch_text(args, gen_settings),
        encode_unique,
    )

    encoded_references = _prepare_batch_references(
        runner, unique_pairs, encoded_conditions, gen_settings, runtime
    )

    sampled = runtime.run_stage(
        "dit",
        lambda: runner.load_batch_dit(args, gen_settings),
        lambda loaded: _sample_batch_latents(
            runner,
            prompt_args_list,
            item_keys,
            encoded_conditions,
            encoded_references,
            loaded,
            gen_settings,
        ),
    )

    pending_decodes: list[tuple[Any, torch.Tensor]] = []
    for prompt_args, cpu_latent in sampled:
        output_type = getattr(prompt_args, "output_type", "images")
        if output_type in {"latent", "latent_images"}:
            output.save_latent(
                cpu_latent,
                prompt_args,
                int(prompt_args.image_size[0]),
                int(prompt_args.image_size[1]),
            )
        if output_type != "latent":
            decode_args = copy.copy(prompt_args)
            if getattr(decode_args, "output_type", "images") == "latent_images":
                decode_args.output_type = "images"
            pending_decodes.append((decode_args, cpu_latent))

    if pending_decodes:
        def decode_all(vae: Any) -> None:
            with torch.no_grad():
                for decode_args, cpu_latent in pending_decodes:
                    runner.decode_batch_item(vae, decode_args, cpu_latent, gen_settings)

        runtime.run_stage(
            "vae",
            lambda: runner.load_batch_vae(args, gen_settings),
            decode_all,
            max_oom_retries=0,
        )
