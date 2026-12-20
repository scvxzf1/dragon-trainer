"""Stage Anima batch inference so only one model at a time uses the device."""

from __future__ import annotations

import argparse
import copy
import logging
import traceback
from collections.abc import Callable
from typing import Any

import torch
from diffusers.utils.torch_utils import randn_tensor
from torch import Generator

from library.anima import models as anima_models
from library.inference import generation, models, output, text
from library.inference.corrections import mod_guidance
from library.inference.family_runner import FamilyInferenceRunner
from library.inference.precision import resolve_text_encoder_dtype
from library.models import qwen_vae
from library.runtime.device import clean_memory_on_device

logger = logging.getLogger(__name__)


def _denoise_group(anima, group_args, contexts, gen_settings, pending_decodes):
    first_args = group_args[0]
    height, width = first_args.image_size
    device = gen_settings.device
    logger.info(
        "Batched generation (%dx) for: %.80s... size=%dx%d, steps=%d",
        len(group_args), first_args.prompt, height, width, first_args.infer_steps,
    )

    seeds = [generation.resolve_seed(prompt_args) for prompt_args in group_args]
    single_shape = (1, anima_models.Anima.LATENT_CHANNELS, 1, height // 8, width // 8)
    batched_latents = torch.cat(
        [
            randn_tensor(
                single_shape,
                generator=Generator(device=device).manual_seed(seed),
                device=device,
                dtype=gen_settings.runtime_dtype,
            )
            for seed in seeds
        ],
        dim=0,
    )
    first_args.seed = seeds[0]
    latents = generation.generate_body(
        first_args, anima, *contexts, device, seeds, latents=batched_latents
    )
    del batched_latents

    for index, (current_args, seed) in enumerate(zip(group_args, seeds)):
        single_latent = latents[index : index + 1].detach().cpu()
        current_args.seed = seed
        if current_args.output_type in ("latent", "latent_images"):
            output.save_latent(single_latent, current_args, height, width)
        if current_args.output_type != "latent":
            decode_args = copy.copy(current_args)
            if decode_args.output_type == "latent_images":
                decode_args.output_type = "images"
            pending_decodes.append((decode_args, single_latent, height, width))


def _denoise_batch(
    anima, prompt_args, prompt_keys, prepared_contexts, gen_settings, batch_size,
    failures=None,
):
    owns_failures = failures is None
    if failures is None:
        failures = []
    groups = []
    for index, item in enumerate(prompt_args):
        flow_shift = getattr(item, "flow_shift", None)
        key = (
            item.prompt,
            getattr(item, "negative_prompt", ""),
            tuple(item.image_size),
            int(item.infer_steps),
            float(item.guidance_scale),
            None if flow_shift is None else float(flow_shift),
            str(getattr(item, "sampler", "")),
        )
        if groups and groups[-1][0] == key and len(groups[-1][1]) < batch_size:
            groups[-1][1].append(index)
        else:
            groups.append((key, [index]))

    logger.info(
        "Generating latents: %d prompts in %d group(s) (batch_size=%d)",
        len(prompt_args), len(groups), batch_size,
    )
    pending_decodes = []
    with torch.no_grad():
        for _, indices in groups:
            group_args = [prompt_args[index] for index in indices]
            pos_key, neg_key = prompt_keys[indices[0]]
            try:
                _denoise_group(
                    anima, group_args, (prepared_contexts[pos_key], prepared_contexts[neg_key]),
                    gen_settings, pending_decodes,
                )
            except Exception as error:
                traceback.clear_frames(error.__traceback__)
                if failures is not None:
                    failures.append((group_args[0].prompt, f"denoise: {error!r}"))
                logger.error(
                    "Error generating batch for prompt: %s\n%s",
                    group_args[0].prompt,
                    traceback.format_exc().rstrip(),
                )
    if owns_failures and failures:
        details = "; ".join(f"{prompt!r}: {error}" for prompt, error in failures)
        raise RuntimeError(f"Anima batch denoise failed: {details}")
    return pending_decodes


def _decode_batch(vae, pending_decodes, gen_settings, failures=None):
    owns_failures = failures is None
    if failures is None:
        failures = []
    device = gen_settings.device
    vae.to(device, dtype=gen_settings.runtime_dtype).eval()
    for decode_args, latent, height, width in pending_decodes:
        try:
            output.save_output(decode_args, vae, latent, device)
        except Exception as error:
            traceback.clear_frames(error.__traceback__)
            if failures is not None:
                failures.append((decode_args.prompt, f"decode seed {decode_args.seed}: {error!r}"))
            logger.error(
                "Error decoding %dx%d batch output for seed %s\n%s",
                height,
                width,
                decode_args.seed,
                traceback.format_exc().rstrip(),
            )
    if owns_failures and failures:
        details = "; ".join(f"{prompt!r}: {error}" for prompt, error in failures)
        raise RuntimeError(f"Anima batch decode failed: {details}")


def run_anima_batch_prompts(
    prompts_data: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    apply_overrides: Callable[[argparse.Namespace, dict[str, Any]], argparse.Namespace],
) -> None:
    """Encode, denoise, and decode in separate stages with CPU handoffs."""
    if not prompts_data:
        logger.warning("No valid prompts found")
        return

    all_prompt_args_list = [apply_overrides(args, data) for data in prompts_data]
    for prompt_args in all_prompt_args_list:
        output.check_inputs(prompt_args)
    gen_settings = generation.get_generation_settings(args)
    runtime_dtype = gen_settings.runtime_dtype
    device = gen_settings.device

    prompt_keys = [
        (text.process_escape(item.prompt), text.process_escape(item.negative_prompt))
        for item in all_prompt_args_list
    ]
    unique_prompts = dict.fromkeys(prompt for pair in prompt_keys for prompt in pair)
    mod_keys = ()
    if getattr(args, "pooled_text_proj", None) is not None and getattr(args, "mod_w", 0.0) != 0.0:
        mod_keys = (text.process_escape(args.mod_pos_prompt), text.process_escape(args.mod_neg_prompt))

    def encode(encoder):
        encoder.eval()
        text.ensure_text_strategies(getattr(args, "text_encoder", None))
        return {
            prompt: tuple(value.cpu() for value in text.encode_anima_prompt(prompt, encoder))
            for prompt in dict.fromkeys((*unique_prompts, *mod_keys))
        }

    logger.info("Encoding text for batch generation...")
    text_device = torch.device("cpu") if getattr(args, "text_encoder_cpu", False) else device
    text_runtime = FamilyInferenceRunner("anima", text_device, cleanup=clean_memory_on_device)
    raw_embeddings = text_runtime.run_text(
        lambda: models.load_text_encoder(args, dtype=resolve_text_encoder_dtype(args), device=text_device),
        encode,
    )

    def denoise(anima):
        prepared_contexts = {}
        for prompt in unique_prompts:
            raw = raw_embeddings[prompt]
            crossattn = text.prepare_anima_prompt_context(anima, raw).cpu()
            prepared_contexts[prompt] = {"prompt": prompt, "embed": (crossattn, *raw[1:])}

        if mod_keys:
            crossattn_pair = tuple(
                text.prepare_anima_prompt_context(anima, raw_embeddings[prompt]).to(device)
                for prompt in mod_keys
            )
            mod_guidance.setup_mod_guidance(args, anima, device, crossattn_pair=crossattn_pair)
            del crossattn_pair
        else:
            anima.reset_mod_guidance()

        failures = []
        pending = _denoise_batch(
            anima, all_prompt_args_list, prompt_keys, prepared_contexts, gen_settings,
            max(1, int(getattr(args, "infer_batch_size", 1))),
            failures=failures,
        )
        return pending, failures

    runtime = FamilyInferenceRunner("anima", device, cleanup=clean_memory_on_device)
    pending_decodes, failures = runtime.run_stage(
        "dit", lambda: models.load_dit_model(all_prompt_args_list[0], device, runtime_dtype), denoise,
    )
    del raw_embeddings
    clean_memory_on_device(device)

    if pending_decodes:
        logger.info("Decoding %d batch latent(s)...", len(pending_decodes))
        runtime.run_stage(
            "vae",
            lambda: qwen_vae.load_vae(
                args.vae,
                device="cpu",
                disable_mmap=True,
                spatial_chunk_size=args.vae_chunk_size,
                disable_cache=args.vae_disable_cache,
            ),
            lambda vae: _decode_batch(vae, pending_decodes, gen_settings, failures),
        )
    if failures:
        details = "; ".join(f"{prompt!r}: {error}" for prompt, error in failures)
        raise RuntimeError(
            f"Anima batch inference failed for {len(failures)} prompt operation(s): {details}"
        )
