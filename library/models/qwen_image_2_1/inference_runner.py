"""Standalone Qwen Image 2.1 T2I/Edit inference with Euler and plain LoRA."""

from __future__ import annotations

from contextlib import closing, contextmanager
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

import torch

from library.inference.family_output import save_pil_image
from library.inference.output import _build_png_info, get_time_flag, save_latent
from library.inference.family_runner import FamilyInferenceRunner
from library.inference.precision import resolve_runtime_dtype, resolve_text_encoder_dtype
from library.models.qwen_image_2_1.attention_backend import (
    normalize_qwen_image_2_1_attention_mode,
    prepare_qwen_image_2_1_attention,
)
from library.models.qwen_image_2_1.inference_text_encoder import (
    _release_encoding_stage,
    encode_with_text_encoder,
)
from library.models.qwen_image_2_1.preview_decode import decode_latent
from library.models.qwen_image_2_1.preview_memory import (
    empty_qwen_cache,
    is_hip_device,
    qwen_sdpa_context,
)
from library.models.qwen_image_2_1.sampling import generate_preview
from library.models.qwen_image_2_1.strategy import (
    QwenImage21TextEncodingStrategy,
    QwenImage21TokenizeStrategy,
)
from library.models.qwen_image_2_1.weights import (
    load_qwen_image_2_1_text_encoder,
    load_qwen_image_2_1_transformer,
    load_qwen_image_2_1_vae,
)
from library.ops.fusion_config import dit_triton_fusion_mode
from library.runtime.device import clean_memory_on_device

logger = logging.getLogger(__name__)


def _clean_inference_memory(device: torch.device) -> None:
    # FamilyInferenceRunner already moved modules to CPU and ran gc.collect().
    if is_hip_device(device):
        empty_qwen_cache(device)
    else:
        clean_memory_on_device(device)


class QwenImage21InferenceRunner:
    family = "qwen_image_2_1"
    supports_reference_conditioning = True

    @staticmethod
    def validate(args, *, mode: str = "single") -> None:
        from library.inference.family_runtime import validate_family_inference_options

        validate_family_inference_options(args, "qwen_image_2_1")
        validate_qwen_image_2_1_inference_args(args, mode=mode)

    @staticmethod
    def prepare(args, *, mode: str = "single") -> None:
        return None

    def generate_latent(self, args, gen_settings):
        self.validate(args, mode="single")
        device = gen_settings.device
        runtime_dtype = gen_settings.runtime_dtype
        from library.models.qwen_image_2_1.inference_conditions import (
            prepare_qwen_image_2_1_conditions,
        )

        runtime = FamilyInferenceRunner(
            self.family,
            device,
            cleanup=_clean_inference_memory,
        )
        # Edit also encodes the reference VAE inside the conditions stage.
        with qwen_sdpa_context(device):
            positive, negative, reference = runtime.run_stage(
                "conditions",
                lambda: None,
                lambda _: prepare_qwen_image_2_1_conditions(args, device, runtime_dtype),
            )
        return runtime.run_stage(
            "dit",
            lambda: load_qwen_image_2_1_dit_for_inference(
                args,
                device,
                runtime_dtype,
            ),
            lambda loaded: generate_qwen_image_2_1(
                args,
                loaded[0],
                loaded[1],
                positive,
                negative,
                device,
                args.seed,
                runtime_dtype,
                reference=reference,
            ),
        )

    def save_output(self, args, latent, device):
        return save_qwen_image_2_1_output(args, latent, device)

    def batch_condition_key(self, args):
        from library.models.qwen_image_2_1.inference_conditions import reference_paths

        task = str(getattr(args, "qwen_image_2_1_task", None) or "t2i").lower()
        return (
            task,
            args.prompt or "",
            getattr(args, "negative_prompt", "") or "",
            str(resolve_text_encoder_dtype(args)),
            tuple(reference_paths(args)) if task == "edit" else (),
            tuple(int(value) for value in args.image_size),
        )

    @contextmanager
    def load_batch_text(self, args, gen_settings):
        from library.models.qwen_image_2_1.text_encoder_runtime import loaded_text_encoder_for_cache

        dtype = resolve_text_encoder_dtype(args)
        execution_device = (
            torch.device("cpu")
            if getattr(args, "text_encoder_cpu", False)
            else gen_settings.device
        )
        encoder = load_qwen_image_2_1_text_encoder(args.text_encoder, dtype=dtype, device="cpu")
        try:
            with loaded_text_encoder_for_cache(
                encoder,
                dtype=dtype,
                device=str(execution_device),
                offload="auto" if execution_device.type == "cuda" else "off",
                cache_policy="auto",
            ):
                yield encoder
        finally:
            del encoder
            _release_encoding_stage(gen_settings.device, sys.exception())

    def encode_batch_condition(self, encoder, args, gen_settings):
        task = str(getattr(args, "qwen_image_2_1_task", None) or "t2i").lower()
        if task == "edit":
            from library.models.qwen_image_2_1.inference_conditions import _freeze_references
            from library.models.qwen_image_2_1.strategy import (
                QwenImage21EditTokenizeStrategy,
                encode_edit_prompt,
            )

            images = _freeze_references(args)
            try:
                tokenizer = QwenImage21EditTokenizeStrategy(args.text_encoder)
                conditions = []
                for text in (args.prompt or "", getattr(args, "negative_prompt", "") or ""):
                    values = encode_edit_prompt(encoder, tokenizer, text, images)
                    conditions.append(tuple(
                        value.unsqueeze(0).to(
                            device=gen_settings.device,
                            dtype=gen_settings.runtime_dtype if index == 0 else torch.bool,
                        )
                        for index, value in enumerate(values)
                    ))
                return tuple(conditions)
            finally:
                for image in images:
                    image.close()
        positive = _encode_prompt(
            encoder,
            args.text_encoder,
            args.prompt or "",
            device=gen_settings.device,
            dtype=gen_settings.runtime_dtype,
        )
        negative = _encode_prompt(
            encoder,
            args.text_encoder,
            getattr(args, "negative_prompt", "") or "",
            device=gen_settings.device,
            dtype=gen_settings.runtime_dtype,
        )
        return positive, negative

    def encode_batch_references(self, items, encoded_conditions, gen_settings):
        from library.models.qwen_image_2_1.inference_conditions import (
            _freeze_references,
            _prepare_reference_latents,
            _validate_slots,
            reference_paths,
        )

        cached: dict[tuple[tuple[str, ...], tuple[int, int]], tuple[torch.Tensor, ...]] = {}
        encoded: dict[Any, tuple[torch.Tensor, ...]] = {}
        for key, args in items:
            cache_key = (
                tuple(reference_paths(args)),
                tuple(int(value) for value in args.image_size),
            )
            references = cached.get(cache_key)
            if references is None:
                images = _freeze_references(args)
                try:
                    with qwen_sdpa_context(gen_settings.device):
                        references = _prepare_reference_latents(args, images, gen_settings.device)
                finally:
                    for image in images:
                        image.close()
                references = tuple(value.detach().cpu() for value in references)
                cached[cache_key] = references
            positive, negative = encoded_conditions[key]
            _validate_slots(positive, negative, references)
            encoded[key] = references
        return encoded

    def load_batch_dit(self, args, gen_settings):
        # Shared batch stages own release. Drain reference VAE work before DiT.
        if is_hip_device(gen_settings.device):
            empty_qwen_cache(gen_settings.device)
        return load_qwen_image_2_1_dit_for_inference(
            args,
            gen_settings.device,
            gen_settings.runtime_dtype,
        )

    def sample_batch_latent(self, loaded, args, condition, gen_settings):
        positive, negative = condition[:2]
        reference = condition[2] if len(condition) == 3 else None
        return generate_qwen_image_2_1(
            args,
            loaded[0],
            loaded[1],
            positive,
            negative,
            gen_settings.device,
            int(args.seed),
            gen_settings.runtime_dtype,
            reference=reference,
        )

    def load_batch_vae(self, args, gen_settings):
        if is_hip_device(gen_settings.device):
            empty_qwen_cache(gen_settings.device)
        return load_qwen_image_2_1_vae(
            args.vae,
            dtype=gen_settings.runtime_dtype,
            device=gen_settings.device,
        )

    def decode_batch_item(self, vae, args, latent, gen_settings):
        with torch.inference_mode(), qwen_sdpa_context(gen_settings.device):
            image = decode_latent(vae, latent)
        with closing(image):
            save_pil_image(
                args,
                image,
                seed=int(args.seed),
                png_info_factory=_build_png_info,
                prefix=get_time_flag(),
            )


_UNSUPPORTED_ANIMA_OPTIONS = {
    "pgraft": "--pgraft",
    "spectrum": "--spectrum",
    "spd": "--spd",
    "tiled_diffusion": "--tiled_diffusion",
    "dcw": "--dcw",
    "pooled_text_proj": "--pooled_text_proj",
    "ip_adapter_weight": "--ip_adapter_weight",
    "ip_image": "--ip_image",
    "ip_scale": "--ip_scale",
    "ip_image_match_size": "--ip_image_match_size",
    "easycontrol_weight": "--easycontrol_weight",
    "easycontrol_image": "--easycontrol_image",
    "easycontrol_scale": "--easycontrol_scale",
    "easycontrol_image_match_size": "--easycontrol_image_match_size",
    "soft_tokens_weight": "--soft_tokens_weight",
    "smc_cfg": "--smc_cfg",
    "compile": "--compile",
    "compile_blocks": "--compile_blocks",
    "anima_selective_lora": "--anima_selective_lora",
    "cns": "--cns",
}


def validate_qwen_image_2_1_inference_args(args, *, mode: str = "single") -> None:
    """Validate the deliberately small standalone Qwen inference contract."""
    from library.quantization.qtip_inference import validate_qtip_inference_args

    validate_qtip_inference_args(args, family="qwen_image_2_1")
    if mode not in {"single", "batch"}:
        raise SystemExit(
            "Qwen Image 2.1 standalone inference supports only single and batch modes."
        )
    from library.models.qwen_image_2_1.inference_conditions import validate_task

    validate_task(args)
    if str(getattr(args, "runtime_dtype", "bf16") or "bf16") != "bf16":
        raise SystemExit("Qwen Image 2.1 standalone inference requires BF16 runtime precision.")
    sampler = str(getattr(args, "sampler", "euler") or "euler").lower()
    if sampler != "euler":
        raise SystemExit("Qwen Image 2.1 standalone inference supports only the Euler sampler.")
    flow_shift = getattr(args, "flow_shift", None)
    if flow_shift is not None:
        raise SystemExit(
            "Qwen Image 2.1 uses automatic token-count flow shift; "
            "do not pass --flow_shift."
        )
    unsupported = [
        label
        for name, label in _UNSUPPORTED_ANIMA_OPTIONS.items()
        if getattr(args, name, None)
    ]
    if unsupported:
        raise SystemExit(
            "Qwen Image 2.1 standalone inference does not support:\n  - "
            + "\n  - ".join(unsupported)
        )
    try:
        infer_steps = int(getattr(args, "infer_steps", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid Qwen Image 2.1 infer_steps: {getattr(args, 'infer_steps', None)!r}") from exc
    if infer_steps <= 0:
        raise ValueError(f"Qwen Image 2.1 infer_steps must be positive, got {infer_steps}")
    height, width = (int(value) for value in getattr(args, "image_size", (0, 0)))
    # The family forward flattens 2x2 image patches.  The 16x VAE stride
    # therefore also needs an even latent grid, i.e. pixel dimensions %32.
    if height <= 0 or width <= 0 or height % 32 or width % 32:
        raise ValueError(
            "Qwen Image 2.1 image_size must contain positive dimensions divisible by 32; "
            f"got {(height, width)}"
        )


def _encode_prompt(
    text_encoder: torch.nn.Module,
    text_encoder_path: str,
    prompt: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokenizer = QwenImage21TokenizeStrategy(text_encoder_path)
    tokens = tokenizer.tokenize([prompt or ""])
    strategy = QwenImage21TextEncodingStrategy()
    with torch.inference_mode():
        hiddens, mask = strategy.encode_tokens(tokenizer, [text_encoder], tokens)
    return hiddens.to(device=device, dtype=dtype), mask.to(device=device, dtype=torch.bool)


def prepare_qwen_image_2_1_text(
    args,
    device: torch.device,
    runtime_dtype: torch.dtype,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Encode positive/negative prompts, then release the text encoder."""
    def encode(text_encoder):
        positive = _encode_prompt(
            text_encoder, args.text_encoder, args.prompt or "", device=device, dtype=runtime_dtype
        )
        negative = _encode_prompt(
            text_encoder,
            args.text_encoder,
            getattr(args, "negative_prompt", "") or "",
            device=device,
            dtype=runtime_dtype,
        )
        return positive, negative

    return encode_with_text_encoder(
        args, device, encode, loader=load_qwen_image_2_1_text_encoder
    )


def _load_plain_lora(args, dit: torch.nn.Module, device: torch.device, dtype: torch.dtype):
    from library.inference.plain_lora import attach_plain_lora

    return attach_plain_lora(
        args,
        dit,
        family="qwen_image_2_1",
        device=device,
        dtype=dtype,
    )


def load_qwen_image_2_1_dit_for_inference(
    args,
    device: torch.device,
    dit_weight_dtype: Optional[torch.dtype],
) -> Tuple[torch.nn.Module, Optional[Any]]:
    """Load Qwen DiT, configure attention, then attach one optional plain LoRA."""
    dtype = dit_weight_dtype or torch.bfloat16
    mode = normalize_qwen_image_2_1_attention_mode(getattr(args, "attn_mode", None))
    dit = load_qwen_image_2_1_transformer(args.dit, dtype=dtype, device=device)
    from library.quantization.qtip_inference import log_qtip_inference_summary

    network = None
    try:
        log_qtip_inference_summary(dit, family="qwen_image_2_1")
        prepare_qwen_image_2_1_attention(dit, mode, dtype=dtype, device=device)
        dit.eval().requires_grad_(False)
        network = _load_plain_lora(args, dit, device, dtype)
        if dit_triton_fusion_mode() != "off":
            from library.models.qwen_image_2_1.eager_fusion import (
                install_qwen_image_2_1_eager_fusion,
            )
            from library.ops.fusion_config import log_dit_triton_fusion_summary

            installed = install_qwen_image_2_1_eager_fusion(dit, network=network)
            log_dit_triton_fusion_summary(
                "qwen_image_2_1", installed=installed, logger_instance=logger
            )
        return dit, network
    except BaseException as error:
        # A failed LoRA/fusion setup never hands its modules to run_stage.
        runtime = FamilyInferenceRunner("qwen_image_2_1", device, cleanup=_clean_inference_memory)
        runtime.release((dit, network), error=error)
        del dit, network
        raise


def generate_qwen_image_2_1(
    args,
    dit: torch.nn.Module,
    network: Optional[Any],
    positive: tuple[torch.Tensor, ...],
    negative: tuple[torch.Tensor, ...],
    device: torch.device,
    seed: int,
    runtime_dtype: torch.dtype,
    *,
    reference: Optional[tuple[torch.Tensor, ...]] = None,
) -> torch.Tensor:
    """Run official dynamic-shift Euler sampling and return [1,64,H/16,W/16]."""
    del network  # attached hooks live on ``dit`` during sampling
    height, width = (int(value) for value in args.image_size)
    prompt = {
        "prompt": args.prompt or "",
        "negative_prompt": getattr(args, "negative_prompt", "") or "",
        "width": width,
        "height": height,
        "sample_steps": int(args.infer_steps),
        "guidance_scale": float(args.guidance_scale),
    }
    logger.info(
        "Qwen Image 2.1 sampling: steps=%s cfg=%s latent=(%s,%s)",
        prompt["sample_steps"], prompt["guidance_scale"], height // 16, width // 16,
    )
    with qwen_sdpa_context(device):
        return generate_preview(
            dit,
            prompt,
            positive,
            negative,
            reference,
            device=device,
            dtype=runtime_dtype,
            seed=int(seed),
        )


def save_qwen_image_2_1_output(
    args, latent: torch.Tensor, device: torch.device, *, original_base_name: Optional[str] = None,
) -> None:
    """Decode/save Qwen's 64-channel normalized latent with its own 16x VAE."""
    if latent.ndim != 4 or latent.shape[:2] != (1, 64):
        raise ValueError(f"Qwen Image 2.1 output latent must be [1,64,H,W], got {tuple(latent.shape)}")
    height, width = int(latent.shape[-2] * 16), int(latent.shape[-1] * 16)
    if args.output_type in {"latent", "latent_images"}:
        # Shared save_latent assumes the Anima 8x stride, so retain the same
        # metadata contract while passing Qwen's true pixel dimensions.
        old_size = args.image_size
        args.image_size = [height, width]
        try:
            save_latent(latent, args, height, width)
        finally:
            args.image_size = old_size
    if args.output_type == "latent":
        return
    from library.inference.precision import resolve_runtime_dtype

    vae_dtype = resolve_runtime_dtype(args)
    # The standalone caller releases DiT and clears its allocator before this
    # stage, so decode can use the selected runtime device without co-residency.
    logger.info("Qwen Image 2.1 VAE decoding on %s", device)
    runtime = FamilyInferenceRunner(
        "qwen_image_2_1",
        device,
        cleanup=_clean_inference_memory,
    )

    def save_decoded_image(vae):
        with torch.inference_mode(), qwen_sdpa_context(device):
            image = decode_latent(vae, latent)
        with closing(image):
            os.makedirs(args.save_path, exist_ok=True)
            stem = f"{get_time_flag()}_{args.seed}"
            if original_base_name is not None:
                stem += f"_{Path(original_base_name).name}"
            path = Path(args.save_path) / f"{stem}.png"
            image.save(path, pnginfo=_build_png_info(args, args.seed, stem))
            logger.info("Qwen Image 2.1 image saved to: %s", path)

    runtime.run_stage(
        "vae",
        lambda: load_qwen_image_2_1_vae(args.vae, dtype=vae_dtype, device=device),
        save_decoded_image,
    )
