"""Standalone Z-Image inference using the family preview contract."""

from __future__ import annotations

import torch

from library.inference.family_runner import FamilyInferenceRunner
from library.inference.family_output import save_pil_image
from library.inference.output import _build_png_info
from library.models.z_image.attention_backend import prepare_z_image_attention
from library.models.z_image.strategy import ZImageTextEncodingStrategy, ZImageTokenizeStrategy
from library.models.z_image.training_preview import generate_z_image
from library.models.z_image.weights import (
    load_z_image_text_encoder,
    load_z_image_transformer,
    load_z_image_vae,
)
from library.training.preview_decode import decode_z_image_latent
from library.inference.precision import resolve_runtime_dtype, resolve_text_encoder_dtype
from library.inference.family_runtime import validate_family_inference_options
from library.runtime.device import clean_memory_on_device


def _load_z_image_dit(args, dtype, device):
    dit = load_z_image_transformer(args.dit, dtype=dtype, device=device).eval().requires_grad_(False)
    from library.quantization.qtip_inference import log_qtip_inference_summary

    log_qtip_inference_summary(dit, family="z_image")
    from library.ops.fusion_config import log_dit_triton_fusion_summary

    log_dit_triton_fusion_summary("z_image")
    return dit


def _load_z_image_dit_with_lora(args, dtype, device):
    from library.inference.plain_lora import attach_plain_lora

    dit = _load_z_image_dit(args, dtype, device)
    try:
        network = attach_plain_lora(
            args, dit, family="z_image", device=device, dtype=dtype
        )
        prepare_z_image_attention(
            dit,
            getattr(args, "attn_mode", "torch"),
            dtype=dtype,
        )
        return dit, network
    except BaseException:
        del dit
        clean_memory_on_device(device)
        raise


class ZImageInferenceRunner:
    family = "z_image"
    supports_reference_conditioning = False

    @staticmethod
    def validate(args, *, mode: str = "single") -> None:
        from library.quantization.qtip_inference import validate_qtip_inference_args

        validate_qtip_inference_args(args, family="z_image")
        validate_family_inference_options(args, "z_image")
        if mode not in {"single", "batch"}:
            raise SystemExit("Z-Image standalone inference supports only single and batch modes.")
        if str(getattr(args, "sampler", "euler") or "euler").lower() != "euler":
            raise SystemExit("Z-Image standalone inference supports only the Euler sampler.")
        height, width = (int(value) for value in args.image_size)
        if height <= 0 or width <= 0 or height % 16 or width % 16:
            raise ValueError("Z-Image image_size must be positive and divisible by 16")

    @staticmethod
    def prepare(args, *, mode: str = "single") -> None:
        return None

    @staticmethod
    def _resolve_text_encoder_device(args, device):
        if getattr(args, "text_encoder_cpu", False):
            return torch.device("cpu")
        return torch.device(device)

    @staticmethod
    def _load_text_encoder(args, device="cpu"):
        text_encoder_device = ZImageInferenceRunner._resolve_text_encoder_device(
            args,
            device,
        )
        return load_z_image_text_encoder(
            args.text_encoder,
            dtype=resolve_text_encoder_dtype(args),
            device=text_encoder_device,
        )

    @staticmethod
    def _encode_prompt(encoder, args, device, dtype, prompt: str):
        tokenizer = ZImageTokenizeStrategy(args.text_encoder)
        strategy = ZImageTextEncodingStrategy()
        values = strategy.encode_tokens(
            tokenizer,
            [encoder],
            tokenizer.tokenize(prompt),
        )
        hiddens, mask = values
        return [hiddens.to(device=device, dtype=dtype)[0][mask[0].bool()]]

    def _encode_conditions(self, encoder, args, device, dtype):
        cond = self._encode_prompt(
            encoder,
            args,
            device,
            dtype,
            args.prompt or "",
        )
        uncond = None
        if float(args.guidance_scale) > 0:
            uncond = self._encode_prompt(
                encoder,
                args,
                device,
                dtype,
                getattr(args, "negative_prompt", "") or "",
            )
        return cond, uncond

    def batch_condition_key(self, args):
        use_cfg = float(args.guidance_scale) > 0
        return (
            args.prompt or "",
            (getattr(args, "negative_prompt", "") or "") if use_cfg else None,
            use_cfg,
            str(resolve_text_encoder_dtype(args)),
        )

    def load_batch_text(self, args, gen_settings):
        return self._load_text_encoder(args, gen_settings.device)

    def encode_batch_condition(self, encoder, args, gen_settings):
        return self._encode_conditions(
            encoder,
            args,
            gen_settings.device,
            gen_settings.runtime_dtype,
        )

    def load_batch_dit(self, args, gen_settings):
        return _load_z_image_dit_with_lora(args, gen_settings.runtime_dtype, gen_settings.device)

    def sample_batch_latent(self, loaded, args, condition, gen_settings):
        cond, uncond = condition
        return generate_z_image(
            loaded[0],
            cond,
            uncond,
            height=int(args.image_size[0]),
            width=int(args.image_size[1]),
            sample_steps=int(args.infer_steps),
            guidance_scale=float(args.guidance_scale),
            flow_shift=float(getattr(args, "flow_shift", 6.0) or 6.0),
            seed=int(args.seed),
            device=gen_settings.device,
            dtype=gen_settings.runtime_dtype,
        )

    def load_batch_vae(self, args, gen_settings):
        return load_z_image_vae(
            args.vae,
            dtype=gen_settings.runtime_dtype,
            device=gen_settings.device,
        )

    def decode_batch_item(self, vae, args, latent, gen_settings):
        save_pil_image(
            args,
            decode_z_image_latent(vae, latent.to(device=gen_settings.device)),
            seed=int(args.seed),
            png_info_factory=_build_png_info,
            prefix="z_image",
        )

    def generate_latent(self, args, gen_settings):
        self.validate(args)
        device = gen_settings.device
        dtype = gen_settings.runtime_dtype
        runtime = FamilyInferenceRunner(
            self.family,
            device,
            cleanup=clean_memory_on_device,
        )
        cond, uncond = runtime.run_text(
            lambda: self._load_text_encoder(args, device),
            lambda encoder: self._encode_conditions(
                encoder,
                args,
                device,
                dtype,
            ),
        )
        return runtime.run_stage(
            "dit",
            lambda: _load_z_image_dit_with_lora(args, dtype, device),
            lambda loaded: generate_z_image(
                loaded[0],
                cond,
                uncond,
                height=int(args.image_size[0]),
                width=int(args.image_size[1]),
                sample_steps=int(args.infer_steps),
                guidance_scale=float(args.guidance_scale),
                flow_shift=float(
                    getattr(args, "flow_shift", 6.0) or 6.0
                ),
                seed=int(args.seed),
                device=device,
                dtype=dtype,
            ),
        )

    def save_output(self, args, latent, device):
        if args.output_type in {"latent", "latent_images"}:
            from library.inference.output import save_latent

            save_latent(latent, args, int(args.image_size[0]), int(args.image_size[1]))
        if args.output_type == "latent":
            return
        runtime = FamilyInferenceRunner(
            self.family,
            device,
            cleanup=clean_memory_on_device,
        )
        runtime.run_stage(
            "vae",
            lambda: load_z_image_vae(args.vae, dtype=resolve_runtime_dtype(args), device=device),
            lambda vae: save_pil_image(
                args,
                decode_z_image_latent(vae, latent),
                seed=int(args.seed),
                png_info_factory=_build_png_info,
                prefix="z_image",
            ),
        )
