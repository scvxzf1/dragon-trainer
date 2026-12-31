"""Standalone MOSS-Image inference using the training family contracts."""

from __future__ import annotations

import torch

from library.inference.family_runner import FamilyInferenceRunner
from library.inference.family_output import save_pil_image
from library.inference.output import _build_png_info
from library.inference.precision import resolve_runtime_dtype, resolve_text_encoder_dtype
from library.inference.family_runtime import validate_family_inference_options
from library.models.moss_image.sampling import generate_moss_image
from library.models.moss_image.strategy import MossImageTextEncodingStrategy, MossImageTokenizeStrategy
from library.models.moss_image.text_encoder_runtime import load_moss_text_encoder
from library.models.moss_image.training_preview import decode_moss_latent, validate_moss_sampling_backend
from library.models.moss_image.weights import load_moss_transformer, load_moss_vae
from library.runtime.device import clean_memory_on_device
from networks.attention_dispatch import sdpa_backend_context


def _validate_moss_flash_precision(args, dtype=None):
    if getattr(args, "attn_mode", "torch") != "flash":
        return
    precision = getattr(args, "runtime_dtype", None) or getattr(args, "mixed_precision", "bf16")
    if str(precision).strip().lower() != "bf16" or (dtype is not None and dtype != torch.bfloat16):
        raise SystemExit("MOSS-Image attn_mode=flash requires BF16 runtime precision.")


def _load_moss_dit(args, dtype, device):
    _validate_moss_flash_precision(args, dtype)
    from library.models.moss_image.triton_ops import configure_moss_triton_fusion
    from library.ops.fusion_config import log_dit_triton_fusion_summary, pack_fusion_enabled
    from library.quantization.qtip_inference import log_qtip_inference_summary

    configure_moss_triton_fusion(getattr(args, "moss_triton_fusion", "off"))
    validate_moss_sampling_backend(device)
    dit = load_moss_transformer(args.dit, dtype=dtype, device=device)
    # Fresh MOSS blocks already use the shared torch SDPA dispatcher.
    attn_mode = getattr(args, "attn_mode", "torch")
    if attn_mode != "torch":
        dit.set_attn_mode(attn_mode)

    log_qtip_inference_summary(dit, family="moss_image")
    log_dit_triton_fusion_summary("moss_image")
    if pack_fusion_enabled() and not getattr(dit, "_qtip_family", None):
        dit.requires_grad_(False)
    return dit


def _load_moss_dit_with_lora(args, dtype, device):
    from library.inference.plain_lora import attach_plain_lora

    dit = _load_moss_dit(args, dtype, device)
    if not getattr(args, "lora_weight", None):
        return dit, None
    try:
        if hasattr(dit, "eval"):
            dit.eval()
        if hasattr(dit, "requires_grad_"):
            dit.requires_grad_(False)
        network = attach_plain_lora(
            args, dit, family="moss_image", device=device, dtype=dtype
        )
        return dit, network
    except BaseException:
        del dit
        clean_memory_on_device(device)
        raise


class MossImageInferenceRunner:
    family = "moss_image"
    supports_reference_conditioning = False

    @staticmethod
    def validate(args, *, mode: str = "single") -> None:
        from library.quantization.qtip_inference import validate_qtip_inference_args

        validate_qtip_inference_args(args, family="moss_image")
        validate_family_inference_options(args, "moss_image")
        if mode not in {"single", "batch"}:
            raise SystemExit("MOSS-Image standalone inference supports only single and batch modes.")
        if str(getattr(args, "sampler", "euler") or "euler").lower() != "euler":
            raise SystemExit("MOSS-Image standalone inference supports only the Euler sampler.")
        _validate_moss_flash_precision(args)
        height, width = (int(value) for value in args.image_size)
        if height <= 0 or width <= 0 or height % 16 or width % 16:
            raise ValueError("MOSS-Image image_size must be positive and divisible by 16")
        configured_device = getattr(args, "device", None)
        if configured_device is not None:
            MossImageInferenceRunner._validate_text_encoder_config(
                args,
                MossImageInferenceRunner._resolve_text_encoder_device(
                    args,
                    configured_device,
                ),
            )

    @staticmethod
    def prepare(args, *, mode: str = "single") -> None:
        return None

    @staticmethod
    def _resolve_text_encoder_device(args, fallback_device):
        if getattr(args, "text_encoder_cpu", False):
            return torch.device("cpu")
        return torch.device(fallback_device)

    @staticmethod
    def _validate_text_encoder_config(args, text_encoder_device):
        from library.models.component_loader_utils import is_prequantized_hf_dir
        from library.models.moss_image.cache_policy import MOSS_TE_QUANTIZATIONS, is_comfy_w4a8

        quantization = str(
            getattr(args, "moss_te_quantization", "nf4") or "nf4"
        ).lower()
        if quantization not in MOSS_TE_QUANTIZATIONS:
            raise ValueError(
                "MOSS-Image text encoder quantization must be 'nf4', 'bf16', or 'auto'"
            )
        if resolve_text_encoder_dtype(args) != torch.bfloat16:
            raise SystemExit(
                "MOSS-Image text encoding requires BF16 compute; "
                "set --text_encoder_dtype bf16."
            )
        te_path = getattr(args, "text_encoder", "") or ""
        if (quantization == "nf4" and text_encoder_device.type != "cuda"
                and not is_prequantized_hf_dir(te_path) and not is_comfy_w4a8(te_path)):
            raise SystemExit(
                "MOSS-Image NF4 text encoding requires a CUDA text-encoder "
                "stage; use --moss_te_quantization bf16 for CPU inference."
            )

    @staticmethod
    def _load_text_encoder(args, text_encoder_device):
        return load_moss_text_encoder(
            args.text_encoder,
            dtype=resolve_text_encoder_dtype(args),
            device=text_encoder_device,
            quantization=getattr(args, "moss_te_quantization", "nf4"),
        )

    @staticmethod
    def _encode_prompt(encoder, args, device, dtype, prompt: str):
        tokenizer = MossImageTokenizeStrategy(
            args.text_encoder,
            int(getattr(args, "max_token_length", None) or 4096),
        )
        tokens = tokenizer.tokenize(prompt)
        with sdpa_backend_context("torch"):
            values = MossImageTextEncodingStrategy().encode_tokens(tokenizer, [encoder], tokens)
        return (
            values[0].to(device=device, dtype=dtype),
            values[1].to(device=device),
        )

    def _encode_conditions(self, encoder, args, device, dtype):
        cond = self._encode_prompt(
            encoder,
            args,
            device,
            dtype,
            args.prompt or "",
        )
        uncond = None
        if float(args.guidance_scale) != 1.0:
            uncond = self._encode_prompt(
                encoder,
                args,
                device,
                dtype,
                getattr(args, "negative_prompt", "") or "",
            )
        return cond, uncond

    def batch_condition_key(self, args):
        use_cfg = float(args.guidance_scale) != 1.0
        return (
            args.prompt or "",
            (getattr(args, "negative_prompt", "") or "") if use_cfg else None,
            use_cfg,
            int(getattr(args, "max_token_length", None) or 4096),
            str(resolve_text_encoder_dtype(args)),
        )

    def load_batch_text(self, args, gen_settings):
        text_encoder_device = self._resolve_text_encoder_device(args, gen_settings.device)
        self._validate_text_encoder_config(args, text_encoder_device)
        return self._load_text_encoder(args, text_encoder_device)

    def encode_batch_condition(self, encoder, args, gen_settings):
        return self._encode_conditions(
            encoder,
            args,
            gen_settings.device,
            gen_settings.runtime_dtype,
        )

    def load_batch_dit(self, args, gen_settings):
        return _load_moss_dit_with_lora(args, gen_settings.runtime_dtype, gen_settings.device)

    def sample_batch_latent(self, loaded, args, condition, gen_settings):
        cond, uncond = condition
        return generate_moss_image(
            loaded[0],
            cond,
            uncond,
            height=int(args.image_size[0]),
            width=int(args.image_size[1]),
            sample_steps=int(args.infer_steps),
            guidance_scale=float(args.guidance_scale),
            flow_shift=float(getattr(args, "flow_shift", 5.0) or 5.0),
            seed=int(args.seed),
            device=gen_settings.device,
            dtype=gen_settings.runtime_dtype,
            uncond_skip_layers=tuple(getattr(args, "uncond_skip_layers", (22,))),
        )

    def load_batch_vae(self, args, gen_settings):
        return load_moss_vae(
            args.vae,
            dtype=gen_settings.runtime_dtype,
            device=gen_settings.device,
        )

    def decode_batch_item(self, vae, args, latent, gen_settings):
        save_pil_image(
            args,
            decode_moss_latent(vae, latent),
            seed=int(args.seed),
            png_info_factory=_build_png_info,
            prefix="moss_image",
        )

    def generate_latent(self, args, gen_settings):
        self.validate(args)
        device = gen_settings.device
        dtype = gen_settings.runtime_dtype
        text_encoder_device = self._resolve_text_encoder_device(args, device)
        self._validate_text_encoder_config(args, text_encoder_device)
        runtime = FamilyInferenceRunner(
            self.family,
            device,
            cleanup=clean_memory_on_device,
        )
        cond, uncond = runtime.run_text(
            lambda: self._load_text_encoder(args, text_encoder_device),
            lambda encoder: self._encode_conditions(
                encoder,
                args,
                device,
                dtype,
            ),
        )
        return runtime.run_stage(
            "dit",
            lambda: _load_moss_dit_with_lora(args, dtype, device),
            lambda loaded: generate_moss_image(
                loaded[0],
                cond,
                uncond,
                height=int(args.image_size[0]),
                width=int(args.image_size[1]),
                sample_steps=int(args.infer_steps),
                guidance_scale=float(args.guidance_scale),
                flow_shift=float(
                    getattr(args, "flow_shift", 5.0) or 5.0
                ),
                seed=int(args.seed),
                device=device,
                dtype=dtype,
                uncond_skip_layers=tuple(
                    getattr(args, "uncond_skip_layers", (22,))
                ),
            ),
        )

    def save_output(self, args, latent, device):
        if args.output_type in {"latent", "latent_images"}:
            from library.inference.output import save_latent

            save_latent(
                latent,
                args,
                int(args.image_size[0]),
                int(args.image_size[1]),
            )
        if args.output_type == "latent":
            return
        runtime = FamilyInferenceRunner(
            self.family,
            device,
            cleanup=clean_memory_on_device,
        )
        runtime.run_stage(
            "vae",
            lambda: load_moss_vae(args.vae, dtype=resolve_runtime_dtype(args), device=device),
            lambda vae: save_pil_image(
                args,
                decode_moss_latent(vae, latent),
                seed=int(args.seed),
                png_info_factory=_build_png_info,
                prefix="moss_image",
            ),
        )
