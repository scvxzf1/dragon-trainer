"""Lazy Z-Image strategy plugin."""

from __future__ import annotations

from library.models.family_plugins import TextPreprocessSpec


class ZImagePlugin:
    family = "z_image"

    text_preprocess_spec = TextPreprocessSpec(
        runner="module",
        module="scripts.z_image.preprocess_te_cache",
        qwen3_config_key="qwen3",
        qwen3_default="models/diffusion_models/Z-Image",
    )

    def load_preprocess_vae(self, args, dtype):
        from library.models.z_image.weights import load_z_image_vae

        return load_z_image_vae(args.vae, dtype=dtype, device="cpu"), self.encode_vae

    def encode_vae(self, vae, pixels):
        from library.models.z_image.latent import encode_z_image_latents

        return encode_z_image_latents(vae, pixels)

    def compute_noise_pred_and_target(
        self, trainer, ctx, latents, batch, text_encoder_conds, *, is_train=True
    ):
        from library.training.flow_step import run_family_flow_step

        return run_family_flow_step(
            trainer,
            ctx,
            self,
            latents,
            batch,
            text_encoder_conds,
            is_train=is_train,
        )

    def sample_sigmas(self, batch_size, height, width, args, device, *, context):
        import torch

        from library.models.z_image.family import shifted_uniform_sigmas
        from library.models.family_registry import get_model_family_spec

        spec = get_model_family_spec(self.family)
        return shifted_uniform_sigmas(
            batch_size,
            device=device,
            dtype=torch.float32,
            shift=float(
                getattr(args, "discrete_flow_shift", spec.image_test_flow_shift_default)
                or spec.image_test_flow_shift_default
            ),
        )

    def prepare_conditions(self, batch, conditions, *, context, is_train):
        from library.models.z_image.family import _prepare_text_conditions

        return _prepare_text_conditions(
            context.trainer,
            context.train_context,
            batch,
            conditions,
            is_train=is_train,
        )

    def forward_velocity_4d(self, dit, noisy_4d, conditions, sigmas, *, context):
        from library.models.z_image.family import forward_for_loss

        return forward_for_loss(
            dit, noisy_4d.unsqueeze(2), conditions, sigmas
        ).squeeze(2)

    def build_inference_runner(self, args):
        from library.models.z_image.inference_runner import ZImageInferenceRunner

        return ZImageInferenceRunner()

    def decode_preview_samples(
        self,
        accelerator,
        args,
        vae,
        *,
        dit=None,
        network=None,
    ):
        from library.models.z_image.training_preview import decode_pending_samples
        from library.training.preview_live_decode import decode_live_preview

        return decode_live_preview(
            accelerator,
            args,
            vae,
            dit=dit,
            network=network,
            decode_pending_samples=decode_pending_samples,
        )

    def decode_pending_samples(self, accelerator, args, vae):
        from library.models.z_image.training_preview import decode_pending_samples

        return decode_pending_samples(accelerator, args, vae)

    def build_tokenize_strategy(self, args):
        from library.models.z_image.strategy import ZImageTokenizeStrategy

        return ZImageTokenizeStrategy(args.qwen3)

    def build_text_encoding_strategy(self, args):
        from library.models.z_image.strategy import ZImageTextEncodingStrategy

        return ZImageTextEncodingStrategy()

    def build_latent_cache_strategy(self, args):
        from library.models.z_image.strategy import ZImageLatentsCachingStrategy
        from library import cache_identity

        return ZImageLatentsCachingStrategy(
            args.cache_latents_to_disk,
            args.vae_batch_size,
            args.skip_cache_check,
            encode_by_vae=self.encode_vae,
            cache_identity=cache_identity.latent_cache_identity(
                family=self.family, vae=getattr(args, "vae", None)
            ),
            require_cache_identity=bool(getattr(args, "require_cache_identity", False)),
        )

    def build_text_cache_strategy(self, args, weight_dtype):
        from library.models.z_image.strategy import ZImageTextEncoderOutputsCachingStrategy

        return ZImageTextEncoderOutputsCachingStrategy(
            args.cache_text_encoder_outputs_to_disk,
            args.text_encoder_batch_size,
            args.skip_cache_check,
            use_shuffled_caption_variants=getattr(
                args, "use_shuffled_caption_variants", False
            ),
            identity_inputs={
                "text_encoder": getattr(args, "qwen3", None),
                "compute_dtype": weight_dtype,
            },
            require_cache_identity=bool(getattr(args, "require_cache_identity", False)),
        )

    def load_text_encoder(self, args, weight_dtype):
        from library.training.model_loading import _load_z_image_text_encoder

        return _load_z_image_text_encoder(args, weight_dtype)

    def load_vae(self, args, weight_dtype):
        from library.training.model_loading import _load_z_image_vae

        return _load_z_image_vae(args, weight_dtype)

    def default_lora_target_kwargs(self, preset="attn_mlp"):
        from library.models.z_image.lora_targets import z_image_target_kwargs

        return z_image_target_kwargs(preset=preset)


PLUGIN = ZImagePlugin()
