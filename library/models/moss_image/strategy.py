"""MOSS frozen-text and effective-16x latent caching strategies."""

from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from library import cache_identity as _identity
from library.io.cache import atomic_save_safetensors, resolve_cache_path
from library.strategies.latent_cache import FamilyLatentCacheStrategy
from library.strategies.text import TextEncoderOutputsCachingStrategy
from library.strategies.text_cache import VariantSafetensorsTextCacheStrategy
from .cache_policy import (
    MOSS_HIDDEN_SIZE, MOSS_MAX_LENGTH, resolve_text_token_cap, text_cache_metadata,
    effective_quantization, validate_cache_metadata,
)
from .text import MossImageTextEncodingStrategy, MossImageTokenizeStrategy

__all__ = [
    "MossImageTokenizeStrategy", "MossImageTextEncodingStrategy",
    "MossImageTextCache", "MossImageLatentCache",
]


class MossImageTextCache(VariantSafetensorsTextCacheStrategy, TextEncoderOutputsCachingStrategy):
    MODEL_FAMILY = "moss_image"
    CACHE_LABEL = "MOSS-Image"

    def __init__(self, cache_to_disk, batch_size, skip_disk_cache_validity_check,
                 *, quantization="nf4", max_text_tokens=MOSS_MAX_LENGTH,
                 use_shuffled_caption_variants=False, encoder_path=None,
                 require_cache_identity=False):
        if batch_size == "auto":
            batch_size = 1  # Qwen GDN always executes one unpadded caption at a time.
        super().__init__(cache_to_disk, batch_size, skip_disk_cache_validity_check)
        self.use_shuffled_caption_variants = use_shuffled_caption_variants
        self.quantization = effective_quantization(encoder_path, quantization)
        self.max_text_tokens = resolve_text_token_cap(max_text_tokens)
        self.require_cache_identity = bool(require_cache_identity)

    @property
    def preprocess_batch_size(self):
        return max(1, int(self.batch_size or 1))

    @property
    def cache_suffix(self):
        return f"_moss_image_te_{self.quantization}.safetensors"

    def get_outputs_npz_path(self, image_abs_path, cache_dir=None, image_dir=None):
        return resolve_cache_path(image_abs_path, self.cache_suffix,
                                  cache_dir=cache_dir, image_dir=image_dir)

    def _validate(self, handle, path, *, require_variants=False):
        # Identity remains mandatory even when callers skip expensive checks.
        validate_cache_metadata(
            handle.metadata(), self.quantization, path, self.max_text_tokens,
        )
        keys = set(handle.keys())
        has_variants = "num_variants" in keys
        if require_variants and not has_variants:
            raise ValueError(f"MOSS caption variants are missing: {path}")
        count = int(handle.get_tensor("num_variants")) if has_variants else 0
        if has_variants and (count < 1 or "v0_intact" not in keys):
            raise ValueError(f"Invalid MOSS caption variant metadata: {path}")
        layouts = ([(f"hiddens_v{i}", f"mask_v{i}") for i in range(count)]
                   if has_variants else [("hiddens", "mask")])
        for hidden_key, mask_key in layouts:
            hidden = handle.get_slice(hidden_key)
            mask = handle.get_slice(mask_key)
            shape = hidden.get_shape()
            if (len(shape) != 2 or not 0 < shape[0] <= self.max_text_tokens
                    or shape[1] != MOSS_HIDDEN_SIZE or hidden.get_dtype() != "BF16"
                    or mask.get_shape() != [shape[0]] or mask.get_dtype() != "BOOL"):
                raise ValueError(f"Invalid MOSS text cache layout: {path}")
        rate = handle.get_tensor("caption_dropout_rate")
        if rate.ndim != 0 or rate.dtype != torch.float32 or not 0 <= rate.item() <= 1:
            raise ValueError(f"Invalid MOSS whole-caption dropout rate: {path}")
        if has_variants:
            rate = handle.get_tensor("caption_tag_dropout_rate")
            if rate.ndim != 0 or rate.dtype != torch.float32 or not 0 <= rate.item() <= 1:
                raise ValueError(f"Invalid MOSS caption tag dropout metadata: {path}")

    def load_outputs_npz(self, npz_path):
        with safe_open(npz_path, framework="pt") as handle:
            self._validate(handle, npz_path, require_variants=self.use_shuffled_caption_variants)
            keys = set(handle.keys())
            if "num_variants" in keys:
                index = self._select_variant_index(
                    int(handle.get_tensor("num_variants")),
                    multi_source="caption_multi_source" in keys,
                    v0_intact="v0_intact" in keys,
                    cache_path=npz_path,
                )
                hidden_key, mask_key = f"hiddens_v{index}", f"mask_v{index}"
            else:
                hidden_key, mask_key = "hiddens", "mask"
            return [handle.get_tensor(hidden_key), handle.get_tensor(mask_key),
                    handle.get_tensor("caption_dropout_rate")]

    @staticmethod
    def _variants_match(handle, expected):
        keys = set(handle.keys())
        count = int(handle.get_tensor("num_variants")) if "num_variants" in keys else 0
        expected_count = expected.get("expected_num_variants")
        if expected_count is not None and count != int(expected_count):
            return False
        expected_shuffle = expected.get("expected_caption_shuffle_variants")
        expected_rate = expected.get("expected_caption_tag_dropout_rate")
        expected_multi_source = expected.get("expected_multi_source")
        if not count:
            if expected_count is not None:
                return True
            if expected_multi_source:
                return False
            if expected_shuffle is not None and int(expected_shuffle) > 0:
                return False
            if expected_rate is not None and float(expected_rate) > 0:
                return False
            return True
        if expected_shuffle is not None and (
            "caption_shuffle_variants" not in keys
            or int(handle.get_tensor("caption_shuffle_variants")) != int(expected_shuffle)
        ):
            return False
        if expected_rate is not None and abs(
            float(handle.get_tensor("caption_tag_dropout_rate")) - float(expected_rate)
        ) > 1e-7:
            return False
        return expected_multi_source is None or (
            ("caption_multi_source" in keys) == bool(expected_multi_source)
        )

    def is_disk_cached_outputs_expected(
        self, npz_path, expected_keep_tokens_separator=None,
        expected_caption_sha256=None, **kwargs
    ):
        if not self.cache_to_disk or not Path(npz_path).is_file():
            return False
        expected_sha = str(expected_caption_sha256 or "").strip()
        try:
            with safe_open(npz_path, framework="pt") as handle:
                self._validate(handle, npz_path, require_variants=self.use_shuffled_caption_variants)
                if not self._variants_match(handle, kwargs):
                    return False
                metadata = handle.metadata() or {}
                if expected_sha:
                    cached_sha = str(metadata.get("caption_sha256") or "").strip()
                    if cached_sha:
                        if cached_sha != expected_sha:
                            return False
                    elif self.require_cache_identity:
                        return False
                    else:
                        _identity.warn_legacy("text encoder", npz_path)
                if expected_keep_tokens_separator is not None:
                    expected = str(expected_keep_tokens_separator or "").strip()
                    if expected or "caption_keep_tokens_separator" in metadata:
                        actual = str(metadata.get("caption_keep_tokens_separator") or "").strip()
                        if actual != expected:
                            return False
            return True
        except (OSError, ValueError, RuntimeError, KeyError, SafetensorError):
            return False

    def cache_batch_outputs(self, tokenize_strategy, models, text_encoding_strategy, batch):
        if models[0] is None:
            raise RuntimeError("Missing MOSS text cache; run text preprocessing before training")
        if getattr(models[0], "quantization", None) != self.quantization:
            raise ValueError("MOSS text encoder quantization must match the cache quantization")
        for info in batch:
            info_rate = float(getattr(info, "caption_dropout_rate", 0))
            if not 0 <= info_rate <= 1:
                raise ValueError(f"MOSS caption_dropout_rate must be in [0, 1], got {info_rate!r}")
        variants_by_info = [list(getattr(info, "caption_variants", None) or [info.caption]) for info in batch]
        captions = [caption for variants in variants_by_info for caption in variants]
        hiddens, masks = text_encoding_strategy.encode_tokens(
            tokenize_strategy, models, tokenize_strategy.tokenize(captions),
        )
        offset = 0
        for info, variants in zip(batch, variants_by_info):
            use_variants = bool(getattr(info, "cache_caption_variants", False)) or len(variants) > 1
            info_rate = float(getattr(info, "caption_dropout_rate", 0.0))
            tensors = {
                "caption_dropout_rate": torch.tensor(info_rate, dtype=torch.float32),
            }
            encoded = []
            for index, _caption in enumerate(variants):
                hidden, mask = hiddens[offset + index], masks[offset + index]
                length = int(mask.sum().item())
                encoded.append((hidden[:length].detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                                mask[:length].detach().to(device="cpu", dtype=torch.bool).contiguous()))
            if use_variants:
                tensors.update({
                    "num_variants": torch.tensor(len(variants), dtype=torch.int64),
                    "v0_intact": torch.tensor(1, dtype=torch.int8),
                    "caption_shuffle_variants": torch.tensor(
                        int(getattr(info, "caption_shuffle_variants", len(variants))), dtype=torch.int64,
                    ),
                    "caption_tag_dropout_rate": torch.tensor(
                        float(getattr(info, "caption_tag_dropout_rate", 0)), dtype=torch.float32,
                    ),
                })
                if getattr(info, "caption_multi_source", False):
                    tensors["caption_multi_source"] = torch.tensor(1, dtype=torch.int8)
                for index, (hidden, mask) in enumerate(encoded):
                    tensors[f"hiddens_v{index}"] = hidden
                    tensors[f"mask_v{index}"] = mask
            else:
                tensors.update({"hiddens": encoded[0][0], "mask": encoded[0][1]})
            if self.cache_to_disk:
                metadata = text_cache_metadata(self.quantization, self.max_text_tokens)
                if use_variants:
                    metadata["caption_shuffle_variants"] = str(
                        int(getattr(info, "caption_shuffle_variants", len(variants)))
                    )
                    metadata["caption_tag_dropout_rate"] = str(
                        float(getattr(info, "caption_tag_dropout_rate", 0))
                    )
                if hasattr(info, "keep_tokens_separator"):
                    metadata["caption_keep_tokens_separator"] = str(
                        getattr(info, "keep_tokens_separator", "") or ""
                    ).strip()
                caption_sha256 = str(getattr(info, "caption_sha256", "") or "").strip()
                if caption_sha256:
                    metadata["caption_sha256"] = caption_sha256
                atomic_save_safetensors(
                    tensors, info.text_encoder_outputs_npz, metadata=metadata, save_fn=save_file,
                )
            else:
                if use_variants:
                    max_length = max(item[0].shape[0] for item in encoded)
                    padded_hiddens = torch.zeros(
                        len(encoded), max_length, MOSS_HIDDEN_SIZE, dtype=torch.bfloat16,
                    )
                    padded_masks = torch.zeros(len(encoded), max_length, dtype=torch.bool)
                    for index, (hidden, mask) in enumerate(encoded):
                        padded_hiddens[index, :hidden.shape[0]] = hidden
                        padded_masks[index, :mask.shape[0]] = mask
                    info.text_encoder_outputs = {
                        "__text_cache_caption_variants__": True,
                        "hiddens": padded_hiddens,
                        "mask": padded_masks,
                        "caption_multi_source": bool(getattr(info, "caption_multi_source", False)),
                        "caption_dropout_rate": torch.tensor(info_rate, dtype=torch.float32),
                    }
                else:
                    info.text_encoder_outputs = [tensors["hiddens"], tensors["mask"], tensors["caption_dropout_rate"]]
            offset += len(variants)

    def select_in_memory_outputs(self, outputs):
        if not isinstance(outputs, dict) or not outputs.get("__text_cache_caption_variants__"):
            return outputs
        index = self._select_variant_index(
            int(outputs["hiddens"].shape[0]),
            multi_source=bool(outputs["caption_multi_source"]), v0_intact=True,
        )
        return [outputs["hiddens"][index], outputs["mask"][index], outputs["caption_dropout_rate"]]


class MossImageLatentCache(FamilyLatentCacheStrategy):
    def __init__(
        self,
        cache_to_disk,
        batch_size,
        skip_disk_cache_validity_check,
        *,
        cache_identity=None,
        require_cache_identity=False,
        encode_by_vae=None,
    ):
        from .latent import encode_moss_latents

        super().__init__(
            cache_to_disk,
            batch_size,
            skip_disk_cache_validity_check,
            model_family="moss_image",
            encode_by_vae=encode_by_vae or encode_moss_latents,
            cache_identity=cache_identity,
            require_cache_identity=require_cache_identity,
        )

    def cache_batch_latents(self, vae, image_infos, flip_aug, alpha_mask, random_crop):
        parameter = next(vae.parameters())
        self._default_cache_batch_latents(
            lambda images: self.encode_vae(vae, images).to("cpu"),
            parameter.device, parameter.dtype, image_infos, flip_aug, alpha_mask,
            random_crop, multi_resolution=True,
        )
