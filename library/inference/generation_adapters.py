"""Generation settings, tiling helpers, and optional adapter setup."""

import argparse
import logging
import math
import random
import sys
from typing import List, Tuple

import torch

from library.inference.precision import resolve_runtime_dtype


# Keep the historical logger name so logging configuration and logger-level
# monkeypatches aimed at ``library.inference.generation`` continue to apply.
logger = logging.getLogger("library.inference.generation")
_DEFAULT_LOGGER = logger
_DEFAULT_RESOLVE_RUNTIME_DTYPE = resolve_runtime_dtype


def _get_generation_logger():
    generation = sys.modules.get("library.inference.generation")
    generation_logger = getattr(generation, "logger", _DEFAULT_LOGGER)
    if generation_logger is not _DEFAULT_LOGGER:
        return generation_logger
    return logger


def _resolve_runtime_dtype(args):
    generation = sys.modules.get("library.inference.generation")
    generation_resolver = getattr(
        generation, "resolve_runtime_dtype", _DEFAULT_RESOLVE_RUNTIME_DTYPE
    )
    if generation_resolver is not _DEFAULT_RESOLVE_RUNTIME_DTYPE:
        return generation_resolver(args)
    return resolve_runtime_dtype(args)


class GenerationSettings:
    def __init__(self, device: torch.device, runtime_dtype: torch.dtype):
        self.device = device
        self.runtime_dtype = runtime_dtype


def get_generation_settings(args: argparse.Namespace) -> GenerationSettings:
    device = torch.device(args.device)
    runtime_dtype = _resolve_runtime_dtype(args)
    _get_generation_logger().info(
        "Using device: %s, DiT/VAE runtime precision: %s",
        device,
        getattr(args, "runtime_dtype", "bf16"),
    )
    return GenerationSettings(device=device, runtime_dtype=runtime_dtype)


def resolve_seed(args: argparse.Namespace) -> int:
    """Return the seed to use: ``args.seed`` if set, else a fresh random one.

    Pure — does **not** mutate ``args``. Callers that need ``args.seed`` set for
    downstream saving (filename / metadata) should assign the return value
    themselves. ``generate()`` resolves a seed this way per call without writing
    back to the namespace, so one namespace is safe to reuse across calls.
    """
    return args.seed if args.seed is not None else random.randint(0, 2**32 - 1)


# region Tiling helpers


def compute_tile_positions(
    h_latent: int, w_latent: int, tile_size: int, overlap: int
) -> List[Tuple[int, int]]:
    """Compute (y, x) start positions for overlapping tiles covering the full latent grid."""
    stride = tile_size - overlap
    positions = []
    y = 0
    while y < h_latent:
        if y + tile_size > h_latent:
            y = h_latent - tile_size  # clamp last row
        x = 0
        while x < w_latent:
            if x + tile_size > w_latent:
                x = w_latent - tile_size  # clamp last column
            positions.append((y, x))
            if x + tile_size >= w_latent:
                break
            x += stride
        if y + tile_size >= h_latent:
            break
        y += stride
    return positions


def create_tile_blend_weight(
    tile_h: int,
    tile_w: int,
    overlap: int,
    y: int,
    x: int,
    h_latent: int,
    w_latent: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a (1, 1, 1, tile_h, tile_w) blend weight with cosine ramps on overlapping edges."""
    weight = torch.ones(1, 1, 1, tile_h, tile_w, device=device, dtype=dtype)
    if overlap <= 0:
        return weight

    # Precompute cosine ramp: (1 - cos(pi * t)) / 2 for t in [0, 1]
    ramp = torch.linspace(0.0, 1.0, overlap, device=device, dtype=dtype)
    ramp = (1.0 - torch.cos(math.pi * ramp)) / 2.0

    # Top edge
    if y > 0:
        weight[:, :, :, :overlap, :] *= ramp[None, None, None, :, None]
    # Bottom edge
    if y + tile_h < h_latent:
        weight[:, :, :, -overlap:, :] *= ramp.flip(0)[None, None, None, :, None]
    # Left edge
    if x > 0:
        weight[:, :, :, :, :overlap] *= ramp[None, None, None, None, :]
    # Right edge
    if x + tile_w < w_latent:
        weight[:, :, :, :, -overlap:] *= ramp.flip(0)[None, None, None, None, :]

    return weight


# endregion


def _setup_ip_adapter(args, anima, device):
    ip_weight = getattr(args, "ip_adapter_weight", None)
    ip_image = getattr(args, "ip_image", None)
    if ip_weight is None and ip_image is None:
        return None
    if ip_weight is None or ip_image is None:
        raise ValueError(
            "--ip_adapter_weight and --ip_image must be passed together "
            f"(got ip_adapter_weight={ip_weight!r}, ip_image={ip_image!r})"
        )

    from PIL import Image
    from torchvision import transforms

    from networks.methods.ip_adapter import create_network_from_weights
    from library.vision import encode_pe_from_imageminus1to1, load_pe_encoder
    runtime_dtype = _resolve_runtime_dtype(args)

    # Aspect-match: snap --image_size to the CONSTANT_TOKEN_BUCKETS entry whose
    # aspect is closest to the reference. Done BEFORE encoding so the same
    # aspect drives both the generated latent and the PE-side bucket pick.
    if getattr(args, "ip_image_match_size", False):
        from library.datasets.buckets import CONSTANT_TOKEN_BUCKETS

        with Image.open(ip_image) as _ref_for_size:
            _rw, _rh = _ref_for_size.size
        _target = _rw / _rh
        _best_wh = min(
            CONSTANT_TOKEN_BUCKETS, key=lambda wh: abs((wh[0] / wh[1]) - _target)
        )
        # check_inputs reads args.image_size as [H, W].
        args.image_size = [_best_wh[1], _best_wh[0]]
        _get_generation_logger().info(
            f"IP-Adapter: image_size auto-picked from ref (aspect w/h={_target:.3f}) "
            f"-> {tuple(args.image_size)} (HxW)"
        )

    create_kwargs = {}
    if getattr(args, "ip_scale", None) is not None:
        create_kwargs["ip_scale"] = float(args.ip_scale)

    network, _sd = create_network_from_weights(
        multiplier=1.0,
        file=ip_weight,
        ae=None,
        text_encoders=None,
        unet=anima,
        **create_kwargs,
    )
    network.load_weights(ip_weight)
    network.to(device, dtype=runtime_dtype)
    network.apply_to(text_encoders=None, unet=anima)

    img = Image.open(ip_image).convert("RGB")
    tfm = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    )
    img_t = (
        tfm(img).unsqueeze(0).to(device, dtype=runtime_dtype)
    )  # [1, 3, H, W] in [-1, 1]

    with torch.no_grad():
        if getattr(network, "pe_lora_enabled", False):
            # PE-LoRA path: encoder lives on the network with LoRA active.
            ip_features = network.encode_images(img_t)  # [1, T_pe, d_enc]
        else:
            bundle = load_pe_encoder(
                device, name=network.encoder_name, dtype=runtime_dtype
            )
            feats_list = encode_pe_from_imageminus1to1(bundle, img_t, same_bucket=True)
            ip_features = torch.stack(feats_list, dim=0)  # [1, T_pe, d_enc]
            # Drop the local encoder before set_ip_tokens — the resampler is
            # the only thing left that reads ip_features.
            del bundle, feats_list
        ip_tokens = network.encode_ip_tokens(ip_features.to(runtime_dtype))

    network.set_ip_tokens(ip_tokens)
    # K/V are now cached per-block on the cross-attn modules — the PE encoder
    # is dead weight for the rest of generation. Drop it and reclaim VRAM
    # before the diffusion forward starts.
    if getattr(network, "pe_lora_enabled", False):
        network.release_encoder()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _get_generation_logger().info(
        f"IP-Adapter: loaded {ip_weight} (encoder={network.encoder_name}, "
        f"K={network.num_ip_tokens}, scale={network.get_effective_scale():.3f})"
    )
    # Stash on anima so the caller can keep the network alive for the duration
    # of generation (Python won't GC it while it's reachable from the model).
    anima._ip_adapter_network = network
    return network


def _setup_easycontrol(args, anima, device, shared_models):
    """Load EasyControl weights, VAE-encode the reference image, prime cond KV cache.

    The cond stream is deterministic across denoising steps (cond_temb at t=0,
    no dependence on noisy target, frozen DiT + frozen LoRA), so we run it
    once via ``network.precompute_cond_kv()`` and reuse the per-block
    (K_c, V_c) tensors for every step and every CFG branch — the patched
    Block.forward then bypasses the cond stream entirely.
    """
    from library.anima.inference_references import (
        easycontrol_reference, encode_easycontrol_reference, load_easycontrol_vae,
        select_easycontrol_size,
    )

    ec_image = easycontrol_reference(args)
    if ec_image is None:
        return None
    ec_weight = args.easycontrol_weight
    from networks.methods.easycontrol import create_network_from_weights
    runtime_dtype = _resolve_runtime_dtype(args)
    cond_latent = (shared_models or {}).get("easycontrol_latent")
    if cond_latent is None:
        select_easycontrol_size(args, ec_image)

    create_kwargs = {}
    if getattr(args, "easycontrol_scale", None) is not None:
        create_kwargs["cond_scale"] = float(args.easycontrol_scale)

    network, _sd = create_network_from_weights(
        multiplier=1.0,
        file=ec_weight,
        ae=None,
        text_encoders=None,
        unet=anima,
        **create_kwargs,
    )
    network.load_weights(ec_weight)
    network.to(device, dtype=runtime_dtype)
    network.apply_to(text_encoders=None, unet=anima)

    if cond_latent is None:
        shared_vae = (shared_models or {}).get("vae")
        vae = shared_vae if shared_vae is not None else load_easycontrol_vae(args, device, runtime_dtype)
        try:
            cond_latent = encode_easycontrol_reference(args, ec_image, vae, device, runtime_dtype)
        finally:
            if shared_vae is None:
                vae.to("cpu")
                del vae
                torch.cuda.empty_cache()

    network.set_cond(cond_latent.to(device, dtype=runtime_dtype))
    # KV cache: walk the cond stream once and pin per-block (K_c, V_c). Every
    # subsequent denoising step (and CFG branch) feeds these into target's
    # extended self-attention without re-running the cond stream.
    network.precompute_cond_kv()
    _get_generation_logger().info(
        f"EasyControl: loaded {ec_weight} "
        f"(r={network.cond_lora_dim}, scale={network.get_effective_scale():.3f}, kv-cached)"
    )
    anima._easycontrol_network = network
    return network
