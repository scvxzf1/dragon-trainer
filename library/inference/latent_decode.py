"""Standalone latent-file decoding through the selected model family's VAE."""

import copy
import logging
import os

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from library.env import resolve_model_family
from library.inference.output import save_images, save_latent, save_output
from library.inference.precision import resolve_runtime_dtype
from library.models.family_registry import dispatch_model_family

logger = logging.getLogger(__name__)


def _read_latent_file(path):
    if os.path.splitext(path)[1] != ".safetensors":
        return torch.load(path, map_location="cpu"), {}
    latent = load_file(path)["latent"]
    with safe_open(path, framework="pt") as handle:
        metadata = handle.metadata() or {}
    logger.info("Loaded metadata: %s", metadata)
    return latent, metadata


def _decode_shared_latent_files(args, device):
    from library.models import qwen_vae as qwen_image_autoencoder_kl

    records = []
    for path in args.latent_path:
        latent, metadata = _read_latent_file(path)
        seed = int(metadata.get("seeds", 0))
        if "height" in metadata and "width" in metadata:
            args.image_size = [int(metadata["height"]), int(metadata["width"])]
        logger.info("Loaded latent from %s. Shape: %s", path, latent.shape)
        if latent.ndim == 5:
            if latent.shape[0] != 1:
                raise ValueError(
                    f"Latent batch size must be 1 for decode path, got "
                    f"shape {tuple(latent.shape)} from {path}"
                )
            latent = latent.squeeze(0)
        records.append((os.path.splitext(os.path.basename(path))[0], latent, seed))

    vae = qwen_image_autoencoder_kl.load_vae(
        args.vae,
        device=device,
        disable_mmap=True,
        spatial_chunk_size=args.vae_chunk_size,
        disable_cache=args.vae_disable_cache,
    )
    try:
        vae.to(dtype=resolve_runtime_dtype(args))
        vae.eval()
        for name, latent, seed in records:
            args.seed = seed
            save_output(args, vae, latent, device, name)
    finally:
        vae.to("cpu")


def _decode_native_latent_files(args, device, *, load_vae, decode, spatial_scale):
    records = []
    for path in args.latent_path:
        latent, metadata = _read_latent_file(path)
        if not isinstance(latent, torch.Tensor) or latent.ndim != 4 or latent.shape[0] != 1:
            raise ValueError(f"Latent must have shape [1,C,H,W] for decode path: {path}")
        logger.info("Loaded latent from %s. Shape: %s", path, latent.shape)
        output_args = copy.copy(args)
        output_args.seed = int(metadata.get("seeds", args.seed if args.seed is not None else 0))
        output_args.image_size = [size * spatial_scale for size in latent.shape[-2:]]
        records.append((os.path.splitext(os.path.basename(path))[0], latent, output_args))

    vae = None
    if args.output_type != "latent":
        vae = load_vae(args.vae, dtype=resolve_runtime_dtype(args), device="cpu")
    try:
        if vae is not None:
            vae.to(device)
        for name, latent, output_args in records:
            if args.output_type in {"latent", "latent_images"}:
                save_latent(latent, output_args, *output_args.image_size)
            if vae is not None:
                with torch.no_grad():
                    image = decode(vae, latent)
                    sample = _image_to_sample(image)
                save_images(sample, output_args, name)
    finally:
        if vae is not None:
            vae.to("cpu")


def _image_to_sample(image):
    """Use bin centers so save_images' uint8 truncation preserves the RGB bytes."""
    sample = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()
    return sample.add_(0.5).div_(127.5).sub_(1.0)


def _decode_z_image_latent_files(args, device):
    from library.models.z_image.weights import load_z_image_vae
    from library.training.preview_decode import decode_z_image_latent

    _decode_native_latent_files(
        args, device, load_vae=load_z_image_vae, decode=decode_z_image_latent, spatial_scale=8
    )


def _decode_moss_latent_files(args, device):
    from library.models.moss_image.training_preview import decode_moss_latent
    from library.models.moss_image.weights import load_moss_vae

    _decode_native_latent_files(
        args, device, load_vae=load_moss_vae, decode=decode_moss_latent, spatial_scale=16
    )


def _decode_qwen_latent_files(args, device):
    from library.models.qwen_image_2_1.inference_latents import decode_qwen_latent_files

    decode_qwen_latent_files(args, device)


def decode_latent_files(args, device) -> None:
    """Decode files without loading the DiT or text encoder."""
    decode = dispatch_model_family(
        resolve_model_family(args),
        operation="latent decode",
        handlers={
            "anima": _decode_shared_latent_files,
            "krea2_raw": _decode_shared_latent_files,
            "z_image": _decode_z_image_latent_files,
            "qwen_image_2_1": _decode_qwen_latent_files,
            "moss_image": _decode_moss_latent_files,
        },
    )
    decode(args, device)
