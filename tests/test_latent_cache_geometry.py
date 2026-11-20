"""Shared latent-cache geometry contracts for every registered latent space."""

from types import SimpleNamespace

import pytest
import torch

from library.models.family_registry import MODEL_FAMILY_REGISTRY, get_model_family_spec
from library.strategies.latent_cache import FamilyLatentCacheStrategy


BUCKET_RESO = (512, 256)


def _image_info():
    return SimpleNamespace(
        bucket_reso=BUCKET_RESO,
        latents_npz="unused.npz",
    )


def _strategy(family, encode_by_vae):
    return FamilyLatentCacheStrategy(
        False,
        1,
        False,
        model_family=family,
        encode_by_vae=encode_by_vae,
    )


def _mock_image_loading(monkeypatch):
    monkeypatch.setattr(
        "library.datasets.image_utils.load_images_and_masks_for_caching",
        lambda image_infos, use_alpha_mask, random_crop: (
            torch.zeros(
                len(image_infos),
                3,
                BUCKET_RESO[1],
                BUCKET_RESO[0],
            ),
            [None] * len(image_infos),
            [(BUCKET_RESO[0], BUCKET_RESO[1])] * len(image_infos),
            [(0, 0, 0, 0)] * len(image_infos),
        ),
    )


@pytest.mark.parametrize("family", tuple(MODEL_FAMILY_REGISTRY))
def test_encoded_latent_geometry_matches_registry_stride(family, monkeypatch):
    _mock_image_loading(monkeypatch)
    spec = get_model_family_spec(family).latent_space
    expected = (
        BUCKET_RESO[1] // spec.vae_spatial_compression,
        BUCKET_RESO[0] // spec.vae_spatial_compression,
    )
    latent = torch.zeros(1, spec.latent_channels, 1, *expected)
    strategy = _strategy(family, lambda _images: latent)
    info = _image_info()

    strategy._default_cache_batch_latents(
        strategy._encode_by_vae,
        torch.device("cpu"),
        torch.bfloat16,
        [info],
        False,
        False,
        False,
        multi_resolution=True,
    )

    assert tuple(info.latents.shape) == tuple(latent.shape[1:])
    torch.testing.assert_close(info.latents, latent[0])


@pytest.mark.parametrize("family", tuple(MODEL_FAMILY_REGISTRY))
def test_encoded_latent_geometry_rejects_bad_bucket_scale(family, monkeypatch):
    _mock_image_loading(monkeypatch)
    spec = get_model_family_spec(family).latent_space
    bad_latent = torch.zeros(
        1,
        spec.latent_channels,
        1,
        BUCKET_RESO[1] // spec.vae_spatial_compression + 1,
        BUCKET_RESO[0] // spec.vae_spatial_compression,
    )
    strategy = _strategy(family, lambda _images: bad_latent)

    with pytest.raises(ValueError, match="geometry.*bucket_reso"):
        strategy._default_cache_batch_latents(
            strategy._encode_by_vae,
            torch.device("cpu"),
            torch.bfloat16,
            [_image_info()],
            False,
            False,
            False,
            multi_resolution=True,
        )


def test_encoded_latent_geometry_rejects_batch_mismatch(monkeypatch):
    _mock_image_loading(monkeypatch)
    spec = get_model_family_spec("anima").latent_space
    latent = torch.zeros(
        2,
        spec.latent_channels,
        1,
        BUCKET_RESO[1] // spec.vae_spatial_compression,
        BUCKET_RESO[0] // spec.vae_spatial_compression,
    )
    strategy = _strategy("anima", lambda _images: latent)

    with pytest.raises(ValueError, match="latent batch 2 for 1 image"):
        strategy._default_cache_batch_latents(
            strategy._encode_by_vae,
            torch.device("cpu"),
            torch.bfloat16,
            [_image_info()],
            False,
            False,
            False,
            multi_resolution=True,
        )


def test_flipped_latent_geometry_is_validated(monkeypatch):
    _mock_image_loading(monkeypatch)
    spec = get_model_family_spec("anima").latent_space
    expected = (
        BUCKET_RESO[1] // spec.vae_spatial_compression,
        BUCKET_RESO[0] // spec.vae_spatial_compression,
    )
    outputs = iter(
        [
            torch.zeros(1, spec.latent_channels, 1, *expected),
            torch.zeros(
                1,
                spec.latent_channels,
                1,
                expected[0] + 1,
                expected[1],
            ),
        ]
    )
    strategy = _strategy("anima", lambda _images: next(outputs))

    with pytest.raises(ValueError, match="flipped latent geometry"):
        strategy._default_cache_batch_latents(
            strategy._encode_by_vae,
            torch.device("cpu"),
            torch.bfloat16,
            [_image_info()],
            True,
            False,
            False,
            multi_resolution=True,
        )
