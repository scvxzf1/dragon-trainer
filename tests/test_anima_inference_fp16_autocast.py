"""Unit tests for Anima FP16 inference CUDA autocast wrapping."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch

from library.inference import generation


def test_anima_inference_autocast_policy() -> None:
    cpu = torch.device("cpu")
    cuda = torch.device("cuda", 0)

    # Non-CUDA and non-FP16 never enable autocast.
    with generation._anima_inference_autocast(cpu, torch.float16) as ctx:
        assert ctx is None
    with generation._anima_inference_autocast(cuda, torch.bfloat16) as ctx:
        assert ctx is None
    with generation._anima_inference_autocast(cuda, torch.float32) as ctx:
        assert ctx is None

    # CUDA + FP16 enables torch.autocast when not already active.
    with patch("library.inference.generation.torch.is_autocast_enabled", return_value=False):
        with patch("library.inference.generation.torch.autocast") as mock_ac:
            ctx = generation._anima_inference_autocast(cuda, torch.float16)
            mock_ac.assert_called_once_with(device_type="cuda", dtype=torch.float16)
            assert ctx is mock_ac.return_value

    # When caller already enabled CUDA autocast, return a no-op context.
    with patch("library.inference.generation.torch.is_autocast_enabled", return_value=True):
        with patch("library.inference.generation.torch.autocast") as mock_ac:
            with generation._anima_inference_autocast(cuda, torch.float16):
                pass
            mock_ac.assert_not_called()


def test_generate_body_wraps_anima_forward_with_autocast_helper() -> None:
    calls: list[tuple[torch.device, torch.dtype]] = []
    active = False

    class _Recorder:
        def __init__(self, device: torch.device, dtype: torch.dtype):
            calls.append((device, dtype))

        def __enter__(self):
            nonlocal active
            active = True
            return self

        def __exit__(self, exc_type, exc, tb):
            nonlocal active
            active = False
            return False

    class _FakeAnima(torch.nn.Module):
        LATENT_CHANNELS = 16
        patch_spatial = 2
        blocks = ()
        blocks_to_swap = 0

        def forward(self, latents, t_expand, embed, padding_mask=None, **kwargs):
            assert active, "Anima forward must run inside _anima_inference_autocast"
            return torch.zeros_like(latents)

    args = SimpleNamespace(
        runtime_dtype="fp16",
        image_size=(64, 64),
        infer_steps=1,
        guidance_scale=3.0,
        sampler="euler",
        flow_shift=3.0,
        tiled_diffusion=False,
        cfg_type="default",
        neg_guidance_scale=None,
        skip_layers=None,
        smc_cfg=False,
        dcw=False,
        spectrum=False,
        use_timestep_mask=False,
        prompt="test",
        negative_prompt="",
        seed=42,
        pooled_text_proj=None,
        mod_w=0.0,
    )
    latents = torch.zeros((1, 16, 1, 8, 8), dtype=torch.float32)
    context = {"prompt": "test", "embed": (torch.zeros((1, 4, 8), dtype=torch.float32), None)}
    context_null = {"prompt": "", "embed": (torch.zeros((1, 4, 8), dtype=torch.float32), None)}

    with (
        patch("library.inference.generation._anima_inference_autocast", side_effect=_Recorder),
        patch("library.inference.generation._setup_soft_tokens", return_value=None),
        patch("library.inference.generation.check_inputs", return_value=(64, 64)),
    ):
        out = generation.generate_body(
            args,
            _FakeAnima(),
            context,
            context_null,
            torch.device("cpu"),
            42,
            latents=latents,
        )

    assert out.shape == latents.shape
    # Both cond and uncond CFG passes entered the helper with runtime_dtype=fp16.
    assert calls == [
        (torch.device("cpu"), torch.float16),
        (torch.device("cpu"), torch.float16),
    ]
