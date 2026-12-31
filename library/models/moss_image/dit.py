# SPDX-License-Identifier: Apache-2.0
# Adapted from MOSS-Image-SFT/pipeline_moss_image.py, HF revision
# daf706d2e1c7a6369c17b6d1658671aee6db1ebe (Apache-2.0).
"""MOSS DiT: official state-dict names and per-sample true-length attention."""
import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from torch import nn

from .block_swap import MOSSBlockSwapMixin
from .math import (
    _Block,
    _check_flash,
    _module_dtype,
    _RMSNorm,
    _RoPE,
    _TextProjection,
    _validate_skip_layers,
    run_moss_block_sequence,
    time_sinusoid,
)


class MOSSImageTransformer(MOSSBlockSwapMixin, ModelMixin, ConfigMixin):
    """MOSSImage DiT with training-compatible state-dict names and SDPA or FlashAttention.

    Each sample is evaluated at its true text length, including text refinement;
    padded tokens cannot influence either text or joint attention.
    """
    @register_to_config
    def __init__(self, dim=3072, ffn_dim=8192, num_heads=24, num_layers=42,
                 text_dim=4096, freq_dim=256, latent_channels=128, rope_base=10000.0):
        super().__init__()
        if dim % num_heads or (dim // num_heads) % 8 or freq_dim % 2:
            raise ValueError('Require dim divisible by heads, head_dim divisible by 8, and even freq_dim.')
        self.blocks_to_swap = 0
        self.offloader = None
        self._paused_blocks_to_swap = None
        self.gradient_checkpointing = False
        self.selective_checkpoint = "off"
        self.retain_attention = False
        self.attn_mode = 'torch'
        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = _TextProjection(text_dim, dim, ffn_dim, num_heads)
        self.rope = _RoPE(dim // num_heads, rope_base)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([_Block(dim, ffn_dim, num_heads) for _ in range(num_layers)])
        self.final_norm_video = _RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def enable_gradient_checkpointing(self) -> None:
        self.selective_checkpoint = "off"
        self.gradient_checkpointing = True
        for block in (*self.layers, *self.text_embedder.blocks):
            block.gradient_checkpointing = True
            if hasattr(block, "retain_attention"):
                block.retain_attention = False

    def disable_gradient_checkpointing(self) -> None:
        self.selective_checkpoint = "off"
        self.retain_attention = False
        self.gradient_checkpointing = False
        for block in (*self.layers, *self.text_embedder.blocks):
            block.gradient_checkpointing = False
            if hasattr(block, "retain_attention"):
                block.retain_attention = False

    def enable_selective_checkpointing(
        self,
        mode: str = "off",
        blocks: str | None = None,
    ) -> None:
        """Replace the current policy, with explicit ``off`` clearing all checkpoints.

        Only full gradient checkpointing includes the text refinement blocks.
        ``every_other`` checkpoints even-indexed joint layers independently.
        ``retain_attention`` keeps full checkpointing on all layers while retaining only
        each joint layer's attention output and FP32 logsumexp (~1.0 GiB at 4096 tokens).
        """
        mode = str(mode).strip().lower()
        if mode not in {"off", "every_other", "retain_attention"}:
            raise ValueError(
                f"MOSS selective_checkpoint supports only 'off', 'every_other' and 'retain_attention', got {mode!r}."
            )
        if blocks is not None and (not isinstance(blocks, str) or blocks.strip()):
            raise ValueError("MOSS does not support explicit selective_checkpoint_blocks.")

        self.disable_gradient_checkpointing()
        self.selective_checkpoint = mode
        if mode == "every_other":
            for index in range(0, len(self.layers), 2):
                self.layers[index].gradient_checkpointing = True
        elif mode == "retain_attention":
            self.retain_attention = True
            self.gradient_checkpointing = True
            for block in self.layers:
                block.gradient_checkpointing = True
                block.retain_attention = True

    def set_attn_mode(self, mode: str) -> None:
        if mode not in ('torch', 'sdpa', 'flash', 'mem_efficient'):
            raise ValueError('MOSS supports only torch/sdpa/flash/mem_efficient attention.')
        if mode == 'flash':
            _check_flash(self.config.dim // self.config.num_heads)
        self.attn_mode = 'torch' if mode == 'sdpa' else mode
        for block in (*self.layers, *self.text_embedder.blocks):
            block.attn_mode = self.attn_mode

    def load_training_state_dict(self, state_dict, *, prefix=''):
        """Load a consolidated raw/EMA model mapping, strictly; no silent key drops."""
        if prefix:
            if any(not key.startswith(prefix) for key in state_dict):
                raise ValueError('All keys must start with the explicit prefix.')
            state_dict = {key[len(prefix):]: value for key, value in state_dict.items()}
        return self.load_state_dict(state_dict, strict=True)

    def forward(self, hidden_states, timestep, encoder_hidden_states,
                encoder_attention_mask=None, return_dict=True, skip_layers=None):
        skip_layers = _validate_skip_layers(skip_layers, len(self.layers))
        if hidden_states.ndim != 4 or hidden_states.shape[1] != self.config.latent_channels:
            raise ValueError('hidden_states must be [B, latent_channels, H, W].')
        batch, _, height, width = hidden_states.shape
        if self.blocks_to_swap and skip_layers and not self.offloader.forward_only:
            raise ValueError('MOSS skipped layers require inference mode when block swap is active.')
        if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[0] != batch:
            raise ValueError('encoder_hidden_states must be [B, S, text_dim].')
        mask = encoder_attention_mask
        if mask is not None:
            if mask.shape != encoder_hidden_states.shape[:2] or (
                mask.dtype != torch.bool and not torch.all((mask == 0) | (mask == 1))
            ):
                raise ValueError('encoder_attention_mask must be a binary [B, S] mask.')
            mask = mask.bool()
        times = torch.as_tensor(timestep, device=hidden_states.device, dtype=torch.float32).reshape(-1)
        times = times.expand(batch)
        # Training computes the sinusoid in float64 and feeds float32 into its MLP.
        embedding = time_sinusoid(times, self.config.freq_dim, times.device)
        time = self.time_embedding(embedding.to(_module_dtype(self.time_embedding[0]))).float()
        mod = self.shared_block_modulation(time.to(_module_dtype(self.shared_block_modulation))).view(batch, 6, -1)
        head = self.video_head_modulation(time.to(_module_dtype(self.video_head_modulation))).view(batch, 2, -1)
        image_tokens = height * width
        samples: list[torch.Tensor] = []
        ropes: list[torch.Tensor] = []
        rope_cache: dict[int, torch.Tensor] = {}
        video_dtype = _module_dtype(self.video_embedder)
        if batch > 1 and hidden_states.device.type == 'cuda':
            videos_all = self.video_embedder(
                hidden_states.flatten(2).transpose(1, 2).to(video_dtype).contiguous()
            )
            videos = list(videos_all.split(1, dim=0))
        else:
            videos = [
                self.video_embedder(
                    hidden_states[index:index + 1].flatten(2).transpose(1, 2).to(video_dtype).contiguous()
                )
                for index in range(batch)
            ]
        for index in range(batch):
            context = encoder_hidden_states[index:index + 1]
            if mask is not None:
                context = context[:, mask[index]]
            text_len = int(context.shape[1])
            if text_len == 0:
                raise ValueError('Each sample needs at least one valid text token.')
            video = videos[index]
            rope = rope_cache.get(text_len)
            if rope is None:
                rope = self.rope(height, width, text_len, hidden_states.device).to(video.dtype)
                rope_cache[text_len] = rope
            text = self.text_embedder(context, rope[:, image_tokens:])
            samples.append(torch.cat((video, text), 1))
            ropes.append(rope)

        samples = run_moss_block_sequence(
            self.layers,
            samples,
            ropes,
            mod,
            skip_layers=skip_layers,
            offloader=self.offloader,
            blocks_to_swap=self.blocks_to_swap,
        )

        output_dtype = _module_dtype(self.final_linear_video)
        if batch > 1 and hidden_states.device.type == 'cuda':
            video_out = torch.cat([s[:, :image_tokens] for s in samples], dim=0)
            video_out = self.final_norm_video(video_out.to(self.final_norm_video.weight.dtype))
            video_out = video_out * (1 + head[:, 1, None]) + head[:, 0, None]
            video_out = self.final_linear_video(video_out.to(output_dtype))
            sample = video_out.transpose(1, 2).reshape(batch, -1, height, width)
        else:
            outputs = []
            for index, x in enumerate(samples):
                x = self.final_norm_video(x[:, :image_tokens].to(self.final_norm_video.weight.dtype))
                x = x * (1 + head[index:index + 1, 1, None]) + head[index:index + 1, 0, None]
                x = self.final_linear_video(x.to(output_dtype))
                outputs.append(x.transpose(1, 2).reshape(1, -1, height, width))
            sample = torch.cat(outputs)
        return Transformer2DModelOutput(sample=sample) if return_dict else (sample,)
