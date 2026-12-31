"""CPU policy checks and CUDA numerical/VRAM parity tests for MOSS retain_attention."""
from __future__ import annotations

import pytest
import torch

from library.models.moss_image.dit import MOSSImageTransformer


def test_moss_selective_checkpoint_accepts_retain_attention_and_clears():
    model = MOSSImageTransformer(
        dim=64, ffn_dim=128, num_heads=4, num_layers=2, text_dim=32, freq_dim=16, latent_channels=8
    )
    model.enable_selective_checkpointing("retain_attention")
    assert model.selective_checkpoint == "retain_attention"
    assert model.gradient_checkpointing is True
    assert model.retain_attention is True
    assert all(b.gradient_checkpointing and b.retain_attention for b in model.layers)
    assert all(not b.gradient_checkpointing for b in model.text_embedder.blocks)

    model.enable_selective_checkpointing("off")
    assert model.selective_checkpoint == "off"
    assert model.retain_attention is False
    assert all(not b.gradient_checkpointing and not b.retain_attention for b in model.layers)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("attn_mode", ("torch", "flash", "mem_efficient"))
def test_cuda_retain_attention_matches_full_checkpoint(attn_mode):
    if attn_mode != "mem_efficient" and torch.cuda.get_device_capability(0)[0] < 8:
        pytest.skip("Retained FlashAttention requires SM80+")
    if attn_mode == "flash":
        pytest.importorskip("flash_attn")
    torch.manual_seed(123)
    device = torch.device("cuda:0")
    dim, ffn_dim = 256, 512
    # Exercise FP16 head_dim=128 and a non-aligned sequence on SM75.
    dtype, heads, seq = (torch.float16, 2, 129) if attn_mode == "mem_efficient" else (torch.bfloat16, 4, 128)

    def build(mode: str):
        m = MOSSImageTransformer(
            dim=dim, ffn_dim=ffn_dim, num_heads=heads, num_layers=2,
            text_dim=64, freq_dim=32, latent_channels=8,
        ).to(device=device, dtype=dtype)
        m.set_attn_mode(attn_mode)
        m.requires_grad_(False)
        for p in m.layers[0].proj["q"].parameters():
            pass
        # Attach tiny trainable LoRA modules to verify parameter gradient accumulation.
        from networks.lora_modules.lora import LoRAModule

        loras = []
        for idx, layer in enumerate(m.layers):
            for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
                mod = LoRAModule(f"lora_{idx}_{name}", layer.proj[name], lora_dim=8, alpha=8)
                mod.apply_to()
                mod.to(device=device)
                with torch.no_grad():
                    torch.nn.init.normal_(mod.lora_up.weight, std=0.02)
                loras.append((f"{idx}.{name}", mod))
        m.enable_selective_checkpointing(mode)
        if mode == "off":
            m.enable_gradient_checkpointing()
        return m, loras

    m_ref, l_ref = build("off")
    m_ret, l_ret = build("retain_attention")
    m_ret.load_state_dict(m_ref.state_dict(), strict=True)
    for (_, a), (_, b) in zip(l_ref, l_ret):
        with torch.no_grad():
            b.lora_down.weight.copy_(a.lora_down.weight)
            b.lora_up.weight.copy_(a.lora_up.weight)

    x_base = torch.randn(1, seq, dim, device=device, dtype=dtype)
    mod_base = torch.randn(1, 6, dim, device=device, dtype=dtype)
    rope = m_ref.rope(8, 12, seq - 96, device).detach()

    outputs = []
    grads = []
    for model, loras in ((m_ref, l_ref), (m_ret, l_ret)):
        x = x_base.clone().requires_grad_(True)
        mod_t = mod_base.clone().requires_grad_(True)
        h = x
        for layer in model.layers:
            h = layer(h, rope, mod_t)
        loss = h.float().square().mean()
        loss.backward()
        outputs.append(h.detach().float())
        grads.append({
            "x": x.grad.float(),
            "mod": mod_t.grad.float(),
            **{f"{k}.down": m.lora_down.weight.grad.float() for k, m in loras},
            **{f"{k}.up": m.lora_up.weight.grad.float() for k, m in loras},
        })

    out_rel = (outputs[0] - outputs[1]).norm() / outputs[0].norm()
    assert out_rel < 1e-3, f"output rel diff {out_rel}"
    for key in grads[0]:
        ref_g, ret_g = grads[0][key], grads[1][key]
        rel = (ref_g - ret_g).norm() / ref_g.norm().clamp_min(1e-6)
        assert rel < 5e-2, f"{key} grad rel diff {rel}"
