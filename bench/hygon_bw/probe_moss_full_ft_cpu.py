#!/usr/bin/env python3
"""CPU-only MOSS DiT trainability and checkpoint replay probe. No model files required."""

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["DRAGON_DIT_TRITON_FUSION"] = "off"
os.environ["MOSS_TRITON_FUSION"] = "off"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from library.models.moss_image.dit import MOSSImageTransformer
from library.models.moss_image.family import sample_moss_flow
from library.models.moss_image.retain_attention import _split_params
from library.training.flow_step import velocity_target

SEED = 936
MODES = ("off", "full", "every_other", "retain_attention")
TINY = dict(dim=64, ffn_dim=128, num_heads=2, num_layers=3, text_dim=64, freq_dim=32, latent_channels=16)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def report_architecture():
    with torch.device("meta"):
        model = MOSSImageTransformer()
    params = dict(model.named_parameters())
    check(all(p.is_meta for p in params.values()), "42L must stay on meta")
    total = sum(p.numel() for p in params.values())
    text = sum(p.numel() for p in model.text_embedder.parameters())
    check(len(model.layers) == 42 and len(params) == 462 and total == 5_082_308_608, "default architecture changed")
    print(f"meta 42L tensors={len(params)} params={total} text_embedder={text} "
          f"without_text={total - text} bf16_GiB={2 * total / 2**30:.3f}")
    print("meta components", {name: sum(p.numel() for p in m.parameters()) for name, m in model.named_children()})
    for name in ("q_norm", "k_norm"):
        path = f"layers.41.{name}.weight"
        p = getattr(model.layers[-1], name).weight
        check(params[path] is p and p.shape == (128,) and p.requires_grad, path)
        print(f"layers[-1].{name}.weight -> {path} shape={tuple(p.shape)} requires_grad={p.requires_grad}")
    for i, block in enumerate(model.layers):
        pre, post = _split_params(block)
        check(len(pre) == 6 and len(post) == 4 and
              {id(p) for p in pre + post} == {id(p) for p in block.parameters()},
              f"retain_attention: incomplete parameter list at layer {i}")
    print("meta retain_attention parameter slots=42x(6 pre + 4 post)")


def make_batches():
    # Same FP32 noise, interpolation and target in all arms. Test both CPU block routes.
    rng = torch.Generator(device="cpu").manual_seed(SEED + 1)
    for batch in (1, 2):
        clean = torch.randn(batch, 16, 4, 4, generator=rng)
        noise, sigma, noisy = sample_moss_flow(clean, generator=rng)
        text = torch.randn(batch, 7, 64, generator=rng)
        mask = torch.arange(7)[None, :] < torch.tensor([7, 4])[:batch, None]
        yield noisy, sigma * 1000, text, mask, velocity_target(noise, clean)


def configure(model, mode):
    if mode == "full":
        model.enable_gradient_checkpointing()
    elif mode != "off":
        model.enable_selective_checkpointing(mode)
    expected = [mode in ("full", "retain_attention") or (mode == "every_other" and i % 2 == 0)
                for i in range(len(model.layers))]
    check([b.gradient_checkpointing for b in model.layers] == expected, f"{mode}: joint flags")
    check(all(b.gradient_checkpointing == (mode == "full") for b in model.text_embedder.blocks),
          f"{mode}: text flags")
    check(all(getattr(b, "retain_attention", False) == (mode == "retain_attention") for b in model.layers),
          f"{mode}: retain flags")
    return expected


def collect_grads(model, freeze_text, label):
    grads = {}
    zeros = []
    for name, p in model.named_parameters():
        frozen = freeze_text and name.startswith("text_embedder.")
        check(p.device.type == "cpu" and p.requires_grad == (not frozen), f"{label}: bad parameter {name}")
        if frozen:
            check(p.grad is None, f"{label}: frozen gradient {name}")
            continue
        check(p.grad is not None, f"{label}: missing gradient {name}")
        check(torch.isfinite(p.grad).all(), f"{label}: nonfinite gradient {name}")
        if not torch.count_nonzero(p.grad):
            zeros.append(name)
        grads[name] = p.grad.detach().flatten().double()
    print(f"{label} grads={len(grads)} frozen={len(list(model.parameters())) - len(grads)} zero={zeros}")
    check(not zeros, f"{label}: unexpected zero gradients {zeros}")
    return grads


@torch.no_grad()
def sgd_step(model, grads, label):
    """Use a deliberately large tiny-model step to expose rounding in parameter storage."""
    changed = []
    for name, p in model.named_parameters():
        if name not in grads:
            continue
        before = p.clone()
        p.add_(p.grad, alpha=-0.01)
        check(torch.isfinite(p).all(), f"{label}: nonfinite update {name}")
        if not torch.equal(before, p):
            changed.append(name)
    check(changed, f"{label}: no effective update")
    changed_qk = sum(name.startswith("layers.") and name.endswith(("q_norm.weight", "k_norm.weight"))
                     for name in changed)
    print(f"{label} SGD_changed_tensors={len(changed)}/{len(grads)} joint_qk_norm_changed={changed_qk}/6")


def run_case(dtype, freeze_text, mode, batches):
    torch.manual_seed(SEED)
    model = MOSSImageTransformer(**TINY).train()
    if dtype == torch.bfloat16:
        model.bfloat16()
    check(all(p.dtype == dtype for p in model.parameters()), "wrong parameter dtype")
    check(model.rope.bands.dtype == torch.float32, "RoPE bands lost FP32 precision")
    model.text_embedder.requires_grad_(not freeze_text)
    check(sum(p.requires_grad for p in model.parameters()) == (42 if freeze_text else 72),
          "unexpected trainable tensor count")
    expected = configure(model, mode)
    # Count real replays without adding hooks to norms (which alter fusion eligibility).
    calls = [0] * len(model.layers)

    def count(index):
        def record(module, args):
            calls[index] += 1
        return record

    for i, block in enumerate(model.layers):
        block.proj["q"].register_forward_pre_hook(count(i))
    history = []
    for step, (noisy, time, text, mask, target) in enumerate(batches, 1):
        label = f"{dtype} freeze_text_embedder={freeze_text} ckpt={mode} step={step}"
        model.zero_grad(set_to_none=True)
        calls[:] = [0] * len(calls)
        # family.forward_for_loss enforces 128 channels. The tiny 16-channel DiT takes t=1000*sigma directly.
        pred = model(noisy, time, text.to(dtype), mask).sample
        check(pred.shape == target.shape and pred.dtype == dtype, f"{label}: bad velocity layout")
        loss = F.mse_loss(pred.float(), target)
        check(torch.isfinite(loss), f"{label}: nonfinite loss")
        loss.backward()
        check(calls == [len(noisy) * (1 + flag) for flag in expected], f"{label}: q calls={calls}")
        grads = collect_grads(model, freeze_text, f"{label} loss={loss.item():.7f} q_calls={calls}")
        history.append(grads)
        sgd_step(model, grads, label)
    return history


def compare(reference, other, label, *, exact):
    for step, (ref, got) in enumerate(zip(reference, other, strict=True), 1):
        check(ref.keys() == got.keys(), f"{label}: parameter names differ")
        a = torch.cat(list(ref.values()))
        b = torch.cat([got[k] for k in ref])
        cosine = F.cosine_similarity(a, b, dim=0).item()
        worst = max(ref, key=lambda k: (ref[k] - got[k]).abs().max().item())
        max_abs = (a - b).abs().max().item()
        print(f"{label} step={step} cos={cosine:.10f} max_abs={max_abs:.8g}")
        if exact:
            check(max_abs == 0 and cosine >= 1 - 1e-10, f"{label}: step={step} mismatch at {worst}")


def main():
    torch.set_num_threads(1)
    print(f"device=cpu torch={torch.__version__} seed={SEED} fusion=off")
    print("retain_attention on CPU = non-reentrant checkpoint fallback, no retained Flash/LSE")
    report_architecture()
    batches = list(make_batches())
    for freeze in (False, True):
        baselines = {}
        for dtype in (torch.float32, torch.bfloat16):
            baseline = run_case(dtype, freeze, "off", batches)
            baselines[dtype] = baseline
            for mode in MODES[1:]:
                result = run_case(dtype, freeze, mode, batches)
                compare(baseline, result, f"{dtype} freeze={freeze} off_vs_{mode}", exact=True)
        compare(baselines[torch.float32], baselines[torch.bfloat16], f"fp32_vs_bf16 freeze={freeze}", exact=False)
    cases = 2 * 2 * len(MODES)
    print(f"PASS cases={cases} backwards={cases * len(batches)} checkpoint_pairs={(cases - 4) * len(batches)} "
          "missing=0 nonfinite=0 frozen_grads=0 zero=[]")


if __name__ == "__main__":
    main()
