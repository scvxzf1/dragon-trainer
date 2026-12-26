# HydraLoRA: layer-local MoE over LoRA heads

状态：稳定
适用版本：当前 main

A mixture-of-experts re-parameterization of the LoRA up-projection. Each adapted `Linear` gets a **shared** `lora_down`, **$E$ parallel `lora_up` heads**, and a **layer-local** router that reads the rank-$r$ bottleneck activation and emits a per-sample softmax over those $E$ heads. The effective up-matrix becomes sample-dependent, so distinct clusters of training samples (e.g. different artists, different styles) can push different heads in different directions without collapsing into a single shared subspace.

> We published paper about this! read [paper](https://arxiv.org/abs/2605.03252) if interested.

> **Usage & configuration:** For the three-axis TOML configuration (`use_moe_style`, `route_per_layer`, `router_source`), `balance_loss_weight` tuning, CLI commands, and ComfyUI loader setup, see **[../methods/hydra-lora.md](../methods/hydra-lora.md)**. This document covers the mathematical and structural mechanism.

Recap from `lora.md`: every target `Linear` $W_0$ is adapted by $y = W_0 x + m \cdot s \cdot B A x$, with $A \in \mathbb{R}^{r \times d_\text{in}}$ (down, shared) and $B \in \mathbb{R}^{d_\text{out} \times r}$ (up). HydraLoRA keeps $A$ exactly as before and replaces the single $B$ with $E$ stacked copies plus a routing module that mixes them per sample.

![HydraLoRA layer-local MoE](../structure_images/hydralora.png)

---

## 1. Why a mixture

A plain LoRA trained on multiple distinct styles (e.g. three artists) has to fit all of them through **one** shared $(A, B)$ pair. The optimizer's best rank-$r$ compromise is a subspace that captures the *common* structure — i.e. the union looks like a blended average of the three artists rather than any of them specifically. You see this as "style bleed": the generated images pick up a muddled in-between look, and distinct artist fingerprints disappear.

The MoE fix is structural: keep the low-rank bottleneck but give the up-projection $E$ heads, and let a router pick a per-sample mixture. If sample $x_i$ comes from artist A and sample $x_j$ from artist B, the router can push their gates toward different experts, and those experts then receive differentiated gradient updates. The common features stay in the shared `lora_down`; the head-specific steering lives in the per-expert `lora_up`.

---

## 2. Architecture

Per adapted Linear, `HydraLoRAModule` stores:

| Component         | Shape                                      | Trainable | Role                                         |
| ----------------- | ------------------------------------------ | --------- | -------------------------------------------- |
| `lora_down`       | $(r,\ d_\text{in})$                        | yes       | Shared down-projection                       |
| `lora_up_weight`  | $(E,\ d_\text{out},\ r)$                   | yes       | Stacked per-expert up heads                  |
| `router.weight`   | $(E,\ r)$                                  | yes       | Layer-local gate logits                      |
| `router.bias`     | $(E,)$                                     | yes       | Zero-init                                    |
| `alpha`           | scalar                                     | buffer    | For $s = \alpha/r$                           |

Forward (`HydraLoRAModule.forward` in `networks/lora_modules/hydra.py`, simplified)

```python
lx       = F.linear(x.float(), lora_down.weight.float())        # (B, L, r)

pooled   = rms_pool_over_seq(lx)                                # (B, r)  — §3
gate     = softmax(router(pooled), dim=-1)                      # (B, E)

if timestep_mask is not None and training:
    lx = lx * timestep_mask                                     # T-LoRA plugs in here
lx, scale = apply_rank_dropout(lx)

combined = einsum("be,eod->bod", gate, lora_up_weight)          # (B, d_out, r)
out      = bmm(lx_3d, combined.transpose(1, 2))                 # (B, L, d_out)

return org_forward(x) + (out * multiplier * scale).to(org.dtype)
```

Three properties matter:

- **Layer-local.** Every adapted Linear has its own router with its own weights. The same sample can get *different* gate distributions at different layers — specialization is learned per-layer, not as one global "style pick" applied uniformly.
- **Sample-dependent.** `combined` varies per sample via the batch dim of `gate`. There is no single static $B$ that reproduces HydraLoRA's training-time behavior — averaging experts collapses the router to a uniform prior, which is not what was trained.
- **Cheap router.** $r \cdot E + E$ params per module. At $r = 32$, $E = 4$: 132 params per module. Negligible next to the ~400K param LoRA bank on the same Linear.

---

## 3. The router input: RMS-pooled rank-$r$, not raw input

The router does **not** read the raw $d_\text{in}$-wide layer input, and it does **not** read the text embedding. It reads the **rank-$r$ post-`lora_down` activation**, pooled over the sequence dimension with RMS (not mean, not max).

### Three wrong choices

1. **Mean pool the raw $d_\text{in}$-wide input.** The earlier design. Fails for two reasons. (a) DiT layer inputs have heavy DC-bias outlier channels (peak/mean ratio ~80–96× — `bench/channel_stats/channel_dominance_analysis.md`). Max pool saturates softmax in bf16. Mean pool survives that, *but* (b) over the ~4096-token sequence, zero-mean activations cancel by $\sqrt{N}$. Per-channel std after mean pool is ~$\sigma_x / \sqrt{L} \approx 0.008$, so the pooled vector is near-identical across samples — layer-constant DC is the only signal that survives. The router sees essentially the same input for every sample, its gradient is vanishing, and the balance loss quietly pins gates to uniform. Live measurements on early checkpoints confirmed this: median normalized gate entropy sat at 1.0000, $\|\text{router.weight}\|$ never moved from Kaiming init.

2. **Mean pool the post-`lora_down` rank-$r$ activation.** Same cancellation problem over $L \approx 4096$ for zero-mean features.

3. **Max pool the text embedding.** The *first* HydraLoRA design. A k-means / NMI analysis showed max-pooled `crossattn_emb` clusters cleanly by artist (NMI ≈ 0.93), and it trained — but routes were one-per-sample, broadcast to every layer, blind to noise level and to what the adapted Linear actually sees at denoising time. Not bad, but weaker than layer-local.

### What works: RMS over rank-$r$

$$
\text{pooled}_j\ =\ \sqrt{\ \frac{1}{L}\sum_{\ell=1}^{L}\, \text{lx}_{\ell,j}^2\ }\qquad j \in [1,\,r]
$$

(`HydraLoRAModule._compute_gate`). Two things go right at once.

- **RMS survives random signs.** $\sqrt{\mathbb{E}[x^2]}$ does not cancel zero-mean signals by $\sqrt{N}$ — the signs square to positive before averaging. Sample-level content survives even over 4096 tokens.
- **Rank-$r$ space has no large outliers.** Bounded by $\|\text{lora\_down}\| \cdot \|x\|$; `lora_down` is trained jointly and small, so rank-$r$ magnitudes stay in a tame range. Softmax in bf16 is stable.

The local router initializes the rank-input columns with `std=0.01`. It computes the gate **before** timestep masking and dropout, so the gate sees the unmasked activation.

---

## 4. Load-balancing

Without a penalty, training collapses into using one or two experts — the rest receive no gradient and stay near their init. HydraLoRA uses the **Switch Transformer** balance loss, averaged over all `HydraLoRAModule`s:

$$
\mathcal{L}_\text{balance}\ =\ \alpha_\text{bal} \cdot E \cdot \sum_{i=1}^{E} f_i \cdot \bar{g}_i
$$

where $f_i$ is the fraction of samples in the batch whose dominant expert at this layer is $i$, and $\bar{g}_i$ is the mean gate value for expert $i$. `networks/lora_anima/router_stats.py::get_balance_loss` averages the contributions of the eligible cached gates across routed modules.

See [HydraLoRA](../methods/hydra-lora.md) for the balance coefficient and warmup schedule.

---

## 5. The MoE cold-start deadlock, and orthogonalized experts

There's a load-bearing symmetry problem HydraLoRA has to solve **before** the balance loss helps.

### 5.1 The deadlock

With identical up projections, the mixture output is initially independent of the gate. Exactly uniform routing also gives each head the same gradient. Small differences in routing can break that symmetry.

`HydraLoRAModule` supports Gaussian initialization of the up weights via `expert_init_std`, which defaults to zero. OrthoHydra separates the expert subspaces structurally.

### 5.2 Orthogonalized experts

`OrthoHydraLoRAModule` (`networks/lora_modules/ortho.py`) is the structural fix. It combines HydraLoRA with the OrthoLoRA Cayley re-parameterization (`ortholora.md`) and adds one crucial change: **per-expert disjoint output subspaces**.

Recall from `ortholora.md` that OrthoLoRA freezes the top-$r$ SVD singular vectors as `P_basis` (output-side) and `Q_basis` (input-side), then rotates them with Cayley-parameterized $r \times r$ matrices. OrthoHydra keeps `Q_basis` shared (because `lora_down` is shared) but partitions the **top-$(E \cdot r)$** left singular vectors of $W_0$ into $E$ disjoint slices of $r$ columns each:

$$
P_\text{bases}[e] \in \mathbb{R}^{d_\text{out}\times r}, \qquad
P_\text{bases}[i]^{\top}\, P_\text{bases}[j]\ =\ 0 \quad \text{for}\ i \ne j
$$

Each expert then rotates **inside its own slice** via its own Cayley $R_p[e] \in \text{SO}(r)$. Because the rotation stays within the slice, cross-expert orthogonality is preserved through all of training.

Why this is a *structural* deadlock breaker: with a shared basis, every $P_\text{eff}[e]$ lives in the same rank-$r$ column span, so $P_\text{eff}[i]^\top\,P_\text{eff}[j]$ is an orthogonal matrix — it *cannot* be zero. The router's per-expert score is near-identical at init and there is no gradient to differentiate experts. **Disjoint slices** make the router's score genuinely different at step 0 because each expert writes into a distinct output subspace, so the router has signal to latch onto before any expert has been trained.

If $\min(d_\text{in}, d_\text{out}) < E \cdot r$ the partition cannot fit and `P_bases` falls back to the legacy shared `P_basis` replicated $E$ times (with a warning). In that fallback, every expert starts identical (shared basis + zero $S_p$ + zero $\lambda$) and must diverge through training-time updates to $S_p$ — if the router collapses they never will. Prefer to size $E$ so the disjoint partition fits.

Activated on the three-axis routing surface (`use_ortho = true`, `use_moe_style = "shared_A"`, `route_per_layer = true`; see [../methods/hydra-lora.md](../methods/hydra-lora.md)).

---

## 6. Compile friendliness

One subtlety matters to keep the router fast:

- **Gate is dynamic-shape-safe.** The gate tensor is `(B, E)`; `einsum("be,eod->bod", gate, lora_up_weight)` and the `bmm` that follows have fixed shapes. Everything stays in one `torch.compile` graph.

---

## 7. File format

For HydraLoRA, `networks/lora_save.py` writes a single `*_moe.safetensors` checkpoint and returns. `HydraLoRAModule.build_moe_state_dict` preserves the per-expert `lora_ups.N.weight` tensors and routers. Averaging the heads would discard sample-dependent routing.

---

## 8. Inference & configuration

Because the effective up-matrix $\sum_e g_e B_e$ depends on the runtime input $x$ at each denoising step, lossless HydraLoRA inference cannot be folded into static `Linear.weight` tensors: both the CLI (`library/inference/models.py::_classify_adapter_capability`) and the ComfyUI **Anima Adapter Loader** (`custom_nodes/comfyui-hydralora/`) attach dynamic forward hooks that run the router live at every step.

For exact three-axis TOML configuration, σ-band expert partitioning, CLI commands, and ComfyUI loader usage, see **[../methods/hydra-lora.md](../methods/hydra-lora.md)**.

---

## 9. Composition

| Stacks with              | How it composes                                                                                  |
| ------------------------ | ------------------------------------------------------------------------------------------------ |
| **T-LoRA**               | Mask applies to shared `lora_down`, after the router already cached its gate.                    |
| **OrthoLoRA**            | Supported via `OrthoHydraLoRAModule`. Per-expert Cayley rotations, disjoint output subspaces. |
| **ReFT**                 | Orthogonal side-channel. No interaction.                                                         |
| **Spectrum**             | Cached steps skip all transformer blocks (router included) — hydra just runs fewer times.        |
| **Modulation guidance**  | Orthogonal. Touches AdaLN only, outside the hydra-adapted Linears.                               |

---

## 10. Minimal mental model

1. Shared `lora_down`, stacked per-expert `lora_up`, layer-local router.
2. Router reads **RMS-pooled rank-$r$** activation (or optional σ features), softmax over $E$. Per-sample, per-layer gate.
3. Symmetry break comes from disjoint SVD-slice output subspaces for each expert (OrthoHydra-disjoint). Structural at init.
4. The balance loss averages over routed modules.
5. The MoE checkpoint preserves the experts and routers for dynamic inference.
