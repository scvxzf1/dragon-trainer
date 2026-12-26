# ChimeraHydra: dual-pool additive MoE on the OrthoHydra basis

状态：实验
适用版本：当前 main；可运行边界以 `tasks.py --help` 和实时源码为准

Each adapted `Linear` has two expert pools. Each pool has its own down projection, diagonal scale and stack of up projections.

| Pool          | Size      | Router          | Router input            | What it sees       |
| ------------- | --------- | --------------- | ----------------------- | ------------------ |
| **Content**   | $K_c$     | network-level or per-Linear | pooled text conditioning or the pooled content projection | sample/content axis |
| **Frequency** | $K_f$     | network-level   | FEI of $z_t$ (+σ-features, optional) | noise-level axis |

The two routers produce separate distributions. The module adds the pools’ output deltas. See the [ChimeraHydra experiment](../experimental/chimera-hydra.md) for training entry points and presets.

---

## 1. Why two pools

A shared-A HydraLoRA module mixes expert heads over a single bottleneck. ChimeraHydra gives content and frequency separate rank-$r$ projections and normalizes each pool's gates independently. The pools can then respond to different signals without competing for the same softmax mass.

---

## 2. The math

For pool $p\in\{c,f\}$, the effective down projection and expert heads in `ChimeraHydraLoRAModule.forward` (`networks/lora_modules/chimera.py`) are

$$
A_p = \operatorname{Cayley}(S_{q,p}) Q_p,\qquad
B_{p,k} = P_{p,k}\operatorname{Cayley}(S_{p,k}).
$$

The standard initialization uses separate slices of the frozen weight's right singular vectors for `Q_basis_c` and `Q_basis_f`. Each expert gets its own left-basis slice. Narrow layers can fall back to a shared initial down basis, with separate trainable rotations.

For a single input column $x$, omitting dropout and the common multiplier, the two contributions are

$$
\Delta y = \bar B_c (\lambda_c \odot A_c x \odot m_t)
         + \bar B_f (\lambda_f \odot A_f x),\qquad
\bar B_p = \sum_{k=1}^{K_p} g_{p,k} B_{p,k}.
$$

Here $m_t$ is the content rank mask. Each $g_p$ is the pool's softmax vector, shifted by $-1/K_p$ in centered-gate mode. The latter can start with nonzero diagonal scales while uniform gates still give zero delta.

---

## 3. The two routers

### 3.1 Content router

In the network-level path, `apply_router_conditioning` calls `set_content` with `crossattn_emb`. A shared router reads pooled text conditioning and broadcasts its gates through `_content_routing_weights`. Both the method and GUI presets use this path. The layer-local alternative calls `_compute_content_gate` on the unmasked content projection $A_c x$.

### 3.2 FreqRouter (network-level)

One `Linear → SiLU → Linear` MLP per network. Input is the per-step noise-level feature concatenation:

$$
\text{router}_f\ :\ \mathbb{R}^{F_\text{in}}\ \to\ \mathbb{R}^{K_f},\qquad
F_\text{in}\ =\ \text{fei\_feature\_dim} + \text{sigma\_feature\_dim}
$$

Both presets include sinusoidal $\sigma$ features. `LoRANetwork.set_fei` delegates to `networks/lora_anima/routing_state.py::set_fei`, which concatenates them with FEI from the noisy latent and runs the shared frequency router. `set_freq_routing_weights` assigns the resulting $(B,K_f)$ tensor by reference, keeping the gradient path to the router.

---

## 4. T-LoRA per-branch composition

During training, the [timestep mask](timestep-mask.md) multiplies `lx_c` after `lambda_c` scaling, before dropout and the up projection. The frequency bottleneck `lx_f` has its own `lambda_f` and keeps all ranks available at every timestep.

---

## 5. Per-pool balance loss

The two distributions can collapse independently. Each pool gets a Switch Transformer balance term.

$$
\mathcal{L}_\text{balance} = w_\text{outer}\, w_c\, \overline{L_c} + w_f\, \overline{L_f},\qquad
L_p = K_p \sum_{i=1}^{K_p} f_i^{(p)}\,\bar g_i^{(p)}
$$

`networks/lora_anima/router_stats.py::get_chimera_balance_loss` splits the cached `_last_gate` at the content pool boundary. Each term uses the dominant-expert fractions and mean probabilities, then averages over contributing modules. The outer balance multiplier applies to the content term only.

---

## 6. Cold-start risk and diagnostics

`get_chimera_router_stats` tracks each pool's gate entropy normalized by the logarithm of its own expert count. Comparing the two values can reveal a router that stays near uniform while the other specializes.

---

## 7. File format — save distills, load re-hydrates

Saving distills each pool's Cayley factors into separate projections. At load time, the factory checks the Chimera metadata and the dual-A keys identified by [`factory_scan.py`](../../networks/lora_anima/factory_scan.py). See the [ChimeraHydra save format](../experimental/chimera-hydra.md#save-format) for the key layout and loading rules.

---

## 8. Compile friendliness

The training forward concatenates the two down matrices along the rank axis for a single projection, then splits the result into `lx_c` and `lx_f`. After scaling and masking, it concatenates the two activations to $(B,L,2r)$ and the two expert-weighted up matrices to $(B,d_\text{out},2r)$. A single `torch.bmm` evaluates the sum in section 2.

---

## 9. Composition

| Stacks with             | How it composes                                                                                                |
| ----------------------- | -------------------------------------------------------------------------------------------------------------- |
| **T-LoRA**              | Per-branch — mask on content, full rank on freq. Built-in (§4).                                                |
| **OrthoLoRA**           | `use_ortho = true` is the chimera default. Both pools share the Cayley parameterization on the OrthoHydra basis. |
| **ReFT**                | Designed against shared-A / plain-LoRA layouts. Verify on small bench before stacking.                          |
| **Spectrum**            | Cached steps can skip the transformer blocks and their adapter projections. |
| **Modulation guidance** | Orthogonal. Touches AdaLN only.                                                                                |
| **DCW (scalar / v4)**   | Orthogonal. Sampler-level correction.                                                                          |
| **Static merge to DiT** | ❌ MoE — sample-dependent gates can't be folded into a Linear weight.                                          |
| **FeRA in same ckpt**   | ❌ One MoE scheme per checkpoint.                                                                              |

---

## 10. Minimal mental model

1. Each pool has its own Cayley factors, rank projection and diagonal scale.
2. Content routing uses text conditioning or local features. Frequency routing uses FEI with optional noise-level features.
3. Concatenating the two rank axes lets one matrix multiplication sum the two deltas.
4. T-LoRA mask on content only; freq branch always full rank.
5. Each pool has a separately weighted balance term.
6. Train with Cayley factors and load the distilled pools into `ChimeraHydraInferenceModule` with a network-level FreqRouter.
