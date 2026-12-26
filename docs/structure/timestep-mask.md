# Timestep rank masking (T-LoRA)

状态：稳定
适用版本：当前 main

T-LoRA varies the number of active rank dimensions during training. With the default Anima sampler, it uses full rank at clean data and reduces the rank toward `min_rank` at pure noise.

> **Usage & configuration:** For TOML parameters (`use_timestep_mask`, `min_rank`, `alpha_rank_scale`), GUI presets, and CLI entry points, see **[../methods/timestep_mask.md](../methods/timestep_mask.md)**. This document covers the mathematical and structural mechanism.

For the scaffolding this builds on, see `lora.md`: every target `Linear` is wrapped by a `LoRAModule` whose forward is `org_forward(x) + m·s·BAx`, with `A ∈ ℝ^{r×d_\text{in}}` (down) and `B ∈ ℝ^{d_\text{out}×r}` (up). T-LoRA multiplies a binary mask into the `r`-dim bottleneck between `A` and `B`.

![Timestep rank masking](../structure_images/timestep.png)

---

## 1. The rank schedule

The default Anima sampler (`library/training/samplers.py` and `library/runtime/noise.py`) mixes latents and noise as $(1-\sigma)x + \sigma\epsilon$ and sets the timestep to $\sigma$. The mask uses the batch mean $t$ of the supplied timesteps. With $R_\text{max}=\text{network\_dim}$, the number of active dimensions is

$$
r(t)\ =\ \Big\lceil\ (1 - t)^{\alpha}\,\big(R_\text{max} - R_\text{min}\big)\ \Big\rceil\ +\ R_\text{min}
$$

with `R_min = min_rank` (default 1) and `α = alpha_rank_scale` (default 1.0). The shape for $R_\text{max}=64$, $R_\text{min}=1$, $\alpha=1$:

| $t$ (noise level)  | active rank $r(t)$ |
| ------------------ | ------------------ |
| 0.0 (clean)        | 64 (full)          |
| 0.25               | 49                 |
| 0.5                | 33                 |
| 0.75               | 17                 |
| 1.0 (pure noise)   | 1                  |

The implementation compares zero-based integer indices with a floating threshold. For example, at $t=0.25$ the threshold is $48.25$, so indices 0 through 48 remain active. Increasing $\alpha$ reduces the threshold at intermediate timesteps.

---

## 2. The mask

A row vector of shape `(1, R_max)`:

$$
\text{mask}\ =\ [\,\underbrace{1,1,\dots,1}_{r(t)},\ \underbrace{0,0,\dots,0}_{R_\text{max}-r(t)}\,]
$$

`networks/lora_anima/routing_state.py::set_timestep_mask` maintains a shared `(1, R_max)` buffer for the network's LoRA modules. It recreates the buffer on a device or shape change, rebinds any stale module references and updates the mask in place.

The mask build itself stays on device:

```python
t    = timesteps.float().mean()
frac = ((1.0 - t)).clamp(0, 1)
r    = frac.pow(alpha) * (R_max - R_min) + R_min
mask.copy_((indices < r).to(mask.dtype).unsqueeze(0))
```

No `.item()` host sync — `r` is a 0-dim tensor, and `arange < r` broadcasts into the mask buffer via `copy_`. Static shape, single graph.

---

## 3. Where it plugs into the forward

The plain training path in `networks/lora_modules/base.py` uses `BaseLoRAModule._prepare_bottleneck`. Its `_gate` multiplies on the last axis for Linear, including 4D inputs, and reshapes the mask to `(1, r, 1, 1)` for Conv2d. The bottleneck returns to the working dtype before the up projection.

The mask sits **after** `lora_down` and **before** `lora_up`, zeroing high-index bottleneck columns. Algebraically, it is equivalent to multiplying the effective up-matrix by `diag(mask)`:

$$
\Delta W(t)\ =\ B\,\text{diag}(\text{mask}(t))\,A,\qquad
\operatorname{rank}\!\big(\Delta W(t)\big)\ \le\ r(t)
$$

so the full rank-$r(t)$ delta still composes cleanly with the frozen weight. `org_forward(x)` runs untouched, the masked $BAx$ rides on top.

### Training-only

Plain LoRA uses `_eval_delta` at evaluation. The training loop also resets the shared state.

- `library/training/forward/router_conditioning.py` only calls `set_timestep_mask` / `set_reft_timestep_mask` when `is_train=True`; otherwise it calls `clear_timestep_mask` (fills the shared buffer with ones).
- `library/training/preview_lifecycle.py` and `library/training/validation.py` manage evaluation mode and mask clearing for previews and validation.

`library/training/flow_step.py::_route_flow_step` passes the sampled timesteps to `apply_router_conditioning`. Evaluation uses full rank, including the high-index columns trained at lower noise levels.

---

## 4. ReFT gets its own mask

ReFT (`reft.md`) is a separate adapter on the DiT block's output — its own `reft_dim`-wide bottleneck, unrelated to `network_dim`. When T-LoRA is on, ReFT receives a second, independently computed mask:

$$
r_\text{reft}(t)\ =\ \big\lceil (1-t)^{\alpha}\,(d_\text{reft} - 1)\big\rceil + 1
$$

`routing_state.set_reft_timestep_mask` uses the same threshold rule with a minimum of one. `networks/lora_modules/reft.py` casts this separate mask to the dtype of the ReFT delta before projection.

---

## 5. Composition

Adapters use the shared timestep in different ways.

| Adapter                | Where mask is applied                                    |
| ---------------------- | -------------------------------------------------------- |
| **LoRA**               | After `lora_down`, before dropout / `lora_up`            |
| **OrthoLoRA (Cayley)** | After `Q_eff` projection, multiplied into `lambda_layer` |
| **HydraLoRA**          | After shared `lora_down`; per-expert heads unaffected    |
| **ReFT**               | On `delta`, with its own `reft_dim` mask                 |
| **VeRA** | Per rank on the scaled hidden projection, broadcast across sequence axes |
| **GLoRA** | Per rank on both intermediate branches before rank dropout |
| **LoKr / LoHa** | Only the first mask entry acts as a scalar gate on the branch |

The plugin implementations in `networks/plugins/{vera,glora,lokr,loha}/module.py` match gate precision to the computation. With a positive minimum rank, the first entry stays active, so this schedule leaves LoKr and LoHa fully enabled.

---

## 6. Minimal mental model

1. LoRA modules share a mask by reference. ReFT has its own width and buffer.
2. A rank gate selects a prefix of the bottleneck. A scalar gate controls the whole branch.
3. Inference uses full rank.
