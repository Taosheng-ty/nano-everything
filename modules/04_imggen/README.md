# Module 4: Text + Image → Image with a Flow-Matching DiT

*Part of [nano-everything](../../README.md), module 4. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You reuse the base model's blocks (`Linear`, `RMSNorm`, `SwiGLU`, RoPE, attention) to build
a diffusion transformer that takes a caption and a reference image and generates an image:
colorize a grayscale photo, fill a hole, or draw from text alone. The mechanism is the one
SD3, FLUX, Qwen-Image and OmniGen ship: a straight-line noising path with a velocity target,
patch tokens with multi-axis rotary positions, adaLN-Zero conditioning on the timestep,
text and reference tokens in the same attention sequence as the noisy image, classifier-free
guidance, and an ODE solver at sampling time. You train it on 64x64 COCO on one GPU (78 minutes on an H200 for the 30k-step run, 3.3
GPU-hours for both reference runs) and measure it against baselines that cost nothing. Budget a weekend: an
afternoon for §1–§4, an evening for §5–§6 and the written problems, one training run.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Flow matching](#1-flow-matching) ·
[§2 The DiT](#2-the-dit-patches-multi-axis-rope-adaln-zero) ·
[§3 In-context conditioning](#3-in-context-conditioning) ·
[§4 Classifier-free guidance](#4-classifier-free-guidance) ·
[§5 Tasks](#5-tasks-colorization-inpainting-text-to-image) ·
[§6 Evaluation](#6-evaluation) ·
[§7 Training](#7-training-on-coco) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- derive the rectified-flow velocity target from the interpolation path, invert it to
  $x_0$, $\varepsilon$ and the score, and say why one Euler step is exact on a straight path
  (the §1 tests check every one of these identities numerically);
- write down the optimal velocity field for Gaussian data in closed form and check a
  least-squares regressor and two ODE solvers against it;
- build a DiT block whose adaLN-Zero gates make the whole network the identity at
  initialisation, and count its FLOPs per sampling step at SD3-Medium shapes;
- lay out text, a reference image and a noisy target in one attention sequence with
  three-axis position ids, so one network does colorization, inpainting and text-to-image;
- implement classifier-free guidance and show which tilted distribution it samples from;
- evaluate a generative model against copy baselines and a Fréchet distance with its noise
  floor, and read a table where the model loses on PSNR while producing better pictures.

**Budget.** Points are coding + written; hours assume you have done the base module.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Flow matching | 3 + 2 | 2 | CPU |
| §2 The DiT | 4 + 3 | 3 | CPU |
| §3 In-context conditioning | 4 + 1 (+ 2 optional) | 3 | CPU |
| §4 Classifier-free guidance | 2 + 1 | 1 | CPU |
| §5 Tasks | 1 | 0.5 | CPU |
| §6 Evaluation | 2 + 1 | 1 | CPU |
| §7 Training | 3 | 1 + waiting | 1.3 GPU-hours (one H200, 30k steps; + 2 for the 60k-step continuation) |
| **Total** | **19 + 8 = 27 (+ 2 optional)** | ~12 | |

---

## 0. Why a researcher should build this

Every current image and video model (SD3 [3], FLUX [6], Qwen-Image [11], Sora-style video,
Bagel [10], OmniGen [9]) is the same five ideas: a straight-line noising path with a
velocity target, a transformer over patches with rotary positions, conditioning by putting
text and images into one attention sequence (with one weight stream shared by everything,
as in OmniGen and here, or one stream per modality joined at attention, as in SD3's MMDiT,
Qwen-Image and Bagel), classifier-free guidance, and an ODE solver at sampling time. None of
them is long. What makes the systems hard is scale and data, not the math. After this module
you can read any of those papers and point at the three lines that differ.

For someone doing RL on LLM agents, the transfer is direct:

| Idea here | Where it shows up in your work |
|---|---|
| Velocity regression, loss weighting over $t$ (§1) | the ELBO weighting in Module 3 (`modules/03_dlm/README.md`) is the same object |
| In-context conditioning, loss on target tokens only (§3) | prompt-masking in SFT; multimodal rollouts that mix image and text tokens |
| Classifier-free guidance (§4) | guidance-as-reweighting is the same trick as a KL-regularised policy improvement step |
| Copy-the-reference baselines, pixel FD (§6) | if your metric cannot tell the trivial baseline from the model, it cannot tell two models apart either |
| Multi-axis RoPE (§2) | the position-id design in Qwen-VL and in Module 2 (`modules/02_vlm/README.md`) |
| adaLN-Zero (§2) | the identity-at-init trick that lets a deep stack be trained from zero gates |

![Figure 1](samples/fig_dit_block.png)

*Figure 1. Left: the one sequence the model attends over, at the reference run's shapes:
32 caption tokens, 256 reference patches (RGB + mask, $4 \times 4$ pixels each) and 256 noisy
target patches, each segment with its own input projection, type embedding and position
ids; only the target tokens receive noise, a loss and the output head. Right: one DiT block.
The timestep enters through adaLN-Zero: a zero-initialised linear map from the timestep
embedding produces shift, scale and gate for the attention branch and for the FFN branch,
so at step 0 every block is the identity.*

**What you will not build.** A VAE latent space, text encoders beyond a learned embedding
table, high resolution, video, or distillation. All are engineering layers over the same
core; Appendix A says what the real system does at each point and Appendix B lists where to
read about each.

**Recommended path.** §1 → §2 → §3 → §4 → §5 → §6, then §7. §2 and §3 carry most of the
points; §5 is short. Write the §1 and §2 written parts before training anything: the FLOPs
count is what tells you why the real systems work in a latent space.

---

## 1. Setup

```
nano_everything/imggen/skeleton.py     ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/imggen/reference.py    ← full solution; peek only after a section passes
nano_everything/imggen/prepare.py      ← builds the 64x64 COCO dataset (provided)
nano_everything/imggen/train.py        ← train / eval / play CLI (provided; imports the reference)
modules/04_imggen/make_skeleton.py     ← regenerates the skeleton from the reference
modules/04_imggen/make_figures.py      ← Figures 1–3 of this handout
modules/04_imggen/make_showcase.py     ← scored gallery of held-out inpaintings and colorizations
modules/04_imggen/test_imggen.py       ← the grader, one test group per section
modules/04_imggen/README.md            ← this handout (handout.pdf is the same text typeset)
modules/04_imggen/samples.md           ← results of the reference runs, with sample sheets
modules/04_imggen/samples/             ← the PNGs and GIFs (eval sheets, training progression, Try-it outputs)
```

All data, runs and checkpoints live under `$NANO_DATA` (default `./data`; see the repository
README). Commands below write them as `data/imggen/...`.

Select the implementation with an environment variable:

```bash
IMGGEN_IMPL=skeleton  python -m pytest modules/04_imggen/test_imggen.py -k "path_and_velocity"   # your code
IMGGEN_IMPL=reference python -m pytest modules/04_imggen/test_imggen.py                         # sanity check the grader
```

CPU tests use a 16x16 image, patch 4, $d_\text{model} = 32$ model and finish in seconds. One
test is GPU-marked (a 250-step toy training run) and is skipped without CUDA.

**Workflow.** Read the section, open the functions it names in `imggen/skeleton.py`. Each
stub has a docstring that is the spec (arguments with shapes, return value, pitfalls the
tests catch) and a `# TODO` block listing the steps the reference takes and the grader
command. Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the
researcher's takeaway. Written parts of a problem go in a notebook or text file of your own;
the answers are in Appendix D, so check yourself only after writing.

**Notation.** Images are float tensors in $[-1, 1]$ of shape $(B, C, H, W)$ with $C = 3$ for
the target and $C = 4$ (RGB + mask) for the reference; $p$ is the patch side, $G = H / p$ the
grid side, so an image is $G^2$ tokens of $p^2 C$ numbers. $L$ caption slots (32, padded, with
a key mask), $N = L + 2 G^2$ tokens in the sequence (544 at the reference shapes). $d$ is
$d_\text{model}$, $h$ the number of heads, $d_h = d / h$. Time $t \in [0, 1]$: $t = 0$ is clean
data $x_0$, $t = 1$ is pure Gaussian noise $\varepsilon$, $x_t$ is the point on the path, $v$
the velocity, $s$ the guidance scale, $c$ the timestep embedding. Captions are TinyStories-BPE
token ids (the base model's 10k vocabulary).

**Accounting used throughout.** The reference run has $d = 384$, $h = 6$ ($d_h = 64$), 8 blocks,
$d_\text{ff} = 1024$, $p = 4$, $G = 16$, $L = 32$: 26M parameters and $N = 544$ tokens. A
transformer block over $N$ tokens of width $d$ with a 4× MLP costs, in multiply-accumulates
(MACs), $4 N d^2$ for the four attention projections, $2 N^2 d$ for scores and values, and
$8 N d^2$ for the MLP; at 2 FLOPs per MAC

```math
F_\text{block}(N, d) \;=\; 2\,\big(12\, N d^2 + 2\, N^2 d\big) \;=\; 24\, N d^2 + 4\, N^2 d ,
```

which the §2 written problem evaluates at SD3-Medium shapes (this module's SwiGLU has three
matrices of $d \times d_\text{ff}$ with $d_\text{ff} = 8d/3$, the same MLP cost).

---

## §1 Flow matching

**Background.** Rectified flow [1] and flow matching [2] replace the DDPM variance schedule
[16] with a straight line between a data point and a noise sample,

```math
x_t = (1 - t)\, x_0 + t\, \varepsilon, \qquad x_0 \sim p_\text{data},\; \varepsilon \sim \mathcal N(0, I),\; t \in [0, 1].
\qquad (1)
```

Its time derivative is constant along the path,

```math
v = \frac{d x_t}{d t} = \varepsilon - x_0 ,
\qquad (2)
```

so a network $v_\theta(x_t, t)$ trained to regress $v$ from $(x_t, t)$ learns a vector field.
Sampling integrates the ODE from noise at $t = 1$ to data at $t = 0$; the Euler step from $t$
to $t' < t$ is

```math
\frac{d x}{d t} = v_\theta(x, t), \qquad x_{t'} = x_t + (t' - t)\, v_\theta(x_t, t).
\qquad (3)
```

Predicting $v$, $\varepsilon$, $x_0$ or the score are reparameterisations of each other: from
eq. 1 and eq. 2,

```math
x_0 = x_t - t\, v, \qquad \varepsilon = x_t + (1 - t)\, v, \qquad
\nabla_{x_t} \log p_t(x_t \mid x_0) = -\frac{x_t - (1-t) x_0}{t^2} = -\frac{\varepsilon}{t} ,
\qquad (4)
```

the last because $p_t(x_t \mid x_0) = \mathcal N((1 - t) x_0, t^2 I)$; this is the bridge to
score matching [17]. SD3 and FLUX regress $v$ because it is well conditioned at both ends of
the path. The conditional flow-matching loss is a plain mean squared error, optionally
restricted by a mask to the positions that count:

```math
\mathcal L(\theta) = \mathbb E_{x_0, \varepsilon, t}\, \big\| v_\theta(x_t, t) - (\varepsilon - x_0) \big\|^2 .
\qquad (5)
```

The minimiser of eq. 5 is the posterior mean $\mathbb E[v \mid x_t, t] = \mathbb E[\varepsilon \mid x_t] -
\mathbb E[x_0 \mid x_t]$. For one data distribution it is known in closed form, and the tests
use it as an oracle: when $x_0 \sim \mathcal N(0, I)$, $x_t$ is Gaussian with variance
$\sigma_t^2 = (1-t)^2 + t^2$ and

```math
\mathbb E[v \mid x_t] = \frac{2t - 1}{(1 - t)^2 + t^2}\; x_t .
\qquad (6)
```

Which $t$ to train on matters. SD3 [3, §3.1] draws $t$ logit-normally,

```math
t = \sigma(z), \qquad z \sim \mathcal N(m, s^2), \qquad \sigma(z) = \frac{1}{1 + e^{-z}} ,
\qquad (7)
```

which concentrates the batch on intermediate noise levels (the Notice says why). Finally,
Heun's method [19] uses two evaluations per step to get second-order accuracy,

```math
\tilde x = x_t + (t' - t)\, v_\theta(x_t, t), \qquad
x_{t'} = x_t + (t' - t)\, \tfrac{1}{2}\big( v_\theta(x_t, t) + v_\theta(\tilde x, t') \big),
\qquad (8)
```

with a plain Euler step at the end (nothing to evaluate at $t = 0$).

![Figure 2](samples/fig_flow_path.png)

*Figure 2. Left: eq. 1 for six $(x_0, \varepsilon)$ pairs in one dimension. Every path is a
straight line, so the regression target (orange arrows) is the same vector at every $t$ along
a path. Right: the exact field of eq. 6 for Gaussian data (grey arrows, drawn in the
direction sampling moves) and ten Euler steps from six noise samples. The field is zero at
$t = \tfrac12$ because $x_0$ and $\varepsilon$ enter $x_t$ with equal weight there, so
$\mathbb E[x_0 \mid x_t] = \mathbb E[\varepsilon \mid x_t]$ by symmetry (not because the marginals
agree: $\mathrm{Var}(x_t) = \tfrac12$ at $t = \tfrac12$); running backwards
from $t = 1$ the samples contract to variance $\tfrac12$ at $t = \tfrac12$ and expand back to unit
variance by $t = 0$.*

**Spec.** `sample_timesteps(n, method, generator, device, mean, std, eps)` with `"uniform"`
and `"logit_normal"` (eq. 7), clamped to $[\epsilon, 1 - \epsilon]$. `interpolate(x0, eps, t)`
is eq. 1, `velocity_target(x0, eps)` eq. 2, `x0_from_velocity`, `eps_from_velocity` and
`score_from_velocity` the three parts of eq. 4; `t` is always a `(B,)` tensor broadcast over
the image axes. `flow_matching_loss(v_pred, x0, eps, mask=None)` is eq. 5 with the mask
expanded to the error's shape and the mean taken over counted elements.
`optimal_gaussian_velocity(x_t, t)` is eq. 6. `euler_sample(v_fn, x1, steps, t_schedule)` and
`heun_sample(...)` integrate eq. 3 / eq. 8 from `x1` over `steps + 1` times from 1 down to 0
(uniform by default), calling `v_fn(x, t)` with `t` of shape `(B,)`.

> **Problem (flow_matching): The path, the target, the oracle and two solvers (3 + 2 points)**
>
> (a) Implement the ten §1 functions (3 points). **Deliverable:** code in
> `nano_everything/imggen/skeleton.py` passing
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py \
>     -k "path_and_velocity or loss_and_mask or timestep_samplers or gaussian_oracle or linear_velocity"
> ```
> `test_path_and_velocity_identities` checks eq. 4 to 1e-5 (the score to 1e-4) and the finite
> difference of eq. 1 against eq. 2 to 1e-3. `test_gaussian_oracle_and_samplers` is the one to think about: a
> least-squares fit of $v$ on $x_t$ over 200k Gaussian samples must land within 0.02 of eq. 6
> at $`t \in \{0.2, 0.5, 0.8\}`$, integrating eq. 6 from noise must give unit-variance samples
> with both solvers, and Heun with 10 steps must beat Euler with 20 against a 2000-step
> reference. `test_samplers_are_exact_for_linear_velocity` is exact.
>
> (b) *Written: the velocity target and one Euler step* (1 point). Starting from eq. 1,
> derive eq. 2 and show that, for a single pair $(x_0, \varepsilon)$ with the exact velocity,
> one Euler step of eq. 3 from $x_1 = \varepsilon$ to $t' = 0$ returns $x_0$ exactly. Then
> explain in one or two sentences why a *trained* model cannot do the same: what does
> $x_1 - v_\theta(x_1, 1)$ equal if $v_\theta$ is the minimiser of eq. 5, and what does that
> image look like? **Deliverable:** a derivation of at most ten lines plus the sentences.
>
> (c) *Written: the Gaussian oracle* (1 point). Derive eq. 6 for $x_0 \sim \mathcal N(0, I)$
> (hint: $x_t$ and $x_0$ are jointly Gaussian; $\mathbb E[x_0 \mid x_t] = \mathrm{Cov}(x_0, x_t)
> \mathrm{Var}(x_t)^{-1} x_t$, and the same for $\varepsilon$). Evaluate the coefficient at
> $t = 0.2$, $0.5$ and $0.8$ to two decimals. **Deliverable:** the derivation (at most ten
> lines) and the three numbers.

**Notice.** Derive eq. 6 by hand before implementing it. The exercise shows what the network
is actually asked to do: estimate $\mathbb E[x_0 \mid x_t]$ and $\mathbb E[\varepsilon \mid x_t]$,
which are the same posterior mean read two ways. Also notice why logit-normal sampling helps,
and get the direction right: at $t \approx 0$ the network sees $x_0$ and must predict
$\varepsilon$, at $t \approx 1$ it sees $\varepsilon$ and must predict $x_0$. In both cases the
target is independent of the input, so the irreducible MSE is *maximal* at the ends, not
minimal, and the gradient there carries no information about the data. The useful signal
lives at intermediate $t$, where $x_t$ still shows the data and the noise is large enough that
the posterior mean is nontrivial. Uniform $t$ spends a large share of every batch at the
uninformative ends; logit-normal moves it to the middle. OMITTED here: SD3 and FLUX
additionally *shift* the schedule toward noise at high resolution,
$t' = s t / (1 + (s - 1) t)$ with $s \approx 3$ at $1024^2$, because with more pixels the same
$t$ destroys less information; at 64x64 the unshifted schedule is fine.

---

## §2 The DiT: patches, multi-axis RoPE, adaLN-Zero

**Background.** A diffusion transformer [4] treats an image as a sequence of patch tokens:

```math
\text{patchify}: (B, C, H, W) \;\to\; \Big(B,\; \tfrac{H}{p}\tfrac{W}{p},\; p^2 C\Big), \qquad
\text{token } n = r \tfrac{W}{p} + c \text{ holds patch } (r, c),
\qquad (9)
```

flattened with the channel moving fastest inside a patch. Two things then distinguish the
DiT from the LM blocks you already have. The **timestep** enters through a sinusoidal
embedding of $`1000\, t`$ (DiT's convention, so $t \in [0, 1]$ spans the same range as DDPM's
integer timesteps) followed by a two-layer MLP,

```math
\phi(t) = \big[\, \cos(1000\, t\, \omega_i) \,\big|\, \sin(1000\, t\, \omega_i) \,\big]_{i < d_f / 2}, \qquad
\omega_i = 10000^{-2i / d_f}, \qquad c = W_2\, \mathrm{silu}(W_1 \phi(t)),
\qquad (10)
```

and **positions** are two-dimensional. Modern models handle this by giving different rotary
pairs different position axes. Pair $k$ of a head rotates by

```math
\theta_k = \mathrm{pos}[\mathrm{axis}(k)] \cdot \Theta^{-2k / d_h}, \qquad k = 0, \dots, d_h / 2 - 1 ,
\qquad (11)
```

with the same frequencies and the same interleaved-pair convention as the base model's RoPE
[22], so a token whose three position ids are equal gets exactly 1-D RoPE. There are two
families of $\mathrm{axis}(k)$. Qwen2-VL's M-RoPE [7] splits *one* shared frequency ladder
into per-axis sections; FLUX (`EmbedND`, `axes_dim = (16, 56, 56)`) [6], CogVideoX [23], Wan
[24] and HunyuanVideo give each axis its *own* complete ladder over a disjoint slice of the
head dimension. This module follows the shared-ladder family with Qwen3-VL's interleaving
[8] (see the second Notice and Figure 3) and ships the FLUX layout as a `per_axis=True`
switch so you can compare the frequency allocations.

The third ingredient is **adaLN-Zero**: a linear map from the timestep embedding produces a
per-block shift, scale and gate for each branch, with the gate zero-initialised so every
block starts as the identity,

```math
\begin{aligned}
(\beta_a, \gamma_a, g_a, \beta_f, \gamma_f, g_f) &= W_\text{ada}\, \mathrm{silu}(c), \qquad
\mathrm{modulate}(x, \beta, \gamma) = x\,(1 + \gamma) + \beta, \\
x &\leftarrow x + g_a \odot \mathrm{Attn}\big(\mathrm{modulate}(\mathrm{RMSNorm}(x), \beta_a, \gamma_a)\big), \\
x &\leftarrow x + g_f \odot \mathrm{FFN}\big(\mathrm{modulate}(\mathrm{RMSNorm}(x), \beta_f, \gamma_f)\big),
\qquad W_\text{ada} = 0 \text{ at init.}
\end{aligned}
\qquad (12)
```

SIMPLIFIED at this point: we patchify *pixels* of a 64x64 image (256 tokens of $4 \times 4 \times 3$).
SD3 and FLUX patchify 16-channel VAE latents [18] at 8× spatial compression, so a 1024x1024
image becomes $128 \times 128 \times 16$ latents and 4096 tokens of $2 \times 2$ patches; in
pixels it would be 65,536 tokens of $4 \times 4$ and attention would cost 256× more (the written
part makes you count it). Nothing else in the block changes between the two; the VAE is a
separate model (Appendix A). Also SIMPLIFIED: the original DiT normalises with LayerNorm
without affine parameters; we use the base model's `RMSNorm`, as FLUX's blocks do.

**Spec.** `patchify(img, p)` / `unpatchify(tokens, p, c, h, w)` (eq. 9) and
`grid_positions(gh, gw)` → `(gh·gw, 2)` of `(row, col)`. `TimestepEmbedder(d_cond, freq_dim)`:
`features(t)` → `(B, freq_dim)` is eq. 10's $\phi$ with the cos block first; `forward` is
`mlp2(silu(mlp1(features)))`. `MultiAxisRoPE(theta, d_head, sections=(n_t, n_h, n_w),
interleaved=True, per_axis=False)`: `__init__` (given) builds the buffers `inv_freq[k]` and
`axis[k]` for the three layouts; `forward(x, pos_ids)` rotates `x: (..., N, d_head)` by eq. 11
with `pos_ids: (..., N, 3)`. `interleaved=False` hands each axis a contiguous block of pairs
(Qwen2-VL: `[t, t, h, h, h, w, w, w]`), `interleaved=True` cycles through the axes so every axis
gets fast and slow frequencies (Qwen3-VL: `[t, h, w, t, h, w, h, w]`). `Attention(d_model,
n_heads, rope, fused=True)`: bidirectional, `key_mask: (B, N)` True = may attend, and a `fused`
flag that routes through `F.scaled_dot_product_attention` (identical math, fused kernel) or
`modules.scaled_dot_product_attention` from the base model. `modulate(x, shift, scale)`,
`DiTBlock(d_model, n_heads, d_ff, d_cond, rope).forward(x, c, pos_ids, key_mask)` and
`FinalLayer(d_model, d_cond, out_dim).forward(x, c)` are eq. 12 with zero-initialised adaLN
(and output) weights.

> **Problem (dit_blocks): Patches, positions and the adaLN-Zero block (4 + 3 points)**
>
> (a) Implement `patchify`, `unpatchify`, `grid_positions`, `TimestepEmbedder.features` and
> `.forward`, `MultiAxisRoPE.forward`, `Attention.forward`, `modulate`, `DiTBlock.forward`
> and `FinalLayer.forward` (4 points). **Deliverable:** code passing
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py \
>     -k "patchify or multi_axis_rope or adaln or attention_key_mask or fused_attention or timestep_embedder"
> ```
> `test_multi_axis_rope_reduces_to_1d_for_text` compares against
> `modules.RotaryPositionalEmbedding` to 1e-5 on text positions for both shared-ladder
> layouts, then checks the relative-position property on 2-D ids and that the three fastest
> pairs cover all three axes. `test_multi_axis_rope_per_axis_ladders` covers the FLUX-style
> `per_axis=True` branch (provided in `__init__`; read it against the shared-ladder code).
> `test_adaln_zero_blocks_are_identity_at_init` requires the block to be the identity to
> 1e-5 and the final layer to output *exactly* zeros at initialisation.
> `test_timestep_embedder_features_known_values` pins $\phi(0.001)_0 = \cos 1$ and
> $\phi(0.5)_{d_f/2} = \sin 500$.
>
> (b) *Written: FLOPs per sampling step at SD3-Medium shapes* (2 points). SD3-Medium [3]
> generates a $1024 \times 1024$ image as $128 \times 128 \times 16$ latents (VAE at 8×),
> patch size 2, so $N_\text{img} = 4096$ image tokens, plus $N_\text{txt} = 333$ text tokens
> (77 CLIP + 256 T5, the released pipeline's default; the paper's Figure 2 trains with
> 77 + 77); $d = 1536$, 24 MMDiT blocks, MLP ratio 4, one joint attention over all
> $N = N_\text{img} + N_\text{txt}$ tokens per block. Count 2 FLOPs per MAC and ignore adaLN,
> embeddings and biases (they are $O(d^2)$ per block, not $O(N d^2)$). Using
> $F_\text{block}$ from §1 Setup, give: the MACs per block for the projections, the attention
> scores and values, and the MLP; the FLOPs of one forward pass; the FLOPs of one sampling
> step with classifier-free guidance (two forwards); and the total for 28 steps. Then the
> fraction of block FLOPs that is attention, and the time for the 28 steps on a GPU that
> sustains $10^{15}$ FLOP/s. **Deliverable:** a table with those six numbers (two significant
> figures) and the formula used for each row, and one sentence on the timing.
>
> (c) *Written: pixels instead of latents* (1 point). Keep everything in (b) but patchify the
> $1024 \times 1024 \times 3$ pixels directly with patch 4, as this module does at 64x64.
> How many image tokens are there, by what factor do the attention score FLOPs grow, and
> what fraction of a block's FLOPs is attention now? **Deliverable:** the three numbers and
> one sentence on what this says about why every production model uses a VAE.

**Notice.** Zero-init is not a detail. With gates at zero, a 30-layer DiT at step 0 is a
stack of identities and the residual stream carries the input patches straight to a
zero output head; the network predicts $v = 0$, which is the safest possible guess
(sampling leaves $x_1$ alone). Each block then switches on gradually. Compare with the
LM, where you rely on small-variance initialisation to achieve the same effect
approximately. When you see a diffusion training run diverge in the first thousand steps,
check whether someone removed the zero-init.

**Notice (we hit this).** The frequency layout of multi-axis RoPE matters more than it
looks. With contiguous sections and $d_h = 64$, the $w$ axis owns pairs 20–31, whose inverse
frequencies are at most $10000^{-40/64} \approx 0.0032$: adjacent columns of a 16-wide patch
grid differ by 0.003 radians and the two outermost columns by 0.047, so the model
effectively cannot tell columns apart. The first reference run used that layout. Its loss
at step 500 was 0.267, its colorizations at step 5000 scored 12.4 dB PSNR against a 24.9 dB
copy baseline, and the samples had a strong 4-pixel grid texture because the network could
only localise patches by row. Interleaving the axes across the frequency spectrum (every
third pair, so each axis gets some of the fastest frequencies) fixed it: loss 0.177 at step
500, coherent reference-following samples by step 2500. Qwen3-VL made the same change over
Qwen2-VL for the same reason. `test_multi_axis_rope_reduces_to_1d_for_text` now asserts
that the three fastest pairs cover all three axes.

---

## §3 In-context conditioning

**Background.** The older way to condition a diffusion model is cross-attention to a frozen
text encoder [18]. The current way, from MMDiT (SD3) [3] through Qwen-Image [11], Bagel [10]
and OmniGen [9], is to put the conditions into the same attention sequence as the noisy
image and let self-attention do the work. The models differ in how much they share: SD3's
MMDiT and Qwen-Image keep two weight streams (text, image) that meet only in joint
attention, Bagel routes modalities to separate expert blocks, and OmniGen runs one set of
weights over everything. This module does the OmniGen thing because it is the smallest:
text tokens, clean reference-image patches and noisy target patches all go through the same
blocks; only the target positions get a loss. The model tells modalities apart by a type
embedding and by their position ids,

```math
\text{text } i \mapsto (i, i, i), \qquad
\text{reference } (r, c) \mapsto (L,\; L + r,\; L + c), \qquad
\text{target } (r, c) \mapsto (L + G,\; L + G + r,\; L + G + c).
\qquad (13)
```

The reference and target share spatial coordinates up to the offset $G$, which is what lets
attention line up pixel $(r, c)$ of the reference with pixel $(r, c)$ of the target, while the
offset keeps every triple unique; FLUX.1 Kontext [12] does the same with an offset on a
virtual time axis.

![Figure 3](samples/fig_positions.png)

*Figure 3. Left: eq. 13 on the $(h, w)$ plane for a small instance ($L = 6$, $G = 4$); the
$t$ id (not drawn) is $i$ for text, $L$ for the reference and $L + G$ for the target, so the
two images never collide even where their $(h, w)$ ranges would. Right: which axis drives
each of the 32 rotation pairs at $d_h = 64$ under the three layouts of §2; bar height is the
log frequency. With contiguous sections the $w$ axis gets only the slowest third of the
ladder.*

SIMPLIFIED at this point: the text enters through `text_embed`, a learned embedding table
over the 10k TinyStories BPE, trained from scratch with the rest of the model. SD3 and
FLUX feed frozen T5-XXL token states (plus pooled CLIP) into the sequence, OmniGen starts
from Phi-3's embeddings and weights, and Qwen-Image uses Qwen2.5-VL hidden states. That is
where most caption understanding comes from in the real systems; here it is learned from
600k captions.

**Spec.** `build_position_ids(text_len, grid, batch)` → `(B, L + 2G², 3)` is eq. 13.
`InContextDiT(cfg)` has `text_embed` (vocab → $d$), `ref_in = Linear(p²·4, d)`,
`tgt_in = Linear(p²·3, d)`, `type_embed(3, d)`, learned `null_text` and `null_ref` vectors,
a `TimestepEmbedder`, a `MultiAxisRoPE`, the blocks and a `FinalLayer`.
`build_sequence(x_t, text_ids, text_mask, ref, drop_text, drop_ref)` → `(h, key_mask, pos)`:
embed the three segments in the order `[text | reference | target]`, replace dropped text
by `null_text` (key mask keeps only slot 0) and dropped references by `null_ref` at every
position, add the type embedding (0, 1, 2), build the position ids.
`forward(x_t, t, text_ids, text_mask, ref, drop_text, drop_ref)` → `(B, 3, H, W)`: call
`build_sequence`, run the blocks under the timestep embedding with the key mask, apply the
final layer to the last $G^2$ tokens only, `unpatchify`. Implement and pass `build_sequence`
first; it is the half of the method that the other tests cannot localise for you.

> **Problem (in_context): One sequence for text, reference and target (4 + 1 points)**
>
> (a) Implement `build_position_ids`, `InContextDiT.build_sequence` and
> `InContextDiT.forward` (4 points). **Deliverable:** code passing
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py \
>     -k "position_ids or build_sequence or model_shapes or loss_only_depends or training_step"
> ```
> `test_build_sequence_layout_and_key_mask` pins the assembled sequence segment by segment
> (content to 1e-5, key mask exactly, position ids exactly) before any block runs.
> `test_loss_only_depends_on_target_and_conditioning_flows` checks each wire: changing the
> caption changes the output, changing padded caption slots does not, changing the
> reference does, dropping text or reference makes the corresponding input irrelevant, and
> batch rows are independent. `test_training_step_reduces_loss_on_a_fixed_batch` requires 60
> AdamW steps to halve the loss on one fixed batch.
>
> (b) *Written: what the in-context sequence costs* (1 point). At the reference shapes
> ($L = 32$, $G^2 = 256$) the model attends over $N = 544$ tokens. The alternative is a DiT
> over the 256 target tokens only, with a cross-attention layer per block from the 256
> target queries to the 288 condition tokens (text + reference) as keys. Count the
> query–key dot products per head per block in both designs (self-attention $N_q N_k$ each)
> and give the ratio. Then say in one or two sentences what the in-context design buys for
> that factor. **Deliverable:** the two counts, the ratio, and the sentences.

### §3b (optional) The dual-stream MMDiT block

**Spec.** `MMDiTBlock(d_model, n_heads, d_ff, d_cond, rope)`: two `DiTBlock`-sized weight
sets, `txt` for the first `n_text` tokens and `img` for the rest. Each stream applies its
own adaLN, norms, `q/k/v` projections and FFN; the one shared operation is attention,
computed jointly over the concatenated `q, k, v` of both streams (RoPE and key mask as in
`Attention`), then split back and projected by each stream's own `o_proj`. With both
streams tied to one `DiTBlock`'s weights it must equal that block exactly, and it must be
the identity at init. `ImgGenConfig(dual_stream=True)` swaps it into `InContextDiT`;
`imggen/train.py train --dual-stream` trains it.

> **Problem (mmdit): The dual-stream MMDiT block (2 points)**
>
> Optional. Implement `MMDiTBlock.forward` (2 points). **Deliverable:** code passing
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py -k "mmdit"
> ```
> The test ties the streams to a `DiTBlock` and demands agreement to 1e-5, then perturbs
> only the text stream's FFN (image tokens must not change within the block) and only its
> value projection (image tokens must change: joint attention is the only bridge).

**What it buys, measured.** Same recipe as §7 for 10k steps from scratch on one GPU, seed
0, evaluated on the same 1000 val images (cfg 2.0, 50 steps):

| 10k steps | params | min/run | Colorize PSNR / SSIM | Inpaint PSNR / hole PSNR | T2I pixel-FD | Same noise, two captions |
|---|---|---|---|---|---|---|
| single stream (`DiTBlock`) | 25.7M | 19.5 | 20.02 / 0.862 | 21.31 / 14.09 | 1.95 | 0.080 |
| dual stream (`MMDiTBlock`) | 46.9M | 22.2 | 20.81 / 0.869 | 21.48 / 14.25 | 1.77 | 0.236 |

The dual-stream model is ahead on every number at 10k steps, and the caption's effect on a
fixed noise is three times larger (0.236 vs 0.080): giving the 32 text tokens their own
weights lets the text path specialise instead of competing with 512 image tokens for the
same projections. It costs 1.8x the parameters (the text stream is a full copy of the
block) for 14% more wall-clock, because the text stream only ever processes 32 tokens.
This is the trade SD3 made and FLUX kept for its 19 double blocks before switching to 38
cheaper single-stream blocks; Qwen-Image keeps it throughout. Whether the gap survives
longer training is the obvious follow-up; the released checkpoint is single-stream.

**Notice.** Nothing in the architecture says "colorize" or "inpaint". The task is implied
by the reference's content: a gray image, an image with a hole and a mask channel, or no
image at all. This is how one model does editing, inpainting, and text-to-image in
OmniGen and Bagel, and it is the same move as instruction tuning: the conditioning
sequence is the instruction. The design question that remains is position ids. Try
giving the reference and target the *same* positions (no $G$ offset) and see what the
test says about uniqueness, then think about what attention would have to learn to tell
them apart.

---

## §4 Classifier-free guidance

**Background.** Ho and Salimans [5]: train one network on both conditional and
unconditional inputs by randomly dropping the condition, then at sampling time
extrapolate,

```math
\tilde v = v_\theta(x_t, t, \varnothing) + s\, \big( v_\theta(x_t, t, c) - v_\theta(x_t, t, \varnothing) \big),
\qquad (14)
```

where $c$ is the condition (caption, reference, or both) and $\varnothing$ the learned null
condition. With $s > 1$ the sample moves toward regions where the condition is more
predictive. It is the single largest quality lever in every deployed diffusion model and
it comes for free from a 10% dropout during training. Because eq. 4 is linear in $v$, the
same extrapolation holds for $\varepsilon$ and for the score, which is what the written part
uses to say which distribution eq. 14 samples from.

**Spec.** `drop_conditions(batch, p_text, p_ref)` returns independent Bernoulli masks.
`cfg_velocity(model, x_t, t, text_ids, text_mask, ref, scale, drop_ref_uncond=True,
drop_ref_cond=None)` returns `v_cond` itself when `scale == 1` (no second forward pass),
otherwise eq. 14. The unconditional branch always drops the text and, when
`drop_ref_uncond`, the reference too; `drop_ref_cond` is the per-row flag that keeps the
reference dropped in the *conditional* branch as well, which is how a T2I row (no reference
exists) is sampled. `sample(model, text_ids, text_mask, ref, steps, scale, method, generator,
drop_ref, x1)` wraps the integrators of §1 around `cfg_velocity`, passes `drop_ref` through
as `drop_ref_cond`, and clamps to $[-1, 1]$.

> **Problem (cfg): Classifier-free guidance (2 + 1 points)**
>
> (a) Implement `drop_conditions`, `cfg_velocity` and `sample` (2 points). **Deliverable:**
> code passing
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py -k "cfg_scale"
> ```
> `test_cfg_scale_one_is_exactly_conditional_and_drop_masks` uses `torch.equal` at
> `scale = 1` (the conditional velocity itself, not `v_u + 1.0 · (v_c − v_u)`), checks eq. 14
> at `scale = 3` and `scale = 0` to 1e-5, and requires `sample` at `scale = 1` to equal a
> hand-written Euler loop from the same seed.
>
> (b) *Written: which distribution does guidance sample from?* (1 point). Using eq. 4,
> write the score $\nabla \log p_t(x_t \mid c)$ as an affine function of $v_\theta(x_t, t, c)$
> and show that the guided velocity of eq. 14 is the velocity whose score is
> $`(1 - s)\, \nabla \log p_t(x_t) + s\, \nabla \log p_t(x_t \mid c)`$. Name the (unnormalised)
> density that score belongs to, and rewrite it with Bayes' rule as $`p_t(x_t)\, p(c \mid x_t)^s`$
> up to a constant. **Deliverable:** a derivation of at most ten lines and one sentence on
> what $s > 1$ does to that density.

**Notice.** Dropping text and reference *independently* during training is what makes
three conditionals available later from one network: text-only (T2I), reference-only,
and both. Which branch you call "unconditional" in `cfg_velocity` is a choice. Guiding
against "no text, keep reference" sharpens caption adherence while leaving the image
structure alone; guiding against "nothing" also sharpens the structural prior. Real
systems expose both as separate scales. Run the trained model with `--cfg 1.0`, `2.0`,
and `4.0` and look at what saturates first. Count the cost too: every guided step is two
forward passes (§2 written part), which is why FLUX.1-dev *distils* the guidance into the
network and conditions on $s$ instead, one forward per step.

---

## §5 Tasks: colorization, inpainting, text-to-image

**Background.** Palette [13] showed that one image-to-image diffusion model handles
colorization, inpainting and more when the task is given as a conditioning image. Here the
condition is the 4-channel reference `[RGB | mask]`: a grayscale image with an empty mask
(colorize), an image with a zeroed rectangle and the mask set inside it (inpaint), or nothing
at all with the reference dropped (text-to-image). The copy baseline is the prediction you
get for free from the reference and is what every reported number is measured against.

**Spec.** `make_reference(images, task, generator, mask)` builds the reference and the
`drop_ref` flags. Colorization: RGB = luma $0.299 R + 0.587 G + 0.114 B$ replicated (`to_gray`,
given), mask 0. Inpainting: RGB with a random rectangle (30% to 60% of each side,
`random_hole_mask`) zeroed, mask 1 inside. T2I: zeros with `drop_ref = True`.
`copy_baseline(ref, task)` is the free prediction: the gray image itself, or the reference
with the hole filled by the per-channel mean of the visible pixels.

> **Problem (tasks): References and copy baselines (1 point)**
>
> Implement `random_hole_mask`, `make_reference` and `copy_baseline` (1 point).
> **Deliverable:** code passing
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py -k "make_reference"
> ```
> `test_make_reference_and_baselines` checks the hole area lies in $[0.3^2, 0.6^2]$ of the
> image, that the hole is zeroed in the reference and *filled* with the mean visible colour
> in the baseline, and that an unknown task raises `ValueError`.

**Notice.** Always build the copy baseline before training anything. Grayscale-as-RGB
already scores 25 dB PSNR on COCO because most pixels are not very saturated: the mean
absolute chroma of a real 64x64 COCO image is 0.105 (in $[-1, 1]$ units), so predicting
zero chroma is a strong regression-to-the-mean answer. A *sampled* colorization commits
to one plausible palette, and every time it picks green grass where the photo had
brown, PSNR punishes it harder than it rewards the correct guesses. The reference run
loses to this baseline on PSNR (§7) while producing pictures that look obviously better
than gray. Hold both facts: the baseline keeps you honest, and a metric that prefers
the gray image over the colorized one is measuring the wrong thing for a multimodal
task. Inpainting has no such ambiguity (fill the hole with the mean colour is a weak
baseline), and there the model wins on every metric.

---

## §6 Evaluation

**Background.** Three measurements. PSNR on the $[0, 1]$ scale, $10 \log_{10}(1 / \text{MSE})$
per image. The structural similarity index [15], computed from local Gaussian-weighted
statistics,

```math
\mathrm{SSIM}(a, b) = \frac{(2 \mu_a \mu_b + c_1)(2 \sigma_{ab} + c_2)}{(\mu_a^2 + \mu_b^2 + c_1)(\sigma_a^2 + \sigma_b^2 + c_2)},
\qquad c_1 = 0.01^2,\; c_2 = 0.03^2,
\qquad (15)
```

averaged over channels and positions. And the Fréchet distance between Gaussians fitted to
two feature sets, the formula behind FID [14],

```math
d^2 = \| \mu_a - \mu_b \|^2 + \mathrm{Tr}\big( \Sigma_a + \Sigma_b - 2 (\Sigma_a \Sigma_b)^{1/2} \big),
\qquad (16)
```

where the matrix square root is taken through the eigendecomposition of the symmetric
product $\Sigma_a^{1/2} \Sigma_b \Sigma_a^{1/2}$ (same trace, and PSD, so the eigenvalues can be
clamped at zero before the square root). SIMPLIFIED: the features are `pixel_features`
(area-pooled to $8 \times 8 \times 3 = 192$ numbers, deliberately crude), not Inception
activations, so this pixel-FD measures colour and layout statistics and nothing semantic.

**Spec.** `psnr(a, b)` → `(B,)`, so `psnr(a, a + 0.2) == 20`. `ssim(a, b, window=7, sigma=1.5)`
→ `(B,)`: map to $[0, 1]$, valid (unpadded) convolution per channel with
`_gaussian_window` (given), eq. 15. `frechet_distance(feats_a, feats_b)` → float, eq. 16 in
float64. Provided, not to implement: `pixel_features`, `save_sample_sheet` (reference |
generated | ground truth with the caption), and `EMA` (warm-up decay; §7 says why).

> **Problem (evaluation): PSNR, SSIM and a Fréchet distance (2 + 1 points)**
>
> (a) Implement `psnr`, `ssim` and `frechet_distance` (2 points). **Deliverable:** code
> passing
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py \
>     -k "metrics or psnr_exact or frechet or sample_sheet or ema_warmup"
> ```
> `test_psnr_exact_value` wants 20 and 40 dB for offsets of 0.2 and 0.02.
> `test_frechet_distance_sees_covariance` feeds two zero-mean sets with diagonal covariances
> $\sigma_a = 1$ and $\sigma_b = 3$ in $d = 8$ dimensions and expects part (b)'s number within
> 5%. `test_ema_warmup_and_tracking` pins the provided EMA's warm-up decay.
>
> (b) *Written: the Fréchet distance of diagonal Gaussians* (1 point). Show that when
> $\mu_a = \mu_b$ and $\Sigma_a = \mathrm{diag}(\sigma_{a,i}^2)$,
> $\Sigma_b = \mathrm{diag}(\sigma_{b,i}^2)$, eq. 16 reduces to
> $\sum_i (\sigma_{a,i} - \sigma_{b,i})^2$, and evaluate it for the test's case. Then give the
> PSNR of a prediction that is off by a constant 0.2 everywhere in $[-1, 1]$ units.
> **Deliverable:** a derivation of at most six lines and the two numbers.

**Notice.** The pixel-statistics Fréchet distance here measures colour and layout
statistics in 192 dimensions, nothing semantic. It is reported with three anchors:
real-vs-real (the noise floor), uniform-noise-vs-real, and flat-gray-vs-real. A model
number is only meaningful relative to those. Real FID uses Inception features and has
its own well-documented failure modes; the habit to take away is to always report the
floor and a trivial baseline next to any distribution metric.

---

## §7 Training on COCO

Prepare the data once. It reads the COCO 2017 download [20, 21] that Module 2
(`modules/02_vlm/README.md`) made under `data/vlm/raw` (`train2017/`, `val2017/`, `annotations/captions_*.json`), and writes 64x64
arrays plus tokenized captions to `data/imggen/coco64` in about a minute on 48 cores:

```bash
python -m nano_everything.imggen.prepare
```

Smoke test the pipeline, then run for real on one GPU (pick it with `CUDA_VISIBLE_DEVICES`):

```bash
python -m nano_everything.imggen.train train --run smoke --steps 300 --sample-every 300
# 78 min on one H200 for the reference run (0.16 s/step at batch 128 with the GPU shared for half the run; 0.11 s/step alone)
nohup python -m nano_everything.imggen.train train --run full --steps 30000 \
    --batch 128 --n-layers 8 --d-model 384 --n-heads 6 --d-ff 1024 --lr 3e-4 --cfg 2.0 \
    > data/imggen/runs/full/train.log &
python -m nano_everything.imggen.train eval --run full --steps 50 --cfg 2.0
mkdir -p data/imggen/ckpt && cp data/imggen/runs/full/ckpt.pt data/imggen/ckpt/final.pt
```

The loss was still falling at 30k steps, so the released checkpoint is a continuation:
`--resume` loads model and EMA weights (and the optimizer state when the checkpoint has
one; the 30k checkpoint predates that, so AdamW restarted with a 500-step warm-up) and
trains another 60k steps with its own cosine schedule to the same floor. One data-side
change rides along: the task mix is shifted from 40/40/20 to 50/30/20 colorize/inpaint/T2I
(`--task-mix`), because colorization was the weak task and inpainting already beat its
baseline comfortably. The results below report both checkpoints so you can see what the
extra steps and the re-weighting bought.

```bash
# ~2 GPU-hours alone on an H200 (0.11 s/step)
nohup python -m nano_everything.imggen.train train --run full_90k --resume data/imggen/runs/full/ckpt.pt \
    --steps 60000 --warmup 500 --task-mix 0.5,0.3,0.2 --sample-every 5000 --seed 1 \
    --batch 128 --n-layers 8 --d-model 384 --n-heads 6 --d-ff 1024 --lr 3e-4 --cfg 2.0 \
    > data/imggen/runs/full_90k/train.log &
```

The script mixes tasks per batch (40% colorize, 40% inpaint, 20% T2I), drops text and
reference independently with probability 0.1, samples $t$ logit-normally, trains in
bf16 with an EMA of the weights, and writes a sample sheet every 2500 steps. The EMA
uses a warm-up decay $\min(\delta, (1 + \text{step}) / (10 + \text{step}))$: with a fixed
$\delta = 0.9995$ the EMA at step 2500 still holds 29% of the zero-initialised head (which
predicts $v = 0$), and the step-2500 sheet of the first reference run was pure noise for
exactly that reason. Sample sheets and eval use the EMA weights.

> **Problem (training): Train the model and read the metrics (3 points)**
>
> First make the GPU smoke test pass with your skeleton (a 250-step toy colorization run
> that must beat the copy baseline by more than 1 dB):
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py -k gpu_training
> ```
> Then train the reference configuration (or your own skeleton once it passes everything)
> and run `eval`. **Deliverable:** the smoke test passing, the `eval` output, and a
> paragraph on each of: the PSNR of the model against the copy baseline for colorization (it
> loses; explain why, and propose a metric that would not) and for the inpainting hole (it
> wins), the pixel-FD of T2I samples relative to the three anchors, and what changes when
> you vary `--cfg` and `--steps` at eval time.

**Results from the reference runs.** Two checkpoints are reported: `full` (30k steps from
scratch) and `full_90k` (the same weights trained 60k steps further). The released
`final.pt` is the 90k checkpoint. Full tables and sheets are in `modules/04_imggen/samples.md`.

*Run `full`.* 8 layers, $d = 384$, 6 heads, $d_\text{ff} = 1024$, patch 4 (26M parameters; 32
text + 256 reference + 256 target tokens), batch 128, AdamW (0.9, 0.95), lr 3e-4 with 1000
warm-up steps and cosine decay to 3e-5, weight decay 0.01, grad clip 1.0, bf16 autocast,
EMA 0.9995 with warm-up, logit-normal $t$, text and reference each dropped with p = 0.1,
task mix 40/40/20. 30 000 steps = 3.84M image presentations (32 epochs of COCO train) in
78 minutes on one H200 (the first half shared with another job). Loss (velocity MSE on
target tokens) went 0.18 at step 500, 0.067 at 2500, 0.046–0.065 from 7500 on, 0.055 at
the end; it is noisy because $t$ is resampled every batch.

*One loss spike.* Between steps 4000 and 4700 the gradient norm rose from 0.15 to 18.9
and the loss from 0.065 to 0.17; the step-5000 EMA sheet is speckled with noise. The run
recovered on its own by step 5200 (clipping at 1.0 kept the update bounded) and the
step-7500 sheet is clean. This is the standard DiT instability at peak learning rate;
the standard fixes, which you can add as an exercise, are QK-RMSNorm in attention (SD3,
Qwen-Image) or a lower peak LR. `modules/04_imggen/samples/progress_*.png` shows the sheets
at steps 2500, 5000 (the spike), 10 000, 15 000, 20 000 and 30 000.

*Run `full_90k`.* Resumed from the 30k checkpoint (model and EMA; AdamW restarted with
a 500-step warm-up because that checkpoint had no optimizer state), 60 000 more steps with
its own cosine schedule from 3e-4 to 3e-5, task mix 50/30/20, otherwise identical. 119
minutes alone on the H200 (0.11 s/step). No loss spike this time. The training loss ends
at 0.055, the same as the 30k run: with logit-normal $t$ the loss is dominated by the
irreducible part and barely moves while the samples keep improving, so judge diffusion
runs by held-out metrics and sheets, not by the loss.

**Metrics** on the same 1000 held-out COCO val images, EMA weights, Euler sampler. Copy
baselines: colorize = the gray image as RGB; inpaint = the hole filled with the mean
visible colour. Bold = best model number in the column.

| Checkpoint, setting | Colorize PSNR / SSIM | Inpaint PSNR / SSIM (full) | Inpaint hole PSNR | T2I pixel-FD | Same noise, two captions |
|---|---|---|---|---|---|
| copy baseline | 25.18 / 0.919 | 20.61 / 0.793 | 13.36 | — | — |
| 30k, cfg 2.0, 50 steps | 20.31 / 0.852 | 22.33 / 0.834 | 15.10 | 1.72 | 0.237 |
| 30k, cfg 1.0, 50 steps | 21.23 / 0.882 | 21.54 / 0.823 | 14.30 | 1.51 | 0.121 |
| 30k, cfg 2.0, 20 steps | 20.39 / 0.855 | 22.38 / 0.832 | 15.19 | 2.32 | 0.203 |
| 90k, cfg 2.0, 50 steps | 20.54 / 0.849 | 22.85 / **0.846** | 15.62 | 1.11 | **0.283** |
| 90k, cfg 1.0, 50 steps | **21.98** / **0.891** | 22.06 / 0.833 | 14.82 | **0.93** | 0.157 |
| 90k, cfg 2.0, 20 steps | 20.75 / 0.854 | **22.95** / 0.845 | **15.78** | 1.51 | 0.257 |

Pixel-FD anchors (same 1000 images): real-vs-real 0.58, uniform noise 36.1, flat gray 41.3.

- *What the extra 60k steps bought.* Inpainting gained 0.5 dB on the full image and
  0.5 dB inside the hole; text-to-image moved from 1.72 to 1.11 pixel-FD (the floor is 0.58)
  and the caption's effect on a fixed noise rose from 0.24 to 0.28; colorization gained
  0.2–0.8 dB PSNR and 0.01 SSIM at cfg 1.0 while SSIM at cfg 2.0 is a wash (0.849 vs
  0.852). The 90k checkpoint was promoted on that balance. The T2I sheet is where the
  difference is visible: the 90k samples of "a red double decker bus" have windows and
  wheels where the 30k ones had a red mass.
- *Reading the settings (90k checkpoint).* Inpainting beats the copy baseline on every
  metric at every setting, by 1.5–2.3 dB on the full image and 1.5–2.4 dB inside the hole
  (0.9 dB at the weakest 30k setting); guidance helps it, and 20 steps are as good as 50.
  Text-to-image lands at 0.9–1.5 pixel-FD against a 0.58
  floor and 36–41 for the trivial anchors, so colour and layout statistics are close to
  real; guidance pushes samples away from the data statistics (0.93 → 1.11) while nearly
  doubling how much the caption changes the picture (0.16 → 0.28), the usual
  fidelity-diversity trade. Fewer steps cost T2I but not the conditioned tasks.
- *Colorization loses on PSNR, and this is the lesson.* 20.3–22.0 dB against 25.2 dB for
  the gray image, for both checkpoints. We checked where the error is (90k checkpoint, 250
  of the images): luminance is reproduced almost exactly (mean abs error 0.002, so the
  model is not drifting from the reference), and the chroma error is 0.118 at cfg 1 against
  0.105 for predicting zero chroma. Averaging four samples per image (an estimate of the
  MSE-optimal prediction) brings PSNR to 24.2 at cfg 1, still below gray, and 46% of images
  beat gray individually (30% at cfg 2). The samples look right (Figure 4: green broccoli,
  blue sky, skin tones) because the model picks *a* plausible palette, but PSNR wants *the*
  palette. Perceptual or distribution metrics (LPIPS, FID on colorized vs real) are how the
  colorization literature handles this; `pixel_features` is a start if you want to try.

![colorization sheet](samples/colorize.png)

*Figure 4. Colorization sheet of the 90k checkpoint on held-out val images (cfg 2.0, 50
Euler steps): each row is reference | generated | ground truth with the caption below.
Structure is exact; colours are plausible and often right (green broccoli, blue-green court,
sky, skin, red flowers) but not always the photographed ones (the boy's shirt comes out
purple, the teddy bear khaki instead of brown). The full eval output is
`modules/04_imggen/samples/metrics.json`.*

**Notice.** Read the loss, the metrics and the sheets as three different instruments. The
training loss is flat from 7500 steps on because logit-normal $t$ puts most of the batch
where the irreducible error dominates; it cannot tell the 30k and 90k checkpoints apart
while every held-out metric can. PSNR against the copy baseline is the honest number for
inpainting and a misleading one for colorization, because the first task has one right
answer in the hole's surroundings and the second has many. And the pixel-FD only means
something next to its floor (0.58) and its trivial anchors (36 and 41). A researcher who
reports a generative model should be able to say, for each number, which of these three
regimes it is in.

---

## Try it

The trained checkpoint lives at `data/imggen/ckpt/final.pt` (model config, raw and EMA
weights, step; `bash scripts/download_checkpoints.sh imggen` fetches it, or copy your own
run's `ckpt.pt` there). `play` loads it by default, center-crops the input to a square (a
panorama loses its sides; the script says so) and resizes it to 64x64, tokenizes your
caption with the TinyStories BPE (first 32 tokens; it warns if it truncates), samples `--n`
images from different noise, and writes a labelled grid `<out>.png` (input | what the model
sees | samples) plus each sample as `<out>_sampleK.png`. Without `--out` it writes to
`data/imggen/play/<task>.png`. It prints every path. With no GPU visible it runs on CPU:
57 s for the colorize command below with 8 threads on a busy 96-core host. `--help` on the
`play` subcommand lists every knob.

```bash
V=${NANO_DATA:-data}/vlm/raw/val2017      # any JPEG/PNG works; these are COCO val images

# colorize: the model sees the grayscale of your image plus the caption
python -m nano_everything.imggen.train play --task colorize \
    --image $V/000000002473.jpg --caption "A skier jumping high in the air against a blue sky over snow." \
    --out modules/04_imggen/samples/play_skier_colorize.png

# inpaint: --mask is 'center', a rectangle in image fractions x0,y0,x1,y1, or a mask image (white = hole);
# --keep-visible pastes the generated pixels only inside the hole
python -m nano_everything.imggen.train play --task inpaint --mask 0.5,0.0,1.0,0.5 --keep-visible \
    --image $V/000000000285.jpg --caption "A big brown bear sitting in the grass." \
    --out modules/04_imggen/samples/play_bear_inpaint.png

# text-to-image: no image needed (the model sees null_ref)
python -m nano_everything.imggen.train play --task t2i --n 6 \
    --caption "A red double decker bus on a city street." \
    --out modules/04_imggen/samples/play_bus_t2i.png
```

Other knobs: `--cfg` (guidance scale: 1.0 = unguided, 2–3 follows the caption harder,
above about 3 oversaturates), `--steps` and `--method heun` (sampler), `--seed` (same seed
and inputs give the same PNG), `--upscale` (nearest-neighbour factor for the saved PNGs,
default 4), `--ckpt PATH` or `--run NAME` (a run under `data/imggen/runs`) to point at
another checkpoint. Captions use the same tokenizer as training, so COCO-style phrasing
works best.

**What the three commands above produced** (released checkpoint, step 90000, cfg 2.0, 50
Euler steps, seed 0; the inputs are 640x480-class COCO val photos, center-cropped to
64x64). Each grid is `input | what the model sees | samples`, upscaled 4x with nearest
neighbour.

Colorize:

![colorize](samples/play_skier_colorize.png)

All four samples give a blue sky, white snow and dark green conifers, which is the
typical outcome when the caption names the colours; the skier's suit is the free variable
(yellow, white, orange, white across the samples) and sample 3 paints the small figure at
the right orange. The bear photo used for inpainting below is a harder colorize case: with
the caption "a big brown bear sitting in the grass" the 30k checkpoint got the fur brown
in two of four samples and let grass green bleed into the others; the 90k checkpoint gets
it brown in all four with a greenish cast remaining on the fur in one.

Inpaint (hole = top-right quarter, `--keep-visible`):

![inpaint](samples/play_bear_inpaint.png)

The same inpainting as a trajectory: $x_t$ from pure noise to the finished image over
50 Euler steps (a recording of the sampler's intermediate $x_t$, the same trajectory
`make_showcase.py` records for Figure 5; the last frame is bit-identical to what `sample`
returns).

![x_t from noise to the inpainted bear](samples/bear_denoise.gif)

The hole is filled with fur texture and a green background that continue the head's
outline and the grass boundary, and `--keep-visible` hides the seam on three sides, but
the missing right ear is only hinted at (samples 2 and 4) and the fill is blurrier and
flatter than the photographed fur.

Text-to-image (no input image):

![t2i](samples/play_bus_t2i.png)

Every sample is a red, boxy vehicle on a gray street with sky or buildings above, and
samples 3 and 6 have rows of windows and a wheel line, so at a glance they read as "red
bus"; none is photographic, edges melt and there is no double deck. At 64x64 pixels with
a 26M-parameter model and 90k steps, text-to-image gets colour, layout and the rough
object class right and nothing finer, which is why the handout leads with colorization
and inpainting.

Lead with colorize and inpaint when you show this to someone; they work. Text-to-image
is included because it is the same network with the reference dropped, and the pixel-FD
and same-noise/different-caption numbers in §7 show how much it learned from text.

Eight more verified examples on held-out val images, selected by score rather than by
eye: `modules/04_imggen/make_showcase.py` inpaints and colorizes 64 held-out photos with two
noise seeds each, scores every sample against the true pixels and the copy baseline, and
keeps the top six inpaintings (hole PSNR at least 3 dB over the mean fill) and the two
best colorizations among the minority that beat the gray copy. Each tile shows what the
model sees, $x_t$ over the 50 Euler steps, and the held-out photo. Across the 124
non-trivial inpaint samples, 42 passed the 3 dB criterion and 95 beat the baseline at all
(median hole PSNR 14.9 dB against 13.6 for the mean fill); across the 120 colour-photo
colorize samples, 29 beat the gray copy (median PSNR 19.7 dB against 23.1 for gray).
`samples/showcase.md` lists every kept and worst case with its numbers.

![eight verified inpaint and colorize examples](samples/showcase_gallery.gif)

*Figure 5. The scored showcase: six inpaintings whose hole PSNR beats the mean-fill
baseline by 7.2 to 12.4 dB and two colorizations that beat the gray copy by 6.4 and 7.8 dB,
out of 256 samples on 64 held-out COCO val images. Each tile is what the model sees, the
denoising trajectory, and the held-out photo. Regenerate with
`python modules/04_imggen/make_showcase.py`.*

---

## Appendix A: how this maps to the real system

Named systems: Stable Diffusion 3 (Stability AI 2024), FLUX.1 and FLUX.1 Kontext (Black
Forest Labs 2024–2025), Qwen-Image (2025), OmniGen (2024), Bagel (ByteDance 2025), DiT
(Peebles and Xie 2023), Qwen2-VL / Qwen3-VL (position ids). Verdicts: SAME = the mechanism
matches up to scale; SIMPLIFIED = same mechanism, a real-system detail dropped (what the
real one is); OMITTED = the real system has a component with no counterpart here (why).

| Component | This module (`imggen/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Data / space | 64x64 RGB pixels, COCO captions (118k images, 592k captions) | SD3, FLUX, Qwen-Image, OmniGen: 16-channel VAE latents at 8× compression (SD3 paper, improved-autoencoder section; `flux/modules/autoencoder.py`); Bagel: VAE latents for generation plus a ViT for understanding; billions of captioned images | SIMPLIFIED: pixel space; at $1024^2$ the sequence would be 256× longer without the VAE (§2 written part) |
| Text encoder | `text_embed`, a learned table over the TinyStories 10k BPE | SD3 / FLUX: frozen T5-XXL + CLIP token states (`flux/modules/conditioner.py`); OmniGen: Phi-3 init; Qwen-Image: Qwen2.5-VL hidden states | SIMPLIFIED: trained from scratch on 600k captions |
| Noising path / objective | eq. 1, velocity eq. 2, MSE eq. 5 (§1) | SD3 §3 rectified flow; FLUX, Qwen-Image, OmniGen, Bagel all the same | SAME |
| $t$ sampling | logit-normal $(0, 1)$, eq. 7 (§1) | SD3 §3.1 logit-normal, used by FLUX and Qwen-Image | SAME |
| Timestep shift | none | SD3 paper §5.3.2 and FLUX: resolution-dependent shift $t' = s t / (1 + (s - 1) t)$ | OMITTED: no effect at 64x64; one formula in §1 |
| Timestep embedding | sinusoid of $`1000\,t`$ → MLP, eq. 10 | DiT `TimestepEmbedder`; FLUX `timestep_embedding` with the same 1000 scale; SD3 adds pooled CLIP to $c$ | SAME (no pooled text in $c$) |
| Backbone block | adaLN-Zero with RMSNorm and SwiGLU, eq. 12 (§2) | DiT `models.py` `DiTBlock` (LayerNorm without affine, GELU MLP); FLUX single blocks use RMSNorm and QK-norm; SD3 adds QK-RMSNorm | SIMPLIFIED: norm and MLP from the base model; no QK-norm (the §7 loss spike is what it prevents) |
| Position encoding | one shared ladder split into interleaved sections, eq. 11 (§2) | Qwen2-VL `apply_multimodal_rotary_pos_emb` with `mrope_section`; Qwen3-VL interleaved; FLUX `EmbedND` per-axis ladders `axes_dim=(16,56,56)` (`flux/modules/layers.py`); CogVideoX / Wan / HunyuanVideo per-axis | SAME as Qwen3-VL; FLUX layout available as `per_axis=True` |
| Text path | in-context tokens, one weight stream, type embedding (§3) | OmniGen single transformer; FLUX single-stream blocks; SD3 / FLUX MMDiT dual-stream double blocks (`DoubleStreamBlock`), Qwen-Image MMDiT; Bagel Mixture-of-Transformers experts | SAME as OmniGen; dual-stream is the optional §3b |
| Reference-image conditioning | reference patches in the sequence, position ids offset by $G$, eq. 13 (§3) | FLUX.1 Kontext: reference latents concatenated with an offset on a virtual time axis; OmniGen: concatenated image tokens | SAME |
| Classifier-free guidance | eq. 14 with null text and null reference, independent dropout p = 0.1 (§4) | Ho and Salimans; SD3 / FLUX drop text; OmniGen drops text and image conditions separately; FLUX.1-dev distils guidance into the network | SAME (no guidance distillation) |
| Tasks | colorize / inpaint / T2I from the reference content (§5) | Palette (one model, many image-to-image tasks); FLUX Fill / Kontext for inpainting and editing | SAME |
| EMA | 0.9995 with warm-up (§6 / §7) | DiT 0.9999; SD3 and FLUX use EMA weights for sampling | SAME |
| Training recipe | one stage, 64x64, mixed tasks 40/40/20 then 50/30/20, 30k + 60k steps on one GPU (§7) | multi-stage, progressive resolution, billions of images, aspect-ratio buckets | SIMPLIFIED |
| Sampling | Euler or Heun, fixed 20 to 50 steps, eq. 3 / eq. 8 (§1, §4) | FLUX Euler on a shifted schedule; SD3 Euler 28 to 50 steps | SAME up to the shift |
| Evaluation | PSNR / SSIM vs copy baselines, pixel-statistics Fréchet distance with anchors, sample sheets, scored showcase (§6) | FID with Inception features, GenEval, DPG-Bench, human preference | SIMPLIFIED: pixel features, no semantic metric |
| Unified understanding + generation | none | Bagel (MoT), Janus, Qwen-Image (MMDiT + Qwen2.5-VL) | OMITTED: Module 2 (`modules/02_vlm/README.md`) covers the understanding side, Module 14 (`modules/14_arimg/README.md`) the autoregressive image side |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 | SD3 paper §3 (rectified flow; §3.1 logit-normal) and §5.3.2 (resolution-dependent timestep shift); `flux/sampling.py` (`get_schedule`, `denoise`: the Euler loop); Karras et al. 2022 Alg. 1 (Heun) |
| §2 | DiT `models.py` (`DiTBlock`, `FinalLayer`, `TimestepEmbedder`, `modulate`); `flux/modules/layers.py` (`EmbedND`, `SingleStreamBlock`, `Modulation`); `transformers` `modeling_qwen2_vl.py` (`apply_multimodal_rotary_pos_emb`, `mrope_section`) |
| §3 | OmniGen `model.py` and `transformer.py` (one Phi-3 over text and image tokens); `flux/modules/layers.py` `DoubleStreamBlock`; SD3 paper §4 (MM-DiT); FLUX.1 Kontext report §3 (sequence concatenation and position offset) |
| §4 | Ho and Salimans 2021; `flux/sampling.py` (`guidance` embedding in FLUX.1-dev instead of two forwards) |
| §5 | Palette (Saharia et al. 2022) §3 for the conditioning-image recipe |
| §6 | `pytorch-fid` (`calculate_frechet_distance`); Wang et al. 2004 (SSIM) |

## Appendix B: extensions

- **QK-RMSNorm in attention** (SD3, Qwen-Image, FLUX single blocks): normalise `q` and `k`
  per head before the dot product. Two lines in `Attention.forward`; re-run `full` and see
  whether the step-4000 spike disappears.
- **Timestep shift** for higher resolution: implement $t' = s t / (1 + (s - 1) t)$ in
  `sample_timesteps` and in the samplers' schedule, train at 128x128 with the same model,
  and compare against the unshifted schedule.
- **Latent diffusion.** Train a small VAE (reconstruction + perceptual + small KL loss) on
  COCO, patchify its latents instead of pixels; everything in §1–§4 runs unchanged in
  latent space. This is the one change that separates this module from SD3 at the
  architecture level.
- **A frozen text encoder.** Replace `text_embed` with the hidden states of a frozen LM
  (the base TinyStories model, or the VLM of Module 2, `modules/02_vlm/README.md`) and measure the same-noise/two-captions
  number; this is where production models get their caption understanding.
- **Guidance distillation** (FLUX.1-dev): add a guidance-scale embedding to $c$, train a
  student on the teacher's guided velocity at random $s$, and sample with one forward per
  step.
- **Reflow / few-step sampling.** Generate (noise, sample) pairs with the trained model,
  retrain on those straight pairs (rectified-flow reflow), and measure how many Euler steps
  the result needs; the straight path of eq. 1 is what makes this work.
- **Video.** Add frames: the $t$ axis of the position ids becomes genuinely temporal, the
  reference becomes the first frame, and the attention cost grows with the frame count,
  which is Module 5's topic (`modules/05_video/README.md`).

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 flow_matching | 3 | 2 (b, c) | 5 |
| §2 dit_blocks | 4 | 3 (b, c) | 7 |
| §3 in_context | 4 | 1 (b) | 5 |
| §3b mmdit (optional) | 2 | | 2 |
| §4 cfg | 2 | 1 (b) | 3 |
| §5 tasks | 1 | | 1 |
| §6 evaluation | 2 | 1 (b) | 3 |
| §7 training | 3 | | 3 |
| **Total** | **19 (+ 2 optional)** | **8** | **27 (+ 2)** |

Code points are earned by the `-k` groups passing with `IMGGEN_IMPL=skeleton`; written
points by matching Appendix D within rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (flow_matching) part (b): the velocity target and one Euler step</summary>

Differentiate eq. 1 in $t$: $\frac{d}{dt}\big[(1 - t) x_0 + t \varepsilon\big] = -x_0 + \varepsilon$,
which is eq. 2 and contains no $t$, so the velocity is the same vector everywhere on the
path. One Euler step of eq. 3 from $t = 1$ to $t' = 0$ with the exact velocity:

```math
x_0' = x_1 + (0 - 1)\, v = \varepsilon - (\varepsilon - x_0) = x_0 .
```

More generally $x_t - t v = (1 - t) x_0 + t \varepsilon - t \varepsilon + t x_0 = x_0$ for every
$t$, which is the first identity of eq. 4. A trained model does not know which $x_0$ the
noise $x_1$ was paired with: at $t = 1$ the input $x_1 = \varepsilon$ is independent of $x_0$, so
the minimiser of eq. 5 is $v_\theta(x_1, 1) = \mathbb E[\varepsilon - x_0 \mid x_1] = x_1 -
\mathbb E[x_0]$, and the one-step estimate $x_1 - v_\theta(x_1, 1) = \mathbb E[x_0]$ is the mean
image of the dataset: a flat gray-brown blur. Multiple steps are needed because each step
can only move toward the posterior mean *given what is visible so far*; the straight path
makes each of those steps exact for the current estimate, not for the final sample.

</details>

<details><summary>Problem (flow_matching) part (c): the Gaussian oracle</summary>

With $x_0, \varepsilon \sim \mathcal N(0, I)$ independent, $x_t = (1 - t) x_0 + t \varepsilon$ is
Gaussian with $\mathrm{Var}(x_t) = (1 - t)^2 + t^2 =: \sigma_t^2$,
$\mathrm{Cov}(x_0, x_t) = (1 - t)$ and $\mathrm{Cov}(\varepsilon, x_t) = t$ (per
coordinate). Jointly Gaussian conditioning gives

```math
\mathbb E[x_0 \mid x_t] = \frac{1 - t}{\sigma_t^2}\, x_t, \qquad
\mathbb E[\varepsilon \mid x_t] = \frac{t}{\sigma_t^2}\, x_t, \qquad
\mathbb E[v \mid x_t] = \mathbb E[\varepsilon \mid x_t] - \mathbb E[x_0 \mid x_t] = \frac{2t - 1}{(1 - t)^2 + t^2}\, x_t ,
```

which is eq. 6 (as a check, $\mathbb E[x_0 \mid x_t]$ and $\mathbb E[\varepsilon \mid x_t]$ recombine
to $x_t$ under eq. 1). Values of the coefficient: $t = 0.2$: $-0.6 / (0.64 + 0.04) = -0.88$;
$t = 0.5$: $0$; $t = 0.8$: $+0.6 / 0.68 = +0.88$. The field pushes $x_t$ outward (toward
larger $|x|$) for $t > \tfrac12$ when integrated *forward* in $t$, and sampling runs it
backward, so from $t = 1$ to $t = \tfrac12$ the samples contract and from $\tfrac12$ to $0$ they
expand back to unit variance, which is what Figure 2 (right) shows.

</details>

<details><summary>Problem (dit_blocks) part (b): FLOPs per sampling step at SD3-Medium shapes</summary>

$N = 4096 + 333 = 4429$ tokens, $d = 1536$, 24 blocks, 2 FLOPs per MAC. Per block:

| Quantity | Formula | Value |
|---|---|---|
| projection MACs ($q, k, v, o$) | $4 N d^2 = 4 \cdot 4429 \cdot 1536^2$ | $4.2 \times 10^{10}$ |
| attention MACs (scores + values) | $2 N^2 d = 2 \cdot 4429^2 \cdot 1536$ | $6.0 \times 10^{10}$ |
| MLP MACs | $8 N d^2$ | $8.4 \times 10^{10}$ |
| FLOPs per block | $2 \times$ (sum) $= 24 N d^2 + 4 N^2 d$ | $3.7 \times 10^{11}$ |
| FLOPs per forward | $`\times\, 24`$ blocks | $8.9 \times 10^{12}$ |
| FLOPs per guided step | $`\times\, 2`$ (conditional + unconditional) | $1.8 \times 10^{13}$ |
| FLOPs per 28-step sample | $`\times\, 28`$ | $5.0 \times 10^{14}$ |

Attention is $`6.0 / (4.2 + 6.0 + 8.4) = 32\%`$ of the block FLOPs at this sequence length
(the $N^2$ term is comparable to the $N d^2$ terms because $N \approx 2.9 d$). At
$10^{15}$ FLOP/s the 28 guided steps take about 0.5 s of pure compute; a real H100 at
30–40% utilisation on this shape lands around 1.2–1.7 s, which is the order of the
observed SD3-Medium latency before any distillation. (The MMDiT's two weight streams do
not change the count: each token goes through one stream's projections and MLP, and the
joint attention is over all $N$ tokens.)

</details>

<details><summary>Problem (dit_blocks) part (c): pixels instead of latents</summary>

$1024^2 / 4^2 = 65{,}536$ image tokens instead of 4096, a factor of 16 in image tokens
($N = 65{,}869$ with the text, 14.9× the latent-space $N = 4429$). Attention score and value
FLOPs scale with $N^2$: $2 N^2 d = 2 \cdot 65{,}869^2 \cdot 1536 = 1.33 \times 10^{13}$ MACs per
block against $6.0 \times 10^{10}$, a factor of 221 (256 for the image-only term, $16^2$). The
projection and MLP terms grow only 14.9×, to $12 N d^2 = 1.86 \times 10^{12}$ MACs, so
attention becomes $`1.33 / (1.33 + 0.19) = 88\%`$ of the block and the block costs
$3.0 \times 10^{13}$ FLOPs, 82× the latent-space block. A pixel-space SD3-Medium would spend
about 41 PFLOP per 28-step guided sample, which is why every production model pays for a
VAE: at equal patch size the 8× spatial compression is a 64× reduction in tokens and a
4096× reduction in the attention term (here, patch 4 in pixels against patch 2 in latents,
16× and 221×), and the VAE's own cost (one encoder/decoder pass) is paid once per image,
not once per step.

</details>

<details><summary>Problem (in_context) part (b): what the in-context sequence costs</summary>

In-context: self-attention over $N = 544$ tokens, $N^2 = 295{,}936$ query–key products per
head per block. Target-only DiT with cross-attention: $256^2 = 65{,}536$ for self-attention
over the target plus $256 \cdot 288 = 73{,}728$ for the cross-attention to the 288 condition
tokens, $139{,}264$ in total. The ratio is $295{,}936 / 139{,}264 = 2.1$. For that factor the
condition tokens are themselves *processed* by every block: the text can attend to the
reference and to the partially denoised target, the reference patches can attend to each
other and to the caption, and all of it is re-computed at every denoising step with the
current $x_t$. Cross-attention conditions on fixed encoder outputs that never see the
image; in-context conditioning lets the conditioning representation depend on the thing
being generated, which is the property OmniGen, Bagel and FLUX Kontext rely on for
editing.

</details>

<details><summary>Problem (cfg) part (b): which distribution does guidance sample from?</summary>

From eq. 4, $\nabla \log p_t(x_t \mid c) = -\varepsilon_\theta / t$ with
$`\varepsilon_\theta = x_t + (1 - t)\, v_\theta(x_t, t, c)`$ (eq. 4 is stated for $p_t(x_t \mid x_0)$;
averaging it over $x_0 \sim p(x_0 \mid x_t, c)$, which is what the minimiser of eq. 5 does, gives
the marginal score with $\varepsilon$ replaced by $\varepsilon_\theta = \mathbb E[\varepsilon \mid x_t, c]$),
so the score is affine in $v$:
$\nabla \log p_t(x_t \mid c) = -\big(x_t + (1 - t) v_\theta(x_t, t, c)\big) / t$, and the same
with $\varnothing$ for the unconditional score. Because the map $v \mapsto$ score is affine
with the same offset and slope for both branches, applying it to the guided velocity of
eq. 14 gives

```math
\text{score}(\tilde v) = \text{score}(v_\varnothing) + s\,\big(\text{score}(v_c) - \text{score}(v_\varnothing)\big)
= (1 - s)\, \nabla \log p_t(x_t) + s\, \nabla \log p_t(x_t \mid c),
```

which is the gradient of $`\log\big[\, p_t(x_t)^{1 - s}\, p_t(x_t \mid c)^s \,\big]`$. By Bayes'
rule $`p_t(x_t \mid c) = p_t(x_t)\, p(c \mid x_t) / p(c)`$, so the density is proportional to
$`p_t(x_t)\, p(c \mid x_t)^s`$: the unconditional prior re-weighted by the $s$-th power of an
implicit classifier. For $s > 1$ the classifier term is sharpened, mass moves toward
points where the caption is unambiguously recognisable (saturated colours, canonical
layouts) and away from the typical but less "captionable" samples, which is the
fidelity-versus-diversity trade in the §7 table (same-noise/two-captions 0.16 → 0.28 while
pixel-FD worsens 0.93 → 1.11 at $s = 2$).

</details>

<details><summary>Problem (evaluation) part (b): the Fréchet distance of diagonal Gaussians</summary>

With equal means the first term of eq. 16 vanishes. Diagonal matrices commute, so
$(\Sigma_a \Sigma_b)^{1/2} = \mathrm{diag}(\sigma_{a,i} \sigma_{b,i})$ and

```math
d^2 = \mathrm{Tr}\big( \Sigma_a + \Sigma_b - 2 (\Sigma_a \Sigma_b)^{1/2} \big)
= \sum_i \big( \sigma_{a,i}^2 + \sigma_{b,i}^2 - 2\, \sigma_{a,i} \sigma_{b,i} \big)
= \sum_i (\sigma_{a,i} - \sigma_{b,i})^2 .
```

For the test's case, $d = 8$, $\sigma_a = 1$, $\sigma_b = 3$: $8 \cdot (1 - 3)^2 = 32$. A constant
error of 0.2 in $[-1, 1]$ units is 0.1 on the $[0, 1]$ scale, so $\text{MSE} = 0.01$ and
$\text{PSNR} = 10 \log_{10}(1 / 0.01) = 20$ dB (and 0.02 gives 40 dB), which is what
`test_psnr_exact_value` pins.

</details>

## References

1. X. Liu, C. Gong, Q. Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023. https://arxiv.org/abs/2209.03003
2. Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le. *Flow Matching for Generative Modeling.* ICLR 2023. https://arxiv.org/abs/2210.02747
3. P. Esser, S. Kulal, A. Blattmann, R. Entezari, J. Müller, H. Saini, Y. Levi, D. Lorenz, A. Sauer, F. Boesel, D. Podell, T. Dockhorn, Z. English, K. Lacey, A. Goodwin, Y. Marek, R. Rombach. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* (Stable Diffusion 3). ICML 2024. https://arxiv.org/abs/2403.03206
4. W. Peebles, S. Xie. *Scalable Diffusion Models with Transformers.* ICCV 2023. https://arxiv.org/abs/2212.09748
5. J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications; arXiv:2207.12598, 2022. https://arxiv.org/abs/2207.12598
6. Black Forest Labs. *FLUX.1.* Model release and reference code, 2024. https://github.com/black-forest-labs/flux
7. P. Wang, S. Bai, S. Tan, et al. *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution.* arXiv:2409.12191, 2024. https://arxiv.org/abs/2409.12191
8. Qwen Team. *Qwen3-VL.* Model release, 2025 (Interleaved-MRoPE). https://github.com/QwenLM/Qwen3-VL
9. S. Xiao, Y. Wang, J. Zhou, H. Yuan, X. Xing, R. Yan, C. Li, S. Wang, T. Huang, Z. Liu. *OmniGen: Unified Image Generation.* arXiv:2409.11340, 2024. https://arxiv.org/abs/2409.11340
10. C. Deng, D. Zhu, K. Li, et al. *Emerging Properties in Unified Multimodal Pretraining* (BAGEL). arXiv:2505.14683, 2025. https://arxiv.org/abs/2505.14683
11. C. Wu, J. Li, J. Zhou, et al. *Qwen-Image Technical Report.* arXiv:2508.02324, 2025. https://arxiv.org/abs/2508.02324
12. Black Forest Labs (S. Batifol et al.). *FLUX.1 Kontext: Flow Matching for In-Context Image Generation and Editing in Latent Space.* arXiv:2506.15742, 2025. https://arxiv.org/abs/2506.15742
13. C. Saharia, W. Chan, H. Chang, C. A. Lee, J. Ho, T. Salimans, D. J. Fleet, M. Norouzi. *Palette: Image-to-Image Diffusion Models.* SIGGRAPH 2022. https://arxiv.org/abs/2111.05826
14. M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, S. Hochreiter. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.* NeurIPS 2017. https://arxiv.org/abs/1706.08500
15. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE Transactions on Image Processing 13(4), 2004. https://doi.org/10.1109/TIP.2003.819861
16. J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. https://arxiv.org/abs/2006.11239
17. Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole. *Score-Based Generative Modeling through Stochastic Differential Equations.* ICLR 2021. https://arxiv.org/abs/2011.13456
18. R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022. https://arxiv.org/abs/2112.10752
19. T. Karras, M. Aittala, T. Aila, S. Laine. *Elucidating the Design Space of Diffusion-Based Generative Models.* NeurIPS 2022. https://arxiv.org/abs/2206.00364
20. T.-Y. Lin, M. Maire, S. Belongie, L. Bourdev, R. Girshick, J. Hays, P. Perona, D. Ramanan, C. L. Zitnick, P. Dollár. *Microsoft COCO: Common Objects in Context.* ECCV 2014. https://arxiv.org/abs/1405.0312
21. X. Chen, H. Fang, T.-Y. Lin, R. Vedantam, S. Gupta, P. Dollár, C. L. Zitnick. *Microsoft COCO Captions: Data Collection and Evaluation Server.* arXiv:1504.00325, 2015. https://arxiv.org/abs/1504.00325
22. J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864, 2021. https://arxiv.org/abs/2104.09864
23. Z. Yang, J. Teng, W. Zheng, et al. *CogVideoX: Text-to-Video Diffusion Models with an Expert Transformer.* ICLR 2025 (arXiv:2408.06072, 2024). https://arxiv.org/abs/2408.06072
24. Wan Team. *Wan: Open and Advanced Large-Scale Video Generative Models.* arXiv:2503.20314, 2025. https://arxiv.org/abs/2503.20314
