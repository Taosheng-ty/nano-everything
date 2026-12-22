# Module 7: JEPA World Models

*Part of [nano-everything](../../README.md), module 7. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You build I-JEPA, V-JEPA and an action-conditioned latent world model from the base
Transformer's blocks, train them on a tiny deterministic pixel environment (about 25
minutes on one GPU), and verify every claim against exact oracles: BFS gives optimal plans,
the renderer gives true future frames, and the agent's position is recoverable from any
image. Along the way you measure the two pathologies every self-supervised world model has
to survive, representation collapse and the identity trap of sparse-change dynamics, and you
plan in latent space with the cross-entropy method without ever decoding a pixel. Module 8
(`modules/08_decision/README.md`) consumes the checkpoint you produce here.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Why latent prediction](#1-why-latent-prediction-the-pixel-autoencoder-baseline) ·
[§2 I-JEPA](#2-i-jepa) ·
[§3 Collapse diagnostics](#3-collapse-diagnostics) ·
[§4 V-JEPA](#4-v-jepa) ·
[§5 The action-conditioned world model](#5-the-action-conditioned-world-model) ·
[§6 Evaluation against exact oracles](#6-evaluation-against-exact-oracles) ·
[§7 The world-model interface](#7-the-world-model-interface) ·
[§8 Experiments](#8-experiments) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- build a ViT with multi-axis RoPE that encodes an arbitrary *subset* of patches while keeping
  their geometry, which is what lets a context encoder see only the visible blocks (tested
  against the full forward and under a permutation of the visible set);
- implement the I-JEPA objective with its three moving parts, an EMA target encoder under a
  real stop-gradient, per-token target normalisation and a narrow predictor that knows *where*
  but not *what*, and show on paper why the stop-gradient flips the sign of the gradient that
  would otherwise collapse the encoder;
- measure collapse with per-dimension variance and RankMe, and read an effective rank of 14
  out of 128 correctly (it is the data, not a failure);
- train an action-conditioned latent predictor, diagnose the identity trap that plain
  regression losses fall into on sparse-change data, and fix it with a normalised loss whose
  value is exactly 1 for "nothing changes";
- plan in latent space with CEM, test the planner and the world model *separately* against an
  oracle, and account for what a plan costs in FLOPs and bytes at V-JEPA 2-AC's shapes;
- ship a checkpoint under a fixed contract that another module loads without importing your code.

**Budget.** Points are coding + written; hours assume you have done the base module.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Patches | 1 | 0.5 | CPU |
| §2 I-JEPA (a, b, c) | 5 + 2 | 4 | CPU |
| §3 Collapse diagnostics | 2 + 1 | 1.5 | CPU |
| §4 V-JEPA | 1 | 0.5 | CPU |
| §5 World model (+ optional §5b) | 2 (+ 1) | 2 (+ 1) | CPU |
| §6 Evaluation and planning | 3 + 4 | 3 | CPU |
| §7 Interface | 1 | 0.5 | CPU |
| §8 Experiments | 2 | 1 + waiting | 25 GPU-minutes (one H200; 13 more for §5b) |
| **Total** | **17 (+ 1) + 7 = 24 (+ 1)** | ~13 | |

---

## 0. Why a researcher should build this

Generative pretraining predicts *pixels* (or tokens). JEPA (LeCun 2022 [1]; I-JEPA, Assran
et al. 2023 [2]; V-JEPA, Bardes et al. 2024 [3]; V-JEPA 2, 2025 [4]) predicts the
*representation* of missing content from the representation of visible content, and argues
that this is the right objective for perception and planning: a model should not spend
capacity on the exact texture of a wall, only on the fact that there is a wall there. The
three ideas that make it work, and that this module makes you implement and test, are:

| Idea | What it buys | Where it bites in research |
|---|---|---|
| Latent targets with a **stop-gradient** and an **EMA target encoder** | a learnable objective that does not collapse | the BYOL / DINO / data2vec / JEPA family of self-supervised methods [6, 16, 17]; why "just predict embeddings" without a stop-gradient gives constant outputs (§2c written part) |
| **Multi-block masking** with a **narrow predictor** that sees positions, not content | semantic rather than low-level prediction | the single most important hyper-parameter block in I-JEPA; also what makes MAE-style pixel reconstruction [15] different |
| **Action-conditioned latent prediction** (V-JEPA 2-AC [4], DINO-WM [5]) | a world model you can plan in without a decoder | model-based RL and robot planning where pixel rollouts blur [20, 21]; the FLOPs and bytes of a plan (§6 written part) |

![Figure 1](results/fig_jepa_masking.png)

*Figure 1. I-JEPA on this module's 8 × 8 patch grid. The target encoder (an EMA copy of the
context encoder, under a stop-gradient) sees the whole image; the context encoder sees one
sampled block minus the four target blocks (here 29 of 64 patches); the predictor receives the
context latents plus one mask token per target position, rotated by RoPE at the target's cell,
and the smooth-L1 loss compares its output with the layer-normed target latents at the target
positions only. Gradient flows through the context encoder and the predictor and nowhere else.*

The environment is deliberately tiny: a 64 × 64 grid world with one agent block and fixed
walls (`nano_everything/core/blockworld.py`). Deterministic dynamics mean every test has an
exact answer, and you will see the usual self-supervised pathologies (collapse, rank decay,
compounding rollout error) in minutes rather than days, which is the point.

**What you will not build.** Large-scale video pretraining, attentive probes on real
datasets, or the robot-arm planning of V-JEPA 2-AC. The mechanisms are the papers' at small
scale, with the simplifications listed row by row in Appendix A; the one place where the main
path uses a *different* mechanism from the named system, the single-step action predictor of
§5, is called out there and fixed by the optional §5b.

**Recommended path.** §1 → §2 → §3 → §4 → §5 → §6 → §7, then §8. §2 and §6 carry the most
points and the written parts; §4 is short, and §5b is optional but is where the real
predictor layout lives.

---

## 1. Setup

```
nano_everything/core/blockworld.py   ← shared environment (read it; do not modify it)
nano_everything/jepa/skeleton.py     ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/jepa/reference.py    ← full solution; peek only after a section passes
nano_everything/jepa/train.py        ← pretrain / video / dynamics / eval / block_causal stages (§8)
nano_everything/jepa/play.py         ← plan and dream with the trained world model (Try it)
modules/07_jepa/make_skeleton.py     ← regenerates the skeleton from the reference
modules/07_jepa/make_figures.py      ← Figures 1 to 3 of this handout (shapes only, no checkpoints)
modules/07_jepa/make_showcase.py     ← the scored planning gallery (results/showcase.md)
modules/07_jepa/test_jepa.py         ← the grader, one -k group per Problem box
modules/07_jepa/README.md            ← this handout (handout.pdf is the same text typeset)
modules/07_jepa/results.md           ← numbers and figures from the reference run
```

Select the implementation with an environment variable:

```bash
JEPA_IMPL=skeleton  python -m pytest modules/07_jepa/test_jepa.py -q -k patchify   # one section (§1)
JEPA_IMPL=skeleton  python -m pytest modules/07_jepa/test_jepa.py -q               # everything (CPU, under 30 s)
JEPA_IMPL=reference python -m pytest modules/07_jepa/test_jepa.py -q              # sanity check the grader
```

Every Problem box gives the `-k` filter that selects exactly that section's tests and nothing
from other sections (ten filters, 22 tests, no overlap), so you can work through them in order.
All tests run on CPU at toy sizes ($d_\text{model} = 32$, one or two layers).

Train and evaluate (one GPU; pick it with `CUDA_VISIBLE_DEVICES`):

```bash
JEPA_IMPL=skeleton python -m nano_everything.jepa.train all --smoke --out /tmp/jepa_smoke   # 2 min
JEPA_IMPL=skeleton python -m nano_everything.jepa.train all           # ~25 min; writes data/jepa/runs/full and data/jepa/ckpt/world_model.pt
JEPA_IMPL=skeleton python -m nano_everything.jepa.train block_causal  # optional §5b, ~13 min after `all`; data/jepa/runs/block_causal
```

`data/` is the data root, `$NANO_DATA` if you set it (see `nano_everything/core/paths.py`); the
handout writes every path relative to it.

**Workflow.** Read the section, open the functions it names in `jepa/skeleton.py`. Each stub has
a docstring that is the spec (arguments with shapes, return value, pitfalls the tests catch) and
a `# TODO` block listing the steps the reference takes and the grader command. Implement, run
the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's takeaway. Written
parts go in a notebook or text file of your own; the answers are in Appendix D, so check
yourself only after writing.

**Building blocks you reuse.** `Linear`, `RMSNorm`, `SwiGLU`, `RotaryPositionalEmbedding` and
`scaled_dot_product_attention` from `nano_everything/core/modules.py`. A ViT needs
*bidirectional* attention, so the skeleton provides `BiAttention` / `BiBlock` and asks you to
implement their forward passes.

**Notation.** $`x \in \{0, \dots, 255\}^{3 \times 64 \times 64}`$ a frame; $p_i \in \mathbb{R}^{192}$
the $i$-th of $N = 64$ patch vectors; $D = d_\text{model} = 128$ the latent width (32 in the tests);
$C$ the index set of visible (context) patches, $T_m$ the $m$-th of $M = 4$ target blocks;
$f_\theta$ the context encoder, $f_{\bar\theta}$ the EMA target encoder, $g_\phi$ the predictor,
$d_\psi$ the action-conditioned dynamics predictor; $z_t \in \mathbb{R}^{N \times D}$ the latents of
frame $t$ and $\hat z_t$ a prediction of them; $`a_t \in \{0, \dots, 4\}`$ an action
(stay, up, down, left, right), $A = 5$; $H$ the planning horizon, $P$ the CEM population, $E$ the
elite size; $K$ the number of frames in a block-causal window; $\mathrm{sg}[\cdot]$ the
stop-gradient; $\mathrm{LN}$ a per-token LayerNorm with no affine parameters.

**Shapes used throughout.** The reference run trains an encoder with $D = 128$, 4 layers and 4
heads (779,392 parameters), a predictor with $d_\text{pred} = 64$ and 2 layers (147,840), an
action-conditioned predictor with 3 layers at $D = 128$ (787,968) and the §5b block-causal
predictor at $d_\text{pred} = 144$ with 3 layers (1,034,048). Latents are $(B, 64, 128)$: one
token per grid cell.

---

## §1 Why latent prediction: the pixel-autoencoder baseline

**Background.** An autoencoder trained with pixel MSE must encode everything needed to redraw
the image, including what is irrelevant for acting. JEPA's claim is that predicting in
representation space lets the encoder discard unpredictable or irrelevant detail. On
BlockWorld the two will look similar on the easy probe, and that is itself a lesson: the
difference shows up in *dynamics*, not in static decoding. The baseline needs the same
tokenisation as the ViT [19], an 8-pixel patch per grid cell:

```math
p_i = \frac{\mathrm{vec}\big(x[:,\; 8r : 8r + 8,\; 8c : 8c + 8]\big)}{127.5} - 1 \;\in\; \mathbb{R}^{3 \cdot 8 \cdot 8},
\qquad i = 8r + c, \quad r, c \in \{0, \dots, 7\},
\qquad (1)
```

so patch $i$ sits at grid position $`(r, c) = (\lfloor i / 8 \rfloor,\; i \bmod 8)`$ and the
flattened feature order inside a patch is (channel, row, column).

**Spec.** `patchify(frames)` maps `(B, 3, 64, 64)` uint8 (or float) images to `(B, 64, 192)` patch
vectors in $[-1, 1]$ in row-major grid order; `unpatchify` inverts it; `grid_positions()` gives
`(row, col)` per patch index as a `(64, 2)` long tensor. `PixelAutoencoder` (provided) is a
`ViTEncoder` plus a linear decoder with MSE loss.

> **Problem (patches): Patches and grid order (1 point)**
>
> (a) Implement `patchify` and `unpatchify` (1 point). **Deliverable:** code in
> `nano_everything/jepa/skeleton.py` passing
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k patchify
> ```
> `test_patchify_roundtrip_and_order` is exact: the round trip must reproduce `x / 127.5 - 1`
> bit-for-bit, a white square painted at row 1, column 3 must land in patch 11, and
> `grid_positions()[11]` must be `(1, 3)`.

**Notice.** Patch size equals the grid cell size, so a patch is a single symbol: background,
wall, agent or goal. That makes BlockWorld a *discrete* world rendered as pixels, and it is why
the latent rank in §3 is legitimately small. It is also why the pixel-space dynamics model of
§6 does well here: predicting a three-colour sprite world in pixel space is easy, and nothing in
this environment needs a latent to filter out. The case for latent prediction is made by the
papers' natural-video settings; the point of this module is to build the machinery and the
diagnostics that let you tell the two situations apart.

---

## §2 I-JEPA

**Background.** I-JEPA [2] has three networks. A **context encoder** $f_\theta$ sees a large block
of visible patches. A **target encoder** $f_{\bar\theta}$, an exponential moving average of the
context encoder, sees the *whole* image and produces targets that receive no gradient. A
**predictor** $g_\phi$, narrower than the encoder, receives the context latents plus one learned
*mask token per target position*, with the target's position encoding, and must output the
target encoder's latent there. Several target blocks (default 4) are sampled per image; they
are removed from the context so nothing can be copied (Figure 1).

The section is graded in three parts, in the order you need them: the encoder and its
positions, the masks, then the predictor and the loss.

### §2a Positions and the bidirectional encoder

**Background.** The base model's RoPE [18] rotates pairs of dimensions of a query or key by an
angle proportional to a *scalar* position. An image token has two coordinates and a video
token three, so the head dimension is split into one chunk per axis and each chunk is rotated
by its own coordinate with the base model's 1D rotation $R(\cdot)$:

```math
\begin{aligned}
\mathrm{RoPE}_A(q, p) &= \big[\, R(p_1)\, q^{(1)} \,;\, \dots \,;\, R(p_A)\, q^{(A)} \,\big], \\
\big\langle \mathrm{RoPE}_A(q, p),\, \mathrm{RoPE}_A(k, p') \big\rangle
&= \sum_{a = 1}^{A} \big\langle q^{(a)},\, R(p'_a - p_a)\, k^{(a)} \big\rangle ,
\end{aligned}
\qquad (2)
```

where $q^{(a)}$ is the $a$-th chunk of $d_h / A$ dimensions. The right-hand identity (rotations
compose, $`R(p)^{\!\top} R(p') = R(p' - p)`$) is what makes attention scores depend only on per-axis
*relative* offsets, and it is what lets the context encoder run on a compacted subset of tokens
without losing their geometry: position lives in the rotation, not in the token's index. I-JEPA
and V-JEPA use fixed sin-cos absolute embeddings; V-JEPA 2 switched to 3D RoPE [4], which is the
form used here.

**Spec.**

- `MultiAxisRoPE(d_head, max_lens).forward(x, positions)`: `x` is `(..., S, d_head)`, `positions`
  is `(S, A)` long; split `d_head` into `A = len(max_lens)` chunks and apply the base model's 1D
  RoPE per chunk with that axis's coordinate. Images use `(row, col)`; video adds `t`. With one
  axis it must equal the base class exactly, and dot products must depend only on per-axis
  relative offsets.
- `BiAttention.forward(x, positions, mask=None)`, `BiBlock.forward(x, positions, mask=None)`:
  the standard pre-norm block, RoPE on q and k, **no causal mask**; the optional `(S, S)` bool
  `mask` (True = may attend) is for §5b and is passed straight to `scaled_dot_product_attention`.
- `ViTEncoder.forward(patches, idx=None)`: `patches` is `(B, N, 192)`; when `idx` (a 1D long
  tensor shared by the batch) is given, embed and attend over only those patches, with RoPE
  positions `self.positions[idx]`, and return `(B, len(idx), d_model)` after the final RMSNorm.
  Geometry is preserved; the content of hidden patches is not present at all.

> **Problem (positions): Multi-axis RoPE and the bidirectional encoder (2 points)**
>
> (a) Implement `MultiAxisRoPE.forward`, `BiAttention.forward`, `BiBlock.forward` and
> `ViTEncoder.forward` (2 points). **Deliverable:** code in `nano_everything/jepa/skeleton.py` passing
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k "rope or encoder"
> ```
> `test_multi_axis_rope_reduces_to_1d_and_is_relative` is exact for one axis against the base
> model's `RotaryPositionalEmbedding` and checks eq. 2's shift invariance for two axes;
> `test_vit_encoder_subset_matches_full_when_all_indices` requires `enc(p, arange(64))` to equal
> `enc(p)` exactly and a permuted index set to give permuted outputs to 1e-5.

**Notice.** *Context is a set, not a sequence.* The permutation check is the one that separates a
ViT that can be used as an I-JEPA context encoder from one that cannot: RoPE on absolute grid
coordinates makes the output of each visible token independent of where it sits in the
compacted sequence. A learned 1D positional embedding over the *compacted* visible tokens, the
obvious shortcut, breaks it silently, because the same patch would be embedded differently
depending on which other patches happened to be visible.

### §2b Multi-block masks

**Background.** I-JEPA's masking is the hyper-parameter block that matters most in the paper's
ablations: a few *large, semantic* target blocks and one large context block, rather than the
many small random patches of MAE [15]. A block is a rectangle with a sampled area and aspect
ratio, placed uniformly at random:

```math
h = \mathrm{round}\sqrt{s / a}, \qquad w = \mathrm{round}\sqrt{s\, a}, \qquad
s \sim U(\sigma_{\min}, \sigma_{\max}) \cdot 64, \quad a \sim U(0.75, 1.5);
\qquad C = B_{\text{ctx}} \setminus \bigcup_{m = 1}^{4} T_m ,
\qquad (3)
```

with $h, w$ clamped to $[1, 8]$. Four targets are drawn first, then one context block
$B_{\text{ctx}}$ with $\sigma \in [0.85, 1.0]$ and aspect 1, and the union of the targets is
removed from it; the context is resampled if fewer than `min_context` patches remain.

**Spec.** `sample_masks(rng, spec=MaskSpec())` returns `(ctx, [t_1, ..., t_4])` as sorted long
tensors, one pair per batch; all randomness goes through the `numpy` generator `rng`, and the
context draw is retried up to 100 times until at least `min_context = 8` patches survive the
removal. The procedure, the four targets, the aspect range 0.75 to 1.5 and
the context scale are I-JEPA's (`src/masks/multiblock.py`; one difference of convention: I-JEPA
applies the aspect ratio as height / width, eq. 3 as width / height, so its blocks lean tall and
these lean wide); the target scale is not: I-JEPA draws
each target at 0.15 to 0.2 of the image, which on an 8 × 8 grid would be 10 to 13 patches per block,
and four of them would cover most of the frame, so `MaskSpec` uses 0.06 to 0.15 (blocks of 2 × 2 to about 3 × 4
patches). Same mechanism, smaller blocks for a smaller grid. `_sample_block` (provided) draws
one rectangle.

> **Problem (masks): Multi-block masks (1 point)**
>
> (a) Implement `sample_masks` (1 point). **Deliverable:** code passing
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k block_mask
> ```
> `test_block_masks_are_disjoint_and_sized` draws 50 mask pairs and checks four non-empty
> targets, disjointness from the context, at least 8 context patches, sorted indices, and that
> *some* draws leave patches in neither set: the context is a sampled block minus the targets,
> not "every patch that is not a target".

**Notice.** The target scale is the one place in §2 where this module deliberately departs from
the paper's numbers, and the reason is a general one: masking ratios do not transfer across
resolutions. I-JEPA's 0.15 to 0.2 was tuned on a 14 × 14 grid of 196 patches (the ViT-B/16 at 224 px of the
paper's masking ablation), where a target is 30 to 40 patches; the same fraction on 64 patches leaves too little context for four blocks.
When you move a self-supervised recipe to a new patch grid, re-derive the *number of patches*
per block, not the fraction.

### §2c Predictor, EMA target encoder, loss

**Background.** With the targets normalised per token and the stop-gradient on them, the I-JEPA
objective for one image is

```math
\mathcal{L}_{\text{JEPA}}
= \frac{1}{M} \sum_{m = 1}^{M} \;\mathop{\mathrm{mean}}\limits_{b,\; i \in T_m,\; d}\;
\ell_{\text{sL1}}\!\Big( g_\phi\big(f_\theta(x_C),\, C,\, T_m\big)_{i d},\;\;
\mathrm{LN}\big( \mathrm{sg}[\, f_{\bar\theta}(x) \,] \big)_{i d} \Big),
\qquad (4)
```

where $\ell_{\text{sL1}}$ is the smooth-L1 (Huber) loss and the mean runs over the batch, the
target tokens of the block and the feature dimension. The target encoder's parameters follow
the online ones with a momentum that rises linearly to 1 over training:

```math
\bar\theta \;\leftarrow\; m_t\, \bar\theta + (1 - m_t)\, \theta ,
\qquad
m_t = 0.996 + (1 - 0.996)\, \frac{t}{T - 1} ,
\qquad (5)
```

so the target moves fastest at the start and is frozen at the last step. BYOL introduced the
EMA target [6]; SimSiam showed the stop-gradient plus a predictor is enough on its own [7];
I-JEPA keeps both, as do V-JEPA and V-JEPA 2.

**Spec.**

- `Predictor.forward(ctx_latents, ctx_idx, tgt_idx)`: project to `d_pred` with `inp`, append one
  `mask_token` per target position, run the blocks over `[context ; targets]` with RoPE at each
  token's grid position, keep the *target* slice (the last `len(tgt_idx)` tokens), apply `ln` and
  project back with `out`. Input `(B, Nc, d_model)`, output `(B, Nt, d_model)`.
- `ema_momentum(step, total, start=0.996, end=1.0)`: eq. 5, linear from `start` to `end`,
  reaching `end` exactly at step `total - 1` (and `start` when `total <= 1`); the §3 test calls it
  with `0.99, 1.0`. `ema_update(target, online, m)`: in-place $\bar\theta \leftarrow m \bar\theta + (1 - m) \theta$
  over `zip(target.parameters(), online.parameters())`, under `no_grad`.
- `IJEPA.loss(patches, ctx_idx, tgt_list, use_stopgrad=True)`: eq. 4. Targets from the target
  encoder under `torch.no_grad()`, per-token LayerNorm without affine (as in I-JEPA's
  `train.py`), smooth-L1 on the target positions averaged over blocks. The I-JEPA paper writes
  the regression loss as L2, but the released `src/train.py` trains with `F.smooth_l1_loss`, which
  is what this module uses; V-JEPA switched to L1, and either loss works on BlockWorld. `IJEPA.ema_step(m)`
  calls `ema_update`. `use_stopgrad=False` is the §3 ablation (targets from the online encoder
  *with* gradients).

> **Problem (predictor-loss): Predictor, EMA target encoder and the loss (2 + 2 points)**
>
> (a) Implement `Predictor.forward`, `ema_momentum`, `ema_update`, `IJEPA.loss` and
> `IJEPA.ema_step` (2 points). **Deliverable:** code passing
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k "predictor or ema or ijepa_loss"
> ```
> `test_predictor_with_no_layers_returns_mask_token_at_target_slice` is exact: with
> `num_layers=0` the output must be `out(ln(mask_token))` at every target, unchanged when the
> context changes and changed when the mask token changes.
> `test_ijepa_loss_normalizes_targets_and_stops_their_gradient` scales the target encoder's
> final-norm gain by 3 and requires the loss unchanged to 1e-3, then makes the target
> parameters trainable and requires `backward()` to leave them without gradients.
>
> (b) *Written: why the stop-gradient prevents collapse* (2 points). Take a one-dimensional
> toy of eq. 4: an input $x$ with $\mathbb{E}[x^2] = \sigma^2$, an encoder $f_w(x) = w x$, a predictor
> $g_p(h) = p h$, no normalisation, and a perfectly predictable target (context and target are
> the same $x$), so the loss is $`L = \tfrac{1}{2}\, \mathbb{E}\big[(p\, w\, x - w\, x)^2\big]`$. (i) With one *shared* encoder and no stop-gradient, compute $\partial L / \partial w$ and
> $\partial L / \partial p$; show that the gradient on $w$ has the sign of $w$ for every $p \neq 1$,
> so gradient descent shrinks $|w|$, and that under gradient flow
> $\tfrac{d}{dt} \ln |w| = -(p - 1)^2 \sigma^2$ while $\tfrac{d}{dt} \ln |p - 1| = -w^2 \sigma^2$.
> Which of the two zero-loss solutions, $w = 0$ or $p = 1$, does a small initial $w$ (the usual
> init scale, $w_0 \approx 0.02$) reach first, and why does shrinking $w$ make it worse? (ii) Now wrap the target in a stop-gradient, $`L = \tfrac{1}{2}\, \mathbb{E}\big[(p\, w\, x - \mathrm{sg}[w]\, x)^2\big]`$,
> and recompute $\partial L / \partial w$. Show that for $0 < p < 1$ its sign is *opposite* to that of
> $w$, so the online encoder is pushed to grow toward the fixed target, and that the only
> fixed point with $w \neq 0$ is $p = 1$. (iii) In one sentence, say what the EMA target of eq. 5
> adds on top of the stop-gradient and what `test_without_stopgrad_the_latents_collapse` (§3)
> measures. **Deliverable:** a derivation of at most ten lines plus the sentence.

**Notice.** Three design choices carry the method, and each has a test that a plausible wrong
implementation fails.

1. *The predictor knows where, not what.* The only information about a target is its position
   encoding on the mask token. `test_predictor_output_depends_on_target_position` checks that
   moving the target changes the prediction, and the zero-layer test pins the contract that the
   *target* slice, not the context slice, is returned (an easy off-by-one in the concatenation).
   Give the predictor the target's content and the task is trivial; give it no position and it
   cannot be solved.
2. *Targets are normalized, and the stop-gradient is real.* The per-token LayerNorm on targets
   removes the trivial solution of shrinking all latents toward zero, which smooth-L1 would
   otherwise reward. The second half of the stop-gradient test matters because the constructor
   already freezes the target encoder: an implementation that forgot `no_grad` would pass a
   naive "target params have no grad" check and silently build a graph through the target
   encoder every step, doubling memory and, with `use_stopgrad=False`, collapsing.
3. *The momentum schedule ends at exactly 1.* Eq. 5 divides by $T - 1$; dividing by $T$ leaves the
   target still moving at the last step. The written part (b) is the reason the schedule exists at
   all: the stop-gradient changes the *sign* of the force on the encoder, and the EMA makes the
   target slow enough for the predictor to track it [10].

---

## §3 Collapse diagnostics

**Background.** Any objective that asks one network to predict another's output has a trivial
minimizer: both output a constant. BYOL and JEPA avoid it with a stop-gradient on the target
*and* an EMA target encoder; SimSiam showed that the stop-gradient plus a predictor is enough on
its own, with no momentum encoder at all [7]; the linear analysis of Tian et al. [10] (the §2c
written part is its one-dimensional case) is the closest thing to an explanation. You will not
settle that here, but you will *measure* it. Two diagnostics are standard: the per-dimension
variance of the embeddings (VICReg's variance term [8]), and RankMe [9], the exponential of the
entropy of the normalised singular values of the $(n, D)$ embedding matrix $Z$,

```math
\mathrm{RankMe}(Z) = \exp\Big( -\sum_{k} p_k \log p_k \Big),
\qquad
p_k = \frac{\sigma_k(Z)}{\sum_j \sigma_j(Z) + \epsilon} + \epsilon ,
\qquad \epsilon = 10^{-7},
\qquad (6)
```

which reads as an effective rank between 1 and $\min(n, D)$ (the $\epsilon$ inside the log keeps
$0 \log 0$ from being formed; the one in the denominator guards an all-zero matrix).

**Spec.** `per_dim_variance(z)`: `(..., D)` to `(D,)` biased variances over all other axes.
`effective_rank(z)`: eq. 6 on the flattened `(n, D)` matrix, **no centering** (a representation
collapsed to one point must read as rank 1; centering would turn it into numerical noise that
looks full-rank).

> **Problem (collapse): Collapse diagnostics (2 + 1 points)**
>
> (a) Implement `per_dim_variance` and `effective_rank` (2 points). **Deliverable:** code passing
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k collapse
> ```
> `test_without_stopgrad_the_latents_collapse` trains two tiny I-JEPAs for 120 steps on CPU,
> one with stop-gradient and EMA (momentum 0.99 → 1.0) and one with targets taken from the
> online encoder *with* gradients, and requires the latter's mean per-dimension variance to fall
> below a fifth of the former's and its effective rank to be lower. It also pins the ends of the
> scale: `ones(50, 8)` reads 1.0 ± 0.05 and `randn(500, 8)` above 7.5.
>
> (b) *Written: how much of the initialisation survives the EMA* (1 point). The target encoder
> starts as a copy of the context encoder's random initialisation and follows eq. 5. (i) With a
> constant $m = 0.996$, after how many steps does the initialisation carry weight $\tfrac{1}{2}$
> in the target (its half-life)? (ii) For the reference run, $T = 6000$ steps with the linear
> schedule, compute $\sum_{t = 0}^{T - 1} (1 - m_t)$ and use $\prod_t m_t \approx \exp\big(-\sum_t (1 - m_t)\big)$
> to give the weight of the initialisation at the end, and at step 700 (where Figure 4's rank curve
> dips). (iii) For the test's schedule, $0.99 \to 1.0$ over 120 steps, give the same weight at the
> end and say in one sentence what the target encoder of the 120-step test therefore mostly is.
> Round to two significant figures. **Deliverable:** the three numbers with the arithmetic and
> the sentence.

**Notice.** Look at Figure 4 (right) in §8. The effective rank of a healthy run on BlockWorld sits
in the low double digits, far below $d_\text{model}$. That is not collapse. A patch takes one of four
values and position lives in the token index, so the *intrinsic* dimensionality is tiny. RankMe
measures how much of the embedding space is used, not how much information is present; read it
against what the data could support, and prefer a probe (§6) for the information question.
Reading rank in isolation is a common way to misdiagnose a representation. The written part
adds a second reading of the same curve: the rank dips at the moment the EMA target stops
being the (random, non-collapsed) initialisation and becomes the online encoder's own recent
history, which is exactly when a model without a stop-gradient would have had nothing to hold
it up.

---

## §4 V-JEPA

**Background.** V-JEPA [3] is I-JEPA over spatio-temporal **tubelets** (2 frames × 8 × 8 pixels
here, 2 × 16 × 16 in the paper) with a **tube mask**: the spatial mask is sampled once and
extended through time, so the predictor cannot recover a masked patch by looking at the
adjacent frame. Positions become $(t, \text{row}, \text{col})$ and RoPE gains a third axis.
With $N_t$ tubelet time steps and 64 cells per step, the tube of a spatial index set is

```math
C^{\text{tube}} = \bigcup_{t = 0}^{N_t - 1} \{\, i + 64\, t : i \in C \,\},
\qquad
T_m^{\text{tube}} = \bigcup_{t = 0}^{N_t - 1} \{\, i + 64\, t : i \in T_m \,\} .
\qquad (7)
```

**Spec.** `tubelets(clips, t_patch)`: `(B, T, 3, 64, 64)` to `(B, (T / t_patch) · 64, t_patch · 192)` in
(time, row, col) token order, the features inside a tubelet flattened as (frame, channel, row,
column), so a tubelet is the `t_patch` consecutive patch vectors of eq. 1 concatenated;
`video_positions(num_t)` (provided) gives the matching `(t, row, col)`
table; `sample_tube_masks(rng, num_t)`: call `sample_masks` once and offset every index by
`t · 64` for each time step (eq. 7), so the *same* spatial cells are hidden in every frame. `VJEPA`
(provided) wires them into the I-JEPA class with a 3-axis RoPE; its default width is 144 with 6
heads so that the head dimension 24 splits into three even chunks.

> **Problem (vjepa): Tubelets and tube masks (1 point)**
>
> (a) Implement `tubelets` and `sample_tube_masks` (1 point). **Deliverable:** code passing
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k vjepa
> ```
> `test_vjepa_tube_masks_extend_the_spatial_mask_through_time` checks that the visible and the
> target cells are identical across the two time steps (sampling a fresh mask per frame fails
> it); `test_vjepa_tubelets_and_forward` checks the shape `(16, 128, 384)` for 4-frame clips, that
> token 64 sits at `(1, 0, 0)`, and that the provided `VJEPA` trains a finite loss on your tubelets.

**Notice.** Why insist on tubes? With per-frame masks a hidden patch at time $t$ is usually
visible at $t \pm 1$, and on this environment the two frames are identical in 62 of 64 cells, so
the predictor could solve the task by copying the neighbouring frame's latent without learning
anything about motion. V-JEPA motivates its masks by exactly this leakage (the spatial and
temporal redundancy of video makes a mask that does not span the clip an easy task) and its
masking ablation shows the alternatives it tried, random tubes and causal multi-block masks,
both hurting downstream accuracy, which is why their masks are spatial blocks extended over the
full clip. This module does not ablate it (the video
stage is a diagnostic, not the encoder the world model uses), so take the claim from the paper
and the construction from the test, not from a number here.

---

## §5 The action-conditioned world model

**Background.** V-JEPA 2-AC (V-JEPA 2 paper, §3 [4]) and DINO-WM [5] freeze a pretrained encoder
and train a predictor of *latent* dynamics, then plan in latent space without ever decoding to
pixels. What the real predictors look like:

- **V-JEPA 2-AC** runs a transformer over a *sequence* of frames. Each frame contributes its
  patch latents plus one **action token** and one **proprioception token** (end-effector state),
  embedded by linear layers; attention is **block-causal**: a frame's tokens attend to every
  token of that frame and of earlier frames, never to later ones. The predictor outputs the next
  frame's latents at every position and is trained on frozen V-JEPA 2 features with an L1
  **teacher-forcing loss** (true history) plus an L1 **rollout loss** in which its own predictions
  are fed back for two steps. That rollout loss is what makes the predictor usable over a
  planning horizon.
- **DINO-WM** runs a frame-causal ViT over a short history of frozen DINOv2 patch features; the
  action (and proprio) embedding is **concatenated to every patch feature** rather than given its
  own token, and the loss is MSE on the next frame's features.

**What this section builds is the simplest version of that: a single-step predictor.** It sees
one frame and one action and predicts the next frame, with a residual from the input because
most of the frame does not change:

```math
\hat z_{t+1} = \mathrm{RMSNorm}\Big( z_t + \mathrm{Blocks}\big( [\, e(a_t) \,;\, z_t \,] \big)_{1:} \Big),
\qquad
\hat z_{t+k} = d_\psi\big( \hat z_{t+k-1},\, a_{t+k-1} \big) \;\; (k \ge 2),
\qquad (8)
```

where $e(a_t) \in \mathbb{R}^{D}$ is a learned action embedding prepended as a token and dropped
after the blocks, and the second equation is the free-running rollout: step $t+k$ conditions on
the prediction at $t+k-1$, never on $z_t$ again. There is no history and no sequence, so there is
nothing to make block-causal. It is the right first model (it exposes the identity trap below
with the least machinery, and it is what Module 8 plans with), but do not read it as the papers'
layout. The faithful layout is the optional §5b, which also reports how the two compare.

The training objective is where this module departs from both papers, for a reason the data
forces. Only about 2 % of tokens change between consecutive BlockWorld frames, so a plain
regression loss on all 64 tokens is minimised almost perfectly by the identity map and the
gradient on what actually moves is buried. The fix divides the error by the size of the true
change in the batch:

```math
\mathcal{L}_{\text{nd}}\big( \hat z_{t+1}, z_{t+1}, z_t \big)
= \frac{ \mathbb{E}_{b, i} \,\big\| \hat z_{t+1} - z_{t+1} \big\|_2^2 }
       { \max\big( \mathbb{E}_{b, i}\, \| z_{t+1} - z_t \|_2^2,\; 10^{-6} \big) } ,
\qquad (9)
```

with the squared norm over the feature axis and the expectation over batch and tokens.
Predicting "nothing changes" therefore scores exactly 1, a perfect prediction 0, and the value
is invariant to the latent scale.

**Spec.** `ActionPredictor.forward(z, actions)`: eq. 8 for one step; prepend the
action-embedding token to the 64 patch latents, run bidirectional blocks with 2D RoPE (the
action token gets the unused position `(8, 8)`), drop the action token, add the residual from
`z`, RMSNorm. `rollout(z0, actions)` with `actions` of shape `(B, H)` returns `(B, H, 64, D)` and
feeds predictions back. `PixelDynamics` (provided) is the same network predicting patch pixels,
for comparison. `normalized_delta_loss(pred, target, prev)` is eq. 9 (`jepa/train.py` imports it
from your implementation). **This loss is repo-specific**: V-JEPA 2-AC trains with plain L1 and
DINO-WM with plain MSE, and neither normalises by the size of the change. `jepa/train.py` applies
it over `--unroll` free-running steps (default 1).

> **Problem (dynamics): The single-step action-conditioned predictor (2 points)**
>
> (a) Implement `ActionPredictor.forward`, `ActionPredictor.rollout` and `normalized_delta_loss`
> (2 points). **Deliverable:** code passing
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k "dynamics or normalized_delta"
> ```
> `test_dynamics_rollout_feeds_predictions_back` checks `rollout[:, 1] == dyn(rollout[:, 0], a[:, 1])`
> to float tolerance (a rollout that conditions every step on `z0` fails);
> `test_normalized_delta_loss_is_O1_on_identity` checks that the identity scores exactly 1
> (plain MSE scores 0.003 on the same tensors), a perfect prediction 0, a half-way prediction
> 0.25, and that scaling all three tensors by 100 changes nothing.

**Notice.** This section contains the one real failure of the reference run, kept on purpose.
With plain smooth-L1 on all tokens the predictor trained to a loss of 4e-4 and looked converged,
yet its one-step position accuracy was 0.43, which is the fraction of transitions where the agent
does not move (STAY, or walking into a wall; the loss-variant study in §8 re-measured the same
failure at 0.42). Dividing the loss by the mean squared change in the
batch makes the objective O(1) exactly on the moving tokens: one-step accuracy went to 0.99 with
no other change, and to 1.00 at 6k steps (§8). The papers never needed this because natural video
moves: a robot arm changes a large fraction of the patches between frames, so plain L1 or MSE
already puts its gradient on the motion. The trap is a property of the *data*, and the normaliser
is a fix for this data, not a JEPA ingredient. The obvious next trick, unrolling the predictor on
its own outputs for `--unroll` steps during training, did *not* help here: at 3k steps with 2 or 3
unroll steps the model stayed in the identity trap (loss near 0.8, accuracy 0.42), and at 6k steps
with 3 unroll steps it escaped but decoded worse at every horizon than the one-step model (0.60
vs 0.97 at 8 steps). The normalised error on later steps is dominated by the model's own early
mistakes, so unrolling is a fine-tuning move, not a from-scratch recipe. In large world models the
same pathology hides behind good-looking loss curves; the test that catches it is always a
*decoded* quantity, never the loss.

### §5b (optional) The block-causal predictor with a rollout loss

**Background.** This is V-JEPA 2-AC's predictor layout at BlockWorld scale, minus the
proprioception token (the environment has no proprioceptive state). Instead of one frame and
one action, the predictor reads $K$ consecutive latent frames $z_0, \dots, z_{K-1}$ with their
actions $a_0, \dots, a_{K-1}$ as one token sequence, $`[\, a_0 \,;\, z_0 \text{ patches} \,;\, a_1 \,;\, z_1 \text{ patches} \,;\, \dots \,]`$,
and outputs a prediction of $z_{t+1}$ at every frame $t$. Two things make it a sequence model
rather than $K$ copies of §5: the **block-causal mask**, with frames as contiguous blocks of
$N + 1$ tokens,

```math
M_{ij} = \Big[\, \big\lfloor j / (N + 1) \big\rfloor \;\le\; \big\lfloor i / (N + 1) \big\rfloor \,\Big],
\qquad i, j \in \{0, \dots, K (N + 1) - 1\},
\qquad (10)
```

so frame $t$ attends to frames $\le t$ with full attention inside a frame (a patch sees its whole
frame and the frame's action token), and the **rollout loss**, which feeds the model's own
predictions back as the history for the next step and trains through the unroll. Teacher
forcing alone teaches one-step prediction from a true history; the rollout term teaches the
model to live with its own mistakes, which is what a planner asks of it.

![Figure 2](results/fig_block_causal_mask.png)

*Figure 2. The block-causal mask of eq. 10 for three frames, drawn with one action token and
four patches per frame (the real sequence is $K \times 65$ tokens). Blue: full attention inside
a frame, action token included. Grey: earlier frames, visible as history. White: later frames,
masked. A token-level causal mask would wrongly hide a patch's right-hand neighbours in its own
frame; `<` instead of `<=` would hide a frame from itself.*

**Spec.**

- `block_causal_mask(num_frames, tokens_per_frame)`: `(L, L)` bool, eq. 10.
- `BiAttention.forward` / `BiBlock.forward` take an optional `mask` (`None` = bidirectional) and
  pass it to `scaled_dot_product_attention` (done in §2a).
- `BlockCausalPredictor.forward(z (B, K, N, D), actions (B, K)) -> (B, K, N, D)`: project to the
  predictor's own width `d_pred` (`inp`), prepend one action-embedding token per frame, flatten
  the frames into one sequence, run the blocks with 3D RoPE on `(frame, row, col)` (action token
  at `(t, 8, 8)`) and the block-causal mask, drop the action slots, normalise in the predictor's
  width (`ln_pred`, an RMSNorm over `d_pred`), project back (`out`) and return `ln(out(ln_pred(x)) + z)`
  with the residual from the *same* frame and `ln` an RMSNorm over `D`. `K` may be anything up to `window`.
- `BlockCausalPredictor.rollout(z0 (B, N, D), actions (B, H)) -> (B, H, N, D)`: keep a history
  that starts at `[z0]`; at step `t` run `forward` on the last `window` frames of the history and
  the matching actions, keep the *last* frame's prediction, append it.
- `cem_plan(..., rollout=model.rollout)` (§6): with the hook set, the planner rolls every sampled
  sequence out with one call instead of `horizon` calls of `predict(z, a)`, so a history-dependent
  predictor can be planned with.

`python -m nano_everything.jepa.train block_causal` trains it on the frozen encoder of a finished
`all` run with `--bc-frames 4` frames, a teacher-forced loss over all four predictions plus a
four-step rollout loss, `--bc-loss l1` as in the paper or `normalized_delta` from §5, and reports
free-running decoded accuracy and CEM success side by side with the §5 predictor from the same
run. The checkpoint goes to `data/jepa/ckpt/block_causal_<loss>.pt` (`load_block_causal_predictor`),
separate from `world_model.pt`, so Module 8 is unaffected.

> **Problem (block_causal): The block-causal predictor with a rollout loss, optional (1 point)**
>
> (a) Implement `block_causal_mask`, `BlockCausalPredictor.forward` and
> `BlockCausalPredictor.rollout` (1 point). **Deliverable:** code passing
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k block_causal
> ```
> `test_block_causal_mask_limits_attention_to_past_frames` checks the `(6, 6)` mask for two
> frames of three tokens exactly, then perturbs one frame at a time: changing frame 2 must leave
> the predictions at frames 0 and 1 bit-identical, changing frame 0 must move frame 1, and
> changing patch 60 of frame 1 must move patch 5 of frame 1.
> `test_block_causal_rollout_feeds_predictions_back` rebuilds each rollout step by hand,
> including the step where `z0` has slid out of the window, and checks the planner hook.

**Notice.** The results of this layout are in §8: with the paper's L1 loss and the paper's full
teacher-forced-plus-rollout recipe the model *still* predicts "nothing moves" on this data, and
with eq. 9 it stops drifting entirely over eight free-running steps. Read the two rows together.
A rollout loss cannot rescue a model whose gradient never finds the moving tokens, so the §5
normaliser is a property of sparse-change data, not something the layout fixes; and once the
loss sees the motion, history plus a rollout term is what buys long-horizon stability, which is
why V-JEPA 2-AC trains the way it does.

---

## §6 Evaluation against exact oracles

**Background.** Self-supervised papers evaluate with linear probes, which on this environment
are too easy to discriminate methods (raw pixels pass too). So the evaluation leans on the
dynamics: decoded position accuracy of free-running rollouts versus horizon, against teacher
forcing and against the pixel-space model, and planning with the cross-entropy method (CEM)
[11, 12] in latent space. Planning needs a *cost*. The two geometric costs compare imagined
latents with the goal latent,

```math
c_{\text{final}}\big( \hat z_{1:H}, z_g \big) = \frac{1}{N D}\, \big\| \hat z_H - z_g \big\|_2^2 ,
\qquad (11)
```

```math
c_{\min}\big( \hat z_{1:H}, z_g \big) = \min_{1 \le h \le H} \frac{1}{N D}\, \big\| \hat z_h - z_g \big\|_2^2 ,
\qquad (12)
```

and a third, learned one is the expected number of environment steps between two latents. CEM
keeps one categorical $\pi_t$ over the $A$ actions per step, samples $P$ sequences, scores them,
and refits each step's categorical to the frequencies of the $E$ best with a floor so that no
action dies:

```math
\pi_t^{(k+1)}(a) = 0.9 \cdot \frac{1}{E} \sum_{e \in \text{elite}} \big[\, a_t^{(e)} = a \,\big] \;+\; \frac{0.1}{A},
\qquad
\text{elite} = \mathrm{top-}E \text{ of } \big\{ -\, c\big( \hat z^{(p)}_{1:H}, z_g \big) \big\}_{p = 1}^{P} .
\qquad (13)
```

The cost's geometry turns out to matter as much as the world model, which is why this section
tests the two separately, each against an oracle built from the environment itself.

![Figure 3](results/fig_latent_planning.png)

*Figure 3. The latent planning loop. The start and goal frames are encoded once. Each CEM
iteration samples $P = 512$ action sequences from the per-step categoricals, rolls them all out
through the predictor in one batch of shape $(P, H, 64, 128)$, scores the imagined latents
against $z_g$ with eq. 11 or 12 and refits the categoricals to the 48 best (eq. 13); after six
iterations the best sequence seen is executed open-loop in the real environment. No pixel is
generated anywhere in the loop.*

**Spec.**

- `PositionProbe.fit / scores / predict / accuracy`: a token-level ridge classifier "is this
  token the agent's cell", decoded by argmax over tokens. (A probe on the flattened `64 × 128`
  vector fitted on a few hundred frames is exact on true latents and useless on predicted ones;
  the per-token probe is robust to small latent noise.)
- `TemporalDistance.logits / loss / distance`: a head trained only on random-policy trajectories
  to classify how many steps separate two latents (same-episode pairs labelled by their gap,
  cross-episode pairs labelled "far"); `distance(za, zb)` returns the expected gap. Its input is
  `[a, b, 10 · (a - b)]`: without the amplified difference feature it trains to chance.
- Costs for planning: `final_l2_cost` (eq. 11), `min_l2_cost` (eq. 12), `temporal_distance_cost(head)`.
- `cem_plan(predict, z0, z_goal, horizon, ..., cost_fn, rollout=None)`: eq. 13 with uniform init,
  batched latent rollouts of `pop` sampled sequences, score by `-cost_fn`, return the best
  sequence seen.
- `oracle_world_model(env)` (provided) gives a perfect encode / predict pair (one-hot latents of
  shape `(B, 64, 1)` and the true transition) so probe and planner can be tested with no training.

> **Problem (evaluation): Probe, costs and CEM (3 + 4 points)**
>
> (a) Implement the `PositionProbe` methods, the `TemporalDistance` methods, the three costs and
> `cem_plan` (3 points). **Deliverable:** code passing
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k "probe or cem or temporal"
> ```
> `test_cem_refits_the_action_distribution_on_a_needle_cost` is the test of the refit itself: a
> Hamming cost to one target sequence among $5^6 = 15{,}625$ candidates, 8 iterations of 64
> samples. CEM must return the exact sequence for three seeds.
> `test_cem_cost_geometry_with_oracle_world_model` then runs CEM with a perfect world model under
> two costs on 12 goals 3 to 6 steps away: an oracle steps-to-go cost must succeed on at least
> 90 % of them; final-state L2 on one-hot latents must succeed on at least half, beat random
> actions, and never beat the monotone cost. (With the oracle it scores 7 to 11 of 12 depending
> on the seed: a flat cost is a haystack search, not a failure, when the world model is exact.
> The Notice is about what happens with the *learned* one.)
>
> (b) *Written: the needle* (1 point). The needle test gives random shooting the same budget
> as CEM, $8 \times 64 = 512$ uniformly sampled sequences of length 6 over 5 actions. What is the
> probability that random shooting finds the one zero-cost sequence in a single seed, and in all
> three seeds? Then say in one or two sentences why CEM's refit (eq. 13) finds it every time on
> a *separable* cost such as Hamming distance. **Deliverable:** the two probabilities to two
> significant figures with the formula, and the sentences.
>
> (c) *Written: what a plan costs at V-JEPA 2-AC's shapes* (3 points). Take V-JEPA 2-AC with a
> ViT-g encoder of $10^9$ parameters producing 256 patch tokens per frame (256 × 256 input,
> 16-pixel patches), a predictor of $3 \times 10^8$ parameters that reads 256 patch tokens plus one
> action and one proprioception token per frame (258 tokens), and latents of width 1408 in
> bf16. Count $2$ FLOPs per parameter per token for a forward pass and ignore the attention-score
> FLOPs; with a KV cache over the history each predicted frame costs only its own 258 tokens.
> Use this module's planner settings, $P = 512$, 6 iterations, $H = 6$, and a GPU that sustains
> $4 \times 10^{14}$ FLOP/s. (i) FLOPs per predicted frame, FLOPs for the whole plan, and seconds. (ii) If the rollout were in pixel space and the cost still needed encoder features, every
> imagined frame would have to go through the ViT-g encoder again: FLOPs per frame for the
> encode, and the ratio of (predictor + encode) to the latent-only step of (i). (iii) The same
> plan at this module's shapes: `ActionPredictor` has 787,968 parameters and runs on 65 tokens
> in fp32; FLOPs per frame, FLOPs per plan, and the ratio of (i) to (iii). (iv) Bytes held by the
> population's latents for one imagined frame, $P \times \text{tokens} \times \text{width} \times \text{bytes}$,
> in both systems, and for the whole $(P, H, \cdot, \cdot)$ trajectory. **Deliverable:** a table with
> one row per quantity (two significant figures) and one sentence on why latent planning is
> the only one of the two that runs in seconds.

**Notice.** Two things, both about *what you measure*.

1. The probe reports 100 % for JEPA, the pixel autoencoder and raw pixels alike. On this
   environment a linear probe cannot discriminate representations, and that is the usual
   situation whenever the probed quantity is linearly present in the input. The curve that does
   separate models is Figure 6 in §8: how many imagined steps still decode to the right cell.
2. Latent L2 to the goal is nearly flat in BFS distance (correlation 0.26 in the reference run):
   the agent at distance 1 and at distance 7 both differ from the goal frame by "two tokens are
   different". The author of this handout therefore predicted that final-state L2 would be a
   needle-in-a-haystack cost and that a learned temporal-distance head (the standard
   goal-conditioned-RL answer [13, 14]) would be needed. The prediction was wrong, and the reason
   is worth more than the fix: with the broken identity-trap world model, L2 planning scored
   0.03; with the fixed one it scores 0.76 (random 0.02), above 0.9 for goals up to 4 steps away.
   CEM with a population of 512 and 6 refits *is* a good haystack search when the world model is
   exact, because an exact hit has cost 0 and everything else does not (the written part (b) is
   the arithmetic of that search). The temporal-distance head is monotone in BFS distance
   (correlation 0.50) but saturates after about 4 steps and inherits random-walk label noise,
   and plans with it score only 0.35. All three costs fail at distance 6 (the planning horizon),
   where the search needs the one exact sequence. Compare the curves in Figure 8. Lesson: when
   a planner fails, test the world model and the cost *separately*, each against an oracle, before
   replacing either. Module 8 (`modules/08_decision/README.md`) builds on this.

---

## §7 The world-model interface

**Background.** The checkpoint is a contract between two modules written at different times by
different code. Module 8 loads it with the reference's `load_world_model` and never imports your
class, so the file must be self-describing: a plain config dict and two state dicts, nothing
pickled.

**Spec.** `WorldModel` (constructor, `encode`, `predict`, `rollout` provided) wraps a frozen
encoder and the predictor. You write the two halves of the checkpoint contract that Module 8
reads:

- `WorldModel.save(path)`: create the parent directory if needed and `torch.save` a plain dict
  with exactly the keys `"config"` (`asdict(self.cfg)`), `"encoder"` and `"dynamics"` (the two
  `state_dict()`s). No pickled modules: the file must load into a model built from the config
  alone, from a process that has never imported your class.
- `load_world_model(path)`: `torch.load(..., map_location="cpu", weights_only=False)`, rebuild
  `WorldModelConfig(**ck["config"])`, a `ViTEncoder(cfg.d_model, cfg.num_layers, cfg.num_heads)` and
  an `ActionPredictor(cfg.d_model, cfg.dyn_layers, cfg.num_heads)`, load both state dicts and
  return `WorldModel(cfg, enc, dyn).eval()`.

The training script writes `data/jepa/ckpt/world_model.pt`. Latents are `(B, 64, 128)`; actions
are integers 0..4 as in `BlockWorld`. The config's `extra` dict records the run directory, the
`--unroll` setting and the path of the trained `TemporalDistance` head (`temporal_distance.pt`, loadable with
`TemporalDistance(128, max_gap=8).load_state_dict(...)`) for planners that want a monotone cost.

> **Problem (interface): The checkpoint contract (1 point)**
>
> (a) Implement `WorldModel.save` and `load_world_model` (1 point). **Deliverable:** code passing
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k save_load
> ```
> The round-trip test saves into a directory that does not exist yet, inspects the file's keys,
> reloads it and compares `encode` / `predict` exactly, then loads a checkpoint written by hand
> in the contract format. `jepa/play.py` and Module 8 load the released checkpoint with the
> reference's `load_world_model`, so your `save` must produce exactly this layout.

**Notice.** Three keys and a dataclass are a small contract, but they are the whole reason the
decision module can treat this one as a black box: it plans against `encode` and `predict` and
never sees a ViT. When you publish a world model, publish the config that rebuilds it and the
state dicts, never a pickled module; a pickled module ties every downstream user to your import
path and your class name forever.

---

## §8 Experiments

All stages use one recipe: BlockWorld with the goal marker drawn (`draw_goal=True`),
random-policy data from `--n-train 20000` (20,000 one-step trajectories, 40,000 frames, for
pretraining; 5,000 four-frame clips for video; 10,000 transitions for dynamics; 5,000 eight-step
trajectories for the temporal-distance head), AdamW with peak learning rate 1e-3, cosine decay
to 1e-5 with 200 warmup steps, weight decay 0.05 for the pretraining and video stages and 0.01
for the dynamics stages, gradient-norm clipping at 1.0 for the JEPA and latent-dynamics
objectives, batch 128 (64 clips for video), fp32, one H200 shared with two other jobs (peak
memory under 6 GB). The encoder is $D = 128$, 4 layers, 4 heads over 8 × 8 patches of
64 × 64 frames (64 tokens); the predictor $d_\text{pred} = 64$, 2 layers; the action-conditioned
dynamics 3 layers.

```bash
python -m nano_everything.jepa.train all             # → data/jepa/runs/full/{ijepa.pt, dynamics.pt, temporal_distance.pt, metrics}, data/jepa/ckpt/world_model.pt
python -m nano_everything.jepa.train block_causal --bc-loss l1                # optional §5b, after `all`
python -m nano_everything.jepa.train block_causal --bc-loss normalized_delta  # → data/jepa/ckpt/block_causal_<loss>.pt
```

| stage | steps | batch | wall time |
|---|---|---|---|
| pretrain (I-JEPA + pixel AE) | 6000 + 6000 | 128 | 776 s |
| video (V-JEPA) | 3000 | 64 clips | 292 s |
| dynamics (latent + pixel dynamics + temporal-distance head) | 6000 + 6000 + 3000 | 128 | 240 s |
| eval (probes, rollouts, 100 planning trials × 3 costs) | | | 140 s |

(The `dynamics` and `eval` stages were re-run after the §5 and §6 fixes described in the Notices;
`pretrain` and `video` artifacts are from the first run.)

> **Problem (experiments): Reproduce the reference run (2 points)**
>
> Run `train all` and, optionally, the two `block_causal` variants. **Deliverable:** your own
> `results.md` with the four tables below (pretraining loss, variance and rank; the rollout table;
> the planning table; the §5b comparison if run) reproduced within noise, plus one paragraph each
> on (a) what the rank curve does and does not say, (b) the identity trap and the loss variant
> study, (c) the three planning costs against BFS distance. Numbers from the released run are
> in `modules/07_jepa/results.md`; single-seed noise on this recipe is a few hundredths on the
> accuracies and a few percentage points on planning success.

**Results from the reference run** (full tables in `modules/07_jepa/results.md`).

*§1 to §3: representation learning, no collapse.*

![pretrain loss](results/pretrain_loss.png) ![rank](results/pretrain_rank.png)

*Figure 4. First panel: the I-JEPA smooth-L1 loss and the pixel autoencoder's MSE over 6000
steps. Second panel: the RankMe effective rank of the target encoder's latents (the table below
gives the per-dimension variance). The rank dips to 2 around step 700 before the EMA target
starts carrying information, then climbs to 14 of 128.*

| | step 0 | step 5999 |
|---|---|---|
| I-JEPA stage loss (smooth-L1, as in I-JEPA's code; the paper writes L2) | 0.563 | 0.017 |
| per-dim variance of latents | 0.028 | 0.324 |
| RankMe effective rank (of 128) | 2.87 | 14.30 |
| pixel-AE MSE | 1.19 | < 1e-7 |

The dip is the moment a no-stop-gradient model would have collapsed for good
(`test_without_stopgrad_the_latents_collapse` reproduces that in 120 steps). The pixel
autoencoder's bottleneck latent has effective rank 2.9: it memorises the sprite positions and
nothing else, which is enough for a 64 × 64 sprite world. V-JEPA (tubelets of 2 frames, tube
masks, 3D RoPE, $D = 144$ with 6 heads so the head dimension splits into three axes): loss 0.598
to 0.025, variance 0.030 to 0.223, rank 3.5 to 10.6 in 3000 steps. Diagnostic only; the world
model below uses the I-JEPA encoder.

*§5: action-conditioned dynamics.*

![dynamics loss](results/dynamics_loss.png)

*Figure 5. The normalised-delta loss (eq. 9) of the latent predictor over 6000 one-step training
steps; it ends at 0.137, that is, the error is 14 % of the size of a real transition.*

The loss-variant study that led to eq. 9 (3000 steps each, same model, free-running decoded
accuracy at horizons 1..8):

| dynamics loss | 1-step acc | horizons 1..8 |
|---|---|---|
| smooth-L1 (the §2 regression loss) | 0.42 | identity: equals the no-op rate at every horizon |
| MSE | 0.42 | same |
| MSE weighted toward changed tokens | 0.86 | 0.86 0.55 0.38 0.18 ... |
| normalised delta (adopted) | 0.99 | 0.99 0.95 0.85 0.78 0.67 0.57 0.46 0.41 |
| normalised delta, 6000 steps | 1.00 | 1.00 1.00 1.00 1.00 1.00 1.00 0.97 0.97 |
| normalised delta, 6000 steps, unroll 3 | 0.98 | 0.98 0.95 0.89 0.78 0.72 0.66 0.62 0.60 |
| normalised delta, 3000 steps, unroll 2 or 3 | 0.42 | stuck in the identity trap |

*§6: evaluation.* The position probe (per-token ridge classifier, 400 training frames, 200 test
frames) scores 1.00 on JEPA latents, 1.00 on pixel-AE latents and 1.00 on raw pixels: not
discriminative on this environment, as §6 warns. Rollouts over 200 random trajectories of 8
steps, decoded with the probe (L2 is per element):

![rollout accuracy](results/rollout_accuracy.png)

*Figure 6. Decoded position accuracy of free-running latent rollouts against horizon, with
teacher forcing and the pixel-space dynamics model as references. Teacher forcing is perfect;
free-running error compounds slowly.*

| horizon | latent free-running acc | latent teacher-forced acc | latent free L2 | pixel-dynamics free acc |
|---|---|---|---|---|
| 1 | 1.000 | 1.000 | 1.4e-4 | 0.995 |
| 2 | 1.000 | 1.000 | 2.1e-4 | 0.990 |
| 3 | 0.985 | 1.000 | 2.5e-4 | 0.980 |
| 4 | 0.955 | 1.000 | 3.1e-4 | 0.975 |
| 5 | 0.895 | 1.000 | 3.8e-4 | 0.970 |
| 6 | 0.885 | 1.000 | 4.2e-4 | 0.970 |
| 7 | 0.825 | 1.000 | 5.2e-4 | 0.965 |
| 8 | 0.780 | 1.000 | 5.8e-4 | 0.965 |

The pixel-space model is *better* at long horizons on this environment: predicting a
three-colour sprite world in pixel space is easy, and nothing here needs a latent to filter
out. The case for latent prediction is made by the papers' natural-video settings, not by
BlockWorld.

*§5b (optional): block-causal predictor with a rollout loss.* Same frozen encoder
(`data/jepa/runs/full/ijepa.pt`), `BlockCausalPredictor` with $d_\text{pred} = 144$, 6 heads,
3 layers, 1.03M parameters, window 4 frames, teacher-forced loss over all 4 predictions plus a
4-step rollout loss, 6000 steps, batch 128. Training 655 s (L1) and 644 s (normalized delta) on
the shared H200; eval about 2 minutes each. Free-running decoded accuracy on the same 200
held-out trajectories, with the single-step §5 predictor as the baseline:

![block-causal rollout, L1](results/block_causal_rollout_l1.png) ![block-causal rollout, normalized delta](results/block_causal_rollout_normalized_delta.png)

*Figure 7. Free-running and teacher-forced decoded accuracy of the block-causal predictor
against horizon, trained with L1 (the paper's loss) in the first panel and with the
normalised-delta loss in the second, each against the single-step predictor from the same run.*

| horizon | single-step free | block-causal, L1, free | block-causal, L1, teacher-forced | block-causal, normalized delta, free | block-causal, normalized delta, teacher-forced |
|---|---|---|---|---|---|
| 1 | 1.000 | 0.390 | 0.390 | 1.000 | 1.000 |
| 2 | 1.000 | 0.270 | 0.355 | 1.000 | 1.000 |
| 3 | 0.985 | 0.220 | 0.405 | 1.000 | 1.000 |
| 4 | 0.955 | 0.130 | 0.345 | 1.000 | 1.000 |
| 5 | 0.895 | 0.100 | 0.360 | 1.000 | 1.000 |
| 6 | 0.885 | 0.080 | 0.475 | 1.000 | 1.000 |
| 7 | 0.825 | 0.070 | 0.350 | 1.000 | 1.000 |
| 8 | 0.780 | 0.055 | 0.370 | 1.000 | 1.000 |

Per-element latent L2 of the free rollout at horizon 8: single-step 5.8e-4, block-causal
(normalized delta) 3.1e-4 and flat from horizon 3 on; L1 variant 1.1e-3 (the identity). Final
training losses: L1 variant 0.0078 teacher-forced / 0.0102 rollout (small and useless, as in §5);
normalized-delta variant 0.158 / 0.204.

*Planning* (CEM: population 512, 6 iterations, elite 48, horizon 6; 100 start/goal pairs with BFS
distance 1..6; a trial succeeds if executing the plan open-loop ends on the goal):

![CEM success](results/cem_success.png)

*Figure 8. Planning success by BFS distance for the three costs with the §5 world model. All
three fail at distance 6, the planning horizon, where the search needs the one exact sequence.*

| cost | success | by BFS distance 1 / 2 / 3 / 4 / 5 / 6 |
|---|---|---|
| final-state latent L2 | **0.76** | 0.93 / 1.00 / 0.91 / 0.94 / 0.78 / 0.23 |
| min latent L2 along trajectory | 0.71 | 0.80 / 0.88 / 1.00 / 0.88 / 0.72 / 0.23 |
| learned temporal distance | 0.35 | 0.47 / 0.18 / 0.36 / 0.41 / 0.28 / 0.41 |
| random actions | 0.02 | |

Correlation with BFS distance over 300 random frame pairs: latent L2 0.26, learned temporal
distance 0.50 (the head's expected gap rises 3.1, 4.7, 6.3, 7.4, 7.8 for BFS distance 0..4 and
saturates after that). Despite the better geometry the head is the worse planning cost. The
old, identity-trapped dynamics scored 0.03 with the same planner. The §5b predictors, planned
with the same generator on the same 100 pairs (so the single-step number differs slightly from
the table above):

| predictor | success | by BFS distance 1 / 2 / 3 / 4 / 5 / 6 |
|---|---|---|
| single-step (§5) | 0.74 | 0.87 / 1.00 / 0.91 / 0.94 / 0.72 / 0.23 |
| block-causal, L1 | 0.03 | 0.07 / 0.06 / 0.00 / 0.06 / 0.00 / 0.00 |
| block-causal, normalized delta | **0.77** | 1.00 / 1.00 / 1.00 / 0.88 / 0.72 / 0.27 |

![plan](results/cem_plan.png)

*Figure 9. A successful plan at BFS distance 4 under the final-state L2 cost, executed in the
real environment.*

Reading, one paragraph per finding:

- (a) *The rank curve.* RankMe climbs from 2.9 to 14.3 of 128 and the per-dimension variance
  grows tenfold: no collapse, and no reason to expect a high rank either, because a token's
  content is one of four symbols. The dip near step 700 is the interesting part. By then the EMA
  target retains about 7 % of its initialisation (§3 written part), so the target has become
  the online encoder's own recent history; a model without the stop-gradient has nothing to
  hold it up at that moment, which is what the 120-step collapse test shows.
- (b) *The identity trap.* Every plain regression loss (smooth-L1, MSE) left the predictor at
  the no-op rate (0.42) while reporting a tiny loss; weighting the loss toward changed tokens
  helped (0.86) but still decayed fast with horizon; dividing by the batch's mean squared change
  took one-step accuracy to 0.99 at 3k steps and 1.00 at 6k. Unrolling during training did not
  help from scratch (stuck at 0.42 at 3k; 0.60 at horizon 8 vs 0.97 for one-step training at 6k).
  The §5b rows repeat the finding with the paper's full recipe: L1 plus teacher forcing plus a
  four-step rollout loss stays at 0.39 (the no-op rate; teacher-forced accuracy between 0.34 and
  0.48 at every horizon), and the same layout with eq. 9 is the best model in the module, 1.000 at every
  horizon with a latent error that stays flat (3.1e-4) instead of growing fourfold. History and a
  rollout term buy long-horizon stability once the loss sees the motion, and nothing before that.
- (c) *Planning costs.* Final-state L2 is nearly flat in BFS distance (correlation 0.26) yet plans
  best (0.76), because CEM at population 512 is a strong haystack search when the world model is
  exact and the cost is exactly zero at the goal; the learned temporal distance is monotone
  (0.50) but saturates after 4 steps and inherits random-walk label noise, and plans worst
  (0.35). All costs fall to about 0.23 to 0.27 at distance 6, the horizon, where exactly one
  6-action sequence works; the better world model (§5b) lifts the short distances to 1.00 and
  the total only to 0.77, so the remaining failures are the cost's, not the model's.

**Notice.** Read the three tables together, because each one corrects a tempting reading of
another. The loss curve of Figure 5 looks like a converged model and the identity-trapped model's
loss looked even better; only the decoded rollout accuracy told them apart. The rollout table
makes the pixel model look like the better world model, and on this environment it is, because a
three-colour sprite world has nothing for a latent to discard; the papers' argument for latent
prediction is about natural video and is not tested here. And the planning table makes the
geometrically better cost look worse, because a search with an exact simulator and a population
of 512 does not need geometry until the horizon runs out. A researcher's job with a world model
is to decide which of these three measurements is the one the downstream task will feel, and
to test the others anyway.

---

## Try it

The released checkpoint is `data/jepa/ckpt/world_model.pt` (6 MB), which is where
`bash scripts/download_checkpoints.sh` puts it and where `jepa/play.py` looks by default, so the
commands below run with no path flags (`python -m nano_everything.jepa.train all` regenerates it
from scratch; `--ckpt` points at any other). `jepa/play.py` loads it, fits a position probe on
the fly from 512 rendered frames (seconds, no training) and uses it to *decode* imagined latents
back into pictures. Every run starts by printing the 8 × 8 grid as text (`#` wall, `S` start, `G`
goal) so `row,col` cells can be read off it, and a wall picked by mistake is rejected with the
same map. Outputs (strip PNG + GIF) go to `data/jepa/play/` (`--outdir` to change); `--help` lists
every flag. It runs on CPU.

**Plan.** CEM in latent space from a start to a goal, printed against the BFS optimum, executed
open-loop in the real environment; the strip and GIF show the imagined rollout (top) above the
true one (bottom):

```bash
python -m nano_everything.jepa.play --start 7,0 --goal 4,2
#      0 1 2 3 4 5 6 7
#   0  . . . . . # . .
#   1  . . . # . . . .
#   2  . . . # . . # .
#   3  . . . # . . . .
#   4  . . G . . # . .
#   5  . # . . . # . .
#   6  . # . . . # . .
#   7  S . . . . . . .
# start (7, 0)  goal (4, 2)  BFS distance 5
# BFS optimum : ['up', 'up', 'up', 'right', 'right']
# CEM plan    : ['up', 'right', 'up', 'up', 'right', 'right']  (cost final_l2, horizon 6)
# result      : reached goal, first on goal at step 6; imagined == true at 6/6 steps
# wrote data/jepa/play/plan_70_to_42.png and data/jepa/play/plan_70_to_42.gif
```

![plan](results/play/plan_70_to_42.png)

*Figure 10. The plan above as a strip: the world model's imagined rollout (top row, decoded with
the position probe and re-rendered) over the true environment (bottom row). The CEM plan is one
step longer than the BFS optimum and still reaches the goal, which is all the final-state cost
asks for.*

The GIF plays the same rollout one step at a time (imagined above, true below):

![](results/play/plan_70_to_42.gif)

`--random --seed N` draws a start/goal pair 2..6 steps apart; `--cost min_l2`, `--horizon`,
`--pop`, `--iters` expose the planner. A goal farther than `--horizon` steps prints a warning up
front, since no plan of that length can reach it. Distance-6 goals usually fail (§6).

**Dream.** No planning: type an action string and compare the world model's imagination with the
truth, step by step; in the strip, every imagined frame that disagrees with the truth gets a red
border and a MISMATCH label. The run below is kept because it shows a real model error at step 4
(the predictor misses the move from (6,2) to (5,2), and every later frame inherits it):

```bash
python -m nano_everything.jepa.play --start 7,0 --goal 4,2 --dream right,right,up,up,up,left,stay
# step  action   predicted      true
#    1   right      (7, 1)    (7, 1)
#    2   right      (7, 2)    (7, 2)
#    3      up      (6, 2)    (6, 2)
#    4      up      (6, 2)    (5, 2)  <-- mismatch
#    5      up      (6, 2)    (4, 2)  <-- mismatch
#    6    left      (6, 2)    (4, 1)  <-- mismatch
#    7    stay      (6, 2)    (4, 1)  <-- mismatch
# imagined == true at 3/7 steps
```

![dream](results/play/dream_70_right-right-up-up-up-left-stay.png)

*Figure 11. The dream above: the model's imagination (top) against the truth (bottom) for a
typed action string. The first wrong frame, at step 4, is the kind of single-token error that
compounds in a free-running rollout and that no loss curve shows.*

Actions can be names (`stay,up,down,left,right`) or digits `0..4`. Things worth trying: walk into
a wall and see whether the model knows it is solid; dream the same action string from several
starts and find the cells where the model is wrong (they cluster around the wall pieces); run
`--random` ten times and compare the hit rate with the §8 table.

**Six plans at once.** `modules/07_jepa/make_showcase.py` does that hit-rate check for you: 60
random start/goal pairs, ten per BFS distance 1..6, planned with the §6 settings and executed in
the exact simulator; it keeps one success per distance whose imagined rollout matches the truth
at every step, and `results/showcase.md` lists the success rate by distance (10/10 at distances 1
to 3, 10/10 at 4, 7/10 at 5, 3/10 at 6; 50/60 = 0.83 overall against 0.76 on the 100-trial eval)
and the failures it did not keep. Amber marks the input (start and goal), green the executed plan,
imagined state on the left of each pair, the simulator on the right:

![showcase](results/showcase_gallery.gif)

*Figure 12. The showcase gallery: one kept success per BFS distance 1 to 6, imagined state on the
left of each pair and the exact simulator on the right, with the start and goal framed in amber
and the executed plan in green. The selection criterion and the rejected trials are listed in
`results/showcase.md`.*

---

## Appendix A: how this maps to the real system

Systems named: **I-JEPA** (Assran et al., CVPR 2023 [2]; code `facebookresearch/ijepa`),
**V-JEPA** (Bardes et al., 2024 [3]; code `facebookresearch/jepa`), **V-JEPA 2 / V-JEPA 2-AC**
(Assran et al., 2025 [4]; code `facebookresearch/vjepa2`; the action-conditioned model is §3 of
the paper), **DINO-WM** (Zhou et al., 2024 [5]). Verdicts: SAME = the mechanism, only smaller;
SIMPLIFIED = the real system's mechanism with a detail changed or dropped, named in the cell
(including the two places where the main path uses a different construction from the named
system, §5's single-step predictor and its loss); OMITTED = no counterpart here.

| Component | Here (`jepa/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Data / environment | 64 × 64 renders of an 8 × 8 deterministic grid world, random-policy trajectories (`core/blockworld.py`) | I-JEPA: ImageNet-1k; V-JEPA: VideoMix2M (2M videos); V-JEPA 2: 1M+ hours of video, then 62 h of unlabeled Droid robot video for 2-AC; DINO-WM: offline trajectories from simulated manipulation / navigation suites | SIMPLIFIED (toy, exact oracles instead of scale) |
| Patchify and positions (§1, §2a) | 8 px patches = one grid cell; `MultiAxisRoPE`, 2D `(row, col)` for images, 3D `(t, row, col)` for video | I-JEPA / V-JEPA: 16 px patches (V-JEPA 2 × 16 × 16 tubelets), fixed sin-cos absolute positions; V-JEPA 2: 3D RoPE | SAME as V-JEPA 2 (RoPE); I-JEPA and V-JEPA use absolute sin-cos |
| Masking (§2b) | 4 target blocks, scale 0.06 to 0.15, aspect (width / height) 0.75 to 1.5; one context block, scale 0.85 to 1.0, minus the targets, resampled up to 100 times until at least 8 patches remain (`sample_masks`) | I-JEPA `src/masks/multiblock.py`: 4 targets at scale 0.15 to 0.2, aspect 0.75 to 1.5 read as height / width (`h = round(sqrt(keep · a))`), same context rule with `min_keep` 10 and a retry that drops one target constraint after 20 failed draws | SIMPLIFIED (smaller target scale for an 8 × 8 grid; the aspect ratio is applied as width / height, so blocks lean wide where the paper's lean tall; the retry rule is simpler) |
| Encoder (§2a) | `ViTEncoder`: pre-norm blocks from `modules.py` (RMSNorm, SwiGLU, bidirectional attention), $D$ 128, 4 layers | ViT-B/L/H (I-JEPA), ViT-L/H (V-JEPA), ViT-g (V-JEPA 2) with LayerNorm + GELU MLP blocks; context encoder sees only visible patches, as here | SAME up to block flavour and scale |
| EMA target encoder and target normalisation (§2c) | `ema_momentum`: linear 0.996 to 1.0 over training; targets `F.layer_norm`-ed per token under `no_grad` | I-JEPA: EMA 0.996 to 1.0 linear over training (`ipe_scale` 1.0), `F.layer_norm` on targets (`train.py`); V-JEPA the same schedule from 0.998 but stretched by `ipe_scale` 1.25, so it ends near 0.9996 rather than at 1.0; V-JEPA 2 the same recipe | SAME |
| Predictor (§2c) | `Predictor`: narrow ($d_\text{pred}$ 64 vs encoder 128), learned mask token per target position, RoPE at the target's position, keep the target slice | I-JEPA `VisionTransformerPredictor`: width 384 regardless of encoder size, mask tokens + target position embeddings, 6 to 16 layers depending on the encoder | SAME |
| Objective (§2c) | smooth-L1 between predicted and layer-normed target latents, averaged over target blocks | I-JEPA: L2 in the paper, `F.smooth_l1_loss` in the released `src/train.py`; V-JEPA and V-JEPA 2: L1 | SAME as I-JEPA's code (V-JEPA's L1 also works here) |
| Collapse diagnostics (§3) | `per_dim_variance`, `effective_rank` (RankMe), the no-stop-gradient ablation | RankMe [9] and variance are the analysis tools of the JEPA papers; VICReg's variance term [8]; BYOL / SimSiam for the stop-gradient story [6, 7] | SAME (diagnostics, not a training term) |
| V-JEPA tubelets and tube masks (§4) | `tubelets` 2 × 8 × 8, `sample_tube_masks` extend a spatial block through all time steps, 3D RoPE | V-JEPA `src/masks/multiblock3d.py`: 2 × 16 × 16 tubelets, spatial blocks extended over the full clip, short-range and long-range masks | SIMPLIFIED (one mask scale, 4-frame clips) |
| Action-conditioned predictor (§5) | `ActionPredictor`: one frame + one action token, bidirectional, residual from $z_t$; no history | V-JEPA 2-AC (paper §3): 300M-parameter transformer over a frame sequence, one action token and one proprio token per frame, block-causal attention; DINO-WM: frame-causal ViT over a history, action + proprio embedding concatenated to every patch feature | SIMPLIFIED (a different construction: one frame and one action instead of a frame sequence with block-causal attention; the faithful layout is §5b) |
| Block-causal predictor with rollout loss (§5b, optional) | `BlockCausalPredictor`: per-frame action tokens, `block_causal_mask`, 3D RoPE, teacher-forced + 4-step rollout loss; no proprio token | V-JEPA 2-AC exactly this layout plus a proprioception token, L1 teacher-forcing + L1 rollout loss on frozen V-JEPA 2 features | SAME layout; proprio OMITTED (BlockWorld has no proprioceptive state) |
| Dynamics loss (§5) | `normalized_delta_loss`: MSE divided by the batch's mean squared latent change | V-JEPA 2-AC: plain L1; DINO-WM: plain MSE | SIMPLIFIED (a repo-specific normaliser replaces the papers' plain regression loss, needed because ~2 % of tokens move per step; §5 Notice) |
| Planning (§6) | `cem_plan`: CEM over categorical action sequences, cost = L2 to the goal latent (or min along the trajectory), open-loop execution | V-JEPA 2-AC: CEM over continuous end-effector deltas, L1 to the goal embedding, receding-horizon replanning; DINO-WM: CEM with MSE to the goal feature inside an MPC loop | SIMPLIFIED (discrete actions, L2 instead of L1, no replanning; the receding-horizon loop is Module 8) |
| Temporal-distance cost (§6) | `TemporalDistance` classifier over frame gaps as an alternative planning cost | not in any of the named systems (Dynamical Distance Learning [13]; contrastive RL [14]) | n/a (an added experiment) |
| Evaluation (§6, §8) | per-token linear position probe; decoded rollout accuracy vs horizon against teacher forcing and a pixel model; planning success against BFS | I-JEPA / V-JEPA: linear and attentive probes on ImageNet / Kinetics; V-JEPA 2-AC: real-robot reach / grasp / pick-and-place success; DINO-WM: planning success in simulation | SIMPLIFIED (exact oracles replace benchmarks) |
| Recipe (§8) | AdamW, lr 1e-3 cosine, wd 0.05 (pretraining) / 0.01 (dynamics), 6k steps, batch 128, one GPU, ~25 min | AdamW with cosine, wd 0.04 to 0.4, hundreds of thousands of steps, hundreds of GPUs | SAME up to scale |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §2a encoder and positions | `facebookresearch/ijepa` `src/models/vision_transformer.py` (`VisionTransformer.forward` with `masks`, `apply_masks`); `facebookresearch/vjepa2` `src/models/utils/modules.py` (3D RoPE) |
| §2b masks | `facebookresearch/ijepa` `src/masks/multiblock.py` (`MaskCollator._sample_block_size`, `_sample_block_mask`) |
| §2c predictor, EMA, loss | `facebookresearch/ijepa` `src/models/vision_transformer.py` (`VisionTransformerPredictor`), `src/train.py` (`forward_target` with `F.layer_norm`, the momentum scheduler, `loss_fn`) |
| §3 diagnostics | Garrido et al. 2023 [9] §3.1 (RankMe); Bardes et al. 2022 [8] §4.1 (variance term) |
| §4 V-JEPA | `facebookresearch/jepa` `src/masks/multiblock3d.py`, `src/models/vision_transformer.py` (tubelet embedding) |
| §5 / §5b world model | V-JEPA 2 paper §3.1 (action-conditioned predictor, block-causal attention, teacher-forcing + rollout loss); `facebookresearch/vjepa2` `src/models/ac_predictor.py`; DINO-WM [5] §3.1 and `gaoyuezhou/dino_wm` `models/visual_world_model.py` |
| §6 planning | V-JEPA 2 paper §3.2 (CEM over end-effector deltas, L1 goal cost); DINO-WM §3.2 (CEM inside an MPC loop); de Boer et al. 2005 [11] §2.2 (the CE method for combinatorial optimization) |

## Appendix B: extensions

- **Attentive probe** (V-JEPA's evaluation) instead of a linear one; on BlockWorld, probe the
  *goal* location, which is a harder relational target.
- **Stochastic dynamics**: add a randomly moving distractor to the renderer and watch the latent
  predictor learn to ignore what it cannot predict, which pixel models cannot.
- **Quasimetric or contrastive distance heads** (Wang & Isola 2023 [22], Eysenbach et al. 2022
  [14]) instead of the classification head here, or train the head on expert trajectories so the
  labels are true shortest paths; measure which lifts the distance-6 planning success.
- **Longer planning horizons** (8 to 10) with the receding-horizon loop from the decision module
  (Module 8).
- **Decoder for visualization only**: train a pixel decoder on frozen latents to *look at*
  imagined rollouts; never backpropagate it into the encoder. This is what DINO-WM does to show
  its plans (`jepa/play.py` instead decodes with the position probe and re-renders, which only
  works because BlockWorld is a two-sprite world).
- **Proprioception token** (V-JEPA 2-AC): give the §5b predictor a second per-frame token
  carrying the agent's `(row, col)`, which is what a robot's end-effector state is, and measure
  whether rollouts stop drifting near walls.
- **Receding-horizon replanning** with the §5b predictor: V-JEPA 2-AC re-plans after every
  executed action; the demo here plans once and executes open-loop.
- **The papers' losses on this data**: swap smooth-L1 for the L2 the I-JEPA paper writes and the L1
  of V-JEPA in eq. 4 and confirm that either works; then try eq. 9 with an L1 numerator.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 patches | 1 | | 1 |
| §2a positions | 2 | | 2 |
| §2b masks | 1 | | 1 |
| §2c predictor-loss | 2 | 2 (b) | 4 |
| §3 collapse | 2 | 1 (b) | 3 |
| §4 vjepa | 1 | | 1 |
| §5 dynamics | 2 | | 2 |
| §5b block_causal (optional) | 1 | | 1 |
| §6 evaluation | 3 | 4 (b, c) | 7 |
| §7 interface | 1 | | 1 |
| §8 experiments | 2 | | 2 |
| **Total** | **17 (+ 1 optional)** | **7** | **24 (+ 1)** |

Code points are earned by the `-k` groups passing with `JEPA_IMPL=skeleton` (the ten filters
select the 22 tests in `modules/07_jepa/test_jepa.py` exactly once each); written points by
matching Appendix D within rounding (or a correct alternative derivation); the §8 points by a
`results.md` whose numbers reproduce the reference run within noise.

## Appendix D: answers to the written problems

<details><summary>Problem (predictor-loss) part (b): why the stop-gradient prevents collapse</summary>

With $\mathbb{E}[x^2] = \sigma^2$ the loss is $L = \tfrac{1}{2} (p - 1)^2 w^2 \sigma^2$.

(i) Shared encoder, gradient through both branches:

```math
\frac{\partial L}{\partial w} = (p - 1)^2\, w\, \sigma^2, \qquad
\frac{\partial L}{\partial p} = (p - 1)\, w^2\, \sigma^2 .
```

The first has the sign of $w$ whenever $p \neq 1$, so gradient descent always shrinks $|w|$.
Under gradient flow $\dot w = -(p - 1)^2 \sigma^2 w$ and $\dot p = -(p - 1) w^2 \sigma^2$, that is
$\tfrac{d}{dt} \ln |w| = -(p - 1)^2 \sigma^2$ and $\tfrac{d}{dt} \ln |p - 1| = -w^2 \sigma^2$. With
$w_0 \approx 0.02$ and $p_0$ far from 1 (say $p_0 = 0$), $(p - 1)^2 = 1 \gg w^2 = 4 \times 10^{-4}$:
$w$ decays about 2500 times faster than $p - 1$, and every bit of shrinkage in $w$ slows $p$'s
convergence further (its rate is $w^2 \sigma^2$). The system runs to $w = 0$, the collapsed
zero-loss solution, long before the predictor can become the identity. This is the
one-dimensional case of Tian et al. [10].

(ii) With the target under a stop-gradient, $`L = \tfrac{1}{2}\, \mathbb{E}[(p w x - \bar w x)^2]`$
with $\bar w = w$ numerically but constant for differentiation:

```math
\frac{\partial L}{\partial w} = (p w - \bar w)\, p\, \sigma^2 = (p - 1)\, p\, w\, \sigma^2 , \qquad
\frac{\partial L}{\partial p} = (p - 1)\, w^2\, \sigma^2 .
```

For $0 < p < 1$ the factor $(p - 1) p$ is negative, so the gradient on $w$ has the sign opposite
to $w$ and descent *increases* $|w|$: the online encoder grows toward the fixed target instead
of shrinking to meet the prediction. The gradient on $p$ is unchanged and drives $p \to 1$;
at $p = 1$ both gradients vanish for any $w$, so the only fixed point with a non-trivial
representation is "predictor = identity, encoder anywhere but zero", and nothing pushes $w$
to zero on the way there. (Numerically, at $w = 0.3$, $p = 0.5$, $\sigma^2 = 1$: shared
$\partial L / \partial w = +0.075$, stop-gradient $-0.075$.)

(iii) The EMA target of eq. 5 makes the target a slowly moving average of past online encoders
rather than the current one, so the predictor only has to track a slow signal and (in Tian et
al.'s analysis) the range of learning rates and predictor speeds that avoid collapse widens;
`test_without_stopgrad_the_latents_collapse` measures exactly the quantity this derivation
predicts, the per-dimension variance of the latents, and requires the shared-encoder run to
have less than a fifth of the stop-gradient run's variance after 120 steps.

</details>

<details><summary>Problem (collapse) part (b): how much of the initialisation survives the EMA</summary>

(i) After $n$ steps at constant $m$ the initialisation carries weight $m^n$; $m^n = \tfrac{1}{2}$ at
$n = \ln 2 / (-\ln 0.996) = 0.6931 / 0.004008 = 173$ steps.

(ii) With $`m_t = 0.996 + 0.004\, t / 5999`$, $`1 - m_t = 0.004\, (1 - t / 5999)`$, and

```math
\sum_{t = 0}^{5999} (1 - m_t) = 0.004 \Big( 6000 - \frac{5999 \cdot 6000 / 2}{5999} \Big) = 0.004 \cdot 3000 = 12.0 ,
```

so the initialisation's weight at the end is $\approx e^{-12} = 6.1 \times 10^{-6}$ (the exact
product is $6.0 \times 10^{-6}$). At step 700, $`\sum_{t < 700} (1 - m_t) = 0.004\, (700 - 244{,}650 / 5999)
= 0.004 \cdot 659.2 = 2.64`$, so the initialisation still carries $e^{-2.64} = 0.071$, about 7 %:
the rank dip of Figure 4 happens as the target stops being its (random) initialisation and
becomes the online encoder's recent history.

(iii) For the test's schedule, $`1 - m_t = 0.01\, (1 - t / 119)`$ and $\sum_t (1 - m_t) = 0.01 \cdot 60 = 0.60$,
so the initialisation keeps $e^{-0.6} = 0.55$ of the weight (exact product 0.548). After 120
steps the target encoder is still 55 % the shared random initialisation and 45 % a weighted
average of recent online weights: a largely random, slowly drifting target, which is enough to
keep the online encoder from collapsing (random frozen features are a valid non-collapsed
target), while the online-encoder targets of the ablation are not.

</details>

<details><summary>Problem (evaluation) part (b): the needle</summary>

One uniform sequence hits the needle with probability $5^{-6} = 1 / 15{,}625 = 6.4 \times 10^{-5}$.
With 512 independent samples,

```math
P(\text{hit}) = 1 - \big( 1 - 5^{-6} \big)^{512} = 1 - \exp\big( 512 \ln(1 - 6.4 \times 10^{-5}) \big)
= 1 - e^{-0.0328} = 0.032 ,
```

about 3.2 % per seed (the first-order estimate $`512 / 15{,}625 = 3.3\,\%`$), and
$0.0322^3 = 3.4 \times 10^{-5}$ for all three seeds. CEM finds it every time because the Hamming
cost is separable over steps: among the 8 best of 64 random sequences, those that match the
target at step $t$ are over-represented (a match lowers the cost by one regardless of the other
steps), so the refit of eq. 13 raises $\pi_t(\text{target}_t)$ above $1 / 5$ at *every* step at
once, and the per-step probabilities compound over the 8 iterations until the full sequence
is sampled with high probability; random shooting, having no refit, keeps paying $5^{-6}$ per
sample.

</details>

<details><summary>Problem (evaluation) part (c): what a plan costs at V-JEPA 2-AC's shapes</summary>

Frames predicted per plan: $P \times \text{iterations} \times H = 512 \cdot 6 \cdot 6 = 18{,}432$.

| quantity | V-JEPA 2-AC shapes | this module |
|---|---|---|
| predictor FLOPs per frame | $2 \cdot 3 \times 10^8 \cdot 258 = 1.5 \times 10^{11}$ | $2 \cdot 787{,}968 \cdot 65 = 1.0 \times 10^{8}$ |
| FLOPs per plan (18,432 frames) | $2.9 \times 10^{15}$ | $1.9 \times 10^{12}$ |
| seconds at $4 \times 10^{14}$ FLOP/s | 7.1 s | 0.005 s (launch-bound in practice) |
| encoder FLOPs per re-encoded frame | $2 \cdot 10^9 \cdot 256 = 5.1 \times 10^{11}$ | |
| pixel-space step (predictor + encode) / latent step | $(1.5 + 5.1) / 1.5 = 4.3$ | |
| latents of the population, one frame | $512 \cdot 256 \cdot 1408 \cdot 2 = 3.7 \times 10^{8}$ B (370 MB) | $512 \cdot 64 \cdot 128 \cdot 4 = 1.7 \times 10^{7}$ B (17 MB) |
| latents of the whole $(P, H, \cdot, \cdot)$ trajectory | $2.2 \times 10^{9}$ B (2.2 GB) | $1.0 \times 10^{8}$ B (100 MB) |

Ratio of (i) to (iii): $1.5 \times 10^{11} / 1.0 \times 10^{8} \approx 1.5 \times 10^{3}$ per frame
(counting the module's attention-score FLOPs, $4 \cdot 65^2 \cdot 128 \cdot 3 = 6.5 \times 10^{6}$ per
frame, changes it to about $1.4 \times 10^{3}$). The latent plan at V-JEPA 2-AC's scale costs
seconds because the predictor only ever produces 258 latent tokens per imagined frame; a
pixel-space rollout would pay the ViT-g encoder again for every one of the 18,432 imagined
frames, 3.3 times the predictor's cost, before paying anything for the pixel generator itself,
which for a diffusion video model is tens of forward passes of a comparably sized network per
frame.

</details>

## References

1. Y. LeCun. *A Path Towards Autonomous Machine Intelligence.* OpenReview, 2022. https://openreview.net/forum?id=BZ5a1r-kVsf
2. M. Assran, Q. Duval, I. Misra, P. Bojanowski, P. Vincent, M. Rabbat, Y. LeCun, N. Ballas. *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture.* CVPR 2023. https://arxiv.org/abs/2301.08243
3. A. Bardes, Q. Garrido, J. Ponce, X. Chen, M. Rabbat, Y. LeCun, M. Assran, N. Ballas. *Revisiting Feature Prediction for Learning Visual Representations from Video.* arXiv:2404.08471, 2024. https://arxiv.org/abs/2404.08471
4. M. Assran, A. Bardes, D. Fan, Q. Garrido, R. Howes, M. Komeili, M. Muckley, A. Rizvi, C. Roberts, K. Sinha, A. Zholus, S. Arnaud, A. Gejji, A. Martin, F. R. Hogan, D. Dugas, P. Bojanowski, V. Khalidov, P. Labatut, F. Massa, M. Szafraniec, K. Krishnakumar, Y. Li, X. Ma, S. Chandar, F. Meier, Y. LeCun, M. Rabbat, N. Ballas. *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning.* arXiv:2506.09985, 2025. https://arxiv.org/abs/2506.09985
5. G. Zhou, H. Pan, Y. LeCun, L. Pinto. *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning.* arXiv:2411.04983, 2024. https://arxiv.org/abs/2411.04983
6. J.-B. Grill, F. Strub, F. Altché, C. Tallec, P. H. Richemond, E. Buchatskaya, C. Doersch, B. A. Pires, Z. D. Guo, M. G. Azar, B. Piot, K. Kavukcuoglu, R. Munos, M. Valko. *Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning.* NeurIPS 2020. https://arxiv.org/abs/2006.07733
7. X. Chen, K. He. *Exploring Simple Siamese Representation Learning.* CVPR 2021. https://arxiv.org/abs/2011.10566
8. A. Bardes, J. Ponce, Y. LeCun. *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning.* ICLR 2022. https://arxiv.org/abs/2105.04906
9. Q. Garrido, R. Balestriero, L. Najman, Y. LeCun. *RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank.* ICML 2023. https://arxiv.org/abs/2210.02885
10. Y. Tian, X. Chen, S. Ganguli. *Understanding Self-Supervised Learning Dynamics without Contrastive Pairs.* ICML 2021. https://arxiv.org/abs/2102.06810
11. P.-T. de Boer, D. P. Kroese, S. Mannor, R. Y. Rubinstein. *A Tutorial on the Cross-Entropy Method.* Annals of Operations Research 134, 2005. https://doi.org/10.1007/s10479-005-5724-z
12. K. Chua, R. Calandra, R. McAllister, S. Levine. *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models.* NeurIPS 2018. https://arxiv.org/abs/1805.12114
13. K. Hartikainen, X. Geng, T. Haarnoja, S. Levine. *Dynamical Distance Learning for Semi-Supervised and Unsupervised Skill Discovery.* ICLR 2020. https://arxiv.org/abs/1907.08225
14. B. Eysenbach, T. Zhang, R. Salakhutdinov, S. Levine. *Contrastive Learning as Goal-Conditioned Reinforcement Learning.* NeurIPS 2022. https://arxiv.org/abs/2206.07568
15. K. He, X. Chen, S. Xie, Y. Li, P. Dollár, R. Girshick. *Masked Autoencoders Are Scalable Vision Learners.* CVPR 2022. https://arxiv.org/abs/2111.06377
16. A. Baevski, W.-N. Hsu, Q. Xu, A. Babu, J. Gu, M. Auli. *data2vec: A General Framework for Self-supervised Learning in Speech, Vision and Language.* ICML 2022. https://arxiv.org/abs/2202.03555
17. M. Caron, H. Touvron, I. Misra, H. Jégou, J. Mairal, P. Bojanowski, A. Joulin. *Emerging Properties in Self-Supervised Vision Transformers.* ICCV 2021. https://arxiv.org/abs/2104.14294
18. J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864, 2021. https://arxiv.org/abs/2104.09864
19. A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, N. Houlsby. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021. https://arxiv.org/abs/2010.11929
20. D. Ha, J. Schmidhuber. *World Models.* arXiv:1803.10122, 2018. https://arxiv.org/abs/1803.10122
21. D. Hafner, T. Lillicrap, J. Ba, M. Norouzi. *Dream to Control: Learning Behaviors by Latent Imagination.* ICLR 2020. https://arxiv.org/abs/1912.01603
22. T. Wang, A. Torralba, P. Isola, A. Zhang. *Optimal Goal-Reaching Reinforcement Learning via Quasimetric Learning.* ICML 2023. https://arxiv.org/abs/2304.01203
