# Module 7: JEPA World Models

*Part of [nano-everything](../../README.md), module 7. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You build I-JEPA, V-JEPA and an action-conditioned latent world model from the base
Transformer's blocks, train them on a tiny deterministic pixel environment (about 25
minutes on one GPU), and verify every claim against exact oracles. Module 8
(`modules/08_decision/README.md`) consumes the checkpoint you produce here.

---

## 0. Why a researcher should build this

Generative pretraining predicts *pixels* (or tokens). JEPA (LeCun 2022; I-JEPA, Assran
et al. 2023; V-JEPA, Bardes et al. 2024; V-JEPA 2, 2025) predicts the *representation* of
missing content from the representation of visible content, and argues that this is the
right objective for perception and planning: a model should not spend capacity on the
exact texture of a wall, only on the fact that there is a wall there. The three ideas
that make it work, and that this tutorial makes you implement and test, are:

| Idea | What it buys | Where it bites in research |
|---|---|---|
| Latent targets with a **stop-gradient** and an **EMA target encoder** | a learnable objective that does not collapse | the BYOL / DINO / data2vec / JEPA family of self-supervised methods; why "just predict embeddings" without a stop-gradient gives constant outputs |
| **Multi-block masking** with a **narrow predictor** that sees positions, not content | semantic rather than low-level prediction | the single most important hyper-parameter block in I-JEPA; also what makes MAE-style pixel reconstruction different |
| **Action-conditioned latent prediction** (V-JEPA 2-AC, DINO-WM) | a world model you can plan in without a decoder | model-based RL and robot planning where pixel rollouts blur |

The environment is deliberately tiny: a 64x64 grid world with one agent block and fixed
walls (`nano_everything/core/blockworld.py`). Deterministic dynamics mean every test has an
exact answer: BFS gives optimal plans, the renderer gives true future frames, and the
agent's position is recoverable from any image. You will see the usual self-supervised
pathologies (collapse, rank decay, compounding rollout error) in minutes rather than
days, which is the point.

**What you will not build.** Large-scale video pretraining, attentive probes on
real datasets, or the robot-arm planning of V-JEPA 2-AC. The mechanisms are the papers'
at small scale, with the simplifications listed row by row in Appendix A; the one place
where the main path uses a *different* mechanism from the named system, the single-step
action predictor of §5, is called out there and fixed by the optional §5b.

---

## 1. Setup

```
nano_everything/core/blockworld.py        ← shared environment (read it; do not modify it)
nano_everything/jepa/skeleton.py     ← you implement this (docstrings are the spec; regenerate with modules/07_jepa/make_skeleton.py)
nano_everything/jepa/reference.py    ← full solution; peek only after a section passes
nano_everything/jepa/train.py        ← train / eval CLI (works with either implementation)
modules/07_jepa/test_jepa.py                ← the grader
nano_everything/jepa/play.py         ← play with the trained world model (plan / dream; see "Try it")
modules/07_jepa/results.md              ← what the reference run produced (numbers + figures)
```

Run the grader against your implementation:

```bash
JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k patchify   # one section (§1)
JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q               # everything (CPU, < 30 s)
JEPA_IMPL=reference python -m pytest modules/07_jepa/test_jepa.py -q              # sanity: tests pass on the solution
```

Every Problem box below gives the `-k` filter that selects exactly that section's tests
(and nothing from other sections), so you can work through them in order.

Train and evaluate (one GPU, about 25 minutes for the full configuration):

```bash
JEPA_IMPL=skeleton python -m nano_everything.jepa.train all --smoke --out /tmp/jepa_smoke   # 2 min
JEPA_IMPL=skeleton python -m nano_everything.jepa.train all   # ~25 min; writes data/jepa/runs/full and data/jepa/ckpt/world_model.pt
JEPA_IMPL=skeleton python -m nano_everything.jepa.train block_causal   # optional §5b, ~13 min after `all`; data/jepa/runs/block_causal
```

**Building blocks you reuse.** `Linear`, `RMSNorm`, `SwiGLU`, `RotaryPositionalEmbedding`
and `scaled_dot_product_attention` from `nano_everything/core/modules.py`. A ViT needs
*bidirectional* attention, so the skeleton provides `BiAttention`/`BiBlock` and asks you
to implement their forward passes.

---

## §1 Why latent prediction: the pixel-autoencoder baseline

**Background.** An autoencoder trained with pixel MSE must encode everything needed to
redraw the image, including what is irrelevant for acting. JEPA's claim is that
predicting in representation space lets the encoder discard unpredictable or irrelevant
detail. On BlockWorld the two will look similar on the easy probe, and that is itself a
lesson: the difference shows up in *dynamics*, not in static decoding.

**Spec.** `patchify` / `unpatchify` map `(B, 3, 64, 64)` images to `(B, 64, 192)` patch
vectors in [-1, 1] in row-major grid order; `grid_positions()` gives `(row, col)` per
patch. `PixelAutoencoder` (provided) is a `ViTEncoder` plus a linear decoder with MSE loss.

> **Problem (patches): 1 point**
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k patchify
> ```

**Notice.** Patch size equals the grid cell size, so a patch is a single symbol:
background, wall, agent or goal. That makes BlockWorld a *discrete* world rendered as
pixels, and it is why the latent rank in §3 is legitimately small.

---

## §2 I-JEPA

**Background.** I-JEPA has three networks. A **context encoder** sees a large block of
visible patches. A **target encoder**, an exponential moving average of the context
encoder, sees the *whole* image and produces targets that receive no gradient. A
**predictor**, narrower than the encoder, receives the context latents plus one learned
*mask token per target position*, with the target's position encoding, and must output
the target encoder's latent there. Several target blocks (default 4) are sampled per
image; they are removed from the context so nothing can be copied.

The section is graded in three parts, in the order you need them: the encoder and its
positions, the masks, then the predictor and the loss.

### §2a Positions and the bidirectional encoder

**Spec.**

- `MultiAxisRoPE.forward(x, positions)`: split `d_head` into one chunk per axis and apply
  the base model's 1D RoPE per chunk with that axis's coordinate. Images use `(row, col)`;
  video adds `t`. With one axis it must equal the base class exactly, and dot products
  must depend only on per-axis relative offsets.
- `BiAttention.forward`, `BiBlock.forward`: standard pre-norm block without a causal mask.
- `ViTEncoder.forward(patches, idx=None)`: when `idx` is given, embed and attend over only
  those patches, with RoPE positions `positions[idx]`. Geometry is preserved, content of
  hidden patches is not present at all.

> **Problem (positions): 2 points**
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k "rope or encoder"
> ```

### §2b Multi-block masks

**Spec.** `sample_masks(rng, spec)`: sample `num_targets` target rectangles (scale and
aspect ratio drawn from `MaskSpec`), then *one* context rectangle (scale 0.85 to 1.0 of
the image, aspect 1) and subtract the union of the targets from it; resample the context
if fewer than `min_context` patches remain. The procedure, the four targets, the aspect
range 0.75 to 1.5 and the context scale are I-JEPA's (`src/masks/multiblock.py`); the
target scale is not: I-JEPA draws each target at 0.15 to 0.2 of the image, which on an
8 x 8 grid would be 10 to 13 patches per block and four of them would cover most of the
frame, so `MaskSpec` uses 0.06 to 0.15 (2 x 2 to 3 x 3 patches). Same mechanism, smaller
blocks for a smaller grid. The context is a sampled block minus the
targets, not "every patch that is not a target": the test checks that some draws leave
patches that are in neither set. One mask pair per batch; sorted long tensors.

> **Problem (masks): 1 point**
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k block_mask
> ```

### §2c Predictor, EMA target encoder, loss

**Spec.**

- `Predictor.forward(ctx_latents, ctx_idx, tgt_idx)`: project to `d_pred` with `inp`,
  append one `mask_token` per target position, run the blocks over `[context; targets]`
  with RoPE at each token's grid position, keep the *target* slice (the last `len(tgt_idx)`
  tokens), apply `ln` and project back with `out`.
- `ema_momentum(step, total)`: linear 0.996 to 1.0, reaching 1.0 exactly at step
  `total - 1`. `ema_update(target, online, m)`: in-place `θ_t ← m θ_t + (1 - m) θ_o`.
- `IJEPA.loss(patches, ctx_idx, tgt_list, use_stopgrad=True)`: targets from the target
  encoder under `torch.no_grad()`, per-token LayerNorm without affine (as in I-JEPA's
  `train.py`), smooth-L1 on the target positions averaged over blocks. The regression loss
  is the one knob here that is not a paper's: I-JEPA uses L2, V-JEPA switched to L1;
  smooth-L1 is a compromise between the two and either paper loss works on BlockWorld.
  `IJEPA.ema_step(m)`. `use_stopgrad=False` is the §3 ablation (targets from the online
  encoder *with* gradients).

> **Problem (predictor-loss): 2 points**
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k "predictor or ema or ijepa_loss"
> ```

**Notice.** Three design choices carry the method, and each has a test that a plausible
wrong implementation fails.

1. *The predictor knows where, not what.* The only information about a target is its
   position encoding on the mask token. `test_predictor_output_depends_on_target_position`
   checks that moving the target changes the prediction, and
   `test_predictor_with_no_layers_returns_mask_token_at_target_slice` pins the contract
   with `num_layers=0`: the output is `out(ln(mask_token))` at every target, unchanged
   when the context changes and changed when the mask token changes. Returning the
   context slice instead of the target slice (an easy off-by-one in the concatenation)
   fails it. Give the predictor the target's content and the task is trivial; give it no
   position and it cannot be solved.
2. *Context is a set, not a sequence.* `test_vit_encoder_subset_matches_full_when_all_indices`
   checks that permuting the visible indices permutes the outputs and nothing else. RoPE on
   absolute grid coordinates is what makes this true; a learned 1D positional embedding
   over the *compacted* visible tokens would break it.
3. *Targets are normalized, and the stop-gradient is real.* The per-token LayerNorm on
   targets removes the trivial solution of shrinking all latents toward zero, which
   smooth-L1 would otherwise reward. `test_ijepa_loss_normalizes_targets_and_stops_their_gradient`
   multiplies the target encoder's final-norm gain by 3 and requires the loss not to move;
   it then makes the target parameters trainable and requires that `backward()` still
   leaves them without gradients. The second half matters because the constructor already
   freezes the target encoder: an implementation that forgot `no_grad` would pass a
   naive "target params have no grad" check and silently build a graph through the target
   encoder every step.

---

## §3 Collapse diagnostics

**Background.** Any objective that asks one network to predict another's output has a
trivial minimizer: both output a constant. BYOL and JEPA avoid it with a stop-gradient on
the target *and* an EMA (momentum) target encoder; SimSiam showed that the stop-gradient
plus a predictor is enough on its own, with no momentum encoder at all. Nobody fully
agrees on why either recipe works. You will not settle that here, but you will *measure*
it. Two diagnostics
are standard: per-dimension variance of the embeddings (VICReg's variance term), and
RankMe, the exponential of the entropy of the normalized singular values, which reads as
an effective rank between 1 and `min(N, D)`.

**Spec.** `per_dim_variance(z)`, `effective_rank(z)` (no centering: a representation
collapsed to one point must read as rank 1).

> **Problem (collapse): 2 points**
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k collapse
> ```
> `test_without_stopgrad_the_latents_collapse` trains two tiny I-JEPAs for 120 steps on
> CPU, one with stop-gradient and EMA and one with targets taken from the online encoder
> *with* gradients, and requires the latter's variance to fall below a fifth of the former's.

**Notice.** Look at `pretrain_rank.png` in the results. The effective rank of a healthy
run on BlockWorld sits in the low single digits, far below `d_model`. That is not
collapse. A patch takes one of four values and position lives in the token index, so the
*intrinsic* dimensionality is tiny. RankMe measures how much of the embedding space is
used, not how much information is present; read it against what the data could support,
and prefer a probe (§6) for the information question. Reading rank in isolation is a
common way to misdiagnose a representation.

---

## §4 V-JEPA

**Background.** V-JEPA is I-JEPA over spatio-temporal **tubelets** (2 frames x 8 x 8
pixels here) with a **tube mask**: the spatial mask is sampled once and extended through
time, so the predictor cannot recover a masked patch by looking at the adjacent frame.
Positions become `(t, row, col)` and RoPE gains a third axis.

**Spec.** `tubelets(clips, t_patch)`, `video_positions(num_t)` (provided), and
`sample_tube_masks(rng, num_t)`: call `sample_masks` once and offset every index by
`t * grid * grid` for each time step, so the *same* spatial cells are hidden in every
frame. `VJEPA` (provided) wires them into the I-JEPA class with a 3-axis RoPE.

> **Problem (vjepa): 1 point**
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k vjepa
> ```
> `test_vjepa_tube_masks_extend_the_spatial_mask_through_time` checks that the visible and
> the target cells are identical across the two time steps; sampling a fresh mask per frame
> fails it.

**Notice.** Why insist on tubes? With per-frame masks a hidden patch at time `t` is
usually visible at `t ± 1`, and on this environment the two frames are identical in 62
of 64 cells, so the predictor could solve the task by copying the neighbouring frame's
latent without learning anything about motion. V-JEPA (Bardes et al. 2024) ablates the
masking strategy and reports that masks which do not span the clip in time make the task
too easy and hurt downstream accuracy, which is why their masks are spatial blocks
extended over the full clip. This tutorial does not ablate it (the
video stage is a diagnostic, not the encoder the world model uses), so take the claim
from the paper and the construction from the test, not from a number here.

---

## §5 The action-conditioned world model

**Background.** V-JEPA 2-AC (V-JEPA 2 paper, §5) and DINO-WM (Zhou et al. 2024) freeze a
pretrained encoder and train a predictor of *latent* dynamics, then plan in latent space
without ever decoding to pixels. What the real predictors look like:

- **V-JEPA 2-AC** runs a transformer over a *sequence* of frames. Each frame contributes
  its patch latents plus one **action token** and one **proprioception token** (end-effector
  state), embedded by linear layers; attention is **block-causal**: a frame's tokens attend to
  every token of that frame and of earlier frames, never to later ones. The predictor outputs
  the next frame's latents at every position and is trained on frozen V-JEPA 2 features with
  an L1 **teacher-forcing loss** (true history) plus an L1 **rollout loss** in which its own
  predictions are fed back for a few steps. That rollout loss is what makes the predictor
  usable over a planning horizon.
- **DINO-WM** runs a frame-causal ViT over a short history of frozen DINOv2 patch features;
  the action (and proprio) embedding is **concatenated to every patch feature** rather than
  given its own token, and the loss is MSE on the next frame's features.

**What this section builds is the simplest version of that: a single-step predictor.**
`ActionPredictor` sees one frame and one action and predicts the next frame; there is no
history and no sequence, so there is nothing to make block-causal. It is the right first
model (it exposes the identity trap below with the least machinery, and it is what Module
8 plans with), but do not read it as the papers' layout. The faithful layout, per-frame
action tokens under a block-causal mask with a teacher-forced + rollout loss, is the
optional §5b, which also reports how the two compare. The question that decides whether
either model is usable for planning is how fast free-running error compounds compared to
teacher forcing.

**Spec.** `ActionPredictor.forward(z, actions)`: prepend an action-embedding token to the
64 patch latents, run bidirectional blocks with 2D RoPE (the action token gets an unused
position), drop the action token, add a residual from `z`, RMSNorm. `rollout(z0, actions)`
feeds predictions back: step `t` conditions on the prediction at `t - 1`, never on `z0`
again. `PixelDynamics` (provided) is the same network predicting patch pixels, for
comparison. `normalized_delta_loss(pred, target, prev)` is the training objective
(`jepa/train.py` imports it from your implementation): the per-token squared error
summed over features, averaged over the batch, divided by the same quantity for the true
change `target - prev` (floored at `1e-6`). Predicting "nothing changes" therefore scores
exactly 1, a perfect prediction 0, and the value is invariant to the latent scale.
**This loss is repo-specific**: V-JEPA 2-AC trains with plain L1 and DINO-WM with plain
MSE, and neither normalises by the size of the change; the Notice explains why BlockWorld
needs it. `jepa/train.py` applies it over `--unroll` free-running steps.

> **Problem (dynamics): 2 points**
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k "dynamics or normalized_delta"
> ```
> `test_dynamics_rollout_feeds_predictions_back` checks
> `rollout[:, 1] == dyn(rollout[:, 0], a[:, 1])` (a rollout that conditions every step on
> `z0` fails); `test_normalized_delta_loss_is_O1_on_identity` checks the identity scores
> exactly 1 (plain MSE scores 0.003 on the same tensors).

**Notice.** This section contains the one real failure of the reference run, kept on
purpose. With plain smooth-L1 on all tokens the predictor trained to a loss of 4e-4 and
looked converged, yet its one-step position accuracy was 0.43, which is the fraction of
transitions where the agent does not move (STAY, or walking into a wall). Only about 2%
of tokens change per step, so the identity map plus a residual is a near-perfect minimiser
and the gradient on what actually moves is buried. Dividing the loss by the mean squared
change in the batch makes the objective O(1) exactly on the moving tokens: one-step
accuracy went to 0.99 with no other change, and to 1.00 at 6k steps. The papers never
needed this because natural video moves: a robot arm changes a large fraction of the
patches between frames, so plain L1 or MSE already puts its gradient on the motion. The
trap is a property of the *data*, and the normaliser is a fix for this data, not a JEPA
ingredient. The obvious next trick, unrolling the predictor on its own outputs for
`--unroll` steps during training, did *not* help here: at 3k steps with 2 or 3 unroll
steps the model stayed in the identity trap (loss near 0.8, accuracy 0.42), and at 6k
steps with 3 unroll steps it escaped but decoded worse at every horizon than the one-step
model (0.60 vs 0.97 at 8 steps). The normalised error on later steps is dominated by the
model's own early mistakes, so unrolling is a fine-tuning move, not a from-scratch
recipe; the default is `--unroll 1`. In large world models the same pathology hides
behind good-looking loss curves; the test that catches it is always a *decoded* quantity,
never the loss.

### §5b (optional) The block-causal predictor with a rollout loss

**Background.** This is V-JEPA 2-AC's predictor layout at BlockWorld scale, minus the
proprioception token (the environment has no proprioceptive state). Instead of one frame
and one action, the predictor reads `K` consecutive latent frames `z_0..z_{K-1}` with their
actions `a_0..a_{K-1}` as one token sequence, `[a_0 ; z_0 patches ; a_1 ; z_1 patches ; ...]`,
and outputs a prediction of `z_{t+1}` at every frame `t`. Two things make it a sequence
model rather than `K` copies of §5: the **block-causal mask** (frame `t` attends to frames
`<= t`, with full attention inside a frame so a patch sees its whole frame and the
frame's action token) and the **rollout loss**, which feeds the model's own predictions
back as the history for the next step and trains through the unroll. Teacher forcing
alone teaches one-step prediction from a true history; the rollout term teaches the model
to live with its own mistakes, which is what a planner asks of it.

**Spec.**

- `block_causal_mask(num_frames, tokens_per_frame)`: `(L, L)` bool, `True` where
  `frame(key) <= frame(query)`; frames are contiguous blocks of `tokens_per_frame` tokens.
- `BiAttention.forward` / `BiBlock.forward` take an optional `mask` (`None` = bidirectional)
  and pass it to `scaled_dot_product_attention`.
- `BlockCausalPredictor.forward(z (B, K, N, D), actions (B, K)) -> (B, K, N, D)`: project to
  the predictor's own width `d_pred` (`inp`), prepend one action-embedding token per frame,
  flatten the frames into one sequence, run the blocks with 3D RoPE on `(frame, row, col)`
  (action token at `(t, 8, 8)`) and the block-causal mask, drop the action slots, project
  back (`out`) and return `ln(out + z)` with the residual from the *same* frame. `K` may be
  anything up to `window`.
- `BlockCausalPredictor.rollout(z0 (B, N, D), actions (B, H)) -> (B, H, N, D)`: keep a
  history that starts at `[z0]`; at step `t` run `forward` on the last `window` frames of
  the history and the matching actions, keep the *last* frame's prediction, append it.
- `cem_plan(..., rollout=model.rollout)`: with the hook set, the planner rolls every
  sampled sequence out with one call instead of `horizon` calls of `predict(z, a)`, so a
  history-dependent predictor can be planned with.

`python -m nano_everything.jepa.train block_causal` trains it on the frozen encoder of a
finished `all` run with `--bc-frames 4` frames, a teacher-forced loss over all four
predictions plus a four-step rollout loss, `--bc-loss l1` as in the paper or
`normalized_delta` from §5, and reports free-running decoded accuracy and CEM success side
by side with the §5 predictor from the same run. The checkpoint goes to
`data/jepa/ckpt/block_causal_<loss>.pt` (`load_block_causal_predictor`), separate from
`world_model.pt`, so Module 8 is unaffected.

> **Problem (block_causal, optional): 1 point**
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k block_causal
> ```
> `test_block_causal_mask_limits_attention_to_past_frames` perturbs one frame at a time:
> changing frame 2 must leave the predictions at frames 0 and 1 bit-identical (no mask, or
> a mask with `<` instead of `<=`, fails), changing frame 0 must move frame 1 (history
> flows forward), and changing patch 60 of frame 1 must move patch 5 of frame 1 (a
> token-level causal mask fails). `test_block_causal_rollout_feeds_predictions_back`
> rebuilds each rollout step by hand, including the step where `z0` has slid out of the
> window, and checks the planner hook.

**What it buys, measured.** Same frozen encoder, 6000 steps, batch 128, 4 frames, 4-step
rollout loss, 1.03M parameters, about 11 minutes on one GPU per variant; the single-step
§5 predictor from the same run is the baseline. Free-running decoded position accuracy on
200 held-out 8-step trajectories, and CEM success (final-state L2, 100 start/goal pairs):

| predictor | loss | horizon 1 | 2 | 4 | 6 | 8 | CEM success |
|---|---|---|---|---|---|---|---|
| single-step (§5) | normalized delta | 1.00 | 1.00 | 0.96 | 0.89 | 0.78 | 0.74 |
| block-causal + rollout (§5b) | L1 (V-JEPA 2-AC) | 0.39 | 0.27 | 0.13 | 0.08 | 0.06 | 0.03 |
| block-causal + rollout (§5b) | normalized delta | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.77 |

![block-causal vs single-step rollouts](results/block_causal_rollout_normalized_delta.png)

Two lessons, one per row. The L1 row is the §5 identity trap again, now with the paper's
full recipe: teacher forcing *and* a four-step rollout loss, and the model still predicts
"nothing moves" (0.39 is the no-op rate; its teacher-forced accuracy sits at 0.35 to 0.47
at every horizon). A rollout loss cannot rescue a model whose gradient never finds the
moving tokens, which confirms that the trap is the data's sparsity of change, not the
single-step layout. The last row is what the layout buys once the loss sees the motion:
with history and a rollout term the model no longer drifts at all over 8 free-running
steps, where the single-step predictor has lost 22 % of its rollouts, and its latent error
stays flat (3e-4) instead of growing fourfold. Planning gains less (0.74 to 0.77), because
distance-6 goals are limited by the cost's geometry (§6 Notice), not by the world model.
`modules/07_jepa/results.md` has the full tables.



## §6 Evaluation against exact oracles

**Background.** Self-supervised papers evaluate with linear probes, which on this
environment are too easy to discriminate methods (raw pixels pass too). So the
evaluation leans on the dynamics: decoded position accuracy of free-running rollouts
versus horizon, against teacher forcing and against the pixel-space model, and planning
with the cross-entropy method in latent space. Planning needs a *cost*, and the cost's
geometry turns out to matter as much as the world model.

**Spec.**

- `PositionProbe.fit / predict / accuracy`: a token-level ridge classifier "is this
  token the agent's cell", decoded by argmax over tokens. (A probe on the flattened
  `64 x 128` vector fitted on a few hundred frames is exact on true latents and useless
  on predicted ones; the per-token probe is robust to small latent noise.)
- `TemporalDistance`: a head trained only on random-policy trajectories to classify how
  many steps separate two latents (same-episode pairs labelled by their gap, cross-episode
  pairs labelled "far"); `distance(za, zb)` returns the expected gap. Its input is
  `[a, b, 10 * (a - b)]`: without the amplified difference feature it trains to chance.
- Costs for planning: `final_l2_cost`, `min_l2_cost` (closest approach along the imagined
  trajectory), `temporal_distance_cost(head)`.
- `cem_plan(predict, z0, z_goal, horizon, ..., cost_fn)`: per-step categoricals (uniform
  init), batched latent rollouts of `pop` sampled sequences, score by `-cost_fn`, refit
  each step's categorical to the one-hot frequencies of the `elite` best with a floor
  (`0.9 * freq + 0.1 / num_actions`), return the best sequence seen.
- `oracle_world_model(env)` (provided) gives a perfect encode/predict pair so probe and
  planner can be tested with no training at all.

> **Problem (evaluation): 3 points**
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k "probe or cem or temporal"
> ```
> `test_cem_refits_the_action_distribution_on_a_needle_cost` is the test of the refit
> itself: a Hamming cost to one target sequence among 5^6 = 15625 candidates, 8 iterations
> of 64 samples. CEM must return the exact sequence for three seeds; random shooting with
> the same 512 samples hits it with probability about 3 % per seed, so skipping the refit
> fails. `test_cem_cost_geometry_with_oracle_world_model` then runs CEM with a perfect
> world model under two costs on goals 3 to 6 steps away: an oracle steps-to-go cost must
> succeed on at least 90 % of them; final-state L2 on one-hot latents must succeed on at
> least half, beat random actions, and never beat the monotone cost. (With the oracle it
> scores 7 to 11 of 12 depending on the seed: a flat cost is a haystack search, not a
> failure, when the world model is exact. §6's Notice is about what happens with the
> *learned* one.)

**Notice.** Two things, both about *what you measure*.

1. The probe reports 100% for JEPA, the pixel autoencoder and raw pixels alike. On this
   environment a linear probe cannot discriminate representations, and that is the usual
   situation whenever the probed quantity is linearly present in the input. The curve
   that does separate models is `rollout_accuracy.png`: how many imagined steps still
   decode to the right cell.
2. Latent L2 to the goal is nearly flat in BFS distance (correlation 0.26 in the
   reference run): the agent at distance 1 and at distance 7 both differ from the goal
   frame by "two tokens are different". The author of this handout therefore predicted
   that final-state L2 would be a needle-in-a-haystack cost and that a learned
   temporal-distance head (the standard goal-conditioned-RL answer) would be needed.
   The prediction was wrong, and the reason is worth more than the fix: with the broken
   identity-trap world model, L2 planning scored 0.03; with the fixed one it scores 0.76
   (random 0.02), above 0.9 for goals up to 4 steps away. CEM with a population of 512
   and 6 refits *is* a good haystack search when the world model is exact, because an
   exact hit has cost 0 and everything else does not. The temporal-distance head is
   monotone in BFS distance (correlation 0.50) but saturates after about 4 steps and
   inherits random-walk label noise, and plans with it score only 0.35. All three costs
   fail at distance 6 (the planning horizon), where the search needs the one exact
   sequence. Compare the curves in `cem_success.png`. Lesson: when a planner fails, test
   the world model and the cost *separately*, each against an oracle, before replacing
   either. Module 8 (`modules/08_decision/README.md`) builds on this.

---

## §7 The world-model interface

**Spec.** `WorldModel` (constructor, `encode`, `predict`, `rollout` provided) wraps a
frozen encoder and the predictor. You write the two halves of the checkpoint contract
that Module 8 reads:

- `WorldModel.save(path)`: create the parent directory if needed and `torch.save` a plain
  dict with exactly the keys `"config"` (`asdict(self.cfg)`), `"encoder"` and `"dynamics"`
  (the two `state_dict()`s). No pickled modules: the file must load into a model built
  from the config alone, from a process that has never imported your class.
- `load_world_model(path)`: `torch.load(..., map_location="cpu", weights_only=False)`,
  rebuild `WorldModelConfig(**ck["config"])`, a `ViTEncoder(cfg.d_model, cfg.num_layers,
  cfg.num_heads)` and an `ActionPredictor(cfg.d_model, cfg.dyn_layers, cfg.num_heads)`,
  load both state dicts and return `WorldModel(cfg, enc, dyn).eval()`.

The training script writes `data/jepa/ckpt/world_model.pt`. Latents are `(B, 64, 128)`;
actions are integers 0..4 as in `BlockWorld`. The config's `extra` dict records the run
directory and the path of the trained `TemporalDistance` head (`temporal_distance.pt`,
loadable with `TemporalDistance(128, max_gap=8).load_state_dict(...)`) for planners that
want a monotone cost.

> **Problem (interface): 1 point**
> ```bash
> JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q -k save_load
> ```
> The round-trip test saves into a directory that does not exist yet, inspects the file's
> keys, reloads it and compares `encode` / `predict`, then loads a checkpoint written by
> hand in the contract format. `jepa/play.py` and Module 8 load the released checkpoint
> with the reference's `load_world_model`, so your `save` must produce exactly this layout.

---

## Try it: play with the trained world model

The released checkpoint is `data/jepa/ckpt/world_model.pt` (6 MB), which is where
`bash scripts/download_checkpoints.sh` puts it and where `jepa/play.py` looks by default,
so the commands below run with no path flags (`python -m nano_everything.jepa.train all`
regenerates it from scratch; `--ckpt` points at any other). `jepa/play.py` loads it, fits
a position probe on the fly from 512 rendered frames (seconds, no training) and uses it to
*decode* imagined latents back into pictures. Every run starts by printing the 8 x 8 grid
as text (`#` wall, `S` start, `G` goal) so `row,col` cells can be read off it, and a wall
picked by mistake is rejected with the same map. Outputs (strip PNG + GIF) go to
`data/jepa/play/` (`--outdir` to change); `--help` lists every flag.

**Plan.** CEM in latent space from a start to a goal, printed against the BFS optimum,
executed open-loop in the real environment; the strip and GIF show the imagined rollout
(top) above the true one (bottom):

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

The GIF plays the same rollout one step at a time (imagined above, true below):

![plan gif](results/play/plan_70_to_42.gif)

`--random --seed N` draws a start/goal pair 2..6 steps apart; `--cost min_l2`, `--horizon`,
`--pop`, `--iters` expose the planner. A goal farther than `--horizon` steps prints a
warning up front, since no plan of that length can reach it. Distance-6 goals usually fail
(see §6).

**Dream.** No planning: type an action string and compare the world model's imagination
with the truth, step by step; in the strip, every imagined frame that disagrees with the
truth gets a red border and a MISMATCH label. The run below is kept because it shows a real
model error at step 4 (the predictor misses the move from (6,2) to (5,2), and every later
frame inherits it):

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

Actions can be names (`stay,up,down,left,right`) or digits `0..4`. Things worth trying:
walk into a wall and see whether the model knows it is solid; dream the same action
string from several starts and find the cells where the model is wrong (they cluster
around the wall pieces); run `--random` ten times and compare the hit rate with the §6
table.

**Six plans at once.** `modules/07_jepa/make_showcase.py` does that hit-rate check for you:
60 random start/goal pairs, ten per BFS distance 1..6, planned with the §6 settings and
executed in the exact simulator; it keeps one success per distance whose imagined rollout
matches the truth at every step, and `results/showcase.md` lists the success rate by
distance and the failures it did not keep. Amber marks the input (start and goal), green
the executed plan, imagined state on the left of each pair, the simulator on the right:

![showcase](results/showcase_gallery.gif)

## Appendix A: how this maps to the real systems

Systems named: **I-JEPA** (Assran et al., CVPR 2023; code `facebookresearch/ijepa`),
**V-JEPA** (Bardes et al., 2024; code `facebookresearch/jepa`), **V-JEPA 2 / V-JEPA 2-AC**
(Assran et al., 2025; code `facebookresearch/vjepa2`; the action-conditioned model is §5
of the paper), **DINO-WM** (Zhou et al., 2024). Verdicts: SAME = the mechanism, only
smaller; SIMPLIFIED = same mechanism with a real-system detail dropped (named);
DIVERGENT = a different mechanism from the named system; OMITTED = no counterpart here.

| Component | Here | Real system | Verdict |
|---|---|---|---|
| Data / environment | 64 x 64 renders of an 8 x 8 deterministic grid world, random-policy trajectories (`blockworld.py`) | I-JEPA: ImageNet-1k; V-JEPA: VideoMix2M (2M videos); V-JEPA 2: 1M+ hours of video, then 62 h of unlabeled Droid robot video for 2-AC; DINO-WM: offline trajectories from simulated manipulation / navigation suites | SIMPLIFIED (toy, exact oracles instead of scale) |
| Patchify and positions (§1, §2a) | 8 px patches = one grid cell; `MultiAxisRoPE`, 2D `(row, col)` for images, 3D `(t, row, col)` for video | I-JEPA / V-JEPA: 16 px patches (V-JEPA 2 x 16 x 16 tubelets), fixed sin-cos absolute positions; V-JEPA 2: 3D RoPE | SAME as V-JEPA 2 (RoPE); I-JEPA and V-JEPA use absolute sin-cos |
| Masking (§2b) | 4 target blocks, scale 0.06 to 0.15, aspect 0.75 to 1.5; one context block, scale 0.85 to 1.0, minus the targets (`sample_masks`) | I-JEPA `src/masks/multiblock.py`: 4 targets at scale 0.15 to 0.2, same aspect range, same context rule | SIMPLIFIED (smaller target scale for an 8 x 8 grid; procedure identical) |
| Encoder (§2a) | `ViTEncoder`: pre-norm blocks from `modules.py` (RMSNorm, SwiGLU, bidirectional attention), d 128, 4 layers | ViT-B/L/H (I-JEPA), ViT-L/H (V-JEPA), ViT-g (V-JEPA 2) with LayerNorm + GELU MLP blocks; context encoder sees only visible patches, as here | SAME up to block flavour and scale |
| EMA target encoder and target normalisation (§2c) | `ema_momentum`: linear 0.996 to 1.0 over training; targets `F.layer_norm`-ed per token under `no_grad` | I-JEPA: EMA 0.996 to 1.0 linear, `F.layer_norm` on targets (`train.py`); V-JEPA, V-JEPA 2 same recipe | SAME |
| Predictor (§2c) | `Predictor`: narrow (d 64 vs encoder 128), learned mask token per target position, RoPE at the target's position, keep the target slice | I-JEPA `VisionTransformerPredictor`: width 384 regardless of encoder size, mask tokens + target position embeddings, 6 to 12 layers | SAME |
| Objective (§2c) | smooth-L1 between predicted and layer-normed target latents, averaged over target blocks | I-JEPA: L2; V-JEPA and V-JEPA 2: L1 | SIMPLIFIED (a compromise loss; either paper loss works here) |
| Collapse diagnostics (§3) | `per_dim_variance`, `effective_rank` (RankMe), the no-stop-gradient ablation | RankMe (Garrido et al. 2023) and variance are the analysis tools of the JEPA papers; VICReg's variance term; BYOL / SimSiam for the stop-gradient story | SAME (diagnostics, not a training term) |
| V-JEPA tubelets and tube masks (§4) | `tubelets` 2 x 8 x 8, `sample_tube_masks` extend a spatial block through all time steps, 3D RoPE | V-JEPA `src/masks/multiblock3d.py`: 2 x 16 x 16 tubelets, spatial blocks extended over the full clip, short-range and long-range masks | SIMPLIFIED (one mask scale, 4-frame clips) |
| Action-conditioned predictor (§5) | `ActionPredictor`: one frame + one action token, bidirectional, residual from `z_t`; no history | V-JEPA 2-AC (paper §5): 300M-parameter transformer over a frame sequence, one action token and one proprio token per frame, block-causal attention; DINO-WM: frame-causal ViT over a history, action + proprio embedding concatenated to every patch feature | DIVERGENT (single-step conditioning); the faithful layout is §5b |
| Block-causal predictor with rollout loss (§5b, optional) | `BlockCausalPredictor`: per-frame action tokens, `block_causal_mask`, 3D RoPE, teacher-forced + 4-step rollout loss; no proprio token | V-JEPA 2-AC exactly this layout plus a proprioception token, L1 teacher-forcing + L1 rollout loss on frozen V-JEPA 2 features | SAME layout; proprio OMITTED (BlockWorld has no proprioceptive state) |
| Dynamics loss (§5) | `normalized_delta_loss`: MSE divided by the batch's mean squared latent change | V-JEPA 2-AC: plain L1; DINO-WM: plain MSE | DIVERGENT and repo-specific (needed because ~2 % of tokens move per step; §5 Notice) |
| Planning (§6) | `cem_plan`: CEM over categorical action sequences, cost = L2 to the goal latent (or min along the trajectory), open-loop execution | V-JEPA 2-AC: CEM over continuous end-effector deltas, L1 to the goal embedding, receding-horizon replanning; DINO-WM: CEM / MPPI with MSE to the goal feature | SIMPLIFIED (discrete actions, L2 instead of L1, no replanning; the receding-horizon loop is Module 8) |
| Temporal-distance cost (§6) | `TemporalDistance` classifier over frame gaps as an alternative planning cost | not in any of the named systems (Dynamical Distance Learning, Hartikainen et al. 2020; contrastive RL, Eysenbach et al. 2022) | n/a (an added experiment) |
| Evaluation (§6) | per-token linear position probe; decoded rollout accuracy vs horizon against teacher forcing and a pixel model; planning success against BFS | I-JEPA / V-JEPA: linear and attentive probes on ImageNet / Kinetics; V-JEPA 2-AC: real-robot reach / grasp / pick-and-place success; DINO-WM: planning success in simulation | SIMPLIFIED (exact oracles replace benchmarks) |
| Recipe | AdamW, lr 1e-3 cosine, wd 0.05, 6k steps, batch 128, one GPU, ~25 min | AdamW with cosine, wd 0.04 to 0.4, hundreds of thousands of steps, hundreds of GPUs | SAME up to scale |

## Appendix B: extensions

- **Attentive probe** (V-JEPA's evaluation) instead of a linear one; on BlockWorld,
  probe the *goal* location, which is a harder relational target.
- **Stochastic dynamics**: add a randomly moving distractor to the renderer and watch
  the latent predictor learn to ignore what it cannot predict, which pixel models cannot.
- **Quasimetric or contrastive distance heads** (Wang 2023, Eysenbach 2022) instead of
  the classification head here, or train the head on expert trajectories so the labels
  are true shortest paths; measure which lifts the distance-6 planning success.
- **Longer planning horizons** (8 to 10) with the receding-horizon loop from the decision
  tutorial (Module 8).
- **Decoder for visualization only**: train a pixel decoder on frozen latents to *look
  at* imagined rollouts; never backpropagate it into the encoder. This is what DINO-WM
  does to show its plans (`jepa/play.py` instead decodes with the position probe and
  re-renders, which only works because BlockWorld is a two-sprite world).
- **Proprioception token** (V-JEPA 2-AC): give the §5b predictor a second per-frame token
  carrying the agent's `(row, col)`, which is what a robot's end-effector state is, and
  measure whether rollouts stop drifting near walls.
- **Receding-horizon replanning** with the §5b predictor: V-JEPA 2-AC re-plans after every
  executed action; the demo here plans once and executes open-loop.

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 patches | 1 |
| §2a positions | 2 |
| §2b masks | 1 |
| §2c predictor-loss | 2 |
| §3 collapse | 2 |
| §4 vjepa | 1 |
| §5 dynamics | 2 |
| §5b block_causal (optional) | 1 |
| §6 evaluation | 3 |
| §7 interface | 1 |
| **Total** | **15 (+1 optional)** |

Each row is one `-k` filter from the Problem boxes; the ten filters select the 22 tests
in `modules/07_jepa/test_jepa.py` exactly once each.

Full marks: `JEPA_IMPL=skeleton python -m pytest modules/07_jepa/test_jepa.py -q` is green and
`python -m nano_everything.jepa.train all` reproduces the numbers in `modules/07_jepa/results.md`
within noise.
