# JEPA world models on BlockWorld: reference-run results

Companion to `modules/07_jepa/README.md`. Everything here was produced by

```bash
python -m nano_everything.jepa.train all     # writes data/jepa/runs/full and data/jepa/ckpt/world_model.pt
```

(the `dynamics` and `eval` stages were re-run after the §5 and §6 fixes described in the
handout; `pretrain` and `video` artifacts are from the first run). One H200 shared with two
other jobs; peak memory under 6 GB.

| stage | steps | batch | wall time |
|---|---|---|---|
| pretrain (I-JEPA + pixel AE) | 6000 + 6000 | 128 | 776 s |
| video (V-JEPA) | 3000 | 64 clips | 292 s |
| dynamics (latent + pixel dynamics + temporal-distance head) | 6000 + 6000 + 3000 | 128 | 240 s |
| eval (probes, rollouts, 100 planning trials x 3 costs) | | | 140 s |

Model: ViT encoder d_model 128, 4 layers, 4 heads, 8 x 8 patches of 64 x 64 frames (64
tokens); predictor d_pred 64, 2 layers; action-conditioned dynamics 3 layers; AdamW lr 1e-3,
cosine, weight decay 0.05 for the pretraining and video stages and 0.01 for the dynamics
stages. Frames are rendered with the goal marker (`draw_goal=True`).

## §1 to §3: representation learning, no collapse

![pretrain loss](results/pretrain_loss.png) ![rank](results/pretrain_rank.png)

| | step 0 | step 5999 |
|---|---|---|
| I-JEPA stage loss (smooth-L1, as in I-JEPA's code; the paper writes L2) | 0.563 | 0.017 |
| per-dim variance of latents | 0.028 | 0.324 |
| RankMe effective rank (of 128) | 2.87 | 14.30 |
| pixel-AE MSE | 1.19 | < 1e-7 |

The rank dips to 2 around step 700 before the EMA target starts carrying information,
then climbs to 14. The dip is the moment a no-stop-gradient model would have collapsed for
good (`test_without_stopgrad_the_latents_collapse` in `modules/07_jepa/test_jepa.py` reproduces that
in 120 steps).
The pixel autoencoder's bottleneck latent has effective rank 2.9: it memorises the sprite
positions and nothing else, which is enough for a 64 x 64 sprite world.

V-JEPA (tubelets of 2 frames, tube masks, 3D RoPE, d_model 144 / 6 heads so the head
dimension splits into three axes): loss 0.598 to 0.025, variance 0.030 to 0.223, rank 3.5
to 10.6 in 3000 steps. Diagnostic only; the world model below uses the I-JEPA encoder.

## §5: action-conditioned dynamics

![dynamics loss](results/dynamics_loss.png)

Normalised-delta loss (MSE divided by the batch's mean squared latent change; a
repo-specific loss, not V-JEPA 2-AC's L1 or DINO-WM's MSE), one-step training
(`--unroll 1`). The latent predictor ends at 0.137, i.e. its error is 14 % of the
size of a real transition. The loss-variant study that led here (3000 steps each, same
model, free-running decoded accuracy at horizons 1..8):

| dynamics loss | 1-step acc | horizons 1..8 |
|---|---|---|
| smooth-L1 (the §2 regression loss) | 0.42 | identity: equals the no-op rate at every horizon |
| MSE | 0.42 | same |
| MSE weighted toward changed tokens | 0.86 | 0.86 0.55 0.38 0.18 ... |
| normalised delta (adopted) | 0.99 | 0.99 0.95 0.85 0.78 0.67 0.57 0.46 0.41 |
| normalised delta, 6000 steps | 1.00 | 1.00 1.00 1.00 1.00 1.00 1.00 0.97 0.97 |
| normalised delta, 6000 steps, unroll 3 | 0.98 | 0.98 0.95 0.89 0.78 0.72 0.66 0.62 0.60 |
| normalised delta, 3000 steps, unroll 2 or 3 | 0.42 | stuck in the identity trap |

## §5b (optional): block-causal predictor with a rollout loss

`python -m nano_everything.jepa.train block_causal --bc-loss {l1,normalized_delta}`, run after
`all` on the same frozen I-JEPA encoder (`data/jepa/runs/full/ijepa.pt`); writes
`data/jepa/runs/block_causal/` and `data/jepa/ckpt/block_causal_<loss>.pt` (never
`world_model.pt`). `BlockCausalPredictor`: d_pred 144, 6 heads, 3 layers, 1.03M parameters,
window 4 frames, teacher-forced loss over all 4 predictions + 4-step rollout loss, 6000 steps,
batch 128, AdamW lr 1e-3 cosine. Training 655 s (L1) and 644 s (normalized delta) on one
shared H200; eval (rollouts + 100 CEM trials x 2 predictors) about 2 minutes each.

![block-causal rollout, L1](results/block_causal_rollout_l1.png) ![block-causal rollout, normalized delta](results/block_causal_rollout_normalized_delta.png)

Free-running decoded accuracy on the same 200 held-out trajectories as the §6 table, with
the single-step §5 predictor of `runs/full` as the baseline (its numbers are the §6 table's):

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
(normalized delta) 3.1e-4 and flat from horizon 3 on; L1 variant 1.1e-3 (the identity).
Final training losses: L1 variant 0.0078 teacher-forced / 0.0102 rollout (small and useless,
as in §5); normalized-delta variant 0.158 / 0.204.

**Planning** (CEM, final-state L2, population 512, 6 iterations, elite 48, horizon 6; the
same 100 start/goal pairs as §6, both predictors planned with the same generator, so the
single-step number differs slightly from the §6 table's 0.76):

| predictor | success | by BFS distance 1 / 2 / 3 / 4 / 5 / 6 |
|---|---|---|
| single-step (§5) | 0.74 | 0.87 / 1.00 / 0.91 / 0.94 / 0.72 / 0.23 |
| block-causal, L1 | 0.03 | 0.07 / 0.06 / 0.00 / 0.06 / 0.00 / 0.00 |
| block-causal, normalized delta | **0.77** | 1.00 / 1.00 / 1.00 / 0.88 / 0.72 / 0.27 |

Reading: the paper's L1 loss with the paper's teacher-forced + rollout recipe stays in the
identity trap on this data (0.39 is the no-op rate), so the §5 normaliser is a property of
sparse-change data, not something the layout fixes. Given a loss that sees the motion, the
block-causal predictor with a rollout term does not drift at all over 8 free-running steps,
where the single-step model loses 22 % of rollouts; planning improves only at short
distances because distance-6 goals are limited by the cost, not the model (§6).

## §6: evaluation

**Position probe** (per-token ridge classifier, 400 training frames, 200 test frames):
JEPA latents 1.00, pixel-AE latents 1.00, raw pixels 1.00. Not discriminative on this
environment, as the handout warns.

**Rollouts** (200 random trajectories of 8 steps, decoded with the probe; L2 is per element):

![rollout accuracy](results/rollout_accuracy.png)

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

Teacher forcing is perfect; free-running error compounds slowly. The pixel-space model is
*better* at long horizons on this environment: predicting a 3-colour sprite world in pixel
space is easy, and nothing here needs a latent to filter out. The case for latent
prediction is made by the papers' natural-video settings, not by BlockWorld; the point of
the tutorial is to build the machinery and the diagnostics.

**Planning** (CEM: population 512, 6 iterations, elite 48, horizon 6; 100 start/goal pairs
with BFS distance 1..6; a trial succeeds if executing the plan open-loop ends on the goal):

![CEM success](results/cem_success.png)

| cost | success | by BFS distance 1 / 2 / 3 / 4 / 5 / 6 |
|---|---|---|
| final-state latent L2 | **0.76** | 0.93 / 1.00 / 0.91 / 0.94 / 0.78 / 0.23 |
| min latent L2 along trajectory | 0.71 | 0.80 / 0.88 / 1.00 / 0.88 / 0.72 / 0.23 |
| learned temporal distance | 0.35 | 0.47 / 0.18 / 0.36 / 0.41 / 0.28 / 0.41 |
| random actions | 0.02 | |

Correlation with BFS distance over 300 random frame pairs: latent L2 0.26, learned
temporal distance 0.50 (the head's expected gap rises 3.1, 4.7, 6.3, 7.4, 7.8 for BFS
distance 0..4 and saturates after that). Despite the better geometry the head is the
worse planning cost; see §6 Notice in the handout. Distance-6 goals need the single exact
6-action sequence and all costs fail there. The old, identity-trapped dynamics scored 0.03
with the same planner.

A successful plan (distance 4, cost final-state L2), executed in the real environment:

![plan](results/cem_plan.png)

## §7: checkpoint

`data/jepa/ckpt/world_model.pt` (6.1 MB; `$NANO_DATA/jepa/ckpt/world_model.pt` if you moved
the data root). `load_world_model(path)` returns a
`WorldModel` with `encode(frames_uint8 (B,3,64,64)) -> (B,64,128)`,
`predict(latents, actions (B,) int) -> (B,64,128)`, `rollout(z0, actions (B,H)) -> (B,H,64,128)`.
`cfg.extra` holds the run directory, `unroll`, and the path to `temporal_distance.pt`.
Loads on CPU in 0.05 s.

## Play

`python -m nano_everything.jepa.play --start 7,0 --goal 4,2` (plan) and `... --dream right,right,up`
(imagination vs truth) write strips and GIFs to `results/play/`; see the handout's
"Try it" section. Three example outputs are checked in there.

## Tests

`JEPA_IMPL=reference python -m pytest modules/07_jepa/test_jepa.py -q`: 22 passed in 19 s (CPU, 8 threads).
`JEPA_IMPL=skeleton ...`: 22 failed. Each handout section's `-k` filter selects exactly
its own tests (ten filters, 22 tests, no overlap).
