# Module 8: Decision Models — Planning, Return Conditioning, Generative Policies

*Part of [nano-everything](../../README.md), module 8. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

Three ways of turning pixels and a goal into actions, built on the base Transformer
blocks, evaluated against an exact oracle on a tiny deterministic world. The whole
comparison trains and evaluates in under an hour on one GPU (the reference run took 54
minutes, 40% of it planning in the JEPA latent); the four playable models alone take
about 3 minutes.

---

## 0. Why a researcher should build this

Modern "decision models" come in three families that share almost no vocabulary yet solve
the same problem:

| Family | Representative systems | What it needs | What it learns |
|---|---|---|---|
| Model-based planning | V-JEPA 2-AC, DINO-WM | a world model, a cost | nothing policy-shaped; it searches at test time |
| Return-conditioned sequence modeling | Decision Transformer, Trajectory Transformer, Gato | offline trajectories with returns | a conditional distribution over actions, "act as if the return were R" |
| Generative policies | Diffusion Policy, π0, ACT | demonstrations | a multimodal distribution over action chunks |

Dreamer and MuZero are the famous *hybrids*: both learn a world model, but Dreamer trains
an actor-critic inside the model's imagination and acts with the actor, and MuZero learns a
policy prior that guides its tree search. TD-MPC2 is the closest production relative of §6:
it does search at test time (MPPI over action sequences in a learned latent), but its
objective ends in a learned terminal value and its samples are seeded by a learned policy
prior, so it is a planner-plus-critic, not a pure planner. Only the first row here plans with
nothing but a model and a cost at test time; that is the regime §6 isolates, and §6's Notice
says what the terminal value buys.

For someone doing RL on LLM agents, each is a lens on a question you already have.
Planning asks whether a world model of the tool environment would let you search instead
of sample. Return conditioning is the ancestor of "prompt the model with the score you
want", and its failure modes (the target return knob) are the same ones you meet with
outcome-conditioned SFT. Generative policies are what "the policy is a generative model
over action sequences" means when actions are continuous, and chunking is why.

**The deliverable is a table**, not a model. The environment is `nano_everything/core/blockworld.py`:
an agent on an 8×8 grid with walls, rendered as 64×64 pixels, 5 discrete actions, and a
BFS oracle. Every method is trained on the same offline data and evaluated by the same
protocol: success rate at reaching the goal within twice the BFS length, over held-out
(start, goal) pairs. Random and BFS bracket the table. Where a method lands between them,
and *why*, is the content of this tutorial.

**Not built here.** Online RL (PPO, Q-learning), value functions, MCTS, continuous
control, real robots. Appendix B says where each would plug in.

---

## 1. Setup

```
nano_everything/core/blockworld.py          ← the shared environment (read it; do not edit it)
nano_everything/decision/skeleton.py   ← you implement this (docstrings are the spec)
nano_everything/decision/reference.py  ← full solution
nano_everything/decision/train.py      ← trains and evaluates everything, writes results + figures
nano_everything/decision/play.py       ← plays a saved model on a chosen (start, goal); GIF + frame strip
modules/08_decision/test_decision.py              ← the grader, one group per section
modules/08_decision/results.md            ← numbers and figures from the reference run
```

```bash
DECISION_IMPL=skeleton  python -m pytest modules/08_decision/test_decision.py -k "distance_map"   # your code
DECISION_IMPL=reference python -m pytest modules/08_decision/test_decision.py                     # sanity
python -m nano_everything.decision.train --quick --out /tmp/decision_quick               # 2 min smoke run
```

Everything is CPU-fast except the GPU-marked test and the training script (the §6
world-model test trains for about 20 s on CPU). The full training run took 54 minutes on
one H200 (`modules/08_decision/results.md`), most of it evaluation; `--main-only` gives the BC /
DT / flow rows in about 6.

**The environment, in one paragraph.** `BlockWorld` has 54 free cells. `render(pos)`
is deterministic and `pos_from_image` inverts it, so tests can read the agent's position
off the pixels. `transition(pos, a)` is the dynamics; walls and borders make a move a
no-op. `shortest_path(s, g)` is BFS with a fixed tie-break; `random_trajectories`
produces offline data. Nothing in the tutorial is allowed to call `transition` or
`shortest_path` at *decision time* except the oracles, and the tests are arranged so you
would notice if you did.

---

## §1 Offline data and the evaluation protocol

**Background.** All three families here are *offline*: they see trajectories collected
by some behaviour policy and never interact during training. The behaviour policy is a
mixture: with probability `expert_prob` an optimal action toward the episode goal, else a
uniformly random one. Two details carry the whole tutorial.

First, the expert is **multimodal**. `BlockWorld.shortest_path` breaks ties in a fixed
order, so around a wall it always picks the same route. `optimal_actions` returns *every*
action that reduces BFS distance, and the expert samples among them. About 40% of
(state, goal) pairs have two optimal first moves. Chunked behaviour cloning (§3) and
generative policies (§5) disagree about what to do with that.

Second, **hindsight relabeling** (Andrychowicz et al. 2017). A random-walk episode is
useless for its intended goal and perfectly good data for the goal of "get to wherever
you ended up". `relabel_hindsight` cuts each episode into windows `[s, g]`, declares
`frames[g]` the goal, and assigns return-to-go `−(g − t)` to step `t` (reward −1 per
step). Every window is a valid demonstration of *some* goal; a long wandering window is a
valid demonstration with a low return. That is what gives the Decision Transformer
something to condition on.

**Spec.** You implement `distance_map(env, goal)` (BFS from the goal),
`optimal_actions(env, pos, goal)` (every distance-reducing action; `[STAY]` at the goal),
`relabel_hindsight(episodes, rng, segments_per_episode, max_len)` returning padded `obs,
goal, actions, rtg, timesteps, mask` (window `[s, g]` with `s ~ U{0..T−1}` then
`g ~ U{s+1..T}`, truncated to `max_len`; `rtg = −(steps left in the window)`; **timesteps
count from the window start**, 0..n−1), and `evaluate_policy(policy, env, pairs,
budget_ratio=2.0)`, which runs a `Policy` (`reset(obs, goal)`, `act(obs) -> int`) for at
most `max(4, ceil(budget_ratio × BFS))` actions and reports the success rate, the mean
steps/BFS ratio over successes, and a `details` list (`start, goal, opt, steps, success`
per pair). Provided, read them: `collect_episodes(env, num, horizon, expert_prob)` (the
behaviour policy), `eval_pairs` (the held-out pairs), `RandomPolicy` and `BFSPolicy`
(the brackets), `make_chunks` (§3's dataset view; it is tested here).

> **Problem (data_protocol): 3 points**
> ```bash
> DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py -k "distance_map or optimal_actions or collect or hindsight or protocol or chunks"
> ```
> One test places a scripted policy's arrival on step `budget` and on step `budget + 1`;
> the first must count, the second must not.

**Notice.** The budget rule, success within `2 × BFS`, decides what "success" means. A
policy that eventually gets there is not the same as one that gets there efficiently, and
the length ratio column separates them. Pick the protocol before you train anything;
every disagreement about which family "works" in the literature traces back to a protocol
choice like this one.

---

## §2 An image encoder

**Spec.** `ImageEncoder(d)`: an 8×8 stride-8 convolution reads each grid cell as one
patch, a 3×3 convolution mixes neighbours, an MLP produces `d` numbers. It is shared by
every method, trained from scratch each time, and deliberately unable to see below the
cell level.

> **Problem (encoder): 1 point** — graded by the §3 filter below (`-k "encoder or bc_ or chunk_policy"`).

**Notice.** Every method below trains this encoder *from scratch, on its own loss*, and the
results table is mostly a table about those encoders: BC's encoder is trained by a 5-way
classification signal at every step, the DT's by the same signal through three transformer
blocks, the flow policy's by a regression on noise, the world model's by pixel
reconstruction. When a row underperforms, the first question is whether the loss gave the
encoder enough signal to tell cells apart, not whether the policy head is right. Module 7
(`modules/07_jepa/README.md`) is the alternative: train the encoder once, self-supervised, and
plug it into every method, which is also what V-JEPA 2-AC and DINO-WM do.

---

## §3 Behaviour cloning, single-step and chunked

**Background.** BC is the baseline every imitation paper must beat: maximise the
log-likelihood of the demonstrated action given the observation (and here, the goal).
Action **chunking**, predicting the next `H` actions at once, is standard in robot
learning (ACT, Diffusion Policy) because it reduces compounding error and lets the
policy commit. The naive way to chunk is `H` independent softmax heads. That
factorisation is exactly wrong for multimodal data: step 1 may come from route A and step
2 from route B.

**Spec.** `BCPolicyNet(d, chunk)` → logits `(N, chunk, A)`; `bc_loss` masked over valid
steps; `make_chunks(data, chunk)` builds `(obs_t, goal, actions[t:t+chunk], mask)` from
the hindsight dataset; `ChunkPolicy(sampler, execute)` executes `execute` actions of each
predicted chunk before re-observing.

> **Problem (behaviour_cloning): 2 points**
> ```bash
> DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py -k "encoder or bc_ or chunk_policy"
> ```

**Notice.** Compare `bc_chunk4_openloop` with `bc_chunk4_closedloop` in the results. Same
network, same predictions; the only difference is whether you execute all four actions or
re-observe after one. On mixed data open-loop execution costs about nine points and a
longer path, because a wrong step inside a chunk is not corrected until the chunk ends;
on clean demos the gap nearly vanishes. Open-loop chunk execution is what a robot does
between camera frames, and the gap is the price of latency.

---

## §4 Decision Transformer

**Background.** Chen et al. (2021) turned offline RL into sequence modeling: tokens
`(R̂_t, s_t, a_t)` for each step, a causal transformer, cross-entropy on actions, and at
test time you *tell* the model the return you want. If the data contains both efficient
and wasteful trajectories toward the same goal, conditioning on a high return selects the
efficient actions. No value function, no Bellman backup, no policy improvement step.

Ours is goal-conditioned: the goal image is a prefix token, the return-to-go is the
hindsight `−(steps remaining)`, and the LM blocks are the repo's own `TransformerBlock`.
Logits are read from the **state** token of each step, which has seen `R̂_t` and `s_t`
but not `a_t`; that is also where the real DT reads them (`predict_action(x[:, 1])` in
`models/decision_transformer.py`).

**Positions, ours versus the paper's.** Decision Transformer deliberately does *not* use
GPT's positional embedding: one environment timestep is three tokens, so it adds a learned
embedding of the **timestep** to all three tokens of a step and nothing else (the modified
`trajectory_gpt2.py` in the DT repo drops `wpe`). We keep that timestep embedding
(`time_emb`, added to `rtg_t`, `state_t` and `action_t`) and *in addition* the base
Transformer's RoPE acts over the flat `1 + 3K` token sequence, because the shared
`TransformerBlock` carries it. RoPE gives the model a second, finer notion of position
(which of the three tokens in a step it is looking at, and how many steps back) that the
paper's model has to infer from the timestep embedding alone; it is a labelled
difference, not the DT design (Appendix A). The other two differences are in the data: DT
conditions on the *actual* undiscounted return-to-go of the trajectory and feeds the
*absolute* episode timestep (its `max_ep_len` is 4096 on D4RL); ours conditions on the
hindsight return and numbers steps from the window start (Spec below). Chen et al. use a
linear head with MSE for continuous D4RL actions and cross-entropy for Atari; ours is the
Atari case.

**Spec.** `DecisionTransformer(d, num_layers, num_heads, d_ff, max_timestep, context)`,
`forward(goal, rtg, states, actions, timesteps) → (N, K, A)`: the sequence is the goal
token, then `[rtg_t, state_t, action_t]` for each step, so `state_t` sits at position
`2 + 3t` and that is the token whose output becomes `logits_t`. `dt_loss` masks padding.
`DTPolicy(model, target_rtg_fn, device)` keeps the last `context` steps, feeds
`rtgs[t] = rtg0 + t` (reward −1 consumed per step), uses the placeholder action id
`NUM_ACTIONS` for the step being decided, and numbers the steps in its window **0..K−1,
relative to the window start**, exactly as `relabel_hindsight` numbers a training window.
(The paper's DT feeds absolute episode timesteps; here those would index embedding rows
never trained once an episode runs past `max_len`; see the corner-to-corner example in
Try it.) `bfs_target_rtg(env, ratio)`
sets the initial target to `−ratio × BFS distance`; `constant_target_rtg` is the "just ask
for a lot" alternative.

> **Problem (decision_transformer): 4 points**
> ```bash
> DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py -k "dt_"
> ```
> The causality test changes `a_t` and checks that predictions at `≤ t` are untouched
> while later ones move; the state test changes `s_t` and checks that `logits_t` *does*
> move (reading the wrong token of the triple passes the first and fails the second); the
> masking test changes padded targets and checks the loss does not; the policy test pins
> the rtg, placeholder and window-relative timestep conventions.

**Notice.** Look at the `dt_target_return.png` figure together with the length-ratio
column of the results. On the mixed data the DT matches BC at the top of the table
(`dt_rtg_bfs_x1.5` 0.99 ± 0.01 versus `bc_chunk1` 0.97 ± 0.01 over three seeds), and the
target return is a real knob: ask for the BFS return and it succeeds 0.96 ± 0.03 of the
time with a length ratio of 1.03; ask for 1.5× or 2× the optimal number of steps and the
success rate stays at 0.99 / 0.97 while the length ratio climbs to 1.34 / 1.58, because
the model *delivers the return it was asked for* (watch it happen step by step in Try it:
−11 requested, 11 steps taken). Push the target outside the training distribution and it
breaks: `bfsx3` asks for returns below −12, which no training window of `max_len = 12` ever
had, and success collapses to 0.51; a constant −1 is unachievable for most pairs and gives
0.66 ± 0.10. This is the known pathology of return conditioning: the model has only seen
(state, return) pairs from the data, and it extrapolates badly in both directions. It is
the same phenomenon as prompting an LLM with a score it has never produced. If you are
doing outcome-conditioned fine-tuning of an agent, this figure is your warning.

Then look at `behaviour_quality.png`. The textbook case for DT is bad data: condition on
a high return and the model picks out the good behaviour. That is what happens here. Both
models train on the *same* hindsight-relabeled segments, so even `expert_prob = 0` (pure
random walks) is goal-reaching data for both; BC with relabeling (this is GCSL, Ghosh et
al. 2019) reaches 0.76 on it, the DT conditioned on the BFS return 0.88 and on 2× BFS
0.89. The gap closes as the data improves (0.90 vs 0.94–0.97 at `expert_prob = 0.25`,
0.97 vs 0.95–0.96 at 0.5, inside noise). Relabeling turns every window into a success,
but a random-walk window that wandered for twelve steps is a success *with a low return*,
and the return token is what lets the DT tell it apart from the three-step one; BC
averages over both and acts, on average, like the behaviour policy. Return conditioning
pays most exactly when the data is worst; when you cannot relabel at all, i.e. when the
outcome is not a state you can read off the trajectory (the usual case for an LLM agent),
it is the only one of the two that still applies.

The price is data. `data_efficiency.png` trains BC and the DT for the same number of steps
on the same subsets: at 100 episodes (2k transitions) BC is at 0.39 and the DT at 0.16, by
300 episodes they are level (0.62 vs 0.61) and at 3,000 they are tied at 0.97–0.98. A
sequence model over (return, state, action) triples has more to learn than a classifier
over (state, goal) pairs, and it shows at the low end. Single seed for the curve; the
seed table in the results doc is for the full-data rows.

---

## §5 A flow-matching policy over action chunks

**Background.** Diffusion Policy (Chi et al. 2023) and π0 (Black et al. 2024) model the
distribution of the next action chunk as a generative model: start from noise and denoise
it into actions. Diffusion Policy is a DDPM over a 16-step chunk (noise-prediction
objective, 100 training steps, DDIM with far fewer at inference) that *executes 8* of the
16 before re-observing; π0 is flow matching over a 50-step continuous chunk, integrated
with 10 Euler steps by an "action expert" attached to a pretrained VLM. Either way the
chunk is generated **jointly**, so a multimodal expert produces a multimodal policy that
commits to one route instead of averaging two. We take the π0 route: relax the discrete
actions to centred one-hot vectors in `{−1, +1}`, run rectified flow on `R^{chunk×A}`
with `chunk = 4`, and take the argmax at the end.

**Spec.** `FlowPolicyNet(d, chunk)`: velocity `v(x_t, t | obs, goal)` with a sinusoidal
time embedding. `actions_to_continuous`, `flow_loss`, `flow_sample`, `make_flow_sampler`.
The direction convention is fixed and graded: `t = 0` is data, `t = 1` is noise,
`x_t = (1−t)·x_0 + t·ε`, the target is `ε − x_0`, and the sampler starts at
`x = randn(N, chunk, A)` and takes `steps` Euler steps `x ← x − (1/steps)·v` from `t = 1`
down to `0`. `flow_loss` draws `ε` first and then `t ~ U(0,1)` (one per sample) from the
`generator` it is given; a test replays those draws to check the exact `x_t` you built,
that the true velocity gives loss ≈ 0, and that padded chunk steps do not count. A
sampler integrating the other way or a loss with the target sign flipped fails.

The interpolation and the Euler sampler are π0's (openpi `models/pi0.py`: `x_t = τ·noise +
(1−τ)·actions`, target `noise − actions`, `dt = −1/10`). The **time distribution is not**:
π0 draws `τ ~ Beta(1.5, 1)` (scaled to `[0.001, 1)`), whose density `∝ √τ` puts more
weight on the noisy end, because the velocity is hardest to learn where the input is
mostly noise; we draw `t ~ U(0, 1)` so that the replay test stays a one-liner. Swapping
`torch.rand` for a Beta draw is a two-line experiment; Appendix A records the difference.

> **Problem (flow_policy): 3 points**
> ```bash
> DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py -k "flow"
> ```

**Notice.** Two results, and the first one is the important one.

*A generative policy imitates the data faithfully, including its noise.* The row
`flow_mixed_*` trains the flow policy on the same mixed data as BC and DT, where half the
actions are random. With 16 integration steps it samples from that distribution and is
random half the time; with one Euler step it regresses to the mean chunk and behaves
like BC's argmax. BC takes the mode and never notices the noise. This is why Diffusion
Policy and π0 are trained on *clean* demonstrations, and why the fair comparison in §7
trains the generative policies on expert-only multimodal data (`demo_*` rows). When you
treat an LLM policy as a generative model over trajectories and fine-tune on mixed-quality
rollouts, this is the effect you are fighting with filtering, rewards, or conditioning.

*The multimodality argument is a continuous-action argument.* On clean multimodal demos
chunked BC with independent softmax heads beats the flow policy open loop (0.96 ± 0.01
versus 0.81 ± 0.03 over three seeds) and wastes fewer steps inside its chunks (0.14 versus
0.26 of chunk actions bump into a wall or stay early); closed loop the gap is small, 0.97 ±
0.01 versus 0.92 ± 0.02, about two standard deviations, so read it as "no worse", not as a
win (`modules/08_decision/results.md`). Why does the generative policy not win? With discrete
actions and argmax decoding, the
independent heads pick the marginal mode at each step, and in this grid the marginal
modes of the two routes around a wall rarely produce an illegal sequence; meanwhile the
flow policy is a continuous generative model forced through a one-hot relaxation and an
argmax, a crude discrete sampler. The famous failure that motivates Diffusion Policy is
*averaging* in a continuous action space: regress to the mean of "go left" and "go
right" and you drive into the wall. Discrete argmax has no mean to fall into. Two lessons:
the right generative model for discrete actions is masked discrete diffusion or plain
autoregression over action tokens (Module 3, `modules/03_dlm/README.md`), and a method's headline
failure mode may not exist in your action space. The 1/4/16-step rows are still the
sampling-cost knob every diffusion policy paper tunes.

---

## §6 Planning in the latent space of a world model

**Background.** The model-based route learns `z' = f(z, a)` and searches over action
sequences at test time. V-JEPA 2-AC and DINO-WM do exactly this with the cross-entropy
method (CEM): sample action sequences, roll them through the model, keep the elites,
refit the sampling distribution, repeat, then execute the first action and replan
(model-predictive control). No policy is ever trained.

Two things make it work or not. The **latent geometry**: the planner's cost is a distance
in latent space, so a latent that does not know about walls makes a goal just across a
wall look close, and CEM descends into the local minimum. The **cost shape**: summing the
distance over the horizon rewards arriving early and staying; a min-over-steps cost
leaves the first actions unconstrained and the controller wanders.

**Spec.** `WorldModel` interface (`encode(frames) → z`, `predict(z, a) → z'`).
`OracleWorldModel(env, latent="coords" | "mds")`: perfect dynamics with either raw
coordinates or a classical-MDS embedding of the BFS distance matrix, so the two latent
geometries can be compared on equal dynamics. `LatentDynamicsModel`: the learned
fallback, encoder + residual MLP dynamics + pixel decoder (reconstruction keeps the latent
from collapsing; Module 7 (`modules/07_jepa/README.md`) replaces the decoder with an EMA target).
`cem_plan(wm, z0, z_goal, horizon, num_samples, elites, iters)`, `MPCPolicy(wm, horizon,
execute)`. `latent_probe(wm, env)` is the two-number sanity check to run before planning
in any latent: the Spearman correlation between latent distance-to-goal and BFS
distance-to-goal over all cells (is the cost surface informative far from the goal?) and
the nearest-neighbour accuracy of one-step predictions (are the dynamics right?).
`load_jepa_world_model(path)` plugs in Module 7's checkpoint (`data/jepa/ckpt/world_model.pt`) when it exists,
through `TokenLatentAdapter`, which flattens its `(B, 64 patches, D)` latent into the
planner's vector; the JEPA model saw frames with the goal cell drawn, so it is evaluated
in a `BlockWorld(draw_goal=True)`.

> **Problem (planning): 4 points**
> ```bash
> DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py -k "oracle_world or cem or mpc or latent or jepa"
> ```

**Notice.** Compare the `cem_oracle_*` rows. Dynamics are perfect in all of them; only
the latent geometry and the planning horizon differ. With a horizon long enough to see
around a wall, even the coordinate latent plans well, because MPC replans every step and
the summed cost over the horizon prefers the detour that actually arrives. Shorten the
horizon below the detour length and the coordinate latent falls into the wall's local
minimum while the MDS latent, whose distances already encode the detour, does not.

Now read the `latent_probe` table in the results next to the learned-model rows. Both
learned latents, the fallback and the JEPA checkpoint, have near-perfect one-step
predictions (nearest-neighbour accuracy 0.99–1.00), so the dynamics are *not* what is
wrong with them. Their distance correlation is +0.28 (fallback) and +0.17 (JEPA), at or
below the one-hot oracle (+0.23, the flat-cost worst case) and far from MDS (+0.98): a
latent trained to predict the next frame, or the next
patch tokens, needs to separate cells, not to place them metrically, so moving the agent
one cell changes the latent by about the same amount wherever it happens. The planner's
cost is therefore nearly flat until a rollout lands on the goal, and success depends on
the horizon reaching the goal: 70% / 56% at horizon 10 versus 36% / 33% at horizon 4 for
the fallback / JEPA models, while the same planner with the same dynamics quality but an
MDS metric is at 100%. That is the honest reading of "planning in JEPA latents": the
planner and even the dynamics are not the hard part, the metric is. It is why V-JEPA 2-AC
demonstrates short-horizon reaching and grasping rather than mazes, and why a "world
model" paper should be read with two questions: what is the planner's cost, and is the
latent metric faithful to the task over the planning horizon? Run the probe before the
planner.

**What the real planner adds: a learned terminal value (TD-MPC2).** Our cost is a pure
latent distance to the goal summed over a finite horizon: `Σ_{t≤H} ||z_t − z_goal||²`.
Nothing in it knows what happens after step `H`, which is exactly why the horizon-4 rows
fail and why the fallback planner parks against a wall on the corner-to-corner pair in Try
it: once the goal is more than one horizon away every rollout looks equally bad. TD-MPC2
(Hansen et al. 2024) plans in a learned latent too (MPPI, the weighted cousin of CEM, in
`tdmpc2.py:plan`), but the quantity it maximises is `Σ_{t<H} γ^t R(z_t, a_t) + γ^H Q(z_H,
π(z_H))`: a learned reward over the horizon and a learned **value at the last latent**,
trained by TD bootstrapping (`_estimate_value`). The tail of the plan is paid for by the
critic, so a horizon of 3 (its default) still "sees" a goal thirty steps away, and the
planner's job shrinks to choosing the next few actions well. (Its samples are also seeded by
a learned policy prior; without that it is the same search as ours.) In our sparse setting
`Q(z)` would be `−(steps to goal)`, which is the hindsight return-to-go of §1 regressed
from `z`, and that is the temporal-distance head of Module 7 (`TemporalDistance`,
`temporal_distance_cost` in `modules/07_jepa/README.md`). Adding it at the horizon of
`cem_plan` is the first extension in Appendix B; the probe's distance correlation tells
you in advance how much of the metric it has to repair.

---

## §7 Running the comparison

```bash
python -m nano_everything.decision.train      # about 55 min on one H200 (6 with --main-only); writes data/decision/runs/full
```

Two datasets of 3,000 episodes each: *mixed* (`expert_prob = 0.5`, about 57k
transitions) for BC, DT, the world model, and the "flow imitates noise" row; *clean
multimodal demonstrations* (`expert_prob = 1`) for the BC-chunk versus flow-policy
comparison. Everything is evaluated on the same 100 held-out pairs (`--pairs`; one
success rate then carries a standard error of about 3 points near 0.9, so read
differences of a few points as noise). The step budgets are **not** equalised: BC 3000,
DT 4000, flow 5000 and world model 4000 optimizer steps by default (`--steps-bc`,
`--steps-dt`, `--steps-flow`, `--steps-wm`), chosen so that each loss has flattened; only
the data-efficiency curve trains the three policies for the same number of steps. The
script also sweeps the DT target return, the flow sampler steps, the planning horizon with
oracle, learned, and (if present) JEPA latents, the behaviour-policy quality (BC versus DT
as `expert_prob` drops to 0), and the dataset size. Writes `results.json` and the
figures; `--write-doc` regenerates `modules/08_decision/results.md`.

`--main-only` trains only the BC / DT / flow rows (about 6 minutes) and `--seed N` changes
the data and every model's initialisation, which is how the seed table in the results doc
was made: three `--main-only` runs, then `--doc-only --write-doc --seed-runs DIR...` to
fold their mean ± std into the doc without retraining.

The numbers from the reference run are in `modules/08_decision/results.md`. Read them before
you look at your own, then try to predict which rows will move when you change
`expert_prob`.

> **Problem (comparison): 2 points.** Run the script, reproduce the table within noise,
> and write three sentences: what each family needed (reward? model? demos?), which row
> surprised you, and which of the three you would reach for in your own agent setting.

---

## Try it: play a trained model

`decision/train.py` saves the four playable models to a fixed directory (`--ckpt-dir`,
default `data/decision/ckpt`). `bash scripts/download_checkpoints.sh` puts the released
ones in the same place, so every play command below runs with no path flags:

| file | model | trained on |
|---|---|---|
| `bc.pt` | `BCPolicyNet`, chunk 1 | mixed data (`expert_prob = 0.5`), hindsight-relabeled |
| `dt.pt` | `DecisionTransformer` | same mixed data |
| `flow.pt` | `FlowPolicyNet`, chunk 4 | clean multimodal demonstrations |
| `world_model.pt` | `LatentDynamicsModel` (fallback world model) | all mixed transitions |

If you do not want to wait for the full comparison, `--models-only` trains and saves just
these four (about 2.5 minutes on one H200):

```bash
python -m nano_everything.decision.train --models-only --out $NANO_DATA/decision/runs/models_only
```

Then play. Every run first prints the maze as text (`#` wall, `S` start, `G` goal) so you
can read `row,col` cells off it. `--start r,c --goal r,c` picks the cells (both or neither;
a wall is rejected with the map), `--random --seed N` draws a held-out style pair (the
default when no cells are given), `--method` is one of `bc | dt | diffusion | cem | all`.
The episode gets the evaluation budget `max(4, 2 x BFS)`; the script prints the actions,
the path, success and steps versus the BFS optimum, and writes a GIF plus a frame strip
(step index stamped on every frame; goal cell drawn in green for you, the policy only ever
sees a separate goal image) under `--out` (default `data/decision/play`). File names carry
the method and its knobs (`dt_tr-bfsx1p5_...`, `diffusion_s16_...`, `cem_fallback_h10_...`),
so sweeping a knob does not overwrite the previous run.

```bash
python -m nano_everything.decision.play --method bc --random --seed 3
python -m nano_everything.decision.play --method dt --random --seed 3 --target-return bfsx1.5
python -m nano_everything.decision.play --method diffusion --start 2,0 --goal 5,7 --sample-steps 16
python -m nano_everything.decision.play --method cem --random --seed 3 --world-model fallback
python -m nano_everything.decision.play --method cem --random --seed 3 --world-model jepa   # needs Module 7's checkpoint
python -m nano_everything.decision.play --method all --random --seed 3                      # the four policies, one stacked strip
```

Method-specific knobs: `--target-return bfs | bfsx<ratio> | <constant>` for DT (default
`bfsx1.5`, the best setting in `dt_target_return.png`; try `-1` to watch an over-ambitious
target fail), `--sample` to sample DT actions instead of argmax, `--sample-steps` for the
flow sampler, `--open-loop` to execute whole chunks for `diffusion` (chunk 4; `bc.pt` is a
chunk-1 model, so the flag is a no-op there and says so), and for `cem` `--horizon` and
`--world-model fallback | jepa | mds | coords | onehot` (the last three are the
oracle-dynamics latents of §6). `onehot` is the *flat-cost* latent: every non-goal state is
equally far from the goal, so CEM gets a signal only from samples that land exactly on the
goal within the horizon. On this 54-cell grid a 512-sample search usually finds one, which
is why its success rate in §6 is high while its distance correlation is near zero; what
flatness costs is efficiency (`--start 0,0 --goal 7,7` succeeds in 27 steps, 1.9 x BFS,
where `mds` takes the optimal 14). `--help` lists every flag.

Example output (`--method dt --random --seed 3 --target-return bfsx1.5`):

```
     0 1 2 3 4 5 6 7
  0  . . . . . # . .
  1  . . . # . . . .
  2  . . . # . . # .
  3  . G . # . . S .
  4  . . . . . # . .
  5  . # . . . # . .
  6  . # . . . # . .
  7  . . . . . . . .
episode  : start (3, 6) -> goal (3, 1)   BFS optimum 7 steps, budget 14   (random pair from --seed 3; pass --start R,C --goal R,C to choose)
method   : Decision Transformer, target return -1.5 x BFS
actions  : left up left down down right left left stay left up
path     : (3, 6) -> (3, 5) -> (2, 5) -> (2, 4) -> (3, 4) -> (4, 4) -> (4, 4) -> (4, 3) -> (4, 2) -> (4, 2) -> (4, 1) -> (3, 1)
result   : SUCCESS in 11 steps (1.57 x BFS); 0.7s of inference
gif      : data/decision/play/dt_tr-bfsx1p5_3-6_to_3-1.gif
strip    : data/decision/play/dt_tr-bfsx1p5_3-6_to_3-1_strip.png  (12 of 12 frames)
```

![](results/play_dt_3-6_to_3-1_strip.png)

Read the step count against the target: BFS is 7, `bfsx1.5` asks for a return of −11, and
the DT arrives in exactly 11 steps, spending the slack on a detour through (2,5), a `right`
and a `stay`. Re-run the same pair with `--target-return bfs` and it takes the optimal 7
(`left left down left left left up`); with `bfsx2` (−14) it takes exactly 14. That is
return conditioning doing what it was trained to do: the model has learned the joint
distribution of (return, behaviour) and samples the behaviour that *matches* the return,
including the wasteful kind. It is why the `dt_rtg_bfs_x1.5` and `x2.0` rows in the
results have success rates of 0.99 and 0.98 but length ratios of 1.34 and 1.58. Ask for
too little (`--target-return -1`, a return no 7-step path can achieve) and it walks
`left` into the wall at (3,4) until the budget runs out (`FAIL in 14 steps`).

The same pair with BC is solved in the optimal 7 steps (`left left down left left left up`),
the flow policy takes the same route, and CEM in the fallback latent also takes 7 (`left
left down left left up left`, a different optimal route). With the JEPA latent the planner
steps right to (3,7) (and once more into the border), up to (2,7), and then presses `left`
into the wall at (2,6) eleven times until the budget is gone (`FAIL in 14 steps`): the
latent cost says the goal is "that way" and the dynamics prediction for a blocked move is
wrong, the §6 lesson in one episode. `--method all` runs the four policies on the pair and
stacks their strips, one row each (the animated version plays the four episodes side by side):

![](results/play_all_3-6_to_3-1_strip.png)

![](results/play_all_3-6_to_3-1.gif)

The corner-to-corner pair `--start 0,0 --goal 7,7` (BFS 14) is a useful stress test
because 14 steps is longer than any training window (`max_len = 12`), so every DT input is
out of distribution in two ways: the requested return (`bfsx1.5` asks for −21; the data
never contains a return below −12) and, had the policy fed absolute episode timesteps,
the timestep embedding (rows 12 and up were never trained; `DTPolicy` numbers its window
0..K−1 for exactly this reason, §4 Spec). BC solves the pair optimally; the DT now gets
there in 20 steps (`SUCCESS, 1.43 x BFS`), with a `left` into the border on step 0 and a
few up/down oscillations at (2,2)-(3,2) before committing, 18 steps with `--target-return
bfs`, and fails with `bfsx2` (it spends the whole budget on the detour it was asked for).
The fallback-model planner fails by parking at (1,2) and pressing `right` into the wall,
because the goal is more than one horizon away and the latent cost is flat there, exactly
the §6 story:

![](results/play_cem_fallback_0-0_to_7-7_strip.png)

One pair is an anecdote. `modules/08_decision/make_showcase.py` plays the four released policies
on 48 held-out pairs, twelve per BFS-distance bucket, with the evaluation budget and the DT
asked for the optimal return (`--target-return bfs`), and keeps six by fixed rules: the
cleanest all-succeed pair per bucket, the largest detour, and the shortest maze on which a
learned policy fails. Over all 48, BC reaches the goal on every pair, the DT on 46, the flow
policy on 42 and the fallback-latent planner on 24, none of them beyond BFS 10 (the
selection, per-bucket rates and the worst pairs are in `results/showcase.md`):

![](results/showcase_gallery.gif)

---

## Appendix A: how this maps to the real systems

Every mechanism here is one a named system uses at scale; what shrinks is width, depth,
data and steps. Where a piece differs from the real design, the section that uses it says
so and this table records it. SAME = the real mechanism up to scale; SIMPLIFIED = the real
mechanism with a detail dropped (named); DIVERGENT = a different mechanism, labelled at the
point of use; OMITTED = the real system has a load-bearing piece with no counterpart here.

| Component | Ours | Real system, and where it lives | Verdict |
|---|---|---|---|
| Environment and data (§1) | `BlockWorld`, 54 free cells, deterministic `render`/`transition`; 3,000 episodes × 16 steps from a random/expert mixture; a BFS oracle brackets every table | DT: D4RL and Atari offline datasets (Chen et al. 2021 §5); Diffusion Policy and π0: human teleoperation demos; TD-MPC2: its own online replay buffer | SIMPLIFIED: a toy world with an exact oracle so the protocol can be checked; nothing in the mechanisms depends on it |
| Hindsight relabeling (§1) | window `[s, g]`, `frames[g]` is the goal, `rtg = −(g − t)` | HER's "future" strategy (Andrychowicz et al. 2017 §3.2) applied to supervised learning, which is GCSL (Ghosh et al. 2019); the same relabeling makes goal-conditioned DT variants trainable from random data | SAME |
| Image encoder (§2) | 8×8 stride-8 patches + 3×3 conv + MLP, trained from scratch by each method's own loss | DT-Atari: the DQN conv stack from scratch; Diffusion Policy: a ResNet-18 trained end-to-end with the policy; TD-MPC2: a small conv encoder from scratch (`common/world_model.py`); π0: the pretrained SigLIP tower of PaliGemma | SAME for DT / Diffusion Policy / TD-MPC2; SIMPLIFIED versus π0 (pretrained VLM) |
| BC and chunking (§3) | `chunk` independent softmax heads over the next `H` actions; `ChunkPolicy` executes `execute` of them | ACT (Zhao et al. 2023): a transformer decoder that predicts the chunk jointly, with temporal ensembling; Diffusion Policy: predicts 16, executes 8 (`horizon: 16`, `n_action_steps: 8` in its configs) | SIMPLIFIED: independent heads are the deliberately naive factorisation; the joint model is §5 |
| Decision Transformer tokens (§4) | goal prefix, then `[rtg_t, state_t, action_t]` per step; logits from the state token; cross-entropy | `(R̂_t, s_t, a_t)` per step, action read from the state token (`predict_action(x[:, 1])` in `models/decision_transformer.py`); linear + MSE for D4RL, cross-entropy for Atari; no goal token | SAME layout; SIMPLIFIED by the goal prefix (goal-conditioned DT) |
| Decision Transformer positions (§4) | learned timestep embedding added to all three tokens of a step, **plus** RoPE from the base `TransformerBlock` over the flat `1 + 3K` sequence; window-relative timesteps `0..K−1` | learned timestep embedding only, GPT's positional embedding removed (`trajectory_gpt2.py`); absolute episode timestep, `max_ep_len = 4096` | DIVERGENT (RoPE is not in the DT design; labelled in §4); window-relative timesteps are ours, forced by `max_len = 12` training windows |
| Return conditioning (§4) | initial target `−ratio × BFS`; `rtgs[t] = rtg0 + t`; argmax action | target = a return at the top of the dataset (e.g. the expert's), decremented by each observed reward; deterministic action output | SAME; the hindsight return stands in for the trajectory's actual return-to-go |
| Flow policy interpolation (§5) | `x_t = (1−t)·x_0 + t·ε`, target `ε − x_0`, `t = 1` is noise | π0 (Black et al. 2024 §IV; openpi `models/pi0.py`): `x_t = τ·noise + (1−τ)·actions`, target `noise − actions` | SAME |
| Flow time distribution (§5) | `t ~ U(0, 1)` | π0: `τ ~ Beta(1.5, 1)`, scaled into `[0.001, 1)`, more weight on the noisy end | SIMPLIFIED (uniform keeps the replay test exact; one-line swap) |
| Flow sampler and action space (§5) | Euler, `steps` ∈ {1, 4, 16} from `t = 1` to `0`; discrete actions relaxed to centred one-hots, argmax at the end; `chunk = 4` | π0: 10 Euler steps over a 50-step **continuous** chunk; Diffusion Policy: DDPM noise prediction, 100 training steps, DDIM with about 10 at inference, 16-step chunk | SIMPLIFIED: the one-hot relaxation and argmax exist because our actions are discrete (§5 Notice explains what that costs) |
| Flow network (§5) | MLP on `concat(x_t, enc(obs), enc(goal), sinusoidal(t))` | π0: a 300M "action expert" transformer whose tokens attend to the frozen-layout VLM tokens; Diffusion Policy: a 1-D conv U-Net with FiLM, or a transformer with cross-attention to observations | SIMPLIFIED (conditioning by concatenation instead of attention) |
| World model latent (§6) | encoder + residual MLP dynamics + pixel decoder; unit-norm latent; recon + detached latent loss | TD-MPC2 (Hansen et al. 2024): encoder + MLP dynamics + reward + Q heads, SimNorm latent, latent consistency loss, **no decoder**; Dreamer: RSSM with a decoder; V-JEPA 2-AC / DINO-WM: a frozen pretrained encoder and a trained predictor | SAME shape as the decoder-regularised Dreamer latent; SIMPLIFIED versus TD-MPC2 (no reward or value heads); Module 7 (`modules/07_jepa/README.md`) is the V-JEPA 2-AC version |
| Planner and cost (§6) | CEM over per-step categoricals, 512 samples, 64 elites, 8 iterations (`decision/train.py`, `decision/play.py`); cost `Σ_t ||z_t − z_goal||²`; execute 1, replan | V-JEPA 2-AC (Assran et al. 2025, action-conditioned section) and DINO-WM (Zhou et al. 2024): CEM / MPC with a latent distance to the goal embedding (L1 and MSE respectively, as reported); TD-MPC2: MPPI (`tdmpc2.py:plan`) seeded by a policy prior, 512 samples, 64 elites, 6 iterations, horizon 3 in its default config | SAME as V-JEPA 2-AC / DINO-WM; SIMPLIFIED versus TD-MPC2 (CEM instead of MPPI, no policy prior) |
| Terminal value (§6) | none: the cost stops at the horizon | TD-MPC2: `γ^H Q(z_H, π(z_H))` closes the plan (`_estimate_value`); Dreamer has a critic too but uses it only to train the actor | OMITTED: there is no reward or TD learning in this module; it is the first extension in Appendix B, and Module 7's `TemporalDistance` head is the ingredient |
| Evaluation (§1, §7) | success within `max(4, ⌈2 × BFS⌉)` steps on 100 held-out `(start, goal)` pairs, plus steps/BFS | DT: normalised D4RL return; Diffusion Policy and π0: task success rate over trials; TD-MPC2: episode return on DMControl / Meta-World | SIMPLIFIED: success rate is the robot-learning protocol; the `2 × BFS` budget is ours and §1 explains why it matters |
| Recipe (§7) | AdamW, lr 3e-4, weight decay 0.01, 3–5k steps, batch 64–256, each method trains its own encoder | DT: AdamW, lr 1e-4, context `K = 20`, on the order of 1e5 updates; Diffusion Policy: thousands of epochs with EMA weights; π0: pretraining on a large cross-embodiment corpus then fine-tuning (reported); TD-MPC2: online, one update per environment step | SIMPLIFIED (scale and schedule only) |

The same facts by system, for the comparison the module is about:

| | Ours | Decision Transformer | Diffusion Policy | π0 | TD-MPC2 | Dreamer (contrast) |
|---|---|---|---|---|---|---|
| conditioning | goal prefix + hindsight return-to-go | return-to-go per step | 2-step observation history | VLM prefix (images, language) + proprioception | latent state (+ task embedding) | latent state |
| positions | timestep embedding + RoPE | timestep embedding only | — | — | — | — |
| action head | one-hot flow over a 4-step chunk / `H` softmax heads | linear from the state token | DDPM/DDIM, predict 16, execute 8 | flow, `Beta(1.5, 1)` time, 50-step chunk, 10 Euler steps | MPPI over the latent | actor trained in imagination |
| world model | latent + pixel decoder | — | — | — | latent, no decoder | RSSM + decoder |
| test-time search | CEM | no | no | no | MPPI | no |
| terminal value | none | — | — | — | learned Q | critic, training only |

Where to read next, by section:

| Section | Where to read next |
|---|---|
| §1 hindsight relabeling | Andrychowicz et al. 2017 (HER); Ghosh et al. 2019 (GCSL: relabeled BC as the whole algorithm); goal-conditioned DT variants |
| §3 chunking | ACT (Zhao et al. 2023), Diffusion Policy §3 |
| §4 | Chen et al. 2021 (Decision Transformer); Janner et al. 2021 (Trajectory Transformer); Emmons et al. 2022 (RvS) on when return conditioning fails |
| §5 | Chi et al. 2023 (Diffusion Policy); Black et al. 2024 (π0), flow matching over 50-step chunks with `Beta(1.5, 1)` timesteps |
| §6 | Assran et al. 2025 (V-JEPA 2, action-conditioned section); Zhou et al. 2024 (DINO-WM); Hansen et al. 2024 (TD-MPC2) for the learned terminal value; Hafner et al. (Dreamer) for latent dynamics with a decoder and an actor instead of a planner |

## Appendix B: what is left out

- **A learned terminal value for the planner (TD-MPC2).** The one piece of §6's real
  counterpart with no equivalent here. Train a head on the hindsight `rtg` of §1 (it is
  `−(steps to goal)`, so this is Module 7's `TemporalDistance` with a goal input), add
  `−value(z_H, z_goal)` to `cem_plan`'s cost at the horizon, and re-run the horizon-4 rows;
  about 60 lines and under a GPU-hour. The probe's distance correlation predicts how much it
  will help.
- **Value functions and TD learning.** Offline RL proper (CQL, IQL) would add a critic
  and beat DT on stitching; DT's weakness at combining sub-trajectories is well
  documented, and BlockWorld with hindsight data is nearly a best case for it.
- **MCTS / MuZero.** Tree search over the learned model instead of CEM, guided by a learned
  policy prior. Same world model, a discrete-action planner that handles sparse costs much
  better than CEM.
- **Discrete diffusion for actions.** We relaxed discrete actions to continuous; the
  masked-diffusion machinery of Module 3 (`modules/03_dlm/README.md`) applies directly and
  avoids the relaxation.
- **Online fine-tuning.** Every method here is offline. Adding an interaction loop is a
  short step for the planner (it does not need one) and a research topic for DT.
- **Continuous control.** The relaxation trick in §5 exists because our actions are
  discrete; with continuous actions the flow policy is the natural fit and BC's averaging
  failure is the famous one.
- **Pretrained encoders.** π0 starts from a VLM and V-JEPA 2-AC / DINO-WM from a frozen
  self-supervised encoder; every encoder here is trained from scratch on its own loss (§2
  Notice), and Module 7 is the shared-encoder path.

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 data_protocol | 3 |
| §2–§3 encoder, behaviour_cloning | 3 |
| §4 decision_transformer | 4 |
| §5 flow_policy | 3 |
| §6 planning | 4 |
| §7 comparison | 2 |
| **Total** | **19** |
