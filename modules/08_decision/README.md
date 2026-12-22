# Module 8: Decision Models — Planning, Return Conditioning, Generative Policies

*Part of [nano-everything](../../README.md), module 8. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

Three ways of turning pixels and a goal into actions, built on the base Transformer's
blocks and a small CNN, evaluated against an exact oracle on a tiny deterministic world:
a planner that searches a learned world model at test time (V-JEPA 2-AC, DINO-WM, TD-MPC2),
a return-conditioned sequence model that you *steer* by telling it the return you want (the
Decision Transformer), and a generative policy that denoises a whole chunk of actions at once
(Diffusion Policy, π0). Every method is trained on the same offline data and graded by the
same protocol, so the deliverable is a table and the reasons behind each row. The whole
comparison trains and evaluates in under an hour on one GPU (the reference run took 54
minutes, 40% of it planning in the JEPA latent); the four playable models alone take about
3 minutes.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Offline data and the evaluation protocol](#1-offline-data-and-the-evaluation-protocol) ·
[§2 An image encoder](#2-an-image-encoder) ·
[§3 Behaviour cloning, single-step and chunked](#3-behaviour-cloning-single-step-and-chunked) ·
[§4 Decision Transformer](#4-decision-transformer) ·
[§5 A flow-matching policy over action chunks](#5-a-flow-matching-policy-over-action-chunks) ·
[§6 Planning in the latent space of a world model](#6-planning-in-the-latent-space-of-a-world-model) ·
[§7 Experiments: running the comparison](#7-experiments-running-the-comparison) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- build an offline goal-conditioned dataset by hindsight relabeling and state exactly what
  return-to-go each step carries (the tests check the rtg column, the mask and the goal frame);
- write an evaluation protocol whose budget rule is pinned down to the step (arriving on step
  `budget` counts, step `budget + 1` does not) and explain why protocol choices decide
  which family "wins";
- implement a Decision Transformer whose logits are read from the right token of the
  `(return, state, action)` triple, and derive why conditioning on a return turns imitation
  into a steerable policy and what breaks when the return is outside the data;
- implement a flow-matching policy over an action chunk with the direction convention π0
  uses, and count what denoising costs at decision time at Diffusion Policy / π0 shapes;
- implement CEM / MPC in a world model's latent and run the two-number probe that predicts
  whether a latent is plannable before you spend compute on the planner;
- read a success-rate table across planning, return conditioning and generative policies
  like a researcher: what each needed, what noise it tolerated, and what the budget hid.

**Budget.** Points are coding + written; hours assume you have done the base module.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Data and protocol | 3 + 1 | 2 | CPU |
| §2 Encoder | 1 | 0.5 | CPU |
| §3 Behaviour cloning | 2 + 1 | 1.5 | CPU |
| §4 Decision Transformer | 4 + 3 | 3 | CPU |
| §5 Flow-matching policy | 3 + 2 | 2 | CPU |
| §6 Planning | 4 + 2 | 3 | CPU (one 20 s training test) |
| §7 Experiments | 2 | 1 + waiting | under 1 GPU-hour (one H200) |
| **Total** | **19 + 9 = 28** | ~13 | |

---

## 0. Why a researcher should build this

Modern "decision models" come in three families that share almost no vocabulary yet solve
the same problem:

| Family | Representative systems | What it needs | What it learns |
|---|---|---|---|
| Model-based planning | V-JEPA 2-AC [11], DINO-WM [12] | a world model, a cost | nothing policy-shaped; it searches at test time |
| Return-conditioned sequence modeling | Decision Transformer [1], Trajectory Transformer [2], Gato [3] | offline trajectories with returns | a conditional distribution over actions, "act as if the return were R" |
| Generative policies | Diffusion Policy [4], π0 [5], ACT [6] | demonstrations | a multimodal distribution over action chunks |

Dreamer [13] and MuZero [14] are the famous *hybrids*: both learn a world model, but Dreamer
trains an actor-critic inside the model's imagination and acts with the actor, and MuZero
learns a policy prior that guides its tree search. TD-MPC2 [10] is the closest production
relative of §6: it does search at test time (MPPI over action sequences in a learned
latent), but its objective ends in a learned terminal value and its samples are seeded by a
learned policy prior, so it is a planner-plus-critic, not a pure planner. Only the first row
here plans with nothing but a model and a cost at test time; that is the regime §6 isolates,
and §6's Notice says what the terminal value buys.

![Figure 1](results/fig_three_families.png)

*Figure 1. The three families on the same problem. All three see the current frame and a
goal image and must emit one of five actions. (a) The planner encodes both, samples action
sequences, rolls them through the learned dynamics $f$, scores them by latent distance to the
goal, refits, and executes the first action (§6). (b) The Decision Transformer reads a goal
prefix and a `(return, state, action)` stream and is told the return to achieve (§4). (c) The
generative policy denoises a four-action chunk from Gaussian noise by Euler steps against a
learned velocity, then takes the argmax of each step (§5). The "needs" and "fails when"
lines are the content of the results table in §7.*

For someone doing RL on LLM agents, each is a lens on a question you already have.
Planning asks whether a world model of the tool environment would let you search instead
of sample. Return conditioning is the ancestor of "prompt the model with the score you
want", and its failure modes (the target return knob) are the same ones you meet with
outcome-conditioned SFT. Generative policies are what "the policy is a generative model
over action sequences" means when actions are continuous, and chunking is why.

| Idea | Where it shows up in your experiments |
|---|---|
| Hindsight relabeling [7, 8] | every random-walk window becomes a demonstration of *some* goal; BC on relabeled random walks already reaches 0.76 |
| Return conditioning [1, 9] | the DT at `bfs×1.5` matches BC (0.99 vs 0.97) and the requested return is *delivered*: length ratio 1.34; ask for a return the data never contained and success falls to 0.51 |
| Action chunking [4, 6] | open-loop execution of a 4-chunk costs about nine points on mixed data and nearly nothing on clean demos |
| Generative policies [4, 5] | a flow policy on mixed data imitates the noise (0.52 at 16 steps); on clean demos it is no better than independent softmax heads with argmax |
| Planning in a latent [10, 11, 12] | with perfect dynamics the planner recovers BFS when the latent metric knows about walls; learned latents have perfect dynamics and a flat cost, 0.70 / 0.56 at horizon 10 |

**The deliverable is a table**, not a model. The environment is `nano_everything/core/blockworld.py`:
an agent on an 8×8 grid with walls, rendered as 64×64 pixels, 5 discrete actions, and a
BFS oracle. Every method is trained on the same offline data and evaluated by the same
protocol: success rate at reaching the goal within twice the BFS length, over held-out
(start, goal) pairs. Random and BFS bracket the table. Where a method lands between them,
and *why*, is the content of this module.

**Not built here.** Online RL (PPO, Q-learning), value functions, MCTS, continuous
control, real robots. Appendix B says where each would plug in.

**Recommended path.** §1 → §2 → §3 → §4 → §5 → §6, then §7. §4 (the Decision Transformer)
and §6 (planning) carry the most points and the most insight; §2 is ten lines.

---

## 1. Setup

```
nano_everything/core/blockworld.py       ← the shared environment (read it; do not edit it)
nano_everything/decision/skeleton.py     ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/decision/reference.py    ← full solution; peek only after a section passes
nano_everything/decision/train.py        ← trains and evaluates everything, writes results + figures (§7)
nano_everything/decision/play.py         ← plays a saved model on a chosen (start, goal); GIF + frame strip (Try it)
modules/08_decision/make_showcase.py     ← scored gallery of the four released policies (results/showcase.md)
modules/08_decision/make_figures.py      ← Figures 1, 2 and 6 of this handout (the schematics)
modules/08_decision/make_skeleton.py     ← regenerates the skeleton from the reference
modules/08_decision/test_decision.py     ← the grader, one group per section
modules/08_decision/README.md            ← this handout (handout.pdf is the same text typeset)
modules/08_decision/results.md           ← numbers and figures from the reference run
```

Select the implementation with an environment variable:

```bash
DECISION_IMPL=skeleton  python -m pytest modules/08_decision/test_decision.py -k "distance_map"   # your code
DECISION_IMPL=reference python -m pytest modules/08_decision/test_decision.py                     # sanity check the grader
python -m nano_everything.decision.train --quick --out /tmp/decision_quick                        # 2 min smoke run
```

Everything is CPU-fast except the GPU-marked test and the training script (the §6
world-model test trains for about 20 s on CPU). The full training run took 54 minutes on
one H200 (`modules/08_decision/results.md`), most of it evaluation; `--main-only` gives the BC /
DT / flow rows in 4 to 12 (4 by the reference run's own timings, 12 for each seed repeat on a
shared GPU).

**Workflow.** Read the section, open the functions it names in `decision/skeleton.py`. Each
stub has a docstring that is the spec (arguments with shapes, return value, pitfalls the
tests catch) and a `# TODO` block listing the steps the reference takes and the grader
command. Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the
researcher's takeaway. Written parts of a problem go in a notebook or text file of your own;
the answers are in Appendix D, so check yourself only after writing.

**The environment, in one paragraph.** `BlockWorld` has 54 free cells. `render(pos)`
is deterministic and `pos_from_image` inverts it, so tests can read the agent's position
off the pixels. `transition(pos, a)` is the dynamics; walls and borders make a move a
no-op. `shortest_path(s, g)` is BFS with a fixed tie-break; `random_trajectories`
produces offline data. Nothing in the module is allowed to call `transition` or
`shortest_path` at *decision time* except the oracles, and the tests are arranged so you
would notice if you did.

**Notation.** $`s_t \in \{0, \dots, 255\}^{3 \times 64 \times 64}`$ the frame at environment
step $t$, $g$ the goal image, $`a_t \in \{0, \dots, A - 1\}`$ with $A = 5$ actions
(`stay, up, down, left, right`), $T = 16$ the length of a collected episode, $n$ the length
of a hindsight window and $L = 12$ the longest one, $\hat R_t$ the return-to-go, $K$ the
number of steps in a Decision Transformer window ($K = L$ in training), $H$ the action-chunk
length (4), $N$ a batch, $d$ the encoder width (128), $d_\text{BFS}(s, g)$ the BFS
distance, $z \in \mathbb{R}^{d_z}$ a world-model latent, $S$ the number of CEM samples and
$H_p$ the planning horizon. Flow time is written $\tau \in [0, 1]$ in this handout and `t` in
the code; environment time is always $t$. $m$ is a boolean mask, $\odot$ an elementwise product.

**Data accounting used throughout.** The mixed dataset is 3,000 episodes of $T = 16$ steps
with `expert_prob = 0.5`, relabeled into 4 windows each: 12,000 windows of mean length 4.67
(Appendix D, Problem (data_protocol) part (b)), 56,577 `(frame, action)` pairs in the
reference run. The clean dataset is the same with `expert_prob = 1`. One hundred held-out
`(start, goal)` pairs of mean BFS length 6.3 grade every row; a success rate near 0.9 over
100 pairs carries a binomial standard error of about 0.03, and the seed table in
`results.md` is the honest error bar.

---

## §1 Offline data and the evaluation protocol

**Background.** All three families here are *offline*: they see trajectories collected
by some behaviour policy and never interact during training. The behaviour policy is a
mixture: with probability `expert_prob` an optimal action toward the episode goal, else a
uniformly random one. Two details carry the whole module.

First, the expert is **multimodal**. `BlockWorld.shortest_path` breaks ties in a fixed
order, so around a wall it always picks the same route. `optimal_actions` returns *every*
action that reduces BFS distance, and the expert samples among them. About 44% of
(state, goal) pairs have more than one optimal first move. Chunked behaviour cloning (§3) and
generative policies (§5) disagree about what to do with that.

Second, **hindsight relabeling** [7]. A random-walk episode is useless for its intended goal
and perfectly good data for the goal of "get to wherever you ended up". `relabel_hindsight`
cuts each episode into windows $[s, g]$, declares `frames[g]` the goal, and with reward
$r_t = -1$ per step assigns every step $j$ of an $n$-step window the return-to-go

```math
\hat R_j = \sum_{i = j}^{n - 1} r_i = -(n - j), \qquad j = 0, \dots, n - 1,
\qquad (1)
```

so the first step of a window carries $-n$ and the last $-1$. Every window is a valid
demonstration of *some* goal; a long wandering window is a valid demonstration with a low
return. That is what gives the Decision Transformer something to condition on (§4), and
supervised learning on relabeled data alone is already an algorithm, GCSL [8].

The protocol is the other half. A `Policy` (`reset(obs, goal)`, `act(obs) -> int`) is run on
each held-out pair for at most

```math
B(s, g) = \max\!\big(4,\; \lceil 2 \cdot d_\text{BFS}(s, g) \rceil\big)
\qquad (2)
```

actions; reaching the goal on or before step $B$ is a success, and the length ratio
$\text{steps} / d_\text{BFS}$ over successes separates "gets there" from "gets there
efficiently".

**Spec.** You implement `distance_map(env, goal)` (BFS from the goal; returns `{cell: steps}`),
`optimal_actions(env, pos, goal, dist=None)` (every distance-reducing action in id order, never
`STAY` away from the goal; `[STAY]` at the goal; `dist` is an optional precomputed
`distance_map`), `relabel_hindsight(episodes, rng, segments_per_episode, max_len)` returning padded `obs
(N, L, 3, 64, 64)`, `goal (N, 3, 64, 64)`, `actions (N, L)`, `rtg (N, L)`, `timesteps (N, L)`,
`mask (N, L)` (window $[s, g]$ with $`s \sim U\{0..T-1\}`$ then $`g \sim U\{s+1..T\}`$, two
`rng.integers` draws in that order, truncated to `max_len`; eq. 1 for `rtg`; **timesteps
count from the window start**, $0..n-1$), and `evaluate_policy(policy, env, pairs,
budget_ratio=2.0)`, which applies eq. 2 and reports the success rate, the mean steps/BFS
ratio over successes, and a `details` list (`start, goal, opt, steps, success` per pair).
Provided, read them: `collect_episodes(env, num, horizon, expert_prob)` (the behaviour
policy), `eval_pairs` (the held-out pairs), `RandomPolicy` and `BFSPolicy` (the brackets).

> **Problem (data_protocol): Hindsight data and the evaluation protocol (3 + 1 points)**
>
> (a) Implement `distance_map`, `optimal_actions`, `relabel_hindsight` and `evaluate_policy`
> (3 points). **Deliverable:** code in `nano_everything/decision/skeleton.py` passing
> ```bash
> DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py -k "distance_map or optimal_actions or collect or hindsight or protocol"
> ```
> `test_hindsight_relabel_rtg_and_mask` checks the rtg column against eq. 1 exactly, that
> timesteps restart at 0 and that applying a window's actions to its first frame lands on
> its goal frame. `test_evaluation_protocol_budget_off_by_one` places a scripted policy's
> arrival on step `budget` and on step `budget + 1`; the first must count, the second must
> not, and `steps` must never exceed the budget.
>
> (b) *Written: how much data does relabeling make, and from what?* (1 point). Episodes have
> $T = 16$ steps; a window draws $`s \sim U\{0, \dots, 15\}`$, then $`g \sim U\{s + 1, \dots, 16\}`$,
> and is truncated to $n = \min(g - s, 12)$. Compute (i) the probability that a window is
> truncated, (ii) the expected window length $\mathbb{E}[n]$, (iii) the expected number of
> `(frame, action)` training pairs from 3,000 episodes with 4 windows each, and (iv) the
> lowest return-to-go that any training step can carry. The reference run measured 56,577
> pairs. **Deliverable:** the four numbers with the arithmetic, to two significant figures.

**Notice.** The budget rule, success within $2 \cdot d_\text{BFS}$, decides what "success"
means. A policy that eventually gets there is not the same as one that gets there
efficiently, and the length ratio column separates them. Pick the protocol before you train
anything; every disagreement about which family "works" in the literature traces back to a
protocol choice like this one. And look at what (b) says about the data: a mean window of
under five steps on an episode of sixteen, and no return below $-12$ anywhere, which is the
ceiling the Decision Transformer will hit in §4.

---

## §2 An image encoder

**Background.** Every method below needs a vector from a 64×64 frame. A convolution with an
8×8 kernel and stride 8 reads each grid cell as one patch, so the network *cannot* see below
the cell level (there is nothing to see: a cell is a flat colour), a 3×3 convolution lets a
cell see its neighbours (walls), and an MLP produces $d = 128$ numbers. It is shared by every
method, trained from scratch each time on that method's own loss, and deliberately small.

**Spec.** `ImageEncoder(d)`: `conv1 = Conv2d(3, 32, 8, stride=8)`, `conv2 = Conv2d(32, 32, 3,
padding=1)`, `fc = Linear(2048, 256) → GELU → Linear(256, d)`; `forward(x (N, 3, 64, 64) floats
in [0, 1]) → (N, d)` with a GELU after each convolution. `to_tensor` (provided) converts the
environment's uint8 frames.

> **Problem (encoder): The shared image encoder (1 point)**
>
> (a) Implement `ImageEncoder.forward` (1 point). **Deliverable:** code passing
> ```bash
> DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py -k "encoder"
> ```
> `test_encoder_and_bc_shapes` checks the output shape; the real test of the encoder is every
> row of the results table.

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
Action **chunking**, predicting the next $H$ actions at once, is standard in robot learning
(ACT [6], Diffusion Policy [4]) because it reduces compounding error and lets the policy
commit. With $H$ heads and the mask $m_{i,k}$ marking the chunk steps that lie inside the
window, the loss is

```math
\mathcal{L}_\text{BC} = -\frac{1}{\sum_{i,k} m_{i,k}} \sum_{i} \sum_{k = 0}^{H - 1} m_{i,k}\,
\log p_k\!\left(a_{i, t + k} \mid s_{i, t}, g_i\right),
\qquad (3)
```

and the naive way to chunk is $H$ *independent* softmax heads,

```math
p\!\left(a_{t}, \dots, a_{t + H - 1} \mid s_t, g\right) = \prod_{k = 0}^{H - 1} p_k\!\left(a_{t + k} \mid s_t, g\right).
\qquad (4)
```

That factorisation is exactly wrong for multimodal data: step 1 may come from route A and
step 2 from route B, and the model assigns probability to sequences nobody demonstrated.
Part (b) quantifies it; §5 is the joint alternative.

**Spec.** `BCPolicyNet(d, chunk)` → logits `(N, chunk, A)` from `cat(enc(obs), enc(goal))`
through a two-layer head; `bc_loss(net, obs, goal, action_chunk, chunk_mask)` is eq. 3 with the
sum over valid positions divided by their count; `make_chunks(data, chunk)` builds every valid
`(obs_t, goal, actions[t:t+chunk], mask)` from the hindsight dataset, padding past the window
end; `ChunkPolicy(sampler, execute)` (provided) executes `execute` actions of each predicted
chunk before re-observing (`execute == chunk` is open loop, `1` is closed loop).

> **Problem (behaviour_cloning): Behaviour cloning and action chunks (2 + 1 points)**
>
> (a) Implement `BCPolicyNet.forward`, `bc_loss` and `make_chunks` (2 points). **Deliverable:**
> code passing
> ```bash
> DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py -k "encoder or bc_ or chunk"
> ```
> `test_bc_loss_masks_padded_chunk_steps` compares your masked loss with a plain
> cross-entropy over the valid positions (so the denominator is the number of valid
> positions) and changes every padded target without the loss moving;
> `test_make_chunks_pads_past_segment_end` requires exactly `mask.sum()` rows and a row with
> a single valid step; `test_chunk_policy_execution_pattern` pins the execute pattern.
>
> (b) *Written: what independent heads put on sequences nobody demonstrated* (1 point). Two
> routes of $H$ steps around a wall are each demonstrated with probability $1/2$ and differ
> at every step (route A takes action $u_k$ at step $k$, route B takes $w_k \ne u_k$). Derive
> the probability mass that the factorised model of eq. 4, fitted perfectly to this data,
> assigns to action sequences that were never demonstrated, as a function of $H$, and
> evaluate it for $H = 2$ and $H = 4$. Then say in one sentence why *argmax* decoding of the
> same heads is safe as soon as one route is demonstrated slightly more often than the
> other. **Deliverable:** a derivation of at most ten lines, the two numbers, the sentence.

**Notice.** Compare `bc_chunk4_openloop` with `bc_chunk4_closedloop` in the results. Same
network, same predictions; the only difference is whether you execute all four actions or
re-observe after one. On mixed data open-loop execution costs about nine points and a
longer path, because a wrong step inside a chunk is not corrected until the chunk ends;
on clean demos the gap nearly vanishes. Open-loop chunk execution is what a robot does
between camera frames, and the gap is the price of latency.

---

## §4 Decision Transformer

**Background.** Chen et al. [1] turned offline RL into sequence modeling: tokens
$(\hat R_t, s_t, a_t)$ for each step, a causal transformer, cross-entropy on actions, and at
test time you *tell* the model the return you want. The model learns the data's conditional

```math
\pi(a \mid s, g, \hat R) = p_{\mathcal D}(a \mid s, g, \hat R)
= \frac{p_{\mathcal D}(a, \hat R \mid s, g)}{p_{\mathcal D}(\hat R \mid s, g)},
\qquad (5)
```

so conditioning on a return that only the efficient trajectories carry at state $s$ selects
their actions. If the data contains both efficient and wasteful trajectories toward the same
goal, asking for a high return picks out the efficient behaviour. No value function, no
Bellman backup, no policy improvement step. The denominator of eq. 5 is also where the method
fails: for a return the data never pairs with $(s, g)$ the conditional is undefined, and the
network extrapolates (part (b), and the numbers in the Notice).

Ours is goal-conditioned: the goal image is a prefix token, the return-to-go is the hindsight
$-(\text{steps remaining})$ of eq. 1, and the LM blocks are the base model's `TransformerBlock`.
With the goal at position 0, step $t$ occupies three consecutive positions and the logits are
read from the **state** token, which has seen $\hat R_t$ and $s_t$ but not $a_t$:

```math
\text{pos}(\hat R_t) = 1 + 3t, \qquad \text{pos}(s_t) = 2 + 3t, \qquad \text{pos}(a_t) = 3 + 3t,
\qquad \text{logits}_t = W_\text{head}\, \mathrm{LN}\!\big(x_{2 + 3t}\big),
\qquad (6)
```

which is also where the real DT reads them (`predict_action(x[:, 1])` in
`models/decision_transformer.py`). Training is teacher-forced masked cross-entropy over the
$K$ steps of a window,

```math
\mathcal{L}_\text{DT} = -\frac{1}{\sum_{i,t} m_{i,t}} \sum_{i} \sum_{t = 0}^{K - 1} m_{i,t}\,
\log \mathrm{softmax}(\text{logits}_{i,t})_{a_{i,t}} .
\qquad (7)
```

Padding needs no attention mask of its own: `relabel_hindsight` right-pads every window, so
the padded steps sit *after* the valid ones and the causal mask already keeps every valid
token from seeing them; $m$ enters only through the loss of eq. 7 (the test changes padded
targets, which also changes the padded action *inputs*, and the loss must not move).

![Figure 2](results/fig_dt_tokens.png)

*Figure 2. Left: the token sequence for a window of $K = 3$ steps. One learned timestep
embedding per step is added to all three of its tokens, the goal is a single projected
encoder token, and the action logits are read from the state tokens at positions
$2 + 3t$ (eq. 6); reading `x[:, 1::3]` would take the return tokens, which have not seen
$s_t$, and the model would act at step $t$ from $s_{< t}$. Right: the causal mask over the
$1 + 3K$ tokens, with the state-token rows framed: $s_t$ attends to the goal, every earlier
step's three tokens, and $\hat R_t$.*

**Positions, ours versus the paper's.** Decision Transformer deliberately does *not* use
GPT's positional embedding: one environment timestep is three tokens, so it adds a learned
embedding of the **timestep** to all three tokens of a step and nothing else (the modified
`trajectory_gpt2.py` in the DT repo drops `wpe`). We keep that timestep embedding
(`time_emb`, added to `rtg_t`, `state_t` and `action_t`) and *in addition* the base
Transformer's RoPE acts over the flat $1 + 3K$ token sequence, because the shared
`TransformerBlock` carries it. RoPE gives the model a second, finer notion of position
(which of the three tokens in a step it is looking at, and how many steps back) that the
paper's model has to infer from the timestep embedding alone; it is a labelled difference,
not the DT design (Appendix A). The other two differences are in the data: DT conditions on
the *actual* undiscounted return-to-go of the trajectory and feeds the *absolute* episode
timestep (its D4RL experiments set `max_ep_len = 1000`; 4096 is the class default); ours conditions on the hindsight return and
numbers steps from the window start (Spec below). Chen et al. use a linear head with MSE for
continuous D4RL actions and cross-entropy for Atari; ours is the Atari case.

**Spec.** `DecisionTransformer(d, num_layers, num_heads, d_ff, max_timestep, context)`,
`forward(goal, rtg, states, actions, timesteps) → (N, K, A)` with shapes `(N, 3, 64, 64)`,
`(N, K)`, `(N, K, 3, 64, 64)`, `(N, K)`, `(N, K)`: the sequence is the goal token, then
`[rtg_t, state_t, action_t]` per step (eq. 6), each of the three plus `time_emb[timestep]`;
the action vocabulary has one extra id `NUM_ACTIONS` for "no action yet". `dt_loss(model,
batch)` is eq. 7. `DTPolicy(model, target_rtg_fn, device)` keeps the last `context` steps,
feeds `rtgs[t] = rtg0 + t` (reward $-1$ consumed per step, so the remaining return rises by
one), uses the placeholder action id for the step being decided, and numbers the steps in its
window **$0..K-1$, relative to the window start**, exactly as `relabel_hindsight` numbers a
training window. (The paper's DT feeds absolute episode timesteps; here those would index
embedding rows never trained once an episode runs past `max_len`; see the corner-to-corner
example in Try it.) `bfs_target_rtg(env, ratio)` sets the initial target to
$-\lceil \text{ratio} \cdot d_\text{BFS} \rceil$; `constant_target_rtg` is the "just ask for a
lot" alternative.

> **Problem (decision_transformer): Return-conditioned sequence modeling (4 + 3 points)**
>
> (a) Implement `DecisionTransformer.forward`, `dt_loss`, `DTPolicy.reset` and `DTPolicy.act`
> (4 points). **Deliverable:** code passing
> ```bash
> DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py -k "dt_"
> ```
> `test_dt_forward_shape_and_causality` changes $a_2$ and checks that predictions at steps
> $\le 2$ are untouched while later ones move; `test_dt_logits_read_the_current_state`
> changes $s_2$ and checks that $\text{logits}_2$ *does* move (reading the wrong token of the
> triple passes the first and fails the second); `test_dt_loss_masks_padding` changes padded
> targets and checks the loss does not; `test_dt_policy_rtg_bookkeeping` pins the rtg
> sequence `[-3, -2, -1, 0, 1, 2]`, the placeholder, and the window-relative timesteps
> `[0, 1, 2, 3]` after six steps at `context = 4`.
>
> (b) *Written: why the return knob steers, and when it cannot* (2 points). Start from
> eq. 5 and the hindsight return of eq. 1. (i) Show that conditioning on
> $\hat R = -d_\text{BFS}(s, g)$ at state $s$ puts the policy's whole mass on actions that
> begin a *shortest* path from $s$ to $g$, whenever the data contains at least one window
> that passes through $s$ and reaches $g$ in exactly $d_\text{BFS}(s, g)$ more steps, no
> matter how wasteful the rest of the data is. (ii) Explain what eq. 5 says when the
> requested return has zero probability under the data at $(s, g)$, and what the network
> computes instead (the return enters through `Linear(1, d)`). Name the two rows of the
> results table that exhibit (ii) and the one that exhibits "the model delivers what it is
> asked". **Deliverable:** a derivation of at most ten lines plus the three row names.
>
> (c) *Written: context budget at Gato-scale token counts* (1 point). A sequence model's
> context is spent on tokens, not steps. Gato's context is 1,024 tokens [3]. Compare three
> tokenisations of one environment step: this module's DT (one state token from the encoder,
> one return token, one action token, plus a single goal token in front), the original DT on
> Atari (state, return and action each one token; no goal), and a DT whose state is a
> 224×224 frame cut into 16×16-pixel patches, each patch a token, plus one return and one
> action token. For each, give the tokens per step and the number of steps that fit in 1,024
> tokens, and then the ratio of attention FLOPs per layer (which grow as the square of the
> token count) between the patch tokenisation at its full window and this module's $K = 12$
> window. **Deliverable:** a three-row table (tokens per step, steps in 1,024 tokens) and
> the ratio.

![Figure 3](results/dt_target_return.png)

*Figure 3. The target return as a knob (reference run, mixed data, one seed): success rate
and length ratio against the initial return-to-go. Asking for the BFS return or 1.5× / 2× of
it keeps success at 0.94 to 0.99 while the length ratio climbs from 1.03 to 1.58; asking for
3× (returns below $-12$, which no training window ever carried) or for the unachievable
constant $-1$ collapses success to 0.51 and 0.75.*

**Notice.** Look at Figure 3 together with the length-ratio column of the results. On the
mixed data the DT matches BC at the top of the table (`dt_rtg_bfs_x1.5` 0.99 ± 0.01 versus
`bc_chunk1` 0.97 ± 0.01 over three seeds), and the target return is a real knob: ask for the
BFS return and it succeeds 0.96 ± 0.03 of the time with a length ratio of 1.03; ask for 1.5×
or 2× the optimal number of steps and the success rate stays at 0.99 / 0.98 (0.99 ± 0.01 /
0.97 ± 0.01 over seeds) while the length ratio climbs to 1.34 / 1.58, because the model *delivers the return it was asked for*
(watch it happen step by step in Try it: $-11$ requested, 11 steps taken). Push the target
outside the training distribution and it breaks: `bfsx3` asks for returns below $-12$, which
no training window of `max_len = 12` ever had, and success collapses to 0.51; a constant
$-1$ is unachievable for most pairs and gives 0.66 ± 0.10. This is the known pathology of
return conditioning [9, 21]: the model has only seen (state, return) pairs from the data, and
it extrapolates badly in both directions. It is the same phenomenon as prompting an LLM with
a score it has never produced. If you are doing outcome-conditioned fine-tuning of an agent,
this figure is your warning.

![Figure 4](results/behaviour_quality.png)

*Figure 4. BC versus the DT as the behaviour policy gets worse (`expert_prob` from 0.5 down
to 0, same relabeled windows for both). The DT conditioned on the BFS return or on 2× BFS
stays above BC on pure random walks, 0.88 / 0.89 versus 0.76; the gap closes as the data
improves.*

Then look at Figure 4. The textbook case for DT is bad data: condition on a high return and
the model picks out the good behaviour. That is what happens here. Both models train on the
*same* hindsight-relabeled segments, so even `expert_prob = 0` (pure random walks) is
goal-reaching data for both; BC with relabeling (this is GCSL [8]) reaches 0.76 on it, the DT
conditioned on the BFS return 0.88 and on 2× BFS 0.89. The gap closes as the data improves
(0.90 vs 0.94–0.97 at `expert_prob = 0.25`, 0.97 vs 0.95–0.96 at 0.5, inside noise).
Relabeling turns every window into a success, but a random-walk window that wandered for
twelve steps is a success *with a low return*, and the return token is what lets the DT tell
it apart from the three-step one; BC averages over both and acts, on average, like the
behaviour policy. Return conditioning pays most exactly when the data is worst; when you
cannot relabel at all, i.e. when the outcome is not a state you can read off the trajectory
(the usual case for an LLM agent), it is the only one of the two that still applies.

![Figure 5](results/data_efficiency.png)

*Figure 5. Data efficiency at equal optimizer steps: success against the number of training
episodes for BC (mixed data), the DT (mixed data) and the flow policy (clean demos); single
seed.*

The price is data. Figure 5 trains BC and the DT for the same number of steps on the same
subsets: at 100 episodes (2k transitions) BC is at 0.39 and the DT at 0.16, by 300 episodes
they are level (0.62 vs 0.61) and at 3,000 they are tied at 0.97–0.98. A sequence model over
(return, state, action) triples has more to learn than a classifier over (state, goal) pairs,
and it shows at the low end. Single seed for the curve; the seed table in the results doc is
for the full-data rows.

---

## §5 A flow-matching policy over action chunks

**Background.** Diffusion Policy [4] and π0 [5] model the distribution of the next action
chunk as a generative model: start from noise and denoise it into actions. Diffusion Policy
is a DDPM [18] over a 16-step chunk (noise-prediction objective, 100 training steps, DDIM [19]
with far fewer at inference) that *executes 8* of the 16 before re-observing; π0 is flow
matching [16, 17] over a 50-step continuous chunk, integrated with 10 Euler steps by an
"action expert" attached to a pretrained VLM. Either way the chunk is generated **jointly**,
so a multimodal expert produces a multimodal policy that commits to one route instead of
averaging two. We take the π0 route: relax the discrete actions to centred one-hot vectors
$`x_0 \in \{-1, +1\}^{H \times A}`$, run rectified flow on $\mathbb{R}^{H \times A}$ with $H = 4$,
and take the argmax at the end.

The direction convention is fixed and graded. With $\tau = 0$ data and $\tau = 1$ noise,
the straight path from a demonstrated chunk $x_0$ to Gaussian noise $\epsilon$ and its
constant velocity are

```math
x_\tau = (1 - \tau)\, x_0 + \tau\, \epsilon, \qquad v^\star = \frac{d x_\tau}{d\tau} = \epsilon - x_0,
\qquad (8)
```

the network $v_\theta(x_\tau, \tau \mid s, g)$ regresses that velocity on the valid steps of
the chunk,

```math
\mathcal{L}_\text{flow} = \frac{1}{\sum_{i,k} m_{i,k}} \sum_{i} \sum_{k = 0}^{H - 1} m_{i,k}\,
\frac{1}{A} \big\| v_\theta(x_{\tau_i}, \tau_i \mid s_i, g_i)_k - (\epsilon_i - x_{0,i})_k \big\|^2,
\qquad \epsilon_i \sim \mathcal N(0, I),\; \tau_i \sim U(0, 1),
\qquad (9)
```

and sampling integrates *against* the velocity from noise to data with $S$ Euler steps,

```math
x \leftarrow x - \frac{1}{S}\, v_\theta(x, \tau \mid s, g), \qquad
\tau = 1,\; 1 - \tfrac{1}{S},\; \dots,\; \tfrac{1}{S}, \qquad x_{\tau = 1} \sim \mathcal N(0, I).
\qquad (10)
```

With the exact velocity a single step from *any* noise lands on $x_0$, which is the test.

![Figure 6](results/fig_flow_direction.png)

*Figure 6. The direction convention on one coordinate of the chunk: the demonstrated action
sits at $+1$, every other action at $-1$, and both paths run to the same noise sample at
$\tau = 1$ (eq. 8). The sampler walks back along the path in $S$ steps (eq. 10, four shown);
with the true velocity one step suffices, and stepping the other way lands at $2x_1 - x_0$.*

**Spec.** `FlowPolicyNet(d, chunk)`: velocity `v(x_t, t | obs, goal)` from
`cat(x_t.flatten(1), enc(obs), enc(goal), sinusoidal(t))` through a three-layer MLP, output
`(N, chunk, A)`; the 64-dimensional sinusoidal `time_embedding(t)` is provided. `actions_to_continuous` (provided) maps `(N, chunk)` ids to centred one-hots.
`flow_loss(net, obs, goal, actions, chunk_mask, generator)` is eq. 9 and draws $\epsilon$
**first** and then $\tau$ (one per sample) from the `generator` it is given; a test replays
those draws to check the exact $x_\tau$ you built, that the true velocity gives loss ≈ 0, and
that padded chunk steps do not count. `flow_sample(net, obs, goal, steps, generator)` is
eq. 10, starting from `randn(N, chunk, A)` drawn from `generator`. `make_flow_sampler`
(provided) wraps it with an argmax for `ChunkPolicy`. A sampler integrating the other way or a
loss with the target sign flipped fails.

The interpolation and the Euler sampler are π0's (openpi `models/pi0.py`: `x_t = τ·noise +
(1−τ)·actions`, target `noise − actions`, `dt = −1/10`). The **time distribution is not**:
π0 draws $\tau \sim \text{Beta}(1.5, 1)$ (scaled into $(0.001, 1)$; in the code's convention, $\tau = 1$
noise, the paper writes the same path with $\tau$ reversed), whose density $\propto \sqrt{\tau}$ puts
more weight on the noisy end, because the velocity is hardest to
learn where the input is mostly noise; we draw $\tau \sim U(0, 1)$ so that the replay test
stays a one-liner. Swapping `torch.rand` for a Beta draw is a two-line experiment; Appendix A
records the difference.

> **Problem (flow_policy): A flow-matching policy over action chunks (3 + 2 points)**
>
> (a) Implement `FlowPolicyNet.forward`, `flow_loss` and `flow_sample` (3 points).
> **Deliverable:** code passing
> ```bash
> DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py -k "flow"
> ```
> `test_flow_loss_is_zero_for_the_true_velocity_and_masks_padding` replays the two draws
> and requires loss below $10^{-10}$ for the true velocity and no contribution from a padded
> step; `test_flow_sample_one_step_with_true_velocity_lands_on_x0` requires one Euler step
> from $\tau = 1$ to land on $x_0$ to $10^{-5}$ for three noise seeds;
> `test_flow_sample_starts_from_generator_noise` pins the initial draw.
>
> (b) *Written: what denoising costs at decision time* (2 points). Take an action expert of
> $P = 3 \times 10^{8}$ parameters that generates a 50-step action chunk (π0's shapes), with one
> evaluation of the velocity costing $2P$ FLOPs per action token (so $2P \cdot 50$ per
> evaluation; the VLM prefix is computed once and cached, ignore it), $S = 10$ Euler steps per
> chunk, and a 50 Hz control loop. Compute (i) FLOPs per chunk, (ii) FLOP/s when all 50
> actions are executed before re-planning and (iii) when the chunk is re-planned after every
> 5 actions, and (iv) FLOP/s for a one-shot policy of the same $P$ that emits one action
> token per control step. Give the ratios (ii)/(iv) and (iii)/(iv). Then one sentence on
> what Diffusion Policy's move from 100 DDPM steps to about 10 DDIM steps changes in the
> same accounting. **Deliverable:** the four numbers, two ratios and the sentence, to two
> significant figures.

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
actions and argmax decoding, the independent heads pick the marginal mode at each step, and
in this grid the marginal modes of the two routes around a wall rarely produce an illegal
sequence (Problem (behaviour_cloning) part (b) is the arithmetic); meanwhile the flow policy
is a continuous generative model forced through a one-hot relaxation and an argmax, a crude
discrete sampler. The famous failure that motivates Diffusion Policy is *averaging* in a
continuous action space: regress to the mean of "go left" and "go right" and you drive into
the wall. Discrete argmax has no mean to fall into. Two lessons: the right generative model
for discrete actions is masked discrete diffusion or plain autoregression over action tokens
in Module 3 (`modules/03_dlm/README.md`), and a method's headline failure mode may not exist in
your action space. The 1/4/16-step rows are still the sampling-cost knob every diffusion
policy paper tunes, and part (b) is why they tune it.

---

## §6 Planning in the latent space of a world model

**Background.** The model-based route learns $z' = f(z, a)$ and searches over action
sequences at test time. V-JEPA 2-AC [11] and DINO-WM [12] do exactly this with the
cross-entropy method (CEM) [15]: sample action sequences, roll them through the model, keep the
elites, refit the sampling distribution, repeat, then execute the first action and replan
(model-predictive control). No policy is ever trained.

The fallback world model here is a small encoder with a residual MLP for the dynamics and a
pixel decoder so the latent cannot collapse. Latents are kept on a sphere of radius
$\sqrt{d_z}$ so that squared distances have a usable scale,

```math
z = \sqrt{d_z}\, \frac{e(s)}{\|e(s)\|}, \qquad
z' = \sqrt{d_z}\, \frac{z + f_\theta([\,z;\, E_a(a)\,])}{\big\| z + f_\theta([\,z;\, E_a(a)\,]) \big\|},
\qquad (11)
```

and the loss is pixel reconstruction of the current and predicted frames plus a latent
consistency term whose target is detached. Every term is a *mean* squared error over all
entries of its arguments (`F.mse_loss`), and the latent term is divided by $d_z$ once more,

```math
\mathcal{L}_\text{WM} = \mathrm{MSE}\big(D(z), s\big) + \mathrm{MSE}\big(D(z'), s'\big)
+ \frac{1}{d_z}\, \mathrm{MSE}\big(z', \mathrm{sg}[z_{s'}]\big),
\qquad (12)
```

where $z_{s'}$ is the encoding of the true next frame and $\mathrm{sg}$ stops the
gradient. Per sample the latent term is $`\|z' - \mathrm{sg}[z_{s'}]\|^2 / d_z^2`$ against
$`\|D(z) - s\|^2 / (3 \cdot 64 \cdot 64)`$ for a pixel term: latent coordinates are $O(1)$ on the
$\sqrt{d_z}$ sphere while pixels lie in $[0, 1]$, and the extra $1/d_z$ keeps the two on a
comparable scale. The planner scores an action sequence by the **sum** over the horizon of the latent
distance to the goal,

```math
J(a_{1:H_p}) = \sum_{t = 1}^{H_p} \big\| z_t - z_g \big\|^2, \qquad z_t = f(z_{t - 1}, a_t),\; z_0 = e(s),
\qquad (13)
```

and refits per-step categorical distributions to the elites with a little smoothing,

```math
p_t(a) \leftarrow 0.9 \cdot \frac{1}{|\mathcal E|} \sum_{\sigma \in \mathcal E} [\sigma_t = a] + \frac{0.1}{A},
\qquad \mathcal E = \text{the } 64 \text{ cheapest of } S = 512 \text{ samples}.
\qquad (14)
```

Two things make it work or not. The **latent geometry**: the planner's cost is a distance
in latent space, so a latent that does not know about walls makes a goal just across a
wall look close, and CEM descends into the local minimum. The **cost shape**: summing the
distance over the horizon rewards arriving early and staying; a min-over-steps cost
leaves the first actions unconstrained and the controller wanders (part (c)).

**Spec.** `WorldModel` interface (`encode(frames) → z`, `predict(z, a) → z'`).
`OracleWorldModel(env, latent="coords" | "mds" | "onehot")` (provided): perfect dynamics with
either raw coordinates, a classical-MDS embedding of the BFS distance matrix, or a one-hot
cell code, so latent geometries can be compared on equal dynamics. `LatentDynamicsModel`: the
learned fallback, `encode` and `predict` as eq. 11 (`_normalize`, provided, is the
$\sqrt{d_z}$-sphere projection; `act_emb = Embedding(A, d_z)` is $E_a$) and `loss` as eq. 12 (Module 7
(`modules/07_jepa/README.md`) replaces the decoder with an EMA target). `cem_plan(wm, z0,
z_goal, horizon, num_samples, elites, iters, generator)` is eqs. 13–14: $p$ starts uniform, the
$S$ sequences are drawn with replacement by `torch.multinomial(p, S, replacement=True).T`, and
the cheapest sequence seen over all iterations is returned (the function's defaults are 256 /
32 / 5; the tests use 256 / 32 / 6 and every experiment and `play` command 512 / 64 / 8);
`MPCPolicy(wm, horizon, execute)` encodes the goal once, re-encodes the current
frame at every replanning step and executes `execute` actions of each plan. `latent_probe(wm,
env)` (provided) is the two-number sanity check to run before planning in any latent: the
Spearman correlation between latent distance-to-goal and BFS distance-to-goal over all cells
(is the cost surface informative far from the goal?) and the nearest-neighbour accuracy of
one-step predictions (are the dynamics right?). `load_jepa_world_model(path)` plugs in Module
7's checkpoint (`data/jepa/ckpt/world_model.pt`) when it exists, through `TokenLatentAdapter`,
which flattens its `(B, 64 patches, D)` latent into the planner's vector; the JEPA model saw
frames with the goal cell drawn, so it is evaluated in a `BlockWorld(draw_goal=True)`.

> **Problem (planning): CEM / MPC in a learned latent (4 + 2 points)**
>
> (a) Implement `LatentDynamicsModel.encode`, `.predict`, `.loss`, `cem_plan`,
> `MPCPolicy.reset` and `MPCPolicy.act` (4 points). **Deliverable:** code passing
> ```bash
> DECISION_IMPL=skeleton python -m pytest modules/08_decision/test_decision.py -k "oracle_world or cem or mpc or latent or jepa"
> ```
> `test_cem_finds_optimal_plan_with_oracle_model` requires the goal to lie on the rollout
> of your plan for three pairs; `test_mpc_policy_with_oracle_model_matches_bfs` requires
> every pair solved with the MDS oracle at horizon 7;
> `test_latent_dynamics_model_learns_one_step_dynamics` trains your world model for 600
> CPU steps and needs one-step nearest-neighbour accuracy above 0.5 (the "$z' = z$" model
> scores 0.42 on this grid).
>
> (b) *Written: what a planner costs per decision* (1 point). `MPCPolicy` replans every
> step with $S = 512$ samples, horizon $H_p = 10$ and 8 iterations, and the fallback
> model's dynamics MLP maps $[z; E_a(a)] \in \mathbb{R}^{128}$ through hidden widths 256 and
> 256 to $d_z = 64$. Count (i) the one-step predictions per decision, (ii) the
> multiply-accumulates per decision from the dynamics MLP alone (ignore the one encoder
> call), (iii) the predictions over a BFS-7 episode solved optimally, and (iv) the same
> per-decision count for TD-MPC2's defaults (512 samples, horizon 3, 6 iterations, ignoring
> its policy-prior samples). Compare (ii) with the single forward pass BC needs.
> **Deliverable:** the four counts and one sentence.
>
> (c) *Written: sum versus min* (1 point). Suppose the cost in eq. 13 is replaced by
> $`\min_{t \le H_p} \|z_t - z_g\|^2`$. Show, in at most five lines, that every sampled
> sequence that visits the goal at *any* step within the horizon then has the same cost
> regardless of its first action, and therefore that MPC's executed action is a draw from
> the elites' first actions rather than the one that reaches the goal soonest; then say what
> the `stay` action does to the sum cost of a sequence that arrives early. **Deliverable:** the
> argument.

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
latent trained to predict the next frame, or the next patch tokens, needs to separate
cells, not to place them metrically, so moving the agent one cell changes the latent by
about the same amount wherever it happens. The planner's cost is therefore nearly flat
until a rollout lands on the goal, and success depends on the horizon reaching the goal:
70% / 56% at horizon 10 versus 36% / 33% at horizon 4 for the fallback / JEPA models,
while the same planner with the same dynamics quality but an MDS metric is at 100%. That
is the honest reading of "planning in JEPA latents": the planner and even the dynamics are
not the hard part, the metric is. It is why V-JEPA 2-AC demonstrates short-horizon
reaching and grasping rather than mazes, and why a "world model" paper should be read with
two questions: what is the planner's cost, and is the latent metric faithful to the task
over the planning horizon? Run the probe before the planner.

**What the real planner adds: a learned terminal value (TD-MPC2).** Our cost (eq. 13) is a
pure latent distance to the goal summed over a finite horizon. Nothing in it knows what
happens after step $H_p$, which is exactly why the horizon-4 rows fail and why the fallback
planner parks against a wall on the corner-to-corner pair in Try it: once the goal is more
than one horizon away every rollout looks equally bad. TD-MPC2 [10] plans in a learned latent
too (MPPI [20], the weighted cousin of CEM, in `tdmpc2.py:plan`), but the quantity it maximises
is $\sum_{t < H_p} \gamma^t R(z_t, a_t) + \gamma^{H_p} Q(z_{H_p}, \pi(z_{H_p}))$: a learned reward
over the horizon and a learned **value at the last latent**, trained by TD bootstrapping
(`_estimate_value`). The tail of the plan is paid for by the critic, so a horizon of 3 (its
default) still "sees" a goal thirty steps away, and the planner's job shrinks to choosing the
next few actions well. (Its samples are also seeded by a learned policy prior; without that
it is the same search as ours.) In our sparse setting $Q(z)$ would be $-(\text{steps to goal})$,
which is the hindsight return-to-go of §1 regressed from $z$, and that is the
temporal-distance head of Module 7 (`TemporalDistance`, `temporal_distance_cost` in
`modules/07_jepa/README.md`). Adding it at the horizon of `cem_plan` is the first extension in
Appendix B; the probe's distance correlation tells you in advance how much of the metric it
has to repair.

---

## §7 Experiments: running the comparison

```bash
python -m nano_everything.decision.train      # about 55 min on one H200 (4 to 12 with --main-only); writes data/decision/runs/full
```

Two datasets of 3,000 episodes each: *mixed* (`expert_prob = 0.5`, about 57k transitions)
for BC, DT, the world model, and the "flow imitates noise" row; *clean multimodal
demonstrations* (`expert_prob = 1`) for the BC-chunk versus flow-policy comparison.
Everything is evaluated on the same 100 held-out pairs (`--pairs`; one success rate then
carries a standard error of about 3 points near 0.9, so read differences of a few points as
noise). The step budgets are **not** equalised: BC 3000, DT 4000, flow 5000 and world model
4000 optimizer steps by default (`--steps-bc`, `--steps-dt`, `--steps-flow`, `--steps-wm`),
chosen so that each loss has flattened; only the data-efficiency curve trains the three
policies for the same number of steps. All models use AdamW with learning rate 3e-4 (1e-3
for the world model), weight decay 0.01, batch 256 (64 for the DT), gradient clipping at 1.0
for the DT. The script also sweeps the DT target return, the flow sampler steps, the planning
horizon with oracle, learned, and (if present) JEPA latents, the behaviour-policy quality (BC
versus DT as `expert_prob` drops to 0), and the dataset size. Writes `results.json` and the
figures; `--write-doc` regenerates `modules/08_decision/results.md`.

`--main-only` trains only the BC / DT / flow rows (4 minutes by the reference run's timings;
the seed repeats took 12 each on a shared GPU) and `--seed N` changes
the data and every model's initialisation, which is how the seed table in the results doc
was made: three `--main-only` runs, then `--doc-only --write-doc --seed-runs DIR...` to
fold their mean ± std into the doc without retraining.

> **Problem (comparison): The table (2 points)**
>
> Run the script, reproduce the table below within noise, and write three sentences: what
> each family needed (reward? model? demos?), which row surprised you, and which of the
> three you would reach for in your own agent setting. **Deliverable:** your `results.md`
> and the three sentences.

**Results from the reference run** (full table, seed table, probe and curves in
`modules/08_decision/results.md`; 100 held-out pairs, mean BFS 6.3, seed 0):

| policy | data | success | length ratio |
|---|---|---|---|
| random | - | 0.02 | 1.12 |
| bfs_oracle | - | 1.00 | 1.00 |
| bc_chunk1 | mixed | 0.97 | 1.01 |
| bc_chunk4_openloop | mixed | 0.90 | 1.21 |
| bc_chunk4_closedloop | mixed | 0.99 | 1.01 |
| dt_rtg_bfs_x1.0 | mixed | 0.94 | 1.03 |
| dt_rtg_bfs_x1.5 | mixed | 0.99 | 1.34 |
| dt_rtg_bfs_x2.0 | mixed | 0.98 | 1.58 |
| dt_rtg_bfs_x3.0 | mixed | 0.51 | 1.40 |
| dt_rtg_const_-1 | mixed | 0.75 | 1.08 |
| dt_rtg_const_-4 | mixed | 0.85 | 1.07 |
| dt_rtg_const_-12 | mixed | 0.82 | 1.35 |
| flow_mixed_chunk4_closedloop_steps16 | mixed | 0.52 | 1.52 |
| flow_mixed_chunk4_closedloop_steps1 | mixed | 0.74 | 1.13 |
| demo_bc_chunk1 | clean demos | 0.97 | 1.00 |
| demo_bc_chunk4_openloop | clean demos | 0.97 | 1.16 |
| demo_bc_chunk4_closedloop | clean demos | 0.98 | 1.00 |
| demo_flow_chunk4_openloop_steps1 | clean demos | 0.81 | 1.24 |
| demo_flow_chunk4_openloop_steps4 | clean demos | 0.73 | 1.24 |
| demo_flow_chunk4_openloop_steps16 | clean demos | 0.77 | 1.24 |
| demo_flow_chunk4_closedloop_steps16 | clean demos | 0.90 | 1.10 |
| cem_fallback_wm_h10 | random+expert transitions | 0.70 | 1.11 |
| cem_fallback_wm_h4 | random+expert transitions | 0.36 | 1.00 |
| cem_jepa_wm_h10 | JEPA | 0.56 | 1.09 |
| cem_jepa_wm_h4 | JEPA | 0.33 | 1.02 |
| cem_oracle_coords_h10 | oracle dynamics | 1.00 | 1.00 |
| cem_oracle_coords_h4 | oracle dynamics | 0.98 | 1.01 |
| cem_oracle_mds_h10 | oracle dynamics | 1.00 | 1.00 |

Across three seeds (`--main-only --seed 0,1,2`): `bc_chunk1` 0.97 ± 0.01, `bc_chunk4_openloop`
0.91 ± 0.02, `dt_rtg_bfs_x1.0` 0.96 ± 0.03, `dt_rtg_bfs_x1.5` 0.99 ± 0.01, `dt_rtg_const_-1`
0.66 ± 0.10, `flow_mixed_*_steps16` 0.56 ± 0.04, `demo_flow_chunk4_openloop_steps16` 0.81 ± 0.03,
`demo_flow_chunk4_closedloop_steps16` 0.92 ± 0.02. The `latent_probe` table: fallback +0.28 /
1.00, oracle MDS +0.98 / 1.00, oracle coords +0.96 / 1.00, oracle one-hot +0.23 / 1.00, JEPA
+0.17 / 0.99 (Spearman distance correlation / one-step nearest-neighbour accuracy).

![Figure 7](results/success.png)

*Figure 7. Success rate of every row of the reference run against the random and BFS
brackets (one seed, 100 pairs; the error bars that matter are the seed table above).*

- (a) *Behaviour cloning needs nothing but relabeled data* and sits at 0.97 on mixed data,
  within noise of the best DT setting (0.99) and of the clean-demo rows; chunking costs it
  nine points open loop (0.90) and nothing closed loop (0.99). The §3 Notice is the reading.
- (b) *The Decision Transformer needs returns*, which hindsight manufactures, and pays for
  them with data (Figure 5) and with sensitivity to the knob: 0.94 → 0.99 → 0.98 → 0.51 as
  the requested return goes from 1× to 3× BFS, with the length ratio tracking the request
  (1.03, 1.34, 1.58). It beats BC only where the data is worst (Figure 4).
- (c) *The flow policy needs clean demonstrations*: 0.52 on mixed data at 16 steps versus
  0.90 closed loop on demos. On demos it does not beat independent heads with argmax,
  because the averaging failure it was designed against does not exist in a discrete
  argmax (§5 Notice).
- (d) *The planner needs a metric*, not a policy: perfect dynamics with an MDS metric give
  1.00; the two learned latents have perfect one-step dynamics and flat costs, 0.70 and 0.56
  at horizon 10, 0.36 and 0.33 at horizon 4. The probe predicted it (§6 Notice).

**Notice.** Read the "data" column with the "success" column. Three of the four families
reach 0.97 to 1.00 *on the data they were designed for*, and every low number in the table
is a data or metric mismatch rather than an architecture failure: a return the data never
contained, noise the generative model faithfully reproduced, a latent whose distances mean
nothing far from the goal. The budgets are not matched (BC trained for 3k steps, the DT 4k,
the flow policy 5k), and the data-efficiency curve shows that at matched steps and 300
episodes the ranking is different again. Protocols, data and budgets decide these tables;
the architectures mostly decide what *kind* of data and conditioning you need.

---

## Try it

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
python -m nano_everything.decision.play --method cem --random --seed 3 --world-model jepa   # needs Module 7's checkpoint; about 9 min on CPU, 7 s on a GPU
python -m nano_everything.decision.play --method all --random --seed 3                      # the four policies, one stacked strip
```

Method-specific knobs: `--target-return bfs | bfsx<ratio> | <constant>` for DT (default
`bfsx1.5`, the best setting in Figure 3; try `-1` to watch an over-ambitious target fail),
`--sample` to sample DT actions instead of argmax, `--sample-steps` for the flow sampler,
`--open-loop` to execute whole chunks for `diffusion` (chunk 4; `bc.pt` is a chunk-1 model,
so the flag is a no-op there and says so), and for `cem` `--horizon` and `--world-model
fallback | jepa | mds | coords | onehot` (the last three are the oracle-dynamics latents of
§6). `onehot` is the *flat-cost* latent: every non-goal state is equally far from the goal,
so CEM gets a signal only from samples that land exactly on the goal within the horizon.
While the goal is inside the horizon a 512-sample search usually finds one: on the seed-3
pair above (BFS 7, horizon 10) `--world-model onehot` arrives in 7 to 9 steps (`--start 3,6
--goal 3,1 --seed 0`, `1`, `2`: 8 / 8 / 7 steps on CPU, 9 / 8 / 7 on a GPU, whose random
stream differs; `--random --seed 3` itself takes 7 on CPU and 8 on the GPU). Once the goal
is more than a horizon away the cost is flat everywhere and the planner mostly wanders out
its budget: `--start 0,0 --goal 7,7` (BFS 14, budget 28) at horizon 10 fails for all of
`--seed 0` to `5` on CPU and for five of the six on the GPU, where seed 0 scrapes in at 27
steps (1.93 x BFS), one step inside the budget. With `--horizon 14`, so that a rollout can
reach the goal from the first step, it arrives in 24 / 25 / 27 steps for seeds 0–2 on CPU
and in 27 / fail / 23 on the GPU; `mds` takes the optimal 14 at horizon 10 on both. That is
the one-hot row of the probe table (correlation +0.23) turned into episodes: success depends
on whether a sampled rollout happens to hit the goal, not on the metric. `--help` lists
every flag.

BC and the DT act by argmax, and every BC / DT episode quoted below is identical on CPU and
GPU. The flow sampler and CEM draw from a `torch.Generator` seeded by `--seed`, and CPU and
CUDA generators produce different streams, so those episodes can differ by device; where
they did, the text gives both.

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

![Figure 8](results/play_dt_3-6_to_3-1_strip.png)

*Figure 8. The frame strip of that episode: the Decision Transformer asked for $-11$ takes
exactly 11 steps from (3, 6) to (3, 1), spending the slack on a detour through (2, 5), a
`right` and a `stay`.*

Read the step count against the target: BFS is 7, `bfsx1.5` asks for a return of $-11$, and
the DT arrives in exactly 11 steps. Re-run the same pair with `--target-return bfs` and it
takes the optimal 7 (`left left down left left left up`); with `bfsx2` ($-14$) it takes
exactly 14. That is return conditioning doing what it was trained to do: the model has
learned the joint distribution of (return, behaviour) and samples the behaviour that
*matches* the return, including the wasteful kind. It is why the `dt_rtg_bfs_x1.5` and
`x2.0` rows in the results have success rates of 0.99 and 0.98 but length ratios of 1.34 and
1.58. Ask for too little (`--target-return -1`, a return no 7-step path can achieve) and it
walks `left` into the wall at (3, 4) until the budget runs out (`FAIL in 14 steps`).

The same pair with BC is solved in the optimal 7 steps (`left left down left left left up`),
the flow policy takes the same route on a GPU (Figure 9; on CPU the same command's seeded
noise differs and it takes 10 steps, detouring through (2, 4) and (3, 2)), and CEM in the
fallback latent also takes 7 (`left left down left left up left`, a different optimal route,
on both devices). With the JEPA latent the planner steps right to (3, 7) (and once more into
the border), up to (2, 7), and then presses `left` into the wall at (2, 6) eleven times until
the budget is gone (`FAIL in 14 steps`, the same actions on CPU and GPU): the latent cost says
the goal is "that way" and the dynamics prediction for a blocked move is wrong, the §6 lesson
in one episode. `--method all` runs the four policies on the pair and
stacks their strips, one row each (the animated version plays the four episodes side by side):

![Figure 9](results/play_all_3-6_to_3-1_strip.png)

*Figure 9. The four released policies on the same pair, one row each (BC, DT at
`bfsx1.5`, flow policy at 16 steps, CEM in the fallback latent); a GPU run, which is where
the flow row's 7 steps come from.*

![the four policies animated](results/play_all_3-6_to_3-1.gif)

The corner-to-corner pair `--start 0,0 --goal 7,7` (BFS 14) is a useful stress test
because 14 steps is longer than any training window (`max_len = 12`), so every DT input is
out of distribution in two ways: the requested return (`bfsx1.5` asks for $-21$; the data
never contains a return below $-12$) and, had the policy fed absolute episode timesteps,
the timestep embedding (rows 12 and up were never trained; `DTPolicy` numbers its window
$0..K-1$ for exactly this reason, §4 Spec). BC solves the pair optimally; the DT now gets
there in 20 steps (`SUCCESS, 1.43 x BFS`), with a `left` into the border on step 0 and a
few up/down oscillations at (2, 2)–(3, 2) before committing, 18 steps with `--target-return
bfs`, and fails with `bfsx2` (it spends the whole budget on the detour it was asked for).
The fallback-model planner fails by parking at (1, 2) and pressing `right` into the wall,
because the goal is more than one horizon away and the latent cost is flat there, exactly
the §6 story:

![Figure 10](results/play_cem_fallback_0-0_to_7-7_strip.png)

*Figure 10. The fallback-latent planner on the corner-to-corner pair: it parks at (1, 2) and
presses `right` into the wall for the rest of the budget, because beyond one horizon every
rollout has the same flat cost.*

One pair is an anecdote. `modules/08_decision/make_showcase.py` plays the four released policies
on 48 held-out pairs, twelve per BFS-distance bucket, with the evaluation budget and the DT
asked for the optimal return (`--target-return bfs`), and keeps six by fixed rules: the
cleanest all-succeed pair per bucket, the largest detour, and the shortest maze on which a
learned policy fails. Over all 48, BC reaches the goal on every pair, the DT on 46, the flow
policy on 42 and the fallback-latent planner on 24, none of them beyond BFS 10 (the
selection, per-bucket rates and the worst pairs are in `results/showcase.md`):

![showcase gallery](results/showcase_gallery.gif)

---

## Appendix A: how this maps to the real system

Every mechanism here is one a named system uses at scale; what shrinks is width, depth,
data and steps. Where a piece differs from the real design, the section that uses it says
so and this table records it. SAME = the real mechanism up to scale; SIMPLIFIED = the real
mechanism with a detail dropped or changed (named in the cell, and labelled at the point of
use); OMITTED = the real system has a load-bearing piece with no counterpart here.

| Component | Ours | Real system, and where it lives | Verdict |
|---|---|---|---|
| Environment and data (§1) | `BlockWorld`, 54 free cells, deterministic `render`/`transition`; 3,000 episodes × 16 steps from a random/expert mixture; a BFS oracle brackets every table | DT: D4RL and Atari offline datasets (Chen et al. 2021 §4); Diffusion Policy and π0: human teleoperation demos; TD-MPC2: its own online replay buffer | SIMPLIFIED: a toy world with an exact oracle so the protocol can be checked; nothing in the mechanisms depends on it |
| Hindsight relabeling (§1) | window `[s, g]`, `frames[g]` is the goal, `rtg = −(g − t)` | HER's "future" strategy (Andrychowicz et al. 2017 §4.5) applied to supervised learning, which is GCSL (Ghosh et al. 2019); the same relabeling makes goal-conditioned DT variants trainable from random data | SAME |
| Image encoder (§2) | 8×8 stride-8 patches + 3×3 conv + MLP, trained from scratch by each method's own loss | DT-Atari: the DQN conv stack from scratch; Diffusion Policy: a ResNet-18 trained end-to-end with the policy; TD-MPC2: a small conv encoder from scratch (`common/world_model.py`); π0: the pretrained SigLIP tower of PaliGemma | SAME for DT / Diffusion Policy / TD-MPC2; SIMPLIFIED versus π0 (pretrained VLM) |
| BC and chunking (§3) | `chunk` independent softmax heads over the next `H` actions; `ChunkPolicy` executes `execute` of them | ACT (Zhao et al. 2023): a transformer decoder that predicts the chunk jointly, with temporal ensembling; Diffusion Policy: predicts 16, executes 8 (`horizon: 16`, `n_action_steps: 8` in its configs) | SIMPLIFIED: independent heads are the deliberately naive factorisation; the joint model is §5 |
| Decision Transformer tokens (§4) | goal prefix, then `[rtg_t, state_t, action_t]` per step; logits from the state token; cross-entropy | `(R̂_t, s_t, a_t)` per step, action read from the state token (`predict_action(x[:, 1])` in `models/decision_transformer.py`); linear + MSE for D4RL, cross-entropy for Atari; no goal token | SAME layout; SIMPLIFIED by the goal prefix (goal-conditioned DT) |
| Decision Transformer positions (§4) | learned timestep embedding added to all three tokens of a step, **plus** RoPE from the base `TransformerBlock` over the flat `1 + 3K` sequence; window-relative timesteps `0..K−1` | learned timestep embedding only, GPT's positional embedding removed (`trajectory_gpt2.py`); absolute episode timestep, `max_ep_len = 1000` on D4RL (class default 4096) | SIMPLIFIED: the timestep embedding is the DT mechanism; RoPE is an addition that is not in the DT design (it comes with the shared block; labelled in §4), and window-relative timesteps are ours, forced by `max_len = 12` training windows |
| Return conditioning (§4) | initial target `−ratio × BFS`; `rtgs[t] = rtg0 + t`; argmax action | target = a return at the top of the dataset (e.g. the expert's), decremented by each observed reward; deterministic action output | SAME; the hindsight return stands in for the trajectory's actual return-to-go |
| Flow policy interpolation (§5) | `x_t = (1−t)·x_0 + t·ε`, target `ε − x_0`, `t = 1` is noise | π0 (openpi `models/pi0.py`): `x_t = τ·noise + (1−τ)·actions`, target `noise − actions`, `dt = −1/10` from `τ = 1`; the paper's §IV writes the same straight path with τ reversed (τ = 1 clean, target `actions − noise`) | SAME |
| Flow time distribution (§5) | `t ~ U(0, 1)` | π0: `τ ~ Beta(1.5, 1)`, scaled into `(0.001, 1)` (`beta * 0.999 + 0.001` in openpi), more weight on the noisy end | SIMPLIFIED (uniform keeps the replay test exact; one-line swap) |
| Flow sampler and action space (§5) | Euler, `steps` ∈ {1, 4, 16} from `t = 1` to `0`; discrete actions relaxed to centred one-hots, argmax at the end; `chunk = 4` | π0: 10 Euler steps over a 50-step **continuous** chunk; Diffusion Policy: DDPM noise prediction, 100 training steps, DDIM with about 10 at inference, 16-step chunk | SIMPLIFIED: the one-hot relaxation and argmax exist because our actions are discrete (§5 Notice explains what that costs) |
| Flow network (§5) | MLP on `concat(x_t, enc(obs), enc(goal), sinusoidal(t))` | π0: a 300M "action expert" transformer whose tokens attend to the frozen-layout VLM tokens; Diffusion Policy: a 1-D conv U-Net with FiLM, or a transformer with cross-attention to observations | SIMPLIFIED (conditioning by concatenation instead of attention) |
| World model latent (§6) | encoder + residual MLP dynamics + pixel decoder; unit-norm latent; recon + detached latent loss | TD-MPC2 (Hansen et al. 2024): encoder + MLP dynamics + reward + Q heads, SimNorm latent, latent consistency loss, **no decoder**; Dreamer: RSSM with a decoder; V-JEPA 2-AC / DINO-WM: a frozen pretrained encoder and a trained predictor | SAME shape as the decoder-regularised Dreamer latent; SIMPLIFIED versus TD-MPC2 (no reward or value heads); Module 7 (`modules/07_jepa/README.md`) is the V-JEPA 2-AC version |
| Planner and cost (§6) | CEM over per-step categoricals, 512 samples, 64 elites, 8 iterations (`decision/train.py`, `decision/play.py`); cost `Σ_t ||z_t − z_goal||²`; execute 1, replan | V-JEPA 2-AC (Assran et al. 2025, action-conditioned section) and DINO-WM (Zhou et al. 2024): CEM / MPC with a latent distance to the goal embedding (L1 and MSE respectively, as reported); TD-MPC2: MPPI (`tdmpc2.py:plan`) seeded by a policy prior, 512 samples, 64 elites, 6 iterations, horizon 3 in its default config | SAME as V-JEPA 2-AC / DINO-WM; SIMPLIFIED versus TD-MPC2 (CEM instead of MPPI, no policy prior) |
| Terminal value (§6) | none: the cost stops at the horizon | TD-MPC2: `γ^H Q(z_H, π(z_H))` closes the plan (`_estimate_value`); Dreamer has a critic too but uses it only to train the actor | OMITTED: there is no reward or TD learning in this module; it is the first extension in Appendix B, and Module 7's `TemporalDistance` head is the ingredient |
| Evaluation (§1, §7) | success within `max(4, ⌈2 × BFS⌉)` steps on 100 held-out `(start, goal)` pairs, plus steps/BFS | DT: normalised D4RL return; Diffusion Policy and π0: task success rate over trials; TD-MPC2: episode return on DMControl / Meta-World | SIMPLIFIED: success rate is the robot-learning protocol; the `2 × BFS` budget is ours and §1 explains why it matters |
| Recipe (§7) | AdamW, lr 3e-4, weight decay 0.01, 3–5k steps, batch 64–256, each method trains its own encoder | DT: AdamW, lr 1e-4, context `K = 20` on D4RL (30 on Atari), 1e5 updates; Diffusion Policy: thousands of epochs with EMA weights; π0: pretraining on a large cross-embodiment corpus then fine-tuning (reported); TD-MPC2: online, one update per environment step | SIMPLIFIED (scale and schedule only) |

The same facts by system, for the comparison the module is about:

| | Ours | Decision Transformer | Diffusion Policy | π0 | TD-MPC2 | Dreamer (contrast) |
|---|---|---|---|---|---|---|
| conditioning | goal prefix + hindsight return-to-go | return-to-go per step | 2-step observation history | VLM prefix (images, language) + proprioception | latent state (+ task embedding) | latent state |
| positions | timestep embedding + RoPE | timestep embedding only | — | — | — | — |
| action head | one-hot flow over a 4-step chunk / `H` softmax heads | linear from the state token | DDPM/DDIM, predict 16, execute 8 | flow, `Beta(1.5, 1)` time, 50-step chunk, 10 Euler steps | MPPI over the latent | actor trained in imagination |
| world model | latent + pixel decoder | — | — | — | latent, no decoder | RSSM + decoder |
| test-time search | CEM | no | no | no | MPPI | no |
| terminal value | none | — | — | — | learned Q | critic, training only |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 hindsight relabeling | Andrychowicz et al. 2017 (HER) §4.5, the "future" strategy; Ghosh et al. 2019 (GCSL: relabeled BC as the whole algorithm); goal-conditioned DT variants |
| §3 chunking | ACT (Zhao et al. 2023) `detr_vae.py` and the temporal-ensembling loop; Diffusion Policy §2.3 (prediction horizon $T_p$, execution horizon $T_a$) and §4.3, with its `horizon` / `n_action_steps` configs |
| §4 | Chen et al. 2021, `models/decision_transformer.py` (`predict_action(x[:, 1])`) and `trajectory_gpt2.py` (no `wpe`); Janner et al. 2021 (Trajectory Transformer); Emmons et al. 2022 (RvS) and Brandfonbrener et al. 2022 on when return conditioning fails |
| §5 | Chi et al. 2023 (Diffusion Policy); Black et al. 2024 (π0) §IV and openpi `models/pi0.py` (`Beta(1.5, 1)` timesteps, `dt = −1/10`) |
| §6 | Assran et al. 2025 (V-JEPA 2, action-conditioned section); Zhou et al. 2024 (DINO-WM); Hansen et al. 2024 (TD-MPC2) `tdmpc2.py:plan` and `_estimate_value` for the learned terminal value; Hafner et al. (Dreamer) for latent dynamics with a decoder and an actor instead of a planner |

## Appendix B: extensions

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
- **π0's time distribution.** Replace `torch.rand` in `flow_loss` by a `Beta(1.5, 1)` draw
  and re-run the `demo_flow_*` rows; the replay test will need its own Beta sampler.
- **Online fine-tuning.** Every method here is offline. Adding an interaction loop is a
  short step for the planner (it does not need one) and a research topic for DT.
- **Continuous control.** The relaxation trick in §5 exists because our actions are
  discrete; with continuous actions the flow policy is the natural fit and BC's averaging
  failure is the famous one.
- **Pretrained encoders.** π0 starts from a VLM and V-JEPA 2-AC / DINO-WM from a frozen
  self-supervised encoder; every encoder here is trained from scratch on its own loss (§2
  Notice), and Module 7 is the shared-encoder path.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 data_protocol | 3 | 1 (b) | 4 |
| §2 encoder | 1 | | 1 |
| §3 behaviour_cloning | 2 | 1 (b) | 3 |
| §4 decision_transformer | 4 | 3 (b, c) | 7 |
| §5 flow_policy | 3 | 2 (b) | 5 |
| §6 planning | 4 | 2 (b, c) | 6 |
| §7 comparison | 2 | | 2 |
| **Total** | **19** | **9** | **28** |

Code points are earned by the `-k` groups passing with `DECISION_IMPL=skeleton`; written
points by matching Appendix D within rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (data_protocol) part (b): how much data relabeling makes</summary>

For a start $s$, the window length $g - s$ is uniform on $`\{1, \dots, 16 - s\}`$.

(i) A window is truncated when $g - s > 12$, which needs $16 - s \ge 13$, i.e. $s \le 3$:
$P = \frac{1}{16}\left(\frac{4}{16} + \frac{3}{15} + \frac{2}{14} + \frac{1}{13}\right)
= \frac{1}{16}(0.250 + 0.200 + 0.143 + 0.077) = 0.042$, about 4.2% of windows.

(ii) Without truncation $\mathbb{E}[g - s \mid s] = (17 - s)/2$, so averaging over
$s = 0, \dots, 15$ gives $(17 - 7.5)/2 = 4.75$. Truncation removes the excess over 12:
$\frac{1}{16}\left(\frac{1 + 2 + 3 + 4}{16} + \frac{1 + 2 + 3}{15} + \frac{1 + 2}{14} + \frac{1}{13}\right)
= \frac{1}{16}(0.625 + 0.400 + 0.214 + 0.077) = 0.082$. Hence $\mathbb{E}[n] = 4.75 - 0.08 = 4.67$.

(iii) $3{,}000 \times 4 = 12{,}000$ windows, each contributing $n$ pairs:
$12{,}000 \times 4.67 \approx 56{,}000$ (56,013). The reference run's 56,577 is 1% above it,
1.5 standard deviations of sampling noise (the per-window standard deviation of $n$ is 3.4, so
the standard deviation of the total is about 370); replaying the two `rng.integers` draws of
`relabel_hindsight` with the run's seed reproduces 56,577 exactly.

(iv) The lowest return-to-go is $-n$ at the first step of a longest window: $-12$. No training
step ever carries a return below $-12$, which is why `dt_rtg_bfs_x3.0` (initial targets down
to $-42$) collapses to 0.51 in §4.

</details>

<details><summary>Problem (behaviour_cloning) part (b): independent heads on two routes</summary>

The data contains two sequences, $u = (u_0, \dots, u_{H-1})$ and $w = (w_0, \dots, w_{H-1})$
with $u_k \ne w_k$ for every $k$, each with probability $1/2$. The marginal at step $k$ is
$p_k(u_k) = p_k(w_k) = 1/2$. The factorised model of eq. 4 assigns every sequence that picks
$u_k$ or $w_k$ at each step the probability $\prod_k 1/2 = 2^{-H}$, and there are $2^H$ such
sequences. Only two of them were demonstrated, so the demonstrated mass is $2 \cdot 2^{-H} =
2^{1 - H}$ and the mass on never-demonstrated sequences is

```math
1 - 2^{1 - H}: \qquad H = 2:\; 1 - \tfrac{1}{2} = 0.5, \qquad H = 4:\; 1 - \tfrac{1}{8} = 0.875 .
```

Sampling from the independent heads therefore produces a mixed route most of the time (for
$H = 2$, half the samples are "first step of A, second step of B" or the reverse, which in
the grid typically means walking into the wall between the two routes). Argmax decoding is
immune: if route A is demonstrated with probability $1/2 + \delta$ for any $\delta > 0$, then
$p_k(u_k) = 1/2 + \delta > p_k(w_k)$ at *every* step, so the argmax chunk is exactly route A,
a demonstrated sequence. That is why the §5 Notice finds chunked BC with argmax hard to beat
on discrete actions: the marginal argmax never lands between two modes, which is the failure
Diffusion Policy was built to avoid in continuous action spaces.

</details>

<details><summary>Problem (decision_transformer) part (b): why the return knob steers, and when it cannot</summary>

(i) By eq. 1 a training step carries $\hat R = -k$ exactly when its window reaches the goal
in $k$ more steps. Every window step is a legal move, so a window that passes through $s$ and
reaches $g$ in $k$ more steps exhibits a $k$-step path from $s$ to $g$, and
$k \ge d_\text{BFS}(s, g)$ always. Condition on $\hat R = -d_\text{BFS}(s, g)$ at state $s$. The
numerator of eq. 5, $p_{\mathcal D}(a, \hat R = -d_\text{BFS} \mid s, g)$, is non-zero only for
actions $a$ taken at $s$ by windows that go from $s$ to $g$ in exactly $d_\text{BFS}$ steps,
i.e. along a shortest path; such an action strictly decreases the BFS distance (otherwise the
remaining $d_\text{BFS} - 1$ steps could not reach $g$). Hence $\pi(\cdot \mid s, g,
-d_\text{BFS})$ is supported on `optimal_actions(s, g)`, with weights given by how often each
optimal first move appears in the data, regardless of how many wasteful windows also pass
through $s$: they carry other returns and are simply not in the conditional. The condition
is only that at least one optimal continuation from $s$ exists in the data, which hindsight
relabeling of 12,000 windows on 54 cells makes likely, and which is why the DT at the BFS
return beats BC on pure random walks (0.88 vs 0.76, Figure 4): BC's $p_{\mathcal D}(a \mid s, g)$
marginalises over all returns and inherits the behaviour policy's randomness.

(ii) If $p_{\mathcal D}(\hat R^\star \mid s, g) = 0$, eq. 5 is $0/0$: the conditional is not
defined by the data. The network still returns logits, because $\hat R$ enters through
`rtg_emb = Linear(1, d)`: the return token is an affine function of the scalar $\hat R$, so
for $\hat R^\star$ beyond the data the input moves along a straight line in embedding space
past every training point and the logits are whatever the network's extrapolation along that
line happens to be. Rows exhibiting (ii): `dt_rtg_bfs_x3.0` (0.51; initial returns below
$-12$ never occur) and `dt_rtg_const_-1` (0.75 single seed, 0.66 ± 0.10 across seeds; $-1$
is unachievable whenever $d_\text{BFS} > 1$). The row exhibiting "delivers what it is asked":
`dt_rtg_bfs_x1.5` (0.99, length ratio 1.34) or `dt_rtg_bfs_x2.0` (0.98, 1.58), where the
requested return is inside the data and the model reproduces the matching, wasteful
behaviour.

</details>

<details><summary>Problem (decision_transformer) part (c): context budget at Gato-scale token counts</summary>

| tokenisation | tokens per step | steps in 1,024 tokens |
|---|---|---|
| this module (encoder state token, return, action; one goal token in front) | 3 | $\lfloor (1024 - 1) / 3 \rfloor = 341$ (exactly 1,024 tokens) |
| original DT on Atari (state, return, action; no goal) | 3 | $\lfloor 1024 / 3 \rfloor = 341$ |
| patch-token state: $(224 / 16)^2 = 196$ patches + return + action | 198 | $\lfloor 1024 / 198 \rfloor = 5$ (990 tokens) |

Attention cost per layer grows as the square of the token count. The patch tokenisation at
its full 990-token window versus this module's $K = 12$ window of $1 + 36 = 37$ tokens:
$(990 / 37)^2 = 26.8^2 \approx 716$, about $7 \times 10^{2}$ times the attention FLOPs for a
window that covers 5 environment steps instead of 12. Gato *is* the third row: it cuts every
image into 16×16 patches and embeds each patch as one token with a ResNet block [3], and the
paper notes that an image observation can therefore cost more than a hundred tokens, so only
a few timesteps fit in its 1,024-token context. This module's single encoder token per frame
is the other end of the trade. A sequence policy's effective memory is set by its tokeniser,
not by its context length.

</details>

<details><summary>Problem (flow_policy) part (b): what denoising costs at decision time</summary>

One velocity evaluation over the 50-token chunk: $2P \cdot 50 = 2 \cdot 3 \times 10^{8} \cdot 50 = 3.0 \times 10^{10}$ FLOPs.

(i) Per chunk, $S = 10$ evaluations: $3.0 \times 10^{11}$ FLOPs.

(ii) Open loop, 50 actions executed per chunk at 50 Hz: one chunk per second,
$3.0 \times 10^{11}$ FLOP/s $= 0.30$ TFLOP/s.

(iii) Re-planning after 5 actions: 10 chunks per second, $3.0 \times 10^{12}$ FLOP/s $= 3.0$ TFLOP/s.

(iv) A one-shot policy of the same size, one action token per control step:
$2P = 6.0 \times 10^{8}$ FLOPs per action, $\times 50$ Hz $= 3.0 \times 10^{10}$ FLOP/s $= 0.030$ TFLOP/s.

Ratios: (ii)/(iv) $= 10$: generating 50 action tokens per chunk and executing all 50 costs
the same per action as the one-shot policy, so the whole overhead is the $S = 10$ denoising
steps. (iii)/(iv) $= 100$: re-planning after 5 of the 50 actions throws away 90% of every
chunk, multiplying the overhead by another 10. Diffusion Policy's move from 100 DDPM steps to about 10 DDIM steps
divides (i)–(iii) by 10 in the same accounting: at 100 steps a re-planning controller like
(iii) would need 30 TFLOP/s, which is why no diffusion policy runs its training sampler at
decision time and why the 1 / 4 / 16-step rows in §7 are the knob every paper reports.

</details>

<details><summary>Problem (planning) part (b): what a planner costs per decision</summary>

(i) One-step predictions per decision: $S \cdot H_p \cdot \text{iters} = 512 \cdot 10 \cdot 8 = 40{,}960$.

(ii) The dynamics MLP does $128 \cdot 256 + 256 \cdot 256 + 256 \cdot 64 = 32{,}768 + 65{,}536 + 16{,}384 = 114{,}688$
multiply-accumulates per prediction, so $40{,}960 \times 114{,}688 \approx 4.7 \times 10^{9}$ MACs
($9.4 \times 10^{9}$ FLOPs) per decision, before the encoder and the normalisations.

(iii) A BFS-7 episode solved optimally with `execute = 1` makes 7 decisions:
$7 \times 40{,}960 = 286{,}720$ predictions (about $3.3 \times 10^{10}$ MACs).

(iv) TD-MPC2's defaults: $512 \cdot 3 \cdot 6 = 9{,}216$ predictions per decision, 4.4× fewer,
because its learned terminal value lets it plan 3 steps instead of 10.

BC decides with one forward pass of the encoder on two frames plus the head: about
$1.5 \times 10^{6}$ MACs per frame (the two convolutions and the MLP) and $7 \times 10^{4}$ for
the head, roughly $3 \times 10^{6}$ MACs in total. The planner spends about 1,500 times more
arithmetic per action, and buys with it the ability to act with no policy at all, which is
the trade every model-based method makes.

</details>

<details><summary>Problem (planning) part (c): sum versus min</summary>

With a min cost, any sampled sequence $\sigma$ whose rollout satisfies $z_t = z_g$ for some
$t \le H_p$ has $`\min_t \|z_t - z_g\|^2 = 0`$, the global minimum, whatever $\sigma_1$ is: a
sequence that steps away from the goal first and arrives at step $H_p$ scores the same as one
that arrives at step $d_\text{BFS}$. All such sequences are elites, eq. 14 refits $p_1$ to the
*mixture* of their first actions, and MPC executes a draw from that mixture (or the first
action of whichever zero-cost sequence happened to be sorted first), so the controller
wanders and the length ratio grows. With the sum cost of eq. 13 a sequence that reaches
$z_g$ at step $k$ and then plays `stay` (a no-op at the goal, so $z_t = z_g$ for $t \ge k$)
has cost $`\sum_{t < k} \|z_t - z_g\|^2`$, which strictly decreases as $k$ decreases: arriving
one step earlier removes one positive term. The cheapest sequences are therefore the ones
that arrive soonest and park, and their first actions are the distance-reducing ones.

</details>

## References

1. L. Chen, K. Lu, A. Rajeswaran, K. Lee, A. Grover, M. Laskin, P. Abbeel, A. Srinivas, I. Mordatch. *Decision Transformer: Reinforcement Learning via Sequence Modeling.* NeurIPS 2021. https://arxiv.org/abs/2106.01345
2. M. Janner, Q. Li, S. Levine. *Offline Reinforcement Learning as One Big Sequence Modeling Problem.* NeurIPS 2021. https://arxiv.org/abs/2106.02039
3. S. Reed et al. *A Generalist Agent.* TMLR 2022. https://arxiv.org/abs/2205.06175
4. C. Chi, Z. Xu, S. Feng, E. Cousineau, Y. Du, B. Burchfiel, R. Tedrake, S. Song. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* RSS 2023. https://arxiv.org/abs/2303.04137
5. K. Black et al. *π0: A Vision-Language-Action Flow Model for General Robot Control.* arXiv:2410.24164, 2024. https://arxiv.org/abs/2410.24164
6. T. Z. Zhao, V. Kumar, S. Levine, C. Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware.* RSS 2023. https://arxiv.org/abs/2304.13705
7. M. Andrychowicz et al. *Hindsight Experience Replay.* NeurIPS 2017. https://arxiv.org/abs/1707.01495
8. D. Ghosh, A. Gupta, A. Reddy, J. Fu, C. Devin, B. Eysenbach, S. Levine. *Learning to Reach Goals via Iterated Supervised Learning.* ICLR 2021. https://arxiv.org/abs/1912.06088
9. S. Emmons, B. Eysenbach, I. Kostrikov, S. Levine. *RvS: What is Essential for Offline RL via Supervised Learning?* ICLR 2022. https://arxiv.org/abs/2112.10751
10. N. Hansen, H. Su, X. Wang. *TD-MPC2: Scalable, Robust World Models for Continuous Control.* ICLR 2024. https://arxiv.org/abs/2310.16828
11. M. Assran et al. *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning.* arXiv:2506.09985, 2025. https://arxiv.org/abs/2506.09985
12. G. Zhou, H. Pan, Y. LeCun, L. Pinto. *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning.* arXiv:2411.04983, 2024. https://arxiv.org/abs/2411.04983
13. D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap. *Mastering Diverse Domains through World Models.* arXiv:2301.04104, 2023. https://arxiv.org/abs/2301.04104
14. J. Schrittwieser et al. *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model.* Nature 588, 2020. https://arxiv.org/abs/1911.08265
15. R. Y. Rubinstein. *The Cross-Entropy Method for Combinatorial and Continuous Optimization.* Methodology and Computing in Applied Probability 1, 1999. https://doi.org/10.1023/A:1010091220143
16. Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le. *Flow Matching for Generative Modeling.* ICLR 2023. https://arxiv.org/abs/2210.02747
17. X. Liu, C. Gong, Q. Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023. https://arxiv.org/abs/2209.03003
18. J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. https://arxiv.org/abs/2006.11239
19. J. Song, C. Meng, S. Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021. https://arxiv.org/abs/2010.02502
20. G. Williams, N. Wagener, B. Goldfain, P. Drews, J. M. Rehg, B. Boots, E. A. Theodorou. *Information Theoretic MPC for Model-Based Reinforcement Learning.* ICRA 2017. https://ieeexplore.ieee.org/document/7989202
21. D. Brandfonbrener, A. Bietti, J. Buckman, R. Laroche, J. Bruna. *When does return-conditioned supervised learning work for offline reinforcement learning?* NeurIPS 2022. https://arxiv.org/abs/2206.01079
