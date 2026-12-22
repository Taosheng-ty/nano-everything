# Module 9: Mixture of Experts

*Part of [nano-everything](../../README.md), module 9. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

The dense SwiGLU FFN in every block of your `TransformerLM` becomes a sparse layer: many
experts, a learned router that sends each token to its top-$k$ experts, and the machinery
that makes that trainable and fast. You build the router and the gating function, the sorted
dispatch that production kernels are built on, the Switch auxiliary loss and the capacity
factor, DeepSeek's shared experts and auxiliary-loss-free bias controller, sparse upcycling
from the dense checkpoint, and (optionally) an expert-parallel layer that moves tokens
between GPUs with all-to-all. Then you train eight TinyStories models on one GPU (about two
GPU-hours for the full set) and compare them honestly against the dense base model: at equal
steps, at equal FLOPs per token, at equal memory, and at equal wall-clock. Budget about
twelve hours plus waiting.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Experts and the router](#1-experts-and-the-router) ·
[§2 Sorted dispatch](#2-sorted-dispatch) ·
[§3 Load balancing](#3-load-balancing) ·
[§4 DeepSeekMoE: fine-grained, shared, aux-loss-free](#4-deepseekmoe-fine-grained-shared-aux-loss-free) ·
[§5 The MoE language model and sparse upcycling](#5-the-moe-language-model-and-sparse-upcycling) ·
[§6 (optional) Expert parallelism](#6-optional-expert-parallelism) ·
[§7 Experiments](#7-experiments) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- count total versus active parameters and FLOPs per token for any MoE from its shapes, and
  do it for DeepSeek-V3 and Mixtral (the written problem of §1; the tests check the module's
  own shapes);
- implement top-$k$ gating with a selection bias, and say exactly where the router's gradient
  comes from and why an unselected expert can never recover on its own;
- turn the naive per-expert loop into a sorted dispatch that is the same function to float
  precision, including gradients and token dropping, and read a grouped-GEMM kernel as that
  permutation;
- derive the Switch load-balancing loss, its minimiser and its gradient, and show why the
  bias-based alternative leaves the LM gradient untouched;
- initialise an MoE from a dense checkpoint so that it computes the dense function exactly at
  step 0, and judge an upcycling result against the only fair baseline;
- write the four all-to-alls of expert parallelism and compute the bytes they move per token.

**Budget.** Points are coding + written; hours assume you have done the base module.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Experts and the router | 2 + 2 | 2 | CPU |
| §2 Sorted dispatch | 3 + 1 | 2 | CPU |
| §3 Load balancing | 3 + 3 | 2 | CPU |
| §4 DeepSeekMoE | 3 + 2 | 2 | CPU |
| §5 Model and upcycling | 3 + 1 | 1.5 | CPU |
| §6 Expert parallelism | (3 optional) + 2 | 2 | 2 GPUs for the optional code part; the written part needs none |
| §7 Experiments | 4 | 1 + waiting | about 2 GPU-hours (one H200) |
| **Total** | **21 + 11 = 32** (3 code points optional) | ~13 | |

---

## 0. Why a researcher should build this

Most frontier open models since Mixtral are MoEs: DeepSeek-V2 and V3 [7, 8], Qwen3-235B-A22B
[13], Llama 4, Kimi K2, gpt-oss [16]. The "A22B" in those names is the whole idea: 235B
parameters stored, 22B used per token. Understanding the layer is a few hundred lines.
Understanding *why it is hard* is what this module is for, and each difficulty leaks into
research:

| Idea | Where it shows up in your experiments |
|---|---|
| Top-$k$ routing [1, 2, 5] | why "parameter count" stopped meaning anything; active versus total parameters, and which one each paper quotes |
| Dispatch [11] | why MoE kernels are grouped GEMMs and why small batches hurt MoE inference |
| Load balancing [2, 3, 4] | expert collapse; why the aux-loss coefficient is a hyperparameter you must tune, and what the capacity factor drops |
| Fine-grained and shared experts [6] | the DeepSeekMoE design (DeepSeek-V2/V3, Qwen1.5-MoE); Mixtral, Qwen3-MoE and gpt-oss route without a shared expert |
| Aux-loss-free balancing [9, 8] | DeepSeek-V3's bias controller: balance (almost) without a gradient |
| Upcycling [10, 14] | how to turn a dense checkpoint you already have into an MoE, and why the gain is slow to arrive |
| Expert parallelism [15, 17] | why MoE training and serving need all-to-all and what it costs per token |

![Figure 1](results/fig_dispatch_flow.png)

*Figure 1. One MoE layer on twelve tokens with four experts and $k = 2$. The router scores every
expert for every token; the two highest scores are selected (coloured). The sorted dispatch
of §2 flattens the 24 assignments, stable-sorts them by expert into one contiguous slice per
expert (here with counts `9, 6, 5, 4`), runs each expert once on its slice, and
`index_add_`-s each result back to its token with the gate weight. The traced token goes to two experts and
returns to one output row.*

The base model has none of this. Its training loop, data pipeline and checkpoints are all
reused; only `layer.ffn` changes.

**Recommended path.** §1 through §5, then §7. §6's code is optional and needs two GPUs; its
written part does not.

---

## 1. Setup

```
nano_everything/moe/skeleton.py    ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/moe/reference.py   ← full solution; peek only after a section passes
nano_everything/moe/train.py       ← training CLI (dense or MoE), §7
nano_everything/moe/plots.py       ← builds modules/09_moe/results.md and its figures from the runs
nano_everything/moe/play.py        ← generate from a trained MoE and print its routing (Try it)
modules/09_moe/experiments.sh      ← the eight reference runs of §7, back to back
modules/09_moe/make_showcase.py    ← scored gallery (modules/09_moe/results/showcase.md)
modules/09_moe/make_figures.py     ← Figures 1, 2 and 3 of this handout
modules/09_moe/make_skeleton.py    ← regenerates the skeleton from the reference
modules/09_moe/test_moe.py         ← the grader, one group per section
modules/09_moe/README.md           ← this handout (handout.pdf is the same text typeset)
modules/09_moe/results.md          ← numbers and figures from the reference runs
```

Select the implementation with an environment variable:

```bash
MOE_IMPL=skeleton  python -m pytest modules/09_moe/test_moe.py -k "gating or router_shapes"   # your code
MOE_IMPL=reference python -m pytest modules/09_moe/test_moe.py                                # sanity check the grader
```

The model always comes from `nano_everything.core.modules` (the base model). Tests run on CPU
in a few seconds at toy sizes ($d_\text{model} = 32$, 4 experts of $d_\text{ff} = 16$); the §6
test needs two GPUs and skips otherwise.

**Workflow.** Read the section, open the functions it names in `moe/skeleton.py`. Each stub
has a docstring that is the spec (arguments with shapes, return value, pitfalls the tests
catch) and a `# TODO` block listing the steps the reference takes and the grader command.
Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's
takeaway. Written parts of a problem go in a notebook or text file of your own; the answers
are in Appendix D, so check yourself only after writing.

**Notation.** $T$ tokens in the current forward (the batch flattened, $T = B \cdot L$ for $B$
sequences of length $L$), $d = d_\text{model}$, $E$ experts, $k$ experts per token,
$d_e$ the hidden width of one expert (`d_ff_expert`), $d_\text{ff}$ the dense FFN's hidden
width, $x_t \in \mathbb{R}^{d}$ the input to the layer at token $t$, $W \in \mathbb{R}^{E \times d}$
the router, $\ell_t = W x_t$ the router logits, $p_t = \mathrm{softmax}(\ell_t)$ the router
probabilities, $S_t$ the set of selected experts, $w_{t,e}$ the gate weight, $F_e$ the
$e$-th expert (a SwiGLU), $n_e$ the number of assignments to expert $e$ in the batch,
$f_e = n_e / (T k)$ its load fraction, $P_e = \frac{1}{T}\sum_t p_{t,e}$ its mean probability,
$b \in \mathbb{R}^{E}$ the selection bias, $\gamma$ its update rate, $c_f$ the capacity
factor. Rows of weight matrices are output units, as in `nn.Linear`: `w1.weight` is
$(d_\text{ff}, d)$ and `w2.weight` is $(d, d_\text{ff})$.

**Parameter accounting used throughout.** A SwiGLU with hidden width $h$ has $3 d h$
parameters (`w1`, `w3`: $d \to h$; `w2`: $h \to d$). The dense FFN has
$3 \cdot 512 \cdot 1344 = 2{,}064{,}384$ parameters per layer. An MoE with $E$ experts of width
$d_e$ and top-$k$ routing has $E \cdot 3 d d_e$ *total* and $k \cdot 3 d d_e$ *active* FFN
parameters per token, plus $E d$ for the router. Two matchings matter:

| configuration | total FFN params / layer | active / token | FFN FLOPs / token |
|---|---|---|---|
| dense, $d_\text{ff} = 1344$ | 2.06M | 2.06M | 4.1M |
| **active-matched**: $k d_e = d_\text{ff}$ (8 × 672, top-2) | 8.26M | 2.06M | 4.1M (same as dense, 4× the parameters) |
| **total-matched**: $E d_e = d_\text{ff}$ (8 × 168, top-2) | 2.06M | 0.52M | 1.0M (same memory, a quarter of the FLOPs) |
| DeepSeekMoE (8 × 336, top-2, + 1 shared × 672) | 5.16M | 2.06M | 4.1M |
| copy-upcycled (8 × 1344, top-2) | 16.5M | 4.13M | 8.3M (two dense FFNs per token) |

`param_breakdown(model)` in the reference computes total and active counts for the whole
model; the whole-model numbers (22.7M dense, 47.5M / 22.7M active-matched, 80.5M / 31.0M
upcycled) are rederived in Appendix D.

---

## §1 Experts and the router

**Background.** Shazeer et al. [1] made the FFN conditional: a router scores every expert
for every token, the top-$k$ experts run, and their outputs are combined with the router's
probabilities as weights. Switch [2] showed $k = 1$ works; Mixtral [5] uses $k = 2$ of 8 and
takes a softmax over the two selected logits, which is the same thing as renormalising their
softmax-over-all probabilities to sum to 1; Switch keeps the raw probability so the gate still
carries the router's confidence. The router is one bias-free linear map,

```math
\ell_t = W x_t \in \mathbb{R}^{E}, \qquad p_{t} = \mathrm{softmax}(\ell_t),
\qquad (1)
```

and selection and gating are

```math
S_t = \mathrm{top\text{-}k}_e\big(\ell_{t,e} + b_e\big), \qquad
w_{t,e} = \frac{p_{t,e}}{\sum_{e' \in S_t} p_{t,e'}} \;\; (\text{renormalised}) \quad\text{or}\quad w_{t,e} = p_{t,e} \;\; (\text{raw}),
\qquad (2)
```

where $b = 0$ until §4. The layer output is the gated sum of the selected experts plus, in
the DeepSeek design of §4, the ungated sum of $n_s$ shared experts:

```math
y_t = \sum_{e \in S_t} w_{t,e}\, F_e(x_t) \;+\; \sum_{s = 1}^{n_s} F^{\text{sh}}_s(x_t),
\qquad F_e(x) = W_{2,e}\big(\mathrm{silu}(W_{1,e} x) \odot W_{3,e} x\big).
\qquad (3)
```

Only $k$ of the $E$ experts touch a given token, which is where the parameter and FLOP
accounting of the Setup table comes from:

```math
N_\text{total} = E \cdot 3 d d_e + n_s \cdot 3 d d_s + E d, \qquad
N_\text{active} = k \cdot 3 d d_e + n_s \cdot 3 d d_s + E d, \qquad
\text{FLOPs/token} \approx 2 N_\text{active}.
\qquad (4)
```

DeepSeek-V3 [8] replaces the softmax with an independent sigmoid per expert (§4); this
module keeps the softmax throughout. The experts themselves are plain FFNs, here the repo's
SwiGLU.

![Figure 2](results/fig_param_accounting.png)

*Figure 2. FFN parameters per layer, to scale, for the five configurations trained in §7. Blue
blocks are the two experts a given token runs through, grey blocks are stored but idle for
that token, amber is the always-on shared expert. Active-matched and DeepSeekMoE have the
dense model's FLOPs per token with four and two and a half times its parameters;
total-matched has the dense model's memory and a quarter of its FLOPs; copy-upcycling runs
two full dense FFNs per token.*

**Spec.** `topk_gating(logits, k, renormalize=True, selection_bias=None)` returns
`(weights (T, k), indices (T, k), probs (T, E))`: `probs` is always the softmax over all
experts (the balancing loss needs it), selection uses `logits + selection_bias` when a bias
is given, weights are the selected probabilities, renormalised or not, in the logits' dtype.
`Router(d_model, num_experts)` is a bias-free linear map with std 0.02 init and a
`selection_bias` buffer; `Router.forward(x (T, d)) → (T, E)`. `MoELayer._forward_naive(x,
weights, indices)` loops over experts: find the tokens that selected expert $e$ with
`nonzero`, run it on them, accumulate `weight · expert(x)` with `index_add_`.
`MoELayer.forward(x (..., d))` flattens, routes, dispatches, adds shared experts, records
`stats` (tokens per expert, total assignments $T k$, dropped tokens), computes the §3 losses
into `self.aux_loss` and `self.z_loss`, and in training mode calls the §4 bias update.

> **Problem (router): Experts and the router (2 + 2 points)**
>
> (a) Implement `topk_gating`, `Router.forward`, `MoELayer._forward_naive` and
> `MoELayer.forward` (dispatch `"naive"` only for now; call the §3 loss functions, which may
> return zeros until §3) (2 points). **Deliverable:** code in `nano_everything/moe/skeleton.py`
> passing
> ```bash
> MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k "gating or router_shapes or naive_forward or selection_bias"
> ```
> `test_topk_gating_renormalized_and_raw` checks eq. 2 on a hand-made logit matrix in both
> modes and that $k = 1$ with renormalisation is a hard gate of weight exactly 1;
> `test_selection_bias_changes_routing_but_not_probs` checks that the bias moves the selected
> set but neither `probs` nor the gathered weights; `test_naive_forward_shape_and_sparsity`
> zeroes the unselected experts' weights and requires an identical output.
>
> (b) *Written: active versus total parameters at DeepSeek-V3 and Mixtral shapes* (2 points).
> DeepSeek-V3 has $d = 7168$, 256 routed experts of $d_e = 2048$, one shared expert of
> $d_s = 2048$, $k = 8$, and 58 MoE layers (61 layers, the first 3 dense with
> $d_\text{ff} = 18{,}432$). Mixtral 8x7B has $d = 4096$, 8 experts of $d_e = 14{,}336$, $k = 2$,
> no shared expert, and 32 MoE layers. For each model give, per MoE layer, the parameters of
> one expert, the total FFN parameters (routed + shared + router, eq. 4), the active FFN
> parameters per token, and the FFN FLOPs per token; then the total and active FFN parameters
> summed over all MoE layers. Round to two significant figures. The papers report 671B total /
> 37B active (V3) and 47B / 13B (Mixtral); V3's vocabulary is 129,280 and Mixtral's 32,000: say
> in one sentence where the rest of each model's parameters are. **Deliverable:** a table with one row per model and six columns, and the
> sentence.

**Notice.** Count the router's gradient sources. The top-$k$ selection is an `argmax`: no
gradient flows through *which* experts were chosen. The router learns from exactly two
places: (i) the gate weight multiplying each selected expert's output, so
$\partial \mathcal{L} / \partial \ell_{t,e}$ is non-zero only for the $k$ experts that ran,
and only tells the router "weight this one up or down", never "you should have picked a
different one"; and (ii) whatever balancing loss you add in §3. This is why the gate must be
*multiplied in* (a router that output hard 0/1 gates would receive no gradient at all), and
it is why routing collapses without balancing: an expert that is never selected gets no
gradient through (i), so nothing in the LM loss can ever bring it back. Keep this picture in
mind in §3 and §4; everything there is engineering around source (ii).

---

## §2 Sorted dispatch

**Background.** The naive loop launches $E$ differently shaped matmuls per layer and
gathers with boolean masks. Production MoE kernels (MegaBlocks [11], vLLM's `fused_moe`,
DeepEP [15]) do one thing instead: permute tokens so each expert's inputs are contiguous, run
a *grouped GEMM* (one kernel, $E$ problems of different sizes), permute back. The PyTorch
version of that is a stable sort of the $T k$ assignments by expert id, as in Figure 1. The
expected size of expert $e$'s problem is the batch's only free variable,

```math
\mathbb{E}[n_e] = \frac{T k}{E} \quad \text{under balance}, \qquad
\text{so one decode step of } B \text{ sequences gives each expert } \frac{B k}{E} \text{ rows},
\qquad (5)
```

which is the quantity that decides whether an expert's matmul is compute-bound or a weight
read (see the written part and the Notice).

**Spec.** `MoELayer._forward_sorted(x, weights, indices)`: flatten assignments to `(T·k,)`
expert ids, token ids and gate weights; `torch.sort(stable=True)` by expert id; `bincount`
gives each expert's slice; gather inputs once; run each expert on its contiguous slice;
multiply by the gate weight and `index_add_` back to the owning token. Must equal the naive
loop to float precision, including gradients, for any $k$, with shared experts, and under
the capacity factor of §3.

> **Problem (dispatch): Sorted dispatch (3 + 1 points)**
>
> (a) Implement `MoELayer._forward_sorted` (3 points). **Deliverable:** code passing
> ```bash
> MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k "sorted_dispatch or batched_input"
> ```
> `test_sorted_dispatch_equals_naive` is parametrised over $`k \in \{1, 2, 3, 4\}`$ with and
> without a shared expert and compares outputs to 1e-5 and `tokens_per_expert` exactly;
> `test_sorted_dispatch_gradients_match_naive` compares every parameter gradient to 1e-4 and
> requires the router to receive one.
>
> (b) *Written: rows per expert at decode* (1 point). A serving engine decodes a batch of
> $B = 64$ sequences, one token each, through one MoE layer. Using eq. 5, how many rows does
> each expert see on average for DeepSeek-V3 ($E = 256$, $k = 8$) and for Mixtral ($E = 8$,
> $k = 2$)? One V3 expert holds $3 \cdot 7168 \cdot 2048$ weights stored in FP8 (one byte
> each): how many FLOPs does the layer do per byte of expert weight read at $B = 64$, and
> how large must $B$ be for every V3 expert to see 128 rows? **Deliverable:** the four
> numbers with the formula for each, and one sentence on what this means for MoE decode.

**Notice.** Why stable sort? Capacity-based dropping (§3) keeps the *earliest* tokens per
expert, and the expert-parallel layer (§6) relies on tokens arriving grouped by source rank
in a known order. A stable sort gives you both for free; an unstable one makes dropping
non-deterministic across runs, which is a real reproducibility bug in several public
implementations.

Then notice what this does to inference. In Module 1 (`modules/01_engine/README.md`),
decode is memory-bound and batching amortises weight reads. With MoE, a batch of 64 tokens
and 8 top-2 experts sends about 16 tokens to each expert: every expert's weights are read
for a tiny matmul. MoE inference wants *large* batches per expert, which is why expert
parallelism and large-batch serving go together, and why small-batch MoE decode is slow per
active parameter.

---

## §3 Load balancing

**Background.** Left alone, routers collapse: a few experts get good early, attract more
tokens, get better, and the rest atrophy (§1's Notice says why nothing pulls them back).
GShard and Switch [3, 2] impose an *expert capacity*: at most

```math
C = \Big\lceil c_f \cdot \frac{T k}{E} \Big\rceil
\qquad (6)
```

assignments per expert per batch, the rest dropped (the token keeps only its residual path
and, in §4, its shared experts). This gives fixed-shape tensors for TPUs and bounds the worst
case; MegaBlocks' "dropless" MoE [11] removed the need on GPUs, and this module is dropless
by default. Switch adds an auxiliary loss on the load,

```math
\mathcal{L}_\text{aux} = E \sum_{e = 1}^{E} f_e\, P_e, \qquad
f_e = \frac{1}{T k} \sum_t \sum_{j = 1}^{k} [\,S_{t,j} = e\,], \qquad
P_e = \frac{1}{T} \sum_t p_{t,e},
\qquad (7)
```

where $f_e$ is the hard fraction of assignments and $P_e$ the mean router probability. It is
minimised at 1 when both are uniform and its gradient (through $P_e$ only) pushes probability
off busy experts: differentiating through the softmax,

```math
\frac{\partial \mathcal{L}_\text{aux}}{\partial \ell_{t,e}}
= \frac{E}{T}\, p_{t,e} \Big( f_e - \sum_{e'} f_{e'}\, p_{t,e'} \Big),
\qquad (8)
```

so an expert whose load $f_e$ is above the token's own load-weighted average has its logit
pushed down, and an underloaded one pushed up, in proportion to how much probability the
token already gives it. ST-MoE [4] adds a *z-loss*,

```math
\mathcal{L}_z = \frac{1}{T} \sum_t \Big( \log \sum_e e^{\ell_{t,e}} \Big)^2,
\qquad (9)
```

to keep the logits small for numerical stability in low precision (off by default here).

![Figure 3](results/fig_capacity_load.png)

*Figure 3. Assignments per expert in one training batch of this module ($T k = 64 \cdot 256
\cdot 2 = 32{,}768$ over 8 experts) against the mean $T k / E = 4096$ and the capacity line
of eq. 6 at $c_f = 1.25$. Left: a balanced layer drops nothing. Right: a collapsed layer with
the shares sketched after the no-aux-loss run of §7 (busiest expert 32%) would lose 23% of
all assignments to capacity. Shares are schematic; the measured ones are in §7.*

**Spec.** `switch_load_balancing_loss(probs, indices, E)` is eq. 7 (unscaled; the layer
multiplies by `aux_loss_coef`); `router_z_loss(logits)` is eq. 9. Capacity lives in both
dispatch paths: `expert_capacity(T)` is `None` when dropless, otherwise eq. 6; each expert
keeps its first `cap` assignments in token order, `stats.dropped_tokens` counts the rest,
and dropped tokens contribute zero output. In the naive path "first in token order" is what
`nonzero` gives you for free. In the sorted path it is also what a *stable* sort gives you,
but you still need each assignment's rank within its expert's slice:
`rank = position - (cumsum(counts) - counts)[expert]`, then keep `rank < cap`. The earliest
tokens in the sequence survive; the later ones are dropped (Switch/GShard semantics).

> **Problem (balancing): Load balancing (3 + 3 points)**
>
> (a) Implement `switch_load_balancing_loss` and `router_z_loss`, and the capacity logic in
> both dispatch paths (3 points). **Deliverable:** code passing
> ```bash
> MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k "aux_loss or z_loss or capacity or dropless"
> ```
> `test_switch_aux_loss_hand_cases` checks eq. 7 on four hand cases, including that with
> $k = 2$ every slot is counted (the loss is 1.6, not 2.4);
> `test_aux_loss_gradient_pushes_probability_off_busy_experts` is eq. 8 with everyone routed
> to expert 0; `test_capacity_keeps_earliest_tokens_top2` isolates one expert at a time and
> requires the served tokens to be exactly the first `cap` that chose it, in both paths.
> Depends on §2: the capacity tests run both dispatch paths and compare them, so they fail
> with `NotImplementedError` until `_forward_sorted` exists.
>
> (b) *Written: the form and the minimiser of the auxiliary loss* (2 points). (i) Show that
> if the hard load equals the soft load, $f_e = P_e$ for all $e$, then
> $\mathcal{L}_\text{aux} = E \sum_e P_e^2 \ge 1$ with equality if and only if $P$ is
> uniform. (ii) Derive eq. 8 from eq. 7 by differentiating through the softmax, treating
> $f$ as a constant, and state the sign of the gradient for an expert whose $f_e$ is above
> the load-weighted average. (iii) Say in one sentence why the loss is written with the hard
> $f_e$ at all rather than as $E \sum_e P_e^2$. **Deliverable:** a derivation of at most ten
> lines plus the sentence.
>
> (c) *Written: what the capacity factor would have dropped* (1 point). The §7 runs use
> batches of $64 \times 256$ tokens with $E = 8$, $k = 2$. Compute the capacity of eq. 6 at
> $c_f = 1.25$ and at $c_f = 1.0$. In the no-aux-loss run the busiest expert of layer 3 took
> 32% of the assignments: how many of its assignments would each capacity have dropped, and
> what fraction of *all* assignments in the batch is that? **Deliverable:** the two
> capacities and the two dropped counts with their fractions.

**Notice.** `test_aux_loss_gradient_pushes_probability_off_busy_experts` is the whole
mechanism in four lines: the loss is bilinear in a hard term you cannot differentiate and a
soft term you can, and the hard term acts as a *weight* on the soft term's gradient (eq. 8).
That structure, a non-differentiable statistic steering a differentiable proxy, is also how
REINFORCE-style estimators work, and it has the same failure mode: the coefficient. Too
small and experts collapse (§7 shows this on real training); too large and the router stops
caring about the LM loss. DeepSeek-V3 (§4) all but removes the coefficient.

---

## §4 DeepSeekMoE: fine-grained, shared, aux-loss-free

**Background.** DeepSeekMoE [6] made two changes that DeepSeek-V2/V3 and Qwen1.5-MoE build
on. *Fine-grained experts*: at the same parameter budget, more and smaller experts with
higher $k$ give combinatorially more ways to compose knowledge (8 of 672 → 16 of 336 at
$k = 4$ keeps the expert terms of $N_\text{total}$ and $N_\text{active}$ in eq. 4 fixed; only the
router's $E d$ doubles); this one spread
widely (Qwen3-MoE: 128 experts, top-8 [13]; gpt-oss-120b: 128, top-4 [16]). *Shared experts*: one
or two experts that every token always uses (the second sum of eq. 3), so common knowledge
does not have to be duplicated into every routed expert; this one stayed a DeepSeek-style
choice. Mixtral has none, Qwen3-MoE dropped the shared expert Qwen2-MoE had, and gpt-oss has
none. DeepSeek-V3 then replaced the Switch loss with *auxiliary-loss-free balancing* [9]: a
per-expert bias added to the routing scores *for selection only* (the $b_e$ of eq. 2),
nudged after every step,

```math
b_e \leftarrow b_e - \gamma\, \mathrm{sign}\big(n_e - \bar{n}\big), \qquad \bar{n} = \frac{1}{E} \sum_{e'} n_{e'},
\qquad (10)
```

with $\gamma = 0.001$ for the first 14.3T tokens of V3's pretraining and 0 for the last 500B
[8]. Almost no gradient and almost no coefficient: V3 keeps a *sequence-wise* balance loss
with coefficient $10^{-4}$ as a safety net against extreme imbalance inside one sequence, but
the batch-level balancing is done by the controller, so the LM loss is barely fought. V3's
gate is not a softmax either: it scores every expert with an independent *sigmoid* affinity,
selects the top-8 of 256 by affinity + bias, normalises the selected affinities to sum to 1
and scales them by 2.5; on top of that, *node-limited routing* lets a token's experts span at
most $M = 4$ nodes (§6).

**What this module does instead (SIMPLIFIED).** `topk_gating` keeps Mixtral's softmax:
`probs` and the gate weights come from the softmax over all experts, selection uses
`logits + selection_bias`, and the selected weights are renormalised. V3's bias controller is
grafted onto that gate; there is no sigmoid option, the aux-free run in §7 sets
`--aux_loss_coef 0` rather than keeping V3's $10^{-4}$ sequence-wise loss, and nothing limits
how many ranks a token's experts span. Read it as "V3's bias mechanism on Mixtral gating",
not as V3's router; Appendix A lists each difference and Appendix B sketches the
sigmoid-gate extension.

**Spec.** `MoELayer` with `num_shared > 0` adds ungated shared SwiGLUs of width
`d_ff_shared` to every token. `update_selection_bias(tokens_per_expert)` applies eq. 10
with `bias_update_rate` during training only, under `no_grad`; the bias itself is used for
selection in both train and eval (it is part of the router and is saved in the checkpoint).
`MoELayer.forward` passes the bias to `topk_gating` only when `bias_update_rate > 0`; with
the rate at 0 the buffer stays zero and is ignored. `topk_gating` already takes the bias for
selection; probabilities and weights stay bias-free.

> **Problem (deepseek): Shared experts and the bias controller (3 + 2 points)**
>
> (a) Implement `MoELayer.update_selection_bias` and make the shared-expert and fine-grained
> paths of `MoELayer` work (3 points). **Deliverable:** code passing
> ```bash
> MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k "shared_experts or fine_grained or bias_controller or selection_bias"
> ```
> Depends on §2: these tests build `MoELayer` with the default `dispatch="sorted"`.
> `test_fine_grained_matches_param_budget` checks eq. 4 for 4 × 32 top-1 against 8 × 16
> top-2. `test_bias_controller_equalizes_skewed_router` starts from a router that sends over
> 90% of tokens to expert 0 and requires the bias alone, after 400 forwards at $\gamma = 0.05$,
> to bring the busiest expert under 1.6× the mean without touching the router weights; it then
> switches to `eval()` and checks that the bias is still *used* for selection (load stays
> balanced) while no longer *updated*, and that zeroing the bias brings the skew back.
>
> (b) *Written: why the bias leaves the LM gradient alone* (2 points). Write the layer output
> of eq. 3 with the selection of eq. 2 and a non-zero bias $b$. Show that for any parameter
> $\theta$ of the model (router weights $W$ included), $\partial \mathcal{L}_\text{LM} /
> \partial \theta$ is identical to that of a layer with $b = 0$ that happened to select the
> same experts, i.e. $b$ appears nowhere in the gradient; say where the only dependence on
> $b$ sits and why it has zero derivative almost everywhere. Then write the one extra term
> the Switch loss adds to $\partial \mathcal{L} / \partial \theta$ at coefficient $\alpha$,
> using eq. 8. **Deliverable:** a derivation of at most ten lines.

**Notice.** The bias controller is an integral controller on load, running outside the
gradient. It balances *selection* while leaving *what the router believes* untouched, so the
router can keep expressing confident preferences that the gate weights honour. Watch the two
failure modes in your own runs: with the Switch loss, utilisation is flat but the aux term
never reaches zero and the LM loss pays for it; with the bias, load is flat and the LM loss
is no worse (V3 reports a gain at scale; in §7 the two runs are within 0.002 nats, inside
single-seed noise), but the bias has to be saved with the checkpoint and tuned for the batch
size ($\gamma$ is per step, and the load statistic is per batch).

---

## §5 The MoE language model and sparse upcycling

**Background.** The model is your `TransformerLM` with `layer.ffn` replaced in some or all
layers; `aux_loss()` sums the layers' balancing terms for the training loop. Sparse Upcycling
[10] is how to get an MoE without training from scratch: copy a dense checkpoint, make every
expert a copy of its FFN, add a fresh router, keep training. At step 0 the MoE computes
*exactly* the dense function, because every expert agrees and the renormalised gates sum
to 1:

```math
y_t = \sum_{e \in S_t} w_{t,e}\, F(x_t) = F(x_t) \sum_{e \in S_t} w_{t,e} = F(x_t),
\qquad (11)
```

so you start from the dense loss and the experts diverge from there. The Sparse Upcycling
paper did this for T5 and ViT; Qwen1.5-MoE-A2.7B was upcycled from Qwen-1.8B by partitioning
the dense FFN among fine-grained experts and adding noise [14]; Mixtral 8x7B is often
speculated, never confirmed by Mistral, to have been upcycled from Mistral 7B; Switch and
DeepSeek-V2/V3 were trained as MoEs from scratch. Our `"split"` mode partitions the dense
hidden units among fine-grained experts without the noise: with all $E$ experts selected and
unit gates the sum of the experts is the dense FFN again.

**Spec.** `MoETransformerLM(vocab, context, d_model, layers, heads, d_ff, MoEConfig)` swaps
`layers[i].ffn` for an `MoELayer` in `moe_layers` (default all); `aux_loss()` returns the
sum over the MoE layers of each layer's `aux_loss + z_loss` from the last forward (already
scaled by their coefficients), as a tensor on the model's device even when both coefficients
are zero; `expert_utilization()` returns
`(num_moe_layers, E)` fractions that sum to 1 per row; `num_active_params()` replaces each
MoE layer's parameter count by its active count. `upcycle_from_dense(dense_state_dict,
moe_model, mode)` copies every non-FFN tensor, then fills the experts by `"copy"` or
`"split"`; `routing_table(model, ids, layer)` returns the top-1 expert per token for the
specialization probe.

> **Problem (upcycling): The MoE language model and upcycling (3 + 1 points)**
>
> (a) Implement `MoETransformerLM.aux_loss`, `MoETransformerLM.expert_utilization` and
> `upcycle_from_dense` (3 points). **Deliverable:** code passing
> ```bash
> MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k "moe_lm or moe_layers_subset or upcycling or routing_table"
> ```
> `test_copy_upcycling_reproduces_dense_function` is eq. 11: the upcycled MoE's logits must
> equal the dense model's to 1e-5. `test_split_upcycling_partitions_hidden_units` checks the
> slices of `w1`, `w2` and that the experts sum to the dense FFN.
> `test_moe_lm_forward_aux_and_active_params` checks that the active-matched model's active
> parameters equal the dense model's plus the routers. `test_routing_table_shape` only exercises
> the provided `routing_table` helper through your `MoETransformerLM`.
>
> (b) *Written: the parameter table from shapes* (1 point). From the base model's shapes
> (vocabulary 10,000, $d = 512$, 4 layers, 16 heads, $d_\text{ff} = 1344$, untied embedding
> and LM head, RMSNorm gains of size $d$ before attention, before the FFN and at the output,
> attention with four $d \times d$ projections and no biases) derive the dense model's total
> parameter count and the total and active counts of the active-matched 8 × 672 top-2 model
> and of the copy-upcycled 8 × 1344 top-2 model, and check them against the §7 table.
> **Deliverable:** the five numbers with the arithmetic.

**Notice.** Upcycling exposes a symmetry problem: identical experts receive identical
gradients except through the router, so they only diverge as fast as the router learns to
separate them. That is why upcycled models need a long continued-training budget to beat the
dense model they came from, and why the result in §7 compares against *continuing to train
the dense model* for the same steps, which is the only fair baseline.

---

## §6 (optional) Expert parallelism

**Background.** With 256 experts nobody holds them all on one GPU. Expert parallelism places
$E / \text{world\textunderscore size}$ experts per rank and moves *tokens* to experts with an all-to-all:
exchange counts, send rows, bring outputs back. Megatron, DeepSpeed-MoE [17] and DeepSeek's
DeepEP [15] all run this pattern; DeepSeek-V3 spends a large share of its engineering on
overlapping these all-to-alls with compute. The bytes a token moves per MoE layer are set by
its fan-out and the activation widths,

```math
\text{bytes/token/layer} = k\, d\, (\beta_\text{dispatch} + \beta_\text{combine}),
\qquad (12)
```

where $\beta$ is the bytes per element of the activation sent each way (V3 dispatches in FP8,
$\beta = 1$, and combines in BF16, $\beta = 2$ [8]). Node-limited routing caps the number of
*nodes* a token's $k$ experts span at $M$, so at most $M$ copies of the token cross the
inter-node network however the $k$ experts are spread within nodes.

**Spec.** `ExpertParallelMoELayer(full_layer, group, rank, world_size)`: replicated router,
local experts, `all_to_all_single` for the per-rank counts, then the rows, then the
per-(rank, local expert) counts the receiver needs to regroup rows by expert; local expert
matmuls on contiguous slices; all-to-all back; gate-weighted `index_add_`. Four all-to-alls in
total (the docstring walks through them). Must equal the single-process `MoELayer` exactly.
The EP layer routes with `topk_gating` and no selection bias, so the equality is for a layer
with `bias_update_rate = 0` (the test's setting); wiring the §4 controller into it is left to
Appendix B.

> **Problem (expert_parallel): Expert parallelism, code part optional (3 + 2 points)**
>
> (a) *Optional, needs two GPUs.* Implement `ExpertParallelMoELayer.forward` (3 points).
> **Deliverable:** code passing
> ```bash
> MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k expert_parallel   # needs two visible GPUs
> ```
> `test_expert_parallel_matches_single_process` spawns two ranks with different token
> counts and compares each rank's output to the single-process layer to 1e-5.
>
> (b) *Written: all-to-all volume per token at DeepSeek-V3 shapes* (2 points). V3 has
> $d = 7168$, $k = 8$, 58 MoE layers, FP8 dispatch ($\beta = 1$ byte) and BF16 combine
> ($\beta = 2$ bytes), and node-limited routing with $M = 4$. Using eq. 12 give the dispatch
> bytes, the combine bytes and their sum per token per layer, the sum over the 58 MoE
> layers for one forward, and the upper bound on *inter-node* bytes per token per layer that
> $M = 4$ guarantees (dispatch and combine). A late-pretraining V3 step has 15,360 sequences
> of 4096 tokens: how many bytes does one forward's dispatch and combine traffic total?
> Round to two significant figures. **Deliverable:** the six numbers with the formula for
> each, and one sentence on why DeepSeek overlaps this traffic with compute rather than
> waiting for it.

**Notice.** Four all-to-alls per MoE layer per step in the reference (two tiny count
exchanges, two carrying activations; fused kernels merge the metadata into one exchange,
which is why papers say "two"), and the sizes of the two big ones depend on the routing
decisions of that batch, so they cannot be pre-planned. Compare with tensor parallelism in
Module 1 (`modules/01_engine/README.md`): two fixed-size all-reduces. EP is cheaper in bytes
when balanced and far worse when unbalanced, which is the systems reason load balancing
matters even when the loss does not care.

The aux loss bounds the per-expert load, not the per-token fan-out: with $E / \text{world\textunderscore size}$
experts per rank, a token's $k$ experts can sit on $k$ different ranks, and nothing in §3 or
§4 stops that. DeepSeek constrains it in the router itself: V2's *device-limited routing*
first picks the top $M = 3$ devices by affinity and selects experts only inside them; V3's
*node-limited routing* does the same over at most $M = 4$ nodes. Our router has no such
constraint (OMITTED; Appendix A), which is fine at two ranks and the first thing to add past
one node.

---

## §7 Experiments

All runs use the base-model recipe: TinyStories, 10k BPE, context 256, batch 64, AdamW
wd 0.01, one H200. The six from-scratch runs take 5,000 steps with cosine LR 1e-3 → 1e-4
(500 warmup); the two continued runs take 2,000 steps at 3e-4 → 3e-5 (100 warmup) from the
20,000-step base checkpoint (`data/base/ckpt/tinystories.pt`). The dense baseline is
retrained for 5,000 steps so comparisons are at equal steps. The tokenized TinyStories ids
come from `data/dlm/` (`python -m nano_everything.core.prepare_tinystories` writes them).

```bash
# the eight reference runs, back to back (about two hours total on one H200)
bash modules/09_moe/experiments.sh        # → data/moe/runs/<run_name>/{metrics.jsonl,final.pt}
python -m nano_everything.moe.plots       # → modules/09_moe/results.md
```

Each line of `modules/09_moe/experiments.sh` is one `moe/train.py` invocation, so you can run
any subset by hand; `--out_dir` and `--train_path` / `--val_path` override the data root if
you keep data elsewhere. The reference table below was produced from a 20k-step dense run
of the same recipe at batch 64 (`--max_lr 1e-3`); the released base checkpoint was trained
at batch 256, so your upcycling rows will differ slightly in absolute loss.

> **Problem (experiments): Eight matched runs (4 points)**
>
> Run the eight runs in `modules/09_moe/experiments.sh`: the dense baseline, the
> active-matched MoE, the total-matched MoE, the DeepSeekMoE configuration (fine-grained +
> shared), the no-aux-loss MoE (`--aux_loss_coef 0`) and the aux-free MoE
> (`--aux_loss_coef 0 --bias_update_rate 0.001`, V3's $\gamma$, without V3's $10^{-4}$
> sequence-wise loss) for 5k steps each, and upcycling versus continued dense training for 2k
> steps. **Deliverable:** `modules/09_moe/results.md` with the table, curves, utilisation plots
> and the specialization probe, plus one paragraph each on: (a) active-matched versus dense,
> (b) total-matched versus dense, (c) what happened without the aux loss, (d) whether
> upcycling beat continued dense training, with the honest caveats on parameter count, FLOPs
> per token and single-seed noise.

**Results from the reference runs** (full table and figures in `modules/09_moe/results.md`;
fixed 100-batch validation protocol, 5k steps unless noted):

| run | total / active params | val loss |
|---|---|---|
| dense (d_ff 1344) | 22.7M / 22.7M | 1.538 |
| MoE 8×672 top-2, active-matched | 47.5M / 22.7M | **1.491** |
| MoE 8×672, no aux loss | 47.5M / 22.7M | 1.500 |
| MoE 8×672, aux-free bias (γ = 0.001, no aux loss) | 47.5M / 22.7M | 1.493 |
| DeepSeekMoE 8×336 + 1 shared 672 | 35.1M / 22.7M | 1.531 |
| MoE 8×168 top-2, total-matched | 22.7M / 16.5M | 1.600 |
| dense, 20k ckpt + 2k steps | 22.7M / 22.7M | 1.3455 |
| upcycled 8×1344 top-2 from 20k ckpt, + 2k steps | 80.5M / 31.0M | **1.3420** |

![validation loss vs steps](results/val_loss_vs_steps.png)

*Figure 4. Validation loss (20 batches) against steps for the four equal-step runs. The
active-matched MoE leads from about step 1,500; total-matched trails throughout; DeepSeekMoE
tracks the dense model.*

![load-balancing variants](results/balance_val_loss.png)

*Figure 5. The same curve for the three balancing variants of the 8 × 672 model: aux loss,
nothing, and the bias controller. The three are indistinguishable at this scale; the
differences are in Figures 6 and 7, not here.*

![final utilisation](results/final_utilization.png)

*Figure 6. Fraction of assignments per expert and layer in the last validation batch. The
aux-loss, bias-controller and DeepSeekMoE runs sit on the uniform line (dashed, 1/8); the
no-aux run has layer 3 sending 32% of its tokens to one expert and 1.2% to another.*

![utilisation over training](results/utilization_over_training.png)

*Figure 7. Layer-0 utilisation over the 5,000 steps (colour = fraction of assignments). With
the aux loss or the bias the heatmap is flat from the first few hundred steps; without
either, two experts take a lasting lead and the gap never closes.*

- (a) *Active-matched MoE beats dense* by 0.047 nats at equal steps and equal FLOPs per
  token: the 4× FFN parameters are doing work. The price is throughput: on an idle GPU the
  microbenchmark gives 169k training tok/s for the MoE (sorted dispatch; the naive loop is
  165k) against 213k for dense, so the MoE's 5k steps cost about as much wall-clock as 6.3k
  dense steps. We did not run the dense model for 6.3k steps, so this handout makes no
  equal-wall-clock claim; the training-time columns in `modules/09_moe/results.md` were
  measured on a shared GPU and are not usable for that either.
- (b) *Total-matched MoE loses* to dense by 0.062: same memory, a quarter of the FFN compute
  per token. MoE buys quality with parameters, not with sparsity per se.
- (c) *Without the aux loss, utilisation drifts*: layer 3's busiest expert takes 32% of
  tokens and the least-used 1.2% (vs 15% / 10.7% with the loss), yet validation loss is only
  0.009 worse. At this scale collapse is partial and the LM loss barely notices; the cost
  shows up in wasted parameters and, at EP scale, in all-to-all imbalance (eq. 12 is paid
  per token whatever the balance, but the busiest rank sets the step time). The aux-free
  bias controller balances as tightly as the loss (max share 13%) with no loss coefficient
  ($\gamma = 0.001$ is still a knob) and matches its validation loss to 0.0014 nats.
- (d) *Upcycling edges out continued dense training* by 0.0035 nats after 2k steps from the
  same 20k checkpoint. Honest reading: this is not a FLOP-matched comparison. The upcycled
  model has about 3.5× the parameters (80.5M vs 22.7M) and, because "copy" upcycling keeps
  $d_e = d_\text{ff} = 1344$ with top-2 routing, it runs *two* full dense FFNs per token: 2× the
  dense FFN FLOPs (31.0M vs 22.7M active parameters). And 0.0035 nats is inside what a single
  seed can explain (`modules/09_moe/results.md` puts the noise floor near 0.01). So the result
  is "no worse than dense at 2k steps, for a lot more parameters and compute", not a win. The
  experts have barely diverged in 2k steps (the symmetry problem from §5), and the paper's
  gains need far longer continued training.
- The DeepSeekMoE configuration (fine-grained + shared) sits between dense and the
  active-matched MoE here, consistent with having half the routed parameters of the 8×672
  model (38% fewer FFN parameters in total once the shared expert is counted); its advantages
  are about expert *combinations* at large $E$, which 8 experts cannot show.
- Specialization probe (layer 0, top-1): experts split cleanly on token *type* before
  anything semantic. Three experts take almost only space-prefixed words (92–95%), two take
  most punctuation (27% and 43% of their tokens), one small expert (5% share) holds a mixed
  bag. This is the standard finding (Mixtral paper §5 [5]): routing is lexical and
  syntactic, not topical.

![upcycling vs continued dense](results/upcycling.png)

*Figure 8. The two continued runs from the 20k-step dense checkpoint. The upcycled model
starts at the dense loss (eq. 11), dips below it, and the two curves cross twice in 2,000
steps: the 0.0035-nat final gap is noise-sized.*

![validation loss vs wall-clock](results/val_loss_vs_time.png)

*Figure 9. The equal-step runs against wall-clock minutes on a GPU shared with other jobs
(indicative only; the idle-GPU microbenchmark in `results.md` is the throughput reference).
The active-matched MoE needs about 45% more minutes for its 5,000 steps than dense (28.1
against 19.4 in `modules/09_moe/results.md`).*

**Notice.** Read the loss-vs-steps and loss-vs-time plots together. At equal steps the
active-matched MoE should win: it has four times the FFN parameters for the same FLOPs per
token. At equal wall-clock the gap shrinks on one GPU (about 20% fewer tokens per second in
the microbenchmark), because the sorted dispatch in Python launches 8 expert matmuls per
layer and a grouped GEMM would not. This is the whole MoE bargain in one picture: parameters
are cheap, tokens per second depend on how well the dispatch is engineered, and papers quote
the axis that flatters them.

For the inference engine you built: an MoE's weights are 4× larger for the same active
compute, so KV-cache memory competes with expert weights, batches must be large enough per
expert to amortise weight reads (eq. 5), and above one GPU the expert all-to-all enters the
decode critical path. That is why MoE serving stacks (DeepSeek's inference system, vLLM's EP
mode, SGLang's DeepEP integration) look different from dense serving stacks, and why "A22B"
is not a 22B model at inference time.

---

## Try it

The best checkpoint from §7 (upcycled 8×1344 top-2, 2k steps from the 20k dense model) is
released as `data/moe/ckpt/upcycled.pt`, which is where `bash scripts/download_checkpoints.sh`
puts it and the default of the play script, so the command below runs with no path flags.
Any `final.pt` written by `moe/train.py` works with `--ckpt`; `--help` lists every flag.

```bash
python -m nano_everything.moe.play \
    --prompt "Once upon a time, a little dog named Max" --max-tokens 60 --temperature 0.7 --top-p 0.9 --seed 0
```

Real output of that command (unedited apart from truncating the routing table):

```
checkpoint: data/moe/ckpt/upcycled.pt
model: 8 experts x d_ff 1344, top-2, 4 MoE layers

=== generation ===
Once upon a time, a little dog named Max went for a walk. Max saw a big puddle on the ground. He wanted to jump in it. He jumped in the puddle and splashed water everywhere. Max was very happy.
A big cat named Tom saw Max in the puddle. Tom was envious. He wanted to jump in the puddle too

=== routing: top-k experts per token, one column per MoE layer ===
token           L0     L1     L2     L3   
'Once'          3,2    6,0    5,3    3,1  
' upon'         2,6    0,7    1,0    4,7  
' a'            1,3    7,1    1,2    7,1  
' time'         2,1    0,6    2,6    7,0  
','             6,1    0,4    2,1    1,7  
' a'            1,3    1,5    5,2    1,2  
' little'       2,1    4,7    2,6    1,7  
' dog'          4,2    0,7    5,4    7,1  
' named'        7,2    1,7    1,2    4,1  
' Max'          2,4    0,6    5,0    7,1  
' went'         4,2    0,7    2,7    7,5  
' for'          7,6    7,3    7,2    7,5  
' a'            1,3    4,1    6,7    7,1  
' walk'         6,7    0,6    0,2    7,4  
'.'             3,5    0,4    6,2    7,6  
' Max'          2,4    1,6    0,6    7,6  
...

=== utilization over this sequence (fraction of assignments per expert) ===
layer    e0     e1     e2     e3     e4     e5     e6     e7   
L0       0.13   0.14   0.23   0.12   0.08   0.09   0.11   0.10 
L1       0.26   0.18   0.19   0.05   0.04   0.06   0.12   0.09 
L2       0.07   0.07   0.27   0.05   0.06   0.05   0.31   0.12 
L3       0.02   0.11   0.07   0.09   0.08   0.04   0.25   0.34
```

![routing building up token by token](results/routing.gif)

The clip runs the same command and shows the routing table filling in as tokens are
generated. Its continuation differs from the text pasted above: GPU multinomial sampling is
not bit-reproducible across devices and runs even with `--seed 0`, so only the prompt tokens'
routing (the first rows) is guaranteed to match the table.

Things to look at in the trace. The same token routes differently in context (`' a'` goes to
experts 1,3 at layer 0 almost every time, but its layer-2 and layer-3 experts change with
position). Layer 3 is the least balanced on this one prompt (34% / 2%): the aux loss balances
over a *batch*, not over any single sequence, and an upcycled model's experts have only had
2k steps to drift apart. After you have trained §7's active-matched run, feed the same prompt
through it with `--ckpt $NANO_DATA/moe/runs/moe_active_5k/final.pt` to see a from-scratch
router's choices, and try `--temperature 0` for the greedy continuation.

Six more prompts, chosen by an objective filter rather than by hand: each continuation below
passes a repeated-3-gram check and a TinyStories-vocabulary check (23 of 36 sampled
continuations did; `modules/09_moe/results/showcase.md` lists the criterion, every score, and
the worst rejected samples verbatim). Under each text the four strips are the top-2 experts
chosen per token at each MoE layer, amber for the prompt and green for the continuation, and
the bar is each expert's share of the tokens so far. Over the 40 generated tokens the busiest
expert takes 15–44% of a layer's assignments (uniform top-2 would be 25%), and in 24 of the 36
samples some expert at some layer gets no token at all: the aux loss balances a batch, and a
single short story has no reason to visit every expert. Regenerate with
`python modules/09_moe/make_showcase.py`.

![six filtered continuations with their expert routing](results/showcase_gallery.gif)

---

## Appendix A: how this maps to the real system

Named systems: Switch Transformer (Fedus et al. 2021), Mixtral 8x7B (Jiang et al. 2024),
DeepSeek-V2 and DeepSeek-V3 (2024), Qwen3-MoE (2025), Sparse Upcycling (Komatsuzaki et al.
2022), MegaBlocks (Gale et al. 2022) and vLLM's `fused_moe`. Verdicts: SAME = the mechanism
matches up to scale; SIMPLIFIED = same mechanism, a real-system detail dropped (what the real
one is); OMITTED = the real system has a component with no counterpart here (why).

| Component | This module (`moe/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Data / tokenizer / base model | TinyStories, the 10k BPE tokenizer and the 4-layer `TransformerLM` from `modules.py`; the MoE replaces `layer.ffn` | Web-scale pretraining (Switch: C4; V3: 14.8T tokens; Qwen3: 36T) with 32k–152k BPE vocabularies; the MoE replaces the FFN of a standard pre-norm Transformer in every system | SAME (scale) |
| Experts | `E` SwiGLU experts of width `d_ff_expert` (`MoELayer.experts`); 8 in §7 | Switch: ReLU FFNs, up to 2048 experts; Mixtral: 8 SwiGLU of 14,336; V2: 160 routed; V3: 256 routed of 2048; Qwen3-MoE: 128 | SAME (scale) |
| Router / gating function | Bias-free linear `Router`, std 0.02 init, `probs = softmax(logits)` over all experts | Switch, Mixtral, V2, Qwen3-MoE: softmax. V3: an independent *sigmoid* affinity per expert (`scoring_func="sigmoid"` in its config; `Gate` in `inference/model.py`). Switch inits every weight matrix, router included, with a truncated normal of scale s = 0.1 (σ = √(s/d_in)); `transformers` MoEs use 0.02 | SAME (Mixtral, Qwen3); SIMPLIFIED (V3: sigmoid affinities; §4) |
| Top-k and renormalisation | `topk_gating`: top-k on `logits + selection_bias`, weights = selected `probs`, `renormalize=True` by default (`--no_renormalize` for Switch-style raw gates) | Switch: k=1, raw probability. Mixtral: softmax over the two selected logits (= renormalised). V2: top-6 of 160; V3: top-8 of 256, selected sigmoid affinities normalised to 1 and multiplied by `routed_scaling_factor = 2.5`; Qwen3-MoE: top-8 of 128, renormalised | SAME (no scaling factor) |
| Dispatch kernel | `_forward_sorted`: stable sort of the `T·k` assignments by expert, one gather, a Python loop of `E` matmuls over contiguous slices, one `index_add_` | MegaBlocks (`megablocks/layers/moe.py`): block-sparse grouped GEMM over the same permutation; vLLM `fused_moe.py`: one Triton kernel; DeepEP for the cross-GPU case | SIMPLIFIED (same permutation, no fused kernel; Appendix B) |
| Capacity / dropless | `capacity_factor=None` (dropless) by default; else `ceil(cf·T·k/E)` per expert, earliest tokens kept, overflow dropped to the residual path | Switch/GShard: capacity factor 1.0–1.25 with dropping; MegaBlocks, Mixtral, V3: dropless; V2: device-level token dropping during training | SAME (both modes) |
| Aux loss | `switch_load_balancing_loss`: `E · Σ_e f_e P_e`, `aux_loss_coef=0.01` | Switch: same, α = 0.01. V2: expert-level + device-level + communication balance losses. V3: sequence-wise balance loss, α = 1e-4. Qwen3-MoE: global-batch balance loss | SAME (Switch); SIMPLIFIED (the V2/V3/Qwen3 variants are not implemented) |
| z-loss | `router_z_loss`: `mean (logsumexp logits)²`, `z_loss_coef=0.0` by default | ST-MoE: same, coefficient 1e-3 | SAME (off by default) |
| Aux-loss-free bias | `update_selection_bias`: `bias -= γ · sign(load_e - mean)` after every training forward, per layer, bias used for selection only, γ = `--bias_update_rate` (0.001 in the §7 run, 0 otherwise) | V3 (§2.1.2, Wang et al. 2024): same sign rule on per-step load, γ = 0.001 for the first 14.3T tokens then 0 for the last 500B, bias used for selection only, *plus* the 1e-4 sequence-wise loss | SAME (mechanism); SIMPLIFIED (our aux-free run drops the sequence-wise loss) |
| Node-limited routing | none | V2: device-limited routing, top M = 3 devices; V3: node-limited routing, `n_group = 8` groups of 32 experts, `topk_group = 4` (at most 4 nodes per token) | OMITTED (needs many EP ranks to matter; §6 Notice, Appendix B) |
| Fine-grained + shared experts | `d_ff_expert`, `num_shared`, `d_ff_shared`: ungated shared SwiGLUs added to every token | DeepSeekMoE / V2 (2 shared) / V3 (1 shared of 2048) and Qwen1.5/Qwen2-MoE use shared experts; Mixtral, Qwen3-MoE and gpt-oss have none | SAME (DeepSeek-style; optional) |
| Upcycling | `upcycle_from_dense`: `"copy"` (every expert = dense FFN, exact at step 0) or `"split"` (partition hidden units) | Sparse Upcycling: copy, for T5 and ViT; Qwen1.5-MoE: split with noise; Switch, DeepSeek-V2/V3 trained from scratch; Mixtral unconfirmed | SAME (copy); SIMPLIFIED (split without Qwen's noise) |
| Expert parallelism | `ExpertParallelMoELayer`: replicated router, `E / world_size` local experts, four `all_to_all_single` calls (two for counts, two for activations), fp32 both ways | Megatron `token_dispatcher.py` (all-to-all dispatcher), DeepSpeed-MoE; DeepEP fuses the metadata into the payload exchange (two all-to-alls), FP8 dispatch and BF16 combine; V3 overlaps them with compute (DualPipe) | SAME (mechanism); SIMPLIFIED (no fused metadata, no low-precision payload, no overlap) |
| Training recipe | AdamW wd 0.01, cosine 1e-3 → 1e-4, 5k steps at 64×256 tokens, fp32, aux loss added to the LM loss, bias updated per layer forward | Same optimiser family and loss sum; bf16/FP8 (V3) at trillions of tokens; Switch keeps the router in fp32 (ours computes `probs` in float32 too) | SIMPLIFIED (scale and precision) |
| Inference | `moe/play.py`: the base `decode` loop over the same `MoELayer`, selection bias included | vLLM / SGLang: `fused_moe` kernels and EP decode; DeepSeek's inference system with DeepEP | SIMPLIFIED (no fused kernel; routing identical) |
| Evaluation | Fixed-batch validation loss, per-expert utilisation, drop counts, the specialization probe and routing table (`moe/plots.py`, `routing_table`) | Switch: quality vs steps and vs wall-clock; Mixtral §5 routing analysis (lexical/syntactic routing); V3: expert specialization figures | SAME |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 router / gating | `transformers` `MixtralSparseMoeBlock` and `Qwen3MoeSparseMoeBlock`; DeepSeek-V3 `inference/model.py` (`Gate`: sigmoid scores, `bias`, group-limited top-k); vLLM `model_executor/layers/fused_moe/` |
| §2 dispatch | MegaBlocks `megablocks/layers/moe.py` (dropless, grouped GEMM); vLLM `fused_moe.py` Triton kernel |
| §3 balancing | Switch Transformer paper §2.1 (capacity factor, Figure 3), §2.2 (aux loss, eqs. 4–6) and Table 1 (capacity-factor sweep); ST-MoE eq. 5 (z-loss); Megatron `moe_utils.py` |
| §4 DeepSeekMoE | DeepSeekMoE paper; DeepSeek-V3 report §2.1.2 (aux-loss-free balancing, sequence-wise loss, node-limited routing) and `Gate` in `inference/model.py` |
| §5 upcycling | Sparse Upcycling paper; Qwen1.5-MoE blog (split-with-noise initialisation); `transformers` Qwen2-MoE conversion scripts |
| §6 EP | DeepEP; Megatron `token_dispatcher.py`; DeepSpeed-MoE; DeepSeek-V3 report §3 (all-to-all overlap, FP8 dispatch) |

## Appendix B: extensions

- **DeepSeek-V3 gating end to end** (about 1 GPU-hour, ~80 lines): add a `gate="sigmoid"`
  option to `topk_gating` (per-expert sigmoid affinities, selection on affinity + bias,
  normalise the *selected* affinities and scale by 2.5), keep $\gamma = 0.001$, add the
  sequence-wise balance loss at $10^{-4}$, and a `max_nodes` constraint that restricts a
  token's experts to the top $M$ expert groups (the EP ranks of §6). Rerun the §7
  load-histogram comparison. This turns the SIMPLIFIED and OMITTED rows of Appendix A into
  SAME.
- **Grouped GEMM in Triton**: replace the per-expert loop in `_forward_sorted` with one
  kernel over the sorted rows (the `fused_moe` structure), reusing the paged-attention Triton
  experience from Module 1 (`modules/01_engine/README.md`). The microbenchmark in
  `results.md` (169k vs 213k tok/s) is the gap to close.
- **Expert choice routing** [12]: experts pick tokens instead of tokens picking experts;
  perfect balance by construction, non-causal (so not for decoding).
- **MoE in the inference engine**: add an `MoELayer` path to `ModelRunner._forward_flat` and
  measure decode throughput against batch size for the dense model and the MoE; eq. 5 says
  where the curves should separate.
- **Low-precision dispatch**: cast `send_buf` in `ExpertParallelMoELayer` to bf16 (or fp8 with
  a per-row scale) before the all-to-all and keep the combine in bf16, as DeepEP does, and
  measure the equality test's tolerance.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 router | 2 | 2 (b) | 4 |
| §2 dispatch | 3 | 1 (b) | 4 |
| §3 balancing | 3 | 3 (b, c) | 6 |
| §4 deepseek | 3 | 2 (b) | 5 |
| §5 upcycling | 3 | 1 (b) | 4 |
| §6 expert_parallel | 3 (optional) | 2 (b) | 5 |
| §7 experiments | 4 | | 4 |
| **Total** | **21** (3 optional) | **11** | **32** |

Code points are earned by the `-k` groups passing with `MOE_IMPL=skeleton`; written points by
matching Appendix D within rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (router) part (b): active versus total parameters at DeepSeek-V3 and Mixtral shapes</summary>

One SwiGLU expert has $3 d d_e$ parameters.

*DeepSeek-V3.* $3 \cdot 7168 \cdot 2048 = 44{,}040{,}192 \approx 44$M per expert. Per MoE
layer: routed $256 \cdot 44.04\text{M} = 11.27$B, shared $44.04$M, router
$256 \cdot 7168 = 1.84$M, total $\approx 11.3$B. Active per token: $(8 + 1) \cdot 44.04\text{M}
+ 1.84\text{M} = 398$M $\approx 0.40$B, so the layer stores 28× what a token uses. FFN FLOPs per
token per layer $\approx 2 \cdot 398\text{M} = 0.80$ GFLOP. Over 58 MoE layers: total
$58 \cdot 11.32\text{B} = 657$B $\approx 6.6 \times 10^{11}$, active $58 \cdot 0.398\text{B} = 23$B.

*Mixtral 8x7B.* $3 \cdot 4096 \cdot 14{,}336 = 176{,}160{,}768 \approx 176$M per expert. Per
layer: total $8 \cdot 176.2\text{M} + 8 \cdot 4096 = 1.41$B, active $2 \cdot 176.2\text{M} = 352$M
(4× stored per used), FLOPs per token $\approx 0.70$ GFLOP. Over 32 layers: total $45$B, active
$11$B.

| model | params / expert | total FFN / layer | active FFN / token / layer | FFN FLOPs / token / layer | total FFN, all MoE layers | active FFN, all MoE layers |
|---|---|---|---|---|---|---|
| DeepSeek-V3 | 44M | 11B | 0.40B | 0.80 GFLOP | 660B | 23B |
| Mixtral 8x7B | 180M | 1.4B | 0.35B | 0.70 GFLOP | 45B | 11B |

The remaining parameters are attention, embeddings and (for V3) the three dense layers: V3's
671B − 657B leaves about 14B for the MLA attention of 61 layers, the 129k-token embedding and
head ($2 \cdot 129{,}280 \cdot 7168 \approx 1.9$B) and the three dense FFNs
($3 \cdot 3 \cdot 7168 \cdot 18{,}432 \approx 1.2$B), all of which are active for every token,
which is how 23B of active FFN becomes 37B active in total; Mixtral's 47B − 45B ≈ 2B is its
attention and embeddings, active for every token, giving 13B active.

</details>

<details><summary>Problem (dispatch) part (b): rows per expert at decode</summary>

Rows per expert per decode step (eq. 5): V3, $64 \cdot 8 / 256 = 2$; Mixtral,
$64 \cdot 2 / 8 = 16$. A V3 expert's weights are $3 \cdot 7168 \cdot 2048 = 44{,}040{,}192$
bytes in FP8; on 2 rows it does $2 \cdot 2 \cdot 44.04\text{M} = 176$ MFLOP, i.e. 4 FLOP per
byte of weight read (in general $2 \cdot$ rows). For 128 rows per expert, $B = 128 \cdot E / k =
128 \cdot 256 / 8 = 4096$ decoding sequences. At $B = 64$ an MoE decode step is a read of
every expert's weights for two rows each, pure bandwidth: the accelerator's compute sits
idle, which is why MoE serving batches thousands of sequences and spreads experts across
GPUs (expert parallelism, §6) so that each GPU reads only its own experts.

</details>

<details><summary>Problem (balancing) part (b): the form and the minimiser of the auxiliary loss</summary>

(i) With $f = P$, $\mathcal{L}_\text{aux} = E \sum_e P_e^2$. By Cauchy–Schwarz,
$1 = \big(\sum_e P_e\big)^2 \le E \sum_e P_e^2$, so $\mathcal{L}_\text{aux} \ge 1$, with equality
iff all $P_e$ are equal, i.e. $P_e = 1/E$. (ii) Treat $f$ as constant. With
$p_{t,e} = e^{\ell_{t,e}} / \sum_{e'} e^{\ell_{t,e'}}$, $\partial p_{t,e'} / \partial \ell_{t,e} =
p_{t,e'} (\delta_{e e'} - p_{t,e})$, so

```math
\frac{\partial \mathcal{L}_\text{aux}}{\partial \ell_{t,e}}
= E \sum_{e'} f_{e'} \frac{1}{T} \frac{\partial p_{t,e'}}{\partial \ell_{t,e}}
= \frac{E}{T} \sum_{e'} f_{e'}\, p_{t,e'} (\delta_{e e'} - p_{t,e})
= \frac{E}{T}\, p_{t,e} \Big( f_e - \sum_{e'} f_{e'} p_{t,e'} \Big),
```

which is eq. 8. For an expert with $f_e$ above the token's load-weighted average
$\sum_{e'} f_{e'} p_{t,e'}$ the gradient is positive, so a gradient step lowers its logit; an
underloaded expert's logit rises. The test's case (everyone hard-routed to expert 0, uniform
$p$) gives $g_0 = \frac{E}{T} \cdot \frac{1}{E} (1 - \frac{1}{E}) > 0$ and $g_{e \ne 0} =
-\frac{1}{T E} < 0$ per token. (iii) The hard $f_e$ is what actually determines compute and
memory load (and token dropping); using it as the weight makes the gradient on each expert's
probability proportional to its *real* load rather than its believed load, so a router that
is confident but wrong about where tokens end up is still corrected, while
$E \sum_e P_e^2$ would only flatten beliefs.

</details>

<details><summary>Problem (balancing) part (c): what the capacity factor would have dropped</summary>

$T k = 64 \cdot 256 \cdot 2 = 32{,}768$ assignments, $T k / E = 4096$. Capacity (eq. 6):
$c_f = 1.25$: $\lceil 1.25 \cdot 4096 \rceil = 5120$; $c_f = 1.0$: $4096$. The busiest expert
took $0.32 \cdot 32{,}768 = 10{,}486$ assignments. Dropped from it: $10{,}486 - 5120 = 5366$ at
$c_f = 1.25$ (16% of all assignments in the batch, 51% of that expert's), and
$10{,}486 - 4096 = 6390$ at $c_f = 1.0$ (20% of all assignments, 61% of that expert's). The
other over-capacity expert of that layer would add to this; the point is that a collapsed
router under a capacity factor silently turns a sixth of the batch's expert computations into
residual pass-throughs, which is the regime Switch's $c_f = 1.25$ was tuned to avoid, not to
survive.

</details>

<details><summary>Problem (deepseek) part (b): why the bias leaves the LM gradient alone</summary>

With bias, the layer computes $y_t = \sum_{e \in S_t(b)} w_{t,e} F_e(x_t)$ with
$S_t(b) = \mathrm{top\text{-}k}_e(\ell_{t,e} + b_e)$ and
$w_{t,e} = p_{t,e} / \sum_{e' \in S_t(b)} p_{t,e'}$, $p_t = \mathrm{softmax}(W x_t)$. The
bias enters only through the index set $S_t(b)$: the gate weights are built from the
bias-free $p_t$, and the experts see only $x_t$. For any $\theta$ (including $W$),
$`\partial \mathcal{L}_\text{LM} / \partial \theta = \sum_t (\partial \mathcal{L}_\text{LM} /
\partial y_t)\, \partial y_t / \partial \theta`$, and $\partial y_t / \partial \theta$ at fixed
$S_t$ is $`\sum_{e \in S_t} \big( \partial w_{t,e} / \partial \theta \cdot F_e(x_t) + w_{t,e}\,
\partial F_e(x_t) / \partial \theta \big)`$, an expression in which $b$ does not appear. So the
gradient equals that of a $b = 0$ layer whose top-$k$ happened to return the same $S_t$. The
only dependence on $b$ is through $S_t(b)$, a piecewise-constant function of $b$ that changes
only on the measure-zero set where two scores $\ell_{t,e} + b_e$ tie, so
$\partial S_t / \partial b = 0$ almost everywhere, which is also why the controller must move
$b$ by a finite $\gamma$ step rather than by a gradient. The Switch loss instead adds
$`\alpha\, \partial \mathcal{L}_\text{aux} / \partial \theta = \alpha \sum_{t,e} \frac{E}{T} p_{t,e}
\big( f_e - \sum_{e'} f_{e'} p_{t,e'} \big)\, \partial \ell_{t,e} / \partial \theta`$ (eq. 8), a
term that competes with the LM gradient on $W$ at every step.

</details>

<details><summary>Problem (upcycling) part (b): the parameter table from shapes</summary>

Dense: embedding $10{,}000 \cdot 512 = 5{,}120{,}000$ and an untied LM head of the same size,
$10{,}240{,}000$; per layer, attention $4 \cdot 512^2 = 1{,}048{,}576$, FFN
$3 \cdot 512 \cdot 1344 = 2{,}064{,}384$, two norms $1024$, so $3{,}113{,}984$; four layers
$12{,}455{,}936$; final norm $512$. Total $22{,}696{,}448 \approx 22.7$M.

Active-matched 8 × 672 top-2: an expert has $3 \cdot 512 \cdot 672 = 1{,}032{,}192$, the
router $8 \cdot 512 = 4096$; the MoE layer has $8 \cdot 1{,}032{,}192 + 4096 = 8{,}261{,}632$
against the dense FFN's $2{,}064{,}384$. Total $= 22{,}696{,}448 + 4 \cdot (8{,}261{,}632 -
2{,}064{,}384) = 47{,}485{,}440 \approx 47.5$M. Active replaces each MoE layer by
$2 \cdot 1{,}032{,}192 + 4096 = 2{,}068{,}480$: $22{,}696{,}448 + 4 \cdot (2{,}068{,}480 -
2{,}064{,}384) = 22{,}712{,}832 \approx 22.7$M (the dense count plus four routers).

Copy-upcycled 8 × 1344 top-2: an expert is the dense FFN, $2{,}064{,}384$. Total
$= 22{,}696{,}448 + 4 \cdot (8 \cdot 2{,}064{,}384 + 4096 - 2{,}064{,}384) = 80{,}515{,}584
\approx 80.5$M; active $= 22{,}696{,}448 + 4 \cdot (2 \cdot 2{,}064{,}384 + 4096 - 2{,}064{,}384)
= 30{,}970{,}368 \approx 31.0$M. All five agree with the §7 table.

</details>

<details><summary>Problem (expert_parallel) part (b): all-to-all volume per token at DeepSeek-V3 shapes</summary>

Per token per MoE layer (eq. 12): dispatch $k d \beta = 8 \cdot 7168 \cdot 1 = 57{,}344$ B
$\approx 57$ KB; combine $8 \cdot 7168 \cdot 2 = 114{,}688$ B $\approx 110$ KB; sum
$172{,}032$ B $\approx 170$ KB. Over 58 MoE layers: $58 \cdot 172{,}032 = 9{,}977{,}856$ B
$\approx 10$ MB per token per forward. Node-limited routing with $M = 4$ sends at most one
copy of the token to each of 4 nodes, so inter-node traffic is bounded by
$4 \cdot 7168 \cdot (1 + 2) = 86{,}016$ B $\approx 86$ KB per token per layer, half of the
unconstrained worst case of 8 nodes. One late-pretraining step has
$15{,}360 \cdot 4096 = 62{,}914{,}560$ tokens, so one forward moves
$6.29 \times 10^{7} \cdot 9.98 \times 10^{6} \approx 6.3 \times 10^{14}$ B $\approx 630$ TB of
dispatch-plus-combine traffic across the cluster (the backward pass moves the same again,
with the roles of dispatch and combine swapped). At any network bandwidth this is a time
comparable to the matmuls it serves, so it is only affordable if it runs *under* the
compute of other micro-batches, which is what DualPipe and the FP8 dispatch exist for.

</details>

## References

1. N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, J. Dean. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR 2017; arXiv:1701.06538. https://arxiv.org/abs/1701.06538
2. W. Fedus, B. Zoph, N. Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.* JMLR 2022; arXiv:2101.03961, 2021. https://arxiv.org/abs/2101.03961
3. D. Lepikhin, H. Lee, Y. Xu, D. Chen, O. Firat, Y. Huang, M. Krikun, N. Shazeer, Z. Chen. *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding.* ICLR 2021; arXiv:2006.16668, 2020. https://arxiv.org/abs/2006.16668
4. B. Zoph, I. Bello, S. Kumar, N. Du, Y. Huang, J. Dean, N. Shazeer, W. Fedus. *ST-MoE: Designing Stable and Transferable Sparse Expert Models.* arXiv:2202.08906, 2022. https://arxiv.org/abs/2202.08906
5. A. Q. Jiang, A. Sablayrolles, A. Roux, et al. *Mixtral of Experts.* arXiv:2401.04088, 2024. https://arxiv.org/abs/2401.04088
6. D. Dai, C. Deng, C. Zhao, et al. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models.* arXiv:2401.06066, 2024. https://arxiv.org/abs/2401.06066
7. DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* arXiv:2405.04434, 2024. https://arxiv.org/abs/2405.04434
8. DeepSeek-AI. *DeepSeek-V3 Technical Report.* arXiv:2412.19437, 2024. https://arxiv.org/abs/2412.19437
9. L. Wang, H. Gao, C. Zhao, X. Sun, D. Dai. *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts.* arXiv:2408.15664, 2024. https://arxiv.org/abs/2408.15664
10. A. Komatsuzaki, J. Puigcerver, J. Lee-Thorp, C. Riquelme Ruiz, B. Mustafa, J. Ainslie, Y. Tay, M. Dehghani, N. Houlsby. *Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints.* ICLR 2023; arXiv:2212.05055, 2022. https://arxiv.org/abs/2212.05055
11. T. Gale, D. Narayanan, C. Young, M. Zaharia. *MegaBlocks: Efficient Sparse Training with Mixture-of-Experts.* MLSys 2023; arXiv:2211.15841, 2022. https://arxiv.org/abs/2211.15841
12. Y. Zhou, T. Lei, H. Liu, N. Du, Y. Huang, V. Zhao, A. Dai, Z. Chen, Q. Le, J. Laudon. *Mixture-of-Experts with Expert Choice Routing.* NeurIPS 2022; arXiv:2202.09368. https://arxiv.org/abs/2202.09368
13. Qwen Team. *Qwen3 Technical Report.* arXiv:2505.09388, 2025. https://arxiv.org/abs/2505.09388
14. Qwen Team. *Qwen1.5-MoE: Matching 7B Model Performance with 1/3 Activated Parameters.* Blog post, March 2024. https://qwenlm.github.io/blog/qwen-moe/
15. DeepSeek-AI. *DeepEP: an efficient expert-parallel communication library.* GitHub, 2025. https://github.com/deepseek-ai/DeepEP
16. OpenAI. *gpt-oss-120b & gpt-oss-20b Model Card.* arXiv:2508.10925, 2025. https://arxiv.org/abs/2508.10925
17. S. Rajbhandari, C. Li, Z. Yao, M. Zhang, R. Y. Aminabadi, A. A. Awan, J. Rasley, Y. He. *DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale.* ICML 2022; arXiv:2201.05596. https://arxiv.org/abs/2201.05596
