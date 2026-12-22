# Module 18: Speculative Decoding — Draft Models, Medusa, EAGLE, and DFlash

*Part of [nano-everything](../../README.md), module 18. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

Decoding is one token per forward, and at batch 1 that forward is bound by reading the
weights, not by arithmetic: verifying eight candidate tokens costs about the same as producing
one. Speculative decoding spends that slack. A cheap *drafter* guesses the next $\gamma$ tokens,
the frozen *target* checks all of them in a single forward through its KV cache, and an
acceptance rule keeps the longest correct prefix plus one token of the target's own, so the
output is exactly what the target alone would have produced. In this module the target is the
released base LM, frozen throughout, and you build four drafters for it in increasing order of
how much they look inside the target: an independent small LM (Leviathan et al., Chen et al.
2023), Medusa heads on the last hidden state (Cai et al. 2024), an EAGLE drafter on the
target's features with input fusion (Li et al. 2024), and DFlash (Chen, Liang, Liu 2026), a
block-diffusion drafter that fills a whole block of `[MASK]` tokens in one forward while the
target's multi-layer features enter every draft layer as extra keys and values. One
verification loop serves all four, every drafter is tested for exact equality with the target's
greedy output, and §5 measures what each buys in accepted tokens per step ($\tau$) and in
wall-clock speed.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Speculative sampling](#1-speculative-sampling) ·
[§2 Medusa heads](#2-medusa-heads) ·
[§3 EAGLE: drafting in feature space](#3-eagle-drafting-in-feature-space) ·
[§4 DFlash: block diffusion with KV injection](#4-dflash-block-diffusion-with-kv-injection) ·
[§5 Experiments](#5-experiments) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- implement the speculative-sampling acceptance rule and its residual distribution, and prove
  on paper and with a chi-square test that the output is distributed exactly as the target;
- write one verification loop (cache rollback, feature bookkeeping, bonus token) that any
  drafter plugs into, and test every drafter for token-for-token equality with greedy decoding;
- build Medusa heads and an EAGLE drafter from the target's own hidden states and LM head, and
  explain why drafting in feature space beats independent heads;
- build DFlash: a block of anchor + masks filled in one bidirectional forward, with the
  target's features injected as keys/values at every layer, trained with position-decayed
  cross-entropy on target-generated continuations;
- read a speculative-decoding result the way a serving engineer does: $\tau$, per-token
  acceptance $\alpha$, and the latency model that turns them into a speedup, including why a
  deeper block drafter can be cheaper than a shallow autoregressive one.

**Budget.** Points are coding + written; hours assume you have done the base module and
Module 1's cache section.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Speculative sampling | 5 + 3 | 3 | CPU (+ 2 GPU-min for the draft LM) |
| §2 Medusa heads | 3 + 1 | 1.5 | CPU (+ 15 GPU-min) |
| §3 EAGLE | 4 + 1 | 2 | CPU (+ 15 GPU-min) |
| §4 DFlash | 6 + 4 | 4 | CPU (+ 25 GPU-min) |
| §5 Experiments | 4 | 1 + waiting | 2.3 GPU-hours for data, every run and ablation and both benches (one H200) |
| **Total** | **22 + 9 = 31** | ~12 | |

---

## 0. Why a researcher should build this

Every serving stack ships speculative decoding today: vLLM and SGLang have n-gram, draft-model,
Medusa and EAGLE backends [15, 16]; the frontier labs report it as a standard multiplier on decode
throughput (Xia et al. [14] survey the field). The reason is the shape of the decode step. One forward of a 7B model at batch 1
reads 14 GB of weights to produce one token; the arithmetic for one token is 14 GFLOP, which an
H100 does in 14 µs, while reading the weights takes 4 ms. Feeding eight tokens instead of one
costs eight times the arithmetic (still ~0.1 ms) and the same weight reads. The verification of
$\gamma$ draft tokens is therefore almost free, and the whole game is the *drafter*: how many
tokens per step it gets right ($\tau$) against what it costs to run ($T_\text{draft}$). The
four methods here are the field's four answers, in the order they were found:

| Idea | Where it shows up in your experiments |
|---|---|
| Rejection-sampling verification [1, 2] | the output distribution is the target's, not the drafter's, for *any* drafter; greedy verification is the temperature-0 case; $\tau$ is what you measure |
| An independent draft LM [1, 2] | the simplest drafter and the one with the lowest acceptance: it never sees what the target is "thinking"; $\gamma$ autoregressive forwards per step |
| Medusa heads [3] | no second model: $K$ linear heads on the target's last hidden state draft $K$ tokens at once, cheaply, but each head guesses independently and acceptance falls fast with the offset |
| EAGLE [4, 5] | drafting in the target's *feature* space with input fusion of (feature, token) fixes Medusa's independence: a one-layer drafter whose autoregressive drafts stay coherent, at $\gamma$ small forwards per step |
| DFlash [6, 7] | a block-diffusion drafter: 15 drafts in one bidirectional forward, with the target's multi-layer features injected as keys/values at every draft layer; the best $\tau$ in the table at one draft forward per step |
| Loss decay, block size, feature ablation [6] | what each design choice of DFlash is worth, measured as $\tau$ on held-out prompts, with the block-16 drafter also run at block 8 (the paper's Table 8) |

![Figure 1](results/fig_block_kv_injection.png)

*Figure 1. (a) DFlash's draft block: the anchor $x_6$ is the last committed token (the bonus or
correction of the previous verification) and the four `[MASK]` tokens after it are filled in
one forward; the committed tokens' target features $H_0 \dots H_5$ are the context. (b) The
attention pattern inside every draft layer: queries come only from the five block tokens, keys
and values are the projected target features (cached across iterations, blue) followed by the
block's own tokens (green), with no causal mask inside the block. (c) EAGLE, for contrast,
fuses the feature into the drafter's *input* and drafts one token at a time, reusing its own
output feature for the next step.*

Nothing in the target changes. Its weights, its KV cache and its tokenizer are the base
model's; the drafters borrow its embedding and LM head frozen, and the loop in §1 is the one
place where the target is ever called.

**Recommended path.** §1 → §2 → §3 → §4, then §5. §1 is the foundation (the loop and the
rule everything else plugs into); §4 carries the most points and the most new ideas; §2 is
short.

---

## 1. Setup

```
nano_everything/specdec/skeleton.py     ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/specdec/reference.py    ← full solution; peek only after a section passes
nano_everything/specdec/train.py        ← gen-data / train / bench / play CLI (§5, Try it)
modules/18_specdec/experiments.sh       ← the reference runs of §5, back to back
modules/18_specdec/make_showcase.py     ← scored gallery (modules/18_specdec/results/showcase.md)
modules/18_specdec/make_figures.py      ← Figures 1–3 of this handout
modules/18_specdec/make_skeleton.py     ← regenerates the skeleton from the reference
modules/18_specdec/test_specdec.py      ← the grader, one group per section
modules/18_specdec/README.md            ← this handout (handout.pdf is the same text typeset)
modules/18_specdec/results.md           ← numbers from the reference runs
```

Select the implementation with an environment variable:

```bash
SPECDEC_IMPL=skeleton  python -m pytest modules/18_specdec/test_specdec.py -k "residual or greedy_accept or sampling_matches or expected_tau"   # your code, §1(a)
SPECDEC_IMPL=reference python -m pytest modules/18_specdec/test_specdec.py                   # sanity check the grader
```

The target always comes from `nano_everything.core.modules` (the base `TransformerLM`). Tests
run on CPU in about ten seconds at toy sizes ($d_\text{model} = 64$, 4 heads, 2 layers, vocab 97);
two further tests load the released checkpoints (`bash scripts/download_checkpoints.sh base
specdec`) and are skipped when they are absent. The data root is `$NANO_DATA` (default `./data`);
every path below is relative to it.

**Workflow.** Read the section, open the functions it names in `specdec/skeleton.py`. Each
stub has a docstring that is the spec (arguments with shapes, return value, pitfalls the tests
catch) and a `# TODO` block listing the steps the reference takes and the grader command.
Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's
takeaway. Written parts go in a notebook of your own; the answers are in Appendix D.

**Notation.** $x_{0:S-1}$ the committed sequence ($S$ tokens: prompt plus everything accepted
so far); $p(\cdot \mid x_{\le t})$ the target's next-token distribution, $q(\cdot)$ the
drafter's; $\gamma$ drafts per step, $d_1 \dots d_\gamma$ the draft tokens; $n \le \gamma$ the
number accepted in a step and $\tau = \mathbb{E}[n + 1]$ the tokens committed per verification
step (the "+1" is the target's bonus or correction token); $\alpha$ the per-token acceptance
probability; $h^{(l)}_t \in \mathbb{R}^{D}$ the target's hidden state after layer $l$ at
position $t$ ($h^{(0)}$ = embeddings, $D = d_\text{model} = 512$, $L = 4$ layers), $f_t = h^{(L)}_t$
its *feature* (the input to `ln_final`), $\bar h_t = \text{ln\textunderscore final}(f_t)$ the vector the LM head
reads; $B$ the DFlash block size (anchor included), $M$ the `[MASK]` token; $V = 10{,}000$.
$T_\text{target}$ is one plain decode step of the target, $T_\text{verify}$ one forward over
$\gamma + 1$ tokens, $T_\text{draft}$ the drafter's cost per step.

**The loop's invariant, used throughout.** With $S$ committed tokens, the target's KV cache
holds positions $0 \dots S-2$ and the *feature bank* holds $h^{(l)}_{0 \dots S-2}$ for every
layer; the last committed token $x_{S-1}$ has not been fed to the target. One iteration: the
drafter proposes $d_{1:\gamma}$; the target runs one forward over $[x_{S-1}, d_1, \dots,
d_\gamma]$ (positions $S-1 \dots S-1+\gamma$), which yields $\gamma + 1$ distributions and
$\gamma + 1$ new hidden states; $n$ drafts are accepted and one more token committed; the cache
is rolled back to $S + n$ entries and the bank extended by $n + 1$. The bank is never rolled
back because the hidden states of accepted positions are exact. The losslessness tests catch
any drift of the *cache* (a stale or missing K/V entry changes the target's logits); a *bank*
that is one position short is not caught by them, because a drafter fed the wrong feature is
still verified exactly and only drafts worse. The loop therefore records `cache_len` and
`bank_len` as it finds them at the top of every step (in `SpecStats.steps`, next to `start`
$= S$), and `test_cache_and_bank_invariant` asserts that both equal $S - 1$ at every step; with
the released checkpoints a short bank would also show up as a lower $\tau$ in
`test_released_lossless_and_tau_ordering`.

**Cost accounting used throughout.** The base model has 22.7M parameters ($D = 512$, 4 layers,
$d_\text{ff} = 1344$); one layer has $4D^2 + 3 D d_\text{ff} = 1.05\text{M} + 2.06\text{M} = 3.1\text{M}$
parameters, the embedding and LM head $5.1$M each. The drafters:

| drafter | trainable parameters | what it reads from the target | forwards per step |
|---|---|---|---|
| draft LM, 2 layers, $D = 256$ | 6.7M (own embedding and head) | nothing | $\gamma$ small |
| Medusa, $K = 4$ heads | $4 (D^2 + D + DV) = 21.5$M | $\bar h_{S-2}$ | 0 (four matmuls) |
| EAGLE, 1 layer | $2D^2 + 3.1\text{M} = 3.6$M | $f_{S-2}$, embedding, LM head | $\gamma$ one-layer |
| DFlash, 2 layers, block 16 | $2 \cdot 3.1\text{M} + 3D^2 + D = 7.0$M | $h^{(1)}, h^{(2)}, h^{(3)}$ of every committed token, embedding, LM head | 1 two-layer over 16 tokens |

---

## §1 Speculative sampling

**Background.** The decode step of a Transformer at batch 1 is memory-bound: its time is set
by reading the weights (and the KV cache) once, so a forward over $\gamma + 1$ tokens costs
about the same as a forward over one. Speculative decoding [1, 2] uses that: a drafter proposes
$\gamma$ tokens $d_1 \dots d_\gamma$ with distributions $q_1 \dots q_\gamma$, the target computes
its own distributions $p_1 \dots p_{\gamma+1}$ at all $\gamma + 1$ positions in one forward, and
the drafts are accepted left to right with probability

```math
\Pr[\text{accept } d_j] = \min\!\left(1, \frac{p_j(d_j)}{q_j(d_j)}\right),
\qquad (1)
```

stopping at the first rejection, where the replacement token is drawn from the *residual*

```math
p'_j(x) = \frac{\max\big(0,\; p_j(x) - q_j(x)\big)}{\sum_{x'} \max\big(0,\; p_j(x') - q_j(x')\big)} .
\qquad (2)
```

If all $\gamma$ drafts are accepted, one *bonus* token is sampled from $p_{\gamma+1}$, which the
verification forward already produced. The output sequence is distributed exactly as
token-by-token sampling from $p$ (Problem (specsample) part (c) asks you to show why): the drafter changes the
*speed*, never the *distribution*. With temperature 0 both $p$ and $q$ are point masses and eq. 1
reduces to "accept iff the draft equals the target's argmax", so greedy speculative decoding
reproduces greedy decoding token for token; that exact equality is the oracle every drafter in
this module is tested against.

If every draft token is accepted independently with probability $\alpha$, the number of tokens
committed per step is $1 + \text{Geometric}$ truncated at $\gamma + 1$, with expectation [1, eq. 1]

```math
\mathbb{E}[\tau] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha},
\qquad \lim_{\gamma \to \infty} \mathbb{E}[\tau] = \frac{1}{1 - \alpha} .
\qquad (3)
```

Figure 2 draws it: more drafts saturate quickly, and only a better drafter (higher $\alpha$)
moves the ceiling. The speed follows from $\tau$ and the two costs per step,

```math
\text{speedup} = \frac{\tau \, T_\text{target}}{T_\text{draft} + T_\text{verify}},
\qquad
\text{latency per token} \;=\; \frac{T_\text{draft} + T_\text{verify}}{\tau},
\qquad (4)
```

with $T_\text{verify} \approx T_\text{target}$ in the memory-bound regime. Everything in §2–§4 is
about raising $\tau$ while keeping $T_\text{draft}$ small; eq. 4 is how §5 scores them.

![Figure 2](results/fig_acceptance.png)

*Figure 2. Expected accepted length under eq. 3 for four per-token acceptance rates. At
$\alpha = 0.8$ the ceiling is 5 tokens per step and 8 drafts reach 87% of it; DFlash's reported
$\tau = 6.49$ on Qwen3-8B at block 16 corresponds to $\alpha \approx 0.86$ in this model.*

The drafter of this section is the original one: an independent small LM. Ours is a two-layer,
$D = 256$ `TransformerLM` trained for 3,000 steps on TinyStories (about two GPU-minutes), with
its own KV cache, so each committed token is processed once; the drafts it produced last step
that were accepted stay in its cache and the rest are rolled back.

**Spec.** `residual_distribution(p, q)` is eq. 2 with a fallback to $p$ when $p = q$.
`speculative_accept(target_probs (γ+1, V), draft_tokens (γ,), draft_probs (γ, V) | None,
generator) -> list[int]` is eq. 1 + eq. 2 + the bonus token; `draft_probs=None` means a
deterministic drafter (a point mass on each draft). `greedy_accept(target_logits (γ+1, V),
draft_tokens)` is the temperature-0 case: the longest matching prefix, then the target's argmax.
`expected_tau(alpha, gamma)` is eq. 3. `DraftLMDrafter(draft: CachedLM, gamma).propose(ids,
bank, temperature, generator)` syncs its cache with the committed ids (`_sync_prefix`, given),
feeds the new tokens, and draws $\gamma$ tokens autoregressively. `speculative_generate(target,
drafter, ids (1, P), max_new, temperature, eos_id, generator) -> (ids, SpecStats)` is the
loop of the invariant above; `SpecStats.tau` is the mean of $n + 1$ over steps. The shared
machinery is given: `CachedLM` wraps any `TransformerLM` with a static per-layer KV cache
(`KVCache`, with `truncate` for rollback) and returns every layer's hidden state
(`LMOutput.hidden`, `LMOutput.final`); `FeatureBank` stores them for the committed positions.

> **Problem (specsample): Speculative sampling and the verification loop (5 + 3 points)**
>
> (a) Implement `residual_distribution`, `speculative_accept`, `greedy_accept` and `expected_tau`
> (2 points). **Deliverable:** code in `nano_everything/specdec/skeleton.py` passing
> ```bash
> SPECDEC_IMPL=skeleton python -m pytest modules/18_specdec/test_specdec.py -k "residual or greedy_accept or sampling_matches or expected_tau"
> ```
> `test_speculative_sampling_matches_target_distribution` runs the rule 20,000 times at $V = 5$,
> $\gamma = 2$ with fixed $p$ and $q$ and requires the first output token to be
> $p_1$-distributed and the second (when the first draft was accepted) to be $p_2$-distributed,
> by a chi-square test at the 99.9% level; accepting with probability $p(x)$ alone (ignoring
> $q$), accepting every draft the target gives non-zero probability, or re-sampling from $p$
> instead of the residual, all fail it.
>
> (b) Implement `DraftLMDrafter.propose` and `speculative_generate` (3 points). **Deliverable:**
> code passing `-k "draft_lm or invariant or sampled"`. `test_lossless_greedy_draft_lm` requires
> 40 greedy tokens through the loop to equal the plain greedy loop *exactly*;
> `test_draft_lm_perfect_drafter_accepts_everything` makes the draft LM the target itself and
> requires $n = \gamma$ at every step; `test_cache_and_bank_invariant` checks that the
> `cache_len` and `bank_len` the loop records at the top of every step both equal $S - 1$ (a
> bank that grows by $n$ instead of $n + 1$ passes every losslessness test and fails only this
> assertion and the released-checkpoint $\tau$ tests), that the per-step
> records add up to the token budget, and that `FeatureBank.append` / `hidden` reproduce a
> plain forward's hidden states.
>
> (c) *Written: why the rule is exact* (2 points). Fix one position with target distribution $p$
> and draft distribution $q$ over a finite vocabulary. The draft $x \sim q$ is accepted with
> probability $\min(1, p(x)/q(x))$; on rejection a token is drawn from eq. 2. Show that the
> token that comes out of this position is distributed exactly as $p$. **Deliverable:** a
> derivation of at most ten lines (hint: write the overall probability of outputting $x$ as the
> accept path plus the reject path, and compute the rejection probability $1 - \beta$ with
> $\beta = \sum_x \min(p(x), q(x))$).
>
> (d) *Written: how many drafts* (1 point). With per-token acceptance $\alpha = 0.8$, compute
> $\mathbb{E}[\tau]$ for $\gamma = 8$ from eq. 3, and the smallest $\gamma$ at which
> $\mathbb{E}[\tau]$ is within 5% of its ceiling $1 / (1 - \alpha)$. **Deliverable:** the two
> numbers with the arithmetic.

**Notice.** Two things about the loop are easy to get wrong and both are hidden by the
losslessness tests passing "most of the time". First, the cache is rolled back to $S + n$, one
*less* than the new committed length: the bonus token has been sampled but its K/V do not
exist until the next verification feeds it. Second, the bank grows by $n + 1$, one *more* than
the accepted drafts: the verification forward produced the hidden state of the bonus or
corrected token's position too, and a bank that stores only $n$ of them feeds every feature
drafter a stale feature from then on while every losslessness test keeps passing; only the
recorded `bank_len` gives it away. Then notice the asymmetry that makes the whole field work:
the target's verification forward has $\gamma + 1$ queries and $S + \gamma$ keys, which in the
memory-bound regime costs the same as one query, while the drafter is paid $\gamma$ times. The
draft LM of this section is the baseline every later drafter is compared with in §5: it knows
nothing about the target beyond having been trained on the same data, and its $\tau$ shows
what that ignorance costs.

---

## §2 Medusa heads

**Background.** Medusa [3] asked why the drafter should be a separate model at all (reviving
the blockwise parallel decoding of Stern et al. [8]). The
target's last hidden state $\bar h_t$ already encodes a distribution over $x_{t+1}$ through the
LM head; a small extra head on the same vector can guess $x_{t+2}$, another $x_{t+3}$, and so
on. Head $k$ ($k = 1 \dots K$) is a residual block followed by its own LM head,

```math
p^{(k)}(x_{t+1+k} \mid x_{\le t}) = \mathrm{softmax}\!\Big( W^{(k)} \big( \bar h_t + \mathrm{SiLU}(W'^{(k)} \bar h_t + b^{(k)}) \big) \Big),
\qquad (5)
```

with $W'^{(k)}$ zero-initialised and $W^{(k)}$ initialised from the target's LM head, so that a
fresh head starts out predicting the *next* token (a strong prior for the token after). The
heads train with the target frozen (Medusa-1) under a cross-entropy that decays with the
offset, because far-ahead heads are harder and less often reached,

```math
\mathcal{L}_\text{Medusa} = \frac{\sum_{k=1}^{K} \lambda_k \, \mathrm{CE}\big(p^{(k)}_t,\, x_{t+1+k}\big)}{\sum_k \lambda_k}, \qquad \lambda_k = 0.8^{\,k} .
\qquad (6)
```

At inference all $K$ heads read the same vector in parallel, so drafting costs four matmuls
rather than a forward, and the $K$ argmaxes form the draft $d_1 \dots d_K$ (Medusa builds a
*tree* from each head's top candidates and verifies it with a tree mask; this module keeps the
linear chain, which is what eq. 1 verifies, and leaves trees to Appendix B). The weakness is
built in: head $k$ guesses $x_{t+1+k}$ without knowing what heads $1 \dots k-1$ guessed, so the
drafts are marginals, not a coherent continuation, and acceptance decays quickly with $k$.

**Spec.** `MedusaHeads(d_model, vocab_size, num_heads, lm_head_weight)`: `blocks[k]` is a
`ResBlock` ($x + \mathrm{SiLU}(Wx + b)$, zero-initialised), `heads[k]` a `Linear(D, V)`
copied from the target's head. `forward(final (..., D)) -> (K, ..., V)`. `medusa_loss(head_logits
(K, B, T, V), ids (B, T), decay)` pairs head $k$ at position $t$ with `ids[:, t + k + 1]` (eq. 6).
`MedusaDrafter(heads).propose` reads `bank.final[S−2]`, the vector that produced the last
committed token, and returns the $K$ heads' tokens (argmax, or a sample per head at
temperature $T$ with the head's softmax as $q_k$).

> **Problem (medusa): Medusa heads with linear verification (3 + 1 points)**
>
> (a) Implement `MedusaHeads.forward`, `medusa_loss` and `MedusaDrafter.propose` (3 points).
> **Deliverable:** code passing
> ```bash
> SPECDEC_IMPL=skeleton python -m pytest modules/18_specdec/test_specdec.py -k medusa
> ```
> `test_medusa_head_shapes_and_init` checks the `(K, ..., V)` shape and that a fresh head equals
> the target's `lm_head` exactly; `test_medusa_loss_offsets` builds a sequence where only the
> $k + 1$ offset is predictable; `test_lossless_greedy_medusa` requires exact equality with the
> greedy loop through randomly perturbed heads.
>
> (b) *Written: what Medusa costs at Vicuna-7B shapes* (1 point). Medusa trains $K = 5$ heads
> for Vicuna-7B ([3], Appendix B.2) at $D = 4096$, $V = 32{,}000$, one residual block per head
> (eq. 5, with bias). Count the parameters of the five heads and give them as a fraction of the 6.7B
> target; then count the multiply-accumulates the heads add to one decode step and give them as
> a fraction of the target's own ($\approx 6.7 \times 10^9$ MACs per token). **Deliverable:** the
> two fractions with the formulas.

**Notice.** `test_medusa_head_shapes_and_init` is a statement about *initialisation*, and it is
why Medusa trains in hours rather than days: a head that starts as a copy of the LM head
already scores above chance on $x_{t+2}$ (the next token is a decent guess for the one after,
on text this predictable) and the residual block only has to learn the correction. Watch the
training log: the loss at step 0 is enormous (12.9: a confident next-token distribution assigns
tiny probability to the token two to five positions later) and falls to 3.8 within 500 steps,
most of the way to its final 3.5. In §5 Medusa has the cheapest drafting step of all (no forward at all) and the
lowest $\tau$ of the feature-based methods: eq. 3's $\alpha$ is not a constant here but falls
with $k$, because each head is a marginal that does not condition on the previous head's choice.
Medusa's answer is trees (Appendix B); EAGLE's is the next section.

---

## §3 EAGLE: drafting in feature space

**Background.** EAGLE [4] diagnosed Medusa's problem as *feature uncertainty*: the hidden
state $f_t$ determines the distribution of $x_{t+1}$ but not its sampled value, so a drafter
that only sees $f_t$ is guessing against the randomness of the next token as well as the next
feature. The fix is to give the drafter both the previous feature *and* the token that was
actually chosen, and to let it run autoregressively in feature space:

```math
\hat f_t = \mathrm{Layer}\!\Big( W_\text{fc}\, \big[\, f_{t-1} \,;\, e(x_t) \,\big] \Big),
\qquad
p(x_{t+1} \mid \cdot) = \mathrm{softmax}\!\big( W_\text{head}\, \text{ln\textunderscore final}(\hat f_t) \big),
\qquad (7)
```

where $e$ is the target's embedding, $W_\text{fc} \in \mathbb{R}^{D \times 2D}$ the *input fusion*,
`Layer` one causal Transformer block with its own KV cache over the committed positions, and
$W_\text{head}$ the target's LM head, frozen. To draft the second token the drafter's own
$\hat f_t$ stands in for the (unknown) target feature of the drafted token: $\hat f_{t+1} =
\mathrm{Layer}(W_\text{fc} [\hat f_t ; e(d_1)])$, and so on for $\gamma$ steps. Training
pairs every position of a target-generated sequence with the target's true feature and next
token,

```math
\mathcal{L}_\text{EAGLE} = \mathrm{SmoothL1}\big(\hat f_t, f_t\big) \;+\; 0.1 \cdot \mathrm{CE}\big(p(x_{t+1} \mid \cdot),\, x_{t+1}\big),
\qquad (8)
```

the regression term keeping $\hat f$ on the target's feature manifold so that it can be fed
back, the classification term making the head's output useful [4, §3.2]. One detail is
simplified here: EAGLE's classification term is the cross-entropy between the target's *full*
distribution $p_{t+1}$ and the drafter's, $\mathrm{CE}(p_{t+1}, \hat p_{t+1})$; eq. 8 uses its
one-sample form, the hard target-generated token $x_{t+1}$ (Appendix A). EAGLE-3 [5] later
dropped the regression term, took features from several target layers, and trained with the
drafter's own outputs fed back ("training-time test"); DFlash in §4 inherits the multi-layer
features and goes a different way on the autoregression.

**Spec.** `EagleDrafter(d_model, num_heads, d_ff, embed, ln_final, lm_head, gamma)`: `fc:
Linear(2D, D)`, `block: TransformerBlock` (the base model's, run through `attend_with_cache`
with the drafter's own RoPE and `KVCache`), the three shared modules frozen and excluded from
`state_dict`. `forward(feats (B, T, D), ids (B, T), positions (T,), cache) -> (B, T, D)` is eq. 7
without the head; `head(feat)` applies the frozen `ln_final` + `lm_head`. `propose(ids, bank,
...)`: sync the cache with the committed ids (`_sync_prefix` over `ids[1:]`, since $x_0$ has no
previous feature), feed the new pairs $(f_{t-1}, x_t)$ for $t$ up to $S - 1$ with features from
`bank.hidden(-1, ...)`, then draft $\gamma$ tokens feeding $(\hat f, d_j)$ at positions $S, S+1,
\dots$. `eagle_loss(pred_feat, target_feat, logits, ids)` is eq. 8.

> **Problem (eagle): A feature-level drafter with input fusion (4 + 1 points)**
>
> (a) Implement `EagleDrafter.forward`, `EagleDrafter.propose` and `eagle_loss` (4 points).
> **Deliverable:** code passing
> ```bash
> SPECDEC_IMPL=skeleton python -m pytest modules/18_specdec/test_specdec.py -k eagle
> ```
> `test_eagle_forward_shapes_and_fusion` checks that zeroing either half of the fused input
> changes the output (both are used), that the cached forward equals the plain forward to
> $10^{-5}$, and that the shared target modules are not in the drafter's `state_dict`;
> `test_lossless_greedy_eagle` is the exact-equality oracle; with the released checkpoints,
> `test_released_lossless_and_tau_ordering` requires EAGLE's $\tau$ on eight held-out prompts to
> exceed Medusa's.
>
> (b) *Written: the drafter's share of a step at Llama-2-7B shapes* (1 point). EAGLE's
> Llama-2-Chat-7B drafter is one decoder layer at $D = 4096$, $d_\text{ff} = 11{,}008$ (MHA, so
> attention has $4D^2$ parameters and the SwiGLU MLP $3 D d_\text{ff}$), plus the fusion
> $W_\text{fc}$ ($2D \times D$) and the shared LM head ($V = 32{,}000$) applied once per draft
> token. Count the multiply-accumulates of drafting one token and give them as a fraction of the
> target's $6.7 \times 10^9$; then say in one sentence why, at $\gamma = 5$, the drafter's share
> of wall-clock time at batch 1 is larger than five times that fraction. **Deliverable:** the
> number and the sentence.

**Notice.** The one line of `propose` that is EAGLE and not Medusa is the feedback: the feature
paired with a *drafted* token is the drafter's own $\hat f$. Break it (pair the draft with the
last target feature instead) and every losslessness test still passes, because losslessness
does not depend on draft quality, while `test_released_lossless_and_tau_ordering` fails. Keep
that in mind when you build drafters of your own: the tests that guarantee correctness say
nothing about speed, and a drafter can be exact and useless at the same time. The other thing
to notice is what EAGLE pays for coherence: $\gamma$ sequential forwards of a one-layer model
plus $\gamma$ LM-head matmuls, each a separate launch at batch 1. In §5 that is visible as the
gap between EAGLE's $\tau$ advantage over Medusa and its wall-clock advantage, and it is the
cost DFlash removes.

---

## §4 DFlash: block diffusion with KV injection

**Background.** Module 3 (`modules/03_dlm/README.md`) built a masked-diffusion LM [12, 13]: a
bidirectional Transformer that fills `[MASK]` tokens, trained on randomly masked text, sampled
by unmasking in steps; Block Diffusion [11] runs the same machine one block at a time over a
causal context. DFlash [6] observes that a *drafter* is the ideal customer for that
machine: the context is fixed, the block is short, and a single denoising step is enough,
because the target will check every token anyway. The drafter's input is a block of $B$ tokens,

```math
\big[\, x_{S-1},\; M,\; M,\; \dots,\; M \,\big] \quad (B - 1 \text{ masks at positions } S, \dots, S + B - 2),
```

whose first token, the *anchor*, is the last committed token (the bonus or correction of the
previous verification) and whose $B - 1$ masks are filled in one bidirectional forward: mask $k$
becomes draft $d_k$. Unlike the autoregressive drafters of §1 and §3, all $B - 1$ drafts come
out of *one* forward; unlike Medusa they are produced by a Transformer that attends to the
anchor, to each other and to the whole context, so they can be coherent.

The context enters in two steps. The target's hidden states of several layers (here layers 1,
2, 3 of the 4-layer target; the paper takes five layers "uniformly selected between the second
layer and the third-to-last", so $W_c$ is $D \times 5D$ there) are concatenated and fused,

```math
H_t = \mathrm{RMSNorm}\!\big( W_c \,[\, h^{(1)}_t \,;\, h^{(2)}_t \,;\, h^{(3)}_t \,]\big), \qquad W_c \in \mathbb{R}^{D \times 3D},
\qquad (9)
```

for every committed position $t \le S - 2$. Then, at every draft layer $l$, the fused features
become extra *keys and values*, not inputs: with $H_d^{(l)}$ the block's hidden states,

```math
\mathrm{Attn}^{(l)} = \mathrm{softmax}\!\left( \frac{ Q_d \,[\, K_t \,;\, K_d \,]^{\!\top} }{\sqrt{d_h}} \right) [\, V_t \,;\, V_d \,],
\qquad
\begin{aligned}
Q_d &= W_Q^{(l)} H_d^{(l)}, & K_d &= W_K^{(l)} H_d^{(l)}, & V_d &= W_V^{(l)} H_d^{(l)}, \\
& & K_t &= W_K^{(l)} H_t, & V_t &= W_V^{(l)} H_t,
\end{aligned}
\qquad (10)
```

with no mask at all: every block token sees every context position and every other block
token. This is *KV injection*, and Figure 1(b) draws it. Compare eq. 7: EAGLE fuses the feature
into the drafter's input and must re-encode it through its layer; DFlash keeps the block's
own residual stream clean and lets the context in through attention, where $K_t, V_t$ are a
pure function of the target's features. That has the same consequence as a KV cache: the
projected context of positions that are already committed never changes, so each layer's
$K_t, V_t$ are computed once per new position and reused across drafting iterations
(`DFlashDrafter._extend_context`). The block tokens have RoPE at their real positions
$S-1 \dots S+B-2$, the context at $0 \dots S-2$, so the drafter's geometry matches the
target's. The embedding and LM head are the target's, frozen; `[MASK]` is one extra trainable
embedding row; two draft layers with the base model's $d_\text{model} = 512$ and SwiGLU.

Training is masked-diffusion training with a fixed mask pattern. A sequence $x_{0:T-1}$
*generated by the target* (sampled continuations of TinyStories openings, so that the labels
are what the target would say, not what the corpus says) gives a target forward with causal
features $h^{(l)}_{0:T-1}$; anchors $a$ are sampled at random positions (the paper's Table 13
shows random anchors beat anchors at fixed block boundaries); the block anchored at
$a$ is $[x_a, M, \dots, M]$ with labels $x_{a+1} \dots x_{a+B-1}$, and it may attend to the
context positions $< a$ only (exactly what the bank holds at inference) and to itself, never to
another block. Several blocks of one sequence are laid end to end in one forward with a dense
boolean mask (`dflash_training_mask`; the paper's FlexAttention mask is the sparse version of
the same pattern). The loss is cross-entropy on the mask positions with weights that decay
along the block,

```math
\mathcal{L}_\text{DFlash} = \frac{\sum_{k=1}^{B-1} w_k \, \mathrm{CE}\big(p_\theta(x_{a+k} \mid x_a, H_{< a}),\, x_{a+k}\big)}{\sum_{k} w_k},
\qquad
w_k = \exp\!\Big(-\frac{k - 1}{\gamma_w}\Big),
\qquad (11)
```

with $\gamma_w = 7$ for block 16, $5$ for block 10 and $4$ for block 8 [6]: because acceptance is a prefix,
position 1 is verified in every step while position 15 only matters when the previous fourteen
were all right, and the weights spend the drafter's capacity accordingly. The §5 ablation
trains the same drafter with uniform weights.

![Figure 3](results/fig_latency.png)

*Figure 3. One iteration of each method, widths in units of a plain target step at batch 1.
The autoregressive drafters pay $\gamma$ sequential small forwards; Medusa pays nothing but
drafts marginals; DFlash pays one forward of a two-layer model over 16 tokens, which in the
memory-bound regime costs about half a target step, and puts 15 coherent drafts in front of the
verifier.*

**Spec.** `loss_weights(block, gamma_w)` is $w_k$ (eq. 11; `gamma_w <= 0` → ones).
`make_blocks(ids (B_, T), anchors (B_, n), block, mask_id) -> (block_ids (B_, n, B), block_pos,
labels (B_, n, B−1))`. `dflash_training_mask(anchors, block, ctx_len) -> (B_, n·B, S + n·B)`
bool, True = may attend: context positions $< a_i$ and the block's own tokens.
`InjectedAttention(d_model, num_heads, rope)`: `project_context(h_ctx (B, S, D), ctx_pos) -> (k,
v)` each `(B, H, S, d_h)` with RoPE on `k` (given); `forward(x (B, N, D), block_pos, ctx_kv | None,
mask | None)` is eq. 10 with keys ordered `[context ; block]`. `DFlashDrafter(d_model,
num_heads, d_ff, embed, ln_final, lm_head, num_layers=2, block=16, feature_layers=(1, 2, 3),
ctx_source="features")`: `fuse_features(hidden)` is eq. 9 (given); `forward(block_ids, block_pos,
h_ctx, ctx_pos, mask, ctx_kv) -> (B, N, V)` embeds the block (`embed_block`: the target's
embedding for real tokens, `mask_embed` for masks, given), runs the layers with each layer's own
context projection (or the cached `ctx_kv`), and applies the frozen head; `propose` extends the
injected cache with the newly committed positions (`_extend_context`, given), builds
$[x_{S-1}, M^{B-1}]$ at positions $S-1 \dots S+B-2$ and returns the $B - 1$ mask predictions.
`dflash_loss(logits (B_, n, B, V), labels, weights)` is eq. 11. `ctx_source="tokens"` is the
ablation drafter: identical, but $`H_t = \mathrm{RMSNorm}(W_c\, e(x_t))`$ from the context
*tokens* instead of the target's hidden states.

> **Problem (dflash): A block-diffusion drafter with KV injection (6 + 4 points)**
>
> (a) Implement `loss_weights`, `make_blocks`, `dflash_training_mask` and `dflash_loss`
> (2 points). **Deliverable:** code passing
> ```bash
> SPECDEC_IMPL=skeleton python -m pytest modules/18_specdec/test_specdec.py -k "loss_weights or make_blocks"
> ```
> `test_loss_weights` checks $w_1 = 1$, the shape $(B - 1,)$ and the uniform fallback;
> `test_make_blocks` checks anchors, masks, positions and labels by hand on `arange(40)`.
>
> (b) Implement `InjectedAttention.forward`, `DFlashDrafter.forward` and `DFlashDrafter.propose`
> (4 points). **Deliverable:** code passing `-k dflash`. `test_dflash_block_fill_shape` runs three
> blocks of one sequence in one training forward and one inference block through the injected
> cache; `test_dflash_training_mask_is_causal_in_context` perturbs the context features at
> positions $\ge a$ and requires the block anchored at $a$ to be unchanged, then requires the
> inference block to equal the training block for the same anchor; `test_dflash_features_matter`
> requires zeroed features to change the draft; `test_lossless_greedy_dflash` is the exact
> oracle (plus a sampled-mode run). With the released checkpoints,
> `test_released_dflash_features_beat_tokens_and_block_generalises` requires the feature
> drafter's $\tau$ to exceed the token-context drafter's and the block-16 drafter run at block 8
> to stay lossless with $\tau > 2$.
>
> (c) *Written: the paper's speedup, decomposed* (2 points). DFlash reports $\tau = 6.49$ and a
> $4.86\times$ speedup for Qwen3-8B at block 16 (Table 1 of [6]: temperature 0, the mean over
> seven tasks, Transformers backend on one H200). Using eq. 4, compute the cost of one
> speculative iteration $(T_\text{draft} + T_\text{verify})$ in units of a plain target step.
> Taking $T_\text{verify} = 1.05$ target steps (the 16-token verification is slightly more than
> memory-bound), what is $T_\text{draft}$ in target steps, and how does it compare with the
> naive share 5/36 of a target step that five extra layers would cost if a layer's cost were
> proportional to its parameters? Finally, what $\tau$ would the same drafter need for a
> $6\times$ speedup? **Deliverable:** four numbers with the arithmetic and one sentence on the
> comparison.
>
> (d) *Written: block drafter versus autoregressive drafter* (2 points). At Qwen3-8B shapes [19] one
> decoder layer has $D = 4096$, $d_\text{ff} = 12{,}288$, 32 query heads and 8 KV heads of
> $d_h = 128$ (so $W_Q, W_O$ are $D \times D$ and $W_K, W_V$ are $D \times 1024$), SwiGLU with
> three $D \times d_\text{ff}$ matrices; weights in bf16; an H100 reads 3.35 TB/s and does
> $\approx 990$ TFLOP/s in bf16. Compare the drafting cost per iteration of (i) a 5-layer block
> drafter producing 16 drafts in one forward and (ii) a 1-layer autoregressive drafter producing
> 8 drafts in 8 sequential forwards: parameters per layer, weight bytes read per iteration,
> FLOPs per iteration, and the bandwidth-bound time of each (ignore the shared LM head and
> attention over the context, which both pay). **Deliverable:** a two-row table and one sentence
> saying which is cheaper per draft token and why.

**Notice.** Look at `test_dflash_training_mask_is_causal_in_context` once more: it is the
*train–inference consistency* of the whole design. At training the block anchored at $a$ sees
features of positions $< a$; at inference the bank holds features of positions $\le S - 2$ and
the anchor is $x_{S-1}$, so $a = S - 1$ and the two match exactly, which is why the test can
require the inference block to equal the training block bit for bit. Now notice the two
things KV injection buys that input fusion does not. The context cost is *amortised*: each
new committed position costs one $W_c$ and $2L_d$ projections, once, like a KV cache, and the
block forward is $O(B \cdot (S + B))$ in attention regardless of how many drafts it produces.
And the block is *bidirectional*: mask 7 attends to mask 3's current guess and vice versa in
the same forward, which is how one denoising step can produce a 15-token run that reads as one
clause (the showcase makes this visible). The price is that the drafter never sees its own
committed drafts' *features*, only the anchor token, and it must make all $B - 1$ guesses at
once; the §5 ablations show how much of its $\tau$ comes from the injected features (against
the token-context twin) and from the loss decay. The paper's "flash" is literal: one draft
forward per iteration is the smallest $T_\text{draft}$ a learned drafter can have, and that is
what eq. 4 rewards.

---

## §5 Experiments

All drafters are trained for the same frozen target (the released base LM, 22.7M parameters,
validation loss 1.27) with the same optimiser (AdamW β 0.9/0.95, weight decay 0.01,
cosine LR $10^{-3} \to 10^{-4}$ with 300 warmup steps, batch 64 sequences of 256 tokens, grad
clip 1.0, fp32, one H200). The draft LM trains on TinyStories itself for 3,000 steps; Medusa and
EAGLE train for 8,000 steps and every DFlash variant for 16,000 on **continuations sampled from
the target**: 65,536 TinyStories openings of 32 tokens (from the training split, each right after a
story boundary) continued for 224 tokens at temperature 1 by the target through its cache (16.8M
tokens, three minutes to generate), plus 2,048 validation sequences from the validation split.
The target's hidden states are recomputed on the fly for every batch (one no-grad forward of
the target per step). DFlash samples 16 random anchors per sequence per step. The block drafter
needs the longer schedule: an 8,000-step run with 8 anchors per sequence reached $\tau$ 2.81
with its curve still climbing (Figure 4), where EAGLE's $\tau$ was flat after 5,000 steps.

$\tau$ and speed are measured on 16 *held-out* prompts: 32-token story openings from the
TinyStories validation split (never seen by the target, never used to generate drafter data),
continued greedily for 128 tokens. Every speculative output is compared token for token with
the plain cached greedy loop (`lossless` in the tables); the plain loop is also the baseline
for wall-clock speed. Timings are eager PyTorch, batch 1, after a warm-up run, on one H200 and
on 8 CPU threads.

```bash
# everything: data, eight drafters, both benches (2.3 GPU-hours on one H200; pick a GPU with CUDA_VISIBLE_DEVICES)
bash modules/18_specdec/experiments.sh      # → data/specdec/runs/<run>/{metrics.jsonl,final.json,final.pt}, data/specdec/ckpt/<name>.pt
python modules/18_specdec/make_showcase.py  # → modules/18_specdec/results/showcase_gallery.gif, showcase.md
```

> **Problem (experiments): Four drafters, one target, one table (4 points)**
>
> Run the eight reference runs (`draft_lm`, `medusa`, `eagle`, `dflash` at block 16, `dflash_b8`,
> `dflash_b4`, `dflash_tokens`, `dflash_nodecay`) and both benches. **Deliverable:**
> `modules/18_specdec/results.md` with the two tables below ($\tau$, acceptance rate, tokens/s
> and speedup against the plain loop on GPU and CPU, with the lossless column), the training
> curves, and one paragraph each on (a) the draft LM against Medusa (independent model vs.
> free heads), (b) EAGLE against Medusa (what the feedback of $\hat f$ buys), (c) DFlash against
> EAGLE in $\tau$ and in wall-clock, (d) the three DFlash ablations and the block-16 → block-8
> generalisation, with the honest caveats: single seed, eager-PyTorch timings on a 4-layer
> target (launch-bound at batch 1), and a TinyStories target whose greedy continuations are
> unusually predictable.

**Results from the reference runs** (full tables, curves and the per-prompt $\tau$ in
`modules/18_specdec/results.md`):

| drafter (trainable params) | $\tau$ GPU | acceptance | GPU tok/s (speedup) | $\tau$ CPU | CPU tok/s (speedup) | lossless |
|---|---|---|---|---|---|---|
| target alone, plain cached loop | 1.00 | — | 166.9 (1.00×) | 1.00 | 87.2 (1.00×) | — |
| draft LM 2L d256 (6.7M), $\gamma = 4$ | 2.67 | 43% | 123.5 (**0.74×**) | 2.62 | 132.4 (1.52×) | yes |
| draft LM, $\gamma = 8$ | 3.09 | 27% | 87.8 (0.53×) | 2.91 | 93.3 (1.07×) | yes |
| Medusa $K = 4$ (21.5M) | 1.98 | 25% | 259.2 (**1.55×**) | 1.93 | 135.7 (1.56×) | yes |
| EAGLE 1L (3.6M), $\gamma = 4$ | 2.86 | 48% | 178.1 (**1.07×**) | 2.70 | 110.9 (1.27×) | yes |
| EAGLE, $\gamma = 8$ | 3.33 | 30% | 137.8 (0.83×) | 3.13 | 72.4 (0.83×) | yes |
| **DFlash 2L (7.0M), block 16** | **3.05** | 14% | 258.3 (**1.55×**) | **3.09** | 155.6 (**1.78×**) | yes |
| DFlash block 16 run at block 8 | 2.61 | 24% | 230.4 (1.38×) | 2.68 | 158.7 (1.82×) | yes |
| DFlash trained at block 8 ($\gamma_w = 4$) | **3.07** | 30% | 274.0 (**1.64×**) | 2.92 | 145.5 (1.67×) | yes |
| DFlash trained at block 4 ($\gamma_w = 2$) | 2.63 | 55% | 235.0 (1.41×) | 2.58 | 170.0 (1.95×) | yes |
| DFlash block 16, token context (no features) | 2.77 | 12% | 237.4 (1.42×) | 2.57 | 114.6 (1.31×) | yes |
| DFlash block 16, uniform $w_k$ | 2.97 | 14% | 254.1 (1.52×) | 2.75 | 115.8 (1.33×) | yes |

GPU: 16 held-out prompts × 128 greedy tokens, one H200, eager PyTorch, batch 1. CPU: 8 held-out
prompts × 64 tokens, 8 threads (read CPU tok/s to ±15%: the two last rows run the same
architecture as the block-16 row and should time the same). Training: draft LM 1.9 min, Medusa
13.4, EAGLE 8.1, each block-16 DFlash 24.1, block 8 16.9, block 4 14.4; total with data
generation and both benches 2.3 GPU-hours.

![training curves](results/fig_training_curves.png)

*Figure 4. Validation loss (left, each drafter's own objective, so not comparable across
methods) and $\tau$ on 8 held-out prompts × 48 tokens (right) during training. EAGLE's $\tau$
is flat after 5k steps; the block drafters are still climbing at 16k.*

**(a) Draft LM against Medusa.** In $\tau$ the independent draft LM wins (2.67 vs 1.98; 43% vs
25% of drafts accepted): a language model that attends to the whole prefix guesses better than
four heads that each read one vector and cannot see each other's guesses. In wall-clock the
order flips, and on the GPU the draft LM is *slower than no speculation at all* (0.74×): it pays
four sequential forwards per step, each launch-bound and nearly as expensive as a target step on
a 4-layer target at batch 1, while Medusa's drafting is four matmuls. $\gamma = 8$ raises the
draft LM's $\tau$ to 3.09, halves its acceptance rate and lowers its speed further (0.53×): eq.
3's saturation in practice. **(b) EAGLE against Medusa.** $\tau$ 2.86 vs 1.98 with six times
fewer trainable parameters (3.6M vs 21.5M) and twice the acceptance rate: feeding back the
drafter's own $\hat f$ makes the drafts a coherent continuation (whole clauses are accepted in
`--trace`), where Medusa's heads emit marginals. EAGLE also beats the draft LM at half its size,
because it starts from the target's feature. The wall-clock gain is small (1.07× GPU, 1.27× CPU)
for the reason in (a): $\gamma$ sequential one-layer forwards plus $\gamma$ LM-head matmuls;
real EAGLE deployments hide this with CUDA graphs and draft trees. **(c) DFlash against EAGLE.**
$\tau$ 3.05 vs 2.86 (2.05 vs 1.86 accepted drafts per step) and 1.55× vs 1.07× on the GPU,
1.78× vs 1.27× on the CPU: one block forward per iteration is the point, and it is why DFlash
ties Medusa's speed while committing 50% more tokens per step. The 14% acceptance *rate* is the
block's length, not poor drafts: acceptance is a prefix, so positions 6–15 are rarely reached
(the gallery shows the drafter filling them with runs of commas and periods, its unconditional
guess once the earlier masks are uncertain; a rejected draft costs nothing). **(d) Ablations.**
*Block 8 trained* ties block 16 (3.07 vs 3.05) with half the draft tokens and is the fastest
feature drafter on the GPU (1.64×); *block 4* reaches 2.63 against a ceiling of 4 (55%
acceptance), the clearest sign that eq. 3 has saturated by $\gamma \approx 7$ for this target.
The *block-16 drafter run at block 8* keeps 2.61 of its 3.05 with no retraining, against 3.07
for the drafter trained at 8: it generalises down with a loss, the paper's Table 8 pattern (6.33
→ 5.09). *Token context instead of target features* costs 0.28 $\tau$ (2.77 vs 3.05) at the
same architecture and cost: the injected hidden states carry what the drafter cannot recover
from the tokens. *Uniform loss weights* cost 0.08 $\tau$ (2.97 vs 3.05), within single-seed
noise; the paper reports the decay mainly as faster convergence, which matches the curves.

**Notice.** The two numbers to carry away are the two orderings. By $\tau$:
DFlash ≈ EAGLE > draft LM > Medusa. By wall-clock on the GPU: DFlash ≈ Medusa > EAGLE > plain
loop > draft LM. The first ordering is about drafting *quality*, the second about drafting
*cost*, and eq. 4 says only their ratio matters: the draft LM loses on the GPU with a better
$\tau$ than Medusa because it costs four sequential forwards, and DFlash wins because a 16-token
block costs one. Everything here is single-seed (the same DFlash drafter measures 3.05 on the
16-prompt GPU set, 3.09 on the 8-prompt CPU set and 2.71 on the eight prompts of the test file,
so differences under about 0.15 are not resolved), eager PyTorch on a 4-layer target where a
step costs 6 ms on the H200 whether it processes 1 or 16 tokens (which flatters the
few-forward methods), and TinyStories greedy continuations are unusually predictable, so every
$\tau$ here is higher than the same drafter would reach on chat or code. The paper's
$\tau$ 6.49 on Qwen3-8B uses a 5-layer drafter, 800K training samples and reasoning
benchmarks; this module reproduces the mechanism and the orderings, not the number.

---

## Try it

The drafters are released as `data/specdec/ckpt/{draft_lm,medusa,eagle,dflash,dflash_b8,dflash_b4,dflash_tokens,dflash_nodecay}.pt`
(where `bash scripts/download_checkpoints.sh base specdec` puts them, next to the target); the
commands below run on CPU with no flags. Green marks accepted drafts, blue the token the target
supplied itself (a bonus after a full acceptance or the correction at a rejection); `--trace`
prints every verification step with the rejected draft in red.

```bash
python -m nano_everything.specdec.train play --method dflash --prompt "Once upon a time"
```

Real output of that command (unedited apart from the data root and line wrapping; greedy, CPU, 8 threads; colours
rendered as `[accepted drafts]{target's token}`):

```
target: data/base/ckpt/tinystories.pt  drafter: dflash (γ = 15, 7,015,424 params, trained τ 3.05)
mode: greedy; [accepted drafts]{bonus or corrected token}

Once upon a time[, there]{ was}[ a little]{ girl}[ named Lily. She loved to play with her]{
toys}[ and]{ have}[ fun. One day,]{ she}[ found a big]{ box}[ in her room.]{ Lily}[ was
very]{ excited}{ to}[ see what was inside]{.}[
Lily opened the box and found a]{ big}[,]{ red}[ ball. She was so happy and]{ started}[ to
play with it.]{ She}[ threw the]{ ball}[ up in]{ the}[ air and caught it.]{ Then}[, she
threw]{ it}[ up]{ in}[ the air and]{ watched}[ it]{ come}[ back down]{.}[
]{But}

96 tokens in 23 verification steps: τ = 4.17 tokens/step, acceptance 21% of 345 drafts
speculative 0.40s (240 tok/s) vs plain loop 1.12s (86 tok/s): 2.80x (cpu, batch 1, eager PyTorch)
lossless: yes, identical to the plain greedy loop
```

```bash
python -m nano_everything.specdec.train play --method eagle --prompt "Once upon a time" --trace
python -m nano_everything.specdec.train bench --device cpu --n_prompts 8 --n_new 64
```

![DFlash drafting and verifying two prompts block by block](results/showcase_gallery.gif)

*Figure 5. The showcase gallery: the block-16 DFlash drafter on the upper-median and the best of
16 fixed prompts, one verification step per frame (the PDF shows the first frame).*

`make_showcase.py` runs the block-16 DFlash drafter greedily on 16 fixed story openings for
64 tokens, checks every output against the plain loop (16 of 16 identical) and records
$\tau$ per prompt (mean 2.98, median 2.98, min 2.46, max 3.56; all listed in
`modules/18_specdec/results/showcase.md`). The gallery shows the upper-median prompt ("It was a
sunny day and Sam wanted to go to the beach.", $\tau$ 3.05) on top and the best one ("One day,
a kind girl named Mia saw a cat stuck in a tree.", $\tau$ 3.56) below, one verification step per frame: the dim block
is the 15-token proposal, then green is what the target accepted, red struck through what it
rejected and blue the token it supplied itself. The runs of commas and periods at the far end of
most blocks are the drafter's unconditional guess for positions it rarely reaches; they are
rejected at no cost. The 16 prompts are a fixed list, not a selection, so the mean is the
honest number and the two shown are the median and the best.

Things to try. `--temperature 0.8 --seed 1` for sampled decoding through the rejection rule
(the output is then a sample from the target, and the lossless line disappears because there is
no single right answer); `--method dflash --block 8` to run the block-16 drafter at a smaller
block; `--method draft_lm --gamma 8` to watch eq. 3 saturate; `--method dflash_tokens` to see
what the drafter does without the target's features.

---

## Appendix A: how this maps to the real system

Named systems: speculative sampling as served by vLLM and SGLang (2023–2025); Medusa (Cai et
al. 2024, Vicuna-7B/13B); EAGLE-1/2/3 (Li et al. 2024–2025, the default speculative backend of
SGLang and vLLM); DFlash (Chen, Liang, Liu 2026, Qwen3 targets, released in SGLang). Verdicts:
SAME = the mechanism matches up to scale; SIMPLIFIED = same mechanism with a real-system
detail dropped (what the real one is); OMITTED = no counterpart here (why).

| Component | This module (`specdec/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Target | the released 4-layer, $D = 512$ TinyStories LM, frozen, run through `CachedLM` (static KV cache, per-layer hidden states) | Llama-2/3, Vicuna, Qwen3 at 7–70B with paged KV in vLLM / SGLang; hidden states captured by hooks or by a modified forward | SAME (scale) |
| Acceptance rule | `speculative_accept`: eq. 1 + eq. 2 + bonus token; `greedy_accept` at temperature 0 | Leviathan et al. Alg. 1 / Chen et al. Alg. 2; vLLM's `RejectionSampler` (batched, GPU) with the same rule; "typical acceptance" (Medusa) is a lossy alternative | SAME |
| Verification | one forward over $\gamma + 1$ tokens through the cache, chain of drafts | the same, plus *tree* verification with a tree attention mask (SpecInfer, Medusa, EAGLE-2/3) that verifies several candidate branches in one forward | SIMPLIFIED (chain only; trees are Appendix B) |
| Cache rollback | `KVCache.truncate(S + n)` on the static cache | the same cursor move on paged / radix caches (Module 1 §7) | SAME |
| Draft LM | 2-layer $D = 256$ LM trained on the corpus, own KV cache, $\gamma$ forwards | a small LM of the same family (e.g. Llama-68M for Llama-7B, Qwen3-0.6B for Qwen3-8B), served as a second model inside the scheduler | SAME (scale) |
| Medusa heads | $K = 4$, `ResBlock` + own LM head copied from the target's, decay $0.8^k$, target frozen (Medusa-1) | $K = 5$, the same head; Medusa-2 also fine-tunes the target with a self-distillation recipe; tree of top-$k$ candidates per head | SIMPLIFIED (no tree, no Medusa-2) |
| EAGLE drafter | `fc: 2D → D` on $[f_{t-1}; e(x_t)]$, one `TransformerBlock`, frozen embedding / `ln_final` / LM head, loss eq. 8 with a hard-label CE on the target-generated token, chain drafting | EAGLE-1: identical architecture, SmoothL1 + 0.1 · CE, but the CE is against the target's full next-token distribution (`ploss` in `eagle/train/main.py`); EAGLE-2 adds dynamic draft trees; EAGLE-3 fuses low/mid/high-layer features, drops the regression loss and trains with its own outputs fed back ("training-time test") | SAME (architecture); SIMPLIFIED (hard-label CE instead of the soft target distribution); OMITTED (trees, EAGLE-3 recipe) |
| DFlash block | anchor = last committed token + $B - 1$ `[MASK]`, one bidirectional forward, $B = 16$ (ablations 8, 4) | identical block design; $B = 16$ by default, 10 for LLaMA-3.1; Table 8 studies 8 vs 16 at train and test time | SAME |
| DFlash target features | layers 1, 2, 3 of 4 → `fuse: 3D → D` → RMSNorm (eq. 9) | 5 target layers uniformly selected between the second and the third-to-last → $W_c \in \mathbb{R}^{D \times 5D}$ → RMSNorm; 3 features ablated and found worse (Table 7) | SAME (ratio) |
| KV injection | `InjectedAttention`: $K = [W_K H_t; W_K H_d]$ per layer, queries from block tokens only, no mask, context K/V cached across iterations | the same: $H_t$ projected by each layer's own $W^K, W^V$ and prepended along the sequence axis, bypassing $W^Q$, $W^O$ and the FFN, cached in the draft KV cache; Table 9 shows KV injection beats input fusion (Qwen3-4B, block 8, GSM8K: τ 4.2 vs 3.5) | SAME |
| DFlash drafter size | 2 layers, $D = 512$, SwiGLU, frozen target embedding and LM head, trainable `[MASK]` row | 5 layers (8 for Qwen3-Coder) with the target's hidden size and MLP; target embedding and LM head shared and frozen | SAME (depth 2 of 4 vs 5 of 36) |
| Training data | 65k continuations of 32-token TinyStories openings sampled from the target at temperature 1 (16.8M tokens); 16 random anchors per sequence; 16,000 steps at batch 64 | ~800K samples (Nemotron Post-Training V2 + CodeAlpaca) with responses regenerated by the target; 512 random anchors per sequence of up to 3,072 tokens; 6 epochs of AdamW at lr $6 \times 10^{-4}$ (EAGLE-1 trains on ShareGPT text instead) | SAME (self-generated, random anchors); SIMPLIFIED (one domain, one scale) |
| Training mask | several blocks of one sequence end to end with a dense boolean mask: context $< a_i$ plus own block | the same pattern (bidirectional within a block, injected features visible, no cross-block attention) as a FlexAttention block-sparse mask | SAME (dense instead of sparse) |
| Loss | eq. 11 with $\gamma_w = 7$ (block 16), 4 (block 8), 2 (block 4); hard labels = the target-generated tokens | eq. 11 with $\gamma_w = 7$ / 5 / 4 for blocks 16 / 10 / 8 on the target-generated tokens; Appendix A.5.1 of the paper shows decay converges faster and higher than uniform weights | SAME |
| Sampling mode | drafts sampled independently from each mask's softmax; verified with eq. 1 | greedy acceptance is what the paper and release report; the rejection rule applies unchanged | SAME (greedy); the sampled path is this module's addition |
| Serving | eager PyTorch, batch 1, Python loop | SGLang / vLLM: CUDA graphs for drafter and target, batched verification across requests, paged KV for the drafter's injected context | SIMPLIFIED (no kernels, no batching) |
| Evaluation | $\tau$, acceptance rate, tok/s and speedup vs the plain loop on 16 held-out openings × 128 tokens, lossless check | $\tau$ and speedup at batch 1 on GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, MT-Bench; Qwen3-8B at temperature 0: DFlash 4.86× / $\tau$ 6.49 against EAGLE-3 with 16-node trees 1.76× / 2.96 and 60-node trees 2.02× / 3.40; at temperature 1: 4.03× / 5.48; served in SGLang on a B200, MATH-500 5.1× at $\tau$ 8.01 | SAME (metrics); SIMPLIFIED (one domain) |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 | Leviathan et al. 2023 §2 (Algorithm 1) and Appendix A.1 (the exactness proof); vLLM `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` (`RejectionSampler`); Module 1 §7 and §14 of this series (the same rule inside a scheduler) |
| §2 | `FasterDecoding/Medusa` `medusa/model/medusa_model.py` (`ResBlock`, `MedusaModelABC.medusa_head`: a `ResBlock` stack then a bias-free `Linear(D, V)` per head), `medusa/train/train_legacy.py` (the offset-$(k+1)$ pairing, `labels[..., 2 + i:]`; the released script sums the heads unweighted, the $\lambda_k = 0.8^k$ of eq. 6 is the paper's recipe, [3] eq. 1 and Appendix B.2) |
| §3 | `SafeAILab/EAGLE` `eagle/model/cnets1.py` (the EAGLE-1/2 drafter; `Model.forward`: `fc` on `cat(embeds, hidden)`, the opposite order of eq. 7, which only permutes the columns of $W_\text{fc}$; `cnets.py` is EAGLE-3), `eagle/train/main.py` (`vloss`/`ploss` weights); EAGLE-3 paper §3 (multi-layer fusion, training-time test); SGLang `python/sglang/srt/speculative/eagle_worker_v2.py` |
| §4 | `z-lab/dflash` (the drafter module: feature projection + RMSNorm, the per-layer context K/V, the FlexAttention training mask, the loss weights); DFlash paper §3 (method), Table 1 (Qwen3 results), Table 8 (block sizes at train and test time), Table 9 (KV injection vs input fusion), Table 13 (random anchors); SGLang `python/sglang/srt/speculative/dflash_worker_v2.py` (the served version); Module 3 of this series for the masked-diffusion denoiser the block descends from |
| §5 | vLLM docs "Speculative decoding" (how $\tau$ and acceptance are reported); SGLang docs "Speculative decoding" (EAGLE-3 and DFlash configuration) |

## Appendix B: extensions

- **Tree verification** (SpecInfer [9], Medusa [3], EAGLE-2 [10]): take the top-$k$ candidates
  of every head / draft step, lay the tree out as a flat sequence with a tree attention mask
  and parent-indexed positions, verify every branch in one forward, keep the longest accepted
  path. For DFlash the natural tree is the top-$k$ of each mask position; EAGLE-3's tree is the
  baseline the paper beats.
- **Batched speculative decoding**: the loop here is batch 1. Vectorise `speculative_accept`
  over a batch (vLLM's rejection sampler does this on the GPU) and give every drafter a
  batch axis; the interesting question is what happens to the speedup when the verification is
  no longer memory-bound.
- **Training-time test** (EAGLE-3 [5]): unroll the EAGLE drafter for 2–3 steps during training,
  feeding its own $\hat f$ back, so the features it sees at inference are the ones it trained on.
  Measure the $\tau$ of positions 2–4 before and after.
- **Multiple denoising steps**: DFlash fills the block in one step. Run two: fill, keep the
  most confident half (Module 3's low-confidence remasking), re-mask the rest and fill again;
  measure $\tau$ against the doubled $T_\text{draft}$.
- **DFlash on the serving engine**: Module 1's `Scheduler` already supports speculative drafts
  with cache rollback; plug `DFlashDrafter` in as a proposer (the bank becomes a per-sequence
  feature cache) and measure throughput at batch 8–64, where the verification stops being free.
- **Self-speculation** (Draft & Verify [17]): draft with a subset of the target's own layers
  (skip the rest), no training at all; compare its $\tau$ to the draft LM's.
- **Multi-token-prediction heads** (Gloeckle et al. [18]): train the base model itself with
  $K$ extra output heads from the start instead of bolting Medusa heads onto a frozen target;
  use them as the §2 drafter and compare $\tau$ to the post-hoc heads.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 specsample | 5 | 3 (c, d) | 8 |
| §2 medusa | 3 | 1 (b) | 4 |
| §3 eagle | 4 | 1 (b) | 5 |
| §4 dflash | 6 | 4 (c, d) | 10 |
| §5 experiments | 4 | | 4 |
| **Total** | **22** | **9** | **31** |

Code points are earned by the `-k` groups passing with `SPECDEC_IMPL=skeleton`; written points
by matching Appendix D within rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (specsample) part (c): why the rule is exact</summary>

Let $`\beta = \sum_x q(x) \min\!\big(1, p(x)/q(x)\big) = \sum_x \min\big(p(x), q(x)\big)`$ be the
probability of accepting. The output is $x$ either because $x$ was drafted and accepted, or
because some draft was rejected and $x$ was drawn from the residual $p'$:

```math
\Pr[\text{out} = x] = q(x) \min\!\Big(1, \tfrac{p(x)}{q(x)}\Big) + (1 - \beta)\, p'(x)
= \min\big(p(x), q(x)\big) + (1 - \beta)\, \frac{\max\big(0, p(x) - q(x)\big)}{\sum_{x'} \max\big(0, p(x') - q(x')\big)} .
```

Since $\sum_x p(x) = \sum_x q(x) = 1$, we have $\sum_{x'} \max(0, p - q) = \sum_{x'} (p - \min(p, q))
= 1 - \beta$, so the fraction's denominator cancels $(1 - \beta)$ and

```math
\Pr[\text{out} = x] = \min\big(p(x), q(x)\big) + \max\big(0, p(x) - q(x)\big) = p(x) .
```

The identity $\min(p, q) + \max(0, p - q) = p$ holds pointwise in both cases $p \le q$ and $p > q$.
Later positions are conditioned on the accepted prefix, whose distribution is $p$ by the same
argument applied position by position, and the bonus token is drawn from $p_{\gamma+1}$
directly; hence the whole sequence is a sample from the target.

</details>

<details><summary>Problem (specsample) part (d): how many drafts</summary>

$\mathbb{E}[\tau] = (1 - 0.8^{9}) / 0.2 = (1 - 0.1342) / 0.2 = 4.33$ tokens per step for
$\gamma = 8$ (ceiling $1 / 0.2 = 5$). Within 5% of the ceiling means $\alpha^{\gamma + 1} \le 0.05$,
i.e. $\gamma + 1 \ge \ln 0.05 / \ln 0.8 = 13.4$, so $\gamma = 13$ ($\mathbb{E}[\tau] = 4.78$; at
$\gamma = 12$ it is 4.73, 5.5% short). Drafting past ~12 tokens at $\alpha = 0.8$ buys nothing,
which is why block 16 is the paper's sweet spot and block 32 is not.

</details>

<details><summary>Problem (medusa) part (b): what Medusa costs at Vicuna-7B shapes</summary>

One head: residual block $D^2 + D = 16.78\text{M} + 4{,}096$, LM head $D V = 4096 \cdot 32{,}000
= 131.1$M; total $147.9$M. Five heads: $739$M parameters, $`739 / 6{,}700 = 11\%`$ of the target
(Medusa reports its heads at roughly this size, which is why they are trained with the target
frozen and served in bf16 alongside it). Per decode step the heads add $5 \times 147.9\text{M} =
0.74 \times 10^9$ MACs against the target's $6.7 \times 10^9$, again 11%: in the memory-bound
regime that is 11% more bytes to read per step, i.e. $`T_\text{draft} \approx 0.11\, T_\text{target}`$,
the cheapest drafting step of the four methods, paid for by the lowest $\tau$.

</details>

<details><summary>Problem (eagle) part (b): the drafter's share of a step at Llama-2-7B shapes</summary>

One layer: attention $4D^2 = 67.1$M, MLP $3 D d_\text{ff} = 3 \cdot 4096 \cdot 11{,}008 = 135.3$M,
total $202.4$M. Fusion $2D \cdot D = 33.6$M. LM head $D V = 131.1$M. Drafting one token costs
$202.4 + 33.6 + 131.1 = 367$M MACs, $`367 / 6{,}700 = 5.5\%`$ of a target step. Five drafts are
therefore 27% of a target step in arithmetic (and in weight bytes), but at batch 1 they are five
*sequential* forwards, each a chain of kernel launches with tiny matmuls that cannot saturate
the GPU, so the drafter's wall-clock share is set by launch latency and small-matmul
inefficiency rather than by bytes or FLOPs; EAGLE's implementations capture the drafter in CUDA
graphs for exactly this reason, and DFlash's one-forward drafting removes the sequential chain.

</details>

<details><summary>Problem (dflash) part (c): the paper's speedup, decomposed</summary>

From eq. 4, $(T_\text{draft} + T_\text{verify}) / T_\text{target} = \tau / \text{speedup} = 6.49 /
4.86 = 1.335$: one speculative iteration costs 1.34 plain steps. With $T_\text{verify} = 1.05$,
$T_\text{draft} = 0.285$ target steps. Five extra layers at the target's shapes are $5 / 36 =
0.139$ of its parameters, so the drafter costs about twice what its weight bytes alone would
predict; the remainder is the projection of target features, the block's attention over the
context, the LM head over 16 positions (a second read of the head's $4096 \times 151{,}936$
bf16 weights, 1.2 GB, which the plain step reads once), and Python / launch overhead that the
plain step amortises over fewer kernels.
For a $6\times$ speedup at the same costs the drafter would need $\tau = 6 \times 1.335 = 8.0$
tokens per step, i.e. $\alpha \approx 0.90$ in eq. 3 at $\gamma = 15$ against the 0.86 the
reported $\tau$ implies.

</details>

<details><summary>Problem (dflash) part (d): block drafter versus autoregressive drafter</summary>

One Qwen3-8B-shaped layer: $W_Q, W_O$: $2 \cdot 4096^2 = 33.6$M; $W_K, W_V$: $2 \cdot 4096 \cdot 1024
= 8.4$M; MLP $3 \cdot 4096 \cdot 12{,}288 = 151.0$M; total $193$M parameters $= 386$ MB in bf16.

| drafter | parameters | weight bytes read per iteration | FLOPs per iteration | bandwidth-bound time (3.35 TB/s) | drafts |
|---|---|---|---|---|---|
| (i) 5-layer block, 16 tokens, one forward | $965$M | $1.93$ GB, read once | $2 \cdot 965\text{M} \cdot 16 = 30.9$ GFLOP (0.03 ms at 990 TFLOP/s) | **0.58 ms** | 16 |
| (ii) 1-layer AR, 8 tokens, eight forwards | $193$M | $8 \times 386\text{ MB} = 3.09$ GB | $2 \cdot 193\text{M} \cdot 8 = 3.1$ GFLOP | **0.92 ms** (+ 8 launch chains) | 8 |

The block drafter reads its weights once for all 16 tokens, so despite five times the
parameters and ten times the FLOPs it moves 37% fewer bytes and finishes in 0.58 ms against
0.92 ms, i.e. 36 µs per draft token against 115 µs: at batch 1 the drafter, like the target, is
paid in weight reads per *forward*, not per token, and a deeper drafter that produces its whole
block in one forward is cheaper per draft than a shallow one that produces its drafts one at a
time (and the FLOP time stays far below the bandwidth time for both: 0.03 ms against 0.58 ms
for the block drafter, 0.003 ms against 0.92 ms for the autoregressive one). This is the
arithmetic behind Figure 3 and behind the paper's choice of five layers over one.

</details>

## References

1. Y. Leviathan, M. Kalman, Y. Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023. arXiv:2211.17192. https://arxiv.org/abs/2211.17192
2. C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, J. Jumper. *Accelerating Large Language Model Decoding with Speculative Sampling.* arXiv:2302.01318, 2023. https://arxiv.org/abs/2302.01318
3. T. Cai, Y. Li, Z. Geng, H. Peng, J. D. Lee, D. Chen, T. Dao. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads.* ICML 2024. arXiv:2401.10774. https://arxiv.org/abs/2401.10774
4. Y. Li, F. Wei, C. Zhang, H. Zhang. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty.* ICML 2024. arXiv:2401.15077. https://arxiv.org/abs/2401.15077
5. Y. Li, F. Wei, C. Zhang, H. Zhang. *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test.* arXiv:2503.01840, 2025. https://arxiv.org/abs/2503.01840
6. Z. Chen, Z. Liang, Z. Liu. *DFlash: Block Diffusion for Flash Speculative Decoding.* ICML 2026. arXiv:2602.06036. https://arxiv.org/abs/2602.06036
7. z-lab. *DFlash code release.* https://github.com/z-lab/dflash
8. M. Stern, N. Shazeer, J. Uszkoreit. *Blockwise Parallel Decoding for Deep Autoregressive Models.* NeurIPS 2018. arXiv:1811.03115. https://arxiv.org/abs/1811.03115
9. X. Miao et al. *SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification.* ASPLOS 2024. arXiv:2305.09781. https://arxiv.org/abs/2305.09781
10. Y. Li, F. Wei, C. Zhang, H. Zhang. *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees.* EMNLP 2024. arXiv:2406.16858. https://arxiv.org/abs/2406.16858
11. M. Arriola et al. *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models.* ICLR 2025. arXiv:2503.09573. https://arxiv.org/abs/2503.09573
12. S. Nie et al. *Large Language Diffusion Models.* arXiv:2502.09992, 2025. https://arxiv.org/abs/2502.09992
13. S. S. Sahoo et al. *Simple and Effective Masked Diffusion Language Models.* NeurIPS 2024. arXiv:2406.07524. https://arxiv.org/abs/2406.07524
14. H. Xia et al. *Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding.* Findings of ACL 2024. arXiv:2401.07851. https://arxiv.org/abs/2401.07851
15. vLLM project. *Speculative Decoding* (documentation). https://docs.vllm.ai/en/latest/features/speculative_decoding/
16. SGLang project. *Speculative Decoding* (documentation). https://docs.sglang.io/advanced_features/speculative_decoding.html
17. J. Zhang et al. *Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding.* ACL 2024. arXiv:2309.08168. https://arxiv.org/abs/2309.08168
18. F. Gloeckle, B. Y. Idrissi, B. Rozière, D. Lopez-Paz, G. Synnaeve. *Better & Faster Large Language Models via Multi-token Prediction.* ICML 2024. arXiv:2404.19737. https://arxiv.org/abs/2404.19737
19. Qwen Team. *Qwen3 Technical Report.* arXiv:2505.09388, 2025. https://arxiv.org/abs/2505.09388
