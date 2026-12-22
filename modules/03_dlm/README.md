# Module 3: Diffusion as a Language Model

*Part of [nano-everything](../../README.md), module 3. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You trained an autoregressive Transformer on TinyStories. This module keeps every block of
that model, deletes one line (the causal mask), and trains it as a **masked discrete
diffusion language model**, the family behind LLaDA [5], MDLM [2], Dream [7] and Mercury
[15]. You end with a trained model whose stories you can read, a likelihood number you can
compare honestly with the autoregressive base model, a sampler whose step count is a dial
between speed and quality, and an accounting of what that dial costs at LLaDA-8B shapes.
Budget: about 300 lines of code, an afternoon for the sections, and 1.5 GPU-hours on one
H200 for the size-matched training run (4.3 for the released 8-layer model).

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 The forward process: masking at a random rate](#1-the-forward-process-masking-at-a-random-rate) ·
[§2 The denoiser: your Transformer, minus one mask](#2-the-denoiser-your-transformer-minus-one-mask) ·
[§3 The loss: a weighted masked-LM objective that is a likelihood bound](#3-the-loss-a-weighted-masked-lm-objective-that-is-a-likelihood-bound) ·
[§4 Sampling: parallel decoding with remasking](#4-sampling-parallel-decoding-with-remasking) ·
[§5 Conditioning, infilling and scoring](#5-conditioning-infilling-and-scoring) ·
[§6 Training and the comparison with the autoregressive base model](#6-training-and-the-comparison-with-the-autoregressive-base-model) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- write the absorbing-state forward process and its stratified noise-level sampler, and
  measure in a unit test why the stratification matters;
- turn the causal LM into a bidirectional denoiser without a time embedding, and say why
  the time input is unnecessary (a theorem, not a trick);
- derive the $1/t$ weight that turns BERT's masked-LM loss into a likelihood bound, write
  the bound in closed form as a sum over mask subsets, and check it against an exact
  Beta-integral in a test;
- implement LLaDA's sampler (low-confidence remasking, semi-autoregressive blocks,
  classifier-free guidance) so that its one-step, greedy case is pinned exactly;
- score continuations and fills with two estimators of the same bound, the training one
  and LLaDA's fixed-count one, and prove they agree in expectation;
- count the forward passes and FLOPs a diffusion sampler spends per generated token
  against an autoregressive decoder with a KV cache, at LLaDA-8B shapes, and say when the
  diffusion model is faster.

**Budget.** Points are coding + written; hours assume you have done the base module.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Forward process | 2 + 0 | 1 | CPU |
| §2 Denoiser | 2 + 0 | 1 | CPU |
| §3 Loss | 4 + 4 | 2 | CPU |
| §4 Sampling | 4 + 3 | 3 | CPU |
| §5 Conditioning | 3 + 1 (+ optional length search) | 2 | CPU |
| §6 Training and comparison | 3 | 1 + waiting | 1.5 GPU-hours (one H200); 4.3 for the 8-layer model |
| **Total** | **18 + 8 = 26** | ~10 | |

---

## 0. Why a researcher should build this

Autoregressive decoding has a structural limit: one token per forward pass, left to right,
no revision. Diffusion language models generate all positions in parallel over a fixed
number of refinement steps, can fill in the middle of a text, and trade steps for quality at
inference time. In 2025 they went from curiosity to contender: LLaDA-8B [5] reports results
competitive with LLaMA-3-8B on a number of benchmarks (by its own evaluation; it trails on
others), Google demoed Gemini Diffusion [16] and Inception Labs offers Mercury [15]
commercially, and Dream-7B [7] is initialised from an AR model. Whether they win is open.
What they *are* is no longer mysterious, and it fits on top of the code you already have.

| Diffusion-LM idea | Where it shows up in this module |
|---|---|
| Masking is the noise [1, 2] | "Diffusion" for text means BERT-style masking at a random rate, not Gaussian noise (§1, Figure 1) |
| The ELBO is a weighted masked-LM loss [2, 3] | The $1/t$ weight is the whole difference between BERT and a generative model; you derive it (§3) |
| No time embedding needed [4] | For the absorbing process the optimal denoiser does not depend on $t$ (RADD), so the network is exactly your Transformer (§2) |
| Steps are a dial [5] | Quality against compute is a sampling-time choice; you count its cost in FLOPs at LLaDA-8B shapes (§4) |
| Any-order generation | Infilling and bidirectional context for free; no KV cache, so inference is paid for in forward passes (§5, §6) |
| Likelihood is a bound | You cannot compare perplexities naively; you compare an upper bound to an exact value and learn LLaDA's estimator (§5, §6) |

![Figure 1](samples/fig_forward_reverse.png)

*Figure 1. Masking is the noise. Top left: the forward process at five noise levels for a
24-token sequence with a 4-token prompt; a token is masked at level $t$ if its private
uniform draw is below $t$, so once masked it stays masked, and the prompt is never touched.
Top right and bottom: the reverse process, colouring every position by the step that
revealed it, for 5 steps over all 20 masked positions at once (4 tokens per step) and for 2
semi-autoregressive blocks of 10 positions with 5 steps each (2 tokens per step; the second
block starts only when the first is complete). The order within a step is what the
remasking rule decides.*

Every claim is backed by a test, and the trained model is evaluated against the AR base
model of the same size on the same data (a deeper released model is reported alongside).

**Recommended path.** §1 → §2 → §3 → §4 → §5, then §6. §3 (the loss) and §4 (the sampler)
carry the most points and the most insight; the optional length search at the end of §5 is
a convention rather than a mechanism.

---

## 1. Setup

```
nano_everything/dlm/skeleton.py    ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/dlm/reference.py   ← full solution; peek only after a section passes
nano_everything/dlm/train.py       ← training script (§6)
nano_everything/dlm/play.py        ← play with the trained model ("Try it")
nano_everything/dlm/generate.py    ← full sample / comparison report → modules/03_dlm/samples.md
modules/03_dlm/make_showcase.py    ← scored gallery (modules/03_dlm/samples/showcase.md, showcase_gallery.gif)
modules/03_dlm/make_figures.py     ← Figures 1 to 3 of this handout
modules/03_dlm/make_skeleton.py    ← regenerates the skeleton from the reference
modules/03_dlm/test_dlm.py         ← the grader, one group per section
modules/03_dlm/README.md           ← this handout (handout.pdf is the same text typeset)
modules/03_dlm/samples.md          ← results of the reference run (all samples, the likelihood table)
modules/03_dlm/samples/            ← figures, GIFs and the showcase table
```

Data and checkpoints live under `$NANO_DATA/dlm/` (`NANO_DATA` defaults to `./data`; see
`nano_everything/core/paths.py`): `data/dlm/tinystories_{train,valid}_ids.npy` (tokenized
text written by `python -m nano_everything.core.prepare_tinystories`, shared with Module 2
(`modules/02_vlm/README.md`) and Module 9 (`modules/09_moe/README.md`)), `data/dlm/runs/<run>/`
(your training runs), `data/dlm/ckpt/final.pt` (the released
model). The AR base model is `data/base/ckpt/tinystories.pt`. The scripts resolve all of
these themselves; you only pass paths to override them.

Select the implementation with an environment variable:

```bash
DLM_IMPL=skeleton  python -m pytest modules/03_dlm/test_dlm.py -q -k "sample_t or forward_mask"   # your code, one section
DLM_IMPL=reference python -m pytest modules/03_dlm/test_dlm.py -q                                # sanity: 31 pass, 1 GPU test skipped
```

The tests use a toy denoiser (vocab 50, context 16, $d_\text{model} = 32$, 2 layers) and run
on CPU in about 15 seconds. The last test needs a GPU and the trained checkpoint.

**Workflow.** Read the section, open the functions it names in `dlm/skeleton.py`. Each stub
has a docstring that is the spec (arguments with shapes, return value, pitfalls the tests
catch) and a `# TODO` block listing the steps the reference takes and the grader command.
Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's
takeaway. Written parts of a problem go in a notebook or text file of your own; the answers
are in Appendix D, so check yourself only after writing.

**How the model reuses your code.** The denoiser is built from `modules.py` classes
directly: `Embedding`, `RotaryPositionalEmbedding`, `TransformerBlock`, `RMSNorm`, `Linear`,
plus `AdamW`, `lr_cosine_schedule`, `gradient_clipping`, `get_batch` and `save_checkpoint`
for training. The only new module is a `BidirectionalAttention` subclass whose `forward`
drops the causal mask.

**Notation.** $B$ batch, $T$ sequence length, $V$ the real vocabulary size
(`vocab_size`), $m$ the `[MASK]` token (`mask_id = vocab_size`). $`x_0 \in \{0..V-1\}^T`$ a
clean sequence, $x_t$ its corruption at noise level $t \in (0, 1]$, where $t$ is the
probability that a token is masked ($t = 0$ clean, $t = 1$ all masks; MDLM's $\alpha_t$ is
$1 - t$). $`\mathcal{M}(x_t) = \{\, i : x_t^i = m \,\}`$ the masked positions,
$\mathrm{CE}_i(x_t) = -\log p_\theta(x_0^i \mid x_t)$ the denoiser's cross-entropy at
position $i$. $n$ the number of *scored* positions (the sequence minus a prompt), $S$ a
subset of them, $G$ the number of generated tokens, $L$ layers, $d$ the model width, $N$
the number of parameters a forward pass multiplies by. The sampler's `steps` is **per
block** (LLaDA's is the total; §4 says how to convert).

---

## §1 The forward process: masking at a random rate

**Background.** Continuous diffusion adds Gaussian noise to pixels. Tokens have no metric,
so D3PM [1] defined discrete corruption processes, and the one that won is
**absorbing-state** diffusion: each token is independently replaced by a special `[MASK]`
token with probability $t$, and once masked it stays masked,

```math
q(x_t^i \mid x_0^i) = (1 - t)\, \delta_{x_0^i} + t\, \delta_{m}, \qquad
q(x_t \mid x_0) = \prod_{i=1}^{T} q(x_t^i \mid x_0^i), \qquad t \in (0, 1] .
\qquad (1)
```

At $t = 0$ the sequence is clean; at $t = 1$ it is all masks (Figure 1, top left). MDLM [2],
MD4 [3] and LLaDA [5] all use exactly this, with $t$ continuous. One noise level is drawn
per sequence. MDLM draws the batch's levels with a **low-discrepancy** (stratified)
sampler: one uniform $u$ and

```math
t_b = \big(u + b / B\big) \bmod 1, \qquad b = 0, \dots, B - 1,
\qquad (2)
```

whose sorted values are spaced exactly $1/B$ apart, so every batch covers the whole range
of noise levels. The marginal of each $t_b$ is still uniform; only the joint changes.

**Spec.** `sample_t(B, low_discrepancy, eps, generator)` returns one mask ratio per
sequence in `[eps, 1]`: eq. 2 when `low_discrepancy=True`, i.i.d. uniform otherwise, clamped
below by `eps` so the $1/t$ weight of §3 stays finite. `forward_mask(x0, t, mask_id, keep)`
is eq. 1: it masks token `(b, i)` with probability `t[b]`, never touches positions where the
bool `keep` (`(T,)` or `(B, T)`) is True, and returns `(x_t, masked)` with `masked` the bool
`(B, T)` of replaced positions.

> **Problem (forward_process): The absorbing forward process (2 points)**
>
> (a) Implement `sample_t` and `forward_mask` (2 points). **Deliverable:** code in
> `nano_everything/dlm/skeleton.py` passing
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -k "sample_t or forward_mask"
> ```
> `test_sample_t_range_and_low_discrepancy` checks the $1/B$ spacing of the sorted
> stratified sample to 1e-5 and the `eps` floor; `test_forward_mask_rate_and_mask_id`
> masks 4,000 tokens per row and requires the empirical rate within 0.03 of `t`, every
> masked position to hold `mask_id`, every other position to be unchanged, and `t = 1` to
> mask everything; `test_forward_mask_respects_keep` uses both shapes of `keep`.

**Notice.** `test_low_discrepancy_t_reduces_batch_loss_variance` (graded in §3) is the
practical point of eq. 2. The loss in §3 carries a $1/t$ weight, which is heavy-tailed near
$t = 0$ (Figure 2). If every sequence in a batch happens to draw a small $t$, the batch loss
explodes; the stratified sampler guarantees that at most one row of a batch of $B$ falls in
any interval of width $1/B$. MDLM reports this as a meaningful variance reduction; here you
can measure it in a unit test (40 batch losses with and without stratification, same data,
same model). LLaDA draws $t$ i.i.d. (its eq. 3) and compensates with batch size.

---

## §2 The denoiser: your Transformer, minus one mask

**Background.** The model has to predict the original token at every masked position given
the whole corrupted sequence. That is BERT's architecture [14]: bidirectional attention,
logits over the vocabulary at every position. There is no time input, and the reason is a
theorem rather than an empirical shortcut. For the absorbing process the posterior of a
clean token given the corrupted sequence depends only on *which tokens are visible*, not on
the noise level that hid the others:

```math
q(x_0^i \mid x_t) = p_{\text{data}}\big(x_0^i \,\big|\, \{x_0^j : j \notin \mathcal{M}(x_t)\}\big)
\qquad \text{for } i \in \mathcal{M}(x_t),
\qquad (3)
```

so the optimal denoiser is the conditional distribution of clean data given the visible
tokens and does not depend on $t$ at all (RADD [4], "your absorbing discrete diffusion
secretly models the conditional distributions of clean data"). The noise level only decides
*how many* tokens are visible, and the network can see that for itself. LLaDA builds on
this and omits the time embedding (its Appendix A.1); MDLM keeps an optional adaLN time
conditioning. The output head covers only the real vocabulary: predicting `[MASK]` is never
correct, so MDLM simply removes that logit ("zero masking probabilities").

**Spec.** `BidirectionalAttention.forward(x, token_positions=None)`: the same q/k/v
projections, head split, RoPE, and output projection as `modules.MultiHeadSelfAttention`,
but `scaled_dot_product_attention` with `mask=None`. `MaskedDiffusionLM(vocab_size,
context_length, d_model, num_layers, num_heads, d_ff)`: an embedding table of `vocab_size +
1` rows (`mask_id = vocab_size`), `num_layers` `TransformerBlock`s with their `attn`
replaced, `ln_final`, and an `lm_head` with `vocab_size` outputs. `forward(x_t)` with `x_t`
of shape `(B, T)` returns `(B, T, vocab_size)` logits at every position; the loss picks the
masked ones.

> **Problem (denoiser): The bidirectional denoiser (2 points)**
>
> (a) Implement `BidirectionalAttention.forward` and `MaskedDiffusionLM.forward` (2 points).
> **Deliverable:** code passing
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -k denoiser
> ```
> `test_denoiser_is_bidirectional_and_ar_is_not` changes only the last token and checks
> that position 0's logits move, while the AR base model's do not.
> `test_denoiser_attention_equals_causal_attention_at_last_position` loads the same weights
> into the base model's attention and requires the *last* query to agree to 1e-5 (it sees
> everything under a causal mask too) and an earlier query to differ.
> `test_denoiser_loads_ar_checkpoint_weights` loads an AR state dict with one extra
> embedding row and expects no missing or unexpected keys;
> `test_denoiser_matches_ar_parameter_count_up_to_mask_row` requires exactly $d_\text{model}$
> more parameters than the AR model.

**Notice.** The weights of a causal LM load into this denoiser unchanged (the test checks
the names match; the parameter count differs by exactly the $d_\text{model}$-sized mask
row, so the size-matched row of the §6 table is at equal size). What actually transfers is
worth being precise about. Embeddings, FFNs and the output head were trained on the same
tokens and carry over intact. Attention does not: every query in the AR model only ever saw
keys to its left, so its q/k projections encode "look back" patterns, and RoPE only ever
produced negative relative offsets. Drop the mask and each query suddenly attends over
twice as many keys with weights that were never calibrated for them; the first diffusion
steps on AR weights are spent re-learning attention, not language. There is also an
alignment mismatch: the AR head at position $i$ predicts token $i+1$, the denoiser at
position $i$ must predict token $i$. Dream-7B [7] (initialised from Qwen2.5-7B) reports that
keeping the AR convention, a "shift" that reads the prediction for position $i$ from the
hidden state at $i-1$, matters for making the initialisation pay off, and DiffuLLaMA [18]
turned GPT-2 and LLaMA checkpoints up to 7B into masked diffusion models with under 200B
tokens of adaptation, far less than LLaDA's 2.3T from scratch (LLaDA itself trains from
scratch and only cites that work). `dlm/train.py --init-from-ar data/base/ckpt/tinystories.pt`
lets you measure the first effect on this model: watch how many steps the AR-initialised
run needs to beat the from-scratch run's loss at the same step.

---

## §3 The loss: a weighted masked-LM objective that is a likelihood bound

**Background.** BERT's loss is cross-entropy on masked tokens at a fixed 15% rate. It is not
a generative model because there is no density it bounds. The masked-diffusion ELBO [2, 3,
4] turns out to be almost the same expression:

```math
-\log p_\theta(x_0) \;\le\; \mathcal{L}(x_0) \;=\;
\mathbb{E}_{t \sim U(0,1)}\, \mathbb{E}_{x_t \sim q(\cdot \mid x_0, t)}
\Big[\, \frac{1}{t} \sum_{i \in \mathcal{M}(x_t)} -\log p_\theta(x_0^i \mid x_t) \,\Big] .
\qquad (4)
```

Dividing by the sequence length $T$ gives nats per token, and $\exp$ of that is a perplexity
**upper bound**. The $1/t$ weight is what makes it a bound: at small $t$ few tokens are
masked, each one carries a lot of information about the sequence, and its error is weighted
up accordingly. Drop the weight and you have BERT again.

Where the weight comes from. Discretise time into $N$ steps $t_k = k / N$ and write the
usual diffusion ELBO as a sum of KL terms between the true posterior $q(x_s \mid x_t, x_0)$
and the model's $p_\theta(x_s \mid x_t)$ for consecutive levels $s < t$. For the absorbing
process the posterior factorises over positions: a token visible at $t$ stays what it is,
and a token masked at $t$ is revealed at $s$ with probability $(t - s)/t$ (give each token
a private uniform $u_i$ and mask it at level $t$ iff $u_i < t$, as in Figure 1; a token
masked at $t$ has $u_i < t$, and it is still clean at $s$ iff $u_i \ge s$, which has
conditional probability $(t - s)/t$). With the standard parameterisation $p_\theta(x_s \mid x_t) = q(x_s \mid x_t, \hat{x}_0)$ where
$\hat{x}_0 \sim p_\theta(\cdot \mid x_t)$, the two distributions share the "stay masked"
mass and differ only in what they reveal, so the KL per masked position is

```math
\mathrm{KL}\big(q(x_s^i \mid x_t, x_0)\,\big\|\, p_\theta(x_s^i \mid x_t)\big)
= \frac{t - s}{t}\, \big(-\log p_\theta(x_0^i \mid x_t)\big), \qquad i \in \mathcal{M}(x_t) .
\qquad (5)
```

Summing eq. 5 over the $N$ steps with $t - s = 1/N$ is a Riemann sum of $`\int_0^1 (1/t)\,
\mathbb{E}[\sum_{\mathcal{M}} \mathrm{CE}_i]\, dt`$, which is eq. 4 (Problem (elbo_loss) part
(b) asks you to write this out, and to show that any other masking schedule gives the same
integral after a change of variable, which is why nobody tunes schedules for absorbing
diffusion; MDLM §3.4, "Invariance to the noise schedule").

The integral over $t$ can also be done in closed form. For $n$ scored positions, the
probability that exactly the subset $S$ (with $|S| = k$) is masked at level $t$ is
$t^k (1 - t)^{n - k}$, so

```math
\mathcal{L}(x_0) = \sum_{k = 1}^{n} \;\sum_{|S| = k}\; w_k \sum_{i \in S} \mathrm{CE}_i(x_0 \text{ with } S \text{ masked}),
\qquad
w_k = \int_0^1 t^{k - 1} (1 - t)^{n - k}\, dt = \frac{(k-1)!\,(n-k)!}{n!} = \frac{1}{k \binom{n}{k}} .
\qquad (6)
```

Every subset size $k$ gets total weight $1/k$ shared equally among its $\binom{n}{k}$
subsets. Eq. 6 is what `window_nll_bound` (§5) enumerates exactly for short windows, what
`test_loss_is_unbiased_estimate_of_elbo_brute_force` integrates for $T = 2$, and the reason
LLaDA's fixed-count estimator (§5) is unbiased.

![Figure 2](samples/fig_loss_weight.png)

*Figure 2. The $1/t$ weight (red) against the expected number of masked tokens $n t$ it
multiplies (blue, $n = 256$): their product is the constant $n$ (dashed), which is the
cancellation behind eq. 6. Conditional on $t$, the single-sample estimator's expectation is
the mean cross-entropy of the masked tokens, a quantity of order $n$ at every $t$ (exactly
constant for a predictor that ignores $x_t$, which is what the §3 brute-force test uses),
while its variance grows as $t \to 0$ (one token's error times a large weight).
The ticks at the bottom are one low-discrepancy batch of eight noise levels (eq. 2). The
grey line is the `eps` clamp that keeps the weight finite.*

**Spec.** `diffusion_loss(logits, x0, masked, t)` is the single-sample estimate of eq. 4 per
token: log-softmax of the `(B, T, V)` logits, gather the target log-probabilities, zero out
unmasked positions, sum per sequence, multiply by `1/t[b]`, divide by $T$, mean over the
batch. `training_step_loss(model, x0, low_discrepancy, generator)` is one training step:
`sample_t`, `forward_mask`, `model`, `diffusion_loss`.

> **Problem (elbo_loss): The weighted masked cross-entropy (4 + 4 points)**
>
> (a) Implement `diffusion_loss` and `training_step_loss` (4 points). **Deliverable:** code
> passing
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -k "loss"
> ```
> Five tests. `test_loss_hand_computation` is exact to 1e-6 (a 4-token sequence, two masked,
> $t = 0.5$). `test_loss_ignores_unmasked_positions` perturbs the logits at unmasked
> positions. `test_loss_is_exact_nll_for_single_token_sequences`: for $T = 1$ the bound is
> tight, so the Monte-Carlo average over 4,000 draws of $t$ must converge to the exact
> $-\log p(x_0)$. `test_loss_is_unbiased_estimate_of_elbo_brute_force`: for $T = 2$ the
> test integrates eq. 6 exactly with Beta integrals and checks that the single-sample
> estimator is unbiased over 6,000 draws. `test_low_discrepancy_t_reduces_batch_loss_variance`
> compares the variance of 40 batch losses with and without eq. 2.
>
> (b) *Written: where the $1/t$ weight comes from* (2 points). Take $N$ equally spaced
> levels $t_k = k/N$. (i) Using eq. 5 with $s = t_k - 1/N$, $t = t_k$, write the sum of
> the $N$ KL terms and show it tends to the integral in eq. 4 as $N \to \infty$ (the
> reconstruction term at $t_1 = 1/N$ vanishes in the same limit: say why). (ii) Now let the
> masking probability be an arbitrary strictly increasing $\mu(t)$ with $\mu(0) = 0$,
> $\mu(1) = 1$ (MDLM's $1 - \alpha_t$); the posterior reveal probability becomes
> $(\mu(t) - \mu(s)) / \mu(t)$. Show that the limit is $`\int_0^1 \frac{\mu'(t)}{\mu(t)}
> \mathbb{E}[\sum_{\mathcal{M}} \mathrm{CE}_i]\, dt`$ and that the substitution $u = \mu(t)$
> turns it back into eq. 4. **Deliverable:** a derivation of at most ten lines.
>
> (c) *Written: the bound as a sum over mask subsets* (2 points). (i) Derive $w_k$ in
> eq. 6 from $`\int_0^1 \frac{1}{t}\, t^k (1 - t)^{n - k}\, dt`$ using
> $`\int_0^1 t^{a-1}(1-t)^{b-1} dt = \frac{(a-1)!\,(b-1)!}{(a+b-1)!}`$ for integers $a, b
> \ge 1$. (ii) Write out eq. 6 for $n = 2$ with the four conditionals
> $\mathrm{CE}(x^1 \mid m, m)$, $\mathrm{CE}(x^2 \mid m, m)$, $\mathrm{CE}(x^1 \mid m, x^2)$,
> $\mathrm{CE}(x^2 \mid x^1, m)$ and show it equals the average over the two generation
> orders of the chain-rule negative log-likelihood. (iii) In one sentence: if the denoiser
> were a perfectly consistent joint model, what would each order's chain-rule sum equal, and
> what does that say about when the bound is tight? **Deliverable:** the two weights for
> $n = 2$, the four-term expression, and the sentence.

**Notice.** Work the $T = 2$ case of part (c) on paper once. It makes concrete that the ELBO
is a sum over mask patterns weighted by how often the forward process produces them, and
that the $1/t$ factor exactly cancels the $t$ in the probability that a given token is
masked (Figure 2). That cancellation is why the bound does not depend on the noise schedule
for absorbing-state diffusion (part (b) (ii); MDLM §3.4), which is why nobody tunes
schedules here. A consequence for evaluation: a reported "perplexity" for a diffusion LM is
an upper bound estimated with Monte Carlo over $t$ and masks. Comparing it to an AR model's
exact perplexity is comparing an inequality to an equality. The gap is real and unknown.
LLaDA-8B reports bounds; the field has not yet agreed on a tighter estimator.

---

## §4 Sampling: parallel decoding with remasking

**Background.** Generation runs the process backwards: start from all `[MASK]`, call the
denoiser, commit some predictions, and repeat for a fixed number of steps. The choice of
*which* predictions to commit is the entire algorithm. Random choice works. LLaDA's
**low-confidence remasking** [5] commits the positions whose predicted token has the
highest probability and re-masks the rest, so uncertain positions get to see more context
before they are decided. **Semi-autoregressive** sampling splits the output into blocks and
finishes each block before starting the next (Figure 1, bottom), which keeps the
left-to-right structure the data has while still decoding several tokens per step. With
$n$ masked positions in a block and `steps` steps, step $s$ reveals

```math
k_s = \Big\lfloor \frac{n}{\texttt{steps}} \Big\rfloor + \mathbb{1}\big[\, s < n \bmod \texttt{steps} \,\big],
\qquad \sum_{s} k_s = n,
\qquad (7)
```

the remainder going to the earliest steps (LLaDA's `get_num_transfer_tokens`).
Classifier-free guidance [8] carries over from image diffusion: run the denoiser on the
input and on the input with the prompt masked (the unconditional prediction) and
extrapolate the logits,

```math
\ell = (1 + w)\, \ell_{\text{cond}} - w\, \ell_{\text{uncond}}, \qquad
\ell_{\text{uncond}} = f_\theta\big(x \text{ with the prompt positions set to } m\big) .
\qquad (8)
```

What this costs is the subject of the written part. One denoiser forward over $S$ tokens of
a model with $N$ parameters in its blocks and output head (the embedding lookup is free)
costs

```math
F(S) = 2 N S + 4 L S^2 d \quad \text{FLOPs},
\qquad (9)
```

two FLOPs per parameter per token plus the attention scores and values ($2 S^2 d$ each per
layer). A diffusion sampler that takes `steps` total steps to produce $G$ tokens runs
`steps` forwards over the whole $S = P + G$ sequence, while an autoregressive decoder with a
KV cache runs one forward over one token per generated token:

```math
\text{FLOPs per generated token:}\qquad
\text{diffusion} = \frac{\texttt{steps} \cdot F(S)}{G}, \qquad
\text{AR} = 2 N + 4 L \bar{S} d \;\; (\bar{S} \text{ the mean cache length}) .
\qquad (10)
```

![Figure 3](samples/fig_sampling_cost.png)

*Figure 3. Eq. 10 at LLaDA-8B shapes ($L = 32$, $d = 4096$, $d_{ff} = 12288$, $V =
126{,}464$; $N = 7.5 \times 10^9$) for $G = 256$ generated tokens. Left: FLOPs per generated
token against the total step count, with and without guidance, against the autoregressive
decoder with a cache. Right: the time floor of one forward pass at batch 1 on an H100 SXM
(3.35 TB/s, 989 dense bf16 TFLOP/s): streaming the 15 GB of bf16 weights once takes 4.5 ms
whatever $S$ is, and the arithmetic only exceeds that beyond $S^* \approx 295$ tokens, so a
denoising step over a 256-token sequence has the same wall-clock floor as an AR step over
one token.*

**Spec.** `predict_x0(logits, temperature, top_p)` returns a token and its confidence at
every position (argmax and its probability when `temperature <= 0`; nucleus sampling
otherwise, with the confidence being the probability of the *sampled* token under the
tempered, filtered distribution). `unmask_schedule(n, steps)` is eq. 7. `denoise(model, x,
steps, remasking, block_length, temperature, top_p, cfg_scale, cfg_keep, generator,
trajectory)` fills every `mask_id` in `x` of shape `(B, T)`: for each block, for each step,
predict, score the still-masked positions in the block by confidence or at random, reveal
the top $k_s$ per row. A block is a chunk of the *masked* positions in left-to-right order,
so prompt tokens never count toward one: with a 3-token prompt and `block_length 4`, the
first block is positions 3 to 6 (`test_semi_autoregressive_blocks_start_after_prompt`).
**`steps` is per block here.** LLaDA's `generate.py` takes a *total* `steps` and divides it
evenly across the blocks (it asserts divisibility), so a LLaDA call with `gen_length=256,
block_length=32, steps=256` runs 8 steps per block, which in this module is `--block-length 32
--steps 8`. Keep the unit in mind when you port intuitions about "256 steps" between the
two; the written part below uses LLaDA's total. If `trajectory` is a list, `denoise` appends
a clone of `x` after every step of every block (the §4 tests read it, so it must hold exactly
`blocks × steps` entries). `generate(model, prompt, gen_length, steps)`
appends `gen_length` masks to the `(B, P)` prompt and denoises, returning `(B, P +
gen_length)`; with `cfg_scale > 0` the prompt positions are the `cfg_keep` set.

> **Problem (sampling): Parallel decoding with remasking (4 + 3 points)**
>
> (a) Implement `predict_x0`, `unmask_schedule`, `denoise` and `generate` (4 points).
> **Deliverable:** code passing
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -k "schedule or predict_x0 or generate_fills or denoise_reveals or semi_auto or confidence or remasking or one_step_equals"
> ```
> `test_one_step_equals_argmax_of_single_forward` is the degenerate case and is exact: one
> step with greedy decoding is plain BERT-style parallel decoding.
> `test_denoise_reveals_scheduled_counts_each_step` reads the trajectory and requires the
> masked counts `[5, 2, 0]` for 8 masks in 3 steps. `test_semi_autoregressive_blocks_fill_left_to_right`
> inspects the trajectory to confirm block order; `test_low_confidence_reveals_most_confident_first`
> requires the first step to reveal exactly the two most confident positions;
> `test_random_remasking_differs_from_low_confidence_and_is_seeded` requires the same
> `generator` seed to give the same output and `remasking="bogus"` to raise `ValueError`.
>
> (b) *Written: forward passes and FLOPs per generated token at LLaDA-8B shapes* (3
> points). LLaDA-8B has $L = 32$ layers, $d = 4096$, SwiGLU FFN with $d_{ff} = 12288$
> (three matrices), 32 attention heads with 32 KV heads, vocabulary $V = 126{,}464$, untied
> embedding and output head. Its blocks hold $`N_{\text{blocks}} = 32 \cdot (4 d^2 + 3 d\, d_{ff})`$
> parameters and the output head $N_{\text{head}} = V d$; in eq. 9 use the sum
> $N = N_{\text{blocks}} + N_{\text{head}}$ (the embedding lookup costs no FLOPs). Generate
> $G = 256$ tokens from an empty prompt, so $S = 256$ throughout. (i) Compute $N$ and
> $F(256)$. (ii) For the diffusion sampler at 256, 64 and 8 total steps, give the number of
> full-sequence forward passes per generated token, the number of *token-forwards* (tokens
> processed by the network) per generated token, and the FLOPs per generated token; add the
> 64-step case with classifier-free guidance. (iii) For an autoregressive decoder with a KV
> cache at the same shapes, give the FLOPs per generated token (one token attending over a
> cache of mean length $\bar{S} = 128$) and the ratio of each diffusion case to it. (iv)
> At batch 1 in bf16 (2 bytes per parameter) on an H100 SXM (3.35 TB/s HBM, 989 dense bf16
> TFLOP/s), give the time floor of one AR decode step (weights streamed once) and of one
> diffusion step over 256 tokens (the larger of the weight-streaming time and the
> arithmetic time), the resulting tokens per second for AR and for the three step counts,
> and the sequence length $S^*$ at which one forward pass becomes compute-bound. Round to
> two significant figures. **Deliverable:** a table with one row per sampler setting
> (passes/token, token-forwards/token, TFLOPs/token, ratio to AR, tokens/s floor), the
> value of $S^*$, and one sentence on when a diffusion LM is faster than the AR decoder at
> batch 1.

**Notice.** Open `modules/03_dlm/samples.md` and read the 8-step, 32-step and 128-step
samples side by side. With few steps the model commits many tokens at once from
near-independent marginals, and you get locally plausible words in globally inconsistent
sentences. More steps means more tokens decided with knowledge of their neighbours. This is
the quality-compute dial AR models do not have, and the written part says what it costs:
at `steps = G` the diffusion sampler does about 260× the arithmetic of a cached AR decoder
per token (eq. 10 with $S = G$), yet at batch 1 its wall-clock is the *same*, because a
forward over 256 tokens is still bound by streaming the weights (Figure 3, right). The
diffusion model is faster exactly when it takes fewer steps than tokens, and the measured
numbers in §6 (3352 tokens/s at 8 steps, 385 at 128 steps, against a naive AR decode at
142) have that shape. The arithmetic is free only up to $S^* \approx 300$ tokens on an
H100; at LLaDA's 1024-token generations every step is compute-bound and 3.5× slower than the
weight-streaming floor, which is where Fast-dLLM's block cache [9] and dKV-Cache [10] come
in (§6).

---

## §5 Conditioning, infilling and scoring

**Background.** Conditioning is trivial: prompt tokens are placed in the sequence and never
masked, during training (`keep`) and sampling alike. That gives you three capabilities in
one mechanism. Prompted generation. **Infilling**: masks anywhere, text on both sides, no
special fill-in-the-middle training. **Scoring**: the ELBO conditional on a prompt
estimates $-\log p(\text{continuation} \mid \text{prompt})$, which is how LLaDA evaluates
multiple-choice benchmarks. Two Monte-Carlo estimators of that conditional bound share the
expectation in eq. 6. The §3 training estimator draws $t$ and masks each of the $n$ scored
positions independently (Bernoulli). LLaDA's evaluator (`get_log_likelihood.py`) instead
draws the *count* $l$ uniformly from $`\{1, \dots, n\}`$, masks exactly $l$ scored positions
chosen uniformly, and weights by $n / l$:

```math
\hat{\mathcal{L}}_{\text{fixed}}(x_0) = \frac{n}{l} \sum_{i \in S_l} \mathrm{CE}_i(x_0 \text{ with } S_l \text{ masked}),
\qquad l \sim U\{1, \dots, n\}, \quad S_l \sim U\{S : |S| = l\} .
\qquad (11)
```

Its expectation is eq. 6 (Problem (conditioning) part (c)), but the number of masked tokens
no longer fluctuates for a given $l$, and a one-token continuation is scored *exactly* in a
single round, where the Bernoulli estimator needs thousands.

**Spec.** `infill(model, x_with_holes, steps)` is `denoise` on a `(B, T)` sequence with
`mask_id` wherever text is missing. `estimate_nll_bound(model, x0, num_mc, prompt_len,
scheme)`: the per-token bound on $-\log p(x_0[\texttt{prompt\textunderscore len}:] \mid
x_0[:\texttt{prompt\textunderscore len}])$, returned as `(B,)`. `scheme="bernoulli"` is the §3 estimator
with `keep = positions < prompt_len`; `scheme="fixed_count"` is eq. 11. Both average over
`num_mc` rounds and divide by $n = T - \texttt{prompt\textunderscore len}$; the §6 table reports
`fixed_count`. `cfg_scale` in `denoise` is eq. 8: run the model on `x` and on `x` with the
`cfg_keep` positions masked, combine the logits.

> **Problem (conditioning): Prompts, holes, guidance and the conditional bound (3 + 1 points)**
>
> (a) Implement `infill` and `estimate_nll_bound` for both schemes, and the `cfg_scale`
> branch of `denoise` (3 points). **Deliverable:** code passing
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -k "infill_only or nll_bound_conditional or cfg"
> ```
> `test_cfg_exact_oracle_one_step_greedy` pins the sign and scale of guidance exactly: with
> one step and greedy decoding the output must be the argmax of $`(1 + w)\, \ell_{\text{cond}}
> - w\, \ell_{\text{uncond}}`$. `test_nll_bound_conditional_llada_fixed_count_scheme`
> requires the fixed-count bound of a one-token continuation to equal its exact conditional
> NLL in a single round (to 1e-5), and the two-token case to converge to `window_nll_bound`
> over 600 rounds. `test_nll_bound_conditional_shape_and_prompt_never_masked` gives the
> Bernoulli estimator 3,000 rounds for the same one-token number.
>
> (b) *Optional:* the length search of Problem (infill_auto) below.
>
> (c) *Written: two estimators, one expectation* (1 point). Show that eq. 11 has the
> expectation in eq. 6: compute the probability that the fixed-count scheme masks a given
> subset $S$ with $|S| = k$, multiply by its weight $n / k$, and compare with $w_k$.
> Then give the probability that the Bernoulli scheme masks exactly $k$ of $n$ positions
> after integrating over $t \sim U(0, 1)$ (use the integral identity from Problem
> (elbo_loss) part (c)), and say in one sentence why the fixed-count scheme has lower
> variance although the two schemes mask the same subsets with the same overall frequency.
> **Deliverable:** a derivation of at most six lines plus the sentence.

**Spec (optional): choosing the hole length.** `window_nll_bound(model, x0, start, end)`:
the same bound for a short window conditional on everything outside it, computed *exactly*
by enumerating the $2^L - 1$ mask subsets with the weights of eq. 6 (size-$k$ subsets carry
weight $1 / (k \binom{L}{k})$; for $L = 1$ this is the conditional NLL itself), in total
nats, limited to $L \le 10$. `infill_auto(model, pieces, steps, hole_lengths, n_candidates,
reject)`: for each hole, left to right, and each candidate length, produce the greedy fill
and then `n_candidates` sampled fills as one batch (each `infill` call from a fresh
generator seeded with `seed`), score every fill with
`window_nll_bound` in total nats, skip degenerate fills (first/last token repeats its
neighbour, or `reject` says so), keep the lowest across lengths and candidates, and return
the filled sequence with the chosen spans and scores. This is what `dlm/play.py --text`
runs; the docstring is a 30-line convention rather than a derivation, which is why it is
optional.

> **Problem (infill_auto): Choosing the hole length, optional (0 points)**
>
> (a) Implement `window_nll_bound` and `infill_auto`. **Deliverable:** code passing
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -k "window or infill_auto"
> ```
> `test_window_nll_bound_is_exact_for_one_and_two_tokens` checks $L = 1$ against the plain
> conditional NLL and $L = 2$ against the average over the two generation orders (Problem
> (elbo_loss) part (c)) to 1e-5. `test_infill_auto_picks_lowest_bound_length_and_keeps_context`
> replicates the search by hand with greedy fills only, then checks that a rejected winner
> is skipped, that rejecting everything falls back, that sampled candidates can only
> improve the score, and that two holes are resolved left to right with both contexts intact.

**Notice.** `test_nll_bound_conditional_shape_and_prompt_never_masked` needs 3,000
Bernoulli rounds to confirm that a one-token continuation's bound equals its exact
conditional NLL: the estimator is unbiased but each sample is either zero or $\text{nll}/t$.
`test_nll_bound_conditional_llada_fixed_count_scheme` gets the same number exactly in *one*
round, because with one scored token $l$ is always 1. That is the whole case for LLaDA's
estimator, and the variance it removes is a real cost either way: scoring a benchmark with a
diffusion LM takes on the order of a hundred forward passes per example (LLaDA uses 128
Monte-Carlo masks) where an AR model needs one. When a paper reports diffusion-LM benchmark numbers, look for the estimator and
how many MC samples they used.

---

## §6 Training and the comparison with the autoregressive base model

Two runs are reported. The **size-matched run** is the base-model size ($d_\text{model} =
512$, 4 layers, 16 heads, $d_{ff} = 1344$, context 256, 10k BPE vocab, 22.7M parameters),
batch 128, 60,000 steps, about 1.5 GPU-hours on one H200 (86 ms/step alone on the card). The
**released model** (`data/dlm/ckpt/final.pt`, what `dlm/play.py` and the GPU test load) is
the same recipe with 8 layers (35.2M parameters), 100,000 steps and peak LR 6e-4 (1e-3 was
fine at 4 layers; the deeper model got the smaller peak), about 4.3 GPU-hours at 152
ms/step. Both use bf16 autocast, AdamW with the cosine schedule (warmup 1,000, weight decay
0.1, final LR a tenth of the peak), low-discrepancy $t$. Keep the token arrays on a local
disk: memory-mapping them from a network filesystem made the first attempt stall at
near-zero GPU utilisation.

```bash
# once: download TinyStories (2.2 GB) and tokenize it into data/dlm/ (shared with Modules 2 and 9);
# about 5 minutes with 32 cores. Add --max-docs 50000 for a smoke-test subset.
python -m nano_everything.core.prepare_tinystories

# size-matched run, ~1.5 GPU-hours on one H200; pick a GPU with CUDA_VISIBLE_DEVICES
python -m nano_everything.dlm.train --run main --max-steps 60000 --batch-size 128

# released model, ~4.3 GPU-hours
python -m nano_everything.dlm.train --run large --num-layers 8 --max-steps 100000 --batch-size 128 \
    --max-lr 6e-4 --min-lr 6e-5 --publish

# samples + likelihood comparison against data/base/ckpt/tinystories.pt
python -m nano_everything.dlm.generate --out modules/03_dlm/samples.md
```

`--publish` copies the final weights to `data/dlm/ckpt/final.pt`, where `dlm/play.py` and
the GPU test look. `--resume data/dlm/runs/main/checkpoints/step_20000.pt` continues an
interrupted run. The training loss (an NLL bound, nats/token) falls below 3 within the
first 1,000 steps for both runs; the 4-layer run crosses 2 around step 20k and flattens near
1.8 by 60k, the 8-layer run crosses 2 by step 10k, is at 1.72 by 40k and flat near 1.69 from
60k on while the validation bound keeps improving as the learning rate decays (1.70 at 42k,
1.53 at 100k). The validation bound is logged every `--eval-interval` steps (default 1,000;
the reference runs used 2,000) to `data/dlm/runs/<run>/logs/metrics.jsonl`.

> **Problem (comparison): Diffusion against the autoregressive base model (3 points)**
>
> Train the model or use the released checkpoint, run
> `python -m nano_everything.dlm.generate --out modules/03_dlm/samples.md`, and write half
> a page answering: Which model has the better likelihood number, and what exactly does that
> comparison mean given §3? At which step count do the diffusion samples become coherent?
> What is the tokens/second of each model at generation time and why (use your §4 (b)
> table)? **Deliverable:** the half page, `modules/03_dlm/samples.md` regenerated from your
> checkpoint, and the GPU test passing:
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -k trained_model
> ```
> `test_trained_model_generates_decodable_text` generates 64 tokens in 32 steps from
> "Once upon a time", requires more than 20 words of decodable text, and requires the
> model's own bound on its sample to be below 4 nats/token.

**Results from the reference runs** (full report for the released model, with all samples,
in `modules/03_dlm/samples.md`):

| model | params | nats/token | perplexity |
|---|---|---|---|
| masked diffusion, **released**, 8 layers, 100k steps × batch 128 (NLL **upper bound**, LLaDA fixed-count estimator, 32 MC masks × 20 val batches) | 35.2M | 1.620 | ≤ 5.05 |
| masked diffusion, size-matched, 4 layers, 60k steps × batch 128 (same estimator) | 22.7M | 1.777 | ≤ 5.91 |
| autoregressive baseline, 4 layers, 20k steps × batch 64 (exact NLL) | 22.7M | 1.256 | 3.51 |

Train-time estimates (Bernoulli, 8 MC masks × 8 batches) were 1.528 at step 100k for the
released model and 1.681 at step 60k for the size-matched one; the Bernoulli estimator on
the 32-mask batches gave 1.769 for the size-matched model, so the two estimators agree to a
hundredth of a nat at that budget. The MC bound is noisy at low mask counts: quote the
32-mask fixed-count numbers. The gap to the AR model is real, not a logging artifact: the
bound is loose by a few tenths of a nat and the masked objective is also a harder one (the
reading below says why). Doubling the depth and taking 1.7× the steps closed less than a
third of the gap, at 10× the AR run's tokens. Final training losses: 1.80 (4 layers), 1.69
(8 layers).

| generation, released model (batch 5 × 128 tokens, one H200) | tokens/s |
|---|---|
| diffusion, 8 steps | 3352 |
| diffusion, 32 steps | 1534 |
| diffusion, 128 steps | 385 |
| autoregressive baseline (4 layers), naive decode, single sequence | 142 |

The 4-layer diffusion model ran at 4155 / 2863 / 722 tokens/s on the same settings: every
denoising step is a full forward, so depth costs the sampler linearly.

- *Likelihood.* The AR model wins by 0.36 nats against the released model and 0.52 against
  the size-matched one, and the comparison is an exact value against an upper bound (§3).
  Three things sit inside the gap. *Tokens seen.* The size-matched diffusion run saw 60k ×
  128 × 256 ≈ 2.0B tokens and the released 8-layer run 3.3B, the AR base checkpoint 20k × 64
  × 256 ≈ 0.33B. The diffusion loss only supervises the masked positions (half the tokens on
  average), and every step sees a *different* corruption of the data, so masked-diffusion
  models are known to need several times more compute to reach the same likelihood (Nie et
  al. [6] estimate a constant factor of around 16× for the same loss). *A looser bound.* Eq. 6
  averages chain-rule NLLs over all generation orders (Problem (elbo_loss) part (c)); a
  denoiser that is not perfectly consistent across orders pays for it in the bound, not in
  the samples. *A harder objective.* Predicting a token from both sides with most of the
  sentence missing is not the same task as next-token prediction. Keep all three in mind
  before concluding anything about "which is better" from a single run.
- *Quality by step count* (temperature 0.8, top-p 0.95, low-confidence remasking): 8 steps
  is word salad with repetition loops (`Mr. Mr. Mr. Bear`); 32 steps is mostly grammatical
  with duplicated words and dangling clauses ("It was to rain", "He, his mom, and his dog");
  128 steps reads like TinyStories, with the occasional repeated clause ("the bowl was
  empty, and it was empty"). The 1-step greedy sample collapses to `named....` followed by
  periods, which is the marginal-independence failure of §4. The deeper model did not
  change this picture, only the likelihood: the step dial, not the parameter count, decides
  whether a sample is coherent. The 128-step samples are coherent but more repetitive than
  the AR baseline's, and noticeably templated ("Tim wanted to touch the X. Tim asked his mom,
  'Can I touch the X?' His mom said, 'Yes, but be careful.'" appears in three of the six
  128-step samples, the five sampled ones and the greedy one): low-confidence remasking
  commits to high-probability tokens first, and in
  TinyStories those are stock phrases. Random remasking trades that for more grammar slips.
- *Speed.* Tokens per second fall almost exactly as $1/\texttt{steps}$ (3352 → 1534 → 385
  for 8 → 32 → 128 steps; the ratios are 2.2× and 4.0× against 4× and 4×), which is eq. 10
  at a model small enough that each step is launch-bound rather than weight-bound. The AR
  baseline's 142 tokens/s is a *naive* decode that recomputes the whole prefix every step,
  so it is not the cached decoder of §4 (b); Module 1 (`modules/01_engine/README.md`) has
  that. No KV cache applies to the diffusion model: every denoising step is a full
  bidirectional forward over the whole sequence, and because every position's representation
  depends on tokens revealed since the last step, nothing from the previous step can be
  reused exactly. Fast-dLLM [9] recovers a cache *approximately* by freezing the K/V of
  already-decoded blocks in semi-autoregressive sampling, accepting a small quality loss for
  a large speedup; dKV-Cache [10] does something similar with delayed refresh. Whether exact
  caching is possible for diffusion LMs is an open problem, and it is the main reason their
  deployment story is unsettled.
- *Scoring.* Continuation scoring behaves as it should: after "Lily was very hungry, so
  she", the bound ranks "asked her mom for a snack." (1.43 nats/token) above "ate a big
  sandwich." (1.88) above "flew to the moon on a cat." (4.26), and the released model
  separates them more than the 4-layer one did (1.64 / 2.59 / 3.88).

**Notice.** Where diffusion wins outright is not in the likelihood table. Infilling and
any-order conditioning (`modules/03_dlm/samples.md`, infilling section) need no special
training. Controllable generation through guidance plugs in at sampling time. For tasks
with global constraints (sudoku, code with matching brackets, planning), parallel
refinement is a genuinely different inductive bias, and that is where the current research
excitement is. Read the two tables together the way a serving engineer would: the
likelihood gap is a training-compute question (the 16× factor), the speed column is a
sampling question (eq. 10), and the two are independent dials.

---

## Try it

`dlm/play.py` loads `data/dlm/ckpt/final.pt` by default (`--ckpt` for another file, `--impl
skeleton` to drive your own implementation; it runs on CPU if no GPU is visible). Knobs:
`--steps` (denoising steps), `--remasking low_confidence|random`, `--temperature`, `--top-p`,
`--block-length` (semi-autoregressive), `--cfg-scale` (guidance against the prompt-masked
prediction), `--hole-len` (`auto` or a number), `--n` samples, `--seed`; `--help` documents
each.

```bash
# 1. unconditional stories (starts from the <|endoftext|> document separator)
python -m nano_everything.dlm.play --n 2

# 2. continue a prompt
python -m nano_everything.dlm.play --prompt "Once upon a time, there was a dragon who" --n 2

# 3. fill in the middle: ___ marks a hole; its length is searched (1..6 tokens) by likelihood
#    (--hole-len N fixes it, --max-hole-len changes the range)
python -m nano_everything.dlm.play --text "Tom found a ___ in the garden and he was so happy that he ___ all day."

# 4. semi-autoregressive: fill 32-token blocks left to right, 64 steps per block
#    (4 blocks × 64 = 256 steps in LLaDA's total-steps convention)
python -m nano_everything.dlm.play --prompt "The little robot" --block-length 32 --n 2

# 5. feel the dial: few steps + random remasking + hot sampling
python -m nano_everything.dlm.play --steps 8 --remasking random --temperature 1.0 --n 1
```

Real, unedited output of the five commands from the released checkpoint (`--seed 0`; square
brackets mark the filled holes; the last line of each is the script's timing line), with an
honest reading of each:

```
$ python -m nano_everything.dlm.play --n 2
Once upon a time, there was a little girl named Lily. She loved to play outside all day. One day, she saw a big, harmless bug bug. It was very pretty and wanted to touch it.
Lily ran to her mom and said, "Mom, I found a big, pretty bug!" Her mom smiled and said, "That's great, Lily! But's don't touch it." Lily listened to her and did not touch touch. Mr.
The next day, Lily went outside to play again. She saw a big, shiny thing on the ground. She picked it up and showed it to Mr 

Once upon a time, there was a little boy named Tim. Tim loved to play in the park. One day, he saw a big bear. "Mr. Bear," said Tim. "Can you help me?"?"
The bear smiled and said, "Yes, I can help you. Now, let's look for the bunny."
Tim and the bear looked for the bunny. They looked behind trees and in the bushes. Then, they saw a small bunny. The bunny was surprised and happy.
"Thank you, Tim!" said the bunny. "You are very kind." Tim smiled and said, "You 

[dlm_play] 256 tokens in 1.19s (216 tok/s)
```

**Reading.** Two coherent plots (Lily and the bug; Tim, the bear and the bunny) with
dialogue that opens and closes its quotes, in 64 steps for 128 tokens. The slips are doubled
words ("bug bug", "did not touch touch"), a stray `Mr.` and a doubled `?"?"`: a token
committed early under low-confidence remasking that later steps cannot revise, because this
schedule never re-masks a committed token. 128 steps (see `modules/03_dlm/samples.md`)
gives cleaner text at twice the cost.

```
$ python -m nano_everything.dlm.play --prompt "Once upon a time, there was a dragon who" --n 2
Once upon a time, there was a dragon who lived to the woods. He was very kind and liked to help his friends in the woods.One day, the woods were very and the sun started to rise. The dragon was scared and didn't know what to do.
Then, a little bird flew down and said, "Don't be scared, Mr.. I will help you." The bird flew up high and pushed the dragon out of the cave. The dragon was happy and said, "Thank you, little bird!"
The bird and the the dragon became good friends. They played together every day. The dragon was not scared anymore because the bird had helped him. 

Once upon a time, there was a dragon who lived to the woods. The dragon was very nice and liked to play with the kids and animals. One day, the dragon saw a little girl in the woods. The girl was lost and wanted to go home.
The dragon wanted to help the girl. He said, "Don't be scared. I will lead you to your home." The girl smiled and said, "Thank you, dragon!" I am not scared anymore.
Lily and the dragon walked through the woods. They saw many animals and played together. They saw a dog and a squirrel. Then, they saw a squirrel. the dragon showed the girl her home. 

[dlm_play] 256 tokens in 1.20s (213 tok/s)
```

![32-step denoising trajectory](samples/denoise.gif)

*Figure 4. The same prompt as a 32-step trajectory (low-confidence remasking, temperature
0.5, seed 0, 64 positions): every step predicts all masked tokens, keeps the most confident
ones and re-masks the rest. Watch the confident function words and names land first and the
middle of sentences last.*

**Reading.** The prompt is respected exactly (it is never masked) and both continuations
are complete little stories: a bird helps a scared dragon, a dragon leads a lost girl home.
Both open with "lived to the woods" (a TinyStories-ism the 4-layer model also produced),
and the second introduces "Lily" without naming the girl first. Compare the AR baseline in
`modules/03_dlm/samples.md`, which is cleaner at 22.7M parameters; this is the quality cost
of the diffusion bound being a third of a nat looser even after doubling the depth.

```
$ python -m nano_everything.dlm.play --text "Tom found a ___ in the garden and he was so happy that he ___ all day."
Tom found a [ cream] (len 1, 3.46 nats) in the garden and he was so happy that he [ ate it] (len 2, 1.97 nats) all day. 

Tom found a [ cream] (len 1, 3.46 nats) in the garden and he was so happy that he [ ate it] (len 2, 1.97 nats) all day. 

Tom found a [ cream] (len 1, 3.46 nats) in the garden and he was so happy that he [ ate it] (len 2, 1.97 nats) all day. 

[dlm_play] 2 hole(s) × 3 sample(s) in 8.1s (1.35 s per hole)
```

![fill in the middle: length search then fill](samples/infill.gif)

*Figure 5. The length search on another sentence ("Once upon a time, there was a little ___
who lived in a big ___ with her mom."): each hole is tried at one to six `[MASK]`s, each fill
is scored by the exact conditional NLL bound (eq. 6), and the lowest wins before the next
hole is searched.*

**Reading.** Both holes now respect both sides grammatically: "Tom found a cream in the
garden" and "so happy that he ate it all day" parse, where the 4-layer model produced "he He
played with the toy". The search tried one to six tokens, greedy plus four sampled fills
each, and the exact bound on $-\log p(\text{fill} \mid \text{both sides})$ picked a one-token
noun and a two-token verb phrase. "cream" is a poor noun (3.46 nats; the model has no strong
candidate for what one finds in a garden) and "ate it all day" is only half sensible, so
read this as grammar fixed, semantics still weak. The three samples are identical because
the greedy fill won every time; `--seed` or `--temperature 1.0` changes the sampled
candidates, not the greedy one. The search costs six denoising runs of batch five per hole
instead of one (eight seconds here for two holes × three samples on an H200, 35M
parameters).

**More than one sample.** One continuation or one fill can be a lucky draw, so
`modules/03_dlm/make_showcase.py` runs 12 prompts × 3 seeds through `generate` (64 tokens,
32 steps) and 18 sentences × 3 seeds through `infill_auto`, and keeps only outputs that pass
three objective checks: every word occurs in the TinyStories validation split, the model's
own NLL bound is low (≤ 2 nats/token for a continuation, ≤ 4 nats for a fill), and a grammar
pass (no doubled word or punctuation, balanced quotes, no stray capital, a fill that stays
inside its sentence). About half pass: 19/36 continuations and 29/54 fills; the typical
failure is a doubled word ("her brother brother") or a doubled period for continuations,
and for fills one the model itself rates above 4 nats: a sub-word token ("The dog saw a
**w**") or the wrong part of speech ("could not **high** like the other birds"). The four
best of each are below, with the denoising order shown step by step; the full table, the
pass rates and the worst outputs verbatim are in
[`samples/showcase.md`](samples/showcase.md).

![showcase gallery](samples/showcase_gallery.gif)

**Notice.** A masked diffusion LM cannot decide how long a span is. The number of `[MASK]`
tokens is fixed before denoising, so a hole that is too long gets padded with punctuation
and a fresh clause, and one that is too short truncates. Nothing in the training objective
ever asked the model to predict length; an AR model handles it for free by emitting tokens
until it stops. In practice infilling tools do what `infill_auto` does: fill at several
lengths and keep the most likely by the model's own likelihood, at the cost of one
denoising run per candidate length, six here. (The scoring primitive, conditional
likelihood of a fixed candidate, is the one LLaDA uses to rank multiple-choice answers;
LLaDA itself does not search span lengths.) Compare per-fill *totals*, not per-token
averages: per token, a long fill that opens a new and highly predictable sentence always
wins. The alternative is a training-recipe choice, not a property of masked diffusion:
LLaDA's SFT stage pads every response with `<|eos|>` tokens to a fixed length, so the model
learns to emit EOS and effectively picks its own response length (pretraining still uses
fixed-length sequences, with 1% of documents cut to a random length). Block diffusion
(BD3-LM [11]) gets variable length a different way, by generating autoregressively block by
block. This module has no SFT stage, so the search above is what you get.

**Notice.** The likelihood criterion has blind spots that a bigger model does not fix,
because they are properties of the criterion. A fill that is pure punctuation costs almost
nothing: given "The ___ was very ___ so she ran", the 4-layer model's exact bound put "," in
the second hole at 0.03 nats, since a comma is probable almost anywhere. A fill that repeats
its neighbour is cheap for the same reason ("The [The girl]", 0.88 nats). `infill_auto`
therefore skips candidates whose first or last token repeats the adjacent token, and
`dlm/play.py` adds a text-level `reject` (pure punctuation, or the same word as the
neighbour regardless of the leading-space token variant); if every candidate is rejected,
the best unfiltered one is used. The released model on the same sentence:

```
$ python -m nano_everything.dlm.play --text "The ___ was very ___ so she ran to the ___ and cried." --n 2
The [ room] (len 1, 0.55 nats) was very [. She was scared,] (len 5, 3.72 nats) so she ran to the [ room] (len 1, 0.04 nats) and cried. 

The [ wall] (len 1, 0.38 nats) was very [ny,] (len 2, 3.55 nats) so she ran to the [ wall] (len 1, 0.38 nats) and cried. 

[dlm_play] 3 hole(s) × 2 sample(s) in 10.1s (1.69 s per hole)
```

Honest reading: worse than the 4-layer model here. The noun that fits "ran to the ___"
("room", "wall") is copied into the first hole at almost no cost (0.04 nats for the second
"room"), and the middle hole, which needs an adjective, gets a sentence break or a fragment
("ny,"). Nothing penalises two holes taking the same word, and "was very ___ so" is a slot
the model never ranks an adjective highest for. A rule-based filter removes the degenerate
outputs it was written for; it cannot add understanding, and a stronger denoiser moved the
likelihood (§6) without moving this.

```
$ python -m nano_everything.dlm.play --prompt "The little robot" --block-length 32 --n 2
The little robot was very happy. He played with the ball all day long. The sun was shining, and the sky was blue. The little robot had a great day. He knew he could always find the big red ball. 

The little robot had an idea. It made a big house for the robot. The robot was happy. The robot and the robot were friends. They played together every day. The robot was not sad anymore. The robot was not sad anymore. 

[dlm_play] 256 tokens in 3.66s (70 tok/s)
```

**Reading.** Each 32-token block is denoised with the previous blocks fixed, so the
left-to-right dependency structure of the data is respected at block granularity while 32
tokens are still filled in parallel. Both samples are short, complete stories that end at
`<|endoftext|>`, and both show the characteristic repetition of greedy-ish remasking ("The
robot was not sad anymore. The robot was not sad anymore.", "The robot and the robot were
friends"). The cost is sequential blocks: 4 blocks × 64 steps is 256 forward passes for 256
tokens, three times the wall time of command 1. LLaDA's `generate.py` defaults to a single
block (`block_length = gen_length = 128`); 32-token blocks are the setting of its sampling
ablation (Appendix B.4), and the paper's benchmarks use pure diffusion sampling, one block
with as many steps as tokens (Appendix B.6).

```
$ python -m nano_everything.dlm.play --steps 8 --remasking random --temperature 1.0 --n 1
Once upon a time, there was a little lizard who lived deep in his the castle. One day, they were playing and their friends Lily was not happy. "I am just like a frog!" said the little lizard. His mom said, "Lily told Tim about you like to cook and eat and!"
 all the friends came to by a plan to try the bug from chocolate. They told Tim, "Please not " us! We don't want to sleep here tomorrow The spicy bug is too yummy to eat!" Tim tall one tried the inOk at his and started to chew it. spicy bug flew away very sad. 

[dlm_play] 128 tokens in 0.43s (299 tok/s)
```

**Reading.** Incoherent, as intended: eight steps means sixteen tokens are committed per
step from nearly independent marginals, random remasking does not even pick the confident
ones first, and temperature 1.0 samples the tails. Individual phrases are English ("His mom
said", "flew away very sad"), but the sentence structure is gone and names drift (Lily, Tim,
the lizard). This is the §4 argument made visible: the quality of parallel decoding is
bought with steps and with the order in which tokens are committed.

---

## Appendix A: how this maps to the real system

The real system is LLaDA [5]; MDLM [2] and Dream-7B [7] are named where they differ. Only
width, depth, data and steps shrink; the rows marked SIMPLIFIED or OMITTED are the only
places the mechanism differs. Verdicts: SAME = the mechanism matches up to scale; SIMPLIFIED
= same mechanism, a real-system detail dropped (what the real one is); OMITTED = the real
system has a component with no counterpart here (why).

| Component | This module (`dlm/reference.py`) | Real system (where it lives) | Verdict |
|---|---|---|---|
| Data, tokenizer | TinyStories, 10k BPE, 256-token windows cut from EOT-separated documents; released model 8 layers / 35.2M params | LLaDA: 2.3T tokens, LLaMA-style tokenizer (126,464 entries), 4096-token sequences (paper §2.2) | SIMPLIFIED (scale only) |
| Forward process | absorbing: each token → `[MASK]` independently w.p. $t$ (`forward_mask`, eq. 1) | LLaDA eq. 1 / MDLM §3, identical | SAME |
| $t$ sampling | low-discrepancy across the batch (`sample_t`, eq. 2) | MDLM's low-discrepancy sampler; LLaDA draws $t$ i.i.d. uniform (eq. 3) | SAME as MDLM (LLaDA: i.i.d.) |
| Architecture | bidirectional Transformer, RoPE, RMSNorm, SwiGLU, one extra `[MASK]` embedding row, $V$ output logits | LLaDA: LLaMA-style Transformer without the causal mask (Table 5: 32 layers, $d$ 4096, 32 heads, 32 KV heads, FFN 12288, vocabulary 126,464; 8.02B parameters, 6.98B non-embedding); MDLM: DiT backbone | SAME |
| Time input | none | LLaDA: none, justified by RADD's time-independence result (Appendix A.1); MDLM: optional adaLN conditioning | SAME (LLaDA) |
| Objective | $\sum_{\mathcal{M}} \mathrm{CE} / t$, divided by $T$, batch mean (`diffusion_loss`, eq. 4) | LLaDA eq. 3; MDLM ELBO in its continuous-time form | SAME |
| Variable-length training | none: fixed 256-token windows | LLaDA pretraining cuts 1% of documents to a random length; SFT pads responses with EOS to a fixed length so the model learns to stop | OMITTED (pretraining only; see the Try-it Notice) |
| Initialisation | from scratch, or `--init-from-ar` with the AR weights loaded unchanged | LLaDA: scratch; Dream-7B: Qwen2.5-7B weights plus a one-position *shift* so the AR head's next-token alignment is reused | SIMPLIFIED (no shift; Appendix B) |
| Sampler | iterative unmasking, low-confidence or random remasking, semi-AR blocks, `steps` **per block**, temperature + top-p sampling, confidence = probability of the sampled token under the sampled distribution (`denoise`, `predict_x0`, eq. 7) | LLaDA `generate.py` (Algorithm 5): same remasking rules; `steps` is the **total** split across blocks; temperature via Gumbel noise on the logits (equivalent to sampling), confidence from the untempered softmax, no top-p | SIMPLIFIED (steps unit, confidence definition) |
| Classifier-free guidance | $`(1 + w)\, \ell_{\text{cond}} - w\, \ell_{\text{uncond}}`$, uncond = prompt replaced by `[MASK]` (eq. 8) | LLaDA `generate.py` / `get_log_likelihood.py`, same formula (`cfg_scale`) | SAME |
| Likelihood | `estimate_nll_bound(scheme="fixed_count")`: mask exactly $`l \sim U\{1..n\}`$ tokens, weight $n/l$ (eq. 11, reported); `"bernoulli"` for training logs | LLaDA `get_log_likelihood.py`: the fixed-count estimator with the counts $l$ stratified across the batch (as eq. 2 stratifies $t$), 128 MC samples | SAME (counts i.i.d. here) |
| Exact window bound | `window_nll_bound`: enumerate all mask subsets of a ≤ 10-token window with the weights of eq. 6 | not in any real system | n/a (pedagogical) |
| Infilling | fixed-length `[MASK]` spans with context on both sides (`infill`); length search by likelihood (`infill_auto`) | LLaDA: the same fixed-length masking in its demos; no length search | SAME (search is ours) |
| Recipe | AdamW, cosine (peak 1e-3 at 4 layers, 6e-4 at 8), warmup 1k, 60k–100k × 128 × 256 ≈ 2–3.3B tokens, bf16, one GPU | LLaDA: warmup-stable-decay schedule, 2.3T tokens, 0.13M H800-hours (paper §2.2) | SIMPLIFIED (scale, schedule) |
| SFT / alignment | none | LLaDA: SFT on 4.5M pairs with EOS padding | OMITTED (this module is pretraining only) |
| Inference caching | none: every step is a full forward (eq. 10) | LLaDA: none either; Fast-dLLM / dKV-Cache add approximate block caches | OMITTED (open problem, §6) |
| Evaluation | NLL bound vs the AR model's exact NLL on the same data; samples at 8/32/128 steps; tokens/s; the scored showcase | LLaDA: conditional-likelihood and generative benchmarks via lm-eval-harness | SIMPLIFIED |

Where to read the real code and papers, by section:

| Section | Paper | Code |
|---|---|---|
| §1–§3 | D3PM [1] (absorbing process); MDLM [2] (§3.4 continuous-time ELBO and schedule invariance, §3.5.1 low-discrepancy sampler, §3.2.3 zero masking probabilities); MD4 [3]; RADD [4] (time independence) | `kuleshov-group/mdlm` (`diffusion.py`) |
| §2, §4, §5 | LLaDA [5]: Appendix A.1 for the no-time-embedding argument, Algorithm 5 for low-confidence remasking (Algorithm 4 is random remasking), eq. 3 for the loss, eq. 6 (§2.4) for the fixed-count likelihood estimator, Appendix B.4 for the block-length ablation, B.6 for how the benchmarks are sampled | `ML-GSAI/LLaDA` (`generate.py`: `get_num_transfer_tokens`, `cfg_scale`; `get_log_likelihood.py`: the fixed-count estimator) |
| §2 adaptation | DiffuLLaMA [18] (adapting AR checkpoints); Dream-7B [7] (AR initialisation, the shift) | `HKUNLP/DiffuLLaMA`, `HKUNLP/Dream` |
| §4 cost | LLaDA [5] Table 5 (the shapes); NVIDIA H100 datasheet [17] (the roofline numbers) | |
| §6 scaling | Nie et al. [6] ("Scaling up masked diffusion models on text", the 16× factor) | |
| §6 caching | Fast-dLLM [9]; dKV-Cache [10]; Block Diffusion [11] | `NVlabs/Fast-dLLM` |
| products | Gemini Diffusion [16], Mercury [15] | |

## Appendix B: extensions

- **AR initialisation.** `--init-from-ar data/base/ckpt/tinystories.pt` with the same
  number of steps: does the bound drop faster than from scratch? Dream [7] says yes, and
  adds a *shift*: the logit at position $i$ predicts token $i+1$, so the AR head is reused as
  is. Adding a `--shift-targets` flag and comparing the bound after equal steps with and
  without it reproduces Dream's key design choice in about a GPU-hour.
- **Block caching.** Implement Fast-dLLM's approximate KV cache [9] in `denoise` for
  semi-autoregressive sampling and measure the quality loss against the exact sampler, then
  redo the §4 (b) accounting with the cached block's cost removed.
- **Tighter likelihood.** Antithetic $t$ pairs or importance-weighted masks to cut the
  estimator variance; report the same bound with fewer forward passes. `window_nll_bound`
  is the exact oracle to measure the variance against.
- **Remasking strategies.** Entropy-based and margin-based confidence, or ReMDM-style [12]
  re-masking of already-committed tokens (the one thing that would fix the doubled words in
  the Try-it samples), compared at equal step counts.
- **Guidance.** Train with the prompt randomly dropped (so the unconditional branch is
  trained) and sweep `--cfg-scale`.
- **Score-entropy instead of masked cross-entropy.** SEDD [13] parameterises the ratio
  $p(x')/p(x)$ rather than $p(x_0 \mid x_t)$; for the absorbing process RADD [4] shows the
  two are equivalent, which the §3 tests could verify numerically.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 forward_process | 2 | | 2 |
| §2 denoiser | 2 | | 2 |
| §3 elbo_loss | 4 | 4 (b, c) | 8 |
| §4 sampling | 4 | 3 (b) | 7 |
| §5 conditioning | 3 | 1 (c) | 4 |
| §5 infill_auto (optional) | 0 | | 0 |
| §6 comparison | 3 | | 3 |
| **Total** | **18** | **8** | **26** |

Code points are earned by the `-k` groups passing with `DLM_IMPL=skeleton`; the §6 points by
the half-page write-up plus the GPU test; written points by matching Appendix D within
rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (elbo_loss) part (b): where the 1/t weight comes from</summary>

(i) With $t_k = k/N$ and $s = t_k - 1/N$, eq. 5 gives for step $k$ the term
$`\frac{1/N}{t_k}\, \mathbb{E}_{x_{t_k}}\big[\sum_{i \in \mathcal{M}(x_{t_k})} \mathrm{CE}_i\big]`$.
The $k = 1$ term has $s = 0$ and reveal probability $1$: it is the reconstruction term
$\mathbb{E}[-\log p_\theta(x_0 \mid x_{1/N})]$, treated below. Summing the other $N - 1$
terms, $k = 2, \dots, N$,

```math
\sum_{k=2}^{N} \frac{1}{N} \cdot \frac{1}{t_k}\, g(t_k) \;\xrightarrow{N \to \infty}\; \int_0^1 \frac{1}{t}\, g(t)\, dt,
\qquad g(t) = \mathbb{E}_{x_t}\Big[\sum_{i \in \mathcal{M}(x_t)} \mathrm{CE}_i(x_t)\Big],
```

which is eq. 4 (the integrand is bounded: $g(t) \le t \cdot n \cdot \max \mathrm{CE}$, since
each of the $n$ positions is masked with probability $t$, so $g(t)/t \le n \max \mathrm{CE}$
and the Riemann sum converges). The reconstruction term at $t_1 = 1/N$ is
$\mathbb{E}[-\log p_\theta(x_0 \mid x_{1/N})] = g(1/N) \le n \max \mathrm{CE} / N \to 0$: at
noise level $1/N$ almost nothing is masked, and the visible tokens are reconstructed exactly.

(ii) With masking probability $\mu(t)$ the posterior reveal probability is $(\mu(t) -
\mu(s)) / \mu(t)$, so step $k$ contributes $`\frac{\mu(t_k) - \mu(t_{k-1})}{\mu(t_k)}\, g_\mu(t_k)`$
where $g_\mu(t)$ is the expected masked cross-entropy when each token is masked with
probability $\mu(t)$. The sum tends to $`\int_0^1 \frac{\mu'(t)}{\mu(t)}\, g_\mu(t)\, dt`$.
Substitute $u = \mu(t)$, $`du = \mu'(t)\, dt`$: the integral becomes $`\int_0^1 \frac{1}{u}\,
g(u)\, du`$ because $g_\mu(t)$ depends on $t$ only through the masking probability $\mu(t) =
u$. That is eq. 4 again: every strictly increasing schedule gives the same bound, the
linear one is just the identity substitution, and the code uses it.

</details>

<details><summary>Problem (elbo_loss) part (c): the bound as a sum over mask subsets</summary>

(i) The probability that exactly the subset $S$ with $|S| = k$ is masked at level $t$ is
$t^k (1 - t)^{n - k}$; multiplied by the weight $1/t$ and integrated,

```math
w_k = \int_0^1 t^{k-1} (1 - t)^{n-k}\, dt = \frac{(k-1)!\,(n-k)!}{n!}
= \frac{1}{k} \cdot \frac{k!\,(n-k)!}{n!} = \frac{1}{k \binom{n}{k}} ,
```

using the identity with $a = k$, $b = n - k + 1$. The $\binom{n}{k}$ subsets of size $k$
share total weight $1/k$.

(ii) For $n = 2$: $w_1 = 1/2$ (two singletons) and $w_2 = 1/2$ (one pair), so

```math
\begin{aligned}
\mathcal{L} &= \tfrac{1}{2}\,\mathrm{CE}(x^1 \mid m, x^2) + \tfrac{1}{2}\,\mathrm{CE}(x^2 \mid x^1, m)
+ \tfrac{1}{2}\big[\mathrm{CE}(x^1 \mid m, m) + \mathrm{CE}(x^2 \mid m, m)\big] \\
&= \tfrac{1}{2}\big[\underbrace{\mathrm{CE}(x^1 \mid m, m) + \mathrm{CE}(x^2 \mid x^1, m)}_{\text{order } 1 \to 2}\big]
+ \tfrac{1}{2}\big[\underbrace{\mathrm{CE}(x^2 \mid m, m) + \mathrm{CE}(x^1 \mid m, x^2)}_{\text{order } 2 \to 1}\big],
\end{aligned}
```

the average over the two generation orders of the chain-rule negative log-likelihood. This
is exactly what `test_window_nll_bound_is_exact_for_one_and_two_tokens` computes by hand,
and `test_loss_is_unbiased_estimate_of_elbo_brute_force` is the same sum with the $w_k$
written as Beta functions.

(iii) If the denoiser's conditionals came from one consistent joint distribution
$p_\theta$, every order's chain-rule sum would equal $-\log p_\theta(x_0)$ exactly, so the
bound would be tight; the slack in eq. 4 is precisely the denoiser's inconsistency across
generation orders (plus, for $n = 1$, nothing: the bound is tight for single tokens, which
is the §3 test).

</details>

<details><summary>Problem (sampling) part (b): forward passes and FLOPs per generated token at LLaDA-8B shapes</summary>

(i) Parameters the forward pass multiplies by:
$N_{\text{blocks}} = 32 \cdot (4 \cdot 4096^2 + 3 \cdot 4096 \cdot 12288) = 32 \cdot (67.1\text{M} + 151.0\text{M}) = 6.98 \times 10^9$;
$N_{\text{head}} = 126{,}464 \cdot 4096 = 0.518 \times 10^9$; $N = 7.50 \times 10^9$ (the
embedding table is another $0.518 \times 10^9$, which brings the total to LLaDA's quoted
8.0B). One forward over $S = 256$ tokens, eq. 9:
$2 \cdot 7.50 \times 10^9 \cdot 256 = 3.84 \times 10^{12}$ plus attention
$4 \cdot 32 \cdot 256^2 \cdot 4096 = 3.4 \times 10^{10}$, so $F(256) = 3.87 \times 10^{12}
\approx 3.9$ TFLOPs, or 15 GFLOPs per token processed.

(ii), (iii) The AR decoder with a cache: $2 N + 4 L \bar{S} d = 1.50 \times 10^{10} + 4 \cdot
32 \cdot 128 \cdot 4096 = 1.50 \times 10^{10} + 6.7 \times 10^{7} \approx 15$ GFLOPs per
generated token. Diffusion, eq. 10 with $S = G = 256$: $\texttt{steps} \cdot F(256) / 256 =
\texttt{steps} \cdot 1.51 \times 10^{10}$, so the ratio to AR is the step count itself (257
with the attention terms, 260 to two figures):

| sampler | full-sequence passes / token | token-forwards / token | TFLOPs / token | ratio to AR | tokens/s floor (H100, batch 1) |
|---|---|---|---|---|---|
| diffusion, 256 steps | 1 | 256 | 3.9 | 260× | 220 |
| diffusion, 64 steps | 0.25 | 64 | 0.97 | 64× | 890 |
| diffusion, 64 steps + CFG | 0.5 | 128 | 1.9 | 130× | 450 |
| diffusion, 8 steps | 1/32 | 8 | 0.12 | 8× | 7,100 |
| AR with KV cache | 1 (of one token) | 1 | 0.015 | 1 | 220 |

(iv) Weights in bf16: $2 \cdot 7.50 \times 10^9 = 15.0$ GB, streamed once per forward:
$15.0 / 3350 = 4.5$ ms. One AR decode step moves 15 GB and does 15 GFLOPs (0.015 ms of
arithmetic), so its floor is 4.5 ms: 220 tokens/s. One diffusion step over 256 tokens moves
the same 15 GB and does $3.87 \times 10^{12} / 989 \times 10^{12} = 3.9$ ms of arithmetic,
so its floor is $\max(4.5, 3.9) = 4.5$ ms as well. Tokens per second: $`256 / (\texttt{steps}
\cdot 4.5\,\text{ms})`$ = 220 at 256 steps, 890 at 64, 7,100 at 8; guidance doubles the
forwards (450 at 64 steps). A forward over $S$ tokens has arithmetic intensity $2 N S / 2 N
= S$ FLOP per byte, so it becomes compute-bound at the machine balance $S^* = 989 / 3.35
\approx 295$ tokens. At batch 1 the diffusion LM is faster than the AR decoder exactly when
it takes fewer steps than it generates tokens, because every denoising step over at most
$S^* \approx 300$ tokens costs the same wall-clock as one AR step; beyond that length each
step slows by $S / S^*$ (3.5× at LLaDA's 1024-token generations), and the arithmetic in the
table is no longer free.

</details>

<details><summary>Problem (conditioning) part (c): two estimators, one expectation</summary>

Fixed count: $l$ is uniform on $`\{1, \dots, n\}`$ and, given $l = k$, the subset is uniform
over the $\binom{n}{k}$ subsets of size $k$, so a particular $S$ with $|S| = k$ is masked with
probability $\frac{1}{n} \cdot \frac{1}{\binom{n}{k}}$. Multiplied by the weight $n / k$ this
gives $\frac{1}{k \binom{n}{k}} = w_k$, the weight of eq. 6, so
$\mathbb{E}[\hat{\mathcal{L}}_{\text{fixed}}] = \sum_{S} w_{|S|} \sum_{i \in S} \mathrm{CE}_i = \mathcal{L}$.

Bernoulli: the number of masked positions is $\mathrm{Bin}(n, t)$, and integrating over $t$,
$`\Pr[\text{count} = k] = \binom{n}{k} \int_0^1 t^k (1-t)^{n-k}\, dt = \binom{n}{k}
\frac{k!\,(n-k)!}{(n+1)!} = \frac{1}{n+1}`$ for every $k = 0, \dots, n$. So the Bernoulli
scheme also masks every count equally often (with $k = 0$ wasting one round in $n + 1$) and
every subset of a given size equally often; the two schemes visit the same subsets with the
same frequencies. The difference is in the weights: the fixed-count scheme applies the
deterministic weight $n / k$ to a subset of size $k$, whereas the Bernoulli scheme applies
$1 / t$, and $t$ is still random given the realised subset (any $t$ can produce any
subset), so for the same subset the weight is itself a random variable (a one-token
continuation is scored as $0$ or $\mathrm{nll} / t$ instead of exactly $\mathrm{nll}$),
which is pure added variance.

</details>

## References

1. J. Austin, D. D. Johnson, J. Ho, D. Tarlow, R. van den Berg. *Structured Denoising Diffusion Models in Discrete State-Spaces (D3PM).* NeurIPS 2021. https://arxiv.org/abs/2107.03006
2. S. S. Sahoo, M. Arriola, Y. Schiff, A. Gokaslan, E. Marroquin, J. T. Chiu, A. Rush, V. Kuleshov. *Simple and Effective Masked Diffusion Language Models (MDLM).* NeurIPS 2024. https://arxiv.org/abs/2406.07524
3. J. Shi, K. Han, Z. Wang, A. Doucet, M. K. Titsias. *Simplified and Generalized Masked Diffusion for Discrete Data (MD4).* NeurIPS 2024. https://arxiv.org/abs/2406.04329
4. J. Ou, S. Nie, K. Xue, F. Zhu, J. Sun, Z. Li, C. Li. *Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data (RADD).* ICLR 2025. https://arxiv.org/abs/2406.03736
5. S. Nie, F. Zhu, Z. You, X. Zhang, J. Ou, J. Hu, J. Zhou, Y. Lin, J.-R. Wen, C. Li. *Large Language Diffusion Models (LLaDA).* arXiv:2502.09992, 2025. https://arxiv.org/abs/2502.09992
6. S. Nie, F. Zhu, C. Du, T. Pang, Q. Liu, G. Zeng, M. Lin, C. Li. *Scaling up Masked Diffusion Models on Text.* ICLR 2025. https://arxiv.org/abs/2410.18514
7. J. Ye, Z. Xie, L. Zheng, J. Gao, Z. Wu, X. Jiang, Z. Li, L. Kong. *Dream 7B: Diffusion Large Language Models.* arXiv:2508.15487, 2025. https://arxiv.org/abs/2508.15487
8. J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop on Deep Generative Models; arXiv:2207.12598, 2022. https://arxiv.org/abs/2207.12598
9. C. Wu, H. Zhang, S. Xue, Z. Liu, S. Diao, L. Zhu, P. Luo, S. Han, E. Xie. *Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding.* arXiv:2505.22618, 2025. https://arxiv.org/abs/2505.22618
10. X. Ma, R. Yu, G. Fang, X. Wang. *dKV-Cache: The Cache for Diffusion Language Models.* arXiv:2505.15781, 2025. https://arxiv.org/abs/2505.15781
11. M. Arriola, A. Gokaslan, J. T. Chiu, Z. Yang, Z. Qi, J. Han, S. S. Sahoo, V. Kuleshov. *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models (BD3-LM).* ICLR 2025. https://arxiv.org/abs/2503.09573
12. G. Wang, Y. Schiff, S. S. Sahoo, V. Kuleshov. *Remasking Discrete Diffusion Models with Inference-Time Scaling (ReMDM).* NeurIPS 2025; arXiv:2503.00307. https://arxiv.org/abs/2503.00307
13. A. Lou, C. Meng, S. Ermon. *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution (SEDD).* ICML 2024. https://arxiv.org/abs/2310.16834
14. J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019. https://arxiv.org/abs/1810.04805
15. Inception Labs. *Mercury: Ultra-Fast Language Models Based on Diffusion.* arXiv:2506.17298, 2025. https://arxiv.org/abs/2506.17298
16. Google DeepMind. *Gemini Diffusion.* Model page, 2025. https://deepmind.google/models/gemini-diffusion/
17. NVIDIA. *NVIDIA H100 Tensor Core GPU datasheet* (3.35 TB/s HBM3, 989 TFLOP/s dense BF16, SXM). 2023. https://www.nvidia.com/en-us/data-center/h100/
18. S. Gong, S. Agarwal, Y. Zhang, J. Ye, L. Zheng, M. Li, C. An, P. Zhao, W. Bi, J. Han, H. Peng, L. Kong. *Scaling Diffusion Language Models via Adaptation from Autoregressive Models (DiffuLLaMA).* ICLR 2025. https://arxiv.org/abs/2410.17891
