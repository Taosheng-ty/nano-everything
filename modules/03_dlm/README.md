# Module 3: Diffusion as a Language Model

*Part of [nano-everything](../../README.md), module 3. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You trained an autoregressive Transformer on TinyStories. This module keeps every block
of that model, deletes one line (the causal mask), and trains it as a **masked discrete
diffusion language model**, the family behind LLaDA, MDLM, Dream and Mercury. You end
with a trained model whose stories you can read, a likelihood number you can compare
honestly with the autoregressive base model, and a clear view of what diffusion buys
and what it costs. Budget: about 300 lines of code, an afternoon for the sections, and
1.5 GPU-hours on one H200 for the size-matched training run, 4.3 for the released 8-layer model.

---

## What you build and why

Autoregressive decoding has a structural limit: one token per forward pass, left to
right, no revision. Diffusion language models generate all positions in parallel over a
fixed number of refinement steps, can fill in the middle of a text, and trade steps for
quality at inference time. In 2025 they went from curiosity to contender: LLaDA-8B
reports results competitive with LLaMA-3-8B on a number of benchmarks (by its own
evaluation; it trails on others), Google demoed Gemini Diffusion and Inception Labs
offers Mercury commercially, and Dream-7B is initialised from an AR model. Whether they
win is open. What they *are* is no longer mysterious, and it fits on top of the code you
already have.

| Diffusion-LM idea | What it changes in how you think |
|---|---|
| Masking is the noise | "Diffusion" for text means BERT-style masking at a random rate, not Gaussian noise |
| The ELBO is a weighted masked-LM loss | The 1/t weight is the whole difference between BERT and a generative model |
| No time embedding needed | A theorem, not a trick: for the absorbing process the optimal denoiser does not depend on `t` (RADD) |
| Steps are a dial | Quality vs compute is a sampling-time choice, not a training-time one |
| Any-order generation | Infilling and bidirectional context for free; no KV cache, so inference is costly |
| Likelihood is a bound | You cannot compare perplexities naively; you compare an upper bound to an exact value |

Every claim is backed by a test, and the trained model is evaluated against the AR base
model of the same size on the same data (and a deeper released model is reported alongside).

## Files

```
nano_everything/dlm/skeleton.py    ← you implement this (docstrings are the spec)
nano_everything/dlm/reference.py   ← full solution; peek only after a section passes
nano_everything/dlm/train.py       ← training script
nano_everything/dlm/play.py        ← play with the trained model ("Try it")
nano_everything/dlm/generate.py    ← full sample / comparison report → modules/03_dlm/samples.md
modules/03_dlm/test_dlm.py               ← the grader, one group per section
modules/03_dlm/make_skeleton.py    ← regenerates the skeleton from the reference
modules/03_dlm/samples.md             ← results of the reference run
```

Data and checkpoints live under `$NANO_DATA/dlm/` (`NANO_DATA` defaults to `./data`; see
`nano_everything/core/paths.py`): `$NANO_DATA/dlm/tinystories_{train,valid}_ids.npy` (tokenized
text written by `python -m nano_everything.core.prepare_tinystories`, shared with Modules 2 and 9), `$NANO_DATA/dlm/runs/<run>/` (your training runs),
`$NANO_DATA/dlm/ckpt/final.pt` (the released model). The AR base model is
`$NANO_DATA/base/ckpt/tinystories.pt`. The scripts resolve all of these themselves; you only
pass paths to override them.

## How to work

```bash
DLM_IMPL=skeleton  python -m pytest modules/03_dlm/test_dlm.py -q -k forward_mask   # your code, one section
DLM_IMPL=reference python -m pytest modules/03_dlm/test_dlm.py -q                   # sanity: 31 pass, 1 GPU test skipped
```

Read a section, read the docstrings of the functions it names in `dlm/skeleton.py`,
implement, run the `-k` filter, repeat. The tests use a toy denoiser (vocab 50, context
16, d_model 32, 2 layers) and run on CPU in about 15 seconds. The last test needs a GPU
and the trained checkpoint.

**How the model reuses your code.** The denoiser is built from `modules.py` classes
directly: `Embedding`, `RotaryPositionalEmbedding`, `TransformerBlock`, `RMSNorm`,
`Linear`, plus `AdamW`, `lr_cosine_schedule`, `gradient_clipping`, `get_batch` and
`save_checkpoint` for training. The only new module is a `BidirectionalAttention`
subclass whose `forward` drops the causal mask.

---

## §1 The forward process: masking at a random rate

**Background.** Continuous diffusion adds Gaussian noise to pixels. Tokens have no
metric, so D3PM (Austin et al. 2021) defined discrete corruption processes, and the one
that won is **absorbing-state** diffusion: each token is independently replaced by a
special `[MASK]` token with probability `t`, and once masked it stays masked. At `t = 0`
the sequence is clean; at `t = 1` it is all masks. MDLM (Sahoo et al. 2024) and LLaDA
(Nie et al. 2025) both use exactly this, with `t` continuous in `(0, 1]`.

**Spec.** `sample_t(B, low_discrepancy, eps, generator)` returns one mask ratio per
sequence in `[eps, 1]`. With `low_discrepancy=True` it draws a single uniform `u` and
returns `(u + b/B) mod 1`, a stratified sample whose sorted values are spaced exactly
`1/B` apart. `forward_mask(x0, t, mask_id, keep)` masks each token with probability
`t[b]`, never touching positions where `keep` is true, and returns `(x_t, masked)`.

> **Problem (forward_process): 2 points**
>
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -q -k "sample_t or forward_mask"
> ```

**Notice.** `test_low_discrepancy_t_reduces_batch_loss_variance` is the practical
point. The loss in §3 carries a `1/t` weight, which is heavy-tailed near `t = 0`. If
every sequence in a batch happens to draw a small `t`, the batch loss explodes. The
stratified sampler guarantees the batch covers the whole range every step. MDLM reports
this as a meaningful variance reduction; here you can measure it in a unit test.

---

## §2 The denoiser: your Transformer, minus one mask

**Background.** The model has to predict the original token at every masked position
given the whole corrupted sequence. That is BERT's architecture: bidirectional
attention, logits over the vocabulary at every position. There is no time input, and
the reason is a theorem rather than an empirical shortcut: for the absorbing process the
optimal denoiser is `p(x0_i | unmasked tokens of x_t)`, the conditional distribution of
clean data given the visible tokens, which does not depend on `t` at all (RADD, Ou et
al. 2024, "Your absorbing discrete diffusion secretly models the conditional
distributions of clean data"). The noise level only decides *how many* tokens are
visible, and the network can see that for itself. LLaDA builds on this and omits the
time embedding (its Appendix B.1); MDLM keeps an optional adaLN time conditioning. The
output head covers only the real vocabulary: predicting `[MASK]` is never correct, so
MDLM simply removes that logit ("zero masking probabilities").

**Spec.** `BidirectionalAttention.forward`: the same q/k/v projections, head split, RoPE,
and output projection as `MultiHeadSelfAttention`, but scaled dot-product attention with
`mask=None`. `MaskedDiffusionLM`: an embedding table of `vocab_size + 1` rows
(`mask_id = vocab_size`), `num_layers` `TransformerBlock`s with their `attn` replaced,
`ln_final`, and an `lm_head` with `vocab_size` outputs. `forward(x_t)` returns logits at
every position.

> **Problem (denoiser): 2 points**
>
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -q -k denoiser
> ```
> `test_denoiser_is_bidirectional_and_ar_is_not` changes only the last token and checks
> that position 0's logits move, while the AR base model's do not.

**Notice.** The weights of a causal LM load into this denoiser unchanged (the test
checks the names match; the parameter count differs by exactly the `d_model`-sized mask
row, so the size-matched row of the §6 table is at equal size). What actually transfers is worth being
precise about. Embeddings, FFNs and the output head were trained on the same tokens and
carry over intact. Attention does not: every query in the AR model only ever saw keys to
its left, so its q/k projections encode "look back" patterns, and RoPE only ever produced
negative relative offsets. Drop the mask and each query suddenly attends over twice as
many keys with weights that were never calibrated for them; the first diffusion steps on
AR weights are spent re-learning attention, not language. There is also an alignment
mismatch: the AR head at position `i` predicts token `i+1`, the denoiser at position `i`
must predict token `i`. Dream-7B (initialised from Qwen2.5-7B) reports that keeping the
AR convention, a "shift" that reads the prediction for position `i` from the hidden state
at `i−1`, matters for making the initialisation pay off, and LLaDA's adaptation
experiments show AR-initialised diffusion models converge faster than from scratch but
end at a similar bound. `dlm/train.py --init-from-ar $NANO_DATA/base/ckpt/tinystories.pt`
lets you measure the first effect on this model: watch how many steps the AR-initialised
run needs to beat the from-scratch run's loss at the same step.

---

## §3 The loss: a weighted masked-LM objective that is a likelihood bound

**Background.** BERT's loss is cross-entropy on masked tokens at a fixed 15% rate. It
is not a generative model because there is no density it bounds. The masked-diffusion
ELBO (Sahoo et al. 2024, Shi et al. 2024, Ou et al. 2024) turns out to be almost the
same expression:

```
−log p(x0) ≤ E_{t ~ U(0,1)} E_{x_t ~ q(·|x0,t)} [ (1/t) Σ_{i : x_t^i = [MASK]} −log p_θ(x0^i | x_t) ]
```

Dividing by the sequence length `T` gives nats per token, and `exp` of that is a
perplexity **upper bound**. The `1/t` weight is what makes it a bound: at small `t` few
tokens are masked, each one carries a lot of information about the sequence, and its
error is weighted up accordingly. Drop the weight and you have BERT again.

**Spec.** `diffusion_loss(logits, x0, masked, t)`: log-softmax, gather the target
log-probabilities, zero out unmasked positions, sum per sequence, multiply by `1/t_b`,
divide by `T`, mean over the batch.

> **Problem (elbo_loss): 4 points**
>
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -q -k "loss"
> ```
> Four tests. A hand computation. Invariance to logits at unmasked positions. For `T = 1`
> the bound is tight, so the Monte-Carlo average over `t` must converge to the exact
> `−log p(x0)`. For `T = 2` the test integrates the ELBO exactly with Beta integrals
> (`∫ t^{k−1}(1−t)^{T−k} dt`) and checks that the single-sample estimator is unbiased.

**Notice.** Work the `T = 2` integral on paper once. It makes concrete that the ELBO
is a sum over mask patterns weighted by how often the forward process produces them,
and that the `1/t` factor exactly cancels the `t` in the probability that a given token
is masked. That cancellation is why the bound does not depend on the noise schedule for
absorbing-state diffusion (MDLM Section 3.3), which is why nobody tunes schedules here.

A consequence for evaluation: a reported "perplexity" for a diffusion LM is an upper
bound estimated with Monte Carlo over `t` and masks. Comparing it to an AR model's
exact perplexity is comparing an inequality to an equality. The gap is real and
unknown. LLaDA-8B reports bounds; the field has not yet agreed on a tighter estimator.

---

## §4 Sampling: parallel decoding with remasking

**Background.** Generation runs the process backwards: start from all `[MASK]`, call
the denoiser, commit some predictions, and repeat for a fixed number of steps. The
choice of *which* predictions to commit is the entire algorithm. Random choice works.
LLaDA's **low-confidence remasking** commits the positions whose predicted token has
the highest probability and re-masks the rest, so uncertain positions get to see more
context before they are decided. **Semi-autoregressive** sampling splits the output into
blocks and finishes each block before starting the next, which keeps the left-to-right
structure the data has while still decoding several tokens per step.

**Spec.** `predict_x0(logits, temperature, top_p)` returns a token and its confidence
at every position (argmax when `temperature <= 0`, nucleus sampling otherwise).
`unmask_schedule(n, steps)` splits `n` reveals across `steps` with the remainder on the
earliest steps. `denoise(model, x, steps, remasking, block_length, temperature, top_p,
cfg_scale, trajectory)` fills every `mask_id` in `x`: for each block, for each step,
predict, score the still-masked positions in the block by confidence or at random,
reveal the top `k`. A block is a chunk of the *masked* positions in left-to-right order,
so prompt tokens never count toward one: with a 3-token prompt and `block_length 4`, the
first block is positions 3 to 6 (`test_semi_autoregressive_blocks_start_after_prompt`).
**`steps` is per block here.** LLaDA's `generate.py` takes a *total* `steps` and divides
it evenly across the blocks (it asserts divisibility), so LLaDA's `gen_length=256,
block_length=32, steps=256` is 8 steps per block, which in this module is
`--block-length 32 --steps 8`. Keep the unit in mind when you port intuitions about
"256 steps" between the two. `generate(model, prompt, gen_length, steps)` appends masks to the
prompt and denoises. `infill` is `denoise` on a sequence with holes (of a length you
choose; §5 chooses it for you).

> **Problem (sampling): 4 points**
>
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -q -k "schedule or predict_x0 or generate or denoise or semi_auto or confidence or remasking or one_step"
> ```
> `test_one_step_equals_argmax_of_single_forward` is the degenerate case: one step is
> plain BERT-style parallel decoding. `test_semi_autoregressive_blocks_fill_left_to_right`
> inspects the trajectory to confirm block order.

**Notice.** Open `modules/03_dlm/samples.md` and read the 8-step, 32-step and 128-step
samples side by side. With few steps the model commits many tokens at once from
near-independent marginals, and you get locally plausible words in globally
inconsistent sentences. More steps means more tokens decided with knowledge of their
neighbours. This is the quality-compute dial AR models do not have, and it is also why
diffusion LMs are not yet cheaper: 128 steps for 128 tokens is one full bidirectional
forward per token, with no KV cache to amortise it (see §6).

---

## §5 Conditioning, infilling and scoring

**Background.** Conditioning is trivial: prompt tokens are placed in the sequence and
never masked, during training (`keep`) and sampling alike. That gives you three
capabilities in one mechanism. Prompted generation. **Infilling**: masks anywhere, text
on both sides, no special fill-in-the-middle training. **Scoring**: the ELBO conditional
on a prompt estimates `−log p(continuation | prompt)`, which is how LLaDA evaluates
multiple-choice benchmarks. Classifier-free guidance (Ho & Salimans 2022) also carries
over: mask the prompt to get an unconditional prediction and extrapolate.

**Spec.** `estimate_nll_bound(model, x0, num_mc, prompt_len, scheme)`: the per-token
bound on `−log p(x0[prompt_len:] | x0[:prompt_len])`, two estimators of the same
quantity. `scheme="bernoulli"` is the §3 training estimator: draw `t`, mask every scored
position independently with probability `t`, accumulate `Σ_masked CE / t`.
`scheme="fixed_count"` is what LLaDA's evaluator does (`get_log_likelihood.py`): with
`n` scored positions draw `l` uniformly from `{1, …, n}`, mask *exactly* `l` of them, and
weight by `n / l`. Integrating the Bernoulli count over `t` gives every `l` weight `1/n`
and every size-`l` subset equal weight, so the expectation is identical, but the masked
count no longer fluctuates for a given `l`, which is why LLaDA uses it for benchmark
scoring. Both average over `num_mc` rounds and divide by `n`; the §6 table reports
`fixed_count`. `cfg_scale` in `denoise`: run the model on `x` and on `x` with `cfg_keep`
positions masked, use `(1 + w)·cond − w·uncond`.

> **Problem (conditioning): 3 points**
>
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -q -k "infill_only or nll_bound_conditional or cfg"
> ```
> `test_cfg_exact_oracle_one_step_greedy` pins the sign and scale of guidance: with one
> step and greedy decoding the output must be the argmax of `(1 + w)·cond − w·uncond`.

**Spec (optional): choosing the hole length.** `window_nll_bound(model, x0, start, end)`:
the same bound for a short window conditional on everything outside it, computed
*exactly* by enumerating the `2^L − 1` mask subsets (size-`k` subsets carry weight
`1/k · 1/C(L,k)`; for `L = 1` this is the conditional NLL itself).
`infill_auto(model, pieces, steps, hole_lengths, n_candidates, reject)`: for each hole,
left to right, and each candidate length, produce the greedy fill plus `n_candidates`
sampled fills in one batch (same seed), score every fill with `window_nll_bound` in total
nats, skip degenerate fills (first/last token repeats its neighbour, or `reject` says so),
keep the lowest across lengths and candidates, and return the filled sequence with the
chosen spans and scores. This is what `dlm/play.py --text` runs; the docstring is a
30-line convention rather than a derivation, which is why it is optional.

> **Problem (infill_auto): 0 points, optional**
>
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -q -k "window or infill_auto"
> ```

**Notice.** `test_nll_bound_conditional_shape_and_prompt_never_masked` needs 3,000
Bernoulli rounds to confirm that a one-token continuation's bound equals its exact
conditional NLL: the estimator is unbiased but each sample is either zero or `nll/t`.
`test_nll_bound_conditional_llada_fixed_count_scheme` gets the same number exactly in
*one* round, because with one scored token `l` is always 1. That is the whole case for
LLaDA's estimator, and the variance it removes is a real cost either way: scoring a
benchmark with a diffusion LM takes tens of forward passes per example (LLaDA uses 128)
where an AR model needs one. When a paper reports diffusion-LM benchmark numbers, look
for the estimator and how many MC samples they used.

---

## §6 Comparison with the autoregressive base model

> **Problem (comparison): 3 points**
>
> Train the model (next section) or use the released checkpoint, run
> `python -m nano_everything.dlm.generate --out modules/03_dlm/samples.md`, and write half a page
> answering: Which model has the better likelihood number, and what exactly does that
> comparison mean given §3? At which step count do the diffusion samples become
> coherent? What is the tokens/second of each model at generation time and why? Then run
> the GPU test:
> ```bash
> DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -q -k trained_model
> ```

**Notice.** Three points the comparison makes.

1. *Tokens seen.* The size-matched diffusion run saw 60k × 128 × 256 ≈ 2.0B tokens and
   the released 8-layer run 3.3B, the AR base checkpoint 20k × 64 × 256 ≈ 0.33B. The diffusion loss only supervises the masked
   positions (half the tokens on average), and every step sees a *different* corruption
   of the data, so masked-diffusion models are known to need several times more
   compute to reach the same likelihood (Nie et al. 2024 estimate a constant factor of
   around 16× for the same loss). Keep this in mind before concluding anything about
   "which is better" from a single run.
2. *No KV cache.* Every denoising step is a full bidirectional forward over the whole
   sequence, and because every position's representation depends on tokens revealed
   since the last step, nothing from the previous step can be reused exactly. The
   engine from Module 1 (`modules/01_engine/README.md`) does not apply. Fast-dLLM (Wu et al.
   2025) recovers a cache *approximately* by freezing the K/V of already-decoded blocks
   in semi-autoregressive sampling, accepting a small quality loss for a large speedup;
   dKV-Cache does something similar with delayed refresh. Whether exact caching is
   possible for diffusion LMs is an open problem, and it is the main reason their
   deployment story is unsettled.
3. *Where diffusion wins outright.* Infilling and any-order conditioning
   (`modules/03_dlm/samples.md`, infilling section) need no special training. Controllable
   generation through guidance plugs in at sampling time. For tasks with global
   constraints (sudoku, code with matching brackets, planning), parallel refinement is a
   genuinely different inductive bias, and that is where the current research
   excitement is.

---

## Training

Two runs are reported. The **size-matched run** is the base-model size (d_model 512,
4 layers, 16 heads, d_ff 1344, context 256, 10k BPE vocab, 22.7M parameters), batch 128,
60,000 steps, about 1.5 GPU-hours on one H200 (86 ms/step alone on the card). The
**released model** (`$NANO_DATA/dlm/ckpt/final.pt`, what `dlm/play.py` and the GPU test
load) is the same recipe with 8 layers (35.2M parameters), 100,000 steps and peak LR
6e-4 (1e-3 was fine at 4 layers; the deeper model got the smaller peak), about 4.3
GPU-hours at 152 ms/step. Both use bf16 autocast, AdamW with the cosine schedule (warmup
1,000, weight decay 0.1, final LR a tenth of the peak), low-discrepancy `t`. Keep the token
arrays on a local disk: memory-mapping them from a network filesystem made the first
attempt stall at near-zero GPU utilisation.

```bash
# once: download TinyStories (2.2 GB) and tokenize it into $NANO_DATA/dlm/ (shared with Modules 2 and 9);
# about 5 minutes with 32 cores. Add --max-docs 50000 for a smoke-test subset.
python -m nano_everything.core.prepare_tinystories

# size-matched run, ~1.5 GPU-hours on one H200; pick a GPU with CUDA_VISIBLE_DEVICES
python -m nano_everything.dlm.train --run main --max-steps 60000 --batch-size 128

# released model, ~4.3 GPU-hours
python -m nano_everything.dlm.train --run large --num-layers 8 --max-steps 100000 --batch-size 128 \
    --max-lr 6e-4 --min-lr 6e-5 --publish

# samples + likelihood comparison against $NANO_DATA/base/ckpt/tinystories.pt
python -m nano_everything.dlm.generate --out modules/03_dlm/samples.md
```

`--publish` copies the final weights to `$NANO_DATA/dlm/ckpt/final.pt`, where `dlm/play.py`
and the GPU test look. `--resume $NANO_DATA/dlm/runs/main/checkpoints/step_20000.pt`
continues an interrupted run. The training loss (an NLL bound, nats/token) falls below 3
within the first 1,000 steps for both runs; the 4-layer run crosses 2 around step 20k and
flattens near 1.8 by 60k, the 8-layer run crosses 2 by step 10k, is at 1.72 by 40k and
flat near 1.69 from 60k on while the validation bound keeps improving as the learning rate
decays (1.70 at 42k, 1.53 at 100k). The validation bound is logged every 2,000 steps to
`$NANO_DATA/dlm/runs/<run>/logs/metrics.jsonl`.

**Results** (full report for the released model, with all samples, in `modules/03_dlm/samples.md`):

| model | params | nats/token | perplexity |
|---|---|---|---|
| masked diffusion, **released**, 8 layers, 100k steps × batch 128 (NLL **upper bound**, LLaDA fixed-count estimator, 32 MC masks × 20 val batches) | 35.2M | 1.620 | ≤ 5.05 |
| masked diffusion, size-matched, 4 layers, 60k steps × batch 128 (same estimator) | 22.7M | 1.777 | ≤ 5.91 |
| autoregressive baseline, 4 layers, 20k steps × batch 64 (exact NLL) | 22.7M | 1.256 | 3.51 |

Train-time estimates (Bernoulli, 8 MC masks × 8 batches) were 1.528 at step 100k for the
released model and 1.681 at step 60k for the size-matched one; the Bernoulli estimator on
the 32-mask batches gave 1.769 for the size-matched model, so the two estimators agree to
a hundredth of a nat at that budget. The MC bound is noisy at low mask counts: quote the
32-mask fixed-count numbers. The gap to the AR model is real, not a logging artifact: the
bound is loose by a few tenths of a nat and the masked objective is also a harder one (§6
discusses why). Doubling the depth and taking 1.7× the steps closed less than a third of
the gap, at 10× the AR run's tokens. Final training losses: 1.80 (4 layers), 1.69
(8 layers).

| generation, released model (batch 5 × 128 tokens, one H200) | tokens/s |
|---|---|
| diffusion, 8 steps | 3352 |
| diffusion, 32 steps | 1534 |
| diffusion, 128 steps | 385 |
| autoregressive baseline (4 layers), naive decode, single sequence | 142 |

The 4-layer diffusion model ran at 4155 / 2863 / 722 tokens/s on the same settings: every
denoising step is a full forward, so depth costs the sampler linearly.

Quality by step count (temperature 0.8, top-p 0.95, low-confidence remasking): 8 steps
is word salad with repetition loops (`Mr. Mr. Mr. Bear`); 32 steps is mostly grammatical
with duplicated words and dangling clauses ("It was to rain", "He, his mom, and his dog");
128 steps reads like TinyStories, with the occasional repeated clause ("the bowl was
empty, and it was empty"). The 1-step greedy sample collapses to `named....` followed by
periods, which is the marginal-independence failure of §4. The deeper model did not change
this picture, only the likelihood: the step dial, not the parameter count, decides whether
a sample is coherent.

The 128-step samples are coherent but more repetitive than the AR baseline's, and
noticeably templated ("Tim wanted to touch the X. Tim asked his mom, 'Can I touch the X?'
His mom said, 'Yes, but be careful.'" appears three times in five samples): low-confidence
remasking commits to high-probability tokens first, and in TinyStories those are stock
phrases. Random remasking trades that for more grammar slips. Continuation scoring behaves
as it should: after "Lily was very hungry, so she", the bound ranks "asked her mom for a
snack." (1.43 nats/token) above "ate a big sandwich." (1.88) above "flew to the moon on a
cat." (4.26), and the released model separates them more than the 4-layer one did
(1.64 / 2.59 / 3.88).

---

## Try it

`dlm/play.py` loads `$NANO_DATA/dlm/ckpt/final.pt` by default (`--ckpt` for another
file, `--impl skeleton` to drive your own implementation; it runs on CPU if no GPU is
visible). Knobs: `--steps` (denoising steps), `--remasking low_confidence|random`,
`--temperature`, `--top-p`, `--block-length` (semi-autoregressive), `--cfg-scale`
(guidance against the prompt-masked prediction), `--hole-len` (`auto` or a number),
`--n` samples, `--seed`; `--help` documents each.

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

Real, unedited output of the five commands from the released checkpoint (`--seed 0`;
square brackets mark the filled holes; the last line of each is the script's timing
line), with an honest reading of each:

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
dialogue that opens and closes its quotes, in 64 steps for 128 tokens. The slips are
doubled words ("bug bug", "did not touch touch"), a stray `Mr.` and a doubled `?"?"`: a
token committed early under low-confidence remasking that later steps cannot revise,
because this schedule never re-masks a committed token. 128 steps (see
`modules/03_dlm/samples.md`) gives cleaner text at twice the cost.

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

*The same prompt as a 32-step trajectory (low-confidence remasking, temperature 0.5,
seed 0, 64 positions): every step predicts all masked tokens, keeps the most confident
ones and re-masks the rest. Watch the confident function words and names land first and
the middle of sentences last.*

**Reading.** The prompt is respected exactly (it is never masked) and both
continuations are complete little stories: a bird helps a scared dragon, a dragon leads
a lost girl home. Both open with "lived to the woods" (a TinyStories-ism the 4-layer
model also produced), and the second introduces "Lily" without naming the girl first.
Compare the AR baseline in `modules/03_dlm/samples.md`, which is cleaner at 22.7M parameters;
this is the quality cost of the diffusion bound being a third of a nat looser even after
doubling the depth.

```
$ python -m nano_everything.dlm.play --text "Tom found a ___ in the garden and he was so happy that he ___ all day."
Tom found a [ cream] (len 1, 3.46 nats) in the garden and he was so happy that he [ ate it] (len 2, 1.97 nats) all day. 

Tom found a [ cream] (len 1, 3.46 nats) in the garden and he was so happy that he [ ate it] (len 2, 1.97 nats) all day. 

Tom found a [ cream] (len 1, 3.46 nats) in the garden and he was so happy that he [ ate it] (len 2, 1.97 nats) all day. 

[dlm_play] 2 hole(s) × 3 sample(s) in 8.1s (1.35 s per hole)
```

![fill in the middle: length search then fill](samples/infill.gif)

*The length search on another sentence ("Once upon a time, there was a little ___ who
lived in a big ___ with her mom."): each hole is tried at one to six `[MASK]`s, each fill
is scored by the exact conditional NLL bound, and the lowest wins before the next hole is
searched.*

**Reading.** Both holes now respect both sides grammatically: "Tom found a cream in the
garden" and "so happy that he ate it all day" parse, where the 4-layer model produced
"he He played with the toy". The search tried one to six tokens, greedy plus four sampled
fills each, and the exact bound on `−log p(fill | both sides)` picked a one-token noun and
a two-token verb phrase. "cream" is a poor noun (3.46 nats; the model has no strong
candidate for what one finds in a garden) and "ate it all day" is only half sensible, so
read this as grammar fixed, semantics still weak. The three samples are identical because
the greedy fill won every time; `--seed` or `--temperature 1.0` changes the sampled
candidates, not the greedy one. The search costs six denoising runs of batch five per
hole instead of one (eight seconds here for two holes × three samples on an H200, 35M
parameters).

**More than one sample.** One continuation or one fill can be a lucky draw, so
`modules/03_dlm/make_showcase.py` runs 12 prompts × 3 seeds through `generate` (64 tokens, 32
steps) and 18 sentences × 3 seeds through `infill_auto`, and keeps only outputs that pass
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

![](samples/showcase_gallery.gif)

**Notice.** A masked diffusion LM cannot decide how long a span is. The number of
`[MASK]` tokens is fixed before denoising, so a hole that is too long gets padded with
punctuation and a fresh clause, and one that is too short truncates. Nothing in the
training objective ever asked the model to predict length; an AR model handles it for
free by emitting tokens until it stops. In practice infilling tools do what
`infill_auto` does: fill at several lengths and keep the most likely by the model's own
likelihood, at the cost of one denoising run per candidate length, six here. (The scoring
primitive, conditional likelihood of a fixed candidate, is the one LLaDA uses to rank
multiple-choice answers; LLaDA itself does not search span lengths.) Compare per-fill
*totals*, not per-token averages: per token, a long fill that opens a new and highly
predictable sentence always wins. The alternative is a training-recipe choice, not a
property of masked diffusion: LLaDA's SFT stage pads every response with `<|eos|>` tokens
to a fixed length, so the model learns to emit EOS and effectively picks its own response
length (pretraining still uses fixed-length sequences, with 1% of documents cut to a random
length). Block diffusion (BD3-LM) gets variable length a different way, by generating
autoregressively block by block. This module has no SFT stage, so the search above is what
you get.

**Notice.** The likelihood criterion has blind spots that a bigger model does not fix,
because they are properties of the criterion. A fill that is pure punctuation costs almost
nothing: given "The ___ was very ___ so she ran", the 4-layer model's exact bound put ","
in the second hole at 0.03 nats, since a comma is probable almost anywhere. A fill that
repeats its neighbour is cheap for the same reason ("The [The girl]", 0.88 nats).
`infill_auto` therefore skips candidates whose first or last token repeats the adjacent
token, and `dlm/play.py` adds a text-level `reject` (pure punctuation, or the same word as
the neighbour regardless of the leading-space token variant); if every candidate is
rejected, the best unfiltered one is used. The released model on the same sentence:

```
$ python -m nano_everything.dlm.play --text "The ___ was very ___ so she ran to the ___ and cried." --n 2
The [ room] (len 1, 0.55 nats) was very [. She was scared,] (len 5, 3.72 nats) so she ran to the [ room] (len 1, 0.04 nats) and cried. 

The [ wall] (len 1, 0.38 nats) was very [ny,] (len 2, 3.55 nats) so she ran to the [ wall] (len 1, 0.38 nats) and cried. 

[dlm_play] 3 hole(s) × 2 sample(s) in 10.1s (1.69 s per hole)
```

Honest reading: worse than the 4-layer model here. The noun that fits "ran to the ___"
("room", "wall") is copied into the first hole at almost no cost (0.04 nats for the
second "room"), and the middle hole, which needs an adjective, gets a sentence break or a
fragment ("ny,"). Nothing penalises two holes taking the same word, and "was very ___ so"
is a slot the model never ranks an adjective highest for. A rule-based filter removes the
degenerate outputs it was written for; it cannot add understanding, and a stronger
denoiser moved the likelihood (§6) without moving this.

```
$ python -m nano_everything.dlm.play --prompt "The little robot" --block-length 32 --n 2
The little robot was very happy. He played with the ball all day long. The sun was shining, and the sky was blue. The little robot had a great day. He knew he could always find the big red ball. 

The little robot had an idea. It made a big house for the robot. The robot was happy. The robot and the robot were friends. They played together every day. The robot was not sad anymore. The robot was not sad anymore. 

[dlm_play] 256 tokens in 3.66s (70 tok/s)
```

**Reading.** Each 32-token block is denoised with the previous blocks fixed, so the
left-to-right dependency structure of the data is respected at block granularity while
32 tokens are still filled in parallel. Both samples are short, complete stories that
end at `<|endoftext|>`, and both show the characteristic repetition of greedy-ish
remasking ("The robot was not sad anymore. The robot was not sad anymore.", "The robot
and the robot were friends"). The cost is sequential blocks: 4 blocks × 64 steps is 256
forward passes for 256 tokens, three times the wall time of command 1. LLaDA generates
this way by default.

```
$ python -m nano_everything.dlm.play --steps 8 --remasking random --temperature 1.0 --n 1
Once upon a time, there was a little lizard who lived deep in his the castle. One day, they were playing and their friends Lily was not happy. "I am just like a frog!" said the little lizard. His mom said, "Lily told Tim about you like to cook and eat and!"
 all the friends came to by a plan to try the bug from chocolate. They told Tim, "Please not " us! We don't want to sleep here tomorrow The spicy bug is too yummy to eat!" Tim tall one tried the inOk at his and started to chew it. spicy bug flew away very sad. 

[dlm_play] 128 tokens in 0.43s (299 tok/s)
```

**Reading.** Incoherent, as intended: eight steps means sixteen tokens are
committed per step from nearly independent marginals, random remasking does not even
pick the confident ones first, and temperature 1.0 samples the tails. Individual
phrases are English ("His mom said", "flew away very sad"), but the sentence structure is
gone and names drift (Lily, Tim, the lizard). This is the §4 argument made visible: the
quality of parallel decoding is bought with steps and with the order in which tokens are
committed.

---

## Appendix A: how this maps to the real system

The real system is LLaDA (Nie et al. 2025); MDLM (Sahoo et al. 2024) and Dream-7B (Ye et
al. 2025) are named where they differ. Only width, depth, data and steps shrink; the
rows marked SIMPLIFIED or OMITTED are the only places the mechanism differs.

| Component | This module | Real system (where it lives) | Verdict |
|---|---|---|---|
| Data, tokenizer | TinyStories, 10k BPE, 256-token windows cut from EOT-separated documents; released model 8 layers / 35.2M params | LLaDA: 2.3T tokens, LLaMA-style tokenizer, 4096-token sequences (paper §2.2) | SIMPLIFIED (scale only) |
| Forward process | absorbing: each token → `[MASK]` independently w.p. `t` (`forward_mask`) | LLaDA Eq. 1 / MDLM §3, identical | SAME |
| `t` sampling | low-discrepancy across the batch (`sample_t`) | MDLM's low-discrepancy sampler; LLaDA draws `t` i.i.d. uniform (Eq. 3) | SAME as MDLM (LLaDA: i.i.d.) |
| Architecture | bidirectional Transformer, RoPE, RMSNorm, SwiGLU, one extra `[MASK]` embedding row, `V` output logits | LLaDA: LLaMA-style Transformer without the causal mask (Table 1 of the paper); MDLM: DiT backbone | SAME |
| Time input | none | LLaDA: none, justified by RADD's time-independence result (Appendix B.1); MDLM: optional adaLN conditioning | SAME (LLaDA) |
| Objective | `Σ_masked CE / t`, divided by `T`, batch mean (`diffusion_loss`) | LLaDA Eq. 3; MDLM ELBO in its continuous-time form | SAME |
| Variable-length training | none: fixed 256-token windows | LLaDA pretraining cuts 1% of documents to a random length; SFT pads responses with EOS to a fixed length so the model learns to stop | OMITTED (pretraining only; see the §5 Notice) |
| Initialisation | from scratch, or `--init-from-ar` with the AR weights loaded unchanged | LLaDA: scratch; Dream-7B: Qwen2.5-7B weights plus a one-position *shift* so the AR head's next-token alignment is reused | SIMPLIFIED (no shift; Appendix C) |
| Sampler | iterative unmasking, low-confidence or random remasking, semi-AR blocks, `steps` **per block**, temperature + top-p sampling, confidence = probability of the sampled token under the sampled distribution (`denoise`, `predict_x0`) | LLaDA `generate.py` (Algorithm 4): same remasking rules; `steps` is the **total** split across blocks; temperature via Gumbel noise on the logits (equivalent to sampling), confidence from the untempered softmax, no top-p | SIMPLIFIED (steps unit, confidence definition) |
| Classifier-free guidance | `(1 + w)·cond − w·uncond`, uncond = prompt replaced by `[MASK]` | LLaDA `generate.py` / `get_log_likelihood.py`, same formula (`cfg_scale`) | SAME |
| Likelihood | `estimate_nll_bound(scheme="fixed_count")`: mask exactly `l ~ U{1..n}` tokens, weight `n/l` (reported); `"bernoulli"` for training logs | LLaDA `get_log_likelihood.py`: exactly the fixed-count estimator, 128 MC samples | SAME |
| Exact window bound | `window_nll_bound`: enumerate all mask subsets of a ≤10-token window | not in any real system | n/a (pedagogical) |
| Infilling | fixed-length `[MASK]` spans with context on both sides (`infill`); length search by likelihood (`infill_auto`) | LLaDA: the same fixed-length masking in its demos; no length search | SAME (search is ours) |
| Recipe | AdamW, cosine (peak 1e-3 at 4 layers, 6e-4 at 8), warmup 1k, 60k–100k × 128 × 256 ≈ 2–3.3B tokens, bf16, one GPU | LLaDA: warmup-stable-decay schedule, 2.3T tokens, 0.13M H800-hours (paper §2.2) | SIMPLIFIED (scale, schedule) |
| SFT / alignment | none | LLaDA: SFT on 4.5M pairs with EOS padding | OMITTED (this module is pretraining only) |
| Inference caching | none: every step is a full forward | LLaDA: none either; Fast-dLLM / dKV-Cache add approximate block caches | OMITTED (open problem, §6) |
| Evaluation | NLL bound vs the AR model's exact NLL on the same data; samples at 8/32/128 steps; `tokens/s` | LLaDA: conditional-likelihood and generative benchmarks via lm-eval-harness | SIMPLIFIED |

## Appendix B: papers and code this maps onto

| Section | Paper | Code |
|---|---|---|
| §1–§3 | Austin et al. 2021 (D3PM); Sahoo et al. 2024 (MDLM); Shi et al. 2024 (MD4); Ou et al. 2024 (RADD) | `kuleshov-group/mdlm` |
| §2, §4, §5 | Nie et al. 2025 (LLaDA), Appendix B for the no-time-embedding argument, Algorithm 4 for low-confidence remasking | `ML-GSAI/LLaDA` (`generate.py`, `get_log_likelihood.py`) |
| §2 adaptation | Ye et al. 2025 (Dream-7B, AR initialisation) | `HKUNLP/Dream` |
| §6 scaling | Nie et al. 2024 ("Scaling up masked diffusion models on text") | |
| §6 caching | Wu et al. 2025 (Fast-dLLM); Ma et al. 2025 (dKV-Cache) | `NVlabs/Fast-dLLM` |
| products | Gemini Diffusion (2025), Inception Labs Mercury (2025) | |

## Appendix C: extensions worth doing

- **AR initialisation.** `--init-from-ar $NANO_DATA/base/ckpt/tinystories.pt` with the same
  number of steps: does the bound drop faster than from scratch? Dream says yes, and
  adds a *shift*: the logit at position `i` predicts token `i+1`, so the AR head is reused
  as is. Adding a `--shift-targets` flag and comparing the bound after equal steps with
  and without it reproduces Dream's key design choice in about a GPU-hour.
- **Block caching.** Implement Fast-dLLM's approximate KV cache in `denoise` for
  semi-autoregressive sampling and measure the quality loss against the exact sampler.
- **Tighter likelihood.** Antithetic `t` pairs or importance-weighted masks to cut the
  estimator variance; report the same bound with fewer forward passes.
- **Remasking strategies.** Entropy-based and margin-based confidence, or ReMDM-style
  re-masking of already-committed tokens, compared at equal step counts.
- **Guidance.** Train with the prompt randomly dropped (so the unconditional branch is
  trained) and sweep `--cfg-scale`.

## Appendix D: scoring

| Section | pts |
|---|---|
| §1 forward_process | 2 |
| §2 denoiser | 2 |
| §3 elbo_loss | 4 |
| §4 sampling | 4 |
| §5 conditioning | 3 |
| §5 infill_auto (optional) | 0 |
| §6 comparison | 3 |
| **Total** | **18** |

Full marks: `DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -q` is green on a
machine with a GPU and the trained checkpoint, plus the half-page write-up for §6.
