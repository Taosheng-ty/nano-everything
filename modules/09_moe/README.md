# Module 9: Mixture of Experts

*Part of [nano-everything](../../README.md), module 9. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

The dense SwiGLU FFN in every block of your `TransformerLM` becomes a sparse layer: many
experts, a learned router, and the machinery that makes that trainable and fast. You end
with a TinyStories MoE trained on one GPU (about two GPU-hours for the full set of runs),
compared honestly against the dense base model.

---

## 0. Why a researcher should build this

Most frontier open models since Mixtral are MoEs: DeepSeek-V3, Qwen3-235B-A22B,
Llama 4, Kimi K2, gpt-oss. The "A22B" in those names is the whole idea: 235B parameters
stored, 22B used per token. Understanding the layer is a few hundred lines. Understanding
*why it is hard* is what this tutorial is for, and each difficulty leaks into research:

| MoE idea | Where it shows up in your experiments |
|---|---|
| Top-k routing | why "parameter count" stopped meaning anything; active vs total params |
| Dispatch | why MoE kernels are grouped GEMMs and why small batches hurt MoE inference |
| Load balancing | expert collapse; why aux-loss coefficients are a hyperparameter you must tune |
| Fine-grained + shared experts | the DeepSeekMoE design (DeepSeek-V2/V3, Qwen1.5-MoE); Mixtral, Qwen3-MoE and gpt-oss route without a shared expert |
| Aux-loss-free balancing | DeepSeek-V3's bias controller: balance (almost) without a gradient |
| Upcycling | how to turn a dense checkpoint you already have into an MoE |
| Expert parallelism | why MoE training/serving needs all-to-all and what it costs |

The base model has none of this. Its training loop, data pipeline and checkpoints
are all reused; only `layer.ffn` changes.

**Recommended path.** §1 through §5, then §7. §6 (expert parallelism) is optional and
needs two GPUs.

---

## 1. Setup

```
nano_everything/moe/skeleton.py    ← you implement this (docstrings are the spec)
nano_everything/moe/reference.py   ← full solution; peek only after a section passes
nano_everything/moe/train.py       ← training CLI (dense or MoE), §7
nano_everything/moe/plots.py       ← builds modules/09_moe/results.md from the runs
nano_everything/moe/play.py        ← generate from a trained MoE and print its routing (Try it)
modules/09_moe/test_moe.py               ← the grader, one group per section
modules/09_moe/README.md            ← this handout
modules/09_moe/results.md             ← numbers and figures from the reference runs
```

Select the implementation with an environment variable:

```bash
MOE_IMPL=skeleton  python -m pytest modules/09_moe/test_moe.py -k "gating or router_shapes"   # your code
MOE_IMPL=reference python -m pytest modules/09_moe/test_moe.py                         # sanity check the grader
```

The model always comes from `nano_everything.core.modules` (the base model). Tests run
on CPU in about 15 seconds; the §6 test needs two GPUs and skips otherwise.

**Workflow.** Read the section, read the docstrings of the functions it names in
`moe/skeleton.py`, implement, run the `-k` filter, repeat. Each section ends with a
*Notice*: the researcher's takeaway.

**Parameter accounting used throughout.** The dense FFN has `3 · d_model · d_ff` =
3 · 512 · 1344 ≈ 2.06M parameters per layer. An MoE with `E` experts of width
`d_ff_expert` and top-`k` routing has `E · 3 · d_model · d_ff_expert` *total* and
`k · 3 · d_model · d_ff_expert` *active* FFN parameters per token. Two matchings matter:

- **active-matched**: `k · d_ff_expert = d_ff` (8 experts of 672, top-2): same FLOPs per
  token as dense, 4× the FFN parameters;
- **total-matched**: `E · d_ff_expert = d_ff` (8 experts of 168, top-2): same memory as
  dense, a quarter of the FFN FLOPs per token.

---

## §1 Experts and the router

**Background.** Shazeer et al. (2017) made the FFN conditional: a router scores every
expert for every token, the top-k experts run, their outputs are combined with the
router's probabilities as weights. Switch (Fedus 2021) showed k=1 works; Mixtral uses
k=2 of 8 and takes a softmax over the two selected logits, which is the same thing as
renormalising their softmax-over-all probabilities to sum to 1; Switch keeps the raw
probability so the gate still carries the router's confidence. DeepSeek-V3 replaces the
softmax with an independent sigmoid per expert (§4); this module keeps the softmax
throughout. The experts themselves are plain FFNs, here the repo's SwiGLU.

**Spec.** `topk_gating(logits, k, renormalize, selection_bias)` returns
`(weights (T,k), indices (T,k), probs (T,E))`; `probs` is always the softmax over all
experts (the balancing loss needs it), selection uses `logits + selection_bias` when a
bias is given (§4), weights are the selected probabilities, renormalised or not.
`Router` is a bias-free linear map with std 0.02 init and a `selection_bias` buffer.
`MoELayer._forward_naive` loops over experts: find the tokens that selected expert `e`,
run it on them, accumulate `weight · expert(x)` with `index_add_`. `MoELayer.forward`
routes, dispatches, adds shared experts, records `stats`, computes the §3 losses.

> **Problem (router): 2 points**
>
> Implement `topk_gating`, `Router.forward`, `MoELayer._forward_naive`, and
> `MoELayer.forward` (dispatch `"naive"` only for now; call the §3 loss functions, which
> may return zeros until §3).
>
> ```bash
> MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k "gating or router_shapes or naive_forward"
> ```

**Notice.** Count the router's gradient sources. The top-k selection is an `argmax`:
no gradient flows through *which* experts were chosen. The router learns from exactly two
places: (i) the gate weight multiplying each selected expert's output, so
`∂loss/∂logit_e` is non-zero only for the k experts that ran, and only tells the router
"weight this one up or down", never "you should have picked a different one"; and (ii)
whatever balancing loss you add in §3. This is why the gate must be *multiplied in*
(a router that output hard 0/1 gates would receive no gradient at all), and it is why
routing collapses without balancing: an expert that is never selected gets no gradient
through (i), so nothing in the LM loss can ever bring it back. Keep this picture in mind
in §3 and §4; everything there is engineering around source (ii).

---

## §2 Sorted dispatch

**Background.** The naive loop launches `E` differently-shaped matmuls per layer and
gathers with boolean masks. Production MoE kernels (MegaBlocks, vLLM's `fused_moe`,
DeepEP) do one thing instead: permute tokens so each expert's inputs are contiguous,
run a *grouped GEMM* (one kernel, `E` problems of different sizes), permute back. The
PyTorch version of that is a stable sort of the `T·k` assignments by expert id.

**Spec.** `MoELayer._forward_sorted`: flatten assignments to `(T·k,)` expert ids, token
ids and gate weights; `torch.sort(stable=True)` by expert id; `bincount` gives each
expert's slice; gather inputs once; run each expert on its contiguous slice; multiply by
the gate weight and `index_add_` back to the owning token. Must equal the naive loop to
float precision, including gradients, for any `k` and with shared experts.

> **Problem (dispatch): 3 points**
>
> ```bash
> MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k "sorted_dispatch or batched_input"
> ```

**Notice.** Why stable sort? Capacity-based dropping (§3) keeps the *earliest* tokens
per expert, and the expert-parallel layer (§6) relies on tokens arriving grouped by
source rank in a known order. A stable sort gives you both for free; an unstable one
makes dropping non-deterministic across runs, which is a real reproducibility bug in
several public implementations.

Then notice what this does to inference. In Module 1 (`modules/01_engine/README.md`), decode is memory-bound
and batching amortises weight reads. With MoE, a batch of 64 tokens and 8 top-2 experts
sends about 16 tokens to each expert: every expert's weights are read for a tiny matmul.
MoE inference wants *large* batches per expert, which is why expert parallelism and
large-batch serving go together, and why small-batch MoE decode is slow per active
parameter.

---

## §3 Load balancing

**Background.** Left alone, routers collapse: a few experts get good early, attract more
tokens, get better, and the rest atrophy. Switch adds an auxiliary loss
`E · Σ_e f_e · P_e` where `f_e` is the hard fraction of assignments to expert `e` and
`P_e` the mean router probability. It is minimised at 1 when both are uniform and its
gradient (through `P_e` only) pushes probability off busy experts. ST-MoE adds a
*z-loss* `mean (logsumexp logits)²` to keep logits small for numerical stability.
GShard/Switch also impose an *expert capacity*: at most `ceil(cf · T·k / E)` assignments
per expert per batch, the rest dropped (the token keeps only its residual path). This
gives fixed-shape tensors for TPUs and bounds the worst case; MegaBlocks' "dropless"
MoE removed the need on GPUs.

**Spec.** `switch_load_balancing_loss(probs, indices, E)`, `router_z_loss(logits)`,
and capacity in both dispatch paths: `expert_capacity(T)` is `None` when dropless;
otherwise each expert keeps its first `cap` assignments in token order, `stats.dropped_tokens`
counts the rest, and dropped tokens contribute zero output. In the naive path "first in
token order" is what `nonzero` gives you for free. In the sorted path it is also what a
*stable* sort gives you, but you still need each assignment's rank within its expert's
slice: `rank = position - (cumsum(counts) - counts)[expert]`, then keep `rank < cap`.
The earliest tokens in the sequence survive; the later ones are dropped (Switch/GShard
semantics, and what `test_capacity_keeps_earliest_tokens_top2` checks at k=2).

> **Problem (balancing): 3 points**
>
> ```bash
> MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k "aux_loss or z_loss or capacity or dropless"
> ```
> Depends on §2: the capacity tests run both dispatch paths and compare them, so they fail
> with `NotImplementedError` until `_forward_sorted` exists. Do §2 first.

**Notice.** `test_aux_loss_gradient_pushes_probability_off_busy_experts` is the whole
mechanism in four lines: the loss is bilinear in a hard term you cannot differentiate
and a soft term you can, and the hard term acts as a *weight* on the soft term's
gradient. That structure, a non-differentiable statistic steering a differentiable
proxy, is also how REINFORCE-style estimators work, and it has the same failure mode:
the coefficient. Too small and experts collapse (§7 shows this on real training);
too large and the router stops caring about the LM loss. DeepSeek-V3 (§4) all but removes
the coefficient.

---

## §4 DeepSeekMoE: fine-grained, shared, aux-loss-free

**Background.** DeepSeekMoE (Dai et al. 2024) made two changes that DeepSeek-V2/V3 and
Qwen1.5-MoE build on. *Fine-grained experts*: at the same parameter budget, more and
smaller experts with higher k give combinatorially more ways to compose knowledge (8 of
672 → 16 of 336 at k=4); this one spread widely (Qwen3-MoE: 128 experts, top-8; gpt-oss:
128, top-4). *Shared experts*: one or two experts that every token always uses, so common
knowledge does not have to be duplicated into every routed expert; this one stayed a
DeepSeek-style choice. Mixtral has none, Qwen3-MoE dropped the shared expert Qwen2-MoE
had, and gpt-oss has none. DeepSeek-V3 then replaced the Switch loss with
*auxiliary-loss-free balancing* (Wang et al. 2024): a per-expert bias added to the
routing scores *for selection only*, nudged after every step: overloaded experts get
`bias -= γ`, underloaded `bias += γ` (γ = 0.001 for most of V3's pretraining, 0 for the
last 500B tokens). Almost no gradient and almost no coefficient: V3 keeps a
*sequence-wise* balance loss with coefficient 1e-4 as a safety net against extreme
imbalance inside one sequence, but the batch-level balancing is done by the controller,
so the LM loss is barely fought. V3's gate is not a softmax either: it scores every
expert with an independent *sigmoid* affinity, selects the top-8 of 256 by affinity +
bias, and normalises the selected affinities to sum to 1; on top of that, *node-limited
routing* lets a token's experts span at most 4 nodes (§6).

**What this module does instead (SIMPLIFIED).** `topk_gating` keeps Mixtral's softmax:
`probs` and the gate weights come from the softmax over all experts, selection uses
`logits + selection_bias`, and the selected weights are renormalised. V3's bias
controller is grafted onto that gate; there is no sigmoid option, the aux-free run in §7
sets `--aux_loss_coef 0` rather than keeping V3's 1e-4 sequence-wise loss, and nothing
limits how many ranks a token's experts span. Read it as "V3's bias mechanism on
Mixtral gating", not as V3's router; Appendix A lists each difference and Appendix B
sketches the sigmoid-gate extension.

**Spec.** `MoELayer` with `num_shared > 0` adds ungated shared SwiGLUs to every token.
`update_selection_bias(tokens_per_expert)` applies the sign update with
`bias_update_rate` during training only; the bias itself is used for selection in both
train and eval (it is part of the router and is saved in the checkpoint). `MoELayer`
passes the bias to `topk_gating` only when `bias_update_rate > 0`; with the rate at 0 the
buffer stays zero and is ignored. `topk_gating` already takes the bias for selection;
probabilities and weights stay bias-free.

> **Problem (deepseek): 3 points**
>
> ```bash
> MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k "shared_experts or fine_grained or bias_controller or selection_bias"
> ```
> Depends on §2: these tests build `MoELayer` with the default `dispatch="sorted"`, so
> they need `_forward_sorted`. `test_bias_controller_equalizes_skewed_router` starts from
> a router that sends over 90% of tokens to expert 0 and requires the bias alone to bring
> the busiest expert under 1.6× the mean without touching the router weights; it then
> switches to `eval()` and checks that the bias is still *used* for selection (load stays
> balanced) while no longer *updated*, and that zeroing the bias brings the skew back.

**Notice.** The bias controller is an integral controller on load, running outside the
gradient. It balances *selection* while leaving *what the router believes* untouched,
so the router can keep expressing confident preferences that the gate weights honour.
Watch the two failure modes in your own runs: with the Switch loss, utilisation is flat
but the aux term never reaches zero and the LM loss pays for it; with the bias, load is
flat and the LM loss is no worse (V3 reports a gain at scale; in §7 the two runs are
within 0.002 nats, inside single-seed noise), but the bias has to be saved with the
checkpoint and tuned for the batch size (γ is per-step, and the load statistic is per
batch).

---

## §5 The MoE language model and sparse upcycling

**Background.** The model is your `TransformerLM` with `layer.ffn` replaced in some or
all layers; `aux_loss()` sums the layers' balancing terms for the training loop. Sparse
Upcycling (Komatsuzaki et al. 2023) is how to get an MoE without training from scratch:
copy a dense checkpoint, make every expert a copy of its FFN, add a fresh router, keep
training. At step 0 the MoE computes *exactly* the dense function (all experts agree),
so you start from the dense loss and the experts diverge from there. The Sparse
Upcycling paper did this for T5 and ViT; Qwen1.5-MoE-A2.7B was upcycled from Qwen-1.8B
by partitioning the dense FFN among fine-grained experts and adding noise (Qwen's
"split" variant); Mixtral 8x7B is often speculated, never confirmed by Mistral, to have
been upcycled from Mistral 7B; Switch and DeepSeek-V2/V3 were trained as MoEs from
scratch. Our `"split"` mode partitions the dense hidden units among fine-grained experts
without the noise.

**Spec.** `MoETransformerLM(..., MoEConfig)`, `aux_loss()`, `expert_utilization()`,
`num_active_params()`; `upcycle_from_dense(dense_state_dict, moe_model, mode)` with
`"copy"` and `"split"`.

> **Problem (upcycling): 3 points**
>
> ```bash
> MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k "moe_lm or moe_layers_subset or upcycling or routing_table"
> ```
> `test_copy_upcycling_reproduces_dense_function` is exact: the upcycled MoE's logits must
> equal the dense model's to float tolerance.

**Notice.** Upcycling exposes a symmetry problem: identical experts receive identical
gradients except through the router, so they only diverge as fast as the router learns
to separate them. That is why upcycled models need a long continued-training budget
to beat the dense model they came from, and why the result in §7 compares against
*continuing to train the dense model* for the same steps, which is the only fair
baseline.

---

## §6 (optional) Expert parallelism

**Background.** With 256 experts nobody holds them all on one GPU. Expert parallelism
places `E / world_size` experts per rank and moves *tokens* to experts with an
all-to-all: exchange counts, send rows, bring outputs back. Megatron, DeepSpeed-MoE and
DeepSeek's DeepEP all run this pattern; DeepSeek-V3 spends a large share of its
engineering on overlapping these all-to-alls with compute.

**Spec.** `ExpertParallelMoELayer(full_layer, group, rank, world_size)`: replicated
router, local experts, `all_to_all_single` for the per-rank counts, then the rows, then
the per-(rank, local expert) counts the receiver needs to regroup rows by expert; local
expert matmuls on contiguous slices; all-to-all back; gate-weighted `index_add_`. Four
all-to-alls in total (the docstring walks through them). Must equal the single-process
`MoELayer` exactly.

> **Problem (expert_parallel): 3 points, optional**
>
> ```bash
> MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k expert_parallel   # needs two visible GPUs
> ```

**Notice.** Four all-to-alls per MoE layer per step in the reference (two tiny count
exchanges, two carrying activations; fused kernels merge the metadata into one exchange,
which is why papers say "two"), and the sizes of the two big ones depend on the routing
decisions of that batch, so they cannot be pre-planned. Compare with tensor
parallelism in Module 1 (`modules/01_engine/README.md`): two fixed-size all-reduces. EP is cheaper in bytes
when balanced and far worse when unbalanced, which is the systems reason load balancing
matters even when the loss does not care.

The aux loss bounds the per-expert load, not the per-token fan-out: with `E / world_size`
experts per rank, a token's k experts can sit on k different ranks, and nothing in §3
or §4 stops that. DeepSeek constrains it in the router itself: V2's *device-limited
routing* first picks the top M = 3 devices by affinity and selects experts only inside
them; V3's *node-limited routing* does the same over at most M = 4 nodes. Our router has
no such constraint (OMITTED; Appendix A), which is fine at two ranks and the first thing
to add past one node.

---

## §7 Experiments

All runs use the base-model recipe: TinyStories, 10k BPE, context 256, batch 64,
AdamW wd 0.01, one H200. The six from-scratch runs take 5,000 steps with cosine LR
1e-3 → 1e-4 (500 warmup); the two continued runs take 2,000 steps at 3e-4 → 3e-5
(100 warmup) from the 20,000-step base checkpoint (`data/base/ckpt/tinystories.pt`).
The dense baseline is retrained for 5,000 steps so comparisons are at equal steps. The
tokenized TinyStories ids come from `data/dlm/` (`python -m nano_everything.core.prepare_tinystories` writes them).

```bash
# the eight reference runs, back to back (about two hours total on one H200)
bash modules/09_moe/experiments.sh        # → data/moe/runs/<run_name>/{metrics.jsonl,final.pt}
python -m nano_everything.moe.plots       # → modules/09_moe/results.md
```

Each line of `modules/09_moe/experiments.sh` is one `moe/train.py` invocation, so you can
run any subset by hand; `--out_dir` and `--train_path` / `--val_path` override the data
root if you keep data elsewhere. The reference table below was produced from a 20k-step
dense run of the same recipe at batch 64 (`--max_lr 1e-3`); the released base checkpoint
was trained at batch 256, so your upcycling rows will differ slightly in absolute loss.

> **Problem (experiments): 4 points**
>
> Run the eight runs in `modules/09_moe/experiments.sh`: the dense baseline, the
> active-matched MoE, the total-matched MoE, the DeepSeekMoE configuration (fine-grained
> + shared), the no-aux-loss MoE (`--aux_loss_coef 0`) and the aux-free MoE
> (`--aux_loss_coef 0 --bias_update_rate 0.001`, V3's γ, without V3's 1e-4 sequence-wise
> loss) for 5k steps each, and upcycling vs continued dense training for 2k steps. Produce `modules/09_moe/results.md` with the table,
> curves, utilisation plots and the specialization probe. Write one paragraph each on:
> (a) active-matched vs dense, (b) total-matched vs dense, (c) what happened without the
> aux loss, (d) whether upcycling beat continued dense training, with the honest caveats
> on parameter count, FLOPs per token and single-seed noise.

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

- (a) *Active-matched MoE beats dense* by 0.047 nats at equal steps and equal FLOPs per
  token: the 4× FFN parameters are doing work. The price is throughput: on an idle GPU
  the microbenchmark gives 169k training tok/s for the MoE (sorted dispatch; the naive
  loop is 165k) against 213k for dense, so the MoE's 5k steps cost about as much
  wall-clock as 6.3k dense steps. We did not run the dense model for 6.3k steps, so this
  handout makes no equal-wall-clock claim; the training-time columns in
  `modules/09_moe/results.md` were measured on a shared GPU and are not usable for that either.
- (b) *Total-matched MoE loses* to dense by 0.062: same memory, a quarter of the FFN
  compute per token. MoE buys quality with parameters, not with sparsity per se.
- (c) *Without the aux loss, utilisation drifts*: layer 3's busiest expert takes 32% of
  tokens and the least-used 1.2% (vs 15% / 10.7% with the loss), yet validation loss is
  only 0.009 worse. At this scale collapse is partial and the LM loss barely notices; the
  cost shows up in wasted parameters and, at EP scale, in all-to-all imbalance. The
  aux-free bias controller balances as tightly as the loss (max share 13%) with no loss
  coefficient (γ = 0.001 is still a knob) and matches its validation loss to 0.0014 nats.
- (d) *Upcycling edges out continued dense training* by 0.0035 nats after 2k steps from
  the same 20k checkpoint. Honest reading: this is not a FLOP-matched comparison. The
  upcycled model has about 3.5× the parameters (80.5M vs 22.7M) and, because "copy"
  upcycling keeps `d_ff_expert = d_ff = 1344` with top-2 routing, it runs *two* full
  dense FFNs per token: 2× the dense FFN FLOPs (31.0M vs 22.7M active parameters). And
  0.0035 nats is inside what a single seed can explain (`modules/09_moe/results.md` puts the
  noise floor near 0.01). So the result is "no worse than dense at 2k steps, for a lot
  more parameters and compute", not a win. The experts have barely diverged in 2k steps
  (the symmetry problem from §5), and the paper's gains need far longer continued training.
- The DeepSeekMoE configuration (fine-grained + shared) sits between dense and the
  active-matched MoE here, consistent with having half the routed parameters of the
  8×672 model (38% fewer FFN parameters in total once the shared expert is counted); its
  advantages are about expert *combinations* at large E, which 8 experts cannot show.
- Specialization probe (layer 0, top-1): experts split cleanly on token *type* before
  anything semantic. Three experts take almost only space-prefixed words (92–95%), two
  take most punctuation (27% and 43% of their tokens), one small expert (5% share) holds
  a mixed bag. This is the standard finding (Mixtral paper §5): routing is lexical and
  syntactic, not topical.

**Notice.** Read the loss-vs-steps and loss-vs-time plots together. At equal steps the
active-matched MoE should win: it has four times the FFN parameters for the same FLOPs
per token. At equal wall-clock the gap shrinks on one GPU (about 20% fewer tokens per
second in the microbenchmark), because the sorted dispatch in Python launches 8 expert
matmuls per layer and a grouped GEMM would not. This is the whole MoE bargain in one
picture: parameters are cheap, tokens-per-
second depend on how well the dispatch is engineered, and papers quote the axis that
flatters them.

For the inference engine you built: an MoE's weights are 4× larger for the same active
compute, so KV-cache memory competes with expert weights, batches must be large enough
per expert to amortise weight reads, and above one GPU the expert all-to-all enters the
decode critical path. That is why MoE serving stacks (DeepSeek's inference system,
vLLM's EP mode, SGLang's DeepEP integration) look different from dense serving stacks,
and why "A22B" is not a 22B model at inference time.

---

## Try it

The best checkpoint from §7 (upcycled 8×1344 top-2, 2k steps from the 20k dense model)
is released as `data/moe/ckpt/upcycled.pt`, which is where `bash scripts/download_checkpoints.sh`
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
generated. Its continuation differs from the text pasted above: GPU multinomial sampling
is not bit-reproducible across devices and runs even with `--seed 0`, so only the prompt
tokens' routing (the first rows) is guaranteed to match the table.

Things to look at in the trace. The same token routes differently in context
(`' a'` goes to experts 1,3 at layer 0 almost every time, but its layer-2 and layer-3
experts change with position). Layer 3 is the least balanced on this one prompt (34% /
2%): the aux loss balances over a *batch*, not over any single sequence, and an
upcycled model's experts have only had 2k steps to drift apart. After you have trained
§7's active-matched run, feed the same prompt through it with
`--ckpt $NANO_DATA/moe/runs/moe_active_5k/final.pt` to see a from-scratch router's
choices, and try `--temperature 0` for the greedy continuation.

Six more prompts, chosen by an objective filter rather than by hand: each continuation
below passes a repeated-3-gram check and a TinyStories-vocabulary check (23 of 36 sampled
continuations did; `modules/09_moe/results/showcase.md` lists the criterion, every score, and the
worst rejected samples verbatim). Under each text the four strips are the top-2 experts
chosen per token at each MoE layer, amber for the prompt and green for the continuation,
and the bar is each expert's share of the tokens so far. Over the 40 generated tokens the
busiest expert takes 15-44% of a layer's assignments (uniform top-2 would be 25%), and in
24 of the 36 samples some expert at some layer gets no token at all: the aux loss balances
a batch, and a single short story has no reason to visit every expert. Regenerate with
`python modules/09_moe/make_showcase.py`.

![six filtered continuations with their expert routing](results/showcase_gallery.gif)

---

## Appendix A: how this maps to the real system

Named systems: Switch Transformer (Fedus et al. 2021), Mixtral 8x7B (Jiang et al. 2024),
DeepSeek-V2 and DeepSeek-V3 (2024), Qwen3-MoE (2025), Sparse Upcycling (Komatsuzaki et
al. 2023), MegaBlocks (Gale et al. 2022) and vLLM's `fused_moe`. Verdicts: SAME = the
mechanism matches up to scale; SIMPLIFIED = same mechanism, a real-system detail dropped
(what the real one is); OMITTED = the real system has a component with no counterpart
here (why).

| Component | This module (`moe/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Data / tokenizer / base model | TinyStories, the 10k BPE tokenizer and the 4-layer `TransformerLM` from `modules.py`; the MoE replaces `layer.ffn` | Web-scale pretraining (Switch: C4; V3: 14.8T tokens; Qwen3: 36T) with 32k-152k BPE vocabularies; the MoE replaces the FFN of a standard pre-norm Transformer in every system | SAME (scale) |
| Experts | `E` SwiGLU experts of width `d_ff_expert` (`MoELayer.experts`); 8 in §7 | Switch: ReLU FFNs, up to 2048 experts; Mixtral: 8 SwiGLU; V2: 160 routed; V3: 256 routed; Qwen3-MoE: 128 | SAME (scale) |
| Router / gating function | Bias-free linear `Router`, std 0.02 init, `probs = softmax(logits)` over all experts | Switch, Mixtral, V2, Qwen3-MoE: softmax. V3: an independent *sigmoid* affinity per expert (`Gate` in `inference/model.py`, `score_func="sigmoid"`). Switch inits the router with a truncated normal of scale s = 0.1 (σ = √(s/d)); `transformers` MoEs use 0.02 | SAME (Mixtral, Qwen3); SIMPLIFIED (V3: sigmoid affinities; §4) |
| Top-k and renormalisation | `topk_gating`: top-k on `logits + selection_bias`, weights = selected `probs`, `renormalize=True` by default (`--no_renormalize` for Switch-style raw gates) | Switch: k=1, raw probability. Mixtral: softmax over the two selected logits (= renormalised). V2: top-6 of 160; V3: top-8 of 256, selected sigmoid affinities normalised to 1; Qwen3-MoE: top-8 of 128, renormalised | SAME |
| Dispatch kernel | `_forward_sorted`: stable sort of the `T·k` assignments by expert, one gather, a Python loop of `E` matmuls over contiguous slices, one `index_add_` | MegaBlocks (`megablocks/layers/moe.py`): block-sparse grouped GEMM over the same permutation; vLLM `fused_moe.py`: one Triton kernel; DeepEP for the cross-GPU case | SIMPLIFIED (same permutation, no fused kernel; Appendix B) |
| Capacity / dropless | `capacity_factor=None` (dropless) by default; else `ceil(cf·T·k/E)` per expert, earliest tokens kept, overflow dropped to the residual path | Switch/GShard: capacity factor 1.0-1.25 with dropping; MegaBlocks, Mixtral, V3: dropless; V2: device-level token dropping during training | SAME (both modes) |
| Aux loss | `switch_load_balancing_loss`: `E · Σ_e f_e P_e`, `aux_loss_coef=0.01` | Switch: same, α = 0.01. V2: expert-level + device-level + communication balance losses. V3: sequence-wise balance loss, α = 1e-4. Qwen3-MoE: global-batch balance loss | SAME (Switch); SIMPLIFIED (the V2/V3/Qwen3 variants are not implemented) |
| z-loss | `router_z_loss`: `mean (logsumexp logits)²`, `z_loss_coef=0.0` by default | ST-MoE: same, coefficient 1e-3 | SAME (off by default) |
| Aux-loss-free bias | `update_selection_bias`: `bias -= γ · sign(load_e - mean)` after every training forward, per layer, bias used for selection only, γ = `--bias_update_rate` (0.001 in the §7 run, 0 otherwise) | V3 (§2.1.2, Wang et al. 2024): same sign rule on per-step load, γ = 0.001 then 0 for the last 500B tokens, bias used for selection only, *plus* the 1e-4 sequence-wise loss | SAME (mechanism); SIMPLIFIED (our aux-free run drops the sequence-wise loss) |
| Node-limited routing | none | V2: device-limited routing, top M = 3 devices; V3: node-limited routing, at most M = 4 nodes per token | OMITTED (needs many EP ranks to matter; §6 Notice, Appendix B) |
| Fine-grained + shared experts | `d_ff_expert`, `num_shared`, `d_ff_shared`: ungated shared SwiGLUs added to every token | DeepSeekMoE / V2 (2 shared) / V3 (1 shared) and Qwen1.5/Qwen2-MoE use shared experts; Mixtral, Qwen3-MoE and gpt-oss have none | SAME (DeepSeek-style; optional) |
| Upcycling | `upcycle_from_dense`: `"copy"` (every expert = dense FFN, exact at step 0) or `"split"` (partition hidden units) | Sparse Upcycling: copy, for T5 and ViT; Qwen1.5-MoE: split with noise; Switch, DeepSeek-V2/V3 trained from scratch; Mixtral unconfirmed | SAME |
| Expert parallelism | `ExpertParallelMoELayer`: replicated router, `E / world_size` local experts, four `all_to_all_single` calls (two for counts, two for activations) | Megatron `token_dispatcher.py` (all-to-all dispatcher), DeepSpeed-MoE; DeepEP fuses the metadata into the payload exchange (two all-to-alls); V3 overlaps them with compute (DualPipe) | SAME (mechanism); SIMPLIFIED (no fused metadata, no overlap) |
| Training recipe | AdamW wd 0.01, cosine 1e-3 → 1e-4, 5k steps at 64×256 tokens, fp32, aux loss added to the LM loss, bias updated per layer forward | Same optimiser family and loss sum; bf16/FP8 (V3) at trillions of tokens; Switch keeps the router in fp32 (ours computes `probs` in float32 too) | SIMPLIFIED (scale and precision) |
| Inference | `moe_play`: the base `decode` loop over the same `MoELayer`, selection bias included | vLLM / SGLang: `fused_moe` kernels and EP decode; DeepSeek's inference system with DeepEP | SIMPLIFIED (no fused kernel; routing identical) |
| Evaluation | Fixed-batch validation loss, per-expert utilisation, drop counts, the specialization probe and routing table (`moe/plots.py`, `routing_table`) | Switch: quality vs steps and vs wall-clock; Mixtral §5 routing analysis (lexical/syntactic routing); V3: expert specialization figures | SAME |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 router / gating | `transformers` `MixtralSparseMoeBlock` and `Qwen3MoeSparseMoeBlock`; DeepSeek-V3 `inference/model.py` (`Gate`: sigmoid scores, `bias`, group-limited top-k); vLLM `model_executor/layers/fused_moe/` |
| §2 dispatch | MegaBlocks `megablocks/layers/moe.py` (dropless, grouped GEMM); vLLM `fused_moe.py` Triton kernel |
| §3 balancing | Switch Transformer paper §2.2 and §4 (capacity factor, aux loss); ST-MoE z-loss; Megatron `moe_utils.py` |
| §4 DeepSeekMoE | DeepSeekMoE paper; DeepSeek-V3 report §2.1.2 (aux-loss-free balancing, sequence-wise loss, node-limited routing) and `Gate` in `inference/model.py` |
| §5 upcycling | Sparse Upcycling paper; Qwen1.5-MoE blog (split-with-noise initialisation); `transformers` Qwen2-MoE conversion scripts |
| §6 EP | DeepEP; Megatron `token_dispatcher.py`; DeepSpeed-MoE; DeepSeek-V3 report §3 (all-to-all overlap) |

## Appendix B: extensions

- **DeepSeek-V3 gating end to end** (about 1 GPU-hour, ~80 lines): add a `gate="sigmoid"`
  option to `topk_gating` (per-expert sigmoid affinities, selection on affinity + bias,
  normalise the *selected* affinities), keep γ = 0.001, add the sequence-wise balance
  loss at 1e-4, and a `max_nodes` constraint that restricts a token's experts to the top
  M expert groups (the EP ranks of §6). Rerun the §7 load-histogram comparison. This turns
  the SIMPLIFIED and OMITTED rows of Appendix A into SAME.
- **Grouped GEMM in Triton**: replace the per-expert loop in `_forward_sorted` with one
  kernel over the sorted rows (the `fused_moe` structure), reusing the paged-attention
  Triton experience from Module 1 (`modules/01_engine/README.md`).
- **Expert choice routing** (Zhou et al. 2022): experts pick tokens instead of tokens
  picking experts; perfect balance by construction, non-causal (so not for decoding).
- **MoE in the inference engine**: add an `MoELayer` path to `ModelRunner._forward_flat`
  and measure decode throughput vs batch size against the dense model.

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 router | 2 |
| §2 dispatch | 3 |
| §3 balancing | 3 |
| §4 deepseek | 3 |
| §5 upcycling | 3 |
| §6 expert_parallel (optional) | 3 |
| §7 experiments | 4 |
| **Total** | **21** |
