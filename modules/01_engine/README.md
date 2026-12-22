# Module 1: Build an LLM Serving Engine

*Part of [nano-everything](../../README.md), module 1. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You trained the base Transformer and wrote a `decode` loop that re-runs the full forward over
every token at every step. This handout turns that loop into a miniature vLLM / SGLang on top
of your own `modules.py`, one tested step at a time: a static KV cache, a paged pool with
block tables, a flattened model runner, a continuous-batching scheduler with chunked prefill,
preemption, prefix caching, speculative decoding with rollback, a radix tree, two fused Triton
attention kernels, CUDA graphs, an FP8 cache, tensor parallelism and rejection sampling. The
bar for every piece is the same one production engines are held to: the output must equal
the naive uncached loop bit for bit (FP8 excepted), and the grader enforces it. Plan on about
28 hours for the full module, half of that for the core path; everything in Part 1 runs on CPU.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 From torch.cat to a cursor](#1-from-torchcat-to-a-cursor) ·
[§2 Paged KV](#2-paged-kv-a-pool-of-blocks-and-a-block-manager) ·
[§3 The model runner](#3-the-model-runner-one-flat-forward-over-paged-kv) ·
[§4 The scheduler](#4-the-scheduler-continuous-batching-and-chunked-prefill) ·
[§5 Preemption](#5-preemption-what-happens-when-the-pool-is-full) ·
[§6 Prefix caching](#6-prefix-caching-across-requests) ·
[§7 Speculative decoding](#7-speculative-decoding-with-cache-rollback) ·
[§8 The radix tree](#8-optional-the-radix-tree-sglangs-prefix-index) ·
[§9 A fused decode kernel](#9-a-fused-paged-attention-kernel-for-decode) ·
[§10 CUDA graphs](#10-optional-cuda-graphs-for-the-decode-step) ·
[§11 FP8 KV](#11-optional-fp8-kv-cache) ·
[§12 Tensor parallelism](#12-optional-tensor-parallelism) ·
[§13 FlashAttention prefill](#13-flashattention-the-prefill-kernel) ·
[§14 Rejection sampling](#14-rejection-sampling-speculative-decoding-that-preserves-the-distribution) ·
[Try it](#try-it-serve-the-base-model) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions-and-what-is-left-out) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- size a KV cache from a model's shapes and turn a GPU's free memory into a number of pages,
  the arithmetic behind `gpu_memory_utilization` (§2 written part, at Llama-3-8B shapes);
- write a serving forward that is one code path for prefill and decode, over a flattened
  batch and paged memory, and prove it equals the padded training forward to 1e-5 (§3);
- implement continuous batching with a token budget and get chunked prefill and preemption
  as consequences, with output identical to the uncached loop (§4, §5);
- reason about prefix caching the way an RL-rollout engineer must: chained hashes, full-block
  granularity, refcounts versus LRU, and why decode output is cacheable (§6, §8);
- derive and implement the online-softmax recurrence once for one query (§9) and once for a
  tile of queries (§13), and show from a roofline why decode is bandwidth-bound (§9 written);
- prove that speculative sampling preserves the target distribution and compute what an
  acceptance rate buys (§7, §14).

**Budget.** Points are coding + written; hours assume you have done the base module.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 static cache | 2 | 0.5 | CPU |
| §2 paged KV | 3 + 2 | 2 | CPU |
| §3 model runner | 3 | 2 | CPU |
| §4 scheduler + sampler | 4 + 1 | 3 | CPU |
| §5 preemption | 2 | 1 | CPU |
| §6 prefix caching | 4 + 1 | 2 | CPU |
| §7 speculative decoding | 3 + 1 | 2 | CPU |
| §8 radix tree (optional) | 3 | 2 | CPU |
| §9 decode kernel | 4 + 2 | 3 | one GPU |
| §10 CUDA graphs (optional) | 3 | 2 | one GPU |
| §11 FP8 KV (optional) | 2 + 1 | 1 | one GPU |
| §12 tensor parallel (optional) | 2 + 1 | 1.5 | two GPUs |
| §13 prefill kernel | 4 | 4 | one GPU |
| §14 rejection sampling | 3 + 2 | 2 | CPU |
| **Total** | **42 + 11 = 53** | ~28 | |

---

## 0. Why a researcher should build this

Your `decode` in `modules.py` re-runs the full forward over every token at every step.
It is correct and it is roughly 100× too slow to be useful. Everything that closes
that gap is a small number of ideas, and every one of them leaks into research:

| Engine idea | Where it shows up in your experiments |
|---|---|
| KV cache, paged memory [1] | why rollout memory is dominated by KV, not weights; what `gpu_memory_utilization` actually buys |
| Prefix caching [1, 3] | the cost of multi-turn and tree-structured rollouts; why block size matters for hit rate |
| Continuous batching, chunked prefill [2, 10] | why throughput numbers look the way they do; why one long prompt stalls a batch |
| Preemption [1] | what happens when the rollout pool is oversubscribed, and why it is still exact |
| Speculative decoding [4, 5] | why a cache needs rollback; where acceptance rate comes from |
| Fused kernels, CUDA graphs [6, 8] | why decode is memory-bound and launch-bound, not FLOP-bound |
| FP8 KV [16] | where trainer-vs-inference logprob mismatch can come from |
| Tensor parallel [9, 22] | what gets all-reduced, and why TP is a per-layer latency tax |

![Figure 1](samples/fig_paged_kv.png)

*Figure 1. Paged KV at the test shapes (block size 8). Two requests share a 16-token prefix:
their block tables point at the same two physical blocks (refcount 2, chained hashes
$h_0, h_1$), their third blocks are private and partial, so never hashed. Idle blocks that
still carry a hash sit at the back of the free queue and are the last to be evicted; the
extra scratch block absorbs padding rows of CUDA-graph batches (§10). Token $p$ of a request
lives at slot $\text{table}[\lfloor p / 8 \rfloor] \cdot 8 + p \bmod 8$.*

The deliverable is **exactness**. Every feature must reproduce the naive uncached loop
bit-for-bit (FP8 excepted), and the test suite enforces that. The engines you use in
production are held to the same bar, which is why they are hard to write and worth
understanding.

**The recommended path.** Not every section is equally important. Do these fully, in
order: §1–§7 (the engine), §9 (why decode is memory-bound), §13 (the kernel every
engine actually runs), §14 (why speculative decoding is legitimate for sampled
rollouts). Sections marked *optional* (§8, §10, §11, §12) are each one idea you can
absorb from the text and a source file; the reference implementation and tests are
there if you want them. Appendix A maps every piece onto vLLM v1 and SGLang, names what
was simplified and what the real systems do instead; Appendix B lists what is left out
entirely.

**What you will not build.** A production sampler, structured output, multi-node,
disaggregated prefill/decode, pipeline or expert parallelism, or an HTTP server. Those
are engineering with no new idea in them, or need a model this repo does not have.

---

## 1. Setup

Files (everything lives in this repo):

```
nano_everything/engine/skeleton.py     ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/engine/reference.py    ← full solution; peek only after a section passes
nano_everything/engine/play.py         ← chat / compare CLI on the released base checkpoint (Try it)
modules/01_engine/test_engine.py       ← the grader, one test group per section
modules/01_engine/make_skeleton.py     ← regenerates the skeleton from the reference
modules/01_engine/make_figures.py      ← Figures 1–3 of this handout
modules/01_engine/make_showcase.py     ← the scored naive-loop-vs-engine gallery (samples/showcase.md)
modules/01_engine/README.md            ← this handout (handout.pdf is the same text typeset)
modules/01_engine/samples/             ← race.gif, the showcase GIFs, showcase.md, the figures
test_with_impl.py                      ← chooses which modules / engine files the tests see
```

The engine's tests go through `test_with_impl.py`, which aliases two modules before pytest
starts: the *model* (`reference` = `nano_everything/core/modules_reference.py`, `mine` = your
own `modules.py`) and the *engine* (`--engine skeleton` or `--engine reference`). Run the
grader one section at a time:

```bash
# your engine/skeleton.py against the known-good model (the form every Problem box uses)
python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k "static_cache"

# the same, with your own modules.py as the model
python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k "static_cache"

# sanity check that the tests themselves pass with the reference engine
python test_with_impl.py reference --engine reference modules/01_engine/test_engine.py
```

Tiny model used by every test: vocab 97, context 64, $d_\text{model} = 32$, 2 layers, 4 heads,
block size 8. Everything runs in under 30 seconds on CPU except Part 2 (CUDA). The tests
cap PyTorch at 8 threads (`conftest.py`; override with `NANO_THREADS=<n>`) because
on a many-core host the default one-thread-per-core makes these tiny matmuls 10-50×
slower; set `OMP_NUM_THREADS=8` when you run the engine on CPU outside pytest.

**How the engine talks to your model.** The engine never calls
`TransformerLM.forward`. It re-implements the forward over a *flattened* token tensor
using your sub-modules (`token_embeddings`, `layers[i].ln1 / attn.q_proj / ... / ffn`,
`ln_final`, `lm_head`). This is how real engines work too: vLLM and SGLang ship their
own model definitions whose attention calls into the engine's cache. It also means your
original `modules.py`, which has no `kv_cache` argument, is a perfectly good model.

**Workflow.** Read the section, open the functions it names in `engine/skeleton.py`. Each
stub has a docstring that is the spec (arguments with shapes, return value, pitfalls the
tests catch) and a `# TODO` block listing the steps the reference takes and the grader
command. Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the
researcher's takeaway. Written parts of a problem go in a notebook or text file of your own;
the answers are in Appendix D, so check yourself only after writing.

**Notation.** $N$ sequences in one engine step (the decode batch), $P$ block size in tokens,
$T$ tokens of a sequence (its context), $c$ its computed tokens (K/V already in the pool),
$n$ tokens scheduled for it this step, $\beta$ the step's token budget. Model shapes: $L$
layers, $H$ query heads, $H_{kv}$ key/value heads, $d_h$ head width, $N_p$ parameters, $s$
bytes per cached element (4 in fp32, 2 in bf16, 1 in fp8), $W = 2 N_p$ the bf16 weight
bytes. Hardware: $\mathcal{B}$ memory bandwidth in bytes/s, $\Phi$ peak FLOP/s. Speculation:
$k$ draft tokens, $\alpha$ the per-token acceptance rate, $p$ and $q$ the target and draft
distributions over the vocabulary. The online softmax keeps a running max $m$, a running sum
$\ell$ and an accumulator $a$.

**Shapes used in the written problems.** Two real systems recur; every number in Appendix D
comes from this table and the module's own code.

| | $L$ | $H$ | $H_{kv}$ | $d_h$ | $N_p$ | source |
|---|---|---|---|---|---|---|
| Llama-3-8B [11] | 32 | 32 | 8 | 128 | 8.03 B | model card |
| Llama-3-70B [11] | 80 | 64 | 8 | 128 | 70.6 B | model card |
| test model (`test_engine.py`) | 2 | 4 | 4 | 8 | 0.03 M | `_make_model` |

An H100 SXM moves $\mathcal{B} = 3.35$ TB/s and computes $\Phi = 989$ TFLOP/s in dense bf16,
with 80 GB of HBM; we use decimal GB ($10^9$ bytes) for memory and bandwidth and binary KiB /
MiB only where the engine prints them.

The one quantity the whole module keeps returning to is the cache a token costs:

```math
b_\text{tok} = 2\, L\, H_{kv}\, d_h\, s \quad\text{bytes per token},
\qquad (1)
```

the factor 2 for K and V. For Llama-3-8B in bf16 that is $2 \cdot 32 \cdot 8 \cdot 128 \cdot 2 =
131{,}072$ bytes, 128 KiB per token; `KVPool.bytes_per_token()` computes the same thing for
the test model (plus the scale bytes of §11).

*Part 1, §1–§8, is pure PyTorch on CPU and is exact. Part 2, §9–§14, keeps it exact and makes
it fast on a GPU, one bottleneck at a time; its tests skip without CUDA and §12 needs two GPUs.*

---

## §1 From torch.cat to a cursor

**Background.** The reference KV cache in `modules_reference.py` appends with
`torch.cat` on every step. That copies the entire cache per layer per token, allocates
a new tensor each time, and gives every step a different shape, which rules out CUDA
graphs later. Over a $T$-token generation the copies add up to

```math
\sum_{t=1}^{T} t\, b_\text{tok} = \frac{T (T + 1)}{2}\, b_\text{tok}
\quad\text{bytes moved, quadratic in } T,
\qquad (2)
```

against the $`T\, b_\text{tok}`$ the cache actually holds. Every engine instead allocates once
and writes into a slot.

**Spec.** `StaticLayerKVCache(batch, heads, max_len, d_head)` owns `k, v` of shape
`(B, H, max_len, d)` and an integer cursor `seq_len`. `update(k_new, v_new)` with
`k_new, v_new: (B, H, T_new, d)` writes in place at `[seq_len, seq_len + T_new)`, advances
the cursor, and returns *views* of the valid prefix `(B, H, seq_len, d)`. `rollback(n)`
moves the cursor back. `reset()` zeroes it. Overflow raises `ValueError`. `StaticKVCache`
holds one per layer and is a drop-in for the base model's `KVCache`.

> **Problem (static_cache): A pre-allocated cache with a cursor (2 points)**
>
> (a) Implement `StaticLayerKVCache.update / rollback / reset` and
> `StaticKVCache.reset / rollback` (2 points). **Deliverable:** code in
> `nano_everything/engine/skeleton.py` passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k static_cache
> ```
> `test_static_cache_cursor_rollback_and_overflow` is exact and checks that `update` returns a
> view (same `data_ptr` as the buffer), that `rollback(1)` then `update` overwrites the right
> position, and that a write past `max_len` raises. The drop-in test
> `test_static_cache_is_drop_in_for_model_forward` compares the cached forward with the full
> forward to 1e-5; it is skipped for a `modules.py` without a `kv_cache` argument and runs when
> the model is `reference`.

**Notice.** The point of the cursor is not the saved copy, it is the *fixed address*.
Every layer's K and V now live in one buffer whose storage never moves, so a decode step
reads and writes the same pointers every time. That is the precondition for CUDA-graph
capture (§10), which records kernel launches with their argument pointers baked in, and
it is why HF's `StaticCache` exists next to the default `DynamicCache`: `torch.compile`
and graphs cannot capture a cache that reallocates. `torch.cat` gives you a fresh
address and a new shape per step; a cursor gives you one allocation for the lifetime of
the request. `rollback` becoming one line is a bonus that §7 collects.

---

## §2 Paged KV: a pool of blocks and a block manager

**Background.** Pre-allocating `(B, H, max_len, d)` per sequence wastes most of it:
you do not know the final length, so you reserve for the worst case. vLLM's
PagedAttention [1] borrows virtual memory from operating systems. K/V live in a global
**pool** carved into fixed-size **blocks** of $P$ tokens. Each sequence has a
**block table**, a list of physical block ids for its logical blocks $0, 1, 2, \dots$ A
token at logical position $p$ lives in physical **slot**

```math
\text{slot}(p) = \text{table}\big[\lfloor p / P \rfloor\big] \cdot P + (p \bmod P),
\qquad
\text{blocks}(T) = \lceil T / P \rceil ,
\qquad (3)
```

so blocks are allocated on demand, waste is under one block per sequence (Figure 1), and
(§6) blocks can be shared. How many blocks a GPU has is not a free parameter in a real
engine: with $M$ bytes of device memory, a utilisation fraction $u$, $W$ bytes of weights
and a profiled peak activation footprint $A$,

```math
n_\text{pages} = \left\lfloor \frac{u\, M - W - A}{P\, b_\text{tok}} \right\rfloor ,
\qquad (4)
```

which is exactly what vLLM computes at start-up (`determine_available_memory`,
`get_kv_cache_config`) and SGLang from `mem_fraction_static`. This module takes
`num_blocks` as a parameter (`EngineConfig.num_blocks = 256`) and leaves eq. 4 to the
written part and Appendix B.

**Spec.**

*`KVPool(num_layers, num_blocks, block_size, heads, d_head)`* holds
`k, v: (L, num_blocks + 1, block_size, H, d)`. The extra block is `scratch_block`,
reserved for padding rows in §10. `write(layer, k, v, slots)` stores row `t` of
`k: (T, H, d)` at `slots[t]`. `gather(layer, block_table, context_len)` returns the
first `context_len` positions of a sequence as `(context_len, H, d)`.

*`BlockManager(num_blocks, block_size, enable_prefix_caching)`* owns `blocks` (metadata),
a `free_queue` (an `OrderedDict` of idle block ids, oldest first), and `cached` (hash →
block id, §6). For this section implement the non-caching path:

- `allocate(seq)`: give a fresh sequence enough blocks for `seq.num_tokens`, set
  `num_cached_tokens = num_computed_tokens = 0`, return 0.
- `can_allocate(seq)`: `blocks_needed(num_tokens) <= num_free`.
- `blocks_needed_for(seq, n)`, `can_append_slots`, `append_slots`: how many *extra*
  blocks the table needs to cover positions up to `num_computed + n - 1`.
- `free(seq)`: `ref_count -= 1` on every block in *reverse* table order; zero-ref blocks
  go to the back of `free_queue`. Clear the table.
- `_alloc_block()`: pop the front of `free_queue`, reset metadata, `ref_count = 1`.
  Raise `RuntimeError` when empty.
- `_free_block(blk)`: `ref_count -= 1`; at zero push the block to the *back* of
  `free_queue` (its hash and token ids stay: idle but still cached).
- `trim(seq)`: pop blocks past `blocks_needed(num_tokens)` tail first through
  `_free_block`; a no-op when the table already fits. §7 calls it after a rollback.

> **Problem (paged_kv): Paged KV memory and its block manager (3 + 2 points)**
>
> (a) Implement `KVPool.write` and `KVPool.gather` (1 point). **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k pool_write
> ```
> `test_pool_write_gather_roundtrip` is exact (`torch.equal`) through the permuted block table
> `[3, 0, 2]` and checks the scratch block is the last one.
>
> (b) Implement the `BlockManager` methods above (2 points). **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k "block_manager_allocate or block_manager_trim"
> ```
> `test_block_manager_allocate_and_free` pins the boundary cases of eq. 3 (position $3P - 1$
> needs no new block, $3P$ does); `test_block_manager_trim_releases_uncovered_blocks` checks
> that `trim` releases the tail first, like `free`.
>
> (c) *Written: KV pages at Llama-3-8B shapes* (2 points). Llama-3-8B has $L = 32$,
> $H_{kv} = 8$, $d_h = 128$ and $N_p = 8.03 \times 10^9$ parameters; serve it in bf16 (weights
> and cache, $s = 2$) on one 80 GB H100 with `gpu_memory_utilization` $u = 0.9$, block size
> $P = 16$, and ignore the activation peak $A$. Using eqs. 1, 3 and 4, give the cache bytes per
> token, the bytes per 16-token page, the number of pages that fit after the weights, the
> tokens of context that is, and how many full 128k-token ($2^{17}$) sequences it holds. Repeat
> the last three numbers for a hypothetical MHA version of the model ($H_{kv} = 32$).
> **Deliverable:** a table with one row per quantity for the GQA and the MHA case, rounded to
> two significant figures, plus one sentence on what `gpu_memory_utilization` buys.

**Notice.** Why reverse order in `free`? The free queue *is* the LRU list. Freeing the
tail block first makes it the oldest idle block, so when memory is tight the deepest
part of a dead sequence is evicted before its prefix, which is what a later request
sharing that prefix wants. And notice what eq. 4 says about "how big is my KV pool":
the block count is an *output* of memory profiling, a function of the model, the batch
limits and the GPU, which is why `gpu_memory_utilization` is the knob users touch and why
the question has no answer on its own. Appendix A lists pool sizing as OMITTED here;
Appendix B has it as an exercise.

---

## §3 The model runner: one flat forward over paged KV

**Background.** Padded `(B, T)` batches are how training works. Serving flattens
instead: every scheduled token of every sequence goes into one `(T_total,)` tensor, with
side tensors saying which sequence each token belongs to, its absolute position, and
which slot its K/V should land in. This is what lets a prefill chunk of one request and
a single decode token of another share a forward pass. The only piece of the Transformer
that notices is the attention mask. A chunk of $n$ queries for a sequence that already has
$c$ computed tokens sits at absolute positions $c, \dots, c + n - 1$ and sees keys
$0, \dots, c + n - 1$, so the mask is the rectangle

```math
\text{mask}_{ij} = [\, j \le c + i \,], \qquad 0 \le i < n,\; 0 \le j < c + n ,
\qquad (5)
```

the familiar square `tril` being the special case $c = 0$.

**Spec.** `ModelRunner.build_inputs(batch)` returns `tokens`, `positions`,
`slot_mapping`, all `(T_total,)`, for a `ScheduledBatch` (`seqs`, `num_scheduled`): the
scheduled tokens of `seqs[i]` are
`seq.token_ids[num_computed : num_computed + num_scheduled[i]]` at positions starting
from `num_computed_tokens`, with slots from eq. 3.

`_forward_flat(inp, batch, meta)` is the forward (`meta` is the fused-kernel metadata
of Part 2; `None` here): embed; per layer `ln1`, project, split
heads to `(T, H, d)`, RoPE on q and k with the absolute `positions` (your RoPE expects
`(..., seq, d)` with the sequence axis second to last, so transpose heads to the front
and back), **write k/v to the pool before attention**, attention, merge heads,
`output_proj`, residual, `ffn(ln2(x))`, residual; finally `ln_final`, `lm_head`. Return
`(T_total, V)`.

`_attn_naive(layer, q, batch)`: for each sequence, `gather` its K/V for
`context_len = num_computed + num_scheduled`, build the mask of eq. 5 as
`tril(diagonal=num_computed)` on an `(n, context_len)` grid, do scaled dot-product
attention. A Python loop over sequences is the intended implementation; speed is Part 2's job.

> **Problem (model_runner): The flattened forward (3 points)**
>
> (a) Implement `ModelRunner.build_inputs`, `ModelRunner._attn_naive` and
> `ModelRunner._forward_flat` (3 points). **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k runner
> ```
> `test_runner_prefill_logits_match_full_forward` checks the three flat tensors exactly and the
> logits against `model(ids)` to 1e-5; `test_runner_decode_step_matches_full_forward` runs one
> decode token through the pool; `test_runner_mixed_batch_matches_full_forward` puts a 1-token
> decode row and a mid-prompt chunk of another sequence in the same flat batch.

**Notice.** Writing new K/V into the pool *before* attention and then gathering
everything back, including the tokens just written, is what makes prefill and decode
the same code path. There is no "first step" special case anywhere in the engine.
Also notice what eq. 5 is: query $i$ of this chunk may see keys $0 \dots c + i$, so a
prefill continued from a cached prefix, a chunk in the middle of a prompt and a single decode
token are all the same rectangle with different $c$ and $n$.

---

## §4 The scheduler: continuous batching and chunked prefill

**Background.** Static batching runs a fixed set of requests to completion; the batch
shrinks as sequences finish and the GPU idles. **Continuous batching** (Orca [2])
re-forms the batch every step: finished sequences leave, waiting ones join. vLLM's v1
scheduler goes one step further and has no prefill/decode phases at all. Each step has
a **token budget** $\beta$; running sequences take what they need (1 token in decode, more
while their prompt is still being computed); leftover budget admits waiting requests. In
order over the running list and then the waiting queue, sequence $i$ gets

```math
n_i = \min\Big( T_i - c_i,\; \beta - \sum_{j < i} n_j \Big),
\qquad (6)
```

and a prompt longer than the remaining budget is simply computed across several steps: that is
**chunked prefill** (Sarathi-Serve [10]), and it is not a feature, it is a consequence of
the budget. Figure 2 replays the rule on four toy requests.

![Figure 2](samples/fig_continuous_batching.png)

*Figure 2. The scheduling rule of eq. 6 on four requests with a budget of 8 tokens per step
and 3 sequence slots (`make_figures.py` replays `Scheduler.schedule` without a model). Blue
cells are prefill chunks with their token counts, orange cells decode steps, grey cells
waiting: R2 arrives when the budget is spent, R3 when the slots are full. R1's 13-token
prompt takes three steps and never blocks R0's decode; the column sums never exceed 8.*

Why batching is worth the complexity is a two-term cost model. A decode step reads the
weights once and the cache of every sequence, and does $F_\text{tok}$ FLOPs per sequence
(eq. 12 gives $F_\text{tok}$), so

```math
t_\text{step}(N) \approx \max\!\left( \frac{W + N\, T\, b_\text{tok}}{\mathcal{B}},\;
\frac{N\, F_\text{tok}}{\Phi} \right) + t_0,
\qquad
\text{throughput} = \frac{N}{t_\text{step}(N)} ,
\qquad (7)
```

with $t_0$ the launch and Python overhead. Until the cache term or the compute term takes
over, $t_\text{step}$ is nearly flat in $N$ and throughput grows almost linearly with the
batch: every empty slot in the batch is a free token not generated.

**Spec.** `Scheduler.schedule()` builds a `ScheduledBatch`:

1. Running sequences first, in order. $n = \min(\text{num\textunderscore tokens} - \text{num\textunderscore computed}, \text{budget})$.
   Ensure the block table covers the new positions with `append_slots` (preemption when it
   cannot is §5; for now assume it can). Record `(seq, n)`, deduct budget.
2. Admit waiting sequences FIFO while `len(running) < max_num_seqs` and budget remains:
   `allocate`, mark RUNNING, $n = \min(\text{remaining prompt}, \text{budget})$. Stop at the first
   sequence that `can_allocate` rejects (head-of-line blocking, like vLLM).

`Scheduler.postprocess(batch, logits, generator)` with `logits[i]: (num_scheduled[i], V)`:
`num_computed += n`; if `num_computed < num_tokens` the prompt is still incomplete:
`cache_full_blocks` and no token; else sample from the last row, append, then
`cache_full_blocks` (after the append, and in §7 after the rollback, so a block is never
hashed while it still holds unverified drafts), and finish through
`_finish(seq, reason)`, which sets `seq.finish_reason` to `"eos"` (the new token is
`eos_id`), `"length"` (`len(output_ids) >= max_new_tokens`) or `"max_model_len"`
(`num_tokens >= max_model_len`, the RoPE table is exhausted) and frees the blocks. The
grader reads `finish_reason == "eos"`. Return the sequences that finished.

> **Problem (scheduler): Continuous batching with a token budget (3 + 1 points)**
>
> (a) Implement `Scheduler.schedule`, `Scheduler.postprocess` and `Scheduler._new_tokens`
> (without drafts the latter is one line, `[self.sample(lg[-1], ...)]`) (3 points).
> **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py \
>     -k "single_request or mixed_lengths or eos_and or requests_join or max_num_seqs or token_budget or chunked"
> ```
> `test_single_request_matches_uncached` through `test_chunked_prefill_coexists_with_decode`
> are all exact against the uncached loop. The chunked-prefill tests need no extra code: they
> check that the budget logic already does the right thing (`test_chunked_prefill_matches_uncached`
> expects exactly 5 tokens per step on a 37-token prompt at $\beta = 5$).
>
> (b) *Written: static versus continuous batching* (1 point). An engine has $N = 8$ sequence
> slots and, by eq. 7 with the weight term dominant, a decode step that costs the same time
> $t$ for any batch of 1 to 8. Eight requests arrive together with outputs of 10, 20, 30, 40,
> 50, 60, 70 and 80 tokens (ignore prefill). Compute the tokens per step of *static* batching
> (run the eight to completion, slots empty as they finish) and of *continuous* batching with
> an unlimited backlog of identical requests, and the ratio. **Deliverable:** the two rates,
> the ratio, and one sentence.

**The sampler.** `Scheduler.target_probs(logits, params)` turns `(..., V)` logits into
the sampling distribution, in this order: divide by `temperature`, softmax, top-p
nucleus, renormalise. The nucleus is *inclusive*: sort descending, and drop a token only
if the cumulative mass *before* it already reaches `top_p`, so the token that crosses the
threshold is kept. On `log([0.5, 0.3, 0.2])` with `top_p=0.6` that is `[0.625, 0.375, 0]`.
Temperature goes first because it reshapes which tokens fall inside the nucleus: at
`temperature=0.5` the same logits give `[1, 0, 0]`. `sample(logits, params)` is `argmax`
when `temperature <= 0`, else `multinomial` over `target_probs`. §14 reuses
`target_probs` on a `(k+1, V)` batch of rows, so keep it shape-agnostic.

> **Problem (sampler): Temperature and an inclusive nucleus (1 point)**
>
> (a) Implement `Scheduler.target_probs` and `Scheduler.sample` (1 point). **Deliverable:**
> code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k "sampling_with or target_probs"
> ```
> `test_target_probs_nucleus_is_inclusive_and_applied_after_temperature` pins the three
> distributions above exactly and a two-row batch; `test_sampling_with_seed_is_reproducible_and_matches_reference_sampler`
> checks seeded reproducibility and that nothing outside the nucleus is ever sampled.

**Notice.** Look at `test_chunked_prefill_coexists_with_decode`. A 1-token decode step
and an 8-token prefill chunk share one forward pass. The decode token's latency is now
bounded by the chunk size, not the full prompt length. That knob
(`max_tokens_per_step`, vLLM's `max_num_batched_tokens`) is the one that trades
time-to-first-token against inter-token latency on a busy server.

Also notice the invariant the whole engine rests on: a running sequence always has
`num_computed_tokens == num_tokens - 1` between decode steps. The newest token is known
but its K/V are not in the pool yet. Every bug in §5 and §7 is a violation of this.

---

## §5 Preemption: what happens when the pool is full

**Background.** Admission is greedy, so a batch can run out of blocks mid-generation.
The engine must not crash and must not change any output. vLLM picks a victim (the most
recently admitted running sequence, lowest priority), frees its blocks, and either swaps
them to CPU or simply drops them and **recomputes** later. vLLM v0 offered both; the v1
rewrite [36] kept only recompute (its scheduler has no swap path): prefill is cheap relative
to the memory it frees, and with prefix caching (§6) the victim often gets most of its blocks
back on readmission anyway.

**Spec.** In `schedule`, step 1, when `can_append_slots` is false, `_preempt(running[-1])`
and retry; if the victim was the current sequence, skip it this step. `_preempt(seq)`:
remove from `running`, `free` blocks, drop any draft tokens, set
`num_computed_tokens = num_cached_tokens = 0`, mark WAITING, `seq.num_preemptions += 1`
and `scheduler.num_preemptions += 1` (the engine copies the latter into
`stats.num_preemptions`; both are graded), and push to the **front** of `waiting`
(`appendleft`) so it is readmitted before requests that have never run. Its generated
tokens stay in `token_ids`; on readmission they are recomputed as if they were prompt,
which is why `can_allocate` counts all of `num_tokens`, not just the prompt.

> **Problem (preemption): Recompute-style preemption (2 points)**
>
> (a) Implement `Scheduler._preempt` and the retry loop in `schedule` (2 points).
> **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k preemption
> ```
> `test_preemption_under_memory_pressure_is_exact` runs four requests in a 7-block pool and
> demands outputs identical to the uncached oracle and every block returned;
> `test_preemption_victim_is_lowest_priority_and_recomputes` checks who gets evicted;
> `test_preemption_puts_victim_at_front_of_waiting` pins every counter and the queue position.

**Notice.** Preemption is a pure scheduling event. Nothing about the math changes. When a
rollout job under memory pressure produces different samples, it is not preemption; look
at batch-composition numerics or sampling seeds instead.

---

## §6 Prefix caching across requests

**Background.** K and V for a token depend only on the tokens before it and the
weights. RoPE is baked into cached K and position is implied by the prefix, so two
requests sharing a prefix produce identical K/V for it. Sampling parameters do not
matter. Therefore KV for a prefix is a pure function of the token ids, and full blocks
can be looked up by **content**. vLLM keys each full block $b$ by a **chained hash**,

```math
h_b = \mathcal{H}\big( h_{b-1},\; x_{bP : (b+1)P},\; \text{salt} \big), \qquad h_{-1} = \varnothing ,
\qquad (8)
```

and chaining is essential: the same 16 tokens after a different prefix have different K/V.
Note that the lookup alone does not expose a per-block hash, because `allocate` stops at
the first miss; what breaks is the *store*: two copies of the same block after different
prefixes would fight over one `cached` key, and the later one would be served for the
earlier prefix (`test_same_block_after_different_prefix_does_not_hit`). A global dict maps
hash → block. Refcounts protect blocks in use. Blocks whose refcount drops to zero are
*not* deleted; they sit in the free queue, still cached, and are evicted LRU only when
memory is needed. Blocks filled during decode get hashed too, so turn two of a chat hits on
turn one's answer. Because only full blocks are keyed, a shared prefix of $S$ tokens saves

```math
\text{reused}(S) = \Big\lfloor \frac{S}{P} \Big\rfloor P
\quad\text{tokens of prefill, minus one block when the whole prompt hits,}
\qquad (9)
```

the granularity cost you pay for a hash table instead of a trie (§8).

**Spec.** `compute_block_hash(parent_hash, token_ids, salt)` is eq. 8.

`BlockManager.allocate(seq)` with caching on: walk the prompt's full blocks in order
computing chained hashes; while the hash is in `cached` and the block's stored
`token_ids` match, take it (`_touch`: remove from `free_queue` if idle, `ref_count += 1`).
Stop at the first miss. If *every* prompt token hit, release the last hit block so at
least one token gets computed (its logits are needed): do not `_touch` it, so it stays
idle in `free_queue`, where `_alloc_block` may hand it straight back as the fresh block
(`test_lru_eviction_order_and_refcount_protection` checks exactly that). Allocate fresh
blocks for the rest. Set `num_cached_tokens = num_computed_tokens = hits * block_size`.

`cache_full_blocks(seq)`: for each block that is now full (`num_computed // block_size`)
and unhashed, store its tokens, compute the chained hash, insert into `cached`.

`_alloc_block()`: when the popped LRU block carries a hash that still maps to it, delete
that entry and `num_evictions += 1`. That is eviction, and the counter is graded.

> **Problem (prefix_cache): Content-addressed blocks (4 + 1 points)**
>
> (a) Implement `compute_block_hash`, `BlockManager._touch`, `BlockManager.cache_full_blocks`,
> the caching path of `allocate` and eviction in `_alloc_block` (4 points). **Deliverable:**
> code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py \
>     -k "shared_prefix or identical_prompt or decode_outputs or chained_hash or same_block or lru_eviction or caching_disabled"
> ```
> `test_shared_prefix_hits_full_blocks_only` expects exactly $2P = 16$ cached tokens from a
> 21-token shared prefix; `test_identical_prompt_recomputes_at_least_one_token` expects $2P$
> from a $3P$-token replay; `test_lru_eviction_order_and_refcount_protection` counts
> `num_evictions` and the dictionary size at every step; all engine-level tests are exact.
>
> (b) *Written: block alignment* (1 point). A deployment serves a 1,000-token system prompt
> followed by user turns. Using eq. 9, how many prompt tokens does a second request reuse with
> $P = 16$ and with $P = 128$? Turn two of a conversation replays the 1,000-token prompt plus a
> 300-token answer: how many tokens hit with $P = 16$? **Deliverable:** the three numbers and
> one sentence on what a larger block size costs.

**Notice.** Three facts with direct research consequences.

1. *Only full blocks are shared.* `test_shared_prefix_hits_full_blocks_only`: a
   21-token shared prefix with block size 8 saves 16 tokens of prefill. On a real engine
   with block size 16 and a 1,000-token system prompt you save 992 tokens, but the
   granularity still means that lining up shared prefixes on block boundaries is free
   throughput.
2. *The refcount, not LRU, is the safety property.* A block held by a running request
   can never be evicted (`test_lru_eviction_order_and_refcount_protection`). LRU only
   orders the idle ones.
3. *Decode output is cached.* `test_decode_outputs_become_cacheable` is the multi-turn
   RL rollout case: replaying prompt + response + new user turn hits on everything
   before the new turn.

Write down the hit rate you would expect for your own rollout setup before you look at
the engine's metrics. If they disagree, the reason is almost always block alignment,
eviction under a too-small pool, or something in the hash salt (LoRA adapter, image
hashes) that you did not expect to differ between requests.

---

## §7 Speculative decoding with cache rollback

**Background.** Decode is memory-bound (eq. 7 and §9): a forward over 1 token or 5 tokens
costs almost the same, because the time goes into reading weights and KV. Speculative
decoding [4, 5, 43] exploits this. A cheap **draft** proposes $k$ tokens; the target model
verifies all of them in one forward; the accepted prefix plus one **bonus** token from the
first mismatch position are kept. If each draft token is accepted independently with
probability $\alpha$, a verify step yields

```math
\mathbb{E}[\tau] = \sum_{j=0}^{k} \alpha^{j} = \frac{1 - \alpha^{k+1}}{1 - \alpha}
\quad\text{tokens (Leviathan et al. [4], eq. 1)},
\qquad (10)
```

between 1 (nothing accepted, the bonus token alone) and $k + 1$. The cheapest draft of all
is vLLM's `ngram` method: find the last $n$ tokens earlier in the sequence and propose
whatever followed them.

Verification needs the cache to **roll back**: K/V for rejected drafts were written into
the pool and the block table may have grown. The cursor design from §1 and `trim` from
§2 make this cheap.

**Spec.** `NgramProposer(n, k).propose(token_ids)`: most recent earlier occurrence of the
last $n$ tokens; return the up-to-$k$ tokens that followed, or `[]`.

In `schedule`, step 1, for a sequence in decode (`is_decode`) with a proposer (verification
is greedy in this section; §14 adds the sampled case): propose, cap so the drafts plus one
bonus token fit in both the RoPE table and
`max_new_tokens` (`room = min(max_model_len - 1 - num_tokens, max_new_tokens - 1 -
len(output_ids))`), append drafts to `token_ids`, set `num_draft_tokens`, schedule
$n = 1 + \text{drafts}$. **Budget rule:** those $1 + \text{drafts}$ tokens count against
`max_tokens_per_step` like any other. If they do not fit in what is left, drop the drafts
again (`token_ids`, `num_draft_tokens`) and schedule a plain one-token decode; never
schedule a draft prefix (`test_speculative_draft_budget_rule`: at `max_tokens_per_step=2`
with 3-token proposals every proposal is dropped and the output is still exact).

In `postprocess`, when `num_draft_tokens > 0`: row $j$ of the logits predicts the token
at $\text{base} + j$ where $\text{base} = \text{num\textunderscore tokens} - k$ is the first draft. Accept while
`argmax(row_j) == draft_j`. Truncate `token_ids` to $\text{base} + \text{accepted}$, set
`num_computed_tokens = base + accepted`, `seq.num_accepted_drafts += accepted` (graded),
`trim` the block table, then append the bonus token `argmax(row_accepted)` and only then
`cache_full_blocks`: a block that still held rejected drafts would otherwise be hashed under
the wrong tokens and served to a later request. If an accepted draft is `eos`, stop there.

> **Problem (speculative): n-gram drafts, greedy verification, rollback (3 + 1 points)**
>
> (a) Implement `NgramProposer.propose`, the draft logic in `schedule`, and verification in
> `postprocess` / `_new_tokens` (3 points). **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k "ngram or speculative"
> ```
> `test_speculative_greedy_is_exact_and_accepts_drafts` requires both exactness and fewer
> steps than tokens on a periodic prompt; `test_speculative_rollback_frees_blocks` forces wrong
> drafts and checks every block comes back; `test_speculative_draft_budget_rule` is the
> all-or-nothing rule above.
>
> (b) *Written: what an acceptance rate buys* (1 point). With $k = 4$ drafts per step, use
> eq. 10 to compute the expected tokens per verify step at $\alpha = 0.7$ (templated code)
> and $\alpha = 0.3$ (open-ended prose). If a verify step over $k + 1$ tokens costs 1.1
> decode steps, what is the speedup in each case, and below which $\alpha$ does $k = 4$
> speculation slow decoding down? **Deliverable:** the four numbers and the threshold, two
> significant figures.

**Notice.** Greedy verification is trivially exact. For sampling you need rejection sampling
[4, 5] to keep the output distribution identical; that is §14. The acceptance rate is a
property of the *data*: periodic or templated text accepts a lot, free-form text accepts
little. That is why n-gram speculation helps RL rollouts on structured tasks (code, tool
calls) more than on open-ended chat, and why eq. 10 is the first thing to measure on your own
rollout data before choosing a draft (§14 names the alternatives).

---

## §8 (optional) The radix tree: SGLang's prefix index

**Background.** vLLM indexes prefixes with a hash table at block granularity. SGLang's
RadixAttention [3] indexes at token granularity with a **radix tree** (compressed trie).
Nodes hold runs of tokens with their KV slots; lookup is a longest-prefix walk;
insertion splits a node when a new sequence diverges mid-node; eviction removes
least-recently-used **leaves** only, so an interior node that other paths depend on is
never cut out from under them; a `lock_ref` on the path pins what running requests use.
The tree also drives SGLang's cache-aware scheduling: waiting requests are sorted by
longest match so those sharing prefixes run together.

This section is standalone (the engine keeps the hash table). Implementing both makes
the trade-off of eq. 9 concrete: the trie's reusable prefix is $S$, not $\lfloor S / P \rfloor P$.

**Spec.** `RadixCache.match_prefix(ids) → (slots, last_node)`, `insert(ids, slots) → int`
(number of leading tokens already present), `inc_lock / dec_lock` (walk to the root),
`evict(num_tokens, free_fn)` (LRU leaves via a heap on `last_access`; a parent that
becomes a leaf is pushed too), plus the `_split` and `_common_prefix` helpers.

> **Problem (radix_tree): A token-level prefix index (3 points)**
>
> (a) Implement the seven `RadixCache` methods above (3 points). **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k radix
> ```
> `test_radix_insert_match_split` checks the split-inside-a-node case and that inserting
> `[1, 2, 7, 8]` after `[1, 2, 3, 4]` stores only two new slots;
> `test_radix_evicts_lru_leaves_only_and_respects_locks` evicts exactly the unlocked leaves.

**Notice.** `test_radix_evicts_lru_leaves_only_and_respects_locks`: the insert of
`[1, 2, 7, 8]` after `[1, 2, 3, 4]` stores only 2 new slots, not 4. In SGLang the caller frees
the duplicate KV it just computed. Compare with the hash design, where a block that
duplicates a cached one simply overwrites the dict entry and both copies live until
evicted. Token granularity buys hit rate; it costs tree maintenance and makes paged
attention kernels harder, which is why SGLang added a `page_size` later. Neither design
is "right"; they sit at different points on the same curve.

---

## §9 A fused paged-attention kernel for decode

*Part 2 starts here: everything in Part 1 is slow and exact; Part 2 keeps it exact and makes
it fast, one bottleneck at a time. The tests in this part skip without a GPU; §12 needs two.*

**Background.** `_attn_naive` gathers K/V into a contiguous tensor (a copy of the whole
context per layer per step), materialises a score matrix, and loops over sequences in
Python. A decode step with batch 64 and context 8k reads 8k × 64 rows of K and V per
layer, and *that read is the whole cost*: decode attention is memory-bound. The
PagedAttention kernel [1] reads K/V straight from the blocks through the block table, keeps
an **online softmax** [39, 40] so no score matrix exists, and does the whole thing in one
launch for all sequences and heads. Visiting the keys block by block with scores $s_j$ and
values $v_j$, the running state $(m, \ell, a)$ is updated as

```math
m' = \max\big(m, \max_j s_j\big), \qquad
\ell' = \ell\, e^{m - m'} + \sum_j e^{s_j - m'}, \qquad
a' = a\, e^{m - m'} + \sum_j e^{s_j - m'}\, v_j ,
\qquad (11)
```

and the output is $a / \ell$ after the last block: exactly $`\mathrm{softmax}(s)\, V`$,
computed in one pass without ever holding all of $s$.

Why "memory-bound" is not a slogan but a number: one decode step does about $2 N_p$ FLOPs
of matrix-vector work per sequence plus the attention reads, and must move the weights and
every sequence's cache through HBM. Per sequence at context $T$,

```math
F_\text{tok} \approx 2 N_p + 4\, L\, T\, H\, d_h, \qquad
I(N) = \frac{N\, F_\text{tok}}{W + N\, T\, b_\text{tok}}
\;\xrightarrow{N \to \infty}\; \frac{F_\text{tok}}{T\, b_\text{tok}},
\qquad
\text{ridge} = \frac{\Phi}{\mathcal{B}} ,
\qquad (12)
```

where $I(N)$ is the arithmetic intensity of a batch-$N$ step in FLOP per byte and the
roofline model [17, 22] says the step is bandwidth-bound whenever $I(N)$ is below the
hardware ridge. Figure 3 plots eq. 12 at Llama-3-8B shapes; the written part computes it.

![Figure 3](samples/fig_decode_roofline.png)

*Figure 3. The decode roofline of eq. 12 for Llama-3-8B on one H100 (ridge $989 / 3.35 =
295$ FLOP/B). At batch 1 a step is 1.1 FLOP per byte, 270× below the ridge. Growing the batch
amortises the weights, but every extra sequence brings its own cache, so the intensity
saturates at $`F_\text{tok} / (T\, b_\text{tok})`$: 34 FLOP/B at 4k context in bf16, 8 at 32k.
Halving the cache bytes (FP8 KV, §11) doubles the asymptote; so do GQA and MLA (Module 13,
`modules/13_attn/README.md`).*

**Spec.** `_paged_decode_attn_kernel`: one Triton [18] program per `(sequence, head)`. Load
the query `(D,)`; loop over the sequence's blocks; for each, load the `(BLOCK_SIZE, D)`
K and V tiles via the block table, compute scores, mask rows past `context_len` with
`-inf`, apply eq. 11, finish with `acc / l`.
`paged_decode_attention(q, k_cache, v_cache, block_tables, context_lens)` is the launcher;
`_attn_triton` plugs it into the runner for decode-only batches (`batch.is_decode_only`).

> **Problem (triton_kernel): Fused paged attention for decode (4 + 2 points)**
>
> (a) Implement `_paged_decode_attn_kernel`, `paged_decode_attention` and
> `ModelRunner._attn_triton` (4 points). **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k "triton_decode or triton_backend"
> ```
> `test_triton_decode_kernel_matches_naive` (to 1e-5) checks sequences whose contexts end at
> every interesting place: 1, a block boundary, mid-block, one short of a boundary;
> `test_engine_triton_backend_matches_uncached` is exact through the whole engine.
>
> (b) *Written: why decode at batch 1 is bandwidth-bound* (2 points). Llama-3-8B ($L = 32$,
> $H = 32$, $H_{kv} = 8$, $d_h = 128$, $N_p = 8.03 \times 10^9$), bf16 weights and cache
> ($s = 2$), context $T = 4096$, one H100 ($\Phi = 989$ TFLOP/s, $\mathcal{B} = 3.35$
> TB/s). Using eqs. 1 and 12 compute, for one decode step at $N = 1$: the FLOPs, the bytes
> moved (weights plus this sequence's cache), the time each would take alone, their ratio, and
> the arithmetic intensity against the ridge. Then give the asymptote of $I(N)$ at this
> context and say whether any batch size makes the step compute-bound. **Deliverable:** a
> six-row table and a two-sentence answer, two significant figures.

**Notice.** Eq. 11 is the same recurrence FlashAttention [6] uses for prefill. The decode
kernel is the degenerate case with one query row, and the thing that makes it fast is not
clever math but *not copying*: K/V are read exactly once, from where they already are. On a
real GPU this kernel is still too simple (one program per sequence-head cannot fill an H200
when the batch is small; Flash-Decoding [8] splits the context across programs and
reduces), but the structure is identical. §13 lifts this kernel to many queries. And read
Figure 3 once more: at long context no batch size reaches the ridge, so the only levers on
decode throughput are cache bytes per token (GQA, MLA, FP8, sliding windows) and the
weight bytes (quantisation, Module 16, `modules/16_quant/README.md`), never FLOPs.

---

## §10 (optional) CUDA graphs for the decode step

**Background.** A decode step on a small model launches hundreds of tiny kernels, and
the CPU-side launch overhead (tens of microseconds each) exceeds the GPU time; this is the
$t_0$ of eq. 7, and at small batch it is most of the step. A CUDA graph records the whole
sequence of launches once and replays it with a single call, but it requires **fixed shapes
and fixed addresses**: every input tensor must be the same buffer every time. This is why
§1 replaced `torch.cat` with pre-allocated storage, why §2 has a scratch block, and why vLLM
pads decode batches to a few bucket sizes.

What you capture here is the **whole** decode step per bucket, attention kernel included.
That is the vLLM v0 picture, and what SGLang's `CudaGraphRunner` does for decode. vLLM v1
[36] defaults to **piecewise** CUDA graphs: `torch.compile` splits the model at every
attention call, everything between attention calls is captured and replayed, and
attention itself runs eagerly so the backend can take variable block tables and context
lengths without a fixed-shape contract. Full-step capture is opt-in there
(`cudagraph_mode=FULL`). It works in this module because §9's kernel reads
`block_tables` and `context_lens` from static buffers of fixed shape, which is exactly
the contract the full mode has to enforce. The idea (fixed addresses, fixed shapes,
replay) is the same; only the boundary of what is graphed differs, and Appendix A records
that as SIMPLIFIED.

**Spec.** `ModelRunner.capture_graphs()`: for each batch size in
`cfg.cuda_graph_batch_sizes` allocate static `tokens, positions, slot_mapping (N,)`,
`block_tables (N, max_blocks)`, `context_lens (N,)`; warm up (Triton compiles lazily)
on a side stream; capture `_forward_flat` inside `torch.cuda.graph`. Padding rows use
token 0 at position 0, write to the scratch block, and attend over context 1 of it.
`_run_graph(batch)`: pick the smallest captured size ≥ N (eager fallback if none), copy
real inputs into the static buffers, pad the rest, `replay()`, return `logits[:N]`.

> **Problem (cuda_graphs): Capture and replay the decode step (3 points)**
>
> (a) Implement `ModelRunner.capture_graphs` and `ModelRunner._run_graph` (3 points).
> **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k cuda_graph
> ```
> `test_cuda_graph_decode_matches_eager` captures sizes `(1, 2, 4)`, runs three sequences
> (padded to the size-4 graph) and then six (eager fallback), all exact against the uncached loop.

**Notice.** Time one decode step of the tiny test model with and without graphs
(`torch.cuda.synchronize()` around 100 steps). On a 2-layer model the graph wins by
several ×, because the model is pure launch overhead. On a 70B model the win is a few
percent at large batch and large at batch 1. This is the shape of every "CUDA graph
speedup" number you will read: it measures how launch-bound the baseline was.

---

## §11 (optional) FP8 KV cache

**Background.** By eq. 1, halving $s$ halves the cache per token, doubles the batch that
fits (eq. 4) and doubles the intensity asymptote of eq. 12. `float8_e4m3fn` [16] has 3
mantissa bits and range ±448, so a scale factor is required. Serving engines default to
a **per-tensor static** scale: vLLM's `--kv-cache-dtype fp8` (and TensorRT-LLM's [33] and
SGLang's) uses one `k_scale` and one `v_scale` per layer, calibrated offline and loaded
from the checkpoint or left at 1.0, so the attention kernel dequantises with a scalar
multiply. What you implement is **per-token, per-head dynamic** scaling,

```math
\sigma_{t,h} = \frac{\max_j |x_{t,h,j}|}{448}, \qquad
\hat{x}_{t,h} = \mathrm{fp8}\!\big(x_{t,h} / \sigma_{t,h}\big)\, \sigma_{t,h},
\qquad
b_\text{tok}^{\,\text{fp8}} = 2 L H_{kv} d_h \cdot 1 + 2 L H_{kv} \cdot 4 ,
\qquad (13)
```

a fresh scale at write time, the online scheme LMDeploy [34] uses for its quantised KV
cache and a common research setting (KIVI [28], KVQuant [29]), not the serving default. The
trade-off: no calibration pass and a scale that is exact for each token, against an extra
fp32 scale per (token, head) next to every K/V tile in the kernel, the last term of eq. 13,
plus a `(L, num_slots, H)` scale tensor in the pool. Appendix A marks this as SIMPLIFIED
and names the calibrated per-tensor scheme as what the serving engines do.

**Spec.** `KVPool(..., kv_dtype=torch.float8_e4m3fn)` allocates `k, v` in fp8 and
`k_scale, v_scale: (L, num_slots, H)` in fp32. `_quantize(x)`: per `(token, head)`
`scale = amax / 448`, return `(x / scale).to(fp8), scale`. `write` stores both;
`gather` returns `fp8.float() * scale` in the model dtype. The naive attention path then
works unchanged.

> **Problem (fp8_kv): A quantised pool (2 + 1 points)**
>
> (a) Implement `KVPool._quantize` and the fp8 branches of `write` and `gather` (2 points).
> **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k fp8
> ```
> This is the one section where the oracle is *closeness*, not equality:
> `test_fp8_pool_roundtrip_and_memory` wants a mean relative error under 8 % and fewer bytes
> per token than fp32; `test_fp8_engine_is_close_to_fp32` bounds the total-variation distance
> between next-token distributions by 0.1.
>
> (b) *Written: the cost of per-token scales* (1 point). At Llama-3-8B shapes ($L = 32$,
> $H_{kv} = 8$, $d_h = 128$), use eq. 13 to
> compute the cache bytes per token with per-(token, head) fp32 scales, the compression ratio
> against bf16 (eq. 1), and the ratio a per-tensor static scale achieves. How does the scale
> overhead change for a model with $d_h = 64$? **Deliverable:** the three numbers and one
> sentence.

**Notice.** `test_fp8_engine_is_close_to_fp32` bounds the total-variation distance
between next-token distributions. For a 2-layer toy model it is small. For a deep model
the error compounds through layers, and it is *input-dependent*: outlier channels in K
blow the per-token scale and crush the rest. A static per-tensor scale fails the other
way round: one calibration number for every token means an outlier token the
calibration set never saw saturates at ±448. When trainer logprobs (fp32/bf16 KV,
padded batch) and inference logprobs (fp8 KV, flattened batch) disagree in an RL loop,
this is one of the places to look, along with batch-dependent kernel selection and
accumulation order. Importance-weight the mismatch or match the numerics; do not assume
it is noise.

---

## §12 (optional) Tensor parallelism

**Background.** When a model does not fit on one GPU, Megatron-style tensor parallelism
[9, 44] splits every layer across $\text{tp}$ ranks. Attention splits by **heads**: rank $r$
holds heads $[r H / \text{tp}, (r + 1) H / \text{tp})$, so `q/k/v_proj` keep a slice of
their output rows (column-parallel) and `output_proj` keeps the matching input columns
(row-parallel). The FFN splits $d_\text{ff}$ the same way: `w1, w3` by rows, `w2` by columns.
After `output_proj` and after `w2` each rank holds a partial sum; one **all-reduce** per
sub-layer completes it. Embeddings, norms and `lm_head` are replicated here (real
engines shard the vocabulary too). The KV cache is naturally sharded: each rank caches
only its heads. The price is on the critical path of every token: with $t_\text{ar}$ the
latency of one small all-reduce,

```math
t_\text{comm} = 2\, L\, t_\text{ar} \quad\text{per decode step}, \qquad
t_\text{mem} \approx \frac{W / \text{tp}}{\mathcal{B}} \quad\text{per rank at } N = 1 ,
\qquad (14)
```

so TP divides the weight-read time by $\text{tp}$ and adds a fixed communication term that
does not shrink (Pope et al. [22] work this trade through for PaLM).

**Spec.** `shard_model_for_tp(model, rank, world_size)` returns a deep copy holding this
rank's slices with `attn.num_heads` updated. `ModelRunner._all_reduce` (already written)
is called after `output_proj` and after the FFN when `cfg.tp_group` is set; the
`LLMEngine` sizes the pool from the sharded model's heads automatically.

> **Problem (tensor_parallel): Megatron-style sharding (2 + 1 points)**
>
> (a) Implement `shard_model_for_tp` (2 points). **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k tensor_parallel
> ```
> `test_tensor_parallel_matches_single_gpu` spawns two NCCL processes, runs the engine on the
> sharded model, checks `num_heads` and the `w1` row count, and compares the output with the
> unsharded model on one GPU, exactly.
>
> (b) *Written: the all-reduce tax* (1 point). Llama-3-70B ($L = 80$, $N_p = 70.6 \times 10^9$,
> bf16 weights) at TP $= 8$ over NVLink with $t_\text{ar} = 10$ µs per all-reduce. Using eq. 14,
> compute the communication time per decode step, the per-rank weight-read time at batch 1
> on H100s ($\mathcal{B} = 3.35$ TB/s; ignore the cache), and the share of the step spent
> communicating. Repeat the
> share for TP $= 4$. **Deliverable:** the four numbers and one sentence on how to choose TP for
> rollout generation.

**Notice.** Two all-reduces per layer, every decode step, on the critical path. With 80
layers and ~10 µs per all-reduce on NVLink that is ~1.6 ms of pure communication per
token, which is why TP does not scale past a node and why TP=8 at small batch is
latency-bound rather than bandwidth-bound. For rollout generation you usually want the
*smallest* TP that fits the model and more replicas, not the largest TP for the most
GPUs.

---

## §13 FlashAttention: the prefill kernel

**Background.** §9 handled one query per sequence. Prefill, chunked prefill, and
speculative verification all have *many* queries per sequence, and `_attn_naive` still
gathers the whole context and materialises an `(n, context)` score matrix per sequence.
FlashAttention [6, 7] is the recurrence of eq. 11 lifted from a vector to a matrix:
a tile of `BLOCK_M` queries walks the key blocks, keeps per-row running max, sum and
accumulator, and never writes the score matrix to memory. The IO-awareness is the whole
trick: K/V are read once per query tile, scores live in registers.

**Spec.** `_paged_prefill_attn_kernel`: one program per `(sequence, query tile, head)`.
Queries `q[q_start + tile]` sit at absolute positions `past + m`. Visit only the KV
blocks some query in the tile can see (`k_end = past + min(n_q, tile_end)`). Per block,
load `(BLOCK_N, D_PAD)` K and V tiles through the block table; rows past `block_size`
and columns past `d_head` are masked padding so `tl.dot` gets its 16-aligned shapes.
Scores with `tl.dot(q, kᵀ)`, mask `key_pos <= query_pos` (eq. 5) and `key_pos < context_len`,
online-softmax update with vector `m_i, l_i` and matrix `acc`, finish with
`acc / l_i`, masked store. `paged_prefill_attention` is the launcher taking
`query_start_locs (N+1,)`, `past_lens (N,)`, `context_lens (N,)`, `max_query_len`.
`ModelRunner.build_prefill_tensors` (provided) builds that metadata and
`_attn_triton` dispatches on `meta["kind"]`.

> **Problem (flash_prefill): Tiled attention over paged KV (4 points)**
>
> (a) Implement `_paged_prefill_attn_kernel` and `paged_prefill_attention` (4 points).
> **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k "prefill_kernel or triton_prefill"
> ```
> `test_triton_prefill_kernel_matches_naive` (to 1e-5) covers a fresh prefill, a chunk
> continuing mid-block, a chunk starting on a block boundary, a one-token row inside a prefill
> batch, and a chunk that crosses a query-tile boundary.
> `test_engine_triton_prefill_with_chunking_matches_uncached` runs chunked prefill with mixed
> batches entirely on the fused kernels, exactly.

**Notice.** Use `input_precision="ieee"` on both `tl.dot` calls and keep it. The default
lets tensor cores round fp32 inputs to TF32, a relative error around 1e-3 that is
invisible in a loss curve and fatal to an exactness test. Worse, recent Triton versions
will rewrite a plain broadcast-multiply-sum into such a dot behind your back; the first
version of this kernel had no `tl.dot` at all and still produced TF32 errors. Every
"the engine's logprobs do not match the trainer's" investigation should start by asking
which matmuls ran in TF32 or bf16 on each side.

The second thing to notice is the causal bound on the block loop. A query tile at the
start of a long prompt visits only its first few KV blocks; the last tile visits them
all. Across tiles that is the triangle of causal attention, and it is why prefill FLOPs
are half of what the dense count suggests.

---

## §14 Rejection sampling: speculative decoding that preserves the distribution

**Background.** §7 verified drafts greedily, which is trivially exact and useless for
RL rollouts, which are samples. Speculative *sampling* [4, 5] keeps the output distribution
identical to sampling from the target one token at a time, for *any* draft distribution.
At draft position $j$ with draft token $x$, target distribution $p$ and draft distribution
$q$: accept $x$ with probability $\min(1, p(x) / q(x))$; on rejection, sample from the
residual $\mathrm{norm}\big((p - q)^+\big)$ and stop. If all $k$ drafts are accepted,
sample a bonus token from $p_k$. The identity that makes this legitimate is

```math
\Pr[\text{output} = x]
= q(x) \min\!\Big(1, \frac{p(x)}{q(x)}\Big)
+ \Big( 1 - \sum_y \min\big(p(y), q(y)\big) \Big)\, \frac{(p(x) - q(x))^+}{\sum_y (p(y) - q(y))^+}
= p(x) ,
\qquad (15)
```

and the written part asks you to prove it. The per-position acceptance probability is the
overlap of the two distributions,

```math
\alpha = \sum_x \min\big(p(x), q(x)\big) = 1 - \tfrac{1}{2} \| p - q \|_1 ,
\qquad (16)
```

which is the $\alpha$ of eq. 10. A deterministic draft like n-gram is the special case
$q = \delta_x$: accept with probability $p(x)$, otherwise sample from $p$ with $x$ removed.

**Spec.** `rejection_sample_verify(target_probs (k+1, V), draft_tokens, draft_probs (k, V) | None, generator)`
as above; returns accepted drafts plus one fresh token. `Scheduler.target_probs`
produces the target's sampling distribution (temperature, top-p) for all rows at once.
`DraftModelProposer(draft_model, k)` runs a second `TransformerLM` autoregressively $k$
times, sampling from `softmax(logits / T)` and returning the tokens with their $q$
rows. `schedule` now proposes for any temperature and stores `seq.draft_probs`;
`postprocess` routes through `_new_tokens`, which picks greedy verification or
rejection sampling. The rollback code is shared.

> **Problem (rejection_sampling): Speculative sampling and a draft model (3 + 2 points)**
>
> (a) Implement `rejection_sample_verify`, `DraftModelProposer.propose_with_probs` and the
> sampled branch of `Scheduler._new_tokens` (3 points). **Deliverable:** code passing
> ```bash
> python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py -k "rejection or draft_model or sampled_speculation"
> ```
> `test_rejection_sampling_preserves_target_distribution` is statistical: 12,000 trials
> against a deliberately wrong draft, total-variation distance to the target under 0.02
> for the first position and 0.03 for the second, plus the point-mass case.
> `test_sampled_speculation_with_perfect_draft_accepts_everything` uses the target as its own
> draft at temperature 1: every draft must be accepted, so the step count is pinned exactly;
> `test_sampled_speculation_is_reproducible_and_respects_eos` seeds two engines and compares.
>
> (b) *Written: why rejection sampling is exact* (2 points). Prove eq. 15 for a general
> draft $q$ in at most ten lines, then show the deterministic case $q = \delta_y$ (accept $y$
> with probability $p(y)$, else sample from $p$ with $y$ removed and renormalised) also
> returns $x$ with probability exactly $p(x)$ for every $x$. **Deliverable:** the two
> derivations.

**Notice.** Three things.

1. *The draft can be anything.* A tiny model, an n-gram table, a quantised copy of the
   target, Medusa [12] or EAGLE [13, 14] heads trained on the target's hidden states. The
   acceptance rule does not care. What changes is the acceptance rate, eq. 16, the overlap
   between the two distributions. Measure it on your rollout data before choosing a draft.
2. *Top-p lives in the target, not the draft.* `target_probs` applies temperature and
   nucleus filtering; the draft samples from its own plain softmax. Verification then
   compares the draft against the *filtered* target, so a draft token outside the
   nucleus has $p(x) = 0$ and is always rejected. Engines that apply the sampler
   inconsistently between draft and verify silently change the distribution.
3. *Reproducibility consumes randomness differently.* Seeded speculative sampling is
   reproducible with itself (`test_sampled_speculation_is_reproducible_and_respects_eos`)
   but will not reproduce seeded non-speculative sampling, because the generator is
   consumed in a different order. Do not debug an RL run by comparing samples across
   engine configurations; compare distributions.

---

## Try it: serve the base model

The engine runs base-model checkpoints as they are. The default is the released
TinyStories model at `data/base/ckpt/tinystories.pt`, so after
`bash scripts/download_checkpoints.sh` every command below runs with no path flags;
`--owt` picks the OpenWebText one (`data/base/ckpt/owt.pt`) and `--ckpt` any checkpoint
you trained yourself.

```bash
# one prompt through the engine: fused Triton kernels, prefix caching, n-gram drafts
python -m nano_everything.engine.play chat --prompt "Once upon a time, there was a little girl named"

# interactive loop (`chat` is the default subcommand); leave with quit / exit / q, an empty line or Ctrl-D
python -m nano_everything.engine.play

# naive decode loop vs the engine on the same prompts, then a second batch sharing a system prompt
python -m nano_everything.engine.play compare

# run YOUR implementation instead of the reference
python -m nano_everything.engine.play chat --engine skeleton --prompt "The dog ran into the"
```

Every run starts with a one-token warm-up (`warming up (Triton compile, not timed) ... 0.7s`)
so the tokens/s you see are steady-state numbers, not the kernel compile. With
`--engine skeleton` the first unimplemented function stops the run with one line, e.g.
`not implemented yet: Scheduler.schedule (nano_everything/engine/skeleton.py:916). See §4 of
modules/01_engine/README.md, then rerun.` Prompts longer than the 256-token context are
rejected up front; a `--max-tokens` that would run past the context prints a note and stops
at the limit. `--help` on either subcommand lists every flag.

What `chat` printed for the first command (sampled, temperature 0.8):

```
Once upon a time, there was a little girl named Mia. Mia loved to play with her toys. One day,
she found a mysterious box in her room. ...

[123 tokens in 1.28s = 96 tok/s | engine steps 116 | prefix-cache hits 0 tok | accepted drafts 7 | backend triton]
```

What `compare` printed on one H200 (greedy, 4 prompts, up to 120 new tokens each):

```
naive decode loop :   4.23s
engine (triton):   0.71s  (672 tok/s, 109 steps, ...)
identical text to naive greedy decode: True

round 2, same system prompt, 4 new questions: 0.78s, 107 steps
prompt tokens served from the prefix cache per request: [16, 16, 16, 16] of [35, 34, 34, 35]
```

![naive decode loop vs. the engine, tokens at their real rates](samples/race.gif)

*Figure 4. The naive decode loop (left) and the engine (right) on the same four prompts,
tokens appearing at their measured times. Measured in this clip: 3.50 s vs 0.65 s (109 engine
steps); ratios vary with host load, and the pasted `compare` run above shows 4.23 s vs 0.71 s.*

Three things to read off that output. The 6× over the naive loop has three sources, and
the KV cache is only one of them: the naive loop recomputes the whole context every step
*and* serves the four prompts one after another, while the engine computes each token's
K/V once (§1–§3), batches the four requests into one forward per step (§4, eq. 7), and lets
n-gram drafts cover more than one token per step (§7: 109 steps for up to 120 tokens per
prompt; the `chat` run above took 116 steps for 123 tokens with 7 accepted drafts). On a
4-layer model the forward pass is trivial, so most of what batching removes is Python and
kernel-launch overhead, which is §10's point in miniature. The text is identical, which is
the exactness property the whole handout is built on. And the second batch gets exactly
one block of the shared system prompt from the cache: the four prompts share 25 leading
tokens (the system prompt is 26 tokens and its last one merges with the first word of each
question) and the block size is 16, so by eq. 9 only the first full block is reusable, which
is §6's granularity lesson in one line.

Six more prompts, picked from 16 by one objective check (the engine's token ids must equal
the naive loop's, greedy, 64 new tokens; 16/16 passed), stream below: the engine takes all
six in one continuous batch while the naive loop takes them one after another, and every
row ends with its identical-output check. Alone, a single request gains only about 1.3×
from the KV cache, the kernels and the drafts, because a 4-layer model is launch-bound in
both loops; the 6–7× is batching (§4). `modules/01_engine/samples/showcase.md` lists every
candidate with its timings, and `modules/01_engine/make_showcase.py` regenerates the clip.

![six prompts: the engine serving all at once vs. the naive loop one after another, tokens at their measured times](samples/showcase_gallery.gif)

*Figure 5. The showcase gallery: six prompts served by the engine in one continuous batch
against the naive loop taking them one after another, each row ending with its exactness
check. Selection criterion, pass rate and every rejected candidate are in `samples/showcase.md`.*

---

## Appendix A: how this maps to the real system

The real systems are vLLM v1 [1, 36] and SGLang [3]. Every row names what this module does,
what they do, where it lives in their code (paths are indicative of recent versions; names
drift), and a verdict: **SAME** means the mechanism matches up to scale; **SIMPLIFIED**
means a real-system detail was dropped or a simpler variant was built, with what the real
system does stated in the row and at the point of use; **OMITTED** means a load-bearing
component with no counterpart here.

| Component | This module | vLLM v1 | SGLang | Verdict |
|---|---|---|---|---|
| Data / model served | The base `TransformerLM` from `modules.py` with its BPE tokenizer, TinyStories or OpenWebText checkpoints; the engine needs nothing from the data | Any HF checkpoint; the engine re-implements the model with attention routed into its cache (`model_executor/models/`) | Same (`srt/models/`) | SAME (scale only) |
| Training objective / recipe | None: an inference-only module. The bar is bit-exactness against the uncached loop | Same bar in their correctness tests | Same | SAME |
| §1 static cache | Pre-allocated `(B, H, max_len, d)` per sequence with a cursor | Not used in serving | Not used | SAME as HF `transformers/cache_utils.py` (`StaticCache`); a stepping stone, and the handout says so |
| §2 paged KV pool | `KVPool`, fixed `block_size` (default 16), block table per sequence | `v1/core/kv_cache_manager.py`, `v1/core/block_pool.py`, `block_size` 16 | `mem_cache/memory_pool.py`, token pool with `page_size` 1 (token-level radix) | SAME (nano-vllm [35] `block_manager.py` is the same design in 1,200 lines) |
| Pool sizing | `num_blocks` is a free parameter (`EngineConfig.num_blocks = 256`) | Profiled, eq. 4: dummy max-batch forward, `free memory × gpu_memory_utilization` minus weights and peak activations (`v1/worker/gpu_worker.py`, `v1/core/kv_cache_utils.py::get_kv_cache_config`) | `mem_fraction_static` | OMITTED (§2 explains why it is the knob users touch; Appendix B has the exercise) |
| §3 model runner | One flat `(T_total,)` forward with `positions` and `slot_mapping`; K/V written before attention | `v1/worker/gpu_model_runner.py`, same flattening (`input_ids`, `positions`, `slot_mapping`, `query_start_loc`) | `model_executor/model_runner.py` | SAME |
| §4 scheduler | Running first, token budget `max_tokens_per_step`, FIFO admission with head-of-line blocking, no prefill/decode phases | `v1/core/sched/` `scheduler.py`: single-phase, `max_num_batched_tokens` | `managers/scheduler.py`, `schedule_batch.py`: continuous batching plus a radix-aware policy | SAME |
| §4 chunked prefill | A consequence of the budget | Same | Same | SAME |
| §4 sampler | Temperature, softmax, inclusive top-p on CPU per sequence | `v1/sample/sampler.py`, batched on GPU with per-request parameters, penalties, logit bias | `layers/sampler.py` | SIMPLIFIED (same math; batching and penalties dropped) |
| §5 preemption | Victim `running[-1]`, free blocks, recompute, `appendleft` to waiting | Same (recompute only in v1; swap was v0) | `managers/scheduler.py` (retract) | SAME |
| §6 prefix caching | Chained hash `hash(parent, block_tokens, salt)` on full blocks; the last block is released when every prompt token hits; free in reverse order; LRU queue; evict the hash on reuse | `v1/core/kv_cache_utils.py::hash_block_tokens` (parent hash, tokens, extra keys), same pop-last-block rule, `free_blocks` reversed, `FreeKVCacheBlockQueue` | Radix tree instead (§8) | SAME |
| §7 speculative decoding | `NgramProposer(n=2, k=4)` drafts appended to `token_ids`, greedy verify, `trim` rollback | `v1/spec_decode/ngram_proposer.py`; EAGLE and Medusa proposers also available | `speculative/` (EAGLE) | SIMPLIFIED (n-gram only; §7 says so, draft heads are in Appendix B) |
| §8 radix cache | Token-level trie, LRU leaves, `lock_ref` | Not used | `mem_cache/radix_cache.py` (RadixAttention) | SAME (standalone here; the engine keeps the hash table) |
| §9 decode kernel | Triton paged-attention, one program per (sequence, head), online softmax | FlashAttention / FlashInfer [32] / Triton backends under `v1/attention/backends/`; `attention/ops/paged_attn.py` | FlashInfer, `triton_ops/` | SIMPLIFIED (no split-KV; same block-table indexing) |
| §10 CUDA graphs | Full-step capture per batch size in `cuda_graph_batch_sizes = (1, 2, 4, 8)`, attention included | **Piecewise** by default: `torch.compile` graphs everything between attention calls, attention runs eagerly; full-step capture is opt-in (`cudagraph_mode=FULL`) (`v1/worker/gpu_model_runner.py`) | `model_executor/cuda_graph_runner.py` captures the decode step | SIMPLIFIED (full-step capture, the v0 / SGLang picture, where vLLM v1 defaults to piecewise graphs around eager attention; §10 says so) |
| §11 FP8 KV cache | `_quantize`: per-token, per-head dynamic `amax / 448`, scales stored per slot | `--kv-cache-dtype fp8` with a **per-tensor static** `k_scale` / `v_scale` per layer (`attention/layer.py`), calibrated offline or 1.0 | `--kv-cache-dtype fp8_e4m3`, same per-tensor scales | SIMPLIFIED (no calibration pass: dynamic per-(token, head) scales, LMDeploy-style, where the serving engines use one static per-tensor scale per layer; §11 states the trade-off) |
| §12 tensor parallel | `shard_model_for_tp`: Megatron column/row split of attention and FFN, two all-reduces per layer; embeddings and `lm_head` replicated | `model_executor/layers/linear.py` (`ColumnParallelLinear`, `RowParallelLinear`), vocab sharded too (`VocabParallelEmbedding`) | `layers/linear.py`, same | SIMPLIFIED (Megatron-LM TP; vocabulary not sharded here) |
| §13 prefill kernel | Triton FlashAttention over paged KV, one program per (sequence, query tile, head) | FlashAttention / FlashInfer backends under `v1/attention/backends/` | FlashInfer, `triton_ops/` | SIMPLIFIED (the `flash-attention` repo and Triton tutorial `06-fused-attention.py` are the full versions) |
| §14 rejection sampling | `rejection_sample_verify` on the filtered target distribution, `DraftModelProposer` | `v1/sample/rejection_sampler.py`, `v1/spec_decode/` | `speculative/eagle_worker.py` | SAME (Leviathan 2023, Chen 2023) |
| Inference loop | `LLMEngine.step()`: schedule, run, postprocess, synchronous | Same loop, plus async scheduling (opt-in), multi-process API server / scheduler / workers | Same | SIMPLIFIED (Appendix B) |
| Evaluation | Tokens/s, steps, prefix-cache hits, exactness against the uncached loop (`engine.play compare`, the scored showcase) | `benchmarks/benchmark_serving.py`: TTFT, TPOT, ITL distributions under load | `bench_serving.py` | SIMPLIFIED |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 | `transformers/cache_utils.py` (`StaticCache` vs `DynamicCache`) |
| §2, §5, §6 | vLLM `v1/core/block_pool.py`, `v1/core/kv_cache_manager.py`, `v1/core/kv_cache_utils.py` (`hash_block_tokens`, `get_kv_cache_config`); the PagedAttention paper [1] §4; nano-vllm `block_manager.py` [35] |
| §3 | vLLM `v1/worker/gpu_model_runner.py` (`_prepare_inputs`), `v1/attention/backends/` (the `slot_mapping` / `query_start_loc` contract) |
| §4 | vLLM `v1/core/sched/scheduler.py`; Orca [2] §3 (iteration-level scheduling) and §4.2 (the algorithm); Sarathi-Serve [10] §4 (chunked prefills, token budget); SGLang `managers/scheduler.py` |
| §7, §14 | vLLM `v1/spec_decode/ngram_proposer.py`, `v1/sample/rejection_sampler.py`; Leviathan et al. [4] Alg. 1; EAGLE [13] |
| §8 | SGLang `mem_cache/radix_cache.py`; the SGLang paper [3] §3 |
| §9, §13 | Triton tutorial `06-fused-attention.py`; FlashAttention [6] Alg. 1 and FlashAttention-2 [7]; Flash-Decoding [8]; FlashInfer [32] |
| §10 | vLLM `v1/worker/gpu_model_runner.py` (`capture_model`, `cudagraph_mode`); SGLang `model_executor/cuda_graph_runner.py` |
| §11 | vLLM `attention/layer.py` (`k_scale`, `v_scale`); LMDeploy `turbomind` KV quantisation [34]; FP8 formats [16] |
| §12 | Megatron-LM [9] §3; vLLM `model_executor/layers/linear.py`; Pope et al. [22] §3 for the latency model |

nano-vllm [35] (~1,200 lines) is the closest thing to this tutorial with production kernels
and is the recommended next read.

## Appendix B: extensions and what is left out

Extensions worth doing:

- **Tree-structured speculation** (SpecInfer [15], EAGLE-2 [14]): verify several draft
  branches in one forward with a tree attention mask; §13's causal mask becomes an arbitrary
  ancestor mask.
- **Sliding-window attention** with a rotating block table, the exact cache for
  Mistral-style models [26]; Module 13 (`modules/13_attn/README.md`) has the layer.
- **Cache-aware scheduling**: sort `waiting` by prefix match length before admission and
  measure hit rate on a synthetic multi-turn workload.
- **FP8 in the Triton kernel**: load fp8 tiles and the per-slot scale, dequantise in
  registers. Removes the fp8 → fp32 gather copy.
- **Split-KV decode** (Flash-Decoding [8]): several programs per sequence-head, each over a
  slice of blocks, then a reduction kernel.
- **Shared-prefix attention** (Hydragen [27]): compute attention over a shared prefix once per
  batch and combine with the per-sequence suffix through the online-softmax state of eq. 11.
- **Swap instead of recompute** for preemption: copy victim blocks to pinned CPU memory
  and back.
- **Batch-invariant numerics**: make the engine's logits identical regardless of batch
  composition (fixed reduction order), then measure trainer/inference logprob mismatch
  with and without it.
- **Close two of Appendix A's gaps.** (i) Pool sizing as vLLM does it, eq. 4: a
  `profile_num_blocks()` that runs one forward at `max_num_seqs × max_tokens_per_step`,
  reads `torch.cuda.mem_get_info`, and sizes the pool from the remainder times a
  `gpu_memory_utilization`. (ii) A `scale_mode="per_tensor"` branch in `KVPool` that
  calibrates one `k_scale, v_scale` per layer on a warm-up batch; compare the §11
  total-variation distance against per-token scaling on the same prompts. Each is under
  60 lines.

What is left out, and the one paragraph you need on each:

- **Sampling at scale.** Vectorised top-k/top-p over a batch, repetition and presence
  penalties, logit biases, and grammar-constrained decoding (Outlines [30], XGrammar [31])
  that compiles a regex or JSON schema into a token-level automaton and masks logits each
  step. Few ideas; the automaton compilation is the interesting part.
- **Draft heads.** Medusa [12] adds extra output heads predicting tokens $t+2, t+3, \dots$
  from the last hidden state; EAGLE [13] trains a small autoregressive head on the target's
  features. Both need training, which is why they are not here. Verification is §14
  unchanged.
- **Memory tiers and disaggregation.** Evicted blocks spill to pinned CPU memory or
  SSD and can still be hit (LMCache [38], Mooncake [20], CacheBlend [37]); prefill and decode
  run on different machines with KV shipped between them over RDMA (DistServe [19], Splitwise
  [21]). Both are §6 plus a transport layer, and both exist because prefill is compute-bound
  while decode is memory-bound (eq. 12), so they want different hardware ratios.
- **Model-side KV reduction.** MQA [23] and GQA [24] share K/V heads across query heads
  (8× less KV in Llama 3); MLA [25] caches a low-rank latent instead of K and V;
  sliding-window layers [26] need only `window` slots and a ring-buffer block table. The
  engine changes are small once §2 is understood; the decisions are made at pretraining time
  and Module 13 (`modules/13_attn/README.md`) trains all of them.
- **Pipeline and expert parallelism.** Pipeline splits layers across GPUs and needs
  micro-batching to keep stages busy during decode [44]; expert parallelism places MoE
  experts on different GPUs with an all-to-all per layer (Module 9, `modules/09_moe/README.md`).
  Both matter past one node.
- **Async scheduling and the process architecture.** vLLM v1 [36] splits API server,
  scheduler and workers into processes connected by ZeroMQ so CPU work overlaps the GPU,
  and later versions can run the scheduler one step ahead of the model
  (`--async-scheduling`, opt-in) so Python overhead overlaps execution. `torch.compile` fuses the non-attention parts of the forward. These are what
  separate a research engine from a production one, and none of them changes a single
  output token.
- **Offloading and heterogeneous serving** (FlexGen [42], DeepSpeed-Inference [41]): running
  a model larger than GPU memory by streaming weights and cache from CPU and disk; the same
  roofline of eq. 12 with PCIe bandwidth in place of HBM.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 static_cache | 2 | | 2 |
| §2 paged_kv | 3 | 2 (c) | 5 |
| §3 model_runner | 3 | | 3 |
| §4 scheduler | 3 | 1 (b) | 4 |
| §4 sampler | 1 | | 1 |
| §5 preemption | 2 | | 2 |
| §6 prefix_cache | 4 | 1 (b) | 5 |
| §7 speculative | 3 | 1 (b) | 4 |
| §8 radix_tree (optional) | 3 | | 3 |
| §9 triton_kernel | 4 | 2 (b) | 6 |
| §10 cuda_graphs (optional) | 3 | | 3 |
| §11 fp8_kv (optional) | 2 | 1 (b) | 3 |
| §12 tensor_parallel (optional) | 2 | 1 (b) | 3 |
| §13 flash_prefill | 4 | | 4 |
| §14 rejection_sampling | 3 | 2 (b) | 5 |
| **Total** | **42** | **11** | **53** |

Core path (§1–§7, §9, §13, §14): 32 code points and 9 written points. Code points are
earned by the `-k` groups passing with `--engine skeleton`; full marks means
`python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py` is
green on a machine with two GPUs. Written points are earned by matching Appendix D within
rounding, or by a correct alternative derivation.

## Appendix D: answers to the written problems

<details><summary>Problem (paged_kv) part (c): KV pages at Llama-3-8B shapes</summary>

Eq. 1 with $L = 32$, $H_{kv} = 8$, $d_h = 128$, $s = 2$: $b_\text{tok} = 2 \cdot 32 \cdot 8 \cdot
128 \cdot 2 = 131{,}072$ B (128 KiB). A 16-token page is $16 \cdot 131{,}072 = 2{,}097{,}152$ B
(2 MiB). Weights: $2 N_p = 16.06$ GB. Available for the cache (eq. 4 with $A = 0$):
$0.9 \cdot 80 - 16.06 = 55.94$ GB, so $\lfloor 55.94 \times 10^9 / 2{,}097{,}152 \rfloor = 26{,}674$
pages, which is $26{,}674 \cdot 16 = 426{,}784$ tokens, or $426{,}784 / 131{,}072 = 3.26$
full 128k contexts: three concurrent full-length sequences (the fourth does not fit). For
the MHA version $H_{kv} = 32$ quadruples $b_\text{tok}$ to 524,288 B, a page is 8 MiB,
$6{,}668$ pages fit, 106,688 tokens, 0.81 of one 128k context: the MHA model could not serve
a single full-length request.

| | GQA (8 KV heads) | MHA (32 KV heads) |
|---|---|---|
| bytes / token | 131,072 (1.3 × 10⁵) | 524,288 (5.2 × 10⁵) |
| bytes / 16-token page | 2.1 × 10⁶ | 8.4 × 10⁶ |
| pages after weights (u = 0.9) | 27,000 | 6,700 |
| tokens of cache | 4.3 × 10⁵ | 1.1 × 10⁵ |
| full 128k sequences | 3.3 | 0.81 |

`gpu_memory_utilization` is the fraction $u$ of the card the engine may touch; every 0.1 of
it is 8 GB, about 3,800 pages or 61k tokens of context for this model, which is why raising it
is the first thing people do when "the KV cache is too small".

</details>

<details><summary>Problem (scheduler) part (b): static versus continuous batching</summary>

Static batching runs until the longest request finishes: 80 steps. The eight requests produce
$10 + 20 + \dots + 80 = 360$ tokens, so the rate is $360 / 80 = 4.5$ tokens per step and the
mean slot occupancy is $`360 / (8 \cdot 80) = 56\%`$. Continuous batching with a backlog refills
every slot the step after it empties, so every step carries 8 tokens: 8 tokens per step, a
ratio of $8 / 4.5 = 1.8\times$. Since by eq. 7 the step costs the same $t$ either way, the
ratio is the throughput gain; the gain is entirely the idle slots, which is why the
improvement depends on the *spread* of output lengths (identical lengths would give 1×) and
why Orca reported 36× against a naive baseline that also padded prompts.

</details>

<details><summary>Problem (prefix_cache) part (b): block alignment</summary>

Eq. 9: with $P = 16$, $\lfloor 1000 / 16 \rfloor \cdot 16 = 62 \cdot 16 = 992$ tokens of the
system prompt are reused and 8 are recomputed; with $P = 128$, $\lfloor 1000 / 128 \rfloor
\cdot 128 = 7 \cdot 128 = 896$ are reused and 104 recomputed. Turn two replays $1000 + 300 =
1300$ tokens; with $P = 16$, $\lfloor 1300 / 16 \rfloor \cdot 16 = 81 \cdot 16 = 1296$ hit and
only 4 tokens plus the new user turn are computed, because the answer's blocks were hashed as
they were decoded. A larger block size costs up to $P - 1$ tokens of recomputation per
request *and* up to $P - 1$ slots of fragmentation per sequence (eq. 3), which is why vLLM
and this module use 16 and SGLang's radix tree takes the hit rate of $P = 1$.

</details>

<details><summary>Problem (speculative) part (b): what an acceptance rate buys</summary>

Eq. 10 with $k = 4$: at $\alpha = 0.7$, $\mathbb{E}[\tau] = (1 - 0.7^5) / 0.3 = (1 - 0.168) /
0.3 = 2.8$ tokens per step; at $\alpha = 0.3$, $(1 - 0.3^5) / 0.7 = (1 - 0.0024) / 0.7 = 1.4$.
A verify step costing 1.1 decode steps gives speedups of $2.77 / 1.1 = 2.5\times$ and
$1.43 / 1.1 = 1.3\times$. Speculation stops paying when $\mathbb{E}[\tau] < 1.1$, i.e.
$1 + \alpha + \alpha^2 + \alpha^3 + \alpha^4 < 1.1$, which happens below $\alpha \approx 0.091$:
only a draft that is almost never right loses, and the loss is bounded by the 10 % verify
overhead, while the upside at high acceptance approaches $k + 1 = 5$. This asymmetry is why
engines turn n-gram speculation on by default for structured workloads.

</details>

<details><summary>Problem (triton_kernel) part (b): why decode at batch 1 is bandwidth-bound</summary>

Eq. 12 at $N_p = 8.03 \times 10^9$, $L = 32$, $T = 4096$, $H = 32$, $d_h = 128$:
$F_\text{tok} = 2 \cdot 8.03 \times 10^9 + 4 \cdot 32 \cdot 4096 \cdot 32 \cdot 128 =
16.06 \times 10^9 + 2.15 \times 10^9 = 18.2 \times 10^9$ FLOP. Bytes: weights $W = 16.06
\times 10^9$ plus the cache $`T\, b_\text{tok} = 4096 \cdot 131{,}072 = 0.54 \times 10^9`$, so
$16.6 \times 10^9$ B. Alone, the bytes take $16.6 \times 10^9 / 3.35 \times 10^{12} = 4.96$ ms
and the FLOPs $18.2 \times 10^9 / 989 \times 10^{12} = 18.4$ µs: a ratio of 270. The intensity
is $I(1) = 18.2 / 16.6 = 1.1$ FLOP/B against a ridge of $989 / 3.35 = 295$ FLOP/B.

| quantity | value |
|---|---|
| FLOPs per step at N = 1 | 1.8 × 10¹⁰ |
| bytes per step at N = 1 | 1.7 × 10¹⁰ |
| time for the bytes | 5.0 ms |
| time for the FLOPs | 0.018 ms |
| ratio (memory / compute) | 270 |
| intensity vs ridge | 1.1 vs 295 FLOP/B |

The asymptote of eq. 12 at this context is $`F_\text{tok} / (T\, b_\text{tok}) = 18.2 \times 10^9
/ 0.54 \times 10^9 = 34`$ FLOP/B, nine times below the ridge: no batch size makes the step
compute-bound, because every added sequence brings 0.54 GB of cache reads along with its 18
GFLOP. At $T = 512$ the asymptote is 243 FLOP/B, still under the ridge; only shorter contexts,
a smaller cache per token (GQA already gave 4× here; FP8 doubles the asymptote to 68 before scale bytes, 66 with them, Figure 3)
or a smaller $T$ can get decode to the compute roof, which is the quantitative reason the
field's attention variants (Module 13, `modules/13_attn/README.md`) are all cache-size variants.

</details>

<details><summary>Problem (fp8_kv) part (b): the cost of per-token scales</summary>

Eq. 13 at Llama-3-8B shapes: the fp8 payload is $2 \cdot 32 \cdot 8 \cdot 128 \cdot 1 = 65{,}536$
B per token and the fp32 scales add $2 \cdot 32 \cdot 8 \cdot 4 = 2{,}048$ B, so
$`b_\text{tok}^{\,\text{fp8}} = 67{,}584`$ B, a compression of $131{,}072 / 67{,}584 = 1.94\times$
against bf16; a per-tensor static scale stores one number per layer and tensor, so it reaches
$2.0\times$. The overhead is $`4 / d_h = 4 / 128 = 3.1\%`$ of the payload and depends only on the
head width: at $d_h = 64$ it is $`6.3\%`$ and the ratio drops to $1.88\times$. The engine's
`KVPool.bytes_per_token()` computes exactly these two terms, which is what
`test_fp8_pool_roundtrip_and_memory` compares against fp32.

</details>

<details><summary>Problem (tensor_parallel) part (b): the all-reduce tax</summary>

Eq. 14: $t_\text{comm} = 2 \cdot 80 \cdot 10$ µs $= 1.6$ ms per decode step, independent of
batch and of TP degree. Weights in bf16 are $2 \cdot 70.6 \times 10^9 = 141$ GB; at TP $= 8$
each rank reads $141 / 8 = 17.7$ GB per step, $17.7 \times 10^9 / 3.35 \times 10^{12} = 5.3$
ms, so communication is $`1.6 / (5.3 + 1.6) = 23\%`$ of the step. At TP $= 4$ each rank reads
35.3 GB in 10.5 ms and the share falls to $`1.6 / (10.5 + 1.6) = 13\%`$ (TP $= 2$ would need 70.6
GB per GPU and does not fit next to a cache on 80 GB). For rollout generation, where
throughput matters and latency per token does not, the rule is the smallest TP that fits the
weights and the cache you need, and more independent replicas; TP buys latency at a fixed
communication cost per layer, not throughput.

</details>

<details><summary>Problem (rejection_sampling) part (b): why rejection sampling is exact</summary>

Let $x$ be the draft, drawn from $q$. It is accepted with probability $\min(1, p(x)/q(x))$,
so $\Pr[\text{accept } x] = q(x) \min(1, p(x)/q(x)) = \min(p(x), q(x))$. Summing over $x$,
$\Pr[\text{accept}] = \sum_y \min(p(y), q(y))$ and $\Pr[\text{reject}] = 1 - \sum_y
\min(p(y), q(y)) = \sum_y \big(p(y) - \min(p(y), q(y))\big) = \sum_y (p(y) - q(y))^+$, using
$\sum_y p(y) = 1$. On rejection the output is drawn from the residual $r(x) = (p(x) -
q(x))^+ / \sum_y (p(y) - q(y))^+$, so

```math
\Pr[\text{output} = x] = \min(p(x), q(x)) + \sum_y (p(y) - q(y))^+ \cdot
\frac{(p(x) - q(x))^+}{\sum_y (p(y) - q(y))^+} = \min(p(x), q(x)) + (p(x) - q(x))^+ = p(x),
```

because $\min(a, b) + (a - b)^+ = a$ for any $a, b$. That is eq. 15, and nothing about $q$
was used beyond its being a distribution, which is why any draft works.

Deterministic draft, $q = \delta_y$: the draft is always $y$, accepted with probability
$\min(1, p(y)/1) = p(y)$. The residual is $(p - \delta_y)^+$, which is $p$ with the mass at $y$
removed, normalised by $\sum_{x \ne y} p(x) = 1 - p(y)$. For $x \ne y$,
$\Pr[\text{output} = x] = (1 - p(y)) \cdot p(x) / (1 - p(y)) = p(x)$; for $x = y$ it is
$p(y) + 0 = p(y)$. The output is again exactly $p$, which is what
`test_rejection_sampling_preserves_target_distribution` checks in its point-mass case.

</details>

## References

1. W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, I. Stoica. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023. https://arxiv.org/abs/2309.06180
2. G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, B.-G. Chun. *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI 2022. https://www.usenix.org/conference/osdi22/presentation/yu
3. L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, Y. Sheng. *SGLang: Efficient Execution of Structured Language Model Programs.* NeurIPS 2024. https://arxiv.org/abs/2312.07104
4. Y. Leviathan, M. Kalman, Y. Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023. https://arxiv.org/abs/2211.17192
5. C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, J. Jumper. *Accelerating Large Language Model Decoding with Speculative Sampling.* arXiv:2302.01318, 2023. https://arxiv.org/abs/2302.01318
6. T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022. https://arxiv.org/abs/2205.14135
7. T. Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* ICLR 2024. https://arxiv.org/abs/2307.08691
8. T. Dao, D. Haziza, F. Massa, G. Sizov. *Flash-Decoding for Long-Context Inference.* Stanford CRFM / PyTorch blog, 2023. https://crfm.stanford.edu/2023/10/12/flashdecoding.html
9. M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper, B. Catanzaro. *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism.* arXiv:1909.08053, 2019. https://arxiv.org/abs/1909.08053
10. A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. Gulavani, A. Tumanov, R. Ramjee. *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.* OSDI 2024. https://arxiv.org/abs/2403.02310
11. Llama Team, Meta. *The Llama 3 Herd of Models.* arXiv:2407.21783, 2024. https://arxiv.org/abs/2407.21783
12. T. Cai, Y. Li, Z. Geng, H. Peng, J. D. Lee, D. Chen, T. Dao. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads.* ICML 2024. https://arxiv.org/abs/2401.10774
13. Y. Li, F. Wei, C. Zhang, H. Zhang. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty.* ICML 2024. https://arxiv.org/abs/2401.15077
14. Y. Li, F. Wei, C. Zhang, H. Zhang. *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees.* EMNLP 2024. https://arxiv.org/abs/2406.16858
15. X. Miao, G. Oliaro, Z. Zhang, X. Cheng, Z. Wang, Z. Zhang, R. Y. Y. Wong, A. Zhu, L. Yang, X. Shi, C. Shi, Z. Chen, D. Arfeen, R. Abhyankar, Z. Jia. *SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification.* ASPLOS 2024. https://arxiv.org/abs/2305.09781
16. P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey, R. Grisenthwaite, S. Ha, A. Heinecke, P. Judd, J. Kamalu, N. Mellempudi, S. Oberman, M. Shoeybi, M. Siu, H. Wu. *FP8 Formats for Deep Learning.* arXiv:2209.05433, 2022. https://arxiv.org/abs/2209.05433
17. S. Williams, A. Waterman, D. Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures.* Communications of the ACM 52(4), 2009. https://doi.org/10.1145/1498765.1498785
18. P. Tillet, H. T. Kung, D. Cox. *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations.* MAPL 2019. https://doi.org/10.1145/3315508.3329973
19. Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, H. Zhang. *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving.* OSDI 2024. https://arxiv.org/abs/2401.09670
20. R. Qin, Z. Li, W. He, M. Zhang, Y. Wu, W. Zheng, X. Xu. *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving.* FAST 2025. https://arxiv.org/abs/2407.00079
21. P. Patel, E. Choukse, C. Zhang, A. Shah, Í. Goiri, S. Maleki, R. Bianchini. *Splitwise: Efficient Generative LLM Inference Using Phase Splitting.* ISCA 2024. https://arxiv.org/abs/2311.18677
22. R. Pope, S. Douglas, A. Chowdhery, J. Devlin, J. Bradbury, A. Levskaya, J. Heek, K. Xiao, S. Agrawal, J. Dean. *Efficiently Scaling Transformer Inference.* MLSys 2023. https://arxiv.org/abs/2211.05102
23. N. Shazeer. *Fast Transformer Decoding: One Write-Head is All You Need.* arXiv:1911.02150, 2019. https://arxiv.org/abs/1911.02150
24. J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, S. Sanghai. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP 2023. https://arxiv.org/abs/2305.13245
25. DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* arXiv:2405.04434, 2024. https://arxiv.org/abs/2405.04434
26. A. Q. Jiang et al. *Mistral 7B.* arXiv:2310.06825, 2023. https://arxiv.org/abs/2310.06825
27. J. Juravsky, B. Brown, R. Ehrlich, D. Y. Fu, C. Ré, A. Mirhoseini. *Hydragen: High-Throughput LLM Inference with Shared Prefixes.* arXiv:2402.05099, 2024. https://arxiv.org/abs/2402.05099
28. Z. Liu, J. Yuan, H. Jin, S. Zhong, Z. Xu, V. Braverman, B. Chen, X. Hu. *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.* ICML 2024. https://arxiv.org/abs/2402.02750
29. C. Hooper, S. Kim, H. Mohammadzadeh, M. W. Mahoney, Y. S. Shao, K. Keutzer, A. Gholami. *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization.* NeurIPS 2024. https://arxiv.org/abs/2401.18079
30. B. T. Willard, R. Louf. *Efficient Guided Generation for Large Language Models.* arXiv:2307.09702, 2023. https://arxiv.org/abs/2307.09702
31. Y. Dong, C. F. Ruan, Y. Cai, R. Lai, Z. Xu, Y. Zhao, T. Chen. *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models.* MLSys 2025. https://arxiv.org/abs/2411.15100
32. Z. Ye, L. Chen, R. Lai, W. Lin, Y. Zhang, S. Wang, T. Chen, B. Kasikci, V. Grover, A. Krishnamurthy, L. Ceze. *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving.* MLSys 2025. https://arxiv.org/abs/2501.01005
33. NVIDIA. *TensorRT-LLM.* GitHub repository, 2023–. https://github.com/NVIDIA/TensorRT-LLM
34. InternLM Team. *LMDeploy: A Toolkit for Compressing, Deploying, and Serving LLMs.* GitHub repository, 2023–. https://github.com/InternLM/lmdeploy
35. GeeeekExplorer. *Nano-vLLM: A Lightweight vLLM Implementation Built from Scratch.* GitHub repository, 2025. https://github.com/GeeeekExplorer/nano-vllm
36. vLLM Team. *vLLM V1: A Major Upgrade to vLLM's Core Architecture.* Blog post, January 2025. https://vllm.ai/blog/2025-01-27-v1-alpha-release
37. J. Yao, H. Li, Y. Liu, S. Ray, Y. Cheng, Q. Zhang, K. Du, S. Lu, J. Jiang. *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion.* EuroSys 2025. https://arxiv.org/abs/2405.16444
38. LMCache Team. *LMCache: A KV Cache Management Layer for Scalable LLM Inference.* GitHub repository, 2024–. https://github.com/LMCache/LMCache
39. M. Milakov, N. Gimelshein. *Online Normalizer Calculation for Softmax.* arXiv:1805.02867, 2018. https://arxiv.org/abs/1805.02867
40. M. N. Rabe, C. Staats. *Self-attention Does Not Need O(n²) Memory.* arXiv:2112.05682, 2021. https://arxiv.org/abs/2112.05682
41. R. Y. Aminabadi, S. Rajbhandari, M. Zhang, A. A. Awan, C. Li, D. Li, E. Zheng, J. Rasley, S. Smith, O. Ruwase, Y. He. *DeepSpeed Inference: Enabling Efficient Inference of Transformer Models at Unprecedented Scale.* SC 2022. https://arxiv.org/abs/2207.00032
42. Y. Sheng, L. Zheng, B. Yuan, Z. Li, M. Ryabinin, D. Y. Fu, Z. Xie, B. Chen, C. Barrett, J. E. Gonzalez, P. Liang, C. Ré, I. Stoica, C. Zhang. *FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU.* ICML 2023. https://arxiv.org/abs/2303.06865
43. M. Stern, N. Shazeer, J. Uszkoreit. *Blockwise Parallel Decoding for Deep Autoregressive Models.* NeurIPS 2018. https://arxiv.org/abs/1811.03115
44. D. Narayanan, M. Shoeybi, J. Casper, P. LeGresley, M. Patwary, V. Korthikanti, D. Vainbrand, P. Kashinkunti, J. Bernauer, B. Catanzaro, A. Phanishayee, M. Zaharia. *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM.* SC 2021. https://arxiv.org/abs/2104.04473
