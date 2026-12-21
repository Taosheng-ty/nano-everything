# Module 1: Build an LLM Serving Engine

*Part of [nano-everything](../../README.md), module 1. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You trained the base Transformer and wrote a `decode` loop. This handout turns that loop
into a miniature vLLM / SGLang on top of your own `nano_everything/core/modules.py`, one tested
step at a time.

---

## 0. Why a researcher should build this

Your `decode` in `modules.py` re-runs the full forward over every token at every step.
It is correct and it is roughly 100× too slow to be useful. Everything that closes
that gap is a small number of ideas, and every one of them leaks into research:

| Engine idea | Where it shows up in your experiments |
|---|---|
| KV cache, paged memory | why rollout memory is dominated by KV, not weights; what `gpu_memory_utilization` actually buys |
| Prefix caching | the cost of multi-turn and tree-structured rollouts; why block size matters for hit rate |
| Continuous batching, chunked prefill | why throughput numbers look the way they do; why one long prompt stalls a batch |
| Preemption | what happens when the rollout pool is oversubscribed, and why it is still exact |
| Speculative decoding | why a cache needs rollback; where acceptance rate comes from |
| Fused kernels, CUDA graphs | why decode is memory-bound and launch-bound, not FLOP-bound |
| FP8 KV | where trainer-vs-inference logprob mismatch can come from |
| Tensor parallel | what gets all-reduced, and why TP is a per-layer latency tax |

The deliverable is **exactness**. Every feature must reproduce the naive uncached loop
bit-for-bit (FP8 excepted), and the test suite enforces that. The engines you use in
production are held to the same bar, which is why they are hard to write and worth
understanding.

**The recommended path.** Not every section is equally important. Do these fully, in
order: §1–§7 (the engine), §9 (why decode is memory-bound), §13 (the kernel every
engine actually runs), §14 (why speculative decoding is legitimate for sampled
rollouts). Sections marked *optional* (§8, §10, §11, §12) are each one idea you can
absorb from the text and a source file; the reference implementation and tests are
there if you want them. Appendix A maps every piece onto vLLM v1 and SGLang and marks
the two places where this module deliberately diverges from them; Appendix C lists what
is left out entirely.

**What you will not build.** A production sampler, structured output, multi-node,
disaggregated prefill/decode, pipeline or expert parallelism, or an HTTP server. Those
are engineering with no new idea in them, or need a model this repo does not have.

---

## 1. Setup

Files (everything lives in this repo):

```
nano_everything/engine/skeleton.py   ← you implement this (docstrings are the spec)
nano_everything/engine/reference.py  ← full solution; peek only after a section passes
modules/01_engine/test_engine.py              ← the grader, one test group per section
modules/01_engine/README.md           ← this handout
test_with_impl.py                 ← chooses which modules/engine files the tests see
```

Run the grader for one section at a time, against your own model code:

```bash
# your modules.py as the model, your engine/skeleton.py as the engine
python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k "static_cache"

# sanity check that the tests themselves pass with the reference engine
python test_with_impl.py mine --engine reference modules/01_engine/test_engine.py
```

Tiny model used by every test: vocab 97, context 64, d_model 32, 2 layers, 4 heads,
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

**Workflow.** Read the section, read the docstrings of the functions it names in
`engine/skeleton.py`, implement, run the `-k` filter shown, repeat. Each section ends
with a *Notice* paragraph. That is the part a researcher should take away.

---

# Part 1 — Algorithms (pure PyTorch)

## §1 From `torch.cat` to a cursor

**Background.** The reference KV cache in `modules_reference.py` appends with
`torch.cat` on every step. That copies the entire cache per layer per token, allocates
a new tensor each time, and gives every step a different shape, which rules out CUDA
graphs later. Every engine instead allocates once and writes into a slot.

**Spec.** `StaticLayerKVCache(batch, heads, max_len, d_head)` owns `k, v` of shape
`(B, H, max_len, d)` and an integer cursor `seq_len`. `update(k_new, v_new)` writes in
place at `[seq_len, seq_len + T_new)`, advances the cursor, and returns *views* of the
valid prefix. `rollback(n)` moves the cursor back. `reset()` zeroes it. Overflow raises.
`StaticKVCache` holds one per layer and is a drop-in for `KVCache`.

> **Problem (static_cache): 2 points**
>
> Implement `StaticLayerKVCache.update / rollback / reset` and
> `StaticKVCache.reset / rollback`.
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k static_cache
> ```
> The drop-in test is skipped for `modules.py` (no `kv_cache` argument) and runs when you
> pass `reference` as the model.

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
PagedAttention borrows virtual memory from operating systems. K/V live in a global
**pool** carved into fixed-size **blocks** of `block_size` tokens. Each sequence has a
**block table**, a list of physical block ids for its logical blocks 0, 1, 2, .... A
token at logical position `p` lives in physical **slot**
`block_table[p // block_size] * block_size + p % block_size`. Blocks are allocated on
demand, so waste is under one block per sequence, and (§6) blocks can be shared.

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
  `free_queue` (its hash and token ids stay: idle but still cached). `_touch(blk)`: the
  reverse, take an idle cached block back into use (§6).
- `trim(seq)`: pop blocks past `blocks_needed(num_tokens)` tail first through
  `_free_block`; a no-op when the table already fits. §7 calls it after a rollback.
- `cache_full_blocks(seq)`: a no-op until §6.

> **Problem (paged_kv): 3 points**
>
> Implement `KVPool.write / gather` and the `BlockManager` methods above.
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k "pool_write or block_manager_allocate or block_manager_trim"
> ```

**Notice.** Why reverse order in `free`? The free queue *is* the LRU list. Freeing the
tail block first makes it the oldest idle block, so when memory is tight the deepest
part of a dead sequence is evicted before its prefix, which is what a later request
sharing that prefix wants.

**Where `num_blocks` comes from.** This module takes `num_blocks` as a free parameter
(`EngineConfig.num_blocks = 256`). No serving engine does. vLLM runs one dummy forward at
the maximum batch during start-up, measures peak activation memory, and derives
`num_gpu_blocks` from what is left: `free GPU memory × gpu_memory_utilization`, minus
weights and that peak, divided by the bytes per block
(`v1/worker/gpu_worker.py::determine_available_memory`,
`v1/core/kv_cache_utils.py::get_kv_cache_config`). SGLang does the same from
`mem_fraction_static`. The block count is an *output* of memory profiling, which is why
`gpu_memory_utilization` is the knob users touch and why "how big is my KV pool" has no
answer independent of the model, the batch limits and the GPU. Appendix A lists pool
sizing as OMITTED here; Appendix B has it as an exercise.

---

## §3 The model runner: one flat forward over paged KV

**Background.** Padded `(B, T)` batches are how training works. Serving flattens
instead: every scheduled token of every sequence goes into one `(T_total,)` tensor, with
side tensors saying which sequence each token belongs to, its absolute position, and
which slot its K/V should land in. This is what lets a prefill chunk of one request and
a single decode token of another share a forward pass.

**Spec.** `ModelRunner.build_inputs(batch)` returns `tokens`, `positions`,
`slot_mapping`, all `(T_total,)`, for a `ScheduledBatch` (`seqs`, `num_scheduled`): the
scheduled tokens of `seqs[i]` are
`seq.token_ids[num_computed : num_computed + num_scheduled[i]]` at positions starting
from `num_computed_tokens`.

`_forward_flat(inp, batch, meta)` is the forward (`meta` is the fused-kernel metadata
of Part 2; `None` here): embed; per layer `ln1`, project, split
heads to `(T, H, d)`, RoPE on q and k with the absolute `positions` (your RoPE expects
`(..., seq, d)` with the sequence axis second to last, so transpose heads to the front
and back), **write k/v to the pool before attention**, attention, merge heads,
`output_proj`, residual, `ffn(ln2(x))`, residual; finally `ln_final`, `lm_head`. Return
`(T_total, V)`.

`_attn_naive(layer, q, batch)`: for each sequence, `gather` its K/V for
`context_len = num_computed + num_scheduled`, build the rectangular causal mask
`(n, context_len) = tril(diagonal=num_computed)`, do scaled dot-product attention. A
Python loop over sequences is the intended implementation; speed is Part 2's job.

> **Problem (model_runner): 3 points**
>
> Implement `build_inputs`, `_attn_naive`, `_forward_flat`.
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k runner
> ```

**Notice.** Writing new K/V into the pool *before* attention and then gathering
everything back, including the tokens just written, is what makes prefill and decode
the same code path. There is no "first step" special case anywhere in the engine.

Also notice what the mask is. Query `i` of this chunk sits at absolute position
`num_computed + i` and may see keys `0 .. num_computed + i`. The familiar square `tril`
is the special case `num_computed = 0`.

---

## §4 The scheduler: continuous batching and chunked prefill

**Background.** Static batching runs a fixed set of requests to completion; the batch
shrinks as sequences finish and the GPU idles. **Continuous batching** (Orca, 2022)
re-forms the batch every step: finished sequences leave, waiting ones join. vLLM's v1
scheduler goes one step further and has no prefill/decode phases at all. Each step has
a **token budget**; running sequences take what they need (1 token in decode, more while
their prompt is still being computed); leftover budget admits waiting requests. A prompt
longer than the remaining budget is simply computed across several steps: that is
**chunked prefill**, and it is not a feature, it is a consequence of the budget.

**Spec.** `Scheduler.schedule()` builds a `ScheduledBatch`:

1. Running sequences first, in order. `n = min(num_tokens - num_computed, budget)`.
   Ensure the block table covers the new positions with `append_slots` (preemption when it
   cannot is §5; for now assume it can). Record `(seq, n)`, deduct budget.
2. Admit waiting sequences FIFO while `len(running) < max_num_seqs` and budget remains:
   `allocate`, mark RUNNING, `n = min(remaining prompt, budget)`. Stop at the first
   sequence that `can_allocate` rejects (head-of-line blocking, like vLLM).

`Scheduler.postprocess(batch, logits)` with `logits[i]: (num_scheduled[i], V)`:
`num_computed += n`; `cache_full_blocks`; if `num_computed < num_tokens` the prompt is
still incomplete, no token; else sample from the last row, append, and finish through
`_finish(seq, reason)`, which sets `seq.finish_reason` to `"eos"` (the new token is
`eos_id`), `"length"` (`len(output_ids) >= max_new_tokens`) or `"max_model_len"`
(`num_tokens >= max_model_len`, the RoPE table is exhausted) and frees the blocks. The
grader reads `finish_reason == "eos"`. Return the sequences that finished.

> **Problem (scheduler): 3 points**
>
> Implement `schedule` and `postprocess` (`_new_tokens` without drafts is one line:
> `[self.sample(lg[-1], ...)]`).
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py \
>     -k "single_request or mixed_lengths or eos_and or requests_join or max_num_seqs or token_budget or chunked"
> ```
> `test_single_request_matches_uncached` through
> `test_chunked_prefill_coexists_with_decode` should pass. The chunked-prefill tests
> need no extra code: they check that the budget logic already does the right thing.

**The sampler.** `Scheduler.target_probs(logits, params)` turns `(..., V)` logits into
the sampling distribution, in this order: divide by `temperature`, softmax, top-p
nucleus, renormalise. The nucleus is *inclusive*: sort descending, and drop a token only
if the cumulative mass *before* it already reaches `top_p`, so the token that crosses the
threshold is kept. On `log([0.5, 0.3, 0.2])` with `top_p=0.6` that is `[0.625, 0.375, 0]`.
Temperature goes first because it reshapes which tokens fall inside the nucleus: at
`temperature=0.5` the same logits give `[1, 0, 0]`. `sample(logits, params)` is `argmax`
when `temperature <= 0`, else `multinomial` over `target_probs`. §14 reuses
`target_probs` on a `(k+1, V)` batch of rows, so keep it shape-agnostic.

> **Problem (sampler): 1 point**
>
> Implement `target_probs` and `sample`.
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k "sampling_with or target_probs"
> ```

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
them to CPU or simply drops them and **recomputes** later. vLLM v0 offered both; v1
dropped swapping and recomputes, full stop: prefill is cheap relative to the memory it
frees, and with prefix caching (§6) the victim often gets most of its blocks back on
readmission anyway.

**Spec.** In `schedule`, step 1, when `can_append_slots` is false, `_preempt(running[-1])`
and retry; if the victim was the current sequence, skip it this step. `_preempt(seq)`:
remove from `running`, `free` blocks, drop any draft tokens, set
`num_computed_tokens = num_cached_tokens = 0`, mark WAITING, `seq.num_preemptions += 1`
and `scheduler.num_preemptions += 1` (the engine copies the latter into
`stats.num_preemptions`; both are graded), and push to the **front** of `waiting`
(`appendleft`) so it is readmitted before requests that have never run. Its generated
tokens stay in `token_ids`; on readmission they are recomputed as if they were prompt,
which is why `can_allocate` counts all of `num_tokens`, not just the prompt.

> **Problem (preemption): 2 points**
>
> Implement `_preempt` and the retry loop in `schedule`.
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k preemption
> ```

**Notice.** `test_preemption_under_memory_pressure_is_exact` runs four requests in a
7-block pool and demands outputs identical to the uncached oracle;
`test_preemption_puts_victim_at_front_of_waiting` pins the bookkeeping. Preemption is a pure
scheduling event. Nothing about the math changes. When a rollout job under memory
pressure produces different samples, it is not preemption; look at batch-composition
numerics or sampling seeds instead.

---

## §6 Prefix caching across requests

**Background.** K and V for a token depend only on the tokens before it and the
weights. RoPE is baked into cached K and position is implied by the prefix, so two
requests sharing a prefix produce identical K/V for it. Sampling parameters do not
matter. Therefore KV for a prefix is a pure function of the token ids, and full blocks
can be looked up by **content**.

vLLM keys each full block by a **chained hash**: `hash(parent_hash, block_tokens)`.
Chaining is essential: the same 16 tokens after a different prefix have different K/V.
Note that the lookup alone does not expose a per-block hash, because `allocate` stops at
the first miss; what breaks is the *store*: two copies of the same block after different
prefixes would fight over one `cached` key, and the later one would be served for the
earlier prefix (`test_same_block_after_different_prefix_does_not_hit`).
A global dict maps hash → block. Refcounts protect blocks in use. Blocks whose refcount
drops to zero are *not* deleted; they sit in the free queue, still cached, and are
evicted LRU only when memory is needed. Blocks filled during decode get hashed too, so
turn two of a chat hits on turn one's answer.

**Spec.** `compute_block_hash(parent_hash, token_ids, salt)`.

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

> **Problem (prefix_cache): 4 points**
>
> Implement `compute_block_hash`, the caching path of `allocate`, `_touch`,
> `cache_full_blocks`, and eviction in `_alloc_block`.
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py \
>     -k "shared_prefix or identical_prompt or decode_outputs or chained_hash or same_block or lru_eviction or caching_disabled"
> ```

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

**Background.** Decode is memory-bound: a forward over 1 token or 5 tokens costs almost
the same, because the time goes into reading weights and KV. Speculative decoding
exploits this. A cheap **draft** proposes `k` tokens; the target model verifies all of
them in one forward; the accepted prefix plus one **bonus** token from the first
mismatch position are kept. The cheapest draft of all is vLLM's `ngram` method: find the
last `n` tokens earlier in the sequence and propose whatever followed them.

Verification needs the cache to **roll back**: K/V for rejected drafts were written into
the pool and the block table may have grown. The cursor design from §1 and `trim` from
§2 make this cheap.

**Spec.** `NgramProposer(n, k).propose(token_ids)`: most recent earlier occurrence of the
last `n` tokens; return the up-to-`k` tokens that followed, or `[]`.

In `schedule`, step 1, for a sequence in decode (`is_decode`) with greedy sampling and a
proposer: propose, cap so the drafts plus one bonus token fit in both the RoPE table and
`max_new_tokens` (`room = min(max_model_len - 1 - num_tokens, max_new_tokens - 1 -
len(output_ids))`), append drafts to `token_ids`, set `num_draft_tokens`, schedule
`n = 1 + drafts`. **Budget rule:** those `1 + drafts` tokens count against
`max_tokens_per_step` like any other. If they do not fit in what is left, drop the drafts
again (`token_ids`, `num_draft_tokens`) and schedule a plain one-token decode; never
schedule a draft prefix (`test_speculative_draft_budget_rule`: at `max_tokens_per_step=2`
with 3-token proposals every proposal is dropped and the output is still exact).

In `postprocess`, when `num_draft_tokens > 0`: row `j` of the logits predicts the token
at `base + j` where `base = num_tokens - k` is the first draft. Accept while
`argmax(row_j) == draft_j`. Truncate `token_ids` to `base + accepted`, set
`num_computed_tokens = base + accepted`, `seq.num_accepted_drafts += accepted` (graded),
`trim` the block table, then append the bonus token `argmax(row_accepted)`. If an
accepted draft is `eos`, stop there.

> **Problem (speculative): 3 points**
>
> Implement `NgramProposer.propose`, the draft logic in `schedule`, and verification in
> `postprocess`.
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k "ngram or speculative"
> ```

**Notice.** `test_speculative_greedy_is_exact_and_accepts_drafts` requires both
*exactness* and *fewer steps than tokens*. Greedy verification is trivially exact. For
sampling you need rejection sampling (Leviathan et al. 2023; Chen et al. 2023) to keep
the output distribution identical; that is §14. The acceptance rate is a property of the *data*: periodic or templated text
accepts a lot, free-form text accepts little. That is why n-gram speculation helps RL
rollouts on structured tasks (code, tool calls) more than on open-ended chat.

---

## §8 (optional) The radix tree: SGLang's prefix index

**Background.** vLLM indexes prefixes with a hash table at block granularity. SGLang's
RadixAttention indexes at token granularity with a **radix tree** (compressed trie).
Nodes hold runs of tokens with their KV slots; lookup is a longest-prefix walk;
insertion splits a node when a new sequence diverges mid-node; eviction removes
least-recently-used **leaves** only, so an interior node that other paths depend on is
never cut out from under them; a `lock_ref` on the path pins what running requests use.
The tree also drives SGLang's cache-aware scheduling: waiting requests are sorted by
longest match so those sharing prefixes run together.

This section is standalone (the engine keeps the hash table). Implementing both makes
the trade-off concrete.

**Spec.** `RadixCache.match_prefix(ids) → (slots, last_node)`, `insert(ids, slots) → int`
(number of leading tokens already present), `inc_lock / dec_lock` (walk to the root),
`evict(num_tokens, free_fn)` (LRU leaves via a heap on `last_access`; a parent that
becomes a leaf is pushed too), plus the `_split` and `_common_prefix` helpers.

> **Problem (radix_tree): 3 points**
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k radix
> ```

**Notice.** `test_radix_evicts_lru_leaves_only_and_respects_locks`: the insert of
`[1,2,7,8]` after `[1,2,3,4]` stores only 2 new slots, not 4. In SGLang the caller frees
the duplicate KV it just computed. Compare with the hash design, where a block that
duplicates a cached one simply overwrites the dict entry and both copies live until
evicted. Token granularity buys hit rate; it costs tree maintenance and makes paged
attention kernels harder, which is why SGLang added a `page_size` later. Neither design
is "right"; they sit at different points on the same curve.

---

# Part 2 — Performance (CUDA)

Everything in Part 1 is slow and exact. Part 2 keeps it exact and makes it fast, one
bottleneck at a time. The tests in this part skip without a GPU; §12 needs two.

## §9 A fused paged-attention kernel for decode

**Background.** `_attn_naive` gathers K/V into a contiguous tensor (a copy of the whole
context per layer per step), materialises a score matrix, and loops over sequences in
Python. A decode step with batch 64 and context 8k reads 8k × 64 rows of K and V per
layer, and *that read is the whole cost*: decode attention is memory-bound. The
PagedAttention kernel reads K/V straight from the blocks through the block table, keeps
an **online softmax** (running max, running sum, accumulator) so no score matrix exists,
and does the whole thing in one launch for all sequences and heads.

**Spec.** `_paged_decode_attn_kernel`: one Triton program per `(sequence, head)`. Load
the query `(D,)`; loop over the sequence's blocks; for each, load the `(BLOCK_SIZE, D)`
K and V tiles via the block table, compute scores, mask rows past `context_len` with
`-inf`, update `m, l, acc` with the online-softmax recurrence, finish with `acc / l`.
`paged_decode_attention(q, k_cache, v_cache, block_tables, context_lens)` is the launcher;
`_attn_triton` plugs it into the runner for decode-only batches (`batch.is_decode_only`).

> **Problem (triton_kernel): 4 points**
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k "triton_decode or triton_backend"
> ```
> `test_triton_decode_kernel_matches_naive` checks sequences whose contexts end at every
> interesting place: 1, a block boundary, mid-block, one short of a boundary.

**Notice.** The online-softmax recurrence,
`m' = max(m, max(s)); l' = l·e^{m−m'} + Σe^{s−m'}; acc' = acc·e^{m−m'} + Σe^{s−m'} v`,
is the same one FlashAttention uses for prefill. The decode kernel is the degenerate
case with one query row, and the thing that makes it fast is not clever math but *not
copying*: K/V are read exactly once, from where they already are. On a real GPU this
kernel is still too simple (one program per sequence-head cannot fill an H200 when the
batch is small; FlashDecoding splits the context across programs and reduces), but the
structure is identical. §13 lifts this kernel to many queries.

---

## §10 (optional) CUDA graphs for the decode step

**Background.** A decode step on a small model launches hundreds of tiny kernels, and
the CPU-side launch overhead (tens of microseconds each) exceeds the GPU time. A CUDA
graph records the whole sequence of launches once and replays it with a single call,
but it requires **fixed shapes and fixed addresses**: every input tensor must be the same
buffer every time. This is why §1 replaced `torch.cat` with pre-allocated storage, why
§2 has a scratch block, and why vLLM pads decode batches to a few bucket sizes.

What you capture here is the **whole** decode step per bucket, attention kernel included.
That is the vLLM v0 picture, and what SGLang's `CudaGraphRunner` does for decode. vLLM v1
defaults to **piecewise** CUDA graphs: `torch.compile` splits the model at every
attention call, everything between attention calls is captured and replayed, and
attention itself runs eagerly so the backend can take variable block tables and context
lengths without a fixed-shape contract. Full-step capture is opt-in there
(`cudagraph_mode=FULL`). It works in this module because §9's kernel reads
`block_tables` and `context_lens` from static buffers of fixed shape, which is exactly
the contract the full mode has to enforce. The idea (fixed addresses, fixed shapes,
replay) is the same; the boundary of what is graphed is the divergence, and Appendix A
records it.

**Spec.** `ModelRunner.capture_graphs()`: for each batch size in
`cfg.cuda_graph_batch_sizes` allocate static `tokens, positions, slot_mapping (N,)`,
`block_tables (N, max_blocks)`, `context_lens (N,)`; warm up (Triton compiles lazily)
on a side stream; capture `_forward_flat` inside `torch.cuda.graph`. Padding rows use
token 0 at position 0, write to the scratch block, and attend over context 1 of it.
`_run_graph(batch)`: pick the smallest captured size ≥ N (eager fallback if none), copy
real inputs into the static buffers, pad the rest, `replay()`, return `logits[:N]`.

> **Problem (cuda_graphs): 3 points**
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k cuda_graph
> ```

**Notice.** Time one decode step of the tiny test model with and without graphs
(`torch.cuda.synchronize()` around 100 steps). On a 2-layer model the graph wins by
several ×, because the model is pure launch overhead. On a 70B model the win is a few
percent at large batch and large at batch 1. This is the shape of every "CUDA graph
speedup" number you will read: it measures how launch-bound the baseline was.

---

## §11 (optional) FP8 KV cache

**Background.** KV memory per token is `2 · L · H · d · bytes`. Halving `bytes` doubles
the batch that fits, and decode throughput scales with batch. `float8_e4m3fn` has 3
mantissa bits and range ±448, so a scale factor is required. Serving engines default to
a **per-tensor static** scale: vLLM's `--kv-cache-dtype fp8` (and TensorRT-LLM's and
SGLang's) uses one `k_scale` and one `v_scale` per layer, calibrated offline and loaded
from the checkpoint or left at 1.0, so the attention kernel dequantises with a scalar
multiply. What you implement is **per-token, per-head dynamic** scaling, a fresh
`amax / 448` at write time, the online scheme LMDeploy uses for its quantised KV cache
and a common research setting, not the serving default. The trade-off: no calibration
pass and a scale that is exact for each token, against an extra scale read per token
(and per head) next to every K/V tile in the kernel, plus a `(L, num_slots, H)` scale
tensor in the pool. Appendix A marks this as the module's second divergence.

**Spec.** `KVPool(..., kv_dtype=torch.float8_e4m3fn)` allocates `k, v` in fp8 and
`k_scale, v_scale: (L, num_slots, H)` in fp32. `_quantize(x)`: per `(token, head)`
`scale = amax / 448`, return `(x / scale).to(fp8), scale`. `write` stores both;
`gather` returns `fp8.float() * scale` in the model dtype. The naive attention path then
works unchanged.

> **Problem (fp8_kv): 2 points**
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k fp8
> ```
> This is the one section where the oracle is *closeness*, not equality.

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
splits every layer across `tp` ranks. Attention splits by **heads**: rank `r` holds heads
`[r·H/tp, (r+1)·H/tp)`, so `q/k/v_proj` keep a slice of their output rows
(column-parallel) and `output_proj` keeps the matching input columns (row-parallel).
The FFN splits `d_ff` the same way: `w1, w3` by rows, `w2` by columns. After
`output_proj` and after `w2` each rank holds a partial sum; one **all-reduce** per
sub-layer completes it. Embeddings, norms and `lm_head` are replicated here (real
engines shard the vocabulary too). The KV cache is naturally sharded: each rank caches
only its heads.

**Spec.** `shard_model_for_tp(model, rank, world_size)` returns a deep copy holding this
rank's slices with `attn.num_heads` updated. `ModelRunner._all_reduce` (already written)
is called after `output_proj` and after the FFN when `cfg.tp_group` is set; the
`LLMEngine` sizes the pool from the sharded model's heads automatically.

> **Problem (tensor_parallel): 2 points**
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k tensor_parallel
> ```
> The test spawns two NCCL processes, runs the engine on the sharded model, and compares
> with the unsharded model on one GPU.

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
FlashAttention (Dao et al. 2022) is the §9 recurrence lifted from a vector to a matrix:
a tile of `BLOCK_M` queries walks the key blocks, keeps per-row running max, sum and
accumulator, and never writes the score matrix to memory. The IO-awareness is the whole
trick: K/V are read once per query tile, scores live in registers.

**Spec.** `_paged_prefill_attn_kernel`: one program per `(sequence, query tile, head)`.
Queries `q[q_start + tile]` sit at absolute positions `past + m`. Visit only the KV
blocks some query in the tile can see (`k_end = past + min(n_q, tile_end)`). Per block,
load `(BLOCK_N, D_PAD)` K and V tiles through the block table; rows past `block_size`
and columns past `d_head` are masked padding so `tl.dot` gets its 16-aligned shapes.
Scores with `tl.dot(q, kᵀ)`, mask `key_pos <= query_pos` and `key_pos < context_len`,
online-softmax update with vector `m_i, l_i` and matrix `acc`, finish with
`acc / l_i`, masked store. `paged_prefill_attention` is the launcher taking
`query_start_locs (N+1,)`, `past_lens (N,)`, `context_lens (N,)`, `max_query_len`.
`ModelRunner.build_prefill_tensors` (provided) builds that metadata and
`_attn_triton` dispatches on `meta["kind"]`.

> **Problem (flash_prefill): 4 points**
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k "prefill_kernel or triton_prefill"
> ```
> The kernel test covers a fresh prefill, a chunk continuing mid-block, a chunk starting
> on a block boundary, a one-token row inside a prefill batch, and a chunk that crosses a
> query-tile boundary. The engine test runs chunked prefill with mixed batches entirely
> on the fused kernels.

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
RL rollouts, which are samples. Speculative *sampling* (Leviathan et al. 2023; Chen et
al. 2023) keeps the output distribution identical to sampling from the target one token
at a time, for *any* draft distribution. At draft position `j` with draft token `x`,
target distribution `p` and draft distribution `q`: accept `x` with probability
`min(1, p(x)/q(x))`; on rejection, sample from the residual `norm(max(p − q, 0))` and
stop. If all `k` drafts are accepted, sample a bonus token from `p_k`. The proof is three
lines of algebra and worth doing on paper: show that
`P(output = x) = q(x)·min(1, p(x)/q(x)) + P(reject)·residual(x) = p(x)`.

A deterministic draft like n-gram is the special case `q = δ_x`: accept with probability
`p(x)`, otherwise sample from `p` with `x` removed.

**Spec.** `rejection_sample_verify(target_probs (k+1, V), draft_tokens, draft_probs (k, V) | None, generator)`
as above; returns accepted drafts plus one fresh token. `Scheduler.target_probs`
produces the target's sampling distribution (temperature, top-p) for all rows at once.
`DraftModelProposer(draft_model, k)` runs a second `TransformerLM` autoregressively `k`
times, sampling from `softmax(logits / T)` and returning the tokens with their `q`
rows. `schedule` now proposes for any temperature and stores `seq.draft_probs`;
`postprocess` routes through `_new_tokens`, which picks greedy verification or
rejection sampling. The rollback code is shared.

> **Problem (rejection_sampling): 3 points**
>
> ```bash
> python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py -k "rejection or draft_model or sampled_speculation"
> ```
> `test_rejection_sampling_preserves_target_distribution` is statistical: 12,000 trials
> against a deliberately wrong draft, total-variation distance to the target under 0.02
> for the first two positions. `test_sampled_speculation_with_perfect_draft_accepts_everything`
> uses the target as its own draft at temperature 1: every draft must be accepted, so
> the step count is pinned exactly.

**Notice.** Three things.

1. *The draft can be anything.* A tiny model, an n-gram table, a quantised copy of the
   target, Medusa or EAGLE heads trained on the target's hidden states. The acceptance
   rule does not care. What changes is the acceptance rate, which is `Σ_x min(p(x), q(x))`
   per position, the overlap between the two distributions. Measure it on your rollout
   data before choosing a draft.
2. *Top-p lives in the target, not the draft.* `target_probs` applies temperature and
   nucleus filtering; the draft samples from its own plain softmax. Verification then
   compares the draft against the *filtered* target, so a draft token outside the
   nucleus has `p(x) = 0` and is always rejected. Engines that apply the sampler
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
`not implemented yet: Scheduler.schedule (nano_everything/engine/skeleton.py:540). See §4 of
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

Measured in this clip: 3.50 s vs 0.65 s on the same four prompts (109 engine steps);
ratios vary with host load, and the pasted `compare` run above shows 4.23 s vs 0.71 s.

Three things to read off that output. The 6× over the naive loop has three sources, and
the KV cache is only one of them: the naive loop recomputes the whole context every step
*and* serves the four prompts one after another, while the engine computes each token's
K/V once (§1–§3), batches the four requests into one forward per step (§4), and lets
n-gram drafts cover more than one token per step (§7: 109 steps for up to 120 tokens per
prompt; the `chat` run above took 116 steps for 123 tokens with 7 accepted drafts). On a
4-layer model the forward pass is trivial, so most of what batching removes is Python and
kernel-launch overhead, which is §10's point in miniature. The text is identical, which is
the exactness property the whole handout is built on. And the second batch gets exactly
one block of the shared system prompt from the cache: the prefix is about 22 tokens and
the block size is 16, so only the first full block is reusable, which is §6's granularity
lesson in one line.

Six more prompts, picked from 16 by one objective check (the engine's token ids must equal
the naive loop's, greedy, 64 new tokens; 16/16 passed), stream below: the engine takes all
six in one continuous batch while the naive loop takes them one after another, and every
row ends with its identical-output check. Alone, a single request gains only about 1.3×
from the KV cache, the kernels and the drafts, because a 4-layer model is launch-bound in
both loops; the 6–7× is batching (§4). `modules/01_engine/samples/showcase.md` lists every
candidate with its timings, and `modules/01_engine/make_showcase.py` regenerates the clip.

![six prompts: the engine serving all at once vs. the naive loop one after another, tokens at their measured times](samples/showcase_gallery.gif)

## Appendix A: how this maps to the real system

The real systems are vLLM v1 and SGLang. Every row names what this module does, what
they do, where it lives in their code (paths are indicative of recent versions; names
drift), and a verdict: **SAME** means the mechanism matches up to scale; **SIMPLIFIED**
means the same mechanism with a real-system detail dropped; **DIVERGENT** means a
different mechanism from the one the real system defaults to, called out at the point of
use; **OMITTED** means a load-bearing component with no counterpart here.

| Component | This module | vLLM v1 | SGLang | Verdict |
|---|---|---|---|---|
| Data / model served | The base `TransformerLM` from `modules.py` with its BPE tokenizer, TinyStories or OpenWebText checkpoints; the engine needs nothing from the data | Any HF checkpoint; the engine re-implements the model with attention routed into its cache (`model_executor/models/`) | Same (`srt/models/`) | SAME (scale only) |
| Training objective / recipe | None: an inference-only module. The bar is bit-exactness against the uncached loop | Same bar in their correctness tests | Same | SAME |
| §1 static cache | Pre-allocated `(B, H, max_len, d)` per sequence with a cursor | Not used in serving | Not used | SAME as HF `transformers/cache_utils.py` (`StaticCache`); a stepping stone, and the handout says so |
| §2 paged KV pool | `KVPool`, fixed `block_size` (default 16), block table per sequence | `v1/core/kv_cache_manager.py`, `v1/core/block_pool.py`, `block_size` 16 | `mem_cache/memory_pool.py`, token pool with `page_size` 1 (token-level radix) | SAME (nano-vllm `block_manager.py` is the same design in 1,200 lines) |
| Pool sizing | `num_blocks` is a free parameter (`EngineConfig.num_blocks = 256`) | Profiled: dummy max-batch forward, `free memory × gpu_memory_utilization` minus weights and peak activations (`v1/worker/gpu_worker.py`, `v1/core/kv_cache_utils.py::get_kv_cache_config`) | `mem_fraction_static` | OMITTED (§2 explains why it is the knob users touch; Appendix B has the exercise) |
| §3 model runner | One flat `(T_total,)` forward with `positions` and `slot_mapping`; K/V written before attention | `v1/worker/gpu_model_runner.py`, same flattening (`input_ids`, `positions`, `slot_mapping`, `query_start_loc`) | `model_executor/model_runner.py` | SAME |
| §4 scheduler | Running first, token budget `max_tokens_per_step`, FIFO admission with head-of-line blocking, no prefill/decode phases | `v1/core/sched/scheduler.py`: single-phase, `max_num_batched_tokens` | `managers/scheduler.py`, `schedule_batch.py`: continuous batching plus a radix-aware policy | SAME |
| §4 chunked prefill | A consequence of the budget | Same | Same | SAME |
| §4 sampler | Temperature, softmax, inclusive top-p on CPU per sequence | `v1/sample/sampler.py`, batched on GPU with per-request parameters, penalties, logit bias | `layers/sampler.py` | SIMPLIFIED (same math; batching and penalties dropped) |
| §5 preemption | Victim `running[-1]`, free blocks, recompute, `appendleft` to waiting | Same (recompute only in v1; swap was v0) | `managers/scheduler.py` (retract) | SAME |
| §6 prefix caching | Chained hash `hash(parent, block_tokens, salt)` on full blocks; the last block is released when every prompt token hits; free in reverse order; LRU queue; evict the hash on reuse | `v1/core/kv_cache_utils.py::hash_block_tokens` (parent hash, tokens, extra keys), same pop-last-block rule, `free_blocks` reversed, `FreeKVCacheBlockQueue` | Radix tree instead (§8) | SAME |
| §7 speculative decoding | `NgramProposer(n=2, k=4)` drafts appended to `token_ids`, greedy verify, `trim` rollback | `v1/spec_decode/ngram_proposer.py`; EAGLE and Medusa proposers also available | `speculative/` (EAGLE) | SIMPLIFIED (n-gram only; §7 says so, draft heads are in Appendix C) |
| §8 radix cache | Token-level trie, LRU leaves, `lock_ref` | Not used | `mem_cache/radix_cache.py` (RadixAttention) | SAME (standalone here; the engine keeps the hash table) |
| §9 decode kernel | Triton paged-attention, one program per (sequence, head), online softmax | FlashAttention / FlashInfer / Triton backends under `v1/attention/backends/`; `attention/ops/paged_attn.py` | FlashInfer, `triton_ops/` | SIMPLIFIED (no split-KV; same block-table indexing) |
| §10 CUDA graphs | Full-step capture per batch size in `cuda_graph_batch_sizes = (1, 2, 4, 8)`, attention included | **Piecewise** by default: `torch.compile` graphs everything between attention calls, attention runs eagerly; full-step capture is opt-in (`cudagraph_mode=FULL`) (`v1/worker/gpu_model_runner.py`) | `model_executor/cuda_graph_runner.py` captures the decode step | DIVERGENT (presentation: ours is the v0 / SGLang picture; §10 says so) |
| §11 FP8 KV cache | `_quantize`: per-token, per-head dynamic `amax / 448`, scales stored per slot | `--kv-cache-dtype fp8` with a **per-tensor static** `k_scale` / `v_scale` per layer (`attention/layer.py`), calibrated offline or 1.0 | `--kv-cache-dtype fp8_e4m3`, same per-tensor scales | DIVERGENT (ours is LMDeploy-style online scaling; §11 states the trade-off) |
| §12 tensor parallel | `shard_model_for_tp`: Megatron column/row split of attention and FFN, two all-reduces per layer; embeddings and `lm_head` replicated | `model_executor/layers/linear.py` (`ColumnParallelLinear`, `RowParallelLinear`), vocab sharded too (`VocabParallelEmbedding`) | `layers/linear.py`, same | SIMPLIFIED (Megatron-LM TP; vocabulary not sharded here) |
| §13 prefill kernel | Triton FlashAttention over paged KV, one program per (sequence, query tile, head) | FlashAttention / FlashInfer backends under `v1/attention/backends/` | FlashInfer, `triton_ops/` | SIMPLIFIED (the `flash-attention` repo and Triton tutorial `06-fused-attention.py` are the full versions) |
| §14 rejection sampling | `rejection_sample_verify` on the filtered target distribution, `DraftModelProposer` | `v1/sample/rejection_sampler.py`, `v1/spec_decode/` | `speculative/eagle_worker.py` | SAME (Leviathan 2023, Chen 2023) |
| Inference loop | `LLMEngine.step()`: schedule, run, postprocess, synchronous | Same loop, plus async scheduling (opt-in), multi-process API server / scheduler / workers | Same | SIMPLIFIED (Appendix C) |
| Evaluation | Tokens/s, steps, prefix-cache hits, exactness against the uncached loop (`engine_play compare`) | `benchmarks/benchmark_serving.py`: TTFT, TPOT, ITL distributions under load | `bench_serving.py` | SIMPLIFIED |

nano-vllm (~1,200 lines) is the closest thing to this tutorial with production kernels
and is the recommended next read.

## Appendix B: extensions worth doing

- **Tree-structured speculation** (SpecInfer, EAGLE-2): verify several draft branches
  in one forward with a tree attention mask; §13's causal mask becomes an arbitrary
  ancestor mask.
- **Sliding-window attention** with a rotating block table, the exact cache for
  Mistral-style models.
- **Cache-aware scheduling**: sort `waiting` by prefix match length before admission and
  measure hit rate on a synthetic multi-turn workload.
- **FP8 in the Triton kernel**: load fp8 tiles and the per-slot scale, dequantise in
  registers. Removes the fp8 → fp32 gather copy.
- **Split-KV decode** (FlashDecoding): several programs per sequence-head, each over a
  slice of blocks, then a reduction kernel.
- **Swap instead of recompute** for preemption: copy victim blocks to pinned CPU memory
  and back.
- **Batch-invariant numerics**: make the engine's logits identical regardless of batch
  composition (fixed reduction order), then measure trainer/inference logprob mismatch
  with and without it.
- **Close the two divergences of Appendix A.** (i) Pool sizing as vLLM does it: a
  `profile_num_blocks()` that runs one forward at `max_num_seqs × max_tokens_per_step`,
  reads `torch.cuda.mem_get_info`, and sizes the pool from the remainder times a
  `gpu_memory_utilization`. (ii) A `scale_mode="per_tensor"` branch in `KVPool` that
  calibrates one `k_scale, v_scale` per layer on a warm-up batch; compare the §11
  total-variation distance against per-token scaling on the same prompts. Each is under
  60 lines.

## Appendix C: what is left out, and the one paragraph you need on each

- **Sampling at scale.** Vectorised top-k/top-p over a batch, repetition and presence
  penalties, logit biases, and grammar-constrained decoding (Outlines, XGrammar) that
  compiles a regex or JSON schema into a token-level automaton and masks logits each
  step. Few ideas; the automaton compilation is the interesting part.
- **Draft heads.** Medusa adds extra output heads predicting tokens `t+2, t+3, ...`
  from the last hidden state; EAGLE trains a small autoregressive head on the target's
  features. Both need training, which is why they are not here. Verification is §14
  unchanged.
- **Memory tiers and disaggregation.** Evicted blocks spill to pinned CPU memory or
  SSD and can still be hit (LMCache, Mooncake); prefill and decode run on different
  machines with KV shipped between them over RDMA. Both are §6 plus a transport layer,
  and both exist because prefill is compute-bound while decode is memory-bound, so
  they want different hardware ratios.
- **Model-side KV reduction.** GQA shares K/V heads across query heads (8× less KV);
  MLA (DeepSeek) caches a low-rank latent instead of K and V; sliding-window layers
  need only `window` slots and a ring-buffer block table. The engine changes are small
  once §2 is understood; the decisions are made at pretraining time.
- **Pipeline and expert parallelism.** Pipeline splits layers across GPUs and needs
  micro-batching to keep stages busy during decode; expert parallelism places MoE
  experts on different GPUs with an all-to-all per layer. Both matter past one node.
- **Async scheduling and the process architecture.** vLLM v1 can run the scheduler one
  step ahead of the GPU (`--async-scheduling`, opt-in) so Python overhead overlaps
  execution, and splits API server, scheduler and workers into processes connected by
  ZeroMQ. `torch.compile` fuses the
  non-attention parts of the forward. These are what separate a research engine from a
  production one, and none of them changes a single output token.

## Appendix D: scoring

| Part 1 | pts | Part 2 | pts |
|---|---|---|---|
| §1 static_cache | 2 | §9 triton_kernel | 4 |
| §2 paged_kv | 3 | §10 cuda_graphs | 3 |
| §3 model_runner | 3 | §11 fp8_kv | 2 |
| §4 scheduler | 3 | §12 tensor_parallel | 2 |
| §4 sampler | 1 | | |
| §5 preemption | 2 | | |
| §6 prefix_cache | 4 | | |
| §7 speculative | 3 | §13 flash_prefill | 4 |
| §8 radix_tree (optional) | 3 | §14 rejection_sampling | 3 |
| **Total** | **24** | | **18** |

Core path (§1–§7, §9, §13, §14): 32 points. Full marks:
`python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py` is green on a
machine with two GPUs.
