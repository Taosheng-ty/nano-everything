# Module 13: Attention Variants — GQA, MLA, Sliding Window, and State-Space Layers

*Part of [nano-everything](../../README.md), module 13. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

The attention layer in every block of your `TransformerLM` becomes a choice: grouped-query
attention (Llama 3, Qwen, Mistral), multi-head latent attention with the absorbed inference
path (DeepSeek-V2/V3, Kimi K2), sliding-window attention with a rolling cache (Mistral,
Gemma 2/3), a Gated DeltaNet linear-recurrent layer with its chunked parallel form
(Qwen3-Next, Kimi Linear), and the 3 : 1 linear-to-full hybrid Qwen3-Next ships. Each one is a
drop-in for `layer.attn`, each comes with a test that proves its defining identity, and all six
are trained on TinyStories with the same recipe (under two GPU-hours for the full set) and
compared on validation loss, inference-cache bytes per token, and decode speed through your
own cache loop.

---

## 0. Why a researcher should build this

Every frontier model since 2023 changed the attention layer, and almost always for the same
reason: the KV cache. The base model keeps `2 · L · H · d_h` numbers per token at inference;
at 32k context, fp16, Llama-2-70B shapes, that is 10 GB *per sequence*, more than the weights
of a 7B model. Decode is memory-bound, so cache bytes are decode time, batch size, and context
length all at once. The variants in this module are the answers the field converged on in
2023-2025:

| Idea | Where it shows up in your experiments |
|---|---|
| GQA | the cache shrinks by `H / H_kv` with (at this scale) no measurable loss; how Ainslie converted an MHA checkpoint instead of retraining |
| MLA | a 7× smaller cache than MHA at *better* loss; why RoPE had to be "decoupled" so that `W_uk` can be absorbed into the query |
| Sliding window | O(W) memory regardless of context; what the model loses when it cannot see past W tokens, and why Gemma 2/3 alternate local and global layers |
| Gated DeltaNet | O(1) state per layer; a write that *erases* what was stored under a key (the delta rule) instead of adding to it; why the recurrence has a chunked matmul form at all |
| Hybrid | three linear layers per attention layer keep most of the linear layer's memory win and most of attention's loss |
| Length extrapolation (optional) | what happens at 2× and 4× the training context for RoPE attention vs a window vs a recurrence |

Nothing else changes. Embeddings, RMSNorm, SwiGLU, the LM head, the training loop and the
checkpoint format are the base model's; the base checkpoint loads into the MHA variant
bit-for-bit and into the GQA variant after mean-pooling its KV heads.

**Recommended path.** §1 → §2 → §3 → §4 → §5, then §6. §2 (MLA) and §4 (Gated DeltaNet)
carry the most points and the most insight; §3 is short.

---

## 1. Setup

```
nano_everything/attn/skeleton.py     ← you implement this (docstrings are the spec)
nano_everything/attn/reference.py    ← full solution; peek only after a section passes
nano_everything/attn/train.py        ← train / eval / play / compare / bench CLI (§6, Try it)
modules/13_attn/experiments.sh       ← the reference runs of §6, back to back
modules/13_attn/make_results.py      ← builds modules/13_attn/results.md and its figures from the runs
modules/13_attn/make_showcase.py     ← scored side-by-side gallery (modules/13_attn/results/showcase.md)
modules/13_attn/test_attn.py                ← the grader, one group per section
modules/13_attn/README.md             ← this handout
modules/13_attn/results.md              ← numbers and figures from the reference runs
```

Select the implementation with an environment variable:

```bash
ATTN_IMPL=skeleton  python -m pytest modules/13_attn/test_attn.py -k "gqa or convert"   # your code
ATTN_IMPL=reference python -m pytest modules/13_attn/test_attn.py                      # sanity check the grader
```

The model always comes from `nano_everything.core.modules` (the base model). Tests run on CPU in
about five seconds at toy sizes (d_model 64, 4 heads).

**Workflow.** Read the section, read the docstrings of the functions it names in
`attn/skeleton.py`, implement, run the `-k` filter, repeat. Each section ends with a
*Notice*: the researcher's takeaway.

**Cache accounting used throughout.** The base model has `d_model = 512`, `H = 16` heads of
`d_h = 32`, `L = 4` layers. What one layer must keep per token (fp32, 4 bytes per number):

| mixer | numbers per token per layer | bytes/token, 4 layers | ratio to MHA |
|---|---|---|---|
| MHA (16 KV heads) | `2 · 16 · 32 = 1024` | 16,384 | 1 |
| GQA, 4 KV heads | `2 · 4 · 32 = 256` | 4,096 | 1/4 |
| MLA, `d_c = 128`, `d_rope = 16` | `128 + 16 = 144` | 2,304 | 1/7.1 |
| sliding window W = 64 | `1024 · min(T, 64) / T` | ≤ 16,384, bounded at 64 tokens | → 0 as T grows |
| Gated DeltaNet (H_v = 8, d = 64) | state `H_v · d · d = 32,768` + conv `3 · 1024`, independent of T | 0.55 MB total, 0 per token | → 0 |

(MQA, one KV head, is GQA with `num_kv_heads = 1`: 64 numbers per token per layer, 1/16 of
MHA; it is not trained separately here.) `cache_bytes(cfg, L, d_model, T)` in the reference
computes this closed form; every test that builds a real cache compares the tensors' bytes
against it.

---

## §1 Grouped-query attention

**Background.** Multi-query attention (Shazeer 2019) shares one K and one V head across all
query heads; grouped-query attention (Ainslie et al. 2023) interpolates: `H_kv` KV heads,
each shared by `H / H_kv` query heads. Llama 3 (8 KV heads for 32-128 query heads), Mistral,
Qwen2/3, Gemma 2/3 and gpt-oss all use it; it is the default attention of 2024-2025 dense
models. The quality cost is small because K and V are the low-information part of attention
(the query decides *what* to look for; the keys mostly need to be distinguishable), and the
cache shrinks by exactly `H / H_kv`. Ainslie's second contribution matters as much as the
first: an existing MHA checkpoint can be *converted* by mean-pooling the K/V projection heads
of each group, then "uptrained" for a few percent of the original compute.

**Spec.** `GroupedQueryAttention(d_model, num_heads, num_kv_heads, rope, window=None)`:
`q_proj: d → d`, `k_proj, v_proj: d → H_kv · d_h`, `output_proj: d → d`, the same parameter
names as `modules.MultiHeadSelfAttention` so the base checkpoint loads when `H_kv = H`.
`forward(x, token_positions=None, cache=None)`: project, split heads, RoPE on q and k, write
k/v into the cache when given (`StaticKVCache.update`), `repeat_interleave` each KV head
`H / H_kv` times along the head axis, build the mask with `attention_mask(q_pos, k_pos,
window)` (True = may attend; equals `torch.tril` when positions are `arange(T)`), attend with
`scaled_dot_product_attention`, merge heads, project out. `StaticKVCache` pre-allocates
`(B, H_kv, max_len, d_h)` for k and v and writes at absolute positions; `num_bytes` counts
only the filled tokens. `convert_mha_to_gqa(state_dict, H, H_kv)` mean-pools
`k_proj` / `v_proj` over each group of `H / H_kv` consecutive heads and leaves everything else.

> **Problem (gqa): 3 points**
>
> Implement `attention_mask`, `StaticKVCache.update`, `GroupedQueryAttention.forward`,
> `convert_mha_to_gqa` and `cache_bytes` (the GQA / MHA rows; add the other rows as you reach
> their sections).
>
> ```bash
> ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py -k "gqa or convert or mha_variant or attention_mask"
> ```
> `test_gqa_equals_mha_bit_for_bit_when_kv_heads_equal_heads` is exact: with `H_kv = H` your
> layer must produce the *same tensor* as the base model's attention, not an approximation.
> `test_gqa_kv_cache_bytes_match_formula` fills a real cache and checks its byte count against
> `2 · H_kv · d_h · T · B · 4`.

**Notice.** `repeat_interleave`, not `repeat`. Query heads `g·r … g·r+r-1` must share KV
head `g`; `repeat` would give head `h` the KV head `h mod H_kv`, which is a different (and
also valid) grouping, but then `convert_mha_to_gqa`'s mean-pooling of *consecutive* heads
would pool the wrong ones, and Llama checkpoints converted with HF's `repeat_kv` would load
with the wrong pairing. Conventions like this are where "same architecture" models silently
diverge. Then notice that the repeat is a view-then-copy in PyTorch: production kernels
(FlashAttention, vLLM's paged attention) never materialise the repeated K/V; they index the
shared head directly, which is where GQA's memory saving becomes a bandwidth saving too.

---

## §2 Multi-head latent attention

**Background.** DeepSeek-V2 (2024) asked a different question: not "how many KV heads" but
"how many numbers per token". MLA compresses each token's K and V into one latent
`c = RMSNorm(W_dkv x)` of dimension `d_c` (512 in V2/V3, against `H · d_h = 16,384` for
MHA), and up-projects per head: `k_h = W_uk,h c`, `v_h = W_uv,h c`. Only `c` is cached. The
catch is RoPE: it multiplies k by a position-dependent rotation, so if the whole key were
rotated the up-projection could not be pulled out of the dot product. MLA therefore keeps a
small *decoupled* RoPE part: one shared rotated key `k_rope = RoPE(W_kr x)` of dimension
`d_rope` (64 in V2/V3) that is cached alongside `c`, and a per-head rotated query part. The
score is `q_nope,h · (W_uk,h c) + RoPE(q_rope,h) · k_rope`, scaled by `1/√(d_h + d_rope)`.
DeepSeek-V3, V3.1, V3.2 and Kimi K2 (1T parameters, 2025) all keep this layer unchanged.

At inference the up-projections are **absorbed**: `q_nope,h · W_uk,h c = (W_uk,hᵀ q_nope,h) · c`,
so the query is mapped into latent space once per step and dotted with the cached latents;
and `Σ_j p_j W_uv,h c_j = W_uv,h (Σ_j p_j c_j)`, so attention runs over latents and `W_uv`
is applied once to the result. Per-head K and V never exist. This module keeps the V2-Lite
form (no query compression; V2/V3 also compress q through `d_c' = 1536`), with `d_c = 128 =
4·d_h` and `d_rope = 16 = d_h/2`, the V2 ratios at `d_h = 32`.

**Spec.** `MultiHeadLatentAttention(d_model, num_heads, d_c, d_rope, rope)` with `wq: d →
H·(d_h + d_rope)`, `wdkv: d → d_c + d_rope` (one matrix for the latent and the RoPE key, as
HF's `kv_a_proj_with_mqa`), `kv_norm = RMSNorm(d_c)`, `wuk, wuv: d_c → H·d_h`, `wo`.
`_latents` projects q, splits `q_nope / q_rope`, applies RoPE (a `RotaryPositionalEmbedding`
over `d_rope` dims) to `q_rope` and to the single-head `k_rope`, normalises `c`, and writes
`(c, k_rope)` into the `LatentKVCache` when given. `forward(..., absorb=False)` materialises
`k = [W_uk c ; k_rope]` and `v = W_uv c` per head and calls `scaled_dot_product_attention`;
`absorb=True` computes `q_abs = W_ukᵀ q_nope` per head, the two score terms against `c` and
`k_rope`, the masked softmax, `o_c = p · c`, then `W_uv` per head. Both end with `wo`.

> **Problem (mla): 4 points**
>
> ```bash
> ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py -k mla
> ```
> `test_mla_absorbed_equals_naive` requires the two paths to agree to 1e-5, including when
> decoding one token at a time through the latent cache. `test_mla_rope_is_decoupled_and_shared`
> checks that the cached latent does not change when the same tokens are placed at other
> positions (position lives only in `k_rope`) and that `k_rope` has one head.

**Notice.** Count what the absorbed path costs per decode step. Naive: up-project *all* `T`
cached latents into `H · d_h` keys and values (`2 · T · d_c · H · d_h` FLOPs), then attend.
Absorbed: project one query into `H · d_c` and attend over `T` latents of width `d_c`
(`T · H · (d_c + d_rope)` for scores and the same for values). With `d_c = 4·d_h` the absorbed
path does about `4×` the attention FLOPs of MHA per token *but reads 7× fewer cache bytes*,
and decode is bandwidth-bound, so it wins. This trade (more FLOPs for fewer bytes) is the
whole design philosophy of MLA, and it is why DeepSeek's serving stack treats MLA as MQA with
a `d_c + d_rope = 576`-wide head: FlashMLA and vLLM's MLA backend attend over the latent
directly, exactly as `absorb=True` does here. DeepSeek-V3.2's sparse attention (Appendix A)
is built on the same cached latent: a lightning indexer picks the top-k latents per query, and
the absorbed path attends over only those.

---

## §3 Sliding-window attention

**Background.** Longformer and Sparse Transformer made attention local; Mistral 7B made it
the default for a dense LM (W = 4096) with a *rolling buffer* cache of W slots, so memory is
`O(W)` regardless of context. Information still propagates: after `L` layers a token has seen
`L · W` positions, through the hidden states. Gemma 2 alternates local (W = 4096) and global
layers, Gemma 3 uses W = 1024 with 5 local layers per global one, and gpt-oss alternates too,
so that some layers keep a full view. The mask is the only change to attention: query `i`
sees keys `i - W + 1 … i`.

**Spec.** `attention_mask(q_pos, k_pos, window=W)` adds `q - k < W`. `GroupedQueryAttention`
with `window=W` uses that mask and a `RollingKVCache` of W slots: token `p` lives in slot
`p mod W`; `slot_pos` remembers which absolute position each slot holds (-1 = empty).
`update(k, v, positions)` returns the keys to attend over, the buffer's previous contents
plus the new tokens with their positions (so a prefill longer than W still sees every key it
is allowed to), then writes the new tokens into the ring (at most the last W of them). The
mask, being position-based, handles empty slots, out-of-window slots and the ring's
arbitrary order.

> **Problem (swa): 2 points**
>
> ```bash
> ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py -k "swa or rolling or attention_mask"
> ```
> `test_swa_with_window_at_least_seq_equals_mha` is exact (bit-for-bit with the base model
> when `W ≥ T`); `test_rolling_cache_is_bounded_by_window` decodes 20 tokens through a W = 6
> ring and requires the cache to stay at exactly `2 · H · d_h · 6` numbers.

**Notice.** The ring buffer is why RoPE is applied *before* caching in every real system:
a cached key carries its absolute position inside its rotation, so a slot can be reused for a
token W positions later without rewriting anything else. If RoPE were applied at attention
time, every decode step would re-rotate the whole window. Compare with Module 1
(`modules/01_engine/README.md`), where the same fact (K/V are a pure function of the prefix) is
what makes prefix caching possible. In §6 you will see what the window costs: at W = 64 and
context 256 the loss is visibly worse than full attention, and the optional
length-extrapolation probe shows the flip side: a windowed model's loss does *not* degrade
beyond the training context, because it never sees a relative distance it was not trained on.
Gemma's alternating layout is one config flag away (`--variant hybrid --hybrid_pattern
swa,swa,swa,gqa`).

---

## §4 Gated DeltaNet

**Background.** Linear attention replaces the softmax with a running sum: a state
`S_t = Σ_{j≤t} k_j v_jᵀ` and an output `S_tᵀ q_t`. Its problem is that writes only ever
*add*: storing a new value under an old key leaves the old value in the sum. DeltaNet (Schlag
et al. 2021) writes the *error* instead, `S_t = S_{t-1}(I − β_t k_t k_tᵀ) + β_t k_t v_tᵀ`,
which for `β_t = 1` erases whatever was stored under `k_t` and inserts `v_t` (one step of
online gradient descent on the key-value regression). Gated DeltaNet (Yang et al. 2024) adds
Mamba-2's scalar forget gate `α_t ∈ (0, 1)` in front of the state. It is the linear layer
Qwen3-Next (2025, 3 Gated DeltaNet layers per attention layer, 80B total / 3B active) and
Kimi Linear (2025, a DeltaNet variant with channel-wise gates) ship; Mamba-2 (Nemotron-H,
Jamba) is the other production choice and differs only in the write rule. With
`g_t = Σ_{i≤t} log α_i` the recurrence unrolls to *attention over errors with a decay mask*,

    u_t = β_t (v_t − α_t S_{t-1}ᵀ k_t)                 what the state still gets wrong about k_t
    S_t = α_t S_{t-1} + k_t u_tᵀ,   o_t = S_tᵀ q_t
    o_t = e^{g_t} S_0ᵀ q_t + Σ_{j≤t} e^{g_t − g_j} (q_t·k_j) u_j

and the errors inside a chunk solve a unit lower-triangular linear system (the "WY
representation" of a product of Householder-like factors), so the chunked algorithm is: build
`A[t, j] = β_t e^{g_t − g_j} (k_t·k_j)`, solve `(I + A) U = β⊙V` and `(I + A) W = β e^g ⊙ K`
once, then sweep the chunks carrying the state: `u = U − W S`, `O = (e^g ⊙ Q) S + (M ⊙ Q Kᵀ) u`,
`S ← e^{g_C} S + Kᵀ (e^{g_C − g} ⊙ u)`. The rest of the block is Qwen3-Next's: one projection
to `[q, k, v, z]` and one to `[b, a]`, a short causal depthwise conv on `[q, k, v]`, L2-normalised
q and k (so `k kᵀ` is a projector and `I − β k kᵀ` cannot blow up), keys grouped like GQA
(`H_k` key heads repeated to `H_v` value heads), `β = sigmoid(b)`,
`log α = −exp(A_log) · softplus(a + dt_bias)`, a per-head RMSNorm gated by `silu(z)`, and an
output projection. Inference keeps `S (H_v × d × d)` and the last three conv inputs: a fixed
state, no cache growth at all.

**Spec.** `delta_rule_sequential(q, k, v, log_alpha, beta, initial_state)` is the oracle: a
Python loop over time (`q, k (B, L, H, d_k)` with k unit-norm and q unit-norm times
`d_k^-0.5`, `v (B, L, H, d_v)`, `log_alpha, beta (B, L, H)`). `delta_rule_step` is one
iteration of it with no sequence axis. `delta_rule_chunked(q, k, v, log_alpha, beta, chunk,
initial_state)` is the algorithm above: pad to a multiple of `chunk` with `β = 0` and
`log α = 0`, cumulative `g` per chunk, the decay mask `M` (mask *before* the `exp`: above the
diagonal `g_t − g_j > 0` can overflow, and `exp'(inf) · 0 = NaN` in the backward pass),
`torch.linalg.solve_triangular(..., unitriangular=True)` for `U` and `W`, then the chunk
sweep. `GatedDeltaNetLayer.forward`: projections, conv (`_conv`, given: it also maintains the
conv state), `silu`, split, `l2norm`, grouped repeat, scale q, `β` and `log α`, then the
chunked form when training, the chunked form *from the cached state* for a multi-token
prefill, `delta_rule_step` for a single token; gated per-head norm, `out_proj`.

> **Problem (gdn): 4 points**
>
> ```bash
> ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py -k "delta or l2norm or gdn"
> ```
> `test_delta_rule_erases_and_replaces` is the mechanism: with `β = 1` two writes under the
> same key leave only the second value, and an orthogonal key is untouched.
> `test_delta_chunked_equals_sequential` runs chunk sizes 1, 5, 16 and 64 on a length-37
> sequence (so padding is exercised) and compares outputs and final states to the loop;
> `test_gdn_layer_cached_decode_matches_parallel_and_state_is_constant` prefills 7 tokens and
> decodes 13 through the state, requiring equality with the parallel forward and a byte
> count that does not move.

**Notice.** `chunk = 1` turns the chunked algorithm into the sequential form (every block is
1×1, the inter-chunk sweep does all the work); `chunk = L` turns it into one triangular solve
plus one quadratic attention with a decay mask. The chunk length is a pure speed knob between
the two, which is why Gated DeltaNet trains at matmul speed and decodes at RNN speed from the
*same* parameters; `fla`'s Triton kernel is this algorithm with the triangular solve written
as forward substitution. Now look at the state: `H_v · d · d = 32,768` numbers per layer here,
the size of 32 tokens of MHA cache, and it never grows. That is the linear-layer bargain: the
model must decide at write time what to keep, with no way to look back, and the delta rule is
what makes "keep" and "overwrite" expressible at all. In §6 the layer sits behind attention at
the training context on a task with exact recall of names and objects, which is why
Qwen3-Next and Kimi Linear use it in *hybrids* (§5) rather than alone.

---

## §5 Hybrids and the full model

**Background.** Qwen3-Next (3 Gated DeltaNet : 1 gated attention), Kimi Linear (3 KDA : 1
MLA), Jamba (7 Mamba : 1 attention), Nemotron-H and MiniMax-01 all interleave a linear-time
layer with occasional full attention: the linear layers carry most of the sequence cheaply
and the attention layers give exact recall where it is needed. The cache is then a few
attention layers' KV plus a fixed recurrent state.

**Spec.** `AttnConfig.layer_kinds(num_layers)` tiles `hybrid_pattern` over the layers (the
default `"gdn,gdn,gdn,gqa"` is Qwen3-Next's ratio). `AttnLM` subclasses the base
`TransformerLM`, replaces `layers[i].attn` with the mixer of kind `i`, and re-implements
`forward(ids, token_positions=None, caches=None)` only to thread one cache object per layer
and advance `caches.pos`. `new_caches(batch, max_len)` asks every mixer for its cache;
`ModelCache.num_bytes` sums them. `generate(model, ids, max_new, temperature, top_p)` prefills
into fresh caches, switches MLA to the absorbed path, and decodes token by token. Most of this
is given; what the tests check is that *your* mixers compose.

> **Problem (hybrid): 2 points**
>
> ```bash
> ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py -k "hybrid or cached_decode or cache_bytes_ordering or generate"
> ```
> `test_cached_decode_matches_full_forward` is parametrised over all six variants: prefill 10
> tokens, decode 14 through the caches, compare with the uncached forward to 1e-4, and compare
> `caches.num_bytes()` with `cache_bytes(...)`. `test_generate_uses_caches_and_reports_bytes`
> requires greedy decoding through the caches to equal greedy decoding by recomputing the
> whole prefix every step.

**Notice.** `cache_bytes` at 32k tokens for the six variants (fp32, 4 layers, one sequence):
MHA 512 MiB, GQA-4 128 MiB, MLA 72 MiB, SWA 1 MiB (bounded at W), hybrid 32 MiB + 0.4 MiB of
state, Gated DeltaNet 0.55 MiB. The hybrid is a 16× reduction from MHA with one attention
layer in four; Qwen3-Next's 3:1 over 48 layers with 2 KV heads for 16 query heads is how an
80B model serves 256k contexts. The composition is the point: the module's layers are
interchangeable because they share one interface (`forward(x, positions, cache)`,
`new_cache`), which is also how the real frameworks (`transformers`' per-layer cache types,
vLLM's hybrid attention/linear cache manager) are organised.

---

## §6 Experiments

All runs use the base-model recipe: TinyStories, 10k BPE, context 256, batch 64, AdamW
(β 0.9/0.95, weight decay 0.01), cosine LR 1e-3 → 1e-4 with 500 warmup steps, 10,000 steps
(164M tokens, half the base checkpoint's budget), fp32, one H200. The runs are
**matched on data, tokens, schedule and every non-mixer parameter**; the mixer's own
parameter count is whatever the real design gives at `d_model = 512` (table), so GQA has 7%
fewer parameters than MHA and the others are within 1%. Validation loss is the mean over a
fixed, seeded set of windows holding 1.6M tokens, identical for every run and context length.
The tokenized TinyStories ids come from `data/dlm/` (`python -m nano_everything.core.prepare_tinystories`).

```bash
# the reference runs, back to back (under two hours on one H200); ATTN_STEPS=5000 halves it
bash modules/13_attn/experiments.sh          # → data/attn/runs/<run>/{metrics.jsonl,final.json,final.pt}, data/attn/ckpt/<variant>.pt
python modules/13_attn/make_results.py       # → modules/13_attn/results.md + figures
```

Each line of `modules/13_attn/experiments.sh` is one `attn/train.py` invocation. Runs checkpoint
every 1000 steps to `ckpt.pt` and resume from it if restarted.

> **Problem (experiments): 4 points**
>
> Run the six matched variants (`mha`, `gqa` with 4 KV heads, `mla`, `swa` with W = 64, `gdn`,
> `hybrid` 3 GDN : 1 GQA) and the conversion pair (base MHA checkpoint → GQA-4 by mean
> pooling, uptrained 1k steps, against the MHA checkpoint continued for 1k steps). Produce
> `modules/13_attn/results.md` with the table (val loss, cache bytes per token at 256 and total at
> 32k, decode ms per step at batch 1 and 64 from `attn_train bench`) and the figures. Write
> one paragraph each on: (a) GQA vs MHA and the conversion, (b) MLA against GQA at similar
> cache size, (c) what the window costs, (d) Gated DeltaNet and the hybrid against attention,
> with the honest caveats on parameter counts, single-seed noise and eager-PyTorch decode
> timings. Optional: the length-extrapolation probe (`eval --contexts 256,512,1024`; the
> training script already records it).

**Results from the reference runs** (full table and figures in `modules/13_attn/results.md`):

| variant | params (total / mixer) | val loss | cache B/token @256 | cache @32k | decode ms/step, batch 1 / 64 |
|---|---|---|---|---|---|
| MHA, 16 KV heads | 22.7M / 4.19M | 1.4617 | 16,384 | 512 MiB | 6.4 / 7.1 |
| GQA, 4 KV heads | 21.1M / 2.62M | 1.4767 | 4,096 | 128 MiB | 6.6 / 7.6 |
| MLA, d_c 128 + d_rope 16 | 21.9M / 3.44M | 1.4775 | 2,304 | 72 MiB | 8.6 / 8.1 |
| sliding window W = 64 | 22.7M / 4.19M | 1.4776 | 4,096 (bounded) | 1 MiB | 7.2 / 7.1 |
| Gated DeltaNet | 22.8M / 4.25M | **1.4384** | 2,240 (fixed state) | 0.55 MiB | 6.1 / 6.5 |
| hybrid 3 GDN : 1 GQA | 22.3M / 3.84M | **1.4383** | 2,704 | 32 MiB | 6.4 / 6.5 |
| base MHA ckpt (20k steps, batch 256) + 1k steps | 22.7M / 4.19M | 1.2856 (1.2749 before) | 16,384 | 512 MiB | |
| base ckpt → GQA-4 by mean pooling + 1k steps | 21.1M / 2.62M | 1.4907 (5.1236 before) | 4,096 | 128 MiB | |

Optional length probe, val loss at context 512 / 1024 for models trained at 256: MHA 2.04 / 3.13,
GQA 1.78 / 2.88, MLA 2.72 / 4.09, window 1.43 / 1.41, Gated DeltaNet 1.39 / 1.36, hybrid 1.42 / 1.50.
The cache-at-32k column is `cache_bytes` (fp32, one sequence); the single-seed noise floor on this
recipe is about 0.01 nats (Module 9 measured it on the same data).

- (a) *GQA-4 costs 0.015 nats against MHA*, at the edge of the noise floor, for a quarter of the
  cache and 7% fewer parameters: the standard finding, and why every 2024-2025 dense model
  ships GQA. *Conversion* is not free: mean-pooling the base checkpoint's KV heads alone
  raises its loss from 1.27 to 5.12 (the pooled keys no longer match the queries), and 1k
  uptraining steps (5% of the base run) bring it back to 1.49, within 0.014 of the GQA model
  trained from scratch for 10k steps but still 0.2 nats behind the continued MHA control.
  Ainslie's 5% recovers the full quality at T5 scale with a much longer original schedule; at
  this scale the conversion buys a GQA model for a tenth of the from-scratch steps, not a free
  one.
- (b) *MLA matches GQA-4* (1.4775 vs 1.4767) with 56% of its cache and a seventh of MHA's. It
  does not beat MHA here (+0.016 nats); DeepSeek-V2's "better than MHA" result is at 236B
  parameters with `d_c = 512`, and nothing at 22M parameters should be expected to reproduce
  it. What does reproduce is the shape of the trade: the same loss as the KV-sharing
  alternative at a fraction of the bytes, paid for in FLOPs on the absorbed path (the slowest
  decode step in the table, 8.6 ms at batch 1 in eager PyTorch).
- (c) *The window costs the same 0.016 nats as GQA and MLA* at the training context, which
  says more about TinyStories than about windows: a 64-token window covers most of what a
  children's-story token depends on. What the window buys shows in the optional probe. At
  2-4× the training context the full-attention models fall apart (MHA 1.46 → 3.13, GQA →
  2.88, MLA → 4.09: unseen RoPE distances), while the windowed model *improves* (1.48 → 1.41),
  because every query still sees only distances it was trained on and more of them. MLA
  degrades the most; we do not have a clean explanation, and one hypothesis worth testing is
  that with only 16 rotated dims a larger share of each score is position-free, so the model
  leans harder on the few rotated frequencies it has.
- (d) *Gated DeltaNet is the best model in the table*, 0.023 nats below MHA and 0.039 below
  the other attention variants, with a 0.55 MiB state instead of a cache, and the 3 : 1 hybrid
  matches it (1.4383). Honest reading: TinyStories at context 256 is a short-range task where
  exact long-distance recall, the thing attention is for, is rarely needed, and the linear
  layer brings a short conv, two gates and a per-head norm that attention does not have, all
  at a matched parameter count; the papers that report linear layers beating attention at
  small scale (Gated DeltaNet §5, Mamba-2 §9) use similar settings, and the same papers show
  the gap closing or reversing on recall-heavy tasks, which is why Qwen3-Next keeps one
  attention layer in four. The probe shows the two components of the hybrid: pure GDN keeps
  improving with context (1.36 at 1024, no positions to extrapolate) while the hybrid's one
  GQA layer drags it to 1.50. Decode steps in this eager loop are within 2 ms of each other
  (launch-bound at 4 layers); the linear and hybrid variants are the fastest at batch 64 and
  the only ones whose per-token memory does not grow.

**Notice.** Read the cache column and the loss column together, because the real question is
never "which variant is best" but "how much loss per byte saved". At this scale GQA-4, MLA and the W = 64 window each cost about 0.015 nats, at the single-seed
noise floor, for 4×, 7× and unbounded cache reductions, and both Gated DeltaNet variants are
smaller-cache *and* lower-loss. The honest reading is that a 256-token children's-story task
does not need what full attention is uniquely good at (exact recall at arbitrary distance),
which is exactly the regime where the linear-layer papers report wins; the long-context
recall benchmarks are where attention earns its cache, and the hybrid is the field's bet on
getting both. The
decode timings are eager PyTorch on a tiny model: at batch 1 every variant is launch-bound (a
few ms per step regardless of the cache), and only at batch 64 does the cache size start to
show. Serving engines exist to make the batch-64 regime the normal one, which is where MLA's
7× and the hybrid's 16× turn into throughput.

---

## Try it

The six matched checkpoints from §6 are released as `data/attn/ckpt/{mha,gqa,mla,swa,gdn,hybrid}.pt`,
which is where `bash scripts/download_checkpoints.sh attn` puts them and the default of
`play` and `compare`, so the commands below run with no path flags. Any `final.pt` written by
`attn/train.py train` works with `--ckpt`; `--help` lists every flag.

```bash
python -m nano_everything.attn.train play --variant mla --prompt "Once upon a time" --max-tokens 60
```

Real output of that command (unedited apart from the data root; greedy decoding, the default):

```
checkpoint: data/attn/ckpt/mla.pt
variant: mla  layers: mla,mla,mla,mla  val loss: 1.4775

=== generation ===
Once upon a time, there was a little girl named Lily. She had a big, red ball that she loved to play with. One day, she saw a small, sad bird sitting on a tree. The bird was sad because it could not fly.
Lily wanted to help the bird. She thought of a

=== cache ===
144.0 KiB after 64 tokens (2,304 B/token; 72.0 MiB at 32k); real cache tensors: 147,456 bytes (formula 147,456)
60 tokens in 0.45s = 134 tok/s (cuda, batch 1, eager PyTorch)
```

```bash
python -m nano_everything.attn.train compare --prompt "Once upon a time" --max-tokens 40
```

Four of the six greedy continuations start identically (the models share data, tokenizer and
seed, and TinyStories openings are highly predictable); they diverge once "Lily" has to do
something. The table at the end is the point: the real cache tensors after 44 tokens, the
closed-form bytes per token at 256, and tokens per second through each variant's own cache
(all within noise of each other at batch 1: a 4-layer model is launch-bound).

```
prompt: 'Once upon a time'

[mha   ] Once upon a time, there was a little girl named Lily. She loved to play with her toys and have fun. One day, she found a big box in her room. She was very excited and wanted to see

[gqa   ] Once upon a time, there was a little girl named Lily. She loved to play with her toys and have fun. One day, she found a big box in her room. She was very excited and wanted to see

[mla   ] Once upon a time, there was a little girl named Lily. She had a big, red ball that she loved to play with. One day, she saw a small, sad bird sitting on a tree. The bird

[swa   ] Once upon a time, there was a little girl named Lily. She loved to play with her toys and have fun. One day, she found a big box in her room. She was very excited and wanted to see

[gdn   ] Once upon a time, there was a little girl named Lily. She loved to play with her toys and have fun. One day, she found a big, red ball in her room. She was very happy and wanted

[hybrid] Once upon a time, there was a little girl named Lily. She had a big, red ball that she loved to play with. One day, she went to the park with her mom and dad.
At the

variant  val loss       cache used B/token @256   tok/s
mha        1.4617    704.0 KiB/ 44tok       16,384     146
gqa        1.4767    176.0 KiB/ 44tok        4,096     142
mla        1.4775     99.0 KiB/ 44tok        2,304     133
swa        1.4776    704.0 KiB/ 44tok        4,096     140
gdn        1.4384    560.0 KiB/ 44tok        2,240     162
hybrid     1.4383    464.0 KiB/ 44tok        2,704     157
```

![six variants continue the same prompt](results/showcase_gallery.gif)

The gallery shows one prompt and one sampling seed through all six variants, chosen by an
objective filter rather than by hand: each of the 36 sampled continuations per variant (18 prompts × 2 seeds, 40 tokens, temperature 0.7,
top-p 0.9, the same seed for every variant) was checked against the TinyStories vocabulary
and for repeated word 3-grams; pass rates were 23 to 29 of 36 (Gated DeltaNet 29, GQA 25,
window and hybrid 24, MHA and MLA 23), every failure was a repeated 3-gram and none a
non-TinyStories word, and the prompt shown is the one all six variants passed with the
lowest mean NLL.
`modules/13_attn/results/showcase.md` lists every pass rate, the criterion and the worst rejected
samples verbatim; regenerate with `python modules/13_attn/make_showcase.py`.

![cache bytes vs context](results/cache_vs_context.png)

Things to try. `--temperature 0.7 --seed 1` for sampled continuations; `eval --variant swa
--contexts 256,512,1024,2048` to see the windowed model hold its loss where `mha` and `gqa`
degrade (and `--variant gdn` to see the recurrent layer do the same without a window);
`bench --batches 1,16,64,256` to find the batch size at which the cache size starts to dominate
the decode step on your GPU.

---

## Appendix A: how this maps to the real system

Named systems: Llama 3 (Meta 2024), DeepSeek-V2 / V3 / V3.2 (2024-2025), Kimi K2 and Kimi
Linear (Moonshot 2025), Mistral 7B (2023), Gemma 2 / 3 (2024-2025), Gated DeltaNet (Yang et
al. 2024), Qwen3-Next (2025), NSA (DeepSeek 2025). Verdicts: SAME = the mechanism matches up
to scale; SIMPLIFIED = same mechanism, a real-system detail dropped (what the real one is);
OMITTED = the real system has a component with no counterpart here (why).

| Component | This module (`attn/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Data / tokenizer / base model | TinyStories, the 10k BPE tokenizer and the 4-layer `TransformerLM` from `modules.py`; the variant replaces `layer.attn` | Web-scale pretraining (Llama 3: 15T tokens; V3: 14.8T; Qwen3-Next: 15T) with 128k-152k BPE vocabularies; the mixer replaces attention in a pre-norm block in every system | SAME (scale) |
| GQA | `GroupedQueryAttention`: `H_kv` KV heads, `repeat_interleave` by `H / H_kv`, RoPE on q and k before caching; 16 query heads, 4 KV heads | Llama 3: 8 KV heads for 32 (8B) / 64 (70B) / 128 (405B) query heads, `repeat_kv` in `modeling_llama.py`; Mistral 7B: 8 KV for 32; Qwen3-Next attention layers: 2 KV for 16 | SAME (ratio 4 vs 4-16) |
| MHA → GQA conversion | `convert_mha_to_gqa`: mean-pool consecutive K/V heads, 1k uptraining steps (5% of the base run's 20k) | Ainslie et al. §3.2: mean-pool, uptrain for α = 5% of pretraining compute (T5-XXL) | SAME |
| MLA latent | `wdkv: d → d_c + d_rope`, `kv_norm = RMSNorm(d_c)`, `wuk, wuv: d_c → H·d_h`; `d_c = 128 = 4·d_h`, `d_rope = 16 = d_h/2` | V2/V3/Kimi K2: `kv_a_proj_with_mqa: d → 512 + 64`, `kv_a_layernorm`, `kv_b_proj: 512 → H·(128 + 128)` (`modeling_deepseek_v3.py`); d_c = 512 = 4·d_h, d_rope = 64 = d_h/2 | SAME (ratios identical) |
| MLA query path | `wq: d → H·(d_h + d_rope)` directly | V2-Lite: direct `q_proj`; V2 / V3 / K2: low-rank `q_a_proj: d → 1536`, `q_a_layernorm`, `q_b_proj: 1536 → H·(128 + 64)` | SIMPLIFIED (query compression saves activation memory in training, not cache) |
| MLA decoupled RoPE | one shared `k_rope` head, per-head `q_rope`, interleaved-pair RoPE from `modules.py`, concatenated to the nope part, scale `1/√(d_h + d_rope)` | Same structure; V3 uses YaRN-extended RoPE and the half-split rotation layout; scale `1/√(128 + 64)` with YaRN's `mscale` | SAME (mechanism); SIMPLIFIED (no YaRN) |
| MLA absorbed inference | `absorb=True`: `q_abs = W_ukᵀ q_nope`, scores against cached `c` and `k_rope`, `o = W_uv (p · c)`; `LatentKVCache` holds `c, k_rope` | V2 paper §2.1.2 (absorption of `W_uk` into `W_q` and `W_uv` into `W_o`); DeepSeek `inference/model.py` `attn_impl="absorb"`; FlashMLA / vLLM MLA backend attend over the 576-wide latent | SAME |
| DeepSeek Sparse Attention (DSA) | none | DeepSeek-V3.2 (2025): a small "lightning indexer" (few heads, FP8) scores every cached latent per query, top-k = 2048 latents are selected, and MLA attends over only those; trained by first distilling the indexer from dense attention, then jointly | OMITTED (needs long contexts to matter; at 256 tokens top-k would select everything) |
| NSA | none | Native Sparse Attention (DeepSeek 2025): three branches per query, compressed block tokens, selected top-n blocks (block-sparse), and a sliding window, mixed by a learned gate; trained end to end with its own kernel | OMITTED (a long-context mechanism; its sliding-window branch is §3 and its block selection has no counterpart here) |
| Sliding window | `window=W` mask, `RollingKVCache` ring of W slots with `slot_pos`; W = 64 at context 256; every layer windowed | Mistral 7B: W = 4096, rolling buffer cache (`mistral-inference` `RotatingBufferCache`), every layer; Gemma 2: W = 4096 alternating with global layers; Gemma 3: W = 1024, 5 local : 1 global; gpt-oss: W = 128 alternating | SAME (Mistral); the alternating layout is `--hybrid_pattern swa,swa,swa,gqa`, not run here |
| Gated DeltaNet block | `GatedDeltaNetLayer`: `in_proj_qkvz`, `in_proj_ba`, depthwise causal conv (width 4) on `[q, k, v]`, `l2norm` q/k, grouped keys (`H_k = 4`, `H_v = 8`, d = 64), `β = sigmoid(b)`, `log α = −exp(A_log)·softplus(a + dt_bias)`, per-head `RMSNorm(o) ⊙ silu(z)`, `out_proj` | `Qwen3NextGatedDeltaNet` (`modeling_qwen3_next.py`): identical structure with `H_k = 16`, `H_v = 32`, d = 128, conv width 4, `Qwen3NextRMSNormGated`; `fla.ops.gated_delta_rule` kernels | SAME (scale) |
| Delta-rule algorithms | `delta_rule_sequential` / `delta_rule_step` (recurrence), `delta_rule_chunked` (WY form with `solve_triangular`, chunk 64) | `fla/ops/gated_delta_rule/chunk.py` (`chunk_gated_delta_rule`: WY representation via forward substitution, chunk 64) and `fused_recurrent_gated_delta_rule` for decode | SAME (no fused kernel) |
| Hybrid | `hybrid_pattern="gdn,gdn,gdn,gqa"` tiled over 4 layers; plain GQA with 4 KV heads in the attention layer | Qwen3-Next: 3 Gated DeltaNet : 1 gated attention (GQA 16/2, output gate, RoPE on 25% of dims) over 48 layers plus MoE; Kimi Linear: 3 KDA : 1 MLA | SAME (ratio); SIMPLIFIED (no output gate, full RoPE, no MoE) |
| Positional encoding | RoPE θ = 10,000, table length 8192 for the optional extrapolation probe; none in GDN layers | Llama 3: θ = 500,000 with a frequency rescale for 128k; V3: YaRN; Qwen3-Next: partial RoPE in the attention layers | SIMPLIFIED (no long-context RoPE scaling; the probe shows *why* it is needed) |
| Training recipe | AdamW β 0.9/0.95, wd 0.01, cosine 1e-3 → 1e-4, 10k steps at 64×256, fp32 | Same optimiser family; bf16 / FP8 at trillions of tokens; linear layers tolerate 2-5× the LR of attention at the same size | SIMPLIFIED (scale, precision, no per-variant LR tuning) |
| Inference loop | `generate`: static / rolling / latent caches, fixed recurrent state, one forward per token, eager PyTorch | vLLM / SGLang: paged KV for GQA, MLA backends over the latent, hybrid attention + linear-state cache manager, CUDA graphs | SIMPLIFIED (no paging, no kernels; Module 1 has them for MHA) |
| Evaluation | Fixed-window val loss (optionally at 512 / 1024), `cache_bytes`, decode ms/step at batch 1 and 64, the scored showcase | Perplexity plus downstream benchmarks; needle-in-a-haystack for long context; serving throughput at fixed latency | SAME (loss, bytes, speed); OMITTED (downstream tasks) |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 GQA | `transformers` `modeling_llama.py` (`repeat_kv`, `num_key_value_groups`); Ainslie et al. 2023 §3 (conversion and uptraining) |
| §2 MLA | DeepSeek-V2 paper §2.1 (eqs. 1-12, absorption in §2.1.2); `modeling_deepseek_v3.py` (`kv_a_proj_with_mqa`, `kv_a_layernorm`, `kv_b_proj`, `q_a_proj`); DeepSeek-V3 `inference/model.py` (`attn_impl="absorb"`); FlashMLA; DeepSeek-V3.2 tech report (DSA indexer) |
| §3 SWA | `mistral-inference` `cache.py` (`RotatingBufferCache`); `modeling_gemma2.py` / `modeling_gemma3.py` (`sliding_window` on alternate layers); `transformers` `SlidingWindowCache` |
| §4 GDN | Gated DeltaNet paper §3-4 (eq. 6, WY representation); `fla/ops/gated_delta_rule/{chunk,fused_recurrent}.py`; `modeling_qwen3_next.py` (`Qwen3NextGatedDeltaNet`, `torch_chunk_gated_delta_rule` fallback) |
| §5 hybrid | `modeling_qwen3_next.py` (`layer_types`, `Qwen3NextDynamicCache` with per-layer conv/recurrent states); Kimi Linear report; vLLM `v1/core/kv_cache_utils.py` (hybrid KV groups) |

## Appendix B: extensions

- **Alternating local/global** (`--variant hybrid --hybrid_pattern swa,swa,swa,gqa`): Gemma 2/3's
  layout, measured against all-window and all-global at the same budget.
- **Gated attention + partial RoPE** in the hybrid's attention layer (Qwen3-Next): a sigmoid
  output gate from the same input and RoPE on a quarter of the head dims; both are a few lines
  in `GroupedQueryAttention`.
- **Mamba-2** as a second linear layer: replace the delta-rule write with `S_t = α_t S_{t-1} +
  k_t v_tᵀ` (no error term, so no triangular solve) and keep the chunk sweep; the
  sequential-vs-chunked test carries over unchanged. Nemotron-H and Jamba's layer.
- **MLA from MHA** (TransMLA, 2025): convert the base checkpoint's K/V projections into a
  low-rank latent by SVD of `[W_k ; W_v]` per layer, then uptrain, like §1's GQA conversion.
- **MLA in the engine**: give Module 1's `KVPool` a `(d_c + d_rope)`-wide "head" and run the
  absorbed path through paged attention; the cache size and the decode throughput at batch
  64-256 are the comparison DeepSeek's serving stack is built on.
- **Fused delta-rule kernel** in Triton: the intra-chunk step is a triangular solve plus a
  `C × C` matmul with a decay mask per head, the same shape as Module 1's prefill kernel with
  a different mask.

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 gqa | 3 |
| §2 mla | 4 |
| §3 swa | 2 |
| §4 gdn | 4 |
| §5 hybrid | 2 |
| §6 experiments | 4 |
| **Total** | **19** |
