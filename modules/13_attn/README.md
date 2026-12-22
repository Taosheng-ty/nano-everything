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

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Grouped-query attention](#1-grouped-query-attention) ·
[§2 Multi-head latent attention](#2-multi-head-latent-attention) ·
[§3 Sliding-window attention](#3-sliding-window-attention) ·
[§4 Gated DeltaNet](#4-gated-deltanet) ·
[§5 Hybrids and the full model](#5-hybrids-and-the-full-model) ·
[§6 Experiments](#6-experiments) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- derive the inference-cache size of any attention variant from its shapes and check it
  against real tensors (every variant's cache here is tested against a closed form);
- implement GQA so that it is bit-identical to multi-head attention when the head counts
  match, and convert an MHA checkpoint to GQA by mean pooling;
- implement MLA twice, the naive way and the absorbed way, and prove they agree, which is
  the identity DeepSeek's serving kernels rely on;
- build a sliding window as a mask plus a ring buffer whose memory never grows;
- implement the gated delta rule as a recurrence and as a chunked matmul algorithm with a
  triangular solve, and show the two are the same function;
- compose the layers into a hybrid and read a loss-per-byte table like a serving engineer.

**Budget.** Points are coding + written; hours assume you have done the base module.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 GQA | 3 + 2 | 2 | CPU |
| §2 MLA | 4 + 2 | 3 | CPU |
| §3 Sliding window | 2 + 1 | 1 | CPU |
| §4 Gated DeltaNet | 4 + 3 | 4 | CPU |
| §5 Hybrid | 2 + 1 | 1 | CPU |
| §6 Experiments | 4 | 2 + waiting | under 2 GPU-hours (one H200) |
| **Total** | **19 + 9 = 28** | ~13 | |

---

## 0. Why a researcher should build this

Every frontier model since 2023 changed the attention layer, and almost always for the same
reason: the KV cache. The base model keeps $2 L H d_h$ numbers per token at inference; at
Llama-2-7B shapes ($L = 32$, $H = 32$, $d_h = 128$) in fp16 that is 512 KiB per token, and a
32k-token sequence costs 17 GB *per sequence*, more than the model's 13.5 GB of weights.
Decode is memory-bound, so cache bytes are decode time, batch size, and context
length all at once. The variants in this module are the answers the field converged on in
2023–2025:

| Idea | Where it shows up in your experiments |
|---|---|
| GQA [2] | the cache shrinks by $H / H_{kv}$ with (at this scale) no measurable loss; how Ainslie converted an MHA checkpoint instead of retraining |
| MLA [3, 4] | a 7× smaller cache than MHA at *better* loss; why RoPE had to be "decoupled" so that $W_{uk}$ can be absorbed into the query |
| Sliding window [5, 6, 7] | $O(W)$ memory regardless of context; what the model loses when it cannot see past $W$ tokens, and why Gemma 2/3 alternate local and global layers |
| Gated DeltaNet [11, 12, 13] | $O(1)$ state per layer; a write that *erases* what was stored under a key (the delta rule) instead of adding to it; why the recurrence has a chunked matmul form at all |
| Hybrid [14, 15] | three linear layers per attention layer keep most of the linear layer's memory win and most of attention's loss |
| Length extrapolation (optional) | what happens at 2× and 4× the training context for RoPE attention vs a window vs a recurrence |

![Figure 1](results/fig_cache_layouts.png)

*Figure 1. What one layer keeps per token at inference, to scale, at this module's shapes
($d_\text{model} = 512$, $H = 16$, $d_h = 32$). MHA caches 16 K heads and 16 V heads of 32
numbers; GQA-4 caches 4 of each; MLA caches one 128-wide latent and one 16-wide rotated key;
the window caches the same as MHA but for at most 64 tokens; Gated DeltaNet caches nothing
per token, only a fixed $8 \times 64 \times 64$ state.*

Nothing else changes. Embeddings, RMSNorm, SwiGLU, the LM head, the training loop and the
checkpoint format are the base model's; the base checkpoint loads into the MHA variant
bit-for-bit and into the GQA variant after mean-pooling its KV heads.

**Recommended path.** §1 → §2 → §3 → §4 → §5, then §6. §2 (MLA) and §4 (Gated DeltaNet)
carry the most points and the most insight; §3 is short.

---

## 1. Setup

```
nano_everything/attn/skeleton.py     ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/attn/reference.py    ← full solution; peek only after a section passes
nano_everything/attn/train.py        ← train / eval / play / compare / bench CLI (§6, Try it)
modules/13_attn/experiments.sh       ← the reference runs of §6, back to back
modules/13_attn/make_results.py      ← builds modules/13_attn/results.md and its figures from the runs
modules/13_attn/make_showcase.py     ← scored side-by-side gallery (modules/13_attn/results/showcase.md)
modules/13_attn/make_figures.py      ← Figures 1 and 2 of this handout
modules/13_attn/make_skeleton.py     ← regenerates the skeleton from the reference
modules/13_attn/test_attn.py         ← the grader, one group per section
modules/13_attn/README.md            ← this handout (handout.pdf is the same text typeset)
modules/13_attn/results.md           ← numbers and figures from the reference runs
```

Select the implementation with an environment variable:

```bash
ATTN_IMPL=skeleton  python -m pytest modules/13_attn/test_attn.py -k "gqa or convert"   # your code
ATTN_IMPL=reference python -m pytest modules/13_attn/test_attn.py                      # sanity check the grader
```

The model always comes from `nano_everything.core.modules` (the base model). Tests run on CPU in
about five seconds at toy sizes ($d_\text{model} = 64$, 4 heads).

**Workflow.** Read the section, open the functions it names in `attn/skeleton.py`. Each stub
has a docstring that is the spec (arguments with shapes, return value, pitfalls the tests
catch) and a `# TODO` block listing the steps the reference takes and the grader command.
Implement, run the `-k` filter, repeat. A section's filter also selects
`test_cached_decode_matches_full_forward[<variant>]`, the end-to-end cached-decode check for
that variant (the model and cache plumbing around your mixer are given), so expect it in the
list. Each section ends with a *Notice*: the researcher's takeaway. Written parts of a problem go in a notebook or text file of your own; the answers
are in Appendix D, so check yourself only after writing.

**Notation.** $B$ batch, $T$ tokens in the current forward, $S$ keys attended over (equal to
$T$ without a cache), $L$ layers, $H$ query heads, $H_{kv}$ key/value heads,
$d_h = d_\text{model} / H$ head width, $W$ window length, $C$ chunk length. Vectors are columns;
$x_t \in \mathbb{R}^{d_\text{model}}$ is the input to the layer at position $t$.

**Cache accounting used throughout.** The base model has $d_\text{model} = 512$, $H = 16$ heads of
$d_h = 32$, $L = 4$ layers. What one layer must keep per token (fp32, 4 bytes per number):

| mixer | numbers per token per layer | bytes/token, 4 layers | ratio to MHA |
|---|---|---|---|
| MHA (16 KV heads) | $2 \cdot 16 \cdot 32 = 1024$ | 16,384 | 1 |
| GQA, 4 KV heads | $2 \cdot 4 \cdot 32 = 256$ | 4,096 | 1/4 |
| MLA, $d_c = 128$, $d_r = 16$ | $128 + 16 = 144$ | 2,304 | 1/7.1 |
| sliding window $W = 64$ | $1024 \cdot \min(T, 64) / T$ | ≤ 16,384, bounded at 64 tokens | → 0 as $T$ grows |
| Gated DeltaNet ($H_v = 8$, $d = 64$) | state $H_v d^2 = 32{,}768$ + conv $3 \cdot 1024$, independent of $T$ | 0.55 MiB total, 0 per token | → 0 |

(MQA, one KV head, is GQA with `num_kv_heads = 1`: 64 numbers per token per layer, 1/16 of
MHA; it is not trained separately here.) `cache_bytes(cfg, L, d_model, T)` in the reference
computes this closed form; every test that builds a real cache compares the tensors' bytes
against it.

---

## §1 Grouped-query attention

**Background.** The base model's causal attention computes, per head $h$ and query position $t$,

```math
o_{t,h} = \sum_{j \le t} \mathrm{softmax}_j\!\left(\frac{q_{t,h} \cdot k_{j,h}}{\sqrt{d_h}}\right) v_{j,h},
\qquad q_{t,h} = W_{q,h} x_t,\; k_{j,h} = W_{k,h} x_j,\; v_{j,h} = W_{v,h} x_j,
\qquad (1)
```

and at inference every $k_{j,h}, v_{j,h}$ of the prefix is cached, $2 H d_h$ numbers per token
per layer. Multi-query attention [1] shares one K and one V head across all query heads;
grouped-query attention [2] interpolates: $H_{kv}$ KV heads, each shared by $r = H / H_{kv}$
query heads,

```math
k_{j,h} = k_{j,\lfloor h / r \rfloor}, \qquad v_{j,h} = v_{j,\lfloor h / r \rfloor},
\qquad \text{cache per token per layer} = 2 H_{kv} d_h .
\qquad (2)
```

Llama 3 (8 KV heads for 32–128 query heads) [16], Mistral [5], Qwen2/3, Gemma 2/3 [6, 7] and
gpt-oss all use it; it is the default attention of 2024–2025 dense models. The quality cost
is small because K and V are the low-information part of attention (the query decides *what*
to look for; the keys mostly need to be distinguishable), and the cache shrinks by exactly
$H / H_{kv}$. Ainslie's second contribution matters as much as the first: an existing MHA
checkpoint can be *converted* by mean-pooling the K/V projection heads of each group,

```math
W_{k,g}^{\text{GQA}} = \frac{1}{r} \sum_{i = 0}^{r-1} W_{k,\, g r + i}, \qquad g = 0, \dots, H_{kv} - 1,
\qquad (3)
```

and the same for $W_v$, then "uptrained" for a few percent of the original compute.

**Spec.** `GroupedQueryAttention(d_model, num_heads, num_kv_heads, rope, window=None)`:
`q_proj: d → d`, `k_proj, v_proj: d → H_kv · d_h`, `output_proj: d → d`, the same parameter
names as `modules.MultiHeadSelfAttention` so the base checkpoint loads when $H_{kv} = H$.
`forward(x, token_positions=None, cache=None)`: project, split heads, RoPE on q and k, write
k/v into the cache when given (`StaticKVCache.update`), `repeat_interleave` each KV head
$H / H_{kv}$ times along the head axis, build the mask with `attention_mask(q_pos, k_pos,
window)` (True = may attend; equals `torch.tril` when positions are `arange(T)`), attend with
`scaled_dot_product_attention`, merge heads, project out. `StaticKVCache` pre-allocates
`(B, H_kv, max_len, d_h)` for k and v and writes at absolute positions; `num_bytes` counts
only the filled tokens. `convert_mha_to_gqa(state_dict, H, H_kv)` mean-pools
`k_proj` / `v_proj` over each group of $H / H_{kv}$ consecutive heads and leaves everything else.

> **Problem (gqa): Grouped-query attention and its cache (3 + 2 points)**
>
> (a) Implement `attention_mask`, `StaticKVCache.update`, `GroupedQueryAttention.forward`
> and the MHA / GQA rows of `cache_bytes` (2 points). **Deliverable:** code in
> `nano_everything/attn/skeleton.py` passing
> ```bash
> ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py -k "(gqa and not convert) or mha_variant or attention_mask"
> ```
> `test_gqa_equals_mha_bit_for_bit_when_kv_heads_equal_heads` is exact: with $H_{kv} = H$
> your layer must produce the *same tensor* as the base model's attention, not an
> approximation. `test_gqa_kv_cache_bytes_match_formula` fills a real cache and checks its
> byte count against $2 H_{kv} d_h T B \cdot 4$ and against the `cache_bytes` closed form.
>
> (b) Implement `convert_mha_to_gqa` (eq. 3) (1 point). **Deliverable:** code passing
> `-k "convert"`; `test_convert_mha_to_gqa_mean_pools_groups` checks one group by hand and
> loads the converted state dict into a GQA model strictly.
>
> (c) *Written: cache accounting at Llama-3-70B shapes* (2 points). Llama 3 70B has
> $L = 80$, $H = 64$, $H_{kv} = 8$, $d_h = 128$, and serves 128k ($2^{17}$) token contexts in
> bf16. Compute the KV-cache bytes per token and the cache for one full-length sequence,
> for the real GQA model and for a hypothetical MHA version. The weights take 140 GB; on a
> node with $8 \times 80$ GB, how many full-length sequences fit alongside them in each case?
> **Deliverable:** a table with four entries (bytes/token and bytes/sequence, for GQA and for
> MHA) and a one-to-two sentence answer to the capacity question.

**Notice.** `repeat_interleave`, not `repeat`. Query heads $g r, \dots, g r + r - 1$ must share KV
head $g$; `repeat` would give head $h$ the KV head $h \bmod H_{kv}$, which is a different (and
also valid) grouping, but then `convert_mha_to_gqa`'s mean-pooling of *consecutive* heads
would pool the wrong ones, and Llama checkpoints converted with HF's `repeat_kv` would load
with the wrong pairing. Conventions like this are where "same architecture" models silently
diverge. Then notice that the repeat is a view-then-copy in PyTorch: production kernels
(FlashAttention, vLLM's paged attention) never materialise the repeated K/V; they index the
shared head directly, which is where GQA's memory saving becomes a bandwidth saving too.

---

## §2 Multi-head latent attention

**Background.** DeepSeek-V2 [3] asked a different question: not "how many KV heads" but
"how many numbers per token". MLA compresses each token's K and V into one latent of
dimension $d_c$ (512 in V2/V3, against $H d_h = 16{,}384$ for MHA) and up-projects per head:

```math
c_j = \mathrm{RMSNorm}(W_{dkv} x_j) \in \mathbb{R}^{d_c}, \qquad
k^{\text{nope}}_{j,h} = W_{uk,h} c_j, \qquad v_{j,h} = W_{uv,h} c_j .
\qquad (4)
```

Only $c_j$ is cached. The catch is RoPE [23]: it multiplies $k$ by a position-dependent rotation
$R_j$, so if the whole key were rotated the up-projection could not be pulled out of the dot
product. MLA therefore keeps a small *decoupled* rotated part: one shared rotated key of
dimension $d_r$ (64 in V2/V3) that is cached alongside $c_j$, and a per-head rotated query part,

```math
k^{\text{rope}}_j = R_j W_{kr} x_j \in \mathbb{R}^{d_r}, \qquad
q_{t,h} = \big[\, q^{\text{nope}}_{t,h} \,;\, R_t\, q^{\text{rope}}_{t,h} \,\big] = \big[\, W_{q,h} x_t \,\big]_{\text{split}},
\qquad (5)
```

```math
s_{t,j,h} = \frac{ q^{\text{nope}}_{t,h} \cdot W_{uk,h} c_j \;+\; (R_t q^{\text{rope}}_{t,h}) \cdot k^{\text{rope}}_j }{\sqrt{d_h + d_r}} .
\qquad (6)
```

DeepSeek-V3, V3.1, V3.2 and Kimi K2 (1T parameters, 2025) [4, 17] all keep this layer unchanged.

At inference the up-projections are **absorbed**. Because $W_{uk,h}$ does not depend on the
position,

```math
q^{\text{nope}}_{t,h} \cdot W_{uk,h} c_j = \big(W_{uk,h}^{\!\top} q^{\text{nope}}_{t,h}\big) \cdot c_j
\qquad\text{and}\qquad
\sum_j p_{t,j,h}\, W_{uv,h} c_j = W_{uv,h} \Big(\sum_j p_{t,j,h}\, c_j\Big),
\qquad (7)
```

so the query is mapped into latent space once per step and dotted with the cached latents,
and attention runs over latents with $W_{uv}$ applied once to the result. Per-head K and V
never exist. This module keeps the V2-Lite form (no query compression; V2/V3 also compress q
through $d_c' = 1536$), with $d_c = 128 = 4 d_h$ and $d_r = 16 = d_h / 2$, the V2 ratios at
$d_h = 32$.

**Spec.** `MultiHeadLatentAttention(d_model, num_heads, d_c, d_rope, rope)` with `wq: d →
H·(d_h + d_rope)`, `wdkv: d → d_c + d_rope` (one matrix for the latent and the RoPE key, as
HF's `kv_a_proj_with_mqa`), `kv_norm = RMSNorm(d_c)`, `wuk, wuv: d_c → H·d_h`, `wo`.
`_latents` projects q, splits `q_nope / q_rope`, applies RoPE (a `RotaryPositionalEmbedding`
over `d_rope` dims) to `q_rope` and to the single-head `k_rope`, normalises `c`, and writes
`(c, k_rope)` into the `LatentKVCache` when given. `forward(..., absorb=False)` materialises
`k = [W_uk c ; k_rope]` and `v = W_uv c` per head and calls `scaled_dot_product_attention`;
`absorb=True` computes `q_abs = W_ukᵀ q_nope` per head, the two score terms against `c` and
`k_rope`, the masked softmax, `o_c = p · c`, then `W_uv` per head. Both end with `wo`.

> **Problem (mla): Multi-head latent attention, naive and absorbed (4 + 2 points)**
>
> (a) Implement `LatentKVCache.update`, `MultiHeadLatentAttention._latents` and
> `MultiHeadLatentAttention.forward` for both values of `absorb`, and the MLA row of
> `cache_bytes` (4 points). **Deliverable:** code passing
> ```bash
> ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py -k mla
> ```
> `test_mla_absorbed_equals_naive` requires the two paths to agree to 1e-5, including when
> decoding one token at a time through the latent cache. `test_mla_rope_is_decoupled_and_shared`
> checks that the cached latent does not change when the same tokens are placed at other
> positions (position lives only in $k^{\text{rope}}$) and that $k^{\text{rope}}$ has one head.
>
> (b) *Written: FLOPs versus bytes at DeepSeek-V3 shapes* (2 points). DeepSeek-V3 has
> $H = 128$, $d_h = 128$, $d_c = 512$, $d_r = 64$. For one decode step of one layer with
> $S = 32{,}768$ cached tokens, count the multiply-accumulates of (i) the naive path (up-project
> every cached latent to K and V, then attend), (ii) the absorbed path (eq. 7), and (iii)
> plain MHA attention over a materialised K/V cache with the same $H$ and $d_h$. Then give
> the cache bytes read per step (bf16) for (ii) and (iii). **Deliverable:** the five numbers
> with the formula used for each, and one sentence on why (ii) is the one DeepSeek serves
> although it does more arithmetic than (iii).

**Notice.** Count what the absorbed path costs per decode step. Naive: up-project *all* $S$
cached latents into $H d_h$ keys and values ($2 S d_c H d_h$ MACs), then attend.
Absorbed: project one query into $H d_c$ and attend over $S$ latents of width $d_c$
($S H (d_c + d_r)$ for scores and $S H d_c$ for values). With $d_c = 4 d_h$ the absorbed
path does about 4× the attention FLOPs of MHA per token *but reads 7× fewer cache bytes*,
and decode is bandwidth-bound, so it wins. This trade (more FLOPs for fewer bytes) is the
whole design philosophy of MLA, and it is why DeepSeek's serving stack treats MLA as MQA with
a $d_c + d_r = 576$-wide head: FlashMLA and vLLM's MLA backend attend over the latent
directly, exactly as `absorb=True` does here. DeepSeek-V3.2's sparse attention [18]
(Appendix A) is built on the same cached latent: a lightning indexer picks the top-k latents
per query, and the absorbed path attends over only those.

---

## §3 Sliding-window attention

**Background.** Longformer [8] and the Sparse Transformer [9] made attention local; Mistral 7B
[5] made it the default for a dense LM ($W = 4096$) with a *rolling buffer* cache of $W$ slots,
so memory is $O(W)$ regardless of context. The mask is the only change to attention: query
$t$ sees keys $j$ with

```math
0 \le t - j < W, \qquad \text{i.e. } j \in \{\, t - W + 1, \dots, t \,\}.
\qquad (8)
```

Information still propagates: after $L$ layers a token has seen up to $L (W - 1) + 1$
positions, through the hidden states. Gemma 2 alternates local ($W = 4096$) and global
layers, Gemma 3 uses $W = 1024$ with 5 local layers per global one [6, 7], and gpt-oss
alternates too, so that some layers keep a full view.

**Spec.** `attention_mask(q_pos, k_pos, window=W)` adds `q - k < W`. `GroupedQueryAttention`
with `window=W` uses that mask and a `RollingKVCache` of $W$ slots: token $p$ lives in slot
$p \bmod W$; `slot_pos` remembers which absolute position each slot holds (−1 = empty).
`update(k, v, positions)` returns the keys to attend over, the buffer's previous contents
plus the new tokens with their positions (so a prefill longer than $W$ still sees every key it
is allowed to), then writes the new tokens into the ring (at most the last $W$ of them). The
mask, being position-based, handles empty slots, out-of-window slots and the ring's
arbitrary order.

> **Problem (swa): Sliding-window attention with a rolling cache (2 + 1 points)**
>
> (a) Implement the window term of `attention_mask`, `RollingKVCache.update` and the SWA row
> of `cache_bytes` (2 points). **Deliverable:** code passing
> ```bash
> ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py -k "swa or rolling or attention_mask"
> ```
> `test_swa_with_window_at_least_seq_equals_mha` is exact (bit-for-bit with the base model
> when $W \ge T$); `test_rolling_cache_is_bounded_by_window` decodes 20 tokens through a $W = 6$
> ring and requires the cache to stay at exactly $2 H d_h \cdot 6$ numbers.
>
> (b) *Written: receptive field* (1 point). Mistral 7B has 32 layers and $W = 4096$. What is
> the farthest position (in tokens) the last layer's output at position $t$ can depend on, and
> how does Gemma 3's 5 : 1 local/global layout change the answer? **Deliverable:** the number
> and a one-to-two sentence response.

**Notice.** The ring buffer is why RoPE is applied *before* caching in every real system:
a cached key carries its absolute position inside its rotation, so a slot can be reused for a
token $W$ positions later without rewriting anything else. If RoPE were applied at attention
time, every decode step would re-rotate the whole window. Compare with Module 1
(`modules/01_engine/README.md`), where the same fact (K/V are a pure function of the prefix) is
what makes prefix caching possible. In §6 you will see what the window costs: at $W = 64$ and
context 256 the loss is visibly worse than full attention, and the optional
length-extrapolation probe shows the flip side: a windowed model's loss does *not* degrade
beyond the training context, because it never sees a relative distance it was not trained on.
Gemma's alternating layout is one config flag away (`--variant hybrid --hybrid_pattern
swa,swa,swa,gqa`).

---

## §4 Gated DeltaNet

**Background.** Linear attention [10] replaces the softmax with a running sum: a state
$`S_t = \sum_{j \le t} k_j v_j^{\!\top} \in \mathbb{R}^{d_k \times d_v}`$ and an output
$`o_t = S_t^{\!\top} q_t`$. Its problem is that writes only ever *add*: storing a new value under
an old key leaves the old value in the sum. DeltaNet [11] writes the *error* instead,

```math
S_t = \big(I - \beta_t k_t k_t^{\!\top}\big) S_{t-1} + \beta_t k_t v_t^{\!\top},
\qquad (9)
```

which for $\beta_t = 1$ and unit-norm $k_t$ erases whatever was stored under $k_t$ and inserts
$v_t$ (one step of online gradient descent on the key-value regression; with
$S \in \mathbb{R}^{d_k \times d_v}$ and read-out $`S^{\!\top} q`$, the projector acts on the key side). Gated DeltaNet [12]
adds Mamba-2's scalar forget gate $\alpha_t \in (0, 1)$ [13] in front of the state. Writing
$u_t$ for the error, the recurrence the layer runs is

```math
u_t = \beta_t\big(v_t - \alpha_t S_{t-1}^{\!\top} k_t\big), \qquad
S_t = \alpha_t S_{t-1} + k_t u_t^{\!\top}, \qquad
o_t = S_t^{\!\top} q_t .
\qquad (10)
```

It is the linear layer Qwen3-Next (2025, 3 Gated DeltaNet layers per attention layer, 80B
total / 3B active) [14] and Kimi Linear (2025, a DeltaNet variant with channel-wise gates)
[15] ship; Mamba-2 (Nemotron-H) and the original Mamba (Jamba [20]) are the other production
choices and differ only in the write rule. With $g_t = \sum_{i \le t} \log \alpha_i$ the recurrence unrolls to
*attention over errors with a decay mask*,

```math
o_t = e^{g_t}\, S_0^{\!\top} q_t + \sum_{j \le t} e^{\,g_t - g_j}\, (q_t \cdot k_j)\, u_j ,
\qquad (11)
```

and the errors inside a chunk solve a unit lower-triangular linear system (the "WY
representation" of a product of Householder-like factors [19]), because $u_t$ depends on the
state after the earlier tokens of the same chunk:

```math
(I + A)\, u = \beta \odot V - \mathrm{diag}(\beta e^{g})\, K S_0, \qquad
A_{tj} = \beta_t\, e^{\,g_t - g_j}\, (k_t \cdot k_j) \;\; (j < t), \; A_{tj} = 0 \;\; (j \ge t),
\qquad (12)
```

where $u$, $V$ and $K$ stack the chunk's $u_t$, $v_t$ and $k_t$ as rows ($C \times d$). The right-hand
side depends on $S_0$, so the solve is split into two state-free solves: $U = (I + A)^{-1} (\beta \odot V)$
and $W = (I + A)^{-1} \mathrm{diag}(\beta e^{g}) K$ (what `fla` calls the pseudo-values and
pseudo-keys), and $u = U - W S_0$ once $S_0$ is known. So the chunked algorithm is: build $A$,
solve for $U$ and $W$ once per chunk, then sweep the chunks carrying the state,

```math
\begin{aligned}
u &= U - W S_0, &\qquad O &= (e^{g} \odot Q)\, S_0 + (M \odot Q K^{\!\top})\, u, \\
S_C &= e^{g_C} S_0 + K^{\!\top}\big(e^{\,g_C - g} \odot u\big), &\qquad M_{tj} &= e^{\,g_t - g_j}\,[j \le t] .
\end{aligned}
\qquad (13)
```

![Figure 2](results/fig_chunked_delta.png)

*Figure 2. The chunked form as a masked $L \times L$ matrix (4 chunks of 8). Diagonal blocks are
solved exactly with one unit-triangular solve each; the contribution of earlier chunks
arrives through the carried state $S$ (red arrows); the upper triangle is masked before the
exponential so that no $e^{g_t - g_j}$ with $g_t > g_j$ is ever formed.*

The rest of the block is Qwen3-Next's: one projection to $[q, k, v, z]$ and one to $[b, a]$, a
short causal depthwise conv on $[q, k, v]$, L2-normalised $q$ and $k$ (so $`k k^{\!\top}`$ is a
projector and $`I - \beta k k^{\!\top}`$ cannot blow up), keys grouped like GQA ($H_k$ key heads
repeated to $H_v$ value heads), $\beta = \sigma(b)$,
$\log \alpha = -\exp(A_{\log}) \cdot \mathrm{softplus}(a + \text{dt\textunderscore bias})$, a per-head
RMSNorm gated by $\mathrm{silu}(z)$, and an output projection. Inference keeps
$S \in \mathbb{R}^{H_v \times d \times d}$ and the last three conv inputs: a fixed state, no
cache growth at all.

**Spec.** `delta_rule_sequential(q, k, v, log_alpha, beta, initial_state)` is the oracle: a
Python loop over time (`q, k (B, L, H, d_k)` with k unit-norm and q unit-norm times
$d_k^{-1/2}$, `v (B, L, H, d_v)`, `log_alpha, beta (B, L, H)`). `delta_rule_step` is one
iteration of it with no sequence axis. `delta_rule_chunked(q, k, v, log_alpha, beta, chunk,
initial_state)` is eqs. 12–13: pad to a multiple of `chunk` with $\beta = 0$ and
$\log \alpha = 0$, cumulative $g$ per chunk, the decay mask $M$ (mask *before* the `exp`: above the
diagonal $g_t - g_j > 0$ can overflow, and $\exp'(\infty) \cdot 0 = \text{NaN}$ in the backward
pass), `torch.linalg.solve_triangular(..., unitriangular=True)` for $U$ and $W$, then the chunk
sweep. `GatedDeltaNetLayer.forward`: projections, conv (`_conv`, given: it also maintains the
conv state), `silu`, split, `l2norm`, grouped repeat, scale q, $\beta$ and $\log \alpha$, then the
chunked form when training, the chunked form *from the cached state* for a multi-token
prefill, `delta_rule_step` for a single token; gated per-head norm, `out_proj`.

> **Problem (gdn): The gated delta rule, recurrent and chunked (4 + 3 points)**
>
> (a) Implement `delta_rule_step`, `delta_rule_sequential`, `delta_rule_chunked`,
> `GatedDeltaNetLayer.forward` and the GDN row of `cache_bytes` (4 points). **Deliverable:**
> code passing
> ```bash
> ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py -k "delta or l2norm or gdn"
> ```
> `test_delta_rule_erases_and_replaces` is the mechanism: with $\beta = 1$ two writes under the
> same key leave only the second value, and an orthogonal key is untouched.
> `test_delta_chunked_equals_sequential` runs chunk sizes 1, 5, 16 and 64 on a length-37
> sequence (so padding is exercised) and compares outputs and final states to the loop;
> `test_gdn_layer_cached_decode_matches_parallel_and_state_is_constant` prefills 7 tokens and
> decodes 13 through the state, requiring equality with the parallel forward and a byte
> count that does not move.
>
> (b) *Written: erase and insert* (2 points). Take $\alpha_t = 1$, $\beta_t = 1$ and a unit
> vector $k$. Starting from $S_0$, write $(k, v_1)$ then $(k, v_2)$ with eq. 9 (equivalently eq.
> 10). Show that $`S_2^{\!\top} k = v_2`$ regardless of $S_0$ and $v_1$, and that for any $k'$
> with $k' \cdot k = 0$, $`S_2^{\!\top} k' = S_0^{\!\top} k'`$. Then say in one sentence what the
> same two writes leave in a plain linear-attention state ($`S_t = S_{t-1} + k_t v_t^{\!\top}`$).
> **Deliverable:** a derivation of at most ten lines plus the sentence.
>
> (c) *Written: state versus cache at Qwen3-Next shapes* (1 point). Qwen3-Next's Gated
> DeltaNet layers have $H_v = 32$ value heads of $d = 128$; its attention layers are GQA
> with 2 KV heads of $d_h = 256$. How many tokens of one attention layer's KV cache equal the
> size of one Gated DeltaNet layer's state $S$? **Deliverable:** the number and the formula.

**Notice.** `chunk = 1` turns the chunked algorithm into the sequential form (every block is
1×1, the inter-chunk sweep does all the work); `chunk = L` turns it into one triangular solve
plus one quadratic attention with a decay mask. The chunk length is a pure speed knob between
the two, which is why Gated DeltaNet trains at matmul speed and decodes at RNN speed from the
*same* parameters; `fla`'s Triton kernel is this algorithm with the triangular solve written
as forward substitution. Now look at the state: $H_v d^2 = 32{,}768$ numbers per layer here,
the size of 32 tokens of MHA cache, and it never grows. That is the linear-layer bargain: the
model must decide at write time what to keep, with no way to look back, and the delta rule is
what makes "keep" and "overwrite" expressible at all. In §6 the layer sits behind attention at
the training context on a task with exact recall of names and objects, which is why
Qwen3-Next and Kimi Linear use it in *hybrids* (§5) rather than alone.

---

## §5 Hybrids and the full model

**Background.** Qwen3-Next (3 Gated DeltaNet : 1 gated attention) [14], Kimi Linear (3 KDA : 1
MLA) [15], Jamba (7 Mamba : 1 attention) [20], Nemotron-H and MiniMax-01 all interleave a
linear-time layer with occasional full attention: the linear layers carry most of the
sequence cheaply and the attention layers give exact recall where it is needed. The cache is
then a few attention layers' KV plus a fixed recurrent state,

```math
\text{numbers}(T) = \underbrace{n_{\text{attn}} \cdot 2 H_{kv} d_h T}_{\text{grows with } T}
\;+\; \underbrace{n_{\text{lin}} \cdot \big(H_v d^2 + (d_{\text{conv}} - 1)(2 H_k d + H_v d)\big)}_{\text{constant}} .
\qquad (14)
```

per sequence, times the bytes per number (4 in fp32, 2 in bf16); `cache_bytes` is this formula.

**Spec.** `AttnConfig.layer_kinds(num_layers)` tiles `hybrid_pattern` over the layers (the
default `"gdn,gdn,gdn,gqa"` is Qwen3-Next's ratio). `AttnLM` subclasses the base
`TransformerLM`, replaces `layers[i].attn` with the mixer of kind `i`, and re-implements
`forward(ids, token_positions=None, caches=None)` only to thread one cache object per layer
and advance `caches.pos`. `new_caches(batch, max_len)` asks every mixer for its cache;
`ModelCache.num_bytes` sums them. `generate(model, ids, max_new, temperature, top_p)` prefills
into fresh caches, switches MLA to the absorbed path, and decodes token by token. Most of this
is given; what the tests check is that *your* mixers compose.

> **Problem (hybrid): Composing the mixers (2 + 1 points)**
>
> (a) Make every variant decode through its cache exactly as it trains (2 points).
> **Deliverable:** all of
> ```bash
> ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py -k "hybrid or cached_decode_matches_full or cache_bytes_ordering or generate"
> ```
> `test_cached_decode_matches_full_forward` is parametrised over all six variants: prefill 10
> tokens, decode 14 through the caches, compare with the uncached forward to 1e-4, and compare
> `caches.num_bytes()` with `cache_bytes(...)`. `test_generate_uses_caches_and_reports_bytes`
> requires greedy decoding through the caches to equal greedy decoding by recomputing the
> whole prefix every step.
>
> (b) *Written: a 256k-context budget* (1 point). Qwen3-Next-80B has 48 layers in the 3 : 1
> pattern, attention layers with 2 KV heads of $d_h = 256$, Gated DeltaNet layers with
> $H_v = 32$, $d = 128$ (ignore the conv state), bf16. Use eq. 14 to give the inference memory
> for one 262,144-token sequence, and the same number if all 48 layers were that attention.
> **Deliverable:** the two numbers in GB and one sentence.

**Notice.** `cache_bytes` at 32k tokens for the six variants (fp32, 4 layers, one sequence):
MHA 512 MiB, GQA-4 128 MiB, MLA 72 MiB, SWA 1 MiB (bounded at $W$), hybrid 32 MiB + 0.4 MiB of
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
parameter count is whatever the real design gives at $d_\text{model} = 512$ (table), so GQA has 7%
fewer parameters than MHA, MLA 3.3% fewer, the hybrid 1.6% fewer, and the window and Gated
DeltaNet are within 0.3%. Validation loss is the mean over a
fixed, seeded set of windows holding 1.6M tokens, identical for every run and context length.
The tokenized TinyStories ids come from `data/dlm/` (`python -m nano_everything.core.prepare_tinystories`).

```bash
# the reference runs, back to back (under two hours on one H200); ATTN_STEPS=5000 halves it
bash modules/13_attn/experiments.sh          # → data/attn/runs/<run>/{metrics.jsonl,final.json,final.pt}, data/attn/ckpt/<variant>.pt
python modules/13_attn/make_results.py       # → modules/13_attn/results.md + figures
```

Each line of `modules/13_attn/experiments.sh` is one `attn/train.py` invocation. Runs checkpoint
every 1000 steps to `ckpt.pt` and resume from it if restarted.

> **Problem (experiments): Six matched variants and a conversion (4 points)**
>
> Run the six matched variants (`mha`, `gqa` with 4 KV heads, `mla`, `swa` with $W = 64$, `gdn`,
> `hybrid` 3 GDN : 1 GQA) and the conversion pair (base MHA checkpoint → GQA-4 by mean
> pooling, uptrained 1k steps, against the MHA checkpoint continued for 1k steps).
> **Deliverable:** `modules/13_attn/results.md` with the table (val loss, cache bytes per token
> at 256 and total at 32k, decode ms per step at batch 1 and 64 from `python -m nano_everything.attn.train bench`) and
> the figures, plus one paragraph each on: (a) GQA vs MHA and the conversion, (b) MLA against
> GQA at similar cache size, (c) what the window costs, (d) Gated DeltaNet and the hybrid
> against attention, with the honest caveats on parameter counts, single-seed noise and
> eager-PyTorch decode timings. Optional: the length-extrapolation probe (`eval --contexts
> 256,512,1024`; the training script already records it).

**Results from the reference runs** (full table and figures in `modules/13_attn/results.md`):

| variant | params (total / mixer) | val loss | cache B/token @256 | cache @32k | decode ms/step, batch 1 / 64 |
|---|---|---|---|---|---|
| MHA, 16 KV heads | 22.7M / 4.19M | 1.4617 | 16,384 | 512 MiB | 6.4 / 7.1 |
| GQA, 4 KV heads | 21.1M / 2.62M | 1.4767 | 4,096 | 128 MiB | 6.6 / 7.6 |
| MLA, $d_c$ 128 + $d_r$ 16 | 21.9M / 3.44M | 1.4775 | 2,304 | 72 MiB | 8.6 / 8.1 |
| sliding window $W = 64$ | 22.7M / 4.19M | 1.4776 | 4,096 (bounded) | 1 MiB | 7.2 / 7.1 |
| Gated DeltaNet | 22.8M / 4.25M | **1.4384** | 2,240 (fixed state) | 0.55 MiB | 6.1 / 6.5 |
| hybrid 3 GDN : 1 GQA | 22.3M / 3.84M | **1.4383** | 2,704 | 32 MiB | 6.4 / 6.5 |
| base MHA ckpt (20k steps, batch 64) + 1k steps | 22.7M / 4.19M | 1.2856 (1.2749 before) | 16,384 | 512 MiB | |
| base ckpt → GQA-4 by mean pooling + 1k steps | 21.1M / 2.62M | 1.4907 (5.1236 before) | 4,096 | 128 MiB | |

Optional length probe, val loss at context 512 / 1024 for models trained at 256: MHA 2.04 / 3.13,
GQA 1.78 / 2.88, MLA 2.72 / 4.09, window 1.43 / 1.41, Gated DeltaNet 1.39 / 1.36, hybrid 1.42 / 1.50.
The cache-at-32k column is `cache_bytes` (fp32, one sequence); the single-seed noise floor on this
recipe is about 0.01 nats (Module 9 measured it on the same data).

- (a) *GQA-4 costs 0.015 nats against MHA*, at the edge of the noise floor, for a quarter of the
  cache and 7% fewer parameters: the standard finding, and why every 2024–2025 dense model
  ships GQA. *Conversion* is not free: mean-pooling the base checkpoint's KV heads alone
  raises its loss from 1.27 to 5.12 (the pooled keys no longer match the queries), and 1k
  uptraining steps (5% of the base run) bring it back to 1.49, within 0.014 of the GQA model
  trained from scratch for 10k steps but still 0.2 nats behind the continued MHA control.
  Ainslie's 5% recovers the full quality at T5 scale with a much longer original schedule; at
  this scale the conversion buys a GQA model for a tenth of the from-scratch steps, not a free
  one.
- (b) *MLA matches GQA-4* (1.4775 vs 1.4767) with 56% of its cache and a seventh of MHA's. It
  does not beat MHA here (+0.016 nats); DeepSeek-V2's "better than MHA" result is at 236B
  parameters with $d_c = 512$, and nothing at 22M parameters should be expected to reproduce
  it. What does reproduce is the shape of the trade: the same loss as the KV-sharing
  alternative at a fraction of the bytes, paid for in FLOPs on the absorbed path (the slowest
  decode step in the table, 8.6 ms at batch 1 in eager PyTorch).
- (c) *The window costs the same 0.016 nats as GQA and MLA* at the training context, which
  says more about TinyStories than about windows: a 64-token window covers most of what a
  children's-story token depends on. What the window buys shows in the optional probe. At
  2–4× the training context the full-attention models fall apart (MHA 1.46 → 3.13, GQA →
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
  small scale (Gated DeltaNet §4, Mamba-2 §9) use similar settings, and the same papers show
  the gap closing or reversing on recall-heavy tasks, which is why Qwen3-Next keeps one
  attention layer in four. The probe shows the two components of the hybrid: pure GDN keeps
  improving with context (1.36 at 1024, no positions to extrapolate) while the hybrid's one
  GQA layer drags it to 1.50. Decode steps in this eager loop are within 2.5 ms of each other
  (launch-bound at 4 layers); the linear and hybrid variants are the fastest at batch 64 and
  the only ones whose per-token memory does not grow.

**Notice.** Read the cache column and the loss column together, because the real question is
never "which variant is best" but "how much loss per byte saved". At this scale GQA-4, MLA and
the $W = 64$ window each cost about 0.015 nats, at the single-seed noise floor, for 4×, 7× and
unbounded cache reductions, and both Gated DeltaNet variants are smaller-cache *and*
lower-loss. The honest reading is that a 256-token children's-story task does not need what
full attention is uniquely good at (exact recall at arbitrary distance), which is exactly the
regime where the linear-layer papers report wins; the long-context recall benchmarks are
where attention earns its cache, and the hybrid is the field's bet on getting both. The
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

*Figure 3. Inference memory per sequence against context length for the six variants (fp32,
4 layers), from `cache_bytes`: three lines grow linearly, the window and the recurrent state
are flat, and the hybrid grows at a quarter of GQA's slope.*

Things to try. `--temperature 0.7 --seed 1` for sampled continuations; `eval --variant swa
--contexts 256,512,1024,2048` to see the windowed model hold its loss where `mha` and `gqa`
degrade (and `--variant gdn` to see the recurrent layer do the same without a window);
`bench --batches 1,16,64,256` to find the batch size at which the cache size starts to dominate
the decode step on your GPU.

---

## Appendix A: how this maps to the real system

Named systems: Llama 3 (Meta 2024), DeepSeek-V2 / V3 / V3.2 (2024–2025), Kimi K2 and Kimi
Linear (Moonshot 2025), Mistral 7B (2023), Gemma 2 / 3 (2024–2025), Gated DeltaNet (Yang et
al. 2024), Qwen3-Next (2025), NSA (DeepSeek 2025). Verdicts: SAME = the mechanism matches up
to scale; SIMPLIFIED = same mechanism, a real-system detail dropped (what the real one is);
OMITTED = the real system has a component with no counterpart here (why).

| Component | This module (`attn/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Data / tokenizer / base model | TinyStories, the 10k BPE tokenizer and the 4-layer `TransformerLM` from `modules.py`; the variant replaces `layer.attn` | Web-scale pretraining (Llama 3: 15T tokens; V3: 14.8T; Qwen3-Next: 15T) with 128k-152k BPE vocabularies; the mixer replaces attention in a pre-norm block in every system | SAME (scale) |
| GQA | `GroupedQueryAttention`: `H_kv` KV heads, `repeat_interleave` by `H / H_kv`, RoPE on q and k before caching; 16 query heads, 4 KV heads | Llama 3: 8 KV heads for 32 (8B) / 64 (70B) / 128 (405B) query heads, `repeat_kv` in `modeling_llama.py`; Mistral 7B: 8 KV for 32; Qwen3-Next attention layers: 2 KV for 16 | SAME (ratio 4 vs 4-16) |
| MHA → GQA conversion | `convert_mha_to_gqa`: mean-pool consecutive K/V heads, 1k uptraining steps (5% of the base run's 20k) | Ainslie et al. §2.1: mean-pool, uptrain for α = 5% of pretraining compute (T5-XXL) | SAME |
| MLA latent | `wdkv: d → d_c + d_rope`, `kv_norm = RMSNorm(d_c)`, `wuk, wuv: d_c → H·d_h`; `d_c = 128 = 4·d_h`, `d_rope = 16 = d_h/2` | V2/V3/Kimi K2: `kv_a_proj_with_mqa: d → 512 + 64`, `kv_a_layernorm`, `kv_b_proj: 512 → H·(128 + 128)` (`modeling_deepseek_v3.py`); d_c = 512 = 4·d_h, d_rope = 64 = d_h/2 | SAME (ratios identical) |
| MLA query path | `wq: d → H·(d_h + d_rope)` directly | V2-Lite: direct `q_proj`; V2 / V3 / K2: low-rank `q_a_proj: d → 1536`, `q_a_layernorm`, `q_b_proj: 1536 → H·(128 + 64)` | SIMPLIFIED (query compression saves activation memory in training, not cache) |
| MLA decoupled RoPE | one shared `k_rope` head, per-head `q_rope`, interleaved-pair RoPE from `modules.py`, concatenated to the nope part, scale `1/√(d_h + d_rope)` | Same structure; V3 uses YaRN-extended RoPE and the half-split rotation layout; scale `1/√(128 + 64)` with YaRN's `mscale` | SAME (mechanism); SIMPLIFIED (no YaRN) |
| MLA absorbed inference | `absorb=True`: `q_abs = W_ukᵀ q_nope`, scores against cached `c` and `k_rope`, `o = W_uv (p · c)`; `LatentKVCache` holds `c, k_rope` | V2 paper §2.1.2 (absorption of `W_uk` into `W_q` and `W_uv` into `W_o`); DeepSeek `inference/model.py` `attn_impl="absorb"`; FlashMLA / vLLM MLA backend attend over the 576-wide latent | SAME |
| DeepSeek Sparse Attention (DSA) | none | DeepSeek-V3.2 [18]: a "lightning indexer" (64 FP8 heads beside the 128 attention heads) scores every cached latent per query, top-k = 2048 latents are selected, and MLA attends over only those; trained by first distilling the indexer from dense attention, then jointly | OMITTED (needs long contexts to matter; at 256 tokens top-k would select everything) |
| NSA | none | Native Sparse Attention [22] (DeepSeek 2025): three branches per query, compressed block tokens, selected top-n blocks (block-sparse), and a sliding window, mixed by a learned gate; trained end to end with its own kernel | OMITTED (a long-context mechanism; its sliding-window branch is §3 and its block selection has no counterpart here) |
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
| §1 GQA | `transformers` `modeling_llama.py` (`repeat_kv`, `num_key_value_groups`); Ainslie et al. 2023 §2.1 (uptraining by mean-pooling) and §2.2 (GQA) |
| §2 MLA | DeepSeek-V2 paper §2.1 (eqs. 1-19, absorption in §2.1.2, decoupled RoPE in §2.1.3); `modeling_deepseek_v3.py` (`kv_a_proj_with_mqa`, `kv_a_layernorm`, `kv_b_proj`, `q_a_proj`); DeepSeek-V3 `inference/model.py` (`attn_impl="absorb"`); FlashMLA; DeepSeek-V3.2 tech report (DSA indexer) |
| §3 SWA | `mistral-inference` `cache.py` (`RotatingBufferCache`); `modeling_gemma2.py` / `modeling_gemma3.py` (`sliding_window` on alternate layers); `transformers` `SlidingWindowCache` |
| §4 GDN | Gated DeltaNet paper §3.1 (eq. 10, the gated delta rule) and §3.3 with Appendix A (chunkwise WY form; the paper's state is $d_v \times d_k$, the transpose of ours); `fla/ops/gated_delta_rule/{chunk,fused_recurrent}.py`; `modeling_qwen3_next.py` (`Qwen3NextGatedDeltaNet`, `torch_chunk_gated_delta_rule` fallback) |
| §5 hybrid | `modeling_qwen3_next.py` (`layer_types`; the cache keeps a conv state and a recurrent state per linear layer: `Qwen3NextDynamicCache` in the release that added the model, the generic `DynamicCache` on current main); Kimi Linear report; vLLM `v1/core/kv_cache_utils.py` (hybrid KV groups) |

## Appendix B: extensions

- **Alternating local/global** (`--variant hybrid --hybrid_pattern swa,swa,swa,gqa`): Gemma 2/3's
  layout, measured against all-window and all-global at the same budget.
- **Gated attention + partial RoPE** in the hybrid's attention layer (Qwen3-Next): a sigmoid
  output gate from the same input and RoPE on a quarter of the head dims; both are a few lines
  in `GroupedQueryAttention`.
- **Mamba-2** as a second linear layer: replace the delta-rule write with $`S_t = \alpha_t S_{t-1} +
  k_t v_t^{\!\top}`$ (no error term, so no triangular solve) and keep the chunk sweep; the
  sequential-vs-chunked test carries over unchanged. Nemotron-H's layer (Jamba [20] uses the
  original Mamba).
- **MLA from MHA** (TransMLA [21]): convert the base checkpoint's K/V projections into a
  low-rank latent by SVD of $[W_k ; W_v]$ per layer, then uptrain, like §1's GQA conversion.
- **MLA in the engine**: give Module 1's `KVPool` a $(d_c + d_r)$-wide "head" and run the
  absorbed path through paged attention; the cache size and the decode throughput at batch
  64–256 are the comparison DeepSeek's serving stack is built on.
- **Fused delta-rule kernel** in Triton: the intra-chunk step is a triangular solve plus a
  $C \times C$ matmul with a decay mask per head, the same shape as Module 1's prefill kernel with
  a different mask.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 gqa | 3 | 2 (c) | 5 |
| §2 mla | 4 | 2 (b) | 6 |
| §3 swa | 2 | 1 (b) | 3 |
| §4 gdn | 4 | 3 (b, c) | 7 |
| §5 hybrid | 2 | 1 (b) | 3 |
| §6 experiments | 4 | | 4 |
| **Total** | **19** | **9** | **28** |

Code points are earned by the `-k` groups passing with `ATTN_IMPL=skeleton`; written points
by matching Appendix D within rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (gqa) part (c): Llama-3-70B cache accounting</summary>

Per token per layer the GQA model caches $2 H_{kv} d_h = 2 \cdot 8 \cdot 128 = 2048$ numbers,
4096 bytes in bf16; over 80 layers that is 327,680 B = 320 KiB per token. A $2^{17}$-token
sequence therefore needs $327{,}680 \cdot 131{,}072 = 4.29 \times 10^{10}$ B ≈ 42.9 GB (40 GiB).
MHA with 64 KV heads is 8× larger: 2.62 MB (2.5 MiB) per token, 343.6 GB (320 GiB) per sequence.

| | bytes / token | bytes / 128k sequence |
|---|---|---|
| GQA (8 KV heads) | 327,680 | 42.9 GB |
| MHA (64 KV heads) | 2,621,440 | 343.6 GB |

The node has 640 GB; after 140 GB of weights 500 GB remain, so the real model fits 11
full-length sequences and the MHA version fits one (and nothing else). The entire point of
GQA at this scale is batch size at long context, not a smaller model.

</details>

<details><summary>Problem (mla) part (b): FLOPs versus bytes at DeepSeek-V3 shapes</summary>

Multiply-accumulates per layer per decode step with $S = 32{,}768$, $H = 128$, $d_h = 128$,
$d_c = 512$, $d_r = 64$:

- (i) Naive: up-project every cached latent into K and V, $2 \cdot S \cdot d_c \cdot H d_h =
  2 \cdot 32{,}768 \cdot 512 \cdot 16{,}384 = 5.5 \times 10^{11}$ MACs, plus the attention itself
  ($S H (d_h + d_r) + S H d_h = 1.3 \times 10^{9}$); ≈ $5.5 \times 10^{11}$ MACs.
- (ii) Absorbed: $q_{\text{abs}}$ costs $H d_h d_c = 8.4 \times 10^{6}$; scores
  $S H (d_c + d_r) = 32{,}768 \cdot 128 \cdot 576 = 2.42 \times 10^{9}$; values $S H d_c = 2.15 \times 10^{9}$;
  the final $W_{uv}$ another $8.4 \times 10^{6}$; total ≈ $4.6 \times 10^{9}$ MACs, 120× fewer than (i).
- (iii) MHA: scores and values $2 S H d_h = 2 \cdot 32{,}768 \cdot 128 \cdot 128 = 1.07 \times 10^{9}$ MACs.

Bytes read from the cache per step (bf16): (ii) $S (d_c + d_r) \cdot 2 = 32{,}768 \cdot 576 \cdot 2 = 37.7$ MB;
(iii) $S \cdot 2 H d_h \cdot 2 = 32{,}768 \cdot 32{,}768 \cdot 2 = 2.15$ GB. The absorbed path does
4.3× the arithmetic of MHA but reads 57× fewer bytes, and a decode step at batch 1 is bound by
memory bandwidth (an H100 moves ~3 TB/s but computes ~1000 TFLOP/s, so 2.15 GB costs ~0.7 ms
while $9 \times 10^{9}$ FLOPs cost ~0.01 ms); the extra FLOPs are free and the saved bytes are
the whole decode time.

</details>

<details><summary>Problem (swa) part (b): receptive field</summary>

Each layer lets position $t$ see back to $t - (W - 1)$, so after $L$ layers the output at $t$
can depend on positions down to $t - L (W - 1)$: for Mistral 7B, $32 \cdot 4095 = 131{,}040$
tokens back (a receptive field of 131,041 tokens), which is why a 4k window does not cap
what a 32k-token sequence can use (Mistral's paper quotes the same $32 \times 4096 \approx 131$k
span, counting $W$ rather than $W - 1$ per layer). With Gemma 3's layout every sixth layer is global, so the receptive field
is the whole context after the first global layer; the local layers then only decide how
*directly* nearby information arrives, and the window's job is memory, not reach.

</details>

<details><summary>Problem (gdn) part (b): erase and insert</summary>

With $\alpha = \beta = 1$ and $`\|k\| = 1`$, eq. 9 reads $`S_t = (I - k k^{\!\top}) S_{t-1} + k v_t^{\!\top}`$.
Transpose it and apply to $k$:

```math
S_t^{\!\top} k = S_{t-1}^{\!\top}(I - k k^{\!\top})\, k + v_t\,(k^{\!\top} k) = S_{t-1}^{\!\top}(k - k) + v_t = v_t .
```

So one write already makes the read-out under $k$ equal to the value just written, whatever
the state held before; after $(k, v_1)$ then $(k, v_2)$, $`S_2^{\!\top} k = v_2`$ independently of
$S_0$ and $v_1$ (erase and insert). For $k' \perp k$:

```math
S_t^{\!\top} k' = S_{t-1}^{\!\top}(I - k k^{\!\top})\, k' + v_t\,(k^{\!\top} k') = S_{t-1}^{\!\top} k' ,
```

so $`S_2^{\!\top} k' = S_0^{\!\top} k'`$: other keys are untouched (the write is rank one and lives
in the span of $k$). Plain linear attention, $`S_t = S_{t-1} + k v_t^{\!\top}`$, leaves
$`S_2^{\!\top} k = S_0^{\!\top} k + v_1 + v_2`$: both values superposed on top of whatever was there,
which is the interference the delta rule removes.

</details>

<details><summary>Problem (gdn) part (c): state versus cache at Qwen3-Next shapes</summary>

One Gated DeltaNet state is $H_v d^2 = 32 \cdot 128 \cdot 128 = 524{,}288$ numbers. One attention
layer caches $2 H_{kv} d_h = 2 \cdot 2 \cdot 256 = 1024$ numbers per token, so the state equals
$524{,}288 / 1024 = 512$ tokens of attention cache: beyond 512 tokens the linear layer is
cheaper, and at 256k context it is 512× cheaper.

</details>

<details><summary>Problem (hybrid) part (b): a 256k-context budget</summary>

12 attention layers: $12 \cdot 1024 \cdot 262{,}144 \cdot 2$ B $= 6.44 \times 10^{9}$ B ≈ 6.4 GB.
36 Gated DeltaNet states: $36 \cdot 524{,}288 \cdot 2$ B $= 37.7$ MB, negligible. Total ≈ 6.5 GB
per sequence. If all 48 layers were that attention: $48 \cdot 1024 \cdot 262{,}144 \cdot 2 = 25.8$ GB.
The hybrid serves four 256k sequences in the memory one all-attention sequence would take,
which (with the MoE's 3B active parameters) is what makes the 80B model's long-context
throughput possible.

</details>

## References

1. N. Shazeer. *Fast Transformer Decoding: One Write-Head is All You Need.* arXiv:1911.02150, 2019. https://arxiv.org/abs/1911.02150
2. J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, S. Sanghai. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP 2023. https://arxiv.org/abs/2305.13245
3. DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* arXiv:2405.04434, 2024. https://arxiv.org/abs/2405.04434
4. DeepSeek-AI. *DeepSeek-V3 Technical Report.* arXiv:2412.19437, 2024. https://arxiv.org/abs/2412.19437
5. A. Q. Jiang et al. *Mistral 7B.* arXiv:2310.06825, 2023. https://arxiv.org/abs/2310.06825
6. Gemma Team. *Gemma 2: Improving Open Language Models at a Practical Size.* arXiv:2408.00118, 2024. https://arxiv.org/abs/2408.00118
7. Gemma Team. *Gemma 3 Technical Report.* arXiv:2503.19786, 2025. https://arxiv.org/abs/2503.19786
8. I. Beltagy, M. E. Peters, A. Cohan. *Longformer: The Long-Document Transformer.* arXiv:2004.05150, 2020. https://arxiv.org/abs/2004.05150
9. R. Child, S. Gray, A. Radford, I. Sutskever. *Generating Long Sequences with Sparse Transformers.* arXiv:1904.10509, 2019. https://arxiv.org/abs/1904.10509
10. A. Katharopoulos, A. Vyas, N. Pappas, F. Fleuret. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention.* ICML 2020. https://arxiv.org/abs/2006.16236
11. I. Schlag, K. Irie, J. Schmidhuber. *Linear Transformers Are Secretly Fast Weight Programmers.* ICML 2021. https://arxiv.org/abs/2102.11174
12. S. Yang, J. Kautz, A. Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule.* ICLR 2025. https://arxiv.org/abs/2412.06464
13. T. Dao, A. Gu. *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality.* ICML 2024. https://arxiv.org/abs/2405.21060
14. Qwen Team. *Qwen3-Next: Towards Ultimate Training & Inference Efficiency.* Blog post and model card, September 2025. https://qwen.ai/blog?id=qwen3-next (shapes quoted here are from the model config: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)
15. Kimi Team. *Kimi Linear: An Expressive, Efficient Attention Architecture.* arXiv:2510.26692, 2025. https://arxiv.org/abs/2510.26692
16. Llama Team, Meta. *The Llama 3 Herd of Models.* arXiv:2407.21783, 2024. https://arxiv.org/abs/2407.21783
17. Kimi Team. *Kimi K2: Open Agentic Intelligence.* arXiv:2507.20534, 2025. https://arxiv.org/abs/2507.20534
18. DeepSeek-AI. *DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention.* Technical report, September 2025. https://github.com/deepseek-ai/DeepSeek-V3.2-Exp
19. S. Yang, B. Wang, Y. Zhang, Y. Shen, Y. Kim. *Parallelizing Linear Transformers with the Delta Rule over Sequence Length.* NeurIPS 2024. https://arxiv.org/abs/2406.06484
20. O. Lieber et al. *Jamba: A Hybrid Transformer-Mamba Language Model.* arXiv:2403.19887, 2024. https://arxiv.org/abs/2403.19887
21. F. Meng, P. Tang, X. Tang, Z. Yao, X. Sun, M. Zhang. *TransMLA: Multi-Head Latent Attention Is All You Need.* arXiv:2502.07864, 2025. https://arxiv.org/abs/2502.07864
22. J. Yuan et al. *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention.* arXiv:2502.11089, 2025. https://arxiv.org/abs/2502.11089
23. J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864, 2021. https://arxiv.org/abs/2104.09864
