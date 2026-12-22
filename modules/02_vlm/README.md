# Module 2: Teach Your Language Model to See

*Part of [nano-everything](../../README.md), module 2. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You turn the base `TransformerLM` into a Qwen-VL-style vision-language model: a vision
transformer with 2-D rotary position, a 2×2 patch merger, placeholder image tokens spliced
into the text stream, multimodal RoPE inside the language model, and (optionally) Qwen3-VL's
DeepStack. You train it on COCO captions on one GPU, measure it against five human references
per image, watch it forget how to write stories, fix that, and then caption photographs it has
never seen. Alongside the code you do the accounting a VLM engineer does before every
deployment: how many tokens a 1080p frame costs at Qwen2.5-VL's shapes, what those tokens
cost in KV-cache bytes and attention FLOPs, and why a 2×2 merger and a pixel cap are the two
knobs that decide it. Budget: about 500 lines of code, a day for the sections, and about 4
GPU-hours on one H200 for runs A, B and C of §7 (the first usable model takes 1.7; the
optional C′ check adds one more hour).

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Pixels to patches](#1-pixels-to-patches-naive-dynamic-resolution) ·
[§2 A vision transformer with 2-D RoPE](#2-a-vision-transformer-with-2-d-rope) ·
[§3 The patch merger](#3-the-patch-merger) ·
[§4 Splicing images into text](#4-splicing-images-into-text) ·
[§5 M-RoPE](#5-m-rope-2-d-position-for-image-tokens-inside-the-1-d-lm) ·
[§6 DeepStack](#6-deepstack-let-early-lm-layers-see-the-image-too-optional) ·
[§7 Training](#7-training) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- compute, from an image's size and a model's patch size, merge size and pixel cap, how many
  LM tokens the image costs, how many KV-cache bytes those tokens occupy at a named model's
  shapes, and how far the position counter advances (checked by the §1 and §5 tests and the
  written accounting problems);
- implement 2-D rotary position so that the attention score between two patches depends only
  on their offset, and prove on paper why (the relativity test is the definition);
- build a vision encoder whose single set of weights serves any grid, with bidirectional
  attention that is bit-identical to the base causal block where causality does not bite;
- splice image embeddings into a text sequence without touching the text checkpoint, and
  verify the invariant that makes later regressions attributable (text-only logits unchanged);
- implement multimodal RoPE as three index streams over one frequency ladder and show that it
  reduces exactly to 1-D RoPE on text, so the VLM's text-only forward equals the base LM's;
- read a captioning results table like a practitioner: BLEU against diversity, train loss
  against held-out quality, and catastrophic forgetting against the replay that fixes it.

**Budget.** Points are coding + written; hours assume you have done the base module.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Pixels to patches | 2 + 2 | 1.5 | CPU |
| §2 ViT with 2-D RoPE | 3 + 2 | 3 | CPU |
| §3 Patch merger | 1 + 1 | 1 | CPU |
| §4 Splicing | 2 | 1 | CPU |
| §5 M-RoPE | 3 + 2 | 3 | CPU |
| §6 DeepStack (optional) | 1 | 0.5 | CPU |
| §7 Training | 3 + 1 | 2 + waiting | about 4 GPU-hours (one H200) for runs A, B, C; 1.7 for run A; +1 for the optional C′ |
| **Total** | **15 + 8 = 23** | ~12 | |

---

## 0. Why a researcher should build this

Every frontier model is multimodal now, and the way images enter a language model has
converged on one recipe: a vision transformer turns pixels into a grid of features, a small
projector maps them into the LM's embedding space, and they are spliced into the token
sequence where a placeholder token sits. Qwen2-VL [1], Qwen2.5-VL [2], Qwen3-VL [3], LLaVA [4,
5], InternVL [15], Pixtral [17] and Gemma 3 [16] all do a version of this. The differences
that matter are small and specific: how resolution is handled, how position is encoded for a
2-D grid inside a 1-D sequence, how many LM tokens an image costs, and which layers see the
image. Those four questions are the sections of this module.

| Idea | Where it shows up in your work |
|---|---|
| Naive dynamic resolution (§1) [1] | the token budget of an image, hence context length, KV memory and rollout cost; the written problem prices a 1080p frame at Qwen2.5-VL's shapes |
| 2-D RoPE in a bidirectional ViT (§2) [1, 7] | why one encoder serves any resolution and why position is relative; the test is the definition |
| 2×2 patch merger (§3) [1] | 4× fewer LM tokens per image, 16× fewer attention FLOPs over them, learned rather than pooled |
| Vocabulary extension, scatter, masked loss (§4) | how a text checkpoint becomes multimodal without being edited |
| M-RoPE (§5) [1] | the one place the LM itself changes, and why text-only behaviour must be bit-identical |
| DeepStack (§6) [3, 10] | "which layer sees the image" is a design axis, not a detail, and one that does not transfer across scales |
| Two-stage training, text replay, augmentation (§7) | what alignment is, why the LM is frozen first, what forgetting looks like and what fixes it |

![Figure 1](samples/fig_pipeline.png)

*Figure 1. One 224×224 image through the module, with shapes: 256 patches of 14 px
(588 numbers each), 256 ViT features of width 384 under bidirectional attention with 2-D
RoPE, 64 merged tokens of width 512 after the 2×2 merger, scattered into the 64
`<|image_pad|>` slots of the LM's input. The loss covers the caption and the final eos only;
M-RoPE gives the image tokens their merged-grid coordinates and advances the text counter by
8, not 64.*

The deliverable is **tested exactness** for every component and a **real trained model** at
the end. The text-only path of the finished VLM reproduces the base `TransformerLM.forward`
to float precision; that test is what lets you trust the rest.

**What you will not build, and the one thing that is genuinely different.** Video,
multi-image interleaving, window attention, instruction tuning, and any benchmark beyond
captioning BLEU are left out. The one real divergence is the vision encoder: every production
VLM named in this handout (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, LLaVA, InternVL) starts from a
vision transformer that was first pretrained contrastively on hundreds of millions of
image-text pairs (CLIP [8], SigLIP [9, 18], DFN [14]), and the stage-1 "alignment" only has
to connect an encoder that already sees to a language model that already reads. Ours is
trained from scratch on 118k images, so stage 1 is also teaching it to see, and that is the
main reason the captions in §7 trail the literature. Module 12 (`modules/12_clip/README.md`)
builds the contrastive encoder; Appendix A states what each real system does instead,
component by component.

**Recommended path.** §1 → §2 → §3 → §4 → §5, then §7; §6 is a one-point optional detour
after §5. §2 and §5 carry the most points and the most insight; §3 and §4 are short.

---

## 1. Setup

```
nano_everything/vlm/skeleton.py     ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/vlm/reference.py    ← full solution; peek only after a section passes
nano_everything/vlm/train.py        ← prep / train / eval / text / play CLI (§7, Try it)
modules/02_vlm/make_skeleton.py     ← regenerates the skeleton from the reference
modules/02_vlm/make_figures.py      ← Figures 1–3 of this handout
modules/02_vlm/make_showcase.py     ← scored gallery (modules/02_vlm/samples/showcase.md)
modules/02_vlm/test_vlm.py          ← the grader (34 tests, one group per section)
modules/02_vlm/README.md            ← this handout (handout.pdf is the same text typeset)
modules/02_vlm/samples.md           ← 10 random held-out captions from the released model (images under modules/02_vlm/samples/)
data/vlm/ckpt/final.pt              ← released checkpoint = run C of §7 (bash scripts/download_checkpoints.sh vlm)
```

Data, runs and checkpoints live under `$NANO_DATA` (default `./data`; the root README explains
it once). This module also reads the tokenized TinyStories stream at
`data/dlm/tinystories_train_ids.npy` (`python -m nano_everything.core.prepare_tinystories`
writes it; shared with Modules 3 and 9) and the base checkpoint `data/base/ckpt/tinystories.pt`.
**Extra package:** `pillow` for image decoding (`uv pip install pillow`).

Select the implementation with an environment variable:

```bash
VLM_IMPL=skeleton  python -m pytest modules/02_vlm/test_vlm.py -k "smart_resize or patchify"   # your code, one section
VLM_IMPL=reference python -m pytest modules/02_vlm/test_vlm.py                                 # sanity check the grader
```

Tests use a 2-layer, $d = 32$ LM and a 2-layer, $d_v = 16$ ViT with 4-pixel patches;
everything runs on CPU in seconds except one GPU-marked overfit test.

**Workflow.** Read the section, open the functions it names in `vlm/skeleton.py`. Each stub
has a docstring that is the spec (arguments with shapes, return value, pitfalls the tests
catch) and a `# TODO` block listing the steps the reference takes and the grader command.
Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's
takeaway. Written parts of a problem go in a notebook or text file of your own; the answers
are in Appendix D, so check yourself only after writing.

**How the VLM talks to the base model.** As in Module 1 (`modules/01_engine/README.md`),
nothing in `modules.py` changes. The VLM holds the `TransformerLM`, grows its vocabulary by
three special tokens, and runs the forward itself from the LM's sub-modules so it can swap the
rotary embedding and add image features. This mirrors how Qwen2-VL subclasses the text model
rather than editing it.

**Notation.** $H \times W$ image size in pixels (a size quoted as "1920 × 1080" is width ×
height, the usual convention; grids are always $g_h \times g_w$, rows first); $p$ patch size (14), $m$ merge size (2),
$f = p m$ the rounding factor (28); $(g_h, g_w) = (\bar H / p, \bar W / p)$ the patch grid
after resizing to $\bar H \times \bar W$; $(m_h, m_w) = (g_h / m, g_w / m)$ the merged grid;
$n = m_h m_w$ the LM tokens one image costs; $N = g_h g_w$ patches. $d_v$ ViT width (384), $d$
LM width (512), $d_h$ head width, $L$ LM layers, $H_{kv}$ KV heads, $b$ bytes per number.
$R(\alpha)$ is the $2 \times 2$ rotation by $\alpha$; $\theta = 10{,}000$ the RoPE base;
pair $k$ of a head has frequency $\omega_k$. $c$ is the M-RoPE running counter and $(t, h, w)$
its three streams with section sizes $(s_t, s_h, s_w)$. $B$ batch, $T$ sequence length.

**Token accounting used throughout.** With $p = 14$ and $m = 2$ (the module's and
Qwen2-VL's values), an image costs $n = (\bar H / 28)(\bar W / 28)$ LM tokens:

| image, width × height (after `smart_resize`) | patch grid $g_h \times g_w$ | patches $N$ | LM tokens $n$ | M-RoPE advance $\max(m_h, m_w)$ |
|---|---|---|---|---|
| 224 × 224 (this module's training size) | 16 × 16 | 256 | 64 | 8 |
| 448 × 448 | 32 × 32 | 1,024 | 256 | 16 |
| 1920 × 1080 → 1932 × 1092 (Qwen2.5-VL default cap) | 78 × 138 | 10,764 | 2,691 | 69 |
| 1920 × 1080 → 1316 × 728 (cap $1280 \cdot 28^2$ pixels) | 52 × 94 | 4,888 | 1,222 | 47 |

`ImageProcessor.num_image_tokens(grid)` computes the fourth column; the §1 and §5 written
problems price the last two rows in KV bytes and position ids.

---

## §1 Pixels to patches: naive dynamic resolution

**Background.** Older VLMs resize every image to a fixed 224×224 or 336×336 (LLaVA-1.5 [5]
uses 336), so a receipt and a panorama get the same number of tokens and the same distortion.
Qwen2-VL's *naive dynamic resolution* [1] keeps the aspect ratio and lets the token count
vary: the image is resized so height and width are multiples of $f = p m$ (28 px for 14-px
patches and a 2×2 merge) and the pixel count lies in a configurable range. Writing
$\mathrm{rnd}_f(x) = f \cdot \mathrm{round}(x / f)$,

```math
\begin{aligned}
\bar H &= \max\big(f, \mathrm{rnd}_f(H)\big), \qquad
\bar W = \max\big(f, \mathrm{rnd}_f(W)\big), \\
\text{if } \bar H \bar W > P_{\max}:\quad
\beta &= \sqrt{\tfrac{H W}{P_{\max}}}, \qquad
\bar H = \max\big(f, f \big\lfloor \tfrac{H}{\beta f} \big\rfloor\big), \qquad
\bar W = \max\big(f, f \big\lfloor \tfrac{W}{\beta f} \big\rfloor\big) ,
\end{aligned}
\qquad (1)
```

with the mirror case (scale up by $\beta = \sqrt{P_{\min} / HW}$ and round with $\lceil \cdot \rceil$)
when $\bar H \bar W < P_{\min}$. The rescale starts from the original $H, W$, not from the rounded
values, and rounds down on the way down, so the result never exceeds the cap. The image then
costs

```math
N = g_h g_w = \frac{\bar H}{p} \cdot \frac{\bar W}{p} \ \text{patches}, \qquad
n = m_h m_w = \frac{\bar H}{p m} \cdot \frac{\bar W}{p m} = \frac{N}{m^2} \ \text{LM tokens}.
\qquad (2)
```

A 224×224 image becomes a 16×16 patch grid and, after merging, 64 LM tokens; a 448×448 image
costs 256. Those tokens are not free at inference: each one occupies KV cache in every LM
layer,

```math
\text{KV bytes per token} = 2 \, L \, H_{kv} \, d_h \, b, \qquad
\text{KV bytes per image} = n \cdot 2 \, L \, H_{kv} \, d_h \, b ,
\qquad (3)
```

which is the number the §1 written problem asks for at Qwen2.5-VL's shapes.

**Spec.** `smart_resize(h, w, factor, min_pixels, max_pixels) → (h', w')` is eq. 1 (it raises
`ValueError` for aspect ratios above 200). `patchify(pixels (3, H, W), p) → (patches (gh·gw,
3p²), (gh, gw))` in raster order, patch $i$ covering grid cell $`(i \,//\, g_w,\, i \bmod g_w)`$,
each row the flattened $(3, p, p)$ sub-image. `ImageProcessor` chains resize (bicubic),
normalisation with the CLIP mean and std, and patchify; `num_image_tokens(grid)` is eq. 2.
`patchify_batch` and `normalize_uint8_batch` are the batched GPU fast path the trainer uses
(given; a test checks they agree with the single-image path).

> **Problem (preprocess): Pixels to patches (2 + 2 points)**
>
> (a) Implement `smart_resize`, `patchify`, `ImageProcessor.__call__` and
> `ImageProcessor.num_image_tokens` (2 points). **Deliverable:** code in
> `nano_everything/vlm/skeleton.py` passing
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -k "smart_resize or patchify or image_processor or batch_helpers"
> ```
> `test_smart_resize_properties` checks five shapes (480×640, 1000×30, 28×28, 3000×2000,
> 333×777) for divisibility by 28, the pixel bounds and the aspect ratio;
> `test_patchify_roundtrip_and_order` is exact (patch 4 of a 2×3 grid must be rows 4–7,
> columns 4–7, and `unpatchify` must invert it bit for bit);
> `test_image_processor_end_to_end` requires a mid-grey image to map to features near zero.
>
> (b) *Written: vision-token accounting at Qwen2.5-VL-7B shapes* (2 points). Qwen2.5-VL uses
> $p = 14$, $m = 2$ (so $f = 28$) and a default pixel cap $P_{\max} = 16384 \cdot 28^2 =
> 12{,}845{,}056$ with $P_{\min} = 56^2$. Its 7B language model has $L = 28$ layers, $H_{kv} =
> 4$ KV heads of $d_h = 128$, served in bf16 ($b = 2$). For one 1920×1080 video frame compute,
> with eqs. 1–3: (i) the resized size, the patch grid, the number of patches $N$ and the
> number of LM tokens $n$; (ii) the KV-cache bytes per LM token and for the whole image; and
> then (iii) the token count and KV bytes the same frame would cost *without* the merger
> (every patch an LM token), and (iv) $n$ and the KV bytes at the common deployment cap
> $P_{\max} = 1280 \cdot 28^2 = 1{,}003{,}520$. Round like an engineer, to two significant figures.
> **Deliverable:** a table with one row each for (i), (iii) and (iv) (columns: resized size,
> patch grid, tokens, KV bytes for the image), the per-token number from (ii), and one
> sentence on which knob, merger or cap, saves more here.

**Notice.** Token cost is linear in pixels, so quadratic in the side length: doubling the
resolution costs 4× the tokens, and attention over them 16×. The `max_pixels` knob is the
single biggest lever on the cost of a multimodal rollout, and it is set per deployment, not
per model. When a VLM "gets worse on small text", it is usually this cap. The written problem
makes the point concrete: at Qwen2.5-VL's default cap a single 1080p frame costs ten times
the LM tokens of this module's 256-token training context, and its KV cache is about 150 MB,
so a hundred such frames would hold as many bytes of KV cache as the 7B model has bytes of
weights in bf16 (about 15 GB). Qwen2.5-VL's video path therefore caps pixels per frame *and*
merges pairs of frames in time; the per-frame accounting is the same as yours.

---

## §2 A vision transformer with 2-D RoPE

**Background.** The encoder is an ordinary pre-norm transformer over patches [6] with two
differences from the LM: attention is **bidirectional** (every patch sees every patch), and
position is encoded by **2-D rotary embeddings** [1, 7]. There is no learned absolute position
table, which is what allows one set of weights to handle any grid size. RoPE acts on
interleaved pairs of channels: pair $k$ of a head, $(x_{2k}, x_{2k+1})$, at position $p$ is
rotated by the angle $\omega_k p$,

```math
\begin{pmatrix} x'_{2k} \\
x'_{2k+1} \end{pmatrix}
= R(\omega_k p) \begin{pmatrix} x_{2k} \\
x_{2k+1} \end{pmatrix}, \qquad
R(\alpha) = \begin{pmatrix} \cos\alpha & -\sin\alpha \\
\sin\alpha & \cos\alpha \end{pmatrix},
\qquad \omega_k = \theta^{-2k / d_{\text{rot}}},
\qquad (4)
```

where $d_{\text{rot}}$ is the number of channels the frequency ladder spans ($d_h / 2$ here,
because each of the two axes gets half the pairs). The reason rotation encodes *relative*
position in one line: rotations are orthogonal and compose by adding angles, so for one pair

```math
\big\langle R(\omega p_q)\, q,\; R(\omega p_k)\, k \big\rangle
= q^{\!\top} R(\omega p_q)^{\!\top} R(\omega p_k)\, k
= q^{\!\top} R\big(\omega (p_k - p_q)\big)\, k ,
\qquad (5)
```

and the attention score, a sum of such terms over pairs, depends on $p_k - p_q$ only. For a
grid, Qwen2-VL gives half of the pairs the patch's row index and half its column index, each
with the usual geometric frequencies:

```math
\text{angle}_k(\text{patch at } (r, c)) =
\begin{cases}
\omega_k \, r, & 0 \le k < d_h / 4 \\
\omega_{k - d_h/4} \, c, & d_h / 4 \le k < d_h / 2 ,
\end{cases}
\qquad \omega_k = \theta^{-2k / (d_h / 2)} ,
\qquad (6)
```

so the only thing that survives in a score is $(\Delta r, \Delta c)$. Figure 2 draws the pair
allocation and the two grids the module has to keep apart.

![Figure 2](samples/fig_merge_rope2d.png)

*Figure 2. Left: a 4×6 patch grid in raster order, with the 2×2 cells `merge_groups` gathers
outlined; the 2-D RoPE position of patch $i$ is $`(i \,//\, 6, i \bmod 6)`$. Middle: the 2×3
merged grid the LM sees, each token the concatenation of one cell, row-major inside the cell.
Right: the rotary pairs of a 64-wide head; the first 16 pairs rotate by the row, the last 16
by the column, each over the same frequency ladder, so by eq. 5 the score is a function of
the offset.*

*Where this differs from the real thing.* The architecture is Qwen2-VL's (bidirectional
blocks, 2-D RoPE, no absolute table; Qwen2-VL rotates with the "rotate-half" layout where we
use interleaved pairs, which is the same operation up to a fixed permutation of the channels).
The initialisation is not: Qwen2-VL starts from a DFN ViT [14] of about 675M parameters that
was pretrained contrastively; Qwen2.5-VL pretrains its own ViT with a CLIP objective before
alignment; Qwen3-VL starts from SigLIP-2 [18]; LLaVA-1.5 keeps a frozen CLIP ViT-L. Ours has
10.8M random parameters and learns to see from captions alone. Keep that in mind when you read
§7: alignment is the easy part of the real recipe, and here it is the whole recipe.

**Spec.** `VisionRotaryEmbedding2D(d_head)`: `position_ids(grid) → (N, 2)` of `(row, col)`
in raster order; `forward(grid) → (cos, sin)` each `(N, d_head/2)` with the first `d_head/4`
columns from rows and the rest from columns (eq. 6). `rotate_interleaved(x, cos, sin)`
applies eq. 4 on interleaved pairs, the same convention as `modules.py` so that tables are
interchangeable (a test checks this against `RotaryPositionalEmbedding`). `VisionBlock`:
`ln1 → q/k/v → split heads → rotate q, k → scaled_dot_product_attention(mask=None) →
output_proj`, residual, `ln2 → SwiGLU`, residual. `VisionTransformer`: linear patch
embedding, blocks, final RMSNorm; `forward(patches (B, N, 3p²), grid)` returns the final
features `(B, N, d_v)` and the list of every block's un-normalised output.

> **Problem (vit_2d_rope): A vision transformer with 2-D RoPE (3 + 2 points)**
>
> (a) Implement `rotate_interleaved`, `VisionRotaryEmbedding2D.position_ids` and `.forward`,
> `VisionBlock.attention` and `.forward`, and `VisionTransformer.forward` (3 points).
> **Deliverable:** code passing
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -k "rope2d or rotate_interleaved or vision_block or vit_shapes"
> ```
> `test_rope2d_position_ids_and_shapes` lists the six `(row, col)` pairs of a 2×3 grid in
> raster order and requires $\cos^2 + \sin^2 = 1$; `test_rope2d_rows_then_cols` pins which
> half of the pairs carries the row; `test_rotate_interleaved_matches_modules_rope` feeds
> your helper the base `RotaryPositionalEmbedding`'s own tables and requires its output.
> `test_rope2d_is_relative` checks that the attention score between two patches depends only
> on their $(\Delta r, \Delta c)$ offset (eq. 5), to 1e-5.
> `test_vision_block_is_translation_invariant` shifts every patch by the same offset and
> requires an unchanged output to 1e-5 (rotating `v` breaks it);
> `test_vision_block_matches_transformer_block_with_identity_rotation` copies your block's
> weights into the base `TransformerBlock(rope=None)` and requires exact agreement at the
> last position and disagreement at the first (bidirectional, both norms in place).
> `test_vit_shapes_and_bidirectional_permutation_equivariance` checks that permuting patches
> together with their positions permutes the output, and that permuting patches without
> their positions does not.
>
> (b) *Written: why rotation is relative* (1 point). Starting from eq. 4, prove eq. 5 for one
> pair (state the two properties of $R$ you use), extend it to a full head under the
> allocation of eq. 6 to show the score depends only on $(\Delta r, \Delta c)$, and then say in
> one sentence why rotating $v$ as well would break `test_vision_block_is_translation_invariant`.
> **Deliverable:** a derivation of at most ten lines plus the sentence.
>
> (c) *Written: window attention at Qwen2.5-VL shapes* (1 point). Qwen2.5-VL's encoder has
> $d_v = 1280$ and 32 layers; 28 of them attend inside 112-px windows ($8 \times 8 = 64$
> patches per window) and 4 attend over the full image. Count the FLOPs of the two attention
> matmuls ($`QK^{\!\top}`$ and $PV$, each $N \cdot S \cdot d_v$ multiply-adds, 2 FLOPs per
> multiply-add; ignore projections) for one layer over the $N = 10{,}764$-patch 1080p frame of
> §1(b), with $S = N$ (full) and $S = 64$ (windowed), then for the whole encoder (28 windowed +
> 4 full) against 32 full layers. **Deliverable:** the four numbers and the two ratios, to two
> significant figures.

**Notice.** Relative position is a property you can test, and the test is the definition.
The same property is why 2-D RoPE extrapolates to resolutions never seen in training better
than learned position tables: Qwen2-VL dropped the absolute-position tables, and with them the
position-interpolation tricks that fixed-resolution ViTs (CLIP, SigLIP) needed when the grid
changed. Qwen2.5-VL kept the scheme and added windowed attention on top of it, which §2(c)
prices: at 1080p the four full-attention layers are almost all of the encoder's remaining
attention cost. Qwen3-VL, which initialises from SigLIP-2, brings an interpolated absolute
table back *alongside* 2-D RoPE, so the question is not settled; the relativity test above is
the property any such choice has to preserve.

---

## §3 The patch merger

**Background.** 256 patch features for a 224×224 image is too many LM tokens for what they
carry. Qwen2-VL concatenates each $m \times m$ block of spatially adjacent patch features and
passes the result through a two-layer MLP into the LM width [1]. With $x_i \in \mathbb{R}^{d_v}$
the ViT feature of patch $i$ and $\mathcal{C}_j$ the $m^2$ raster indices of merged cell $j$
(row-major inside the cell),

```math
e_j = W_2 \, \mathrm{SiLU}\!\Big( W_1 \big[\mathrm{RMSNorm}(x_i)\big]_{i \in \mathcal{C}_j} \Big) \in \mathbb{R}^{d},
\qquad W_1 \in \mathbb{R}^{m^2 d_v \times m^2 d_v}, \; W_2 \in \mathbb{R}^{d \times m^2 d_v} .
\qquad (7)
```

The compression is $m^2 = 4\times$ in tokens, and it is learned, not pooled. Because the LM's
per-token cost is linear in $n$ and its attention cost quadratic, the merger buys $4\times$ on
the linear layers and the KV cache and $16\times$ on attention over the image tokens; §3(b)
puts numbers on that at Qwen2.5-VL's shapes.

**Spec.** `merge_groups(x (B, gh·gw, d), grid, m) → (B, (gh/m)(gw/m), m²·d)`: each output row
is the concatenation of one `m×m` cell's patches, row-major within the cell, cells in raster
order over the merged grid (Figure 2, middle). `PatchMerger(d_vit, d_model, merge)`: RMSNorm
per patch, merge, `fc1: m²·d_v → m²·d_v`, SiLU, `fc2: m²·d_v → d_model`; `forward(x (B, N,
d_v), grid) → (B, N/m², d_model)` is eq. 7.

> **Problem (merger): The patch merger (1 + 1 points)**
>
> (a) Implement `merge_groups` and `PatchMerger.forward` (1 point). **Deliverable:** code
> passing
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -k "merge_groups or patch_merger"
> ```
> `test_merge_groups_collects_2x2_neighbours` requires merged cell $(0, 1)$ of a 4×6 grid to
> hold raster ids $2, 3, 8, 9$ in that order; `test_patch_merger_exact_with_identity_weights`
> sets `fc1 = I`, `fc2 = [I | 0]` and requires `silu(merge(rmsnorm(x)))` to 1e-6: the norm is
> per patch and before the merge.
>
> (b) *Written: what the merger buys at Qwen2.5-VL-7B shapes* (1 point). Qwen2.5-VL's merger
> has $d_v = 1280$, $m = 2$, $d = 3584$; its language model has about $7.6 \times 10^9$
> parameters and $L = 28$ layers of width $d = 3584$. For the 1080p frame of §1(b) ($N =
> 10{,}764$ patches, $n = 2{,}691$ tokens) compute (i) the merger's parameter count from eq. 7
> (ignore the norm); (ii) the LM's linear-layer FLOPs for the image tokens, $2 P n$, with and
> without the merger; (iii) the LM's attention-matmul FLOPs over the image tokens alone,
> $4 n^2 d$ per layer over 28 layers, with and without the merger. **Deliverable:** the five
> numbers, two significant figures, and one sentence on why the merger is "4× tokens, 16×
> attention".

**Notice.** The merged grid, not the patch grid, is what the LM sees. Everything downstream
(M-RoPE coordinates, token counts, the scatter) is in merged-grid units. Getting the two
grids mixed up is the most common bug in VLM code, which is why Figure 2 draws both and the
test checks the exact raster ids inside a cell. The second thing to notice is in §3(b): at
1080p the attention over image tokens is about 7% of the linear cost *with* the merger and
about 28% without, so the merger is also what keeps a long multi-image context in the
regime where the LM's cost is dominated by its weights rather than by its sequence length.

---

## §4 Splicing images into text

**Background.** The LM sees an image as a run of placeholder tokens:

```
<|vision_start|> <|image_pad|> × 64 <|vision_end|> A man riding a wave on a surfboard. <|endoftext|>
```

The three special tokens are appended to the tokenizer's vocabulary, so the embedding table
and output head grow by three rows. At the embedding layer, the `<|image_pad|>` rows are
overwritten with the merger's output. The loss covers only the caption and the final eos; the
image prefix is never predicted. With $y_t$ the label at position $t$ ($y_t = -100$, the
ignore index, over the prefix) and $z_t$ the logits at position $t$,

```math
\mathcal{L} = -\frac{1}{|\{t : y_{t+1} \ne -100\}|}
\sum_{t :\, y_{t+1} \ne -100} \log \mathrm{softmax}(z_t)_{\,y_{t+1}} ,
\qquad (8)
```

the ordinary next-token loss with the shift done in the loss, not in the data.

**Spec.** `extend_vocab(lm, new_size)`: replace `token_embeddings` and `lm_head` with larger
copies, old rows preserved, new rows initialised near the mean of the old ones. Text-only
logits over the old vocabulary must be unchanged. `build_caption_example(caption_ids, n, cfg,
prompt_ids=None)` returns `(input_ids, labels)` of equal length with `IGNORE_INDEX` over the
prefix (and the optional prompt). `scatter_image_embeds(text_embeds, input_ids, image_embeds,
pad_id)` overwrites the pad positions in order and is a pure function. `VLM.loss(logits,
labels)` is eq. 8.

> **Problem (interleave): Splicing images into text (2 points)**
>
> (a) Implement `extend_vocab`, `build_caption_example`, `scatter_image_embeds` and `VLM.loss`
> (2 points). **Deliverable:** code passing
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -k "extend_vocab or caption_example or scatter_image or loss_ignores"
> ```
> `test_extend_vocab_preserves_text_logits` requires the logits over the old 50 columns to
> match the untouched model to 1e-6 after growing to 53; `test_build_caption_example_layout_and_labels`
> is exact on the layout; `test_scatter_image_embeds_places_rows_in_order` checks the order,
> that the input is not modified, and that a count mismatch raises;
> `test_loss_ignores_image_and_prefix_positions` computes eq. 8 by hand over the four caption
> positions of a toy example.

**Notice.** `test_extend_vocab_preserves_text_logits` is the forgetting guard. Every recipe
that bolts a modality onto a text checkpoint starts from the invariant that the checkpoint's
behaviour is untouched before any multimodal training step. If your VLM cannot pass this
test, you cannot attribute later regressions to training. §7 shows that passing it
guarantees nothing about what training does afterwards.

---

## §5 M-RoPE: 2-D position for image tokens inside the 1-D LM

**Background.** The LM's RoPE indexes tokens by a single integer. An image token has a row
and a column. Qwen2-VL's **multimodal RoPE** [1] keeps three position streams (temporal,
height, width) and splits the rotary pairs among them by section: with 64 pairs, 16 pairs
rotate by the temporal id, 24 by the height id, 24 by the width id. With $c$ the running
counter, a text token at $c$ gets $(c, c, c)$ and advances $c$ by one; an image with merged
grid $(m_h, m_w)$ gives its $i$-th pad token

```math
\begin{aligned}
(t_i, h_i, w_i) &= \big(c,\; c + \lfloor i / m_w \rfloor,\; c + (i \bmod m_w)\big), \qquad i = 0, \dots, m_h m_w - 1, \\
\text{then } c &\leftarrow c + \max(m_h, m_w) ,
\end{aligned}
\qquad (9)
```

i.e. text after the image resumes from the maximum id used so far plus one, so a 64-token
image advances the position counter by only 8. The rotary table is then assembled from the
LM's own 1-D table $\mathrm{cos}[\cdot]$ (shape `(max_len, d_h/2)`) by reading each section's
columns at its own stream's row,

```math
\mathrm{cos}^{\text{M}}_{\,j} =
\begin{cases}
\mathrm{cos}[t]_{\,j}, & 0 \le j < s_t \\
\mathrm{cos}[h]_{\,j}, & s_t \le j < s_t + s_h \\
\mathrm{cos}[w]_{\,j}, & s_t + s_h \le j < s_t + s_h + s_w = d_h / 2 ,
\end{cases}
\qquad (10)
```

and the same for $\sin$. When $t = h = w$ every column comes from the same row, so for text
tokens M-RoPE *is* ordinary RoPE, exactly: the VLM's text-only forward equals the base LM's.
This module's default section is $`(d_h/8, \,3d_h/16, \,3d_h/16)`$ pairs, which at $d_h = 32$ is
$(4, 6, 6)$ and at Qwen2-VL's $d_h = 128$ is their $(16, 24, 24)$.

![Figure 3](samples/fig_mrope.png)

*Figure 3. Left: the three M-RoPE streams for `<|vision_start|>`, a 2×3 merged image,
`<|vision_end|>` and two words (the sequence `test_mrope_position_ids_layout` checks).
Image tokens take their merged-grid coordinates offset by the counter; the text after the
image resumes at $1 + \max(2, 3) = 4$ where a 1-D scheme would be at 7. Right: how
`MRotaryEmbedding` builds the table, eq. 10: one frequency ladder, three index streams,
sections $(4, 6, 6)$ of the 16 pairs at $d_h = 32$.*

**Spec.** `get_mrope_position_ids(input_ids (T,), image_grids, cfg) → (3, T)` is eq. 9;
text-only input gives `arange(T)` on all three streams. `MRotaryEmbedding(lm_rope, section)`
reuses the LM's `cos_cached` / `sin_cached` tables: `forward(position_ids (B, 3, T)) → (cos,
sin)` each `(B, T, d_h/2)` by eq. 10, with no head axis, so `unsqueeze(1)` before rotating
`q, k: (B, H, T, d_h)`. `VLM.forward(input_ids, patches, grid, position_ids=None)` embeds,
scatters the image (via `encode_images`), derives the position ids, runs every LM block with
`_attention` (the layer's own projections, `rotate_interleaved` with the M-RoPE tables, a
causal mask) and the layer's FFN, then `ln_final` and `lm_head`. `VLM.generate` decodes
greedily or with nucleus sampling behind the image prefix, one full forward per token,
carrying the position ids and extending all three streams by one per text token.

> **Problem (mrope): Multimodal RoPE and the full forward (3 + 2 points)**
>
> (a) Implement `get_mrope_position_ids`, `MRotaryEmbedding.forward`, `VLM.encode_images`,
> `VLM._attention`, `VLM.forward` and `VLM.generate` (3 points). **Deliverable:** code passing
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -k "mrope or text_only_matches_plain_lm or vlm_forward_shapes or generate_returns"
> ```
> Depends on §4: the test fixture builds a `VLM`, which calls your `extend_vocab`, so finish
> §4 first (otherwise these tests fail with `NotImplementedError` in §4 code).
> `test_mrope_position_ids_layout` is exact on Figure 3's sequence;
> `test_mrope_text_only_is_arange_and_equals_1d_rope` requires `torch.equal` with the LM's
> table, not `allclose`; `test_mrope_sections_cover_table` feeds three different ids per
> stream with section $(1, 1, 2)$ and checks which table row each column was read from (eq.
> 10); `test_vlm_text_only_matches_plain_lm_exactly` is the key test: with
> no image, the VLM's forward and `TransformerLM.forward` agree to 1e-6.
> `test_vlm_forward_shapes_and_image_dependence` and
> `test_generate_returns_token_lists_and_strips_eos` grade the image-conditioned forward and
> greedy decoding.
>
> (b) *Written: M-RoPE bookkeeping and the text-only reduction* (2 points). (i) For the
> sequence `<|vision_start|>`, one 1080p image at Qwen2.5-VL's default cap (merged grid
> $39 \times 69$ from §1(b)), `<|vision_end|>`, then a 20-token caption, give the three ids of
> `<|vision_start|>`, of the first and the last image token, of `<|vision_end|>` and of the
> last caption token, and the largest position id used; compare with a 1-D scheme that numbers
> every token. (ii) Using eq. 10, show in at most ten lines that when the three streams carry
> the same id the `MRotaryEmbedding` output is the LM's 1-D table row, so that the text-only
> `VLM.forward` can equal `TransformerLM.forward`; then name the one further condition on the
> forward that the test's 1e-6 tolerance needs. **Deliverable:** the five id triples and the
> two maxima, plus the derivation.

**Notice.** Position ids are a *semantic* choice. Giving image tokens 2-D coordinates tells
attention that patch $(3, 4)$ is near patch $(3, 5)$ and far from $(10, 4)$, which a flat
`arange` would not. The "resume from max + 1" rule means a long document with many images
uses far fewer positions than tokens (§5(b): a 2,691-token image advances the counter by 69),
which is why Qwen2-VL extrapolates to long video better than models that number image tokens
sequentially, and why Qwen2.5-VL could make the temporal id proportional to wall-clock time.
When you read a multimodal model card, the position-id scheme is the thing to look for.

---

## §6 DeepStack: let early LM layers see the image too (optional)

**Background.** In the plain recipe, image information enters at the embedding layer only,
through the final ViT features. Qwen3-VL's DeepStack [3], from Meng et al. [10], additionally
takes features from intermediate ViT layers (three levels of the encoder), passes each
through its own merger, and *adds* them to the hidden states at the image positions after
the first three LM layers (one level per layer). With
$x^{(i)}$ the residual stream after LM block $i$, $M$ the set of image positions, and
$e^{(k)}$ the output of merger $k$ on ViT block $v_k$'s features,

```math
x^{(i)}_{\text{in to block } i+1} \;=\; x^{(i)} + \mathbb{1}[\,\cdot \in M\,] \cdot e^{(k)}
\qquad \text{for every } k \text{ with } \ell_k = i ,
\qquad (11)
```

so low-level visual detail reaches the LM without having to survive the whole ViT.

**Spec.** `VLMConfig.deepstack_vit_layers` ($v_k$) and `deepstack_lm_layers` ($\ell_k$) are
parallel tuples. `VLM.encode_images` returns the merged final features and the list of
merged intermediate features; `VLM.forward` adds `deep[k]` to the hidden state at the image
positions *after the FFN residual* of LM layer $\ell_k$, i.e. on that block's output, which is
the input to the next block's `ln1` (or to `ln_final`).

> **Problem (deepstack): DeepStack injection (1 point)**
>
> (a) Make the DeepStack branch of `VLM.encode_images` and `VLM.forward` work (1 point;
> optional). **Deliverable:** code passing
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -k "deepstack"
> ```
> `test_deepstack_injection_point_is_after_the_block_residual` taps the hidden state entering
> the next block with a forward hook and requires exactly `plain + deep[k]` at the image
> positions (eq. 11), for injection after layer 0 and after the last layer;
> `test_deepstack_changes_output_only_when_enabled` requires the plain model back when the
> extra merger's output projection is zeroed.
>
> There is no separate stub for this problem: `VLM.encode_images` and `VLM.forward` belong to
> Problem (mrope), and the DeepStack branch is step 3 of the first TODO block and step 5 of
> the second. With `deepstack_vit_layers` empty (the default) those steps are no-ops, so §5's
> tests pass without them; implement them here to earn this point.

**Notice.** The reference runs train both variants under the same budget (§7): DeepStack
reaches a lower training loss (1.54 vs 1.81) and a *lower* BLEU-4 (0.140 vs 0.161) with more
diverse captions. At this scale the extra path is extra capacity for a 118k-image dataset to
be memorised through, not extra signal. The value of the exercise is that "where the image
enters" is now a dial you can turn and measure, and that a dial which helps at Qwen3-VL's
scale can hurt at yours.

---

## §7 Training

**Data.** COCO 2017 captions [11, 12]: 118,287 training images with 591,753 captions, 5,000
validation images with 25,014 captions. Download `train2017.zip`, `val2017.zip` and
`annotations_trainval2017.zip` from cocodataset.org into `data/vlm/raw/` (about 19 GB
unpacked). `prep` decodes each image once, resizes the short side and center-crops to a
square, and stores a uint8 memmap plus tokenized captions; two minutes per resolution.

```bash
python -m nano_everything.vlm.train prep                              # → data/vlm/coco224 (default)
python -m nano_everything.vlm.train prep --size 256 --out $NANO_DATA/vlm/coco256   # for random-crop augmentation
```

**Model.** LM: the base TinyStories checkpoint `data/base/ckpt/tinystories.pt` ($d = 512$, 4
layers, 16 heads, 10k BPE vocab, 22.7M parameters), vocabulary extended by 3. ViT: from
scratch (see §2 for why that is the one place this module departs from the real recipe),
14-px patches, $d_v = 384$, 6 layers, 6 heads, 10.8M parameters. Merger: 3.1M (eq. 7 at
$d_v = 384$, $d = 512$: $1536^2 + 1536 \cdot 512$). A 224×224 image costs 64 LM tokens; a
caption averages 13.

**Recipe, run A (the base recipe).** Stage 1 (2,000 steps): LM frozen, ViT and merger train
at lr 6e-4. The image features learn to speak the LM's language while the LM cannot drift.
Stage 2 (18,000 steps): everything trains, LM at lr 1e-4, ViT at the cosine-decayed 6e-4.
Batch 256, bf16 autocast, AdamW, gradient clipping at 1.0. Roughly 1.7 GPU-hours on one H200
(65 minutes if the node is otherwise idle); pick a GPU with `CUDA_VISIBLE_DEVICES`.

```bash
python -m nano_everything.vlm.train train --out main                                        # ~1.7 GPU-h
python -m nano_everything.vlm.train train --out deepstack --deepstack-vit 1 3 --deepstack-lm 0 1   # §6 variant, ~1.2 GPU-h
python -m nano_everything.vlm.train eval --ckpt $NANO_DATA/vlm/runs/main/final.pt                 # BLEU on 5,000 val images
```

The loss should fall from 6.7 to about 3.6 by the end of stage 1, drop to 2.8 within 500
steps of unfreezing, and reach 1.8 by step 20,000. A smoke configuration (`--split val
--stage1-steps 100 --stage2-steps 300 --batch 128`) runs in under a minute and should take the
loss from about 6.7 to below 3.0.

**Run B (text replay).** Continue run A for 3,000 steps with `--text-mix 0.3`: three batches
in ten are text-only TinyStories windows (`--text-data`, default
`data/dlm/tinystories_train_ids.npy`), trained with the ordinary LM loss through the same
forward. About 10 GPU-minutes.

```bash
python -m nano_everything.vlm.train train --out main_textmix --init-ckpt $NANO_DATA/vlm/runs/main/final.pt \
    --stage1-steps 0 --stage2-steps 3000 --warmup 100 --lr 2e-4 --lr-lm 5e-5 --text-mix 0.3
python -m nano_everything.vlm.train text --ckpt $NANO_DATA/vlm/runs/main/final.pt $NANO_DATA/vlm/runs/main_textmix/final.pt
```

**Run C (augmentation + more steps; the released model).** Continue run B on the 256-px data
with a random 224-px crop and horizontal flip per image (`--crop 224 --flip`), text replay
kept at 0.3; evaluation center-crops. The released weights are the step-15,000 checkpoint of
a 30,000-step cosine schedule followed by a 3,000-step anneal to zero (the Notice on data
loading below explains why, and shows that finishing the schedule changes nothing). About
1.1 GPU-hours.

```bash
python -m nano_everything.vlm.train train --data $NANO_DATA/vlm/coco256 --out main_aug \
    --init-ckpt $NANO_DATA/vlm/runs/main_textmix/final.pt --stage1-steps 0 --stage2-steps 30000 \
    --warmup 200 --lr 3e-4 --lr-lm 5e-5 --text-mix 0.3 --crop 224 --flip --save-every 5000
# (stopped after the step-15000 ckpt.pt was written; then the anneal:)
python -m nano_everything.vlm.train train --data $NANO_DATA/vlm/coco256 --out main_aug_anneal \
    --init-ckpt $NANO_DATA/vlm/runs/main_aug/ckpt.pt --stage1-steps 0 --stage2-steps 3000 \
    --warmup 50 --lr 1.5e-4 --lr-lm 2.5e-5 --text-mix 0.3 --crop 224 --flip --save-every 0
# to finish an interrupted schedule instead: --init-ckpt <ckpt.pt> --start-step 15000 (same flags as the first command)
python -m nano_everything.vlm.train eval --ckpt $NANO_DATA/vlm/runs/main_aug_anneal/final.pt \
    --data $NANO_DATA/vlm/coco256 --samples-md modules/02_vlm/samples.md --num-samples 10
```

**Metric.** Corpus BLEU [13] against the five references, word-level after lower-casing and
stripping punctuation. With $p_k$ the clipped $k$-gram precision over the corpus, $c$ the
total hypothesis length and $r$ the sum of the reference lengths *closest* to each
hypothesis,

```math
\text{BLEU-}n = \text{BP} \cdot \exp\Big( \frac{1}{n} \sum_{k=1}^{n} \log p_k \Big), \qquad
\text{BP} = \begin{cases} 1, & c > r \\
e^{\,1 - r / c}, & c \le r . \end{cases}
\qquad (12)
```

`corpus_bleu(hypotheses, references)` in the reference implements it; the §7 test pins the
clipping and the closest-reference rule.

> **Problem (train_and_caption): Train it and caption held-out images (3 + 1 points)**
>
> (a) Implement `corpus_bleu` (eq. 12), pass the GPU overfit test, then train run A (or your
> own recipe) and evaluate on the 5,000 validation images (3 points). **Deliverable:** code
> passing
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -k "overfit or corpus_bleu"
> ```
> (`test_corpus_bleu_basics` checks clipped counts, the zero-precision case and that the
> brevity penalty uses the closest reference length; `test_overfit_tiny_batch_on_gpu` must
> drive four examples to below 5% of the initial loss in 150 steps and decode them back
> greedily), plus the `eval.json`, `modules/02_vlm/samples.md`, and a paragraph on what the
> model gets right and wrong.
>
> (b) *Written: BLEU by hand* (1 point). Hypothesis `a man riding a wave on a surfboard`
> (8 words); references `a man riding a wave on top of a surfboard` (10 words) and `a surfer
> rides a wave` (5 words). Compute $p_1, \dots, p_4$ with clipping, the brevity penalty by the
> closest-reference rule, and BLEU-1 and BLEU-4 from eq. 12. **Deliverable:** the six numbers
> to two decimals, with the matched $n$-grams listed.

**Results from the reference runs** (one H200 each; 5,000 held-out val2017 images, word-level
corpus BLEU against the 5 references, greedy decoding unless stated). *Gist-correct* is a
manual judgment on the same 30 random validation images for every checkpoint: the caption
names the main subject or activity (a wrong species or object is a miss, a wrong colour or
count is not). *Text ppl* is the perplexity of the VLM's language model on 256 windows × 256
tokens of TinyStories validation text; the base LM scores 3.57.

| Run | Steps | Train loss at end | BLEU-1 | BLEU-4 | Distinct | Gist-correct | Text ppl |
|---|---|---|---|---|---|---|---|
| A main | 20k | 1.81 | 0.560 | 0.161 | 0.77 | 16/30 | 67.2 |
| A main, T=0.7 top-p 0.9 | | | 0.522 | 0.124 | 0.97 | | |
| A DeepStack (ViT 1,3 → LM 0,1) | 20k | 1.54 | 0.540 | 0.140 | 0.91 | 17/30 | |
| B +text replay 0.3 | +3k | 1.65 (text) | 0.558 | 0.156 | 0.79 | 15/30 | 4.82 |
| C +crop/flip, 256-px source (released) | +15k +3k anneal | 1.74 | **0.616** | **0.208** | 0.69 | **18/30** | **4.16** |
| C, T=0.7 top-p 0.9 | | | 0.564 | 0.156 | 0.94 | | |
| C before the anneal (step-15k ckpt) | +15k | 1.83 | 0.608 | 0.203 | 0.64 | 17/30 | |
| C′ full schedule: resumed to 30k, +3k anneal (not released) | +30k +3k | 1.71 | 0.616 | 0.206 | 0.75 | 18/30 | 4.14 |

Wall clock: A main 102 min (shared node), A DeepStack 72 min, B 10 min, C 55 min to the 15k
checkpoint plus 10 min of anneal, C′ a further 52 + 10 min.

What the model gets right: the scene type and the dominant object in about half of the
images for run A and 60% (18 of 30) for run C (baseball, skiing, zebras, giraffes, buses,
pizza, tennis, skateboard tricks), in fluent, caption-shaped English with correct articles
and prepositions. What it gets wrong: visually similar large objects (bus vs airplane, sheep
vs cows), scenes COCO under-represents (parking meters, airports, trays of fish),
hallucinated secondary objects that co-occur in COCO ("and a laptop", "holding a remote"),
and counts. For scale, Show-and-Tell (2015) [19] reported BLEU-4 about 0.28 on COCO with an
ImageNet-pretrained CNN; modern VLMs with pretrained encoders exceed 0.40. This is what a
10.8M-parameter encoder trained from scratch on 118k images can see.

**Notice: alignment is cheap, grounding is not.** Stage 1 (LM frozen) plateaus at loss 3.6:
fluent caption-shaped text within a few hundred steps, because the LM already knows English
and the merger only has to find the right directions in embedding space. Unfreezing the LM at
step 2,000 drops the loss to 2.8 within 500 steps; everything after that buys the slow part,
which is the ViT learning to see.

**Notice: greedy decoding collapses toward templates.** The distinct-caption ratio is the
number to watch: 0.77 greedy versus 0.97 sampled for the same weights. Nucleus sampling
raises diversity and costs 4 BLEU-4 points; which you want depends on whether you are
scoring a benchmark or generating training data.

**Notice: DeepStack fits the training set better and captions worse.** Lower train loss
(1.54 vs 1.81) with lower BLEU (0.140 vs 0.161) is a textbook capacity-vs-data signature on
118k images. The Qwen3-VL result is for an encoder with hundreds of millions of parameters
and billions of images; architectural dials do not transfer across scales without re-tuning,
and you should expect to re-measure every one of them.

**Notice: stage 2 forgot how to tell stories, and replay fixed it.** Run the `text`
subcommand. The base checkpoint continues "Once upon a time, there was a little girl named"
with "Mia. Mia loved to play with her toys. One day, she found a new object in her room…".
The run-A language model, after 18,000 caption-only steps at lr 1e-4, answers
"Fir<|endoftext|>" and its TinyStories perplexity has gone from 3.57 to 67.2. Catastrophic
forgetting of the text distribution is the default outcome of full-parameter multimodal
fine-tuning. Run B mixes 30% text-only batches back in for 3,000 steps (about a seventh of
run A's 20,000 steps; 10 minutes of wall clock against 65): perplexity returns to 4.82, the same prompt continues "Mia. Mia loved to
play with her toys. One day, she found a new toy…", and BLEU-4 moves from 0.161 to 0.156,
within noise. The §4 test guaranteed no forgetting *before* training; only the data mixture
guarantees it after. This is why open multimodal recipes that unfreeze the LM report mixing
text-only data into those stages.

**Notice: the loader is the bottleneck, and a schedule you cannot finish needs a plan.** Run
C was meant to be 30,000 steps. At step 18,000 the host filled up with other jobs (load
average above 200 from processes using 96 threads each) and throughput fell from 4.5 to 0.3
steps per second with the GPU idle: this trainer batches on the CPU (memmap reads, crops,
flips, collation in Python threads), so a contended CPU starves the GPU. Two cheap defences
are built in. Cap threads (`OMP_NUM_THREADS=8`; 96 PyTorch threads fight each other under
load) and save `ckpt.pt` every few thousand steps so that a short anneal from the last
checkpoint (`--init-ckpt ckpt.pt`, small peak LR, cosine to zero) is always available, or the
schedule can be finished later with `--start-step`. Once the machine was quiet the schedule
was resumed from the same 15k checkpoint and finished properly (row C′): BLEU-4 0.206 against
0.208, the same 18 of 30 on the gist set, slightly more diverse captions. Fifteen thousand
extra steps bought nothing measurable, which is the real lesson: the from-scratch encoder,
not the step count, is the ceiling.

**Notice: what moved the needle on caption quality.** Not the architecture: data
augmentation and more steps. Run A's 10.8M-parameter ViT sees each of the 118k training
images about 40 times and memorises them; its training loss keeps falling while BLEU stalls.
Run C re-reads the images at 256 px and shows the ViT a different 224-px window and a random
flip every time (`--crop 224 --flip`), then trains 18k more steps with text replay. On the
same 1,000 validation images BLEU-4 went from 0.159 to 0.194 after only 5,000 of those steps,
and the full run ends at 0.208 against 0.156 for run B, with the gist-correct count up from
15 to 18 of 30 and TinyStories perplexity down to 4.16 because replay continued. Two caveats
you should carry into your own experiments. First, the distinct-caption ratio fell from 0.79
to 0.69: a better-fit greedy decoder leans harder on COCO's templates ("A man holding a ...
on a ..."), so BLEU and diversity moved in opposite directions again. Second, the anneal
mattered less than the steps: the step-15k checkpoint before it already had BLEU-4 0.203, and
the 3,000-step decay to zero added half a point and some diversity. When a from-scratch
encoder is the bottleneck, the cheap levers are the ones that change what it sees, not where
its output enters the LM. One more honesty note: no production VLM recipe flips images. A
horizontal flip destroys text and left/right grounding, which captioning does not test and
OCR or referring-expression data would; crop-and-flip is the right tool for this dataset and
the wrong one for the real training mixture.

---

## Try it

The released checkpoint is run C, at `data/vlm/ckpt/final.pt`; `play` defaults to it (`bash
scripts/download_checkpoints.sh vlm` fetches it). Any image file works; by default it is
resized to 256 px on the short side and center-cropped to 224, the scale the model was
trained at. `play` runs on CPU in about four seconds if no GPU is visible. `--temperature 0`
(the default) is greedy and deterministic; with a positive temperature the output is
nucleus-sampled and `--seed` makes it reproducible. `--demo N` needs the COCO `val2017/`
folder under `data/vlm/raw/`; it prints a reference caption next to each generation when the
`prep` output is present and falls back to images alone otherwise. `--dynamic` replaces the
crop with §1's `smart_resize` under a $224^2$-pixel cap (and a $112^2$ floor), so the grid
varies with the aspect ratio.

```bash
# five random held-out COCO val2017 images: path, one reference, generation
python -m nano_everything.vlm.train play --demo 5

# your own image
python -m nano_everything.vlm.train play --image /path/to/photo.jpg

# force the caption to start with a prompt
python -m nano_everything.vlm.train play --image photo.jpg --prompt "Two cats"

# nucleus sampling instead of greedy; aspect-preserving dynamic resolution instead of the crop
python -m nano_everything.vlm.train play --image photo.jpg --temperature 0.7
python -m nano_everything.vlm.train play --image photo.jpg --dynamic
```

![captions on held-out images](samples/captions.gif)

Real output of `play --demo 5` with the released checkpoint (the five images are drawn with
the default seed, not selected):

```
$ python -m nano_everything.vlm.train play --demo 5

image:      $NANO_DATA/vlm/raw/val2017/000000365098.jpg
reference:  An empty boat in the water near a tree
generated:  A herd of cattle standing on top of a green boat.

image:      $NANO_DATA/vlm/raw/val2017/000000398905.jpg
reference:  A person is sitting at a keyboard near a microphone.
generated:  A woman holding a Nintendo Wii game controller.

image:      $NANO_DATA/vlm/raw/val2017/000000035682.jpg
reference:  Eating a donut makes for a quick and easy breakfast.
generated:  A group of people sitting around a table with a cake.

image:      $NANO_DATA/vlm/raw/val2017/000000243867.jpg
reference:  a bus and a car on a city street
generated:  A white car is parked on the side of the road.

image:      $NANO_DATA/vlm/raw/val2017/000000483050.jpg
reference:  A large bed with two lamps on either side lighting the room.
generated:  A bed with a white and red blanket on top of it.
```

Judge it honestly: two of the five are right (the bed; the car on a street, where the
reference also has a bus), two have the scene but the wrong object (there is a boat but no
cattle; the donuts became a cake on a table), and the keyboard-and-microphone image is a miss,
although "holding a device" is the right kind of guess. The same draw continues in
`modules/02_vlm/samples.md`, ten random validation images with the generated caption next to
all five references and the misses left in (a box of donuts read as bread and a knife; a
wall-mounted phone read as a clock). On the separate 30-image gist set the released model
scores 18 of 30; expect roughly that, with COCO's animals, sports, food and vehicles as the
reliable categories and cluttered indoor scenes as the unreliable ones.

The gallery below is the opposite kind of sample, chosen by metric: 200 random held-out
images were captioned greedily, each caption scored against its five references with the
module's own BLEU, and the six best well-formed sentences kept (64 of the 200 reach BLEU-1
0.7; `modules/02_vlm/make_showcase.py`, full table and the worst cases in
`samples/showcase.md`). It shows what the model gets right when it is right; even here one
detail is invented, the weather vane on the clock tower is not in the crop.

![six captions selected by BLEU against the references](samples/showcase_gallery.gif)

*Figure 4. Six held-out COCO val2017 images and the released model's greedy captions,
selected by per-image BLEU against the five references (criterion and pass rate in
`samples/showcase.md`: 64 of 200 candidates reach BLEU-1 0.7; corpus BLEU-1 / BLEU-4 over the
200 is 0.621 / 0.205 against 0.616 / 0.208 on the full 5,000).*

Real output on the COCO image `val2017/000000039769.jpg` (two cats on a pink couch with
remote controls):

```
$ python -m nano_everything.vlm.train play --image $NANO_DATA/vlm/raw/val2017/000000039769.jpg
image: .../val2017/000000039769.jpg  grid (16, 16) → 64 image tokens
A dog laying on a pink blanket with a person.

$ python -m nano_everything.vlm.train play --image .../000000039769.jpg --prompt "Two cats"
Two cats laying on a bed with a pink blanket.

$ python -m nano_everything.vlm.train play --image .../000000039769.jpg --dynamic
image: .../val2017/000000039769.jpg  grid (12, 18) → 54 image tokens
A cat laying on a bed with a stuffed animal.

$ python -m nano_everything.vlm.train play --image .../000000039769.jpg --temperature 0.7
A large brown dog laying on a pink blanket.
```

Three things to notice in that transcript. The model finds the pink blanket and a pet every
time but calls the cats a dog; cat-versus-dog on a couch is exactly the kind of fine-grained
distinction a 10.8M-parameter encoder trained on 118k images does not resolve. The prompt
fixes it: given "Two cats" the rest of the caption is right. And `--dynamic` works
mechanically (the 2-D RoPE and M-RoPE accept any grid; eq. 1 on the 640×480 photo under the
$224^2$ cap gives a 12×18 patch grid and 54 tokens) and here the uncropped view even recovers
the cat, but a ViT trained at a single 16×16 grid is not reliably better at another one;
Qwen2-VL trains at many resolutions precisely so that the grid is not a variable at test
time. Add a resolution-sampling step to the trainer if you want to see that done properly.

---

## Appendix A: how this maps to the real system

Named systems: Qwen2-VL (Alibaba 2024), Qwen2.5-VL (2025), Qwen3-VL (2025), LLaVA / LLaVA-1.5
(2023), InternVL (2024), Pixtral (2024), Gemma 3 (2025). One row per component. SAME means
the mechanism is the production one at smaller width/depth/data; SIMPLIFIED says what the
real one is; OMITTED says why it is not here.

| Component | This module (`vlm/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Data | COCO 2017 captions, 118k images, 5 captions each | Qwen2-VL: web image-text pairs, OCR, grounding, interleaved documents, video (billions of examples) | SIMPLIFIED (one task, one dataset) |
| Dynamic resolution (§1) | `smart_resize` to multiples of 28 within a pixel budget, aspect preserved | Qwen2-VL `smart_resize` in `image_processing_qwen2_vl.py` (same code, `min_pixels` / `max_pixels` per deployment); LLaVA-1.5 uses a fixed 336 px | SAME |
| Patchify (§1) | 14-px patches in raster order, `merge_groups` gathers each 2×2 | Qwen2-VL stores patches so each 2×2 merge group is contiguous; same tokens, different order | SAME (ordering convention) |
| Vision encoder (§2) | ViT $d_v = 384$, 6 layers, trained from scratch on captions | Qwen2-VL: DFN ViT (about 675M) pretrained contrastively; Qwen2.5-VL: own ViT with CLIP pretraining then alignment; Qwen3-VL: SigLIP-2; LLaVA-1.5: frozen CLIP ViT-L/14-336 | SIMPLIFIED, and the one real divergence: every real system starts from a contrastively pretrained encoder (Module 12); this is why our captions trail |
| Vision position (§2) | 2-D RoPE on interleaved pairs, no absolute table | Qwen2-VL / 2.5-VL: 2-D RoPE with the rotate-half layout, no absolute table; Qwen3-VL adds an interpolated absolute table alongside | SAME for 2-VL / 2.5-VL up to a channel permutation; SIMPLIFIED vs 3-VL |
| Window attention | none; full attention in every ViT layer | Qwen2.5-VL: 112-px windows (8×8 patches, 4×4 merged tokens) in all but 4 layers (`fullatt_block_indexes`) | OMITTED (16×16 grids make it moot; §2(c) prices it, Appendix B lists it as an extension) |
| Patch merger (§3) | RMSNorm → 2×2 concat → Linear → SiLU → Linear | Qwen2-VL `PatchMerger`: LayerNorm → concat → Linear → GELU → Linear; Qwen2.5-VL switches to RMSNorm; LLaVA: 2-layer MLP, no merge | SIMPLIFIED (norm and activation borrowed from `modules.py`) |
| Interleaving (§4) | `<\|vision_start\|>`, `<\|image_pad\|>`×n, `<\|vision_end\|>`; `masked_scatter`; loss on text only | identical in `Qwen2VLModel.forward`; LLaVA uses one `<image>` token expanded the same way | SAME |
| M-RoPE (§5) | three id streams, chunked sections of one frequency ladder, text resumes at max + 1 | Qwen2-VL `get_rope_index` + `apply_multimodal_rotary_pos_emb`, `mrope_section = (16, 24, 24)`; Qwen2.5-VL scales the temporal id by wall-clock time; Qwen3-VL interleaves the sections; LLaVA and Gemma 3 use 1-D ids | SAME (Qwen2-VL); SIMPLIFIED vs 2.5-VL / 3-VL |
| DeepStack (§6) | intermediate ViT features through their own mergers, added after early LM layers | Qwen3-VL DeepStack (`deepstack_visual_indexes`), from Meng et al. 2024 | SAME |
| Objective | next-token cross-entropy on caption + eos | same; real recipes add OCR / grounding / VQA formats under the same loss | SAME |
| Recipe (§7) | stage 1 ViT + merger with LM frozen, stage 2 everything, text replay in stage 2 | Qwen2-VL: stage 1 vision side with LM frozen, stage 2 all, stage 3 instruction tuning; text data mixed into the LM-training stages | SIMPLIFIED (no instruction stage, one dataset) |
| Augmentation (§7) | random 224-px crop from 256, horizontal flip | none; flips break OCR and left/right grounding | SIMPLIFIED (a captioning-only shortcut; see the last Notice of §7) |
| Inference | greedy or nucleus decoding behind an image prefix, full forward per step | same decoding; served with a KV cache (Module 1) | SAME (no cache) |
| Evaluation | corpus BLEU-1..4 against 5 references, text-only perplexity, manual gist rate | MMMU, DocVQA, MathVista, video benchmarks | SIMPLIFIED |

The same mapping by system, for reading the papers side by side:

| Our piece | Qwen2-VL | Qwen2.5-VL | Qwen3-VL | LLaVA-1.5 |
|---|---|---|---|---|
| `smart_resize` | same | same | same | fixed 336 px |
| ViT | from scratch (ours) vs DFN-675M pretrained | own ViT, CLIP-pretrained, 112-px window attention | SigLIP-2 init | frozen CLIP ViT-L |
| vision PE | 2-D RoPE (ours: interleaved pairs) | 2-D RoPE | 2-D RoPE + interpolated absolute | learned absolute |
| `PatchMerger` | LayerNorm + GELU MLP | RMSNorm + GELU MLP | same as 2.5 | 2-layer MLP, no merge |
| M-RoPE | sections (16, 24, 24), chunked | same, absolute-time temporal id | interleaved sections | 1-D |
| DeepStack | none | none | yes | none |
| stage 1 | vision side only, LM frozen | same | same | projector only |
| data augmentation | none | none | none | none |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 preprocess | `transformers` `image_processing_qwen2_vl.py` (`smart_resize`, the patch flattening with `merge_size`); Qwen2-VL paper §2.1 (naive dynamic resolution) |
| §2 ViT | `modeling_qwen2_vl.py` (`VisionRotaryEmbedding`, `Qwen2VLVisionBlock`, `rot_pos_emb`); Qwen2.5-VL report §2.1.1 and Table 1 (window attention, the four full-attention block indexes); RoFormer §3.2 (derivation) and §3.4 (the proof) |
| §3 merger | `modeling_qwen2_vl.py` `PatchMerger` (LayerNorm, GELU); `modeling_qwen2_5_vl.py` `Qwen2_5_VLPatchMerger` (RMSNorm, GELU) |
| §4 interleave | `Qwen2VLModel.forward` (`masked_scatter` of `image_embeds` into `inputs_embeds`); LLaVA `prepare_inputs_labels_for_multimodal` |
| §5 M-RoPE | `modeling_qwen2_vl.py` `get_rope_index` and `apply_multimodal_rotary_pos_emb`; Qwen2-VL paper §2.1 and Figure 3 (M-RoPE); Qwen2.5-VL report §2.1.3 (absolute-time ids); Qwen3-VL report §2.1 (interleaved sections) |
| §6 DeepStack | `modeling_qwen3_vl.py` (`deepstack_visual_indexes`, the per-layer add at `visual_pos_masks`); Qwen3-VL report §2.2; Meng et al. 2024 §3.2 and Algorithm 1 |
| §7 recipe | Qwen2-VL paper §2.2 (three-stage training); LLaVA §4.2 (two-stage, projector first) |

Reading order: the Qwen2-VL paper [1] for §1, §2, §5; the Qwen2.5-VL report [2] for window
attention and absolute-time M-RoPE; the Qwen3-VL report [3] for DeepStack and interleaved
M-RoPE; the LLaVA papers [4, 5] for the two-stage recipe in its simplest form.

## Appendix B: extensions

- **Window attention in the ViT** (Qwen2.5-VL): full attention in 4 layers, 112-px windows
  (8×8 patches, 4×4 merged tokens) elsewhere. Cuts encoder attention from quadratic to linear
  in patches; §2(c) is the before-and-after count.
- **Swap the encoder for a pretrained SigLIP or DINOv2 ViT-S/14** via its HF weights (or
  Module 12's own CLIP), freeze it, keep your merger and M-RoPE, and rerun stage 1 with the
  same budget. This turns the divergent row of Appendix A into SAME and reproduces the central
  finding of the VLM literature: alignment, not vision learning, is the cheap part. About one
  GPU-hour; it is the first thing to do if you want captions that compete with the numbers in
  the papers.
- **Serve it with the engine.** Module 1's model runner needs one change: prefill with
  precomputed image embeddings and M-RoPE position ids. Prefix caching then shares identical
  images across requests for free, and the KV bytes of §1(b) become a measurable number.
- **Multi-resolution training.** Sample `max_pixels` per batch so `--dynamic` stops
  degrading; §1 and §5 already support variable grids, only the collation is missing.
- **Multi-image and video.** `get_mrope_position_ids` already takes a list of grids; video
  adds a temporal id per frame (Qwen2.5-VL makes it proportional to seconds). Build the
  dataset collation and test it.
- **Visual question answering.** Replace the captioning prompt with a question; the
  `prompt_ids` argument of `build_caption_example` is the hook.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 preprocess | 2 | 2 (b) | 4 |
| §2 vit_2d_rope | 3 | 2 (b, c) | 5 |
| §3 merger | 1 | 1 (b) | 2 |
| §4 interleave | 2 | | 2 |
| §5 mrope | 3 | 2 (b) | 5 |
| §6 deepstack (optional) | 1 | | 1 |
| §7 train_and_caption | 3 | 1 (b) | 4 |
| **Total** | **15** | **8** | **23** |

Code points are earned by the `-k` groups passing with `VLM_IMPL=skeleton`; written points by
matching Appendix D within rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (preprocess) part (b): vision-token accounting at Qwen2.5-VL-7B shapes</summary>

(i) Eq. 1 with $f = 28$: $\mathrm{rnd}_{28}(1080) = 28 \cdot 39 = 1092$,
$\mathrm{rnd}_{28}(1920) = 28 \cdot 69 = 1932$; $1092 \cdot 1932 = 2{,}109{,}744 <
12{,}845{,}056$, so no rescale. Patch grid $78 \times 138$, $N = 10{,}764$ patches; merged
grid $39 \times 69$, $n = 2{,}691$ LM tokens (eq. 2).

(ii) Eq. 3: $2 \cdot 28 \cdot 4 \cdot 128 \cdot 2 = 57{,}344$ B ≈ 57 kB per token (56 KiB);
for the image $2{,}691 \cdot 57{,}344 = 1.54 \times 10^8$ B ≈ 150 MB.

(iii) Without the merger every patch is a token: $10{,}764$ tokens, $10{,}764 \cdot 57{,}344 =
6.17 \times 10^8$ B ≈ 620 MB.

(iv) $\bar H \bar W = 2{,}109{,}744 > 1{,}003{,}520$, so $\beta = \sqrt{1920 \cdot 1080 /
1{,}003{,}520} = \sqrt{2.066} = 1.4375$; $\bar H = 28 \lfloor 1080 / (1.4375 \cdot 28) \rfloor
= 28 \cdot 26 = 728$, $\bar W = 28 \lfloor 1920 / (1.4375 \cdot 28) \rfloor = 28 \cdot 47 =
1316$ ($728 \cdot 1316 = 958{,}048 \le P_{\max}$). Grid $52 \times 94$, $4{,}888$ patches,
$n = 26 \cdot 47 = 1{,}222$ tokens, $1{,}222 \cdot 57{,}344 = 7.0 \times 10^7$ B ≈ 70 MB.

| | resized (width × height) | patch grid $g_h \times g_w$ | LM tokens | KV bytes, image |
|---|---|---|---|---|
| (i) default cap, merger | 1932 × 1092 | 78 × 138 | 2,691 | 150 MB |
| (iii) default cap, no merger | 1932 × 1092 | 78 × 138 | 10,764 | 620 MB |
| (iv) cap $1280 \cdot 28^2$, merger | 1316 × 728 | 52 × 94 | 1,222 | 70 MB |

The merger is a fixed 4× (620 → 150 MB); the cap is whatever the deployment sets, and the
common 1280-token cap buys another 2.2× here (150 → 70 MB). Together a 1080p frame costs
1,222 tokens instead of 10,764, 8.8× fewer. The merger is the architectural saving, the cap
is the operational one, and only the cap can be turned at serving time.

</details>

<details><summary>Problem (vit_2d_rope) part (b): why rotation is relative</summary>

Two facts about $R(\alpha)$: it is orthogonal, $`R(\alpha)^{\!\top} = R(-\alpha)`$, and rotations
compose by adding angles, $R(\alpha) R(\beta) = R(\alpha + \beta)$. For one pair with
frequency $\omega$,

```math
\langle R(\omega p_q) q, R(\omega p_k) k \rangle
= q^{\!\top} R(\omega p_q)^{\!\top} R(\omega p_k) k
= q^{\!\top} R(-\omega p_q) R(\omega p_k) k
= q^{\!\top} R(\omega (p_k - p_q)) k ,
```

which is eq. 5. A head's score is the sum over its $d_h / 2$ pairs; under eq. 6 pairs
$k < d_h / 4$ use $p = r$ and pairs $k \ge d_h / 4$ use $p = c$, so

```math
q^{\!\top}_{\text{rot}} k_{\text{rot}} = \sum_{k < d_h/4} q_k^{\!\top} R(\omega_k \Delta r)\, k_k
\;+\; \sum_{k \ge d_h/4} q_k^{\!\top} R(\omega_{k - d_h/4} \Delta c)\, k_k ,
```

a function of $(\Delta r, \Delta c)$ and of the un-rotated $q, k$ only. Shifting every patch
by the same $(\delta r, \delta c)$ leaves every $\Delta$ unchanged, hence every score, hence the
softmax weights. The output is $\sum_j p_{tj} v_j$: if $v_j$ were rotated too, the result
would carry $R(\omega p_j)$ with the *absolute* $p_j$, nothing cancels it, and a shift of the
grid would change the block output, which is exactly what
`test_vision_block_is_translation_invariant` forbids (it also checks that a non-uniform
stretch *does* change the output, so the invariance is not an accident of a constant block).

</details>

<details><summary>Problem (vit_2d_rope) part (c): window attention at Qwen2.5-VL shapes</summary>

Per layer, FLOPs $= 2 \cdot 2 \cdot N \cdot S \cdot d_v$ (two matmuls, 2 FLOPs per
multiply-add). Full: $4 \cdot 10{,}764^2 \cdot 1280 = 5.9 \times 10^{11}$. Windowed ($S = 64$):
$4 \cdot 10{,}764 \cdot 64 \cdot 1280 = 3.5 \times 10^{9}$, a ratio of $10{,}764 / 64 = 168$.
Encoder: $28 \cdot 3.5 \times 10^{9} + 4 \cdot 5.9 \times 10^{11} = 2.5 \times 10^{12}$ against
$32 \cdot 5.9 \times 10^{11} = 1.9 \times 10^{13}$ for all-full, 7.7× fewer; the four full
layers are 96% of what remains, which is why Qwen2.5-VL keeps so few of them.

</details>

<details><summary>Problem (merger) part (b): what the merger buys at Qwen2.5-VL-7B shapes</summary>

(i) $m^2 d_v = 4 \cdot 1280 = 5120$. $W_1$: $5120^2 = 2.62 \times 10^7$; $W_2$: $5120 \cdot
3584 = 1.84 \times 10^7$; total $4.5 \times 10^7$ ≈ 45M parameters (the module's merger, at
$d_v = 384$ and $d = 512$, is $1536^2 + 1536 \cdot 512 = 3.1$M, the number in §7).

(ii) Linear FLOPs $2 P n$ with $P = 7.6 \times 10^9$: merged $2 \cdot 7.6 \times 10^9 \cdot
2{,}691 = 4.1 \times 10^{13}$ (41 TFLOP); unmerged $2 \cdot 7.6 \times 10^9 \cdot 10{,}764 =
1.6 \times 10^{14}$ (160 TFLOP). Ratio 4.

(iii) Attention matmuls $4 n^2 d L$: merged $4 \cdot 2{,}691^2 \cdot 3584 \cdot 28 = 2.9 \times
10^{12}$ (2.9 TFLOP); unmerged $4 \cdot 10{,}764^2 \cdot 3584 \cdot 28 = 4.7 \times 10^{13}$
(47 TFLOP). Ratio 16.

The linear layers, the embedding scatter and the KV cache all scale with $n$, so the merger's
$m^2 = 4$ shows up as 4×; the attention matmuls scale with $n^2$, so the same merger shows up
as $m^4 = 16\times$. With the merger, attention over the image is 7% of the linear cost
($2.9 / 41$ TFLOP); without it, 28% ($46.5 / 164$ TFLOP before rounding; the ratio is
$2 n d L / P$, so it grows with $n$).

</details>

<details><summary>Problem (mrope) part (b): M-RoPE bookkeeping and the text-only reduction</summary>

(i) Eq. 9 with $(m_h, m_w) = (39, 69)$. `<|vision_start|>` is text at $c = 0$: $(0, 0, 0)$,
then $c = 1$. First image token ($i = 0$): $(1, 1, 1)$. Last image token ($i = 2690 = 38 \cdot
69 + 68$): $(1, 1 + 38, 1 + 68) = (1, 39, 69)$. The counter resumes at $1 + \max(39, 69) = 70$:
`<|vision_end|>` is $(70, 70, 70)$, the caption occupies $71 \dots 90$, and the last caption
token is $(90, 90, 90)$. Largest id used: 90. A 1-D scheme numbers $1 + 2691 + 1 + 20 = 2713$
tokens as $0 \dots 2712$, so its largest id is 2712, 30× larger; the image advanced M-RoPE's
counter by 69 and the 1-D counter by 2,691.

(ii) Let the LM's table be $C[p, j] = \cos(\omega_j p)$ for pair $j$ (and $S$ likewise). Eq. 10
reads column $j$ from row $t$, $h$ or $w$ according to the section $j$ falls in. If $t = h =
w = p$, every column is read from the same row $p$: $\mathrm{cos}^{\text{M}}_j = C[p, j]$ for
all $j$, i.e. the output *is* row $p$ of the 1-D table, and the three concatenated slices
reproduce it bit for bit (no arithmetic is done, only indexing and `cat`), which is why the
test can use `torch.equal`. Text-only input gives $t = h = w = \mathrm{arange}(T)$ (eq. 9
with no image), so the rotary tables fed to every layer equal `RotaryPositionalEmbedding`'s
at positions $0 \dots T-1$, and `rotate_interleaved` with those tables is the same function
as the LM's RoPE (`test_rotate_interleaved_matches_modules_rope`). The remaining condition
is that `VLM._attention` performs the base layer's operations in the base layer's order
(project, split heads, rotate, causal `scaled_dot_product_attention`, merge, `output_proj`)
with the same tensors; then the floating-point results match to the test's 1e-6 rather than
merely to a looser tolerance.

</details>

<details><summary>Problem (train_and_caption) part (b): BLEU by hand</summary>

Hypothesis $h$ = `a man riding a wave on a surfboard` ($c = 8$). Reference lengths 10 and 5;
the closest to 8 is 10, so $r = 10$ and $\text{BP} = e^{1 - 10/8} = e^{-0.25} = 0.78$.

Unigrams: all 8 appear in reference 1 (`a` occurs 3 times there, so its count of 3 is not
clipped): $p_1 = 8/8 = 1.00$. Bigrams (7): `a man`, `man riding`, `riding a`, `a wave`,
`wave on`, `a surfboard` match reference 1; `on a` does not (reference 1 has `on top`):
$p_2 = 6/7 = 0.86$. Trigrams (6): `a man riding`, `man riding a`, `riding a wave`, `a wave
on` match; `wave on a`, `on a surfboard` do not: $p_3 = 4/6 = 0.67$. 4-grams (5): `a man
riding a`, `man riding a wave`, `riding a wave on` match; the other two do not: $p_4 = 3/5 =
0.60$.

BLEU-1 $= 0.78 \cdot 1.00 = 0.78$. BLEU-4 $= 0.78 \cdot (1.00 \cdot 0.857 \cdot 0.667 \cdot
0.60)^{1/4} = 0.78 \cdot 0.343^{1/4} = 0.78 \cdot 0.765 = 0.60$. `corpus_bleu` returns
`bleu1 = 0.7788`, `bleu4 = 0.5959`. Had the brevity penalty used the *shortest* reference
(5 words), BP would be 1 and BLEU-4 0.77; the closest-reference rule is what
`test_corpus_bleu_basics` pins.

</details>

## References

1. P. Wang, S. Bai, S. Tan, S. Wang, Z. Fan, J. Bai, K. Chen, X. Liu, J. Wang, W. Ge, Y. Fan, K. Dang, M. Du, X. Ren, R. Men, D. Liu, C. Zhou, J. Zhou, J. Lin. *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution.* arXiv:2409.12191, 2024. https://arxiv.org/abs/2409.12191
2. S. Bai, K. Chen, X. Liu, J. Wang, W. Ge, S. Song, K. Dang, P. Wang, S. Wang, J. Tang, H. Zhong, Y. Zhu, M. Yang, Z. Li, J. Wan, P. Wang, W. Ding, Z. Fu, Y. Xu, J. Ye, X. Zhang, T. Xie, Z. Cheng, H. Zhang, Z. Yang, H. Xu, J. Lin. *Qwen2.5-VL Technical Report.* arXiv:2502.13923, 2025. https://arxiv.org/abs/2502.13923
3. S. Bai, Y. Cai, R. Chen, K. Chen, X. Chen, Z. Cheng, L. Deng, W. Ding et al. (Qwen Team). *Qwen3-VL Technical Report.* arXiv:2511.21631, 2025. https://arxiv.org/abs/2511.21631 (code and model cards: https://github.com/QwenLM/Qwen3-VL)
4. H. Liu, C. Li, Q. Wu, Y. J. Lee. *Visual Instruction Tuning.* NeurIPS 2023. https://arxiv.org/abs/2304.08485
5. H. Liu, C. Li, Y. Li, Y. J. Lee. *Improved Baselines with Visual Instruction Tuning.* CVPR 2024. https://arxiv.org/abs/2310.03744
6. A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, N. Houlsby. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021. https://arxiv.org/abs/2010.11929
7. J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864, 2021. https://arxiv.org/abs/2104.09864
8. A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, I. Sutskever. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021. https://arxiv.org/abs/2103.00020
9. X. Zhai, B. Mustafa, A. Kolesnikov, L. Beyer. *Sigmoid Loss for Language Image Pre-Training.* ICCV 2023. https://arxiv.org/abs/2303.15343
10. L. Meng, J. Yang, R. Tian, X. Dai, Z. Wu, J. Gao, Y.-G. Jiang. *DeepStack: Deeply Stacking Visual Tokens is Surprisingly Simple and Effective for LMMs.* NeurIPS 2024. https://arxiv.org/abs/2406.04334
11. T.-Y. Lin, M. Maire, S. Belongie, L. Bourdev, R. Girshick, J. Hays, P. Perona, D. Ramanan, C. L. Zitnick, P. Dollár. *Microsoft COCO: Common Objects in Context.* ECCV 2014. https://arxiv.org/abs/1405.0312
12. X. Chen, H. Fang, T.-Y. Lin, R. Vedantam, S. Gupta, P. Dollár, C. L. Zitnick. *Microsoft COCO Captions: Data Collection and Evaluation Server.* arXiv:1504.00325, 2015. https://arxiv.org/abs/1504.00325
13. K. Papineni, S. Roukos, T. Ward, W.-J. Zhu. *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL 2002. https://aclanthology.org/P02-1040/
14. A. Fang, A. M. Jose, A. Jain, L. Schmidt, A. Toshev, V. Shankar. *Data Filtering Networks.* ICLR 2024. https://arxiv.org/abs/2309.17425
15. Z. Chen, J. Wu, W. Wang, W. Su, G. Chen, S. Xing, M. Zhong, Q. Zhang, X. Zhu, L. Lu, B. Li, P. Luo, T. Lu, Y. Qiao, J. Dai. *InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks.* CVPR 2024. https://arxiv.org/abs/2312.14238
16. Gemma Team. *Gemma 3 Technical Report.* arXiv:2503.19786, 2025. https://arxiv.org/abs/2503.19786
17. P. Agrawal et al. *Pixtral 12B.* arXiv:2410.07073, 2024. https://arxiv.org/abs/2410.07073
18. M. Tschannen, A. Gritsenko, X. Wang, M. F. Naeem, I. Alabdulmohsin, N. Parthasarathy, T. Evans, L. Beyer, Y. Xia, B. Mustafa, O. Hénaff, J. Harmsen, A. Steiner, X. Zhai. *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features.* arXiv:2502.14786, 2025. https://arxiv.org/abs/2502.14786
19. O. Vinyals, A. Toshev, S. Bengio, D. Erhan. *Show and Tell: A Neural Image Caption Generator.* CVPR 2015. https://arxiv.org/abs/1411.4555
