# Module 2: Teach Your Language Model to See

*Part of [nano-everything](../../README.md), module 2. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You turn the base `TransformerLM` into a Qwen-VL-style vision-language model: a vision
transformer with 2-D rotary position, a 2×2 patch merger, placeholder image tokens
spliced into the text stream, multimodal RoPE inside the language model, and (optionally)
Qwen3-VL's DeepStack. You train it on COCO captions on one GPU, measure it against five
human references per image, watch it forget how to write stories, fix that, and then
caption photographs it has never seen. Budget: about 500 lines of code, a day for the
sections, and about 4 GPU-hours on one H200 for every run in §7 (the first usable
model takes 1.7).

---

## What you build

Every frontier model is multimodal now, and the way images enter a language model has
converged on one recipe: a vision transformer turns pixels into a grid of features, a
small projector maps them into the LM's embedding space, and they are spliced into the
token sequence where a placeholder token sits. Qwen2-VL, Qwen2.5-VL, Qwen3-VL, LLaVA,
InternVL, Pixtral and Gemma 3 all do a version of this. The differences that matter are
small and specific: how resolution is handled, how position is encoded for a 2-D grid
inside a 1-D sequence, how many LM tokens an image costs, and which layers see the image.

| Section | Component | Where it bites in your work |
|---|---|---|
| §1 | `smart_resize`, patchify | the token budget of an image, hence context length, KV memory, rollout cost |
| §2 | ViT with 2-D RoPE, bidirectional attention | why one encoder serves any resolution and why position is relative |
| §3 | 2×2 `PatchMerger` | 4× fewer LM tokens per image, learned rather than pooled |
| §4 | vocab extension, scatter, masked loss | how a text checkpoint becomes multimodal without being touched |
| §5 | M-RoPE | the one place the LM itself changes, and why text-only behaviour must be bit-identical |
| §6 | DeepStack | "which layer sees the image" is a design axis, not a detail |
| §7 | two-stage training, text replay, augmentation | what alignment is, why the LM is frozen first, what forgetting looks like |

The deliverable is **tested exactness** for every component and a **real trained model**
at the end. The text-only path of the finished VLM reproduces the base
`TransformerLM.forward` to float precision; that test is what lets you trust the rest.

**What you will not build, and the one thing that is genuinely different.** Video,
multi-image interleaving, window attention, instruction tuning, and any benchmark beyond
captioning BLEU are left out. The one real divergence is the vision encoder: every
production VLM named in this handout (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, LLaVA, InternVL)
starts from a vision transformer that was first pretrained contrastively on hundreds of
millions of image-text pairs (CLIP, SigLIP, DFN), and the stage-1 "alignment" only has to
connect an encoder that already sees to a language model that already reads. Ours is
trained from scratch on 118k images, so stage 1 is also teaching it to see, and that is
the main reason the captions in §7 trail the literature. A contrastive-pretraining module
is a natural companion to this one; Appendix A states what each real system does instead,
component by component.

---

## Files

```
nano_everything/vlm/skeleton.py    ← you implement this (docstrings are the spec)
nano_everything/vlm/reference.py   ← full solution
nano_everything/vlm/train.py       ← prep / train / eval / text / play CLI (provided)
modules/02_vlm/make_skeleton.py    ← regenerates the skeleton from the reference
modules/02_vlm/test_vlm.py               ← the grader (34 tests)
modules/02_vlm/README.md            ← this handout
modules/02_vlm/samples.md             ← 10 random held-out captions from the released model (images under modules/02_vlm/samples/)
$NANO_DATA/vlm/ckpt/final.pt    ← released checkpoint = run C of §7 (bash scripts/download_checkpoints.sh vlm)
```

Data, runs and checkpoints live under `$NANO_DATA` (default `./data`; see the README).
This module also reads the tokenized TinyStories stream at
`$NANO_DATA/dlm/tinystories_train_ids.npy` (`python -m nano_everything.core.prepare_tinystories`
writes it; shared with Modules 3 and 9), and the base checkpoint
`$NANO_DATA/base/ckpt/tinystories.pt`.

**Extra package.** `pillow` for image decoding: `uv pip install pillow`.

---

## How to work

```bash
VLM_IMPL=skeleton  python -m pytest modules/02_vlm/test_vlm.py -q -k "smart_resize"   # one section
VLM_IMPL=reference python -m pytest modules/02_vlm/test_vlm.py -q                    # grader sanity check
```

`VLM_IMPL` selects the module under test; every Problem box below gives the `-k` filter
for its tests. Tests use a 2-layer, d=32 LM and a 2-layer, d=16 ViT with 4-pixel patches;
everything runs on CPU in seconds except one GPU-marked overfit test.

**How the VLM talks to the base model.** As in Module 1 (`modules/01_engine/README.md`),
nothing in `modules.py` changes. The VLM holds the `TransformerLM`, grows its vocabulary
by three special tokens, and runs the forward itself from the LM's sub-modules so it can
swap the rotary embedding and add image features. This mirrors how Qwen2-VL subclasses
the text model rather than editing it.

---

## §1 Pixels to patches: naive dynamic resolution

**Background.** Older VLMs resize every image to a fixed 224×224 or 336×336, so a
receipt and a panorama get the same number of tokens and the same distortion. Qwen2-VL's
*naive dynamic resolution* keeps the aspect ratio and lets the token count vary: the
image is resized so height and width are multiples of `patch_size × merge_size` (28 px
for 14-px patches and a 2×2 merge) and the pixel count lies in a configurable range.
A 224×224 image becomes a 16×16 patch grid and, after merging, 64 LM tokens; a 448×448
image costs 256.

**Spec.** `smart_resize(h, w, factor, min_pixels, max_pixels) → (h', w')`: round to the
nearest multiple of `factor`, then scale down uniformly if above `max_pixels` or up if
below `min_pixels` and re-round. `patchify(pixels (3,H,W), p) → (patches (gh·gw, 3p²), (gh, gw))`
in raster order, patch `i` covering grid cell `(i // gw, i % gw)`. `ImageProcessor`
chains resize, normalisation with the CLIP mean and std, and patchify;
`num_image_tokens(grid)` is `(gh/m)·(gw/m)`.

> **Problem (preprocess): 2 points**
>
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -q -k "smart_resize or patchify or image_processor or batch_helpers"
> ```

**Notice.** Token cost is linear in pixels, so quadratic in the side length: doubling the
resolution costs 4× the tokens, and attention over them 16×. The `max_pixels` knob is the
single biggest lever on the cost of a multimodal rollout, and it is set per deployment,
not per model. When a VLM "gets worse on small text", it is usually this cap.

---

## §2 A vision transformer with 2-D RoPE

**Background.** The encoder is an ordinary pre-norm transformer over patches with two
differences from the LM: attention is **bidirectional** (every patch sees every patch),
and position is encoded by **2-D rotary embeddings**. Half of the rotary pairs rotate by
the patch's row index and half by its column index, each with the usual geometric
frequencies. There is no learned absolute position table, which is what allows one set
of weights to handle any grid size.

*Where this differs from the real thing.* The architecture is Qwen2-VL's (bidirectional
blocks, 2-D RoPE, no absolute table; Qwen2-VL rotates with the "rotate-half" layout where
we use interleaved pairs, which is the same operation up to a fixed permutation of the
channels). The initialisation is not: Qwen2-VL starts from a DFN ViT of about 600M
parameters that was pretrained contrastively; Qwen2.5-VL pretrains its own ViT with a CLIP
objective before alignment; Qwen3-VL starts from SigLIP-2; LLaVA-1.5 keeps a frozen CLIP
ViT-L. Ours has 10.8M random parameters and learns to see from captions alone. Keep that
in mind when you read §7: alignment is the easy part of the real recipe, and here it is
the whole recipe.

*Why rotation gives relative position, in one line.* Rotating a pair by angle θ·p is
multiplying by the 2×2 rotation matrix R(θp), and rotations compose by adding angles:
`⟨R(θp_q) q, R(θp_k) k⟩ = ⟨q, R(θ(p_k − p_q)) k⟩`, so the attention score depends on
`p_k − p_q` only. With row angles on half the pairs and column angles on the other half,
the only thing that survives is `(Δrow, Δcol)`.

**Spec.** `VisionRotaryEmbedding2D(d_head)`: `position_ids(grid) → (N, 2)` of
`(row, col)`; `forward(grid) → (cos, sin)` each `(N, d_head/2)` with the first
`d_head/4` columns from rows and the rest from columns. `rotate_interleaved(x, cos, sin)`
applies the rotation on interleaved pairs, the same convention as `modules.py` so that
tables are interchangeable (a test checks this against `RotaryPositionalEmbedding`).
`VisionBlock`: `ln1 → q/k/v → split heads → rotate q, k → scaled_dot_product_attention(mask=None) → output_proj`,
residual, `ln2 → SwiGLU`, residual. `VisionTransformer`: linear patch embedding, blocks,
final RMSNorm; returns the final features and the list of every block's output.

> **Problem (vit_2d_rope): 3 points**
>
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -q -k "rope2d or rotate_interleaved or vision_block or vit_shapes"
> ```
> `test_rope2d_rows_then_cols` pins which half of the pairs carries the row.
> `test_rope2d_is_relative` checks that the attention score between two patches depends
> only on their (Δrow, Δcol) offset. `test_vision_block_is_translation_invariant` shifts
> every patch by the same offset and requires an unchanged output (rotating `v` breaks
> it); `test_vision_block_matches_transformer_block_with_identity_rotation` copies your
> block's weights into the base `TransformerBlock(rope=None)` and requires exact agreement
> at the last position and disagreement at the first (bidirectional, both norms in place).
> `test_vit_shapes_and_bidirectional_permutation_equivariance` checks that permuting
> patches together with their positions permutes the output, and that permuting patches
> without their positions does not.

**Notice.** Relative position is a property you can test, and the test is the
definition. The same property is why 2-D RoPE extrapolates to resolutions never seen in
training better than learned position tables: Qwen2-VL dropped the absolute-position
tables, and with them the position-interpolation tricks that fixed-resolution ViTs
(CLIP, SigLIP) needed when the grid changed. Qwen2.5-VL kept the scheme and added
windowed attention on top of it. Qwen3-VL, which initialises from SigLIP-2, brings an
interpolated absolute table back *alongside* 2-D RoPE, so the question is not settled;
the relativity test above is the property any such choice has to preserve.

---

## §3 The patch merger

**Background.** 256 patch features for a 224×224 image is too many LM tokens for what
they carry. Qwen2-VL concatenates each 2×2 block of spatially adjacent patch features
and passes the result through a two-layer MLP into the LM width. The compression is 4×
in tokens, and it is learned, not pooled.

**Spec.** `merge_groups(x (B, gh·gw, d), grid, m) → (B, (gh/m)(gw/m), m²·d)`: each output
row is the concatenation of one `m×m` cell's patches, row-major within the cell, cells
in raster order over the merged grid. `PatchMerger`: RMSNorm per patch, merge,
`Linear → SiLU → Linear` into `d_model`.

> **Problem (merger): 1 point**
>
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -q -k "merge_groups or patch_merger"
> ```
> `test_patch_merger_exact_with_identity_weights` sets `fc1 = I`, `fc2 = [I | 0]` and
> requires `silu(merge(rmsnorm(x)))` exactly: the norm is per patch and before the merge.

**Notice.** The merged grid, not the patch grid, is what the LM sees. Everything
downstream (M-RoPE coordinates, token counts, the scatter) is in merged-grid units.
Getting the two grids mixed up is the most common bug in VLM code.

---

## §4 Splicing images into text

**Background.** The LM sees an image as a run of placeholder tokens:

```
<|vision_start|> <|image_pad|> × 64 <|vision_end|> A man riding a wave on a surfboard. <|endoftext|>
```

The three special tokens are appended to the tokenizer's vocabulary, so the embedding
table and output head grow by three rows. At the embedding layer, the `<|image_pad|>`
rows are overwritten with the merger's output. The loss covers only the caption and the
final eos; the image prefix is never predicted.

**Spec.** `extend_vocab(lm, new_size)`: replace `token_embeddings` and `lm_head` with
larger copies, old rows preserved, new rows initialised near the mean of the old ones.
Text-only logits over the old vocabulary must be unchanged. `build_caption_example`
returns `(input_ids, labels)` with `IGNORE_INDEX` over the prefix.
`scatter_image_embeds(text_embeds, input_ids, image_embeds, pad_id)` overwrites the
pad positions in order and is a pure function. `VLM.loss` is next-token cross-entropy
with the ignore index.

> **Problem (interleave): 2 points**
>
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -q -k "extend_vocab or caption_example or scatter_image or loss_ignores"
> ```

**Notice.** `test_extend_vocab_preserves_text_logits` is the forgetting guard. Every
recipe that bolts a modality onto a text checkpoint starts from the invariant that the
checkpoint's behaviour is untouched before any multimodal training step. If your VLM
cannot pass this test, you cannot attribute later regressions to training. §7 shows
that passing it guarantees nothing about what training does afterwards.

---

## §5 M-RoPE: 2-D position for image tokens inside the 1-D LM

**Background.** The LM's RoPE indexes tokens by a single integer. An image token has a
row and a column. Qwen2-VL's **multimodal RoPE** keeps three position streams
(temporal, height, width) and splits the rotary pairs among them by section: with 64
pairs, 16 pairs rotate by the temporal id, 24 by the height id, 24 by the width id.
Text tokens carry the same id on all three streams, so for them M-RoPE *is* ordinary
RoPE. Image tokens share one temporal id and take their merged-grid coordinates as
height and width. Text after the image resumes from the maximum id used so far plus one,
so a 64-token image advances the position counter by only 8.

**Spec.** `get_mrope_position_ids(input_ids, image_grids, cfg) → (3, T)` as above;
text-only input gives `arange(T)` on all three streams. `MRotaryEmbedding(lm_rope, section)`
reuses the LM's `cos_cached`/`sin_cached` tables: look each stream's ids up and take its
section of columns; the result is `(B, T, d_head/2)` with no head axis, so `unsqueeze(1)`
it before rotating `q, k: (B, H, T, d_head)`. `VLM.forward` runs the LM's blocks with
these tables, rotating q and k with `rotate_interleaved`, with a causal mask.

> **Problem (mrope): 3 points**
>
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -q -k "mrope or text_only_matches_plain_lm or vlm_forward_shapes or generate_returns"
> ```
> Depends on §4: the test fixture builds a `VLM`, which calls your `extend_vocab`, so
> finish §4 first (otherwise these tests fail with `NotImplementedError` in §4 code).
> `test_vlm_text_only_matches_plain_lm_exactly` is the key test: with no image, the
> VLM's forward and `TransformerLM.forward` agree to float precision.
> `test_vlm_forward_shapes_and_image_dependence` and `test_generate_returns_token_lists_and_strips_eos`
> grade the full image-conditioned forward and greedy decoding.

**Notice.** Position ids are a *semantic* choice. Giving image tokens 2-D coordinates
tells attention that patch (3, 4) is near patch (3, 5) and far from (10, 4), which a
flat `arange` would not. The "resume from max + 1" rule means a long document with many
images uses far fewer positions than tokens, which is why Qwen2-VL extrapolates to long
video better than models that number image tokens sequentially. When you read a
multimodal model card, the position-id scheme is the thing to look for.

---

## §6 (optional) DeepStack: let early LM layers see the image too

**Background.** In the plain recipe, image information enters at the embedding layer
only, through the final ViT features. Qwen3-VL's DeepStack additionally takes features
from intermediate ViT layers, passes each through its own merger, and *adds* them to the
hidden states at the image positions after the first few LM layers. Low-level visual
detail reaches the LM without having to survive the whole ViT.

**Spec.** `VLMConfig.deepstack_vit_layers` and `deepstack_lm_layers` are parallel
tuples. `VLM.encode_images` returns the merged final features and a list of merged
intermediate features; `VLM.forward` adds `deep[k]` to the hidden state at the image
positions *after the FFN residual* of LM layer `deepstack_lm_layers[k]`, i.e. on that
block's output, which is the input to the next block's `ln1` (or to `ln_final`).

> **Problem (deepstack): 1 point**
>
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -q -k "deepstack"
> ```
> `test_deepstack_injection_point_is_after_the_block_residual` taps the hidden state
> entering the next block with a forward hook and requires exactly `plain + deep[k]` at
> the image positions, for injection after layer 0 and after the last layer.

**Notice.** The reference runs train both variants under the same budget (§7): DeepStack
reaches a lower training loss (1.54 vs 1.81) and a *lower* BLEU-4 (0.140 vs 0.161) with
more diverse captions. At this scale the extra path is extra capacity for a 118k-image
dataset to be memorised through, not extra signal. The value of the exercise is that
"where the image enters" is now a dial you can turn and measure, and that a dial which
helps at Qwen3-VL's scale can hurt at yours.

---

## §7 Training

**Data.** COCO 2017 captions: 118,287 training images with 591,753 captions, 5,000
validation images with 25,014 captions. Download `train2017.zip`, `val2017.zip` and
`annotations_trainval2017.zip` from cocodataset.org into `$NANO_DATA/vlm/raw/` (about 19 GB
unpacked). `prep` decodes each image once, resizes the short side and center-crops to a
square, and stores a uint8 memmap plus tokenized captions; two minutes per resolution.

```bash
python -m nano_everything.vlm.train prep                              # → $NANO_DATA/vlm/coco224 (default)
python -m nano_everything.vlm.train prep --size 256 --out $NANO_DATA/vlm/coco256   # for random-crop augmentation
```

**Model.** LM: the base TinyStories checkpoint `$NANO_DATA/base/ckpt/tinystories.pt` (d=512,
4 layers, 16 heads, 10k BPE vocab, 22.7M parameters), vocabulary extended by 3. ViT:
from scratch (see §2 for why that is the one place this module departs from the real
recipe), 14-px patches, d=384, 6 layers, 6 heads, 10.8M parameters. Merger: 3.1M.
A 224×224 image costs 64 LM tokens; a caption averages 13.

**Recipe, run A (the base recipe).** Stage 1 (2,000 steps): LM frozen, ViT and merger
train at lr 6e-4. The image features learn to speak the LM's language while the LM
cannot drift. Stage 2 (18,000 steps): everything trains, LM at lr 1e-4, ViT at the
cosine-decayed 6e-4. Batch 256, bf16 autocast, AdamW, gradient clipping at 1.0.
Roughly 1.7 GPU-hours on one H200 (65 minutes if the node is otherwise idle).

```bash
python -m nano_everything.vlm.train train --out main                                        # ~1.7 GPU-h
python -m nano_everything.vlm.train train --out deepstack --deepstack-vit 1 3 --deepstack-lm 0 1   # §6 variant, ~1.2 GPU-h
python -m nano_everything.vlm.train eval --ckpt $NANO_DATA/vlm/runs/main/final.pt                 # BLEU on 5,000 val images
```

The loss should fall from 6.7 to about 3.6 by the end of stage 1, drop to 2.8 within
500 steps of unfreezing, and reach 1.8 by step 20,000. A smoke configuration
(`--split val --stage1-steps 100 --stage2-steps 300 --batch 128`) runs in under a minute
and should take the loss from about 6.7 to below 3.0.

**Run B (text replay).** Continue run A for 3,000 steps with `--text-mix 0.3`: three
batches in ten are text-only TinyStories windows (`--text-data`, default
`$NANO_DATA/dlm/tinystories_train_ids.npy`), trained with the ordinary LM loss through the same
forward. About 10 GPU-minutes.

```bash
python -m nano_everything.vlm.train train --out main_textmix --init-ckpt $NANO_DATA/vlm/runs/main/final.pt \
    --stage1-steps 0 --stage2-steps 3000 --warmup 100 --lr 2e-4 --lr-lm 5e-5 --text-mix 0.3
python -m nano_everything.vlm.train text --ckpt $NANO_DATA/vlm/runs/main/final.pt $NANO_DATA/vlm/runs/main_textmix/final.pt
```

**Run C (augmentation + more steps; the released model).** Continue run B on the
256-px data with a random 224-px crop and horizontal flip per image (`--crop 224 --flip`),
text replay kept at 0.3; evaluation center-crops. The released weights are the
step-15,000 checkpoint of a 30,000-step cosine schedule followed by a 3,000-step anneal
to zero (the Notice on data loading below explains why, and shows that finishing the
schedule changes nothing). About 1.1 GPU-hours.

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

> **Problem (train_and_caption): 3 points**
>
> Train run A (or your own recipe) and evaluate on the 5,000 validation images.
> Deliverables: the `eval.json`, `modules/02_vlm/samples.md`, and a paragraph on what the model
> gets right and wrong. Pass the GPU test first:
> ```bash
> VLM_IMPL=skeleton python -m pytest modules/02_vlm/test_vlm.py -q -k "overfit or corpus_bleu"
> ```

**Results** (one H200 each; 5,000 held-out val2017 images, word-level corpus BLEU against
the 5 references, greedy decoding unless stated). *Gist-correct* is a manual judgment on
the same 30 random validation images for every checkpoint: the caption names the main
subject or activity (a wrong species or object is a miss, a wrong colour or count is not).
*Text ppl* is the perplexity of the VLM's language model on 256 windows × 256 tokens of
TinyStories validation text; the base LM scores 3.57.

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

Wall clock: A main 102 min (shared node), A DeepStack 72 min, B 10 min, C 55 min to the 15k checkpoint plus 10 min of anneal, C′ a further 52 + 10 min.

What the model gets right: the scene type and the dominant object in about half of the
images for run A and 60% (18 of 30) for run C (baseball, skiing, zebras, giraffes,
buses, pizza, tennis, skateboard tricks), in fluent, caption-shaped English with correct
articles and prepositions. What it gets wrong: visually similar large objects (bus vs
airplane, sheep vs cows), scenes COCO under-represents (parking meters, airports, trays
of fish), hallucinated secondary objects that co-occur in COCO ("and a laptop", "holding
a remote"), and counts. For scale, Show-and-Tell (2015) reported BLEU-4 about 0.28 on
COCO with an ImageNet-pretrained CNN; modern VLMs with pretrained encoders exceed 0.40.
This is what a 10.8M-parameter encoder trained from scratch on 118k images can see.

**Notice: alignment is cheap, grounding is not.** Stage 1 (LM frozen) plateaus at loss
3.6: fluent caption-shaped text within a few hundred steps, because the LM already knows
English and the merger only has to find the right directions in embedding space.
Unfreezing the LM at step 2,000 drops the loss to 2.8 within 500 steps; everything after
that buys the slow part, which is the ViT learning to see.

**Notice: greedy decoding collapses toward templates.** The distinct-caption ratio is
the number to watch: 0.77 greedy versus 0.97 sampled for the same weights. Nucleus
sampling raises diversity and costs 4 BLEU-4 points; which you want depends on whether
you are scoring a benchmark or generating training data.

**Notice: DeepStack fits the training set better and captions worse.** Lower train loss
(1.54 vs 1.81) with lower BLEU (0.140 vs 0.161) is a textbook capacity-vs-data signature
on 118k images. The Qwen3-VL result is for an encoder with hundreds of millions of
parameters and billions of images; architectural dials do not transfer across scales
without re-tuning, and you should expect to re-measure every one of them.

**Notice: stage 2 forgot how to tell stories, and replay fixed it.** Run the `text`
subcommand. The base checkpoint continues "Once upon a time, there was a little girl
named" with "Mia. Mia loved to play with her toys. One day, she found a new object in her
room…". The run-A language model, after 18,000 caption-only steps at lr 1e-4, answers
"Fir<|endoftext|>" and its TinyStories perplexity has gone from 3.57 to 67.2. Catastrophic
forgetting of the text distribution is the default outcome of full-parameter multimodal
fine-tuning. Run B mixes 30% text-only batches back in for 3,000 steps (one twentieth of
the compute of run A): perplexity returns to 4.82, the same prompt continues "Mia. Mia
loved to play with her toys. One day, she found a new toy…", and BLEU-4 moves from 0.161
to 0.156, within noise. The §4 test guaranteed no forgetting *before* training; only the
data mixture guarantees it after. This is why open multimodal recipes that unfreeze the
LM report mixing text-only data into those stages.

**Notice: the loader is the bottleneck, and a schedule you cannot finish needs a plan.**
Run C was meant to be 30,000 steps. At step 18,000 the host filled up with other jobs
(load average above 200 from processes using 96 threads each) and throughput fell from
4.5 to 0.3 steps per second with the GPU idle: this trainer batches on the CPU (memmap
reads, crops, flips, collation in Python threads), so a contended CPU starves the GPU.
Two cheap defences are built in. Cap threads (`OMP_NUM_THREADS=8`; 96 PyTorch threads
fight each other under load) and save `ckpt.pt` every few thousand steps so that a
short anneal from the last checkpoint (`--init-ckpt ckpt.pt`, small peak LR, cosine to
zero) is always available, or the schedule can be finished later with `--start-step`.
Once the machine was quiet the schedule was resumed from the same 15k checkpoint and
finished properly (row C′): BLEU-4 0.206 against 0.208, the same 18 of 30 on the gist set,
slightly more diverse captions. Fifteen thousand extra steps bought nothing measurable,
which is the real lesson: the from-scratch encoder, not the step count, is the ceiling.

**Notice: what moved the needle on caption quality.** Not the architecture: data
augmentation and more steps. Run A's 10.8M-parameter ViT sees each of the 118k training
images about 40 times and memorises them; its training loss keeps falling while BLEU
stalls. Run C re-reads the images at 256 px and shows the ViT a different 224-px window
and a random flip every time (`--crop 224 --flip`), then trains 18k more steps with text
replay. On the same 1,000 validation images BLEU-4 went from 0.159 to 0.194 after only
5,000 of those steps, and the full run ends at 0.208 against 0.156 for run B, with the
gist-correct count up from 15 to 18 of 30 and TinyStories perplexity down to 4.16
because replay continued. Two caveats you should carry into your own experiments. First,
the distinct-caption ratio fell from 0.79 to 0.69: a better-fit greedy decoder leans
harder on COCO's templates ("A man holding a ... on a ..."), so BLEU and diversity moved
in opposite directions again. Second, the anneal mattered less than the steps: the
step-15k checkpoint before it already had BLEU-4 0.203, and the 3,000-step decay to zero
added half a point and some diversity. When a from-scratch encoder is the bottleneck,
the cheap levers are the ones that change what it sees, not where its output enters the
LM. One more honesty note: no production VLM recipe flips images. A horizontal flip
destroys text and left/right grounding, which captioning does not test and OCR or
referring-expression data would; crop-and-flip is the right tool for this dataset and the
wrong one for the real training mixture.

---

## Try it

The released checkpoint is run C, at `$NANO_DATA/vlm/ckpt/final.pt`; `play` defaults to
it (`bash scripts/download_checkpoints.sh vlm` fetches it). Any image file works; by
default it is resized to 256 px on the short side and center-cropped to 224, the scale
the model was trained at. `play` runs on CPU in about four seconds if no GPU is visible.
`--temperature 0` (the default) is greedy and deterministic; with a positive temperature
the output is nucleus-sampled and `--seed` makes it reproducible. `--demo N` needs the
COCO `val2017/` folder under `$NANO_DATA/vlm/raw/`; it prints a reference caption next
to each generation when the `prep` output is present and falls back to images alone
otherwise.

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

Real output of `play --demo 5` with the released checkpoint (the five images are drawn
with the default seed, not selected):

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
reference also has a bus), two have the scene but the wrong object (there is a boat but
no cattle; the donuts became a cake on a table), and the keyboard-and-microphone image is
a miss, although "holding a device" is the right kind of guess. The same draw continues
in `modules/02_vlm/samples.md`, ten random validation images with the generated caption next
to all five references and the misses left in (a box of donuts read as bread and a
knife; a wall-mounted phone read as a clock). On the separate 30-image gist set the
released model scores 18 of 30; expect roughly that, with COCO's animals, sports, food
and vehicles as the reliable categories and cluttered indoor scenes as the unreliable
ones.

The gallery below is the opposite kind of sample, chosen by metric: 200 random held-out
images were captioned greedily, each caption scored against its five references with
the module's own BLEU, and the six best well-formed sentences kept (64 of the 200 reach
BLEU-1 0.7; `modules/02_vlm/make_showcase.py`, full table and the worst cases in
`samples/showcase.md`). It shows what the model gets right when it is right; even
here one detail is invented, the weather vane on the clock tower is not in the crop.

![six captions selected by BLEU against the references](samples/showcase_gallery.gif)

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

Three things to notice in that transcript. The model finds the pink blanket and a pet
every time but calls the cats a dog; cat-versus-dog on a couch is exactly the kind of
fine-grained distinction a 10.8M-parameter encoder trained on 118k images does not
resolve. The prompt fixes it: given "Two cats" the rest of the caption is right. And
`--dynamic` works mechanically (the 2-D RoPE and M-RoPE accept any grid) and here the
uncropped 12×18 view even recovers the cat, but a ViT trained at a single 16×16 grid is
not reliably better at another one; Qwen2-VL trains at many resolutions precisely so that
the grid is not a variable at test time. Add a resolution-sampling step to the trainer if
you want to see that done properly.

---

## Appendix A: how this maps to the real system

One row per component. SAME means the mechanism is the production one at smaller
width/depth/data; SIMPLIFIED says what the real one is; OMITTED says why it is not here.

| Component | This module | Real system | Verdict |
|---|---|---|---|
| Data | COCO 2017 captions, 118k images, 5 captions each | Qwen2-VL: web image-text pairs, OCR, grounding, interleaved documents, video (billions of examples) | SIMPLIFIED (one task, one dataset) |
| Dynamic resolution (§1) | `smart_resize` to multiples of 28 within a pixel budget, aspect preserved | Qwen2-VL `smart_resize` in `image_processing_qwen2_vl.py`; LLaVA-1.5 uses a fixed 336 px | SAME |
| Patchify (§1) | 14-px patches in raster order, `merge_groups` gathers each 2×2 | Qwen2-VL stores patches so each 2×2 merge group is contiguous; same tokens, different order | SAME (ordering convention) |
| Vision encoder (§2) | ViT d=384, 6 layers, trained from scratch on captions | Qwen2-VL: DFN ViT (about 600M) pretrained contrastively; Qwen2.5-VL: own ViT with CLIP pretraining then alignment; Qwen3-VL: SigLIP-2; LLaVA-1.5: frozen CLIP ViT-L/14-336 | **DIVERGENT**: every real system starts from a contrastively pretrained encoder; this is why our captions trail |
| Vision position (§2) | 2-D RoPE on interleaved pairs, no absolute table | Qwen2-VL/2.5-VL: 2-D RoPE with the rotate-half layout, no absolute table; Qwen3-VL adds an interpolated absolute table alongside | SAME for 2-VL/2.5-VL up to a channel permutation; SIMPLIFIED vs 3-VL |
| Window attention | none; full attention in every ViT layer | Qwen2.5-VL: 112-px windows (8×8 patches, 4×4 merged tokens) in all but 4 layers | OMITTED (16×16 grids make it moot; Appendix B) |
| Patch merger (§3) | RMSNorm → 2×2 concat → Linear → SiLU → Linear | Qwen2-VL `PatchMerger`: LayerNorm → concat → Linear → GELU → Linear; Qwen2.5-VL switches to RMSNorm; LLaVA: 2-layer MLP, no merge | SIMPLIFIED (norm and activation borrowed from `modules.py`) |
| Interleaving (§4) | `<\|vision_start\|>`, `<\|image_pad\|>`×n, `<\|vision_end\|>`; `masked_scatter`; loss on text only | identical in `Qwen2VLModel.forward`; LLaVA uses one `<image>` token expanded the same way | SAME |
| M-RoPE (§5) | three id streams, chunked sections of one frequency ladder, text resumes at max+1 | Qwen2-VL `get_rope_index` + `apply_multimodal_rotary_pos_emb`, `mrope_section=[16,24,24]`; Qwen3-VL interleaves the sections; LLaVA and Gemma 3 use 1-D ids | SAME (Qwen2-VL); SIMPLIFIED vs Qwen3-VL |
| DeepStack (§6) | intermediate ViT features through their own mergers, added after early LM layers | Qwen3-VL DeepStack (`deepstack_visual_indexes`), from Meng et al. 2024 | SAME |
| Objective | next-token cross-entropy on caption + eos | same; real recipes add OCR/grounding/VQA formats under the same loss | SAME |
| Recipe (§7) | stage 1 ViT+merger with LM frozen, stage 2 everything, text replay in stage 2 | Qwen2-VL: stage 1 vision side with LM frozen, stage 2 all, stage 3 instruction tuning; text data mixed into the LM-training stages | SIMPLIFIED (no instruction stage, one dataset) |
| Augmentation (§7) | random 224-px crop from 256, horizontal flip | none; flips break OCR and left/right grounding | DIVERGENT (minor, captioning only) |
| Inference | greedy or nucleus decoding behind an image prefix, full forward per step | same decoding; served with a KV cache (Module 1) | SAME (no cache) |
| Evaluation | corpus BLEU-1..4 against 5 references, text-only perplexity, manual gist rate | MMMU, DocVQA, MathVista, video benchmarks | SIMPLIFIED |

The same mapping by system, for reading the papers side by side:

| Our piece | Qwen2-VL | Qwen2.5-VL | Qwen3-VL | LLaVA-1.5 |
|---|---|---|---|---|
| `smart_resize` | same | same | same | fixed 336 px |
| ViT | from scratch (ours) vs DFN-600M pretrained | own ViT, CLIP-pretrained, 112-px window attention | SigLIP-2 init | frozen CLIP ViT-L |
| vision PE | 2-D RoPE (ours: interleaved pairs) | 2-D RoPE | 2-D RoPE + interpolated absolute | learned absolute |
| `PatchMerger` | LayerNorm + GELU MLP | RMSNorm + GELU MLP | same as 2.5 | 2-layer MLP, no merge |
| M-RoPE | sections [16,24,24], chunked | same | interleaved sections | 1-D |
| DeepStack | none | none | yes | none |
| stage 1 | vision side only, LM frozen | same | same | projector only |
| data augmentation | none | none | none | none |

Reading order: the Qwen2-VL paper (Wang et al. 2024) for §1, §2, §5; the Qwen2.5-VL
report for window attention and absolute-time M-RoPE; the Qwen3-VL report for DeepStack
and interleaved M-RoPE; the LLaVA paper for the two-stage recipe in its simplest form.

## Appendix B: extensions worth doing

- **Window attention in the ViT** (Qwen2.5-VL): full attention in 4 layers, 112-px
  windows (8×8 patches, 4×4 merged tokens) elsewhere. Cuts encoder cost from quadratic to
  linear in patches.
- **Swap the encoder for a pretrained SigLIP or DINOv2 ViT-S/14** via its HF weights,
  freeze it, keep your merger and M-RoPE, and rerun stage 1 with the same budget. This
  turns the DIVERGENT row of Appendix A into SAME and reproduces the central finding of
  the VLM literature: alignment, not vision learning, is the cheap part. About one
  GPU-hour; it is the first thing to do if you want captions that compete with the
  numbers in the papers.
- **Serve it with the engine.** Module 1's model runner needs one change: prefill with
  precomputed image embeddings and M-RoPE position ids. Prefix caching then shares
  identical images across requests for free.
- **Multi-resolution training.** Sample `max_pixels` per batch so `--dynamic` stops
  degrading; §1 and §5 already support variable grids, only the collation is missing.
- **Multi-image and video.** `get_mrope_position_ids` already takes a list of grids;
  video adds a temporal id per frame. Build the dataset collation and test it.
- **Visual question answering.** Replace the captioning prompt with a question; the
  `prompt_ids` argument of `build_caption_example` is the hook.

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 preprocess | 2 |
| §2 vit_2d_rope | 3 |
| §3 merger | 1 |
| §4 interleave | 2 |
| §5 mrope | 3 |
| §6 deepstack (optional) | 1 |
| §7 train_and_caption | 3 |
| **Total** | **15** |
