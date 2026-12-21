# Module 14: Autoregressive Image Generation — a VQ Tokenizer and a Janus-Style Unified Model

*Part of [nano-everything](../../README.md), module 14. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You build the other way to generate images: not denoising (Module 4) but *next-token
prediction*. First an image tokenizer, a conv encoder–decoder with a vector-quantised
bottleneck that turns a 64x64 photo into 256 discrete codes and back. Then a language model
that writes those codes left to right, top to bottom, conditioned on a caption, with
classifier-free guidance on its logits. Finally the Janus move: the *same* language model
also reads images, but through a different encoder (Module 2's ViT), and you measure what
sharing one model between the two directions costs. Everything trains on 64x64 COCO on
one GPU in about 3 GPU-hours. Budget a weekend: an afternoon for §1–§3, an evening for
§4–§6, the training runs overnight.

---

## 0. Why a researcher should build this

Two families of image generator are in production. Diffusion / flow models (SD3, FLUX,
Module 4) predict a continuous velocity. Autoregressive models (DALL·E 1, Parti, LlamaGen,
Emu3, Chameleon, Janus-Pro, the image mode of GPT-4o as far as is public) treat an image
as a sequence of discrete tokens and reuse the language-model stack unchanged: same
blocks, same loss, same KV-cached sampler, same scaling laws. The whole difference between
"an LLM" and "a text-to-image model" is the tokenizer in front and the vocabulary on the
output head. That is why unified models exist: once images are tokens, one Transformer can
read and write both modalities, and the design question becomes *which* image
representation goes in and comes out. Janus's answer, that understanding and generation
want different encoders, is the thing this module is built to let you feel.

For someone doing RL on LLM agents, the transfer is direct:

| Idea here | Where it shows up in your work |
|---|---|
| VQ codebook with EMA updates, dead-code reset, usage perplexity | any discrete bottleneck: skill libraries, tool-token vocabularies, latent-action codebooks; collapse shows up as perplexity before it shows up as reward |
| Image codes as plain LM tokens, loss on the image block only | multimodal rollouts; prompt-masked SFT over mixed-modality sequences |
| CFG on logits, `l_u + s (l_c − l_u)` | guidance is log-ratio reweighting, the same object as a KL-regularised policy improvement step against a reference policy |
| Two input adaptors, two output heads, one LM | the Janus/Janus-Pro template for adding a modality to an existing LLM without touching its text behaviour |
| Judging samples with another model, with real-photo and shuffled-prompt baselines | LLM-as-judge: the ceiling and the chance rows are what make a judge score mean anything |

**What you will not build.** A perceptual (LPIPS) loss, a large codebook (16384), a
1024-pixel tokenizer, next-scale prediction (VAR), or a 1B-parameter LM. Appendix A says
what the real systems do at each point.

---

## 1. Files and how to work

```
nano_everything/arimg/skeleton.py     ← you implement this (docstrings are the spec)
nano_everything/arimg/reference.py    ← full solution; peek only after a section passes
modules/14_arimg/test_arimg.py                ← the grader, one test group per section
nano_everything/arimg/train.py        ← train-tokenizer / train / eval / play CLI (provided; imports the reference)
modules/14_arimg/make_skeleton.py     ← regenerates the skeleton from the reference
modules/14_arimg/make_showcase.py     ← the scored sample gallery
modules/14_arimg/samples.md              ← results of the reference runs
modules/14_arimg/samples/                ← PNGs, GIFs, metrics JSON, showcase.md
```

All data, runs, and checkpoints live under `$NANO_DATA` (default `./data`; see the README).
The 64x64 COCO tensors and tokenized captions are Module 4's (`data/imggen/coco64`, made
by `python -m nano_everything.imggen.prepare`); this module writes to `data/arimg/`.

Run the grader one section at a time against your skeleton:

```bash
ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py -k "vq or codebook_usage"
ARIMG_IMPL=reference python -m pytest modules/14_arimg/test_arimg.py          # sanity: all green
```

CPU tests use a 16x16 image (a 4x4 code grid), a 32-entry codebook and a 2-layer
`d_model = 32` LM, and finish in seconds. One test is GPU-marked (a 600-step tokenizer
fit on two-colour images) and is skipped without CUDA.

**Conventions.** Images are float tensors in `[-1, 1]` with shape `(B, 3, H, W)`. Codes are
`long` tensors `(B, g, g)` from a tokenizer with down-sampling factor `f = 4`
(`64 / 4 = 16`, so `g² = 256` tokens), flattened to `(B, 256)` in raster order (row-major)
when they enter the LM. Captions are TinyStories-BPE ids (the base model's 10k vocabulary)
padded to 32 with a key mask. The LM is the base TinyStories Transformer (4 layers,
`d_model` 512, 16 heads), with six special tokens appended to its vocabulary.

**Workflow.** Read the section, read the docstrings of the named functions in
`arimg/skeleton.py`, implement, run the `-k` filter, repeat. Each section ends with a
*Notice*, the part a researcher should keep.

---

## §1 Vector quantisation with an l2-normalised codebook

**Background.** A VQ-VAE (van den Oord et al. 2017) puts a codebook `E ∈ R^{K×D}` in the
bottleneck of an autoencoder: the encoder output `z` is replaced by its nearest codebook
entry `q = E[argmin_k ||z − E_k||]`, the decoder sees `q`, and the encoder is trained
through the *straight-through estimator* `q_st = z + sg(q − z)` (the forward pass uses `q`,
the backward pass copies the gradient onto `z`). A *commitment loss* `||z − sg(q)||²` keeps
`z` from drifting away from the entries. The codebook itself can be trained by gradient
(the original VQ-VAE, VQGAN, LlamaGen) or by exponential moving averages of the vectors
assigned to each entry (VQ-VAE-2, EnCodec, Module 11); this module uses EMA.

Two details separate a modern image codebook from the 2017 one, and both target the same
failure: *codebook collapse*, where a handful of entries take every vector and the rest
are never used. ViT-VQGAN (Yu et al. 2022) and LlamaGen (Sun et al. 2024) project the
encoder output down to a **low dimension** (8 instead of 256) and **l2-normalise** both `z`
and the codebook, so the nearest-neighbour search is a cosine similarity on a sphere.
LlamaGen reports codebook usage going from about 60% to 97% from these two changes alone,
and reconstruction improving with it. The third tool, from the audio codecs, is
**dead-code reset**: an entry whose running usage drops below a threshold is replaced by a
random vector from the current batch.

**Spec.** `VectorQuantizer(size, dim, decay, eps, threshold)` with buffers `codebook` (unit
rows), `cluster_size`, `embed_sum`, `initialized`. `quantize(z)` normalises `z` and returns
`argmax` cosine similarity (equal to the nearest unit vector). `dequantize(codes)` is a
lookup. `forward(z)` returns `(q_st, codes, commit)` where everything is computed on the
normalised `z_n`: `q_st = z_n + sg(q − z_n)`, `commit = mean ||z_n − sg(q)||²`; in training
mode the first call initialises the codebook by k-means on the batch and every call runs
`ema_update`. `ema_update(z_n, codes)`: `cluster_size ← γ·cluster_size + (1−γ)·counts`,
`embed_sum ← γ·embed_sum + (1−γ)·Σ z_n`, `codebook = normalize(embed_sum / cluster_size)`
(Laplace-smoothed by `eps`), then entries with `cluster_size < threshold` are replaced by
random batch vectors (sums reset to that vector, size to 1). `codebook_usage(codes, K)`
returns the fraction of entries used and the perplexity `exp(H(p))` of the empirical code
distribution.

> **Problem (vq): 3 points**
>
> ```bash
> ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py -k "vq or codebook_usage"
> ```
> `test_vq_ema_update_and_dead_code_reset` pins the EMA arithmetic on a 4-entry codebook by
> hand (`decay = 0.5`, two vectors on code 0, one on code 1, two entries dying on the second
> update). `test_vq_forward_straight_through_and_commitment` checks that the gradient
> reaching `z` through `q_st` equals the gradient through `normalize(z)`, i.e. the decoder's
> gradient passes straight through the lookup.

**Notice.** Perplexity is the number to watch during tokenizer training, not the loss. A
1024-entry codebook whose codes have perplexity 900 is spending almost 10 bits per token;
one with perplexity 60 is a 6-bit codebook pretending to be 10-bit, and no amount of
decoder training recovers the lost capacity. The reference tokenizers below sit at
968 of 1024 and 3785 of 4096 with 100% usage, which is what the
normalisation + low dimension + reset recipe buys; the first version of this module, with
256-dimensional unnormalised codes and no reset, collapsed to 31% usage in 2000 steps.
Also notice that EMA codebooks need no learning rate and never fight the encoder's
optimiser, which is why the audio codecs prefer them; the price is that the codebook is a
*buffer*, not a parameter, and a naive `optimizer.step()` cannot touch it.

---

## §2 The tokenizer: conv encoder, codes, conv decoder

**Background.** The tokenizer is a VQGAN (Esser et al. 2021) without the GAN: a
convolutional encoder with residual blocks and stride-2 downsamples, the quantiser, and a
mirror-image decoder with nearest-neighbour upsamples. The downsampling factor `f` sets the
token budget: VQGAN and LlamaGen use `f = 16` on 256x256 images (256 tokens), SD's VAE uses
`f = 8`. At 64x64 the same 256 tokens come from `f = 4`, so each token codes a 4x4x3 patch
(48 numbers) with `log2 K` bits. SIMPLIFIED at this point: the real tokenizers add a
self-attention block at the bottleneck and train with a perceptual loss (LPIPS, a VGG
feature distance) plus a PatchGAN discriminator; the perceptual and adversarial terms are
what make their reconstructions sharp. This module trains with `L1 + L2` only, so its
reconstructions are smooth where the photo had texture; Appendix A and B say what the
adversarial and perceptual terms would add.

**Spec.** `Encoder(channels, code_dim)`: stem conv, per level `ResBlock` + stride-2 conv,
two mid `ResBlock`s, `GroupNorm → SiLU → conv` to `code_dim`. `Decoder` mirrors it.
`VQTokenizer.forward(images) → (recon, codes, commit)` moves the latent to channel-last for
the quantiser and back. `encode(images) → codes (B, g, g)` and `decode(codes) → images`
(clamped) are the two functions the rest of the module uses; `decode(encode(x))` must equal
the clamped `forward` reconstruction. `reconstruction_loss = L1 + L2`. The tokenizer metrics
are Module 4's `psnr` and `ssim` (imported) and §1's `codebook_usage`.

> **Problem (tokenizer): 2 points**
>
> ```bash
> ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py -k "tokenizer"
> ```
> `test_tokenizer_encoder_gets_gradient_through_the_quantiser` is the one that fails when
> the straight-through path is wired wrong: the encoder's stem must receive a gradient and
> the codebook must receive none. The GPU test fits two-colour images for 600 steps and
> must beat the "predict the image's mean colour" baseline by 4 dB.

**Notice.** Reconstruction PSNR is a *ceiling* on everything downstream: the AR model can
only ever produce images the decoder can draw. Look at the codebook-size table in §7: going
from 256 to 4096 entries buys about 1.8 dB, and each doubling of `K` adds one bit to
every one of the 256 tokens the LM must predict. LlamaGen chose 16384 because its LM had
hundreds of millions of parameters to spend on the longer-tailed distribution; this module's
27M-parameter LM gets 1024, and the §8 bits-per-token table shows the LM is the bottleneck,
not the codebook. The GAN + LPIPS terms the real tokenizers add make reconstructions *look*
sharper at the same or slightly lower PSNR (a discriminator rewards plausible texture, not
the right texture); that is why FID, not PSNR, is how tokenizers are compared in papers.

---

## §3 One sequence: caption, start token, 256 image codes

**Background.** The generation sequence is `[c_1 … c_L ; <|gen_start|> ; x_1 … x_256]`:
caption tokens, a special token that says "image follows", then the codes in raster order.
The loss is next-token cross-entropy on the image codes only (the state at `<|gen_start|>`
predicts `x_1`, the state at `x_k` predicts `x_{k+1}`); the caption is context, never a
target. This is LlamaGen's text-conditional layout and Janus's generation layout. Two
mechanics need care. **Padding**: captions are right-padded to 32, and padded slots must not
be attended to; a decoder-only model does this with a key mask AND the causal mask. **
Positions**: text gets ordinary 1-D rotary positions; the 16x16 image block gets 2-D
positions so the model can learn "the token above me" as easily as "the token before me".
LlamaGen adds a 2-D RoPE to the image block; this module reuses Module 2's M-RoPE, which
splits the rotary pairs into (t, h, w) sections, gives text tokens equal (i, i, i) ids and
image codes `(L+1, L+1+row, L+1+col)`, and therefore equals the base model's 1-D RoPE on
text bit for bit.

The understanding direction has its own layout, `[<|und_start|> ; 64 image features ;
<|und_end|> ; caption ; <|endoftext|>]`, with the loss on the caption (Module 2's layout, with
different special tokens so the model can tell "an image I must describe" from "an image I
am drawing").

**Spec.** `pack_text(lists, max_len, pad_id) → (ids, key_mask)`. `drop_text(ids, mask, drop,
no_text_id, pad_id)`: rows marked for classifier-free-guidance dropout become
`[<|no_text|>, pad, pad, …]` with only slot 0 unmasked. `gen_position_ids(L, grid, B) → (B, 3,
T)` as above (the test compares it with Module 2's `get_mrope_position_ids` on an equivalent
sequence). `und_position_ids(n_image, und_grid, caption_len, B)`: start at `(0,0,0)`, image
token `k` at `(1, 1 + k // g, 1 + k % g)`, then the counter continues at `1 + g`.
`attention_mask(key_mask, n_query) → (B, 1, Tq, Tk)` bool: causal AND key-not-padding, with the
diagonal always allowed; `n_query < Tk` is the KV-cached decode step, whose queries are the
last `n_query` positions.

> **Problem (layout): 2 points**
>
> ```bash
> ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py -k "pack_and_drop or position_ids or attention_mask"
> ```

**Notice.** The diagonal rule in `attention_mask` is not cosmetic. A padding query with
every key masked produces a row of `−inf` scores, `softmax` returns NaN, and the NaN
propagates through the residual stream into *real* tokens' gradients via the FFN's weight
updates. Letting a padding token attend to itself costs nothing (its output is never read)
and removes the failure. The second thing to notice is how little the "text" and "image"
parts differ from the LM's point of view: the only modality-specific pieces are the
position ids and which embedding table a token comes from. That is the whole argument for
unified AR models.

---

## §4 The unified model: one LM, two adaptors, two heads

**Background.** Janus (Wu et al. 2024) and Janus-Pro (Chen et al. 2025) start from a
pretrained LLM and add exactly four modules. For *generation*: a VQ tokenizer (LlamaGen's,
frozen), a "generation adaptor" that maps its codebook vectors into the LM, and a
"generation head" that predicts the next code. For *understanding*: a semantic encoder
(SigLIP, frozen), an "understanding adaptor" (a two-layer MLP) into the LM, and the LM's
own text head. The LM is shared. The paper's central claim is that the two directions want
*different* encoders: a pixel-reconstruction codebook is a poor input for answering
questions about an image, and a semantic encoder is a poor target for drawing one. Earlier
unified models (Chameleon, Emu3) use one VQ tokenizer for both and pay for it in
understanding benchmarks.

This module is that design at 64 pixels. The LM is the base TinyStories model (SAME:
start from a pretrained LLM; SIMPLIFIED: 27M parameters and a storybook vocabulary instead
of DeepSeek-LLM 1.3B). The generation tokenizer is §2's. The understanding encoder is the
ViT from Module 2's released checkpoint, frozen (SAME: a frozen pretrained vision encoder;
SIMPLIFIED: trained from scratch on COCO captions in Module 2 rather than SigLIP), fed the
64x64 image upsampled to 224 (its training resolution; the input is therefore blurry).
The generation adaptor is an embedding table over code ids (SIMPLIFIED: Janus runs an MLP
on the 8-dimensional codebook vector; with 8-dim codes a table over ids is strictly more
expressive and cheaper). The understanding adaptor is Module 2's `PatchMerger` (RMSNorm,
2x2 merge, two-layer MLP), fresh. Everything except the two encoders trains in one stage
with mixed batches (SIMPLIFIED: Janus trains adaptors first, then everything, then SFT).

**Spec.** `UnifiedLM(lm, cfg)` owns `gen_embed`, `gen_head`, `vit` (frozen), `und_adaptor`,
and `mrope` built on the LM's rotary tables. `hidden(embeds, pos_ids, key_mask, cache)` runs
the LM blocks with external rotary tables and the §3 mask, appending keys/values to `cache`
when given, and returns `(ln_final(x), cache)`. `gen_embeds(text_ids, codes)` concatenates
text embeddings, the `<|gen_start|>` embedding and code embeddings; `gen_logits` /
`gen_loss` implement the §3 loss. `encode_images` (provided) runs the frozen ViT;
`und_embeds`, `und_logits`, `und_loss` implement the understanding direction; `caption`
decodes greedily with the cache. `build_unified(cfg, lm_state, vit_state)` assembles
everything (`extend_vocab` from Module 2 appends the six specials).

> **Problem (unified_model): 4 points**
>
> ```bash
> ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py \
>     -k "gen_logits or text_path or kv_cache or understanding_path or generation_only"
> ```
> `test_text_path_matches_base_lm_bit_for_bit` feeds text through `hidden` with equal
> `(t, h, w)` streams and demands equality with `TransformerLM.forward`: your forward pass
> *is* the base model's on text. `test_kv_cache_matches_full_forward` runs the prefix once
> and then one code at a time and compares with the teacher-forced logits.
> `test_gen_logits_shape_causality_and_text_dependence` checks each wire: a later code does
> not change earlier logits, the caption matters, padded caption slots do not, rows are
> independent.

**Notice.** Count what the base LM had to learn to be reused here: nothing. The text path
is bit-identical, so every text behaviour of the pretrained model survives at step 0 of
unified training, and the new modality enters through two small tables. This is why the
Janus template is attractive for anyone who already has an LLM they trust: the modality
is an *addition*, not a retrain. The cost shows up in §8: the LM's capacity is now shared,
and on a 27M-parameter model the unified run's generation NLL is 0.16 bits/token *worse*
than the generation-only run's at fewer steps (7.54 vs 7.38), and its guided samples pass the
judge half as often (0.20 vs 0.35). Janus-Pro reports the opposite sign at 7B with far more data;
whether sharing helps or hurts is an empirical question of scale, and now you have the
apparatus to ask it.

---

## §5 Sampling: KV cache, classifier-free guidance on logits, top-k / top-p

**Background.** Generation is 256 steps of ordinary LM decoding with a KV cache: prefill
the caption and `<|gen_start|>`, then one code per step. Classifier-free guidance for AR
models (LlamaGen §3.3, from Ho & Salimans) trains with the caption replaced by a null
token 10% of the time, and at sampling time runs the conditional and unconditional
sequences in one doubled batch and extrapolates the *logits*: `l = l_u + s (l_c − l_u)`.
Larger `s` pushes the sample toward codes that the caption makes more likely than the
prior does; too large and the distribution collapses onto a few high-contrast codes.
Top-k and top-p filtering are the LM's.

**Spec.** `cfg_logits(cond, uncond, scale)` (returns `cond` itself at `scale = 1`, so no
second sequence is built). `filter_logits(logits, top_k, top_p)` (the argmax is always kept).
`sample_from_logits` (greedy at `temperature <= 0`). `generate_codes(model, text_ids,
text_mask, cfg_scale, temperature, top_k, top_p, generator, n_tokens)`: doubles the batch
with `drop_text` when guided, prefills, decodes `n_tokens` codes with the cache, feeds the
*same* sampled code to both halves.

> **Problem (sampling): 2 points**
>
> ```bash
> ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py -k "cfg_logits or generate_codes"
> ```
> `test_generate_codes_greedy_matches_teacher_forcing_and_cfg_doubles_the_batch` checks
> that greedy cached decoding reproduces the teacher-forced argmax of its own output, and
> that the guided sample equals the step-by-step `cfg_logits` formula on full forwards.

**Notice.** In diffusion, CFG mixes two *vector fields* and the sample moves smoothly as
`s` grows. In AR, CFG mixes two *categorical distributions* in log space, and the effect is
to sharpen: `l_u + s(l_c − l_u)` is the log of `p_c^s / p_u^{s−1}` up to normalisation, a
tempered likelihood ratio. At `s = 4` on this model the samples become more saturated and
more "about" the caption, and the colour-template pass rate in §8 goes from 25% to
51%; the judge's noun recovery moves 8% → 20%. Hold the two numbers
together: guidance improves adherence and costs diversity, same trade as Module 4, same
knob a KL penalty turns in RL.

---

## §6 Evaluation: bits per token, a captioning judge, a colour check

**Spec.** `bits_per_token(nll_nats)`; `marginal_nll(train_codes, eval_codes, K)`, the unigram
baseline (how well the empirical code frequencies alone predict held-out codes).
`judge_scores(prompt, judge_caption)`: content-word precision (fraction of the prompt's
`content_words` that the judge's caption contains), BLEU-1 of the judge caption against the
prompt, the shared words, and `noun_match` (whether `main_noun(prompt)`, the first
COCO-style noun of the prompt, is among them). `colour_check(images, colour)`: whether the
circular-mean hue of the saturated central pixels lies within 35° of the named colour
(white / black / gray by brightness when the centre is unsaturated); `dominant_hue` and
`sharpness` (mean absolute Laplacian of luma) are provided.

> **Problem (evaluation): 1 point**
>
> ```bash
> ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py -k "bits_and_marginal or judge_scores or colour_check"
> ```

**Notice.** The judge is Module 2's VLM captioning the *sample* (upsampled from 64 to 224
pixels). It is an objective check nobody hand-picked, and it is weak in two known ways: its
own BLEU-1 is 0.62 on real 224-pixel photos and lower on upsampled 64-pixel ones, and it
only knows COCO nouns. So the §8 table reports it with a **ceiling** (the judge on the real
photo of each caption), a **chance** row (each sample scored against a shifted prompt), an
**unconditional** row (text dropped) and a **random-init** row. A model number is a
fraction of the ceiling minus chance, never an absolute. The same discipline applies to
LLM-as-judge evaluations of agents: without the ceiling and the chance row, "the judge said
yes 40% of the time" is uninterpretable.

---

## §7 Training (provided script, your judgment)

Everything reads Module 4's data (`data/imggen/coco64`; run
`python -m nano_everything.imggen.prepare` once if it is missing) and writes under
`data/arimg/`. Pick a GPU with `CUDA_VISIBLE_DEVICES`.

**The tokenizer**, 30k steps at batch 128, AdamW (0.9, 0.95), lr 2e-4 with 500 warm-up steps
and cosine decay to 2e-5, horizontal flips, bf16, `L1 + L2 + 0.25·commit`, EMA codebook with
`γ = 0.99` and dead-code threshold 1.0:

```bash
# ~15 min on one H200 alone (30 ms/step at batch 128); the three runs below shared one GPU in about an hour
python -m nano_everything.arimg.train train-tokenizer --run tok1024 --codebook 1024 --steps 30000
python -m nano_everything.arimg.train train-tokenizer --run tok256  --codebook 256  --steps 30000
python -m nano_everything.arimg.train train-tokenizer --run tok4096 --codebook 4096 --steps 30000
python -m nano_everything.arimg.train eval-tokenizer --ckpt $NANO_DATA/arimg/runs/tok*/ckpt.pt --out modules/14_arimg/samples/tokenizers.json
mkdir -p $NANO_DATA/arimg/ckpt && cp $NANO_DATA/arimg/runs/tok1024/ckpt.pt $NANO_DATA/arimg/ckpt/tokenizer.pt
```

Held-out PSNR / SSIM against codebook size (5,000 val images; `recon_*.png` in each run
directory shows eight round trips):

| Tokenizer | codes | val PSNR | val SSIM | usage | perplexity |
|---|---|---|---|---|---|
| `tok256` | 256 × 8 | 25.04 | 0.819 | 1.000 | 246 |
| `tok1024` (released) | 1024 × 8 | 26.04 | 0.853 | 1.000 | 968 |
| `tok4096` | 4096 × 8 | 26.80 | 0.875 | 1.000 | 3785 |

**The unified model.** `train` tokenizes the dataset once with the frozen tokenizer (plain
and flipped copies, ~1 minute, cached under `data/arimg/tokens/`), loads the base LM and
Module 2's ViT, and trains with two batches per step: 128 generation sequences (caption,
dropped with p = 0.1, plus 256 codes) and 64 understanding sequences (image, caption with
eos). AdamW (0.9, 0.95), lr 3e-4, 500 warm-up steps, cosine to 3e-5, weight decay 0.05,
grad clip 1.0, bf16; a sample sheet and a checkpoint every 5,000 steps. `--no-understanding`
trains the generation-only comparison.

```bash
# unified: 71 min for 30k steps (141 ms/step on a GPU shared with another job); gen_only: ~20 min for 20k steps
nohup python -m nano_everything.arimg.train train --run unified --steps 30000 --save-every 2000 > $NANO_DATA/arimg/runs/unified/train.out &
nohup python -m nano_everything.arimg.train train --run gen_only --no-understanding --steps 20000 --save-every 2000 > $NANO_DATA/arimg/runs/gen_only/train.out &
python -m nano_everything.arimg.train eval --ckpt $NANO_DATA/arimg/runs/unified/ckpt.pt --tag unified
python -m nano_everything.arimg.train eval --ckpt $NANO_DATA/arimg/runs/gen_only/ckpt.pt --tag gen_only
cp $NANO_DATA/arimg/runs/unified/ckpt.pt $NANO_DATA/arimg/ckpt/unified.pt
cp $NANO_DATA/arimg/runs/gen_only/ckpt.pt $NANO_DATA/arimg/ckpt/gen_only.pt
```

What the curves should look like: the generation loss starts at `log 1024 = 6.93` nats
(10 bits), drops below the unigram baseline (9.9 bits) within the first thousand
steps, and keeps falling slowly all the way to the end (8.31 bits at 4k, 7.74 at 10k, 7.65 at 20k, 7.54 at
30k; the curve has not flattened). The
understanding loss falls fast in the first 2,000 steps (the adaptor learning to read ViT
features) and then tracks the caption entropy. The sample sheets are colour blobs at 5k,
layouts (sky / ground, a central object) by 15k, and occasionally recognisable large
objects by 30k.

> **Problem (training): 3 points**
>
> Train the tokenizer and the unified model (or your own skeleton once it passes
> everything), run `eval`, and write a paragraph on each of: the bits-per-token table
> against its three baselines (what does the gap to the unigram baseline measure? why is
> the unconditional NLL so close to the conditional one?); the judge table against its
> ceiling and chance rows at the three guidance scales; and what the understanding BLEU
> says about the shared LM compared with Module 2's own number *on the same 64-pixel
> inputs*.

Results of the reference runs are in `modules/14_arimg/samples.md`; §8 summarises them.

## Try it

The released checkpoints are `data/arimg/ckpt/tokenizer.pt` (the 1024-code tokenizer),
`unified.pt` and `gen_only.pt` (`bash scripts/download_checkpoints.sh arimg`); `play`
defaults to the first two. All three modes run on CPU (the LM has 4 layers; a 256-token
decode takes about 2 s with 8 threads). `--text` writes a PNG and a GIF of the
raster-order fill (one frame per 4 tokens, amber prompt, green output); `--judge` also
captions the sample with Module 2's VLM. `--image` captions a photo through the
understanding path. `--recon` shows the VQ round trip with PSNR.

```bash
V=${NANO_DATA:-data}/vlm/raw/val2017      # any JPEG/PNG works; these are COCO val images

python -m nano_everything.arimg.train play --text "a red bus on a city street" --cfg 3 --seed 0 --judge --out-dir modules/14_arimg/samples
python -m nano_everything.arimg.train play --image $V/000000000285.jpg --out-dir modules/14_arimg/samples
python -m nano_everything.arimg.train play --recon $V/000000000285.jpg --out-dir modules/14_arimg/samples
```

Other knobs for `--text`: `--cfg` (1 = unguided; 3 is the default; 6 saturates), `--temperature`,
`--top-k`, `--top-p`, `--seed` (same seed and prompt give the same PNG), `--frame-every`,
`--ckpt` / `--tokenizer` to point at another run.

**What the three commands above produced** (released checkpoints, step 30000; the GPU was
shared with another job, which is why the decode took 14 s there and 2.2 s on CPU):

```
checkpoint: data/arimg/ckpt/unified.pt (step 30000), tokenizer data/arimg/ckpt/tokenizer.pt (step 30000), device cuda
prompt (7 BPE tokens): 'a red bus on a city street'
generated 256 image tokens in 14.1s (cfg 3, temperature 1, top-k 0, top-p 1); 157 distinct codes; sharpness 0.097
first row of codes: [280, 886, 886, 886, 886, 886, 210, 886, 886, 886, 934, 495, 897, 934, 945, 15]
judge (Module 2 VLM) says: "A red umbrella is on the ground next to a car."  shared content words ['red']  precision 0.25
saved modules/14_arimg/samples/red_bus_city_street_cfg3_s0.png and modules/14_arimg/samples/red_bus_city_street_cfg3_s0.gif (raster-order fill, one frame per 4 tokens)
```

![a red bus on a city street, token by token](samples/red_bus_city_street_cfg3_s0.gif)

The first row of codes is five copies of code 886 (blue sky) and the picture is a red mass
over a grey road with sky above: colour and layout from the caption, no wheels, no windows,
no double deck. The judge reads it as "a red umbrella next to a car", which is the honest
verdict on a 64x64 AR sample from a 27M-parameter model. Run it with `--cfg 1` to see the
red disappear into a generic street scene, and with `--cfg 6` to see it saturate. The
generation-only checkpoint draws the same prompt better (§8 says why); same seed and
guidance, `--ckpt data/arimg/ckpt/gen_only.pt`:

```
generated 256 image tokens in 14.4s (cfg 3, temperature 1, top-k 0, top-p 1); 183 distinct codes; sharpness 0.085
first row of codes: [719, 205, 222, 769, 449, 449, 481, 769, 769, 769, 769, 481, 852, 481, 1018, 392]
judge (Module 2 VLM) says: "A red bus is parked in a parking lot."  shared content words ['red', 'bus']  precision 0.50
saved modules/14_arimg/samples/red_bus_gen_only_cfg3_s0.png and modules/14_arimg/samples/red_bus_gen_only_cfg3_s0.gif (raster-order fill, one frame per 4 tokens)
```

![the same prompt from gen_only.pt](samples/red_bus_gen_only_cfg3_s0.gif)

```
image: data/vlm/raw/val2017/000000000285.jpg → 64x64 → ViT (frozen, Module 2) → adaptor → LM
caption: A herd of sheep standing on top of a lush green field.   (2.0s)
```

That is the brown bear from Module 4's "Try it", and a miss: at 64 pixels upsampled to 224
the bear is a brown blob on green, and the shared LM goes with the more common COCO
reading. Three more held-out images from the same run, reference caption in brackets:
`000000002473.jpg` → "A man is standing on a snowboard on a hill." [a man flying through
the air while riding skis]; `000000000724.jpg` → "A stop sign and a no parking sign on a
street." [a stop sign is mounted upside-down on its post]; `000000001000.jpg` → "A group of
people standing around a table with a cake." [the people are posing for a group photo].
§8 has the BLEU against Module 2 on the same inputs.

```
tokenizer: data/arimg/ckpt/tokenizer.pt (step 30000, codebook 1024x8, f=4)
256 tokens, 193 distinct codes; PSNR 25.12 dB, SSIM 0.855
first row of codes: [321, 14, 493, 608, 988, 48, 302, 515, 418, 554, 559, 597, 231, 610, 48, 910]
saved modules/14_arimg/samples/recon_000000000285.png  (1.6s on cuda)
```

![VQ round trip of the bear](samples/recon_000000000285.png)

Eight verified examples on held-out captions, selected by score rather than by eye:
`modules/14_arimg/make_showcase.py` generates one sample for each of 120 held-out COCO captions
and 48 colour-template prompts, captions every sample with Module 2's VLM, and keeps the
eight prompts (one per main noun) whose judge caption contains the prompt's main noun with
the highest content-word precision. Each tile shows the prompt (amber), the 256 tokens
filling in left to right, top to bottom (green), the judge's caption (grey) and the score.
`samples/showcase.md` lists the pass rate over all 168 prompts, the real-photo
ceiling, the shuffled-prompt chance level and the worst cases.

![eight verified text-to-image examples](samples/showcase_gallery.gif)


---

## §8 What the reference runs produced

Three released checkpoints: `tokenizer.pt` (run `tok1024`), `unified.pt` (run `unified`,
30k steps, both directions) and `gen_only.pt` (run `gen_only`, 20k steps, generation only).
All numbers are on held-out COCO val2017 at 64x64. Full JSON in `modules/14_arimg/samples/`.

**Run `unified`.** The base TinyStories LM (4 layers, `d_model` 512, 16 heads, `d_ff` 1344)
with 6 specials appended, a 1024 x 512 code embedding, a 512 x 1024 generation head, Module
2's frozen ViT (10.8M parameters) and a fresh `PatchMerger`; 26.9M trainable parameters. Per
step: 128 generation sequences (32 caption + 1 + 256 code tokens, caption dropped with
p = 0.1, random flip chosen between the plain and flipped code grids) and 64 understanding
sequences (image → ViT → 64 tokens, caption of up to 40 tokens with eos). AdamW (0.9, 0.95),
lr 3e-4, 500 warm-up, cosine to 3e-5, weight decay 0.05, clip 1.0, bf16. 30 000 steps in 71
minutes on one H200 shared with another job (141 ms/step). Generation loss: 10.33 bits/token
at step 1, 8.5 at 1k, 7.74 at 10k, 7.65 at 20k, 7.54 at 30k on the fixed val batch; still
falling. Understanding loss: 6.4 → 2.5 nats within 1k steps, 2.2 at the end.

**Run `gen_only`.** Same, `--no-understanding` (no ViT, no adaptor; 23.8M trainable), 20 000
steps, 32 minutes (95, sharing the GPU ms/step).

**Bits per image token** (2 000 val images, teacher-forced, first caption of each image):

| Model | conditional | unconditional (`<\|no_text\|>`) |
|---|---|---|
| uniform over 1024 codes | 10.00 | 10.00 |
| unigram (train code frequencies) | 9.91 | 9.91 |
| random-init unified model | 10.45 | — |
| `unified`, step 10k / 20k / 30k | 7.74 / 7.65 / 7.54 | — |
| `unified`, step 30k | **7.54** | 7.56 |
| `gen_only`, step 20k | **7.38** | 7.41 |
| `unified`, step 20k (matched steps) | 7.65 | — |

Read it in two halves. The gap to the unigram baseline (9.9 → 7.5 bits, a quarter of the
information) is what the model learned about *where* codes go, i.e. spatial structure: the
unigram baseline is almost uniform because the tokenizer's codes are nearly uniformly used
(perplexity 963 of 1024), so there is nothing to gain from frequencies alone. The gap
between the conditional and unconditional NLL (0.02 bits) is how much the *caption* tells the
model about the codes under teacher forcing, and it is tiny: given the 255 previous codes
of an image, its caption adds almost nothing. That is the normal situation in text-to-image
AR models (LlamaGen's T2I and class-conditional losses differ by a few hundredths) and the
reason classifier-free guidance exists: the conditional signal is small per token and has to
be amplified at sampling time to shape the whole image.

**Generation judged by Module 2's VLM** (300 val captions, one sample each, seed 0;
`noun` = fraction of samples whose judge caption contains the prompt's main noun; `cw-prec`
= fraction of the prompt's content words the judge repeated; sharpness = mean |Laplacian|
of luma, real photos 0.13):

| What the judge saw | noun | cw-prec | BLEU-1 | sharpness |
|---|---|---|---|---|
| the real photo of the caption (ceiling) | 0.377 | 0.194 | 0.293 | 0.132 |
| the VQ round trip of the real photo (tokenizer ceiling) | 0.253 | 0.136 | 0.262 | 0.080 |
| real photo scored against a shifted prompt (chance) | 0.047 | 0.020 | 0.195 | 0.132 |
| random-init model sample | 0.040 | 0.023 | 0.195 | 0.180 |
| `unified` unconditional sample | 0.043 | 0.019 | 0.194 | 0.084 |
| `unified`, cfg 1 | 0.080 | 0.044 | 0.218 | 0.083 |
| `unified`, cfg 2 | 0.187 | 0.103 | 0.251 | 0.081 |
| `unified`, cfg 4 | **0.203** | **0.119** | 0.253 | 0.077 |
| `gen_only`, cfg 4 | **0.353** | **0.195** | 0.286 | 0.084 |

The ceiling is low on purpose: the judge sees a 64-pixel picture upsampled to 224 and
recovers the main noun of a *real* photo only 38% of the time, and only 25% after the VQ
round trip. Against that, guided samples reach 20% (half the real-photo ceiling, 80% of the
tokenizer ceiling) and unguided ones 8%, with unconditional and random-init samples at the
4–5% chance level. The sharpness proxy says the samples are as sharp as a VQ round trip
(0.08 vs 0.08) and softer than a photo (0.13); the random-init row is "sharper" than
everything because it is noise, which is why sharpness is only ever a sanity check.

**Colour templates** (`a <colour> <noun>`, 6 colours x 8 nouns x 4 seeds = 192 samples; pass
= the saturated central pixels' mean hue within 35° of the named colour, or an unsaturated
bright / dark centre for white / black):

| | unconditional | cfg 1 | cfg 2 | cfg 4 |
|---|---|---|---|---|
| colour check pass rate | 0.146 | 0.255 | 0.391 | **0.510** |

Guidance is what makes the model obey the colour word; at cfg 4 half the prompts pass
against a 15% base rate. `modules/14_arimg/samples/eval_templates.png` is the 6 x 8 grid at cfg 4:
reds, yellows and blues are reliable, greens blend into grass, and the nouns are shapes at
best.

**Understanding** (1 000 val images, greedy captions, word-level corpus BLEU against the 5
references):

| Captioner | input | BLEU-1 | BLEU-4 | distinct |
|---|---|---|---|---|
| Module 2 VLM (released) | real 224-px photo | 0.616 | 0.208 | 0.69 |
| Module 2 VLM (released) | the 64-px image upsampled to 224 | 0.589 | 0.192 | — |
| `unified` understanding path | the 64-px image upsampled to 224 | **0.610** | **0.198** | 0.88 |

The shared LM captions 64-pixel images *better* than Module 2's own model does on the same
inputs (0.610 vs 0.589 BLEU-1), while also carrying the generation head: training the adaptor
and LM on upsampled 64-px images adapts them to the blur that the frozen ViT was not trained
for. It is 0.006 BLEU-1 behind Module 2 on full-resolution photos, which is the price of the
resolution, not of the sharing. Together with the bits-per-token table this is the
module's answer to "what does decoupling buy": the understanding direction runs through a
semantic encoder and loses nothing measurable; the generation direction runs through a pixel
codebook and pays for the sharing: 0.16 bits/token and 15 points of judge noun recovery
(0.203 vs 0.353 at cfg 4) relative to the generation-only model, which saw fewer steps. At
27M parameters the two tasks compete for the same four blocks; Janus-Pro at 7B reports that
the decoupled unified model matches or beats generation-only models, so the sign of this
effect is a function of scale, and the experiment that measures it is now one flag
(`--no-understanding`).

**What it looks like.** `modules/14_arimg/samples/eval_samples.png` shows twelve val captions with
the real photo and samples at cfg 1 / 2 / 4, and the run directory's `samples_*.png` sheets
show the same eight prompts every 2k steps: colour fields at 2k, sky / ground layouts at
6k, central blobs with the right palette at 14k, and by 30k an occasional recognisable
object (pizzas and snow scenes work; animals are brown or black shapes; people are vertical
smears). The showcase (`modules/14_arimg/samples/showcase.md`) scores 168 prompts: the judge
recovers the main noun for 17% of val captions at cfg 3 against a 35% real-photo ceiling and
a 2% chance level, and the colour check passes 46% of the template prompts.


---

## Appendix A: how this maps to the real system

One row per component. SAME = the mechanism is the production one, only size shrinks.
SIMPLIFIED = a stand-in; the real one is named. OMITTED = not built; why.

| Component | This module | Real systems (where it lives) | Verdict |
|---|---|---|---|
| Data | 64x64 COCO, 118k images, 590k captions | LlamaGen: ImageNet 256² then LAION-COCO 50M at 256/512; Janus-Pro: 72M synthetic aesthetic samples + real data at 384² | SIMPLIFIED |
| Tokenizer architecture | conv encoder–decoder, `f = 4`, ResBlocks, no attention (§2) | VQGAN `taming/modules/diffusionmodules/model.py` (ResBlocks + mid attention, `f = 16`); LlamaGen `tokenizer/tokenizer_image/vq_model.py` (same family, `f = 8` and `16`); ViT-VQGAN: ViT encoder/decoder | SIMPLIFIED: no bottleneck attention, `f = 4` for 64² |
| Codebook | 1024 × 8, l2-normalised codes, EMA updates, dead-code reset (§1) | LlamaGen: 16384 × 8, l2-normalised, *gradient* codebook loss `β = 0.25`, usage 97%; ViT-VQGAN: 8192 × 32 factorised + l2; EnCodec / Module 11: EMA + reset | SAME for low-dim + l2; SIMPLIFIED: EMA instead of gradient updates, 1024 instead of 16384 |
| Tokenizer losses | `L1 + L2 + 0.25 commit` (§2) | VQGAN / LlamaGen: `L2 + LPIPS + adversarial (PatchGAN, hinge loss, adaptive λ) + commit`; LlamaGen `λ_adv = 0.5` | SIMPLIFIED: no LPIPS, no GAN. Reconstructions are smooth where the real ones are sharp |
| Sequence layout | `[caption ; <|gen_start|> ; 256 codes]`, raster order, loss on codes (§3) | LlamaGen: `[text embeddings ; codes]` with a class/text prefix; Janus: `<begin_of_image>` + 576 codes; Chameleon / Emu3: image codes interleaved with text as one vocabulary | SAME |
| Image positions | M-RoPE sections, image codes at `(L+1, L+1+r, L+1+c)` (§3) | LlamaGen: 2-D RoPE on the image block (`models/gpt.py precompute_freqs_cis_2d`); Janus: the LLM's 1-D RoPE over the flattened codes | SAME as LlamaGen in effect; implementation shared with Module 2 (Qwen2-VL layout) |
| Language model | base TinyStories Transformer, 4 layers, d 512 (23M with embeddings), pretrained on text, vocabulary extended by 6 specials (§4) | Janus: DeepSeek-LLM 1.3B; Janus-Pro: 1.5B and 7B; LlamaGen: Llama-style 111M–3.1B from scratch | SIMPLIFIED: 100x smaller, storybook vocabulary |
| Generation adaptor / head | embedding table over code ids; separate `gen_head` (§4) | Janus `gen_aligner` (MLP on `gen_vision_model` codebook vectors) + `gen_head`; LlamaGen: embedding table + shared head over codes | SIMPLIFIED: table instead of MLP on codebook vectors (equivalent for 8-dim codes) |
| Understanding encoder + adaptor | Module 2's ViT (frozen, 384-d, 6 layers), 64 merged tokens via `PatchMerger` (§4) | Janus: SigLIP-L/16 at 384², frozen; `aligner` = 2-layer MLP; Janus-Pro unfreezes it in stage III | SAME template; SIMPLIFIED: a from-scratch COCO ViT fed upsampled 64-px images |
| Decoupled encoders | yes: VQ for generation, ViT for understanding, one LM (§4) | Janus / Janus-Pro: the defining choice; Chameleon, Emu3, Show-o: one tokenizer for both | SAME |
| Objective | next-token CE on codes (gen) and on caption tokens (und), summed with weight 1 (§4) | Janus: same two CE terms; stage ratios 1 : 1 → 1 : 1.5 (Janus-Pro) | SAME |
| Training recipe | one stage, everything but the two encoders trainable, 30k steps (§7) | Janus: stage I adaptors + head only; stage II unified pretraining; stage III SFT; Janus-Pro lengthens stage I and drops ImageNet from stage II | SIMPLIFIED: single stage |
| Classifier-free guidance | null caption with p = 0.1, `l_u + s(l_c − l_u)` on logits, doubled batch (§5) | LlamaGen §3.3 (`cfg_scale` 1.5–2 on class-cond, 7.5 on T2I); Janus `cfg_weight = 5` | SAME |
| Sampling | KV-cached raster decode, temperature, top-k / top-p (§5) | LlamaGen `generate.py` (KV cache, top-k 1000–2000, temperature 1); Janus same | SAME |
| Evaluation | bits/token with unigram + uniform + random-init baselines; Module 2 VLM as a captioning judge with ceiling/chance rows; colour templates; sharpness (§6) | FID / IS on ImageNet 256 (LlamaGen); GenEval and DPG-Bench (Janus-Pro); MMBench / POPE / GQA for understanding | SIMPLIFIED: no FID (no Inception), judge is a 6-layer COCO VLM |
| Next-scale prediction | none; raster order (§3, §5) | VAR (Tian et al. 2024): a multi-scale residual-VQ tokenizer (1x1 → 2x2 → … → 16x16 residual code maps) and an AR Transformer that predicts the *whole next scale* in one step with block-causal attention, 10 steps instead of 256; Infinity (2025): the same with bitwise codes and a 2^32-size implicit vocabulary | OMITTED: a different factorisation of the same tokens and a different tokenizer; raster order is what LlamaGen and Janus-Pro use |
| Unified models with a diffusion image path | none | BAGEL (ByteDance 2025): Mixture-of-Transformers, AR text + rectified-flow image latents, interleaved data; Show-o (2024–25): one Transformer, AR text + masked-discrete-diffusion on image tokens; Transfusion | OMITTED: Module 4's objective inside Module 14's layout; Janus-Pro keeps the pure AR path |
| Resolution / aspect | 64x64 only | Janus-Pro 384², LlamaGen 512², Emu3 variable aspect ratios via `<eol>` tokens | OMITTED |

## Appendix B: where to read, and what is left out

| Section | Paper / code |
|---|---|
| §1 | van den Oord et al. 2017 "Neural Discrete Representation Learning" (VQ-VAE, EMA in App. A.1); Yu et al. 2022 "Vector-quantized Image Modeling with Improved VQGAN" (factorised, l2-normalised codes); Sun et al. 2024 "LlamaGen" §2.1 |
| §2 | Esser et al. 2021 "Taming Transformers" (VQGAN: the conv encoder–decoder, PatchGAN and LPIPS terms); LlamaGen §2.1 for the `f = 8 / 16` tokenizers |
| §3–§4 | Wu et al. 2024 "Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation"; Chen et al. 2025 "Janus-Pro"; Chameleon (Meta 2024), Emu3 (BAAI 2024) for the single-tokenizer alternative |
| §5 | Ho & Salimans 2021 (CFG); LlamaGen §3.3 for CFG on AR logits; Holtzman et al. 2019 (nucleus sampling) |
| §6 | Module 2 (`modules/02_vlm/README.md`) for the judge and `corpus_bleu`; Ghosh et al. 2023 (GenEval) for object/colour/count checks at scale |

Left out, one paragraph each:

- **Perceptual and adversarial losses.** VQGAN and LlamaGen train the tokenizer with
  `L2 + LPIPS + GAN`: LPIPS (a VGG feature distance) and a PatchGAN discriminator (pix2pix,
  hinge loss, VQGAN's adaptive weight `λ = ||∇ rec|| / ||∇ gan||` on the decoder's last layer)
  are what make reconstructions sharp at the same PSNR. LPIPS needs pretrained VGG weights,
  which this project does not use; Module 2's ViT features would be an in-repo substitute,
  and the discriminator is forty lines. Both are the obvious first extension.
- **Large codebooks and the LM that can use them.** LlamaGen's 16384 codes give 14 bits
  per token; this module's 27M-parameter LM already fails to use the 10 bits it has (§8).
  Scaling the LM is the lever, not the codebook.
- **Next-scale prediction (VAR, Infinity).** Instead of 256 raster steps, predict a 1x1,
  then 2x2, then 4x4 … residual code map, each scale in parallel. Fewer steps, better FID,
  and a different tokenizer (multi-scale RVQ, Module 11's residual idea on a spatial pyramid).
- **Unified models with a diffusion generation path.** Bagel, Transfusion and Show-o keep
  AR text but generate images by denoising inside the same Transformer (Module 4's
  objective on Module 14's layout). Janus-Pro's authors argue the AR path is simpler to
  scale; the field has not settled.
- **Multi-stage training and SFT.** Janus's three stages and its instruction-tuned stage
  III are what make it a usable assistant; here a single pretraining stage is the whole
  story.

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 vq | 3 |
| §2 tokenizer | 2 |
| §3 layout | 2 |
| §4 unified_model | 4 |
| §5 sampling | 2 |
| §6 evaluation | 1 |
| §7 training | 3 |
| **Total** | **17** |
