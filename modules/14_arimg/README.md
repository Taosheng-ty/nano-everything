# Module 14: Autoregressive Image Generation — a VQ Tokenizer and a Janus-Style Unified Model

*Part of [nano-everything](../../README.md), module 14. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You build the other way to generate images: not denoising (Module 4,
`modules/04_imggen/README.md`) but *next-token
prediction*. First an image tokenizer, a conv encoder–decoder with a vector-quantised
bottleneck that turns a 64x64 photo into 256 discrete codes and back. Then a language model
that writes those codes left to right, top to bottom, conditioned on a caption, with
classifier-free guidance on its logits. Finally the Janus move: the *same* language model
also reads images, but through a different encoder (the ViT of Module 2,
`modules/02_vlm/README.md`), and you measure what
sharing one model between the two directions costs. Everything trains on 64x64 COCO on
one GPU in about 3 GPU-hours. Budget a weekend: an afternoon for §1–§3, an evening for
§4–§6, the training runs overnight.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Vector quantisation](#1-vector-quantisation-with-an-l2-normalised-codebook) ·
[§2 The tokenizer](#2-the-tokenizer-conv-encoder-codes-conv-decoder) ·
[§3 One sequence](#3-one-sequence-caption-start-token-256-image-codes) ·
[§4 The unified model](#4-the-unified-model-one-lm-two-adaptors-two-heads) ·
[§5 Sampling](#5-sampling-kv-cache-classifier-free-guidance-on-logits-top-k--top-p) ·
[§6 Evaluation](#6-evaluation-bits-per-token-a-captioning-judge-a-colour-check) ·
[§7 Experiments](#7-experiments) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- build a vector-quantised bottleneck that does not collapse (l2-normalised low-dimensional
  codes, EMA updates, dead-code reset) and read its health off usage and perplexity rather
  than off the loss (every step of the EMA is pinned by an exact test);
- wire the straight-through estimator so the encoder trains through an `argmax` and the
  codebook receives no gradient at all, and prove on paper why the EMA update is the right
  codebook rule;
- lay an image out as a token sequence behind a text prefix, with 2-D rotary positions on the
  image block, a key-padding mask that cannot produce NaNs, and a loss on the image only;
- turn the base Transformer into a Janus-style unified model whose text path is bit-identical
  to the original while two small adaptors add a modality in and a modality out;
- implement KV-cached raster decoding with classifier-free guidance on logits and top-k /
  top-p filtering, and account for what a 576-token image costs a 7B model to draw;
- evaluate a generator with a judge model, and know why a judge score means nothing without
  its ceiling and chance rows.

**Budget.** Points are coding + written; hours assume you have done the base module and Module 2.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Vector quantisation | 3 + 3 | 2 | CPU |
| §2 Tokenizer | 2 + 2 | 1.5 | CPU (one optional GPU test) |
| §3 Sequence layout | 2 + 1 | 1.5 | CPU |
| §4 Unified model | 4 + 4 | 4 | CPU |
| §5 Sampling | 2 + 2 | 2 | CPU |
| §6 Evaluation | 1 + 1 | 1 | CPU |
| §7 Experiments | 3 | 2 + waiting | about 3 GPU-hours (one H200) |
| **Total** | **17 + 13 = 30** | ~14 | |

---

## 0. Why a researcher should build this

Two families of image generator are in production. Diffusion / flow models (SD3, FLUX,
Module 4) predict a continuous velocity. Autoregressive models (DALL·E 1 [21], Parti [22],
LlamaGen [4], Emu3 [10], Chameleon [9], Janus-Pro [6], the image mode of GPT-4o as far as is
public) treat an image as a sequence of discrete tokens and reuse the language-model stack
unchanged: same blocks, same loss, same KV-cached sampler, same scaling laws. The whole
difference between "an LLM" and "a text-to-image model" is the tokenizer in front and the
vocabulary on the output head. That is why unified models exist: once images are tokens, one
Transformer can read and write both modalities, and the design question becomes *which* image
representation goes in and comes out. Janus's answer [5], that understanding and generation
want different encoders, is the thing this module is built to let you feel.

For someone doing RL on LLM agents, the transfer is direct:

| Idea here | Where it shows up in your work |
|---|---|
| VQ codebook with EMA updates, dead-code reset, usage perplexity (§1) | any discrete bottleneck: skill libraries, tool-token vocabularies, latent-action codebooks; collapse shows up as perplexity before it shows up as reward |
| Image codes as plain LM tokens, loss on the image block only (§3) | multimodal rollouts; prompt-masked SFT over mixed-modality sequences |
| CFG on logits, $l_u + s (l_c - l_u)$ (§5) | guidance is log-ratio reweighting, the same object as a KL-regularised policy improvement step against a reference policy |
| Two input adaptors, two output heads, one LM (§4) | the Janus / Janus-Pro template for adding a modality to an existing LLM without touching its text behaviour |
| Judging samples with another model, with real-photo and shuffled-prompt baselines (§6) | LLM-as-judge: the ceiling and the chance rows are what make a judge score mean anything |

![Figure 1](samples/fig_tokens.png)

*Figure 1. From pixels to a token sequence. (a) A 64x64x3 picture is 12,288 bytes; each 4x4x3
patch is 48 numbers. (b) The tokenizer maps every patch to one of 1,024 codes: 256 codes of 10
bits, 320 bytes, a 38x compression, read in raster order. (c) One token: the conv encoder maps a
patch to an 8-dimensional unit vector and the nearest of 1,024 unit codebook vectors is its id.
(d) The generation sequence the LM sees: 32 caption slots (padding key-masked), one start token,
256 codes; the loss sits on the codes only, and the M-RoPE ids give text 1-D positions and the
image block 2-D positions.*

**What you will not build.** A perceptual (LPIPS) loss, a large codebook (16,384), a
high-resolution tokenizer, next-scale prediction (VAR), or a 1B-parameter LM. Appendix A says
what the real systems do at each point.

**Recommended path.** §1 → §2 → §3 → §4 → §5 → §6, then §7. §1 and §4 carry the most points
and the most insight; §6 is short.

---

## 1. Setup

```
nano_everything/arimg/skeleton.py     ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/arimg/reference.py    ← full solution; peek only after a section passes
nano_everything/arimg/train.py        ← train-tokenizer / eval-tokenizer / train / eval / play CLI (§7, Try it)
modules/14_arimg/make_figures.py      ← Figures 1–3 of this handout
modules/14_arimg/make_skeleton.py     ← regenerates the skeleton from the reference
modules/14_arimg/make_showcase.py     ← the scored sample gallery (samples/showcase.md)
modules/14_arimg/test_arimg.py        ← the grader, one test group per section
modules/14_arimg/README.md            ← this handout (handout.pdf is the same text typeset)
modules/14_arimg/samples.md           ← numbers and figures from the reference runs
modules/14_arimg/samples/             ← PNGs, GIFs, metrics JSON, showcase.md
```

All data, runs and checkpoints live under `$NANO_DATA` (default `./data`; see the root README).
The 64x64 COCO tensors and tokenized captions are Module 4's (`data/imggen/coco64`, made by
`python -m nano_everything.imggen.prepare`); this module writes to `data/arimg/`.

Select the implementation with an environment variable:

```bash
ARIMG_IMPL=skeleton  python -m pytest modules/14_arimg/test_arimg.py -k "vq or codebook_usage"   # your code
ARIMG_IMPL=reference python -m pytest modules/14_arimg/test_arimg.py                            # sanity check the grader
```

CPU tests use a 16x16 image (a 4x4 code grid), a 32-entry codebook and a 2-layer
$d_\text{model} = 32$ LM, and finish in about a second. One test is GPU-marked (a 600-step
tokenizer fit on two-colour images) and is skipped without CUDA.

**Workflow.** Read the section, open the functions it names in `arimg/skeleton.py`. Each stub
has a docstring that is the spec (arguments with shapes, return value, pitfalls the tests
catch) and a `# TODO` block listing the steps the reference takes and the grader command.
Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's
takeaway. Written parts of a problem go in a notebook or text file of your own; the answers
are in Appendix D, so check yourself only after writing.

**Notation.** $B$ batch; $H \times W$ the image size (64x64); $f$ the tokenizer's downsampling
factor (4); $g = H / f$ the code grid side (16); $T = g^2$ image tokens per image (256); $K$ the
codebook size (1,024); $D$ the code dimension (8); $L$ caption slots in the generation prefix
(32); $d$ the LM width ($d_\text{model} = 512$); $V$ the text vocabulary (10,000 BPE ids + 6
specials); $s$ the guidance scale. $z \in \mathbb{R}^{D}$ is an encoder output vector and
$`z_n = z / \|z\|`$ its direction; $e_k$ is row $k$ of the codebook $E \in \mathbb{R}^{K \times D}$,
$q = e_{k^*}$ the chosen entry; $\mathrm{sg}(\cdot)$ is stop-gradient; $\gamma$ the EMA
decay; $\beta$ the commitment weight. Images are float tensors in $[-1, 1]$ of shape
`(B, 3, H, W)`; codes are `long` tensors `(B, g, g)`, flattened to `(B, T)` in raster order
(row-major) when they enter the LM.

**Token accounting used throughout.** One image is $T = (H/f)^2$ tokens of $\log_2 K$ bits:

| | $H$ | $f$ | $g$ | $T$ | $K$ | bits / token | bits / image | raw pixel bytes |
|---|---|---|---|---|---|---|---|---|
| this module | 64 | 4 | 16 | 256 | 1,024 | 10 | 2,560 | 12,288 |

The generation sequence is $L + 1 + T = 289$ positions; the understanding sequence is
$1 + 64 + 1 + 40 = 106$ at most. Problem (tokenizer) part (b) asks you to fill the same row
for LlamaGen and Janus-Pro.

---

## §1 Vector quantisation with an l2-normalised codebook

**Background.** A VQ-VAE [1] puts a codebook $E \in \mathbb{R}^{K \times D}$ in the bottleneck
of an autoencoder. The encoder output $z$ is replaced by its nearest entry, and because this
module keeps both $z_n$ and every $e_k$ on the unit sphere (ViT-VQGAN [3], LlamaGen [4]), the
nearest entry is the one with the largest cosine:

```math
k^* = \arg\min_k \| z_n - e_k \|^2 = \arg\max_k\; z_n \cdot e_k,
\qquad \|z_n\| = \|e_k\| = 1,
\qquad (1)
```

since $`\| z_n - e_k \|^2 = 2 - 2\, z_n \cdot e_k`$ on the sphere. The decoder sees $q = e_{k^*}$.
The $\arg\min$ has no gradient, so the encoder is trained through the *straight-through
estimator* [23]: the forward pass uses $q$, the backward pass copies the decoder's gradient
onto $z_n$,

```math
q_{\text{st}} = z_n + \mathrm{sg}(q - z_n), \qquad
\frac{\partial q_{\text{st}}}{\partial z_n} = I
\;\;\Rightarrow\;\;
\frac{\partial \mathcal{L}}{\partial z_n} = \frac{\partial \mathcal{L}}{\partial q_{\text{st}}} .
\qquad (2)
```

A *commitment loss* keeps $z_n$ from drifting away from the entry it was assigned to, and the
tokenizer's total loss is

```math
\mathcal{L} = \mathcal{L}_{\text{rec}}(\hat x, x) + \beta\, \big\| z_n - \mathrm{sg}(q) \big\|^2,
\qquad \beta = 0.25 .
\qquad (3)
```

The codebook itself can be trained by gradient (the original VQ-VAE's $`\|\mathrm{sg}(z) - e\|^2`$
term, VQGAN [2], LlamaGen) or by exponential moving averages of the vectors assigned to each
entry (VQ-VAE [1] Appendix A.1, VQ-VAE-2 [17], EnCodec [18], Module 11
(`modules/11_audio/README.md`)). This module uses EMA:
with $n_k$ the number of batch vectors assigned to entry $k$ and $\sum_{i : k_i = k} z_{n,i}$ their sum,

```math
N_k \leftarrow \gamma N_k + (1 - \gamma)\, n_k, \qquad
m_k \leftarrow \gamma m_k + (1 - \gamma) \sum_{i : k_i = k} z_{n,i}, \qquad
e_k = \frac{m_k / N_k}{\| m_k / N_k \|},
\qquad (4)
```

with $N_k$ Laplace-smoothed by $\varepsilon$ before the division and $\gamma = 0.99$. Two
details separate a modern image codebook from the 2017 one, and both target the same failure:
*codebook collapse*, where a handful of entries take every vector and the rest are never used.
ViT-VQGAN and LlamaGen project the encoder output down to a **low dimension** (8 instead of
256) and **l2-normalise** both $z$ and the codebook, so the nearest-neighbour search is a cosine
similarity on a sphere. LlamaGen's ablation (Table 2a of [4]) reports usage of a 16,384 codebook
rising from 0.29% at dimension 256 (about 50 live codes) to 20.9% at dimension 32 and 97.0% at
dimension 8, with reconstruction FID improving from 9.21 to 2.19. The third tool, from the audio codecs [18], is **dead-code reset**: an entry whose
running size $N_k$ drops below a threshold is replaced by a random vector from the current
batch. The health metric is the perplexity of the empirical code distribution $p_k = n_k / \sum_j n_j$,

```math
\text{usage} = \frac{|\{ k : n_k > 0 \}|}{K}, \qquad
\text{perplexity} = \exp\Big( - \sum_k p_k \log p_k \Big) \le K,
\qquad (5)
```

which equals $K$ only when every code is used equally often; $\log_2$ of it is the number of
bits a token actually carries.

**Spec.** `VectorQuantizer(size, dim, decay, eps, threshold)` with buffers `codebook` (unit
rows), `cluster_size` ($N_k$), `embed_sum` ($m_k$), `initialized`. `quantize(z)` normalises
`z` and returns the `argmax` cosine (eq. 1); `dequantize(codes)` is a lookup (given).
`forward(z)` returns `(q_st, codes, commit)` computed on $z_n$: `q_st` is eq. 2, `commit` is
eq. 3's second term without $\beta$ as `F.mse_loss(z_n, sg(q))`, i.e. averaged over the $D$
coordinates as well as over the vectors (the exact test pins this, so it is $1/D$ of the mean
squared norm); in training mode the first call initialises the
codebook by k-means on the batch (`init_from`, given) and every call runs `ema_update`.
`ema_update(z_n, codes)` is eq. 4 followed by the reset: entries with `cluster_size < threshold`
are replaced by random batch vectors, their sums reset to that vector and their size to 1.
`codebook_usage(codes, K)` returns eq. 5.

> **Problem (vq): Vector quantisation that does not collapse (3 + 3 points)**
>
> (a) Implement `VectorQuantizer.quantize`, `VectorQuantizer.ema_update`,
> `VectorQuantizer.forward` and `codebook_usage` (3 points). **Deliverable:** code in
> `nano_everything/arimg/skeleton.py` passing
> ```bash
> ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py -k "vq or codebook_usage"
> ```
> `test_vq_ema_update_and_dead_code_reset` pins eq. 4 on a 4-entry codebook by hand
> ($\gamma = 0.5$, $\varepsilon = 0$, two vectors on code 0, one on code 1, two entries dying on
> the second update). `test_vq_forward_straight_through_and_commitment` is exact: the gradient
> reaching `z` through `q_st` must equal the gradient through `normalize(z)`, i.e. the decoder's
> gradient passes straight through the lookup. `test_codebook_usage_perplexity` checks eq. 5 on
> a uniform and a one-hot code distribution.
>
> (b) *Written: the straight-through estimator and the EMA fixed point* (2 points). Take eqs. 2–4
> with $\beta > 0$. (i) Show that $\partial \mathcal{L} / \partial z_n$ is the decoder's gradient
> at $q$ plus $2\beta (z_n - q)$, and that neither term of eq. 3 sends any gradient to the
> codebook. (ii) Show that the minimiser of the per-entry codebook loss
> $`\sum_{i : k_i = k} \| \mathrm{sg}(z_{n,i}) - e_k \|^2`$ over $e_k$ is the mean of the vectors
> assigned to $k$, and that eq. 4 (before normalisation) is an exponentially weighted estimate
> of that mean with an effective window of $1 / (1 - \gamma)$ batches. **Deliverable:** a
> derivation of at most ten lines.
>
> (c) *Written: effective bits* (1 point). The reference tokenizers reach perplexities of 246,
> 968 and 3,785 with codebooks of 256, 1,024 and 4,096 entries (§7). Give the effective bits per
> token $\log_2(\text{perplexity})$ of each and the fraction of the nominal $\log_2 K$ it
> represents. The first version of this module, with 256-dimensional unnormalised codes and no
> reset, used 31% of a 1,024 codebook: give an upper bound on its effective bits. Round to two
> significant figures. **Deliverable:** a four-row table.

**Notice.** Perplexity is the number to watch during tokenizer training, not the loss. A
1,024-entry codebook whose codes have perplexity 968 is spending almost 10 bits per token; one
with perplexity 60 is a 6-bit codebook pretending to be 10-bit, and no amount of decoder
training recovers the lost capacity. The reference tokenizers sit at 968 of 1,024 and 3,785 of
4,096 with 100% usage, which is what the normalisation + low dimension + reset recipe buys; the
first version of this module, with 256-dimensional unnormalised codes and no reset, collapsed
to 31% usage in 2,000 steps. Also notice that EMA codebooks need no learning rate and never
fight the encoder's optimiser, which is why the audio codecs prefer them; the price is that the
codebook is a *buffer*, not a parameter, and a naive `optimizer.step()` cannot touch it.

---

## §2 The tokenizer: conv encoder, codes, conv decoder

**Background.** The tokenizer is a VQGAN [2] without the GAN: a convolutional encoder with
residual blocks and stride-2 downsamples, the quantiser, and a mirror-image decoder with
nearest-neighbour upsamples. The downsampling factor $f$ sets the token budget and the
codebook size sets the bits per token,

```math
T = \Big( \frac{H}{f} \Big)^2, \qquad
\text{bits per image} = T \log_2 K, \qquad
\text{compression} = \frac{24\, H W}{T \log_2 K} \;\; (\text{8-bit RGB}).
\qquad (6)
```

VQGAN and LlamaGen use $f = 16$ on 256x256 images (256 tokens); SD's VAE uses $f = 8$. At 64x64
the same 256 tokens come from $f = 4$, so each token codes a 4x4x3 patch (48 numbers) with
$\log_2 K = 10$ bits (Figure 1). The reconstruction loss is the plain pixel distance,

```math
\mathcal{L}_{\text{rec}}(\hat x, x) = \mathrm{mean} | \hat x - x | + \mathrm{mean} (\hat x - x)^2 .
\qquad (7)
```

SIMPLIFIED at this point: the real tokenizers add a self-attention block at the bottleneck and
train with a perceptual loss (LPIPS [24], a VGG feature distance) plus a PatchGAN
discriminator (LlamaGen: commitment weight 0.25, adversarial weight 0.5, discriminator
switched on after 20k steps [4]); the perceptual and adversarial terms are what make their
reconstructions sharp. This module trains with eq. 7 only, so its reconstructions are smooth
where the photo had texture; Appendix A and B say what the adversarial and perceptual terms
would add.

**Spec.** `Encoder(channels, code_dim)`: stem conv, per level `ResBlock` + stride-2 conv,
two mid `ResBlock`s, `GroupNorm → SiLU → conv` to `code_dim` (all given). `Decoder` mirrors
it (given). `VQTokenizer.forward(images) → (recon, codes, commit)` moves the latent to
channel-last for the quantiser and back. `encode(images) → codes (B, g, g)` and
`decode(codes) → images` (clamped) are the two functions the rest of the module uses;
`decode(encode(x))` must equal the clamped `forward` reconstruction. `reconstruction_loss`
is eq. 7. The tokenizer metrics are Module 4's `psnr` and `ssim` (imported) and §1's
`codebook_usage`.

> **Problem (tokenizer): A VQ tokenizer at $f = 4$ (2 + 2 points)**
>
> (a) Implement `VQTokenizer.forward`, `VQTokenizer.encode`, `VQTokenizer.decode` and
> `reconstruction_loss` (2 points). **Deliverable:** code passing
> ```bash
> ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py -k "tokenizer"
> ```
> `test_tokenizer_shapes_factor_and_roundtrip` checks the code grid is $(B, 4, 4)$ for a 16x16
> input, that `decode(encode(x))` equals the clamped `forward` output to 1e-5, and eq. 7 on a
> constant offset (0.75 for an offset of 0.5).
> `test_tokenizer_encoder_gets_gradient_through_the_quantiser` is the one that fails when the
> straight-through path is wired wrong: the encoder's stem must receive a gradient and the
> codebook must receive none. The GPU test fits two-colour images for 600 steps and must beat
> the "predict the image's mean colour" baseline by 4 dB.
>
> (b) *Written: token accounting at LlamaGen and Janus-Pro shapes* (2 points). LlamaGen's
> text-to-image tokenizer works on 256x256 images with $f = 16$ and $K = 16{,}384$; Janus-Pro
> uses the same tokenizer on 384x384 images (24x24 codes, $K = 16{,}384$); its LLM has a 4,096-token
> context (Table 1 of [6]). For this module's tokenizer and for each of the two, compute with eq. 6: the tokens
> per image $T$, the bits per image, the compressed size in bytes, the raw 8-bit RGB size in
> bytes, the compression ratio, and the bits per pixel. Then say what fraction of Janus-Pro's
> context one image occupies. Round to two significant figures. **Deliverable:** a table with
> one row per tokenizer and one sentence.

**Notice.** Reconstruction PSNR is a *ceiling* on everything downstream: the AR model can
only ever produce images the decoder can draw. Look at the codebook-size table in §7: going
from 256 to 4,096 entries buys about 1.8 dB, and each doubling of $K$ adds one bit to every
one of the 256 tokens the LM must predict. LlamaGen chose 16,384 because its LM had hundreds of
millions of parameters to spend on the longer-tailed distribution; this module's 27M-parameter
LM gets 1,024, and the §7 bits-per-token table shows the LM is the bottleneck, not the codebook.
The GAN + LPIPS terms the real tokenizers add make reconstructions *look* sharper at the same
or slightly lower PSNR (a discriminator rewards plausible texture, not the right texture); that
is why FID, not PSNR, is how tokenizers are compared in papers.

---

## §3 One sequence: caption, start token, 256 image codes

**Background.** The generation sequence is $`[\, c_1 \dots c_L \,;\, \texttt{<|gen\textunderscore start|>} \,;\,
x_1 \dots x_T \,]`$: caption tokens, a special token that says "image follows", then the codes in
raster order. The loss is next-token cross-entropy on the image codes only,

```math
\mathcal{L}_{\text{gen}} = - \frac{1}{T} \sum_{k = 1}^{T} \log p_\theta\big( x_k \,\big|\, x_{< k},\, c \big),
\qquad (8)
```

where the state at `<|gen_start|>` predicts $x_1$ and the state at $x_k$ predicts $x_{k+1}$;
the caption is context, never a target. This is LlamaGen's text-conditional layout and Janus's
generation layout. Two mechanics need care. **Padding**: captions are right-padded to $L = 32$,
and padded slots must not be attended to; a decoder-only model does this with a key mask AND
the causal mask. **Positions**: text gets ordinary 1-D rotary positions; the 16x16 image block
gets 2-D positions so the model can learn "the token above me" as easily as "the token before
me". LlamaGen adds a 2-D RoPE to the image block [4]; this module reuses Module 2's M-RoPE
(Qwen2-VL's [19]), which splits the rotary pairs into $(t, h, w)$ sections and assigns

```math
\text{text } i \mapsto (i, i, i), \qquad
\texttt{<|gen\textunderscore start|>} \mapsto (L, L, L), \qquad
x_k \mapsto \big( L + 1,\; L + 1 + \lfloor k / g \rfloor,\; L + 1 + (k \bmod g) \big),
\qquad (9)
```

with $k$ the raster index from 0. Equal streams on text mean the M-RoPE equals the base
model's 1-D RoPE bit for bit, so the text path is the pretrained LM unchanged; on the image
block the height and width sections rotate by row and column. The attention mask for query
position $t$ and key position $j$, with $\kappa_j = 1$ on real keys and 0 on padding, is

```math
M_{tj} = [\, j \le t \,] \;\wedge\; \big( \kappa_j \,\vee\, [\, j = t \,] \big),
\qquad (10)
```

causal AND key-not-padding, with the diagonal always allowed (Figure 2).

![Figure 2](samples/fig_mask.png)

*Figure 2. Eq. 10 for a short sequence (3 real caption tokens, 3 padding slots, the start token,
4 codes). Left: the training forward; the padded keys' columns are masked for every query,
except that each padding query keeps its own diagonal cell (amber) so no softmax row is empty.
Right: a KV-cached decode step has one query (the last position) over all keys; the padded
columns stay masked.*

The understanding direction has its own layout,

```math
[\, \texttt{<|und\textunderscore start|>} \,;\, 64 \text{ image features} \,;\, \texttt{<|und\textunderscore end|>} \,;\, \text{caption} \,;\, \texttt{<|endoftext|>} \,],
```

with the loss on the caption (Module 2's layout, with different special tokens so the model can tell
"an image I must describe" from "an image I am drawing"); its image block gets the same 2-D
rule with the counter resuming at $1 + g$ afterwards.

**Spec.** `pack_text(lists, max_len, pad_id) → (ids, key_mask)`. `drop_text(ids, mask, drop,
no_text_id, pad_id)`: rows marked for classifier-free-guidance dropout become
`[<|no_text|>, pad, pad, …]` with only slot 0 unmasked. `gen_position_ids(L, grid, B) → (B, 3, T)`
is eq. 9 (the test compares it with Module 2's `get_mrope_position_ids` on an equivalent
sequence). `und_position_ids(n_image, und_grid, caption_len, B)`: start at $(0, 0, 0)$, image
token $k$ at $(1, 1 + \lfloor k / g \rfloor, 1 + k \bmod g)$, then the counter continues at $1 + g$.
`attention_mask(key_mask, n_query) → (B, 1, Tq, Tk)` bool is eq. 10; `n_query < Tk` is the
KV-cached decode step, whose queries are the last `n_query` positions.

> **Problem (layout): Captions, codes and the mask (2 + 1 points)**
>
> (a) Implement `pack_text`, `drop_text`, `gen_position_ids`, `und_position_ids` and
> `attention_mask` (2 points). **Deliverable:** code passing
> ```bash
> ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py -k "pack_and_drop or position_ids or attention_mask"
> ```
> `test_gen_position_ids_text_1d_and_image_2d` is exact against Module 2's function;
> `test_attention_mask_causal_padding_and_cached_queries` writes out the 4x4 mask of a
> `[T, T, F, T]` key mask and its one- and two-query decode versions.
>
> (b) *Written: positions and keys of one image* (1 point). A caption of 7 real tokens is
> padded to $L = 32$ and followed by the start token and $T = 256$ codes on a $g = 16$ grid.
> Give the $(t, h, w)$ ids of the code at raster index $k = 137$ (eq. 9), the number of keys the
> last code's query may attend to under eq. 10, and the number of keys a padding query at slot
> 20 may attend to. **Deliverable:** the three numbers with one line of working each.

**Notice.** The diagonal rule in `attention_mask` is not cosmetic. A padding query with
every key masked produces a row of $-\infty$ scores, `softmax` returns NaN, and the NaN
propagates through the residual stream into *real* tokens' gradients via the FFN's weight
updates. Letting a padding token attend to itself costs nothing (its output is never read)
and removes the failure. The second thing to notice is how little the "text" and "image"
parts differ from the LM's point of view: the only modality-specific pieces are the position
ids and which embedding table a token comes from. That is the whole argument for unified AR
models.

---

## §4 The unified model: one LM, two adaptors, two heads

**Background.** Janus [5] and Janus-Pro [6] start from a pretrained LLM (DeepSeek-LLM 1.3B in
Janus; 1.5B and 7B in Janus-Pro [20]) and add exactly four modules. For *generation*: a VQ
tokenizer (LlamaGen's, frozen), a "generation adaptor" (a two-layer MLP from the 8-dimensional
codebook vector into the LM) and a "generation head" (a two-layer MLP that predicts the next
code). For *understanding*: a semantic encoder (SigLIP-Large/16 at 384 px, frozen), an
"understanding adaptor" (a two-layer MLP) into the LM, and the LM's own text head. The LM is
shared. The paper's central claim is that the two directions want *different* encoders: a
pixel-reconstruction codebook is a poor input for answering questions about an image, and a
semantic encoder is a poor target for drawing one. Earlier unified models (Chameleon [9], Emu3
[10]) use one VQ tokenizer for both and pay for it in understanding benchmarks.

![Figure 3](samples/fig_pathways.png)

*Figure 3. The two visual pathways around one LM. Generation (top): a caption through the text
embedding table, image codes through a new 1,024 x 512 table, the shared blocks, a new
512 → 1,024 head; at inference the sampled code is fed back for 256 KV-cached steps and the
frozen VQ decoder draws the result. Understanding (bottom): the 64x64 image is upsampled to
224, encoded by Module 2's frozen ViT, merged 2x2 by a fresh `PatchMerger` into 64 LM tokens,
and the LM's own head writes the caption. Dashed boxes are frozen, blue are base-LM weights,
red are new.*

This module is that design at 64 pixels. The LM is the base TinyStories model (SAME: start from
a pretrained LLM; SIMPLIFIED: 22.7M parameters and a storybook vocabulary instead of
DeepSeek-LLM). The generation tokenizer is §2's. The understanding encoder is the ViT from
Module 2's released checkpoint, frozen (SAME: a frozen pretrained vision encoder; SIMPLIFIED:
trained from scratch on COCO captions in Module 2 rather than SigLIP), fed the 64x64 image
upsampled to 224 (its training resolution; the input is therefore blurry). The generation
adaptor is an embedding table over code ids (SIMPLIFIED: Janus runs an MLP on the 8-dimensional
codebook vector; with 8-dimensional codes a table over ids is strictly more expressive and
cheaper). The understanding adaptor is Module 2's `PatchMerger` (RMSNorm, 2x2 merge, two-layer
MLP), fresh. Everything except the two encoders trains in one stage with mixed batches
(SIMPLIFIED: Janus trains adaptors and head first with the LLM frozen, then everything, then
SFT with the understanding encoder unfrozen).

**Spec.** `UnifiedLM(lm, cfg)` owns `gen_embed`, `gen_head`, `vit` (frozen), `und_adaptor`,
and `mrope` built on the LM's rotary tables (constructor given). `_attention(attn, h, cos, sin,
mask, layer_cache)` is one base attention layer with external rotary tables and an optional
per-layer cache dict. `hidden(embeds, pos_ids, key_mask, cache)` runs the LM blocks with the
§3 mask, appending keys / values to `cache` when given, and returns `(ln_final(x), cache)`.
`gen_embeds(text_ids, codes)` concatenates text embeddings, the `<|gen_start|>` embedding and
code embeddings; `gen_logits` / `gen_loss` implement eq. 8. `encode_images` (given) runs the
frozen ViT; `und_embeds`, `und_logits`, `und_loss` implement the understanding direction;
`caption` decodes greedily with the cache. `build_unified(cfg, lm_state, vit_state)` (given)
assembles everything; `extend_vocab` from Module 2 appends the six specials.

> **Problem (unified_model): One LM, two adaptors, two heads (4 + 4 points)**
>
> (a) Implement `UnifiedLM._attention`, `UnifiedLM.hidden`, `UnifiedLM.gen_embeds`,
> `UnifiedLM.gen_logits`, `UnifiedLM.gen_loss`, `UnifiedLM.und_embeds`, `UnifiedLM.und_logits`,
> `UnifiedLM.und_loss` and `UnifiedLM.caption` (4 points). **Deliverable:** code passing
> ```bash
> ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py \
>     -k "gen_logits or text_path or kv_cache or understanding_path or generation_only"
> ```
> `test_text_path_matches_base_lm_bit_for_bit` feeds text through `hidden` with equal
> $(t, h, w)$ streams and demands equality with `TransformerLM.forward` to 1e-5: your forward
> pass *is* the base model's on text. `test_kv_cache_matches_full_forward` runs the prefix once
> and then one code at a time and compares with the teacher-forced logits to 1e-4.
> `test_gen_logits_shape_causality_and_text_dependence` checks each wire: a later code does not
> change earlier logits, the caption matters, padded caption slots do not, rows are
> independent. `test_understanding_path_shapes_loss_mask_and_frozen_vit` checks the caption
> loss ignores padding, the image matters, the ViT is frozen and the adaptor is not.
>
> (b) *Written: the Janus template's parameter bill* (2 points). Count the parameters the
> template adds to a text LM, ignoring biases and norms. (i) At this module's shapes: a
> $K \times d$ code embedding and a $d \times K$ generation head with $K = 1{,}024$, $d = 512$; six new
> rows in both the text embedding and the text head; a `PatchMerger` with $d_\text{vit} = 384$
> and a 2x2 merge (`fc1`: $4 d_\text{vit} \to 4 d_\text{vit}$, `fc2`: $4 d_\text{vit} \to d$). Give the
> total and its ratio to the 22.7M-parameter base LM. (ii) At Janus-Pro-7B's shapes
> ($d = 4{,}096$, $K = 16{,}384$, codebook dimension 8, SigLIP width 1,024): a generation adaptor
> MLP $8 \to d \to d$, a generation head MLP $d \to d \to K$, an understanding adaptor MLP
> $1{,}024 \to d \to d$. Give the total and its ratio to 7B. Round to two significant figures.
> **Deliverable:** the two totals with the terms listed.
>
> (c) *Written: why Janus decouples the encoders* (2 points). A reconstruction codebook must be
> (near-)invertible: the decoder has to recover every pixel from the codes. A semantic encoder
> is trained to be *invariant* to exactly the pixel detail reconstruction must keep. Using two
> measurements from §7, (i) the judge's main-noun recovery on real photos versus on their VQ
> round trips, and (ii) the understanding BLEU-1 of the shared LM through the ViT versus Module 2's
> own VLM on the same 64-pixel inputs, say what a single shared encoder would have to trade and
> which direction each number says pays for it. **Deliverable:** a two-to-four sentence response
> that quotes both measurements.

**Notice.** Count what the base LM had to learn to be reused here: nothing. The text path
is bit-identical, so every text behaviour of the pretrained model survives at step 0 of
unified training, and the new modality enters through two small tables. This is why the
Janus template is attractive for anyone who already has an LLM they trust: the modality
is an *addition*, not a retrain. The cost shows up in §7: the LM's capacity is now shared,
and on a 27M-parameter model the unified run's generation NLL is 0.16 bits/token *worse*
than the generation-only run's at fewer steps (7.54 vs 7.38), and its guided samples pass the
judge half as often (0.20 vs 0.35). Janus-Pro reports the opposite sign at 7B with far more
data; whether sharing helps or hurts is an empirical question of scale, and now you have the
apparatus to ask it.

---

## §5 Sampling: KV cache, classifier-free guidance on logits, top-k / top-p

**Background.** Generation is $T = 256$ steps of ordinary LM decoding with a KV cache: prefill
the caption and `<|gen_start|>`, then one code per step. Classifier-free guidance [7] for AR
models (LlamaGen [4], Janus [5]) trains with the caption replaced by a null token 10% of the
time, and at sampling time runs the conditional and unconditional sequences in one doubled
batch and extrapolates the *logits*:

```math
l = l_u + s\,(l_c - l_u)
\quad\Longleftrightarrow\quad
p_s(x) \;\propto\; p_c(x)^{\,s}\, p_u(x)^{\,1 - s},
\qquad (11)
```

a tempered likelihood ratio: larger $s$ pushes the sample toward codes that the caption makes
more likely than the prior does; too large and the distribution collapses onto a few
high-contrast codes. Janus samples at $s = 5$; LlamaGen's class-conditional FID is best near
$s = 2$ [4, 5]. Top-k and top-p [8] filtering are the LM's: with the probabilities sorted in
descending order, nucleus sampling keeps the smallest prefix whose mass reaches $p$,

```math
\mathcal{V}_p = \{\, x_{(1)}, \dots, x_{(m)} \,\}, \qquad
m = \min\Big\{ m : \sum_{i \le m} p_{(i)} \ge p \Big\},
\qquad (12)
```

so the most likely token is always kept.

**Spec.** `cfg_logits(cond, uncond, scale)` is eq. 11 (returns `cond` itself at `scale = 1`,
so no second sequence is built). `filter_logits(logits, top_k, top_p)` is eq. 12 after a top-k
cut (the argmax is always kept). `sample_from_logits` (greedy at `temperature <= 0`).
`generate_codes(model, text_ids, text_mask, cfg_scale, temperature, top_k, top_p, generator,
n_tokens)`: doubles the batch with `drop_text` when guided, prefills, decodes `n_tokens` codes
with the cache, feeds the *same* sampled code to both halves.

> **Problem (sampling): Raster decoding with guidance (2 + 2 points)**
>
> (a) Implement `cfg_logits`, `filter_logits`, `sample_from_logits` and `generate_codes`
> (2 points). **Deliverable:** code passing
> ```bash
> ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py -k "cfg_logits or generate_codes"
> ```
> `test_cfg_logits_and_filters` checks eq. 11 at $s = 3$, top-k = 2, top-p = 0.8 and 0.01 on a
> four-way distribution. `test_generate_codes_greedy_matches_teacher_forcing_and_cfg_doubles_the_batch`
> is exact: greedy cached decoding must reproduce the teacher-forced argmax of its own output,
> and the guided greedy sample must equal eq. 11 applied to two full teacher-forced passes.
>
> (b) *Written: what one image costs a 7B model to draw* (2 points). Janus-Pro-7B's LLM has 30
> layers, $d = 4{,}096$, 32 heads of 128 with no KV sharing, about 7B parameters, and draws a
> 576-token image after a prompt of about 64 tokens, in bf16 (2 bytes per number) on an
> accelerator with 3.35 TB/s of memory bandwidth and about 1 PFLOP/s of dense bf16 compute. Give (i) the
> KV-cache bytes per token and for the full 640-token sequence, (ii) the same with classifier-free
> guidance (doubled batch), (iii) the number of decode steps per image, (iv) a lower bound on the
> time per decode step from the weight bytes that must be read, and hence the time per image, and (v)
> the FLOPs per decode step for the doubled batch (2 FLOPs per parameter per token) and the time
> they would take if compute-bound. Then say in one sentence
> why guidance roughly doubles the FLOPs but barely changes the time at batch 1. Round to two
> significant figures. **Deliverable:** the five numbers with the formula used for each, plus the
> sentence.

**Notice.** In diffusion, CFG mixes two *vector fields* and the sample moves smoothly as
$s$ grows. In AR, CFG mixes two *categorical distributions* in log space, and the effect is
to sharpen: eq. 11 is the log of $p_c^{s} / p_u^{s - 1}$ up to normalisation, a tempered
likelihood ratio. At $s = 4$ on this model the samples become more saturated and more "about"
the caption, and the colour-template pass rate in §7 goes from 25% to 51%; the judge's noun
recovery moves 8% → 20%. Hold the two numbers together: guidance improves adherence and costs
diversity, same trade as Module 4, same knob a KL penalty turns in RL.

---

## §6 Evaluation: bits per token, a captioning judge, a colour check

**Background.** Three measurements, each with its own baseline. The generation NLL is reported
in bits per image token,

```math
\text{bits/token} = \frac{\mathcal{L}_{\text{gen}}}{\ln 2}, \qquad
\text{uniform} = \log_2 K = 10,
\qquad (13)
```

against a *unigram* baseline, the NLL of held-out codes under the Laplace-smoothed training
code frequencies,

```math
\mathcal{L}_{\text{unigram}} = - \frac{1}{N} \sum_{i = 1}^{N} \log \hat p\,(x_i), \qquad
\hat p\,(k) = \frac{n_k + 1}{\sum_j n_j + K},
\qquad (14)
```

which an AR model beats only by learning *where* codes go. Sample quality is read off a caption
of the sample written by Module 2's VLM, scored against the prompt, and every judge number is
reported next to a ceiling (the judge on the real photo) and a chance level (the judge on the
real photo scored against a shifted prompt), so that a model's score can be normalised,

```math
\tilde s = \frac{s - s_{\text{chance}}}{s_{\text{ceiling}} - s_{\text{chance}}} .
\qquad (15)
```

The third check is mechanical: for prompts of the form "a red bus", whether the circular-mean
hue of the saturated central pixels lies within 35° of the named colour.

**Spec.** `bits_per_token(nll_nats)` is eq. 13; `marginal_nll(train_codes, eval_codes, K)` is
eq. 14. `judge_scores(prompt, judge_caption)`: content-word precision (fraction of the prompt's
`content_words` that the judge's caption contains), BLEU-1 of the judge caption against the
prompt, the shared words, and `noun_match` (whether `main_noun(prompt)`, the first COCO-style
noun of the prompt, is among them). `colour_check(images, colour)`: whether the circular-mean
hue of the saturated central pixels lies within 35° of the named colour (white / black / gray
by brightness when the centre is unsaturated); `dominant_hue` and `sharpness` (mean absolute
Laplacian of luma) are given.

> **Problem (evaluation): Baselines before numbers (1 + 1 points)**
>
> (a) Implement `bits_per_token`, `marginal_nll`, `judge_scores` and `colour_check` (1 point).
> **Deliverable:** code passing
> ```bash
> ARIMG_IMPL=skeleton python -m pytest modules/14_arimg/test_arimg.py -k "bits_and_marginal or judge_scores or colour_check"
> ```
> `test_bits_and_marginal_baseline` checks eq. 14 on counts `[4, 2, 1, 1]`;
> `test_colour_check_and_sharpness` checks pure red, blue, grey and white tiles and the hue of
> red (0°) and blue (240°).
>
> (b) *Written: reading the judge table* (1 point). From §7: the judge recovers the main noun of
> the real photo in 0.377 of cases, of its VQ round trip in 0.253, and against a shifted prompt in
> 0.047; the `unified` model at $s = 4$ scores 0.203 and `gen_only` 0.353. Compute eq. 15 for both
> models against the real-photo ceiling and against the tokenizer ceiling. Then convert the
> conditional–unconditional NLL gaps of the two models (7.543 vs 7.564 and 7.384 vs 7.414 bits
> per token) into bits of caption information per 256-token image. Round to two significant
> figures. **Deliverable:** the four normalised scores and the two bit counts, with one sentence
> on what a normalised score above 1 means.

**Notice.** The judge is Module 2's VLM captioning the *sample* (upsampled from 64 to 224
pixels). It is an objective check nobody hand-picked, and it is weak in two known ways: its
own BLEU-1 is 0.62 on real 224-pixel photos and lower on upsampled 64-pixel ones, and it
only knows COCO nouns. So the §7 table reports it with a **ceiling** (the judge on the real
photo of each caption), a **chance** row (each sample scored against a shifted prompt), an
**unconditional** row (text dropped) and a **random-init** row. A model number is a
fraction of the ceiling minus chance, never an absolute. The same discipline applies to
LLM-as-judge evaluations of agents: without the ceiling and the chance row, "the judge said
yes 40% of the time" is uninterpretable.

---

## §7 Experiments

Everything reads Module 4's data (`data/imggen/coco64`; run
`python -m nano_everything.imggen.prepare` once if it is missing) and writes under
`data/arimg/`. Pick a GPU with `CUDA_VISIBLE_DEVICES`.

**The tokenizer**, 30k steps at batch 128, AdamW (0.9, 0.95), lr 2e-4 with 500 warm-up steps
and cosine decay to 2e-5, horizontal flips, bf16, eq. 3 with $\beta = 0.25$, EMA codebook with
$\gamma = 0.99$ and dead-code threshold 1.0; 6.2M parameters (3.1M encoder, 3.1M decoder):

```bash
# the three runs below shared one H200 and finished in 63 min (125–155 ms/step each while sharing)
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
| `tok256` | 256 x 8 | 25.04 | 0.819 | 1.000 | 246 |
| `tok1024` (released) | 1024 x 8 | 26.04 | 0.853 | 1.000 | 968 |
| `tok4096` | 4096 x 8 | 26.80 | 0.875 | 1.000 | 3785 |

Every codebook is fully used with a perplexity at 92–96% of its size. Each 4x enlargement of
the codebook buys about 0.8–1.0 dB. Eight val round trips of the released tokenizer:

![VQ round trips, tok1024 at 30k steps](samples/tokenizer_recon_1024.png)

*Figure 4. Eight validation round trips through the released 1,024-code tokenizer at 30k steps
(input left, round trip right, PSNR under each pair). Layout and colour survive; texture (fur, fabric, foliage)
is smoothed, as expected for a tokenizer trained without LPIPS or a discriminator.*

**The unified model.** `train` tokenizes the dataset once with the frozen tokenizer (plain
and flipped copies, about half a minute on an H200, cached under `data/arimg/tokens/`), loads the base LM and
Module 2's ViT, and trains with two batches per step: 128 generation sequences (caption,
dropped with p = 0.1, plus 256 codes) and 64 understanding sequences (image, caption with
eos). AdamW (0.9, 0.95), lr 3e-4, 500 warm-up steps, cosine to 3e-5, weight decay 0.05,
grad clip 1.0, bf16; a sample sheet and a checkpoint every `--save-every` steps (default 5,000;
the reference runs used 2,000). `--no-understanding`
trains the generation-only comparison.

```bash
# unified: 71 min for 30k steps (141 ms/step on a GPU shared with another job); gen_only: 32 min for 20k steps (50–95 ms/step)
nohup python -m nano_everything.arimg.train train --run unified --steps 30000 --save-every 2000 > $NANO_DATA/arimg/runs/unified/train.out &
nohup python -m nano_everything.arimg.train train --run gen_only --no-understanding --steps 20000 --save-every 2000 > $NANO_DATA/arimg/runs/gen_only/train.out &
python -m nano_everything.arimg.train eval --ckpt $NANO_DATA/arimg/runs/unified/ckpt.pt --tag unified
python -m nano_everything.arimg.train eval --ckpt $NANO_DATA/arimg/runs/gen_only/ckpt.pt --tag gen_only
cp $NANO_DATA/arimg/runs/unified/ckpt.pt $NANO_DATA/arimg/ckpt/unified.pt
cp $NANO_DATA/arimg/runs/gen_only/ckpt.pt $NANO_DATA/arimg/ckpt/gen_only.pt
```

What the curves should look like: the generation loss starts just above $\ln 1024 = 6.93$ nats
(10 bits; 10.3 at step 1, since the fresh head is not uniform), drops below the unigram baseline
(9.9 bits) within the first few hundred steps, and keeps falling slowly all the way to the end
(8.31 bits at 4k, 7.74 at 10k, 7.58 at 20k, 7.54 at 30k on the fixed val batch; the curve has
not flattened). The understanding loss falls fast in the first 2,000 steps
(the adaptor learning to read ViT features) and then tracks the caption entropy. The sample
sheets (one every 2k steps in the reference runs) are colour blobs at 4k–6k, layouts (sky /
ground, a central object) by 14k–16k, and occasionally recognisable large objects by 30k.

> **Problem (training): Train both directions and read the tables (3 points)**
>
> Train the tokenizer and the unified model (or your own skeleton once it passes everything),
> run `eval`, and write a paragraph on each of: the bits-per-token table against its three
> baselines (what does the gap to the unigram baseline measure? why is the unconditional NLL
> so close to the conditional one?); the judge table against its ceiling and chance rows at the
> three guidance scales; and what the understanding BLEU says about the shared LM compared with
> Module 2's own number *on the same 64-pixel inputs*. **Deliverable:** your
> `samples/metrics_*.json` from `eval` and the three paragraphs; the reference numbers below
> are what you should land near with the same recipe.

**Results from the reference runs** (full JSON in `modules/14_arimg/samples/`; three released
checkpoints: `tokenizer.pt` from run `tok1024`, `unified.pt` from run `unified`, 30k steps, both
directions, and `gen_only.pt` from run `gen_only`, 20k steps, generation only; all numbers on
held-out COCO val2017 at 64x64).

**Run `unified`.** The base TinyStories LM (4 layers, $d_\text{model}$ 512, 16 heads, $d_\text{ff}$ 1344)
with 6 specials appended, a 1024 x 512 code embedding, a 512 x 1024 generation head, Module
2's frozen ViT (10.8M parameters) and a fresh `PatchMerger`; 26.9M trainable parameters. Per
step: 128 generation sequences (32 caption + 1 + 256 code tokens, caption dropped with
p = 0.1, random flip chosen between the plain and flipped code grids) and 64 understanding
sequences (image → ViT → 64 tokens, caption of up to 40 tokens with eos). AdamW (0.9, 0.95),
lr 3e-4, 500 warm-up, cosine to 3e-5, weight decay 0.05, clip 1.0, bf16. 30,000 steps in 71
minutes on one H200 shared with another job (141 ms/step). Generation loss: 10.33 bits/token
at step 1, 8.5 at 1k, 7.74 at 10k, 7.58 at 20k, 7.54 at 30k on the fixed val batch; still
falling. Understanding loss: 6.4 → 2.7 nats within 1k steps, 2.1 at 10k, 1.8–1.9 at the end.

**Run `gen_only`.** Same, `--no-understanding` (no ViT, no adaptor; 23.8M trainable), 20,000
steps, 32 minutes (50 ms/step alone, 95 ms/step once the GPU became shared).

![samples at 30k](samples/samples_030000.png)

*Figure 5. The `unified` run's progress sheet at 30k steps: the same eight prompts, two samples
each, $s = 3$. The run directory holds one such sheet every 2k steps.*

**Bits per image token** (2,000 val images, teacher-forced, first caption of each image):

| Model | conditional | unconditional (`<\|no_text\|>`) |
|---|---|---|
| uniform over 1024 codes | 10.00 | 10.00 |
| unigram (train code frequencies) | 9.91 | 9.91 |
| random-init unified model | 10.45 | — |
| `unified`, step 10k / 20k / 30k (512-image val batch, training log) | 7.74 / 7.58 / 7.54 | — |
| `unified`, step 30k | **7.54** | 7.56 |
| `gen_only`, step 20k | **7.38** | 7.41 |
| `unified`, step 20k (matched steps, same val batch) | 7.58 | — |

Read it in two halves. The gap to the unigram baseline (9.9 → 7.5 bits, a quarter of the
information) is what the model learned about *where* codes go, i.e. spatial structure: the
unigram baseline is almost uniform because the tokenizer's codes are nearly uniformly used
(perplexity 963 of 1024 on these 2,000 images), so there is nothing to gain from frequencies
alone. The gap between the conditional and unconditional NLL (0.02 bits) is how much the
*caption* tells the model about the codes under teacher forcing, and it is tiny: given the 255
previous codes of an image, its caption adds almost nothing. That is the normal situation in
text-to-image AR models and the reason classifier-free guidance exists: the conditional signal
is small per token and has to be amplified at sampling time to shape the whole image.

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

![eval samples](samples/eval_samples.png)

*Figure 6. Twelve val captions with the real photo and `unified` samples at $s = 1, 2, 4$; the
judge's caption at $s = 4$ is printed under each row.*

**Colour templates** (`a <colour> <noun>`, 6 colours x 8 nouns x 4 seeds = 192 samples; pass
= the saturated central pixels' mean hue within 35° of the named colour, or an unsaturated
bright / dark centre for white / black):

| | unconditional | cfg 1 | cfg 2 | cfg 4 |
|---|---|---|---|---|
| `unified` colour check pass rate | 0.146 | 0.255 | 0.391 | **0.510** |
| `gen_only` colour check pass rate | 0.188 | 0.292 | 0.438 | **0.562** |

Guidance is what makes the model obey the colour word; at cfg 4 half the prompts pass
against a 15% base rate. The 6 x 8 grid at cfg 4 (rows: red, yellow, green, blue, white, black;
columns: bus, car, train, truck, umbrella, kite, boat, fire hydrant): reds, yellows and blues
are reliable, greens blend into grass, and the nouns are shapes at best.

![colour templates](samples/eval_templates.png)

*Figure 7. The colour-template grid of the `unified` model at $s = 4$.*

**Understanding** (1,000 val images, greedy captions, word-level corpus BLEU against the 5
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

Eight of the twelve understanding-path captions (reference in brackets) in
`samples/metrics_unified.json`:

- A living room with a couch, chair, and a fireplace. [A woman stands in the dining area at the table.]
- A herd of sheep standing on top of a lush green field. [A big burly grizzly bear is show with grass in the background.]
- A living room with a couch, chair, and television. [Bedroom scene with a bookcase, blue comforter and window.]
- A stop sign and a no parking sign on a street. [A stop sign is mounted upside-down on it's post.]
- A stuffed bear is sitting on a chair. [Three teddy bears, each a different color, snuggling together.]
- A man riding skis down a snow covered slope. [A woman posing for the camera standing on skis.]
- A kitchen with a refrigerator, microwave, and a stove. [A kitchen with a refrigerator, stove and oven with cabinets.]
- A young man in a baseball uniform throwing a ball. [A couple of baseball player standing on a field.]

**What it looks like.** `samples/eval_samples.png` (Figure 6) shows twelve val captions with
the real photo and samples at cfg 1 / 2 / 4, and the run directory's `samples_*.png` sheets
show the same eight prompts every 2k steps: colour fields at 2k, sky / ground layouts at
6k, central blobs with the right palette at 14k, and by 30k an occasional recognisable
object (pizzas and snow scenes work; animals are brown or black shapes; people are vertical
smears). The showcase (`samples/showcase.md`) scores 168 prompts: the judge recovers the main
noun for 17% of val captions at cfg 3 against a 35% real-photo ceiling and a 2% chance level,
and the colour check passes 46% of the template prompts.

**Notice.** Read the three tables as one experiment on sharing. The understanding direction
gains from the shared LM (0.610 vs 0.589 BLEU-1 on the same blurry inputs), the generation
direction loses to it (7.54 vs 7.38 bits per token, 0.203 vs 0.353 noun recovery), and both
signs are measured against the right baselines: a VLM on identical inputs, and a
generation-only run with the same recipe. The single-seed caveat applies to every number here;
the 0.16-bit gap is ten times the largest move of the val NLL between consecutive 2k-step
evaluations after step 20k (0.016 bits, and the curve is monotone), the
15-point judge gap is on 300 samples, and neither has been replicated with a second seed. The
honest frontier claim is Janus-Pro's, at 7B and with 72M synthetic images: there, decoupled
sharing does not cost generation quality. Here it does, and the apparatus to find the
crossover is one flag and a bigger `--steps`.

---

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
`--top-k`, `--top-p`, `--seed` (same seed, prompt and device give the same PNG; CPU and GPU
draw different samples from the same seed, so a CPU run of the commands below gives a different,
equally typical picture), `--frame-every`, `--ckpt` / `--tokenizer` to point at another run.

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

*Figure 8. "a red bus on a city street" from `unified.pt`, $s = 3$, seed 0: the 256 codes filling
in raster order, one frame per 4 tokens (the PDF shows the first frame).*

Eight of the first row's sixteen codes are code 886 (blue sky) and the picture is a red mass
over a grey road with sky above: colour and layout from the caption, no wheels, no windows,
no double deck. The judge reads it as "a red umbrella next to a car", which is the honest
verdict on a 64x64 AR sample from a 27M-parameter model. Run it with `--cfg 1` to see the
red disappear into a generic street scene, and with `--cfg 6` to see it saturate. The
generation-only checkpoint draws the same prompt better (§7 says why); same seed and
guidance, `--ckpt data/arimg/ckpt/gen_only.pt`:

```
generated 256 image tokens in 14.4s (cfg 3, temperature 1, top-k 0, top-p 1); 183 distinct codes; sharpness 0.085
first row of codes: [719, 205, 222, 769, 449, 449, 481, 769, 769, 769, 769, 481, 852, 481, 1018, 392]
judge (Module 2 VLM) says: "A red bus is parked in a parking lot."  shared content words ['red', 'bus']  precision 0.50
saved modules/14_arimg/samples/red_bus_gen_only_cfg3_s0.png and modules/14_arimg/samples/red_bus_gen_only_cfg3_s0.gif (raster-order fill, one frame per 4 tokens)
```

![the same prompt from gen_only.pt](samples/red_bus_gen_only_cfg3_s0.gif)

*Figure 9. The same prompt, seed and guidance from `gen_only.pt`.*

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
§7 has the BLEU against Module 2 on the same inputs.

```
tokenizer: data/arimg/ckpt/tokenizer.pt (step 30000, codebook 1024x8, f=4)
256 tokens, 193 distinct codes; PSNR 25.12 dB, SSIM 0.855
first row of codes: [321, 14, 493, 608, 988, 48, 302, 515, 418, 554, 559, 597, 231, 610, 48, 910]
saved modules/14_arimg/samples/recon_000000000285.png  (1.6s on cuda)
```

![VQ round trip of the bear](samples/recon_000000000285.png)

*Figure 10. The VQ round trip of COCO val image 285 (the bear) through the released tokenizer:
256 tokens, 193 distinct codes, 25.12 dB.*

Eight verified examples on held-out captions, selected by score rather than by eye:
`modules/14_arimg/make_showcase.py` generates one sample for each of 120 held-out COCO captions
and 48 colour-template prompts, captions every sample with Module 2's VLM, and keeps the
eight prompts (one per main noun) whose judge caption contains the prompt's main noun with
the highest content-word precision. Each tile shows the prompt (amber), the 256 tokens
filling in left to right, top to bottom (green), the judge's caption (grey) and the score.
`samples/showcase.md` lists the pass rate over all 168 prompts (main noun recovered for 20 of
120 val captions, 17%; real photos 42 of 120, 35%; shuffled prompts 3 of 120, 2%; colour check
22 of 48, 46%), the selection rule and the worst cases verbatim.

![eight verified text-to-image examples](samples/showcase_gallery.gif)

*Figure 11. The showcase gallery: eight held-out prompts the judge verified, each tile showing
the prompt, the raster fill, the judge's caption and the score (`samples/showcase.md`).*

---

## Appendix A: how this maps to the real system

Named systems: LlamaGen (Sun et al. 2024), Janus (Wu et al. 2024) and Janus-Pro (Chen et al.
2025), VQGAN (Esser et al. 2021), ViT-VQGAN (Yu et al. 2022), Chameleon (Meta 2024), Emu3 (BAAI
2024), VAR (Tian et al. 2024), Show-o, Transfusion, BAGEL. Verdicts: SAME = the mechanism
matches up to scale; SIMPLIFIED = same mechanism, a real-system detail dropped (what the real
one is); OMITTED = the real system has a component with no counterpart here (why).

| Component | This module (`arimg/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Data | 64x64 COCO, 118k images, 590k captions | LlamaGen: ImageNet 256² for class-conditional; text-to-image on a 50M LAION-COCO subset at 256², then 10M internal aesthetic images at 512²; Janus-Pro: 72M synthetic aesthetic samples plus real data at 384² | SIMPLIFIED (scale and resolution) |
| Tokenizer architecture | conv encoder–decoder, $f = 4$, ResBlocks, no attention (§2) | VQGAN's `model.py` in `taming` (ResBlocks + mid attention, $f = 16$); LlamaGen's `vq_model.py` (same family, $f = 8$ and 16, 70–72M params); ViT-VQGAN: ViT encoder / decoder | SIMPLIFIED (no bottleneck attention; $f = 4$ for 64²) |
| Codebook | 1,024 x 8, l2-normalised codes, EMA updates, dead-code reset (§1) | LlamaGen: 16,384 x 8, l2-normalised, *gradient* codebook loss with $\beta = 0.25$, usage 97%; ViT-VQGAN: 8,192 x 32 factorised + l2; EnCodec / Module 11: EMA + reset | SAME (low dimension + l2); SIMPLIFIED (EMA instead of gradient updates, 1,024 instead of 16,384) |
| Tokenizer losses | eq. 7 + 0.25 commit (§2) | VQGAN / LlamaGen: pixel loss (L1 in VQGAN, L2 in LlamaGen) + LPIPS + adversarial (PatchGAN, hinge loss; VQGAN's adaptive weight, LlamaGen's fixed 0.5 from step 20k) + commit | SIMPLIFIED (no LPIPS, no GAN: reconstructions are smooth where the real ones are sharp) |
| Sequence layout | `[caption ; <|gen_start|> ; 256 codes]`, raster order, loss on codes (§3) | LlamaGen: text embeddings as prefill, then codes; Janus: begin-of-image token + 576 codes; Chameleon / Emu3: image codes interleaved with text as one vocabulary | SAME |
| Image positions | M-RoPE sections, image codes at $(L + 1, L + 1 + r, L + 1 + c)$ (§3) | LlamaGen: 2-D RoPE on the image block (`models/gpt.py`, `precompute_freqs_cis_2d`); Janus: the LLM's 1-D RoPE over the flattened codes | SAME (LlamaGen's 2-D effect; implementation shared with Module 2's Qwen2-VL layout) |
| Language model | base TinyStories Transformer, 4 layers, $d$ 512, 22.7M parameters with embeddings, pretrained on text, vocabulary extended by 6 specials (§4) | Janus: DeepSeek-LLM 1.3B; Janus-Pro: 1.5B (24 layers, $d$ 2,048) and 7B (30 layers, $d$ 4,096); LlamaGen: Llama-style 111M–3.1B from scratch | SIMPLIFIED (300x smaller, storybook vocabulary) |
| Generation adaptor / head | embedding table over code ids; separate linear `gen_head` (§4) | Janus `gen_aligner` (two-layer MLP $8 \to d \to d$ on the codebook vectors) + `gen_head` (MLP $d \to d \to 16{,}384$); LlamaGen: embedding table + linear head over codes | SIMPLIFIED (table instead of MLP on codebook vectors, which is equivalent for 8-dim codes; linear head) |
| Understanding encoder + adaptor | Module 2's ViT (frozen, 384-d, 6 layers), 64 merged tokens via `PatchMerger` (§4) | Janus: SigLIP-Large/16 at 384², frozen in stages I–II; `aligner` = two-layer MLP $1{,}024 \to d \to d$; stage III fine-tunes everything except the generation encoder, so the understanding encoder is unfrozen there | SAME (template); SIMPLIFIED (a from-scratch COCO ViT fed upsampled 64-px images) |
| Decoupled encoders | yes: VQ for generation, ViT for understanding, one LM (§4) | Janus / Janus-Pro: the defining choice; Chameleon, Emu3, Show-o: one tokenizer for both | SAME |
| Objective | next-token CE on codes (gen) and on caption tokens (und), summed with weight 1 (§4) | Janus: the same two CE terms with no task weights; data ratios understanding : text : generation of 1 : 0 : 1 → 2 : 3 : 5 → 7 : 3 : 10 across the stages (Janus-Pro changes stage III to 5 : 1 : 4) | SAME |
| Training recipe | one stage, everything but the two encoders trainable, 30k steps (§7) | Janus: stage I adaptors + head only (LLM frozen); stage II unified pretraining; stage III SFT; Janus-Pro lengthens stage I and drops ImageNet from stage II | SIMPLIFIED (single stage) |
| Classifier-free guidance | null caption with p = 0.1, eq. 11 on logits, doubled batch (§5) | LlamaGen: conditional dropout 0.1, $s \approx 2$ best FID on class-conditional; Janus: default $s = 5$ | SAME |
| Sampling | KV-cached raster decode, temperature, top-k / top-p (§5) | LlamaGen `generate.py`: KV cache, temperature 1, top-k 2,000 (class-conditional) or 1,000 (text-to-image) with top-p 1 in its sample scripts; Janus `generation_inference.py`: KV cache, temperature 1, plain multinomial with no top-k, `cfg_weight` 5 | SAME |
| Evaluation | bits/token with unigram + uniform + random-init baselines; Module 2 VLM as a captioning judge with ceiling / chance rows; colour templates; sharpness (§6) | FID / IS on ImageNet 256 (LlamaGen); GenEval and DPG-Bench (Janus-Pro); MMBench / POPE / GQA for understanding | SIMPLIFIED (no FID, no Inception network; the judge is a 6-layer COCO VLM) |
| Next-scale prediction | none; raster order (§3, §5) | VAR: a multi-scale residual-VQ tokenizer (1x1 → 2x2 → … → 16x16 residual code maps) and an AR Transformer that predicts the *whole next scale* per step with block-causal attention, 10 steps instead of 256; Infinity: the same with bitwise codes | OMITTED (a different factorisation of the same tokens and a different tokenizer; raster order is what LlamaGen and Janus-Pro use) |
| Unified models with a diffusion image path | none | BAGEL: Mixture-of-Transformers, AR text + rectified-flow image latents; Show-o: one Transformer, AR text + masked discrete diffusion on image tokens; Transfusion | OMITTED (Module 4's objective inside Module 14's layout; Janus-Pro keeps the pure AR path) |
| Resolution / aspect | 64x64 only | Janus-Pro 384², LlamaGen 512², Emu3 variable aspect ratios via end-of-line tokens | OMITTED (compute) |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 | van den Oord et al. 2017 [1] (VQ-VAE, EMA in Appendix A.1); Yu et al. 2022 [3] (factorised, l2-normalised codes); LlamaGen [4] §2.2 (method), §3.1 and Table 2 (codebook ablations) and `tokenizer/tokenizer_image/vq_model.py` (`VectorQuantizer`, `l2_norm`) |
| §2 | Esser et al. 2021 [2] (VQGAN: the conv encoder–decoder, PatchGAN and LPIPS terms); LlamaGen [4] §2.2 and §3.1 for the $f = 8$ / 16 tokenizers |
| §3–§4 | Janus [5] §3 and Janus-Pro [6] §2; the `Janus` repository (`janus/models/modeling_vlm.py`: `gen_aligner`, `gen_head`, `aligner`); LlamaGen `autoregressive/models/gpt.py` (`precompute_freqs_cis_2d`) |
| §5 | Ho & Salimans [7]; LlamaGen `generate.py` and Janus `generation_inference.py` (the doubled batch and `cfg_weight`); Holtzman et al. [8] |
| §6 | Module 2 (`modules/02_vlm/README.md`) for the judge and `corpus_bleu`; GenEval [16] for object / colour / count checks at scale |

## Appendix B: extensions

- **Perceptual and adversarial losses.** VQGAN and LlamaGen train the tokenizer with
  L2 + LPIPS + GAN: LPIPS [24] (a VGG feature distance) and a PatchGAN discriminator (hinge
  loss, VQGAN's adaptive weight $`\lambda = \|\nabla \mathcal{L}_{\text{rec}}\| / \|\nabla \mathcal{L}_{\text{GAN}}\|`$
  on the decoder's last layer) are what make reconstructions sharp at the same PSNR. LPIPS
  needs pretrained VGG weights, which this project does not use; Module 2's ViT features would
  be an in-repo substitute, and the discriminator is forty lines. Both are the obvious first
  extension.
- **Large codebooks and the LM that can use them.** LlamaGen's 16,384 codes give 14 bits
  per token; this module's 27M-parameter LM already fails to use the 10 bits it has (§7).
  Scaling the LM is the lever, not the codebook.
- **Next-scale prediction (VAR [11], Infinity [12]).** Instead of 256 raster steps, predict a
  1x1, then 2x2, then 4x4 … residual code map, each scale in parallel. Fewer steps, better FID,
  and a different tokenizer (multi-scale RVQ, Module 11's residual idea on a spatial pyramid).
- **Unified models with a diffusion generation path.** BAGEL [14], Transfusion [15] and
  Show-o [13] keep AR text but generate images by denoising inside the same Transformer
  (Module 4's objective on Module 14's layout). Janus-Pro's authors argue the AR path is
  simpler to scale; the field has not settled.
- **Multi-stage training and SFT.** Janus's three stages and its instruction-tuned stage III
  are what make it a usable assistant; here a single pretraining stage is the whole story.
- **Scored evaluation at scale.** GenEval [16] replaces the captioning judge with an object
  detector and a colour classifier; the colour-template check of §6 is its smallest case.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 vq | 3 | 3 (b, c) | 6 |
| §2 tokenizer | 2 | 2 (b) | 4 |
| §3 layout | 2 | 1 (b) | 3 |
| §4 unified_model | 4 | 4 (b, c) | 8 |
| §5 sampling | 2 | 2 (b) | 4 |
| §6 evaluation | 1 | 1 (b) | 2 |
| §7 training | 3 | | 3 |
| **Total** | **17** | **13** | **30** |

Code points are earned by the `-k` groups passing with `ARIMG_IMPL=skeleton`; written points
by matching Appendix D within rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (vq) part (b): the straight-through estimator and the EMA fixed point</summary>

(i) Write $`\mathcal{L} = \mathcal{L}_{\text{rec}}(\text{dec}(q_{\text{st}}), x) + \beta \| z_n - \mathrm{sg}(q) \|^2`$.
From eq. 2, $q_{\text{st}} = z_n + \mathrm{sg}(q - z_n)$ has value $q$ and Jacobian
$\partial q_{\text{st}} / \partial z_n = I$ (the stop-gradient term is a constant for autograd),
so the chain rule gives $\partial \mathcal{L}_{\text{rec}} / \partial z_n = \partial \mathcal{L}_{\text{rec}} / \partial q$,
the decoder's gradient evaluated at the codebook entry, copied onto the encoder output. The
commitment term is $`\beta \| z_n - \mathrm{sg}(q) \|^2`$ with $q$ held constant, so its gradient
is $2 \beta (z_n - q)$: a pull of $z_n$ toward its entry. The codebook enters only through
$\mathrm{sg}(\cdot)$ in both terms (in $q_{\text{st}}$ as $\mathrm{sg}(q - z_n)$, in the
commitment loss as $\mathrm{sg}(q)$), so $\partial \mathcal{L} / \partial E = 0$: the codebook
receives no gradient, which is what `test_tokenizer_encoder_gets_gradient_through_the_quantiser`
checks when it requires `codebook.grad is None`.

(ii) For entry $k$ with assigned vectors $`\{ z_{n,i} : k_i = k \}`$,
$`\partial / \partial e_k \sum_i \| z_{n,i} - e_k \|^2 = -2 \sum_i (z_{n,i} - e_k) = 0`$ gives
$e_k^* = \frac{1}{n_k} \sum_{i : k_i = k} z_{n,i}$, the mean of the assigned vectors (k-means'
centroid step). Eq. 4 keeps $N_k$ and $m_k$ as exponential moving averages of $n_k$ and of
$\sum_i z_{n,i}$ over batches; their ratio $m_k / N_k$ is the ratio of two EMAs with the same
decay, i.e. the assigned-vector mean with batch weights $(1 - \gamma)\gamma^{\text{age}}$, which sum
to 1 and whose effective window $\sum_{\text{age}} \gamma^{\text{age}} = 1 / (1 - \gamma)$ is 100
batches at $\gamma = 0.99$. Normalising the ratio puts the result
back on the sphere, where eq. 1 needs it. The EMA therefore tracks the minimiser of the
gradient-codebook loss without a learning rate, and the Laplace smoothing of $N_k$ keeps the
division finite for an entry that has just been reset.

</details>

<details><summary>Problem (vq) part (c): effective bits</summary>

$\log_2$ of the perplexity, two significant figures:

| codebook | nominal bits | perplexity | effective bits | fraction |
|---|---|---|---|---|
| 256 | 8 | 246 | $\log_2 246 = 7.9$ | 0.99 |
| 1,024 | 10 | 968 | $\log_2 968 = 9.9$ | 0.99 |
| 4,096 | 12 | 3,785 | $\log_2 3785 = 11.9$ | 0.99 |
| 1,024 at 31% usage | 10 | $\le 0.31 \cdot 1024 = 317$ | $\le \log_2 317 = 8.3$ | $\le 0.83$ |

Perplexity is at most the number of entries ever used, so 31% usage caps the collapsed
codebook at 8.3 effective bits, and its actual perplexity (not recorded) was lower still; the
released tokenizers carry 99% of their nominal bits.

</details>

<details><summary>Problem (tokenizer) part (b): token accounting at LlamaGen and Janus-Pro shapes</summary>

Eq. 6 with 8-bit RGB (24 bits per pixel):

| tokenizer | $H$ | $f$ | $T = (H/f)^2$ | $\log_2 K$ | bits / image | bytes | raw bytes $3 H^2$ | compression | bits / pixel |
|---|---|---|---|---|---|---|---|---|---|
| this module | 64 | 4 | $16^2 = 256$ | 10 | 2,560 | 320 | 12,288 | 38 | 0.63 |
| LlamaGen T2I | 256 | 16 | $16^2 = 256$ | 14 | 3,584 | 448 | 196,608 | 440 | 0.055 |
| Janus-Pro | 384 | 16 | $24^2 = 576$ | 14 | 8,064 | 1,008 | 442,368 | 440 | 0.055 |

The compression ratio depends only on $f$ and $K$ ($24 f^2 / \log_2 K$: $24 \cdot 16 / 10 = 38.4$;
$24 \cdot 256 / 14 = 438.9$), so LlamaGen and Janus-Pro share it and Janus-Pro simply emits 2.25x
more tokens for 2.25x more pixels. One Janus-Pro image is $576 / 4096 = 0.14$ of the LLM's
context (0.16 with a 64-token prompt), which is why unified models budget context by images,
not by words.

</details>

<details><summary>Problem (layout) part (b): positions and keys of one image</summary>

Code $k = 137$ sits in row $\lfloor 137 / 16 \rfloor = 8$, column $137 \bmod 16 = 9$, so eq. 9
gives $(L + 1, L + 1 + 8, L + 1 + 9) = (33, 41, 42)$. The last code is at position
$L + 1 + 255 = 288$; under eq. 10 it may attend to every earlier or equal position whose key is
real: 7 caption tokens + the start token + 256 codes (itself included) $= 264$ keys, the 25
padding slots being masked. A padding query at slot 20 sees the 7 real caption keys before it
plus itself through the diagonal exception: 8 keys; without the exception it would see none and
its softmax row would be NaN.

</details>

<details><summary>Problem (unified_model) part (b): the Janus template's parameter bill</summary>

(i) This module ($K = 1024$, $d = 512$, $d_\text{vit} = 384$): code embedding $1024 \cdot 512 = 524{,}288$;
generation head $512 \cdot 1024 = 524{,}288$; six new rows in the text embedding and six in the
text head, $2 \cdot 6 \cdot 512 = 6{,}144$; `PatchMerger` `fc1` $1536 \cdot 1536 = 2{,}359{,}296$ and
`fc2` $1536 \cdot 512 = 786{,}432$ (plus a 384-wide RMSNorm, ignored). Total
$524{,}288 + 524{,}288 + 6{,}144 + 2{,}359{,}296 + 786{,}432 = 4{,}200{,}448 \approx 4.2\text{M}$, which is
$4.2 / 22.7 = 0.19$ of the base LM (the trainable total of the `unified` run, 26.9M, is the
22.7M LM plus these 4.2M; the frozen ViT's 10.8M are not counted). Two thirds of the bill is the
understanding adaptor, because the merge quadruples the width before the MLP.

(ii) Janus-Pro-7B ($d = 4096$, $K = 16{,}384$): generation adaptor $8 \cdot 4096 + 4096^2 = 32{,}768 + 16{,}777{,}216 = 1.68 \times 10^{7}$;
generation head $4096^2 + 4096 \cdot 16{,}384 = 16{,}777{,}216 + 67{,}108{,}864 = 8.39 \times 10^{7}$;
understanding adaptor $1024 \cdot 4096 + 4096^2 = 4{,}194{,}304 + 16{,}777{,}216 = 2.10 \times 10^{7}$.
Total $1.22 \times 10^{8} \approx 120\text{M}$, i.e. $0.017$ of 7B. The template adds under 2% to a
7B model and 19% to a 23M one, and in both cases the biggest term is the one that touches the
image vocabulary (the head at 7B, the merger here). The Janus code embedding itself is the
16,384 x 8 codebook (131k numbers), negligible.

</details>

<details><summary>Problem (unified_model) part (c): why Janus decouples the encoders</summary>

A single shared encoder would have to produce codes from which the decoder can rebuild every
pixel *and* from which the LM can read the object; the first demands that the representation
keep high-frequency detail, the second that it discard it. The module measures both sides. On
the generation side the pixel codebook already costs semantics: the judge recovers the main
noun of a real photo in 0.377 of cases but of its VQ round trip in only 0.253, a third of the
judge-readable content lost to a tokenizer with 26 dB PSNR, so feeding VQ codes to the
understanding path would start from that ceiling. On the understanding side the semantic
encoder loses nothing: the shared LM behind the frozen ViT reaches 0.610 BLEU-1 against Module
2's 0.589 on the same 64-pixel inputs. A shared encoder would therefore have to trade
reconstruction fidelity (hurting every generated pixel) against semantic invariance (hurting
every answer), which is the conflict Janus removes by giving each direction its own encoder.

</details>

<details><summary>Problem (sampling) part (b): what one image costs a 7B model to draw</summary>

(i) KV cache per token per layer $= 2 H d_h = 2 \cdot 32 \cdot 128 = 8192$ numbers, over 30 layers
$245{,}760$ numbers, $\times 2$ bytes $= 491{,}520 \approx 4.9 \times 10^{5}$ B (480 KiB). For 640
tokens: $491{,}520 \cdot 640 = 3.1 \times 10^{8}$ B (310 MB). (ii) With CFG the batch is two rows:
$6.3 \times 10^{8}$ B (630 MB). (iii) 576 decode steps, one per image token, after one prefill of
the 64-token prompt and the start token. (iv) Every step reads the weights once: $7 \times 10^{9}
\cdot 2$ B $= 14$ GB, $14 / 3.35 \times 10^{3} = 4.2$ ms, plus the cache (at most 0.63 GB, 0.19 ms), so
about 4.4 ms per step and $576 \cdot 4.4 = 2.5$ s per image at batch 1. (v) FLOPs per step for
two rows: $2 \cdot 7 \times 10^{9} \cdot 2 = 2.8 \times 10^{10}$, which is $0.028$ ms at 1 PFLOP/s;
over 576 steps $1.6 \times 10^{13}$ FLOPs, 16 ms if compute-bound against 2.5 s of memory time.
Guidance doubles the FLOPs and the cache reads but not the weight reads, and at batch 1 the
weight reads are 95% of the step, so the doubled batch costs a few percent more time (0.1 ms
more cache traffic on a 4.2 ms step); the same
arithmetic says the step is 150x short of compute-bound, which is why serving stacks batch
dozens of images per step.

</details>

<details><summary>Problem (evaluation) part (b): reading the judge table</summary>

Eq. 15 against the real-photo ceiling: `unified` $(0.203 - 0.047) / (0.377 - 0.047) = 0.156 / 0.330 = 0.47$;
`gen_only` $(0.353 - 0.047) / 0.330 = 0.306 / 0.330 = 0.93$. Against the tokenizer ceiling
(0.253): `unified` $0.156 / 0.206 = 0.76$; `gen_only` $0.306 / 0.206 = 1.5$. A normalised score
above 1 means the judge recognises the main noun in the model's guided samples *more* often
than in VQ round trips of real photos: guidance at $s = 4$ produces stereotyped, high-contrast
versions of COCO scenes that a COCO-trained judge finds easier to read than blurry real ones,
which is a statement about the judge as much as about the samples. Caption information under
teacher forcing: `unified` $(7.564 - 7.543) \cdot 256 = 0.021 \cdot 256 = 5.4$ bits per image
(5.3 from the unrounded values in `metrics_unified.json`); `gen_only`
$(7.414 - 7.384) \cdot 256 = 0.030 \cdot 256 = 7.7$ bits per image (7.8 unrounded), out of about 1,900
bits the models spend per image; the caption is worth a handful of bits once the previous codes
are known, which is why eq. 11 has to amplify it.

</details>

## References

1. A. van den Oord, O. Vinyals, K. Kavukcuoglu. *Neural Discrete Representation Learning.* NeurIPS 2017. https://arxiv.org/abs/1711.00937
2. P. Esser, R. Rombach, B. Ommer. *Taming Transformers for High-Resolution Image Synthesis.* CVPR 2021. https://arxiv.org/abs/2012.09841
3. J. Yu, X. Li, J. Y. Koh, H. Zhang, R. Pang, J. Qin, A. Ku, Y. Xu, J. Baldridge, Y. Wu. *Vector-quantized Image Modeling with Improved VQGAN.* ICLR 2022. https://arxiv.org/abs/2110.04627
4. P. Sun, Y. Jiang, S. Chen, S. Zhang, B. Peng, P. Luo, Z. Yuan. *Autoregressive Model Beats Diffusion: Llama for Scalable Image Generation.* arXiv:2406.06525, 2024. https://arxiv.org/abs/2406.06525
5. C. Wu et al. *Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation.* arXiv:2410.13848, 2024. https://arxiv.org/abs/2410.13848
6. X. Chen et al. *Janus-Pro: Unified Multimodal Understanding and Generation with Data and Model Scaling.* arXiv:2501.17811, 2025. https://arxiv.org/abs/2501.17811
7. J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance.* arXiv:2207.12598, 2022 (NeurIPS 2021 workshop). https://arxiv.org/abs/2207.12598
8. A. Holtzman, J. Buys, L. Du, M. Forbes, Y. Choi. *The Curious Case of Neural Text Degeneration.* ICLR 2020. https://arxiv.org/abs/1904.09751
9. Chameleon Team. *Chameleon: Mixed-Modal Early-Fusion Foundation Models.* arXiv:2405.09818, 2024. https://arxiv.org/abs/2405.09818
10. X. Wang et al. *Emu3: Next-Token Prediction is All You Need.* arXiv:2409.18869, 2024. https://arxiv.org/abs/2409.18869
11. K. Tian, Y. Jiang, Z. Yuan, B. Peng, L. Wang. *Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction.* NeurIPS 2024. https://arxiv.org/abs/2404.02905
12. J. Han et al. *Infinity: Scaling Bitwise AutoRegressive Modeling for High-Resolution Image Synthesis.* arXiv:2412.04431, 2024. https://arxiv.org/abs/2412.04431
13. J. Xie et al. *Show-o: One Single Transformer to Unify Multimodal Understanding and Generation.* ICLR 2025. https://arxiv.org/abs/2408.12528
14. C. Deng et al. *Emerging Properties in Unified Multimodal Pretraining* (BAGEL). arXiv:2505.14683, 2025. https://arxiv.org/abs/2505.14683
15. C. Zhou et al. *Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model.* arXiv:2408.11039, 2024. https://arxiv.org/abs/2408.11039
16. D. Ghosh, H. Hajishirzi, L. Schmidt. *GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment.* NeurIPS 2023. https://arxiv.org/abs/2310.11513
17. A. Razavi, A. van den Oord, O. Vinyals. *Generating Diverse High-Fidelity Images with VQ-VAE-2.* NeurIPS 2019. https://arxiv.org/abs/1906.00446
18. A. Défossez, J. Copet, G. Synnaeve, Y. Adi. *High Fidelity Neural Audio Compression* (EnCodec). arXiv:2210.13438, 2022. https://arxiv.org/abs/2210.13438
19. P. Wang et al. *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution.* arXiv:2409.12191, 2024. https://arxiv.org/abs/2409.12191
20. DeepSeek-AI. *DeepSeek LLM: Scaling Open-Source Language Models with Longtermism.* arXiv:2401.02954, 2024. https://arxiv.org/abs/2401.02954
21. A. Ramesh et al. *Zero-Shot Text-to-Image Generation* (DALL·E). ICML 2021. https://arxiv.org/abs/2102.12092
22. J. Yu et al. *Scaling Autoregressive Models for Content-Rich Text-to-Image Generation* (Parti). arXiv:2206.10789, 2022. https://arxiv.org/abs/2206.10789
23. Y. Bengio, N. Léonard, A. Courville. *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.* arXiv:1308.3432, 2013. https://arxiv.org/abs/1308.3432
24. R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (LPIPS). CVPR 2018. https://arxiv.org/abs/1801.03924
