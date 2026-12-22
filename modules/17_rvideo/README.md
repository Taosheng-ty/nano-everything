# Module 17: Real Video — Text + Image → Video in the Latent Space of a 3-D Causal VAE

*Part of [nano-everything](../../README.md), module 17. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1) and
Module 5's video DiT (`modules/05_video/README.md`), which this module imports unchanged.*

Module 5 built a complete video diffusion transformer (spacetime patches, interleaved 3-D RoPE,
QK-norm, adaLN-Zero, flow matching, first-frame conditioning through a mask channel, text CFG,
Euler/Heun with clean-frame reset) and diffused 32×32 Moving-MNIST *pixels* with it, because
pixels have exact oracles. Its Appendix A marks exactly one row SIMPLIFIED on the model side:
"pixels instead of a 3-D causal VAE latent". This module closes that row. You keep Module 5's
`VideoDiT` untouched (imported, not copied), build the two things every production video model
wraps around it, a **3-D causal VAE** of the Wan 2.1 / CogVideoX / HunyuanVideo design [4, 5, 6]
and a **real dataset** (UCF-101 [1], 101 human actions, 13,320 clips), and put the DiT to work on
`(9, 8, 16, 16)` latents instead of pixels. Because real video is stochastic there is no exact
oracle any more, so the second half of the module is about measuring honestly: an in-repo action
classifier as a judge, an FVD-style Fréchet distance you can trust only within one table,
continuation PSNR against two dumb baselines, and a motion statistic that exposes a model that
copies its first frame. Budget: one day of implementation, about 3.5 GPU-hours of training on
one H200 (VAE 1.1 h, judge 0.4 h, DiT 1.5 h, encode + evaluation + showcase 0.5 h; add 1.3 h for the
optional wider DiT and 4.5 h for the scale-up reported in §7).

At this scale the samples are blurry 64×64 clips, not footage. What you should expect, and what
the released checkpoints deliver, is coherent motion of the right kind (a figure that keeps
swinging the racket, water that keeps moving, a drummer whose arms move) that a judge trained on
the real clips recognises well above chance. The goal is the mechanism and the measurement, not
quality parity with a 14B model.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Data](#1-data-ucf-101-clips-and-template-captions) ·
[§2 A 3-D causal VAE](#2-a-3-d-causal-vae) ·
[§3 The VAE objective](#3-the-vae-objective) ·
[§4 The latent DiT](#4-the-latent-dit) ·
[§5 The judge](#5-the-judge) ·
[§6 Evaluation with baselines](#6-evaluation-with-baselines) ·
[§7 Training and experiments](#7-training-and-experiments) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- build a 3-D causal convolutional VAE whose latent frame 0 is provably a function of pixel frame 0
  alone, and test causality with perturbations instead of trusting a diagram;
- do the compression accounting of a video VAE (temporal and spatial strides, channels, the
  first-frame special case) at this module's shapes and at Wan 2.1's, and turn it into a DiT token count;
- train a VAE without LPIPS or a GAN, read its PSNR / SSIM against the non-learned codec at the same
  compression, and derive the KL term you are weighting;
- move a flow-matching DiT from pixels to normalised latents by changing one config and removing
  the pixel clamp, and count what the move costs in FLOPs against measured wall-clock;
- evaluate a stochastic generator with baselines (repeat-first-frame, random same-class clip, the
  real-vs-real Fréchet floor) and a judge whose own error you have measured first.

**Budget.** Points are coding + written; hours assume you have done Modules 0 and 5.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Data | 1 + 1 | 1 | CPU |
| §2 Causal VAE | 4 + 3 | 3 | CPU |
| §3 VAE objective | 2 + 2 | 1 | CPU |
| §4 Latent DiT | 3 + 2 | 2 | CPU |
| §5 Judge | 1 + 1 | 1 | CPU |
| §6 Evaluation | 1 + 2 | 1 | CPU |
| §7 Training | 2 | 2 + waiting | ≈ 3.5 GPU-hours (one H200); + 4.5 h for the scale-up |
| **Total** | **14 + 11 = 25** | ~11 | |

---

## 0. Why a researcher should build this

Every video model since Stable Video Diffusion [7] runs its diffusion model in the latent space of
a VAE, and since CogVideoX [5] that VAE is a *causal* 3-D one. Three facts about such a model are
easier to learn by building it than by reading about it: how much a 4× / 8× / 16-channel VAE
actually compresses once the first frame is kept alone; why causality in the encoder is what makes
image-to-video a one-line change on top of text-to-video; and why nothing in a latent-space
training loss tells you whether the pixels are any good. The table lists where each idea shows up
again.

| Idea | Where else it shows up |
|---|---|
| Latent diffusion: a VAE compresses 405k pixel values into 18k latent values before the DiT sees them [3] | Stable Diffusion → SD3 / FLUX, every video model, audio latent diffusion |
| **Causal** 3-D convolutions and a per-position norm (a GroupNorm over time would leak the future) | Wan-VAE, CogVideoX-VAE, HunyuanVideo-VAE [4, 5, 6]; streaming codecs (Module 11); any encoder that must run online |
| The first frame encoded alone, so latent frame 0 is an *image* latent | why image-to-video is a one-line change on top of text-to-video in Wan-I2V / CogVideoX-I2V |
| Per-channel latent normalisation before diffusion | SD's `scaling_factor`, Wan's `latents_mean` / `latents_std`; the same issue as feature scaling in any generative head |
| A VAE objective without a GAN, and what that costs | the reason real VAEs add LPIPS [11] and a PatchGAN [12]; the same trade-off as in Module 11's codec |
| Judge-based evaluation (accuracy on generated data, Fréchet distances in judge features [13, 14]) and its failure modes | FID / FVD / CLIPScore / "LLM-as-judge": every metric that depends on another model |
| Baselines that a static or copying model cannot beat (motion magnitude, random same-class clip) | any sequence-prediction evaluation where "repeat the last input" is a strong baseline |

![Figure 1](samples/fig_latent_pipeline.png)

*Figure 1. The latent-video pipeline at this module's shapes. Top: a 33-frame 64×64 clip
(405,504 values) through the frozen 3-D causal VAE to a `(9, 8, 16, 16)` latent (18,432 values,
22× fewer), sampled from the posterior and normalised per channel. Middle: what Module 5's DiT
sees, 24 caption tokens and 576 latent tokens of 2×2×8 values plus the mask channel, with latent
frame 0 given clean for I2V. Bottom: sampling encodes the given frame as a one-frame clip, runs
32 Euler steps with the clean frame re-imposed at every step, denormalises, decodes and returns
the given frame bit-for-bit as frame 0.*

The DiT is the one from Module 5, and its tests still pass without change. The only thing the DiT
learns here is `VideoDiTConfig(frame_size=16, num_frames=9, channels=8)` (§4). Everything else in
this module is the machinery that real systems wrap around that core.

**Recommended path.** §1 → §2 → §3 → §4 → §5 → §6, then §7. §2 (the causal VAE) carries the most
points and the most insight; §5 and §6 are short but their written parts are where the evaluation
discipline lives.

---

## 1. Setup

```
nano_everything/rvideo/skeleton.py    ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/rvideo/reference.py   ← full solution; peek only after a section passes
nano_everything/rvideo/prepare.py     ← download UCF-101 once, decode to uint8 tensors (CPU, ~3 min)
nano_everything/rvideo/train.py       ← train-vae / train-classifier / encode / train / release / eval / play
nano_everything/video/reference.py    ← Module 5's DiT, flow-matching pieces and metrics (imported, unchanged)
modules/17_rvideo/make_skeleton.py    ← regenerates the skeleton from the reference
modules/17_rvideo/make_figures.py     ← Figures 1 and 2 of this handout
modules/17_rvideo/make_showcase.py    ← scored gallery: 160 held-out first frames through the model, judged
modules/17_rvideo/test_rvideo.py      ← the grader, one test group per section
modules/17_rvideo/README.md           ← this handout (handout.pdf is the same text typeset)
modules/17_rvideo/samples.md          ← metrics tables with baselines + sample GIFs written by `eval`
modules/17_rvideo/samples/            ← GIFs from `eval`, `play` and the showcase; the figures
modules/17_rvideo/samples_large/      ← the same for the scaled-up DiT of §7
```

Select the implementation with an environment variable:

```bash
RVIDEO_IMPL=skeleton  python -m pytest modules/17_rvideo/test_rvideo.py -k "causal"   # grade a section
RVIDEO_IMPL=reference python -m pytest modules/17_rvideo/test_rvideo.py               # sanity check the grader
```

Tests run on CPU in a few seconds on tiny models (16×16 frames, 9 frames, 4-channel latents). Two
GPU-marked tests train a tiny VAE for 300 steps and score the released checkpoints
(`data/rvideo/ckpt/{vae,dit,classifier}.pt`) if they exist. Training needs the decoded clips in
`data/rvideo/` (§1); the tests need nothing.

**Workflow.** Read the section, open the functions it names in `rvideo/skeleton.py`. Each stub has
a docstring that is the spec (arguments with shapes, return value, pitfalls the tests catch) and a
`# TODO` block listing the steps the reference takes and the grader command. Implement, run the
`-k` filter, repeat. Each section ends with a *Notice*: the researcher's takeaway. Written parts
of a problem go in a notebook or text file of your own; the answers are in Appendix D, so check
yourself only after writing.

**Notation.** $B$ batch, $T$ pixel frames (33), $S$ frame side (64), $T_\ell = 1 + (T-1)/4$ latent
frames (9), $s = S/4$ latent side (16), $z$ latent channels (8), $p$ the DiT's spatial patch (2),
$L$ caption tokens (24), $N = L + T_\ell (s/p)^2$ the DiT's sequence length (600), $d$ the DiT's
width, $n_\text{layers}$ its depth, $d_\text{ff}$ its SwiGLU width. Pixel tensors are `(B, T, 3, S, S)`
in the unit interval; latent tensors are `(B, T_lat, z, s, s)`; inside the VAE tensors are
channel-first `(B, C, T, H, W)` on $2x - 1$. $x_t$ is pixel frame $t$, $z_j$ latent frame $j$,
$\mu, \log\sigma^2$ the encoder's posterior parameters, $\epsilon \sim \mathcal N(0, I)$.

**Models trained in this module** (counts from the training logs): VAE 19.9M parameters
(`channels (64, 128, 256)`, 8 latent channels), judge 8.0M (a 3-D CNN, width 48), DiT 31.0M
(`d_model 384`, 10 layers, 6 heads, `d_ff 1024`; 27.1M outside the 10k×384 text embedding), 576
latent tokens of 2×2 patches + 24 text tokens. Data: `(N, 33, 3, 64, 64)` uint8, 19,923 train /
4,656 test clips.

---

## §1 Data: UCF-101 clips and template captions

**Background.** UCF-101 [1] ([crcv.ucf.edu/data/UCF101.php](https://www.crcv.ucf.edu/data/UCF101.php))
is 13,320 YouTube clips of 101 human actions at 320×240, 25 fps, 1.06–71 s (mean 7.2 s), grouped into 25 "groups"
per class that share a source video; it is distributed for research use and is the classic
small-scale video-generation benchmark (VideoGPT, TATS, StyleGAN-V, PVDM, Latte [8] and MAGVIT [19]
all report FVD on it). We download the unaltered zip mirror
[huggingface.co/datasets/quchenyuan/UCF101-ZIP](https://huggingface.co/datasets/quchenyuan/UCF101-ZIP)
(the official site serves a `.rar` over a certificate most clients reject) plus the official
`UCF101TrainTestSplits-RecognitionTask` lists, and use **split 1**: groups 8–25 train, 1–7 test, so a
source video never straddles the split.

Each video is decoded once with PyAV, resampled from 25 fps to **8 fps**, centre-cropped to a square
and resized to **64×64** with an antialiased bilinear filter, and cut into **33-frame windows**
(4.1 s): train windows hop by 16 frames (half overlap), test windows do not overlap. Resampling
picks, for target frame $k$ at rate $f_\text{dst}$, the source frame nearest in time,

```math
i_k = \mathrm{round}\!\left(k \cdot \frac{f_\text{src}}{f_\text{dst}}\right),
\qquad k = 0, \dots, \left\lfloor \frac{(n_\text{src} - 1)\, f_\text{dst}}{f_\text{src}} \right\rfloor ,
\qquad (1)
```

so a 100-frame 25 fps video yields 32 frames at 8 fps. 33 is not an accident: a 4× causal temporal
VAE that encodes the first frame alone maps $1 + 4k$ frames to $1 + k$ latent frames, so 33 → 9
(CogVideoX uses 49 → 13, Wan 81 → 21 for the same reason). 2,582 videos are shorter than 4.1 s and
yield nothing; the rest give 19,923 train and 4,656 test clips, stored as memory-mapped
`uint8 (N, 33, 3, 64, 64)` under `data/rvideo/` (7.5 GiB + 1.8 GiB). Training reads them from
memory; nothing is decoded in the loop.

Captions come from the class name through a hand table of 101 phrases (`CLASS_PHRASES`:
`PlayingCello → "playing the cello"`, `BabyCrawling → "*a baby crawling on the floor"`, the `*`
marking a complete noun phrase) and five templates (`"a person {p}"`, `"someone {p}"`, `"a video
of a person {p}"`, `"{p}, filmed from a fixed camera"`, `"footage of a person {p}"`; four for noun
phrases). Variant 0 is the canonical caption used at evaluation. `class_of_caption` inverts the
templates by longest phrase match so `play` knows which class to ask the judge about. Captions are
tokenised with the base model's TinyStories BPE and padded to 24 tokens (the longest is 19),
exactly as in Module 5. SIMPLIFIED: real systems caption every clip densely with a VLM (Wan,
HunyuanVideo, CogVideoX's dense-caption pipeline); 101 class phrases × 5 templates is the smallest
caption space in which "did it follow the text" still has a measurable answer (§5).

**Spec.** `resample_indices(num_src, src_fps, dst_fps)` is eq. 1 (int64, clamped to
`num_src − 1`). `windows(num_frames, length, stride)` returns `(start, end)` pairs, left-aligned,
remainder dropped. `center_crop_resize(frames (T, H, W, 3) uint8, size)` → `(T, 3, size, size)`
uint8 through `F.interpolate(..., mode="bilinear", antialias=True)`. `camel_to_words`,
`class_phrase`, `caption`, `all_captions`, `class_of_caption` and `ClipDataset` (memory-mapped
reads, sorted for speed, order restored) are provided.

> **Problem (rvideo_data): Clips and captions (1 + 1 points)**
>
> (a) Implement `resample_indices`, `windows` and `center_crop_resize` (1 point). **Deliverable:**
> code in `nano_everything/rvideo/skeleton.py` passing
> ```bash
> RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "resample or windows or crop or dataset or captions"
> ```
> `test_center_crop_resize` puts a black / white edge at the centre column of a 320-wide frame and
> checks it stays in the centre after cropping; `test_resample_indices_nearest_frame` pins
> `round(3.75 k)` for 30 → 8 fps and the identity at equal rates; `test_windows` expects
> `windows(32, 33) == []`.
>
> (b) *Written: bytes on disk* (1 point). The clip store holds 19,923 train and 4,656 test clips of
> `33 × 3 × 64 × 64` uint8 values. `encode` (§4) stores, for every train clip and its mirror image,
> the posterior mean and log-variance on the `(9, 8, 16, 16)` latent grid in fp16. Compute the
> train and test pixel stores in bytes, the latent store in bytes, and the ratio of the mirrored
> pixel store to the latent store. **Deliverable:** the four numbers (two significant figures) and
> one sentence on why the ratio is not the 22× of eq. 6.

**Notice.** The decode pass is the only place in this module where a wrong choice is invisible to
every test and fatal to every result: sample frames at the wrong rate and the "motion" the DiT
learns is a different physical speed; crop off-centre and every caption about a person is about a
wall. Decode once, look at a dozen clips with your eyes (`play --first-frame test:<id>` shows the
real continuation next to the generation), then never touch it again.

---

## §2 A 3-D causal VAE

**Background.** Stable Diffusion's insight [3], diffuse in the latent space of a VAE [2] and let a
convolutional decoder paint the pixels, is what makes video diffusion affordable at all: Wan 2.1's
VAE turns an 81 × 480 × 832 clip (97,044,480 values) into 21 × 60 × 104 × 16 latents (2,096,640
values), 46× fewer numbers than pixels, before any transformer sees it. The video VAEs that
followed SD's (CogVideoX's `AutoencoderKLCogVideoX`, Wan-VAE, HunyuanVideo's) share one design,
which you build here at 4× spatial / 4× temporal compression.

1. **Causal 3-D convolutions.** `nn.Conv3d` over `(C, T, H, W)` with $k_t - 1$ frames of zero padding
   on the *left* only, so output frame $t$ sees inputs $\le t$:

   ```math
   y_t = b + \sum_{i=0}^{k_t - 1} W_i * x_{t-i}, \qquad x_{t'} = 0 \text{ for } t' < 0 ,
   \qquad (2)
   ```

   where $*$ is the spatial convolution with symmetric padding. Why causal? So the encoder can
   process an arbitrarily long video chunk by chunk with a cache of the last two frames (Wan's
   `feat_cache`, OMITTED here), and, the reason that matters for this module, so that **the first
   frame is encoded alone**: latent frame 0 depends on pixel frame 0 and nothing else, which makes
   the VAE an *image* VAE on its first frame (Figure 2, and part (c) of the problem).

2. **Per-position normalisation.** SD's VAE uses GroupNorm, whose statistics are averaged over the
   whole $(T, H, W)$ volume; in a video encoder that silently feeds every frame's statistics into
   every other frame and breaks causality without changing a single shape. Wan-VAE's `RMS_norm`
   normalises over channels at each position; that is `ChannelRMSNorm`,

   ```math
   \hat x_{c,t,h,w} = \gamma_c \, \frac{x_{c,t,h,w}}{\sqrt{\tfrac{1}{C} \sum_{c'} x_{c',t,h,w}^2 + \varepsilon}} .
   \qquad (3)
   ```

   (CogVideoX's and HunyuanVideo's VAE configs keep `norm_num_groups = 32`; their causality
   therefore holds per *chunk* of frames, a detail the Appendix A row records.)

3. **Temporal down/up-sampling with a first-frame special case.** `TemporalDown` passes frame 0
   through untouched and runs a $(3, 1, 1)$ kernel at stride 2 and no padding over the whole
   sequence, so output $1 + j$ sees frames $2j, 2j+1, 2j+2$: the pair $2j+1, 2j+2$ it summarises
   plus one frame of past context (frame 0 itself for $j = 0$), never the future,

   ```math
   y_0 = x_0, \qquad y_{1+j} = \sum_{i=0}^{2} W_i\, x_{2j+i}, \quad j = 0, \dots, k-1 ;
   \qquad T_\ell = 1 + \frac{T - 1}{4}, \quad
   j(t) = \begin{cases} 0 & t = 0 \\
1 + \lfloor (t-1)/4 \rfloor & t \ge 1 \end{cases}
   \qquad (4)
   ```

   Two of them give the 4× factor and the $T_\ell$ latent frames; $j(t)$ is `latent_frame_of`, the
   latent frame that summarises pixel frame $t$. `TemporalUp` is Wan's `upsample3d`: a causal conv
   to $2C$ channels, latent frame 0 passed through, every later latent frame split into two
   pixel-rate frames,

   ```math
   y_0 = x_0, \qquad \big[\, y_{2j-1} \,;\, y_{2j} \,\big] = \mathrm{split}_C\!\big(\mathrm{CausalConv}(x)_j\big), \quad j \ge 1 .
   \qquad (5)
   ```

   CogVideoX does the same with the first frame split off before an average pool.

4. **Spatial 4×** through two stride-$(1, 2, 2)$ causal convs (down) and nearest-neighbour ×2 + conv
   (up), the SD / Wan way, with $z = 8$ latent channels (Wan, CogVideoX, HunyuanVideo: 16). The
   compression ratio is

   ```math
   \rho = \frac{3 \cdot T \cdot S^2}{z \cdot T_\ell \cdot s^2}
   = \frac{3 \cdot 33 \cdot 64^2}{8 \cdot 9 \cdot 16^2} = \frac{405{,}504}{18{,}432} = 22.0 ,
   \qquad (6)
   ```

   less than the naive $4 \cdot 4 \cdot 4 \cdot 3 / 8 = 24$ because the first frame is kept alone
   ($33 / 9 = 3.67$, not 4).

Encoder: `stem → [Res, SpatialDown]@64 → [Res, TemporalDown, SpatialDown]@32 → [Res, TemporalDown]@16 →
Res → norm, silu, conv → (μ, log σ²)`, one `ResBlock3d` per stage (Wan: two, four stages, base
width 96). The decoder mirrors it. The encoder's output is the posterior and the sample is drawn
with the reparameterisation trick [2],

```math
(\mu, \log\sigma^2) = E(x), \qquad z = \mu + \sigma \odot \epsilon, \quad \epsilon \sim \mathcal N(0, I) ,
\qquad (7)
```

so the gradient of the decoder's loss reaches $\mu$ and $\sigma$ through $z$.

![Figure 2](samples/fig_temporal_receptive_field.png)

*Figure 2. Temporal receptive field of the causal VAE, measured on the architecture at random
initialisation (perturb one frame, see which outputs change). Left: latent frame $j$ depends on
pixel frames $0 \dots 4j$ (dark: the four it summarises, light: causal context) and on nothing
later; latent 0 depends on pixel 0 alone. Right: decoded pixel frame $t$ depends on latent frames
$0 \dots j(t)$ and on nothing later. The white triangles are what the causality tests check with
`torch.equal`.*

**Spec.** `CausalConv3d.forward` (eq. 2: `F.pad(x, (0, 0, 0, 0, k_t − 1, 0))` then the conv),
`ChannelRMSNorm.forward` (eq. 3, statistics in fp32), `ResBlock3d.forward`
(`skip(x) + conv2(silu(norm2(conv1(silu(norm1(x))))))`), `TemporalDown.forward` (eq. 4; a single
frame passes through: an image), `TemporalUp.forward` (eq. 5), `CausalVAE.encode` /
`decode` (time-major public tensors, channel-first inside, `logvar` clamped to `[−30, 20]`, the
decoder output *not* clamped), `reparameterize` (eq. 7), `latent_frame_of(t)` (eq. 4).

> **Problem (causal_vae): A 3-D causal VAE (4 + 3 points)**
>
> (a) Implement the nine functions above (4 points). **Deliverable:** code passing
> ```bash
> RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "causal_conv or rmsnorm or temporal_down or vae_shapes or encoder_is_causal or first_frame or decoder_is_causal or reparameterize_and_kl"
> ```
> The causality tests perturb pixel frame $t$ and demand *bit-identical* latents before $j(t)$ (and
> a change at it); perturb latent frame $j$ and demand identical pixel frames before $4j - 3$.
> `test_first_frame_is_encoded_alone_like_an_image` encodes `x[:, :1]` and compares it with latent
> frame 0 of the full clip to 1e-5. `test_channel_rmsnorm_is_per_position` changes frame 1 and
> checks frame 0's output is untouched, the test a GroupNorm fails.
>
> (b) *Written: compression accounting at production shapes* (2 points). A causal video VAE with
> temporal factor $f_t$ (first frame alone), spatial factor $f_s$ and $z$ channels maps a clip of
> $T$ frames at $H \times W$ to $\big(1 + (T-1)/f_t\big) \times (H/f_s) \times (W/f_s) \times z$ latent
> values; a DiT with patch $(p_t, p_s, p_s)$ then sees one token per $p_t \times p_s \times p_s$ latent
> cell. Fill in the table for (i) this module ($f_t = f_s = 4$, $z = 8$, $T = 33$, $64 \times 64$,
> patch $1 \times 2 \times 2$), (ii) Wan 2.1 ($f_t = 4$, $f_s = 8$, $z = 16$; its 480p clip is $T = 81$
> frames at $480 \times 832$, 16 fps; patch $1 \times 2 \times 2$), (iii) CogVideoX-5b ($f_t = 4$,
> $f_s = 8$, $z = 16$; $T = 49$ frames at $480 \times 720$, 8 fps; patch $1 \times 2 \times 2$). Then
> give the ratio of attention FLOPs per layer between (ii) and (i) assuming full attention over the
> video tokens. **Deliverable:** a table with one row per system (pixel values, latent values,
> compression ratio, DiT tokens) and the attention ratio with its formula; two significant figures.
>
> (c) *Written: why latent frame 0 is an image latent* (1 point). Show that for the encoder of
> this section latent frame 0 is a function of pixel frame 0 only. Use that (i) a composition of
> temporally causal maps is temporally causal, (ii) eq. 4 maps output 0 to input 0, and (iii)
> eq. 3 acts per position. Then say in one sentence what an I2V model trained with a GroupNorm
> encoder would learn to do, and why it would fail at inference. **Deliverable:** a derivation of
> at most ten lines plus the sentence.

**Notice.** The first-frame special case is the whole reason image-to-video is cheap in the Wan /
CogVideoX family. In §4 the DiT conditions on latent frame 0 through Module 5's clean mask, and
because of causality that latent *is* the given image and contains no information about the
future. With a non-causal VAE (or a GroupNorm) the "first frame latent" of a training clip would
already encode the true continuation: the model would learn to read it, train beautifully, and
fail at inference where that information does not exist. Causality tests are cheap; this bug is
not.

---

## §3 The VAE objective

**Background.** SD's VAE objective is $L_1 + \text{LPIPS} + \lambda_\text{adv} \cdot \text{PatchGAN} +
10^{-6} \cdot \text{KL}$ [3, 11, 12]; Wan-VAE trains in three stages: a 2-D image VAE first, then the
inflated 3-D causal VAE with L1 + KL + LPIPS together (weights 3, $3 \cdot 10^{-6}$, 3), then a fine-tune
that adds a GAN loss from a 3-D discriminator [4, §4.1.2]. LPIPS needs a pretrained VGG and the GAN a
discriminator and a second optimiser; this
module trains **no external pretrained weights** and omits both, which is the honest reason its
reconstructions are soft. What it trains is

```math
\mathcal L_\text{VAE} = \big\| \hat x - x \big\|_1 + \lambda_\text{gdl}\, \text{GDL}(\hat x, x) + \beta\, \text{KL}\big(q(z \mid x) \,\big\|\, \mathcal N(0, I)\big),
\qquad \lambda_\text{gdl} = 1, \;\; \beta = 10^{-4},
\qquad (8)
```

all three as means over elements. The KL term has the closed form (part (b) asks you to derive it)

```math
\text{KL}\big(\mathcal N(\mu, \sigma^2) \,\big\|\, \mathcal N(0, 1)\big) = \tfrac{1}{2}\big(\mu^2 + \sigma^2 - 1 - \log \sigma^2\big),
\qquad (9)
```

averaged over every latent element. $\beta = 10^{-4}$ on per-element means is the same order as
SD's $10^{-6}$ on sums: small enough that the KL acts as a smoothness prior rather than a
bottleneck; the latent scale is then fixed afterwards by normalisation (§4), exactly as SD and Wan
do. In place of LPIPS and the GAN: the **gradient-difference loss** [10],

```math
\text{GDL}(\hat x, x) = \frac{1}{3} \sum_{a \in \{w, h, t\}} \mathrm{mean}\Big( \big|\, |\nabla_a \hat x| - |\nabla_a x| \,\big| \Big),
\qquad (10)
```

the finite differences along width, height and time, which penalises blurred edges and smeared
motion that L1 tolerates, and is exactly zero for a constant offset.

The baseline every learned codec must beat is the non-learned one at the same compression:
`bilinear_baseline` keeps frame 0 and every 4th frame, downsamples 4× with an antialiased bilinear
filter and upsamples back (bilinear in space, nearest in time). On 256 held-out test clips it
scores 20.00 dB PSNR / 0.566 SSIM (20.06 dB / 0.563 on the 512 clips of `eval`, `samples.md`).

**Spec.** `kl_divergence(mu, logvar)` (eq. 9, mean over elements), `gradient_difference_loss(x, y)`
(eq. 10), `vae_loss(video, recon, mu, logvar, lambda_gdl, beta) → {total, l1, gdl, kl}` (eq. 8),
`bilinear_baseline(video)`.

> **Problem (vae_objective): What the VAE is trained to match (2 + 2 points)**
>
> (a) Implement the four functions (2 points). **Deliverable:** code passing
> ```bash
> RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "gradient_difference or loss_terms or bilinear_baseline or reparameterize_and_kl"
> ```
> GDL must be exactly 0 for identical inputs and for a constant offset, larger for a flat image
> than for a blurred one; the KL test pins $`\text{KL}(\mathcal N(1, 1) \,\|\, \mathcal N(0, 1)) = 0.5`$ and
> $`\text{KL}(\mathcal N(0, 4) \,\|\, \mathcal N(0, 1)) = \tfrac12 (4 - 1 - \log 4)`$.
>
> (b) *Written: the KL term and its weight* (2 points). Derive eq. 9 from the definition
> $`\text{KL}(q \,\|\, p) = \mathbb E_q[\log q(z) - \log p(z)]`$ for $q = \mathcal N(\mu, \sigma^2)$ and
> $p = \mathcal N(0, 1)$, and check it on the two test cases. Then: at the end of the reference run
> the per-element KL was 4.29 and the total loss 0.039. What fraction of the total is the KL term
> at $\beta = 10^{-4}$, and what would the encoder do in the two limits $\beta \to \infty$ and
> $\beta \to 0$? **Deliverable:** a derivation of at most ten lines, the fraction, and one or two
> sentences on the limits.

**Notice.** Read the VAE's loss curve with the same suspicion as a flow-matching loss. L1 keeps
falling as the decoder learns to hedge toward the blurry mean; PSNR follows L1 and rewards the same
hedge. SSIM and the GDL term are the ones that move when edges come back. §7 reports all three
against the bilinear baseline, and the samples show the reconstructions next to the originals:
that is the only honest evaluation of a VAE trained without a perceptual judge.

---

## §4 The latent DiT

**Background.** Module 5's `VideoDiT` takes `x_t (B, T, C, S, S)` and a clean mask; nothing in it
knows about pixels. `latent_dit_config` builds `VideoDiTConfig(frame_size=16, num_frames=9,
channels=8, patch=2)` from the VAE config, and that is the entire architectural change:
$9 \times 8 \times 8 = 576$ latent tokens of $2 \times 2 \times 8$ values each, plus 24 text tokens,
interleaved 3-D RoPE over $(t, h, w)$ of the latent grid, adaLN-Zero [16] on the flow time, the
mask channel for clean latent frames. This is also the real systems' layout: Wan and HunyuanVideo
patchify latents $1 \times 2 \times 2$, CogVideoX $2 \times 2$ per latent frame.

Two things do change, and both are about the *space* the flow runs in:

1. **Latent normalisation.** Module 5 mapped pixels from the unit interval to $[-1, 1]$ with
   `to_flow` so the data matched the unit-variance noise. VAE latents have arbitrary per-channel
   scale (ours: per-channel std 0.65–1.43 before normalisation, means up to 0.36), so the DiT works on

   ```math
   z_0 = \frac{z - \mu_c}{\sigma_c}, \qquad \mu_c, \sigma_c \text{ computed once over the training latents, one pair per channel } c,
   \qquad (11)
   ```

   `LatentStats`, Wan's `latents_mean` / `latents_std` (SD's single `scaling_factor = 0.18215`, and
   CogVideoX-5b's 0.7, are the one-scalar version).

2. **No clamping.** `flow_matching_loss` and `sample` in Module 5 call `to_flow` / `from_flow`, and
   `from_flow` *clamps* to the unit interval: correct for pixels, destructive for latents.
   `latent_flow_loss` and `sample_latent` are those two functions with the pixel mapping removed;
   everything else is imported. The loss is the rectified-flow objective of Module 5 and SD3 [17]
   on $z_0$,

   ```math
   x_t = (1 - t)\, z_0 + t\, \epsilon, \qquad
   \mathcal L_\text{flow} = \mathbb E_{t \sim \text{logit-normal},\, \epsilon}
   \Big[ \big\| v_\theta(x_t, t, \text{text}, m) - (\epsilon - z_0) \big\|^2 \Big]_{\text{frames with } m = 0},
   \qquad (12)
   ```

   where $m$ is the clean mask: clean latent frames enter as $z_0$ and are excluded from the mean.
   Sampling integrates $dx/dt = v$ from $t = 1$ to $0$ with the clean frames re-imposed after every step,

   ```math
   x_{t_{i+1}} = x_{t_i} - (t_i - t_{i+1})\, v_\theta(x_{t_i}, t_i), \qquad
   x_{t_{i+1}}[m] \leftarrow z_0[m],
   \qquad (13)
   ```

   with Heun's midpoint correction optional and CFG through `predict_velocity`.

Training the DiT then needs the dataset only once more: `encode` runs every clip (and its mirror
image) through the frozen VAE and stores $\mu, \log\sigma^2$ as fp16 (2.9 GB instead of 15 GiB of
mirrored pixels; part (b) of Problem rvideo_data), and each step re-samples $z = \mu + \sigma\epsilon$
(the standard "sample the posterior" recipe). The VAE is loaded during DiT training only to decode
the periodic evaluation.

`LatentVideoModel` glues VAE, stats and DiT together for sampling. For I2V it encodes the given
pixel frame through the VAE as a one-frame clip (`encode_first_frame`: a `(B, 1, 3, 64, 64)` video),
places the normalised latent in frame 0 and sets `clean_mask[:, 0]`; after sampling it decodes and
returns the given frame bit-for-bit as frame 0, like Module 5. For T2V the clean mask is empty.

**Spec.** `latent_dit_config(vae, vocab_size, text_len, patch, d_model, num_layers, num_heads, d_ff)`
→ `VideoDiTConfig` on the latent grid. `latent_flow_loss(model, z0, text_ids, text_mask, clean_mask,
generator, t, eps)` is eq. 12. `sample_latent(model, text_ids, text_mask, cond_z, clean_mask, steps,
guidance, method, generator)` is eq. 13, returning normalised latents equal to `cond_z` on the clean
frames. `LatentVideoModel.encode_first_frame(frames (B, 3, S, S))` → `(B, 1, z, s, s)` normalised.
`LatentStats` and `LatentVideoModel.generate` are provided.

> **Problem (latent_dit): One config change, two function bodies (3 + 2 points)**
>
> (a) Implement `latent_dit_config`, `latent_flow_loss`, `sample_latent` and
> `LatentVideoModel.encode_first_frame` (3 points). **Deliverable:** code passing
> ```bash
> RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "latent_dit_config or latent_stats or latent_flow or sample_latent or generate"
> ```
> `test_sample_latent_recovers_z0_and_keeps_clean_frames_without_clamping` uses latents of
> magnitude ≈ 6 with an oracle velocity and a spy that demands the clean frame at *every* call: a
> sampler that clamps, or that re-imposes the condition only at the end, fails. Heun must make
> $2 \cdot \text{steps} - 1$ calls. `test_latent_flow_loss_is_zero_for_the_oracle_and_skips_clean_frames`
> requires a loss below 1e-8 for the oracle velocity.
>
> (b) *Written: DiT FLOPs against measured wall-clock* (2 points). Both DiTs of §7 see $N = 600$
> tokens per clip at batch 64. Count the per-token matmul parameters of one block as
> $4 d^2$ (attention projections) $`+\, 3\, d\, d_\text{ff}`$ (SwiGLU), take 6 FLOPs per parameter per
> token for forward + backward, and add attention's $`12\, N^2 d`$ FLOPs per layer per clip. The
> released DiT has $d = 384$, $n_\text{layers} = 10$, $d_\text{ff} = 1024$ and ran 40,000 steps in
> 90.6 min; `dit_large` has $d = 640$, $n_\text{layers} = 14$, $d_\text{ff} = 1728$ and ran 60,000
> steps in 213.2 min (ignore embeddings, adaLN and the periodic evaluation). Give FLOPs per step,
> total training FLOPs, achieved FLOP/s and model-FLOP utilisation against an H200's 989 TFLOP/s
> dense bf16 peak for both runs, and explain in one sentence why the large model's steps are only
> 1.6× slower although each does 3.6× the work. **Deliverable:** a table with one row per model
> (FLOPs/step, total FLOPs, TFLOP/s, MFU) and the sentence; two significant figures.

**Notice.** Diffusing in a learned latent space adds a second model whose errors the first one
cannot see. A DiT loss of 0.49 in normalised-latent units says nothing about pixels until the
decoder has had its say, and a decoder trained only on *real* latents is asked at inference to
decode *generated* ones, which lie slightly off the manifold. This is why every evaluation in §6
is on decoded pixels, and why the showcase checks the VAE round-trip of frame 0 separately from the
generation: when a sample looks wrong you need to know which of the two models to blame.

---

## §5 The judge

**Background.** Without an oracle, "did the model generate a person playing the cello" needs a
model that knows what cello playing looks like. Real video papers borrow one (an I3D pretrained on
Kinetics for FVD [14], CLIP for text alignment, VBench's bag of judges [18]) and inherit that judge's
blind spots. This module trains its own: `ActionClassifier`, a 3-D CNN (stem $(3, 5, 5)$ stride
$(1, 2, 2)$, three pre-activation residual blocks with stride 2 in all axes, widths 48 → 96 → 192 →
384, global pooling, dropout 0.3, a linear head over 101 classes), trained on the train clips with
flips, ±4-pixel translations and label smoothing. Its test accuracy is reported *first*, because
every judgement below is only as good as it is.

Two uses. (i) **Accuracy on generated clips** given their caption's class: an I2V model that copies
the first frame will score close to the real clips' accuracy on this metric (a still frame of a
cello is a cello), which is why it is never shown without the motion statistic. (ii) Its
**penultimate features** define the Fréchet distance of §6.

**Spec.** `ActionClassifier.features(video (B, T, 3, S, S))` → `(B, 384)` (pre-activation blocks,
BN-SiLU, global average pool); `judge(classifier, video, labels, batch)` → top-1 / top-5, per-clip
predictions, `p(asked)`, features.

> **Problem (judge): An action classifier as the judge (1 + 1 points)**
>
> (a) Implement `ActionClassifier.features` and `judge` (1 point). **Deliverable:** code passing
> ```bash
> RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "classifier or judge"
> ```
> `test_judge_reports_accuracy_probabilities_and_features` runs a 4-class judge, so `topk(5)` must
> be clamped to the number of classes.
>
> (b) *Written: how sure is the judge?* (1 point). The §7 tables score 512 held-out clips. Treat
> each top-1 verdict as a Bernoulli draw and compute the standard error $\sqrt{p(1-p)/n}$ of the
> judge's top-1 for the released I2V model ($p = 0.510$) and for `dit_large` ($p = 0.545$); express
> the difference in standard errors. Do the same for T2V ($0.340$ against $0.674$). Which of the two
> improvements would you report as a finding? **Deliverable:** the four standard errors, the two
> differences in SE units, and one sentence.

**Notice.** The judge sees exactly what the generator produces (33 frames at 8 fps, 64×64) and
nothing else; a Kinetics I3D would be evaluated hundreds of pixels out of its training
distribution. That is the argument for an in-repo judge. The argument against it is in §6:
distances in its feature space are not comparable to anyone else's numbers. Both are true.

---

## §6 Evaluation with baselines

**Background.** Five numbers, each with the baseline that would expose a specific failure:

| metric | catches | baselines in every table |
|---|---|---|
| VAE PSNR / SSIM on held-out clips | a codec that is not worth its compression | bilinear 4×/4× (§3) |
| judge top-1 / top-5 on generated clips | wrong action, garbage | real clips (ceiling), 1/101 chance, repeat-first-frame (a still is often enough), random real clip of the class |
| **FVD-style** Fréchet distance in judge features vs real test clips | wrong distribution (blur, flicker, mode collapse) | real *train* clips vs real test (the floor), VAE reconstruction (what the decoder costs) |
| PSNR / SSIM of generated frames 1–4 vs the true continuation (I2V) | a model that ignores the first frame | repeat-first-frame, random same-class clip (the same first frame, someone else's future) |
| motion magnitude: mean abs frame difference in grey levels | a model that copies the first frame | real clips, repeat-first-frame (= 0) |

`frechet_distance` is FID's formula [13, 14] between Gaussian fits to two feature sets,

```math
d_F^2\big(\mathcal N(\mu_1, \Sigma_1), \mathcal N(\mu_2, \Sigma_2)\big)
= \|\mu_1 - \mu_2\|^2 + \mathrm{tr}\!\Big(\Sigma_1 + \Sigma_2 - 2 \big(\Sigma_1^{1/2} \Sigma_2 \Sigma_1^{1/2}\big)^{1/2}\Big),
\qquad (14)
```

computed in float64 with the trace of the matrix square root taken as the sum of square-rooted
eigenvalues of the symmetric $\Sigma_1^{1/2} \Sigma_2 \Sigma_1^{1/2}$: no `scipy.linalg.sqrtm`, no
complex round-off. With ≥ 500 clips per side and 384-d features the covariance is well conditioned.
It is labelled FVD-*style* everywhere: the real FVD uses a Kinetics-pretrained I3D on 224×224 and is
comparable across papers; this one is comparable only between rows of the same table. The motion
statistic is

```math
\text{motion}(x) = \frac{255}{(T-1)\, 3 S^2} \sum_{t=1}^{T-1} \big\| x_t - x_{t-1} \big\|_1 ,
\qquad (15)
```

the mean absolute frame-to-frame difference in 8-bit grey levels; a frozen clip scores 0, a clip
alternating black and white scores 255.

**Spec.** `frechet_distance(f1 (N₁, D), f2 (N₂, D)) → float` (eq. 14), `motion_magnitude(video) → (B,)`
(eq. 15). `repeat_first_frame`, `random_same_class` and `continuation_scores` are provided.

> **Problem (evaluation): Metrics with baselines instead of oracles (1 + 2 points)**
>
> (a) Implement `frechet_distance` and `motion_magnitude` (1 point). **Deliverable:** code passing
> ```bash
> RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "frechet or motion"
> ```
> `test_frechet_distance_matches_the_closed_form` compares against the closed form for diagonal
> Gaussians ($9 + 1 = 10$ for $\mathcal N(0, I)$ vs $\mathcal N((3, 0), \mathrm{diag}(1, 4))$) on
> 20,000 samples; `test_motion_magnitude_and_baselines` pins 0 and 255.
>
> (b) *Written: the Fréchet distance of diagonal Gaussians and the real-vs-real floor* (2 points).
> Show that for diagonal covariances $\Sigma_i = \mathrm{diag}(\sigma_{i1}^2, \dots, \sigma_{iD}^2)$
> eq. 14 reduces to $`\|\mu_1 - \mu_2\|^2 + \sum_k (\sigma_{1k} - \sigma_{2k})^2`$ and evaluate it on the
> test's case. Then explain why the §7 table's "real test clips, other half" row, 512 real clips
> against 512 *other* real clips from the same distribution, scores 5.6 rather than 0: give the
> expectation of the mean term $`\|\hat\mu_1 - \hat\mu_2\|^2`$ for two independent samples of size $n$
> from one distribution with covariance $\Sigma$, and say how the floor scales with $n$ and what that
> implies for comparing FD values measured at different $n$. **Deliverable:** a derivation of at most
> ten lines, the number 10, the expectation formula, and one or two sentences.

**Notice.** The random-same-class baseline is the one to watch in the I2V table. It shares the
first frame with the model's output, so it scores the same on any metric that only looks at frame
0, and it is a *real* clip of the right action, so the judge likes it and it has natural motion. A
model that beats it on PSNR-4 has used the first frame; a model that beats it on judge accuracy has
used the caption; a model that matches its motion has not collapsed to stills. None of the three
follows from a lower training loss.

---

## §7 Training and experiments

```bash
# once: 7 GB download, 3 min decode → data/rvideo/{train,test}_video.npy
python -m nano_everything.rvideo.prepare download && python -m nano_everything.rvideo.prepare decode
# 3-D causal VAE, 20k steps × 8 clips, 64 min on one H200 shared with another job (≈1.1 GPU-hours)
python -m nano_everything.rvideo.train train-vae --run vae --steps 20000 --batch 8
# the judge, 12k steps × 64 clips, 23 min (≈0.4 GPU-hours)
python -m nano_everything.rvideo.train train-classifier --run clf --steps 12000
# clips → fp16 latents (+ mirror images) and per-channel stats; writes data/rvideo/{train,test}_latents.pt
python -m nano_everything.rvideo.train encode --vae-run vae
# the latent DiT, 40k steps × 64 clips, 91 min (≈1.5 GPU-hours); checkpoints every 2000 steps, --resume to continue
# (anneal fallback: --resume --steps <fewer> re-targets the cosine schedule at the new end)
python -m nano_everything.rvideo.train train --run dit --steps 40000
# model-only checkpoints → data/rvideo/ckpt/{vae,classifier,dit}.pt; then the tables + GIFs
python -m nano_everything.rvideo.train release --vae-run vae --clf-run clf --dit-run dit
python -m nano_everything.rvideo.train eval               # → modules/17_rvideo/samples.md
python modules/17_rvideo/make_showcase.py                 # → modules/17_rvideo/samples/showcase.md + gallery
```

All three trainings use AdamW (β = 0.9, 0.95), cosine decay to 10 % after a linear warmup,
gradient clipping at 1.0 and bf16 autocast. The DiT draws the number of clean latent frames per
sample from `{0, 1, 1, 1}` (one model for T2V and I2V) and drops the caption with probability 0.1
for CFG, exactly Module 5's recipe.

> **Problem (experiments): Train, release, evaluate (2 points)**
>
> Run the three trainings, `encode`, `release` and `eval`, then the showcase script. The two
> GPU-marked tests are the grader: `test_short_vae_training_reduces_loss_and_beats_bilinear` (a tiny
> VAE must halve its loss in 300 steps and beat the bilinear baseline by 2 dB) and
> `test_released_checkpoints_beat_the_baselines` (judge top-1 on 64 generated clips above 0.2 and
> above half the judge's accuracy on the real clips, motion above 0.3× the real clips', PSNR-4 above
> 15 dB). **Deliverable:** both passing with your checkpoints in `data/rvideo/ckpt/`, plus
> `modules/17_rvideo/samples.md` with the tables below reproduced from your runs and one paragraph of
> reading per table (the five readings below are the model answer).

**What happened: the VAE (one H200 shared with another job, 5.2 it/s, batch 8, 64 min).** PSNR /
SSIM of the mean-latent reconstruction on 256 held-out clips; the bilinear 4×/4× baseline scores
20.00 dB / 0.566 on the same clips.

| step | 1,000 | 2,000 | 4,000 | 6,000 | 8,000 | 12,000 | 17,000 | 20,000 |
|---|---|---|---|---|---|---|---|---|
| PSNR (dB) | 21.8 | 24.2 | 26.2 | 27.7 | 28.6 | 29.3 | 29.8 | **30.0** |
| SSIM | 0.740 | 0.810 | 0.860 | 0.898 | 0.909 | 0.920 | 0.926 | **0.929** |

The loss terms over the last 1,000 steps: L1 0.020, GDL 0.017, KL 4.3 per element (final step 0.022 /
0.020 / 4.29; × β = 4·10⁻⁴, about 1 % of the 0.039 total). The
latents came out with per-channel std 0.65–1.43 and means up to 0.36, the numbers `LatentStats`
normalises away. Reconstructions keep hands, rackets and the golfer's swing; what they lose is
texture (grass, crowd), the expected signature of L1 without a perceptual term. 22× fewer numbers
than pixels at +10 dB over the non-learned codec is the headline; a 16-channel latent would buy
roughly another 2 dB at the price of a harder diffusion problem.

**The judge (23 min, 8.8 it/s).** 50.6 % top-1 / 75.4 % top-5 on all 4,656 test clips (chance 1.0 % /
5.0 %), from 34 % / 62 % after 1,000 steps. For reference, the C3D architecture search [15], trained
from scratch on UCF-101 split 1 with 16-frame 112² crops, peaks at about 45 % clip accuracy (their
Figure 2); at 64² with 8M parameters and 20k clips this is the judge
we have, and every judged number below should be read with "the judge itself is right half the
time" in mind. It is also why the tables report top-5 and the probability of the asked class, not
top-1 alone.

**The latent DiT (31M, 40,000 steps × 64 clips, 91 min on a shared H200 ≈ 1.5 GPU-hours).** The
loss (EMA) in normalised-latent units went 0.93 (600 steps) → 0.58 (6k) → 0.49 (26k) → 0.48 (40k); like every
flow-matching loss it says little by itself (§4 of Module 5). The periodic eval, 64 held-out clips at
16 Euler steps:

| step | 2,000 | 6,000 | 10,000 | 18,000 | 26,000 | 40,000 |
|---|---|---|---|---|---|---|
| I2V PSNR-4 (dB; repeat-first 21.8) | 16.8 | 17.1 | 17.8 | 18.2 | 17.9 | 17.9 |
| I2V motion (real 8.8) | 14.4 | 11.5 | 8.8 | 7.6 | 8.3 | 9.3 |
| T2V motion | 19.5 | 11.4 | 7.2 | 5.4 | 5.3 | 7.7 |

Read the motion row first: at 2k steps the samples flicker (motion 14–19, far above the real 8.8),
by 10k the statistics match the data, and PSNR-4 barely moves after that. A second run with twice
the width and depth (`d_model 512`, 12 layers, `d_ff 1368`, 62.8M, 30k steps × 32 clips, 75 min)
ended at the same place on the same 512-clip `eval` (I2V judge top-1 0.49 vs 0.51, FD 4.5 vs 4.6,
motion 7.3 vs 8.6, T2V judge 0.27 vs 0.34) but it had also seen only 38 % as many clips (30k × 32 against 40k × 64), so by itself
it does not separate capacity from data passes. The scale-up at the end of this section does; the
31M model stays the released default because `play` runs it on a CPU in seconds.

**The full evaluation (`eval`, 512 held-out clips, 32 Euler steps, guidance 2;
`modules/17_rvideo/samples.md`).** FD = Fréchet distance in the judge's 384-d features against the 512
real test clips. The "other half" row is 512 *different* real test clips: it is the sampling-noise
floor of FD at this $n$ (Problem evaluation, part (b)), and the judge accuracy it should be read against.

| clips | judge top-1 | judge top-5 | FD vs real test | PSNR-4 | SSIM-4 | motion |
|---|---|---|---|---|---|---|
| real test clips | 0.523 | 0.773 | 0.0 | — | — | 8.56 |
| real test clips, other half (FD floor) | 0.537 | 0.754 | 5.6 | — | — | 8.28 |
| VAE reconstruction of real | 0.500 | 0.771 | 0.4 | 30.57 | 0.935 | 7.22 |
| **I2V: first frame + caption** | **0.510** | **0.746** | **4.6** | **19.21** | **0.590** | **8.63** |
| **T2V: caption only** | **0.340** | **0.639** | **9.4** | — | — | **8.22** |
| baseline: repeat first frame | 0.299 | 0.539 | 7.7 | 22.93 | 0.735 | 0.00 |
| baseline: another real clip of the class | 0.496 | 0.764 | 6.6 | 12.05 | 0.167 | 9.68 |

| CFG scale (I2V, 256 clips) | 1 | 2 | 3 | 5 |
|---|---|---|---|---|
| judge top-1 / top-5 | 0.44 / 0.67 | 0.53 / 0.74 | 0.58 / 0.79 | 0.61 / 0.83 |
| FD | 8.3 | 7.2 | 7.1 | 7.4 |
| PSNR-4 (dB) | 18.7 | 19.1 | 19.0 | 18.6 |
| motion | 9.6 | 9.0 | 9.0 | 9.6 |

**Read the tables like a researcher.**

1. *The judge cannot tell I2V samples from real clips* (0.51 vs 0.52 top-1) and the FD of I2V
  sits at the noise floor (4.6 vs 5.6). Before celebrating, look at the repeat-first-frame row: a
  frozen frame already gets 0.30 top-1 and FD 7.7, because half of UCF-101's classes are
  recognisable from one frame. The row that settles it is *another real clip of the class*: same
  first frame, a real future, judge 0.50, motion 9.7. The model matches it on the judge and on
  motion (8.6 vs 9.7 vs real 8.6), which a still copy cannot.
2. *PSNR-4 loses to the frozen frame* (19.2 vs 22.9 dB) and beats the other-real-clip baseline
  by 7 dB. That ordering is the correct one for stochastic video: in half a second a real clip
  barely moves, so the frozen frame is a strong predictor, while any *sampled* future that moves the
  right way but not in the exact pixels pays on PSNR. The 7 dB over the random clip says the first
  frame was used; the 3.7 dB under the frozen frame is the price of generating motion plus the VAE's
  round trip (the reconstruction ceiling is 30.6 dB).
3. *T2V works but worse*: 0.34 top-1 against chance 0.01, FD 9.4, above the frozen-frame
  baseline. The caption carries the class; it does not carry the scene, so text-only samples are "a
  plausible UCF-101 clip of roughly that action", which is what the examples in Try it look like.
  This is also the number that moves most with more compute (0.67 for the scaled-up model below).
4. *Guidance trades distribution for class*: the judge climbs monotonically with the CFG scale
  (0.44 → 0.61 top-1), FD is best at 2–3 and PSNR-4 and motion start to degrade at 5 (over-saturated,
  jittery samples, the usual high-CFG failure). The released default is 2; use 3 when you care about
  the action more than the scene.
5. *Class coverage is uneven*: UCF-101's short classes lose clips to the 4.1 s window
  (JumpingJack has no test clip at all and 2 train clips; the median class has 165 train / 41 test),
  so per-class numbers for the rare classes are noise.

**What more compute buys (`dit_large`: `d_model 640`, 14 layers, 10 heads, `d_ff 1728`, 112M
parameters (105M outside the text embedding), 60,000 steps × 64 clips, 3.6 h on one idle H200 at
4.7 it/s, ≈ 4.5 GPU-hours with the chained eval and showcase).** Same VAE, same judge, same 512
clips, 32 Euler steps, guidance 2; the only changes are 3.6× the parameters and 1.5× the clips seen
(3.8M, about 190 passes over the 19.9k training clips).

| | released `dit` (31M, 40k × 64) | `dit_large` (112M, 60k × 64) | reference row |
|---|---|---|---|
| I2V judge top-1 / top-5 | 0.510 / 0.746 | **0.545 / 0.795** | real clips 0.523 / 0.773 |
| I2V FD vs real test | 4.6 | **3.9** | real-vs-real floor 5.6 |
| I2V PSNR-4 / SSIM-4 | 19.21 / 0.590 | **19.74 / 0.619** | repeat first frame 22.93 / 0.735 |
| I2V motion | 8.63 | 7.31 | real 8.56 |
| T2V judge top-1 / top-5 | 0.340 / 0.639 | **0.674 / 0.873** | chance 0.01 / 0.05 |
| T2V FD vs real test | 9.4 | **8.5** | repeat-first-frame baseline 7.7 |
| T2V motion | 8.22 | 5.91 | real 8.56 |
| CFG 1 / 2 / 3 / 5, I2V judge top-1 | 0.44 / 0.53 / 0.58 / 0.61 | 0.51 / 0.59 / 0.63 / 0.68 | |
| showcase, all criteria (I2V / text only) | 67/160 (42%) / 10/24 (42%) | **75/160 (47%) / 11/24 (46%)** | |
| showcase, judge top-1 = caption's class (I2V / text only) | 78/160 (49%) / 7/24 (29%) | **93/160 (58%) / 18/24 (75%)** | |
| training loss (EMA) at step 30k | 0.487 | 0.444 | |

Read it against the two baselines, not against zero. *Text-only generation is where the compute
went*: the judge's top-1 doubles (0.34 → 0.67) and three of four text-only showcase clips are now
judged top-1 as the asked class, against one in four before. The small model learned the first-frame pathway
(which carries most of the scene) and under-used the caption; the larger one can condition on the
caption alone. *First-frame-conditioned generation moves little*: +0.035 judge top-1 is about 1.6
standard errors at $n = 512$ (Problem judge, part (b)), PSNR-4 gains half a decibel, and FD drops
below the real-vs-real floor, i.e. into the noise. The first frame already gives the judge most of
what it measures, so there is not much left to buy there. *Motion gets more conservative* (7.3 vs
the real 8.6; text-only 5.9), the usual sign of a model that has seen the same 20k clips 190 times;
a 3.6× model wants more data, not more passes, which is why real systems scale data and parameters
together. The checkpoint is released as `data/rvideo/ckpt/dit_large.pt` (447 MB); pass
`--dit data/rvideo/ckpt/dit_large.pt` to `eval`, `play` or the showcase script. Its samples and the
scored gallery are in `modules/17_rvideo/samples_large/`, summarised in `modules/17_rvideo/samples.md`.

**Notice.** Three of the numbers above are *measurements of the evaluation*, not of the model:
the judge's own 50.6 % test accuracy, the real-vs-real FD floor of 5.6, and the 1.6-standard-error
gap between the two I2V models. Write those down before the model's numbers, because they decide
which differences in the table are findings and which are noise. The scale-up section is the
worked example: the T2V gain is a finding at eleven standard errors, the I2V gain is not, and the
FD "improvement" from 4.6 to 3.9 is below a floor that itself is 5.6.

---

## Try it

`play` loads `data/rvideo/ckpt/{vae,dit,classifier}.pt` by default
(`bash scripts/download_checkpoints.sh rvideo`, or `python -m nano_everything.rvideo.train release` after your own runs). Give
it a first frame, either a held-out clip id (`test:<id>`, needs the decoded test clips; the GIF then
shows the real continuation in grey) or any image file (centre-cropped and resized to 64×64), and a
caption, or `--text-only`. It samples 32 Euler steps in about 8 s on a CPU, decodes with the VAE,
asks the judge what it sees, and writes `<out>.gif` (banner + given frame in amber | generated in
green | real continuation in grey), `<out>_strip.png` (every 4th frame) and `<out>_frame0.png`
(reusable with `--first-frame`). Captions should name one of the 101 class phrases
(`CLASS_PHRASES`; `class_of_caption` picks the judge's target); anything else is judged without a
target.

```bash
# a held-out clip's first frame + its own caption (real continuation shown for comparison)
python -m nano_everything.rvideo.train play --first-frame test:4206 --text "a person surfing" --cfg 3 \
    --out data/rvideo/play/surf
# the same first frame with a caption that contradicts it
python -m nano_everything.rvideo.train play --first-frame test:1234 --text "a person playing the cello" \
    --out data/rvideo/play/golf_cello
# text only
python -m nano_everything.rvideo.train play --text-only --text "a person playing the drums" --seed 3 \
    --out data/rvideo/play/drums
# your own image as the first frame
python -m nano_everything.rvideo.train play --first-frame data/rvideo/play/golf_frame0.png \
    --text "a person swinging a golf club" --cfg 5 --steps 16 --out data/rvideo/play/golf_png
```

Other knobs: `--steps` (32), `--method euler|heun`, `--cfg` (2.0), `--seed`, `--cpu`,
`--vae/--dit/--classifier`.

**Pasted output (released checkpoints, CPU).**

```
$ python -m nano_everything.rvideo.train play --first-frame test:4206 --text "a person surfing" --cfg 3 --out modules/17_rvideo/samples/play_surf
text: "a person surfing"
first frame: held-out test clip 4206 (Surfing)
checkpoints: data/rvideo/ckpt/vae.pt + data/rvideo/ckpt/dit.pt
sampled 32 euler steps, cfg 3.0, on cpu in 7.4s
judge top-3: Surfing 0.93, FrontCrawl 0.01, Nunchucks 0.00; asked class Surfing p=0.93 OK
first 4 generated frames vs the real continuation: PSNR 16.81 dB (repeat-first-frame 17.93); motion 4.8 vs real 12.2
```

![surfing, I2V](samples/play_surf.gif)

*Figure 3. `play --first-frame test:4206 --text "a person surfing" --cfg 3` with the released 31M
DiT. Amber: the given frame; green: the 33 generated frames; grey: the real continuation. The wave
keeps breaking and the surfer stays on it; the model moves less than the real clip (motion 4.8 vs
12.2), the general tendency of this model, visible in the showcase's median too (6.9 generated vs
6.7 real over all clips, but fast clips are under-shot).*

The same scene through the scaled-up model (`--dit data/rvideo/ckpt/dit_large.pt`, 112M; three
times slower on a CPU, 22 s here): the judge is as sure, the wave moves a little more, and
text-only prompts are where it pulls ahead (0.90 for the drummer below vs 0.91 with the small model
on this one example, 0.67 vs 0.34 top-1 over 512):

```
$ python -m nano_everything.rvideo.train play --first-frame test:4206 --text "a person surfing" --cfg 3 --dit data/rvideo/ckpt/dit_large.pt --out modules/17_rvideo/samples_large/play_surf_large
text: "a person surfing"
first frame: held-out test clip 4206 (Surfing)
checkpoints: data/rvideo/ckpt/vae.pt + data/rvideo/ckpt/dit_large.pt
sampled 32 euler steps, cfg 3.0, on cpu in 22.0s
judge top-3: Surfing 0.88, FrontCrawl 0.01, Nunchucks 0.01; asked class Surfing p=0.88 OK
first 4 generated frames vs the real continuation: PSNR 17.23 dB (repeat-first-frame 17.93); motion 5.9 vs real 12.2
```

![surfing, I2V, dit_large](samples_large/play_surf_large.gif)

*Figure 4. The same first frame and caption through `dit_large`: judge 0.88, motion 5.9 against
the real 12.2.*

```
$ python -m nano_everything.rvideo.train play --first-frame test:1234 --text "a person swinging a golf club" --out modules/17_rvideo/samples/play_golf
judge top-3: GolfSwing 0.84, HorseRiding 0.01, PlayingDaf 0.01; asked class GolfSwing p=0.84 OK
first 4 generated frames vs the real continuation: PSNR 30.21 dB (repeat-first-frame 44.67); motion 1.4 vs real 1.0

$ python -m nano_everything.rvideo.train play --first-frame test:1234 --text "a person playing the cello" --out modules/17_rvideo/samples/play_golf_cello
judge top-3: GolfSwing 0.85, PlayingDaf 0.01, HorseRiding 0.01; asked class PlayingCello p=0.00 MISS
first 4 generated frames vs the real continuation: PSNR 31.01 dB (repeat-first-frame 44.67); motion 0.8 vs real 1.0
```

![golf, I2V](samples/play_golf.gif)
![golf first frame, cello caption](samples/play_golf_cello.gif)

*Figure 5. The most informative pair: the same golfer, two captions ("swinging a golf club"
above, "playing the cello" below). The scene wins: a golf range stays a golf range whatever the
text says, and the judge agrees (0.85 GolfSwing for the "cello" caption).*

In Module 5 the first frame decided *what* and the text decided *where it goes*; here the first
frame decides almost everything and the caption nudges the kind of motion. That is the honest
state of a 31M model trained on 20k clips with class-template captions, and it is also why I2V
beats T2V by so much in the table. (This clip is nearly static, real motion 1.0, which is why
repeat-first scores 44.7 dB here; `--first-frame test:<id>` on a fast clip such as 1546, horses
racing, gives motion 22.8 vs real 32.1 and a blurred pack the judge places only in its top-5.)

```
$ python -m nano_everything.rvideo.train play --text-only --text "a person playing the drums" --seed 3 --out modules/17_rvideo/samples/play_drums_t2v
first frame: none (text only)
sampled 32 euler steps, cfg 2.0, on cpu in 6.6s
judge top-3: Drumming 0.91, PommelHorse 0.00, PlayingFlute 0.00; asked class Drumming p=0.91 OK
```

![drums, text only](samples/play_drums_t2v.gif)

*Figure 6. Text only, "a person playing the drums", seed 3: a dark room, a figure with moving arms
over a kit; the judge is sure (0.91). About a third of text-only samples land on the asked class at
top-1, two thirds in the top-5 (showcase table below).*

**More than one sample.** `modules/17_rvideo/make_showcase.py` ran 160 held-out first frames +
canonical captions (100 classes) and 24 text-only captions with fixed seeds, scored every clip on
four objective checks (judge top-5 contains the class; motion ≥ half the real median; VAE
round-trip of frame 0 ≥ 20 dB; frame 1 within 18 dB of the given frame, i.e. no scene jump) and
kept one passing clip per class, highest judge probability first:

| criterion | I2V (160 clips) | text only (24) |
|---|---|---|
| judge top-1 = caption's class | 49 % | 29 % |
| judge top-5 contains the class | 74 % | 62 % |
| motion ≥ half the real median (3.35) | 76 % | 71 % |
| VAE round-trip of frame 0 ≥ 20 dB | 100 % | — |
| continuity: frame 1 vs given ≥ 18 dB | 80 % | — |
| **all four (top-5 judge)** | **42 %** | **42 %** |
| all four with a strict top-1 judge | 26 % | 25 % |

![showcase gallery](samples/showcase_gallery.gif)

*Figure 7. The scored gallery: the eight kept I2V clips (diving, surfing, horse race, parallel
bars, horse riding, javelin, jet ski, punch; judge 0.80–0.95) and two text-only clips (head
massage 0.56, yo-yo 0.23), chosen by the script, not by hand.*

Every number behind the gallery is in [`samples/showcase.md`](samples/showcase.md). The worst
cases are the instructive part: the "most static" failures are clips whose *real* motion is also
near zero (a pianist, 0.6 vs 0.6), so the global motion floor punishes correct stillness; the
confident confusions are plausible ones (blow-drying hair → brushing teeth, lunges → rowing); the
continuity failures are the fast classes (cliff diving, swing, pole vault), where the model jumps to
a different frame of the same scene rather than continuing. Nothing here is cherry-picked by hand;
the script decides, and the pass rate is the number to quote.

---

## Appendix A: how this maps to the real system

Named systems: Wan 2.1 [4] (Wan-AI, 2025; constants from the `Wan2.1-T2V-1.3B-Diffusers` VAE and
transformer configs and model card), CogVideoX [5] (THUDM, 2024; `CogVideoX-5b` configs and model card), HunyuanVideo [6]
(Tencent, 2024; `hunyuanvideo-community/HunyuanVideo` VAE config), Stable Video Diffusion [7],
Latte [8] and Open-Sora 2.0 [9] as the small-scale / academic DiTs. Verdicts: SAME = the mechanism
matches up to scale; SIMPLIFIED = same mechanism, a real-system detail dropped (what the real one
is); OMITTED = the real system has a component with no counterpart here (why).

| Component | This module (`rvideo/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Data | UCF-101 split 1, 19.9k train clips, 33 frames at 8 fps, 64×64, class-template captions | Wan 2.1: billions of curated videos and images at 480p / 720p, 81 frames at 16 fps; CogVideoX: 35M videos at 480×720, 49 frames at 8 fps; HunyuanVideo: 720p, 129 frames; Latte: UCF-101 / SkyTimelapse / Taichi / FaceForensics at 16 frames, 256² | SIMPLIFIED (13k clips vs millions; 64 px vs 480p+; 4 s vs 5 s) |
| Video VAE | 3-D causal, 4×4×4 (t·h·w), 8 channels, first frame alone, `ChannelRMSNorm`, one ResBlock per stage, base width 64 | Wan-VAE: 3-D causal, `temperal_downsample [F, T, T]` (4×) and `dim_mult [1, 2, 4, 4]` (8× spatial), `z_dim 16`, `base_dim 96`, 2 res blocks per stage, `RMS_norm`, feature cache for chunked encoding; CogVideoX: `AutoencoderKLCogVideoX`, temporal compression 4, 8× spatial, 16 channels, `norm_num_groups 32`, first frame split off before temporal pooling; HunyuanVideo: 4× / 8×, 16 channels, GroupNorm | SAME design; SIMPLIFIED factors (4× not 8× spatial, 8 not 16 channels, one block per stage); chunked cache OMITTED (our clips fit in one pass) |
| VAE objective | L1 + gradient-difference + β KL (eq. 8) | Wan: a 2-D image VAE, then the inflated 3-D causal VAE with L1 + KL + LPIPS (weights 3, 3e-6, 3), then a GAN fine-tune (report §4.1.2); CogVideoX: L1 + LPIPS + KL + a 3-D GAN; HunyuanVideo: L1 + 0.1 LPIPS + 0.05 GAN + 10⁻⁶ KL; Latte: a frozen SD VAE; SVD: the SD VAE with a temporally fine-tuned decoder | SIMPLIFIED (LPIPS and GAN omitted: no external pretrained weights, no discriminator; the GDL term is the stand-in) |
| Latent normalisation | per-channel mean / std from the training latents (eq. 11) | Wan: `latents_mean` / `latents_std` per channel in the VAE config; CogVideoX-5b: one `scaling_factor 0.7`; HunyuanVideo: `scaling_factor 0.476986`; SD: 0.18215 | SAME (Wan); the one-scalar systems are the special case |
| DiT | Module 5's `VideoDiT`: 2×2 latent patches, interleaved 3-D RoPE, QK-norm, adaLN-Zero, in-context text; 31M / 112M | Wan 2.1 1.3B: `patch_size [1, 2, 2]`, 30 layers, 12 heads × 128, `ffn_dim 8960`, `qk_norm rms_norm_across_heads`, cross-attention to umT5 (`text_dim 4096`); CogVideoX-5b: `patch_size 2`, 42 layers, 48 heads × 64, 3-D RoPE, in-context T5-XXL text (226 tokens), expert adaLN; HunyuanVideo: 1×2×2, dual- then single-stream blocks | SAME as Module 5 (see its Appendix A for the per-component verdicts); SIMPLIFIED (in-context text with a learned embedding instead of cross-attention to a frozen encoder) |
| Objective | flow matching, velocity $\epsilon - z_0$, logit-normal $t$, loss on generated latent frames only (eq. 12) | Wan, HunyuanVideo, Open-Sora 2.0: flow matching; CogVideoX: v-prediction DDPM with zero-terminal SNR; SVD: EDM v-prediction | SAME (Wan, HunyuanVideo) |
| Image-to-video | first *pixel* frame → VAE → latent frame 0 (exactly the image's latent, by causality), given clean through the mask channel | Wan-I2V: the first frame followed by 80 black frames, VAE-encoded, plus a 4-channel binary mask that is 1 on latent frame 0 only, both channel-concatenated to the noisy latent, plus a CLIP image embedding via cross-attention (`image2video.py`); CogVideoX-I2V: the noise-augmented image latent, zero-padded in time, channel-concatenated, no mask; SVD: per-frame conditioning latent + CLIP, noise augmentation | SAME mechanism as Wan-I2V minus the CLIP branch (SIMPLIFIED) |
| Text | class-template captions, learned embedding over the base BPE, in context | dense VLM captions; frozen umT5-XXL (Wan), T5-XXL (CogVideoX), MLLM + CLIP (HunyuanVideo) | SIMPLIFIED (templates vs dense captions; from-scratch embedding vs frozen encoder) |
| Sampler | Euler / Heun, 32 steps, clean-frame reset, text CFG 2 | Wan: UniPC (or DPM++), 50 steps (40 for I2V), CFG 5; CogVideoX: DDIM 50 steps, CFG 6; HunyuanVideo: flow Euler 50 steps with guidance distillation | SAME in mechanism |
| Evaluation | in-repo 3-D CNN judge (accuracy, FVD-style distance), PSNR / SSIM-4 vs truth, motion magnitude, repeat-first and random-same-class baselines | VBench [18] and human preference (Wan, CogVideoX, HunyuanVideo); FVD with a Kinetics-pretrained I3D [14] (Latte reports 478 on UCF-101 at 256²) | SIMPLIFIED (no pretrained judge: not comparable to published FVD; baselines added instead) |
| Scale | VAE 20M + judge 8M + DiT 31M (112M), ≈ 3.5 GPU-hours (+ 4.5 h) | Wan 1.3B / 14B, CogVideoX 2B / 5B, HunyuanVideo 13B: thousands of GPU-days | SIMPLIFIED (shrunk only: width, depth, data and steps; nothing structural) |

What is **not** in the table because it is *identical* to Module 5: patchify, `rope_axes`, QK-norm,
adaLN-Zero, the mask channel, logit-normal $t$, `predict_velocity` (CFG), Heun's midpoint reset,
the condition dropout. Those verdicts, including the RoPE frequency-allocation row where Module 5
deliberately departs from Qwen2-VL's layout, are in `modules/05_video/README.md`, Appendix A.

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §2 causal VAE | `diffusers` `autoencoder_kl_wan.py` (`WanCausalConv3d`, `WanRMS_norm`, `WanResample` with `upsample3d`, `feat_cache`); `autoencoder_kl_cogvideox.py` (`CogVideoXCausalConv3d`, `CogVideoXDownsample3D` with the first-frame split) |
| §3 objective | SD's `taming` `LPIPSWithDiscriminator` (the adaptive GAN weight); Wan 2.1 report §4.1 (Wan-VAE design, §4.1.2 its three-stage training) |
| §4 latent DiT | `diffusers` `transformer_wan.py` (`patch_size (1, 2, 2)`, `rope_max_seq_len`); `pipeline_wan_i2v.py` (mask + first-frame latent); `pipeline_cogvideox.py` (`scaling_factor`, `invert_scale_latents`) |
| §5–6 evaluation | `google-research/frechet_video_distance` (the I3D features); VBench's dimension suite [18] |

## Appendix B: extensions

- **LPIPS and the PatchGAN.** The two terms that make SD / Wan reconstructions crisp. Adding a
  PatchGAN (a 3-D conv discriminator, hinge loss, adaptive weight as in SD's
  `LPIPSWithDiscriminator`) is a contained exercise; the GDL term is the no-pretrained-weights
  stand-in.
- **8× spatial compression and 16 channels.** At 64×64 an 8× VAE leaves an 8×8 latent grid and the
  DiT would see 4 patches per frame side; the real factors want ≥ 256-pixel frames.
- **Chunked causal encoding.** Wan's `feat_cache` carries the last two frames between chunks so a
  long video is encoded in constant memory; our clips fit in one pass.
- **A frozen text encoder and dense captions.** 101 phrases cannot teach composition; `"a person
  playing the cello on a beach"` is out of distribution and the model will pick whichever class
  phrase it recognises (`class_of_caption` does the same when choosing the judge's target).
- **Multi-stage resolution / duration training**, tiling for large frames, and distillation to
  few-step samplers.
- **Longer video.** Module 5's `sample_autoregressive` works unchanged on latents (grow the clean
  mask chunk by chunk) but was not evaluated here.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 rvideo_data | 1 | 1 (b) | 2 |
| §2 causal_vae | 4 | 3 (b, c) | 7 |
| §3 vae_objective | 2 | 2 (b) | 4 |
| §4 latent_dit | 3 | 2 (b) | 5 |
| §5 judge | 1 | 1 (b) | 2 |
| §6 evaluation | 1 | 2 (b) | 3 |
| §7 experiments (GPU tests) | 2 | | 2 |
| **Total** | **14** | **11** | **25** |

Code points are earned by the `-k` groups passing with `RVIDEO_IMPL=skeleton`; written points by
matching Appendix D within rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (rvideo_data) part (b): bytes on disk</summary>

One clip is $33 \cdot 3 \cdot 64 \cdot 64 = 405{,}504$ bytes. Train: $19{,}923 \cdot 405{,}504 =
8.08 \times 10^{9}$ B ≈ 8.1 GB (7.5 GiB). Test: $4{,}656 \cdot 405{,}504 = 1.89 \times 10^{9}$ B ≈ 1.9 GB
(1.8 GiB). The latent store holds, per train clip and per mirror image, $\mu$ and $\log\sigma^2$ on
$9 \cdot 8 \cdot 16 \cdot 16 = 18{,}432$ positions in fp16: $2 \cdot 19{,}923 \cdot 2 \cdot 18{,}432 \cdot 2$ B
$= 2.94 \times 10^{9}$ B ≈ 2.9 GB. The mirrored pixel store would be $2 \cdot 8.08 = 16.2$ GB, so the
ratio is $16.2 / 2.94 = 5.5$. It is not 22× because the latent store keeps two tensors ($\mu$ and
$\log\sigma^2$) at two bytes each where the pixel store keeps one byte per value: $22 / (2 \cdot 2) = 5.5$.

</details>

<details><summary>Problem (causal_vae) part (b): compression accounting at production shapes</summary>

Latent frames are $1 + (T - 1) / f_t$; latent side is the pixel side over $f_s$; tokens are latent
frames times $(h / p_s)(w / p_s)$ for $p_t = 1$.

| system | pixel values | latent values | ratio | DiT tokens |
|---|---|---|---|---|
| this module: 33 × 64 × 64, $f_t = f_s = 4$, $z = 8$ | $3 \cdot 33 \cdot 64^2 = 405{,}504$ | $9 \cdot 16 \cdot 16 \cdot 8 = 18{,}432$ | 22 | $9 \cdot 8 \cdot 8 = 576$ |
| Wan 2.1 480p: 81 × 480 × 832, $f_t = 4$, $f_s = 8$, $z = 16$ | $3 \cdot 81 \cdot 480 \cdot 832 = 9.70 \times 10^{7}$ | $21 \cdot 60 \cdot 104 \cdot 16 = 2{,}096{,}640$ | 46 | $21 \cdot 30 \cdot 52 = 32{,}760$ |
| CogVideoX-5b: 49 × 480 × 720, $f_t = 4$, $f_s = 8$, $z = 16$ | $3 \cdot 49 \cdot 480 \cdot 720 = 5.08 \times 10^{7}$ | $13 \cdot 60 \cdot 90 \cdot 16 = 1{,}123{,}200$ | 45 | $13 \cdot 30 \cdot 45 = 17{,}550$ |

The naive ratio $f_t f_s^2 \cdot 3 / z$ would be 24 for us and 48 for Wan and CogVideoX; the
first frame kept alone makes the temporal factor $81 / 21 = 3.86$ (Wan), $49 / 13 = 3.77$
(CogVideoX) and $33 / 9 = 3.67$ (ours) instead of 4. Full attention over the video tokens costs
$\propto N^2$ per layer, so Wan's clip costs $(32{,}760 / 576)^2 = 3.2 \times 10^{3}$ times ours per
layer (and $32{,}760 / 576 = 57$ times as much in the linear parts); that factor, not the parameter
count, is why production video DiTs are trained with sequence parallelism and why their VAEs
compress 8× in space.

</details>

<details><summary>Problem (causal_vae) part (c): why latent frame 0 is an image latent</summary>

Call a map $F$ on frame sequences *causal* if output frame $t$ depends only on input frames
$\le t$. (1) Eq. 2 is causal: $y_t$ reads $x_{t-i}$ for $i \ge 0$ only. (2) Eq. 3 is causal because it
acts at a single position $(t, h, w)$. (3) SiLU and the $1 \times 1 \times 1$ skip act per position.
(4) If $F$ and $G$ are causal then $G \circ F$ is causal: output $t$ of $G$ reads outputs $\le t$ of $F$,
each of which reads inputs $\le t$. (5) Residual sums of causal maps are causal. So the stem and
every `ResBlock3d` / `SpatialDown` are causal, and output frame 0 of each depends on input frame 0
alone. (6) Eq. 4 sends output 0 to input 0 unchanged, so `TemporalDown` preserves the property
"output 0 is a function of input 0". (7) The encoder is a composition of maps of kinds (1)–(6);
therefore latent frame 0 (and its $\mu_0, \log\sigma_0^2$) is a function of pixel frame 0 only. The
same argument through eq. 5 gives the decoder's triangle in Figure 2.

With a GroupNorm encoder the statistics of frame 0 would include frames $1 \dots 32$, so "latent
frame 0" of a training clip would carry a summary of the true continuation; the I2V model would
learn to read that summary (and train to a lower loss than ours), then at inference receive a
latent computed from the single given frame, whose statistics encode nothing about the future, and
produce the wrong motion.

</details>

<details><summary>Problem (vae_objective) part (b): the KL term and its weight</summary>

For $q = \mathcal N(\mu, \sigma^2)$ and $p = \mathcal N(0, 1)$,
$\log q(z) = -\tfrac12 \log(2\pi\sigma^2) - \tfrac{(z - \mu)^2}{2\sigma^2}$ and
$\log p(z) = -\tfrac12 \log(2\pi) - \tfrac{z^2}{2}$. Taking the expectation under $q$:
$\mathbb E_q[(z - \mu)^2] = \sigma^2$ and $\mathbb E_q[z^2] = \mu^2 + \sigma^2$, so

```math
\text{KL} = -\tfrac12 \log \sigma^2 - \tfrac12 + \tfrac12 (\mu^2 + \sigma^2) = \tfrac12 \big(\mu^2 + \sigma^2 - 1 - \log\sigma^2\big),
```

which is eq. 9. Checks: $\mu = 1, \sigma^2 = 1$ gives $\tfrac12 (1 + 1 - 1 - 0) = 0.5$; $\mu = 0,
\sigma^2 = 4$ gives $\tfrac12 (4 - 1 - \log 4) = 0.807$. At the end of the reference run the KL term
contributed $10^{-4} \cdot 4.29 = 4.3 \times 10^{-4}$ to a total of $0.039$, about 1.1 %: a regulariser,
not a bottleneck. As $\beta \to \infty$ the encoder is pushed to $\mu \to 0$, $\sigma \to 1$ for every
element (posterior collapse: the latent carries no information and the decoder outputs the mean
clip); as $\beta \to 0$ the model becomes a plain autoencoder with $\sigma \to 0$ and an arbitrary,
spiky latent distribution that the diffusion model then has to fit, with no guarantee that nearby
latents decode to nearby videos.

</details>

<details><summary>Problem (latent_dit) part (b): DiT FLOPs against measured wall-clock</summary>

Per-token matmul parameters per block: released DiT $4 \cdot 384^2 + 3 \cdot 384 \cdot 1024 = 589{,}824 +
1{,}179{,}648 = 1{,}769{,}472$, times 10 layers $= 1.77 \times 10^{7}$; `dit_large` $4 \cdot 640^2 + 3 \cdot
640 \cdot 1728 = 1{,}638{,}400 + 3{,}317{,}760 = 4{,}956{,}160$, times 14 $= 6.94 \times 10^{7}$. Tokens per
step: $64 \cdot 600 = 38{,}400$. Matmul FLOPs per step $= 6 \cdot P \cdot 38{,}400$: $4.08 \times 10^{12}$ and
$1.60 \times 10^{13}$. Attention per step $= 12 N^2 d \cdot n_\text{layers} \cdot 64$: $12 \cdot 360{,}000 \cdot
384 \cdot 10 \cdot 64 = 1.06 \times 10^{12}$ and $12 \cdot 360{,}000 \cdot 640 \cdot 14 \cdot 64 = 2.48 \times
10^{12}$.

| model | FLOPs / step | total FLOPs | achieved TFLOP/s | MFU (989 TFLOP/s peak) |
|---|---|---|---|---|
| `dit` (31M), 40k steps in 90.6 min = 5,436 s | $5.1 \times 10^{12}$ | $2.1 \times 10^{17}$ | 38 | 3.8 % |
| `dit_large` (112M), 60k steps in 213.2 min = 12,792 s | $1.8 \times 10^{13}$ | $1.1 \times 10^{18}$ | 87 | 8.8 % |

The large model does $18.5 / 5.14 = 3.6$ times the work per step but its steps take only
$7.37 / 4.69 = 1.6$ times longer, because at 5 TFLOP per step on a shared GPU the small model is
bound by kernel launches, the per-step CPU work and the periodic evaluation rather than by
arithmetic (3.8 % MFU), so most of the extra FLOPs of the large model are absorbed by idle time the
small one was wasting. Neither run is near the peak; both are small-model regimes where a fused
attention kernel and CUDA graphs would matter more than the parameter count.

</details>

<details><summary>Problem (judge) part (b): how sure is the judge?</summary>

With $n = 512$: $\text{SE}(0.510) = \sqrt{0.510 \cdot 0.490 / 512} = 0.0221$, $\text{SE}(0.545) =
\sqrt{0.545 \cdot 0.455 / 512} = 0.0220$; the difference $0.035$ over $\sqrt{0.0221^2 + 0.0220^2} = 0.031$
is 1.1 standard errors of the difference (1.6 standard errors of a single proportion, the figure
quoted in §7). T2V: $\text{SE}(0.340) = 0.0209$, $\text{SE}(0.674) = 0.0207$; the difference $0.334$ over
$0.029$ is 11 standard errors. Report the T2V gain as a finding and the I2V gain as "consistent
with no change" (a paired comparison on the same 512 clips would tighten the second interval, but
not by the factor needed). For scale, the judge's own accuracy, $0.506$ on $4{,}656$ clips, has a
standard error of $0.0073$.

</details>

<details><summary>Problem (evaluation) part (b): the Fréchet distance of diagonal Gaussians and the real-vs-real floor</summary>

If $\Sigma_1$ and $\Sigma_2$ are diagonal they commute, so $\Sigma_1^{1/2} \Sigma_2 \Sigma_1^{1/2} =
\Sigma_1 \Sigma_2 = \mathrm{diag}(\sigma_{1k}^2 \sigma_{2k}^2)$ and its square root is
$\mathrm{diag}(\sigma_{1k} \sigma_{2k})$. Eq. 14 becomes

```math
\|\mu_1 - \mu_2\|^2 + \sum_k \big(\sigma_{1k}^2 + \sigma_{2k}^2 - 2 \sigma_{1k} \sigma_{2k}\big)
= \|\mu_1 - \mu_2\|^2 + \sum_k (\sigma_{1k} - \sigma_{2k})^2 .
```

For $\mathcal N(0, I)$ against $\mathcal N((3, 0), \mathrm{diag}(1, 4))$: $3^2 + 0^2 + (1 - 1)^2 +
(1 - 2)^2 = 9 + 1 = 10$. For two independent samples of size $n$ from one distribution with
covariance $\Sigma$, $\hat\mu_1 - \hat\mu_2$ has mean 0 and covariance $2\Sigma / n$, so
$`\mathbb E \|\hat\mu_1 - \hat\mu_2\|^2 = 2 \mathrm{tr}(\Sigma) / n`$; the covariance term adds a
further positive bias of the same $1 / n$ order (the sample covariances differ by $O(1/\sqrt n)$ per
entry over $D^2 = 384^2$ entries). The floor therefore falls like $1 / n$ and is not noise that
averages out but a bias: FD values at different $n$ are not comparable, which is why the table
measures the floor at the same $n = 512$ and reads every FD against 5.6 rather than against 0.

</details>

## References

1. K. Soomro, A. R. Zamir, M. Shah. *UCF101: A Dataset of 101 Human Actions Classes From Videos in The Wild.* CRCV-TR-12-01, arXiv:1212.0402, 2012. https://arxiv.org/abs/1212.0402
2. D. P. Kingma, M. Welling. *Auto-Encoding Variational Bayes.* arXiv:1312.6114, 2013. https://arxiv.org/abs/1312.6114
3. R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022. https://arxiv.org/abs/2112.10752
4. Team Wan (A. Wang et al.). *Wan: Open and Advanced Large-Scale Video Generative Models.* arXiv:2503.20314, 2025. https://arxiv.org/abs/2503.20314
5. Z. Yang et al. *CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer.* ICLR 2025. https://arxiv.org/abs/2408.06072
6. W. Kong et al. *HunyuanVideo: A Systematic Framework For Large Video Generative Models.* arXiv:2412.03603, 2024. https://arxiv.org/abs/2412.03603
7. A. Blattmann et al. *Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets.* arXiv:2311.15127, 2023. https://arxiv.org/abs/2311.15127
8. X. Ma et al. *Latte: Latent Diffusion Transformer for Video Generation.* TMLR 2025. https://arxiv.org/abs/2401.03048
9. Z. Zheng et al. *Open-Sora 2.0: Training a Commercial-Level Video Generation Model in $200k.* arXiv:2503.09642, 2025. https://arxiv.org/abs/2503.09642
10. M. Mathieu, C. Couprie, Y. LeCun. *Deep multi-scale video prediction beyond mean square error.* ICLR 2016. https://arxiv.org/abs/1511.05440
11. R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric.* CVPR 2018. https://arxiv.org/abs/1801.03924
12. P. Esser, R. Rombach, B. Ommer. *Taming Transformers for High-Resolution Image Synthesis.* arXiv:2012.09841, 2020. https://arxiv.org/abs/2012.09841
13. M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, S. Hochreiter. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.* NeurIPS 2017. https://arxiv.org/abs/1706.08500
14. T. Unterthiner et al. *Towards Accurate Generative Models of Video: A New Metric & Challenges.* arXiv:1812.01717, 2018. https://arxiv.org/abs/1812.01717
15. D. Tran, L. Bourdev, R. Fergus, L. Torresani, M. Paluri. *Learning Spatiotemporal Features with 3D Convolutional Networks.* arXiv:1412.0767, 2014. https://arxiv.org/abs/1412.0767
16. W. Peebles, S. Xie. *Scalable Diffusion Models with Transformers.* arXiv:2212.09748, 2022. https://arxiv.org/abs/2212.09748
17. P. Esser et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis.* arXiv:2403.03206, 2024. https://arxiv.org/abs/2403.03206
18. Z. Huang et al. *VBench: Comprehensive Benchmark Suite for Video Generative Models.* arXiv:2311.17982, 2023. https://arxiv.org/abs/2311.17982
19. L. Yu et al. *MAGVIT: Masked Generative Video Transformer.* CVPR 2023. https://arxiv.org/abs/2212.05199
