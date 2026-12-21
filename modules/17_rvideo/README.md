# Module 17: Real Video — Text + Image → Video in the Latent Space of a 3-D Causal VAE

*Part of [nano-everything](../../README.md), module 17. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

Module 5 (`modules/05_video/README.md`) built a complete video diffusion transformer — spacetime
patches, interleaved 3-D RoPE, QK-norm, adaLN-Zero, flow matching, first-frame conditioning
through a mask channel, text CFG, Euler/Heun with clean-frame reset — and then diffused 32×32
Moving-MNIST *pixels* with it, because pixels have exact oracles. Its Appendix A marks exactly
one row SIMPLIFIED on the model side: "pixels instead of a 3-D causal VAE latent". This module
closes that row. You keep Module 5's `VideoDiT` untouched (imported, not copied), train the two
things every production video model wraps around it — a **3-D causal VAE** of the Wan 2.1 /
CogVideoX design and a **real dataset** (UCF-101, 101 human actions, 13 320 clips) — and put the
DiT to work on `(9, 8, 16, 16)` latents instead of pixels. Because real video is stochastic,
there is no exact oracle any more, so the second half of the module is about measuring
honestly: an in-repo action classifier as a judge, an FVD-style distance you can trust only
within one table, continuation PSNR against two dumb baselines, and a motion statistic that
exposes a model that just copies the first frame. Budget: one day of implementation if you do
every section, about 3.5 GPU-hours of training on one H200 (VAE 1.1 h, judge 0.4 h, DiT 1.5 h, encode +
evaluation + showcase 0.5 h; add 1.3 h for the optional wider DiT run and 4.5 h for the 105M scale-up reported below).

At this scale the samples are blurry 64×64 clips, not footage. What you should expect, and what
the released checkpoints deliver, is coherent motion of the right kind — a figure that keeps
swinging the racket, water that keeps moving, a drummer whose arms move — that a judge trained
on the real clips recognises well above chance. The goal is the mechanism and the measurement,
not quality parity with a 14B model.

---

## 0. Why a researcher should build this

| Idea | Where else it shows up |
|---|---|
| Latent diffusion: a VAE compresses 405k pixel values into 18k latent values before the DiT sees them | Stable Diffusion → SD3 / FLUX, every video model, audio latent diffusion |
| **Causal** 3-D convolutions and a per-position norm (a GroupNorm over time would leak the future) | Wan-VAE, CogVideoX-VAE, HunyuanVideo-VAE; streaming codecs (Module 11); any encoder that must run online |
| The first frame encoded alone, so latent frame 0 is an *image* latent | why image-to-video is a one-line change on top of text-to-video in Wan-I2V / CogVideoX-I2V |
| Per-channel latent normalisation before diffusion | SD's `scaling_factor`, Wan's `latents_mean/std`; the same issue as feature scaling in any generative head |
| A VAE objective without a GAN, and what that costs | the reason real VAEs add LPIPS and a PatchGAN; the same trade-off as in Module 11's codec |
| Judge-based evaluation (accuracy on generated data, Fréchet distances in judge features) and its failure modes | FID / FVD / CLIPScore / "LLM-as-judge": every metric that depends on another model |
| Baselines that a static or copying model cannot beat (motion magnitude, random same-class clip) | any sequence-prediction evaluation where "repeat the last input" is a strong baseline |

The DiT is the one from Module 5, and its tests still pass without change. The only thing the
DiT learns here is `VideoDiTConfig(frame_size=16, num_frames=9, channels=8)` (§4). Everything
else in this module is the machinery that real systems wrap around that core.

---

## 1. Setup

```
nano_everything/rvideo/skeleton.py    ← you implement this (docstrings are the spec)
nano_everything/rvideo/reference.py   ← full solution; peek only after a section passes
nano_everything/rvideo/prepare.py     ← download UCF-101 once, decode to uint8 tensors (CPU, ~3 min)
nano_everything/rvideo/train.py       ← train-vae / train-classifier / encode / train / release / eval / play
nano_everything/video/reference.py    ← Module 5's DiT, flow-matching pieces and metrics (imported, unchanged)
modules/17_rvideo/make_skeleton.py    ← regenerates the skeleton from the reference
modules/17_rvideo/make_showcase.py    ← scored gallery: 160 held-out first frames through the model, judged
modules/17_rvideo/test_rvideo.py               ← the grader, one test group per section
modules/17_rvideo/README.md            ← this handout
modules/17_rvideo/samples.md             ← metrics tables with baselines + sample GIFs written by `eval`
modules/17_rvideo/samples/               ← GIFs from `eval`, `play` and the showcase
```

```bash
RVIDEO_IMPL=skeleton  python -m pytest modules/17_rvideo/test_rvideo.py -k "causal"   # grade a section
RVIDEO_IMPL=reference python -m pytest modules/17_rvideo/test_rvideo.py               # tests pass on the solution
```

Tests run on CPU in a few seconds on tiny models (16×16 frames, 9 frames, 4-channel latents).
Two GPU-marked tests train a tiny VAE for 300 steps and score the released checkpoints
(`data/rvideo/ckpt/{vae,dit,classifier}.pt`) if they exist. Training needs the decoded clips in
`data/rvideo/` (§1); the tests need nothing.

Models trained in this module: VAE 19.9M parameters (`channels (64, 128, 256)`, 8 latent
channels), judge 8.0M (a 3-D CNN, width 48), DiT 31.0M (`d_model 384`, 10 layers, 6 heads, 576
latent tokens of 2×2 patches + 24 text tokens). Data: `(N, 33, 3, 64, 64)` uint8, 19 923 train /
4 656 test clips.

---

## §1 Data: UCF-101 into tensors, class names into captions

**Background.** UCF-101 (Soomro, Zamir & Shah 2012; [crcv.ucf.edu/data/UCF101.php](https://www.crcv.ucf.edu/data/UCF101.php))
is 13 320 YouTube clips of 101 human actions at 320×240, 25 fps, 1–30 s, grouped into 25
"groups" per class that share a source video; it is distributed for research use and is the
classic small-scale video-generation benchmark (VideoGPT, TATS, StyleGAN-V, PVDM, Latte, MAGVIT
all report FVD on it). We download the unaltered zip mirror
[huggingface.co/datasets/quchenyuan/UCF101-ZIP](https://huggingface.co/datasets/quchenyuan/UCF101-ZIP)
(the official site serves a `.rar` over a certificate that most clients reject) plus the official
`UCF101TrainTestSplits-RecognitionTask` lists, and use **split 1**: groups 8–25 train, 1–7 test, so a
source video never straddles the split.

Each video is decoded once with PyAV, resampled from 25 fps to **8 fps** (the nearest source frame
to `k / 8` s), centre-cropped to a square and resized to **64×64** with an antialiased bilinear
filter, and cut into **33-frame windows** (4.1 s): train windows hop by 16 frames (half overlap),
test windows do not overlap. 33 is not an accident: a 4× causal temporal VAE that encodes the
first frame alone maps `1 + 4k` frames to `1 + k` latent frames, so 33 → 9 (CogVideoX uses 49 → 13,
Wan 81 → 21 for the same reason). 2 582 videos are shorter than 4.1 s and yield nothing; the rest
give 19 923 train and 4 656 test clips, stored as memory-mapped `uint8 (N, 33, 3, 64, 64)` under
`data/rvideo/` (7.5 GB + 1.8 GB). Training reads them from memory; nothing is decoded in the loop.

Captions come from the class name through a hand table of 101 phrases (`CLASS_PHRASES`:
`PlayingCello → "playing the cello"`, `BabyCrawling → "*a baby crawling on the floor"`, the `*` marking a
complete noun phrase) and five templates (`"a person {p}"`, `"someone {p}"`, `"a video of a person
{p}"`, `"{p}, filmed from a fixed camera"`, `"footage of a person {p}"`; four for noun phrases). Variant
0 is the canonical caption used at evaluation. `class_of_caption` inverts the templates by longest
phrase match so `play` knows which class to ask the judge about. Captions are tokenised with the
base model's TinyStories BPE and padded to 24 tokens (the longest is 19), exactly as in Module 5.
SIMPLIFIED: real systems caption every clip densely with a VLM (Wan, HunyuanVideo, CogVideoX's
"dense caption pipeline"); 101 class phrases × 5 templates is the smallest caption space in which
"did it follow the text" still has a measurable answer (§5).

**Spec.** `resample_indices(num_src, src_fps, dst_fps)` (nearest frame, `floor((n − 1) · dst / src) + 1`
targets), `windows(num_frames, length, stride)`, `center_crop_resize(frames (T, H, W, 3) uint8, size)`
→ `(T, 3, size, size) uint8`. `camel_to_words`, `class_phrase`, `caption`, `all_captions`,
`class_of_caption` and `ClipDataset` (memory-mapped reads, sorted for speed, order restored) are
provided.

> **Problem (rvideo_data): 1 point**
> ```bash
> RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "resample or windows or crop or dataset or captions"
> ```
> The crop test puts a black/white edge at the centre column of a 320-wide frame and checks it
> stays in the centre after cropping; the resample test pins `round(3.75 k)` for 30 → 8 fps.

**Notice.** The decode pass is the only place in this module where a wrong choice is
invisible to every test and fatal to every result: sample frames at the wrong rate and the
"motion" the DiT learns is a different physical speed; crop off-centre and every caption about
a person is about a wall. Decode once, look at a dozen clips with your eyes (`play --first-frame
test:<id>` shows the real continuation next to the generation), then never touch it again.

---

## §2 A 3-D causal VAE

**Background.** Stable Diffusion's insight — diffuse in the latent space of a VAE and let a
convolutional decoder paint the pixels — is what makes video diffusion affordable at all: Wan
2.1's VAE turns an 81×480×832 clip into 21×60×104×16 latents, 384× fewer numbers than pixels. The
video VAEs that followed SD's (CogVideoX's `AutoencoderKLCogVideoX`, Wan-VAE, HunyuanVideo's) share one
design, which you build here at 4× spatial / 4× temporal compression:

1. **Causal 3-D convolutions.** `nn.Conv3d` over `(C, T, H, W)` with `k_t − 1` frames of zero padding on
   the *left* only, so output frame `t` sees inputs `≤ t`. Spatial padding stays symmetric. Why
   causal? So the encoder can process an arbitrarily long video chunk by chunk with a cache of the
   last two frames (Wan's `feat_cache`, OMITTED here), and — the reason that matters for this
   module — so that **the first frame is encoded alone**: latent frame 0 depends on pixel frame 0
   and nothing else, which makes the VAE an *image* VAE on its first frame.
2. **Per-position normalisation.** SD's VAE uses GroupNorm, whose statistics are averaged over the
   whole `(T, H, W)` volume; in a video encoder that silently feeds every frame's statistics into
   every other frame and breaks causality without changing a single shape. Wan-VAE's `RMS_norm`
   normalises over channels at each position; that is `ChannelRMSNorm`.
3. **Temporal down/up-sampling with a first-frame special case.** `TemporalDown` passes frame 0
   through untouched and convolves frames `1..2k` with a `(3, 1, 1)` kernel at stride 2 and no
   padding, so output `j` sees frames `2j, 2j + 1, 2j + 2`: the pair it summarises plus one frame of
   past context, never the future. Two of them give `1 + (T − 1)/4` latent frames. `TemporalUp` is
   Wan's `upsample3d`: a causal conv to `2C` channels, latent frame 0 passed through, every later
   latent frame split into two pixel-rate frames. CogVideoX does the same with the first frame split
   off before an average pool.
4. **Spatial 4×** through two stride-`(1, 2, 2)` causal convs (down) and nearest-neighbour ×2 + conv
   (up), the SD/Wan way. 8 latent channels (Wan, CogVideoX, Hunyuan: 16). Compression:
   `3·33·64·64 / (8·9·16·16) = 22×` (Wan: 48×).

Encoder: `stem → [Res, SpatialDown]@64 → [Res, TemporalDown, SpatialDown]@32 → [Res, TemporalDown]@16 →
Res → norm, silu, conv → (μ, log σ²)`, one `ResBlock3d` per stage (Wan: two, four stages, base width
96). The decoder mirrors it. Public tensors are `(B, T, C, H, W)` in `[0, 1]` like the DiT's;
internally the model is channel-first on `2x − 1`.

**Spec.** `CausalConv3d.forward`, `ChannelRMSNorm.forward`, `ResBlock3d.forward`,
`TemporalDown.forward` (a single frame passes through: an image), `TemporalUp.forward`,
`CausalVAE.encode` / `decode`, `reparameterize`, `latent_frame_of(t)` (`0 → 0`, `t ≥ 1 → 1 + (t − 1)//4`).

> **Problem (causal_vae): 4 points**
> ```bash
> RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "causal_conv or rmsnorm or temporal_down or vae_shapes or encoder_is_causal or first_frame or decoder_is_causal or reparameterize"
> ```
> The causality tests perturb pixel frame `t` and demand *bit-identical* latents before
> `latent_frame_of(t)` (and a change at it); perturb latent frame `j` and demand identical pixel frames
> before `4j − 3`. `test_first_frame_is_encoded_alone_like_an_image` encodes `x[:, :1]` and compares it
> with latent frame 0 of the full clip to `1e-5`. The RMSNorm test changes frame 1 and checks frame 0's
> output is untouched — the test a GroupNorm fails.

**Notice.** The first-frame special case is the whole reason image-to-video is cheap in the
Wan / CogVideoX family. In §4 the DiT conditions on latent frame 0 through Module 5's clean mask,
and because of causality that latent *is* the given image and contains no information about the
future. With a non-causal VAE (or a GroupNorm) the "first frame latent" of a training clip would
already encode the true continuation: the model would learn to read it, train beautifully, and
fail at inference where that information does not exist. Causality tests are cheap; this bug is not.

---

## §3 What the VAE is trained to match

**Background.** SD's VAE objective is `L1 + LPIPS + λ_adv · PatchGAN + 10⁻⁶ · KL`; Wan-VAE trains in
three stages (L1 + KL, then + LPIPS, then + GAN). LPIPS needs a pretrained VGG and the GAN a
discriminator and a second optimiser — this module trains **no external pretrained weights** and
omits both, which is the honest reason its reconstructions are soft. In their place: the
**gradient-difference loss** (Mathieu, Couprie & LeCun 2016), `| |∇x| − |∇y| |` averaged over the `w`, `h`
and `t` finite differences, which penalises blurred edges and smeared motion that L1 tolerates
(weight 1), plus the KL term with a small weight (`β = 10⁻⁴` on per-element means; SD's `10⁻⁶` is on
sums, the same order of magnitude) — small enough that the KL acts as a smoothness prior rather than
a bottleneck; the latent scale is then fixed afterwards by normalisation (§4), exactly as SD and Wan do.

The baseline every learned codec must beat is the non-learned one at the same compression:
`bilinear_baseline` keeps frame 0 and every 4th frame, downsamples 4× with an antialiased bilinear
filter and upsamples back (bilinear in space, nearest in time). On the test clips it scores 20.0 dB
PSNR / 0.566 SSIM.

**Spec.** `kl_divergence(mu, logvar)` (mean over elements of `½(μ² + σ² − 1 − log σ²)`),
`gradient_difference_loss(x, y)`, `vae_loss(...) → {total, l1, gdl, kl}`, `bilinear_baseline(video)`.

> **Problem (vae_objective): 2 points**
> ```bash
> RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "gradient_difference or loss_terms or bilinear or kl"
> ```
> GDL must be exactly 0 for identical inputs and for a constant offset, larger for a flat image
> than for a blurred one; the KL test pins `KL(N(1, 1) || N(0, 1)) = 0.5`.

**Notice.** Read the VAE's loss curve with the same suspicion as a flow-matching loss. L1 keeps
falling as the decoder learns to hedge toward the blurry mean; PSNR follows L1 and rewards the
same hedge. SSIM and the GDL term are the ones that move when edges come back. The training
section reports all three, against the bilinear baseline, and the samples section shows the
reconstructions next to the originals: that is the only honest evaluation of a VAE trained without
a perceptual judge.

---

## §4 The latent DiT: one config change, two function bodies

**Background.** Module 5's `VideoDiT` takes `x_t (B, T, C, S, S)` and a clean mask; nothing in it knows
about pixels. `latent_dit_config` builds `VideoDiTConfig(frame_size=16, num_frames=9, channels=8,
patch=2)` from the VAE config, and that is the entire architectural change: 9 × 8 × 8 = 576 latent
tokens of `2×2×8` values each, plus 24 text tokens, interleaved 3-D RoPE over `(t, h, w)` of the latent
grid, adaLN-Zero on the flow time, the mask channel for clean latent frames. This is also the
real systems' layout: Wan and HunyuanVideo patchify latents `1×2×2`, CogVideoX `2×2`.

Two things do change, and both are about the *space* the flow runs in:

1. **Latent normalisation.** Module 5 mapped pixels `[0, 1] → [−1, 1]` with `to_flow` so the data
   matched the unit-variance noise. VAE latents have arbitrary per-channel scale (ours: per-channel std 0.65–1.43
   before normalisation, means up to 0.36), so the DiT works on `(z − μ_c) / σ_c` with statistics
   computed once over the training latents: `LatentStats`, Wan's `latents_mean` / `latents_std` (SD's
   single `scaling_factor = 0.18215` is the one-channel version).
2. **No clamping.** `flow_matching_loss` and `sample` in Module 5 call `to_flow` / `from_flow`, and
   `from_flow` *clamps* to `[0, 1]` — correct for pixels, destructive for latents. `latent_flow_loss`
   and `sample_latent` are those two functions with the pixel mapping removed; everything else
   (logit-normal `t`, `x_t = (1 − t) z₀ + t ε`, velocity target `ε − z₀`, clean frames entering as `z₀`
   and excluded from the loss, Euler / Heun with clean-frame reset, CFG through `predict_velocity`)
   is imported.

Training the DiT then needs the dataset only once more: `encode` runs every clip (and its mirror
image) through the frozen VAE and stores `μ, log σ²` as fp16 — 2 × 19 923 clips × 9 × 8 × 16 × 16 values, 2.9 GB
instead of 15 GB of mirrored pixels — and each step re-samples `z = μ + σ ε` (the standard "sample the
posterior" recipe). The VAE is loaded during DiT training only to decode the periodic evaluation.

`LatentVideoModel` glues VAE, stats and DiT together for sampling. For I2V it encodes the given
pixel frame through the VAE as a one-frame clip (`encode_first_frame`: a `(B, 1, 3, 64, 64)` video),
places the normalised latent in frame 0 and sets `clean_mask[:, 0]`; after sampling it decodes and
returns the given frame bit-for-bit as frame 0, like Module 5. For T2V the clean mask is empty.

**Spec.** `latent_dit_config`, `latent_flow_loss`, `sample_latent`, `LatentVideoModel.encode_first_frame`.
`LatentStats` and `LatentVideoModel.generate` are provided.

> **Problem (latent_dit): 3 points**
> ```bash
> RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "latent_dit_config or latent_stats or latent_flow or sample_latent or generate"
> ```
> `test_sample_latent_recovers_z0_and_keeps_clean_frames_without_clamping` uses latents of magnitude
> ≈ 6 with an oracle velocity and a spy that demands the clean frame at *every* call: a sampler that
> clamps, or that re-imposes the condition only at the end, fails. Heun must make `2·steps − 1` calls.

**Notice.** Diffusing in a learned latent space adds a second model whose errors the first one
cannot see. A DiT loss of 0.30 in normalised-latent units says nothing about pixels until the
decoder has had its say, and a decoder trained only on *real* latents is asked at inference to
decode *generated* ones, which lie slightly off the manifold. This is why every evaluation in §6 is
on decoded pixels, and why the showcase checks the VAE round-trip of frame 0 separately from the
generation: when a sample looks wrong you need to know which of the two models to blame.

---

## §5 The judge: an action classifier trained on the real clips

**Background.** Without an oracle, "did the model generate a person playing the cello" needs a
model that knows what cello playing looks like. Real video papers borrow one — an I3D pretrained
on Kinetics for FVD (Unterthiner et al. 2018), CLIP for text alignment, VBench's bag of judges —
and inherit that judge's blind spots. This module trains its own: `ActionClassifier`, a 3-D CNN
(stem `(3, 5, 5)` stride `(1, 2, 2)`, three pre-activation residual blocks with stride 2 in all axes,
widths 48 → 96 → 192 → 384, global pooling, dropout 0.3, a linear head over 101 classes), trained on
the train clips with flips, ±4-pixel translations and label smoothing. Its test accuracy is
reported *first*, because every judgement below is only as good as it is.

Two uses. (i) **Accuracy on generated clips** given their caption's class: an I2V model that
copies the first frame will score close to the real clips' accuracy on this metric (a still frame
of a cello is a cello), which is why it is never shown without the motion statistic. (ii) Its
**penultimate features** define the Fréchet distance of §6.

**Spec.** `ActionClassifier.features` (pre-activation blocks, BN-SiLU, global average pool),
`judge(classifier, video, labels)` → top-1 / top-5, per-clip predictions, `p(asked)`, features.

> **Problem (judge): 1 point**
> ```bash
> RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "classifier or judge"
> ```

**Notice.** The judge sees exactly what the generator produces — 33 frames at 8 fps, 64×64 — and
nothing else; a Kinetics I3D would be evaluated hundreds of pixels out of its training
distribution. That is the argument for an in-repo judge. The argument against it is in §6:
distances in its feature space are not comparable to anyone else's numbers. Both are true.

---

## §6 Evaluation with baselines instead of oracles

**Background.** Five numbers, each with the baseline that would expose a specific failure:

| metric | catches | baselines in every table |
|---|---|---|
| VAE PSNR / SSIM on held-out clips | a codec that is not worth its compression | bilinear 4×/4× (§3) |
| judge top-1 / top-5 on generated clips | wrong action, garbage | real clips (ceiling), 1/101 chance, repeat-first-frame (a still is often enough), random real clip of the class |
| **FVD-style** Fréchet distance in judge features vs real test clips | wrong distribution (blur, flicker, mode collapse) | real *train* clips vs real test (the floor), VAE reconstruction (what the decoder costs) |
| PSNR / SSIM of generated frames 1–4 vs the true continuation (I2V) | a model that ignores the first frame | repeat-first-frame, random same-class clip (the same first frame, someone else's future) |
| motion magnitude: mean abs frame difference in grey levels | a model that copies the first frame | real clips, repeat-first-frame (= 0) |

`frechet_distance` is FID's formula, `‖μ₁ − μ₂‖² + tr(Σ₁ + Σ₂ − 2(Σ₁Σ₂)^{1/2})`, computed in float64
with the trace of the matrix square root taken as the sum of square-rooted eigenvalues of the
symmetric `Σ₁^{1/2} Σ₂ Σ₁^{1/2}` — no `scipy.linalg.sqrtm`, no complex round-off. With ≥ 500 clips per
side and 384-d features the covariance is well conditioned. It is labelled FVD-*style*
everywhere: the real FVD uses a Kinetics-pretrained I3D on 224×224 and is comparable across papers;
this one is comparable only between rows of the same table.

**Spec.** `frechet_distance(f1, f2)`, `motion_magnitude(video)` (× 255), `repeat_first_frame`,
`random_same_class` and `continuation_scores` are provided.

> **Problem (evaluation): 1 point**
> ```bash
> RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "frechet or motion"
> ```
> The Fréchet test compares against the closed form for diagonal Gaussians (`9 + 1 = 10` for
> `N(0, I)` vs `N((3, 0), diag(1, 4))`) on 20 000 samples.

**Notice.** The random-same-class baseline is the one to watch in the I2V table. It shares the
first frame with the model's output, so it scores the same on any metric that only looks at frame
0, and it is a *real* clip of the right action, so the judge likes it and it has natural motion.
A model that beats it on PSNR-4 has used the first frame; a model that beats it on judge accuracy
has used the caption; a model that matches its motion has not collapsed to stills. None of the
three follows from a lower training loss.

---

## Training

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
sample from {0, 1, 1, 1} (one model for T2V and I2V) and drops the caption with probability 0.1 for
CFG, exactly Module 5's recipe.

**What happened: the VAE (one H200 shared with another job, 5.5 it/s, batch 8, 64 min).**
PSNR / SSIM of the mean-latent reconstruction on 256 held-out clips; the bilinear 4×/4× baseline
scores 20.00 dB / 0.566 on the same clips.

| step | 1 000 | 2 000 | 4 000 | 6 000 | 8 000 | 12 000 | 17 000 | 20 000 |
|---|---|---|---|---|---|---|---|---|
| PSNR (dB) | 21.8 | 24.2 | 26.2 | 27.7 | 28.6 | 29.3 | 29.8 | **30.0** |
| SSIM | 0.740 | 0.810 | 0.860 | 0.898 | 0.909 | 0.920 | 0.926 | **0.929** |

The loss terms at the end: L1 0.018, GDL 0.014, KL 4.4 (per element; × β = 4·10⁻⁴ of the total).
The latents came out with per-channel std 0.65–1.43 and means up to 0.36 — the numbers
`LatentStats` normalises away. Reconstructions keep hands, rackets and the golfer's swing; what they
lose is texture (grass, crowd), the expected signature of L1 without a perceptual term. 20× fewer
numbers than pixels at +10 dB over the non-learned codec is the headline; a 16-channel latent would
buy roughly another 2 dB at the price of a harder diffusion problem.

**The judge (23 min, 8.8 it/s).** 50.6 % top-1 / 75.4 % top-5 on all 4 656 test clips (chance 1.0 % /
5.0 %), from 34 % / 62 % after 1 000 steps. For reference, C3D trained from scratch on UCF-101 at 112²
reports ~45 % top-1 (Tran et al. 2015); at 64² with 8M parameters and 20k clips this is the judge we
have, and every judged number below should be read with "the judge itself is right half the time" in
mind. It is also why the tables report top-5 and the probability of the asked class, not top-1 alone.

**The latent DiT (31M, 40 000 steps × 64 clips, 91 min on a shared H200 ≈ 1.5 GPU-hours).** The loss
in normalised-latent units went 0.93 → 0.59 (6k) → 0.50 (26k) → 0.49 (40k); like every flow-matching loss it
says little by itself (§4 of Module 5). The periodic eval, 64 held-out clips at 16 Euler steps:

| step | 2 000 | 6 000 | 10 000 | 18 000 | 26 000 | 40 000 |
|---|---|---|---|---|---|---|
| I2V PSNR-4 (dB; repeat-first 21.8) | 16.8 | 17.1 | 17.8 | 18.2 | 17.9 | 17.9 |
| I2V motion (real 8.8) | 14.4 | 11.5 | 8.8 | 7.6 | 8.3 | 9.3 |
| T2V motion | 19.5 | 11.4 | 7.2 | 5.4 | 5.3 | 7.7 |

Read the motion row first: at 2k steps the samples flicker (motion 14–19, far above the real 8.8), by 10k
the statistics match the data, and PSNR-4 barely moves after that. A second run with twice the width and
depth (`d_model 512`, 12 layers, 62M, 30k steps × 32 clips, 75 min) ended at the same place — I2V judge top-1
0.49 vs 0.51, FD 4.5 vs 4.6, motion 7.3 vs 8.6, T2V judge 0.27 vs 0.34 — but it had also seen only 38% as many
clips (30k × 32 against 40k × 64), so by itself it does not separate capacity from data passes. The scale-up at
the end of this section does; the 31M model stays the released default because `play` runs it on a CPU in
seconds.

**The full evaluation (`eval`, 512 held-out clips, 32 Euler steps, guidance 2; `modules/17_rvideo/samples.md`).**
FD = Fréchet distance in the judge's 384-d features against the 512 real test clips. The "other half" row
is 512 *different* real test clips: it is the sampling-noise floor of FD at this N, and the judge accuracy
it should be read against.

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
(i) *The judge cannot tell I2V samples from real clips* (0.51 vs 0.52 top-1) and the FD of I2V sits at the
noise floor (4.6 vs 5.6). Before celebrating, look at the repeat-first-frame row: a frozen frame already gets
0.30 top-1 and FD 7.7, because half of UCF-101's classes are recognisable from one frame. The row that
settles it is *another real clip of the class*: same first frame, a real future — judge 0.50, motion 9.7. The
model matches it on the judge and on motion (8.6 vs 9.7 vs real 8.6), which a still copy cannot.
(ii) *PSNR-4 loses to the frozen frame* (19.2 vs 22.9 dB) and beats the other-real-clip baseline by 7 dB.
That ordering is the correct one for stochastic video: in half a second a real clip barely moves, so the frozen
frame is a strong predictor, while any *sampled* future that moves the right way but not in the exact pixels
pays on PSNR. The 7 dB over the random clip says the first frame was used; the 3.7 dB under the frozen frame
is the price of generating motion plus the VAE's round trip (the reconstruction ceiling is 30.6 dB).
(iii) *T2V works but worse*: 0.34 top-1 against chance 0.01, FD 9.4 — above the frozen-frame baseline. The
caption carries the class; it does not carry the scene, so text-only samples are "a plausible UCF-101 clip of
roughly that action", which is what the examples below look like. This is also the number that moves most
with more compute (0.67 for the 105M model below).
(iv) *Guidance trades distribution for class*: the judge climbs monotonically with the CFG scale (0.44 → 0.61
top-1), FD is best at 2–3 and PSNR-4 and motion start to degrade at 5 (over-saturated, jittery samples, the
usual high-CFG failure). The released default is 2; use 3 when you care about the action more than the scene.
(v) *Class coverage is uneven*: UCF-101's short classes lose clips to the 4.1 s window (JumpingJack has no test
clip at all and 2 train clips; the median class has 165 train / 41 test), so per-class numbers for the rare
classes are noise.

**What more compute buys (`dit_large`: `d_model 640`, 14 layers, 10 heads, 105M, 60 000 steps × 64 clips, 3.6 h
on one idle H200 at 4.7 it/s, ≈ 4.5 GPU-hours with the chained eval and showcase).** Same VAE, same judge, same
512 clips, 32 Euler steps, guidance 2; the only changes are 3.4× the parameters and 1.5× the clips seen
(3.8M, about 190 passes over the 19.9k training clips).

| | released `dit` (31M, 40k × 64) | `dit_large` (105M, 60k × 64) | reference row |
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
| showcase, strict top-1 judge (I2V / text only) | 78/160 (49%) / 7/24 (29%) | **93/160 (58%) / 18/24 (75%)** | |
| training loss (EMA) at step 30k | 0.487 | 0.440 | |

Read it against the two baselines, not against zero. *Text-only generation is where the compute went*: the
judge's top-1 doubles (0.34 → 0.67) and three of four text-only showcase candidates now pass the strict check,
against one in four before. The small model learned the first-frame pathway (which carries most of the scene)
and under-used the caption; the larger one can condition on the caption alone. *First-frame-conditioned
generation moves little*: +0.035 judge top-1 is about 1.6 standard errors at N = 512, PSNR-4 gains half a
decibel, and FD drops below the real-vs-real floor, i.e. into the noise. The first frame already gives the judge
most of what it measures, so there is not much left to buy there. *Motion gets more conservative* (7.3 vs the
real 8.6; text-only 5.9), the usual sign of a model that has seen the same 20k clips 190 times; a 3.4× model
wants more data, not more passes, which is why real systems scale data and parameters together. The
checkpoint is released as `data/rvideo/ckpt/dit_large.pt` (447 MB); pass `--dit data/rvideo/ckpt/dit_large.pt`
to `eval`, `play` or the showcase script. Its samples and the scored gallery are in
`modules/17_rvideo/samples_large/`, summarised in `modules/17_rvideo/samples.md`.

---

## Try it: play with the trained models

`play` loads `data/rvideo/ckpt/{vae,dit,classifier}.pt` by default (`bash scripts/download_checkpoints.sh rvideo`,
or `rvideo_train release` after your own runs). Give it a first frame — a held-out clip id (`test:<id>`,
needs the decoded test clips; the GIF then shows the real continuation in grey) or any image file
(centre-cropped and resized to 64×64) — and a caption, or `--text-only`. It samples 32 Euler steps in about
8 s on a CPU, decodes with the VAE, asks the judge what it sees, and writes `<out>.gif` (banner + given frame
in amber | generated in green | real continuation in grey), `<out>_strip.png` (every 4th frame) and
`<out>_frame0.png` (reusable with `--first-frame`). Captions should name one of the 101 class phrases
(`CLASS_PHRASES`; `class_of_caption` picks the judge's target); anything else is judged without a target.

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

Other knobs: `--steps` (32), `--method euler|heun`, `--cfg` (2.0), `--seed`, `--cpu`, `--vae/--dit/--classifier`.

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
![](samples/play_surf.gif)

The wave keeps breaking and the surfer stays on it; the model moves less than the real clip (motion 4.8 vs
12.2) — the general tendency of this model, visible in the showcase's median too (6.9 vs 6.7 is the median
over all clips, but fast clips are under-shot).

The same scene through the scaled-up model (`--dit data/rvideo/ckpt/dit_large.pt`, 105M; three times slower on a
CPU, 22 s here) — the judge is as sure, the wave moves a little more, and text-only prompts are where it pulls
ahead (0.90 for the drummer below vs 0.91 with the small model on this one example, 0.67 vs 0.34 top-1 over 512):

```
$ python -m nano_everything.rvideo.train play --first-frame test:4206 --text "a person surfing" --cfg 3 --dit data/rvideo/ckpt/dit_large.pt --out modules/17_rvideo/samples_large/play_surf_large
text: "a person surfing"
first frame: held-out test clip 4206 (Surfing)
checkpoints: data/rvideo/ckpt/vae.pt + data/rvideo/ckpt/dit_large.pt
sampled 32 euler steps, cfg 3.0, on cpu in 22.0s
judge top-3: Surfing 0.88, FrontCrawl 0.01, Nunchucks 0.01; asked class Surfing p=0.88 OK
first 4 generated frames vs the real continuation: PSNR 17.23 dB (repeat-first-frame 17.93); motion 5.9 vs real 12.2
```
![](samples_large/play_surf_large.gif)

```
$ python -m nano_everything.rvideo.train play --first-frame test:1234 --text "a person swinging a golf club" --out modules/17_rvideo/samples/play_golf
judge top-3: GolfSwing 0.84, HorseRiding 0.01, PlayingDaf 0.01; asked class GolfSwing p=0.84 OK
first 4 generated frames vs the real continuation: PSNR 30.21 dB (repeat-first-frame 44.67); motion 1.4 vs real 1.0

$ python -m nano_everything.rvideo.train play --first-frame test:1234 --text "a person playing the cello" --out modules/17_rvideo/samples/play_golf_cello
judge top-3: GolfSwing 0.85, PlayingDaf 0.01, HorseRiding 0.01; asked class PlayingCello p=0.00 MISS
first 4 generated frames vs the real continuation: PSNR 31.01 dB (repeat-first-frame 44.67); motion 0.8 vs real 1.0
```
![](samples/play_golf.gif)
![](samples/play_golf_cello.gif)

**The most informative pair.** Same golfer, two captions. The scene wins: a golf range stays a golf range
whatever the text says, and the judge agrees (0.85 GolfSwing for the "cello" caption). In Module 5 the first
frame decided *what* and the text decided *where it goes*; here the first frame decides almost everything
and the caption nudges the kind of motion. That is the honest state of a 31M model trained on 20k clips
with class-template captions, and it is also why I2V beats T2V by so much in the table. (This clip is nearly
static — real motion 1.0 — which is why repeat-first scores 44.7 dB here; `--first-frame test:<id>` on a fast
clip such as 1546, horses racing, gives motion 22.8 vs real 32.1 and a blurred pack the judge places only in
its top-5.)

```
$ python -m nano_everything.rvideo.train play --text-only --text "a person playing the drums" --seed 3 --out modules/17_rvideo/samples/play_drums_t2v
first frame: none (text only)
sampled 32 euler steps, cfg 2.0, on cpu in 6.6s
judge top-3: Drumming 0.91, PommelHorse 0.00, PlayingFlute 0.00; asked class Drumming p=0.91 OK
```
![](samples/play_drums_t2v.gif)

Text only: a dark room, a figure with moving arms over a kit; the judge is sure (0.91). Try other seeds — about
a third of text-only samples land on the asked class at top-1, two thirds in the top-5 (showcase table below).

**More than one sample.** `modules/17_rvideo/make_showcase.py` ran 160 held-out first frames + canonical captions
(100 classes) and 24 text-only captions with fixed seeds, scored every clip on four objective checks (judge
top-5 contains the class; motion ≥ half the real median; VAE round-trip of frame 0 ≥ 20 dB; frame 1 within
18 dB of the given frame, i.e. no scene jump) and kept one passing clip per class, highest judge probability
first:

| criterion | I2V (160 clips) | text only (24) |
|---|---|---|
| judge top-1 = caption's class | 49 % | 29 % |
| judge top-5 contains the class | 74 % | 62 % |
| motion ≥ half the real median (3.35) | 76 % | 71 % |
| VAE round-trip of frame 0 ≥ 20 dB | 100 % | — |
| continuity: frame 1 vs given ≥ 18 dB | 80 % | — |
| **all four (top-5 judge)** | **42 %** | **42 %** |
| all four with a strict top-1 judge | 26 % | 25 % |

![](samples/showcase_gallery.gif)

The eight kept I2V clips (diving, surfing, horse race, parallel bars, horse riding, javelin, jet ski, punch;
judge 0.80–0.95) and two text-only clips (head massage 0.56, yo-yo 0.23) are in
[`samples/showcase.md`](samples/showcase.md) with every number. The worst cases are the
instructive part: the "most static" failures are clips whose *real* motion is also near zero (a pianist, 0.6 vs
0.6), so the global motion floor punishes correct stillness; the confident confusions are plausible ones
(blow-drying hair → brushing teeth, lunges → rowing); the continuity failures are the fast classes (cliff
diving, swing, pole vault), where the model jumps to a different frame of the same scene rather than
continuing. Nothing here is cherry-picked by hand; the script decides, and the pass rate is the number to
quote.


---

## Appendix A: how this maps to the real systems

Verified against the released Hugging Face configs and `diffusers` sources (Wan2.1-T2V-1.3B /
I2V-14B, CogVideoX-5b / 5b-I2V, hunyuanvideo-community/HunyuanVideo, stable-video-diffusion-img2vid-xt)
and the Latte / Open-Sora repositories.

| Component | Ours | Wan 2.1 | CogVideoX | HunyuanVideo | Latte / Open-Sora (small-scale DiTs trained on UCF-101 etc.) | Stable Video Diffusion | Verdict |
|---|---|---|---|---|---|---|---|
| Data | UCF-101 split 1, 19.9k train clips, 33 frames @ 8 fps, 64×64 | ~1.5 B videos + 10 B images, 480p/720p, 81 frames @ 16 fps | 35 M videos, 480×720, 49 frames @ 8 fps | O(100 M) videos, 720p, 129 frames | Latte: UCF-101 / SkyTimelapse / Taichi / FaceForensics, 16 frames @ 256² ; Open-Sora: 30 M+ videos | LVD-F 152 M clips, 576×1024, 14–25 frames | **SIMPLIFIED** (13k clips vs millions; 64 px vs 480p+; 4 s vs 5 s) |
| Video VAE | 3-D causal, 4×4×4 (t·h·w), 8 ch, first frame alone, `ChannelRMSNorm` (§2) | Wan-VAE: 3-D causal, 4×8×8, 16 ch, first frame alone, `RMS_norm`, feature cache for chunked encoding | `AutoencoderKLCogVideoX`: 3-D causal, 4×8×8, 16 ch, first frame split before temporal pooling | 3-D causal VAE, 4×8×8, 16 ch | Latte: frozen 2-D SD VAE per frame (no temporal compression); Open-Sora 1.2: 2-D VAE + 4× temporal VAE; Open-Sora 2.0: Hunyuan VAE then a 4×32×32 "Video DC-AE" | 2-D SD VAE with a temporally-aware decoder, 4 ch, 8×, no temporal compression | SAME design (Wan / CogVideoX / Hunyuan); **SIMPLIFIED** factors (4× not 8× spatial, 8 not 16 channels); chunked cache OMITTED |
| VAE objective | L1 + gradient-difference + β KL (§3) | L1 + KL → + LPIPS → + GAN (3 stages) | L1 + LPIPS + GAN + KL | L1 + LPIPS + GAN + KL | Latte: none (frozen SD VAE) | frozen SD VAE; temporal decoder fine-tuned with the same losses | **SIMPLIFIED** (LPIPS and GAN omitted: no external pretrained weights, no discriminator) |
| Latent normalisation | per-channel mean/std from the training latents | `latents_mean` / `latents_std` per channel in the VAE config | `scaling_factor 1.15258426` (one scalar) | `scaling_factor 0.476986` | `0.18215` (SD) | `0.18215` | SAME (Wan) |
| DiT | Module 5's `VideoDiT`: `2×2` latent patches, interleaved 3-D RoPE, QK-norm, adaLN-Zero, in-context text | `1×2×2` patches, per-axis 3-D RoPE, cross-attention to umT5, 6-way adaLN | `2×2` patches, 3-D RoPE, in-context T5-XXL text, expert adaLN | `1×2×2`, dual- then single-stream blocks | Latte: 2-D patches + factorised spatial/temporal blocks, class / text via adaLN or cross-attn; Open-Sora: STDiT → MMDiT | UNet with temporal layers | SAME as Module 5 (see its Appendix A for the per-component verdicts) |
| Objective | flow matching, velocity `ε − z₀`, logit-normal `t`, loss on generated latent frames only | flow matching | v-prediction DDPM (zero-terminal-SNR) | flow matching | Latte: ε-prediction DDPM; Open-Sora 1.2+: rectified flow | EDM v-prediction | SAME (Wan, Hunyuan, Open-Sora) |
| Image-to-video | first *pixel* frame → VAE → latent frame 0 (exactly the image's latent, by causality) given clean with a mask channel | Wan-I2V: first frame → VAE latent, zero-padded to all frames, + a binary mask (reshaped to 4 ch by the temporal factor) + CLIP image embedding via cross-attn | CogVideoX-I2V: first-frame latent zero-padded and concatenated, no mask | — (T2V release; I2V later) | — (class-conditional) | per-frame conditioning latent concat + CLIP, noise augmentation | SAME mechanism as Wan-I2V minus the CLIP branch (**SIMPLIFIED**) |
| Text | class-template captions, learned embedding over the base BPE, in context | dense VLM captions, frozen umT5-XXL | dense captions, frozen T5-XXL | dense captions, frozen MLLM + CLIP | Latte: class labels (UCF-101) or T5 | none (image only) | **SIMPLIFIED** (templates vs dense captions; from-scratch embedding vs frozen encoder) |
| Sampler | Euler / Heun, 32 steps, clean-frame reset, text CFG 2 | UniPC / Euler, 50 steps, CFG 5 | DDIM 50 steps, CFG 6 | flow Euler 50 steps, guidance distillation | DDPM / DDIM 250 steps | Euler 25 steps, image CFG ramp | SAME in mechanism |
| Evaluation | in-repo 3-D CNN judge (accuracy, FVD-style distance), PSNR/SSIM-4 vs truth, motion magnitude, repeat-first and random-same-class baselines | VBench, human preference | VBench, human eval | VBench, human eval | FVD with a Kinetics-pretrained I3D (e.g. Latte reports 478 on UCF-101 at 256²) | FVD, human eval | **SIMPLIFIED** (no pretrained judge: not comparable to published FVD; baselines added instead) |
| Scale | VAE 20 M + judge 8 M + DiT 31 M, ≈3.5 GPU-hours | 1.3 B / 14 B, thousands of GPU-days | 2 B / 5 B | 13 B | Latte 0.7 B; Open-Sora 2.0 11 B | 1.5 B | shrunk only |

What is **not** in the table because it is *identical* to Module 5: patchify, `rope_axes`, QK-norm,
adaLN-Zero, the mask channel, logit-normal `t`, `predict_velocity` (CFG), Heun's midpoint reset, the
condition dropout. Those verdicts (and the one DIVERGENT row, RoPE frequency allocation) are in
`modules/05_video/README.md`, Appendix A.

---

## Appendix B: what is left out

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
- **Longer video.** Module 5's `sample_autoregressive` works unchanged on latents (grow the clean mask
  chunk by chunk) but was not evaluated here.

---

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 rvideo_data | 1 |
| §2 causal_vae | 4 |
| §3 vae_objective | 2 |
| §4 latent_dit | 3 |
| §5 judge | 1 |
| §6 evaluation | 1 |
| GPU: `short_vae_training` and `released_checkpoints` | 2 |
| **Total** | **14** |
