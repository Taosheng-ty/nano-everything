# Module 5: Text + Image → Video with a Diffusion Transformer

*Part of [nano-everything](../../README.md), module 5. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You will build a small video generation model of the Sora / CogVideoX / Wan family on top of
the base Transformer's blocks: a caption and a first frame (or a video prefix) go in, 16
frames come out. You train it on one GPU in about 90 minutes and measure it against exact
oracles. Budget: a day of implementation if you do every section, plus the training run.

---

## 0. Why a researcher should build this

Video generation is where every idea in modern generative modelling shows up at once, and
where the engineering constraints are harshest. The pieces you will implement are the ones
that matter beyond video:

| Idea | Where else it shows up |
|---|---|
| Flow matching with a velocity objective | image generation, diffusion policies for robots, speculative decoding theory |
| Spatio-temporal patches and 3-D rotary positions | VLMs (M-RoPE), long-context LMs, any multi-axis sequence |
| adaLN-Zero conditioning | every DiT, SD3, Flux; the trick that makes deep diffusion transformers train |
| In-context multimodal conditioning | OmniGen, Bagel, unified any-to-any models |
| Clean-frame conditioning with a mask channel | image-to-video, inpainting, editing |
| Classifier-free guidance | all conditional diffusion; the reason "guidance scale" exists |
| Autoregressive-in-time generation | world models, diffusion forcing, interactive video |

The world is **synthetic and deterministic**: digits moving with constant velocity and
bouncing, each clip described by a sentence. Given the first frame and the sentence, the
entire future is determined, so the model can be scored with PSNR against the exact future,
and "did it follow the text" has a yes/no answer measured by tracking the digit. That is
the same discipline as Module 1 (`modules/01_engine/README.md`): an oracle for every claim.

**What you will not build.** A VAE / latent space (every real system works on 3-D causal VAE
latents — 16 channels, 8× spatial and 4× temporal compression; we work on 32×32 pixels, which
changes only the input channels of `patch_embed`), FlashAttention for video, factorised or
windowed attention, a real text encoder, or anything that needs more than one GPU.
Appendix A maps every component to CogVideoX, Wan 2.1, HunyuanVideo and Stable Video
Diffusion and marks what is SIMPLIFIED; Appendix B says what is left out.

---

## 1. Setup

```
nano_everything/video/skeleton.py    ← you implement this (docstrings are the spec)
nano_everything/video/reference.py   ← full solution; peek only after a section passes
nano_everything/video/train.py       ← prepare / train / eval / play CLI (uses the reference)
modules/05_video/make_skeleton.py    ← regenerates the skeleton from the reference
modules/05_video/test_video.py               ← the grader, one test group per section
modules/05_video/README.md            ← this handout
modules/05_video/results.md             ← metrics + sample sheet written by `eval`
modules/05_video/samples/               ← GIFs and strips from the "Try it" commands
```

```bash
VIDEO_IMPL=skeleton  python -m pytest modules/05_video/test_video.py -k "generator"    # grade a section
VIDEO_IMPL=reference python -m pytest modules/05_video/test_video.py                   # tests pass on the solution
```

Tests run on CPU in a few seconds; two GPU-marked tests train for 400 steps and score the
trained checkpoint (`data/video/ckpt/final.pt`) if it exists. Training needs the raw MNIST
IDX files: `python -m nano_everything.video.train prepare` downloads them (45 MB) into
`data/video/` (`$NANO_DATA/video`, see the README). The tests use synthetic blobs instead,
so they need nothing.

Model used by the tests: 16×16 frames, 4 frames, 4×4 patches, `d_model` 32. Model trained
in §8: 32×32 frames, 16 frames, 4×4 patches (64 tokens per frame, 1024 video tokens plus
24 text tokens), `d_model` 384, 8 layers, 6 heads, about 15M parameters.

---

## §1 Spatio-temporal patches and 3-D RoPE

**Background.** A video is a `(T, C, H, W)` tensor; the transformer sees a sequence. Sora
calls them spacetime patches: cut each frame into `p × p` patches and lay them out
t-major, then rows, then columns. This is exactly what CogVideoX (`patch_size = 2` on
latents), Wan 2.1 and HunyuanVideo (`1×2×2`) do, SAME up to the fact that we patchify pixels
instead of VAE latents (SIMPLIFIED, see §2). Positions are three integers `(t, h, w)`, and
every 3-D RoPE splits the `d_head/2` rotary pairs into three groups, one per axis. *Which frequencies*
each axis gets is where the designs differ, and it matters:

1. **Shared-table slice (Qwen2-VL M-RoPE).** One geometric frequency table
   `theta^(-2i/d)`, cut into contiguous chunks: `mrope_section = [16, 24, 24]` gives t the 16
   fastest pairs, h the next 24, w the 24 slowest. Fine for an LLM whose text ids are
   shared across axes; bad for a small video model (see the warning).
2. **A ladder per axis (CogVideoX `get_3d_rotary_pos_embed`, Wan 2.1 `rope_params`,
   HunyuanVideo `rope_dim_list`).** Each axis gets its own full geometric ladder from fast to
   slow inside its section, so every axis can resolve neighbouring patches. CogVideoX splits
   the pairs 1/4 : 3/8 : 3/8 for (t, h, w), which is exactly `VideoDiTConfig.sections()`'s
   default.
3. **Interleaved (this module's `rope_axes`; Qwen3-VL's "Interleaved-MRoPE").** One shared
   table, but the axes alternate along it, so each axis spans fast *and* slow frequencies.
   Qwen3-VL (`recomposition_frequencies` in `modeling_qwen3_vl.py`, `mrope_section =
   [24, 20, 20]`) assigns table index `i` to t/h/w by `i mod 3` and gives the leftover slowest
   pairs to t; ours fills the quotas Bresenham-style instead — same scheme, different tie rule.
   Same resolution guarantee as (2), and text tokens still reduce to the base 1-D RoPE, which
   scheme 2 cannot offer (three separate ladders do not equal the base table).

**Where we deviate.** No video DiT uses scheme 3: CogVideoX, Wan 2.1, HunyuanVideo and FLUX all
use per-axis ladders (scheme 2). We use scheme 3 because this module also has in-context text
and we want the text path bit-identical to the base model's RoPE; with latent-space inputs and
a separate text encoder, scheme 2 is the production choice. Swapping `rope_axes` for three
ladders is a 15-line exercise and needs no retraining to test (shapes and the relativity test
are unchanged).

Text tokens get the *same* id on all three axes, which makes the text part exactly the 1-D
RoPE of the base model; the video grid is offset by the text length so ids never collide.

**Spec.** `patchify` / `unpatchify`; `video_position_ids`, `mrope_position_ids`;
`rope_axes` (scheme 3: pair `i` goes to the axis with the largest *fraction* of its quota still
unused, ties to the lower axis index, so `(2, 3, 3) → [0, 1, 2, 1, 2, 0, 1, 2]`);
`RoPE3D.__init__` (standard `theta^(-2i/d)` frequencies, the per-pair axis index from
`rope_axes(sections)`) and `RoPE3D.forward` (interleaved pairs like
`RotaryPositionalEmbedding`, broadcast over heads).

**Warning (we hit this).** Our first full run used scheme 1. With `d_head = 64` the w pairs
rotate by at most `10000^(-40/64) ≈ 0.003` rad per patch, so an 8-patch-wide frame is
positionally invisible along w, and the model never learned to copy a digit sideways: the
one-step prediction from a clean first frame sat at 17.4 dB PSNR for 5000 steps. Switching to
scheme 3 took it to 18.6 dB in 3000 steps and 35 dB by the end. Schemes 2 and 3 never had the
problem; VideoRoPE (Wei et al., 2025) discusses the allocation question in depth.

> **Problem (rope3d): 3 points**
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "patchify or position_ids or rope3d"
> ```
> `test_rope3d_reduces_to_1d_rope_for_equal_ids` compares against the base model's `RotaryPositionalEmbedding`
> to 1e-6. `test_rope3d_single_frame_is_2d_rope` checks `rope_axes` interleaves, that the time
> pairs are untouched when `t = 0`, and that attention scores are shift-invariant on all axes.

**Notice.** M-RoPE's real trick is not the 3-D part but the *text* part: text ids are equal on
all three axes, so for text tokens the 3-D rotation is bit-identical to the base model's 1-D
RoPE (`test_rope3d_reduces_to_1d_rope_for_equal_ids`). That is what lets a VLM reuse a
pretrained LLM's weights without re-learning positions, and why the video grid is offset by
`text_len` rather than restarting at 0: ids must never collide across modalities.

---

## §2 The world: Moving MNIST with captions

**Background.** A dataset you can regenerate from a seed is a dataset with an oracle.
SIMPLIFIED: clips are 16 frames of 32×32 *pixels*; every real system (CogVideoX, Wan,
HunyuanVideo) diffuses 16-channel 3-D causal VAE latents at 8× spatial / 4× temporal
compression, and Stable Video Diffusion 4-channel per-frame latents. Nothing downstream
changes except the channel count fed to `patch_embed`. Each clip has 1 or 2 digits, each with a start position, a direction from the 8 compass
directions, a speed in {1, 2} pixels per frame, and exact reflection off the walls. The
caption is produced from the same parameters: *"a 3 moves up and right quickly and
bounces, a 7 moves down slowly."* Starts are chosen so that no digit bounces during the
first 3 frames, which makes the caption's direction words an exact statement about early
motion. The caption is tokenised with the base model's TinyStories BPE tokenizer
(`results/`), padded to 24 tokens with `<|endoftext|>`.

**Spec.** `MovingMNIST.trajectory`, `_safe_start`, `render` (vectorised: one
`scatter_reduce(amax)` per digit slot, no loop over clips or frames), `sample` (draw order is
fixed by the docstring: `num_digits`, image index, direction, speed, start — all `(n, D)` with
`D = max_digits`; unused slots consume their draws and render absent); `direction_words`,
`describe`. `TextCodec` is provided. The grader uses the *reference* `centroid` and
`direction_accuracy` as oracles here, so §6 is not a prerequisite.

> **Problem (moving_mnist): 2 points**
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "generator or trajectory or description or rendered_pixels or text_codec"
> ```
> Six functions; budget an hour. The renderer is the only hard one: build `(n, T, s·s)` index
> and value tensors per digit slot and `scatter_reduce_` them into a flat `(n, T, S·S)` canvas.

**Notice.** `test_rendered_pixels_follow_the_trajectory` checks that the intensity centroid
of the rendered clip moves by exactly the trajectory's displacement. That centroid tracker
is also the evaluation metric in §6. Build the metric and the data from the same oracle
and you can never fool yourself about what "the model followed the text" means.

---

## §3 The video DiT

**Background.** DiT (Peebles & Xie, ICCV 2023) is a plain Transformer whose blocks are
modulated by the diffusion time: adaptive LayerNorm produces per-block `shift`, `scale` and a
residual `gate` from the time embedding, and the modulation layer is **zero-initialised**
(adaLN-Zero), so every block starts as the identity and the network starts by predicting
zero velocity. Attention is bidirectional over the whole `[text ; video]` sequence, so text
conditions the video *in context*, with no cross-attention module. That is CogVideoX's layout
(text tokens in the sequence; CogVideoX additionally gives text its own adaLN gates,
`CogVideoXLayerNormZero`). It is **not** universal: Wan 2.1 cross-attends to umT5 text in every
block (`attn2`), and HunyuanVideo runs dual-stream blocks (separate text and video weights,
joint attention) followed by single-stream blocks. Ours shares every weight between text and
video — SIMPLIFIED relative to all three. A one-channel **mask**
(1 = this frame is given clean) is concatenated to the input so the network knows which
frames are conditioning and which are noise. This is Wan-I2V's recipe (binary mask + clean
latent concatenated); CogVideoX-I2V concatenates the zero-padded conditioning latent with no
mask, and Stable Video Diffusion has no mask channel at all (noise-augmented latent concat
plus a CLIP embedding).

**Spec.** `timestep_embedding` (DiT convention: `args = 1000 t · 10000^(-i/(dim/2))`, output
`[cos | sin]`); `Attention.forward` (the packed `qkv(x)` is viewed as `(B, N, 3, heads, d_head)`
and unbound on dim 2 — the test reads the weights that way; then **QK-norm** with the provided
`q_norm`/`k_norm` RMSNorms over `d_head`, the 3-D RoPE on q and k, and
`F.scaled_dot_product_attention` with a *key*-padding mask: padded text tokens are hidden as
keys, but still computed as queries); `DiTBlock.forward` (six-way modulation, gated residuals); `VideoDiT.forward`
(embed text and `[x_t ; mask]` patches, run blocks with M-RoPE ids and the key mask, final
adaLN + zero-init head on the video tokens only).

> **Problem (video_dit): 3 points**
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "adaln or bidirectional or clean_mask_channel or qk_norm or depends_on_time or timestep_embedding or key_mask"
> ```
> At init the output must be *exactly* zero and every block *exactly* the identity. A masked
> text token must not change the output (`torch.equal`); a visible one must; the last frame
> must influence the first (bidirectional); the output must change with `t` (a model that
> feeds a constant to adaLN passed everything else); `timestep_embedding(0.5, 4)` is pinned
> to `[cos 500, cos 5, sin 500, sin 5]`.

**Warning (we hit this too).** DiTs without QK-norm grow their attention logits: at step
3000 of our smoke run the largest `|q·k|/sqrt(d)` was already 143 in layer 5. The full run
at lr 5e-4 (bf16) trained beautifully to step 10 000 (24.3 dB) and then diverged within 500
steps; resuming the healthy 10k checkpoint at a lower lr diverged again. Normalising q and k
per head (Dehghani et al. 2023, *Scaling ViTs to 22B*) caps the logits at
`sqrt(d_head) · g_q · g_k` and is now standard: CogVideoX uses LayerNorm QK-norm, Wan 2.1 and
HunyuanVideo RMSNorm (as here), SD3 RMSNorm. The test
`test_attention_qk_norm_bounds_logits` scales the input by 1000 and checks the output does
not blow up.

**Notice.** The first smoke run of this module was trained without the mask channel. It
learned something anyway, because a clean frame *looks* different from a noisy one at high
noise levels. At low noise levels it does not, and the model has to guess which frames to
trust. Explicit conditioning signals are cheap; implicit ones cost you capacity and
stability. Every "why does my I2V model drift from the input image" question has this at
the bottom.

---

## §4 Flow matching

**Background.** Rectified flow / flow matching (Lipman et al. 2022; Liu et al. 2022) draws a
straight line from data to noise, `x_t = (1 − t) x₀ + t ε`, and trains the network to predict
the constant velocity `ε − x₀` along it. Sampling integrates `dx/dt = v` from `t = 1` to `0`
with any ODE solver. Compared with DDPM this is the same family with a different schedule
and parameterisation, but the straight path makes few-step sampling work and the math fits
in three lines. SD3 samples `t` from a logit-normal so training concentrates on the middle
noise levels where the problem is hardest. Fidelity: Wan 2.1 and HunyuanVideo train exactly
this objective (`flow_prediction` / `FlowMatchEulerDiscreteScheduler` in their released
configs); CogVideoX 1.x *and* 1.5 are v-prediction DDPM with a zero-terminal-SNR schedule
(`CogVideoXDDIMScheduler`, `prediction_type: v_prediction`) — same family, different
parameterisation; Stable Video Diffusion is EDM-style v-prediction (`sigma_max = 700`).

**Spec.** `sample_t_logit_normal`, `interpolate`, `flow_matching_loss` (mean squared error
over *generated* frames only; clean frames enter as `x₀`), `predict_velocity` (CFG, §5),
`sample` (Euler, Heun; clean frames re-imposed after every step *and* at the Heun midpoint; the
last Heun step, `t_next = 0`, is a plain Euler step because the model is never trained at
`t = 0` — so Heun with `steps` costs `2·steps − 1` model calls).

> **Problem (flow_matching): 3 points**
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "interpolate or loss_sees or logit_normal or recover_x0 or curved"
> ```
> `test_euler_and_heun_recover_x0_with_oracle_velocity` plugs in a model that knows `x₀` and
> therefore the exact velocity `(x_t − x₀)/t`; frame 0 is given clean and a spy asserts it
> arrives clean at *every* call while lying about its velocity there, so a sampler that
> re-imposes the clean frames only at the end drifts and fails. A straight-line oracle cannot
> tell Heun from Euler (both are exact), so `test_heun_beats_euler_on_curved_velocity` uses
> `v = 2 t c`: with 4 steps Euler's error is `0.25|c|`, Heun's `0.0625|c|`. The logit-normal
> test pins `std(t)` to `0.19–0.23` (uniform would be 0.29).

**Notice.** The velocity loss has an irreducible floor: at small `t`, `x_t ≈ x₀` and the
target `ε − x₀` still contains the unpredictable `ε`. The training loss in §8 flattens near
0.04 long before the samples stop improving. Do not read a flow-matching loss curve the way
you read a language-model loss curve; sample and measure instead.

---

## §5 Conditioning and classifier-free guidance

**Background.** Three conditioning signals, three mechanisms. Text: in-context tokens
(bidirectional attention does the rest). First frame or video prefix: clean frames with the
mask channel, never noised, excluded from the loss, re-imposed at every sampling step.
Dropping the caption with probability 0.1 during training gives the model an unconditional
mode, which is what classifier-free guidance (Ho & Salimans 2021) needs:
`v = v_uncond + g (v_cond − v_uncond)`. With `g = 1` this is exactly the conditional model.

**Spec.** `make_clean_mask`, `apply_condition_dropout`, and the guidance branch of
`predict_velocity`.

> **Problem (conditioning): 2 points**
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "sampler_keeps or condition_dropout"
> ```

**Notice.** Guidance here is on the text only; the first frame stays in both branches. You
could also guide on the frame (drop it during training, extrapolate at sampling): Stable
Video Diffusion, InstructPix2Pix and DynamiCrafter expose such an image-guidance scale next
to the text one, while Wan-I2V ships a single text scale. Each guidance scale is an extrapolation
outside the training distribution, which is why high scales oversaturate images and make
videos jitter. The test pins `g = 1` to bit-equality with the plain model so a sign error in
the extrapolation cannot hide.

---

## §6 Evaluation with exact oracles

**Background.** Video generation papers report FVD and, for the systems in Appendix A,
VBench and human preference studies; all need pretrained judges and tell you little about any
single clip (SIMPLIFIED: we replace them with exact oracles, which only a synthetic world
affords). In this world you can do better.
Given the first frame and the caption the future is deterministic, so PSNR and SSIM against
the exact future measure reconstruction, and the intensity centroid of a single-digit clip
over the first 3 generated frames tells you whether the motion matched the caption's
direction words. The baseline that matters is "repeat the last given frame": any model
that does not beat it has learned nothing about motion.

**Spec.** `psnr`, `ssim` (uniform window, Wang constants), `centroid`, `motion_direction`,
`direction_accuracy`. `repeat_last_frame_baseline` and `evaluate` are provided.

> **Problem (evaluation): 2 points**
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "metrics_sanity or direction_accuracy"
> ```
> Direction accuracy on ground-truth clips must be exactly 1.0 and on shuffled clips near
> chance (1/8).

**Notice.** Repeat-last-frame scores a PSNR around 15.5 dB and SSIM 0.55 on this data. The
smoke runs in §8 sat *below* that for the first few thousand steps while their loss was
falling nicely: the model was producing speckle. If you only track the loss you will ship
that model. Always keep a dumb baseline in the evaluation table.

---

## §7 Autoregressive-in-time generation (optional)

**Background.** Generating a long video in one shot costs attention quadratic in the total
token count and fixes the length at training time. Diffusion-forcing-style models
(Chen et al. 2024; the causal video models behind interactive "world models") generate a
chunk of frames, promote it to clean context, and continue. The provided `sample` already
supports an arbitrary clean prefix, so the autoregressive sampler is a loop that grows the
clean mask. SIMPLIFIED: one noise level for all frames being generated; Diffusion Forcing,
CausVid and Self-Forcing give every frame its own `t` and train for it.

**Spec.** `sample_autoregressive(model, text, cond_video, num_cond, chunk, ...)`.

> **Problem (ar_time, optional): 1 point**
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "autoregressive"
> ```
> With `num_cond = 2, chunk = 3, T = 8` a spy must see the model called with 2 and then 5 clean
> frames, each time with the committed frames exactly clean.

**Notice.** This is where video meets Module 1 (`modules/01_engine/README.md`). Once frames become clean context
their K/V never change again, exactly like text tokens in a KV cache, so a causal video
model can cache them and pay attention cost only for the new chunk. Bidirectional models
like the one here cannot, because every denoising step recomputes attention over all
tokens, which is why "real-time video generation" papers are mostly about making the time
axis causal.

---

## §8 Training and what to expect

The training script generates data on the GPU and uses bf16 autocast, AdamW, cosine decay
with warmup, gradient clipping at 1.0, and conditioning dropout. Per sample the number of
clean frames is drawn from {0, 1, 1, 1, 4, 4} so one model serves text-to-video,
image-to-video and prefix continuation.

```bash
python -m nano_everything.video.train prepare                        # raw MNIST → data/video/ (once)
# smoke test, ~6 minutes on one H200 (≈0.1 GPU-hours)
python -m nano_everything.video.train train --run smoke --steps 3000 --eval-every 1000
# full run, ~90 minutes on one H200 (≈1.5 GPU-hours); writes data/video/runs/full/{ckpt.pt,train.log}
python -m nano_everything.video.train train --run full --steps 40000 --lr 3e-4
# metrics table + sample sheet → modules/05_video/results.md
python -m nano_everything.video.train eval --run full      # or --ckpt <file>
```

**What happened (one H200, shared with another job, 7.6 it/s).** 40 000 steps × 64 clips
≈ 2.6 M clips in 88 minutes; 15 M parameters, bf16 autocast, peak lr 3e-4, cosine to 10 %.
The run was *not* the first attempt, and the two failures are the most instructive part of
this module (§1 and §3 warnings): with the shared-table RoPE slice (scheme 1) the model sat at
15.3 dB after 5000 steps (below the 15.5 dB repeat-last-frame baseline) and never learned to
copy a digit sideways; with interleaved RoPE but no QK-norm, lr 5e-4 reached 24.3 dB at
10 000 steps and then diverged in 500 steps. The final recipe (interleaved axes + QK-norm):

| step | PSNR (cond 1) | SSIM | direction acc | repeat-last PSNR / SSIM |
|---|---|---|---|---|
| 5 000 | 20.6 | 0.68 | 0.73 | 15.5 / 0.54 |
| 10 000 | 24.8 | 0.80 | 0.97 | |
| 20 000 | 30.2 | 0.87 | 1.00 | |
| 30 000 | 33.6 | 0.90 | 1.00 | |
| 40 000 | 34.8 | 0.90 | 1.00 | |

`eval` (`modules/05_video/results.md`, `modules/05_video/results/metrics.json`). Clip counts differ by
row type: the metric table uses 128 held-out clips per row; the text-control strips use 4 first
frames × 4 captions; the autoregressive number is on the first 4 clips only; the GPU test uses
64 clips.

| given frames | sampler steps | PSNR | SSIM | direction acc | repeat-last PSNR / SSIM |
|---|---|---|---|---|---|
| 1 | 4 | 35.7 | 0.898 | 1.00 | 15.5 / 0.53 |
| 1 | 16 | 35.3 | 0.896 | 1.00 | |
| 1 | 64 | 34.6 | 0.895 | 1.00 | |
| 4 | 4 | 44.4 | 0.980 | 1.00 | 15.4 / 0.54 |
| 4 | 16 | 45.5 | 0.981 | 1.00 | |
| 4 | 64 | 44.5 | 0.980 | 1.00 | |

Chance direction accuracy is 0.125. Autoregressive-in-time sampling in chunks of 4 frames
(§7) scores 30.9 dB on the same clips, lower than one-shot because errors compound.

**Read the table like a researcher.** (i) The future is deterministic given frame 0 and the
caption, so 4 Euler steps are as good as 64 — there is nothing to sample; the extra steps
only add quantisation drift. On a stochastic dataset this column would look very
different. (ii) Four given frames make the velocity visible and the caption redundant: +10 dB.
(iii) PSNR climbs smoothly from the start; what moved the needle were the two
architecture fixes, not hyper-parameters. (iv) Failure modes visible in the sample sheet:
two *identical* digits whose paths cross get merged or lose one copy (`cond1_02`), and
captions that leave out "and bounces" (which is almost always present in training) are
followed less reliably (2 of 16 rows in the text-control strips move the wrong way).

---

## Try it: play with the trained model

`play` loads `$NANO_DATA/video/ckpt/final.pt` by default: get it with
`bash scripts/download_checkpoints.sh video`, or copy your own `runs/full/ckpt.pt` there (or
pass `--ckpt`). The text-only and `--digits` forms also need the raw MNIST digits
(`python -m nano_everything.video.train prepare`, 45 MB) because they draw the first frame from
MNIST; `--first-frame` and `--continue` need only the checkpoint. Every call writes `<out>.gif`, a frame strip `<out>.png` (given frames have a grey
border), `<out>.npz` (the raw video, reusable with `--continue`) and `<out>_frame0.png` (the
first frame, reusable with `--first-frame`), then prints the centroid motion it measured on the
generated frames in px/frame (under 0.5 px/frame on both axes is reported as "still"). Runs in
a few seconds on one GPU; CPU works too. Missing checkpoint or MNIST files produce a one-line
hint, not a traceback.

```bash
# text only: the digits mentioned in the text are drawn from MNIST at a random position
python -m nano_everything.video.train play \
    --text "a 3 moves right slowly and bounces, a 7 moves up quickly and bounces." \
    --out data/video/play/37

# free-form text (not the training template) - see the failure note below
python -m nano_everything.video.train play \
    --text "a 3 moves right and a 7 moves up" --out data/video/play/free

# choose the digit classes explicitly
python -m nano_everything.video.train play --digits 5 \
    --text "a 5 moves down and left quickly and bounces." --out data/video/play/5

# your own first frame (any grey PNG; it is resized to 32x32)
python -m nano_everything.video.train play \
    --first-frame data/video/play/5_frame0.png \
    --text "a 5 moves right slowly and bounces." --out data/video/play/5_right

# continue a video prefix (GIF or .npz); keep its first 6 frames, generate the other 10
python -m nano_everything.video.train play \
    --continue data/video/play/5.gif --num-cond 6 \
    --text "a 5 moves down and left quickly and bounces." --out data/video/play/5_cont

# off-script: a hand-made first frame that is not a digit at all
python -c "from PIL import Image; im=Image.new('L',(32,32)); im.paste(255,(10,10,22,22)); im.save('modules/05_video/samples/square_frame0.png')"
python -m nano_everything.video.train play \
    --first-frame modules/05_video/samples/square_frame0.png \
    --text "a 1 moves right quickly and bounces." --out data/video/play/square
```

Other knobs: `--steps` (default 32), `--method euler|heun` (default heun), `--guidance`
(default 1.0 = no CFG; 2.0 pushes the direction harder), `--seed`, `--ckpt`.

The training captions follow the template
`"a <digit> moves <up|down|left|right|up and left|...> <slowly|quickly>[ and bounces], ..."`;
the closer your text is to that, the more reliably the model follows it. The first frame
decides *which* digit appears, the text decides *where it goes*.

**Pasted output of the commands above (checkpoint step 40 000).** In every strip the given
frames have a grey border; when the first frame was synthesised from the text, the exact
simulator future is drawn as the top row and the model below it.

```
$ python -m nano_everything.video.train play --text "a 3 moves right slowly and bounces, a 7 moves up quickly and bounces." --out data/video/play/37
text: "a 3 moves right slowly and bounces, a 7 moves up quickly and bounces."
conditioning: synthesised first frame with digits [3, 7]
checkpoint: data/video/ckpt/final.pt (step 40000)
centroid motion over the first 3 generated frames: dy -0.93 dx +0.54 px/frame -> up and right
simulator check: PSNR vs exact future 19.4 dB (repeat-last-frame 13.5 dB); stated direction (two digits: see strip), generated up and right
```
![](samples/play_37.png)
![](samples/play_37.gif)

Both digits keep their identity for all 16 frames; the 7 bounces off the top wall exactly
where the simulator says it must (top row). The 3 lags the oracle by about a pixel at the
end, which is what caps the two-digit PSNR at 19 dB while single digits reach 40+.

```
$ python -m nano_everything.video.train play --text "a 3 moves right and a 7 moves up" --out data/video/play/free
centroid motion over the first 3 generated frames: dy -0.03 dx +1.08 px/frame -> right
simulator check: PSNR vs exact future 16.7 dB (repeat-last-frame 13.2 dB); stated direction (two digits: see strip), generated right
```
![](samples/play_free.png)

**Where it fails.** Free-form text is not the training template: "a 3 moves right **and** a 7
moves up" has no comma, no speed word and no "and bounces". The 3 does move right, but the
7 fades out after frame 8 instead of moving up. Every training caption is an instance of one
template (320 single-digit sentences and their pairs); the model has learned the template,
not the language. Stick to the template for two
digits, or train with caption augmentation (an exercise).

```
$ python -m nano_everything.video.train play --digits 5 --text "a 5 moves down and left quickly and bounces." --out data/video/play/5
centroid motion over the first 3 generated frames: dy +1.98 dx -1.99 px/frame -> down and left
simulator check: PSNR vs exact future 46.7 dB (repeat-last-frame 13.8 dB); stated direction down and left, generated down and left OK
```
![](samples/play_5.png)
![](samples/play_5.gif)

```
$ python -m nano_everything.video.train play --first-frame data/video/play/5_frame0.png --text "a 5 moves right slowly and bounces." --out data/video/play/5_right
conditioning: modules/05_video/samples/play_5_frame0.png
centroid motion over the first 3 generated frames: dy +0.01 dx +0.98 px/frame -> right
```
![](samples/play_5_right.png)
![](samples/play_5_right.gif)

Same first frame as above, different caption, different motion: the first frame decides the
digit, the text decides the velocity. (No simulator row here: a PNG carries no velocity.)

**More than one sample.** One strip can be a lucky draw, so `modules/05_video/make_showcase.py`
runs 16 single-digit template captions (every direction × both speeds) and 6 two-digit
captions, 3 seeds each, scores every clip against the exact simulator and keeps one clip per
direction plus the two best two-digit clips. In all 48 single-digit clips the generated
direction matched the caption (median 45 dB; the worst was 29.9 dB, a diagonal "9"). The
two-digit clips sit at 19–23 dB: one pixel of lag on one digit costs more than the PSNR scale
suggests. The table of what was kept, and the worst clips that were not, is in
[`samples/showcase.md`](samples/showcase.md).

![](samples/showcase_gallery.gif)

```
$ python -m nano_everything.video.train play --continue data/video/play/5.gif --num-cond 6 --text "a 5 moves down and left quickly and bounces." --out data/video/play/5_cont
conditioning: 6 frames of modules/05_video/samples/play_5.gif
centroid motion over the first 3 generated frames: dy -1.98 dx +1.99 px/frame -> up and right
```
![](samples/play_5_cont.png)
![](samples/play_5_cont.gif)

Prefix continuation: the six given frames end just after the 5 has hit the bottom-left
corner, so "up and right" is the physically correct continuation even though the caption
still says "down and left" — the frames override the text, as they should. The digit gets a
little thinner around frames 11–12 (the one legibility blemish in these examples).

```
$ python -m nano_everything.video.train play --first-frame modules/05_video/samples/square_frame0.png --text "a 1 moves right quickly and bounces." --out data/video/play/square
conditioning: modules/05_video/samples/square_frame0.png
centroid motion over the first 3 generated frames: dy +0.00 dx +2.01 px/frame -> right
```
![](samples/play_square.png)
![](samples/play_square.gif)

**Off-script, and the most informative example.** The first frame is a hand-drawn 12×12
white square: nothing like it was ever in the training data. The model moves it right at the
stated 2 px/frame *as a square* and bounces it off the wall. The text controls *where*
(velocity), the first frame controls *what* (appearance), and the two were learned as
separate factors — which is exactly what the mask-channel conditioning of §3 was supposed to
buy. Try other shapes; they break down when the shape is larger than a digit.

**Simulator-checked trajectory accuracy.** 32 text-only prompts (every direction × both
speeds, random digit classes and positions, `--seed 0..31`), each compared against the exact
future rendered by the simulator from the same start:

| | direction correct | mean PSNR vs exact future | repeat-last-frame |
|---|---|---|---|
| 32 single-digit prompts | 32 / 32 | 46.0 dB | 16.7 dB |

Slow prompts score 36–46 dB, fast ones 46–56 dB. We do not have a verified explanation for the
10 dB gap (the baseline column does not explain it: it measures how far the digit travels, not
how well the model tracks it); one hypothesis is that "slowly" leaves a one-frame ambiguity
about when the first pixel of motion lands. Honest summary: single digits are
legible for all 16 frames, follow the stated direction every time and bounce correctly;
two digits work with template captions (19 dB, both legible) but not with free-form text;
identical digits crossing paths is the one in-distribution failure we found.

---

## Appendix A: how this maps to the real system

Verified against the released Hugging Face configs and the `diffusers` / `transformers`
sources (CogVideoX-5b / 1.5-5B, Wan2.1-T2V-1.3B-Diffusers, hunyuanvideo-community/HunyuanVideo,
stable-video-diffusion-img2vid-xt, Qwen3-VL).

| Component | Ours | CogVideoX | Wan 2.1 | HunyuanVideo | Stable Video Diffusion | Verdict |
|---|---|---|---|---|---|---|
| Data / space | 32×32×1 pixels, 16 frames, synthetic Moving MNIST | 3-D causal VAE, 16 ch, 4× temporal (`AutoencoderKLCogVideoX`) | 3-D causal VAE, `z_dim 16` (`AutoencoderKLWan`) | 3-D VAE, 16 ch, 4× temporal | 2-D VAE with temporal decoder, 4 ch | **SIMPLIFIED** (pixels for latents; only `patch_embed` channels change) |
| Patchify | `1×p×p` per frame, t-major (§1 `patchify`) | `patch_size 2` on latents (`CogVideoXPatchEmbed`) | `1×2×2` | `1×2×2` (`patch_size_t 1, patch_size 2`) | UNet, no patches | SAME |
| 3-D RoPE | one shared table, axes interleaved by quota (`rope_axes`), sections 1/4 : 3/8 : 3/8 | per-axis ladders, `d/4, 3d/8, 3d/8` (`get_3d_rotary_pos_embed`) | per-axis ladders, `h = w = 2(d/6)`, `t` = rest (`WanRotaryPosEmbed`) | per-axis ladders (`rope_axes_dim`, `HunyuanVideoRotaryPosEmbed`) | none (conv UNet) | **DIVERGENT** on allocation: ours is Qwen3-VL's Interleaved-MRoPE (`recomposition_frequencies`), chosen so text stays the base 1-D RoPE; video DiTs use per-axis ladders (§1) |
| Attention | full bidirectional 3-D attention, RMSNorm QK-norm | full 3-D attention, LayerNorm QK-norm (`qk_norm="layer_norm"`) | full 3-D attention, `rms_norm_across_heads` | full 3-D attention, `rms_norm` | spatial + temporal UNet attention, no QK-norm | SAME (Wan, Hunyuan); norm type differs from CogVideoX |
| Text conditioning | in-context tokens, all weights shared, learned embedding over the TinyStories BPE | in-context tokens with separate adaLN gates for text (`CogVideoXLayerNormZero`), frozen T5-XXL | cross-attention to umT5 in every block (`attn2`) | dual-stream blocks then single-stream, LLM + CLIP encoders | CLIP image cross-attention only (no text) | SAME in kind as CogVideoX, **SIMPLIFIED** (shared weights, from-scratch encoder); **DIVERGENT** from Wan / Hunyuan |
| Time conditioning | adaLN-Zero from a sinusoidal `t` embedding (§3) | adaLN-Zero | adaLN (6-way modulation) | adaLN-Zero | UNet time embedding | SAME |
| Objective | flow matching, velocity `ε − x₀`, logit-normal `t`, loss on generated frames only | v-prediction DDPM, zero-terminal-SNR (`CogVideoXDDIMScheduler`, 1.x and 1.5) | flow (`flow_prediction`) | flow (`FlowMatchEulerDiscreteScheduler`) | EDM-style v-prediction, `sigma_max 700` | SAME (Wan, Hunyuan); different parameterisation vs CogVideoX / SVD |
| Image / prefix conditioning | clean frames concatenated with a 1-channel binary mask (`(C+1)·p·p` patch embed), frames excluded from loss | zero-padded first-frame latent concatenated, no mask (`pipeline_cogvideox_image2video`) | condition latents + mask concatenated (mask reshaped to 4 channels by the temporal factor, `pipeline_wan_i2v`) | — (T2V release) | per-frame conditioning latent concatenated, no mask, plus noise augmentation and CLIP image embedding | SAME (Wan-I2V); **DIVERGENT** from CogVideoX-I2V / SVD |
| Classifier-free guidance | text dropped with p = 0.1; `v_u + g (v_c − v_u)` on text only | text CFG, scale ~6 | text CFG, scale ~5 | distilled guidance embedding | image + noise-aug guidance, linear scale ramp | SAME in mechanism |
| Sampler | Euler / Heun on `linspace(1, 0)`, clean frames re-imposed each step | DDIM (50 steps) | UniPC / Euler (50 steps) | flow Euler (50 steps) | Euler (25 steps) | SAME (inpainting-style reset is what the I2V pipelines do) |
| Long video | grow the clean mask chunk by chunk, single `t` (§7) | — | — | — | — | **SIMPLIFIED** (Diffusion Forcing / CausVid / Self-Forcing: per-frame noise levels, KV-cached causal models) |
| Evaluation | PSNR / SSIM vs the exact future, centroid direction accuracy, repeat-last baseline | VBench, human eval | VBench, human eval | VBench, human eval | FVD, human eval | **SIMPLIFIED** (oracles only exist in a synthetic world) |
| Scale | 15 M params, 1 GPU × 1.5 h | 2–5 B, thousands of GPU-days | 1.3–14 B | 13 B | 1.5 B | shrunk only |

---

## Appendix B: what is left out

- **Latent space.** Real models run on a 3-D causal VAE's latents (16 channels, 8× spatial,
  4× temporal compression in CogVideoX, Wan 2.1 and HunyuanVideo). Everything here is identical
  in latent space except the input channels.
- **Attention cost.** 1024 tokens is nothing; a 5-second 720p clip is hundreds of
  thousands. Factorised spatial/temporal attention, windowed attention, and FlashAttention
  (Module 1's FlashAttention kernel, lifted to 3-D masks) are the answers.
- **Text encoder.** Production models use a frozen encoder (T5-XXL in CogVideoX, umT5 in Wan,
  an LLM plus CLIP in HunyuanVideo) and either in-context tokens or cross-attention; here the
  text embedding is trained from scratch because the vocabulary is tiny.
- **Per-frame noise levels.** Diffusion forcing proper gives each frame its own `t`, which
  unifies prediction, interpolation and generation; the §7 sampler reuses a single `t`.
- **Distillation.** Few-step samplers via consistency / distribution matching distillation
  are what make these models fast enough to use.

---

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 rope3d | 3 |
| §2 moving_mnist | 2 |
| §3 video_dit | 3 |
| §4 flow_matching | 3 |
| §5 conditioning | 2 |
| §6 evaluation | 2 |
| §7 ar_time (optional) | 1 |
| GPU: `short_training` and `trained_checkpoint` | 2 |
| **Total** | **18** |
