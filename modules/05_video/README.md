# Module 5: Text + Image → Video with a Diffusion Transformer

*Part of [nano-everything](../../README.md), module 5. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You will build a small video generation model of the Sora / CogVideoX / Wan family [1, 2, 3]
on top of the base Transformer's blocks: a caption and a first frame (or a video prefix) go
in, 16 frames come out. The model is a video DiT, a bidirectional Transformer over
spatio-temporal patches with three-axis rotary positions, modulated by the diffusion time
through adaLN-Zero and trained with the flow-matching velocity objective that Wan 2.1 and
HunyuanVideo use. The world is synthetic Moving MNIST with template captions, chosen so that
every claim has an exact oracle: PSNR against the exact future, and a yes/no answer to "did it
move the way the text said". You train it on one GPU in about 90 minutes. Budget: a day of
implementation if you do every section, plus the training run.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Spatio-temporal patches and 3-D RoPE](#1-spatio-temporal-patches-and-3-d-rope) ·
[§2 The world: Moving MNIST with captions](#2-the-world-moving-mnist-with-captions) ·
[§3 The video DiT](#3-the-video-dit) ·
[§4 Flow matching](#4-flow-matching) ·
[§5 Conditioning and classifier-free guidance](#5-conditioning-and-classifier-free-guidance) ·
[§6 Evaluation with exact oracles](#6-evaluation-with-exact-oracles) ·
[§7 Autoregressive-in-time generation](#7-autoregressive-in-time-generation) ·
[§8 Training](#8-training) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- turn a `(T, C, H, W)` video into a token sequence with three-axis position ids, and build a
  3-D rotary embedding that is bit-identical to the base model's 1-D RoPE on text tokens
  (tested to 1e-6) while giving every spatial axis frequencies fine enough to resolve one patch;
- count the tokens and the attention FLOPs of a real video DiT (Wan 2.1, CogVideoX) from its
  latent shape and patch size, and say why full 3-D attention is the cost driver;
- implement a DiT block with adaLN-Zero that is exactly the identity at initialisation, with
  QK-normalised bidirectional attention and a key-padding mask that hides padded text;
- implement flow matching end to end: the straight path, the velocity loss on generated
  frames only, logit-normal time sampling, and Euler / Heun samplers that re-impose clean
  conditioning frames at every model call (tested with an oracle that knows the answer);
- condition one model three ways (in-context text, clean frames with a mask channel,
  classifier-free guidance) and evaluate it against exact oracles and a dumb baseline;
- read a video-generation results table like a researcher: why four sampler steps equal
  sixty-four on a deterministic world, and what a loss curve does not tell you.

**Budget.** Points are coding + written; hours assume you have done the base module.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 3-D RoPE | 3 + 2 | 2 | CPU |
| §2 The world | 2 | 1 | CPU |
| §3 Video DiT | 3 + 2 | 3 | CPU |
| §4 Flow matching | 3 + 3 | 2 | CPU |
| §5 Conditioning | 2 + 1 | 1 | CPU |
| §6 Evaluation | 2 + 1 | 1 | CPU |
| §7 Autoregressive in time (optional) | 1 | 0.5 | CPU |
| §8 Training | 2 | 1 + waiting | about 1.5 GPU-hours (one H200) |
| **Total** | **18 + 9 = 27** | ~12 | |

---

## 0. Why a researcher should build this

Video generation is where every idea in modern generative modelling shows up at once, and
where the engineering constraints are harshest. The pieces you will implement are the ones
that matter beyond video:

| Idea | Where else it shows up |
|---|---|
| Flow matching with a velocity objective [7, 8, 9] | image generation (Module 4), diffusion policies for robots (Module 8), speculative decoding theory |
| Spatio-temporal patches and 3-D rotary positions [1, 12, 13] | VLMs (M-RoPE), long-context LMs, any multi-axis sequence |
| adaLN-Zero conditioning [6] | every DiT, SD3, FLUX; the trick that makes deep diffusion transformers train |
| In-context multimodal conditioning [2, 23] | OmniGen, Bagel, unified any-to-any models |
| Clean-frame conditioning with a mask channel [3] | image-to-video, inpainting, editing |
| Classifier-free guidance [10] | all conditional diffusion; the reason "guidance scale" exists |
| Autoregressive-in-time generation [15, 16, 17] | world models, diffusion forcing, interactive video |

The world is **synthetic and deterministic**: digits moving with constant velocity and
bouncing, each clip described by a sentence. Given the first frame and the sentence, the
entire future is determined, so the model can be scored with PSNR against the exact future,
and "did it follow the text" has a yes/no answer measured by tracking the digit. That is
the same discipline as Module 1 (`modules/01_engine/README.md`): an oracle for every claim.

![Figure 1](samples/fig_conditioning_path.png)

*Figure 1. The conditioning path of the model you build. The caption's token ids, the clean
first frame (with a mask channel set to 1) and the noisy frames (mask 0) are embedded into one
sequence of 24 + 1024 tokens with M-RoPE ids; eight bidirectional DiT blocks, each modulated by
the flow time through a zero-initialised adaLN projection, produce a velocity for the video
tokens only. Training compares that velocity with the flow-matching target on the generated
frames; sampling integrates it from pure noise back to data, re-imposing the clean frames
after every model call.*

**What you will not build.** A VAE / latent space (every real system works on 3-D causal VAE
latents, 16 channels at 8× spatial and 4× temporal compression; we work on 32×32 pixels, which
changes only the input channels of `patch_embed`), FlashAttention for video, factorised or
windowed attention, a real text encoder, or anything that needs more than one GPU.
Appendix A maps every component to CogVideoX, Wan 2.1, HunyuanVideo and Stable Video
Diffusion and marks what is SIMPLIFIED or OMITTED; Appendix B says what is left out.

**Recommended path.** §1 → §2 → §3 → §4 → §5 → §6, then §8 while you read §7. §1 and §3
carry the written accounting; §4 carries the derivations.

---

## 1. Setup

```
nano_everything/video/skeleton.py    ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/video/reference.py   ← full solution; peek only after a section passes
nano_everything/video/train.py       ← prepare / train / eval / play CLI (uses the reference)
modules/05_video/make_skeleton.py    ← regenerates the skeleton from the reference
modules/05_video/make_figures.py     ← Figures 1, 2 and 3 of this handout
modules/05_video/make_showcase.py    ← scored gallery of the released checkpoint (samples/showcase.md)
modules/05_video/test_video.py       ← the grader, one test group per section
modules/05_video/README.md           ← this handout (handout.pdf is the same text typeset)
modules/05_video/results.md          ← metrics + sample sheet written by `eval`
modules/05_video/samples/            ← GIFs, strips and figures from the "Try it" commands
```

Select the implementation with an environment variable:

```bash
VIDEO_IMPL=skeleton  python -m pytest modules/05_video/test_video.py -k "rope3d"    # your code, one section
VIDEO_IMPL=reference python -m pytest modules/05_video/test_video.py                # sanity check the grader
```

Tests run on CPU in a few seconds at toy sizes; two GPU-marked tests train for 400 steps and
score the released checkpoint (`data/video/ckpt/final.pt`) if it exists. Training needs the
raw MNIST IDX files: `python -m nano_everything.video.train prepare` downloads them (45 MB)
into `data/video/` (`$NANO_DATA/video`, see the repository README). The tests use synthetic
blobs instead, so they need nothing. Pick a GPU with `CUDA_VISIBLE_DEVICES` for §8.

**Workflow.** Read the section, open the functions it names in `video/skeleton.py`. Each stub
has a docstring that is the spec (arguments with shapes, return value, pitfalls the tests
catch) and a `# TODO` block listing the steps the reference takes and the grader command.
Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's
takeaway. Written parts of a problem go in a notebook or text file of your own; the answers
are in Appendix D, so check yourself only after writing.

**Notation.** $B$ batch, $T$ frames, $C$ channels per pixel (1 here), $S = H = W$ frame side,
$p$ spatial patch size, $N_v = T (H/p)(W/p)$ video tokens, $L$ text tokens, $N = L + N_v$,
$d$ the model width, $d_h = d / \text{heads}$ the head width with $d_h / 2$ rotary pairs,
$(s_t, s_h, s_w)$ the pairs assigned to each axis. Flow time $t \in [0, 1]$ with $t = 0$ data
and $t = 1$ noise; $x_0$ the clean video in flow space $[-1, 1]$, $\varepsilon \sim
\mathcal{N}(0, I)$, $x_t$ the noisy video, $v$ a velocity, $g$ the guidance scale. Positions
are integers $(t, h, w)$ in patch units; image rows grow downwards, so "up" is $dy < 0$.

**Shapes used throughout.** Two models appear in this handout: the toy one the tests build
and the one §8 trains.

| | tests (`tiny_cfg`) | trained model (`train.py` defaults) |
|---|---|---|
| frames × side, patch | 4 × 16², $p = 4$ | 16 × 32², $p = 4$ |
| tokens per frame, video tokens $N_v$ | 16, 64 | 64, 1024 |
| text tokens $L$, sequence $N$ | 5, 69 | 24, 1048 |
| $d$, layers, heads, $d_h$ | 32, 2, 2, 16 | 384, 8, 6, 64 |
| rotary pairs $(s_t, s_h, s_w)$ | (2, 3, 3) | (8, 12, 12) |
| SwiGLU $d_\text{ff}$ | 64 | 1024 |
| parameters | | 25.6M, of which 3.8M in the text embedding |

---

## §1 Spatio-temporal patches and 3-D RoPE

**Background.** A video is a $(T, C, H, W)$ tensor; the Transformer sees a sequence. Sora [1]
calls the tokens spacetime patches: cut each frame into $p \times p$ patches and lay them out
$t$-major, then rows, then columns,

```math
N_v = T \cdot \frac{H}{p} \cdot \frac{W}{p}, \qquad
n(t, h, w) = t \cdot \frac{H}{p}\frac{W}{p} + h \cdot \frac{W}{p} + w,
\qquad (1)
```

with each token holding the $C p^2$ values of its patch. This is exactly what CogVideoX
(`patch_size = 2` on latents) [2], Wan 2.1 and HunyuanVideo ($1 \times 2 \times 2$) [3, 4] do,
SAME up to the fact that we patchify pixels instead of VAE latents (SIMPLIFIED, see §2).
Positions are three integers $(t, h, w)$. A rotary embedding [19] rotates the $i$-th pair of
coordinates of a query or key by an angle proportional to a position; a 3-D RoPE assigns each
of the $d_h / 2$ pairs to one axis $`a(i) \in \{t, h, w\}`$ and rotates it by that axis's
coordinate,

```math
\theta_i(t, h, w) = \text{pos}_{a(i)} \cdot \Theta^{-2i/d_h}, \qquad
\big(R(\text{pos}_q)\, q\big) \cdot \big(R(\text{pos}_k)\, k\big) \text{ depends only on } \text{pos}_q - \text{pos}_k,
\qquad (2)
```

so attention scores are translation-invariant along every axis separately. *Which
frequencies* each axis gets is where the designs differ, and it matters:

1. **Shared-table slice (Qwen2-VL M-RoPE [12]).** One geometric frequency table
   $\Theta^{-2i/d_h}$, cut into contiguous chunks: `mrope_section` of (16, 24, 24) gives $t$
   the 16 fastest pairs, $h$ the next 24, $w$ the 24 slowest. Fine for an LLM whose text ids
   are shared across axes; bad for a small video model (see the warning).
2. **A ladder per axis (CogVideoX `get_3d_rotary_pos_embed`, Wan 2.1 `rope_params`,
   HunyuanVideo `rope_dim_list`).** Each axis gets its own full geometric ladder from fast to
   slow inside its section, so every axis can resolve neighbouring patches. CogVideoX splits
   the pairs 1/4 : 3/8 : 3/8 for $(t, h, w)$, which is exactly `VideoDiTConfig.sections()`'s
   default.
3. **Interleaved (this module's `rope_axes`; Qwen3-VL's "Interleaved-MRoPE" [13]).** One
   shared table, but the axes alternate along it, so each axis spans fast *and* slow
   frequencies. Qwen3-VL (`recomposition_frequencies` in `modeling_qwen3_vl.py`,
   `mrope_section` of (24, 20, 20)) assigns table index $i$ to $t / h / w$ by $i \bmod 3$ and
   gives the leftover slowest pairs to $t$; ours fills the quotas Bresenham-style instead,
   the same scheme with a different tie rule: pair $i$ goes to the axis with the largest
   fraction of its quota still unused,

```math
a(i) = \arg\max_{a \in \{t, h, w\}} \frac{s_a - u_a(i)}{s_a}, \qquad u_a(i) = \#\{\, j < i : a(j) = a \,\},
\qquad (3)
```

   ties to the lower axis index, so $(2, 3, 3)$ gives $t, h, w, h, w, t, h, w$ and every axis
   ends up with exactly $s_a$ pairs. Same resolution guarantee as scheme 2, and text tokens
   still reduce to the base 1-D RoPE, which scheme 2 cannot offer (three separate ladders do
   not equal the base table).

![Figure 2](samples/fig_patchify_tokens.png)

*Figure 2. Left: two of the sixteen 32×32 frames cut into 8×8 patches of 4×4 pixels, the
token order of eq. 1 and the M-RoPE ids of the whole sequence (text token $j$ gets $(j, j, j)$;
video token $(t, h, w)$ gets $24 + (t, h, w)$). Right: the 32 rotary pairs of a 64-wide head
under the shared-table slice and under the interleaved allocation of eq. 3, with the angle per
patch of the fastest pair the $w$ axis receives in each.*

**Where we deviate.** No video DiT uses scheme 3: CogVideoX, Wan 2.1, HunyuanVideo and FLUX
[22] all use per-axis ladders (scheme 2). We use scheme 3 because this module also has
in-context text and we want the text path bit-identical to the base model's RoPE; with
latent-space inputs and a separate text encoder, scheme 2 is the production choice. Swapping
`rope_axes` for three ladders is a 15-line exercise and needs no retraining to test (shapes and
the relativity test are unchanged).

Text tokens get the *same* id on all three axes, which makes the text part exactly the 1-D
RoPE of the base model; the video grid is offset by the text length so ids never collide.

**Spec.** `patchify(video, p)`: $(B, T, C, H, W) \to (B, N_v, C p^2)$ by eq. 1; `unpatchify`
is its inverse. `video_position_ids(T, H, W, p, offset)`: $(N_v, 3)$ integer $(t, h, w)$ in
patchify order; `mrope_position_ids(text_len, T, H, W, p)`: $(L + N_v, 3)$ with text token $j
\to (j, j, j)$ and the video grid offset by $L$. `rope_axes(sections)`: eq. 3, so
`(2, 3, 3)` gives the sequence `0, 1, 2, 1, 2, 0, 1, 2`. `RoPE3D(d_head, sections, theta)`:
`inv_freq[i] = theta^(-2i/d_head)` and the per-pair axis from `rope_axes`;
`RoPE3D.forward(x (..., N, d_head), pos (N, 3) | (B, N, 3))` rotates interleaved pairs
`(x[0::2], x[1::2])` like the base model's `RotaryPositionalEmbedding`, broadcasting over the
heads axis.

> **Problem (rope3d): Spatio-temporal patches and 3-D rotary positions (3 + 2 points)**
>
> (a) Implement `patchify`, `unpatchify`, `video_position_ids`, `mrope_position_ids`,
> `rope_axes`, `RoPE3D.__init__` and `RoPE3D.forward` (3 points). **Deliverable:** code in
> `nano_everything/video/skeleton.py` passing
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "patchify or position_ids or rope3d"
> ```
> `test_patchify_roundtrip_and_token_order` is exact (`torch.equal`) on the token order and
> the round trip. `test_rope3d_reduces_to_1d_rope_for_equal_ids` compares against the base
> model's `RotaryPositionalEmbedding` to 1e-6. `test_rope3d_single_frame_is_2d_rope` pins the
> `(2, 3, 3)` axis sequence, checks that the time pairs are untouched when $t = 0$, that the
> $w$ axis owns a pair at least 20× faster than the three slowest, and that attention scores
> are shift-invariant on all axes (eq. 2).
>
> (b) *Written: which frequencies each axis gets* (2 points). Take the trained model's head,
> $d_h = 64$ (32 pairs, $\Theta = 10{,}000$) with sections $(s_t, s_h, s_w) = (8, 12, 12)$ and a
> frame 8 patches wide. (i) Under scheme 1 (contiguous slice in the order $t, h, w$) and under
> scheme 3 (eq. 3), which pair indices does the $w$ axis receive (first four are enough for
> scheme 3)? (ii) For each scheme give the angle per patch of the fastest $w$ pair,
> $\Theta^{-2i/d_h}$, and the total rotation of that pair across the 8-patch frame. (iii) Wan 2.1
> uses $d_h = 128$ with the rule $h, w$ dims $= 2 \lfloor d_h / 6 \rfloor$ each and $t$ dims
> $=$ the rest: how many pairs does each axis get, and what is the angle per latent patch of its
> fastest $h$ pair? **Deliverable:** a table with one row per scheme (fastest $w$ pair, rad per
> patch, rad across the frame, two significant figures) plus the three Wan pair counts and the
> one angle.

**Warning (we hit this).** Our first full run used scheme 1. With $d_h = 64$ the $w$ pairs
rotate by at most $10000^{-40/64} \approx 0.003$ rad per patch, so an 8-patch-wide frame is
positionally invisible along $w$ and the model has to locate patches by their content instead.
It can, but slowly: that run sat at 15.3 dB PSNR (below the 15.5 dB repeat-last-frame baseline,
direction accuracy 0.27) through step 5000 and had reached 18.7 dB when we aborted it at step
8400. A 3000-step smoke run with scheme 3 ended at 18.6 dB, and the final scheme-3 run was at
20.6 dB at step 5000 and 34.8 dB at the end (§8). Schemes 2 and 3 never had the problem;
VideoRoPE [14] discusses the allocation question in depth.

**Notice.** M-RoPE's real trick is not the 3-D part but the *text* part: text ids are equal on
all three axes, so for text tokens the 3-D rotation is bit-identical to the base model's 1-D
RoPE (`test_rope3d_reduces_to_1d_rope_for_equal_ids`). That is what lets a VLM reuse a
pretrained LLM's weights without re-learning positions, and why the video grid is offset by
`text_len` rather than restarting at 0: ids must never collide across modalities.

---

## §2 The world: Moving MNIST with captions

**Background.** A dataset you can regenerate from a seed is a dataset with an oracle. Moving
MNIST [20] is the classic video toy: digits sliding with constant velocity and reflecting off
the walls. SIMPLIFIED: clips are 16 frames of 32×32 *pixels*; every real system (CogVideoX,
Wan, HunyuanVideo) diffuses 16-channel 3-D causal VAE latents at 8× spatial / 4× temporal
compression, and Stable Video Diffusion [5] 4-channel per-frame latents. Nothing downstream
changes except the channel count fed to `patch_embed`. Each clip has 1 or 2 digits, each with
a start position, a direction from the 8 compass directions, a speed in {1, 2} pixels per frame,
and exact reflection off the walls: a step that overshoots a wall is mirrored back and the
velocity component flips,

```math
y \leftarrow -y \;\; (y < 0), \qquad y \leftarrow 2\, y_{\max} - y \;\; (y > y_{\max}), \qquad y_{\max} = S - s_\text{digit},
\qquad (4)
```

and the same for $x$. The caption is produced from the same parameters: *"a 3 moves up and
right quickly and bounces, a 7 moves down slowly."* Starts are chosen so that no digit bounces
during the first 3 frames, which makes the caption's direction words an exact statement about
early motion. The caption is tokenised with the base model's TinyStories BPE tokenizer
(`results/`), padded to 24 tokens with `<|endoftext|>`.

**Spec.** `MovingMNIST.trajectory(start, dy, dx, speed, n)`: eq. 4 applied after each step,
returning the $(n, 2)$ positions and whether any bounce happened. `_safe_start(u, dy, dx,
speed)`: maps two uniforms to an integer start with a margin of `SAFE_FRAMES · speed` on a
moving axis. `render(digits (n, D, s, s), positions (n, D, T, 2), present (n, D))`: vectorised,
one `scatter_reduce(amax)` per digit slot, no loop over clips or frames. `sample(n, generator)`:
draw order fixed by the docstring (`num_digits`, image index, direction, speed, start, all
$(n, D)$ with $D$ = `max_digits`; unused slots consume their draws and render absent).
`direction_words`, `describe`. `TextCodec` is provided. The grader uses the *reference*
`centroid` and `direction_accuracy` as oracles here, so §6 is not a prerequisite.

> **Problem (moving_mnist): A deterministic world with captions (2 points)**
>
> (a) Implement `direction_words`, `describe`, `MovingMNIST.trajectory`,
> `MovingMNIST._safe_start`, `MovingMNIST.render` and `MovingMNIST.sample` (2 points).
> **Deliverable:** code passing
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "generator or trajectory or description or rendered_pixels or text_codec"
> ```
> `test_trajectory_bounce_is_exact_reflection` pins the rows 16, 18, 16, 14, 12 for a digit
> starting at 16 and moving down 2 px/frame with $y_{\max} = 18$. `test_description_words`
> compares caption strings exactly. `test_rendered_pixels_follow_the_trajectory` requires the
> intensity centroid of every single-digit clip to move by exactly the trajectory's
> displacement (to 0.05 px) and `direction_accuracy == 1.0` on ground truth. Six functions;
> budget an hour. The renderer is the only hard one: build $(n, T, s^2)$ index and value
> tensors per digit slot and `scatter_reduce_` them into a flat $(n, T, S^2)$ canvas.

**Notice.** `test_rendered_pixels_follow_the_trajectory` checks that the intensity centroid
of the rendered clip moves by exactly the trajectory's displacement. That centroid tracker
is also the evaluation metric in §6. Build the metric and the data from the same oracle
and you can never fool yourself about what "the model followed the text" means.

---

## §3 The video DiT

**Background.** DiT [6] is a plain Transformer whose blocks are modulated by the diffusion
time: adaptive LayerNorm produces per-block `shift`, `scale` and a residual `gate` from the
time embedding, and the modulation layer is **zero-initialised** (adaLN-Zero), so every block
starts as the identity and the network starts by predicting zero velocity. The time enters
through sinusoidal features in the DiT convention,

```math
e(t) = \big[\, \cos(1000\, t\, f_i) \;\big|\; \sin(1000\, t\, f_i) \,\big]_{i < 128}, \qquad f_i = 10000^{-i / 128},
\qquad c = W_2\, \text{silu}(W_1\, e(t)),
\qquad (5)
```

and each block computes

```math
\begin{aligned}
(\beta_a, \gamma_a, g_a, \beta_f, \gamma_f, g_f) &= W_\text{ada}\, \text{silu}(c), \qquad W_\text{ada} = 0 \text{ at init}, \\
x &\leftarrow x + g_a \odot \text{Attn}\big(\text{RMSNorm}(x)(1 + \gamma_a) + \beta_a\big), \\
x &\leftarrow x + g_f \odot \text{SwiGLU}\big(\text{RMSNorm}(x)(1 + \gamma_f) + \beta_f\big).
\end{aligned}
\qquad (6)
```

Attention is bidirectional over the whole `[text ; video]` sequence, so text conditions the
video *in context*, with no cross-attention module. That is CogVideoX's layout (text tokens in
the sequence; CogVideoX additionally gives text its own adaLN gates,
`CogVideoXLayerNormZero`). It is **not** universal: Wan 2.1 cross-attends to umT5 text in every
block (`attn2`), and HunyuanVideo runs dual-stream blocks (separate text and video weights,
joint attention) followed by single-stream blocks. Ours shares every weight between text and
video, SIMPLIFIED relative to all three. A one-channel **mask** (1 = this frame is given clean)
is concatenated to the input so the network knows which frames are conditioning and which are
noise. This is Wan-I2V's recipe (binary mask + clean latent concatenated); CogVideoX-I2V
concatenates the zero-padded conditioning latent with no mask, and Stable Video Diffusion has
no mask channel at all (noise-augmented latent concat plus a CLIP embedding).

Inside attention, queries and keys are RMS-normalised per head before RoPE (QK-norm [11]).
Because a rotation preserves norms and RMSNorm fixes $`\|q\| = \sqrt{d_h}\, g_q`$, the logits
are bounded,

```math
\frac{|q \cdot k|}{\sqrt{d_h}} \;\le\; \frac{\|q\|\,\|k\|}{\sqrt{d_h}} \;=\; \sqrt{d_h}\; g_q\, g_k,
\qquad (7)
```

with $g_q, g_k$ the learned RMSNorm gains (written as scalars; with per-dimension gains read
$\max_i |g_{q,i}| \cdot \max_i |g_{k,i}|$), so no input scale can saturate the softmax.

**Attention cost.** With $N = L + N_v$ tokens and width $d$, the two matrix products of
attention ($QK^\top$ and $PV$) cost, per block,

```math
\text{MACs}_\text{attn} = 2 N^2 d, \qquad \text{MACs}_\text{proj} = 4 N d^2, \qquad
\text{MACs}_\text{ffn} = k\, N d\, d_\text{ff} \;\; (k = 2 \text{ for GELU}, 3 \text{ for SwiGLU}),
\qquad (8)
```

and only the first term is quadratic in $N$. At our 1048 tokens it is a minority of the
compute; at the tens of thousands of tokens a 5-second 480p latent produces it is the
majority, which is why every production video DiT paper is partly a paper about attention
(windowed, factorised, sparse, or simply FlashAttention at scale).

**Spec.** `timestep_embedding(t, dim)`: eq. 5's $e(t)$ (all cosines first).
`Attention.forward(x (B, N, d), pos, key_mask (B, N) | None)`: the packed `qkv(x)` is viewed
as `(B, N, 3, heads, d_head)` and unbound on dim 2 (the test reads the weights that way); then
QK-norm with the provided `q_norm` / `k_norm` RMSNorms over $d_h$, the 3-D RoPE on q and k, and
`F.scaled_dot_product_attention` with a *key*-padding mask: padded text tokens are hidden as
keys but still computed as queries. `DiTBlock.forward(x, c, pos, key_mask)`: eq. 6.
`VideoDiT.forward(x_t (B, T, C, S, S), t (B,), text_ids (B, L), text_mask (B, L), clean_mask
(B, T) | None)`: embed text and `[x_t ; mask]` patches, run the blocks with the M-RoPE ids and
the key mask `[text_mask ; ones]`, final adaLN + zero-initialised head on the video tokens
only, `unpatchify`.

> **Problem (video_dit): The video DiT (3 + 2 points)**
>
> (a) Implement `timestep_embedding`, `Attention.forward`, `DiTBlock.forward` and
> `VideoDiT.forward` (3 points). **Deliverable:** code passing
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "adaln or bidirectional or clean_mask_channel or qk_norm or depends_on_time or timestep_embedding or key_mask"
> ```
> At init the output must be *exactly* zero and every block *exactly* the identity
> (`torch.equal`). A masked text token must not change the output (to 1e-5 through the whole
> DiT, bit-for-bit in `test_attention_key_mask_hides_keys_but_keeps_queries`); a visible one must; the last frame must influence the first (bidirectional); the output must change
> with $t$ (a model that feeds a constant to adaLN passed everything else);
> `timestep_embedding(0.5, 4)` is pinned to $[\cos 500, \cos 5, \sin 500, \sin 5]$;
> `test_attention_qk_norm_bounds_logits` checks eq. 7 on the normalised projections and that
> scaling the input by 1000 scales the output by 1000 to a relative 1e-3 (only $V$ is linear in
> the input; the attention pattern must not move).
>
> (b) *Written: tokens and attention FLOPs at Wan 2.1 and CogVideoX shapes* (2 points).
> Wan 2.1 T2V-1.3B at 480p takes 81 frames of 480 × 832 pixels; its VAE keeps the first frame
> and compresses the rest 4× in time ($1 + (F - 1)/4$ latent frames) and 8× in space into 16
> channels; the DiT patchifies the latent with $(p_t, p_h, p_w) = (1, 2, 2)$, has $d = 1536$,
> a GELU FFN with $d_\text{ff} = 8960$, and 30 blocks (ignore its cross-attention to the 512
> text tokens, which adds about 5%). CogVideoX-5B takes 49 frames of 480 × 720 through the same
> VAE ratios, patch 2, and puts 226 text tokens in the sequence. (i) Give the latent shape
> $(T_\ell, H_\ell, W_\ell)$ and the number of video tokens for both. (ii) For Wan at 480p,
> compute the three terms of eq. 8 per block and the share of the attention matrices in the
> block's compute; then the attention-matrix FLOPs (2 × MACs) of a full 30-block forward pass. (iii) Wan 14B at 720p sees 81 frames of 720 × 1280 with the same ratios: how many tokens, and
> by what factor do the attention-matrix MACs grow relative to 480p? (iv) Do the share
> computation of (ii) for this module's trained model ($N = 1048$, $d = 384$, SwiGLU $d_\text{ff}
> = 1024$). **Deliverable:** a table with the two token counts, the three Wan MAC terms, the Wan
> share, the 30-block attention FLOPs, the 720p token count and growth factor, and our share;
> two significant figures; one sentence on what makes 3-D full attention the cost driver.

**Warning (we hit this too).** DiTs without QK-norm grow their attention logits. The training
log never recorded them, so we re-measured from the saved checkpoints on 16 held-out clips: at
step 3000 of the no-QK-norm smoke run (`data/video/runs/smoke_rope`) the largest $|q \cdot k| / \sqrt{d_h}$
was already 137 in layer 5 (108 in layer 3); at step 10 000 of the full no-QK-norm run it was
2479 in layer 0. The final QK-norm model peaks at 30 (layer 6), under its eq. 7 bound of 35.
That full run at lr 5e-4 (bf16) trained beautifully to step 10 000 (24.3 dB) and then
diverged within 500 steps (smoothed loss 0.014 at step 10 000, 0.52 at 10 500, gradient norm
290 by 10 700); resuming the healthy 10k checkpoint at a lower lr diverged the same way (gradient
norm 1592 at step 10 600).
Normalising q and k per head (Dehghani et al. 2023, *Scaling ViTs to 22B* [11]) caps the
logits at $`\sqrt{d_h}\, g_q g_k`$ (eq. 7) and is now standard: CogVideoX uses LayerNorm QK-norm,
Wan 2.1 and HunyuanVideo RMSNorm (as here), SD3 RMSNorm. The test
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

**Background.** Rectified flow / flow matching [7, 8] draws a straight line from data to
noise and trains the network to predict the constant velocity along it,

```math
x_t = (1 - t)\, x_0 + t\, \varepsilon, \qquad \frac{d x_t}{d t} = \varepsilon - x_0 = \frac{x_t - x_0}{t},
\qquad (9)
```

```math
\mathcal{L} = \mathbb{E}_{t, x_0, \varepsilon}\; \frac{1}{|\mathcal{G}|} \sum_{\tau \in \mathcal{G}}
\big\| \hat v_\theta(x_t, t, \text{text})_\tau - (\varepsilon - x_0)_\tau \big\|^2_\text{mean over pixels},
\qquad (10)
```

where $\mathcal{G}$ is the set of *generated* frames (clean conditioning frames enter $x_t$ as
$x_0$ and are excluded from the sum). Sampling integrates $dx/dt = \hat v$ from $t = 1$ to $0$
with any ODE solver; on the grid $t_0 = 1 > t_1 > \dots > t_K = 0$,

```math
\begin{aligned}
\text{Euler:}\quad x_{k+1} &= x_k - \Delta t_k\, \hat v(x_k, t_k), \\
\text{Heun:}\quad \tilde x_{k+1} &= x_k - \Delta t_k\, \hat v(x_k, t_k), \qquad
x_{k+1} = x_k - \frac{\Delta t_k}{2}\Big(\hat v(x_k, t_k) + \hat v(\tilde x_{k+1}, t_{k+1})\Big),
\end{aligned}
\qquad (11)
```

with the clean frames re-imposed on $x_k$ and on $\tilde x_{k+1}$ before every model call.
Heun [21] is second order and costs two model calls per step; the last step, into $t = 0$, is
a plain Euler step because the model is never trained at $t = 0$, so Heun with $K$ steps makes
$2K - 1$ calls. Compared with DDPM this is the same family with a different schedule and
parameterisation, but the straight path makes few-step sampling work and the math fits in
three lines. SD3 [9] samples $t$ from a logit-normal,

```math
t = \sigma(z), \;\; z \sim \mathcal{N}(0, 1), \qquad p(t) = \frac{\varphi(\mathrm{logit} t)}{t (1 - t)},
\qquad (12)
```

so training concentrates on the middle noise levels where the problem is hardest. Fidelity:
Wan 2.1 and HunyuanVideo train exactly this objective (`flow_prediction` /
`FlowMatchEulerDiscreteScheduler` in their released configs); CogVideoX 1.x *and* 1.5 are
v-prediction DDPM with a zero-terminal-SNR schedule (`CogVideoXDDIMScheduler`,
`prediction_type: v_prediction`), the same family with a different parameterisation; Stable
Video Diffusion is EDM-style v-prediction (`sigma_max = 700`).

![Figure 3](samples/fig_flow_path.png)

*Figure 3. Left: the straight paths of eq. 9 from data (dots) to noise (crosses); the velocity
is constant along each path, which is why one exact Euler step from $t = 1$ lands on $x_0$ and
why the oracle test of Problem (flow_matching) can be exact. Right: the logit-normal density of
eq. 12 against the uniform; the training time steps land four times as often at $t = 0.5$ as
at $t = 0.1$.*

**Spec.** `sample_t_logit_normal(n, generator)`: eq. 12. `interpolate(x0, eps, t)`: eq. 9
with $t$ broadcast over $(B, T, C, H, W)$. `flow_matching_loss(model, x0, text_ids, text_mask,
clean_mask, generator, t, eps)`: eq. 10 with `x0` mapped from pixels $[0, 1]$ to flow space
$[-1, 1]$ first (`to_flow`), clean frames substituted before the model call, mean squared
error over generated frames only. `predict_velocity` (CFG, §5). `sample(model, text_ids,
text_mask, cond_video, clean_mask, steps, guidance, method, generator)`: eq. 11 on
`linspace(1, 0, steps + 1)`; clean frames re-imposed after every step *and* at the Heun
midpoint; the last Heun step is Euler; the clean frames are copied from the pixel-space input
bit-for-bit at the end.

> **Problem (flow_matching): Flow matching, the loss and two samplers (3 + 3 points)**
>
> (a) Implement `sample_t_logit_normal`, `interpolate`, `flow_matching_loss` and `sample`
> (3 points). **Deliverable:** code passing
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "interpolate or loss_sees or logit_normal or recover_x0 or curved"
> ```
> `test_interpolate_endpoints_and_loss_formula` is exact at $t = 0$ and $t = 1$ and checks eq.
> 10 against a hand computation with a zero model. `test_euler_and_heun_recover_x0_with_oracle_velocity`
> plugs in a model that knows $x_0$ and therefore the exact velocity $(x_t - x_0)/t$; frame 0 is
> given clean and a spy asserts it arrives clean at *every* call while lying about its
> velocity there, so a sampler that re-imposes the clean frames only at the end drifts and
> fails; it also counts model calls (Heun with 3 steps makes 5). A straight-line oracle cannot
> tell Heun from Euler (both are exact), so `test_heun_beats_euler_on_curved_velocity` uses
> $v = 2 t c$: with 4 steps Euler's error is $0.25 |c|$, Heun's $0.0625 |c|$. The logit-normal
> test pins $\mathrm{std}(t)$ to 0.19–0.23 (uniform would be 0.29).
>
> (b) *Written: the flow-matching target* (2 points). Starting from eq. 9, (i) show that the
> velocity along the path is constant in $t$ and equals $(x_t - x_0)/t$, and conclude that an
> Euler step with the *exact* velocity from any $t$ to any $t' < t$ lands exactly on $x_{t'}$
> (so the oracle test is exact for any number of steps); (ii) show that the minimiser of eq. 10
> over all functions is $v^*(x_t, t) = \big(x_t - \mathbb{E}[x_0 \mid x_t]\big) / t$, i.e. the
> velocity network is a denoiser in disguise; (iii) for one-dimensional Gaussian data $x_0 \sim
> \mathcal{N}(0, \sigma^2)$ compute $\mathrm{Var}[x_0 \mid x_t]$ and hence the irreducible
> loss $\mathrm{Var}[\varepsilon - x_0 \mid x_t]$ as a function of $t$; give its values at
> $t \to 0$ and $t \to 1$. **Deliverable:** a derivation of at most ten lines plus the two
> limiting values.
>
> (c) *Written: the logit-normal density* (1 point). Derive $p(t)$ in eq. 12 from $t =
> \sigma(z)$, $z \sim \mathcal{N}(0, 1)$, and compute $p(0.5) / p(0.1)$ to two significant
> figures. **Deliverable:** the derivation (three lines) and the ratio.

**Notice.** The velocity loss can have an irreducible floor: part (b)(iii) computes it for
Gaussian data, where $x_t$ never pins $x_0$ down exactly and the leftover uncertainty, divided
by $t$, costs a loss of 1 per pixel as $t \to 0$. How large the floor is depends on the data: in
this world the future is deterministic given the first frame and the caption, so the
conditioned clips have none, and only the sixth of each batch trained with no clean frames
(random start positions) does. Either way the §8 loss kept falling 2× while PSNR rose 10 dB
(§8 Notice). Do not read a flow-matching loss curve the way you read a language-model loss
curve; sample and measure instead.

---

## §5 Conditioning and classifier-free guidance

**Background.** Three conditioning signals, three mechanisms. Text: in-context tokens
(bidirectional attention does the rest). First frame or video prefix: clean frames with the
mask channel, never noised, excluded from the loss, re-imposed at every sampling step.
Dropping the caption with probability 0.1 during training gives the model an unconditional
mode, which is what classifier-free guidance [10] needs:

```math
\hat v_g = \hat v_u + g\, (\hat v_c - \hat v_u), \qquad
\hat v_u = \hat v_\theta(x_t, t, \varnothing), \;\; \hat v_c = \hat v_\theta(x_t, t, \text{text}),
\qquad (13)
```

where $\varnothing$ masks every text token. With $g = 1$ this is exactly the conditional model;
$g > 1$ extrapolates away from the unconditional prediction. Because the velocity of a Gaussian
path is an affine function of the score, eq. 13 is the velocity of the sharpened distribution
$`p(x_t \mid c)^{g}\, p(x_t)^{1 - g} \propto p(x_t)\, p(c \mid x_t)^{g}`$: guidance up-weights the
evidence for the caption by a power of $g$.

**Spec.** `make_clean_mask(B, T, num_clean)` (provided). `apply_condition_dropout(text_mask,
clean_mask, p_text, p_frames, generator)`: with probability `p_text` mask the whole caption of a
sample, with probability `p_frames` clear its clean frames, independently per sample.
`predict_velocity(model, x, t, text_ids, text_mask, guidance, clean_mask)`: eq. 13, with a
single conditional pass when $g = 1$ (bit-identical to the plain model) and the clean frames
kept in both branches.

> **Problem (conditioning): Three conditioning signals and guidance (2 + 1 points)**
>
> (a) Implement `apply_condition_dropout` and `predict_velocity` (2 points). **Deliverable:**
> code passing
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "sampler_keeps or condition_dropout"
> ```
> `test_sampler_keeps_clean_frames_exact_and_guidance_one_is_unguided` requires the sampled
> clean frames to equal the conditioning bit-for-bit, $g = 1$ to match the plain model, and
> $g = 3$ to match $\hat v_u + 3(\hat v_c - \hat v_u)$ computed by hand.
> `test_condition_dropout_rates_and_masks` measures the two dropout rates on 4000 samples.
>
> (b) *Written: what guidance costs and what it is* (1 point). `play` defaults to Heun with 32
> steps. How many model forward passes does one clip cost at $g = 1$, and how many at $g = 2$
> (and how would you batch them)? Then show in two lines that eq. 13 reduces to $\hat v_c$ at
> $g = 1$ and to $\hat v_u$ at $g = 0$, and say in one sentence why high $g$ oversaturates
> images and makes videos jitter. **Deliverable:** the two counts and the three sentences.

**Notice.** Guidance here is on the text only; the first frame stays in both branches. You
could also guide on the frame (drop it during training, extrapolate at sampling): Stable
Video Diffusion, InstructPix2Pix and DynamiCrafter expose such an image-guidance scale next
to the text one, while Wan-I2V ships a single text scale. Each guidance scale is an
extrapolation outside the training distribution, which is why high scales oversaturate images
and make videos jitter. The test pins $g = 1$ to bit-equality with the plain model so a sign
error in the extrapolation cannot hide.

---

## §6 Evaluation with exact oracles

**Background.** Video generation papers report FVD and, for the systems in Appendix A,
VBench and human preference studies; all need pretrained judges and tell you little about any
single clip (SIMPLIFIED: we replace them with exact oracles, which only a synthetic world
affords). In this world you can do better. Given the first frame and the caption the future is
deterministic, so reconstruction metrics against the exact future are meaningful,

```math
\text{PSNR}(a, b) = 10 \log_{10} \frac{1}{\text{MSE}(a, b)} \;\; \text{dB}, \qquad a, b \in [0, 1],
\qquad (14)
```

```math
\text{SSIM}(a, b) = \Big\langle \frac{(2 \mu_a \mu_b + c_1)(2 \sigma_{ab} + c_2)}{(\mu_a^2 + \mu_b^2 + c_1)(\sigma_a^2 + \sigma_b^2 + c_2)} \Big\rangle_{\text{windows}},
\qquad c_1 = 0.01^2,\; c_2 = 0.03^2,
\qquad (15)
```

with means and (biased) variances over a uniform $7 \times 7$ window [18]. The intensity
centroid of a single-digit clip,

```math
\bar y_\tau = \frac{\sum_{y, x} y\, I_\tau(y, x)}{\sum_{y, x} I_\tau(y, x)}, \qquad
\bar x_\tau = \frac{\sum_{y, x} x\, I_\tau(y, x)}{\sum_{y, x} I_\tau(y, x)}, \qquad
\text{dir} = \mathrm{sign}_{\pm 0.5}\big(\bar{c}_{n_c - 1 + 3} - \bar{c}_{n_c - 1}\big),
\qquad (16)
```

between the last given frame $n_c - 1$ and the third generated frame after it (frames 0 and 3
when one frame is given) tells you whether the motion matched the expected direction (the sign
with a 0.5-pixel dead zone, so a static axis reads 0). With one given frame the expected
direction is the caption's, exact because no digit bounces in the first three steps; with more
given frames the window can contain a bounce, so the expected direction is the ground-truth
clip's own motion over the same window (the frames override the text). The baseline that
matters is "repeat the last given frame": any model that does not beat it has learned nothing
about motion.

**Spec.** `psnr(a, b, frames)`: eq. 14 per clip over the selected frames. `ssim(a, b,
window=7)`: eq. 15 per clip. `centroid(video)`: $(B, T, 2)$ as $(y, x)$. `motion_direction(video,
k=3, dead_zone=0.5, start=0)`: $(B, 2)$ in $`\{-1, 0, 1\}`$ from frame `start` to frame `start + k`.
`direction_accuracy(video, clips, k=3, num_cond=1, target=None)`: fraction of single-digit clips
whose motion from frame `num_cond − 1` to frame `num_cond − 1 + k` (clamped to the clip) matches
the caption's `(dy, dx)`, or, when the ground-truth clips are passed as `target`, their motion over
the same window; the defaults reproduce frame 0 → 3 against the caption.
`repeat_last_frame_baseline` and `evaluate` are provided.

> **Problem (evaluation): Exact oracles and a dumb baseline (2 + 1 points)**
>
> (a) Implement `psnr`, `ssim`, `centroid`, `motion_direction` and `direction_accuracy`
> (2 points). **Deliverable:** code passing
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "metrics_sanity or direction_accuracy"
> ```
> `test_metrics_sanity` requires PSNR above 90 dB and SSIM 1.0 (to 1e-4) for identical clips,
> a centroid of $(2, 3)$ for a single bright pixel at row 2, column 3, and the correct sign for
> a 3-row move. Direction accuracy on ground-truth clips must be exactly 1.0 and on shuffled
> clips below 0.5 (chance is 1/8).
>
> (b) *Written: reading decibels* (1 point). The §8 table reports 35.7 dB for the model with
> one given frame, 15.5 dB for the repeat-last-frame baseline and 44.4 dB with four given
> frames; the Try it output reports 19.4 dB for a two-digit clip. Convert each to a root-mean-square pixel error in 8-bit
> grey levels (0–255). Then say in one sentence whether the mean of per-clip PSNRs (what the
> table reports) is above or below the PSNR of the pooled MSE, and why. **Deliverable:** four
> numbers (two significant figures) and the sentence.

**Notice.** Repeat-last-frame scores a PSNR around 15.5 dB and SSIM about 0.53 on this data. The
smoke runs in §8 sat *below* that for the first few thousand steps while their loss was
falling nicely: the model was producing speckle. If you only track the loss you will ship
that model. Always keep a dumb baseline in the evaluation table.

---

## §7 Autoregressive-in-time generation

**Background.** Generating a long video in one shot costs attention quadratic in the total
token count (eq. 8) and fixes the length at training time. Diffusion-forcing-style models
[15] (and the causal video models behind interactive "world models", CausVid [16] and
Self-Forcing [17]) generate a chunk of frames, promote it to clean context, and continue. The
provided `sample` already supports an arbitrary clean prefix, so the autoregressive sampler is
a loop that grows the clean mask. SIMPLIFIED: one noise level for all frames being generated;
Diffusion Forcing, CausVid and Self-Forcing give every frame its own $t$ and train for it.

**Spec.** `sample_autoregressive(model, text_ids, text_mask, cond_video, num_cond, chunk,
steps, guidance, generator)`: start with `num_cond` clean frames, run `sample` with the current
clean mask, commit the next `chunk` frames, repeat until all $T$ frames are committed.

> **Problem (ar_time): Autoregressive-in-time generation, optional (1 point)**
>
> (a) Implement `sample_autoregressive` (1 point). **Deliverable:** code passing
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "autoregressive"
> ```
> With `num_cond = 2, chunk = 3, T = 8` a spy must see the model called with 2 and then 5 clean
> frames, each time with the committed frames exactly clean, and the oracle must reproduce
> the video to 1e-4.

**Notice.** This is where video meets Module 1 (`modules/01_engine/README.md`). Once frames
become clean context their K/V never change again, exactly like text tokens in a KV cache, so a
causal video model can cache them and pay attention cost only for the new chunk. Bidirectional
models like the one here cannot, because every denoising step recomputes attention over all
tokens, which is why "real-time video generation" papers are mostly about making the time
axis causal.

---

## §8 Training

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

> **Problem (training): Train the model and beat the baseline (2 points)**
>
> Run the full recipe above (or the smoke test if you are short on GPU time) and evaluate it.
> **Deliverable:** `modules/05_video/results.md` written by `eval` with the metrics table and
> the sample sheet, plus
> ```bash
> VIDEO_IMPL=skeleton python -m pytest modules/05_video/test_video.py -k "short_training or trained_checkpoint"
> ```
> `test_short_training_reduces_loss` trains a small model for 400 steps on the GPU and requires
> the loss to halve; `test_trained_checkpoint_beats_repeat_last_frame_and_follows_text` scores
> the checkpoint at `data/video/ckpt/final.pt` on 64 held-out clips and requires PSNR at least
> 2 dB above the repeat-last-frame baseline and direction accuracy above 0.5.

**What happened (one H200, shared with another job, 7.6 it/s).** 40 000 steps × 64 clips
≈ 2.6 M clips in 88 minutes; 25.6M parameters (21.8M outside the text embedding), bf16
autocast, peak lr 3e-4, cosine to 10 %. The run was *not* the first attempt, and the two
failures are the most instructive part of this module (§1 and §3 warnings): with the
shared-table RoPE slice (scheme 1) the model sat at 15.3 dB through 5000 steps (below the 15.5 dB
repeat-last-frame baseline, while the final run was at 20.6 dB) and was aborted at 18.7 dB after
8400; with interleaved RoPE
but no QK-norm, lr 5e-4 reached 24.3 dB at 10 000 steps and then diverged in 500 steps. The
final recipe (interleaved axes + QK-norm):

| step | PSNR (cond 1) | SSIM | direction acc | repeat-last PSNR / SSIM |
|---|---|---|---|---|
| 5 000 | 20.6 | 0.68 | 0.73 | 15.5 / 0.54 |
| 10 000 | 24.8 | 0.80 | 0.97 | |
| 20 000 | 30.2 | 0.87 | 1.00 | |
| 30 000 | 33.6 | 0.90 | 1.00 | |
| 40 000 | 34.8 | 0.90 | 1.00 | |

`eval` (`modules/05_video/results.md`, `modules/05_video/results/metrics.json`). Clip counts
differ by row type: the metric table uses 128 held-out clips per row; the text-control strips
use 4 first frames × 4 captions; the autoregressive number is on the first 4 clips only; the
GPU test uses 64 clips.

| given frames | sampler steps | PSNR | SSIM | direction acc | repeat-last PSNR / SSIM |
|---|---|---|---|---|---|
| 1 | 4 | 35.7 | 0.898 | 1.00 | 15.5 / 0.53 |
| 1 | 16 | 35.3 | 0.896 | 1.00 | |
| 1 | 64 | 34.6 | 0.895 | 1.00 | |
| 4 | 4 | 44.4 | 0.980 | 1.00 | 15.4 / 0.54 |
| 4 | 16 | 45.5 | 0.981 | 1.00 | |
| 4 | 64 | 44.5 | 0.980 | 1.00 | |

Chance direction accuracy is 0.125, over the 66 single-digit clips of the 128. The column
follows eq. 16: with one given frame it compares frames 0 and 3 against the caption; with four
given frames it compares frames 3 and 6 (the first three generated frames) against the
ground-truth motion over the same window, since the caption's direction is stale once a digit
has bounced (on these clips the caption only matches the true frame 3 → 6 motion 52% of the
time). An earlier version of the metric compared frames 0 and 3 regardless of the number of
given frames, which for the lower three rows scored only conditioning frames; the column was
recomputed with the corrected metric on Dec 21 2026 and every row still reads 1.00 (random
noise in the generated frames scores 0.15 under the corrected metric). Autoregressive-in-time
sampling in chunks of 4 frames (§7) scores 30.9 dB on the same clips, lower than one-shot
because errors compound.

**Read the table like a researcher.** (i) The future is deterministic given frame 0 and the
caption, so 4 Euler steps are as good as 64: there is nothing to sample; the extra steps only
add quantisation drift. On a stochastic dataset this column would look very different.
(ii) Four given frames make the velocity visible and the caption redundant: +10 dB.
(iii) PSNR climbs smoothly from the start; what moved the needle were the two architecture
fixes, not hyper-parameters. (iv) Failure modes visible in the sample sheet: two *identical*
digits whose paths cross get merged or lose one copy (`cond1_02`), and captions that leave out
"and bounces" (which is almost always present in training) are followed less reliably (2 of
16 rows in the text-control strips move the wrong way).

**Notice.** The loss curve of this run is a poor proxy for the samples: between step 10 000 and
step 40 000 the smoothed loss fell from 0.017 to 0.008, about 2×, while PSNR rose from 24.8 dB
to 34.8 dB, a 10× drop in pixel error. The loss is an average over every flow time and over all
1024 tokens, most of them black background that the model gets right early; the digit pixels
that decide PSNR are a small part of that average. The two numbers that caught the
failed runs were not losses: a PSNR *below the repeat-last-frame baseline* at 5000 steps
(scheme 1 RoPE) and a maximum attention logit in the hundreds (no QK-norm; 137 at step 3000 of
the smoke run, re-measured from the checkpoint because the log never recorded it). Put both in
your training log before you put the loss there.

---

## Try it

`play` loads `$NANO_DATA/video/ckpt/final.pt` by default: get it with
`bash scripts/download_checkpoints.sh video`, or copy your own `runs/full/ckpt.pt` there (or
pass `--ckpt`). The text-only and `--digits` forms also need the raw MNIST digits
(`python -m nano_everything.video.train prepare`, 45 MB) because they draw the first frame
from MNIST; `--first-frame` and `--continue` need only the checkpoint. Every call writes
`<out>.gif`, a frame strip `<out>.png` (given frames have a grey border), `<out>.npz` (the raw
video, reusable with `--continue`) and `<out>_frame0.png` (the first frame, reusable with
`--first-frame`), then prints the centroid motion it measured on the generated frames in
px/frame (under 0.5 px/frame on both axes is reported as "still"). Runs in a few seconds on one
GPU; CPU works too. Missing checkpoint or MNIST files produce a one-line hint, not a traceback.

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
not the language. Stick to the template for two digits, or train with caption augmentation
(Appendix B).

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

![Figure 4](samples/showcase_gallery.gif)

*Figure 4. The showcase gallery: eight clips of the released checkpoint selected by the
objective filter of `make_showcase.py` (model on the left of each panel, exact simulator on
the right), six single-digit captions covering six directions at 49–55 dB and the two best
two-digit captions at 22.6 and 22.9 dB.*

```
$ python -m nano_everything.video.train play --continue data/video/play/5.gif --num-cond 6 --text "a 5 moves down and left quickly and bounces." --out data/video/play/5_cont
conditioning: 6 frames of modules/05_video/samples/play_5.gif
centroid motion over the first 3 generated frames: dy -1.98 dx +1.99 px/frame -> up and right
```
![](samples/play_5_cont.png)
![](samples/play_5_cont.gif)

Prefix continuation: the six given frames end just after the 5 has hit the bottom-left
corner, so "up and right" is the physically correct continuation even though the caption
still says "down and left"; the frames override the text, as they should. The digit gets a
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
separate factors, which is exactly what the mask-channel conditioning of §3 was supposed to
buy. Try other shapes; they break down when the shape is larger than a digit.

**Simulator-checked trajectory accuracy.** The showcase sweep above is the systematic check
we have: 48 single-digit text-only prompts (16 captions covering every direction × both
speeds, 3 seeds each, random digit classes and positions), each compared against the exact
future rendered by the simulator from the same start (`samples/showcase.md`):

| | direction correct | median PSNR vs exact future | worst clip |
|---|---|---|---|
| 48 single-digit prompts | 48 / 48 | 45.1 dB | 29.9 dB |

The spread is wide: the eight kept clips sit at 49–55 dB, all of them "quickly" prompts, while
four of the five worst clips in `showcase.md` (29.9–35.8 dB) are "slowly" prompts. We do not have a
verified explanation for the gap; one hypothesis is that "slowly" leaves a one-frame ambiguity
about when the first pixel of motion lands. Honest summary: single digits are legible for all
16 frames, follow the stated direction every time and bounce correctly; two digits work with
template captions (19 dB, both legible) but not with free-form text; identical digits crossing
paths is the one in-distribution failure we found.

---

## Appendix A: how this maps to the real system

Named systems: CogVideoX-5B / 1.5-5B (Zhipu 2024) [2], Wan 2.1 T2V-1.3B / 14B and Wan-I2V
(Alibaba 2025) [3], HunyuanVideo (Tencent 2024) [4], Stable Video Diffusion (Stability 2023)
[5], Qwen2-VL / Qwen3-VL for the position scheme [12, 13]. Verified against the released
Hugging Face configs and the `diffusers` / `transformers` sources. Verdicts: SAME = the
mechanism matches up to scale; SIMPLIFIED = same mechanism, a real-system detail dropped (what
the real one is); OMITTED = the real system has a component with no counterpart here (why).

| Component | This module (`video/reference.py`) | Real systems | Verdict |
|---|---|---|---|
| Data / space | 32×32×1 pixels, 16 frames, synthetic Moving MNIST with template captions | CogVideoX: 3-D causal VAE, 16 ch, 4× temporal, 8× spatial (`AutoencoderKLCogVideoX`); Wan 2.1: 3-D causal VAE, `z_dim 16` (`AutoencoderKLWan`); HunyuanVideo: 3-D VAE, 16 ch, 4× temporal; SVD: 2-D VAE with temporal decoder, 4 ch | SIMPLIFIED (pixels for latents; only the `patch_embed` input width changes) |
| Patchify | $1 \times p \times p$ per frame, t-major (§1 `patchify`) | CogVideoX: `patch_size 2` on latents (`CogVideoXPatchEmbed`); Wan 2.1 and HunyuanVideo: $1 \times 2 \times 2$ (`patch_size_t 1, patch_size 2`); SVD: UNet, no patches | SAME |
| 3-D RoPE | one shared table, axes interleaved by quota (`rope_axes`), sections 1/4 : 3/8 : 3/8 | CogVideoX: per-axis ladders, $d/4, 3d/8, 3d/8$ (`get_3d_rotary_pos_embed`); Wan 2.1: per-axis ladders, $h = w = 2 \lfloor d/6 \rfloor$, $t$ = rest (`WanRotaryPosEmbed`); HunyuanVideo: per-axis ladders (`rope_axes_dim`); SVD: none (conv UNet) | SAME as Qwen3-VL's Interleaved-MRoPE (`recomposition_frequencies`), chosen so text stays the base 1-D RoPE; the video DiTs use per-axis ladders (§1 says why both work and the slice does not) |
| Attention | full bidirectional 3-D attention, RMSNorm QK-norm, key-padding mask on text | CogVideoX: full 3-D attention, LayerNorm QK-norm (`qk_norm="layer_norm"`); Wan 2.1: full 3-D attention, `rms_norm_across_heads`; HunyuanVideo: full 3-D attention, `rms_norm`; SVD: spatial + temporal UNet attention, no QK-norm | SAME (Wan, Hunyuan); the norm type differs from CogVideoX |
| Text conditioning | in-context tokens, all weights shared, learned embedding over the TinyStories BPE | CogVideoX: in-context tokens with separate adaLN gates for text (`CogVideoXLayerNormZero`), frozen T5-XXL; Wan 2.1: cross-attention to umT5 in every block (`attn2`); HunyuanVideo: dual-stream blocks then single-stream, LLM + CLIP encoders; SVD: CLIP image cross-attention only (no text) | SAME in kind as CogVideoX; SIMPLIFIED (shared text/video weights, an embedding trained from scratch instead of a frozen encoder); Wan / Hunyuan use a different mechanism |
| Time conditioning | adaLN-Zero from a sinusoidal $t$ embedding (§3, eqs. 5–6) | CogVideoX and HunyuanVideo: adaLN-Zero; Wan 2.1: adaLN (6-way modulation); SVD: UNet time embedding | SAME |
| Objective | flow matching, velocity $\varepsilon - x_0$, logit-normal $t$, loss on generated frames only | CogVideoX: v-prediction DDPM, zero-terminal-SNR (`CogVideoXDDIMScheduler`, 1.x and 1.5); Wan 2.1: flow (`flow_prediction`); HunyuanVideo: flow (`FlowMatchEulerDiscreteScheduler`); SVD: EDM-style v-prediction, `sigma_max 700` | SAME (Wan, Hunyuan); a different parameterisation of the same family in CogVideoX / SVD |
| Image / prefix conditioning | clean frames concatenated with a 1-channel binary mask ($(C+1) p^2$ patch embed), frames excluded from the loss | CogVideoX-I2V: zero-padded first-frame latent concatenated, no mask (`pipeline_cogvideox_image2video`); Wan-I2V: condition latents + mask concatenated (mask reshaped to 4 channels by the temporal factor, `pipeline_wan_i2v`); HunyuanVideo: T2V release; SVD: per-frame conditioning latent concatenated, no mask, plus noise augmentation and CLIP image embedding | SAME (Wan-I2V); CogVideoX-I2V and SVD do without the mask |
| Classifier-free guidance | text dropped with $p = 0.1$; $\hat v_u + g(\hat v_c - \hat v_u)$ on text only | CogVideoX: text CFG, scale ~6; Wan 2.1: text CFG, scale ~5; HunyuanVideo: distilled guidance embedding; SVD: image + noise-aug guidance, linear scale ramp | SAME in mechanism |
| Sampler | Euler / Heun on `linspace(1, 0)`, clean frames re-imposed each step | CogVideoX: DDIM (50 steps); Wan 2.1: UniPC / Euler (50 steps); HunyuanVideo: flow Euler (50 steps); SVD: Euler (25 steps) | SAME (the inpainting-style reset is what the I2V pipelines do) |
| Long video | grow the clean mask chunk by chunk, single $t$ (§7) | none of the four; Diffusion Forcing / CausVid / Self-Forcing: per-frame noise levels, KV-cached causal models | SIMPLIFIED (single noise level, no cache) |
| Text encoder | none: a 10k-vocabulary embedding trained with the model | CogVideoX: frozen T5-XXL (4.7B); Wan 2.1: frozen umT5-XXL; HunyuanVideo: frozen LLM (MLLM) + CLIP; SVD: none (CLIP image embedding) | OMITTED (the vocabulary is 320 template sentences; a frozen encoder would be the whole model's size) |
| Distillation / few-step | none | none in the base releases (CausVid distils Wan 2.1 into a causal few-step model) | OMITTED (a deterministic world needs 4 steps anyway; §8 (i)) |
| Evaluation | PSNR / SSIM vs the exact future, centroid direction accuracy, repeat-last baseline | CogVideoX, Wan 2.1, HunyuanVideo: VBench and human evaluation; SVD: FVD and human evaluation | SIMPLIFIED (oracles only exist in a synthetic world) |
| Scale | 25.6M params, 1 GPU × 1.5 h | CogVideoX 2–5 B, thousands of GPU-days; Wan 2.1 1.3–14 B; HunyuanVideo 13 B; SVD 1.5 B | shrunk only |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 patches and RoPE | `diffusers` `embeddings.py` (`get_3d_rotary_pos_embed`, `CogVideoXPatchEmbed`); `transformer_wan.py` (`WanRotaryPosEmbed`); `transformers` `modeling_qwen2_vl.py` (`mrope_section`) and `modeling_qwen3_vl.py` (`recomposition_frequencies`); VideoRoPE [14] §3 (analysis) and §4 (allocation) |
| §2 the world | Srivastava et al. 2015 [20] §3.1 (the original Moving MNIST generator) |
| §3 DiT | DiT paper [6] §3 (adaLN-Zero); `diffusers` `transformer_wan.py` (`WanTransformerBlock`, `attn2`), `cogvideox_transformer_3d.py` (`CogVideoXLayerNormZero`), `transformer_hunyuan_video.py` (dual- and single-stream blocks); ViT-22B [11] §2 (QK-norm) |
| §4 flow matching | Lipman et al. [7] §4; Liu et al. [8] §2; SD3 [9] §3.1 (logit-normal, eq. 19 there); `diffusers` `scheduling_flow_match_euler_discrete.py`; Karras et al. [21] Alg. 1 (Heun) |
| §5 conditioning | Ho & Salimans [10] Alg. 1–2; `pipeline_wan_i2v.py` (mask + condition latent); `pipeline_cogvideox_image2video.py` |
| §6 evaluation | Wang et al. [18] eq. 13 (SSIM); VBench for what the real systems report |
| §7 autoregressive time | Diffusion Forcing [15] §3; CausVid [16] §4; Self-Forcing [17] §3 |

## Appendix B: extensions

- **Latent space.** Real models run on a 3-D causal VAE's latents (16 channels, 8× spatial,
  4× temporal compression in CogVideoX, Wan 2.1 and HunyuanVideo). Everything here is identical
  in latent space except the input channels; Module 17 (`modules/17_rvideo/README.md`) does
  exactly that with this module's `VideoDiT` imported unchanged.
- **Attention cost.** 1048 tokens is nothing; a 5-second 480p clip is 32,760 (Problem
  (video_dit) part (b)). Factorised spatial/temporal attention, windowed attention, and
  FlashAttention (Module 1's kernel, lifted to 3-D masks) are the answers; so is making the
  time axis causal and caching (§7).
- **Per-axis RoPE ladders.** Replace `rope_axes` by three geometric ladders (scheme 2) and
  confirm that the relativity test still passes and the 1-D reduction test no longer does.
- **Text encoder.** Production models use a frozen encoder (T5-XXL in CogVideoX, umT5 in Wan,
  an LLM plus CLIP in HunyuanVideo) and either in-context tokens or cross-attention; here the
  text embedding is trained from scratch because the vocabulary is tiny. Caption augmentation
  (paraphrases of the template) is the cheap way to make free-form text work.
- **Per-frame noise levels.** Diffusion forcing proper gives each frame its own $t$, which
  unifies prediction, interpolation and generation; the §7 sampler reuses a single $t$.
- **Image guidance.** Drop the clean frames with `p_frames > 0` (`apply_condition_dropout`
  already supports it; `train.py` passes 0, so add a flag) and add a second guidance scale on
  the frame, as SVD and DynamiCrafter do.
- **Distillation.** Few-step samplers via consistency / distribution matching distillation
  are what make these models fast enough to use; on this deterministic world 4 steps already
  suffice, so the exercise is to find a stochastic variant (random digit speeds per frame)
  where they do not.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 rope3d | 3 | 2 (b) | 5 |
| §2 moving_mnist | 2 | | 2 |
| §3 video_dit | 3 | 2 (b) | 5 |
| §4 flow_matching | 3 | 3 (b, c) | 6 |
| §5 conditioning | 2 | 1 (b) | 3 |
| §6 evaluation | 2 | 1 (b) | 3 |
| §7 ar_time (optional) | 1 | | 1 |
| §8 training (GPU) | 2 | | 2 |
| **Total** | **18** | **9** | **27** |

Code points are earned by the `-k` groups passing with `VIDEO_IMPL=skeleton`; written points
by matching Appendix D within rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (rope3d) part (b): which frequencies each axis gets</summary>

Pair $i$ rotates by $\Theta^{-2i/d_h} = 10000^{-i/32}$ rad per unit of position.

(i) Scheme 1 hands out the 32 pairs in the order $t, h, w$ with quotas $(8, 12, 12)$: $w$
receives pairs $20, 21, \dots, 31$. Scheme 3 (eq. 3) starts $t, h, w, h, w, t, h, w, t, h, w,
h, \dots$, so $w$ receives pairs $2, 4, 7, 10, \dots$ (twelve in all).

(ii) Fastest $w$ pair: scheme 1, $i = 20$: $10000^{-40/64} = 10^{-2.5} = 3.2 \times 10^{-3}$
rad per patch, $8 \times 3.2 \times 10^{-3} = 0.025$ rad ($1.4°$) across the 8-patch frame.
Scheme 3, $i = 2$: $10000^{-4/64} = 10^{-0.25} = 0.56$ rad per patch, $4.5$ rad ($258°$) across
the frame. The interleaved allocation gives the $w$ axis a pair $178\times$ finer.

| scheme | fastest $w$ pair | rad / patch | rad across 8 patches |
|---|---|---|---|
| 1, contiguous slice | 20 | 0.0032 | 0.025 |
| 3, interleaved | 2 | 0.56 | 4.5 |

(iii) Wan 2.1: $\lfloor 128 / 6 \rfloor = 21$, so $h$ and $w$ get $42$ dims $= 21$ pairs each and
$t$ gets $128 - 84 = 44$ dims $= 22$ pairs. Each axis has its own ladder starting at
$\Theta^0 = 1$, so its fastest pair rotates $1.0$ rad per latent patch (and $1.0$ rad per latent
frame on $t$): the same resolution guarantee scheme 3 gives, by a different construction.

</details>

<details><summary>Problem (video_dit) part (b): tokens and attention FLOPs at Wan 2.1 and CogVideoX shapes</summary>

(i) Wan 2.1 at 480p: $T_\ell = 1 + 80/4 = 21$, $H_\ell = 480/8 = 60$, $W_\ell = 832/8 = 104$;
patch $(1, 2, 2)$ gives $21 \times 30 \times 52 = 32{,}760$ video tokens. CogVideoX-5B:
$T_\ell = 1 + 48/4 = 13$, $60 \times 90$ latent, patch 2: $13 \times 30 \times 45 = 17{,}550$
video tokens, plus 226 text tokens in the same sequence, $17{,}776$.

(ii) Wan, $N = 32{,}760$, $d = 1536$, $d_\text{ff} = 8960$, per block:
attention matrices $2 N^2 d = 2 \cdot 32{,}760^2 \cdot 1536 = 3.3 \times 10^{12}$ MACs;
projections $4 N d^2 = 4 \cdot 32{,}760 \cdot 1536^2 = 3.1 \times 10^{11}$;
FFN $`2 N d\, d_\text{ff} = 2 \cdot 32{,}760 \cdot 1536 \cdot 8960 = 9.0 \times 10^{11}`$.
Share of the attention matrices: $`3.3 / (3.3 + 0.31 + 0.90) = 73\%`$ (about 70% once the
cross-attention's $\approx 2 \times 10^{11}$ is included). Over 30 blocks the attention matrices
alone cost $2 \times 3.3 \times 10^{12} \times 30 = 2.0 \times 10^{14}$ FLOPs per forward pass,
200 TFLOPs; the whole forward is about $2.8 \times 10^{14}$, and 50 sampler steps with CFG (100
forwards) are $2.8 \times 10^{16}$ FLOPs for one clip.

(iii) 720p: $90 \times 160$ latent, $21 \times 45 \times 80 = 75{,}600$ tokens, $2.3\times$ as
many; attention-matrix MACs grow by $(75{,}600 / 32{,}760)^2 = 5.3\times$ (to $1.8 \times
10^{13}$ per block at the same width), while the projections and FFN grow only $2.3\times$.

(iv) Ours, $N = 1048$, $d = 384$, SwiGLU $d_\text{ff} = 1024$: attention $2 N^2 d = 8.4 \times
10^{8}$, projections $4 N d^2 = 6.2 \times 10^{8}$, FFN $`3 N d\, d_\text{ff} = 1.2 \times 10^{9}`$;
share $`8.4 / (8.4 + 6.2 + 12.4) = 31\%`$.

The attention matrices are the only term quadratic in $N$, and $N$ is a product of three
axes, so doubling the resolution or the clip length multiplies that term by four while every
other term doubles; at production token counts it is already two thirds of the block and grows
fastest, which is why full 3-D attention is the cost driver and why the field works on
windowed, factorised and sparse variants.

</details>

<details><summary>Problem (flow_matching) part (b): the flow-matching target</summary>

(i) From $x_t = (1 - t) x_0 + t \varepsilon$, $dx_t / dt = \varepsilon - x_0$, which does not
depend on $t$. Solving the same equation for $\varepsilon$ gives $\varepsilon = (x_t - (1 - t)
x_0) / t$, hence $\varepsilon - x_0 = (x_t - x_0) / t$. An Euler step with the exact velocity
from $t$ to $t'$ gives $x_t - (t - t')(\varepsilon - x_0) = (1 - t') x_0 + t' \varepsilon =
x_{t'}$ exactly, so any number of exact steps lands on $x_0$ at $t' = 0$.

(ii) Eq. 10 is a mean-squared error, whose minimiser over all functions of $(x_t, t)$ is the
conditional expectation
$v^*(x_t, t) = \mathbb{E}[\varepsilon - x_0 \mid x_t] = \mathbb{E}[(x_t - x_0)/t \mid x_t] = (x_t - \mathbb{E}[x_0 \mid x_t]) / t$
(the text and clean frames ride along in the conditioning). Predicting the velocity is
predicting the posterior mean of the clean video and rescaling by $1/t$.

(iii) For $x_0 \sim \mathcal{N}(0, \sigma^2)$ and $x_t = (1 - t) x_0 + t \varepsilon$ the pair is
jointly Gaussian; the posterior variance is $\mathrm{Var}[x_0 \mid x_t] = \sigma^2 -
\frac{(1 - t)^2 \sigma^4}{(1 - t)^2 \sigma^2 + t^2} = \frac{\sigma^2 t^2}{(1 - t)^2 \sigma^2 +
t^2}$. Since $\varepsilon - x_0 = (x_t - x_0)/t$, $\mathrm{Var}[\varepsilon - x_0 \mid x_t]
= \mathrm{Var}[x_0 \mid x_t] / t^2 = \frac{\sigma^2}{(1 - t)^2 \sigma^2 + t^2}$. At $t \to
0$ this is $1$ (the noise variance per pixel: $x_t$ pins $x_0$ down but says nothing about
which $\varepsilon$ was added); at $t \to 1$ it is $\sigma^2$ (the data variance: pure noise
says nothing about $x_0$). For Gaussian data the floor never vanishes. For data on a finite
set, such as digits at integer positions, the posterior over $x_0$ collapses exponentially
fast as $t \to 0$ and the floor goes to zero, which is why the §8 loss keeps falling instead of
flattening.

</details>

<details><summary>Problem (flow_matching) part (c): the logit-normal density</summary>

$t = \sigma(z)$ is monotone with inverse $z = \mathrm{logit} t$ and $dz/dt = 1 / (t(1 -
t))$, so $p(t) = \varphi(\mathrm{logit} t) \cdot \frac{1}{t (1 - t)}$ with $\varphi$ the
standard normal density. At $t = 0.5$: $\mathrm{logit} = 0$, $\varphi(0) = 0.3989$,
$p = 0.3989 / 0.25 = 1.60$. At $t = 0.1$: $\mathrm{logit} = \ln(1/9) = -2.197$,
$`\varphi(-2.197) = 0.3989\, e^{-2.414} = 0.0357`$, $p = 0.0357 / 0.09 = 0.40$. Ratio $p(0.5) /
p(0.1) = 4.0$: the middle of the schedule is trained four times as often as $t = 0.1$ (and,
by symmetry, as $t = 0.9$). The standard deviation is 0.21 against the uniform's $1 / \sqrt{12}
= 0.29$, which is what the test pins.

</details>

<details><summary>Problem (conditioning) part (b): what guidance costs and what it is</summary>

Heun with $K = 32$ steps makes $2K - 1 = 63$ model calls (the last step is Euler). At $g = 1$,
`predict_velocity` runs one conditional pass per call: 63 forward passes per clip. At $g = 2$
it runs a conditional and an unconditional pass: 126 forward passes, which production
pipelines batch as one pass of batch $2B$ (duplicate $x_t$, mask the text in the second
half), so wall-clock roughly doubles at batch 1 and less at larger batches. In eq. 13,
$g = 1$: $\hat v_u + (\hat v_c - \hat v_u) = \hat v_c$; $g = 0$: $\hat v_u$. For $g > 1$ the
prediction is extrapolated past the conditional velocity along the direction that separates
"with caption" from "without", into a region of velocities the network never produced in
training; the extrapolated velocity has a larger norm (saturated colours in images) and its
errors are not consistent across frames (jitter in video), which is why real pipelines
schedule or cap the scale.

</details>

<details><summary>Problem (evaluation) part (b): reading decibels</summary>

$\text{MSE} = 10^{-\text{PSNR}/10}$, RMS $= \sqrt{\text{MSE}}$, grey levels $= 255 \cdot
\text{RMS}$.

| PSNR | MSE | RMS | grey levels |
|---|---|---|---|
| 35.7 dB (model, 1 frame given) | $2.7 \times 10^{-4}$ | 0.016 | 4.2 |
| 15.5 dB (repeat last frame) | $2.8 \times 10^{-2}$ | 0.17 | 43 |
| 44.4 dB (model, 4 frames given) | $3.6 \times 10^{-5}$ | 0.0060 | 1.5 |
| 19.4 dB (two-digit clip) | $1.1 \times 10^{-2}$ | 0.11 | 27 |

The 20 dB between the model and the baseline is a 100× ratio in MSE, a 10× ratio in RMS
error. Because $-10 \log_{10}$ is convex in the MSE, Jensen's inequality gives
$\mathrm{mean}_\text{clips}(\text{PSNR}) \ge \text{PSNR}(\mathrm{mean}_\text{clips}
\text{MSE})$: the table's mean of per-clip PSNRs is *above* the PSNR of the pooled error,
and a few bad clips (the two-digit ones at 19 dB) pull the pooled number down much more than
they pull the mean dB down.

</details>

## References

1. OpenAI. *Video generation models as world simulators (Sora technical report).* 2024. https://openai.com/research/video-generation-models-as-world-simulators
2. Z. Yang, J. Teng, W. Zheng, M. Ding, S. Huang, J. Xu, Y. Yang, W. Hong, X. Zhang, G. Feng, D. Yin, X. Gu, Y. Zhang, W. Wang, Y. Cheng, T. Liu, B. Xu, Y. Dong, J. Tang. *CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer.* arXiv:2408.06072, 2024. https://arxiv.org/abs/2408.06072
3. Wan Team, Alibaba. *Wan: Open and Advanced Large-Scale Video Generative Models.* arXiv:2503.20314, 2025. https://arxiv.org/abs/2503.20314
4. W. Kong et al. *HunyuanVideo: A Systematic Framework For Large Video Generative Models.* arXiv:2412.03603, 2024. https://arxiv.org/abs/2412.03603
5. A. Blattmann, T. Dockhorn, S. Kulal, D. Mendelevitch, M. Kilian, D. Lorenz, Y. Levi, Z. English, V. Voleti, A. Letts, V. Jampani, R. Rombach. *Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets.* arXiv:2311.15127, 2023. https://arxiv.org/abs/2311.15127
6. W. Peebles, S. Xie. *Scalable Diffusion Models with Transformers.* ICCV 2023. https://arxiv.org/abs/2212.09748
7. Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le. *Flow Matching for Generative Modeling.* ICLR 2023. https://arxiv.org/abs/2210.02747
8. X. Liu, C. Gong, Q. Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023. https://arxiv.org/abs/2209.03003
9. P. Esser, S. Kulal, A. Blattmann, R. Entezari, J. Müller, H. Saini, Y. Levi, D. Lorenz, A. Sauer, F. Boesel, D. Podell, T. Dockhorn, Z. English, K. Lacey, A. Goodwin, Y. Marek, R. Rombach. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis.* ICML 2024. https://arxiv.org/abs/2403.03206
10. J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop on Deep Generative Models. https://arxiv.org/abs/2207.12598
11. M. Dehghani et al. *Scaling Vision Transformers to 22 Billion Parameters.* ICML 2023. https://arxiv.org/abs/2302.05442
12. P. Wang, S. Bai, S. Tan, S. Wang, Z. Fan, J. Bai, K. Chen, X. Liu, J. Wang, W. Ge, Y. Fan, K. Dang, M. Du, X. Ren, R. Men, D. Liu, C. Zhou, J. Zhou, J. Lin. *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution.* arXiv:2409.12191, 2024. https://arxiv.org/abs/2409.12191
13. S. Bai, Y. Cai, R. Chen et al. (Qwen Team, Alibaba). *Qwen3-VL Technical Report.* arXiv:2511.21631, 2025. https://arxiv.org/abs/2511.21631 (code, Interleaved-MRoPE: https://github.com/QwenLM/Qwen3-VL)
14. X. Wei, X. Liu, Y. Zang, X. Dong, P. Zhang, Y. Cao, J. Tong, H. Duan, Q. Guo, J. Wang, X. Qiu, D. Lin, J. Wang. *VideoRoPE: What Makes for Good Video Rotary Position Embedding?* arXiv:2502.05173, 2025. https://arxiv.org/abs/2502.05173
15. B. Chen, D. Martí Monsó, Y. Du, M. Simchowitz, R. Tedrake, V. Sitzmann. *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion.* NeurIPS 2024. https://arxiv.org/abs/2407.01392
16. T. Yin, Q. Zhang, R. Zhang, W. T. Freeman, F. Durand, E. Shechtman, X. Huang. *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models (CausVid).* CVPR 2025. https://arxiv.org/abs/2412.07772
17. X. Huang, Z. Li, G. He, M. Zhou, E. Shechtman. *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion.* arXiv:2506.08009, 2025. https://arxiv.org/abs/2506.08009
18. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE Transactions on Image Processing 13(4), 2004. https://doi.org/10.1109/TIP.2003.819861
19. J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864, 2021. https://arxiv.org/abs/2104.09864
20. N. Srivastava, E. Mansimov, R. Salakhutdinov. *Unsupervised Learning of Video Representations using LSTMs.* ICML 2015. https://arxiv.org/abs/1502.04681
21. T. Karras, M. Aittala, T. Aila, S. Laine. *Elucidating the Design Space of Diffusion-Based Generative Models.* NeurIPS 2022. https://arxiv.org/abs/2206.00364
22. Black Forest Labs. *FLUX.1.* Model release and code, 2024. https://github.com/black-forest-labs/flux
23. S. Xiao, Y. Wang, J. Zhou, H. Yuan, X. Xing, R. Yan, C. Li, S. Wang, T. Huang, Z. Liu. *OmniGen: Unified Image Generation.* arXiv:2409.11340, 2024. https://arxiv.org/abs/2409.11340
