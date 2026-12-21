# Module 4: Text + Image → Image with a Flow-Matching DiT

*Part of [nano-everything](../../README.md), module 4. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You reuse the base model's blocks (`Linear`, `RMSNorm`, `SwiGLU`, RoPE, attention) to
build a diffusion transformer that takes a caption and a reference image and generates an
image: colorize a grayscale photo, fill a hole, or draw from text alone. Then you train it
on 64x64 COCO on one GPU (about 3 GPU-hours) and measure it against baselines that cost
nothing. Budget a weekend: an afternoon for §1–§4, an evening for §5–§6, one training run.

---

## 0. Why a researcher should build this

Every current image and video model (SD3, FLUX, Qwen-Image, Sora-style video, Bagel,
OmniGen) is the same five ideas: a straight-line noising path with a velocity target, a
transformer over patches with rotary positions, conditioning by putting text and images
into one attention sequence (with one weight stream shared by everything, as in OmniGen
and here, or one stream per modality joined at attention, as in SD3's MMDiT, Qwen-Image
and Bagel), classifier-free guidance, and an ODE solver at sampling time. None of them is
long. What makes the systems hard is scale and data, not the math. After this tutorial
you can read any of those papers and point at the three lines that differ.

For someone doing RL on LLM agents, the transfer is direct:

| Idea here | Where it shows up in your work |
|---|---|
| Velocity regression, loss weighting over `t` | the ELBO weighting in Module 3 (`modules/03_dlm/README.md`) is the same object |
| In-context conditioning, loss on target tokens only | prompt-masking in SFT; multimodal rollouts that mix image and text tokens |
| Classifier-free guidance | guidance-as-reweighting is the same trick as a KL-regularized policy improvement step |
| Copy-the-reference baselines, pixel FD | if your metric cannot tell the trivial baseline from the model, it cannot tell two models apart either |
| 2D / multi-axis RoPE | the position-id design in Qwen-VL and in Module 2 (`modules/02_vlm/README.md`) |

**What you will not build.** A VAE latent space, text encoders beyond a learned embedding
table, high resolution, video, or distillation. All are engineering layers over the same
core; Appendix A says what the real system does at each point and Appendix B lists
where to read about each.

---

## 1. Files and how to work

```
nano_everything/imggen/skeleton.py    ← you implement this (docstrings are the spec)
nano_everything/imggen/reference.py   ← full solution; peek only after a section passes
modules/04_imggen/test_imggen.py               ← the grader, one test group per section
nano_everything/imggen/prepare.py     ← builds the 64x64 COCO dataset (provided)
nano_everything/imggen/train.py       ← train / eval / play CLI (provided; imports the reference)
modules/04_imggen/make_skeleton.py    ← regenerates the skeleton from the reference
modules/04_imggen/samples.md             ← results of the reference run, with sample sheets
modules/04_imggen/samples/               ← the PNGs (eval sheets, training progression, Try-it outputs)
```

All data, runs, and checkpoints live under `$NANO_DATA` (default `./data`; see the
README). Commands below write them as `$NANO_DATA/imggen/...`; with `NANO_DATA` unset that
is `./data/imggen/...`.

Run the grader one section at a time against your skeleton:

```bash
IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py -k "path_and_velocity"
IMGGEN_IMPL=reference python -m pytest modules/04_imggen/test_imggen.py          # sanity: all green
```

CPU tests use a 16x16 image, patch 4, d_model 32 model and finish in seconds. One test is
GPU-marked (a 250-step toy training run) and is skipped without CUDA.

**Conventions.** Images are float tensors in `[-1, 1]` with shape `(B, C, H, W)`.
`t = 0` is clean data and `t = 1` is pure Gaussian noise. The network predicts the
velocity `v = ε − x_0`. Captions are TinyStories-BPE token ids (the base model's 10k
vocabulary, shipped in `results/`), padded to 32 with a key mask.

**Workflow.** Read the section, read the docstrings of the named functions in
`imggen/skeleton.py`, implement, run the `-k` filter, repeat. Each section ends with a
*Notice*, the part a researcher should keep.

---

## §1 Flow matching, in six functions

**Background.** Rectified flow (Liu et al. 2022; Lipman et al. 2022) replaces the DDPM
variance schedule with a straight line: `x_t = (1 − t) x_0 + t ε`. Its time derivative,
`v = ε − x_0`, is constant along the path, so a network trained to regress `v` from
`(x_t, t)` learns a vector field whose ODE, integrated from noise at `t = 1` to `t = 0`,
produces data. Predicting `v`, `ε`, `x_0`, or the score are reparameterizations of each
other; SD3 and FLUX use `v` because it is well-conditioned at both ends of the path.

**Spec.** `sample_timesteps(n, method)` with `"uniform"` and `"logit_normal"` (SD3's
`sigmoid(N(0,1))`, which concentrates training on intermediate noise levels).
`interpolate`, `velocity_target`, `x0_from_velocity`, `eps_from_velocity`,
`score_from_velocity` (`−ε/t`, the bridge to score matching). `flow_matching_loss` is MSE
with an optional mask. `optimal_gaussian_velocity` is the closed-form `E[v | x_t]` when
`x_0 ~ N(0, I)`, the oracle the tests use. `euler_sample` and `heun_sample` integrate from
`x_1` to `x_0` in a fixed number of steps.

> **Problem (flow_matching): 3 points**
>
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py \
>     -k "path_and_velocity or loss_and_mask or timestep_samplers or gaussian_oracle or linear_velocity"
> ```
> `test_gaussian_oracle_and_samplers` is the one to think about: for Gaussian data the
> optimal velocity is `(2t − 1)/((1−t)² + t²) · x_t`, least squares on 200k samples must
> recover it, and integrating it from noise must give unit-variance samples with both
> solvers. Heun with 10 steps must beat Euler with 20 against a 2000-step reference.

**Notice.** Derive `optimal_gaussian_velocity` by hand before implementing it. The
exercise shows what the network is actually asked to do: estimate `E[x_0 | x_t]` and
`E[ε | x_t]`, which are the same posterior mean read two ways. Also notice why
logit-normal sampling helps, and get the direction right: at `t ≈ 0` the network sees
`x_0` and must predict `ε`, at `t ≈ 1` it sees `ε` and must predict `x_0`. In both cases
the target is independent of the input, so the irreducible MSE is *maximal* at the ends,
not minimal, and the gradient there carries no information about the data. The useful
signal lives at intermediate `t`, where `x_t` still shows the data and the noise is large
enough that the posterior mean is nontrivial. Uniform `t` spends a large share of every
batch at the uninformative ends; logit-normal moves it to the middle. OMITTED here: SD3
and FLUX additionally *shift* the schedule toward noise at high resolution
(`t' = s·t / (1 + (s−1)·t)`, `s ≈ 3` at 1024²), because with more pixels the same `t`
destroys less information; at 64x64 the unshifted schedule is fine.

---

## §2 The DiT: patches, multi-axis RoPE, adaLN-Zero

**Background.** A diffusion transformer (Peebles & Xie 2023) treats an image as a
sequence of patch tokens. Two things distinguish it from the LM blocks you already have.
Positions are two-dimensional, which modern models handle by giving different rotary
pairs different position axes. There are two families: Qwen2-VL's M-RoPE splits *one*
shared frequency ladder into per-axis sections, while FLUX (`EmbedND`, `axes_dim =
[16, 56, 56]`), CogVideoX, Wan and HunyuanVideo give each axis its *own* complete ladder
over a disjoint slice of the head dimension. This module follows Qwen2-VL's shared-ladder
sections (with Qwen3-VL's interleaving, see the second Notice) and ships the FLUX layout
as a `per_axis=True` switch so you can compare the frequency allocations. And the
timestep enters through **adaLN-Zero**: a linear map from the time embedding produces
per-block shift, scale, and gate, with the gate zero-initialized so every block starts as
the identity.

SIMPLIFIED at this point: we patchify *pixels* of a 64x64 image (256 tokens of 4x4x3).
SD3 and FLUX patchify 16-channel VAE latents at 8x spatial compression, so a 1024x1024
image becomes 128x128x16 latents and 4096 tokens of 2x2 patches; in pixels it would be
65 536 tokens of 4x4 and attention would cost 256x more. Nothing else in the block
changes between the two; the VAE is a separate model (Appendix A).

**Spec.** `patchify` / `unpatchify` (row-major patches, channel fastest inside a patch),
`grid_positions`. `TimestepEmbedder.features(t)`: with `half = freq_dim/2` frequencies
`10000^(−i/half)`, the features of `1000·t` are `[cos | sin]` (cos block first);
`forward` is `Linear → SiLU → Linear` on top. The 1000 is DiT's convention so that
`t ∈ [0, 1]` spans the same range as DDPM's integer timesteps. `MultiAxisRoPE(theta, d_head, sections=(n_t, n_h, n_w))`: pair `k` rotates by
`pos[axis(k)] · theta^(−2k/d_head)`, same frequencies and interleaved-pair convention as
`modules.RotaryPositionalEmbedding`; a token whose three position ids are equal gets
exactly 1-D RoPE. `axis(k)` has two layouts: `interleaved=False` hands each axis a
contiguous block of pairs (Qwen2-VL: `[t,t,h,h,h,w,w,w]`), `interleaved=True` cycles
through the axes so every axis gets fast and slow frequencies (Qwen3-VL:
`[t,h,w,t,h,w,h,w]`). The default is interleaved; see the second Notice for why. `Attention`: bidirectional, key-padding mask, with a `fused` flag that
routes through `F.scaled_dot_product_attention` (identical math, fused kernel) or
`modules.scaled_dot_product_attention` from the base model. `modulate(x, shift, scale) = x(1 + scale) + shift`.
`DiTBlock` and `FinalLayer` with zero-initialized adaLN (and output) weights. SIMPLIFIED:
the original DiT normalises with LayerNorm without affine parameters; we use the base
model's `RMSNorm`, as FLUX's blocks do. Optional, §3b below: `MMDiTBlock`, the SD3/FLUX
dual-stream variant with separate text and image weights.

> **Problem (dit_blocks): 4 points**
>
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py \
>     -k "patchify or multi_axis_rope or adaln or key_mask or fused_attention or timestep_embedder"
> ```
> `test_multi_axis_rope_per_axis_ladders` covers the FLUX-style `per_axis=True` branch
> (provided in `__init__`; read it against the shared-ladder code above it).
> `test_multi_axis_rope_reduces_to_1d_for_text` compares against `modules.RotaryPositionalEmbedding`
> bit for bit on text positions, then checks the relative-position property on 2-D ids.
> `test_adaln_zero_blocks_are_identity_at_init` checks the block is the identity and the
> final layer outputs zeros at initialization.

**Notice.** Zero-init is not a detail. With gates at zero, a 30-layer DiT at step 0 is a
stack of identities and the residual stream carries the input patches straight to a
zero output head; the network predicts `v = 0`, which is the safest possible guess
(sampling leaves `x_1` alone). Each block then switches on gradually. Compare with the
LM, where you rely on small-variance initialization to achieve the same effect
approximately. When you see a diffusion training run diverge in the first thousand steps,
check whether someone removed the zero-init.

**Notice (we hit this).** The frequency layout of multi-axis RoPE matters more than it
looks. With contiguous sections and `d_head = 64`, the `w` axis owns pairs 20–31, whose
inverse frequencies are at most `10000^(−40/64) ≈ 0.0032`: adjacent columns of a 16-wide
patch grid differ by 0.003 radians and the two outermost columns by 0.048, so the model
effectively cannot tell columns apart. The first reference run used that layout. Its loss at step 500 was 0.267, its
colorizations at step 5000 scored 12.4 dB PSNR against a 24.9 dB copy baseline, and the
samples had a strong 4-pixel grid texture because the network could only localize
patches by row. Interleaving the axes across the frequency spectrum (every third pair,
so each axis gets some of the fastest frequencies) fixed it: loss 0.177 at step 500,
coherent reference-following samples by step 2500. Qwen3-VL made the same change over
Qwen2-VL for the same reason. `test_multi_axis_rope_reduces_to_1d_for_text` now asserts
that the three fastest pairs cover all three axes.

---

## §3 In-context conditioning: one sequence for text, reference, and target

**Background.** The older way to condition a diffusion model is cross-attention to a
frozen text encoder. The current way, from MMDiT (SD3) through Qwen-Image, Bagel and
OmniGen, is to put the conditions into the same attention sequence as the noisy image and
let self-attention do the work. The models differ in how much they share: SD3's MMDiT and
Qwen-Image keep two weight streams (text, image) that meet only in joint attention, Bagel
routes modalities to separate expert blocks, and OmniGen runs one set of weights over
everything. This module does the OmniGen thing because it is the smallest: text tokens,
clean reference-image patches and noisy target patches all go through the same blocks;
only the target positions get a loss. The model tells modalities apart by a type
embedding and by their position ids.

SIMPLIFIED at this point: the text enters through `text_embed`, a learned embedding table
over the 10k TinyStories BPE, trained from scratch with the rest of the model. SD3 and
FLUX feed frozen T5-XXL token states (plus pooled CLIP) into the sequence, OmniGen starts
from Phi-3's embeddings and weights, and Qwen-Image uses Qwen2.5-VL hidden states. That is
where most caption understanding comes from in the real systems; here it is learned from
600k captions.

**Spec.** `build_position_ids(text_len, grid, batch)`: text token `i → (i, i, i)`;
reference patch `(r, c) → (L, L + r, L + c)`; target patch `→ (L + G, L + G + r, L + G + c)`.
The reference and target share spatial coordinates up to the offset, which is what lets
attention line up pixel `(r, c)` of the reference with pixel `(r, c)` of the target.
`InContextDiT.build_sequence(x_t, text_ids, text_mask, ref, drop_text, drop_ref)` →
`(h, key_mask, pos)`: embed the three segments in the order `[text | reference | target]`,
replace dropped text by `null_text` (key mask keeps only slot 0) and dropped references by
`null_ref` at every position, add the type embedding (0, 1, 2), build the position ids.
`InContextDiT.forward(x_t, t, text_ids, text_mask, ref, drop_text, drop_ref)`: call
`build_sequence`, run the blocks under the time embedding with the key mask, apply the
final layer to the last `G²` tokens only, `unpatchify`. Implement and pass
`build_sequence` first; it is the half of the method that the other tests cannot localise
for you.

> **Problem (in_context): 4 points**
>
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py \
>     -k "position_ids or build_sequence or model_shapes or loss_only_depends or training_step"
> ```
> `test_build_sequence_layout_and_key_mask` pins the assembled sequence segment by segment
> (content, key mask, position ids) before any block runs.
> `test_loss_only_depends_on_target_and_conditioning_flows` checks each wire: changing
> the caption changes the output, changing padded caption slots does not, changing the
> reference does, dropping text or reference makes the corresponding input irrelevant,
> and batch rows are independent.

### §3b (optional) The dual-stream MMDiT block

**Spec.** `MMDiTBlock(d_model, n_heads, d_ff, d_cond, rope)`: two `DiTBlock`-sized weight
sets, `txt` for the first `n_text` tokens and `img` for the rest. Each stream applies its
own adaLN, norms, `q/k/v` projections and FFN; the one shared operation is attention,
computed jointly over the concatenated `q, k, v` of both streams (RoPE and key mask as in
`Attention`), then split back and projected by each stream's own `o_proj`. With both
streams tied to one `DiTBlock`'s weights it must equal that block exactly, and it must be
the identity at init. `ImgGenConfig(dual_stream=True)` swaps it into `InContextDiT`;
`imggen/train.py train --dual-stream` trains it.

> **Problem (mmdit, optional): 2 points**
>
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py -k "mmdit"
> ```
> The test ties the streams to a `DiTBlock` and demands bit-level agreement, then
> perturbs only the text stream's FFN (image tokens must not change within the block)
> and only its value projection (image tokens must change: joint attention is the only
> bridge).

**What it buys, measured.** Same recipe as §7 for 10k steps from scratch on one GPU, seed
0, evaluated on the same 1000 val images (cfg 2.0, 50 steps):

| 10k steps | params | min/run | Colorize PSNR / SSIM | Inpaint PSNR / hole PSNR | T2I pixel-FD | Same noise, two captions |
|---|---|---|---|---|---|---|
| single stream (`DiTBlock`) | 25.7M | 19.5 | 20.02 / 0.862 | 21.31 / 14.09 | 1.95 | 0.080 |
| dual stream (`MMDiTBlock`) | 46.9M | 22.2 | 20.81 / 0.869 | 21.48 / 14.25 | 1.77 | 0.236 |

The dual-stream model is ahead on every number at 10k steps, and the caption's effect on a
fixed noise is three times larger (0.236 vs 0.080): giving the 32 text tokens their own
weights lets the text path specialise instead of competing with 512 image tokens for the
same projections. It costs 1.8x the parameters (the text stream is a full copy of the
block) for 14% more wall-clock, because the text stream only ever processes 32 tokens.
This is the trade SD3 made and FLUX kept for its 19 double blocks before switching to 38
cheaper single-stream blocks; Qwen-Image keeps it throughout. Whether the gap survives
longer training is the obvious follow-up; the released checkpoint is single-stream.

**Notice.** Nothing in the architecture says "colorize" or "inpaint". The task is implied
by the reference's content: a gray image, an image with a hole and a mask channel, or no
image at all. This is how one model does editing, inpainting, and text-to-image in
OmniGen and Bagel, and it is the same move as instruction tuning: the conditioning
sequence is the instruction. The design question that remains is position ids. Try
giving the reference and target the *same* positions (no `G` offset) and see what the
test says about uniqueness, then think about what attention would have to learn to tell
them apart.

---

## §4 Classifier-free guidance

**Background.** Ho & Salimans (2021): train one network on both conditional and
unconditional inputs by randomly dropping the condition, then at sampling time
extrapolate, `v = v_u + s (v_c − v_u)`. With `s > 1` the sample moves toward regions
where the condition is more predictive. It is the single largest quality lever in every
deployed diffusion model and it comes for free from a 10% dropout during training.

**Spec.** `drop_conditions(batch, p_text, p_ref)` returns independent Bernoulli masks.
`cfg_velocity(model, ..., scale, drop_ref_uncond=True, drop_ref_cond=None)` returns
`v_cond` exactly when `scale == 1` (no second forward pass), otherwise the extrapolation.
The unconditional branch always drops the text and, when `drop_ref_uncond`, the reference
too; `drop_ref_cond` is the per-row flag that keeps the reference dropped in the
*conditional* branch as well, which is how a T2I row (no reference exists) is sampled.
`sample(model, text_ids, text_mask, ref, steps, scale, method, drop_ref)` wraps the
integrators, passes `drop_ref` through as `drop_ref_cond`, and clamps to `[-1, 1]`.

> **Problem (cfg): 2 points**
>
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py -k "cfg_scale"
> ```

**Notice.** Dropping text and reference *independently* during training is what makes
three conditionals available later from one network: text-only (T2I), reference-only,
and both. Which branch you call "unconditional" in `cfg_velocity` is a choice. Guiding
against "no text, keep reference" sharpens caption adherence while leaving the image
structure alone; guiding against "nothing" also sharpens the structural prior. Real
systems expose both as separate scales. Run the trained model with `--cfg 1.0`, `2.0`,
and `4.0` and look at what saturates first.

---

## §5 Tasks: colorization, inpainting, text-to-image

**Spec.** `make_reference(images, task)` builds the 4-channel reference (RGB + mask).
Colorization: RGB = luma replicated, mask 0. Inpainting: RGB with a random rectangle
(30% to 60% of each side) zeroed, mask 1 inside. T2I: zeros with `drop_ref = True`.
`copy_baseline(ref, task)` is the free prediction: the gray image itself, or the
reference with the hole filled by the mean visible color. `random_hole_mask`, `to_gray`.

> **Problem (tasks): 1 point**
>
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py -k "make_reference"
> ```

**Notice.** Always build the copy baseline before training anything. Grayscale-as-RGB
already scores 25 dB PSNR on COCO because most pixels are not very saturated: the mean
absolute chroma of a real 64x64 COCO image is 0.105 (in [-1, 1] units), so predicting
zero chroma is a strong regression-to-the-mean answer. A *sampled* colorization commits
to one plausible palette, and every time it picks green grass where the photo had
brown, PSNR punishes it harder than it rewards the correct guesses. The reference run
loses to this baseline on PSNR (§8) while producing pictures that look obviously better
than gray. Hold both facts: the baseline keeps you honest, and a metric that prefers
the gray image over the colorized one is measuring the wrong thing for a multimodal
task. Inpainting has no such ambiguity (fill the hole with the mean colour is a weak
baseline), and there the model wins on every metric.

---

## §6 Evaluation

**Spec.** You implement three functions. `psnr(a, b)`: per image, on the `[0, 1]` scale, so
`psnr(a, a + 0.2) == 20`. `ssim(a, b)`: 7x7 Gaussian window with `sigma = 1.5`, valid
convolution per channel, `c1 = 0.01²`, `c2 = 0.03²`, mean over channels and positions.
`frechet_distance(feats_a, feats_b)`: `|μ_a − μ_b|² + Tr(Σ_a + Σ_b − 2(Σ_a Σ_b)^{1/2})` with
the matrix square root through the eigendecomposition of `Σ_a^{1/2} Σ_b Σ_a^{1/2}`; the
test checks the covariance term with two zero-mean sets of different scale, where the
answer is `Σ_i (σ_a,i − σ_b,i)²`. Provided, not to implement: `pixel_features` (area-pool to
8x8, deliberately crude), `save_sample_sheet` (reference | generated | ground truth with
the caption), and `EMA` (warm-up decay; §7 says why).

> **Problem (evaluation): 2 points**
>
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py \
>     -k "metrics or psnr_exact or frechet or sample_sheet or ema_warmup"
> ```

**Notice.** The pixel-statistics Fréchet distance here measures color and layout
statistics in 192 dimensions, nothing semantic. It is reported with three anchors:
real-vs-real (the noise floor), uniform-noise-vs-real, and flat-gray-vs-real. A model
number is only meaningful relative to those. Real FID uses Inception features and has
its own well-documented failure modes; the habit to take away is to always report the
floor and a trivial baseline next to any distribution metric.

---

## §7 Training on COCO (provided script, your judgment)

Prepare the data once. It reads the COCO 2017 download that Module 2 made under
`$NANO_DATA/vlm/raw` (`train2017/`, `val2017/`, `annotations/captions_*.json`), and writes
64x64 arrays plus tokenized captions to `$NANO_DATA/imggen/coco64` in about a minute on 48
cores:

```bash
python -m nano_everything.imggen.prepare
```

Smoke test the pipeline, then run for real on one GPU (pick it with `CUDA_VISIBLE_DEVICES`):

```bash
python -m nano_everything.imggen.train train --run smoke --steps 300 --sample-every 300
# ~3 GPU-hours on one H200 (0.35 s/step at batch 128 while sharing the GPU; ~0.2 s/step alone)
nohup python -m nano_everything.imggen.train train --run full --steps 30000 \
    --batch 128 --n-layers 8 --d-model 384 --n-heads 6 --d-ff 1024 --lr 3e-4 --cfg 2.0 \
    > $NANO_DATA/imggen/runs/full/train.log &
python -m nano_everything.imggen.train eval --run full --steps 50 --cfg 2.0
mkdir -p $NANO_DATA/imggen/ckpt && cp $NANO_DATA/imggen/runs/full/ckpt.pt $NANO_DATA/imggen/ckpt/final.pt
```

The loss was still falling at 30k steps, so the released checkpoint is a continuation:
`--resume` loads model and EMA weights (and the optimizer state when the checkpoint has
one; the 30k checkpoint predates that, so AdamW restarted with a 500-step warm-up) and
trains another 60k steps with its own cosine schedule to the same floor. One data-side
change rides along: the task mix is shifted from 40/40/20 to 50/30/20 colorize/inpaint/T2I
(`--task-mix`), because colorization was the weak task and inpainting already beat its
baseline comfortably. §8 reports both checkpoints so you can see what the extra steps
and the re-weighting bought.

```bash
# ~2 GPU-hours alone on an H200 (0.11 s/step)
nohup python -m nano_everything.imggen.train train --run full_90k --resume $NANO_DATA/imggen/runs/full/ckpt.pt \
    --steps 60000 --warmup 500 --task-mix 0.5,0.3,0.2 --sample-every 5000 --seed 1 \
    --batch 128 --n-layers 8 --d-model 384 --n-heads 6 --d-ff 1024 --lr 3e-4 --cfg 2.0 \
    > $NANO_DATA/imggen/runs/full_90k/train.log &
```

The script mixes tasks per batch (40% colorize, 40% inpaint, 20% T2I), drops text and
reference independently with probability 0.1, samples `t` logit-normally, trains in
bf16 with an EMA of the weights, and writes a sample sheet every 2500 steps. The EMA
uses a warm-up decay `min(decay, (1 + step)/(10 + step))`: with a fixed 0.9995 decay the
EMA at step 2500 still holds 29% of the zero-initialized head (which predicts `v = 0`), and
the step-2500 sheet of the first reference run was pure noise for exactly that reason.
Sample sheets and eval use the EMA weights.

> **Problem (training): 3 points**
>
> First make the GPU smoke test pass with your skeleton (a 250-step toy colorization run
> that must beat the copy baseline by more than 1 dB):
> ```bash
> IMGGEN_IMPL=skeleton python -m pytest modules/04_imggen/test_imggen.py -k gpu_training
> ```
> Then train the reference configuration (or your own skeleton once it passes everything),
> run `eval`, and write a paragraph on each of: the PSNR of the model against the copy
> baseline for colorization (it loses; explain why, and propose a metric that would not)
> and for the inpainting hole (it wins), the pixel-FD of T2I samples relative to the three
> anchors, and what changes when you vary `--cfg` and `--steps` at eval time.

Results of the reference run are in `modules/04_imggen/samples.md`; §8 below summarizes them.

## Try it: run the trained model on your own image

The trained checkpoint lives at `$NANO_DATA/imggen/ckpt/final.pt` (model config, raw and
EMA weights, step; `bash scripts/download_checkpoints.sh imggen` fetches it, or copy your
own run's `ckpt.pt` there). `play` loads it by default, center-crops the input to a square
(a panorama loses its sides; the script says so) and resizes it to 64x64, tokenizes your
caption with the TinyStories BPE (first 32 tokens; it warns if it truncates), samples
`--n` images from different noise, and writes a labelled grid `<out>.png`
(input | what the model sees | samples) plus each sample as `<out>_sampleK.png`. Without
`--out` it writes to `$NANO_DATA/imggen/play/<task>.png`. It prints every path. With no GPU
visible it runs on CPU: 57 s for the colorize command below with 8 threads on a busy
96-core host. `--help` on the `play` subcommand lists every knob.

```bash
V=${NANO_DATA:-data}/vlm/raw/val2017      # any JPEG/PNG works; these are COCO val images

# colorize: the model sees the grayscale of your image plus the caption
python -m nano_everything.imggen.train play --task colorize \
    --image $V/000000002473.jpg --caption "A skier jumping high in the air against a blue sky over snow." \
    --out modules/04_imggen/samples/play_skier_colorize.png

# inpaint: --mask is 'center', a rectangle in image fractions x0,y0,x1,y1, or a mask image (white = hole);
# --keep-visible pastes the generated pixels only inside the hole
python -m nano_everything.imggen.train play --task inpaint --mask 0.5,0.0,1.0,0.5 --keep-visible \
    --image $V/000000000285.jpg --caption "A big brown bear sitting in the grass." \
    --out modules/04_imggen/samples/play_bear_inpaint.png

# text-to-image: no image needed (the model sees null_ref)
python -m nano_everything.imggen.train play --task t2i --n 6 \
    --caption "A red double decker bus on a city street." \
    --out modules/04_imggen/samples/play_bus_t2i.png
```

Other knobs: `--cfg` (guidance scale: 1.0 = unguided, 2–3 follows the caption harder,
above about 3 oversaturates), `--steps` and `--method heun` (sampler), `--seed` (same seed
and inputs give the same PNG), `--upscale` (nearest-neighbour factor for the saved PNGs,
default 4), `--ckpt PATH` or `--run NAME` (a run under `$NANO_DATA/imggen/runs`) to point at
another checkpoint. Captions use the same tokenizer as training, so COCO-style phrasing
works best.

**What the three commands above produced** (released checkpoint, step 90000, cfg 2.0, 50
Euler steps, seed 0; the inputs are 640x480-class COCO val photos, center-cropped to
64x64). Each grid is `input | what the model sees | samples`, upscaled 4x with nearest
neighbour.

Colorize:

![colorize](samples/play_skier_colorize.png)

All four samples give a blue sky, white snow and dark green conifers, which is the
typical outcome when the caption names the colours; the skier's suit is the free variable
(yellow, white, orange, white across the samples) and sample 3 paints the small figure at
the right orange. The bear photo used for inpainting below is a harder colorize case: with
the caption "a big brown bear sitting in the grass" the 30k checkpoint got the fur brown
in two of four samples and let grass green bleed into the others; the 90k checkpoint gets
it brown in all four with a greenish cast remaining on the fur in one.

Inpaint (hole = top-right quarter, `--keep-visible`):

![inpaint](samples/play_bear_inpaint.png)

The same inpainting as a trajectory: `x_t` from pure noise to the finished image over
50 Euler steps (built from the sampler by `scripts/make_gifs.py imggen`; the last frame is
bit-identical to what `sample` returns).

![x_t from noise to the inpainted bear](samples/bear_denoise.gif)

The hole is filled with fur texture and a green background that continue the head's
outline and the grass boundary, and `--keep-visible` hides the seam on three sides, but
the missing right ear is only hinted at (samples 2 and 4) and the fill is blurrier and
flatter than the photographed fur.

Text-to-image (no input image):

![t2i](samples/play_bus_t2i.png)

Every sample is a red, boxy vehicle on a gray street with sky or buildings above, and
samples 3 and 6 have rows of windows and a wheel line, so at a glance they read as "red
bus"; none is photographic, edges melt and there is no double deck. At 64x64 pixels with
a 26M-parameter model and 90k steps, text-to-image gets colour, layout and the rough
object class right and nothing finer, which is why the handout leads with colorization
and inpainting.

Lead with colorize and inpaint when you show this to someone; they work. Text-to-image
is included because it is the same network with the reference dropped, and the pixel-FD
and same-noise/different-caption numbers in §8 show how much it learned from text.

Eight more verified examples on held-out val images, selected by score rather than by
eye: `modules/04_imggen/make_showcase.py` inpaints and colorizes 64 held-out photos with two
noise seeds each, scores every sample against the true pixels and the copy baseline, and
keeps the top six inpaintings (hole PSNR at least 3 dB over the mean fill) and the two
best colorizations among the minority that beat the gray copy. Each tile shows what the model sees, `x_t` over the
50 Euler steps, and the held-out photo; `samples/showcase.md` lists the pass rate
over all 256 samples and the worst cases.

![eight verified inpaint and colorize examples](samples/showcase_gallery.gif)

---

## §8 What the reference runs produced

Two checkpoints are reported: `full` (30k steps from scratch) and `full_90k` (the same
weights trained 60k steps further, §7). The released `final.pt` is the 90k checkpoint.

**Run `full`.** 8 layers, d_model 384, 6 heads, d_ff 1024, patch 4 (26M parameters; 32 text +
256 reference + 256 target tokens), batch 128, AdamW (0.9, 0.95), lr 3e-4 with 1000
warm-up steps and cosine decay to 3e-5, weight decay 0.01, grad clip 1.0, bf16 autocast,
EMA 0.9995 with warm-up, logit-normal `t`, text and reference each dropped with p = 0.1,
task mix 40/40/20. 30 000 steps = 3.84M image presentations (32 epochs of COCO train) in
78 minutes on one H200 (the first half shared with another job). Loss (velocity MSE on
target tokens) went 0.18 at step 500, 0.067 at 2500, 0.046–0.065 from 7500 on, 0.055 at
the end; it is noisy because `t` is resampled every batch.

**One loss spike.** Between steps 4000 and 4700 the gradient norm rose from 0.15 to 18.9
and the loss from 0.065 to 0.17; the step-5000 EMA sheet is speckled with noise. The run
recovered on its own by step 5200 (clipping at 1.0 kept the update bounded) and the
step-7500 sheet is clean. This is the standard DiT instability at peak learning rate;
the standard fixes, which you can add as an exercise, are QK-RMSNorm in attention (SD3,
Qwen-Image) or a lower peak LR. `modules/04_imggen/samples/progress_*.png` shows the sheets at
steps 2500, 5000 (the spike), 10 000, 15 000, 20 000 and 30 000.

**Run `full_90k`.** Resumed from the 30k checkpoint (model and EMA; AdamW restarted with
a 500-step warm-up because that checkpoint had no optimizer state), 60 000 more steps with
its own cosine schedule from 3e-4 to 3e-5, task mix 50/30/20, otherwise identical. 119
minutes alone on the H200 (0.11 s/step). No loss spike this time. The training loss ends
at 0.055, the same as the 30k run: with logit-normal `t` the loss is dominated by the
irreducible part and barely moves while the samples keep improving, so judge diffusion
runs by held-out metrics and sheets, not by the loss.

**Metrics** on the same 1000 held-out COCO val images, EMA weights, Euler sampler. Copy
baselines: colorize = the gray image as RGB; inpaint = the hole filled with the mean
visible colour. Bold = best model number in the column.

| Checkpoint, setting | Colorize PSNR / SSIM | Inpaint PSNR / SSIM (full) | Inpaint hole PSNR | T2I pixel-FD | Same noise, two captions |
|---|---|---|---|---|---|
| copy baseline | 25.18 / 0.919 | 20.61 / 0.793 | 13.36 | — | — |
| 30k, cfg 2.0, 50 steps | 20.31 / 0.852 | 22.33 / 0.834 | 15.10 | 1.72 | 0.237 |
| 30k, cfg 1.0, 50 steps | 21.23 / 0.882 | 21.54 / 0.823 | 14.30 | 1.51 | 0.121 |
| 30k, cfg 2.0, 20 steps | 20.39 / 0.855 | 22.38 / 0.832 | 15.19 | 2.32 | 0.203 |
| 90k, cfg 2.0, 50 steps | 20.54 / 0.849 | 22.85 / **0.846** | 15.62 | 1.11 | **0.283** |
| 90k, cfg 1.0, 50 steps | **21.98** / **0.891** | 22.06 / 0.833 | 14.82 | **0.93** | 0.157 |
| 90k, cfg 2.0, 20 steps | 20.75 / 0.854 | **22.95** / 0.845 | **15.78** | 1.51 | 0.257 |

Pixel-FD anchors (same 1000 images): real-vs-real 0.58, uniform noise 36.1, flat gray 41.3.

**What the extra 60k steps bought.** Inpainting gained 0.5 dB on the full image and
0.5 dB inside the hole; text-to-image moved from 1.72 to 1.11 pixel-FD (the floor is 0.58)
and the caption's effect on a fixed noise rose from 0.24 to 0.28; colorization gained
0.2–0.8 dB PSNR and 0.01 SSIM at cfg 1.0 while SSIM at cfg 2.0 is a wash (0.849 vs
0.852). The 90k checkpoint was promoted on that balance. The T2I sheet is where the
difference is visible: the 90k samples of "a red double decker bus" have windows and
wheels where the 30k ones had a red mass.

**Reading the settings.** Inpainting beats the copy baseline on every metric at every
setting, by 1.5–2.3 dB on the full image and 1.5–2.4 dB inside the hole; guidance helps
it, and 20 steps are as good as 50. Text-to-image lands at 0.9–1.5 pixel-FD against a 0.58
floor and 36–41 for the trivial anchors, so colour and layout statistics are close to
real; guidance pushes samples away from the data statistics (0.93 → 1.11) while nearly
doubling how much the caption changes the picture (0.16 → 0.28), the usual
fidelity-diversity trade. Fewer steps cost T2I but not the conditioned tasks.

**Colorization loses on PSNR, and this is the lesson.** 20.5–22.0 dB against 25.2 dB for
the gray image, for both checkpoints. We checked where the error is (90k checkpoint, 250
of the images): luminance is reproduced almost exactly (mean abs error 0.002, so the
model is not drifting from the reference), and the chroma error is 0.118 at cfg 1 against
0.105 for predicting zero chroma. Averaging four samples per image (an estimate of the
MSE-optimal prediction) brings PSNR to 24.2 at cfg 1, still below gray, and 46% of images
beat gray individually (30% at cfg 2). The samples look right (see
`modules/04_imggen/samples/colorize.png`: green broccoli, blue sky, skin tones) because the
model picks *a* plausible palette, but PSNR wants *the* palette. Perceptual or
distribution metrics (LPIPS, FID on colorized vs real) are how the colorization
literature handles this; `pixel_features` is a start if you want to try.

The full eval output is `modules/04_imggen/samples/metrics.json`; `modules/04_imggen/samples.md` embeds
the sheets.

---

## Appendix A: how this maps to the real system

One row per component. SAME = the mechanism is the production one, only size shrinks.
SIMPLIFIED = a stand-in; the real one is named. OMITTED = not built; why.

| Component | This module | Real systems (where it lives) | Verdict |
|---|---|---|---|
| Data / space | 64x64 RGB pixels, COCO captions | SD3, FLUX, Qwen-Image, OmniGen: 16-channel VAE latents at 8x compression (SD3 paper, improved-autoencoder section; `flux/modules/autoencoder.py`); Bagel: VAE latents for generation plus a ViT for understanding | SIMPLIFIED: pixel space; at 1024² the sequence would be 256x longer without the VAE |
| Text encoder | learned embedding table over TinyStories BPE | SD3/FLUX: frozen T5-XXL + CLIP (`flux/modules/conditioner.py`); OmniGen: Phi-3 init; Qwen-Image: Qwen2.5-VL hidden states | SIMPLIFIED: trained from scratch on 600k captions |
| Noising path / objective | `x_t = (1−t)x_0 + tε`, velocity `v = ε − x_0`, MSE (§1) | SD3 §3 rectified flow, FLUX, Qwen-Image, OmniGen, Bagel all the same | SAME |
| `t` sampling | logit-normal (0, 1) (§1) | SD3 §3.1 logit-normal, used by FLUX and Qwen-Image | SAME |
| Timestep shift | none | SD3 paper and FLUX: resolution-dependent shift of `t` | OMITTED: no effect at 64x64; one formula in §1 |
| Backbone block | adaLN-Zero with RMSNorm, SwiGLU (§2) | DiT `models.py` `DiTBlock` (LayerNorm without affine, GELU MLP); FLUX single blocks use RMSNorm and QK-norm | SIMPLIFIED: norm and MLP taken from the base model; no QK-norm (§8 loss spike) |
| Position encoding | shared ladder split into interleaved sections (§2) | Qwen2-VL `apply_multimodal_rotary_pos_emb` with `mrope_section`; Qwen3-VL interleaved; FLUX `EmbedND` per-axis ladders `axes_dim=[16,56,56]` (`flux/modules/layers.py`); CogVideoX/Wan/HunyuanVideo per-axis | SAME as Qwen3-VL; FLUX layout available as `per_axis=True` |
| Text path | in-context tokens, one weight stream, type embedding (§3) | OmniGen single transformer; FLUX single-stream blocks; SD3/FLUX MMDiT dual-stream double blocks (`DoubleStreamBlock`), Qwen-Image MMDiT; Bagel Mixture-of-Transformers experts | SAME as OmniGen; dual-stream is the optional §3b |
| Reference-image conditioning | reference patches in the sequence, position ids offset by `G` (§3) | FLUX.1 Kontext: reference latents concatenated with an offset on a virtual time axis; OmniGen: concatenated image tokens | SAME |
| Classifier-free guidance | `v_u + s(v_c − v_u)`, null text and null reference, independent dropout (§4) | Ho & Salimans; SD3/FLUX drop text; OmniGen drops text and image conditions separately | SAME |
| EMA | 0.9995 with warm-up (§6/§7) | DiT 0.9999; SD3 and FLUX use EMA weights for sampling | SAME |
| Training recipe | one stage, 64x64, mixed tasks 40/40/20 then 50/30/20, 30k + 60k steps on one GPU (§7) | multi-stage, progressive resolution, billions of images, aspect-ratio buckets | SIMPLIFIED |
| Sampling | Euler or Heun, fixed 20 to 50 steps (§1, §4) | FLUX Euler on a shifted schedule; SD3 Euler 28 to 50 steps | SAME up to the shift |
| Evaluation | PSNR / SSIM vs copy baselines, pixel-statistics Fréchet distance with anchors, sample sheets (§6) | FID with Inception features, GenEval, DPG-Bench, human preference | SIMPLIFIED: pixel features, no semantic metric |
| Unified understanding + generation | none | Bagel (MoT), Janus, Qwen-Image (MMDiT + Qwen2.5-VL) | OMITTED: Module 2 covers the understanding side |

## Appendix B: where to read, and what is left out

| Section | Paper / code |
|---|---|
| §1 | Liu et al. 2022 "Flow Straight and Fast"; Lipman et al. 2022 "Flow Matching"; SD3 (Esser et al. 2024) §3 for logit-normal `t` |
| §2 | Peebles & Xie 2023 "Scalable Diffusion Models with Transformers" (adaLN-Zero); Qwen2-VL (M-RoPE), Qwen3-VL (interleaved); FLUX `EmbedND` in `flux/modules/layers.py` (per-axis) |
| §3 | OmniGen (Xiao et al. 2024) for the single stream; the SD3 paper's MM-DiT section and FLUX `DoubleStreamBlock` for MMDiT; Bagel (ByteDance 2025); Qwen-Image (2025); FLUX.1 Kontext for reference offsets |
| §4 | Ho & Salimans 2021 "Classifier-Free Diffusion Guidance" |
| §5 | Palette (Saharia et al. 2022) for image-to-image diffusion tasks |
| §6 | Heusel et al. 2017 (FID); Wang et al. 2004 (SSIM) |

Left out, one paragraph each:

- **Latent diffusion.** A VAE compresses 512x512x3 to 64x64x16 so the DiT sees 1024
  tokens instead of 262k pixels. Everything above runs unchanged in latent space; the
  VAE is trained separately with a reconstruction plus perceptual plus small KL loss.
- **Text encoders.** Production models condition on frozen T5 or CLIP or an LLM's hidden
  states instead of a learned embedding table, which is where most of the caption
  understanding comes from. Qwen-Image uses the Qwen2.5-VL hidden states directly.
- **Video.** Add a temporal axis to the patch grid and a third RoPE section becomes
  genuinely temporal; the attention cost grows with frames, which is why video models
  use factorized or windowed attention and 3-D VAEs with temporal compression.
- **Distillation.** Rectified-flow reflow, consistency models, and adversarial
  distillation reduce 50 sampler steps to 1 to 4 by training a student on teacher ODE
  trajectories. The straight-line path of §1 is what makes reflow work.
- **Unified understanding and generation.** Bagel and Janus share one transformer
  between autoregressive text and diffusion image tokens; Module 2's image encoder and
  this module's target tokens meet in one sequence.

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 flow_matching | 3 |
| §2 dit_blocks | 4 |
| §3 in_context | 4 |
| §3b mmdit (optional) | 2 |
| §4 cfg | 2 |
| §5 tasks | 1 |
| §6 evaluation | 2 |
| §7 training | 3 |
| **Total** | **19 (+2 optional)** |
