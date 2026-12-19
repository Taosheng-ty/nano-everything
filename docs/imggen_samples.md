# Module 4 results: text + image → image reference runs

Produced by `python -m nano_everything.imggen_train eval --run full_90k --steps 50 --cfg 2.0`
(see `docs/imggen_tutorial.md` §7–§8). All numbers are from the EMA weights, evaluated on
the same 1000 held-out COCO val2017 images at 64x64. The released checkpoint
`$NANO_DATA/imggen/ckpt/final.pt` is the 90k one.

## Runs

| | `full` (30k) | `full_90k` (released) |
|---|---|---|
| Model | InContextDiT, 8 layers, d_model 384, 6 heads, d_ff 1024, patch 4, interleaved 3-axis RoPE, adaLN-Zero (26M params) | same weights, continued |
| Sequence | 32 caption tokens + 256 reference patches (RGB + mask) + 256 noisy target patches | same |
| Data | COCO 2017 train, 118 287 images / 591 753 captions, center-cropped to 64x64; random caption per image, horizontal flip | same |
| Tasks per batch | 40% colorize, 40% inpaint (random rectangle, 30–60% per side), 20% text-to-image | 50 / 30 / 20 |
| Optimisation | 30 000 steps, batch 128, AdamW (0.9, 0.95), lr 3e-4, 1000 warm-up, cosine to 3e-5, wd 0.01, clip 1.0, bf16, EMA 0.9995 (warm-up), logit-normal t, p_drop 0.1 for text and reference independently | +60 000 steps resumed from 30k (model + EMA; fresh AdamW, 500 warm-up), same lr schedule shape |
| Compute | 78 min on one H200 (shared for the first half) | 119 min alone (0.11 s/step) |
| Loss | 0.055 at the end (0.18 at step 500); gradient spike at steps 4000–4700, recovered by 5200 | 0.055 at the end; no spike |

## Metrics (cfg 2.0, 50 Euler steps)

| Task | Metric | 30k | 90k (released) | Copy baseline |
|---|---|---|---|---|
| Colorize | PSNR | 20.31 | 20.54 | **25.18** |
| Colorize | SSIM | 0.852 | 0.849 | **0.919** |
| Inpaint | PSNR (full image) | 22.33 | **22.85** | 20.61 |
| Inpaint | SSIM (full image) | 0.834 | **0.846** | 0.793 |
| Inpaint | PSNR inside the hole | 15.10 | **15.62** | 13.36 |
| Text-to-image | pixel-FD vs real (lower is better) | 1.72 | **1.11** | real-vs-real 0.58; noise 36.1; flat gray 41.3 |
| Text-to-image | mean abs diff, same noise / two captions | 0.237 | **0.283** | — |

At cfg 1.0 the 90k checkpoint scores 21.98 / 0.891 on colorization (30k: 21.23 / 0.882).
Colorization loses to the gray copy baseline on PSNR with both checkpoints because a
sampled palette that is plausible but not the photographed one is penalised more than
zero chroma; luminance is reproduced to 0.002 mean abs error, and even the mean of four
samples (24.2 dB) stays just below gray. See §8 of the handout for the full table and the
discussion.

## Sample sheets (90k checkpoint)

Each row is `reference | generated | ground truth` with the caption below (inpaint holes
are tinted red in the reference; the text-to-image reference is empty).

**Colorization.** Structure is exact; colours are plausible and often right (green
broccoli, blue-green court, sky, skin, red flowers) but not always the photographed ones
(the boy's shirt comes out purple, the teddy bear khaki instead of brown).

![colorize](imggen_samples/colorize.png)

**Inpainting.** Holes are filled with texture and edges that continue the surroundings
(court lines, cake table, grass); objects that were entirely inside the hole (the baby,
the cat's body) are not recovered.

![inpaint](imggen_samples/inpaint.png)

**Text-to-image.** Colour, layout and sometimes the object class follow the caption (a
teal court with small figures, red flowers, a pink background); nothing is photographic
at this size and model scale.

![t2i](imggen_samples/t2i.png)

**Same noise, two captions.** Middle: caption A, right: caption B, identical initial
noise. The caption changes colour and layout, not just details.

![t2i pairs](imggen_samples/t2i_pairs.png)

**Training progression** (EMA samples on four fixed val images; steps 2500–30000 are the
`full` run, the step-5000 sheet shows the gradient spike; 60000 and 90000 are the
continuation):

| step 2500 | step 5000 | step 10000 | step 15000 |
|---|---|---|---|
| ![](imggen_samples/progress_002500.png) | ![](imggen_samples/progress_005000.png) | ![](imggen_samples/progress_010000.png) | ![](imggen_samples/progress_015000.png) |

| step 20000 | step 30000 | step 60000 | step 90000 |
|---|---|---|---|
| ![](imggen_samples/progress_020000.png) | ![](imggen_samples/progress_030000.png) | ![](imggen_samples/progress_060000.png) | ![](imggen_samples/progress_090000.png) |

## Try it

The `play` grids embedded in the handout's "Try it" section are
`imggen_samples/play_skier_colorize.png`, `play_bear_inpaint.png` and `play_bus_t2i.png`
(individual samples next to them as `*_sampleK.png`), produced from the released
checkpoint with the commands given there. `imggen_samples/bear_denoise.gif` is the
inpainting trajectory from noise over 50 Euler steps.
