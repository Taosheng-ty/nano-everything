# Module 17 samples and metrics: real video in a 3-D causal VAE latent space

Checkpoints `data/rvideo/ckpt/vae.pt`, `data/rvideo/ckpt/dit.pt` (step 40000), `data/rvideo/ckpt/classifier.pt`; the scaled-up `data/rvideo/ckpt/dit_large.pt` is reported in the last section. 512 held-out UCF-101 test clips (33 frames, 8 fps, 64x64), 32 Euler steps, guidance 2.0. Written by `python -m nano_everything.rvideo_train eval`.

## VAE reconstruction (held-out clips)

| codec | PSNR (dB) | SSIM | compression |
|---|---|---|---|
| 3-D causal VAE (mean latent) | 30.06 | 0.931 | 22x |
| bilinear 4x space / 4x time | 20.06 | 0.563 | 22x |

## The judge: action classifier on real test clips

| | top-1 | top-5 | chance |
|---|---|---|---|
| 101-way, 4656 test clips | 0.506 | 0.754 | 0.010 |

## Generated clips vs real, with baselines

FD = Fréchet distance in the judge's penultimate features against the real test clips (FVD-style with an in-repo classifier; not comparable to published FVD). PSNR/SSIM-4 = first 4 generated frames vs the true continuation (I2V shares the first frame). Motion = mean |frame difference| in grey levels.

| clips | judge top-1 | judge top-5 | FD vs real test | PSNR-4 | SSIM-4 | motion |
|---|---|---|---|---|---|---|
| real test clips | 0.523 | 0.773 | 0.0 | 100.00 | 1.000 | 8.56 |
| real test clips, other half (FD floor) | 0.537 | 0.754 | 5.6 | — | — | 8.28 |
| VAE reconstruction of real | 0.500 | 0.771 | 0.4 | 30.57 | 0.935 | 7.22 |
| I2V: first frame + caption | 0.510 | 0.746 | 4.6 | 19.21 | 0.590 | 8.63 |
| T2V: caption only | 0.340 | 0.639 | 9.4 | — | — | 8.22 |
| baseline: repeat first frame | 0.299 | 0.539 | 7.7 | 22.93 | 0.735 | 0.00 |
| baseline: another real clip of the class | 0.496 | 0.764 | 6.6 | 12.05 | 0.167 | 9.68 |

## Classifier-free guidance sweep (I2V, 256 clips)

| guidance | judge top-1 | judge top-5 | FD | PSNR-4 | motion |
|---|---|---|---|---|---|
| 1.0 | 0.441 | 0.668 | 8.3 | 18.74 | 9.59 |
| 2.0 | 0.527 | 0.738 | 7.2 | 19.06 | 8.97 |
| 3.0 | 0.582 | 0.789 | 7.1 | 19.03 | 9.04 |
| 5.0 | 0.613 | 0.832 | 7.4 | 18.62 | 9.61 |

## Samples

Amber: the given first frame and caption. Green: the 33 generated frames. Grey: the real continuation.

**a person climbing an indoor rock wall** (true class RockClimbingIndoor) — judge: RockClimbingIndoor (p(asked) 0.11); motion 4.6 vs real 10.1  
![](rvideo_samples/i2v_00.gif)

**a person blow drying hair** (true class BlowDryHair) — judge: BlowDryHair (p(asked) 0.37); motion 19.0 vs real 3.6  
![](rvideo_samples/i2v_01.gif)

**a person blow drying hair** (true class BlowDryHair) — judge: BrushingTeeth (p(asked) 0.00); motion 8.2 vs real 9.3  
![](rvideo_samples/i2v_02.gif)

**horses racing on a track** (true class HorseRace) — judge: HorseRace (p(asked) 0.88); motion 5.7 vs real 8.7  
![](rvideo_samples/i2v_03.gif)

**a person ice dancing** (true class IceDancing) — judge: IceDancing (p(asked) 0.93); motion 18.2 vs real 17.3  
![](rvideo_samples/i2v_04.gif)

**a person punching a boxing bag** (true class BoxingPunchingBag) — judge: BoxingPunchingBag (p(asked) 0.17); motion 16.3 vs real 15.5  
![](rvideo_samples/i2v_05.gif)

**a person climbing an indoor rock wall** (true class RockClimbingIndoor) — judge: MoppingFloor (p(asked) 0.03); motion 4.3 vs real 14.0  
![](rvideo_samples/i2v_06.gif)

**a person doing lunges** (true class Lunges) — judge: PizzaTossing (p(asked) 0.03); motion 11.7 vs real 23.3  
![](rvideo_samples/i2v_07.gif)

### Text only (no first frame)

**a person climbing an indoor rock wall** — text-only; judge: RockClimbingIndoor (p(asked) 0.59); motion 2.1  
![](rvideo_samples/t2v_00.gif)

**a person blow drying hair** — text-only; judge: RopeClimbing (p(asked) 0.04); motion 17.8  
![](rvideo_samples/t2v_01.gif)

**a person blow drying hair** — text-only; judge: Haircut (p(asked) 0.06); motion 12.1  
![](rvideo_samples/t2v_02.gif)

**horses racing on a track** — text-only; judge: HorseRace (p(asked) 0.57); motion 9.1  
![](rvideo_samples/t2v_03.gif)

## Scored showcase and play examples

`scripts/make_rvideo_showcase.py` ran 160 held-out first frames + captions (100 classes) and 24 text-only
captions through the released checkpoints and kept one passing clip per class: see
[`rvideo_samples/showcase.md`](rvideo_samples/showcase.md) for the criteria, the pass rate per criterion and
the worst cases.

![](rvideo_samples/showcase_gallery.gif)

`play` examples from the handout's "Try it" section (`docs/rvideo_tutorial.md`): `play_golf.gif`, `play_golf_cello.gif`
(same first frame, a caption that contradicts it), `play_surf.gif`, `play_horses.gif` (a fast clip the model cannot
follow), `play_drums_t2v.gif` (text only).

## Scaled-up DiT: `dit_large` (105M, 60 000 steps × 64 clips)

Same VAE, judge, 512 held-out clips, 32 Euler steps and guidance 2 as above; the DiT has `d_model 640`, 14 layers
and 10 heads (3.4× the released model) and saw 1.5× as many clips. Trained in 3.6 h on one idle H200. Full JSON in
[`rvideo_samples_large/metrics.json`](rvideo_samples_large/metrics.json); the handout's Training section reads the
two models side by side.

| clips | judge top-1 | judge top-5 | FD vs real test | PSNR-4 | SSIM-4 | motion |
|---|---|---|---|---|---|---|
| I2V: first frame + caption (`dit`, released) | 0.510 | 0.746 | 4.6 | 19.21 | 0.590 | 8.63 |
| I2V: first frame + caption (`dit_large`) | 0.545 | 0.795 | 3.9 | 19.74 | 0.619 | 7.31 |
| T2V: caption only (`dit`, released) | 0.340 | 0.639 | 9.4 | — | — | 8.22 |
| T2V: caption only (`dit_large`) | 0.674 | 0.873 | 8.5 | — | — | 5.91 |
| real test clips / FD floor | 0.523 | 0.773 | 0.0 / 5.6 | — | — | 8.56 |

| guidance (I2V, 256 clips, `dit_large`) | judge top-1 | judge top-5 | FD | PSNR-4 | motion |
|---|---|---|---|---|---|
| 1.0 | 0.508 | 0.754 | 6.5 | 19.79 | 7.11 |
| 2.0 | 0.594 | 0.812 | 6.4 | 19.72 | 7.54 |
| 3.0 | 0.625 | 0.836 | 6.6 | 19.41 | 8.03 |
| 5.0 | 0.680 | 0.871 | 7.2 | 18.73 | 9.17 |

The same showcase script, run on `dit_large` with `--dit` and `--out docs/rvideo_samples_large`, keeps 75 of 160
first-frame clips on all criteria (released model: 67) and 93 on the strict top-1 judge (78); text only 18 of 24
pass the strict judge (7 before). Criteria, pass rates and worst cases:
[`rvideo_samples_large/showcase.md`](rvideo_samples_large/showcase.md).

![](rvideo_samples_large/showcase_gallery.gif)
