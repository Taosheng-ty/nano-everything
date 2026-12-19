# Module 4 showcase: what was kept and why

256 samples generated: 64 held-out COCO val2017 images × 2 noise seeds × 2 tasks (inpaint a random 30–60% rectangle, colorize), released checkpoint step 90000, cfg 2, 50 Euler steps. Each sample is scored against the true held-out pixels.

Selection: **inpaint** passes when the PSNR inside the hole beats the mean-fill copy baseline by ≥ 3 dB; **colorize** passes when the full-image PSNR beats the gray copy (the model loses to it on average, see `imggen_samples.md`). Trivial cases are excluded before scoring: holes whose true pixels have std < 0.15 (a flat wall or sky, 4 samples) and photos that are already grayscale (mean |rgb − gray| < 0.02, 8 samples). One example per image, the top 6 inpaint and top 2 colorize by gain are kept.

| file | task | caption | seed | score vs ground truth | copy baseline | gain | SSIM (model / copy) |
|---|---|---|---|---|---|---|---|
| showcase_0.gif | inpaint | A cat sitting on top of a wooden desk. | 1 | hole PSNR 22.2 dB | 9.8 dB | +12.4 dB | 0.935 / 0.692 |
| showcase_1.gif | inpaint | A piece of luggage is ready to go with cold wear on top for quick usage. | 1 | hole PSNR 16.3 dB | 6.5 dB | +9.8 dB | 0.853 / 0.733 |
| showcase_2.gif | inpaint | A bus going to crosstown parked on side of road. | 0 | hole PSNR 17.4 dB | 8.0 dB | +9.4 dB | 0.927 / 0.823 |
| showcase_3.gif | inpaint | A man riding a skateboard on top of a wooden bench. | 1 | hole PSNR 27.4 dB | 18.5 dB | +8.9 dB | 0.966 / 0.878 |
| showcase_4.gif | inpaint | A photograph of a sidewalk covered in snow. | 1 | hole PSNR 16.9 dB | 9.5 dB | +7.4 dB | 0.796 / 0.688 |
| showcase_5.gif | inpaint | a bathroom with a mirror and a sink | 0 | hole PSNR 21.1 dB | 14.0 dB | +7.2 dB | 0.909 / 0.835 |
| showcase_6.gif | colorize | A person that is surfing in the water. | 0 | PSNR 27.0 dB | 19.2 dB | +7.8 dB | 0.943 / 0.925 |
| showcase_7.gif | colorize | an elephant in a field near many bushes | 1 | PSNR 21.8 dB | 15.5 dB | +6.4 dB | 0.821 / 0.787 |

Across the 124 non-trivial inpaint samples: pass (gain ≥ 3 dB) 42/124, beat the baseline at all 95/124, median hole PSNR 14.9 dB (mean fill 13.6), median gain +1.6 dB, worst gain -4.1 dB.

Across the 120 colour-photo colorize samples: beat the gray copy 29/120, median PSNR 19.7 dB (gray 23.1), median gain -2.5 dB.

Worst inpaint samples (not kept):

- A statue is sitting on a bench and a woman sits on a cement block. (seed 1): hole PSNR 10.5 dB vs mean fill 14.6 dB (-4.1 dB)
- Toilet with a black lid and rolls of toilet tissue in a bathroom (seed 0): hole PSNR 13.0 dB vs mean fill 16.9 dB (-3.9 dB)
- A car is parked on the side of the street in the rain. (seed 0): hole PSNR 11.7 dB vs mean fill 15.3 dB (-3.6 dB)
- Toilet with a black lid and rolls of toilet tissue in a bathroom (seed 1): hole PSNR 13.9 dB vs mean fill 16.9 dB (-3.0 dB)
- A car is parked on the side of the street in the rain. (seed 1): hole PSNR 12.6 dB vs mean fill 15.3 dB (-2.7 dB)

Worst colorize samples (not kept):

- Three people in the snow trying to walk up the hill in skiis. (seed 1): PSNR 16.8 dB vs gray 31.1 dB (-14.3 dB)
- Toilet with a black lid and rolls of toilet tissue in a bathroom (seed 0): PSNR 13.8 dB vs gray 27.0 dB (-13.3 dB)
- Three people in the snow trying to walk up the hill in skiis. (seed 0): PSNR 18.8 dB vs gray 31.1 dB (-12.3 dB)
