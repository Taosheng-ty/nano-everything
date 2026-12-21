# Module 5 results: text + image → video

Checkpoint `data/video/runs/full/ckpt.pt` (step 40000), 16 frames of 32x32. Each strip: top = ground truth, bottom = generated; the first `num_cond` frames are given.

## Metrics

| conditioning frames | sampler steps | PSNR model | PSNR repeat-last | SSIM model | SSIM repeat-last | direction acc | chance |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 35.70 | 15.46 | 0.898 | 0.529 | 1.00 | 0.125 |
| 1 | 16 | 35.29 | 15.46 | 0.896 | 0.529 | 1.00 | 0.125 |
| 1 | 64 | 34.62 | 15.46 | 0.895 | 0.529 | 1.00 | 0.125 |
| 4 | 4 | 44.35 | 15.44 | 0.980 | 0.535 | 1.00 | 0.125 |
| 4 | 16 | 45.51 | 15.44 | 0.981 | 0.535 | 1.00 | 0.125 |
| 4 | 64 | 44.54 | 15.44 | 0.980 | 0.535 | 1.00 | 0.125 |

Direction accuracy is over the 66 single-digit clips of the 128. The column was recomputed on
Dec 21 2026 with the corrected metric (`direction_accuracy` with `num_cond` and `target`): it now
measures the centroid motion from the last given frame to the third generated frame after it
(frames 0 → 3 for one given frame, 3 → 6 for four) against the ground-truth clip's motion over
the same window. The earlier metric compared frames 0 and 3 regardless of `num_cond`, so for
four given frames it scored only conditioning frames (random noise gets 1.00 there; under the
corrected metric noise scores 0.15). PSNR / SSIM were re-run at the same time and reproduced
to the last printed digit; the direction values are unchanged at 1.00 in every row.

## First-frame + text → video (12 held-out clips)

**a 5 moves up slowly and bounces.**  
![](results/cond1_00.png)

**a 9 moves right slowly and bounces.**  
![](results/cond1_01.png)

**a 7 moves left slowly and bounces, a 7 moves right slowly and bounces.**  
![](results/cond1_02.png)

**a 8 moves left quickly and bounces.**  
![](results/cond1_03.png)

**a 5 moves down and left slowly and bounces.**  
![](results/cond1_04.png)

**a 1 moves down quickly and bounces.**  
![](results/cond1_05.png)

**a 4 moves up and left slowly and bounces, a 1 moves up and left quickly and bounces.**  
![](results/cond1_06.png)

**a 0 moves down quickly and bounces.**  
![](results/cond1_07.png)

**a 0 moves down and right slowly and bounces, a 6 moves left quickly and bounces.**  
![](results/cond1_08.png)

**a 8 moves down and left quickly and bounces, a 4 moves down and left slowly and bounces.**  
![](results/cond1_09.png)

**a 7 moves down and right quickly and bounces.**  
![](results/cond1_10.png)

**a 9 moves right slowly and bounces.**  
![](results/cond1_11.png)


## Same first frame, different caption (text control)

rows: 'a 5 moves up quickly.' → measured (-1, 0) / 'a 5 moves down quickly.' → measured (1, 0) / 'a 5 moves left quickly.' → measured (0, 1) / 'a 5 moves right quickly.' → measured (0, 1)  
![](results/control_00.png)

rows: 'a 9 moves up quickly.' → measured (-1, 0) / 'a 9 moves down quickly.' → measured (1, 0) / 'a 9 moves left quickly.' → measured (0, -1) / 'a 9 moves right quickly.' → measured (0, 1)  
![](results/control_01.png)

rows: 'a 8 moves up quickly.' → measured (1, 0) / 'a 8 moves down quickly.' → measured (1, 0) / 'a 8 moves left quickly.' → measured (0, -1) / 'a 8 moves right quickly.' → measured (0, 1)  
![](results/control_03.png)

rows: 'a 5 moves up quickly.' → measured (-1, 0) / 'a 5 moves down quickly.' → measured (1, 0) / 'a 5 moves left quickly.' → measured (0, -1) / 'a 5 moves right quickly.' → measured (0, 1)  
![](results/control_04.png)


## Autoregressive-in-time (chunks of 4): PSNR 30.94 on 4 clips

**a 5 moves up slowly and bounces.**  
![](results/ar_00.png)

**a 9 moves right slowly and bounces.**  
![](results/ar_01.png)

**a 7 moves left slowly and bounces, a 7 moves right slowly and bounces.**  
![](results/ar_02.png)

**a 8 moves left quickly and bounces.**  
![](results/ar_03.png)
