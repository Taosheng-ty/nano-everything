# Module 5 showcase: what was kept and why

66 clips generated (16 single-digit captions × 3 seeds, 6 two-digit captions × 3 seeds), checkpoint step 40000.

| file | caption | seed | PSNR vs exact future | repeat-last | direction |
|---|---|---|---|---|---|
| showcase_0.gif | a 1 moves up quickly and bounces. | 2 | 55.4 dB | 21.6 dB | up (asked up) OK |
| showcase_1.gif | a 7 moves right quickly and bounces. | 2 | 54.4 dB | 18.7 dB | right (asked right) OK |
| showcase_2.gif | a 3 moves down quickly and bounces. | 2 | 54.0 dB | 20.6 dB | down (asked down) OK |
| showcase_3.gif | a 1 moves up and right quickly and bounces. | 1 | 52.9 dB | 18.5 dB | up and right (asked up and right) OK |
| showcase_4.gif | a 5 moves left quickly and bounces. | 2 | 51.7 dB | 17.5 dB | left (asked left) OK |
| showcase_5.gif | a 3 moves down and left quickly and bounces. | 2 | 49.0 dB | 19.1 dB | down and left (asked down and left) OK |
| showcase_6.gif | a 6 moves down and right quickly and bounces, a 1 moves up and left slowly and bounces. | 2 | 22.9 dB | 13.7 dB | two digits, generated down and right |
| showcase_7.gif | a 1 moves down quickly and bounces, a 8 moves left slowly and bounces. | 1 | 22.6 dB | 15.1 dB | two digits, generated down and left |

Across all single-digit clips: direction correct 48/48, median PSNR 45.1 dB. Two-digit clips: median PSNR 19.1 dB.

Worst single-digit clips (not kept):

- a 9 moves up and left quickly and bounces. (seed 1): 29.9 dB, generated up and left, asked up and left
- a 8 moves up and left slowly and bounces. (seed 0): 35.0 dB, generated up and left, asked up and left
- a 0 moves up and right slowly and bounces. (seed 0): 35.1 dB, generated up and right, asked up and right
- a 2 moves down and left slowly and bounces. (seed 0): 35.2 dB, generated down and left, asked down and left
- a 4 moves down and right slowly and bounces. (seed 0): 35.8 dB, generated down and right, asked down and right
