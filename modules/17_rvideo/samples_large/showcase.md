# Module 17 showcase: what was kept and why

160 held-out test clips (first frame + canonical caption, 100 classes) and 24 text-only captions through the released checkpoints; 32 Euler steps, guidance 2.0, fixed seeds. Motion floor = half the median real motion = 3.35 grey levels.

## Kept (one per class, all criteria passed, highest judge probability)

| file | caption | true class | judge | p(asked) | motion (real) | PSNR-4 (repeat-first) | round-trip | continuity |
|---|---|---|---|---|---|---|---|---|
| showcase_0.gif | a person riding a horse | HorseRiding | HorseRiding (top-1) | 0.98 | 12.6 (11.8) | 17.8 (18.0) dB | 34.2 dB | 22.9 dB |
| showcase_1.gif | a person diving from a platform | Diving | Diving (top-1) | 0.95 | 6.9 (11.8) | 18.8 (22.3) dB | 29.8 dB | 21.8 dB |
| showcase_2.gif | a person jumping on a trampoline | TrampolineJumping | TrampolineJumping (top-1) | 0.94 | 15.5 (25.7) | 15.3 (14.7) dB | 27.9 dB | 20.0 dB |
| showcase_3.gif | a person surfing | Surfing | Surfing (top-1) | 0.93 | 7.8 (12.2) | 16.5 (17.9) dB | 39.6 dB | 23.7 dB |
| showcase_4.gif | a person swimming breaststroke | BreastStroke | BreastStroke (top-1) | 0.91 | 8.4 (12.6) | 16.1 (17.6) dB | 28.8 dB | 18.5 dB |
| showcase_5.gif | a gymnast on parallel bars | ParallelBars | ParallelBars (top-1) | 0.89 | 6.0 (8.0) | 25.9 (29.3) dB | 29.5 dB | 28.9 dB |
| showcase_6.gif | horses racing on a track | HorseRace | HorseRace (top-1) | 0.89 | 4.8 (8.7) | 21.4 (20.9) dB | 30.2 dB | 24.6 dB |
| showcase_7.gif | a person riding a jet ski | Skijet | Skijet (top-1) | 0.88 | 10.8 (9.5) | 18.8 (21.4) dB | 28.2 dB | 21.3 dB |
| showcase_t2v_0.gif | a person ice dancing (text only) | IceDancing | IceDancing (top-1) | 0.76 | 12.1 | — | — | — |
| showcase_t2v_1.gif | a person knitting (text only) | Knitting | Knitting (top-1) | 0.74 | 6.8 | — | — | — |

## Pass rate by criterion

| criterion | I2V (first frame + caption) | text only |
|---|---|---|
| judge top-1 = caption's class | 93/160 (58%) | 18/24 (75%) |
| judge top-5 contains the class | 125/160 (78%) | 21/24 (88%) |
| motion >= half the real median | 112/160 (70%) | 13/24 (54%) |
| VAE round-trip of frame 0 >= 20 dB | 160/160 (100%) | — |
| continuity frame 1 vs given frame >= 18 dB | 142/160 (89%) | — |
| **all (top-5 judge)** | **75/160 (47%)** | **11/24 (46%)** |
| all with a strict top-1 judge | 53/160 (33%) | 9/24 (38%) |

Judge chance level is 1/101 ≈ 1% top-1, 5% top-5. Median generated motion 6.0 vs real 6.7; median PSNR-4 19.5 dB vs repeat-first-frame 22.0 dB.

## Worst cases (not kept)

Most static (lowest motion):

- a person playing the piano (PlayingPiano): motion 0.4 vs real 0.6; judge PlayingPiano p(asked) 0.94
- a person taking a soccer penalty (SoccerPenalty): motion 0.7 vs real 0.8; judge SoccerPenalty p(asked) 0.87
- a person swinging a tennis racket (TennisSwing): motion 0.7 vs real 1.9; judge TennisSwing p(asked) 0.78
- a person playing the flute (PlayingFlute): motion 0.8 vs real 2.7; judge PlayingFlute p(asked) 0.63

Most confident class confusions (judge top-1 wrong, highest probability on the wrong class):

- asked BlowDryHair → judged BrushingTeeth (p(asked) 0.00, motion 6.5, PSNR-4 20.6 dB)
- asked Lunges → judged Rowing (p(asked) 0.00, motion 6.5, PSNR-4 21.2 dB)
- asked SoccerJuggling → judged JumpRope (p(asked) 0.00, motion 2.8, PSNR-4 21.6 dB)
- asked Shotput → judged GolfSwing (p(asked) 0.00, motion 1.8, PSNR-4 25.2 dB)
- asked SoccerJuggling → judged SkateBoarding (p(asked) 0.01, motion 8.2, PSNR-4 16.8 dB)

Continuity failures (largest jump between the given frame and generated frame 1):

- a child on a swing (Swing): frame-1 PSNR vs given 11.7 dB; judge Swing; motion 22.2
- a person punching a boxing bag (BoxingPunchingBag): frame-1 PSNR vs given 13.5 dB; judge BoxingPunchingBag; motion 19.1
- a child on a swing (Swing): frame-1 PSNR vs given 13.8 dB; judge Swing; motion 28.0
