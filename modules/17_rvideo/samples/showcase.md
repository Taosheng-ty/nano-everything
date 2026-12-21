# Module 17 showcase: what was kept and why

160 held-out test clips (first frame + canonical caption, 100 classes) and 24 text-only captions through the released checkpoints; 32 Euler steps, guidance 2.0, fixed seeds. Motion floor = half the median real motion = 3.35 grey levels.

## Kept (one per class, all criteria passed, highest judge probability)

| file | caption | true class | judge | p(asked) | motion (real) | PSNR-4 (repeat-first) | round-trip | continuity |
|---|---|---|---|---|---|---|---|---|
| showcase_0.gif | a person diving from a platform | Diving | Diving (top-1) | 0.95 | 5.7 (11.8) | 18.1 (22.3) dB | 29.8 dB | 20.2 dB |
| showcase_1.gif | a person surfing | Surfing | Surfing (top-1) | 0.94 | 8.4 (12.2) | 14.7 (17.9) dB | 39.6 dB | 21.5 dB |
| showcase_2.gif | horses racing on a track | HorseRace | HorseRace (top-1) | 0.92 | 4.9 (8.7) | 21.4 (20.9) dB | 30.2 dB | 25.8 dB |
| showcase_3.gif | a gymnast on parallel bars | ParallelBars | ParallelBars (top-1) | 0.91 | 7.0 (8.0) | 24.3 (29.3) dB | 29.5 dB | 27.7 dB |
| showcase_4.gif | a person riding a horse | HorseRiding | HorseRiding (top-1) | 0.89 | 11.8 (11.8) | 17.7 (18.0) dB | 34.2 dB | 24.1 dB |
| showcase_5.gif | a person throwing a javelin | JavelinThrow | JavelinThrow (top-1) | 0.81 | 18.6 (12.7) | 18.3 (18.8) dB | 30.1 dB | 20.7 dB |
| showcase_6.gif | a person riding a jet ski | Skijet | Skijet (top-1) | 0.80 | 12.5 (9.5) | 18.8 (21.4) dB | 28.2 dB | 22.0 dB |
| showcase_7.gif | a person punching | Punch | Punch (top-1) | 0.80 | 10.3 (14.5) | 17.0 (20.2) dB | 29.1 dB | 21.5 dB |
| showcase_t2v_0.gif | a person giving a head massage (text only) | HeadMassage | HeadMassage (top-1) | 0.56 | 11.7 | — | — | — |
| showcase_t2v_1.gif | a person playing with a yo-yo (text only) | YoYo | YoYo (top-1) | 0.23 | 4.7 | — | — | — |

## Pass rate by criterion

| criterion | I2V (first frame + caption) | text only |
|---|---|---|
| judge top-1 = caption's class | 78/160 (49%) | 7/24 (29%) |
| judge top-5 contains the class | 119/160 (74%) | 15/24 (62%) |
| motion >= half the real median | 121/160 (76%) | 17/24 (71%) |
| VAE round-trip of frame 0 >= 20 dB | 160/160 (100%) | — |
| continuity frame 1 vs given frame >= 18 dB | 128/160 (80%) | — |
| **all (top-5 judge)** | **67/160 (42%)** | **10/24 (42%)** |
| all with a strict top-1 judge | 42/160 (26%) | 6/24 (25%) |

Judge chance level is 1/101 ≈ 1% top-1, 5% top-5. Median generated motion 6.9 vs real 6.7; median PSNR-4 18.8 dB vs repeat-first-frame 22.0 dB.

## Worst cases (not kept)

Most static (lowest motion):

- a person playing the piano (PlayingPiano): motion 0.6 vs real 0.6; judge PlayingPiano p(asked) 0.94
- a person swinging a golf club (GolfSwing): motion 0.7 vs real 1.4; judge HandstandWalking p(asked) 0.02
- a person taking a soccer penalty (SoccerPenalty): motion 0.8 vs real 0.8; judge SoccerPenalty p(asked) 0.86
- a person doing wall pushups (WallPushups): motion 1.0 vs real 0.4; judge WallPushups p(asked) 0.19

Most confident class confusions (judge top-1 wrong, highest probability on the wrong class):

- asked BlowDryHair → judged BrushingTeeth (p(asked) 0.00, motion 8.2, PSNR-4 21.7 dB)
- asked Lunges → judged Rowing (p(asked) 0.00, motion 4.8, PSNR-4 22.2 dB)
- asked SoccerJuggling → judged SkateBoarding (p(asked) 0.00, motion 13.4, PSNR-4 16.1 dB)
- asked JumpRope → judged CuttingInKitchen (p(asked) 0.00, motion 2.2, PSNR-4 25.1 dB)
- asked HandstandWalking → judged FrontCrawl (p(asked) 0.00, motion 11.0, PSNR-4 14.1 dB)

Continuity failures (largest jump between the given frame and generated frame 1):

- a person diving off a cliff (CliffDiving): frame-1 PSNR vs given 9.8 dB; judge Skijet; motion 33.2
- a child on a swing (Swing): frame-1 PSNR vs given 10.5 dB; judge RockClimbingIndoor; motion 23.8
- a person pole vaulting (PoleVault): frame-1 PSNR vs given 11.7 dB; judge PoleVault; motion 20.7
