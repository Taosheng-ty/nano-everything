# Module 15 results: two VLA heads on BlockWorld from pixels

Numbers behind `modules/15_vla/README.md` §5. Every row is one run of `python -m nano_everything.vla.train train`
on the dataset produced by `prepare` (400,000 scenes, 2,769,058 rows), evaluated closed-loop in the exact
simulator on four held-out sets of 200 scenes each (`eval --baselines --execute 1 chunk`; raw numbers in
`results/eval_main.json` and `results/eval_pi0.json`). "Success" is the instructed square reached
within the budget `max(4, ⌈2 × BFS⌉)`; "strict" also needs `steps ≤ BFS + 2`; "wrong" is the fraction of
episodes that ended on the other square. A rate near 0.9 over 200 scenes carries a standard error of about
0.02; 1.00 means 200 of 200.

Figures and GIFs in `results/`: `grokking.png` + `curve.json` (success by instruction kind over the
saved checkpoints of four runs), `showcase_gallery.gif` + `showcase_<k>.gif` + `showcase.md` (eight
held-out episodes, objectively graded), `openvla_L7a_*.gif`, `pi0_L7a_*.gif`, `pi0_L12a_*.gif` (the
handout's "Try it" episodes).

## Released checkpoints

| file | run | what it is |
|---|---|---|
| `data/vla/ckpt/openvla.pt` | `openvla_parallel` | action tokens, chunk 4, OpenVLA-OFT parallel decoding; ViT + merger + LM from Module 2's VLM; 20,000 steps |
| `data/vla/ckpt/pi0.pt` | `pi0_readout_par` | flow-matching action expert (4 layers, width 256) over the token model's backbone, 6,000 post-training steps; 10 Euler steps at inference |
| `data/vla/ckpt/vision_only.pt` | `vision_only` | the token model trained with the instruction dropped (`--no-text`); the showcase's baseline |

## Main table (execute 1 action per decoded chunk; success / strict / wrong square)

| policy | plain | paraphrase | ambiguous | ambiguous paraphrase |
|---|---|---|---|---|
| random | 0.03 / 0.01 / 0.00 | 0.01 / 0.01 / 0.00 | 0.02 / 0.01 / 0.01 | 0.03 / 0.01 / 0.02 |
| BFS oracle | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 |
| Module 8 state BC (`data/decision/ckpt/bc.pt`, target as goal image) | 0.98 / 0.98 / 0.00 | 0.98 / 0.98 / 0.00 | 0.98 / 0.98 / 0.00 | 0.99 / 0.99 / 0.00 |
| vision-only (instruction dropped) | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 0.43 / 0.42 / 0.57 | 0.45 / 0.45 / 0.56 |
| **OpenVLA-style tokens, parallel decoding (released)** | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 0.99 / 0.99 / 0.01 |
| OpenVLA-style tokens, autoregressive decoding | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 0.98 / 0.98 / 0.01 | 0.91 / 0.91 / 0.04 |
| π0-style flow expert, one stage from the VLM, 20k steps | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 0.82 / 0.81 / 0.14 | 0.83 / 0.83 / 0.14 |
| **π0-style flow expert, post-trained on the token backbone (released)** | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 0.98 / 0.98 / 0.01 |

Steps ÷ BFS over successful episodes is 1.00–1.01 for every VLA row except the one-stage flow run (1.02–1.03), 1.06–1.08 for
vision-only and 1.3–1.6 for random: when a model reaches the right square it takes the shortest path.

### Two-square sets by instruction kind (success)

| policy | ambiguous: colour | coord | region | ambiguous paraphrase: colour | coord | region |
|---|---|---|---|---|---|---|
| Module 8 state BC | 0.97 | 0.99 | 1.00 | 1.00 | 0.99 | 1.00 |
| vision-only | 0.40 | 0.48 | 0.41 | 0.46 | 0.46 | 0.41 |
| tokens, parallel (released) | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 |
| tokens, autoregressive | 0.94 | 1.00 | 1.00 | 0.72 | 1.00 | 1.00 |
| π0, one stage from the VLM | 0.48 | 1.00 | 1.00 | 0.51 | 1.00 | 1.00 |
| π0, post-trained on the token backbone (released) | 1.00 | 1.00 | 1.00 | 0.96 | 1.00 | 1.00 |

Every VLA is at 1.00 on coordinate and quadrant instructions. The whole spread of the main table is the
colour column: position-shaped instructions are above 0.9 at step 1,000 and at 1.00 by step 3,000–4,000, attribute binding is
the capability that arrives late (token models) or not at all (one-stage flow), see below.

## Execution ablation (execute the whole chunk of 4 open loop)

| policy | plain | paraphrase | ambiguous | ambiguous paraphrase |
|---|---|---|---|---|
| tokens, parallel (released) | 1.00 | 1.00 | 1.00 | 1.00 |
| tokens, autoregressive | 1.00 | 1.00 | 0.97 | 0.94 |
| π0, post-trained (released) | 1.00 | 1.00 | 1.00 | 0.99 |
| vision-only | 1.00 | 1.00 | 0.40 | 0.45 |

Within noise of execute-1 everywhere: on this grid the first action of a chunk is the only decision that
matters and it is re-made every fourth step. Parallel decoding does the chunk in one forward pass instead
of four.

## Training ablations of the token model (20,000 steps, autoregressive unless stated)

| run | ViT + merger | LM | ambiguous | ambiguous paraphrase | colour (train / held-out templates) | colour transition |
|---|---|---|---|---|---|---|
| `openvla_parallel` (released) | Module 2 VLM | Module 2 VLM | 1.00 | 0.99 | 1.00 / 0.99 | done by 20k (no intermediate checkpoints) |
| `openvla` | Module 2 VLM | Module 2 VLM | 0.98 | 0.91 | 0.94 / 0.72 | starts at 16k, 0.66 at 18k, 0.94 at 20k: unfinished |
| `exp_c_long` | Module 2 VLM | base text LM | 1.00 | 0.99 | 1.00 / 0.97 | chance at 10k, 0.99 at 15k |
| `openvla_scratch` | random init | base text LM | 1.00 | 0.99 | 1.00 / 0.99 | 0.49 at 12k, 0.99 at 14k |
| `vision_only` | Module 2 VLM | Module 2 VLM, no text | 0.43 | 0.45 | 0.40 / 0.46 | never (no instruction) |

Six-thousand-step runs that stayed at chance on colour while reaching 1.00 on positions (not in the eval JSON;
numbers from their own `eval.json`): 40k scenes (0.46), 400k scenes (0.46), 200k colour-only two-square scenes
(0.47), LM learning rate 3e-4 (0.45), LM from the VLM (0.44), and 2,000 steps of dense VQA supervision
("where is the green square" → "row r column c") on the VLM (0.46). The transition needs the long schedule;
nothing tried shortens the plateau, and the onset varies by about four thousand steps between runs of one
recipe. Neither the pretrained ViT nor the caption-tuned LM is needed for it: the from-scratch encoder
crossed earliest.

## Flow-expert ablations (π0 head; 6,000 post-training steps unless stated)

| run | backbone init | `<|action|>` in the expert's prefix | readout embedding to the expert | ambiguous | ambiguous paraphrase | colour (train / held-out) |
|---|---|---|---|---|---|---|
| `pi0` (20k steps, one stage) | Module 2 VLM | no | no | 0.82 | 0.83 | 0.48 / 0.51 |
| `pi0_from_tokens` | `openvla` (AR tokens, colour 0.94) | no | no | 0.83 | 0.84 | 0.49 / 0.52 |
| `pi0_readout_token_only` | `openvla` (AR tokens, colour 0.94) | yes | no | 0.81 | 0.84 | 0.45 / 0.52 |
| `pi0_par_noreadout` | `openvla_parallel` (colour 1.00) | no | no | 1.00 | 0.98 | 1.00 / 0.94 |
| **`pi0_readout_par` (released)** | `openvla_parallel` (colour 1.00) | yes | no | 1.00 | 0.98 | 1.00 / 0.96 |
| `pi0_release` (`--readout-embed`) | `openvla_parallel` (colour 1.00) | yes | yes | 0.99 | 0.98 | 0.99 / 0.94 |

Colour over the post-training checkpoints (success on the ambiguous set): from the parallel backbone, the
no-readout run is at 0.82 after 1,000 steps and 0.99 from 3,000, the released readout-token run at 0.91 and
0.99 from 4,000, the readout-embedding run at 0.97 and 1.00 from 3,000; the two runs on the autoregressive
backbone stay between 0.40 and 0.52 at every checkpoint. The reading in the handout's §4 Notice: the
one-stage flow recipe does not acquire colour binding in 20,000 steps where the token head does; π0.5's
two-stage recipe transfers it within a few thousand steps from a backbone that has finished the transition,
and not from one caught in the middle of it (the autoregressive backbone at 0.94 / 0.72 lost it during
post-training). Whether the expert's prefix ends with a readout token, and whether the LM's final hidden state
is fed to it, makes no difference within noise: the three variants on the parallel backbone are at 1.00 / 0.98,
1.00 / 0.98 and 0.99 / 0.98.

## The colour phase transition

![](results/grokking.png)

Left: success by instruction kind on the ambiguous set over training, for the autoregressive token run from
the VLM (`openvla`), the token run with a random-init ViT (`openvla_scratch`), the one-stage flow run (`pi0`),
and the released π0 post-training plotted after step 20,000. Coordinates and quadrants are above 0.9 at the
first saved checkpoint (step 1,000) and at 1.00 by step 3,000–4,000 in every run. Colour: the from-scratch token run crosses between 12k and 14k; the VLM-init token
run starts at 16k and ends unfinished at 0.94; the one-stage flow run never leaves 0.36–0.49; the
post-trained expert is at 0.91 one thousand steps in. Right: the token runs' training loss plateaus near
0.03 until the transition and then falls two orders of magnitude; the flow loss (an MSE on a different
scale) shows no such event.

## Compute

One H200 (GPU 4 of a shared node), bf16. Exclusive-equivalent cost at the measured 16 steps/s for a
20k-step run (about 21 minutes alone):

| what | runs | GPU-hours |
|---|---|---|
| 20k-step token / flow / baseline runs (`openvla`, `openvla_parallel`, `openvla_scratch`, `exp_c_long`, `vision_only`, `pi0`) | 6 | 2.1 |
| 6k-step diagnostic runs that stayed at chance on colour, VQA probe, smoke tests | 7 | 0.7 |
| 6k-step π0 post-training runs (3 ablations + released + readout-embedding) | 5 | 0.5 |
| closed-loop evaluation, checkpoint curves, showcase | | 0.3 |
| **total** | | **≈ 3.6** |

Wall-clock was longer: the 20k-step runs were trained four to six at a time on the one GPU (73 minutes each)
and the post-training runs shared the GPU with another job. The two released models alone cost 26 minutes.
Evaluation and `play` run on CPU (about five seconds per episode for either model).
