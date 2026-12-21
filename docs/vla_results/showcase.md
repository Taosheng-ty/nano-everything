# Module 15 showcase: what was kept and why

128 held-out scenes (32 per evaluation set: plain, paraphrase, ambiguous, ambiguous_paraphrase; all on held-out (start, target) layouts, the paraphrase sets with templates never seen in training), each played closed-loop by the two released checkpoints and the baselines with the evaluation budget max(4, 2 x BFS). Objective check: the *instructed* square is reached with steps ≤ BFS + 2. Both VLAs decode a chunk of 4 actions and execute one before re-observing (receding horizon); π0 uses 10 Euler steps.

| file | set | instruction | start / squares | BFS | openvla | pi0 | why kept |
|---|---|---|---|---|---|---|---|
| showcase_0.gif | plain | “move to the bottom right square” | (0, 0) / purple (7, 5) | 12 | ✓ 12 | ✓ 12 | both pass; the longest BFS path in the set |
| showcase_1.gif | paraphrase | “make your way to the bottom right square” | (1, 2) / purple (5, 7) | 11 | ✓ 11 | ✓ 11 | both pass; the longest BFS path in the set |
| showcase_2.gif | ambiguous | “the green square is your goal” | (7, 1) / blue (4, 1), green (1, 6) | 11 | ✓ 11 | ✓ 11 | both pass; the longest path among scenes whose other square is nearer than the instructed one |
| showcase_3.gif | ambiguous_paraphrase | “navigate to the orange tile” | (1, 2) / orange (5, 7), yellow (2, 5) | 11 | ✓ 11 | ✗ wrong square (22) | shortest scene on which exactly one model fails: pi0 (wrong square) |

Selection rules (fixed before looking at the outcomes): plain and paraphrase, the scene both models pass with the longest BFS path; ambiguous, the same among scenes whose *other* square is nearer to the start than the instructed one; ambiguous_paraphrase, the shortest scene on which exactly one model fails if there is one, else as for ambiguous. '+k' is steps above the BFS optimum; 'wrong square' means the episode ended on the distractor; 'slow' means the square was reached but after more than BFS + 2 steps; 'budget' means it was not reached.

## Pass rates over all candidates (instructed square reached, steps ≤ BFS + 2)

| policy | plain | paraphrase | ambiguous | ambiguous_paraphrase | all |
|---|---|---|---|---|---|
| random | 1/32 | 0/32 | 1/32 | 3/32 | 5/128 |
| BFS oracle | 32/32 | 32/32 | 32/32 | 32/32 | 128/128 |
| Module 8 state BC | 32/32 | 32/32 | 32/32 | 32/32 | 128/128 |
| vision-only (no instruction) | 32/32 | 32/32 | 16/32 (16 wrong square) | 18/32 (14 wrong square) | 98/128 |
| openvla | 32/32 | 32/32 | 32/32 | 32/32 | 128/128 |
| pi0 | 32/32 | 32/32 | 32/32 | 31/32 (1 wrong square) | 127/128 |

## Worst candidates (not kept)

Scenes where a VLA failed the check, ranked by the number of failing models then by extra steps:

- none besides the 1 failure(s) already shown in the kept episodes above
