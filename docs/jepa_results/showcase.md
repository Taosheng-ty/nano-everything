# Module 7 showcase: what was kept and why

60 planning trials: 10 random (start, goal) pairs for every BFS distance 1..6, CEM with horizon 6, 6 iterations, population 512, final-state latent L2 cost (the §6 settings), each plan executed open-loop in the exact simulator. A trial passes when the agent ends on the goal; imagined states are decoded from the latents with the position probe.

Kept: for each distance 1..6 the success whose imagined rollout matches the true one at every step, ties broken by fewest steps to the goal.

| file | start -> goal | BFS | CEM plan | steps to goal | imagined == true |
|---|---|---|---|---|---|
| showcase_0.gif | (1, 1) -> (1, 2) | 1 | right right right right up down | 1 | 6/6 |
| showcase_1.gif | (0, 4) -> (1, 5) | 2 | down right left left right up | 2 | 6/6 |
| showcase_2.gif | (2, 0) -> (1, 2) | 3 | up right right down up right | 3 | 6/6 |
| showcase_3.gif | (7, 3) -> (7, 7) | 4 | right right right right down down | 4 | 6/6 |
| showcase_4.gif | (6, 2) -> (3, 4) | 5 | up up right right up left | 5 | 6/6 |
| showcase_5.gif | (3, 0) -> (7, 2) | 6 | down right right down down down | 6 | 6/6 |

Success over all 60 trials: 50/60 = 0.83 (the released eval reports 0.76 on 100 trials with the same settings).

| BFS distance | success | mean steps to goal (successes) | imagined == true (all steps) |
|---|---|---|---|
| 1 | 10/10 | 2.0 | 10/10 |
| 2 | 10/10 | 3.1 | 10/10 |
| 3 | 10/10 | 3.2 | 10/10 |
| 4 | 10/10 | 5.1 | 9/10 |
| 5 | 7/10 | 5.7 | 6/10 |
| 6 | 3/10 | 6.0 | 4/10 |

10 failures; in 1 of them the imagination matched the truth at every step, so the plan was wrong, not the model (the final-state L2 cost is flat far from the goal, §6). Worst imagined-vs-true agreement first:

- (2, 4) -> (2, 2) (BFS 6): plan `right up right down left right` ends at (1, 6); imagination diverges at step 3 (imagined (1, 5), true (1, 6))
- (3, 4) -> (2, 1) (BFS 6): plan `right up left left left left` ends at (2, 4); imagination diverges at step 3 (imagined (2, 1), true (2, 4))
- (3, 7) -> (4, 3) (BFS 5): plan `left left up right right down` ends at (3, 5); imagination diverges at step 3 (imagined (3, 5), true (2, 5))
