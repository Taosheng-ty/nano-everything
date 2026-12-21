# Module 8 showcase: what was kept and why

48 held-out (start, goal) pairs (12 per BFS-distance bucket 2-4, 5-7, 8-10, 11-14), each played by the four released policies with the evaluation budget max(4, 2 x BFS). The Decision Transformer is asked for the optimal return (`--target-return bfs`) so all four are graded on the same question: does it reach the goal, and in how many steps more than BFS? Flow policy: chunk 4, 16 Euler steps, closed loop. CEM: fallback world model, horizon 10, 512 samples, 64 elites, 8 iterations, replan every step.

| file | start -> goal | BFS | BC | DT | flow | CEM | why kept |
|---|---|---|---|---|---|---|---|
| showcase_0.gif | (1, 4) -> (3, 6) | 4 | ✓ 4 | ✓ 4 | ✓ 4 | ✓ 4 | all four reach the goal; fewest extra steps among the BFS 2-4 candidates |
| showcase_1.gif | (3, 0) -> (7, 2) | 6 | ✓ 6 | ✓ 6 | ✓ 6 | ✓ 6 | all four reach the goal; fewest extra steps among the BFS 5-7 candidates |
| showcase_2.gif | (2, 4) -> (2, 2) | 6 | ✓ 6 | ✗ 12 (budget) | ✗ 12 (budget) | ✓ 6 | learned-policy failure on a short maze: Decision Transformer, flow policy runs out of budget |
| showcase_3.gif | (1, 7) -> (5, 3) | 8 | ✓ 8 | ✓ 8 | ✓ 8 | ✓ 8 | all four reach the goal; fewest extra steps among the BFS 8-10 candidates |
| showcase_4.gif | (5, 4) -> (0, 0) | 9 | ✓ 9 | ✓ 9 | ✓ 9 | ✓ 17 (+8) | visible detour: all four succeed, CEM planner takes 8 extra steps |
| showcase_5.gif | (0, 0) -> (7, 6) | 13 | ✓ 13 | ✓ 13 | ✓ 13 | ✗ 26 (budget) | no BFS 11-14 pair is solved by all four; the most successful one: CEM planner runs out of budget |

Selection rules (fixed before looking at the outcomes): per distance bucket, the all-succeed pair with the fewest extra steps, or, when no pair in the bucket is solved by all four, its most successful pair labelled as a failure; then the all-succeed pair with the largest single detour; then the shortest pair on which a learned policy (BC, DT or flow) fails while at least two policies succeed. Steps are counted exactly by the simulator; '+k' is steps above the BFS optimum; a failed episode shows the step budget it used up.

## Over all candidates

| BFS bucket | pairs | behaviour cloning success, mean extra steps | Decision Transformer success, mean extra steps | flow policy success, mean extra steps | CEM planner success, mean extra steps |
|---|---|---|---|---|---|
| 2-4 | 12 | 12/12, +0.00 | 12/12, +0.00 | 12/12, +0.08 | 12/12, +0.08 |
| 5-7 | 12 | 12/12, +0.17 | 10/12, +0.20 | 10/12, +0.50 | 10/12, +0.60 |
| 8-10 | 12 | 12/12, +0.17 | 12/12, +0.33 | 9/12, +0.33 | 2/12, +4.00 |
| 11-14 | 12 | 12/12, +0.17 | 12/12, +0.75 | 11/12, +2.09 | 0/12, - |
| all | 48 | 48/48, +0.12 | 46/48, +0.33 | 42/48, +0.76 | 24/48, +0.62 |

Pairs where all four policies succeed: 22/48; where BC, DT and flow all succeed: 42/48. Mean extra steps are over successful episodes only.

## Worst candidates (not kept)

Ranked by number of failing policies, then by total extra steps:

- (4, 7) -> (2, 1) (BFS 10): behaviour cloning ✓ 12 (+2), Decision Transformer ✓ 12 (+2), flow policy ✗ 20 (budget), CEM planner ✗ 20 (budget)
- (3, 4) -> (2, 0) (BFS 7): behaviour cloning ✓ 9 (+2), Decision Transformer ✗ 14 (budget), flow policy ✗ 14 (budget), CEM planner ✓ 7
- (6, 7) -> (3, 0) (BFS 12): behaviour cloning ✓ 12, Decision Transformer ✓ 14 (+2), flow policy ✗ 24 (budget), CEM planner ✗ 24 (budget)
- (0, 6) -> (3, 2) (BFS 9): behaviour cloning ✓ 9, Decision Transformer ✓ 9, flow policy ✗ 18 (budget), CEM planner ✗ 18 (budget)
- (7, 7) -> (4, 0) (BFS 10): behaviour cloning ✓ 10, Decision Transformer ✓ 10, flow policy ✗ 20 (budget), CEM planner ✗ 20 (budget)
- (2, 7) -> (2, 0) (BFS 11): behaviour cloning ✓ 11, Decision Transformer ✓ 13 (+2), flow policy ✓ 21 (+10), CEM planner ✗ 22 (budget)
