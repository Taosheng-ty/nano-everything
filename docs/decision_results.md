# Decision models on BlockWorld — reference run

Config: 3000 episodes x 16 steps, expert_prob 0.5, 100 held-out pairs (mean BFS length 6.3), seed 0, device cuda, total 54.3 min. Optimizer steps per model: BC 3000, DT 4000, flow 5000, world model 4000 (the `--steps-*` flags; budgets are not equalised).

Success = goal reached within max(4, 2 x BFS length). Length ratio = steps / BFS over successes. With 100 pairs one success rate near 0.9 has a binomial standard error of about 0.03; the seed table below is the honest error bar.

| policy | data | success | length ratio |
|---|---|---|---|
| random | - | 0.02 | 1.12 |
| bfs_oracle | - | 1.00 | 1.00 |
| bc_chunk1 | mixed | 0.97 | 1.01 |
| bc_chunk4_openloop | mixed | 0.90 | 1.21 |
| bc_chunk4_closedloop | mixed | 0.99 | 1.01 |
| dt_rtg_bfs_x1.0 | mixed | 0.94 | 1.03 |
| dt_rtg_bfs_x1.5 | mixed | 0.99 | 1.34 |
| dt_rtg_bfs_x2.0 | mixed | 0.98 | 1.58 |
| dt_rtg_bfs_x3.0 | mixed | 0.51 | 1.40 |
| dt_rtg_const_-1 | mixed | 0.75 | 1.08 |
| dt_rtg_const_-12 | mixed | 0.82 | 1.35 |
| dt_rtg_const_-4 | mixed | 0.85 | 1.07 |
| flow_mixed_chunk4_closedloop_steps16 | mixed | 0.52 | 1.52 |
| flow_mixed_chunk4_closedloop_steps1 | mixed | 0.74 | 1.13 |
| demo_bc_chunk1 | clean demos | 0.97 | 1.00 |
| demo_bc_chunk4_openloop | clean demos | 0.97 | 1.16 |
| demo_bc_chunk4_closedloop | clean demos | 0.98 | 1.00 |
| demo_flow_chunk4_openloop_steps1 | clean demos | 0.81 | 1.24 |
| demo_flow_chunk4_openloop_steps4 | clean demos | 0.73 | 1.24 |
| demo_flow_chunk4_openloop_steps16 | clean demos | 0.77 | 1.24 |
| demo_flow_chunk4_closedloop_steps16 | clean demos | 0.90 | 1.10 |
| cem_fallback_wm_h10 | random+expert transitions | 0.70 | 1.11 |
| cem_fallback_wm_h10_exec3 | random+expert transitions | 0.70 | 1.11 |
| cem_fallback_wm_h4 | random+expert transitions | 0.36 | 1.00 |
| cem_jepa_wm_h10 | JEPA | 0.56 | 1.09 |
| cem_jepa_wm_h4 | JEPA | 0.33 | 1.02 |
| cem_oracle_coords_h10 | oracle dynamics | 1.00 | 1.00 |
| cem_oracle_coords_h4 | oracle dynamics | 0.98 | 1.01 |
| cem_oracle_mds_h10 | oracle dynamics | 1.00 | 1.00 |

Wasted-step fraction inside open-loop chunks (clean demos): bc_chunk4 0.14, flow_chunk4_steps16 0.26

## Across training seeds (mean ± std of the success rate)

Seeds [0, 1, 2]: same held-out pairs, a different environment/data seed and model initialisation each (`--main-only --seed N`). Sample std over the runs (ddof = 1); differences inside about one std are noise.

| policy | data | success (mean ± std) | per seed |
|---|---|---|---|
| bc_chunk1 | mixed | 0.97 ± 0.01 | 0.97 / 0.98 / 0.97 |
| bc_chunk4_openloop | mixed | 0.91 ± 0.02 | 0.90 / 0.93 / 0.90 |
| bc_chunk4_closedloop | mixed | 0.98 ± 0.01 | 0.99 / 0.98 / 0.98 |
| dt_rtg_bfs_x1.0 | mixed | 0.96 ± 0.03 | 0.94 / 0.96 / 0.99 |
| dt_rtg_bfs_x1.5 | mixed | 0.99 ± 0.01 | 0.99 / 0.99 / 1.00 |
| dt_rtg_bfs_x2.0 | mixed | 0.97 ± 0.01 | 0.98 / 0.96 / 0.96 |
| dt_rtg_const_-1 | mixed | 0.66 ± 0.10 | 0.75 / 0.55 / 0.69 |
| flow_mixed_chunk4_closedloop_steps16 | mixed | 0.56 ± 0.04 | 0.52 / 0.58 / 0.59 |
| flow_mixed_chunk4_closedloop_steps1 | mixed | 0.84 ± 0.09 | 0.74 / 0.90 / 0.89 |
| demo_bc_chunk1 | clean demos | 0.99 ± 0.02 | 0.97 / 1.00 / 0.99 |
| demo_bc_chunk4_openloop | clean demos | 0.96 ± 0.01 | 0.97 / 0.96 / 0.96 |
| demo_bc_chunk4_closedloop | clean demos | 0.97 ± 0.01 | 0.98 / 0.97 / 0.97 |
| demo_flow_chunk4_openloop_steps16 | clean demos | 0.81 ± 0.03 | 0.77 / 0.83 / 0.83 |
| demo_flow_chunk4_closedloop_steps16 | clean demos | 0.92 ± 0.02 | 0.90 / 0.91 / 0.94 |

## Is the latent plannable? (`latent_probe`)

| world model | Spearman(latent dist, BFS dist) | one-step nearest-neighbour acc |
|---|---|---|
| fallback_wm | +0.28 | 1.00 |
| oracle_mds | +0.98 | 1.00 |
| oracle_coords | +0.96 | 1.00 |
| oracle_onehot | +0.23 | 1.00 |
| jepa_wm | +0.17 | 0.99 |

## BC vs DT as the behaviour policy gets worse

Both are trained on the *same* hindsight-relabeled segments, so even `expert_prob = 0` (pure random walks) yields goal-reaching data (this is GCSL). Compare the BC column with the two DT columns row by row; the handout's §4 Notice reads this table.

| expert_prob | BC | DT target=BFS | DT target=2xBFS |
|---|---|---|---|
| 0.0 | 0.76 | 0.88 | 0.89 |
| 0.25 | 0.90 | 0.94 | 0.97 |
| 0.5 | 0.97 | 0.95 | 0.96 |

![](decision_results/behaviour_quality.png)

## Data efficiency

Every model in a row gets the same number of optimizer steps, `max(300, min(3000, 3 x segments))` (1200 steps at n = 100, 3000 from n = 300 up), so the curve compares the three at equal data *and* equal compute, unlike the main table (DT 4000, flow 5000 steps). The n=3000 flow point and `demo_flow_chunk4_closedloop_steps16` above are therefore the same data with 3000 vs 5000 steps; see the seed table for how much such rows move.

| episodes | transitions | BC (mixed) | DT (mixed) | flow (demos) |
|---|---|---|---|---|
| 100 | 1981 | 0.39 | 0.16 | 0.68 |
| 300 | 5800 | 0.62 | 0.61 | 0.90 |
| 1000 | 18942 | 0.90 | 0.78 | 0.92 |
| 3000 | 56577 | 0.97 | 0.98 | 0.77 |

![](decision_results/data_efficiency.png)

## Figures

![](decision_results/success.png)

![](decision_results/dt_target_return.png)

## Training time (s)

| model | seconds |
|---|---|
| data | 3 |
| bc1 | 14 |
| bc4 | 12 |
| dt | 83 |
| flow_mixed | 24 |
| bc_demo | 26 |
| flow_demo | 24 |
| wm | 24 |
