# MoE tutorial: experimental results

All runs: TinyStories, 10k BPE, context 256, batch 64, cosine LR 1e-3 → 1e-4 (continued runs 3e-4 → 3e-5), AdamW wd 0.01, seed 42, one H200 **shared with two other training jobs**, so wall-clock and tok/s are indicative only. Final validation loss uses 100 fixed seeded batches (6.4M tokens), identical for every run. The dense 20k-step base-model checkpoint scores 1.3477 on the same protocol.

## Results table

| run | total params | active params | final val loss (fixed 100 batches) | train time (min) | tok/s (shared GPU) |
|---|---|---|---|---|---|
| dense (d_ff 1344) | 22.7M | 22.7M | 1.5382 | 19.4 | 70k |
| MoE 8x672 top-2 (active-matched) | 47.5M | 22.7M | 1.4912 | 28.1 | 49k |
| MoE 8x168 top-2 (total-matched) | 22.7M | 16.5M | 1.6002 | 20.0 | 68k |
| DeepSeekMoE 8x336 top-2 + 1 shared 672 | 35.1M | 22.7M | 1.5310 | 20.1 | 68k |
| MoE 8x672, no aux loss | 47.5M | 22.7M | 1.5004 | 31.6 | 43k |
| MoE 8x672, aux-free bias (γ=0.001, no aux loss) | 47.5M | 22.7M | 1.4926 | 28.0 | 49k |
| dense, +2k steps from 20k ckpt | 22.7M | 22.7M | 1.3455 | 6.6 | 83k |
| upcycled 8x1344 top-2, +2k steps | 80.5M | 31.0M | 1.3420 | 9.4 | 58k |

## Curves

![](moe_results/val_loss_vs_steps.png)

![](moe_results/val_loss_vs_time.png)

## Load balancing

![](moe_results/balance_val_loss.png)

![](moe_results/utilization_over_training.png)

![](moe_results/final_utilization.png)

## Upcycling

![](moe_results/upcycling.png)

## Specialization probe

Top-1 routing at layer 0 of `moe_active_5k` over 81,920 validation tokens.

| expert | share | space-word | word-piece | punct | most over-represented tokens (lift ≥ 3, count ≥ 20) |
|---|---|---|---|---|---|
| 0 | 0.14 | 0.92 | 0.02 | 0.04 | ' tall', ' brave', ' From', ' didn', ' one', ' So', ' water', ' hug' |
| 1 | 0.14 | 0.54 | 0.02 | 0.27 | ' talk', ' where', ' anymore', ' walked', ' laughed', ' put', ' of', ' we' |
| 2 | 0.16 | 0.51 | 0.06 | 0.43 | ' explore', ' cars', ' night', 'Look', ' soft', ' everyone', ' even', ' by' |
| 3 | 0.05 | 0.85 | 0.04 | 0.10 | ' opened', ' boot', ' forgot', ' ground', ' come', ' Then', ' sorry', ' look' |
| 4 | 0.14 | 0.95 | 0.04 | 0.01 | ' bottle', ' Mommy', ' mommy', ' also', ' when', ' to', 'A', ' Mark' |
| 5 | 0.14 | 0.93 | 0.05 | 0.02 | ' only', ' tail', ' door', ' gave', ' got', ' asked', ' together', ' nest' |
| 6 | 0.14 | 0.93 | 0.03 | 0.05 | ' needed', ' surprise', 'He', ' swan', ' Jane', ' running', ' worked', ' pond' |
| 7 | 0.09 | 0.62 | 0.01 | 0.36 | ' His', ' moral', ' think', ' couldn', ' hat', ' family', ' ever', ' still' |

## Throughput microbenchmark (idle H200, batch 64 × 256, fp32, 20 training steps / 50 eval forwards)

| model | train tok/s (fwd+bwd+step) | eval fwd tok/s |
|---|---|---|
| dense d_ff 1344 | 213k | 673k |
| MoE 8x672 top-2, sorted dispatch | 169k | 521k |
| MoE 8x672 top-2, naive loop | 165k | 472k |
| MoE 8x168 top-2, sorted | 191k | 529k |
| DeepSeekMoE 8x336 + 1x672, sorted | 162k | 477k |

Sorted dispatch beats the naive loop by 10% at eval and only 2% in training at this size:
both still launch 8 expert matmuls per layer in Python. A grouped GEMM (MegaBlocks,
vLLM `fused_moe`) is what closes the remaining gap to dense.

## Caveats

- Training wall-clock and tok/s in the results table were measured on a GPU shared with
  one or two other training jobs (and the chains moved from GPU 5 to GPU 4 midway); use
  the microbenchmark above for throughput comparisons.
- Single seed (42) per configuration. Differences under ~0.01 nats (upcycling vs
  continued dense, aux vs aux-free) are within what seed variance could explain.
- 5k steps is a quarter of the base model's 20k-step recipe, chosen to keep the whole
  study under two GPU-hours.
