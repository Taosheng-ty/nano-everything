#!/bin/bash
# The eight reference runs of Module 9 (modules/09_moe/README.md §7), back to back on one GPU
# (about two hours on one H200). Pick the GPU with CUDA_VISIBLE_DEVICES. Outputs land in
# data/moe/runs/<run_name>/ (or $NANO_DATA/moe/runs/...); the tokenized TinyStories ids are
# read from data/dlm/ and the dense checkpoint for upcycling from data/base/ckpt/tinystories.pt.
set -euo pipefail
cd "$(dirname "$0")/../.."
T="python -m nano_everything.moe.train"
DENSE="${NANO_DATA:-data}/base/ckpt/tinystories.pt"

# equal-steps comparison: dense vs active-matched vs total-matched vs DeepSeekMoE (5k steps each)
$T --run_name dense_5k        --arch dense --max_steps 5000
$T --run_name moe_active_5k   --arch moe --num_experts 8 --top_k 2 --d_ff_expert 672 --max_steps 5000
$T --run_name moe_total_5k    --arch moe --num_experts 8 --top_k 2 --d_ff_expert 168 --max_steps 5000
$T --run_name moe_deepseek_5k --arch moe --num_experts 8 --top_k 2 --d_ff_expert 336 --num_shared 1 --d_ff_shared 672 --max_steps 5000

# load balancing: aux loss (moe_active_5k above) vs none vs aux-free bias controller
$T --run_name moe_noaux_5k    --arch moe --num_experts 8 --top_k 2 --d_ff_expert 672 --aux_loss_coef 0 --max_steps 5000
$T --run_name moe_auxfree_5k  --arch moe --num_experts 8 --top_k 2 --d_ff_expert 672 --aux_loss_coef 0 --bias_update_rate 0.001 --max_steps 5000

# upcycling vs continued dense training, 2k steps from the 20k-step dense checkpoint
$T --run_name dense_cont_2k   --arch dense --max_steps 2000 --warmup_steps 100 --max_lr 3e-4 --min_lr 3e-5 --init_from_dense "$DENSE"
$T --run_name upcycled_2k     --arch moe --num_experts 8 --top_k 2 --d_ff_expert 1344 --max_steps 2000 --warmup_steps 100 --max_lr 3e-4 --min_lr 3e-5 --init_from_dense "$DENSE" --upcycle_mode copy
echo MOE_EXPERIMENTS_DONE
