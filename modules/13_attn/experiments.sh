#!/bin/bash
# The reference runs of Module 13 (modules/13_attn/README.md §6), back to back on one GPU
# (about 1.6 hours on one H200). Pick the GPU with CUDA_VISIBLE_DEVICES. Outputs land in
# data/attn/runs/<run_name>/ (or $NANO_DATA/attn/runs/...); the tokenized TinyStories ids are
# read from data/dlm/ and the base MHA checkpoint for the GQA conversion from
# data/base/ckpt/tinystories.pt. The final model of each matched run is copied to
# data/attn/ckpt/<variant>.pt, where `play` and `compare` look by default.
set -euo pipefail
cd "$(dirname "$0")/../.."
T="python -m nano_everything.attn.train train"
ROOT="${NANO_DATA:-data}"
STEPS="${ATTN_STEPS:-10000}"
mkdir -p "$ROOT/attn/ckpt"

# matched-budget runs: same data, tokens, LR schedule and non-mixer parameters; only layer.attn differs
for v in mha gqa mla swa gdn hybrid; do
  $T --variant $v --run_name $v --max_steps "$STEPS"
  cp "$ROOT/attn/runs/$v/final.pt" "$ROOT/attn/ckpt/$v.pt"
done

# MHA → GQA conversion (Ainslie et al.): mean-pool the base checkpoint's KV heads, uptrain 1k steps
$T --variant gqa --run_name gqa_uptrain --init_from_mha "$ROOT/base/ckpt/tinystories.pt" \
   --max_steps 1000 --warmup_steps 50 --max_lr 3e-4 --min_lr 3e-5
# control: the base MHA model continued for the same 1k steps
$T --variant mha --run_name mha_cont --init_from_mha "$ROOT/base/ckpt/tinystories.pt" \
   --max_steps 1000 --warmup_steps 50 --max_lr 3e-4 --min_lr 3e-5

# decode-speed table for the handout
python -m nano_everything.attn.train bench --variants mha,gqa,mla,swa,gdn,hybrid --out "$ROOT/attn/runs/bench.json"
echo ATTN_EXPERIMENTS_DONE
