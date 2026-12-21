#!/usr/bin/env bash
# The reference runs of Module 18, back to back on one GPU (about 2.5 GPU-hours on an H200).
#
#   export NANO_DATA=...; pick a GPU with CUDA_VISIBLE_DEVICES; bash modules/18_specdec/experiments.sh
#
# Produces data/specdec/target_{train,valid}_ids.npy (continuations sampled from the frozen target),
# one run directory per drafter under data/specdec/runs/<run>/ (metrics.jsonl, final.json, final.pt),
# and copies the model-only checkpoints to data/specdec/ckpt/<name>.pt, where `play`, `bench`, the
# released-checkpoint tests and make_showcase.py look for them.
set -euo pipefail
PY="${PY:-python}"
T="$PY -m nano_everything.specdec.train"
STEPS="${SPECDEC_STEPS:-8000}"
ROOT="${NANO_DATA:-data}"

[ -f "$ROOT/specdec/target_train_ids.npy" ] || $T gen-data

run() {  # run <name> <train args...>
  local name="$1"; shift
  if [ ! -f "$ROOT/specdec/runs/$name/final.pt" ]; then
    $T train --run_name "$name" "$@"
  fi
  mkdir -p "$ROOT/specdec/ckpt"
  cp "$ROOT/specdec/runs/$name/final.pt" "$ROOT/specdec/ckpt/$name.pt"
}

run draft_lm       --method draft_lm --max_steps 3000 --gamma 4
run medusa         --method medusa   --max_steps "$STEPS"
run eagle          --method eagle    --max_steps "$STEPS" --gamma 4
run dflash         --method dflash   --max_steps "$STEPS" --block 16 --gamma_w 7
run dflash_b8      --method dflash   --max_steps "$STEPS" --block 8  --gamma_w 4
run dflash_b4      --method dflash   --max_steps "$STEPS" --block 4  --gamma_w 2
run dflash_tokens  --method dflash   --max_steps "$STEPS" --block 16 --gamma_w 7 --ctx_source tokens
run dflash_nodecay --method dflash   --max_steps "$STEPS" --block 16 --gamma_w 0

$T bench --out modules/18_specdec/results/bench_cuda.json
$T --device cpu bench --n_prompts 8 --n_new 64 --out modules/18_specdec/results/bench_cpu.json
