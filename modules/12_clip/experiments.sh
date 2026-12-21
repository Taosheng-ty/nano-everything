#!/bin/bash
# The reference runs of Module 12 (modules/12_clip/README.md §5) on one GPU: about 1.5 GPU-hours
# on one H200 when the two lanes below run side by side (they share the GPU; the small-batch
# runs are launch-bound and the large-batch runs are compute-bound, so they overlap well).
# Pick the GPU with CUDA_VISIBLE_DEVICES. Every run sees the same 32 epochs of COCO pairs
# (3.79M pairs) at the same learning rate; only the batch size / objective / init change.
# Outputs: data/clip/runs/<run_name>/{metrics.jsonl,final.pt,eval.json}.
#
#   bash modules/12_clip/experiments.sh            # both lanes
#   bash modules/12_clip/experiments.sh A          # only lane A (or B)
set -euo pipefail
cd "$(dirname "$0")/../.."
T="python -m nano_everything.clip.train"
VLM="${NANO_DATA:-data}/vlm/ckpt/final.pt"
EPOCHS=32

run() {  # run <name> <train flags...>: train, then the full 5k-image eval into the run directory
  local name=$1; shift
  $T train --out "$name" --epochs $EPOCHS "$@" > "${NANO_DATA:-data}/clip/runs/$name.log" 2>&1
  $T eval --ckpt "${NANO_DATA:-data}/clip/runs/$name/final.pt" >> "${NANO_DATA:-data}/clip/runs/$name.log" 2>&1
}

lane_a() {  # small batches: many steps, launch-bound
  run clip_b128     --loss clip   --batch 128
  run siglip_b128   --loss siglip --batch 128
}
lane_b() {  # the rest
  run clip_b2048    --loss clip   --batch 2048
  run clip_b512     --loss clip   --batch 512
  run siglip_b512   --loss siglip --batch 512
  run siglip_b2048  --loss siglip --batch 2048
  run clip_b512_vitinit --loss clip --batch 512 --init-vit "$VLM"
}

mkdir -p "${NANO_DATA:-data}/clip/runs"
case "${1:-both}" in
  A) lane_a ;;
  B) lane_b ;;
  *) lane_a & lane_b & wait ;;
esac
echo CLIP_EXPERIMENTS_DONE
