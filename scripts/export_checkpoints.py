"""Strip training state from checkpoints and write model-only files for release.

    NANO_DATA=/path/to/data python scripts/export_checkpoints.py --out /tmp/release

Reads every `$NANO_DATA/<track>/ckpt/*.pt`, keeps only what `play` needs (model weights
plus any small config dict the checkpoint carries), drops optimizer / scheduler / RNG state,
and writes `<out>/<track>__<name>.pt` plus a MANIFEST.txt with sizes and sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

import torch

DROP = {"optimizer", "optimizer_state_dict", "opt", "scheduler", "scaler", "rng", "rng_state", "torch_rng", "cuda_rng"}


def slim(obj):
    if isinstance(obj, dict) and any(k in obj for k in ("model", "model_state_dict", "state_dict", "ema")):
        return {k: v for k, v in obj.items() if k not in DROP}
    return obj  # a bare state_dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(os.environ.get("NANO_DATA", "data"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for src in sorted(root.glob("*/ckpt/*.pt")):
        track = src.parents[1].name
        dst = out / f"{track}__{src.name}"
        obj = torch.load(src, map_location="cpu", weights_only=False)
        torch.save(slim(obj), dst)
        h = hashlib.sha256(dst.read_bytes()).hexdigest()[:16]
        mb_in, mb_out = src.stat().st_size / 2**20, dst.stat().st_size / 2**20
        lines.append(f"{dst.name:40s} {mb_in:7.1f} MB -> {mb_out:7.1f} MB  sha256:{h}")
        print(lines[-1])
    # sidecar files some play tools read next to the weights (e.g. the diffusion LM's config.json)
    for src in sorted(root.glob("*/ckpt/*.json")):
        track = src.parents[1].name
        dst = out / f"{track}__{src.name}"
        shutil.copyfile(src, dst)
        lines.append(f"{dst.name:40s} {src.stat().st_size / 2**10:7.1f} KB (sidecar)")
        print(lines[-1])
    (out / "MANIFEST.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
