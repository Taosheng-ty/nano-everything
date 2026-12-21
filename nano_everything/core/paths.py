"""One place for every on-disk location the tutorials use.

Everything lives under a single data root so the repository is portable:

    $NANO_DATA/<track>/            raw + prepared data for a track   (data_dir("vlm"))
    $NANO_DATA/<track>/runs/<run>  training runs you launch          (run_dir("vlm", "main"))
    $NANO_DATA/<track>/ckpt/       released / final checkpoints       (ckpt_path("vlm", "final.pt"))

`NANO_DATA` defaults to `./data` (relative to the current working directory, which is
the repo root in every command in the handouts). Point it at a fast local disk when
you have one, e.g. `export NANO_DATA=/mnt/nvme/$USER/data`.

The base-model artifacts that ship with the repo (BPE tokenizer) live under `results/`
and are addressed relative to the repo root via `REPO_ROOT`.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("NANO_DATA", "data"))

TOKENIZER_VOCAB = REPO_ROOT / "results" / "tinystories_bpe_10k_vocab.pkl"
TOKENIZER_MERGES = REPO_ROOT / "results" / "tinystories_bpe_10k_merges.pkl"


def data_dir(track: str) -> Path:
    """`$NANO_DATA/<track>`. Not created: importing a module must not touch the disk;
    `prepare`/`train` commands call `.mkdir(parents=True, exist_ok=True)` on what they write."""
    return DATA_ROOT / track


def run_dir(track: str, run: str) -> Path:
    """`$NANO_DATA/<track>/runs/<run>`, created (training writes here)."""
    p = DATA_ROOT / track / "runs" / run
    p.mkdir(parents=True, exist_ok=True)
    return p


def ckpt_path(track: str, name: str) -> Path:
    """`$NANO_DATA/<track>/ckpt/<name>` — where `scripts/download_checkpoints.sh` puts
    released weights and where the `play` tools look by default. Not created."""
    return DATA_ROOT / track / "ckpt" / name


def require_ckpt(track: str, name: str, path: str | os.PathLike | None = None) -> Path:
    """Resolve a checkpoint path (default `ckpt_path(track, name)`) and exit with a one-line
    hint instead of a traceback when it is missing. Every `play` entry point calls this
    before building a model."""
    p = Path(path) if path is not None else ckpt_path(track, name)
    if not p.exists():
        if track == "base":
            how = "  (the base TinyStories LM; its training recipe is in the README's base-model section)"
        else:
            how = f"  or train your own: see the Training section of docs/{track}_tutorial.md"
        raise SystemExit(
            f"checkpoint not found: {p}\n"
            f"  released weights:  bash scripts/download_checkpoints.sh {track}\n"
            f"{how}\n"
            f"  (data root is $NANO_DATA, currently {DATA_ROOT.resolve()})"
        )
    return p


def require_file(p: str | os.PathLike, what: str, how: str) -> Path:
    """Exit with `what` + `how` (e.g. 'MNIST', 'python -m ... video_train prepare') if missing."""
    p = Path(p)
    if not p.exists():
        raise SystemExit(f"{what} not found at {p}\n  get it with: {how}")
    return p


def set_threads(n: int = 8) -> None:
    """Cap CPU threads for the play/eval scripts: on a 96-core host, PyTorch's default of one
    thread per core makes model construction 10x slower than with 8 threads."""
    import torch
    torch.set_num_threads(max(1, min(n, os.cpu_count() or n)))
