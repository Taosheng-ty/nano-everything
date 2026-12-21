"""Download and tokenize TinyStories for the text-based modules (dlm, moe, vlm text-replay).

    python -m nano_everything.core.prepare_tinystories                 # full set, ~540M train tokens
    python -m nano_everything.core.prepare_tinystories --max-docs 50000  # quick subset for a smoke run

Writes ``$NANO_DATA/dlm/tinystories_{train,valid}_ids.npy`` (uint16, one stream, documents
separated by ``<|endoftext|>`` = id 256) using the shipped 10k BPE tokenizer in ``results/``.
The raw text (TinyStoriesV2-GPT4, ~2.2 GB) is cached under ``$NANO_DATA/dlm/raw/``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from multiprocessing import Pool

import numpy as np

from nano_everything.core.modules import Tokenizer
from nano_everything.core.paths import TOKENIZER_MERGES, TOKENIZER_VOCAB, data_dir

HF_BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "valid": "TinyStoriesV2-GPT4-valid.txt"}
EOT = "<|endoftext|>"

_tok: Tokenizer | None = None


def _init_worker() -> None:
    global _tok
    _tok = Tokenizer.from_files(str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES), [EOT])


def _encode_chunk(text: str) -> np.ndarray:
    assert _tok is not None
    return np.asarray(_tok.encode(text), dtype=np.uint16)


def download(split: str, raw_dir: str) -> str:
    os.makedirs(raw_dir, exist_ok=True)
    path = os.path.join(raw_dir, FILES[split])
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    url = HF_BASE + FILES[split]
    print(f"downloading {url}\n  -> {path}")
    tmp = path + ".part"

    def hook(blocks: int, bs: int, total: int) -> None:
        if total > 0 and blocks % 2000 == 0:
            print(f"\r  {blocks * bs / 1e6:8.0f} / {total / 1e6:.0f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    os.replace(tmp, path)
    print()
    return path


def tokenize_file(path: str, out_path: str, workers: int, max_docs: int | None, docs_per_chunk: int = 2000) -> None:
    t0 = time.time()
    with open(path, encoding="utf-8") as f:
        text = f.read()
    docs = text.split(EOT)
    if docs and not docs[-1].strip():
        docs.pop()
    if max_docs is not None:
        docs = docs[:max_docs]
    # Every document is followed by <|endoftext|>, exactly as in the original stream.
    chunks = ["".join(d + EOT for d in docs[i:i + docs_per_chunk]) for i in range(0, len(docs), docs_per_chunk)]
    print(f"{os.path.basename(path)}: {len(docs):,} documents, {len(chunks)} chunks, {workers} workers")
    with Pool(workers, initializer=_init_worker) as pool:
        parts = []
        for i, arr in enumerate(pool.imap(_encode_chunk, chunks, chunksize=1)):
            parts.append(arr)
            if (i + 1) % 20 == 0 or i + 1 == len(chunks):
                done = sum(len(p) for p in parts)
                print(f"\r  {i + 1}/{len(chunks)} chunks, {done / 1e6:.1f}M tokens, {time.time() - t0:.0f}s", end="", flush=True)
    print()
    ids = np.concatenate(parts)
    np.save(out_path, ids)
    print(f"  saved {out_path}: {ids.shape[0]:,} tokens ({ids.nbytes / 1e6:.0f} MB)")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-docs", type=int, default=None, help="tokenize only the first N documents of each split (smoke runs)")
    p.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1), help="tokenizer processes")
    p.add_argument("--splits", nargs="+", default=["valid", "train"], choices=list(FILES), help="which splits to build")
    p.add_argument("--force", action="store_true", help="rebuild even if the .npy already exists")
    args = p.parse_args(argv)

    for f in (TOKENIZER_VOCAB, TOKENIZER_MERGES):
        if not f.exists():
            sys.exit(f"missing tokenizer file {f} (ships with the repo under results/)")
    out_dir = data_dir("dlm")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = str(out_dir / "raw")
    for split in args.splits:
        out_path = str(out_dir / f"tinystories_{split}_ids.npy")
        if os.path.exists(out_path) and not args.force:
            print(f"{out_path} exists; skipping (use --force to rebuild)")
            continue
        tokenize_file(download(split, raw_dir), out_path, args.workers, args.max_docs)

    # Sanity: decode the start of the validation stream.
    val = out_dir / "tinystories_valid_ids.npy"
    if val.exists():
        ids = np.load(val, mmap_mode="r")
        tok = Tokenizer.from_files(str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES), [EOT])
        print("first 40 tokens of valid decode to:", repr(tok.decode(ids[:40].tolist())))


if __name__ == "__main__":
    main()
