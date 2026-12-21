"""Build the 64x64 COCO caption dataset for the image-generation tutorial.

Reads the raw COCO 2017 JPEGs + caption annotations (the download made by Module 2,
``data/vlm/raw``, used read-only), center-crops to a
square, resizes to ``--size`` with a box filter, tokenizes every caption with the
TinyStories 10k BPE tokenizer, and writes:

    <out>/{split}_images.npy        (N, size, size, 3) uint8
    <out>/{split}_cap_ids.npy       int16, all caption token ids concatenated
    <out>/{split}_cap_offsets.npy   int64 (M+1,), caption m = ids[off[m]:off[m+1]]
    <out>/{split}_cap_img.npy       int32 (M,), image index of caption m
    <out>/{split}_meta.json         file names + raw captions, for sample sheets

Usage:
    python -m nano_everything.imggen.prepare --size 64        # writes data/imggen/coco64
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

from nano_everything.core.paths import TOKENIZER_MERGES, TOKENIZER_VOCAB, data_dir, require_file

RAW = data_dir("vlm") / "raw"                      # the COCO 2017 download made by Module 2 (read-only here)
VOCAB, MERGES = str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES)


def _load_square(args: tuple[str, int]) -> np.ndarray:
    path, size = args
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        return np.zeros((size, size, 3), dtype=np.uint8)
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.BOX)
    return np.asarray(im, dtype=np.uint8)


def prepare_split(split: str, out: str, size: int, limit: int | None, workers: int) -> None:
    from nano_everything.core.modules import Tokenizer

    ann = json.load(open(f"{RAW}/annotations/captions_{split}2017.json"))
    images = sorted(ann["images"], key=lambda r: r["id"])
    if limit:
        images = images[:limit]
    id_to_idx = {r["id"]: i for i, r in enumerate(images)}
    caps_by_img: list[list[str]] = [[] for _ in images]
    for a in ann["annotations"]:
        i = id_to_idx.get(a["image_id"])
        if i is not None:
            caps_by_img[i].append(a["caption"].strip())

    t0 = time.time()
    paths = [(f"{RAW}/{split}2017/{r['file_name']}", size) for r in images]
    with Pool(workers) as pool:
        arr = np.stack(pool.map(_load_square, paths, chunksize=64))
    print(f"[{split}] decoded {len(arr)} images at {size}px in {time.time() - t0:.0f}s", flush=True)

    tok = Tokenizer.from_files(VOCAB, MERGES, special_tokens=["<|endoftext|>"])
    ids, offsets, cap_img, raw = [], [0], [], []
    for i, caps in enumerate(caps_by_img):
        for c in caps:
            enc = tok.encode(c)
            ids.extend(enc)
            offsets.append(len(ids))
            cap_img.append(i)
            raw.append(c)
    print(f"[{split}] tokenized {len(cap_img)} captions, mean len {len(ids) / max(1, len(cap_img)):.1f}", flush=True)

    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/{split}_images.npy", arr)
    np.save(f"{out}/{split}_cap_ids.npy", np.asarray(ids, dtype=np.int16))
    np.save(f"{out}/{split}_cap_offsets.npy", np.asarray(offsets, dtype=np.int64))
    np.save(f"{out}/{split}_cap_img.npy", np.asarray(cap_img, dtype=np.int32))
    json.dump({"files": [r["file_name"] for r in images], "captions": raw, "cap_img": cap_img, "size": size},
              open(f"{out}/{split}_meta.json", "w"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out", default=str(data_dir("imggen") / "coco64"), help="output directory")
    ap.add_argument("--size", type=int, default=64, help="square side in pixels")
    ap.add_argument("--train-limit", type=int, default=None, help="use only the first N train images (smoke tests)")
    ap.add_argument("--workers", type=int, default=48, help="decoder processes")
    a = ap.parse_args()
    require_file(RAW / "annotations" / "captions_val2017.json", "COCO 2017 (images + captions)",
                 "run Module 2's download (modules/02_vlm/README.md, Training) so that $NANO_DATA/vlm/raw holds "
                 "train2017/, val2017/, annotations/")
    prepare_split("val", a.out, a.size, None, a.workers)
    prepare_split("train", a.out, a.size, a.train_limit, a.workers)
    json.dump({"size": a.size}, open(f"{a.out}/info.json", "w"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
