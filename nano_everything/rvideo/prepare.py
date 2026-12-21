"""Download + decode UCF-101 once into memory-mapped uint8 tensors for Module 17.

    python -m nano_everything.rvideo.prepare download      # 7 GB zip from the Hugging Face mirror → data/rvideo/raw/
    python -m nano_everything.rvideo.prepare decode        # → data/rvideo/{train,test}_video.npy (N, 33, 3, 64, 64) uint8
    python -m nano_everything.rvideo.prepare stats         # clip counts per split / class

Source: UCF-101 (Soomro, Zamir, Shah, CRCV-TR-12-01, 2012), https://www.crcv.ucf.edu/data/UCF101.php,
mirrored as a zip at https://huggingface.co/datasets/quchenyuan/UCF101-ZIP (videos unaltered). The
official split 1 lists (``ucfTrainTestlist/{trainlist01,testlist01}.txt``) decide train / test, so
clips of the same source group (``gXX``) never straddle the split.

Every video is decoded with PyAV, resampled to 8 fps (nearest frame), centre-cropped to a square and
resized to 64x64; each 33-frame window (4.1 s) becomes one clip. Short videos (< 33 frames at 8 fps)
yield nothing and are counted. Train windows hop by 16 frames (half overlap), test windows by 33. Decoding happens exactly once; training reads the ``.npy`` memory-maps.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np

from nano_everything.rvideo import reference as R
from nano_everything.core.paths import data_dir, require_file

ROOT = data_dir("rvideo")
RAW = ROOT / "raw"
HF = "https://huggingface.co/datasets/quchenyuan/UCF101-ZIP/resolve/main/"
FILES = ("UCF-101.zip", "UCF101TrainTestSplits-RecognitionTask.zip")


def download(args):
    import urllib.request
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dst = RAW / name
        if dst.exists():
            print(f"  {dst} exists")
            continue
        print(f"  downloading {HF + name} → {dst}")
        urllib.request.urlretrieve(HF + name, dst)
    for name in FILES:
        print(f"  extracting {name}")
        zipfile.ZipFile(RAW / name).extractall(RAW)


def split_lists() -> tuple[set[str], set[str]]:
    d = RAW / "ucfTrainTestlist"
    require_file(d / "trainlist01.txt", "UCF-101 split lists", "python -m nano_everything.rvideo.prepare download")
    train = {ln.split()[0].split("/")[-1] for ln in (d / "trainlist01.txt").read_text().split("\n") if ln.strip()}
    test = {ln.split()[0].split("/")[-1] for ln in (d / "testlist01.txt").read_text().split("\n") if ln.strip()}
    return train, test


def decode_one(job: tuple[str, int]) -> tuple[str, np.ndarray | None, int, float]:
    """``(path, window_stride)`` → ``(name, clips (W, 33, 3, 64, 64) uint8 | None, num_source_frames, fps)``."""
    path, stride = job
    import av
    import torch
    torch.set_num_threads(1)
    try:
        with av.open(path) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.guessed_rate or 25)
            frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
    except Exception:  # a handful of UCF files have broken trailers; report and skip
        return os.path.basename(path), None, -1, 0.0
    if not frames:
        return os.path.basename(path), None, 0, fps
    idx = R.resample_indices(len(frames), fps, R.FPS)
    wins = R.windows(len(idx), R.FRAMES, stride)
    if not wins:
        return os.path.basename(path), None, len(frames), fps
    arr = np.stack(frames)                                                  # (N, H, W, 3)
    clips = [R.center_crop_resize(arr[idx[s:e]], R.SIZE).numpy() for s, e in wins]
    return os.path.basename(path), np.stack(clips), len(frames), fps


def decode(args):
    src = RAW / "UCF-101"
    require_file(src, "UCF-101 videos", "python -m nano_everything.rvideo.prepare download")
    train_names, test_names = split_lists()
    videos = sorted(src.glob("*/*.avi"))
    if args.limit:
        videos = videos[: args.limit]
    print(f"{len(videos)} videos, {args.workers} workers, train window stride {args.train_stride}")
    jobs = [(str(p), args.train_stride if p.name in train_names else R.FRAMES) for p in videos]
    out = {"train": ([], [], []), "test": ([], [], [])}                     # clips, labels, meta
    skipped, short, broken = [], 0, 0
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, (name, clips, n_src, fps) in enumerate(pool.imap(decode_one, jobs, chunksize=4)):
            cls = videos[i].parent.name            # folder name; file names spell a few classes differently
            split = "train" if name in train_names else "test" if name in test_names else None
            if split is None:
                skipped.append(name)
                continue
            if clips is None:
                broken += n_src < 0
                short += n_src >= 0
                continue
            c, lab, m = out[split]
            for w in range(clips.shape[0]):
                c.append(clips[w])
                lab.append(R.CLASSES.index(cls))
                m.append({"video": name, "window": w, "class": cls, "src_frames": n_src, "src_fps": round(fps, 3)})
            if i % 500 == 0:
                print(f"  {i}/{len(videos)}  train {len(out['train'][0])} test {len(out['test'][0])} clips  "
                      f"{time.time() - t0:.0f}s", flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    for split, (c, lab, m) in out.items():
        arr = np.stack(c)
        np.save(ROOT / f"{split}_video.npy", arr)
        np.save(ROOT / f"{split}_labels.npy", np.asarray(lab, dtype=np.int64))
        (ROOT / f"{split}_meta.json").write_text(json.dumps(m))
        print(f"{split}: {arr.shape} uint8 → {ROOT / f'{split}_video.npy'} ({arr.nbytes / 2**30:.2f} GB)")
    (ROOT / "classes.json").write_text(json.dumps(R.CLASSES))
    info = {"videos": len(videos), "train_stride": args.train_stride, "too_short": short, "broken": broken, "not_in_split1": len(skipped),
            "train_clips": len(out["train"][0]), "test_clips": len(out["test"][0]), "frames": R.FRAMES, "fps": R.FPS,
            "size": R.SIZE, "seconds": round(time.time() - t0)}
    (ROOT / "prepare_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def stats(args):
    for split in ("train", "test"):
        labels = np.load(ROOT / f"{split}_labels.npy")
        counts = np.bincount(labels, minlength=len(R.CLASSES))
        print(f"{split}: {len(labels)} clips, per class min {counts.min()} ({R.CLASSES[counts.argmin()]}) "
              f"median {int(np.median(counts))} max {counts.max()} ({R.CLASSES[counts.argmax()]})")
    print(json.loads((ROOT / "prepare_info.json").read_text()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    de = sub.add_parser("decode")
    de.add_argument("--workers", type=int, default=max(4, min(32, (os.cpu_count() or 8) // 4)))
    de.add_argument("--limit", type=int, default=0, help="decode only the first N videos (smoke test)")
    de.add_argument("--train-stride", type=int, default=16, help="window hop (frames) for train videos; test uses 33")
    sub.add_parser("stats")
    args = ap.parse_args()
    {"download": download, "decode": decode, "stats": stats}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
