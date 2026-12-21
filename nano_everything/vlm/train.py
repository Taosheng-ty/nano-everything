#!/usr/bin/env python
"""Train and evaluate the tutorial VLM on COCO 2017 captions (modules/02_vlm/README.md §7).

Sub-commands:
  prep   decode + resize images once into a uint8 memmap, tokenize captions
  train  two-stage training (stage 1: ViT + merger, LM frozen; stage 2: everything)
  eval   greedy captions for held-out images, BLEU-1..4 against the 5 references, sample sheet

Typical (all paths default to the data root from nano_everything/core/paths.py, i.e. $NANO_DATA/vlm/...):
  python -m nano_everything.vlm.train prep                       # data/vlm/raw → data/vlm/coco224
  python -m nano_everything.vlm.train train --out main           # → data/vlm/runs/main/final.pt
  python -m nano_everything.vlm.train eval  --ckpt data/vlm/runs/main/final.pt --samples-md modules/02_vlm/samples.md
  python -m nano_everything.vlm.train text  --ckpt data/vlm/runs/main/final.pt   # text-only ppl + samples vs base LM
  python -m nano_everything.vlm.train play  --demo 5             # uses data/vlm/ckpt/final.pt

The VLM implementation is chosen with ``--impl reference|skeleton`` (default reference).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import sys
import threading
import time
from pathlib import Path
from queue import Queue

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nano_everything.core.modules import Tokenizer, lr_cosine_schedule  # noqa: E402
from nano_everything.core.paths import (  # noqa: E402
    TOKENIZER_MERGES, TOKENIZER_VOCAB, ckpt_path, data_dir, require_ckpt, require_file, run_dir, set_threads,
)

TS_LM_CONFIG = dict(vocab_size=10000, context_length=256, d_model=512, num_layers=4, num_heads=16, d_ff=1344, rope_theta=10000.0)
TS_VOCAB = str(TOKENIZER_VOCAB)
TS_MERGES = str(TOKENIZER_MERGES)
TS_CKPT = str(ckpt_path("base", "tinystories.pt"))      # the base TinyStories LM (d=512, 4 layers)
EOS = 256  # <|endoftext|> in the TinyStories tokenizer
DEFAULT_COCO = data_dir("vlm") / "raw"
DEFAULT_DATA = data_dir("vlm") / "coco224"
DEFAULT_CKPT = str(ckpt_path("vlm", "final.pt"))       # where `play` looks after a checkpoint download
DEFAULT_TEXT = data_dir("dlm") / "tinystories_train_ids.npy"   # Module 3's tokenized TinyStories (read-only)
DEFAULT_TEXT_VALID = data_dir("dlm") / "tinystories_valid_ids.npy"


def _impl(name: str):
    return importlib.import_module(f"nano_everything.vlm.{name}")


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


PREP_HINT = "python -m nano_everything.vlm.train prep   (see the Training section of modules/02_vlm/README.md)"


# --------------------------------------------------------------------------- #
# prep
# --------------------------------------------------------------------------- #


def _resize_center_crop(path: str, size: int) -> np.ndarray:
    from PIL import Image
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    return np.array(img.crop((left, top, left + size, top + size)), dtype=np.uint8)  # np.array: writable copy


def _prep_split(coco: Path, split: str, out: Path, size: int, max_images: int | None, tok: Tokenizer, workers: int) -> None:
    from multiprocessing import Pool
    ann = json.load(open(coco / "annotations" / f"captions_{split}2017.json"))
    images = sorted(ann["images"], key=lambda im: im["id"])
    if max_images:
        random.Random(0).shuffle(images)
        images = sorted(images[:max_images], key=lambda im: im["id"])
    id_to_idx = {im["id"]: i for i, im in enumerate(images)}
    caps: list[list[str]] = [[] for _ in images]
    for a in ann["annotations"]:
        if a["image_id"] in id_to_idx:
            caps[id_to_idx[a["image_id"]]].append(a["caption"].strip())
    n = len(images)
    print(f"[{split}] {n} images, {sum(map(len, caps))} captions → {out}", flush=True)
    paths = [str(coco / f"{split}2017" / im["file_name"]) for im in images]
    mm = np.lib.format.open_memmap(out / f"{split}_images.npy", mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    t0 = time.time()
    with Pool(workers) as pool:
        for i, arr in enumerate(pool.starmap(_resize_center_crop, [(p, size) for p in paths], chunksize=64)):
            mm[i] = arr
    mm.flush()
    print(f"[{split}] images done in {time.time() - t0:.0f}s", flush=True)
    # tokenize captions: flat ids + offsets + image index
    t0 = time.time()
    flat, offsets, img_idx, texts = [], [0], [], []
    for i, cs in enumerate(caps):
        for c in cs:
            ids = tok.encode(c)
            flat.extend(ids)
            offsets.append(len(flat))
            img_idx.append(i)
            texts.append(c)
    np.save(out / f"{split}_cap_ids.npy", np.asarray(flat, dtype=np.int32))
    np.save(out / f"{split}_cap_offsets.npy", np.asarray(offsets, dtype=np.int64))
    np.save(out / f"{split}_cap_img.npy", np.asarray(img_idx, dtype=np.int32))
    json.dump({"files": [im["file_name"] for im in images], "captions": caps, "texts": texts},
              open(out / f"{split}_meta.json", "w"))
    print(f"[{split}] {len(texts)} captions tokenized in {time.time() - t0:.0f}s, "
          f"mean {len(flat) / len(texts):.1f} tokens", flush=True)


def cmd_prep(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_files(TS_VOCAB, TS_MERGES, special_tokens=["<|endoftext|>"])
    coco = Path(args.coco)
    for split, mx in (("val", args.max_val), ("train", args.max_train)):
        if split not in args.splits:
            continue
        if (out / f"{split}_meta.json").exists() and not args.force:
            print(f"[{split}] exists, skipping")
            continue
        _prep_split(coco, split, out, args.size, mx, tok, args.workers)
    json.dump({"size": args.size}, open(out / "info.json", "w"))


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #


class CaptionData:
    def __init__(self, root: Path, split: str) -> None:
        self.images = np.load(root / f"{split}_images.npy", mmap_mode="r")
        self.cap_ids = np.load(root / f"{split}_cap_ids.npy")
        self.offsets = np.load(root / f"{split}_cap_offsets.npy")
        self.cap_img = np.load(root / f"{split}_cap_img.npy")
        self.meta = json.load(open(root / f"{split}_meta.json"))
        self.size = self.images.shape[1]

    def __len__(self) -> int:
        return len(self.cap_img)

    def caption(self, j: int) -> list[int]:
        return self.cap_ids[self.offsets[j]:self.offsets[j + 1]].tolist()

    def batch(self, idx: np.ndarray, cfg, num_image_tokens: int, max_cap: int, V) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Random caption indices → (uint8 images (B,S,S,3), input_ids (B,T), labels (B,T)) padded with eos / IGNORE."""
        imgs = torch.from_numpy(np.stack([self.images[self.cap_img[j]] for j in idx]))
        rows = [V.build_caption_example(self.caption(j)[:max_cap], num_image_tokens, cfg) for j in idx]
        T = max(len(r[0]) for r in rows)
        ids = torch.full((len(rows), T), cfg.eos_id, dtype=torch.long)
        labels = torch.full((len(rows), T), V.IGNORE_INDEX, dtype=torch.long)
        for b, (i, lab) in enumerate(rows):
            ids[b, :len(i)] = torch.tensor(i)
            labels[b, :len(lab)] = torch.tensor(lab)
        return imgs, ids, labels


def _prefetch(data: CaptionData, bs: int, cfg, n_img_tok: int, max_cap: int, V, seed: int, q: Queue, stop: threading.Event):
    rng = np.random.default_rng(seed)
    while not stop.is_set():
        idx = rng.integers(0, len(data), size=bs)
        q.put(data.batch(idx, cfg, n_img_tok, max_cap, V))


def _prefetch_text(path: str, bs: int, seq_len: int, seed: int, q: Queue, stop: threading.Event):
    """§7 text replay: random windows of a tokenized text stream → (ids (B, L), labels = ids)."""
    stream = np.load(path, mmap_mode="r")
    rng = np.random.default_rng(seed + 1)
    while not stop.is_set():
        starts = rng.integers(0, len(stream) - seq_len, size=bs)
        ids = torch.from_numpy(np.stack([stream[s:s + seq_len].astype(np.int64) for s in starts]))
        q.put((ids, ids.clone()))


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #


def random_crop_flip(imgs: torch.Tensor, crop: int, flip: bool, gen: torch.Generator | None = None) -> torch.Tensor:
    """Training augmentation on a uint8 batch ``(B, S, S, 3)``: a random ``crop x crop`` window per
    image (same scale, different position) and a horizontal flip with probability 0.5.
    A from-scratch ViT on 118k images sees each one ~40 times; without this it memorises."""
    b, size = imgs.shape[0], imgs.shape[1]
    if crop >= size and not flip:
        return imgs
    out = imgs
    if crop < size:
        oy = torch.randint(0, size - crop + 1, (b,), generator=gen)
        ox = torch.randint(0, size - crop + 1, (b,), generator=gen)
        out = torch.stack([imgs[i, oy[i]:oy[i] + crop, ox[i]:ox[i] + crop] for i in range(b)])
    if flip:
        m = torch.rand(b, generator=gen) < 0.5
        out = torch.where(m.to(out.device)[:, None, None, None], out.flip(2), out)
    return out


def center_crop(imgs: torch.Tensor, crop: int) -> torch.Tensor:
    """``(B, S, S, 3)`` → central ``crop x crop`` (the deterministic eval counterpart)."""
    size = imgs.shape[1]
    if crop >= size:
        return imgs
    o = (size - crop) // 2
    return imgs[:, o:o + crop, o:o + crop]


def build_model(args, V, device):
    cfg = V.VLMConfig(base_vocab_size=TS_LM_CONFIG["vocab_size"], eos_id=EOS, patch_size=args.patch, merge_size=2,
                      d_vit=args.d_vit, vit_layers=args.vit_layers, vit_heads=args.vit_heads, vit_d_ff=args.vit_d_ff,
                      deepstack_vit_layers=tuple(args.deepstack_vit), deepstack_lm_layers=tuple(args.deepstack_lm))
    vlm = V.build_vlm_from_lm(TS_LM_CONFIG, cfg, lm_checkpoint=None if args.no_lm_init else args.lm_ckpt, device=device)
    return vlm, cfg


def cmd_train(args):
    V = _impl(args.impl)
    _seed_all(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("train needs a GPU (bf16 autocast, batch 256)")
    device = torch.device("cuda")
    require_file(Path(args.data) / f"{args.split}_images.npy", f"prepared COCO data ({args.split} split)", PREP_HINT)
    if not args.no_lm_init and not args.init_ckpt:
        require_ckpt("base", "tinystories.pt", args.lm_ckpt)
    if args.init_ckpt:
        require_ckpt("vlm", "final.pt", args.init_ckpt)
        args.no_lm_init = True  # every LM weight is overwritten by the VLM checkpoint anyway
    if args.text_mix > 0:
        require_file(args.text_data, "tokenized TinyStories", "python -m nano_everything.core.prepare_tinystories")
    out = Path(args.out) if "/" in args.out else run_dir("vlm", args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = CaptionData(Path(args.data), args.split)
    vlm, cfg = build_model(args, V, device)
    if args.init_ckpt:
        vlm.load_state_dict(torch.load(args.init_ckpt, map_location=device, weights_only=False)["model"])
        print(f"initialised from {args.init_ckpt}", flush=True)
    crop = args.crop or data.size
    grid = (crop // args.patch, crop // args.patch)
    n_img_tok = (grid[0] // 2) * (grid[1] // 2)
    aug_gen = torch.Generator().manual_seed(args.seed + 7)
    n_params = {k: sum(p.numel() for p in m.parameters()) for k, m in (("lm", vlm.lm), ("vit", vlm.vit), ("merger", vlm.merger))}
    print(f"grid {grid} → {n_img_tok} image tokens; params {n_params}; {len(data)} captions", flush=True)
    plain_args = {k: v for k, v in vars(args).items() if k != "fn"} | {"img_size": data.size, "crop": crop}
    json.dump(plain_args | {"grid": grid, "n_img_tok": n_img_tok}, open(out / "config.json", "w"), indent=1)

    total = args.stage1_steps + args.stage2_steps
    lm_params = list(vlm.lm.parameters())
    vis_params = [p for n, p in vlm.named_parameters() if not n.startswith("lm.")]
    opt = torch.optim.AdamW([{"params": vis_params, "lr": args.lr}, {"params": lm_params, "lr": args.lr_lm}],
                            betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    q: Queue = Queue(maxsize=8)
    stop = threading.Event()
    th = threading.Thread(target=_prefetch, args=(data, args.batch, cfg, n_img_tok, args.max_cap, V, args.seed, q, stop), daemon=True)
    th.start()
    tq: Queue = Queue(maxsize=8)
    if args.text_mix > 0:
        threading.Thread(target=_prefetch_text, args=(args.text_data, args.batch, args.text_seq_len, args.seed, tq, stop), daemon=True).start()
    mix_rng = random.Random(args.seed)
    log = open(out / "log.csv", "a")
    log.write("step,stage,kind,loss,lr_vis,lr_lm,sec\n")
    t0 = time.time()
    vlm.train()
    if args.start_step:
        print(f"resuming the LR schedule at step {args.start_step} of {total} (optimizer moments restart)", flush=True)
    for step in range(args.start_step, total):
        stage = 1 if step < args.stage1_steps else 2
        for p in lm_params:
            p.requires_grad_(stage == 2)
        frac_vis = lr_cosine_schedule(step, args.lr, args.lr * 0.1, args.warmup, total)
        frac_lm = lr_cosine_schedule(max(0, step - args.stage1_steps), args.lr_lm, args.lr_lm * 0.1, args.warmup, args.stage2_steps) if stage == 2 else 0.0
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = frac_vis, frac_lm
        # §7 text replay: with probability text_mix a stage-2 step is a text-only TinyStories batch,
        # which exercises exactly the text path (M-RoPE == 1-D RoPE) and keeps the LM's prior alive.
        text_step = stage == 2 and args.text_mix > 0 and mix_rng.random() < args.text_mix
        if text_step:
            ids, labels = tq.get()
            ids, labels = ids.to(device), labels.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = vlm(ids)
        else:
            imgs, ids, labels = q.get()
            imgs = random_crop_flip(imgs, crop, args.flip, aug_gen)
            imgs, ids, labels = imgs.to(device, non_blocking=True), ids.to(device), labels.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                patches, _ = V.patchify_batch(V.normalize_uint8_batch(imgs), args.patch)
                logits = vlm(ids, patches, grid)
        loss = V.VLM.loss(logits, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vlm.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == total - 1:
            kind = "text" if text_step else "image"
            msg = f"step {step:6d} stage {stage} {kind:5s} loss {loss.item():.4f} lr {frac_vis:.2e}/{frac_lm:.2e} {time.time() - t0:7.0f}s"
            print(msg, flush=True)
            log.write(f"{step},{stage},{kind},{loss.item():.5f},{frac_vis:.3e},{frac_lm:.3e},{time.time() - t0:.0f}\n")
            log.flush()
        if args.save_every and step and step % args.save_every == 0:
            torch.save({"model": vlm.state_dict(), "args": plain_args, "step": step}, out / "ckpt.pt")
    stop.set()
    torch.save({"model": vlm.state_dict(), "args": plain_args, "step": total}, out / "final.pt")
    print(f"saved {out / 'final.pt'} after {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #


def load_trained(ckpt: str, impl: str, device):
    """Rebuild the VLM from the config baked into a training checkpoint and load its weights.
    The base-LM path stored in the checkpoint is NOT read (``no_lm_init``): every weight,
    including the LM's, comes from ``ck["model"]``, so the checkpoint is portable."""
    V = _impl(impl)
    ck = torch.load(require_ckpt("vlm", "final.pt", ckpt), map_location="cpu", weights_only=False)
    a = argparse.Namespace(**ck["args"])
    a.no_lm_init = True
    vlm, cfg = build_model(a, V, device)
    vlm.load_state_dict(ck["model"])
    return vlm.eval(), cfg, a, V


@torch.no_grad()
def cmd_eval(args):
    set_threads()
    _seed_all(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("eval needs a GPU (5,000 images); use `play` for a CPU demo")
    device = torch.device("cuda")
    require_file(Path(args.data) / f"{args.split}_images.npy", f"prepared COCO data ({args.split} split)", PREP_HINT)
    vlm, cfg, targs, V = load_trained(args.ckpt, args.impl, device)
    data = CaptionData(Path(args.data), args.split)
    tok = Tokenizer.from_files(TS_VOCAB, TS_MERGES, special_tokens=["<|endoftext|>"])
    crop = getattr(targs, "crop", 0) or data.size
    grid = (crop // targs.patch, crop // targs.patch)
    n = min(args.num_images, len(data.meta["files"]))
    hyps, refs, rows = [], [], []
    t0 = time.time()
    for s in range(0, n, args.batch):
        idx = list(range(s, min(n, s + args.batch)))
        imgs = center_crop(torch.from_numpy(np.stack([data.images[i] for i in idx])), crop).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            patches, _ = V.patchify_batch(V.normalize_uint8_batch(imgs), targs.patch)
            outs = vlm.generate(patches, grid, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p)
        for i, o in zip(idx, outs):
            text = tok.decode(o).strip()
            hyps.append(V.simple_word_tokens(text))
            refs.append([V.simple_word_tokens(c) for c in data.meta["captions"][i]])
            rows.append((data.meta["files"][i], text, data.meta["captions"][i]))
    bleu = V.corpus_bleu(hyps, refs)
    uniq = len({" ".join(h) for h in hyps}) / len(hyps)
    print(f"{n} images in {time.time() - t0:.0f}s  BLEU-1 {bleu['bleu1']:.3f}  BLEU-2 {bleu['bleu2']:.3f}  "
          f"BLEU-3 {bleu['bleu3']:.3f}  BLEU-4 {bleu['bleu4']:.3f}  BP {bleu['bp']:.2f}  "
          f"mean len {sum(map(len, hyps)) / len(hyps):.1f}  distinct captions {uniq:.2f}")
    tag = "eval.json" if args.temperature <= 0 else f"eval_t{args.temperature:g}_p{args.top_p:g}.json"
    json.dump({"n": n, "temperature": args.temperature, "top_p": args.top_p, **bleu, "distinct": uniq,
               "mean_len": sum(map(len, hyps)) / len(hyps)}, open(Path(args.ckpt).with_name(tag), "w"), indent=1)
    if args.samples_md:
        import shutil
        md = Path(args.samples_md)
        img_dir = md.with_suffix("")  # modules/02_vlm/samples/
        img_dir.mkdir(parents=True, exist_ok=True)
        rng = random.Random(args.seed)
        pick = rng.sample(range(n), min(args.num_samples, n))
        lines = [f"# VLM sample captions ({args.split}2017, greedy)\n",
                 f"Checkpoint `{args.ckpt}`. BLEU-1 {bleu['bleu1']:.3f}, BLEU-4 {bleu['bleu4']:.3f} on {n} images.\n"]
        for i in pick:
            f, text, cs = rows[i]
            src = Path(args.coco) / f"{args.split}2017" / f
            if src.exists():
                shutil.copy(src, img_dir / f)
            lines.append(f"\n---\n\n![{f}]({img_dir.name}/{f})\n\n**Generated:** {text}\n\n**References:**\n" +
                         "".join(f"- {c}\n" for c in cs))
        md.write_text("\n".join(lines))
        print(f"wrote {md} with {len(pick)} samples")


# --------------------------------------------------------------------------- #
# play
# --------------------------------------------------------------------------- #

def _image_to_patches(path: str, V, patch: int, size: int, crop: int, dynamic: bool, device):
    """Any image file → (patches (1, N, 3p²), grid). Default: the eval preprocessing (short side →
    ``size``, center crop to ``crop``) so the model sees the scale it was trained at.
    ``dynamic=True`` uses §1 ``smart_resize`` instead (aspect-preserving, variable grid) —
    the architecture supports it, but a ViT trained at one resolution generalises imperfectly."""
    from PIL import Image
    if dynamic:
        proc = V.ImageProcessor(patch_size=patch, merge_size=2, min_pixels=112 * 112, max_pixels=crop * crop)
        patches, grid = proc(Image.open(path))
        return patches[None].to(device), grid
    arr = center_crop(torch.from_numpy(_resize_center_crop(path, size))[None], crop).to(device)
    return V.patchify_batch(V.normalize_uint8_batch(arr), patch)


@torch.no_grad()
def _demo_images(args) -> list[tuple[Path, str | None]]:
    """N random held-out val2017 images with one reference caption each. Uses the ``prep``
    output when present; otherwise falls back to raw ``val2017/*.jpg`` without references."""
    meta_path = Path(args.data) / "val_meta.json"
    raw_dir = Path(args.coco) / "val2017"
    rng = random.Random(args.seed)
    if meta_path.exists():
        meta = json.load(open(meta_path))
        pick = rng.sample(range(len(meta["files"])), args.demo)
        return [(raw_dir / meta["files"][i], meta["captions"][i][0]) for i in pick]
    files = sorted(raw_dir.glob("*.jpg"))
    if files:
        print(f"(no prepared data at {args.data}; sampling raw {raw_dir} without reference captions)")
        return [(f, None) for f in rng.sample(files, min(args.demo, len(files)))]
    raise SystemExit(f"--demo needs COCO val2017 images under {raw_dir} (and references from `prep`: {PREP_HINT})")


@torch.no_grad()
def cmd_play(args):
    set_threads()
    _seed_all(args.seed)
    if not args.image and not args.demo:
        raise SystemExit("pass --image <file> or --demo N")
    if args.image and not Path(args.image).is_file():
        raise SystemExit(f"image not found: {args.image}")
    demo = _demo_images(args) if args.demo else []
    for path, _ in demo:
        if not path.is_file():
            raise SystemExit(f"COCO image not found: {path}  (expected val2017/ under {args.coco})")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vlm, cfg, targs, V = load_trained(args.ckpt, args.impl, device)
    tok = Tokenizer.from_files(TS_VOCAB, TS_MERGES, special_tokens=["<|endoftext|>"])
    # preprocessing the checkpoint was trained with: short side → img_size, then center-crop to crop
    crop = getattr(targs, "crop", 0) or 224
    size = getattr(targs, "img_size", 0) or crop
    prompt_ids = tok.encode(args.prompt) if args.prompt else None

    def caption(patches, grid):
        out = vlm.generate(patches, grid, prompt_ids=prompt_ids, max_new_tokens=args.max_new_tokens,
                           temperature=args.temperature, top_p=args.top_p)[0]
        return tok.decode(out).strip()

    if args.demo:
        for path, ref in demo:
            patches, grid = _image_to_patches(str(path), V, targs.patch, size, crop, args.dynamic, device)
            print(f"\nimage:      {path}")
            if ref is not None:
                print(f"reference:  {ref}")
            print(f"generated:  {(args.prompt + ' ') if args.prompt else ''}{caption(patches, grid)}")
        return
    patches, grid = _image_to_patches(args.image, V, targs.patch, size, crop, args.dynamic, device)
    print(f"image: {args.image}  grid {grid} → {vlm.merged_grid(grid)[0] * vlm.merged_grid(grid)[1]} image tokens")
    print((args.prompt + " " if args.prompt else "") + caption(patches, grid))


# --------------------------------------------------------------------------- #
# text: did the LM forget how to write? (perplexity + samples, base vs VLM)
# --------------------------------------------------------------------------- #


@torch.no_grad()
def _text_ppl(lm, stream: np.ndarray, device, n_windows: int, seq_len: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(stream) - seq_len - 1, size=n_windows)
    nll, count = 0.0, 0
    for s in range(0, n_windows, 64):
        idx = starts[s:s + 64]
        x = torch.from_numpy(np.stack([stream[i:i + seq_len + 1].astype(np.int64) for i in idx])).to(device)
        logits = lm(x[:, :-1]).float()
        nll += torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item()
        count += x[:, 1:].numel()
    return math.exp(nll / count)


@torch.no_grad()
def cmd_text(args):
    """Compare the base TinyStories LM with the LM inside a trained VLM on text only."""
    from nano_everything.core.modules import TransformerLM, decode
    set_threads()
    _seed_all(args.seed)
    require_file(args.text_valid, "tokenized TinyStories validation set", "python -m nano_everything.core.prepare_tinystories --splits valid")
    for c in args.ckpt:
        require_ckpt("vlm", "final.pt", c)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_files(TS_VOCAB, TS_MERGES, special_tokens=["<|endoftext|>"])
    base = TransformerLM(**TS_LM_CONFIG).to(device).eval()
    ck = torch.load(require_ckpt("base", "tinystories.pt", TS_CKPT), map_location=device, weights_only=False)
    base.load_state_dict(ck["model"] if "model" in ck else ck)
    models = [("base LM", base)]
    for c in args.ckpt:
        vlm, _, _, _ = load_trained(c, args.impl, device)
        models.append((Path(c).parent.name, vlm.lm))
    valid = np.load(args.text_valid, mmap_mode="r")
    print(f"text-only perplexity on {args.windows} windows x {args.seq_len} tokens of TinyStories valid:")
    for name, lm in models:
        print(f"  {name:14s} {_text_ppl(lm, valid, device, args.windows, args.seq_len, args.seed):7.2f}")
    for prompt in args.prompt:
        print(f"\nPROMPT: {prompt}")
        for name, lm in models:
            torch.manual_seed(args.seed)
            text = decode(lm, tok, prompt, max_tokens=args.max_tokens, temperature=args.temperature, top_p=0.9)
            print(f"  {name:14s} {text[len(prompt):].strip().replace(chr(10), ' ')}")


# --------------------------------------------------------------------------- #


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    fmt = dict(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    IMPL_HELP = "which implementation to run: reference or skeleton (yours)"

    pp = sub.add_parser("prep", help="decode COCO once into uint8 memmaps + tokenized captions", **fmt)
    pp.add_argument("--coco", default=str(DEFAULT_COCO), help="COCO root with annotations/, train2017/, val2017/")
    pp.add_argument("--out", default=str(DEFAULT_DATA), help="output directory")
    pp.add_argument("--size", type=int, default=224, help="short side is resized to this and center-cropped square")
    pp.add_argument("--max-train", type=int, default=None, help="cap on training images (debugging)")
    pp.add_argument("--max-val", type=int, default=None, help="cap on validation images (debugging)")
    pp.add_argument("--workers", type=int, default=48, help="decoding processes")
    pp.add_argument("--force", action="store_true", help="overwrite existing prepared splits")
    pp.add_argument("--splits", nargs="+", default=["val", "train"], help="which splits to prepare")
    pp.set_defaults(fn=cmd_prep)

    pt = sub.add_parser("train", help="two-stage training (ViT+merger first, then everything)", **fmt)
    pt.add_argument("--data", default=str(DEFAULT_DATA), help="prepared data directory from `prep`")
    pt.add_argument("--out", default="main", help="run name under $NANO_DATA/vlm/runs/, or a full path")
    pt.add_argument("--impl", default="reference", help=IMPL_HELP)
    pt.add_argument("--lm-ckpt", default=TS_CKPT, help="base TinyStories LM checkpoint to start from")
    pt.add_argument("--no-lm-init", action="store_true", help="random LM init instead of the base checkpoint")
    pt.add_argument("--patch", type=int, default=14, help="ViT patch size in pixels")
    pt.add_argument("--d-vit", type=int, default=384, help="ViT width")
    pt.add_argument("--vit-layers", type=int, default=6, help="ViT depth")
    pt.add_argument("--vit-heads", type=int, default=6, help="ViT attention heads")
    pt.add_argument("--vit-d-ff", type=int, default=1024, help="ViT SwiGLU hidden size")
    pt.add_argument("--deepstack-vit", type=int, nargs="*", default=[], help="§6: ViT block indices whose features are injected")
    pt.add_argument("--deepstack-lm", type=int, nargs="*", default=[], help="§6: LM layer indices after which they are added")
    pt.add_argument("--batch", type=int, default=256, help="images per step")
    pt.add_argument("--max-cap", type=int, default=40, help="caption truncation length in tokens")
    pt.add_argument("--stage1-steps", type=int, default=2000, help="steps with the LM frozen")
    pt.add_argument("--stage2-steps", type=int, default=18000, help="steps with everything trainable")
    pt.add_argument("--warmup", type=int, default=500, help="linear warmup steps")
    pt.add_argument("--lr", type=float, default=6e-4, help="peak ViT / merger lr (cosine decay)")
    pt.add_argument("--lr-lm", type=float, default=1e-4, help="peak LM lr in stage 2")
    pt.add_argument("--log-every", type=int, default=50, help="print / log.csv interval")
    pt.add_argument("--save-every", type=int, default=2000, help="ckpt.pt interval (0 = only final.pt)")
    pt.add_argument("--seed", type=int, default=0, help="seed for init, data order and augmentation")
    pt.add_argument("--split", default="train", help="data split to train on; 'val' for a quick smoke run")
    pt.add_argument("--init-ckpt", default=None, help="continue from a trained VLM checkpoint (final.pt)")
    pt.add_argument("--start-step", type=int, default=0,
                    help="resume an interrupted run: start the LR schedule at this step (pair with --init-ckpt ckpt.pt)")
    pt.add_argument("--text-mix", type=float, default=0.0, help="fraction of stage-2 steps that are text-only batches")
    pt.add_argument("--text-data", default=str(DEFAULT_TEXT), help="tokenized TinyStories stream (uint16 .npy) for text replay")
    pt.add_argument("--text-seq-len", type=int, default=128, help="sequence length of text-only batches")
    pt.add_argument("--crop", type=int, default=0, help="random-crop size; below the stored image size this enables augmentation")
    pt.add_argument("--flip", action="store_true", help="random horizontal flip augmentation")
    pt.set_defaults(fn=cmd_train)

    pe = sub.add_parser("eval", help="corpus BLEU against 5 references on held-out images (GPU)", **fmt)
    pe.add_argument("--data", default=str(DEFAULT_DATA), help="prepared data directory from `prep`")
    pe.add_argument("--ckpt", default=DEFAULT_CKPT, help="trained VLM checkpoint")
    pe.add_argument("--impl", default="reference", help=IMPL_HELP)
    pe.add_argument("--split", default="val", help="data split to evaluate")
    pe.add_argument("--num-images", type=int, default=5000, help="number of images (first N of the split)")
    pe.add_argument("--batch", type=int, default=250, help="images per generate call")
    pe.add_argument("--max-new-tokens", type=int, default=30, help="caption length cap")
    pe.add_argument("--temperature", type=float, default=0.0, help="0 = greedy; >0 samples with --top-p")
    pe.add_argument("--top-p", type=float, default=1.0, help="nucleus sampling threshold when temperature > 0")
    pe.add_argument("--samples-md", default=None, help="write a sample sheet, e.g. modules/02_vlm/samples.md")
    pe.add_argument("--num-samples", type=int, default=12, help="random images in the sample sheet")
    pe.add_argument("--coco", default=str(DEFAULT_COCO), help="COCO root (source jpgs for the sample sheet)")
    pe.add_argument("--seed", type=int, default=0, help="seed for sampling and sample-sheet selection")
    pe.set_defaults(fn=cmd_eval)

    px = sub.add_parser("text", help="text-only perplexity and samples: base LM vs the LM inside trained VLM(s)", **fmt)
    px.add_argument("--ckpt", nargs="+", default=[DEFAULT_CKPT], help="one or more trained VLM checkpoints")
    px.add_argument("--impl", default="reference", help=IMPL_HELP)
    px.add_argument("--text-valid", default=str(DEFAULT_TEXT_VALID), help="tokenized TinyStories validation stream")
    px.add_argument("--windows", type=int, default=256, help="random windows for perplexity")
    px.add_argument("--seq-len", type=int, default=256, help="window length in tokens")
    px.add_argument("--prompt", nargs="+", default=["Once upon a time, there was a little girl named", "The dog ran into the"],
                    help="story prompts to continue")
    px.add_argument("--max-tokens", type=int, default=40, help="continuation length")
    px.add_argument("--temperature", type=float, default=0.7, help="sampling temperature for the continuations (0 = greedy)")
    px.add_argument("--seed", type=int, default=0, help="seed (perplexity windows and sampling)")
    px.set_defaults(fn=cmd_text)

    pl = sub.add_parser("play", help="caption any image with the trained model (CPU is fine)", **fmt)
    pl.add_argument("--ckpt", default=DEFAULT_CKPT, help="trained VLM checkpoint")
    pl.add_argument("--image", default=None, help="path to any jpg/png")
    pl.add_argument("--prompt", default=None, help="optional text the caption must continue from")
    pl.add_argument("--demo", type=int, default=0, metavar="N",
                    help="caption N random held-out val2017 images (needs COCO val2017; references need `prep`)")
    pl.add_argument("--dynamic", action="store_true", help="aspect-preserving smart_resize instead of the center crop")
    pl.add_argument("--impl", default="reference", help=IMPL_HELP)
    pl.add_argument("--data", default=str(DEFAULT_DATA), help="prepared data directory (for --demo references and image size)")
    pl.add_argument("--coco", default=str(DEFAULT_COCO), help="COCO root containing val2017/ (for --demo)")
    pl.add_argument("--max-new-tokens", type=int, default=30, help="caption length cap")
    pl.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (deterministic); >0 samples with --top-p")
    pl.add_argument("--top-p", type=float, default=0.9, help="nucleus sampling threshold when temperature > 0")
    pl.add_argument("--seed", type=int, default=0, help="seed for --demo image choice and for sampling")
    pl.set_defaults(fn=cmd_play)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
