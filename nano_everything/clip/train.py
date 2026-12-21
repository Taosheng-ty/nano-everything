"""Prepare, train, evaluate and play with the Module 12 dual encoder (modules/12_clip/README.md).

  python -m nano_everything.clip.train prep                       # data/vlm/coco224 → data/clip/coco128 (+ CIFAR-10)
  python -m nano_everything.clip.train train --out clip_b512 --batch 512 --epochs 32 --loss clip
  python -m nano_everything.clip.train eval  --ckpt data/clip/runs/clip_b512/final.pt
  python -m nano_everything.clip.train play  --text "a dog on a surfboard"           # uses data/clip/ckpt/final.pt
  python -m nano_everything.clip.train play  --image photo.jpg
  python -m nano_everything.clip.train play  --zeroshot photo.jpg --labels cat,dog,bus,pizza
  python -m nano_everything.clip.train plots                      # modules/12_clip/samples/*.png from the runs

Images come pre-resized to 128 px by ``prep`` (a 2x downsample of Module 2's 224 px COCO
crops) and are randomly cropped to 112 px with a horizontal flip during training, center
cropped at eval. Captions are Module 2's BPE ids. ``play`` runs on CPU by default.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import re
import tarfile
import threading
import time
import urllib.request
from pathlib import Path
from queue import Queue

import numpy as np
import torch

from nano_everything.core.modules import Tokenizer, lr_cosine_schedule
from nano_everything.core.paths import (
    DATA_ROOT,
    TOKENIZER_MERGES,
    TOKENIZER_VOCAB,
    ckpt_path,
    data_dir,
    require_ckpt,
    require_file,
    run_dir,
    set_threads,
)

TRACK = "clip"
EOT = 256                                     # <|endoftext|> in the TinyStories tokenizer
SRC_DATA = data_dir("vlm") / "coco224"        # Module 2's prepared COCO (224 px center crops + BPE captions)
DEFAULT_DATA = data_dir(TRACK) / "coco128"
CIFAR_DIR = data_dir(TRACK) / "cifar10"
DEFAULT_CKPT = str(ckpt_path(TRACK, "final.pt"))
PLAY_DIR = data_dir(TRACK) / "play"
DOCS_SAMPLES = Path(__file__).resolve().parents[2] / "modules" / "12_clip" / "samples"
PREP_HINT = "python -m nano_everything.clip.train prep   (see the Training section of modules/12_clip/README.md)"
IMPL_HELP = "reference|skeleton: which nano_everything.clip_<impl> module to run"

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
TEMPLATES = ["a photo of a {}.", "a picture of a {}.", "a blurry photo of a {}.", "a close-up photo of a {}.",
             "a photo of the {}.", "a bright photo of a {}.", "a photo of a large {}.", "a photo of a small {}."]


def _impl(name: str):
    return importlib.import_module(f"nano_everything.clip.{name}")


def _portable(v):
    """Host paths under $NANO_DATA are stored as ``data/...`` so checkpoints and sidecars carry no username."""
    if isinstance(v, Path):
        v = str(v)
    if isinstance(v, str) and str(DATA_ROOT) in v:
        return v.replace(str(DATA_ROOT), "data").replace(str(DATA_ROOT.resolve()), "data")
    return v


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tokenizer() -> Tokenizer:
    return Tokenizer.from_files(str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES), special_tokens=["<|endoftext|>"])


# --------------------------------------------------------------------------- #
# prep: 224 → 128 px, copy captions, fetch CIFAR-10
# --------------------------------------------------------------------------- #


def _downsample_split(src: Path, dst: Path, split: str, size: int, device, batch: int = 1024) -> None:
    import torch.nn.functional as F
    imgs = np.load(src / f"{split}_images.npy", mmap_mode="r")
    n = imgs.shape[0]
    out = np.lib.format.open_memmap(dst / f"{split}_images.npy", mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    t0 = time.time()
    for s in range(0, n, batch):
        x = torch.from_numpy(np.array(imgs[s:s + batch])).to(device).permute(0, 3, 1, 2).float()
        y = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        out[s:s + batch] = y.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        if (s // batch) % 20 == 0:
            print(f"  {split}: {s + len(x)}/{n}  {time.time() - t0:.0f}s", flush=True)
    out.flush()
    for name in ("cap_ids", "cap_offsets", "cap_img"):
        np.save(dst / f"{split}_{name}.npy", np.load(src / f"{split}_{name}.npy"))
    if split == "val":
        (dst / "val_meta.json").write_text((src / "val_meta.json").read_text())


def _fetch_cifar10(root: Path) -> None:
    """CIFAR-10 in its *binary* form (no pickles): 6 files of 10,000 records, each 1 label byte
    + 3072 bytes of R, G, B planes. Written as ``{train,test}_{x,y}.npy``."""
    root.mkdir(parents=True, exist_ok=True)
    if (root / "test_x.npy").exists():
        print(f"CIFAR-10 already at {root}")
        return
    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    tgz = raw / "cifar-10-binary.tar.gz"
    if not tgz.exists():
        print(f"downloading {CIFAR_URL} → {tgz}", flush=True)
        req = urllib.request.Request(CIFAR_URL, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req) as r, open(tgz, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)

    def parse(buf: bytes) -> tuple[np.ndarray, np.ndarray]:
        rec = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 3073)
        return rec[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy(), rec[:, 0].astype(np.int64)

    xs, ys = [], []
    with tarfile.open(tgz, "r:gz") as tf:
        members = {Path(m.name).name: m for m in tf.getmembers() if m.isfile()}
        for i in range(1, 6):
            x, y = parse(tf.extractfile(members[f"data_batch_{i}.bin"]).read())
            xs.append(x)
            ys.append(y)
        tx, ty = parse(tf.extractfile(members["test_batch.bin"]).read())
    np.save(root / "train_x.npy", np.concatenate(xs))
    np.save(root / "train_y.npy", np.concatenate(ys))
    np.save(root / "test_x.npy", tx)
    np.save(root / "test_y.npy", ty)
    print(f"CIFAR-10: train {sum(len(y) for y in ys)}, test {len(ty)} → {root}")


def cmd_prep(args):
    src, dst = Path(args.src), Path(args.out)
    require_file(src / "val_images.npy", "Module 2's prepared COCO (224 px)",
                 "python -m nano_everything.vlm.train prep   (modules/02_vlm/README.md, Training)")
    dst.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for split in args.splits:
        if (dst / f"{split}_images.npy").exists() and not args.force:
            print(f"{split}: exists, skipping (use --force)")
            continue
        print(f"{split}: {src} → {dst} at {args.size} px on {device}", flush=True)
        _downsample_split(src, dst, split, args.size, device)
    (dst / "info.json").write_text(json.dumps({"size": args.size, "source": str(src)}))
    if not args.skip_cifar:
        _fetch_cifar10(Path(args.cifar))


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #


class PairData:
    """COCO images (``(N, S, S, 3)`` uint8 memmap) with their BPE captions. Captions of image
    ``i`` are ``cap_start[i]:cap_start[i+1]`` (they are stored grouped by image)."""

    def __init__(self, root: Path, split: str) -> None:
        self.images = np.load(root / f"{split}_images.npy", mmap_mode="r")
        self.cap_ids = np.load(root / f"{split}_cap_ids.npy")
        self.offsets = np.load(root / f"{split}_cap_offsets.npy")
        self.cap_img = np.load(root / f"{split}_cap_img.npy")
        counts = np.bincount(self.cap_img, minlength=self.images.shape[0])
        self.cap_start = np.concatenate([[0], np.cumsum(counts)])
        self.size = self.images.shape[1]
        self.meta = json.load(open(root / f"{split}_meta.json")) if (root / f"{split}_meta.json").exists() else None

    @property
    def num_images(self) -> int:
        return self.images.shape[0]

    def caption(self, j: int) -> list[int]:
        return self.cap_ids[self.offsets[j]:self.offsets[j + 1]].tolist()

    def captions_of(self, i: int) -> list[int]:
        return list(range(self.cap_start[i], self.cap_start[i + 1]))

    def image_batch(self, idx: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.stack([self.images[i] for i in idx]))

    def pair_batch(self, idx: np.ndarray, rng: np.random.Generator, C, max_len: int):
        """One random caption per image: a batch never contains two captions of the same image,
        so every off-diagonal pair really is a negative."""
        js = [int(rng.integers(self.cap_start[i], self.cap_start[i + 1])) for i in idx]
        return self.image_batch(idx), C.pad_captions([self.caption(j) for j in js], max_len, EOT)


def _prefetch(data: PairData, bs: int, C, max_len: int, seed: int, q: Queue, stop: threading.Event):
    """Epoch-wise shuffled image order, drop-last; one caption per image per visit."""
    rng = np.random.default_rng(seed)
    while not stop.is_set():
        perm = rng.permutation(data.num_images)
        for s in range(0, len(perm) - bs + 1, bs):
            if stop.is_set():
                return
            q.put(data.pair_batch(perm[s:s + bs], rng, C, max_len))


def random_crop_flip(imgs: torch.Tensor, crop: int, gen: torch.Generator | None = None) -> torch.Tensor:
    """Vectorised random ``crop x crop`` window + horizontal flip on a uint8 ``(B, S, S, 3)`` batch
    (one gather, no Python loop over images)."""
    b, size = imgs.shape[0], imgs.shape[1]
    dev = imgs.device
    oy = torch.randint(0, size - crop + 1, (b,), generator=gen, device=dev)
    ox = torch.randint(0, size - crop + 1, (b,), generator=gen, device=dev)
    ar = torch.arange(crop, device=dev)
    rows = (oy[:, None] + ar)[:, :, None]                      # (B, crop, 1)
    cols = ox[:, None] + ar                                    # (B, crop)
    flip = torch.rand(b, generator=gen, device=dev) < 0.5
    cols = torch.where(flip[:, None], cols.flip(1), cols)[:, None, :]   # (B, 1, crop)
    return imgs[torch.arange(b, device=dev)[:, None, None], rows, cols]


def center_crop(imgs: torch.Tensor, crop: int) -> torch.Tensor:
    o = (imgs.shape[1] - crop) // 2
    return imgs[:, o:o + crop, o:o + crop]


def to_pixels(imgs_u8: torch.Tensor, C) -> torch.Tensor:
    return C.normalize_uint8_batch(imgs_u8)


# --------------------------------------------------------------------------- #
# model construction / checkpoints
# --------------------------------------------------------------------------- #


def build_model(C, cfg, device, lm_ckpt: str | None, vit_ckpt: str | None):
    model = C.DualEncoder(cfg)
    if lm_ckpt:
        ck = torch.load(lm_ckpt, map_location="cpu", weights_only=False)
        n = model.text.load_base_lm(ck["model"] if "model" in ck else ck)
        print(f"text tower: loaded {n} tensors from the base LM {lm_ckpt}")
    if vit_ckpt:
        ck = torch.load(vit_ckpt, map_location="cpu", weights_only=False)
        sd = {k[len("vit."):]: v for k, v in ck["model"].items() if k.startswith("vit.")}
        model.image.vit.load_state_dict(sd)
        print(f"image tower: loaded {len(sd)} ViT tensors from {vit_ckpt}")
    return model.to(device)


def load_trained(C, path: str | None, device, name: str = "final.pt"):
    p = require_ckpt(TRACK, name, path)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if "func" in ck.get("args", {}):          # early checkpoints pickled the argparse handler; drop it
        del ck["args"]["func"]
        torch.save(ck, p)
    cfg = C.CLIPConfig(**ck["config"])
    model = C.DualEncoder(cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, ck, p


@torch.no_grad()
def encode_images(model, imgs_u8_iter, C, device, crop: int) -> torch.Tensor:
    """uint8 batches ``(B, S, S, 3)`` → center crop → normalised embeddings, concatenated."""
    out = []
    for imgs in imgs_u8_iter:
        x = to_pixels(center_crop(imgs.to(device), crop), C)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(model.encode_image(x))
    return torch.cat(out)


@torch.no_grad()
def encode_captions(model, caps: list[list[int]], C, device, max_len: int, bs: int = 1024) -> torch.Tensor:
    out = []
    for s in range(0, len(caps), bs):
        ids = C.pad_captions(caps[s:s + bs], max_len, EOT).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(model.encode_text(ids))
    return torch.cat(out)


def _image_batches(data: PairData, idx: np.ndarray, bs: int):
    for s in range(0, len(idx), bs):
        yield data.image_batch(idx[s:s + bs])


@torch.no_grad()
def retrieval_eval(model, data: PairData, C, device, crop: int, max_len: int, n_images: int | None = None):
    """R@K both ways on the first ``n_images`` val images and ALL their captions."""
    n = data.num_images if n_images is None else min(n_images, data.num_images)
    idx = np.arange(n)
    img = encode_images(model, _image_batches(data, idx, 500), C, device, crop)
    cap_idx = [j for i in idx for j in data.captions_of(i)]
    txt = encode_captions(model, [data.caption(j) for j in cap_idx], C, device, max_len)
    t2i_map = torch.tensor([data.cap_img[j] for j in cap_idx], device=device)
    return C.retrieval_metrics(img, txt, t2i_map), (img, txt, t2i_map, cap_idx)


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #


def cmd_train(args):
    C = _impl(args.impl)
    _seed_all(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("train needs a GPU")
    device = torch.device("cuda")
    root = Path(args.data)
    require_file(root / "train_images.npy", "prepared 128 px COCO", PREP_HINT)
    train, val = PairData(root, "train"), PairData(root, "val")
    out = run_dir(TRACK, args.out) if "/" not in args.out else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = C.CLIPConfig(embed_dim=args.embed_dim, pool=args.pool, loss=args.loss, max_text_len=args.max_text_len)
    lm_ckpt = None if args.no_lm_init else str(require_ckpt("base", "tinystories.pt", args.lm_ckpt))
    model = build_model(C, cfg, device, lm_ckpt, args.init_vit)
    n_img = sum(p.numel() for p in model.image.parameters())
    n_txt = sum(p.numel() for p in model.text.parameters())
    print(f"image tower {n_img / 1e6:.1f}M params, text tower {n_txt / 1e6:.1f}M, embed {cfg.embed_dim}, loss {cfg.loss}")

    steps_per_epoch = train.num_images // args.batch
    total = args.steps if args.steps else int(args.epochs * steps_per_epoch)
    warmup = args.warmup if args.warmup is not None else max(50, int(0.05 * total))
    eval_every = args.eval_every or max(args.log_every, (total // 10) // args.log_every * args.log_every)
    eval_every = max(args.log_every, eval_every // args.log_every * args.log_every)   # evals happen on log steps

    def groups(module, lr):
        decay = [p for p in module.parameters() if p.ndim >= 2]
        no_decay = [p for p in module.parameters() if p.ndim < 2]
        return [{"params": decay, "weight_decay": args.wd, "lr": lr, "base_lr": lr},
                {"params": no_decay, "weight_decay": 0.0, "lr": lr, "base_lr": lr}]

    pg = groups(model.image, args.lr) + groups(model.text, args.lr * args.lr_text_mult)
    pg.append({"params": [model.logit_scale, model.logit_bias], "weight_decay": 0.0, "lr": args.lr, "base_lr": args.lr})
    opt = torch.optim.AdamW(pg, betas=(0.9, 0.98), eps=1e-6)

    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        print(f"resumed from {args.resume} at step {step}")

    q: Queue = Queue(maxsize=6)
    stop = threading.Event()
    th = threading.Thread(target=_prefetch, args=(train, args.batch, C, cfg.max_text_len, args.seed + step, q, stop),
                          daemon=True)
    th.start()
    gen = torch.Generator(device=device).manual_seed(args.seed)
    log = open(out / "metrics.jsonl", "a")
    plain_args = {k: _portable(v) for k, v in vars(args).items() if k != "func"}

    def quick_eval():
        model.eval()
        m, _ = retrieval_eval(model, val, C, device, args.crop, cfg.max_text_len, n_images=args.quick_eval_images)
        model.train()
        return m

    def save(name: str, with_opt: bool):
        ck = {"model": model.state_dict(), "config": cfg.to_dict(), "args": plain_args, "step": step}
        if with_opt:
            ck["optimizer"] = opt.state_dict()
        torch.save(ck, out / name)

    print(f"{total} steps of batch {args.batch} ({total * args.batch / train.num_images:.1f} epochs), "
          f"warmup {warmup}, lr {args.lr} (text x{args.lr_text_mult}), eval every {eval_every} → {out}", flush=True)
    model.train()
    t0 = time.time()
    run_loss, run_n = 0.0, 0
    while step < total:
        lr_scale = lr_cosine_schedule(step, 1.0, args.min_lr_frac, warmup, total)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_scale
        imgs, ids = q.get()
        imgs = imgs.to(device, non_blocking=True)
        ids = ids.to(device, non_blocking=True)
        pixels = to_pixels(random_crop_flip(imgs, args.crop, gen), C)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            img, txt = model(pixels, ids)
        loss = model.loss(img, txt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        step += 1
        run_loss += loss.item()
        run_n += 1
        if step % args.log_every == 0 or step == total:
            el = time.time() - t0
            rec = {"step": step, "samples": step * args.batch, "loss": run_loss / run_n, "lr": args.lr * lr_scale,
                   "logit_scale": model.scale().item(), "logit_bias": model.logit_bias.item(), "time": el}
            print(f"step {step}/{total}  loss {rec['loss']:.4f}  scale {rec['logit_scale']:.1f}  "
                  f"bias {rec['logit_bias']:.2f}  lr {rec['lr']:.2e}  {step * args.batch / el:.0f} pairs/s  {el / 60:.1f} min",
                  flush=True)
            run_loss, run_n = 0.0, 0
            if step % eval_every == 0 or step == total:
                m = quick_eval()
                rec.update(m)
                print(f"   val[{args.quick_eval_images}]  t2i R@1 {m['t2i_R@1']:.3f} R@5 {m['t2i_R@5']:.3f}   "
                      f"i2t R@1 {m['i2t_R@1']:.3f} R@5 {m['i2t_R@5']:.3f}", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if args.save_every and step % args.save_every == 0 and step < total:
            save("ckpt.pt", with_opt=True)
    stop.set()
    save("final.pt", with_opt=False)
    print(f"saved {out / 'final.pt'} after {(time.time() - t0) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #


def _cifar_batches(x: np.ndarray, size: int, bs: int = 1000):
    """32 px CIFAR → ``size`` px uint8 batches (bilinear upsample), as ``(B, S, S, 3)``."""
    import torch.nn.functional as F
    for s in range(0, len(x), bs):
        t = torch.from_numpy(x[s:s + bs]).permute(0, 3, 1, 2).float()
        t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
        yield t.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)


@torch.no_grad()
def cifar_eval(model, C, device, crop: int, max_len: int, tok, cifar: Path, knn_k: int = 20, probe_steps: int = 500):
    """Zero-shot (prompt ensemble), kNN and linear probe on CIFAR-10 test, train features from the
    50k train images. Returns a flat dict."""
    xtr, ytr = np.load(cifar / "train_x.npy"), torch.from_numpy(np.load(cifar / "train_y.npy")).to(device)
    xte, yte = np.load(cifar / "test_x.npy"), torch.from_numpy(np.load(cifar / "test_y.npy")).to(device)
    ftr = encode_images(model, _cifar_batches(xtr, crop), C, device, crop)
    fte = encode_images(model, _cifar_batches(xte, crop), C, device, crop)

    def tokenize(strings):
        return C.pad_captions([tok.encode(s) for s in strings], max_len, EOT).to(device)

    W = C.zero_shot_weights(model.encode_text, tokenize, CIFAR_CLASSES, TEMPLATES)
    zs = C.zero_shot_predict(fte, W, model.scale())
    knn = C.knn_predict(ftr, ytr, fte, knn_k, len(CIFAR_CLASSES))
    with torch.enable_grad():
        head = C.fit_linear_probe(ftr, ytr, len(CIFAR_CLASSES), steps=probe_steps)
    probe = head(fte).argmax(-1)
    per_class = [(zs.argmax(-1)[yte == c] == c).float().mean().item() for c in range(len(CIFAR_CLASSES))]
    return {"cifar_zero_shot": (zs.argmax(-1) == yte).float().mean().item(),
            "cifar_knn": (knn == yte).float().mean().item(),
            "cifar_linear_probe": (probe == yte).float().mean().item(),
            "cifar_zero_shot_per_class": dict(zip(CIFAR_CLASSES, per_class))}


@torch.no_grad()
def cmd_eval(args):
    C = _impl(args.impl)
    set_threads()
    _seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.data)
    require_file(root / "val_images.npy", "prepared 128 px COCO", PREP_HINT)
    val = PairData(root, "val")
    if args.random_init:
        cfg = C.CLIPConfig(loss=args.loss, pool=args.pool, embed_dim=args.embed_dim)
        model = build_model(C, cfg, device, str(require_ckpt("base", "tinystories.pt")), None).eval()
        label, step = "random init (step 0: random ViT, base-LM text tower)", 0
        ck_path = None
    else:
        model, cfg, ck, ck_path = load_trained(C, args.ckpt, device)
        label, step = _portable(str(ck_path)), ck.get("step", -1)
    print(f"model: {label}  (step {step}, loss {cfg.loss})")
    t0 = time.time()
    m, _ = retrieval_eval(model, val, C, device, args.crop, cfg.max_text_len, n_images=args.n_images)
    res = {"checkpoint": label, "step": step, "loss": cfg.loss, "n_images": min(args.n_images or val.num_images, val.num_images),
           "n_captions": int(sum(len(val.captions_of(i)) for i in range(min(args.n_images or val.num_images, val.num_images)))),
           "logit_scale": model.scale().item(), "logit_bias": model.logit_bias.item(), **m}
    print(f"COCO val retrieval on {res['n_images']} images / {res['n_captions']} captions ({time.time() - t0:.0f}s):")
    print(f"  text→image  R@1 {m['t2i_R@1']:.3f}  R@5 {m['t2i_R@5']:.3f}  R@10 {m['t2i_R@10']:.3f}  median rank {m['t2i_median_rank']:.0f}")
    print(f"  image→text  R@1 {m['i2t_R@1']:.3f}  R@5 {m['i2t_R@5']:.3f}  R@10 {m['i2t_R@10']:.3f}  median rank {m['i2t_median_rank']:.0f}")
    print(f"  chance level: text→image R@1 = 1/{res['n_images']} = {1 / res['n_images']:.4f}")
    if not args.skip_cifar:
        cifar = Path(args.cifar)
        require_file(cifar / "test_x.npy", "CIFAR-10", PREP_HINT)
        t0 = time.time()
        c = cifar_eval(model, C, device, args.crop, cfg.max_text_len, _tokenizer(), cifar)
        res.update(c)
        print(f"CIFAR-10 test (10,000 images, 10 classes, chance 0.10) ({time.time() - t0:.0f}s):")
        print(f"  zero-shot {c['cifar_zero_shot']:.3f}   kNN(k=20, 50k train) {c['cifar_knn']:.3f}   "
              f"linear probe {c['cifar_linear_probe']:.3f}")
        print("  zero-shot per class: " + "  ".join(f"{k} {v:.2f}" for k, v in c["cifar_zero_shot_per_class"].items()))
    out = Path(args.json) if args.json else (ck_path.parent / "eval.json" if ck_path else None)
    if out:
        out.write_text(json.dumps(res, indent=1))
        print(f"wrote {out}")
    return res


# --------------------------------------------------------------------------- #
# play
# --------------------------------------------------------------------------- #


def _slug(s: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:n] or "query"


def _ckpt_tag(p: Path) -> str:
    st = p.stat()
    return hashlib.md5(f"{p.resolve()}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()[:8]


@torch.no_grad()
def build_gallery(model, cfg, C, device, data: PairData, n: int, ckpt: Path, crop: int) -> dict:
    """Embeddings of the first ``n`` held-out val images and all their captions, cached under
    ``data/clip/play/`` keyed by the checkpoint, so repeated ``play`` calls are instant."""
    PLAY_DIR.mkdir(parents=True, exist_ok=True)
    cache = PLAY_DIR / f"gallery_{n}_{_ckpt_tag(ckpt)}.pt"
    if cache.exists():
        return torch.load(cache, map_location=device, weights_only=False)
    t0 = time.time()
    idx = np.arange(min(n, data.num_images))
    img = encode_images(model, _image_batches(data, idx, 250), C, device, crop)
    cap_idx = [j for i in idx for j in data.captions_of(i)]
    txt = encode_captions(model, [data.caption(j) for j in cap_idx], C, device, cfg.max_text_len, bs=500)
    g = {"img": img.cpu(), "txt": txt.cpu(), "cap_idx": torch.tensor(cap_idx), "n": len(idx),
         "cap_img": torch.tensor([int(data.cap_img[j]) for j in cap_idx])}
    torch.save(g, cache)
    print(f"(encoded a gallery of {len(idx)} images / {len(cap_idx)} captions in {time.time() - t0:.0f}s → {cache})")
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in g.items()}


def _cap_text(data: PairData, j: int) -> str:
    """Caption text from val_meta (exact), falling back to decoding the BPE ids."""
    if data.meta is not None:
        return data.meta["texts"][j]
    return _tokenizer().decode(data.caption(j))


def _load_image_u8(path: str, size: int) -> torch.Tensor:
    """Any image → short side ``size`` → center square → ``(1, size, size, 3)`` uint8."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    im = im.crop((left, top, left + size, top + size))
    return torch.from_numpy(np.array(im))[None]


def _thumb(arr: np.ndarray, size: int):
    from PIL import Image
    return Image.fromarray(np.ascontiguousarray(arr)).resize((size, size), Image.LANCZOS)


def render_text_query(query: str, thumbs, sims: list[float], hits: list[bool], out: Path, n_gallery: int,
                      thumb: int = 176, gap: int = 12) -> None:
    """Amber INPUT = the text; green OUTPUT = the top-k images with their cosine similarity; the
    caption's own image (if it is among them) gets a green outline."""
    from PIL import Image, ImageDraw
    from nano_everything.core.media_labels import BG, FG, OUTPUT_COLOR, font, io_banner, with_banner
    k = len(thumbs)
    width = max(640, k * (thumb + gap) + gap)
    row = Image.new("RGB", (width, thumb + 2 * gap + 44), BG)
    d = ImageDraw.Draw(row)
    f, fs = font(16, bold=True), font(13)
    for i, (t, s, h) in enumerate(zip(thumbs, sims, hits)):
        x = gap + i * (thumb + gap)
        row.paste(t.resize((thumb, thumb)), (x, gap))
        if h:
            d.rectangle([x - 3, gap - 3, x + thumb + 2, gap + thumb + 2], outline=OUTPUT_COLOR, width=4)
        d.text((x, gap + thumb + 6), f"#{i + 1}  sim {s:.3f}", fill=FG, font=f)
        d.text((x, gap + thumb + 26), "the caption's own image" if h else "", fill=OUTPUT_COLOR, font=fs)
    banner = io_banner(width, query, output=f"top-{k} of {n_gallery} held-out COCO images (cosine similarity)")
    with_banner(row, banner).save(out)


def render_image_query(img_u8: np.ndarray, lines: list[tuple[str, float, bool]], out: Path, header: str,
                       size: int = 256, width: int = 1040) -> None:
    """Amber INPUT = the image (left); green OUTPUT = ranked captions (right)."""
    from PIL import Image, ImageDraw
    from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font
    f, fb, fs = font(15), font(16, bold=True), font(13)
    pad = 16
    h = max(size + 2 * pad + 30, 2 * pad + 30 + len(lines) * 26)
    im = Image.new("RGB", (width, h), BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([pad, pad, pad + 70, pad + 24], radius=12, fill=INPUT_COLOR)
    d.text((pad + 35, pad + 12), "INPUT", fill=(12, 14, 18), font=fs, anchor="mm")
    im.paste(_thumb(img_u8, size), (pad, pad + 30))
    x = pad + size + 2 * pad
    d.rounded_rectangle([x, pad, x + 80, pad + 24], radius=12, fill=OUTPUT_COLOR)
    d.text((x + 40, pad + 12), "OUTPUT", fill=(12, 14, 18), font=fs, anchor="mm")
    d.text((x + 90, pad + 3), header, fill=DIM, font=fs)
    y = pad + 34
    for i, (text, s, hit) in enumerate(lines):
        col = OUTPUT_COLOR if hit else FG
        d.text((x, y), f"{i + 1:>2}. {s:+.3f}", fill=DIM if not hit else OUTPUT_COLOR, font=fb)
        d.text((x + 110, y), (text[:72] + "…") if len(text) > 73 else text, fill=col, font=f)
        y += 26
    im.save(out)


def render_zero_shot(img_u8: np.ndarray, labels: list[str], probs: list[float], out: Path, size: int = 256,
                     width: int = 820) -> None:
    from PIL import Image, ImageDraw
    from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font
    f, fs = font(15), font(13)
    pad = 16
    h = max(size + 2 * pad + 30, 2 * pad + 30 + len(labels) * 30)
    im = Image.new("RGB", (width, h), BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([pad, pad, pad + 70, pad + 24], radius=12, fill=INPUT_COLOR)
    d.text((pad + 35, pad + 12), "INPUT", fill=(12, 14, 18), font=fs, anchor="mm")
    im.paste(_thumb(img_u8, size), (pad, pad + 30))
    x = pad + size + 2 * pad
    d.rounded_rectangle([x, pad, x + 80, pad + 24], radius=12, fill=OUTPUT_COLOR)
    d.text((x + 40, pad + 12), "OUTPUT", fill=(12, 14, 18), font=fs, anchor="mm")
    d.text((x + 90, pad + 3), f"zero-shot over {len(labels)} labels, {len(TEMPLATES)} prompt templates", fill=DIM, font=fs)
    y = pad + 34
    bar_x, bar_w = x + 130, width - (x + 130) - pad - 60
    order = sorted(range(len(labels)), key=lambda i: -probs[i])
    for i in order:
        d.text((x, y + 2), labels[i][:14], fill=FG, font=f)
        d.rectangle([bar_x, y + 4, bar_x + bar_w, y + 20], fill=(40, 46, 56))
        d.rectangle([bar_x, y + 4, bar_x + int(bar_w * probs[i]), y + 20], fill=OUTPUT_COLOR if i == order[0] else (120, 140, 160))
        d.text((bar_x + bar_w + 8, y + 2), f"{100 * probs[i]:.1f}%", fill=FG, font=f)
        y += 30
    im.save(out)


@torch.no_grad()
def cmd_play(args):
    C = _impl(args.impl)
    set_threads()
    _seed_all(args.seed)
    if not (args.text or args.image or args.zeroshot or args.demo):
        raise SystemExit("pass --text \"...\", --image <file>, --zeroshot <file> --labels a,b,c, or --demo N")
    device = torch.device(args.device if args.device != "auto" else "cpu")
    model, cfg, ck, ck_path = load_trained(C, args.ckpt, device)
    root = Path(args.data)
    require_file(root / "val_images.npy", "prepared 128 px COCO (the held-out gallery)", PREP_HINT)
    val = PairData(root, "val")
    tok = _tokenizer()
    PLAY_DIR.mkdir(parents=True, exist_ok=True)
    print(f"checkpoint: {ck_path}  (step {ck.get('step', '?')}, {cfg.loss} loss, logit scale {model.scale().item():.1f})")

    def encode_text(strings: list[str]) -> torch.Tensor:
        return model.encode_text(C.pad_captions([tok.encode(s) for s in strings], cfg.max_text_len, EOT).to(device))

    def file_of(i: int) -> str:
        return val.meta["files"][i] if val.meta else f"val image {i}"

    if args.text or args.image or args.demo:
        g = build_gallery(model, cfg, C, device, val, args.gallery, ck_path, args.crop)

    if args.text:
        q = encode_text([args.text])[0]
        sims = g["img"] @ q
        top = sims.topk(args.topk)
        print(f"\nquery: \"{args.text}\"   →  top-{args.topk} of {g['n']} held-out COCO val images")
        thumbs, hits = [], []
        for r, (s, i) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
            ref = _cap_text(val, val.captions_of(i)[0])
            print(f"  #{r + 1}  sim {s:.3f}  {file_of(i)}   (a reference caption: {ref})")
            thumbs.append(_thumb(val.images[i], 176))
            hits.append(False)
        out = PLAY_DIR / f"text_{_slug(args.text)}.png"
        render_text_query(args.text, thumbs, top.values.tolist(), hits, out, g["n"])
        print(f"wrote {out}")

    def nearest_captions(img_u8: torch.Tensor, own_image: int | None, title: str, out: Path):
        e = encode_images(model, [img_u8], C, device, args.crop)[0]
        sims = g["txt"] @ e
        top = sims.topk(args.topk)
        lines = []
        print(f"\n{title}  →  top-{args.topk} of {len(sims)} held-out captions")
        for r, (s, k) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
            j = int(g["cap_idx"][k])
            hit = own_image is not None and int(g["cap_img"][k]) == own_image
            text = _cap_text(val, j)
            print(f"  #{r + 1}  sim {s:.3f}  {text}" + ("   ← one of this image's own captions" if hit else ""))
            lines.append((text, s, hit))
        if own_image is not None:
            t2i_rank = int((sims[g["cap_img"] == own_image].max() < sims).sum())
            print(f"  best own caption ranks #{t2i_rank + 1} of {len(sims)}")
        render_image_query(img_u8[0].numpy(), lines, out, f"nearest of {len(sims)} held-out captions")
        print(f"wrote {out}")

    if args.image:
        p = Path(args.image)
        if not p.is_file():
            raise SystemExit(f"image not found: {p}")
        own = val.meta["files"].index(p.name) if (val.meta and p.name in val.meta["files"]) else None
        own = own if (own is not None and own < g["n"]) else None
        nearest_captions(_load_image_u8(str(p), val.size), own, f"image: {p}", PLAY_DIR / f"image_{_slug(p.stem)}.png")

    if args.demo:
        rng = random.Random(args.seed)
        for i in rng.sample(range(g["n"]), args.demo):
            nearest_captions(val.image_batch(np.array([i])), i, f"held-out image {file_of(i)}",
                             PLAY_DIR / f"demo_{Path(file_of(i)).stem}.png")

    if args.zeroshot:
        p = Path(args.zeroshot)
        if not p.is_file():
            raise SystemExit(f"image not found: {p}")
        labels = [s.strip() for s in args.labels.split(",") if s.strip()]
        if len(labels) < 2:
            raise SystemExit("--labels needs at least two comma-separated class names")
        img_u8 = _load_image_u8(str(p), val.size)
        e = encode_images(model, [img_u8], C, device, args.crop)
        W = C.zero_shot_weights(encode_text, lambda ss: ss, labels, TEMPLATES)   # encode_text tokenises itself
        probs = C.zero_shot_predict(e, W, model.scale())[0].tolist()
        print(f"\nzero-shot: {p}  over {labels}")
        for i in sorted(range(len(labels)), key=lambda i: -probs[i]):
            print(f"  {labels[i]:<16} {100 * probs[i]:5.1f}%")
        out = PLAY_DIR / f"zeroshot_{_slug(p.stem)}.png"
        render_zero_shot(img_u8[0].numpy(), labels, probs, out)
        print(f"wrote {out}")


# --------------------------------------------------------------------------- #
# plots for the handout
# --------------------------------------------------------------------------- #

SERIES = ["#257de0", "#f47230", "#00b894"]        # categorical slots 1-3, fixed order


def _read_metrics(run: str) -> list[dict]:
    p = (data_dir(TRACK) / "runs" / run / "metrics.jsonl") if "/" not in run else Path(run) / "metrics.jsonl"
    return [json.loads(line) for line in open(p)] if p.exists() else []


def cmd_plots(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    DOCS_SAMPLES.mkdir(parents=True, exist_ok=True)

    def style(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)

    # 1. CLIP vs SigLIP at the same batch: loss (own scale per objective) and the learned temperature
    runs = [(r, _read_metrics(r)) for r in args.curves]
    runs = [(r, m) for r, m in runs if m]
    if runs:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for k, (name, m) in enumerate(runs):
            col = SERIES[k % 3]
            xs = [r["samples"] / 1e6 for r in m]
            axes[0].plot(xs, [r["loss"] for r in m], color=col, linewidth=2)
            axes[0].annotate(name, (xs[-1], m[-1]["loss"]), textcoords="offset points", xytext=(4, 0), fontsize=9, color=col)
            axes[1].plot(xs, [r["logit_scale"] for r in m], color=col, linewidth=2)
            axes[1].annotate(name, (xs[-1], m[-1]["logit_scale"]), textcoords="offset points", xytext=(4, 0), fontsize=9, color=col)
        axes[0].set_title("training loss (each objective on its own scale)", fontsize=10)
        axes[0].set_ylim(bottom=0)
        axes[1].set_title("learned logit scale (1 / temperature)", fontsize=10)
        axes[1].set_ylim(bottom=0)
        for ax in axes:
            ax.set_xlabel("pairs seen (millions)")
            ax.set_xlim(right=ax.get_xlim()[1] * 1.18)
            style(ax)
        fig.tight_layout()
        fig.savefig(DOCS_SAMPLES / "curves_clip_vs_siglip.png", dpi=130)
        print(f"wrote {DOCS_SAMPLES / 'curves_clip_vs_siglip.png'}")

    # 2. batch-size sweep: final text→image R@1 vs batch, one line per objective, from each run's eval.json
    fams: dict[str, list[tuple[int, float, float]]] = {}
    for r in args.sweep:
        p = (data_dir(TRACK) / "runs" / r / "eval.json") if "/" not in r else Path(r) / "eval.json"
        mt = re.search(r"(clip|siglip)_b(\d+)", r)
        if p.exists() and mt:
            e = json.load(open(p))
            fams.setdefault(mt.group(1), []).append((int(mt.group(2)), e["t2i_R@1"], e["i2t_R@1"]))
    if fams:
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        allx = sorted({r[0] for rows in fams.values() for r in rows})
        for k, name in enumerate(("clip", "siglip")):
            rows = sorted(fams.get(name, []))
            if not rows:
                continue
            xs = [r[0] for r in rows]
            ys = [r[1] for r in rows]
            ax.plot(xs, ys, color=SERIES[k], linewidth=2, marker="o", markersize=6)
            ax.annotate({"clip": "CLIP (softmax)", "siglip": "SigLIP (sigmoid)"}[name], (xs[-1], ys[-1]),
                        textcoords="offset points", xytext=(8, -4 if k else 4), fontsize=9, color=SERIES[k])
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8 if k == 0 else -14),
                            fontsize=8, ha="center")
        ax.axhline(1 / 5000, color="#9c9c9c", linewidth=1, linestyle="--")
        ax.annotate("chance (1/5000)", (allx[0] / 1.3, 1 / 5000), textcoords="offset points", xytext=(0, 4), fontsize=8, color="#9c9c9c")
        ax.set_ylim(0, 0.1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(allx)
        ax.set_xticklabels([str(x) for x in allx])
        ax.set_xlabel("contrastive batch size (pairs)")
        ax.set_ylabel("text→image R@1, COCO 5k val")
        ax.set_title("retrieval vs batch size at equal pairs seen (32 epochs)", fontsize=10)
        ax.set_xlim(allx[0] / 1.4, allx[-1] * 2.2)
        style(ax)
        fig.tight_layout()
        fig.savefig(DOCS_SAMPLES / "batch_sweep.png", dpi=130)
        print(f"wrote {DOCS_SAMPLES / 'batch_sweep.png'}")


# --------------------------------------------------------------------------- #


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prep", help="downsample Module 2's 224 px COCO to 128 px and fetch CIFAR-10")
    pp.add_argument("--src", default=str(SRC_DATA), help="Module 2's prepared COCO directory")
    pp.add_argument("--out", default=str(DEFAULT_DATA))
    pp.add_argument("--size", type=int, default=128)
    pp.add_argument("--splits", nargs="+", default=["val", "train"])
    pp.add_argument("--force", action="store_true")
    pp.add_argument("--cifar", default=str(CIFAR_DIR))
    pp.add_argument("--skip-cifar", action="store_true")
    pp.set_defaults(func=cmd_prep)

    pt = sub.add_parser("train")
    pt.add_argument("--data", default=str(DEFAULT_DATA))
    pt.add_argument("--out", default="main", help="run name under $NANO_DATA/clip/runs/, or a full path")
    pt.add_argument("--impl", default="reference", help=IMPL_HELP)
    pt.add_argument("--loss", default="clip", choices=["clip", "siglip"])
    pt.add_argument("--pool", default="map", choices=["map", "mean"])
    pt.add_argument("--embed-dim", type=int, default=256)
    pt.add_argument("--max-text-len", type=int, default=48)
    pt.add_argument("--crop", type=int, default=112)
    pt.add_argument("--batch", type=int, default=512)
    pt.add_argument("--epochs", type=float, default=32.0, help="passes over the 118k training images")
    pt.add_argument("--steps", type=int, default=0, help="overrides --epochs when set")
    pt.add_argument("--lr", type=float, default=5e-4)
    pt.add_argument("--lr-text-mult", type=float, default=0.5, help="text tower lr = lr × this (it starts pretrained)")
    pt.add_argument("--min-lr-frac", type=float, default=0.05)
    pt.add_argument("--wd", type=float, default=0.1)
    pt.add_argument("--warmup", type=int, default=None, help="warmup steps (default 5%% of the run)")
    pt.add_argument("--clip", type=float, default=1.0, help="gradient-norm clip")
    pt.add_argument("--lm-ckpt", default=None, help="base LM checkpoint for the text tower (default data/base/ckpt/tinystories.pt)")
    pt.add_argument("--no-lm-init", action="store_true", help="random text tower")
    pt.add_argument("--init-vit", default=None, help="Module 2 VLM checkpoint whose ViT initialises the image tower")
    pt.add_argument("--quick-eval-images", type=int, default=1000)
    pt.add_argument("--eval-every", type=int, default=0, help="steps (default: 10 times per run)")
    pt.add_argument("--save-every", type=int, default=2000)
    pt.add_argument("--log-every", type=int, default=50)
    pt.add_argument("--resume", default=None, help="ckpt.pt with optimizer state")
    pt.add_argument("--seed", type=int, default=0)
    pt.set_defaults(func=cmd_train)

    pe = sub.add_parser("eval")
    pe.add_argument("--ckpt", default=DEFAULT_CKPT)
    pe.add_argument("--impl", default="reference", help=IMPL_HELP)
    pe.add_argument("--data", default=str(DEFAULT_DATA))
    pe.add_argument("--cifar", default=str(CIFAR_DIR))
    pe.add_argument("--skip-cifar", action="store_true")
    pe.add_argument("--crop", type=int, default=112)
    pe.add_argument("--n-images", type=int, default=None, help="val images to use (default all 5000)")
    pe.add_argument("--random-init", action="store_true", help="evaluate the step-0 model instead of a checkpoint")
    pe.add_argument("--loss", default="clip", help="(with --random-init) objective, sets the temperature init")
    pe.add_argument("--pool", default="map")
    pe.add_argument("--embed-dim", type=int, default=256)
    pe.add_argument("--json", default=None, help="where to write the results (default eval.json beside the checkpoint)")
    pe.add_argument("--seed", type=int, default=0)
    pe.set_defaults(func=cmd_eval)

    pl = sub.add_parser("play")
    pl.add_argument("--ckpt", default=DEFAULT_CKPT)
    pl.add_argument("--impl", default="reference", help=IMPL_HELP)
    pl.add_argument("--data", default=str(DEFAULT_DATA))
    pl.add_argument("--text", default=None, help="retrieve the top-k gallery images for this text")
    pl.add_argument("--image", default=None, help="retrieve the nearest gallery captions for this image file")
    pl.add_argument("--zeroshot", default=None, help="image file to classify among --labels")
    pl.add_argument("--labels", default="cat,dog,bird,horse,car,bus,airplane,boat,pizza,person", help="comma-separated class names")
    pl.add_argument("--demo", type=int, default=0, help="N random held-out images → nearest captions")
    pl.add_argument("--gallery", type=int, default=1000, help="held-out COCO val images in the gallery")
    pl.add_argument("--topk", type=int, default=5)
    pl.add_argument("--crop", type=int, default=112)
    pl.add_argument("--device", default="auto", help="cpu (default) or cuda")
    pl.add_argument("--seed", type=int, default=0)
    pl.set_defaults(func=cmd_play)

    pf = sub.add_parser("plots")
    pf.add_argument("--curves", nargs="*", default=["clip_b512", "siglip_b512"])
    pf.add_argument("--sweep", nargs="*", default=["clip_b128", "clip_b512", "clip_b2048", "siglip_b128", "siglip_b512", "siglip_b2048"])
    pf.set_defaults(func=cmd_plots)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
