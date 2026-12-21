"""Train / evaluate / play the VQ tokenizer and the Janus-style unified AR image model (modules/14_arimg/README.md).

Data: the 64x64 COCO tensors + TinyStories-BPE captions written by ``python -m nano_everything.imggen.prepare``
(Module 4), read from ``$NANO_DATA/imggen/coco64``. Everything this module writes goes under ``$NANO_DATA/arimg``.

    # 1. the image tokenizer (~25 min on one H200 for 30k steps)
    python -m nano_everything.arimg.train train-tokenizer --run tok1024 --codebook 1024 --steps 30000
    # 2. the unified model (text→image + image→text); tokenizes the dataset on first use (~1 min)
    python -m nano_everything.arimg.train train --run unified --tokenizer data/arimg/runs/tok1024/ckpt.pt --steps 60000
    python -m nano_everything.arimg.train train --run gen_only --no-understanding --steps 60000
    # 3. numbers (bits/token, judge-captioned generation, understanding BLEU, colour templates)
    python -m nano_everything.arimg.train eval --ckpt data/arimg/runs/unified/ckpt.pt
    # 4. play (defaults to the released checkpoints under data/arimg/ckpt/)
    python -m nano_everything.arimg.train play --text "a red bus on a city street" --cfg 3 --seed 0
    python -m nano_everything.arimg.train play --image photo.jpg          # caption it (understanding path)
    python -m nano_everything.arimg.train play --recon photo.jpg          # VQ round trip
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from nano_everything.arimg import reference as R
from nano_everything.core.modules import Tokenizer, lr_cosine_schedule
from nano_everything.core.paths import (TOKENIZER_MERGES, TOKENIZER_VOCAB, ckpt_path, data_dir, require_ckpt, require_file,
                                run_dir, set_threads)

DATA = data_dir("imggen") / "coco64"                 # Module 4's prepared COCO (read-only here)
ROOT = data_dir("arimg")
RUNS = ROOT / "runs"
TOK_CKPT = str(ckpt_path("arimg", "tokenizer.pt"))   # released tokenizer
UNI_CKPT = str(ckpt_path("arimg", "unified.pt"))     # released unified model
BASE_LM = str(ckpt_path("base", "tinystories.pt"))
VLM_CKPT = str(ckpt_path("vlm", "final.pt"))         # Module 2: understanding encoder + automatic judge
VOCAB, MERGES = str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES)
EOS = 256
PREP_HINT = "python -m nano_everything.imggen.prepare   (Module 4's data step; needs COCO 2017 under $NANO_DATA/vlm/raw)"


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _text_tokenizer() -> Tokenizer:
    return Tokenizer.from_files(VOCAB, MERGES, special_tokens=["<|endoftext|>"])


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #


class Coco64:
    """One split of Module 4's 64x64 COCO: images as uint8 on the device, captions as token lists."""

    def __init__(self, split: str, device) -> None:
        require_file(DATA / f"{split}_images.npy", f"the prepared 64x64 COCO data ({split})", PREP_HINT)
        self.images = torch.from_numpy(np.load(DATA / f"{split}_images.npy")).to(device)    # (N, 64, 64, 3)
        self.cap_ids = np.load(DATA / f"{split}_cap_ids.npy")
        self.cap_off = np.load(DATA / f"{split}_cap_offsets.npy")
        self.cap_img = np.load(DATA / f"{split}_cap_img.npy")
        self.meta = json.load(open(DATA / f"{split}_meta.json"))
        self.img_caps: list[list[int]] = [[] for _ in range(len(self.images))]
        for m, i in enumerate(self.cap_img):
            self.img_caps[i].append(m)
        self.device = device

    def __len__(self) -> int:
        return len(self.images)

    def caption_tokens(self, cap_idx: int) -> list[int]:
        return self.cap_ids[self.cap_off[cap_idx]:self.cap_off[cap_idx + 1]].tolist()

    def caption_text(self, cap_idx: int) -> str:
        return self.meta["captions"][cap_idx]

    def references(self, img_idx: int) -> list[str]:
        return [self.meta["captions"][m] for m in self.img_caps[img_idx]]

    def pixels(self, idx: torch.Tensor, flip: torch.Tensor | None = None) -> torch.Tensor:
        """uint8 → float ``(B, 3, 64, 64)`` in [-1, 1], optionally flipped per row."""
        imgs = self.images[idx].permute(0, 3, 1, 2).float() / 127.5 - 1
        if flip is not None:
            imgs = torch.where(flip.to(imgs.device)[:, None, None, None], imgs.flip(-1), imgs)
        return imgs

    def random_captions(self, idx: torch.Tensor, rng: np.random.Generator) -> list[list[int]]:
        return [self.caption_tokens(rng.choice(self.img_caps[int(i)])) for i in idx.tolist()]


def tokens_dir(tokenizer_ckpt: str) -> Path:
    """Where the pre-computed codes of a tokenizer live: ``$NANO_DATA/arimg/tokens/<run or file stem>``."""
    p = Path(tokenizer_ckpt).resolve()
    name = p.parent.name if p.name == "ckpt.pt" else p.stem
    return ROOT / "tokens" / name


def load_tokenizer(path: str, device) -> tuple[R.VQTokenizer, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = R.TokenizerConfig(**{**ck["cfg"], "channels": tuple(ck["cfg"]["channels"])})
    tok = R.VQTokenizer(cfg).to(device)
    tok.load_state_dict(ck["model"])
    tok.eval()
    tok.vq._inited_cache = True
    return tok, ck


@torch.no_grad()
def encode_split(tok: R.VQTokenizer, data: Coco64, flip: bool, batch: int = 1024) -> np.ndarray:
    out = []
    for s in range(0, len(data), batch):
        idx = torch.arange(s, min(len(data), s + batch), device=data.device)
        imgs = data.pixels(idx, torch.ones(len(idx), dtype=torch.bool) if flip else None)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=data.device.type == "cuda"):
            out.append(tok.encode(imgs).to(torch.int16).cpu())
    return torch.cat(out).numpy()


def ensure_tokens(tokenizer_ckpt: str, device) -> Path:
    """Encode train (plain + flipped) and val once with the tokenizer; cached as int16 arrays."""
    d = tokens_dir(tokenizer_ckpt)
    if (d / "val.npy").exists() and (d / "train.npy").exists() and (d / "train_flip.npy").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    tok, ck = load_tokenizer(tokenizer_ckpt, device)
    t0 = time.time()
    for split in ("val", "train"):
        data = Coco64(split, device)
        np.save(d / f"{split}.npy", encode_split(tok, data, flip=False))
        if split == "train":
            np.save(d / "train_flip.npy", encode_split(tok, data, flip=True))
        del data
        torch.cuda.empty_cache() if device.type == "cuda" else None
    json.dump({"tokenizer": str(Path(tokenizer_ckpt).resolve()), "codebook_size": ck["cfg"]["codebook_size"],
               "grid": int(np.load(d / "val.npy", mmap_mode="r").shape[1])}, open(d / "info.json", "w"))
    print(f"tokenized train + val with {tokenizer_ckpt} in {time.time() - t0:.0f}s → {d}", flush=True)
    return d


# --------------------------------------------------------------------------- #
# images → PNG helpers
# --------------------------------------------------------------------------- #


def to_uint8(img: torch.Tensor) -> np.ndarray:
    """``(3, H, W)`` in [-1, 1] → ``(H, W, 3)`` uint8."""
    return ((img.detach().float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def save_rows_png(path: str | Path, rows: list[list[torch.Tensor]], captions: list[str], upscale: int = 3,
                  headers: list[str] | None = None) -> None:
    """Grid PNG: one row per entry, tiles side by side, caption under each row."""
    from PIL import Image, ImageDraw

    from nano_everything.core.media_labels import BG, FG, font
    h, w = rows[0][0].shape[-2:]
    hs, ws, pad, text_h, head_h = h * upscale, w * upscale, 6, 18, 20 if headers else 0
    n_cols = len(rows[0])
    width = max(n_cols * (ws + pad) + pad, 720)                  # room for the caption line
    sheet = Image.new("RGB", (width, head_h + len(rows) * (hs + text_h + pad) + pad), BG)
    d = ImageDraw.Draw(sheet)
    f = font(13)
    if headers:
        for j, hd in enumerate(headers):
            d.text((pad + j * (ws + pad), 3), hd, fill=FG, font=f)
    for i, (tiles, cap) in enumerate(zip(rows, captions)):
        y = head_h + pad + i * (hs + text_h + pad)
        for j, t in enumerate(tiles):
            sheet.paste(Image.fromarray(to_uint8(t)).resize((ws, hs), Image.NEAREST), (pad + j * (ws + pad), y))
        d.text((pad, y + hs + 2), cap[:110], fill=FG, font=f)
    sheet.save(path)


# --------------------------------------------------------------------------- #
# train-tokenizer
# --------------------------------------------------------------------------- #


@torch.no_grad()
def eval_tokenizer(tok: R.VQTokenizer, val: Coco64, n: int, batch: int = 500) -> dict:
    """PSNR / SSIM of the VQ round trip on the first ``n`` val images, codebook usage and perplexity."""
    tok.eval()
    ps, ss, codes_all = [], [], []
    for s in range(0, n, batch):
        idx = torch.arange(s, min(n, s + batch), device=val.device)
        imgs = val.pixels(idx)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=val.device.type == "cuda"):
            codes = tok.encode(imgs)
            rec = tok.decode(codes).float()
        ps.append(R.psnr(rec, imgs))
        ss.append(R.ssim(rec, imgs))
        codes_all.append(codes.cpu())
    codes_all = torch.cat(codes_all)
    usage, ppl = R.codebook_usage(codes_all, tok.cfg.codebook_size)
    return {"psnr": float(torch.cat(ps).mean()), "ssim": float(torch.cat(ss).mean()), "usage": usage, "perplexity": ppl,
            "n": n}


def train_tokenizer(args) -> None:
    set_threads()
    _seed_all(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("train-tokenizer needs a GPU")
    device = torch.device("cuda")
    out = run_dir("arimg", args.run)
    train, val = Coco64("train", device), Coco64("val", device)
    cfg = R.TokenizerConfig(channels=tuple(int(c) for c in args.channels.split(",")), code_dim=args.code_dim,
                            codebook_size=args.codebook, ema_decay=args.ema_decay, beta=args.beta)
    tok = R.VQTokenizer(cfg).to(device)
    n_params = sum(p.numel() for p in tok.parameters())
    print(f"tokenizer: f={cfg.factor}, codebook {cfg.codebook_size}x{cfg.code_dim}, {n_params / 1e6:.1f}M params; "
          f"train {len(train)} images; run dir {out}", flush=True)
    opt = torch.optim.AdamW(tok.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    log = open(out / "train.log", "a")
    eval_idx = torch.arange(8, device=device) * 97          # fixed val rows for the progress sheets
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = lr_cosine_schedule(step, args.lr, args.lr * 0.1, args.warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.from_numpy(rng.integers(0, len(train), args.batch)).to(device)
        imgs = train.pixels(idx, torch.rand(args.batch) < 0.5)
        tok.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, codes, commit = tok(imgs)
            rec = rec.float()
            rec_loss = R.reconstruction_loss(rec, imgs)
            loss = rec_loss + cfg.beta * commit
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tok.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == 1:
            with torch.no_grad():
                p = R.psnr(rec.clamp(-1, 1), imgs).mean().item()
                usage, ppl = R.codebook_usage(codes, cfg.codebook_size)
            msg = (f"step {step:6d} loss {loss.item():.4f} rec {rec_loss.item():.4f} commit {commit.item():.4f} "
                   f"psnr {p:.2f} usage {usage:.2f} ppl {ppl:.0f} lr {lr:.2e} "
                   f"{(time.time() - t0) / step * 1000:.0f} ms/step")
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            m = eval_tokenizer(tok, val, args.n_eval)
            msg = f"[eval step {step}] val psnr {m['psnr']:.2f} ssim {m['ssim']:.3f} usage {m['usage']:.3f} ppl {m['perplexity']:.0f}"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            torch.save({"cfg": asdict(cfg), "model": tok.state_dict(), "step": step, "metrics": m,
                        "args": vars(args)}, out / "ckpt.pt")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                x = val.pixels(eval_idx)
                r = tok.decode(tok.encode(x)).float()
            save_rows_png(out / f"recon_{step:06d}.png", [[x[i], r[i]] for i in range(len(x))],
                          [f"val {int(v)}  PSNR {R.psnr(r[i:i + 1], x[i:i + 1]).item():.1f} dB" for i, v in enumerate(eval_idx.tolist())],
                          headers=["input", "VQ round trip"])
    print(f"done in {(time.time() - t0) / 60:.1f} min; checkpoint {out / 'ckpt.pt'}", flush=True)


def eval_tokenizer_cmd(args) -> None:
    set_threads()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for p in args.ckpt:
        tok, ck = load_tokenizer(str(require_ckpt("arimg", "tokenizer.pt", p)), device)
        val = Coco64("val", device)
        m = eval_tokenizer(tok, val, args.n_eval)
        rows.append({"ckpt": p, "codebook": tok.cfg.codebook_size, "code_dim": tok.cfg.code_dim, "step": ck["step"], **m})
        print(f"{p}: K={tok.cfg.codebook_size} step {ck['step']} psnr {m['psnr']:.2f} ssim {m['ssim']:.3f} "
              f"usage {m['usage']:.3f} ppl {m['perplexity']:.0f}", flush=True)
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=1)


# --------------------------------------------------------------------------- #
# train (unified / generation-only)
# --------------------------------------------------------------------------- #


def load_base_lm_state() -> dict:
    ck = torch.load(require_ckpt("base", "tinystories.pt", BASE_LM), map_location="cpu", weights_only=False)
    return ck["model"] if isinstance(ck, dict) and "model" in ck else ck


def load_vit_state() -> dict:
    ck = torch.load(require_ckpt("vlm", "final.pt", VLM_CKPT), map_location="cpu", weights_only=False)
    return {k[len("vit."):]: v for k, v in ck["model"].items() if k.startswith("vit.")}


def make_config(args, codebook_size: int, grid: int) -> R.UnifiedConfig:
    lm = dict(vocab_size=10000, context_length=512, d_model=512, num_layers=4, num_heads=16, d_ff=1344, rope_theta=10000.0)
    return R.UnifiedConfig(codebook_size=codebook_size, grid=grid, max_text_len=args.max_text_len,
                           max_caption_len=args.max_caption_len, understanding=not args.no_understanding, lm=lm)


class TokenData:
    """Pre-computed codes for a split: ``(N, g, g)`` int16, plus the flipped copy for train."""

    def __init__(self, d: Path, split: str, device) -> None:
        self.codes = torch.from_numpy(np.load(d / f"{split}.npy").astype(np.int64)).to(device)
        self.flip = torch.from_numpy(np.load(d / "train_flip.npy").astype(np.int64)).to(device) if split == "train" else None
        self.grid = self.codes.shape[1]

    def batch(self, idx: torch.Tensor, flip: torch.Tensor | None) -> torch.Tensor:
        c = self.codes[idx]
        if flip is not None and self.flip is not None:
            c = torch.where(flip.to(c.device)[:, None, None], self.flip[idx], c)
        return c.reshape(len(idx), -1)


def caption_batch(data: Coco64, idx: torch.Tensor, rng, max_len: int, pad_id: int, eos: int, device):
    """Captions with eos appended, right-padded (understanding targets)."""
    caps = [c[:max_len - 1] + [eos] for c in data.random_captions(idx, rng)]
    ids, mask = R.pack_text(caps, max_len, pad_id)
    return ids.to(device), mask.to(device)


@torch.no_grad()
def sample_sheet(model: R.UnifiedLM, tok: R.VQTokenizer, prompts: list[str], path: Path, cfg_scale: float, seed: int,
                 device, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0, n_per_prompt: int = 2) -> None:
    ttok = _text_tokenizer()
    ids, mask = R.pack_text([ttok.encode(p) for p in prompts], model.cfg.max_text_len, model.cfg.pad_id)
    ids, mask = ids.repeat_interleave(n_per_prompt, 0).to(device), mask.repeat_interleave(n_per_prompt, 0).to(device)
    g = torch.Generator(device=device).manual_seed(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        codes = R.generate_codes(model, ids, mask, cfg_scale, temperature, top_k, top_p, g)
        imgs = tok.decode(codes.view(-1, model.cfg.grid, model.cfg.grid)).float()
    rows = [[imgs[i * n_per_prompt + j] for j in range(n_per_prompt)] for i in range(len(prompts))]
    save_rows_png(path, rows, prompts, headers=[f"sample {j + 1}" for j in range(n_per_prompt)])


SHEET_PROMPTS = ["A red double decker bus on a city street.", "A large brown bear sitting in the grass.",
                 "A plate of pizza on a wooden table.", "A man riding a wave on a surfboard.",
                 "A giraffe standing next to a tree.", "A bathroom with a white toilet and a sink.",
                 "A train on the tracks near a station.", "A group of people skiing down a snowy slope."]


def save_ckpt(path: Path, model: R.UnifiedLM, cfg: R.UnifiedConfig, step: int, args, tokenizer_ckpt: str, opt=None) -> None:
    ck = {"cfg": asdict(cfg), "model": model.state_dict(), "step": step, "args": vars(args),
          "tokenizer": str(Path(tokenizer_ckpt).resolve())}
    if opt is not None:
        ck["optimizer"] = opt.state_dict()
    torch.save(ck, path)


def load_unified(path: str, device) -> tuple[R.UnifiedLM, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = dict(ck["cfg"])
    if c.get("mrope_section") is not None:
        c["mrope_section"] = tuple(c["mrope_section"])
    cfg = R.UnifiedConfig(**c)
    model = R.build_unified(cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def train(args) -> None:
    set_threads()
    _seed_all(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("train needs a GPU")
    device = torch.device("cuda")
    out = run_dir("arimg", args.run)
    tokenizer_ckpt = str(require_ckpt("arimg", "tokenizer.pt", args.tokenizer))
    tdir = ensure_tokens(tokenizer_ckpt, device)
    info = json.load(open(tdir / "info.json"))
    cfg = make_config(args, info["codebook_size"], info["grid"])
    tok, _ = load_tokenizer(tokenizer_ckpt, device)
    model = R.build_unified(cfg, None if args.no_lm_init else load_base_lm_state(),
                            load_vit_state() if cfg.understanding else None).to(device)
    start_step = 0
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.weight_decay)
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        start_step = ck["step"]
        print(f"resumed from {args.resume} at step {start_step}", flush=True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"unified model: {n_train / 1e6:.1f}M trainable / {n_all / 1e6:.1f}M total; codebook {cfg.codebook_size}, "
          f"grid {cfg.grid} ({cfg.n_image_tokens} image tokens), understanding={cfg.understanding}; run dir {out}", flush=True)
    train_px = Coco64("train", device)
    val_px = Coco64("val", device)
    train_tok, val_tok = TokenData(tdir, "train", device), TokenData(tdir, "val", device)
    rng = np.random.default_rng(args.seed + start_step)
    log = open(out / "train.log", "a")
    # fixed held-out batch for the running val NLL
    v_idx = torch.arange(0, 512, device=device)
    v_codes = val_tok.batch(v_idx, None)
    v_ids, v_mask = R.pack_text([val_px.caption_tokens(val_px.img_caps[int(i)][0]) for i in v_idx.tolist()],
                                cfg.max_text_len, cfg.pad_id)
    v_ids, v_mask = v_ids.to(device), v_mask.to(device)
    t0 = time.time()
    for step in range(start_step + 1, args.steps + 1):
        lr = lr_cosine_schedule(step, args.lr, args.lr * 0.1, args.warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        idx = torch.from_numpy(rng.integers(0, len(train_px), args.batch)).to(device)
        flip = torch.rand(args.batch) < 0.5
        codes = train_tok.batch(idx, flip)
        ids, mask = R.pack_text(train_px.random_captions(idx, rng), cfg.max_text_len, cfg.pad_id)
        drop = torch.rand(args.batch) < args.p_drop
        ids, mask = R.drop_text(ids, mask, drop, cfg.no_text_id, cfg.pad_id)
        ids, mask = ids.to(device), mask.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss_gen = model.gen_loss(ids, mask, codes)
            loss = loss_gen
            loss_und = torch.zeros((), device=device)
            if cfg.understanding and args.und_weight > 0:
                u_idx = torch.from_numpy(rng.integers(0, len(train_px), args.und_batch)).to(device)
                u_flip = torch.rand(args.und_batch) < 0.5
                u_imgs = train_px.pixels(u_idx, u_flip)
                c_ids, c_mask = caption_batch(train_px, u_idx, rng, cfg.max_caption_len, cfg.pad_id, EOS, device)
                loss_und = model.und_loss(u_imgs, c_ids, c_mask)
                loss = loss + args.und_weight * loss_und
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % args.log_every == 0 or step == start_step + 1:
            msg = (f"step {step:6d} gen {loss_gen.item():.4f} ({R.bits_per_token(loss_gen.item()):.3f} bits/tok) "
                   f"und {loss_und.item():.4f} gnorm {gnorm.item():.2f} lr {lr:.2e} "
                   f"{(time.time() - t0) / (step - start_step) * 1000:.0f} ms/step")
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
        if step % args.save_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                vl = torch.stack([model.gen_loss(v_ids[s:s + 128], v_mask[s:s + 128], v_codes[s:s + 128])
                                  for s in range(0, 512, 128)]).mean().item()
            msg = f"[val step {step}] gen nll {vl:.4f} nats = {R.bits_per_token(vl):.3f} bits/token"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            save_ckpt(out / "ckpt.pt", model, cfg, step, args, tokenizer_ckpt, opt)
            if args.keep_every and step % args.keep_every == 0:
                save_ckpt(out / f"ckpt_{step:06d}.pt", model, cfg, step, args, tokenizer_ckpt)   # model only
            sample_sheet(model, tok, SHEET_PROMPTS, out / f"samples_{step:06d}.png", args.sample_cfg, args.seed, device,
                         top_k=args.sample_top_k)
    print(f"done in {(time.time() - t0) / 60:.1f} min; checkpoint {out / 'ckpt.pt'}", flush=True)


# --------------------------------------------------------------------------- #
# the judge: Module 2's VLM captioning a 64x64 image
# --------------------------------------------------------------------------- #


class Judge:
    """Module 2's released VLM, fed 64x64 images upsampled to 224. ``caption(images) → list[str]``."""

    def __init__(self, device) -> None:
        from nano_everything.vlm.train import load_trained
        self.vlm, self.vcfg, self.targs, self.V = load_trained(str(require_ckpt("vlm", "final.pt", VLM_CKPT)), "reference", device)
        self.device = device
        self.tok = _text_tokenizer()
        self.patch = self.targs.patch

    @torch.no_grad()
    def caption(self, images: torch.Tensor, max_new_tokens: int = 30, batch: int = 100) -> list[str]:
        out = []
        for s in range(0, len(images), batch):
            x = R.upsample_for_vit(images[s:s + batch], 224)
            patches, grid = self.V.patchify_batch(x, self.patch)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                ids = self.vlm.generate(patches, grid, max_new_tokens=max_new_tokens, temperature=0.0)
            out += [self.tok.decode(o).strip() for o in ids]
        return out


def bleu_vs_refs(hyps: list[str], refs: list[list[str]]) -> dict:
    from nano_everything.vlm.reference import corpus_bleu, simple_word_tokens
    return corpus_bleu([simple_word_tokens(h) for h in hyps], [[simple_word_tokens(r) for r in rs] for rs in refs])


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #

TEMPLATE_COLOURS = ("red", "yellow", "green", "blue", "white", "black")
TEMPLATE_NOUNS = ("bus", "car", "train", "truck", "umbrella", "kite", "boat", "fire hydrant")


def template_prompts() -> list[str]:
    return [f"a {c} {n}" for c in TEMPLATE_COLOURS for n in TEMPLATE_NOUNS]


@torch.no_grad()
def generate_images(model, tok, prompts: list[str], cfg_scale: float, seed: int, device, temperature=1.0, top_k=0,
                    top_p=1.0, batch: int = 100, uncond: bool = False) -> torch.Tensor:
    ttok = _text_tokenizer()
    ids, mask = R.pack_text([ttok.encode(p) for p in prompts], model.cfg.max_text_len, model.cfg.pad_id)
    if uncond:
        ids, mask = R.drop_text(ids, mask, torch.ones(len(prompts), dtype=torch.bool), model.cfg.no_text_id, model.cfg.pad_id)
    imgs = []
    for s in range(0, len(prompts), batch):
        g = torch.Generator(device=device).manual_seed(seed + s)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            codes = R.generate_codes(model, ids[s:s + batch].to(device), mask[s:s + batch].to(device), cfg_scale,
                                     temperature, top_k, top_p, g)
            imgs.append(tok.decode(codes.view(-1, model.cfg.grid, model.cfg.grid)).float())
    return torch.cat(imgs)


@torch.no_grad()
def nll_eval(model, tok_data: TokenData, data: Coco64, n: int, device, uncond: bool = False, batch: int = 128) -> float:
    cfg = model.cfg
    tot, cnt = 0.0, 0
    for s in range(0, n, batch):
        idx = torch.arange(s, min(n, s + batch), device=device)
        codes = tok_data.batch(idx, None)
        ids, mask = R.pack_text([data.caption_tokens(data.img_caps[int(i)][0]) for i in idx.tolist()], cfg.max_text_len, cfg.pad_id)
        if uncond:
            ids, mask = R.drop_text(ids, mask, torch.ones(len(idx), dtype=torch.bool), cfg.no_text_id, cfg.pad_id)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model.gen_loss(ids.to(device), mask.to(device), codes)
        tot += loss.item() * len(idx)
        cnt += len(idx)
    return tot / cnt


def judge_table(prompts: list[str], captions: list[str], images: torch.Tensor) -> dict:
    sc = [R.judge_scores(p, c) for p, c in zip(prompts, captions)]
    return {"cw_precision": float(np.mean([s["cw_precision"] for s in sc])),
            "bleu1": float(np.mean([s["bleu1"] for s in sc])),
            "noun_match": float(np.mean([s["noun_match"] for s in sc])),
            "sharpness": float(R.sharpness(images).mean()), "n": len(prompts)}


def evaluate(args) -> None:
    set_threads()
    _seed_all(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("eval needs a GPU; use `play` on CPU")
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, ck = load_unified(str(require_ckpt("arimg", "unified.pt", args.ckpt)), device)
    tokenizer_ckpt = args.tokenizer or ck.get("tokenizer") or TOK_CKPT
    if not Path(tokenizer_ckpt).exists():
        tokenizer_ckpt = TOK_CKPT
    tok, tck = load_tokenizer(str(require_ckpt("arimg", "tokenizer.pt", tokenizer_ckpt)), device)
    tdir = ensure_tokens(tokenizer_ckpt, device)
    val_px = Coco64("val", device)
    val_tok = TokenData(tdir, "val", device)
    cfg = model.cfg
    res: dict = {"ckpt": args.ckpt, "step": ck["step"], "tokenizer": tokenizer_ckpt, "tokenizer_step": tck["step"],
                 "understanding": cfg.understanding, "codebook": cfg.codebook_size}
    t0 = time.time()
    # 1. tokenizer
    res["tokenizer_metrics"] = eval_tokenizer(tok, val_px, args.n_nll)
    print(f"tokenizer: {res['tokenizer_metrics']}", flush=True)
    # 2. bits per token with baselines
    train_codes = torch.from_numpy(np.load(tdir / "train.npy", mmap_mode="r")[:20000].astype(np.int64))
    nll_c = nll_eval(model, val_tok, val_px, args.n_nll, device)
    nll_u = nll_eval(model, val_tok, val_px, args.n_nll, device, uncond=True)
    marg = R.marginal_nll(train_codes, val_tok.codes[:args.n_nll].cpu(), cfg.codebook_size)
    rand_model = R.build_unified(cfg, None, None).to(device).eval()
    nll_r = nll_eval(rand_model, val_tok, val_px, min(args.n_nll, 512), device)
    del rand_model
    res["bits_per_token"] = {"conditional": R.bits_per_token(nll_c), "unconditional": R.bits_per_token(nll_u),
                             "marginal_baseline": R.bits_per_token(marg), "uniform_baseline": math.log2(cfg.codebook_size),
                             "random_init": R.bits_per_token(nll_r), "n_images": args.n_nll}
    print(f"bits/token: {res['bits_per_token']}", flush=True)
    # 3. generation judged by Module 2's VLM
    judge = Judge(device)
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(val_px), args.n_gen, replace=False)
    prompts = [val_px.caption_text(val_px.img_caps[int(i)][0]) for i in pick]
    real = val_px.pixels(torch.from_numpy(pick).to(device))
    gen: dict = {}
    real_caps = judge.caption(real)
    gen["real_photo"] = judge_table(prompts, real_caps, real)
    recon = tok.decode(tok.encode(real)).float()
    gen["vq_roundtrip_of_real"] = judge_table(prompts, judge.caption(recon), recon)
    shuffled = [prompts[(i + 1) % len(prompts)] for i in range(len(prompts))]
    gen["real_photo_vs_shuffled_prompt"] = judge_table(shuffled, real_caps, real)
    unc = generate_images(model, tok, prompts, 1.0, args.seed, device, top_k=args.top_k, uncond=True)
    gen["unconditional_sample"] = judge_table(prompts, judge.caption(unc), unc)
    rand_model = R.build_unified(cfg, None, None).to(device).eval()
    rimg = generate_images(rand_model, tok, prompts[:min(100, len(prompts))], 1.0, args.seed, device, top_k=args.top_k)
    gen["random_init_sample"] = judge_table(prompts[:len(rimg)], judge.caption(rimg), rimg)
    del rand_model
    sheets = {}
    for s in args.cfg_scales:
        imgs = generate_images(model, tok, prompts, s, args.seed, device, top_k=args.top_k)
        caps = judge.caption(imgs)
        gen[f"cfg_{s:g}"] = judge_table(prompts, caps, imgs)
        sheets[s] = (imgs, caps)
        print(f"cfg {s:g}: {gen[f'cfg_{s:g}']}", flush=True)
    res["generation_judge"] = gen
    print(f"generation judge: {json.dumps(gen, indent=1)}", flush=True)
    # sample sheet: prompt | real | samples at each cfg, judge captions
    n_sheet = min(args.n_sheet, len(prompts))
    rows, caps_out = [], []
    for i in range(n_sheet):
        rows.append([real[i]] + [sheets[s][0][i] for s in args.cfg_scales])
        caps_out.append(f"{prompts[i][:60]}  | judge@cfg{args.cfg_scales[-1]:g}: {sheets[args.cfg_scales[-1]][1][i][:50]}")
    save_rows_png(out_dir / "eval_samples.png", rows, caps_out, headers=["real"] + [f"cfg {s:g}" for s in args.cfg_scales])
    # 4. colour templates
    tp = template_prompts()
    col: dict = {}
    for s in args.cfg_scales:
        passes, n = 0, 0
        for seed in range(args.template_seeds):
            imgs = generate_images(model, tok, tp, s, 1000 + seed, device, top_k=args.top_k)
            for p, im in zip(tp, imgs):
                c, _ = R.parse_template(p)
                passes += int(R.colour_check(im[None], c).item())
                n += 1
        col[f"cfg_{s:g}"] = passes / n
        if s == args.cfg_scales[-1]:
            save_rows_png(out_dir / "eval_templates.png",
                          [[imgs[i * len(TEMPLATE_NOUNS) + j] for j in range(len(TEMPLATE_NOUNS))] for i in range(len(TEMPLATE_COLOURS))],
                          [f"a {c} <noun>" for c in TEMPLATE_COLOURS], headers=list(TEMPLATE_NOUNS))
    passes, n = 0, 0
    for seed in range(args.template_seeds):
        imgs = generate_images(model, tok, tp, 1.0, 1000 + seed, device, top_k=args.top_k, uncond=True)
        for p, im in zip(tp, imgs):
            passes += int(R.colour_check(im[None], R.parse_template(p)[0]).item())
            n += 1
    col["unconditional_baseline"] = passes / n
    col["n_prompts"] = len(tp) * args.template_seeds
    res["colour_templates"] = col
    print(f"colour templates: {col}", flush=True)
    # 5. understanding
    if cfg.understanding:
        n_u = args.n_und
        idx = torch.arange(n_u, device=device)
        imgs = val_px.pixels(idx)
        hyps = []
        ttok = _text_tokenizer()
        for s in range(0, n_u, 100):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ids = model.caption(imgs[s:s + 100])
            hyps += [ttok.decode(o).strip() for o in ids]
        refs = [val_px.references(i) for i in range(n_u)]
        b_ours = bleu_vs_refs(hyps, refs)
        b_judge = bleu_vs_refs(judge.caption(imgs), refs)
        res["understanding"] = {"ours_bleu1": b_ours["bleu1"], "ours_bleu4": b_ours["bleu4"],
                                "module2_on_same_64px_inputs_bleu1": b_judge["bleu1"], "module2_on_same_64px_inputs_bleu4": b_judge["bleu4"],
                                "module2_on_224px_photos_bleu1": 0.616, "module2_on_224px_photos_bleu4": 0.208,
                                "distinct": len(set(hyps)) / len(hyps), "n": n_u,
                                "examples": [{"ref": refs[i][0], "ours": hyps[i]} for i in range(12)]}
        print(f"understanding: {json.dumps(res['understanding'], indent=1)}", flush=True)
    res["eval_seconds"] = time.time() - t0
    name = args.tag or Path(args.ckpt).parent.name
    json.dump(res, open(out_dir / f"metrics_{name}.json", "w"), indent=1)
    print(f"wrote {out_dir / f'metrics_{name}.json'} in {(time.time() - t0) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------- #
# play
# --------------------------------------------------------------------------- #


def load_image_64(path: str, device) -> torch.Tensor:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((64, 64), Image.BOX)
    arr = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 127.5 - 1
    return arr[None].to(device)


def fill_frames(tok: R.VQTokenizer, codes: torch.Tensor, grid: int, every: int, factor: int) -> list[np.ndarray]:
    """Decode the raster-order prefix of ``codes`` after every ``every`` tokens; cells not yet generated are
    painted dark grey. Returns uint8 ``(64, 64, 3)`` frames, the last one being the finished image."""
    n = codes.shape[-1]
    steps = list(range(every, n, every)) + [n]
    frames = []
    for k in steps:
        partial = codes.clone()
        partial[..., k:] = codes[..., :1]                          # placeholder; hidden under grey below
        img = to_uint8(tok.decode(partial.view(1, grid, grid))[0].float())
        if k < n:
            mask = np.zeros((grid, grid), dtype=bool).reshape(-1)
            mask[k:] = True
            mask = mask.reshape(grid, grid).repeat(factor, 0).repeat(factor, 1)
            img = img.copy()
            img[mask] = (38, 38, 38)
        frames.append(img)
    return frames


def write_fill_gif(frames: list[np.ndarray], path: Path, prompt: str, verdict: str, upscale: int = 5) -> None:
    from PIL import Image

    from nano_everything.core.media_labels import io_banner, with_banner
    pil = [Image.fromarray(f).resize((f.shape[1] * upscale, f.shape[0] * upscale), Image.NEAREST) for f in frames]
    banner = io_banner(pil[0].width + 2 * 24, prompt, verdict, size=16)
    out = []
    for p in pil:
        canvas = Image.new("RGB", (banner.width, p.height + 24), (14, 17, 22))
        canvas.paste(p, (24, 12))
        out.append(with_banner(canvas, banner))
    durs = [60] * len(out)
    durs[-1] = 2500
    q = [f.quantize(colors=128, method=Image.MEDIANCUT) for f in out]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False)


def play(args) -> None:
    set_threads()
    _seed_all(args.seed)
    n_modes = sum(bool(x) for x in (args.text, args.image, args.recon))
    if n_modes != 1:
        raise SystemExit("pass exactly one of --text PROMPT, --image FILE (caption it) or --recon FILE (VQ round trip)")
    for p in (args.image, args.recon):
        if p:
            require_file(p, "input image", "any JPEG/PNG; the centre square is resized to 64x64")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "play"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, tck = load_tokenizer(str(require_ckpt("arimg", "tokenizer.pt", args.tokenizer)), device)
    t0 = time.time()
    if args.recon:
        x = load_image_64(args.recon, device)
        codes = tok.encode(x)
        rec = tok.decode(codes).float()
        p = R.psnr(rec, x).item()
        s = R.ssim(rec, x).item()
        usage, _ = R.codebook_usage(codes, tok.cfg.codebook_size)
        stem = Path(args.recon).stem
        save_rows_png(out_dir / f"recon_{stem}.png", [[x[0], rec[0]]], [f"{stem}: PSNR {p:.1f} dB, SSIM {s:.3f}"],
                      upscale=4, headers=["input 64x64", f"VQ round trip ({codes.numel()} tokens)"])
        print(f"tokenizer: {args.tokenizer} (step {tck['step']}, codebook {tok.cfg.codebook_size}x{tok.cfg.code_dim}, f={tok.cfg.factor})")
        print(f"{codes.numel()} tokens, {len(torch.unique(codes))} distinct codes; PSNR {p:.2f} dB, SSIM {s:.3f}")
        print("first row of codes:", codes[0, 0].tolist())
        print(f"saved {out_dir / f'recon_{stem}.png'}  ({time.time() - t0:.1f}s on {device.type})")
        return
    model, ck = load_unified(str(require_ckpt("arimg", "unified.pt", args.ckpt)), device)
    ttok = _text_tokenizer()
    if args.image:
        if not model.cfg.understanding:
            raise SystemExit("this checkpoint is generation-only; --image needs the unified model")
        x = load_image_64(args.image, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            ids = model.caption(x, max_new_tokens=30)[0]
        print(f"checkpoint: {args.ckpt} (step {ck['step']}), device {device.type}")
        print(f"image: {args.image} → 64x64 → ViT (frozen, Module 2) → adaptor → LM")
        print(f"caption: {ttok.decode(ids).strip()}   ({time.time() - t0:.1f}s)")
        return
    toks = ttok.encode(args.text.strip())
    if len(toks) > model.cfg.max_text_len:
        print(f"warning: prompt is {len(toks)} BPE tokens; only the first {model.cfg.max_text_len} are read", flush=True)
    ids, mask = R.pack_text([toks], model.cfg.max_text_len, model.cfg.pad_id)
    g = torch.Generator(device=device).manual_seed(args.seed)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        codes = R.generate_codes(model, ids.to(device), mask.to(device), args.cfg, args.temperature, args.top_k, args.top_p, g)
    t_gen = time.time() - t0
    img = tok.decode(codes.view(1, model.cfg.grid, model.cfg.grid)).float()
    stem = args.name or "_".join(R.content_words(args.text)[:4]) or "sample"
    stem = f"{stem}_cfg{args.cfg:g}_s{args.seed}"
    from PIL import Image
    png = out_dir / f"{stem}.png"
    Image.fromarray(to_uint8(img[0])).resize((64 * args.upscale, 64 * args.upscale), Image.NEAREST).save(png)
    judge_line = ""
    if args.judge and Path(VLM_CKPT).exists():
        judge = Judge(device)
        jc = judge.caption(img)[0]
        sc = R.judge_scores(args.text, jc)
        judge_line = f"judge (Module 2 VLM) says: \"{jc}\"  shared content words {sc['shared']}  precision {sc['cw_precision']:.2f}"
    verdict = f"{model.cfg.n_image_tokens} VQ tokens → 64x64, cfg {args.cfg:g}, top-k {args.top_k}, seed {args.seed}"
    gif = out_dir / f"{stem}.gif"
    write_fill_gif(fill_frames(tok, codes[0], model.cfg.grid, args.frame_every, tok.cfg.factor), gif, args.text, verdict)
    print(f"checkpoint: {args.ckpt} (step {ck['step']}), tokenizer {args.tokenizer} (step {tck['step']}), device {device.type}")
    print(f"prompt ({len(toks)} BPE tokens): {args.text!r}")
    print(f"generated {model.cfg.n_image_tokens} image tokens in {t_gen:.1f}s (cfg {args.cfg:g}, temperature {args.temperature:g}, "
          f"top-k {args.top_k}, top-p {args.top_p:g}); {len(torch.unique(codes))} distinct codes; "
          f"sharpness {R.sharpness(img).item():.3f}")
    print(f"first row of codes: {codes[0, :model.cfg.grid].tolist()}")
    if judge_line:
        print(judge_line)
    print(f"saved {png} and {gif} (raster-order fill, one frame per {args.frame_every} tokens)")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    F = argparse.ArgumentDefaultsHelpFormatter
    tt = sub.add_parser("train-tokenizer", help="train the VQ image tokenizer", formatter_class=F)
    tt.add_argument("--run", default="tok1024", help="run name; writes to $NANO_DATA/arimg/runs/<run>")
    tt.add_argument("--steps", type=int, default=30000)
    tt.add_argument("--batch", type=int, default=128)
    tt.add_argument("--lr", type=float, default=2e-4, help="peak lr; cosine to 0.1x")
    tt.add_argument("--warmup", type=int, default=500)
    tt.add_argument("--channels", default="64,128,256", help="encoder widths per level; f = 2^(levels-1)")
    tt.add_argument("--code-dim", type=int, default=8, help="codebook vector dimension (l2-normalised)")
    tt.add_argument("--codebook", type=int, default=1024, help="codebook size")
    tt.add_argument("--ema-decay", type=float, default=0.99)
    tt.add_argument("--beta", type=float, default=0.25, help="commitment loss weight")
    tt.add_argument("--log-every", type=int, default=200)
    tt.add_argument("--eval-every", type=int, default=5000)
    tt.add_argument("--n-eval", type=int, default=2000, help="val images for PSNR/SSIM")
    tt.add_argument("--seed", type=int, default=0)
    et = sub.add_parser("eval-tokenizer", help="PSNR / SSIM / codebook usage of one or more tokenizers", formatter_class=F)
    et.add_argument("--ckpt", nargs="+", default=[TOK_CKPT])
    et.add_argument("--n-eval", type=int, default=5000)
    et.add_argument("--out", default=None, help="json file for the table")
    tr = sub.add_parser("train", help="train the unified (or generation-only) AR model", formatter_class=F)
    tr.add_argument("--run", default="unified")
    tr.add_argument("--tokenizer", default=TOK_CKPT, help="VQ tokenizer checkpoint (frozen)")
    tr.add_argument("--steps", type=int, default=60000)
    tr.add_argument("--batch", type=int, default=128, help="generation sequences per step")
    tr.add_argument("--und-batch", type=int, default=64, help="understanding sequences per step")
    tr.add_argument("--und-weight", type=float, default=1.0, help="weight of the understanding loss")
    tr.add_argument("--no-understanding", action="store_true", help="generation-only model (no ViT, no adaptor)")
    tr.add_argument("--no-lm-init", action="store_true", help="random LM instead of the base TinyStories checkpoint")
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--warmup", type=int, default=500)
    tr.add_argument("--weight-decay", type=float, default=0.05)
    tr.add_argument("--p-drop", type=float, default=0.1, help="caption dropout for classifier-free guidance")
    tr.add_argument("--max-text-len", type=int, default=32)
    tr.add_argument("--max-caption-len", type=int, default=40)
    tr.add_argument("--log-every", type=int, default=100)
    tr.add_argument("--save-every", type=int, default=5000)
    tr.add_argument("--keep-every", type=int, default=10000, help="also keep a model-only copy ckpt_<step>.pt (0 = never)")
    tr.add_argument("--sample-cfg", type=float, default=3.0, help="guidance scale of the progress sheets")
    tr.add_argument("--sample-top-k", type=int, default=0)
    tr.add_argument("--resume", default=None)
    tr.add_argument("--seed", type=int, default=0)
    ev = sub.add_parser("eval", help="bits/token, judged generation, colour templates, understanding BLEU", formatter_class=F)
    ev.add_argument("--ckpt", default=UNI_CKPT)
    ev.add_argument("--tokenizer", default=None, help="default: the one recorded in the checkpoint, else the released one")
    ev.add_argument("--n-nll", type=int, default=2000)
    ev.add_argument("--n-gen", type=int, default=300, help="val prompts for the judged generation table")
    ev.add_argument("--n-und", type=int, default=1000, help="val images for understanding BLEU")
    ev.add_argument("--n-sheet", type=int, default=12)
    ev.add_argument("--cfg-scales", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ev.add_argument("--top-k", type=int, default=0)
    ev.add_argument("--template-seeds", type=int, default=4)
    ev.add_argument("--out-dir", default="modules/14_arimg/samples")
    ev.add_argument("--tag", default=None)
    ev.add_argument("--seed", type=int, default=0)
    pl = sub.add_parser("play", help="generate from text (GIF + PNG), caption an image, or VQ round trip", formatter_class=F)
    pl.add_argument("--text", default=None, help="prompt → image; writes <out-dir>/<name>_cfgS_sN.{png,gif}")
    pl.add_argument("--image", default=None, help="caption this image through the understanding path")
    pl.add_argument("--recon", default=None, help="VQ encode + decode this image, report PSNR/SSIM")
    pl.add_argument("--cfg", type=float, default=3.0, help="classifier-free guidance scale (1 = off)")
    pl.add_argument("--temperature", type=float, default=1.0)
    pl.add_argument("--top-k", type=int, default=0)
    pl.add_argument("--top-p", type=float, default=1.0)
    pl.add_argument("--seed", type=int, default=0)
    pl.add_argument("--frame-every", type=int, default=4, help="GIF frame every N tokens")
    pl.add_argument("--upscale", type=int, default=4)
    pl.add_argument("--judge", action="store_true", help="also caption the sample with Module 2's VLM")
    pl.add_argument("--name", default=None, help="file stem (default: from the prompt)")
    pl.add_argument("--out-dir", default=None, help="default $NANO_DATA/arimg/play")
    pl.add_argument("--ckpt", default=UNI_CKPT)
    pl.add_argument("--tokenizer", default=TOK_CKPT)
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    {"train-tokenizer": train_tokenizer, "eval-tokenizer": eval_tokenizer_cmd, "train": train, "eval": evaluate,
     "play": play}[a.cmd](a)
