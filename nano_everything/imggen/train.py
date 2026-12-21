"""Train / sample / evaluate the text+image→image flow-matching DiT (modules/04_imggen/README.md).

Data: produced by ``python -m nano_everything.imggen.prepare`` (64x64 COCO + TinyStories-BPE captions).

All locations come from ``nano_everything.core.paths`` (``$NANO_DATA``, default ``./data``).

    # smoke (minutes)
    python -m nano_everything.imggen.train train --steps 300 --run smoke
    # full run (~3 GPU-hours on one H200 at batch 128)
    nohup python -m nano_everything.imggen.train train --steps 30000 --run full > data/imggen/runs/full/train.log &
    # evaluate + write sample sheets
    python -m nano_everything.imggen.train eval --run full --steps 50 --cfg 2.0
    # play with your own image (uses data/imggen/ckpt/final.pt unless --run/--ckpt is given)
    python -m nano_everything.imggen.train play --image photo.jpg --caption "a red bus" --task colorize --out out.png
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from nano_everything.imggen.reference import (
    TASKS,
    EMA,
    ImgGenConfig,
    InContextDiT,
    copy_baseline,
    drop_conditions,
    flow_matching_loss,
    frechet_distance,
    interpolate,
    make_reference,
    pixel_features,
    psnr,
    sample,
    sample_timesteps,
    save_sample_sheet,
    ssim,
    to_uint8,
)
from nano_everything.core.modules import lr_cosine_schedule
from nano_everything.core.paths import (TOKENIZER_MERGES, TOKENIZER_VOCAB, ckpt_path, data_dir, require_ckpt, require_file,
                                run_dir, set_threads)

DATA = data_dir("imggen") / "coco64"                 # written by imggen_prepare
RUNS = data_dir("imggen") / "runs"                   # one sub-directory per training run
DEFAULT_CKPT = str(ckpt_path("imggen", "final.pt"))  # where `play` looks by default
VOCAB, MERGES = str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES)
PAD_ID = 0  # byte 0x00 never appears in captions; it is masked out anyway


class CocoCaptions:
    """In-memory 64x64 COCO split. Images stay uint8 on the GPU (1.4 GB for train)."""

    def __init__(self, split: str, device, max_text_len: int) -> None:
        self.images = torch.from_numpy(np.load(f"{DATA}/{split}_images.npy")).to(device)   # (N, H, W, 3) uint8
        self.cap_ids = np.load(f"{DATA}/{split}_cap_ids.npy")
        self.cap_off = np.load(f"{DATA}/{split}_cap_offsets.npy")
        self.cap_img = np.load(f"{DATA}/{split}_cap_img.npy")
        self.meta = json.load(open(f"{DATA}/{split}_meta.json"))
        # image → list of caption indices
        self.img_caps: list[list[int]] = [[] for _ in range(len(self.images))]
        for m, i in enumerate(self.cap_img):
            self.img_caps[i].append(m)
        self.device = device
        self.L = max_text_len

    def __len__(self) -> int:
        return len(self.images)

    def caption_tokens(self, cap_idx: int) -> list[int]:
        return self.cap_ids[self.cap_off[cap_idx]:self.cap_off[cap_idx + 1]].tolist()

    def pack_text(self, token_lists: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.full((len(token_lists), self.L), PAD_ID, dtype=torch.long)
        mask = torch.zeros(len(token_lists), self.L, dtype=torch.bool)
        for i, toks in enumerate(token_lists):
            toks = toks[: self.L]
            ids[i, : len(toks)] = torch.tensor(toks)
            mask[i, : len(toks)] = True
        return ids.to(self.device), mask.to(self.device)

    def get_batch(self, idx: torch.Tensor, rng: np.random.Generator, flip: bool = True):
        imgs = self.images[idx].permute(0, 3, 1, 2).float() / 127.5 - 1          # (B, 3, H, W) in [-1, 1]
        if flip:
            f = torch.rand(len(idx), device=self.device) < 0.5
            imgs = torch.where(f[:, None, None, None], imgs.flip(-1), imgs)
        caps = [self.caption_tokens(rng.choice(self.img_caps[int(i)])) for i in idx.tolist()]
        ids, mask = self.pack_text(caps)
        return imgs, ids, mask

    def fixed_eval_batch(self, n: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        idx = torch.tensor(rng.choice(len(self), n, replace=False))
        imgs, ids, mask = self.get_batch(idx, rng, flip=False)
        caps = [self.meta["captions"][self.img_caps[int(i)][0]] for i in idx.tolist()]
        return imgs, ids, mask, caps


def build_model(args, device) -> InContextDiT:
    cfg = ImgGenConfig(image_size=64, patch=args.patch, vocab_size=10000, max_text_len=args.max_text_len,
                       d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, d_ff=args.d_ff,
                       d_cond=args.d_model, dual_stream=args.dual_stream)
    return InContextDiT(cfg).to(device)


def task_split(b: int, rng: np.random.Generator, probs=(0.4, 0.4, 0.2)) -> list[tuple[str, np.ndarray]]:
    """Assign each row of the batch a task; return (task, row indices) groups."""
    choice = rng.choice(len(TASKS), size=b, p=probs)
    return [(TASKS[k], np.nonzero(choice == k)[0]) for k in range(len(TASKS)) if (choice == k).any()]


def make_batch_references(imgs, rng, gen, probs=(0.4, 0.4, 0.2)):
    """Mixed-task batch: build the 4-channel reference and drop flags row by row."""
    b = imgs.shape[0]
    ref = torch.zeros(b, 4, *imgs.shape[-2:], device=imgs.device)
    drop_ref = torch.zeros(b, dtype=torch.bool, device=imgs.device)
    for task, rows in task_split(b, rng, probs):
        rows_t = torch.as_tensor(rows, device=imgs.device)
        r, d = make_reference(imgs[rows_t], task, gen)
        ref[rows_t] = r
        drop_ref[rows_t] = d
    return ref, drop_ref


def train(args) -> None:
    device = "cuda"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    out_dir = str(run_dir("imggen", args.run))          # data/imggen/runs/<run>
    data = CocoCaptions("train", device, args.max_text_len)
    val = CocoCaptions("val", device, args.max_text_len)
    base_step = 0
    if args.resume:  # continue from a checkpoint: model + EMA (+ optimizer state when the checkpoint has it)
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model = InContextDiT(ImgGenConfig(**ck["cfg"])).to(device)
        model.load_state_dict(ck["model"])
        base_step = ck["step"]
    else:
        model = build_model(args, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.1f}M, train images {len(data)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    ema = EMA(model, decay=args.ema)
    if args.resume:
        ema.shadow.load_state_dict(ck["ema"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        print(f"resumed from {args.resume} at step {base_step} (optimizer state: {'opt' in ck})", flush=True)
    probs = tuple(float(x) for x in args.task_mix.split(","))
    json.dump(vars(args), open(f"{out_dir}/config.json", "w"), indent=1)
    v_imgs, v_ids, v_mask, v_caps = val.fixed_eval_batch(8)
    t0 = time.time()
    log = open(f"{out_dir}/metrics.jsonl", "a")
    for step in range(1, args.steps + 1):
        lr = lr_cosine_schedule(step, args.lr, args.lr * 0.1, args.warmup, args.steps)
        for g_ in opt.param_groups:
            g_["lr"] = lr
        idx = torch.from_numpy(rng.integers(0, len(data), args.batch))
        imgs, ids, mask = data.get_batch(idx, rng)
        ref, drop_ref = make_batch_references(imgs, rng, gen, probs)
        dt_, dr_ = drop_conditions(args.batch, args.p_drop, args.p_drop, gen, device)
        drop_ref = drop_ref | dr_
        t = sample_timesteps(args.batch, args.t_sampler, gen, device)
        eps = torch.randn(imgs.shape, generator=gen, device=device)
        x_t = interpolate(imgs, eps, t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(x_t, t, ids, mask, ref, drop_text=dt_, drop_ref=drop_ref)
        loss = flow_matching_loss(v.float(), imgs, eps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model, base_step + step)
        if step % args.log_every == 0 or step == 1:
            rec = {"step": base_step + step, "loss": loss.item(), "grad_norm": float(gn), "lr": lr, "time": time.time() - t0}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % args.sample_every == 0 or step == args.steps:
            ema.shadow.eval()
            rows = []
            for task in ("colorize", "inpaint", "t2i"):
                ref_v, drop_v = make_reference(v_imgs, task, torch.Generator(device=device).manual_seed(1))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = sample(ema.shadow, v_ids, v_mask, ref_v, steps=args.sample_steps, scale=args.cfg,
                                 generator=torch.Generator(device=device).manual_seed(2), drop_ref=drop_v)
                for i in range(4):
                    rows.append({"ref": ref_v[i].float().cpu(), "gen": out[i].float().cpu(), "gt": v_imgs[i].cpu(),
                                 "caption": f"[{task}] {v_caps[i]}"})
            save_sample_sheet(f"{out_dir}/samples_{step:06d}.png", rows)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "cfg": model.cfg.__dict__, "step": base_step + step, "args": vars(args)}, f"{out_dir}/ckpt.pt")
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def load_checkpoint(path: str, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ImgGenConfig(**ck["cfg"])
    model = InContextDiT(cfg).to(device)
    model.load_state_dict(ck["ema"])
    model.eval()
    return model, ck


def load_run(run: str, device):
    p = require_file(RUNS / run / "ckpt.pt", f"checkpoint of run '{run}'",
                     f"python -m nano_everything.imggen.train train --run {run} ...  (see modules/04_imggen/README.md §7)")
    return load_checkpoint(str(p), device)


@torch.no_grad()
def evaluate(args) -> None:
    set_threads()
    device = "cuda"
    require_file(DATA / "val_images.npy", "the prepared 64x64 COCO data", "python -m nano_everything.imggen.prepare")
    model, ck = load_run(args.run, device)
    val = CocoCaptions("val", device, model.cfg.max_text_len)
    rng = np.random.default_rng(0)
    n = args.n_eval
    idx = torch.tensor(rng.choice(len(val), n, replace=False))
    imgs, ids, mask = val.get_batch(idx, rng, flip=False)
    caps = [val.meta["captions"][val.img_caps[int(i)][0]] for i in idx.tolist()]
    results = {"run": args.run, "step": ck["step"], "n_eval": n, "sample_steps": args.steps, "cfg": args.cfg}
    sheets = {}
    for task in ("colorize", "inpaint"):
        gmask = torch.Generator(device=device).manual_seed(123)
        ref, drop = make_reference(imgs, task, gmask)
        outs = []
        for s in range(0, n, args.batch):
            sl = slice(s, s + args.batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs.append(sample(model, ids[sl], mask[sl], ref[sl], steps=args.steps, scale=args.cfg,
                                   generator=torch.Generator(device=device).manual_seed(s), drop_ref=drop[sl]).float())
        out = torch.cat(outs)
        base = copy_baseline(ref, task)
        m = ref[:, 3:4]
        res = {"psnr_model": psnr(out, imgs).mean().item(), "psnr_copy_baseline": psnr(base, imgs).mean().item(),
               "ssim_model": ssim(out, imgs).mean().item(), "ssim_copy_baseline": ssim(base, imgs).mean().item()}
        if task == "inpaint":  # metrics restricted to the hole, where the work is
            def hole_psnr(a):
                mse = ((((a + 1) / 2 - (imgs + 1) / 2) ** 2) * m).flatten(1).sum(1) / (m.flatten(1).sum(1) * 3)
                return (10 * torch.log10(1 / mse.clamp_min(1e-10))).mean().item()
            res["hole_psnr_model"] = hole_psnr(out)
            res["hole_psnr_copy_baseline"] = hole_psnr(base)
        results[task] = res
        sheets[task] = [{"ref": ref[i].cpu(), "gen": out[i].cpu(), "gt": imgs[i].cpu(), "caption": caps[i]}
                        for i in range(args.n_sheet)]
    # text-to-image: pixel-statistics Fréchet distance against real val images, plus a sheet
    ref, drop = make_reference(imgs, "t2i")
    outs = []
    for s in range(0, n, args.batch):
        sl = slice(s, s + args.batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs.append(sample(model, ids[sl], mask[sl], ref[sl], steps=args.steps, scale=args.cfg,
                               generator=torch.Generator(device=device).manual_seed(1000 + s), drop_ref=drop[sl]).float())
    out = torch.cat(outs)
    other = torch.tensor(rng.choice(len(val), n, replace=False))
    real_other, _, _ = val.get_batch(other, rng, flip=False)
    results["t2i"] = {
        "pixel_fd_model_vs_real": frechet_distance(pixel_features(out), pixel_features(imgs)),
        "pixel_fd_real_vs_real": frechet_distance(pixel_features(real_other), pixel_features(imgs)),
        "pixel_fd_noise_vs_real": frechet_distance(pixel_features(torch.rand_like(out) * 2 - 1), pixel_features(imgs)),
        "pixel_fd_gray_vs_real": frechet_distance(pixel_features(torch.zeros_like(out)), pixel_features(imgs)),
    }
    # caption dependence: same noise, two different captions → different images
    g_fixed = torch.Generator(device=device).manual_seed(7)
    x1 = torch.randn(8, 3, 64, 64, generator=g_fixed, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = sample(model, ids[:8], mask[:8], ref[:8], steps=args.steps, scale=args.cfg, drop_ref=drop[:8], x1=x1).float()
        b = sample(model, ids[8:16], mask[8:16], ref[:8], steps=args.steps, scale=args.cfg, drop_ref=drop[:8], x1=x1).float()
    results["t2i"]["mean_abs_diff_same_noise_diff_caption"] = (a - b).abs().mean().item()
    sheets["t2i"] = [{"ref": ref[i].cpu(), "gen": out[i].cpu(), "gt": imgs[i].cpu(), "caption": caps[i]}
                     for i in range(args.n_sheet)]
    sheets["t2i_pairs"] = [{"ref": ref[i].cpu(), "gen": a[i].cpu(), "gt": b[i].cpu(),
                            "caption": f"gen: '{caps[i][:40]}' | right: '{caps[8 + i][:40]}'"} for i in range(8)]
    os.makedirs(args.out_dir, exist_ok=True)
    for name, rows in sheets.items():
        save_sample_sheet(f"{args.out_dir}/{name}.png", rows, upscale=2)
    json.dump(results, open(f"{args.out_dir}/metrics.json", "w"), indent=1)
    print(json.dumps(results, indent=1))


def load_image(path: str, size: int, device) -> torch.Tensor:
    """Any image file → ``(1, 3, size, size)`` in [-1, 1]: RGB, center crop to square, BOX resize."""
    from PIL import Image

    im = Image.open(path).convert("RGB")
    w, h = im.size
    side = min(w, h)
    im = im.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
    im = im.resize((size, size), Image.BOX)
    arr = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 127.5 - 1
    return arr[None].to(device)


def parse_mask(spec: str, size: int, device) -> torch.Tensor:
    """``--mask`` → ``(1, 1, size, size)`` hole mask (1 = hole).

      * ``center``           a centered square covering 40% of each side
      * ``x0,y0,x1,y1``      rectangle in fractions of the image (0..1), e.g. ``0.5,0.0,1.0,0.5`` = top-right quarter
      * ``path.png``         an image: pixels brighter than 50% are the hole (resized to the training resolution)
    """
    if spec == "center":
        spec = "0.3,0.3,0.7,0.7"
    if spec.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")) or os.path.sep in spec:
        require_file(spec, "mask image", "pass an existing image (white = hole), 'center', or x0,y0,x1,y1 fractions")
        from PIL import Image

        im = Image.open(spec).convert("L")
        w, h = im.size
        side = min(w, h)
        im = im.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
        im = im.resize((size, size), Image.BOX)
        return (torch.from_numpy(np.asarray(im).copy()).float()[None, None] > 127).float().to(device)
    try:
        x0, y0, x1, y1 = (float(v) for v in spec.split(","))
    except ValueError:
        raise SystemExit(f"--mask {spec!r}: expected 'center', four fractions x0,y0,x1,y1, or a mask image path") from None
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise SystemExit(f"--mask {spec!r}: fractions must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    m = torch.zeros(1, 1, size, size, device=device)
    m[..., int(y0 * size):max(int(y0 * size) + 1, round(y1 * size)), int(x0 * size):max(int(x0 * size) + 1, round(x1 * size))] = 1
    return m


def encode_caption(caption: str, max_len: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize one caption with the TinyStories BPE used for training; returns ``(ids, mask)`` of shape (1, L)."""
    from nano_everything.core.modules import Tokenizer

    tok = Tokenizer.from_files(VOCAB, MERGES, special_tokens=["<|endoftext|>"])
    toks = tok.encode(caption.strip())
    if len(toks) > max_len:
        print(f"warning: caption is {len(toks)} BPE tokens, the model reads only the first {max_len} "
              f"(≈ {tok.decode(toks[:max_len])!r})", flush=True)
        toks = toks[:max_len]
    ids = torch.full((1, max_len), PAD_ID, dtype=torch.long)
    mask = torch.zeros(1, max_len, dtype=torch.bool)
    ids[0, : len(toks)] = torch.tensor(toks)
    mask[0, : len(toks)] = True
    return ids.to(device), mask.to(device)


def save_grid(path: str, tiles: list[tuple[str, torch.Tensor]], caption: str, upscale: int = 4) -> None:
    """Side-by-side PNG: labelled tiles (``(3, H, W)`` in [-1, 1]) in a row, caption underneath."""
    from PIL import Image, ImageDraw

    h, w = tiles[0][1].shape[-2:]
    hs, ws, pad, text_h = h * upscale, w * upscale, 6, 14
    sheet = Image.new("RGB", (len(tiles) * (ws + pad) + pad, hs + 2 * text_h + 3 * pad), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(tiles):
        x = pad + i * (ws + pad)
        draw.text((x, pad), label, fill=(0, 0, 0))
        tile = Image.fromarray(to_uint8(img[None])[0].numpy()).resize((ws, hs), Image.NEAREST)
        sheet.paste(tile, (x, pad + text_h))
    draw.text((pad, 2 * pad + text_h + hs), caption[:120], fill=(0, 0, 0))
    sheet.save(path)


@torch.no_grad()
def play(args) -> None:
    """Run the trained model on one user image / caption and write the result as PNGs."""
    import random

    # 1. validate everything the user typed before touching the 200 MB checkpoint
    if args.task != "t2i" and not args.image:
        raise SystemExit(f"--image is required for --task {args.task} (only t2i runs from text alone)")
    if args.image:
        require_file(args.image, "input image", "pass any JPEG/PNG; it is center-cropped to a square and resized to 64x64")
    if args.cfg < 0 or args.steps < 1 or args.n < 1:
        raise SystemExit("--cfg must be >= 0, --steps and --n must be >= 1")
    if args.task == "inpaint":
        parse_mask(args.mask, 64, "cpu")  # fail fast on a malformed spec or a missing mask image
    out = args.out or str(data_dir("imggen") / "play" / f"{args.task}.png")
    stem, ext = os.path.splitext(out)
    if ext.lower() not in (".png", ".jpg", ".jpeg"):
        stem, ext = out, ".png"
    ckpt = str(RUNS / args.run / "ckpt.pt") if args.run else args.ckpt
    ckpt = str(require_ckpt("imggen", "final.pt", ckpt))
    # 2. seed everything that samples
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    set_threads()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(ckpt, device)
    size = model.cfg.image_size
    ids, tmask = encode_caption(args.caption or "", model.cfg.max_text_len, device)
    if not args.caption:  # no caption → the model sees null_text (unconditional on text)
        tmask[:] = False
    if args.image:
        from PIL import Image

        w, h = Image.open(args.image).size
        if max(w, h) > 1.5 * min(w, h):
            print(f"note: input is {w}x{h}; the center {min(w, h)}x{min(w, h)} square is used, the rest is cropped away",
                  flush=True)
    img = load_image(args.image, size, device) if args.image else torch.zeros(1, 3, size, size, device=device)
    hole = parse_mask(args.mask, size, device) if args.task == "inpaint" else None
    ref, drop = make_reference(img, args.task, mask=hole)
    n = args.n
    gen = torch.Generator(device=device).manual_seed(args.seed)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        out_imgs = sample(model, ids.expand(n, -1), tmask.expand(n, -1), ref.expand(n, -1, -1, -1), steps=args.steps,
                          scale=args.cfg, method=args.method, generator=gen, drop_ref=drop.expand(n)).float()
    if args.task == "inpaint" and args.keep_visible:  # paste the generated pixels only into the hole
        out_imgs = out_imgs * hole + img * (1 - hole)
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    from PIL import Image

    up = args.upscale
    # the primary artefact is the grid: what the model saw, then every sample
    shown_ref = ref[0, :3].clone()
    if args.task == "inpaint":  # paint the hole red so it is visible
        shown_ref = shown_ref * (1 - hole[0]) + torch.tensor([1.0, -1.0, -1.0], device=device).view(3, 1, 1) * hole[0]
    tiles = [("input", img[0]), ("model sees", shown_ref)] if args.image else []
    tiles += [(f"sample {i + 1}", out_imgs[i]) for i in range(n)]
    grid_path = stem + ext
    save_grid(grid_path, tiles, f"[{args.task}] {args.caption!r}  cfg={args.cfg} steps={args.steps} seed={args.seed}",
              upscale=up)
    sample_paths = []
    for i in range(n):
        sp = f"{stem}_sample{i + 1}{ext}"
        Image.fromarray(to_uint8(out_imgs[i:i + 1])[0].numpy()).resize((size * up, size * up), Image.NEAREST).save(sp)
        sample_paths.append(sp)
    print(f"checkpoint: {ckpt} (step {ck['step']}), device {device}")
    print(f"saved grid {grid_path}  (input | model sees | {n} samples, {size}x{size} upscaled x{up})")
    print(f"saved samples {sample_paths[0]} .. {sample_paths[-1]}")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    F = argparse.ArgumentDefaultsHelpFormatter
    tr = sub.add_parser("train", help="train from scratch or --resume", formatter_class=F)
    tr.add_argument("--run", default="dev", help="run name; writes to $NANO_DATA/imggen/runs/<run>")
    tr.add_argument("--steps", type=int, default=60000, help="optimizer steps (the cosine schedule ends here)")
    tr.add_argument("--batch", type=int, default=128, help="images per step")
    tr.add_argument("--lr", type=float, default=3e-4, help="peak learning rate; cosine decays to 0.1x")
    tr.add_argument("--warmup", type=int, default=1000, help="linear warm-up steps")
    tr.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    tr.add_argument("--ema", type=float, default=0.9995, help="EMA decay (with warm-up); samples/eval use the EMA")
    tr.add_argument("--p-drop", type=float, default=0.1, help="probability of dropping text, and independently the reference")
    tr.add_argument("--t-sampler", default="logit_normal", choices=("uniform", "logit_normal"), help="timestep distribution")
    tr.add_argument("--patch", type=int, default=4, help="patch side in pixels (64/patch)^2 target tokens")
    tr.add_argument("--max-text-len", type=int, default=32, help="caption tokens kept")
    tr.add_argument("--d-model", type=int, default=384, help="model width")
    tr.add_argument("--n-layers", type=int, default=8, help="DiT blocks")
    tr.add_argument("--n-heads", type=int, default=6, help="attention heads")
    tr.add_argument("--d-ff", type=int, default=1024, help="SwiGLU hidden width")
    tr.add_argument("--log-every", type=int, default=100, help="steps between log lines")
    tr.add_argument("--sample-every", type=int, default=2500, help="steps between sample sheets + checkpoints")
    tr.add_argument("--sample-steps", type=int, default=30, help="Euler steps for the training-time sample sheets")
    tr.add_argument("--cfg", type=float, default=2.0, help="guidance scale for the training-time sample sheets")
    tr.add_argument("--seed", type=int, default=0, help="seed for init, data order, noise")
    tr.add_argument("--task-mix", default="0.4,0.4,0.2", help="batch fraction for colorize,inpaint,t2i")
    tr.add_argument("--resume", default=None, help="checkpoint to continue from (model + EMA + optimizer if saved)")
    tr.add_argument("--dual-stream", action="store_true", help="optional: SD3/FLUX MMDiT blocks (separate text/image weights)")
    ev = sub.add_parser("eval", help="metrics vs copy baselines on held-out COCO val, plus sample sheets", formatter_class=F)
    ev.add_argument("--run", default="full", help="run name under $NANO_DATA/imggen/runs")
    ev.add_argument("--steps", type=int, default=50, help="Euler steps")
    ev.add_argument("--cfg", type=float, default=2.0, help="guidance scale (1.0 = unguided)")
    ev.add_argument("--n-eval", type=int, default=1000, help="held-out images scored")
    ev.add_argument("--n-sheet", type=int, default=12, help="rows per sample sheet")
    ev.add_argument("--batch", type=int, default=250, help="sampling batch size")
    ev.add_argument("--out-dir", default="modules/04_imggen/samples", help="where metrics.json and the sheets go")
    pl = sub.add_parser("play", help="run the trained model on your own image / caption", formatter_class=F)
    pl.add_argument("--image", default=None,
                    help="any image file (required for colorize/inpaint); the center square is kept and resized to 64x64, "
                         "so a panorama loses its sides")
    pl.add_argument("--caption", default="", help="text prompt, COCO-caption style; empty = unconditional on text; "
                                                 "only the first 32 BPE tokens are read")
    pl.add_argument("--task", choices=TASKS, default="colorize",
                    help="colorize: the model sees the grayscale of --image; inpaint: it sees --image with a hole; "
                         "t2i: text only")
    pl.add_argument("--mask", default="center",
                    help="inpaint hole: 'center' (40%% square), 'x0,y0,x1,y1' as fractions of the image, or a mask image "
                         "(white = hole)")
    pl.add_argument("--keep-visible", action="store_true", help="inpaint: paste generated pixels only inside the hole")
    pl.add_argument("--out", default=None,
                    help="output PNG for the grid (input | model sees | samples); each sample is also written as "
                         "<out>_sampleK.png. Default: $NANO_DATA/imggen/play/<task>.png")
    pl.add_argument("--n", type=int, default=4, help="number of samples from different noise")
    pl.add_argument("--steps", type=int, default=50, help="Euler/Heun steps; 20 is nearly as good, 100 changes little")
    pl.add_argument("--cfg", type=float, default=2.0,
                    help="classifier-free guidance scale: 1.0 = unguided, 2-3 = stronger caption following, above ~3 "
                         "oversaturates")
    pl.add_argument("--method", choices=("euler", "heun"), default="euler", help="ODE solver (heun = 2 model calls/step)")
    pl.add_argument("--seed", type=int, default=0, help="seed for the noise; same seed + same inputs = same output")
    pl.add_argument("--upscale", type=int, default=4, help="nearest-neighbour upscale factor for the saved PNGs")
    pl.add_argument("--ckpt", default=DEFAULT_CKPT, help="checkpoint to load")
    pl.add_argument("--run", default=None, help="instead of --ckpt: a run name under $NANO_DATA/imggen/runs")
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    {"train": train, "eval": evaluate, "play": play}[a.cmd](a)
