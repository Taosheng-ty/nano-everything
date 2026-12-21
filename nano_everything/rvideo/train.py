"""Train / evaluate / play with Module 17 (``modules/17_rvideo/README.md``): a 3-D causal VAE, an action
classifier (the judge) and Module 5's video DiT in the VAE's latent space, on UCF-101.

    python -m nano_everything.rvideo.prepare download && python -m nano_everything.rvideo.prepare decode
    python -m nano_everything.rvideo.train train-vae        --run vae  --steps 20000 --batch 8   # ~1.1 GPU-hours
    python -m nano_everything.rvideo.train train-classifier --run clf  --steps 12000             # ~0.4 GPU-hours
    python -m nano_everything.rvideo.train encode           --vae-run vae                 # clips → latents, stats
    python -m nano_everything.rvideo.train train            --run dit  --steps 40000             # ~1.5 GPU-hours
    python -m nano_everything.rvideo.train release          --vae-run vae --clf-run clf --dit-run dit
    python -m nano_everything.rvideo.train eval                                           # modules/17_rvideo/samples.md
    python -m nano_everything.rvideo.train play --first-frame test:1234 --text "a person playing the cello"

All locations come from ``nano_everything.core.paths`` (``$NANO_DATA``, default ``./data``). Released checkpoints
(``data/rvideo/ckpt/{vae,dit,classifier}.pt``) are model-only + config; ``play`` defaults to them and runs on CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from nano_everything.rvideo import reference as R
from nano_everything.core.media_labels import BG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner
from nano_everything.core.paths import (DATA_ROOT, TOKENIZER_MERGES, TOKENIZER_VOCAB, ckpt_path, data_dir, require_ckpt,
                                require_file, run_dir, set_threads)

VOCAB, MERGES = str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES)
TRUTH_COLOR = (170, 176, 190)


def show(path) -> str:
    """Print paths relative to ``$NANO_DATA`` as ``data/...`` so logs and docs stay machine-independent."""
    p = os.path.abspath(str(path))
    root = os.path.abspath(str(DATA_ROOT))
    return "data" + p[len(root):] if p.startswith(root + os.sep) else str(path)


def load_split(split: str) -> R.ClipDataset:
    d = data_dir("rvideo")
    require_file(d / f"{split}_video.npy", f"UCF-101 {split} clips",
                 "python -m nano_everything.rvideo.prepare download && python -m nano_everything.rvideo.prepare decode")
    return R.ClipDataset(d / f"{split}_video.npy", d / f"{split}_labels.npy")


class Logger:
    def __init__(self, out: str) -> None:
        os.makedirs(out, exist_ok=True)
        self.f = open(os.path.join(out, "train.log"), "a")

    def __call__(self, msg: str) -> None:
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * step / max(1, args.warmup)
    p = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def device_of() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def save_ckpt(path: str, model, opt, step: int, cfg: dict, args, **extra) -> None:
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg, "args": vars(args), **extra}, path)


def maybe_resume(path: str, model, opt, device, say) -> int:
    if os.path.exists(path):
        ck = torch.load(path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        say(f"resumed from step {ck['step']}")
        return ck["step"]
    return 0


# --------------------------------------------------------------------------- #
# train-vae
# --------------------------------------------------------------------------- #


@torch.no_grad()
def eval_vae(vae: R.CausalVAE, test: R.ClipDataset, n: int, device: str, batch: int = 32, seed: int = 0) -> dict:
    """PSNR / SSIM of the mean-latent reconstruction vs the bilinear baseline on ``n`` fixed test clips."""
    vae.eval()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(test), generator=g)[:n]
    ps, ss, pb, sb = [], [], [], []
    for i in range(0, n, batch):
        x, _ = test.batch(idx[i:i + batch], device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            y = vae.reconstruct(x).float()
        b = R.bilinear_baseline(x)
        ps.append(R.psnr(y, x))
        ss.append(R.ssim(y, x))
        pb.append(R.psnr(b, x))
        sb.append(R.ssim(b, x))
    vae.train()
    return {"psnr": torch.cat(ps).mean().item(), "ssim": torch.cat(ss).mean().item(),
            "psnr_bilinear": torch.cat(pb).mean().item(), "ssim_bilinear": torch.cat(sb).mean().item(), "n": n}


def train_vae(args):
    device = device_of()
    torch.backends.cudnn.benchmark = True
    say = Logger(args.out)
    train, test = load_split("train"), load_split("test")
    cfg = R.VAEConfig(channels=tuple(args.channels), z_channels=args.z_channels, frames=train.T)
    torch.manual_seed(args.seed)
    vae = R.CausalVAE(cfg).to(device)
    say(f"config {json.dumps(asdict(cfg))}\nparams {sum(p.numel() for p in vae.parameters()) / 1e6:.2f}M  "
        f"train clips {len(train)}  test clips {len(test)}")
    opt = torch.optim.AdamW(vae.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    ckpt_file = os.path.join(args.out, "ckpt.pt")
    step0 = maybe_resume(ckpt_file, vae, opt, device, say) if args.resume else 0
    g = torch.Generator().manual_seed(args.seed + step0)
    gd = torch.Generator(device=device).manual_seed(args.seed + step0)
    t0, ema = time.time(), None
    for step in range(step0, args.steps):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, args)
        x, _, _, _ = train.sample(args.batch, g, device)
        x = R.augment(x, g)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            recon, mu, logvar = vae(x, gd)
            terms = R.vae_loss(x, recon.float(), mu.float(), logvar.float(), args.lambda_gdl, args.beta)
        opt.zero_grad(set_to_none=True)
        terms["total"].backward()
        gn = torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
        opt.step()
        ema = terms["total"].item() if ema is None else 0.98 * ema + 0.02 * terms["total"].item()
        if step % 100 == 0 or step == args.steps - 1:
            el = time.time() - t0
            say(f"step {step:6d} loss {terms['total'].item():.4f} ema {ema:.4f} l1 {terms['l1'].item():.4f} "
                f"gdl {terms['gdl'].item():.4f} kl {terms['kl'].item():.3f} gnorm {gn:.2f} lr {lr_at(step, args):.2e} "
                f"{el / 60:.1f}min {(step - step0 + 1) / max(el, 1e-6):.2f} it/s")
        if (step % args.eval_every == 0 and step > 0) or step == args.steps - 1:
            m = eval_vae(vae, test, 256, device)
            say(f"  eval@{step}: psnr {m['psnr']:.2f} dB (bilinear {m['psnr_bilinear']:.2f}) ssim {m['ssim']:.3f} "
                f"(bilinear {m['ssim_bilinear']:.3f}) on {m['n']} test clips")
            save_ckpt(ckpt_file, vae, opt, step + 1, asdict(cfg), args, eval=m)
    say(f"done in {(time.time() - t0) / 60:.1f} min; checkpoint {ckpt_file}")


# --------------------------------------------------------------------------- #
# train-classifier
# --------------------------------------------------------------------------- #


@torch.no_grad()
def eval_classifier(clf: R.ActionClassifier, test: R.ClipDataset, n: int | None, device: str, batch: int = 128) -> dict:
    clf.eval()
    n = n or len(test)
    idx = torch.arange(len(test))[:n] if n == len(test) else torch.randperm(len(test), generator=torch.Generator().manual_seed(0))[:n]
    top1 = top5 = 0
    for i in range(0, n, batch):
        x, y = test.batch(idx[i:i + batch], device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = clf(x).float()
        t5 = logits.topk(5, dim=-1).indices
        top1 += (t5[:, 0] == y).sum().item()
        top5 += (t5 == y[:, None]).any(1).sum().item()
    clf.train()
    return {"top1": top1 / n, "top5": top5 / n, "n": n, "chance": 1 / len(R.CLASSES)}


def train_classifier(args):
    device = device_of()
    torch.backends.cudnn.benchmark = True
    say = Logger(args.out)
    train, test = load_split("train"), load_split("test")
    torch.manual_seed(args.seed)
    clf = R.ActionClassifier(len(R.CLASSES), args.width, args.dropout).to(device)
    cfg = {"num_classes": len(R.CLASSES), "width": args.width, "dropout": args.dropout}
    say(f"config {json.dumps(cfg)}\nparams {sum(p.numel() for p in clf.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(clf.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)
    ckpt_file = os.path.join(args.out, "ckpt.pt")
    step0 = maybe_resume(ckpt_file, clf, opt, device, say) if args.resume else 0
    g = torch.Generator().manual_seed(args.seed + step0)
    t0, ema = time.time(), None
    for step in range(step0, args.steps):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, args)
        x, y, _, _ = train.sample(args.batch, g, device)
        x = R.classifier_augment(x, g)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = F.cross_entropy(clf(x).float(), y, label_smoothing=args.label_smoothing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if step % 100 == 0 or step == args.steps - 1:
            el = time.time() - t0
            say(f"step {step:6d} loss {loss.item():.4f} ema {ema:.4f} gnorm {gn:.2f} lr {lr_at(step, args):.2e} "
                f"{el / 60:.1f}min {(step - step0 + 1) / max(el, 1e-6):.2f} it/s")
        if (step % args.eval_every == 0 and step > 0) or step == args.steps - 1:
            m = eval_classifier(clf, test, None if step == args.steps - 1 else 1024, device)
            say(f"  eval@{step}: top1 {m['top1']:.3f} top5 {m['top5']:.3f} on {m['n']} test clips (chance {m['chance']:.3f})")
            save_ckpt(ckpt_file, clf, opt, step + 1, cfg, args, eval=m)
    say(f"done in {(time.time() - t0) / 60:.1f} min; checkpoint {ckpt_file}")


# --------------------------------------------------------------------------- #
# encode: clips → latents (+ per-channel stats)
# --------------------------------------------------------------------------- #


def load_vae(path, device: str) -> tuple[R.CausalVAE, R.LatentStats | None, dict]:
    ck = torch.load(require_ckpt("rvideo", "vae.pt", path), map_location=device)
    cfg = R.VAEConfig(**{k: (tuple(v) if k == "channels" else v) for k, v in ck["cfg"].items()})
    vae = R.CausalVAE(cfg).to(device).eval()
    vae.load_state_dict(ck["model"])
    stats = R.LatentStats(ck["latent_stats"]["mean"], ck["latent_stats"]["std"]) if "latent_stats" in ck else None
    return vae, stats, ck


def load_classifier(path, device: str) -> tuple[R.ActionClassifier, dict]:
    ck = torch.load(require_ckpt("rvideo", "classifier.pt", path), map_location=device)
    clf = R.ActionClassifier(**ck["cfg"]).to(device).eval()
    clf.load_state_dict(ck["model"])
    return clf, ck


def load_dit(path, device: str) -> tuple[R.VideoDiT, dict]:
    ck = torch.load(require_ckpt("rvideo", "dit.pt", path), map_location=device)
    cfg = R.VideoDiTConfig(**ck["cfg"])
    dit = R.VideoDiT(cfg).to(device).eval()
    dit.load_state_dict(ck["model"])
    return dit, ck


def load_model(vae_path=None, dit_path=None, device: str = "cpu") -> R.LatentVideoModel:
    vae, stats, _ = load_vae(vae_path, device)
    if stats is None:
        raise SystemExit("the VAE checkpoint has no latent stats: run `python -m nano_everything.rvideo.train encode` first")
    dit, ck = load_dit(dit_path, device)
    codec = R.TextCodec(VOCAB, MERGES, text_len=dit.cfg.text_len)
    return R.LatentVideoModel(vae, stats, dit, codec)


@torch.no_grad()
def encode_split(vae: R.CausalVAE, data: R.ClipDataset, device: str, batch: int, flip: bool) -> dict:
    mus, lvs = [], []
    for i in range(0, len(data), batch):
        x, _ = data.batch(torch.arange(i, min(i + batch, len(data))), device)
        if flip:
            x = x.flip(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            mu, lv = vae.encode(x)
        mus.append(mu.float().half().cpu())
        lvs.append(lv.float().half().cpu())
        if (i // batch) % 50 == 0:
            print(f"  {i}/{len(data)}", flush=True)
    return {"mu": torch.cat(mus), "logvar": torch.cat(lvs), "labels": data.labels.clone()}


def encode(args):
    device = device_of()
    path = os.path.join(str(run_dir("rvideo", args.vae_run)), "ckpt.pt") if args.vae_run else args.vae
    vae, _, ck = load_vae(path, device)
    out = data_dir("rvideo")
    for split in ("train", "test"):
        data = load_split(split)
        enc = encode_split(vae, data, device, args.batch, flip=False)
        if split == "train":
            flipped = encode_split(vae, data, device, args.batch, flip=True)
            enc = {"mu": torch.cat([enc["mu"], flipped["mu"]]), "logvar": torch.cat([enc["logvar"], flipped["logvar"]]),
                   "labels": torch.cat([enc["labels"], flipped["labels"]])}
            stats = R.LatentStats.from_latents(enc["mu"].float())
            ck["latent_stats"] = {"mean": stats.mean, "std": stats.std}
            torch.save(ck, path)
            print(f"latent stats: mean {[round(v, 3) for v in stats.mean.tolist()]} std {[round(v, 3) for v in stats.std.tolist()]}")
        torch.save(enc, out / f"{split}_latents.pt")
        print(f"{split}: mu {tuple(enc['mu'].shape)} → {show(out / f'{split}_latents.pt')}")


# --------------------------------------------------------------------------- #
# train: the latent DiT
# --------------------------------------------------------------------------- #


def train_dit(args):
    device = device_of()
    say = Logger(args.out)
    vae_path = os.path.join(str(run_dir("rvideo", args.vae_run)), "ckpt.pt") if args.vae_run else args.vae
    vae, stats, vck = load_vae(vae_path, device)
    if stats is None:
        raise SystemExit("the VAE checkpoint has no latent stats: run `python -m nano_everything.rvideo.train encode` first")
    lat_file = data_dir("rvideo") / "train_latents.pt"
    require_file(lat_file, "encoded train latents", "python -m nano_everything.rvideo.train encode --vae-run <run>")
    lat = torch.load(lat_file)
    mu, logvar, labels = lat["mu"], lat["logvar"], lat["labels"]          # 2.9 GB fp16: stays on the CPU, 64 clips/step move
    test = load_split("test")
    codec = R.TextCodec(VOCAB, MERGES, text_len=R.TEXT_LEN)
    cfg = R.latent_dit_config(vae.cfg, codec.vocab_size, codec.text_len, args.patch, args.d_model, args.layers, args.heads, args.d_ff)
    torch.manual_seed(args.seed)
    dit = R.VideoDiT(cfg).to(device)
    say(f"config {json.dumps(asdict(cfg))}\nparams {sum(p.numel() for p in dit.parameters()) / 1e6:.2f}M  "
        f"latents {tuple(mu.shape)} tokens/clip {cfg.num_video_tokens}+{cfg.text_len}  vae {show(vae_path)}")
    opt = torch.optim.AdamW(dit.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    ckpt_file = os.path.join(args.out, "ckpt.pt")
    step0 = maybe_resume(ckpt_file, dit, opt, device, say) if args.resume else 0
    g = torch.Generator(device=device).manual_seed(args.seed + step0)
    cond_choices = torch.tensor([0, 1, 1, 1], device=device)   # T2V 1/4 of the time, I2V 3/4
    model = R.LatentVideoModel(vae, stats, dit, codec)
    t0, ema = time.time(), None
    for step in range(step0, args.steps):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, args)
        idx = torch.randint(0, len(mu), (args.batch,), generator=g, device=device).cpu()
        z = R.reparameterize(mu[idx].to(device).float(), logvar[idx].to(device).float(), g)
        z0 = stats.normalize(z)
        variants = torch.randint(0, 1000, (args.batch,), generator=g, device=device)
        texts = [R.caption(R.CLASSES[int(c)], int(v)) for c, v in zip(labels[idx].tolist(), variants.tolist())]
        ids, mask = codec.encode(texts, device)
        num_clean = cond_choices[torch.randint(0, len(cond_choices), (args.batch,), generator=g, device=device)]
        cm = R.make_clean_mask(args.batch, cfg.num_frames, num_clean, device)
        mask, cm = R.apply_condition_dropout(mask, cm, p_text=args.p_drop_text, p_frames=0.0, generator=g)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = R.latent_flow_loss(dit, z0, ids, mask, cm, g)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if step % 100 == 0 or step == args.steps - 1:
            el = time.time() - t0
            say(f"step {step:6d} loss {loss.item():.4f} ema {ema:.4f} gnorm {gn:.2f} lr {lr_at(step, args):.2e} "
                f"{el / 60:.1f}min {(step - step0 + 1) / max(el, 1e-6):.2f} it/s")
        if (step % args.eval_every == 0 and step > 0) or step == args.steps - 1:
            dit.eval()
            m = quick_eval(model, test, 64, device, steps=args.eval_steps)
            dit.train()
            say(f"  eval@{step}: I2V first-4 psnr {m['psnr']:.2f} dB (repeat-first {m['psnr_repeat']:.2f}) "
                f"motion {m['motion']:.2f} (real {m['motion_real']:.2f})  T2V motion {m['motion_t2v']:.2f}")
            save_ckpt(ckpt_file, dit, opt, step + 1, asdict(cfg), args, eval=m)
    say(f"done in {(time.time() - t0) / 60:.1f} min; checkpoint {ckpt_file}")


@torch.no_grad()
def quick_eval(model: R.LatentVideoModel, test: R.ClipDataset, n: int, device: str, steps: int = 16, seed: int = 1234) -> dict:
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(test), generator=g)[:n]
    x, y = test.batch(idx, device)
    texts = [R.caption(R.CLASSES[int(c)]) for c in y.tolist()]
    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        out = torch.cat([model.generate(texts[i:i + 16], x[i:i + 16, 0], steps=steps, generator=gen).float() for i in range(0, n, 16)])
        out_t2v = torch.cat([model.generate(texts[i:i + 16], None, steps=steps, generator=gen).float() for i in range(0, n, 16)])
    s = R.continuation_scores(out, x)
    sr = R.continuation_scores(R.repeat_first_frame(x), x)
    return {"psnr": s.psnr, "ssim": s.ssim, "psnr_repeat": sr.psnr, "ssim_repeat": sr.ssim,
            "motion": R.motion_magnitude(out).mean().item(), "motion_real": R.motion_magnitude(x).mean().item(),
            "motion_t2v": R.motion_magnitude(out_t2v).mean().item(), "n": n}


# --------------------------------------------------------------------------- #
# release: model-only checkpoints into data/rvideo/ckpt/
# --------------------------------------------------------------------------- #


def release(args):
    out = ckpt_path("rvideo", "x").parent
    out.mkdir(parents=True, exist_ok=True)
    for run, name, keep in ((args.vae_run, "vae.pt", ("latent_stats",)), (args.clf_run, "classifier.pt", ()), (args.dit_run, "dit.pt", ())):
        if not run:
            continue
        ck = torch.load(os.path.join(str(run_dir("rvideo", run)), "ckpt.pt"), map_location="cpu")
        slim = {"model": ck["model"], "cfg": ck["cfg"], "step": ck["step"], "eval": ck.get("eval")}
        for k in keep:
            if k in ck:
                slim[k] = ck[k]
        torch.save(slim, out / name)
        print(f"wrote {show(out / name)} (step {ck['step']}, {sum(v.numel() for v in ck['model'].values()) / 1e6:.2f}M params)")


# --------------------------------------------------------------------------- #
# rendering: bannered GIFs with INPUT (amber) / OUTPUT (green) / truth (grey) panels
# --------------------------------------------------------------------------- #


def to_pil(frame: torch.Tensor, scale: int) -> Image.Image:
    a = (frame.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(a).resize((a.shape[1] * scale, a.shape[0] * scale), Image.NEAREST)


def panel_row(panels: list[tuple[torch.Tensor, str, tuple]], scale: int, label_size: int = 15, border: bool = False) -> Image.Image:
    """``[(frame (3, S, S), label, colour), ...]`` side by side with a label above each; coloured frame borders."""
    gap, top = 12, label_size + 12
    ims = [to_pil(f, scale) for f, _, _ in panels]
    w, h = ims[0].size
    out = Image.new("RGB", (len(ims) * w + (len(ims) - 1) * gap, top + h), BG)
    d = ImageDraw.Draw(out)
    f = font(label_size, bold=True)
    for i, (im, (_, label, color)) in enumerate(zip(ims, panels)):
        x = i * (w + gap)
        d.text((x + w // 2, top // 2), label, fill=color, font=f, anchor="mm")
        out.paste(im, (x, top))
        d.rectangle([x, top, x + w - 1, top + h - 1], outline=color, width=3)
    return out


def save_gif(path, frames: list[Image.Image], duration: int = 125, hold_first: int = 500, hold_last: int = 700,
             colors: int = 192) -> None:
    durs = [duration] * len(frames)
    durs[0], durs[-1] = hold_first, hold_last
    q = [f.quantize(colors=colors, method=Image.MEDIANCUT) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False)


def render_clip_gif(path, first_frame: torch.Tensor | None, gen: torch.Tensor, truth: torch.Tensor | None,
                    caption: str, verdict: str, scale: int = 3) -> None:
    """One GIF: banner (INPUT caption, OUTPUT verdict) over [given first frame (amber) | generated (green) |
    true continuation (grey, if known)]; the generated and true panels animate, the given frame is static."""
    T = gen.shape[0]
    frames = []
    for t in range(T):
        panels = []
        if first_frame is not None:
            panels.append((first_frame, "given first frame", INPUT_COLOR))
        panels.append((gen[t], f"generated  t={t:02d}", OUTPUT_COLOR))
        if truth is not None:
            panels.append((truth[t], "real continuation", TRUTH_COLOR))
        frames.append(panel_row(panels, scale))
    banner = io_banner(frames[0].width, caption, verdict, size=16)
    save_gif(path, [with_banner(f, banner) for f in frames])


# --------------------------------------------------------------------------- #
# eval: the full table with baselines → modules/17_rvideo/samples.md
# --------------------------------------------------------------------------- #


def batched(fn, xs: torch.Tensor, batch: int, *rest):
    outs = []
    for i in range(0, len(xs), batch):
        outs.append(fn(xs[i:i + batch], *(r[i:i + batch] for r in rest)))
    return torch.cat(outs)


def evaluate(args):
    device = device_of()
    model = load_model(args.vae, args.dit, device)
    clf, cck = load_classifier(args.classifier, device)
    vae = model.vae
    dit_step = torch.load(require_ckpt('rvideo', 'dit.pt', args.dit), map_location='cpu')['step']
    test = load_split("test")
    os.makedirs(args.samples, exist_ok=True)
    n = args.num_clips
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(test), generator=g)
    idx, idx_other = perm[:n], perm[n:2 * n]                     # two disjoint halves of the held-out split
    x, y = test.batch(idx, device)
    x_other, y_other = test.batch(idx_other, device)
    texts = [R.caption(R.CLASSES[int(c)]) for c in y.tolist()]
    ac = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")

    def run(gen_fn):
        with ac:
            return gen_fn().float()

    print(f"VAE reconstruction + judge on {n} test clips", flush=True)
    recon = batched(lambda v: run(lambda: vae.reconstruct(v)), x, 16)
    bil = R.bilinear_baseline(x)
    vae_rows = [("3-D causal VAE (mean latent)", recon), ("bilinear 4x space / 4x time", bil)]
    vae_table = {name: {"psnr": R.psnr(v, x).mean().item(), "ssim": R.ssim(v, x).mean().item()} for name, v in vae_rows}
    clf_test = eval_classifier(clf, test, None, device)
    gen_seed = torch.Generator(device=device).manual_seed(1)
    print("generating I2V / T2V", flush=True)
    i2v = batched(lambda v, t: run(lambda: model.generate(t, v[:, 0], steps=args.steps, guidance=args.guidance, generator=gen_seed)), x, 64, np.array(texts))
    t2v = batched(lambda v, t: run(lambda: model.generate(list(t), None, steps=args.steps, guidance=args.guidance, generator=gen_seed)), x, 64, np.array(texts))
    rep = R.repeat_first_frame(x)
    gp = torch.Generator().manual_seed(2)
    pool_idx = []                                                            # another *held-out* clip of the same class
    for i, c in zip(idx.tolist(), y.tolist()):
        cands = [j for j in (test.labels == c).nonzero().flatten().tolist() if j != i] or [i]
        pool_idx.append(cands[torch.randint(0, len(cands), (1,), generator=gp).item()])
    pool_video, pool_labels = test.batch(torch.tensor(pool_idx), device)
    rnd = R.random_same_class(x, y, pool_video, pool_labels, gp)
    rows = [("real test clips", x, y, True), ("real test clips, other half (FD floor)", x_other, y_other, False),
            ("VAE reconstruction of real", recon, y, True), ("I2V: first frame + caption", i2v, y, True),
            ("T2V: caption only", t2v, y, False), ("baseline: repeat first frame", rep, y, True),
            ("baseline: another real clip of the class", rnd, y, True)]
    with ac:
        judged = {name: R.judge(clf, v, lab) for name, v, lab, _ in rows}
        ref_feats = judged["real test clips"]["features"]
    table = {}
    for name, v, lab, shares_first in rows:
        j = judged[name]
        cs = R.continuation_scores(v, x) if shares_first else None
        table[name] = {"top1": j["top1"], "top5": j["top5"], "fd": R.frechet_distance(ref_feats, j["features"]) if name != "real test clips" else 0.0,
                       "psnr4": cs.psnr if cs else None, "ssim4": cs.ssim if cs else None, "motion": R.motion_magnitude(v).mean().item()}
    # CFG sweep on a subset
    sweep = {}
    m = min(args.sweep_clips, n)
    for gsc in args.guidance_list:
        gen_seed = torch.Generator(device=device).manual_seed(3)
        o = batched(lambda v, t: run(lambda: model.generate(list(t), v[:, 0], steps=args.steps, guidance=gsc, generator=gen_seed)), x[:m], 64, np.array(texts[:m]))
        with ac:
            j = R.judge(clf, o, y[:m])
        sweep[gsc] = {"top1": j["top1"], "top5": j["top5"], "fd": R.frechet_distance(ref_feats[:m], j["features"]),
                      "psnr4": R.continuation_scores(o, x[:m]).psnr, "motion": R.motion_magnitude(o).mean().item()}
    # sample GIFs: first 8 I2V and 4 T2V
    j_i2v, j_t2v = judged["I2V: first frame + caption"], judged["T2V: caption only"]
    lines = ["# Module 17 samples and metrics: real video in a 3-D causal VAE latent space\n",
             f"Checkpoints `{show(ckpt_path('rvideo', 'vae.pt'))}`, `{show(ckpt_path('rvideo', 'dit.pt'))}` (step {dit_step}), "
             f"`{show(ckpt_path('rvideo', 'classifier.pt'))}`. {n} held-out UCF-101 test clips (33 frames, 8 fps, 64x64), "
             f"{args.steps} Euler steps, guidance {args.guidance}. Written by `python -m nano_everything.rvideo.train eval`.\n",
             "## VAE reconstruction (held-out clips)\n", "| codec | PSNR (dB) | SSIM | compression |", "|---|---|---|---|"]
    comp = (3 * test.T * 64 * 64) / (vae.cfg.latent_frames * vae.cfg.z_channels * 16 * 16)
    for name, v in vae_table.items():
        lines.append(f"| {name} | {v['psnr']:.2f} | {v['ssim']:.3f} | {comp:.0f}x |")
    lines += ["", "## The judge: action classifier on real test clips\n",
              f"| | top-1 | top-5 | chance |\n|---|---|---|---|\n| {len(R.CLASSES)}-way, {clf_test['n']} test clips | {clf_test['top1']:.3f} | {clf_test['top5']:.3f} | {clf_test['chance']:.3f} |",
              "", "## Generated clips vs real, with baselines\n",
              "FD = Fréchet distance in the judge's penultimate features against the real test clips (FVD-style with an in-repo classifier; "
              "not comparable to published FVD). PSNR/SSIM-4 = first 4 generated frames vs the true continuation (I2V shares the first frame). "
              "Motion = mean |frame difference| in grey levels.\n",
              "| clips | judge top-1 | judge top-5 | FD vs real test | PSNR-4 | SSIM-4 | motion |", "|---|---|---|---|---|---|---|"]
    for name, v in table.items():
        p4 = f"{v['psnr4']:.2f}" if v["psnr4"] is not None else "—"
        s4 = f"{v['ssim4']:.3f}" if v["ssim4"] is not None else "—"
        lines.append(f"| {name} | {v['top1']:.3f} | {v['top5']:.3f} | {v['fd']:.1f} | {p4} | {s4} | {v['motion']:.2f} |")
    lines += ["", f"## Classifier-free guidance sweep (I2V, {m} clips)\n", "| guidance | judge top-1 | judge top-5 | FD | PSNR-4 | motion |", "|---|---|---|---|---|---|"]
    for gsc, v in sweep.items():
        lines.append(f"| {gsc} | {v['top1']:.3f} | {v['top5']:.3f} | {v['fd']:.1f} | {v['psnr4']:.2f} | {v['motion']:.2f} |")
    lines += ["", "## Samples\n", "Amber: the given first frame and caption. Green: the 33 generated frames. Grey: the real continuation.\n"]
    for k in range(min(8, n)):
        name = f"i2v_{k:02d}.gif"
        verdict = f"judge: {R.CLASSES[int(j_i2v['pred'][k])]} (p(asked) {j_i2v['p_asked'][k]:.2f}); motion {R.motion_magnitude(i2v[k:k + 1]).item():.1f} vs real {R.motion_magnitude(x[k:k + 1]).item():.1f}"
        render_clip_gif(os.path.join(args.samples, name), x[k, 0].cpu(), i2v[k].cpu(), x[k].cpu(), texts[k], verdict)
        lines.append(f"**{texts[k]}** (true class {R.CLASSES[int(y[k])]}) — {verdict}  \n![]({os.path.basename(args.samples)}/{name})\n")
    lines.append("### Text only (no first frame)\n")
    for k in range(min(4, n)):
        name = f"t2v_{k:02d}.gif"
        verdict = f"text-only; judge: {R.CLASSES[int(j_t2v['pred'][k])]} (p(asked) {j_t2v['p_asked'][k]:.2f}); motion {R.motion_magnitude(t2v[k:k + 1]).item():.1f}"
        render_clip_gif(os.path.join(args.samples, name), None, t2v[k].cpu(), None, texts[k], verdict)
        lines.append(f"**{texts[k]}** — {verdict}  \n![]({os.path.basename(args.samples)}/{name})\n")
    with open(args.samples + ".md", "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.samples, "metrics.json"), "w") as f:
        json.dump({"vae": vae_table, "classifier": clf_test, "table": table, "cfg_sweep": {str(k): v for k, v in sweep.items()},
                   "num_clips": n, "steps": args.steps, "guidance": args.guidance}, f, indent=1)
    print("\n".join(lines[:40]))
    print("wrote", args.samples + ".md")


# --------------------------------------------------------------------------- #
# play
# --------------------------------------------------------------------------- #


def load_first_frame(spec: str, test: R.ClipDataset | None) -> tuple[torch.Tensor, torch.Tensor | None, int | None, str]:
    """``--first-frame`` → ``(frame (3, S, S), true clip (T, 3, S, S) | None, true class | None, description)``.
    ``test:<id>`` or a bare integer picks a held-out clip; anything else is an image file (centre-cropped, resized)."""
    if spec.startswith("test:") or spec.isdigit():
        if test is None:
            raise SystemExit("held-out clips not found; run `python -m nano_everything.rvideo.prepare`, or pass an image file")
        i = int(spec.split(":")[-1])
        if not 0 <= i < len(test):
            raise SystemExit(f"test clip id must be in 0..{len(test) - 1}")
        clip, label = test.batch([i])
        return clip[0, 0], clip[0], int(label[0]), f"held-out test clip {i} ({R.CLASSES[int(label[0])]})"
    if not os.path.exists(spec):
        raise SystemExit(f"--first-frame: file not found: {spec}")
    im = np.asarray(Image.open(spec).convert("RGB"))
    frame = R.to_float(R.center_crop_resize(im[None], R.SIZE))[0]
    return frame, None, None, spec


def play(args, parser: argparse.ArgumentParser):
    device = device_of() if not args.cpu else "cpu"
    if not args.text_only and not args.first_frame:
        parser.error("give --first-frame <png | test:<id>> or --text-only")
    model = load_model(args.vae, args.dit, device)
    clf = None
    clf_path = args.classifier or ckpt_path("rvideo", "classifier.pt")
    if os.path.exists(clf_path):
        clf, _ = load_classifier(clf_path, device)
    test_dir = data_dir("rvideo")
    test = load_split("test") if (test_dir / "test_video.npy").exists() else None
    first, truth, true_cls, source = (None, None, None, "none (text only)")
    if not args.text_only:
        first, truth, true_cls, source = load_first_frame(args.first_frame, test)
    torch.manual_seed(args.seed)
    g = torch.Generator(device=device).manual_seed(args.seed)
    t0 = time.time()
    out = model.generate([args.text], None if first is None else first[None], steps=args.steps, guidance=args.cfg,
                         method=args.method, generator=g)[0].float()
    el = time.time() - t0
    asked = R.class_of_caption(args.text)
    verdict_parts = [f"{out.shape[0]} frames at {R.FPS:.0f} fps, {R.SIZE}x{R.SIZE}; motion {R.motion_magnitude(out[None]).item():.1f}"]
    print(f'text: "{args.text}"\nfirst frame: {source}\ncheckpoints: {show(args.vae or ckpt_path("rvideo", "vae.pt"))} + {show(args.dit or ckpt_path("rvideo", "dit.pt"))}'
          f'\nsampled {args.steps} {args.method} steps, cfg {args.cfg}, on {device} in {el:.1f}s')
    if clf is not None:
        with torch.no_grad():
            probs = F.softmax(clf(out[None].to(device)), dim=-1)[0]
        top = probs.topk(3)
        tops = ", ".join(f"{R.CLASSES[int(i)]} {p:.2f}" for p, i in zip(top.values.tolist(), top.indices.tolist()))
        line = f"judge top-3: {tops}"
        if asked is not None:
            ok = "OK" if int(top.indices[0]) == asked else ("in top-5" if asked in probs.topk(5).indices.tolist() else "MISS")
            line += f"; asked class {R.CLASSES[asked]} p={probs[asked]:.2f} {ok}"
            verdict_parts.append(f"judge: {R.CLASSES[int(top.indices[0])]} ({probs[int(top.indices[0])]:.2f}) {ok}")
        print(line)
    if truth is not None:
        cs = R.continuation_scores(out[None], truth[None].to(out))
        cr = R.continuation_scores(R.repeat_first_frame(truth[None]), truth[None])
        print(f"first 4 generated frames vs the real continuation: PSNR {cs.psnr:.2f} dB (repeat-first-frame {cr.psnr:.2f}); "
              f"motion {R.motion_magnitude(out[None]).item():.1f} vs real {R.motion_magnitude(truth[None]).item():.1f}")
        verdict_parts.append(f"PSNR-4 {cs.psnr:.1f} dB (repeat {cr.psnr:.1f})")
    base = args.out[:-4] if args.out.endswith(".gif") else args.out
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    render_clip_gif(base + ".gif", None if first is None else first.cpu(), out.cpu(), None if truth is None else truth.cpu(),
                    args.text, "; ".join(verdict_parts))
    to_pil(out[0].cpu(), 1).save(base + "_frame0.png")
    strip = np.concatenate([(out[t].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy() for t in range(0, out.shape[0], 4)], axis=1)
    Image.fromarray(strip).save(base + "_strip.png")
    print(f"wrote {base}.gif  {base}_strip.png  {base}_frame0.png")


# --------------------------------------------------------------------------- #


def main():
    Fm = argparse.ArgumentDefaultsHelpFormatter
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, steps, batch, lr, warmup=500, eval_every=1000):
        p.add_argument("--run", default=p.prog.split()[-1], help="run name -> data/rvideo/runs/<run>/")
        p.add_argument("--out", default=None, help="explicit output dir (overrides --run)")
        p.add_argument("--steps", type=int, default=steps)
        p.add_argument("--batch", type=int, default=batch)
        p.add_argument("--lr", type=float, default=lr)
        p.add_argument("--warmup", type=int, default=warmup)
        p.add_argument("--eval-every", type=int, default=eval_every)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--resume", action="store_true")

    tv = sub.add_parser("train-vae", help="train the 3-D causal VAE", formatter_class=Fm)
    common(tv, 20000, 16, 2e-4)
    tv.add_argument("--channels", type=int, nargs=3, default=[64, 128, 256])
    tv.add_argument("--z-channels", type=int, default=8)
    tv.add_argument("--lambda-gdl", type=float, default=1.0)
    tv.add_argument("--beta", type=float, default=1e-4, help="KL weight (per-element means)")
    tc = sub.add_parser("train-classifier", help="train the action-classifier judge", formatter_class=Fm)
    common(tc, 12000, 64, 1e-3)
    tc.add_argument("--width", type=int, default=48)
    tc.add_argument("--dropout", type=float, default=0.3)
    tc.add_argument("--wd", type=float, default=0.05)
    tc.add_argument("--label-smoothing", type=float, default=0.1)
    en = sub.add_parser("encode", help="encode every clip with the VAE; store latents + per-channel stats", formatter_class=Fm)
    en.add_argument("--vae-run", default=None)
    en.add_argument("--vae", default=None, help="VAE checkpoint (default data/rvideo/ckpt/vae.pt)")
    en.add_argument("--batch", type=int, default=64)
    td = sub.add_parser("train", help="train the latent video DiT", formatter_class=Fm)
    common(td, 40000, 64, 3e-4, warmup=1000, eval_every=2000)
    td.add_argument("--vae-run", default=None)
    td.add_argument("--vae", default=None)
    td.add_argument("--patch", type=int, default=2)
    td.add_argument("--d-model", type=int, default=384)
    td.add_argument("--layers", type=int, default=10)
    td.add_argument("--heads", type=int, default=6)
    td.add_argument("--d-ff", type=int, default=1024)
    td.add_argument("--p-drop-text", type=float, default=0.1)
    td.add_argument("--eval-steps", type=int, default=16)
    rl = sub.add_parser("release", help="copy model-only checkpoints to data/rvideo/ckpt/", formatter_class=Fm)
    rl.add_argument("--vae-run", default=None)
    rl.add_argument("--clf-run", default=None)
    rl.add_argument("--dit-run", default=None)
    ev = sub.add_parser("eval", help="full metric table with baselines + sample GIFs", formatter_class=Fm)
    ev.add_argument("--vae", default=None)
    ev.add_argument("--dit", default=None)
    ev.add_argument("--classifier", default=None)
    ev.add_argument("--samples", default="modules/17_rvideo/samples")
    ev.add_argument("--num-clips", type=int, default=512)
    ev.add_argument("--sweep-clips", type=int, default=256)
    ev.add_argument("--steps", type=int, default=32)
    ev.add_argument("--guidance", type=float, default=2.0)
    ev.add_argument("--guidance-list", type=float, nargs="+", default=[1.0, 2.0, 3.0, 5.0])
    pl = sub.add_parser("play", help="first frame + caption -> GIF (CPU is fine)", formatter_class=Fm)
    pl.add_argument("--text", required=True, help='caption, e.g. "a person playing the cello"')
    pl.add_argument("--first-frame", default=None, help="PNG/JPG, or test:<id> for a held-out clip (then the real continuation is shown)")
    pl.add_argument("--text-only", action="store_true", help="no first frame (T2V)")
    pl.add_argument("--cfg", type=float, default=2.0, help="classifier-free guidance on the text (1 = off)")
    pl.add_argument("--steps", type=int, default=32)
    pl.add_argument("--method", default="euler", choices=["euler", "heun"])
    pl.add_argument("--seed", type=int, default=0)
    pl.add_argument("--out", default=str(data_dir("rvideo") / "play" / "sample"), help="output prefix (.gif, _strip.png, _frame0.png)")
    pl.add_argument("--vae", default=None)
    pl.add_argument("--dit", default=None)
    pl.add_argument("--classifier", default=None)
    pl.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.cmd in ("train-vae", "train-classifier", "train"):
        args.out = args.out or str(run_dir("rvideo", args.run))
        {"train-vae": train_vae, "train-classifier": train_classifier, "train": train_dit}[args.cmd](args)
    elif args.cmd == "encode":
        encode(args)
    elif args.cmd == "release":
        release(args)
    elif args.cmd == "eval":
        set_threads()
        evaluate(args)
    else:
        set_threads()
        play(args, pl)


if __name__ == "__main__":
    main()
