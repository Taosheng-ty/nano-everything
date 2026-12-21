"""Train / evaluate / play with the video DiT of ``modules/05_video/README.md`` (Module 5).

    python -m nano_everything.video.train prepare                       # download raw MNIST into data/video/
    python -m nano_everything.video.train train --run smoke --steps 3000  # minutes
    python -m nano_everything.video.train train --run full --steps 40000 --lr 3e-4
    python -m nano_everything.video.train eval --run full          # writes modules/05_video/results.md
    python -m nano_everything.video.train play --text "a 3 moves right slowly and bounces, a 7 moves up quickly."

All locations come from ``nano_everything.core.paths`` (``$NANO_DATA``, default ``./data``). Data is
generated on the fly on the GPU from the raw MNIST digits in ``data/video/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from dataclasses import asdict

import numpy as np
import torch
from PIL import Image

from nano_everything.video import reference as V
from nano_everything.core.paths import (DATA_ROOT, TOKENIZER_MERGES, TOKENIZER_VOCAB, data_dir, require_ckpt,
                                require_file, run_dir, set_threads)

VOCAB, MERGES = str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES)
MNIST_FILES = ("train-images-idx3-ubyte", "train-labels-idx1-ubyte")
MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def show(path: str) -> str:
    """Print paths relative to ``$NANO_DATA`` as ``data/...`` so logs and docs stay machine-independent."""
    p = os.path.abspath(path)
    root = os.path.abspath(str(DATA_ROOT))
    return "data" + p[len(root):] if p.startswith(root + os.sep) else path


def mnist_dir(args=None) -> str:
    """``--mnist`` if given, else ``data/video/`` (``$NANO_DATA/video``)."""
    return getattr(args, "mnist", None) or str(data_dir("video"))


def require_mnist(root: str) -> str:
    """Exit with a one-line hint if the raw MNIST IDX files are missing."""
    require_file(os.path.join(root, MNIST_FILES[0]), "raw MNIST (train-images-idx3-ubyte)",
                 "python -m nano_everything.video.train prepare")
    return root


def prepare(args):
    """Download the two raw MNIST IDX files (10 MB gzipped, 45 MB on disk) into ``data/video/``."""
    import gzip
    import urllib.request
    root = mnist_dir(args)
    os.makedirs(root, exist_ok=True)
    for name in MNIST_FILES:
        dst = os.path.join(root, name)
        if os.path.exists(dst):
            print(f"  {dst} exists")
            continue
        with urllib.request.urlopen(MNIST_URL + name + ".gz") as r:
            data = gzip.decompress(r.read())
        with open(dst, "wb") as f:
            f.write(data)
        print(f"  wrote {dst} ({len(data) / 2**20:.1f} MB)")


def build(args, device):
    images, labels = V.load_mnist(require_mnist(mnist_dir(args)))
    world = V.MovingMNIST(images, labels, args.frame_size, args.digit_size, args.frames, args.max_digits, device=device)
    codec = V.TextCodec(VOCAB, MERGES, text_len=V.TEXT_LEN)
    cfg = V.VideoDiTConfig(frame_size=args.frame_size, num_frames=args.frames, patch=args.patch, d_model=args.d_model,
                           num_layers=args.layers, num_heads=args.heads, d_ff=args.d_ff,
                           vocab_size=codec.vocab_size, text_len=codec.text_len)
    return world, codec, cfg


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * step / args.warmup
    p = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "train.log"), "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    world, codec, cfg = build(args, device)
    torch.manual_seed(args.seed)
    model = V.VideoDiT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    say(f"config {json.dumps(asdict(cfg))}\nparams {n_params/1e6:.2f}M  tokens/clip {cfg.num_video_tokens}+{cfg.text_len}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(args.seed)
    cond_choices = torch.tensor([0, 1, 1, 1, 4, 4], device=device)  # num clean frames per sample
    step0 = 0
    ckpt_file = os.path.join(args.out, "ckpt.pt")
    if args.resume and os.path.exists(ckpt_file):
        ck = torch.load(ckpt_file, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step0 = ck["step"]
        say(f"resumed from step {step0}")
    t0 = time.time()
    ema = None
    for step in range(step0, args.steps):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, args)
        video, clips = world.sample(args.batch, g)
        ids, mask = codec.encode([c.text for c in clips], device)
        num_clean = cond_choices[torch.randint(0, len(cond_choices), (args.batch,), generator=g, device=device)]
        cm = V.make_clean_mask(args.batch, cfg.num_frames, num_clean, device)
        mask, cm = V.apply_condition_dropout(mask, cm, p_text=args.p_drop_text, p_frames=0.0, generator=g)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda" and not args.fp32)):
            loss = V.flow_matching_loss(model, video, ids, mask, cm, g)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if step % 100 == 0 or step == args.steps - 1:
            el = time.time() - t0
            say(f"step {step:6d} loss {loss.item():.4f} ema {ema:.4f} gnorm {gn:.2f} lr {lr_at(step, args):.2e} "
                f"{el/60:.1f}min {(step - step0 + 1)/max(el,1e-6):.1f} it/s")
        if (step % args.eval_every == 0 and step > 0) or step == args.steps - 1:
            model.eval()
            rep, *_ = V.evaluate(model, world, codec, num_clips=64, num_cond=1, steps=args.eval_steps, device=device)
            model.train()
            say(f"  eval@{step}: psnr {rep.psnr_model:.2f} (repeat-last {rep.psnr_repeat_last:.2f}) "
                f"ssim {rep.ssim_model:.3f} ({rep.ssim_repeat_last:.3f}) dir-acc {rep.direction_acc:.2f} (chance {rep.direction_acc_chance:.3f})")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1,
                        "cfg": asdict(cfg), "args": vars(args)}, ckpt_file)
    say(f"done in {(time.time()-t0)/60:.1f} min; checkpoint {ckpt_file}")


def to_strip(video: torch.Tensor) -> np.ndarray:
    """(T, 1, S, S) in [0,1] → uint8 (S, T*S) horizontal strip."""
    v = (video[:, 0].clamp(0, 1) * 255).round().byte().cpu().numpy()
    return np.concatenate(list(v), axis=1)


def save_gif(path, video: torch.Tensor, scale=4):
    frames = [(f[0].clamp(0, 1) * 255).round().byte().cpu().numpy() for f in video]
    ims = [Image.fromarray(f).resize((f.shape[1] * scale, f.shape[0] * scale), Image.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=120, loop=0)


def build_world(ck, device: str, mnist: str | None = None) -> V.MovingMNIST:
    """The simulator the checkpoint was trained on (needs the raw MNIST files)."""
    cfg, a = V.VideoDiTConfig(**ck["cfg"]), ck["args"]
    images, labels = V.load_mnist(require_mnist(mnist or str(data_dir("video"))))
    return V.MovingMNIST(images, labels, cfg.frame_size, a["digit_size"], cfg.num_frames, a["max_digits"], device=device)


def load_checkpoint(path: str, device: str, mnist: str | None = None):
    """Rebuild (ck, cfg, world, codec, model) from a ``train`` checkpoint."""
    ck = torch.load(require_ckpt("video", "final.pt", path), map_location=device)
    cfg = V.VideoDiTConfig(**ck["cfg"])
    world = build_world(ck, device, mnist)
    codec = V.TextCodec(VOCAB, MERGES, text_len=cfg.text_len)
    model = V.VideoDiT(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return ck, cfg, world, codec, model


def evaluate_and_write(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck, cfg, world, codec, model = load_checkpoint(args.ckpt, device, args.mnist)
    os.makedirs(args.samples, exist_ok=True)
    lines = [f"# Module 5 results: text + image → video\n\nCheckpoint `{show(args.ckpt)}` (step {ck['step']}), {cfg.num_frames} frames of "
             f"{cfg.frame_size}x{cfg.frame_size}. Each strip: top = ground truth, bottom = generated; the first "
             f"`num_cond` frames are given.\n"]
    results = {}
    for num_cond in (1, 4):
        for steps in args.steps_list:
            rep, out, gt, clips = V.evaluate(model, world, codec, num_clips=args.num_clips, num_cond=num_cond,
                                             steps=steps, guidance=args.guidance, device=device)
            results[f"cond{num_cond}_steps{steps}"] = asdict(rep)
            print(f"cond={num_cond} steps={steps}: {rep}")
    # text control with 1 conditioning frame: same first frame, different captions
    lines.append("## Metrics\n\n| conditioning frames | sampler steps | PSNR model | PSNR repeat-last | SSIM model | SSIM repeat-last | direction acc | chance |\n|---|---|---|---|---|---|---|---|")
    for k, r in results.items():
        nc, st = k.replace("cond", "").split("_steps")
        lines.append(f"| {nc} | {st} | {r['psnr_model']:.2f} | {r['psnr_repeat_last']:.2f} | {r['ssim_model']:.3f} | {r['ssim_repeat_last']:.3f} | {r['direction_acc']:.2f} | {r['direction_acc_chance']:.3f} |")
    rep, out, gt, clips = V.evaluate(model, world, codec, num_clips=12, num_cond=1, steps=max(args.steps_list),
                                     guidance=args.guidance, device=device)
    lines.append("\n## First-frame + text → video (12 held-out clips)\n")
    for i in range(12):
        strip = np.concatenate([to_strip(gt[i]), to_strip(out[i])], axis=0)
        Image.fromarray(strip).resize((strip.shape[1] * 3, strip.shape[0] * 3), Image.NEAREST).save(f"{args.samples}/cond1_{i:02d}.png")
        save_gif(f"{args.samples}/cond1_{i:02d}.gif", out[i])
        lines.append(f"**{clips[i].text}**  \n![]({os.path.basename(args.samples)}/cond1_{i:02d}.png)\n")
    # same first frame, swapped caption → does the motion follow the text?
    single = [i for i, c in enumerate(clips) if len(c.labels) == 1][:4]
    if single:
        lines.append("\n## Same first frame, different caption (text control)\n")
        for i in single:
            c = clips[i]
            alts = [f"a {c.labels[0]} moves {V.direction_words(*d)} quickly." for d in [(-1, 0), (1, 0), (0, -1), (0, 1)]]
            ids, mask = codec.encode(alts, device)
            cond = gt[i : i + 1].expand(4, -1, -1, -1, -1).contiguous()
            cm = V.make_clean_mask(4, cfg.num_frames, 1, device)
            o = V.sample(model, ids, mask, cond, cm, steps=max(args.steps_list), guidance=args.guidance,
                         generator=torch.Generator(device=device).manual_seed(0))
            got = V.motion_direction(o).tolist()
            strip = np.concatenate([to_strip(o[j]) for j in range(4)], axis=0)
            Image.fromarray(strip).resize((strip.shape[1] * 3, strip.shape[0] * 3), Image.NEAREST).save(f"{args.samples}/control_{i:02d}.png")
            lines.append("rows: " + " / ".join(f"'{t}' → measured {tuple(gd)}" for t, gd in zip(alts, got)) +
                         f"  \n![]({os.path.basename(args.samples)}/control_{i:02d}.png)\n")
    # autoregressive-in-time
    out_ar = V.sample_autoregressive(model, *codec.encode([c.text for c in clips[:4]], device), gt[:4], num_cond=1,
                                     chunk=4, steps=max(args.steps_list), guidance=args.guidance,
                                     generator=torch.Generator(device=device).manual_seed(1))
    frames = torch.arange(1, cfg.num_frames, device=device)
    lines.append(f"\n## Autoregressive-in-time (chunks of 4): PSNR {V.psnr(out_ar, gt[:4], frames).mean():.2f} on 4 clips\n")
    for i in range(4):
        strip = np.concatenate([to_strip(gt[i]), to_strip(out_ar[i])], axis=0)
        Image.fromarray(strip).resize((strip.shape[1] * 3, strip.shape[0] * 3), Image.NEAREST).save(f"{args.samples}/ar_{i:02d}.png")
        lines.append(f"**{clips[i].text}**  \n![]({os.path.basename(args.samples)}/ar_{i:02d}.png)\n")
    with open(args.samples + ".md", "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.samples, "metrics.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", args.samples + ".md")


# --------------------------------------------------------------------------- #
# play: text (+ first frame | digits | video prefix) → GIF + strip
# --------------------------------------------------------------------------- #

def load_frames(path: str, S: int) -> torch.Tensor:
    """Read a video prefix from a ``.npz`` (array ``video``: (T, S, S) or (T, 1, S, S), float [0,1] or
    uint8) or any PIL-readable image/GIF (every frame, converted to grey and resized). → (T, 1, S, S)."""
    if path.endswith(".npz"):
        arr = np.load(path)
        v = arr["video"] if "video" in arr else arr[arr.files[0]]
        v = torch.from_numpy(np.asarray(v)).float()
        if v.dtype != torch.float32 or v.max() > 1.0:
            v = v / 255.0
        if v.dim() == 3:
            v = v[:, None]
        assert v.shape[-2:] == (S, S), f"expected {S}x{S} frames, got {tuple(v.shape)}"
        return v.clamp(0, 1)
    from PIL import ImageSequence
    im = Image.open(path)
    frames = [np.asarray(f.convert("L").resize((S, S), Image.BILINEAR), dtype=np.float32) / 255.0
              for f in ImageSequence.Iterator(im)]
    return torch.from_numpy(np.stack(frames))[:, None]


WORD_DIR = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
CLAUSE = re.compile(r"a (\d) moves ((?:up|down|left|right)(?: and (?:up|down|left|right))?)(?: (slowly|quickly))?")


def parse_caption(text: str) -> list[tuple[int, int, int, int]]:
    """``"a 3 moves up and right quickly, a 7 moves left"`` → ``[(3, -1, 1, 2), (7, 0, -1, 1)]``
    (digit, dy, dx, speed; speed defaults to 1 = slowly). Clauses that do not match are skipped."""
    out = []
    for digit, words, speed in CLAUSE.findall(text.lower()):
        dy = dx = 0
        for w in words.split(" and "):
            dy, dx = dy + WORD_DIR[w][0], dx + WORD_DIR[w][1]
        out.append((int(digit), dy, dx, 2 if speed == "quickly" else 1))
    return out


def oracle_video(world: V.MovingMNIST, idx: list[int], starts: list[tuple[int, int]],
                 motions: list[tuple[int, int, int]]) -> torch.Tensor:
    """What the simulator says must happen: digits ``idx`` from ``starts`` with (dy, dx, speed)
    ``motions``, with exact bounces. → ``(1, T, 1, S, S)``."""
    dev = world.device
    pos = np.stack([world.trajectory(st, dy, dx, sp, world.T)[0] for st, (dy, dx, sp) in zip(starts, motions)])
    digit_imgs = world.digits[torch.tensor(idx, device=dev)][None]
    return world.render(digit_imgs, torch.from_numpy(pos).to(dev)[None], torch.ones(1, len(idx), dtype=torch.bool, device=dev))


def synth_first_frame(world: V.MovingMNIST, digits: list[int], g: torch.Generator):
    """Render one frame with the requested MNIST digit classes at random bounce-safe positions.
    Returns ``(frame (1, 1, S, S), digit indices, start positions)`` so the oracle can be built."""
    dev = world.device
    if not 1 <= len(digits) <= world.max_digits:
        raise SystemExit(f"this model draws 1..{world.max_digits} digits per clip, got {digits}")
    idx, pos = [], []
    for lab in digits:
        pool = (world.labels == lab).nonzero().flatten()
        idx.append(pool[torch.randint(0, len(pool), (1,), generator=g, device=dev)].item())
        u = torch.rand(2, generator=g, device=dev).cpu().numpy()
        pos.append(world._safe_start(u, 1, 1, max(V.SPEEDS)))       # safe for any direction / speed
    D = len(digits)
    digit_imgs = world.digits[torch.tensor(idx, device=dev)][None]                 # (1, D, s, s)
    positions = torch.tensor(pos, device=dev).view(1, D, 1, 2)
    frame = world.render(digit_imgs, positions, torch.ones(1, D, dtype=torch.bool, device=dev))[:, 0]  # (1,1,S,S)
    return frame, idx, pos


def play(args, parser: argparse.ArgumentParser):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = str(require_ckpt("video", "final.pt", args.ckpt))
    # ---- validate the request before touching the model (rule: no tracebacks on user input) ----
    if args.continue_ and args.first_frame:
        parser.error("--continue and --first-frame are mutually exclusive")
    for flag, path in (("--continue", args.continue_), ("--first-frame", args.first_frame)):
        if path and not os.path.exists(path):
            parser.error(f"{flag} file not found: {path}")
    digits = None
    if not (args.continue_ or args.first_frame):
        raw = [d.strip() for d in args.digits.split(",")] if args.digits else re.findall(r"\b(\d)\b", args.text)
        if args.digits and not all(len(d) == 1 and d.isdigit() for d in raw):
            parser.error(f'--digits wants single digits separated by commas, e.g. "3,7"; got {args.digits!r}')
        digits = [int(d) for d in raw]
        if not digits:
            parser.error('nothing to draw: name a digit in --text ("a 3 moves right slowly and bounces."), '
                         "or pass --digits, --first-frame or --continue")
    ck = torch.load(ckpt, map_location=device)
    cfg = V.VideoDiTConfig(**ck["cfg"])
    T, S = cfg.num_frames, cfg.frame_size
    if digits is not None and len(digits) > ck["args"]["max_digits"]:
        raise SystemExit(f"this model was trained with at most {ck['args']['max_digits']} digits per clip; got {digits}")
    if args.num_cond is not None and not 1 <= args.num_cond < T:
        parser.error(f"--num-cond must be between 1 and {T - 1}: the model generates {T} frames and needs at least one to fill in")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    g = torch.Generator(device=device).manual_seed(args.seed)
    cond = torch.zeros(1, T, 1, S, S, device=device)
    oracle, parsed, note = None, [], None
    if args.continue_:
        prefix = load_frames(args.continue_, S).to(device)
        num_cond = min(len(prefix), T - 1) if args.num_cond is None else args.num_cond
        if num_cond > len(prefix):
            parser.error(f"--num-cond {num_cond} but {args.continue_} has only {len(prefix)} frames")
        cond[0, :num_cond] = prefix[:num_cond]
        source = f"{num_cond} frames of {args.continue_}"
    elif args.first_frame:
        cond[0, 0] = load_frames(args.first_frame, S)[0].to(device)
        num_cond, source = 1, args.first_frame
    else:
        world = build_world(ck, device, args.mnist)                 # text-only / --digits need the MNIST digits
        frame, idx, starts = synth_first_frame(world, digits, g)
        cond[0, 0] = frame[0]
        num_cond, source = 1, f"synthesised first frame with digits {digits}"
        parsed = parse_caption(args.text)
        if [d for d, *_ in parsed] == digits:                      # the text fully specifies the future
            oracle = oracle_video(world, idx, starts, [m[1:] for m in parsed])
        elif not parsed:
            note = ("note: the text does not follow the template "
                    '"a <digit> moves <up|down|left|right|up and left|...> [slowly|quickly]"; no simulator check')
        else:
            note = f"note: the text names digits {[d for d, *_ in parsed]} but the frame holds {digits}; no simulator check"
    codec = V.TextCodec(VOCAB, MERGES, text_len=cfg.text_len)
    model = V.VideoDiT(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    ids, mask = codec.encode([args.text], device)
    clean = V.make_clean_mask(1, T, num_cond, device)
    out = V.sample(model, ids, mask, cond, clean, steps=args.steps, guidance=args.guidance,
                   method=args.method, generator=g)[0].cpu()                      # (T, 1, S, S)
    base = re.sub(r"\.(gif|png|npz)$", "", args.out)
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    save_gif(base + ".gif", out)
    strip = to_strip(out)
    strip[:, : num_cond * S][[0, -1], :] = 128                                   # grey top/bottom edge marks given frames
    strip[:, [0, num_cond * S - 1]] = 128
    if oracle is not None:                                                       # oracle on top, model below
        strip = np.concatenate([to_strip(oracle[0].cpu()), strip], axis=0)
    Image.fromarray(strip).resize((strip.shape[1] * 3, strip.shape[0] * 3), Image.NEAREST).save(base + ".png")
    np.savez_compressed(base + ".npz", video=out.numpy())
    Image.fromarray(to_strip(out[:1])).save(base + "_frame0.png")                 # native-res first frame, reusable with --first-frame
    # centroid velocity over the first generated frames, in px/frame; < 0.5 px/frame on both axes = "still"
    k = min(3, T - num_cond)
    c = V.centroid(out[None])[0]                                                  # (T, 2) = (y, x)
    dy, dx = ((c[num_cond - 1 + k] - c[num_cond - 1]) / k).tolist()
    sy, sx = (0 if abs(dy) < 0.5 else int(np.sign(dy))), (0 if abs(dx) < 0.5 else int(np.sign(dx)))
    motion = V.direction_words(sy, sx) if (sy or sx) else "still"
    print(f'text: "{args.text}"\nconditioning: {source}\ncheckpoint: {show(ckpt)} (step {ck["step"]})')
    print(f"centroid motion over the first {k} generated frames: dy {dy:+.2f} dx {dx:+.2f} px/frame -> {motion}")
    if note:
        print(note)
    if oracle is not None:
        gen_frames = torch.arange(num_cond, T)
        psnr_m = V.psnr(out[None], oracle.cpu(), gen_frames).item()
        psnr_r = V.psnr(V.repeat_last_frame_baseline(oracle.cpu(), clean.cpu()), oracle.cpu(), gen_frames).item()
        stated = V.direction_words(parsed[0][1], parsed[0][2]) if len(parsed) == 1 else "(two digits: see strip)"
        ok = "OK" if (len(parsed) == 1 and stated == motion) else ("" if len(parsed) > 1 else "MISMATCH")
        print(f"simulator check: PSNR vs exact future {psnr_m:.1f} dB (repeat-last-frame {psnr_r:.1f} dB); "
              f"stated direction {stated}, generated {motion} {ok}".rstrip())
    print(f"wrote {base}.gif  {base}.png  {base}.npz  {base}_frame0.png")


def main():
    F = argparse.ArgumentDefaultsHelpFormatter
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare", help="download the raw MNIST IDX files into data/video/", formatter_class=F)
    pr.add_argument("--mnist", default=None, help="target dir (default $NANO_DATA/video)")
    tr = sub.add_parser("train", help="train the video DiT (data is generated on the GPU)", formatter_class=F)
    tr.add_argument("--run", default="full", help="run name -> data/video/runs/<run>/ (ckpt.pt, train.log)")
    tr.add_argument("--out", default=None, help="explicit output dir (overrides --run)")
    tr.add_argument("--mnist", default=None, help="dir with the raw MNIST IDX files (default $NANO_DATA/video)")
    tr.add_argument("--steps", type=int, default=60000, help="optimizer steps")
    tr.add_argument("--batch", type=int, default=64, help="clips per step")
    tr.add_argument("--lr", type=float, default=3e-4, help="peak learning rate (cosine to 10%% after warmup)")
    tr.add_argument("--warmup", type=int, default=1000, help="linear warmup steps")
    tr.add_argument("--frame-size", type=int, default=32, help="frame height = width in pixels")
    tr.add_argument("--digit-size", type=int, default=14, help="digit size in pixels")
    tr.add_argument("--frames", type=int, default=16, help="frames per clip")
    tr.add_argument("--max-digits", type=int, default=2, help="1..max digits per clip")
    tr.add_argument("--patch", type=int, default=4, help="spatial patch size")
    tr.add_argument("--d-model", type=int, default=384, help="model width")
    tr.add_argument("--layers", type=int, default=8, help="DiT blocks")
    tr.add_argument("--heads", type=int, default=6, help="attention heads")
    tr.add_argument("--d-ff", type=int, default=1024, help="SwiGLU hidden size")
    tr.add_argument("--p-drop-text", type=float, default=0.1, help="text dropout rate for classifier-free guidance")
    tr.add_argument("--eval-every", "--eval_every", type=int, default=2000, help="evaluate + checkpoint every N steps")
    tr.add_argument("--eval-steps", type=int, default=32, help="sampler steps used by the periodic eval")
    tr.add_argument("--seed", type=int, default=0, help="data + init seed")
    tr.add_argument("--fp32", action="store_true", help="disable bf16 autocast")
    tr.add_argument("--resume", action="store_true", help="continue from <out>/ckpt.pt")
    ev = sub.add_parser("eval", help="metrics table + sample sheet (modules/05_video/results.md)", formatter_class=F)
    ev.add_argument("--ckpt", default=None, help="checkpoint file (default $NANO_DATA/video/ckpt/final.pt)")
    ev.add_argument("--run", default=None, help="evaluate data/video/runs/<run>/ckpt.pt instead of --ckpt")
    ev.add_argument("--mnist", default=None, help="dir with the raw MNIST IDX files (default $NANO_DATA/video)")
    ev.add_argument("--samples", default="modules/05_video/results", help="writes <samples>.md and <samples>/*.png|gif")
    ev.add_argument("--num-clips", type=int, default=128, help="held-out clips per metric row")
    ev.add_argument("--steps-list", type=int, nargs="+", default=[4, 16, 64], help="sampler step counts to compare")
    ev.add_argument("--guidance", type=float, default=1.0, help="classifier-free guidance scale (1 = off)")
    pl = sub.add_parser("play", help="text (+ first frame / digits / video prefix) -> GIF + strip PNG", formatter_class=F)
    pl.add_argument("--text", required=True,
                    help='caption; the training template is "a 3 moves right slowly and bounces, a 7 moves up quickly and bounces."')
    pl.add_argument("--first-frame", dest="first_frame", default=None,
                    help="PNG of the first frame (converted to grey, resized to the model's frame size)")
    pl.add_argument("--digits", default=None,
                    help='comma-separated digit classes to draw into a synthetic first frame, e.g. "3,7" '
                         "(default: the digits named in --text)")
    pl.add_argument("--continue", dest="continue_", default=None, help="GIF or .npz prefix to continue (its leading frames are kept)")
    pl.add_argument("--num-cond", "--num_cond", dest="num_cond", type=int, default=None,
                    help="how many prefix frames to keep with --continue (default: all but one)")
    pl.add_argument("--out", default=str(data_dir("video") / "play" / "sample"),
                    help="output path prefix (writes .gif, .png strip, .npz, _frame0.png)")
    pl.add_argument("--ckpt", default=None, help="checkpoint file (default $NANO_DATA/video/ckpt/final.pt)")
    pl.add_argument("--mnist", default=None, help="raw MNIST dir, needed only for text-only / --digits (default $NANO_DATA/video)")
    pl.add_argument("--steps", type=int, default=32, help="sampler steps (4 is already good on this deterministic world)")
    pl.add_argument("--guidance", type=float, default=1.0, help="classifier-free guidance on the text (1 = off, 2 = stronger)")
    pl.add_argument("--method", default="heun", choices=["euler", "heun"], help="ODE solver")
    pl.add_argument("--seed", type=int, default=0, help="seed for the digit draw, start positions and the noise")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "train":
        args.out = args.out or str(run_dir("video", args.run))
        train(args)
    elif args.cmd == "eval":
        set_threads()
        if args.run:
            args.ckpt = os.path.join(str(run_dir("video", args.run)), "ckpt.pt")
        args.ckpt = str(require_ckpt("video", "final.pt", args.ckpt))
        evaluate_and_write(args)
    else:
        set_threads()
        play(args, pl)


if __name__ == "__main__":
    main()
