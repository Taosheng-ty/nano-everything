"""Pick valid Module 5 samples and render them as labelled model-vs-simulator GIFs.

Runs many template captions through the released video checkpoint, scores every clip against
the exact Moving-MNIST simulator (PSNR, direction), keeps the ones that pass, and writes:

  modules/05_video/samples/showcase_<k>.gif      one clip: model (left) | exact simulator (right), bannered
  modules/05_video/samples/showcase_gallery.gif  a grid of the kept clips for the README
  modules/05_video/samples/showcase.md           the table of what was kept and why

    python modules/05_video/make_showcase.py            # GPU if available
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.video import reference as V  # noqa: E402
from nano_everything.core.media_labels import BG, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.video.train import load_checkpoint, oracle_video, parse_caption, synth_first_frame  # noqa: E402

OUT = ROOT / "modules" / "05_video" / "samples"
DIRS = ["up", "down", "left", "right", "up and left", "up and right", "down and left", "down and right"]
SPEEDS = ["slowly", "quickly"]


def single_captions() -> list[str]:
    caps = []
    digits = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    i = 0
    for d in DIRS:
        for s in SPEEDS:
            caps.append(f"a {digits[i % 10]} moves {d} {s} and bounces.")
            i += 1
    return caps


def double_captions() -> list[str]:
    return [
        "a 3 moves right slowly and bounces, a 7 moves up quickly and bounces.",
        "a 1 moves down quickly and bounces, a 8 moves left slowly and bounces.",
        "a 2 moves up and right slowly and bounces, a 6 moves down quickly and bounces.",
        "a 4 moves left quickly and bounces, a 9 moves down and left slowly and bounces.",
        "a 0 moves right quickly and bounces, a 5 moves up slowly and bounces.",
        "a 6 moves down and right quickly and bounces, a 1 moves up and left slowly and bounces.",
    ]


def run_one(model, codec, world, text: str, seed: int, device: str, steps: int = 32):
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    parsed = parse_caption(text)
    digits = [d for d, *_ in parsed]
    T, S = world.T, world.S
    frame, idx, starts = synth_first_frame(world, digits, g)
    oracle = oracle_video(world, idx, starts, [m[1:] for m in parsed])          # (1, T, 1, S, S)
    cond = torch.zeros(1, T, 1, S, S, device=device)
    cond[0, 0] = frame[0]
    ids, mask = codec.encode([text], device)
    clean = V.make_clean_mask(1, T, 1, device)
    out = V.sample(model, ids, mask, cond, clean, steps=steps, guidance=1.0, method="heun", generator=g)
    gen = torch.arange(1, T)
    psnr = V.psnr(out, oracle, gen).item()
    psnr_r = V.psnr(V.repeat_last_frame_baseline(oracle, clean), oracle, gen).item()
    # direction over the first 3 generated frames (centroid of the whole frame: exact for one digit)
    c = V.centroid(out)[0]
    dy, dx = ((c[3] - c[0]) / 3).tolist()
    sy, sx = (0 if abs(dy) < 0.5 else int(np.sign(dy))), (0 if abs(dx) < 0.5 else int(np.sign(dx)))
    motion = V.direction_words(sy, sx) if (sy or sx) else "still"
    stated = V.direction_words(parsed[0][1], parsed[0][2]) if len(parsed) == 1 else None
    return dict(text=text, seed=seed, video=out[0].cpu(), oracle=oracle[0].cpu(), psnr=psnr, psnr_repeat=psnr_r,
                motion=motion, stated=stated, ok=(stated is None or stated == motion))


def to_pil(frame: torch.Tensor, scale: int) -> Image.Image:
    a = (frame[0].clamp(0, 1) * 255).round().byte().numpy()
    return Image.fromarray(a).resize((a.shape[1] * scale, a.shape[0] * scale), Image.NEAREST)


def pair_frame(model_f: torch.Tensor, oracle_f: torch.Tensor, scale: int, given: bool, label_size: int = 16) -> Image.Image:
    """model | simulator side by side with small captions; a grey frame marks the given frame."""
    gap, top = 14, label_size + 12
    a, b = to_pil(model_f, scale), to_pil(oracle_f, scale)
    W = a.width * 2 + gap
    im = Image.new("RGB", (W, top + a.height), BG)
    d = ImageDraw.Draw(im)
    f = font(label_size, bold=True)
    d.text((a.width // 2, top // 2), "model", fill=OUTPUT_COLOR, font=f, anchor="mm")
    d.text((a.width + gap + b.width // 2, top // 2), "exact simulator", fill=(170, 176, 190), font=f, anchor="mm")
    im.paste(a, (0, top))
    im.paste(b, (a.width + gap, top))
    if given:
        d.rectangle([0, top, a.width - 1, top + a.height - 1], outline=INPUT_COLOR, width=3)
        d.text((6, top + 4), "given", fill=INPUT_COLOR, font=font(label_size - 2, bold=True))
    return im


def save_gif(path: Path, frames: list[Image.Image], duration=120, hold_last=600):
    durs = [duration] * len(frames)
    durs[0] = max(duration, 400)
    durs[-1] = hold_last
    q = [f.quantize(colors=128, method=Image.MEDIANCUT) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False)


def render_single(r: dict, path: Path, scale: int = 7):
    frames = []
    for t in range(len(r["video"])):
        frames.append(pair_frame(r["video"][t], r["oracle"][t], scale, given=(t == 0)))
    W = frames[0].width
    verdict = f"16 frames from the given first frame; PSNR vs the exact future {r['psnr']:.1f} dB " \
              f"(repeat-last-frame {r['psnr_repeat']:.1f} dB)"
    if r["stated"] is not None:
        verdict += f"; moves {r['motion']} as asked"
    banner = io_banner(W, r["text"], verdict, size=17)
    save_gif(path, [with_banner(f, banner) for f in frames])


def render_gallery(rs: list[dict], path: Path, cols: int = 2, scale: int = 5):
    cap_f = font(15, bold=True)
    tiles_per_t = []
    T = len(rs[0]["video"])
    cap_h = 44
    for t in range(T):
        tiles = []
        for r in rs:
            p = pair_frame(r["video"][t], r["oracle"][t], scale, given=(t == 0), label_size=13)
            tile = Image.new("RGB", (p.width, p.height + cap_h), BG)
            d = ImageDraw.Draw(tile)
            # caption, wrapped to two lines if needed
            words, lines, cur = r["text"].split(), [], ""
            for w in words:
                cand = (cur + " " + w).strip()
                if cur and d.textlength(cand, font=cap_f) > p.width - 8:
                    lines.append(cur)
                    cur = w
                else:
                    cur = cand
            lines.append(cur)
            for i, ln in enumerate(lines[:2]):
                d.text((4, 4 + i * 19), ln, fill=FG, font=cap_f)
            tile.paste(p, (0, cap_h))
            tiles.append(tile)
        tiles_per_t.append(tiles)
    tw, th = tiles_per_t[0][0].size
    rows = (len(rs) + cols - 1) // cols
    pad = 12
    W, H = cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad
    frames = []
    for tiles in tiles_per_t:
        sheet = Image.new("RGB", (W, H), BG)
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (pad + (i % cols) * (tw + pad), pad + (i // cols) * (th + pad)))
        frames.append(sheet)
    banner = io_banner(W, "caption + first frame (amber border)",
                       "model on the left of each pair, the exact simulator on the right", size=18, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck, cfg, world, codec, model = load_checkpoint(None, device)
    results = []
    for cap in single_captions():
        for seed in (0, 1, 2):
            results.append(run_one(model, codec, world, cap, seed, device))
    for cap in double_captions():
        for seed in (0, 1, 2):
            results.append(run_one(model, codec, world, cap, seed, device))
    OUT.mkdir(parents=True, exist_ok=True)
    # ---- pick: one per direction (best PSNR, direction OK) + the best two-digit clips
    singles = [r for r in results if r["stated"] is not None and r["ok"]]
    best_by_dir: dict[str, dict] = {}
    for r in singles:
        if r["stated"] not in best_by_dir or r["psnr"] > best_by_dir[r["stated"]]["psnr"]:
            best_by_dir[r["stated"]] = r
    kept_single = sorted(best_by_dir.values(), key=lambda r: -r["psnr"])[:6]
    doubles = sorted([r for r in results if r["stated"] is None], key=lambda r: -r["psnr"])
    kept_double = doubles[:2]
    kept = kept_single + kept_double
    lines = ["# Module 5 showcase: what was kept and why", "",
             f"{len(results)} clips generated ({len(single_captions())} single-digit captions × 3 seeds, "
             f"{len(double_captions())} two-digit captions × 3 seeds), checkpoint step {ck['step']}.", "",
             "| file | caption | seed | PSNR vs exact future | repeat-last | direction |", "|---|---|---|---|---|---|"]
    for k, r in enumerate(kept):
        name = f"showcase_{k}.gif"
        render_single(r, OUT / name)
        dirn = f"{r['motion']} (asked {r['stated']}) OK" if r["stated"] else f"two digits, generated {r['motion']}"
        lines.append(f"| {name} | {r['text']} | {r['seed']} | {r['psnr']:.1f} dB | {r['psnr_repeat']:.1f} dB | {dirn} |")
        print(lines[-1])
    render_gallery(kept, OUT / "showcase_gallery.gif")
    n_ok = sum(r["ok"] for r in results if r["stated"] is not None)
    n_s = sum(r["stated"] is not None for r in results)
    med = float(np.median([r["psnr"] for r in results if r["stated"] is not None]))
    med2 = float(np.median([r["psnr"] for r in results if r["stated"] is None]))
    lines += ["", f"Across all single-digit clips: direction correct {n_ok}/{n_s}, median PSNR {med:.1f} dB. "
                  f"Two-digit clips: median PSNR {med2:.1f} dB.", "",
              "Worst single-digit clips (not kept):", ""]
    for r in sorted([r for r in results if r["stated"] is not None], key=lambda r: r["psnr"])[:5]:
        lines.append(f"- {r['text']} (seed {r['seed']}): {r['psnr']:.1f} dB, generated {r['motion']}, asked {r['stated']}")
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-12:]))


if __name__ == "__main__":
    main()
