"""Pick verifiable Module 4 samples and render them as labelled input | model | ground-truth GIFs.

Runs held-out COCO val images through the released imggen checkpoint on the two tasks that
have a ground truth (inpainting a hidden rectangle, colorizing a grayscale photo), scores
every sample against the true pixels and against the dumb copy baseline, keeps the ones
that pass, and writes:

  modules/04_imggen/samples/showcase_<k>.gif      one example: what the model sees | x_t | ground truth
  modules/04_imggen/samples/showcase_gallery.gif  a grid of the kept examples for the README
  modules/04_imggen/samples/showcase.md           the table of what was kept and why

    python modules/04_imggen/make_showcase.py            # GPU if available (~1 min on one H200)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.imggen import reference as R  # noqa: E402
from nano_everything.imggen.train import CocoCaptions, DATA, load_checkpoint  # noqa: E402
from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.paths import require_ckpt, require_file, set_threads  # noqa: E402

OUT = ROOT / "modules" / "04_imggen" / "samples"
N_IMAGES, SEEDS, STEPS, CFG = 64, (0, 1), 50, 2.0
HOLE_RED = (255, 60, 60)
GT_COLOR = (170, 176, 190)


# ----------------------------------------------------------------------------- sampling
def hole_psnr(a: torch.Tensor, gt: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """PSNR restricted to the hole (same formula as ``imggen_train.evaluate``)."""
    mse = ((((a + 1) / 2 - (gt + 1) / 2) ** 2) * m).flatten(1).sum(1) / (m.flatten(1).sum(1) * 3)
    return 10 * torch.log10(1 / mse.clamp_min(1e-10))


@torch.no_grad()
def sample_with_trajectory(model, ids, mask, ref, drop, seed: int, device: str):
    """``R.sample`` (Euler, cfg) written out so every x_t is kept; the end point is checked
    to be bit-identical to what ``R.sample`` returns for the same seed."""
    b = ids.shape[0]
    ac = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    with ac:
        final = R.sample(model, ids, mask, ref, steps=STEPS, scale=CFG, generator=gen, drop_ref=drop).float()
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(b, model.cfg.in_channels, model.cfg.image_size, model.cfg.image_size, generator=gen, device=device)
    ts = torch.linspace(1.0, 0.0, STEPS + 1, device=device)
    xs = [x.clamp(-1, 1).clone()]
    with ac:
        for i in range(STEPS):
            v = R.cfg_velocity(model, x, ts[i].expand(b), ids, mask, ref, CFG, drop_ref_cond=drop)
            x = x + (ts[i + 1] - ts[i]) * v
            xs.append(x.clamp(-1, 1).float().clone())
    diff = (xs[-1] - final).abs().max().item()
    assert diff == 0.0, f"trajectory end differs from sample(): {diff}"
    return final, torch.stack(xs, 1)                      # (B, 3, H, W), (B, S+1, 3, H, W)


def u8(t: torch.Tensor) -> np.ndarray:
    """(3, H, W) in [-1, 1] → (H, W, 3) uint8."""
    return R.to_uint8(t.float().clamp(-1, 1)[None])[0].numpy()


def run_task(model, val, imgs, ids, mask, caps, task: str, device: str) -> list[dict]:
    """Every (image, seed) candidate of one task with its scores and trajectory (CPU, uint8)."""
    gmask = torch.Generator(device=device).manual_seed(123)
    ref, drop = R.make_reference(imgs, task, gmask)
    base = R.copy_baseline(ref, task)
    m = ref[:, 3:4]
    hole = m[:, 0].bool().cpu()
    # what the model sees: grayscale, or the photo with the hole tinted red (the sheet convention)
    red = torch.tensor([1.0, -1.0, -1.0], device=device).view(1, 3, 1, 1)
    sees = ref[:, :3] * (1 - m) + red * m if task == "inpaint" else ref[:, :3]
    out = []
    for seed in SEEDS:
        final, xs = sample_with_trajectory(model, ids, mask, ref, drop, seed, device)
        if task == "inpaint":
            score, score_base = hole_psnr(final, imgs, m), hole_psnr(base, imgs, m)
        else:
            score, score_base = R.psnr(final, imgs), R.psnr(base, imgs)
        full, full_base = R.psnr(final, imgs), R.psnr(base, imgs)
        ssim, ssim_base = R.ssim(final, imgs), R.ssim(base, imgs)
        for i in range(len(imgs)):
            # how much is there to recover: std of the true pixels inside the hole (inpaint), or the
            # chroma of the photo (colorize; a grayscale photo makes the gray copy a perfect answer)
            content = (imgs[i][:, m[i, 0].bool()].std().item() if task == "inpaint"
                       else (imgs[i] - R.to_gray(imgs[i:i + 1])[0]).abs().mean().item())
            out.append(dict(task=task, img=i, seed=seed, caption=caps[i], score=score[i].item(), content=content,
                            score_base=score_base[i].item(), gain=(score[i] - score_base[i]).item(),
                            psnr=full[i].item(), psnr_base=full_base[i].item(),
                            ssim=ssim[i].item(), ssim_base=ssim_base[i].item(),
                            hole=hole[i] if task == "inpaint" else None,
                            sees=u8(sees[i]), gt=u8(imgs[i]), traj=np.stack([u8(x) for x in xs[i]])))
    return out


# ----------------------------------------------------------------------------- rendering
def to_pil(arr: np.ndarray, scale: int) -> Image.Image:
    return Image.fromarray(arr).resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.NEAREST)


def hole_box(hole: torch.Tensor | None, scale: int):
    if hole is None:
        return None
    ys, xs = torch.nonzero(hole, as_tuple=True)
    return (xs.min().item() * scale, ys.min().item() * scale, (xs.max().item() + 1) * scale - 1,
            (ys.max().item() + 1) * scale - 1)


def score_line(r: dict) -> str:
    if r["task"] == "inpaint":
        return f"hole PSNR {r['score']:.1f} dB  (mean fill {r['score_base']:.1f})"
    return f"PSNR {r['score']:.1f} dB  (gray copy {r['score_base']:.1f})"


def triple_frame(r: dict, step: int, scale: int, label_size: int = 14) -> Image.Image:
    """what the model sees (amber) | x_t (green) | ground truth (grey), labels above, score below."""
    gap, top, bottom = 10, label_size + 12, label_size + 12
    a, b, c = to_pil(r["sees"], scale), to_pil(r["traj"][step], scale), to_pil(r["gt"], scale)
    side = a.width
    W = 3 * side + 2 * gap
    im = Image.new("RGB", (W, top + side + bottom), BG)
    d = ImageDraw.Draw(im)
    f = font(label_size, bold=True)
    t = 1 - step / STEPS
    labels = [("model sees", INPUT_COLOR), ("model" if step == STEPS else f"model  x_t  t={t:.2f}", OUTPUT_COLOR),
              ("ground truth", GT_COLOR)]
    for k, ((lab, col), pic) in enumerate(zip(labels, (a, b, c))):
        x0 = k * (side + gap)
        d.text((x0 + side // 2, top // 2), lab, fill=col, font=f, anchor="mm")
        im.paste(pic, (x0, top))
        if k == 0:
            d.rectangle([x0, top, x0 + side - 1, top + side - 1], outline=INPUT_COLOR, width=3)
        elif k == 1:
            d.rectangle([x0, top, x0 + side - 1, top + side - 1], outline=OUTPUT_COLOR, width=3)
        box = hole_box(r["hole"], scale)
        if box is not None and k > 0:                     # where the hole was, on the output and the truth
            d.rectangle([x0 + box[0], top + box[1], x0 + box[2], top + box[3]], outline=HOLE_RED, width=1)
    d.text((W // 2, top + side + bottom // 2), score_line(r), fill=OUTPUT_COLOR, font=f, anchor="mm")
    return im


def wrap_caption(d: ImageDraw.ImageDraw, text: str, f, max_w: int, max_lines: int = 2) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        cand = (cur + " " + w).strip()
        if cur and d.textlength(cand, font=f) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        while d.textlength(lines[-1] + "…", font=f) > max_w and " " in lines[-1]:
            lines[-1] = lines[-1].rsplit(" ", 1)[0]
        lines[-1] += "…"
    return lines


FRAME_STEPS = [0, 10, 20, 26, 30, 33, 36, 38, 40, 42, 44, 46, 48, 50]


def frame_steps() -> list[int]:
    """Which x_t to show: x_t = (1-t) x0 + t eps is visually noise until t ~ 0.4, so the frames
    are sparse early and dense over the last 40% of the Euler steps, ending on the final sample."""
    return [s for s in FRAME_STEPS if s <= STEPS] + ([STEPS] if FRAME_STEPS[-1] != STEPS else [])


def save_gif(path: Path, frames: list[Image.Image], duration=110, hold_last=1500):
    durs = [duration] * len(frames)
    durs[0] = max(duration, 500)
    durs[-1] = hold_last
    q = [f.quantize(colors=128, method=Image.MEDIANCUT) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False)


def render_single(r: dict, path: Path, scale: int = 3):
    frames = [triple_frame(r, s, scale, label_size=16) for s in frame_steps()]
    task = "inpaint the red hole" if r["task"] == "inpaint" else "colorize the grayscale photo"
    verdict = (f"{task}; {score_line(r)}; {STEPS} Euler steps, cfg {CFG:.0f}, seed {r['seed']}")
    banner = io_banner(frames[0].width, r["caption"], verdict, size=17)
    save_gif(path, [with_banner(f, banner) for f in frames])


def render_gallery(rs: list[dict], path: Path, cols: int = 2, scale: int = 2):
    cap_f, step_f = font(15, bold=True), font(14, bold=True)
    cap_h, pad = 44, 12
    steps = frame_steps()
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    tiles_per_s = []
    for s in steps:
        tiles = []
        for r in rs:
            p = triple_frame(r, s, scale)
            tile = Image.new("RGB", (p.width, p.height + cap_h), BG)
            d = ImageDraw.Draw(tile)
            for i, ln in enumerate(wrap_caption(probe, r["caption"], cap_f, p.width - 8)):
                d.text((4, 4 + i * 19), ln, fill=FG, font=cap_f)
            tile.paste(p, (0, cap_h))
            tiles.append(tile)
        tiles_per_s.append(tiles)
    tw, th = tiles_per_s[0][0].size
    rows = (len(rs) + cols - 1) // cols
    foot = 26
    W, H = cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad + foot
    frames = []
    for s, tiles in zip(steps, tiles_per_s):
        sheet = Image.new("RGB", (W, H), BG)
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (pad + (i % cols) * (tw + pad), pad + (i // cols) * (th + pad)))
        d = ImageDraw.Draw(sheet)
        d.rectangle([pad, H - foot + 4, W - pad, H - foot + 10], fill=(40, 46, 56))
        d.rectangle([pad, H - foot + 4, pad + int((W - 2 * pad) * s / STEPS), H - foot + 10], fill=OUTPUT_COLOR)
        d.text((W - pad, H - foot + 12), f"Euler step {s} / {STEPS}", fill=DIM, font=step_f, anchor="ra")
        frames.append(sheet)
    banner = io_banner(W, "caption + what the model sees (amber): a grayscale photo, or a photo with a red hole",
                       "x_t from noise to the final image (green); the held-out photo on the right",
                       size=17, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


# ----------------------------------------------------------------------------- selection
INPAINT_MIN_GAIN = 3.0     # dB over the mean-fill baseline inside the hole
COLOR_MIN_GAIN = 0.0       # dB over the gray copy on the full image (the model usually loses)
MIN_HOLE_STD = 0.15        # std of the true pixels in the hole ([-1, 1] units); below this the hole is ~flat
MIN_CHROMA = 0.02          # mean |rgb - gray|; below this the photo is (nearly) grayscale already


def eligible(r: dict) -> bool:
    """A candidate whose task is non-trivial: a hole with structure, or a photo with colour."""
    return r["content"] >= (MIN_HOLE_STD if r["task"] == "inpaint" else MIN_CHROMA)


def passes(r: dict) -> bool:
    return eligible(r) and r["gain"] >= (INPAINT_MIN_GAIN if r["task"] == "inpaint" else COLOR_MIN_GAIN)


def pick(rs: list[dict], n: int) -> list[dict]:
    """Best gain per image, then the top ``n`` images (one example per image)."""
    best: dict[int, dict] = {}
    for r in rs:
        if passes(r) and (r["img"] not in best or r["gain"] > best[r["img"]]["gain"]):
            best[r["img"]] = r
    return sorted(best.values(), key=lambda r: -r["gain"])[:n]


def main():
    set_threads()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    require_file(DATA / "val_images.npy", "the prepared 64x64 COCO data", "python -m nano_everything.imggen.prepare")
    model, ck = load_checkpoint(str(require_ckpt("imggen", "final.pt")), device)
    val = CocoCaptions("val", device, model.cfg.max_text_len)
    rng = np.random.default_rng(2024)                     # a fresh draw of held-out images, not the eval batch
    idx = torch.tensor(rng.choice(len(val), N_IMAGES, replace=False))
    imgs, ids, mask = val.get_batch(idx, rng, flip=False)
    caps = [val.meta["captions"][val.img_caps[int(i)][0]] for i in idx.tolist()]
    results = run_task(model, val, imgs, ids, mask, caps, "inpaint", device)
    results += run_task(model, val, imgs, ids, mask, caps, "colorize", device)

    inp_all = [r for r in results if r["task"] == "inpaint"]
    col_all = [r for r in results if r["task"] == "colorize"]
    inp = [r for r in inp_all if eligible(r)]
    col = [r for r in col_all if eligible(r)]
    kept = pick(inp, 6) + pick(col, 2)
    OUT.mkdir(parents=True, exist_ok=True)

    lines = ["# Module 4 showcase: what was kept and why", "",
             f"{len(results)} samples generated: {N_IMAGES} held-out COCO val2017 images × {len(SEEDS)} noise seeds × "
             f"2 tasks (inpaint a random 30–60% rectangle, colorize), released checkpoint step {ck['step']}, "
             f"cfg {CFG:.0f}, {STEPS} Euler steps. Each sample is scored against the true held-out pixels.", "",
             "Selection: **inpaint** passes when the PSNR inside the hole beats the mean-fill copy baseline by "
             f"≥ {INPAINT_MIN_GAIN:.0f} dB; **colorize** passes when the full-image PSNR beats the gray copy "
             "(the model loses to it on average, see `imggen_samples.md`). Trivial cases are excluded before "
             f"scoring: holes whose true pixels have std < {MIN_HOLE_STD} (a flat wall or sky, "
             f"{len(inp_all) - len(inp)} samples) and photos that are already grayscale "
             f"(mean |rgb − gray| < {MIN_CHROMA}, {len(col_all) - len(col)} samples). One example per image, "
             "the top 6 inpaint and top 2 colorize by gain are kept.", "",
             "| file | task | caption | seed | score vs ground truth | copy baseline | gain | SSIM (model / copy) |",
             "|---|---|---|---|---|---|---|---|"]
    for k, r in enumerate(kept):
        name = f"showcase_{k}.gif"
        render_single(r, OUT / name)
        what = "hole PSNR" if r["task"] == "inpaint" else "PSNR"
        lines.append(f"| {name} | {r['task']} | {r['caption']} | {r['seed']} | {what} {r['score']:.1f} dB | "
                     f"{r['score_base']:.1f} dB | +{r['gain']:.1f} dB | {r['ssim']:.3f} / {r['ssim_base']:.3f} |")
        print(lines[-1])
    render_gallery(kept, OUT / "showcase_gallery.gif")

    def stats(rs):
        g = np.array([r["gain"] for r in rs])
        s = np.array([r["score"] for r in rs])
        return g, s, sum(passes(r) for r in rs)

    gi, si, ni = stats(inp)
    gc, sc, nc = stats(col)
    lines += ["",
              f"Across the {len(inp)} non-trivial inpaint samples: pass (gain ≥ {INPAINT_MIN_GAIN:.0f} dB) {ni}/{len(inp)}, "
              f"beat the baseline at all {int((gi > 0).sum())}/{len(inp)}, median hole PSNR {np.median(si):.1f} dB "
              f"(mean fill {np.median([r['score_base'] for r in inp]):.1f}), median gain +{np.median(gi):.1f} dB, "
              f"worst gain {gi.min():+.1f} dB.", "",
              f"Across the {len(col)} colour-photo colorize samples: beat the gray copy {nc}/{len(col)}, median PSNR "
              f"{np.median(sc):.1f} dB (gray {np.median([r['score_base'] for r in col]):.1f}), median gain "
              f"{np.median(gc):+.1f} dB.", "",
              "Worst inpaint samples (not kept):", ""]
    for r in sorted(inp, key=lambda r: r["gain"])[:5]:
        lines.append(f"- {r['caption']} (seed {r['seed']}): hole PSNR {r['score']:.1f} dB vs mean fill "
                     f"{r['score_base']:.1f} dB ({r['gain']:+.1f} dB)")
    lines += ["", "Worst colorize samples (not kept):", ""]
    for r in sorted(col, key=lambda r: r["gain"])[:3]:
        lines.append(f"- {r['caption']} (seed {r['seed']}): PSNR {r['score']:.1f} dB vs gray {r['score_base']:.1f} dB "
                     f"({r['gain']:+.1f} dB)")
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-16:]))


if __name__ == "__main__":
    main()
