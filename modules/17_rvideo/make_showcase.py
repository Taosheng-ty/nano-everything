"""Scored showcase for Module 17: many held-out first frames + captions through the released latent DiT,
objective checks with the in-repo judge, keep the passers, report pass rates and the worst cases.

  modules/17_rvideo/samples/showcase_<k>.gif      one kept clip, bannered: given frame (amber) | generated (green) | real (grey)
  modules/17_rvideo/samples/showcase_gallery.gif  grid of the kept clips (8 I2V from 8 classes + text-only examples)
  modules/17_rvideo/samples/showcase.md           what was kept and why; pass rate per criterion; worst cases

Criteria per I2V clip (fixed seeds, guidance 2, 32 Euler steps):
  judge     the classifier's top-1 on the generated clip is the caption's class (strict), or in its top-5 (loose)
  motion    mean |frame difference| >= half the median of the real test clips
  roundtrip PSNR of the DiT's clean first latent decoded alone vs the real first frame >= 20 dB (VAE sanity)
  continuity PSNR of generated frame 1 vs the given frame 0 >= 18 dB (no scene jump after the given frame)

    python modules/17_rvideo/make_showcase.py [--num 160 --t2v 24]        # GPU if available
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.rvideo import reference as R  # noqa: E402
from nano_everything.rvideo import train as T  # noqa: E402
from nano_everything.core.media_labels import BG, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402

OUT = ROOT / "modules" / "17_rvideo" / "samples"
ROUNDTRIP_DB, CONTINUITY_DB = 20.0, 18.0


def pick_diverse(labels: torch.Tensor, n: int, seed: int = 0) -> torch.Tensor:
    """``n`` clip indices covering as many classes as possible (one per class first, then fill)."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(labels), generator=g)
    seen, first, rest = set(), [], []
    for i in perm.tolist():
        c = int(labels[i])
        (rest if c in seen else first).append(i)
        seen.add(c)
    return torch.tensor((first + rest)[:n])


@torch.no_grad()
def run_i2v(model, clf, x, y, texts, device, steps, guidance, seed, motion_floor):
    ac = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")
    outs, zs = [], []
    for i in range(0, len(x), 32):
        g = torch.Generator(device=device).manual_seed(seed + i)
        with ac:
            o, z = model.generate(texts[i:i + 32], x[i:i + 32, 0], steps=steps, guidance=guidance, generator=g, return_latent=True)
        outs.append(o.float())
        zs.append(z.float())
    out, z = torch.cat(outs), torch.cat(zs)
    with ac:
        j = R.judge(clf, out, y)
        rt = model.vae.decode(model.stats.denormalize(z[:, :1])).float().clamp(0, 1)[:, 0]     # first latent alone → frame 0
    rows = []
    for k in range(len(x)):
        motion = R.motion_magnitude(out[k:k + 1]).item()
        rows.append(dict(
            idx=k, text=texts[k], cls=R.CLASSES[int(y[k])], pred=R.CLASSES[int(j["pred"][k])], p=float(j["p_asked"][k]),
            top1=bool(j["correct"][k]), top5=bool((j["top5_pred"][k] == y[k]).any()),
            motion=motion, motion_real=R.motion_magnitude(x[k:k + 1]).item(), motion_ok=motion >= motion_floor,
            roundtrip=R.psnr(rt[k:k + 1, None], x[k:k + 1, :1]).item(),
            continuity=R.psnr(out[k:k + 1, 1:2], x[k:k + 1, :1]).item(),
            psnr4=R.continuation_scores(out[k:k + 1], x[k:k + 1]).psnr,
            psnr4_repeat=R.continuation_scores(R.repeat_first_frame(x[k:k + 1]), x[k:k + 1]).psnr,
        ))
        r = rows[-1]
        r["roundtrip_ok"], r["continuity_ok"] = r["roundtrip"] >= ROUNDTRIP_DB, r["continuity"] >= CONTINUITY_DB
        r["pass"] = r["top5"] and r["motion_ok"] and r["roundtrip_ok"] and r["continuity_ok"]
        r["pass_strict"] = r["pass"] and r["top1"]
    return out, rows


@torch.no_grad()
def run_t2v(model, clf, classes, device, steps, guidance, seed, motion_floor):
    texts = [R.caption(c) for c in classes]
    y = torch.tensor([R.CLASSES.index(c) for c in classes], device=device)
    ac = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")
    with ac:
        out = model.generate(texts, None, steps=steps, guidance=guidance, generator=torch.Generator(device=device).manual_seed(seed)).float()
        j = R.judge(clf, out, y)
    rows = []
    for k in range(len(texts)):
        motion = R.motion_magnitude(out[k:k + 1]).item()
        rows.append(dict(idx=k, text=texts[k], cls=classes[k], pred=R.CLASSES[int(j["pred"][k])], p=float(j["p_asked"][k]),
                         top1=bool(j["correct"][k]), top5=bool((j["top5_pred"][k] == y[k]).any()), motion=motion,
                         motion_ok=motion >= motion_floor))
        rows[-1]["pass"] = rows[-1]["top5"] and rows[-1]["motion_ok"]
        rows[-1]["pass_strict"] = rows[-1]["pass"] and rows[-1]["top1"]
    return out, rows


def verdict_of(r: dict, t2v: bool = False) -> str:
    tag = "OK" if r["top1"] else ("top-5" if r["top5"] else "MISS")
    s = f"judge: {r['pred']} ({tag}, p(asked) {r['p']:.2f}); motion {r['motion']:.1f}"
    if not t2v:
        s += f" (real {r['motion_real']:.1f}); PSNR-4 {r['psnr4']:.1f} dB (repeat {r['psnr4_repeat']:.1f})"
    return s


def tile_frames(r: dict, first, gen, truth, scale: int, cap_font, step: int = 1, width: int | None = None) -> list[Image.Image]:
    """Per-frame tiles: caption line, then [given | generated | real] (or [generated] for text-only), padded to ``width``."""
    tiles = []
    T_ = gen.shape[0]
    for t in range(0, T_, step):
        panels = []
        if first is not None:
            panels.append((first, "given", INPUT_COLOR))
        panels.append((gen[t], f"generated t={t:02d}", OUTPUT_COLOR))
        if truth is not None:
            panels.append((truth[t], "real", T.TRUTH_COLOR))
        row = T.panel_row(panels, scale, label_size=12)
        cap_h = 40
        W_ = max(row.width, width or 0)
        tile = Image.new("RGB", (W_, row.height + cap_h), BG)
        d = ImageDraw.Draw(tile)
        d.text((4, 2), (("text only: " if first is None else "") + r["text"])[:60], fill=INPUT_COLOR, font=cap_font)
        tag = "OK" if r["top1"] else ("top-5" if r["top5"] else "MISS")
        d.text((4, 20), f"judge {r['pred']} {tag} p={r['p']:.2f}  motion {r['motion']:.0f}", fill=FG, font=cap_font)
        tile.paste(row, ((W_ - row.width) // 2, cap_h))
        tiles.append(tile)
    return tiles


def render_gallery(items: list[tuple[dict, torch.Tensor | None, torch.Tensor, torch.Tensor | None]], path: Path,
                   cols: int = 2, scale: int = 2, step: int = 2) -> None:
    cap_font = font(13, bold=True)
    width = max(tile_frames(r, f, g, tr, scale, cap_font, step=g.shape[0])[0].width for r, f, g, tr in items)
    per_item = [tile_frames(r, f, g, tr, scale, cap_font, step, width) for r, f, g, tr in items]
    n_frames = min(len(p) for p in per_item)
    tw = max(p[0].width for p in per_item)
    th = max(p[0].height for p in per_item)
    rows = (len(items) + cols - 1) // cols
    pad = 10
    W, H = cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad
    frames = []
    for t in range(n_frames):
        sheet = Image.new("RGB", (W, H), BG)
        for i, tiles in enumerate(per_item):
            sheet.paste(tiles[t], (pad + (i % cols) * (tw + pad), pad + (i // cols) * (th + pad)))
        frames.append(sheet)
    banner = io_banner(W, "caption + first frame (amber) of held-out UCF-101 clips",
                       "generated 33 frames (green) next to the real continuation (grey); last row: text only", size=17, quote=False)
    T.save_gif(path, [with_banner(f, banner) for f in frames], duration=125 * step, hold_first=600, hold_last=800, colors=96)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=160)
    ap.add_argument("--t2v", type=int, default=24)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--keep", type=int, default=8)
    ap.add_argument("--dit", default=None, help="DiT checkpoint (default: the released data/rvideo/ckpt/dit.pt)")
    ap.add_argument("--out", default=None, help="output directory (default: modules/17_rvideo/samples)")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = Path(args.out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = T.load_model(None, args.dit, device)
    clf, _ = T.load_classifier(None, device)
    test = T.load_split("test")
    idx = pick_diverse(test.labels, args.num)
    x, y = test.batch(idx, device)
    texts = [R.caption(R.CLASSES[int(c)]) for c in y.tolist()]
    real_motion = R.motion_magnitude(x)
    motion_floor = 0.5 * real_motion.median().item()
    print(f"{len(idx)} held-out clips from {len(set(y.tolist()))} classes; motion floor {motion_floor:.2f}", flush=True)
    out, rows = run_i2v(model, clf, x, y, texts, device, args.steps, args.guidance, 1000, motion_floor)
    t2v_classes = [R.CLASSES[int(test.labels[i])] for i in pick_diverse(test.labels, args.t2v, seed=7).tolist()]
    out_t, rows_t = run_t2v(model, clf, t2v_classes, device, args.steps, args.guidance, 2000, motion_floor)
    OUT.mkdir(parents=True, exist_ok=True)
    # ---- keep: one passing clip per class, highest p(asked), up to --keep classes; then 2 passing T2V
    best: dict[str, dict] = {}
    for r in rows:
        if r["pass"] and (r["cls"] not in best or r["p"] > best[r["cls"]]["p"]):
            best[r["cls"]] = r
    kept = sorted(best.values(), key=lambda r: -r["p"])[:args.keep]
    kept_t = sorted([r for r in rows_t if r["pass"]], key=lambda r: -r["p"])[:2]
    fallback = len(kept) < 2                       # nothing (or almost nothing) passed: show the best failures, labelled
    if fallback:
        kept = sorted(rows, key=lambda r: -r["p"])[:args.keep]
        kept_t = sorted(rows_t, key=lambda r: -r["p"])[:2]
    items, lines = [], []
    lines += ["# Module 17 showcase: what was kept and why", "",
              f"{len(rows)} held-out test clips (first frame + canonical caption, {len(set(r['cls'] for r in rows))} classes) and "
              f"{len(rows_t)} text-only captions through the released checkpoints; {args.steps} Euler steps, guidance {args.guidance}, "
              f"fixed seeds. Motion floor = half the median real motion = {motion_floor:.2f} grey levels.", "",
              ("## NOTHING PASSED: the clips below are the highest judge-probability *failures*, shown for debugging" if fallback
               else "## Kept (one per class, all criteria passed, highest judge probability)"), "",
              "| file | caption | true class | judge | p(asked) | motion (real) | PSNR-4 (repeat-first) | round-trip | continuity |",
              "|---|---|---|---|---|---|---|---|---|"]
    for k, r in enumerate(kept):
        name = f"showcase_{k}.gif"
        i = r["idx"]
        T.render_clip_gif(OUT / name, x[i, 0].cpu(), out[i].cpu(), x[i].cpu(), r["text"], verdict_of(r))
        items.append((r, x[i, 0].cpu(), out[i].cpu(), x[i].cpu()))
        lines.append(f"| {name} | {r['text']} | {r['cls']} | {r['pred']} ({'top-1' if r['top1'] else 'top-5'}) | {r['p']:.2f} | "
                     f"{r['motion']:.1f} ({r['motion_real']:.1f}) | {r['psnr4']:.1f} ({r['psnr4_repeat']:.1f}) dB | {r['roundtrip']:.1f} dB | {r['continuity']:.1f} dB |")
    for k, r in enumerate(kept_t):
        name = f"showcase_t2v_{k}.gif"
        T.render_clip_gif(OUT / name, None, out_t[r["idx"]].cpu(), None, r["text"], "text only; " + verdict_of(r, t2v=True))
        items.append((r, None, out_t[r["idx"]].cpu(), None))
        lines.append(f"| {name} | {r['text']} (text only) | {r['cls']} | {r['pred']} ({'top-1' if r['top1'] else 'top-5'}) | {r['p']:.2f} | {r['motion']:.1f} | — | — | — |")
    render_gallery(items, OUT / "showcase_gallery.gif")
    # ---- pass rates

    def rate(key, rs=rows):
        return f"{sum(r[key] for r in rs)}/{len(rs)} ({100 * sum(r[key] for r in rs) / max(1, len(rs)):.0f}%)"

    lines += ["", "## Pass rate by criterion", "", "| criterion | I2V (first frame + caption) | text only |", "|---|---|---|",
              f"| judge top-1 = caption's class | {rate('top1')} | {rate('top1', rows_t)} |",
              f"| judge top-5 contains the class | {rate('top5')} | {rate('top5', rows_t)} |",
              f"| motion >= half the real median | {rate('motion_ok')} | {rate('motion_ok', rows_t)} |",
              f"| VAE round-trip of frame 0 >= {ROUNDTRIP_DB:.0f} dB | {rate('roundtrip_ok')} | — |",
              f"| continuity frame 1 vs given frame >= {CONTINUITY_DB:.0f} dB | {rate('continuity_ok')} | — |",
              f"| **all (top-5 judge)** | **{rate('pass')}** | **{rate('pass', rows_t)}** |",
              f"| all with a strict top-1 judge | {rate('pass_strict')} | {rate('pass_strict', rows_t)} |", "",
              f"Judge chance level is 1/101 ≈ 1% top-1, 5% top-5. Median generated motion {np.median([r['motion'] for r in rows]):.1f} vs real "
              f"{real_motion.median().item():.1f}; median PSNR-4 {np.median([r['psnr4'] for r in rows]):.1f} dB vs repeat-first-frame "
              f"{np.median([r['psnr4_repeat'] for r in rows]):.1f} dB.", ""]
    lines += ["## Worst cases (not kept)", "", "Most static (lowest motion):", ""]
    for r in sorted(rows, key=lambda r: r["motion"])[:4]:
        lines.append(f"- {r['text']} ({r['cls']}): motion {r['motion']:.1f} vs real {r['motion_real']:.1f}; judge {r['pred']} p(asked) {r['p']:.2f}")
    lines += ["", "Most confident class confusions (judge top-1 wrong, highest probability on the wrong class):", ""]
    wrong = [r for r in rows if not r["top1"]]
    for r in sorted(wrong, key=lambda r: r["p"])[:5]:
        lines.append(f"- asked {r['cls']} → judged {r['pred']} (p(asked) {r['p']:.2f}, motion {r['motion']:.1f}, PSNR-4 {r['psnr4']:.1f} dB)")
    lines += ["", "Continuity failures (largest jump between the given frame and generated frame 1):", ""]
    for r in sorted(rows, key=lambda r: r["continuity"])[:3]:
        lines.append(f"- {r['text']} ({r['cls']}): frame-1 PSNR vs given {r['continuity']:.1f} dB; judge {r['pred']}; motion {r['motion']:.1f}")
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    (OUT / "showcase_rows.json").write_text(json.dumps({"i2v": rows, "t2v": rows_t, "motion_floor": motion_floor}, indent=0))
    print("\n".join(lines))
    for f in sorted(OUT.glob("showcase*.gif")):
        print(f"{f.name}: {f.stat().st_size / 2**20:.2f} MB")


if __name__ == "__main__":
    main()
