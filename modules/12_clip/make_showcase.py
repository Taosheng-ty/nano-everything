"""Pick valid Module 12 text→image retrievals and render them as labelled panels.

Runs hundreds of held-out COCO captions as queries against ALL 5,000 held-out val images,
scores every query objectively (the rank of the caption's own image), keeps 8 diverse
queries whose own image ranked first, and writes:

  modules/12_clip/samples/showcase_<k>.png        one query: amber INPUT caption, green OUTPUT top-3 images,
                                            the caption's own image outlined
  modules/12_clip/samples/showcase_gallery.gif    the 8 panels as a slideshow for the README
  modules/12_clip/samples/showcase.md             R@1 / R@5 over every query, what was kept, the worst misses

    python modules/12_clip/make_showcase.py                  # GPU if available; --ckpt to override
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

from nano_everything.clip import reference as C  # noqa: E402
from nano_everything.clip.train import DEFAULT_CKPT, DEFAULT_DATA, PairData, load_trained, retrieval_eval  # noqa: E402
from nano_everything.core.media_labels import BG, DIM, FG, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.paths import set_threads  # noqa: E402

OUT = ROOT / "modules" / "12_clip" / "samples"
THUMB, GAP, TOPK = 208, 14, 3


def farthest_point(emb: torch.Tensor, k: int, start: int) -> list[int]:
    """Greedy farthest-point sampling on cosine distance: k mutually dissimilar rows."""
    chosen = [start]
    dist = 1 - emb @ emb[start]
    while len(chosen) < k:
        nxt = int(dist.argmax())
        chosen.append(nxt)
        dist = torch.minimum(dist, 1 - emb @ emb[nxt])
    return chosen


def panel(query: str, thumbs: list[Image.Image], sims: list[float], true_pos: int, n_gallery: int, width: int) -> Image.Image:
    row = Image.new("RGB", (width, THUMB + 2 * GAP + 46), BG)
    d = ImageDraw.Draw(row)
    f, fs = font(17, bold=True), font(14)
    x0 = (width - (TOPK * THUMB + (TOPK - 1) * GAP)) // 2
    for i, (t, s) in enumerate(zip(thumbs, sims)):
        x = x0 + i * (THUMB + GAP)
        row.paste(t.resize((THUMB, THUMB), Image.LANCZOS), (x, GAP))
        if i == true_pos:
            d.rectangle([x - 4, GAP - 4, x + THUMB + 3, GAP + THUMB + 3], outline=OUTPUT_COLOR, width=5)
            d.text((x, GAP + THUMB + 26), "the caption's own image", fill=OUTPUT_COLOR, font=fs)
        d.text((x, GAP + THUMB + 6), f"#{i + 1}   cosine {s:.3f}", fill=FG, font=f)
    if true_pos < 0:
        d.text((x0, GAP + THUMB + 26), "own image not in the top 3", fill=DIM, font=fs)
    banner = io_banner(width, query, output=f"top-{TOPK} of {n_gallery} held-out COCO images, by cosine similarity")
    return with_banner(row, banner)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--n", type=int, default=400, help="number of query captions (one per random held-out image)")
    ap.add_argument("--keep", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    set_threads()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, ck, ck_path = load_trained(C, args.ckpt, device)
    val = PairData(Path(args.data), "val")
    metrics, (img, txt, t2i_map, cap_idx) = retrieval_eval(model, val, C, device, 112, cfg.max_text_len)
    n_gallery = img.shape[0]
    print(f"gallery: {n_gallery} images / {len(cap_idx)} captions;  full-set t2i R@1 {metrics['t2i_R@1']:.3f}  "
          f"i2t R@1 {metrics['i2t_R@1']:.3f}")

    rng = np.random.default_rng(args.seed)
    q_images = rng.choice(n_gallery, size=args.n, replace=False)
    q_caps = [val.captions_of(int(i))[0] for i in q_images]                 # the first caption of each image
    pos = {j: k for k, j in enumerate(cap_idx)}
    q_rows = torch.tensor([pos[j] for j in q_caps], device=device)
    q_emb = txt[q_rows]
    sims = q_emb @ img.t()                                                    # (n, N)
    own = torch.tensor(q_images, device=device)
    own_score = sims.gather(1, own[:, None])
    rank = (sims > own_score).sum(-1)                                         # 0-based rank of the own image
    top = sims.topk(TOPK, dim=-1)
    r1, r5 = (rank < 1).float().mean().item(), (rank < 5).float().mean().item()
    print(f"{args.n} queries: R@1 {r1:.3f}  R@5 {r5:.3f}  median rank {rank.float().median().item() + 1:.0f}")

    passers = (rank == 0).nonzero(as_tuple=True)[0]
    margin = (top.values[:, 0] - top.values[:, 1])
    start = int(passers[margin[passers].argmax()])
    keep_local = farthest_point(q_emb[passers], min(args.keep, len(passers)), int((passers == start).nonzero()[0]))
    keep = [int(passers[i]) for i in keep_local]

    width = TOPK * THUMB + (TOPK + 1) * GAP + 2 * 40
    frames, rows = [], []
    for k, qi in enumerate(keep):
        text = val.meta["texts"][q_caps[qi]]
        idxs = top.indices[qi].tolist()
        thumbs = [Image.fromarray(np.ascontiguousarray(val.images[i])) for i in idxs]
        true_pos = idxs.index(int(q_images[qi])) if int(q_images[qi]) in idxs else -1
        im = panel(text, thumbs, top.values[qi].tolist(), true_pos, n_gallery, width)
        im.save(out / f"showcase_{k}.png")
        frames.append(im)
        rows.append((k, text, val.meta["files"][int(q_images[qi])], top.values[qi, 0].item(), margin[qi].item()))
    h = max(f.height for f in frames)
    frames = [f if f.height == h else _pad(f, width, h) for f in frames]
    frames[0].save(out / "showcase_gallery.gif", save_all=True, append_images=frames[1:], duration=2200, loop=0, optimize=True)

    worst = [(int(i), int(rank[i])) for i in (rank > 50).nonzero(as_tuple=True)[0].tolist()]
    worst.sort(key=lambda t: -t[1])
    lines = ["# Module 12 showcase: what was kept and why", "",
             f"{args.n} held-out captions (the first caption of {args.n} random COCO val2017 images, seed {args.seed}) were used as "
             f"text queries against all {n_gallery} held-out val images, checkpoint `{ck_path.name}` (step {ck.get('step', '?')}, "
             f"{cfg.loss} loss). Objective check: the rank of the caption's own image among the {n_gallery}.", "",
             f"| metric over the {args.n} queries | value |", "|---|---|",
             f"| own image ranked first (R@1) | {r1:.3f} |", f"| own image in the top 5 (R@5) | {r5:.3f} |",
             f"| own image in the top 10 | {(rank < 10).float().mean().item():.3f} |",
             f"| median rank of the own image | {rank.float().median().item() + 1:.0f} |",
             f"| queries whose own image ranked worse than 50 | {len(worst)} |",
             f"| chance R@1 | {1 / n_gallery:.4f} |", "",
             f"Kept: {len(keep)} queries whose own image ranked first, chosen by farthest-point sampling on the text "
             f"embeddings among the {len(passers)} R@1 passers (the first is the passer with the largest margin between "
             f"its top-1 and top-2 image), so the panels cover different subjects rather than the eight easiest. "
             f"Nothing was hand-picked.", "",
             "| file | query caption | own image (COCO val2017) | top-1 cosine | margin to #2 |", "|---|---|---|---|---|"]
    for k, text, fname, s, m in rows:
        lines.append(f"| showcase_{k}.png | {text} | {fname} | {s:.3f} | {m:.3f} |")
    lines += ["", f"Worst queries (own image ranked worse than 50; {len(worst)} of {args.n}), with what the model put first instead:", ""]
    for qi, r in worst[:12]:
        text = val.meta["texts"][q_caps[qi]]
        top1 = int(top.indices[qi, 0])
        lines.append(f"- rank {r + 1}: \"{text}\" → top-1 was {val.meta['files'][top1]}, whose captions include "
                     f"\"{val.meta['captions'][top1][0]}\"")
    if not worst:
        lines.append("- none")
    (out / "showcase.md").write_text("\n".join(lines) + "\n")
    json.dump({"n": args.n, "R@1": r1, "R@5": r5, "kept": [r[0] for r in rows], "worst": len(worst)},
              open(out / "showcase_stats.json", "w"))
    print(f"kept {len(keep)} of {len(passers)} R@1 passers; {len(worst)} queries ranked > 50; wrote {out / 'showcase.md'}")


def _pad(im: Image.Image, w: int, h: int) -> Image.Image:
    bg = Image.new("RGB", (w, h), BG)
    bg.paste(im, (0, 0))
    return bg


if __name__ == "__main__":
    main()
