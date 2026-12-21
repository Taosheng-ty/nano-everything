"""Render Module 18's showcase: DFlash drafting and verifying TinyStories prompts, block by block.

Runs 16 fixed prompts through the frozen target with the released DFlash drafter
(``data/specdec/ckpt/dflash.pt``, block 16, greedy), checks every output against the plain
greedy loop, and writes:

  modules/18_specdec/results/showcase_gallery.gif  two prompts (the median-τ one and the best-τ one), one
                                                   verification step per frame pair: the 15 drafts appear
                                                   dimmed, then accepted drafts turn green, the first rejected
                                                   draft turns red (struck through) and the target's own token
                                                   (bonus or correction) is appended in blue
  modules/18_specdec/results/showcase.md           the selection criterion, every prompt's τ and acceptance
                                                   rate, the lossless check, and the worst prompt verbatim

Selection is objective: prompts are ranked by τ (tokens committed per verification step);
the gallery shows the median and the maximum, never a hand-picked example.

    python modules/18_specdec/make_showcase.py            # GPU if available, else CPU
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.paths import ckpt_path, data_dir, set_threads  # noqa: E402
from nano_everything.specdec import reference as R  # noqa: E402
from nano_everything.specdec import train as T  # noqa: E402

OUT = ROOT / "modules" / "18_specdec" / "results"
MAX_NEW = 64
RED = (229, 72, 72)
BLUE = (96, 178, 255)
PROPOSED = (120, 128, 140)
KEPT_DRAFT = (120, 196, 132)     # history: a token that was an accepted draft
KEPT_BONUS = (128, 168, 222)     # history: a token the target supplied itself (bonus / correction)

PROMPTS = [
    "Once upon a time, a little dog named Max",
    "Lily found a shiny red ball in the garden.",
    "Tom and his mom went to the park to",
    "The little bird could not fly, so",
    "One day, a kind girl named Mia saw a cat stuck in a tree.",
    "Ben was sad because his toy car was broken.",
    "It was a sunny day and Sam wanted to go to the beach.",
    "A big bear lived in a cave near the river.",
    "Anna baked a cake for her friend's birthday.",
    "The frog jumped into the pond and",
    "Mom said, \"Do not touch the hot stove,\" but Tim",
    "Every night, the old owl sat on the tree and",
    "Sara and her brother built a tall tower with blocks.",
    "The little fish was lost in the big sea.",
    "Jack wanted to ride his new bike, but it was raining.",
    "A tiny mouse found a big piece of cheese in the kitchen.",
]


@torch.no_grad()
def run_one(target, drafter, tok, prompt: str, device: str) -> dict:
    ids = torch.tensor([tok.encode(prompt)], device=device)
    out, st = R.speculative_generate(target, drafter, ids, MAX_NEW)
    plain = R.greedy_generate(target, ids, MAX_NEW)
    return {"prompt": prompt, "ids": ids[0].tolist(), "new": out[0, ids.shape[1]:].tolist(), "steps": st.steps,
            "tau": st.tau, "acc": st.acceptance_rate, "lossless": torch.equal(out, plain), "text": tok.decode(out[0, ids.shape[1]:].tolist())}


# --------------------------------------------------------------------------- rendering
def layout(d: ImageDraw.ImageDraw, toks: list[str], f, x0: int, y0: int, max_w: int, lh: int):
    """Word-wrapped token cells at FINAL positions (tokens that start with a space begin a word)."""
    toks = [t.replace("\n", " ") for t in toks]
    groups: list[list[int]] = []
    for i, t in enumerate(toks):
        if i == 0 or t.startswith(" "):
            groups.append([i])
        else:
            groups[-1].append(i)
    cells, x, y = [None] * len(toks), x0, y0
    for g in groups:
        w = int(d.textlength("".join(toks[i] for i in g), font=f))
        if x > x0 and x + w > x0 + max_w:
            x, y = x0, y + lh
            toks[g[0]] = toks[g[0]].lstrip(" ")
        for i in g:
            cells[i] = (x, y, toks[i])
            x += int(d.textlength(toks[i], font=f))
    return cells, (x, y)


def flow(d: ImageDraw.ImageDraw, start: tuple[int, int], toks: list[str], f, x0: int, max_w: int, lh: int):
    """Continue a flow layout from ``start`` for the (temporary) draft tail."""
    x, y = start
    cells = []
    for t in toks:
        t = t.replace("\n", " ")
        w = int(d.textlength(t, font=f))
        if x > x0 and x + w > x0 + max_w:
            x, y = x0, y + lh
            t = t.lstrip(" ")
            w = int(d.textlength(t, font=f))
        cells.append((x, y, t))
        x += w
    return cells


def panel(r: dict, tok, step_idx: int, phase: int, W: int, H: int, title: str, text_size: int = 17) -> Image.Image:
    """The state after ``step_idx`` steps; ``phase`` 0 = drafts proposed (dim), 1 = verdict."""
    f, f_head, f_small = font(text_size, bold=True), font(15, bold=True), font(13, bold=True)
    lh, pad = text_size + 7, 12
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W - 1, 3], fill=OUTPUT_COLOR)
    d.text((pad, 9), title, fill=FG, font=f_head)
    steps = r["steps"]
    done = sum(len(s["committed"]) for s in steps[:step_idx])      # committed before this step
    cur = steps[step_idx] if step_idx < len(steps) else None
    all_toks = [tok.decode([i]) for i in r["ids"] + r["new"]]
    n_p = len(r["ids"])
    cells, _ = layout(d, all_toks, f, pad, 52, W - 2 * pad, lh)
    # committed text so far: prompt amber; earlier output keeps a muted trace of how it was produced
    kind = []
    for s_ in steps[:step_idx]:
        kind += [KEPT_DRAFT] * s_["accepted"] + [KEPT_BONUS] * (len(s_["committed"]) - s_["accepted"])
    shown = n_p + done
    for i in range(shown):
        x, y, s = cells[i]
        d.text((x, y), s, fill=INPUT_COLOR if i < n_p else kind[i - n_p], font=f)
    status = ""
    if cur is not None:
        n_acc = cur["accepted"]
        drafts = [tok.decode([t]) for t in cur["draft"]]
        start = (cells[shown - 1][0] + int(d.textlength(cells[shown - 1][2], font=f)), cells[shown - 1][1]) if shown else (pad, 52)
        if phase == 0:
            for x, y, s in flow(d, start, drafts, f, pad, W - 2 * pad, lh):
                d.text((x, y), s, fill=PROPOSED, font=f)
                d.line([x, y + lh - 5, x + int(d.textlength(s, font=f)), y + lh - 5], fill=PROPOSED, width=1)
            status = f"step {step_idx + 1}: drafter proposes {len(drafts)} tokens in one block forward"
        else:
            bonus = [tok.decode([t]) for t in cur["committed"][n_acc:]]
            tail = drafts[:n_acc] + ([drafts[n_acc]] if n_acc < len(drafts) else []) + bonus
            colors = [OUTPUT_COLOR] * n_acc + ([RED] if n_acc < len(drafts) else []) + [BLUE] * len(bonus)
            for (x, y, s), c in zip(flow(d, start, tail, f, pad, W - 2 * pad, lh), colors):
                w = int(d.textlength(s, font=f))
                if c == RED:
                    d.text((x, y), s, fill=RED, font=f)
                    d.line([x, y + lh // 2 - 2, x + w, y + lh // 2 - 2], fill=RED, width=2)
                elif c == BLUE:
                    d.rounded_rectangle([x - 1, y - 1, x + w + 1, y + lh - 4], radius=3, outline=BLUE, width=1)
                    d.text((x, y), s, fill=BLUE, font=f)
                else:
                    d.text((x, y), s, fill=c, font=f)
            kind = "bonus" if n_acc == len(drafts) else "correction"
            status = f"step {step_idx + 1}: target verifies all {len(drafts)} at once → {n_acc} accepted, " \
                     f"{'none rejected' if n_acc == len(drafts) else '1 rejected'}, + 1 {kind} token = {n_acc + 1} committed"
    else:
        status = f"done: {len(r['new'])} tokens in {len(steps)} verification steps, τ = {r['tau']:.2f} tokens/step"
    d.text((pad, H - 22), status, fill=DIM, font=f_small)
    return im


def save_gif(path: Path, frames: list[Image.Image], duration=900, hold_last=4000):
    durs = [duration] * len(frames)
    durs[0] = 1500
    durs[-1] = hold_last
    pal = frames[-1].quantize(colors=128, method=Image.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False)


def render(rs: list[dict], titles: list[str], tok, path: Path, W: int = 980, H: int = 205) -> None:
    n_steps = max(len(r["steps"]) for r in rs)
    frames = []
    pad = 10
    for s in range(n_steps + 1):
        for phase in (0, 1):
            if s == n_steps and phase == 1:
                continue
            sheet = Image.new("RGB", (W, len(rs) * H + (len(rs) + 1) * pad), BG)
            for i, (r, title) in enumerate(zip(rs, titles)):
                si = min(s, len(r["steps"]))
                ph = phase if si < len(r["steps"]) else 1
                sheet.paste(panel(r, tok, si, ph, W - 2 * pad, H, title), (pad, pad + i * (H + pad)))
            frames.append(sheet)
    banner = io_banner(W, "a TinyStories opening (amber); the frozen 4-layer target decodes it greedily",
                       "DFlash drafts 15 tokens per block (dimmed), the target verifies them in one forward: "
                       "green = accepted draft, red = rejected draft, blue = the target's own bonus / correction "
                       "(earlier steps stay tinted)", size=15, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


# --------------------------------------------------------------------------- main
def main() -> None:
    set_threads()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = T.tokenizer()
    target = T.load_target(None, device)
    p = ckpt_path("specdec", "dflash.pt")
    if not p.exists():
        raise SystemExit(f"missing {p}: bash scripts/download_checkpoints.sh specdec, or bash modules/18_specdec/experiments.sh")
    drafter = T.load_drafter("dflash", target, device)
    OUT.mkdir(parents=True, exist_ok=True)
    rs = [run_one(target, drafter, tok, pr, device) for pr in PROMPTS]
    for r in rs:
        print(f"τ {r['tau']:.2f}  acc {r['acc']:.2f}  lossless {r['lossless']}  | {r['prompt']!r}: {r['text'][:70]!r}…")
    order = sorted(range(len(rs)), key=lambda i: rs[i]["tau"])
    median_i, best_i = order[len(order) // 2], order[-1]
    taus = [r["tau"] for r in rs]
    render([rs[median_i], rs[best_i]],
           [f"median prompt: τ = {rs[median_i]['tau']:.2f} tokens per verification step ({len(rs[median_i]['steps'])} steps for {MAX_NEW} tokens)",
            f"best prompt: τ = {rs[best_i]['tau']:.2f} tokens per verification step ({len(rs[best_i]['steps'])} steps for {MAX_NEW} tokens)"],
           tok, OUT / "showcase_gallery.gif")
    json.dump([{k: r[k] for k in ("prompt", "tau", "acc", "lossless", "text")} for r in rs],
              open(data_dir("specdec") / "showcase_candidates.json", "w"), indent=1)
    m = getattr(drafter, "metrics", {})
    lines = ["# Module 18 showcase: what was kept and why", "",
             f"{len(PROMPTS)} fixed TinyStories-style prompts, each continued for {MAX_NEW} tokens by the frozen target with the "
             f"released DFlash drafter (`data/specdec/ckpt/dflash.pt`, block 16, 2 draft layers, greedy verification). "
             f"Every output was compared token for token with the plain greedy loop: **{sum(r['lossless'] for r in rs)}/{len(rs)} identical** "
             "(speculative decoding is lossless by construction; this is the check that the implementation is).", "",
             "**Selection criterion.** Prompts are ranked by τ, the number of tokens committed per verification step "
             "(accepted drafts + the target's own bonus or correction token). The gallery shows the **median-τ prompt** and the "
             "**best-τ prompt**; nothing is hand-picked. Each verification step is two frames: the 15 drafts appear dimmed, then "
             "accepted drafts turn green, the first rejected draft turns red (struck through) and the target's token is appended in blue.", "",
             f"Mean τ over the {len(rs)} prompts: **{np.mean(taus):.2f}** (median {np.median(taus):.2f}, min {min(taus):.2f}, max {max(taus):.2f}); "
             f"mean acceptance rate {np.mean([r['acc'] for r in rs]):.0%} of 15 drafts per step"
             + (f"; the training script measured τ {m['tau']:.2f} on 16 held-out validation openings of 128 tokens." if "tau" in m else "."), "",
             "| # | prompt | τ | acceptance | steps | lossless | shown |", "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rs):
        shown = "median" if i == median_i else ("best" if i == best_i else "")
        lines.append(f"| {i + 1} | {r['prompt']} | {r['tau']:.2f} | {r['acc']:.0%} | {len(r['steps'])} | {'yes' if r['lossless'] else 'NO'} | {shown} |")
    worst = rs[order[0]]
    lines += ["", f"**Worst prompt** (τ {worst['tau']:.2f}): “{worst['prompt']}” → “{worst['text'].strip()}”", "",
              "The low-τ prompts are the ones where the target's greedy continuation changes direction mid-sentence "
              "(a new character, a quotation), which no drafter can see coming from the anchor alone; the high-τ prompts "
              "are formulaic openings where whole clauses are accepted at once.", "",
              "Regenerate with `python modules/18_specdec/make_showcase.py`."]
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    print(f"\nmedian τ {rs[median_i]['tau']:.2f} ({rs[median_i]['prompt']!r}), best τ {rs[best_i]['tau']:.2f} ({rs[best_i]['prompt']!r})")
    print("wrote", OUT / "showcase_gallery.gif", OUT / "showcase.md")


if __name__ == "__main__":
    main()
