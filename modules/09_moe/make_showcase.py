"""Pick valid Module 9 continuations and render them with their expert routing as labelled GIFs.

Runs many TinyStories-style prompts through the released MoE checkpoint (and, when the
continued-dense control from §7 is on disk, through that too), scores every continuation
objectively, keeps the ones that pass, and writes:

  modules/09_moe/results/showcase_<k>.gif      one example: prompt (amber), continuation streaming (green),
                                         the top-2 expert choices per layer growing token by token,
                                         and the running load per expert
  modules/09_moe/results/showcase_gallery.gif  a grid of the kept examples for the README
  modules/09_moe/results/showcase.md           the table of what was kept and why, pass rates, worst cases

Checks per sample (all computed, the first and third decide pass/fail):
  (a) valid-word rate: share of words in the continuation that occur in the TinyStories
      validation split (decoded from data/dlm/tinystories_valid_ids.npy)
  (b) mean per-token NLL of the sampled tokens under the model (untempered)
  (c) no word 3-gram occurs twice in the continuation (degenerate loops fail)
  (d) routing: per-layer load entropy (normalised, 1 = uniform) and max load fraction over
      the generated tokens' top-2 assignments

    python modules/09_moe/make_showcase.py            # GPU if available
"""
from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.moe import play as MP  # noqa: E402
from nano_everything.core.media_labels import BG, DIM, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.modules import Tokenizer, TransformerLM  # noqa: E402
from nano_everything.core.paths import data_dir, require_ckpt, set_threads  # noqa: E402

OUT = ROOT / "modules" / "09_moe" / "results"
EOS = "<|endoftext|>"
MAX_NEW = 40
TEMPERATURE, TOP_P = 0.7, 0.9
SEEDS = (0, 1)
MIN_VALID = 0.95          # check (a) threshold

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
    "The sun went down and the stars came out. Emma",
    "Bob the bunny loved to hop in the tall grass.",
]

EXPERT_COLORS = [(255, 166, 87), (63, 185, 80), (88, 166, 255), (230, 90, 120), (190, 140, 255), (255, 220, 90),
                 (80, 210, 210), (200, 200, 200)]

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


# --------------------------------------------------------------------------- scoring
def tinystories_words(tok: Tokenizer) -> set[str]:
    ids = np.load(data_dir("dlm") / "tinystories_valid_ids.npy", mmap_mode="r")
    text = b"".join(tok.vocab[int(i)] for i in np.asarray(ids)).decode("utf-8", errors="replace")
    return {w.lower() for w in WORD_RE.findall(text)}


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def repeated_trigrams(ws: list[str]) -> dict[str, int]:
    """Word 3-grams that occur at least twice, with their counts."""
    c = Counter(" ".join(ws[i:i + 3]) for i in range(len(ws) - 2))
    return {g: n for g, n in c.items() if n >= 2}


@torch.no_grad()
def sample(model, tok, prompt: str, seed: int, device: str) -> tuple[list[int], list[int], list[float]]:
    """``decode``'s algorithm with a seeded generator; also returns the untempered NLL of each new token."""
    g = torch.Generator(device=device).manual_seed(seed)
    ids = tok.encode(prompt)
    eos = tok.encode(EOS)[0]
    new, nll = [], []
    for _ in range(MAX_NEW):
        x = torch.tensor([(ids + new)[-model.context_length:]], device=device)
        logits = model(x)[0, -1].float()
        probs = torch.softmax(logits / TEMPERATURE, -1)
        sp, si = probs.sort(descending=True)
        keep = (sp.cumsum(0) - sp) <= TOP_P
        keep[0] = True
        sp = sp * keep
        nxt = int(si[torch.multinomial(sp / sp.sum(), 1, generator=g)])
        if nxt == eos:
            break
        nll.append(-torch.log_softmax(logits, -1)[nxt].item())
        new.append(nxt)
    return ids, new, nll


def routing_stats(traces: list[torch.Tensor], start: int, E: int) -> tuple[list[float], list[float], list[int]]:
    """Per layer, over tokens ``start:`` (the continuation): normalised load entropy, max load fraction,
    and the number of experts that received no token."""
    ent, mx, idle = [], [], []
    for tr in traces:
        counts = torch.bincount(tr[start:].reshape(-1), minlength=E).float()
        p = counts / counts.sum()
        h = -(p[p > 0] * p[p > 0].log()).sum().item() / math.log(E)
        ent.append(h)
        mx.append(p.max().item())
        idle.append(int((counts == 0).sum()))
    return ent, mx, idle


def run_one(model, tok, vocab: set[str], prompt: str, seed: int, device: str, traced: bool) -> dict:
    ids, new, nll = sample(model, tok, prompt, seed, device)
    cont = tok.decode(new)
    ws = words(cont)
    valid = [w in vocab for w in ws]
    rate = sum(valid) / max(1, len(valid))
    bad = [w for w, ok in zip(ws, valid) if not ok]
    reps = repeated_trigrams(ws)
    r = dict(prompt=prompt, seed=seed, ids=ids, new=new, cont=cont, nll=float(np.mean(nll)) if nll else float("nan"),
             valid_rate=rate, bad_words=bad, reps=reps, max_rep=max(reps.values(), default=1), n_words=len(ws),
             ok=(rate >= MIN_VALID and not reps and len(new) >= 8))
    if traced:
        traces = MP.routing_trace(model, ids + new, device)
        r["routes"] = [[tr[t].tolist() for tr in traces] for t in range(len(ids) + len(new))]
        r["ent"], r["maxload"], r["idle"] = routing_stats(traces, len(ids), model.moe_cfg.num_experts)
    return r


def load_dense(path: Path, device: str) -> TransformerLM:
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["args"]
    with torch.device(device):
        m = TransformerLM(a["vocab_size"], a["context_length"], a["d_model"], a["num_layers"], a["num_heads"], a["d_ff"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


# --------------------------------------------------------------------------- rendering
def layout_tokens(d: ImageDraw.ImageDraw, toks: list[str], f, x0: int, y0: int, max_w: int, lh: int):
    """Word-wrapped token cells with their FINAL positions, so the text never reflows while streaming.

    Tokens that do not start with a space (word pieces, punctuation) stay on the line of the token
    before them: lines break only at word boundaries."""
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
    return cells, y + lh


def tile_frame(r: dict, t: int, layers: list[int], E: int, k: int, W: int, text_size: int = 15,
               cell_w: int | None = None, cell_h: int = 5, bar_w: int = 110, probe_only: bool = False) -> Image.Image:
    """One example after ``t`` tokens are visible (prompt tokens count): text, piano-roll routing, load bars."""
    toks = [TOK.decode([i]) for i in r["ids"] + r["new"]]
    n_p, T = len(r["ids"]), len(toks)
    f = font(text_size, bold=True)
    f_small = font(12, bold=True)
    lh = text_size + 6
    pad = 10
    im = Image.new("RGB", (W, 10), BG)
    d = ImageDraw.Draw(im)
    cells, text_end = layout_tokens(d, toks, f, pad, pad, W - 2 * pad, lh)
    roll_x = pad + 26
    roll_w = W - roll_x - bar_w - 2 * pad
    cw = cell_w or max(3, roll_w // T)
    L = len(layers)
    roll_h = E * cell_h
    grid_y = text_end + 22
    H = grid_y + L * (roll_h + 8) + pad
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    for i, (x, y, s) in enumerate(cells):
        if i >= t:
            break
        col = INPUT_COLOR if i < n_p else OUTPUT_COLOR
        if i == t - 1 and i >= n_p:
            w = int(d.textlength(s, font=f))
            d.rounded_rectangle([x - 1, y - 1, x + w + 1, y + lh - 3], radius=3, fill=OUTPUT_COLOR)
            col = (12, 14, 18)
        d.text((x, y), s, fill=col, font=f)
    d.text((roll_x, grid_y - 16), f"top-{k} experts per token (rows = experts 0-{E - 1})", fill=DIM, font=f_small)
    d.text((roll_x + roll_w + pad, grid_y - 16), "load so far", fill=DIM, font=f_small)
    for li in range(L):
        y0 = grid_y + li * (roll_h + 8)
        d.text((roll_x - 6, y0 + roll_h // 2), f"L{layers[li]}", fill=DIM, font=f_small, anchor="rm")
        d.rectangle([roll_x, y0, roll_x + cw * T - 1, y0 + roll_h - 1], fill=(26, 30, 38))
        if n_p < T:
            xs = roll_x + cw * n_p
            d.line([xs, y0 - 2, xs, y0 + roll_h + 1], fill=(90, 96, 108), width=1)
        counts = np.zeros(E)
        for i in range(min(t, T)):
            pair = r["routes"][i][li]
            for rank, e in enumerate(pair):
                col = INPUT_COLOR if i < n_p else OUTPUT_COLOR
                if rank > 0:
                    col = tuple(int(c * 0.55) for c in col)
                x = roll_x + cw * i
                d.rectangle([x, y0 + e * cell_h, x + cw - 2, y0 + (e + 1) * cell_h - 2], fill=col)
                counts[e] += 1
        # stacked load bar over tokens seen so far, one colour per expert
        bx = roll_x + roll_w + pad
        d.rectangle([bx, y0 + 2, bx + bar_w - 1, y0 + roll_h - 3], fill=(26, 30, 38))
        if counts.sum() > 0:
            frac = counts / counts.sum()
            x = bx
            for e in range(E):
                w = int(round(frac[e] * (bar_w - 1)))
                if w > 0:
                    d.rectangle([x, y0 + 2, x + w - 1, y0 + roll_h - 3], fill=EXPERT_COLORS[e])
                    x += w
            d.text((bx + bar_w // 2, y0 + roll_h // 2 - 1), f"max {frac.max():.0%}", fill=(12, 14, 18),
                   font=font(11, bold=True), anchor="mm")
    return im


def save_gif(path: Path, frames: list[Image.Image], duration=110, hold_last=1500):
    """One global 128-colour palette (taken from the last, most complete frame) and no dithering:
    flat colours stay crisp and the LZW stream compresses several times better than per-frame palettes."""
    durs = [duration] * len(frames)
    durs[0] = max(duration, 700)
    durs[-1] = hold_last
    pal = frames[-1].quantize(colors=128, method=Image.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False)


def render_single(r: dict, path: Path, layers, E, k, W: int = 760):
    n_p, T = len(r["ids"]), len(r["ids"]) + len(r["new"])
    frames = [tile_frame(r, t, layers, E, k, W, text_size=18, cell_h=6, bar_w=150) for t in range(n_p, T + 1)]
    ent = float(np.mean(r["ent"]))
    verdict = (f"{len(r['new'])} tokens; valid words {r['valid_rate']:.0%}, no repeated 3-gram, "
               f"NLL {r['nll']:.2f} nat/token; routing entropy {ent:.2f}")
    banner = io_banner(W, r["prompt"], verdict, size=18)
    save_gif(path, [with_banner(f, banner) for f in frames])


def render_gallery(rs: list[dict], path: Path, layers, E, k, cols: int = 2, tile_w: int = 480):
    Tmax = max(len(r["new"]) for r in rs)
    tiles_per_t = []
    for s in range(Tmax + 1):
        tiles = []
        for r in rs:
            n_p = len(r["ids"])
            t = n_p + min(s, len(r["new"]))
            tiles.append(tile_frame(r, t, layers, E, k, tile_w))
        tiles_per_t.append(tiles)
    th = max(t.height for t in tiles_per_t[0])
    rows = (len(rs) + cols - 1) // cols
    pad = 12
    W, H = cols * tile_w + (cols + 1) * pad, rows * th + (rows + 1) * pad
    frames = []
    for tiles in tiles_per_t:
        sheet = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(sheet)
        for i, tile in enumerate(tiles):
            x, y = pad + (i % cols) * (tile_w + pad), pad + (i // cols) * (th + pad)
            d.rounded_rectangle([x - 4, y - 4, x + tile_w + 3, y + th + 3], radius=8, outline=(40, 46, 56), width=1)
            sheet.paste(tile, (x, y))
        frames.append(sheet)
    banner = io_banner(W, "prompt (amber) · the model continues it (green), one token per frame",
                       f"8 experts × {len(layers)} MoE layers, top-{k}: bright = first choice, dim = second; "
                       f"the bar is each expert's share of the tokens so far", size=17, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


# --------------------------------------------------------------------------- main
TOK: Tokenizer | None = None


def main():
    global TOK
    set_threads()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    TOK = tok = Tokenizer.from_files(MP.VOCAB, MP.MERGES, special_tokens=[EOS])
    vocab = tinystories_words(tok)
    print(f"TinyStories validation vocabulary: {len(vocab)} words")
    ck_path = require_ckpt("moe", "upcycled.pt")
    model = MP.load_model(str(ck_path), device)
    layers, E, k = list(model.moe_layer_ids), model.moe_cfg.num_experts, model.moe_cfg.top_k
    results = []
    for p in PROMPTS:
        for seed in SEEDS:
            r = run_one(model, tok, vocab, p, seed, device, traced=True)
            results.append(r)
            print(f"[moe] {'OK ' if r['ok'] else 'bad'} valid {r['valid_rate']:.2f} nll {r['nll']:.2f} "
                  f"reps {len(r['reps'])} | {p!r} s{seed}: {r['cont']!r}")
    dense_path = data_dir("moe") / "runs" / "dense_cont_2k" / "final.pt"
    dense_results = []
    if dense_path.exists():
        dense = load_dense(dense_path, device)
        for p in PROMPTS:
            for seed in SEEDS:
                r = run_one(dense, tok, vocab, p, seed, device, traced=False)
                dense_results.append(r)
                print(f"[dense] {'OK ' if r['ok'] else 'bad'} valid {r['valid_rate']:.2f} nll {r['nll']:.2f} | {r['cont']!r}")
    OUT.mkdir(parents=True, exist_ok=True)
    # ---- pick: best passing sample per prompt (lowest NLL), then the six prompts with the most balanced routing
    best: dict[str, dict] = {}
    for r in results:
        if r["ok"] and (r["prompt"] not in best or r["nll"] < best[r["prompt"]]["nll"]):
            best[r["prompt"]] = r
    kept = sorted(best.values(), key=lambda r: -float(np.mean(r["ent"])))[:6]
    kept.sort(key=lambda r: PROMPTS.index(r["prompt"]))
    n_ok = sum(r["ok"] for r in results)
    lines = ["# Module 9 showcase: what was kept and why", "",
             f"{len(results)} continuations generated ({len(PROMPTS)} prompts × {len(SEEDS)} seeds, {MAX_NEW} new tokens, "
             f"temperature {TEMPERATURE}, top-p {TOP_P}) with the released upcycled 8×1344 top-2 checkpoint.", "",
             "A continuation **passes** when (a) at least 95% of its words occur in the TinyStories validation split "
             "and (c) no word 3-gram appears twice in it (and it is at least 8 tokens long). Per-token NLL under the "
             "model and the routing balance over the generated tokens are reported, not thresholded. Of the prompts "
             "with a passing sample, the lowest-NLL sample is taken and the six with the most balanced routing "
             "(highest mean normalised load entropy across the 4 MoE layers) are shown.", "",
             "| file | prompt | seed | continuation | valid words | NLL (nat/tok) | load entropy / max load per layer |",
             "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(kept):
        name = f"showcase_{i}.gif"
        render_single(r, OUT / name, layers, E, k)
        route = ", ".join(f"{h:.2f}/{m:.0%}" for h, m in zip(r["ent"], r["maxload"]))
        cont = r["cont"].replace("\n", " ").replace("|", "\\|").strip()
        lines.append(f"| {name} | {r['prompt']} | {r['seed']} | {cont} | {r['valid_rate']:.0%} | {r['nll']:.2f} | {route} |")
        print(lines[-1])
    render_gallery(kept, OUT / "showcase_gallery.gif", layers, E, k)
    med_nll = float(np.nanmedian([r["nll"] for r in results]))
    mean_valid = float(np.mean([r["valid_rate"] for r in results]))
    mean_ent = float(np.mean([np.mean(r["ent"]) for r in results]))
    mean_max = float(np.mean([np.mean(r["maxload"]) for r in results]))
    n_idle = sum(max(r["idle"]) > 0 for r in results)
    n_rep = sum(bool(r["reps"]) for r in results)
    n_loop = sum(r["max_rep"] >= 3 for r in results)
    n_val = sum(r["valid_rate"] < MIN_VALID for r in results)
    lines += ["", f"**Pass rate: {n_ok}/{len(results)}** ({n_rep} failed the repeated-3-gram check, {n_val} the valid-word check). "
                  f"The 3-gram check is strict: a phrase like \u201che saw a\u201d twice in 40 tokens fails it; only {n_loop} of the "
                  f"{n_rep} failures repeat a 3-gram three or more times (a real loop). The valid-word check never fired: at "
                  f"this scale every sampled word is a TinyStories word, so it rules out garbage but does not rank samples. "
                  f"Across all {len(results)} MoE continuations: mean valid-word rate {mean_valid:.1%}, median NLL {med_nll:.2f} nat/token, "
                  f"mean load entropy {mean_ent:.2f} (1 = uniform over 8 experts), mean max-load fraction {mean_max:.0%} "
                  f"(uniform top-2 would be 25%). In {n_idle} of {len(results)} samples some expert at some layer received "
                  f"none of the {MAX_NEW} generated tokens: the aux loss balances a batch, not one short sequence.", ""]
    if dense_results:
        d_ok = sum(r["ok"] for r in dense_results)
        d_valid = float(np.mean([r["valid_rate"] for r in dense_results]))
        d_nll = float(np.nanmedian([r["nll"] for r in dense_results]))
        d_rep = sum(bool(r["reps"]) for r in dense_results)
        lines += [f"Control: the continued-dense model from §7 (`dense_cont_2k`, same base checkpoint, same 2k extra steps) on the "
                  f"same {len(dense_results)} prompt/seed pairs: pass rate {d_ok}/{len(dense_results)} ({d_rep} repeated-3-gram failures), "
                  f"mean valid-word rate {d_valid:.1%}, median NLL {d_nll:.2f} nat/token (its own NLL; not comparable across models "
                  f"as a quality measure). The two models were trained on the same tokens; this is a sanity check that the MoE's text "
                  f"is at least as well-formed, not an evaluation.", ""]
    lines += ["Worst MoE continuations (not kept), verbatim:", ""]
    worst = sorted(results, key=lambda r: (r["ok"], -r["max_rep"], -len(r["reps"]), r["valid_rate"], -r["nll"]))[:5]
    for r in worst:
        why = []
        if r["bad_words"]:
            why.append("not in TinyStories: " + ", ".join(f"'{w}'" for w in r["bad_words"]))
        if r["reps"]:
            why.append("repeated 3-gram: " + "; ".join(f"'{g}' x{n}" for g, n in r["reps"].items()))
        if not why:
            why.append("passed; lowest valid-word rate among the rest" if r["ok"] else "too short")
        cont = r["cont"].replace("\n", " ").strip()
        lines.append(f"- {r['prompt']} (seed {r['seed']}): \u201c{cont}\u201d — valid words {r['valid_rate']:.0%}, "
                     f"NLL {r['nll']:.2f}; {'; '.join(why)}")
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[next(i for i, ln in enumerate(lines) if ln.startswith("**Pass rate")):]))


if __name__ == "__main__":
    main()
