"""Pick valid Module 3 samples and render them as labelled denoising GIFs.

Runs many TinyStories-style prompts through the released masked-diffusion LM, twice over:
continuation (prompt → the next 64 tokens, denoised in 32 parallel steps) and fill-in-the-middle
(prefix + hole + suffix, the hole length chosen by the exact NLL bound). Every candidate is scored
with objective checks (valid-word rate against the TinyStories validation vocabulary, the model's
own NLL bound, a grammar sanity pass), the ones that pass are kept, and it writes:

  modules/03_dlm/samples/showcase_<k>.gif      one example: prompt (amber) + tokens resolving (green)
  modules/03_dlm/samples/showcase_gallery.gif  a 2 x 4 grid of the kept examples for the README
  modules/03_dlm/samples/showcase.md           the table of what was kept and why, pass rates, worst cases

    python modules/03_dlm/make_showcase.py              # GPU if available; ~2 min
    python modules/03_dlm/make_showcase.py --render     # re-render from the cached candidates
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.dlm import play as P  # noqa: E402
from nano_everything.dlm import reference as D  # noqa: E402
from nano_everything.core import modules as M  # noqa: E402
from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.paths import TOKENIZER_MERGES, TOKENIZER_VOCAB, data_dir, require_ckpt, set_threads  # noqa: E402

OUT = ROOT / "modules" / "03_dlm" / "samples"
CACHE = data_dir("dlm") / "showcase_candidates.json"      # the scored candidates, for --render
MASK_FILL = (58, 64, 76)        # a still-masked token
FRESH_TEXT = (12, 14, 18)       # text on a freshly revealed (green) token
TAIL = (120, 128, 140)          # generated tokens after the last full sentence (not scored)
HOLE_BOX = (255, 166, 87)

GEN_LEN, STEPS, TEMP, TOP_P = 64, 32, 0.7, 0.95
SEEDS = (0, 1, 2)
MAX_HOLE, N_CAND = 6, 4
NLL_MAX = 2.0                   # nats/token, continuation bound; the validation bound is 1.62
FILL_NLL_MAX = 4.0              # total nats per hole: the model must give its own fill >= e^-4 ~ 1.8% probability
CAP_MIN = 0.5                   # a mid-sentence capital must be capitalised >= 50% of the time mid-sentence in TinyStories

CONT_PROMPTS = [
    "Once upon a time, there was a little girl named Lily who loved to",
    "Tom and his dog went to the park. They",
    "The sun was shining and the birds were singing. Max",
    "One day, a little robot woke up in a big forest. He",
    "Sara found a shiny red ball in the garden.",
    "Ben was scared of the dark, so his mom",
    "There was once a tiny mouse who lived in a shoe.",
    "Anna wanted to bake a cake for her grandma, but",
    "It was raining outside, so Mia and her brother",
    "A big brown bear walked slowly through the snow.",
    "Sam had a new blue kite. He ran to the hill and",
    "The little duck could not find his mother. He",
]
INFILL_TEXTS = [
    "Once upon a time, there was a little ___ who lived in a big ___ with her mom.",
    "Tom found a ___ in the garden and he was so happy that he ___ all day.",
    "Lily was very hungry, so she asked her mom for a ___ and ate it quickly.",
    "The dog saw a ___ and started to bark very loudly.",
    "Sam put on his ___ because it was cold outside.",
    "Mia looked up at the sky and saw a big ___ flying over the trees.",
    "Ben and his sister went to the ___ to play with their friends.",
    "The little bird was sad because it could not ___ like the other birds.",
    "Grandma gave Anna a ___ for her birthday, and Anna said, \"Thank you!\"",
    "The cat climbed up the ___ and could not get down.",
    "Every morning, Max liked to eat ___ for breakfast.",
    "The kids built a big ___ in the snow and laughed all day.",
    "Tim was tired, so he went to his ___ and fell asleep.",
    "The frog jumped into the ___ with a big splash.",
    "Mom gave Lily a cup of ___ to drink.",
    "At the zoo, Sam saw a big ___ with a long neck.",
    "The farmer fed the ___ every morning before the sun came up.",
    "When the ___ started to fall, the children ran inside.",
]
WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


# --------------------------------------------------------------------------- objective checks
def valid_words(tok) -> tuple[set[str], dict[str, float]]:
    """Every word form in the TinyStories validation split, and for each word that ever appears
    capitalised mid-sentence the fraction of its mid-sentence occurrences that are capitalised
    (names ~1.0, "happy" ~0.0). Cached next to the ids."""
    cache = data_dir("dlm") / "tinystories_valid_words.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        return set(d["words"]), d["cap_ratio"]
    ids = np.load(data_dir("dlm") / "tinystories_valid_ids.npy", mmap_mode="r")
    text = b"".join(tok.vocab[int(i)] for i in ids).decode("utf-8", errors="replace")
    words = set(WORD_RE.findall(text.lower()))
    mid: dict[str, list[int]] = {}
    for w, initial in sentence_words(text):
        if initial or not w[0].isalpha():
            continue
        c = mid.setdefault(w.lower(), [0, 0])
        c[0] += w[0].isupper()
        c[1] += 1
    cap_ratio = {w: c[0] / c[1] for w, c in mid.items() if c[0]}
    cache.write_text(json.dumps(dict(words=sorted(words), cap_ratio=cap_ratio)))
    return words, cap_ratio


def sentence_words(text: str) -> list[tuple[str, bool]]:
    """(word, sentence_initial) for every word; initial = first word, or preceded by ``.!?``
    (optionally a closing quote) or by an opening quote."""
    out = []
    for m in re.finditer(r"[A-Za-z]+(?:'[a-z]+)?", text):
        before = text[max(0, m.start() - 4):m.start()].rstrip()
        initial = (not before) or before[-1] in '.!?"\n'
        out.append((m.group(), initial))
    return out


def stray_capitals(text: str, cap_ratio: dict[str, float]) -> list[str]:
    """Capitalised mid-sentence words that TinyStories almost never capitalises mid-sentence
    ("the tree A big", "a Happy for her birthday"); "I" and names pass."""
    bad = []
    for w, initial in sentence_words(text):
        if initial or not w[0].isupper() or w == "I" or w.startswith("I'"):
            continue
        if cap_ratio.get(w.lower(), 0.0) < CAP_MIN:
            bad.append(w)
    return bad


def word_check(text: str, vocab: set[str]) -> tuple[float, list[str]]:
    words = WORD_RE.findall(text.lower())
    bad = [w for w in words if w not in vocab]
    return (1.0 - len(bad) / len(words)) if words else 0.0, bad


def grammar_check(text: str, *, need_end: bool) -> list[str]:
    """Return the list of problems (empty = passes): doubled words, 3+ repeated tokens,
    doubled punctuation, unbalanced quotes, and (for continuation) a missing sentence end."""
    probs = []
    words = [w.strip("\"'") for w in text.split()]
    lw = [w.lower() for w in words]
    for i in range(1, len(lw)):
        if lw[i] and lw[i] == lw[i - 1] and WORD_RE.fullmatch(lw[i].strip(".,!?")):
            probs.append(f"doubled word '{words[i]}'")
            break
    for i in range(2, len(lw)):
        if lw[i] == lw[i - 1] == lw[i - 2]:
            probs.append(f"'{words[i]}' x3")
            break
    if re.search(r'[.,!?]\s*"?\s*[.,!?]', text.replace("...", " ")):
        probs.append("doubled punctuation")
    if text.count('"') % 2:
        probs.append("unbalanced quotes")
    if need_end and not re.search(r'[.!?]"?$', text.strip()):
        probs.append("no sentence end")
    return probs


def last_sentence_end(pieces: list[str]) -> int:
    """Number of leading tokens up to and including the last sentence-final punctuation
    (``.``, ``!``, ``?``, optionally followed by a closing quote); 0 if none."""
    best, cur = 0, ""
    for i, t in enumerate(pieces):
        cur += t
        if re.search(r'[.!?]"?$', cur.rstrip()):
            best = i + 1
    return best


# --------------------------------------------------------------------------- candidates
def run_continuation(model, tok, dev, vocab, cap_ratio, prompt: str, seed: int) -> dict:
    P.seed_everything(seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    pid = tok.encode(prompt)
    traj: list = []
    out = D.generate(model, torch.tensor([pid], device=dev), GEN_LEN, STEPS, remasking="low_confidence",
                     temperature=TEMP, top_p=TOP_P, generator=g, trajectory=traj)
    gen = out[0, len(pid):].tolist()
    reveal = [None] * len(gen)
    for s, x in enumerate(traj):
        for i, v in enumerate(x[0, len(pid):].tolist()):
            if v != model.mask_id and reveal[i] is None:
                reveal[i] = s
    eot = tok.encode(P.EOT)[0]
    n_eot = gen.index(eot) if eot in gen else len(gen)
    pieces = [tok.decode([t]) for t in gen[:n_eot]]
    n_keep = last_sentence_end(pieces)
    kept_text = " ".join("".join(pieces[:n_keep]).split())
    rate, bad = word_check(kept_text, vocab)
    probs = grammar_check(kept_text, need_end=True)
    caps = stray_capitals(prompt + " " + kept_text, cap_ratio)
    if caps:
        probs.append(f"stray capital '{caps[0]}'")
    if n_keep < 8:
        probs.append("fewer than 8 tokens kept")
    full = torch.tensor([pid + gen[:n_keep]], device=dev) if n_keep else None
    nll = D.estimate_nll_bound(model, full, num_mc=64, prompt_len=len(pid),
                               generator=torch.Generator(device=dev).manual_seed(1234),
                               scheme="fixed_count").item() if n_keep else float("nan")
    if not (nll <= NLL_MAX):
        probs.append(f"NLL bound {nll:.2f} > {NLL_MAX}")
    return dict(task="continuation", prompt=prompt, seed=seed, prompt_tokens=[tok.decode([t]) for t in pid],
                tokens=pieces, reveal=reveal[:n_eot], n_keep=n_keep, n_trim=len(pieces) - n_keep,
                text=kept_text, valid_rate=rate, bad_words=bad, nll=nll, problems=probs,
                ok=(rate == 1.0 and not probs))


def run_infill(model, tok, dev, vocab, cap_ratio, text: str, seed: int) -> dict:
    """``infill_auto`` exactly as ``dlm_play --text`` runs it, then a replay of the search
    (same seeds) to record every length's best fill and the winning fill's denoising order."""
    pieces_txt = text.split(P.HOLE)
    pieces = [torch.tensor(tok.encode(p), dtype=torch.long, device=dev) for p in pieces_txt]
    kw = dict(remasking="low_confidence", temperature=TEMP, top_p=TOP_P)
    reject = lambda f, lft, rgt: P.degenerate_fill(tok, f, lft, rgt)  # noqa: E731
    final, spans, scores = D.infill_auto(model, pieces, STEPS, hole_lengths=range(1, MAX_HOLE + 1),
                                         n_candidates=N_CAND, seed=seed, reject=reject, **kw)
    segs = [p.clone() for p in pieces]
    provisional = sorted(range(1, MAX_HOLE + 1))[MAX_HOLE // 2]
    holes = []
    for h in range(len(segs) - 1):
        start = len(segs[0])
        a, b = spans[h]
        win_ids = final[a:b].tolist()
        cands, order = [], None
        for L in range(1, MAX_HOLE + 1):
            parts = []
            for i, seg in enumerate(segs):
                parts.append(seg)
                if i < len(segs) - 1:
                    parts.append(torch.full((L if i == 0 else provisional,), model.mask_id, dtype=torch.long, device=dev))
            x = torch.cat(parts)[None]
            steps_L = min(STEPS, int((x == model.mask_id).sum()))
            g = torch.Generator(device=dev).manual_seed(seed)
            tr_g: list = []
            fills = [D.infill(model, x, steps_L, generator=g, temperature=0.0, top_p=1.0, remasking=kw["remasking"], trajectory=tr_g)]
            g = torch.Generator(device=dev).manual_seed(seed)
            tr_s: list = []
            fills.append(D.infill(model, x.expand(N_CAND, -1).clone(), steps_L, generator=g, trajectory=tr_s, **kw))
            filled = torch.cat(fills)
            nll = D.window_nll_bound(model, filled, start, start + L)
            best = None
            for j in range(filled.shape[0]):
                fill = filled[j, start:start + L]
                degenerate = (fill[0].item() == segs[0][-1].item() or fill[-1].item() == segs[1][0].item()
                              or reject(fill, segs[0], segs[1]))
                if not degenerate and (best is None or nll[j].item() < best[0]):
                    best = (nll[j].item(), tok.decode(fill.tolist()))
                if L == b - a and fill.tolist() == win_ids and order is None:
                    traj = tr_g if j == 0 else [t[j - 1:j] for t in tr_s]
                    order = [None] * L
                    for s, xt in enumerate(traj):
                        for i, v in enumerate(xt[0, start:start + L].tolist()):
                            if v != model.mask_id and order[i] is None:
                                order[i] = s
            cands.append(dict(L=L, text=best[1] if best else None, nll=best[0] if best else None))
        if order is None:                      # the winner came from the fallback path
            order = list(range(b - a))
        holes.append(dict(cands=cands, fill=tok.decode(win_ids), fill_tokens=[tok.decode([t]) for t in win_ids],
                          order=order, nll=scores[h]))
        segs[0:2] = [torch.cat([segs[0], final[a:b], segs[1]])]
    out_text = " ".join(tok.decode(final.tolist()).split())
    fills = " / ".join(h["fill"].strip() for h in holes)
    rate, bad = word_check(fills, vocab)
    probs = grammar_check(out_text, need_end=False)
    if not any(ch.isalpha() for ch in fills):
        probs.append("no word in the fill")
    for h in holes:
        f_ = h["fill"].strip()
        if re.search(r"[.!?]", f_) or (f_ and not f_[0].isalnum()):
            probs.append(f"fill opens a new clause '{f_}'")
            break
    for h in holes:
        if h["nll"] > FILL_NLL_MAX:
            probs.append(f"fill NLL {h['nll']:.2f} > {FILL_NLL_MAX} nats")
            break
    caps = stray_capitals(out_text, cap_ratio)
    if caps:
        probs.append(f"stray capital '{caps[0]}'")
    return dict(task="infill", prompt=text, seed=seed, pieces=pieces_txt, holes=holes, text=out_text, fills=fills,
                valid_rate=rate, bad_words=bad, nll=sum(h["nll"] for h in holes), problems=probs,
                ok=(rate == 1.0 and not probs))


def generate_candidates() -> list[dict]:
    set_threads()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = M.Tokenizer.from_files(str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES), special_tokens=[P.EOT])
    model, cfg, it = P.load(D, str(require_ckpt("dlm", "final.pt")), dev)
    vocab, cap_ratio = valid_words(tok)
    print(f"{len(vocab)} word forms in the validation vocabulary; checkpoint step {it}")
    results = []
    for prompt in CONT_PROMPTS:
        for seed in SEEDS:
            r = run_continuation(model, tok, dev, vocab, cap_ratio, prompt, seed)
            results.append(r)
            print(f"[cont {'OK ' if r['ok'] else 'no '}] {prompt!r} s{seed}: {r['text']!r} "
                  f"valid {r['valid_rate']:.2f} nll {r['nll']:.2f} {r['problems']}")
    for text in INFILL_TEXTS:
        for seed in SEEDS:
            r = run_infill(model, tok, dev, vocab, cap_ratio, text, seed)
            results.append(r)
            print(f"[fill {'OK ' if r['ok'] else 'no '}] {text!r} s{seed}: [{r['fills']}] "
                  f"valid {r['valid_rate']:.2f} nll {r['nll']:.2f} {r['problems']}")
    for r in results:
        r["step"] = it
    return results


# --------------------------------------------------------------------------- rendering
def flow_layout(d, items: list[tuple[str, str]], f, x0: int, y0: int, max_w: int, lh: int, min_w: int = 9):
    """Lay out (text, kind) tokens as wrapped text with their FINAL widths, so a masked block
    later turns into its word in place. Returns cells (x, y, w, text, kind) and the bottom y."""
    cells, x, y = [], x0, y0
    for t, kind in items:
        s = t.replace("\n", " ")
        w = int(d.textlength(s, font=f)) if s.strip() else min_w
        w = max(w, min_w if kind != "prompt" or not s.strip() else 0)
        if x + w > x0 + max_w and x > x0:
            x, y = x0, y + lh
            if not s.startswith(" ") and cells and cells[-1][1] == y - lh and cells[-1][0] > x0:
                px, py, pw, ps, pk = cells.pop()          # attached token: bring the previous one along
                ps = ps[1:] if ps.startswith(" ") else ps
                pw = max(int(d.textlength(ps, font=f)), min_w)
                cells.append((x, y, pw, ps, pk))
                x += pw
            elif s.startswith(" "):
                s = s[1:]
                w = max(int(d.textlength(s, font=f)), min_w)
        cells.append((x, y, w, s, kind))
        x += w
    return cells, y + lh


def footer_lines(d, parts: list[str], f, max_w: int) -> list[str]:
    """Join ``parts`` with dots; start a new line when the measured width would overflow."""
    lines, cur = [], ""
    for part in parts:
        cand = f"{cur}  ·  {part}" if cur else part
        if cur and d.textlength(cand, font=f) > max_w:
            lines.append(cur)
            cur = part
        else:
            cur = cand
    return lines + [cur]


def cont_frames(r: dict, width: int, size: int, n_frames: int) -> list[Image.Image]:
    """One frame per denoising step: prompt amber, revealed tokens green (fresh = filled pill),
    still-masked tokens grey blocks, the trimmed tail (after the last full sentence) dim."""
    f, fs = font(size, bold=True), font(size - 1, bold=True)
    lh = size + 8
    pad = 10
    probe = ImageDraw.Draw(Image.new("RGB", (width, 10)))
    items = [(t, "prompt") for t in r["prompt_tokens"]]
    items += [(t, "gen" if i < r["n_keep"] else "tail") for i, t in enumerate(r["tokens"])]
    cells, y_end = flow_layout(probe, items, f, pad, pad + lh + 4, width - 2 * pad, lh)
    foot_parts = [f"valid words {100 * r['valid_rate']:.0f}%", f"NLL bound {r['nll']:.2f} nats/token"]
    if r["n_trim"]:
        foot_parts.append(f"grey: {r['n_trim']} tokens after the last full sentence")
    foot = footer_lines(probe, foot_parts, fs, width - 2 * pad)
    H = y_end + 6 + len(foot) * (lh - 2) + pad
    frames = []
    n_gen = len(r["tokens"])
    reveal = r["reveal"]
    for k in range(n_frames):
        s = k - 1                          # frame 0: everything masked
        shown = min(s, STEPS - 1)
        im = Image.new("RGB", (width, H), BG)
        d = ImageDraw.Draw(im)
        d.text((pad, pad), "continuation", fill=INPUT_COLOR, font=fs)
        n_rev = sum(1 for rv in reveal if rv is not None and rv <= shown) if s >= 0 else 0
        status = "all 64 positions [MASK]" if s < 0 else (f"step {shown + 1}/{STEPS}  ·  {n_rev}/{n_gen} tokens" if shown < STEPS - 1
                                                          else f"done  ·  {STEPS} steps  ·  seed {r['seed']}")
        d.text((width - pad, pad), status, fill=OUTPUT_COLOR if s >= 0 else DIM, font=fs, anchor="ra")
        gi = 0
        for (x, y, w, t, kind) in cells:
            if kind == "prompt":
                d.text((x, y), t, fill=INPUT_COLOR, font=f)
                continue
            rv = reveal[gi]
            gi += 1
            if s < 0 or rv is None or rv > shown:
                d.rounded_rectangle([x + 1, y + 5, x + w - 1, y + lh - 5], radius=3, fill=MASK_FILL)
            elif rv == shown and kind == "gen":
                d.rounded_rectangle([x, y + 2, x + w, y + lh - 2], radius=4, fill=OUTPUT_COLOR)
                d.text((x, y), t, fill=FRESH_TEXT, font=f)
            else:
                d.text((x, y), t, fill=OUTPUT_COLOR if kind == "gen" else TAIL, font=f)
        for j, ln in enumerate(foot):
            d.text((pad, y_end + 6 + j * (lh - 2)), ln, fill=DIM, font=fs)
        frames.append(im)
    return frames


def infill_frames(r: dict, width: int, size: int, n_frames: int) -> list[Image.Image]:
    """Phases per hole: the six length candidates appear one by one with their exact NLL,
    the lowest is marked, then the fill lands in the hole; the phases are spread over
    ``n_frames`` so the tile keeps pace with the continuation tiles."""
    f, fs, fm = font(size, bold=True), font(size - 1, bold=True), font(size - 1, bold=True, mono=True)
    lh = size + 8
    pad = 10
    probe = ImageDraw.Draw(Image.new("RGB", (width, 10)))
    pieces, holes = r["pieces"], r["holes"]
    # final layout: prefix / fill / ... with the fill's final width so the hole box fits
    items = []
    for i, p in enumerate(pieces):
        items.append((p, "prompt"))
        if i < len(holes):
            fill = holes[i]["fill"]
            items.append((fill if fill.startswith(" ") else " " + fill, f"fill{i}"))
    cells, y_text_end = flow_layout(probe, items, f, pad, pad + lh + 4, width - 2 * pad, lh)
    list_y = y_text_end + 6
    foot = footer_lines(probe, [f"fill: {r['fills']}", f"valid words {100 * r['valid_rate']:.0f}%",
                                f"{r['nll']:.2f} nats total"], fs, width - 2 * pad)
    H = list_y + MAX_HOLE * (lh - 2) + 6 + len(foot) * (lh - 2) + pad
    # phases: (hole index, n candidates shown, winner marked, fills committed up to)
    phases = [(None, 0, False, 0)]
    for h in range(len(holes)):
        for k in range(1, MAX_HOLE + 1):
            phases.append((h, k, False, h))
        phases.append((h, MAX_HOLE, True, h))
        phases.append((h, MAX_HOLE, True, h + 1))
    frames = []
    for k in range(n_frames):
        ph = phases[min(len(phases) - 1, int(k * len(phases) / (n_frames - 1)))] if k < n_frames - 1 else phases[-1]
        active, n_show, mark, committed = ph
        im = Image.new("RGB", (width, H), BG)
        d = ImageDraw.Draw(im)
        d.text((pad, pad), "fill in the middle", fill=INPUT_COLOR, font=fs)
        status = ("hole lengths unknown" if active is None else
                  (f"hole {active + 1}: try {n_show} [MASK]{'s' if n_show > 1 else ''}" if not mark and committed <= active
                   else f"hole {active + 1}: lowest NLL wins" if committed <= active else
                   f"filled  ·  seed {r['seed']}" if committed == len(holes) else f"hole {active + 1} filled"))
        d.text((width - pad, pad), status, fill=OUTPUT_COLOR if active is not None else DIM, font=fs, anchor="ra")
        for (x, y, w, t, kind) in cells:
            if kind == "prompt":
                d.text((x, y), t, fill=INPUT_COLOR, font=f)
                continue
            hi = int(kind[4:])
            if hi < committed:
                d.text((x, y), t, fill=OUTPUT_COLOR, font=f)
            else:
                col = HOLE_BOX if (active == hi) else MASK_FILL
                d.rounded_rectangle([x + 2, y + 2, x + w - 1, y + lh - 2], radius=4, outline=col, width=2)
                d.text((x + w / 2, y + lh / 2), "?", fill=col, font=fs, anchor="mm")
        if active is not None:
            hole = holes[active]
            yy = list_y
            for c in hole["cands"][:n_show]:
                win = mark and c["L"] == len(hole["fill_tokens"]) and c["text"] == hole["fill"]
                col = OUTPUT_COLOR if win else FG
                txt = show_fill(c["text"]) if c["text"] is not None else "(all degenerate)"
                nll = f"{c['nll']:5.2f} nats" if c["nll"] is not None else "     —"
                d.text((pad, yy), f"L={c['L']}", fill=DIM, font=fm)
                d.text((pad + d.textlength("L=1  ", font=fm), yy), txt, fill=col, font=fm)
                d.text((width - pad, yy), nll + ("  <- keep" if win else ""), fill=col, font=fm, anchor="ra")
                yy += lh - 2
        for j, ln in enumerate(foot):
            d.text((pad, list_y + MAX_HOLE * (lh - 2) + 6 + j * (lh - 2)), ln, fill=DIM, font=fs)
        frames.append(im)
    return frames


def show_fill(t: str) -> str:
    """A candidate fill for the list: extra leading spaces (a whitespace token) shown as ␣."""
    extra = len(t) - len(t.lstrip(" ")) - 1
    return "␣" * max(0, extra) + t.strip()


def tile_frames(r: dict, width: int, size: int, n_frames: int) -> list[Image.Image]:
    return cont_frames(r, width, size, n_frames) if r["task"] == "continuation" else infill_frames(r, width, size, n_frames)


def save_gif(path: Path, frames: list[Image.Image], duration=130, hold_first=900, hold_last=1500):
    durs = [duration] * len(frames)
    durs[0] = hold_first
    durs[-1] = hold_last
    q = [f.quantize(colors=128, method=Image.MEDIANCUT) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False)


def render_single(r: dict, path: Path, width: int = 920, size: int = 19):
    frames = tile_frames(r, width, size, STEPS + 2)
    if r["task"] == "continuation":
        verdict = (f"{len(r['tokens'])} tokens denoised in {STEPS} steps; all {len(WORD_RE.findall(r['text'].lower()))} "
                   f"words occur in TinyStories, NLL bound {r['nll']:.2f} nats/token")
    else:
        verdict = (f"hole length chosen by the exact NLL bound among 1..{MAX_HOLE} [MASK]s: "
                   + " / ".join(f"\"{h['fill'].strip()}\" ({len(h['fill_tokens'])} tok, {h['nll']:.2f} nats)" for h in r["holes"]))
    banner = io_banner(width, r["prompt"], verdict, size=17)
    save_gif(path, [with_banner(f, banner) for f in frames])


def render_gallery(rs: list[dict], path: Path, cols: int = 2, width: int = 1000, size: int = 15):
    pad = 12
    tw = (width - (cols + 1) * pad) // cols
    n_frames = STEPS + 2
    per_tile = [tile_frames(r, tw, size, n_frames) for r in rs]
    rows = (len(rs) + cols - 1) // cols
    row_h = [max(fr[0].height for fr in per_tile[r * cols:(r + 1) * cols]) for r in range(rows)]
    row_y = [pad + sum(h + pad for h in row_h[:r]) for r in range(rows)]
    H = row_y[-1] + row_h[-1] + pad
    frames = []
    for k in range(n_frames):
        sheet = Image.new("RGB", (width, H), BG)
        d = ImageDraw.Draw(sheet)
        for i, fr in enumerate(per_tile):
            x, y, th = pad + (i % cols) * (tw + pad), row_y[i // cols], row_h[i // cols]
            d.rounded_rectangle([x - 4, y - 4, x + tw + 3, y + th + 3], radius=6, outline=(40, 46, 56), width=1)
            sheet.paste(fr[k], (x, y))
        frames.append(sheet)
    banner = io_banner(width, "amber = the prompt, or the sentence around a hole",
                       f"green = tokens denoised in parallel over {STEPS} steps (grey blocks = still [MASK]); "
                       "hole lengths picked by the exact NLL bound", size=18, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


# --------------------------------------------------------------------------- selection + report
def pick(results: list[dict], task: str, n: int) -> list[dict]:
    """Best passing candidate per prompt (lowest NLL), then the ``n`` best distinct prompts."""
    def score(r):           # continuation: nats/token; infill: total nats per hole
        return r["nll"] / (len(r["holes"]) if r["task"] == "infill" else 1)
    best: dict[str, dict] = {}
    for r in results:
        if r["task"] == task and r["ok"] and (r["prompt"] not in best or score(r) < score(best[r["prompt"]])):
            best[r["prompt"]] = r
    return sorted(best.values(), key=score)[:n]


def write_report(results: list[dict], kept: list[dict]) -> str:
    cont = [r for r in results if r["task"] == "continuation"]
    fill = [r for r in results if r["task"] == "infill"]
    n_c, n_f = sum(r["ok"] for r in cont), sum(r["ok"] for r in fill)
    L = ["# Module 3 showcase: what was kept and why", "",
         f"{len(results)} candidates generated with the released checkpoint (step {results[0]['step']}): "
         f"{len(CONT_PROMPTS)} continuation prompts × {len(SEEDS)} seeds ({GEN_LEN} tokens, {STEPS} steps, "
         f"low-confidence remasking, temperature {TEMP}, top-p {TOP_P}) and {len(INFILL_TEXTS)} fill-in-the-middle "
         f"sentences × {len(SEEDS)} seeds (`--hole-len auto`: 1..{MAX_HOLE} [MASK]s, greedy + {N_CAND} samples per length, "
         f"the exact conditional NLL bound picks the fill).", "",
         "**Checks** (all must pass):", "",
         "- *valid words*: every word of the generated span occurs in the TinyStories validation split "
         "(a dictionary of word forms decoded from `data/dlm/tinystories_valid_ids.npy`);",
         f"- *NLL bound*: continuation — the model's own conditional bound on the kept span (LLaDA fixed-count "
         f"estimator, 64 Monte-Carlo masks) must be ≤ {NLL_MAX} nats/token (the validation bound is 1.62); infill — the "
         f"exact conditional bound of the fill given both sides must be ≤ {FILL_NLL_MAX} nats in total (the model gives "
         "its own fill at least ~2% probability; \"could not **high** like the other birds\" scores 4.5 and fails);",
         "- *grammar sanity*: no doubled word (\"bug bug\"), no token three times in a row, no doubled punctuation, "
         "balanced quotes, no stray capital (a mid-sentence capitalised word that TinyStories capitalises mid-sentence "
         f"less than {100 * CAP_MIN:.0f}% of the time: \"a **Happy** for her birthday\" fails, \"Lily\" passes); a "
         "continuation must end with sentence punctuation; an infill must stay inside the sentence (no `.`/`!`/`?` and "
         "no leading punctuation in the fill: \"asked her mom for a **. Her mom agreed** and ate it\" fails).", "",
         f"A continuation is a fixed {GEN_LEN}-token span, so it normally stops mid-sentence: the span is cut at the "
         "last sentence-final punctuation before scoring and the trimmed tail is shown in grey in the GIF (the token "
         "count trimmed is in the table). Infill fills are scored whole; the surrounding sentence is the input.", "",
         "| file | task | input | output | valid words | NLL bound | note |", "|---|---|---|---|---|---|---|"]
    for k, r in enumerate(kept):
        name = f"showcase_{k}.gif"
        if r["task"] == "continuation":
            note = f"{len(r['tokens'])} tokens, {r['n_trim']} trimmed"
            L.append(f"| {name} | continuation | {r['prompt']} | {r['text']} | {100 * r['valid_rate']:.0f}% | "
                     f"{r['nll']:.2f} nats/token | {note} |")
        else:
            note = "; ".join(f"len {len(h['fill_tokens'])}, {h['nll']:.2f} nats" for h in r["holes"])
            L.append(f"| {name} | infill | {r['prompt']} | {r['text']} | {100 * r['valid_rate']:.0f}% | — | {note} |")
    same = sum(len({json.dumps(r["text"]) for r in fill if r["prompt"] == t}) == 1 for t in INFILL_TEXTS)
    L += ["", f"**Pass rate.** Continuation {n_c}/{len(cont)} ({100 * n_c / len(cont):.0f}%), "
              f"fill-in-the-middle {n_f}/{len(fill)} ({100 * n_f / len(fill):.0f}%); the three seeds gave the same fill "
              f"for {same}/{len(INFILL_TEXTS)} sentences, because the greedy candidate (always scored alongside the "
              f"{N_CAND} sampled ones) usually has the lowest bound, so the infill rate is effectively over "
              f"{len(INFILL_TEXTS)} sentences. "
              f"Median continuation NLL bound {np.nanmedian([r['nll'] for r in cont]):.2f} nats/token; "
              f"median valid-word rate {100 * np.median([r['valid_rate'] for r in cont]):.0f}% (continuation), "
              f"{100 * np.median([r['valid_rate'] for r in fill]):.0f}% (infill).", ""]
    def reasons(rs):
        c: dict[str, int] = {}
        for r in rs:
            for p in r["problems"] + (["out-of-vocabulary word(s)"] if r["valid_rate"] < 1 else []):
                key = re.sub(r"'.*?'", "'…'", re.sub(r"\d+\.\d+ >", ">", p))
                c[key] = c.get(key, 0) + 1
        return ", ".join(f"{k} ({v})" for k, v in sorted(c.items(), key=lambda kv: -kv[1]))
    L += [f"Why continuations failed: {reasons([r for r in cont if not r['ok']])}.",
          f"Why infills failed: {reasons([r for r in fill if not r['ok']])}.", "",
          "Worst continuations (not kept), verbatim:", ""]
    def badness(r):
        return (-len(r["bad_words"]), -len(r["problems"]), -(r["nll"] if r["nll"] == r["nll"] else 9))
    for r in sorted([r for r in cont if not r["ok"]], key=badness)[:5]:
        why = "; ".join(r["problems"] + ([f"not in TinyStories: {', '.join(r['bad_words'])}"] if r["bad_words"] else []))
        L.append(f"- **{r['prompt']}** → {' '.join(''.join(r['tokens']).split())} (seed {r['seed']}; {why})")
    L += ["", "Worst infills (not kept), verbatim:", ""]
    seen: set[str] = set()
    worst_fill = [r for r in sorted([r for r in fill if not r["ok"]], key=badness)
                  if not (r["text"] in seen or seen.add(r["text"]))]
    for r in worst_fill[:5]:
        why = "; ".join(r["problems"] + ([f"not in TinyStories: {', '.join(r['bad_words'])}"] if r["bad_words"] else []))
        L.append(f"- **{r['prompt']}** → {r['text']} (seed {r['seed']}; {why})")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", action="store_true", help="skip generation; re-render from the cached candidates")
    ap.add_argument("--n-cont", type=int, default=4, help="continuations to keep")
    ap.add_argument("--n-fill", type=int, default=4, help="infills to keep")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.render and CACHE.exists():
        results = json.loads(CACHE.read_text())
    else:
        results = generate_candidates()
        CACHE.write_text(json.dumps(results))
    kept = pick(results, "continuation", args.n_cont) + pick(results, "infill", args.n_fill)
    for k, r in enumerate(kept):
        render_single(r, OUT / f"showcase_{k}.gif")
    render_gallery(kept, OUT / "showcase_gallery.gif")
    report = write_report(results, kept)
    (OUT / "showcase.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
