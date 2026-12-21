"""Pick Module 16 examples objectively and render fp16-vs-quantized continuations as labelled GIFs.

Runs TinyStories prompts through the fp16 base model and every released quantized checkpoint
(int8 RTN, int4-g128 GPTQ, int4-g128 AWQ, FP8 W8A8, int8 W8A8 SmoothQuant, and the int4-g128 QAT model when it
is on disk), greedy, 32 new tokens each, and scores every continuation:

  (a) agreement: is the continuation token-identical to the fp16 model's over all 32 tokens,
      and how many tokens agree before the first divergence (the exact prefix length)
  (b) valid-word rate: share of words that occur in the TinyStories validation split
  (c) no word 3-gram occurs twice in the continuation (degenerate loops fail)

(b) and (c) decide whether a continuation is *well-formed*; (a) is reported per format as the
agreement rate (the headline metric: "does it still say the same thing?"). Outputs:

  modules/16_quant/results/showcase_<k>.gif      one prompt: fp16 / int8 / int4 GPTQ / int4 AWQ / FP8 W8A8 / int8 W8A8 rows streaming,
                                           tokens that differ from fp16 highlighted
  modules/16_quant/results/showcase_gallery.gif  the kept prompts stacked, fp16 vs int8 vs int4-GPTQ vs FP8 W8A8
  modules/16_quant/results/showcase.md           the criteria, every score, agreement per format, worst divergences

    python modules/16_quant/make_showcase.py                 # measure (CPU is fine, ~3 min), then render
    python modules/16_quant/make_showcase.py --render-only   # re-render from the cached measurements
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.quant import reference as Q  # noqa: E402
from nano_everything.quant import train as QT  # noqa: E402
from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.paths import ckpt_path, data_dir, set_threads  # noqa: E402

OUT = ROOT / "modules" / "16_quant" / "results"
CACHE = Path(os.environ.get("NANO_GIF_CACHE", Path(tempfile.gettempdir()) / "nano_gif_cache")) / "quant_showcase.json"
MAX_NEW = 32
MIN_VALID = 0.95
PANEL = (24, 29, 37)
DIFF_BG = (120, 40, 40)
DIFF_FG = (255, 150, 150)
MODEL_COLORS = {"fp16": OUTPUT_COLOR, "int8": (88, 166, 255), "int4-g128 GPTQ": (63, 185, 80), "int4-g128 AWQ": (190, 140, 255),
                "W8A8 SmoothQuant": (230, 162, 60), "int4-g128 QAT": (247, 120, 186), "FP8 W8A8": (210, 168, 255)}
RELEASED = [("int8", "tinystories_int8.pt"), ("int4-g128 GPTQ", "tinystories_int4g128_gptq.pt"),
            ("int4-g128 AWQ", "tinystories_int4g128_awq.pt"), ("FP8 W8A8", "tinystories_fp8_w8a8.pt"),
            ("W8A8 SmoothQuant", "tinystories_w8a8_smooth.pt"), ("int4-g128 QAT", "tinystories_int4g128_qat.pt")]
GALLERY_MODELS = ["fp16", "int8", "int4-g128 GPTQ", "FP8 W8A8"]
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


# --------------------------------------------------------------------------- scoring
def tinystories_words(tok) -> set[str]:
    ids = np.load(data_dir("dlm") / "tinystories_valid_ids.npy", mmap_mode="r")
    text = b"".join(tok.vocab[int(i)] for i in np.asarray(ids)).decode("utf-8", errors="replace")
    return {w.lower() for w in WORD_RE.findall(text)}


def repeated_trigrams(ws: list[str]) -> dict[str, int]:
    c = Counter(" ".join(ws[i:i + 3]) for i in range(len(ws) - 2))
    return {g: n for g, n in c.items() if n >= 2}


def text_checks(words: set[str], text: str) -> dict:
    ws = [w.lower() for w in WORD_RE.findall(text)]
    valid = sum(w in words for w in ws) / max(1, len(ws))
    reps = repeated_trigrams(ws)
    return dict(valid_rate=valid, reps=reps, well_formed=valid >= MIN_VALID and not reps)


def measure(device: str) -> dict:
    import torch
    set_threads()
    tok = QT.load_tokenizer("tinystories")
    eos = tok.encode(QT.EOS)[0]
    words = tinystories_words(tok)
    models = {"fp16": QT.load_base("tinystories", device)}
    metas = {"fp16": dict(model_mb=Q.model_bytes(models["fp16"]) / (1e6 if device == "cuda" else 2e6), val_loss=None)}
    for label, name in RELEASED:
        p = ckpt_path("quant", name)
        if not p.exists():
            print(f"skipping {label}: {p} not found")
            continue
        m, meta = Q.load_quantized(p, device, dtype=QT.ref_dtype(device))
        if device == "cpu":
            for mod in m.modules():
                if isinstance(mod, Q.QuantLinear):
                    mod.cache_dequant = True     # same outputs, CPU speed
        models[label] = m
        metas[label] = dict(model_mb=Q.model_bytes(m) / 1e6, val_loss=meta.get("val_loss"))
    prompts = QT.PROMPTS["tinystories"]
    results = []
    with torch.no_grad():
        for prompt in prompts:
            ids = tok.encode(prompt)
            per = {}
            ref = None
            for label, m in models.items():
                gen = Q.greedy_generate(m, ids, MAX_NEW, eos)
                gen = gen[:gen.index(eos)] if eos in gen else gen
                if ref is None:
                    ref = gen
                ok, n = Q.agreement(ref, gen)
                toks = [tok.decode([t]).replace("\n", "\u00b6") for t in gen]   # display form: newline → ¶
                chk = text_checks(words, tok.decode(gen))
                per[label] = dict(ids=gen, tokens=toks, text=tok.decode(gen), identical=ok, prefix=n, **chk)
            results.append(dict(prompt=prompt, prompt_tokens=len(ids), per=per))
            line = "  ".join(f"{lab}: {'=' if per[lab]['identical'] else per[lab]['prefix']:>2}{'' if per[lab]['well_formed'] else '!'}"
                             for lab in per if lab != "fp16")
            print(f"{prompt[:48]:48s} {line}")
    return dict(results=results, metas=metas, models=list(models), max_new=MAX_NEW, device=device)


# --------------------------------------------------------------------------- selection
def attach_eval_metas(D: dict) -> None:
    """Decode tok/s and Δ val loss per model from the eval sweep (`quant/train.py eval`), when it exists."""
    ev = data_dir("quant") / "results" / "eval_tinystories.json"
    if not ev.exists():
        return
    E = json.loads(ev.read_text())
    key = {"fp16": ("fp16", "-"), "int8": ("int8", "rtn"), "int4-g128 GPTQ": ("int4-g128", "gptq"), "int4-g128 AWQ": ("int4-g128", "awq"),
           "W8A8 SmoothQuant": ("w8a8", "smooth"), "int4-g128 QAT": ("int4-g128", "qat"), "FP8 W8A8": ("fp8-w8a8", "fp8")}
    for label, (f, m) in key.items():
        r = next((r for r in E["rows"] if r["format"] == f and r["method"] == m), None)
        if r and label in D["metas"]:
            D["metas"][label].update(tok_s=r.get("tok_s_graph") or r["tok_s"], delta=r["delta"], val_loss=r["val_loss"], gpu=E["gpu"])


def select(D: dict) -> list[int]:
    """Prompts where every model's continuation is well-formed; three where every quantized model
    is identical to fp16 (quantization invisible) and three where int4 GPTQ diverges earliest
    while staying well-formed (divergence is not degradation). Sorted by prompt length."""
    rs = D["results"]
    ok = [i for i, r in enumerate(rs) if all(p["well_formed"] for p in r["per"].values())]
    quant = [m for m in D["models"] if m != "fp16"]
    all_same = [i for i in ok if all(rs[i]["per"][m]["identical"] for m in quant)]
    diverge = sorted([i for i in ok if not rs[i]["per"]["int4-g128 GPTQ"]["identical"]],
                     key=lambda i: rs[i]["per"]["int4-g128 GPTQ"]["prefix"])
    kept = all_same[:3] + [i for i in diverge if i not in all_same[:3]][:3]
    if len(kept) < 6:
        kept += [i for i in ok if i not in kept][:6 - len(kept)]
    return sorted(kept[:6], key=lambda i: rs[i]["prompt_tokens"])


# --------------------------------------------------------------------------- rendering
def layout_tokens(tokens: list[str], f, x0: int, max_w: int, lh: int) -> list[tuple[int, int, str]]:
    """Greedy token wrap: (x, line, token) per token, so any prefix draws on the final layout."""
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    out, x, line = [], x0, 0
    for t in tokens:
        w = d.textlength(t, font=f)
        if x + w > x0 + max_w and x > x0:
            x, line = x0, line + 1
            t = t.lstrip(" ") or t
            w = d.textlength(t, font=f)
        out.append((x, line, t))
        x += w
    return out


class PromptBlock:
    """One prompt: an amber prompt line, then one row per model with the label, byte / Δ / tok/s tag,
    and the continuation whose tokens that differ from fp16's at the same position are highlighted."""

    def __init__(self, r: dict, metas: dict, model_names: list[str], width: int, text_size: int = 13):
        self.r, self.metas, self.names, self.W = r, metas, model_names, width
        self.f_text = font(text_size, bold=True, mono=True)
        self.f_lab = font(14, bold=True)
        self.f_tag = font(12, bold=False, mono=True)
        self.lh = text_size + 5
        self.label_w = 205
        self.gap, self.pad = 12, 8
        self.text_x = self.gap + self.label_w + self.pad
        self.text_w = width - self.text_x - self.gap - self.pad
        self.layouts = {m: layout_tokens(r["per"][m]["tokens"], self.f_text, 0, self.text_w, self.lh) for m in model_names}
        # text lines + one line for the verdict, right-aligned under the text
        self.rows_h = {m: (max(1, (self.layouts[m][-1][1] + 1 if self.layouts[m] else 1)) + 1) * self.lh + 2 * self.pad for m in model_names}
        self.prompt_h = 24
        self.H = self.prompt_h + sum(self.rows_h.values()) + 4 * (len(model_names) - 1) + 8

    def draw(self, d: ImageDraw.ImageDraw, x0: int, y0: int, k: int) -> None:
        r = self.r
        d.rectangle([x0 + self.gap, y0 + 3, x0 + self.gap + 4, y0 + self.prompt_h - 5], fill=INPUT_COLOR)
        d.text((x0 + self.gap + 12, y0 + 1), "\u201c" + r["prompt"] + "\u201d", fill=INPUT_COLOR, font=self.f_lab)
        y = y0 + self.prompt_h
        ref = r["per"]["fp16"]["tokens"]
        for m in self.names:
            p = r["per"][m]
            h = self.rows_h[m]
            color = MODEL_COLORS[m]
            d.rounded_rectangle([x0 + self.gap, y, x0 + self.W - self.gap, y + h], radius=6, fill=PANEL,
                                outline=color if m != "fp16" else (70, 76, 88))
            d.text((x0 + self.gap + self.pad, y + self.pad - 1), m, fill=color, font=self.f_lab)
            meta = self.metas[m]
            tag = f"{meta['model_mb']:.1f} MB"
            if meta.get("delta") is not None:
                tag += f"  \u0394{meta['delta']:+.3f}"
            if meta.get("tok_s"):
                tag += f"  {meta['tok_s']:.0f} tok/s"
            d.text((x0 + self.gap + self.pad, y + self.pad + 17), tag, fill=DIM, font=self.f_tag)
            shown = p["tokens"][:k]
            for i, (tx, line, t) in enumerate(self.layouts[m][:len(shown)]):
                px, py = x0 + self.text_x + tx, y + self.pad + line * self.lh
                differs = m != "fp16" and (i >= len(ref) or ref[i] != p["tokens"][i])
                if differs:
                    w = d.textlength(t, font=self.f_text)
                    d.rectangle([px - 1, py, px + w + 1, py + self.lh - 2], fill=DIFF_BG)
                    d.text((px, py), t, fill=DIFF_FG, font=self.f_text)
                else:
                    d.text((px, py), t, fill=FG, font=self.f_text)
            if k >= len(p["tokens"]):
                verdict = "identical to fp16 \u2713" if p["identical"] else f"first {p['prefix']} tokens identical, then diverges"
                if m == "fp16":
                    verdict = f"{len(p['tokens'])} greedy tokens"
                if not p["well_formed"]:
                    verdict += "   (fails the text check)"
                d.text((x0 + self.W - self.gap - self.pad, y + h - self.pad - self.lh + 3), verdict,
                       fill=color if (p["identical"] or m == "fp16") else DIFF_FG, font=self.f_tag, anchor="ra")
            y += h + 4


def save_gif(path: Path, frames: list[Image.Image], durs: list[int]) -> None:
    picks = frames[::max(1, len(frames) // 10)]
    sheet = Image.new("RGB", (picks[0].width, picks[0].height * len(picks)))
    for i, pck in enumerate(picks):
        sheet.paste(pck, (0, i * picks[0].height))
    pal = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
    print(f"wrote {path.relative_to(ROOT)}  {len(frames)} frames, {sum(durs) / 1000:.1f} s, {frames[0].width}x{frames[0].height}, "
          f"{path.stat().st_size / 1e6:.2f} MB")


def render_single(r: dict, D: dict, path: Path, fps: int = 8, tokens_per_frame: int = 1) -> None:
    W = 1000
    names = [m for m in D["models"]]
    blk = PromptBlock(r, D["metas"], names, W)
    n_tok = max(len(r["per"][m]["tokens"]) for m in names)
    quant = [m for m in names if m != "fp16"]
    n_same = sum(r["per"][m]["identical"] for m in quant)
    verdict = (f"{len(names) - 1} quantized models, greedy, {D['max_new']} new tokens each; {n_same}/{len(quant)} token-identical to fp16; "
               f"red = token differs from the fp16 token at that position; tokens shown at a fixed rate (speeds in the tags)")
    banner = io_banner(W, r["prompt"], verdict, size=17)
    frames, durs = [], []
    for k in range(0, n_tok + 1, tokens_per_frame):
        im = Image.new("RGB", (W, blk.H + 8), BG)
        blk.draw(ImageDraw.Draw(im), 0, 6, k)
        frames.append(with_banner(im, banner))
        durs.append(int(1000 / fps))
    if (n_tok % tokens_per_frame) != 0:
        im = Image.new("RGB", (W, blk.H + 8), BG)
        blk.draw(ImageDraw.Draw(im), 0, 6, n_tok)
        frames.append(with_banner(im, banner))
        durs.append(int(1000 / fps))
    durs[-1] = 2500
    save_gif(path, frames, durs)


def render_gallery(kept: list[dict], D: dict, path: Path, fps: int = 8, tokens_per_frame: int = 2) -> None:
    W = 1000
    names = [m for m in GALLERY_MODELS if m in D["models"]]
    blocks = [PromptBlock(r, D["metas"], names, W, text_size=12) for r in kept]
    quant = [m for m in names if m != "fp16"]
    rates = {m: np.mean([r["per"][m]["identical"] for r in D["results"]]) for m in quant}
    f_foot, f_big = font(13, bold=True), font(16, bold=True)
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))

    def wrap(text: str, f, max_w: int = W - 32) -> list[str]:     # measured wrapping so the footer never clips
        lines, cur = [], ""
        for word in text.split(" "):
            cand = f"{cur} {word}".strip()
            if cur and probe.textlength(cand, font=f) > max_w:
                lines.append(cur)
                cur = word
            else:
                cur = cand
        return lines + [cur]

    big_lines = wrap(f"token-identical to fp16 over {len(D['results'])} prompts:   " +
                     "   \u00b7   ".join(f"{m} {rates[m]:.0%}" for m in quant), f_big)
    small_lines = wrap("greedy decoding; agreement = all 32 tokens equal; every shown continuation passes the valid-word and "
                       "no-repeated-3-gram checks; modules/16_quant/make_showcase.py", f_foot)
    foot_h = 10 + 24 * len(big_lines) + 18 * len(small_lines) + 6
    H = 8 + sum(b.H + 6 for b in blocks) + foot_h
    banner = io_banner(W, f"{len(kept)} TinyStories prompts (amber), greedy, {D['max_new']} new tokens each",
                       "fp16 base model vs int8 vs int4-g128 GPTQ vs FP8 W8A8; a red token differs from the fp16 token at "
                       "that position; tags give model bytes, Δ val loss and batch-1 decode tok/s (CUDA graphs)", size=17, quote=False)
    n_tok = max(len(r["per"][m]["tokens"]) for r in kept for m in names)
    frames, durs = [], []
    ks = list(range(0, n_tok + 1, tokens_per_frame))
    if ks[-1] != n_tok:
        ks.append(n_tok)
    for k in ks:
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        y = 8
        for b in blocks:
            b.draw(d, 0, y, k)
            y += b.H + 6
        if k >= n_tok:
            yy = y + 12
            for line in big_lines:
                d.text((W // 2, yy), line, fill=OUTPUT_COLOR, font=f_big, anchor="mm")
                yy += 24
            for line in small_lines:
                d.text((W // 2, yy), line, fill=DIM, font=f_foot, anchor="mm")
                yy += 18
        else:
            d.text((W // 2, y + 12), f"token {k} / {n_tok}", fill=DIM, font=f_foot, anchor="mm")
        frames.append(with_banner(im, banner))
        durs.append(int(1000 / fps))
    durs[-1] = 3000
    save_gif(path, frames, durs)


def write_md(D: dict, kept_idx: list[int]) -> None:
    rs = D["results"]
    quant = [m for m in D["models"] if m != "fp16"]
    n = len(rs)
    L = ["# Module 16 showcase: what was kept and why", "",
         f"{n} TinyStories prompts, each continued greedily for {D['max_new']} new tokens by the fp16 base model and by "
         f"{len(quant)} quantized versions of it ({', '.join(quant)}), the released checkpoints under `data/quant/ckpt/`. "
         f"Measured on {D['device']}; greedy decoding is deterministic, so the device only matters through fp16-vs-fp32 "
         f"rounding of the reference (on CPU the reference runs in fp32).", "",
         "**Checks.** (a) *agreement*: the quantized continuation's token ids equal the fp16 model's for all 32 tokens; "
         "the *prefix* is the number of tokens before the first difference. (b) *valid words*: at least 95% of the words "
         "occur in the TinyStories validation split. (c) *no repeated word 3-gram*. (b) and (c) decide whether a "
         "continuation is well-formed; (a) is the headline, reported per format. A divergence that stays well-formed "
         "is a different story, not a broken one; a divergence that fails (b) or (c) is damage.", ""]
    L += ["## Agreement with the fp16 model, per format", "",
          "| model | model MB | Δ val loss | tok/s (batch 1, CUDA graphs) | token-identical (32 tok) | mean exact prefix | well-formed (b and c) |",
          "|---|---|---|---|---|---|---|"]
    for m in quant:
        meta = D["metas"][m]
        ident = np.mean([r["per"][m]["identical"] for r in rs])
        pref = np.mean([r["per"][m]["prefix"] / max(1, len(r["per"]["fp16"]["tokens"])) for r in rs])
        wf = np.mean([r["per"][m]["well_formed"] for r in rs])
        L.append(f"| {m} | {meta['model_mb']:.1f} | {meta['delta']:+.4f} | {meta['tok_s']:.0f} | {ident:.0%} ({int(round(ident * n))}/{n}) | "
                 f"{pref:.0%} | {wf:.0%} |" if meta.get("delta") is not None else
                 f"| {m} | {meta['model_mb']:.1f} | – | – | {ident:.0%} ({int(round(ident * n))}/{n}) | {pref:.0%} | {wf:.0%} |")
    wf_fp16 = np.mean([r["per"]["fp16"]["well_formed"] for r in rs])
    L += ["", f"The fp16 model's own continuations are well-formed on {wf_fp16:.0%} of the prompts (the text checks catch the "
          f"base model's repetition loops too; they are not a quantization effect).", ""]
    L += ["## Kept prompts", "",
          "**Selection:** prompts where every model's continuation is well-formed; three where int4-g128 GPTQ diverges "
          "earliest, and three where all quantized models are token-identical to fp16 (when fewer than three such prompts "
          "exist, the next well-formed prompts fill the gallery). Sorted by prompt length.", "",
          "| file | prompt | " + " | ".join(f"{m} prefix" for m in quant) + " |", "|---|---|" + "---|" * len(quant)]
    for k, i in enumerate(kept_idx):
        r = rs[i]
        L.append(f"| showcase_{k}.gif | {r['prompt']} | " + " | ".join(
            "identical" if r["per"][m]["identical"] else f"{r['per'][m]['prefix']}/{len(r['per']['fp16']['tokens'])}" for m in quant) + " |")
    L += ["", "Kept continuations (fp16 first; a quantized line is shown only where it differs, with `[token]` marking the first differing token):", ""]
    for k, i in enumerate(kept_idx):
        r = rs[i]
        L.append(f"- showcase_{k}: \u201c{r['prompt']}\u201d \u2192 **fp16:** {r['per']['fp16']['text'].strip()}")
        for m in quant:
            p = r["per"][m]
            if not p["identical"]:
                j = p["prefix"]
                txt = "".join(p["tokens"][:j]) + "[" + "".join(p["tokens"][j:j + 1]) + "]" + "".join(p["tokens"][j + 1:])
                L.append(f"  - **{m}** (diverges at token {j}): {txt.strip()}")
    L += ["", "## All candidates", "", "| prompt | " + " | ".join(quant) + " |", "|---|" + "---|" * len(quant)]
    for r in rs:
        cells = []
        for m in quant:
            p = r["per"][m]
            c = "identical" if p["identical"] else f"{p['prefix']}"
            if not p["well_formed"]:
                c += " (fails text check)"
            cells.append(c)
        L.append(f"| {r['prompt']} | " + " | ".join(cells) + " |")
    L += ["", "Cells: `identical` = all 32 greedy tokens equal the fp16 model's; a number = tokens before the first difference.", ""]
    L += ["## Worst divergences per format (shortest exact prefix), verbatim", ""]
    for m in quant:
        worst = sorted(rs, key=lambda r: r["per"][m]["prefix"])[:2]
        for r in worst:
            p = r["per"][m]
            why = []
            if p["valid_rate"] < MIN_VALID:
                why.append(f"valid words {p['valid_rate']:.0%}")
            if p["reps"]:
                why.append("repeated 3-gram: " + "; ".join(f"'{g}' x{c}" for g, c in p["reps"].items()))
            L.append(f"- **{m}**, \u201c{r['prompt']}\u201d, diverges at token {p['prefix']}: fp16 \u201c{r['per']['fp16']['text'].strip()}\u201d "
                     f"| quantized \u201c{p['text'].strip()}\u201d" + (f" ({'; '.join(why)})" if why else " (well-formed)"))
    (OUT / "showcase.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:14]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render-only", action="store_true", help="reuse the cached measurements")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cpu, so a busy GPU is not needed)")
    a = ap.parse_args()
    if a.render_only and CACHE.exists():
        D = json.loads(CACHE.read_text())
    else:
        D = measure(a.device or "cpu")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(D))
    attach_eval_metas(D)
    OUT.mkdir(parents=True, exist_ok=True)
    kept_idx = select(D)
    kept = [D["results"][i] for i in kept_idx]
    for k, r in enumerate(kept):
        render_single(r, D, OUT / f"showcase_{k}.gif")
    render_gallery(kept, D, OUT / "showcase_gallery.gif")
    write_md(D, kept_idx)


if __name__ == "__main__":
    main()
