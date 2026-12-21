"""Pick valid Module 13 continuations and render the six variants side by side as a labelled GIF.

Runs the same TinyStories prompts through every released attention-variant checkpoint
(``data/attn/ckpt/{mha,gqa,mla,swa,gdn,hybrid}.pt``) with the same seed, scores every
continuation objectively, and writes:

  modules/13_attn/results/showcase_gallery.gif  one prompt that every variant passed, the six continuations
                                          streaming token by token in a 2×3 grid, each tile showing the
                                          variant's validation loss and inference-cache bytes per token
  modules/13_attn/results/cache_vs_context.png  cache bytes vs context length for the six variants (log-log)
  modules/13_attn/results/showcase.md           pass rates per variant, what was kept and why, worst outputs

Checks per sample (the first and third decide pass/fail, as in Module 9's showcase):
  (a) valid-word rate: share of words in the continuation that occur in the TinyStories
      validation split (decoded from data/dlm/tinystories_valid_ids.npy)
  (b) mean per-token NLL of the sampled tokens under the model that produced them (untempered)
  (c) no word 3-gram occurs twice in the continuation (degenerate loops fail)

    python modules/13_attn/make_showcase.py            # GPU if available
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.attn import train as AT  # noqa: E402
from nano_everything.attn.reference import cache_bytes, generate  # noqa: E402
from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.modules import Tokenizer  # noqa: E402
from nano_everything.core.paths import ckpt_path, data_dir, set_threads  # noqa: E402

OUT = ROOT / "modules" / "13_attn" / "results"
EOS = "<|endoftext|>"
MAX_NEW = 40
TEMPERATURE, TOP_P = 0.7, 0.9
SEEDS = (0, 1)
MIN_VALID = 0.95
VARIANTS = ("mha", "gqa", "mla", "swa", "gdn", "hybrid")
LABEL = {"mha": "MHA (16 KV heads)", "gqa": "GQA (4 KV heads)", "mla": "MLA (d_c 128 + RoPE 16)",
         "swa": "Sliding window W=64", "gdn": "Gated DeltaNet", "hybrid": "Hybrid 3 GDN : 1 GQA"}
# fixed categorical order (dark-surface steps of the validated default palette), one hue per variant
SERIES = {"mha": "#338ced", "gqa": "#e76624", "mla": "#00a888", "swa": "#d28e05", "gdn": "#e24d8b",
          "hybrid": "#0aac23"}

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
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


# --------------------------------------------------------------------------- scoring
def tinystories_words(tok: Tokenizer) -> set[str]:
    ids = np.load(data_dir("dlm") / "tinystories_valid_ids.npy", mmap_mode="r")
    text = b"".join(tok.vocab[int(i)] for i in np.asarray(ids)).decode("utf-8", errors="replace")
    return {w.lower() for w in WORD_RE.findall(text)}


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def repeated_trigrams(ws: list[str]) -> dict[str, int]:
    c = Counter(" ".join(ws[i:i + 3]) for i in range(len(ws) - 2))
    return {g: n for g, n in c.items() if n >= 2}


@torch.no_grad()
def run_one(model, tok, vocab: set[str], prompt: str, seed: int, device: str) -> dict:
    ids = torch.tensor([tok.encode(prompt)], device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    out, caches = generate(model, ids, MAX_NEW, TEMPERATURE, TOP_P, eos_id=tok.encode(EOS)[0], generator=gen)
    new = out[0, ids.shape[1]:].tolist()
    if new and new[-1] == tok.encode(EOS)[0]:
        new = new[:-1]
    full = torch.tensor([ids[0].tolist() + new], device=device)
    lp = torch.log_softmax(model(full)[0, ids.shape[1] - 1:-1].float(), -1)
    nll = (-lp.gather(-1, full[0, ids.shape[1]:, None]).squeeze(-1)).tolist() if new else []
    cont = tok.decode(new)
    ws = words(cont)
    valid = [w in vocab for w in ws]
    rate = sum(valid) / max(1, len(valid))
    reps = repeated_trigrams(ws)
    return dict(prompt=prompt, seed=seed, ids=ids[0].tolist(), new=new, cont=cont,
                nll=float(np.mean(nll)) if nll else float("nan"), valid_rate=rate,
                bad_words=[w for w, ok in zip(ws, valid) if not ok], reps=reps,
                max_rep=max(reps.values(), default=1), ok=(rate >= MIN_VALID and not reps and len(new) >= 8),
                cache_bytes=caches.num_bytes(), n_total=len(ids[0]) + len(new))


# --------------------------------------------------------------------------- rendering
def layout_tokens(d: ImageDraw.ImageDraw, toks: list[str], f, x0: int, y0: int, max_w: int, lh: int):
    """Word-wrapped token cells at their FINAL positions, so text never reflows while streaming."""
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


def hex_rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def tile_frame(variant: str, r: dict, meta: dict, t: int, W: int, H: int, max_bpt: float, text_size: int = 15) -> Image.Image:
    """One variant after ``t`` tokens are visible: header (name, val loss, cache B/token), the text,
    and a log-scale bar of cache bytes per token relative to the largest variant."""
    toks = [TOK.decode([i]) for i in r["ids"] + r["new"]]
    n_p = len(r["ids"])
    f = font(text_size, bold=True)
    f_head = font(14, bold=True)
    f_small = font(12, bold=True)
    lh = text_size + 6
    pad = 10
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    col = hex_rgb(SERIES[variant])
    d.rectangle([0, 0, W - 1, 3], fill=col)
    d.text((pad, 8), LABEL[variant], fill=FG, font=f_head)
    bpt = meta["bpt"]
    d.text((pad, 26), f"val loss {meta['val_loss']:.3f}   ·   cache {bpt:,.0f} B/token", fill=DIM, font=f_small)
    cells, text_end = layout_tokens(d, toks, f, pad, 46, W - 2 * pad, lh)
    for i, (x, y, s) in enumerate(cells):
        if i >= t:
            break
        c = INPUT_COLOR if i < n_p else OUTPUT_COLOR
        if i == t - 1 and i >= n_p:
            w = int(d.textlength(s, font=f))
            d.rounded_rectangle([x - 1, y - 1, x + w + 1, y + lh - 3], radius=3, fill=OUTPUT_COLOR)
            c = (12, 14, 18)
        d.text((x, y), s, fill=c, font=f)
    # cache bar: linear, the largest variant (MHA) is the full bar, so a 7x smaller cache is a 7x shorter bar
    # (GDN's fixed state is drawn at its 256-token amortised value)
    by = H - 22
    d.text((pad, by - 2), "cache/token", fill=DIM, font=f_small)
    bx0, bx1 = pad + 92, W - pad
    d.rectangle([bx0, by, bx1, by + 10], fill=(26, 30, 38))
    frac = bpt / max_bpt
    d.rectangle([bx0, by, bx0 + max(3, int(frac * (bx1 - bx0))), by + 10], fill=col)
    if frac < 1:
        d.text((bx1, by - 2), f"{frac:.0%} of MHA", fill=DIM, font=f_small, anchor="ra")
    else:  # label sits on the full bar: dark ink on the bright fill
        d.text((bx1 - 4, by - 2), "MHA = 100%", fill=(12, 14, 18), font=f_small, anchor="ra")
    return im


def save_gif(path: Path, frames: list[Image.Image], duration=110, hold_last=2500):
    durs = [duration] * len(frames)
    durs[0] = max(duration, 700)
    durs[-1] = hold_last
    pal = frames[-1].quantize(colors=128, method=Image.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False)


def render_gallery(rs: dict[str, dict], metas: dict[str, dict], path: Path, cols: int = 2, tile_w: int = 480, tile_h: int = 200):
    variants = [v for v in VARIANTS if v in rs]
    Tmax = max(len(rs[v]["new"]) for v in variants)
    max_bpt = max(metas[v]["bpt"] for v in variants)
    rows = (len(variants) + cols - 1) // cols
    pad = 12
    W, H = cols * tile_w + (cols + 1) * pad, rows * tile_h + (rows + 1) * pad
    frames = []
    for s in range(Tmax + 1):
        sheet = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(sheet)
        for i, v in enumerate(variants):
            r = rs[v]
            t = len(r["ids"]) + min(s, len(r["new"]))
            tile = tile_frame(v, r, metas[v], t, tile_w, tile_h, max_bpt)
            x, y = pad + (i % cols) * (tile_w + pad), pad + (i // cols) * (tile_h + pad)
            d.rounded_rectangle([x - 4, y - 4, x + tile_w + 3, y + tile_h + 3], radius=8, outline=(40, 46, 56), width=1)
            sheet.paste(tile, (x, y))
        frames.append(sheet)
    prompt = rs[variants[0]]["prompt"]
    banner = io_banner(W, prompt, "six mixing layers trained with the same recipe continue it (same seed); "
                       "each tile: validation loss and inference-cache bytes per token", size=17)
    save_gif(path, [with_banner(f, banner) for f in frames])


def render_cache_figure(metas: dict[str, dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ctx = np.array([256, 512, 1024, 2048, 4096, 8192, 16384, 32768])
    bg = "#0e1116"
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=130, facecolor=bg)
    ax.set_facecolor(bg)
    for v in VARIANTS:
        if v not in metas:
            continue
        ys = np.array([metas[v]["cache_fn"](int(c)) for c in ctx]) / 2**20
        ax.plot(ctx, ys, color=SERIES[v], lw=2, marker="o", ms=4)
        ax.annotate(LABEL[v].split(" (")[0], (ctx[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    color=SERIES[v], fontsize=9, va="center", fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(ctx)
    ax.set_xticklabels([f"{c // 1024}k" if c >= 1024 else str(c) for c in ctx], color="#9c9c9c")
    ax.tick_params(colors="#9c9c9c", labelsize=9)
    ax.set_xlabel("context length (tokens)", color="#efefef")
    ax.set_ylabel("inference cache per sequence (MiB, fp32)", color="#efefef")
    ax.set_title("4-layer d_model 512 model: KV / latent / state memory vs context", color="#efefef", fontsize=11)
    for s in ax.spines.values():
        s.set_color("#3a4150")
    ax.grid(True, which="major", color="#232a36", lw=0.6)
    ax.set_xlim(ctx[0] * 0.9, ctx[-1] * 3.2)
    fig.tight_layout()
    fig.savefig(path, facecolor=bg)
    plt.close(fig)
    im = Image.open(path).convert("RGB")
    banner = io_banner(im.width, "context length 256 → 32k, one sequence, fp32",
                       "cache bytes each variant must keep per layer: 2·H_kv·d_h (MHA/GQA), d_c+d_rope (MLA), "
                       "2·H·d_h·min(T, W) (SWA), a fixed H_v·d·d state (Gated DeltaNet)", size=16, quote=False)
    with_banner(im, banner).save(path)


# --------------------------------------------------------------------------- main
TOK: Tokenizer | None = None


def main():
    global TOK
    set_threads()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    TOK = tok = AT.tokenizer()
    vocab = tinystories_words(tok)
    print(f"TinyStories validation vocabulary: {len(vocab)} words")
    OUT.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict]] = {}
    metas: dict[str, dict] = {}
    for v in VARIANTS:
        p = ckpt_path("attn", f"{v}.pt")
        if not p.exists():
            print(f"[{v}] missing {p}; skipped")
            continue
        model, metrics = AT.load_model(p, device)
        L, d = len(model.layers), model.token_embeddings.weight.shape[1]
        metas[v] = {"val_loss": metrics.get("val_loss", float("nan")), "bpt": cache_bytes(model.cfg, L, d, 256) / 256,
                    "cache_fn": (lambda n, cfg=model.cfg, L=L, d=d: cache_bytes(cfg, L, d, n))}
        results[v] = []
        for prompt in PROMPTS:
            for seed in SEEDS:
                r = run_one(model, tok, vocab, prompt, seed, device)
                results[v].append(r)
                print(f"[{v:6s}] {'OK ' if r['ok'] else 'bad'} valid {r['valid_rate']:.2f} nll {r['nll']:.2f} "
                      f"reps {len(r['reps'])} | {prompt!r} s{seed}: {r['cont']!r}", flush=True)
        del model
    variants = list(results)
    # ---- pick the (prompt, seed) every variant passed, lowest mean NLL across variants
    by_key = {v: {(r["prompt"], r["seed"]): r for r in results[v]} for v in variants}
    keys = [(p, s) for p in PROMPTS for s in SEEDS]
    scored = []
    for k in keys:
        n_ok = sum(by_key[v][k]["ok"] for v in variants)
        mean_nll = float(np.mean([by_key[v][k]["nll"] for v in variants]))
        scored.append((-n_ok, mean_nll, k))
    scored.sort()
    _, _, best = scored[0]
    kept = {v: by_key[v][best] for v in variants}
    n_all = sum(kept[v]["ok"] for v in variants)
    render_gallery(kept, metas, OUT / "showcase_gallery.gif")
    render_cache_figure(metas, OUT / "cache_vs_context.png")
    json.dump({v: [{k: r[k] for k in ("prompt", "seed", "cont", "nll", "valid_rate", "ok", "reps")} for r in results[v]]
               for v in variants}, open(data_dir("attn") / "showcase_candidates.json", "w"), indent=1)
    # ---- showcase.md
    lines = ["# Module 13 showcase: what was kept and why", "",
             f"{len(PROMPTS) * len(SEEDS)} continuations per variant ({len(PROMPTS)} prompts × {len(SEEDS)} seeds, "
             f"{MAX_NEW} new tokens, temperature {TEMPERATURE}, top-p {TOP_P}, the same seed for every variant) with the "
             f"released checkpoints `data/attn/ckpt/<variant>.pt`, decoded through each variant's own inference cache "
             f"(`nano_everything.attn.reference.generate`; MLA on its absorbed path).", "",
             "A continuation **passes** when (a) at least 95% of its words occur in the TinyStories validation split and "
             "(c) no word 3-gram appears twice in it (and it is at least 8 tokens long). Per-token NLL under the model that "
             "produced it is reported, not thresholded, and is not comparable across variants as a quality measure. The "
             "gallery shows the prompt/seed pair that the most variants passed (ties broken by the lowest mean NLL across "
             "variants), so the six tiles are the same prompt and the same sampling seed.", "",
             "| variant | val loss (ctx 256) | cache B/token | pass rate | valid-word rate | median NLL | 3-gram failures | real loops (a 3-gram ×3+) |",
             "|---|---|---|---|---|---|---|---|"]
    for v in variants:
        rs = results[v]
        n_ok = sum(r["ok"] for r in rs)
        n_rep = sum(bool(r["reps"]) for r in rs)
        n_loop = sum(r["max_rep"] >= 3 for r in rs)
        lines.append(f"| {LABEL[v]} | {metas[v]['val_loss']:.3f} | {metas[v]['bpt']:,.0f} | **{n_ok}/{len(rs)}** | "
                     f"{np.mean([r['valid_rate'] for r in rs]):.1%} | {np.nanmedian([r['nll'] for r in rs]):.2f} | {n_rep} | {n_loop} |")
    lines += ["", f"**Gallery prompt:** “{best[0]}” (seed {best[1]}); {n_all} of {len(variants)} variants passed it.", "",
              "| variant | continuation | valid words | NLL (nat/tok) | passed |", "|---|---|---|---|---|"]
    for v in variants:
        r = kept[v]
        cont = r["cont"].replace("\n", " ").replace("|", "\\|").strip()
        lines.append(f"| {LABEL[v]} | {cont} | {r['valid_rate']:.0%} | {r['nll']:.2f} | {'yes' if r['ok'] else 'no'} |")
    lines += ["", "The valid-word check almost never fires at this scale (every sampled word is a TinyStories word); the "
              "repeated-3-gram check does the work, and it is strict: a phrase like “the big dog” twice in 40 tokens fails. "
              "The “real loops” column counts continuations where some 3-gram occurs three or more times.", "",
              "Worst continuations per variant (not kept), verbatim:", ""]
    for v in variants:
        worst = sorted(results[v], key=lambda r: (r["ok"], -r["max_rep"], -len(r["reps"]), r["valid_rate"], -r["nll"]))[:2]
        for r in worst:
            why = []
            if r["bad_words"]:
                why.append("not in TinyStories: " + ", ".join(f"'{w}'" for w in r["bad_words"]))
            if r["reps"]:
                why.append("repeated 3-gram: " + "; ".join(f"'{g}' x{n}" for g, n in list(r["reps"].items())[:4]))
            if not why:
                why.append("passed; lowest valid-word rate among the rest" if r["ok"] else "too short")
            cont = r["cont"].replace("\n", " ").strip()
            lines.append(f"- **{LABEL[v]}**, {r['prompt']} (seed {r['seed']}): “{cont}” — valid words {r['valid_rate']:.0%}, "
                         f"NLL {r['nll']:.2f}; {'; '.join(why)}")
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[6:6 + len(variants) + 2]))


if __name__ == "__main__":
    main()
