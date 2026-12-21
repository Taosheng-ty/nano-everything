"""Pick Module 2 captions that score well against their references and render a labelled gallery.

Captions many held-out COCO val2017 images with the released VLM checkpoint (greedy, the exact
`play` preprocessing), scores every caption against its five human references with the module's
own metric (per-image BLEU-1..4 from ``corpus_bleu`` in ``nano_everything/vlm/reference.py``), keeps the best ones that are
also well-formed sentences, and writes:

  modules/02_vlm/samples/showcase_<k>.gif      one image: photo, caption typed out, one human reference
  modules/02_vlm/samples/showcase_gallery.gif  a grid of the kept examples for the README
  modules/02_vlm/samples/showcase.md           the table of what was kept and why, pass rate, worst cases

Selection is by metric, so the gallery shows the model's good side on purpose; the unselected
draw with the misses left in stays in modules/02_vlm/samples.md.

    python modules/02_vlm/make_showcase.py            # GPU if available; --fresh ignores the caption cache
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.modules import Tokenizer  # noqa: E402
from nano_everything.core.paths import data_dir  # noqa: E402
from nano_everything.vlm.train import (  # noqa: E402
    DEFAULT_COCO, DEFAULT_DATA, TS_MERGES, TS_VOCAB, _image_to_patches, _resize_center_crop, center_crop, load_trained,
)

OUT = ROOT / "modules" / "02_vlm" / "samples"
CACHE = data_dir("vlm") / "showcase_candidates.json"
REF_COLOR = (170, 176, 190)
KEEP = 6
MIN_BLEU1 = 0.7          # per-image unigram precision against the 5 references (brevity-penalised)
# function words: not counted as "content" when checking repetition or overlap between kept captions
STOP = {"a", "an", "the", "of", "on", "in", "with", "and", "at", "to", "is", "are", "its", "it", "his", "her",
        "their", "some", "two", "that", "this", "top", "next", "front", "near", "by", "for", "from", "down", "up",
        "out", "into", "while", "as", "over", "other", "each", "there", "very", "large", "small", "big"}


# --------------------------------------------------------------------------- #
# candidates: caption N random held-out images exactly as `play` does
# --------------------------------------------------------------------------- #

@torch.no_grad()
def caption_images(n: int, seed: int, device: str, batch: int = 50) -> dict:
    meta = json.load(open(DEFAULT_DATA / "val_meta.json"))
    pick = sorted(random.Random(seed).sample(range(len(meta["files"])), n))
    vlm, cfg, targs, V = load_trained(None, "reference", device)
    tok = Tokenizer.from_files(TS_VOCAB, TS_MERGES, special_tokens=["<|endoftext|>"])
    crop = getattr(targs, "crop", 0) or 224
    size = getattr(targs, "img_size", 0) or crop
    raw = Path(DEFAULT_COCO) / "val2017"
    items = []
    for s in range(0, n, batch):
        idx = pick[s:s + batch]
        pp = [_image_to_patches(str(raw / meta["files"][i]), V, targs.patch, size, crop, False, device) for i in idx]
        patches, grid = torch.cat([p for p, _ in pp]), pp[0][1]
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            outs = vlm.generate(patches, grid, max_new_tokens=30, temperature=0.0)
        for i, o in zip(idx, outs):
            items.append(dict(index=i, file=meta["files"][i], caption=tok.decode(o).strip(), refs=meta["captions"][i]))
        print(f"  captioned {len(items)}/{n}", flush=True)
    return dict(seed=seed, n=n, size=size, crop=crop, items=items)


# --------------------------------------------------------------------------- #
# scoring: the module's metric per image, plus a well-formedness check
# --------------------------------------------------------------------------- #

def score(item: dict, V) -> None:
    hyp = V.simple_word_tokens(item["caption"])
    refs = [V.simple_word_tokens(r) for r in item["refs"]]
    b = V.corpus_bleu([hyp], [refs])
    item.update(bleu1=b["bleu1"], bleu2=b["bleu2"], bleu3=b["bleu3"], bleu4=b["bleu4"], n_words=len(hyp))
    content = [w for w in hyp if w not in STOP]
    in_refs = {w for r in refs for w in r}
    item["content_hit"] = (sum(w in in_refs for w in content) / len(content)) if content else 0.0
    item["grammatical"] = well_formed(item["caption"], hyp)
    item["ok"] = item["grammatical"] and item["bleu1"] >= MIN_BLEU1


def well_formed(text: str, toks: list[str]) -> bool:
    """A capitalised sentence of 5-20 words that ends with a period (so it was not cut off at the
    token cap), no word repeated back to back, no content word used three times."""
    words = text.split()
    if not (5 <= len(words) <= 20) or not text[0].isupper() or not text.endswith("."):
        return False
    if any(a == b for a, b in zip(toks, toks[1:])):
        return False
    c = Counter(t for t in toks if t not in STOP)
    return not c or max(c.values()) < 3


def select(items: list[dict], k: int) -> list[dict]:
    """Best per-image BLEU-2 among the passing captions, skipping near-duplicates of an already
    kept caption (content-word Jaccard >= 0.5) so the gallery shows six different scenes."""
    kept: list[dict] = []
    for it in sorted([i for i in items if i["ok"]], key=lambda i: (-i["bleu2"], -i["bleu1"])):
        words = content_words(it)
        if any(len(words & content_words(o)) / max(1, len(words | content_words(o))) >= 0.5 for o in kept):
            continue
        kept.append(it)
        if len(kept) == k:
            break
    return kept


def content_words(it: dict) -> set[str]:
    import re
    return {w for w in re.findall(r"[a-z0-9]+", it["caption"].lower()) if w not in STOP}


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #

def photo(file: str, size: int, crop: int, px: int) -> Image.Image:
    """The crop the model saw (short side -> size, centre crop -> crop), rendered at px pixels."""
    arr = _resize_center_crop(str(Path(DEFAULT_COCO) / "val2017" / file), round(size * px / crop))
    arr = center_crop(torch.from_numpy(arr)[None], px)[0].numpy()
    return Image.fromarray(arr)


def pill(d: ImageDraw.ImageDraw, x: int, y: int, label: str, color, size: int) -> int:
    f = font(size - 3, bold=True)
    w = int(d.textlength(label, font=f)) + 16
    h = size + 6
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=color)
    d.text((x + w // 2, y + h // 2), label, fill=(12, 14, 18), font=f, anchor="mm")
    return w


def wrap(d: ImageDraw.ImageDraw, text: str, f, first_w: int, rest_w: int, max_lines: int = 3) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        cand = (cur + " " + w).strip()
        limit = first_w if not lines else rest_w
        if cur and d.textlength(cand, font=f) > limit:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(".,") + "…"
    return lines


def tile(it: dict, pic: Image.Image, n_words: int, show_ref: bool, size: int = 15, text_h: int = 170) -> Image.Image:
    """photo on top; below it the OUTPUT pill + the first n_words of the caption, then (once the
    caption is complete) a grey 'a human wrote' pill + one reference, and the per-image scores."""
    W = pic.width
    im = Image.new("RGB", (W, pic.height + text_h), BG)
    im.paste(pic, (0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W - 1, pic.height - 1], outline=INPUT_COLOR, width=3)
    d.text((6, 5), "INPUT", fill=INPUT_COLOR, font=font(size - 1, bold=True))
    f = font(size, bold=True)
    lh = size + 5
    x, y = 4, pic.height + 8
    pw = pill(d, x, y, "model", OUTPUT_COLOR, size)
    words = it["caption"].split()
    shown = " ".join(words[:n_words]) + ("" if n_words >= len(words) or n_words == 0 else " ▏")
    lines = wrap(d, shown, f, W - x - pw - 10, W - 8) if n_words else [""]
    for i, ln in enumerate(lines):
        d.text((x + pw + 6 if i == 0 else x, y + i * lh), ln, fill=FG, font=f)
    y += max(1, len(lines)) * lh + 6
    if show_ref:
        pw = pill(d, x, y, "a human wrote", REF_COLOR, size)
        for i, ln in enumerate(wrap(d, it["refs"][0], f, W - x - pw - 10, W - 8)):
            d.text((x + pw + 6 if i == 0 else x, y + i * lh), ln, fill=REF_COLOR, font=f)
        sc = f"BLEU-1 {it['bleu1']:.2f}   BLEU-4 {it['bleu4']:.2f}"
        d.text((x, im.height - lh - 4), sc, fill=DIM, font=font(size - 1, bold=True))
    return im


def save_gif(path: Path, frames: list[Image.Image], durs: list[int]) -> None:
    pal = frames[-1].quantize(colors=128, method=Image.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.FLOYDSTEINBERG) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False)


def typing_schedule(kept: list[dict]) -> list[tuple[list[int], list[bool], int]]:
    """(words shown per tile, reference shown per tile, duration) for every frame: captions are
    typed one tile after another in reading order, finished tiles stay, the last frame holds."""
    n = len(kept)
    words = [0] * n
    refs = [False] * n
    sched = [(words[:], refs[:], 500)]
    for k, it in enumerate(kept):
        for w in range(1, len(it["caption"].split()) + 1):
            words[k] = w
            sched.append((words[:], refs[:], 110))
        refs[k] = True
        sched.append((words[:], refs[:], 700))
    sched[-1] = (words[:], refs[:], 1500)
    return sched


def render_gallery(kept: list[dict], pics: list[Image.Image], path: Path, cols: int = 3) -> None:
    pad = 16
    tw, th = pics[0].width, pics[0].height + 170
    rows = (len(kept) + cols - 1) // cols
    W, H = cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad
    banner = io_banner(W, "a held-out COCO val2017 photo the model never saw in training",
                       "greedy caption from the released checkpoint (grey: one of the 5 human reference captions)",
                       size=18, quote=False)
    frames, durs = [], []
    for words, refs, dur in typing_schedule(kept):
        sheet = Image.new("RGB", (W, H), BG)
        for i, (it, pic) in enumerate(zip(kept, pics)):
            sheet.paste(tile(it, pic, words[i], refs[i]), (pad + (i % cols) * (tw + pad), pad + (i // cols) * (th + pad)))
        frames.append(with_banner(sheet, banner))
        durs.append(dur)
    save_gif(path, frames, durs)


def render_single(it: dict, path: Path, size: int, crop: int) -> None:
    pic = photo(it["file"], size, crop, 420)
    margin = 12
    banner = io_banner(pic.width + 2 * margin, f"val2017/{it['file']} (held-out), {size} px short side, {crop} centre crop",
                       "caption typed as the model emits it, greedy", size=16, quote=False)
    frames, durs = [], []
    for words, refs, dur in typing_schedule([it]):
        t = tile(it, pic, words[0], refs[0], size=17, text_h=190)
        sheet = Image.new("RGB", (t.width + 2 * margin, t.height + margin), BG)
        sheet.paste(t, (margin, 0))
        frames.append(with_banner(sheet, banner))
        durs.append(dur)
    save_gif(path, frames, durs)


# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="held-out images to caption")
    ap.add_argument("--seed", type=int, default=0, help="which random held-out images")
    ap.add_argument("--fresh", action="store_true", help="ignore the cached captions and rerun the model")
    args = ap.parse_args()
    from nano_everything.vlm import reference as V

    if CACHE.exists() and not args.fresh:
        D = json.load(open(CACHE))
        print(f"using cached captions {CACHE} ({D['n']} images, seed {D['seed']})")
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        D = caption_images(args.n, args.seed, device)
        json.dump(D, open(CACHE, "w"), indent=1)
    items = D["items"]
    for it in items:
        score(it, V)
    kept = select(items, KEEP)
    OUT.mkdir(parents=True, exist_ok=True)

    pics = [photo(it["file"], D["size"], D["crop"], 300) for it in kept]
    render_gallery(kept, pics, OUT / "showcase_gallery.gif")
    for k, it in enumerate(kept):
        render_single(it, OUT / f"showcase_{k}.gif", D["size"], D["crop"])

    # ---- report
    n = len(items)
    corpus = V.corpus_bleu([V.simple_word_tokens(i["caption"]) for i in items],
                           [[V.simple_word_tokens(r) for r in i["refs"]] for i in items])
    b1 = np.array([i["bleu1"] for i in items])
    n_gram = sum(i["grammatical"] for i in items)
    n_ok = sum(i["ok"] for i in items)
    lines = ["# Module 2 showcase: what was kept and why", "",
             f"{n} held-out COCO val2017 images (random draw, seed {D['seed']}) captioned greedily with the released "
             f"checkpoint, exactly as `play` preprocesses them (short side {D['size']} px, centre crop {D['crop']}). "
             f"Each caption is scored against its 5 human references with the module's own metric "
             f"(`corpus_bleu` in `nano_everything/vlm/reference.py`, here per image). Corpus BLEU-1 / BLEU-4 over these {n}: "
             f"{corpus['bleu1']:.3f} / {corpus['bleu4']:.3f} (released 5000-image eval: 0.616 / 0.208).", "",
             f"**Selection is by metric, so this gallery shows the model's good side on purpose.** A caption passes if it is "
             f"a well-formed sentence (capitalised, 5-20 words, ends with a period so it was not cut off, no word repeated "
             f"back to back, no content word used three times) and its per-image BLEU-1 is at least {MIN_BLEU1:.1f}. "
             f"Of the passing captions the {KEEP} with the highest per-image BLEU-2 are kept, skipping any whose content "
             f"words overlap an already kept caption by half or more, so six different scenes are shown. The unselected "
             f"draw with the misses left in is `modules/02_vlm/samples.md`.", "",
             "| file | image | caption | BLEU-1 | BLEU-2 | BLEU-4 | content words in a reference |",
             "|---|---|---|---|---|---|---|"]
    for k, it in enumerate(kept):
        lines.append(f"| showcase_{k}.gif | {it['file']} | {it['caption']} | {it['bleu1']:.2f} | {it['bleu2']:.2f} | "
                     f"{it['bleu4']:.2f} | {it['content_hit']:.0%} |")
    q = np.percentile(b1, [0, 25, 50, 75, 100])
    lines += ["", f"Pass rate: {n_ok}/{n} = {n_ok / n:.0%} of all candidates pass (well-formed {n_gram}/{n}, "
                  f"BLEU-1 >= {MIN_BLEU1:.1f}: {int((b1 >= MIN_BLEU1).sum())}/{n}). "
                  f"Per-image BLEU-1 distribution: min {q[0]:.2f}, quartiles {q[1]:.2f} / {q[2]:.2f} / {q[3]:.2f}, max {q[4]:.2f}; "
                  f"{int((b1 >= 0.9).sum())} captions score 0.9 or better, {int((b1 < 0.5).sum())} score below 0.5. "
                  f"Mean caption length {np.mean([i['n_words'] for i in items]):.1f} words; "
                  f"{len({i['caption'] for i in items})}/{n} distinct captions.", "",
              "A high BLEU-1 means the words are plausible COCO caption words that appear in some reference; it does not "
              "guarantee the caption describes the picture, which is why the gallery shows the image and a reference next "
              "to each caption so the reader can judge.", "",
              "Worst candidates by per-image BLEU-1 (not kept):", ""]
    for it in sorted(items, key=lambda i: (i["bleu1"], i["bleu2"]))[:5]:
        lines.append(f"- {it['file']}: generated \"{it['caption']}\" (BLEU-1 {it['bleu1']:.2f}); a human wrote "
                     f"\"{it['refs'][0]}\" / \"{it['refs'][1]}\"")
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
