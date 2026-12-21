"""Pick verifiable Module 14 samples and render them as prompt → token-by-token fill → judged image GIFs.

Generates one image per prompt for ≥100 held-out COCO val captions plus a colour-template subset with the
released unified checkpoint (fixed seeds), captions every sample with Module 2's VLM (the judge), scores the
judge caption against the prompt (shared content words, main-noun match), measures a sharpness proxy, and
writes:

  modules/14_arimg/samples/showcase_<k>.gif       one example: prompt (amber), raster fill (green), judge caption (grey)
  modules/14_arimg/samples/showcase_gallery.gif   a grid of the kept examples for the README
  modules/14_arimg/samples/showcase.md            what was kept and why, pass rates, worst cases

    python modules/14_arimg/make_showcase.py            # GPU (~3 min on one H200)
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

from nano_everything.arimg import reference as R  # noqa: E402
from nano_everything.arimg.train import (  # noqa: E402
    TOK_CKPT, UNI_CKPT, Coco64, Judge, _text_tokenizer, fill_frames, load_tokenizer, load_unified, template_prompts,
)
from nano_everything.core.media_labels import BG, DIM, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.paths import require_ckpt, set_threads  # noqa: E402

OUT = ROOT / "modules" / "14_arimg" / "samples"
N_VAL_PROMPTS, CFG, TOP_K, SEED, FRAME_EVERY = 120, 3.0, 0, 0, 8
JUDGE_COLOR = (170, 176, 190)


@torch.no_grad()
def generate(model, tok, prompts: list[str], device, batch: int = 60) -> torch.Tensor:
    """Codes ``(N, grid²)`` for every prompt; seed = SEED + prompt index so each sample is reproducible alone."""
    ttok = _text_tokenizer()
    ids, mask = R.pack_text([ttok.encode(p) for p in prompts], model.cfg.max_text_len, model.cfg.pad_id)
    out = []
    for s in range(0, len(prompts), batch):
        g = torch.Generator(device=device).manual_seed(SEED + s)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(R.generate_codes(model, ids[s:s + batch].to(device), mask[s:s + batch].to(device), CFG, 1.0, TOP_K, 1.0, g))
    return torch.cat(out)


def u8(t: torch.Tensor) -> np.ndarray:
    return ((t.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


# ----------------------------------------------------------------------------- rendering
def wrap(d: ImageDraw.ImageDraw, text: str, f, max_w: int, max_lines: int = 2) -> list[str]:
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


def tile(r: dict, frame: np.ndarray, scale: int, done: bool, label_size: int = 14) -> Image.Image:
    """prompt (amber) | the image filling in (green frame) | judge caption (grey) + score (green)."""
    f_cap, f_lab = font(label_size, bold=True), font(label_size - 1)
    side = frame.shape[0] * scale
    W = side + 2 * 8
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    p_lines = wrap(probe, r["prompt"], f_cap, W - 16)
    j_lines = wrap(probe, f"judge: {r['judge']}" if done else "judge: …", f_lab, W - 16)
    top = 6 + len(p_lines) * (label_size + 4) + 6
    bottom = 6 + len(j_lines) * (label_size + 3) + 2 * (label_size + 4) + 4
    im = Image.new("RGB", (W, top + side + bottom), BG)
    d = ImageDraw.Draw(im)
    for i, ln in enumerate(p_lines):
        d.text((8, 6 + i * (label_size + 4)), ln, fill=INPUT_COLOR, font=f_cap)
    pic = Image.fromarray(frame).resize((side, side), Image.NEAREST)
    im.paste(pic, (8, top))
    d.rectangle([8, top, 8 + side - 1, top + side - 1], outline=OUTPUT_COLOR, width=3)
    y = top + side + 6
    for ln in j_lines:
        d.text((8, y), ln, fill=JUDGE_COLOR if done else DIM, font=f_lab)
        y += label_size + 3
    if done:
        d.text((8, y + 2), f"shares: {', '.join(r['shared'][:3])}", fill=OUTPUT_COLOR, font=f_lab)
        d.text((8, y + 2 + label_size + 4), f"prec {r['cw_precision']:.2f} · sharp {r['sharp']:.3f}",
               fill=OUTPUT_COLOR, font=f_lab)
    else:
        d.text((8, y + 2), f"{r['k']} / {r['n_tokens']} tokens", fill=DIM, font=f_lab)
    return im


def pad_to(ims: list[Image.Image]) -> list[Image.Image]:
    H = max(i.height for i in ims)
    out = []
    for i in ims:
        c = Image.new("RGB", (i.width, H), BG)
        c.paste(i, (0, 0))
        out.append(c)
    return out


def save_gif(path: Path, frames: list[Image.Image], duration=70, hold_last=3000):
    durs = [duration] * len(frames)
    durs[0] = 400
    durs[-1] = hold_last
    q = [f.quantize(colors=128, method=Image.MEDIANCUT) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False)


def render_single(r: dict, path: Path, scale: int = 4):
    n = len(r["frames"])
    frames = []
    for i, fr in enumerate(r["frames"]):
        rr = dict(r, k=min((i + 1) * FRAME_EVERY, r["n_tokens"]))
        frames.append(tile(rr, fr, scale, done=i == n - 1, label_size=16))
    frames = pad_to(frames)
    banner = io_banner(frames[0].width, r["prompt"], f"{r['n_tokens']} VQ tokens in raster order → 64x64; judge: “{r['judge']}”",
                       size=15)
    save_gif(path, [with_banner(f, banner) for f in frames])


def render_gallery(rs: list[dict], path: Path, cols: int = 4, scale: int = 3):
    n_frames = len(rs[0]["frames"])
    pad = 10
    frames_out = []
    for fi in range(n_frames):
        tiles = []
        for r in rs:
            rr = dict(r, k=min((fi + 1) * FRAME_EVERY, r["n_tokens"]))
            tiles.append(tile(rr, r["frames"][fi], scale, done=fi == n_frames - 1))
        tiles = pad_to(tiles)
        tw, th = tiles[0].size
        rows = (len(rs) + cols - 1) // cols
        foot = 26
        W, H = cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad + foot
        sheet = Image.new("RGB", (W, H), BG)
        for i, t in enumerate(tiles):
            sheet.paste(t, (pad + (i % cols) * (tw + pad), pad + (i // cols) * (th + pad)))
        d = ImageDraw.Draw(sheet)
        k = min((fi + 1) * FRAME_EVERY, rs[0]["n_tokens"])
        d.rectangle([pad, H - foot + 4, W - pad, H - foot + 10], fill=(40, 46, 56))
        d.rectangle([pad, H - foot + 4, pad + int((W - 2 * pad) * k / rs[0]["n_tokens"]), H - foot + 10], fill=OUTPUT_COLOR)
        d.text((W - pad, H - foot + 12), f"image token {k} / {rs[0]['n_tokens']}", fill=DIM, font=font(14, bold=True), anchor="ra")
        frames_out.append(sheet)
    # equalise heights across frames (judge text appears on the last one)
    frames_out = pad_to(frames_out)
    banner = io_banner(frames_out[0].width,
                       "a COCO caption the model never saw (amber)",
                       "256 VQ tokens decoded left-to-right, top-to-bottom (green); below each: what Module 2's VLM says the picture shows",
                       size=17, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames_out])


# ----------------------------------------------------------------------------- selection
def main():
    set_threads()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_unified(str(require_ckpt("arimg", "unified.pt", UNI_CKPT)), device)
    tok, tck = load_tokenizer(str(require_ckpt("arimg", "tokenizer.pt", TOK_CKPT)), device)
    val = Coco64("val", device)
    rng = np.random.default_rng(2024)
    pick = rng.choice(len(val), N_VAL_PROMPTS, replace=False)
    val_prompts = [val.caption_text(val.img_caps[int(i)][0]) for i in pick]
    tpl = template_prompts()
    prompts = val_prompts + tpl
    codes = generate(model, tok, prompts, device)
    grid = model.cfg.grid
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        imgs = tok.decode(codes.view(-1, grid, grid)).float()
    judge = Judge(device)
    caps = judge.caption(imgs)
    sharp = R.sharpness(imgs).tolist()
    real = val.pixels(torch.from_numpy(pick).to(device))
    real_caps = judge.caption(real)
    real_sharp = R.sharpness(real).mean().item()
    results = []
    for i, (p, c) in enumerate(zip(prompts, caps)):
        sc = R.judge_scores(p, c)
        r = dict(idx=i, prompt=p, judge=c, sharp=sharp[i], template=i >= len(val_prompts), **sc)
        if r["template"]:
            colour, _ = R.parse_template(p)
            r["colour_ok"] = bool(R.colour_check(imgs[i:i + 1], colour).item())
        results.append(r)
    real_scores = [R.judge_scores(p, c) for p, c in zip(val_prompts, real_caps)]

    val_rs = [r for r in results if not r["template"]]
    tpl_rs = [r for r in results if r["template"]]
    passed = [r for r in val_rs if r["noun_match"]]
    # 8 diverse examples: distinct main nouns, best content-word precision then sharpness
    kept, seen = [], set()
    for r in sorted(passed, key=lambda r: (-r["cw_precision"], -r["sharp"])):
        noun = R.main_noun(r["prompt"])
        if noun in seen:
            continue
        seen.add(noun)
        kept.append(r)
        if len(kept) == 8:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    for r in kept:
        r["frames"] = fill_frames(tok, codes[r["idx"]], grid, FRAME_EVERY, tok.cfg.factor)
        r["n_tokens"] = grid * grid
    lines = ["# Module 14 showcase: what was kept and why", "",
             f"{len(prompts)} prompts → one sample each with the released unified checkpoint (step {ck['step']}; tokenizer "
             f"step {tck['step']}, codebook {tok.cfg.codebook_size}), cfg {CFG:g}, temperature 1, seed = {SEED} + batch offset: "
             f"{len(val_prompts)} held-out COCO val2017 captions (first caption of {N_VAL_PROMPTS} random images) and "
             f"{len(tpl)} colour-template prompts (`a <colour> <noun>`). Every sample was captioned by Module 2's VLM "
             "(the judge, fed the 64x64 sample upsampled to 224) and the judge's caption was scored against the prompt.", "",
             "Selection: a val-caption sample **passes** when the judge's caption contains the prompt's main noun "
             "(`main_noun`: the first COCO-style object/scene noun of the prompt). Among the passes, one example per main noun, "
             "ranked by the fraction of the prompt's content words the judge repeated (`cw_precision`), then by the sharpness "
             "proxy; the top 8 are kept. The judge is itself imperfect (BLEU-1 0.62 on real 224-px photos, less on upsampled "
             "64-px images), so the pass rate below is a lower bound on what a human would accept and an upper bound on "
             "nothing; the real-photo row says how often the judge recovers the main noun when the picture is real.", "",
             "| file | prompt | judge caption | shared content words | precision | sharpness |",
             "|---|---|---|---|---|---|"]
    for k, r in enumerate(kept):
        name = f"showcase_{k}.gif"
        render_single(r, OUT / name)
        lines.append(f"| {name} | {r['prompt']} | {r['judge']} | {', '.join(r['shared'])} | {r['cw_precision']:.2f} | {r['sharp']:.3f} |")
        print(lines[-1])
    if kept:
        render_gallery(kept, OUT / "showcase_gallery.gif")
    n_val = len(val_rs)
    nm = sum(r["noun_match"] for r in val_rs)
    cwp = float(np.mean([r["cw_precision"] for r in val_rs]))
    real_nm = sum(s["noun_match"] for s in real_scores)
    real_cwp = float(np.mean([s["cw_precision"] for s in real_scores]))
    shuffled = [R.judge_scores(val_prompts[(i + 1) % n_val], caps[i]) for i in range(n_val)]
    sh_nm = sum(s["noun_match"] for s in shuffled)
    sh_cwp = float(np.mean([s["cw_precision"] for s in shuffled]))
    t_nm = sum(r["noun_match"] for r in tpl_rs)
    t_col = sum(r["colour_ok"] for r in tpl_rs)
    lines += ["",
              f"Across the {n_val} val-caption samples: main noun recovered by the judge {nm}/{n_val} ({100 * nm / n_val:.0f}%), "
              f"mean content-word precision {cwp:.2f}, mean sharpness {np.mean([r['sharp'] for r in val_rs]):.3f}. "
              f"Baselines on the same prompts: the **real photo** of each caption gets its main noun recovered {real_nm}/{n_val} "
              f"({100 * real_nm / n_val:.0f}%) with precision {real_cwp:.2f} and sharpness {real_sharp:.3f} (the judge's ceiling at 64 px); "
              f"scoring each sample against the **wrong (shifted) prompt** gives {sh_nm}/{n_val} ({100 * sh_nm / n_val:.0f}%) and "
              f"precision {sh_cwp:.2f} (chance).", "",
              f"Across the {len(tpl_rs)} colour-template prompts: colour check passed {t_col}/{len(tpl_rs)} "
              f"({100 * t_col / len(tpl_rs):.0f}%), noun recovered by the judge {t_nm}/{len(tpl_rs)} "
              f"({100 * t_nm / len(tpl_rs):.0f}%).", "",
              "Honest reading: at 64x64 with a 27M-parameter unified model (a 4-layer, 512-wide LM) the samples get the colour palette and the "
              "coarse layout of the caption (sky above, grass or road below, a blob of the right colour in the middle) and "
              "rarely a recognisable object; the judge most often agrees on scene nouns (street, field, beach, water, snow, "
              "grass, table) and on large animals or vehicles, and the kept examples are the model's good side.", "",
              "Worst val-caption samples (judge caption shares nothing with the prompt):", ""]
    worst = sorted([r for r in val_rs if not r["shared"]], key=lambda r: r["sharp"])[:6]
    for r in worst:
        lines.append(f"- “{r['prompt']}” → judge: “{r['judge']}” (sharpness {r['sharp']:.3f})")
    lines += ["", "Template prompts the colour check failed:", ""]
    for r in [r for r in tpl_rs if not r["colour_ok"]][:8]:
        lines.append(f"- “{r['prompt']}” → judge: “{r['judge']}”")
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    json.dump([{k: v for k, v in r.items() if k != "frames"} for r in results], open(OUT / "showcase_scores.json", "w"), indent=1)
    print("\n".join(lines[-22:]))


if __name__ == "__main__":
    main()
