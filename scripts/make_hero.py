"""Compose docs/hero.png for the README from assets each module's reference run produced.

    python scripts/make_hero.py            # writes docs/hero.png (3 x 6 poster)
    python scripts/make_hero.py --gif      # writes docs/hero.gif (animated 3 x 6, <= 950 px wide)
    python scripts/make_hero.py --share    # docs/share/hero_6x3.* and hero_3x6.* (png, gif, mp4)

Every picture in the hero is a real output that already lives under docs/; this script
only crops, resizes, labels and draws the two data tiles (engine timing bars, diffusion
mask-and-fill) from numbers pasted out of the handouts. Re-run after samples change.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
MODULE_NUM = {t: i + 1 for i, t in enumerate(
    ["engine", "vlm", "dlm", "imggen", "video", "speech", "jepa", "decision", "moe", "omni", "audio",
     "clip", "attn", "arimg", "vla", "quant", "rvideo"])}


def asset(rel: str) -> Path:
    """`<track>_<kind>/<file>` -> modules/NN_<track>/<kind>/<file>; anything else is under docs/."""
    import re
    m = re.match(r"([a-z]+)_(samples_large|samples|results)(/.*)?$", rel)
    if m:
        d = ROOT / "modules" / f"{MODULE_NUM[m[1]]:02d}_{m[1]}" / m[2]
        return d / m[3][1:] if m[3] else d
    return DOCS / rel
sys.path.insert(0, str(ROOT))   # so `python scripts/make_hero.py` finds the package

W, H = 660, 420            # tile size
IO_FONT = 14               # INPUT/OUTPUT line size; main() raises it for the animated hero
PAD, GAP = 22, 18          # inner padding, gap between tiles
BG = (10, 12, 16)
TILE = (22, 26, 33)
BORDER = (46, 52, 62)
FG = (236, 240, 244)
DIM = (150, 158, 168)
ACCENTS = [
    (88, 166, 255), (255, 123, 114), (63, 185, 80),
    (210, 153, 34), (188, 140, 255), (57, 197, 207),
    (255, 166, 87), (247, 120, 186), (126, 231, 135),
    (255, 212, 59), (233, 139, 255),
    (121, 192, 255), (255, 128, 171), (158, 206, 106),
    (255, 180, 120), (176, 196, 222), (111, 199, 186),
]
BASE_ACC = (200, 206, 214)   # the base-model tile is neutral: everything else is coloured


def font(size: int, bold: bool = False, mono: bool = False):
    import matplotlib
    base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    name = {
        (False, False): "DejaVuSans.ttf", (True, False): "DejaVuSans-Bold.ttf",
        (False, True): "DejaVuSansMono.ttf", (True, True): "DejaVuSansMono-Bold.ttf",
    }[(bold, mono)]
    p = base / name
    return ImageFont.truetype(str(p), size) if p.exists() else ImageFont.load_default()


def fit(img: Image.Image, w: int, h: int) -> Image.Image:
    img = img.convert("RGB")
    s = min(w / img.width, h / img.height)
    return img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)


def crop(path: Path, box: tuple[float, float, float, float]) -> Image.Image:
    im = Image.open(path)
    x0, y0, x1, y1 = box
    return im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height)))


def wrap(d: ImageDraw.ImageDraw, text: str, f, width: int) -> list[str]:
    """Greedy word wrap of `text` to lines no wider than `width` px in font `f`."""
    lines, cur = [], ""
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if cur and d.textlength(cand, font=f) > width:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    return lines + [cur] if cur else lines


def hstack(ims: list[Image.Image], gap: int = 6, bg=TILE) -> Image.Image:
    h = max(i.height for i in ims)
    out = Image.new("RGB", (sum(i.width for i in ims) + gap * (len(ims) - 1), h), bg)
    x = 0
    for i in ims:
        out.paste(i, (x, (h - i.height) // 2))
        x += i.width + gap
    return out


def vstack(ims: list[Image.Image], gap: int = 6, bg=TILE) -> Image.Image:
    w = max(i.width for i in ims)
    out = Image.new("RGB", (w, sum(i.height for i in ims) + gap * (len(ims) - 1)), bg)
    y = 0
    for i in ims:
        out.paste(i, ((w - i.width) // 2, y))
        y += i.height + gap
    return out


class Tile:
    def __init__(self, idx: int, title: str, subtitle: str):
        self.acc = ACCENTS[idx - 1] if idx >= 1 else BASE_ACC
        self.im = Image.new("RGB", (W, H), TILE)
        self.d = ImageDraw.Draw(self.im)
        self.d.rounded_rectangle([0, 0, W - 1, H - 1], radius=16, outline=BORDER, width=2)
        # badge
        self.d.rounded_rectangle([PAD, PAD, PAD + 36, PAD + 36], radius=10, fill=self.acc)
        badge = str(idx) if idx >= 1 else "\u2605"
        self.d.text((PAD + 18, PAD + 18), badge, fill=(12, 14, 18), font=font(20, bold=True), anchor="mm")
        self.d.text((PAD + 50, PAD - 2), title, fill=FG, font=font(23, bold=True))
        # the notes line: one line at 14 px when it fits, else wrapped onto two lines (14 -> 12 px)
        # that still end above self.top
        for size in (14, 13, 12):
            lines = wrap(self.d, subtitle, font(size), W - PAD - (PAD + 50))
            if len(lines) <= 2:
                break
        for i, ln in enumerate(lines):
            self.d.text((PAD + 50, PAD + 26 + i * (size + 3)), ln, fill=DIM, font=font(size))
        self.top = PAD + 60
        self.bottom = H - PAD

    def caption(self, text: str):
        self.d.text((PAD, H - PAD - 16), text, fill=DIM, font=font(15))
        self.bottom = H - PAD - 26

    def io(self, inp: str, out: str):
        """INPUT / OUTPUT pill lines at the bottom (same convention as the demo GIFs).

        IO_FONT sets the size: 14 for the 3-column poster, larger for the 2-column animated hero
        so the prompt stays readable at README width.
        """
        from nano_everything.core.media_labels import INPUT_COLOR, OUTPUT_COLOR
        size = IO_FONT
        f, fp = font(size, bold=size > 14), font(size - 3, bold=True)
        pill_h, line_h = size + 6, size + 12
        y = H - PAD - 2 * line_h - 2
        for label, color, text in (("INPUT", INPUT_COLOR, inp), ("OUTPUT", OUTPUT_COLOR, out)):
            w = int(self.d.textlength(label, font=fp)) + 16
            self.d.rounded_rectangle([PAD, y, PAD + w, y + pill_h], radius=pill_h // 2, fill=color)
            self.d.text((PAD + w // 2, y + pill_h // 2), label, fill=(12, 14, 18), font=fp, anchor="mm")
            # shrink the text to fit the tile width (never clip: the floor is 9 px)
            fx = f
            while self.d.textlength(text, font=fx) > W - PAD - (PAD + w + 10) and fx.size > 9:
                fx = font(fx.size - 1, bold=size > 14)
            self.d.text((PAD + w + 10, y + (pill_h - fx.size) // 2 - 1), text, fill=FG, font=fx)
            y += line_h
        self.bottom = H - PAD - 2 * line_h - 10

    def picture(self, img: Image.Image, frame: bool = True):
        avail_w, avail_h = W - 2 * PAD, self.bottom - self.top - 8
        c = fit(img, avail_w, avail_h)
        x, y = (W - c.width) // 2, self.top + (avail_h - c.height) // 2 + 4
        self.im.paste(c, (x, y))
        if frame:
            self.d.rectangle([x - 1, y - 1, x + c.width, y + c.height], outline=BORDER)

    def finish(self) -> Image.Image:
        return self.im


# ----------------------------------------------------------------------------- tiles
def tile_engine(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(1, "LLM serving engine", "paged KV cache · prefix cache · continuous batching · speculative decoding")
    t.io("6 prompts served at once, 64 greedy tokens each", "identical tokens on all 16 tested; 0.38 s batched vs 2.56 s one by one")
    if pic is not None:                      # animated hero: a clip frame replaces the static picture
        t.picture(pic, frame=False)
        return t.finish()
    d, acc = t.d, t.acc
    x0, y = PAD + 160, t.top + 26
    full = W - PAD - x0 - 90
    rows = [("naive, one by one", 2.56, DIM), ("engine, batched", 0.38, acc)]
    for name, secs, col in rows:
        d.text((PAD, y + 4), name, fill=FG, font=font(16))
        wbar = int(full * secs / 2.56)
        d.rounded_rectangle([x0, y, x0 + wbar, y + 30], radius=6, fill=col)
        d.text((x0 + wbar + 12, y + 5), f"{secs:.2f} s", fill=FG, font=font(17, bold=True))
        y += 56
    d.text((x0, y + 2), "6.8× faster", fill=acc, font=font(30, bold=True))
    y += 50
    f = font(14, mono=True)
    for ln in ["engine tokens == naive-loop tokens on 16/16 prompts",
               "one request alone: 1.3x (launch-bound); the win is batching",
               "optional: CUDA graphs, FP8 KV cache, tensor parallel"]:
        d.text((PAD, y), ln, fill=DIM, font=f)
        y += 22
    return t.finish()


def tile_vlm(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(2, "Vision-language model", "ViT with 2-D RoPE · patch merger · M-RoPE · image tokens inside the LM")
    if pic is not None:                      # animated hero: a clip frame replaces the static picture
        t.io("held-out COCO photos the model never saw", "one greedy caption per photo; hits and misses alike")
        t.picture(pic, frame=False)
        return t.finish()
    t.io("the held-out COCO photo above (never seen in training)", "\u201cA bed with a white and red blanket on top of it.\u201d")
    img = Image.open(asset("vlm_samples/000000483050.jpg"))
    avail_h = t.bottom - t.top - 70
    c = fit(img, W - 2 * PAD, avail_h)
    x, y = (W - c.width) // 2, t.top + 4
    t.im.paste(c, (x, y))
    t.d.rectangle([x - 1, y - 1, x + c.width, y + c.height], outline=BORDER)
    by = y + c.height + 12
    t.d.rounded_rectangle([PAD, by, W - PAD, by + 44], radius=10, fill=(30, 36, 46))
    t.d.text((W // 2, by + 22), "\u201cA bed with a white and red blanket on top of it.\u201d", fill=FG, font=font(18), anchor="mm")
    return t.finish()


def tile_dlm(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(3, "Diffusion language model", "masked discrete diffusion · bidirectional denoiser · remasking samplers")
    if pic is not None:                      # animated hero: a clip frame replaces the static picture
        t.io("\u201cOnce upon a time, there was a dragon who\u201d", "64 tokens denoised in 32 steps; grey = still masked")
        t.picture(pic, frame=False)
        return t.finish()
    t.io("a sentence with two holes (?)", "\u201cLily\u201d and \u201chouse\u201d; hole lengths chosen by likelihood, greedy")
    d, acc = t.d, t.acc
    f, fb = font(16), font(16, bold=True)

    def row(y, tokens, label):
        d.text((PAD, y + 6), label, fill=DIM, font=font(13))
        x = PAD + 70
        for tok, kind in tokens:
            tw = d.textlength(tok, font=f) + 14
            if kind == "mask":
                d.rounded_rectangle([x, y, x + tw, y + 30], radius=6, fill=acc)
                d.text((x + tw / 2, y + 15), tok, fill=(12, 14, 18), font=fb, anchor="mm")
            elif kind == "fill":
                d.rounded_rectangle([x, y, x + tw, y + 30], radius=6, outline=acc, width=2)
                d.text((x + tw / 2, y + 15), tok, fill=FG, font=fb, anchor="mm")
            else:
                d.text((x + tw / 2, y + 15), tok, fill=FG, font=f, anchor="mm")
            x += tw + 4
        return y + 44

    y = t.top + 14
    y = row(y, [("Once", ""), ("upon", ""), ("a", ""), ("time,", ""), ("there", ""), ("was", ""), ("a", ""), ("little", ""), ("?", "mask")], "input")
    y = row(y, [("who", ""), ("lived", ""), ("in", ""), ("a", ""), ("big", ""), ("?", "mask"), ("with", ""), ("her", ""), ("mom.", "")], "")
    d.text((W // 2, y + 4), "\u2193  denoise; try hole lengths 1\u20136, keep the most likely", fill=DIM, font=font(14), anchor="mm")
    y += 26
    y = row(y, [("Once", ""), ("upon", ""), ("a", ""), ("time,", ""), ("there", ""), ("was", ""), ("a", ""), ("little", ""), ("Lily", "fill")], "output")
    y = row(y, [("who", ""), ("lived", ""), ("in", ""), ("a", ""), ("big", ""), ("house", "fill"), ("with", ""), ("her", ""), ("mom.", "")], "")
    return t.finish()


def tile_imggen(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(4, "Text + image \u2192 image", "flow matching · DiT with adaLN-Zero · in-context conditioning · CFG")
    t.io("\u201cA big brown bear sitting in the grass.\u201d + the photo with a red hole", "the inpainted 64\u00d764 image (right)")
    if pic is not None:                      # animated hero: a clip frame replaces the static picture
        t.picture(pic, frame=False)
        return t.finish()
    panels = [crop(asset("imggen_samples/play_bear_inpaint.png"), (i / 6, 0.05, (i + 1) / 6, 0.93)) for i in range(3)]
    labels = ["input", "model sees", "sample"]
    ims = []
    for p, lab in zip(panels, labels):
        p = p.convert("RGB")
        c = Image.new("RGB", (p.width, p.height + 26), TILE)
        c.paste(p, (0, 0))
        ImageDraw.Draw(c).text((p.width // 2, p.height + 12), lab, fill=DIM, font=font(13), anchor="mm")
        ims.append(c)
    t.picture(hstack(ims, gap=10), frame=False)
    return t.finish()


def tile_video(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(5, "Text + image \u2192 video", "spatio-temporal patches · 3-D RoPE · video DiT · first-frame conditioning")
    t.io("\u201ca 3 moves right slowly and bounces, a 7 moves up quickly and bounces.\u201d", "16 frames (two rows); only the first frame was given")
    if pic is not None:                      # animated hero: a clip frame replaces the static picture
        t.picture(pic, frame=False)
        return t.finish()
    top = crop(asset("video_samples/play_37.png"), (0, 0, 1, 0.5))
    rows = [top.crop((0, 0, top.width // 2, top.height)), top.crop((top.width // 2, 0, top.width, top.height))]
    t.picture(vstack(rows, gap=8), frame=False)
    return t.finish()


def tile_speech(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(6, "Speech: TTS and ASR", "mel front end · CTC from scratch · Transformer ASR · Tacotron-lite TTS")
    t.io("\u201cthe quick brown fox jumps over the lazy dog\u201d", "TTS speech (mel above); the recogniser reads it back exactly")
    if pic is not None:                      # animated hero: a clip frame replaces the static picture
        t.picture(pic, frame=False)
        return t.finish()
    mel = crop(asset("speech_samples/say_fox.png"), (0.015, 0.13, 0.985, 0.78))
    avail_h = t.bottom - t.top - 64
    c = fit(mel, W - 2 * PAD, avail_h)
    x, y = (W - c.width) // 2, t.top + 4
    t.im.paste(c, (x, y))
    t.d.rectangle([x - 1, y - 1, x + c.width, y + c.height], outline=BORDER)
    by = y + c.height + 12
    t.d.rounded_rectangle([PAD, by, W - PAD, by + 44], radius=10, fill=(30, 36, 46))
    t.d.text((W // 2, by + 22), "\u201cthe quick brown fox jumps over the lazy dog\u201d   WER 5.7% on LJSpeech",
             fill=FG, font=font(16), anchor="mm")
    return t.finish()


def tile_jepa(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(7, "JEPA world model", "latent prediction · EMA target encoder · latent dynamics · CEM planning")
    t.io("start (7,0), goal (4,2)", "top: plan imagined in latent space; bottom: what really happened; 6/6 agree")
    if pic is not None:                      # animated hero: a clip frame replaces the static picture
        t.picture(pic, frame=False)
        return t.finish()
    src = asset("jepa_results/play/plan_70_to_42.png")
    n = 5
    imagined = crop(src, (0, 0.03, n / 7, 0.49))
    true = crop(src, (0, 0.52, n / 7, 0.99))
    t.picture(vstack([imagined, true], gap=8), frame=False)
    return t.finish()


def tile_decision(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(8, "Decision models", "behaviour cloning · Decision Transformer · flow policy · planning, one oracle")
    if pic is not None:                      # animated hero: a clip frame replaces the static picture
        t.io("start (3,6), goal (3,1)", "four policies act on the same pair; all graded against BFS")
        t.picture(pic, frame=False)
        return t.finish()
    t.io("start (3,6), goal (3,1)", "behaviour cloning reaches the goal in the optimal 7 steps")
    strip = crop(asset("decision_results/play_bc_3-6_to_3-1_strip.png"), (0, 0, 1, 1))
    k = 8
    fw = strip.width / k
    frames = [strip.crop((int(i * fw), 0, int((i + 1) * fw) - 6, strip.height)) for i in range(k)]
    rows = [hstack(frames[:4], gap=6), hstack(frames[4:], gap=6)]
    t.picture(vstack(rows, gap=8), frame=False)
    return t.finish()


def tile_moe(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(9, "Mixture of experts", "top-k routing · load balancing · aux-loss-free bias · upcycling · expert parallel")
    if pic is not None:                      # animated hero: a clip frame replaces the static picture
        t.io("\u201cOnce upon a time, a little dog named Max\u201d", "generated tokens and which 2 of 8 experts each one took")
        t.picture(pic, frame=False)
        return t.finish()
    t.io("TinyStories tokens through an 8-expert top-2 MoE", "load per expert: balanced (left) vs. no aux loss (right)")
    t.picture(crop(asset("moe_results/final_utilization.png"), (0, 0, 0.5, 1)), frame=False)
    return t.finish()


def last_frame(path: Path) -> Image.Image:
    im = Image.open(path)
    im.seek(im.n_frames - 1)
    return im.convert("RGB")


def tile_base() -> Image.Image:
    t = Tile(0, "The base model: where every module starts", "modules.py \u00b7 decoder-only Transformer \u00b7 nothing below modifies it")
    t.io("\u201cOnce upon a time, there was a little robot who\u201d", "the story continues; 22.7M params, 20k steps, 40 min on one GPU")
    y = t.top + 6
    specs = [("d_model 512", "4 layers"), ("16 heads, RoPE", "SwiGLU d_ff 1344"), ("RMSNorm, pre-norm", "10k BPE, context 256")]
    for a, b in specs:
        t.d.text((PAD, y), a, fill=FG, font=font(17, mono=True))
        t.d.text((W // 2 + 10, y), b, fill=FG, font=font(17, mono=True))
        y += 28
    y += 10
    t.d.rounded_rectangle([PAD, y, W - PAD, t.bottom - 6], radius=10, fill=(30, 36, 46))
    lines = ["\u201cOnce upon a time, there was a little robot who\u201d loved to help",
             "people. One day, he saw a helpless little bird that fell from",
             "its nest. The bird could not fly because its wing was hurt.",
             "The robot wanted to help the bird. He thought hard about how",
             "to do a good job. He knew that if he could make the bird \u2026"]
    avail = (t.bottom - 6) - (y + 12) - 22                     # room for the 5 story lines + the credit
    lh = min(26, avail // len(lines))
    fs = min(16, lh - 8)
    ty = y + 12
    for i, ln in enumerate(lines):
        t.d.text((PAD + 14, ty), ln, fill=FG if i else t.acc, font=font(fs))
        ty += lh
    t.d.text((W - PAD - 14, t.bottom - 20), "engine_play chat, seed 0, 102 tok/s", fill=DIM, font=font(12), anchor="ra")
    return t.finish()


def tile_omni(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(10, "Omni-modal LM: hear and see", "Whisper-style audio encoder \u00b7 one token stream \u00b7 TMRoPE \u00b7 two-stage recipe")
    t.io("a real speaker\u2019s spoken caption (audio) + a photo", "transcript, caption, and the match verdict: yes, P = 0.98")
    if pic is not None:                      # animated hero: a clip frame replaces the static picture
        t.picture(pic, frame=False)
        return t.finish()
    fr = last_frame(asset("omni_samples/hear_and_see_surfer.gif"))
    w, h = fr.size
    t.picture(fr.crop((int(0.02 * w), int(0.21 * h), int(0.985 * w), int(0.97 * h))), frame=False)   # below its own banner
    return t.finish()


def tile_audio(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(11, "Speech in, speech out", "neural codec (RVQ 8\u00d71024, 50 Hz) \u00b7 delay pattern \u00b7 audio LM over the codes")
    t.io("a held-out LJSpeech clip (3.1 s)", "codec round trip at 4 kbps and 0.5 kbps; recogniser transcript identical")
    if pic is None:                          # poster: the finished round trip from the showcase clip
        pic = last_frame(asset("audio_samples/showcase_codec_0.gif"))
        w, h = pic.size
        pic = pic.crop((0, int(0.21 * h), w, h))
    t.picture(pic, frame=False)
    return t.finish()


def showcase(idx: int) -> Image.Image:
    """Poster picture for modules 12+: the finished last frame of the module's showcase gallery,
    cropped exactly like its animated clip (CLIPS is in TILE_FNS order, so module idx is entry idx-1)."""
    rel, box = CLIPS[idx - 1]
    im = last_frame(asset(rel))
    w, h = im.size
    return im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))


def tile_clip(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(12, "CLIP: text \u2194 image retrieval",
             "CLIP InfoNCE and SigLIP sigmoid loss, trained from scratch; t2i R@1 0.08, i2t R@1 0.10 "
             "(chance 0.0002); CIFAR zero-shot 0.28")
    t.io("a held-out COCO caption", "the 5 nearest images in the shared embedding; the right one boxed")
    t.picture(pic if pic is not None else showcase(12), frame=False)
    return t.finish()


def tile_attn(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(13, "Six attention / mixing layers",
             "GQA 25%, MLA 14%, sliding window 25%, Gated DeltaNet 14%, 3:1 hybrid 17% of MHA's cache; "
             "GDN and hybrid reach the best loss (1.438 vs 1.462)")
    t.io("\u201cLily found a shiny red ball in the garden.\u201d",
         "six mixing layers continue it; val loss and inference-cache bytes per token")
    t.picture(pic if pic is not None else showcase(13), frame=False)
    return t.finish()


def tile_arimg(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(14, "Text \u2192 image, autoregressive",
             "VQ tokenizer 26.0 dB at 100% codebook use; judge recovers the prompt's main noun 20/120 "
             "(real photos 42/120, chance 3/120)")
    t.io("a COCO caption the model never saw",
         "256 VQ tokens decoded left-to-right, top-to-bottom; Module 2's VLM says what it sees")
    t.picture(pic if pic is not None else showcase(14), frame=False)
    return t.finish()


def tile_vla(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(15, "Vision-language-action (VLA)",
             "OpenVLA-style action tokens with OFT parallel decoding and a \u03c00 flow action expert: 1.00 / 0.99 "
             "success on held-out two-square scenes (vision-only 0.43, random 0.02)")
    t.io("an instruction and the rendered grid (two coloured squares)",
         "both VLA heads walk to the instructed square; graded against BFS")
    t.picture(pic if pic is not None else showcase(15), frame=False)
    return t.finish()


def tile_quant(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(16, "Quantisation: int8, FP8, int4",
             "int8 +0.0002 nats, FP8 W8A8 +0.0045, int4-g128 GPTQ +0.017, NVFP4+GPTQ +0.016; "
             "int8 W8A8 without SmoothQuant +0.34")
    t.io("the base LM and a TinyStories prompt",
         "the same model served in int8, FP8, int4 (GPTQ / AWQ / NVFP4); loss delta per format")
    t.picture(pic if pic is not None else showcase(16), frame=False)
    return t.finish()


def tile_rvideo(pic: Image.Image | None = None) -> Image.Image:
    t = Tile(17, "First frame + text \u2192 real video",
             "3-D causal VAE (22\u00d7 compression, 30.1 dB) + Module 5's DiT in latent space; "
             "judge top-1 0.51 on generated clips vs 0.52 on real")
    t.io("a held-out UCF-101 first frame + caption",
         "33 generated frames next to the real continuation; judged by an action classifier")
    t.picture(pic if pic is not None else showcase(17), frame=False)
    return t.finish()


TILE_FNS = [tile_engine, tile_vlm, tile_dlm, tile_imggen, tile_video, tile_speech,
            tile_jepa, tile_decision, tile_moe, tile_omni, tile_audio,
            tile_clip, tile_attn, tile_arimg, tile_vla, tile_quant, tile_rvideo]

# animated hero: (gif under docs/, crop box as fractions or None) per module, in TILE_FNS order
CLIPS = [
    ("engine_samples/showcase_gallery.gif", (0.0, 0.645, 1.0, 0.955)),
    ("vlm_samples/captions.gif", (0.0, 0.25, 1.0, 1.0)),
    ("dlm_samples/denoise.gif", (0.0, 0.46, 1.0, 1.0)),
    ("imggen_samples/bear_denoise.gif", (0.0, 0.38, 1.0, 1.0)),
    ("video_samples/play_37_labelled.gif", (0.0, 0.28, 1.0, 1.0)),
    ("speech_samples/roundtrip.gif", (0.0, 0.33, 1.0, 1.0)),
    ("jepa_results/play/plan_70_to_42_labelled.gif", (0.0, 0.11, 1.0, 1.0)),
    ("decision_results/play_all_3-6_to_3-1.gif", (0.0, 0.235, 1.0, 1.0)),
    ("moe_results/routing.gif", (0.0, 0.30, 1.0, 1.0)),
    ("omni_samples/hear_and_see_surfer.gif", (0.02, 0.21, 0.985, 0.97)),
    ("audio_samples/showcase_codec_0.gif", (0.0, 0.21, 1.0, 1.0)),
    # modules 12-17 crop a slice of their showcase gallery, below its own INPUT/OUTPUT banner
    ("clip_samples/showcase_gallery.gif", (0.0, 0.33, 1.0, 0.96)),        # the 3 retrieved photos + scores
    ("attn_results/showcase_gallery.gif", (0.0, 0.71, 1.0, 0.995)),       # bottom row: GDN and hybrid, with cache bars
    ("arimg_samples/showcase_gallery.gif", (0.0, 0.148, 1.0, 0.54)),      # top row: 4 prompts, images, judge lines
    ("vla_results/showcase_gallery.gif", (0.0, 0.565, 1.0, 0.99)),        # bottom row: the two two-square scenes
    ("quant_results/showcase_gallery.gif", (0.0, 0.213, 1.0, 0.3255)),    # "Tom had a big red ball": fp16, int8, GPTQ
    ("rvideo_samples/showcase_gallery.gif", (0.0, 0.10, 1.0, 0.28)),      # top row: given / generated / real, x2
]
N_FRAMES, FRAME_MS, HOLD_MS = 14, 600, 1600
HERO_COLS, HERO_W = 3, 950        # 3 columns scaled to <= 950 px wide, GitHub's native README width


def clip_frames(rel: str, box, n: int) -> list[Image.Image]:
    im = Image.open(asset(rel))
    total = im.n_frames
    idx = [round(i * (total - 1) / (n - 1)) for i in range(n)] if total > 1 else [0] * n
    out = []
    for i in idx:
        im.seek(i)
        fr = im.convert("RGB")
        if box:
            w, h = fr.size
            fr = fr.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
        out.append(fr)
    return out


def compose(tiles: list[Image.Image], scale: float, cols: int = 3) -> Image.Image:
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * W + (cols + 1) * GAP, rows * H + (rows + 1) * GAP), BG)
    for i, tl in enumerate(tiles):
        r, c = divmod(i, cols)
        out.paste(tl, (GAP + c * (W + GAP), GAP + r * (H + GAP)))
    return out.resize((int(out.width * scale), int(out.height * scale)), Image.LANCZOS)


def render_frames(cols: int, scale: float, io_font: int) -> list[Image.Image]:
    """One composed frame per clip step, all tiles re-drawn with the given INPUT/OUTPUT font size."""
    global IO_FONT
    IO_FONT = io_font
    clips = [clip_frames(rel, box, N_FRAMES) for rel, box in CLIPS]
    base = tile_base()
    frames = []
    for k in range(N_FRAMES):
        tiles = [base] + [fn(pic=clip[k]) for fn, clip in zip(TILE_FNS, clips)]
        frames.append(compose(tiles, scale, cols=cols))
        print(f"  frame {k + 1}/{N_FRAMES}", end="\r", flush=True)
    return frames


def save_gif(frames: list[Image.Image], dst: Path):
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    durations = [FRAME_MS] * (len(q) - 1) + [HOLD_MS]
    q[0].save(dst, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
    print(f"\nwrote {dst}: {len(q)} frames, {q[0].size}, {dst.stat().st_size / 1e6:.1f} MB")


def save_mp4(frames: list[Image.Image], dst: Path, fps: int = 10):
    """H.264 for platforms that re-encode GIFs anyway (X/Twitter, LinkedIn): each clip step is
    held FRAME_MS, the last HOLD_MS. Needs `pip install imageio-ffmpeg`."""
    import numpy as np
    w, h = frames[0].size
    w, h = w - w % 2, h - h % 2                                  # yuv420p wants even sizes
    seq = []
    for i, f in enumerate(frames):
        n = round((HOLD_MS if i == len(frames) - 1 else FRAME_MS) / 1000 * fps)
        seq += [np.asarray(f.crop((0, 0, w, h)))] * n
    _write_mp4(seq, dst, fps)
    print(f"wrote {dst}: {len(seq)} frames at {fps} fps, {w}x{h}, {dst.stat().st_size / 1e6:.1f} MB")


def _write_mp4(seq, dst: Path, fps: int):
    import imageio_ffmpeg
    w, h = seq[0].shape[1], seq[0].shape[0]
    writer = imageio_ffmpeg.write_frames(str(dst), (w, h), fps=fps, codec="libx264", pix_fmt_in="rgb24",
                                         pix_fmt_out="yuv420p", quality=8, macro_block_size=1)
    writer.send(None)
    for fr in seq:
        writer.send(fr.tobytes())
    writer.close()


def share(cols: int, rows: int, max_w: int = 1280, max_h: int = 1080):
    """Poster + GIF + MP4 of the same tiles in a cols x rows grid under docs/share/, sized for social
    cards: the GIF obeys the 1280x1080 GIF limit, the MP4 is 1920 wide, the PNG is full resolution."""
    assert cols * rows == len(TILE_FNS) + 1, f"{cols}x{rows} grid cannot hold {len(TILE_FNS) + 1} tiles"
    out = DOCS / "share"
    out.mkdir(exist_ok=True)
    full_w, full_h = cols * W + (cols + 1) * GAP, rows * H + (rows + 1) * GAP
    # poster at full resolution
    global IO_FONT
    IO_FONT = 16
    poster = compose([tile_base()] + [fn() for fn in TILE_FNS], 1.0, cols=cols)
    dst = out / f"hero_{cols}x{rows}.png"
    poster.save(dst, optimize=True)
    print("wrote", dst, poster.size, f"{dst.stat().st_size / 1e6:.1f} MB")
    # GIF within the platform limit; INPUT/OUTPUT lines sized to stay ~14 px after the downscale
    scale = min(max_w / full_w, max_h / full_h)
    save_gif(render_frames(cols, scale, io_font=min(24, round(14 / scale))), out / f"hero_{cols}x{rows}.gif")
    # MP4 at 1920 wide
    scale = min(1920 / full_w, 1200 / full_h)
    save_mp4(render_frames(cols, scale, io_font=min(24, round(14 / scale))), out / f"hero_{cols}x{rows}.mp4")


def main(gif: bool = False):
    if not gif:
        out = compose([tile_base()] + [fn() for fn in TILE_FNS], 0.7, cols=HERO_COLS)
        out.save(DOCS / "hero.png", optimize=True)
        print("wrote", DOCS / "hero.png", out.size)
        return
    # 3 columns x 6 rows scaled to 950 px wide; IO_FONT 24 (the share() cap) ~ 11 px after the downscale
    scale = HERO_W / (HERO_COLS * W + (HERO_COLS + 1) * GAP)
    save_gif(render_frames(HERO_COLS, scale, io_font=24), DOCS / "hero.gif")


if __name__ == "__main__":
    if "--share" in sys.argv:                       # python scripts/make_hero.py --share 6x3 [3x6 ...]
        grids = [a for a in sys.argv[1:] if "x" in a and a[0].isdigit()] or ["6x3", "3x6"]
        for g in grids:
            c, r = (int(v) for v in g.split("x"))
            share(c, r)
    else:
        main(gif="--gif" in sys.argv)
