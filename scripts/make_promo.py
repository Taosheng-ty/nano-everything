"""Render the 50-second promo video for the README / social from assets already in the repo.

    python scripts/make_promo.py                 # docs/share/promo.mp4 (1920x1080, 30 fps, with music)
    python scripts/make_promo.py --silent        # also writes docs/share/promo_silent.mp4
    python scripts/make_promo.py --preview       # 960x540, 15 fps, fast check

Every clip shown is a real run of a released checkpoint (the module showcase GIFs); the
numbers on the stat cards are the ones the handouts and README state. Frames are drawn with
PIL and piped to the ffmpeg binary that ships with imageio-ffmpeg; the music bed is a few
detuned sines synthesised with numpy so the video is not silent, and is easy to replace.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "modules"
OUT_DIR = ROOT / "docs" / "share"

BG = (10, 12, 16)
CARD = (20, 23, 30)
BORDER = (46, 52, 62)
FG = (240, 243, 247)
DIM = (150, 158, 168)
AMBER = (255, 184, 77)
GREEN = (63, 185, 80)
ACCENTS = [
    (88, 166, 255), (255, 123, 114), (63, 185, 80), (210, 153, 34), (188, 140, 255), (57, 197, 207),
    (255, 166, 87), (247, 120, 186), (126, 231, 135), (255, 212, 59), (233, 139, 255), (121, 192, 255),
    (255, 128, 171), (158, 206, 106), (255, 180, 120), (176, 196, 222), (111, 199, 186), (255, 99, 132),
]
MODULES = [
    "LLM serving engine", "Vision-language model", "Diffusion language model", "Image generation (DiT)",
    "Video generation", "Speech: ASR + TTS", "JEPA world model", "Decision models",
    "Mixture of experts", "Omni-modal (hear + see)", "Audio LM + neural codec", "CLIP / SigLIP",
    "Attention variants", "Autoregressive image LM", "Vision-language-action", "Quantization",
    "Real video, 3-D VAE", "Speculative decoding",
]

FONT_DIR = Path("/usr/share/fonts")
FONTS = {
    "display": FONT_DIR / "cantarell/Cantarell-ExtraBold.otf",
    "bold": FONT_DIR / "cantarell/Cantarell-Bold.otf",
    "regular": FONT_DIR / "cantarell/Cantarell-Regular.otf",
    "light": FONT_DIR / "cantarell/Cantarell-Light.otf",
    "mono": FONT_DIR / "adobe-source-code-pro/SourceCodePro-Medium.otf",
}
_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    key = (kind, size)
    if key not in _font_cache:
        p = FONTS[kind]
        _font_cache[key] = ImageFont.truetype(str(p), size) if p.exists() else ImageFont.load_default()
    return _font_cache[key]


# ----------------------------------------------------------------------------- easing / helpers
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def ease_out(x: float) -> float:          # cubic
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_in_out(x: float) -> float:
    x = clamp(x)
    return 2 * x * x if x < 0.5 else 1 - (-2 * x + 2) ** 2 / 2


def ramp(t: float, t0: float, dur: float) -> float:
    """0 before t0, 1 after t0 + dur, eased in between."""
    return ease_out((t - t0) / dur) if dur > 0 else float(t >= t0)


def mix(a: tuple, b: tuple, k: float) -> tuple:
    return tuple(int(round(a[i] + (b[i] - a[i]) * k)) for i in range(3))


def fit(img: Image.Image, w: int, h: int) -> Image.Image:
    s = min(w / img.width, h / img.height)
    return img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)


def alpha_paste(base: Image.Image, layer: Image.Image, xy: tuple[int, int], alpha: float) -> None:
    """Paste an RGB(A) layer with a global opacity."""
    if alpha <= 0:
        return
    if layer.mode != "RGBA":
        layer = layer.convert("RGBA")
    if alpha < 1:
        a = layer.getchannel("A").point(lambda v: int(v * alpha))
        layer = layer.copy()
        layer.putalpha(a)
    base.paste(layer, xy, layer)


def text_layer(s: str, f: ImageFont.FreeTypeFont, fill: tuple, glow: tuple | None = None, pad: int = 40) -> Image.Image:
    """Text on a transparent layer, optionally with a soft glow behind it."""
    d0 = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    x0, y0, x1, y1 = d0.textbbox((0, 0), s, font=f)
    w, h = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if glow is not None:
        g = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(g).text((pad - x0, pad - y0), s, font=f, fill=(*glow, 160))
        g = g.filter(ImageFilter.GaussianBlur(14))
        layer.alpha_composite(g)
    ImageDraw.Draw(layer).text((pad - x0, pad - y0), s, font=f, fill=(*fill, 255))
    return layer


def place(base: Image.Image, layer: Image.Image, cx: float, cy: float, alpha: float = 1.0, scale: float = 1.0) -> None:
    """Centre a layer at (cx, cy) with opacity and uniform scale."""
    if scale != 1.0:
        layer = layer.resize((max(1, int(layer.width * scale)), max(1, int(layer.height * scale))), Image.LANCZOS)
    alpha_paste(base, layer, (int(cx - layer.width / 2), int(cy - layer.height / 2)), alpha)


def rounded_card(w: int, h: int, accent: tuple, radius: int = 28, glow: int = 40) -> Image.Image:
    """A dark card with a coloured hairline border and an outer glow, on a transparent layer."""
    pad = glow + 4
    layer = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    g = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    ImageDraw.Draw(g).rounded_rectangle([pad, pad, pad + w, pad + h], radius=radius, fill=(*accent, 110))
    g = g.filter(ImageFilter.GaussianBlur(glow / 1.6))
    layer.alpha_composite(g)
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([pad, pad, pad + w, pad + h], radius=radius, fill=(*CARD, 255), outline=(*accent, 255), width=3)
    return layer


# ----------------------------------------------------------------------------- GIF clips
class Gif:
    """All frames of a GIF, decoded once and resized to fit a box."""

    def __init__(self, path: Path, box: tuple[int, int], speed: float = 1.0, start: float = 0.0):
        im = Image.open(path)
        self.frames: list[Image.Image] = []
        self.durs: list[float] = []
        for i in range(getattr(im, "n_frames", 1)):
            im.seek(i)
            self.frames.append(fit(im.convert("RGB"), *box))
            self.durs.append(max(20, im.info.get("duration", 100)) / 1000.0)
        self.total = sum(self.durs)
        self.speed = speed
        self.start = start * self.total
        self.size = self.frames[0].size

    def at(self, t: float) -> Image.Image:
        tt = (self.start + t * self.speed) % self.total
        acc = 0.0
        for fr, d in zip(self.frames, self.durs):
            acc += d
            if tt < acc:
                return fr
        return self.frames[-1]


# ----------------------------------------------------------------------------- background
class Backdrop:
    """Slowly drifting dim token-grid: a few hundred squares whose brightness breathes."""

    def __init__(self, W: int, H: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W, self.H = W, H
        self.cell = max(24, W // 48)
        nx, ny = W // self.cell + 2, H // self.cell + 2
        self.phase = rng.uniform(0, 2 * math.pi, (ny, nx))
        self.freq = rng.uniform(0.15, 0.5, (ny, nx))
        self.on = rng.uniform(0, 1, (ny, nx)) < 0.18
        self.hue = rng.integers(0, len(ACCENTS), (ny, nx))

    def render(self, t: float, strength: float = 1.0) -> Image.Image:
        img = Image.new("RGB", (self.W, self.H), BG)
        d = ImageDraw.Draw(img)
        c = self.cell
        ny, nx = self.on.shape
        drift = (t * 6) % c
        for j in range(ny):
            for i in range(nx):
                if not self.on[j, i]:
                    continue
                b = 0.5 + 0.5 * math.sin(self.phase[j, i] + 2 * math.pi * self.freq[j, i] * t)
                k = 0.10 * b * strength
                col = mix(BG, ACCENTS[self.hue[j, i]], k)
                x, y = i * c - drift, j * c - drift * 0.5
                d.rectangle([x + 3, y + 3, x + c - 5, y + c - 5], fill=col)
        return img


# ----------------------------------------------------------------------------- scenes
class Scene:
    def __init__(self, start: float, dur: float, fade_in: float = 0.5, fade_out: float = 0.5):
        self.start, self.dur, self.fi, self.fo = start, dur, fade_in, fade_out

    @property
    def end(self) -> float:
        return self.start + self.dur

    def weight(self, t: float) -> float:
        if t < self.start or t > self.end:
            return 0.0
        a = ramp(t, self.start, self.fi) if self.fi else 1.0
        b = ramp(self.end - t, 0, self.fo) if self.fo else 1.0
        return min(a, b)

    def render(self, t: float, W: int, H: int, bd: Backdrop) -> Image.Image:
        raise NotImplementedError


class ColdOpen(Scene):
    """'You finished CS336. You built a Transformer from scratch.' -> 'What's next?'"""

    def render(self, t, W, H, bd):
        img = bd.render(self.start + t, 0.6)
        s = W / 1920
        l1 = text_layer("You finished CS336.", font("light", int(74 * s)), FG)
        l2 = text_layer("You built a Transformer from scratch.", font("light", int(74 * s)), FG)
        k1, k2 = ramp(t, 0.2, 0.9), ramp(t, 1.3, 0.9)
        fade = 1 - ramp(t, 3.3, 0.5)
        place(img, l1, W / 2, H * 0.40 + (1 - k1) * 30 * s, alpha=k1 * fade)
        place(img, l2, W / 2, H * 0.52 + (1 - k2) * 30 * s, alpha=k2 * fade)
        k3 = ramp(t, 3.6, 0.8)
        if k3 > 0:
            big = text_layer("What's next?", font("display", int(170 * s)), FG, glow=AMBER)
            place(img, big, W / 2, H / 2, alpha=k3, scale=0.85 + 0.15 * k3)
        return img


class Title(Scene):
    """Title over the share-strip hero (every tile a real checkpoint run), slow push-in."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hero: Gif | None = None

    def render(self, t, W, H, bd):
        if self.hero is None:
            self.hero = Gif(OUT_DIR / "hero_6x3.gif", (W * 2, H * 2), speed=1.0)
        img = Image.new("RGB", (W, H), BG)
        fr = self.hero.at(t)
        zoom = 1.02 + 0.10 * ease_in_out(t / self.dur)
        tw = int(W * zoom)
        fr = fr.resize((tw, int(fr.height * tw / fr.width)), Image.BILINEAR)
        fr = Image.eval(fr, lambda v: int(v * 0.55))
        img.paste(fr, ((W - fr.width) // 2, int(H * 0.56 - fr.height / 2)))
        # dark vignette top and bottom so the type reads
        grad = Image.new("L", (1, H))
        for y in range(H):
            yy = y / H
            v = 1 - 0.9 * math.exp(-((yy - 0.30) / 0.22) ** 2)
            grad.putpixel((0, y), int(255 * clamp(v)))
        shade = Image.new("RGB", (W, H), BG)
        img = Image.composite(img, shade, grad.resize((W, H)))
        s = W / 1920
        k = ramp(t, 0.2, 0.9)
        title = text_layer("nano-everything", font("display", int(150 * s)), FG, glow=(88, 166, 255))
        place(img, title, W / 2, H * 0.30 - (1 - k) * 20 * s, alpha=k, scale=0.94 + 0.06 * k)
        k2 = ramp(t, 1.0, 0.8)
        sub = text_layer("18 modern AI systems, grown from the same 400-line Transformer", font("light", int(50 * s)), FG)
        place(img, sub, W / 2, H * 0.455, alpha=k2)
        k3 = ramp(t, 1.8, 0.8)
        cap = text_layer("every clip below is a real run of a released checkpoint, trained in this repo on one GPU",
                         font("regular", int(30 * s)), AMBER)
        place(img, cap, W / 2, H * 0.90, alpha=k3)
        return img


class Showcase(Scene):
    """One or two GIF cards with a module badge and a one-line caption."""

    def __init__(self, start, dur, items: list[dict], headline: str, caption: str, accent: tuple, **kw):
        super().__init__(start, dur, **kw)
        self.items, self.headline, self.caption, self.accent = items, headline, caption, accent
        self.gifs: list[Gif] | None = None

    def load(self, W, H):
        n = len(self.items)
        s = W / 1920
        area_w = int((1560 if n == 1 else 1640) * s)
        area_h = int(700 * s)
        per_w = (area_w - (n - 1) * int(40 * s)) // n
        self.gifs = [Gif(MOD / it["path"], (per_w - int(60 * s), area_h - int(116 * s)),
                         speed=it.get("speed", 1.0), start=it.get("start", 0.0)) for it in self.items]

    def render(self, t, W, H, bd):
        if self.gifs is None:
            self.load(W, H)
        img = bd.render(self.start + t, 0.35)
        s = W / 1920
        k = ramp(t, 0.0, 0.7)
        # headline + badge
        badge_f, head_f, cap_f = font("bold", int(30 * s)), font("display", int(64 * s)), font("regular", int(36 * s))
        head = text_layer(self.headline, head_f, FG, glow=self.accent)
        place(img, head, W / 2, H * 0.125 - (1 - k) * 20 * s, alpha=k)
        cap_k = ramp(t, 0.5, 0.7)
        cap = text_layer(self.caption, cap_f, DIM)
        place(img, cap, W / 2, H * 0.915, alpha=cap_k)
        # cards
        n = len(self.gifs)
        gap = int(40 * s)
        widths = [g.size[0] + int(60 * s) for g in self.gifs]
        total = sum(widths) + gap * (n - 1)
        x = (W - total) // 2
        cy = H * 0.53
        for i, (g, it) in enumerate(zip(self.gifs, self.items)):
            kk = ramp(t, 0.1 + 0.15 * i, 0.7)
            fr = g.at(max(0.0, t - 0.2))
            cw, ch = fr.width + int(60 * s), fr.height + int(116 * s)      # room for the label strip
            card = rounded_card(cw, ch, it.get("accent", self.accent), radius=int(26 * s), glow=int(44 * s))
            pad = int(44 * s) + 4
            card.paste(fr, (pad + int(30 * s), pad + int(30 * s)))
            lab = it.get("label")
            if lab:
                lf = font("mono", int(24 * s))
                d = ImageDraw.Draw(card)
                tw = d.textlength(lab, font=lf)
                bx, by = pad + int(30 * s), pad + int(30 * s) + fr.height + int(16 * s)
                d.rounded_rectangle([bx, by, bx + tw + int(26 * s), by + int(40 * s)], radius=int(10 * s), fill=(*it.get("accent", self.accent), 235))
                d.text((bx + int(13 * s), by + int(6 * s)), lab, font=lf, fill=(12, 14, 18))
            scale = 0.94 + 0.06 * kk
            place(img, card, x + cw / 2, cy + (1 - kk) * 24 * s, alpha=kk, scale=scale)
            x += cw + gap
        return img


class Stats(Scene):
    """Four stat cards, staggered, with the leading number counting up."""

    CARDS = [
        ("400", "lines of Transformer", "is where every module starts (CS336 A1)", (88, 166, 255)),
        ("300–600", "lines per module", "to implement the core yourself; the tests grade them", (255, 123, 114)),
        ("1–4", "GPU-hours", "to train each model from scratch, on one GPU", (63, 185, 80)),
        ("501", "tests", "every section graded against a reference solution", (255, 184, 77)),
    ]

    def render(self, t, W, H, bd):
        img = bd.render(self.start + t, 0.35)
        s = W / 1920
        k0 = ramp(t, 0.0, 0.6)
        head = text_layer("Learn by building the core", font("display", int(72 * s)), FG)
        place(img, head, W / 2, H * 0.14, alpha=k0)
        cw, ch, gap = int(820 * s), int(300 * s), int(40 * s)
        x0 = (W - 2 * cw - gap) // 2
        y0 = int(H * 0.26)
        for i, (num, unit, line, acc) in enumerate(self.CARDS):
            k = ramp(t, 0.5 + 0.55 * i, 0.8)
            if k <= 0:
                continue
            card = rounded_card(cw, ch, acc, radius=int(28 * s), glow=int(40 * s))
            d = ImageDraw.Draw(card)
            pad = int(40 * s) + 4
            shown = num
            if num.isdigit():
                shown = str(int(round(int(num) * ease_out(k))))
            elif "–" in num and num.split("–")[0].isdigit():
                a, b = num.split("–")
                shown = f"{int(round(int(a) * ease_out(k)))}–{int(round(int(b) * ease_out(k)))}"
            nf, uf, lf = font("display", int(112 * s)), font("bold", int(42 * s)), font("regular", int(31 * s))
            d.text((pad + int(40 * s), pad + int(14 * s)), shown, font=nf, fill=acc)
            d.text((pad + int(42 * s), pad + int(150 * s)), unit, font=uf, fill=FG)
            d.text((pad + int(42 * s), pad + int(212 * s)), line, font=lf, fill=DIM)
            cx = x0 + (i % 2) * (cw + gap) + cw / 2
            cy = y0 + (i // 2) * (ch + gap) + ch / 2
            place(img, card, cx, cy + (1 - k) * 30 * s, alpha=k, scale=0.96 + 0.04 * k)
        return img


class Cascade(Scene):
    """The eighteen module chips pop in, then the closing line."""

    def render(self, t, W, H, bd):
        img = bd.render(self.start + t, 0.35)
        s = W / 1920
        k0 = ramp(t, 0.0, 0.6)
        head = text_layer("Eighteen modules. One Transformer.", font("display", int(72 * s)), FG)
        place(img, head, W / 2, H * 0.13, alpha=k0)
        cols, rows = 3, 6
        cw, ch, gx, gy = int(560 * s), int(84 * s), int(28 * s), int(18 * s)
        x0 = (W - cols * cw - (cols - 1) * gx) // 2
        y0 = int(H * 0.22)
        f_num, f_name = font("mono", int(26 * s)), font("bold", int(31 * s))
        for i, name in enumerate(MODULES):
            k = ramp(t, 0.4 + 0.11 * i, 0.5)
            if k <= 0:
                continue
            c, r = i % cols, i // cols
            acc = ACCENTS[i]
            chip = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            d = ImageDraw.Draw(chip)
            d.rounded_rectangle([0, 0, cw - 1, ch - 1], radius=int(16 * s), fill=(*CARD, 255), outline=(*mix(BORDER, acc, 0.55), 255), width=2)
            d.rounded_rectangle([int(14 * s), int(18 * s), int(14 * s) + int(50 * s), int(18 * s) + int(48 * s)], radius=int(10 * s), fill=(*acc, 255))
            d.text((int(14 * s) + int(25 * s), int(18 * s) + int(24 * s)), f"{i + 1:02d}", font=f_num, fill=(12, 14, 18), anchor="mm")
            d.text((int(80 * s), int(24 * s)), name, font=f_name, fill=FG)
            cx = x0 + c * (cw + gx) + cw / 2
            cy = y0 + r * (ch + gy) + ch / 2
            place(img, chip, cx + (1 - k) * 40 * s * (1 if c == 2 else -1 if c == 0 else 0), cy, alpha=k, scale=0.9 + 0.1 * k)
        return img


class EndCard(Scene):
    """Closing line, name + URL on the left, a scannable QR code on the right (held long enough to scan)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.qr: Image.Image | None = None

    def render(self, t, W, H, bd):
        img = bd.render(self.start + t, 0.6)
        s = W / 1920
        k = ramp(t, 0.0, 0.8)
        line = text_layer("After CS336, build everything.", font("display", int(104 * s)), FG, glow=AMBER)
        place(img, line, W / 2, H * 0.21 - (1 - k) * 20 * s, alpha=k, scale=0.95 + 0.05 * k)
        k2 = ramp(t, 0.7, 0.8)
        lx = W * 0.36
        name = text_layer("nano-everything", font("display", int(78 * s)), (88, 166, 255))
        place(img, name, lx, H * 0.47, alpha=k2)
        url = text_layer("github.com/Taosheng-ty/nano-everything", font("mono", int(36 * s)), FG)
        place(img, url, lx, H * 0.575, alpha=k2)
        k3 = ramp(t, 1.4, 0.8)
        foot = text_layer("18 handouts · skeletons · 501 tests · checkpoints · MIT", font("regular", int(30 * s)), DIM)
        place(img, foot, lx, H * 0.67, alpha=k3)
        # QR tile
        if self.qr is None:
            qp = OUT_DIR / "qr_repo.png"
            self.qr = Image.open(qp).convert("RGB") if qp.exists() else None
        if self.qr is not None:
            kq = ramp(t, 1.0, 0.8)
            side = int(470 * s)
            tile = Image.new("RGBA", (side + int(60 * s), side + int(60 * s)), (0, 0, 0, 0))
            ImageDraw.Draw(tile).rounded_rectangle([0, 0, tile.width - 1, tile.height - 1], radius=int(26 * s), fill=(255, 255, 255, 255))
            q = self.qr.resize((side, side), Image.NEAREST)
            tile.paste(q, (int(30 * s), int(30 * s)))
            qx, qy = W * 0.745, H * 0.555
            glow = rounded_card(tile.width, tile.height, (88, 166, 255), radius=int(26 * s), glow=int(44 * s))
            place(img, glow, qx, qy, alpha=kq * 0.9, scale=0.96 + 0.04 * kq)
            place(img, tile, qx, qy, alpha=kq, scale=0.96 + 0.04 * kq)
            lab = text_layer("scan to open the repo", font("regular", int(28 * s)), DIM)
            place(img, lab, qx, qy + tile.height / 2 + int(44 * s), alpha=kq)
        return img


def build_timeline() -> list[Scene]:
    t = 0.0
    scenes: list[Scene] = []

    def add(sc: Scene) -> Scene:
        nonlocal t
        scenes.append(sc)
        t = sc.end - 0.45          # scenes overlap by the cross-fade
        return sc

    add(ColdOpen(0.0, 5.3, fade_in=0.0, fade_out=0.6))
    add(Title(t, 5.2))
    clips = [
        dict(items=[dict(path="04_imggen/samples/bear_denoise.gif", speed=2.2, label="04 · image generation")],
             headline="Generate images with a flow-matching DiT", caption="text + a masked photo → the hole is painted in over 50 Euler steps", accent=ACCENTS[3]),
        dict(items=[dict(path="03_dlm/samples/denoise.gif", speed=5.0, start=0.12, label="03 · diffusion LM")],
             headline="Write text with a diffusion model, not left to right", caption="a masked diffusion language model generates all 64 tokens in 32 parallel steps", accent=ACCENTS[2]),
        dict(items=[dict(path="05_video/samples/play_37_labelled.gif", speed=1.2, label="05 · video", accent=ACCENTS[4]),
                    dict(path="17_rvideo/samples/showcase_0.gif", speed=3.0, label="17 · real video", accent=ACCENTS[16])],
             headline="Generate video, from digits to real clips", caption="a video DiT on Moving-MNIST, then the same model on UCF-101 in a 3-D causal VAE latent", accent=ACCENTS[4]),
        dict(items=[dict(path="01_engine/samples/race.gif", speed=1.0, label="01 · serving engine")],
             headline="Build the inference engine", caption="paged KV cache, prefix sharing, batched decode and Triton kernels: identical text, 5.4× faster", accent=ACCENTS[0]),
        dict(items=[dict(path="18_specdec/results/showcase_gallery.gif", speed=7.0, start=0.05, label="18 · DFlash")],
             headline="Train DFlash speculative decoding", caption="a block-diffusion drafter commits 3.05 tokens per verification step, token-for-token lossless", accent=ACCENTS[17]),
        dict(items=[dict(path="15_vla/results/pi0_L7a_go_to_the_green_square.gif", speed=1.0, label="15 · VLA, π0 head", accent=ACCENTS[14]),
                    dict(path="12_clip/samples/showcase_gallery.gif", speed=4.0, label="12 · CLIP", accent=ACCENTS[11]),
                    dict(path="02_vlm/samples/captions.gif", speed=1.6, label="02 · VLM", accent=ACCENTS[1])],
             headline="See, read, and act", caption="a vision-language-action policy, contrastive retrieval, and a captioner, all from the same base", accent=ACCENTS[14]),
    ]
    for c in clips:
        add(Showcase(t, 4.6, **c))
    add(Stats(t, 7.2))
    add(Cascade(t, 5.6))
    add(EndCard(t, 8.0, fade_out=1.0))
    return scenes


# ----------------------------------------------------------------------------- audio
def music(duration: float, sr: int = 44100, seed: int = 0) -> np.ndarray:
    """A soft pad over Am–F–C–G with a quiet arpeggio and a sub pulse. Stereo float32 in [-1, 1]."""
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t = np.arange(n) / sr
    bar = 3.6                                    # seconds per chord
    chords = [[57, 60, 64, 67], [53, 57, 60, 64], [48, 52, 55, 60], [55, 59, 62, 67]]   # MIDI, with 7ths
    f = lambda m: 440.0 * 2 ** ((m - 69) / 12)
    pad = np.zeros(n)
    for ci in range(int(math.ceil(duration / bar))):
        a, b = int(ci * bar * sr), min(n, int((ci + 1) * bar * sr))
        if a >= n:
            break
        seg = t[a:b] - t[a]
        env = np.minimum(1, seg / 0.8) * np.minimum(1, (bar - seg) / 0.8 + 0.2)
        env = np.clip(env, 0, 1)
        for m in chords[ci % 4]:
            for det in (-0.4, 0.0, 0.4):
                fr = f(m - 12) * 2 ** (det / 1200)
                pad[a:b] += 0.08 * env * np.sin(2 * np.pi * fr * t[a:b] + rng.uniform(0, 6.28))
            pad[a:b] += 0.03 * env * np.sin(2 * np.pi * f(m) * t[a:b])
    # one-pole low-pass to soften the sines
    y, alpha = np.zeros_like(pad), 0.08
    acc = 0.0
    for i in range(n):          # vectorised below would be nicer; 2M samples is fine
        acc += alpha * (pad[i] - acc)
        y[i] = acc
    pad = y
    # arpeggio: eighth notes, exp-decay sines, starts with the montage
    arp = np.zeros(n)
    step = bar / 8
    for k in range(int(duration / step)):
        t0 = k * step
        if t0 < 9.5 or t0 > duration - 5:
            continue
        ci = int(t0 / bar) % 4
        m = chords[ci][k % 4] + 12
        a = int(t0 * sr)
        L = min(n - a, int(0.6 * sr))
        tt = np.arange(L) / sr
        arp[a:a + L] += 0.07 * np.exp(-tt * 5) * np.sin(2 * np.pi * f(m) * tt)
    # sub pulse on the beat
    sub = np.zeros(n)
    for k in range(int(duration / (bar / 4))):
        t0 = k * bar / 4
        if t0 < 9.5 or t0 > duration - 5:
            continue
        a = int(t0 * sr)
        L = min(n - a, int(0.35 * sr))
        tt = np.arange(L) / sr
        sub[a:a + L] += 0.16 * np.exp(-tt * 9) * np.sin(2 * np.pi * 55 * tt)
    mono = pad + arp + sub
    fade = np.minimum(1, t / 1.5) * np.minimum(1, (duration - t) / 2.5)
    mono *= fade
    mono /= max(1e-6, np.abs(mono).max()) / 0.5
    # a little stereo width: delay one channel of the arpeggio by 12 ms
    d = int(0.012 * sr)
    right = mono.copy()
    right[d:] += 0.3 * arp[:-d] * fade[:-d]
    left = mono + 0.3 * arp * fade
    st = np.stack([left, right], 1)
    st /= max(1e-6, np.abs(st).max()) / 0.6
    return st.astype(np.float32)


# ----------------------------------------------------------------------------- render
def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def render(out: Path, W: int, H: int, fps: int, with_audio: bool, quiet: bool = False) -> None:
    scenes = build_timeline()
    duration = scenes[-1].end
    bd = Backdrop(W, H)
    frames = int(duration * fps)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wav = OUT_DIR / "_promo_music.wav"
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
    if with_audio:
        import wave
        st = music(duration)
        with wave.open(str(wav), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes((st * 32767).astype(np.int16).tobytes())
        cmd += ["-i", str(wav), "-c:a", "aac", "-b:a", "160k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(frames):
        t = i / fps
        acc = np.zeros((H, W, 3), dtype=np.float32)
        wsum = 0.0
        for sc in scenes:
            w = sc.weight(t)
            if w <= 0:
                continue
            fr = sc.render(t - sc.start, W, H, bd)
            acc += np.asarray(fr, dtype=np.float32) * w
            wsum += w
        if wsum > 0:
            acc /= wsum
            # a scene fading in/out alone fades from/to the backdrop colour
            acc = acc * min(1.0, wsum) + np.array(BG, dtype=np.float32) * (1 - min(1.0, wsum))
        proc.stdin.write(acc.clip(0, 255).astype(np.uint8).tobytes())
        if not quiet and i % (fps * 2) == 0:
            print(f"  {t:5.1f}s / {duration:.1f}s", flush=True)
    proc.stdin.close()
    proc.wait()
    if wav.exists():
        wav.unlink()
    if proc.returncode != 0:
        sys.exit(f"ffmpeg failed with {proc.returncode}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {duration:.1f} s, {W}x{H} @ {fps} fps)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="960x540 at 15 fps")
    ap.add_argument("--silent", action="store_true", help="also write promo_silent.mp4")
    ap.add_argument("--stills", action="store_true", help="write one PNG per scene midpoint to docs/share/promo_stills/")
    args = ap.parse_args()
    W, H, fps = (960, 540, 15) if args.preview else (1920, 1080, 30)
    if args.stills:
        d = OUT_DIR / "promo_stills"
        d.mkdir(parents=True, exist_ok=True)
        bd = Backdrop(W, H)
        for i, sc in enumerate(build_timeline()):
            fr = sc.render(sc.dur * 0.75, W, H, bd)
            fr.save(d / f"scene_{i:02d}_{type(sc).__name__}.png")
        print(f"stills in {d}")
        return
    suffix = "_preview" if args.preview else ""
    render(OUT_DIR / f"promo{suffix}.mp4", W, H, fps, with_audio=True)
    if args.silent:
        render(OUT_DIR / f"promo_silent{suffix}.mp4", W, H, fps, with_audio=False, quiet=True)


if __name__ == "__main__":
    main()
