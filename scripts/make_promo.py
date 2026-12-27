"""Render the one-minute promo video for the README / social from assets already in the repo.

    python scripts/make_promo.py                       # docs/share/promo.mp4 (English, 1920x1080, 30 fps, music)
    python scripts/make_promo.py --lang zh             # docs/share/promo_zh_16x9.mp4
    python scripts/make_promo.py --lang all --size all # 2 languages x 4 frames (16x9, 9x16, 1x1, 4x5)
    python scripts/make_promo.py --silent              # also writes a silent copy
    python scripts/make_promo.py --preview --stills    # one PNG per scene at half size, for a quick layout check
    python scripts/make_promo.py --cover --lang all --size 9x16   # cover / thumbnail PNGs

Every clip shown is a real run of a released checkpoint (the module showcase GIFs); the
numbers on the stat cards are the ones the handouts and README state. All on-screen text lives
in STRINGS (English and Chinese); vertical and square frames re-lay out each scene (cards stack,
chips go to two columns, the end card centres) rather than letterboxing the 16:9 one. Frames are drawn with
PIL and piped to the ffmpeg binary that ships with imageio-ffmpeg; the music bed is a few
detuned sines synthesised with numpy so the video is not silent, and is easy to replace.
"""
from __future__ import annotations

import argparse
import math
import re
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
STRINGS: dict[str, dict] = {
    "en": dict(
        cold1="You finished CS336.", cold2="You built a Transformer from scratch.", cold3="What's next?",
        title_sub="A post-CS336 course: 18 modern AI systems, grown from the same 400-line Transformer",
        what_head="Eighteen CS336-style assignments",
        what_cap="each one: a handout, a skeleton you fill in, tests that grade it, and a trained model to play with; read, write, test and play on a CPU",
        what_labels=["Handout", "Skeleton", "Tests", "Checkpoint"],
        what_subs=["background, equations, graded problems, a researcher's Notice", "docstrings are the spec; fill the TODO blocks",
                   "pytest -k grades each section against the reference", "trained here on one GPU; download and play"],
        title_cap="every clip below is a real run of a released checkpoint, trained in this repo on one GPU",
        showcases=[
            dict(headline="Generate images with a flow-matching DiT",
                 caption="text + a masked photo → the hole is painted in over 50 Euler steps", labels=["04 · image generation"]),
            dict(headline="Write text with a diffusion model, not left to right",
                 caption="a masked diffusion language model generates all 64 tokens in 32 parallel steps", labels=["03 · diffusion LM"]),
            dict(headline="Generate video, from digits to real clips",
                 caption="a video DiT on Moving-MNIST, then the same model on UCF-101 in a 3-D causal VAE latent", labels=["05 · video", "17 · real video"]),
            dict(headline="Build the inference engine",
                 caption="paged KV cache, prefix sharing, batched decode and Triton kernels: identical text, 5.4× faster", labels=["01 · serving engine"]),
            dict(headline="Train DFlash speculative decoding",
                 caption="a block-diffusion drafter commits 3.05 tokens per verification step, token-for-token lossless", labels=["18 · DFlash"]),
            dict(headline="See, read, and act",
                 caption="a vision-language-action policy, contrastive retrieval, and a captioner, all from the same base", labels=["15 · VLA, π0 head", "12 · CLIP", "02 · VLM"]),
        ],
        stats_head="Learn by building the core",
        stats=[("400", "lines of Transformer", "is where every module starts (CS336 A1)"),
               ("300–600", "lines per module", "to implement the core yourself; the tests grade them"),
               ("1–4", "GPU-hours", "to train each model from scratch, on one GPU"),
               ("501", "tests", "every section graded against a reference solution")],
        cascade_head="Eighteen modules. One Transformer.",
        modules=["LLM serving engine", "Vision-language model", "Diffusion language model", "Image generation (DiT)",
                 "Video generation", "Speech: ASR + TTS", "JEPA world model", "Decision models",
                 "Mixture of experts", "Omni-modal (hear + see)", "Audio LM + neural codec", "CLIP / SigLIP",
                 "Attention variants", "Autoregressive image LM", "Vision-language-action", "Quantization",
                 "Real video, 3-D VAE", "Speculative decoding"],
        end_line="After CS336, build everything.",
        end_foot="18 handouts · skeletons · 501 tests · checkpoints · MIT", end_scan="scan to open the repo",
    ),
    "zh": dict(
        cold1="你学完了 CS336。", cold2="你从零写出了一个 Transformer。", cold3="然后呢？",
        title_sub="一门后 CS336 课程：18 个现代 AI 系统，都从同一个 400 行的 Transformer 长出来",
        what_head="18 份 CS336 风格的作业",
        what_cap="每份：一份讲义、一份你来填的骨架代码、给它打分的测试、一个训练好的模型；读、写、测、玩只要 CPU",
        what_labels=["讲义", "骨架代码", "测试打分", "训练好的模型"],
        what_subs=["背景推导、公式、带分值的题、写给研究者的 Notice", "docstring 即规格，填 TODO 就行",
                   "pytest -k 逐节对照参考实现打分", "本仓库一张 GPU 训出来，下载即玩"],
        title_cap="下面每一段都是已发布 checkpoint 的真实运行；模型在本仓库里、一张 GPU 上训练",
        showcases=[
            dict(headline="用 flow matching DiT 生成图像",
                 caption="文本 + 遮住一块的照片 → 50 步 Euler 把洞补上", labels=["04 · 图像生成"]),
            dict(headline="用扩散模型写文本，不再从左到右",
                 caption="掩码扩散语言模型 32 步并行生成全部 64 个 token", labels=["03 · 扩散语言模型"]),
            dict(headline="生成视频：从手写数字到真实片段",
                 caption="Moving-MNIST 上的视频 DiT，再把同一模型放进 3D 因果 VAE 潜空间跑 UCF-101", labels=["05 · 视频", "17 · 真实视频"]),
            dict(headline="自己造推理引擎",
                 caption="paged KV cache、前缀共享、批量解码和 Triton 核：输出逐字一致，快 5.4 倍", labels=["01 · 推理引擎"]),
            dict(headline="训练 DFlash 投机解码",
                 caption="块扩散草稿器每次验证提交 3.05 个 token，逐 token 无损", labels=["18 · DFlash"]),
            dict(headline="看、读、动",
                 caption="VLA 策略、对比检索和图像描述，都来自同一个基座模型", labels=["15 · VLA，π0 头", "12 · CLIP", "02 · VLM"]),
        ],
        stats_head="动手造核心，边造边学",
        stats=[("400", "行 Transformer", "每个模块的起点（CS336 作业一）"),
               ("300–600", "行 / 模块", "自己实现核心，测试负责打分"),
               ("1–4", "GPU 小时", "每个模型在一张 GPU 上从零训练"),
               ("501", "个测试", "每一节都对照参考实现打分")],
        cascade_head="18 个模块，一个 Transformer。",
        modules=["LLM 推理引擎", "视觉语言模型", "扩散语言模型", "图像生成（DiT）",
                 "视频生成", "语音：ASR + TTS", "JEPA 世界模型", "决策模型",
                 "混合专家", "全模态（听 + 看）", "音频 LM + 神经编解码", "CLIP / SigLIP",
                 "注意力变体", "自回归图像 LM", "视觉-语言-动作", "量化",
                 "真实视频，3D VAE", "投机解码"],
        end_line="学完 CS336，把一切都造一遍。",
        end_foot="18 份 handout · 骨架代码 · 501 个测试 · checkpoint · MIT", end_scan="扫码打开仓库",
    ),
}
L: dict = STRINGS["en"]          # the active strings table; set_lang() switches it
LANG = "en"

FONT_DIR = Path("/usr/share/fonts")
CJK_FONT = next((p for p in [Path("/mnt/nvme/toyng/fonts/NotoSansSC-VF.ttf"),
                             Path.home() / ".local/share/fonts/NotoSansSC-VF.ttf",
                             FONT_DIR / "google-droid-sans-fonts/DroidSansFallbackFull.ttf"] if p.exists()), None)
# (file, variable-font weight or None) per kind; the zh set is one variable CJK face at five weights
FONT_SETS: dict[str, dict[str, tuple[Path | None, int | None]]] = {
    "en": {
        "display": (FONT_DIR / "cantarell/Cantarell-ExtraBold.otf", None),
        "bold": (FONT_DIR / "cantarell/Cantarell-Bold.otf", None),
        "regular": (FONT_DIR / "cantarell/Cantarell-Regular.otf", None),
        "light": (FONT_DIR / "cantarell/Cantarell-Light.otf", None),
        "mono": (FONT_DIR / "adobe-source-code-pro/SourceCodePro-Medium.otf", None),
    },
    "zh": {k: (CJK_FONT, w) for k, w in [("display", 900), ("bold", 700), ("regular", 400), ("light", 300), ("mono", 500)]},
}
_font_cache: dict[tuple[str, str, int], ImageFont.FreeTypeFont] = {}


def set_lang(lang: str) -> None:
    global L, LANG
    if lang not in STRINGS:
        sys.exit(f"unknown language {lang!r}; choose from {sorted(STRINGS)}")
    if lang == "zh" and CJK_FONT is None:
        sys.exit("no CJK font found; put NotoSansSC-VF.ttf in /mnt/nvme/toyng/fonts or ~/.local/share/fonts")
    L, LANG = STRINGS[lang], lang


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    key = (LANG, kind, size)
    if key not in _font_cache:
        p, weight = FONT_SETS[LANG][kind]
        if p is None or not p.exists():
            f = ImageFont.load_default()
        else:
            f = ImageFont.truetype(str(p), size)
            if weight is not None:
                try:
                    f.set_variation_by_axes([weight])
                except OSError:            # a static fallback face has no axes
                    pass
        _font_cache[key] = f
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


def wrap_text(s: str, f: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    """Greedy wrap to max_w px. Units are Latin/number runs, single spaces and single CJK characters,
    so Chinese breaks anywhere except inside a word like CS336 and never before closing punctuation."""
    d0 = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    if d0.textlength(s, font=f) <= max_w:
        return [s]
    units = re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-+×/:'’]*|\s|.", s)
    lines, cur = [], ""
    for u in units:
        cand = cur + u
        if cur and d0.textlength(cand, font=f) > max_w and u not in "，。；：、）》」！？,.;:)":
            lines.append(cur.rstrip())
            cur = u.lstrip()
        else:
            cur = cand
    if cur.strip():
        lines.append(cur.rstrip())
    return lines


def fit_font(kind: str, size: int, text: str, max_w: int) -> ImageFont.FreeTypeFont:
    """The font of `kind` at `size`, shrunk until `text` fits in max_w px (for names that must not wrap)."""
    d0 = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    f = font(kind, size)
    while size > 12 and d0.textlength(text, font=f) > max_w:
        size -= 2
        f = font(kind, size)
    return f


def text_layer(s: str, f: ImageFont.FreeTypeFont, fill: tuple, glow: tuple | None = None, pad: int = 40,
               max_w: int | None = None) -> Image.Image:
    """Text on a transparent layer, optionally with a soft glow behind it; wraps and centres at max_w."""
    lines = wrap_text(s, f, max_w) if max_w else [s]
    d0 = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    boxes = [d0.textbbox((0, 0), ln, font=f) for ln in lines]
    lh = int(f.size * 1.25)
    w = max(b[2] - b[0] for b in boxes) + 2 * pad
    h = (len(lines) - 1) * lh + max(b[3] - b[1] for b in boxes) + 2 * pad
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    def draw(target: Image.Image, colour: tuple) -> None:
        d = ImageDraw.Draw(target)
        for i, (ln, (x0, y0, x1, y1)) in enumerate(zip(lines, boxes)):
            x = pad + (w - 2 * pad - (x1 - x0)) // 2 - x0
            d.text((x, pad - y0 + i * lh), ln, font=f, fill=colour)

    if glow is not None:
        g = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw(g, (*glow, 160))
        layer.alpha_composite(g.filter(ImageFilter.GaussianBlur(14)))
    draw(layer, (*fill, 255))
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
SIZES = {"16x9": (1920, 1080), "9x16": (1080, 1920), "1x1": (1080, 1080), "4x5": (1080, 1350)}


class Frame:
    """Output geometry. `mode` picks the layout (land / square / port); `s` is the type scale, which
    grows with the aspect ratio so text stays legible on a phone-sized vertical frame."""

    def __init__(self, W: int, H: int):
        self.W, self.H = W, H
        r = H / W
        self.mode = "port" if r > 1.1 else "square" if abs(W - H) < 0.3 * W else "land"
        self.s = W / 1920 * (1.0 + 0.45 * clamp((r - 9 / 16) / (16 / 9 - 9 / 16)))
        self.text_w = int(W * 0.9)            # wrap width for centred headlines

    @property
    def land(self) -> bool:
        return self.mode == "land"

    @property
    def port(self) -> bool:
        return self.mode == "port"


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

    def render(self, t: float, fr: Frame, bd: "Backdrop") -> Image.Image:
        raise NotImplementedError


class ColdOpen(Scene):
    """'You finished CS336. You built a Transformer from scratch.' -> 'What's next?'"""

    def render(self, t, fr, bd):
        W, H, s = fr.W, fr.H, fr.s
        img = bd.render(self.start + t, 0.6)
        l1 = text_layer(L["cold1"], font("light", int(74 * s)), FG, max_w=fr.text_w)
        l2 = text_layer(L["cold2"], font("light", int(74 * s)), FG, max_w=fr.text_w)
        k1, k2 = ramp(t, 0.2, 0.9), ramp(t, 1.3, 0.9)
        fade = 1 - ramp(t, 3.3, 0.5)
        gap = l1.height / 2 + l2.height / 2 + 10 * s
        place(img, l1, W / 2, H * 0.46 - gap / 2 + (1 - k1) * 30 * s, alpha=k1 * fade)
        place(img, l2, W / 2, H * 0.46 + gap / 2 + (1 - k2) * 30 * s, alpha=k2 * fade)
        k3 = ramp(t, 3.6, 0.8)
        if k3 > 0:
            big = text_layer(L["cold3"], font("display", int(170 * s)), FG, glow=AMBER, max_w=fr.text_w)
            place(img, big, W / 2, H / 2, alpha=k3, scale=0.85 + 0.15 * k3)
        return img


class Title(Scene):
    """Title over the share-strip hero (every tile a real checkpoint run), slow push-in."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hero: Gif | None = None

    def render(self, t, fr, bd):
        W, H, s = fr.W, fr.H, fr.s
        if self.hero is None:
            name = "hero_3x6.gif" if fr.port else "hero_6x3.gif"
            self.hero = Gif(OUT_DIR / name, (W * 2, H * 2), speed=1.0)
        img = Image.new("RGB", (W, H), BG)
        hf = self.hero.at(t)
        zoom = 1.02 + 0.10 * ease_in_out(t / self.dur)
        # cover the frame: scale by the tighter side, centre-crop the rest
        sc = max(W * zoom / hf.width, H * zoom / hf.height) if not fr.land else W * zoom / hf.width
        hf = hf.resize((int(hf.width * sc), int(hf.height * sc)), Image.BILINEAR)
        hf = Image.eval(hf, lambda v: int(v * 0.55))
        cy = H * 0.56 if fr.land else H * 0.5
        img.paste(hf, ((W - hf.width) // 2, int(cy - hf.height / 2)))
        # dark vignette top and bottom so the type reads
        grad = Image.new("L", (1, H))
        for y in range(H):
            yy = y / H
            v = 1 - 0.9 * math.exp(-((yy - 0.30) / 0.22) ** 2)
            grad.putpixel((0, y), int(255 * clamp(v)))
        shade = Image.new("RGB", (W, H), BG)
        img = Image.composite(img, shade, grad.resize((W, H)))
        k = ramp(t, 0.2, 0.9)
        title = text_layer("nano-everything", fit_font("display", int(150 * s), "nano-everything", fr.text_w), FG, glow=(88, 166, 255))
        place(img, title, W / 2, H * 0.30 - (1 - k) * 20 * s, alpha=k, scale=0.94 + 0.06 * k)
        k2 = ramp(t, 1.0, 0.8)
        sub = text_layer(L["title_sub"], font("light", int(50 * s)), FG, max_w=fr.text_w)
        place(img, sub, W / 2, H * 0.30 + title.height / 2 + sub.height / 2 - 30 * s, alpha=k2)
        k3 = ramp(t, 1.8, 0.8)
        cap = text_layer(L["title_cap"], font("regular", int(30 * s)), AMBER, max_w=fr.text_w)
        place(img, cap, W / 2, H * 0.90, alpha=k3 * self.caption_alpha())
        return img

    def caption_alpha(self) -> float:
        return 1.0


class Cover(Title):
    """Thumbnail / cover image: the title frame at full brightness with the closing hook line in
    amber instead of the 'every clip below' caption, plus the footer."""

    def render(self, t, fr, bd):
        W, H, s = fr.W, fr.H, fr.s
        img = Title.render(self, t, fr, bd)
        y = H * 0.80 if fr.land else H * 0.76
        # a second dark band behind the hook line so it reads over the tiles
        grad = Image.new("L", (1, H))
        for yy in range(H):
            grad.putpixel((0, yy), int(255 * clamp(1 - 0.85 * math.exp(-((yy / H - y / H) / 0.13) ** 2))))
        img = Image.composite(img, Image.new("RGB", (W, H), BG), grad.resize((W, H)))
        hook = text_layer(L["end_line"], font("display", int((72 if fr.land else 84) * s)), AMBER, glow=(120, 80, 0), max_w=fr.text_w)
        foot = text_layer(L["end_foot"], font("regular", int(30 * s)), FG, max_w=fr.text_w)
        place(img, hook, W / 2, y)
        place(img, foot, W / 2, y + (hook.height - 80) / 2 + 40 * s + (foot.height - 80) / 2)
        return img

    def caption_alpha(self) -> float:
        return 0.0


def labelled_card(pic: Image.Image, label: str | None, accent: tuple, s: float, card_w: int | None = None,
                  sub: str | None = None) -> Image.Image:
    """A rounded card holding a picture, a label pill under it and an optional small sub-caption."""
    cw = card_w or pic.width + int(60 * s)
    sub_lines = wrap_text(sub, font("regular", int(20 * s)), cw - int(60 * s)) if sub else []
    ch = pic.height + int(116 * s) + len(sub_lines) * int(26 * s)
    card = rounded_card(cw, ch, accent, radius=int(26 * s), glow=int(44 * s))
    pad = int(44 * s) + 4
    px = pad + (cw - pic.width) // 2
    card.paste(pic, (px, pad + int(30 * s)))
    d = ImageDraw.Draw(card)
    by = pad + int(30 * s) + pic.height + int(16 * s)
    if label:
        lf = font("mono", int(24 * s))
        tw = d.textlength(label, font=lf)
        d.rounded_rectangle([px, by, px + tw + int(26 * s), by + int(40 * s)], radius=int(10 * s), fill=(*accent, 235))
        d.text((px + int(13 * s), by + int(6 * s)), label, font=lf, fill=(12, 14, 18))
    for i, ln in enumerate(sub_lines):
        d.text((px, by + int(52 * s) + i * int(26 * s)), ln, font=font("regular", int(20 * s)), fill=DIM)
    return card


def text_panel(lines: list[tuple[str, tuple]], w: int, h: int, s: float, size: int = 21) -> Image.Image:
    """A dark code/terminal panel: (text, colour) lines in the mono face, wrapped to the width."""
    img = Image.new("RGB", (w, h), (14, 16, 21))
    d = ImageDraw.Draw(img)
    f = font("mono", int(size * s))
    lh = int(size * s * 1.45)
    y = int(14 * s)
    for text, col in lines:
        for ln in (wrap_text(text, f, w - int(28 * s)) if text else [""]):
            if y + lh > h - int(10 * s):
                return img
            d.text((int(14 * s), y), ln, font=f, fill=col)
            y += lh
    return img


class WhatItIs(Scene):
    """What a module is: four real artifacts side by side (a handout page, a skeleton stub with
    its TODO block, the pytest run, a play command) so the demos that follow have a frame."""

    ACC = [(88, 166, 255), (255, 184, 77), (63, 185, 80), (188, 140, 255)]

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.pics: list[Image.Image] | None = None
        self.card_w = 0

    def artifacts(self, box: tuple[int, int], s: float) -> list[Image.Image]:
        w, h = box
        # 1. the handout: page 1 of Module 18 (title + contents), rendered from the PDF
        import fitz                                               # pymupdf
        page = fitz.open(MOD / "18_specdec" / "handout.pdf")[0]
        pm = page.get_pixmap(dpi=140)
        pg = Image.frombytes("RGB", (pm.width, pm.height), pm.samples)
        pg = pg.crop((int(pg.width * 0.08), int(pg.height * 0.10), int(pg.width * 0.92), int(pg.height * 0.95)))
        # same shape as the code panels: crop the page region to the box's aspect ratio, top-anchored
        th = min(pg.height, int(pg.width * h / w))
        handout = pg.crop((0, 0, pg.width, th)).resize((w, h), Image.LANCZOS)
        # 2. the skeleton: a stub's signature, the first docstring line and its TODO block
        src = (ROOT / "nano_everything" / "specdec" / "skeleton.py").read_text().split("\n")
        i = next(k for k, ln in enumerate(src) if ln.startswith("def residual_distribution"))
        j = next(k for k in range(i, len(src)) if "raise NotImplementedError" in src[k])
        code = [(src[i], (121, 192, 255)), (src[i + 1], DIM), ("    ...", DIM)]
        code += [(ln, AMBER if "TODO" in ln or ln.strip().startswith("#   ") else DIM) for ln in src[j - 6:j] if "Grader" not in ln]
        code += [(src[j], (255, 123, 114))]
        skeleton = text_panel(code, w, h, s, size=19)
        # 3. the tests: the grader command and the real run of Module 18 on a CPU
        tests = text_panel([
            ("$ SPECDEC_IMPL=skeleton python -m pytest modules/18_specdec -k residual", FG),
            ("FAILED test_residual_distribution - NotImplementedError", (255, 123, 114)),
            ("", DIM),
            ("$ python -m pytest modules/18_specdec -q", FG),
            (".......................ss                 [100%]", GREEN),
            ("23 passed, 2 skipped in 8.17s", GREEN),
            ("", DIM),
            ("$ python -m pytest modules -q", FG),
            ("501 passed", GREEN),
        ], w, h, s)
        # 4. the checkpoint: download, then play (the base model's seed-0 story from the hero)
        play = text_panel([
            ("$ bash scripts/download_checkpoints.sh", FG),
            ("→ data/<track>/ckpt/, ~4 GB", DIM),
            ("", DIM),
            ("$ python -m nano_everything.engine.play chat --prompt \"Once upon a time\"", FG),
            ("Once upon a time, there was a little robot who loved to help people. One day, he saw a "
             "helpless little bird that fell from its nest. The bird could not fly because its wing was "
             "hurt. The robot wanted to help the bird ...", (126, 231, 135)),
            ("102 tok/s, seed 0", DIM),
        ], w, h, s)
        return [handout, skeleton, tests, play]

    def render(self, t, fr, bd):
        W, H, s = fr.W, fr.H, fr.s
        gap = int(32 * s)
        cols = 4 if fr.land else 2
        if self.pics is None:
            self.card_w = (int(0.94 * W) - (cols - 1) * gap) // cols
            if fr.land:
                box_h = int(0.60 * H) - int(116 * s) - 2 * int(26 * s)
            else:
                box_h = (int(0.62 * H) - gap) // 2 - int(116 * s) - 2 * int(26 * s)
            self.pics = self.artifacts((self.card_w - int(60 * s), box_h), s)
        img = bd.render(self.start + t, 0.35)
        k = ramp(t, 0.0, 0.7)
        head = text_layer(L["what_head"], font("display", int(64 * s)), FG, glow=AMBER, max_w=fr.text_w)
        place(img, head, W / 2, (H * 0.125 if fr.land else H * 0.10) - (1 - k) * 20 * s, alpha=k)
        cap = text_layer(L["what_cap"], font("regular", int(36 * s)), DIM, max_w=fr.text_w)
        place(img, cap, W / 2, H * 0.915, alpha=ramp(t, 0.6, 0.7))
        cards = [labelled_card(p, lab, acc, s, card_w=self.card_w, sub=sub)
                 for p, lab, sub, acc in zip(self.pics, L["what_labels"], L["what_subs"], self.ACC)]
        glow_pad = 2 * (int(44 * s) + 4)
        rows = (len(cards) + cols - 1) // cols
        ch = max(c.height - glow_pad for c in cards)
        y0 = (H * 0.53 if fr.land else H * 0.52) - (rows * ch + (rows - 1) * gap) / 2
        x0 = W / 2 - (cols * self.card_w + (cols - 1) * gap) / 2
        for i, c in enumerate(cards):
            kk = ramp(t, 0.2 + 0.3 * i, 0.7)
            r, col = divmod(i, cols)
            cx = x0 + col * (self.card_w + gap) + self.card_w / 2
            cy = y0 + r * (ch + gap) + (c.height - glow_pad) / 2
            place(img, c, cx, cy + (1 - kk) * 24 * s, alpha=kk, scale=0.94 + 0.06 * kk)
        return img


class Showcase(Scene):
    """One to three GIF cards with a module badge and a one-line caption: a row in landscape and
    square frames, a column in portrait."""

    def __init__(self, start, dur, items: list[dict], headline: str, caption: str, accent: tuple, **kw):
        super().__init__(start, dur, **kw)
        self.items, self.headline, self.caption, self.accent = items, headline, caption, accent
        self.gifs: list[Gif] | None = None

    def load(self, fr: Frame):
        W, H, s, n = fr.W, fr.H, fr.s, len(self.items)
        gap = int(40 * s)
        if fr.land:
            area_w, area_h = int((1560 if n == 1 else 1640) * s), int(700 * s)
        elif fr.port:
            area_w, area_h = int(0.90 * W), int(0.64 * H)
        else:
            area_w, area_h = int(0.92 * W), int(0.60 * H)
        self.grid = fr.port and n == 3                 # one tall card on the left, two stacked on the right
        if self.grid:
            lw = int(0.40 * area_w)
            rw = area_w - lw - gap
            boxes = [(lw - int(60 * s), area_h - int(116 * s))] + [(rw - int(60 * s), (area_h - gap) // 2 - int(116 * s))] * 2
        elif fr.port:
            per_h = (area_h - (n - 1) * gap) // n
            boxes = [(area_w - int(60 * s), per_h - int(116 * s))] * n
        else:
            per_w = (area_w - (n - 1) * gap) // n
            boxes = [(per_w - int(60 * s), area_h - int(116 * s))] * n
        self.gifs = [Gif(MOD / it["path"], box, speed=it.get("speed", 1.0), start=it.get("start", 0.0)) for it, box in zip(self.items, boxes)]
        self.card_w = None

    def card(self, g: Gif, it: dict, t: float, s: float) -> Image.Image:
        return labelled_card(g.at(max(0.0, t - 0.2)), it.get("label"), it.get("accent", self.accent), s, card_w=self.card_w)

    def render(self, t, fr, bd):
        W, H, s = fr.W, fr.H, fr.s
        if self.gifs is None:
            self.load(fr)
        img = bd.render(self.start + t, 0.35)
        k = ramp(t, 0.0, 0.7)
        head = text_layer(self.headline, font("display", int(64 * s)), FG, glow=self.accent, max_w=fr.text_w)
        place(img, head, W / 2, (H * 0.125 if fr.land else H * 0.10) - (1 - k) * 20 * s, alpha=k)
        cap_k = ramp(t, 0.5, 0.7)
        cap = text_layer(self.caption, font("regular", int(36 * s)), DIM, max_w=fr.text_w)
        place(img, cap, W / 2, H * 0.915, alpha=cap_k)
        cards = [self.card(g, it, t, s) for g, it in zip(self.gifs, self.items)]
        glow_pad = 2 * (int(44 * s) + 4)                                # rounded_card adds this around the card
        gap = int(40 * s)
        ks = [ramp(t, 0.1 + 0.15 * i, 0.7) for i in range(len(cards))]
        cy = H * 0.53 if fr.land else H * 0.52
        if self.grid:
            left, right = cards[0], cards[1:]
            lw, lh = left.width - glow_pad, left.height - glow_pad
            rw = max(c.width - glow_pad for c in right)
            rh = sum(c.height - glow_pad for c in right) + gap
            total_w = lw + gap + rw
            x0 = W / 2 - total_w / 2
            place(img, left, x0 + lw / 2, cy + (1 - ks[0]) * 24 * s, alpha=ks[0], scale=0.94 + 0.06 * ks[0])
            y = cy - rh / 2
            for c, kk in zip(right, ks[1:]):
                h = c.height - glow_pad
                place(img, c, x0 + lw + gap + rw / 2, y + h / 2 + (1 - kk) * 24 * s, alpha=kk, scale=0.94 + 0.06 * kk)
                y += h + gap
        elif fr.port:
            total = sum(c.height - glow_pad for c in cards) + gap * (len(cards) - 1)
            y = H * 0.53 - total / 2
            for c, kk in zip(cards, ks):
                h = c.height - glow_pad
                place(img, c, W / 2, y + h / 2 + (1 - kk) * 24 * s, alpha=kk, scale=0.94 + 0.06 * kk)
                y += h + gap
        else:
            total = sum(c.width - glow_pad for c in cards) + gap * (len(cards) - 1)
            x = W / 2 - total / 2
            for c, kk in zip(cards, ks):
                w = c.width - glow_pad
                place(img, c, x + w / 2, cy + (1 - kk) * 24 * s, alpha=kk, scale=0.94 + 0.06 * kk)
                x += w + gap
        return img


class Stats(Scene):
    """Four stat cards, staggered, with the leading number counting up."""

    ACC = [(88, 166, 255), (255, 123, 114), (63, 185, 80), (255, 184, 77)]

    def render(self, t, fr, bd):
        W, H, s = fr.W, fr.H, fr.s
        img = bd.render(self.start + t, 0.35)
        k0 = ramp(t, 0.0, 0.6)
        head = text_layer(L["stats_head"], font("display", int(72 * s)), FG, max_w=fr.text_w)
        place(img, head, W / 2, H * 0.14, alpha=k0)
        cols = 1 if fr.port else 2
        gap = int(40 * s)
        cw = int(820 * s) if fr.land else (int(0.92 * W) - (cols - 1) * gap) // cols
        ch = int(300 * s) if fr.land else int(250 * s) if fr.port else int(340 * s)
        x0 = (W - cols * cw - (cols - 1) * gap) // 2
        y0 = int(H * 0.26)
        for i, ((num, unit, line), acc) in enumerate(zip(L["stats"], self.ACC)):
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
            for j, ln in enumerate(wrap_text(line, lf, cw - int(84 * s))):
                d.text((pad + int(42 * s), pad + int(212 * s) + j * int(lf.size * 1.25)), ln, font=lf, fill=DIM)
            cx = x0 + (i % cols) * (cw + gap) + cw / 2
            cy = y0 + (i // cols) * (ch + gap) + ch / 2
            place(img, card, cx, cy + (1 - k) * 30 * s, alpha=k, scale=0.96 + 0.04 * k)
        return img


class Cascade(Scene):
    """The eighteen module chips pop in, then the closing line."""

    def render(self, t, fr, bd):
        W, H, s = fr.W, fr.H, fr.s
        img = bd.render(self.start + t, 0.35)
        k0 = ramp(t, 0.0, 0.6)
        head = text_layer(L["cascade_head"], font("display", int(72 * s)), FG, max_w=fr.text_w)
        place(img, head, W / 2, H * 0.13, alpha=k0)
        cols = 2 if fr.port else 3
        gx, gy, ch = int(28 * s), int(18 * s), int(84 * s)
        cw = int(560 * s) if fr.land else (int(0.92 * W) - (cols - 1) * gx) // cols
        x0 = (W - cols * cw - (cols - 1) * gx) // 2
        y0 = int(H * 0.22)
        f_num = font("mono", int(26 * s))
        for i, name in enumerate(L["modules"]):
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
            size = int(31 * s)
            f_name = font("bold", size)
            while d.textlength(name, font=f_name) > cw - int(94 * s) and size > 12:   # shrink to fit the chip
                size -= 1
                f_name = font("bold", size)
            d.text((int(80 * s), int(42 * s)), name, font=f_name, fill=FG, anchor="lm")
            cx = x0 + c * (cw + gx) + cw / 2
            cy = y0 + r * (ch + gy) + ch / 2
            side = 1 if c == cols - 1 else -1 if c == 0 else 0
            place(img, chip, cx + (1 - k) * 40 * s * side, cy, alpha=k, scale=0.9 + 0.1 * k)
        return img


class EndCard(Scene):
    """Closing line, name + URL, a scannable QR code (held long enough to scan): side by side in
    landscape, stacked in square and portrait frames."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.qr: Image.Image | None = None

    def render(self, t, fr, bd):
        W, H, s = fr.W, fr.H, fr.s
        img = bd.render(self.start + t, 0.6)
        k = ramp(t, 0.0, 0.8)
        k2 = ramp(t, 0.7, 0.8)
        k3 = ramp(t, 1.4, 0.8)
        kq = ramp(t, 1.0, 0.8)
        line = text_layer(L["end_line"], font("display", int(104 * s)), FG, glow=AMBER, max_w=fr.text_w)
        name = text_layer("nano-everything", fit_font("display", int(78 * s), "nano-everything", fr.text_w), (88, 166, 255))
        url = text_layer("github.com/Taosheng-ty/nano-everything", fit_font("mono", int(36 * s), "github.com/Taosheng-ty/nano-everything", fr.text_w), FG)
        foot = text_layer(L["end_foot"], font("regular", int(30 * s)), DIM, max_w=fr.text_w)
        lab = text_layer(L["end_scan"], font("regular", int(28 * s)), DIM)
        if self.qr is None:
            qp = OUT_DIR / "qr_repo.png"
            self.qr = Image.open(qp).convert("RGB") if qp.exists() else None
        pad = 40                                                          # text_layer's transparent margin
        if fr.land:
            lx = W * 0.36
            place(img, line, W / 2, H * 0.21 - (1 - k) * 20 * s, alpha=k, scale=0.95 + 0.05 * k)
            place(img, name, lx, H * 0.47, alpha=k2)
            place(img, url, lx, H * 0.575, alpha=k2)
            place(img, foot, lx, H * 0.67, alpha=k3)
            side = int(470 * s)
            qx, qy = W * 0.745, H * 0.555
        else:
            # one centred column: line, name, URL, QR tile, scan label, footer, vertically centred
            side = int(max(470 * s, 0.34 * W))
            rows = [(line, k, 56 * s), (name, k2, 14 * s), (url, k2, 56 * s)]
            heights = [l.height - 2 * pad for l, _, _ in rows]
            tile_h = side + int(60 * s)
            total = sum(heights) + sum(g for _, _, g in rows) + tile_h + 44 * s + (lab.height - 2 * pad) + 60 * s + (foot.height - 2 * pad)
            y = max(H * 0.05, H / 2 - total / 2)
            for (layer, kk, gap), h in zip(rows, heights):
                place(img, layer, W / 2, y + h / 2 - (1 - kk) * 20 * s, alpha=kk)
                y += h + gap
            qx, qy = W / 2, y + tile_h / 2
            place(img, foot, W / 2, qy + tile_h / 2 + 44 * s + (lab.height - 2 * pad) + 60 * s + (foot.height - 2 * pad) / 2, alpha=k3)
        if self.qr is not None:
            tile = Image.new("RGBA", (side + int(60 * s), side + int(60 * s)), (0, 0, 0, 0))
            ImageDraw.Draw(tile).rounded_rectangle([0, 0, tile.width - 1, tile.height - 1], radius=int(26 * s), fill=(255, 255, 255, 255))
            q = self.qr.resize((side, side), Image.NEAREST)
            tile.paste(q, (int(30 * s), int(30 * s)))
            glow = rounded_card(tile.width, tile.height, (88, 166, 255), radius=int(26 * s), glow=int(44 * s))
            place(img, glow, qx, qy, alpha=kq * 0.9, scale=0.96 + 0.04 * kq)
            place(img, tile, qx, qy, alpha=kq, scale=0.96 + 0.04 * kq)
            place(img, lab, qx, qy + tile.height / 2 + int(44 * s), alpha=kq)
        return img


# clips per showcase scene, in order; headline / caption / labels come from the strings table
CLIPS = [
    dict(items=[dict(path="04_imggen/samples/bear_denoise.gif", speed=2.2)], accent=ACCENTS[3]),
    dict(items=[dict(path="03_dlm/samples/denoise.gif", speed=5.0, start=0.12)], accent=ACCENTS[2]),
    dict(items=[dict(path="05_video/samples/play_37_labelled.gif", speed=1.2, accent=ACCENTS[4]),
                dict(path="17_rvideo/samples/showcase_0.gif", speed=3.0, accent=ACCENTS[16])], accent=ACCENTS[4]),
    dict(items=[dict(path="01_engine/samples/race.gif", speed=1.0)], accent=ACCENTS[0]),
    dict(items=[dict(path="18_specdec/results/showcase_gallery.gif", speed=7.0, start=0.05)], accent=ACCENTS[17]),
    dict(items=[dict(path="15_vla/results/pi0_L7a_go_to_the_green_square.gif", speed=1.0, accent=ACCENTS[14]),
                dict(path="12_clip/samples/showcase_gallery.gif", speed=4.0, accent=ACCENTS[11]),
                dict(path="02_vlm/samples/captions.gif", speed=1.6, accent=ACCENTS[1])], accent=ACCENTS[14]),
]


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
    add(WhatItIs(t, 6.8))
    for c, txt in zip(CLIPS, L["showcases"]):
        items = [dict(it, label=lab) for it, lab in zip(c["items"], txt["labels"])]
        add(Showcase(t, 4.3, items=items, headline=txt["headline"], caption=txt["caption"], accent=c["accent"]))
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


def render(out: Path, fr: Frame, fps: int, with_audio: bool, quiet: bool = False) -> None:
    W, H = fr.W, fr.H
    scenes = build_timeline()
    duration = scenes[-1].end
    bd = Backdrop(W, H)
    frames = int(duration * fps)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wav = OUT_DIR / f"_promo_music_{W}x{H}.wav"
    part = out.with_name(out.stem + ".part.mp4")           # renamed on success, so a crash leaves no half file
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
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part)]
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
            f = sc.render(t - sc.start, fr, bd)
            acc += np.asarray(f, dtype=np.float32) * w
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
    part.replace(out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {duration:.1f} s, {W}x{H} @ {fps} fps)")


def out_name(lang: str, size: str, silent: bool = False, preview: bool = False) -> Path:
    """promo.mp4 is the English 16:9 render the README links; every other variant is named."""
    stem = "promo" if (lang, size) == ("en", "16x9") else f"promo_{lang}_{size}"
    if silent:
        stem += "_silent"
    if preview:
        stem += "_preview"
    return OUT_DIR / f"{stem}.mp4"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", default="en", choices=[*STRINGS, "all"], help="on-screen language (default en)")
    ap.add_argument("--size", default="16x9", choices=[*SIZES, "all"], help="frame: 16x9 1920x1080, 9x16 1080x1920, 1x1 1080x1080, 4x5 1080x1350")
    ap.add_argument("--preview", action="store_true", help="half resolution at 15 fps")
    ap.add_argument("--silent", action="store_true", help="also write a silent copy")
    ap.add_argument("--stills", action="store_true", help="write one PNG per scene midpoint to docs/share/promo_stills/<lang>_<size>/")
    ap.add_argument("--cover", action="store_true", help="write the cover image docs/share/promo_cover_<lang>_<size>.png instead of a video")
    args = ap.parse_args()
    langs = list(STRINGS) if args.lang == "all" else [args.lang]
    sizes = list(SIZES) if args.size == "all" else [args.size]
    for lang in langs:
        set_lang(lang)
        for size in sizes:
            W, H = SIZES[size]
            fps = 15 if args.preview else 30
            if args.preview:
                W, H = W // 2, H // 2
            fr = Frame(W, H)
            if args.cover:
                dst = OUT_DIR / f"promo_cover_{lang}_{size}.png"
                Cover(0.0, 5.2).render(4.0, fr, Backdrop(W, H)).save(dst, optimize=True)
                print(f"wrote {dst}")
                continue
            if args.stills:
                d = OUT_DIR / "promo_stills" / f"{lang}_{size}"
                d.mkdir(parents=True, exist_ok=True)
                bd = Backdrop(W, H)
                for i, sc in enumerate(build_timeline()):
                    sc.render(sc.dur * 0.75, fr, bd).save(d / f"scene_{i:02d}_{type(sc).__name__}.png")
                print(f"stills in {d}")
                continue
            render(out_name(lang, size, preview=args.preview), fr, fps, with_audio=True)
            if args.silent:
                render(out_name(lang, size, silent=True, preview=args.preview), fr, fps, with_audio=False, quiet=True)


if __name__ == "__main__":
    main()
