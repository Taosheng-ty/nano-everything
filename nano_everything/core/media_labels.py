"""Shared INPUT / OUTPUT banner for demo GIFs and figures (README, handouts, hero).

Every showcase asset marks what went *into* the model and what came *out* with the same
two pills, so a reader can tell the prompt from the generation at a glance:

    from nano_everything.core.media_labels import io_banner, with_banner
    frame = with_banner(frame, io_banner(frame.width, "A big brown bear sitting in the grass.",
                                         output="inpainted 64x64 image"))

`io_banner` draws a dark strip with an amber INPUT pill and the input text in large type
(wrapped), optionally followed by a green OUTPUT pill and text. `with_banner` stacks the
banner above a frame. Both are pure PIL; fonts come from matplotlib's bundled DejaVu so
the result is identical on every host.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BG = (14, 17, 22)
FG = (236, 240, 244)
DIM = (150, 158, 168)
INPUT_COLOR = (255, 166, 87)    # amber
OUTPUT_COLOR = (63, 185, 80)    # green


def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    import matplotlib
    base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    name = {(False, False): "DejaVuSans.ttf", (True, False): "DejaVuSans-Bold.ttf",
            (False, True): "DejaVuSansMono.ttf", (True, True): "DejaVuSansMono-Bold.ttf"}[(bold, mono)]
    p = base / name
    return ImageFont.truetype(str(p), size) if p.exists() else ImageFont.load_default()


def _pill(d: ImageDraw.ImageDraw, x: int, y: int, label: str, color, size: int) -> int:
    f = font(size - 4, bold=True)
    w = int(d.textlength(label, font=f)) + 18
    h = size + 8
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=color)
    d.text((x + w // 2, y + h // 2), label, fill=(12, 14, 18), font=f, anchor="mm")
    return w


def io_banner(width: int, input_text: str, output: str | None = None, *, size: int | None = None,
              input_label: str = "INPUT", output_label: str = "OUTPUT", quote: bool = True) -> Image.Image:
    """A banner of the given width: INPUT pill + text, then (optionally) OUTPUT pill + text."""
    size = size or max(16, min(30, width // 34))
    pad = max(10, size // 2)
    f = font(size, bold=True)
    rows: list[tuple[str, tuple, str]] = []
    text = f"\u201c{input_text}\u201d" if quote and input_text else input_text
    rows.append((input_label, INPUT_COLOR, text))
    if output:
        rows.append((output_label, OUTPUT_COLOR, output))
    # measure
    probe = ImageDraw.Draw(Image.new("RGB", (width, 10)))
    pill_w = max(_pill(probe, -1000, -1000, lbl, col, size) for lbl, col, _ in rows)
    text_x = pad + pill_w + pad
    max_w = width - text_x - pad

    def wrap(t: str) -> list[str]:          # measured wrapping, so bold text never clips
        lines, cur = [], ""
        for word in t.split():
            cand = f"{cur} {word}".strip()
            if cur and probe.textlength(cand, font=f) > max_w:
                lines.append(cur)
                cur = word
            else:
                cur = cand
        return lines + [cur] if cur or not lines else lines

    wrapped = [(lbl, col, wrap(t)) for lbl, col, t in rows]
    line_h = size + 8
    height = pad + sum(len(ls) * line_h + pad for _, _, ls in wrapped)
    im = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(im)
    y = pad
    for lbl, col, lines in wrapped:
        _pill(d, pad, y, lbl, col, size)
        for ln in lines:
            d.text((text_x, y + 4), ln, fill=FG, font=f)
            y += line_h
        y += pad
    return im


def with_banner(frame: Image.Image, banner: Image.Image, gap: int = 0) -> Image.Image:
    """Stack `banner` above `frame` (frame is resized to the banner width if narrower/wider)."""
    frame = frame.convert("RGB")
    if frame.width != banner.width:
        s = banner.width / frame.width
        frame = frame.resize((banner.width, max(1, int(frame.height * s))), Image.LANCZOS)
    out = Image.new("RGB", (banner.width, banner.height + gap + frame.height), BG)
    out.paste(banner, (0, 0))
    out.paste(frame, (0, banner.height + gap))
    return out


def label_gif(src: str | Path, dst: str | Path, input_text: str, output: str | None = None, **kw) -> None:
    """Re-save a GIF with the banner stacked above every frame (durations preserved)."""
    from PIL import ImageSequence
    im = Image.open(src)
    frames, durs = [], []
    banner = None
    for fr in ImageSequence.Iterator(im):
        fr = fr.convert("RGB")
        if banner is None:
            banner = io_banner(fr.width, input_text, output, **kw)
        frames.append(with_banner(fr, banner))
        durs.append(fr.info.get("duration", im.info.get("duration", 100)))
    frames[0].save(dst, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
