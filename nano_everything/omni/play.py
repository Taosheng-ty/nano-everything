#!/usr/bin/env python
"""Play with the trained omni-modal LM (modules/10_omni/README.md, "Try it").

    python -m nano_everything.omni.play --audio clip.wav                      # transcribe speech
    python -m nano_everything.omni.play --image photo.jpg                     # caption a picture
    python -m nano_everything.omni.play --audio clip.wav --image photo.jpg    # hear AND see: transcript, caption,
                                                                           #   and "does the speech match the picture?"
    python -m nano_everything.omni.play --image photo.jpg --text "caption:"   # your own prompt after the modalities
    python -m nano_everything.omni.play --demo 3                              # held-out examples of every kind

Loads ``data/omni/ckpt/final.pt`` (``bash scripts/download_checkpoints.sh omni``) unless ``--ckpt`` says
otherwise. Audio: any WAV/FLAC/OGG at any sample rate (stereo is averaged, the Module 6 resampler brings
it to 16 kHz). Images: any jpg/png, resized to 256 px on the short side and center-cropped to 224 like the
training data. CPU is fine (a few seconds per example). ``--demo`` needs the prepared data of this module
and of Modules 2 and 6 under ``$NANO_DATA``. With ``--audio`` and ``--image`` together a PNG of the mel,
the picture and the answers is written under ``data/omni/play/`` (``--figure`` to choose the path).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nano_everything.vlm import reference as V  # noqa: E402
from nano_everything.omni.train import (  # noqa: E402
    CROP, DEFAULT_CKPT, EOS, GRID, N_IMG_TOK, PATCH, PROMPT_CAPTION, PROMPT_MATCH, F8kData, LJData, _ragged_prefix,
    _tok, caption_images, load_trained, transcribe_mels,
)
from nano_everything.omni.train import COCO as COCO_DIR  # noqa: E402
from nano_everything.omni.train import F8K as F8K_DIR  # noqa: E402
from nano_everything.omni.train import LJ_FEATURES as LJ_FEATURES_PATH  # noqa: E402
from nano_everything.core.paths import data_dir, require_ckpt, require_file, set_threads  # noqa: E402
from nano_everything.vlm.train import _resize_center_crop  # noqa: E402

LJ_WAVS = data_dir("speech") / "LJSpeech-1.1" / "wavs"
COCO_RAW = data_dir("vlm") / "raw" / "val2017"


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_audio(path: str, OM, device) -> tuple[torch.Tensor, float]:
    """Any audio file → raw log-mel ``(T, 80)`` at 100 Hz and the duration in seconds."""
    import soundfile as sf
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    w = torch.from_numpy(wav).mean(1)[None].to(device)
    mel = OM.log_mel_frames(w, sr)[0]
    return mel, w.shape[1] / sr


def load_image(path: str) -> torch.Tensor:
    """Any image file → uint8 ``(1, 256, 256, 3)`` (short side 256, center crop), as the training data."""
    return torch.from_numpy(_resize_center_crop(path, 256))[None]


@torch.no_grad()
def answer(model, OM, cfg, tok, device, mel: torch.Tensor | None, image: torch.Tensor | None, prompt: str,
           max_new_tokens: int, temperature: float, top_p: float) -> str:
    """Generate text after [audio][image] prompt."""
    n_audio = [OM.audio_token_count(mel.shape[0])] if mel is not None else [0]
    ids, pl = _ragged_prefix(OM, cfg, tok.encode(prompt), n_audio, N_IMG_TOK if image is not None else 0)
    kw = {}
    if image is not None:
        imgs = image[:, (256 - CROP) // 2:(256 - CROP) // 2 + CROP, (256 - CROP) // 2:(256 - CROP) // 2 + CROP].to(device)
        kw["patches"], kw["grid"] = V.patchify_batch(V.normalize_uint8_batch(imgs), PATCH)
    if mel is not None:
        kw["mels"], kw["mel_lengths"] = mel[None].to(device).float(), torch.tensor([mel.shape[0]], device=device)
    gen = model.generate(ids.to(device), pl.to(device), max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, **kw)[0]
    return tok.decode(gen).strip()


@torch.no_grad()
def yes_no(model, OM, cfg, tok, device, mel: torch.Tensor, image: torch.Tensor) -> float:
    """P(yes) for "does the speech match the picture?" from the two answer tokens."""
    ids, pl = _ragged_prefix(OM, cfg, tok.encode(PROMPT_MATCH), [OM.audio_token_count(mel.shape[0])], N_IMG_TOK)
    imgs = image[:, (256 - CROP) // 2:(256 - CROP) // 2 + CROP, (256 - CROP) // 2:(256 - CROP) // 2 + CROP].to(device)
    patches, grid = V.patchify_batch(V.normalize_uint8_batch(imgs), PATCH)
    lp = model.answer_logprobs(ids.to(device), pl.to(device), tok.encode(" yes") + tok.encode(" no"), patches=patches, grid=grid,
                               mels=mel[None].to(device).float(), mel_lengths=torch.tensor([mel.shape[0]], device=device))
    p = torch.softmax(lp[0], -1)
    return float(p[0])


def save_figure(path: Path, mel: torch.Tensor, image: torch.Tensor | None, lines: list[str]) -> None:
    """Mel on top, picture (if any) bottom-left, the model's answers as text."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(9, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.3], width_ratios=[1, 1.4])
    ax = fig.add_subplot(gs[0, :])
    ax.imshow(mel.T.float().cpu().numpy(), origin="lower", aspect="auto", cmap="magma",
              extent=[0, mel.shape[0] / 100, 0, mel.shape[1]])
    ax.set_xlabel("seconds")
    ax.set_ylabel("mel bin")
    ax.set_title(f"log-mel, {mel.shape[0]} frames → {((mel.shape[0] + 1) // 2 + 1) // 2} audio tokens", fontsize=10)
    if image is not None:
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.imshow(image[0].numpy())
        ax2.axis("off")
    ax3 = fig.add_subplot(gs[1, 1] if image is not None else gs[1, :])
    ax3.axis("off")
    ax3.text(0.0, 0.95, "\n".join(lines), va="top", ha="left", fontsize=9.5, family="monospace", wrap=True)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _wrap(s: str, width: int = 44) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(s, width)) or s


def run_one(model, OM, cfg, tok, device, args, audio: str | None, image: str | None, text: str | None,
            truth: dict | None = None, figure: Path | None = None, gif: Path | None = None) -> dict:
    """One example; prints the outputs and returns them as a record (used by --samples-md)."""
    rec: dict = {"audio": audio, "image": image, "truth": truth or {}}
    mel = dur = None
    if audio:
        mel, dur = load_audio(audio, OM, device)
        print(f"audio : {audio}  ({dur:.2f}s → {OM.audio_token_count(mel.shape[0])} audio tokens)")
    img = load_image(image) if image else None
    if image:
        print(f"image : {image}  ({N_IMG_TOK} image tokens)")
    lines = []
    if text is not None:
        out = answer(model, OM, cfg, tok, device, mel, img, text, args.max_new_tokens, args.temperature, args.top_p)
        print(f"prompt: {text}\noutput: {out}")
        lines.append(f"{text} {out}")
        rec["prompt"], rec["output"] = text, out
    else:
        if mel is not None:
            hyp = transcribe_mels(model, OM, cfg, tok, [mel], device, args.max_new_tokens)[0]
            print(f"transcript : {hyp}")
            lines.append("transcribe: " + _wrap(hyp))
            rec["transcript"] = hyp
            if truth and "transcript" in truth:
                print(f"  reference: {truth['transcript']}")
        if img is not None:
            cap = caption_images(model, OM, cfg, tok, img, device, args.max_new_tokens, temperature=args.temperature, top_p=args.top_p)[0]
            print(f"caption    : {cap}")
            lines.append("caption: " + _wrap(cap))
            rec["caption"] = cap
            if truth and "caption" in truth:
                print(f"  reference: {truth['caption']}")
        if mel is not None and img is not None:
            p = yes_no(model, OM, cfg, tok, device, mel, img)
            verdict = "yes" if p > 0.5 else "no"
            print(f"{PROMPT_MATCH}  {verdict}  (P(yes) = {p:.2f})")
            lines.append(f"{PROMPT_MATCH}\n-> {verdict}  (P(yes) = {p:.2f})")
            rec["p_yes"], rec["verdict"] = p, verdict
            if truth and "match" in truth:
                print(f"  truth    : {'yes' if truth['match'] else 'no'}")
    if mel is not None and figure is not None:
        save_figure(figure, mel, img, lines)
        print(f"figure: {figure}")
    if mel is not None and gif is not None:
        if img is not None:
            banner = ("spoken caption (the audio, log-mel below) + the photo",
                      "transcript, caption, and: does the speech match the picture?")
        else:
            banner = ("spoken caption (the audio, log-mel below)", "transcript" if text is None else f"answer to: {text}")
        render_gif(gif, mel, img[0].numpy() if img is not None else None, lines, dur or mel.shape[0] / 100, banner=banner)
        print(f"gif: {gif}")
    return rec


# --------------------------------------------------------------------------- #
# an animated version of the figure: the mel plays, the transcript types out, then the caption and the verdict
# --------------------------------------------------------------------------- #

_BG, _PANEL, _FG, _DIM, _ACCENT = (22, 26, 33), (30, 36, 46), (236, 240, 244), (150, 158, 168), (57, 197, 207)


def _font(size: int, mono: bool = True, bold: bool = False):
    from nano_everything.core.media_labels import font
    return font(size, bold=bold, mono=mono)


def _result_rows(lines: list[str]) -> list[tuple[str, str]]:
    """Split the printed result lines into (label, content) for the GIF: the label says what each
    line is (transcript / caption / the yes-no question), the content is the model's output."""
    rows = []
    for ln in lines:
        flat = " ".join(ln.replace("\n", " ").split())
        if flat.startswith("transcribe: "):
            rows.append(("TRANSCRIPT (from the audio)", flat[len("transcribe: "):]))
        elif flat.startswith("caption: "):
            rows.append(("CAPTION (from the photo)", flat[len("caption: "):]))
        elif flat.startswith(PROMPT_MATCH):
            rows.append((PROMPT_MATCH.upper() + " (from both)", flat[len(PROMPT_MATCH):].lstrip(" ->")))
        else:
            rows.append(("OUTPUT", flat))
    return rows


def render_gif(path: Path, mel: torch.Tensor, image: np.ndarray | None, lines: list[str], seconds: float,
               banner: tuple[str, str] | None = None) -> None:
    """Frames: an INPUT / OUTPUT banner on top (``media_labels.io_banner``), a playhead sweeps the
    log-mel while the transcript is typed in step with it; then the caption is typed; then the
    yes/no verdict appears and holds. Every character comes from the model's outputs (``lines``)."""
    from PIL import Image, ImageDraw
    import matplotlib
    from nano_everything.core.media_labels import io_banner, with_banner
    W = 900
    m = mel.float().cpu().numpy().T                                        # (80, T)
    m = (m - m.min()) / max(1e-6, m.max() - m.min())
    rgb = (matplotlib.colormaps["magma"](m)[..., :3] * 255).astype(np.uint8)
    mel_im = Image.fromarray(rgb[::-1]).resize((560, 150), Image.NEAREST)
    img_im = Image.fromarray(image).resize((224, 224)) if image is not None else None
    f_lab, f_txt, f_small = _font(18, mono=False, bold=True), _font(22, mono=False), _font(14)
    rows = _result_rows(lines)
    wrapped = [_wrap(c, 66).split("\n") for _, c in rows]                   # final line counts fix the height
    LAB_H, LINE_H, GAP, Y0 = 26, 30, 16, 300 if img_im is not None else 215
    H = Y0 + sum(LAB_H + LINE_H * len(w) + GAP for w in wrapped) + 10
    top = io_banner(W, banner[0], banner[1], size=24, quote=False) if banner else None   # 24 px: the bold text fits 900 px without clipping
    n_sweep, hold = 36, 16
    frames: list[Image.Image] = []

    def draw(sweep: float, chars: list[int]):
        im = Image.new("RGB", (W, H), _BG)
        d = ImageDraw.Draw(im)
        d.rectangle([20, 20, 600, 190], fill=_PANEL)
        im.paste(mel_im, (30, 30))
        x = 30 + int(sweep * 560)
        d.line([x, 30, x, 180], fill=_ACCENT, width=2)
        d.text((30, 196), f"audio: log-mel, {seconds:.2f} s -> {((mel.shape[0] + 1) // 2 + 1) // 2} audio tokens at 25 Hz", fill=_FG, font=f_small)
        if img_im is not None:
            d.rectangle([620, 20, 880, 280], fill=_PANEL)
            im.paste(img_im, (638, 38))
            d.text((638, 262), "photo: 64 image tokens", fill=_FG, font=f_small)
        y = Y0
        for k, ((label, content), n) in enumerate(zip(rows, chars)):
            d.text((30, y), label, fill=_DIM, font=f_lab)
            y += LAB_H
            shown = content[:n] + ("_" if 0 < n < len(content) else "")
            colour = _ACCENT if k == len(rows) - 1 and n == len(content) else _FG
            for row in (_wrap(shown, 66).split("\n") if shown else [""]):
                d.text((30, y), row, fill=colour, font=f_txt)
                y += LINE_H
            y += GAP
        return with_banner(im, top) if top is not None else im

    chars = [0] * len(rows)
    for i in range(n_sweep):                                                # phase 1: audio plays, transcript types
        frac = (i + 1) / n_sweep
        if rows:
            chars[0] = int(round(frac * len(rows[0][1])))
        frames.append(draw(frac, list(chars)))
    for k in range(1, len(rows)):                                            # later lines type out
        for n in range(0, len(rows[k][1]) + 1, 3):
            chars[k] = min(n + 3, len(rows[k][1]))
            frames.append(draw(1.0, list(chars)))
    frames += [frames[-1]] * hold
    path.parent.mkdir(parents=True, exist_ok=True)
    pal = frames[-1].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=90, loop=0, optimize=True)


@torch.no_grad()
def demo(model, OM, cfg, tok, device, args) -> list[dict]:
    """``--demo N``: N held-out LJSpeech clips, N COCO val images, N Flickr8k test pairs (alternating
    matched / mismatched), all drawn with ``--seed``; the truth is printed next to each output."""
    rng = random.Random(args.seed)
    recs: list[dict] = []
    print(f"\n=== {args.demo} held-out LJSpeech clips (Module 6's validation split) ===")
    lj = LJData(Path(args.lj_features), tok)
    for i in rng.sample(lj.val_idx, args.demo):
        wav = LJ_WAVS / f"{lj.ids[i]}.wav"
        print()
        if wav.exists():
            recs.append(run_one(model, OM, cfg, tok, device, args, str(wav), None, None, truth={"transcript": lj.texts[i]}) | {"kind": "lj"})
        else:   # no wavs on disk: use Module 6's precomputed features
            hyp = transcribe_mels(model, OM, cfg, tok, [lj.mel(i)], device, args.max_new_tokens)[0]
            print(f"clip {lj.ids[i]} (precomputed mel)\ntranscript : {hyp}\n  reference: {lj.texts[i]}")
    print(f"\n=== {args.demo} held-out COCO val2017 images (Module 2's split) ===")
    meta = json.load(open(Path(args.coco) / "val_meta.json"))
    for i in rng.sample(range(len(meta["files"])), args.demo):
        print()
        f = COCO_RAW / meta["files"][i]
        if f.exists():
            recs.append(run_one(model, OM, cfg, tok, device, args, None, str(f), None, truth={"caption": meta["captions"][i][0]}) | {"kind": "coco"})
        else:
            imgs = torch.from_numpy(np.load(Path(args.coco) / "val_images.npy", mmap_mode="r")[i].copy())[None]
            cap = caption_images(model, OM, cfg, tok, imgs, device, args.max_new_tokens)[0]
            print(f"image {meta['files'][i]} (prepared array)\ncaption    : {cap}\n  reference: {meta['captions'][i][0]}")
    print(f"\n=== {args.demo} Flickr8k test pairs: spoken caption + picture (alternating matched / mismatched) ===")
    f8k = F8kData(Path(args.f8k))
    raw_wavs = Path(args.f8k_raw) / "flickr_audio" / "wavs"
    raw_imgs = Path(args.f8k_raw) / "flickr8k" / "Flicker8k_Dataset"
    for k in range(args.demo):
        j = rng.choice(f8k.wav_split["test"])
        own = f8k.wavs[j][1]
        img = own if k % 2 == 0 else rng.choice([i for i in f8k.img_split["test"] if i != own])
        print()
        wav, jpg = raw_wavs / f8k.wavs[j][0], raw_imgs / f8k.files[img]
        truth = {"transcript": f8k.wav_text(j), "caption": f8k.captions[img][0], "match": int(img == own)}
        if wav.exists() and jpg.exists():
            gif = Path(args.samples_md).with_suffix("") / "hear_and_see.gif" if (args.samples_md and k == 0) else None
            recs.append(run_one(model, OM, cfg, tok, device, args, str(wav), str(jpg), None, truth=truth, gif=gif) | {"kind": "f8k"})
        else:
            mel, image = f8k.mel(j), torch.from_numpy(f8k.images[img].copy())[None]
            hyp = transcribe_mels(model, OM, cfg, tok, [mel], device, args.max_new_tokens)[0]
            cap = caption_images(model, OM, cfg, tok, image, device, args.max_new_tokens)[0]
            p = yes_no(model, OM, cfg, tok, device, mel, image)
            print(f"wav {f8k.wavs[j][0]} + image {f8k.files[img]} (prepared arrays)\ntranscript : {hyp}\n  reference: {truth['transcript']}\n"
                  f"caption    : {cap}\n  reference: {truth['caption']}\n{PROMPT_MATCH}  {'yes' if p > 0.5 else 'no'}  (P(yes) = {p:.2f})\n"
                  f"  truth    : {'yes' if truth['match'] else 'no'}")
    return recs


def write_samples(md: Path, recs: list[dict], ckpt: Path, seed: int) -> None:
    """``--samples-md``: copy the audio / image files next to the markdown and list every output with its reference."""
    import shutil
    from nano_everything.core.paths import DATA_ROOT
    d = md.with_suffix("")
    d.mkdir(parents=True, exist_ok=True)
    try:
        shown = "$NANO_DATA/" + str(Path(ckpt).resolve().relative_to(DATA_ROOT.resolve()))
    except ValueError:
        shown = Path(ckpt).name
    out = ["# Omni samples: held-out examples from the released model\n",
           f"Checkpoint `{shown}`, greedy decoding, examples drawn with `--seed {seed}` (not selected). "
           f"Audio and images are copied into `{d.name}/`; the GIF is the first pair that the demo drew.\n"]
    if (d / "hear_and_see.gif").exists():
        out.append(f"\n![hear and see]({d.name}/hear_and_see.gif)\n")
    titles = {"lj": "## LJSpeech held-out clips → `transcribe:`", "coco": "## COCO val2017 images → `caption:`",
              "f8k": "## Flickr8k test pairs: spoken caption + picture"}
    for kind in ("lj", "coco", "f8k"):
        out.append("\n" + titles[kind] + "\n")
        for r in [r for r in recs if r["kind"] == kind]:
            out.append("\n---\n")
            if r.get("image"):
                name = Path(r["image"]).name
                shutil.copy(r["image"], d / name)
                out.append(f"\n![{name}]({d.name}/{name})\n")
            if r.get("audio"):
                name = Path(r["audio"]).name
                shutil.copy(r["audio"], d / name)
                out.append(f"\naudio: [{name}]({d.name}/{name})\n")
            t = r["truth"]
            if "transcript" in r:
                out.append(f"\n**transcript:** {r['transcript']}  \n*reference:* {t.get('transcript', '')}\n")
            if "caption" in r:
                out.append(f"\n**caption:** {r['caption']}  \n*reference:* {t.get('caption', '')}\n")
            if "verdict" in r:
                out.append(f"\n**{PROMPT_MATCH}** {r['verdict']} (P(yes) = {r['p_yes']:.2f})  \n*truth:* {'yes' if t.get('match') else 'no'}\n")
    md.write_text("".join(out))
    print(f"wrote {md} ({len(recs)} examples, media in {d}/)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio", default=None, help="speech file (wav/flac/ogg, any sample rate)")
    p.add_argument("--image", default=None, help="picture file (jpg/png)")
    p.add_argument("--text", default=None, help=f"your own prompt after the modalities (the model was trained with "
                                               f"'{PROMPT_CAPTION}', 'transcribe:' and '{PROMPT_MATCH}')")
    p.add_argument("--demo", type=int, default=0, metavar="N", help="run N held-out examples of each kind instead")
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="trained omni checkpoint")
    p.add_argument("--impl", default="reference", help="which implementation to run: reference or skeleton (yours)")
    p.add_argument("--max-new-tokens", type=int, default=60, help="generation cap")
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (deterministic); >0 samples with --top-p")
    p.add_argument("--top-p", type=float, default=0.9, help="nucleus threshold when temperature > 0")
    p.add_argument("--seed", type=int, default=0, help="seed for --demo selection and for sampling")
    p.add_argument("--figure", default=None, help="PNG path for the mel + picture + answers figure (default: data/omni/play/<audio stem>.png)")
    p.add_argument("--no-figure", action="store_true", help="do not write the figure")
    p.add_argument("--gif", default=None, help="also render an animated GIF of the mel, picture and typed answers (needs --audio)")
    p.add_argument("--samples-md", default=None, help="with --demo: write the examples to this markdown and copy media next to it")
    p.add_argument("--lj-features", default=str(LJ_FEATURES_PATH), help="Module 6's LJSpeech features (for --demo)")
    p.add_argument("--coco", default=str(COCO_DIR), help="Module 2's prepared COCO 256 px (for --demo)")
    p.add_argument("--f8k", default=str(F8K_DIR), help="prepared Flickr8k directory (for --demo)")
    p.add_argument("--f8k-raw", default=str(data_dir("omni") / "raw"), help="raw Flickr8k audio/images (for --demo file paths)")
    args = p.parse_args()

    set_threads()
    if not args.demo and not args.audio and not args.image:
        p.error("pass --audio and/or --image, or --demo N")
    if args.demo and (args.audio or args.image):
        p.error("--demo runs its own examples; drop --audio/--image")
    if args.audio and not Path(args.audio).is_file():
        p.error(f"audio file not found: {args.audio}")
    if args.image and not Path(args.image).is_file():
        p.error(f"image file not found: {args.image}")
    if args.text is not None and not args.text.strip():
        p.error("--text must not be empty")
    if args.gif and not args.audio:
        p.error("--gif needs --audio")
    if args.samples_md and not args.demo:
        p.error("--samples-md goes with --demo N")
    if args.demo:
        require_file(Path(args.lj_features), "LJSpeech features (Module 6 prepare)", "python -m nano_everything.speech.train prepare")
        require_file(Path(args.coco) / "val_meta.json", "prepared COCO (Module 2 prep)", "python -m nano_everything.vlm.train prep --size 256 --out $NANO_DATA/vlm/coco256")
        require_file(Path(args.f8k) / "meta.json", "prepared Flickr8k", "python -m nano_everything.omni.train prep")
    ckpt = require_ckpt("omni", "final.pt", args.ckpt)
    _seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _, OM = load_trained(ckpt, args.impl, device)
    tok = _tok()
    assert cfg.eos_id == EOS and GRID[0] * GRID[1] // 4 == N_IMG_TOK
    if args.demo:
        recs = demo(model, OM, cfg, tok, device, args)
        if args.samples_md:
            write_samples(Path(args.samples_md), recs, ckpt, args.seed)
        return
    figure = None
    if args.audio and not args.no_figure:
        figure = Path(args.figure) if args.figure else data_dir("omni") / "play" / (Path(args.audio).stem + ".png")
    run_one(model, OM, cfg, tok, device, args, args.audio, args.image, args.text, figure=figure,
            gif=Path(args.gif) if (args.gif and args.audio) else None)


if __name__ == "__main__":
    main()
