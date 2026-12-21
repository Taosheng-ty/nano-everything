"""Pick valid Module 10 examples and render them as labelled hear-and-see GIFs.

Draws many held-out Flickr8k test pairs (spoken caption + photo; half matched, half deliberately
mismatched, as the eval does), runs the released omni checkpoint on each, scores every output
against its ground truth (WER of the transcript, BLEU-1 of the caption against the photo's five
references, the yes/no verdict against the true pairing), keeps the ones that pass, and writes:

  modules/10_omni/samples/showcase_<k>.gif      one pair: inputs (amber) and the three outputs (green) with the truth
  modules/10_omni/samples/showcase_gallery.gif  the kept pairs cycled one after another, for the README
  modules/10_omni/samples/showcase.md           the table of what was kept and why, the pass rate, the worst cases

    python modules/10_omni/make_showcase.py            # GPU if available (a minute); --n 80 candidates by default
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.speech import reference as S  # noqa: E402
from nano_everything.vlm import reference as V  # noqa: E402
from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.omni.play import yes_no  # noqa: E402
from nano_everything.omni.train import (  # noqa: E402
    CROP, DEFAULT_CKPT, F8K, MAX_AUDIO_SECONDS, PROMPT_MATCH, F8kData, _tok, caption_images, load_trained,
    transcribe_mels,
)
from nano_everything.core.paths import data_dir, set_threads  # noqa: E402

OUT = ROOT / "modules" / "10_omni" / "samples"
PANEL = (24, 29, 37)
RED = (235, 87, 87)
W = 1000                     # gallery width: fits the README column
BAD = (RED, "wrong")
GOOD = (OUTPUT_COLOR, "correct")
STOP = set("a an the is are was were be being on in of with and to at his her its their while next by for from into onto "
           "up down out over under as it this that there top front side some other each another".split())
MIN_CONF, MAX_WER, MIN_PREC = 0.25, 0.15, 0.6


def content_words(text: str) -> list[str]:
    return [w for w in V.simple_word_tokens(text) if w not in STOP]


def caption_precision(caption: str, refs: list[str]) -> float:
    """Fraction of the caption's content words (stop words dropped) that occur in any of the 5 references:
    stricter than BLEU-1, which lets a wrong caption through on articles and prepositions alone."""
    words = content_words(caption)
    vocab = {w for r in refs for w in content_words(r)}
    return sum(w in vocab for w in words) / max(1, len(words))


def passes(c: dict) -> bool:
    return bool(c["ok"] and abs(c["p_yes"] - 0.5) >= MIN_CONF and c["wer"] <= MAX_WER and c["prec"] >= MIN_PREC)


# --------------------------------------------------------------------------- #
# candidates and scores
# --------------------------------------------------------------------------- #

def draw_candidates(f8k: F8kData, n: int, seed: int) -> list[dict]:
    """n held-out pairs: wav j (≤ 10 s) with its own photo for even k, a random other test photo for odd k."""
    rng = np.random.default_rng(seed)
    js = [j for j in f8k.wav_split["test"] if f8k.mel_offsets[j + 1] - f8k.mel_offsets[j] <= MAX_AUDIO_SECONDS * 100]
    js = [int(j) for j in rng.choice(js, size=n, replace=False)]
    pool = f8k.img_split["test"]
    cands = []
    for k, j in enumerate(js):
        own = f8k.wavs[j][1]
        if k % 2 == 0:
            img = own
        else:
            img = own
            while img == own:
                img = int(rng.choice(pool))
        cands.append(dict(j=j, img=img, match=int(img == own), wav=f8k.wavs[j][0], file=f8k.files[img],
                          spoken=f8k.wav_text(j), refs=f8k.captions_norm[img]))
    return cands


@torch.no_grad()
def score_candidates(model, OM, cfg, tok, f8k: F8kData, cands: list[dict], device) -> None:
    """Transcript (WER vs the spoken caption), caption (BLEU-1 vs the photo's 5 references), P(yes) vs the truth."""
    mels = [f8k.mel(c["j"]) for c in cands]
    imgs = torch.from_numpy(np.stack([f8k.images[c["img"]] for c in cands]))
    hyps = transcribe_mels(model, OM, cfg, tok, mels, device, 60)
    caps = caption_images(model, OM, cfg, tok, imgs, device, 60)
    for c, mel, hyp, cap in zip(cands, mels, hyps, caps):
        ref = c["spoken"].split()
        c["transcript"], c["caption"] = hyp, cap
        c["wer"] = S.edit_distance(hyp.split(), ref) / max(1, len(ref))
        c["bleu1"] = V.corpus_bleu([V.simple_word_tokens(cap)], [[V.simple_word_tokens(r) for r in c["refs"]]])["bleu1"]
        c["prec"] = caption_precision(cap, c["refs"])
        c["p_yes"] = yes_no(model, OM, cfg, tok, device, mel, torch.from_numpy(f8k.images[c["img"]].copy())[None])
        c["verdict"] = int(c["p_yes"] > 0.5)
        c["ok"] = c["verdict"] == c["match"]
        c["seconds"] = mel.shape[0] / 100
        c["n_audio"] = OM.audio_token_count(mel.shape[0])


def select(cands: list[dict], k: int = 8) -> list[dict]:
    """Keep pairs whose verdict is right and confident, whose transcript is near-perfect and whose caption's
    content words mostly occur in the references; alternate matched / mismatched; one photo at most once."""
    good = [c for c in cands if passes(c)]
    good.sort(key=lambda c: (-c["prec"], c["wer"], -abs(c["p_yes"] - 0.5)))
    kept, used_imgs, used_caps = [], set(), set()
    want = 1
    for _ in range(k):
        pick = next((c for c in good if c["match"] == want and c["img"] not in used_imgs and c["caption"] not in used_caps), None)
        if pick is None:
            pick = next((c for c in good if c["img"] not in used_imgs and c["caption"] not in used_caps), None)
        if pick is None:
            break
        kept.append(pick)
        good.remove(pick)
        used_imgs.add(pick["img"])
        used_caps.add(pick["caption"])
        want = 1 - want
    return kept


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #

def mel_image(mel: torch.Tensor, size: tuple[int, int]) -> Image.Image:
    m = mel.float().numpy().T
    m = (m - m.min()) / max(1e-6, m.max() - m.min())
    rgb = (matplotlib.colormaps["magma"](m)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb[::-1]).resize(size, Image.NEAREST)


def photo_image(arr: np.ndarray, size: int) -> Image.Image:
    o = (arr.shape[0] - CROP) // 2
    return Image.fromarray(np.ascontiguousarray(arr[o:o + CROP, o:o + CROP])).resize((size, size), Image.LANCZOS)


def wrap(d: ImageDraw.ImageDraw, text: str, f, max_w: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if cur and d.textlength(cand, font=f) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    return lines + [cur] if cur else lines


def layout(c: dict) -> dict:
    """Wrapped text and the frame height one example needs (the gallery uses the tallest)."""
    f_txt = font(20, bold=True)
    PH, MX, MW, MH = 288, 336, W - 336 - 16, 112
    probe = ImageDraw.Draw(Image.new("RGB", (W, 10)))
    spoken = wrap(probe, f"\u201c{c['spoken']}\u201d", f_txt, MW - 8)
    tr = wrap(probe, c["transcript"], f_txt, W - 32 - 180)
    cap = wrap(probe, c["caption"], f_txt, W - 32 - 180)
    top_h = max(PH + 48, 26 + MH + 10 + 24 + len(spoken) * 26 + 12)
    y_out = 16 + top_h + 14
    H = y_out + 26 + (len(tr) + len(cap)) * 26 + 26 * 2 + 12 * 3 + 40 + 12
    return dict(PH=PH, MX=MX, MW=MW, MH=MH, spoken=spoken, tr=tr, cap=cap, top_h=top_h, y_out=y_out, H=H)


def render_frames(c: dict, mel: torch.Tensor, photo: np.ndarray, index: tuple[int, int] | None = None,
                  H: int | None = None) -> list[tuple[Image.Image, int]]:
    """One example: the inputs are shown at once; a playhead sweeps the mel while the transcript types;
    then the caption appears; then the verdict with the truth. Every output character is the model's."""
    f_lab, f_txt, f_sm, f_big = font(16, bold=True), font(20, bold=True), font(15), font(22, bold=True)
    L = layout(c)
    PH, MX, MW, MH, top_h, y_out = L["PH"], L["MX"], L["MW"], L["MH"], L["top_h"], L["y_out"]
    spoken_lines, tr_lines, cap_lines = L["spoken"], L["tr"], L["cap"]
    H = H or L["H"]
    photo_im = photo_image(photo, PH)
    mel_im = mel_image(mel, (MW, MH))
    probe = ImageDraw.Draw(Image.new("RGB", (W, 10)))

    def draw(sweep: float, n_tr: int, show_cap: bool, show_verdict: bool) -> Image.Image:
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        # ---- inputs (amber)
        d.rectangle([16, 16, 16 + PH + 15, 16 + top_h], fill=PANEL)
        d.text((24, 22), "photo (64 image tokens)", fill=INPUT_COLOR, font=f_lab)
        im.paste(photo_im, (24, 46))
        d.rectangle([23, 45, 24 + PH, 46 + PH], outline=INPUT_COLOR, width=3)
        d.rectangle([MX - 8, 16, W - 8, 16 + top_h], fill=PANEL)
        d.text((MX, 22), f"audio: log-mel, {c['seconds']:.1f} s, {c['n_audio']} audio tokens", fill=INPUT_COLOR, font=f_lab)
        im.paste(mel_im, (MX, 46))
        d.rectangle([MX - 1, 45, MX + MW, 46 + MH], outline=INPUT_COLOR, width=3)
        x = MX + int(sweep * (MW - 1))
        d.line([x, 46, x, 46 + MH], fill=FG, width=2)
        y = 46 + MH + 12
        d.text((MX, y), "what the speaker said (not given to the model):", fill=INPUT_COLOR, font=f_lab)
        y += 24
        for ln in spoken_lines:
            d.text((MX, y), ln, fill=FG, font=f_txt)
            y += 26
        if index is not None:
            kind = "matched pair" if c["match"] else "mismatched pair"
            d.text((W - 16, 16 + top_h - 20), f"example {index[0]} / {index[1]}  ·  {kind}", fill=DIM, font=f_sm, anchor="rm")
        # ---- outputs (green)
        y = y_out
        d.text((16, y), "TRANSCRIPT", fill=OUTPUT_COLOR, font=f_lab)
        if n_tr == len(c["transcript"]):
            d.text((W - 16, y), f"WER {c['wer']:.2f} vs what was said", fill=DIM, font=f_sm, anchor="ra")
        y += 24
        shown = c["transcript"][:n_tr] + ("_" if 0 < n_tr < len(c["transcript"]) else "")
        for ln in (wrap(probe, shown, f_txt, W - 32 - 180) if shown else [""]):
            d.text((16, y), ln, fill=FG, font=f_txt)
            y += 26
        y = y_out + 24 + len(tr_lines) * 26 + 12
        d.text((16, y), "CAPTION", fill=OUTPUT_COLOR, font=f_lab)
        if show_cap:
            d.text((W - 16, y), f"{c['prec']:.0%} of its words in the 5 references", fill=DIM, font=f_sm, anchor="ra")
        y += 24
        for ln in (cap_lines if show_cap else [""]):
            d.text((16, y), ln, fill=FG, font=f_txt)
            y += 26
        y += 12
        d.text((16, y), PROMPT_MATCH.upper(), fill=OUTPUT_COLOR, font=f_lab)
        y += 24
        if show_verdict:
            ans = "yes" if c["verdict"] else "no"
            col, word = GOOD if c["ok"] else BAD
            d.text((16, y), f"{ans}   (P(yes) = {c['p_yes']:.2f})", fill=FG, font=f_big)
            tx = 16 + d.textlength(f"{ans}   (P(yes) = {c['p_yes']:.2f})", font=f_big) + 28
            d.text((tx, y + 2), f"truth: {'yes' if c['match'] else 'no'}   \u2713 {word}" if c["ok"] else
                   f"truth: {'yes' if c['match'] else 'no'}   \u2717 {word}", fill=col, font=f_txt)
        return im

    frames: list[tuple[Image.Image, int]] = []
    n = len(c["transcript"])
    frames.append((draw(0.0, 0, False, False), 500))
    steps = 8
    for i in range(1, steps + 1):
        frames.append((draw(i / steps, int(round(i / steps * n)), False, False), 180))
    frames.append((draw(1.0, n, True, False), 700))
    frames.append((draw(1.0, n, True, True), 1500))
    return frames


def quantize_run(frames: list[tuple[Image.Image, int]]) -> list[tuple[Image.Image, int]]:
    """One 128-colour palette per example (from its final frame) so the photo does not flicker."""
    pal = frames[-1][0].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    return [(f.quantize(palette=pal, dither=Image.Dither.NONE), dur) for f, dur in frames]


def save_gif(path: Path, frames: list[tuple[Image.Image, int]], banner: Image.Image) -> None:
    ims = [with_banner(f, banner) for f, _ in frames]
    durs = [d for _, d in frames]
    durs[-1] = max(durs[-1], 1500)
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=durs, loop=0, optimize=True)


def banner() -> Image.Image:
    return io_banner(W, "a spoken caption (audio) + a photo, both from the held-out Flickr8k test split",
                     "transcript, caption, and: does the speech match the picture? (the truth is shown alongside)",
                     size=19, quote=False)


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=120, help="candidates to draw (half matched, half mismatched)")
    ap.add_argument("--keep", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--f8k", default=str(F8K))
    args = ap.parse_args()
    set_threads()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _, OM = load_trained(args.ckpt, "reference", device)
    tok = _tok()
    f8k = F8kData(Path(args.f8k))
    cands = draw_candidates(f8k, args.n, args.seed)
    score_candidates(model, OM, cfg, tok, f8k, cands, device)
    kept = select(cands, args.keep)
    OUT.mkdir(parents=True, exist_ok=True)
    dump = data_dir("omni") / "play" / "showcase_candidates.json"
    dump.parent.mkdir(parents=True, exist_ok=True)
    json.dump(cands, open(dump, "w"), indent=1)

    raw = data_dir("omni") / "raw"
    ban = banner()
    all_frames: list[tuple[Image.Image, int]] = []
    H = max(layout(c)["H"] for c in kept)                      # one canvas height, so no GIF frame is clipped
    lines = ["# Module 10 showcase: what was kept and why", "",
             f"{len(cands)} held-out Flickr8k test pairs drawn with seed {args.seed} ({sum(c['match'] for c in cands)} matched, "
             f"{sum(1 - c['match'] for c in cands)} deliberately mismatched: the spoken caption describes a different test photo). "
             "For each, the released checkpoint transcribed the speech (greedy), captioned the photo (greedy) and answered "
             f"\u201c{PROMPT_MATCH}\u201d. Scores: WER of the transcript against what the speaker said, BLEU-1 of the caption "
             "against the photo's five reference captions, and whether the yes/no verdict matches the true pairing.", "",
             f"**Kept** when the verdict is right with P(yes) at least {MIN_CONF} from 0.5, the transcript has WER \u2264 {MAX_WER}, and at "
             f"least {MIN_PREC:.0%} of the caption's content words (stop words dropped) occur in the photo's references (BLEU-1 alone lets "
             "\u201ca man is holding a skateboard on a ramp\u201d through for a boy with a fishing rod, on articles and prepositions). "
             "Matched and mismatched pairs alternate, no photo or caption twice, ordered by caption precision, then WER, then confidence.", "",
             "| file | pair | what the speaker said | transcript | WER | caption | words in refs | BLEU-1 | P(yes) | truth |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in enumerate(kept):
        mel, photo = f8k.mel(c["j"]), f8k.images[c["img"]]
        fr = quantize_run(render_frames(c, mel, photo, (k + 1, len(kept)), H))
        name = f"showcase_{k}.gif"
        save_gif(OUT / name, fr, ban)
        all_frames += fr
        lines.append(f"| {name} | {'matched' if c['match'] else 'mismatched'} | {c['spoken']} | {c['transcript']} | {c['wer']:.2f} | "
                     f"{c['caption']} | {c['prec']:.0%} | {c['bleu1']:.2f} | {c['p_yes']:.2f} \u2192 {'yes' if c['verdict'] else 'no'} | {'yes' if c['match'] else 'no'} |")
        print(lines[-1])
    save_gif(OUT / "showcase_gallery.gif", all_frames, ban)

    n_ok = sum(c["ok"] for c in cands)
    wers = np.array([c["wer"] for c in cands])
    bleus = np.array([c["bleu1"] for c in cands])
    precs = np.array([c["prec"] for c in cands])
    n_pass = sum(passes(c) for c in cands)
    acc_m = np.mean([c["ok"] for c in cands if c["match"]])
    acc_mm = np.mean([c["ok"] for c in cands if not c["match"]])
    lines += ["", f"Over all {len(cands)} candidates: verdict correct {n_ok}/{len(cands)} ({n_ok / len(cands):.0%}; matched {acc_m:.0%}, "
                  f"mismatched {acc_mm:.0%}); transcript WER median {np.median(wers):.2f}, mean {wers.mean():.2f}, "
                  f"{(wers == 0).sum()} of {len(cands)} exact, {(wers <= 0.15).sum()} with WER \u2264 0.15, worst {wers.max():.2f}; "
                  f"caption content-word precision median {np.median(precs):.0%} ({(precs >= MIN_PREC).sum()} of {len(cands)} at or above "
                  f"{MIN_PREC:.0%}), BLEU-1 median {np.median(bleus):.2f}, mean {bleus.mean():.2f}. "
                  f"{n_pass}/{len(cands)} candidates passed every keep criterion; {len(kept)} were rendered.", "",
              f"Wav files are under `$NANO_DATA/omni/raw/flickr_audio/wavs/`, photos under `$NANO_DATA/omni/raw/flickr8k/Flicker8k_Dataset/` "
              f"(e.g. `{raw.name}/flickr_audio/wavs/{kept[0]['wav']}` + `{raw.name}/flickr8k/Flicker8k_Dataset/{kept[0]['file']}`).", "",
              "Wrong verdicts (not kept):", ""]
    for c in sorted([c for c in cands if not c["ok"]], key=lambda c: -abs(c["p_yes"] - 0.5))[:4]:
        lines.append(f"- {'matched' if c['match'] else 'mismatched'} pair, P(yes) = {c['p_yes']:.2f}: said \u201c{c['spoken']}\u201d, "
                     f"photo captioned \u201c{c['caption']}\u201d (a reference: \u201c{c['refs'][0]}\u201d)")
    lines += ["", "Worst transcripts (not kept):", ""]
    for c in sorted(cands, key=lambda c: -c["wer"])[:4]:
        lines.append(f"- WER {c['wer']:.2f}: said \u201c{c['spoken']}\u201d, heard \u201c{c['transcript']}\u201d")
    lines += ["", "Worst captions (not kept):", ""]
    for c in sorted(cands, key=lambda c: (c["prec"], c["bleu1"]))[:3]:
        lines.append(f"- {c['prec']:.0%} of its words in the references (BLEU-1 {c['bleu1']:.2f}): \u201c{c['caption']}\u201d "
                     f"(a reference: \u201c{c['refs'][0]}\u201d)")
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-20:]))
    print(f"gallery: {OUT / 'showcase_gallery.gif'} ({(OUT / 'showcase_gallery.gif').stat().st_size / 1e6:.2f} MB, {len(all_frames)} frames)")


if __name__ == "__main__":
    main()
