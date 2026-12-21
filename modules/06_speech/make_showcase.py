"""Pick valid Module 6 samples (ASR and TTS round trip) and render them as labelled GIFs.

Two kinds of example, both scored against a known text with word error rate (WER):

  ASR         held-out LJSpeech recording → log-mel → CTC transcript, scored vs the reference
              transcript of that clip.
  round trip  held-out sentence → TTS mel → Griffin-Lim → 16 kHz log-mel → ASR transcript,
              scored vs the sentence that went in.

Runs many candidates of each kind through the released checkpoints, keeps the ones that pass
(WER 0, varied length; the lowest-WER sentences for the round trip), and writes:

  modules/06_speech/samples/showcase_<k>.gif      one example, bannered, mel revealed left to right
  modules/06_speech/samples/showcase_gallery.gif  a grid of the kept examples for the README
  modules/06_speech/samples/showcase.md           what was kept, why, and the full score distribution
  data/speech/play/showcase_rt_<k>.wav      the synthetic audio of the kept round-trip examples

    python modules/06_speech/make_showcase.py            # GPU if available, ~2 min
"""
from __future__ import annotations

import difflib
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.speech import reference as S  # noqa: E402
from nano_everything.speech import train as ST  # noqa: E402
from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.paths import data_dir, require_ckpt  # noqa: E402

OUT = ROOT / "modules" / "06_speech" / "samples"
N_ASR = 64          # held-out clips, spread over the whole held-out set
N_RT = 50           # held-out sentences, the same first 50 as `speech_train roundtrip`
KEEP_EACH = 4
MAGMA = colormaps["magma"]


# --------------------------------------------------------------------------- scoring
def word_diff(ref: list[str], hyp: list[str]) -> tuple[list[bool], list[bool]]:
    """Word-level alignment: which reference words / hypothesis words match exactly."""
    ref_ok, hyp_ok = [False] * len(ref), [False] * len(hyp)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False).get_opcodes():
        if tag == "equal":
            for i in range(i1, i2):
                ref_ok[i] = True
            for j in range(j1, j2):
                hyp_ok[j] = True
    return ref_ok, hyp_ok


def utt_wer(hyp: str, ref: str) -> float:
    return S.edit_distance(hyp.split(), ref.split()) / max(1, len(ref.split()))


def word_onsets(lp: torch.Tensor, out_len: int, vocab: S.CharVocab) -> list[tuple[str, float]]:
    """Words of the greedy CTC path with the onset of each as a fraction of the clip."""
    best = lp[:out_len].argmax(-1).tolist()
    words, cur, onset, prev = [], "", 0.0, None
    for j, c in enumerate(best):
        if c != 0 and c != prev:
            ch = vocab.symbols[c]
            if ch == " ":
                if cur:
                    words.append((cur, onset))
                cur = ""
            else:
                if not cur:
                    onset = j / out_len
                cur += ch
        prev = c
    if cur:
        words.append((cur, onset))
    return words


@torch.no_grad()
def asr_run(asr, mel_norm: torch.Tensor, vocab, device) -> tuple[str, list[tuple[str, float]]]:
    """Normalised (T, 80) mel → transcript and word onsets."""
    mel = mel_norm[None].to(device)
    lp, ol = asr(mel, torch.tensor([mel.shape[1]], device=device))
    hyp = vocab.decode(S.ctc_greedy_decode(lp.float(), ol)[0])
    return hyp, word_onsets(lp[0].float(), int(ol[0]), vocab)


def run_asr_candidates(asr, data: ST.Data, idxs: list[int], device) -> list[dict]:
    rows = []
    for i in idxs:
        ref = data.texts[i]
        mel = data.norm(data.feats[i])
        hyp, words = asr_run(asr, mel, data.vocab, device)
        rows.append(dict(kind="asr", id=data.ids[i], ref=ref, hyp=hyp, words=words, mel=mel.cpu(),
                         seconds=mel.shape[0] * ST.ASR_HOP / ST.ASR_SR, wer=utt_wer(hyp, ref)))
    return rows


@torch.no_grad()
def run_roundtrip_candidates(asr, tts, asr_data: ST.Data, tts_data: ST.Data, idxs: list[int], device,
                             max_steps: int = 300, gl_iters: int = 60) -> list[dict]:
    vocab = tts_data.vocab
    torch.manual_seed(0)
    g = torch.Generator(device=device).manual_seed(0)
    rows = []
    for i in idxs:
        text = tts_data.texts[i]
        tok = torch.tensor([vocab.encode(text)], device=device)
        gen = tts.generate(tok, max_steps=max_steps)                                   # (1, T, 80) normalised
        log_mel = tts_data.denorm(gen[0]).T[None]                                      # (1, 80, T)
        wav = S.log_mel_to_audio(log_mel, ST.TTS_SR, ST.TTS_NFFT, ST.TTS_HOP, n_iter=gl_iters, generator=g)
        wav = wav / wav.abs().max().clamp_min(1e-5) * 0.9
        w16 = S.resample(wav, ST.TTS_SR, ST.ASR_SR)
        mel16 = asr_data.norm(S.log_mel_spectrogram(w16, ST.ASR_SR, ST.ASR_NFFT, ST.ASR_HOP, ST.N_MELS)[0].T.cpu())
        hyp, words = asr_run(asr, mel16, vocab, device)
        rows.append(dict(kind="rt", id=tts_data.ids[i], ref=text, hyp=hyp, words=words, mel=gen[0].cpu(),
                         seconds=gen.shape[1] * ST.TTS_HOP / ST.TTS_SR, wer=utt_wer(hyp, text),
                         gen_frames=int(gen.shape[1]), ref_frames=int(tts_data.feats[i].shape[0]),
                         stopped=gen.shape[1] // tts.r < max_steps, wav=wav[0].cpu().numpy()))
    return rows


def pick_varied(rows: list[dict], k: int) -> list[dict]:
    """k rows spread over the range of sentence lengths (rows already filtered by score)."""
    rows = sorted(rows, key=lambda r: len(r["ref"].split()))
    if len(rows) <= k:
        return rows
    picks = [rows[round(q * (len(rows) - 1))] for q in np.linspace(0.05, 0.95, k)]
    out = []
    for r in picks:                       # dedupe while keeping order
        if r not in out:
            out.append(r)
    for r in rows:
        if len(out) >= k:
            break
        if r not in out:
            out.append(r)
    return out


# --------------------------------------------------------------------------- drawing
def mel_image(mel: torch.Tensor, w: int, h: int) -> Image.Image:
    m = mel.numpy()
    lo, hi = np.percentile(m, 2), np.percentile(m, 99.5)
    rgb = (MAGMA(np.clip((m.T[::-1] - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((w, h), Image.BILINEAR)


def layout_words(d: ImageDraw.ImageDraw, words: list[str], x0: int, y0: int, max_w: int, f, line_h: int):
    """Positions of wrapped words (fixed, so a word appearing never moves another)."""
    pos, x, y = [], x0, y0
    sp = d.textlength(" ", font=f)
    for w in words:
        tw = d.textlength(w, font=f)
        if x > x0 and x + tw > x0 + max_w:
            x, y = x0, y + line_h
        pos.append((x, y))
        x += tw + sp
    return pos, (y + line_h - y0) if words else line_h


def text_block_height(width: int, words: list[str], f, line_h: int) -> int:
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    return layout_words(probe, words, 0, 0, width, f, line_h)[1]


def pill(d: ImageDraw.ImageDraw, x: int, y: int, label: str, color, size: int) -> int:
    f = font(size - 3, bold=True)
    w = int(d.textlength(label, font=f)) + 14
    h = size + 6
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=color)
    d.text((x + w // 2, y + h // 2), label, fill=(12, 14, 18), font=f, anchor="mm")
    return w


class Tile:
    """One example as a stack of rows: tag line, [text], mel, text; drawn at a reveal fraction."""

    def __init__(self, r: dict, width: int, mel_h: int, size: int):
        self.r, self.W, self.mel_h, self.size = r, width, mel_h, size
        self.f = font(size, bold=True)
        self.f_small = font(size - 2, bold=True)
        self.line_h = size + 5
        self.pad = 8
        self.label_w = 92                                    # room for the small pill on text rows
        self.text_w = width - self.label_w - 4
        self.ref_words = r["ref"].split()
        self.hyp_words = [w for w, _ in r["words"]]
        self.ref_ok, self.hyp_ok = word_diff(self.ref_words, self.hyp_words)
        self.h_ref = text_block_height(self.text_w, self.ref_words, self.f, self.line_h)
        self.h_hyp = text_block_height(self.text_w, self.hyp_words or ["-"], self.f, self.line_h)
        self.height = (self.line_h + self.pad) + self.h_ref + self.pad + (mel_h + 2 * 3) + self.pad + self.h_hyp + self.pad
        self.mel = mel_image(r["mel"], width - 6, mel_h)
        self.dim = Image.blend(Image.new("RGB", self.mel.size, BG), self.mel, 0.18)

    def _words(self, d, y, label, color, words, ok, visible: int, color_fn):
        pill(d, 0, y + 1, label, color, self.size - 2)
        pos, h = layout_words(d, words, self.label_w, y, self.text_w, self.f, self.line_h)
        for k, ((x, yy), w) in enumerate(zip(pos, words)):
            if k < visible:
                d.text((x, yy), w, fill=color_fn(ok[k]), font=self.f)
        return y + h

    def draw(self, frac: float) -> Image.Image:
        r = self.r
        im = Image.new("RGB", (self.W, self.height), BG)
        d = ImageDraw.Draw(im)
        asr = r["kind"] == "asr"
        tag = (f"ASR  ·  held-out {r['id']}  ·  {r['seconds']:.1f} s" if asr
               else f"round trip  ·  held-out sentence {r['id']}  ·  TTS {r['seconds']:.1f} s")
        d.text((0, 0), tag, fill=DIM, font=self.f_small)
        score = "WER 0" if r["wer"] == 0 else f"WER {100 * r['wer']:.0f}%"
        d.text((self.W, 0), score, fill=OUTPUT_COLOR if r["wer"] == 0 else INPUT_COLOR, font=self.f_small, anchor="ra")
        y = self.line_h + self.pad
        n_vis = sum(1 for _, on in r["words"] if frac >= on)
        if asr:
            # INPUT = recording (mel), reference transcript shown as the ground truth
            y = self._words(d, y, "SAID", (120, 126, 136), self.ref_words, self.ref_ok, len(self.ref_words),
                            lambda ok: FG if ok else INPUT_COLOR) + self.pad
            y = self._mel(d, im, y, frac, INPUT_COLOR, "INPUT") + self.pad
            self._words(d, y, "HEARD", OUTPUT_COLOR, self.hyp_words, self.hyp_ok, n_vis,
                        lambda ok: FG if ok else INPUT_COLOR)
        else:
            y = self._words(d, y, "INPUT", INPUT_COLOR, self.ref_words, self.ref_ok, len(self.ref_words),
                            lambda ok: FG if ok else (200, 160, 120)) + self.pad
            y = self._mel(d, im, y, frac, OUTPUT_COLOR, "TTS") + self.pad
            self._words(d, y, "HEARD", OUTPUT_COLOR, self.hyp_words, self.hyp_ok, n_vis,
                        lambda ok: FG if ok else INPUT_COLOR)
        return im

    def _mel(self, d, im, y, frac, color, label) -> int:
        mw, mh = self.mel.size
        x0, y0 = 3, y + 3
        im.paste(self.dim, (x0, y0))
        cx = int(round(frac * mw))
        if cx > 0:
            im.paste(self.mel.crop((0, 0, cx, mh)), (x0, y0))
        d.rectangle([x0 - 3, y0 - 3, x0 + mw + 2, y0 + mh + 2], outline=color, width=3)
        if 0 < frac < 1:
            d.rectangle([x0 + cx - 1, y0, x0 + cx + 1, y0 + mh - 1], fill=FG)
        lw = d.textlength(label, font=self.f_small)
        d.rectangle([x0, y0, x0 + lw + 10, y0 + self.size + 2], fill=BG)
        d.text((x0 + 5, y0 + 1), label, fill=color, font=self.f_small)
        return y0 + mh + 3


def save_gif(path: Path, frames: list[Image.Image], duration: int, hold_last: int = 1500):
    """One 128-colour palette (from the last, fullest frame) shared by every frame, so PIL can store
    each frame as the delta rectangle that actually changed."""
    durs = [duration] * len(frames)
    durs[-1] = hold_last
    pal = frames[-1].quantize(colors=128, method=Image.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)


def frame_fracs(seconds: float, fps: int, speed: float) -> list[float]:
    n = int(np.ceil(seconds / speed * fps))
    return [min(1.0, k / n) for k in range(n + 1)]


def render_single(r: dict, path: Path, width: int = 880, fps: int = 8, speed: float = 1.25):
    tile = Tile(r, width, mel_h=120, size=18)
    frames = [tile.draw(f) for f in frame_fracs(r["seconds"], fps, speed)]
    margin = 14
    if r["kind"] == "asr":
        banner = io_banner(width + 2 * margin, f"{r['id']}.wav, a held-out LJSpeech recording ({r['seconds']:.1f} s)",
                           f"CTC transcript, each word when the model emits it; WER {100 * r['wer']:.0f}% vs the reference",
                           size=17, quote=False)
    else:
        banner = io_banner(width + 2 * margin, r["ref"],
                           f"TTS mel ({r['gen_frames']} frames) → Griffin-Lim → ASR; WER {100 * r['wer']:.0f}% vs the input",
                           size=17)
    out = []
    for fr in frames:
        sheet = Image.new("RGB", (width + 2 * margin, fr.height + margin), BG)
        sheet.paste(fr, (margin, 4))
        out.append(with_banner(sheet, banner))
    save_gif(path, out, duration=int(1000 / fps))


def render_gallery(rows: list[dict], path: Path, cols: int = 2, tile_w: int = 470, fps: int = 6, speed: float = 2.0):
    tiles = [Tile(r, tile_w, mel_h=76, size=15) for r in rows]
    pad = 12
    nrows = (len(tiles) + cols - 1) // cols
    row_h = [max(t.height for t in tiles[k * cols:(k + 1) * cols]) for k in range(nrows)]
    W = cols * tile_w + (cols + 1) * pad
    H = sum(row_h) + (nrows + 1) * pad
    longest = max(r["seconds"] for r in rows)
    n = int(np.ceil(longest / speed * fps))
    banner = io_banner(W, "a held-out recording (ASR, rows 1-2) or a held-out sentence (round trip, rows 3-4)",
                       "the transcript, word by word as the recogniser emits it; a word that differs from the "
                       "text on the left would be amber", size=17, quote=False)
    frames = []
    for k in range(n + 1):
        t = k / fps * speed                                   # seconds of audio revealed so far
        sheet = Image.new("RGB", (W, H), BG)
        y = pad
        for ri in range(nrows):
            for ci in range(cols):
                idx = ri * cols + ci
                if idx >= len(tiles):
                    continue
                tile = tiles[idx]
                sheet.paste(tile.draw(min(1.0, t / tile.r["seconds"])), (pad + ci * (tile_w + pad), y))
            y += row_h[ri] + pad
        frames.append(with_banner(sheet, banner))
    save_gif(path, frames, duration=int(1000 / fps))
    return len(frames)


# --------------------------------------------------------------------------- main
def fmt_dist(rows: list[dict]) -> str:
    wers = np.array([r["wer"] for r in rows])
    corpus = S.word_error_rate([r["hyp"] for r in rows], [r["ref"] for r in rows])
    return (f"{len(rows)} candidates: WER 0 on {int((wers == 0).sum())}, WER ≤ 10% on {int((wers <= 0.10).sum())}, "
            f"median per-utterance WER {100 * float(np.median(wers)):.1f}%, corpus WER {100 * corpus:.1f}%")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = data_dir("speech")
    vocab = S.CharVocab()
    asr_path, tts_path = require_ckpt("speech", "asr.pt"), require_ckpt("speech", "tts.pt")
    asr, tts = ST.load_asr(asr_path, device), ST.load_tts(tts_path, device)
    asr_data, tts_data = ST.Data(root, "asr", vocab), ST.Data(root, "tts", vocab)
    asr_step = torch.load(asr_path, map_location="cpu")["step"]
    tts_step = torch.load(tts_path, map_location="cpu")["step"]

    # ---- candidates
    step = max(1, len(asr_data.val_idx) // N_ASR)
    asr_rows = run_asr_candidates(asr, asr_data, asr_data.val_idx[::step][:N_ASR], device)
    print("ASR:", fmt_dist(asr_rows), flush=True)
    rt_rows = run_roundtrip_candidates(asr, tts, asr_data, tts_data, tts_data.val_idx[:N_RT], device)
    print("round trip:", fmt_dist(rt_rows), flush=True)

    # ---- selection: ASR = WER 0, spread over lengths; round trip = lowest WER (WER 0 if enough), spread over lengths
    kept_asr = pick_varied([r for r in asr_rows if r["wer"] == 0], KEEP_EACH)
    rt_zero = [r for r in rt_rows if r["wer"] == 0 and r["stopped"]]
    if len(rt_zero) >= KEEP_EACH:
        kept_rt = pick_varied(rt_zero, KEEP_EACH)
    else:
        kept_rt = sorted(rt_rows, key=lambda r: (r["wer"], -len(r["ref"].split())))[:KEEP_EACH]
    kept = kept_asr + kept_rt

    OUT.mkdir(parents=True, exist_ok=True)
    play = root / "play"
    play.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    lines = ["# Module 6 showcase: what was kept and why", "",
             f"ASR checkpoint step {asr_step}, TTS checkpoint step {tts_step}. Every example is held out "
             f"(every 26th LJSpeech clip by id is never trained on). Scores are per-utterance word error "
             f"rate against the known text: the clip's reference transcript for ASR, the input sentence "
             f"for the round trip.", "",
             f"**Selection.** ASR: {N_ASR} held-out clips spread over the 504; keep {KEEP_EACH} with WER 0, "
             f"spread over sentence length. Round trip: the first {N_RT} held-out sentences (the same set as "
             f"`speech_train roundtrip`, seed 0); keep the {KEEP_EACH} lowest-WER ones, spread over length. "
             f"The gallery WER is therefore 0 by construction; the population numbers are below.", "",
             "## Kept: ASR (recording → transcript)", "",
             "| file | clip | audio | words | reference transcript | model transcript | WER |", "|---|---|---|---|---|---|---|"]
    for k, r in enumerate(kept_asr):
        name = f"showcase_{k}.gif"
        render_single(r, OUT / name)
        lines.append(f"| {name} | {r['id']} | {r['seconds']:.1f} s | {len(r['ref'].split())} | {r['ref']} | {r['hyp']} | "
                     f"{100 * r['wer']:.0f}% |")
        print(lines[-1])
    lines += ["", "## Kept: round trip (sentence → TTS → Griffin-Lim → ASR → sentence)", "",
              "| file | sentence id | sentence in | TTS frames (reference recording) | transcript back | WER | audio |",
              "|---|---|---|---|---|---|---|"]
    for j, r in enumerate(kept_rt):
        k = len(kept_asr) + j
        name = f"showcase_{k}.gif"
        render_single(r, OUT / name)
        wav_path = play / f"showcase_rt_{j}.wav"
        sf.write(wav_path, r["wav"], ST.TTS_SR)
        lines.append(f"| {name} | {r['id']} | {r['ref']} | {r['gen_frames']} ({r['ref_frames']}) | {r['hyp']} | "
                     f"{100 * r['wer']:.0f}% | `data/speech/play/{wav_path.name}` |")
        print(lines[-1])
    n_frames = render_gallery(kept, OUT / "showcase_gallery.gif")

    lines += ["", "## All candidates", "", f"- ASR: {fmt_dist(asr_rows)}. The released held-out number over all 504 clips is 5.7%.",
              f"- Round trip: {fmt_dist(rt_rows)}. The released number over these 50 sentences is 20.9%; the gap is "
              f"the prenet-dropout draw (`roundtrip` does not seed it), which moves the corpus WER by a few points "
              f"and the per-sentence result by much more: LJ001-0183 has two dropped words in `speech_samples.md` "
              f"and none here.",
              f"- Round-trip clips where the stop token never fired (hit 300 decoder steps): "
              f"{sum(not r['stopped'] for r in rt_rows)}.", "",
              "## Worst ASR candidates (not kept; reference / model)", ""]
    for r in sorted(asr_rows, key=lambda r: -r["wer"])[:5]:
        lines += [f"- **{r['id']}** WER {100 * r['wer']:.0f}%  ", f"  ref: `{r['ref']}`  ", f"  hyp: `{r['hyp']}`"]
    lines += ["", "## Worst round-trip candidates (not kept; sentence in / transcript back)", ""]
    for r in sorted(rt_rows, key=lambda r: -r["wer"])[:5]:
        lines += [f"- **{r['id']}** WER {100 * r['wer']:.0f}%, {r['gen_frames']} generated frames vs {r['ref_frames']} in the recording"
                  + ("" if r["stopped"] else ", stop token never fired") + "  ",
                  f"  in:  `{r['ref']}`  ", f"  out: `{r['hyp']}`"]
    lines += ["", f"Gallery: `showcase_gallery.gif`, {n_frames} frames, mel revealed at 2× real time, last frame held 1.5 s."]
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[lines.index("## All candidates"):]))


if __name__ == "__main__":
    main()
