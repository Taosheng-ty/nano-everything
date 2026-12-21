"""Pick verifiable Module 11 samples and render them as labelled input-vs-output GIFs.

Two kinds of example, both judged by Module 6's recogniser on held-out LJSpeech clips:

  codec round trip   original (amber) → 4 kbps reconstruction and 0.5 kbps reconstruction (green);
                     kept when the recogniser's transcript of the 4 kbps audio is identical to its
                     transcript of the original
  continuation       first 2 s of a clip (amber) → the speech LM's next 3 s (green); scored by the
                     valid-word rate of the recogniser's transcript against the LJSpeech vocabulary

Writes

  modules/11_audio/samples/showcase_codec_<k>.gif / showcase_continue_<k>.gif   one example each, bannered
  modules/11_audio/samples/showcase_gallery.gif                                 a grid of the kept examples
  modules/11_audio/samples/showcase.md                                          what was kept, why, and the worst
  data/audio/play/showcase_*.wav                                          the audio of the kept examples

    python modules/11_audio/make_showcase.py                 # GPU if available; caches candidates
    python modules/11_audio/make_showcase.py --render-only   # re-render from the cached candidates
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.audio import reference as A  # noqa: E402
from nano_everything.audio import train as T  # noqa: E402
from nano_everything.speech import reference as S  # noqa: E402
from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.paths import data_dir, require_ckpt, set_threads  # noqa: E402

OUT = ROOT / "modules" / "11_audio" / "samples"
PLAY = data_dir("audio") / "play"
CACHE = PLAY / "showcase_candidates.pt"
ERR = (255, 110, 110)            # words the recogniser got wrong / non-words
PANEL = (26, 30, 38)             # not-yet-revealed part of a spectrogram
N_CODEC, LOW_NQ = 48, 1          # held-out clips for the codec; the low bitrate shown (0.5 kbps)
N_CONT, CONT_SEEDS = 40, (0, 1)  # held-out prompts × seeds for the continuation
P_SEC, C_SEC = 2.0, 3.0


# --------------------------------------------------------------------------- generation


def _seed_all(seed: int, device) -> torch.Generator:
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    return torch.Generator(device=device).manual_seed(seed)


def word_diff(hyp: str, ref: str) -> list[bool]:
    """For each word of ``hyp``: does it line up with the same word in ``ref``? (edit-distance alignment)"""
    h, r = hyp.split(), ref.split()
    n, m = len(h), len(r)
    D = np.zeros((n + 1, m + 1), dtype=int)
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (h[i - 1] != r[j - 1]))
    ok = [False] * n
    i, j = n, m
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (h[i - 1] != r[j - 1]):
            ok[i - 1] = h[i - 1] == r[j - 1]
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return ok


def generate(device) -> dict:
    set_threads()
    data = T.Wavs(data_dir("audio"))
    codec = T.load_codec(require_ckpt("audio", "codec.pt"), device)
    judge = T.Judge(device)
    T.TOK = T.get_tokenizer()
    vocab = {w for i in data.train_idx for w in data.texts[i].split()}
    # ---- codec round trips
    codec_rows = []
    for i in data.val_idx[:N_CODEC]:
        wav = data.wav(i, device)[None]
        n = wav.shape[-1]
        x, _ = T.pad_batch([wav[0]], codec.hop)
        x = x.to(device)
        row = dict(id=data.ids[i], truth=data.texts[i], secs=n / A.SR, wav=data.wavs[i].clone(),
                   asr_orig=judge.transcribe(wav)[0], recon={}, asr={}, mel_dist={})
        for nq in (A.N_Q, LOW_NQ):
            y = codec.decode(codec.encode(x, nq))[:, :n].clamp(-1, 1)
            row["recon"][nq] = (y[0].cpu() * 32767).round().to(torch.int16)
            row["asr"][nq] = judge.transcribe(y)[0]
            row["mel_dist"][nq] = T.mel_distance(wav, y)
        row["ok"] = row["asr"][A.N_Q] == row["asr_orig"]
        codec_rows.append(row)
        print(f"codec {row['id']} {row['secs']:.1f}s identical={row['ok']}  low: {row['asr'][LOW_NQ]}", flush=True)
    # ---- continuations
    model, margs = T.load_lm(require_ckpt("audio", "slm.pt"), device)
    p_frames, c_frames = int(P_SEC * A.FRAME_RATE), int(C_SEC * A.FRAME_RATE)
    need = (p_frames + c_frames) * codec.hop
    prompts = [i for i in data.val_idx if data.wavs[i].shape[0] >= need][:N_CONT]
    cont_rows = []
    for i in prompts:
        wav = data.wav(i, device)[None]
        prompt = wav[:, : p_frames * codec.hop]
        codes = codec.encode(prompt)[0]
        wt, ws, heard = T.align_words(judge, prompt, None, p_frames)
        stream = A.monologue_stream(wt, ws, p_frames)
        real = wav[:, p_frames * codec.hop: need]
        asr_real = judge.transcribe(real)[0]
        for seed in CONT_SEEDS:
            g = _seed_all(seed, device)
            text_out, out_codes = A.slm_continue(model, stream, codes, c_frames, margs.text_lead, monologue=True,
                                                 temperature=0.8, top_k=50, generator=g, device=device)
            full = codec.decode(out_codes.to(device))
            full = full / full.abs().max().clamp_min(1e-5) * 0.9
            cont = full[:, p_frames * codec.hop:]
            asr = judge.transcribe(cont)[0]
            mono_ids = [int(t) for t in text_out[p_frames:] if int(t) < A.TEXT_VOCAB_BASE]
            mono = T.TOK.decode(mono_ids).strip() if mono_ids else ""
            words = asr.split()
            valid = [w in vocab for w in words]
            cont_rows.append(dict(id=data.ids[i], seed=seed, truth=data.texts[i], heard=heard.strip(), mono=mono,
                                  asr=asr, asr_real=asr_real, valid=valid,
                                  rate=(sum(valid) / len(valid)) if valid else 0.0,
                                  rate_real=T.valid_word_rate([asr_real], vocab),
                                  wav=(full[0].cpu() * 32767).round().to(torch.int16), codes=out_codes[0].cpu()))
            print(f"cont {data.ids[i]} seed {seed}: heard '{heard.strip()}' | mono '{mono}' | asr '{asr}' "
                  f"valid {sum(valid)}/{len(valid)}", flush=True)
    return dict(codec=codec_rows, cont=cont_rows, p_frames=p_frames, c_frames=c_frames, n_vocab=len(vocab))


# --------------------------------------------------------------------------- drawing


def mel_of(wav_i16: torch.Tensor) -> np.ndarray:
    w = wav_i16.float()[None] / 32767.0
    return S.log_mel_spectrogram(w, T.ASR_SR, T.ASR_NFFT, T.ASR_HOP, T.N_MELS)[0].numpy()   # (80, T)


def mel_image(mel: np.ndarray, w: int, h: int, lo: float, hi: float) -> Image.Image:
    from matplotlib import colormaps
    x = np.clip((mel - lo) / max(1e-6, hi - lo), 0, 1)
    x = np.round(x * 23) / 23                                   # 24 levels: crisp GIF palette, small files
    rgb = (colormaps["magma"](x)[..., :3] * 255).astype(np.uint8)[::-1]   # low frequencies at the bottom
    return Image.fromarray(rgb).resize((w, h), Image.BILINEAR)


def codes_image(codes: torch.Tensor, w: int, h: int) -> Image.Image:
    from matplotlib import colormaps
    x = np.round(codes.numpy().astype(float) / A.CODEBOOK_SIZE * 15) / 15
    rgb = (colormaps["twilight"](x)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((w, h), Image.NEAREST)


def reveal(im: Image.Image, frac: float, x0: int = 0) -> Image.Image:
    """Hide the part of ``im`` to the right of ``x0 + frac * (width - x0)`` behind a flat panel."""
    if frac >= 1:
        return im
    out = im.copy()
    cut = x0 + int(round(frac * (im.width - x0)))
    ImageDraw.Draw(out).rectangle([cut, 0, im.width, im.height], fill=PANEL)
    if frac > 0 or x0 > 0:
        ImageDraw.Draw(out).rectangle([max(0, cut - 1), 0, cut, im.height], fill=FG)
    return out


def draw_words(d: ImageDraw.ImageDraw, x: int, y: int, parts: list[tuple[str, tuple]], f, max_x: int, line_h: int) -> int:
    """Draw coloured words with wrapping (a ``parts`` entry is ``(text, colour)``); returns the next y."""
    cx = x
    space = d.textlength(" ", font=f)
    for text, col in parts:
        for word in text.split():
            w = d.textlength(word, font=f)
            if cx > x and cx + w > max_x:
                cx, y = x, y + line_h
            d.text((cx, y), word, fill=col, font=f)
            cx += w + space
    return y + line_h


def tag(d: ImageDraw.ImageDraw, x: int, y: int, label: str, color, size: int) -> int:
    f = font(size - 2, bold=True)
    w = int(d.textlength(label, font=f)) + 12
    h = size + 4
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=color)
    d.text((x + w // 2, y + h // 2), label, fill=(12, 14, 18), font=f, anchor="mm")
    return x + w + 8


def coloured(hyp: str, ref: str) -> list[tuple[str, tuple]]:
    return [(w, FG if ok else ERR) for w, ok in zip(hyp.split(), word_diff(hyp, ref))]


def codec_tile(r: dict, tw: int, frac: float, size: int = 14) -> Image.Image:
    """original mel (amber) / 4 kbps mel / 0.5 kbps mel (green), each with its transcript."""
    pad, line_h, mel_h = 8, size + 5, int(size * 3.2)
    f, fb = font(size), font(size, bold=True)
    mels = {"orig": mel_of(r["wav"]), **{nq: mel_of(r["recon"][nq]) for nq in (A.N_Q, LOW_NQ)}}
    lo, hi = np.percentile(mels["orig"], 2), np.percentile(mels["orig"], 99.5)
    rows = [("INPUT", INPUT_COLOR, f"original, {r['secs']:.2f} s", mels["orig"],
             [(r["truth"], FG)] if r["asr_orig"] == r["truth"]
             else [("recogniser:", DIM)] + coloured(r["asr_orig"], r["truth"])),
            ("OUTPUT", OUTPUT_COLOR, f"{A.bitrate_bps(A.N_Q) / 1000:g} kbps, {A.N_Q} codebooks", mels[A.N_Q],
             [("recogniser: identical to the original", OUTPUT_COLOR)] if r["ok"]
             else [("recogniser:", DIM)] + coloured(r["asr"][A.N_Q], r["asr_orig"])),
            ("OUTPUT", OUTPUT_COLOR, f"{A.bitrate_bps(LOW_NQ) / 1000:g} kbps, {LOW_NQ} codebook", mels[LOW_NQ],
             [("recogniser:", DIM)] + coloured(r["asr"][LOW_NQ], r["asr_orig"]))]
    # measure text height first
    probe = ImageDraw.Draw(Image.new("RGB", (tw, 10)))
    heights = []
    for _, _, _, _, parts in rows:
        y = draw_words(probe, pad, 0, parts, f, tw - pad, line_h)
        heights.append(y)
    H = pad + line_h + 4 + sum(line_h + 2 + mel_h + 4 + h + pad for h in heights)
    im = Image.new("RGB", (tw, H), BG)
    d = ImageDraw.Draw(im)
    d.text((pad, pad), f"{r['id']}  ·  held-out clip", fill=FG, font=fb)
    y = pad + line_h + 4
    for k, (lbl, col, desc, mel, parts) in enumerate(rows):
        x = tag(d, pad, y, lbl, col, size)
        d.text((x, y + 1), desc, fill=col, font=fb)
        y += line_h + 2
        strip = mel_image(mel, tw - 2 * pad, mel_h, lo, hi)
        if k > 0:
            strip = reveal(strip, frac)
        im.paste(strip, (pad, y))
        d.rectangle([pad - 1, y - 1, tw - pad, y + mel_h], outline=col, width=2)
        y += mel_h + 4
        y = draw_words(d, pad, y, parts, f, tw - pad, line_h) + pad
    return im


def cont_tile(r: dict, tw: int, frac: float, p_frames: int, size: int = 14) -> Image.Image:
    """prompt mel (amber) + continuation mel and codec tokens (green), with the transcripts."""
    pad, line_h, mel_h, code_h = 8, size + 5, int(size * 3.2), int(size * 2.0)
    f, fb = font(size), font(size, bold=True)
    mel = mel_of(r["wav"])
    lo, hi = np.percentile(mel, 2), np.percentile(mel, 99.5)
    n_total = r["codes"].shape[1]
    split_x = int(round((tw - 2 * pad) * p_frames / n_total))
    parts = [[("prompt, recogniser hears:", INPUT_COLOR), (r["heard"], FG)],
             [("monologue (words it plans):", OUTPUT_COLOR), (r["mono"] or "(nothing)", FG)],
             [("heard in its audio:", OUTPUT_COLOR)]
             + [(w, FG if ok else ERR) for w, ok in zip(r["asr"].split(), r["valid"])]
             + [(f"  ({sum(r['valid'])}/{len(r['valid'])} real words)", DIM)],
             [("reader actually said next:", DIM), (r["asr_real"], DIM)]]
    probe = ImageDraw.Draw(Image.new("RGB", (tw, 10)))
    text_h = sum(draw_words(probe, pad, 0, p, f, tw - pad, line_h) for p in parts)
    H = pad + line_h + 4 + line_h + 2 + mel_h + 4 + code_h + 6 + text_h + pad
    im = Image.new("RGB", (tw, H), BG)
    d = ImageDraw.Draw(im)
    d.text((pad, pad), f"{r['id']}  ·  held-out clip, seed {r['seed']}", fill=FG, font=fb)
    y = pad + line_h + 4
    x = tag(d, pad, y, "INPUT", INPUT_COLOR, size)
    d.text((x, y + 1), f"first {P_SEC:g} s", fill=INPUT_COLOR, font=fb)
    x = tag(d, pad + split_x + 4, y, "OUTPUT", OUTPUT_COLOR, size)
    d.text((x, y + 1), f"next {C_SEC:g} s", fill=OUTPUT_COLOR, font=fb)
    y += line_h + 2
    strip = reveal(mel_image(mel, tw - 2 * pad, mel_h, lo, hi), frac, x0=split_x)
    im.paste(strip, (pad, y))
    d.rectangle([pad - 1, y - 1, pad + split_x, y + mel_h], outline=INPUT_COLOR, width=2)
    d.rectangle([pad + split_x, y - 1, tw - pad, y + mel_h], outline=OUTPUT_COLOR, width=2)
    y += mel_h + 4
    grid = reveal(codes_image(r["codes"], tw - 2 * pad, code_h), frac, x0=split_x)
    im.paste(grid, (pad, y))
    d.rectangle([pad - 1, y - 1, pad + split_x, y + code_h], outline=INPUT_COLOR, width=2)
    d.rectangle([pad + split_x, y - 1, tw - pad, y + code_h], outline=OUTPUT_COLOR, width=2)
    y += code_h + 6
    for p in parts:
        y = draw_words(d, pad, y, p, f, tw - pad, line_h)
    return im


def save_gif(path: Path, frames: list[Image.Image], duration=140, hold_last=1500):
    durs = [duration] * len(frames)
    durs[0] = max(duration, 500)
    durs[-1] = hold_last
    q = [f.quantize(colors=128, method=Image.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)


FRACS = [i / 11 for i in range(12)]


def render_single(kind: str, r: dict, path: Path, p_frames: int, width: int = 1000):
    if kind == "codec":
        frames = [codec_tile(r, width, fr, size=18) for fr in FRACS]
        inp = f"{r['id']}, a held-out LJSpeech clip ({r['secs']:.2f} s)"
        out = (f"codec round trip at {A.bitrate_bps(A.N_Q) / 1000:g} kbps (recogniser transcript identical) "
               f"and at {A.bitrate_bps(LOW_NQ) / 1000:g} kbps (words it gets wrong in red)")
    else:
        frames = [cont_tile(r, width, fr, p_frames, size=18) for fr in FRACS]
        inp = f"the first {P_SEC:g} s of {r['id']}, a held-out clip"
        out = (f"{C_SEC:g} s of speech from the speech LM; {sum(r['valid'])}/{len(r['valid'])} of the words the "
               f"recogniser hears are LJSpeech words (non-words in red)")
    banner = io_banner(width, inp, out, size=19, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


def render_gallery(codec_rows: list[dict], cont_rows: list[dict], path: Path, p_frames: int, cols: int = 2,
                   width: int = 1000):
    pad = 10
    tw = (width - (cols + 1) * pad) // cols
    hf = font(16, bold=True)
    head_h = 30

    def sheet(frac: float) -> Image.Image:
        groups = [(f"codec round trip: {len(codec_rows)} held-out clips whose transcript survives "
                   f"{A.bitrate_bps(A.N_Q) / 1000:g} kbps unchanged", [codec_tile(r, tw, frac) for r in codec_rows]),
                  (f"speech continuation: first {P_SEC:g} s given, {C_SEC:g} s generated "
                   f"(log-mel above, the {A.N_Q} codec token streams below)",
                   [cont_tile(r, tw, frac, p_frames) for r in cont_rows])]
        pieces = []
        for title, tiles in groups:
            rows = (len(tiles) + cols - 1) // cols
            heights = [max(t.height for t in tiles[c * cols:(c + 1) * cols]) for c in range(rows)]
            H = head_h + sum(h + pad for h in heights)
            im = Image.new("RGB", (width, H), BG)
            ImageDraw.Draw(im).text((pad, 6), title, fill=FG, font=hf)
            y = head_h
            for c in range(rows):
                for j, t in enumerate(tiles[c * cols:(c + 1) * cols]):
                    im.paste(t, (pad + j * (tw + pad), y))
                y += heights[c] + pad
            pieces.append(im)
        out = Image.new("RGB", (width, sum(p.height for p in pieces) + pad), BG)
        y = pad
        for p in pieces:
            out.paste(p, (0, y))
            y += p.height
        return out

    frames = [sheet(fr) for fr in FRACS]
    banner = io_banner(width, "held-out LJSpeech audio (never seen in training)",
                       "the codec's reconstruction / the speech LM's continuation; Module 6's recogniser is the judge, "
                       "its mistakes and non-words in red", size=18, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


# --------------------------------------------------------------------------- selection + report


def pick_codec(rows: list[dict], n: int = 4) -> list[dict]:
    """Identical transcript at 4 kbps, the recogniser also exact on the original (so the one line of
    text is both the truth and what it heard), 3-7 s so the strip is readable; then spread over lengths."""
    ok = [r for r in rows if r["ok"] and r["asr_orig"] == r["truth"] and 3.0 <= r["secs"] <= 7.0]
    if len(ok) < n:
        ok = [r for r in rows if r["ok"] and 3.0 <= r["secs"] <= 7.0]
    ok = sorted(ok, key=lambda r: r["secs"])
    if len(ok) <= n:
        return ok
    return [ok[int(round(i * (len(ok) - 1) / (n - 1)))] for i in range(n)]


def pick_cont(rows: list[dict], n: int = 4) -> list[dict]:
    """Highest valid-word rate, at least 3 words, one per prompt."""
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: (-r["rate"], -len(r["valid"]))):
        if len(r["valid"]) >= 3 and r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    return out[:n]


def write_wavs(codec_keep: list[dict], cont_keep: list[dict]) -> list[Path]:
    import soundfile as sf
    PLAY.mkdir(parents=True, exist_ok=True)
    paths = []
    for r in codec_keep:
        for nq in (A.N_Q, LOW_NQ):
            p = PLAY / f"showcase_codec_{r['id']}_nq{nq}.wav"
            sf.write(p, r["recon"][nq].numpy(), A.SR)
            paths.append(p)
    for r in cont_keep:
        p = PLAY / f"showcase_continue_{r['id']}_seed{r['seed']}.wav"
        sf.write(p, r["wav"].numpy(), A.SR)
        paths.append(p)
    return paths


def report(c: dict, codec_keep: list[dict], cont_keep: list[dict], wav_paths: list[Path]) -> str:
    codec_rows, cont_rows = c["codec"], c["cont"]
    n_ok = sum(r["ok"] for r in codec_rows)
    n_exact = sum(r["asr_orig"] == r["truth"] for r in codec_rows)
    wer = {nq: S.word_error_rate([r["asr"][nq] for r in codec_rows], [r["truth"] for r in codec_rows]) for nq in (A.N_Q, LOW_NQ)}
    wer_orig = S.word_error_rate([r["asr_orig"] for r in codec_rows], [r["truth"] for r in codec_rows])
    kb8, kb1 = A.bitrate_bps(A.N_Q) / 1000, A.bitrate_bps(LOW_NQ) / 1000
    L = ["# Module 11 showcase: what was kept and why", "",
         "Judge: Module 6's CTC recogniser (`data/speech/ckpt/asr.pt`) on held-out LJSpeech clips (the Module 6 "
         "validation split, never seen by the codec, the speech LM or the recogniser). Every transcript below is "
         "verbatim.", "",
         f"## Codec round trip ({len(codec_rows)} held-out clips)", "",
         f"Selection: the recogniser's transcript of the {kb8:g} kbps reconstruction ({A.N_Q} codebooks) is "
         f"**identical** to its transcript of the original, the recogniser is also exact on the original (so the "
         f"line shown is both the true text and what it heard), 3-7 s long; four spread over that length range.", "",
         f"- identical transcript at {kb8:g} kbps: **{n_ok}/{len(codec_rows)}** clips "
         f"({n_exact}/{len(codec_rows)} of the originals are transcribed exactly); identical even at {kb1:g} kbps: "
         f"{sum(r['asr'][LOW_NQ] == r['asr_orig'] for r in codec_rows)}/{len(codec_rows)} "
         f"({sum(r['asr'][LOW_NQ] == r['asr_orig'] for r in codec_keep)} of the {len(codec_keep)} kept, so the "
         f"{kb1:g} kbps degradation is mostly audible and visible in the mel, not in the transcript)",
         f"- corpus WER vs the true text: original {wer_orig:.3f}, {kb8:g} kbps {wer[A.N_Q]:.3f}, "
         f"{kb1:g} kbps {wer[LOW_NQ]:.3f}",
         f"- mean mel distance: {np.mean([r['mel_dist'][A.N_Q] for r in codec_rows]):.3f} at {kb8:g} kbps, "
         f"{np.mean([r['mel_dist'][LOW_NQ] for r in codec_rows]):.3f} at {kb1:g} kbps", "",
         f"| file | clip | length | true text = recogniser on original = recogniser at {kb8:g} kbps | recogniser at {kb1:g} kbps |",
         "|---|---|---|---|---|"]
    for k, r in enumerate(codec_keep):
        L.append(f"| showcase_codec_{k}.gif | {r['id']} | {r['secs']:.2f} s | {r['truth']} | {r['asr'][LOW_NQ]} |")
    L += ["", f"Worst clips at {kb8:g} kbps (most word edits between the two transcripts; not kept):", ""]
    bad = sorted(codec_rows, key=lambda r: -S.edit_distance(r["asr"][A.N_Q].split(), r["asr_orig"].split()))[:5]
    for r in bad:
        e = S.edit_distance(r["asr"][A.N_Q].split(), r["asr_orig"].split())
        L += [f"- {r['id']} ({r['secs']:.1f} s), {e} word edit(s) in {len(r['asr_orig'].split())} words",
              f"  - original: `{r['asr_orig']}`", f"  - {kb8:g} kbps: `{r['asr'][A.N_Q]}`"]
    rates = np.array([r["rate"] for r in cont_rows])
    real_rates = np.array([r["rate_real"] for r in cont_rows])
    n_words = np.array([len(r["valid"]) for r in cont_rows])
    all_ok = sum(1 for r in cont_rows if r["rate"] == 1.0 and len(r["valid"]) >= 3)
    L += ["", f"## Speech continuation ({len(cont_rows)} candidates: {len({r['id'] for r in cont_rows})} held-out prompts "
              f"× seeds {list(CONT_SEEDS)})", "",
          f"The first {P_SEC:g} s of a held-out clip are the prompt (its text stream is the recogniser's transcript of "
          f"those {P_SEC:g} s, forced-aligned); the speech LM (`slm.pt`, inner monologue) produces {C_SEC:g} s more at "
          f"temperature 0.8, top-k 50. Score: fraction of the words the recogniser hears in the continuation that are "
          f"words of the LJSpeech training transcripts ({c['n_vocab']} word types). Selection: the highest "
          f"valid-word rate with at least 3 words, one example per prompt.", "",
          f"- valid-word rate over all {len(cont_rows)} candidates: mean {rates.mean():.2f}, median {np.median(rates):.2f}; "
          f"all words valid (≥ 3 words): **{all_ok}/{len(cont_rows)}**; ≥ 0.75: {(rates >= 0.75).sum()}/{len(cont_rows)}; "
          f"≤ 0.25: {(rates <= 0.25).sum()}/{len(cont_rows)}",
          f"- words heard per {C_SEC:g} s continuation: mean {n_words.mean():.1f} (min {n_words.min()}, max {n_words.max()})",
          f"- the same score on the reader's real next {C_SEC:g} s (recogniser on real speech): mean {real_rates.mean():.2f}",
          "- the words are LJSpeech's register, not a continuation of the sentence: valid words, not sentences. "
          "Compare each row's transcript with what the reader actually said next.", "",
          "| file | clip | seed | prompt (recogniser) | monologue | recogniser on the continuation | valid words | reader actually said |",
          "|---|---|---|---|---|---|---|---|"]
    for k, r in enumerate(cont_keep):
        L.append(f"| showcase_continue_{k}.gif | {r['id']} | {r['seed']} | {r['heard']} | {r['mono']} | {r['asr']} | "
                 f"{sum(r['valid'])}/{len(r['valid'])} | {r['asr_real']} |")
    L += ["", "Worst candidates (lowest valid-word rate; not kept):", ""]
    for r in sorted(cont_rows, key=lambda r: (r["rate"], -len(r["valid"])))[:6]:
        L.append(f"- {r['id']} seed {r['seed']}: prompt `{r['heard']}` → monologue `{r['mono']}`, recogniser heard "
                 f"`{r['asr']}` ({sum(r['valid'])}/{len(r['valid'])} valid)")
    L += ["", "Audio of the kept examples (16 kHz WAV):", ""] + [f"- `{p}`" for p in wav_paths]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render-only", action="store_true", help="skip generation, use the cached candidates")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.render_only and CACHE.exists():
        c = torch.load(CACHE)
    else:
        c = generate(device)
        PLAY.mkdir(parents=True, exist_ok=True)
        torch.save(c, CACHE)
    OUT.mkdir(parents=True, exist_ok=True)
    codec_keep, cont_keep = pick_codec(c["codec"]), pick_cont(c["cont"])
    wav_paths = write_wavs(codec_keep, cont_keep)
    for k, r in enumerate(codec_keep):
        render_single("codec", r, OUT / f"showcase_codec_{k}.gif", c["p_frames"])
    for k, r in enumerate(cont_keep):
        render_single("cont", r, OUT / f"showcase_continue_{k}.gif", c["p_frames"])
    render_gallery(codec_keep, cont_keep, OUT / "showcase_gallery.gif", c["p_frames"])
    md = report(c, codec_keep, cont_keep, wav_paths)
    (OUT / "showcase.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
