"""Play with the trained audio models (modules/11_audio/README.md, "Try it").

    python -m nano_everything.audio.play codec    --wav in.wav                 # round trip through the codec
    python -m nano_everything.audio.play say      --text "..."                 # LLM-TTS → wav
    python -m nano_everything.audio.play continue --wav prompt.wav --seconds 3 # speech → speech continuation

Each command loads the released checkpoints ``data/audio/ckpt/{codec,tts,slm}.pt`` by default
(``--codec`` / ``--ckpt`` for your own), writes a 16 kHz WAV plus a PNG of its log-mel under
``data/audio/play/`` (``--out`` to choose), transcribes what it produced with Module 6's
recogniser, and prints how to listen. ``--wav`` also accepts a bare LJSpeech clip id such as
``LJ001-0053``. A GPU is optional; ``--help`` on every subcommand documents each flag.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

from nano_everything.audio import reference as A
from nano_everything.audio import train as T
from nano_everything.speech import reference as S
from nano_everything.speech import train as ST
from nano_everything.core.paths import data_dir, require_ckpt, set_threads


def _seed_all(seed: int, device) -> torch.Generator:
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    return torch.Generator(device=device).manual_seed(seed)


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _out_path(args, slug: str, suffix: str = ".wav") -> Path:
    out = Path(args.out) if args.out else data_dir("audio") / "play" / f"{slug}{suffix}"
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _write(out: Path, wav: torch.Tensor, title: str, banner_input: str, banner_output: str) -> Path:
    """Write the wav and a log-mel PNG with the shared INPUT / OUTPUT banner on top."""
    import soundfile as sf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from nano_everything.core.media_labels import io_banner, with_banner
    wav = wav.clamp(-1, 1)
    sf.write(out, wav[0].cpu().numpy(), A.SR)
    mel = S.log_mel_spectrogram(wav, T.ASR_SR, T.ASR_NFFT, T.ASR_HOP, T.N_MELS)[0].cpu().numpy()   # (80, T)
    png = out.with_suffix(".png")
    fig, ax = plt.subplots(1, 1, figsize=(10, 2.6))
    ax.imshow(mel, origin="lower", aspect="auto", cmap="magma")
    ax.set_title(title, fontsize=14)
    ax.set_yticks([])
    ax.set_xlabel(f"log-mel, {wav.shape[-1] / A.SR:.2f} s", fontsize=14)
    ax.tick_params(labelsize=12)
    plt.tight_layout()
    fig.savefig(png, dpi=100)
    plt.close(fig)
    im = Image.open(png).convert("RGB")
    with_banner(im, io_banner(im.width, banner_input, banner_output)).save(png)
    return png


def _load_wav(spec: str, device) -> torch.Tensor:
    path = ST._resolve_wav(spec, data_dir("speech"))
    return ST.load_wav(str(path), A.SR, device)


def _judge(device) -> T.Judge:
    return T.Judge(device)


# --------------------------------------------------------------------------- codec


@torch.no_grad()
def cmd_codec(args):
    set_threads()
    device = _device()
    if args.n_q < 1:
        raise SystemExit("--n-q must be at least 1")
    codec_path = require_ckpt("audio", "codec.pt", args.codec)
    require_ckpt("speech", "asr.pt")
    wav = _load_wav(args.wav, device)
    codec = T.load_codec(codec_path, device)
    if args.n_q > codec.n_q:
        raise SystemExit(f"--n-q {args.n_q} exceeds the codec's {codec.n_q} codebooks")
    judge = _judge(device)
    x, lengths = T.pad_batch([wav[0]], codec.hop)
    x = x.to(device)
    codes = codec.encode(x, args.n_q)
    y = codec.decode(codes)[:, : wav.shape[-1]]
    secs = wav.shape[-1] / A.SR
    slug = Path(args.wav).stem.replace(".", "_") + f"_nq{args.n_q}"
    out = _out_path(args, f"codec_{slug}")
    asr_in, asr_out = judge.transcribe(wav)[0], judge.transcribe(y)[0]
    kbps = A.bitrate_bps(args.n_q) / 1000
    verdict = "recogniser transcript identical" if asr_in == asr_out else f"recogniser heard: {asr_out}"
    png = _write(out, y, f"codec round trip, {args.n_q} codebooks: {Path(args.wav).name}",
                 f"{Path(args.wav).name} ({secs:.2f} s): {asr_in}", f"{kbps:g} kbps round trip ({args.n_q} codebooks); {verdict}")
    usage = [A.codebook_usage(codes[0, k], codec.codebook_size)[1] for k in range(codes.shape[1])]
    print(f"input   : {args.wav}  {secs:.2f}s  {wav.shape[-1]} samples at {A.SR} Hz ({16 * A.SR / 1000:.0f} kbps PCM)")
    print(f"tokens  : {codes.shape[1]} codebooks x {codes.shape[2]} frames at {A.FRAME_RATE} Hz = {codes.numel()} tokens "
          f"-> {A.bitrate_bps(args.n_q) / 1000:.1f} kbps  ({16 * A.SR / A.bitrate_bps(args.n_q):.0f}x smaller)")
    print(f"codes   : frame 0 = {codes[0, :, 0].tolist()}   codebook perplexity in this clip = {[round(u) for u in usage]}")
    print(f"mel dist: {T.mel_distance(wav, y):.3f}  (mean |delta log-mel|, 80 bins)")
    print(f"asr in  : {asr_in}")
    print(f"asr out : {asr_out}")
    print(f"wrote   : {out.resolve()}  {png.resolve()}")
    print(ST._playback_hint(out.resolve()))


# --------------------------------------------------------------------------- say


def _gif_from_trace(path: Path, trace: list[torch.Tensor], wav_final: torch.Tensor, text: str,
                    output: str, output_final: str) -> None:
    """Animate the delayed token grid filling in step by step (staircase visible) over the
    log-mel of the audio decoded from the frames finished so far. Every frame carries the
    shared INPUT / OUTPUT banner; the held final frames add the recogniser's transcript."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    from nano_everything.core.media_labels import BG, io_banner, with_banner
    k = trace[-1].shape[0]
    s_final = trace[-1].shape[1]
    final_mel = S.log_mel_spectrogram(wav_final, T.ASR_SR, T.ASR_NFFT, T.ASR_HOP, T.N_MELS)[0].cpu().numpy()
    frames = []
    steps = list(range(0, len(trace) - 1, max(1, (len(trace) - 1) // 30))) + [len(trace) - 1]
    for i in steps:
        d = trace[i]
        grid = np.full((k, s_final), np.nan)
        vals = d.numpy().astype(float)
        vals[vals >= A.CODEBOOK_SIZE] = np.nan
        grid[:, : d.shape[1]] = vals
        n_done = max(0, d.shape[1] - (k - 1)) if i < len(trace) - 1 else s_final - (k - 1)
        fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 4.0), gridspec_kw={"height_ratios": [1.2, 2]})
        ax0.imshow(grid, aspect="auto", cmap="twilight", interpolation="nearest", vmin=0, vmax=A.CODEBOOK_SIZE)
        ax0.set_yticks(range(k))
        ax0.set_yticklabels([f"cb{j}" for j in range(k)], fontsize=10)
        ax0.set_xlim(-0.5, s_final - 0.5)
        ax0.tick_params(axis="x", labelsize=12)
        ax0.set_title(f"delayed codec tokens, step {min(i, len(trace) - 1)}: {n_done} of {s_final - (k - 1)} frames complete",
                      fontsize=14)
        mel_cols = int(final_mel.shape[1] * n_done / max(1, s_final - (k - 1)))
        shown = np.full_like(final_mel, final_mel.min())
        shown[:, :mel_cols] = final_mel[:, :mel_cols]
        ax1.imshow(shown, origin="lower", aspect="auto", cmap="magma")
        ax1.set_yticks([])
        ax1.tick_params(axis="x", labelsize=12)
        ax1.set_xlabel("log-mel of the decoded audio (frames finished so far)", fontsize=14)
        plt.tight_layout()
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    width = frames[0].width
    banner, banner_final = io_banner(width, text, output), io_banner(width, text, output_final)
    h = max(banner.height, banner_final.height)                     # same height for every frame
    banner, banner_final = [b if b.height == h else _pad_to(b, h, BG) for b in (banner, banner_final)]
    out = [with_banner(f, banner) for f in frames[:-1]] + [with_banner(frames[-1], banner_final)] * 10
    out = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in out]
    out[0].save(path, save_all=True, append_images=out[1:], duration=120, loop=0, optimize=True)  # ms per frame


def _pad_to(im, height: int, bg):
    from PIL import Image
    padded = Image.new("RGB", (im.width, height), bg)
    padded.paste(im, (0, 0))
    return padded


@torch.no_grad()
def cmd_say(args):
    set_threads()
    device = _device()
    text = S.normalize_text(args.text)
    if not text:
        raise SystemExit(f"--text {args.text!r} has no letters left after normalisation (a-z, space and ' only)")
    if args.max_seconds <= 0 or args.temperature < 0:
        raise SystemExit("--max-seconds must be positive and --temperature non-negative")
    dropped = sorted({ch for ch in args.text if not (ch.isascii() and ch.isalpha()) and ch not in " '" and not ch.isspace()})
    if dropped:
        print(f"warning: the model was trained on lower-case letters only; dropped {''.join(dropped)!r} -> {text!r}"
              + ("  (spell numbers out)" if any(ch.isdigit() for ch in dropped) else ""))
    tts_path = require_ckpt("audio", "tts.pt", args.ckpt)
    codec_path = require_ckpt("audio", "codec.pt", args.codec)
    require_ckpt("speech", "asr.pt")
    g = _seed_all(args.seed, device)
    tok = T.get_tokenizer()
    model, margs = T.load_lm(tts_path, device)
    codec = T.load_codec(codec_path, device)
    judge = _judge(device)
    T.TOK = tok
    mono = T.is_monologue_tts(margs)
    ids = T.encode_words(tok, text) if mono else T.tts_text_ids(text, margs)
    trace: list | None = [] if args.gif else None
    codes, stopped, stream = T.synthesize(model, margs, text, int(args.max_seconds * A.FRAME_RATE), args.temperature,
                                          args.top_k, g, device, trace=trace, guidance=args.guidance)
    wav = codec.decode(codes.to(device))
    wav = wav / wav.abs().max().clamp_min(1e-5) * 0.9
    slug = "_".join(text.split()[:4]) or "say"
    out = _out_path(args, f"say_{slug}_seed{args.seed}")
    asr = judge.transcribe(wav)[0]
    gif_output = f"codec tokens ({codes.shape[1]} streams, delay pattern) -> decoded speech"
    png = _write(out, wav, f"{codes.shape[-1]} codec frames = {codes.shape[-1] / A.FRAME_RATE:.2f} s", text,
                 f"{gif_output}; the recogniser heard: {asr}")
    if mono:
        print(f"text    : {text}  ({sum(len(w) for w in ids)} BPE tokens in {len(ids)} words, forced onto the speech LM's monologue)")
        starts = [int(i) for i, t in enumerate(stream.tolist()) if t < A.TEXT_VOCAB_BASE]
        print(f"timing  : the model placed the words at steps {starts}  (20 ms each; text runs {margs.text_lead} frames ahead of audio)")
    else:
        print(f"text    : {text}  ({len(ids)} {'character' if getattr(margs, 'text_mode', 'bpe') == 'chars' else 'BPE'} tokens)")
    print(f"frames  : {codes.shape[-1]} codec frames x {codes.shape[1]} codebooks = {codes.shape[-1] / A.FRAME_RATE:.2f}s of audio; "
          + ("EOS emitted" if stopped and not mono else "all words placed" if stopped
             else f"hit --max-seconds {args.max_seconds}: probably cut off or babbling"))
    print(f"asr     : {asr}")
    print(f"wrote   : {out.resolve()}  {png.resolve()}")
    if trace:
        gif = out.with_suffix(".gif")
        _gif_from_trace(gif, trace, wav, text, gif_output, f"{gif_output}; the recogniser heard: {asr}")
        print(f"gif     : {gif.resolve()}")
    print(ST._playback_hint(out.resolve()))
    print(f"seed    : {args.seed}  (sampling with temperature {args.temperature}, top-k {args.top_k}; change --seed for another reading)")


# --------------------------------------------------------------------------- continue


@torch.no_grad()
def cmd_continue(args):
    set_threads()
    device = _device()
    if args.seconds <= 0 or args.prompt_seconds <= 0 or args.temperature < 0:
        raise SystemExit("--seconds and --prompt-seconds must be positive, --temperature non-negative")
    slm_path = require_ckpt("audio", "slm.pt", args.ckpt)
    codec_path = require_ckpt("audio", "codec.pt", args.codec)
    require_ckpt("speech", "asr.pt")
    g = _seed_all(args.seed, device)
    T.TOK = T.get_tokenizer()
    wav = _load_wav(args.wav, device)
    p_frames = int(args.prompt_seconds * A.FRAME_RATE)
    if wav.shape[-1] < p_frames * A.HOP:
        raise SystemExit(f"{args.wav} is {wav.shape[-1] / A.SR:.2f}s long; --prompt-seconds {args.prompt_seconds} needs more")
    model, margs = T.load_lm(slm_path, device)
    codec = T.load_codec(codec_path, device)
    judge = _judge(device)
    prompt = wav[:, : p_frames * A.HOP]
    codes = codec.encode(prompt)[0]
    wt, ws, heard = T.align_words(judge, prompt, None, p_frames)
    stream = A.monologue_stream(wt, ws, p_frames)
    n_frames = int(args.seconds * A.FRAME_RATE)
    monologue = bool(margs.text_weight > 0 and not getattr(margs, "no_monologue", False))
    text_out, out_codes = A.slm_continue(model, stream, codes, n_frames, margs.text_lead, monologue=monologue,
                                         temperature=args.temperature, top_k=args.top_k, generator=g, device=device)
    full = codec.decode(out_codes.to(device))
    full = full / full.abs().max().clamp_min(1e-5) * 0.9
    cont = full[:, p_frames * A.HOP:]
    mono_ids = [int(t) for t in text_out[p_frames:] if int(t) < A.TEXT_VOCAB_BASE]
    mono = T.TOK.decode(mono_ids).strip() if mono_ids else ""
    slug = Path(args.wav).stem.replace(".", "_")
    out = _out_path(args, f"continue_{slug}_seed{args.seed}")
    asr = judge.transcribe(cont)[0]
    png = _write(out, full, f"prompt {args.prompt_seconds:g} s | continuation {args.seconds:g} s: {Path(args.wav).name}",
                 f"{Path(args.wav).name}, first {args.prompt_seconds:g} s of speech: {heard.strip()}",
                 f"{args.seconds:g} s continuation" + (f"; monologue: {mono}" if monologue else "")
                 + f"; the recogniser heard: {asr}")
    print(f"prompt  : {args.wav}  first {args.prompt_seconds}s -> {p_frames} frames")
    print(f"heard   : {heard}     (the recogniser's transcript of the prompt, which becomes the prompt's text stream)")
    print(f"mono    : {mono if monologue else '(codec-only model: no inner monologue)'}")
    print(f"asr     : {asr}     (the recogniser on the {args.seconds}s the model produced)")
    print(f"wrote   : {out.resolve()}  {png.resolve()}   (prompt followed by the continuation)")
    print(ST._playback_hint(out.resolve()))
    print(f"seed    : {args.seed}  (temperature {args.temperature}, top-k {args.top_k}; text runs {margs.text_lead} frames ahead of audio)")


# --------------------------------------------------------------------------- CLI


def main(argv=None):
    fmt = argparse.ArgumentDefaultsHelpFormatter
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--codec", default=None, help="codec checkpoint (default: data/audio/ckpt/codec.pt)")
    common.add_argument("--out", default=None, help="output .wav path (default: data/audio/play/<auto>.wav)")
    common.add_argument("--seed", type=int, default=0, help="seed for sampling (torch, numpy, random)")

    c = sub.add_parser("codec", parents=[common], formatter_class=fmt, help="encode a wav to tokens and back")
    c.add_argument("--wav", required=True, help="audio file (any rate; resampled to 16 kHz) or an LJSpeech id like LJ001-0053")
    c.add_argument("--n-q", type=int, default=A.N_Q, help="codebooks to keep (fewer = lower bitrate)")

    s = sub.add_parser("say", parents=[common], formatter_class=fmt, help="text → codec tokens → wav (LLM-TTS)")
    s.add_argument("--text", required=True, help="sentence to speak (letters, spaces and apostrophes)")
    s.add_argument("--ckpt", default=None, help="TTS checkpoint (default: data/audio/ckpt/tts.pt)")
    s.add_argument("--max-seconds", type=float, default=12.0, help="cap on the generated audio length")
    s.add_argument("--temperature", type=float, default=0.8, help="sampling temperature (0 = greedy)")
    s.add_argument("--top-k", type=int, default=50, help="top-k sampling (0 = off)")
    s.add_argument("--guidance", type=float, default=3.0,
                   help="classifier-free guidance on the text (1 = off; ignored by a monologue-TTS checkpoint)")
    s.add_argument("--gif", action="store_true", help="also write a GIF of the token grid filling in")

    k = sub.add_parser("continue", parents=[common], formatter_class=fmt, help="speech prompt → speech continuation + monologue")
    k.add_argument("--wav", required=True, help="prompt audio (any rate) or an LJSpeech id like LJ001-0053")
    k.add_argument("--ckpt", default=None, help="speech-LM checkpoint (default: data/audio/ckpt/slm.pt)")
    k.add_argument("--prompt-seconds", type=float, default=2.0, help="how much of the file to use as the prompt")
    k.add_argument("--seconds", type=float, default=3.0, help="length of the continuation")
    k.add_argument("--temperature", type=float, default=0.8, help="sampling temperature (0 = greedy)")
    k.add_argument("--top-k", type=int, default=50, help="top-k sampling (0 = off)")

    args = ap.parse_args(argv)
    {"codec": cmd_codec, "say": cmd_say, "continue": cmd_continue}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
