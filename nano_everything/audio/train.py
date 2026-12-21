"""Training / evaluation CLI for the audio tutorial (modules/11_audio/README.md).

    python -m nano_everything.audio.train prepare                           # LJSpeech → 16 kHz int16
    python -m nano_everything.audio.train train-codec --run codec --steps 60000
    python -m nano_everything.audio.train eval-codec  --run codec           # mel distance, WER vs original
    python -m nano_everything.audio.train tokenize    --run codec           # codes + forced-aligned monologue
    python -m nano_everything.audio.train train-tts   --run tts  --steps 30000
    python -m nano_everything.audio.train train-slm   --run slm  --steps 30000 [--no-monologue]
    python -m nano_everything.audio.train eval-tts    --run tts  --n 50
    python -m nano_everything.audio.train eval-slm    --run slm [--baseline-run slm_nomono] --n 50
    python -m nano_everything.audio.train eval-lm     --run tts --shuffle-text           # the shuffle diagnostic
    python -m nano_everything.audio.train mi-cb0      --run codec                         # I(codebook 0; character)

Everything lives under ``data/audio`` (``nano_everything/core/paths.py``: ``data_dir("audio")``); the
ASR judge comes from Module 6 (``data/speech/ckpt/asr.pt``), the text tokenizer and the base
LM from the repo (``results/`` and ``data/base/ckpt/tinystories.pt``). Playing with the trained
models is ``python -m nano_everything.audio.play``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from nano_everything.audio import reference as A
from nano_everything.speech import reference as S
from nano_everything.speech import train as ST
from nano_everything.core.modules import Tokenizer, lr_cosine_schedule
from nano_everything.core.paths import TOKENIZER_MERGES, TOKENIZER_VOCAB, data_dir, require_ckpt, require_file, set_threads

set_threads(int(os.environ.get("AUDIO_THREADS", "8")))

VAL_EVERY = ST.VAL_EVERY                       # the same held-out split as Module 6 (504 clips)
ASR_SR, ASR_NFFT, ASR_HOP, N_MELS = ST.ASR_SR, ST.ASR_NFFT, ST.ASR_HOP, ST.N_MELS


def _root(args) -> Path:
    return Path(args.data) if getattr(args, "data", None) else data_dir("audio")


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def _log(run: Path, rec: dict) -> None:
    with open(run / "log.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #


def prepare(args):
    """LJSpeech wavs (22.05 kHz) → one file of 16 kHz int16 waveforms + normalised transcripts."""
    import soundfile as sf
    root = _root(args)
    root.mkdir(parents=True, exist_ok=True)
    lj = Path(args.ljspeech) if args.ljspeech else data_dir("speech") / "LJSpeech-1.1"
    require_file(lj / "metadata.csv", "LJSpeech-1.1", "download https://keithito.com/LJ-Speech-Dataset/ and extract "
                 f"it under {lj.parent} (Module 6's prepare step uses the same copy)")
    rows = ST.read_metadata(lj.parent)
    dev = _device()
    wavs, texts, ids = [], [], []
    t0 = time.time()
    for i, (cid, text) in enumerate(rows):
        wav, sr = sf.read(lj / "wavs" / f"{cid}.wav", dtype="float32")
        w = torch.from_numpy(wav)[None].to(dev)
        w16 = S.resample(w, sr, A.SR)[0] if sr != A.SR else w[0]
        wavs.append((w16.clamp(-1, 1) * 32767).round().to(torch.int16).cpu())
        texts.append(S.normalize_text(text))
        ids.append(cid)
        if i % 1000 == 0:
            print(f"{i}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    torch.save({"wavs": wavs, "texts": texts, "ids": ids, "sr": A.SR}, root / "wav16.pt")
    hours = sum(w.shape[0] for w in wavs) / A.SR / 3600
    print(f"saved {len(wavs)} clips, {hours:.1f} h at {A.SR} Hz → {root / 'wav16.pt'}")


class Wavs:
    """The prepared waveforms, as float tensors on demand, with the Module 6 train/val split."""

    def __init__(self, root: Path):
        p = require_file(root / "wav16.pt", "prepared LJSpeech waveforms", "python -m nano_everything.audio.train prepare")
        d = torch.load(p)
        self.wavs, self.texts, self.ids = d["wavs"], d["texts"], d["ids"]
        idx = list(range(len(self.wavs)))
        self.train_idx = [i for i in idx if i % VAL_EVERY != 0]
        self.val_idx = [i for i in idx if i % VAL_EVERY == 0]

    def __len__(self):
        return len(self.wavs)

    def wav(self, i: int, device=None) -> torch.Tensor:
        return self.wavs[i].to(device).float() / 32767.0

    def crops(self, idxs: list[int], n: int, rng: random.Random, device) -> torch.Tensor:
        """``(len(idxs), n)`` random crops of ``n`` samples (zero-padded when a clip is shorter)."""
        out = torch.zeros(len(idxs), n)
        for j, i in enumerate(idxs):
            w = self.wavs[i]
            if w.shape[0] > n:
                s = rng.randrange(0, w.shape[0] - n)
                out[j] = w[s:s + n].float() / 32767.0
            else:
                out[j, : w.shape[0]] = w.float() / 32767.0
        return out.to(device)


# --------------------------------------------------------------------------- #
# the ASR judge (Module 6)
# --------------------------------------------------------------------------- #


class Judge:
    """Module 6's CTC recogniser as a black box: ``transcribe(wav16 (B, N)) → list[str]`` and
    ``hidden(wav16) → (B, T', 384)`` encoder features at 25 Hz (the distillation teacher)."""

    def __init__(self, device, path: Path | None = None):
        self.path = require_ckpt("speech", "asr.pt", path)
        self.device = device
        self.model = ST.load_asr(self.path, device)
        ck = torch.load(self.path, map_location="cpu")
        self.mean = torch.tensor(ck["stats"]["mean"], device=device)
        self.std = torch.tensor(ck["stats"]["std"], device=device).clamp_min(1e-3)
        self.vocab = S.CharVocab()

    def mels(self, wav: torch.Tensor, trim: bool = False) -> torch.Tensor:
        m = S.log_mel_spectrogram(wav, ASR_SR, ASR_NFFT, ASR_HOP, N_MELS).transpose(1, 2)   # (B, T, 80)
        if trim:
            m = m[:, :-1]                      # drop the 1 + N/hop'th frame so T' = N / (4 hop) exactly
        return (m - self.mean) / self.std

    @torch.no_grad()
    def log_probs(self, wav: torch.Tensor, lengths: torch.Tensor | None = None):
        mel = self.mels(wav)
        if lengths is None:
            lengths = torch.full((wav.shape[0],), mel.shape[1], device=self.device)
        else:
            lengths = 1 + lengths // ASR_HOP
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            lp, ol = self.model(mel, lengths)
        return lp.float(), ol

    @torch.no_grad()
    def transcribe(self, wav: torch.Tensor, lengths: torch.Tensor | None = None) -> list[str]:
        lp, ol = self.log_probs(wav, lengths)
        return [self.vocab.decode(h) for h in S.ctc_greedy_decode(lp, ol)]

    @torch.no_grad()
    def hidden(self, wav: torch.Tensor) -> torch.Tensor:
        m = self.model
        mel = self.mels(wav, trim=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            x = m.subsample(mel)
            lengths = torch.full((wav.shape[0],), x.shape[1], device=self.device)
            mask = S.padding_mask(lengths, x.shape[1])
            for blk in m.blocks:
                x = blk(x, mask)
            return m.ln_final(x).float()


def pad_batch(wavs: list[torch.Tensor], hop: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad to a common length that is a multiple of ``hop``; returns ``(B, N)`` and lengths."""
    lengths = torch.tensor([w.shape[0] for w in wavs])
    n = int(math.ceil(int(lengths.max()) / hop) * hop)
    out = torch.zeros(len(wavs), n)
    for j, w in enumerate(wavs):
        out[j, : w.shape[0]] = w
    return out, lengths


def mel_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    """Mean |Δ log-mel| with the judge's 80-bin front end (16 kHz, 25 ms / 10 ms)."""
    n = min(x.shape[-1], y.shape[-1])
    lx = S.log_mel_spectrogram(x[..., :n], ASR_SR, ASR_NFFT, ASR_HOP, N_MELS)
    ly = S.log_mel_spectrogram(y[..., :n], ASR_SR, ASR_NFFT, ASR_HOP, N_MELS)
    return float((lx - ly).abs().mean())


# --------------------------------------------------------------------------- #
# codec
# --------------------------------------------------------------------------- #


def build_codec(a) -> A.Codec:
    return A.Codec(channels=a.channels, latent_dim=a.latent_dim, n_q=a.n_q, codebook_size=A.CODEBOOK_SIZE,
                   split=bool(a.split), threshold=a.dead_threshold)


def load_codec(path: Path, device) -> A.Codec:
    ck = torch.load(path, map_location=device)
    model = build_codec(argparse.Namespace(**ck["args"])).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()


def train_codec(args):
    _seed(args.seed)
    root = _root(args)
    run = root / "runs" / args.run
    run.mkdir(parents=True, exist_ok=True)
    device = _device()
    data = Wavs(root)
    model = build_codec(args).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    judge = Judge(device) if args.distill > 0 else None
    proj = nn.Linear(args.latent_dim, 384).to(device) if judge else None
    params = list(model.parameters()) + (list(proj.parameters()) if proj else [])
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.5, 0.9), weight_decay=args.wd)
    rng = random.Random(args.seed)
    crop = int(args.crop_seconds * A.SR)
    print(f"codec: {n_params / 1e6:.2f}M params, split={bool(args.split)}, distill={args.distill}, "
          f"{A.bitrate_bps(args.n_q):.0f} bps at n_q={args.n_q}", flush=True)
    t0 = time.time()
    model.train()
    torch.backends.cudnn.benchmark = True
    # the conv stacks are launch-bound in eager mode (many small kernels at 16 kHz); compiling
    # them is a 1.5x step-time win. The quantizer stays eager (data-dependent EMA updates).
    enc = torch.compile(model.encoder) if args.compile and device.type == "cuda" else model.encoder
    dec = torch.compile(model.decoder) if args.compile and device.type == "cuda" else model.decoder
    for step in range(1, args.steps + 1):
        lr = lr_cosine_schedule(step, args.lr, args.lr * 0.05, args.warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        idxs = [rng.choice(data.train_idx) for _ in range(args.batch)]
        wav = data.crops(idxs, crop, rng, device)
        n_q = args.n_q if rng.random() < 0.5 else rng.randint(1, args.n_q)       # quantizer dropout
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z = enc(wav)
            q, codes, commit = model.rvq(z.float(), n_q)
            wav_hat = dec(q.to(z.dtype))
        loss, parts = A.codec_loss(wav, wav_hat.float(), commit, args.lambda_t, 1.0, args.lambda_w)
        if judge is not None:
            target = judge.hidden(wav)
            l_d = A.distill_loss(model.rvq.last_semantic, proj, target)
            loss = loss + args.distill * l_d
            parts["distill"] = l_d.detach().item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 100 == 0:
            usage = A.codebook_usage(codes[:, 0], A.CODEBOOK_SIZE)
            _log(run, {"step": step, "loss": loss.detach().item(), **parts, "n_q": n_q, "lr": lr,
                       "cb0_used": round(usage[0], 3), "cb0_ppl": round(usage[1], 1), "time": round(time.time() - t0)})
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            res = eval_codec_quick(model, data, judge, device, n=args.eval_n)
            model.train()
            _log(run, {"step": step, "eval": res, "time": round(time.time() - t0)})
            torch.save({"model": model.state_dict(), "args": vars(args), "step": step,
                        "proj": proj.state_dict() if proj else None}, run / "codec.pt")
    print("done", round(time.time() - t0), "s", flush=True)


@torch.no_grad()
def eval_codec_quick(model: A.Codec, data: Wavs, judge, device, n: int = 32) -> dict:
    """Mel distance / SNR / codebook usage at full bitrate on the first ``n`` held-out clips."""
    idxs = data.val_idx[:n]
    md, snr, all_codes = [], [], []
    for b in range(0, len(idxs), 8):
        wavs = [data.wav(i) for i in idxs[b:b + 8]]
        x, lengths = pad_batch(wavs, model.hop)
        x = x.to(device)
        codes = model.encode(x)
        y = model.decode(codes)
        for j in range(x.shape[0]):
            L = int(lengths[j])
            md.append(mel_distance(x[j:j + 1, :L], y[j:j + 1, :L]))
            snr.append(A.snr_db(x[j, :L], y[j, :L]))
            all_codes.append(codes[j, :, : L // model.hop].cpu())
    cat = torch.cat(all_codes, 1)
    usage = [A.codebook_usage(cat[k], model.codebook_size) for k in range(cat.shape[0])]
    return {"mel_dist": round(sum(md) / len(md), 4), "snr_db": round(sum(snr) / len(snr), 2),
            "used": [round(u[0], 2) for u in usage], "ppl": [round(u[1]) for u in usage]}


@torch.no_grad()
def eval_codec(args):
    """Held-out set: mel distance and the judge's WER on the reconstruction vs on the original, at
    several numbers of codebooks (bitrates). Writes ``<run>/eval_codec.json``."""
    root = _root(args)
    device = _device()
    data = Wavs(root)
    path = root / "runs" / args.run / "codec.pt" if args.run else require_ckpt("audio", "codec.pt")
    model = load_codec(path, device)
    judge = Judge(device)
    idxs = data.val_idx[: args.n] if args.n else data.val_idx
    n_qs = [int(q) for q in args.n_qs.split(",")]
    refs = [data.texts[i] for i in idxs]
    hyp_orig, hyp_rec = [], {q: [] for q in n_qs}
    md = {q: [] for q in n_qs}
    snr = {q: [] for q in n_qs}
    t0 = time.time()
    for b in range(0, len(idxs), 16):
        wavs = [data.wav(i) for i in idxs[b:b + 16]]
        x, lengths = pad_batch(wavs, model.hop)
        x = x.to(device)
        hyp_orig += judge.transcribe(x, lengths.to(device))
        for q in n_qs:
            codes = model.encode(x, q)
            y = model.decode(codes)
            hyp_rec[q] += judge.transcribe(y, lengths.to(device))
            for j in range(x.shape[0]):
                L = int(lengths[j])
                md[q].append(mel_distance(x[j:j + 1, :L], y[j:j + 1, :L]))
                snr[q].append(A.snr_db(x[j, :L], y[j, :L]))
    res = {"n": len(idxs), "wer_original": round(S.word_error_rate(hyp_orig, refs), 4), "by_n_q": {}}
    for q in n_qs:
        res["by_n_q"][q] = {"bitrate_bps": A.bitrate_bps(q), "wer": round(S.word_error_rate(hyp_rec[q], refs), 4),
                            "mel_dist": round(sum(md[q]) / len(md[q]), 4), "snr_db": round(sum(snr[q]) / len(snr[q]), 2)}
    res["examples"] = [{"id": data.ids[i], "ref": refs[j], "asr_original": hyp_orig[j],
                        **{f"asr_n_q{q}": hyp_rec[q][j] for q in n_qs}} for j, i in enumerate(idxs[: args.save_n])]
    res["seconds"] = round(time.time() - t0)
    out = path.parent / "eval_codec.json"
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1))
    print("wrote", out)


# --------------------------------------------------------------------------- #
# tokens: codec codes + forced-aligned monologue stream
# --------------------------------------------------------------------------- #


def get_tokenizer() -> Tokenizer:
    return Tokenizer.from_files(str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES), special_tokens=["<|endoftext|>"])


def encode_words(tok: Tokenizer, text: str) -> list[list[int]]:
    """BPE ids of each word with its leading space (how the word is tokenised inside a sentence)."""
    return [tok.encode(" " + w) for w in text.split()]


def forced_align(lp: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Frame-level alignment ``(T,)`` of one utterance. Uses torchaudio's C++ Viterbi when it is
    available (identical output, 50x faster than the Python loop in ``A.ctc_forced_align``,
    which the tests check against it)."""
    try:
        import torchaudio.functional as AF
        return AF.forced_align(lp[None].cpu(), targets[None].cpu(), blank=0)[0][0]
    except Exception:
        return A.ctc_forced_align(lp.cpu(), targets.cpu())


def align_words(judge: Judge, wav: torch.Tensor, text: str, n_frames: int, hyp: str | None = None
                ) -> tuple[list[list[int]], list[int], str]:
    """Word-start frames at the codec rate for ``wav (1, N)``: ASR log-probs (25 Hz) → forced
    alignment to the characters of ``text`` (or, when ``text`` is None, to the judge's own greedy
    transcript ``hyp``) → first frame of each word → x2 for the 50 Hz codec. Returns the per-word
    BPE ids, the start frames (clamped into ``[0, n_frames)``) and the text that was aligned."""
    lp, ol = judge.log_probs(wav)
    lp = lp[0, : int(ol[0])]
    if text is None:
        text = hyp if hyp is not None else judge.vocab.decode(S.ctc_greedy_decode(lp[None], ol[:1])[0])
    chars = judge.vocab.encode(text)
    if not chars:
        return [], [], ""
    if len(chars) > lp.shape[0]:                 # cannot align more symbols than frames: spread evenly
        starts = [int(i * lp.shape[0] / max(1, len(text.split()))) for i in range(len(text.split()))]
    else:
        path = forced_align(lp, torch.tensor(chars))
        starts = A.word_start_frames(path, judge.vocab.index[" "])
    starts = [min(n_frames - 1, 2 * st) for st in starts]
    return encode_words(TOK, text), starts, text


TOK: Tokenizer | None = None


def tokenize(args):
    """Codec codes for every clip (all codebooks) + the monologue alignment, from the judge."""
    global TOK
    root = _root(args)
    device = _device()
    data = Wavs(root)
    path = root / "runs" / args.run / "codec.pt" if args.run else require_ckpt("audio", "codec.pt")
    codec = load_codec(path, device)
    judge = Judge(device)
    TOK = get_tokenizer()
    out = {"codes": [], "word_tokens": [], "word_starts": [], "text_ids": [], "texts": data.texts, "ids": data.ids,
           "codec": str(path), "n_q": codec.n_q, "hop": codec.hop}
    t0 = time.time()
    for i in range(len(data)):
        w = data.wav(i, device)[None]
        codes = codec.encode(w)[0]
        n = codes.shape[1]
        wt, ws, _ = align_words(judge, w, data.texts[i], n)
        out["codes"].append(codes.to(torch.int16).cpu())
        out["word_tokens"].append(wt)
        out["word_starts"].append(ws)
        out["text_ids"].append(TOK.encode(" " + data.texts[i]))
        if i % 1000 == 0:
            print(f"{i}/{len(data)}  {time.time() - t0:.0f}s", flush=True)
    torch.save(out, root / args.tokens)
    frames = sum(c.shape[1] for c in out["codes"])
    print(f"saved {len(out['codes'])} clips, {frames} frames ({frames / A.FRAME_RATE / 3600:.1f} h) → {root / args.tokens}")


class Tokens:
    def __init__(self, root: Path, name: str = "tokens.pt"):
        p = require_file(root / name, "codec tokens", "python -m nano_everything.audio.train tokenize --run <codec run>")
        d = torch.load(p)
        self.codes, self.word_tokens, self.word_starts = d["codes"], d["word_tokens"], d["word_starts"]
        self.text_ids, self.texts, self.ids, self.n_q = d["text_ids"], d["texts"], d["ids"], d["n_q"]
        idx = list(range(len(self.codes)))
        self.train_idx = [i for i in idx if i % VAL_EVERY != 0]
        self.val_idx = [i for i in idx if i % VAL_EVERY == 0]

    def tts_item(self, i: int, text_mode: str = "chars", n_q: int | None = None, null: bool = False,
                 shuffle: random.Random | None = None) -> dict:
        """TTS sequence of clip ``i``; ``n_q`` keeps only the first codebooks (``1`` = the
        semantic stage of a two-stage TTS); ``null`` replaces the text by the null condition
        (text dropout for classifier-free guidance); ``shuffle`` permutes the prefix tokens
        (the handout's shuffle diagnostic: a model that reads its prefix must get worse)."""
        n_q = n_q or self.n_q
        if null:
            ids = [A.TEXT_NULL]
        else:
            ids = A.chars_to_text_ids(self.texts[i]) if text_mode == "chars" else list(self.text_ids[i])
        if shuffle is not None:
            shuffle.shuffle(ids)
        return A.build_tts_sequence(ids, self.codes[i][:n_q].long(), n_q)

    def slm_item(self, i: int, text_lead: int, monologue: bool, shuffle: random.Random | None = None) -> dict:
        """Speech-LM sequence of clip ``i``; ``shuffle`` permutes the words of the monologue
        (keeping their start frames), the speech-LM form of the shuffle diagnostic."""
        codes = self.codes[i].long()
        words = list(self.word_tokens[i])
        if shuffle is not None:
            shuffle.shuffle(words)
        stream = A.monologue_stream(words, self.word_starts[i], codes.shape[1])
        return A.build_slm_sequence(stream, codes, text_lead, monologue, self.n_q)

    def batches(self, idxs: list[int], batch: int, rng: random.Random) -> list[list[int]]:
        """Shuffle, sort in chunks by length, cut into batches of ``batch`` clips (less padding)."""
        idxs = idxs[:]
        rng.shuffle(idxs)
        out = []
        for c in range(0, len(idxs), 512):
            part = sorted(idxs[c:c + 512], key=lambda i: self.codes[i].shape[1])
            out += [part[j:j + batch] for j in range(0, len(part), batch)]
        rng.shuffle(out)
        return out


# --------------------------------------------------------------------------- #
# audio LMs: TTS and the speech LM
# --------------------------------------------------------------------------- #


def build_lm(a, text_vocab: int = A.TEXT_VOCAB) -> A.AudioLM:
    cfg = A.AudioLMConfig(d_model=a.d_model, num_layers=a.layers, num_heads=a.heads, d_ff=a.d_ff, n_q=a.n_q,
                          context_length=a.context, text_vocab=text_vocab)
    return A.AudioLM(cfg)


def load_lm(path: Path, device) -> tuple[A.AudioLM, argparse.Namespace]:
    ck = torch.load(path, map_location=device)
    a = argparse.Namespace(**ck["args"])
    # the text vocabulary is read from the weights: speech LMs trained before the character
    # tokens were appended have 10003 rows, TTS checkpoints 10031
    model = build_lm(a, text_vocab=ck["model"]["text_emb.weight"].shape[0]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), a


def _train_lm(args, kind: str):
    _seed(args.seed)
    root = _root(args)
    run = root / "runs" / args.run
    run.mkdir(parents=True, exist_ok=True)
    device = _device()
    data = Tokens(root, args.tokens)
    args.n_q = 1 if getattr(args, "stage", 0) == 1 else data.n_q
    model = build_lm(args).to(device)
    if args.init_base:
        base = require_ckpt("base", "tinystories.pt")
        model.load_base_lm(torch.load(base, map_location=device)["model"])
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)
    rng = random.Random(args.seed)
    monologue = not getattr(args, "no_monologue", False)
    p_drop = getattr(args, "text_dropout", 0.0)
    if kind == "tts":
        def item(i, train=False):
            return data.tts_item(i, args.text_mode, args.n_q, null=train and rng.random() < p_drop)
    else:
        def item(i, train=False):
            return data.slm_item(i, args.text_lead, monologue)
    print(f"{kind}: {n_params / 1e6:.1f}M params, init_base={args.init_base}, n_q={args.n_q}, "
          + (f"text_lead={args.text_lead} monologue={monologue}" if kind == "slm"
             else f"text_mode={args.text_mode} text_dropout={p_drop}"), flush=True)
    cb_w = None
    if getattr(args, "cb0_weight", 1.0) != 1.0:
        cb_w = torch.ones(data.n_q, device=device)
        cb_w[0] = args.cb0_weight
    t0, step, best = time.time(), 0, float("inf")
    model.train()
    while step < args.steps:
        for idxs in data.batches(data.train_idx, args.batch, rng):
            step += 1
            if step > args.steps:
                break
            lr = lr_cosine_schedule(step, args.lr, args.lr * 0.1, args.warmup, args.steps)
            for g in opt.param_groups:
                g["lr"] = lr
            b = {k: v.to(device) for k, v in A.collate_streams([item(i, True) for i in idxs]).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                tl, al = model(b["text"], b["audio"])
            lt, la = A.stream_loss(tl.float(), al.float(), b["text"], b["audio"], b["text_mask"], b["audio_mask"], cb_w)
            loss = la + args.text_weight * lt
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 100 == 0:
                _log(run, {"step": step, "loss": round(loss.detach().item(), 4), "audio": round(la.detach().item(), 4),
                           "text": round(lt.detach().item(), 4), "lr": lr, "tokens": int(b["text"].numel()),
                           "time": round(time.time() - t0)})
            if step % args.eval_every == 0 or step == args.steps:
                model.eval()
                res = eval_lm_loss(model, data, item, device, args.batch)
                model.train()
                _log(run, {"step": step, "eval": res, "time": round(time.time() - t0)})
                ck = {"model": model.state_dict(), "args": vars(args), "step": step, "kind": kind, "val": res}
                torch.save(ck, run / f"{kind}.pt")
                if res["audio"] < best:
                    best = res["audio"]
                    torch.save(ck, run / f"{kind}_best.pt")
    print("done", round(time.time() - t0), "s", flush=True)


@torch.no_grad()
def eval_lm_loss(model, data: Tokens, item, device, batch: int, n: int = 128) -> dict:
    """Held-out next-token losses: audio (all codebooks), per codebook, and text."""
    idxs = data.val_idx[:n]
    n_q = model.cfg.n_q
    tot_a, tot_t, per_cb, n_a, n_t = 0.0, 0.0, torch.zeros(n_q), 0, 0
    for j in range(0, len(idxs), batch):
        b = {k: v.to(device) for k, v in A.collate_streams([item(i) for i in idxs[j:j + batch]]).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            tl, al = model(b["text"], b["audio"])
        tl, al = tl.float(), al.float()
        at = b["audio"][:, :, 1:]
        ce = torch.nn.functional.cross_entropy(al[:, :, :-1].reshape(-1, al.shape[-1]), at.reshape(-1),
                                               reduction="none").view(at.shape)
        m = b["audio_mask"][:, None].expand_as(ce).float()
        per_cb += (ce * m).sum((0, 2)).cpu()
        n_a += int(b["audio_mask"].sum())
        tot_a += float((ce * m).sum())
        if b["text_mask"].any():
            tt = b["text"][:, 1:]
            ce_t = torch.nn.functional.cross_entropy(tl[:, :-1].reshape(-1, tl.shape[-1]), tt.reshape(-1),
                                                     reduction="none").view(tt.shape)
            tot_t += float((ce_t * b["text_mask"]).sum())
            n_t += int(b["text_mask"].sum())
    return {"audio": round(tot_a / max(1, n_a * n_q), 4), "per_codebook": [round(float(x) / max(1, n_a), 3) for x in per_cb],
            "text": round(tot_t / n_t, 4) if n_t else None}


def tts_text_ids(text: str, margs) -> list[int]:
    """The TTS prefix for ``text`` in the mode the checkpoint was trained with."""
    if getattr(margs, "text_mode", "bpe") == "chars":          # runs before --text-mode existed were BPE
        return A.chars_to_text_ids(text)
    return TOK.encode(" " + text)


def is_monologue_tts(margs) -> bool:
    """A speech-LM checkpoint used as TTS by forcing its monologue (Moshi's TTS mode)."""
    return getattr(margs, "cmd", "") == "train-slm"


def synthesize(model, margs, text: str, max_frames: int, temperature: float, top_k: int, g, device,
               trace=None, guidance: float = 1.0, stage2=None) -> tuple[torch.Tensor, bool, torch.Tensor | None]:
    """Text → codes with whichever model was given: a prefix TTS (``tts_generate``, with
    classifier-free ``guidance``), a semantic-only stage-1 TTS followed by ``stage2 = (model,
    args)`` filling the acoustic codebooks, or a speech LM with forced monologue. Returns
    ``(codes, stopped, text_stream | None)``."""
    if is_monologue_tts(margs):
        words = encode_words(TOK, text)
        stream, codes = A.tts_forced_monologue(model, words, margs.text_lead, max_frames, temperature=temperature,
                                               top_k=top_k, generator=g, device=device, trace=trace)
        return codes, codes.shape[-1] < max_frames, stream
    codes, stopped = A.tts_generate(model, tts_text_ids(text, margs), max_frames=max_frames, temperature=temperature,
                                    top_k=top_k, generator=g, device=device, trace=trace, guidance=guidance)
    if model.cfg.n_q == 1:
        if stage2 is None:
            raise SystemExit("this is a stage-1 (semantic) TTS checkpoint: pass the codec-only speech LM as stage 2")
        m2, a2 = stage2
        codes = A.fill_acoustic(m2, codes[0, 0], a2.text_lead, temperature=temperature, top_k=top_k, generator=g,
                                device=device)
    return codes, stopped, None


def train_tts(args):
    _train_lm(args, "tts")


def train_slm(args):
    _train_lm(args, "slm")


def _lm_ckpt(root: Path, run: str | None, kind: str) -> Path:
    """Best (else last) checkpoint of a run; for ``kind="tts"`` a speech-LM run is accepted too
    (TTS through the forced monologue). Default: the released ``data/audio/ckpt/<kind>.pt``."""
    if run:
        kinds = (kind, "slm") if kind == "tts" else (kind,)
        for k in kinds:
            for name in (f"{k}_best.pt", f"{k}.pt"):
                if (root / "runs" / run / name).exists():
                    return root / "runs" / run / name
        raise SystemExit(f"no {kind} checkpoint in run {run!r} under {root / 'runs' / run}\n"
                         f"  train one: python -m nano_everything.audio.train train-{kind} --run {run}")
    return require_ckpt("audio", f"{kind}.pt")


def _codec_ckpt(root: Path, run: str | None) -> Path:
    if run:
        return require_file(root / "runs" / run / "codec.pt", f"codec checkpoint of run {run!r}",
                            f"python -m nano_everything.audio.train train-codec --run {run}")
    return require_ckpt("audio", "codec.pt")


@torch.no_grad()
def eval_tts(args):
    """Held-out sentences → TTS → codec decode → judge. WER against the sentence, next to the
    judge's WER on the real recording and on its codec round trip."""
    import soundfile as sf
    global TOK
    _seed(args.seed)
    root = _root(args)
    device = _device()
    data = Wavs(root)
    TOK = get_tokenizer()
    codec = load_codec(_codec_ckpt(root, args.codec_run), device)
    model, margs = load_lm(_lm_ckpt(root, args.run, "tts"), device)
    stage2 = load_lm(_lm_ckpt(root, args.stage2_run, "slm"), device) if args.stage2_run else None
    judge = Judge(device)
    g = torch.Generator(device=device).manual_seed(args.seed)
    idxs = data.val_idx[: args.n]
    tag = f"_g{args.guidance:g}" if args.guidance != 1.0 else ""
    out_dir = (root / "runs" / args.run if args.run else root / "eval") / f"tts_samples{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    refs, hyp_tts, hyp_orig, hyp_rt, rows = [], [], [], [], []
    n_stopped, gen_sec, ref_sec = 0, 0.0, 0.0
    t0 = time.time()
    for j, i in enumerate(idxs):
        text = data.texts[i]
        codes, stopped, _ = synthesize(model, margs, text, args.max_frames, args.temperature, args.top_k, g, device,
                                       guidance=args.guidance, stage2=stage2)
        wav = codec.decode(codes.to(device)).clamp(-1, 1)
        hyp = judge.transcribe(wav)[0]
        orig = data.wav(i, device)[None]
        x, lengths = pad_batch([orig[0]], codec.hop)
        rt = codec.decode(codec.encode(x.to(device)))
        h_orig = judge.transcribe(orig)[0]
        h_rt = judge.transcribe(rt, lengths.to(device))[0]
        refs.append(text)
        hyp_tts.append(hyp)
        hyp_orig.append(h_orig)
        hyp_rt.append(h_rt)
        n_stopped += int(stopped)
        gen_sec += wav.shape[-1] / A.SR
        ref_sec += orig.shape[-1] / A.SR
        rows.append({"id": data.ids[i], "text": text, "asr_tts": hyp, "asr_codec_roundtrip": h_rt, "asr_original": h_orig,
                     "frames": int(codes.shape[-1]), "stopped": stopped})
        if j < args.save_n:
            sf.write(out_dir / f"tts_{j}.wav", wav[0].cpu().numpy(), A.SR)
        print(f"[{j}] {text}\n    tts: {hyp}", flush=True)
    res = {"n": len(idxs), "wer_tts": round(S.word_error_rate(hyp_tts, refs), 4),
           "wer_codec_roundtrip": round(S.word_error_rate(hyp_rt, refs), 4),
           "wer_original": round(S.word_error_rate(hyp_orig, refs), 4),
           "stopped_frac": round(n_stopped / len(idxs), 3), "mean_gen_seconds": round(gen_sec / len(idxs), 2),
           "mean_ref_seconds": round(ref_sec / len(idxs), 2), "temperature": args.temperature, "top_k": args.top_k,
           "guidance": args.guidance, "stage2_run": args.stage2_run,
           "seconds": round(time.time() - t0), "lm_args": vars(margs)}
    with open(out_dir.parent / f"eval_tts{tag}.json", "w") as f:
        json.dump({"summary": res, "rows": rows}, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "lm_args"}, indent=1))


@torch.no_grad()
def eval_lm(args):
    """Held-out next-token losses of a TTS or speech-LM checkpoint, and the *shuffle
    diagnostic*: the same losses with the text condition destroyed (prefix tokens permuted for
    a TTS, monologue words permuted for a speech LM). A model that uses its text gets worse;
    a model that learned an unconditional speech LM does not move. Writes ``<run>/eval_lm.json``."""
    root = _root(args)
    device = _device()
    data = Tokens(root, args.tokens)
    model, margs = load_lm(_lm_ckpt(root, args.run, args.kind), device)
    kind = getattr(margs, "cmd", f"train-{args.kind}")
    monologue = not getattr(margs, "no_monologue", False)

    def item(i, shuffle=None):
        if kind == "train-tts":
            return data.tts_item(i, getattr(margs, "text_mode", "bpe"), model.cfg.n_q, shuffle=shuffle)
        return data.slm_item(i, margs.text_lead, monologue, shuffle=shuffle)

    res = {"run": args.run, "kind": kind, "n": args.n, "plain": eval_lm_loss(model, data, item, device, 16, args.n)}
    if args.shuffle_text:
        rng = random.Random(args.seed)
        res["shuffled_text"] = eval_lm_loss(model, data, lambda i: item(i, rng), device, 16, args.n)
        res["delta_audio"] = round(res["shuffled_text"]["audio"] - res["plain"]["audio"], 4)
        res["delta_codebook0"] = round(res["shuffled_text"]["per_codebook"][0] - res["plain"]["per_codebook"][0], 4)
    out = root / "runs" / args.run / "eval_lm.json" if args.run else root / "eval_lm.json"
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


@torch.no_grad()
def mi_cb0(args):
    """Mutual information (bits) between codebook 0 and the character being spoken, the number
    §8 of the handout uses to compare the semantic codebook of the Mimi-style codec with the
    plain RVQ's first codebook. For each clip the recogniser's posteriors are forced-aligned
    to the transcript; every 25 Hz frame takes the most recent emitted character (frames before
    the first emission are dropped), the labels are repeated to the 50 Hz codec rate, and
    ``I(cb0; char) = Σ p(c, x) log2 p(c, x) / (p(c) p(x))`` is the plug-in estimate over all
    frames. The same estimate with the codes permuted across frames is reported as the bias
    floor of the estimator (it would be 0 with infinite data). Writes ``<run>/mi_cb0.json``."""
    root = _root(args)
    device = _device()
    data = Wavs(root)
    path = root / "runs" / args.run / "codec.pt" if args.run else require_ckpt("audio", "codec.pt")
    codec = load_codec(path, device)
    judge = Judge(device)
    idxs = (data.train_idx if args.split == "train" else data.val_idx)[: args.n]
    n_sym = len(judge.vocab)
    codes_all, chars_all = [], []
    t0 = time.time()
    for j, i in enumerate(idxs):
        w = data.wav(i, device)[None]
        cb0 = codec.encode(w, 1)[0, 0].cpu()                                   # (T,) semantic / first codebook
        lp, ol = judge.log_probs(w)
        lp = lp[0, : int(ol[0])]
        chars = judge.vocab.encode(data.texts[i])
        if not chars or len(chars) > lp.shape[0]:
            continue
        path_25 = forced_align(lp, torch.tensor(chars))                       # (T',) blank or character
        lab = torch.full_like(path_25, -1)
        cur = -1
        for t, c in enumerate(path_25.tolist()):                               # forward-fill the last emission
            if c != 0:
                cur = c
            lab[t] = cur
        lab = lab.repeat_interleave(2)[: cb0.shape[0]]                         # 25 Hz → 50 Hz
        cb0 = cb0[: lab.shape[0]]
        keep = lab >= 0
        codes_all.append(cb0[keep])
        chars_all.append(lab[keep])
        if j % 200 == 0:
            print(f"{j}/{len(idxs)}  {time.time() - t0:.0f}s", flush=True)
    codes_cat, chars_cat = torch.cat(codes_all), torch.cat(chars_all)

    def mi_bits(c: torch.Tensor, x: torch.Tensor) -> float:
        joint = torch.zeros(codec.codebook_size, n_sym, dtype=torch.float64)
        joint.index_put_((c, x), torch.ones(c.shape[0], dtype=torch.float64), accumulate=True)
        p = joint / joint.sum()
        pc, px = p.sum(1, keepdim=True), p.sum(0, keepdim=True)
        nz = p > 0
        return float((p[nz] * torch.log2(p[nz] / (pc * px)[nz])).sum())

    def h_bits(x: torch.Tensor, n: int) -> float:
        p = torch.bincount(x, minlength=n).double()
        p = p[p > 0] / p.sum()
        return float(-(p * torch.log2(p)).sum())

    g = torch.Generator().manual_seed(args.seed)
    perm = codes_cat[torch.randperm(codes_cat.shape[0], generator=g)]
    res = {"run": args.run, "split": args.split, "clips": len(codes_all), "frames": int(codes_cat.shape[0]),
           "mi_bits": round(mi_bits(codes_cat, chars_cat), 3), "mi_bits_shuffled_codes": round(mi_bits(perm, chars_cat), 3),
           "h_cb0_bits": round(h_bits(codes_cat, codec.codebook_size), 3), "h_char_bits": round(h_bits(chars_cat, n_sym), 3),
           "seconds": round(time.time() - t0)}
    out = path.parent / "mi_cb0.json"
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    print("wrote", out)


def valid_word_rate(hyps: list[str], vocab: set[str]) -> float:
    words = [w for h in hyps for w in h.split()]
    return sum(w in vocab for w in words) / max(1, len(words))


class BigramLM:
    """Add-k smoothed word bigram model of the training transcripts: a cheap, in-domain
    "does this transcript read like English" score (negative log-likelihood per word, lower is
    better). Real LJSpeech sentences score about 5 nats/word; word salad from the recogniser
    on noise scores above 8."""

    def __init__(self, texts: list[str], k: float = 0.1):
        from collections import Counter
        self.uni, self.bi, self.k = Counter(), Counter(), k
        for t in texts:
            words = ["<s>"] + t.split() + ["</s>"]
            self.uni.update(words)
            self.bi.update(zip(words[:-1], words[1:]))
        self.v = len(self.uni) + 1

    def nll_per_word(self, hyps: list[str]) -> float:
        tot, n = 0.0, 0
        for h in hyps:
            words = ["<s>"] + h.split() + ["</s>"]
            for a, b in zip(words[:-1], words[1:]):
                tot -= math.log((self.bi[(a, b)] + self.k) / (self.uni[a] + self.k * self.v))
                n += 1
        return tot / max(1, n)


@torch.no_grad()
def eval_slm(args):
    """Speech continuation on held-out clips: 2 s prompt → 3 s continuation, judged by the ASR.
    Compares the monologue model, the codec-only model (``--baseline-run``), random codes and
    the real continuation on: valid-word rate of the transcript, words per second, and (for the
    monologue model) the WER between the transcript and the model's own monologue."""
    import soundfile as sf
    global TOK
    _seed(args.seed)
    root = _root(args)
    device = _device()
    data = Wavs(root)
    TOK = get_tokenizer()
    codec = load_codec(_codec_ckpt(root, args.codec_run), device)
    judge = Judge(device)
    vocab = {w for i in data.train_idx for w in data.texts[i].split()}
    bigram = BigramLM([data.texts[i] for i in data.train_idx])
    systems = {"monologue": load_lm(_lm_ckpt(root, args.run, "slm"), device)}
    if args.baseline_run:
        systems["codec_only"] = load_lm(_lm_ckpt(root, args.baseline_run, "slm"), device)
    g = torch.Generator(device=device).manual_seed(args.seed)
    idxs = data.val_idx[: args.n]
    out_dir = (root / "runs" / args.run) / "slm_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    p_frames, c_frames = int(args.prompt_seconds * A.FRAME_RATE), int(args.seconds * A.FRAME_RATE)
    hyps = {k: [] for k in list(systems) + ["random", "real"]}
    monologues, rows = [], []
    t0 = time.time()
    for j, i in enumerate(idxs):
        wav = data.wav(i, device)[None]
        if wav.shape[-1] < (p_frames + c_frames) * codec.hop:
            continue
        prompt = wav[:, : p_frames * codec.hop]
        codes = codec.encode(prompt)[0]                                            # (K, P)
        wt, ws, heard = align_words(judge, prompt, None, p_frames)                 # the judge's own transcript
        stream = A.monologue_stream(wt, ws, p_frames)
        row = {"id": data.ids[i], "prompt_heard": heard, "truth": data.texts[i]}
        for name, (model, margs) in systems.items():
            text_out, out_codes = A.slm_continue(model, stream, codes, c_frames, margs.text_lead,
                                                 monologue=(name == "monologue"), temperature=args.temperature,
                                                 top_k=args.top_k, generator=g, device=device)
            full = codec.decode(out_codes.to(device)).clamp(-1, 1)
            cont = full[:, p_frames * codec.hop:]
            hyp = judge.transcribe(cont)[0]
            hyps[name].append(hyp)
            row[f"asr_{name}"] = hyp
            if name == "monologue":
                mono = TOK.decode([int(t) for t in text_out[p_frames:] if int(t) < A.TEXT_VOCAB_BASE]).strip()
                monologues.append(mono)
                row["monologue"] = mono
            if j < args.save_n:
                sf.write(out_dir / f"{name}_{j}.wav", full[0].cpu().numpy(), A.SR)
        rand = torch.randint(0, A.CODEBOOK_SIZE, (1, codec.n_q, c_frames), device=device, generator=g)
        hyps["random"].append(judge.transcribe(codec.decode(rand).clamp(-1, 1))[0])
        real = wav[:, p_frames * codec.hop:(p_frames + c_frames) * codec.hop]
        hyps["real"].append(judge.transcribe(real)[0])
        row["asr_real"] = hyps["real"][-1]
        rows.append(row)
        if j < args.save_n:
            sf.write(out_dir / f"prompt_{j}.wav", prompt[0].cpu().numpy(), A.SR)
            sf.write(out_dir / f"real_{j}.wav", wav[0, : (p_frames + c_frames) * codec.hop].cpu().numpy(), A.SR)
        print(f"[{j}] heard: {heard}\n    mono: {row.get('monologue')}\n    asr : {row.get('asr_monologue')}", flush=True)
    n = len(rows)
    res = {"n": n, "prompt_seconds": args.prompt_seconds, "seconds": args.seconds, "systems": {}}
    for name, hs in hyps.items():
        res["systems"][name] = {"valid_word_rate": round(valid_word_rate(hs, vocab), 3),
                                "bigram_nll_per_word": round(bigram.nll_per_word(hs), 2),
                                "words_per_second": round(sum(len(h.split()) for h in hs) / max(1, n) / args.seconds, 2)}
    res["systems"]["monologue"]["wer_vs_monologue"] = round(S.word_error_rate(hyps["monologue"], monologues), 4)
    res["systems"]["monologue"]["monologue_words_per_second"] = round(
        sum(len(m.split()) for m in monologues) / max(1, n) / args.seconds, 2)
    res["elapsed"] = round(time.time() - t0)
    with open(out_dir.parent / "eval_slm.json", "w") as f:
        json.dump({"summary": res, "rows": rows}, f, indent=1)
    print(json.dumps(res, indent=1))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


class _Fmt(argparse.ArgumentDefaultsHelpFormatter):
    pass


def main():
    fmt = _Fmt
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", default=None, help="data directory (default: $NANO_DATA/audio)")
    common.add_argument("--seed", type=int, default=0, help="seed for torch / numpy / random")

    p = sub.add_parser("prepare", parents=[common], formatter_class=fmt, help="resample LJSpeech to 16 kHz int16")
    p.add_argument("--ljspeech", default=None, help="LJSpeech-1.1 directory (default: $NANO_DATA/speech/LJSpeech-1.1)")

    c = sub.add_parser("train-codec", parents=[common], formatter_class=fmt, help="train the neural codec")
    c.add_argument("--run", required=True, help="run name under <data>/runs/")
    c.add_argument("--steps", type=int, default=60000, help="optimiser steps")
    c.add_argument("--batch", type=int, default=32, help="crops per step")
    c.add_argument("--crop-seconds", type=float, default=2.0, help="length of each training crop")
    c.add_argument("--lr", type=float, default=3e-4, help="peak learning rate (cosine to 5%%)")
    c.add_argument("--wd", type=float, default=0.0, help="weight decay")
    c.add_argument("--warmup", type=int, default=1000, help="warmup steps")
    c.add_argument("--channels", type=int, default=32, help="encoder base channels C (32 → 512 at the bottleneck)")
    c.add_argument("--latent-dim", type=int, default=128, help="codebook dimension")
    c.add_argument("--n-q", type=int, default=A.N_Q, help="number of codebooks")
    c.add_argument("--split", type=int, default=0, help="1: Mimi split RVQ (semantic VQ + acoustic RVQ)")
    c.add_argument("--distill", type=float, default=0.0, help="weight of the semantic distillation loss (0 = off)")
    c.add_argument("--dead-threshold", type=float, default=1.0, help="EMA cluster size below which a code is reset")
    c.add_argument("--lambda-t", type=float, default=0.1, help="weight of the time-domain L1")
    c.add_argument("--lambda-w", type=float, default=1.0, help="weight of the commitment loss")
    c.add_argument("--compile", type=int, default=1, help="torch.compile the encoder and decoder (1.5x faster steps)")
    c.add_argument("--eval-every", type=int, default=2000, help="quick held-out eval + checkpoint interval")
    c.add_argument("--eval-n", type=int, default=32, help="held-out clips in the quick eval")

    e = sub.add_parser("eval-codec", parents=[common], formatter_class=fmt, help="held-out mel distance and WER per bitrate")
    e.add_argument("--run", default=None, help="run name (default: the released data/audio/ckpt/codec.pt)")
    e.add_argument("--n", type=int, default=0, help="number of held-out clips (0 = all 504)")
    e.add_argument("--n-qs", default="2,4,8", help="comma-separated numbers of codebooks to evaluate")
    e.add_argument("--save-n", type=int, default=12, help="example transcripts to keep in the json")

    tk = sub.add_parser("tokenize", parents=[common], formatter_class=fmt, help="codec codes + forced-aligned monologue for every clip")
    tk.add_argument("--run", default=None, help="codec run name (default: the released codec.pt)")
    tk.add_argument("--tokens", default="tokens.pt", help="output file name under <data>/")

    lm = argparse.ArgumentParser(add_help=False)
    lm.add_argument("--run", required=True, help="run name under <data>/runs/")
    lm.add_argument("--steps", type=int, default=30000, help="optimiser steps")
    lm.add_argument("--batch", type=int, default=16, help="clips per step")
    lm.add_argument("--lr", type=float, default=3e-4, help="peak learning rate (cosine to 10%%)")
    lm.add_argument("--wd", type=float, default=0.1, help="weight decay")
    lm.add_argument("--warmup", type=int, default=500, help="warmup steps")
    lm.add_argument("--d-model", type=int, default=512, help="model width (the base LM's)")
    lm.add_argument("--layers", type=int, default=4, help="Transformer blocks (the base LM's)")
    lm.add_argument("--heads", type=int, default=16, help="attention heads")
    lm.add_argument("--d-ff", type=int, default=1344, help="SwiGLU hidden size")
    lm.add_argument("--context", type=int, default=1024, help="RoPE table length (max steps per sequence)")
    lm.add_argument("--init-base", type=int, default=1, help="1: initialise blocks + text embedding from the base LM")
    lm.add_argument("--text-weight", type=float, default=1.0, help="weight of the text-stream loss")
    lm.add_argument("--eval-every", type=int, default=1000, help="held-out loss + checkpoint interval")
    lm.add_argument("--tokens", default="tokens.pt", help="token file written by `tokenize` (under <data>/)")
    lm.add_argument("--cb0-weight", type=float, default=1.0, help="loss weight of codebook 0 relative to the others")
    t = sub.add_parser("train-tts", parents=[common, lm], formatter_class=fmt, help="train text → codec tokens (LLM-TTS)")
    t.add_argument("--text-mode", default="chars", choices=["chars", "bpe"],
                   help="text prefix units: characters (aligns from 24 h of data) or the 10k BPE (did not, see the handout)")
    t.add_argument("--text-dropout", type=float, default=0.0,
                   help="probability of replacing the text by the null condition (enables classifier-free guidance)")
    t.add_argument("--stage", type=int, default=0, choices=[0, 1],
                   help="0: predict all codebooks; 1: semantic stage of a two-stage TTS (codebook 0 only)")
    sl = sub.add_parser("train-slm", parents=[common, lm], formatter_class=fmt, help="train the speech LM with inner monologue")
    sl.add_argument("--text-lead", type=int, default=10, help="frames the text stream runs ahead of the audio (20 ms each)")
    sl.add_argument("--no-monologue", action="store_true", help="codec-only baseline: no text stream, no text loss")

    et = sub.add_parser("eval-tts", parents=[common], formatter_class=fmt, help="TTS → codec → judge WER on held-out sentences")
    et.add_argument("--run", default=None, help="TTS run (default: released tts.pt)")
    et.add_argument("--codec-run", default=None, help="codec run (default: released codec.pt)")
    et.add_argument("--n", type=int, default=50, help="held-out sentences")
    et.add_argument("--save-n", type=int, default=8, help="wavs to save under the run's tts_samples/")
    et.add_argument("--max-frames", type=int, default=600, help="cap on generated frames (600 = 12 s)")
    et.add_argument("--temperature", type=float, default=0.8, help="sampling temperature")
    et.add_argument("--top-k", type=int, default=50, help="top-k sampling (0 = off)")
    et.add_argument("--guidance", type=float, default=1.0, help="classifier-free guidance scale (1 = off)")
    et.add_argument("--stage2-run", default=None,
                    help="codec-only speech-LM run that fills codebooks 1..K-1 behind a stage-1 (semantic) TTS")

    el = sub.add_parser("eval-lm", parents=[common], formatter_class=fmt,
                        help="held-out losses of a TTS / speech-LM checkpoint, optionally with the text shuffled")
    el.add_argument("--run", required=True, help="TTS or speech-LM run")
    el.add_argument("--kind", default="tts", choices=["tts", "slm"], help="checkpoint kind to look for in the run")
    el.add_argument("--tokens", default="tokens.pt", help="token file the run was trained on (under <data>/)")
    el.add_argument("--n", type=int, default=128, help="held-out clips")
    el.add_argument("--shuffle-text", action="store_true", help="also evaluate with the text condition permuted")

    mi = sub.add_parser("mi-cb0", parents=[common], formatter_class=fmt,
                        help="mutual information between codebook 0 and the aligned character (bits)")
    mi.add_argument("--run", default=None, help="codec run (default: the released codec.pt)")
    mi.add_argument("--n", type=int, default=800, help="clips")
    mi.add_argument("--split", default="train", choices=["train", "val"], help="which clips")

    es = sub.add_parser("eval-slm", parents=[common], formatter_class=fmt, help="speech continuation judged by the ASR")
    es.add_argument("--run", required=True, help="speech-LM run with monologue")
    es.add_argument("--baseline-run", default=None, help="codec-only speech-LM run (trained with --no-monologue)")
    es.add_argument("--codec-run", default=None, help="codec run (default: released codec.pt)")
    es.add_argument("--n", type=int, default=50, help="held-out clips")
    es.add_argument("--save-n", type=int, default=6, help="wavs to save under the run's slm_samples/")
    es.add_argument("--prompt-seconds", type=float, default=2.0, help="length of the speech prompt")
    es.add_argument("--seconds", type=float, default=3.0, help="length of the continuation")
    es.add_argument("--temperature", type=float, default=0.8, help="sampling temperature")
    es.add_argument("--top-k", type=int, default=50, help="top-k sampling (0 = off)")

    args = ap.parse_args()
    {"prepare": prepare, "train-codec": train_codec, "eval-codec": eval_codec, "tokenize": tokenize,
     "train-tts": train_tts, "train-slm": train_slm, "eval-tts": eval_tts, "eval-slm": eval_slm,
     "eval-lm": eval_lm, "mi-cb0": mi_cb0}[args.cmd](args)


if __name__ == "__main__":
    main()
