"""Training / evaluation CLI for the speech tutorial (modules/06_speech/README.md).

    python -m nano_everything.speech.train prepare
    python -m nano_everything.speech.train train-asr --run asr_full --steps 30000
    python -m nano_everything.speech.train eval-asr  --run asr_full [--beam 8 --beam_n 100]
    python -m nano_everything.speech.train train-tts --run tts_full --steps 40000
    python -m nano_everything.speech.train roundtrip --asr_run asr_full --tts_run tts_full --n 50

Play with the trained models. By default these load the released checkpoints
``data/speech/ckpt/asr.pt`` and ``data/speech/ckpt/tts.pt``; ``--asr_run`` / ``--tts_run``
point them at a run you trained yourself instead:

    python -m nano_everything.speech.train transcribe --wav path.wav            # any sample rate
    python -m nano_everything.speech.train say --text "..." --out out.wav       # + out.png (mel)

Features are precomputed once (``prepare``): ASR log-mels at 16 kHz (n_fft 400, hop 160, 80
bins → 100 frames/s) and TTS log-mels at the native 22.05 kHz (n_fft 1024, hop 256, 80 bins).
Everything lands under ``<data>/features`` and ``<data>/runs/<run>``, where ``<data>`` is
``--data`` (default ``data/speech``; see ``nano_everything/core/paths.py`` for the data root).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nano_everything.speech import reference as S
from nano_everything.core.modules import lr_cosine_schedule
from nano_everything.core.paths import data_dir, require_ckpt, require_file, set_threads

# Without a cap torch spawns a thread per core for the small CPU-side ops and a run crawls
# on a shared many-core host; SPEECH_THREADS overrides the default of 8.
set_threads(int(os.environ.get("SPEECH_THREADS", "8")))

ASR_SR, ASR_NFFT, ASR_HOP, N_MELS = 16000, 400, 160, 80
TTS_SR, TTS_NFFT, TTS_HOP = 22050, 1024, 256
VAL_EVERY = 26  # every 26th clip (sorted by id) is held out → 504 clips


def _root(args) -> Path:
    """``--data`` if given, else ``data/speech`` under the data root."""
    return Path(args.data) if args.data else data_dir("speech")


def _play_ckpt(root: Path, run: str | None, kind: str) -> Path:
    """Checkpoint for the play commands: ``<data>/runs/<run>/<kind>.pt`` if a run is named,
    else the released ``data/speech/ckpt/<kind>.pt``. Exits with a hint when missing."""
    if run:
        return require_file(root / "runs" / run / f"{kind}.pt", f"{kind.upper()} checkpoint of run {run!r}",
                            f"python -m nano_everything.speech.train train-{kind} --run {run}")
    return require_ckpt("speech", f"{kind}.pt")


def _resolve_wav(spec: str, root: Path) -> Path:
    """A path to any audio file, or a bare LJSpeech clip id such as ``LJ001-0053``."""
    p = Path(spec)
    if p.exists():
        return p
    if spec.startswith("LJ") and "/" not in spec:
        cand = root / "LJSpeech-1.1" / "wavs" / (spec if spec.endswith(".wav") else spec + ".wav")
        return require_file(cand, f"LJSpeech clip {spec}", "python -m nano_everything.speech.train prepare  (downloads nothing: "
                            f"extract LJSpeech-1.1 under {root} first)")
    raise SystemExit(f"audio file not found: {spec}  (give a path, or an LJSpeech id like LJ001-0053)")


def _playback_hint(path: Path) -> str:
    return (f"play it : aplay {path}   (Linux)  |  afplay {path}   (macOS)  |  open/download the file otherwise")


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #


def read_metadata(root: Path) -> list[tuple[str, str]]:
    rows = []
    with open(root / "LJSpeech-1.1" / "metadata.csv", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) >= 3 and parts[2].strip():
                rows.append((parts[0], parts[2]))
    rows.sort()
    return rows


def split(rows):
    train = [r for i, r in enumerate(rows) if i % VAL_EVERY != 0]
    val = [r for i, r in enumerate(rows) if i % VAL_EVERY == 0]
    return train, val


def prepare(args):
    import soundfile as sf
    root = _root(args)
    out = root / "features"
    out.mkdir(parents=True, exist_ok=True)
    rows = read_metadata(root)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    asr_feats, tts_feats, texts, ids = [], [], [], []
    t0 = time.time()
    for i, (cid, text) in enumerate(rows):
        wav, sr = sf.read(root / "LJSpeech-1.1" / "wavs" / f"{cid}.wav", dtype="float32")
        assert sr == TTS_SR
        w = torch.from_numpy(wav)[None].to(dev)
        tts = S.log_mel_spectrogram(w, TTS_SR, TTS_NFFT, TTS_HOP, N_MELS)[0].T      # (T, 80)
        w16 = S.resample(w, TTS_SR, ASR_SR)
        asr = S.log_mel_spectrogram(w16, ASR_SR, ASR_NFFT, ASR_HOP, N_MELS)[0].T    # (T, 80)
        asr_feats.append(asr.half().cpu())
        tts_feats.append(tts.half().cpu())
        texts.append(S.normalize_text(text))
        ids.append(cid)
        if i % 1000 == 0:
            print(f"{i}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    for name, feats in (("asr", asr_feats), ("tts", tts_feats)):
        cat = torch.cat(feats).float()
        stats = {"mean": cat.mean(0).tolist(), "std": cat.std(0).tolist()}
        torch.save({"feats": feats, "texts": texts, "ids": ids, "stats": stats}, out / f"{name}.pt")
        print(name, "frames", cat.shape[0], "saved")


class Data:
    def __init__(self, root: Path, kind: str, vocab: S.CharVocab):
        d = torch.load(root / "features" / f"{kind}.pt")
        self.feats, self.texts, self.ids = d["feats"], d["texts"], d["ids"]
        self.stats = d["stats"]  # per-mel-bin mean/std of the training features; saved into checkpoints
        self.mean = torch.tensor(d["stats"]["mean"])
        self.std = torch.tensor(d["stats"]["std"]).clamp_min(1e-3)
        self.vocab = vocab
        idx = list(range(len(self.feats)))
        self.train_idx = [i for i in idx if i % VAL_EVERY != 0]
        self.val_idx = [i for i in idx if i % VAL_EVERY == 0]

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mean) / self.std

    def denorm(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std.to(x.device) + self.mean.to(x.device)

    def batch(self, idxs: list[int], device):
        feats = [self.feats[i] for i in idxs]
        lengths = torch.tensor([f.shape[0] for f in feats])
        mels = torch.zeros(len(feats), int(lengths.max()), N_MELS, dtype=torch.float16)
        for j, f in enumerate(feats):
            mels[j, : f.shape[0]] = f
        mels = (mels.to(device).float() - self.mean.to(device)) / self.std.to(device)  # normalise on the GPU
        toks = [torch.tensor(self.vocab.encode(self.texts[i])) for i in idxs]
        tl = torch.tensor([len(t) for t in toks])
        text = torch.zeros(len(toks), int(tl.max()), dtype=torch.long)
        for j, t in enumerate(toks):
            text[j, : len(t)] = t
        return mels, lengths.to(device), text.to(device), tl.to(device)

    def bucket_batches(self, idxs: list[int], max_frames: int, rng: random.Random):
        """Shuffle, sort within large chunks by length, cut into batches with ≤ max_frames padded frames."""
        idxs = idxs[:]
        rng.shuffle(idxs)
        chunk = 1024
        batches = []
        for c in range(0, len(idxs), chunk):
            part = sorted(idxs[c:c + chunk], key=lambda i: self.feats[i].shape[0])
            cur, cur_max = [], 0
            for i in part:
                L = self.feats[i].shape[0]
                if cur and max(cur_max, L) * (len(cur) + 1) > max_frames:
                    batches.append(cur)
                    cur, cur_max = [], 0
                cur.append(i)
                cur_max = max(cur_max, L)
            if cur:
                batches.append(cur)
        rng.shuffle(batches)
        return batches


# --------------------------------------------------------------------------- #
# ASR
# --------------------------------------------------------------------------- #


def build_asr(args, vocab_size: int) -> S.ASRModel:
    return S.ASRModel(N_MELS, vocab_size, d_model=args.d_model, num_layers=args.layers, num_heads=args.heads,
                      d_ff=args.d_ff, dropout=args.dropout)


@torch.no_grad()
def asr_transcribe(model, data: Data, idxs: list[int], device, batch=32):
    model.eval()
    hyps = []
    for b in range(0, len(idxs), batch):
        mels, lengths, _, _ = data.batch(idxs[b:b + batch], device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lp, out_len = model(mels, lengths)
        for seq in S.ctc_greedy_decode(lp.float(), out_len):
            hyps.append(data.vocab.decode(seq))
    return hyps


def train_asr(args):
    root = _root(args)
    run = root / "runs" / args.run
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    vocab = S.CharVocab()
    data = Data(root, "asr", vocab)
    model = build_asr(args, len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ASR params {n_params / 1e6:.1f}M  train {len(data.train_idx)} val {len(data.val_idx)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.wd, fused=device.type == "cuda")
    log = open(run / "log.jsonl", "a")
    step, t0 = 0, time.time()
    batches = []
    while step < args.steps:
        if not batches:
            batches = data.bucket_batches(data.train_idx, args.max_frames, rng)
        idxs = batches.pop()
        lr = lr_cosine_schedule(step, args.lr, args.lr * 0.05, args.warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        mels, lengths, text, tl = data.batch(idxs, device)
        if args.specaug:
            mels = S.spec_augment(mels, lengths)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lp, out_len = model(mels, lengths)
        loss = F.ctc_loss(lp.transpose(0, 1), text, out_len, tl, blank=0, reduction="mean", zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            rec = {"step": step, "loss": loss.item(), "lr": lr, "gnorm": float(gn), "bsz": len(idxs),
                   "elapsed": time.time() - t0}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            sub = data.val_idx[:: max(1, len(data.val_idx) // 100)]
            hyps = asr_transcribe(model, data, sub, device)
            wer = S.word_error_rate(hyps, [data.texts[i] for i in sub])
            rec = {"step": step, "val_wer_greedy_100": wer, "example_hyp": hyps[0], "example_ref": data.texts[sub[0]]}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
            torch.save({"model": model.state_dict(), "args": vars(args), "step": step, "stats": data.stats}, run / "asr.pt")
    print("done", time.time() - t0, flush=True)


def load_asr(path: Path, device):
    ck = torch.load(path, map_location=device)
    a = argparse.Namespace(**ck["args"])
    model = build_asr(a, len(S.CharVocab())).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


class Norm:
    """Feature normalisation from the stats stored in a checkpoint (falls back to the feature file)."""

    def __init__(self, path: Path, root: Path, kind: str, device):
        ck = torch.load(path, map_location="cpu")
        stats = ck.get("stats") or torch.load(root / "features" / f"{kind}.pt")["stats"]
        self.mean = torch.tensor(stats["mean"], device=device)
        self.std = torch.tensor(stats["std"], device=device).clamp_min(1e-3)

    def norm(self, x):
        return (x.float() - self.mean) / self.std

    def denorm(self, x):
        return x * self.std + self.mean


def load_wav(path: str, target_sr: int, device) -> torch.Tensor:
    """Any WAV/FLAC/OGG at any sample rate → mono ``(1, N)`` float at ``target_sr`` (our own resampler)."""
    import soundfile as sf
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    w = torch.from_numpy(wav).mean(1)[None].to(device)
    if sr != target_sr:
        w = S.resample(w, sr, target_sr)
    return w


@torch.no_grad()
def transcribe(args):
    """``transcribe --wav x.wav``: load → resample to 16 kHz → log-mel → ASR → greedy CTC → print."""
    root = _root(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = S.CharVocab()
    asr_path = _play_ckpt(root, args.asr_run, "asr")
    asr = load_asr(asr_path, device)
    nz = Norm(asr_path, root, "asr", device)
    for spec in args.wav:
        path = _resolve_wav(spec, root)
        w16 = load_wav(str(path), ASR_SR, device)
        mel = nz.norm(S.log_mel_spectrogram(w16, ASR_SR, ASR_NFFT, ASR_HOP, N_MELS)[0].T)[None]   # (1, T, 80)
        lp, ol = asr(mel, torch.tensor([mel.shape[1]], device=device))
        if args.beam > 1:
            hyp = vocab.decode(S.ctc_prefix_beam_search(lp[0, : int(ol[0])].float().cpu(), beam=args.beam))
        else:
            hyp = vocab.decode(S.ctc_greedy_decode(lp.float(), ol)[0])
        print(f"{path}\t{w16.shape[1] / ASR_SR:.2f}s\t{hyp}")


@torch.no_grad()
def say(args):
    """``say --text ... --out x.wav``: text → TTS → denorm → Griffin-Lim → WAV, plus ``x.png`` of the mel."""
    import soundfile as sf
    root = _root(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = S.CharVocab()
    text = S.normalize_text(args.text)
    if not text:
        raise SystemExit(f"--text {args.text!r} has no letters left after normalisation (a-z, space and ' only)")
    dropped = sorted({ch for ch in args.text if not (ch.isascii() and ch.isalpha()) and ch not in " '\u2018\u2019\u201c\u201d"
                      and not ch.isspace()})
    if dropped:
        print(f"warning: the model only knows a-z, space and apostrophe; dropped {''.join(dropped)!r} -> {text!r}"
              + ("  (spell numbers out: 'nineteen ninety eight')" if any(ch.isdigit() for ch in dropped) else ""))
    tts_path = _play_ckpt(root, args.tts_run, "tts")
    tts = load_tts(tts_path, device)
    nz = Norm(tts_path, root, "tts", device)
    # The prenet keeps dropout ON at inference (Tacotron's anti-drift trick), so the mel is
    # stochastic: seed every generator so a given --seed reproduces, and vary --seed for draws.
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    g = torch.Generator(device=device).manual_seed(args.seed)
    tok = torch.tensor([vocab.encode(text)], device=device)
    gen = tts.generate(tok, max_steps=args.max_steps)                                 # (1, T, 80) normalised
    n_chunks = gen.shape[1] // tts.r
    stopped = n_chunks < args.max_steps
    log_mel = nz.denorm(gen[0]).T[None]                                                # (1, 80, T)
    wav = S.log_mel_to_audio(log_mel, TTS_SR, TTS_NFFT, TTS_HOP, n_iter=args.gl_iters, generator=g)
    wav = wav / wav.abs().max().clamp_min(1e-5) * 0.9
    if args.out:
        out = Path(args.out)
    else:
        slug = "_".join(text.split()[:4]) or "say"
        out = data_dir("speech") / "play" / f"say_{slug}_seed{args.seed}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, wav[0].cpu().numpy(), TTS_SR)
    save_mel_png(out.with_suffix(".png"), [gen[0].cpu()], [f"{text}  ({gen.shape[1]} frames)"])
    print(f"text   : {text}")
    print(f"frames : {gen.shape[1]}  ({gen.shape[1] * TTS_HOP / TTS_SR:.2f}s of audio; "
          + (f"stop token fired after {n_chunks} decoder steps" if stopped
             else f"hit --max-steps {args.max_steps} without a stop token: the audio is probably cut off") + ")")
    print(f"wrote  : {out.resolve()}  {out.with_suffix('.png').resolve()}")
    print(_playback_hint(out.resolve()))
    print(f"seed   : {args.seed}  (prenet dropout stays on at inference, so each seed gives a different reading)")


def eval_asr(args):
    root = _root(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Data(root, "asr", S.CharVocab())
    model = load_asr(root / "runs" / args.run / "asr.pt", device)
    hyps = asr_transcribe(model, data, data.val_idx, device)
    refs = [data.texts[i] for i in data.val_idx]
    wer = S.word_error_rate(hyps, refs)
    cer = sum(S.edit_distance(list(h), list(r)) for h, r in zip(hyps, refs)) / sum(len(r) for r in refs)
    out = {"val_clips": len(refs), "wer_greedy": wer, "cer_greedy": cer}
    if args.beam > 1:
        sub = data.val_idx[: args.beam_n]
        bhyps = []
        for i in sub:
            mels, lengths, _, _ = data.batch([i], device)
            with torch.no_grad():
                lp, out_len = model(mels, lengths)
            bhyps.append(data.vocab.decode(S.ctc_prefix_beam_search(lp[0, : int(out_len[0])].float().cpu(), beam=args.beam)))
        out["wer_beam_subset"] = S.word_error_rate(bhyps, [data.texts[i] for i in sub])
        out["wer_greedy_subset"] = S.word_error_rate(hyps[: args.beam_n], [data.texts[i] for i in sub])
    print(json.dumps(out, indent=1))
    with open(root / "runs" / args.run / "eval.json", "w") as f:
        json.dump(out, f, indent=1)
    with open(root / "runs" / args.run / "transcripts.tsv", "w") as f:
        for i, h in zip(data.val_idx, hyps):
            f.write(f"{data.ids[i]}\t{data.texts[i]}\t{h}\n")


# --------------------------------------------------------------------------- #
# TTS
# --------------------------------------------------------------------------- #


def build_tts(args, vocab_size: int) -> S.TTSModel:
    return S.TTSModel(vocab_size, N_MELS, r=args.r, d_model=args.d_model, num_layers=args.layers, num_heads=args.heads,
                      d_ff=args.d_ff, dropout=args.dropout)


def tts_batch(data: Data, idxs, r: int, device):
    """Teacher-forcing tensors: text, text_lengths, mel_in (GO + chunks[:-1]), mel_target, stop_target, mel_mask."""
    mels, lengths, text, tl = data.batch(idxs, device)
    b, t, f = mels.shape
    steps = (lengths + r - 1) // r
    m = int(steps.max())
    padded = torch.zeros(b, m * r, f, device=device)
    padded[:, :t] = mels
    chunks = padded.view(b, m, r * f)
    go = torch.zeros(b, 1, r * f, device=device)
    mel_in = torch.cat([go, chunks[:, :-1]], dim=1)
    ar = torch.arange(m, device=device)
    valid = ar[None] < steps[:, None]                       # (B, M)
    stop = (ar[None] == (steps - 1)[:, None]).float()
    return text, tl, mel_in, chunks, stop, valid


def train_tts(args):
    root = _root(args)
    run = root / "runs" / args.run
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    vocab = S.CharVocab()
    data = Data(root, "tts", vocab)
    model = build_tts(args, len(vocab)).to(device)
    print(f"TTS params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.wd, fused=device.type == "cuda")
    log = open(run / "log.jsonl", "a")
    step, t0 = 0, time.time()
    batches = []
    pos_weight = torch.tensor(args.stop_weight, device=device)
    while step < args.steps:
        if not batches:
            batches = data.bucket_batches(data.train_idx, args.max_frames, rng)
        idxs = batches.pop()
        lr = lr_cosine_schedule(step, args.lr, args.lr * 0.05, args.warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        text, tl, mel_in, target, stop, valid = tts_batch(data, idxs, args.r, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            mel_pred, stop_logit = model(text, tl, mel_in)
        mel_l1 = (mel_pred.float() - target).abs().mean(-1)
        mel_loss = (mel_l1 * valid).sum() / valid.sum()
        stop_loss = F.binary_cross_entropy_with_logits(stop_logit.float(), stop, pos_weight=pos_weight, reduction="none")
        stop_loss = (stop_loss * valid).sum() / valid.sum()
        loss = mel_loss + args.stop_coef * stop_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            rec = {"step": step, "loss": loss.item(), "mel_l1": mel_loss.item(), "stop": stop_loss.item(), "lr": lr,
                   "gnorm": float(gn), "bsz": len(idxs), "elapsed": time.time() - t0}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vi = data.val_idx[:8]
                text, tl, mel_in, target, stop, valid = tts_batch(data, vi, args.r, device)
                mel_pred, _ = model(text, tl, mel_in)
                tf_l1 = ((mel_pred.float() - target).abs().mean(-1) * valid).sum() / valid.sum()
                gen = model.generate(text[:1, : int(tl[0])], max_steps=300)
                ref_len = int(data.feats[vi[0]].shape[0])
            rec = {"step": step, "val_teacher_forced_l1": tf_l1.item(), "gen_frames": int(gen.shape[1]), "ref_frames": ref_len}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
            torch.save({"model": model.state_dict(), "args": vars(args), "step": step, "stats": data.stats}, run / "tts.pt")
    print("done", time.time() - t0, flush=True)


def load_tts(path: Path, device):
    ck = torch.load(path, map_location=device)
    a = argparse.Namespace(**ck["args"])
    model = build_tts(a, len(S.CharVocab())).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# Round trip: text → TTS → Griffin-Lim → resample → ASR → text
# --------------------------------------------------------------------------- #


def save_mel_png(path: Path, mels: list[torch.Tensor], titles: list[str]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(mels), 1, figsize=(10, 2.2 * len(mels)))
    axes = [axes] if len(mels) == 1 else axes
    for ax, m, t in zip(axes, mels, titles):
        ax.imshow(m.T.cpu().numpy(), origin="lower", aspect="auto", cmap="magma")
        ax.set_title(t, fontsize=8)
        ax.set_yticks([])
    plt.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def roundtrip(args):
    import soundfile as sf
    root = _root(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = S.CharVocab()
    asr_data = Data(root, "asr", vocab)
    tts_data = Data(root, "tts", vocab)
    asr = load_asr(root / "runs" / args.asr_run / "asr.pt", device)
    tts = load_tts(root / "runs" / args.tts_run / "tts.pt", device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator(device=device).manual_seed(0)
    idxs = tts_data.val_idx[: args.n]
    refs, hyps, hyps_gt, rows = [], [], [], []
    for k, i in enumerate(idxs):
        text = tts_data.texts[i]
        tok = torch.tensor([vocab.encode(text)], device=device)
        with torch.no_grad():
            gen = tts.generate(tok, max_steps=args.max_steps)             # (1, T, 80) normalised
            log_mel = tts_data.denorm(gen[0]).T[None]                    # (1, 80, T)
            wav = S.log_mel_to_audio(log_mel, TTS_SR, TTS_NFFT, TTS_HOP, n_iter=args.gl_iters, generator=g)
            wav = wav / wav.abs().max().clamp_min(1e-5) * 0.9
            w16 = S.resample(wav, TTS_SR, ASR_SR)
            mel16 = S.log_mel_spectrogram(w16, ASR_SR, ASR_NFFT, ASR_HOP, N_MELS)[0].T
            mel16 = asr_data.norm(mel16.cpu()).to(device)[None]
            lp, ol = asr(mel16, torch.tensor([mel16.shape[1]], device=device))
            hyp = vocab.decode(S.ctc_greedy_decode(lp.float(), ol)[0])
            # control: the ASR model on the ground-truth recording
            mels, lengths, _, _ = asr_data.batch([i], device)
            lp2, ol2 = asr(mels, lengths)
            hyp_gt = vocab.decode(S.ctc_greedy_decode(lp2.float(), ol2)[0])
        refs.append(text)
        hyps.append(hyp)
        hyps_gt.append(hyp_gt)
        rows.append((tts_data.ids[i], text, hyp, hyp_gt, int(gen.shape[1]), int(tts_data.feats[i].shape[0])))
        if k < args.save_n:
            sf.write(out_dir / f"tts_{k}.wav", wav[0].cpu().numpy(), TTS_SR)
            save_mel_png(out_dir / f"tts_{k}.png", [tts_data.norm(tts_data.feats[i]), gen[0].cpu()],
                         [f"ground truth: {text}", f"generated ({gen.shape[1]} frames)"])
    res = {"n": len(idxs), "roundtrip_wer": S.word_error_rate(hyps, refs), "asr_on_ground_truth_wer": S.word_error_rate(hyps_gt, refs),
           "mean_gen_frames": sum(r[4] for r in rows) / len(rows), "mean_ref_frames": sum(r[5] for r in rows) / len(rows)}
    print(json.dumps(res, indent=1))
    with open(out_dir / "roundtrip.json", "w") as f:
        json.dump({"summary": res, "rows": rows}, f, indent=1)


# --------------------------------------------------------------------------- #
# Report: modules/06_speech/samples.md + Appendix C of the handout
# --------------------------------------------------------------------------- #


def _last_json(path: Path, key: str):
    last = None
    for line in open(path):
        rec = json.loads(line)
        if key in rec:
            last = rec
    return last


def report(args):
    root = _root(args)
    asr_run, tts_run = root / "runs" / args.asr_run, root / "runs" / args.tts_run
    ev = json.load(open(asr_run / "eval.json"))
    rt = json.load(open(Path(args.samples) / "roundtrip.json"))
    asr_ck = torch.load(asr_run / "asr.pt", map_location="cpu")
    tts_ck = torch.load(tts_run / "tts.pt", map_location="cpu")
    asr_last = _last_json(asr_run / "log.jsonl", "elapsed")
    tts_last = _last_json(tts_run / "log.jsonl", "elapsed")
    rows = [line.rstrip("\n").split("\t") for line in open(asr_run / "transcripts.tsv")]
    a, t = asr_ck["args"], tts_ck["args"]

    def cfg(d, keys):
        return ", ".join(f"{k}={d[k]}" for k in keys if k in d)

    lines = ["# Speech tutorial: what the trained models produce", "",
             f"ASR run `{args.asr_run}`: {cfg(a, ['layers', 'd_model', 'heads', 'd_ff', 'steps', 'lr', 'max_frames'])}, "
             f"{asr_last['elapsed'] / 60:.0f} min on one H200 (shared GPU).", "",
             f"TTS run `{args.tts_run}`: {cfg(t, ['layers', 'd_model', 'heads', 'd_ff', 'r', 'steps', 'lr', 'max_frames'])}, "
             f"{tts_last['elapsed'] / 60:.0f} min on the same GPU, concurrently.", "",
             "## ASR on the 504 held-out clips", "",
             "| metric | value |", "|---|---|",
             f"| WER, greedy | {ev['wer_greedy']:.3f} |", f"| CER, greedy | {ev['cer_greedy']:.3f} |"]
    if "wer_beam_subset" in ev:
        lines += [f"| WER, prefix beam search (first {args.beam_n} clips) | {ev['wer_beam_subset']:.3f} |",
                  f"| WER, greedy (same {args.beam_n} clips) | {ev['wer_greedy_subset']:.3f} |"]
    lines += ["", "### Transcripts (reference / hypothesis)", ""]
    for cid, ref, hyp in rows[: args.n_show]:
        lines += [f"**{cid}**  ", f"ref: `{ref}`  ", f"hyp: `{hyp}`", ""]
    s = rt["summary"]
    lines += ["## TTS round trip: text → TTS → Griffin-Lim → ASR → text", "",
              f"{s['n']} held-out sentences synthesised and transcribed by the ASR model above.", "",
              "| metric | value |", "|---|---|",
              f"| round-trip WER (synthetic speech) | {s['roundtrip_wer']:.3f} |",
              f"| ASR WER on the real recordings of the same sentences (judge's own error) | {s['asr_on_ground_truth_wer']:.3f} |",
              f"| mean generated frames / mean reference frames | {s['mean_gen_frames']:.0f} / {s['mean_ref_frames']:.0f} |", "",
              "### Examples (text / what the recogniser heard in the synthetic audio / what it heard in the real audio)", ""]
    for k, (cid, text, hyp, hyp_gt, gen_f, ref_f) in enumerate(rt["rows"][: args.n_show]):
        lines += [f"**{cid}** ({gen_f} generated frames, {ref_f} reference)  ", f"text: `{text}`  ",
                  f"TTS→ASR: `{hyp}`  ", f"real→ASR: `{hyp_gt}`", ""]
        if k < 5:
            lines += [f"![mel {k}](speech_samples/tts_{k}.png)", f"audio: `modules/06_speech/samples/tts_{k}.wav`", ""]
    if (Path(args.samples) / "say_fox.png").exists():   # produced by the `say` command, see "Try it" in the handout
        lines += ["## Try it yourself", "",
                  '`python -m nano_everything.speech.train say --text "The quick brown fox jumps over the lazy dog." '
                  '--out modules/06_speech/samples/say_fox.wav`', "produced `say_fox.wav` / `say_fox.png`; `transcribe` on that file returns",
                  'the text shown in the "Try it" section of `speech_tutorial.md`, which also lists the checkpoint paths.', "",
                  "![say_fox](speech_samples/say_fox.png)", ""]
    Path(args.samples_md).write_text("\n".join(lines) + "\n")

    appendix = [
        f"| ASR ({cfg(a, ['layers', 'd_model'])}, {asr_ck['step']} steps, {asr_last['elapsed'] / 60:.0f} min) | WER {ev['wer_greedy']:.3f} greedy, CER {ev['cer_greedy']:.3f} |",
    ]
    if "wer_beam_subset" in ev:
        appendix.append(f"| ASR, prefix beam search ({args.beam_n}-clip subset) | WER {ev['wer_beam_subset']:.3f} (greedy on same subset {ev['wer_greedy_subset']:.3f}) |")
    appendix += [
        f"| TTS ({cfg(t, ['layers', 'd_model', 'r'])}, {tts_ck['step']} steps, {tts_last['elapsed'] / 60:.0f} min) | round-trip WER {s['roundtrip_wer']:.3f} on {s['n']} sentences; judge WER on real audio {s['asr_on_ground_truth_wer']:.3f} |",
    ]
    table = "| model | result |\n|---|---|\n" + "\n".join(appendix)
    hp = Path(args.handout)
    txt = hp.read_text()
    if "RESULTS_PLACEHOLDER" in txt:
        txt = txt.replace("RESULTS_PLACEHOLDER", table)
    else:
        start = txt.index("## Appendix C")
        end = txt.index("## Appendix D")
        head = txt[:start] + "## Appendix C: what the reference implementation achieved\n\nFilled in from the actual runs on this host; see `modules/06_speech/samples.md` for\ntranscripts, spectrograms and WAVs.\n\n"
        txt = head + table + "\n\n" + txt[end:]
    hp.write_text(txt)
    print(table)


# --------------------------------------------------------------------------- #


class _Fmt(argparse.ArgumentDefaultsHelpFormatter):
    """Defaults formatter that stays quiet for flags whose default is None (resolved at run time)."""

    def _get_help_string(self, action):
        return action.help if action.default is None else super()._get_help_string(action)


def _opt(sp, name: str, **kw):
    """Add ``--long-flag`` plus its ``--long_flag`` alias (older commands used underscores)."""
    names = [name, "--" + name[2:].replace("-", "_")] if "-" in name[2:] else [name]
    return sp.add_argument(*dict.fromkeys(names), dest=name[2:].replace("-", "_"), **kw)


def main():
    fmt = _Fmt
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    _opt(common, "--data", default=None, metavar="DIR",
         help=f"data root for this track with LJSpeech-1.1/, features/, runs/ (default: {data_dir('speech')})")
    sub.add_parser("prepare", parents=[common], formatter_class=fmt, help="precompute ASR and TTS log-mel features from LJSpeech")

    def model_args(sp, d_model, layers, heads, d_ff, lr, steps, warmup, max_frames):
        _opt(sp, "--run", required=True, help="run name; writes <data>/runs/<run>/")
        _opt(sp, "--d-model", type=int, default=d_model, help="Transformer width")
        _opt(sp, "--layers", type=int, default=layers, help="Transformer blocks")
        _opt(sp, "--heads", type=int, default=heads, help="attention heads")
        _opt(sp, "--d-ff", type=int, default=d_ff, help="SwiGLU hidden size")
        _opt(sp, "--dropout", type=float, default=0.1, help="dropout in attention / FFN")
        _opt(sp, "--lr", type=float, default=lr, help="peak learning rate")
        _opt(sp, "--wd", type=float, default=0.01, help="AdamW weight decay")
        _opt(sp, "--steps", type=int, default=steps, help="optimizer steps")
        _opt(sp, "--warmup", type=int, default=warmup, help="linear warm-up steps")
        _opt(sp, "--max-frames", type=int, default=max_frames, help="padded frames per batch")
        _opt(sp, "--eval-every", type=int, default=1000, help="validation interval in steps")
        _opt(sp, "--seed", type=int, default=0, help="seed")

    a = sub.add_parser("train-asr", parents=[common], formatter_class=fmt, help="train the CTC recogniser")
    model_args(a, 384, 8, 6, 1536, 1e-3, 30000, 2000, 40000)
    _opt(a, "--specaug", type=int, default=1, help="1 = SpecAugment on, 0 = off")
    e = sub.add_parser("eval-asr", parents=[common], formatter_class=fmt, help="WER/CER of a trained recogniser on the held-out clips")
    _opt(e, "--run", required=True, help="run name under <data>/runs/")
    _opt(e, "--beam", type=int, default=1, help=">1 also runs prefix beam search of this width on a subset")
    _opt(e, "--beam-n", type=int, default=100, help="clips in the beam-search subset")
    t = sub.add_parser("train-tts", parents=[common], formatter_class=fmt, help="train the autoregressive mel model")
    model_args(t, 384, 6, 6, 1536, 5e-4, 40000, 4000, 24000)
    _opt(t, "--r", type=int, default=4, help="reduction factor: mel frames per decoder step")
    _opt(t, "--stop-weight", type=float, default=8.0, help="positive-class weight of the stop-token BCE")
    _opt(t, "--stop-coef", type=float, default=0.5, help="weight of the stop loss relative to the mel L1")
    r = sub.add_parser("roundtrip", parents=[common], formatter_class=fmt, help="TTS -> ASR round-trip WER on held-out sentences")
    _opt(r, "--asr-run", required=True, help="ASR run name (the judge)")
    _opt(r, "--tts-run", required=True, help="TTS run name (the model under test)")
    _opt(r, "--n", type=int, default=50, help="held-out sentences to synthesise")
    _opt(r, "--save-n", type=int, default=5, help="how many WAV/PNG samples to keep")
    _opt(r, "--max-steps", type=int, default=300, help="decoder step cap per sentence")
    _opt(r, "--gl-iters", type=int, default=60, help="Griffin-Lim iterations")
    _opt(r, "--out", default="modules/06_speech/samples", metavar="DIR", help="where samples and roundtrip.json go")
    tr = sub.add_parser("transcribe", parents=[common], formatter_class=fmt, help="ASR on one or more audio files")
    _opt(tr, "--wav", nargs="+", required=True, metavar="FILE_OR_ID",
         help="one or more WAV/FLAC/OGG files at any sample rate, or bare LJSpeech ids such as LJ001-0053")
    _opt(tr, "--asr-run", default=None, metavar="RUN",
         help="use <data>/runs/RUN/asr.pt instead of the released data/speech/ckpt/asr.pt")
    _opt(tr, "--beam", type=int, default=1, help=">1 = prefix beam search of this width instead of greedy")
    sy = sub.add_parser("say", parents=[common], formatter_class=fmt, help="TTS: text -> WAV (+ PNG of the mel)")
    _opt(sy, "--text", required=True, help="sentence to say (lower-cased; only a-z, space and ' survive)")
    _opt(sy, "--out", default=None, metavar="FILE.wav",
         help=f"output WAV, PNG goes next to it (default: {data_dir('speech') / 'play'}/say_<words>_seed<seed>.wav)")
    _opt(sy, "--tts-run", default=None, metavar="RUN",
         help="use <data>/runs/RUN/tts.pt instead of the released data/speech/ckpt/tts.pt")
    _opt(sy, "--max-steps", type=int, default=300, help="decoder step cap (r mel frames each)")
    _opt(sy, "--gl-iters", type=int, default=60, help="Griffin-Lim iterations")
    _opt(sy, "--seed", type=int, default=0, help="seed; prenet dropout is on at inference, so each seed is a different reading")
    rp = sub.add_parser("report", parents=[common], formatter_class=fmt, help="write modules/06_speech/samples.md and the handout's results table")
    _opt(rp, "--asr-run", required=True, help="ASR run name")
    _opt(rp, "--tts-run", required=True, help="TTS run name")
    _opt(rp, "--beam-n", type=int, default=100, help="clips in the beam-search subset (for the table)")
    _opt(rp, "--samples", default="modules/06_speech/samples", metavar="DIR", help="where roundtrip wrote its samples")
    _opt(rp, "--samples-md", default="modules/06_speech/samples.md", metavar="FILE", help="samples page to write")
    _opt(rp, "--handout", default="modules/06_speech/README.md", metavar="FILE", help="handout whose Appendix C to fill")
    args = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    {"prepare": prepare, "train-asr": train_asr, "eval-asr": eval_asr, "train-tts": train_tts, "roundtrip": roundtrip,
     "report": report, "transcribe": transcribe, "say": say}[args.cmd](args)


if __name__ == "__main__":
    main()
