#!/usr/bin/env python
"""Train and evaluate the tutorial omni-modal LM (modules/10_omni/README.md §5-§6).

Sub-commands:
  prep   Flickr8k Audio Caption Corpus + Flickr8k images → log-mels, uint8 image memmap, tokenized captions
  train  stage A (encoders + projectors, LM frozen) or stage B (everything + text replay) on a task mixture
  eval   WER on LJSpeech and spoken Flickr8k captions, BLEU on COCO, spoken-caption/image matching with controls

Typical (all paths default to the data root from nano_everything/core/paths.py, i.e. $NANO_DATA/<track>/...):
  python -m nano_everything.omni.train prep                                        # → data/omni/flickr8k/
  python -m nano_everything.omni.train train --stage A --out stageA                # encoders, LM frozen
  python -m nano_everything.omni.train train --stage B --out stageB --init-ckpt data/omni/runs/stageA/final.pt
  python -m nano_everything.omni.train eval --ckpt data/omni/runs/stageB/final.pt  # writes eval.json next to it

Other tracks' data this module reads (see their handouts): Module 6's LJSpeech features
(data/speech/features/asr.pt) and ASR checkpoint, Module 2's prepared COCO (data/vlm/coco256) and
VLM checkpoint, Module 3's tokenized TinyStories (data/dlm/*.npy), and the base LM checkpoint.
The implementation is chosen with ``--impl reference|skeleton`` (default reference).
"""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from queue import Queue

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nano_everything.speech import reference as S  # noqa: E402
from nano_everything.vlm import reference as V  # noqa: E402
from nano_everything.core.modules import Tokenizer, lr_cosine_schedule  # noqa: E402
from nano_everything.core.paths import (  # noqa: E402
    TOKENIZER_MERGES, TOKENIZER_VOCAB, ckpt_path, data_dir, require_ckpt, require_file, run_dir, set_threads,
)
from nano_everything.vlm.train import CaptionData, _resize_center_crop, _text_ppl, center_crop, random_crop_flip  # noqa: E402

TS_LM_CONFIG = dict(vocab_size=10000, context_length=256, d_model=512, num_layers=4, num_heads=16, d_ff=1344, rope_theta=10000.0)
EOS = 256                                                  # <|endoftext|> in the TinyStories tokenizer
BASE_CKPT = ckpt_path("base", "tinystories.pt")
VLM_CKPT = ckpt_path("vlm", "final.pt")
ASR_CKPT = ckpt_path("speech", "asr.pt")
DEFAULT_CKPT = ckpt_path("omni", "final.pt")
OMNI = data_dir("omni")
F8K_RAW = OMNI / "raw"                                     # flickr_audio/ and flickr8k/ extracted here
F8K = OMNI / "flickr8k"                                    # prep output
LJ_FEATURES = data_dir("speech") / "features" / "asr.pt"
COCO = data_dir("vlm") / "coco256"
TEXT_TRAIN = data_dir("dlm") / "tinystories_train_ids.npy"
TEXT_VALID = data_dir("dlm") / "tinystories_valid_ids.npy"
LJ_VAL_EVERY = 26                                          # Module 6's split: every 26th clip is held out
IMG_SIZE, CROP, PATCH = 256, 224, 14
GRID = (CROP // PATCH, CROP // PATCH)                      # 16x16 patches → 64 image tokens
N_IMG_TOK = (GRID[0] // 2) * (GRID[1] // 2)
MAX_AUDIO_SECONDS = 10.0                                   # clips above this are skipped in training

# The prompts. The base LM never saw instructions; these strings are just distinct contexts the
# model learns to associate with a task (the same role Qwen2.5-Omni's chat template plays).
PROMPT_ASR = "transcribe:"
PROMPT_CAPTION = "caption:"
PROMPT_MATCH = "does the speech match the picture?"
PROMPT_MATCH_TEXT = "does the text match the picture?"
YES, NO = " yes", " no"

PREP_HINT = "python -m nano_everything.omni.train prep   (see the Training section of modules/10_omni/README.md)"
TASKS = ("lj", "f8k_asr", "coco", "match", "match_text", "text")
STAGE_MIX = {"A": dict(lj=0.45, coco=0.45, f8k_asr=0.10),
             "B": dict(lj=0.20, f8k_asr=0.10, coco=0.20, match=0.20, match_text=0.10, text=0.20)}


def _impl(name: str):
    return importlib.import_module(f"nano_everything.omni.{name}")


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tok() -> Tokenizer:
    return Tokenizer.from_files(str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES), special_tokens=["<|endoftext|>"])


# --------------------------------------------------------------------------- #
# prep: Flickr8k audio captions + images
# --------------------------------------------------------------------------- #


def _read_wav(path: str) -> np.ndarray:
    import soundfile as sf
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == 16000, (path, sr)
    return wav.mean(1)


def cmd_prep(args):
    """Flickr8k (8,091 images, 5 captions each; Hodosh et al. 2013) + the Flickr 8k Audio Caption
    Corpus (40,000 spoken captions, 183 speakers; Harwath & Glass 2015) → one directory:
      images.npy        (8091, 256, 256, 3) uint8, short side resized and center-cropped
      mels.npy          (sum T, 80) float16 raw log-mels at 100 Hz, all clips concatenated; mel_offsets.npy
      meta.json         files, split per image, captions, wav list (wav, image idx, caption idx, speaker),
                        tokenized normalised captions (flat ids + offsets), expert-judged test pairs
    """
    OM = _impl("reference")
    raw = Path(args.raw)
    txt, imgdir, aud = raw / "flickr8k", raw / "flickr8k" / "Flicker8k_Dataset", raw / "flickr_audio"
    require_file(txt / "Flickr8k.token.txt", "Flickr8k captions (Flickr8k_text.zip)", args.help_text)
    require_file(imgdir, "Flickr8k images (Flickr8k_Dataset.zip)", args.help_text)
    require_file(aud / "wav2capt.txt", "Flickr 8k Audio Caption Corpus (flickr_audio.tar.gz)", args.help_text)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = _tok()
    files = sorted(p.name for p in imgdir.glob("*.jpg"))
    idx = {f: i for i, f in enumerate(files)}
    split = {}
    for name in ("train", "dev", "test"):
        for f in (txt / f"Flickr_8k.{name}Images.txt").read_text().split():
            split[f] = name
    caps: list[list[str]] = [[""] * 5 for _ in files]
    for line in (txt / "Flickr8k.token.txt").read_text(encoding="utf-8").splitlines():
        key, text = line.split("\t")
        f, k = key.split("#")
        if f in idx:
            caps[idx[f]][int(k)] = text.strip()
    spk = dict(line.split() for line in (aud / "wav2spk.txt").read_text().split("\n") if line.strip())
    wavs = []
    for line in (aud / "wav2capt.txt").read_text().split("\n"):
        if not line.strip():
            continue
        w, f, k = line.split()
        wavs.append((w, idx[f], int(k.lstrip("#")), int(spk[w])))
    wavs.sort()
    if args.max_wavs:
        wavs = wavs[: args.max_wavs]
    print(f"{len(files)} images ({sum(1 for f in files if split.get(f) == 'train')} train / "
          f"{sum(1 for f in files if split.get(f) == 'dev')} dev / {sum(1 for f in files if split.get(f) == 'test')} test), "
          f"{len(wavs)} spoken captions, {len(set(w[3] for w in wavs))} speakers → {out}", flush=True)

    # images
    from multiprocessing import Pool
    if not (out / "images.npy").exists() or args.force:
        t0 = time.time()
        mm = np.lib.format.open_memmap(out / "images.npy", mode="w+", dtype=np.uint8, shape=(len(files), args.size, args.size, 3))
        with Pool(args.workers) as pool:
            for i, arr in enumerate(pool.starmap(_resize_center_crop, [(str(imgdir / f), args.size) for f in files], chunksize=32)):
                mm[i] = arr
        mm.flush()
        print(f"images done in {time.time() - t0:.0f}s", flush=True)

    # log-mels (GPU if available), concatenated
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    chunks, offsets, n_frames = [], [0], 0
    with Pool(args.workers) as pool:
        for i, wav in enumerate(pool.imap(_read_wav, [str(aud / "wavs" / w[0]) for w in wavs], chunksize=64)):
            mel = OM.log_mel_frames(torch.from_numpy(wav)[None].to(dev), 16000)[0]       # (T, 80)
            chunks.append(mel.half().cpu().numpy())
            n_frames += mel.shape[0]
            offsets.append(n_frames)
            if i % 5000 == 0:
                print(f"  mel {i}/{len(wavs)}  {time.time() - t0:.0f}s", flush=True)
    mm = np.lib.format.open_memmap(out / "mels.npy", mode="w+", dtype=np.float16, shape=(n_frames, 80))
    for o, c in zip(offsets[:-1], chunks):
        mm[o:o + c.shape[0]] = c
    mm.flush()
    np.save(out / "mel_offsets.npy", np.asarray(offsets, dtype=np.int64))
    print(f"mels done in {time.time() - t0:.0f}s: {n_frames} frames ({n_frames / 100 / 3600:.1f} h of speech)", flush=True)

    # tokenized normalised captions (the ASR / typed-caption target text) and the expert-judged pairs
    flat, cap_off = [], [0]
    norm = [[S.normalize_text(c) for c in cs] for cs in caps]
    for cs in norm:
        for c in cs:
            flat.extend(tok.encode(c))
            cap_off.append(len(flat))
    wav_of = {(w[1], w[2]): j for j, w in enumerate(wavs)}
    expert = []
    for line in (txt / "ExpertAnnotations.txt").read_text().splitlines():
        img, cap, *scores = line.split()
        f, k = cap.split("#")
        if img in idx and f in idx and (idx[f], int(k)) in wav_of:
            expert.append((idx[img], wav_of[(idx[f], int(k))], [int(s) for s in scores]))
    meta = {"files": files, "split": [split.get(f, "none") for f in files], "captions": caps, "captions_norm": norm,
            "wavs": wavs, "cap_ids": flat, "cap_offsets": cap_off, "expert": expert, "size": args.size}
    json.dump(meta, open(out / "meta.json", "w"))
    print(f"{len(expert)} expert-judged (image, spoken caption) pairs; wrote {out / 'meta.json'}", flush=True)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #


class LJData:
    """Module 6's precomputed LJSpeech features: raw log-mels (T, 80) fp16 and normalised transcripts."""

    def __init__(self, path: Path, tok: Tokenizer) -> None:
        d = torch.load(path)
        self.feats, self.texts, self.ids = d["feats"], d["texts"], d["ids"]
        self.stats = d["stats"]
        self.tokens = [tok.encode(t) for t in self.texts]
        n = len(self.feats)
        self.train_idx = [i for i in range(n) if i % LJ_VAL_EVERY != 0]
        self.val_idx = [i for i in range(n) if i % LJ_VAL_EVERY == 0]

    def mel(self, i: int) -> torch.Tensor:
        return self.feats[i]


class F8kData:
    """Output of ``prep``: images memmap, concatenated mels, captions, splits, expert pairs."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.images = np.load(root / "images.npy", mmap_mode="r")
        self.mels = np.load(root / "mels.npy", mmap_mode="r")
        self.mel_offsets = np.load(root / "mel_offsets.npy")
        m = json.load(open(root / "meta.json"))
        self.files, self.split, self.captions, self.captions_norm = m["files"], m["split"], m["captions"], m["captions_norm"]
        self.wavs = [tuple(w) for w in m["wavs"]]                       # (wav, img idx, cap idx, speaker)
        self.cap_ids, self.cap_offsets = np.asarray(m["cap_ids"], dtype=np.int32), np.asarray(m["cap_offsets"], dtype=np.int64)
        self.expert = m["expert"]
        self.img_split = {s: [i for i, sp in enumerate(self.split) if sp == s] for s in ("train", "dev", "test")}
        self.wav_split = {s: [j for j, w in enumerate(self.wavs) if self.split[w[1]] == s] for s in ("train", "dev", "test")}

    def mel(self, j: int) -> torch.Tensor:
        a, b = self.mel_offsets[j], self.mel_offsets[j + 1]
        return torch.from_numpy(np.array(self.mels[a:b]))

    def caption_tokens(self, img: int, k: int) -> list[int]:
        c = img * 5 + k
        return self.cap_ids[self.cap_offsets[c]:self.cap_offsets[c + 1]].tolist()

    def wav_text(self, j: int) -> str:
        _, img, k, _ = self.wavs[j]
        return self.captions_norm[img][k]


def _pad_rows(rows: list[tuple[list[int], list[int]]], eos: int) -> tuple[torch.Tensor, torch.Tensor]:
    T = max(len(r[0]) for r in rows)
    ids = torch.full((len(rows), T), eos, dtype=torch.long)
    labels = torch.full((len(rows), T), V.IGNORE_INDEX, dtype=torch.long)
    for b, (i, lab) in enumerate(rows):
        ids[b, :len(i)] = torch.tensor(i)
        labels[b, :len(lab)] = torch.tensor(lab)
    return ids, labels


def _pad_mels(mels: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([m.shape[0] for m in mels])
    out = torch.zeros(len(mels), int(lengths.max()), mels[0].shape[1], dtype=torch.float16)
    for b, m in enumerate(mels):
        out[b, :m.shape[0]] = m.half()
    return out, lengths


class Batches:
    """Builds one batch per task. Every batch is a dict with ``ids, labels`` and optionally
    ``mels, mel_lengths`` (raw log-mels, fp16) and ``images`` (uint8 ``(B, S, S, 3)``)."""

    def __init__(self, OM, cfg, tok: Tokenizer, lj: LJData | None, f8k: F8kData | None, coco: CaptionData | None,
                 text: np.ndarray | None, args, seed: int) -> None:
        self.OM, self.cfg, self.tok = OM, cfg, tok
        self.lj, self.f8k, self.coco, self.text = lj, f8k, coco, text
        self.args = args
        self.rng = np.random.default_rng(seed)
        self.p_asr, self.p_cap = tok.encode(PROMPT_ASR), tok.encode(PROMPT_CAPTION)
        self.p_match, self.p_match_text = tok.encode(PROMPT_MATCH), tok.encode(PROMPT_MATCH_TEXT)
        self.yes, self.no = tok.encode(YES), tok.encode(NO)
        assert len(self.yes) == 1 and len(self.no) == 1, (self.yes, self.no)
        self.chars = S.CharVocab()
        self.max_frames = int(MAX_AUDIO_SECONDS * 100)

    def _chars(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Module 6 character targets for the auxiliary CTC loss: padded ``(B, S)`` and lengths."""
        enc = [self.chars.encode(t) for t in texts]
        out = torch.zeros(len(enc), max(1, max(len(e) for e in enc)), dtype=torch.long)
        for b, e in enumerate(enc):
            out[b, :len(e)] = torch.tensor(e)
        return out, torch.tensor([len(e) for e in enc])

    def _audio_rows(self, mels: list[torch.Tensor], targets: list[list[int]], prompt: list[int], texts: list[str]):
        rows = [self.OM.build_omni_example(self.cfg, prompt, t[: self.args.max_cap], self.OM.audio_token_count(m.shape[0]))
                for m, t in zip(mels, targets)]
        ids, labels = _pad_rows(rows, EOS)
        m, n = _pad_mels(mels)
        chars, char_lengths = self._chars(texts)
        return {"ids": ids, "labels": labels, "mels": m, "mel_lengths": n, "chars": chars, "char_lengths": char_lengths}

    def lj_batch(self, bs: int):
        idx = self.rng.choice(self.lj.train_idx, size=bs)
        return self._audio_rows([self.lj.mel(i) for i in idx], [self.lj.tokens[i] for i in idx], self.p_asr,
                                [self.lj.texts[i] for i in idx])

    def f8k_asr_batch(self, bs: int):
        js = self.rng.choice(self.f8k.wav_split["train"], size=bs)
        js = [j for j in js if self.f8k.mel_offsets[j + 1] - self.f8k.mel_offsets[j] <= self.max_frames] or [int(js[0])]
        return self._audio_rows([self.f8k.mel(j) for j in js],
                                [self.f8k.caption_tokens(self.f8k.wavs[j][1], self.f8k.wavs[j][2]) for j in js], self.p_asr,
                                [self.f8k.wav_text(j) for j in js])

    def coco_batch(self, bs: int):
        idx = self.rng.integers(0, len(self.coco), size=bs)
        imgs = torch.from_numpy(np.stack([self.coco.images[self.coco.cap_img[j]] for j in idx]))
        rows = [self.OM.build_omni_example(self.cfg, self.p_cap, self.coco.caption(j)[: self.args.max_cap], 0, N_IMG_TOK) for j in idx]
        ids, labels = _pad_rows(rows, EOS)
        return {"ids": ids, "labels": labels, "images": imgs}

    def match_pairs(self, bs: int, split: str, rng: np.random.Generator):
        """Balanced (image idx, wav idx, label) triples: the wav's own image, or a random other image of the split."""
        pool_w, pool_i = self.f8k.wav_split[split], self.f8k.img_split[split]
        js = rng.choice(pool_w, size=bs)
        js = [j for j in js if self.f8k.mel_offsets[j + 1] - self.f8k.mel_offsets[j] <= self.max_frames] or [int(js[0])]
        out = []
        for b, j in enumerate(js):
            own = self.f8k.wavs[j][1]
            if b % 2 == 0:
                out.append((own, j, 1))
            else:
                other = own
                while other == own:
                    other = int(rng.choice(pool_i))
                out.append((other, j, 0))
        return out

    def match_batch(self, bs: int, split: str = "train", pairs=None, rng=None):
        pairs = pairs if pairs is not None else self.match_pairs(bs, split, rng or self.rng)
        imgs = torch.from_numpy(np.stack([self.f8k.images[i] for i, _, _ in pairs]))
        mels = [self.f8k.mel(j) for _, j, _ in pairs]
        rows = [self.OM.build_omni_example(self.cfg, self.p_match, self.yes if y else self.no,
                                           self.OM.audio_token_count(m.shape[0]), N_IMG_TOK) for m, (_, _, y) in zip(mels, pairs)]
        ids, labels = _pad_rows(rows, EOS)
        m, n = _pad_mels(mels)
        chars, char_lengths = self._chars([self.f8k.wav_text(j) for _, j, _ in pairs])
        return {"ids": ids, "labels": labels, "mels": m, "mel_lengths": n, "images": imgs, "chars": chars, "char_lengths": char_lengths,
                "prefix_lengths": torch.tensor([len(r[0]) - 2 for r in rows]), "match_labels": torch.tensor([y for _, _, y in pairs])}

    def match_text_batch(self, bs: int, split: str = "train", pairs=None, rng=None):
        """The typed-caption control: the same words as text instead of speech."""
        pairs = pairs if pairs is not None else self.match_pairs(bs, split, rng or self.rng)
        imgs = torch.from_numpy(np.stack([self.f8k.images[i] for i, _, _ in pairs]))
        rows = []
        for _, j, y in pairs:
            _, img, k, _ = self.f8k.wavs[j]
            prompt = self.tok.encode("text: " + self.f8k.captions_norm[img][k] + " ") + self.p_match_text
            rows.append(self.OM.build_omni_example(self.cfg, prompt, self.yes if y else self.no, 0, N_IMG_TOK))
        ids, labels = _pad_rows(rows, EOS)
        return {"ids": ids, "labels": labels, "images": imgs,
                "prefix_lengths": torch.tensor([len(r[0]) - 2 for r in rows]), "match_labels": torch.tensor([y for _, _, y in pairs])}

    def text_batch(self, bs: int, seq_len: int):
        starts = self.rng.integers(0, len(self.text) - seq_len, size=bs)
        ids = torch.from_numpy(np.stack([self.text[s:s + seq_len].astype(np.int64) for s in starts]))
        return {"ids": ids, "labels": ids.clone()}

    def make(self, task: str):
        a = self.args
        if task == "lj":
            return self.lj_batch(a.batch_audio)
        if task == "f8k_asr":
            return self.f8k_asr_batch(a.batch_audio)
        if task == "coco":
            return self.coco_batch(a.batch_image)
        if task == "match":
            return self.match_batch(a.batch_match)
        if task == "match_text":
            return self.match_text_batch(a.batch_match)
        if task == "text":
            return self.text_batch(a.batch_text, a.text_seq_len)
        raise ValueError(task)


def _prefetch(batches: Batches, task: str, q: Queue, stop: threading.Event):
    while not stop.is_set():
        q.put(batches.make(task))


def to_device(batch: dict, device, train: bool, aug_gen: torch.Generator | None, specaug: bool) -> dict:
    out = {"ids": batch["ids"].to(device), "labels": batch["labels"].to(device)}
    for k in ("prefix_lengths", "match_labels", "chars", "char_lengths"):
        if k in batch:
            out[k] = batch[k].to(device) if k in ("chars", "char_lengths") else batch[k]
    if "mels" in batch:
        mels, n = batch["mels"].to(device).float(), batch["mel_lengths"].to(device)
        if train and specaug:
            mels = S.spec_augment(mels, n)
        out["mels"], out["mel_lengths"] = mels, n
    if "images" in batch:
        imgs = batch["images"]
        imgs = random_crop_flip(imgs, CROP, True, aug_gen) if train else center_crop(imgs, CROP)
        out["images"] = imgs.to(device, non_blocking=True)
    return out


def forward_batch(model, b: dict):
    kw = {}
    if "images" in b:
        kw["patches"], kw["grid"] = V.patchify_batch(V.normalize_uint8_batch(b["images"]), PATCH)
    if "mels" in b:
        kw["mels"], kw["mel_lengths"] = b["mels"], b["mel_lengths"]
    return kw


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #


def make_cfg(OM, args):
    return OM.OmniConfig(base_vocab_size=TS_LM_CONFIG["vocab_size"], eos_id=EOS, patch_size=PATCH, merge_size=2,
                         d_vit=384, vit_layers=6, vit_heads=6, vit_d_ff=1024,
                         n_mels=80, d_audio=args.d_audio, audio_layers=args.audio_layers, audio_heads=args.audio_heads,
                         audio_d_ff=args.audio_d_ff, audio_dropout=args.audio_dropout, max_positions=1024,
                         ctc_vocab=len(S.CharVocab()) if args.ctc_weight > 0 else 0)


def save_ckpt(path: Path, model, cfg, args, step: int) -> None:
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "lm_config": TS_LM_CONFIG,
                "args": {k: v for k, v in vars(args).items() if k != "fn"}, "step": step}, path)


def load_trained(path, impl: str, device):
    """Rebuild the model from the config stored in a checkpoint; every weight comes from the file."""
    OM = _impl(impl)
    ck = torch.load(require_ckpt("omni", "final.pt", path), map_location="cpu", weights_only=False)
    cfg = OM.OmniConfig(**ck["cfg"])
    model, _ = OM.build_omni(ck["lm_config"], cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, ck.get("args", {}), OM


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #


def cmd_train(args):
    OM = _impl(args.impl)
    _seed_all(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("train needs a GPU")
    device = torch.device("cuda")
    mix = {t: w for t, w in (STAGE_MIX[args.stage] | dict(args.mix or {})).items() if w > 0}
    total_w = sum(mix.values())
    mix = {t: w / total_w for t, w in mix.items()}
    print(f"stage {args.stage} mixture: " + ", ".join(f"{t} {w:.2f}" for t, w in mix.items()), flush=True)
    need_lj = "lj" in mix
    need_f8k = any(t in mix for t in ("f8k_asr", "match", "match_text"))
    need_coco, need_text = "coco" in mix, "text" in mix
    if need_lj:
        require_file(args.lj_features, "LJSpeech features (Module 6 prepare)", "python -m nano_everything.speech.train prepare")
    if need_f8k:
        require_file(Path(args.f8k) / "meta.json", "prepared Flickr8k audio+images", PREP_HINT)
    if need_coco:
        require_file(Path(args.coco) / "train_images.npy", "prepared COCO 256 px (Module 2 prep)",
                     "python -m nano_everything.vlm.train prep --size 256 --out $NANO_DATA/vlm/coco256")
    if need_text:
        require_file(args.text_data, "tokenized TinyStories", "python -m nano_everything.core.prepare_tinystories")
    if args.init_ckpt:
        require_ckpt("omni", "final.pt", args.init_ckpt)
    else:
        require_ckpt("base", "tinystories.pt", args.lm_ckpt)
        if not args.no_vlm_init:
            require_ckpt("vlm", "final.pt", args.vlm_ckpt)
        require_ckpt("speech", "asr.pt", args.asr_ckpt)
    out = Path(args.out) if "/" in args.out else run_dir("omni", args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = _tok()

    if args.init_ckpt:
        model, cfg, _, _ = load_trained(args.init_ckpt, args.impl, device)
        model.train()
        print(f"initialised from {args.init_ckpt}", flush=True)
    else:
        cfg = make_cfg(OM, args)
        model, rep = OM.build_omni(TS_LM_CONFIG, cfg, lm_checkpoint=str(args.lm_ckpt),
                                  vlm_checkpoint=None if args.no_vlm_init else str(args.vlm_ckpt),
                                  asr_checkpoint=str(args.asr_ckpt), device=device)
        print(f"init: LM from base {rep.lm_loaded}; {rep.vision_loaded} vision tensors from the VLM; "
              f"{rep.audio_loaded} audio tensors from the ASR encoder; {rep.notes}", flush=True)
    n_params = {k: sum(p.numel() for p in m.parameters()) / 1e6 for k, m in
                (("lm", model.lm), ("vit", model.vit), ("merger", model.merger), ("audio", model.audio))}
    print("params (M): " + ", ".join(f"{k} {v:.1f}" for k, v in n_params.items()), flush=True)

    lj = LJData(Path(args.lj_features), tok) if need_lj else None
    f8k = F8kData(Path(args.f8k)) if need_f8k else None
    coco = CaptionData(Path(args.coco), "train") if need_coco else None
    text = np.load(args.text_data, mmap_mode="r") if need_text else None
    batches = Batches(OM, cfg, tok, lj, f8k, coco, text, args, args.seed)
    stop = threading.Event()
    queues = {}
    for t in mix:
        queues[t] = Queue(maxsize=6)
        for w in range(args.loader_threads):
            threading.Thread(target=_prefetch, args=(batches, t, queues[t], stop), daemon=True).start()

    lm_params = list(model.lm.parameters())
    enc_params = [p for n, p in model.named_parameters() if not n.startswith("lm.")]
    train_lm = args.stage == "B"
    for p in lm_params:
        p.requires_grad_(train_lm)
    groups = [{"params": enc_params, "lr": args.lr}]
    if train_lm:
        groups.append({"params": lm_params, "lr": args.lr_lm})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    aug_gen = torch.Generator().manual_seed(args.seed + 7)
    mix_rng = random.Random(args.seed)
    tasks, weights = list(mix), [mix[t] for t in mix]
    json.dump({k: v for k, v in vars(args).items() if k != "fn"} | {"mix": mix, "cfg": asdict(cfg)}, open(out / "config.json", "w"), indent=1)
    log = open(out / "log.csv", "a")
    log.write("step,task,loss,lr_enc,lr_lm,sec\n")
    running = {t: [] for t in tasks}
    running_ctc: list[float] = []
    t0 = time.time()
    model.train()
    for step in range(args.steps):
        lr_enc = lr_cosine_schedule(step, args.lr, args.lr * 0.1, args.warmup, args.steps)
        lr_lm = lr_cosine_schedule(step, args.lr_lm, args.lr_lm * 0.1, args.warmup, args.steps) if train_lm else 0.0
        opt.param_groups[0]["lr"] = lr_enc
        if train_lm:
            opt.param_groups[1]["lr"] = lr_lm
        task = mix_rng.choices(tasks, weights)[0]
        b = to_device(queues[task].get(), device, True, aug_gen, args.specaug)
        aux: dict = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(b["ids"], aux=aux, **forward_batch(model, b))
        loss = OM.OmniModel.loss(logits, b["labels"])
        if args.ctc_weight > 0 and "chars" in b:
            # auxiliary CTC (Module 6's loss) on the encoder features: keeps the encoder a transcriber while the LM learns to read it
            lp = model.audio.ctc_log_probs(aux["audio_hidden"])
            ctc = F.ctc_loss(lp.transpose(0, 1), b["chars"], aux["audio_lengths"], b["char_lengths"], blank=0, reduction="mean", zero_infinity=True)
            running_ctc.append(ctc.item())
            loss = loss + args.ctc_weight * ctc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        running[task].append(loss.item())
        if step % args.log_every == 0 or step == args.steps - 1:
            means = " ".join(f"{t} {np.mean(v[-50:]):.3f}" for t, v in running.items() if v)
            if running_ctc:
                means += f" ctc {np.mean(running_ctc[-50:]):.3f}"
            print(f"step {step:6d} [{task:10s}] loss {loss.item():.4f} | {means} | lr {lr_enc:.1e}/{lr_lm:.1e} {time.time() - t0:6.0f}s", flush=True)
            log.write(f"{step},{task},{loss.item():.5f},{lr_enc:.3e},{lr_lm:.3e},{time.time() - t0:.0f}\n")
            log.flush()
        if args.save_every and step and step % args.save_every == 0:
            save_ckpt(out / "ckpt.pt", model, cfg, args, step)
    stop.set()
    save_ckpt(out / "final.pt", model, cfg, args, args.steps)
    print(f"saved {out / 'final.pt'} after {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #


def _ragged_prefix(OM, cfg, prompt: list[int], n_audio: list[int], n_image: int):
    prefixes = [OM.build_prefix(cfg, prompt, n, n_image) for n in n_audio]
    pl = torch.tensor([len(p) for p in prefixes])
    ids = torch.full((len(prefixes), int(pl.max())), EOS, dtype=torch.long)
    for b, p in enumerate(prefixes):
        ids[b, :len(p)] = torch.tensor(p)
    return ids, pl


@torch.no_grad()
def transcribe_mels(model, OM, cfg, tok, mels: list[torch.Tensor], device, max_new_tokens: int, batch: int = 32) -> list[str]:
    out = []
    p_asr = tok.encode(PROMPT_ASR)
    for s in range(0, len(mels), batch):
        chunk = mels[s:s + batch]
        m, n = _pad_mels(chunk)
        ids, pl = _ragged_prefix(OM, cfg, p_asr, [OM.audio_token_count(int(x)) for x in n], 0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            gen = model.generate(ids.to(device), pl.to(device), max_new_tokens=max_new_tokens,
                                 mels=m.to(device).float(), mel_lengths=n.to(device))
        out += [S.normalize_text(tok.decode(g)) for g in gen]
    return out


@torch.no_grad()
def caption_images(model, OM, cfg, tok, images: torch.Tensor, device, max_new_tokens: int, batch: int = 128,
                   temperature: float = 0.0, top_p: float = 1.0) -> list[str]:
    out = []
    p_cap = tok.encode(PROMPT_CAPTION)
    for s in range(0, images.shape[0], batch):
        imgs = center_crop(images[s:s + batch], CROP).to(device)
        ids, pl = _ragged_prefix(OM, cfg, p_cap, [0] * imgs.shape[0], N_IMG_TOK)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            patches, _ = V.patchify_batch(V.normalize_uint8_batch(imgs), PATCH)
            gen = model.generate(ids.to(device), pl.to(device), max_new_tokens=max_new_tokens, temperature=temperature,
                                 top_p=top_p, patches=patches, grid=GRID)
        out += [tok.decode(g).strip() for g in gen]
    return out


@torch.no_grad()
def match_scores(model, OM, batches: Batches, pairs, device, typed: bool = False, batch: int = 64) -> torch.Tensor:
    """logp(yes) - logp(no) for (image, wav, label) pairs; ``typed`` scores the caption as text instead."""
    scores = []
    for s in range(0, len(pairs), batch):
        b = batches.match_text_batch(0, pairs=pairs[s:s + batch]) if typed else batches.match_batch(0, pairs=pairs[s:s + batch])
        b = to_device(b, device, False, None, False)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lp = model.answer_logprobs(b["ids"], b["prefix_lengths"].to(device), batches.yes + batches.no, **forward_batch(model, b))
        scores.append((lp[:, 0] - lp[:, 1]).float().cpu())
    return torch.cat(scores)


def _auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).float().mean() + 0.5 * (pos[:, None] == neg[None, :]).float().mean())


@torch.no_grad()
def cmd_eval(args):
    set_threads()
    _seed_all(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("eval needs a GPU (thousands of generations); use omni_play for a CPU demo")
    device = torch.device("cuda")
    model, cfg, targs, OM = load_trained(args.ckpt, args.impl, device)
    tok = _tok()
    res: dict = {"ckpt": str(args.ckpt)}
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    # 1. LJSpeech WER on Module 6's 504 held-out clips (greedy)
    if "lj" in args.parts and Path(args.lj_features).exists():
        lj = LJData(Path(args.lj_features), tok)
        idx = lj.val_idx[: args.max_lj]
        hyps = transcribe_mels(model, OM, cfg, tok, [lj.mel(i) for i in idx], device, args.max_new_tokens)
        refs = [lj.texts[i] for i in idx]
        res["lj"] = {"clips": len(idx), "wer": S.word_error_rate(hyps, refs),
                     "cer": sum(S.edit_distance(list(h), list(r)) for h, r in zip(hyps, refs)) / sum(len(r) for r in refs),
                     "examples": [{"id": lj.ids[i], "ref": r, "hyp": h} for i, r, h in list(zip(idx, refs, hyps))[:8]]}
        print(f"LJSpeech  {len(idx)} clips  WER {res['lj']['wer']:.3f}  CER {res['lj']['cer']:.3f}   ({time.time() - t0:.0f}s)", flush=True)

    f8k = F8kData(Path(args.f8k)) if Path(args.f8k, "meta.json").exists() else None
    # 2. spoken Flickr8k captions (test split, 183 crowd speakers) → WER
    if "f8k_asr" in args.parts and f8k is not None:
        js = [j for j in f8k.wav_split["test"] if f8k.mel_offsets[j + 1] - f8k.mel_offsets[j] <= MAX_AUDIO_SECONDS * 100]
        js = list(rng.choice(js, size=min(args.max_f8k_asr, len(js)), replace=False))
        hyps = transcribe_mels(model, OM, cfg, tok, [f8k.mel(j) for j in js], device, args.max_new_tokens)
        refs = [f8k.wav_text(j) for j in js]
        res["f8k_asr"] = {"clips": len(js), "wer": S.word_error_rate(hyps, refs),
                          "examples": [{"wav": f8k.wavs[j][0], "ref": r, "hyp": h} for j, r, h in list(zip(js, refs, hyps))[:8]]}
        print(f"Flickr8k spoken captions  {len(js)} clips  WER {res['f8k_asr']['wer']:.3f}   ({time.time() - t0:.0f}s)", flush=True)

    # 3. COCO captions → BLEU against 5 references (Module 2's metric and data)
    if "coco" in args.parts and Path(args.coco, "val_images.npy").exists():
        coco = CaptionData(Path(args.coco), "val")
        n = min(args.max_coco, len(coco.meta["files"]))
        imgs = torch.from_numpy(np.stack([coco.images[i] for i in range(n)]))
        hyps_txt = caption_images(model, OM, cfg, tok, imgs, device, args.max_new_tokens)
        hyps = [V.simple_word_tokens(t) for t in hyps_txt]
        refs = [[V.simple_word_tokens(c) for c in coco.meta["captions"][i]] for i in range(n)]
        bleu = V.corpus_bleu(hyps, refs)
        res["coco"] = {"images": n, **{k: bleu[k] for k in ("bleu1", "bleu2", "bleu3", "bleu4", "bp")},
                       "distinct": len(set(hyps_txt)) / n, "mean_len": sum(map(len, hyps)) / n,
                       "examples": [{"file": coco.meta["files"][i], "hyp": hyps_txt[i], "ref": coco.meta["captions"][i][0]} for i in range(8)]}
        print(f"COCO  {n} images  BLEU-1 {bleu['bleu1']:.3f}  BLEU-4 {bleu['bleu4']:.3f}  distinct {res['coco']['distinct']:.2f}   ({time.time() - t0:.0f}s)", flush=True)

    # 4. the joint task: does the spoken caption describe the picture?
    if "match" in args.parts and f8k is not None:
        batches = Batches(OM, cfg, tok, None, f8k, None, None, targs_ns(targs), args.seed)
        pairs = batches.match_pairs(args.max_match, "test", np.random.default_rng(args.seed))
        labels = torch.tensor([y for _, _, y in pairs])
        sc = match_scores(model, OM, batches, pairs, device)
        m = {"pairs": len(pairs), "acc": OM.match_accuracy(sc, labels), "auc": _auc(sc, labels)}
        # controls: swap the OTHER modality for a random one → the label is unrecoverable → chance
        r2 = np.random.default_rng(args.seed + 1)
        pool_i, pool_w = f8k.img_split["test"], f8k.wav_split["test"]
        swapped_img = [(int(r2.choice(pool_i)), j, y) for _, j, y in pairs]
        swapped_aud = [(i, int(r2.choice(pool_w)), y) for i, _, y in pairs]
        m["acc_audio_only"] = OM.match_accuracy(match_scores(model, OM, batches, swapped_img, device), labels)
        m["acc_image_only"] = OM.match_accuracy(match_scores(model, OM, batches, swapped_aud, device), labels)
        # the typed-caption control: same words, text instead of speech
        sct = match_scores(model, OM, batches, pairs, device, typed=True)
        m["acc_typed_caption"] = OM.match_accuracy(sct, labels)
        m["auc_typed_caption"] = _auc(sct, labels)
        # human-judged pairs (Hodosh et al. expert annotations): hard negatives from retrieval
        ex_pos = [(i, j, 1) for i, j, s in f8k.expert if min(s) >= 3]
        ex_neg = [(i, j, 0) for i, j, s in f8k.expert if max(s) <= 2]
        r3 = np.random.default_rng(args.seed + 2)
        ex_neg = [ex_neg[k] for k in r3.choice(len(ex_neg), size=min(len(ex_pos), len(ex_neg)), replace=False)]
        ex = ex_pos + ex_neg
        exl = torch.tensor([y for _, _, y in ex])
        sce = match_scores(model, OM, batches, ex, device)
        m["expert"] = {"pairs": len(ex), "positives": len(ex_pos), "acc": OM.match_accuracy(sce, exl), "auc": _auc(sce, exl),
                       "acc_typed_caption": OM.match_accuracy(match_scores(model, OM, batches, ex, device, typed=True), exl)}
        res["match"] = m
        print(f"match  {len(pairs)} pairs  acc {m['acc']:.3f} (auc {m['auc']:.3f}) | audio-only {m['acc_audio_only']:.3f} "
              f"image-only {m['acc_image_only']:.3f} | typed caption {m['acc_typed_caption']:.3f} | "
              f"expert-judged {m['expert']['pairs']} pairs acc {m['expert']['acc']:.3f} (typed {m['expert']['acc_typed_caption']:.3f})   ({time.time() - t0:.0f}s)", flush=True)

    # 5. did the LM forget how to write? TinyStories perplexity (base LM: 3.57 in Module 2's measurement)
    if "text" in args.parts and Path(args.text_valid).exists():
        valid = np.load(args.text_valid, mmap_mode="r")
        res["text_ppl"] = _text_ppl(model.lm, valid, device, 256, 256, args.seed)
        print(f"TinyStories text perplexity {res['text_ppl']:.2f}", flush=True)

    res["seconds"] = time.time() - t0
    out = Path(args.out) if args.out else Path(args.ckpt).with_name("eval.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"wrote {out}")


def targs_ns(targs: dict) -> argparse.Namespace:
    d = dict(max_cap=40, batch_audio=32, batch_image=96, batch_match=48, batch_text=64, text_seq_len=128)
    d.update({k: v for k, v in (targs or {}).items() if k in d})
    return argparse.Namespace(**d)


# --------------------------------------------------------------------------- #


class _MixAction(argparse.Action):
    def __call__(self, parser, ns, values, option_string=None):
        d = {}
        for v in values:
            k, w = v.split("=")
            if k not in TASKS:
                parser.error(f"unknown task {k!r}; tasks: {', '.join(TASKS)}")
            d[k] = float(w)
        setattr(ns, self.dest, d)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    fmt = dict(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    IMPL_HELP = "which implementation to run: reference or skeleton (yours)"
    help_text = ("extract flickr_audio.tar.gz (Harwath & Glass; sls.csail.mit.edu/downloads/flickraudio) to <raw>/flickr_audio/ "
                 "and Flickr8k_Dataset.zip + Flickr8k_text.zip (Hodosh et al.) to <raw>/flickr8k/")

    pp = sub.add_parser("prep", help="Flickr8k spoken captions + images → mels, image memmap, tokenized captions", **fmt)
    pp.add_argument("--raw", default=str(F8K_RAW), help="directory holding flickr_audio/ and flickr8k/ (extracted)")
    pp.add_argument("--out", default=str(F8K), help="output directory")
    pp.add_argument("--size", type=int, default=IMG_SIZE, help="images: short side resized to this, center-cropped square")
    pp.add_argument("--workers", type=int, default=32, help="processes for image decoding and wav reading")
    pp.add_argument("--max-wavs", type=int, default=0, help="cap on spoken captions (debugging; 0 = all 40,000)")
    pp.add_argument("--force", action="store_true", help="redo the image memmap even if present")
    pp.set_defaults(fn=cmd_prep, help_text=help_text)

    pt = sub.add_parser("train", help="stage A (LM frozen) or stage B (joint + text replay)", **fmt)
    pt.add_argument("--stage", choices=["A", "B"], required=True, help="A: encoders + projectors only; B: everything")
    pt.add_argument("--out", default="stageA", help="run name under $NANO_DATA/omni/runs/, or a full path")
    pt.add_argument("--impl", default="reference", help=IMPL_HELP)
    pt.add_argument("--steps", type=int, default=3000, help="optimisation steps")
    pt.add_argument("--warmup", type=int, default=200, help="linear warmup steps")
    pt.add_argument("--lr", type=float, default=5e-4, help="peak lr of the encoders and projectors (cosine to 10%)")
    pt.add_argument("--lr-lm", type=float, default=5e-5, help="peak LM lr (stage B only)")
    pt.add_argument("--mix", nargs="*", action=_MixAction, default=None, metavar="TASK=W",
                    help=f"override mixture weights, e.g. --mix match=0.3 text=0.2; tasks: {', '.join(TASKS)}; "
                         f"stage defaults: {STAGE_MIX}")
    pt.add_argument("--batch-audio", type=int, default=32, help="clips per audio→text step")
    pt.add_argument("--batch-image", type=int, default=96, help="images per caption step")
    pt.add_argument("--batch-match", type=int, default=48, help="pairs per matching step")
    pt.add_argument("--batch-text", type=int, default=64, help="windows per text-replay step")
    pt.add_argument("--text-seq-len", type=int, default=128, help="tokens per text-replay window")
    pt.add_argument("--max-cap", type=int, default=60, help="target truncation length in tokens")
    pt.add_argument("--specaug", type=int, default=1, help="SpecAugment on training audio (1/0)")
    pt.add_argument("--ctc-weight", type=float, default=0.0, help="weight of the auxiliary CTC loss on the audio encoder (0 = off; "
                    "needs the encoder to carry Module 6's CTC head, which --ctc-weight > 0 at stage A sets up)")
    pt.add_argument("--loader-threads", type=int, default=2, help="prefetch threads per task")
    pt.add_argument("--d-audio", type=int, default=384, help="audio encoder width (Module 6's ASR: 384)")
    pt.add_argument("--audio-layers", type=int, default=8, help="audio encoder depth (Module 6's ASR: 8)")
    pt.add_argument("--audio-heads", type=int, default=6, help="audio encoder heads")
    pt.add_argument("--audio-d-ff", type=int, default=1536, help="audio encoder SwiGLU hidden size")
    pt.add_argument("--audio-dropout", type=float, default=0.1, help="dropout inside the audio encoder")
    pt.add_argument("--init-ckpt", default=None, help="continue from an omni checkpoint (stage B starts from stage A's final.pt)")
    pt.add_argument("--lm-ckpt", default=str(BASE_CKPT), help="base TinyStories LM checkpoint")
    pt.add_argument("--vlm-ckpt", default=str(VLM_CKPT), help="Module 2 VLM checkpoint (ViT + merger init)")
    pt.add_argument("--no-vlm-init", action="store_true", help="random ViT/merger instead of the Module 2 weights")
    pt.add_argument("--asr-ckpt", default=str(ASR_CKPT), help="Module 6 ASR checkpoint (audio blocks + mel stats init)")
    pt.add_argument("--lj-features", default=str(LJ_FEATURES), help="Module 6's precomputed LJSpeech features")
    pt.add_argument("--f8k", default=str(F8K), help="prepared Flickr8k directory (prep)")
    pt.add_argument("--coco", default=str(COCO), help="Module 2's prepared COCO at 256 px")
    pt.add_argument("--text-data", default=str(TEXT_TRAIN), help="tokenized TinyStories stream for text replay")
    pt.add_argument("--log-every", type=int, default=50, help="print / log.csv interval")
    pt.add_argument("--save-every", type=int, default=1000, help="ckpt.pt interval (0 = only final.pt)")
    pt.add_argument("--seed", type=int, default=0, help="seed for init, data order and augmentation")
    pt.set_defaults(fn=cmd_train)

    pe = sub.add_parser("eval", help="WER / BLEU / matching accuracy with controls (GPU)", **fmt)
    pe.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="trained omni checkpoint")
    pe.add_argument("--impl", default="reference", help=IMPL_HELP)
    pe.add_argument("--parts", nargs="+", default=["lj", "f8k_asr", "coco", "match", "text"],
                    help="which evaluations to run")
    pe.add_argument("--max-lj", type=int, default=504, help="LJSpeech held-out clips")
    pe.add_argument("--max-f8k-asr", type=int, default=1000, help="spoken Flickr8k test captions to transcribe")
    pe.add_argument("--max-coco", type=int, default=5000, help="COCO val images to caption")
    pe.add_argument("--max-match", type=int, default=2000, help="balanced (image, spoken caption) test pairs")
    pe.add_argument("--max-new-tokens", type=int, default=60, help="generation cap")
    pe.add_argument("--lj-features", default=str(LJ_FEATURES), help="Module 6's precomputed LJSpeech features")
    pe.add_argument("--f8k", default=str(F8K), help="prepared Flickr8k directory")
    pe.add_argument("--coco", default=str(COCO), help="Module 2's prepared COCO at 256 px")
    pe.add_argument("--text-valid", default=str(TEXT_VALID), help="tokenized TinyStories validation stream")
    pe.add_argument("--out", default=None, help="where to write the JSON (default: eval.json next to the checkpoint)")
    pe.add_argument("--seed", type=int, default=0, help="seed for pair sampling")
    pe.set_defaults(fn=cmd_eval)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
