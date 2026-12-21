"""Speech models on top of the base Transformer blocks: ASR with CTC, and TTS as its mirror.

Reference solution for ``modules/06_speech/README.md``. Pure PyTorch; ``torchaudio`` is used
only in the tests, as the oracle the from-scratch pieces are checked against.

  §1  front end      framing, STFT, mel filterbank, log-mel, windowed-sinc resampling
  §2  text targets   normalisation and a character vocabulary with a CTC blank
  §3  ASR encoder    conv subsampling + bidirectional pre-norm blocks (RMSNorm/SwiGLU/RoPE)
  §4  CTC            the forward algorithm in log space, greedy and prefix-beam decoding
  §5  SpecAugment    time/frequency masking; word error rate
  §6  TTS            decoder-only text→mel with a stop token, Griffin-Lim vocoder, round trip

Every tensor convention is spelled out in the docstrings: waveforms ``(B, N)`` float in
[-1, 1]; spectrograms ``(B, F, T)`` with frequency first like torchaudio; model inputs
``(B, T, F)`` time first like the Transformer.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nano_everything.core.modules import (
    Linear,
    RMSNorm,
    RotaryPositionalEmbedding,
    SwiGLU,
    scaled_dot_product_attention,
)

# --------------------------------------------------------------------------- #
# §1  Audio front end
# --------------------------------------------------------------------------- #


def hann_window(n: int, device=None) -> torch.Tensor:
    """Periodic Hann window ``0.5 - 0.5 cos(2πk/n)``, k = 0..n-1 (``torch.hann_window`` default)."""
    k = torch.arange(n, device=device, dtype=torch.float32)
    return 0.5 - 0.5 * torch.cos(2 * math.pi * k / n)


def frame_signal(wav: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    """``(B, N)`` → ``(B, T, n_fft)`` frames, centred: reflect-pad ``n_fft // 2`` on both
    sides first (so frame ``t`` is centred on sample ``t * hop``), then
    ``T = 1 + N // hop`` frames."""
    pad = n_fft // 2
    x = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    return x.unfold(-1, n_fft, hop)


def stft_magnitude(wav: torch.Tensor, n_fft: int, hop: int, power: float = 2.0) -> torch.Tensor:
    """Power (``power=2``) or magnitude (``power=1``) spectrogram ``(B, n_fft//2 + 1, T)``.

    Matches ``torchaudio.transforms.Spectrogram(n_fft, hop_length=hop, power=power)``:
    centred reflect padding, periodic Hann window of length ``n_fft``, one-sided rFFT.
    """
    frames = frame_signal(wav, n_fft, hop) * hann_window(n_fft, wav.device)
    spec = torch.fft.rfft(frames, dim=-1)              # (B, T, F) complex
    mag = spec.abs()
    if power != 1.0:
        mag = mag.pow(power)
    return mag.transpose(-1, -2)


def hz_to_mel(f: torch.Tensor) -> torch.Tensor:
    """HTK mel scale: ``2595 log10(1 + f / 700)``."""
    return 2595.0 * torch.log10(1.0 + f / 700.0)


def mel_to_hz(m: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(n_freqs: int, n_mels: int, sample_rate: int, f_min: float = 0.0,
                   f_max: float | None = None) -> torch.Tensor:
    """Triangular mel filters ``(n_freqs, n_mels)`` (``torchaudio.functional.melscale_fbanks``
    with ``mel_scale="htk"``, ``norm=None``).

    ``n_mels + 2`` points equally spaced in mel between ``f_min`` and ``f_max``
    (default ``sample_rate / 2``); filter ``i`` rises linearly from point ``i`` to
    ``i+1`` and falls to ``i+2``; evaluated at the ``n_freqs`` FFT bin centres
    ``linspace(0, sample_rate/2, n_freqs)``.
    """
    f_max = f_max or sample_rate / 2.0
    freqs = torch.linspace(0, sample_rate / 2.0, n_freqs)
    mel_pts = torch.linspace(hz_to_mel(torch.tensor(f_min)), hz_to_mel(torch.tensor(f_max)), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)                         # (n_mels + 2,)
    diff = hz_pts[1:] - hz_pts[:-1]                     # (n_mels + 1,)
    slopes = hz_pts[None, :] - freqs[:, None]           # (n_freqs, n_mels + 2)
    down = -slopes[:, :-2] / diff[:-1]                  # rising edge
    up = slopes[:, 2:] / diff[1:]                       # falling edge
    return torch.clamp(torch.min(down, up), min=0.0)


def log_mel_spectrogram(wav: torch.Tensor, sample_rate: int, n_fft: int, hop: int, n_mels: int,
                        f_min: float = 0.0, f_max: float | None = None, eps: float = 1e-5) -> torch.Tensor:
    """``(B, N)`` → ``(B, n_mels, T)`` natural-log mel power spectrogram, ``log(max(mel, eps))``."""
    spec = stft_magnitude(wav, n_fft, hop, power=2.0)   # (B, F, T)
    fb = mel_filterbank(n_fft // 2 + 1, n_mels, sample_rate, f_min, f_max).to(wav.device)
    mel = torch.einsum("bft,fm->bmt", spec, fb)
    return torch.log(mel.clamp_min(eps))


def resample(wav: torch.Tensor, orig_sr: int, new_sr: int, lowpass_filter_width: int = 6,
             rolloff: float = 0.99) -> torch.Tensor:
    """Windowed-sinc polyphase resampling of ``(B, N)`` (the algorithm behind
    ``torchaudio.functional.resample`` with ``resampling_method="sinc_interp_hann"``;
    must match it to 1e-5).

    Reduce the rates by their gcd to ``orig, new``: one block is ``orig`` input samples =
    ``new`` output samples, and time is measured in blocks, so input sample ``k`` sits at
    ``k / orig`` and output sample ``i`` at ``i / new``. ``base_freq = min(orig, new) *
    rolloff`` is the low-pass cutoff in these units and ``width = ceil(lowpass_filter_width
    * orig / base_freq)`` the kernel half-width in input samples. Output phase
    ``i = 0..new-1`` uses the taps ``k = -width, ..., width + orig - 1`` (``W = 2*width +
    orig`` of them). Tap ``k`` of phase ``i`` sits at ``t = base_freq * (k / orig - i / new)``
    (tap time MINUS output time, so the phase offset is subtracted), clamped to
    ``[-lowpass_filter_width, lowpass_filter_width]``; its weight is
    ``sinc(t) * cos^2(pi * t / (2 * lowpass_filter_width)) * base_freq / orig`` with
    ``sinc(t) = sin(pi t) / (pi t)``, ``sinc(0) = 1`` (the ``cos^2`` is a Hann window over
    the clamped support, so taps beyond it get weight 0). Stack the phases into a
    ``(new, 1, W)`` conv kernel; pad the input by ``width`` left and ``width + orig`` right;
    ``conv1d`` with ``stride=orig`` → ``(B, new, blocks)``; interleave the phases
    (transpose to ``(B, blocks, new)``, flatten); trim to ``ceil(new * N / orig)`` samples.
    """
    if orig_sr == new_sr:
        return wav
    g = math.gcd(orig_sr, new_sr)
    orig, new = orig_sr // g, new_sr // g
    base_freq = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    idx = torch.arange(-width, width + orig, device=wav.device, dtype=torch.float32)[None, None] / orig
    t = torch.arange(0, -new, -1, device=wav.device, dtype=torch.float32)[:, None, None] / new + idx
    t = (t * base_freq).clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    kernels = torch.where(t == 0, torch.tensor(1.0, device=wav.device), torch.sin(t) / t) * window
    kernels = kernels * (base_freq / orig)                           # (new, 1, W)
    b, n = wav.shape
    x = F.pad(wav.unsqueeze(1), (width, width + orig))
    y = F.conv1d(x, kernels, stride=orig)                            # (B, new, T)
    y = y.transpose(1, 2).reshape(b, -1)
    return y[:, : math.ceil(new * n / orig)]


# --------------------------------------------------------------------------- #
# §2  Text targets
# --------------------------------------------------------------------------- #


def normalize_text(s: str) -> str:
    """Lower-case; map curly quotes to ``'``; keep only ``a-z``, space and ``'``; collapse
    runs of whitespace; strip. (LJSpeech's ``normalized_transcription`` already spells out
    numbers, so this is all the normalisation needed.)"""
    s = s.lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", "").replace("\u201d", "")
    s = "".join(ch if (ch.isascii() and ch.isalpha()) or ch in " '" else " " for ch in s)
    return " ".join(s.split())


class CharVocab:
    """Characters as CTC targets. Index 0 is the CTC blank; then space, apostrophe, a-z.

    ``encode(str) -> list[int]`` (after ``normalize_text``), ``decode(ids) -> str`` (drops blanks).
    """

    BLANK = 0

    def __init__(self) -> None:
        self.symbols = ["<blank>", " ", "'"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
        self.index = {s: i for i, s in enumerate(self.symbols)}

    def __len__(self) -> int:
        return len(self.symbols)

    def encode(self, text: str) -> list[int]:
        return [self.index[ch] for ch in normalize_text(text)]

    def decode(self, ids) -> str:
        return "".join(self.symbols[int(i)] for i in ids if int(i) != self.BLANK)


# --------------------------------------------------------------------------- #
# §3  Encoder blocks (bidirectional) and the ASR model
# --------------------------------------------------------------------------- #


class Attention(nn.Module):
    """Multi-head attention with RoPE and an explicit boolean mask.

    ``forward(x (B, T, d), mask (B, 1, T, T) | None)``; ``mask[b, 0, i, j]`` is True where
    query ``i`` may attend key ``j``. The repo's ``MultiHeadSelfAttention`` hard-codes the
    causal mask, so ASR (bidirectional, padded) and TTS (causal + padded) need this one.
    Uses the repo's ``Linear``, ``RotaryPositionalEmbedding`` and
    ``scaled_dot_product_attention``.
    """

    def __init__(self, d_model: int, num_heads: int, rope: RotaryPositionalEmbedding | None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.output_proj = Linear(d_model, d_model)
        self.rope = rope

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.num_heads
        q = self.q_proj(x).view(b, t, h, -1).transpose(1, 2)   # (B, H, T, d)
        k = self.k_proj(x).view(b, t, h, -1).transpose(1, 2)
        v = self.v_proj(x).view(b, t, h, -1).transpose(1, 2)
        if self.rope is not None:
            pos = torch.arange(t, device=x.device)
            q, k = self.rope(q, pos), self.rope(k, pos)
        out = scaled_dot_product_attention(q, k, v, mask)
        return self.output_proj(out.transpose(1, 2).reshape(b, t, -1))


class Block(nn.Module):
    """Pre-norm block: ``x + attn(ln1(x), mask)``, ``x + ffn(ln2(x))`` with RMSNorm and SwiGLU."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, rope: RotaryPositionalEmbedding | None,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = Attention(d_model, num_heads, rope)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), mask))
        return x + self.drop(self.ffn(self.ln2(x)))


def padding_mask(lengths: torch.Tensor, t: int) -> torch.Tensor:
    """``(B,) lengths`` → bool ``(B, 1, 1, t)``: True at valid key positions ``j < lengths[b]``."""
    ar = torch.arange(t, device=lengths.device)
    return (ar[None, :] < lengths[:, None])[:, None, None, :]


class ConvSubsample(nn.Module):
    """Two ``Conv2d(k=3, stride=2, pad=1)`` layers over ``(B, 1, T, F)``, each followed by SiLU,
    → 4x fewer frames and mel bins ``(B, C, T', F')``; then permute to ``(B, T', C, F')``,
    flatten channels×bins and ``proj`` (no activation after it) into ``d_model``.
    ``out_length(L) = ceil(ceil(L/2)/2)``."""

    def __init__(self, n_mels: int, d_model: int, channels: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        f_out = (n_mels + 1) // 2
        f_out = (f_out + 1) // 2
        self.proj = Linear(channels * f_out, d_model)

    @staticmethod
    def out_length(lengths: torch.Tensor) -> torch.Tensor:
        return (((lengths + 1) // 2) + 1) // 2

    def forward(self, mels: torch.Tensor) -> torch.Tensor:
        # mels: (B, T, F) → (B, T/4, d_model)
        x = F.silu(self.conv1(mels.unsqueeze(1)))
        x = F.silu(self.conv2(x))                     # (B, C, T', F')
        b, c, t, f = x.shape
        return self.proj(x.permute(0, 2, 1, 3).reshape(b, t, c * f))


class ASRModel(nn.Module):
    """Mel frames → per-frame log-probabilities over the character vocabulary (CTC head).

    ``forward(mels (B, T, F), lengths (B,)) -> (log_probs (B, T', V), out_lengths (B,))``:
    subsample (then dropout), run bidirectional blocks with the padding mask built from
    ``out_lengths = ConvSubsample.out_length(lengths)``, final RMSNorm, ``Linear(d_model, V)``,
    ``log_softmax`` in float32. Padded frames must not influence valid frames (the test
    checks this).
    """

    def __init__(self, n_mels: int = 80, vocab_size: int = 29, d_model: int = 256, num_layers: int = 6,
                 num_heads: int = 4, d_ff: int = 1024, max_len: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.subsample = ConvSubsample(n_mels, d_model)
        rope = RotaryPositionalEmbedding(10000.0, d_model // num_heads, max_len)
        self.blocks = nn.ModuleList(Block(d_model, num_heads, d_ff, rope, dropout) for _ in range(num_layers))
        self.ln_final = RMSNorm(d_model)
        self.head = Linear(d_model, vocab_size)
        self.drop = nn.Dropout(dropout)

    def forward(self, mels: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.drop(self.subsample(mels))
        out_len = ConvSubsample.out_length(lengths).clamp(max=x.shape[1])
        mask = padding_mask(out_len, x.shape[1])
        for blk in self.blocks:
            x = blk(x, mask)
        logits = self.head(self.ln_final(x))
        return F.log_softmax(logits.float(), dim=-1), out_len


# --------------------------------------------------------------------------- #
# §4  CTC
# --------------------------------------------------------------------------- #


def ctc_loss(log_probs: torch.Tensor, targets: torch.Tensor, input_lengths: torch.Tensor,
             target_lengths: torch.Tensor, blank: int = 0) -> torch.Tensor:
    """CTC negative log-likelihood per sequence, ``(B,)``, by the forward algorithm.

    ``log_probs (T, B, C)`` log-softmaxed; ``targets (B, S)`` padded; lengths ``(B,)``.
    Extended label ``l' = [blank, y1, blank, y2, ..., yS, blank]`` (length ``2S+1``).
    In log space, ``α_0 = [lp_0(blank), lp_0(y1), -inf, ...]`` and for t ≥ 1
    ``α_t(s) = logsumexp(α_{t-1}(s), α_{t-1}(s-1), α_{t-1}(s-2) if l'_s ≠ blank and
    l'_s ≠ l'_{s-2}) + lp_t(l'_s)``. Loss ``= -logsumexp(α_{T_b-1}(2S_b), α_{T_b-1}(2S_b-1))``,
    reading ``α`` at each sequence's own final frame. Must match
    ``torch.nn.functional.ctc_loss(reduction="none")`` to 1e-4.
    """
    t_max, b, c = log_probs.shape
    s_max = targets.shape[1]
    l_len = 2 * s_max + 1
    # A large finite negative stands in for -inf: logsumexp over an all--inf row has a NaN
    # gradient, and the padded states of short targets are exactly such rows.
    NEG = -1e20
    neg = torch.tensor(NEG, device=log_probs.device)
    ext = torch.full((b, l_len), blank, dtype=torch.long, device=log_probs.device)
    ext[:, 1::2] = targets
    skip_ok = torch.zeros(b, l_len, dtype=torch.bool, device=log_probs.device)
    skip_ok[:, 2:] = (ext[:, 2:] != blank) & (ext[:, 2:] != ext[:, :-2])
    lp_ext = log_probs.gather(2, ext.unsqueeze(0).expand(t_max, -1, -1))  # (T, B, 2S+1)

    alpha = torch.full((b, l_len), NEG, device=log_probs.device)
    alpha[:, 0] = lp_ext[0, :, 0]
    alpha[:, 1] = lp_ext[0, :, 1]
    final = torch.full((b,), NEG, device=log_probs.device)
    last_idx = 2 * target_lengths                      # final blank; last_idx - 1 is the final label
    for t in range(t_max):
        if t > 0:
            a1 = torch.cat([neg.expand(b, 1), alpha[:, :-1]], dim=1)
            a2 = torch.cat([neg.expand(b, 2), alpha[:, :-2]], dim=1)
            a2 = torch.where(skip_ok, a2, neg)
            alpha = torch.logsumexp(torch.stack([alpha, a1, a2]), dim=0) + lp_ext[t]
        done = input_lengths == t + 1
        if done.any():
            end = torch.logsumexp(torch.stack([alpha.gather(1, last_idx[:, None]).squeeze(1),
                                               alpha.gather(1, (last_idx - 1).clamp_min(0)[:, None]).squeeze(1)]), dim=0)
            final = torch.where(done, end, final)
    return -final


def ctc_greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor, blank: int = 0) -> list[list[int]]:
    """``(B, T, C)`` → per-sequence label lists: argmax per frame, collapse repeats, drop blanks."""
    best = log_probs.argmax(-1)
    out = []
    for b in range(best.shape[0]):
        seq, prev = [], None
        for t in range(int(lengths[b])):
            cur = int(best[b, t])
            if cur != blank and cur != prev:
                seq.append(cur)
            prev = cur
        out.append(seq)
    return out


def ctc_prefix_beam_search(log_probs: torch.Tensor, beam: int = 8, blank: int = 0) -> list[int]:
    """Prefix beam search for ONE sequence ``(T, C)`` (Graves 2012 / Hannun 2014): keep for
    each prefix two scores, ending-in-blank and ending-in-non-blank, so that repeated
    labels with and without an intervening blank are merged correctly. Returns the best
    prefix. Equals greedy decoding when the posteriors are sharply peaked."""
    t_max, c = log_probs.shape
    lp = log_probs.tolist()
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, float("-inf"))}  # prefix -> (p_blank, p_nonblank)

    def lse(*xs):
        xs = [x for x in xs if x != float("-inf")]
        if not xs:
            return float("-inf")
        m = max(xs)
        return m + math.log(sum(math.exp(x - m) for x in xs))

    for t in range(t_max):
        nxt: dict[tuple[int, ...], tuple[float, float]] = {}
        for prefix, (pb, pnb) in beams.items():
            total = lse(pb, pnb)
            for ch in range(c):
                p = lp[t][ch]
                if ch == blank:
                    ob, onb = nxt.get(prefix, (float("-inf"), float("-inf")))
                    nxt[prefix] = (lse(ob, total + p), onb)
                    continue
                new = prefix + (ch,)
                ob, onb = nxt.get(new, (float("-inf"), float("-inf")))
                if prefix and ch == prefix[-1]:
                    nxt[new] = (ob, lse(onb, pb + p))          # repeat needs a blank in between
                    ob2, onb2 = nxt.get(prefix, (float("-inf"), float("-inf")))
                    nxt[prefix] = (ob2, lse(onb2, pnb + p))    # same label again → collapses
                else:
                    nxt[new] = (ob, lse(onb, total + p))
        beams = dict(sorted(nxt.items(), key=lambda kv: -lse(*kv[1]))[:beam])
    return list(max(beams.items(), key=lambda kv: lse(*kv[1]))[0])


# --------------------------------------------------------------------------- #
# §5  SpecAugment and WER
# --------------------------------------------------------------------------- #


def spec_augment(mels: torch.Tensor, lengths: torch.Tensor, num_freq_masks: int = 2, max_freq: int = 15,
                 num_time_masks: int = 2, max_time_frac: float = 0.05,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """Mask ``num_freq_masks`` random frequency bands of width ≤ ``max_freq`` and
    ``num_time_masks`` random time spans of width ≤ ``max_time_frac * length`` per utterance
    (Park et al. 2019). ``mels (B, T, F)`` are in log-mel units; every masked cell is set to
    the mean of that utterance's valid frames ``mels[b, :lengths[b]]`` (never zero, which is
    a loud value in log-mel units: the perturbation should be "silence-like", not an
    outlier). Masks cover only frames ``< lengths[b]``; padded frames come back unchanged.
    Per utterance, with ``generator``: for each frequency mask draw ``w ~ randint(0,
    max_freq + 1)`` then ``f0 ~ randint(0, max(1, F - w))``; for each time mask
    ``w ~ randint(0, max_t + 1)`` with ``max_t = max(1, int(max_time_frac * length))`` then
    ``t0 ~ randint(0, max(1, length - w))``. Returns a copy."""
    out = mels.clone()
    b, t, f = mels.shape
    for i in range(b):
        n = int(lengths[i])
        fill = mels[i, :n].mean()
        for _ in range(num_freq_masks):
            w = int(torch.randint(0, max_freq + 1, (1,), generator=generator))
            f0 = int(torch.randint(0, max(1, f - w), (1,), generator=generator))
            out[i, :n, f0:f0 + w] = fill                  # valid frames only; padding is left alone
        max_t = max(1, int(max_time_frac * n))
        for _ in range(num_time_masks):
            w = int(torch.randint(0, max_t + 1, (1,), generator=generator))
            t0 = int(torch.randint(0, max(1, n - w), (1,), generator=generator))
            out[i, t0:t0 + w, :] = fill
    return out


def edit_distance(a: list, b: list) -> int:
    """Levenshtein distance (insertions, deletions, substitutions cost 1)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def word_error_rate(hyps: list[str], refs: list[str]) -> float:
    """Corpus WER: total word edits / total reference words."""
    edits = sum(edit_distance(h.split(), r.split()) for h, r in zip(hyps, refs))
    words = sum(len(r.split()) for r in refs)
    return edits / max(1, words)


# --------------------------------------------------------------------------- #
# §6  TTS: text → mel (decoder-only), Griffin-Lim, round trip
# --------------------------------------------------------------------------- #


class TTSModel(nn.Module):
    """Decoder-only Transformer TTS: one causal sequence ``[text chars][GO][mel chunks...]``.

    * Text: ``Embedding(vocab, d)``; ``r`` consecutive mel frames form one step
      (reduction factor), fed through a *prenet* ``Linear(F·r, d_pre) → ReLU → Dropout(0.5)
      → Linear(d_pre, d) → ReLU → Dropout(0.5)``. Prenet dropout stays ON at inference
      (Tacotron 2): it is what keeps autoregressive mel generation from collapsing.
    * Blocks: the same pre-norm RMSNorm/SwiGLU/RoPE blocks as the ASR encoder, with a
      mask = causal & key-padding (text padding is at the end of the text segment).
    * Heads on each mel step: ``mel_head → (F·r)`` (predicts the NEXT r frames) and
      ``stop_head → 1`` logit (1 at the final step).

    ``forward(text (B, S), text_lengths (B,), mel_in (B, M, F·r)) -> (mel_pred (B, M, F·r),
    stop_logits (B, M))`` where ``mel_in[:, 0]`` is the all-zero GO frame followed by the
    teacher-forced ground-truth chunks ``0..M-2``. Loss: L1 on mel + BCE on stop (positive
    weight 8, the training default, because stop=1 happens once per utterance).
    ``generate(text (1, S), max_steps, min_steps) -> mel (1, M·r, F)`` runs it
    autoregressively from the GO frame, feeding each predicted chunk back in, and stops
    after the first step whose ``sigmoid(stop) > 0.5`` once at least ``min_steps`` chunks
    exist (that chunk is kept), or after ``max_steps`` chunks; returns the generated chunks
    (GO frame dropped) reshaped to frames.
    """

    def __init__(self, vocab_size: int = 29, n_mels: int = 80, r: int = 4, d_model: int = 384,
                 num_layers: int = 6, num_heads: int = 6, d_ff: int = 1536, d_pre: int = 256,
                 max_len: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_mels, self.r = n_mels, r
        self.text_emb = nn.Embedding(vocab_size, d_model)
        self.prenet = nn.Sequential(Linear(n_mels * r, d_pre), nn.ReLU(), nn.Dropout(0.5),
                                    Linear(d_pre, d_model), nn.ReLU(), nn.Dropout(0.5))
        self.seg_emb = nn.Embedding(2, d_model)   # 0 = text, 1 = mel
        rope = RotaryPositionalEmbedding(10000.0, d_model // num_heads, max_len)
        self.blocks = nn.ModuleList(Block(d_model, num_heads, d_ff, rope, dropout) for _ in range(num_layers))
        self.ln_final = RMSNorm(d_model)
        self.mel_head = Linear(d_model, n_mels * r)
        self.stop_head = Linear(d_model, 1)

    def _prenet(self, mel_in: torch.Tensor) -> torch.Tensor:
        # prenet dropout is always active (Tacotron 2 trick), so call the modules in train mode
        was = self.prenet.training
        self.prenet.train(True)
        out = self.prenet(mel_in)
        self.prenet.train(was)
        return out

    def _run(self, text: torch.Tensor, text_lengths: torch.Tensor, mel_in: torch.Tensor) -> torch.Tensor:
        b, s = text.shape
        m = mel_in.shape[1]
        x_text = self.text_emb(text) + self.seg_emb.weight[0]
        x_mel = self._prenet(mel_in) + self.seg_emb.weight[1]
        x = torch.cat([x_text, x_mel], dim=1)                       # (B, S+M, d)
        t = s + m
        causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        valid = torch.ones(b, t, dtype=torch.bool, device=x.device)
        valid[:, :s] = torch.arange(s, device=x.device)[None] < text_lengths[:, None]
        mask = causal[None, None] & valid[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, mask)
        return self.ln_final(x[:, s:])                                # (B, M, d)

    def forward(self, text: torch.Tensor, text_lengths: torch.Tensor, mel_in: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._run(text, text_lengths, mel_in)
        return self.mel_head(h), self.stop_head(h).squeeze(-1)

    @torch.no_grad()
    def generate(self, text: torch.Tensor, max_steps: int = 250, min_steps: int = 5) -> torch.Tensor:
        b = text.shape[0]
        assert b == 1
        lengths = torch.tensor([text.shape[1]], device=text.device)
        mel_in = torch.zeros(1, 1, self.n_mels * self.r, device=text.device)
        for step in range(max_steps):
            mel_pred, stop = self.forward(text, lengths, mel_in)
            mel_in = torch.cat([mel_in, mel_pred[:, -1:]], dim=1)
            if step + 1 >= min_steps and torch.sigmoid(stop[0, -1]) > 0.5:
                break
        chunks = mel_in[:, 1:]                                        # (1, M, F·r)
        return chunks.reshape(1, -1, self.n_mels)                     # (1, M·r, F)


def mel_to_linear(mel_power: torch.Tensor, fbank: torch.Tensor) -> torch.Tensor:
    """Approximate inverse of the mel projection: ``(B, n_mels, T)`` → ``(B, F, T)`` via the
    pseudo-inverse of ``fbank (F, n_mels)``, clamped at 0 (torchaudio's ``InverseMelScale``
    solves a least-squares problem; the pinv is the closed-form version)."""
    inv = torch.linalg.pinv(fbank)                                    # (n_mels, F)
    return torch.einsum("bmt,mf->bft", mel_power, inv).clamp_min(0.0)


def griffin_lim(magnitude: torch.Tensor, n_fft: int, hop: int, n_iter: int = 32, momentum: float = 0.99,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """Griffin-Lim phase reconstruction: ``(B, F, T)`` linear magnitude → ``(B, N)`` waveform.

    Start from random phase; repeat: ``x = istft(mag·e^{iφ})``, ``S = stft(x)``, with
    fast Griffin-Lim momentum ``S ← S + momentum·(S − S_prev)`` (Perraudin 2013), then
    ``φ = angle(S)``. Uses ``torch.stft/istft`` as primitives with a periodic Hann window.
    Quality is measured by spectral convergence ``‖|S| − mag‖ / ‖mag‖``.
    """
    b, f, t = magnitude.shape
    window = hann_window(n_fft, magnitude.device)
    angles = torch.rand(b, f, t, generator=generator, device=magnitude.device) * 2 * math.pi
    angles = torch.exp(1j * angles)
    prev = torch.zeros_like(angles)
    for _ in range(n_iter):
        wav = torch.istft(magnitude * angles, n_fft, hop, window=window, length=(t - 1) * hop)
        rebuilt = torch.stft(wav, n_fft, hop, window=window, return_complex=True)
        accel = rebuilt - prev * (momentum / (1 + momentum))      # fast Griffin-Lim momentum step
        prev = rebuilt
        angles = accel / accel.abs().clamp_min(1e-16)
    return torch.istft(magnitude * angles, n_fft, hop, window=window, length=(t - 1) * hop)


def spectral_convergence(wav: torch.Tensor, target_magnitude: torch.Tensor, n_fft: int, hop: int) -> float:
    mag = stft_magnitude(wav, n_fft, hop, power=1.0)
    t = min(mag.shape[-1], target_magnitude.shape[-1])
    diff = mag[..., :t] - target_magnitude[..., :t]
    return float(diff.norm() / target_magnitude[..., :t].norm())


def log_mel_to_audio(log_mel: torch.Tensor, sample_rate: int, n_fft: int, hop: int, n_iter: int = 32,
                     generator: torch.Generator | None = None) -> torch.Tensor:
    """``(B, n_mels, T)`` log-mel power → waveform ``(B, N)``: exp, mel→linear power, sqrt to
    magnitude, Griffin-Lim."""
    fb = mel_filterbank(n_fft // 2 + 1, log_mel.shape[1], sample_rate).to(log_mel.device)
    power = mel_to_linear(torch.exp(log_mel), fb)
    return griffin_lim(power.sqrt(), n_fft, hop, n_iter=n_iter, generator=generator)
