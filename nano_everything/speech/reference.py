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
    """Periodic Hann window ``w[k] = 0.5 - 0.5 cos(2πk / n)``, ``k = 0..n-1``.

    The *periodic* form divides by ``n`` (not ``n - 1``), so the window is one period of a
    cosine and its sum over hops is constant, which is what the STFT and Griffin-Lim need.
    This is ``torch.hann_window(n)`` with its default ``periodic=True``.

    Args:
        n: window length in samples (400 for the ASR front end, 1024 for TTS).
        device: where to build the tensor.
    Returns:
        ``(n,)`` float32 window, ``w[0] = 0`` and ``w[n/2] = 1``.
    Steps:
        1. ``k = arange(n)`` as float32 on ``device``.
        2. Return ``0.5 - 0.5 * cos(2π k / n)``.
    Pitfalls:
        Dividing by ``n - 1`` gives the *symmetric* window, which fails
        ``test_hann_window_matches_torch`` at 1e-6 and breaks the spectrogram match.
    """
    k = torch.arange(n, device=device, dtype=torch.float32)
    return 0.5 - 0.5 * torch.cos(2 * math.pi * k / n)


def frame_signal(wav: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    """Slice a waveform into centred, overlapping frames of ``n_fft`` samples every ``hop``.

    "Centred" means frame ``t`` is centred on sample ``t · hop``: the signal is first
    reflect-padded by ``n_fft // 2`` on both sides, so the first frame is centred on sample
    0 and the frame count is ``T = 1 + N // hop`` (torchaudio's ``center=True`` default).

    Args:
        wav: ``(B, N)`` waveform.
        n_fft: frame length (and FFT size).
        hop: step between frame centres in samples.
    Returns:
        ``(B, T, n_fft)`` frames with ``T = 1 + N // hop``.
    Steps:
        1. ``pad = n_fft // 2``; reflect-pad ``wav`` by ``pad`` on both sides (``F.pad`` wants a
           channel axis: unsqueeze to ``(B, 1, N)``, pad, squeeze).
        2. ``unfold(-1, n_fft, hop)`` → ``(B, T, n_fft)``.
    Pitfalls:
        ``test_frame_count_and_centering`` checks ``frames[0, 10, n_fft // 2] == wav[0, 10 · hop]``:
        zero padding or no padding shifts every frame by half a window.
    """
    pad = n_fft // 2
    x = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    return x.unfold(-1, n_fft, hop)


def stft_magnitude(wav: torch.Tensor, n_fft: int, hop: int, power: float = 2.0) -> torch.Tensor:
    """Power (``power=2``) or magnitude (``power=1``) spectrogram, frequency first.

    ``|STFT|^p`` with a periodic Hann window of length ``n_fft`` and a one-sided real FFT,
    matching ``torchaudio.transforms.Spectrogram(n_fft, hop_length=hop, power=power)``.

    Args:
        wav: ``(B, N)`` waveform.
        n_fft: FFT size; the output has ``n_fft // 2 + 1`` frequency bins.
        hop: hop length in samples.
        power: 2.0 for a power spectrogram, 1.0 for magnitude.
    Returns:
        ``(B, n_fft // 2 + 1, T)`` non-negative real spectrogram, ``T = 1 + N // hop``.
    Steps:
        1. ``frames = frame_signal(wav, n_fft, hop) * hann_window(n_fft)`` → ``(B, T, n_fft)``.
        2. ``spec = torch.fft.rfft(frames, dim=-1)`` → complex ``(B, T, n_fft // 2 + 1)``.
        3. ``mag = spec.abs()``; raise to ``power`` unless ``power == 1``.
        4. Transpose the last two axes to ``(B, F, T)``.
    Pitfalls:
        Frequency first (like torchaudio), time first goes into the model later. The test
        compares both ``power`` values to 1e-4.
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
    """Inverse of :func:`hz_to_mel`: ``700 (10^(m / 2595) - 1)``."""
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(n_freqs: int, n_mels: int, sample_rate: int, f_min: float = 0.0,
                   f_max: float | None = None) -> torch.Tensor:
    """Triangular mel filters evaluated at the FFT bin centres (HTK scale, no normalisation).

    ``n_mels + 2`` points are spaced equally in *mel* between ``f_min`` and ``f_max``; filter
    ``i`` rises linearly from point ``i`` to point ``i + 1`` and falls to point ``i + 2``.
    Matches ``torchaudio.functional.melscale_fbanks(n_freqs, f_min, f_max, n_mels,
    sample_rate, norm=None, mel_scale="htk")``.

    Args:
        n_freqs: number of FFT bins, ``n_fft // 2 + 1`` (201 for the ASR front end).
        n_mels: number of filters (80).
        sample_rate: in Hz; the bins sit at ``linspace(0, sample_rate / 2, n_freqs)``.
        f_min: lowest filter edge in Hz.
        f_max: highest filter edge in Hz, default ``sample_rate / 2``.
    Returns:
        ``(n_freqs, n_mels)`` filterbank with entries in ``[0, 1]``; ``spec (B, F, T)`` becomes
        mel ``(B, n_mels, T)`` through ``einsum("bft,fm->bmt")``.
    Steps:
        1. ``freqs = linspace(0, sample_rate / 2, n_freqs)``.
        2. ``mel_pts = linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)``; ``hz_pts = mel_to_hz(mel_pts)``.
        3. ``diff = hz_pts[1:] - hz_pts[:-1]`` (``n_mels + 1`` filter half-widths).
        4. ``slopes = hz_pts[None, :] - freqs[:, None]`` → ``(n_freqs, n_mels + 2)``.
        5. Rising edge ``down = -slopes[:, :-2] / diff[:-1]``; falling edge ``up = slopes[:, 2:] / diff[1:]``.
        6. Return ``clamp(min(down, up), min=0)``.
    Pitfalls:
        The mel points must be equally spaced in mel, not in Hz, and nothing is normalised
        (Slaney's area normalisation is what Whisper and librosa use instead).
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
    """Natural-log mel power spectrogram, ``log(max(mel, eps))``: the model input of §3 and §6.

    Power spectrogram → mel filterbank → floor → natural log. Matches
    ``log(MelSpectrogram(...)(wav).clamp_min(eps))`` from torchaudio.

    Args:
        wav: ``(B, N)`` waveform at ``sample_rate``.
        sample_rate: Hz (16 000 for ASR, 22 050 for TTS).
        n_fft, hop: STFT constants (400 / 160 for ASR, 1024 / 256 for TTS).
        n_mels: number of mel bins (80).
        f_min, f_max: filterbank edges, see :func:`mel_filterbank`.
        eps: floor before the log (``log(1e-5) ≈ -11.5`` is "silence").
    Returns:
        ``(B, n_mels, T)`` log-mel, frequency first; the training code transposes to ``(T, n_mels)``.
    Steps:
        1. ``spec = stft_magnitude(wav, n_fft, hop, power=2.0)`` → ``(B, F, T)``.
        2. ``fb = mel_filterbank(n_fft // 2 + 1, n_mels, sample_rate, f_min, f_max)`` on ``wav.device``.
        3. ``mel = einsum("bft,fm->bmt", spec, fb)``.
        4. Return ``log(mel.clamp_min(eps))``.
    Pitfalls:
        Power (not magnitude) goes into the filterbank, and the log is natural (Whisper uses
        ``log10``); ``test_log_mel_matches_torchaudio`` checks to 1e-3.
    """
    spec = stft_magnitude(wav, n_fft, hop, power=2.0)   # (B, F, T)
    fb = mel_filterbank(n_fft // 2 + 1, n_mels, sample_rate, f_min, f_max).to(wav.device)
    mel = torch.einsum("bft,fm->bmt", spec, fb)
    return torch.log(mel.clamp_min(eps))


def resample(wav: torch.Tensor, orig_sr: int, new_sr: int, lowpass_filter_width: int = 6,
             rolloff: float = 0.99) -> torch.Tensor:
    """Windowed-sinc polyphase resampling (``torchaudio.functional.resample``, ``sinc_interp_hann``).

    Reduce the rates by their gcd to ``orig, new``: one block is ``orig`` input samples =
    ``new`` output samples, and time is measured in blocks, so input sample ``k`` sits at
    ``k / orig`` and output sample ``i`` at ``i / new``. ``base_freq = min(orig, new) * rolloff``
    is the pass-band width in these units (``sinc(base_freq · t)`` cuts off at ``base_freq / 2``,
    99% of the lower Nyquist frequency) and ``width = ceil(lowpass_filter_width * orig /
    base_freq)`` the kernel half-width in input samples. Output phase ``i = 0..new-1`` uses the
    taps ``k = -width, ..., width + orig - 1`` (``W = 2·width + orig`` of them). Tap ``k`` of phase
    ``i`` sits at ``t = base_freq * (k / orig - i / new)`` (tap time MINUS output time, so the
    phase offset is subtracted), clamped to ``[-lowpass_filter_width, lowpass_filter_width]``;
    its weight is ``sinc(t) * cos²(π t / (2 · lowpass_filter_width)) * base_freq / orig`` with
    ``sinc(t) = sin(π t) / (π t)``, ``sinc(0) = 1`` (the ``cos²`` is a Hann window over the
    clamped support, so taps beyond it get weight 0).

    Args:
        wav: ``(B, N)`` waveform at ``orig_sr``.
        orig_sr, new_sr: sample rates in Hz (22 050 → 16 000 in ``prepare``).
        lowpass_filter_width: half-width of the sinc in zero crossings (torchaudio default 6).
        rolloff: cutoff as a fraction of the Nyquist frequency of the lower rate (0.99).
    Returns:
        ``(B, ceil(new_sr · N / orig_sr))`` waveform at ``new_sr``; the input itself when the rates are equal.
    Steps:
        1. If ``orig_sr == new_sr`` return ``wav``; else ``g = gcd``, ``orig, new = orig_sr // g, new_sr // g``.
        2. ``base_freq = min(orig, new) * rolloff``; ``width = ceil(lowpass_filter_width * orig / base_freq)``.
        3. ``idx = arange(-width, width + orig) / orig`` (``(1, 1, W)``); ``t = arange(0, -new, -1)[:, None, None] / new + idx``; ``t = (t * base_freq).clamp(±lowpass_filter_width)``.
        4. ``window = cos(t · π / lowpass_filter_width / 2)²``; ``t *= π``; ``kernels = where(t == 0, 1, sin(t) / t) * window * (base_freq / orig)`` → ``(new, 1, W)``.
        5. Pad ``wav`` by ``width`` left and ``width + orig`` right; ``y = conv1d(x, kernels, stride=orig)`` → ``(B, new, blocks)``.
        6. Interleave the phases: ``y.transpose(1, 2).reshape(B, -1)``; trim to ``ceil(new · N / orig)`` samples.
    Pitfalls:
        Adding the phase offset instead of subtracting it mirrors every kernel; the test also
        checks that a 440 Hz tone stays at 440 Hz and that equal rates return the same object.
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
    """Normalise a transcript to the 28 characters the recogniser can emit.

    Lower-case; map curly single quotes to ``'`` and drop curly double quotes; replace every
    character that is not ``a-z``, space or ``'`` by a space; collapse runs of whitespace;
    strip. LJSpeech's ``normalized_transcription`` already spells numbers out, so this is all
    the normalisation needed.

    Args:
        s: raw transcript.
    Returns:
        the normalised string, e.g. ``"Printing, in the only sense—with"`` → ``"printing in the only sense with"``.
    Steps:
        1. ``s.lower()``; replace ``\\u2019`` and ``\\u2018`` with ``'``; delete ``\\u201c`` and ``\\u201d``.
        2. Map each character to itself if ``ch.isascii() and ch.isalpha()`` or ``ch in " '"``, else to a space.
        3. ``" ".join(s.split())``.
    Pitfalls:
        Punctuation becomes a *space* (then collapsed), not nothing: ``"sense—with"`` must give
        two words (``test_normalize_and_vocab_roundtrip``).
    """
    s = s.lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", "").replace("\u201d", "")
    s = "".join(ch if (ch.isascii() and ch.isalpha()) or ch in " '" else " " for ch in s)
    return " ".join(s.split())


class CharVocab:
    """Characters as CTC targets. Index 0 is the CTC blank; then space, apostrophe, a-z.

    ``encode(str) -> list[int]`` (after ``normalize_text``), ``decode(ids) -> str`` (drops blanks).
    """

    BLANK = 0

    def __init__(self) -> None:
        """29 symbols: ``<blank>``, space, ``'``, ``a``..``z``; ``index`` maps symbol → id."""
        self.symbols = ["<blank>", " ", "'"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
        self.index = {s: i for i, s in enumerate(self.symbols)}

    def __len__(self) -> int:
        return len(self.symbols)

    def encode(self, text: str) -> list[int]:
        """Normalise and map each character to its id (never produces the blank).

        Args:
            text: raw transcript.
        Returns:
            ``list[int]`` of length ``len(normalize_text(text))``, every id in ``1..28``.
        Steps:
            1. ``normalize_text(text)``.
            2. Look every character up in ``self.index``.
        """
        return [self.index[ch] for ch in normalize_text(text)]

    def decode(self, ids) -> str:
        """Map ids back to a string, dropping blanks (and nothing else: repeats are kept).

        Args:
            ids: iterable of ints or a 1-D tensor.
        Returns:
            the string of ``symbols[i]`` for every ``i != BLANK``.
        Steps:
            1. ``int(i)`` each id, skip ``BLANK``.
            2. Join the symbols.
        Pitfalls:
            Collapsing repeats is CTC decoding's job (:func:`ctc_greedy_decode`), not the
            vocabulary's: ``decode([0, 5, 5, 0, 1])`` is two ``symbols[5]`` and a space.
        """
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
        """Four bias-free ``Linear(d_model, d_model)`` projections (q, k, v, output) and a shared RoPE."""
        super().__init__()
        self.num_heads = num_heads
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.output_proj = Linear(d_model, d_model)
        self.rope = rope

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Masked multi-head self-attention over a whole sequence (no cache).

        Args:
            x: ``(B, T, d_model)`` activations.
            mask: bool ``(B, 1, T, T)`` or ``(B, 1, 1, T)`` (broadcast over queries), True where
                query ``i`` may attend key ``j``; ``None`` means full bidirectional attention.
        Returns:
            ``(B, T, d_model)`` after ``output_proj``.
        Steps:
            1. ``q, k, v = q_proj(x), k_proj(x), v_proj(x)``, each viewed as ``(B, T, H, d_h)`` and transposed to ``(B, H, T, d_h)``.
            2. If ``self.rope`` is set, ``pos = arange(T)`` and ``q, k = rope(q, pos), rope(k, pos)``.
            3. ``out = scaled_dot_product_attention(q, k, v, mask)`` → ``(B, H, T, d_h)``.
            4. Transpose back, reshape to ``(B, T, d_model)``, apply ``output_proj``.
        Pitfalls:
            Do not add a causal mask here; the caller decides (ASR passes a key-padding mask only,
            TTS passes causal ∧ padding). Padded keys must get probability exactly 0, which the
            base ``scaled_dot_product_attention`` does for ``False`` entries.
        """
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
        """RMSNorm → :class:`Attention` → residual, RMSNorm → ``SwiGLU(d_model, d_ff)`` → residual, with dropout on both branches."""
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = Attention(d_model, num_heads, rope)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """One pre-norm Transformer block.

        Args:
            x: ``(B, T, d_model)``.
            mask: passed through to :meth:`Attention.forward`.
        Returns:
            ``(B, T, d_model)``.
        Steps:
            1. ``x = x + drop(attn(ln1(x), mask))``.
            2. ``return x + drop(ffn(ln2(x)))``.
        """
        x = x + self.drop(self.attn(self.ln1(x), mask))
        return x + self.drop(self.ffn(self.ln2(x)))


def padding_mask(lengths: torch.Tensor, t: int) -> torch.Tensor:
    """Key-padding mask for a batch of variable-length sequences.

    Args:
        lengths: ``(B,)`` number of valid positions per sequence.
        t: padded sequence length.
    Returns:
        bool ``(B, 1, 1, t)``, True at valid key positions ``j < lengths[b]``; broadcasts over
        heads and queries inside :func:`scaled_dot_product_attention`.
    Steps:
        1. ``ar = arange(t)`` on ``lengths.device``.
        2. ``(ar[None, :] < lengths[:, None])[:, None, None, :]``.
    """
    ar = torch.arange(t, device=lengths.device)
    return (ar[None, :] < lengths[:, None])[:, None, None, :]


class ConvSubsample(nn.Module):
    """Two ``Conv2d(k=3, stride=2, pad=1)`` layers over ``(B, 1, T, F)``, each followed by SiLU,
    → 4x fewer frames and mel bins ``(B, C, T', F')``; then permute to ``(B, T', C, F')``,
    flatten channels×bins and ``proj`` (no activation after it) into ``d_model``.
    ``out_length(L) = ceil(ceil(L/2)/2)``."""

    def __init__(self, n_mels: int, d_model: int, channels: int = 64) -> None:
        """``conv1: 1 → channels``, ``conv2: channels → channels``, ``proj: channels · ceil(ceil(n_mels/2)/2) → d_model``."""
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        f_out = (n_mels + 1) // 2
        f_out = (f_out + 1) // 2
        self.proj = Linear(channels * f_out, d_model)

    @staticmethod
    def out_length(lengths: torch.Tensor) -> torch.Tensor:
        """Number of frames that survive two ``k=3, s=2, p=1`` convolutions: ``ceil(ceil(L / 2) / 2)``.

        Args:
            lengths: ``(B,)`` integer input frame counts.
        Returns:
            ``(B,)`` integer output frame counts.
        Steps:
            1. ``(((lengths + 1) // 2) + 1) // 2`` (integer ceil-halving twice).
        Pitfalls:
            ``test_subsample_lengths`` checks ``L = 1, 2, 3, 4, 5, 97, 400`` against the real conv
            output; ``L // 4`` is off by one for most of them.
        """
        return (((lengths + 1) // 2) + 1) // 2

    def forward(self, mels: torch.Tensor) -> torch.Tensor:
        """Subsample ``(B, T, F)`` log-mels 4x in time and project to ``d_model``.

        Args:
            mels: ``(B, T, n_mels)`` normalised log-mel frames, time first.
        Returns:
            ``(B, T', d_model)`` with ``T' = out_length(T)``.
        Steps:
            1. ``x = silu(conv1(mels.unsqueeze(1)))`` on ``(B, 1, T, F)``.
            2. ``x = silu(conv2(x))`` → ``(B, C, T', F')``.
            3. ``x.permute(0, 2, 1, 3).reshape(B, T', C · F')`` and apply ``proj``.
        Pitfalls:
            Permute before flattening so each output frame sees its own channels×bins; a plain
            ``reshape`` of ``(B, C, T', F')`` scrambles time into the feature axis.
        """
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
        """``ConvSubsample`` → ``num_layers`` bidirectional :class:`Block` (shared RoPE of width ``d_model // num_heads``) → ``RMSNorm`` → ``Linear(d_model, vocab_size)``."""
        super().__init__()
        self.subsample = ConvSubsample(n_mels, d_model)
        rope = RotaryPositionalEmbedding(10000.0, d_model // num_heads, max_len)
        self.blocks = nn.ModuleList(Block(d_model, num_heads, d_ff, rope, dropout) for _ in range(num_layers))
        self.ln_final = RMSNorm(d_model)
        self.head = Linear(d_model, vocab_size)
        self.drop = nn.Dropout(dropout)

    def forward(self, mels: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a padded batch of log-mels into CTC log-probabilities.

        Args:
            mels: ``(B, T, n_mels)`` normalised log-mel frames, zero-padded in time.
            lengths: ``(B,)`` valid input frames per utterance.
        Returns:
            ``log_probs (B, T', V)`` float32 log-softmax over the vocabulary per output frame,
            and ``out_lengths (B,)`` valid output frames (``ConvSubsample.out_length(lengths)``).
        Steps:
            1. ``x = drop(subsample(mels))`` → ``(B, T', d_model)``.
            2. ``out_len = ConvSubsample.out_length(lengths).clamp(max=T')``; ``mask = padding_mask(out_len, T')``.
            3. Run every block with that mask (no causal mask: the encoder is bidirectional).
            4. ``logits = head(ln_final(x))``; return ``log_softmax(logits.float(), -1), out_len``.
        Pitfalls:
            ``test_asr_forward_shapes_and_padding_invariance`` perturbs padded input frames and
            requires the valid outputs unchanged to 1e-4: the padding mask must cover every key
            position ``≥ out_len[b]``, and the log-softmax must be in float32.
        """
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
    """CTC negative log-likelihood per sequence by the forward algorithm in log space.

    Extended label ``l' = [blank, y1, blank, y2, ..., yS, blank]`` (length ``2S + 1``).
    ``α_0 = [lp_0(blank), lp_0(y1), -inf, ...]`` and for ``t ≥ 1``
    ``α_t(s) = logsumexp(α_{t-1}(s), α_{t-1}(s-1), α_{t-1}(s-2) if l'_s ≠ blank and l'_s ≠ l'_{s-2})
    + lp_t(l'_s)``. Loss ``= -logsumexp(α_{T_b-1}(2S_b), α_{T_b-1}(2S_b-1))``, reading ``α`` at
    each sequence's own final frame. Matches ``torch.nn.functional.ctc_loss(reduction="none")``.

    Args:
        log_probs: ``(T, B, C)`` log-softmaxed per-frame distributions (time first, as torch's CTC).
        targets: ``(B, S_max)`` padded label ids, none equal to ``blank``.
        input_lengths: ``(B,)`` valid frames ``T_b ≤ T``.
        target_lengths: ``(B,)`` valid labels ``S_b ≤ S_max``.
        blank: the blank id (0).
    Returns:
        ``(B,)`` negative log-likelihoods, differentiable w.r.t. ``log_probs``.
    Steps:
        1. ``NEG = -1e20`` (a finite stand-in for ``-inf``); build ``ext (B, 2S+1)`` filled with ``blank`` and ``ext[:, 1::2] = targets``.
        2. ``skip_ok (B, 2S+1)``: ``False`` for ``s < 2``, else ``ext[:, s] != blank and ext[:, s] != ext[:, s-2]``.
        3. ``lp_ext = log_probs.gather(2, ext expanded to (T, B, 2S+1))``: the log-prob of each extended state at each frame.
        4. ``alpha = full((B, 2S+1), NEG)``; ``alpha[:, 0] = lp_ext[0, :, 0]``; ``alpha[:, 1] = lp_ext[0, :, 1]``; ``final = full((B,), NEG)``; ``last_idx = 2 · target_lengths``.
        5. For ``t = 0..T-1``: if ``t > 0``, shift ``alpha`` right by 1 (``a1``) and by 2 (``a2``, then ``where(skip_ok, a2, NEG)``), ``alpha = logsumexp(stack([alpha, a1, a2]), 0) + lp_ext[t]``.
        6. Where ``input_lengths == t + 1``, set ``final = logsumexp(alpha[last_idx], alpha[last_idx - 1])`` (gather per row).
        7. Return ``-final``.
    Pitfalls:
        Use the finite ``NEG`` rather than ``-inf``: ``logsumexp`` over an all-``-inf`` row has a
        NaN gradient and the padded states of short targets are exactly such rows (the test
        checks the gradient is finite). The repeated-label rule in step 2 is what the
        ``targets[1, 2] = targets[1, 1]`` row of ``test_ctc_loss_matches_torch`` exercises.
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
    """Best-path CTC decoding: argmax per frame, collapse repeats, drop blanks.

    Args:
        log_probs: ``(B, T, C)`` per-frame log-probabilities (batch first, as :class:`ASRModel` returns).
        lengths: ``(B,)`` valid frames per sequence.
        blank: the blank id.
    Returns:
        one ``list[int]`` of label ids per sequence.
    Steps:
        1. ``best = log_probs.argmax(-1)`` → ``(B, T)``.
        2. For each sequence, walk frames ``t < lengths[b]`` keeping ``prev``; append ``cur`` when ``cur != blank and cur != prev``; set ``prev = cur`` every frame.
    Pitfalls:
        ``prev`` is updated on blanks too, so ``a a _ a`` gives ``a a`` (the blank separates the
        repeat; ``test_ctc_greedy_decode_collapses``). Frames past ``lengths[b]`` are ignored.
    """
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
    """Prefix beam search for ONE sequence (Graves 2012; Hannun et al. 2014).

    Searches over label *prefixes* rather than paths: every prefix carries two log-scores,
    ending-in-blank ``p_b`` and ending-in-non-blank ``p_nb``, so that paths with and without a
    blank before a repeated label are merged correctly. Equals greedy decoding when the
    posteriors are sharply peaked.

    Args:
        log_probs: ``(T, C)`` log-probabilities of one sequence.
        beam: number of prefixes kept after each frame.
        blank: the blank id.
    Returns:
        the highest-scoring prefix as a ``list[int]``.
    Steps:
        1. ``beams = {(): (0.0, -inf)}`` (empty prefix: log p_b = 0, log p_nb = -inf); ``lse`` = log-sum-exp over finite inputs.
        2. For each frame ``t`` and each ``(prefix, (pb, pnb))`` with ``total = lse(pb, pnb)``, for each symbol ``ch`` with ``p = lp[t][ch]``:
        3. ``ch == blank``: ``nxt[prefix].p_b += total + p`` (in log space, via ``lse``).
        4. ``ch == prefix[-1]``: ``nxt[prefix + (ch,)].p_nb += pb + p`` (needs a blank in between) and ``nxt[prefix].p_nb += pnb + p`` (same label still sounding).
        5. Otherwise: ``nxt[prefix + (ch,)].p_nb += total + p``.
        6. Keep the ``beam`` best prefixes by ``lse(p_b, p_nb)``; after the last frame return the best.
    Pitfalls:
        Step 4 must extend a repeated label from ``p_b`` only:
        ``test_ctc_prefix_beam_search_repeated_label_needs_a_blank`` has ``p(1) = 0.9`` on three
        frames, where ``[1]`` scores 0.918 and ``[1, 1]`` only 0.081 (the single path ``1 _ 1``).
    """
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
    """SpecAugment (Park et al. 2019): mask random frequency bands and time spans per utterance.

    Every masked cell is set to the mean of that utterance's *valid* frames
    ``mels[b, :lengths[b]]``, never zero: zero is a loud value in log-mel units, and the
    perturbation should be "silence-like", not an outlier. Masks cover only frames
    ``< lengths[b]``; padded frames come back unchanged.

    Args:
        mels: ``(B, T, F)`` log-mel frames, time first.
        lengths: ``(B,)`` valid frames per utterance.
        num_freq_masks, max_freq: number of frequency masks and their maximum width in bins.
        num_time_masks, max_time_frac: number of time masks and their maximum width as a fraction of the utterance length.
        generator: for reproducible draws (the test seeds one).
    Returns:
        a masked *copy* of ``mels``, same shape.
    Steps:
        1. ``out = mels.clone()``; for each utterance ``i``: ``n = int(lengths[i])``, ``fill = mels[i, :n].mean()``.
        2. For each frequency mask: ``w ~ randint(0, max_freq + 1)``, ``f0 ~ randint(0, max(1, F - w))``; ``out[i, :n, f0:f0 + w] = fill``.
        3. ``max_t = max(1, int(max_time_frac · n))``; for each time mask: ``w ~ randint(0, max_t + 1)``, ``t0 ~ randint(0, max(1, n - w))``; ``out[i, t0:t0 + w, :] = fill``.
        4. Return ``out``.
    Pitfalls:
        ``test_spec_augment_masks_within_bounds_and_fills_with_the_mean`` fills the padding of
        item 1 with garbage: the mean must be over valid frames only, and the frequency mask
        must stop at ``n`` (``out[i, :n, ...]``, not ``out[i, :, ...]``).
    """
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
    """Levenshtein distance between two sequences (insertions, deletions, substitutions cost 1).

    Args:
        a, b: sequences of comparable items (characters for CER, words for WER).
    Returns:
        the minimum number of edits turning ``a`` into ``b``.
    Steps:
        1. ``prev = list(range(len(b) + 1))`` (distance from the empty prefix of ``a``).
        2. For each ``x`` in ``a`` (1-indexed ``i``): ``cur = [i]``; for each ``y`` in ``b`` (1-indexed ``j``): ``cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))``.
        3. ``prev = cur``; return ``prev[-1]``.
    Pitfalls:
        ``edit_distance([], [1, 2]) == 2`` and ``kitten → sitting == 3`` (``test_edit_distance_and_wer``).
    """
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def word_error_rate(hyps: list[str], refs: list[str]) -> float:
    """Corpus word error rate: total word edits over total reference words (can exceed 1).

    Args:
        hyps: hypothesis strings.
        refs: reference strings, same length as ``hyps``.
    Returns:
        ``sum_i edit_distance(hyp_i.split(), ref_i.split()) / sum_i len(ref_i.split())``.
    Steps:
        1. Sum :func:`edit_distance` over the word lists of each pair.
        2. Divide by the total number of reference words (at least 1).
    Pitfalls:
        Corpus-level, not the mean of per-utterance rates: ``["a b c", "x"]`` against
        ``["a b d", "x y"]`` is ``2 / 5``, not ``(1/3 + 1/2) / 2``.
    """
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
    teacher-forced ground-truth chunks ``0..M-2``. Loss: L1 on mel + 0.5 × BCE on stop (positive
    weight 8 and stop coefficient 0.5 are the training defaults; stop=1 happens once per utterance).
    ``generate(text (1, S), max_steps, min_steps) -> mel (1, M·r, F)`` runs it
    autoregressively from the GO frame, feeding each predicted chunk back in, and stops
    after the first step whose ``sigmoid(stop) > 0.5`` once at least ``min_steps`` chunks
    exist (that chunk is kept), or after ``max_steps`` chunks; returns the generated chunks
    (GO frame dropped) reshaped to frames.
    """

    def __init__(self, vocab_size: int = 29, n_mels: int = 80, r: int = 4, d_model: int = 384,
                 num_layers: int = 6, num_heads: int = 6, d_ff: int = 1536, d_pre: int = 256,
                 max_len: int = 2048, dropout: float = 0.1) -> None:
        """Text embedding, prenet, a 2-row segment embedding (0 = text, 1 = mel), ``num_layers`` causal blocks, ``mel_head`` and ``stop_head``."""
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
        """Run the prenet with dropout forced on, whatever the module's mode (Tacotron 2's inference trick)."""
        # prenet dropout is always active (Tacotron 2 trick), so call the modules in train mode
        was = self.prenet.training
        self.prenet.train(True)
        out = self.prenet(mel_in)
        self.prenet.train(was)
        return out

    def _run(self, text: torch.Tensor, text_lengths: torch.Tensor, mel_in: torch.Tensor) -> torch.Tensor:
        """Embed text and mel chunks into one causal sequence and return the hidden states of the mel steps.

        Args:
            text: ``(B, S)`` character ids, padded at the end.
            text_lengths: ``(B,)`` valid characters per item.
            mel_in: ``(B, M, F·r)`` the GO chunk followed by ``M - 1`` input chunks.
        Returns:
            ``(B, M, d_model)`` final-normed hidden states at the mel positions ``S..S+M-1``.
        Steps:
            1. ``x_text = text_emb(text) + seg_emb.weight[0]``; ``x_mel = _prenet(mel_in) + seg_emb.weight[1]``; ``x = cat([x_text, x_mel], 1)`` → ``(B, S + M, d)``.
            2. ``causal = ones(S + M, S + M).tril()``; ``valid = ones(B, S + M)`` with ``valid[:, :S] = arange(S) < text_lengths[:, None]``.
            3. ``mask = causal[None, None] & valid[:, None, None, :]`` → ``(B, 1, S+M, S+M)``.
            4. Run every block with that mask; return ``ln_final(x[:, S:])``.
        Pitfalls:
            Text padding sits *between* the valid text and the mel segment, so it must be masked
            as a key for every query (``test_tts_shapes_and_causality`` re-randomises it and
            expects identical mel outputs). RoPE positions run over the whole concatenated sequence.
        """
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
        """Teacher-forced forward: predict the next ``r`` frames and the stop logit at every mel step.

        Args:
            text: ``(B, S)`` character ids.
            text_lengths: ``(B,)``.
            mel_in: ``(B, M, F·r)`` GO chunk + ground-truth chunks ``0..M-2``.
        Returns:
            ``mel_pred (B, M, F·r)`` and ``stop_logits (B, M)``.
        Steps:
            1. ``h = _run(text, text_lengths, mel_in)``.
            2. Return ``mel_head(h), stop_head(h).squeeze(-1)``.
        """
        h = self._run(text, text_lengths, mel_in)
        return self.mel_head(h), self.stop_head(h).squeeze(-1)

    @torch.no_grad()
    def generate(self, text: torch.Tensor, max_steps: int = 250, min_steps: int = 5) -> torch.Tensor:
        """Free-running synthesis: feed each predicted chunk back until the stop token fires.

        Args:
            text: ``(1, S)`` character ids (batch size 1).
            max_steps: hard cap on decoder steps (chunks).
            min_steps: the stop token is ignored before this many chunks exist.
        Returns:
            ``(1, M·r, n_mels)`` generated frames, GO chunk dropped, ``min_steps ≤ M ≤ max_steps``.
        Steps:
            1. ``lengths = tensor([S])``; ``mel_in = zeros(1, 1, n_mels · r)`` (the GO chunk).
            2. For ``step`` in ``range(max_steps)``: ``mel_pred, stop = forward(text, lengths, mel_in)``; append ``mel_pred[:, -1:]`` to ``mel_in``.
            3. Break if ``step + 1 >= min_steps`` and ``sigmoid(stop[0, -1]) > 0.5`` (the chunk just appended is kept).
            4. Return ``mel_in[:, 1:].reshape(1, -1, n_mels)``.
        Pitfalls:
            No KV cache: the whole prefix is re-run every step (fine at ≤ 300 steps).
            ``test_tts_generate_stops_on_the_stop_token`` forces the stop logit to ±10 and expects
            exactly ``min_steps · r`` and ``max_steps · r`` frames.
        """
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
    """Approximate inverse of the mel projection through the pseudo-inverse of the filterbank.

    torchaudio's ``InverseMelScale`` solves the same least-squares problem iteratively; the
    ``pinv`` is its closed form, clamped at 0 because power cannot be negative.

    Args:
        mel_power: ``(B, n_mels, T)`` mel *power* (not log).
        fbank: ``(F, n_mels)`` the filterbank from :func:`mel_filterbank`.
    Returns:
        ``(B, F, T)`` non-negative linear power spectrogram.
    Steps:
        1. ``inv = torch.linalg.pinv(fbank)`` → ``(n_mels, F)``.
        2. ``einsum("bmt,mf->bft", mel_power, inv).clamp_min(0)``.
    Pitfalls:
        ``test_mel_to_linear_is_a_left_inverse_on_smooth_spectra`` re-projects the result and
        needs the mel to come back to 1e-3; forgetting the clamp or inverting on the wrong side fails it.
    """
    inv = torch.linalg.pinv(fbank)                                    # (n_mels, F)
    return torch.einsum("bmt,mf->bft", mel_power, inv).clamp_min(0.0)


def griffin_lim(magnitude: torch.Tensor, n_fft: int, hop: int, n_iter: int = 32, momentum: float = 0.99,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """Griffin-Lim phase reconstruction with fast momentum (Griffin & Lim 1984; Perraudin et al. 2013).

    Start from a random phase; repeat: ``x = istft(mag · e^{iφ})``, ``S = stft(x)``, momentum
    step ``S ← S − (momentum / (1 + momentum)) · S_prev``, ``φ = angle(S)``. Uses ``torch.stft`` /
    ``torch.istft`` as primitives with a periodic Hann window. Quality is measured by spectral
    convergence ``‖|S| − mag‖ / ‖mag‖`` (:func:`spectral_convergence`).

    Args:
        magnitude: ``(B, F, T)`` linear *magnitude* (power 1) spectrogram.
        n_fft, hop: the STFT constants the magnitude was computed with.
        n_iter: iterations (32 default; ``say`` uses 60).
        momentum: fast Griffin-Lim momentum, 0.99 as in torchaudio.
        generator: for the initial random phase.
    Returns:
        ``(B, (T − 1) · hop)`` waveform.
    Steps:
        1. ``window = hann_window(n_fft)``; ``angles = exp(i · 2π · rand(B, F, T))``; ``prev = zeros_like(angles)``.
        2. Repeat ``n_iter`` times: ``wav = istft(magnitude · angles, n_fft, hop, window, length=(T − 1) · hop)``; ``rebuilt = stft(wav, n_fft, hop, window, return_complex=True)``.
        3. ``accel = rebuilt − prev · (momentum / (1 + momentum))``; ``prev = rebuilt``; ``angles = accel / accel.abs().clamp_min(1e-16)``.
        4. Return ``istft(magnitude · angles, ...)`` with the same ``length``.
    Pitfalls:
        ``test_griffin_lim_converges_like_torchaudio`` requires spectral convergence below 0.15
        after 32 iterations and within 0.05 of torchaudio's; forgetting the momentum or the
        ``length`` argument (which fixes the output length) breaks it.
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
    """``‖|STFT(wav)| − target‖ / ‖target‖`` over the frames both have: how consistent a Griffin-Lim phase is."""
    mag = stft_magnitude(wav, n_fft, hop, power=1.0)
    t = min(mag.shape[-1], target_magnitude.shape[-1])
    diff = mag[..., :t] - target_magnitude[..., :t]
    return float(diff.norm() / target_magnitude[..., :t].norm())


def log_mel_to_audio(log_mel: torch.Tensor, sample_rate: int, n_fft: int, hop: int, n_iter: int = 32,
                     generator: torch.Generator | None = None) -> torch.Tensor:
    """The vocoder stand-in: log-mel power → waveform via exp, mel→linear, sqrt, Griffin-Lim.

    Args:
        log_mel: ``(B, n_mels, T)`` natural-log mel power (un-normalised, as :func:`log_mel_spectrogram` returns).
        sample_rate, n_fft, hop: the TTS front-end constants (22 050 / 1024 / 256).
        n_iter: Griffin-Lim iterations.
        generator: for Griffin-Lim's initial phase.
    Returns:
        ``(B, (T − 1) · hop)`` waveform.
    Steps:
        1. ``fb = mel_filterbank(n_fft // 2 + 1, n_mels, sample_rate)`` on ``log_mel.device``.
        2. ``power = mel_to_linear(exp(log_mel), fb)``.
        3. ``griffin_lim(power.sqrt(), n_fft, hop, n_iter, generator)``.
    Pitfalls:
        Griffin-Lim wants *magnitude*: take the square root of the linear power. The test checks
        that a 440 Hz tone survives log-mel → audio.
    """
    fb = mel_filterbank(n_fft // 2 + 1, log_mel.shape[1], sample_rate).to(log_mel.device)
    power = mel_to_linear(torch.exp(log_mel), fb)
    return griffin_lim(power.sqrt(), n_fft, hop, n_iter=n_iter, generator=generator)
