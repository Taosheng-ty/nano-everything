"""Neural audio codec and audio language models on top of the base Transformer blocks.

Reference solution for ``modules/11_audio/README.md``. The ideas, in order of the handout:

  §1  codec            causal conv encoder/decoder, 320x downsampling of 16 kHz audio → 50 Hz
  §2  RVQ              residual vector quantisation with EMA codebooks, dead-code reset,
                       commitment loss, quantizer dropout; bitrate accounting
  §3  codec losses     multi-scale log-mel reconstruction loss (+ L1 in time); optional Mimi-style
                       semantic distillation of one codebook from the ASR encoder
  §4  delay pattern    MusicGen's codebook interleaving so one Transformer step emits all K codes
  §5  audio LM         one decoder over a text stream + K summed audio streams (VALL-E / CosyVoice
                       TTS as a prefix task; Moshi's inner monologue as a time-aligned text stream)
  §6  alignment        CTC forced alignment with the ASR, word-start frames → the monologue stream
  §7  sampling         TTS generation and speech continuation, both through the delay pattern

Tensor conventions: waveforms ``(B, N)`` float in [-1, 1] at 16 kHz; codec latents ``(B, T, D)``
time first; codes ``(B, K, T)`` codebook first (K = number of codebooks, T = frames at 50 Hz);
LM streams ``(B, S)`` for text and ``(B, K, S)`` for audio, S = decoder steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from nano_everything.core.modules import Linear, RMSNorm, RotaryPositionalEmbedding, TransformerBlock
from nano_everything.speech.reference import log_mel_spectrogram

SR = 16000                      # the codec's sample rate (LJSpeech is resampled from 22.05 kHz)
STRIDES = (2, 4, 5, 8)          # SoundStream's strides: 320x → 50 frames per second
HOP = math.prod(STRIDES)        # samples per codec frame (320)
FRAME_RATE = SR // HOP          # 50 Hz
CODEBOOK_SIZE = 1024
N_Q = 8                         # codebooks: 8 x 10 bits x 50 Hz = 4 kbps

# Audio-stream vocabulary of the LM: the 1024 codes plus two specials.
AUDIO_PAD = CODEBOOK_SIZE       # "no audio at this step" (text prefix, delay-pattern padding)
AUDIO_EOS = CODEBOOK_SIZE + 1   # end of utterance, emitted on codebook 0 (TTS)
AUDIO_VOCAB = CODEBOOK_SIZE + 2
# Text-stream vocabulary: the 10k TinyStories BPE, three specials, then the 28 characters of
# Module 6's CharVocab (space, apostrophe, a-z) so the TTS prefix can be spelled out.
TEXT_VOCAB_BASE = 10000
TEXT_PAD = TEXT_VOCAB_BASE      # "no new word at this step"
TEXT_BOS = TEXT_VOCAB_BASE + 1
TEXT_EOS = TEXT_VOCAB_BASE + 2
CHAR_OFFSET = TEXT_VOCAB_BASE + 3
N_CHARS = 28
TEXT_VOCAB = CHAR_OFFSET + N_CHARS
TEXT_NULL = TEXT_PAD            # the "no text" condition for classifier-free guidance: prefix [BOS, NULL, EOS]


def chars_to_text_ids(text: str) -> list[int]:
    """Spell ``text`` as character tokens of the text stream: Module 6's ``CharVocab`` index
    (1 = space, 2 = apostrophe, 3.. = a-z; the CTC blank 0 is never produced) plus
    ``CHAR_OFFSET``. VALL-E uses phonemes for the same reason this module uses characters
    rather than BPE for TTS: a prefix whose units arrive at a nearly constant rate per second
    of speech is what a decoder-only model can learn to align to from 24 hours of data (the
    handout's TTS section reports the BPE-prefix run that did not)."""
    from nano_everything.speech.reference import CharVocab
    return [CHAR_OFFSET + i - 1 for i in CharVocab().encode(text)]


# --------------------------------------------------------------------------- #
# §1  Causal convolutions, encoder, decoder
# --------------------------------------------------------------------------- #


class CausalConv1d(nn.Module):
    """``Conv1d`` that only looks at the past: left-pad by ``dilation·(kernel−1) − (stride−1)``
    so that output ``t`` depends on inputs ``≤ t·stride + stride − 1`` (the whole of frame ``t``,
    nothing later) and the length divides exactly
    (``out_len = in_len / stride`` when ``in_len`` is a multiple of ``stride``)."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, stride=stride, dilation=dilation)
        self.pad = dilation * (kernel - 1) - (stride - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Causal convolution of ``x``: left-pad, then the plain ``Conv1d``.

        Output ``t`` sees inputs ``≤ t·stride + stride − 1`` only (the ``stride`` samples of frame ``t``
        and the past), because the ``dilation·(kernel−1) − (stride−1)`` zeros on the left (``self.pad``)
        shift the kernel's whole reach into the past.

        Args:
            x: ``(B, C_in, N)`` with ``N`` a multiple of ``stride``.
        Returns:
            ``(B, C_out, N / stride)``.
        Steps:
            1. ``F.pad(x, (self.pad, 0))``: zeros on the left only.
            2. Apply ``self.conv``.
        Pitfalls:
            Symmetric padding (``F.pad(x, (p, p))``) passes the shape check and fails
            ``test_causal_conv_lengths_and_causality``: output ``t`` would see ``p`` future samples.
        """
        return self.conv(F.pad(x, (self.pad, 0)))


class CausalConvTranspose1d(nn.Module):
    """``ConvTranspose1d(kernel=2·stride, stride)`` with the trailing ``kernel − stride`` samples
    cut off, so ``out_len = in_len · stride`` and output sample ``n`` depends only on inputs
    ``≤ n // stride``."""

    def __init__(self, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_ch, out_ch, 2 * stride, stride=stride)
        self.trim = 2 * stride - stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Causal transposed convolution: upsample by ``stride``, trim the trailing ``kernel − stride`` samples.

        A transposed conv with ``kernel = 2·stride`` writes ``2·stride`` output samples per input
        frame; dropping the last ``stride`` of them makes output sample ``n`` depend on input frames
        ``≤ n // stride`` only, with ``out_len = in_len · stride`` exactly.

        Args:
            x: ``(B, C_in, T)`` frames.
        Returns:
            ``(B, C_out, T · stride)`` samples.
        Steps:
            1. ``y = self.conv(x)``, of length ``(T − 1)·stride + 2·stride = T·stride + stride``.
            2. Return ``y[..., :T·stride]`` (drop the ``self.trim = stride`` trailing samples).
        Pitfalls:
            Trimming from the front keeps the length right but makes every output sample depend on
            the *next* input frame; the test perturbs frames ``≥ 10`` and requires samples ``< 40``
            unchanged for ``stride = 4``.
        """
        y = self.conv(x)
        return y[..., : y.shape[-1] - self.trim]


class ResidualUnit(nn.Module):
    """SoundStream residual unit: ``x + conv1x1(ELU(conv7_dilated(ELU(x))))``, all causal."""

    def __init__(self, ch: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(ch, ch, 7, dilation=dilation)
        self.conv2 = CausalConv1d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x + conv1x1(ELU(conv7_dilated(ELU(x))))``, SoundStream's residual unit, all causal.

        Args:
            x: ``(B, ch, N)``.
        Returns:
            ``(B, ch, N)``, the same shape (both convolutions are causal with stride 1).
        Steps:
            1. ``h = self.conv1(F.elu(x))``: the dilated kernel-7 causal conv.
            2. ``h = self.conv2(F.elu(h))``: the 1×1 conv.
            3. Return ``x + h``.
        """
        return x + self.conv2(F.elu(self.conv1(F.elu(x))))


class EncoderBlock(nn.Module):
    """Three residual units (dilations 1, 3, 9) then a strided causal conv that doubles the
    channels and divides the length by ``stride``."""

    def __init__(self, ch: int, stride: int) -> None:
        super().__init__()
        self.res = nn.Sequential(ResidualUnit(ch, 1), ResidualUnit(ch, 3), ResidualUnit(ch, 9))
        self.down = CausalConv1d(ch, 2 * ch, 2 * stride, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.elu(self.res(x)))


class DecoderBlock(nn.Module):
    """Mirror of ``EncoderBlock``: transposed conv that halves the channels and multiplies the
    length by ``stride``, then three residual units."""

    def __init__(self, ch: int, stride: int) -> None:
        super().__init__()
        self.up = CausalConvTranspose1d(ch, ch // 2, stride)
        self.res = nn.Sequential(ResidualUnit(ch // 2, 1), ResidualUnit(ch // 2, 3), ResidualUnit(ch // 2, 9))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.up(F.elu(x)))


class Encoder(nn.Module):
    """``(B, N)`` waveform → ``(B, T, D)`` latents at ``N / prod(strides)`` frames.
    ``conv7(1→C)``, one ``EncoderBlock`` per stride (channels C, 2C, 4C, 8C → 16C), ``ELU``,
    ``conv3(16C → D)``."""

    def __init__(self, channels: int = 32, strides: tuple[int, ...] = STRIDES, latent_dim: int = 128) -> None:
        super().__init__()
        self.inp = CausalConv1d(1, channels, 7)
        blocks, ch = [], channels
        for s in strides:
            blocks.append(EncoderBlock(ch, s))
            ch *= 2
        self.blocks = nn.Sequential(*blocks)
        self.out = CausalConv1d(ch, latent_dim, 3)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """``(B, N)`` waveform → ``(B, T, D)`` latents, ``T = N / 320`` at the default strides.

        Args:
            wav: ``(B, N)`` samples in ``[−1, 1]``; ``N`` a multiple of ``prod(strides)``.
        Returns:
            ``(B, N / prod(strides), latent_dim)`` latents, time first (the RVQ and the LM want
            ``(B, T, D)``; convolutions want ``(B, C, N)``).
        Steps:
            1. ``x = self.inp(wav.unsqueeze(1))``: add the channel axis, kernel-7 causal conv ``1 → C``.
            2. ``x = self.blocks(x)``: one ``EncoderBlock`` per stride (channels double, length divides).
            3. ``z = self.out(F.elu(x))``: ``16C → D`` with a kernel-3 causal conv.
            4. Return ``z.transpose(1, 2)``.
        Pitfalls:
            ``test_encoder_decoder_shapes_and_frame_rate`` requires 16,000 samples → exactly 50 frames,
            and that frames before 0.5 s do not change when the second half of the input does
            (causality of the whole stack, not of one conv).
        """
        x = self.blocks(self.inp(wav.unsqueeze(1)))
        return self.out(F.elu(x)).transpose(1, 2)


class Decoder(nn.Module):
    """``(B, T, D)`` latents → ``(B, T · prod(strides))`` waveform: ``conv7(D → 16C)``, one
    ``DecoderBlock`` per stride in reverse order, ``ELU``, ``conv7(C → 1)``."""

    def __init__(self, channels: int = 32, strides: tuple[int, ...] = STRIDES, latent_dim: int = 128) -> None:
        super().__init__()
        ch = channels * 2 ** len(strides)
        self.inp = CausalConv1d(latent_dim, ch, 7)
        blocks = []
        for s in reversed(strides):
            blocks.append(DecoderBlock(ch, s))
            ch //= 2
        self.blocks = nn.Sequential(*blocks)
        self.out = CausalConv1d(ch, 1, 7)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """``(B, T, D)`` latents → ``(B, T · prod(strides))`` waveform.

        Args:
            z: ``(B, T, latent_dim)`` (quantised) latents, time first.
        Returns:
            ``(B, T · prod(strides))`` samples.
        Steps:
            1. ``x = self.inp(z.transpose(1, 2))``: back to ``(B, D, T)``, kernel-7 causal conv ``D → 16C``.
            2. ``x = self.blocks(x)``: one ``DecoderBlock`` per stride in reverse order (``16C → C``, length × 320).
            3. ``wav = self.out(F.elu(x))``: kernel-7 causal conv ``C → 1``.
            4. Return ``wav.squeeze(1)``.
        """
        x = self.blocks(self.inp(z.transpose(1, 2)))
        return self.out(F.elu(x)).squeeze(1)


# --------------------------------------------------------------------------- #
# §2  Residual vector quantisation
# --------------------------------------------------------------------------- #


def kmeans(x: torch.Tensor, k: int, iters: int = 10, generator: torch.Generator | None = None) -> torch.Tensor:
    """Plain Lloyd's k-means on ``x (N, D)`` → ``(k, D)`` centroids, initialised from ``k``
    random rows (EnCodec initialises every codebook this way on its first batch). Empty
    clusters keep their previous centroid."""
    n = x.shape[0]
    perm = torch.randperm(n, generator=generator, device=x.device)[:k]
    centroids = x[perm].clone()
    if n < k:
        centroids = torch.cat([centroids, x[torch.randint(0, n, (k - n,), generator=generator, device=x.device)]])
    for _ in range(iters):
        assign = torch.cdist(x, centroids).argmin(-1)
        counts = torch.bincount(assign, minlength=k).to(x.dtype)
        sums = torch.zeros_like(centroids).index_add_(0, assign, x)
        new = sums / counts.clamp_min(1.0)[:, None]
        centroids = torch.where(counts[:, None] > 0, new, centroids)
    return centroids


class VectorQuantizer(nn.Module):
    """One codebook ``(size, dim)`` trained by exponential moving averages, not by gradient
    (van den Oord 2017, Appendix A.1; EnCodec/Mimi do the same).

    * ``quantize(z (…, D)) → codes``: nearest codebook entry in squared Euclidean distance.
    * ``dequantize(codes) → (…, D)``: table lookup.
    * ``forward(z) → (q, codes)``; in training mode (and when ``self.initialized``) also runs
      ``ema_update``. The first training batch initialises the codebook by k-means on ``z``.
    * ``ema_update(z_flat (N, D), codes (N,))``: ``cluster_size ← decay·cluster_size +
      (1−decay)·counts``, ``embed_sum ← decay·embed_sum + (1−decay)·Σ z``, codebook =
      ``embed_sum / cluster_size`` (Laplace-smoothed with ``eps``). **Dead-code reset**: entries
      whose ``cluster_size < threshold`` are replaced by random vectors from ``z_flat`` (their
      running sums reset to the new vector and a size of ``1``), so no code stays unused.

    Nothing here has a gradient; the encoder is trained through the straight-through estimator
    and the commitment loss in ``ResidualVQ``.
    """

    def __init__(self, size: int = CODEBOOK_SIZE, dim: int = 128, decay: float = 0.99, eps: float = 1e-5,
                 threshold: float = 1.0) -> None:
        super().__init__()
        self.size, self.dim, self.decay, self.eps, self.threshold = size, dim, decay, eps, threshold
        self.register_buffer("codebook", torch.zeros(size, dim))
        self.register_buffer("cluster_size", torch.zeros(size))
        self.register_buffer("embed_sum", torch.zeros(size, dim))
        self.register_buffer("initialized", torch.tensor(False))

    def init_from(self, z_flat: torch.Tensor, generator: torch.Generator | None = None) -> None:
        self.codebook.copy_(kmeans(z_flat.float(), self.size, generator=generator))
        self.embed_sum.copy_(self.codebook)
        self.cluster_size.fill_(1.0)
        self.initialized.fill_(True)
        self._inited_cache = True

    def quantize(self, z: torch.Tensor) -> torch.Tensor:
        """Nearest codebook entry in squared Euclidean distance.

        Args:
            z: ``(…, dim)`` latents, any leading shape.
        Returns:
            ``(…,)`` ``long`` codes in ``[0, size)``.
        Steps:
            1. ``flat = z.reshape(-1, dim).float()``.
            2. ``d = ‖flat‖² − 2·flat·Cᵀ + ‖C‖²`` as an ``(N, size)`` matrix (expand the square; one matmul).
            3. Return ``d.argmin(-1).view(z.shape[:-1])``.
        Pitfalls:
            Compute in fp32 even under bf16 autocast: near-ties between entries are decided by digits
            bf16 does not have (``test_rvq_residual_arithmetic`` plants codebooks whose nearest entry
            must come out exactly).
        """
        flat = z.reshape(-1, self.dim).float()
        d = (flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.codebook.t() + self.codebook.pow(2).sum(1)[None])
        return d.argmin(-1).view(z.shape[:-1])

    def dequantize(self, codes: torch.Tensor) -> torch.Tensor:
        return F.embedding(codes, self.codebook)

    @torch.no_grad()
    def ema_update(self, z_flat: torch.Tensor, codes: torch.Tensor) -> None:
        """One EMA step of the codebook plus the dead-code reset (no gradient anywhere).

        ``cluster_size ← decay·cluster_size + (1 − decay)·counts``,
        ``embed_sum ← decay·embed_sum + (1 − decay)·Σ_{assigned} z``, then
        ``codebook = embed_sum / smoothed(cluster_size)`` with the Laplace smoothing
        ``(n_i + eps) / (N + size·eps) · N``, ``N = Σ_i n_i``. Entries with ``cluster_size < threshold``
        are *dead*: each is replaced by a random row of ``z_flat``, its ``embed_sum`` set to that row
        and its ``cluster_size`` to ``1``.

        Args:
            z_flat: ``(N, dim)`` this batch's latents (detached).
            codes: ``(N,)`` their assigned entries.
        Returns:
            ``None``; updates the buffers ``codebook``, ``cluster_size``, ``embed_sum`` in place.
        Steps:
            1. ``counts (size,)`` = ``index_add_`` of ones at ``codes``; ``sums (size, dim)`` = ``index_add_`` of ``z_flat`` at ``codes``.
            2. ``cluster_size.mul_(decay).add_(counts, alpha=1 − decay)``; the same for ``embed_sum`` with ``sums``.
            3. ``n = cluster_size.sum()``; ``smoothed = (cluster_size + eps) / (n + size·eps) · n``; ``codebook = embed_sum / smoothed[:, None]``.
            4. ``dead = cluster_size < threshold``; ``fresh = z_flat[randint(0, N, (size,))]``.
            5. ``codebook.copy_(where(dead, fresh, codebook))``; ``embed_sum.copy_(where(dead, fresh, embed_sum))``; ``cluster_size.copy_(where(dead, 1, cluster_size))``.
        Pitfalls:
            ``test_vq_ema_update_and_dead_code_reset`` checks the exact cluster sizes ``[1.5, 1.0, 1.0]``
            after one step with ``decay = 0.5`` and that entry 3 became a row of ``z``. Write the reset
            with ``torch.where`` over all entries rather than indexing ``dead.nonzero()``: the latter is
            a host sync per codebook per step and halves training speed on a GPU.
        """
        z_flat = z_flat.float()
        counts = torch.zeros(self.size, device=z_flat.device).index_add_(0, codes, torch.ones_like(codes, dtype=z_flat.dtype))
        sums = torch.zeros_like(self.embed_sum).index_add_(0, codes, z_flat)
        self.cluster_size.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        self.embed_sum.mul_(self.decay).add_(sums, alpha=1 - self.decay)
        n = self.cluster_size.sum()
        smoothed = (self.cluster_size + self.eps) / (n + self.size * self.eps) * n
        codebook = self.embed_sum / smoothed[:, None]
        # dead-code reset, written without a host sync: draw a replacement for every entry and
        # keep it only where the running cluster size has fallen below the threshold
        dead = self.cluster_size < self.threshold
        fresh = z_flat[torch.randint(0, z_flat.shape[0], (self.size,), device=z_flat.device)]
        self.codebook.copy_(torch.where(dead[:, None], fresh, codebook))
        self.embed_sum.copy_(torch.where(dead[:, None], fresh, self.embed_sum))
        self.cluster_size.copy_(torch.where(dead, torch.ones_like(self.cluster_size), self.cluster_size))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantise ``z`` and, in training mode, move the codebook.

        Args:
            z: ``(…, dim)`` latents.
        Returns:
            ``(q, codes)``: ``q (…, dim)`` the selected entries cast to ``z.dtype`` (no gradient path
            to ``z``; ``ResidualVQ`` adds the straight-through estimator), ``codes (…,)``.
        Steps:
            1. If ``self.training`` and not ``self._inited()``: ``self.init_from(z.reshape(-1, dim).detach())`` (k-means on the first batch).
            2. ``codes = self.quantize(z.detach())``.
            3. ``q = self.dequantize(codes).to(z.dtype)``.
            4. If ``self.training``: ``self.ema_update(z.reshape(-1, dim).detach(), codes.reshape(-1))``.
            5. Return ``(q, codes)``.
        Pitfalls:
            ``test_split_rvq_sums_semantic_and_acoustic`` calls the module once in ``train()`` (which
            must initialise *and* update) and then in ``eval()``, where the codebooks must not move.
        """
        if self.training and not self._inited():
            self.init_from(z.reshape(-1, self.dim).detach())
        codes = self.quantize(z.detach())
        q = self.dequantize(codes).to(z.dtype)
        if self.training:
            self.ema_update(z.reshape(-1, self.dim).detach(), codes.reshape(-1))
        return q, codes

    def _inited(self) -> bool:
        # cache the flag on the host: reading a GPU buffer every call is a sync per layer
        if not getattr(self, "_inited_cache", False):
            self._inited_cache = bool(self.initialized)
        return self._inited_cache


class ResidualVQ(nn.Module):
    """``n_q`` quantizers in series (SoundStream §III-C): quantizer ``k`` codes the residual left by
    quantizers ``< k``; the reconstruction is the sum of all selected entries.

    ``forward(z (B, T, D), n_q=None) → (q (B, T, D), codes (B, n_q, T), commit_loss)``:
      ``r_0 = z``; for ``k``: ``q_k, c_k = vq_k(r_k)``; ``r_{k+1} = r_k − q_k``;
      ``commit_loss = mean_k MSE(r_k, sg(q_k))`` (EnCodec's per-layer commitment, weight applied
      by the caller); output ``q = z + sg(Σ q_k − z)`` (straight-through: the decoder sees the
      quantised vector, the encoder gets the identity gradient).
    ``encode(z, n_q) → codes`` runs the same loop without state; ``decode(codes) → Σ_k
    codebook_k[codes_k]`` (the "residual arithmetic" the tests check: decode(encode(z)) is
    exactly the sum of the chosen entries, and the residual norm is non-increasing in k).
    """

    def __init__(self, n_q: int = N_Q, size: int = CODEBOOK_SIZE, dim: int = 128, decay: float = 0.99,
                 threshold: float = 1.0) -> None:
        super().__init__()
        self.n_q, self.size, self.dim = n_q, size, dim
        self.layers = nn.ModuleList(VectorQuantizer(size, dim, decay, threshold=threshold) for _ in range(n_q))

    def forward(self, z: torch.Tensor, n_q: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Residual quantisation with the straight-through estimator and EnCodec's commitment loss.

        ``r_0 = z``; for ``k < n_q``: ``q_k, c_k = vq_k(r_k)`` and ``r_{k+1} = r_k − q_k``. The
        reconstruction is ``Σ_k q_k`` and the quantisation error is exactly the last residual ``r_{n_q}``.

        Args:
            z: ``(B, T, D)`` encoder latents.
            n_q: quantizers to use (``None`` = all; a smaller value is quantizer dropout).
        Returns:
            ``(q_st, codes, commit)``: ``q_st (B, T, D)`` equal in value to ``Σ_k q_k`` with
            ``∂q_st/∂z = I``; ``codes (B, n_q, T)``; ``commit`` the scalar ``mean_k MSE(r_k, sg(q_k))``.
        Steps:
            1. ``residual = z``; ``total = zeros_like(z)``; empty lists for codes and losses.
            2. For ``k in range(n_q)``: ``q, c = self.layers[k](residual)``; append ``F.mse_loss(residual, q.detach())``; ``residual = residual − q``; ``total = total + q``; append ``c``.
            3. ``q_st = z + (total − z).detach()``.
            4. Return ``q_st, stack(codes, 1), stack(losses).mean()``.
        Pitfalls:
            ``test_rvq_residual_arithmetic`` checks that ``q_st`` *equals* the decoded codes, that
            ``∂(Σ q_st)/∂z`` is all ones, and the commitment value with the residual (not ``z``) as the
            input of every layer after the first.
        """
        n_q = n_q or self.n_q
        residual, total, codes, losses = z, torch.zeros_like(z), [], []
        for k in range(n_q):
            q, c = self.layers[k](residual)
            losses.append(F.mse_loss(residual, q.detach()))
            residual = residual - q
            total = total + q
            codes.append(c)
        q_st = z + (total - z).detach()
        return q_st, torch.stack(codes, 1), torch.stack(losses).mean()

    @torch.no_grad()
    def encode(self, z: torch.Tensor, n_q: int | None = None) -> torch.Tensor:
        """Codes only, without touching the codebooks (inference and tokenisation).

        Args:
            z: ``(B, T, D)`` latents.
            n_q: quantizers to use (``None`` = all).
        Returns:
            ``codes (B, n_q, T)``.
        Steps:
            1. ``residual = z``.
            2. For each layer ``k < n_q``: ``c = layers[k].quantize(residual)``; append ``c``; ``residual = residual − layers[k].dequantize(c).to(z.dtype)``.
            3. Return ``stack(codes, 1)``.
        """
        n_q = n_q or self.n_q
        residual, codes = z, []
        for k in range(n_q):
            c = self.layers[k].quantize(residual)
            codes.append(c)
            residual = residual - self.layers[k].dequantize(c).to(z.dtype)
        return torch.stack(codes, 1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Sum of the selected entries, ``Σ_k codebook_k[codes[:, k]]``.

        Args:
            codes: ``(B, n, T)`` with ``n ≤ n_q`` (fewer codebooks = a coarser reconstruction).
        Returns:
            ``(B, T, D)``.
        Steps:
            1. ``out = 0``.
            2. For ``k in range(codes.shape[1])``: ``out = out + self.layers[k].dequantize(codes[:, k])``.
            3. Return ``out``.
        """
        out = 0
        for k in range(codes.shape[1]):
            out = out + self.layers[k].dequantize(codes[:, k])
        return out


class SplitResidualVQ(nn.Module):
    """Mimi's split RVQ (Défossez et al. 2024, §3.3): a single *semantic* quantizer and an
    acoustic RVQ of ``n_q − 1`` layers both quantise the same latent, and their outputs are
    summed. The semantic codebook is trained with an extra distillation loss (§3), and the
    acoustic quantizers are freed from having to code "what the semantic one left out".
    Same interface as ``ResidualVQ``; ``codes[:, 0]`` is the semantic codebook. ``n_q=1``
    means "semantic only"."""

    def __init__(self, n_q: int = N_Q, size: int = CODEBOOK_SIZE, dim: int = 128, decay: float = 0.99,
                 threshold: float = 1.0) -> None:
        super().__init__()
        self.n_q, self.size, self.dim = n_q, size, dim
        self.semantic = ResidualVQ(1, size, dim, decay, threshold)
        self.acoustic = ResidualVQ(n_q - 1, size, dim, decay, threshold)

    def forward(self, z: torch.Tensor, n_q: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantise ``z`` twice in parallel (semantic VQ and acoustic RVQ) and sum the results.

        Args:
            z: ``(B, T, D)`` latents.
            n_q: total codebooks to use (``1`` = semantic only; ``None`` = all).
        Returns:
            ``(q, codes, commit)`` as in ``ResidualVQ.forward``: ``q = q_s + q_a``, ``codes (B, n_q, T)``
            with the semantic code first, ``commit`` the per-codebook mean ``(l_s + l_a·(n_q − 1)) / n_q``.
        Steps:
            1. ``q_s, c_s, l_s = self.semantic(z)``; store ``self.last_semantic = q_s`` for ``distill_loss``.
            2. If ``n_q == 1``: return ``q_s, c_s, l_s``.
            3. ``q_a, c_a, l_a = self.acoustic(z, n_q − 1)``: on ``z``, *not* on ``z − q_s`` (that is the "split").
            4. Return ``q_s + q_a, cat([c_s, c_a], 1), (l_s + l_a·(n_q − 1)) / n_q``.
        Pitfalls:
            ``test_split_rvq_sums_semantic_and_acoustic`` checks ``decode(codes) == semantic.decode(codes[:, :1])
            + acoustic.decode(codes[:, 1:])`` and that ``forward`` in eval mode returns that sum.
        """
        n_q = n_q or self.n_q
        q_s, c_s, l_s = self.semantic(z)
        self.last_semantic = q_s                      # read by the distillation loss
        if n_q == 1:
            return q_s, c_s, l_s
        q_a, c_a, l_a = self.acoustic(z, n_q - 1)
        return q_s + q_a, torch.cat([c_s, c_a], 1), (l_s + l_a * (n_q - 1)) / n_q

    @torch.no_grad()
    def encode(self, z: torch.Tensor, n_q: int | None = None) -> torch.Tensor:
        n_q = n_q or self.n_q
        c_s = self.semantic.encode(z)
        if n_q == 1:
            return c_s
        return torch.cat([c_s, self.acoustic.encode(z, n_q - 1)], 1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        out = self.semantic.decode(codes[:, :1])
        if codes.shape[1] > 1:
            out = out + self.acoustic.decode(codes[:, 1:])
        return out


def codebook_usage(codes: torch.Tensor, size: int = CODEBOOK_SIZE) -> tuple[float, float]:
    """Fraction of entries used and perplexity of the empirical code distribution.

    A healthy 1024-entry codebook uses nearly all of its entries with a perplexity in the
    hundreds; codebook collapse shows up here first.

    Args:
        codes: ``(…,)`` integer codes of one codebook.
        size: codebook size.
    Returns:
        ``(used, perplexity)`` as Python floats: ``used = |{c : n_c > 0}| / size``,
        ``perplexity = exp(−Σ_c p_c log p_c)`` with ``p_c = n_c / N`` over the used entries.
    Steps:
        1. ``counts = bincount(codes.reshape(-1), minlength=size).float()``.
        2. ``p = counts / counts.sum()``; keep the entries with ``p > 0``.
        3. Return ``float((counts > 0).float().mean()), float(exp(−(p · log p).sum()))``.
    """
    counts = torch.bincount(codes.reshape(-1), minlength=size).float()
    p = counts / counts.sum()
    nz = p[p > 0]
    return float((counts > 0).float().mean()), float(torch.exp(-(nz * nz.log()).sum()))


def bitrate_bps(n_q: int, codebook_size: int = CODEBOOK_SIZE, frame_rate: int = FRAME_RATE) -> float:
    """Bits per second of the token stream, ``frame_rate · n_q · log2(codebook_size)``.

    Args:
        n_q: codebooks kept.
        codebook_size: entries per codebook (``log2`` of it is the bits per code).
        frame_rate: frames per second.
    Returns:
        bits per second as a float: 8 codebooks of 1024 at 50 Hz = 4000 bps (raw 16-bit PCM at
        16 kHz is 256,000 bps); one codebook = 500 bps.
    Steps:
        1. Return ``frame_rate * n_q * math.log2(codebook_size)``.
    """
    return frame_rate * n_q * math.log2(codebook_size)


# --------------------------------------------------------------------------- #
# §3  Codec, losses, semantic distillation
# --------------------------------------------------------------------------- #


class Codec(nn.Module):
    """SoundStream/EnCodec-style neural codec: ``Encoder → (Split)RVQ → Decoder``.

    * ``encode(wav (B, N)) → codes (B, n_q, T)``: right-pad ``N`` to a multiple of ``HOP``,
      ``T = ceil(N / HOP)``.
    * ``decode(codes) → wav (B, T · HOP)``.
    * ``forward(wav, n_q=None) → (wav_hat, codes, commit_loss)`` for training; ``n_q`` < ``self.n_q``
      is *quantizer dropout* (SoundStream §III-C): training with a random number of codebooks makes
      the first codebooks carry the most, so one model serves every bitrate from
      ``bitrate_bps(1)`` to ``bitrate_bps(n_q)``.
    """

    def __init__(self, channels: int = 32, strides: tuple[int, ...] = STRIDES, latent_dim: int = 128,
                 n_q: int = N_Q, codebook_size: int = CODEBOOK_SIZE, split: bool = False,
                 decay: float = 0.99, threshold: float = 1.0) -> None:
        super().__init__()
        self.hop = math.prod(strides)
        self.n_q, self.codebook_size, self.split = n_q, codebook_size, split
        self.encoder = Encoder(channels, strides, latent_dim)
        rvq_cls = SplitResidualVQ if split else ResidualVQ
        self.rvq = rvq_cls(n_q, codebook_size, latent_dim, decay, threshold)
        self.decoder = Decoder(channels, strides, latent_dim)

    def _pad(self, wav: torch.Tensor) -> torch.Tensor:
        n = wav.shape[-1]
        rem = (-n) % self.hop
        return F.pad(wav, (0, rem)) if rem else wav

    def forward(self, wav: torch.Tensor, n_q: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Training forward: encode, quantise with ``n_q`` codebooks, decode.

        Args:
            wav: ``(B, N)`` waveform; ``N`` is right-padded to a multiple of ``self.hop``.
            n_q: codebooks to use this step (``None`` = all; the training loop draws a random ``n_q``
                for quantizer dropout).
        Returns:
            ``(wav_hat (B, N_padded), codes (B, n_q, T), commit)``.
        Steps:
            1. ``wav = self._pad(wav)``.
            2. ``z = self.encoder(wav)``.
            3. ``q, codes, commit = self.rvq(z.float(), n_q)`` (the quantiser runs in fp32 even under autocast).
            4. Return ``self.decoder(q.to(z.dtype)), codes, commit``.
        """
        wav = self._pad(wav)
        z = self.encoder(wav)
        q, codes, commit = self.rvq(z.float(), n_q)
        return self.decoder(q.to(z.dtype)), codes, commit

    @torch.no_grad()
    def encode(self, wav: torch.Tensor, n_q: int | None = None) -> torch.Tensor:
        """Waveform → codes (no gradient).

        Args:
            wav: ``(B, N)``.
            n_q: codebooks (``None`` = all).
        Returns:
            ``(B, n_q, ceil(N / hop))``.
        Steps:
            1. ``z = self.encoder(self._pad(wav)).float()``.
            2. Return ``self.rvq.encode(z, n_q)``.
        """
        return self.rvq.encode(self.encoder(self._pad(wav)).float(), n_q)

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Codes → waveform (no gradient).

        Args:
            codes: ``(B, n, T)`` with ``n ≤ n_q``.
        Returns:
            ``(B, T · hop)`` samples.
        Steps:
            1. ``q = self.rvq.decode(codes)``.
            2. Return ``self.decoder(q)``.
        """
        return self.decoder(self.rvq.decode(codes))


MEL_SCALES = (7, 8, 9, 10, 11)   # n_fft = 2^s: 128 … 2048 samples (8 … 128 ms at 16 kHz)


def multi_scale_mel_loss(x: torch.Tensor, y: torch.Tensor, sample_rate: int = SR,
                         scales: tuple[int, ...] = MEL_SCALES) -> torch.Tensor:
    """EnCodec's multi-scale log-mel reconstruction loss (Défossez et al. 2022, eq. 1).

    For every scale ``s``: ``L_s(x) = log_mel_spectrogram(x, n_fft = 2^s, hop = 2^s / 4,
    n_mels = min(64, 2^s / 4))`` (Module 6's front end, floor ``1e-5``), ``Δ = L_s(x) − L_s(y)``, and
    the scale's term is ``mean|Δ| + sqrt(mean Δ²)`` (an L1 and an L2 term). The loss is the mean
    over scales. Zero iff the spectrograms agree at every scale; the short windows see onsets and
    the long windows see pitch; blind to phase.

    Args:
        x: ``(B, N)`` reference waveform.
        y: ``(B, N)`` reconstruction.
        sample_rate: Hz.
        scales: the exponents ``s``; ``2^7 … 2^11`` = 8 … 128 ms windows at 16 kHz.
    Returns:
        scalar tensor.
    Steps:
        1. For each ``s``: ``n_fft = 2**s``, ``n_mels = min(64, n_fft // 4)``.
        2. ``lx, ly = log_mel_spectrogram(·, sample_rate, n_fft, n_fft // 4, n_mels)`` for ``x`` and ``y``.
        3. ``d = lx − ly``; accumulate ``d.abs().mean() + d.pow(2).mean().sqrt()``.
        4. Return the sum divided by ``len(scales)``.
    Pitfalls:
        ``test_multi_scale_mel_loss_matches_torchaudio_and_is_zero_on_identity`` compares against
        ``torchaudio.transforms.MelSpectrogram`` at two scales to 1e-3: use ``hop = n_fft / 4`` and the
        ``min(64, n_fft / 4)`` bin rule, not Module 6's 80-bin default.
    """
    total = 0.0
    for s in scales:
        n_fft = 2 ** s
        n_mels = min(64, n_fft // 4)
        lx = log_mel_spectrogram(x, sample_rate, n_fft, n_fft // 4, n_mels)
        ly = log_mel_spectrogram(y, sample_rate, n_fft, n_fft // 4, n_mels)
        d = lx - ly
        total = total + d.abs().mean() + d.pow(2).mean().sqrt()
    return total / len(scales)


def codec_loss(wav: torch.Tensor, wav_hat: torch.Tensor, commit: torch.Tensor, lambda_t: float = 0.1,
               lambda_f: float = 1.0, lambda_w: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    """``λ_t · L1(wav, wav_hat) + λ_f · multi_scale_mel_loss + λ_w · commit`` (EnCodec's weights
    without the adversarial and feature-matching terms, which this module omits). Returns the
    total and a dict of the parts for logging."""
    l_t = (wav - wav_hat).abs().mean()
    l_f = multi_scale_mel_loss(wav, wav_hat)
    total = lambda_t * l_t + lambda_f * l_f + lambda_w * commit
    return total, {"time": float(l_t.detach()), "mel": float(l_f.detach()), "commit": float(commit.detach())}


def distill_loss(q_semantic: torch.Tensor, proj: nn.Module, target: torch.Tensor) -> torch.Tensor:
    """Mimi's semantic distillation (Défossez et al. 2024, §3.3.2): the first codebook's output
    predicts a frozen speech encoder's features.

    Args:
        q_semantic: ``(B, T, D)`` the semantic quantizer's output at the codec frame rate.
        proj: ``Linear(D, Dt)``, trained with the codec.
        target: ``(B, T', Dt)`` teacher features at a lower frame rate with ``T = r·T'`` for an integer
            ``r`` (Module 6's CTC encoder at 25 Hz gives ``r = 2`` for a 50 Hz codec; Mimi averages
            WavLM's 50 Hz down to its 12.5 Hz).
    Returns:
        scalar mean cosine distance ``1 − cos(proj(q̄), target)``.
    Steps:
        1. ``r = T // T'``; ``pooled = q_semantic[:, :r·T'].reshape(B, T', r, D).mean(2)``.
        2. ``pred = proj(pooled)``.
        3. Return ``(1 − F.cosine_similarity(pred, target, dim=-1)).mean()``.
    """
    b, t, d = q_semantic.shape
    t_tgt = target.shape[1]
    r = t // t_tgt
    pooled = q_semantic[:, : r * t_tgt].reshape(b, t_tgt, r, d).mean(2)
    pred = proj(pooled)
    return (1 - F.cosine_similarity(pred, target, dim=-1)).mean()


def snr_db(x: torch.Tensor, y: torch.Tensor) -> float:
    """Signal-to-noise ratio ``10 log10(‖x‖² / ‖x − y‖²)`` of a reconstruction ``y`` of ``x``."""
    n = min(x.shape[-1], y.shape[-1])
    x, y = x[..., :n], y[..., :n]
    return float(10 * torch.log10(x.pow(2).sum() / (x - y).pow(2).sum().clamp_min(1e-12)))


# --------------------------------------------------------------------------- #
# §4  The delay pattern
# --------------------------------------------------------------------------- #


def delay_pattern(codes: torch.Tensor, pad: int = AUDIO_PAD) -> torch.Tensor:
    """MusicGen's delay interleaving (Copet et al. 2023, §2.2): shift codebook ``k`` right by ``k`` steps.

    Column ``s`` of the result holds ``codes[:, k, s − k]``, so one decoder step predicts codebook 0 of
    frame ``s`` together with codebook 1 of frame ``s − 1``, …: the coarse code of a frame is in the
    input one step before its finer codes are drawn, and the sequence grows by ``K − 1`` steps
    instead of ``K×`` (flattening).

    Args:
        codes: ``(B, K, T)`` integer codes.
        pad: filler for the ``K(K − 1)`` holes (``AUDIO_PAD``).
    Returns:
        ``(B, K, T + K − 1)``.
    Steps:
        1. ``out = full((B, K, T + K − 1), pad)`` with the dtype and device of ``codes``.
        2. For ``i in range(K)``: ``out[:, i, i:i + T] = codes[:, i]``.
        3. Return ``out``.
    Pitfalls:
        ``test_delay_pattern_layout_and_inverse`` spells out every cell for ``K = 3, T = 4``: the holes
        are top-right for codebook 0 and bottom-left for codebook ``K − 1``.
    """
    b, k, t = codes.shape
    out = torch.full((b, k, t + k - 1), pad, dtype=codes.dtype, device=codes.device)
    for i in range(k):
        out[:, i, i:i + t] = codes[:, i]
    return out


def undelay_pattern(delayed: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`delay_pattern`: ``codes[:, k, t] = delayed[:, k, t + k]``.

    Args:
        delayed: ``(B, K, S)`` with ``S = T + K − 1``.
    Returns:
        ``(B, K, T)``.
    Steps:
        1. ``T = S − K + 1``.
        2. Return ``stack([delayed[:, i, i:i + T] for i in range(K)], 1)``.
    """
    b, k, s = delayed.shape
    t = s - k + 1
    return torch.stack([delayed[:, i, i:i + t] for i in range(k)], 1)


# --------------------------------------------------------------------------- #
# §5  The audio language model
# --------------------------------------------------------------------------- #


@dataclass
class AudioLMConfig:
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 16
    d_ff: int = 1344
    n_q: int = N_Q
    audio_vocab: int = AUDIO_VOCAB
    text_vocab: int = TEXT_VOCAB
    context_length: int = 1024
    rope_theta: float = 10000.0


class AudioLM(nn.Module):
    """One causal decoder over ``1 + K`` parallel streams (Moshi's multi-stream layout, Défossez
    et al. 2024 §3.4; with K audio streams through the delay pattern instead of a depth
    transformer).

    Input at step ``s``: ``text_emb(text[s]) + Σ_k audio_emb_k(audio[k, s])``: the text token
    (a BPE id, ``TEXT_PAD`` when no word starts here, ``TEXT_BOS``/``TEXT_EOS``) and the K
    codebook tokens of the delayed audio (``AUDIO_PAD`` where the stream is silent). Blocks are
    the base model's ``TransformerBlock`` (RMSNorm, causal attention with RoPE, SwiGLU).
    Output at step ``s``: ``text_logits (B, S, text_vocab)`` and ``audio_logits (B, K, S,
    audio_vocab)``, each predicting the *next* step's token on its own stream.

    The two uses of the same class differ only in what the streams hold:
      * TTS (VALL-E / CosyVoice): text occupies a prefix (audio = PAD), then audio (text = PAD).
      * Speech LM with inner monologue (Moshi): text tokens sit at the frame where their word
        starts, ``text_lead`` steps *ahead* of the audio of that word, and both streams carry loss.
    """

    def __init__(self, cfg: AudioLMConfig = AudioLMConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.text_emb = nn.Embedding(cfg.text_vocab, d)
        self.audio_emb = nn.ModuleList(nn.Embedding(cfg.audio_vocab, d) for _ in range(cfg.n_q))
        rope = RotaryPositionalEmbedding(cfg.rope_theta, d // cfg.num_heads, cfg.context_length)
        self.layers = nn.ModuleList(TransformerBlock(d, cfg.num_heads, cfg.d_ff, rope) for _ in range(cfg.num_layers))
        self.ln_final = RMSNorm(d)
        self.text_head = Linear(d, cfg.text_vocab)
        self.audio_head = Linear(d, cfg.n_q * cfg.audio_vocab)
        for e in list(self.audio_emb) + [self.text_emb]:
            nn.init.normal_(e.weight, std=0.02)

    def embed(self, text: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        """Sum of the text embedding and the K codebook embeddings at every step.

        Args:
            text: ``(B, S)`` text-stream ids in ``[0, text_vocab)``.
            audio: ``(B, K, S)`` audio-stream ids in ``[0, audio_vocab)``.
        Returns:
            ``(B, S, d_model)``.
        Steps:
            1. ``x = self.text_emb(text)``.
            2. For ``k, emb in enumerate(self.audio_emb)``: ``x = x + emb(audio[:, k])``.
            3. Return ``x``.
        Pitfalls:
            One table *per codebook*: the same integer means different things on different codebooks
            (``test_audio_lm_embedding_is_sum_and_outputs_have_the_right_shapes`` builds the expected
            sum from ``audio_emb[k]``).
        """
        x = self.text_emb(text)
        for k, emb in enumerate(self.audio_emb):
            x = x + emb(audio[:, k])
        return x

    def forward(self, text: torch.Tensor, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the base blocks over the summed streams and read both heads.

        Args:
            text: ``(B, S)``.
            audio: ``(B, K, S)``.
        Returns:
            ``(text_logits (B, S, text_vocab), audio_logits (B, K, S, audio_vocab))``; the logits at step
            ``s`` predict step ``s + 1`` on each stream.
        Steps:
            1. ``x = self.embed(text, audio)``; ``pos = arange(S)``.
            2. For each block: ``x = layer(x, pos)`` (causal attention with RoPE, as in the base model).
            3. ``h = self.ln_final(x)``.
            4. ``text_logits = self.text_head(h)``.
            5. ``audio_logits = self.audio_head(h).view(B, S, K, audio_vocab).transpose(1, 2)``.
        Pitfalls:
            The audio head is one ``Linear(d, K·V)``: reshape to ``(B, S, K, V)`` *then* move ``K`` forward.
            The causality check perturbs steps ``≥ 4`` and requires steps ``< 4`` unchanged.
        """
        b, s = text.shape
        x = self.embed(text, audio)
        pos = torch.arange(s, device=text.device)
        for layer in self.layers:
            x = layer(x, pos)
        h = self.ln_final(x)
        text_logits = self.text_head(h)
        audio_logits = self.audio_head(h).view(b, s, self.cfg.n_q, self.cfg.audio_vocab).transpose(1, 2)
        return text_logits, audio_logits

    def load_base_lm(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Initialise from the base TinyStories ``TransformerLM`` (CosyVoice 2 starts its speech
        LM from the Qwen2.5-0.5B text LLM for the same reason): copy the blocks and final norm, the token
        embedding into the first 10k rows of ``text_emb`` and ``lm_head`` into ``text_head``."""
        own = self.state_dict()
        for k, v in state_dict.items():
            if k.startswith("layers.") or k == "ln_final.weight":
                own[k].copy_(v)
        n = state_dict["token_embeddings.weight"].shape[0]
        own["text_emb.weight"][:n].copy_(state_dict["token_embeddings.weight"])
        own["text_head.weight"][:n].copy_(state_dict["lm_head.weight"])
        self.load_state_dict(own)


def stream_loss(text_logits: torch.Tensor, audio_logits: torch.Tensor, text: torch.Tensor, audio: torch.Tensor,
                text_mask: torch.Tensor, audio_mask: torch.Tensor,
                codebook_weights: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Next-step cross-entropy on both streams, masked per target position.

    Logits at step ``s`` predict the tokens at ``s + 1``; the masks say which *target* positions
    count (False for padding, and for the whole text stream of a TTS batch).

    Args:
        text_logits: ``(B, S, V_text)``.
        audio_logits: ``(B, K, S, V_audio)``.
        text: ``(B, S)`` text-stream tokens (the loss uses ``text[:, 1:]`` as targets).
        audio: ``(B, K, S)`` audio-stream tokens.
        text_mask: ``(B, S − 1)`` bool, True where target step ``s + 1`` of the text stream counts.
        audio_mask: ``(B, S − 1)`` bool, the same for all K codebooks of the audio stream.
        codebook_weights: optional ``(K,)``, normalised to mean 1 and multiplied into the audio mask
            (``--cb0-weight`` lets the semantic codebook count for more).
    Returns:
        ``(text_loss, audio_loss)``: the text mean over masked positions; the audio mean over masked
        positions *and* the K codebooks (MusicGen weights codebooks equally).
    Steps:
        1. ``ce_t = cross_entropy(text_logits[:, :-1] flattened, text[:, 1:] flattened, reduction="none")`` reshaped to ``(B, S − 1)``.
        2. ``text_loss = (ce_t · text_mask).sum() / text_mask.sum().clamp_min(1)``.
        3. ``ce_a`` likewise from ``audio_logits[:, :, :-1]`` and ``audio[:, :, 1:]`` → ``(B, K, S − 1)``.
        4. ``m = audio_mask[:, None].expand_as(ce_a).float()``; with weights ``m = m · (w / w.mean())[None, :, None]``.
        5. ``audio_loss = (ce_a · m).sum() / m.sum().clamp_min(1)``.
    Pitfalls:
        ``test_stream_loss_masks_and_averages`` has a row whose text mask is all False: divide by
        ``clamp_min(1)``, never by the raw count.
    """
    tl = text_logits[:, :-1]
    tt = text[:, 1:]
    ce_t = F.cross_entropy(tl.reshape(-1, tl.shape[-1]), tt.reshape(-1), reduction="none").view(tt.shape)
    text_loss = (ce_t * text_mask).sum() / text_mask.sum().clamp_min(1)
    al = audio_logits[:, :, :-1]
    at = audio[:, :, 1:]
    ce_a = F.cross_entropy(al.reshape(-1, al.shape[-1]), at.reshape(-1), reduction="none").view(at.shape)
    m = audio_mask[:, None].expand_as(ce_a).float()
    if codebook_weights is not None:
        w = codebook_weights.to(ce_a) / codebook_weights.float().mean()
        m = m * w[None, :, None]
    audio_loss = (ce_a * m).sum() / m.sum().clamp_min(1)
    return text_loss, audio_loss


# --------------------------------------------------------------------------- #
# §6  Forced alignment and the monologue stream
# --------------------------------------------------------------------------- #


def ctc_forced_align(log_probs: torch.Tensor, targets: torch.Tensor, blank: int = 0) -> torch.Tensor:
    """Viterbi forced alignment of ONE sequence: Module 6's CTC forward recursion with ``max`` in
    place of ``logsumexp``, plus back-pointers (Graves et al. 2006).

    Over the extended label sequence ``l' = [blank, l_1, blank, l_2, …, l_S, blank]`` (length
    ``2S + 1``), state ``s`` at frame ``t`` may come from ``s`` (stay), ``s − 1``, or ``s − 2`` when
    ``l'_s ≠ blank`` and ``l'_s ≠ l'_{s−2}`` (skip the blank between two different labels). The
    best path must end in state ``2S`` or ``2S − 1``.

    Args:
        log_probs: ``(T, C)`` log-posteriors of the CTC model.
        targets: ``(S,)`` label ids, ``S ≥ 1``, no blanks.
        blank: the blank id (0 in Module 6).
    Returns:
        ``(T,)`` ``long`` path of labels (``blank`` or a target symbol) that collapses to ``targets``;
        identical to ``torchaudio.functional.forced_align``.
    Steps:
        1. Build ``ext`` (``n = 2S + 1`` states) and ``skip_ok[s] = ext[s] ≠ blank and ext[s] ≠ ext[s − 2]`` for ``s ≥ 2``.
        2. ``alpha = −1e30`` everywhere except ``alpha[0] = lp[0, ext[0]]`` and ``alpha[1] = lp[0, ext[1]]``; ``back[0] = arange(n)``.
        3. For ``t = 1 … T − 1``: candidates ``stay = alpha``, ``prev1 = alpha shifted by 1``, ``prev2 = alpha shifted by 2`` masked by ``skip_ok``; ``best = argmax`` over the three; ``alpha = max + lp[t, ext]``; ``back[t] = arange(n) − best``.
        4. ``end = n − 1`` if ``n == 1`` or ``alpha[n − 1] ≥ alpha[n − 2]`` else ``n − 2``.
        5. Walk back over ``t = T − 1 … 0``: ``path[t] = ext[s]``; ``s = back[t, s]``.
    Pitfalls:
        Use ``−1e30``, not ``−inf``: ``−inf − (−inf)`` and ``argmax`` over an all-``−inf`` row give NaNs
        or arbitrary back-pointers. Order the candidates ``stay, prev1, prev2`` and let ``argmax`` take
        the first maximum; that tie rule is the one that matches torchaudio on the random posteriors of
        ``test_ctc_forced_align_matches_torchaudio``.
    """
    t_max, _ = log_probs.shape
    s_len = int(targets.shape[0])
    ext = torch.full((2 * s_len + 1,), blank, dtype=torch.long)
    ext[1::2] = targets
    n = ext.shape[0]
    lp = log_probs.float().cpu()
    NEG = -1e30
    skip_ok = torch.zeros(n, dtype=torch.bool)
    skip_ok[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    alpha = torch.full((n,), NEG)
    alpha[0] = lp[0, ext[0]]
    if n > 1:
        alpha[1] = lp[0, ext[1]]
    back = torch.zeros(t_max, n, dtype=torch.long)
    back[0] = torch.arange(n)
    for t in range(1, t_max):
        stay = alpha
        prev1 = torch.cat([torch.tensor([NEG]), alpha[:-1]])
        prev2 = torch.cat([torch.tensor([NEG, NEG]), alpha[:-2]])
        prev2 = torch.where(skip_ok, prev2, torch.tensor(NEG))
        cands = torch.stack([stay, prev1, prev2])                  # (3, n)
        best = cands.argmax(0)
        alpha = cands.max(0).values + lp[t, ext]
        back[t] = torch.arange(n) - best
    end = n - 1 if n == 1 or alpha[n - 1] >= alpha[n - 2] else n - 2
    path = torch.zeros(t_max, dtype=torch.long)
    s = end
    for t in range(t_max - 1, -1, -1):
        path[t] = ext[s]
        s = int(back[t, s])
    return path


def word_start_frames(path: torch.Tensor, space_id: int, blank: int = 0) -> list[int]:
    """Frame at which each word's first letter is emitted along an aligned character path.

    A new word starts at the first non-blank, non-space label after a space (or at the beginning).

    Args:
        path: ``(T,)`` labels from :func:`ctc_forced_align` over characters (blanks, spaces, letters).
        space_id: the space character's id.
        blank: the CTC blank.
    Returns:
        list of frame indices, one per word, in order.
    Steps:
        1. ``in_word = False``; walk ``t, lab`` over ``path.tolist()``.
        2. Skip blanks; a space sets ``in_word = False``.
        3. Any other label while ``not in_word`` appends ``t`` and sets ``in_word = True``.
    Pitfalls:
        A letter repeated over consecutive frames (``5, 5``) is one emission, not two words: only the
        transition into a word counts (``test_word_start_frames_and_monologue_stream``).
    """
    starts, in_word = [], False
    for t, lab in enumerate(path.tolist()):
        if lab == blank:
            continue
        if lab == space_id:
            in_word = False
        elif not in_word:
            starts.append(t)
            in_word = True
    return starts


def monologue_stream(word_tokens: list[list[int]], word_starts: list[int], n_frames: int,
                     pad: int = TEXT_PAD) -> torch.Tensor:
    """Moshi's inner-monologue text stream (Défossez et al. 2024, §3.4.4) at the codec frame rate.

    Args:
        word_tokens: BPE ids of each word, ``[[t_11, t_12, …], [t_21, …], …]``.
        word_starts: start frame of each word, already at the codec frame rate (callers rescale from
            the recogniser's 25 Hz).
        n_frames: ``T``, the clip's number of codec frames.
        pad: ``TEXT_PAD``, "no new word at this frame".
    Returns:
        ``(n_frames,)`` ``long``: word ``i``'s tokens at frames ``start_i, start_i + 1, …`` (one per
        frame), ``pad`` elsewhere; a word that would overflow into the next word's start pushes that
        word to the next free frame; anything past ``n_frames`` is dropped.
    Steps:
        1. ``out = full((n_frames,), pad)``; ``cursor = 0``.
        2. For each ``(toks, start)``: ``pos = max(start, cursor)``; write ``toks`` one per frame from ``pos``, stopping at ``n_frames``.
        3. ``cursor = pos`` after the word (the first free frame).
    Pitfalls:
        ``test_word_start_frames_and_monologue_stream`` checks the spill rule: tokens ``[1, 2, 3]`` at
        frame 0 and ``[4]`` at frame 1 give ``[1, 2, 3, 4, pad, pad]``, never an overwrite.
    """
    out = torch.full((n_frames,), pad, dtype=torch.long)
    cursor = 0
    for toks, start in zip(word_tokens, word_starts):
        pos = max(start, cursor)
        for tok in toks:
            if pos >= n_frames:
                break
            out[pos] = tok
            pos += 1
        cursor = pos
    return out


def build_tts_sequence(text_ids: list[int], codes: torch.Tensor, n_q: int = N_Q) -> dict[str, torch.Tensor]:
    """Training sequence for the VALL-E-style prefix TTS (Figure 3a of the handout).

    ``[BOS, t_1 … t_n, EOS]`` on the text stream with the audio stream at PAD, then the delayed
    codes (``T + K − 1`` columns) with the text stream at PAD, then one step with codebook 0 =
    ``AUDIO_EOS`` and the other codebooks at PAD.

    Args:
        text_ids: the ``n`` text tokens (characters via :func:`chars_to_text_ids`, or BPE).
        codes: ``(K, T)`` codec codes of the utterance.
        n_q: ``K``.
    Returns:
        dict with ``text (S,)``, ``audio (K, S)``, ``text_mask (S − 1,)`` all False (no loss on text)
        and ``audio_mask (S − 1,)`` True from the step that predicts the first delayed column through
        the EOS step, where ``S = n + 2 + (T + K − 1) + 1``.
    Steps:
        1. ``d = delay_pattern(codes[None], AUDIO_PAD)[0]``; ``s_text = n + 2``; ``S = s_text + d.shape[1] + 1``.
        2. ``text = full((S,), TEXT_PAD)``; ``text[0] = TEXT_BOS``; ``text[1:n + 1] = text_ids``; ``text[n + 1] = TEXT_EOS``.
        3. ``audio = full((K, S), AUDIO_PAD)``; ``audio[:, s_text:s_text + d.shape[1]] = d``; ``audio[0, −1] = AUDIO_EOS``.
        4. ``text_mask = zeros(S − 1)``; ``audio_mask = zeros(S − 1)``; ``audio_mask[s_text − 1:] = True``.
    Pitfalls:
        Masks index *targets*: the step that predicts column 0 of the audio is ``s_text − 1`` (the
        text's EOS step), so the audio mask starts there, not at ``s_text``
        (``test_build_tts_sequence_layout`` lists every mask entry).
    """
    n = len(text_ids)
    d = delay_pattern(codes[None], AUDIO_PAD)[0]                   # (K, T+K-1)
    s_text = n + 2
    s = s_text + d.shape[1] + 1
    text = torch.full((s,), TEXT_PAD, dtype=torch.long)
    text[0] = TEXT_BOS
    text[1:n + 1] = torch.tensor(text_ids, dtype=torch.long)
    text[n + 1] = TEXT_EOS
    audio = torch.full((n_q, s), AUDIO_PAD, dtype=torch.long)
    audio[:, s_text:s_text + d.shape[1]] = d
    audio[0, -1] = AUDIO_EOS
    text_mask = torch.zeros(s - 1, dtype=torch.bool)
    audio_mask = torch.zeros(s - 1, dtype=torch.bool)
    audio_mask[s_text - 1:] = True
    return {"text": text, "audio": audio, "text_mask": text_mask, "audio_mask": audio_mask}


def build_slm_sequence(text_stream: torch.Tensor, codes: torch.Tensor, text_lead: int,
                       monologue: bool = True, n_q: int = N_Q) -> dict[str, torch.Tensor]:
    """Training sequence for the speech LM with (or without) the inner monologue (Figure 3b).

    Step 0 is ``(TEXT_BOS, PAD)``. From step 1 the text stream runs as given; the delayed audio
    starts ``text_lead`` steps later, so step ``1 + text_lead + s`` holds delayed column ``s``
    (Moshi's "text ahead of audio").

    Args:
        text_stream: ``(T,)`` the monologue at the frame rate (:func:`monologue_stream`).
        codes: ``(K, T)``.
        text_lead: frames the text runs ahead of the audio (10 = 200 ms in the released model).
        monologue: ``False`` = the codec-only baseline: text stream all PAD, text loss off.
        n_q: ``K``.
    Returns:
        dict with ``text (S,)``, ``audio (K, S)``, ``text_mask (S − 1,)`` (all equal to ``monologue``)
        and ``audio_mask (S − 1,)`` (all True), ``S = 1 + max(T, text_lead + T + K − 1)``.
    Steps:
        1. ``d = delay_pattern(codes[None], AUDIO_PAD)[0]``; ``S = 1 + max(T, text_lead + d.shape[1])``.
        2. ``text = full((S,), TEXT_PAD)``; ``text[0] = TEXT_BOS``; if ``monologue``: ``text[1:1 + T] = text_stream``.
        3. ``audio = full((K, S), AUDIO_PAD)``; ``audio[:, 1 + text_lead:1 + text_lead + d.shape[1]] = d``.
        4. ``text_mask = full((S − 1,), monologue)``; ``audio_mask = ones(S − 1)``.
    Pitfalls:
        The baseline must produce the *same* audio tensor as the monologue version
        (``test_build_slm_sequence_layout_and_baseline`` checks ``torch.equal``): the lead is applied
        whether or not there is text.
    """
    t = codes.shape[1]
    d = delay_pattern(codes[None], AUDIO_PAD)[0]
    s = 1 + max(t, text_lead + d.shape[1])
    text = torch.full((s,), TEXT_PAD, dtype=torch.long)
    text[0] = TEXT_BOS
    if monologue:
        text[1:1 + t] = text_stream
    audio = torch.full((n_q, s), AUDIO_PAD, dtype=torch.long)
    audio[:, 1 + text_lead:1 + text_lead + d.shape[1]] = d
    text_mask = torch.full((s - 1,), bool(monologue), dtype=torch.bool)
    audio_mask = torch.ones(s - 1, dtype=torch.bool)
    return {"text": text, "audio": audio, "text_mask": text_mask, "audio_mask": audio_mask}


def collate_streams(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Right-pad a list of sequences to a common length with PAD on both streams and False in
    the masks; returns batched ``text (B, S)``, ``audio (B, K, S)``, masks ``(B, S−1)``."""
    s = max(it["text"].shape[0] for it in items)
    b, k = len(items), items[0]["audio"].shape[0]
    text = torch.full((b, s), TEXT_PAD, dtype=torch.long)
    audio = torch.full((b, k, s), AUDIO_PAD, dtype=torch.long)
    tm = torch.zeros(b, s - 1, dtype=torch.bool)
    am = torch.zeros(b, s - 1, dtype=torch.bool)
    for i, it in enumerate(items):
        n = it["text"].shape[0]
        text[i, :n] = it["text"]
        audio[i, :, :n] = it["audio"]
        tm[i, :n - 1] = it["text_mask"]
        am[i, :n - 1] = it["audio_mask"]
    return {"text": text, "audio": audio, "text_mask": tm, "audio_mask": am}


# --------------------------------------------------------------------------- #
# §7  Sampling
# --------------------------------------------------------------------------- #


def sample_logits(logits: torch.Tensor, temperature: float, top_k: int,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """``logits (…, V)`` → token ids ``(…,)``: greedy if ``temperature == 0``; else divide by the
    temperature, keep the ``top_k`` largest (all if ``top_k <= 0``), sample."""
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k > 0 and top_k < logits.shape[-1]:
        kth = logits.topk(top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits.float(), -1)
    flat = probs.reshape(-1, probs.shape[-1])
    return torch.multinomial(flat, 1, generator=generator).view(probs.shape[:-1])


def _next_tokens(model: AudioLM, text: torch.Tensor, audio: torch.Tensor, temperature: float, top_k: int,
                 generator: torch.Generator | None, allow_eos: bool, sample_text: bool,
                 uncond: tuple[torch.Tensor, torch.Tensor] | None = None,
                 guidance: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """One decoder step on the full prefix (no KV cache: Module 1 has that), returning the
    sampled next text token ``(B,)`` and next audio column ``(B, K)``. Special tokens are
    masked out of the audio distributions (PAD always; EOS unless ``allow_eos`` and only on
    codebook 0) and out of the text distribution (BOS). With ``uncond = (text, audio)`` (the
    same audio behind the null text prefix) the audio logits are classifier-free guided
    (MusicGen §3.1 / Ho & Salimans 2022): ``u + guidance · (c − u)``."""
    text_logits, audio_logits = model(text, audio)
    tl = text_logits[:, -1].float()
    al = audio_logits[:, :, -1].float()                               # (B, K, Va)
    if uncond is not None and guidance != 1.0:
        _, al_u = model(*uncond)
        al = al_u[:, :, -1].float() + guidance * (al - al_u[:, :, -1].float())
    al[..., AUDIO_PAD] = float("-inf")
    al[:, 1:, AUDIO_EOS] = float("-inf")
    if not allow_eos:
        al[:, 0, AUDIO_EOS] = float("-inf")
    tl[:, TEXT_BOS] = float("-inf")
    nxt_audio = sample_logits(al, temperature, top_k, generator)
    if sample_text:
        nxt_text = sample_logits(tl, temperature, top_k, generator)
    else:
        nxt_text = torch.full((text.shape[0],), TEXT_PAD, dtype=torch.long, device=text.device)
    return nxt_text, nxt_audio


def finish_delay(audio: torch.Tensor, n_q: int, pad: int = AUDIO_PAD) -> torch.Tensor:
    """Clean the staircase tail after the last frame's codebook 0 has been emitted.

    The delay pattern still owes ``K − 1`` columns; in the ``j``-th of them (``j = 1 … K − 1``) only
    codebooks ``≥ j`` carry a real frame, and whatever the sampler put in codebooks ``< j`` must
    become PAD so that :func:`undelay_pattern` sees exactly ``T = S − K + 1`` frames.

    Args:
        audio: ``(B, K, S)`` delayed stream whose last ``K − 1`` columns are the tail.
        n_q: ``K``.
        pad: ``AUDIO_PAD``.
    Returns:
        a cleaned copy, same shape.
    Steps:
        1. ``out = audio.clone()``.
        2. For ``j in 1 … K − 1``: ``out[:, :j, S − K + j] = pad``.
    Pitfalls:
        Skipping this shifts the fine codebooks of the last frames by one column; it is audible as a
        click (``test_finish_delay_cleans_the_staircase_tail`` lists the cleaned grid).
    """
    out = audio.clone()
    s = audio.shape[-1]
    for j in range(1, n_q):
        out[:, :j, s - n_q + j] = pad
    return out


@torch.no_grad()
def tts_generate(model: AudioLM, text_ids: list[int], max_frames: int, temperature: float = 0.8, top_k: int = 50,
                 min_frames: int = 10, generator: torch.Generator | None = None, device=None,
                 trace: list | None = None, guidance: float = 1.0) -> tuple[torch.Tensor, bool]:
    """VALL-E/CosyVoice-style prefix TTS through the delay pattern, with optional classifier-free guidance.

    Prefix ``[BOS, text, EOS]`` on the text stream (audio at PAD); then sample the delayed audio
    column by column until codebook 0 emits ``AUDIO_EOS`` (allowed after ``min_frames``) or
    ``max_frames`` columns exist; then draw the ``K − 1`` trailing columns the pattern still owes
    with codebook 0 forced to PAD, clean the staircase and undelay. With ``guidance ≠ 1`` the null
    prefix ``[BOS, TEXT_NULL, EOS]`` is run over the same audio and the audio logits become
    ``u + guidance·(c − u)`` (MusicGen §3.1; the model must have been trained with text dropout).

    Args:
        model: an ``AudioLM`` (anything with ``cfg.n_q`` and the same ``forward`` signature).
        text_ids: the prefix tokens.
        max_frames: cap on sampled columns before the tail.
        temperature, top_k: passed to :func:`sample_logits` (temperature 0 = greedy).
        min_frames: EOS is masked out before this many columns.
        generator: for reproducible sampling.
        device: defaults to the model's.
        trace: if a list, receives a copy of the delayed audio (without the prefix columns) after every step.
        guidance: classifier-free guidance scale (1 = off).
    Returns:
        ``(codes (1, K, T), stopped)``: undelayed codes and whether EOS ended the loop.
    Steps:
        1. ``text = [[BOS] + text_ids + [EOS]]``; ``audio = full((1, K, n + 2), PAD)``; the null prefix ``u_text = [[BOS, TEXT_NULL, EOS]]``, ``u_audio = full((1, K, 3), PAD)``.
        2. For ``step in range(max_frames)``: ``_, nxt = _next_tokens(model, text, audio, …, allow_eos = step ≥ min_frames, sample_text=False, uncond=(u_text, u_audio) if guidance ≠ 1 else None, guidance=guidance)``.
        3. If ``nxt[0, 0] == AUDIO_EOS``: ``stopped = True``; break.
        4. If ``step < K − 1``: ``nxt[:, step + 1:] = PAD`` (the pattern's leading staircase: codebook ``j`` starts at column ``j``).
        5. Append ``nxt`` to ``audio`` and ``u_audio``, a PAD to ``text`` and ``u_text``; append ``audio[0, :, n + 2:]`` to ``trace``.
        6. For ``K − 1`` more steps: sample with ``allow_eos=False``, force ``nxt[:, 0] = PAD``, append as above.
        7. ``delayed = finish_delay(audio[:, :, n + 2:], K)``; return ``undelay_pattern(delayed), stopped``.
    Pitfalls:
        The unconditional branch must see the *same* audio as the conditional one, column by column
        (``test_tts_generate_classifier_free_guidance_steers_toward_the_text`` requires ``guidance = 1``
        to reproduce the plain output exactly). Specials never reach the output:
        ``test_tts_generate_and_slm_continue_produce_valid_codes`` checks ``codes.max() < CODEBOOK_SIZE``.
    """
    device = device or next(model.parameters()).device
    k = model.cfg.n_q
    n = len(text_ids)
    text = torch.tensor([[TEXT_BOS] + list(text_ids) + [TEXT_EOS]], dtype=torch.long, device=device)
    audio = torch.full((1, k, n + 2), AUDIO_PAD, dtype=torch.long, device=device)
    u_text = torch.tensor([[TEXT_BOS, TEXT_NULL, TEXT_EOS]], dtype=torch.long, device=device)
    u_audio = torch.full((1, k, 3), AUDIO_PAD, dtype=torch.long, device=device)
    pad_t = torch.full((1, 1), TEXT_PAD, dtype=torch.long, device=device)

    def uncond():
        return (u_text, u_audio) if guidance != 1.0 else None

    stopped = False
    for step in range(max_frames):
        _, nxt = _next_tokens(model, text, audio, temperature, top_k, generator, allow_eos=step >= min_frames,
                              sample_text=False, uncond=uncond(), guidance=guidance)
        if int(nxt[0, 0]) == AUDIO_EOS:
            stopped = True
            break
        if step < k - 1:                         # the pattern's own staircase: codebook j starts at column j
            nxt[:, step + 1:] = AUDIO_PAD
        audio = torch.cat([audio, nxt[:, :, None]], -1)
        text = torch.cat([text, pad_t], -1)
        u_audio = torch.cat([u_audio, nxt[:, :, None]], -1)
        u_text = torch.cat([u_text, pad_t], -1)
        if trace is not None:
            trace.append(audio[0, :, n + 2:].cpu().clone())
    for _ in range(k - 1):                       # the staircase tail: codebook 0 is done
        _, nxt = _next_tokens(model, text, audio, temperature, top_k, generator, allow_eos=False, sample_text=False,
                              uncond=uncond(), guidance=guidance)
        nxt[:, 0] = AUDIO_PAD
        audio = torch.cat([audio, nxt[:, :, None]], -1)
        text = torch.cat([text, pad_t], -1)
        u_audio = torch.cat([u_audio, nxt[:, :, None]], -1)
        u_text = torch.cat([u_text, pad_t], -1)
    delayed = finish_delay(audio[:, :, n + 2:], k)
    if trace is not None:
        trace.append(delayed[0].cpu().clone())
    return undelay_pattern(delayed), stopped


@torch.no_grad()
def fill_acoustic(model: AudioLM, cb0: torch.Tensor, text_lead: int, temperature: float = 0.8, top_k: int = 50,
                  generator: torch.Generator | None = None, device=None) -> torch.Tensor:
    """Stage 2 of a two-stage TTS: force codebook 0, sample codebooks ``1 … K − 1`` from a codec-only speech LM.

    CosyVoice's "semantic tokens → acoustic detail" with a token LM in place of flow matching.
    Because codebook ``k`` is delayed by ``k`` columns, the semantic token of the frame being filled
    is already in the context when its acoustic codes are drawn, so a speech LM trained with
    ``monologue=False`` can do this without retraining.

    Args:
        model: a codec-only speech LM (``build_slm_sequence`` layout, ``monologue=False``).
        cb0: ``(T,)`` codebook-0 tokens from the stage-1 text → semantic LM.
        text_lead: the lead the model was trained with (its text stream is PAD, but the audio still
            starts ``text_lead`` steps after BOS).
        temperature, top_k, generator, device: sampling controls.
    Returns:
        ``(1, K, T)`` undelayed codes with ``codes[0, 0] == cb0``.
    Steps:
        1. ``text = [BOS] + text_lead × PAD``; ``audio = full((1, K, 1 + text_lead), PAD)``.
        2. For ``col in range(T + K − 1)``: ``_, nxt = _next_tokens(model, text, audio, …, allow_eos=False, sample_text=False)``.
        3. ``nxt[:, 0] = cb0[col]`` if ``col < T`` else PAD.
        4. If ``col < K − 1``: ``nxt[:, col + 1:] = PAD`` (leading staircase); if ``col ≥ T``: ``nxt[:, :col − T + 1] = PAD`` (tail).
        5. Append ``nxt`` to ``audio`` and a PAD to ``text``.
        6. Return ``undelay_pattern(audio[:, :, 1 + text_lead:])``.
    Pitfalls:
        ``test_fill_acoustic_keeps_the_semantic_codes_and_fills_the_rest`` checks that codebook 0 comes
        back untouched and that no PAD/EOS survives in codebooks ``1 … K − 1``.
    """
    device = device or next(model.parameters()).device
    k = model.cfg.n_q
    t = cb0.shape[0]
    cb0 = cb0.to(device)
    text = torch.full((1, 1 + text_lead), TEXT_PAD, dtype=torch.long, device=device)
    text[0, 0] = TEXT_BOS
    audio = torch.full((1, k, 1 + text_lead), AUDIO_PAD, dtype=torch.long, device=device)
    pad_t = torch.full((1, 1), TEXT_PAD, dtype=torch.long, device=device)
    for col in range(t + k - 1):
        _, nxt = _next_tokens(model, text, audio, temperature, top_k, generator, allow_eos=False, sample_text=False)
        nxt[:, 0] = cb0[col] if col < t else AUDIO_PAD
        if col < k - 1:                                             # leading staircase
            nxt[:, col + 1:] = AUDIO_PAD
        if col >= t:                                                # tail: codebooks < col - t + 1 are done
            nxt[:, : col - t + 1] = AUDIO_PAD
        audio = torch.cat([audio, nxt[:, :, None]], -1)
        text = torch.cat([text, pad_t], -1)
    return undelay_pattern(audio[:, :, 1 + text_lead:])


@torch.no_grad()
def slm_continue(model: AudioLM, text_stream: torch.Tensor, codes: torch.Tensor, n_frames: int, text_lead: int,
                 monologue: bool = True, temperature: float = 0.8, top_k: int = 50,
                 generator: torch.Generator | None = None, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Speech continuation with the inner monologue: teacher-force the prompt, sample the rest.

    Decoding starts after the ``1 + T0`` steps whose text is known. Every audio token whose frame is
    still inside the prompt (codebook ``k`` of delayed column ``c`` is frame ``c − k``) is
    teacher-forced; the rest are sampled. The text token is always sampled (or PAD when
    ``monologue=False``, the codec-only baseline). The loop ends when ``T0 + n_frames`` frames plus
    the ``K − 1`` staircase columns exist.

    Args:
        model: the speech LM.
        text_stream: ``(T0,)`` the prompt's monologue at the frame rate (PAD where no word starts).
        codes: ``(K, T0)`` the prompt's codec codes.
        n_frames: frames to generate after the prompt.
        text_lead: the lead the model was trained with.
        monologue: ``False`` = codec-only baseline: the text stream is forced to PAD.
        temperature, top_k, generator, device: sampling controls.
    Returns:
        ``(text_stream (S − 1,), codes (1, K, T0 + n_frames))``: the text the model wrote (PAD where it
        said nothing; BOS dropped) and the undelayed codes, prompt included and unchanged.
    Steps:
        1. ``seq = build_slm_sequence(text_stream, codes, text_lead, monologue, K)``; ``known_audio = seq["audio"][None]``; start from the first ``s0 = 1 + T0`` steps of its text and audio.
        2. ``n_cols = text_lead + (T0 + n_frames) + (K − 1)``; loop while ``audio.shape[-1] < 1 + n_cols``.
        3. ``nxt_t, nxt_a = _next_tokens(model, text, audio, …, allow_eos=False, sample_text=monologue)``; ``step = audio.shape[-1]``; ``col = step − 1 − text_lead``.
        4. ``known = (col − arange(K)) < T0``; where known, take ``known_audio[:, :, step]`` instead of the sample.
        5. If ``0 ≤ col < K − 1``: ``nxt_a[:, col + 1:] = PAD``; if ``col ≥ T0 + n_frames``: ``nxt_a[:, :col − (T0 + n_frames) + 1] = PAD``.
        6. Append ``nxt_a`` and ``nxt_t``.
        7. Return ``text[0, 1:], undelay_pattern(audio[:, :, 1 + text_lead:])[:, :, :T0 + n_frames]``.
    Pitfalls:
        Teacher-force *per codebook*, not per column: at the prompt boundary one column holds prompt
        frames in the fine codebooks and new frames in the coarse ones
        (``test_tts_generate_and_slm_continue_produce_valid_codes`` requires the prompt back exactly).
    """
    device = device or next(model.parameters()).device
    k = model.cfg.n_q
    t0 = codes.shape[1]
    seq = build_slm_sequence(text_stream, codes, text_lead, monologue, k)
    known_audio = seq["audio"][None].to(device)                    # (1, K, S_prompt)
    s0 = 1 + t0
    text = seq["text"][:s0][None].to(device)
    audio = known_audio[:, :, :s0]
    n_cols = text_lead + (t0 + n_frames) + (k - 1)                  # delayed columns incl. the tail
    while audio.shape[-1] < 1 + n_cols:
        nxt_t, nxt_a = _next_tokens(model, text, audio, temperature, top_k, generator, allow_eos=False,
                                    sample_text=monologue)
        step = audio.shape[-1]                                      # index of the step being appended
        col = step - 1 - text_lead                                  # delayed column it carries
        # codebook k of column col is frame col - k: teacher-force it while that frame is in the prompt
        known = (col - torch.arange(k, device=device)) < t0
        if known.any():
            nxt_a = torch.where(known[None], known_audio[:, :, step], nxt_a)
        if 0 <= col < k - 1:                                        # leading staircase: codebook j starts at column j
            nxt_a[:, col + 1:] = AUDIO_PAD
        if col >= t0 + n_frames:                                    # staircase tail: codebook 0 is done
            nxt_a[:, : col - (t0 + n_frames) + 1] = AUDIO_PAD
        audio = torch.cat([audio, nxt_a[:, :, None]], -1)
        text = torch.cat([text, nxt_t[:, None]], -1)
    delayed = audio[:, :, 1 + text_lead:]
    return text[0, 1:].cpu(), undelay_pattern(delayed)[:, :, : t0 + n_frames]


@torch.no_grad()
def tts_forced_monologue(model: AudioLM, word_tokens: list[list[int]], text_lead: int, max_frames: int,
                         tail_frames: int = 20, max_gap: int = 40, temperature: float = 0.8, top_k: int = 50,
                         generator: torch.Generator | None = None, device=None,
                         trace: list | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Moshi's TTS mode (Défossez et al. 2024, §3.4.4): force the *content* of the inner monologue,
    let the model choose the *timing*.

    At every step the model samples a text token; if it is not PAD it is replaced by the next token
    of the script; if the model has emitted PAD for ``max_gap`` steps in a row the next token is
    forced anyway. Once the script is exhausted the text stream is forced to PAD and generation
    stops ``tail_frames`` after the last word's audio (or at ``max_frames``). Audio is sampled as
    in :func:`slm_continue`: the first ``text_lead`` columns are PAD, codebook ``j`` starts at
    column ``j``, the staircase tail is cleaned.

    Args:
        model: the speech LM trained with the monologue.
        word_tokens: BPE ids per word of the script.
        text_lead: the lead the model was trained with.
        max_frames: cap on audio frames.
        tail_frames: frames generated after the last word's token has had its ``text_lead``.
        max_gap: longest run of PAD the model may emit while the script is not exhausted.
        temperature, top_k, generator, device: sampling controls.
        trace: if a list, receives the delayed audio columns after every step (for the GIF).
    Returns:
        ``(text_stream, codes (1, K, T))``: the text stream as written (BOS dropped) and the undelayed
        codes, ``T ≤ max_frames``.
    Steps:
        1. ``queue`` = the script's tokens in order; ``text = [[BOS]]``; ``audio = full((1, K, 1), PAD)``; ``gap = 0``; ``last_token_col = None``; ``n_frames = None``.
        2. Loop: ``step = audio.shape[-1]``; ``col = step − 1 − text_lead``; ``nxt_t, nxt_a = _next_tokens(…, allow_eos=False, sample_text=True)``.
        3. Audio staircase: ``col < 0`` → all PAD; ``col < K − 1`` → ``nxt_a[:, col + 1:] = PAD``; if ``n_frames`` is set and ``col ≥ n_frames`` → ``nxt_a[:, :col − n_frames + 1] = PAD``.
        4. Text: if the queue is non-empty and (``nxt_t ≠ PAD`` or ``gap ≥ max_gap``): ``nxt_t = queue.pop(0)``, ``gap = 0``, ``last_token_col = step − 1``; elif non-empty: ``gap += 1``; else force PAD and, the first time, ``n_frames = min(max_frames, last_token_col + text_lead + tail_frames)``.
        5. If ``n_frames`` is still unset and ``col ≥ max_frames``: ``n_frames = max_frames``.
        6. Append; once ``col ≥ 0`` trace ``audio[0, :, 1 + text_lead:]``; stop when ``col ≥ n_frames + K − 2``.
        7. Return ``text[0, 1:], undelay_pattern(audio[:, :, 1 + text_lead:])[:, :, :n_frames]``.
    Pitfalls:
        ``test_tts_forced_monologue_places_every_script_token_in_order`` requires exactly the script's
        tokens on the text stream, in order, at most ``max_gap + 1`` positions apart, and no BOS/EOS;
        the model's own non-PAD samples must be *replaced*, never kept.
    """
    device = device or next(model.parameters()).device
    k = model.cfg.n_q
    queue = [tok for toks in word_tokens for tok in toks]
    text = torch.tensor([[TEXT_BOS]], dtype=torch.long, device=device)
    audio = torch.full((1, k, 1), AUDIO_PAD, dtype=torch.long, device=device)
    gap, last_token_col, n_frames = 0, None, None
    while True:
        step = audio.shape[-1]
        col = step - 1 - text_lead
        nxt_t, nxt_a = _next_tokens(model, text, audio, temperature, top_k, generator, allow_eos=False, sample_text=True)
        if col < 0:
            nxt_a[:] = AUDIO_PAD
        elif col < k - 1:
            nxt_a[:, col + 1:] = AUDIO_PAD
        if n_frames is not None and col >= n_frames:              # staircase tail
            nxt_a[:, : col - n_frames + 1] = AUDIO_PAD
        if queue:
            if int(nxt_t[0]) != TEXT_PAD or gap >= max_gap:
                nxt_t[0] = queue.pop(0)
                gap, last_token_col = 0, step - 1                 # text step s speaks at audio column ~ s - 1 + lead
            else:
                gap += 1
        else:
            nxt_t[0] = TEXT_PAD
            if n_frames is None:
                n_frames = min(max_frames, last_token_col + text_lead + tail_frames if last_token_col is not None else tail_frames)
        if n_frames is None and col >= max_frames:
            n_frames = max_frames
        audio = torch.cat([audio, nxt_a[:, :, None]], -1)
        text = torch.cat([text, nxt_t[:, None]], -1)
        if trace is not None and col >= 0:
            trace.append(audio[0, :, 1 + text_lead:].cpu().clone())
        if n_frames is not None and col >= n_frames + k - 2:
            break
    delayed = audio[:, :, 1 + text_lead:]
    return text[0, 1:].cpu(), undelay_pattern(delayed)[:, :, :n_frames]
