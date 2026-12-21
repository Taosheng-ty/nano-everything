"""Autoregressive image generation: a VQ image tokenizer and a Janus-style unified model
(Module 14 of nano-everything).

Reference solution for ``modules/14_arimg/README.md``. The ideas, in order of the handout:

  §1  VectorQuantizer       l2-normalised low-dimensional codebook (ViT-VQGAN / LlamaGen), EMA updates,
                            dead-code reset, commitment loss, straight-through estimator
  §2  VQTokenizer           conv encoder → 16x16x8 latent → codes → conv decoder (f=4, 64x64 → 256 tokens);
                            reconstruction loss, PSNR / SSIM / codebook usage
  §3  sequence layout       [caption ; <|gen_start|> ; 256 image codes], 2-D rotary positions for the image
                            block through Module 2's M-RoPE, key-padding + causal mask
  §4  UnifiedLM             one base Transformer, two input adaptors and two output heads (Janus):
                            generation = VQ codes in, codes out; understanding = frozen ViT features in, text out
  §5  AR sampling + CFG     KV-cached raster decode, classifier-free guidance on logits, top-k / top-p
  §6  evaluation            bits per image token with marginal / uniform baselines, caption-the-sample judging
                            (content-word precision, BLEU-1), a colour check for template prompts, sharpness

Nothing in ``nano_everything/core/modules.py`` is modified. ``modules.TransformerLM`` provides every language-model
weight; this file owns the forward pass (as Module 2 does) so it can rotate image tokens with 2-D positions,
mask padding, and run a KV cache. Module 2's ViT, M-RoPE and PatchMerger are imported, not re-implemented.
Module 4's ``psnr`` / ``ssim`` are imported for the tokenizer metrics.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from nano_everything.imggen.reference import psnr, ssim  # noqa: F401  (re-exported for the tokenizer metrics)
from nano_everything.core.modules import Embedding, Linear, TransformerLM
from nano_everything.vlm.reference import (
    IMAGE_MEAN,
    IMAGE_STD,
    MRotaryEmbedding,
    PatchMerger,
    VisionTransformer,
    corpus_bleu,
    extend_vocab,
    patchify_batch,
    rotate_interleaved,
    simple_word_tokens,
)

# --------------------------------------------------------------------------- #
# §1  Vector quantisation with an l2-normalised codebook
# --------------------------------------------------------------------------- #


def kmeans(x: torch.Tensor, k: int, iters: int = 10, generator: torch.Generator | None = None) -> torch.Tensor:
    """Lloyd's k-means on ``x (N, D)`` → ``(k, D)`` centroids from ``k`` random rows (the codebook
    initialisation EnCodec and Module 11 use). Empty clusters keep their previous centroid."""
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
    """One codebook ``(size, dim)`` of **unit vectors**, trained by exponential moving averages.

    ViT-VQGAN (Yu et al. 2022) and LlamaGen (Sun et al. 2024) made two changes to the VQGAN codebook
    that together push usage of a 16,384 codebook from 0.29% to 97% (LlamaGen Table 2a): a *low*
    code dimension (8 instead of 256) and
    *l2-normalisation* of both the encoder output and the codebook, so the lookup is a cosine
    similarity. Both are here. The codebook is updated by EMA (van den Oord 2017, App. A.1; EnCodec;
    Module 11) rather than by gradient; LlamaGen uses the gradient codebook loss instead (Appendix A).

    * ``quantize(z (…, D)) → codes``: l2-normalise ``z``, nearest codebook entry (max cosine = min
      squared distance between unit vectors).
    * ``dequantize(codes) → (…, D)``: table lookup (unit vectors).
    * ``forward(z) → (q_st, codes, commit)``: ``z`` is normalised first; ``q_st = z_n + sg(q − z_n)`` is the
      straight-through output (the decoder sees ``q``, the encoder receives the identity gradient);
      ``commit = mean ||z_n − sg(q)||²`` is the commitment loss (weight applied by the caller, β = 0.25
      in VQGAN / LlamaGen). In training mode the first batch initialises the codebook by k-means and
      every batch runs ``ema_update``.
    * ``ema_update(z_n (N, D), codes (N,))``: ``cluster_size ← γ·cluster_size + (1−γ)·counts``,
      ``embed_sum ← γ·embed_sum + (1−γ)·Σ z_n``; codebook = ``normalize(embed_sum / cluster_size)``
      (Laplace-smoothed with ``eps``). **Dead-code reset**: entries with ``cluster_size < threshold`` are
      replaced by random vectors from the batch (their running sums reset to that vector, size 1).
    """

    def __init__(self, size: int = 1024, dim: int = 8, decay: float = 0.99, eps: float = 1e-5,
                 threshold: float = 1.0) -> None:
        super().__init__()
        self.size, self.dim, self.decay, self.eps, self.threshold = size, dim, decay, eps, threshold
        self.register_buffer("codebook", F.normalize(torch.randn(size, dim), dim=-1))
        self.register_buffer("cluster_size", torch.zeros(size))
        self.register_buffer("embed_sum", torch.zeros(size, dim))
        self.register_buffer("initialized", torch.tensor(False))

    def init_from(self, z_flat: torch.Tensor, generator: torch.Generator | None = None) -> None:
        cb = F.normalize(kmeans(F.normalize(z_flat.float(), dim=-1), self.size, generator=generator), dim=-1)
        self.codebook.copy_(cb)
        self.embed_sum.copy_(cb)
        self.cluster_size.fill_(1.0)
        self.initialized.fill_(True)
        self._inited_cache = True

    def quantize(self, z: torch.Tensor) -> torch.Tensor:
        """Nearest codebook entry of every vector in ``z``, by cosine similarity.

        Both sides are unit vectors, so ``argmax z_n · e_k`` equals ``argmin ||z_n − e_k||²`` (eq. 1 of
        the handout) and the lookup is invariant to the scale of ``z``.

        Args:
            z: ``(…, D)`` encoder outputs (any scale; only directions matter).
        Returns:
            ``(…)`` long codes in ``[0, size)``.
        Steps:
            1. Flatten to ``(N, D)``, cast to float and l2-normalise along ``D``.
            2. ``sim = flat @ codebook.T`` → ``(N, size)``.
            3. ``argmax`` over the codebook axis and reshape to ``z.shape[:-1]``.
        Pitfalls:
            Normalise ``z`` first: without it the argmax of the dot product is not the nearest unit vector
            (``test_vq_codes_are_unit_vectors_and_lookup_is_cosine`` checks scale invariance).
        """
        flat = F.normalize(z.reshape(-1, self.dim).float(), dim=-1)
        sim = flat @ self.codebook.t()                    # cosine similarity: unit vectors on both sides
        return sim.argmax(-1).view(z.shape[:-1])

    def dequantize(self, codes: torch.Tensor) -> torch.Tensor:
        return F.embedding(codes, self.codebook)

    @torch.no_grad()
    def ema_update(self, z_flat: torch.Tensor, codes: torch.Tensor) -> None:
        """One EMA step of the codebook from a batch of assigned vectors, then the dead-code reset (eq. 4).

        Args:
            z_flat: ``(N, D)`` encoder outputs of the batch (normalised here; any scale is accepted).
            codes: ``(N,)`` long, the entry each vector was assigned to.
        Returns:
            None; updates the ``cluster_size``, ``embed_sum`` and ``codebook`` buffers in place.
        Steps:
            1. ``z_flat = normalize(z_flat.float())``; ``counts (size,)`` = number of vectors per code and ``sums (size, D)`` = their sum, both via ``index_add_``.
            2. ``cluster_size ← γ·cluster_size + (1−γ)·counts``; ``embed_sum ← γ·embed_sum + (1−γ)·sums``.
            3. Laplace-smooth the sizes: ``n = cluster_size.sum()``; ``smoothed = (cluster_size + eps) / (n + size·eps) · n``.
            4. ``codebook = normalize(embed_sum / smoothed[:, None])``.
            5. ``dead = cluster_size < threshold``; draw ``size`` random rows of ``z_flat`` as ``fresh``.
            6. Where dead: ``codebook ← fresh``, ``embed_sum ← fresh``, ``cluster_size ← 1``; elsewhere keep the EMA result.
        Pitfalls:
            Update the sizes *before* computing the smoothed denominator, and reset the running sum as well
            as the codebook row, otherwise the revived entry is pulled straight back to its old position.
            ``test_vq_ema_update_and_dead_code_reset`` pins the arithmetic with ``decay = 0.5, eps = 0``.
        """
        z_flat = F.normalize(z_flat.float(), dim=-1)
        counts = torch.zeros(self.size, device=z_flat.device).index_add_(0, codes, torch.ones_like(codes, dtype=z_flat.dtype))
        sums = torch.zeros_like(self.embed_sum).index_add_(0, codes, z_flat)
        self.cluster_size.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        self.embed_sum.mul_(self.decay).add_(sums, alpha=1 - self.decay)
        n = self.cluster_size.sum()
        smoothed = (self.cluster_size + self.eps) / (n + self.size * self.eps) * n
        codebook = F.normalize(self.embed_sum / smoothed[:, None], dim=-1)
        dead = self.cluster_size < self.threshold
        fresh = z_flat[torch.randint(0, z_flat.shape[0], (self.size,), device=z_flat.device)]
        self.codebook.copy_(torch.where(dead[:, None], fresh, codebook))
        self.embed_sum.copy_(torch.where(dead[:, None], fresh, self.embed_sum))
        self.cluster_size.copy_(torch.where(dead, torch.ones_like(self.cluster_size), self.cluster_size))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantise with the straight-through estimator and return the commitment loss (eqs. 2–3).

        Args:
            z: ``(…, D)`` encoder outputs.
        Returns:
            ``(q_st, codes, commit)``: ``q_st (…, D)`` equals the codebook entries in value and carries
            the identity gradient back to ``z_n``; ``codes (…)`` long; ``commit`` scalar ``mean ||z_n − sg(q)||²``.
        Steps:
            1. ``z_n = normalize(z.float())``.
            2. In training mode, if the codebook is not initialised yet, ``init_from(z_n.reshape(-1, D).detach())``.
            3. ``codes = quantize(z_n.detach())``; ``q = dequantize(codes)``.
            4. ``commit = mse_loss(z_n, q.detach())``.
            5. ``q_st = (z_n + (q − z_n).detach()).to(z.dtype)``.
            6. In training mode, ``ema_update(z_n.reshape(-1, D).detach(), codes.reshape(-1))``.
        Pitfalls:
            The gradient must flow through ``z_n``, not through ``z`` directly:
            ``test_vq_forward_straight_through_and_commitment`` compares ``∂ sum(q_st) / ∂z`` with
            ``∂ sum(normalize(z)) / ∂z``. Nothing here may reach the codebook through autograd
            (``codebook.grad`` stays ``None``; ``test_tokenizer_encoder_gets_gradient_through_the_quantiser``).
        """
        z_n = F.normalize(z.float(), dim=-1)
        if self.training and not self._inited():
            self.init_from(z_n.reshape(-1, self.dim).detach())
        codes = self.quantize(z_n.detach())
        q = self.dequantize(codes)
        commit = F.mse_loss(z_n, q.detach())
        q_st = (z_n + (q - z_n).detach()).to(z.dtype)
        if self.training:
            self.ema_update(z_n.reshape(-1, self.dim).detach(), codes.reshape(-1))
        return q_st, codes, commit

    def _inited(self) -> bool:
        if not getattr(self, "_inited_cache", False):
            self._inited_cache = bool(self.initialized)
        return self._inited_cache


def codebook_usage(codes: torch.Tensor, size: int) -> tuple[float, float]:
    """Fraction of codebook entries used and the perplexity of the empirical code distribution (eq. 5).

    A healthy 1024-entry codebook has usage near 1.0 and perplexity in the high hundreds; collapse
    shows up here before it shows up in PSNR.

    Args:
        codes: ``(…)`` long codes.
        size: codebook size ``K``.
    Returns:
        ``(usage, perplexity)`` floats: ``usage = |{k : n_k > 0}| / K``; ``perplexity = exp(−Σ_k p_k log p_k)``.
    Steps:
        1. ``counts = bincount(codes.flatten(), minlength=K).float()``; ``p = counts / counts.sum()``.
        2. Usage: mean of ``counts > 0``.
        3. Perplexity: ``exp(−Σ p log p)`` over the non-zero entries only (``0 log 0 = 0``).
    """
    counts = torch.bincount(codes.reshape(-1), minlength=size).float()
    p = counts / counts.sum()
    nz = p[p > 0]
    return float((counts > 0).float().mean()), float(torch.exp(-(nz * nz.log()).sum()))


# --------------------------------------------------------------------------- #
# §2  The VQ tokenizer: conv encoder / decoder around the quantiser
# --------------------------------------------------------------------------- #


def gn(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(32, ch // 4) if ch >= 8 else 1, ch, eps=1e-6)


class ResBlock(nn.Module):
    """VQGAN residual block: ``GroupNorm → SiLU → conv3x3 → GroupNorm → SiLU → conv3x3`` plus a skip
    (1x1 conv when the channel count changes)."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.n1, self.c1 = gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


class Encoder(nn.Module):
    """``(B, 3, H, W)`` in [-1, 1] → ``(B, code_dim, H/f, W/f)`` with ``f = 2^len(channels[1:])``.
    Stem conv, then per level ``ResBlock`` + stride-2 conv (except the last level), two mid ResBlocks,
    ``GroupNorm → SiLU → conv3x3`` to ``code_dim`` (LlamaGen's "factorised" low-dim pre-quant projection)."""

    def __init__(self, channels: tuple[int, ...] = (64, 128, 256), code_dim: int = 8) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, channels[0], 3, padding=1)
        downs = []
        for i, (cin, cout) in enumerate(zip(channels[:-1], channels[1:])):
            downs += [ResBlock(cin, cin), nn.Conv2d(cin, cout, 3, stride=2, padding=1)]
        self.down = nn.Sequential(*downs)
        c = channels[-1]
        self.mid = nn.Sequential(ResBlock(c, c), ResBlock(c, c))
        self.out = nn.Sequential(gn(c), nn.SiLU(), nn.Conv2d(c, code_dim, 3, padding=1))
        self.factor = 2 ** (len(channels) - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.mid(self.down(self.stem(x))))


class Decoder(nn.Module):
    """Mirror of :class:`Encoder`: conv from ``code_dim``, two mid ResBlocks, per level nearest-neighbour
    x2 upsample + conv3x3 + ResBlock, ``GroupNorm → SiLU → conv3x3`` to RGB. No output activation; the
    caller clamps to [-1, 1]."""

    def __init__(self, channels: tuple[int, ...] = (64, 128, 256), code_dim: int = 8) -> None:
        super().__init__()
        c = channels[-1]
        self.stem = nn.Conv2d(code_dim, c, 3, padding=1)
        self.mid = nn.Sequential(ResBlock(c, c), ResBlock(c, c))
        ups = []
        for cin, cout in zip(reversed(channels[1:]), reversed(channels[:-1])):
            ups += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(cin, cout, 3, padding=1), ResBlock(cout, cout)]
        self.up = nn.Sequential(*ups)
        self.out = nn.Sequential(gn(channels[0]), nn.SiLU(), nn.Conv2d(channels[0], 3, 3, padding=1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.out(self.up(self.mid(self.stem(z))))


@dataclass
class TokenizerConfig:
    channels: tuple[int, ...] = (64, 128, 256)   # f = 4: 64x64 → 16x16
    code_dim: int = 8
    codebook_size: int = 1024
    ema_decay: float = 0.99
    dead_threshold: float = 1.0
    beta: float = 0.25                             # commitment weight

    @property
    def factor(self) -> int:
        return 2 ** (len(self.channels) - 1)


class VQTokenizer(nn.Module):
    """Image ↔ tokens. ``encode(images (B,3,H,W) in [-1,1]) → codes (B, H/f, W/f)``;
    ``decode(codes) → images`` (clamped to [-1, 1]); ``forward(images) → (recon, codes, commit)`` with the
    straight-through path so the encoder trains. Codes are stored channel-last for the quantiser:
    ``z (B, D, h, w) → (B, h, w, D)``, back again for the decoder."""

    def __init__(self, cfg: TokenizerConfig = TokenizerConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg.channels, cfg.code_dim)
        self.decoder = Decoder(cfg.channels, cfg.code_dim)
        self.vq = VectorQuantizer(cfg.codebook_size, cfg.code_dim, cfg.ema_decay, threshold=cfg.dead_threshold)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode, quantise with the straight-through path, decode (the training forward).

        Args:
            images: ``(B, 3, H, W)`` in ``[-1, 1]``.
        Returns:
            ``(recon, codes, commit)``: ``recon (B, 3, H, W)`` the *unclamped* decoder output;
            ``codes (B, H/f, W/f)`` long; ``commit`` the scalar commitment loss from the quantiser.
        Steps:
            1. ``z = encoder(images)`` → ``(B, D, h, w)``; move channels last with ``rearrange("b d h w -> b h w d")``.
            2. ``q, codes, commit = self.vq(z)``.
            3. Channels first again and ``recon = decoder(q)``.
        Pitfalls:
            Do not detach ``q`` and do not clamp here: the loss is taken on the raw output and the
            encoder's stem must receive a gradient (``test_tokenizer_encoder_gets_gradient_through_the_quantiser``).
        """
        z = rearrange(self.encoder(images), "b d h w -> b h w d")
        q, codes, commit = self.vq(z)
        recon = self.decoder(rearrange(q, "b h w d -> b d h w"))
        return recon, codes, commit

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Image → code grid (no gradient).

        Args:
            images: ``(B, 3, H, W)`` in ``[-1, 1]``.
        Returns:
            ``(B, H/f, W/f)`` long codes.
        Steps:
            1. ``z = encoder(images)`` and move channels last.
            2. ``return self.vq.quantize(z)``.
        """
        z = rearrange(self.encoder(images), "b d h w -> b h w d")
        return self.vq.quantize(z)

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Code grid → image (no gradient), clamped to ``[-1, 1]``.

        Args:
            codes: ``(B, h, w)`` long.
        Returns:
            ``(B, 3, h·f, w·f)`` in ``[-1, 1]``.
        Steps:
            1. ``q = vq.dequantize(codes)`` cast to the decoder's weight dtype.
            2. Channels first, ``decoder(q)``, ``clamp(-1, 1)``.
        Pitfalls:
            ``decode(encode(x))`` must equal ``forward(x)[0].clamp(-1, 1)`` to 1e-5
            (``test_tokenizer_shapes_factor_and_roundtrip``).
        """
        q = self.vq.dequantize(codes).to(self.decoder.stem.weight.dtype)
        return self.decoder(rearrange(q, "b h w d -> b d h w")).clamp(-1, 1)


def reconstruction_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``L1 + L2`` between reconstruction and target (eq. 7).

    VQGAN and LlamaGen add LPIPS and an adversarial PatchGAN term (Appendix A); without them
    reconstructions are smooth where textures were.

    Args:
        recon: ``(B, 3, H, W)`` decoder output.
        target: ``(B, 3, H, W)`` the input image, both in ``[-1, 1]``.
    Returns:
        Scalar ``mean |recon − target| + mean (recon − target)²``.
    Steps:
        1. ``F.l1_loss(recon, target)`` (mean absolute error).
        2. Add ``F.mse_loss(recon, target)`` (mean squared error).
    """
    return F.l1_loss(recon, target) + F.mse_loss(recon, target)


# --------------------------------------------------------------------------- #
# §3  Sequence layout for generation and understanding
# --------------------------------------------------------------------------- #

SPECIAL_TOKENS = ("<|gen_start|>", "<|pad|>", "<|no_text|>", "<|und_start|>", "<|und_pad|>", "<|und_end|>")
IGNORE_INDEX = -100


@dataclass
class UnifiedConfig:
    base_vocab_size: int = 10000           # text tokenizer vocabulary; specials are appended
    eos_id: int = 256                      # <|endoftext|> in the TinyStories BPE
    codebook_size: int = 1024              # generation vocabulary (the VQ codebook)
    grid: int = 16                         # image tokens per side (64 / f)
    max_text_len: int = 32                 # caption tokens in the generation prefix
    max_caption_len: int = 40              # caption tokens predicted in the understanding direction
    # understanding encoder (Module 2's ViT) and how a 64x64 image is fed to it
    d_vit: int = 384
    vit_layers: int = 6
    vit_heads: int = 6
    vit_d_ff: int = 1024
    vit_patch: int = 14
    merge: int = 2
    und_image_size: int = 224              # 64x64 is upsampled to this before the ViT
    mrope_section: tuple[int, int, int] | None = None
    understanding: bool = True             # False: generation-only model (no ViT / adaptor)
    lm: dict = field(default_factory=lambda: dict(vocab_size=10000, context_length=512, d_model=512, num_layers=4,
                                                   num_heads=16, d_ff=1344, rope_theta=10000.0))

    @property
    def gen_start_id(self) -> int:
        return self.base_vocab_size

    @property
    def pad_id(self) -> int:
        return self.base_vocab_size + 1

    @property
    def no_text_id(self) -> int:
        return self.base_vocab_size + 2

    @property
    def und_start_id(self) -> int:
        return self.base_vocab_size + 3

    @property
    def und_pad_id(self) -> int:
        return self.base_vocab_size + 4

    @property
    def und_end_id(self) -> int:
        return self.base_vocab_size + 5

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(SPECIAL_TOKENS)

    @property
    def n_image_tokens(self) -> int:
        return self.grid * self.grid

    @property
    def und_grid(self) -> int:
        return self.und_image_size // self.vit_patch // self.merge

    @property
    def n_und_tokens(self) -> int:
        return self.und_grid * self.und_grid


def pack_text(token_lists: list[list[int]], max_len: int, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad caption token lists to a fixed length and return the key mask.

    Args:
        token_lists: ``B`` lists of ints (captions as BPE ids), any lengths.
        max_len: the padded length ``L``; longer captions are truncated.
        pad_id: id written into the padded slots.
    Returns:
        ``(ids, key_mask)``: ``ids (B, L)`` long; ``key_mask (B, L)`` bool, True on real tokens.
    Steps:
        1. ``ids = full((B, L), pad_id)``, ``mask = zeros((B, L), bool)``.
        2. For each row, truncate to ``L``, write the tokens at the start of the row and set the mask there.
    """
    ids = torch.full((len(token_lists), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros(len(token_lists), max_len, dtype=torch.bool)
    for i, toks in enumerate(token_lists):
        toks = list(toks)[:max_len]
        ids[i, :len(toks)] = torch.tensor(toks, dtype=torch.long)
        mask[i, :len(toks)] = True
    return ids, mask


def drop_text(text_ids: torch.Tensor, text_mask: torch.Tensor, drop: torch.Tensor, no_text_id: int,
              pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace dropped captions by the null caption ``[<|no_text|>, pad, pad, …]`` (CFG training, §5).

    Args:
        text_ids: ``(B, L)`` long caption ids.
        text_mask: ``(B, L)`` bool key mask.
        drop: ``(B,)`` bool, True on rows whose caption is dropped.
        no_text_id: the ``<|no_text|>`` token id.
        pad_id: the padding id.
    Returns:
        ``(ids, mask)`` new tensors of the same shapes; dropped rows read ``no_text_id`` at slot 0 and
        ``pad_id`` elsewhere with only slot 0 unmasked. The inputs are not modified.
    Steps:
        1. Clone both inputs.
        2. Build the null row (``pad_id`` everywhere, ``no_text_id`` at slot 0) and its mask (True only at slot 0).
        3. Boolean-index-assign the null row and mask into the rows where ``drop`` is True.
    Pitfalls:
        ``test_pack_and_drop_text`` checks the untouched rows are equal to the inputs and that the inputs
        themselves did not change.
    """
    ids, mask = text_ids.clone(), text_mask.clone()
    null = torch.full_like(ids[0], pad_id)
    null[0] = no_text_id
    null_mask = torch.zeros_like(mask[0])
    null_mask[0] = True
    ids[drop] = null
    mask[drop] = null_mask
    return ids, mask


def gen_position_ids(text_len: int, grid: int, batch: int, device=None) -> torch.Tensor:
    """M-RoPE position ids for the generation sequence ``[L caption ; <|gen_start|> ; grid² codes]`` (eq. 9).

    Text token ``i`` gets ``(i, i, i)``; ``<|gen_start|>`` gets ``(L, L, L)``; the code at raster index
    ``k`` gets ``(L+1, L+1 + k // grid, L+1 + k % grid)``, Module 2's ``get_mrope_position_ids`` rule.
    Equal streams on text make the M-RoPE equal the base model's 1-D RoPE bit for bit; the image block
    gets a 2-D rotary code.

    Args:
        text_len: ``L``, the padded caption length.
        grid: ``g``, image tokens per side.
        batch: ``B``.
        device: where to build the tensor.
    Returns:
        ``(B, 3, L + 1 + g²)`` long, streams ``(t, h, w)`` along axis 1.
    Steps:
        1. ``t_text = arange(L + 1)`` covers the caption and ``<|gen_start|>``; stack it three times.
        2. ``k = arange(g²)``; image streams ``(full(L+1), L+1 + k // g, L+1 + k % g)``.
        3. ``cat`` along the token axis and ``expand`` to ``B``.
    Pitfalls:
        ``test_gen_position_ids_text_1d_and_image_2d`` compares with Module 2's function on an equivalent
        sequence: the image block's base position is ``L + 1`` (after ``<|gen_start|>``), not ``L``.
    """
    L = text_len
    t_text = torch.arange(L + 1, device=device)
    k = torch.arange(grid * grid, device=device)
    pos = torch.cat([
        torch.stack([t_text, t_text, t_text]),
        torch.stack([torch.full_like(k, L + 1), L + 1 + k // grid, L + 1 + k % grid]),
    ], dim=1)
    return pos[None].expand(batch, -1, -1)


def und_position_ids(n_image: int, und_grid: int, caption_len: int, batch: int, device=None) -> torch.Tensor:
    """Position ids for the understanding sequence ``[<|und_start|> ; n_image ViT tokens ; <|und_end|> ; caption]``.

    Args:
        n_image: number of merged image tokens (``und_grid²``).
        und_grid: ``g``, merged image tokens per side.
        caption_len: number of caption positions after ``<|und_end|>``.
        batch: ``B``.
        device: where to build the tensor.
    Returns:
        ``(B, 3, 1 + n_image + 1 + caption_len)`` long.
    Steps:
        1. ``<|und_start|>`` → ``(0, 0, 0)``.
        2. Image token ``k`` → ``(1, 1 + k // g, 1 + k % g)``.
        3. The counter resumes at ``1 + g`` (Module 2's rule ``c += max(gh, gw)`` after an image): ``<|und_end|>`` and the caption get ``arange(1 + g, 1 + g + 1 + caption_len)`` on all three streams.
        4. ``cat`` along the token axis and ``expand`` to ``B``.
    Pitfalls:
        After a ``2 × 2`` image the next text id is 3, not 5 (``test_und_position_ids``).
    """
    g = und_grid
    k = torch.arange(n_image, device=device)
    img = torch.stack([torch.ones_like(k), 1 + k // g, 1 + k % g])
    tail = torch.arange(1 + g, 1 + g + 1 + caption_len, device=device)
    pos = torch.cat([torch.zeros(3, 1, dtype=torch.long, device=device), img, torch.stack([tail, tail, tail])], dim=1)
    return pos[None].expand(batch, -1, -1)


def attention_mask(key_mask: torch.Tensor, n_query: int | None = None) -> torch.Tensor:
    """Causal AND key-not-padding mask with the diagonal always allowed (eq. 10).

    Args:
        key_mask: ``(B, Tk)`` bool, True on real (non-padding) keys.
        n_query: number of queries ``Tq``; they are the *last* ``Tq`` of the ``Tk`` positions
            (``None`` → ``Tq = Tk``). ``Tq < Tk`` is a KV-cached decode step.
    Returns:
        ``(B, 1, Tq, Tk)`` bool, True = may attend; broadcastable over heads for
        ``scaled_dot_product_attention``.
    Steps:
        1. ``offset = Tk − Tq``; query positions ``q = arange(Tq)[:, None] + offset``, key positions ``k = arange(Tk)[None, :]``.
        2. ``causal = k <= q`` → ``(Tq, Tk)``.
        3. ``allowed = causal & (key_mask[:, None, :] | (k == q))`` → ``(B, Tq, Tk)``.
        4. Insert the head axis: ``allowed[:, None]``.
    Pitfalls:
        Without the diagonal a padding query has no key, its softmax row is NaN and the NaN reaches real
        tokens' gradients through the FFN weights. ``test_attention_mask_causal_padding_and_cached_queries``
        expects row 2 of a ``[T, T, F, T]`` key mask to be ``[T, T, T, F]``.
    """
    B, Tk = key_mask.shape
    Tq = Tk if n_query is None else n_query
    offset = Tk - Tq
    q = torch.arange(Tq, device=key_mask.device)[:, None] + offset
    k = torch.arange(Tk, device=key_mask.device)[None, :]
    causal = k <= q                                               # (Tq, Tk)
    allowed = causal[None] & (key_mask[:, None, :] | (k == q)[None])   # (B, Tq, Tk)
    return allowed[:, None]


# --------------------------------------------------------------------------- #
# §4  The unified model
# --------------------------------------------------------------------------- #


def upsample_for_vit(images: torch.Tensor, size: int) -> torch.Tensor:
    """``(B, 3, h, w)`` in [-1, 1] → ``(B, 3, size, size)`` normalised with CLIP mean/std (what Module 2's ViT
    was trained on). Bicubic upsampling of a 64x64 image: the ViT sees a blurry 224x224 picture, which is
    the honest input for a 64-pixel generator (SIMPLIFIED: Janus feeds 384x384 photos to SigLIP)."""
    x = (images.float().clamp(-1, 1) + 1) / 2
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
    mean = torch.tensor(IMAGE_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGE_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


class UnifiedLM(nn.Module):
    """Janus at small scale: one language model, two input adaptors, two output heads.

    * generation path: ``gen_embed`` (codebook id → d_model; Janus runs an MLP on the VQ codebook vector)
      feeds image codes into the LM; ``gen_head`` (d_model → codebook_size) predicts the next code.
    * understanding path: a **frozen** copy of Module 2's ViT encodes the image (upsampled, §4 docstring of
      ``upsample_for_vit``); ``und_adaptor`` (Module 2's PatchMerger: RMSNorm, 2x2 merge, 2-layer MLP) maps
      the 64 merged patch features into the LM; the LM's own ``lm_head`` predicts caption tokens.
    * the LM: ``modules.TransformerLM`` with six special tokens appended (``extend_vocab``), its RoPE tables
      shared through Module 2's ``MRotaryEmbedding`` so that image codes get 2-D rotary positions.

    ``hidden(embeds (B,T,d), pos_ids (B,3,T), key_mask (B,T), cache=None)`` runs the blocks and ``ln_final``
    and returns ``(h, cache)``; with a cache it appends the new keys/values per layer so one token at a time
    can be decoded (``key_mask`` then covers all cached positions). ``modules.TransformerLM.forward`` is never
    called, but every LM weight is used.
    """

    def __init__(self, lm: TransformerLM, cfg: UnifiedConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.lm = lm
        d = lm.token_embeddings.weight.shape[1]
        assert lm.token_embeddings.weight.shape[0] == cfg.vocab_size, "call extend_vocab(lm, cfg.vocab_size) first"
        self.gen_embed = Embedding(cfg.codebook_size, d)
        with torch.no_grad():
            self.gen_embed.weight.mul_(0.02)          # the text embeddings of a trained LM have std ≈ 0.02
        self.gen_head = Linear(d, cfg.codebook_size)
        if cfg.understanding:
            self.vit = VisionTransformer(cfg.vit_patch, cfg.d_vit, cfg.vit_layers, cfg.vit_heads, cfg.vit_d_ff)
            for p in self.vit.parameters():
                p.requires_grad_(False)
            self.und_adaptor = PatchMerger(cfg.d_vit, d, cfg.merge)
        rope = lm.layers[0].attn.rope
        assert rope is not None, "the LM must use RoPE"
        self.mrope = MRotaryEmbedding(rope, cfg.mrope_section)
        self.num_heads = lm.layers[0].attn.num_heads

    # -- the backbone --------------------------------------------------------------------------- #
    def _attention(self, attn, h, cos, sin, mask, layer_cache):
        """One causal self-attention layer of the base model with external rotary tables and an optional cache.

        Args:
            attn: the base block's ``MultiHeadSelfAttention``; its ``q_proj / k_proj / v_proj / output_proj`` are used, its own RoPE is not.
            h: ``(B, T, d_model)`` normalised input of the new tokens.
            cos: ``(B, T, d_h / 2)`` rotary cosines of the new tokens from ``self.mrope``.
            sin: ``(B, T, d_h / 2)`` rotary sines.
            mask: ``(B, 1, T, Tk)`` bool from :func:`attention_mask`; ``Tk = T`` plus the cached length.
            layer_cache: ``None`` or a dict; when it holds ``"k"`` / ``"v"`` they are prepended to the new
                keys / values, and the concatenation is stored back.
        Returns:
            ``(B, T, d_model)`` after ``output_proj``.
        Steps:
            1. Project and split heads: ``q, k, v → (B, H, T, d_h)`` with ``rearrange("b t (h d) -> b h t d")``.
            2. ``unsqueeze(1)`` the tables so they broadcast over heads, cast to ``q.dtype``, and apply ``rotate_interleaved`` to ``q`` and ``k``.
            3. If a cache dict is given and non-empty, ``cat`` the cached ``k`` / ``v`` before the new ones along the token axis; store the result in the dict.
            4. ``F.scaled_dot_product_attention(q, k, v, attn_mask=mask)``.
            5. Merge heads back to ``(B, T, d_model)`` and apply ``output_proj``.
        Pitfalls:
            RoPE goes on *before* caching so cached keys carry their positions. The text path must match
            ``TransformerLM.forward`` to 1e-5 (``test_text_path_matches_base_lm_bit_for_bit``), which the
            interleaved rotation from Module 2 guarantees when the three streams are equal.
        """
        q = rearrange(attn.q_proj(h), "b t (h d) -> b h t d", h=self.num_heads)
        k = rearrange(attn.k_proj(h), "b t (h d) -> b h t d", h=self.num_heads)
        v = rearrange(attn.v_proj(h), "b t (h d) -> b h t d", h=self.num_heads)
        c, s = cos.unsqueeze(1).to(q.dtype), sin.unsqueeze(1).to(q.dtype)
        q, k = rotate_interleaved(q, c, s), rotate_interleaved(k, c, s)
        if layer_cache is not None:
            if "k" in layer_cache:
                k = torch.cat([layer_cache["k"], k], dim=2)
                v = torch.cat([layer_cache["v"], v], dim=2)
            layer_cache["k"], layer_cache["v"] = k, v
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)   # same math as modules.scaled_dot_product_attention
        return attn.output_proj(rearrange(out, "b h t d -> b t (h d)"))

    def hidden(self, embeds: torch.Tensor, pos_ids: torch.Tensor, key_mask: torch.Tensor,
               cache: list[dict] | None = None) -> tuple[torch.Tensor, list[dict] | None]:
        """Run the LM blocks over arbitrary embeddings with M-RoPE positions, a padding mask and a KV cache.

        Args:
            embeds: ``(B, T, d_model)`` input embeddings of the new tokens (text, codes or adaptor outputs).
            pos_ids: ``(B, 3, T)`` their M-RoPE position ids.
            key_mask: ``(B, Tk)`` bool over *all* keys (cached + new), True on real tokens.
            cache: ``None`` (no caching) or a list of per-layer dicts, empty on the first call; grown in place.
        Returns:
            ``(h, cache)`` with ``h = ln_final(x)`` of shape ``(B, T, d_model)``.
        Steps:
            1. ``cos, sin = self.mrope(pos_ids)`` → ``(B, T, d_h / 2)`` each.
            2. ``mask = attention_mask(key_mask, n_query=T)``.
            3. If ``cache`` is a list, append ``{}`` until it has one dict per layer; otherwise use ``None`` for every layer.
            4. For each block: ``x = x + _attention(layer.attn, layer.ln1(x), cos, sin, mask, lc)`` then ``x = x + layer.ffn(layer.ln2(x))``.
            5. Return ``lm.ln_final(x), cache``.
        Pitfalls:
            The queries are the last ``T`` of the ``Tk`` keys. ``test_kv_cache_matches_full_forward`` decodes
            one code at a time through the cache and compares with the teacher-forced logits to 1e-4.
        """
        lm = self.lm
        cos, sin = self.mrope(pos_ids)                                  # (B, T_new, d/2)
        mask = attention_mask(key_mask, n_query=embeds.shape[1])
        x = embeds
        if cache is None:
            layer_caches = [None] * len(lm.layers)
        else:
            while len(cache) < len(lm.layers):
                cache.append({})
            layer_caches = cache
        for layer, lc in zip(lm.layers, layer_caches):
            x = x + self._attention(layer.attn, layer.ln1(x), cos, sin, mask, lc)
            x = x + layer.ffn(layer.ln2(x))
        return lm.ln_final(x), cache

    # -- generation direction ------------------------------------------------------------------- #
    def gen_embeds(self, text_ids: torch.Tensor, codes: torch.Tensor | None) -> torch.Tensor:
        """Input embeddings of the generation sequence ``[caption ; <|gen_start|> ; codes]``.

        Args:
            text_ids: ``(B, L)`` long caption ids (padded).
            codes: ``(B, n)`` or ``(B, g, g)`` long image codes, or ``None`` / empty for the prefix alone.
        Returns:
            ``(B, L + 1 + n, d_model)``.
        Steps:
            1. ``lm.token_embeddings(text_ids)`` for the caption.
            2. The ``<|gen_start|>`` row of the same table, shape ``(B, 1, d)``.
            3. ``gen_embed(codes.reshape(B, -1))`` when codes are given and non-empty.
            4. ``cat`` along the token axis.
        Pitfalls:
            Codes come from ``gen_embed`` and text from ``lm.token_embeddings``: two tables over two
            vocabularies that happen to share one sequence.
        """
        B = text_ids.shape[0]
        start = self.lm.token_embeddings(torch.full((B, 1), self.cfg.gen_start_id, device=text_ids.device, dtype=torch.long))
        parts = [self.lm.token_embeddings(text_ids), start]
        if codes is not None and codes.numel():
            parts.append(self.gen_embed(codes.reshape(B, -1)))
        return torch.cat(parts, dim=1)

    def gen_key_mask(self, text_mask: torch.Tensor, n_codes: int) -> torch.Tensor:
        B = text_mask.shape[0]
        return torch.cat([text_mask, torch.ones(B, 1 + n_codes, dtype=torch.bool, device=text_mask.device)], dim=1)

    def gen_logits(self, text_ids: torch.Tensor, text_mask: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """Teacher-forced next-code logits for every image position (eq. 8).

        The state at ``<|gen_start|>`` predicts code 0 and the state at code ``k`` predicts code ``k + 1``,
        so the last code is the input to nothing and is left out of the sequence. Text positions get no loss.

        Args:
            text_ids: ``(B, L)`` long.
            text_mask: ``(B, L)`` bool key mask.
            codes: ``(B, n)`` or ``(B, g, g)`` long target codes.
        Returns:
            ``(B, n, K)`` logits over the codebook.
        Steps:
            1. ``n`` = codes per image; ``emb = gen_embeds(text_ids, codes.reshape(B, -1)[:, :-1])`` → ``(B, L + n, d)``.
            2. ``pos = gen_position_ids(L, grid, B)[:, :, :L + n]``.
            3. ``key_mask = gen_key_mask(text_mask, n − 1)``.
            4. ``h, _ = hidden(emb, pos, key_mask)``; return ``gen_head(h[:, L:])``.
        Pitfalls:
            ``test_gen_logits_shape_causality_and_text_dependence``: changing code 7 may change logits only
            at positions 8 and later; changing a *padded* caption slot may change nothing at all.
        """
        B, n = codes.shape[0], codes.reshape(codes.shape[0], -1).shape[1]
        emb = self.gen_embeds(text_ids, codes.reshape(B, -1)[:, :-1])
        pos = gen_position_ids(text_ids.shape[1], self.cfg.grid, B, text_ids.device)[:, :, :emb.shape[1]]
        h, _ = self.hidden(emb, pos, self.gen_key_mask(text_mask, n - 1))
        return self.gen_head(h[:, text_ids.shape[1]:])

    def gen_loss(self, text_ids: torch.Tensor, text_mask: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """Cross-entropy over the image codes only, averaged over all ``B · n`` positions.

        Args:
            text_ids: ``(B, L)`` long.
            text_mask: ``(B, L)`` bool.
            codes: ``(B, n)`` or ``(B, g, g)`` long targets.
        Returns:
            Scalar loss in nats per image token (divide by ``ln 2`` for bits).
        Steps:
            1. ``logits = gen_logits(text_ids, text_mask, codes)``.
            2. ``F.cross_entropy(logits.reshape(-1, K).float(), codes.reshape(-1))``.
        """
        logits = self.gen_logits(text_ids, text_mask, codes)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), codes.reshape(-1))

    # -- understanding direction ---------------------------------------------------------------- #
    @torch.no_grad()
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Frozen ViT features ``(B, N, d_vit)`` of 64x64 images in [-1, 1] (upsampled to ``und_image_size``)."""
        x = upsample_for_vit(images, self.cfg.und_image_size)
        patches, grid = patchify_batch(x, self.cfg.vit_patch)
        out, _ = self.vit(patches.to(next(self.vit.parameters()).dtype), grid)
        return out

    def und_embeds(self, vit_feats: torch.Tensor, caption_ids: torch.Tensor) -> torch.Tensor:
        """Input embeddings of the understanding sequence ``[<|und_start|> ; adaptor(ViT) ; <|und_end|> ; caption]``.

        Args:
            vit_feats: ``(B, N, d_vit)`` frozen ViT features from :meth:`encode_images`, ``N = (S / p)²``.
            caption_ids: ``(B, Lc)`` long caption ids (``Lc = 0`` for the prefix alone).
        Returns:
            ``(B, 1 + N / m² + 1 + Lc, d_model)``.
        Steps:
            1. ``g = und_image_size // vit_patch``; ``img = und_adaptor(vit_feats, (g, g))`` → ``(B, N / m², d)``.
            2. The ``<|und_start|>`` and ``<|und_end|>`` rows of ``lm.token_embeddings``, each ``(B, 1, d)``.
            3. ``cat([start, img, end, token_embeddings(caption_ids)])`` along the token axis, with ``img`` cast to the text dtype.
        """
        B = vit_feats.shape[0]
        g = self.cfg.und_image_size // self.cfg.vit_patch
        img = self.und_adaptor(vit_feats, (g, g))
        dev = caption_ids.device
        start = self.lm.token_embeddings(torch.full((B, 1), self.cfg.und_start_id, device=dev, dtype=torch.long))
        end = self.lm.token_embeddings(torch.full((B, 1), self.cfg.und_end_id, device=dev, dtype=torch.long))
        return torch.cat([start, img.to(start.dtype), end, self.lm.token_embeddings(caption_ids)], dim=1)

    def und_logits(self, images: torch.Tensor, caption_ids: torch.Tensor, caption_mask: torch.Tensor) -> torch.Tensor:
        """Teacher-forced caption logits: ``<|und_end|>`` predicts caption token 0, token ``j`` predicts ``j + 1``.

        Args:
            images: ``(B, 3, 64, 64)`` in ``[-1, 1]``.
            caption_ids: ``(B, Lc)`` long; the data appends eos as the last real token.
            caption_mask: ``(B, Lc)`` bool, True on real caption tokens.
        Returns:
            ``(B, Lc, V)`` logits over the extended text vocabulary.
        Steps:
            1. ``feats = encode_images(images)``; ``emb = und_embeds(feats, caption_ids[:, :-1])``.
            2. ``pos = und_position_ids(n_und_tokens, und_grid, Lc − 1, B)``.
            3. ``key_mask`` = ``True`` over the ``n_und_tokens + 2`` prefix positions, then ``caption_mask[:, :-1]``.
            4. ``h, _ = hidden(emb, pos, key_mask)``; return ``lm.lm_head(h[:, n_und_tokens + 1:])``.
        Pitfalls:
            The prefix has ``n_und_tokens + 2`` positions but the logits start at index ``n_und_tokens + 1``
            (the ``<|und_end|>`` state); off by one here shifts every caption prediction
            (``test_understanding_path_shapes_loss_mask_and_frozen_vit`` checks the shape ``(B, Lc, V)``).
        """
        feats = self.encode_images(images)
        emb = self.und_embeds(feats, caption_ids[:, :-1])
        B, Lc = caption_ids.shape
        n_img = self.cfg.n_und_tokens
        pos = und_position_ids(n_img, self.cfg.und_grid, Lc - 1, B, images.device)
        key_mask = torch.cat([torch.ones(B, n_img + 2, dtype=torch.bool, device=images.device), caption_mask[:, :-1]], 1)
        h, _ = self.hidden(emb, pos, key_mask)
        return self.lm.lm_head(h[:, n_img + 1:])

    def und_loss(self, images: torch.Tensor, caption_ids: torch.Tensor, caption_mask: torch.Tensor) -> torch.Tensor:
        """Cross-entropy on caption tokens; padded slots are ignored.

        Args:
            images: ``(B, 3, 64, 64)`` in ``[-1, 1]``.
            caption_ids: ``(B, Lc)`` long.
            caption_mask: ``(B, Lc)`` bool.
        Returns:
            Scalar loss in nats per real caption token.
        Steps:
            1. ``logits = und_logits(images, caption_ids, caption_mask)``.
            2. ``targets = caption_ids.masked_fill(~caption_mask, IGNORE_INDEX)``.
            3. ``F.cross_entropy(logits.reshape(-1, V).float(), targets.reshape(-1), ignore_index=IGNORE_INDEX)``.
        Pitfalls:
            ``test_understanding_path_shapes_loss_mask_and_frozen_vit`` changes a padded caption id and
            requires the loss not to move.
        """
        logits = self.und_logits(images, caption_ids, caption_mask)
        targets = caption_ids.masked_fill(~caption_mask, IGNORE_INDEX)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), ignore_index=IGNORE_INDEX)

    @torch.no_grad()
    def caption(self, images: torch.Tensor, max_new_tokens: int = 30) -> list[list[int]]:
        """Greedy KV-cached captions of 64x64 images through the understanding path.

        Args:
            images: ``(B, 3, 64, 64)`` in ``[-1, 1]``.
            max_new_tokens: decode budget per image.
        Returns:
            ``B`` lists of token ids, cut at (and excluding) the first eos.
        Steps:
            1. ``feats = encode_images(images)``; ``emb = und_embeds(feats, empty (B, 0) long ids)``; ``T0 = emb.shape[1]``.
            2. ``pos_all = und_position_ids(n_und_tokens, und_grid, max_new_tokens, B)``; prefill with ``hidden(emb, pos_all[:, :, :T0], ones(B, T0), cache=[])``.
            3. Loop ``j``: ``nxt = lm_head(h[:, -1]).argmax(-1)``; rows already finished keep emitting eos; record ``nxt``; mark rows that produced eos; stop when all are done or ``j`` is the last step.
            4. Otherwise extend ``key_mask`` by one True column and run ``hidden(token_embeddings(nxt[:, None]), pos_all[:, :, T0 + j : T0 + j + 1], key_mask, cache)``.
            5. Convert rows to lists and cut each at its first eos.
        Pitfalls:
            Positions continue from the prefix (``T0 + j``), not from zero; the test only checks lengths, so
            check the printed captions of the released checkpoint yourself (Try it).
        """
        cfg = self.cfg
        B, dev = images.shape[0], images.device
        feats = self.encode_images(images)
        emb = self.und_embeds(feats, torch.zeros(B, 0, dtype=torch.long, device=dev))
        n_img = cfg.n_und_tokens
        pos_all = und_position_ids(n_img, cfg.und_grid, max_new_tokens, B, dev)
        T0 = emb.shape[1]
        key_mask = torch.ones(B, T0, dtype=torch.bool, device=dev)
        cache: list[dict] = []
        h, cache = self.hidden(emb, pos_all[:, :, :T0], key_mask, cache)
        out = torch.zeros(B, max_new_tokens, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        for j in range(max_new_tokens):
            nxt = self.lm.lm_head(h[:, -1]).float().argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, cfg.eos_id), nxt)
            out[:, j] = nxt
            done |= nxt == cfg.eos_id
            if done.all() or j == max_new_tokens - 1:
                break
            key_mask = torch.cat([key_mask, torch.ones(B, 1, dtype=torch.bool, device=dev)], 1)
            h, cache = self.hidden(self.lm.token_embeddings(nxt[:, None]), pos_all[:, :, T0 + j:T0 + j + 1], key_mask, cache)
        res = []
        for row in out.tolist():
            res.append(row[:row.index(cfg.eos_id)] if cfg.eos_id in row else row)
        return res


def build_unified(cfg: UnifiedConfig, lm_state: dict | None = None, vit_state: dict | None = None) -> UnifiedLM:
    """``TransformerLM(**cfg.lm)`` (optionally loaded from the base checkpoint's state dict), vocabulary
    extended by the six specials, wrapped in :class:`UnifiedLM`; ``vit_state`` (Module 2's ``vit.*`` weights)
    is loaded into the frozen understanding encoder when given."""
    lm = TransformerLM(**cfg.lm)
    if lm_state is not None:
        lm.load_state_dict(lm_state)
    extend_vocab(lm, cfg.vocab_size)
    model = UnifiedLM(lm, cfg)
    if vit_state is not None and cfg.understanding:
        model.vit.load_state_dict(vit_state)
    return model


# --------------------------------------------------------------------------- #
# §5  Sampling: classifier-free guidance on logits, top-k / top-p, KV-cached raster decode
# --------------------------------------------------------------------------- #


def cfg_logits(cond: torch.Tensor, uncond: torch.Tensor, scale: float) -> torch.Tensor:
    """Classifier-free guidance on logits (LlamaGen, Janus): ``l = l_u + s (l_c − l_u)`` (eq. 11).

    Args:
        cond: ``(B, K)`` logits with the caption.
        uncond: ``(B, K)`` logits with ``<|no_text|>`` in place of the caption.
        scale: ``s``; 1 = no guidance.
    Returns:
        ``(B, K)`` guided logits; at ``scale == 1`` the ``cond`` tensor itself, so callers can skip the null branch.
    Steps:
        1. If ``scale == 1.0`` return ``cond`` (the same object).
        2. Otherwise ``uncond + scale * (cond − uncond)``.
    """
    if scale == 1.0:
        return cond
    return uncond + scale * (cond - uncond)


def filter_logits(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """Top-k then top-p (nucleus) filtering; filtered entries become ``-inf`` (eq. 12).

    Args:
        logits: ``(…, V)``.
        top_k: keep the ``k`` largest per row (``0`` = off).
        top_p: keep the smallest prefix of the descending-sorted distribution whose mass reaches ``p`` (``1.0`` = off).
    Returns:
        ``(…, V)`` a new tensor with ``-inf`` outside the kept set; the argmax is always kept.
    Steps:
        1. Clone. If ``0 < top_k < V``: ``kth`` = the ``k``-th largest value per row (``topk(...).values[..., -1:]``); fill ``out < kth`` with ``-inf``.
        2. If ``top_p < 1``: sort descending, ``probs = softmax(sorted)``, ``cum = cumsum(probs)``.
        3. Drop where ``cum − probs >= top_p`` (the mass *before* a token already reached ``p``), so the first token always survives.
        4. Scatter the sorted values back to their original columns.
    Pitfalls:
        ``test_cfg_logits_and_filters``: ``top_p = 0.01`` must keep exactly the argmax, and ``top_p = 0.8``
        on probabilities ``[0.03, 0.64, 0.24, 0.09]`` must keep the two largest.
    """
    out = logits.clone()
    if top_k and top_k < out.shape[-1]:
        kth = out.topk(top_k, dim=-1).values[..., -1:]
        out = out.masked_fill(out < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, idx = out.sort(dim=-1, descending=True)
        probs = sorted_logits.softmax(-1)
        cum = probs.cumsum(-1)
        drop = (cum - probs) >= top_p                          # keep tokens until the mass is reached
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        out = torch.full_like(out, float("-inf")).scatter(-1, idx, sorted_logits)
    return out


def sample_from_logits(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                       generator: torch.Generator | None = None) -> torch.Tensor:
    """Greedy or tempered multinomial sampling from filtered logits.

    Args:
        logits: ``(B, V)``.
        temperature: ``<= 0`` → argmax; otherwise the logits are divided by it before filtering.
        top_k: passed to :func:`filter_logits`.
        top_p: passed to :func:`filter_logits`.
        generator: optional ``torch.Generator`` for reproducible draws.
    Returns:
        ``(B,)`` long sampled ids.
    Steps:
        1. ``temperature <= 0`` → ``logits.argmax(-1)``.
        2. ``f = filter_logits(logits.float() / temperature, top_k, top_p)``.
        3. ``torch.multinomial(f.softmax(-1), 1, generator=generator).squeeze(-1)``.
    """
    if temperature <= 0:
        return logits.argmax(-1)
    f = filter_logits(logits.float() / temperature, top_k, top_p)
    return torch.multinomial(f.softmax(-1), 1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate_codes(model: UnifiedLM, text_ids: torch.Tensor, text_mask: torch.Tensor, cfg_scale: float = 1.0,
                   temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                   generator: torch.Generator | None = None, n_tokens: int | None = None) -> torch.Tensor:
    """Raster-order AR decode of an image with a KV cache and classifier-free guidance (§5).

    With ``cfg_scale != 1`` the batch is doubled: rows ``[0, B)`` carry the caption, rows ``[B, 2B)``
    carry ``<|no_text|>``; both see the same sampled codes and the guided logits pick the next one.

    Args:
        model: a :class:`UnifiedLM`.
        text_ids: ``(B, L)`` long caption ids.
        text_mask: ``(B, L)`` bool.
        cfg_scale: guidance ``s``; ``1.0`` runs the conditional branch alone.
        temperature: sampling temperature (``0`` = greedy).
        top_k: see :func:`sample_from_logits`.
        top_p: see :func:`sample_from_logits`.
        generator: optional ``torch.Generator``.
        n_tokens: codes to generate (default ``grid²``).
    Returns:
        ``(B, n_tokens)`` long codes in raster order.
    Steps:
        1. If guided, build the null captions with ``drop_text`` on every row and ``cat`` them below the real ones: rows ``[0, B)`` conditional, ``[B, 2B)`` unconditional; ``Bt`` = rows after doubling.
        2. ``pos_all = gen_position_ids(L, grid, Bt)``; ``emb = gen_embeds(text_ids, None)``; ``key_mask = gen_key_mask(text_mask, 0)``; prefill ``h, cache = hidden(emb, pos_all[:, :, :L + 1], key_mask, [])``.
        3. Loop ``k`` over ``n_tokens``: ``logits = gen_head(h[:, -1]).float()``; if guided ``logits = cfg_logits(logits[:B], logits[B:], s)``; ``nxt = sample_from_logits(logits, ...)``; store it; stop after the last code.
        4. Feed the *same* ``nxt`` to both halves (``nxt.repeat(2)`` when guided), extend ``key_mask`` by one True column, and run ``hidden(gen_embed(step[:, None]), pos_all[:, :, L + 1 + k : L + 2 + k], key_mask, cache)``.
    Pitfalls:
        ``test_generate_codes_greedy_matches_teacher_forcing_and_cfg_doubles_the_batch``: the greedy guided
        sample must equal the argmax of ``cfg_logits`` applied to two full teacher-forced passes, so the
        conditional and unconditional rows must see identical code histories.
    """
    cfg = model.cfg
    B, dev = text_ids.shape[0], text_ids.device
    n = n_tokens or cfg.n_image_tokens
    guided = cfg_scale != 1.0
    if guided:
        null_ids, null_mask = drop_text(text_ids, text_mask, torch.ones(B, dtype=torch.bool, device=dev),
                                        cfg.no_text_id, cfg.pad_id)
        text_ids, text_mask = torch.cat([text_ids, null_ids]), torch.cat([text_mask, null_mask])
    Bt = text_ids.shape[0]
    L = text_ids.shape[1]
    pos_all = gen_position_ids(L, cfg.grid, Bt, dev)
    emb = model.gen_embeds(text_ids, None)                    # text + <|gen_start|>
    key_mask = model.gen_key_mask(text_mask, 0)
    cache: list[dict] = []
    h, cache = model.hidden(emb, pos_all[:, :, :L + 1], key_mask, cache)
    codes = torch.zeros(B, n, dtype=torch.long, device=dev)
    for k in range(n):
        logits = model.gen_head(h[:, -1]).float()
        if guided:
            logits = cfg_logits(logits[:B], logits[B:], cfg_scale)
        nxt = sample_from_logits(logits, temperature, top_k, top_p, generator)
        codes[:, k] = nxt
        if k == n - 1:
            break
        step_in = nxt.repeat(2) if guided else nxt
        key_mask = torch.cat([key_mask, torch.ones(Bt, 1, dtype=torch.bool, device=dev)], 1)
        h, cache = model.hidden(model.gen_embed(step_in[:, None]), pos_all[:, :, L + 1 + k:L + 2 + k], key_mask, cache)
    return codes


# --------------------------------------------------------------------------- #
# §6  Evaluation helpers
# --------------------------------------------------------------------------- #


def bits_per_token(nll_nats: float) -> float:
    """Nats per token → bits per token (eq. 13).

    Args:
        nll_nats: mean negative log-likelihood per image token in nats.
    Returns:
        ``nll_nats / ln 2``; a uniform model over ``K`` codes scores ``log2 K``.
    Steps:
        1. Divide by ``math.log(2)``.
    """
    return nll_nats / math.log(2)


def marginal_nll(train_codes: torch.Tensor, eval_codes: torch.Tensor, size: int) -> float:
    """The unigram baseline: NLL of held-out codes under the training code frequencies (eq. 14).

    An AR model that does not beat this has learned nothing about *where* codes go, only *which*
    codes are common.

    Args:
        train_codes: ``(…)`` long codes of the training set.
        eval_codes: ``(…)`` long codes to score.
        size: codebook size ``K``.
    Returns:
        Float nats per token, ``−mean log p(eval_code)`` with Laplace-smoothed ``p``.
    Steps:
        1. ``counts = bincount(train_codes.flatten(), minlength=K).double() + 1``.
        2. ``logp = log(counts / counts.sum())``.
        3. ``−logp[eval_codes.flatten()].mean()`` as a Python float.
    """
    counts = torch.bincount(train_codes.reshape(-1), minlength=size).double() + 1.0
    logp = (counts / counts.sum()).log()
    return float(-logp[eval_codes.reshape(-1)].mean())


STOPWORDS = set("""a an the of on in at to with and or for from by is are be being been it its this that these those
there here some two three four five six several many very large small big little while near next into onto over
under up down out off his her their our your my one who which what as has have had do does did front back top
side other another each own same just also then than too around through across along about between behind
beside above below piece set group bunch couple pair lot lots row rows image picture photo photograph shot view
scene close closeup day time""".split())
STOP_VERBS = set("sitting standing laying lying holding riding walking looking playing eating flying parked".split())


def content_words(text: str) -> list[str]:
    """Lower-cased alphabetic words minus stopwords and a few generic verbs, crude singularisation
    (trailing ``s`` on words longer than 3 letters). Order kept, duplicates removed."""
    out = []
    for w in simple_word_tokens(text):
        if w in STOPWORDS or w in STOP_VERBS or w.isdigit() or len(w) < 3:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if w not in out:
            out.append(w)
    return out


COCO_NOUNS = ("person people man woman men women boy girl child kid baby bicycle bike car motorcycle airplane plane "
              "jet bus train truck boat light hydrant sign meter bench bird cat dog horse sheep cow elephant bear "
              "zebra giraffe backpack umbrella handbag purse tie suitcase luggage frisbee ski skis snowboard ball kite "
              "bat glove skateboard surfboard racket bottle glass cup fork knife spoon bowl banana apple sandwich "
              "orange broccoli carrot hotdog pizza donut doughnut cake chair couch sofa plant bed table toilet tv "
              "television laptop mouse remote keyboard phone microwave oven toaster sink refrigerator fridge book "
              "clock vase scissors teddy drier toothbrush street road field beach water ocean sky grass snow tree "
              "building room kitchen bathroom mountain city river lake road track court tennis baseball soccer "
              "surfer skier skateboarder player rider surf wave hill flower food plate desk wall window door "
              "computer bike motorbike cellphone ground floor").split()
COCO_NOUN_SET = {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in COCO_NOUNS}


def main_noun(prompt: str) -> str | None:
    """The first content word of the prompt that is a COCO-style object / scene noun (``COCO_NOUNS``), else the
    first content word. This is what the showcase requires the judge's caption to share."""
    cw = content_words(prompt)
    for w in cw:
        if w in COCO_NOUN_SET:
            return w
    return cw[0] if cw else None


def judge_scores(prompt: str, judge_caption: str) -> dict:
    """Score a sample by how well a caption of it, written by Module 2's VLM, matches the prompt.

    Limits: the judge was trained on 224-px photos and sees a blurry upsampled 64x64 sample; it has its
    own BLEU-1 of 0.62 on real photos, so a miss can be the judge's, and synonyms (bike / bicycle) are
    only partly handled by ``COCO_NOUNS``. Report real-photo and unconditional baselines next to it.

    Args:
        prompt: the text the image was generated from.
        judge_caption: the judge's caption of the generated image.
    Returns:
        dict with ``cw_precision`` (fraction of the prompt's content words the caption contains),
        ``bleu1`` (unigram precision of the caption against the prompt with the brevity penalty),
        ``shared`` (the shared content words in prompt order) and ``noun_match`` (bool: ``main_noun(prompt)`` is shared).
    Steps:
        1. ``p, c = content_words(prompt), content_words(judge_caption)``; ``shared = [w for w in p if w in c]``.
        2. ``bleu = corpus_bleu([simple_word_tokens(caption)], [[simple_word_tokens(prompt)]], max_n=1)["bleu1"]``.
        3. ``noun = main_noun(prompt)``; return the dict with ``cw_precision = len(shared) / max(1, len(p))``.
    Pitfalls:
        Precision is over the *prompt's* content words (``test_judge_scores_content_words_and_main_noun``
        expects 0.75 when one of four is missing), not over the caption's.
    """
    p, c = content_words(prompt), content_words(judge_caption)
    shared = [w for w in p if w in c]
    bleu = corpus_bleu([simple_word_tokens(judge_caption)], [[simple_word_tokens(prompt)]], max_n=1)["bleu1"]
    noun = main_noun(prompt)
    return dict(cw_precision=len(shared) / max(1, len(p)), bleu1=bleu, shared=shared,
                noun_match=noun is not None and noun in shared)


COLOURS = {
    "red": (0.0, 1.0), "orange": (30.0, 1.0), "yellow": (60.0, 1.0), "green": (120.0, 1.0), "blue": (220.0, 1.0),
    "purple": (280.0, 1.0), "pink": (330.0, 1.0),
}


def dominant_hue(images: torch.Tensor, center: float = 0.5, sat_min: float = 0.25) -> tuple[torch.Tensor, torch.Tensor]:
    """For ``(B, 3, H, W)`` in [-1, 1]: the circular-mean hue in degrees of the sufficiently saturated pixels in
    the central ``center`` fraction of the image, and the fraction of central pixels that are saturated.
    Grey / white / black objects have no hue; ``sat_min`` keeps them out of the mean."""
    x = (images.float().clamp(-1, 1) + 1) / 2
    H, W = x.shape[-2:]
    h0, w0 = int(H * (1 - center) / 2), int(W * (1 - center) / 2)
    x = x[:, :, h0:H - h0, w0:W - w0]
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    mx, mn = x.max(1).values, x.min(1).values
    delta = (mx - mn).clamp_min(1e-6)
    hue = torch.where(mx == r, ((g - b) / delta) % 6, torch.where(mx == g, (b - r) / delta + 2, (r - g) / delta + 4)) * 60
    sat = (mx - mn) / mx.clamp_min(1e-6)
    w = ((sat >= sat_min) & (mx > 0.15)).float()
    ang = hue * math.pi / 180
    cx = (w * ang.cos()).flatten(1).sum(1)
    cy = (w * ang.sin()).flatten(1).sum(1)
    mean_hue = (torch.atan2(cy, cx) * 180 / math.pi) % 360
    return mean_hue, w.flatten(1).mean(1)


def colour_check(images: torch.Tensor, colour: str, tol: float = 35.0, min_frac: float = 0.15) -> torch.Tensor:
    """Does the centre of each image have the named colour?

    Args:
        images: ``(B, 3, H, W)`` in ``[-1, 1]``.
        colour: a key of ``COLOURS`` (hue-based) or ``white`` / ``black`` / ``gray`` (brightness-based).
        tol: hue tolerance in degrees.
        min_frac: minimum saturated fraction of the centre for a hue verdict; below it the centre counts as unsaturated.
    Returns:
        ``(B,)`` bool.
    Steps:
        1. ``hue, frac = dominant_hue(images)``.
        2. Hue colours: circular distance ``d = min(|hue − target| mod 360, 360 − that)``; pass when ``d <= tol`` and ``frac >= min_frac``.
        3. Otherwise the mean brightness of the central half of the image (pixels mapped to ``[0, 1]``): white ``> 0.6``, black ``< 0.35``, gray in between, each together with ``frac < min_frac``.
    Pitfalls:
        The hue distance must wrap: red sits at 0° and a hue of 350° is 10° away, not 350°
        (``test_colour_check_and_sharpness``).
    """
    hue, frac = dominant_hue(images)
    if colour in COLOURS:
        target = COLOURS[colour][0]
        d = (hue - target).abs() % 360
        d = torch.minimum(d, 360 - d)
        return (d <= tol) & (frac >= min_frac)
    x = (images.float().clamp(-1, 1) + 1) / 2
    H, W = x.shape[-2:]
    h0, w0 = H // 4, W // 4
    bright = x[:, :, h0:H - h0, w0:W - w0].mean((1, 2, 3))
    if colour == "white":
        return (frac < min_frac) & (bright > 0.6)
    if colour == "black":
        return (frac < min_frac) & (bright < 0.35)
    return (frac < min_frac) & (bright >= 0.35) & (bright <= 0.6)


def sharpness(images: torch.Tensor) -> torch.Tensor:
    """Per-image mean absolute Laplacian of the luma (in [0, 1] units) — a cheap proxy for how much
    high-frequency detail an image has. Real 64x64 COCO val photos score about 0.13; their VQ round
    trips about 0.08; the guided samples of the reference runs about 0.08 (§7). It says nothing about
    whether the detail is *right*: random-init samples score 0.18 because they are noise."""
    x = (images.float().clamp(-1, 1) + 1) / 2
    luma = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=x.device).view(1, 1, 3, 3)
    lap = F.conv2d(luma[:, None], k)
    return lap.abs().flatten(1).mean(1)


def caption_counter(captions: list[str]) -> Counter:
    """Content-word frequencies over a list of captions (used to pick template nouns and to report what the
    judge says most often)."""
    c: Counter = Counter()
    for cap in captions:
        c.update(content_words(cap))
    return c


def parse_template(prompt: str) -> tuple[str, str] | None:
    """``"a red bus"`` → ``("red", "bus")`` when the prompt is ``a|an <colour> <noun> …``; else None."""
    m = re.match(r"^(?:a|an)\s+(\w+)\s+(\w+)", prompt.strip().lower())
    if m and (m.group(1) in COLOURS or m.group(1) in ("white", "black", "gray", "grey")):
        return m.group(1).replace("grey", "gray"), m.group(2)
    return None
