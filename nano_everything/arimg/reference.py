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
    that together push usage from ~30% to ~100%: a *low* code dimension (8 instead of 256) and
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
        flat = F.normalize(z.reshape(-1, self.dim).float(), dim=-1)
        sim = flat @ self.codebook.t()                    # cosine similarity: unit vectors on both sides
        return sim.argmax(-1).view(z.shape[:-1])

    def dequantize(self, codes: torch.Tensor) -> torch.Tensor:
        return F.embedding(codes, self.codebook)

    @torch.no_grad()
    def ema_update(self, z_flat: torch.Tensor, codes: torch.Tensor) -> None:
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
    """``codes (…,)`` → ``(fraction of entries used at least once, perplexity = exp(entropy of the
    empirical code distribution))``. A healthy 1024-entry codebook has usage near 1.0 and perplexity
    in the several hundreds; collapse shows up here before it shows up in PSNR."""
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
        z = rearrange(self.encoder(images), "b d h w -> b h w d")
        q, codes, commit = self.vq(z)
        recon = self.decoder(rearrange(q, "b h w d -> b d h w"))
        return recon, codes, commit

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        z = rearrange(self.encoder(images), "b d h w -> b h w d")
        return self.vq.quantize(z)

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        q = self.vq.dequantize(codes).to(self.decoder.stem.weight.dtype)
        return self.decoder(rearrange(q, "b h w d -> b d h w")).clamp(-1, 1)


def reconstruction_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``L1 + L2`` between reconstruction and target (both in [-1, 1]). VQGAN and LlamaGen add LPIPS and an
    adversarial PatchGAN term (Appendix A); without them reconstructions are smooth where textures were."""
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
    """Right-pad caption token lists to ``(B, max_len)`` with ``pad_id`` (truncating longer ones) and return
    the key mask ``(B, max_len)`` (True = real token)."""
    ids = torch.full((len(token_lists), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros(len(token_lists), max_len, dtype=torch.bool)
    for i, toks in enumerate(token_lists):
        toks = list(toks)[:max_len]
        ids[i, :len(toks)] = torch.tensor(toks, dtype=torch.long)
        mask[i, :len(toks)] = True
    return ids, mask


def drop_text(text_ids: torch.Tensor, text_mask: torch.Tensor, drop: torch.Tensor, no_text_id: int,
              pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Classifier-free-guidance training: for rows where ``drop`` is True, replace the caption by a single
    ``<|no_text|>`` token followed by padding (key mask keeps only slot 0). Pure function."""
    ids, mask = text_ids.clone(), text_mask.clone()
    null = torch.full_like(ids[0], pad_id)
    null[0] = no_text_id
    null_mask = torch.zeros_like(mask[0])
    null_mask[0] = True
    ids[drop] = null
    mask[drop] = null_mask
    return ids, mask


def gen_position_ids(text_len: int, grid: int, batch: int, device=None) -> torch.Tensor:
    """M-RoPE position ids ``(B, 3, T)`` for ``[text_len caption tokens ; <|gen_start|> ; grid² image codes]``
    (``T = text_len + 1 + grid²``), following Module 2's ``get_mrope_position_ids`` rule exactly:
    text token ``i`` → ``(i, i, i)``; ``<|gen_start|>`` → ``(L, L, L)``; image code at raster index ``k``
    → ``(L+1, L+1 + k // grid, L+1 + k % grid)``. The three streams of a text token are equal, so text gets
    the base model's 1-D RoPE bit for bit; the image block gets a 2-D rotary code."""
    L = text_len
    t_text = torch.arange(L + 1, device=device)
    k = torch.arange(grid * grid, device=device)
    pos = torch.cat([
        torch.stack([t_text, t_text, t_text]),
        torch.stack([torch.full_like(k, L + 1), L + 1 + k // grid, L + 1 + k % grid]),
    ], dim=1)
    return pos[None].expand(batch, -1, -1)


def und_position_ids(n_image: int, und_grid: int, caption_len: int, batch: int, device=None) -> torch.Tensor:
    """Position ids ``(B, 3, T)`` for ``[<|und_start|> ; n_image ViT tokens ; <|und_end|> ; caption_len text]``:
    start → ``(0,0,0)``; image token ``k`` → ``(1, 1 + k // g, 1 + k % g)``; then the counter continues at
    ``1 + g`` for ``<|und_end|>`` and the caption (Module 2's rule: ``c += max(gh, gw)`` after an image)."""
    g = und_grid
    k = torch.arange(n_image, device=device)
    img = torch.stack([torch.ones_like(k), 1 + k // g, 1 + k % g])
    tail = torch.arange(1 + g, 1 + g + 1 + caption_len, device=device)
    pos = torch.cat([torch.zeros(3, 1, dtype=torch.long, device=device), img, torch.stack([tail, tail, tail])], dim=1)
    return pos[None].expand(batch, -1, -1)


def attention_mask(key_mask: torch.Tensor, n_query: int | None = None) -> torch.Tensor:
    """Boolean ``(B, 1, Tq, Tk)`` mask (True = may attend): causal **and** key not padding, with the
    diagonal always allowed so a padding query still has one key. ``key_mask: (B, Tk)``; the queries are
    the last ``n_query`` positions (``Tk`` when None), which is what a KV-cached decode step needs."""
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
        """``[text embeddings ; <|gen_start|> ; code embeddings]`` → ``(B, L + 1 + n, d)``."""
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
        """Teacher-forced logits ``(B, n, K)`` for the ``n`` image codes: the hidden state at ``<|gen_start|>``
        predicts code 0, the state at code ``k`` predicts code ``k+1``. Text positions get no loss."""
        B, n = codes.shape[0], codes.reshape(codes.shape[0], -1).shape[1]
        emb = self.gen_embeds(text_ids, codes.reshape(B, -1)[:, :-1])
        pos = gen_position_ids(text_ids.shape[1], self.cfg.grid, B, text_ids.device)[:, :, :emb.shape[1]]
        h, _ = self.hidden(emb, pos, self.gen_key_mask(text_mask, n - 1))
        return self.gen_head(h[:, text_ids.shape[1]:])

    def gen_loss(self, text_ids: torch.Tensor, text_mask: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """Cross-entropy over the image codes only (mean over all ``B·n`` positions)."""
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
        """``[<|und_start|> ; adaptor(ViT features) ; <|und_end|> ; caption embeddings]``."""
        B = vit_feats.shape[0]
        g = self.cfg.und_image_size // self.cfg.vit_patch
        img = self.und_adaptor(vit_feats, (g, g))
        dev = caption_ids.device
        start = self.lm.token_embeddings(torch.full((B, 1), self.cfg.und_start_id, device=dev, dtype=torch.long))
        end = self.lm.token_embeddings(torch.full((B, 1), self.cfg.und_end_id, device=dev, dtype=torch.long))
        return torch.cat([start, img.to(start.dtype), end, self.lm.token_embeddings(caption_ids)], dim=1)

    def und_logits(self, images: torch.Tensor, caption_ids: torch.Tensor, caption_mask: torch.Tensor) -> torch.Tensor:
        """Teacher-forced text logits ``(B, Lc, V)``: position ``<|und_end|>`` predicts caption token 0, caption
        token ``j`` predicts ``j+1`` (the last caption slot is the eos the data appends)."""
        feats = self.encode_images(images)
        emb = self.und_embeds(feats, caption_ids[:, :-1])
        B, Lc = caption_ids.shape
        n_img = self.cfg.n_und_tokens
        pos = und_position_ids(n_img, self.cfg.und_grid, Lc - 1, B, images.device)
        key_mask = torch.cat([torch.ones(B, n_img + 2, dtype=torch.bool, device=images.device), caption_mask[:, :-1]], 1)
        h, _ = self.hidden(emb, pos, key_mask)
        return self.lm.lm_head(h[:, n_img + 1:])

    def und_loss(self, images: torch.Tensor, caption_ids: torch.Tensor, caption_mask: torch.Tensor) -> torch.Tensor:
        """Cross-entropy on caption tokens (padding ignored)."""
        logits = self.und_logits(images, caption_ids, caption_mask)
        targets = caption_ids.masked_fill(~caption_mask, IGNORE_INDEX)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), ignore_index=IGNORE_INDEX)

    @torch.no_grad()
    def caption(self, images: torch.Tensor, max_new_tokens: int = 30) -> list[list[int]]:
        """Greedy captions (token ids, eos stripped) for 64x64 images, KV-cached."""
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
    """LlamaGen / Janus guidance on logits: ``l_u + s (l_c − l_u)``; returns ``cond`` unchanged at ``s = 1``."""
    if scale == 1.0:
        return cond
    return uncond + scale * (cond - uncond)


def filter_logits(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """Set to ``-inf`` everything outside the top-k, then everything outside the smallest set whose
    probability mass reaches ``top_p`` (the most likely token is always kept). ``(…, V)`` → same shape."""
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
    """Greedy when ``temperature <= 0``; otherwise multinomial from the filtered, tempered distribution."""
    if temperature <= 0:
        return logits.argmax(-1)
    f = filter_logits(logits.float() / temperature, top_k, top_p)
    return torch.multinomial(f.softmax(-1), 1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate_codes(model: UnifiedLM, text_ids: torch.Tensor, text_mask: torch.Tensor, cfg_scale: float = 1.0,
                   temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                   generator: torch.Generator | None = None, n_tokens: int | None = None) -> torch.Tensor:
    """Raster-order AR decode of ``grid²`` image codes with a KV cache. With ``cfg_scale != 1`` the batch is
    doubled: rows ``[0, B)`` carry the caption, rows ``[B, 2B)`` carry ``<|no_text|>``; both see the same
    sampled codes and the guided logits pick the next one. Returns ``(B, n_tokens)`` codes."""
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
    """Mean negative log-likelihood in nats per image token → bits per token (uniform over K codes = log2 K)."""
    return nll_nats / math.log(2)


def marginal_nll(train_codes: torch.Tensor, eval_codes: torch.Tensor, size: int) -> float:
    """The unigram baseline: NLL (nats/token) of ``eval_codes`` under the empirical code frequencies of
    ``train_codes`` (Laplace-smoothed). An AR model that does not beat this has learned nothing about
    *where* codes go, only *which* codes are common."""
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
    """How well a sample matches its prompt, read off a caption of the sample written by Module 2's VLM:

    * ``cw_precision``: fraction of the prompt's content words that appear in the judge caption
      (``content_words`` on both sides);
    * ``bleu1``: unigram precision of the judge caption against the prompt with the brevity penalty
      (``corpus_bleu`` over one pair), i.e. how much of what the judge *says* is in the prompt;
    * ``shared``: the shared content words; ``noun_match``: whether ``main_noun(prompt)`` is among them.
    Limits: the judge was trained on 224-px photos and sees a blurry upsampled 64x64 sample; it has its
    own BLEU-1 of 0.62 on real photos, so a miss can be the judge's, and synonyms (bike / bicycle) are
    only partly handled by ``COCO_NOUNS``. Report real-photo and unconditional baselines next to it."""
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
    """True where the dominant hue of the central region is within ``tol`` degrees of ``COLOURS[colour]`` and
    at least ``min_frac`` of the central pixels are saturated. For ``white`` / ``black`` / ``gray``: True when
    the saturated fraction is below ``min_frac`` and the mean central brightness is high / low / middling."""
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
    high-frequency detail an image has. Real 64x64 COCO photos score about 0.05; a VQ reconstruction
    scores lower; blurry samples lower still. It says nothing about whether the detail is *right*."""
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
