"""A Qwen-VL-style vision-language model built on the base ``TransformerLM`` (Module 2 of nano-everything).

Reference solution for ``modules/02_vlm/README.md``. The ideas, in order of the handout:

  §1  ImageProcessor        naive dynamic resolution (``smart_resize``), normalisation, patchify
  §2  VisionTransformer     ViT from the repo's own blocks, bidirectional attention, 2D RoPE
  §3  PatchMerger           2x2 spatial merge + MLP projector into the LM's d_model
  §4  interleaving          <|vision_start|> <|image_pad|>*n <|vision_end|> + text; vocab extension;
                            scatter image embeddings into the pad slots; loss on text only
  §5  M-RoPE                3 position streams (t, h, w) sharing the rotary dims by section;
                            reduces EXACTLY to the LM's 1D RoPE on text-only input
  §6  DeepStack             (Qwen3-VL) inject intermediate ViT features into early LM layers
  §7  training / eval       two-stage recipe, greedy captioning, BLEU against 5 references

Nothing in ``nano_everything/core/modules.py`` is modified. The VLM owns the LM's forward pass
(embedding → blocks → head) so it can swap the rotary embedding and add image features,
exactly as Qwen2-VL subclasses the text model rather than editing it.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from nano_everything.core.modules import (
    Embedding,
    Linear,
    RMSNorm,
    SwiGLU,
    TransformerLM,
    scaled_dot_product_attention,
    softmax,
)

# Normalisation constants (CLIP / Qwen2-VL use the same ones).
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


# --------------------------------------------------------------------------- #
# §1  Image preprocessing
# --------------------------------------------------------------------------- #


def smart_resize(height: int, width: int, factor: int = 28, min_pixels: int = 56 * 56,
                 max_pixels: int = 14 * 14 * 4 * 1280) -> tuple[int, int]:
    """Qwen2-VL's naive dynamic resolution: pick a target (h, w) such that

      * both are multiples of ``factor`` (= patch_size * merge_size, so the merged grid is integral),
      * the aspect ratio is preserved as closely as possible,
      * the pixel count lies in ``[min_pixels, max_pixels]`` (scale down / up uniformly, then re-round).

    Returns ``(h, w)``. Raises ``ValueError`` on an aspect ratio above 200.
    """
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def patchify(pixels: torch.Tensor, patch_size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """``pixels: (3, H, W)`` with H, W multiples of ``patch_size`` →
    ``(patches (gh*gw, 3*p*p), (gh, gw))`` in row-major (raster) order: patch ``i`` covers
    grid cell ``(i // gw, i % gw)``. Each row is the flattened ``(3, p, p)`` sub-image."""
    c, h, w = pixels.shape
    p = patch_size
    assert h % p == 0 and w % p == 0, (h, w, p)
    gh, gw = h // p, w // p
    patches = rearrange(pixels, "c (gh p1) (gw p2) -> (gh gw) (c p1 p2)", p1=p, p2=p)
    return patches, (gh, gw)


def unpatchify(patches: torch.Tensor, grid: tuple[int, int], patch_size: int) -> torch.Tensor:
    """Inverse of :func:`patchify` (used by tests)."""
    gh, gw = grid
    return rearrange(patches, "(gh gw) (c p1 p2) -> c (gh p1) (gw p2)", gh=gh, gw=gw, c=3, p1=patch_size, p2=patch_size)


class ImageProcessor:
    """PIL image → ``(patches, grid)`` ready for the ViT.

    Spec for ``__call__(img)``:
      1. ``smart_resize`` the image to ``(h, w)`` with ``factor = patch_size * merge_size``,
         bounded by ``min_pixels`` / ``max_pixels``; resize with bicubic resampling.
      2. Convert to float ``(3, h, w)`` in [0, 1], normalise with ``IMAGE_MEAN`` / ``IMAGE_STD``.
      3. :func:`patchify` with ``patch_size``.
    ``num_image_tokens(grid)`` = ``(gh // merge) * (gw // merge)``: the LM tokens the image costs.
    """

    def __init__(self, patch_size: int = 14, merge_size: int = 2,
                 min_pixels: int = 56 * 56, max_pixels: int = 448 * 448) -> None:
        self.patch_size, self.merge_size = patch_size, merge_size
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        self.mean = torch.tensor(IMAGE_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGE_STD).view(3, 1, 1)

    def resize(self, img):
        from PIL import Image
        w, h = img.size
        nh, nw = smart_resize(h, w, self.patch_size * self.merge_size, self.min_pixels, self.max_pixels)
        return img.convert("RGB").resize((nw, nh), Image.BICUBIC)

    def to_tensor(self, img) -> torch.Tensor:
        import numpy as np
        arr = torch.from_numpy(np.asarray(img, dtype="uint8").copy())  # (h, w, 3)
        x = arr.permute(2, 0, 1).float() / 255.0
        return (x - self.mean) / self.std

    def __call__(self, img) -> tuple[torch.Tensor, tuple[int, int]]:
        return patchify(self.to_tensor(self.resize(img)), self.patch_size)

    def num_image_tokens(self, grid: tuple[int, int]) -> int:
        gh, gw = grid
        return (gh // self.merge_size) * (gw // self.merge_size)


def normalize_uint8_batch(images_u8: torch.Tensor) -> torch.Tensor:
    """``(B, H, W, 3) uint8`` → normalised ``(B, 3, H, W)`` float (the GPU fast path the trainer uses)."""
    x = images_u8.permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(IMAGE_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGE_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def patchify_batch(pixels: torch.Tensor, patch_size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """``(B, 3, H, W)`` → ``(B, gh*gw, 3*p*p)`` in the same raster order as :func:`patchify`."""
    b, c, h, w = pixels.shape
    p = patch_size
    gh, gw = h // p, w // p
    return rearrange(pixels, "b c (gh p1) (gw p2) -> b (gh gw) (c p1 p2)", p1=p, p2=p), (gh, gw)


# --------------------------------------------------------------------------- #
# §2  Vision transformer with 2D RoPE
# --------------------------------------------------------------------------- #


def rotate_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply a rotary embedding to ``x: (..., N, d)`` using ``cos, sin: (..., N, d/2)`` on
    interleaved pairs ``(x[2k], x[2k+1])`` — the same convention as ``RotaryPositionalEmbedding``
    in modules.py, so tables are interchangeable."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class VisionRotaryEmbedding2D(nn.Module):
    """2D RoPE for image patches (Qwen2-VL).

    ``d_head`` rotary dims = ``d_head/2`` pairs. The first ``d_head/4`` pairs rotate by the
    patch's ROW index, the remaining ``d_head/4`` by its COLUMN index, each with the usual
    frequencies ``inv_freq[k] = theta^(-2k / (d_head/2))`` for ``k < d_head/4``.

    Spec:
      * ``position_ids(grid) -> (N, 2)`` long: ``(row, col)`` of each patch in raster order.
      * ``forward(grid) -> (cos, sin)`` each ``(N, d_head/2)``:
        ``angles = cat([row * inv_freq, col * inv_freq], -1)``.
    Two patches at the same relative offset (Δrow, Δcol) get the same relative rotation
    regardless of absolute location — that is what makes it a *relative* position code.
    """

    def __init__(self, d_head: int, theta: float = 10000.0) -> None:
        super().__init__()
        assert d_head % 4 == 0, "2D RoPE needs d_head divisible by 4"
        self.d_head = d_head
        half_pairs = d_head // 4
        inv_freq = 1.0 / theta ** (torch.arange(0, half_pairs, dtype=torch.float32) * 2 / (d_head // 2))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @staticmethod
    def position_ids(grid: tuple[int, int], device=None) -> torch.Tensor:
        gh, gw = grid
        rows = torch.arange(gh, device=device).repeat_interleave(gw)
        cols = torch.arange(gw, device=device).repeat(gh)
        return torch.stack([rows, cols], dim=-1)

    def forward(self, grid: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        pos = self.position_ids(grid, device=self.inv_freq.device).float()  # (N, 2)
        ang_r = pos[:, 0:1] * self.inv_freq  # (N, d/4)
        ang_c = pos[:, 1:2] * self.inv_freq
        angles = torch.cat([ang_r, ang_c], dim=-1)  # (N, d/2)
        return angles.cos(), angles.sin()


class VisionBlock(nn.Module):
    """Pre-norm ViT block: ``x + attn(ln1(x))``, ``x + ffn(ln2(x))`` with BIDIRECTIONAL
    multi-head attention (no causal mask: every patch sees every patch) and 2D RoPE on q, k.

    Spec for ``forward(x (B, N, d), cos, sin (N, d_head/2))``: project q/k/v with the
    repo's ``Linear``, split heads to ``(B, H, N, d_head)``, rotate q and k, call
    ``scaled_dot_product_attention(q, k, v, mask=None)``, merge heads, ``output_proj``.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, device=None, dtype=None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def attention(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q = rearrange(self.q_proj(x), "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(self.k_proj(x), "b n (h d) -> b h n d", h=self.num_heads)
        v = rearrange(self.v_proj(x), "b n (h d) -> b h n d", h=self.num_heads)
        q = rotate_interleaved(q, cos, sin)
        k = rotate_interleaved(k, cos, sin)
        out = scaled_dot_product_attention(q, k, v, mask=None)
        return self.output_proj(rearrange(out, "b h n d -> b n (h d)"))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln1(x), cos, sin)
        x = x + self.ffn(self.ln2(x))
        return x


class VisionTransformer(nn.Module):
    """ViT encoder: linear patch embedding → ``num_layers`` :class:`VisionBlock`s → final RMSNorm.

    Spec for ``forward(patches (B, N, 3*p*p), grid) -> (final (B, N, d), intermediates)``
    where ``intermediates`` is a list with the (un-normalised) output of each block, so
    §6 DeepStack can tap any layer. No learned absolute position embedding: position
    enters only through 2D RoPE, which is what lets one set of weights serve any
    resolution.
    """

    def __init__(self, patch_size: int = 14, d_model: int = 384, num_layers: int = 6, num_heads: int = 6,
                 d_ff: int = 1024, rope_theta: float = 10000.0, device=None, dtype=None) -> None:
        super().__init__()
        self.patch_size, self.d_model = patch_size, d_model
        self.patch_embed = Linear(3 * patch_size * patch_size, d_model, device=device, dtype=dtype)
        self.rope = VisionRotaryEmbedding2D(d_model // num_heads, rope_theta)
        self.blocks = nn.ModuleList(VisionBlock(d_model, num_heads, d_ff, device=device, dtype=dtype)
                                    for _ in range(num_layers))
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)

    def forward(self, patches: torch.Tensor, grid: tuple[int, int]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.patch_embed(patches)
        cos, sin = self.rope(grid)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        inter = []
        for blk in self.blocks:
            x = blk(x, cos, sin)
            inter.append(x)
        return self.ln_final(x), inter


# --------------------------------------------------------------------------- #
# §3  Patch merger / projector
# --------------------------------------------------------------------------- #


def merge_groups(x: torch.Tensor, grid: tuple[int, int], merge: int = 2) -> torch.Tensor:
    """``x: (B, gh*gw, d)`` in raster order → ``(B, (gh/m)*(gw/m), m*m*d)`` where each output
    row concatenates the ``m x m`` spatially adjacent patches of one merged cell, cells in
    raster order over the merged grid. (The 4 patches inside a cell are ordered row-major.)"""
    gh, gw = grid
    m = merge
    assert gh % m == 0 and gw % m == 0, (grid, m)
    return rearrange(x, "b (gh m1 gw m2) d -> b (gh gw) (m1 m2 d)", gh=gh // m, m1=m, gw=gw // m, m2=m)


class PatchMerger(nn.Module):
    """Qwen2-VL merger: RMSNorm on each patch, concatenate the ``merge x merge`` neighbours,
    MLP ``Linear(m²·d_vit → m²·d_vit) → SiLU → Linear(m²·d_vit → d_model)``.

    ``forward(x (B, N, d_vit), grid) -> (B, N / m², d_model)``.
    """

    def __init__(self, d_vit: int, d_model: int, merge: int = 2, device=None, dtype=None) -> None:
        super().__init__()
        self.merge = merge
        hidden = d_vit * merge * merge
        self.ln = RMSNorm(d_vit, device=device, dtype=dtype)
        self.fc1 = Linear(hidden, hidden, device=device, dtype=dtype)
        self.fc2 = Linear(hidden, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        x = merge_groups(self.ln(x), grid, self.merge)
        return self.fc2(F.silu(self.fc1(x)))


# --------------------------------------------------------------------------- #
# §4  Interleaving images and text
# --------------------------------------------------------------------------- #

SPECIAL_TOKENS = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
IGNORE_INDEX = -100


@dataclass
class VLMConfig:
    base_vocab_size: int              # the text tokenizer's vocab (special ids are appended after it)
    eos_id: int
    patch_size: int = 14
    merge_size: int = 2
    d_vit: int = 384
    vit_layers: int = 6
    vit_heads: int = 6
    vit_d_ff: int = 1024
    deepstack_vit_layers: tuple[int, ...] = ()   # §6: ViT block indices whose features are injected
    deepstack_lm_layers: tuple[int, ...] = ()    # §6: LM layer index after which each is added
    mrope_section: tuple[int, int, int] | None = None  # §5: (t, h, w) pairs; None → (1/4, 3/8, 3/8) of d_head/2

    @property
    def vision_start_id(self) -> int:
        return self.base_vocab_size

    @property
    def image_pad_id(self) -> int:
        return self.base_vocab_size + 1

    @property
    def vision_end_id(self) -> int:
        return self.base_vocab_size + 2

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(SPECIAL_TOKENS)


def extend_vocab(lm: TransformerLM, new_vocab_size: int, init_std: float = 0.02) -> TransformerLM:
    """Grow ``token_embeddings`` and ``lm_head`` to ``new_vocab_size`` rows IN PLACE, copying
    the existing rows and initialising the new ones ~ N(mean of old rows, init_std).
    Text-only logits over the old vocabulary must be unchanged afterwards."""
    old_emb, old_head = lm.token_embeddings.weight.data, lm.lm_head.weight.data
    old_v, d = old_emb.shape
    assert new_vocab_size >= old_v
    dev, dt = old_emb.device, old_emb.dtype
    new_emb = Embedding(new_vocab_size, d, device=dev, dtype=dt)
    new_head = Linear(d, new_vocab_size, device=dev, dtype=dt)
    with torch.no_grad():
        new_emb.weight[:old_v] = old_emb
        new_emb.weight[old_v:] = old_emb.mean(0, keepdim=True) + init_std * torch.randn(new_vocab_size - old_v, d, device=dev, dtype=dt)
        new_head.weight[:old_v] = old_head
        new_head.weight[old_v:] = old_head.mean(0, keepdim=True) + init_std * torch.randn(new_vocab_size - old_v, d, device=dev, dtype=dt)
    lm.token_embeddings = new_emb
    lm.lm_head = new_head
    return lm


def build_caption_example(caption_ids: list[int], num_image_tokens: int, cfg: VLMConfig,
                          prompt_ids: list[int] | None = None) -> tuple[list[int], list[int]]:
    """Return ``(input_ids, labels)`` for one (image, caption) pair:

        <|vision_start|> <|image_pad|> * n <|vision_end|> [prompt] caption <|endoftext|>

    ``labels`` equals ``input_ids`` except that every position of the image prefix (and the
    optional prompt) is ``IGNORE_INDEX``. The loss is next-token: logits at position ``i``
    are scored against ``labels[i+1]`` (see :meth:`VLM.loss`), so the model is trained to
    predict every caption token and the final eos, and nothing else.
    """
    prompt_ids = list(prompt_ids or [])
    prefix = [cfg.vision_start_id] + [cfg.image_pad_id] * num_image_tokens + [cfg.vision_end_id] + prompt_ids
    ids = prefix + list(caption_ids) + [cfg.eos_id]
    labels = [IGNORE_INDEX] * len(prefix) + list(caption_ids) + [cfg.eos_id]
    return ids, labels


def scatter_image_embeds(text_embeds: torch.Tensor, input_ids: torch.Tensor, image_embeds: torch.Tensor,
                         image_pad_id: int) -> torch.Tensor:
    """Replace the embedding at every ``<|image_pad|>`` position with the next image embedding.

    ``text_embeds: (B, T, d)``, ``input_ids: (B, T)``, ``image_embeds: (B, n, d)`` (row ``b``
    holds the ``n`` tokens of sequence ``b``'s image; multi-image sequences would pass
    ``(sum n_i, d)``). The number of pad positions must equal the number of image rows.
    Pure function: returns a new tensor.
    """
    mask = input_ids == image_pad_id
    flat = image_embeds.reshape(-1, image_embeds.shape[-1])
    assert int(mask.sum()) == flat.shape[0], (int(mask.sum()), flat.shape[0])
    return text_embeds.masked_scatter(mask.unsqueeze(-1), flat.to(text_embeds.dtype))


# --------------------------------------------------------------------------- #
# §5  M-RoPE
# --------------------------------------------------------------------------- #


def get_mrope_position_ids(input_ids: torch.Tensor, image_grids: list[tuple[int, int]], cfg: VLMConfig) -> torch.Tensor:
    """Qwen2-VL multimodal position ids for ONE sequence. ``input_ids: (T,)``; ``image_grids``
    lists the MERGED grid ``(mh, mw)`` of each image in order of appearance.

    Returns ``(3, T)`` long — streams (temporal, height, width):
      * a text token at running counter ``c`` gets ``(c, c, c)`` and advances ``c`` by 1;
      * an image's ``mh * mw`` pad tokens get ``t = c``, ``h = c + i // mw``, ``w = c + i % mw``
        (raster order), after which ``c = max(all ids so far) + 1 = c + max(mh, mw)``;
      * ``<|vision_start|>`` / ``<|vision_end|>`` are ordinary text tokens.
    For text-only input the three streams are all ``arange(T)``.
    """
    T = input_ids.shape[0]
    pos = torch.zeros(3, T, dtype=torch.long)
    ids = input_ids.tolist()
    c, i, img = 0, 0, 0
    while i < T:
        if ids[i] == cfg.image_pad_id:
            mh, mw = image_grids[img]
            n = mh * mw
            assert all(t == cfg.image_pad_id for t in ids[i:i + n]), "pad run shorter than the image grid"
            idx = torch.arange(n)
            pos[0, i:i + n] = c
            pos[1, i:i + n] = c + idx // mw
            pos[2, i:i + n] = c + idx % mw
            c += max(mh, mw)
            i += n
            img += 1
        else:
            pos[:, i] = c
            c += 1
            i += 1
    return pos


class MRotaryEmbedding(nn.Module):
    """Multimodal RoPE that shares the LM's rotary tables.

    The LM's ``RotaryPositionalEmbedding`` has ``cos_cached, sin_cached: (max_len, d_head/2)``.
    ``mrope_section = (s_t, s_h, s_w)`` with ``s_t + s_h + s_w = d_head/2`` assigns pair
    indices ``[0, s_t)`` to the temporal stream, ``[s_t, s_t+s_h)`` to height, the rest to width.

    ``forward(position_ids (3, T) or (B, 3, T)) -> (cos, sin)`` of shape ``(T, d/2)`` or
    ``(B, T, d/2)``: look each stream's positions up in the shared tables and take its
    section of columns. When the three streams are identical (text), every column comes
    from the same row of the table, so the result equals the 1D RoPE table exactly.
    The tables carry no head axis: to rotate ``q, k: (B, H, T, d_head)`` in the LM you
    ``unsqueeze(1)`` them to ``(B, 1, T, d_head/2)`` so they broadcast over heads.
    """

    def __init__(self, lm_rope, mrope_section: tuple[int, int, int] | None = None) -> None:
        super().__init__()
        self.rope = lm_rope
        pairs = lm_rope.cos_cached.shape[1]
        if mrope_section is None:
            s_t = pairs // 4
            s_h = (pairs - s_t) // 2
            mrope_section = (s_t, s_h, pairs - s_t - s_h)
        assert sum(mrope_section) == pairs, (mrope_section, pairs)
        self.section = tuple(mrope_section)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos_t, sin_t = self.rope.cos_cached, self.rope.sin_cached
        cos = cos_t[position_ids]  # (3, T, d/2) or (B, 3, T, d/2)
        sin = sin_t[position_ids]
        bounds = torch.tensor(self.section).cumsum(0).tolist()
        starts = [0] + bounds[:-1]
        cos_parts = [cos[..., s, :, a:b] for s, (a, b) in enumerate(zip(starts, bounds))]
        sin_parts = [sin[..., s, :, a:b] for s, (a, b) in enumerate(zip(starts, bounds))]
        return torch.cat(cos_parts, dim=-1), torch.cat(sin_parts, dim=-1)


# --------------------------------------------------------------------------- #
# §4–§6  The VLM
# --------------------------------------------------------------------------- #


class VLM(nn.Module):
    """``lm`` (vocab-extended :class:`TransformerLM`) + ViT + merger(s) + M-RoPE.

    Forward spec (``forward(input_ids (B,T), patches (B,N,3pp) | None, grid | None, position_ids | None)``):
      1. ``x = lm.token_embeddings(input_ids)``.
      2. If an image is given: ``vit_out, inter = vit(patches, grid)``;
         ``img = merger(vit_out, grid)``; ``x = scatter_image_embeds(x, input_ids, img)``.
         §6: ``deep[k] = deepstack_mergers[k](inter[deepstack_vit_layers[k]], grid)``.
      3. ``position_ids`` default: :func:`get_mrope_position_ids` per row (all rows share the
         same merged grid). ``cos, sin = mrope(position_ids)`` → ``(B, T, d/2)``.
      4. For each LM layer ``i``: ``h = ln1(x)``; q/k/v from the layer's own projections,
         heads split, q and k rotated with ``cos, sin`` (unsqueezed over heads); causal
         ``scaled_dot_product_attention``; ``output_proj``; residual; ``x + ffn(ln2(x))``.
         §6: if ``i == deepstack_lm_layers[k]``, add ``deep[k]`` to ``x`` at the image
         positions AFTER the FFN residual of layer ``i`` (i.e. on the block's output, which
         is the input of layer ``i+1``'s ``ln1`` — or of ``ln_final`` for the last layer).
      5. ``lm.lm_head(lm.ln_final(x))`` → ``(B, T, vocab)``.
    The LM's own ``forward`` is never called, but every weight is the LM's.
    """

    def __init__(self, lm: TransformerLM, cfg: VLMConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.lm = lm
        d_model = lm.token_embeddings.weight.shape[1]
        assert lm.token_embeddings.weight.shape[0] == cfg.vocab_size, "call extend_vocab first"
        self.vit = VisionTransformer(cfg.patch_size, cfg.d_vit, cfg.vit_layers, cfg.vit_heads, cfg.vit_d_ff,
                                     device=device, dtype=dtype)
        self.merger = PatchMerger(cfg.d_vit, d_model, cfg.merge_size, device=device, dtype=dtype)
        assert len(cfg.deepstack_vit_layers) == len(cfg.deepstack_lm_layers)
        self.deepstack_mergers = nn.ModuleList(
            PatchMerger(cfg.d_vit, d_model, cfg.merge_size, device=device, dtype=dtype)
            for _ in cfg.deepstack_vit_layers)
        rope = lm.layers[0].attn.rope
        assert rope is not None, "the LM must use RoPE"
        self.mrope = MRotaryEmbedding(rope, cfg.mrope_section)
        self.num_heads = lm.layers[0].attn.num_heads

    # -- images -------------------------------------------------------------- #
    def encode_images(self, patches: torch.Tensor, grid: tuple[int, int]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        out, inter = self.vit(patches, grid)
        img = self.merger(out, grid)
        deep = [m(inter[li], grid) for m, li in zip(self.deepstack_mergers, self.cfg.deepstack_vit_layers)]
        return img, deep

    def merged_grid(self, grid: tuple[int, int]) -> tuple[int, int]:
        return grid[0] // self.cfg.merge_size, grid[1] // self.cfg.merge_size

    def position_ids_for(self, input_ids: torch.Tensor, grid: tuple[int, int] | None) -> torch.Tensor:
        grids = [self.merged_grid(grid)] if grid is not None else []
        return torch.stack([get_mrope_position_ids(row.cpu(), grids, self.cfg) for row in input_ids]).to(input_ids.device)

    # -- one LM block with external rotary tables -------------------------------- #
    def _attention(self, attn, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q = rearrange(attn.q_proj(h), "b t (h d) -> b h t d", h=self.num_heads)
        k = rearrange(attn.k_proj(h), "b t (h d) -> b h t d", h=self.num_heads)
        v = rearrange(attn.v_proj(h), "b t (h d) -> b h t d", h=self.num_heads)
        c, s = cos.unsqueeze(1).to(q.dtype), sin.unsqueeze(1).to(q.dtype)  # (B, 1, T, d/2)
        q, k = rotate_interleaved(q, c, s), rotate_interleaved(k, c, s)
        T = h.shape[1]
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=h.device))
        out = scaled_dot_product_attention(q, k, v, mask)
        return attn.output_proj(rearrange(out, "b h t d -> b t (h d)"))

    def forward(self, input_ids: torch.Tensor, patches: torch.Tensor | None = None,
                grid: tuple[int, int] | None = None, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        lm = self.lm
        x = lm.token_embeddings(input_ids)
        deep: list[torch.Tensor] = []
        img_mask = None
        if patches is not None:
            img, deep = self.encode_images(patches, grid)
            x = scatter_image_embeds(x, input_ids, img, self.cfg.image_pad_id)
            img_mask = input_ids == self.cfg.image_pad_id
        if position_ids is None:
            position_ids = self.position_ids_for(input_ids, grid if patches is not None else None)
        cos, sin = self.mrope(position_ids)  # (B, T, d/2)
        for i, layer in enumerate(lm.layers):
            x = x + self._attention(layer.attn, layer.ln1(x), cos, sin)
            x = x + layer.ffn(layer.ln2(x))
            for k, li in enumerate(self.cfg.deepstack_lm_layers):
                if li == i and deep:
                    x = x.masked_scatter(img_mask.unsqueeze(-1), (x[img_mask] + deep[k].reshape(-1, x.shape[-1]).to(x.dtype)))
        return lm.lm_head(lm.ln_final(x))

    @staticmethod
    def loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Next-token cross-entropy, ``IGNORE_INDEX`` labels excluded: ``logits[:, :-1]`` vs ``labels[:, 1:]``."""
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                               labels[:, 1:].reshape(-1), ignore_index=IGNORE_INDEX)

    # -- generation ------------------------------------------------------------ #
    @torch.no_grad()
    def generate(self, patches: torch.Tensor, grid: tuple[int, int], prompt_ids: list[int] | None = None,
                 max_new_tokens: int = 30, temperature: float = 0.0, top_p: float = 1.0) -> list[list[int]]:
        """Caption a batch of same-grid images. Builds the image prefix, then samples one token
        at a time with a full forward each step (short captions; the §KV-cache engine is the
        fast path). Greedy when ``temperature <= 0``. Rows that emitted eos keep emitting eos;
        the returned lists have eos and everything after it stripped."""
        cfg = self.cfg
        B = patches.shape[0]
        dev = patches.device
        n = self.merged_grid(grid)[0] * self.merged_grid(grid)[1]
        prefix = [cfg.vision_start_id] + [cfg.image_pad_id] * n + [cfg.vision_end_id] + list(prompt_ids or [])
        ids = torch.tensor([prefix] * B, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        pos = self.position_ids_for(ids, grid)  # (B, 3, T0)
        for _ in range(max_new_tokens):
            logits = self(ids, patches, grid, position_ids=pos)[:, -1].float()
            if temperature <= 0:
                nxt = logits.argmax(-1)
            else:
                probs = softmax(logits / temperature, dim=-1)
                if top_p < 1.0:
                    sp, si = probs.sort(dim=-1, descending=True)
                    drop = (sp.cumsum(-1) - sp) >= top_p
                    sp = sp.masked_fill(drop, 0.0)
                    probs = torch.zeros_like(probs).scatter_(-1, si, sp)
                    probs = probs / probs.sum(-1, keepdim=True)
                nxt = torch.multinomial(probs, 1).squeeze(-1)
            nxt = torch.where(done, torch.full_like(nxt, cfg.eos_id), nxt)
            ids = torch.cat([ids, nxt[:, None]], dim=1)
            pos = torch.cat([pos, (pos[:, :, -1] + 1)[:, :, None]], dim=-1)  # text continues all 3 streams
            done |= nxt == cfg.eos_id
            if done.all():
                break
        out = []
        for row in ids[:, len(prefix):].tolist():
            out.append(row[:row.index(cfg.eos_id)] if cfg.eos_id in row else row)
        return out


# --------------------------------------------------------------------------- #
# §7  Evaluation: BLEU against multiple references
# --------------------------------------------------------------------------- #


def _ngrams(tokens: list, n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(hypotheses: list[list], references: list[list[list]], max_n: int = 4) -> dict[str, float]:
    """Corpus-level BLEU-1..max_n with clipped n-gram precision against multiple references
    and the standard brevity penalty (closest reference length). Tokens may be words or ids.
    Returns ``{"bleu1": ..., "bleu4": ..., "precisions": [...], "bp": ...}``.
    """
    match = [0] * max_n
    total = [0] * max_n
    hyp_len = ref_len = 0
    for hyp, refs in zip(hypotheses, references):
        hyp_len += len(hyp)
        ref_len += min((len(r) for r in refs), key=lambda L: (abs(L - len(hyp)), L))
        for n in range(1, max_n + 1):
            h = _ngrams(hyp, n)
            max_ref = Counter()
            for r in refs:
                for g, c in _ngrams(r, n).items():
                    max_ref[g] = max(max_ref[g], c)
            match[n - 1] += sum(min(c, max_ref[g]) for g, c in h.items())
            total[n - 1] += max(0, len(hyp) - n + 1)
    precisions = [(m / t) if t else 0.0 for m, t in zip(match, total)]
    bp = 1.0 if hyp_len > ref_len else (math.exp(1 - ref_len / hyp_len) if hyp_len else 0.0)
    out = {"precisions": precisions, "bp": bp}
    for n in range(1, max_n + 1):
        ps = precisions[:n]
        out[f"bleu{n}"] = bp * math.exp(sum(math.log(p) for p in ps) / n) if all(p > 0 for p in ps) else 0.0
    return out


def simple_word_tokens(text: str) -> list[str]:
    """Lower-case, strip punctuation, split on whitespace (for BLEU over words)."""
    import re
    return re.findall(r"[a-z0-9]+", text.lower())


# --------------------------------------------------------------------------- #
# Convenience: build a VLM around a pretrained TinyStories / OWT checkpoint
# --------------------------------------------------------------------------- #


def build_vlm_from_lm(lm_config: dict, cfg: VLMConfig, lm_checkpoint: str | None = None, device=None) -> VLM:
    """Instantiate ``TransformerLM(**lm_config)``, optionally load a checkpoint (dict with
    ``"model"`` or a raw state dict), extend the vocabulary with the 3 special tokens, and
    wrap in a :class:`VLM`."""
    lm = TransformerLM(**lm_config)
    if lm_checkpoint is not None:
        ck = torch.load(lm_checkpoint, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        lm.load_state_dict(sd)
    extend_vocab(lm, cfg.vocab_size)
    return VLM(lm, cfg).to(device) if device is not None else VLM(lm, cfg)
