"""Attention variants inside the base ``TransformerLM`` — reference solution for ``modules/13_attn/README.md``.

The base model mixes tokens with multi-head self-attention (MHA) and, at inference, must
keep two ``d_model``-wide vectors per token per layer in a KV cache. Every variant here is a
drop-in replacement for ``layer.attn`` that changes what gets cached, and by how much:

  §1  GQA / MQA          share KV heads across query groups (Ainslie 2023; Llama 3)
  §2  MLA                cache a low-rank latent + a decoupled RoPE key (DeepSeek-V2/V3),
                         with the "absorbed" inference path that never materialises K or V
  §3  Sliding window     attend to the last W tokens, rolling KV cache of size W (Mistral, Gemma 2)
  §4  Gated DeltaNet     a linear-recurrent layer with O(1) state: sequential form, chunked
                         parallel form, single-token step (Yang et al. 2024; Qwen3-Next, Kimi Linear)
  §5  Hybrid             3 Gated DeltaNet layers per full-attention layer (Qwen3-Next's ratio)
  §6  Experiments        matched-budget TinyStories runs; cache bytes per token; decode speed

Everything else — embeddings, RMSNorm, SwiGLU, the LM head, the training loop — is the base
model from ``nano_everything.core.modules``: :class:`AttnLM` subclasses ``TransformerLM`` and swaps
``layer.attn``. The base checkpoint loads into the MHA variant unchanged, and into GQA after
:func:`convert_mha_to_gqa`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum, rearrange

from nano_everything.core.modules import Linear, RMSNorm, RotaryPositionalEmbedding, TransformerLM, scaled_dot_product_attention, silu

VARIANTS = ("mha", "gqa", "mla", "swa", "gdn", "hybrid")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


@dataclass
class AttnConfig:
    """What replaces ``layer.attn`` in every block, and its hyper-parameters.

    ``variant`` is one of :data:`VARIANTS`. Per-layer kinds are derived by :meth:`layer_kinds`:
    every variant uses the same kind in every layer except ``hybrid``, whose
    ``hybrid_pattern`` (comma-separated kinds) is tiled over the layers, e.g. the default
    ``"gdn,gdn,gdn,gqa"`` is Qwen3-Next's 3 linear : 1 full-attention ratio.

    * ``num_kv_heads``: KV heads for ``gqa`` (1 = MQA). ``mha`` and ``swa`` always use
      ``num_heads`` KV heads so the sliding-window run isolates the window's effect.
    * ``d_c`` / ``d_rope``: MLA latent rank and decoupled-RoPE dims per head. DeepSeek-V2
      uses d_c = 512 = 4·d_h and d_rope = 64 = d_h/2 at d_h = 128; the defaults keep those
      ratios at d_h = 32.
    * ``window``: sliding-window size W (tokens a query may see, itself included).
    * ``gdn_*``: Gated DeltaNet block: ``k_heads`` / ``v_heads`` (keys are grouped like GQA;
      Qwen3-Next uses 16 / 32), ``head_dim`` d (128 in Qwen3-Next), causal conv width, chunk
      length of the chunked parallel form.
    * ``rope_max_len``: RoPE table length; larger than ``context_length`` so the
      length-extrapolation probe (§6) can run the model at 2-4× its training context.
    """
    variant: str = "mha"
    num_heads: int = 16
    num_kv_heads: int = 4
    d_c: int = 128
    d_rope: int = 16
    window: int = 64
    gdn_k_heads: int = 4
    gdn_v_heads: int = 8
    gdn_head_dim: int = 64
    gdn_conv: int = 4
    gdn_chunk: int = 64
    hybrid_pattern: str = "gdn,gdn,gdn,gqa"
    rope_theta: float = 10000.0
    rope_max_len: int = 8192

    def layer_kinds(self, num_layers: int) -> list[str]:
        if self.variant != "hybrid":
            assert self.variant in VARIANTS, self.variant
            return [self.variant] * num_layers
        pat = [k.strip() for k in self.hybrid_pattern.split(",") if k.strip()]
        return [pat[i % len(pat)] for i in range(num_layers)]

    def kv_heads_for(self, kind: str) -> int:
        return {"mha": self.num_heads, "swa": self.num_heads, "gqa": self.num_kv_heads}.get(kind, self.num_heads)


# --------------------------------------------------------------------------- #
# Caches: what each variant keeps per layer at inference, and how many bytes that is
# --------------------------------------------------------------------------- #


class StaticKVCache:
    """§1 K/V for one layer, pre-allocated to ``max_len`` tokens (the Module 1 static-cache
    idea): ``k, v: (B, H_kv, max_len, d_h)``. ``update(k, v, positions)`` writes the new tokens
    at their positions and returns the filled prefix plus its key positions. ``num_bytes``
    counts only the filled tokens, so it can be compared with the per-token formula."""

    def __init__(self, batch: int, kv_heads: int, max_len: int, d_head: int, device=None, dtype=torch.float32) -> None:
        self.k = torch.zeros(batch, kv_heads, max_len, d_head, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.length = 0

    def update(self, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor):
        """Write the new tokens' K/V at their absolute positions; return everything cached so far.

        Args:
            k, v: ``(B, H_kv, T_new, d_h)`` keys and values of the tokens being processed
                (RoPE already applied to ``k``).
            positions: ``(T_new,)`` absolute positions of those tokens (prefill: ``0..T-1``;
                decode: a single position).
        Returns:
            ``(k_all, v_all, k_pos)``: the filled prefix ``(B, H_kv, length, d_h)`` for K and
            V, and ``k_pos = arange(length)`` so the attention mask can be built by position.
        Steps:
            1. Index-assign ``k`` and ``v`` into ``self.k`` / ``self.v`` along the token axis at ``positions``.
            2. Advance ``self.length`` to ``max(self.length, positions.max() + 1)``.
            3. Return the ``:self.length`` slices of both buffers and ``arange(self.length)``.
        Pitfalls:
            ``num_bytes`` counts only ``:self.length``; a cache that returns the whole
            pre-allocated buffer makes ``test_gqa_kv_cache_bytes_match_formula`` fail.
        """
        self.k[:, :, positions] = k
        self.v[:, :, positions] = v
        self.length = max(self.length, int(positions.max()) + 1)
        kpos = torch.arange(self.length, device=k.device)
        return self.k[:, :, :self.length], self.v[:, :, :self.length], kpos

    def num_bytes(self) -> int:
        return 2 * self.k[:, :, :self.length].numel() * self.k.element_size()


class RollingKVCache:
    """§3 ring buffer of ``window`` slots per layer: ``k, v: (B, H, W, d_h)`` and ``slot_pos: (W,)``
    holding the absolute position stored in each slot (-1 = empty). A token at position ``p``
    lives in slot ``p % W``, so writing the next token overwrites the one that just fell out
    of the window. ``update`` returns the keys to attend over — the buffer's previous
    contents plus the new tokens, each with its position, so a prefill longer than W still
    sees every key it is allowed to — and then writes the new tokens into the ring (only
    the last W can matter later). The attention mask does the rest (empty or too-old slots
    are masked by position). Memory never grows past W tokens."""

    def __init__(self, batch: int, kv_heads: int, window: int, d_head: int, device=None, dtype=torch.float32) -> None:
        self.window = window
        self.k = torch.zeros(batch, kv_heads, window, d_head, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.slot_pos = torch.full((window,), -1, dtype=torch.long, device=device)

    def update(self, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor):
        """Return the keys to attend over, then write the new tokens into the ring.

        Args:
            k, v: ``(B, H, T_new, d_h)`` new keys / values (RoPE applied).
            positions: ``(T_new,)`` their absolute positions.
        Returns:
            ``(k_all, v_all, pos_all)``: the ring's previous contents concatenated with the
            new tokens, ``(B, H, W + T_new, d_h)``, and the matching positions
            ``(W + T_new,)`` with ``-1`` for empty slots. Ordering is arbitrary: the mask
            selects by position.
        Steps:
            1. Concatenate the current ring (``self.k``, ``self.v``, ``self.slot_pos``) with the new ``k``, ``v``, ``positions`` along the token axis; these are the return values.
            2. If more than ``W`` new tokens arrived, keep only the last ``W`` of them for writing (earlier ones can never be seen again).
            3. Compute ``slots = positions % W`` and index-assign the kept ``k``, ``v`` into the ring at those slots; record ``positions`` in ``self.slot_pos[slots]``.
            4. Return the concatenations from step 1.
        Pitfalls:
            Return *before* overwriting: a prefill longer than ``W`` must still attend to
            every key its window allows, which includes tokens that are about to be evicted.
            ``test_rolling_cache_is_bounded_by_window`` requires ``num_bytes`` to stay at
            exactly ``W`` tokens after 20 decode steps.
        """
        W = self.window
        k_all = torch.cat([self.k, k], dim=-2)
        v_all = torch.cat([self.v, v], dim=-2)
        pos_all = torch.cat([self.slot_pos, positions])
        if positions.numel() > W:           # only the last W tokens can ever be seen again
            k, v, positions = k[:, :, -W:], v[:, :, -W:], positions[-W:]
        slots = positions % W
        self.k[:, :, slots] = k
        self.v[:, :, slots] = v
        self.slot_pos[slots] = positions
        return k_all, v_all, pos_all

    def num_bytes(self) -> int:
        n = int((self.slot_pos >= 0).sum())
        return 2 * n * self.k.shape[0] * self.k.shape[1] * self.k.shape[3] * self.k.element_size()


class LatentKVCache:
    """§2 MLA cache: the compressed latent ``c: (B, max_len, d_c)`` and the single shared
    RoPE key ``k_rope: (B, 1, max_len, d_rope)`` — ``d_c + d_rope`` numbers per token
    regardless of the number of heads. K and V are never stored."""

    def __init__(self, batch: int, max_len: int, d_c: int, d_rope: int, device=None, dtype=torch.float32) -> None:
        self.c = torch.zeros(batch, max_len, d_c, device=device, dtype=dtype)
        self.k_rope = torch.zeros(batch, 1, max_len, d_rope, device=device, dtype=dtype)
        self.length = 0

    def update(self, c: torch.Tensor, k_rope: torch.Tensor, positions: torch.Tensor):
        """Write the new tokens' latent and shared RoPE key; return the filled prefix.

        Args:
            c: ``(B, T_new, d_c)`` normalised latents.
            k_rope: ``(B, 1, T_new, d_rope)`` the single rotated key head.
            positions: ``(T_new,)`` absolute positions.
        Returns:
            ``(c_all, k_rope_all, k_pos)`` with shapes ``(B, length, d_c)``,
            ``(B, 1, length, d_rope)`` and ``arange(length)``.
        Steps:
            1. Index-assign ``c`` along axis 1 and ``k_rope`` along axis 2 at ``positions``.
            2. Advance ``self.length`` to ``max(self.length, positions.max() + 1)``.
            3. Return the ``:self.length`` slices and ``arange(self.length)``.
        """
        self.c[:, positions] = c
        self.k_rope[:, :, positions] = k_rope
        self.length = max(self.length, int(positions.max()) + 1)
        kpos = torch.arange(self.length, device=c.device)
        return self.c[:, :self.length], self.k_rope[:, :, :self.length], kpos

    def num_bytes(self) -> int:
        n = self.length
        return (self.c[:, :n].numel() + self.k_rope[:, :, :n].numel()) * self.c.element_size()


class RecurrentState:
    """§4 recurrent state of a Gated DeltaNet layer: the last ``d_conv - 1`` conv inputs
    ``conv_state: (B, d_conv-1, 2·key_dim + value_dim)`` and the matrix state ``S: (B, H_v, d_k, d_v)``.
    Fixed size: it does not depend on how many tokens have been processed."""

    def __init__(self, batch: int, heads: int, headdim: int, d_state: int, conv_channels: int, d_conv: int,
                 device=None, dtype=torch.float32) -> None:
        self.conv_state = torch.zeros(batch, d_conv - 1, conv_channels, device=device, dtype=dtype)
        self.S = torch.zeros(batch, heads, headdim, d_state, device=device, dtype=dtype)

    def num_bytes(self) -> int:
        return (self.conv_state.numel() + self.S.numel()) * self.S.element_size()


class ModelCache:
    """One per-layer cache object per block plus the shared position counter."""

    def __init__(self, layers: list, batch: int) -> None:
        self.layers = layers
        self.batch = batch
        self.pos = 0

    def num_bytes(self) -> int:
        return sum(c.num_bytes() for c in self.layers)


def cache_bytes(cfg: AttnConfig, num_layers: int, d_model: int, tokens: int, batch: int = 1, itemsize: int = 4) -> int:
    """Closed-form inference-cache size of a model after ``tokens`` tokens (per sequence):

      MHA / GQA / MQA : 2 · H_kv · d_h · tokens          per layer   (K and V)
      MLA             : (d_c + d_rope) · tokens          per layer   (latent + shared RoPE key)
      SWA             : 2 · H · d_h · min(tokens, W)     per layer   (ring buffer)
      GDN             : H_v·d·d + (d_conv-1)·(2·H_k·d + H_v·d)  per layer   (independent of tokens)

    multiplied by ``batch · itemsize``. The tests check this against the real cache tensors
    after a cached forward; the handout's table uses it at 256 and 32k tokens.

    Args:
        cfg: the :class:`AttnConfig` (``layer_kinds``, ``kv_heads_for``, ``window``, ``d_c``,
            ``d_rope``, ``gdn_*`` fields).
        num_layers, d_model: model shape; ``d_h = d_model // cfg.num_heads``.
        tokens: context length reached so far.
        batch, itemsize: multiply the per-sequence count by these (fp32 → 4 bytes).
    Returns:
        Total cache bytes (``int``) summed over layers.
    Steps:
        1. Loop over ``cfg.layer_kinds(num_layers)`` and add the per-layer count for each kind using the four formulas above (``cfg.kv_heads_for(kind)`` gives ``H_kv`` for ``mha`` / ``gqa``).
        2. Raise ``ValueError`` on an unknown kind.
        3. Return ``total * batch * itemsize``.
    Pitfalls:
        SWA is bounded by ``min(tokens, W)``; GDN does not depend on ``tokens`` at all.
        ``test_cache_bytes_ordering_at_long_context`` checks the ordering
        MHA > GQA > MLA > SWA > GDN at 32k tokens.
    """
    d_h = d_model // cfg.num_heads
    total = 0
    for kind in cfg.layer_kinds(num_layers):
        if kind in ("mha", "gqa"):
            total += 2 * cfg.kv_heads_for(kind) * d_h * tokens
        elif kind == "swa":
            total += 2 * cfg.num_heads * d_h * min(tokens, cfg.window)
        elif kind == "mla":
            total += (cfg.d_c + cfg.d_rope) * tokens
        elif kind == "gdn":
            d = cfg.gdn_head_dim
            total += cfg.gdn_v_heads * d * d + (cfg.gdn_conv - 1) * (2 * cfg.gdn_k_heads * d + cfg.gdn_v_heads * d)
        else:
            raise ValueError(kind)
    return total * batch * itemsize


# --------------------------------------------------------------------------- #
# §1 + §3  Grouped-query attention (MHA, GQA, MQA) with an optional sliding window
# --------------------------------------------------------------------------- #


def attention_mask(q_pos: torch.Tensor, k_pos: torch.Tensor, window: int | None = None) -> torch.Tensor:
    """``(Tq, Tk)`` bool mask, True = may attend: causal (``k ≤ q``), key slot non-empty
    (``k ≥ 0``), and inside the window (``q - k < W``) when ``window`` is given. With
    ``q_pos = k_pos = arange(T)`` and no window this is exactly ``torch.tril``.

    Args:
        q_pos: ``(Tq,)`` absolute positions of the queries.
        k_pos: ``(Tk,)`` absolute positions of the cached keys; ``-1`` marks an empty slot.
        window: ``W`` for sliding-window attention, or ``None`` for full causal attention.
    Returns:
        ``(Tq, Tk)`` boolean tensor, ``True`` where query ``i`` may attend to key ``j``.
    Steps:
        1. Broadcast ``k_pos[None, :] <= q_pos[:, None]`` (causal) and AND it with ``k_pos[None, :] >= 0`` (slot filled).
        2. If ``window`` is given, AND with ``q_pos[:, None] - k_pos[None, :] < window``.
        3. Return the mask (``True`` = keep; the attention routine masks the ``False`` entries with ``-inf``).
    Pitfalls:
        The window condition is strict (``< W``): a query sees exactly ``W`` keys including
        itself. ``test_attention_mask_matches_tril_and_window`` compares against ``torch.tril``
        and against a hand-built band.
    """
    m = (k_pos[None, :] <= q_pos[:, None]) & (k_pos[None, :] >= 0)
    if window is not None:
        m = m & (q_pos[:, None] - k_pos[None, :] < window)
    return m


class GroupedQueryAttention(nn.Module):
    """Causal self-attention with ``num_kv_heads`` K/V heads shared by ``num_heads`` query heads.

    * ``num_kv_heads == num_heads`` is the base model's MHA: same parameter names
      (``q_proj, k_proj, v_proj, output_proj``) and shapes, so the base checkpoint loads and
      the output is bit-identical to ``modules.MultiHeadSelfAttention``.
    * ``num_kv_heads == 1`` is MQA (Shazeer 2019); Llama 3 uses 8 KV heads for 32-128 query
      heads. ``k_proj, v_proj`` map ``d_model → num_kv_heads · d_h``; at attention time each KV
      head is repeated ``num_heads // num_kv_heads`` times with ``repeat_interleave`` so
      query heads ``g·r … g·r + r-1`` share KV head ``g`` (the layout Llama's
      ``repeat_kv`` and Ainslie's mean-pooling conversion assume).
    * ``window=W`` turns it into sliding-window attention (Mistral: W = 4096): query ``i``
      may see keys ``i-W+1 … i``; with a cache the layer uses :class:`RollingKVCache`.

    ``forward(x, token_positions=None, cache=None)``: positions default to ``arange(T)``;
    with a cache, K/V for the new tokens are written to it and attention runs over the
    cached keys (the mask handles positions, so the cache may be a ring buffer).
    """

    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int | None = None,
                 rope: RotaryPositionalEmbedding | None = None, window: int | None = None,
                 device=None, dtype=None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        assert num_heads % self.num_kv_heads == 0, "query heads must be a multiple of KV heads"
        self.d_head = d_model // num_heads
        self.window = window
        self.rope = rope
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, self.num_kv_heads * self.d_head, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, self.num_kv_heads * self.d_head, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def new_cache(self, batch: int, max_len: int, device=None, dtype=torch.float32):
        if self.window is not None:
            return RollingKVCache(batch, self.num_kv_heads, self.window, self.d_head, device, dtype)
        return StaticKVCache(batch, self.num_kv_heads, max_len, self.d_head, device, dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None, cache=None) -> torch.Tensor:
        """Grouped-query (or MHA / MQA / sliding-window) causal self-attention, optionally through a cache.

        Args:
            x: ``(B, T, d_model)`` activations of the tokens being processed (the whole
                sequence when training; the new tokens when decoding with a cache).
            token_positions: ``(T,)`` absolute positions, default ``arange(T)``.
            cache: ``None``, a :class:`StaticKVCache` or a :class:`RollingKVCache` from
                :meth:`new_cache`; when given, K/V of the new tokens are written to it and
                attention runs over everything it returns.
        Returns:
            ``(B, T, d_model)`` the attention output after ``output_proj``.
        Steps:
            1. Default ``token_positions`` to ``arange(T)``.
            2. Project ``x`` with ``q_proj`` / ``k_proj`` / ``v_proj`` and split heads: ``q → (B, H, T, d_h)``, ``k, v → (B, H_kv, T, d_h)`` (``rearrange("... t (h d) -> ... h t d")``).
            3. Apply ``self.rope`` to ``q`` and ``k`` at ``token_positions`` (before caching).
            4. If ``cache`` is given, ``k, v, k_pos = cache.update(k, v, token_positions)``; otherwise ``k_pos = token_positions``.
            5. ``repeat_interleave`` ``k`` and ``v`` ``H // H_kv`` times along the head axis so query heads ``g·r … g·r+r-1`` share KV head ``g``.
            6. Build ``mask = attention_mask(token_positions, k_pos, self.window)`` and call ``scaled_dot_product_attention(q, k, v, mask)``.
            7. Merge heads back to ``(B, T, d_model)`` and apply ``output_proj``.
        Pitfalls:
            ``repeat_interleave``, not ``repeat`` (the grouping convention Llama's
            ``repeat_kv`` and :func:`convert_mha_to_gqa` assume). With ``H_kv = H`` the output
            must equal ``modules.MultiHeadSelfAttention`` bit for bit
            (``test_gqa_equals_mha_bit_for_bit_when_kv_heads_equal_heads``), so keep the same
            operation order as the base model.
        """
        T = x.shape[-2]
        if token_positions is None:
            token_positions = torch.arange(T, device=x.device)
        q = rearrange(self.q_proj(x), "... t (h d) -> ... h t d", h=self.num_heads)
        k = rearrange(self.k_proj(x), "... t (h d) -> ... h t d", h=self.num_kv_heads)
        v = rearrange(self.v_proj(x), "... t (h d) -> ... h t d", h=self.num_kv_heads)
        if self.rope is not None:
            q = self.rope(q, token_positions=token_positions)
            k = self.rope(k, token_positions=token_positions)
        if cache is None:
            k_pos = token_positions
        else:
            k, v, k_pos = cache.update(k, v, token_positions)
        rep = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(rep, dim=-3)
        v = v.repeat_interleave(rep, dim=-3)
        mask = attention_mask(token_positions, k_pos, self.window)
        out = scaled_dot_product_attention(q, k, v, mask)
        return self.output_proj(rearrange(out, "... h t d -> ... t (h d)"))


def convert_mha_to_gqa(state_dict: dict[str, torch.Tensor], num_heads: int, num_kv_heads: int) -> dict[str, torch.Tensor]:
    """Ainslie et al. (2023) §2.1: turn an MHA checkpoint into a GQA one by *mean-pooling* the
    K and V projection heads of each group (query heads ``g·r … g·r+r-1`` → KV head ``g``).
    Only ``k_proj`` / ``v_proj`` weights change; with ``num_kv_heads == num_heads`` the
    result equals the input. The converted model needs a short "uptraining" to recover
    (Ainslie: 5% of the original pretraining compute); §6 measures it.

    Args:
        state_dict: a base-model (MHA) state dict; K/V weights are ``(H · d_h, d_model)`` and
            their names end in ``attn.k_proj.weight`` / ``attn.v_proj.weight``.
        num_heads, num_kv_heads: ``H`` and the target ``H_kv`` (``H % H_kv == 0``).
    Returns:
        A new state dict with ``k_proj`` / ``v_proj`` of shape ``(H_kv · d_h, d_model)`` and
        every other tensor copied unchanged.
    Steps:
        1. ``rep = H // H_kv``; iterate over the items of ``state_dict``.
        2. For names ending in ``attn.k_proj.weight`` or ``attn.v_proj.weight``: view the weight as ``(H_kv, rep, d_h, d_model)``, take ``mean(dim=1)``, reshape to ``(H_kv · d_h, d_model)``.
        3. Clone every tensor (changed or not) into the output dict and return it.
    Pitfalls:
        Pool *consecutive* heads (the first ``rep`` heads form group 0), which is the
        pairing :class:`GroupedQueryAttention` reproduces with ``repeat_interleave``.
        ``test_convert_mha_to_gqa_mean_pools_groups`` checks one group by hand.
    """
    rep = num_heads // num_kv_heads
    out = {}
    for name, w in state_dict.items():
        if name.endswith(("attn.k_proj.weight", "attn.v_proj.weight")):
            d_model = w.shape[1]
            d_h = d_model // num_heads
            w = w.view(num_kv_heads, rep, d_h, d_model).mean(dim=1).reshape(num_kv_heads * d_h, d_model)
        out[name] = w.clone()
    return out


# --------------------------------------------------------------------------- #
# §2  Multi-head latent attention (DeepSeek-V2 / V3)
# --------------------------------------------------------------------------- #


class MultiHeadLatentAttention(nn.Module):
    """MLA: compress each token's K/V into a ``d_c``-dim latent, keep a decoupled RoPE key.

    Per token ``x`` (DeepSeek-V2 §2.1, V3 §2.1.1; DeepSeek-V2-Lite's variant without query
    compression):

        c      = RMSNorm(W_dkv x)                  (d_c)        ← cached
        k_rope = RoPE(W_kr x)                      (d_rope)     ← cached, ONE head shared by all
        k_h    = [W_uk,h c ; k_rope]               (d_h + d_rope) per head   (never cached)
        v_h    = W_uv,h c                          (d_h)                      (never cached)
        q_h    = [q_nope,h ; RoPE(q_rope,h)]       from W_q x, (d_h + d_rope) per head

    ``W_dkv`` and ``W_kr`` are one ``Linear(d_model, d_c + d_rope)`` (``wdkv``), as in the
    HF ``kv_a_proj_with_mqa``. Attention is softmax(q·k / √(d_h + d_rope)) v, then ``wo``.

    Why RoPE is decoupled: RoPE multiplies k by a position-dependent rotation, so
    ``W_uk`` could not be absorbed into the query if the whole key were rotated. Keeping a
    small rotated part separate makes the rest position-free and absorbable.

    ``forward(..., absorb=False)`` is the *naive* path (materialise k, v from the latent).
    ``absorb=True`` is the inference path: scores ``q_nope,h · (W_uk,h c) = (W_uk,hᵀ q_nope,h) · c``
    so the query is mapped into latent space once (``q_abs: (B,H,T,d_c)``) and dotted with
    the cached latents; the output ``Σ_j p_j W_uv,h c_j = W_uv,h (Σ_j p_j c_j)`` applies
    ``W_uv`` after attending over latents. Per-head K and V never exist, and the cache is
    ``d_c + d_rope`` numbers per token. The two paths agree to float precision
    (``test_mla_absorbed_equals_naive``).
    """

    def __init__(self, d_model: int, num_heads: int, d_c: int, d_rope: int,
                 rope: RotaryPositionalEmbedding, device=None, dtype=None) -> None:
        super().__init__()
        self.num_heads, self.d_c, self.d_rope = num_heads, d_c, d_rope
        self.d_head = d_model // num_heads
        self.rope = rope                                   # a RoPE over d_rope dims
        self.wq = Linear(d_model, num_heads * (self.d_head + d_rope), device=device, dtype=dtype)
        self.wdkv = Linear(d_model, d_c + d_rope, device=device, dtype=dtype)
        self.kv_norm = RMSNorm(d_c, device=device, dtype=dtype)
        self.wuk = Linear(d_c, num_heads * self.d_head, device=device, dtype=dtype)
        self.wuv = Linear(d_c, num_heads * self.d_head, device=device, dtype=dtype)
        self.wo = Linear(num_heads * self.d_head, d_model, device=device, dtype=dtype)
        self.absorb = False      # training default; `generate` switches to the absorbed path

    def new_cache(self, batch: int, max_len: int, device=None, dtype=torch.float32):
        return LatentKVCache(batch, max_len, self.d_c, self.d_rope, device, dtype)

    def _latents(self, x: torch.Tensor, token_positions: torch.Tensor, cache):
        """Project q; compute (and cache) the latent and the shared RoPE key.

        Args:
            x: ``(B, T, d_model)`` activations of the tokens being processed.
            token_positions: ``(T,)`` absolute positions.
            cache: ``None`` or a :class:`LatentKVCache`.
        Returns:
            ``(q_nope, q_rope, c, k_rope, k_pos)``: ``q_nope (B, H, T, d_h)``,
            ``q_rope (B, H, T, d_rope)`` already rotated, ``c (B, S, d_c)`` normalised latents,
            ``k_rope (B, 1, S, d_rope)`` the rotated shared key, ``k_pos (S,)`` key positions,
            where ``S = T`` without a cache and the cached length with one.
        Steps:
            1. ``q = wq(x)`` split into ``H`` heads of ``d_h + d_rope``; split the last axis into ``q_nope`` (``d_h``) and ``q_rope`` (``d_rope``).
            2. Apply ``self.rope`` to ``q_rope`` at ``token_positions``.
            3. ``wdkv(x)`` split into ``c`` (``d_c``) and ``k_rope`` (``d_rope``); ``c = kv_norm(c)``.
            4. Give ``k_rope`` a head axis of size 1 (``unsqueeze(-3)``) and apply ``self.rope`` at ``token_positions``.
            5. With a cache: ``c, k_rope, k_pos = cache.update(c, k_rope, token_positions)``; otherwise ``k_pos = token_positions``.
        Pitfalls:
            Normalise ``c`` *before* caching and never rotate it: ``test_mla_rope_is_decoupled_and_shared``
            moves the same tokens to other positions and requires the cached ``c`` to be unchanged.
        """
        q = rearrange(self.wq(x), "... t (h d) -> ... h t d", h=self.num_heads)
        q_nope, q_rope = q.split([self.d_head, self.d_rope], dim=-1)
        q_rope = self.rope(q_rope, token_positions=token_positions)
        ckv = self.wdkv(x)
        c, k_rope = ckv.split([self.d_c, self.d_rope], dim=-1)
        c = self.kv_norm(c)                                             # (B, T, d_c)
        k_rope = self.rope(k_rope.unsqueeze(-3), token_positions=token_positions)  # (B, 1, T, d_rope)
        if cache is None:
            k_pos = token_positions
        else:
            c, k_rope, k_pos = cache.update(c, k_rope, token_positions)
        return q_nope, q_rope, c, k_rope, k_pos

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None, cache=None,
                absorb: bool | None = None) -> torch.Tensor:
        """MLA forward, either materialising per-head K/V (``absorb=False``) or attending over latents.

        Args:
            x: ``(B, T, d_model)`` activations.
            token_positions: ``(T,)`` absolute positions, default ``arange(T)``.
            cache: ``None`` or a :class:`LatentKVCache`.
            absorb: ``None`` → ``self.absorb`` (training default ``False``; ``generate`` sets ``True``).
        Returns:
            ``(B, T, d_model)`` after ``wo``. Both paths agree to float precision.
        Steps:
            1. Resolve ``absorb``; default ``token_positions``; get ``q_nope, q_rope, c, k_rope, k_pos`` from :meth:`_latents`.
            2. ``mask = attention_mask(token_positions, k_pos)``; ``scale = 1 / sqrt(d_h + d_rope)``.
            3. Naive path: ``k_nope = wuk(c)`` and ``v = wuv(c)`` split into ``H`` heads of ``d_h``; ``k = cat([k_nope, k_rope expanded to H heads], -1)``; ``q = cat([q_nope, q_rope], -1)``; ``out = scaled_dot_product_attention(q, k, v, mask)``.
            4. Absorbed path: view ``wuk.weight`` and ``wuv.weight`` as ``(H, d_h, d_c)``; ``q_abs = einsum(q_nope, W_uk) → (B, H, T, d_c)``.
            5. ``scores = q_abs · c + q_rope · k_rope`` (einsum over the latent / rope axes, result ``(B, H, T, S)``), times ``scale``, ``masked_fill(~mask, -inf)``, softmax over ``S``.
            6. ``o_c = p · c → (B, H, T, d_c)``; ``out = einsum(o_c, W_uv) → (B, H, T, d_h)``.
            7. Merge heads and apply ``wo``.
        Pitfalls:
            Scale by ``sqrt(d_h + d_rope)`` (the full key width), not ``sqrt(d_h)``. The
            absorbed path must equal the naive one to 1e-5 including one-token decode
            through the cache (``test_mla_absorbed_equals_naive``).
        """
        absorb = self.absorb if absorb is None else absorb
        T = x.shape[-2]
        if token_positions is None:
            token_positions = torch.arange(T, device=x.device)
        q_nope, q_rope, c, k_rope, k_pos = self._latents(x, token_positions, cache)
        mask = attention_mask(token_positions, k_pos)
        scale = 1.0 / math.sqrt(self.d_head + self.d_rope)
        if not absorb:
            k_nope = rearrange(self.wuk(c), "... t (h d) -> ... h t d", h=self.num_heads)
            v = rearrange(self.wuv(c), "... t (h d) -> ... h t d", h=self.num_heads)
            k = torch.cat([k_nope, k_rope.expand(*k_nope.shape[:-1], self.d_rope)], dim=-1)
            q = torch.cat([q_nope, q_rope], dim=-1)
            out = scaled_dot_product_attention(q, k, v, mask)
        else:
            w_uk = self.wuk.weight.view(self.num_heads, self.d_head, self.d_c)
            w_uv = self.wuv.weight.view(self.num_heads, self.d_head, self.d_c)
            q_abs = einsum(q_nope, w_uk, "... h t d, h d c -> ... h t c")           # query in latent space
            scores = einsum(q_abs, c, "... h t c, ... s c -> ... h t s")
            scores = scores + einsum(q_rope, k_rope, "... h t r, ... o s r -> ... h t s")
            scores = (scores * scale).masked_fill(~mask, float("-inf"))
            p = torch.softmax(scores, dim=-1)
            o_c = einsum(p, c, "... h t s, ... s c -> ... h t c")                   # attend over latents
            out = einsum(o_c, w_uv, "... h t c, h d c -> ... h t d")                 # then up-project
        return self.wo(rearrange(out, "... h t d -> ... t (h d)"))


# --------------------------------------------------------------------------- #
# §4  Gated DeltaNet (Yang et al. 2024; the linear layer of Qwen3-Next and Kimi Linear)
# --------------------------------------------------------------------------- #


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalise the last axis (``fla``'s ``use_qk_l2norm_in_kernel``): q and k are unit vectors,
    so ``k_t k_tᵀ`` in the delta rule is a projector and ``1 − β_t k_t k_tᵀ`` cannot blow up."""
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def delta_rule_sequential(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_alpha: torch.Tensor,
                          beta: torch.Tensor, initial_state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The gated delta rule, one token at a time (the oracle for the chunked form and the decode step).

    Shapes: ``q, k (B, L, H, d_k)`` (k unit-norm, q unit-norm times ``d_k^-0.5``), ``v (B, L, H, d_v)``,
    ``log_alpha (B, L, H)`` ≤ 0 (log of the gate α_t), ``beta (B, L, H)`` in (0, 1). Per head the
    state ``S ∈ R^{d_k × d_v}`` follows (Gated DeltaNet §3.1 eq. 10, which writes the transposed
    ``d_v × d_k`` state; Schlag et al. 2021 for β, Yang et al. 2024 for α):

        S_t = α_t (I − β_t k_t k_tᵀ) S_{t-1} + β_t k_t v_tᵀ         written as
        u_t = β_t (v_t − α_t S_{t-1}ᵀ k_t)        the *error* between the new value and what the (decayed) state already predicts for k_t
        S_t = α_t S_{t-1} + k_t u_tᵀ              a rank-1 write of that error
        o_t = S_tᵀ q_t                            read-out

    With β_t = 1 and α_t = 1 the write *replaces* the value stored under key k_t (an exact erase +
    insert, unlike linear attention / Mamba-2 whose writes only ever add). O(L) steps of
    O(H·d_k·d_v): exactly one decode step each, and why the state is O(1) in the sequence.

    Args:
        q, k: ``(B, L, H, d_k)``; ``k`` unit-norm, ``q`` unit-norm scaled by ``d_k^-0.5``.
        v: ``(B, L, H, d_v)``.
        log_alpha: ``(B, L, H)`` ≤ 0, the log of the forget gate ``α_t``.
        beta: ``(B, L, H)`` in (0, 1), the write strength.
        initial_state: ``(B, H, d_k, d_v)`` or ``None`` (zeros).
    Returns:
        ``(o, S)``: outputs ``(B, L, H, d_v)`` and the final state ``(B, H, d_k, d_v)``.
    Steps:
        1. Start from ``initial_state.clone()`` or zeros ``(B, H, d_k, d_v)``.
        2. For ``t`` in ``range(L)``: ``o_t, S = delta_rule_step(q[:, t], k[:, t], v[:, t], log_alpha[:, t], beta[:, t], S)``.
        3. Stack the outputs along axis 1 and return them with ``S``.
    Pitfalls:
        Clone the initial state: callers reuse it (``test_delta_chunked_continues_from_initial_state``).
    """
    Bsz, L, H, dk = k.shape
    dv = v.shape[-1]
    S = torch.zeros(Bsz, H, dk, dv, device=k.device, dtype=k.dtype) if initial_state is None else initial_state.clone()
    outs = []
    for t in range(L):
        o_t, S = delta_rule_step(q[:, t], k[:, t], v[:, t], log_alpha[:, t], beta[:, t], S)
        outs.append(o_t)
    return torch.stack(outs, dim=1), S


def delta_rule_step(q_t: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor, log_alpha_t: torch.Tensor,
                    beta_t: torch.Tensor, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One decode step of the recurrence above (eq. 10 of Gated DeltaNet).

    Args:
        q_t, k_t: ``(B, H, d_k)`` for one token (``k_t`` unit-norm, ``q_t`` scaled).
        v_t: ``(B, H, d_v)``.
        log_alpha_t, beta_t: ``(B, H)`` gate (log) and write strength for this token.
        S: ``(B, H, d_k, d_v)`` the state before this token.
    Returns:
        ``(o_t, S_new)``: ``(B, H, d_v)`` and the updated state ``(B, H, d_k, d_v)``.
    Steps:
        1. ``a = exp(log_alpha_t)`` broadcast to ``(B, H, 1)``.
        2. ``pred = a · Sᵀ k_t`` (einsum ``"b h k v, b h k -> b h v"``): what the decayed state predicts for this key.
        3. ``u = beta_t · (v_t − pred)`` the error.
        4. ``S_new = a · S + k_t ⊗ u`` (outer product via einsum ``"b h k, b h v -> b h k v"``).
        5. ``o_t = S_newᵀ q_t`` and return ``(o_t, S_new)``.
    Pitfalls:
        Read out from the *updated* state. ``test_delta_rule_erases_and_replaces`` writes two
        values under the same key with ``β = 1`` and expects only the second to remain.
    """
    a = torch.exp(log_alpha_t)[:, :, None]                                          # (B, H, 1)
    pred = a * einsum(S, k_t, "b h k v, b h k -> b h v")                            # α S^T k: what the state predicts for this key
    u = beta_t[:, :, None] * (v_t - pred)
    S = a[..., None] * S + einsum(k_t, u, "b h k, b h v -> b h k v")
    return einsum(S, q_t, "b h k v, b h k -> b h v"), S


def delta_rule_chunked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_alpha: torch.Tensor, beta: torch.Tensor,
                       chunk: int = 64, initial_state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The chunked parallel form of the gated delta rule (Yang et al. 2024 §3.3 and Appendix A, the "WY representation";
    ``fla.ops.gated_delta_rule.chunk_gated_delta_rule``): same math as :func:`delta_rule_sequential`,
    computed with matmuls over chunks of ``chunk`` tokens plus one small recurrence over chunk boundaries.

    Within a chunk, with ``g_t = Σ_{i≤t} log α_i`` (cumulative decay, reset at the chunk start) and the
    state ``S_0`` entering the chunk, unrolling the recurrence gives

        o_t = e^{g_t} S_0ᵀ q_t + Σ_{j≤t} e^{g_t − g_j} (q_t·k_j) u_j                (attention with a decay mask over the *errors* u)
        S_C = e^{g_C} S_0 + Σ_j e^{g_C − g_j} k_j u_jᵀ

    and the errors themselves satisfy a lower-triangular linear system, because u_t depends on the
    state after the earlier tokens of the same chunk:

        u_t + Σ_{j<t} β_t e^{g_t − g_j} (k_t·k_j) u_j  =  β_t v_t − β_t e^{g_t} S_0ᵀ k_t
        (I + A) u = β⊙V − diag(β e^{g}) K S_0,   A[t, j] = β_t e^{g_t − g_j} (k_t·k_j) for j < t.

    ``U = (I+A)^{-1} (β⊙V)`` and ``W = (I+A)^{-1} diag(β e^g) K`` are what ``fla`` calls the pseudo
    values and pseudo keys. All exponents are of non-positive numbers, so nothing overflows.

    Args:
        q, k: ``(B, L, H, d_k)`` (``k`` unit-norm, ``q`` scaled by ``d_k^-0.5``).
        v: ``(B, L, H, d_v)``.
        log_alpha, beta: ``(B, L, H)``; ``log_alpha ≤ 0``, ``beta ∈ (0, 1)``.
        chunk: ``C``, the chunk length (``fla`` uses 64; ``1`` recovers the sequential form).
        initial_state: ``(B, H, d_k, d_v)`` or ``None``.
    Returns:
        ``(o, S)``: ``(B, L, H, d_v)`` and the final state, equal to :func:`delta_rule_sequential`
        within float tolerance (``test_delta_chunked_equals_sequential`` tries C = 1, 5, 16, 64 on L = 37).
    Steps:
        1. Pad the time axis to a multiple of ``C`` with zeros (so ``β = 0``: no write; ``log α = 0``: no decay), then reshape every tensor to chunks: ``q, k, v → (B, H, n, C, d)``, ``log_alpha, beta → (B, H, n, C)``.
        2. ``g = cumsum(log_alpha, -1)`` per chunk; build the decay matrix ``M[t, j] = exp(g_t − g_j)`` for ``j ≤ t`` by masking the difference with ``-inf`` *before* the ``exp``; ``strict`` is ``M`` with a zero diagonal.
        3. ``A = β[:, None] ⊙ strict ⊙ (K Kᵀ)`` per chunk (``(B, H, n, C, C)``); ``I_plus_A = A + I``.
        4. Solve the unit lower-triangular system once for both right-hand sides: ``rhs = cat([β⊙V, (β e^g)⊙K], -1)``, ``sol = solve_triangular(I_plus_A, rhs, upper=False, unitriangular=True)``; split into ``U`` (first ``d_v`` columns) and ``W``.
        5. ``qk = (Q Kᵀ) ⊙ M`` per chunk; start ``S`` from ``initial_state`` or zeros.
        6. Sweep chunks ``i = 0 … n-1``: ``u = U_i − W_i S``; ``o_i = (Q_i ⊙ e^{g_i}) S + qk_i u``; ``S = e^{g_i[-1]} S + K_iᵀ (e^{g_i[-1] − g_i} ⊙ u)``.
        7. Stack the chunk outputs, reshape to ``(B, L_padded, H, d_v)``, drop the padding and return ``(o[:, :L], S)``.
    Pitfalls:
        Mask before the ``exp``: above the diagonal ``g_t − g_j > 0`` can overflow to ``inf``
        and ``exp'(inf) · 0 = NaN`` poisons the backward pass even though the forward value
        is masked away. Padding must contribute neither writes nor decay, or the final state
        of a length-37 sequence differs from the sequential form.
    """
    Bsz, L, H, dk = k.shape
    dv = v.shape[-1]
    pad = (-L) % chunk
    if pad:
        q, k, v, log_alpha, beta = (F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) for t in (q, k, v, log_alpha, beta))
    q, k, v = (rearrange(t, "b (n c) h d -> b h n c d", c=chunk) for t in (q, k, v))
    log_alpha, beta = (rearrange(t, "b (n c) h -> b h n c", c=chunk) for t in (log_alpha, beta))
    g = torch.cumsum(log_alpha, dim=-1)                                              # (B, H, n, c)
    C = chunk
    causal = torch.tril(torch.ones(C, C, dtype=torch.bool, device=k.device))
    # M[t, j] = e^{g_t - g_j} for j ≤ t. Mask BEFORE the exp: above the diagonal g_t - g_j > 0 can overflow to inf,
    # and exp'(inf) · 0 = NaN would poison the backward pass even though the forward value is masked away.
    decay = torch.exp((g[..., :, None] - g[..., None, :]).masked_fill(~causal, float("-inf")))
    strict = decay.masked_fill(torch.eye(C, dtype=torch.bool, device=k.device), 0.0)
    A = beta[..., :, None] * strict * einsum(k, k, "b h n t d, b h n s d -> b h n t s")
    I_plus_A = A + torch.eye(C, device=k.device, dtype=k.dtype)
    rhs = torch.cat([beta[..., None] * v, (beta * torch.exp(g))[..., None] * k], dim=-1)
    sol = torch.linalg.solve_triangular(I_plus_A, rhs, upper=False, unitriangular=True)
    U, W = sol[..., :dv], sol[..., dv:]                                             # pseudo values, pseudo keys
    qk = einsum(q, k, "b h n t d, b h n s d -> b h n t s") * decay
    S = torch.zeros(Bsz, H, dk, dv, device=k.device, dtype=k.dtype) if initial_state is None else initial_state
    outs = []
    for i in range(q.shape[2]):
        u = U[:, :, i] - W[:, :, i] @ S                                             # errors, given the state entering the chunk
        eg = torch.exp(g[:, :, i])[..., None]                                        # (B, H, c, 1)
        outs.append((q[:, :, i] * eg) @ S + qk[:, :, i] @ u)
        S = torch.exp(g[:, :, i, -1])[..., None, None] * S + k[:, :, i].transpose(-1, -2) @ (torch.exp(g[:, :, i, -1:] - g[:, :, i])[..., None] * u)
    o = rearrange(torch.stack(outs, dim=2), "b h n c d -> b (n c) h d")
    return o[:, :L], S


class GatedDeltaNetLayer(nn.Module):
    """A Gated DeltaNet block (Yang et al. 2024) as Qwen3-Next ships it (``Qwen3NextGatedDeltaNet``),
    a drop-in for ``layer.attn``:

        [q, k, v, z] = in_proj_qkvz(x)            q, k: H_k heads of d; v, z: H_v heads of d (z gates the output)
        [b, a]       = in_proj_ba(x)              H_v each
        q, k, v = silu(causal_conv1d([q, k, v]))  depthwise, width d_conv, one conv over the concatenation
        q, k = l2norm(q), l2norm(k);  k, q repeated H_v / H_k times (grouped keys, like GQA);  q ·= d^-0.5
        β = sigmoid(b);  log α = −exp(A_log) · softplus(a + dt_bias)      (Mamba-2's decay parameterisation)
        o = gated delta rule(q, k, v, log α, β)    chunked in training, recurrent at decode
        o = RMSNorm_per_head(o) ⊙ silu(z);  out = out_proj(o)

    Inference keeps a :class:`RecurrentState`: the last ``d_conv − 1`` conv inputs and ``S (B, H_v, d, d)``;
    a multi-token input with a cache is a prefill (chunked form from the cached state), a single
    token is :func:`delta_rule_step`. Qwen3-Next-80B uses d = 128, H_k = 16, H_v = 32; here d = 64,
    H_k = 4, H_v = 8 so that the layer has about the parameter count of the base model's MHA.
    """

    def __init__(self, d_model: int, k_heads: int = 4, v_heads: int = 8, head_dim: int = 64, d_conv: int = 4,
                 chunk: int = 64, device=None, dtype=None) -> None:
        super().__init__()
        assert v_heads % k_heads == 0
        self.k_heads, self.v_heads, self.head_dim = k_heads, v_heads, head_dim
        self.key_dim, self.value_dim = k_heads * head_dim, v_heads * head_dim
        self.d_conv, self.chunk = d_conv, chunk
        self.conv_channels = 2 * self.key_dim + self.value_dim
        self.in_proj_qkvz = Linear(d_model, 2 * self.key_dim + 2 * self.value_dim, device=device, dtype=dtype)
        self.in_proj_ba = Linear(d_model, 2 * v_heads, device=device, dtype=dtype)
        self.conv_weight = nn.Parameter(torch.empty(self.conv_channels, d_conv, device=device, dtype=dtype))
        self.conv_bias = nn.Parameter(torch.zeros(self.conv_channels, device=device, dtype=dtype))
        nn.init.uniform_(self.conv_weight, -1 / math.sqrt(d_conv), 1 / math.sqrt(d_conv))
        dt = torch.exp(torch.rand(v_heads, device=device) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter((dt + torch.log(-torch.expm1(-dt))).to(dtype or torch.float32))   # inverse softplus
        self.A_log = nn.Parameter(torch.log(torch.empty(v_heads, device=device).uniform_(1, 16)).to(dtype or torch.float32))
        self.norm = RMSNorm(head_dim, device=device, dtype=dtype)
        self.out_proj = Linear(self.value_dim, d_model, device=device, dtype=dtype)

    def new_cache(self, batch: int, max_len: int, device=None, dtype=torch.float32):
        return RecurrentState(batch, self.v_heads, self.head_dim, self.head_dim, self.conv_channels, self.d_conv, device, dtype)

    def _conv(self, qkv: torch.Tensor, cache) -> torch.Tensor:
        """Depthwise causal conv over time. Without a cache: left-pad by d_conv-1. With one:
        prepend the cached d_conv-1 inputs instead (so the first new token sees its real
        past), then remember the last d_conv-1 inputs for next time."""
        if cache is None:
            inp = F.pad(qkv, (0, 0, self.d_conv - 1, 0))
        else:
            inp = torch.cat([cache.conv_state, qkv], dim=1)
            cache.conv_state = inp[:, -(self.d_conv - 1):].detach()
        out = F.conv1d(inp.transpose(1, 2), self.conv_weight[:, None, :], self.conv_bias, groups=self.conv_channels)
        return out.transpose(1, 2)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None, cache=None) -> torch.Tensor:
        """The Gated DeltaNet block: projections, conv, gates, the delta rule, gated norm, output.

        Args:
            x: ``(B, L, d_model)``.
            token_positions: unused (the layer has no positional encoding; kept for the shared
                mixer interface).
            cache: ``None`` (training: chunked form from a zero state), or a
                :class:`RecurrentState`; with a cache ``L > 1`` is a prefill (chunked form from
                ``cache.S``) and ``L == 1`` a decode step (:func:`delta_rule_step`). The cache's
                ``S`` and ``conv_state`` are updated in place.
        Returns:
            ``(B, L, d_model)``.
        Steps:
            1. ``in_proj_qkvz(x)`` split into ``q, k`` (``key_dim`` each) and ``v, z`` (``value_dim`` each).
            2. ``qkv = silu(self._conv(cat([q, k, v], -1), cache))``, then split again.
            3. ``b, a = in_proj_ba(x)`` split in halves; ``beta = sigmoid(b)``; ``log_alpha = −exp(A_log) · softplus(a + dt_bias)``.
            4. View ``q, k`` as ``(B, L, H_k, d)``, ``l2norm`` them, ``repeat_interleave`` ``H_v // H_k`` times along the head axis; scale ``q`` by ``d^-0.5``; view ``v`` as ``(B, L, H_v, d)``.
            5. No cache → ``delta_rule_chunked(q, k, v, log_alpha, beta, self.chunk)``; cache and ``L == 1`` → ``delta_rule_step`` on the ``[:, 0]`` slices with ``cache.S``, storing the new state back; cache and ``L > 1`` → chunked form with ``initial_state=cache.S``, storing the final state back.
            6. ``o = self.norm(o) * silu(z.view(B, L, H_v, d))`` (per-head RMSNorm gated by ``z``).
            7. Reshape to ``(B, L, value_dim)`` and apply ``out_proj``.
        Pitfalls:
            ``_conv`` must run on the concatenated ``[q, k, v]`` so that the cached conv state
            has ``2·key_dim + value_dim`` channels. ``test_gdn_layer_cached_decode_matches_parallel_and_state_is_constant``
            prefills 7 and decodes 13 tokens and requires equality with the parallel forward and
            a byte count that never changes.
        """
        Bsz, L, _ = x.shape
        q, k, v, z = self.in_proj_qkvz(x).split([self.key_dim, self.key_dim, self.value_dim, self.value_dim], dim=-1)
        qkv = silu(self._conv(torch.cat([q, k, v], dim=-1), cache))
        q, k, v = qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        b, a = self.in_proj_ba(x).split([self.v_heads, self.v_heads], dim=-1)
        beta = torch.sigmoid(b)
        log_alpha = -torch.exp(self.A_log.float()) * F.softplus(a + self.dt_bias)      # (B, L, H_v), ≤ 0
        rep = self.v_heads // self.k_heads
        q = l2norm(q.view(Bsz, L, self.k_heads, self.head_dim)).repeat_interleave(rep, dim=2) * self.head_dim ** -0.5
        k = l2norm(k.view(Bsz, L, self.k_heads, self.head_dim)).repeat_interleave(rep, dim=2)
        v = v.view(Bsz, L, self.v_heads, self.head_dim)
        if cache is None:
            o, _ = delta_rule_chunked(q, k, v, log_alpha, beta, self.chunk)
        elif L == 1:
            o_t, cache.S = delta_rule_step(q[:, 0], k[:, 0], v[:, 0], log_alpha[:, 0], beta[:, 0], cache.S)
            o = o_t[:, None]
        else:
            o, cache.S = delta_rule_chunked(q, k, v, log_alpha, beta, self.chunk, initial_state=cache.S)
        o = self.norm(o) * silu(z.view(Bsz, L, self.v_heads, self.head_dim))
        return self.out_proj(o.reshape(Bsz, L, self.value_dim))


# --------------------------------------------------------------------------- #
# §5  The language model: the base TransformerLM with its mixers swapped
# --------------------------------------------------------------------------- #


class AttnLM(TransformerLM):
    """``TransformerLM`` whose ``layers[i].attn`` is the mixer ``cfg.layer_kinds()[i]`` asks for.

    Everything else (embeddings, RMSNorms, SwiGLU FFNs, LM head, pre-norm residual block) is
    the base model; the base checkpoint loads into the ``mha`` variant with
    ``load_state_dict`` and into ``gqa`` after :func:`convert_mha_to_gqa`. ``forward`` is
    re-implemented only to thread per-layer caches: ``forward(ids, caches=ModelCache)`` writes
    the new tokens' K/V (or latents, or recurrent state) into the caches and advances
    ``caches.pos``. Position ids default to ``arange(caches.pos, caches.pos + T)``.
    """

    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int,
                 d_ff: int, cfg: AttnConfig, device=None, dtype=None) -> None:
        super().__init__(vocab_size, context_length, d_model, num_layers, num_heads, d_ff,
                         rope_theta=cfg.rope_theta, device=device, dtype=dtype)
        if cfg.num_heads != num_heads:          # the model's head count wins; keep the config consistent
            cfg = replace(cfg, num_heads=num_heads)
        self.cfg = cfg
        self.kinds = cfg.layer_kinds(num_layers)
        d_h = d_model // num_heads
        rope_len = max(cfg.rope_max_len, context_length)
        rope_h = RotaryPositionalEmbedding(cfg.rope_theta, d_h, rope_len, device=device)
        rope_r = RotaryPositionalEmbedding(cfg.rope_theta, cfg.d_rope, rope_len, device=device)
        for i, kind in enumerate(self.kinds):
            if kind in ("mha", "gqa"):
                mixer = GroupedQueryAttention(d_model, num_heads, cfg.kv_heads_for(kind), rope_h, device=device, dtype=dtype)
            elif kind == "swa":
                mixer = GroupedQueryAttention(d_model, num_heads, num_heads, rope_h, window=cfg.window, device=device, dtype=dtype)
            elif kind == "mla":
                mixer = MultiHeadLatentAttention(d_model, num_heads, cfg.d_c, cfg.d_rope, rope_r, device=device, dtype=dtype)
            elif kind == "gdn":
                mixer = GatedDeltaNetLayer(d_model, cfg.gdn_k_heads, cfg.gdn_v_heads, cfg.gdn_head_dim, cfg.gdn_conv,
                                           cfg.gdn_chunk, device=device, dtype=dtype)
            else:
                raise ValueError(kind)
            self.layers[i].attn = mixer

    def new_caches(self, batch: int, max_len: int, device=None, dtype=torch.float32) -> ModelCache:
        return ModelCache([layer.attn.new_cache(batch, max_len, device, dtype) for layer in self.layers], batch)

    def set_absorb(self, absorb: bool) -> None:
        for layer in self.layers:
            if isinstance(layer.attn, MultiHeadLatentAttention):
                layer.attn.absorb = absorb

    def forward(self, token_ids: torch.Tensor, token_positions: torch.Tensor | None = None,
                caches: ModelCache | None = None) -> torch.Tensor:
        T = token_ids.shape[-1]
        if token_positions is None:
            start = caches.pos if caches is not None else 0
            token_positions = torch.arange(start, start + T, device=token_ids.device)
        x = self.token_embeddings(token_ids)
        for i, layer in enumerate(self.layers):
            cache = caches.layers[i] if caches is not None else None
            x = x + layer.attn(layer.ln1(x), token_positions, cache)
            x = x + layer.ffn(layer.ln2(x))
        if caches is not None:
            caches.pos += T
        return self.lm_head(self.ln_final(x))

    def mixer_params(self) -> int:
        return sum(p.numel() for layer in self.layers for p in layer.attn.parameters())


def build_model(cfg: AttnConfig, vocab_size: int = 10000, context_length: int = 256, d_model: int = 512,
                num_layers: int = 4, num_heads: int = 16, d_ff: int = 1344, device=None) -> AttnLM:
    with torch.device(device or "cpu"):
        return AttnLM(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, cfg)


# --------------------------------------------------------------------------- #
# Generation with the caches (the "simple KV-cache loop" of §6)
# --------------------------------------------------------------------------- #


@torch.no_grad()
def generate(model: AttnLM, ids: torch.Tensor, max_new: int, temperature: float = 0.0, top_p: float = 1.0,
             eos_id: int | None = None, generator: torch.Generator | None = None) -> tuple[torch.Tensor, ModelCache]:
    """Prefill ``ids (B, T0)`` into fresh caches, then decode ``max_new`` tokens one at a time
    through them (MLA on its absorbed path). ``temperature == 0`` is greedy; otherwise
    nucleus sampling with ``top_p``. Returns ``(ids with the new tokens, caches)`` so the
    caller can read ``caches.num_bytes()``. Stops early at ``eos_id`` only for batch 1."""
    model.eval()
    model.set_absorb(True)
    B, T0 = ids.shape
    device = ids.device
    caches = model.new_caches(B, T0 + max_new, device)
    logits = model(ids, caches=caches)[:, -1]
    out = [ids]
    for _ in range(max_new):
        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            probs = torch.softmax(logits / temperature, -1)
            sp, si = probs.sort(descending=True, dim=-1)
            keep = (sp.cumsum(-1) - sp) <= top_p
            keep[..., 0] = True
            sp = sp * keep
            nxt = si.gather(-1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=generator))
        out.append(nxt)
        if eos_id is not None and B == 1 and int(nxt) == eos_id:
            break
        logits = model(nxt, caches=caches)[:, -1]
    model.set_absorb(False)
    return torch.cat(out, dim=1), caches
