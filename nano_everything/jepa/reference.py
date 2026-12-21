"""JEPA world models on BlockWorld — reference solution for ``modules/07_jepa/README.md``.

Everything is built from the base Transformer's blocks (``Linear``, ``RMSNorm``, ``SwiGLU``,
``RotaryPositionalEmbedding``, ``scaled_dot_product_attention`` in ``nano_everything.core.modules``)
plus a bidirectional attention layer, since a ViT must not be causal.

  §1  PixelAutoencoder       the reconstruction baseline JEPA argues against
  §2  I-JEPA                 patchify, multi-block masks, ViT with 2D RoPE, EMA target
                             encoder, narrow predictor with mask tokens, latent smooth-L1
                             loss (as in I-JEPA's released code; the paper writes L2, V-JEPA L1)
  §3  collapse diagnostics   per-dimension variance, RankMe effective rank
  §4  V-JEPA                 tubelets, tube masks, 3D RoPE, same recipe over clips
  §5  action-conditioned WM  predictor(latents, action) -> next latents; rollouts; the
                             normalised-delta loss that escapes the identity trap (a
                             repo-specific loss; the single-step conditioning is a
                             simplification of V-JEPA 2-AC / DINO-WM, see §5b)
  §5b block-causal predictor (optional) V-JEPA 2-AC's layout: per-frame action tokens,
                             block-causal attention over a K-frame latent sequence,
                             teacher-forced + rollout training
  §6  evaluation             token position probe, rollout error vs horizon, temporal-distance
                             cost, CEM planning demo
  §7  WorldModel interface   encode / predict / save / load for the decision track

Checkpoint contract (used by the decision-model tutorial):
    wm = load_world_model()           # data/jepa/ckpt/world_model.pt (see nano_everything/core/paths.py)
    z  = wm.encode(frames_uint8)      # (B, 3, 64, 64) uint8  -> (B, 64, D) float
    z1 = wm.predict(z, actions)       # (B, 64, D), (B,) int   -> (B, 64, D)
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from nano_everything.core.blockworld import CELL, BlockWorld
from nano_everything.core.modules import Linear, RMSNorm, RotaryPositionalEmbedding, SwiGLU, scaled_dot_product_attention
from nano_everything.core.paths import ckpt_path

PATCH = CELL          # 8 px patches == one grid cell, so a patch is "the agent is here or not"
GRID = 64 // PATCH    # 8 x 8 = 64 patches
PATCH_DIM = 3 * PATCH * PATCH  # 192
DEFAULT_CKPT = str(ckpt_path("jepa", "world_model.pt"))   # released world model; data/jepa/ckpt/world_model.pt


# --------------------------------------------------------------------------- #
# Patches
# --------------------------------------------------------------------------- #


def patchify(frames: torch.Tensor, patch: int = PATCH) -> torch.Tensor:
    """``(B, 3, H, W)`` images -> ``(B, N, 3·patch·patch)`` patch vectors in [-1, 1] (handout eq. 1).

    Patch order is row-major over the ``(H/patch, W/patch)`` grid, so patch ``i`` covers grid cell
    ``(i // gw, i % gw)``; inside a patch the layout is ``(channel, row, col)`` flattened. One patch
    is one BlockWorld cell, so a patch vector is a single symbol (background, wall, agent, goal).

    Args:
        frames: ``(B, 3, H, W)`` uint8 in 0..255, or float already scaled to [-1, 1].
        patch: side of a square patch in pixels (8 = one grid cell).
    Returns:
        ``(B, (H/patch)·(W/patch), 3·patch·patch)`` float32 in [-1, 1].
    Steps:
        1. If ``frames.dtype`` is ``uint8``, convert to float and scale with ``x / 127.5 - 1``.
        2. ``rearrange(frames, "b c (gh p) (gw q) -> b (gh gw) (c p q)", p=patch, q=patch)``.
    Pitfalls:
        Grid order is ``(gh gw)`` with the column fastest and the feature order is ``(c p q)``:
        ``test_patchify_roundtrip_and_order`` paints cell (row 1, col 3) and expects patch 11, and
        :func:`unpatchify` must invert this exact layout.
    """
    if frames.dtype == torch.uint8:
        frames = frames.float() / 127.5 - 1.0
    return rearrange(frames, "b c (gh p) (gw q) -> b (gh gw) (c p q)", p=patch, q=patch)


def unpatchify(patches: torch.Tensor, patch: int = PATCH, grid: int = GRID) -> torch.Tensor:
    """Inverse of :func:`patchify`: ``(B, N, 3·patch·patch)`` -> ``(B, 3, H, W)`` floats in [-1, 1].

    Args:
        patches: ``(B, grid·grid, 3·patch·patch)`` patch vectors in :func:`patchify` order.
        patch: patch side in pixels.
        grid: patches per side (``H / patch``).
    Returns:
        ``(B, 3, grid·patch, grid·patch)`` float images (no rescaling back to 0..255).
    Steps:
        1. ``rearrange(patches, "b (gh gw) (c p q) -> b c (gh p) (gw q)", gh=grid, gw=grid, p=patch, q=patch, c=3)``.
    """
    return rearrange(patches, "b (gh gw) (c p q) -> b c (gh p) (gw q)", gh=grid, gw=grid, p=patch, q=patch, c=3)


def grid_positions(grid: int = GRID, device=None) -> torch.Tensor:
    """``(grid*grid, 2)`` long tensor of (row, col) for every patch index."""
    r, c = torch.meshgrid(torch.arange(grid, device=device), torch.arange(grid, device=device), indexing="ij")
    return torch.stack([r.flatten(), c.flatten()], dim=-1)


# --------------------------------------------------------------------------- #
# Multi-axis RoPE and a bidirectional Transformer block
# --------------------------------------------------------------------------- #


class MultiAxisRoPE(nn.Module):
    """RoPE over several position axes (2D for images, 3D for video).

    Spec: split ``d_head`` into ``len(max_lens)`` equal chunks; chunk ``a`` is rotated by the
    assignment's 1D :class:`RotaryPositionalEmbedding` using ``positions[..., a]``. For a
    single axis this is exactly 1D RoPE (test: ``axes=1`` matches the base class). Two
    tokens with equal row distance but different absolute rows get the same q·k
    contribution from the row chunk — relative position, per axis.
    ``forward(x, positions)``: ``x: (..., seq, d_head)``, ``positions: (seq, A)`` long.
    """

    def __init__(self, d_head: int, max_lens: tuple[int, ...], theta: float = 10000.0) -> None:
        super().__init__()
        self.axes = len(max_lens)
        assert d_head % (2 * self.axes) == 0, "d_head must split into even chunks per axis"
        self.chunk = d_head // self.axes
        self.ropes = nn.ModuleList(RotaryPositionalEmbedding(theta, self.chunk, m) for m in max_lens)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Rotate each ``d_head / A`` chunk of ``x`` by the 1D RoPE of its own axis (handout eq. 2).

        Args:
            x: ``(..., S, d_head)`` queries or keys (any leading batch / head dims).
            positions: ``(S, A)`` long, one integer coordinate per axis for each of the ``S`` tokens
                (``(row, col)`` for images, ``(t, row, col)`` for video).
        Returns:
            ``(..., S, d_head)``: the chunks rotated independently and concatenated back in axis order.
        Steps:
            1. For axis ``a`` in ``0..A-1`` slice ``xa = x[..., a*chunk:(a+1)*chunk]``.
            2. Apply ``self.ropes[a](xa, positions[..., a])`` (the base model's ``RotaryPositionalEmbedding``).
            3. ``torch.cat`` the rotated chunks along the last axis.
        Pitfalls:
            Do not rotate the whole head by one flattened position: ``test_multi_axis_rope_reduces_to_1d_and_is_relative``
            requires a single axis to equal the base class exactly and the two-axis ``q·k`` to be invariant
            when both tokens are shifted by the same ``(Δrow, Δcol)``.
        """
        outs = []
        for a, rope in enumerate(self.ropes):
            xa = x[..., a * self.chunk:(a + 1) * self.chunk]
            outs.append(rope(xa, positions[..., a]))
        return torch.cat(outs, dim=-1)


class BiAttention(nn.Module):
    """Multi-head self-attention with multi-axis RoPE. Bidirectional by default
    (``mask=None``); an optional ``(S, S)`` bool mask (True = may attend) is passed straight
    to ``scaled_dot_product_attention`` — §5b uses it for block-causal attention."""

    def __init__(self, d_model: int, num_heads: int, rope: MultiAxisRoPE | None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.output_proj = Linear(d_model, d_model)
        self.rope = rope

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Bidirectional multi-head self-attention with multi-axis RoPE on ``q`` and ``k``.

        Args:
            x: ``(B, S, d_model)`` token activations.
            positions: ``(S, A)`` long RoPE coordinates, or ``None`` to skip the rotation.
            mask: ``(S, S)`` bool, ``True`` where a query may attend to a key; ``None`` = every token sees
                every token (a ViT is not causal). §5b passes :func:`block_causal_mask`.
        Returns:
            ``(B, S, d_model)`` after the output projection.
        Steps:
            1. Project with ``q_proj, k_proj, v_proj`` and split heads: ``"b s (h d) -> b h s d"``.
            2. If ``self.rope`` and ``positions`` are given, ``q, k = self.rope(q, positions), self.rope(k, positions)``.
            3. ``o = scaled_dot_product_attention(q, k, v, mask=mask)`` (the base model's function; ``mask=None`` = no mask).
            4. Merge heads ``"b h s d -> b s (h d)"`` and apply ``output_proj``.
        Pitfalls:
            Never add a causal mask here: ``test_vit_encoder_subset_matches_full_when_all_indices`` permutes the
            visible tokens and expects permuted, otherwise identical, outputs.
        """
        q = rearrange(self.q_proj(x), "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(self.k_proj(x), "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(self.v_proj(x), "b s (h d) -> b h s d", h=self.num_heads)
        if self.rope is not None and positions is not None:
            q, k = self.rope(q, positions), self.rope(k, positions)
        o = scaled_dot_product_attention(q, k, v, mask=mask)
        return self.output_proj(rearrange(o, "b h s d -> b s (h d)"))


class BiBlock(nn.Module):
    """Pre-norm block: ``x + attn(ln1 x)``, ``x + ffn(ln2 x)``; bidirectional unless an
    attention ``mask`` is given (forwarded unchanged to :class:`BiAttention`)."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, rope: MultiAxisRoPE | None) -> None:
        super().__init__()
        self.ln1, self.ln2 = RMSNorm(d_model), RMSNorm(d_model)
        self.attn = BiAttention(d_model, num_heads, rope)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Pre-norm Transformer block: ``x + attn(ln1(x))`` then ``x + ffn(ln2(x))``.

        Args:
            x: ``(B, S, d_model)``.
            positions: ``(S, A)`` long RoPE coordinates or ``None``.
            mask: optional ``(S, S)`` bool attention mask, forwarded unchanged to :class:`BiAttention`.
        Returns:
            ``(B, S, d_model)``.
        Steps:
            1. ``x = x + self.attn(self.ln1(x), positions, mask)``.
            2. ``return x + self.ffn(self.ln2(x))``.
        """
        x = x + self.attn(self.ln1(x), positions, mask)
        return x + self.ffn(self.ln2(x))


# --------------------------------------------------------------------------- #
# §1  Pixel autoencoder baseline
# --------------------------------------------------------------------------- #


class PixelAutoencoder(nn.Module):
    """Reconstruction baseline: ViT encoder over all patches -> per-patch latent -> linear
    decoder back to pixels. Trained with MSE on pixels. Same encoder architecture as
    I-JEPA so the only difference is the objective."""

    def __init__(self, d_model: int = 64, num_layers: int = 2, num_heads: int = 4) -> None:
        super().__init__()
        self.encoder = ViTEncoder(d_model, num_layers, num_heads)
        self.decoder = Linear(d_model, PATCH_DIM)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(patches))

    def loss(self, patches: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(self(patches), patches)


# --------------------------------------------------------------------------- #
# §2  I-JEPA
# --------------------------------------------------------------------------- #


class ViTEncoder(nn.Module):
    """ViT over patch tokens with 2D RoPE (images) or 3D RoPE (video tubelets).

    Spec: ``patch_embed`` (Linear patch_dim -> d_model), ``num_layers`` :class:`BiBlock`
    with a shared :class:`MultiAxisRoPE` of ``len(max_lens)`` axes, final RMSNorm.
    ``forward(patches, idx=None)``: ``patches (B, N, patch_dim)``. With ``idx`` (a 1D long
    tensor of token indices, shared across the batch) only those tokens are embedded and
    attended — that is how the *context* encoder sees only visible patches — and their
    RoPE positions are ``self.positions[idx]`` so geometry is preserved. Returns
    ``(B, len(idx), d_model)``.
    """

    def __init__(self, d_model: int = 128, num_layers: int = 4, num_heads: int = 4, d_ff: int | None = None,
                 patch_dim: int = PATCH_DIM, max_lens: tuple[int, ...] = (GRID, GRID),
                 positions: torch.Tensor | None = None) -> None:
        super().__init__()
        self.d_model = d_model
        self.patch_embed = Linear(patch_dim, d_model)
        d_ff = d_ff or int(8 * d_model / 3 // 64 * 64) or 4 * d_model
        rope = MultiAxisRoPE(d_model // num_heads, max_lens)
        self.layers = nn.ModuleList(BiBlock(d_model, num_heads, d_ff, rope) for _ in range(num_layers))
        self.ln_final = RMSNorm(d_model)
        pos = positions if positions is not None else grid_positions(max_lens[0])
        self.register_buffer("positions", pos, persistent=False)

    def forward(self, patches: torch.Tensor, idx: torch.Tensor | None = None) -> torch.Tensor:
        """Encode all patches, or only the visible subset ``idx``, keeping each token's grid position.

        Args:
            patches: ``(B, N, patch_dim)`` patch vectors from :func:`patchify` or :func:`tubelets`.
            idx: ``(Nc,)`` long indices of the tokens to encode (shared by the batch), or ``None`` for all ``N``.
        Returns:
            ``(B, Nc, d_model)`` (``Nc = N`` when ``idx`` is ``None``) after the final RMSNorm.
        Steps:
            1. ``pos = self.positions``; if ``idx`` is given, ``patches = patches[:, idx]`` and ``pos = pos[idx]``.
            2. ``x = self.patch_embed(patches)``.
            3. Run every block ``x = layer(x, pos)`` (no mask).
            4. Return ``self.ln_final(x)``.
        Pitfalls:
            Hidden patches must not be present at all (no mask token, no zeros): the context encoder runs on a
            shorter sequence whose positions travel with the tokens. ``test_vit_encoder_subset_matches_full_when_all_indices``
            checks ``idx = arange(64)`` against the full forward exactly and a permuted ``idx`` to 1e-5.
        """
        pos = self.positions
        if idx is not None:
            patches, pos = patches[:, idx], pos[idx]
        x = self.patch_embed(patches)
        for layer in self.layers:
            x = layer(x, pos)
        return self.ln_final(x)


@dataclass
class MaskSpec:
    """I-JEPA multi-block masking (Assran et al. 2023, §3).

    ``num_targets`` target blocks, each a rectangle covering a fraction of the image in
    ``target_scale`` with aspect ratio in ``aspect``; one context block with scale in
    ``context_scale`` (aspect 1); target patches are removed from the context. On an 8x8
    grid the defaults give 4 targets of 2x2 to about 3x4 patches and a context of 49 or 64 patches
    minus the targets. The procedure, ``num_targets``, ``aspect`` and ``context_scale`` are
    I-JEPA's; ``target_scale`` is not: the paper uses (0.15, 0.2), which on 64 patches would
    make four blocks of 10-13 patches each, so this grid uses smaller targets. One convention
    differs: I-JEPA applies the aspect ratio as height / width (``h = round(sqrt(keep * a))``),
    :func:`_sample_block` as width / height (handout eq. 3), so blocks here lean wide where
    the paper's lean tall.
    """
    num_targets: int = 4
    target_scale: tuple[float, float] = (0.06, 0.15)
    aspect: tuple[float, float] = (0.75, 1.5)
    context_scale: tuple[float, float] = (0.85, 1.0)
    min_context: int = 8


def _sample_block(rng: np.random.Generator, grid: int, scale: tuple[float, float],
                  aspect: tuple[float, float]) -> np.ndarray:
    """One rectangular block of patch indices (handout eq. 3): area ``s ~ U(scale)·grid²``, aspect
    ``a ~ U(aspect)``, height ``round(sqrt(s / a))``, width ``round(sqrt(s·a))``, both clamped to
    ``[1, grid]``, placed uniformly at random; returns the flattened row-major indices."""
    s = rng.uniform(*scale) * grid * grid
    a = rng.uniform(*aspect)
    h = int(round(math.sqrt(s / a)))
    w = int(round(math.sqrt(s * a)))
    h, w = max(1, min(grid, h)), max(1, min(grid, w))
    top = rng.integers(0, grid - h + 1)
    left = rng.integers(0, grid - w + 1)
    rows, cols = np.meshgrid(np.arange(top, top + h), np.arange(left, left + w), indexing="ij")
    return (rows * grid + cols).ravel()


def sample_masks(rng: np.random.Generator, spec: MaskSpec = MaskSpec(), grid: int = GRID
                 ) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """One I-JEPA multi-block mask pair ``(context_idx, [target_idx, ...])``, shared by the batch (eq. 3).

    Args:
        rng: ``numpy.random.Generator``; all randomness goes through it.
        spec: :class:`MaskSpec` with ``num_targets``, ``target_scale``, ``aspect``, ``context_scale``, ``min_context``.
        grid: patches per side (8).
    Returns:
        ``ctx``: sorted long ``(Nc,)`` with ``Nc >= spec.min_context``; ``targets``: a list of ``num_targets``
        sorted long tensors, each non-empty; no index is in both ``ctx`` and a target.
    Steps:
        1. Draw ``num_targets`` target blocks with ``_sample_block(rng, grid, spec.target_scale, spec.aspect)``.
        2. ``forbidden = np.unique(np.concatenate(targets))``.
        3. Up to 100 times: draw one context block with ``spec.context_scale`` and aspect ``(1.0, 1.0)``, remove ``forbidden`` with ``np.setdiff1d``, stop once at least ``min_context`` patches remain.
        4. Return ``torch.as_tensor(np.sort(·), dtype=torch.long)`` for the context and for every target.
    Pitfalls:
        The context is a sampled *block* minus the targets, not "every patch that is not a target":
        ``test_block_masks_are_disjoint_and_sized`` requires that some draws leave patches in neither set.
        Targets may overlap each other (as in the paper); they must never overlap the context.
    """
    targets = [_sample_block(rng, grid, spec.target_scale, spec.aspect) for _ in range(spec.num_targets)]
    forbidden = np.unique(np.concatenate(targets))
    for _ in range(100):
        ctx = _sample_block(rng, grid, spec.context_scale, (1.0, 1.0))
        ctx = np.setdiff1d(ctx, forbidden)
        if len(ctx) >= spec.min_context:
            break
    return torch.as_tensor(np.sort(ctx), dtype=torch.long), [torch.as_tensor(np.sort(t), dtype=torch.long) for t in targets]


class Predictor(nn.Module):
    """Narrow transformer that predicts target-patch latents from context latents.

    Spec: project context latents ``d_model -> d_pred`` (``self.inp``); append one learned
    ``mask_token`` per target position (plus RoPE at the *target's* position, which is the
    only thing that tells the predictor what to predict); run ``num_layers`` bidirectional
    blocks over [context ; targets]; keep only the *target* slice (the last ``Nt`` tokens),
    apply ``self.ln`` and project ``d_pred -> d_model`` with ``self.out``.
    ``forward(ctx_latents (B, Nc, d_model), ctx_idx (Nc,), tgt_idx (Nt,)) -> (B, Nt, d_model)``.
    With ``num_layers=0`` the output is therefore ``out(ln(mask_token))`` at every target,
    independent of the context — a test pins this down.
    """

    def __init__(self, d_model: int = 128, d_pred: int = 64, num_layers: int = 2, num_heads: int = 4,
                 max_lens: tuple[int, ...] = (GRID, GRID), positions: torch.Tensor | None = None) -> None:
        super().__init__()
        self.inp = Linear(d_model, d_pred)
        self.mask_token = nn.Parameter(torch.zeros(d_pred))
        nn.init.normal_(self.mask_token, std=0.02)
        rope = MultiAxisRoPE(d_pred // num_heads, max_lens)
        self.layers = nn.ModuleList(BiBlock(d_pred, num_heads, 4 * d_pred, rope) for _ in range(num_layers))
        self.ln = RMSNorm(d_pred)
        self.out = Linear(d_pred, d_model)
        pos = positions if positions is not None else grid_positions(max_lens[0])
        self.register_buffer("positions", pos, persistent=False)

    def forward(self, ctx_latents: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
        """Predict the latents at the target positions from the context latents and the targets' positions.

        Args:
            ctx_latents: ``(B, Nc, d_model)`` context-encoder outputs.
            ctx_idx: ``(Nc,)`` long grid indices of those tokens.
            tgt_idx: ``(Nt,)`` long grid indices of the positions to predict.
        Returns:
            ``(B, Nt, d_model)`` predictions, one per target position, in ``tgt_idx`` order.
        Steps:
            1. ``x = self.inp(ctx_latents)`` (``d_model -> d_pred``).
            2. ``masks = self.mask_token.expand(B, Nt, -1)``; ``x = cat([x, masks], dim=1)`` (context first, targets last).
            3. ``pos = cat([self.positions[ctx_idx], self.positions[tgt_idx]])`` so each mask token is rotated at its target's cell.
            4. Run the blocks ``x = layer(x, pos)``.
            5. Keep the target slice ``x[:, Nc:]``, apply ``self.ln``, then ``self.out`` (``d_pred -> d_model``).
        Pitfalls:
            Keep the *last* ``Nt`` tokens, not the first: ``test_predictor_with_no_layers_returns_mask_token_at_target_slice``
            builds a zero-layer predictor and expects exactly ``out(ln(mask_token))`` at every target. The target's
            position is the only thing that distinguishes targets; ``test_predictor_output_depends_on_target_position``
            fails if it is missing.
        """
        b = ctx_latents.shape[0]
        x = self.inp(ctx_latents)
        masks = self.mask_token.expand(b, len(tgt_idx), -1)
        x = torch.cat([x, masks], dim=1)
        pos = torch.cat([self.positions[ctx_idx], self.positions[tgt_idx]], dim=0)
        for layer in self.layers:
            x = layer(x, pos)
        return self.out(self.ln(x[:, len(ctx_idx):]))


def ema_momentum(step: int, total_steps: int, start: float = 0.996, end: float = 1.0) -> float:
    """I-JEPA's linear EMA momentum schedule (handout eq. 5): ``start`` at step 0, ``end`` at the last step.

    Args:
        step: current optimizer step, ``0 <= step < total_steps``.
        total_steps: length of training; the schedule reaches ``end`` exactly at ``total_steps - 1``.
        start, end: momentum at the first and the last step (0.996 and 1.0 in the paper and here).
    Returns:
        A Python float ``m`` with ``start <= m <= end``.
    Steps:
        1. If ``total_steps <= 1`` return ``start``.
        2. ``t = clamp(step / (total_steps - 1), 0, 1)``.
        3. Return ``start + (end - start) * t``.
    Pitfalls:
        Divide by ``total_steps - 1``, not ``total_steps``: ``test_ema_schedule_and_update`` asserts
        ``ema_momentum(99, 100) == 1.0``.
    """
    if total_steps <= 1:
        return start
    t = min(max(step / (total_steps - 1), 0.0), 1.0)
    return start + (end - start) * t


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, m: float) -> None:
    """In-place EMA of parameters: ``θ_target ← m·θ_target + (1 - m)·θ_online`` (handout eq. 5).

    Args:
        target: the EMA module (the target encoder); modified in place, never through autograd.
        online: the module being trained (the context encoder); same architecture and parameter order.
        m: momentum in [0, 1]; ``m = 1`` freezes the target.
    Returns:
        ``None``; ``target``'s parameters are updated.
    Steps:
        1. ``zip(target.parameters(), online.parameters())`` (same order because the target is a ``deepcopy``).
        2. For each pair ``pt.mul_(m).add_(po.detach(), alpha=1 - m)``.
    Pitfalls:
        Buffers are left alone (the only ones are the non-persistent RoPE tables, identical in both
        encoders). The function is decorated ``@torch.no_grad()``; keep it so, or the update builds a graph.
    """
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.mul_(m).add_(po.detach(), alpha=1.0 - m)


class IJEPA(nn.Module):
    """Context encoder (trained), target encoder (EMA copy, frozen), predictor (trained).

    The constructor deep-copies the context encoder into the target encoder and turns off its
    ``requires_grad``; ``loss`` is the I-JEPA objective, ``ema_step`` moves the target encoder, and
    ``representation(frames)`` encodes full frames with the target encoder (what downstream code uses).
    """

    def __init__(self, d_model: int = 128, num_layers: int = 4, num_heads: int = 4,
                 d_pred: int = 64, pred_layers: int = 2) -> None:
        super().__init__()
        self.context_encoder = ViTEncoder(d_model, num_layers, num_heads)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = Predictor(d_model, d_pred, pred_layers, num_heads)

    def loss(self, patches: torch.Tensor, ctx_idx: torch.Tensor, tgt_list: list[torch.Tensor],
             use_stopgrad: bool = True) -> torch.Tensor:
        """The I-JEPA objective (handout eq. 4): predict layer-normed target-encoder latents at the target positions.

        Args:
            patches: ``(B, N, patch_dim)`` the whole image as patch vectors.
            ctx_idx: ``(Nc,)`` long visible-patch indices.
            tgt_list: list of ``M`` target blocks, each ``(Nt_m,)`` long.
            use_stopgrad: ``True`` = targets from the EMA target encoder under ``no_grad`` (the method);
                ``False`` = targets from the context encoder *with* gradients (the §3 collapse ablation).
        Returns:
            Scalar loss: the mean over blocks of ``smooth_l1(pred_m, h[:, tgt_m])``.
        Steps:
            1. Targets: if ``use_stopgrad``, ``with torch.no_grad(): h = self.target_encoder(patches)``; else ``h = self.context_encoder(patches)``.
            2. ``h = F.layer_norm(h, (D,))`` per token, no affine parameters (I-JEPA's target normalisation).
            3. ``zc = self.context_encoder(patches, ctx_idx)`` (visible patches only).
            4. For every block ``t`` in ``tgt_list``: ``F.smooth_l1_loss(self.predictor(zc, ctx_idx, t), h[:, t])``.
            5. Return ``torch.stack(losses).mean()``.
        Pitfalls:
            The stop-gradient must be a real ``no_grad``, not just frozen parameters:
            ``test_ijepa_loss_normalizes_targets_and_stops_their_gradient`` makes the target parameters trainable
            and still expects them to receive no gradient; it also scales the target encoder's ``ln_final.weight``
            by 3 and expects the loss unchanged (step 2). The I-JEPA paper writes this loss as L2 but its released
            ``src/train.py`` uses ``F.smooth_l1_loss``, as here; V-JEPA uses L1, and either also trains on BlockWorld.
        """
        if use_stopgrad:
            with torch.no_grad():
                h = self.target_encoder(patches)
        else:  # §3 ablation: targets from the online encoder with gradients -> collapse
            h = self.context_encoder(patches)
        h = F.layer_norm(h, (h.shape[-1],))
        zc = self.context_encoder(patches, ctx_idx)
        losses = [F.smooth_l1_loss(self.predictor(zc, ctx_idx, t), h[:, t]) for t in tgt_list]
        return torch.stack(losses).mean()

    def ema_step(self, m: float) -> None:
        """Move the target encoder toward the context encoder with momentum ``m``.

        Args:
            m: momentum from :func:`ema_momentum`.
        Returns:
            ``None``.
        Steps:
            1. ``ema_update(self.target_encoder, self.context_encoder, m)``.
        """
        ema_update(self.target_encoder, self.context_encoder, m)

    @torch.no_grad()
    def representation(self, frames: torch.Tensor) -> torch.Tensor:
        """``(B, 3, 64, 64)`` frames -> ``(B, 64, d_model)`` latents from the target encoder (all patches)."""
        return self.target_encoder(patchify(frames))


# --------------------------------------------------------------------------- #
# §3  Collapse diagnostics
# --------------------------------------------------------------------------- #


@torch.no_grad()
def per_dim_variance(z: torch.Tensor) -> torch.Tensor:
    """Variance of each latent dimension over every other axis (VICReg's variance diagnostic).

    Args:
        z: ``(..., D)`` latents; all leading axes are flattened into samples.
    Returns:
        ``(D,)`` biased (``unbiased=False``) variances; collapse to a constant drives every entry to ~0.
    Steps:
        1. ``x = z.reshape(-1, D)``.
        2. Return ``x.var(dim=0, unbiased=False)``.
    """
    return z.reshape(-1, z.shape[-1]).var(dim=0, unbiased=False)


@torch.no_grad()
def effective_rank(z: torch.Tensor, eps: float = 1e-7) -> float:
    """RankMe (Garrido et al. 2023; handout eq. 6): the exponential of the entropy of the normalised singular values.

    Args:
        z: ``(..., D)`` latents, flattened to an ``(N, D)`` matrix; **not centred**.
        eps: added to the normalised spectrum before the log so ``0·log 0`` is never formed.
    Returns:
        A Python float in ``[1, min(N, D)]``: 1 for a representation collapsed to one point.
    Steps:
        1. ``x = z.reshape(-1, D).float()``; ``s = torch.linalg.svdvals(x)``.
        2. ``p = s / (s.sum() + eps) + eps``.
        3. Return ``float(exp(-(p * log p).sum()))``.
    Pitfalls:
        Do not centre the columns: ``torch.ones(50, 8)`` must read as rank 1 (centring turns it into numerical
        noise that looks full-rank). ``test_without_stopgrad_the_latents_collapse`` also expects ``randn(500, 8)``
        to read above 7.5.
    """
    x = z.reshape(-1, z.shape[-1]).float()
    s = torch.linalg.svdvals(x)
    p = s / (s.sum() + eps) + eps
    return float(torch.exp(-(p * p.log()).sum()))


# --------------------------------------------------------------------------- #
# §4  V-JEPA
# --------------------------------------------------------------------------- #


def tubelets(clips: torch.Tensor, t_patch: int = 2, patch: int = PATCH) -> torch.Tensor:
    """Spatio-temporal patches for V-JEPA: ``(B, T, 3, H, W)`` clips -> ``(B, (T/t_patch)·(H/p)·(W/p), t_patch·3·p·p)``.

    Args:
        clips: ``(B, T, 3, H, W)`` uint8 or float frames, ``T`` divisible by ``t_patch``.
        t_patch: frames per tubelet (2 here, as in V-JEPA).
        patch: spatial patch side in pixels.
    Returns:
        ``(B, N_t·grid·grid, t_patch·3·patch·patch)`` floats in [-1, 1]; token order is ``(time, row, col)``
        row-major, matching :func:`video_positions`.
    Steps:
        1. If ``uint8``, scale to [-1, 1] with ``x / 127.5 - 1``.
        2. ``rearrange(clips, "b (gt s) c (gh p) (gw q) -> b (gt gh gw) (s c p q)", s=t_patch, p=patch, q=patch)``.
    Pitfalls:
        ``test_vjepa_tubelets_and_forward`` expects ``(16, 128, 384)`` for 4 frames with ``t_patch=2`` and
        token 64 at position ``(1, 0, 0)``: time is the slowest axis.
    """
    if clips.dtype == torch.uint8:
        clips = clips.float() / 127.5 - 1.0
    return rearrange(clips, "b (gt s) c (gh p) (gw q) -> b (gt gh gw) (s c p q)", s=t_patch, p=patch, q=patch)


def video_positions(num_t: int, grid: int = GRID) -> torch.Tensor:
    """``(num_t*grid*grid, 3)`` of (t, row, col) matching :func:`tubelets` order."""
    t, r, c = torch.meshgrid(torch.arange(num_t), torch.arange(grid), torch.arange(grid), indexing="ij")
    return torch.stack([t.flatten(), r.flatten(), c.flatten()], dim=-1)


def sample_tube_masks(rng: np.random.Generator, num_t: int, spec: MaskSpec = MaskSpec(), grid: int = GRID
                      ) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """V-JEPA tube masks (handout eq. 7): one spatial mask, extended through every time step.

    Args:
        rng: ``numpy.random.Generator``.
        num_t: number of tubelet time steps ``N_t``.
        spec: :class:`MaskSpec` for the spatial draw.
        grid: patches per side.
    Returns:
        ``(ctx, targets)`` as in :func:`sample_masks` but with indices in ``0 .. num_t·grid·grid - 1``:
        every spatial index ``i`` appears as ``i + t·grid·grid`` for all ``t``.
    Steps:
        1. ``ctx, tgts = sample_masks(rng, spec, grid)`` once.
        2. ``offs = arange(num_t) * grid * grid``.
        3. Extend every index tensor: ``(idx[None, :] + offs[:, None]).reshape(-1)``.
    Pitfalls:
        A fresh spatial mask per frame fails ``test_vjepa_tube_masks_extend_the_spatial_mask_through_time``:
        the visible cells at ``t = 1`` must be exactly the visible cells at ``t = 0`` shifted by 64, so the
        predictor cannot copy a hidden patch from the neighbouring frame.
    """
    ctx, tgts = sample_masks(rng, spec, grid)
    offs = torch.arange(num_t) * grid * grid
    extend = lambda idx: (idx[None, :] + offs[:, None]).reshape(-1)  # noqa: E731
    return extend(ctx), [extend(t) for t in tgts]


class VJEPA(IJEPA):
    """I-JEPA over tubelet tokens with 3D RoPE. ``num_frames`` must divide by ``t_patch``."""

    def __init__(self, num_frames: int = 4, t_patch: int = 2, d_model: int = 128, num_layers: int = 4,
                 num_heads: int = 4, d_pred: int = 64, pred_layers: int = 2) -> None:
        nn.Module.__init__(self)
        self.t_patch = t_patch
        num_t = num_frames // t_patch
        pos = video_positions(num_t)
        max_lens = (num_t, GRID, GRID)
        # d_head must split into 3 even chunks: 128/4 = 32 -> pad heads to make 48? Use 6 heads of 24? Keep
        # d_model 144 / 6 heads = 24 = 3 * 8 when defaults are used.
        if (d_model // num_heads) % 6 != 0:
            d_model, num_heads = 144, 6
        self.context_encoder = ViTEncoder(d_model, num_layers, num_heads, patch_dim=t_patch * PATCH_DIM,
                                          max_lens=max_lens, positions=pos)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        d_pred = d_pred if (d_pred // num_heads) % 6 == 0 else 72
        self.predictor = Predictor(d_model, d_pred, pred_layers, num_heads, max_lens=max_lens, positions=pos)
        self.num_t = num_t

    @torch.no_grad()
    def representation(self, clips: torch.Tensor) -> torch.Tensor:
        """``(B, T, 3, 64, 64)`` clips -> ``(B, N_t·64, d_model)`` tubelet latents from the target encoder."""
        return self.target_encoder(tubelets(clips, self.t_patch))


# --------------------------------------------------------------------------- #
# §5  Action-conditioned world model
# --------------------------------------------------------------------------- #


class ActionPredictor(nn.Module):
    """Single-step action-conditioned latent dynamics: ``(z_t (B, N, D), a_t (B,)) -> ẑ_{t+1}``.

    SIMPLIFIED relative to the real systems. V-JEPA 2-AC's predictor runs over a *sequence*
    of frames with one action token and one proprioception token per frame and
    block-causal attention (a frame's tokens see every token of that frame and of earlier
    frames, nothing later), trained with a teacher-forced loss plus a multi-step rollout
    loss; DINO-WM instead concatenates the action (and proprio) embedding to every patch
    feature and runs a frame-causal ViT over a short history. Here the predictor sees one
    frame and one action and the "history" is whatever is in ``z_t``. The faithful layout is
    the optional :class:`BlockCausalPredictor` (§5b).

    Spec: embed the action into one extra token (``Embedding(num_actions, D)``), prepend it
    to the frame's patch latents, run ``num_layers`` bidirectional blocks with 2D RoPE on
    the patch tokens (the action token gets an unused fixed position, (8, 8)), drop the
    action token, add a residual connection from ``z_t`` (most of the frame does not
    change), final RMSNorm. Trained against the frozen target encoder's ``z_{t+1}`` with
    :func:`normalized_delta_loss`. ``rollout(z0, actions (B, H)) -> (B, H, N, D)`` feeds its
    own predictions back.
    """

    def __init__(self, d_model: int = 128, num_layers: int = 3, num_heads: int = 4,
                 num_actions: int = BlockWorld.NUM_ACTIONS) -> None:
        super().__init__()
        self.action_embed = nn.Embedding(num_actions, d_model)
        rope = MultiAxisRoPE(d_model // num_heads, (GRID + 1, GRID + 1))
        self.layers = nn.ModuleList(BiBlock(d_model, num_heads, 4 * d_model, rope) for _ in range(num_layers))
        self.ln = RMSNorm(d_model)
        pos = torch.cat([torch.tensor([[GRID, GRID]]), grid_positions()], dim=0)  # action token at (8, 8)
        self.register_buffer("positions", pos, persistent=False)

    def forward(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """One step of latent dynamics (handout eq. 8): ``ẑ_{t+1} = RMSNorm(z_t + Blocks([e(a_t); z_t])[1:])``.

        Args:
            z: ``(B, N, D)`` current latents (``N = 64`` patch tokens).
            actions: ``(B,)`` long in ``0..num_actions-1``.
        Returns:
            ``(B, N, D)`` predicted next latents.
        Steps:
            1. ``a = self.action_embed(actions)[:, None]`` -> ``(B, 1, D)``.
            2. ``x = cat([a, z], dim=1)`` -> ``(B, N + 1, D)``; the action token comes first.
            3. Run the blocks with ``self.positions`` (action token at ``(8, 8)``, patches at their cells, no mask).
            4. Drop the action token and add the residual: ``return self.ln(x[:, 1:] + z)``.
        Pitfalls:
            ``test_dynamics_forward_and_rollout_shapes`` requires different actions to give different outputs,
            so the action token must take part in attention.
        """
        a = self.action_embed(actions)[:, None]
        x = torch.cat([a, z], dim=1)
        for layer in self.layers:
            x = layer(x, self.positions)
        return self.ln(x[:, 1:] + z)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Free-running rollout: feed each prediction back as the next step's input.

        Args:
            z0: ``(B, N, D)`` latents of the first frame.
            actions: ``(B, H)`` long action sequence.
        Returns:
            ``(B, H, N, D)`` with ``out[:, t] = self(out[:, t-1], actions[:, t])``, where ``out[:, -1]`` means ``z0`` at ``t = 0``.
        Steps:
            1. ``z = z0``; for ``t`` in ``range(H)``: ``z = self(z, actions[:, t])`` and append it.
            2. Return ``torch.stack(outs, dim=1)``.
        Pitfalls:
            Step ``t`` conditions on the *prediction* at ``t - 1``, never on ``z0`` again:
            ``test_dynamics_rollout_feeds_predictions_back`` checks ``roll[:, 1] == self(roll[:, 0], a[:, 1])``.
        """
        z, outs = z0, []
        for t in range(actions.shape[1]):
            z = self(z, actions[:, t])
            outs.append(z)
        return torch.stack(outs, dim=1)


def normalized_delta_loss(pred: torch.Tensor, target: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """Dynamics loss (handout eq. 9): squared error on the next latent divided by the mean squared *change*.

    REPO-SPECIFIC: this normaliser is not from any of the papers. V-JEPA 2-AC trains its
    predictor with plain L1 (teacher-forced + rollout), DINO-WM with plain MSE; both work
    there because real video changes a lot between frames. BlockWorld changes ~2 % of
    tokens per step, so plain MSE or smooth-L1 on all 64 tokens is minimised almost perfectly
    by the identity and the predictor stalls there with a one-step position accuracy equal to
    the no-op rate (§5 Notice). Normalising by ``||z_{t+1} - z_t||²`` makes the loss O(1)
    exactly on what moves.

    Args:
        pred: ``(B, T, D)`` predicted ``ẑ_{t+1}``.
        target: ``(B, T, D)`` true ``z_{t+1}`` (frozen target-encoder latents).
        prev: ``(B, T, D)`` the input ``z_t``.
    Returns:
        Scalar ``mean_{b,t} Σ_d (pred - target)² / max(mean_{b,t} Σ_d (target - prev)², 1e-6)``:
        predicting "nothing changes" (``pred = prev``) scores exactly 1, a perfect prediction 0, and
        the value does not depend on the latent scale.
    Steps:
        1. ``num = ((pred - target) ** 2).sum(-1).mean()`` (sum over features, mean over batch and tokens).
        2. ``den = ((target - prev) ** 2).sum(-1).mean().clamp_min(1e-6)``.
        3. Return ``num / den``.
    Pitfalls:
        Sum over the feature axis before the mean and use the same reduction in numerator and
        denominator: ``test_normalized_delta_loss_is_O1_on_identity`` checks 1.0, 0.0, 0.25 and scale invariance.
    """
    return ((pred - target) ** 2).sum(-1).mean() / ((target - prev) ** 2).sum(-1).mean().clamp_min(1e-6)


# --------------------------------------------------------------------------- #
# §5b  (optional) Block-causal action-conditioned predictor (V-JEPA 2-AC layout)
# --------------------------------------------------------------------------- #


def block_causal_mask(num_frames: int, tokens_per_frame: int, device=None) -> torch.Tensor:
    """Block-causal attention mask (handout eq. 10): full attention inside a frame, causal across frames.

    V-JEPA 2-AC's predictor mask: query token ``i`` may attend to key token ``j`` iff
    ``frame(j) <= frame(i)`` with ``frame(i) = i // tokens_per_frame``.

    Args:
        num_frames: ``K`` frames in the sequence.
        tokens_per_frame: tokens per frame (``N + 1``: the action token plus ``N`` patches).
        device: where to build the mask.
    Returns:
        ``(L, L)`` bool with ``L = K·tokens_per_frame``; ``True`` = may attend.
    Steps:
        1. ``f = arange(L, device=device) // tokens_per_frame`` (the frame index of every token).
        2. Return ``f[None, :] <= f[:, None]``.
    Pitfalls:
        A token-level causal mask (``j <= i``) fails ``test_block_causal_mask_limits_attention_to_past_frames``:
        a patch must see the patches to its right in the same frame. ``<`` instead of ``<=`` hides a frame from itself.
    """
    f = torch.arange(num_frames * tokens_per_frame, device=device) // tokens_per_frame
    return f[None, :] <= f[:, None]


class BlockCausalPredictor(nn.Module):
    """V-JEPA 2-AC-style predictor over a latent *sequence*: ``(z (B, K, N, D), a (B, K)) ->
    ẑ (B, K, N, D)`` where ``ẑ[:, t]`` predicts ``z_{t+1}`` from frames ``0..t`` and actions
    ``0..t``.

    Layout (the paper's, minus the proprioception token, which BlockWorld does not have):
    each frame contributes ``[action token ; N patch tokens]``, the ``K`` frames are
    concatenated into one sequence of ``K * (N + 1)`` tokens, attention is block-causal
    (:func:`block_causal_mask`), positions are 3D RoPE on ``(frame, row, col)`` with the
    action token at ``(t, 8, 8)``, loss is applied to every frame's prediction at once
    (teacher forcing) and to a free-running rollout (``rollout``) that feeds predictions
    back. Width ``d_pred`` is the predictor's own (``inp``: D -> d_pred, ``out``: d_pred -> D);
    it must give ``d_pred // num_heads`` divisible by 6 for the three RoPE axes.

    ``forward`` predicts every frame's successor under teacher forcing; ``rollout`` feeds its own
    predictions back through a sliding window of ``window`` frames.
    """

    def __init__(self, d_model: int = 128, d_pred: int = 144, num_layers: int = 3, num_heads: int = 6,
                 num_actions: int = BlockWorld.NUM_ACTIONS, window: int = 4) -> None:
        super().__init__()
        self.window = window
        self.inp = Linear(d_model, d_pred)
        self.action_embed = nn.Embedding(num_actions, d_pred)
        rope = MultiAxisRoPE(d_pred // num_heads, (window, GRID + 1, GRID + 1))
        self.layers = nn.ModuleList(BiBlock(d_pred, num_heads, 4 * d_pred, rope) for _ in range(num_layers))
        self.ln_pred = RMSNorm(d_pred)
        self.out = Linear(d_pred, d_model)
        self.ln = RMSNorm(d_model)
        frame = torch.cat([torch.tensor([[GRID, GRID]]), grid_positions()], dim=0)          # (N+1, 2)
        pos = torch.cat([torch.cat([torch.full((GRID * GRID + 1, 1), t), frame], dim=1) for t in range(window)])
        self.register_buffer("positions", pos, persistent=False)                              # (window*(N+1), 3)

    def forward(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Predict ``z_{t+1}`` at every frame ``t`` of a ``K``-frame latent sequence under the block-causal mask.

        Args:
            z: ``(B, K, N, D)`` latent frames, ``K <= self.window``.
            actions: ``(B, K)`` long; ``actions[:, t]`` is the action taken at frame ``t``.
        Returns:
            ``(B, K, N, D)``: ``out[:, t]`` predicts ``z_{t+1}`` from frames and actions ``0..t``.
        Steps:
            1. ``x = cat([action_embed(actions)[:, :, None], inp(z)], dim=2)`` -> ``(B, K, N + 1, d_pred)``, then ``reshape(B, K·(N + 1), d_pred)``.
            2. ``pos = self.positions[: K·(N + 1)]`` (3D: frame, row, col; the action token sits at ``(t, 8, 8)``).
            3. ``mask = block_causal_mask(K, N + 1, z.device)``.
            4. Run the blocks ``x = layer(x, pos, mask)``.
            5. ``x = x.reshape(B, K, N + 1, d_pred)[:, :, 1:]`` (drop the action slots).
            6. Return ``self.ln(self.out(self.ln_pred(x)) + z)`` (residual from the same frame).
        Pitfalls:
            ``test_block_causal_mask_limits_attention_to_past_frames`` perturbs frame 2 and expects frames 0 and 1
            bit-identical, perturbs frame 0 and expects frame 1 to move, and changes one patch of frame 1 and
            expects another patch of the same frame to move. A one-frame sequence must be legal (a rollout starts there).
        """
        b, k, n, _ = z.shape
        assert k <= self.window, f"{k} frames > window {self.window}"
        x = torch.cat([self.action_embed(actions)[:, :, None], self.inp(z)], dim=2).reshape(b, k * (n + 1), -1)
        pos = self.positions[: k * (n + 1)]
        mask = block_causal_mask(k, n + 1, z.device)
        for layer in self.layers:
            x = layer(x, pos, mask)
        x = x.reshape(b, k, n + 1, -1)[:, :, 1:]
        return self.ln(self.out(self.ln_pred(x)) + z)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Free-running rollout with a sliding history of at most ``window`` frames.

        Args:
            z0: ``(B, N, D)`` latents of the first frame.
            actions: ``(B, H)`` long.
        Returns:
            ``(B, H, N, D)``; ``out[:, t]`` is the last-frame prediction of ``forward`` on the history ending in ``ẑ_t``.
        Steps:
            1. ``zs = [z0]``, ``acts = []``, ``outs = []``.
            2. For ``t`` in ``range(H)``: append ``actions[:, t]`` to ``acts``.
            3. ``pred = self(stack(zs[-window:], 1), stack(acts[-window:], 1))[:, -1]``.
            4. Append ``pred`` to ``outs`` and to ``zs``.
            5. Return ``stack(outs, dim=1)``.
        Pitfalls:
            Step 0 must equal ``forward(z0[:, None], actions[:, :1])[:, 0]`` and step 1 must see ``[z0, ẑ_1]``, never
            ``z_1``: ``test_block_causal_rollout_feeds_predictions_back`` rebuilds every step by hand, including the one
            where ``z0`` has slid out of the window, and drives the model through ``cem_plan(..., rollout=model.rollout)``.
        """
        zs, acts, outs = [z0], [], []
        for t in range(actions.shape[1]):
            acts.append(actions[:, t])
            pred = self(torch.stack(zs[-self.window:], dim=1), torch.stack(acts[-self.window:], dim=1))[:, -1]
            outs.append(pred)
            zs.append(pred)
        return torch.stack(outs, dim=1)


def load_block_causal_predictor(path: str) -> BlockCausalPredictor:
    """Rebuild a :class:`BlockCausalPredictor` saved by ``jepa_train block_causal`` as
    ``{"config": {...constructor kwargs...}, "dynamics": state_dict, "encoder_run": str}``;
    the frozen encoder is the I-JEPA target encoder of ``encoder_run`` (``ijepa.pt``)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = BlockCausalPredictor(**ck["config"])
    model.load_state_dict(ck["dynamics"])
    return model.eval()


class PixelDynamics(nn.Module):
    """§6 baseline: predict next-frame *pixels* (patch space) from current patches + action
    with the same transformer size, then roll out in pixel space."""

    def __init__(self, d_model: int = 128, num_layers: int = 3, num_heads: int = 4) -> None:
        super().__init__()
        self.inp = Linear(PATCH_DIM, d_model)
        self.core = ActionPredictor(d_model, num_layers, num_heads)
        self.out = Linear(d_model, PATCH_DIM)

    def forward(self, patches: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """``(B, 64, 192)`` patches + ``(B,)`` actions -> ``(B, 64, 192)`` predicted next-frame patches."""
        return self.out(self.core(self.inp(patches), actions))

    def rollout(self, p0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Free-running pixel rollout, ``(B, 64, 192)`` and ``(B, H)`` -> ``(B, H, 64, 192)``."""
        p, outs = p0, []
        for t in range(actions.shape[1]):
            p = self(p, actions[:, t])
            outs.append(p)
        return torch.stack(outs, dim=1)


# --------------------------------------------------------------------------- #
# §6  Evaluation: linear probe, rollout error, CEM planning demo
# --------------------------------------------------------------------------- #


class PositionProbe:
    """Token-level linear probe: *which patch token is the agent?*

    Spec: ``fit(z (N, T, D), pos (N, 2))`` fits ridge regression from each token's latent
    (plus bias) to the indicator "this token is the agent's cell" using every token of
    every frame as a sample (``N*T`` rows, ``D+1`` columns — well conditioned, unlike a
    probe on the flattened ``T*D`` vector). ``predict(z) -> (N, 2)`` takes the argmax
    token and converts the index to (row, col). ``accuracy(z, pos)`` = exact-match rate.
    Because the decision is an argmax over tokens, small perturbations of every latent
    (as produced by a predictor) do not flip it; a flattened probe fitted on a few
    hundred frames does flip, which is why that version was abandoned.
    """

    def __init__(self, grid: int = GRID, ridge: float = 1.0) -> None:
        self.grid, self.ridge, self.W = grid, ridge, None

    @staticmethod
    def _x(z: torch.Tensor) -> torch.Tensor:
        x = z.reshape(-1, z.shape[-1]).float()
        return torch.cat([x, torch.ones(x.shape[0], 1, device=x.device)], dim=1)

    def fit(self, z: torch.Tensor, pos: torch.Tensor) -> PositionProbe:
        """Fit the ridge regression "is this token the agent's cell" over every token of every frame.

        Args:
            z: ``(N, T, D)`` latents (``T = 64`` tokens).
            pos: ``(N, 2)`` long agent ``(row, col)`` per frame.
        Returns:
            ``self``, with ``self.W`` of shape ``(D + 1, 1)`` set.
        Steps:
            1. ``x = self._x(z)`` -> ``(N·T, D + 1)`` with a bias column.
            2. ``idx = pos[:, 0] * grid + pos[:, 1]``; ``y = one_hot(idx, T).float().reshape(-1, 1)``.
            3. ``self.W = torch.linalg.solve(xᵀx + ridge·I, xᵀy)``.
        Pitfalls:
            Fit per token, not on the flattened ``(N, T·D)`` vector: ``test_position_probe_recovers_position_from_oracle_latents``
            fits on 30 frames of a 16-dim latent and expects exact recovery on 10 held-out frames, and on
            latents with noise of 0.1 added.
        """
        x = self._x(z)
        idx = (pos[:, 0] * self.grid + pos[:, 1]).to(z.device)
        y = F.one_hot(idx, z.shape[1]).float().reshape(-1, 1)
        eye = torch.eye(x.shape[1], device=x.device)
        self.W = torch.linalg.solve(x.T @ x + self.ridge * eye, x.T @ y)
        return self

    def scores(self, z: torch.Tensor) -> torch.Tensor:
        """Per-token probe score.

        Args:
            z: ``(N, T, D)``.
        Returns:
            ``(N, T)`` scores ``[z, 1] @ W``.
        Steps:
            1. Return ``(self._x(z) @ self.W).reshape(N, T)``.
        """
        return (self._x(z) @ self.W).reshape(z.shape[0], z.shape[1])

    def predict(self, z: torch.Tensor) -> torch.Tensor:
        """Decode the agent's cell as the argmax token.

        Args:
            z: ``(N, T, D)``.
        Returns:
            ``(N, 2)`` long ``(row, col)``.
        Steps:
            1. ``idx = self.scores(z).argmax(dim=1)``.
            2. Return ``stack([idx // grid, idx % grid], dim=1)``.
        """
        idx = self.scores(z).argmax(dim=1)
        return torch.stack([idx // self.grid, idx % self.grid], dim=1)

    def accuracy(self, z: torch.Tensor, pos: torch.Tensor) -> float:
        """Exact-match rate of :meth:`predict` against the true cells.

        Args:
            z: ``(N, T, D)``.
            pos: ``(N, 2)`` long.
        Returns:
            A Python float in [0, 1].
        Steps:
            1. Return ``float((self.predict(z).cpu() == pos.cpu()).all(dim=1).float().mean())``.
        """
        return float((self.predict(z).cpu() == pos.cpu()).all(dim=1).float().mean())


class TemporalDistance(nn.Module):
    """Self-supervised planning cost: how many environment steps separate two latents?

    Trained on random-policy trajectories only (no reward, no labels beyond frame
    indices): pairs ``(z_t, z_{t+k})`` from the same episode are labelled ``min(k, K)`` and
    pairs from different episodes are labelled ``K``. The head reads both latents with a
    shared per-token projection ``proj`` (position lives in the token index), flattens,
    and feeds ``[a, b, diff_scale * (a - b)]`` to an MLP that classifies the gap into
    ``K+1`` buckets; ``distance(za, zb)`` returns the expected bucket.

    The explicit, amplified difference feature is not decoration: two JEPA latents of
    frames that differ by one agent move differ in ~2 of 64 tokens by a small amount, and
    without it the head trained to chance (a near-constant output) in a development run that
    is not among the logged results; with it the correlation with BFS distance is 0.50 in the
    reference run and the expected gap rises monotonically for BFS distances 0..4 before
    saturating (see ``modules/07_jepa/results.md``).
    """

    def __init__(self, d_model: int = 128, num_tokens: int = GRID * GRID, d_tok: int = 16, max_gap: int = 8,
                 hidden: int = 256, diff_scale: float = 10.0) -> None:
        super().__init__()
        self.max_gap = max_gap
        self.diff_scale = diff_scale
        self.proj = Linear(d_model, d_tok)
        self.mlp = nn.Sequential(Linear(3 * num_tokens * d_tok, hidden), nn.GELU(), Linear(hidden, max_gap + 1))

    def logits(self, za: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
        """Gap-bucket logits for a pair of latents.

        Args:
            za, zb: ``(B, T, D)`` latents of two frames.
        Returns:
            ``(B, K + 1)`` logits over gaps ``0..max_gap``.
        Steps:
            1. ``a = self.proj(za).flatten(1)``, ``b = self.proj(zb).flatten(1)`` -> ``(B, T·d_tok)`` each.
            2. Return ``self.mlp(cat([a, b, self.diff_scale * (a - b)], dim=1))``.
        Pitfalls:
            Keep the amplified difference feature: without it the head trained to chance on real latents in a
            development run (the logged reference run, with it, reaches a correlation of 0.50 with BFS distance).
        """
        a, b = self.proj(za).flatten(1), self.proj(zb).flatten(1)
        return self.mlp(torch.cat([a, b, self.diff_scale * (a - b)], dim=1))

    def loss(self, za: torch.Tensor, zb: torch.Tensor, gap: torch.Tensor) -> torch.Tensor:
        """Cross-entropy of the gap bucket.

        Args:
            za, zb: ``(B, T, D)``.
            gap: ``(B,)`` long frame gaps; values above ``max_gap`` (cross-episode pairs included) are clamped to ``max_gap``.
        Returns:
            Scalar loss.
        Steps:
            1. Return ``F.cross_entropy(self.logits(za, zb), gap.clamp(max=self.max_gap))``.
        """
        return F.cross_entropy(self.logits(za, zb), gap.clamp(max=self.max_gap))

    @torch.no_grad()
    def distance(self, za: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
        """Expected gap under the softmax of the logits.

        Args:
            za, zb: ``(B, T, D)``.
        Returns:
            ``(B,)`` floats in ``[0, max_gap]``.
        Steps:
            1. ``p = self.logits(za, zb).softmax(-1)``.
            2. Return ``(p * arange(max_gap + 1)).sum(-1)``.
        """
        p = self.logits(za, zb).softmax(-1)
        return (p * torch.arange(self.max_gap + 1, device=p.device)).sum(-1)


def final_l2_cost(z_traj: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
    """Final-state planning cost (handout eq. 11): mean squared distance between the last imagined latent and the goal.

    Args:
        z_traj: ``(P, H, T, D)`` imagined latents for ``P`` candidate sequences.
        z_goal: ``(1, T, D)`` goal latent.
    Returns:
        ``(P,)`` costs, the *mean* over the ``T·D`` elements (not the sum).
    Steps:
        1. Return ``((z_traj[:, -1] - z_goal) ** 2).flatten(1).mean(1)``.
    """
    return ((z_traj[:, -1] - z_goal) ** 2).flatten(1).mean(1)


def min_l2_cost(z_traj: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
    """Closest-approach planning cost (handout eq. 12): the smallest per-element mean squared distance to the goal along the trajectory.

    Args:
        z_traj: ``(P, H, T, D)``.
        z_goal: ``(1, T, D)``.
    Returns:
        ``(P,)`` costs; a trajectory that passes exactly through the goal at any step scores 0 (reaching early counts).
    Steps:
        1. ``((z_traj - z_goal[:, None]) ** 2).flatten(2).mean(2)`` -> ``(P, H)``.
        2. Return ``.min(1).values``.
    Pitfalls:
        ``test_temporal_distance_head_and_costs`` plants the goal at step 2 of member 3 and expects argmin 3 with cost 0.
    """
    return ((z_traj - z_goal[:, None]) ** 2).flatten(2).mean(2).min(1).values


def temporal_distance_cost(head: TemporalDistance):
    """Planning cost from a :class:`TemporalDistance` head: expected steps-to-go from the last imagined latent.

    Args:
        head: a trained :class:`TemporalDistance`.
    Returns:
        A function ``cost(z_traj (P, H, T, D), z_goal (1, T, D)) -> (P,)``.
    Steps:
        1. Define ``cost`` returning ``head.distance(z_traj[:, -1], z_goal.expand_as(z_traj[:, -1]))``.
        2. Return it.
    """
    def cost(z_traj: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        return head.distance(z_traj[:, -1], z_goal.expand_as(z_traj[:, -1]))
    return cost


@torch.no_grad()
def cem_plan(predict, z0: torch.Tensor, z_goal: torch.Tensor, horizon: int, num_actions: int = 5,
             iters: int = 5, pop: int = 256, elite: int = 32, generator: torch.Generator | None = None,
             cost_fn=final_l2_cost, rollout=None) -> torch.Tensor:
    """Cross-entropy method over discrete action sequences in latent space (handout eq. 13).

    Keep one categorical per step, sample a population, roll it out through the world model, score
    with ``-cost_fn``, refit the categoricals to the elite, repeat; return the best sequence seen. The
    refit is the whole point: with a separable cost the per-step distributions sharpen within a few
    iterations and CEM finds sequences random shooting would need thousands of samples for.

    Args:
        predict: ``predict(z (P, T, D), a (P,)) -> (P, T, D)`` one-step latent dynamics (ignored when ``rollout`` is given).
        z0: ``(1, T, D)`` start latent.
        z_goal: ``(1, T, D)`` goal latent.
        horizon: ``H`` actions per plan.
        num_actions: ``A`` (5 in BlockWorld).
        iters: CEM iterations.
        pop: ``P`` sequences sampled per iteration.
        elite: how many of the best sequences the refit uses.
        generator: ``torch.Generator`` for ``torch.multinomial`` (reproducibility).
        cost_fn: ``cost_fn(z_traj (P, H, T, D), z_goal) -> (P,)``, lower is better; default :func:`final_l2_cost`.
        rollout: optional ``rollout(z0 (P, T, D), seqs (P, H)) -> (P, H, T, D)`` for history-dependent predictors (§5b).
    Returns:
        ``(H,)`` long, the best-scoring sequence over all iterations.
    Steps:
        1. ``probs = full((H, A), 1 / A)``; ``best, best_score = None, -inf``.
        2. Each iteration: ``seqs = stack([multinomial(probs[t], P, replacement=True, generator=generator) for t in range(H)], dim=1)`` -> ``(P, H)``.
        3. ``z = z0.expand(P, ...).contiguous()``; if ``rollout`` is given ``z_traj = rollout(z, seqs)``, else loop ``z = predict(z, seqs[:, t])`` and stack -> ``(P, H, T, D)``.
        4. ``score = -cost_fn(z_traj, z_goal)``; ``top = score.topk(elite).indices``; if ``score[top[0]] > best_score`` store ``seqs[top[0]].clone()``.
        5. ``freq = one_hot(seqs[top], A).float().mean(0)`` -> ``(H, A)``; ``probs = 0.9 * freq + 0.1 / A`` (the floor keeps every action alive).
        6. Return ``best``.
    Pitfalls:
        Skipping the refit fails ``test_cem_refits_the_action_distribution_on_a_needle_cost`` (random shooting finds
        the needle with probability about 3 % per seed). Sample through the given ``generator`` or the oracle-cost
        test is not reproducible.
    """
    dev = z0.device
    probs = torch.full((horizon, num_actions), 1.0 / num_actions, device=dev)
    best, best_score = None, -float("inf")
    for _ in range(iters):
        seqs = torch.stack([torch.multinomial(probs[t], pop, replacement=True, generator=generator)
                            for t in range(horizon)], dim=1)  # (pop, H)
        z = z0.expand(pop, *z0.shape[1:]).contiguous()
        if rollout is not None:
            z_traj = rollout(z, seqs)
        else:
            traj = []
            for t in range(horizon):
                z = predict(z, seqs[:, t])
                traj.append(z)
            z_traj = torch.stack(traj, dim=1)
        score = -cost_fn(z_traj, z_goal)
        top = score.topk(elite).indices
        if score[top[0]] > best_score:
            best_score, best = float(score[top[0]]), seqs[top[0]].clone()
        freq = F.one_hot(seqs[top], num_actions).float().mean(0)  # (H, A)
        probs = 0.9 * freq + 0.1 / num_actions
    return best


# --------------------------------------------------------------------------- #
# §7  World model interface (checkpoint contract for the decision track)
# --------------------------------------------------------------------------- #


@dataclass
class WorldModelConfig:
    """Everything :func:`load_world_model` needs to rebuild the encoder and the predictor; ``extra`` is a
    free-form dict (run directory, path of the temporal-distance head). The field names are part of
    the checkpoint contract Module 8 reads."""
    d_model: int = 128
    num_layers: int = 4
    num_heads: int = 4
    d_pred: int = 64
    pred_layers: int = 2
    dyn_layers: int = 3
    draw_goal: bool = True
    extra: dict = field(default_factory=dict)


class WorldModel(nn.Module):
    """Frozen encoder + action-conditioned predictor behind a two-method interface.

      ``encode(frames)``: ``(B, 3, 64, 64)`` uint8 (or float in [-1,1]) -> ``(B, 64, D)``
      ``predict(z, actions)``: ``(B, 64, D)``, ``(B,)`` long -> ``(B, 64, D)``
      ``rollout(z0, actions (B, H))`` -> ``(B, H, 64, D)``
    ``save(path)`` stores ``{"config": asdict(cfg), "encoder": state, "dynamics": state}``;
    :func:`load_world_model` rebuilds it on CPU (``.to(device)`` afterwards). This is the
    checkpoint contract Module 8 reads, so the three keys and the config fields are fixed.
    """

    def __init__(self, cfg: WorldModelConfig, encoder: ViTEncoder, dynamics: ActionPredictor) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = encoder
        self.dynamics = dynamics
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, frames: torch.Tensor | np.ndarray) -> torch.Tensor:
        if isinstance(frames, np.ndarray):
            frames = torch.from_numpy(frames)
        dev = next(self.parameters()).device
        return self.encoder(patchify(frames.to(dev)))

    @torch.no_grad()
    def predict(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.dynamics(z, actions.to(z.device))

    @torch.no_grad()
    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.dynamics.rollout(z0, actions.to(z0.device))

    def save(self, path: str) -> None:
        """Write the checkpoint Module 8 reads: three keys, a plain config dict, two state dicts.

        Args:
            path: file path; its parent directory may not exist yet.
        Returns:
            ``None``.
        Steps:
            1. ``os.makedirs(os.path.dirname(path) or ".", exist_ok=True)``.
            2. ``torch.save({"config": asdict(self.cfg), "encoder": self.encoder.state_dict(), "dynamics": self.dynamics.state_dict()}, path)``.
        Pitfalls:
            No pickled modules and no extra keys: ``test_world_model_save_load_roundtrip`` asserts the key set is
            exactly ``{"config", "encoder", "dynamics"}`` and that ``config["extra"]`` round-trips.
        """
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"config": asdict(self.cfg), "encoder": self.encoder.state_dict(),
                    "dynamics": self.dynamics.state_dict()}, path)


def load_world_model(path: str = DEFAULT_CKPT) -> WorldModel:
    """Rebuild a :class:`WorldModel` from a checkpoint written by :meth:`WorldModel.save`.

    Args:
        path: checkpoint path (default: the released ``data/jepa/ckpt/world_model.pt``).
    Returns:
        A ``WorldModel`` in eval mode on CPU with a frozen encoder (``.to(device)`` afterwards).
    Steps:
        1. ``ck = torch.load(path, map_location="cpu", weights_only=False)``.
        2. ``cfg = WorldModelConfig(**ck["config"])``.
        3. ``enc = ViTEncoder(cfg.d_model, cfg.num_layers, cfg.num_heads)``; ``dyn = ActionPredictor(cfg.d_model, cfg.dyn_layers, cfg.num_heads)``.
        4. Load both state dicts and return ``WorldModel(cfg, enc, dyn).eval()`` (the constructor freezes the encoder).
    Pitfalls:
        Build from the config alone: the test loads a checkpoint written by hand in the contract format, and
        Module 8 imports this function from the reference, so the signature stays as it is.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = WorldModelConfig(**ck["config"])
    enc = ViTEncoder(cfg.d_model, cfg.num_layers, cfg.num_heads)
    dyn = ActionPredictor(cfg.d_model, cfg.dyn_layers, cfg.num_heads)
    enc.load_state_dict(ck["encoder"])
    dyn.load_state_dict(ck["dynamics"])
    return WorldModel(cfg, enc, dyn).eval()


def oracle_world_model(env: BlockWorld) -> tuple:
    """A perfect latent world model from the environment itself, for tests: ``encode``
    maps frames to per-token agent indicators ``(B, 64, 1)`` (token = grid cell, value 1
    where the agent is); ``predict`` applies the true transition. Lets you test probes and
    CEM independently of any training."""
    n = env.size

    def encode(frames):
        pos = [env.pos_from_image(f) for f in (frames.numpy() if torch.is_tensor(frames) else frames)]
        z = torch.zeros(len(pos), n * n, 1)
        for i, (r, c) in enumerate(pos):
            z[i, r * n + c, 0] = 1.0
        return z

    def predict(z, actions):
        out = torch.zeros_like(z)
        for i in range(z.shape[0]):
            idx = int(z[i, :, 0].argmax())
            r, c = env.transition((idx // n, idx % n), int(actions[i]))
            out[i, r * n + c, 0] = 1.0
        return out

    return encode, predict
