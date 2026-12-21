"""JEPA world models on BlockWorld — reference solution for ``modules/07_jepa/README.md``.

Everything is built from the base Transformer's blocks (``Linear``, ``RMSNorm``, ``SwiGLU``,
``RotaryPositionalEmbedding``, ``scaled_dot_product_attention`` in ``nano_everything.core.modules``)
plus a bidirectional attention layer, since a ViT must not be causal.

  §1  PixelAutoencoder       the reconstruction baseline JEPA argues against
  §2  I-JEPA                 patchify, multi-block masks, ViT with 2D RoPE, EMA target
                             encoder, narrow predictor with mask tokens, latent smooth-L1
                             loss (I-JEPA itself uses L2, V-JEPA L1)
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
    """``(B, 3, H, W)`` uint8 or float images -> ``(B, N, 3*patch*patch)`` floats in [-1, 1].

    Patch order is row-major over the ``(H/patch, W/patch)`` grid, so patch index
    ``i`` sits at ``(i // gw, i % gw)``. uint8 inputs are scaled with ``x/127.5 - 1``;
    float inputs are assumed already scaled.
    """
    if frames.dtype == torch.uint8:
        frames = frames.float() / 127.5 - 1.0
    return rearrange(frames, "b c (gh p) (gw q) -> b (gh gw) (c p q)", p=patch, q=patch)


def unpatchify(patches: torch.Tensor, patch: int = PATCH, grid: int = GRID) -> torch.Tensor:
    """Inverse of :func:`patchify` -> ``(B, 3, H, W)`` floats in [-1, 1]."""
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
    grid the defaults give roughly 4 targets of 2x2..3x3 patches and a context of ~55 patches
    minus overlaps. The procedure, ``num_targets``, ``aspect`` and ``context_scale`` are
    I-JEPA's; ``target_scale`` is not: the paper uses (0.15, 0.2), which on 64 patches would
    make four blocks of 10-13 patches each, so this grid uses smaller targets.
    """
    num_targets: int = 4
    target_scale: tuple[float, float] = (0.06, 0.15)
    aspect: tuple[float, float] = (0.75, 1.5)
    context_scale: tuple[float, float] = (0.85, 1.0)
    min_context: int = 8


def _sample_block(rng: np.random.Generator, grid: int, scale: tuple[float, float],
                  aspect: tuple[float, float]) -> np.ndarray:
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
    """One (context_idx, [target_idx, ...]) pair, shared by every image in the batch.

    Spec: sample ``num_targets`` target blocks; sample one context block; context =
    context block minus the union of targets. Resample the context if fewer than
    ``min_context`` patches remain. Targets may overlap each other (as in the paper).
    Returned tensors are sorted long tensors; targets are each non-empty.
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
        b = ctx_latents.shape[0]
        x = self.inp(ctx_latents)
        masks = self.mask_token.expand(b, len(tgt_idx), -1)
        x = torch.cat([x, masks], dim=1)
        pos = torch.cat([self.positions[ctx_idx], self.positions[tgt_idx]], dim=0)
        for layer in self.layers:
            x = layer(x, pos)
        return self.out(self.ln(x[:, len(ctx_idx):]))


def ema_momentum(step: int, total_steps: int, start: float = 0.996, end: float = 1.0) -> float:
    """I-JEPA's linear momentum schedule from ``start`` to ``end`` over training:
    ``start + (end - start) * step / (total_steps - 1)``, clamped to [start, end], so the
    last step (``total_steps - 1``) returns exactly ``end``."""
    if total_steps <= 1:
        return start
    t = min(max(step / (total_steps - 1), 0.0), 1.0)
    return start + (end - start) * t


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, m: float) -> None:
    """``θ_target ← m θ_target + (1 - m) θ_online`` for every parameter, in place. Buffers
    are not touched (the only ones here are the non-persistent RoPE tables, identical in
    both encoders)."""
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.mul_(m).add_(po.detach(), alpha=1.0 - m)


class IJEPA(nn.Module):
    """Context encoder (trained), target encoder (EMA copy), predictor (trained).

    Spec for ``loss(patches, ctx_idx, tgt_list)``:
      1. ``with torch.no_grad()``: ``h = target_encoder(patches)`` over ALL patches, then
         per-token LayerNorm without affine (``F.layer_norm(h, (D,))``; the paper
         normalises targets, so scaling the target encoder's output must not change the
         loss). The ``no_grad`` is the stop-gradient that, together with EMA, prevents
         collapse: even if the target encoder's parameters were trainable, the loss must
         not reach them.
      2. ``zc = context_encoder(patches, ctx_idx)``.
      3. For each target block: ``pred = predictor(zc, ctx_idx, tgt_idx)``; loss is
         ``smooth_l1(pred, h[:, tgt_idx])`` averaged over blocks (I-JEPA uses L2 and V-JEPA
         L1 here; smooth-L1 is this repo's compromise and either paper loss also works).
    ``ema_step(m)`` updates the target encoder. ``representation(frames)`` encodes full
    frames with the target encoder (what downstream code uses).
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
        ema_update(self.target_encoder, self.context_encoder, m)

    @torch.no_grad()
    def representation(self, frames: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(patchify(frames))


# --------------------------------------------------------------------------- #
# §3  Collapse diagnostics
# --------------------------------------------------------------------------- #


@torch.no_grad()
def per_dim_variance(z: torch.Tensor) -> torch.Tensor:
    """``z: (..., D)`` -> ``(D,)`` variance of each latent dimension over all other axes.
    Collapse to a constant drives every entry to ~0."""
    return z.reshape(-1, z.shape[-1]).var(dim=0, unbiased=False)


@torch.no_grad()
def effective_rank(z: torch.Tensor, eps: float = 1e-7) -> float:
    """RankMe (Garrido et al. 2023): ``exp(H(p))`` with ``p = σ / Σσ`` the normalised singular
    values of the raw ``(N, D)`` embedding matrix (no centring: a representation collapsed
    to one point must read as rank 1, and centring would turn it into numerical noise
    that looks full-rank). Ranges from 1 (collapsed) to min(N, D)."""
    x = z.reshape(-1, z.shape[-1]).float()
    s = torch.linalg.svdvals(x)
    p = s / (s.sum() + eps) + eps
    return float(torch.exp(-(p * p.log()).sum()))


# --------------------------------------------------------------------------- #
# §4  V-JEPA
# --------------------------------------------------------------------------- #


def tubelets(clips: torch.Tensor, t_patch: int = 2, patch: int = PATCH) -> torch.Tensor:
    """``(B, T, 3, H, W)`` -> ``(B, (T/t_patch)*(H/p)*(W/p), t_patch*3*p*p)``; token order is
    (time, row, col) row-major. uint8 is scaled to [-1, 1]."""
    if clips.dtype == torch.uint8:
        clips = clips.float() / 127.5 - 1.0
    return rearrange(clips, "b (gt s) c (gh p) (gw q) -> b (gt gh gw) (s c p q)", s=t_patch, p=patch, q=patch)


def video_positions(num_t: int, grid: int = GRID) -> torch.Tensor:
    """``(num_t*grid*grid, 3)`` of (t, row, col) matching :func:`tubelets` order."""
    t, r, c = torch.meshgrid(torch.arange(num_t), torch.arange(grid), torch.arange(grid), indexing="ij")
    return torch.stack([t.flatten(), r.flatten(), c.flatten()], dim=-1)


def sample_tube_masks(rng: np.random.Generator, num_t: int, spec: MaskSpec = MaskSpec(), grid: int = GRID
                      ) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """V-JEPA masking: sample a spatial mask once and extend it through all time steps (a
    'tube'), so the predictor cannot copy a patch from a neighbouring frame."""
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
        a = self.action_embed(actions)[:, None]
        x = torch.cat([a, z], dim=1)
        for layer in self.layers:
            x = layer(x, self.positions)
        return self.ln(x[:, 1:] + z)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Free-running: ``out[:, t] = self(out[:, t-1], actions[:, t])`` with ``out[:, -1] = z0``.
        Each step conditions on the *previous prediction*, never on ``z0`` again."""
        z, outs = z0, []
        for t in range(actions.shape[1]):
            z = self(z, actions[:, t])
            outs.append(z)
        return torch.stack(outs, dim=1)


def normalized_delta_loss(pred: torch.Tensor, target: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """Dynamics loss: MSE on the predicted next latent divided by the mean squared *change*.

    REPO-SPECIFIC: this normaliser is not from any of the papers. V-JEPA 2-AC trains its
    predictor with plain L1 (teacher-forced + rollout), DINO-WM with plain MSE; both work
    there because real video changes a lot between frames. BlockWorld changes ~2 % of
    tokens per step, which is why the plain losses stall at the identity (§5 Notice).

    ``pred, target, prev: (B, T, D)`` = ``ẑ_{t+1}, z_{t+1}, z_t``. Returns
    ``mean_b Σ_d (pred - target)² / max(mean_b Σ_d (target - prev)², 1e-6)`` where the
    sum runs over the feature axis and the mean over the batch and token axes.

    Plain MSE / smooth-L1 on all 64 tokens is minimised almost perfectly by the identity
    (only ~2 % of tokens change per step), and the predictor stalls there with a one-step
    position accuracy equal to the no-op rate. Normalising by ``||z_{t+1} - z_t||²`` makes
    the loss O(1) exactly on what moves: predicting ``ẑ_{t+1} = z_t`` ("nothing changes")
    scores exactly 1.0, and a perfect prediction scores 0 (see the §5 Notice).
    """
    return ((pred - target) ** 2).sum(-1).mean() / ((target - prev) ** 2).sum(-1).mean().clamp_min(1e-6)


# --------------------------------------------------------------------------- #
# §5b  (optional) Block-causal action-conditioned predictor (V-JEPA 2-AC layout)
# --------------------------------------------------------------------------- #


def block_causal_mask(num_frames: int, tokens_per_frame: int, device=None) -> torch.Tensor:
    """``(L, L)`` bool attention mask, ``L = num_frames * tokens_per_frame``, laid out frame by
    frame: query token ``i`` may attend to key token ``j`` iff ``frame(j) <= frame(i)`` with
    ``frame(i) = i // tokens_per_frame``. Full attention inside a frame (including its action
    token), causal across frames — V-JEPA 2-AC's block-causal predictor mask. A plain
    token-level causal mask is wrong here: a patch must see the patches to its right in
    the same frame."""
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

    Spec for ``forward``: ``x = inp(z)``, prepend ``action_embed(a)`` per frame, flatten to
    ``(B, K*(N+1), d_pred)``, run the blocks with ``positions[: K*(N+1)]`` and the block-causal
    mask, drop the action slots, project with ``out`` and return ``ln(out + z)`` (residual
    from the same frame, as in :class:`ActionPredictor`). ``K`` may be any value up to
    ``window``. ``rollout(z0 (B, N, D), actions (B, H)) -> (B, H, N, D)``: start the history
    at ``[z0]``; at step ``t`` run ``forward`` on the last ``window`` frames of the history and
    the matching actions, take the *last* frame's prediction, append it to the history. Step
    0 therefore equals ``forward(z0[:, None], actions[:, :1])[:, 0]`` and step 1 sees
    ``[z0, ẑ_1]``, never ``z_1``.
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
        return self.out(self.core(self.inp(patches), actions))

    def rollout(self, p0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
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
        x = self._x(z)
        idx = (pos[:, 0] * self.grid + pos[:, 1]).to(z.device)
        y = F.one_hot(idx, z.shape[1]).float().reshape(-1, 1)
        eye = torch.eye(x.shape[1], device=x.device)
        self.W = torch.linalg.solve(x.T @ x + self.ridge * eye, x.T @ y)
        return self

    def scores(self, z: torch.Tensor) -> torch.Tensor:
        return (self._x(z) @ self.W).reshape(z.shape[0], z.shape[1])

    def predict(self, z: torch.Tensor) -> torch.Tensor:
        idx = self.scores(z).argmax(dim=1)
        return torch.stack([idx // self.grid, idx % self.grid], dim=1)

    def accuracy(self, z: torch.Tensor, pos: torch.Tensor) -> float:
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
    without it the head trained to chance (constant output, correlation with BFS distance
    0.14); with it the correlation is 0.50 in the reference run and the expected gap rises
    monotonically for BFS distances 0..4 before saturating (see ``modules/07_jepa/results.md``).
    """

    def __init__(self, d_model: int = 128, num_tokens: int = GRID * GRID, d_tok: int = 16, max_gap: int = 8,
                 hidden: int = 256, diff_scale: float = 10.0) -> None:
        super().__init__()
        self.max_gap = max_gap
        self.diff_scale = diff_scale
        self.proj = Linear(d_model, d_tok)
        self.mlp = nn.Sequential(Linear(3 * num_tokens * d_tok, hidden), nn.GELU(), Linear(hidden, max_gap + 1))

    def logits(self, za: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
        """``(B, T, D) x 2 -> (B, K+1)``: project per token, flatten, concat ``[a, b, diff_scale * (a - b)]``."""
        a, b = self.proj(za).flatten(1), self.proj(zb).flatten(1)
        return self.mlp(torch.cat([a, b, self.diff_scale * (a - b)], dim=1))

    def loss(self, za: torch.Tensor, zb: torch.Tensor, gap: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self.logits(za, zb), gap.clamp(max=self.max_gap))

    @torch.no_grad()
    def distance(self, za: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
        p = self.logits(za, zb).softmax(-1)
        return (p * torch.arange(self.max_gap + 1, device=p.device)).sum(-1)


def final_l2_cost(z_traj: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
    """``z_traj (P, H, T, D)`` -> ``(P,)``: squared L2 between the last imagined latent and
    the goal ``z_goal (1, T, D)``, as the *mean* over the ``T*D`` elements (not the sum)."""
    return ((z_traj[:, -1] - z_goal) ** 2).flatten(1).mean(1)


def min_l2_cost(z_traj: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
    """Smallest per-element mean squared L2 to the goal anywhere along the imagined
    trajectory (reaching early counts): ``(P,)``."""
    return ((z_traj - z_goal[:, None]) ** 2).flatten(2).mean(2).min(1).values


def temporal_distance_cost(head: TemporalDistance):
    """Expected steps-to-goal from the last imagined latent, by a :class:`TemporalDistance` head."""
    def cost(z_traj: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        return head.distance(z_traj[:, -1], z_goal.expand_as(z_traj[:, -1]))
    return cost


@torch.no_grad()
def cem_plan(predict, z0: torch.Tensor, z_goal: torch.Tensor, horizon: int, num_actions: int = 5,
             iters: int = 5, pop: int = 256, elite: int = 32, generator: torch.Generator | None = None,
             cost_fn=final_l2_cost, rollout=None) -> torch.Tensor:
    """Cross-entropy method over discrete action sequences in latent space.

    Spec: keep a ``(horizon, num_actions)`` categorical ``probs`` (uniform init). Each
    iteration: sample ``pop`` sequences, roll ``z0`` forward with ``predict(z, a)`` for every
    step (batched) collecting ``z_traj (pop, H, T, D)`` — or, if ``rollout`` is given, with one
    call ``rollout(z0 expanded to pop, seqs)`` (history-dependent predictors, §5b) —
    score = ``-cost_fn(z_traj, z_goal)``
    (default: final-state L2), refit ``probs`` to the one-hot frequencies of the ``elite``
    best with a floor so no action dies: ``probs = 0.9 * freq + 0.1 / num_actions``.
    Return the best sequence seen over all iterations, ``(horizon,)`` long. The refit is
    the whole point: with a separable cost the per-step distributions sharpen within a few
    iterations and CEM finds sequences random shooting would need thousands of samples for.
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
        """Spec: create the parent directory if needed, then ``torch.save`` a plain dict with
        exactly the keys ``"config"`` (``asdict(self.cfg)``), ``"encoder"`` and ``"dynamics"``
        (the two ``state_dict()``s). No pickled modules: the file must load into a freshly
        built model from the config alone."""
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"config": asdict(self.cfg), "encoder": self.encoder.state_dict(),
                    "dynamics": self.dynamics.state_dict()}, path)


def load_world_model(path: str = DEFAULT_CKPT) -> WorldModel:
    """Spec: ``torch.load(path, map_location="cpu", weights_only=False)``; rebuild
    ``WorldModelConfig(**ck["config"])``, a ``ViTEncoder(cfg.d_model, cfg.num_layers,
    cfg.num_heads)`` and an ``ActionPredictor(cfg.d_model, cfg.dyn_layers, cfg.num_heads)``,
    load both state dicts, and return ``WorldModel(cfg, enc, dyn).eval()`` (the encoder is
    frozen by the constructor)."""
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
