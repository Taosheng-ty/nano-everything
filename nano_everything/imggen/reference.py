"""Text + image → image generation with a flow-matching DiT, built on the base Transformer blocks.

Reference solution for ``modules/04_imggen/README.md``. Everything here is lifted from the
current generation of image models and shrunk to 64x64 pixel space so the ideas stay
visible:

  §1  flow matching        x_t = (1-t) x_0 + t ε, velocity regression, Euler/Heun samplers,
                           the DDPM/score view, logit-normal timestep sampling (SD3)
  §2  DiT                  patchify, multi-axis (M-)RoPE on image tokens, adaLN-Zero blocks
  §3  in-context cond.     one sequence = [text | reference image | noisy target], loss on the
                           target only (OmniGen / Bagel / MMDiT-style)
  §4  classifier-free      condition dropout in training, guided velocity at sampling
  §5  tasks                colorization, inpainting and text-to-image with the same model
  §6  evaluation           PSNR / SSIM against copy baselines, a pixel-statistics Fréchet
                           distance, sample sheets

Conventions: images are float tensors in [-1, 1] with shape (B, C, H, W); ``t = 0`` is
clean data and ``t = 1`` is pure noise; the model predicts the velocity ``v = ε - x_0``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from nano_everything.core.modules import (
    Embedding,
    Linear,
    RMSNorm,
    SwiGLU,
    scaled_dot_product_attention,
    silu,
)

# --------------------------------------------------------------------------- #
# §1  Flow matching / rectified flow
# --------------------------------------------------------------------------- #


def sample_timesteps(n: int, method: str = "uniform", generator: torch.Generator | None = None,
                     device=None, mean: float = 0.0, std: float = 1.0, eps: float = 1e-3) -> torch.Tensor:
    """``(n,)`` timesteps in ``[eps, 1 - eps]``.

    Spec:
      * ``"uniform"``: ``U(eps, 1 - eps)``.
      * ``"logit_normal"`` (SD3): ``sigmoid(N(mean, std))``, clamped to ``[eps, 1 - eps]`` —
        concentrates training on intermediate noise levels. At ``t ≈ 0`` the network sees
        ``x_0`` and must predict ``ε``, at ``t ≈ 1`` it sees ``ε`` and must predict ``x_0``;
        either way the target is independent of the input, the irreducible MSE is maximal
        and the gradient carries no information about the data. Uniform ``t`` spends a
        large share of the batch there.
    """
    if method == "uniform":
        t = torch.rand(n, generator=generator, device=device)
        return eps + (1 - 2 * eps) * t
    if method == "logit_normal":
        z = torch.randn(n, generator=generator, device=device) * std + mean
        return torch.sigmoid(z).clamp(eps, 1 - eps)
    raise ValueError(method)


def _bcast(t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Reshape ``(B,)`` to ``(B, 1, 1, ...)`` so it broadcasts against ``like``."""
    return t.reshape(-1, *([1] * (like.dim() - 1))).to(like.dtype)


def interpolate(x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Rectified-flow path ``x_t = (1 - t) x_0 + t ε`` (straight line from data to noise)."""
    tt = _bcast(t, x0)
    return (1 - tt) * x0 + tt * eps


def velocity_target(x0: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """``v = dx_t/dt = ε - x_0``: constant along the path, the regression target."""
    return eps - x0


def x0_from_velocity(x_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Invert the path: ``x_0 = x_t - t v``."""
    return x_t - _bcast(t, x_t) * v


def eps_from_velocity(x_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """``ε = x_t + (1 - t) v``."""
    return x_t + (1 - _bcast(t, x_t)) * v


def score_from_velocity(x_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Score ``∇ log p_t(x_t) = -ε / t`` for ``p_t(x_t | x_0) = N((1-t) x_0, t² I)``.

    This is the bridge to DDPM / score matching: predicting ``v``, ``ε``, ``x_0`` or the
    score are reparameterisations of one another, differing only in loss weighting.
    """
    return -eps_from_velocity(x_t, v, t) / _bcast(t, x_t)


def flow_matching_loss(v_pred: torch.Tensor, x0: torch.Tensor, eps: torch.Tensor,
                       mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean squared error between the predicted velocity and ``ε - x_0``.

    ``mask`` (broadcastable to ``v_pred``, 1 = count) restricts the loss, e.g. to the
    target image's tokens — the in-context model's text and reference positions are
    conditioning, not prediction.
    """
    err = (v_pred - velocity_target(x0, eps)) ** 2
    if mask is None:
        return err.mean()
    mask = mask.to(err.dtype).expand_as(err)
    return (err * mask).sum() / mask.sum().clamp_min(1)


def optimal_gaussian_velocity(x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Closed-form ``E[v | x_t]`` when ``x_0 ~ N(0, I)``: ``(2t - 1) / ((1-t)² + t²) · x_t``.

    Derivation: ``x_t = (1-t) x_0 + t ε`` is Gaussian with variance ``(1-t)² + t²``;
    ``E[x_0 | x_t] = (1-t) x_t / var`` and ``E[ε | x_t] = t x_t / var``. Used by the tests
    as an oracle the learned regressor must approach.
    """
    tt = _bcast(t, x_t)
    return (2 * tt - 1) / ((1 - tt) ** 2 + tt ** 2) * x_t


def euler_sample(v_fn, x1: torch.Tensor, steps: int, t_schedule: torch.Tensor | None = None) -> torch.Tensor:
    """Integrate ``dx/dt = v`` from ``t = 1`` (noise ``x1``) to ``t = 0`` with ``steps`` Euler steps.

    ``v_fn(x_t, t)`` with ``t`` of shape ``(B,)``. ``t_schedule`` (``steps + 1`` values from
    1 down to 0) defaults to uniform spacing. Update: ``x_{t'} = x_t + (t' - t) v``.
    """
    if t_schedule is None:
        t_schedule = torch.linspace(1.0, 0.0, steps + 1, device=x1.device)
    x = x1
    b = x1.shape[0]
    for i in range(steps):
        t, t_next = t_schedule[i], t_schedule[i + 1]
        v = v_fn(x, t.expand(b))
        x = x + (t_next - t) * v
    return x


def heun_sample(v_fn, x1: torch.Tensor, steps: int, t_schedule: torch.Tensor | None = None) -> torch.Tensor:
    """Second-order Heun integrator: predictor step, re-evaluate ``v`` at the predicted point,
    average the two slopes. Two model calls per step; the last step is plain Euler (no
    point evaluating the model at t = 0)."""
    if t_schedule is None:
        t_schedule = torch.linspace(1.0, 0.0, steps + 1, device=x1.device)
    x = x1
    b = x1.shape[0]
    for i in range(steps):
        t, t_next = t_schedule[i], t_schedule[i + 1]
        dt = t_next - t
        v1 = v_fn(x, t.expand(b))
        x_pred = x + dt * v1
        if i == steps - 1:
            x = x_pred
            break
        v2 = v_fn(x_pred, t_next.expand(b))
        x = x + dt * 0.5 * (v1 + v2)
    return x


# --------------------------------------------------------------------------- #
# §2  DiT pieces: patchify, multi-axis RoPE, adaLN-Zero
# --------------------------------------------------------------------------- #


def patchify(img: torch.Tensor, p: int) -> torch.Tensor:
    """``(B, C, H, W)`` → ``(B, (H/p)(W/p), p·p·C)`` in row-major patch order.

    Token ``n = r * (W/p) + c`` holds patch ``(r, c)`` flattened channel-last-within-patch:
    ``img[:, :, r*p:(r+1)*p, c*p:(c+1)*p]`` reshaped to ``(p, p, C)`` then flattened.
    """
    b, c, h, w = img.shape
    assert h % p == 0 and w % p == 0
    x = img.reshape(b, c, h // p, p, w // p, p)        # B C gh p gw p
    x = x.permute(0, 2, 4, 3, 5, 1)                      # B gh gw p p C
    return x.reshape(b, (h // p) * (w // p), p * p * c)


def unpatchify(tokens: torch.Tensor, p: int, c: int, h: int, w: int) -> torch.Tensor:
    """Inverse of :func:`patchify`."""
    b = tokens.shape[0]
    x = tokens.reshape(b, h // p, w // p, p, p, c)
    x = x.permute(0, 5, 1, 3, 2, 4)                      # B C gh p gw p
    return x.reshape(b, c, h, w)


def grid_positions(gh: int, gw: int, device=None) -> torch.Tensor:
    """``(gh·gw, 2)`` of ``(row, col)`` for row-major patch tokens."""
    rows = torch.arange(gh, device=device).repeat_interleave(gw)
    cols = torch.arange(gw, device=device).repeat(gh)
    return torch.stack([rows, cols], dim=-1)


class TimestepEmbedder(nn.Module):
    """``t ∈ [0, 1]`` → ``(B, d_cond)``: sinusoidal features of ``1000·t`` then a 2-layer MLP.

    Spec (DiT's convention):
      * ``features(t)`` → ``(B, freq_dim)``: with ``half = freq_dim // 2`` and
        ``freqs[i] = 10000^(-i / half)`` for ``i = 0..half-1``, ``args = 1000·t[:, None] · freqs``,
        features = ``[cos(args) | sin(args)]`` (cos block first). So ``features(0)`` is
        ``half`` ones followed by ``half`` zeros, and ``features(0.001)[:, 0] = cos(1)``.
      * ``forward(t) = mlp2(silu(mlp1(features(t))))`` with ``mlp1: freq_dim → d_cond``,
        ``mlp2: d_cond → d_cond``.
    """

    def __init__(self, d_cond: int, freq_dim: int = 256, device=None, dtype=None) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp1 = Linear(freq_dim, d_cond, device=device, dtype=dtype)
        self.mlp2 = Linear(d_cond, d_cond, device=device, dtype=dtype)

    def features(self, t: torch.Tensor) -> torch.Tensor:
        """``(B,)`` → ``(B, freq_dim)`` sinusoidal features of ``1000·t`` (see the class spec)."""
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = (t.float() * 1000)[:, None] * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = self.features(t).to(self.mlp1.weight.dtype)
        return self.mlp2(silu(self.mlp1(emb)))


class MultiAxisRoPE(nn.Module):
    """Rotary embedding whose rotation pairs are split across up to three position axes.

    Spec (Qwen2-VL "M-RoPE" shape, Qwen3-VL frequency layout):
      * ``d_head/2`` rotation pairs are divided among three axes with ``sections =
        (n_t, n_h, n_w)`` pairs each (summing to ``d_head/2``). Pair ``k`` rotates by
        ``pos[axis(k)] · inv_freq[k]`` with ``inv_freq[k] = theta^(-2k/d_head)``, the same
        frequencies as 1-D RoPE (``k = 0`` fastest).
      * ``interleaved=True`` (default) assigns axes round-robin over ``k`` — t, h, w, t, h,
        w, ... skipping an axis once its quota is used — so EVERY axis gets high and low
        frequencies. ``interleaved=False`` is Qwen2-VL's original layout: contiguous
        blocks ``[t | h | w]`` in frequency order, which hands the width axis only the
        slowest frequencies (wavelengths of hundreds of tokens) so neighbouring columns
        are nearly indistinguishable. Qwen3-VL ("Interleaved-MRoPE") switched for this reason.
      * ``forward(x, pos_ids)``: ``x: (..., N, d_head)``, ``pos_ids: (..., N, 3)`` integer
        positions per axis. Pairs are the interleaved ``(x[..., 0::2], x[..., 1::2])``
        convention used by ``modules.RotaryPositionalEmbedding``.
      * Text tokens use the same index on all three axes, so when every token is text the
        result equals ordinary 1-D RoPE exactly, for either shared-ladder layout (tested).
      * ``per_axis=True`` is the OTHER family (FLUX ``EmbedND`` with ``axes_dim=[16,56,56]``,
        CogVideoX, Wan, HunyuanVideo): axis ``a`` owns a contiguous slice of ``n_a`` pairs and
        gets its OWN full ladder ``inv_freq = theta^(-j/n_a)``, ``j = 0..n_a-1`` — i.e. a complete
        1-D RoPE of head dim ``2·n_a`` per axis, so every axis has the fastest frequency 1.
        Here the text-token reduction to 1-D RoPE no longer holds (the ladders differ).
    """

    def __init__(self, theta: float, d_head: int, sections: tuple[int, int, int], interleaved: bool = True,
                 per_axis: bool = False) -> None:
        super().__init__()
        assert sum(sections) == d_head // 2, "sections must sum to d_head/2 pairs"
        self.theta, self.d_head, self.sections, self.interleaved, self.per_axis = theta, d_head, sections, interleaved, per_axis
        inv_freq = 1.0 / theta ** (torch.arange(0, d_head, 2).float() / d_head)   # (d_head/2,): one shared ladder
        if per_axis:   # FLUX-style: a separate full ladder per axis over its own slice of pairs
            inv_freq = torch.cat([1.0 / theta ** (torch.arange(n).float() / n) for n in sections])
            axis = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(sections)])
        elif interleaved:
            remaining, order, i = list(sections), [], 0
            while len(order) < d_head // 2:
                a = i % 3
                if remaining[a] > 0:
                    order.append(a)
                    remaining[a] -= 1
                i += 1
            axis = torch.tensor(order, dtype=torch.long)
        else:
            axis = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(sections)])
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("axis", axis, persistent=False)

    def forward(self, x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
        pos = pos_ids.to(torch.float32)[..., self.axis]           # (..., N, d_head/2): position per pair
        angles = pos * self.inv_freq                               # broadcast over the pair axis
        cos, sin = angles.cos(), angles.sin()
        while cos.dim() < x.dim():                                 # insert a heads axis if needed
            cos, sin = cos.unsqueeze(-3), sin.unsqueeze(-3)
        x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
        return out.to(x.dtype)


class Attention(nn.Module):
    """Bidirectional multi-head self-attention with multi-axis RoPE and a key-padding mask.

    ``forward(x (B, N, d), pos_ids (B, N, 3), key_mask (B, N) bool | None)``: keys where
    ``key_mask`` is False are never attended (padding / dropped text). No causal mask: a
    diffusion transformer denoises every token with full context. ``fused=True`` routes
    through ``F.scaled_dot_product_attention`` (identical math, fused kernel); ``False``
    uses the assignment's ``scaled_dot_product_attention`` — the tests check both agree.
    """

    def __init__(self, d_model: int, n_heads: int, rope: MultiAxisRoPE, device=None, dtype=None,
                 fused: bool = True) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.fused = fused
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.o_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.rope = rope

    def forward(self, x: torch.Tensor, pos_ids: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        h = self.n_heads
        q = self.q_proj(x).view(b, n, h, d // h).transpose(1, 2)   # B h N dh
        k = self.k_proj(x).view(b, n, h, d // h).transpose(1, 2)
        v = self.v_proj(x).view(b, n, h, d // h).transpose(1, 2)
        q = self.rope(q, pos_ids[:, None])                           # pos_ids broadcast over heads
        k = self.rope(k, pos_ids[:, None])
        mask = None
        if key_mask is not None and not bool(key_mask.all()):
            mask = key_mask[:, None, None, :].expand(b, 1, n, n)     # (B, 1, Nq, Nk): True = may attend
        if self.fused:
            # Same math as modules.scaled_dot_product_attention, but PyTorch's fused kernel
            # (flash / memory-efficient attention): no (N x N) score matrix in HBM.
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = scaled_dot_product_attention(q, k, v, mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, d))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``x · (1 + scale) + shift`` with per-sample ``(B, d)`` shift/scale broadcast over tokens."""
    return x * (1 + scale[:, None]) + shift[:, None]


class DiTBlock(nn.Module):
    """adaLN-Zero Transformer block (Peebles & Xie 2023).

    Spec:
      * ``adaLN = Linear(d_cond, 6·d_model)`` with **zero-initialised weight**, applied to
        ``silu(c)`` → ``shift_a, scale_a, gate_a, shift_f, scale_f, gate_f``.
      * ``x = x + gate_a ⊙ Attn(modulate(RMSNorm(x), shift_a, scale_a))``
      * ``x = x + gate_f ⊙ FFN(modulate(RMSNorm(x), shift_f, scale_f))``
      * At initialisation every gate is 0, so the block is the identity: a deep DiT starts
        as a stack of identities and each block "switches on" during training. (The
        norms' gains stay learnable; adaLN supplies the conditional affine.)
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, d_cond: int, rope: MultiAxisRoPE,
                 device=None, dtype=None) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = Attention(d_model, n_heads, rope, device=device, dtype=dtype)
        self.norm2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)
        self.adaLN = Linear(d_cond, 6 * d_model, device=device, dtype=dtype)
        nn.init.zeros_(self.adaLN.weight)

    def forward(self, x: torch.Tensor, c: torch.Tensor, pos_ids: torch.Tensor,
                key_mask: torch.Tensor | None = None) -> torch.Tensor:
        sa, ca, ga, sf, cf, gf = self.adaLN(silu(c)).chunk(6, dim=-1)
        x = x + ga[:, None] * self.attn(modulate(self.norm1(x), sa, ca), pos_ids, key_mask)
        x = x + gf[:, None] * self.ffn(modulate(self.norm2(x), sf, cf))
        return x


class MMDiTBlock(nn.Module):
    """(optional) Dual-stream block, the SD3 / FLUX "MMDiT" design (Esser et al. 2024, §2.3).

    Spec: two DiTBlock-sized weight sets, ``txt`` for the first ``n_text`` tokens and ``img``
    for the rest (reference + target). Each stream has its own ``norm1, norm2, ffn, adaLN``
    and its own ``q/k/v/o`` projections; the ONLY shared operation is attention: the two
    streams' ``q, k, v`` are concatenated along the sequence, attended jointly (with RoPE
    and the key mask exactly as in ``Attention``), split back, and projected by each
    stream's own ``o_proj``.
      * ``forward(x, c, pos_ids, key_mask, n_text)``: ``x[:, :n_text]`` is the text stream.
      * With both streams holding identical weights the block equals ``DiTBlock`` exactly
        (tested); with zero-initialised adaLN it is the identity (tested).
    Why it is optional: it doubles block parameters for the text path; single-stream
    sharing (OmniGen, FLUX's single blocks, this module's default) is the smaller design
    and the one the rest of the handout trains.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, d_cond: int, rope: MultiAxisRoPE,
                 device=None, dtype=None) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.rope = rope
        self.txt = DiTBlock(d_model, n_heads, d_ff, d_cond, rope, device=device, dtype=dtype)
        self.img = DiTBlock(d_model, n_heads, d_ff, d_cond, rope, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, c: torch.Tensor, pos_ids: torch.Tensor,
                key_mask: torch.Tensor | None = None, n_text: int = 0) -> torch.Tensor:
        b, n, d = x.shape
        h = self.n_heads
        parts = []
        for blk, sl in ((self.txt, slice(0, n_text)), (self.img, slice(n_text, n))):
            sa, ca, ga, sf, cf, gf = blk.adaLN(silu(c)).chunk(6, dim=-1)
            xs = x[:, sl]
            u = modulate(blk.norm1(xs), sa, ca)
            a = blk.attn
            q = a.q_proj(u).view(b, -1, h, d // h).transpose(1, 2)
            k = a.k_proj(u).view(b, -1, h, d // h).transpose(1, 2)
            v = a.v_proj(u).view(b, -1, h, d // h).transpose(1, 2)
            parts.append((xs, q, k, v, (ga, sf, cf, gf), blk))
        q = self.rope(torch.cat([p[1] for p in parts], dim=2), pos_ids[:, None])
        k = self.rope(torch.cat([p[2] for p in parts], dim=2), pos_ids[:, None])
        v = torch.cat([p[3] for p in parts], dim=2)
        mask = None
        if key_mask is not None and not bool(key_mask.all()):
            mask = key_mask[:, None, None, :].expand(b, 1, n, n)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, n, d)
        outs, start = [], 0
        for xs, _, _, _, (ga, sf, cf, gf), blk in parts:
            m = xs.shape[1]
            y = xs + ga[:, None] * blk.attn.o_proj(out[:, start:start + m])
            y = y + gf[:, None] * blk.ffn(modulate(blk.norm2(y), sf, cf))
            outs.append(y)
            start += m
        return torch.cat(outs, dim=1)


class FinalLayer(nn.Module):
    """``RMSNorm → modulate(shift, scale from adaLN) → Linear(d_model, out_dim)``, both the
    adaLN and the output projection zero-initialised so the network predicts ``v = 0`` at
    init (the sampler then leaves ``x_1`` untouched, a safe starting point)."""

    def __init__(self, d_model: int, d_cond: int, out_dim: int, device=None, dtype=None) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model, device=device, dtype=dtype)
        self.adaLN = Linear(d_cond, 2 * d_model, device=device, dtype=dtype)
        self.out = Linear(d_model, out_dim, device=device, dtype=dtype)
        nn.init.zeros_(self.adaLN.weight)
        nn.init.zeros_(self.out.weight)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN(silu(c)).chunk(2, dim=-1)
        return self.out(modulate(self.norm(x), shift, scale))


# --------------------------------------------------------------------------- #
# §3  In-context multimodal conditioning
# --------------------------------------------------------------------------- #

TYPE_TEXT, TYPE_REF, TYPE_TARGET = 0, 1, 2


@dataclass
class ImgGenConfig:
    image_size: int = 64
    patch: int = 4
    in_channels: int = 3          # target image
    ref_channels: int = 4         # reference image RGB + 1 mask channel
    vocab_size: int = 10000
    max_text_len: int = 32
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1024
    d_cond: int = 384
    rope_theta: float = 10000.0
    rope_sections: tuple[int, int, int] | None = None  # pairs per (t, h, w); default ≈ (1/4, 3/8, 3/8)
    rope_interleaved: bool = True  # Qwen3-VL frequency layout; False = Qwen2-VL contiguous blocks
    dual_stream: bool = False      # optional: SD3/FLUX-style MMDiTBlock (separate text / image weights)

    @property
    def grid(self) -> int:
        return self.image_size // self.patch

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def sections(self) -> tuple[int, int, int]:
        if self.rope_sections is not None:
            return self.rope_sections
        pairs = self.d_head // 2
        n_t = pairs // 4
        n_h = (pairs - n_t) // 2
        return (n_t, n_h, pairs - n_t - n_h)


def build_position_ids(text_len: int, grid: int, batch: int, device=None) -> torch.Tensor:
    """M-RoPE position ids ``(B, L + G² + G², 3)`` for ``[text | reference | target]``.

    Spec:
      * Text token ``i`` → ``(i, i, i)``.
      * Reference patch ``(r, c)`` → ``(L, L + r, L + c)``: the image occupies ONE temporal
        slot right after the text and spreads over the two spatial axes.
      * Target patch ``(r, c)`` → ``(L + G, L + G + r, L + G + c)``: offset by ``G = grid``
        on every axis so no target position coincides with a reference position — the
        reference and the target share spatial coordinates relative to their own origins
        (pixel (r, c) of each image has the same (h, w) offset), which is what lets
        attention line the two images up spatially.
    """
    text = torch.arange(text_len, device=device)[:, None].expand(text_len, 3)
    g = grid_positions(grid, grid, device=device)                       # (G², 2)
    ref = torch.stack([torch.full_like(g[:, 0], text_len), text_len + g[:, 0], text_len + g[:, 1]], -1)
    off = text_len + grid
    tgt = torch.stack([torch.full_like(g[:, 0], off), off + g[:, 0], off + g[:, 1]], -1)
    pos = torch.cat([text, ref, tgt], dim=0)
    return pos[None].expand(batch, -1, -1)


class InContextDiT(nn.Module):
    """One transformer over ``[text tokens | reference-image patches | noisy target patches]``.

    Spec:
      * Embeddings: ``text_embed`` (vocab → d), ``ref_in = Linear(p²·ref_channels, d)``,
        ``tgt_in = Linear(p²·in_channels, d)``, ``type_embed(3, d)`` added by modality,
        learned ``null_text (d,)`` and ``null_ref (d,)`` vectors for dropped conditions.
      * ``build_sequence(x_t, text_ids, text_mask, ref, drop_text, drop_ref)`` →
        ``(h, key_mask, pos)`` with ``h: (B, L + 2G², d)``, ``key_mask: (B, L + 2G²)`` bool,
        ``pos: (B, L + 2G², 3)`` from ``build_position_ids``. Segment order
        ``[text | reference | target]``:
          - text: ``text_embed(text_ids)``; where ``drop_text[b]`` every text slot is replaced
            by ``null_text`` and the key mask keeps ONLY slot 0 (elsewhere it is ``text_mask``);
          - reference: ``ref_in(patchify(ref))``; where ``drop_ref[b]`` every reference token
            becomes ``null_ref``; keys always kept;
          - target: ``tgt_in(patchify(x_t))``; keys always kept;
          - then add ``type_embed`` (0 = text, 1 = reference, 2 = target) to every token.
        ``drop_text`` / ``drop_ref`` default to all-False when ``None``.
      * ``forward(x_t, t, text_ids, text_mask, ref, drop_text, drop_ref)``: ``build_sequence``,
        run the adaLN-Zero blocks conditioned on ``TimestepEmbedder(t)``, apply ``FinalLayer``
        to the TARGET tokens only (the last ``G²``), and ``unpatchify`` to a velocity
        ``(B, C, H, W)``.
      * Text and reference tokens are "clean" context: they receive no noise, no loss, and
        attend bidirectionally like everything else. Modality is told apart by the type
        embedding and by the position offsets, not by masking.
    """

    def __init__(self, cfg: ImgGenConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        p, d = cfg.patch, cfg.d_model
        self.text_embed = Embedding(cfg.vocab_size, d, device=device, dtype=dtype)
        self.ref_in = Linear(p * p * cfg.ref_channels, d, device=device, dtype=dtype)
        self.tgt_in = Linear(p * p * cfg.in_channels, d, device=device, dtype=dtype)
        self.type_embed = Embedding(3, d, device=device, dtype=dtype)
        self.null_text = nn.Parameter(torch.zeros(d, device=device, dtype=dtype))
        self.null_ref = nn.Parameter(torch.zeros(d, device=device, dtype=dtype))
        self.t_embed = TimestepEmbedder(cfg.d_cond, device=device, dtype=dtype)
        self.rope = MultiAxisRoPE(cfg.rope_theta, cfg.d_head, cfg.sections(), cfg.rope_interleaved)
        Block = MMDiTBlock if cfg.dual_stream else DiTBlock
        self.blocks = nn.ModuleList(
            Block(d, cfg.n_heads, cfg.d_ff, cfg.d_cond, self.rope, device=device, dtype=dtype)
            for _ in range(cfg.n_layers))
        self.final = FinalLayer(d, cfg.d_cond, p * p * cfg.in_channels, device=device, dtype=dtype)

    def build_sequence(self, x_t: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor, ref: torch.Tensor,
                       drop_text: torch.Tensor | None = None, drop_ref: torch.Tensor | None = None
                       ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assemble ``[text | reference | target]`` → ``(h, key_mask, pos)``; see the class spec."""
        cfg = self.cfg
        b, L = text_ids.shape
        G = cfg.grid
        dev = x_t.device
        if drop_text is None:
            drop_text = torch.zeros(b, dtype=torch.bool, device=dev)
        if drop_ref is None:
            drop_ref = torch.zeros(b, dtype=torch.bool, device=dev)

        # text
        txt = self.text_embed(text_ids)                                            # (B, L, d)
        null_txt = self.null_text.to(txt.dtype).expand(b, L, -1)
        txt = torch.where(drop_text[:, None, None], null_txt, txt)
        keep_first = torch.zeros(L, dtype=torch.bool, device=dev)
        keep_first[0] = True
        text_keys = torch.where(drop_text[:, None], keep_first[None].expand(b, L), text_mask)
        # reference
        r = self.ref_in(patchify(ref, cfg.patch))                                  # (B, G², d)
        r = torch.where(drop_ref[:, None, None], self.null_ref.to(r.dtype).expand_as(r), r)
        # target
        x = self.tgt_in(patchify(x_t, cfg.patch))                                  # (B, G², d)

        types = torch.cat([torch.full((L,), TYPE_TEXT), torch.full((G * G,), TYPE_REF),
                           torch.full((G * G,), TYPE_TARGET)]).to(dev)
        h = torch.cat([txt, r, x], dim=1) + self.type_embed(types)[None]
        key_mask = torch.cat([text_keys, torch.ones(b, 2 * G * G, dtype=torch.bool, device=dev)], dim=1)
        pos = build_position_ids(L, G, b, device=dev)
        return h, key_mask, pos

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor,
                ref: torch.Tensor, drop_text: torch.Tensor | None = None,
                drop_ref: torch.Tensor | None = None) -> torch.Tensor:
        cfg = self.cfg
        h, key_mask, pos = self.build_sequence(x_t, text_ids, text_mask, ref, drop_text, drop_ref)
        c = self.t_embed(t)
        L = text_ids.shape[1]
        for blk in self.blocks:
            h = blk(h, c, pos, key_mask, L) if cfg.dual_stream else blk(h, c, pos, key_mask)
        n_tgt = cfg.grid * cfg.grid
        out = self.final(h[:, -n_tgt:], c)                                         # target tokens only
        return unpatchify(out, cfg.patch, cfg.in_channels, cfg.image_size, cfg.image_size)


# --------------------------------------------------------------------------- #
# §4  Classifier-free guidance
# --------------------------------------------------------------------------- #


def drop_conditions(batch: int, p_text: float, p_ref: float, generator: torch.Generator | None = None,
                    device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent Bernoulli drop masks for the text and the reference (training-time CFG).
    Dropping each independently also teaches the model text-only and reference-only
    conditionals, which is what makes T2I and unconditional guidance available later."""
    dt = torch.rand(batch, generator=generator, device=device) < p_text
    dr = torch.rand(batch, generator=generator, device=device) < p_ref
    return dt, dr


def cfg_velocity(model: InContextDiT, x_t: torch.Tensor, t: torch.Tensor, text_ids: torch.Tensor,
                 text_mask: torch.Tensor, ref: torch.Tensor, scale: float,
                 drop_ref_uncond: bool = True, drop_ref_cond: torch.Tensor | None = None) -> torch.Tensor:
    """``v = v_uncond + scale · (v_cond - v_uncond)``.

    ``v_cond`` uses the given text and reference (``drop_ref_cond`` lets a T2I sample keep
    the reference dropped in the conditional branch too). ``v_uncond`` drops the text and,
    if ``drop_ref_uncond``, the reference. ``scale == 1`` MUST return ``v_cond`` exactly
    (no second forward, no floating-point round trip) — tested.
    """
    b = x_t.shape[0]
    dr_c = drop_ref_cond if drop_ref_cond is not None else torch.zeros(b, dtype=torch.bool, device=x_t.device)
    v_c = model(x_t, t, text_ids, text_mask, ref, drop_text=None, drop_ref=dr_c)
    if scale == 1.0:
        return v_c
    ones = torch.ones(b, dtype=torch.bool, device=x_t.device)
    v_u = model(x_t, t, text_ids, text_mask, ref, drop_text=ones, drop_ref=ones if drop_ref_uncond else dr_c)
    return v_u + scale * (v_c - v_u)


@torch.no_grad()
def sample(model: InContextDiT, text_ids: torch.Tensor, text_mask: torch.Tensor, ref: torch.Tensor,
           steps: int = 50, scale: float = 1.0, method: str = "euler", generator: torch.Generator | None = None,
           drop_ref: torch.Tensor | None = None, x1: torch.Tensor | None = None) -> torch.Tensor:
    """Generate target images in ``[-1, 1]`` from noise given text and a reference.

    ``drop_ref`` (``(B,)`` bool) marks T2I rows whose reference is absent. Output is
    clamped to ``[-1, 1]``.
    """
    cfg = model.cfg
    b = text_ids.shape[0]
    dev = text_ids.device
    if x1 is None:
        x1 = torch.randn(b, cfg.in_channels, cfg.image_size, cfg.image_size, generator=generator, device=dev)

    def v_fn(x, t):
        return cfg_velocity(model, x, t, text_ids, text_mask, ref, scale, drop_ref_cond=drop_ref)

    integrator = euler_sample if method == "euler" else heun_sample
    return integrator(v_fn, x1, steps).clamp(-1, 1)


# --------------------------------------------------------------------------- #
# §5  Tasks: colorization, inpainting, text-to-image
# --------------------------------------------------------------------------- #

TASKS = ("colorize", "inpaint", "t2i")


def to_gray(img: torch.Tensor) -> torch.Tensor:
    """Luma ``0.299 R + 0.587 G + 0.114 B`` replicated to 3 channels (input/output in [-1, 1])."""
    w = torch.tensor([0.299, 0.587, 0.114], device=img.device, dtype=img.dtype).view(1, 3, 1, 1)
    return (img * w).sum(1, keepdim=True).expand_as(img)


def random_hole_mask(b: int, h: int, w: int, generator: torch.Generator | None = None, device=None,
                     min_frac: float = 0.3, max_frac: float = 0.6) -> torch.Tensor:
    """``(B, 1, H, W)`` float mask, 1 inside one random axis-aligned rectangle whose side lengths
    are each a uniform fraction in ``[min_frac, max_frac]`` of the image side."""
    mask = torch.zeros(b, 1, h, w, device=device)
    fr = min_frac + (max_frac - min_frac) * torch.rand(b, 2, generator=generator, device=device)
    hh = (fr[:, 0] * h).long().clamp(1, h)
    ww = (fr[:, 1] * w).long().clamp(1, w)
    for i in range(b):
        top = int(torch.randint(0, h - int(hh[i]) + 1, (1,), generator=generator, device=device))
        left = int(torch.randint(0, w - int(ww[i]) + 1, (1,), generator=generator, device=device))
        mask[i, :, top:top + int(hh[i]), left:left + int(ww[i])] = 1.0
    return mask


def make_reference(images: torch.Tensor, task: str, generator: torch.Generator | None = None,
                   mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the 4-channel reference ``(RGB, mask)`` and the ``drop_ref`` flags for a task.

      * ``colorize``: RGB = grayscale of the image, mask = 0.
      * ``inpaint``:  RGB = image with the hole zeroed (mid-gray in [-1, 1]), mask = 1 in the hole.
      * ``t2i``:      RGB = 0, mask = 0, ``drop_ref = True`` (the model sees ``null_ref``).
    The caption is supplied separately; the task is implied by the reference's content.
    """
    b, _, h, w = images.shape
    dev = images.device
    if task == "colorize":
        rgb = to_gray(images)
        m = torch.zeros(b, 1, h, w, device=dev, dtype=images.dtype)
        drop = torch.zeros(b, dtype=torch.bool, device=dev)
    elif task == "inpaint":
        m = (mask if mask is not None else random_hole_mask(b, h, w, generator, dev)).to(images.dtype)
        rgb = images * (1 - m)
        drop = torch.zeros(b, dtype=torch.bool, device=dev)
    elif task == "t2i":
        rgb = torch.zeros_like(images)
        m = torch.zeros(b, 1, h, w, device=dev, dtype=images.dtype)
        drop = torch.ones(b, dtype=torch.bool, device=dev)
    else:
        raise ValueError(task)
    return torch.cat([rgb, m], dim=1), drop


def copy_baseline(ref: torch.Tensor, task: str) -> torch.Tensor:
    """The prediction you get for free from the reference alone — what the model must beat.

      * ``colorize``: the grayscale image itself (as RGB).
      * ``inpaint``: the reference with the hole filled by the mean colour of the visible pixels.
    """
    rgb, m = ref[:, :3], ref[:, 3:4]
    if task == "colorize":
        return rgb
    if task == "inpaint":
        vis = 1 - m
        mean = (rgb * vis).sum((2, 3), keepdim=True) / vis.sum((2, 3), keepdim=True).clamp_min(1)
        return rgb * vis + mean * m
    raise ValueError(task)


# --------------------------------------------------------------------------- #
# §6  Evaluation
# --------------------------------------------------------------------------- #


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-image PSNR in dB for images in ``[-1, 1]``, computed on the ``[0, 1]`` scale:
    ``10 log10(1 / MSE)``. A constant offset of 0.2 in ``[-1, 1]`` units is 0.1 in ``[0, 1]``,
    so ``psnr(a, a + 0.2) == 20``."""
    mse = (((a + 1) / 2 - (b + 1) / 2) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


def _gaussian_window(size: int, sigma: float, device, dtype) -> torch.Tensor:
    x = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]        # (1, 1, k, k)


def ssim(a: torch.Tensor, b: torch.Tensor, window: int = 7, sigma: float = 1.5) -> torch.Tensor:
    """Per-image mean SSIM for images in ``[-1, 1]``.

    Spec: map both to ``[0, 1]``; local means/variances/covariance by a ``window×window``
    Gaussian filter (``sigma``) applied per channel with no padding (valid convolution);
    ``c1 = 0.01², c2 = 0.03²`` (dynamic range 1); SSIM map
    ``(2 μ_a μ_b + c1)(2 cov + c2) / ((μ_a² + μ_b² + c1)(var_a + var_b + c2))`` averaged over
    channels and positions. ``ssim(a, a) == 1``."""
    a, b = (a + 1) / 2, (b + 1) / 2
    c = a.shape[1]
    w = _gaussian_window(window, sigma, a.device, a.dtype).expand(c, 1, -1, -1)
    mu_a = F.conv2d(a, w, groups=c)
    mu_b = F.conv2d(b, w, groups=c)
    var_a = F.conv2d(a * a, w, groups=c) - mu_a ** 2
    var_b = F.conv2d(b * b, w, groups=c) - mu_b ** 2
    cov = F.conv2d(a * b, w, groups=c) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return s.flatten(1).mean(1)


def pixel_features(images: torch.Tensor, pool: int = 8) -> torch.Tensor:
    """``(B, 3·pool·pool)`` features: images area-pooled to ``pool×pool``. Deliberately crude —
    this measures colour / layout statistics, not semantics. Say so when you report it."""
    return F.adaptive_avg_pool2d(images, pool).flatten(1)


def frechet_distance(feats_a: torch.Tensor, feats_b: torch.Tensor) -> float:
    """Fréchet distance between Gaussians fitted to two feature sets:
    ``|μ_a - μ_b|² + Tr(Σ_a + Σ_b - 2 (Σ_a Σ_b)^{1/2})``. The matrix square root is computed
    through the eigendecomposition of the symmetric product ``Σ_a^{1/2} Σ_b Σ_a^{1/2}``."""
    fa, fb = feats_a.double(), feats_b.double()
    mu_a, mu_b = fa.mean(0), fb.mean(0)
    ca, cb = torch.cov(fa.T), torch.cov(fb.T)

    def sqrtm_psd(m):
        vals, vecs = torch.linalg.eigh(m)
        return (vecs * vals.clamp_min(0).sqrt()) @ vecs.T

    sa = sqrtm_psd(ca)
    inner = sqrtm_psd(sa @ cb @ sa)
    return float(((mu_a - mu_b) ** 2).sum() + torch.trace(ca + cb - 2 * inner))


def to_uint8(img: torch.Tensor) -> torch.Tensor:
    """``[-1, 1]`` float ``(B, C, H, W)`` → ``uint8 (B, H, W, C)``."""
    return ((img.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu()


def save_sample_sheet(path: str, rows: list[dict], upscale: int = 2) -> None:
    """Write a PNG where each row is ``[reference | generated | ground truth]`` with the caption
    underneath. ``rows``: dicts with ``ref, gen, gt`` as ``(C, H, W)`` tensors in [-1, 1] and
    ``caption`` str. Uses PIL's default font (no external assets)."""
    from PIL import Image, ImageDraw

    if not rows:
        return
    h, w = rows[0]["gen"].shape[-2:]
    hs, ws = h * upscale, w * upscale
    text_h = 14
    sheet = Image.new("RGB", (3 * ws + 4 * 4, len(rows) * (hs + text_h + 6)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        y = i * (hs + text_h + 6)
        for j, key in enumerate(("ref", "gen", "gt")):
            img = row[key]
            if img.shape[0] == 4:          # reference: draw RGB, tint the hole red
                rgb, m = img[:3], img[3:4]
                img = rgb * (1 - m) + torch.tensor([1.0, -1.0, -1.0]).view(3, 1, 1) * m
            arr = to_uint8(img[None])[0].numpy()
            sheet.paste(Image.fromarray(arr).resize((ws, hs), Image.NEAREST), (4 + j * (ws + 4), y))
        draw.text((4, y + hs + 1), row["caption"][:90], fill=(0, 0, 0))
    sheet.save(path)


class EMA:
    """Exponential moving average of a model's parameters — standard in diffusion training
    because the raw weights' sample quality oscillates step to step.

    Spec: ``update(model, step)`` uses the effective decay
    ``min(decay, (1 + step) / (10 + step))`` so early on the shadow tracks the live weights
    closely and the random initialisation is flushed out quickly. Without this warm-up a
    decay of 0.9995 leaves ``0.9995^2500 ≈ 29%`` of the init in the shadow at step 2500 —
    and since the zero-initialised head predicts ``v = 0``, that mixture samples pure noise
    while the live model is already fine. (We hit exactly this; the test pins it.)
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    def effective_decay(self, step: int | None) -> float:
        if step is None:
            return self.decay
        return min(self.decay, (1 + step) / (10 + step))

    @torch.no_grad()
    def update(self, model: nn.Module, step: int | None = None) -> None:
        d = self.effective_decay(step)
        for ps, pm in zip(self.shadow.parameters(), model.parameters()):
            ps.lerp_(pm.detach(), 1 - d)

    def state_dict(self):
        return self.shadow.state_dict()
