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
    """Draw ``n`` training timesteps in ``[eps, 1 - eps]``, uniformly or logit-normally (SD3).

    ``"uniform"`` is ``U(eps, 1 - eps)``. ``"logit_normal"`` is ``sigmoid(N(mean, std))``
    clamped to ``[eps, 1 - eps]`` (Esser et al. 2024, §3.1): it concentrates training on
    intermediate noise levels. At ``t ≈ 0`` the network sees ``x_0`` and must predict ``ε``,
    at ``t ≈ 1`` it sees ``ε`` and must predict ``x_0``; either way the target is independent
    of the input, so the irreducible MSE is maximal there and the gradient carries no
    information about the data. Uniform ``t`` spends a large share of every batch there.

    Args:
        n: number of timesteps to draw.
        method: ``"uniform"`` or ``"logit_normal"``.
        generator: optional ``torch.Generator`` for reproducible draws.
        device: device of the returned tensor.
        mean, std: parameters of the normal in logit space (``mean > 0`` shifts mass toward noise).
        eps: ``t`` is kept at least ``eps`` away from both ends (``score_from_velocity`` divides by ``t``).
    Returns:
        ``(n,)`` float tensor of timesteps in ``[eps, 1 - eps]``.
    Steps:
        1. ``"uniform"``: ``t = rand(n)`` then map to ``eps + (1 - 2 eps) t``.
        2. ``"logit_normal"``: ``z = randn(n) * std + mean``, ``t = sigmoid(z).clamp(eps, 1 - eps)``.
        3. Any other ``method`` raises ``ValueError``.
    Pitfalls:
        Pass ``generator`` to every random call or the tests' seeded draws differ.
        ``test_timestep_samplers`` requires fewer than half as many logit-normal samples as
        uniform ones in the tails ``t < 0.05`` or ``t > 0.95``, and ``mean = 1`` to push the
        mean above 0.6.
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
    """The rectified-flow path ``x_t = (1 - t) x_0 + t ε``: a straight line from data to noise.

    ``t = 0`` is clean data, ``t = 1`` is pure noise (eq. 1 of the handout).

    Args:
        x0: ``(B, C, H, W)`` clean images in ``[-1, 1]`` (any trailing shape works).
        eps: ``(B, C, H, W)`` standard normal noise, same shape as ``x0``.
        t: ``(B,)`` timesteps in ``[0, 1]``.
    Returns:
        ``(B, C, H, W)`` the point ``x_t`` on the straight path.
    Steps:
        1. Reshape ``t`` to ``(B, 1, 1, 1)`` with :func:`_bcast` so it broadcasts over ``x0``.
        2. Return ``(1 - t) x_0 + t ε``.
    """
    tt = _bcast(t, x0)
    return (1 - tt) * x0 + tt * eps


def velocity_target(x0: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """The regression target ``v = dx_t/dt = ε - x_0``, constant along the straight path.

    Differentiating ``x_t = (1 - t) x_0 + t ε`` in ``t`` gives ``ε - x_0`` with no ``t`` in it,
    which is why one network output serves every ``t`` and why Euler is exact for a single
    pair (eq. 2).

    Args:
        x0: ``(B, C, H, W)`` clean images.
        eps: ``(B, C, H, W)`` the noise paired with them.
    Returns:
        ``(B, C, H, W)`` the velocity ``ε - x_0``.
    Steps:
        1. Return ``eps - x0``.
    """
    return eps - x0


def x0_from_velocity(x_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Read the clean image off a velocity prediction: ``x_0 = x_t - t v``.

    Since ``x_t = x_0 + t v`` along the path, one Euler step of length ``t`` toward ``t = 0``
    lands on ``x_0`` exactly when ``v`` is exact (eq. 4).

    Args:
        x_t: ``(B, C, H, W)`` noisy images at time ``t``.
        v: ``(B, C, H, W)`` velocity (predicted or exact).
        t: ``(B,)`` timesteps.
    Returns:
        ``(B, C, H, W)`` the implied ``x_0``.
    Steps:
        1. Broadcast ``t`` with :func:`_bcast` and return ``x_t - t v``.
    """
    return x_t - _bcast(t, x_t) * v


def eps_from_velocity(x_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Read the noise off a velocity prediction: ``ε = x_t + (1 - t) v``.

    The other end of the path: stepping forward by ``1 - t`` along ``v`` reaches ``x_1 = ε`` (eq. 4).

    Args:
        x_t: ``(B, C, H, W)`` noisy images at time ``t``.
        v: ``(B, C, H, W)`` velocity.
        t: ``(B,)`` timesteps.
    Returns:
        ``(B, C, H, W)`` the implied ``ε``.
    Steps:
        1. Broadcast ``t`` with :func:`_bcast` and return ``x_t + (1 - t) v``.
    """
    return x_t + (1 - _bcast(t, x_t)) * v


def score_from_velocity(x_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The conditional score ``∇ log p_t(x_t | x_0) = -ε / t`` from a velocity prediction.

    ``p_t(x_t | x_0) = N((1 - t) x_0, t² I)``, so its score at ``x_t`` is ``-(x_t - (1 - t) x_0) / t²
    = -ε / t``. This is the bridge to DDPM and score matching: predicting ``v``, ``ε``, ``x_0``
    or the score are reparameterisations of one another that differ only in loss weighting
    (eq. 4).

    Args:
        x_t: ``(B, C, H, W)`` noisy images at time ``t``.
        v: ``(B, C, H, W)`` velocity.
        t: ``(B,)`` timesteps, strictly positive.
    Returns:
        ``(B, C, H, W)`` the score ``-ε / t``.
    Steps:
        1. Recover ``ε`` with :func:`eps_from_velocity`.
        2. Return ``-ε / t`` with ``t`` broadcast by :func:`_bcast`.
    Pitfalls:
        ``t = 0`` divides by zero; :func:`sample_timesteps` keeps ``t ≥ eps`` for this reason.
    """
    return -eps_from_velocity(x_t, v, t) / _bcast(t, x_t)


def flow_matching_loss(v_pred: torch.Tensor, x0: torch.Tensor, eps: torch.Tensor,
                       mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean squared error between the predicted velocity and ``ε - x_0``, optionally masked.

    The conditional flow-matching objective (eq. 5). ``mask`` restricts the average to the
    positions that count, for example a sub-region of the image; the in-context model's text
    and reference positions never enter because :meth:`InContextDiT.forward` returns a
    velocity for the target image only.

    Args:
        v_pred: ``(B, C, H, W)`` predicted velocity.
        x0: ``(B, C, H, W)`` clean images.
        eps: ``(B, C, H, W)`` the noise that produced ``x_t``.
        mask: ``None`` or a tensor broadcastable to ``v_pred`` with 1 where the loss counts.
    Returns:
        a scalar tensor, the (masked) mean of the squared error.
    Steps:
        1. ``err = (v_pred - velocity_target(x0, eps)) ** 2``.
        2. Without a mask return ``err.mean()``.
        3. With a mask, cast it to ``err``'s dtype, ``expand_as(err)``, and return ``(err * mask).sum() / mask.sum().clamp_min(1)``.
    Pitfalls:
        Divide by the number of *counted* elements after expansion, not by the mask's own
        ``numel``; ``test_loss_and_mask`` passes a ``(B, 1, H, W)`` mask that broadcasts over
        channels.
    """
    err = (v_pred - velocity_target(x0, eps)) ** 2
    if mask is None:
        return err.mean()
    mask = mask.to(err.dtype).expand_as(err)
    return (err * mask).sum() / mask.sum().clamp_min(1)


def optimal_gaussian_velocity(x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The exact velocity field ``E[v | x_t]`` when the data are ``x_0 ~ N(0, I)``.

    ``x_t = (1 - t) x_0 + t ε`` is Gaussian with variance ``σ_t² = (1 - t)² + t²``, and by the
    Gaussian conditioning formula ``E[x_0 | x_t] = (1 - t) x_t / σ_t²`` and
    ``E[ε | x_t] = t x_t / σ_t²``, so ``E[v | x_t] = E[ε | x_t] - E[x_0 | x_t] = (2t - 1) x_t / σ_t²``
    (eq. 6). The tests use it as the oracle a least-squares regressor must approach and as a
    velocity field whose ODE the samplers must integrate to a unit-variance Gaussian.

    Args:
        x_t: any shape, points at which to evaluate the field.
        t: ``(B,)`` timesteps (broadcast over the remaining axes of ``x_t``).
    Returns:
        a tensor shaped like ``x_t``: the optimal velocity at ``(x_t, t)``.
    Steps:
        1. Broadcast ``t`` with :func:`_bcast`.
        2. Return ``(2t - 1) / ((1 - t)² + t²) · x_t``.
    Pitfalls:
        ``test_gaussian_oracle_and_samplers`` regresses ``v`` on ``x_t`` over 200k samples at
        ``t ∈ {0.2, 0.5, 0.8}`` and wants the slope within 0.02 of this formula; at ``t = 0.5``
        the field is identically zero.
    """
    tt = _bcast(t, x_t)
    return (2 * tt - 1) / ((1 - tt) ** 2 + tt ** 2) * x_t


def euler_sample(v_fn, x1: torch.Tensor, steps: int, t_schedule: torch.Tensor | None = None) -> torch.Tensor:
    """Integrate ``dx/dt = v`` from ``t = 1`` (noise ``x1``) down to ``t = 0`` with ``steps`` Euler steps.

    The rectified-flow ODE (eq. 3) runs backwards in ``t``: each update is ``x ← x + (t' - t) v``
    with ``t' < t``. One model call per step. With an exact, ``x``-independent velocity a
    single step lands on ``x_0`` (``test_samplers_are_exact_for_linear_velocity``).

    Args:
        v_fn: callable ``v_fn(x_t, t) -> v`` with ``x_t`` shaped like ``x1`` and ``t`` of shape ``(B,)``.
        x1: ``(B, ...)`` the starting noise.
        steps: number of Euler steps.
        t_schedule: ``(steps + 1,)`` decreasing times from 1 to 0; ``None`` means ``linspace(1, 0, steps + 1)``.
    Returns:
        ``(B, ...)`` the sample at ``t = 0``.
    Steps:
        1. Default ``t_schedule`` to ``torch.linspace(1.0, 0.0, steps + 1)`` on ``x1``'s device.
        2. For ``i`` in ``range(steps)``: ``t, t_next = t_schedule[i], t_schedule[i + 1]``.
        3. ``v = v_fn(x, t.expand(B))``; ``x = x + (t_next - t) * v``.
        4. Return ``x``.
    Pitfalls:
        ``t`` must be passed as a ``(B,)`` tensor, not a Python float: the model's
        :class:`TimestepEmbedder` and the oracle both index it per sample.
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
    """Second-order Heun integrator of the same ODE: predict with Euler, correct with the mean slope.

    Each step evaluates ``v`` twice (eq. 8): once at ``(x, t)``, once at the Euler-predicted
    point ``(x + dt v_1, t')``, and moves by ``dt (v_1 + v_2) / 2``. The last step is plain
    Euler: there is no point evaluating the model at ``t = 0``. At equal model-call budget it
    is much closer to the ODE solution than Euler (``test_gaussian_oracle_and_samplers``
    requires Heun-10 to beat Euler-20 against a 2000-step reference).

    Args:
        v_fn: callable ``v_fn(x_t, t) -> v`` with ``t`` of shape ``(B,)``.
        x1: ``(B, ...)`` the starting noise.
        steps: number of Heun steps (``2 · steps - 1`` model calls).
        t_schedule: ``(steps + 1,)`` decreasing times from 1 to 0; ``None`` means uniform spacing.
    Returns:
        ``(B, ...)`` the sample at ``t = 0``.
    Steps:
        1. Default ``t_schedule`` to ``linspace(1, 0, steps + 1)``.
        2. For each step: ``dt = t_next - t``; ``v1 = v_fn(x, t)``; ``x_pred = x + dt * v1``.
        3. On the last step set ``x = x_pred`` and stop.
        4. Otherwise ``v2 = v_fn(x_pred, t_next)`` and ``x = x + dt * 0.5 * (v1 + v2)``.
        5. Return ``x``.
    Pitfalls:
        For a velocity constant in ``x`` and ``t`` the corrector equals the predictor, so the
        result must still be exact (``test_samplers_are_exact_for_linear_velocity``).
    """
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
    """Cut an image into non-overlapping ``p × p`` patches and flatten each into a token.

    Token ``n = r · (W/p) + c`` holds patch ``(r, c)`` (row-major), flattened with the channel
    moving fastest: ``img[:, :, r p:(r+1) p, c p:(c+1) p]`` reshaped to ``(p, p, C)`` then to
    ``p·p·C`` (eq. 9). This is the DiT / SD3 "patch embed" without the linear layer.

    Args:
        img: ``(B, C, H, W)`` with ``H`` and ``W`` multiples of ``p``.
        p: patch side.
    Returns:
        ``(B, (H/p)(W/p), p·p·C)`` patch tokens in row-major order.
    Steps:
        1. ``reshape`` to ``(B, C, H/p, p, W/p, p)``.
        2. ``permute`` to ``(B, H/p, W/p, p, p, C)``.
        3. ``reshape`` to ``(B, (H/p)(W/p), p·p·C)``.
    Pitfalls:
        ``test_patchify_roundtrip_and_order`` checks element ``[0, 1, 1]`` is ``img[0, 1, 0, 4]``:
        channel is the fastest axis inside a patch, then patch column, then patch row.
    """
    b, c, h, w = img.shape
    assert h % p == 0 and w % p == 0
    x = img.reshape(b, c, h // p, p, w // p, p)        # B C gh p gw p
    x = x.permute(0, 2, 4, 3, 5, 1)                      # B gh gw p p C
    return x.reshape(b, (h // p) * (w // p), p * p * c)


def unpatchify(tokens: torch.Tensor, p: int, c: int, h: int, w: int) -> torch.Tensor:
    """Reassemble patch tokens into an image; the exact inverse of :func:`patchify`.

    Args:
        tokens: ``(B, (H/p)(W/p), p·p·C)`` patch tokens in row-major order.
        p: patch side.
        c: number of channels ``C``.
        h, w: image height and width.
    Returns:
        ``(B, C, H, W)`` the image.
    Steps:
        1. ``reshape`` to ``(B, H/p, W/p, p, p, C)``.
        2. ``permute`` to ``(B, C, H/p, p, W/p, p)``.
        3. ``reshape`` to ``(B, C, H, W)``.
    """
    b = tokens.shape[0]
    x = tokens.reshape(b, h // p, w // p, p, p, c)
    x = x.permute(0, 5, 1, 3, 2, 4)                      # B C gh p gw p
    return x.reshape(b, c, h, w)


def grid_positions(gh: int, gw: int, device=None) -> torch.Tensor:
    """The ``(row, col)`` grid coordinate of every patch token, in the same row-major order as :func:`patchify`.

    Args:
        gh, gw: grid height and width in patches.
        device: device of the result.
    Returns:
        ``(gh · gw, 2)`` long tensor; row ``n`` is ``(n // gw, n % gw)``.
    Steps:
        1. ``rows = arange(gh).repeat_interleave(gw)``.
        2. ``cols = arange(gw).repeat(gh)``.
        3. ``stack([rows, cols], -1)``.
    """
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
        """Sinusoidal features of ``1000 · t``, cos block first (eq. 10).

        With ``half = freq_dim // 2`` and ``freqs[i] = 10000^(-i / half)`` for ``i = 0 … half-1``,
        the features are ``[cos(1000 t · freqs) | sin(1000 t · freqs)]``. The factor 1000 is
        DiT's convention so that ``t ∈ [0, 1]`` spans the same range as DDPM's integer steps.

        Args:
            t: ``(B,)`` timesteps in ``[0, 1]``.
        Returns:
            ``(B, freq_dim)`` float32 features; ``features(0)`` is ``half`` ones then ``half`` zeros.
        Steps:
            1. ``freqs = exp(-log(10000) · arange(half) / half)`` on ``t``'s device, float32.
            2. ``args = (1000 · t.float())[:, None] · freqs[None]``.
            3. Return ``cat([cos(args), sin(args)], -1)``.
        Pitfalls:
            Cos first, then sin (``test_timestep_embedder_features_known_values`` checks
            ``features(0.001)[0] = cos(1)`` and ``features(0.5)[half] = sin(500)``).
        """
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = (t.float() * 1000)[:, None] * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """The conditioning vector ``c = mlp2(silu(mlp1(features(t))))``.

        Args:
            t: ``(B,)`` timesteps in ``[0, 1]``.
        Returns:
            ``(B, d_cond)`` the timestep embedding fed to every adaLN.
        Steps:
            1. ``emb = self.features(t)`` cast to ``mlp1.weight.dtype``.
            2. Return ``self.mlp2(silu(self.mlp1(emb)))``.
        """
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
        """Rotate every pair ``k`` of ``x`` by ``pos[axis(k)] · inv_freq[k]`` (eq. 11).

        ``self.axis[k]`` names the position axis (0 = t, 1 = h, 2 = w) that drives pair ``k``
        and ``self.inv_freq[k]`` its frequency; both are built in ``__init__`` for the three
        layouts (interleaved, contiguous, per-axis). Pairs are the interleaved
        ``(x[..., 0::2], x[..., 1::2])`` of ``modules.RotaryPositionalEmbedding``, so a token
        whose three ids are equal receives exactly 1-D RoPE under either shared-ladder layout.

        Args:
            x: ``(..., N, d_head)`` queries or keys, typically ``(B, h, N, d_head)``.
            pos_ids: ``(..., N, 3)`` integer positions per axis, broadcastable to ``x`` without
                its last dim (``Attention`` passes ``(B, 1, N, 3)`` so it broadcasts over heads).
        Returns:
            ``(..., N, d_head)`` rotated ``x`` in ``x``'s dtype.
        Steps:
            1. ``pos = pos_ids.float()[..., self.axis]`` → ``(..., N, d_head/2)``, the position driving each pair.
            2. ``angles = pos * self.inv_freq``; ``cos, sin = angles.cos(), angles.sin()``.
            3. While ``cos.dim() < x.dim()`` insert a heads axis with ``unsqueeze(-3)``.
            4. Split ``x1, x2 = x[..., 0::2], x[..., 1::2]`` in float32.
            5. ``stack((x1 cos - x2 sin, x1 sin + x2 cos), -1).flatten(-2)`` and cast back to ``x.dtype``.
        Pitfalls:
            Interleaved pairs, not half-split: ``test_multi_axis_rope_reduces_to_1d_for_text``
            compares against the base model's RoPE to 1e-5 on text positions.
        """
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
        """Bidirectional self-attention with multi-axis RoPE on q and k and a key-padding mask.

        No causal mask: a diffusion transformer denoises every token with full context.
        Padded or dropped text slots are removed from the key side only, so they still
        receive an output (which nothing reads) but influence nobody.

        Args:
            x: ``(B, N, d_model)`` the full ``[text | reference | target]`` sequence.
            pos_ids: ``(B, N, 3)`` integer position ids per axis.
            key_mask: ``(B, N)`` bool, True = may be attended, or ``None`` for no masking.
        Returns:
            ``(B, N, d_model)`` after ``o_proj``.
        Steps:
            1. Project ``q, k, v`` and reshape each to ``(B, h, N, d_head)`` (``view`` then ``transpose(1, 2)``).
            2. Rotate ``q`` and ``k`` with ``self.rope(·, pos_ids[:, None])`` (the extra axis broadcasts over heads).
            3. If ``key_mask`` is given and not all True, build ``mask = key_mask[:, None, None, :].expand(B, 1, N, N)``; else ``mask = None``.
            4. ``fused=True``: ``F.scaled_dot_product_attention(q, k, v, attn_mask=mask)``; else ``modules.scaled_dot_product_attention(q, k, v, mask)``.
            5. ``transpose(1, 2).reshape(B, N, d_model)`` and apply ``o_proj``.
        Pitfalls:
            The mask is a *key* mask broadcast over queries, True = attend
            (``test_attention_key_mask_blocks_padded_keys`` changes masked keys and expects
            unchanged outputs at the unmasked positions). Both paths must agree to 1e-4
            (``test_fused_attention_matches_assignment_sdpa``).
        """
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
    """The adaLN affine ``x · (1 + scale) + shift`` with per-sample shift and scale broadcast over tokens.

    The ``1 +`` is what makes a zero-initialised adaLN the identity (eq. 12).

    Args:
        x: ``(B, N, d)`` normalised activations.
        shift: ``(B, d)`` per-sample shift.
        scale: ``(B, d)`` per-sample scale.
    Returns:
        ``(B, N, d)`` modulated activations.
    Steps:
        1. Return ``x * (1 + scale[:, None]) + shift[:, None]``.
    """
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
        """One adaLN-Zero block: gated attention and gated FFN, both modulated by the timestep (eq. 12).

        ``adaLN(silu(c))`` yields six ``(B, d)`` vectors: shift, scale and gate for the attention
        branch, then shift, scale and gate for the FFN branch. With the zero-initialised
        ``adaLN`` every gate is 0 and the block returns ``x`` unchanged.

        Args:
            x: ``(B, N, d_model)`` residual stream.
            c: ``(B, d_cond)`` timestep embedding from :class:`TimestepEmbedder`.
            pos_ids: ``(B, N, 3)`` position ids for RoPE.
            key_mask: ``(B, N)`` bool key mask or ``None``.
        Returns:
            ``(B, N, d_model)`` the updated residual stream.
        Steps:
            1. ``sa, ca, ga, sf, cf, gf = self.adaLN(silu(c)).chunk(6, -1)``.
            2. ``x = x + ga[:, None] * self.attn(modulate(self.norm1(x), sa, ca), pos_ids, key_mask)``.
            3. ``x = x + gf[:, None] * self.ffn(modulate(self.norm2(x), sf, cf))``.
            4. Return ``x``.
        Pitfalls:
            Keep the chunk order of eq. 12 (shift, scale, gate for attention, then for the FFN);
            :class:`MMDiTBlock` must read the same six slots. ``test_adaln_zero_blocks_are_identity_at_init``
            requires exact identity at init and a change once ``adaLN.weight`` is perturbed.
        """
        sa, ca, ga, sf, cf, gf = self.adaLN(silu(c)).chunk(6, dim=-1)
        x = x + ga[:, None] * self.attn(modulate(self.norm1(x), sa, ca), pos_ids, key_mask)
        x = x + gf[:, None] * self.ffn(modulate(self.norm2(x), sf, cf))
        return x


class MMDiTBlock(nn.Module):
    """(optional) Dual-stream block, the SD3 / FLUX "MMDiT" design (Esser et al. 2024, §4).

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
        """Dual-stream block: per-stream adaLN, norms, projections and FFN; one joint attention.

        The text stream is ``x[:, :n_text]`` with the ``txt`` weights, the image stream is the
        rest with the ``img`` weights. Each stream computes its own ``q, k, v`` from its own
        modulated input; the two sets are concatenated along the sequence, rotated, attended
        jointly with the key mask, split back, and each stream applies its own ``o_proj``,
        gate, and FFN branch. With both streams holding the same weights this equals
        :class:`DiTBlock` exactly.

        Args:
            x: ``(B, N, d_model)`` the full sequence, text first.
            c: ``(B, d_cond)`` timestep embedding.
            pos_ids: ``(B, N, 3)`` position ids.
            key_mask: ``(B, N)`` bool or ``None``.
            n_text: number of leading text tokens that belong to the ``txt`` stream.
        Returns:
            ``(B, N, d_model)``.
        Steps:
            1. For ``(blk, sl)`` in ``((self.txt, slice(0, n_text)), (self.img, slice(n_text, N)))``: chunk ``blk.adaLN(silu(c))`` into six, ``u = modulate(blk.norm1(x[:, sl]), shift_a, scale_a)``, and project ``q, k, v`` with ``blk.attn.{q,k,v}_proj`` to ``(B, h, n_s, d_head)``.
            2. Concatenate the two streams' ``q``, ``k``, ``v`` along the token axis; rotate ``q`` and ``k`` with ``self.rope(·, pos_ids[:, None])``.
            3. Build the key mask as in :meth:`Attention.forward` and run ``F.scaled_dot_product_attention``; reshape to ``(B, N, d_model)``.
            4. Split the output back at ``n_text``; for each stream ``y = x_s + gate_a · blk.attn.o_proj(out_s)`` then ``y = y + gate_f · blk.ffn(modulate(blk.norm2(y), shift_f, scale_f))``.
            5. ``cat`` the two streams along the token axis in the original order.
        Pitfalls:
            RoPE must be applied to the *concatenated* q and k with the full ``pos_ids`` (the
            per-stream slices have different positions). ``test_mmdit_dual_stream_block`` ties
            both streams to one perturbed :class:`DiTBlock` and demands agreement to 1e-5.
        """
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
        """``RMSNorm → modulate → Linear`` to the patch output; all zeros at initialisation.

        Args:
            x: ``(B, N, d_model)`` the target tokens' final hidden states.
            c: ``(B, d_cond)`` timestep embedding.
        Returns:
            ``(B, N, out_dim)`` the predicted velocity per patch, ``out_dim = p·p·C``.
        Steps:
            1. ``shift, scale = self.adaLN(silu(c)).chunk(2, -1)``.
            2. Return ``self.out(modulate(self.norm(x), shift, scale))``.
        Pitfalls:
            ``test_adaln_zero_blocks_are_identity_at_init`` uses ``torch.equal`` against zeros:
            both ``adaLN.weight`` and ``out.weight`` are zero at init, so the output must be
            exactly zero, not merely small.
        """
        shift, scale = self.adaLN(silu(c)).chunk(2, dim=-1)
        return self.out(modulate(self.norm(x), shift, scale))


# --------------------------------------------------------------------------- #
# §3  In-context multimodal conditioning
# --------------------------------------------------------------------------- #

TYPE_TEXT, TYPE_REF, TYPE_TARGET = 0, 1, 2


@dataclass
class ImgGenConfig:
    """Shapes of the in-context DiT: image / patch / channel sizes, text length and vocab,
    width, depth, heads, ``d_ff``, timestep-embedding width, RoPE layout and the optional
    dual-stream switch. ``grid`` is ``image_size / patch`` and ``sections()`` splits the
    ``d_head / 2`` rotation pairs as roughly ``(1/4, 3/8, 3/8)`` over ``(t, h, w)``.
    """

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
    """Multi-axis position ids for the ``[text | reference | target]`` sequence (eq. 13).

    Text token ``i`` gets ``(i, i, i)`` (so RoPE reduces to 1-D on text). Reference patch
    ``(r, c)`` gets ``(L, L + r, L + c)``: the image occupies one temporal slot right after the
    text and spreads over the two spatial axes. Target patch ``(r, c)`` gets
    ``(L + G, L + G + r, L + G + c)``: offset by ``G`` on every axis so no target id coincides
    with a reference id, while pixel ``(r, c)`` of both images has the same ``(h, w)`` offset
    from its own origin, which is what lets attention line the two images up spatially.
    This is the Qwen2-VL layout for a text-then-image sequence and FLUX.1 Kontext's
    offset-on-a-virtual-axis trick for the reference.

    Args:
        text_len: ``L``, number of text slots.
        grid: ``G``, patches per side.
        batch: ``B``.
        device: device of the result.
    Returns:
        ``(B, L + 2 G², 3)`` long tensor of ``(t, h, w)`` ids, identical across the batch.
    Steps:
        1. ``text = arange(L)[:, None].expand(L, 3)``.
        2. ``g = grid_positions(G, G)``; ``ref = stack([full(L), L + g[:, 0], L + g[:, 1]], -1)``.
        3. ``off = L + G``; ``tgt = stack([full(off), off + g[:, 0], off + g[:, 1]], -1)``.
        4. ``cat([text, ref, tgt])`` and ``expand`` a leading batch axis.
    Pitfalls:
        ``test_position_ids_layout`` requires every triple to be unique and the reference and
        target spatial ids to differ by exactly ``G``.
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
        """Embed and concatenate ``[text | reference | target]`` with its key mask and position ids.

        Dropped text (``drop_text[b]``) is replaced by the learned ``null_text`` vector at
        every slot and only slot 0 stays a key; dropped references (``drop_ref[b]``) become
        ``null_ref`` at every patch and stay keys. A type embedding (0 text, 1 reference,
        2 target) is added to every token so the model can tell the segments apart.

        Args:
            x_t: ``(B, C, H, W)`` noisy target image.
            text_ids: ``(B, L)`` caption token ids, padded.
            text_mask: ``(B, L)`` bool, True on real caption tokens.
            ref: ``(B, ref_channels, H, W)`` reference image (RGB + mask channel).
            drop_text: ``(B,)`` bool or ``None`` (= no drops).
            drop_ref: ``(B,)`` bool or ``None``.
        Returns:
            ``(h, key_mask, pos)``: ``h`` ``(B, L + 2 G², d_model)``, ``key_mask`` ``(B, L + 2 G²)`` bool,
            ``pos`` ``(B, L + 2 G², 3)`` from :func:`build_position_ids`.
        Steps:
            1. Default ``drop_text`` / ``drop_ref`` to all-False ``(B,)`` bool tensors.
            2. Text: ``txt = text_embed(text_ids)``; ``torch.where(drop_text[:, None, None], null_text, txt)``; ``text_keys = where(drop_text[:, None], keep_first, text_mask)`` with ``keep_first`` True only at slot 0.
            3. Reference: ``r = ref_in(patchify(ref, p))``; ``where(drop_ref[:, None, None], null_ref, r)``.
            4. Target: ``x = tgt_in(patchify(x_t, p))``.
            5. ``h = cat([txt, r, x], 1) + type_embed([0]*L + [1]*G² + [2]*G²)[None]``.
            6. ``key_mask = cat([text_keys, ones(B, 2 G²)], 1)``; ``pos = build_position_ids(L, G, B)``.
        Pitfalls:
            ``test_build_sequence_layout_and_key_mask`` pins each segment's content as
            ``embedding + type_embed`` to 1e-5, the key mask of a dropped caption to exactly
            ``[True, False, …]``, and the images' keys to all True. Cast ``null_text`` /
            ``null_ref`` to the embedding dtype before ``where`` so bf16 training works.
        """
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
        """Predict the velocity of the target image given the caption, the reference and ``t``.

        The whole sequence goes through every block under the timestep embedding; only the
        last ``G²`` tokens (the target) pass through :class:`FinalLayer` and are unpatchified.
        Text and reference tokens are clean context: no noise, no loss.

        Args:
            x_t: ``(B, C, H, W)`` noisy target image at time ``t``.
            t: ``(B,)`` timesteps.
            text_ids: ``(B, L)`` caption ids.
            text_mask: ``(B, L)`` bool caption mask.
            ref: ``(B, ref_channels, H, W)`` reference image.
            drop_text: ``(B,)`` bool or ``None``.
            drop_ref: ``(B,)`` bool or ``None``.
        Returns:
            ``(B, C, H, W)`` the predicted velocity ``v``.
        Steps:
            1. ``h, key_mask, pos = self.build_sequence(...)``; ``c = self.t_embed(t)``.
            2. For each block: ``h = blk(h, c, pos, key_mask, L)`` when ``cfg.dual_stream`` else ``blk(h, c, pos, key_mask)``.
            3. ``out = self.final(h[:, -G²:], c)`` on the target tokens only.
            4. ``unpatchify(out, p, C, H, W)``.
        Pitfalls:
            ``test_model_shapes_and_zero_init`` requires exactly zero output at init;
            ``test_loss_only_depends_on_target_and_conditioning_flows`` requires padded caption
            slots to have no effect (that is the key mask, not a zeroed embedding).
        """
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
    """Independent Bernoulli drop masks for the caption and the reference (training-time CFG).

    Dropping each condition independently teaches one network four conditionals (both,
    text only, reference only, none), which is what makes text-to-image sampling and both
    guidance variants available later from the same weights.

    Args:
        batch: ``B``.
        p_text: probability of dropping the caption of a row.
        p_ref: probability of dropping the reference of a row.
        generator: optional ``torch.Generator``.
        device: device of the masks.
    Returns:
        ``(drop_text, drop_ref)``, two ``(B,)`` bool tensors, True = dropped.
    Steps:
        1. ``drop_text = rand(B) < p_text``.
        2. ``drop_ref = rand(B) < p_ref`` with a fresh draw (independent of the first).
    """
    dt = torch.rand(batch, generator=generator, device=device) < p_text
    dr = torch.rand(batch, generator=generator, device=device) < p_ref
    return dt, dr


def cfg_velocity(model: InContextDiT, x_t: torch.Tensor, t: torch.Tensor, text_ids: torch.Tensor,
                 text_mask: torch.Tensor, ref: torch.Tensor, scale: float,
                 drop_ref_uncond: bool = True, drop_ref_cond: torch.Tensor | None = None) -> torch.Tensor:
    """Classifier-free guidance: ``v = v_uncond + scale · (v_cond - v_uncond)`` (eq. 14).

    ``v_cond`` uses the given caption and reference; ``drop_ref_cond`` marks rows (T2I) whose
    reference is absent in the conditional branch too. ``v_uncond`` always drops the caption
    and, when ``drop_ref_uncond``, the reference as well. ``scale == 1`` returns ``v_cond``
    itself with no second forward pass.

    Args:
        model: an :class:`InContextDiT`.
        x_t: ``(B, C, H, W)`` current sample.
        t: ``(B,)`` timesteps.
        text_ids: ``(B, L)`` caption ids; text_mask: ``(B, L)`` bool.
        ref: ``(B, ref_channels, H, W)`` reference.
        scale: guidance scale ``s`` (1 = no guidance, 0 = unconditional).
        drop_ref_uncond: whether the unconditional branch also drops the reference.
        drop_ref_cond: ``(B,)`` bool or ``None``; rows whose reference is dropped in both branches.
    Returns:
        ``(B, C, H, W)`` the guided velocity.
    Steps:
        1. ``dr_c = drop_ref_cond`` or an all-False ``(B,)`` bool tensor.
        2. ``v_c = model(x_t, t, text_ids, text_mask, ref, drop_text=None, drop_ref=dr_c)``.
        3. If ``scale == 1.0`` return ``v_c`` unchanged.
        4. ``v_u = model(..., drop_text=ones, drop_ref=ones if drop_ref_uncond else dr_c)``.
        5. Return ``v_u + scale * (v_c - v_u)``.
    Pitfalls:
        ``test_cfg_scale_one_is_exactly_conditional_and_drop_masks`` uses ``torch.equal`` at
        ``scale = 1``: do not compute ``v_u + 1.0 · (v_c - v_u)``, which differs in the last bit.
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
    """Generate target images from noise given a caption and a reference, with guidance.

    Wraps :func:`cfg_velocity` into a velocity function and integrates it from ``t = 1`` to
    ``t = 0`` with :func:`euler_sample` or :func:`heun_sample`, then clamps to ``[-1, 1]``.

    Args:
        model: an :class:`InContextDiT` (use the EMA weights for sampling).
        text_ids: ``(B, L)`` caption ids; text_mask: ``(B, L)`` bool.
        ref: ``(B, ref_channels, H, W)`` reference from :func:`make_reference`.
        steps: number of integrator steps.
        scale: guidance scale.
        method: ``"euler"`` or ``"heun"``.
        generator: optional ``torch.Generator`` for the initial noise.
        drop_ref: ``(B,)`` bool or ``None``; True on text-to-image rows (passed as ``drop_ref_cond``).
        x1: ``(B, C, H, W)`` initial noise, or ``None`` to draw it.
    Returns:
        ``(B, C, H, W)`` images in ``[-1, 1]``.
    Steps:
        1. Draw ``x1 = randn(B, C, H, W)`` with ``generator`` unless given.
        2. Define ``v_fn(x, t) = cfg_velocity(model, x, t, text_ids, text_mask, ref, scale, drop_ref_cond=drop_ref)``.
        3. Pick the integrator by ``method`` and run it for ``steps`` from ``x1``.
        4. ``clamp(-1, 1)``.
    Pitfalls:
        The test draws ``x1`` with the same seed and integrates the bare model by hand; with
        ``scale = 1`` your result must match it exactly, so draw the noise before anything else.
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
    """One random axis-aligned rectangular hole per image, as a float mask.

    Each side of the rectangle is an independent uniform fraction in ``[min_frac, max_frac]``
    of the image side; its top-left corner is uniform over the positions where it fits.

    Args:
        b: ``B``; h, w: image height and width.
        generator: optional ``torch.Generator``.
        device: device of the mask.
        min_frac, max_frac: range of the side fractions (default 30% to 60%).
    Returns:
        ``(B, 1, H, W)`` float mask, 1 inside the hole, 0 outside.
    Steps:
        1. ``fr = min_frac + (max_frac - min_frac) · rand(B, 2)``; ``hh = (fr[:, 0] h).long().clamp(1, h)``, same for ``ww``.
        2. For each image draw ``top ∈ [0, h - hh]`` and ``left ∈ [0, w - ww]`` with ``randint``.
        3. Set ``mask[i, :, top:top + hh, left:left + ww] = 1``.
    Pitfalls:
        ``test_make_reference_and_baselines`` checks the hole area is between ``0.3²`` and
        ``0.6²`` of the image on a seeded draw, so keep the draw order above (one ``rand(B, 2)``
        for the two fractions, then ``randint`` for top and left per image) and floor the side
        lengths: your holes are then the reference's holes.
    """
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
    """Build the 4-channel reference ``[RGB | mask]`` and the ``drop_ref`` flags for a task.

    ``colorize``: RGB is the grayscale of the image, mask is 0. ``inpaint``: RGB is the image
    with the hole zeroed (mid-gray in ``[-1, 1]``), mask is 1 inside the hole. ``t2i``: RGB and
    mask are 0 and ``drop_ref`` is True, so the model sees ``null_ref``. Nothing names the
    task to the model: it is implied by the reference's content.

    Args:
        images: ``(B, 3, H, W)`` ground-truth images in ``[-1, 1]``.
        task: ``"colorize"``, ``"inpaint"`` or ``"t2i"``.
        generator: optional ``torch.Generator`` for the random hole.
        mask: ``(B, 1, H, W)`` hole mask to use instead of a random one (inpaint only).
    Returns:
        ``(ref, drop_ref)``: ``ref`` ``(B, 4, H, W)``, ``drop_ref`` ``(B,)`` bool.
    Steps:
        1. ``colorize``: ``rgb = to_gray(images)``, ``m = zeros(B, 1, H, W)``, ``drop = zeros(B, bool)``.
        2. ``inpaint``: ``m = mask`` or ``random_hole_mask(B, H, W, generator)``; ``rgb = images · (1 - m)``; ``drop = zeros``.
        3. ``t2i``: ``rgb = zeros_like(images)``, ``m = zeros``, ``drop = ones(B, bool)``.
        4. Any other task raises ``ValueError``; return ``cat([rgb, m], 1), drop``.
    Pitfalls:
        Match ``images``' dtype for ``m`` and the zeros, or bf16 training concatenates mixed dtypes.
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
    """The prediction you get for free from the reference alone; what the model must beat.

    ``colorize``: the grayscale image itself as RGB (zero chroma). ``inpaint``: the visible
    pixels copied and the hole filled with the per-channel mean of the visible pixels.

    Args:
        ref: ``(B, 4, H, W)`` reference from :func:`make_reference`.
        task: ``"colorize"`` or ``"inpaint"`` (``"t2i"`` has no baseline).
    Returns:
        ``(B, 3, H, W)`` the baseline prediction in ``[-1, 1]``.
    Steps:
        1. Split ``rgb = ref[:, :3]`` and ``m = ref[:, 3:4]``.
        2. ``colorize``: return ``rgb``.
        3. ``inpaint``: ``vis = 1 - m``; ``mean = (rgb · vis).sum((2, 3), keepdim) / vis.sum((2, 3), keepdim).clamp_min(1)``; return ``rgb · vis + mean · m``.
        4. Otherwise raise ``ValueError``.
    Pitfalls:
        The hole must be *filled*, not left at zero: ``test_make_reference_and_baselines``
        compares the hole to the per-channel mean of the visible pixels.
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
    """Per-image peak signal-to-noise ratio in dB, computed on the ``[0, 1]`` scale.

    ``PSNR = 10 log10(1 / MSE)`` with both images mapped from ``[-1, 1]`` to ``[0, 1]`` first. A
    constant offset of 0.2 in ``[-1, 1]`` units is 0.1 in ``[0, 1]``, so ``psnr(a, a + 0.2) = 20``.

    Args:
        a, b: ``(B, C, H, W)`` images in ``[-1, 1]``.
    Returns:
        ``(B,)`` PSNR per image in dB.
    Steps:
        1. Map both to ``[0, 1]`` with ``(x + 1) / 2``.
        2. ``mse = ((a - b) ** 2).flatten(1).mean(1)``.
        3. Return ``10 · log10(1 / mse.clamp_min(1e-10))``.
    Pitfalls:
        ``test_psnr_exact_value`` wants exactly 20 and 40 dB for offsets 0.2 and 0.02, so
        the scale must be ``[0, 1]`` and the peak 1.
    """
    mse = (((a + 1) / 2 - (b + 1) / 2) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


def _gaussian_window(size: int, sigma: float, device, dtype) -> torch.Tensor:
    """Normalised separable ``size × size`` Gaussian filter as a ``(1, 1, k, k)`` conv kernel."""
    x = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]        # (1, 1, k, k)


def ssim(a: torch.Tensor, b: torch.Tensor, window: int = 7, sigma: float = 1.5) -> torch.Tensor:
    """Per-image mean structural similarity (Wang et al. 2004) for images in ``[-1, 1]``.

    Local means, variances and covariance come from a ``window × window`` Gaussian filter of
    width ``sigma`` applied per channel with no padding (valid convolution); the SSIM map is
    ``(2 μ_a μ_b + c1)(2 cov + c2) / ((μ_a² + μ_b² + c1)(σ_a² + σ_b² + c2))`` with
    ``c1 = 0.01²``, ``c2 = 0.03²`` for dynamic range 1 (eq. 15), averaged over channels and
    positions.

    Args:
        a, b: ``(B, C, H, W)`` images in ``[-1, 1]``.
        window: filter side (7).
        sigma: Gaussian width (1.5).
    Returns:
        ``(B,)`` mean SSIM per image; ``ssim(a, a) = 1``.
    Steps:
        1. Map both to ``[0, 1]``; build ``w = _gaussian_window(window, sigma)`` expanded to ``(C, 1, k, k)``.
        2. ``mu_a, mu_b = conv2d(a, w, groups=C), conv2d(b, w, groups=C)``.
        3. ``var_a = conv2d(a·a, w) - mu_a²``, ``var_b`` likewise, ``cov = conv2d(a·b, w) - mu_a mu_b``.
        4. Form the SSIM map with ``c1 = 0.01²``, ``c2 = 0.03²`` and return ``s.flatten(1).mean(1)``.
    Pitfalls:
        ``groups=C`` (per-channel filtering) and no padding; ``test_metrics`` requires
        ``ssim(a, a) = 1`` to 1e-4 and ``ssim(noisy, a) > ssim(-a, a)``.
    """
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
    """Fréchet distance between Gaussians fitted to two feature sets (the FID formula, eq. 16).

    ``d² = |μ_a - μ_b|² + Tr(Σ_a + Σ_b - 2 (Σ_a Σ_b)^{1/2})``. The matrix square root of the
    non-symmetric product is computed as the square root of the symmetric, PSD matrix
    ``Σ_a^{1/2} Σ_b Σ_a^{1/2}``, which has the same trace, through its eigendecomposition.

    Args:
        feats_a: ``(N_a, D)`` features of set A (here :func:`pixel_features`, ``D = 192``).
        feats_b: ``(N_b, D)`` features of set B.
    Returns:
        a Python float, the squared Fréchet distance.
    Steps:
        1. Cast both to float64; ``mu = mean(0)``; ``Σ = torch.cov(feats.T)``.
        2. ``sqrtm(M) = V diag(clamp(λ, 0)^{1/2}) Vᵀ`` from ``torch.linalg.eigh(M)``.
        3. ``sa = sqrtm(Σ_a)``; ``inner = sqrtm(sa Σ_b sa)``.
        4. Return ``float(|mu_a - mu_b|² + trace(Σ_a + Σ_b - 2 inner))``.
    Pitfalls:
        Clamp eigenvalues at 0 before the square root (round-off makes tiny negatives).
        ``test_frechet_distance_sees_covariance`` has equal means and diagonal covariances,
        where the answer is exactly ``Σ_i (σ_{a,i} - σ_{b,i})²``; ``test_metrics`` wants ``< 1e-6``
        for a set against itself.
    """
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
