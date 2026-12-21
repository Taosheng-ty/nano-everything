"""Reference implementation of the CS336 assignment-1 Transformer stack.

Drop-in compatible with ``nano_everything.core.modules`` (same public names, same
parameter/buffer names, same checkpoint keys), but written the way you would
in a production codebase:

* no Python loops over tensors where a vectorised op exists
* in-place, allocation-free optimizer and clipping updates
* GPU-sync-free clipping (no ``if norm > max`` on a device tensor)
* fp32 upcasts where reduced precision loses accuracy (RMSNorm, softmax, RoPE)
* explicit shape comments on every non-trivial tensor

Run the test-suite against this file with::

    python test_with_impl.py reference
"""

from __future__ import annotations

import math
import os
import pickle
from collections.abc import Iterable, Iterator
from typing import IO, BinaryIO

import numpy as np
import regex as re
import torch
import torch.nn as nn
from einops import einsum, rearrange

# --------------------------------------------------------------------------- #
# Basic layers
# --------------------------------------------------------------------------- #


class Linear(nn.Module):
    """``y = x @ W^T`` with no bias. Weight layout ``(out_features, in_features)``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # N(0, 2/(d_in + d_out)) truncated at ±3σ (assignment spec).
        std = math.sqrt(2.0 / (self.in_features + self.out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (..., d_in) @ (d_in, d_out) -> (..., d_out)
        return x @ self.weight.T

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias=False"


class Embedding(nn.Module):
    """Lookup table ``(num_embeddings, embedding_dim)``; row ``i`` is the vector for id ``i``."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # Advanced indexing: (...,) int64 -> (..., embedding_dim)
        return self.weight[token_ids]

    def extra_repr(self) -> str:
        return f"{self.num_embeddings}, {self.embedding_dim}"


class RMSNorm(nn.Module):
    """RMSNorm: ``y = x / sqrt(mean(x², -1) + eps) * g``. No mean-centering, no bias."""

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.float()  # mean of squares needs fp32 headroom in bf16/fp16
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(in_dtype)

    def extra_repr(self) -> str:
        return f"{self.d_model}, eps={self.eps}"


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU / swish: ``x * sigmoid(x)``."""
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    """Gated FFN: ``W2 (SiLU(W1 x) ⊙ W3 x)``. Names w1/w3/w2 match the reference checkpoints."""

    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)  # gate
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)  # up
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)  # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)) * self.w3(x))


class SiLUFFN(nn.Module):
    """Ungated FFN ``W2 SiLU(W1 x)``; ablation baseline for SwiGLU (use d_ff ≈ 4·d_model)."""

    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)))


class RotaryPositionalEmbedding(nn.Module):
    """RoPE over *interleaved* dim pairs ``(x[2k], x[2k+1])``.

    Pair ``k`` at position ``i`` is rotated by ``i * theta^(-2k/d_k)``.
    cos/sin tables are non-persistent fp32 buffers so they follow ``.to(device)``
    but never land in a checkpoint.
    """

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None):
        super().__init__()
        if d_k % 2:
            raise ValueError(f"d_k must be even for RoPE, got {d_k}")
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        # (d_k/2,) inverse frequencies, (max_seq_len,) positions -> (max_seq_len, d_k/2) angles
        inv_freq = theta ** (-torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k)
        pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)
        self.register_buffer("cos_cached", angles.cos(), persistent=False)
        self.register_buffer("sin_cached", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # x: (..., seq, d_k); token_positions: (..., seq) or (seq,)
        cos = self.cos_cached[token_positions]  # (..., seq, d_k/2)
        sin = self.sin_cached[token_positions]
        # Insert singleton dims (e.g. a heads axis) so the tables broadcast against x.
        while cos.dim() < x.dim():
            cos, sin = cos.unsqueeze(-3), sin.unsqueeze(-3)

        x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()  # (..., seq, d_k/2) each
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        # Re-interleave: stack on a new trailing axis then flatten the last two.
        return torch.stack((out1, out2), dim=-1).flatten(-2).to(x.dtype)

    def extra_repr(self) -> str:
        return f"theta={self.theta}, d_k={self.d_k}, max_seq_len={self.max_seq_len}"


# --------------------------------------------------------------------------- #
# Functional pieces
# --------------------------------------------------------------------------- #


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Numerically stable softmax along ``dim``; same shape as input."""
    x = x - x.amax(dim=dim, keepdim=True)  # shift-invariant, prevents exp overflow
    e = x.exp()
    return e / e.sum(dim=dim, keepdim=True)


def cross_entropy(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy. ``inputs``: (..., V) logits, ``targets``: (...) class ids."""
    # -log p_y = logsumexp(z) - z_y ; logsumexp does the max-shift internally.
    lse = torch.logsumexp(inputs, dim=-1)  # (...)
    picked = inputs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (...)
    return (lse - picked).mean()


class AdamW(torch.optim.Optimizer):
    """AdamW (Loshchilov & Hutter 2019) with decoupled weight decay.

    Per parameter at step ``t``::

        m ← β1 m + (1-β1) g          v ← β2 v + (1-β2) g²
        θ ← θ (1 - α λ)              # decoupled decay
        θ ← θ - α · (m / (1-β1^t)) / (sqrt(v / (1-β2^t)) + ε)
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, (beta1, beta2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if not state:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["t"] += 1
                t, m, v = state["t"], state["m"], state["v"]

                m.lerp_(g, 1 - beta1)  # m = β1 m + (1-β1) g, one fused kernel
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)

                # Fold bias correction into scalars instead of materialising m̂, v̂.
                bias1 = 1 - beta1**t
                bias2 = 1 - beta2**t
                step_size = lr / bias1
                denom = (v.sqrt() / math.sqrt(bias2)).add_(eps)

                if wd:
                    p.mul_(1 - lr * wd)
                p.addcdiv_(m, denom, value=-step_size)
        return loss


def get_batch(
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``batch_size`` random windows; returns ``(x, y)`` LongTensors ``(B, T)`` with ``y = x`` shifted by 1."""
    n = len(dataset)
    if n < context_length + 1:
        raise ValueError(f"dataset has {n} tokens; need at least context_length+1={context_length + 1}")
    starts = np.random.randint(0, n - context_length, size=batch_size)  # start ∈ [0, n-T-1]
    idx = starts[:, None] + np.arange(context_length + 1)[None, :]  # (B, T+1) gather indices
    window = torch.from_numpy(np.asarray(dataset[idx], dtype=np.int64))  # one fancy-index read (memmap friendly)
    x, y = window[:, :-1], window[:, 1:]
    if isinstance(device, str) and device.startswith("cuda"):
        x, y = x.pin_memory(), y.pin_memory()
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    return x.to(device), y.to(device)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:
    """Serialise model + optimizer state and the iteration counter."""
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "iteration": iteration},
        out,
    )


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """Restore state written by :func:`save_checkpoint`; returns the saved iteration."""
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["iteration"]


@torch.no_grad()
def gradient_clipping(parameters: Iterable[nn.Parameter], max_l2_norm: float, eps: float = 1e-6) -> torch.Tensor:
    """Scale all grads in place so their global L2 norm ≤ ``max_l2_norm``. Returns the pre-clip norm.

    Uses ``clamp(max=1)`` on the scale factor instead of a Python ``if`` so no
    device→host sync is needed; grads already under the limit are multiplied by 1.
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.zeros(())
    # norm of per-tensor norms == global norm, but avoids a giant concat.
    total_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
    clip_coef = (max_l2_norm / (total_norm + eps)).clamp(max=1.0)
    torch._foreach_mul_(grads, clip_coef)
    return total_norm


def lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """Linear warm-up to ``max_lr`` over ``warmup_iters``, cosine decay to ``min_lr`` at ``cosine_cycle_iters``, then flat."""
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    if it >= cosine_cycle_iters:
        return min_learning_rate
    progress = (it - warmup_iters) / max(1, cosine_cycle_iters - warmup_iters)
    return min_learning_rate + 0.5 * (max_learning_rate - min_learning_rate) * (1 + math.cos(math.pi * progress))


def scaled_dot_product_attention(
    Q: torch.Tensor,  # (..., q, d_k)
    K: torch.Tensor,  # (..., k, d_k)
    V: torch.Tensor,  # (..., k, d_v)
    mask: torch.Tensor | None = None,  # (q, k) bool, True = may attend
) -> torch.Tensor:  # (..., q, d_v)
    """``softmax(Q Kᵀ / √d_k) V`` with optional boolean mask (False → probability exactly 0)."""
    scores = einsum(Q, K, "... q d, ... k d -> ... q k") / math.sqrt(Q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = softmax(scores, dim=-1)
    return einsum(attn, V, "... q k, ... k d -> ... q d")


# --------------------------------------------------------------------------- #
# KV cache
# --------------------------------------------------------------------------- #


class LayerKVCache:
    """Cached keys/values for one attention layer: ``k, v`` of shape ``(..., H, T_past, d_head)``.

    ``update`` appends the new positions along the sequence axis and returns
    the full (past + new) tensors to attend over. Concatenation is O(T) per
    step; a production cache would pre-allocate ``(..., H, max_len, d)`` and
    write in place, but this keeps the assignment-scale code readable.
    """

    def __init__(self) -> None:
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

    @property
    def seq_len(self) -> int:
        return 0 if self.k is None else self.k.shape[-2]

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k is None:
            self.k, self.v = k, v
        else:
            self.k = torch.cat([self.k, k], dim=-2)
            self.v = torch.cat([self.v, v], dim=-2)
        return self.k, self.v

    def reset(self) -> None:
        self.k = self.v = None


class KVCache:
    """One :class:`LayerKVCache` per Transformer layer, indexable by layer number."""

    def __init__(self, num_layers: int) -> None:
        self.layers = [LayerKVCache() for _ in range(num_layers)]

    def __getitem__(self, i: int) -> LayerKVCache:
        return self.layers[i]

    @property
    def seq_len(self) -> int:
        return self.layers[0].seq_len if self.layers else 0

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()


# --------------------------------------------------------------------------- #
# Transformer
# --------------------------------------------------------------------------- #


class MultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention with optional RoPE on Q/K and optional KV cache.

    Child names ``q_proj/k_proj/v_proj/output_proj`` match the reference checkpoint keys.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RotaryPositionalEmbedding | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if d_model % num_heads:
            raise ValueError(f"d_model={d_model} not divisible by num_heads={num_heads}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.rope = rope

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
        kv_cache: LayerKVCache | None = None,
    ) -> torch.Tensor:
        # x: (..., T_new, d_model). With a cache, x holds only the *new* tokens and
        # the cache holds K/V for the T_past tokens already processed.
        T_new = x.shape[-2]
        T_past = kv_cache.seq_len if kv_cache is not None else 0

        # Head-major split: rows [h*d_head, (h+1)*d_head) of each projection belong to head h.
        q = rearrange(self.q_proj(x), "... t (h d) -> ... h t d", h=self.num_heads)
        k = rearrange(self.k_proj(x), "... t (h d) -> ... h t d", h=self.num_heads)
        v = rearrange(self.v_proj(x), "... t (h d) -> ... h t d", h=self.num_heads)

        if self.rope is not None:
            if token_positions is None:
                # Absolute positions of the new tokens — RoPE must see T_past offset.
                token_positions = torch.arange(T_past, T_past + T_new, device=x.device)
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)  # rotate BEFORE caching: cached K is position-encoded

        if kv_cache is not None:
            k, v = kv_cache.update(k, v)  # (..., h, T_past + T_new, d_head)

        # Query i sits at absolute position T_past + i and may attend keys 0..T_past+i.
        # Rectangular (T_new, T_total) mask; tril(diagonal=T_past) keeps that band.
        T_total = k.shape[-2]
        causal = torch.ones(T_new, T_total, dtype=torch.bool, device=x.device).tril_(diagonal=T_past)

        out = scaled_dot_product_attention(q, k, v, causal)  # (..., h, T_new, d_head)
        out = rearrange(out, "... h t d -> ... t (h d)")
        return self.output_proj(out)


class TransformerBlock(nn.Module):
    """Pre-norm block (default) or post-norm / no-norm / SiLU-FFN variants for ablations."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope: RotaryPositionalEmbedding | None = None,
        device=None,
        dtype=None,
        no_rmsnorm: bool = False,
        post_norm: bool = False,
        silu_ffn: bool = False,
    ):
        super().__init__()
        self.post_norm = post_norm

        def make_norm() -> nn.Module:
            return nn.Identity() if no_rmsnorm else RMSNorm(d_model, device=device, dtype=dtype)

        self.ln1 = make_norm()
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope, device=device, dtype=dtype)
        self.ln2 = make_norm()
        ffn_cls = SiLUFFN if silu_ffn else SwiGLU
        self.ffn = ffn_cls(d_model, d_ff, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
        kv_cache: LayerKVCache | None = None,
    ) -> torch.Tensor:
        if self.post_norm:
            x = self.ln1(x + self.attn(x, token_positions, kv_cache))
            return self.ln2(x + self.ffn(x))
        x = x + self.attn(self.ln1(x), token_positions, kv_cache)
        return x + self.ffn(self.ln2(x))


class TransformerLM(nn.Module):
    """Decoder-only LM: Embedding → N × TransformerBlock → RMSNorm → Linear (logits)."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float = 10000.0,
        device=None,
        dtype=None,
        no_rmsnorm: bool = False,
        post_norm: bool = False,
        no_rope: bool = False,
        silu_ffn: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers

        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        rope = (
            None
            if no_rope
            else RotaryPositionalEmbedding(rope_theta, d_model // num_heads, context_length, device=device)
        )
        self.layers = nn.ModuleList(
            TransformerBlock(
                d_model, num_heads, d_ff, rope,
                device=device, dtype=dtype,
                no_rmsnorm=no_rmsnorm, post_norm=post_norm, silu_ffn=silu_ffn,
            )
            for _ in range(num_layers)
        )
        self.ln_final = nn.Identity() if no_rmsnorm else RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def new_cache(self) -> KVCache:
        return KVCache(self.num_layers)

    def forward(
        self,
        token_ids: torch.Tensor,
        token_positions: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        # (B, T_new) int -> (B, T_new, vocab_size) logits.
        # With kv_cache, token_ids are only the tokens not yet in the cache; the
        # cache is updated in place and positions are offset by cache.seq_len.
        x = self.token_embeddings(token_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, token_positions, kv_cache[i] if kv_cache is not None else None)
        return self.lm_head(self.ln_final(x))

    def num_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    @torch.no_grad()
    def generate(
        self,
        ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 0.9,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """KV-cached autoregressive sampling. ``ids``: (B, T) prompt → (B, T + n) with n ≤ max_new_tokens.

        Prefill: one forward over the prompt fills the cache. Decode: each step
        feeds only the newest token (T_new = 1). Once the cache holds
        ``context_length`` positions the RoPE table is exhausted, so we reset and
        re-prefill on the last ``context_length`` tokens — that reproduces the
        sliding-window semantics of the uncached path exactly, at O(T) per step
        only in that overflow regime.

        Batched rows that hit ``eos_id`` keep emitting ``eos_id`` (they are done);
        generation stops when every row is done or ``max_new_tokens`` is reached.
        """
        was_training = self.training
        self.eval()
        B = ids.shape[0]
        cache = self.new_cache()
        done = torch.zeros(B, dtype=torch.bool, device=ids.device)

        logits = self(ids[:, -self.context_length :], kv_cache=cache)[:, -1]  # prefill
        for _ in range(max_new_tokens):
            next_id = _sample_next(logits, temperature, top_p)  # (B, 1)
            if eos_id is not None:
                next_id = next_id.masked_fill(done[:, None], eos_id)
                done |= next_id[:, 0] == eos_id
            ids = torch.cat([ids, next_id], dim=-1)
            if done.all():
                break
            if cache.seq_len + 1 > self.context_length:
                cache.reset()  # window full → rebuild cache from the last context_length tokens
                logits = self(ids[:, -self.context_length :], kv_cache=cache)[:, -1]
            else:
                logits = self(next_id, kv_cache=cache)[:, -1]  # (B, V) from a single new token

        if was_training:
            self.train()
        return ids


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #


def _sample_next(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """(B, V) logits → (B, 1) sampled ids. ``temperature <= 0`` → greedy; ``top_p >= 1`` → no nucleus filter."""
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
        cum = sorted_probs.cumsum(dim=-1)
        # Drop tokens whose *preceding* mass already reaches top_p, so the token
        # that crosses the threshold is kept.
        drop = (cum - sorted_probs) >= top_p
        sorted_probs = sorted_probs.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
        probs = probs / probs.sum(dim=-1, keepdim=True)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def decode(
    model: TransformerLM,
    tokenizer,
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 1.0,
    top_p: float = 0.9,
    eos_token: str = "<|endoftext|>",
    use_cache: bool = True,
) -> str:
    """Generate a completion for ``prompt``; returns prompt + completion (EOS excluded).

    ``use_cache=True`` delegates to :meth:`TransformerLM.generate` (O(1) tokens per
    step). ``use_cache=False`` re-runs the full forward each step — kept as the
    reference path for testing that the cache is exact.
    """
    device = next(model.parameters()).device
    eos_id = tokenizer.encode(eos_token)[0] if eos_token else None
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)  # (1, T)

    if use_cache:
        out = model.generate(ids, max_tokens, temperature, top_p, eos_id)[0].tolist()
        if eos_id is not None and out and out[-1] == eos_id:
            out = out[:-1]
        return tokenizer.decode(out)

    was_training = model.training
    model.eval()
    for _ in range(max_tokens):
        logits = model(ids[:, -model.context_length :])[:, -1, :]  # (1, V) — last position only
        next_id = _sample_next(logits, temperature, top_p)
        if eos_id is not None and next_id.item() == eos_id:
            break
        ids = torch.cat([ids, next_id], dim=-1)
    if was_training:
        model.train()
    return tokenizer.decode(ids[0].tolist())


# --------------------------------------------------------------------------- #
# BPE tokenizer
# --------------------------------------------------------------------------- #

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_PRETOKEN_RE = re.compile(PAT)


class Tokenizer:
    """Byte-level BPE tokenizer.

    ``vocab``: id → bytes.  ``merges``: ordered list of ``(a, b)`` byte pairs.
    Special tokens are split out first and never merged with their neighbours.
    Per-pretoken encodings are memoised, which makes encoding large corpora
    (Zipfian word frequencies) several times faster.
    """

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.special_tokens = list(special_tokens or [])

        # Register any special tokens that are missing from the vocab.
        self._bytes_to_id: dict[bytes, int] = {b: i for i, b in self.vocab.items()}
        for tok in self.special_tokens:
            b = tok.encode("utf-8")
            if b not in self._bytes_to_id:
                new_id = max(self.vocab) + 1 if self.vocab else 0
                self.vocab[new_id] = b
                self._bytes_to_id[b] = new_id

        self._rank: dict[tuple[bytes, bytes], int] = {pair: i for i, pair in enumerate(self.merges)}
        self._cache: dict[bytes, list[int]] = {}

        # Longest-first alternation so overlapping specials (e.g. "<|eot|>" and
        # "<|eot|><|eot|>") resolve to the longest match.
        if self.special_tokens:
            alternation = "|".join(re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True))
            self._special_re: re.Pattern | None = re.compile(f"({alternation})")
        else:
            self._special_re = None

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None,
    ) -> Tokenizer:
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)

    # -- public API --------------------------------------------------------- #

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in self._split_specials(text):
            if self._special_re is not None and piece in self.special_tokens:
                ids.append(self._bytes_to_id[piece.encode("utf-8")])
                continue
            for m in _PRETOKEN_RE.finditer(piece):
                ids.extend(self._encode_pretoken(m.group().encode("utf-8")))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Lazily encode a stream of chunks (e.g. file lines) with O(chunk) memory."""
        for chunk in iterable:
            yield from self.encode(chunk)

    def decode(self, ids: Iterable[int]) -> str:
        # Concatenate raw bytes first, decode once: partial UTF-8 sequences
        # spanning token boundaries are then handled correctly.
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    # -- internals ---------------------------------------------------------- #

    def _split_specials(self, text: str) -> list[str]:
        if self._special_re is None:
            return [text]
        return [p for p in self._special_re.split(text) if p]

    def _encode_pretoken(self, word: bytes) -> list[int]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        parts = self._bpe(word)
        ids = [self._bytes_to_id[p] for p in parts]
        self._cache[word] = ids
        return ids

    def _bpe(self, word: bytes) -> list[bytes]:
        """Apply merges in rank order until no mergeable adjacent pair remains."""
        parts = [bytes([b]) for b in word]
        rank = self._rank
        while len(parts) > 1:
            # Lowest-rank adjacent pair present in this word.
            best = min(zip(parts, parts[1:]), key=lambda pr: rank.get(pr, math.inf))
            if best not in rank:
                break
            a, b = best
            merged = a + b
            out: list[bytes] = []
            i = 0
            while i < len(parts):
                if i < len(parts) - 1 and parts[i] == a and parts[i + 1] == b:
                    out.append(merged)
                    i += 2
                else:
                    out.append(parts[i])
                    i += 1
            parts = out
        return parts


__all__ = [
    "Linear", "Embedding", "RMSNorm", "silu", "SwiGLU", "SiLUFFN",
    "RotaryPositionalEmbedding", "softmax", "cross_entropy", "AdamW",
    "get_batch", "save_checkpoint", "load_checkpoint", "gradient_clipping",
    "lr_cosine_schedule", "scaled_dot_product_attention",
    "LayerKVCache", "KVCache", "MultiHeadSelfAttention", "TransformerBlock",
    "TransformerLM", "decode", "PAT", "Tokenizer",
]
