"""Text + image (+ video prefix) → video generation with a video DiT and flow matching.

Reference solution for ``modules/05_video/README.md``. Every idea is lifted from Sora / CogVideoX /
Wan / Hunyuan-Video style models (in-context text as in CogVideoX; flow matching as in Wan and
HunyuanVideo; Wan-I2V's mask-channel conditioning; pixels instead of their 3-D VAE latents),
shrunk to a synthetic Moving-MNIST world so that every
test has an exact oracle:

  §1  MovingMNIST          deterministic clip generator + text descriptions (the "dataset")
  §2  patchify / 3D RoPE   spatio-temporal patches; rotary dims split across (t, h, w); M-RoPE ids
  §3  VideoDiT             bidirectional blocks from the repo's Linear/RMSNorm/SwiGLU, adaLN-Zero
  §4  flow matching        x_t = (1-t) x0 + t ε, velocity loss, logit-normal t, Euler / Heun
  §5  conditioning         in-context text tokens, clean (noise-free) frames, CFG on text
  §6  evaluation           PSNR / SSIM vs the exact future, centroid direction vs the text
  §7  autoregressive time  chunked continuation (diffusion-forcing flavour)

Only the model's building blocks come from ``nano_everything.core.modules`` (``Linear``,
``Embedding``, ``RMSNorm``, ``SwiGLU``, ``silu``, ``RotaryPositionalEmbedding`` for the
reduction test, ``Tokenizer``); attention is re-implemented here because it must be
bidirectional and carry 3-D rotary positions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nano_everything.core.modules import Embedding, Linear, RMSNorm, SwiGLU, Tokenizer, silu

# --------------------------------------------------------------------------- #
# §1  Moving MNIST with text
# --------------------------------------------------------------------------- #

DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]  # (dy, dx)
SPEEDS = (1, 2)
TEXT_LEN = 24  # fixed length of the tokenised description (pad = eos)


def load_mnist(root: str) -> tuple[np.ndarray, np.ndarray]:
    """Raw IDX files → ``images (N, 28, 28) uint8``, ``labels (N,) int64``."""
    with open(f"{root}/train-images-idx3-ubyte", "rb") as f:
        images = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 28, 28)
    with open(f"{root}/train-labels-idx1-ubyte", "rb") as f:
        labels = np.frombuffer(f.read(), dtype=np.uint8, offset=8).astype(np.int64)
    return images, labels


def direction_words(dy: int, dx: int) -> str:
    words = []
    if dy < 0:
        words.append("up")
    elif dy > 0:
        words.append("down")
    if dx < 0:
        words.append("left")
    elif dx > 0:
        words.append("right")
    return " and ".join(words)


def describe(labels: list[int], dirs: list[tuple[int, int]], speeds: list[int], bounced: list[bool]) -> str:
    """``"a 3 moves up and right quickly and bounces, a 7 moves down slowly."``

    Direction words describe the *initial* velocity; "and bounces" is appended if the digit
    hits a wall inside the clip; speed 1 → "slowly", speed 2 → "quickly".
    """
    parts = []
    for lab, (dy, dx), sp, b in zip(labels, dirs, speeds, bounced):
        s = f"a {lab} moves {direction_words(dy, dx)} {'slowly' if sp == 1 else 'quickly'}"
        if b:
            s += " and bounces"
        parts.append(s)
    return ", ".join(parts) + "."


@dataclass
class Clip:
    labels: list[int]
    dirs: list[tuple[int, int]]      # initial (dy, dx) signs per digit
    speeds: list[int]
    starts: list[tuple[int, int]]    # initial top-left (y, x) per digit
    bounced: list[bool]
    text: str


class MovingMNIST:
    """Deterministic Moving-MNIST clips with text.

    ``frame_size`` square frames, ``num_frames`` frames, 1..``max_digits`` digits of size
    ``digit_size`` (MNIST resized with antialiasing), each with velocity
    ``speed * (dy, dx)`` for a direction in :data:`DIRECTIONS` and speed in :data:`SPEEDS`,
    reflecting off the walls. Pixels are composited with ``max`` and scaled to [0, 1].

    Spec:
      * ``trajectory(start, dy, dx, speed, n)`` → ``(n, 2)`` integer top-left positions,
        reflecting at 0 and ``frame_size - digit_size`` (exact bounce: overshoot is mirrored),
        plus a bool saying whether any bounce happened.
      * ``sample(n, generator)`` → ``video (n, T, 1, S, S) float32 in [0,1]``, ``list[Clip]``.
        Everything is drawn from ``generator`` so a seeded generator reproduces the batch.
        Starts are chosen so no digit bounces during the first ``SAFE_FRAMES`` steps, which makes
        the caption's direction words an exact oracle for the early motion (§6).
      * ``render(digits (n, D, s, s), positions (n, D, T, 2), present (n, D))`` → video, vectorised
        (one ``scatter_reduce(amax)`` per digit slot; no Python loop over clips or frames).
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, frame_size: int = 32, digit_size: int = 14,
                 num_frames: int = 16, max_digits: int = 2, device: str | torch.device = "cpu") -> None:
        self.S, self.d, self.T, self.max_digits = frame_size, digit_size, num_frames, max_digits
        self.device = torch.device(device)
        imgs = torch.from_numpy(np.array(images, copy=True)).float().div_(255.0)[:, None]  # (N,1,28,28)
        self.digits = F.interpolate(imgs, size=(digit_size, digit_size), mode="bilinear",
                                    antialias=True, align_corners=False)[:, 0].clamp_(0, 1).to(self.device)
        self.labels = torch.from_numpy(np.array(labels, copy=True)).to(self.device)
        self.max_pos = frame_size - digit_size

    def trajectory(self, start: tuple[int, int], dy: int, dx: int, speed: int, n: int) -> tuple[np.ndarray, bool]:
        pos = np.empty((n, 2), dtype=np.int64)
        y, x, vy, vx = start[0], start[1], dy * speed, dx * speed
        bounced = False
        for t in range(n):
            pos[t] = (y, x)
            y, x = y + vy, x + vx
            if y < 0 or y > self.max_pos:
                y = -y if y < 0 else 2 * self.max_pos - y
                vy, bounced = -vy, True
            if x < 0 or x > self.max_pos:
                x = -x if x < 0 else 2 * self.max_pos - x
                vx, bounced = -vx, True
        return pos, bounced

    SAFE_FRAMES = 3  # no bounce during the first SAFE_FRAMES steps → the caption's direction is exact there

    def _safe_start(self, u: np.ndarray, dy: int, dx: int, speed: int) -> tuple[int, int]:
        """Map uniform ``u in [0,1)^2`` to an integer start such that a moving axis does not hit a
        wall within ``SAFE_FRAMES`` steps (margin ``SAFE_FRAMES * speed``); a static axis is free."""
        out = []
        for ui, d in zip(u, (dy, dx)):
            lo, hi = (self.SAFE_FRAMES * speed, self.max_pos - self.SAFE_FRAMES * speed) if d != 0 else (0, self.max_pos)
            assert hi >= lo, "frame too small for a bounce-free start"
            out.append(int(lo + math.floor(ui * (hi - lo + 1))))
        return (out[0], out[1])

    def render(self, digits: torch.Tensor, positions: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        n, D, T = positions.shape[:3]
        S, s = self.S, self.d
        canvas = torch.zeros(n, T, S * S, device=digits.device)
        ar = torch.arange(s, device=digits.device)
        for k in range(D):
            y0, x0 = positions[:, k, :, 0], positions[:, k, :, 1]              # (n, T)
            rows = y0[:, :, None, None] + ar[None, None, :, None]              # (n, T, s, 1)
            cols = x0[:, :, None, None] + ar[None, None, None, :]              # (n, T, 1, s)
            idx = (rows * S + cols).reshape(n, T, s * s)
            vals = (digits[:, k] * present[:, k, None, None].float())[:, None].expand(n, T, s, s).reshape(n, T, s * s)
            canvas.scatter_reduce_(2, idx, vals, reduce="amax")
        return canvas.view(n, T, 1, S, S)

    def sample(self, n: int, generator: torch.Generator | None = None) -> tuple[torch.Tensor, list[Clip]]:
        """``n`` clips → ``(video (n, T, 1, S, S) in [0, 1], list[Clip])``, deterministic given ``generator``.

        Draw order (all with ``generator``, on its device, ``D = max_digits``):
        ``num_digits = randint(1, D + 1, (n,))``, ``idx = randint(0, N, (n, D))`` (which MNIST image),
        ``dir_idx = randint(0, 8, (n, D))`` into ``DIRECTIONS``, ``sp_idx = randint(0, 2, (n, D))`` into
        ``SPEEDS``, ``u_start = rand((n, D, 2))`` → ``_safe_start``. Every slot ``k < D`` consumes its draws
        and gets a trajectory; slots ``k >= num_digits[i]`` are rendered *absent* and are not listed
        in the clip. ``Clip`` holds the present digits in slot order; ``text = describe(...)``.
        """
        g = generator
        dev = self.device
        gdev = g.device if g is not None else dev
        num_digits = torch.randint(1, self.max_digits + 1, (n,), generator=g, device=gdev)
        idx = torch.randint(0, self.digits.shape[0], (n, self.max_digits), generator=g, device=gdev)
        dir_idx = torch.randint(0, len(DIRECTIONS), (n, self.max_digits), generator=g, device=gdev)
        sp_idx = torch.randint(0, len(SPEEDS), (n, self.max_digits), generator=g, device=gdev)
        u_start = torch.rand((n, self.max_digits, 2), generator=g, device=gdev)
        num_digits, idx, dir_idx, sp_idx, u_start = (t.cpu().numpy() for t in (num_digits, idx, dir_idx, sp_idx, u_start))
        positions = np.zeros((n, self.max_digits, self.T, 2), dtype=np.int64)
        clips: list[Clip] = []
        for i in range(n):
            labs, dirs, sps, sts, bns = [], [], [], [], []
            for k in range(self.max_digits):
                dy, dx = DIRECTIONS[dir_idx[i, k]]
                sp = SPEEDS[sp_idx[i, k]]
                start = self._safe_start(u_start[i, k], dy, dx, sp)
                pos, b = self.trajectory(start, dy, dx, sp, self.T)
                positions[i, k] = pos
                if k < num_digits[i]:
                    labs.append(int(self.labels[idx[i, k]]))
                    dirs.append((dy, dx))
                    sps.append(sp)
                    sts.append(start)
                    bns.append(b)
            clips.append(Clip(labs, dirs, sps, sts, bns, describe(labs, dirs, sps, bns)))
        present = torch.from_numpy(np.arange(self.max_digits)[None, :] < num_digits[:, None]).to(dev)
        digits = self.digits[torch.from_numpy(idx).to(dev)]                    # (n, D, s, s)
        video = self.render(digits, torch.from_numpy(positions).to(dev), present)
        return video, clips


class TextCodec:
    """TinyStories BPE tokenizer → fixed-length ids. ``pad_id`` is the eos token; ``mask`` marks real tokens."""

    def __init__(self, vocab_path: str, merges_path: str, text_len: int = TEXT_LEN) -> None:
        self.tok = Tokenizer.from_files(vocab_path, merges_path, special_tokens=["<|endoftext|>"])
        self.pad_id = self.tok.encode("<|endoftext|>")[0]
        self.vocab_size = len(self.tok.vocab)
        self.text_len = text_len

        self._cache: dict[str, list[int]] = {}

    def _encode_one(self, text: str) -> list[int]:
        enc = self._cache.get(text)
        if enc is None:
            enc = self.tok.encode(text)[: self.text_len]
            if len(self._cache) < 500_000:
                self._cache[text] = enc
        return enc

    def encode(self, texts: list[str], device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.full((len(texts), self.text_len), self.pad_id, dtype=torch.long)
        mask = torch.zeros(len(texts), self.text_len, dtype=torch.bool)
        for i, t in enumerate(texts):
            enc = self._encode_one(t)
            ids[i, : len(enc)] = torch.tensor(enc)
            mask[i, : len(enc)] = True
        return ids.to(device), mask.to(device)

    def decode(self, ids: torch.Tensor) -> str:
        return self.tok.decode([int(i) for i in ids if int(i) != self.pad_id])


# --------------------------------------------------------------------------- #
# §2  Patchify and 3-D rotary positions
# --------------------------------------------------------------------------- #


def patchify(video: torch.Tensor, p: int) -> torch.Tensor:
    """``(B, T, C, H, W)`` → ``(B, T*(H/p)*(W/p), C*p*p)``; token order is t-major, then rows, then cols."""
    B, T, C, H, W = video.shape
    x = video.reshape(B, T, C, H // p, p, W // p, p)
    x = x.permute(0, 1, 3, 5, 2, 4, 6)  # B T h w C p p
    return x.reshape(B, T * (H // p) * (W // p), C * p * p)


def unpatchify(tokens: torch.Tensor, p: int, T: int, C: int, H: int, W: int) -> torch.Tensor:
    B = tokens.shape[0]
    x = tokens.reshape(B, T, H // p, W // p, C, p, p).permute(0, 1, 4, 2, 5, 3, 6)
    return x.reshape(B, T, C, H, W)


def video_position_ids(T: int, H: int, W: int, p: int, offset: int = 0, device=None) -> torch.Tensor:
    """``(N, 3)`` integer (t, h, w) ids for the tokens of :func:`patchify`, each axis shifted by ``offset``."""
    t = torch.arange(T, device=device)
    h = torch.arange(H // p, device=device)
    w = torch.arange(W // p, device=device)
    grid = torch.stack(torch.meshgrid(t, h, w, indexing="ij"), dim=-1).reshape(-1, 3)
    return grid + offset


def mrope_position_ids(text_len: int, T: int, H: int, W: int, p: int, device=None) -> torch.Tensor:
    """M-RoPE ids for ``[text ; video]``: text token j → (j, j, j); video tokens → text_len + (t, h, w).

    Equal ids on all three axes make the text part *exactly* standard 1-D RoPE (§2 test), and
    offsetting the video grid by ``text_len`` keeps ids unique across modalities (Qwen2-VL).
    """
    text = torch.arange(text_len, device=device)[:, None].expand(text_len, 3)
    return torch.cat([text, video_position_ids(T, H, W, p, offset=text_len, device=device)], dim=0)


def rope_axes(sections: tuple[int, int, int]) -> torch.Tensor:
    """Which axis (0 = t, 1 = h, 2 = w) rotates each of the ``sum(sections)`` frequency pairs.

    Qwen2-VL's ``mrope_section`` hands out *contiguous* chunks: t takes the first (highest)
    frequencies, w the last (lowest). With ``d_head = 64`` the w pairs then rotate by at most
    ``10000^(-40/64) ≈ 0.003`` rad per patch - an 8-patch-wide frame is positionally invisible on
    that axis, and a video model trained that way never learns to copy a digit sideways (we
    tried). This spreads each axis evenly across the table, Bresenham-style: pair ``i`` goes to the
    axis with the largest *fraction* of its quota still unused, ``(sections[a] - used[a]) / sections[a]``
    (a fraction, not a count), ties broken towards the lower axis index; so
    ``rope_axes((2, 3, 3)) == [0, 1, 2, 1, 2, 0, 1, 2]`` and ``rope_axes((8, 12, 12))`` starts
    ``[0, 1, 2, 1, 2, 0, 1, 2, ...]``. Exactly ``sections[a]`` pairs end up on axis ``a``. Qwen3-VL
    adopted the same idea as "Interleaved-MRoPE"; CogVideoX / Wan / Hunyuan instead build a separate
    geometric ladder per axis (also fine - the only scheme that fails is the shared-table slice).
    """
    used = [0, 0, 0]
    out = []
    for _ in range(sum(sections)):
        share = [(sections[a] - used[a]) / sections[a] if sections[a] else -1.0 for a in range(3)]
        a = max(range(3), key=lambda i: (share[i], -i))
        used[a] += 1
        out.append(a)
    return torch.tensor(out, dtype=torch.long)


class RoPE3D(nn.Module):
    """Rotary embedding whose ``d_head/2`` frequency pairs are split into three groups rotated by
    the t, h and w position ids respectively (``sections`` = pairs per axis, Qwen2-VL's
    ``mrope_section``). Interleaved pairs ``(x[0::2], x[1::2])`` like the repo's 1-D RoPE.

    Spec: ``forward(x (..., N, d), pos (N, 3) or (B, N, 3))``; pair ``i`` uses angle
    ``pos[..., axis[i]] * theta^(-2i/d)`` where ``axis = rope_axes(sections)`` interleaves the
    three axes over the frequency table (each axis gets high *and* low frequencies). With
    ``pos[..., 0] == pos[..., 1] == pos[..., 2]`` this is identical to
    ``RotaryPositionalEmbedding``; with the time ids all equal it is a plain 2-D RoPE over
    (h, w) up to the constant time rotation.
    """

    def __init__(self, d_head: int, sections: tuple[int, int, int], theta: float = 10000.0) -> None:
        super().__init__()
        assert sum(sections) == d_head // 2, "sections must sum to d_head/2 pairs"
        inv_freq = torch.tensor([theta ** (-(2 * i) / d_head) for i in range(d_head // 2)])
        axis = rope_axes(sections)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("axis", axis, persistent=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # pos (..., N, 3) → per-pair position (..., N, d/2) by picking the pair's axis
        p = pos.float()[..., self.axis]                       # (..., N, d/2)
        ang = p * self.inv_freq                                # (..., N, d/2)
        while ang.dim() < x.dim():
            ang = ang.unsqueeze(-3)                            # broadcast over heads
        cos, sin = ang.cos(), ang.sin()
        x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
        return out.to(x.dtype)


# --------------------------------------------------------------------------- #
# §3  Video DiT
# --------------------------------------------------------------------------- #


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal features of ``t in [0, 1]`` → ``(B, dim)``, DiT convention: ``args = 1000 t · f_i`` with
    ``f_i = max_period^(-i / (dim/2))``, output ``[cos(args) | sin(args)]`` (all cosines first). The
    ``× 1000`` matters: without it ``t`` spans one radian on the fastest frequency and the network
    can barely tell noise levels apart."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device).float() / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=-1)


class Attention(nn.Module):
    """Bidirectional multi-head attention with 3-D RoPE on q and k and an optional key-padding mask.

    Spec: ``forward(x (B, N, d_model), pos (N, 3) | (B, N, 3), key_mask (B, N) bool | None)``.
    ``key_mask[b, j] = False`` means no query may attend key ``j`` (padded text); masked *queries* are
    still computed (they attend to the visible keys). Packing: ``self.qkv(x)`` is ``(B, N, 3 · d_model)``
    laid out as ``.view(B, N, 3, h, d_head)`` → ``q, k, v = .unbind(2)`` (q/k/v major, then heads; the
    tests read the weights that way). Order per head: split heads → **QK-norm** (``q_norm`` / ``k_norm``,
    an RMSNorm over ``d_head``) → RoPE → ``F.scaled_dot_product_attention``.

    QK-norm (Dehghani et al. 2023; RMSNorm in SD3, Wan 2.1 and HunyuanVideo, LayerNorm in CogVideoX)
    bounds the attention logits to
    ``|q·k|/sqrt(d) <= sqrt(d) * g_q * g_k``. Without it our run grew logits > 140 by step 3000
    and diverged at step 10k with lr 5e-4 in bf16; resuming the healthy 10k checkpoint at half
    the lr diverged again within 500 steps.
    """

    def __init__(self, d_model: int, num_heads: int, rope: RoPE3D) -> None:
        super().__init__()
        self.h = num_heads
        self.qkv = Linear(d_model, 3 * d_model)
        self.out = Linear(d_model, d_model)
        self.q_norm = RMSNorm(d_model // num_heads)
        self.k_norm = RMSNorm(d_model // num_heads)
        self.rope = rope

    def forward(self, x: torch.Tensor, pos: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, D // self.h).unbind(2)      # (B, N, h, d)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))                          # (B, h, N, d)
        q, k = self.rope(self.q_norm(q), pos), self.rope(self.k_norm(k), pos)
        attn_mask = None if key_mask is None else key_mask[:, None, None, :]     # (B,1,1,N) True = keep
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.out(o.transpose(1, 2).reshape(B, N, D))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale[:, None]) + shift[:, None]


class DiTBlock(nn.Module):
    """adaLN-Zero block: ``x + gate_a ⊙ attn(mod(norm1(x)))``, ``x + gate_f ⊙ ffn(mod(norm2(x)))``.

    Spec: ``self.ada = Linear(d_cond, 6 * d_model)`` producing ``(shift_a, scale_a, gate_a,
    shift_f, scale_f, gate_f)`` from ``silu(c)``; its weight is **zero-initialised**, so at init
    every block is the identity and the whole network outputs its (zero-initialised) head bias:
    the DiT trick that makes deep diffusion transformers train stably.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, d_cond: int, rope: RoPE3D) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = Attention(d_model, num_heads, rope)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.ada = Linear(d_cond, 6 * d_model)
        nn.init.zeros_(self.ada.weight)

    def forward(self, x: torch.Tensor, c: torch.Tensor, pos: torch.Tensor, key_mask: torch.Tensor | None) -> torch.Tensor:
        sa, ca, ga, sf, cf, gf = self.ada(silu(c)).chunk(6, dim=-1)
        x = x + ga[:, None] * self.attn(modulate(self.norm1(x), sa, ca), pos, key_mask)
        x = x + gf[:, None] * self.ffn(modulate(self.norm2(x), sf, cf))
        return x


@dataclass
class VideoDiTConfig:
    frame_size: int = 32
    num_frames: int = 16
    channels: int = 1
    patch: int = 4
    d_model: int = 256
    num_layers: int = 6
    num_heads: int = 4
    d_ff: int = 688
    vocab_size: int = 10000
    text_len: int = TEXT_LEN
    rope_theta: float = 10000.0
    rope_sections: tuple[int, int, int] | None = None  # pairs for (t, h, w); default ≈ (1/4, 3/8, 3/8)

    @property
    def d_head(self) -> int:
        return self.d_model // self.num_heads

    @property
    def tokens_per_frame(self) -> int:
        return (self.frame_size // self.patch) ** 2

    @property
    def num_video_tokens(self) -> int:
        return self.num_frames * self.tokens_per_frame

    def sections(self) -> tuple[int, int, int]:
        if self.rope_sections is not None:
            return self.rope_sections
        pairs = self.d_head // 2
        t = pairs // 4
        h = (pairs - t) // 2
        return (t, h, pairs - t - h)


class VideoDiT(nn.Module):
    """Sequence = ``[text tokens ; video patch tokens]`` with M-RoPE ids, bidirectional attention,
    adaLN-Zero conditioning on the flow time ``t``. Predicts the velocity for every video patch.

    Spec: ``forward(x_t (B, T, C, S, S), t (B,), text_ids (B, L), text_mask (B, L) bool,
    clean_mask (B, T) bool | None)`` → ``(B, T, C, S, S)``. A **mask channel** (1 where the
    frame is given clean, else 0) is concatenated to ``x_t`` before patchify, so video tokens
    are ``Linear((C+1)*p*p, d)`` — Wan-I2V's recipe (condition latents + a binary mask concatenated);
    CogVideoX-I2V concatenates a zero-padded first-frame latent with no mask and SVD a per-frame
    conditioning latent plus CLIP, also without a mask. Pixels stand in for VAE latents here. Text tokens: ``Embedding``; time:
    ``timestep_embedding → Linear → silu → Linear``; final layer: adaLN (shift, scale from
    ``silu(c)``, zero-init) then ``Linear(d, C*p*p)`` zero-init, applied to video tokens only.
    Key mask = ``[text_mask ; ones]``.
    """

    def __init__(self, cfg: VideoDiTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        C, p, d = cfg.channels, cfg.patch, cfg.d_model
        self.patch_embed = Linear((C + 1) * p * p, d)  # +1: clean-frame mask channel
        self.text_embed = Embedding(cfg.vocab_size, d)
        self.t1 = Linear(256, d)
        self.t2 = Linear(d, d)
        self.rope = RoPE3D(cfg.d_head, cfg.sections(), cfg.rope_theta)
        self.blocks = nn.ModuleList(DiTBlock(d, cfg.num_heads, cfg.d_ff, d, self.rope) for _ in range(cfg.num_layers))
        self.norm_out = RMSNorm(d)
        self.ada_out = Linear(d, 2 * d)
        self.head = Linear(d, C * p * p)
        nn.init.zeros_(self.ada_out.weight)
        nn.init.zeros_(self.head.weight)
        pos = mrope_position_ids(cfg.text_len, cfg.num_frames, cfg.frame_size, cfg.frame_size, p)
        self.register_buffer("pos", pos, persistent=False)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor,
                clean_mask: torch.Tensor | None = None) -> torch.Tensor:
        cfg = self.cfg
        B, T, C, S, _ = x_t.shape
        if clean_mask is None:
            clean_mask = torch.zeros(B, T, dtype=torch.bool, device=x_t.device)
        m = clean_mask.to(x_t.dtype).view(B, T, 1, 1, 1).expand(B, T, 1, S, S)
        vid = self.patch_embed(patchify(torch.cat([x_t, m], dim=2), cfg.patch))  # (B, Nv, d)
        txt = self.text_embed(text_ids)                                           # (B, L, d)
        x = torch.cat([txt, vid], dim=1)
        c = self.t2(silu(self.t1(timestep_embedding(t, 256))))                   # (B, d)
        key_mask = torch.cat([text_mask, torch.ones(B, vid.shape[1], dtype=torch.bool, device=x.device)], dim=1)
        for blk in self.blocks:
            x = blk(x, c, self.pos, key_mask)
        v = x[:, text_ids.shape[1]:]
        shift, scale = self.ada_out(silu(c)).chunk(2, dim=-1)
        v = self.head(modulate(self.norm_out(v), shift, scale))
        return unpatchify(v, cfg.patch, T, C, S, S)


# --------------------------------------------------------------------------- #
# §4  Flow matching
# --------------------------------------------------------------------------- #


def sample_t_logit_normal(n: int, generator: torch.Generator | None = None, device=None,
                          mean: float = 0.0, std: float = 1.0) -> torch.Tensor:
    """``t = sigmoid(N(mean, std))`` (SD3): concentrates training on mid-range noise levels."""
    z = torch.randn(n, generator=generator, device=generator.device if generator is not None else device)
    return torch.sigmoid(z * std + mean).to(device)


def to_flow(x: torch.Tensor) -> torch.Tensor:
    """Pixels in [0, 1] → flow space [-1, 1]. Diffusion/flow models want zero-centred data whose
    scale matches the unit-variance noise; sparse [0, 1] digits (mean ≈ 0.04) train far slower."""
    return x * 2.0 - 1.0


def from_flow(z: torch.Tensor) -> torch.Tensor:
    return ((z + 1.0) / 2.0).clamp(0.0, 1.0)


def interpolate(x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """``x_t = (1 - t) x0 + t eps`` with ``t`` broadcast over ``(B, T, C, H, W)``; t = 1 is pure noise."""
    tt = t.view(-1, *([1] * (x0.dim() - 1)))
    return (1 - tt) * x0 + tt * eps


def flow_matching_loss(model: VideoDiT, x0: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor,
                       clean_mask: torch.Tensor, generator: torch.Generator | None = None,
                       t: torch.Tensor | None = None, eps: torch.Tensor | None = None) -> torch.Tensor:
    """Velocity-matching loss. ``x0`` is in pixel space [0, 1] and is mapped with :func:`to_flow`
    first. ``clean_mask (B, T)``: frames given as conditioning — they enter the model
    noise-free (``x_t = x0`` there) and are excluded from the loss. Target is ``eps - x0`` (=
    d x_t / dt, in flow space). Returns the mean squared error over generated frames only.
    """
    x0 = to_flow(x0)
    B, T = x0.shape[:2]
    if t is None:
        t = sample_t_logit_normal(B, generator, device=x0.device)
    if eps is None:
        eps = torch.randn(x0.shape, generator=generator, device=generator.device if generator is not None else x0.device).to(x0.device)
    x_t = interpolate(x0, eps, t)
    cm = clean_mask.view(B, T, 1, 1, 1)
    x_t = torch.where(cm, x0, x_t)
    v = model(x_t, t, text_ids, text_mask, clean_mask=clean_mask)
    target = eps - x0
    err = ((v - target) ** 2).mean(dim=(2, 3, 4))                               # (B, T)
    gen = ~clean_mask
    return (err * gen).sum() / gen.sum().clamp_min(1)


@torch.no_grad()
def predict_velocity(model: VideoDiT, x: torch.Tensor, t: torch.Tensor, text_ids: torch.Tensor,
                     text_mask: torch.Tensor, guidance: float = 1.0,
                     clean_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Classifier-free guidance on the text: ``v_u + g (v_c - v_u)`` where ``v_u`` masks every text
    token (the clean frames stay in both branches). ``guidance == 1`` runs a single conditional
    pass (bit-identical to no guidance)."""
    if guidance == 1.0:
        return model(x, t, text_ids, text_mask, clean_mask=clean_mask)
    v_c = model(x, t, text_ids, text_mask, clean_mask=clean_mask)
    v_u = model(x, t, text_ids, torch.zeros_like(text_mask), clean_mask=clean_mask)
    return v_u + guidance * (v_c - v_u)


@torch.no_grad()
def sample(model: VideoDiT, text_ids: torch.Tensor, text_mask: torch.Tensor, cond_video: torch.Tensor,
           clean_mask: torch.Tensor, steps: int = 32, guidance: float = 1.0, method: str = "euler",
           generator: torch.Generator | None = None) -> torch.Tensor:
    """Reverse flow from t = 1 to 0 in flow space; ``cond_video`` is in pixel space and the result
    is returned in pixel space. Clean frames (``clean_mask``) are reset to the conditioning
    after every step so the generated frames always see the exact conditioning, and are
    copied from ``cond_video`` bit-for-bit at the end. ``method`` is ``"euler"`` (1 NFE/step) or
    ``"heun"`` (2 NFE/step, second order): predict ``v`` at ``t``, take the Euler step to ``t_next``,
    re-impose the clean frames *there too*, predict ``v2`` at ``t_next`` and average,
    ``x_next = x - dt (v + v2) / 2``. The **last** step (``t_next == 0``) is a plain Euler step: the
    model is never trained at ``t = 0`` and the oracle velocity ``(x_t - x0)/t`` is undefined there.
    Time grid: ``linspace(1, 0, steps + 1)``.
    """
    B, T = clean_mask.shape
    dev = cond_video.device
    pixels = cond_video
    cond_video = to_flow(cond_video)
    x = torch.randn(cond_video.shape, generator=generator, device=generator.device if generator is not None else dev).to(dev)
    cm = clean_mask.view(B, T, 1, 1, 1)
    x = torch.where(cm, cond_video, x)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    for i in range(steps):
        t_cur, t_next = ts[i], ts[i + 1]
        dt = t_cur - t_next
        tb = t_cur.expand(B)
        v = predict_velocity(model, x, tb, text_ids, text_mask, guidance, clean_mask)
        x_next = x - dt * v
        if method == "heun" and t_next > 0:
            x_next = torch.where(cm, cond_video, x_next)
            v2 = predict_velocity(model, x_next, t_next.expand(B), text_ids, text_mask, guidance, clean_mask)
            x_next = x - dt * 0.5 * (v + v2)
        x = torch.where(cm, cond_video, x_next)
    return torch.where(cm, pixels, from_flow(x))


# --------------------------------------------------------------------------- #
# §5  Conditioning helpers (training-time dropout)
# --------------------------------------------------------------------------- #


def make_clean_mask(B: int, T: int, num_clean: torch.Tensor | int, device=None) -> torch.Tensor:
    """``clean_mask[b, :num_clean[b]] = True`` — the first frames are given (0 = unconditional)."""
    if isinstance(num_clean, int):
        num_clean = torch.full((B,), num_clean, device=device)
    return torch.arange(T, device=device)[None] < num_clean.to(device)[:, None]


def apply_condition_dropout(text_mask: torch.Tensor, clean_mask: torch.Tensor, p_text: float, p_frames: float,
                            generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """With prob ``p_text`` hide the whole caption (mask all tokens); with prob ``p_frames`` drop the
    clean frames (generate everything). Independent per sample. Enables CFG and unconditional use."""
    B = text_mask.shape[0]
    gdev = generator.device if generator is not None else text_mask.device
    drop_t = (torch.rand(B, generator=generator, device=gdev) < p_text).to(text_mask.device)
    drop_f = (torch.rand(B, generator=generator, device=gdev) < p_frames).to(text_mask.device)
    return text_mask & ~drop_t[:, None], clean_mask & ~drop_f[:, None]


# --------------------------------------------------------------------------- #
# §6  Evaluation with exact oracles
# --------------------------------------------------------------------------- #


def psnr(a: torch.Tensor, b: torch.Tensor, frames: torch.Tensor | None = None) -> torch.Tensor:
    """Per-clip PSNR (dB) over the selected frames (default all). Inputs in [0, 1]."""
    if frames is not None:
        a, b = a[:, frames], b[:, frames]
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


def ssim(a: torch.Tensor, b: torch.Tensor, window: int = 7) -> torch.Tensor:
    """Per-clip mean SSIM with a uniform ``window`` (Wang et al. constants, data range 1)."""
    B, T, C, H, W = a.shape
    x, y = a.reshape(B * T, C, H, W), b.reshape(B * T, C, H, W)
    k = torch.ones(C, 1, window, window, device=a.device) / window ** 2
    mu_x, mu_y = F.conv2d(x, k, groups=C), F.conv2d(y, k, groups=C)
    sxx = F.conv2d(x * x, k, groups=C) - mu_x ** 2
    syy = F.conv2d(y * y, k, groups=C) - mu_y ** 2
    sxy = F.conv2d(x * y, k, groups=C) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.reshape(B, -1).mean(1)


def centroid(video: torch.Tensor) -> torch.Tensor:
    """Intensity-weighted (y, x) centroid per frame: ``(B, T, 2)``."""
    B, T, C, H, W = video.shape
    w = video.sum(2).clamp_min(1e-6)                                            # (B, T, H, W)
    ys = torch.arange(H, device=video.device).float()
    xs = torch.arange(W, device=video.device).float()
    cy = (w.sum(3) * ys).sum(2) / w.sum((2, 3))
    cx = (w.sum(2) * xs).sum(2) / w.sum((2, 3))
    return torch.stack([cy, cx], dim=-1)


def motion_direction(video: torch.Tensor, k: int = 3, dead_zone: float = 0.5) -> torch.Tensor:
    """Sign of the centroid displacement from frame 0 to frame ``k``: ``(B, 2)`` in {-1, 0, 1}.
    Displacements smaller than ``dead_zone`` pixels count as 0 (no motion on that axis)."""
    c = centroid(video)
    d = c[:, k] - c[:, 0]
    return torch.where(d.abs() < dead_zone, torch.zeros_like(d), d.sign()).long()


def direction_accuracy(video: torch.Tensor, clips: list[Clip], k: int = 3) -> float:
    """Fraction of single-digit clips whose generated motion over the first ``k`` frames matches
    the (dy, dx) the caption asked for. Multi-digit clips are skipped (centroid is ambiguous)."""
    pred = motion_direction(video, k)
    hits, n = 0, 0
    for i, c in enumerate(clips):
        if len(c.labels) != 1:
            continue
        n += 1
        hits += int(pred[i, 0].item() == c.dirs[0][0] and pred[i, 1].item() == c.dirs[0][1])
    return hits / max(n, 1)


def repeat_last_frame_baseline(cond_video: torch.Tensor, clean_mask: torch.Tensor) -> torch.Tensor:
    """Baseline continuation: copy the last clean frame forward."""
    B, T = clean_mask.shape
    last = clean_mask.long().sum(1) - 1                                        # index of last clean frame
    out = cond_video.clone()
    for b in range(B):
        out[b, last[b] + 1:] = cond_video[b, last[b]]
    return out


# --------------------------------------------------------------------------- #
# §7  Autoregressive-in-time generation
# --------------------------------------------------------------------------- #


@torch.no_grad()
def sample_autoregressive(model: VideoDiT, text_ids: torch.Tensor, text_mask: torch.Tensor, cond_video: torch.Tensor,
                          num_cond: int, chunk: int, steps: int = 32, guidance: float = 1.0,
                          generator: torch.Generator | None = None) -> torch.Tensor:
    """Generate ``chunk`` frames at a time, each chunk conditioned on everything before it (the
    previous chunk becomes clean context). Frames past the current chunk are *also* kept noisy
    and discarded, so this reuses :func:`sample` with a growing clean mask — the simplest
    "diffusion forcing"-style scheme; the real thing uses per-frame noise levels."""
    B, T = cond_video.shape[:2]
    video = cond_video.clone()
    done = num_cond
    while done < T:
        cm = make_clean_mask(B, T, done, device=video.device)
        out = sample(model, text_ids, text_mask, video, cm, steps, guidance, "euler", generator)
        nxt = min(T, done + chunk)
        video[:, done:nxt] = out[:, done:nxt]
        done = nxt
    return video


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #


@dataclass
class EvalReport:
    psnr_model: float
    psnr_repeat_last: float
    ssim_model: float
    ssim_repeat_last: float
    direction_acc: float
    direction_acc_chance: float
    num_clips: int
    extra: dict = field(default_factory=dict)


@torch.no_grad()
def evaluate(model: VideoDiT, data: MovingMNIST, codec: TextCodec, num_clips: int = 64, num_cond: int = 1,
             steps: int = 32, guidance: float = 1.0, seed: int = 1234, device="cpu") -> tuple[EvalReport, torch.Tensor, torch.Tensor, list[Clip]]:
    """Generate continuations for ``num_clips`` held-out clips (fixed seed) and score them."""
    g = torch.Generator(device=data.device).manual_seed(seed)
    video, clips = data.sample(num_clips, g)
    video = video.to(device)
    ids, mask = codec.encode([c.text for c in clips], device)
    cm = make_clean_mask(num_clips, data.T, num_cond, device)
    gen = torch.Generator(device=device).manual_seed(seed + 1)
    out = sample(model, ids, mask, video, cm, steps, guidance, "euler", gen)
    base = repeat_last_frame_baseline(video, cm)
    frames = torch.arange(num_cond, data.T, device=device)
    rep = EvalReport(
        psnr_model=psnr(out, video, frames).mean().item(),
        psnr_repeat_last=psnr(base, video, frames).mean().item(),
        ssim_model=ssim(out[:, num_cond:], video[:, num_cond:]).mean().item(),
        ssim_repeat_last=ssim(base[:, num_cond:], video[:, num_cond:]).mean().item(),
        direction_acc=direction_accuracy(out, clips),
        direction_acc_chance=1.0 / len(DIRECTIONS),
        num_clips=num_clips,
    )
    return rep, out, video, clips
