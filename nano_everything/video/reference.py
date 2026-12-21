"""Text + image (+ video prefix) → video generation with a video DiT and flow matching.

Reference solution for ``modules/05_video/README.md``. Every idea is lifted from Sora / CogVideoX /
Wan / Hunyuan-Video style models (in-context text as in CogVideoX; flow matching as in Wan and
HunyuanVideo; Wan-I2V's mask-channel conditioning; pixels instead of their 3-D VAE latents),
shrunk to a synthetic Moving-MNIST world so that every
test has an exact oracle:

  §1  patchify / 3D RoPE   spatio-temporal patches; rotary pairs split across (t, h, w); M-RoPE ids
  §2  MovingMNIST          deterministic clip generator + text descriptions (the "dataset")
  §3  VideoDiT             bidirectional blocks from the repo's Linear/RMSNorm/SwiGLU, adaLN-Zero
  §4  flow matching        x_t = (1-t) x0 + t ε, velocity loss, logit-normal t, Euler / Heun
  §5  conditioning         in-context text tokens, clean (noise-free) frames, CFG on text
  §6  evaluation           PSNR / SSIM vs the exact future, centroid direction vs the text
  §7  autoregressive time  chunked continuation (diffusion-forcing flavour)

(The code below keeps the data generator first because the model never depends on it; the
handout numbers the sections as above.) Only the model's building blocks come from
``nano_everything.core.modules`` (``Linear``, ``Embedding``, ``RMSNorm``, ``SwiGLU``, ``silu``,
``RotaryPositionalEmbedding`` for the reduction test, ``Tokenizer``); attention is re-implemented
here because it must be bidirectional and carry 3-D rotary positions.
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
# §2  The world: Moving MNIST with captions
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
    """Direction words for an initial velocity sign pair: ``(-1, 1) → "up and right"``.

    The vertical word comes first (``dy < 0`` → "up", ``dy > 0`` → "down"; image rows grow
    downwards), then the horizontal word (``dx < 0`` → "left", ``dx > 0`` → "right"), joined
    by ``" and "``. A zero component contributes no word.

    Args:
        dy: sign of the vertical velocity, in ``{-1, 0, 1}``.
        dx: sign of the horizontal velocity, in ``{-1, 0, 1}``.
    Returns:
        ``"up"``, ``"down and left"``, …; the empty string for ``(0, 0)`` (never drawn).
    Steps:
        1. Start an empty word list; append ``"up"`` or ``"down"`` from the sign of ``dy``.
        2. Append ``"left"`` or ``"right"`` from the sign of ``dx``.
        3. Return ``" and ".join(words)``.
    Pitfalls:
        ``test_description_words`` pins ``direction_words(-1, -1) == "up and left"``: vertical
        first, and no word for a zero component.
    """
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
    """Render a clip's parameters as the template caption: ``"a 3 moves up and right quickly and bounces, a 7 moves down slowly."``

    Direction words describe the *initial* velocity; ``" and bounces"`` is appended when the
    digit hits a wall inside the clip; speed 1 → ``"slowly"``, speed 2 → ``"quickly"``. One
    clause per digit, joined by ``", "``, closed with a period.

    Args:
        labels: digit classes, one per present digit.
        dirs: ``(dy, dx)`` sign pairs, one per digit.
        speeds: 1 or 2, one per digit.
        bounced: whether each digit reflects off a wall within the clip.
    Returns:
        The caption string.
    Steps:
        1. For each digit build ``f"a {label} moves {direction_words(dy, dx)} {'slowly' if speed == 1 else 'quickly'}"``.
        2. Append ``" and bounces"`` when ``bounced`` is true for that digit.
        3. Join the clauses with ``", "`` and append ``"."``.
    Pitfalls:
        ``test_description_words`` compares strings exactly: spaces, the comma-space separator
        and the final period all matter (the tokenizer sees them).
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
    """Parameters of one generated clip: the digits present (in slot order) and its caption."""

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
        """Resize the MNIST digits to ``digit_size`` (antialiased bilinear) and keep them on ``device``.

        ``self.S`` frame size, ``self.d`` digit size, ``self.T`` frames, ``self.max_pos = S - d``
        (the largest top-left coordinate), ``self.digits (N, d, d)`` in [0, 1], ``self.labels (N,)``.
        """
        self.S, self.d, self.T, self.max_digits = frame_size, digit_size, num_frames, max_digits
        self.device = torch.device(device)
        imgs = torch.from_numpy(np.array(images, copy=True)).float().div_(255.0)[:, None]  # (N,1,28,28)
        self.digits = F.interpolate(imgs, size=(digit_size, digit_size), mode="bilinear",
                                    antialias=True, align_corners=False)[:, 0].clamp_(0, 1).to(self.device)
        self.labels = torch.from_numpy(np.array(labels, copy=True)).to(self.device)
        self.max_pos = frame_size - digit_size

    def trajectory(self, start: tuple[int, int], dy: int, dx: int, speed: int, n: int) -> tuple[np.ndarray, bool]:
        """Integer top-left positions of one digit over ``n`` frames, with exact wall reflection.

        The digit moves ``speed · (dy, dx)`` per frame inside ``[0, max_pos]`` on each axis
        (``max_pos = frame_size − digit_size``). When a step overshoots a wall the overshoot is
        mirrored back (handout eq. 4): ``y → −y`` below 0, ``y → 2·max_pos − y`` above
        ``max_pos``, and that velocity component flips sign.

        Args:
            start: ``(y, x)`` integer top-left corner at frame 0.
            dy: vertical direction sign from :data:`DIRECTIONS`.
            dx: horizontal direction sign.
            speed: pixels per frame (1 or 2, :data:`SPEEDS`).
            n: number of frames.
        Returns:
            ``(pos, bounced)``: ``pos`` an ``(n, 2)`` int64 array of ``(y, x)`` per frame;
            ``bounced`` whether any reflection happened within the ``n`` frames.
        Steps:
            1. ``vy, vx = dy · speed, dx · speed``; ``y, x = start``; ``bounced = False``.
            2. For each frame ``t``: write ``pos[t] = (y, x)``, then advance ``y += vy``, ``x += vx``.
            3. If ``y < 0`` set ``y = −y``; if ``y > max_pos`` set ``y = 2·max_pos − y``; in either case flip ``vy`` and set ``bounced = True``.
            4. Do the same for ``x`` with ``vx``.
            5. Return ``(pos, bounced)``.
        Pitfalls:
            Record the position *before* moving (frame 0 is ``start``) and reflect *after*
            moving, so the mirrored position is what the next frame records. With
            ``max_pos = 18``, start 16, speed 2 downwards the rows are 16, 18, 16, 14, 12
            (``test_trajectory_bounce_is_exact_reflection``), not 16, 18, 18, 16.
        """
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
        """Map two uniforms in ``[0, 1)`` to an integer start that cannot bounce for ``SAFE_FRAMES`` steps.

        A moving axis (``d != 0``) gets the range ``[SAFE_FRAMES·speed, max_pos − SAFE_FRAMES·speed]``;
        a static axis gets the full ``[0, max_pos]``. Inside the range the start is uniform over
        the integers: ``lo + floor(u · (hi − lo + 1))``.

        Args:
            u: ``(2,)`` uniforms for the ``(y, x)`` axes.
            dy: vertical direction sign.
            dx: horizontal direction sign.
            speed: pixels per frame.
        Returns:
            ``(y, x)`` integers.
        Steps:
            1. For each axis ``(u_i, d)`` in ``zip(u, (dy, dx))``: ``lo, hi = (SAFE_FRAMES·speed, max_pos − SAFE_FRAMES·speed)`` if ``d != 0`` else ``(0, max_pos)``; assert ``hi >= lo``.
            2. Append ``int(lo + floor(u_i · (hi − lo + 1)))``.
            3. Return the two values as a tuple.
        Pitfalls:
            The margin is applied at *both* walls whatever the sign of ``d`` (the digit may be
            anywhere in the safe band), and the mapping must be exactly this one: the seeded
            draw order decides which clips a seed produces, and ``test_rendered_pixels_follow_the_trajectory``
            requires ``direction_accuracy == 1.0`` on ground truth, which needs the bounce-free window.
        """
        out = []
        for ui, d in zip(u, (dy, dx)):
            lo, hi = (self.SAFE_FRAMES * speed, self.max_pos - self.SAFE_FRAMES * speed) if d != 0 else (0, self.max_pos)
            assert hi >= lo, "frame too small for a bounce-free start"
            out.append(int(lo + math.floor(ui * (hi - lo + 1))))
        return (out[0], out[1])

    def render(self, digits: torch.Tensor, positions: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """Composite the digits onto blank frames, vectorised over clips and frames.

        Pixels are combined with ``max`` (two overlapping digits never add past 1); absent slots
        are multiplied by 0 and paint nothing.

        Args:
            digits: ``(n, D, s, s)`` digit images in [0, 1], one per slot.
            positions: ``(n, D, T, 2)`` integer top-left ``(y, x)`` per slot and frame.
            present: ``(n, D)`` bool, which slots hold a real digit.
        Returns:
            ``(n, T, 1, S, S)`` video in [0, 1].
        Steps:
            1. ``canvas = zeros(n, T, S·S)``; ``ar = arange(s)``.
            2. For each slot ``k``: ``rows = y0[:, :, None, None] + ar[None, None, :, None]``, ``cols = x0[:, :, None, None] + ar[None, None, None, :]`` → ``(n, T, s, s)`` pixel coordinates.
            3. ``idx = (rows · S + cols).reshape(n, T, s·s)``; ``vals = digits[:, k] · present[:, k]`` expanded to ``(n, T, s·s)``.
            4. ``canvas.scatter_reduce_(2, idx, vals, reduce="amax")``.
            5. Return ``canvas.view(n, T, 1, S, S)``.
        Pitfalls:
            No Python loop over clips or frames (only over the ``D ≤ 2`` slots): the training
            script renders 64 clips × 16 frames per step on the GPU. ``amax`` keeps overlaps in
            [0, 1]; ``scatter_add`` would not, and the ``max`` composite is what the oracle
            centroid in ``test_rendered_pixels_follow_the_trajectory`` assumes.
        """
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
        """Draw ``n`` clips: ``(video (n, T, 1, S, S) in [0, 1], list[Clip])``, deterministic given ``generator``.

        Draw order (all with ``generator``, on its device, ``D = max_digits``):
        ``num_digits = randint(1, D + 1, (n,))``, ``idx = randint(0, N, (n, D))`` (which MNIST image),
        ``dir_idx = randint(0, 8, (n, D))`` into ``DIRECTIONS``, ``sp_idx = randint(0, 2, (n, D))`` into
        ``SPEEDS``, ``u_start = rand((n, D, 2))`` → ``_safe_start``. Every slot ``k < D`` consumes its draws
        and gets a trajectory; slots ``k >= num_digits[i]`` are rendered *absent* and are not listed
        in the clip. ``Clip`` holds the present digits in slot order; ``text = describe(...)``.

        Args:
            n: number of clips.
            generator: seeded ``torch.Generator`` (CPU or CUDA); ``None`` uses the global RNG.
        Returns:
            ``(video, clips)`` with ``video`` on ``self.device``.
        Steps:
            1. Draw ``num_digits``, ``idx``, ``dir_idx``, ``sp_idx``, ``u_start`` in that order with ``generator`` on the generator's device, then move them to numpy.
            2. For every clip ``i`` and slot ``k``: look up ``(dy, dx)`` and ``speed``, ``start = _safe_start(u_start[i, k], dy, dx, speed)``, ``positions[i, k], bounced = trajectory(start, dy, dx, speed, T)``.
            3. Append the slot's label, direction, speed, start and bounce flag to the clip only if ``k < num_digits[i]``.
            4. ``clips.append(Clip(labels, dirs, speeds, starts, bounced, describe(labels, dirs, speeds, bounced)))``.
            5. ``present = arange(D)[None] < num_digits[:, None]``; ``digits = self.digits[idx]`` → ``(n, D, s, s)``.
            6. ``video = render(digits, positions, present)``; return ``(video, clips)``.
        Pitfalls:
            Every slot consumes its random draws even when absent, so ``randint`` shapes are
            ``(n, D)``, never ``(n, num_digits[i])``; otherwise the same seed gives different clips
            and ``test_generator_is_deterministic_and_in_range`` still passes but the released
            checkpoint's evaluation clips change.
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
        """Load the base model's BPE tokenizer; captions are truncated or padded to ``text_len`` ids."""
        self.tok = Tokenizer.from_files(vocab_path, merges_path, special_tokens=["<|endoftext|>"])
        self.pad_id = self.tok.encode("<|endoftext|>")[0]
        self.vocab_size = len(self.tok.vocab)
        self.text_len = text_len

        self._cache: dict[str, list[int]] = {}

    def _encode_one(self, text: str) -> list[int]:
        """Tokenise one caption (memoised: the template produces only a few hundred distinct strings)."""
        enc = self._cache.get(text)
        if enc is None:
            enc = self.tok.encode(text)[: self.text_len]
            if len(self._cache) < 500_000:
                self._cache[text] = enc
        return enc

    def encode(self, texts: list[str], device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """``list[str]`` → ``ids (B, text_len)`` padded with ``pad_id`` and ``mask (B, text_len)`` bool (True = real token)."""
        ids = torch.full((len(texts), self.text_len), self.pad_id, dtype=torch.long)
        mask = torch.zeros(len(texts), self.text_len, dtype=torch.bool)
        for i, t in enumerate(texts):
            enc = self._encode_one(t)
            ids[i, : len(enc)] = torch.tensor(enc)
            mask[i, : len(enc)] = True
        return ids.to(device), mask.to(device)

    def decode(self, ids: torch.Tensor) -> str:
        """Inverse of :meth:`encode` for one row; padding ids are dropped."""
        return self.tok.decode([int(i) for i in ids if int(i) != self.pad_id])


# --------------------------------------------------------------------------- #
# §1  Patchify and 3-D rotary positions
# --------------------------------------------------------------------------- #


def patchify(video: torch.Tensor, p: int) -> torch.Tensor:
    """Cut a video into non-overlapping ``p × p`` spatial patches, one token each (handout eq. 1).

    Tokens are ordered t-major, then patch rows, then patch columns; inside a token the values
    are ``(C, p, p)`` flattened. This is Sora's "spacetime patch" with a temporal patch of 1
    (CogVideoX ``patch_size 2``, Wan 2.1 and HunyuanVideo ``1×2×2``), applied to pixels here
    instead of VAE latents.

    Args:
        video: ``(B, T, C, H, W)`` with ``H`` and ``W`` divisible by ``p``.
        p: spatial patch size.
    Returns:
        ``(B, T·(H/p)·(W/p), C·p·p)`` tokens.
    Steps:
        1. ``reshape(B, T, C, H/p, p, W/p, p)``.
        2. ``permute(0, 1, 3, 5, 2, 4, 6)`` → ``(B, T, H/p, W/p, C, p, p)``.
        3. ``reshape(B, T·(H/p)·(W/p), C·p·p)``.
    Pitfalls:
        ``test_patchify_roundtrip_and_token_order`` checks that token 5 of a 2-frame, 2×2-patch
        video is frame 1, row 0, column 1 and that :func:`unpatchify` inverts it exactly; the
        permutation order is the whole function. The token order must match
        :func:`video_position_ids`, which enumerates ``(t, h, w)`` with ``w`` fastest.
    """
    B, T, C, H, W = video.shape
    x = video.reshape(B, T, C, H // p, p, W // p, p)
    x = x.permute(0, 1, 3, 5, 2, 4, 6)  # B T h w C p p
    return x.reshape(B, T * (H // p) * (W // p), C * p * p)


def unpatchify(tokens: torch.Tensor, p: int, T: int, C: int, H: int, W: int) -> torch.Tensor:
    """Inverse of :func:`patchify`: tokens back to a ``(B, T, C, H, W)`` video.

    Args:
        tokens: ``(B, T·(H/p)·(W/p), C·p·p)`` in :func:`patchify` order.
        p: spatial patch size.
        T: frames.
        C: channels per pixel.
        H: frame height.
        W: frame width.
    Returns:
        ``(B, T, C, H, W)``.
    Steps:
        1. ``reshape(B, T, H/p, W/p, C, p, p)``.
        2. ``permute(0, 1, 4, 2, 5, 3, 6)`` → ``(B, T, C, H/p, p, W/p, p)``.
        3. ``reshape(B, T, C, H, W)``.
    Pitfalls:
        The permute must interleave the patch-grid axis and the in-patch axis of each spatial
        dimension (``H/p`` next to ``p``) before merging them, or rows of patches come out
        transposed; ``torch.equal`` in the round-trip test catches it.
    """
    B = tokens.shape[0]
    x = tokens.reshape(B, T, H // p, W // p, C, p, p).permute(0, 1, 4, 2, 5, 3, 6)
    return x.reshape(B, T, C, H, W)


def video_position_ids(T: int, H: int, W: int, p: int, offset: int = 0, device=None) -> torch.Tensor:
    """Integer ``(t, h, w)`` ids for the tokens of :func:`patchify`, each axis shifted by ``offset``.

    Args:
        T: frames.
        H: frame height in pixels.
        W: frame width in pixels.
        p: spatial patch size.
        offset: added to every axis (``text_len`` in :func:`mrope_position_ids`).
        device: where to build the tensor.
    Returns:
        ``(T·(H/p)·(W/p), 3)`` int64, row ``n`` holding the ``(t, h, w)`` of token ``n``.
    Steps:
        1. ``t = arange(T)``, ``h = arange(H // p)``, ``w = arange(W // p)``.
        2. ``meshgrid(t, h, w, indexing="ij")``, stack on the last axis, ``reshape(-1, 3)``.
        3. Add ``offset`` and return.
    Pitfalls:
        ``indexing="ij"`` so that ``w`` varies fastest, matching the token order of
        :func:`patchify`; ``test_position_ids`` expects token 5 of a 2-frame 2×2 grid to be
        ``(1, 0, 1)``.
    """
    t = torch.arange(T, device=device)
    h = torch.arange(H // p, device=device)
    w = torch.arange(W // p, device=device)
    grid = torch.stack(torch.meshgrid(t, h, w, indexing="ij"), dim=-1).reshape(-1, 3)
    return grid + offset


def mrope_position_ids(text_len: int, T: int, H: int, W: int, p: int, device=None) -> torch.Tensor:
    """M-RoPE ids for the sequence ``[text ; video]``: text token ``j → (j, j, j)``, video tokens ``→ text_len + (t, h, w)``.

    Equal ids on all three axes make the text part *exactly* the base model's 1-D RoPE
    (``test_rope3d_reduces_to_1d_rope_for_equal_ids``), and offsetting the video grid by
    ``text_len`` keeps ids unique across modalities (Qwen2-VL's rule).

    Args:
        text_len: number of text tokens ``L``.
        T: frames.
        H: frame height in pixels.
        W: frame width in pixels.
        p: spatial patch size.
        device: where to build the tensor.
    Returns:
        ``(L + T·(H/p)·(W/p), 3)`` int64 ids.
    Steps:
        1. ``text = arange(L)[:, None].expand(L, 3)``.
        2. ``video = video_position_ids(T, H, W, p, offset=L)``.
        3. ``cat([text, video], dim=0)``.
    Pitfalls:
        ``test_position_ids`` requires every row to be distinct: without the offset the first
        video token ``(0, 0, 0)`` would collide with the first text token.
    """
    text = torch.arange(text_len, device=device)[:, None].expand(text_len, 3)
    return torch.cat([text, video_position_ids(T, H, W, p, offset=text_len, device=device)], dim=0)


def rope_axes(sections: tuple[int, int, int]) -> torch.Tensor:
    """Which axis (0 = t, 1 = h, 2 = w) rotates each of the ``sum(sections)`` frequency pairs (handout eq. 3).

    Qwen2-VL's ``mrope_section`` hands out *contiguous* chunks: t takes the first (highest)
    frequencies, w the last (lowest). With ``d_head = 64`` the w pairs then rotate by at most
    ``10000^(-40/64) ≈ 0.003`` rad per patch: an 8-patch-wide frame is positionally invisible on
    that axis, and a video model trained that way never learns to copy a digit sideways (we
    tried, §1 of the handout). This function spreads each axis evenly across the table,
    Bresenham-style: pair ``i`` goes to the axis with the largest *fraction* of its quota still
    unused, ``(sections[a] − used[a]) / sections[a]`` (a fraction, not a count), ties broken
    towards the lower axis index. Exactly ``sections[a]`` pairs end up on axis ``a``. Qwen3-VL
    adopted the same idea as "Interleaved-MRoPE"; CogVideoX / Wan / HunyuanVideo instead build a
    separate geometric ladder per axis (also fine; the only scheme that fails is the shared-table
    slice).

    Args:
        sections: pairs per axis ``(t, h, w)``; an axis with 0 pairs is never chosen.
    Returns:
        ``(sum(sections),)`` int64 tensor of axis indices; ``rope_axes((2, 3, 3)) == [0, 1, 2, 1, 2, 0, 1, 2]``
        and ``rope_axes((8, 12, 12))`` starts ``[0, 1, 2, 1, 2, 0, 1, 2, …]``.
    Steps:
        1. ``used = [0, 0, 0]``; loop ``sum(sections)`` times.
        2. ``share[a] = (sections[a] − used[a]) / sections[a]`` (``-1`` if ``sections[a] == 0``).
        3. ``a = argmax`` of ``share`` with ties to the smaller ``a`` (``max(range(3), key=lambda i: (share[i], -i))``).
        4. ``used[a] += 1``; append ``a``.
        5. Return ``torch.tensor(out, dtype=torch.long)``.
    Pitfalls:
        Compare *fractions* of the remaining quota, not remaining counts: with counts,
        ``(2, 3, 3)`` would start ``[1, 2, …]`` and ``test_rope3d_single_frame_is_2d_rope``
        (which pins the ``(2, 3, 3)`` sequence and counts the pairs per axis) fails.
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
        """Build the frequency table and the per-pair axis assignment.

        Args:
            d_head: head width; there are ``d_head/2`` rotary pairs.
            sections: pairs per axis ``(t, h, w)``, summing to ``d_head/2``.
            theta: RoPE base (10,000, the base model's).
        Returns:
            Nothing; registers two non-persistent buffers, ``inv_freq (d_head/2,)`` with
            ``theta^(−2i/d_head)`` and ``axis (d_head/2,)`` from :func:`rope_axes`.
        Steps:
            1. ``super().__init__()``; ``assert sum(sections) == d_head // 2``.
            2. ``inv_freq[i] = theta ** (−2·i / d_head)`` for ``i < d_head/2`` (a float tensor).
            3. ``axis = rope_axes(sections)``; ``register_buffer`` both with ``persistent=False``.
        Pitfalls:
            The exponent is ``−2i/d_head`` with ``i`` the *pair* index, the base model's table;
            ``test_rope3d_reduces_to_1d_rope_for_equal_ids`` compares against
            ``RotaryPositionalEmbedding`` to 1e-6. Non-persistent buffers keep the checkpoint
            free of position tables.
        """
        super().__init__()
        assert sum(sections) == d_head // 2, "sections must sum to d_head/2 pairs"
        inv_freq = torch.tensor([theta ** (-(2 * i) / d_head) for i in range(d_head // 2)])
        axis = rope_axes(sections)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("axis", axis, persistent=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Rotate the interleaved pairs of ``x`` by the angle of each pair's own axis (handout eq. 2).

        Args:
            x: ``(..., N, d_head)`` queries or keys; typically ``(B, heads, N, d_head)``.
            pos: ``(N, 3)`` or ``(B, N, 3)`` integer ``(t, h, w)`` ids.
        Returns:
            ``(..., N, d_head)`` in ``x.dtype``; pair ``i`` rotated by ``pos[..., axis[i]] · inv_freq[i]``.
        Steps:
            1. ``p = pos.float()[..., self.axis]`` → ``(..., N, d/2)``: each pair picks the coordinate of its axis.
            2. ``ang = p · inv_freq``; ``unsqueeze(-3)`` until ``ang.dim() == x.dim()`` so it broadcasts over the heads axis.
            3. ``x1, x2 = x[..., 0::2], x[..., 1::2]`` in float32.
            4. ``out = stack((x1·cos − x2·sin, x1·sin + x2·cos), -1).flatten(-2)``.
            5. Return ``out.to(x.dtype)``.
        Pitfalls:
            Interleaved pairs ``(x[0::2], x[1::2])``, not halves ``(x[:d/2], x[d/2:])``: the
            1-D reduction test compares against the base model's layout. Do the trigonometry in
            float32 even under bf16 autocast, or the equal-ids test misses 1e-6.
        """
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
    """Sinusoidal features of the flow time ``t ∈ [0, 1]``, DiT convention (handout eq. 5).

    ``args_i = 1000·t · f_i`` with ``f_i = max_period^(−i / (dim/2))``, output ``[cos(args) | sin(args)]``
    (all cosines first). The ``× 1000`` matters: without it ``t`` spans one radian on the fastest
    frequency and the network can barely tell neighbouring noise levels apart.

    Args:
        t: ``(B,)`` flow times in ``[0, 1]``.
        dim: embedding width (even); 256 in :class:`VideoDiT`.
        max_period: base of the geometric frequency ladder.
    Returns:
        ``(B, dim)`` float32.
    Steps:
        1. ``half = dim // 2``; ``freqs = exp(−log(max_period) · arange(half) / half)``.
        2. ``args = (1000 · t)[:, None] · freqs[None]`` → ``(B, half)``.
        3. ``cat([cos(args), sin(args)], dim=-1)``.
    Pitfalls:
        ``test_timestep_embedding_is_dit_convention`` pins ``timestep_embedding(0.5, 4)`` to
        ``[cos 500, cos 5, sin 500, sin 5]``: cosines first, frequencies ``1`` and ``1/100`` for
        ``dim = 4``, and the factor 1000.
    """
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
        """``qkv: d → 3d`` (packed), ``out: d → d``, ``q_norm`` / ``k_norm = RMSNorm(d_head)``, shared ``rope``."""
        super().__init__()
        self.h = num_heads
        self.qkv = Linear(d_model, 3 * d_model)
        self.out = Linear(d_model, d_model)
        self.q_norm = RMSNorm(d_model // num_heads)
        self.k_norm = RMSNorm(d_model // num_heads)
        self.rope = rope

    def forward(self, x: torch.Tensor, pos: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Full (bidirectional) attention over the ``[text ; video]`` sequence with QK-norm and 3-D RoPE.

        Args:
            x: ``(B, N, d_model)`` activations of all ``N = L + N_v`` tokens.
            pos: ``(N, 3)`` or ``(B, N, 3)`` M-RoPE ids from :func:`mrope_position_ids`.
            key_mask: ``(B, N)`` bool, True = this token may be attended as a key; ``None`` = all.
        Returns:
            ``(B, N, d_model)`` after ``self.out``.
        Steps:
            1. ``q, k, v = self.qkv(x).view(B, N, 3, h, d_head).unbind(2)`` → three ``(B, N, h, d_head)``.
            2. ``transpose(1, 2)`` each to ``(B, h, N, d_head)``.
            3. ``q = rope(q_norm(q), pos)``, ``k = rope(k_norm(k), pos)``: normalise *then* rotate.
            4. ``attn_mask = key_mask[:, None, None, :]`` (``(B, 1, 1, N)``, True = keep) or ``None``.
            5. ``o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)`` (no causal flag).
            6. ``transpose(1, 2).reshape(B, N, d_model)`` and apply ``self.out``.
        Pitfalls:
            RMSNorm before RoPE (a rotation preserves the norm, so the bound
            ``|q·k|/√d ≤ √d·g_q·g_k`` holds either way, but ``test_attention_qk_norm_bounds_logits``
            reads ``q_norm(q)`` straight off the packed projection). Mask *keys* only: a masked
            query must still produce a finite, input-dependent output
            (``test_attention_key_mask_hides_keys_but_keeps_queries``), and a masked key must
            change nothing to the bit (``torch.equal``), which a boolean mask guarantees and an
            additive ``-1e9`` mask does not.
        """
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, D // self.h).unbind(2)      # (B, N, h, d)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))                          # (B, h, N, d)
        q, k = self.rope(self.q_norm(q), pos), self.rope(self.k_norm(k), pos)
        attn_mask = None if key_mask is None else key_mask[:, None, None, :]     # (B,1,1,N) True = keep
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.out(o.transpose(1, 2).reshape(B, N, D))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """adaLN modulation ``x · (1 + scale) + shift`` with per-sample ``(B, d)`` shift and scale broadcast over tokens."""
    return x * (1 + scale[:, None]) + shift[:, None]


class DiTBlock(nn.Module):
    """adaLN-Zero block: ``x + gate_a ⊙ attn(mod(norm1(x)))``, ``x + gate_f ⊙ ffn(mod(norm2(x)))``.

    Spec: ``self.ada = Linear(d_cond, 6 * d_model)`` producing ``(shift_a, scale_a, gate_a,
    shift_f, scale_f, gate_f)`` from ``silu(c)``; its weight is **zero-initialised**, so at init
    every block is the identity and the whole network outputs its (zero-initialised) head bias:
    the DiT trick that makes deep diffusion transformers train stably.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, d_cond: int, rope: RoPE3D) -> None:
        """Pre-norm attention and SwiGLU sub-blocks plus the zero-initialised six-way adaLN projection."""
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = Attention(d_model, num_heads, rope)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.ada = Linear(d_cond, 6 * d_model)
        nn.init.zeros_(self.ada.weight)

    def forward(self, x: torch.Tensor, c: torch.Tensor, pos: torch.Tensor, key_mask: torch.Tensor | None) -> torch.Tensor:
        """One adaLN-Zero block (handout eq. 6): modulated attention and modulated SwiGLU, each gated into the residual.

        Args:
            x: ``(B, N, d_model)`` token activations.
            c: ``(B, d_cond)`` the time conditioning vector (shared by every block).
            pos: ``(N, 3)`` M-RoPE ids passed through to :class:`Attention`.
            key_mask: ``(B, N)`` bool or ``None``, passed through to :class:`Attention`.
        Returns:
            ``(B, N, d_model)``.
        Steps:
            1. ``sa, ca, ga, sf, cf, gf = self.ada(silu(c)).chunk(6, dim=-1)`` → six ``(B, d_model)``.
            2. ``x = x + ga[:, None] · attn(modulate(norm1(x), sa, ca), pos, key_mask)``.
            3. ``x = x + gf[:, None] · ffn(modulate(norm2(x), sf, cf))``.
            4. Return ``x``.
        Pitfalls:
            ``modulate`` is ``x·(1 + scale) + shift``, so with the zero-initialised ``ada`` every
            shift, scale and gate is 0 and the block is the identity to the bit
            (``test_adaln_zero_makes_blocks_identity_and_output_zero_at_init`` uses
            ``torch.equal``). Apply ``silu`` to ``c`` before ``ada``, as DiT does; and the
            gate multiplies the sub-block output, not the residual stream.
        """
        sa, ca, ga, sf, cf, gf = self.ada(silu(c)).chunk(6, dim=-1)
        x = x + ga[:, None] * self.attn(modulate(self.norm1(x), sa, ca), pos, key_mask)
        x = x + gf[:, None] * self.ffn(modulate(self.norm2(x), sf, cf))
        return x


@dataclass
class VideoDiTConfig:
    """Shapes of the video DiT; ``sections()`` is the default rotary split, 1/4 : 3/8 : 3/8 of the pairs for (t, h, w)."""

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
        """Pairs per axis: ``rope_sections`` if set, else ``t = pairs // 4`` and the rest split evenly between h and w (CogVideoX's ratio)."""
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
        """Patch and text embeddings, the two-layer time MLP, the shared :class:`RoPE3D`, ``num_layers`` blocks,
        the zero-initialised final adaLN and head, and the fixed M-RoPE id buffer ``pos``."""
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
        """Predict the flow velocity of every video patch from ``[text ; x_t with mask channel]``.

        Args:
            x_t: ``(B, T, C, S, S)`` the noisy video in flow space (clean frames already substituted).
            t: ``(B,)`` flow times in ``[0, 1]``.
            text_ids: ``(B, L)`` caption token ids (padded with the eos id).
            text_mask: ``(B, L)`` bool, True = real token.
            clean_mask: ``(B, T)`` bool, True = frame ``t`` is given clean; ``None`` = all generated.
        Returns:
            ``(B, T, C, S, S)`` predicted velocity (meaningful on generated frames; the loss ignores clean ones).
        Steps:
            1. Default ``clean_mask`` to all-False; ``m = clean_mask.to(x_t.dtype).view(B, T, 1, 1, 1).expand(B, T, 1, S, S)``.
            2. ``vid = patch_embed(patchify(cat([x_t, m], dim=2), p))`` → ``(B, N_v, d)``; ``txt = text_embed(text_ids)`` → ``(B, L, d)``; ``x = cat([txt, vid], 1)``.
            3. ``c = t2(silu(t1(timestep_embedding(t, 256))))`` → ``(B, d)``.
            4. ``key_mask = cat([text_mask, ones(B, N_v, bool)], 1)``.
            5. Run every block: ``x = blk(x, c, self.pos, key_mask)``.
            6. Take the video tokens ``v = x[:, L:]``; ``shift, scale = ada_out(silu(c)).chunk(2, -1)``; ``v = head(modulate(norm_out(v), shift, scale))``.
            7. Return ``unpatchify(v, p, T, C, S, S)``.
        Pitfalls:
            Concatenate the mask on the *channel* axis (dim 2) so the patch embed sees
            ``(C+1)·p·p`` inputs; ``test_clean_mask_channel_changes_output`` requires an all-False
            mask to equal ``clean_mask=None`` exactly and a True frame to change the output.
            Zero-initialised ``head`` and ``ada_out`` make the output exactly zero at init. The
            key mask covers text only; video tokens are always visible.
        """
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
    """Draw flow times ``t = sigmoid(z)``, ``z ~ N(mean, std²)`` (SD3's logit-normal, handout eq. 12).

    Concentrates training on mid-range noise levels, where the velocity is hardest to predict
    (near ``t = 0`` the target is dominated by unpredictable noise; near ``t = 1`` the input is).

    Args:
        n: how many times to draw.
        generator: seeded ``torch.Generator`` or ``None``.
        device: device of the result (the draw happens on the generator's device).
        mean: location of ``z``.
        std: scale of ``z``.
    Returns:
        ``(n,)`` float32 in ``(0, 1)``.
    Steps:
        1. ``z = randn(n, generator=generator, device=generator.device if generator else device)``.
        2. ``t = sigmoid(z · std + mean)``.
        3. ``.to(device)``.
    Pitfalls:
        ``test_logit_normal_t_is_in_unit_interval_and_seeded`` pins ``std(t)`` to 0.19–0.23 (the
        uniform's 0.29 fails) and requires the same seed to reproduce the same draws, so draw
        ``randn`` once with the given generator and do not re-seed inside.
    """
    z = torch.randn(n, generator=generator, device=generator.device if generator is not None else device)
    return torch.sigmoid(z * std + mean).to(device)


def to_flow(x: torch.Tensor) -> torch.Tensor:
    """Pixels in [0, 1] → flow space [-1, 1]. Diffusion/flow models want zero-centred data whose
    scale matches the unit-variance noise; sparse [0, 1] digits (mean ≈ 0.04) train far slower."""
    return x * 2.0 - 1.0


def from_flow(z: torch.Tensor) -> torch.Tensor:
    """Flow space back to pixels, clamped to [0, 1]."""
    return ((z + 1.0) / 2.0).clamp(0.0, 1.0)


def interpolate(x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The straight path ``x_t = (1 − t)·x0 + t·ε`` (handout eq. 9); ``t = 1`` is pure noise.

    Args:
        x0: ``(B, T, C, H, W)`` clean video in flow space.
        eps: ``(B, T, C, H, W)`` standard normal noise.
        t: ``(B,)`` flow times.
    Returns:
        ``(B, T, C, H, W)``.
    Steps:
        1. ``tt = t.view(-1, 1, 1, 1, 1)`` (one trailing singleton per non-batch axis).
        2. Return ``(1 − tt)·x0 + tt·eps``.
    Pitfalls:
        ``test_interpolate_endpoints_and_loss_formula`` uses ``torch.equal`` at ``t = 0`` and
        ``t = 1``, so write the two-term form literally (``x0 + t·(eps − x0)`` is not bit-equal
        to ``eps`` at ``t = 1``).
    """
    tt = t.view(-1, *([1] * (x0.dim() - 1)))
    return (1 - tt) * x0 + tt * eps


def flow_matching_loss(model: VideoDiT, x0: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor,
                       clean_mask: torch.Tensor, generator: torch.Generator | None = None,
                       t: torch.Tensor | None = None, eps: torch.Tensor | None = None) -> torch.Tensor:
    """Velocity-matching loss on the generated frames (handout eq. 10).

    ``x0`` is in pixel space [0, 1] and is mapped with :func:`to_flow` first. ``clean_mask (B, T)``
    marks frames given as conditioning: they enter the model noise-free (``x_t = x0`` there) and
    are excluded from the loss. The target is ``ε − x0`` (``d x_t / dt`` of the straight path).

    Args:
        model: a :class:`VideoDiT` (or any module with the same ``forward`` signature).
        x0: ``(B, T, C, H, W)`` clean video in pixel space.
        text_ids: ``(B, L)`` caption ids.
        text_mask: ``(B, L)`` bool.
        clean_mask: ``(B, T)`` bool, True = conditioning frame.
        generator: for ``t`` and ``ε`` when they are not supplied.
        t: ``(B,)`` flow times, drawn with :func:`sample_t_logit_normal` if ``None``.
        eps: ``(B, T, C, H, W)`` noise, ``randn`` if ``None``.
    Returns:
        Scalar: mean squared error over the generated frames (each frame averaged over its pixels first).
    Steps:
        1. ``x0 = to_flow(x0)``; draw ``t`` and ``eps`` if missing.
        2. ``x_t = interpolate(x0, eps, t)``; ``x_t = where(clean_mask.view(B, T, 1, 1, 1), x0, x_t)``.
        3. ``v = model(x_t, t, text_ids, text_mask, clean_mask=clean_mask)``.
        4. ``err = ((v − (eps − x0))²).mean(dim=(2, 3, 4))`` → ``(B, T)``.
        5. ``gen = ~clean_mask``; return ``(err · gen).sum() / gen.sum().clamp_min(1)``.
    Pitfalls:
        Normalise by the number of *generated* frames, not ``B·T``
        (``test_interpolate_endpoints_and_loss_formula`` computes the expected value as the mean
        over ``~clean``). Substitute the clean frames *before* the model call
        (``test_loss_sees_clean_frames_unnoised`` spies on ``x_t``). Clip the normaliser with
        ``clamp_min(1)`` so an all-clean batch gives 0, not NaN.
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
    """Velocity with classifier-free guidance on the text (handout eq. 13): ``v_u + g·(v_c − v_u)``.

    ``v_u`` is the model run with every text token masked (the unconditional mode it learned
    through caption dropout); the clean frames stay in both branches. ``guidance == 1`` runs a
    single conditional pass and is bit-identical to no guidance.

    Args:
        model: the :class:`VideoDiT`.
        x: ``(B, T, C, H, W)`` current state in flow space.
        t: ``(B,)`` flow times.
        text_ids: ``(B, L)``.
        text_mask: ``(B, L)`` bool.
        guidance: ``g``; 1 = off.
        clean_mask: ``(B, T)`` bool or ``None``.
    Returns:
        ``(B, T, C, H, W)`` guided velocity.
    Steps:
        1. If ``guidance == 1.0`` return ``model(x, t, text_ids, text_mask, clean_mask=clean_mask)``.
        2. ``v_c`` = the same call; ``v_u`` = the call with ``zeros_like(text_mask)``.
        3. Return ``v_u + guidance · (v_c − v_u)``.
    Pitfalls:
        ``test_sampler_keeps_clean_frames_exact_and_guidance_one_is_unguided`` checks ``g = 1``
        against the plain model and ``g = 3`` against ``v_u + 3 (v_c − v_u)`` computed by hand:
        the unconditional branch masks the text, it does not change ``text_ids`` or drop the
        clean frames.
    """
    if guidance == 1.0:
        return model(x, t, text_ids, text_mask, clean_mask=clean_mask)
    v_c = model(x, t, text_ids, text_mask, clean_mask=clean_mask)
    v_u = model(x, t, text_ids, torch.zeros_like(text_mask), clean_mask=clean_mask)
    return v_u + guidance * (v_c - v_u)


@torch.no_grad()
def sample(model: VideoDiT, text_ids: torch.Tensor, text_mask: torch.Tensor, cond_video: torch.Tensor,
           clean_mask: torch.Tensor, steps: int = 32, guidance: float = 1.0, method: str = "euler",
           generator: torch.Generator | None = None) -> torch.Tensor:
    """Integrate the reverse flow from ``t = 1`` to ``0`` with Euler or Heun, re-imposing the clean frames (handout eq. 11).

    ``cond_video`` is in pixel space and the result is returned in pixel space. Clean frames
    (``clean_mask``) are reset to the conditioning after every step so the generated frames
    always see the exact conditioning, and are copied from ``cond_video`` bit-for-bit at the end.
    ``method`` is ``"euler"`` (1 model call per step) or ``"heun"`` (2 per step, second order):
    predict ``v`` at ``t``, take the Euler step to ``t_next``, re-impose the clean frames *there
    too*, predict ``v2`` at ``t_next`` and average, ``x_next = x − dt·(v + v2)/2``. The **last**
    step (``t_next == 0``) is a plain Euler step: the model is never trained at ``t = 0`` and the
    oracle velocity ``(x_t − x0)/t`` is undefined there. Time grid: ``linspace(1, 0, steps + 1)``.

    Args:
        model: the :class:`VideoDiT` (or an oracle with the same signature).
        text_ids: ``(B, L)``.
        text_mask: ``(B, L)`` bool.
        cond_video: ``(B, T, C, H, W)`` pixel-space video whose clean frames are the conditioning.
        clean_mask: ``(B, T)`` bool, True = frame is given.
        steps: number of time steps.
        guidance: CFG scale passed to :func:`predict_velocity`.
        method: ``"euler"`` or ``"heun"``.
        generator: for the initial noise.
    Returns:
        ``(B, T, C, H, W)`` in pixel space; ``out[clean_mask] == cond_video[clean_mask]`` exactly.
    Steps:
        1. ``pixels = cond_video``; ``cond_video = to_flow(cond_video)``; ``x = randn`` like it (with ``generator``); ``cm = clean_mask.view(B, T, 1, 1, 1)``; ``x = where(cm, cond_video, x)``.
        2. ``ts = linspace(1, 0, steps + 1)``; for ``i`` in ``range(steps)``: ``t_cur, t_next = ts[i], ts[i + 1]``, ``dt = t_cur − t_next``.
        3. ``v = predict_velocity(model, x, t_cur.expand(B), …, guidance, clean_mask)``; ``x_next = x − dt·v``.
        4. If ``method == "heun"`` and ``t_next > 0``: ``x_next = where(cm, cond_video, x_next)``; ``v2 = predict_velocity(model, x_next, t_next.expand(B), …)``; ``x_next = x − dt·(v + v2)/2``.
        5. ``x = where(cm, cond_video, x_next)``.
        6. After the loop return ``where(cm, pixels, from_flow(x))``.
    Pitfalls:
        Re-impose the clean frames before *every* model call, including the Heun midpoint: the
        spy in ``test_euler_and_heun_recover_x0_with_oracle_velocity`` asserts
        ``x_t[clean] == to_flow(x0)[clean]`` on each call and returns a bogus velocity on the
        clean frame, so a sampler that only resets at the end drifts. Heun with ``steps`` makes
        ``2·steps − 1`` calls (the test counts them). Copy the clean frames from the *pixel*
        tensor at the end so they are bit-equal (``to_flow`` then ``from_flow`` is not).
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
    """Training-time conditioning dropout: hide the whole caption with probability ``p_text`` and drop the clean frames with probability ``p_frames``.

    Independent per sample. Caption dropout gives the model the unconditional mode that
    classifier-free guidance needs; frame dropout gives it text-to-video from no frames.

    Args:
        text_mask: ``(B, L)`` bool.
        clean_mask: ``(B, T)`` bool.
        p_text: probability of masking every text token of a sample.
        p_frames: probability of clearing a sample's clean mask.
        generator: seeded ``torch.Generator`` or ``None``.
    Returns:
        ``(text_mask', clean_mask')`` with the same shapes; untouched rows are equal to the inputs.
    Steps:
        1. ``drop_t = rand(B, generator) < p_text``; ``drop_f = rand(B, generator) < p_frames`` (drawn on the generator's device, moved to the masks' device).
        2. Return ``text_mask & ~drop_t[:, None]``, ``clean_mask & ~drop_f[:, None]``.
    Pitfalls:
        Two independent ``rand(B)`` draws in this order; ``test_condition_dropout_rates_and_masks``
        checks the rates on 4000 samples to ±0.02 / ±0.03 and that ``p = 0`` returns the inputs
        unchanged (``torch.equal``). Mask whole rows, never individual tokens.
    """
    B = text_mask.shape[0]
    gdev = generator.device if generator is not None else text_mask.device
    drop_t = (torch.rand(B, generator=generator, device=gdev) < p_text).to(text_mask.device)
    drop_f = (torch.rand(B, generator=generator, device=gdev) < p_frames).to(text_mask.device)
    return text_mask & ~drop_t[:, None], clean_mask & ~drop_f[:, None]


# --------------------------------------------------------------------------- #
# §6  Evaluation with exact oracles
# --------------------------------------------------------------------------- #


def psnr(a: torch.Tensor, b: torch.Tensor, frames: torch.Tensor | None = None) -> torch.Tensor:
    """Per-clip peak signal-to-noise ratio in dB over the selected frames (handout eq. 14).

    Args:
        a: ``(B, T, C, H, W)`` in [0, 1].
        b: ``(B, T, C, H, W)`` in [0, 1].
        frames: ``(k,)`` long indices of the frames to score, or ``None`` for all.
    Returns:
        ``(B,)`` PSNR per clip, ``10·log10(1 / mse)`` with the per-clip ``mse`` over the selected frames.
    Steps:
        1. If ``frames`` is given, index both videos with ``a[:, frames]``.
        2. ``mse = ((a − b)²).flatten(1).mean(1).clamp_min(1e-10)``.
        3. Return ``10 · log10(1 / mse)``.
    Pitfalls:
        Clamp the MSE so identical clips give a large finite number
        (``test_metrics_sanity`` requires ``psnr(v, v) > 90``), and average over *pixels of the
        selected frames only*: the given frames are copied exactly and would inflate the score.
    """
    if frames is not None:
        a, b = a[:, frames], b[:, frames]
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


def ssim(a: torch.Tensor, b: torch.Tensor, window: int = 7) -> torch.Tensor:
    """Per-clip mean structural similarity with a uniform window (Wang et al. 2004, handout eq. 15; data range 1).

    Args:
        a: ``(B, T, C, H, W)`` in [0, 1].
        b: ``(B, T, C, H, W)`` in [0, 1].
        window: side of the uniform averaging window.
    Returns:
        ``(B,)`` SSIM averaged over all frames and window positions of each clip.
    Steps:
        1. Reshape both to ``(B·T, C, H, W)``; ``k = ones(C, 1, window, window) / window²`` (depthwise, ``groups=C``, no padding).
        2. ``mu_x, mu_y = conv2d(x, k), conv2d(y, k)``.
        3. ``sxx = conv2d(x², k) − mu_x²``, ``syy`` likewise, ``sxy = conv2d(x·y, k) − mu_x·mu_y``.
        4. ``s = ((2·mu_x·mu_y + c1)(2·sxy + c2)) / ((mu_x² + mu_y² + c1)(sxx + syy + c2))`` with ``c1 = 0.01²``, ``c2 = 0.03²``.
        5. ``s.reshape(B, -1).mean(1)``.
    Pitfalls:
        ``test_metrics_sanity`` requires ``ssim(v, v) == 1`` to 1e-4 and ``ssim(noisy, v) < 0.99``;
        the constants are the Wang defaults for data range 1, and the variances are the
        *biased* window estimates (``E[x²] − E[x]²``), not ``unbiased``.
    """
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
    """Intensity-weighted ``(y, x)`` centroid of every frame (handout eq. 16).

    Args:
        video: ``(B, T, C, H, W)`` non-negative intensities.
    Returns:
        ``(B, T, 2)`` float, ``[cy, cx]`` in pixel coordinates (row index, column index).
    Steps:
        1. ``w = video.sum(2).clamp_min(1e-6)`` → ``(B, T, H, W)`` (sum over channels; the clamp guards an empty frame).
        2. ``ys = arange(H)``, ``xs = arange(W)`` as floats.
        3. ``cy = (w.sum(3) · ys).sum(2) / w.sum((2, 3))``; ``cx = (w.sum(2) · xs).sum(2) / w.sum((2, 3))``.
        4. ``stack([cy, cx], -1)``.
    Pitfalls:
        ``y`` first: ``test_metrics_sanity`` puts one bright pixel at row 2, column 3 and expects
        ``[2, 3]``. The same function is the oracle behind ``test_rendered_pixels_follow_the_trajectory``
        (a translated digit's centroid moves by exactly the translation).
    """
    B, T, C, H, W = video.shape
    w = video.sum(2).clamp_min(1e-6)                                            # (B, T, H, W)
    ys = torch.arange(H, device=video.device).float()
    xs = torch.arange(W, device=video.device).float()
    cy = (w.sum(3) * ys).sum(2) / w.sum((2, 3))
    cx = (w.sum(2) * xs).sum(2) / w.sum((2, 3))
    return torch.stack([cy, cx], dim=-1)


def motion_direction(video: torch.Tensor, k: int = 3, dead_zone: float = 0.5, start: int = 0) -> torch.Tensor:
    """Sign of the centroid displacement from frame ``start`` to frame ``start + k``, with a dead zone for "no motion".

    Args:
        video: ``(B, T, C, H, W)``.
        k: how many frames ahead of ``start`` to look (3 = the caption's bounce-free window from frame 0).
        dead_zone: displacements below this many pixels count as 0 on that axis.
        start: the frame the displacement is measured from (0 = the first frame; the last *given*
            frame, ``num_cond − 1``, when scoring a continuation).
    Returns:
        ``(B, 2)`` long in ``{-1, 0, 1}`` for ``(dy, dx)``, the same convention as :data:`DIRECTIONS`.
    Steps:
        1. ``c = centroid(video)``; ``d = c[:, start + k] − c[:, start]`` → ``(B, 2)``.
        2. ``where(|d| < dead_zone, 0, sign(d)).long()``.
    Pitfalls:
        A digit moving 1 px/frame for 3 frames displaces its centroid by 3 px, far above the
        dead zone; a static axis jitters by far less. ``test_metrics_sanity`` expects
        ``[[1, 0]]`` for a pixel that moves down by 3 rows between frames 0 and 1 with ``k = 1``.
    """
    c = centroid(video)
    d = c[:, start + k] - c[:, start]
    return torch.where(d.abs() < dead_zone, torch.zeros_like(d), d.sign()).long()


def direction_accuracy(video: torch.Tensor, clips: list[Clip], k: int = 3, num_cond: int = 1,
                       target: torch.Tensor | None = None) -> float:
    """Fraction of single-digit clips whose motion over the first ``k`` *generated* frames matches the expected ``(dy, dx)``.

    The displacement is measured from the last given frame, ``num_cond − 1``, to frame
    ``num_cond − 1 + k`` (clamped to the clip), so the metric always looks at frames the model
    produced. With one given frame (the default) the expected direction is the caption's, which
    is exact because the start positions forbid a bounce in the first ``SAFE_FRAMES = 3`` steps;
    the answer on ground-truth clips is then exactly 1.0 and on shuffled clips near ``1/8``. With
    more given frames the window can contain a bounce, so pass the ground-truth clips as
    ``target`` and the expected direction is *their* motion over the same window (the frames
    override the text). Multi-digit clips are skipped (one centroid cannot describe two digits).

    Args:
        video: ``(B, T, C, H, W)`` generated (or real) clips.
        clips: the ``B`` :class:`Clip` records whose captions the clips were generated from.
        k: frames ahead of the last given frame to look (must not exceed ``SAFE_FRAMES`` for the
            caption oracle to be exact).
        num_cond: number of given (clean) frames; the window starts at frame ``num_cond − 1``.
        target: optional ``(B, T, C, H, W)`` ground-truth clips; when given, the expected
            direction is ``motion_direction(target, …)`` over the same window instead of ``clip.dirs[0]``.
    Returns:
        A float in ``[0, 1]`` (0 if there are no single-digit clips).
    Steps:
        1. ``start = num_cond − 1``; ``k = min(k, T − 1 − start)`` (at least one generated frame in the window).
        2. ``pred = motion_direction(video, k, start=start)``; ``want = motion_direction(target, k, start=start)`` if ``target`` is given.
        3. For each clip with exactly one label: count it, and count a hit if ``pred[i]`` equals ``want[i]`` (or ``clip.dirs[0]``) on both axes.
        4. Return ``hits / max(n, 1)``.
    Pitfalls:
        Compare both components (``(-1, 0)`` is not ``(-1, 1)``); skip, do not fail, clips with
        two digits. ``test_direction_accuracy_is_one_on_ground_truth_and_chance_on_shuffled``
        requires exactly 1.0 on real clips and < 0.5 after a permutation. Measuring from frame 0
        when four frames are given scores the conditioning frames, which are copied from the
        input: random noise would get 1.0.
    """
    T = video.shape[1]
    start = num_cond - 1
    k = min(k, T - 1 - start)
    assert k >= 1, "need at least one generated frame after the last given frame"
    pred = motion_direction(video, k, start=start)
    want = None if target is None else motion_direction(target, k, start=start)
    hits, n = 0, 0
    for i, c in enumerate(clips):
        if len(c.labels) != 1:
            continue
        n += 1
        dy, dx = c.dirs[0] if want is None else (want[i, 0].item(), want[i, 1].item())
        hits += int(pred[i, 0].item() == dy and pred[i, 1].item() == dx)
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
    """Generate ``chunk`` frames at a time, promoting each finished chunk to clean context.

    Every round runs the full one-shot :func:`sample` with a clean mask covering everything
    committed so far; frames past the current chunk are also denoised but discarded. This is
    the simplest "diffusion forcing"-style scheme; the real thing (Diffusion Forcing, CausVid,
    Self-Forcing) gives every frame its own noise level and trains for it.

    Args:
        model: the :class:`VideoDiT`.
        text_ids: ``(B, L)``.
        text_mask: ``(B, L)`` bool.
        cond_video: ``(B, T, C, H, W)`` pixel space; its first ``num_cond`` frames are the prefix.
        num_cond: number of given frames.
        chunk: frames committed per round.
        steps: sampler steps per round.
        guidance: CFG scale.
        generator: for the noise of every round.
    Returns:
        ``(B, T, C, H, W)`` in pixel space with the first ``num_cond`` frames equal to the input.
    Steps:
        1. ``video = cond_video.clone()``; ``done = num_cond``.
        2. While ``done < T``: ``cm = make_clean_mask(B, T, done)``; ``out = sample(model, …, video, cm, steps, guidance, "euler", generator)``.
        3. ``nxt = min(T, done + chunk)``; ``video[:, done:nxt] = out[:, done:nxt]``; ``done = nxt``.
        4. Return ``video``.
    Pitfalls:
        The clean mask must grow (``test_autoregressive_sampling_with_oracle_reproduces_video``
        expects the model to see 2 and then 5 clean frames for ``num_cond = 2, chunk = 3, T = 8``)
        and the committed frames must be bit-clean on every call; writing the whole ``out`` back
        instead of the current chunk would silently turn this into one-shot sampling.
    """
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
    """Scores of one evaluation row: model vs the repeat-last-frame baseline, and direction accuracy vs chance."""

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
    """Generate continuations for ``num_clips`` held-out clips (fixed seed) and score them.

    PSNR / SSIM are over the generated frames ``num_cond … T − 1``; direction accuracy measures the
    first three generated frames from the last given frame against the ground-truth motion over
    the same window (with one given frame that is the caption's direction).
    """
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
        direction_acc=direction_accuracy(out, clips, num_cond=num_cond, target=video),
        direction_acc_chance=1.0 / len(DIRECTIONS),
        num_clips=num_clips,
    )
    return rep, out, video, clips
