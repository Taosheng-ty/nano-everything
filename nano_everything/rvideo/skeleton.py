"""Real video: text + first frame → video in the latent space of a 3-D causal VAE.

SKELETON for ``modules/17_rvideo/README.md`` (Module 17) — fill in every ``raise NotImplementedError``.
Each stub's docstring is the spec (arguments, shapes, return value, pitfalls) and its ``# TODO`` block
lists the steps the reference takes and the grader that scores it;
``RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py`` runs everything.
Solution: ``rvideo/reference.py`` (resist peeking until a section passes). Module 5
(``video/reference.py``) built the video DiT on Moving-MNIST pixels; this module keeps that
DiT untouched (imported, not copied) and adds the two things every production video model
has around it: real footage (UCF-101) and a **3-D causal VAE** whose latents the DiT denoises
(Wan 2.1's Wan-VAE, CogVideoX's ``AutoencoderKLCogVideoX``, HunyuanVideo's 3-D VAE).

  §1  data           UCF-101 clips → uint8 tensors; class names → template captions
  §2  causal 3-D VAE causal convs (pad only the past), 4x space / 4x time, first frame alone,
                     per-position RMSNorm (a GroupNorm over T would leak the future), KL
  §3  VAE objective  L1 + gradient-difference (a perceptual proxy; LPIPS/GAN are omitted) + β KL
  §4  latent DiT     Module 5's ``VideoDiT`` on ``(B, 9, 8, 16, 16)`` latents; the flow loss and
                     sampler with the VAE's per-channel normalisation in place of ``to_flow``
  §5  judge          a 3-D CNN action classifier trained on the same clips → accuracy, features
  §6  evaluation     PSNR / SSIM, FVD-style Fréchet distance in judge features, motion magnitude,
                     always next to "repeat the first frame" and "a random clip of the class"

Only the building blocks come from ``nano_everything.core.modules`` / ``video_reference``; everything
3-D convolutional is implemented here because the base model has no convolutions.
"""

from __future__ import annotations

import math  # noqa: F401  (needed by your implementation)
import re  # noqa: F401
from dataclasses import dataclass, field

import numpy as np  # noqa: F401
import torch
import torch.nn.functional as F  # noqa: F401
from torch import nn

from nano_everything.video.reference import (  # noqa: F401  (re-exported: the DiT is Module 5's)
    TextCodec, VideoDiT, VideoDiTConfig, apply_condition_dropout, interpolate, make_clean_mask, predict_velocity,
    psnr, sample_t_logit_normal, ssim,  # noqa: F401
)

# --------------------------------------------------------------------------- #
# §1  UCF-101 clips and template captions
# --------------------------------------------------------------------------- #

FRAMES = 33          # 1 + 4·8 pixel frames → 1 + 8 latent frames (the first frame is encoded alone)
FPS = 8.0            # target frame rate; 33 frames = 4.1 s
SIZE = 64            # square frames
TEXT_LEN = 24        # caption tokens (TinyStories BPE); the longest template caption is 19 tokens

# CamelCase class name → phrase. A leading "*" marks a complete noun phrase ("a baby crawling");
# everything else is a verb phrase that follows "a person".
CLASS_PHRASES: dict[str, str] = {
    "ApplyEyeMakeup": "applying eye makeup", "ApplyLipstick": "applying lipstick",
    "Archery": "shooting a bow in archery", "BabyCrawling": "*a baby crawling on the floor",
    "BalanceBeam": "*a gymnast on a balance beam", "BandMarching": "*a marching band",
    "BaseballPitch": "pitching a baseball", "Basketball": "shooting a basketball",
    "BasketballDunk": "dunking a basketball", "BenchPress": "bench pressing a barbell",
    "Biking": "riding a bike", "Billiards": "playing billiards", "BlowDryHair": "blow drying hair",
    "BlowingCandles": "blowing out candles on a cake", "BodyWeightSquats": "doing body weight squats",
    "Bowling": "bowling", "BoxingPunchingBag": "punching a boxing bag", "BoxingSpeedBag": "hitting a speed bag",
    "BreastStroke": "swimming breaststroke", "BrushingTeeth": "brushing teeth",
    "CleanAndJerk": "lifting a barbell in a clean and jerk", "CliffDiving": "diving off a cliff",
    "CricketBowling": "bowling in cricket", "CricketShot": "hitting a cricket shot",
    "CuttingInKitchen": "cutting food in a kitchen", "Diving": "diving from a platform",
    "Drumming": "playing the drums", "Fencing": "fencing", "FieldHockeyPenalty": "taking a field hockey penalty",
    "FloorGymnastics": "doing floor gymnastics", "FrisbeeCatch": "catching a frisbee",
    "FrontCrawl": "swimming front crawl", "GolfSwing": "swinging a golf club", "Haircut": "getting a haircut",
    "HammerThrow": "throwing a hammer", "Hammering": "hammering a nail", "HandstandPushups": "doing handstand pushups",
    "HandstandWalking": "walking on their hands", "HeadMassage": "giving a head massage",
    "HighJump": "doing a high jump", "HorseRace": "*horses racing on a track", "HorseRiding": "riding a horse",
    "HulaHoop": "spinning a hula hoop", "IceDancing": "ice dancing", "JavelinThrow": "throwing a javelin",
    "JugglingBalls": "juggling balls", "JumpRope": "jumping rope", "JumpingJack": "doing jumping jacks",
    "Kayaking": "kayaking", "Knitting": "knitting", "LongJump": "doing a long jump", "Lunges": "doing lunges",
    "MilitaryParade": "*soldiers marching in a military parade", "Mixing": "mixing batter in a bowl",
    "MoppingFloor": "mopping the floor", "Nunchucks": "swinging nunchucks",
    "ParallelBars": "*a gymnast on parallel bars", "PizzaTossing": "tossing pizza dough",
    "PlayingCello": "playing the cello", "PlayingDaf": "playing the daf drum", "PlayingDhol": "playing the dhol drum",
    "PlayingFlute": "playing the flute", "PlayingGuitar": "playing the guitar", "PlayingPiano": "playing the piano",
    "PlayingSitar": "playing the sitar", "PlayingTabla": "playing the tabla", "PlayingViolin": "playing the violin",
    "PoleVault": "pole vaulting", "PommelHorse": "*a gymnast on a pommel horse", "PullUps": "doing pull ups",
    "Punch": "punching", "PushUps": "doing push ups", "Rafting": "rafting down a river",
    "RockClimbingIndoor": "climbing an indoor rock wall", "RopeClimbing": "climbing a rope", "Rowing": "rowing a boat",
    "SalsaSpin": "spinning in a salsa dance", "ShavingBeard": "shaving a beard", "Shotput": "throwing a shot put",
    "SkateBoarding": "skateboarding", "Skiing": "skiing", "Skijet": "riding a jet ski", "SkyDiving": "skydiving",
    "SoccerJuggling": "juggling a soccer ball", "SoccerPenalty": "taking a soccer penalty",
    "StillRings": "*a gymnast on still rings", "SumoWrestling": "*sumo wrestlers in a match", "Surfing": "surfing",
    "Swing": "*a child on a swing", "TableTennisShot": "playing table tennis", "TaiChi": "practising tai chi",
    "TennisSwing": "swinging a tennis racket", "ThrowDiscus": "throwing a discus",
    "TrampolineJumping": "jumping on a trampoline", "Typing": "typing on a keyboard",
    "UnevenBars": "*a gymnast on uneven bars", "VolleyballSpiking": "spiking a volleyball",
    "WalkingWithDog": "walking with a dog", "WallPushups": "doing wall pushups", "WritingOnBoard": "writing on a board",
    "YoYo": "playing with a yo-yo",
}
CLASSES: list[str] = sorted(CLASS_PHRASES)       # 101 names in UCF-101 order (sorted); class id = index
assert len(CLASSES) == 101

VERB_TEMPLATES = ("a person {p}", "someone {p}", "a video of a person {p}",
                  "{p}, filmed from a fixed camera", "footage of a person {p}")
NOUN_TEMPLATES = ("{p}", "a video of {p}", "{p}, filmed from a fixed camera", "footage of {p}")


def camel_to_words(name: str) -> str:
    """``"ApplyEyeMakeup"`` → ``"apply eye makeup"`` (fallback phrase for an unknown class name)."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower()


def class_phrase(cls: str) -> tuple[str, bool]:
    """``(phrase, is_noun_phrase)`` for a class name; unknown names fall back to :func:`camel_to_words`."""
    p = CLASS_PHRASES.get(cls, camel_to_words(cls))
    return (p[1:], True) if p.startswith("*") else (p, False)


def caption(cls: str, variant: int = 0) -> str:
    """Caption ``variant`` (any int; wraps around the template list) for a class. ``variant 0`` is the
    canonical one used at evaluation: ``"a person playing the cello"`` / ``"a baby crawling on the floor"``."""
    p, noun = class_phrase(cls)
    temps = NOUN_TEMPLATES if noun else VERB_TEMPLATES
    return temps[variant % len(temps)].format(p=p)


def all_captions(cls: str) -> list[str]:
    """Every template caption of a class, in variant order (5 for verb phrases, 4 for noun phrases)."""
    p, noun = class_phrase(cls)
    return [t.format(p=p) for t in (NOUN_TEMPLATES if noun else VERB_TEMPLATES)]


def class_of_caption(text: str) -> int | None:
    """Inverse of :func:`caption` for template captions (used by ``play`` to pick the judge's target).
    Matches the longest class phrase contained in the text; ``None`` if no phrase matches."""
    t = text.lower().strip().rstrip(".")
    best, best_len = None, 0
    for i, c in enumerate(CLASSES):
        p, _ = class_phrase(c)
        if p in t and len(p) > best_len:
            best, best_len = i, len(p)
    return best


def resample_indices(num_src: int, src_fps: float, dst_fps: float = FPS) -> np.ndarray:
    """Source frame index for every target frame when a video is resampled to ``dst_fps`` (handout eq. 1).

    Target frame ``k`` sits at time ``k / dst_fps``; it takes the source frame nearest to that time,
    ``round(k · src_fps / dst_fps)``. The last target frame is the last one whose time is still inside
    the source, so there are ``floor((num_src − 1) · dst_fps / src_fps) + 1`` of them (UCF-101 at 25 fps
    → 8 fps keeps 32 of every 100 frames).

    Args:
        num_src: number of decoded source frames.
        src_fps: source frame rate (UCF-101: mostly 25, some 29.97).
        dst_fps: target frame rate (``FPS = 8``).
    Returns:
        ``(n,)`` int64 array of source indices, non-decreasing, every entry ``< num_src``.
    Pitfalls:
        ``test_resample_indices_nearest_frame`` pins ``round(3.75 k)`` for 30 → 8 fps and the identity at
        equal rates; ``floor`` instead of ``ceil`` in the count, or truncation instead of rounding, both fail it.
    """
    # TODO — Problem (rvideo_data), §1, 1 point. Steps:
    #   1. ``n = floor((num_src − 1) · dst_fps / src_fps) + 1``.
    #   2. ``idx = round(arange(n) · src_fps / dst_fps)`` as int64 (``np.round``, half to even, is what the test pins).
    #   3. Clamp to ``num_src − 1`` and return.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "resample or windows or crop or dataset or captions"
    raise NotImplementedError


def windows(num_frames: int, length: int = FRAMES, stride: int | None = None) -> list[tuple[int, int]]:
    """``(start, end)`` windows of ``length`` frames every ``stride`` frames, left-aligned, remainder dropped.

    Train videos use ``stride = 16`` (a 2 s hop at 8 fps, so a 7 s video gives two half-overlapping
    33-frame clips); test videos use ``stride = length`` (non-overlapping), the default.

    Args:
        num_frames: frames available after resampling.
        length: window length (``FRAMES = 33``).
        stride: hop between window starts; ``None`` → ``length``.
    Returns:
        List of ``(start, end)`` with ``end = start + length ≤ num_frames``; empty when ``num_frames < length``.
    Pitfalls:
        ``test_windows`` expects ``windows(32, 33) == []`` and ``windows(33, 33) == [(0, 33)]``: the range
        bound is ``num_frames − length + 1``, not ``num_frames − length``.
    """
    # TODO — Problem (rvideo_data), §1, 1 point. Steps:
    #   1. ``stride = stride or length``.
    #   2. Return ``[(s, s + length) for s in range(0, num_frames − length + 1, stride)]``.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "resample or windows or crop or dataset or captions"
    raise NotImplementedError


def center_crop_resize(frames: np.ndarray, size: int = SIZE) -> torch.Tensor:
    """Centre-crop decoded frames to a square and resize them to ``size × size`` with an antialiased filter.

    Args:
        frames: ``(T, H, W, 3)`` uint8 RGB frames as PyAV decodes them (UCF-101: 240 × 320).
    Returns:
        ``(T, 3, size, size)`` uint8, channel-first (the layout of the memory-mapped clip store).
    Pitfalls:
        ``test_center_crop_resize`` puts a black / white edge at column 160 of a 320-wide frame and
        requires it to land in the middle of the 64-wide output; a left-aligned crop fails. Without
        ``antialias=True`` a 320 → 64 bilinear resize aliases (it samples one pixel in five).
    """
    # TODO — Problem (rvideo_data), §1, 1 point. Steps:
    #   1. ``s = min(H, W)``; ``y0 = (H − s) // 2``, ``x0 = (W − s) // 2``.
    #   2. Slice ``frames[:, y0:y0 + s, x0:x0 + s]``, copy to a float tensor and ``permute(0, 3, 1, 2)``.
    #   3. ``F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)``.
    #   4. ``round().clamp(0, 255)`` and cast to ``uint8``.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "resample or windows or crop or dataset or captions"
    raise NotImplementedError


def to_float(video_u8: torch.Tensor) -> torch.Tensor:
    """uint8 ``(..., 3, H, W)`` → float in [0, 1]."""
    return video_u8.float().div_(255.0)


class ClipDataset:
    """Memory-mapped uint8 clips ``(N, T, 3, S, S)`` + class ids, as written by ``nano_everything.rvideo.prepare``.

    ``batch(idx, device)`` → ``(video float (n, T, 3, S, S) in [0, 1], labels (n,))``;
    ``sample(n, generator, device)`` draws indices uniformly; captions via :func:`caption` with a
    variant drawn from the same generator (``captions(labels, variants)``)."""

    def __init__(self, video_path, labels_path) -> None:
        self.video = np.load(video_path, mmap_mode="r")
        self.labels = torch.from_numpy(np.load(labels_path).astype(np.int64))
        assert self.video.shape[0] == len(self.labels)

    def __len__(self) -> int:
        return self.video.shape[0]

    @property
    def T(self) -> int:
        return self.video.shape[1]

    def batch(self, idx: torch.Tensor | list[int], device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.as_tensor(idx)
        order = torch.argsort(idx)                                    # sorted reads are much faster on a memmap
        arr = torch.from_numpy(np.stack([self.video[int(i)] for i in idx[order]]))
        inv = torch.empty_like(order)
        inv[order] = torch.arange(len(order))
        return to_float(arr[inv]).to(device), self.labels[idx].to(device)

    def sample(self, n: int, generator: torch.Generator | None = None, device="cpu"):
        idx = torch.randint(0, len(self), (n,), generator=generator)
        video, labels = self.batch(idx, device)
        variants = torch.randint(0, 1000, (n,), generator=generator)
        return video, labels, [caption(CLASSES[int(c)], int(v)) for c, v in zip(labels, variants)], idx


def augment(video: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Training augmentation: horizontal flip with probability 0.5 per clip (the only one that is safe
    for every UCF-101 class; a time flip would turn "diving" into "flying")."""
    B = video.shape[0]
    flip = torch.rand(B, generator=generator) < 0.5
    out = video.clone()
    out[flip.to(video.device)] = video[flip.to(video.device)].flip(-1)
    return out


# --------------------------------------------------------------------------- #
# §2  A 3-D causal VAE (Wan-VAE / CogVideoX design, shrunk)
# --------------------------------------------------------------------------- #


def _triple(v) -> tuple[int, int, int]:
    return (v, v, v) if isinstance(v, int) else tuple(v)


class CausalConv3d(nn.Module):
    """``nn.Conv3d`` on ``(B, C, T, H, W)`` that pads **only the past** in time (``k_t - 1`` zero frames on
    the left) and symmetrically in space (``k // 2``), so output frame ``t`` depends on input frames ``<= t``
    (time stride 1). Wan-VAE's ``CausalConv3d`` and CogVideoX's ``CogVideoXCausalConv3d`` are this layer (they
    additionally cache the last ``k_t - 1`` frames to encode a long video chunk by chunk: OMITTED here).

    Spec: ``forward(x (B, C_in, T, H, W))`` → ``(B, C_out, T', H', W')`` with ``T' = T`` for time stride 1,
    ``H' = ceil(H / s_h)`` for odd kernels.
    """

    def __init__(self, cin: int, cout: int, kernel: int | tuple[int, int, int] = 3,
                 stride: int | tuple[int, int, int] = 1) -> None:
        super().__init__()
        kt, kh, kw = _triple(kernel)
        self.time_pad = kt - 1
        self.conv = nn.Conv3d(cin, cout, (kt, kh, kw), _triple(stride), padding=(0, kh // 2, kw // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Causal 3-D convolution: zero-pad ``k_t − 1`` frames of *past*, none of future (handout eq. 2).

        Args:
            x: ``(B, C_in, T, H, W)``.
        Returns:
            ``(B, C_out, T, H', W')`` with ``H' = ceil(H / s_h)``, ``W' = ceil(W / s_w)``; ``T`` unchanged at
            time stride 1. Output frame ``t`` depends on input frames ``t − k_t + 1 … t`` only.
        Pitfalls:
            ``test_causal_conv3d_is_causal_and_keeps_length`` fills a ``(3, 1, 1)`` kernel with ones and
            expects ``[1, 3, 6, 9, 12]`` on ``1 … 5``: symmetric temporal padding gives ``[3, 6, 9, 12, 9]``
            and leaks frame ``t + 1`` into output ``t``.
        """
        # TODO — Problem (causal_vae), §2, 4 points. Steps:
        #   1. ``F.pad(x, (0, 0, 0, 0, self.time_pad, 0))`` (the pad tuple runs from the last axis backwards: W, H, then T; ``time_pad`` frames before, 0 after).
        #   2. Apply ``self.conv`` (whose spatial padding is symmetric and temporal padding is 0).
        # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "causal_conv or rmsnorm or temporal_down or vae_shapes or encoder_is_causal or first_frame or decoder_is_causal or reparameterize_and_kl"
        raise NotImplementedError


class ChannelRMSNorm(nn.Module):
    """RMSNorm over the channel axis at every ``(t, h, w)`` position, learned per-channel gain — Wan-VAE's
    ``RMS_norm``. A GroupNorm (the SD / CogVideoX-encoder choice) averages statistics over *all* frames and
    therefore leaks the future into the past: a causal VAE must normalise per position.

    Spec: ``x * rsqrt(mean_c(x^2) + eps) * gamma[None, :, None, None, None]`` for ``x (B, C, T, H, W)``;
    ``gamma`` initialised to ones; computed in float32.
    """

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """RMS-normalise the channel vector at every ``(t, h, w)`` position (handout eq. 3).

        Args:
            x: ``(B, C, T, H, W)``.
        Returns:
            ``(B, C, T, H, W)`` in ``x.dtype``: ``x · rsqrt(mean_c x² + eps) · gamma``.
        Pitfalls:
            The mean is over the channel axis *only*. ``test_channel_rmsnorm_is_per_position`` changes
            frames ``1 …`` and requires frame 0's output to be bit-identical; any statistic shared across
            ``T`` (GroupNorm, LayerNorm over ``(C, T, H, W)``) fails it, which is the whole point of the layer.
        """
        # TODO — Problem (causal_vae), §2, 4 points. Steps:
        #   1. ``xf = x.float()`` (statistics in fp32 even under bf16 autocast).
        #   2. ``out = xf · rsqrt(xf.pow(2).mean(dim=1, keepdim=True) + eps)``.
        #   3. Multiply by ``gamma.view(1, −1, 1, 1, 1)`` and cast back to ``x.dtype``.
        # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "causal_conv or rmsnorm or temporal_down or vae_shapes or encoder_is_causal or first_frame or decoder_is_causal or reparameterize_and_kl"
        raise NotImplementedError


class ResBlock3d(nn.Module):
    """``skip(x) + conv2(silu(norm2(conv1(silu(norm1(x))))))`` with causal 3×3×3 convs and :class:`ChannelRMSNorm`;
    ``skip`` is a 1×1×1 conv when ``cin != cout`` else identity (Wan's ``ResidualBlock`` without dropout)."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.norm1, self.conv1 = ChannelRMSNorm(cin), CausalConv3d(cin, cout, 3)
        self.norm2, self.conv2 = ChannelRMSNorm(cout), CausalConv3d(cout, cout, 3)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pre-activation residual block with two causal 3 × 3 × 3 convolutions.

        Args:
            x: ``(B, C_in, T, H, W)``.
        Returns:
            ``(B, C_out, T, H, W)`` = ``skip(x) + conv2(silu(norm2(conv1(silu(norm1(x))))))``.
        Pitfalls:
            Norm and activation come *before* each conv (pre-activation, as in Wan's ``ResidualBlock``);
            a post-activation order still passes the shape tests but the encoder causality tests in
            ``test_vae_encoder_is_causal_in_time`` rely on every sub-layer here being causal, so use
            :class:`CausalConv3d` and :class:`ChannelRMSNorm`, never ``nn.Conv3d`` with symmetric padding.
        """
        # TODO — Problem (causal_vae), §2, 4 points. Steps:
        #   1. ``h = conv1(silu(norm1(x)))``.
        #   2. ``h = conv2(silu(norm2(h)))``.
        #   3. Return ``skip(x) + h``.
        # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "causal_conv or rmsnorm or temporal_down or vae_shapes or encoder_is_causal or first_frame or decoder_is_causal or reparameterize_and_kl"
        raise NotImplementedError


class SpatialDown(nn.Module):
    """2× spatial downsampling: a causal 3×3×3 conv with stride ``(1, 2, 2)`` (time untouched)."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = CausalConv3d(ch, ch, 3, stride=(1, 2, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class SpatialUp(nn.Module):
    """2× spatial upsampling: nearest-neighbour ×2 in (h, w) then a causal 3×3×3 conv (Wan's ``upsample2d``)."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = CausalConv3d(ch, ch, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=(1, 2, 2), mode="nearest"))


class TemporalDown(nn.Module):
    """2× temporal compression with the **first frame kept alone**: ``(B, C, 1 + 2k, H, W)`` → ``(B, C, 1 + k, H, W)``.

    Frame 0 passes through unchanged (Wan: the first chunk skips ``time_conv``; CogVideoX: the first frame is
    split off before the temporal pooling). Frames ``1..2k`` go through a ``Conv3d`` with kernel ``(3, 1, 1)``
    and stride ``(2, 1, 1)`` applied to the whole sequence *without* padding, so output ``j`` (``j = 0..k-1``)
    sees frames ``2j, 2j+1, 2j+2``: the pair it summarises plus one frame of past context, never the future.
    Result: ``cat([x[:, :, :1], conv(x)], dim=2)``. Two of these give the 4× temporal factor and the
    ``1 + (T - 1) / 4`` latent frames of every production 3-D causal VAE.
    """

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(ch, ch, (3, 1, 1), stride=(2, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Halve the number of frames after the first one, which passes through alone (handout eq. 4).

        Args:
            x: ``(B, C, 1 + 2k, H, W)``; ``k = 0`` (a single frame, an image) is allowed.
        Returns:
            ``(B, C, 1 + k, H, W)``: frame 0 unchanged, then ``conv`` over the whole sequence with no
            padding, so output ``1 + j`` sees input frames ``2j, 2j + 1, 2j + 2``.
        Pitfalls:
            ``test_temporal_down_and_up_keep_the_first_frame_and_are_causal`` checks ``y[:, :, 0] == x[:, :, 0]``
            exactly and that changing frames ``5 …`` of a 9-frame input leaves outputs ``0 … 2`` untouched:
            padding the conv (``padding=(1, 0, 0)``) would let output 2 see frame 5.
        """
        # TODO — Problem (causal_vae), §2, 4 points. Steps:
        #   1. Assert ``(T − 1) % 2 == 0``.
        #   2. If ``T == 1`` return ``x`` (nothing to pool; the image case of :meth:`CausalVAE.encode`).
        #   3. Return ``cat([x[:, :, :1], self.conv(x)], dim=2)``.
        # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "causal_conv or rmsnorm or temporal_down or vae_shapes or encoder_is_causal or first_frame or decoder_is_causal or reparameterize_and_kl"
        raise NotImplementedError


class TemporalUp(nn.Module):
    """Inverse of :class:`TemporalDown`: ``(B, C, 1 + k, H, W)`` → ``(B, C, 1 + 2k, H, W)``.

    A causal ``(3, 1, 1)`` conv maps every latent frame to ``2C`` channels; latent frame 0 is passed through
    unchanged (it *is* the first frame's own latent), latent frame ``j >= 1`` is split into two consecutive
    output frames ``(y[:, :C, j], y[:, C:, j])`` (Wan's ``upsample3d``: ``time_conv`` → reshape ``(b, 2, c, t, ...)``
    → interleave). Causality is inherited from the conv: output frames ``2j-1, 2j`` depend on latents ``<= j``.
    """

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = CausalConv3d(ch, 2 * ch, (3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Double the number of frames after the first one, which passes through alone (handout eq. 5).

        Args:
            x: ``(B, C, 1 + k, H, W)`` latent-rate frames.
        Returns:
            ``(B, C, 1 + 2k, H, W)``: frame 0 is ``x[:, :, 0]``; latent frame ``j ≥ 1`` becomes output
            frames ``2j − 1`` (first ``C`` channels of the conv) and ``2j`` (last ``C`` channels).
        Pitfalls:
            The reshape splits the ``2C`` channels as ``(2, C)``: the first ``C`` channels are the earlier
            frame. The test perturbs latent frames ``3 …`` of 5 and requires output frames ``0 … 4`` to be
            unchanged, which holds only if the conv is causal and frame 0 bypasses it.
        """
        # TODO — Problem (causal_vae), §2, 4 points. Steps:
        #   1. ``y = self.conv(x)[:, :, 1:]`` → ``(B, 2C, k, H, W)`` (drop the conv's output for frame 0).
        #   2. ``y.reshape(B, 2, C, k, H, W).permute(0, 2, 3, 1, 4, 5).reshape(B, C, 2k, H, W)`` interleaves the two halves in time.
        #   3. Return ``cat([x[:, :, :1], y], dim=2)``.
        # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "causal_conv or rmsnorm or temporal_down or vae_shapes or encoder_is_causal or first_frame or decoder_is_causal or reparameterize_and_kl"
        raise NotImplementedError


@dataclass
class VAEConfig:
    channels: tuple[int, ...] = (64, 128, 256)   # per stage, 64×64 → 32×32 → 16×16
    z_channels: int = 8                           # Wan / CogVideoX / Hunyuan use 16
    frames: int = FRAMES
    size: int = SIZE

    @property
    def latent_frames(self) -> int:
        return 1 + (self.frames - 1) // 4

    @property
    def latent_size(self) -> int:
        return self.size // 4


class CausalVAE(nn.Module):
    """Encoder: stem → [Res, SpatialDown] @64 → [Res, TemporalDown, SpatialDown] @32 → [Res, TemporalDown] @16 →
    mid Res → norm, silu, conv to ``2·z`` (mean, log-variance). Decoder mirrors it exactly (``TemporalUp`` /
    ``SpatialUp`` in reverse order). Spatial 4×, temporal 4× with the first frame alone:
    ``(B, 33, 3, 64, 64)`` ↔ ``(B, 9, 8, 16, 16)`` — Wan-VAE is 8× / 4× with 16 channels, same layout.

    Public tensors follow the DiT convention ``(B, T, C, H, W)`` with pixels in [0, 1]; internally the model is
    channel-first and works on ``2x - 1``.

    Spec: ``encode(video)`` → ``(mu, logvar)`` each ``(B, T_lat, z, S/4, S/4)``; ``decode(z)`` → ``(B, T, 3, S, S)``
    in [0, 1] (not clamped: the loss needs the gradient); ``forward(video, generator)`` →
    ``(recon, mu, logvar)`` with ``z = mu + exp(logvar / 2) · ε``; ``reconstruct(video)`` decodes the mean and clamps.
    """

    def __init__(self, cfg: VAEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c0, c1, c2 = cfg.channels
        z = cfg.z_channels
        self.encoder = nn.Sequential(
            CausalConv3d(3, c0, 3),
            ResBlock3d(c0, c0), SpatialDown(c0),
            ResBlock3d(c0, c1), TemporalDown(c1), SpatialDown(c1),
            ResBlock3d(c1, c2), TemporalDown(c2),
            ResBlock3d(c2, c2),
            ChannelRMSNorm(c2), nn.SiLU(), CausalConv3d(c2, 2 * z, 3),
        )
        self.decoder = nn.Sequential(
            CausalConv3d(z, c2, 3),
            ResBlock3d(c2, c2),
            ResBlock3d(c2, c2), TemporalUp(c2),
            SpatialUp(c2), TemporalUp(c2), ResBlock3d(c2, c1),
            SpatialUp(c1), ResBlock3d(c1, c0),
            ChannelRMSNorm(c0), nn.SiLU(), CausalConv3d(c0, 3, 3),
        )

    def encode(self, video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pixels → the posterior's mean and log-variance on the latent grid (handout eq. 7; shapes: eq. 6).

        Args:
            video: ``(B, T, 3, S, S)`` in ``[0, 1]`` with ``T = 1 + 4k`` (``T = 1`` encodes an image).
        Returns:
            ``(mu, logvar)``, each ``(B, 1 + k, z, S/4, S/4)``; ``logvar`` clamped to ``[−30, 20]``.
        Pitfalls:
            Public tensors are time-major like the DiT's; the convolutions want channel-first, hence the
            two transposes. ``test_first_frame_is_encoded_alone_like_an_image`` compares
            ``encode(x[:, :1])`` with latent frame 0 of ``encode(x)`` to 1e-5: that holds automatically if
            every encoder layer is causal and :class:`TemporalDown` passes a single frame through.
        """
        # TODO — Problem (causal_vae), §2, 4 points. Steps:
        #   1. ``x = (video · 2 − 1).transpose(1, 2)`` → channel-first ``(B, 3, T, S, S)`` in ``[−1, 1]``.
        #   2. ``h = self.encoder(x).transpose(1, 2)`` → ``(B, T_lat, 2z, s, s)``.
        #   3. ``mu, logvar = h.chunk(2, dim=2)``; return ``mu, logvar.clamp(−30, 20)``.
        # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "causal_conv or rmsnorm or temporal_down or vae_shapes or encoder_is_causal or first_frame or decoder_is_causal or reparameterize_and_kl"
        raise NotImplementedError

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latents → pixels in ``[0, 1]``, *not* clamped (the reconstruction loss needs the gradient).

        Args:
            z: ``(B, 1 + k, z, s, s)`` a latent sample (or the mean).
        Returns:
            ``(B, 1 + 4k, 3, 4s, 4s)``; pixel frame ``t`` depends on latent frames ``≤ latent_frame_of(t)``.
        Pitfalls:
            Do not clamp here: :meth:`reconstruct` clamps for display, :func:`vae_loss` must see the raw
            output. ``test_vae_decoder_is_causal_in_time`` adds 1 to latent frame ``j`` and requires pixel
            frames ``< 4j − 3`` to be bit-identical.
        """
        # TODO — Problem (causal_vae), §2, 4 points. Steps:
        #   1. ``y = self.decoder(z.transpose(1, 2)).transpose(1, 2)`` → ``(B, T, 3, S, S)`` in ``[−1, 1]`` space.
        #   2. Return ``(y + 1) / 2``.
        # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "causal_conv or rmsnorm or temporal_down or vae_shapes or encoder_is_causal or first_frame or decoder_is_causal or reparameterize_and_kl"
        raise NotImplementedError

    def forward(self, video: torch.Tensor, generator: torch.Generator | None = None):
        mu, logvar = self.encode(video)
        z = reparameterize(mu, logvar, generator)
        return self.decode(z), mu, logvar

    @torch.no_grad()
    def reconstruct(self, video: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode(video)
        return self.decode(mu).clamp(0.0, 1.0)


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Sample ``z ~ N(mu, σ²)`` as ``mu + σ · ε`` so the gradient flows to ``mu`` and ``logvar`` (handout eq. 7).

    Args:
        mu: ``(…)`` posterior mean.
        logvar: ``(…)`` posterior log-variance, same shape.
        generator: seeded ``torch.Generator`` (``ε`` is drawn on its device, then moved) or ``None``.
    Returns:
        ``(…)`` one sample, same shape and dtype as ``mu``.
    Pitfalls:
        ``exp(0.5 · logvar)`` is the standard deviation; ``exp(logvar)`` is the variance.
        ``test_reparameterize_and_kl`` (``logvar = −40`` must reproduce ``mu`` to 1e-6, ``logvar = 0`` with
        the same seed must be reproducible) cannot tell them apart (both give 1 at 0 and ≈ 0 at −40), but a
        trained VAE can: with the variance the decoder sees samples of the wrong spread while the KL term
        (eq. 9) regularises a posterior that is never actually sampled.
    """
    # TODO — Problem (causal_vae), §2, 4 points. Steps:
    #   1. ``eps = torch.randn(mu.shape, generator=generator, device=<generator's device or mu's>, dtype=mu.dtype).to(mu.device)``.
    #   2. Return ``mu + exp(0.5 · logvar) · eps``.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "causal_conv or rmsnorm or temporal_down or vae_shapes or encoder_is_causal or first_frame or decoder_is_causal or reparameterize_and_kl"
    raise NotImplementedError


def latent_frame_of(pixel_frame: int) -> int:
    """The latent frame that pixel frame ``t`` is summarised by (handout eq. 4): ``0 → 0``, ``t ≥ 1 → 1 + (t − 1) // 4``.

    Latent frame ``j ≥ 1`` summarises pixel frames ``4j − 3 … 4j`` (its full receptive field is wider: by
    causality it also reads every earlier frame ``0 … 4j − 4``, never a later one). ``j(t)`` is the first
    latent frame that *changes* when pixel frame ``t`` changes, and in the decoder pixel frame ``4j − 3`` is
    the first that changes when latent frame ``j`` changes.

    Args:
        pixel_frame: ``t ≥ 0``.
    Returns:
        ``j ≥ 0``.
    Pitfalls:
        ``t // 4`` is wrong for ``t = 4`` (it belongs to latent 1, not 2); ``test_vae_shapes_and_latent_grid``
        pins ``[0, 1, 1, 1, 1, 2, 2, 2, 2]`` for ``t = 0 … 8``.
    """
    # TODO — Problem (causal_vae), §2, 4 points. Steps:
    #   1. Return ``0`` for ``t == 0``, else ``1 + (t − 1) // 4``.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "causal_conv or rmsnorm or temporal_down or vae_shapes or encoder_is_causal or first_frame or decoder_is_causal or reparameterize_and_kl"
    raise NotImplementedError


# --------------------------------------------------------------------------- #
# §3  VAE objective
# --------------------------------------------------------------------------- #


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Mean over latent elements of ``KL(N(mu, σ²) ‖ N(0, 1)) = ½ (mu² + σ² − 1 − log σ²)`` (handout eq. 9).

    Args:
        mu: ``(…)`` posterior means.
        logvar: ``(…)`` posterior log-variances ``log σ²``.
    Returns:
        A scalar: the per-element mean (SD's ``1e-6`` KL weight multiplies a *sum*; ours, ``β = 1e-4``, a mean).
    Pitfalls:
        ``test_reparameterize_and_kl`` pins ``KL(N(1, 1) ‖ N(0, 1)) = 0.5`` and ``KL(N(0, 4) ‖ N(0, 1)) =
        ½ (4 − 1 − log 4)``; forgetting the ``− 1`` or using ``exp(0.5 · logvar)`` breaks both.
    """
    # TODO — Problem (vae_objective), §3, 2 points. Steps:
    #   1. ``0.5 · (mu² + exp(logvar) − 1 − logvar)``.
    #   2. ``.mean()`` over every element.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "gradient_difference or loss_terms or bilinear_baseline or reparameterize_and_kl"
    raise NotImplementedError


def gradient_difference_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Gradient-difference loss (Mathieu, Couprie & LeCun 2016; handout eq. 10) between two videos.

    For each of the three finite differences (along ``w``, ``h`` and ``t``) it takes ``| |∇x| − |∇y| |`` and
    averages; the result is the mean of the three. It penalises blurred edges and smeared motion that a
    plain L1 tolerates and stands in for the LPIPS / GAN terms real VAEs train with (OMITTED: both need a
    pretrained network or a discriminator).

    Args:
        x: ``(B, T, C, H, W)`` prediction (the reconstruction).
        y: ``(B, T, C, H, W)`` target (the clip).
    Returns:
        A scalar ``≥ 0``; exactly 0 when ``x == y`` or when ``x − y`` is a constant.
    Pitfalls:
        The absolute value is taken *before* the difference of gradients (``| |∇x| − |∇y| |``), not after
        (``|∇x − ∇y|``); ``test_gradient_difference_loss`` requires 0 for a constant offset, a flat image to
        score worse than a blurred one, and the time axis (``dim 1``) to be included.
    """
    # TODO — Problem (vae_objective), §3, 2 points. Steps:
    #   1. For ``dim in (−1, −2, 1)`` (w, h, t): ``gx = |x.narrow(dim, 1, n − 1) − x.narrow(dim, 0, n − 1)|`` and the same ``gy``.
    #   2. Append ``(gx − gy).abs().mean()``.
    #   3. Return ``stack(terms).mean()``.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "gradient_difference or loss_terms or bilinear_baseline or reparameterize_and_kl"
    raise NotImplementedError


def vae_loss(video: torch.Tensor, recon: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor,
             lambda_gdl: float = 1.0, beta: float = 1e-4) -> dict[str, torch.Tensor]:
    """The VAE objective ``L1 + λ_gdl · GDL + β · KL`` (handout eq. 8), every term returned for logging.

    Args:
        video: ``(B, T, 3, S, S)`` the clip in ``[0, 1]``.
        recon: ``(B, T, 3, S, S)`` the decoder output (unclamped).
        mu, logvar: ``(B, T_lat, z, s, s)`` posterior parameters.
        lambda_gdl: weight of :func:`gradient_difference_loss` (1.0 in the reference run).
        beta: weight of :func:`kl_divergence` (1e-4 on per-element means).
    Returns:
        ``{"total", "l1", "gdl", "kl"}`` scalars with ``total = l1 + lambda_gdl · gdl + beta · kl``.
    Pitfalls:
        ``test_vae_loss_terms_add_up`` checks the sum with ``lambda_gdl = 0.5, beta = 1e-3`` and ``l1`` against
        the mean absolute error, so keep L1 (not MSE) and means (not sums).
    """
    # TODO — Problem (vae_objective), §3, 2 points. Steps:
    #   1. ``l1 = (recon − video).abs().mean()``.
    #   2. ``gdl = gradient_difference_loss(recon, video)``; ``kl = kl_divergence(mu, logvar)``.
    #   3. Return the dict with ``total`` as the weighted sum.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "gradient_difference or loss_terms or bilinear_baseline or reparameterize_and_kl"
    raise NotImplementedError


def bilinear_baseline(video: torch.Tensor) -> torch.Tensor:
    """The non-learned codec at the VAE's compression: 4× in space, 4× in time with the first frame kept.

    Keep frame 0 and every 4th frame, downsample each 4× with an antialiased bilinear filter, upsample
    back bilinearly, and hold each kept frame for the pixel frames :func:`latent_frame_of` maps to it
    (nearest in time). Any VAE worth training must beat this on PSNR / SSIM (it scores 20.0 dB / 0.57 on
    the UCF-101 test clips).

    Args:
        video: ``(B, T, C, H, W)`` in ``[0, 1]`` with ``T = 1 + 4k``.
    Returns:
        ``(B, T, C, H, W)`` in ``[0, 1]``.
    Pitfalls:
        ``test_bilinear_baseline`` requires frames 1 and 4 (and 5 and 8) of the output to be identical and
        frame 0 to differ from frame 1: the held frame for latent ``j ≥ 1`` is pixel frame ``4j``, and
        frame 0 stands alone. A constant video must come back unchanged to 1e-6.
    """
    # TODO — Problem (vae_objective), §3, 2 points. Steps:
    #   1. ``keep = [0] + list(range(4, T, 4))`` (the frames ``4j``, one per latent frame).
    #   2. ``small = F.interpolate(video[:, keep].reshape(−1, C, H, W), scale_factor=0.25, mode="bilinear", antialias=True, align_corners=False)``.
    #   3. ``big = F.interpolate(small, size=(H, W), mode="bilinear", align_corners=False).reshape(B, len(keep), C, H, W)``.
    #   4. ``idx = [latent_frame_of(t) for t in range(T)]``; return ``big[:, idx].clamp(0, 1)``.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "gradient_difference or loss_terms or bilinear_baseline or reparameterize_and_kl"
    raise NotImplementedError


# --------------------------------------------------------------------------- #
# §4  The latent DiT: Module 5's VideoDiT on normalised latents
# --------------------------------------------------------------------------- #


@dataclass
class LatentStats:
    """Per-channel mean / std of the training latents (Wan's ``latents_mean`` / ``latents_std``; SD's single
    ``scaling_factor`` is the one-channel version). Flow matching wants unit-variance data."""
    mean: torch.Tensor   # (z,)
    std: torch.Tensor    # (z,)

    def normalize(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.mean.to(z).view(1, 1, -1, 1, 1)) / self.std.to(z).view(1, 1, -1, 1, 1)

    def denormalize(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.std.to(z).view(1, 1, -1, 1, 1) + self.mean.to(z).view(1, 1, -1, 1, 1)

    @staticmethod
    def from_latents(mu: torch.Tensor) -> LatentStats:
        """``mu (N, T_lat, z, h, w)`` → stats over everything but the channel axis."""
        m = mu.transpose(2, 0).reshape(mu.shape[2], -1).float()
        return LatentStats(m.mean(1).cpu(), m.std(1).cpu())


def latent_dit_config(vae: VAEConfig, vocab_size: int, text_len: int = TEXT_LEN, patch: int = 2, d_model: int = 384,
                      num_layers: int = 10, num_heads: int = 6, d_ff: int = 1024) -> VideoDiTConfig:
    """Module 5's DiT config with the VAE's latent grid in place of pixels: the single architectural change.

    ``frame_size`` / ``num_frames`` / ``channels`` become ``(16, 9, 8)`` instead of ``(32, 16, 1)``; everything
    downstream (patchify, interleaved 3-D RoPE, adaLN-Zero, the mask channel, CFG) is untouched. With
    ``patch = 2`` the DiT sees ``9 · 8 · 8 = 576`` video tokens of ``2 · 2 · 8 = 32`` values plus 24 text tokens.

    Args:
        vae: the :class:`VAEConfig` (its ``latent_size``, ``latent_frames``, ``z_channels``).
        vocab_size: size of the text embedding (the TinyStories BPE: 10,000).
        text_len: caption tokens (``TEXT_LEN = 24``).
        patch: spatial patch on the latent grid (2, as CogVideoX; Wan and HunyuanVideo use 1 × 2 × 2).
        d_model, num_layers, num_heads, d_ff: the transformer's shape (defaults: the released 31M model).
    Returns:
        A :class:`VideoDiTConfig`.
    Pitfalls:
        ``test_latent_dit_config_is_module5_with_the_latent_grid`` checks ``(16, 9, 8, 2)`` and
        ``num_video_tokens == 576`` for the default VAE; pass the *latent* grid, not ``vae.size`` / ``vae.frames``.
    """
    # TODO — Problem (latent_dit), §4, 3 points. Steps:
    #   1. Return ``VideoDiTConfig(frame_size=vae.latent_size, num_frames=vae.latent_frames, channels=vae.z_channels, patch=patch, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, vocab_size=vocab_size, text_len=text_len)``.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "latent_dit_config or latent_stats or latent_flow or sample_latent or generate"
    raise NotImplementedError


def latent_flow_loss(model: VideoDiT, z0: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor,
                     clean_mask: torch.Tensor, generator: torch.Generator | None = None,
                     t: torch.Tensor | None = None, eps: torch.Tensor | None = None) -> torch.Tensor:
    """Flow-matching loss on normalised latents (handout eq. 12): Module 5's loss with ``to_flow`` removed.

    ``z0`` is already zero-mean, unit-variance per channel (:class:`LatentStats`), so it *is* the
    flow-space variable. ``x_t = (1 − t) z0 + t ε``; clean latent frames enter as ``z0`` and are excluded
    from the loss; the target is the velocity ``ε − z0``.

    Args:
        model: a :class:`VideoDiT` taking ``(x_t, t, text_ids, text_mask, clean_mask=…)``.
        z0: ``(B, T_lat, z, s, s)`` normalised latents.
        text_ids: ``(B, L)`` caption token ids.
        text_mask: ``(B, L)`` bool, True = real token.
        clean_mask: ``(B, T_lat)`` bool, True = this latent frame is given clean.
        generator: seeded generator for ``t`` and ``ε`` when they are not passed.
        t: ``(B,)`` flow times, or ``None`` → :func:`sample_t_logit_normal`.
        eps: ``(B, T_lat, z, s, s)`` noise, or ``None`` → ``randn``.
    Returns:
        A scalar: the MSE of the velocity over the generated (non-clean) frames, averaged per frame.
    Pitfalls:
        No ``to_flow`` and no clamping anywhere. ``test_latent_flow_loss_is_zero_for_the_oracle_and_skips_clean_frames``
        spies on the model's input: frame 0 must equal ``z0[:, 0]`` exactly and the other frames must be
        the straight-path interpolation; the oracle velocity must give a loss below 1e-8.
    """
    # TODO — Problem (latent_dit), §4, 3 points. Steps:
    #   1. Draw ``t`` (logit-normal) and ``eps`` (standard normal) if not given.
    #   2. ``x_t = interpolate(z0, eps, t)``; ``x_t = where(clean_mask.view(B, T, 1, 1, 1), z0, x_t)``.
    #   3. ``v = model(x_t, t, text_ids, text_mask, clean_mask=clean_mask)``.
    #   4. ``err = ((v − (eps − z0))²).mean(dim=(2, 3, 4))`` in fp32 → ``(B, T)``.
    #   5. Return ``(err · ~clean_mask).sum() / (~clean_mask).sum().clamp_min(1)``.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "latent_dit_config or latent_stats or latent_flow or sample_latent or generate"
    raise NotImplementedError


@torch.no_grad()
def sample_latent(model: VideoDiT, text_ids: torch.Tensor, text_mask: torch.Tensor, cond_z: torch.Tensor,
                  clean_mask: torch.Tensor, steps: int = 32, guidance: float = 1.0, method: str = "euler",
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """Sample normalised latents by integrating ``dx/dt = v`` from ``t = 1`` to ``0`` (handout eq. 13).

    Module 5's ``sample`` without ``to_flow`` / ``from_flow``: the clean latent frames from ``cond_z`` are
    re-imposed after every step (and at the Heun midpoint) and copied bit-for-bit at the end. The caller
    denormalises (:meth:`LatentStats.denormalize`) and decodes with the VAE.

    Args:
        model: the :class:`VideoDiT`.
        text_ids: ``(B, L)``; text_mask: ``(B, L)`` bool.
        cond_z: ``(B, T_lat, z, s, s)`` normalised conditioning latents (only the clean frames are read).
        clean_mask: ``(B, T_lat)`` bool, True = keep ``cond_z`` there.
        steps: Euler steps (32 at evaluation); Heun makes ``2 · steps − 1`` model calls.
        guidance: text CFG scale for :func:`predict_velocity` (1 = off).
        method: ``"euler"`` or ``"heun"``.
        generator: seeded generator for the initial noise.
    Returns:
        ``(B, T_lat, z, s, s)`` normalised latents, equal to ``cond_z`` on the clean frames.
    Pitfalls:
        No clamping: ``test_sample_latent_recovers_z0_and_keeps_clean_frames_without_clamping`` uses
        latents of magnitude ≈ 6 and a spy that asserts the clean frame is intact at *every* model call,
        and counts ``2 · steps − 1`` calls for Heun (the last step is plain Euler).
    """
    # TODO — Problem (latent_dit), §4, 3 points. Steps:
    #   1. ``x = randn(cond_z.shape)``; ``x = where(cm, cond_z, x)`` with ``cm = clean_mask.view(B, T, 1, 1, 1)``.
    #   2. ``ts = linspace(1, 0, steps + 1)``; for each step ``dt = t_cur − t_next``.
    #   3. ``v = predict_velocity(model, x, t_cur.expand(B), text_ids, text_mask, guidance, clean_mask)``; ``x_next = x − dt · v``.
    #   4. Heun and ``t_next > 0``: re-impose the clean frames on ``x_next``, ``v2 = predict_velocity(… x_next, t_next …)``, ``x_next = x − dt · (v + v2) / 2``.
    #   5. ``x = where(cm, cond_z, x_next)``; after the loop return ``where(cm, cond_z, x)``.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "latent_dit_config or latent_stats or latent_flow or sample_latent or generate"
    raise NotImplementedError


class LatentVideoModel:
    """VAE + stats + DiT glued together for sampling: ``generate(texts, first_frames | None)`` → pixels.

    I2V: the first *pixel* frame is encoded by the VAE — and because the causal VAE encodes frame 0 alone,
    latent frame 0 is a function of that frame only, so giving the DiT ``clean_mask[:, 0] = True`` conditions
    it on exactly the real first frame and nothing else. That is why Wan-I2V / CogVideoX-I2V can use a
    first-frame latent at all: with a non-causal VAE the first latent frame would already contain the future.
    T2V: ``first_frames=None`` → no clean frames (the clean mask is all False; the conditioning latent is zeros).
    """

    def __init__(self, vae: CausalVAE, stats: LatentStats, dit: VideoDiT, codec: TextCodec) -> None:
        self.vae, self.stats, self.dit, self.codec = vae, stats, dit, codec

    @property
    def device(self):
        return next(self.dit.parameters()).device

    @torch.no_grad()
    def encode_first_frame(self, frames: torch.Tensor) -> torch.Tensor:
        """The I2V condition: a pixel frame → its normalised latent, as a one-frame clip through the causal VAE.

        Args:
            frames: ``(B, 3, S, S)`` pixels in ``[0, 1]``.
        Returns:
            ``(B, 1, z, s, s)`` the normalised posterior mean; by causality it equals latent frame 0 of any
            clip that starts with this frame.
        Pitfalls:
            Use the mean, not a sample, and normalise with the *same* :class:`LatentStats` the DiT was
            trained with; ``test_latent_video_model_generate_i2v_and_t2v`` compares against
            ``stats.normalize(vae.encode(first[:, None])[0])``.
        """
        # TODO — Problem (latent_dit), §4, 3 points. Steps:
        #   1. ``mu, _ = self.vae.encode(frames[:, None])`` (add the time axis: ``(B, 1, 3, S, S)``).
        #   2. Return ``self.stats.normalize(mu)``.
        # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "latent_dit_config or latent_stats or latent_flow or sample_latent or generate"
        raise NotImplementedError

    @torch.no_grad()
    def generate(self, texts: list[str], first_frames: torch.Tensor | None, steps: int = 32, guidance: float = 1.0,
                 method: str = "euler", generator: torch.Generator | None = None, return_latent: bool = False):
        dev = self.device
        cfg = self.dit.cfg
        B = len(texts)
        ids, mask = self.codec.encode(texts, dev)
        cond = torch.zeros(B, cfg.num_frames, cfg.channels, cfg.frame_size, cfg.frame_size, device=dev)
        if first_frames is not None:
            cond[:, :1] = self.encode_first_frame(first_frames.to(dev))
            cm = make_clean_mask(B, cfg.num_frames, 1, dev)
        else:
            cm = make_clean_mask(B, cfg.num_frames, 0, dev)
        z = sample_latent(self.dit, ids, mask, cond, cm, steps, guidance, method, generator)
        zd = self.stats.denormalize(z)
        video = torch.cat([self.vae.decode(zd[i:i + 16]).clamp(0, 1) for i in range(0, B, 16)])   # decode in chunks
        if first_frames is not None:
            video[:, 0] = first_frames.to(dev)          # the given frame is returned exactly, as in Module 5
        return (video, z) if return_latent else video


# --------------------------------------------------------------------------- #
# §5  The judge: an action classifier trained on the same clips
# --------------------------------------------------------------------------- #


class ConvBlock3d(nn.Module):
    """``x → BN-SiLU-conv3 (stride) → BN-SiLU-conv3`` + strided 1×1×1 skip (a pre-activation ResNet unit)."""

    def __init__(self, cin: int, cout: int, stride: tuple[int, int, int]) -> None:
        super().__init__()
        self.bn1, self.conv1 = nn.BatchNorm3d(cin), nn.Conv3d(cin, cout, 3, stride, 1)
        self.bn2, self.conv2 = nn.BatchNorm3d(cout), nn.Conv3d(cout, cout, 3, 1, 1)
        self.skip = nn.Conv3d(cin, cout, 1, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.bn1(x)))
        h = self.conv2(F.silu(self.bn2(h)))
        return self.skip(x) + h


class ActionClassifier(nn.Module):
    """A small 3-D CNN (C3D / R3D-style) over ``(B, T, 3, S, S)`` clips in [0, 1]: stem ``Conv3d(3, w, (3, 5, 5),
    stride (1, 2, 2))`` → three :class:`ConvBlock3d` with stride ``(2, 2, 2)`` and widths ``2w, 4w, 8w`` →
    BN-SiLU → global average pool → ``features (B, 8w)`` → dropout → ``Linear(8w, num_classes)``.

    It is trained on the *real* clips only and then frozen: it labels generated clips (does the clip show
    the action the caption asked for?) and its penultimate features define the FVD-style distance in §6.
    """

    def __init__(self, num_classes: int = 101, width: int = 48, dropout: float = 0.3) -> None:
        super().__init__()
        w = width
        self.stem = nn.Conv3d(3, w, (3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2))
        self.blocks = nn.Sequential(ConvBlock3d(w, 2 * w, (2, 2, 2)), ConvBlock3d(2 * w, 4 * w, (2, 2, 2)),
                                    ConvBlock3d(4 * w, 8 * w, (2, 2, 2)))
        self.bn = nn.BatchNorm3d(8 * w)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(8 * w, num_classes)
        self.feature_dim = 8 * w

    def features(self, video: torch.Tensor) -> torch.Tensor:
        """The judge's penultimate features: stem, three strided blocks, BN-SiLU, global average pool.

        Args:
            video: ``(B, T, 3, S, S)`` in ``[0, 1]``.
        Returns:
            ``(B, 8w)`` (384-d at width 48); these define the Fréchet distance of :func:`frechet_distance`.
        Pitfalls:
            ``test_action_classifier_shapes_and_augment`` expects ``features`` of width ``8w`` and the
            logits from ``forward`` (dropout then ``fc``) on top of them; pooling before the final BN-SiLU
            changes the features the released checkpoint was trained with.
        """
        # TODO — Problem (judge), §5, 1 point. Steps:
        #   1. ``x = (video · 2 − 1).transpose(1, 2)`` → channel-first ``(B, 3, T, S, S)``.
        #   2. ``h = self.blocks(self.stem(x))`` → ``(B, 8w, T/8, S/16, S/16)``.
        #   3. Return ``silu(self.bn(h)).mean(dim=(2, 3, 4))``.
        # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "classifier or judge"
        raise NotImplementedError

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(self.features(video)))


def classifier_augment(video: torch.Tensor, generator: torch.Generator | None = None, pad: int = 4) -> torch.Tensor:
    """Random horizontal flip + random translation by up to ``pad`` pixels (replicate-padded crop), per clip."""
    video = augment(video, generator)
    B, T, C, H, W = video.shape
    x = F.pad(video.reshape(B, T * C, H, W), (pad, pad, pad, pad), mode="replicate")
    off = torch.randint(0, 2 * pad + 1, (B, 2), generator=generator)
    out = torch.stack([x[b, :, oy:oy + H, ox:ox + W] for b, (oy, ox) in enumerate(off.tolist())])
    return out.reshape(B, T, C, H, W)


@torch.no_grad()
def judge(classifier: ActionClassifier, video: torch.Tensor, labels: torch.Tensor, batch: int = 64) -> dict:
    """Run the frozen classifier over clips and report accuracy, per-clip predictions, ``p(asked)`` and features.

    Args:
        classifier: a trained :class:`ActionClassifier` (switched to ``eval``).
        video: ``(N, T, 3, S, S)`` in ``[0, 1]``.
        labels: ``(N,)`` the class each clip's caption asked for.
        batch: clips per forward pass.
    Returns:
        ``{"top1", "top5": floats; "pred": (N,) top-1 ids; "top5_pred": (N, 5); "p_asked": (N,) softmax
        probability of the asked class; "features": (N, 8w); "correct": (N,) bool}``.
    Pitfalls:
        ``test_judge_reports_accuracy_probabilities_and_features`` uses 4 classes: ``topk(5)`` must be
        clamped to ``num_classes`` or it raises, and then every label is in the top 5 (``top5 == 1.0``).
    """
    # TODO — Problem (judge), §5, 1 point. Steps:
    #   1. ``classifier.eval()``; loop over batches: ``f = classifier.features(v)``, ``p = softmax(classifier.fc(f))``.
    #   2. Concatenate; ``top5 = p.topk(min(5, num_classes)).indices``.
    #   3. ``top1 = (top5[:, 0] == labels)``, ``in5 = (top5 == labels[:, None]).any(1)``.
    #   4. Return the dict with the means of ``top1`` / ``in5`` as floats and ``p.gather(1, labels[:, None])`` as ``p_asked``.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "classifier or judge"
    raise NotImplementedError


# --------------------------------------------------------------------------- #
# §6  Evaluation: distribution, fidelity, motion — always with baselines
# --------------------------------------------------------------------------- #


def frechet_distance(f1: torch.Tensor, f2: torch.Tensor) -> float:
    """Fréchet distance ``‖μ₁ − μ₂‖² + tr(Σ₁ + Σ₂ − 2 (Σ₁ Σ₂)^{1/2})`` between Gaussian fits to two feature sets (handout eq. 14).

    This is FID / FVD's formula; with the §5 judge's features it is an **FVD-style** number comparable only
    between rows of the same table, never to published FVD. The trace of the matrix square root is
    computed as ``Σ sqrt(eig(Σ₁^{1/2} Σ₂ Σ₁^{1/2}))``, which needs only symmetric eigendecompositions (no
    ``scipy.linalg.sqrtm``, no complex round-off).

    Args:
        f1: ``(N₁, D)`` features of one set (e.g. generated clips).
        f2: ``(N₂, D)`` features of the other (e.g. real test clips).
    Returns:
        A Python float ``≥ 0`` (up to round-off), symmetric in its arguments.
    Pitfalls:
        ``test_frechet_distance_matches_the_closed_form`` expects ``10 ± 0.3`` for ``N(0, I)`` vs
        ``N((3, 0), diag(1, 4))`` (``9 + (1 − 2)²``) on 20,000 samples and ``< 1e-6`` for identical sets:
        ``torch.cov`` wants ``(D, N)``, and the eigenvalues must be clamped before the square root.
    """
    # TODO — Problem (evaluation), §6, 1 point. Steps:
    #   1. ``a, b = f1.double().cpu(), f2.double().cpu()``; ``mu1, mu2 = a.mean(0), b.mean(0)``; ``s1, s2 = cov(aᵀ), cov(bᵀ)``.
    #   2. ``e, v = eigh(s1)``; ``sqrt_s1 = (v · sqrt(clamp_min(e, 0))) @ vᵀ``.
    #   3. ``m = sqrt_s1 @ s2 @ sqrt_s1``; ``tr_sqrt = sqrt(clamp_min(eigvalsh((m + mᵀ) / 2), 0)).sum()``.
    #   4. Return ``float(‖mu1 − mu2‖² + tr(s1) + tr(s2) − 2 · tr_sqrt)``.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "frechet or motion"
    raise NotImplementedError


def motion_magnitude(video: torch.Tensor) -> torch.Tensor:
    """Per-clip mean absolute frame-to-frame difference in 8-bit grey levels (handout eq. 15).

    A model that copies the first frame scores ≈ 0 here whatever its PSNR says, which is why every table
    in §6 shows it next to the judge's accuracy.

    Args:
        video: ``(B, T, C, H, W)`` in ``[0, 1]``.
    Returns:
        ``(B,)`` floats: ``255 · mean |x[t + 1] − x[t]|`` over frames, channels and pixels.
    Pitfalls:
        ``test_motion_magnitude_and_baselines`` expects exactly 0 for a static clip and 255 for a clip
        that alternates between black and white frames; average over ``T − 1`` differences, not ``T``.
    """
    # TODO — Problem (evaluation), §6, 1 point. Steps:
    #   1. ``d = (video[:, 1:] − video[:, :−1]).abs()``.
    #   2. Return ``d.mean(dim=(1, 2, 3, 4)) · 255``.
    # Grader: RVIDEO_IMPL=skeleton python -m pytest modules/17_rvideo/test_rvideo.py -k "frechet or motion"
    raise NotImplementedError


def repeat_first_frame(video: torch.Tensor) -> torch.Tensor:
    """Baseline continuation: the first frame repeated for the whole clip."""
    return video[:, :1].expand_as(video).contiguous()


def random_same_class(video: torch.Tensor, labels: torch.Tensor, pool_video: torch.Tensor, pool_labels: torch.Tensor,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """Baseline: for every clip, a random *other* real clip of the same class from the pool (its own first
    frame is kept, so the comparison with the model's continuation is fair on frame 0)."""
    out = video.clone()
    for i in range(len(video)):
        cands = (pool_labels == labels[i]).nonzero().flatten()
        j = cands[torch.randint(0, len(cands), (1,), generator=generator)].item()
        out[i, 1:] = pool_video[j, 1:].to(out)
    return out


@dataclass
class ContinuationScores:
    """PSNR / SSIM of the first ``k`` generated frames against the true continuation."""
    psnr: float
    ssim: float
    k: int
    extra: dict = field(default_factory=dict)


def continuation_scores(gen: torch.Tensor, truth: torch.Tensor, k: int = 4) -> ContinuationScores:
    frames = torch.arange(1, 1 + k, device=gen.device)
    return ContinuationScores(psnr(gen, truth, frames).mean().item(), ssim(gen[:, 1:1 + k], truth[:, 1:1 + k]).mean().item(), k)
