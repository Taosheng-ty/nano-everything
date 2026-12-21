"""Real video: text + first frame → video in the latent space of a 3-D causal VAE.

Reference solution for ``modules/17_rvideo/README.md`` (Module 17). Module 5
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

import math
import re
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nano_everything.video.reference import (  # noqa: F401  (re-exported: the DiT is Module 5's)
    TextCodec, VideoDiT, VideoDiTConfig, apply_condition_dropout, interpolate, make_clean_mask, predict_velocity,
    psnr, sample_t_logit_normal, ssim,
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
    """Source frame index for every target frame at ``dst_fps``: frame ``k`` is the source frame nearest to
    time ``k / dst_fps`` (``round(k · src_fps / dst_fps)``), stopping before the source runs out. Returns an
    int64 array of length ``floor((num_src - 1) · dst_fps / src_fps) + 1``."""
    n = int(math.floor((num_src - 1) * dst_fps / src_fps)) + 1
    idx = np.round(np.arange(n) * src_fps / dst_fps).astype(np.int64)
    return np.minimum(idx, num_src - 1)


def windows(num_frames: int, length: int = FRAMES, stride: int | None = None) -> list[tuple[int, int]]:
    """``(start, end)`` windows of ``length`` frames every ``stride`` frames (default ``length``: non-overlapping),
    left-aligned, dropping the remainder. Train clips use ``stride = 16`` (a 2 s hop, so a 7 s video gives two
    half-overlapping windows); test clips are non-overlapping."""
    stride = stride or length
    return [(s, s + length) for s in range(0, num_frames - length + 1, stride)]


def center_crop_resize(frames: np.ndarray, size: int = SIZE) -> torch.Tensor:
    """``(T, H, W, 3) uint8`` → ``(T, 3, size, size) uint8``: centre crop to a square, then area-antialiased
    bilinear resize (``F.interpolate(antialias=True)``)."""
    T, H, W, _ = frames.shape
    s = min(H, W)
    y0, x0 = (H - s) // 2, (W - s) // 2
    x = torch.from_numpy(np.array(frames[:, y0:y0 + s, x0:x0 + s], copy=True)).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return x.round().clamp(0, 255).to(torch.uint8)


def to_float(video_u8: torch.Tensor) -> torch.Tensor:
    """uint8 ``(..., 3, H, W)`` → float in [0, 1]."""
    return video_u8.float().div_(255.0)


class ClipDataset:
    """Memory-mapped uint8 clips ``(N, T, 3, S, S)`` + class ids, as written by ``rvideo_prepare``.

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
        return self.conv(F.pad(x, (0, 0, 0, 0, self.time_pad, 0)))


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
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return (out * self.gamma.view(1, -1, 1, 1, 1)).to(x.dtype)


class ResBlock3d(nn.Module):
    """``skip(x) + conv2(silu(norm2(conv1(silu(norm1(x))))))`` with causal 3×3×3 convs and :class:`ChannelRMSNorm`;
    ``skip`` is a 1×1×1 conv when ``cin != cout`` else identity (Wan's ``ResidualBlock`` without dropout)."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.norm1, self.conv1 = ChannelRMSNorm(cin), CausalConv3d(cin, cout, 3)
        self.norm2, self.conv2 = ChannelRMSNorm(cout), CausalConv3d(cout, cout, 3)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return self.skip(x) + h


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
        assert (x.shape[2] - 1) % 2 == 0, f"temporal down wants 1 + 2k frames, got {x.shape[2]}"
        if x.shape[2] == 1:                                                     # a single frame: an image
            return x
        return torch.cat([x[:, :, :1], self.conv(x)], dim=2)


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
        B, C, T, H, W = x.shape
        y = self.conv(x)[:, :, 1:]                                              # (B, 2C, k, H, W)
        y = y.reshape(B, 2, C, T - 1, H, W).permute(0, 2, 3, 1, 4, 5).reshape(B, C, 2 * (T - 1), H, W)
        return torch.cat([x[:, :, :1], y], dim=2)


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
        x = (video * 2.0 - 1.0).transpose(1, 2)                                 # (B, 3, T, H, W)
        h = self.encoder(x).transpose(1, 2)                                     # (B, T_lat, 2z, h, w)
        mu, logvar = h.chunk(2, dim=2)
        return mu, logvar.clamp(-30.0, 20.0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        y = self.decoder(z.transpose(1, 2)).transpose(1, 2)                     # (B, T, 3, H, W) in flow space
        return (y + 1.0) / 2.0

    def forward(self, video: torch.Tensor, generator: torch.Generator | None = None):
        mu, logvar = self.encode(video)
        z = reparameterize(mu, logvar, generator)
        return self.decode(z), mu, logvar

    @torch.no_grad()
    def reconstruct(self, video: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode(video)
        return self.decode(mu).clamp(0.0, 1.0)


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """``mu + exp(logvar / 2) · ε``, ``ε`` drawn from ``generator`` (on its device) when given."""
    eps = torch.randn(mu.shape, generator=generator, device=generator.device if generator is not None else mu.device,
                      dtype=mu.dtype).to(mu.device)
    return mu + torch.exp(0.5 * logvar) * eps


def latent_frame_of(pixel_frame: int) -> int:
    """Which latent frame a pixel frame lands in: frame 0 → 0; frame ``t >= 1`` → ``1 + (t - 1) // 4``
    (latent ``j >= 1`` summarises pixel frames ``4j - 3 .. 4j``)."""
    return 0 if pixel_frame == 0 else 1 + (pixel_frame - 1) // 4


# --------------------------------------------------------------------------- #
# §3  VAE objective
# --------------------------------------------------------------------------- #


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Mean over every latent element of ``KL(N(mu, σ²) || N(0, 1)) = 0.5 (mu² + σ² − 1 − log σ²)``."""
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).mean()


def gradient_difference_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Gradient-difference loss (Mathieu, Couprie & LeCun 2016) on ``(B, T, C, H, W)`` videos: the mean over the
    three finite differences (``w``, ``h`` and ``t``) of ``| |∇x| − |∇y| |``. It penalises blurred edges and
    smeared motion that a plain L1 tolerates, and stands in for the LPIPS / GAN terms real VAEs train with
    (OMITTED: both need a pretrained network or a discriminator)."""
    terms = []
    for dim in (-1, -2, 1):
        gx = (x.narrow(dim, 1, x.shape[dim] - 1) - x.narrow(dim, 0, x.shape[dim] - 1)).abs()
        gy = (y.narrow(dim, 1, y.shape[dim] - 1) - y.narrow(dim, 0, y.shape[dim] - 1)).abs()
        terms.append((gx - gy).abs().mean())
    return torch.stack(terms).mean()


def vae_loss(video: torch.Tensor, recon: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor,
             lambda_gdl: float = 1.0, beta: float = 1e-4) -> dict[str, torch.Tensor]:
    """``total = L1(recon, video) + λ_gdl · GDL + β · KL`` (all means); returns every term for logging."""
    l1 = (recon - video).abs().mean()
    gdl = gradient_difference_loss(recon, video)
    kl = kl_divergence(mu, logvar)
    return {"total": l1 + lambda_gdl * gdl + beta * kl, "l1": l1, "gdl": gdl, "kl": kl}


def bilinear_baseline(video: torch.Tensor) -> torch.Tensor:
    """The non-learned codec at the same compression: keep frame 0 and every 4th frame, downsample 4× in space
    with an antialiased bilinear filter, then upsample back (bilinear in space, nearest in time). Any VAE
    worth training must beat this on PSNR / SSIM."""
    B, T, C, H, W = video.shape
    keep = [0] + list(range(4, T, 4))
    small = F.interpolate(video[:, keep].reshape(-1, C, H, W), scale_factor=0.25, mode="bilinear",
                          antialias=True, align_corners=False)
    big = F.interpolate(small, size=(H, W), mode="bilinear", align_corners=False).reshape(B, len(keep), C, H, W)
    idx = torch.tensor([latent_frame_of(t) for t in range(T)], device=video.device)
    return big[:, idx].clamp(0, 1)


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
    """**The single change** from Module 5: the DiT's ``frame_size`` / ``num_frames`` / ``channels`` become the
    VAE's latent grid (``16``, ``9``, ``8``) instead of pixels (``32``, ``16``, ``1``). Everything downstream —
    patchify, interleaved 3-D RoPE, adaLN-Zero, mask channel, CFG — is untouched."""
    return VideoDiTConfig(frame_size=vae.latent_size, num_frames=vae.latent_frames, channels=vae.z_channels,
                          patch=patch, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff,
                          vocab_size=vocab_size, text_len=text_len)


def latent_flow_loss(model: VideoDiT, z0: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor,
                     clean_mask: torch.Tensor, generator: torch.Generator | None = None,
                     t: torch.Tensor | None = None, eps: torch.Tensor | None = None) -> torch.Tensor:
    """Module 5's ``flow_matching_loss`` with ``to_flow`` removed: ``z0`` is already a normalised latent
    (zero mean, unit variance per channel), so it *is* the flow-space variable. ``x_t = (1 − t) z0 + t ε``,
    clean latent frames enter as ``z0`` and are excluded; target ``ε − z0``; MSE over generated frames."""
    B, T = z0.shape[:2]
    if t is None:
        t = sample_t_logit_normal(B, generator, device=z0.device)
    if eps is None:
        eps = torch.randn(z0.shape, generator=generator, device=generator.device if generator is not None else z0.device).to(z0)
    x_t = interpolate(z0, eps, t)
    cm = clean_mask.view(B, T, 1, 1, 1)
    x_t = torch.where(cm, z0, x_t)
    v = model(x_t, t, text_ids, text_mask, clean_mask=clean_mask)
    err = ((v.float() - (eps - z0).float()) ** 2).mean(dim=(2, 3, 4))
    gen = ~clean_mask
    return (err * gen).sum() / gen.sum().clamp_min(1)


@torch.no_grad()
def sample_latent(model: VideoDiT, text_ids: torch.Tensor, text_mask: torch.Tensor, cond_z: torch.Tensor,
                  clean_mask: torch.Tensor, steps: int = 32, guidance: float = 1.0, method: str = "euler",
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """Module 5's ``sample`` without ``to_flow`` / ``from_flow``: integrates ``dx/dt = v`` from ``t = 1`` to ``0``
    on normalised latents, re-imposing the clean latent frames from ``cond_z`` after every step (and at the
    Heun midpoint), and copying them bit-for-bit at the end. Decode the result with the VAE after
    :meth:`LatentStats.denormalize`."""
    B, T = clean_mask.shape
    dev = cond_z.device
    x = torch.randn(cond_z.shape, generator=generator, device=generator.device if generator is not None else dev).to(cond_z)
    cm = clean_mask.view(B, T, 1, 1, 1)
    x = torch.where(cm, cond_z, x)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    for i in range(steps):
        t_cur, t_next = ts[i], ts[i + 1]
        dt = t_cur - t_next
        v = predict_velocity(model, x, t_cur.expand(B), text_ids, text_mask, guidance, clean_mask)
        x_next = x - dt * v
        if method == "heun" and t_next > 0:
            x_next = torch.where(cm, cond_z, x_next)
            v2 = predict_velocity(model, x_next, t_next.expand(B), text_ids, text_mask, guidance, clean_mask)
            x_next = x - dt * 0.5 * (v + v2)
        x = torch.where(cm, cond_z, x_next)
    return torch.where(cm, cond_z, x)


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
        """``(B, 3, S, S)`` pixel frames → normalised latent ``(B, 1, z, s, s)`` (a one-frame clip through the VAE)."""
        mu, _ = self.vae.encode(frames[:, None])
        return self.stats.normalize(mu)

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
        x = (video * 2.0 - 1.0).transpose(1, 2)
        h = self.blocks(self.stem(x))
        return F.silu(self.bn(h)).mean(dim=(2, 3, 4))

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
    """Top-1 / top-5 accuracy of the classifier on ``video`` against ``labels``, plus per-clip predictions,
    the probability it assigns to the asked class, and the penultimate features."""
    classifier.eval()
    feats, probs = [], []
    for i in range(0, len(video), batch):
        v = video[i:i + batch]
        f = classifier.features(v)
        feats.append(f)
        probs.append(F.softmax(classifier.fc(f), dim=-1))
    feats, probs = torch.cat(feats), torch.cat(probs)
    top5 = probs.topk(min(5, probs.shape[-1]), dim=-1).indices
    labels = labels.to(probs.device)
    top1 = (top5[:, 0] == labels).float()
    in5 = (top5 == labels[:, None]).any(1).float()
    return {"top1": top1.mean().item(), "top5": in5.mean().item(), "pred": top5[:, 0], "top5_pred": top5,
            "p_asked": probs.gather(1, labels[:, None])[:, 0], "features": feats, "correct": top1.bool()}


# --------------------------------------------------------------------------- #
# §6  Evaluation: distribution, fidelity, motion — always with baselines
# --------------------------------------------------------------------------- #


def frechet_distance(f1: torch.Tensor, f2: torch.Tensor) -> float:
    """``||μ1 − μ2||² + tr(Σ1 + Σ2 − 2 (Σ1 Σ2)^{1/2})`` between Gaussian fits to two feature sets ``(N, D)``,
    in float64. The matrix square root uses ``tr((Σ1 Σ2)^{1/2}) = Σ sqrt(eig(Σ1^{1/2} Σ2 Σ1^{1/2}))``, which
    needs only symmetric eigendecompositions. This is FID / FVD's formula; with the §5 judge's features it is
    an **FVD-style** number comparable only between rows of the same table, never to published FVD."""
    a, b = f1.double().cpu(), f2.double().cpu()
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = torch.cov(a.T), torch.cov(b.T)
    e, v = torch.linalg.eigh(s1)
    sqrt_s1 = (v * e.clamp_min(0).sqrt()) @ v.T
    m = sqrt_s1 @ s2 @ sqrt_s1
    tr_sqrt = torch.linalg.eigvalsh((m + m.T) / 2).clamp_min(0).sqrt().sum()
    return float((mu1 - mu2).pow(2).sum() + torch.trace(s1) + torch.trace(s2) - 2 * tr_sqrt)


def motion_magnitude(video: torch.Tensor) -> torch.Tensor:
    """Per-clip mean absolute difference between consecutive frames, in 8-bit grey levels (``× 255``):
    a model that copies the first frame scores ≈ 0 here whatever its PSNR says."""
    return (video[:, 1:] - video[:, :-1]).abs().mean(dim=(1, 2, 3, 4)) * 255.0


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
