"""Figures for the Module 17 handout (CPU only, no checkpoints, no training).

    python modules/17_rvideo/make_figures.py
    # → modules/17_rvideo/samples/fig_latent_pipeline.png, fig_temporal_receptive_field.png

Figure 1 draws the latent-video pipeline with every tensor shape at the module's sizes: a 33-frame
64 × 64 clip through the 3-D causal VAE to a (9, 8, 16, 16) latent, per-channel normalisation, the mask
channel and 2 × 2 patchify into 576 tokens next to 24 caption tokens, Module 5's DiT, and the way back.
Figure 2 draws the temporal receptive field of the causal VAE: which pixel frames each latent frame of
the encoder depends on and which latent frames each decoded pixel frame depends on. The dependency
pattern is *measured* on a randomly initialised tiny VAE (perturb one frame, see which outputs change),
so it comes from the architecture alone, not from a trained checkpoint.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nano_everything.rvideo import reference as R  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "samples"
OUT.mkdir(exist_ok=True)

INK, MUTED, ACCENT, ACCENT2, ACCENT3, PAPER = "#1f2937", "#9ca3af", "#2563eb", "#dc2626", "#059669", "#f8fafc"
FRAMES, SIZE, Z, LAT_T, LAT_S, PATCH, TEXT_LEN = 33, 64, 8, 9, 16, 2, 24


def box(ax, xy, w, h, text, fc="white", ec=INK, fs=8, lw=1.0, ls="-", color=INK):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02", facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color=color)


def arrow(ax, a, b, color=INK, lw=1.2, style="->"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, color=color, linewidth=lw))


def fig_latent_pipeline() -> None:
    pixels = 3 * FRAMES * SIZE * SIZE
    latents = Z * LAT_T * LAT_S * LAT_S
    tokens = LAT_T * (LAT_S // PATCH) ** 2
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    # --- top row: encode side (training) ---
    ax.text(0.2, 4.95, "training (the VAE is frozen; only the DiT learns)", fontsize=9, color=MUTED)
    box(ax, (0.2, 3.9), 2.3, 0.8, f"clip x\n(B, {FRAMES}, 3, {SIZE}, {SIZE}) in [0, 1]\n{pixels:,} values", fc=PAPER, fs=7.5)
    arrow(ax, (2.5, 4.3), (3.0, 4.3))
    box(ax, (3.0, 3.9), 2.0, 0.8, "3-D causal VAE\nencoder (§2)\n4× space, 4× time", fc="#dbeafe", ec=ACCENT, fs=7.5)
    arrow(ax, (5.0, 4.3), (5.5, 4.3))
    box(ax, (5.5, 3.9), 2.3, 0.8, f"μ, log σ²\n(B, {LAT_T}, {Z}, {LAT_S}, {LAT_S}) each\n{latents:,} values = {pixels / latents:.0f}× fewer",
        fc=PAPER, fs=7.5)
    arrow(ax, (7.8, 4.3), (8.3, 4.3))
    box(ax, (8.3, 3.9), 2.2, 0.8, "z = μ + σ ε, then\n(z − μ_c) / σ_c\n(LatentStats, §4)", fc=PAPER, fs=7.5)
    arrow(ax, (10.5, 4.3), (11.0, 4.3))
    box(ax, (11.0, 3.9), 2.2, 0.8, "z₀ normalised\nzero mean, unit var\nper channel", fc="#dcfce7", ec=ACCENT3, fs=7.5)
    # --- middle: the DiT's sequence ---
    ax.text(0.2, 3.35, "what Module 5's VideoDiT sees (unchanged code, one config change)", fontsize=9, color=MUTED)
    # text tokens
    for j in range(TEXT_LEN):
        ax.add_patch(Rectangle((0.2 + j * 0.115, 2.75), 0.11, 0.3, facecolor=ACCENT if j < 7 else "#e5e7eb",
                               edgecolor="white", linewidth=0.4))
    ax.text(0.2, 2.65, f"{TEXT_LEN} caption tokens\n(7 real + eos padding;\ngrey = masked as keys)",
            fontsize=7, color=INK, va="top")
    # video tokens: 9 frames × 64 patches
    x0 = 3.3
    for t in range(LAT_T):
        for k in range(8):
            ax.add_patch(Rectangle((x0 + t * 1.05 + k * 0.12, 2.75), 0.11, 0.3,
                                   facecolor=ACCENT2 if t == 0 else "#fca5a5", edgecolor="white", linewidth=0.4, alpha=0.9))
        ax.text(x0 + t * 1.05 + 0.48, 3.1, f"t={t}", fontsize=6.5, color=INK, ha="center")
    ax.text(x0, 2.65, f"{tokens} video tokens: {LAT_T} latent frames × ({LAT_S}/{PATCH})² = 64 patches of "
            f"{PATCH}×{PATCH}×{Z} = 32 values (+1 mask channel → 36 in); dark red = clean frame 0 (I2V)",
            fontsize=7, color=INK, va="top")
    ax.text(x0, 2.45, f"sequence length N = {TEXT_LEN} + {tokens} = {TEXT_LEN + tokens}; 3-D RoPE ids (t, h, w) on the latent grid; "
            "adaLN-Zero on the flow time; loss on generated frames only", fontsize=7, color=INK, va="top")
    # --- bottom row: sampling side ---
    ax.text(0.2, 1.95, "sampling (play / eval)", fontsize=9, color=MUTED)
    box(ax, (0.2, 0.9), 2.3, 0.8, f"first frame (B, 3, {SIZE}, {SIZE})\n+ caption\n(T2V: caption only)", fc=PAPER, fs=7.5)
    arrow(ax, (2.5, 1.3), (3.0, 1.3))
    box(ax, (3.0, 0.9), 2.0, 0.8, "encode as a 1-frame\nclip → latent frame 0\n(causal: image latent)", fc="#dbeafe", ec=ACCENT, fs=7.5)
    arrow(ax, (5.0, 1.3), (5.5, 1.3))
    box(ax, (5.5, 0.9), 2.3, 0.8, "sample_latent: x₁ = ε,\n32 Euler steps, clean frame\nre-imposed every step, CFG 2", fc=PAPER, fs=7.5)
    arrow(ax, (7.8, 1.3), (8.3, 1.3))
    box(ax, (8.3, 0.9), 2.2, 0.8, "denormalise\nz = z₀ σ_c + μ_c\n(no clamp)", fc=PAPER, fs=7.5)
    arrow(ax, (10.5, 1.3), (11.0, 1.3))
    box(ax, (11.0, 0.9), 2.2, 0.8, f"VAE decoder → clamp\n(B, {FRAMES}, 3, {SIZE}, {SIZE})\nframe 0 := given frame", fc="#dcfce7", ec=ACCENT3, fs=7.5)
    # vertical links to the DiT strip
    arrow(ax, (12.1, 3.9), (12.1, 3.2), color=MUTED)
    arrow(ax, (6.65, 2.3), (6.65, 1.7), color=MUTED)
    ax.text(0.2, 0.3, "Compression: 3·33·64·64 = 405,504 pixel values → 8·9·16·16 = 18,432 latent values (22×). "
            "Wan 2.1 (4×8×8, 16 ch) on 81×480×832: 97,044,480 → 21·60·104·16 = 2,096,640 (46×); its 1×2×2 patches give 32,760 DiT tokens.",
            fontsize=7, color=INK, va="top")
    fig.suptitle("Figure 1. The latent-video pipeline at this module's shapes: pixels → causal-VAE latents → "
                 "normalised tokens → Module 5's DiT → pixels", fontsize=10.5, color=INK, y=0.985)
    fig.savefig(OUT / "fig_latent_pipeline.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def dependency_patterns(frames: int = FRAMES) -> tuple[torch.Tensor, torch.Tensor]:
    """Measured temporal dependencies of a randomly initialised tiny VAE: ``enc[j, t]`` = latent frame ``j``
    changes when pixel frame ``t`` changes; ``dec[t, j]`` = pixel frame ``t`` changes when latent frame ``j`` changes."""
    torch.manual_seed(0)
    vae = R.CausalVAE(R.VAEConfig(channels=(8, 16, 32), z_channels=4, frames=frames, size=16)).eval()
    lat_t = vae.cfg.latent_frames
    x = torch.rand(1, frames, 3, 16, 16)
    with torch.no_grad():
        mu, _ = vae.encode(x)
        enc = torch.zeros(lat_t, frames, dtype=torch.bool)
        for t in range(frames):
            x2 = x.clone()
            x2[:, t] = torch.rand_like(x2[:, t])
            enc[:, t] = (vae.encode(x2)[0] != mu).flatten(2).any(-1)[0]
        z = torch.randn(1, lat_t, 4, 4, 4)
        y = vae.decode(z)
        dec = torch.zeros(frames, lat_t, dtype=torch.bool)
        for j in range(lat_t):
            z2 = z.clone()
            z2[:, j] += 1.0
            dec[:, j] = (vae.decode(z2) != y).flatten(2).any(-1)[0]
    return enc, dec


def fig_temporal_receptive_field() -> None:
    enc, dec = dependency_patterns()
    lat_t = enc.shape[0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.22})
    # encoder: rows = latent frames, cols = pixel frames
    ax = axes[0]
    for j in range(lat_t):
        for t in range(FRAMES):
            if enc[j, t]:
                own = (t == 0 and j == 0) or (j >= 1 and 4 * j - 3 <= t <= 4 * j)
                ax.add_patch(Rectangle((t, j), 1, 1, facecolor=ACCENT if own else "#bfdbfe", edgecolor="white", linewidth=0.5))
            else:
                ax.add_patch(Rectangle((t, j), 1, 1, facecolor="white", edgecolor="#e5e7eb", linewidth=0.4))
    ax.set_xlim(0, FRAMES)
    ax.set_ylim(lat_t, 0)
    ax.set_aspect("equal")
    ax.set_xticks([0.5] + [4 * j + 0.5 for j in range(1, 9)])
    ax.set_xticklabels(["0"] + [str(4 * j) for j in range(1, 9)], fontsize=8)
    ax.set_yticks([j + 0.5 for j in range(lat_t)])
    ax.set_yticklabels([str(j) for j in range(lat_t)], fontsize=8)
    ax.set_xlabel("pixel frame t (33 frames, 8 fps)", fontsize=9, color=INK)
    ax.set_ylabel("latent frame j", fontsize=9, color=INK)
    ax.set_title("Encoder: which pixel frames latent frame j depends on\n"
                 "dark = the frames it summarises (4j−3 … 4j; frame 0 alone)\n"
                 "light = earlier frames (causal context); white = the future, never",
                 fontsize=8.5, color=INK, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    # decoder: rows = pixel frames (shown transposed: cols = pixel frames, rows = latent frames) for the same layout
    ax = axes[1]
    for j in range(lat_t):
        for t in range(FRAMES):
            if dec[t, j]:
                own = R.latent_frame_of(t) == j
                ax.add_patch(Rectangle((t, j), 1, 1, facecolor=ACCENT3 if own else "#bbf7d0", edgecolor="white", linewidth=0.5))
            else:
                ax.add_patch(Rectangle((t, j), 1, 1, facecolor="white", edgecolor="#e5e7eb", linewidth=0.4))
    ax.set_xlim(0, FRAMES)
    ax.set_ylim(lat_t, 0)
    ax.set_aspect("equal")
    ax.set_xticks([0.5] + [4 * j + 0.5 for j in range(1, 9)])
    ax.set_xticklabels(["0"] + [str(4 * j) for j in range(1, 9)], fontsize=8)
    ax.set_yticks([j + 0.5 for j in range(lat_t)])
    ax.set_yticklabels([str(j) for j in range(lat_t)], fontsize=8)
    ax.set_xlabel("decoded pixel frame t", fontsize=9, color=INK)
    ax.set_ylabel("latent frame j", fontsize=9, color=INK)
    ax.set_title("Decoder: which latent frames pixel frame t depends on\n"
                 "dark = its own latent frame latent_frame_of(t)\n"
                 "light = earlier latents; white = later latents, never",
                 fontsize=8.5, color=INK, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.suptitle("Figure 2. Temporal receptive field of the 3-D causal VAE (measured on the architecture at random init): "
                 "latent frame 0 is a function of pixel frame 0 alone", fontsize=10, color=INK, y=0.98)
    fig.subplots_adjust(top=0.72, bottom=0.14)
    fig.savefig(OUT / "fig_temporal_receptive_field.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_latent_pipeline()
    fig_temporal_receptive_field()
    print("wrote", OUT / "fig_latent_pipeline.png", OUT / "fig_temporal_receptive_field.png")
