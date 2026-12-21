"""Figures for the Module 16 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/16_quant/make_figures.py
    # → modules/16_quant/results/fig_group_quant.png, fig_block_floats.png, fig_w4a16_dataflow.png

Figure 1 draws what a weight matrix becomes under per-tensor, per-channel and group-wise
quantization (where the scales and zero points live), the nibble packing of a group, and the
bit cost per weight that follows. Figure 2 draws the MXFP4 and NVFP4 block layouts byte by
byte, the e2m1 grid next to the int4 grid, and what happens to a block whose maximum is 7·s
under a power-of-two scale (saturation) versus an e4m3 scale (exact). Figure 3 draws the data
flow of the W4A16 kernel: packed codes, scales and zeros stream from HBM once, are split and
dequantized in registers, and meet the activation tile in ``tl.dot`` without an fp16 copy of
the weight ever existing.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

INK, MUTED, ACCENT, ACCENT2, ACCENT3, PAPER = "#1f2937", "#9ca3af", "#2563eb", "#dc2626", "#059669", "#f8fafc"
GROUP_COLORS = ["#bfdbfe", "#fecaca", "#bbf7d0", "#fde68a"]


def _box(ax, x, y, w, h, text, fc="white", ec=INK, fs=8, lw=1.0, color=INK, style="round,pad=0.02"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=fc, edgecolor=ec, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color)


def _arrow(ax, x0, y0, x1, y1, color=INK, lw=1.2, text=None, fs=7, dy=0.012):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=color, linewidth=lw))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=fs, color=color)


def fig_group_quant() -> None:
    """Where the scales live, and what they cost."""
    N, K, g = 6, 16, 4   # toy matrix: 6 rows × 16 columns, groups of 4
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.1, 1.1, 1.1, 1.0], "wspace": 0.18})
    panels = [
        ("per-tensor  (g = 0)", "one (s, z) for the matrix"),
        ("per-channel  (g = None)", "one (s, z) per output row"),
        (f"group-wise  (g = {g})", "one (s, z) per g columns of a row"),
    ]
    for ax, (title, sub) in zip(axes[:3], panels):
        ax.set_xlim(-0.5, K + 5.2)
        ax.set_ylim(-2.6, N + 2.0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(K / 2, N + 1.55, title, ha="center", va="bottom", fontsize=10, color=INK)
        ax.text(K / 2, N + 0.35, sub, ha="center", va="bottom", fontsize=8, color=MUTED)
        for r in range(N):
            for c in range(K):
                if "tensor" in title:
                    fc = GROUP_COLORS[0]
                elif "channel" in title:
                    fc = GROUP_COLORS[r % 4]
                else:
                    fc = GROUP_COLORS[(c // g) % 4]
                ax.add_patch(Rectangle((c, N - 1 - r), 1, 1, facecolor=fc, edgecolor="white", linewidth=0.6))
                ax.text(c + 0.5, N - 0.5 - r, "u", ha="center", va="center", fontsize=6, color=INK)
        # the parameters
        if "tensor" in title:
            _box(ax, K + 0.6, N / 2 - 0.9, 4.3, 1.8, "s (fp32)\nz (u8)", fc=GROUP_COLORS[0], fs=7)
            ax.text(K / 2, -0.8, f"{N}·{K} codes + 1 scale + 1 zero", ha="center", va="top", fontsize=8, color=INK)
        elif "channel" in title:
            for r in range(N):
                _box(ax, K + 0.6, N - 1 - r + 0.1, 4.3, 0.8, "s, z", fc=GROUP_COLORS[r % 4], fs=7)
            ax.text(K / 2, -0.8, f"{N}·{K} codes + {N} scales + {N} zeros", ha="center", va="top", fontsize=8, color=INK)
        else:
            for c in range(K // g):
                _box(ax, c * g + 0.15, -1.25, g - 0.3, 0.9, "s, z", fc=GROUP_COLORS[c % 4], fs=7)
            ax.text(K / 2, -1.6, f"{N}·{K} codes + {N}·{K // g} scales + {N}·{K // g} zeros", ha="center", va="top",
                    fontsize=8, color=INK)
    # panel 4: nibble packing of one int4-g128 group and the bits-per-weight arithmetic
    ax = axes[3]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("one int4-g128 group, as stored", fontsize=10, color=INK, pad=2)
    ax.text(5, 9.3, "codes u₀ … u₁₂₇ (4 bits each)", ha="center", va="center", fontsize=8, color=INK)
    for i in range(8):
        ax.add_patch(Rectangle((1 + i * 1.0, 7.9), 1.0, 0.8, facecolor=GROUP_COLORS[2], edgecolor="white", linewidth=0.6))
        ax.text(1.5 + i, 8.3, f"u{i}" if i < 7 else "…", ha="center", va="center", fontsize=7, color=INK)
    for i in range(4):
        ax.add_patch(Rectangle((1 + i * 2.0, 6.0), 2.0, 0.9, facecolor="white", edgecolor=INK, linewidth=0.9))
        ax.text(1.5 + i * 2.0, 6.45, f"u{2*i}", ha="center", va="center", fontsize=7, color=ACCENT)
        ax.text(2.5 + i * 2.0, 6.45, f"u{2*i+1}", ha="center", va="center", fontsize=7, color=ACCENT2)
        ax.plot([2.0 + i * 2.0, 2.0 + i * 2.0], [6.0, 6.9], color=MUTED, linewidth=0.6)
        _arrow(ax, 1.5 + i * 1.0 + 0.5 * i, 7.85, 2.0 + i * 2.0, 6.95, color=MUTED, lw=0.7)
    ax.text(5, 5.55, "64 bytes: even code in the low nibble, odd code in the high nibble",
            ha="center", va="center", fontsize=7.5, color=INK)
    _box(ax, 0.6, 3.9, 4.2, 0.9, "scale s: fp32, 32 bits", fc=GROUP_COLORS[0], fs=6.8)
    _box(ax, 5.2, 3.9, 4.2, 0.9, "zero z: uint8, 8 bits", fc=GROUP_COLORS[1], fs=6.8)
    ax.text(5, 2.8, "bits per weight = 4 + (32 + 8) / g", ha="center", va="center", fontsize=9, color=INK)
    ax.text(5, 1.9, "g = 128 → 4.31      g = 32 → 5.25      g = 16 → 6.5", ha="center", va="center", fontsize=8.5, color=INK)
    ax.text(5, 0.9, "(MXFP4: 4 + 8/32 = 4.25;  NVFP4: 4 + 8/16 = 4.5)", ha="center", va="center", fontsize=8, color=MUTED)
    fig.suptitle("Figure 1. Where the quantization parameters live, and what a 4-bit weight really costs",
                 fontsize=11, color=INK, y=0.98)
    fig.savefig(OUT / "fig_group_quant.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_block_floats() -> None:
    """MXFP4 vs NVFP4: the bytes of one block, the e2m1 grid, and the scale rule."""
    fig = plt.figure(figsize=(13, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.55, 1.0], hspace=0.6, wspace=0.15)
    # (a) block layouts
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(-0.5, 36)
    ax.set_ylim(0.6, 3.7)
    ax.axis("off")
    ax.set_title("(a) one block as stored: 4-bit e2m1 codes (two per byte) plus an 8-bit block scale",
                 fontsize=10, color=INK, loc="left")
    # MXFP4: 32 codes → 16 bytes + 1 e8m0
    y = 2.6
    ax.text(-0.3, y + 0.4, "MXFP4", ha="right", va="center", fontsize=9, color=INK, fontweight="bold")
    for b in range(16):
        ax.add_patch(Rectangle((b * 1.0, y), 1.0, 0.8, facecolor=GROUP_COLORS[0], edgecolor="white", linewidth=0.6))
        ax.text(b + 0.5, y + 0.4, f"{2*b}|{2*b+1}", ha="center", va="center", fontsize=5.5, color=INK)
    ax.add_patch(Rectangle((16.4, y), 1.0, 0.8, facecolor=GROUP_COLORS[3], edgecolor=INK, linewidth=0.8))
    ax.text(16.9, y + 0.4, "e8m0", ha="center", va="center", fontsize=6, color=INK)
    ax.text(18.0, y + 0.4, "= 17 bytes per 32 weights = 4.25 bits/weight;   scale = 2ᵉ, e ∈ [−127, 127]",
            ha="left", va="center", fontsize=8.5, color=INK)
    # NVFP4: 16 codes → 8 bytes + 1 e4m3 (+ fp32 per tensor)
    y = 0.9
    ax.text(-0.3, y + 0.4, "NVFP4", ha="right", va="center", fontsize=9, color=INK, fontweight="bold")
    for b in range(8):
        ax.add_patch(Rectangle((b * 1.0, y), 1.0, 0.8, facecolor=GROUP_COLORS[2], edgecolor="white", linewidth=0.6))
        ax.text(b + 0.5, y + 0.4, f"{2*b}|{2*b+1}", ha="center", va="center", fontsize=5.5, color=INK)
    ax.add_patch(Rectangle((8.4, y), 1.0, 0.8, facecolor=GROUP_COLORS[3], edgecolor=INK, linewidth=0.8))
    ax.text(8.9, y + 0.4, "e4m3", ha="center", va="center", fontsize=6, color=INK)
    ax.text(10.0, y + 0.4, "= 9 bytes per 16 weights = 4.5 bits/weight;   scale = e4m3(block) · s_tensor (one fp32 per matrix)",
            ha="left", va="center", fontsize=8.5, color=INK)
    # (b) grids on a number line
    ax = fig.add_subplot(gs[1, 0])
    ax.set_xlim(-0.4, 7.2)
    ax.set_ylim(-0.6, 2.4)
    ax.axis("off")
    ax.set_title("(b) the e2m1 magnitudes against the int4 symmetric levels", fontsize=10, color=INK, loc="left")
    e2m1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    ax.plot([0, 6.2], [1.6, 1.6], color=MUTED, linewidth=0.8)
    for v in e2m1:
        ax.plot([v, v], [1.45, 1.75], color=ACCENT, linewidth=1.8)
        ax.text(v, 1.85, f"{v:g}", ha="center", va="bottom", fontsize=7.5, color=ACCENT)
    ax.text(6.5, 1.6, "e2m1: 8 magnitudes\n(dense near 0)", ha="left", va="center", fontsize=7.5, color=ACCENT)
    ax.plot([0, 6.2], [0.4, 0.4], color=MUTED, linewidth=0.8)
    for i in range(8):
        v = i * 6 / 7
        ax.plot([v, v], [0.25, 0.55], color=ACCENT2, linewidth=1.8)
    ax.text(6.5, 0.4, "int4 sym: 7 steps of\nequal size (×s)", ha="left", va="center", fontsize=7.5, color=ACCENT2)
    ax.text(3.1, -0.35, "both scaled by the block's s; e2m1 has 15 distinct values, int4 16", ha="center", va="center",
            fontsize=7.5, color=MUTED)
    # (c) the scale rule on an example block with amax = 7 (units of 2^k)
    ax = fig.add_subplot(gs[1, 1])
    ax.set_xlim(-0.4, 9.6)
    ax.set_ylim(-0.6, 2.4)
    ax.axis("off")
    ax.set_title("(c) a block with amax = 7·2ᵏ: the e8m0 scale clips, the e4m3 scale does not",
                 fontsize=10, color=INK, loc="left")
    ax.plot([0, 8], [1.6, 1.6], color=MUTED, linewidth=0.8)
    for v in e2m1:
        ax.plot([v, v], [1.45, 1.75], color=ACCENT, linewidth=1.6)
    ax.add_patch(Rectangle((6, 1.45), 2, 0.3, facecolor=ACCENT2, alpha=0.25, edgecolor="none"))
    ax.plot([7, 7], [1.3, 1.9], color=ACCENT2, linewidth=2.0)
    ax.text(7, 2.0, "amax / s = 7 → 6 (clipped)", ha="center", va="bottom", fontsize=7.5, color=ACCENT2)
    ax.text(8.3, 1.6, "MXFP4\ns = 2^(⌊log₂ 7⌋−2) = 2ᵏ\namax/s ∈ [4, 8)", ha="left", va="center", fontsize=7, color=INK)
    ax.plot([0, 8], [0.4, 0.4], color=MUTED, linewidth=0.8)
    for v in e2m1:
        ax.plot([v, v], [0.25, 0.55], color=ACCENT3, linewidth=1.6)
    ax.plot([6, 6], [0.1, 0.7], color=ACCENT3, linewidth=2.0)
    ax.text(6, 0.8, "amax / s = 6 exactly (to 3 bits of s)", ha="center", va="bottom", fontsize=7.5, color=ACCENT3)
    ax.text(8.3, 0.4, "NVFP4\ns = e4m3(amax / 6 / s_t) · s_t", ha="left", va="center", fontsize=7, color=INK)
    ax.text(4.0, -0.35, "same e2m1 codes; only the scale's encoding differs", ha="center", va="center", fontsize=7.5, color=MUTED)
    fig.suptitle("Figure 2. MXFP4 and NVFP4: identical 4-bit elements, different block scales", fontsize=11, color=INK, y=0.99)
    fig.savefig(OUT / "fig_block_floats.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_w4a16_dataflow() -> None:
    """HBM → registers → tensor cores → partial sums, for one program of the W4A16 kernel."""
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")
    # HBM column
    ax.add_patch(FancyBboxPatch((1, 2), 22, 40, boxstyle="round,pad=0.4", facecolor=PAPER, edgecolor=MUTED, linewidth=1.0))
    ax.text(12, 40.5, "HBM (read once per program)", ha="center", va="center", fontsize=9, color=INK, fontweight="bold")
    _box(ax, 3, 31.5, 18, 6.5, "packed codes\nuint8 (N, K/2)\n4 bits / weight", fc=GROUP_COLORS[0], fs=8)
    _box(ax, 3, 23.0, 18, 6.0, "scales fp32 (N, G)\nzeros uint8 (N, G)\nG = K / 128", fc=GROUP_COLORS[3], fs=8)
    _box(ax, 3, 12.0, 18, 6.0, "activations x\nfp16 (M, K)\nM ≤ 64 rows", fc=GROUP_COLORS[2], fs=8)
    _box(ax, 3, 3.5, 18, 6.0, "y partials fp32\n(split_k, M, N)", fc="#f3e8ff", fs=8)
    # registers column
    ax.add_patch(FancyBboxPatch((30, 2), 40, 40, boxstyle="round,pad=0.4", facecolor=PAPER, edgecolor=MUTED, linewidth=1.0))
    ax.text(50, 40.5, "one program: BLOCK_N (32 or 64) columns × BLOCK_M rows × its K-split", ha="center", va="center",
            fontsize=8.2, color=INK, fontweight="bold")
    _box(ax, 33, 31.5, 14, 6.5, "tile p\n(BLOCK_N, 64) u8", fc=GROUP_COLORS[0], fs=8)
    _box(ax, 51, 34.5, 16, 3.8, "lo = p & 0xF   (even k)", fc="white", fs=8)
    _box(ax, 51, 30.3, 16, 3.8, "hi = p >> 4   (odd k)", fc="white", fs=8)
    _box(ax, 33, 23.0, 34, 5.5, "dequantize in registers\nw = (u − z[n]) · s[n],  fp32 → fp16", fc=GROUP_COLORS[3], fs=8.5)
    _box(ax, 33, 14.5, 16, 5.5, "x tile, even k\n(BLOCK_M, 64)", fc=GROUP_COLORS[2], fs=8)
    _box(ax, 51, 14.5, 16, 5.5, "x tile, odd k\n(BLOCK_M, 64)", fc=GROUP_COLORS[2], fs=8)
    _box(ax, 33, 5.0, 34, 6.0, "acc += tl.dot(x_even, loᵀ) + tl.dot(x_odd, hiᵀ)\nacc: (BLOCK_M, BLOCK_N) fp32, over this split's groups",
         fc="#fef3c7", fs=8)
    # arrows HBM → registers
    _arrow(ax, 21, 34.75, 33, 34.75, color=ACCENT, text="1 load / group", fs=7, dy=0.5)
    _arrow(ax, 47, 36.0, 51, 36.4, color=INK, lw=0.9)
    _arrow(ax, 47, 33.0, 51, 32.2, color=INK, lw=0.9)
    _arrow(ax, 21, 26.0, 33, 25.75, color=ACCENT, text="s[n, g], z[n, g]", fs=7, dy=0.5)
    _arrow(ax, 59, 30.3, 59, 28.6, color=INK, lw=0.9)
    _arrow(ax, 21, 15.0, 33, 17.25, color=ACCENT, text="2 loads / group", fs=7, dy=0.5)
    _arrow(ax, 50, 23.0, 50, 11.1, color=INK, lw=0.9)
    _arrow(ax, 41, 14.5, 41, 11.1, color=INK, lw=0.9)
    _arrow(ax, 59, 14.5, 59, 11.1, color=INK, lw=0.9)
    _arrow(ax, 33, 6.5, 21, 6.5, color=ACCENT2, text="store y[pid_k]", fs=7, dy=0.6)
    # host side
    ax.add_patch(FancyBboxPatch((76, 2), 23, 40, boxstyle="round,pad=0.4", facecolor=PAPER, edgecolor=MUTED, linewidth=1.0))
    ax.text(87.5, 40.5, "launcher (host)", ha="center", va="center", fontsize=9, color=INK, fontweight="bold")
    _box(ax, 78, 30.0, 19, 7.5, "grid ≈ 512 programs:\n(N / BLOCK_N) × (M / BLOCK_M)\n× split_k", fc="white", fs=8)
    _box(ax, 78, 19.0, 19, 7.5, "y = y_partials.sum(0)\n(deterministic;\nno atomics)", fc="#f3e8ff", fs=8)
    _box(ax, 78, 8.0, 19, 7.5, "bytes moved per call,\nn = 16384: 145 MB int4\nvs 537 MB fp16 (3.7×)", fc="white", fs=8)
    _arrow(ax, 70, 7.0, 78, 22.75, color=ACCENT2, lw=1.0)
    ax.text(50, 1.0, "the fp16 weight (N × K × 2 bytes) is never materialised; the codes are read once, as 4-bit values",
            ha="center", va="center", fontsize=8.5, color=INK)
    ax.set_title("Figure 3. Data flow of the W4A16 kernel (§10): dequantize inside the matmul, one scale group at a time",
                 fontsize=11, color=INK, loc="left", pad=8)
    fig.savefig(OUT / "fig_w4a16_dataflow.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_group_quant()
    fig_block_floats()
    fig_w4a16_dataflow()
    print("wrote", OUT / "fig_group_quant.png", OUT / "fig_block_floats.png", OUT / "fig_w4a16_dataflow.png")
