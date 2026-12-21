"""Figures for the Module 13 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/13_attn/make_figures.py   # → modules/13_attn/results/fig_cache_layouts.png, fig_chunked_delta.png

Figure 1 draws what each mixer keeps per token per layer at inference, to scale, at the
module's shapes (d_model 512, H 16, d_h 32; GQA 4 KV heads; MLA d_c 128 + d_rope 16; SWA
W 64; Gated DeltaNet H_v 8, d 64). Figure 2 draws the block structure of the chunked delta
rule: diagonal chunks solved exactly by a unit-triangular solve, earlier chunks reached
through the carried state, the upper triangle masked.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

D_H, H, H_KV, D_C, D_ROPE, W = 32, 16, 4, 128, 16, 64
INK, MUTED, ACCENT, ACCENT2, PAPER = "#1f2937", "#9ca3af", "#2563eb", "#dc2626", "#f8fafc"


def fig_cache_layouts() -> None:
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.6), gridspec_kw={"wspace": 0.35})
    panels = [
        ("MHA (base model)", "2 · 16 · 32 = 1024 numbers/token", [("K", H, D_H, ACCENT), ("V", H, D_H, ACCENT2)]),
        ("GQA, 4 KV heads", "2 · 4 · 32 = 256 (1/4)", [("K", H_KV, D_H, ACCENT), ("V", H_KV, D_H, ACCENT2)]),
        ("MLA", "128 + 16 = 144 (1/7.1)", [("c (latent)", 1, D_C, ACCENT), ("k_rope", 1, D_ROPE, ACCENT2)]),
        ("sliding window, W = 64", "1024/token but ≤ 64 tokens", [("K", H, D_H, ACCENT), ("V", H, D_H, ACCENT2)]),
        ("Gated DeltaNet", "state 8 · 64 · 64 = 32,768, 0/token", []),
    ]
    for ax, (title, sub, blocks) in zip(axes, panels):
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.15)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=10, color=INK, pad=4)
        ax.text(0.5, 1.07, sub, ha="center", va="bottom", fontsize=8, color=MUTED, transform=ax.transData)
        y = 0.0
        if blocks:
            # each block: `rows` heads stacked, each `width` numbers wide; area ∝ numbers
            total = sum(r * w for _, r, w, _ in blocks)
            for name, rows, width, color in blocks:
                frac = rows * width / 1024
                h = frac * 1.0 if total <= 1024 else frac * 1.0
                row_h = h / rows
                for r in range(rows):
                    ax.add_patch(Rectangle((0.0, y + r * row_h), 1.0, row_h, facecolor=color, alpha=0.75,
                                           edgecolor=PAPER, linewidth=0.6))
                ax.text(1.02, y + h / 2, name, va="center", ha="left", fontsize=8, color=INK)
                y += h + 0.02
            if "window" in title:
                ax.add_patch(FancyBboxPatch((-0.03, -0.03), 1.06, y + 0.02, boxstyle="round,pad=0.01",
                                            fill=False, edgecolor=INK, linestyle="--", linewidth=1.0))
                ax.text(0.5, -0.1, "ring of 64 slots, reused", ha="center", va="top", fontsize=8, color=INK)
        else:
            ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="#e5e7eb", edgecolor=INK, linewidth=1.0))
            ax.text(0.5, 0.5, "S: 8 heads × 64 × 64\n(fixed size,\noverwritten every token)",
                    ha="center", va="center", fontsize=8, color=INK)
            ax.text(0.5, -0.1, "+ 3 conv inputs; nothing grows with T", ha="center", va="top", fontsize=8, color=INK)
    fig.suptitle("Figure 1. What one layer keeps per token at inference (area ∝ numbers; MHA = 1024)",
                 fontsize=11, color=INK, y=0.93)
    fig.savefig(OUT / "fig_cache_layouts.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_chunked_delta() -> None:
    n, C = 4, 8  # chunks × tokens per chunk
    L = n * C
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    ax.set_xlim(0, L)
    ax.set_ylim(L, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for t in range(L):
        for j in range(L):
            if j > t:
                color, alpha = "white", 1.0                      # masked: future keys
            elif j // C == t // C:
                color, alpha = ACCENT, 0.35 + 0.5 * (t - j) / C  # same chunk: exact via (I + A)^-1
            else:
                color, alpha = MUTED, 0.35                       # earlier chunk: through the carried state
            ax.add_patch(Rectangle((j, t), 1, 1, facecolor=color, alpha=alpha, edgecolor="#e5e7eb", linewidth=0.4))
    for c in range(n + 1):
        ax.plot([c * C, c * C], [0, L], color=INK, linewidth=1.2)
        ax.plot([0, L], [c * C, c * C], color=INK, linewidth=1.2)
    for c in range(n):
        ax.text(c * C + C * 0.62, c * C + C * 0.38, "solve\n(I + A) U = βV", ha="center", va="center", fontsize=7.5,
                color=INK, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.9))
        for j in range(c):
            ax.text(j * C + C / 2, c * C + C / 2, "via S", ha="center", va="center", fontsize=8, color=INK)
    for c in range(n - 1):
        ax.annotate("", xy=((c + 1) * C + 0.6, (c + 1) * C - 0.6), xytext=(c * C + C - 0.4, c * C + C - 0.6),
                    arrowprops=dict(arrowstyle="->", color=ACCENT2, lw=1.6))
        ax.text(c * C + C + 0.2, c * C + C - 1.4, "S ← e^g S + Kᵀu", fontsize=7, color=ACCENT2, ha="left", va="bottom")
    ax.text(L / 2, -0.4, "keys j →", ha="center", va="bottom", fontsize=9, color=INK)
    ax.text(-1.0, L / 2, "queries t ↓", ha="right", va="center", fontsize=9, color=INK, rotation=90)
    ax.set_title("Figure 2. The chunked delta rule as a masked matrix: diagonal blocks are solved\n"
                 "exactly (one unit-triangular solve each), earlier chunks are reached through the\n"
                 "carried state S, the upper triangle is masked before the exp", fontsize=9.5, color=INK, loc="left", pad=16)
    fig.savefig(OUT / "fig_chunked_delta.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_cache_layouts()
    fig_chunked_delta()
    print("wrote", OUT / "fig_cache_layouts.png", OUT / "fig_chunked_delta.png")
