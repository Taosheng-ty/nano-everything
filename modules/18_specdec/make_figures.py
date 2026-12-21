"""Figures for the Module 18 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/18_specdec/make_figures.py   # → modules/18_specdec/results/fig_block_kv_injection.png, fig_latency.png, fig_acceptance.png

Figure 1 draws DFlash's block (anchor + masks) and the attention pattern of KV injection
(block queries over [projected target features ; block]) next to EAGLE's input fusion.
Figure 3 draws the per-iteration latency picture: an autoregressive drafter pays γ sequential
small forwards before one verification, a block drafter pays one forward for B − 1 drafts.
Figure 2 draws the expected accepted length E[τ] = (1 − α^{γ+1}) / (1 − α) against γ for a few
per-token acceptance rates α, with the paper's Qwen3-8B operating point marked.
"""
from __future__ import annotations

import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

INK, MUTED, ACCENT, ACCENT2, GREEN, PAPER = "#1f2937", "#9ca3af", "#2563eb", "#dc2626", "#16a34a", "#f8fafc"
AMBER = "#d97706"


def fig_block_kv_injection() -> None:
    S, B = 6, 5  # context positions, block size (anchor + 4 masks)
    fig = plt.figure(figsize=(12.5, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.2, 1.0], wspace=0.22)

    # --- panel (a): the block and where its inputs come from
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(-0.3, S + B + 1.2)
    ax.set_ylim(-2.4, 3.4)
    ax.set_aspect("equal")
    ax.axis("off")
    for j in range(S):
        ax.add_patch(Rectangle((j, 0), 1, 1, facecolor="#e5e7eb", edgecolor=INK, linewidth=0.8))
        ax.text(j + 0.5, 0.5, f"x{j}", ha="center", va="center", fontsize=8, color=INK)
        ax.add_patch(Rectangle((j, 1.6), 1, 0.9, facecolor=ACCENT, alpha=0.5, edgecolor=INK, linewidth=0.8))
        ax.text(j + 0.5, 2.05, f"H{j}", ha="center", va="center", fontsize=8, color=INK)
    ax.add_patch(Rectangle((S, 0), 1, 1, facecolor=AMBER, alpha=0.7, edgecolor=INK, linewidth=1.2))
    ax.text(S + 0.5, 0.5, f"x{S}", ha="center", va="center", fontsize=8, color=INK, fontweight="bold")
    for k in range(1, B):
        ax.add_patch(Rectangle((S + k, 0), 1, 1, facecolor=GREEN, alpha=0.35, edgecolor=INK, linewidth=1.2, linestyle="--"))
        ax.text(S + k + 0.5, 0.5, "[M]", ha="center", va="center", fontsize=8, color=INK)
    ax.add_patch(Rectangle((S - 0.05, -0.08), B + 0.1, 1.16, fill=False, edgecolor=ACCENT2, linewidth=1.6))
    ax.text(S + B / 2, -0.4, f"block: anchor + {B - 1} masks\none forward", ha="center", va="top", fontsize=7.5, color=ACCENT2)
    ax.text(S / 2, -0.4, "committed tokens\n(target KV cache)", ha="center", va="top", fontsize=7.5, color=INK)
    ax.text(S / 2, 2.75, "target features H_t = RMSNorm(W_c [h¹; h²; h³])", ha="center", va="bottom", fontsize=8.5, color=ACCENT)
    ax.annotate("", xy=(S + 0.5, 1.05), xytext=(S + 1.6, 1.9), arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.6))
    ax.text(S + 1.7, 1.75, "anchor = bonus token of\nthe last verification", fontsize=8, color=AMBER, va="bottom", ha="left")
    ax.text(S + B / 2, -1.7, "mask k → draft of x" + f"{S}+k", fontsize=7.5, color=GREEN, ha="center", va="top")
    ax.set_title("(a) DFlash block and context", fontsize=10, color=INK, loc="left")

    # --- panel (b): the KV-injection attention pattern
    ax = fig.add_subplot(gs[1])
    nk = S + B
    ax.set_xlim(-0.5, nk + 0.3)
    ax.set_ylim(B + 1.7, -1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    for i in range(B):
        for j in range(nk):
            if j < S:
                color, alpha = ACCENT, 0.45           # key = W_K H_j (injected target feature)
            else:
                color, alpha = GREEN, 0.45            # key = W_K h_d (block token, bidirectional)
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=color, alpha=alpha, edgecolor="white", linewidth=0.8))
    ax.plot([S, S], [0, B], color=INK, lw=1.5)
    ax.add_patch(Rectangle((0, 0), nk, B, fill=False, edgecolor=INK, lw=1.2))
    for i in range(B):
        ax.text(-0.15, i + 0.5, "q: anchor" if i == 0 else f"q: mask {i}", ha="right", va="center", fontsize=7.5, color=INK)
    ax.text(0, -0.25, "keys/values W_K H_t, W_V H_t (cached, grow with the context)", ha="left", va="bottom", fontsize=7.5, color=ACCENT)
    ax.text(nk, B + 0.25, "W_K h_d, W_V h_d: the block itself, bidirectional", ha="right", va="top", fontsize=7.5, color=GREEN)
    ax.text(nk, B + 0.95, "queries only from block tokens; no causal mask inside the block", ha="right", va="top", fontsize=7.5, color=INK)
    ax.set_title("(b) KV injection at every draft layer", fontsize=10, color=INK, loc="left")

    # --- panel (c): EAGLE's input fusion, for contrast
    ax = fig.add_subplot(gs[2])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(Rectangle((0.5, 7.2), 4, 1.4, facecolor=ACCENT, alpha=0.5, edgecolor=INK))
    ax.text(2.5, 7.9, "f(t−1)\ntarget feature", ha="center", va="center", fontsize=8, color=INK)
    ax.add_patch(Rectangle((5.5, 7.2), 4, 1.4, facecolor="#e5e7eb", edgecolor=INK))
    ax.text(7.5, 7.9, "e(x_t)\ntoken embedding", ha="center", va="center", fontsize=8, color=INK)
    ax.add_patch(Rectangle((2, 4.8), 6, 1.2, facecolor=PAPER, edgecolor=INK))
    ax.text(5, 5.4, "fc: [f ; e] (2D) → D", ha="center", va="center", fontsize=8.5, color=INK)
    ax.add_patch(Rectangle((2, 2.6), 6, 1.2, facecolor=PAPER, edgecolor=INK))
    ax.text(5, 3.2, "1 causal Transformer layer (own KV cache)", ha="center", va="center", fontsize=8, color=INK)
    ax.add_patch(Rectangle((2, 0.4), 6, 1.2, facecolor=AMBER, alpha=0.35, edgecolor=INK))
    ax.text(5, 1.0, "frozen ln_final + lm_head → x_{t+1}", ha="center", va="center", fontsize=8, color=INK)
    for (x0, y0), (x1, y1) in [((2.5, 7.2), (4, 6.0)), ((7.5, 7.2), (6, 6.0)), ((5, 4.8), (5, 3.8)), ((5, 2.6), (5, 1.6))]:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="->", mutation_scale=12, color=INK, lw=1.2))
    ax.add_patch(FancyArrowPatch((8, 3.2), (9.4, 3.2), arrowstyle="-", color=ACCENT2, lw=1.2))
    ax.add_patch(FancyArrowPatch((9.4, 3.2), (9.4, 8.6), arrowstyle="-", color=ACCENT2, lw=1.2))
    ax.add_patch(FancyArrowPatch((9.4, 8.6), (4.6, 8.6), arrowstyle="->", mutation_scale=12, color=ACCENT2, lw=1.2))
    ax.text(9.55, 6.0, "next step: own f̂\nreplaces f (autoregressive)", fontsize=7.5, color=ACCENT2, rotation=90, va="center")
    ax.set_title("(c) EAGLE: feature enters the INPUT", fontsize=10, color=INK, loc="left")

    fig.suptitle("Figure 1. DFlash drafts a whole block in one forward with the target's features injected as keys/values;\n"
                 "EAGLE drafts one token at a time with the feature fused into its input", fontsize=10.5, color=INK, y=1.02)
    fig.savefig(OUT / "fig_block_kv_injection.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_latency() -> None:
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(-0.2, 4.3)
    ax.axis("off")
    # (label, y, segments as (width in target-step units, colour, in-bar text), note)
    rows = [
        ("target alone", 3.6, [(1.0, MUTED, "step")] * 4, "4 steps = 4 tokens"),
        ("draft LM / EAGLE, γ = 4", 2.4, [(0.3, GREEN, "")] * 4 + [(1.1, ACCENT, "verify 5")],
         "4 small + 1 big forward ≈ 2.3 units → up to 5 tokens"),
        ("Medusa, K = 4", 1.2, [(0.06, GREEN, ""), (1.1, ACCENT, "verify 5")], "heads are free; 1 big forward → up to 5 tokens"),
        ("DFlash, block 16", 0.0, [(0.55, GREEN, "block"), (1.4, ACCENT, "verify 16")], "1 medium + 1 big forward ≈ 2 units → up to 16 tokens"),
    ]
    for name, y, segs, note in rows:
        ax.text(-0.1, y + 0.3, name, ha="right", va="center", fontsize=9, color=INK)
        x = 0.0
        for w, color, label in segs:
            ax.add_patch(Rectangle((x, y), w, 0.6, facecolor=color, alpha=0.7, edgecolor="white"))
            if label:
                ax.text(x + w / 2, y + 0.3, label, ha="center", va="center", fontsize=7.5, color="white" if color != MUTED else INK)
            x += w + 0.05
        ax.text(x + 0.1, y + 0.3, note, va="center", fontsize=8.5, color=INK)
    ax.add_patch(Rectangle((8.6, 3.75), 0.3, 0.3, facecolor=GREEN, alpha=0.7))
    ax.text(9.0, 3.9, "drafting (T_draft)", va="center", fontsize=8.5, color=INK)
    ax.add_patch(Rectangle((10.6, 3.75), 0.3, 0.3, facecolor=ACCENT, alpha=0.7))
    ax.text(11.0, 3.9, "verification (T_verify)", va="center", fontsize=8.5, color=INK)
    ax.set_title("Figure 3. One iteration of each method at batch 1 (widths are latency in units of a plain target step):\n"
                 "the block drafter's single forward is the cheapest way to put many tokens in front of the verifier",
                 fontsize=10, color=INK, loc="left")
    fig.savefig(OUT / "fig_latency.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_acceptance() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    gammas = np.arange(1, 17)
    for alpha, color in [(0.6, MUTED), (0.7, ACCENT), (0.8, GREEN), (0.9, ACCENT2)]:
        tau = (1 - alpha ** (gammas + 1)) / (1 - alpha)
        ax.plot(gammas, tau, marker="o", ms=3.5, lw=1.8, color=color, label=f"α = {alpha}")
        ax.text(gammas[-1] + 0.3, tau[-1], f"→ {1 / (1 - alpha):.1f}", va="center", fontsize=8, color=color)
    ax.axhline(6.49, color=INK, lw=0.8, ls="--")
    ax.text(1.2, 6.65, "DFlash on Qwen3-8B, block 16: τ = 6.49 (paper)", fontsize=8, color=INK)
    ax.set_xlabel("drafts per step γ (block size − 1)", color=INK)
    ax.set_ylabel("expected accepted length E[τ]", color=INK)
    ax.set_xticks([1, 2, 4, 8, 12, 15])
    ax.set_xlim(0.5, 18.5)
    ax.set_ylim(0.8, 10.5)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, frameon=False, bbox_to_anchor=(0.0, 0.95))
    ax.set_title("Figure 2. E[τ] = (1 − α^{γ+1}) / (1 − α) under independent per-token acceptance α:\n"
                 "drafting more tokens saturates at 1 / (1 − α); only a better drafter (higher α) moves the ceiling",
                 fontsize=9.5, color=INK, loc="left")
    fig.savefig(OUT / "fig_acceptance.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_block_kv_injection()
    fig_latency()
    fig_acceptance()
    print("wrote", OUT / "fig_block_kv_injection.png", OUT / "fig_latency.png", OUT / "fig_acceptance.png")
