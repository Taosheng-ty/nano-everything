"""Figures for the Module 7 handout (no GPU, no checkpoints, no training; pure matplotlib).

    python modules/07_jepa/make_figures.py
    # → modules/07_jepa/results/fig_jepa_masking.png, fig_block_causal_mask.png, fig_latent_planning.png

Figure 1 draws the I-JEPA data flow on the 8 x 8 patch grid: one context block minus four
target blocks into the context encoder, the whole image into the EMA target encoder (stop-
gradient), mask tokens at the target positions into the narrow predictor, the loss at the
targets. Figure 2 draws the block-causal mask of the §5b predictor (frames of one action token
plus N patches; full attention inside a frame, causal across frames). Figure 3 draws the
latent planning loop of §6 (encode, sample action sequences, roll out in latent space, cost,
elite refit, repeat, execute the best sequence).
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

GRID = 8
INK, MUTED, PAPER = "#1f2937", "#9ca3af", "#f8fafc"
CTX, TGT, NEITHER, EMA = "#2563eb", "#dc2626", "#e5e7eb", "#059669"

# a representative draw of ``sample_masks``: the context block has aspect 1, so it is 7 x 7 (scale < 0.92)
# or 8 x 8; here rows 0..6 x cols 0..6 (49 patches) minus four target blocks (2x2, 3x2, 3x2, 3x3);
# patches in neither set stay grey
CONTEXT_BLOCK = (0, 7, 0, 7)                      # (row0, row1, col0, col1), half-open
TARGETS = [(1, 3, 1, 3), (0, 3, 5, 7), (4, 7, 2, 4), (5, 8, 5, 8)]


def _cells(block):
    r0, r1, c0, c1 = block
    return {(r, c) for r in range(r0, r1) for c in range(c0, c1)}


def _box(ax, xy, w, h, text, color=INK, fill="white", fs=8.5, lw=1.2, ls="-"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=fill,
                                edgecolor=color, linewidth=lw, linestyle=ls))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def _arrow(ax, p, q, color=INK, ls="-", lw=1.3, text=None, dy=0.05, fs=7.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="->", mutation_scale=12, color=color, linewidth=lw, linestyle=ls))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, ha="center", va="bottom", fontsize=fs, color=color)


def _grid(ax, x0, y0, size, fill_fn, title):
    """An 8 x 8 patch grid with cell (0, 0) top-left; ``fill_fn(r, c)`` gives a colour or None."""
    cell = size / GRID
    for r in range(GRID):
        for c in range(GRID):
            color = fill_fn(r, c)
            ax.add_patch(Rectangle((x0 + c * cell, y0 + size - (r + 1) * cell), cell, cell,
                                   facecolor=color if color else "white", edgecolor="#cbd5e1", linewidth=0.5))
    ax.text(x0 + size / 2, y0 + size + 0.03, title, ha="center", va="bottom", fontsize=8.5, color=INK)


def fig_jepa_masking() -> None:
    ctx_cells = _cells(CONTEXT_BLOCK)
    tgt_cells = [_cells(t) for t in TARGETS]
    all_tgt = set().union(*tgt_cells)
    ctx_visible = ctx_cells - all_tgt

    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 5.2)
    ax.set_aspect("equal")
    ax.axis("off")

    # three views of the same image
    def f_image(r, c):
        return "#fde68a" if (r, c) == (6, 2) else ("#d1d5db" if (r, c) in {(1, 3), (2, 3), (3, 3), (5, 5), (6, 5)} else None)

    def f_context(r, c):
        return CTX if (r, c) in ctx_visible else (TGT if (r, c) in all_tgt and (r, c) in ctx_cells else NEITHER)

    def f_targets(r, c):
        for i, cells in enumerate(tgt_cells):
            if (r, c) in cells:
                return [TGT, "#ef4444", "#f87171", "#b91c1c"][i]
        return None

    _grid(ax, 0.3, 3.0, 1.7, f_targets, f"4 targets ({len(all_tgt)} patches)")
    _grid(ax, 2.4, 3.0, 1.7, f_image, "image x (64 patches)")
    _grid(ax, 0.3, 0.7, 1.7, f_context, f"context ({len(ctx_visible)} visible)")
    ax.text(2.4, 0.5, "eq. 3: blue = visible, red = removed, grey = neither", fontsize=7, color=MUTED, ha="center")

    # target branch (top): target encoder over the whole image, layer-norm, stop-gradient
    _box(ax, (5.0, 3.5), 2.6, 0.9, "target encoder  $f_{\\bar\\theta}$\nall 64 patches, 2D RoPE\n$\\bar\\theta$ = EMA of $\\theta$",
         color=EMA, fill="#ecfdf5")
    _arrow(ax, (4.2, 3.85), (4.95, 3.85), color=EMA, text="(B, 64, 192)")
    _box(ax, (8.3, 3.5), 2.2, 0.9, "LayerNorm per token\n(no affine)\n$\\mathrm{sg}[\\,\\cdot\\,]$ : no_grad", color=EMA, fill="#ecfdf5")
    _arrow(ax, (7.65, 3.95), (8.25, 3.95), color=EMA, text="(B, 64, D)")
    _arrow(ax, (10.55, 3.95), (11.6, 3.95), color=EMA, text="h[:, T$_m$]")

    # context branch (bottom): context encoder over visible patches, predictor with mask tokens
    _box(ax, (5.0, 0.7), 2.6, 0.9, "context encoder  $f_\\theta$\nvisible patches only\n$N_c$ tokens, RoPE at their cells",
         color=CTX, fill="#eff6ff")
    _arrow(ax, (2.1, 1.55), (4.95, 1.3), color=CTX, text="(B, $N_c$, 192)", dy=0.12)
    _box(ax, (8.3, 0.7), 2.2, 0.9, "predictor  $g_\\phi$ (narrow)\n[$z_c$ ; mask tokens at $T_m$]\nkeep the target slice", color=INK)
    _arrow(ax, (7.65, 1.15), (8.25, 1.15), color=CTX, text="(B, $N_c$, D)")
    # the predictor learns *where* to predict from the targets' positions only (never their content)
    ax.plot([0.3, 0.12, 0.12, 9.4], [3.5, 3.5, 0.3, 0.3], color=TGT, linestyle="--", linewidth=1.2)
    _arrow(ax, (9.4, 0.3), (9.4, 0.65), color=TGT, ls="--")
    ax.text(7.0, 0.33, "positions of $T_m$ only (no content)", fontsize=7.5, color=TGT, ha="center", va="bottom")
    _arrow(ax, (10.55, 1.15), (11.6, 1.15), text="$\\hat z$[:, T$_m$]")

    # loss and EMA
    _box(ax, (11.65, 2.1), 1.6, 1.0, "smooth-L1\nmean over\n$M$ = 4 blocks\n(eq. 4)", color=INK, fill="#fff7ed")
    _arrow(ax, (12.45, 3.95), (12.45, 3.15), color=EMA)
    _arrow(ax, (12.45, 1.15), (12.45, 2.05))
    _arrow(ax, (6.3, 1.65), (6.3, 3.45), color=EMA, ls=":", lw=1.4)
    ax.text(6.4, 2.55, "$\\bar\\theta \\leftarrow m\\bar\\theta + (1-m)\\theta$\n$m$: 0.996 → 1.0 (eq. 5)", fontsize=7.5,
            color=EMA, ha="left", va="center")
    ax.text(9.4, 2.55, "gradient flows only here\n(context encoder + predictor)", fontsize=7.5, color=CTX, ha="center",
            va="center")
    ax.text(12.45, 1.6, "∇", fontsize=11, color=CTX, ha="left", va="center")
    ax.text(12.6, 3.55, "no ∇", fontsize=8, color=EMA, ha="left", va="center")

    ax.set_title("Figure 1. I-JEPA on the 8 × 8 patch grid: the target encoder sees the whole image, the context "
                 "encoder sees one block minus the targets,\nthe predictor sees context latents plus a mask token per "
                 "target position, and the loss compares them at the targets only", fontsize=9.5, color=INK, loc="left")
    fig.savefig(OUT / "fig_jepa_masking.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_block_causal_mask() -> None:
    K, P = 3, 4                      # frames, patches drawn per frame (the real predictor has N = 64)
    T = P + 1                        # tokens per frame: one action token + P patches
    L = K * T
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    ax.set_xlim(-0.2, L + 0.2)
    ax.set_ylim(L + 0.2, -1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    for i in range(L):
        for j in range(L):
            fi, fj = i // T, j // T
            if fj > fi:
                color, alpha = "white", 1.0            # a later frame: masked
            elif fj == fi:
                color, alpha = "#2563eb", 0.55        # same frame: full attention, action token included
            else:
                color, alpha = "#9ca3af", 0.45        # an earlier frame: visible history
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=color, alpha=alpha, edgecolor="#e5e7eb", linewidth=0.4))
    for k in range(K + 1):
        ax.plot([k * T, k * T], [0, L], color=INK, linewidth=1.2)
        ax.plot([0, L], [k * T, k * T], color=INK, linewidth=1.2)
    for k in range(K):
        # action-token row / column of every frame
        ax.add_patch(Rectangle((k * T, 0), 1, L, facecolor="none", edgecolor="#dc2626", linewidth=1.0, linestyle="--"))
        ax.add_patch(Rectangle((0, k * T), L, 1, facecolor="none", edgecolor="#dc2626", linewidth=1.0, linestyle="--"))
        ax.text(k * T + T / 2, -0.35, f"frame {k}: [$a_{k}$ ; $z_{k}$]", ha="center", va="bottom", fontsize=8, color=INK)
        ax.text(-0.35, k * T + T / 2, f"frame {k}", ha="right", va="center", fontsize=8, color=INK, rotation=90)
        ax.text(k * T + 0.5, k * T + 0.5, "a", ha="center", va="center", fontsize=7, color="#7f1d1d")
    ax.text(L / 2, -1.1, "keys j →   (dashed: the action token of each frame)", ha="center", va="bottom", fontsize=9, color=INK)
    ax.text(-1.0, L / 2, "queries i ↓", ha="right", va="center", fontsize=9, color=INK, rotation=90)
    ax.text(L + 0.1, 0.5, "blue: same frame\n(full attention)", fontsize=7.5, color="#1d4ed8", va="top")
    ax.text(L + 0.1, T + 0.5, "grey: earlier frames\n(history)", fontsize=7.5, color="#4b5563", va="top")
    ax.text(L + 0.1, 2 * T + 0.5, "white: later frames\n(masked)", fontsize=7.5, color=MUTED, va="top")
    ax.set_title("Figure 2. The block-causal mask of the §5b predictor (eq. 10), drawn for K = 3 frames of\n"
                 "1 action token + 4 patches; the real sequence is K × 65 tokens. Frame t attends to every\n"
                 "token of frames ≤ t, so a patch sees its whole frame and its action, never the future",
                 fontsize=9.5, color=INK, loc="left", pad=14)
    fig.savefig(OUT / "fig_block_causal_mask.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_latent_planning() -> None:
    fig, ax = plt.subplots(figsize=(13.8, 5.4))
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 5.4)
    ax.set_aspect("equal")
    ax.axis("off")
    rng = np.random.default_rng(0)

    # encode the start and the goal once; the encoder is never run again during planning
    _box(ax, (0.3, 3.3), 1.7, 0.8, "start frame $x_0$\n(1, 3, 64, 64)", color=INK)
    _box(ax, (0.3, 0.9), 1.7, 0.8, "goal frame $x_g$\n(1, 3, 64, 64)", color=INK)
    _box(ax, (2.5, 2.1), 1.5, 0.8, "frozen\nencoder $f_{\\bar\\theta}$", color=EMA, fill="#ecfdf5")
    _arrow(ax, (2.05, 3.7), (2.5, 2.9), color=EMA)
    _arrow(ax, (2.05, 1.3), (2.5, 2.1), color=EMA)
    _arrow(ax, (4.05, 2.6), (4.95, 3.5), color=EMA)
    ax.text(4.3, 3.4, "$z_0$ (1, 64, 128)", fontsize=7.5, color=EMA, ha="right", va="bottom")
    # the goal latent travels along the top, straight to the cost
    ax.plot([3.25, 3.25, 12.15], [2.95, 5.0, 5.0], color=EMA, linewidth=1.3)
    _arrow(ax, (12.15, 5.0), (12.15, 4.45), color=EMA)
    ax.text(8.0, 5.05, "$z_g$ (1, 64, 128), encoded once", fontsize=7.5, color=EMA, ha="center", va="bottom")

    # the CEM loop, left to right
    _box(ax, (5.0, 3.3), 2.3, 1.1, "categoricals $\\pi_t$\n$(H{=}6,\\ A{=}5)$, uniform init\nsample $P{=}512$ sequences", color=INK)
    for it, (x0, probs, label) in enumerate(zip((5.15, 5.6, 6.05),
                                                ([0.2] * 5, [0.1, 0.45, 0.15, 0.2, 0.1], [0.04, 0.84, 0.04, 0.04, 0.04]),
                                                ("iter 0", "iter 3", "iter 5"))):
        for a, pr in enumerate(probs):
            ax.add_patch(Rectangle((x0 + a * 0.07, 2.75), 0.06, pr * 0.45, facecolor=CTX, alpha=0.4 + 0.3 * it, edgecolor="none"))
        ax.text(x0 + 0.17, 2.68, label, ha="center", va="top", fontsize=6.5, color=MUTED)
    ax.text(5.75, 2.42, "$\\pi_t$ sharpens over the iterations", fontsize=7, color=MUTED, ha="center", va="top")

    _box(ax, (7.9, 3.3), 2.4, 1.1, "predictor rollouts\n$\\hat z_{t+1} = d_\\psi(\\hat z_t, a_t)$\n(P, H, 64, 128), one batch", color=CTX, fill="#eff6ff")
    _arrow(ax, (7.35, 3.85), (7.85, 3.85), text="(P, H)")
    _box(ax, (10.9, 3.3), 2.6, 1.1, "cost $c(\\hat z_{1:H}, z_g)$ → (P,)\nfinal L2 (eq. 11), min L2 (eq. 12)\nor a learned distance", color=INK, fill="#fff7ed", fs=8)
    _arrow(ax, (10.35, 3.85), (10.85, 3.85))

    # a sketch of the P imagined paths in latent space, under the predictor
    fx, fy = 7.95, 1.55
    ax.add_patch(FancyBboxPatch((fx, fy), 2.3, 1.3, boxstyle="round,pad=0.02", facecolor="white", edgecolor=MUTED, linewidth=0.8))
    ax.text(fx + 1.15, fy + 1.33, "latent space: P imagined paths", ha="center", va="bottom", fontsize=7, color=MUTED)
    start = np.array([fx + 0.25, fy + 0.65])
    goal = np.array([fx + 2.05, fy + 0.9])
    for _ in range(14):
        pts = [start]
        for _step in range(6):
            pts.append(pts[-1] + np.array([0.28, 0.0]) + rng.normal(0, 0.12, 2) * np.array([0.4, 1.0]))
        pts = np.clip(np.array(pts), [fx + 0.05, fy + 0.05], [fx + 2.25, fy + 1.25])
        close = np.linalg.norm(pts[-1] - goal) < 0.25
        ax.plot(pts[:, 0], pts[:, 1], color=TGT if close else MUTED, linewidth=1.3 if close else 0.7, alpha=0.9 if close else 0.6)
    ax.plot(*start, "o", color=EMA, markersize=4)
    ax.plot(*goal, "*", color=TGT, markersize=8)
    ax.text(goal[0], goal[1] + 0.12, "$z_g$", fontsize=7, color=TGT, ha="center")
    ax.text(start[0], start[1] - 0.2, "$z_0$", fontsize=7, color=EMA, ha="center")
    _arrow(ax, (9.1, 3.25), (9.1, 2.9), color=CTX)

    # elite refit under the cost; the loop closes along the bottom, under the sketch
    _box(ax, (10.9, 1.9), 2.6, 0.9, "elite: the 48 best of 512\n$\\pi_t \\leftarrow 0.9\\,\\mathrm{freq}_t + 0.1/A$ (eq. 13)", color=INK, fs=8)
    _arrow(ax, (12.2, 3.25), (12.2, 2.85))
    ax.text(12.3, 3.05, "rank", fontsize=7.5, color=INK, ha="left", va="center")
    ax.plot([10.85, 10.6, 10.6, 7.0, 7.0], [2.35, 2.35, 1.3, 1.3, 1.3], color=INK, linewidth=1.3)
    _arrow(ax, (7.0, 1.3), (7.0, 3.25))
    ax.text(8.4, 1.08, "repeat 6 iterations", fontsize=8, color=INK, ha="center", va="top")

    _box(ax, (10.9, 0.3), 2.6, 0.9, "best sequence seen → (H,)\nexecuted open-loop in the real\nenvironment (no replanning here)", color=TGT, fill="#fef2f2", fs=8)
    _arrow(ax, (12.2, 1.85), (12.2, 1.25), color=TGT)
    ax.text(12.3, 1.55, "after the last iteration", fontsize=7.5, color=TGT, ha="left", va="center")
    ax.set_title("Figure 3. Planning in latent space (§6): encode the start and the goal once, then every CEM iteration "
                 "samples P action sequences, rolls them all out\nthrough the predictor in one batch, scores the imagined "
                 "latents against the goal latent and refits the per-step categoricals to the elite; no pixel is ever generated",
                 fontsize=9.5, color=INK, loc="left")
    fig.savefig(OUT / "fig_latent_planning.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_jepa_masking()
    fig_block_causal_mask()
    fig_latent_planning()
    print("wrote", OUT / "fig_jepa_masking.png", OUT / "fig_block_causal_mask.png", OUT / "fig_latent_planning.png")
