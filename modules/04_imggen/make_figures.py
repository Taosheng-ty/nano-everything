"""Figures for the Module 4 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/04_imggen/make_figures.py
    # → modules/04_imggen/samples/fig_dit_block.png, fig_flow_path.png, fig_positions.png

Figure 1 draws the joint ``[text | reference | target]`` token sequence and one adaLN-Zero
DiT block with its six modulation vectors. Figure 2 draws the straight interpolation path
``x_t = (1 - t) x_0 + t ε`` for several pairs and the closed-form Gaussian velocity field with
Euler trajectories. Figure 3 draws the three-axis position ids of the sequence and the three
RoPE frequency layouts (interleaved, contiguous, per-axis) at the module's shapes.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "samples"
OUT.mkdir(exist_ok=True)

L, G, P, D_MODEL, D_HEAD = 32, 16, 4, 384, 64            # text slots, grid, patch, widths of the reference run
INK, MUTED, PAPER = "#1f2937", "#9ca3af", "#f8fafc"
C_TEXT, C_REF, C_TGT, C_T = "#2563eb", "#059669", "#dc2626", "#d97706"


def _box(ax, xy, w, h, text, fc, ec=INK, fs=8, lw=1.0, tc=INK, style="round,pad=0.02"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle=style, facecolor=fc, edgecolor=ec, linewidth=lw))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def _arrow(ax, a, b, color=INK, lw=1.0, style="-|>", ms=8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, linewidth=lw))


def fig_dit_block() -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.05})
    # ---- left: the joint sequence -------------------------------------------------------
    ax = ax0
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("one sequence: 32 caption tokens + 256 reference patches + 256 noisy target patches", fontsize=9.5, color=INK)
    y = 3.0
    segs = [("text", 0.3, 1.1, C_TEXT, f"L = {L}\n(i, i, i)"),
            ("reference", 1.55, 3.9, C_REF, f"G² = {G * G} patches of {P}×{P}×4\n(L, L + r, L + c)"),
            ("target x_t", 5.6, 3.9, C_TGT, f"G² = {G * G} patches of {P}×{P}×3\n(L + G, L + G + r, L + G + c)")]
    for name, x, w, color, sub in segs:
        ax.add_patch(Rectangle((x, y), w, 0.9, facecolor=color, alpha=0.18, edgecolor=color, linewidth=1.4))
        n = max(2, int(w * 5))
        for i in range(n):
            ax.add_patch(Rectangle((x + i * w / n, y), w / n, 0.9, facecolor="none", edgecolor=color, linewidth=0.4, alpha=0.6))
        ax.text(x + w / 2, y + 1.05, name, ha="center", va="bottom", fontsize=9, color=color, fontweight="bold")
        ax.text(x + w / 2, y - 0.1, sub, ha="center", va="top", fontsize=7.5, color=INK)
    # inputs below
    ins = [("text_embed(ids)\n+ type 0", 0.85, C_TEXT), ("ref_in(patchify(ref))\n+ type 1", 3.5, C_REF),
           ("tgt_in(patchify(x_t))\n+ type 2", 7.55, C_TGT)]
    for label, x, color in ins:
        _box(ax, (x - 1.2, 0.55), 2.4, 0.75, label, "white", ec=color, fs=7.5)
        _arrow(ax, (x, 1.3), (x, 2.3), color=color)
    ax.text(9.9, 0.9, "null_text /\nnull_ref when\ndropped (CFG)", ha="center", va="center", fontsize=7, color=MUTED)
    # key mask and loss
    ax.text(5.25, 4.85, "key mask: padded caption slots are never keys; everything else is",
            ha="center", va="center", fontsize=8, color=INK)
    ax.add_patch(Rectangle((5.6, 5.3), 3.9, 0.35, facecolor=C_TGT, alpha=0.25, edgecolor=C_TGT))
    ax.text(7.55, 5.47, "loss and FinalLayer on these tokens only", ha="center", va="center", fontsize=7.5, color=C_TGT)
    ax.add_patch(Rectangle((0.3, 5.3), 5.15, 0.35, facecolor=MUTED, alpha=0.2, edgecolor=MUTED))
    ax.text(2.9, 5.47, "clean context: no noise, no loss", ha="center", va="center", fontsize=7.5, color=INK)
    ax.text(5.25, 5.95, "bidirectional attention over all 544 tokens", ha="center", va="center", fontsize=8.5, color=INK)
    # ---- right: one adaLN-Zero block --------------------------------------------------
    ax = ax1
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("one DiT block with adaLN-Zero (× 8 layers)", fontsize=9.5, color=INK)
    xm = 4.5
    _arrow(ax, (xm, 0.2), (xm, 0.75))
    ax.text(xm + 0.15, 0.3, "h  (B, 544, d)", fontsize=7.5, color=INK, va="center")
    _box(ax, (xm - 0.9, 0.8), 1.8, 0.45, "RMSNorm", "white", fs=7.5)
    _box(ax, (xm - 1.2, 1.4), 2.4, 0.45, "x·(1 + scale_a) + shift_a", "#fff7ed", ec=C_T, fs=7.5)
    _box(ax, (xm - 1.2, 2.0), 2.4, 0.5, "Attention (multi-axis RoPE, key mask)", "white", fs=7.5)
    _box(ax, (xm - 0.6, 2.65), 1.2, 0.4, "⊙ gate_a", "#fff7ed", ec=C_T, fs=7.5)
    ax.text(xm + 0.75, 3.2, "+", fontsize=12, color=INK, ha="center", va="center")
    _box(ax, (xm - 0.9, 3.45), 1.8, 0.45, "RMSNorm", "white", fs=7.5)
    _box(ax, (xm - 1.2, 4.05), 2.4, 0.45, "x·(1 + scale_f) + shift_f", "#fff7ed", ec=C_T, fs=7.5)
    _box(ax, (xm - 1.2, 4.65), 2.4, 0.5, "SwiGLU FFN", "white", fs=7.5)
    _box(ax, (xm - 0.6, 5.3), 1.2, 0.4, "⊙ gate_f", "#fff7ed", ec=C_T, fs=7.5)
    ax.text(xm + 0.75, 5.85, "+", fontsize=12, color=INK, ha="center", va="center")
    for y0, y1 in ((1.25, 1.4), (1.85, 2.0), (2.5, 2.65), (3.05, 3.4), (3.9, 4.05), (4.5, 4.65), (5.15, 5.3), (5.7, 6.05)):
        _arrow(ax, (xm, y0), (xm, y1))
    # residual skips
    for ya, yb in ((0.5, 3.2), (3.3, 5.85)):
        ax.plot([xm + 1.9, xm + 1.9], [ya, yb], color=MUTED, linewidth=1.2)
        ax.plot([xm, xm + 1.9], [ya, ya], color=MUTED, linewidth=1.2)
        ax.plot([xm + 1.9, xm + 0.9], [yb, yb], color=MUTED, linewidth=1.2)
    ax.text(xm + 2.0, 1.85, "residual", fontsize=7, color=MUTED, rotation=90, va="center")
    # conditioning path
    _box(ax, (0.2, 0.3), 1.9, 0.5, "t ∈ [0, 1]", "white", fs=8)
    _box(ax, (0.2, 1.1), 1.9, 0.6, "sinusoid(1000 t)\nLinear→SiLU→Linear", "white", fs=7)
    _box(ax, (0.2, 2.0), 1.9, 0.5, "c  (B, d_cond)", "#fff7ed", ec=C_T, fs=8)
    _box(ax, (0.2, 2.8), 1.9, 0.75, "SiLU → Linear\n(d_cond → 6 d)\nweight = 0 at init", "#fff7ed", ec=C_T, fs=7)
    for y0, y1 in ((0.8, 1.1), (1.7, 2.0), (2.5, 2.8)):
        _arrow(ax, (1.15, y0), (1.15, y1), color=C_T)
    ax.text(1.15, 3.75, "shift_a, scale_a, gate_a\nshift_f, scale_f, gate_f", fontsize=7, color=C_T, ha="center", va="bottom")
    # dashed wires from the six modulation vectors to the four places they enter
    for yt, x_end in ((1.62, xm - 1.2), (2.85, xm - 0.6), (4.27, xm - 1.2), (5.5, xm - 0.6)):
        ax.plot([2.1, x_end], [yt, yt], color=C_T, linewidth=0.9, linestyle=(0, (3, 2)))
    ax.plot([2.3, 2.3], [1.62, 5.5], color=C_T, linewidth=0.9, linestyle=(0, (3, 2)))   # bus clears the label
    ax.text(xm + 2.2, 0.75, "gates = 0 at init\n⇒ every block is\nthe identity at step 0", fontsize=7, color=C_T, ha="left", va="center")
    fig.savefig(OUT / "fig_dit_block.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_flow_path() -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.25})
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 50)
    # ---- left: straight paths for several (x0, eps) pairs ------------------------------
    ax = ax0
    x0s = np.array([-1.6, -0.9, -0.3, 0.4, 1.0, 1.7])
    eps = rng.normal(size=6) * 1.1
    for a, e in zip(x0s, eps):
        ax.plot(t, (1 - t) * a + t * e, color=C_TEXT, linewidth=1.4, alpha=0.85)
        ax.plot([0], [a], "o", color=C_TGT, markersize=5)
        ax.plot([1], [e], "s", color=MUTED, markersize=5)
        tm = 0.55
        ax.annotate("", xy=(tm + 0.12, (1 - tm - 0.12) * a + (tm + 0.12) * e), xytext=(tm, (1 - tm) * a + tm * e),
                    arrowprops=dict(arrowstyle="-|>", color=C_T, lw=1.3, mutation_scale=9))
    ax.axvline(0, color=INK, linewidth=0.6)
    ax.axvline(1, color=INK, linewidth=0.6)
    ax.set_xlim(-0.08, 1.08)
    ax.set_xlabel("t", fontsize=9)
    ax.set_ylabel("x", fontsize=9)
    ax.set_title("x_t = (1 − t) x₀ + t ε : straight paths, velocity v = ε − x₀ constant along each", fontsize=9, color=INK)
    ax.text(0, ax.get_ylim()[1] * 0.98, " data x₀ (t = 0)", color=C_TGT, fontsize=8, va="top")
    ax.text(1, ax.get_ylim()[1] * 0.98, "noise ε (t = 1) ", color=MUTED, fontsize=8, va="top", ha="right")
    ax.text(0.55, ax.get_ylim()[0] * 0.95, "arrows: the regression target at each t", color=C_T, fontsize=8, ha="center", va="bottom")
    ax.tick_params(labelsize=8)
    # ---- right: the Gaussian oracle field and Euler trajectories -----------------------
    ax = ax1
    tt, xx = np.meshgrid(np.linspace(0.05, 0.95, 13), np.linspace(-2.6, 2.6, 15))
    v = (2 * tt - 1) / ((1 - tt) ** 2 + tt ** 2) * xx                      # eq. 6: E[v | x_t] for x0 ~ N(0, 1)
    ax.quiver(tt, xx, -np.ones_like(v), -v, color=MUTED, angles="xy", scale_units="xy", scale=14, width=0.003, alpha=0.9)
    x1 = np.array([-2.2, -1.3, -0.5, 0.3, 1.1, 2.0])
    sched = np.linspace(1, 0, 11)
    for x in x1:
        traj = [x]
        for i in range(10):
            ta, tb = sched[i], sched[i + 1]
            vel = (2 * ta - 1) / ((1 - ta) ** 2 + ta ** 2) * traj[-1]
            traj.append(traj[-1] + (tb - ta) * vel)
        ax.plot(sched, traj, "-o", color=C_TEXT, markersize=3, linewidth=1.3)
    ax.set_xlim(1.03, -0.03)
    ax.set_ylim(-2.8, 3.15)
    ax.set_yticks([-2, -1, 0, 1, 2])                                     # no tick under the caption text
    ax.set_xlabel("t  (sampling runs right to left: 1 → 0)", fontsize=9)
    ax.set_ylabel("x", fontsize=9)
    ax.set_title("the exact field for Gaussian data, v = (2t − 1) x / ((1−t)² + t²), with 10 Euler steps", fontsize=9, color=INK)
    ax.text(0.5, 3.05, "field vanishes at t = ½: x₀ and ε enter x_t with equal weight, so E[x₀ | x_t] = E[ε | x_t]", fontsize=7.5, color=INK, ha="center", va="top")
    ax.tick_params(labelsize=8)
    fig.savefig(OUT / "fig_flow_path.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_positions() -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.2})
    # ---- left: position ids of the three segments on the (h, w) plane ------------------
    ax = ax0
    Lx, Gx = 6, 4                                  # a small instance: L = 6 text tokens, G = 4 grid
    for i in range(Lx):
        ax.add_patch(Rectangle((i, i), 1, 1, facecolor=C_TEXT, alpha=0.75, edgecolor="white", linewidth=0.6))
    for r in range(Gx):
        for c in range(Gx):
            ax.add_patch(Rectangle((Lx + c, Lx + r), 1, 1, facecolor=C_REF, alpha=0.7, edgecolor="white", linewidth=0.6))
            ax.add_patch(Rectangle((Lx + Gx + c, Lx + Gx + r), 1, 1, facecolor=C_TGT, alpha=0.7, edgecolor="white", linewidth=0.6))
    ax.text(Lx + 0.6, 1.6, "text token i → (i, i, i)", color=C_TEXT, fontsize=8, ha="left", va="center")
    ax.text(Lx - 0.4, Lx + Gx / 2, "reference\nt = L\n(L, L + r, L + c)", color=C_REF, fontsize=8, ha="right", va="center")
    ax.text(Lx + Gx + Gx / 2, Lx + 2 * Gx + 0.4, "target: t = L + G\n(L + G, L + G + r, L + G + c)", color=C_TGT, fontsize=8, ha="center", va="top")
    ax.annotate("", xy=(Lx + Gx + 0.5, Lx + Gx + 0.5), xytext=(Lx + 0.5, Lx + 0.5),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, mutation_scale=10, linestyle="--"))
    ax.text(Lx + Gx + 0.3, Lx + 1.0, "patch (r, c) of both\nimages: same (h, w)\noffset, shifted by G", fontsize=7.5, color=INK, ha="left", va="top")
    n = Lx + 2 * Gx
    ax.set_xlim(-0.5, n + 0.5)
    ax.set_ylim(n + 2.2, -1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("w id", fontsize=9)
    ax.set_ylabel("h id", fontsize=9)
    ax.set_title(f"position ids (L = {Lx} text tokens, G = {Gx} grid); the t id separates the two images", fontsize=9, color=INK)
    ax.set_xticks(range(0, n + 1, 2))
    ax.set_yticks(range(0, n + 1, 2))
    ax.tick_params(labelsize=7.5)
    ax.grid(True, linewidth=0.3, alpha=0.4)
    # ---- right: RoPE frequency layouts at d_head = 64 (32 pairs), sections (8, 12, 12) ----
    ax = ax1
    pairs = D_HEAD // 2
    sections = (pairs // 4, (pairs - pairs // 4) // 2, pairs - pairs // 4 - (pairs - pairs // 4) // 2)
    theta = 10000.0
    shared = 1.0 / theta ** (np.arange(0, D_HEAD, 2) / D_HEAD)
    remaining, inter, i = list(sections), [], 0
    while len(inter) < pairs:
        a = i % 3
        if remaining[a] > 0:
            inter.append(a)
            remaining[a] -= 1
        i += 1
    contig = sum([[a] * n_ for a, n_ in enumerate(sections)], [])
    per_axis_freq = np.concatenate([1.0 / theta ** (np.arange(n_) / n_) for n_ in sections])
    colors = {0: C_T, 1: C_REF, 2: C_TGT}
    rows = [("interleaved (Qwen3-VL, this module)", inter, shared),
            ("contiguous (Qwen2-VL)", contig, shared),
            ("per-axis ladders (FLUX EmbedND)", contig, per_axis_freq)]
    for ri, (name, axes_, freq) in enumerate(rows):
        y = 2.4 - 1.2 * ri
        for k in range(pairs):
            h = 0.12 + 0.7 * (np.log10(freq[k]) + 4) / 4          # bar height ∝ log frequency, 1e-4 … 1
            ax.add_patch(Rectangle((k, y), 0.9, h, facecolor=colors[axes_[k]], alpha=0.85, edgecolor="none"))
        ax.text(-0.6, y + 0.45, name, fontsize=8, color=INK, ha="right", va="center")
    ax.set_xlim(-14, pairs + 12)
    ax.set_ylim(-0.5, 3.6)
    ax.axis("off")
    ax.set_title("which axis drives each of the 32 rotation pairs (d_head = 64); bar height = log frequency", fontsize=9, color=INK)
    for a, lab in ((0, "t axis (8 pairs)"), (1, "h axis (12 pairs)"), (2, "w axis (12 pairs)")):
        ax.add_patch(Rectangle((-2 + a * 13, -0.4), 0.9, 0.25, facecolor=colors[a]))
        ax.text(-0.8 + a * 13, -0.28, lab, fontsize=7.5, color=INK, va="center")
    ax.text(pairs / 2, 3.45, "pair k = 0 (fastest, period 2π tokens) … 31 (slowest, period ≈ 10⁴·2π)", fontsize=7.5, color=MUTED, ha="center")
    ax.annotate("contiguous: w gets only\nthe slowest frequencies, so\nadjacent columns are nearly\nindistinguishable (§2 Notice)",
                xy=(29, 1.4), xytext=(pairs + 1.5, 1.2), fontsize=7, color=C_TGT, va="center",
                arrowprops=dict(arrowstyle="-|>", color=C_TGT, lw=0.9, mutation_scale=8))
    fig.savefig(OUT / "fig_positions.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_dit_block()
    fig_flow_path()
    fig_positions()
    print("wrote", OUT / "fig_dit_block.png", OUT / "fig_flow_path.png", OUT / "fig_positions.png")
