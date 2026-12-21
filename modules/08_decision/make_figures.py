"""Figures for the Module 8 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/08_decision/make_figures.py
    # → modules/08_decision/results/fig_three_families.png, fig_dt_tokens.png, fig_flow_direction.png

Figure 1 draws the three decision-model families on the same (frame, goal) → action
problem: a planner that searches a world model at test time, a return-conditioned sequence
model with a return knob, and a generative policy that denoises an action chunk. Figure 2 is
the Decision Transformer's token layout at the module's shapes (goal prefix, then
``[rtg_t, state_t, action_t]`` per step) with its causal mask and the state tokens the logits
are read from. The third figure, Figure 6 in the handout's numbering, is the flow policy's
direction convention (t = 0 data, t = 1 noise, Euler steps against the velocity).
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

INK, MUTED, ACCENT, ACCENT2, ACCENT3, PAPER = "#1f2937", "#9ca3af", "#2563eb", "#dc2626", "#059669", "#f8fafc"


def _box(ax, xy, w, h, text, color=PAPER, edge=INK, fontsize=8, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02", facecolor=color, edgecolor=edge,
                                linewidth=1.0, linestyle=ls))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize, color=INK,
            fontweight="bold" if bold else "normal")


def _arrow(ax, p, q, color=INK, lw=1.2, style="->", shrink=2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, color=color, lw=lw, mutation_scale=10,
                                 shrinkA=shrink, shrinkB=shrink))


def fig_three_families() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.0), gridspec_kw={"wspace": 0.05})
    titles = [
        ("(a) Planning in a world model  (§6)", "trains: dynamics f.   at test time: search"),
        ("(b) Return-conditioned sequence model  (§4)", "trains: p(a | g, R̂, s, …).   at test time: ask for R̂"),
        ("(c) Generative policy over a chunk  (§5)", "trains: velocity v(x_t, t | s, g).   at test time: denoise"),
    ]
    for ax, (title, sub) in zip(axes, titles):
        ax.set_xlim(0, 12.6)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=10)
        ax.text(0, 9.75, sub, fontsize=7.5, color=MUTED, ha="left", va="center")
        # shared inputs on the left: frame and goal image
        _box(ax, (0.2, 6.6), 2.2, 1.3, "frame s_t\n(3×64×64)", color="#e0e7ff", fontsize=6.8)
        _box(ax, (0.2, 4.6), 2.2, 1.3, "goal image g\n(3×64×64)", color="#d1fae5", fontsize=6.8)
        # shared output on the right
        _box(ax, (10.4, 5.6), 2.1, 1.3, "action a_t\n{stay, ↑, ↓, ←, →}", color="#fee2e2", fontsize=6.8)

    # (a) planner
    ax = axes[0]
    _box(ax, (2.9, 6.6), 1.9, 1.3, "encode\nz_t = e(s_t)", fontsize=6.8)
    _box(ax, (2.9, 4.6), 1.9, 1.3, "encode\nz_g = e(g)", fontsize=6.8)
    _arrow(ax, (2.4, 7.25), (2.9, 7.25))
    _arrow(ax, (2.4, 5.25), (2.9, 5.25))
    _box(ax, (5.2, 3.3), 4.4, 4.9, "", color="#f1f5f9", edge=MUTED, ls="--")
    ax.text(7.4, 7.85, "CEM × 8 iterations", fontsize=7.5, color=INK, ha="center", va="center", fontweight="bold")
    _box(ax, (5.4, 6.5), 4.0, 0.9, "sample 512 sequences\na_1..a_H ~ p", fontsize=6.3)
    _box(ax, (5.4, 5.3), 4.0, 0.9, "roll z ← f(z, a), H times", fontsize=6.3)
    _box(ax, (5.4, 4.1), 4.0, 0.9, "cost Σ_t ‖z_t − z_g‖²\nkeep 64 elites, refit p", fontsize=6.3)
    _arrow(ax, (7.4, 6.5), (7.4, 6.2))
    _arrow(ax, (7.4, 5.3), (7.4, 5.0))
    ax.add_patch(FancyArrowPatch((9.45, 4.55), (9.45, 6.95), arrowstyle="->", color=ACCENT2, lw=1.2, mutation_scale=10,
                                 connectionstyle="arc3,rad=-0.7"))
    _arrow(ax, (4.8, 7.25), (5.4, 6.95))
    _arrow(ax, (4.8, 5.25), (5.4, 4.55))
    _arrow(ax, (9.6, 5.75), (10.4, 6.1))
    ax.text(2.9, 2.5, "execute a_1, re-observe, replan (MPC); no policy is trained", fontsize=7.2, color=INK,
            ha="left", va="center")
    ax.text(2.9, 1.6, "needs: a world model and a cost", fontsize=7.2, color=MUTED, ha="left", va="center")
    ax.text(2.9, 1.0, "fails when: the latent metric lies about walls", fontsize=7.2, color=MUTED, ha="left", va="center")

    # (b) DT
    ax = axes[1]
    _box(ax, (2.9, 2.2), 2.6, 1.2, "return knob\nR̂_0 = −ratio·BFS", color="#fef3c7", fontsize=6.8)
    toks = ["g", "R̂_0", "s_0", "a_0", "R̂_1", "s_1", "a_1", "…", "R̂_t", "s_t"]
    cols = {"g": "#d1fae5", "R": "#fef3c7", "s": "#e0e7ff", "a": "#fee2e2", "…": PAPER}
    x0, w = 2.9, 0.6
    for i, tk in enumerate(toks):
        ax.add_patch(Rectangle((x0 + i * w, 5.1), w, 0.7, facecolor=cols[tk[0]], edgecolor=INK, linewidth=0.6))
        ax.text(x0 + i * w + w / 2, 5.45, tk, ha="center", va="center", fontsize=6.5, color=INK)
    _box(ax, (2.9, 6.6), 6.0, 1.0, "causal Transformer (3 blocks, d = 128, RoPE)", fontsize=7)
    _arrow(ax, (2.4, 7.25), (x0 + 9 * w + w / 2, 5.8), color=MUTED, lw=0.8)
    _arrow(ax, (2.4, 5.25), (x0 + w / 2, 5.1), color=MUTED, lw=0.8)
    _arrow(ax, (4.2, 3.4), (x0 + w / 2 + w, 5.1), color=ACCENT2, lw=1.0)
    _arrow(ax, (x0 + 9 * w + w / 2, 5.8), (x0 + 9 * w + w / 2, 6.6), color=ACCENT, lw=1.4)
    _arrow(ax, (8.9, 7.1), (10.4, 6.3), color=ACCENT, lw=1.4)
    ax.text(9.75, 7.9, "logits read at s_t", fontsize=6.5, color=ACCENT, ha="center", va="center")
    ax.text(2.9, 4.5, "R̂_{t+1} = R̂_t + 1 after every step (reward −1)", fontsize=7, color=INK, ha="left", va="center")
    ax.text(5.8, 2.5, "needs: offline trajectories with returns", fontsize=7.2, color=MUTED, ha="left", va="center")
    ax.text(5.8, 1.9, "(hindsight: every window end is a goal)", fontsize=7.2, color=MUTED, ha="left", va="center")
    ax.text(5.8, 1.0, "fails when: the requested R̂ never appears in the data", fontsize=7.2, color=MUTED, ha="left",
            va="center")

    # (c) generative policy
    ax = axes[2]
    _box(ax, (2.9, 6.6), 2.2, 1.3, "enc(s_t), enc(g)\nconcat", fontsize=6.8)
    _arrow(ax, (2.4, 7.25), (2.9, 7.25))
    _arrow(ax, (2.4, 5.25), (2.9, 6.6))
    xs = np.linspace(3.4, 7.8, 5)
    labels = ["x_1 ~ N(0, I)", "x_0.75", "x_0.5", "x_0.25", "x_0 (chunk)"]
    for i, (x, lab) in enumerate(zip(xs, labels)):
        a = 0.2 + 0.8 * i / 4
        ax.add_patch(Rectangle((x - 0.42, 3.9), 0.84, 1.1, facecolor=ACCENT, alpha=a, edgecolor=INK, linewidth=0.6))
        ax.text(x, 3.55 if i % 2 == 0 else 3.2, lab, ha="center", va="center", fontsize=6.3, color=INK)
        if i < 4:
            _arrow(ax, (x + 0.45, 4.45), (xs[i + 1] - 0.45, 4.45), color=ACCENT2, lw=1.2)
    ax.text(5.6, 5.4, "x ← x − (1/steps)·v(x, t | s_t, g),   t: 1 → 0", fontsize=7.2, color=ACCENT2, ha="center",
            va="center")
    _arrow(ax, (4.0, 6.6), (5.2, 5.7), color=MUTED, lw=0.8)
    _box(ax, (8.8, 3.7), 2.0, 1.3, "argmax over A\nper chunk step", fontsize=6.8)
    _arrow(ax, (8.25, 4.45), (8.8, 4.35))
    _arrow(ax, (10.3, 5.0), (10.9, 5.6), color=ACCENT, lw=1.4)
    ax.text(2.9, 2.5, "chunk of 4 actions generated jointly; execute 1 (closed loop)", fontsize=7.2, color=INK,
            ha="left", va="center")
    ax.text(2.9, 1.9, "or all 4 (open loop) before re-observing", fontsize=7.2, color=INK, ha="left", va="center")
    ax.text(2.9, 1.0, "needs: clean demos.  fails when: the data is noisy (it imitates the noise)", fontsize=7.2,
            color=MUTED, ha="left", va="center")

    fig.suptitle("Figure 1. Three ways from (frame, goal) to an action on the same block world",
                 fontsize=11, color=INK, y=1.0)
    fig.savefig(OUT / "fig_three_families.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_dt_tokens() -> None:
    K = 3
    toks = ["g"] + [f"{kind}_{t}" for t in range(K) for kind in ("R̂", "s", "a")]
    n = len(toks)
    colors = {"g": "#d1fae5", "R": "#fef3c7", "s": "#e0e7ff", "a": "#fee2e2"}
    fig = plt.figure(figsize=(9.6, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.15)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(-0.6, n + 0.2)
    ax.set_ylim(-3.6, 3.4)
    ax.axis("off")
    # tokens
    for i, tk in enumerate(toks):
        ax.add_patch(Rectangle((i, 0), 1, 1, facecolor=colors[tk[0]], edgecolor=INK, linewidth=0.8))
        ax.text(i + 0.5, 0.5, tk, ha="center", va="center", fontsize=9, color=INK)
        ax.text(i + 0.5, -0.35, str(i), ha="center", va="center", fontsize=7.5, color=MUTED)
    ax.text(-0.1, -0.35, "pos", ha="right", va="center", fontsize=7.5, color=MUTED)
    # timestep embedding bands
    for t in range(K):
        ax.add_patch(Rectangle((1 + 3 * t, 1.25), 3, 0.5, facecolor="#f1f5f9", edgecolor=MUTED, linewidth=0.8))
        ax.text(1 + 3 * t + 1.5, 1.5, f"+ time_emb[{t}]", ha="center", va="center", fontsize=7.5, color=INK)
    ax.text(0.5, 1.5, "enc(g)", ha="center", va="center", fontsize=7, color=INK)
    ax.text(n / 2, 2.6, "one learned timestep embedding per step, added to all three tokens of the step\n"
                        "(the paper's only positional signal); RoPE inside the blocks acts on the flat position",
            ha="center", va="center", fontsize=7.5, color=MUTED)
    # read-out arrows from state tokens
    for t in range(K):
        p = 2 + 3 * t
        ax.add_patch(FancyArrowPatch((p + 0.5, -0.7), (p + 0.5, -1.9), arrowstyle="->", color=ACCENT, lw=1.4,
                                     mutation_scale=10))
        ax.text(p + 0.5, -2.25, f"logits_{t}\n→ a_{t}", ha="center", va="center", fontsize=8, color=ACCENT)
    ax.text(n / 2, -3.15, "read at position 2 + 3t (the state token: has seen R̂_t and s_t, not a_t);\n"
                          "x[:, 1::3] would read the return tokens and act from s_{<t} only",
            ha="center", va="center", fontsize=7.5, color=INK)
    ax.set_title("token layout: goal prefix, then [R̂_t, s_t, a_t] per step (K = 3)", fontsize=9.5, color=INK,
                 loc="left")

    # causal mask
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, n)
    ax2.set_ylim(n + 2.0, -0.3)
    ax2.set_aspect("equal")
    ax2.axis("off")
    for q in range(n):
        for k in range(n):
            if k > q:
                fc, alpha = "white", 1.0
            else:
                fc = colors[toks[k][0]]
                alpha = 0.95 if toks[q][0] == "s" else 0.45
            ax2.add_patch(Rectangle((k, q), 1, 1, facecolor=fc, alpha=alpha, edgecolor="#e5e7eb", linewidth=0.5))
    for t in range(K):
        q = 2 + 3 * t
        ax2.add_patch(Rectangle((0, q), q + 1, 1, fill=False, edgecolor=ACCENT, linewidth=1.6))
    for i, tk in enumerate(toks):
        ax2.text(i + 0.5, n + 0.15, tk, ha="center", va="top", fontsize=7, color=INK, rotation=90)
        ax2.text(-0.3, i + 0.5, tk, ha="right", va="center", fontsize=7, color=INK)
    ax2.text(n / 2, n + 1.75, "columns = keys, rows = queries; blue frames = the state-token rows the logits come from",
             ha="center", va="center", fontsize=6.8, color=MUTED)
    ax2.set_title("causal mask over the 1 + 3K tokens", fontsize=9.5, color=INK, loc="left")
    fig.suptitle("Figure 2. The Decision Transformer's sequence and where the action is read", fontsize=11,
                 color=INK, y=1.0)
    fig.savefig(OUT / "fig_dt_tokens.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_flow_direction() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-2.3, 1.9)
    ax.axis("off")
    # one coordinate of the chunk: x0 = +1 (the demonstrated action) or −1 (every other action)
    t = np.linspace(0, 1, 50)
    eps = 0.6
    for x0, c, lab in ((1.0, ACCENT3, "demonstrated action: x_0 = +1"), (-1.0, ACCENT2, "every other action: x_0 = −1")):
        ax.plot(t, (1 - t) * x0 + t * eps, color=c, lw=2)
        ax.scatter([0], [x0], color=c, zorder=3, s=30)
        ax.text(-0.02, x0, lab, ha="right", va="center", fontsize=7.5, color=c)
    ax.scatter([1], [eps], color=INK, zorder=3, s=30)
    ax.text(1.02, eps, "ε ~ N(0, 1)", ha="left", va="center", fontsize=7.5, color=INK)
    ax.axvline(0, color=MUTED, lw=0.8, ls=":")
    ax.axvline(1, color=MUTED, lw=0.8, ls=":")
    ax.text(0, -1.3, "t = 0\ndata", ha="center", va="center", fontsize=8, color=INK)
    ax.text(1, -1.3, "t = 1\nnoise", ha="center", va="center", fontsize=8, color=INK)
    ax.text(0.5, 1.7, "x_t = (1 − t)·x_0 + t·ε        target v = dx_t/dt = ε − x_0  (constant along the path)",
            ha="center", va="center", fontsize=8.5, color=INK)
    # Euler steps against v, 4 steps
    steps = 4
    x = eps
    for i in range(steps):
        ti = 1 - i / steps
        tn = ti - 1 / steps
        v = eps - 1.0
        xn = x - v / steps
        ax.add_patch(FancyArrowPatch((ti, x), (tn, xn), arrowstyle="->", color=ACCENT, lw=1.6, mutation_scale=12))
        x = xn
    ax.text(0.5, -1.95, "sampler: x ← x − (1/steps)·v(x, t),  t = 1, 1 − 1/steps, …  (4 steps shown); with the\n"
                        "true v one step lands on x_0; stepping the other way gives 2x_1 − x_0",
            ha="center", va="center", fontsize=7.5, color=ACCENT)
    ax.set_title("Figure 6. The flow policy's direction convention on one coordinate of the chunk", fontsize=10,
                 color=INK, loc="left")
    fig.savefig(OUT / "fig_flow_direction.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_three_families()
    fig_dt_tokens()
    fig_flow_direction()
    print("wrote", OUT / "fig_three_families.png", OUT / "fig_dt_tokens.png", OUT / "fig_flow_direction.png")
