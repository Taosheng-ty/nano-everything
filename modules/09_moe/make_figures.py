"""Figures for the Module 9 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/09_moe/make_figures.py   # → modules/09_moe/results/fig_dispatch_flow.png,
                                             #   fig_param_accounting.png, fig_capacity_load.png

Figure 1 draws the data flow of one MoE layer: router → top-k selection → stable sort into
one contiguous slice per expert (with the per-expert token counts) → expert matmuls →
gate-weighted combine back to the owning token. Figure 2 draws the FFN parameter accounting
per layer, to scale, for the five configurations of §7. Figure 3 is a capacity / load
histogram schematic at the module's batch shape (T·k = 32,768 assignments over 8 experts): a
balanced layer and a collapsed one against the capacity line of a factor-1.25 capacity.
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

INK, MUTED, ACCENT, ACCENT2, GREEN, AMBER, PAPER = "#1f2937", "#9ca3af", "#2563eb", "#dc2626", "#059669", "#d97706", "#f8fafc"
EXPERT_COLORS = [ACCENT, ACCENT2, GREEN, AMBER]


def fig_dispatch_flow() -> None:
    T, E, K = 12, 4, 2
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(T, E)) + np.array([0.5, 0.0, 0.6, -0.1])  # mildly unbalanced
    assert np.bincount(np.argsort(-logits, axis=1)[:, :K].reshape(-1), minlength=E).min() > 0
    indices = np.argsort(-logits, axis=1)[:, :K]                            # (T, K) top-k
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    w = np.take_along_axis(probs, indices, 1)
    w = w / w.sum(1, keepdims=True)
    flat_e = indices.reshape(-1)
    flat_t = np.repeat(np.arange(T), K)
    order = np.argsort(flat_e, kind="stable")
    sorted_e, sorted_t = flat_e[order], flat_t[order]
    counts = np.bincount(sorted_e, minlength=E)

    fig, ax = plt.subplots(figsize=(14.5, 6.6))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(-1.3, T + 1.6)
    ax.axis("off")
    row_h = 1.0
    HF = 8.2  # header font size

    def token_box(x0, t, label, color="#e5e7eb", width=1.1):
        ax.add_patch(Rectangle((x0, T - 1 - t), width, row_h * 0.86, facecolor=color, edgecolor=INK, linewidth=0.6))
        ax.text(x0 + width / 2, T - 1 - t + 0.43, label, ha="center", va="center", fontsize=7.5, color=INK)

    # column 1: tokens
    for t in range(T):
        token_box(0.2, t, f"x{t}")
    ax.text(0.75, T + 0.25, "tokens\n(T, d)", ha="center", va="bottom", fontsize=HF, color=INK)

    # column 2: router probs + top-k
    x_r = 1.8
    for t in range(T):
        for e in range(E):
            sel = e in indices[t]
            ax.add_patch(Rectangle((x_r + e * 0.5, T - 1 - t), 0.46, row_h * 0.86,
                                   facecolor=EXPERT_COLORS[e] if sel else "#f3f4f6", alpha=0.85 if sel else 1.0,
                                   edgecolor=INK if sel else "#d1d5db", linewidth=0.8 if sel else 0.4))
            ax.text(x_r + e * 0.5 + 0.23, T - 1 - t + 0.43, f"{probs[t, e]:.2f}", ha="center", va="center",
                    fontsize=5.8, color="white" if sel else MUTED)
    ax.text(x_r + 1.0, T + 0.25, "router: softmax(x Wᵀ)\n→ probs (T, E); coloured\n= top-2 selected (+bias, §4)",
            ha="center", va="bottom", fontsize=HF, color=INK)
    for e in range(E):
        ax.text(x_r + e * 0.5 + 0.23, -0.35, f"e{e}", ha="center", va="center", fontsize=7.5, color=EXPERT_COLORS[e])

    # column 3: sorted assignments, one contiguous slice per expert
    x_s = 5.0
    scale = T / (T * K)  # 24 assignments fit into the same height as 12 tokens
    y = T
    starts = np.cumsum(counts) - counts
    for e in range(E):
        n = counts[e]
        h = n * scale
        ax.add_patch(Rectangle((x_s, y - h), 1.5, h, facecolor=EXPERT_COLORS[e], alpha=0.18, edgecolor=EXPERT_COLORS[e], linewidth=1.2))
        rows = sorted_t[starts[e]:starts[e] + n]
        for i, t in enumerate(rows):
            yy = y - (i + 1) * scale
            ax.add_patch(Rectangle((x_s + 0.05, yy + 0.04), 1.4, scale - 0.08, facecolor="#e5e7eb", edgecolor=INK, linewidth=0.4))
            ax.text(x_s + 0.75, yy + scale / 2, f"x{t}", ha="center", va="center", fontsize=6.2, color=INK)
        ax.text(x_s + 1.62, y - h / 2, f"expert {e}\nn{e} = {n}", ha="left", va="center", fontsize=8, color=EXPERT_COLORS[e])
        y -= h
    ax.text(x_s + 0.75, T + 0.25, "stable sort by expert\n→ (T·k, d), token order kept\ncounts = bincount = " + str(counts.tolist()),
            ha="center", va="bottom", fontsize=HF, color=INK)

    # column 4: expert matmuls
    x_e = 8.6
    y = T
    for e in range(E):
        n = counts[e]
        h = n * scale
        ax.add_patch(Rectangle((x_e, y - h + 0.05), 1.9, h - 0.1, facecolor=EXPERT_COLORS[e], alpha=0.85, edgecolor=INK, linewidth=0.6))
        ax.text(x_e + 0.95, y - h / 2, f"F$_{e}$ = SwiGLU$_{e}$\n({n}, d) → ({n}, d_e) → ({n}, d)", ha="center", va="center", fontsize=7.2, color="white")
        ax.annotate("", xy=(x_e, y - h / 2), xytext=(x_s + 1.5 + 0.9, y - h / 2),
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9))
        y -= h
    ax.text(x_e + 0.95, T + 0.25, "E matmuls on contiguous\nslices (one grouped GEMM in\nMegaBlocks / fused_moe)",
            ha="center", va="bottom", fontsize=HF, color=INK)

    # column 5: combine
    x_c = 12.4
    for t in range(T):
        token_box(x_c, t, f"y{t}", color="#fef3c7", width=1.3)
    ax.text(x_c + 0.65, T + 0.25, "combine: index_add_\ny_t = Σ_e w_t,e · F_e(x_t)\n→ (T, d)", ha="center", va="bottom", fontsize=HF, color=INK)

    # trace one token through the whole layer
    t_star = 5
    for e in indices[t_star]:
        pos = int(np.where((sorted_t == t_star) & (sorted_e == e))[0][0])
        y_mid = T - (pos + 0.5) * scale
        ax.add_patch(FancyArrowPatch((1.3, T - 1 - t_star + 0.43), (x_s, y_mid), connectionstyle="arc3,rad=-0.15",
                                     arrowstyle="->", color=EXPERT_COLORS[e], lw=1.4, alpha=0.9))
        ax.add_patch(FancyArrowPatch((x_e + 1.9, y_mid), (x_c, T - 1 - t_star + 0.43), connectionstyle="arc3,rad=-0.15",
                                     arrowstyle="->", color=EXPERT_COLORS[e], lw=1.4, alpha=0.9))
    ax.text(x_e + 0.95, -0.7, f"traced: x{t_star} → experts {indices[t_star].tolist()} with weights "
            f"{w[t_star, 0]:.2f}, {w[t_star, 1]:.2f}\n(renormalised to sum to 1)",
            ha="center", va="center", fontsize=8, color=INK)
    ax.text(x_s + 0.75, -0.7, "k = 2 slots per token; a dropped slot\n(capacity, §3) contributes nothing",
            ha="center", va="center", fontsize=8, color=MUTED)
    fig.suptitle("Figure 1. One MoE layer: router → top-k → sorted dispatch (one slice per expert) → experts → combine",
                 fontsize=11, color=INK, y=0.985)
    fig.savefig(OUT / "fig_dispatch_flow.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_capacity_load() -> None:
    T, K, E, CF = 64 * 256, 2, 8, 1.25
    assignments = T * K                     # 32,768
    mean = assignments / E                  # 4,096
    cap = int(np.ceil(CF * assignments / E))  # 5,120
    # schematic shares: a balanced layer, and a collapsed one with two hot experts
    balanced = np.array([0.13, 0.12, 0.125, 0.13, 0.12, 0.125, 0.125, 0.125])
    collapsed = np.array([0.32, 0.22, 0.10, 0.09, 0.08, 0.07, 0.10, 0.02])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, shares, title in zip(axes, [balanced, collapsed],
                                 ["balanced (aux loss or bias controller)", "collapsed (no balancing)"]):
        loads = shares / shares.sum() * assignments
        kept = np.minimum(loads, cap)
        dropped = loads - kept
        ax.bar(range(E), kept, color=ACCENT, alpha=0.8, edgecolor=INK, linewidth=0.5, label="served (≤ capacity)")
        ax.bar(range(E), dropped, bottom=kept, color=ACCENT2, alpha=0.75, hatch="//", edgecolor=INK, linewidth=0.5,
               label="dropped to the residual path")
        ax.axhline(mean, color=INK, linestyle=":", linewidth=1.0, label=f"mean T·k/E = {int(mean):,}")
        ax.axhline(cap, color=ACCENT2, linestyle="--", linewidth=1.2, label=f"capacity ⌈{CF}·T·k/E⌉ = {cap:,}")
        for e in range(E):
            ax.text(e, loads[e] + 150, f"{shares[e] / shares.sum():.0%}", ha="center", va="bottom", fontsize=7.5, color=INK)
        n_drop = int(dropped.sum())
        ax.set_title(f"{title}\ndropped: {n_drop:,} of {assignments:,} assignments ({n_drop / assignments:.1%})",
                     fontsize=9.5, color=INK)
        ax.set_xlabel("expert")
        ax.set_xticks(range(E))
        ax.set_ylim(0, 12500)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper right", fontsize=7.5, frameon=False)
    axes[0].set_ylabel("assignments per expert, one batch (64 × 256 tokens, k = 2)")
    fig.suptitle("Figure 3. Load per expert against the capacity line (schematic shares; the real "
                 "ones are in §7)", fontsize=11, color=INK, y=1.02)
    fig.savefig(OUT / "fig_capacity_load.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_param_accounting() -> None:
    d_model, d_ff = 512, 1344
    dense = 3 * d_model * d_ff  # 2,064,384 per layer

    def expert(d_ff_e):
        return 3 * d_model * d_ff_e

    configs = [
        ("dense\nd_ff 1344", [("ffn", dense, True)], None),
        ("active-matched\n8 × 672, top-2", [("e", expert(672), i < 2) for i in range(8)], None),
        ("total-matched\n8 × 168, top-2", [("e", expert(168), i < 2) for i in range(8)], None),
        ("DeepSeekMoE\n8 × 336 top-2 + shared 672", [("e", expert(336), i < 2) for i in range(8)] + [("shared", expert(672), True)], None),
        ("copy-upcycled\n8 × 1344, top-2", [("e", expert(1344), i < 2) for i in range(8)], None),
    ]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.axis("off")
    unit = 1.0 / dense  # dense FFN = 1 unit of height
    x = 0.0
    for title, blocks, _ in configs:
        y = 0.0
        total = sum(b[1] for b in blocks)
        active = sum(b[1] for b in blocks if b[2])
        for name, n, is_active in blocks:
            h = n * unit
            color = ACCENT if is_active and name != "shared" else (AMBER if name == "shared" else "#e5e7eb")
            ax.add_patch(Rectangle((x, y), 1.2, h, facecolor=color, alpha=0.85 if is_active else 1.0,
                                   edgecolor=INK, linewidth=0.5))
            y += h
        ax.text(x + 0.6, -0.35, title, ha="center", va="top", fontsize=8.5, color=INK)
        ax.text(x + 0.6, y + 0.15, f"total {total / 1e6:.2f}M\nactive {active / 1e6:.2f}M\n"
                f"FLOPs/token 2·active = {2 * active / 1e6:.1f}M", ha="center", va="bottom", fontsize=8, color=INK)
        x += 1.9
    ax.add_patch(Rectangle((x, 0), 0.3, 0.3, facecolor=ACCENT, alpha=0.85, edgecolor=INK, linewidth=0.5))
    ax.text(x + 0.4, 0.15, "routed, active for this token (k = 2)", va="center", fontsize=8, color=INK)
    ax.add_patch(Rectangle((x, 0.5), 0.3, 0.3, facecolor=AMBER, edgecolor=INK, linewidth=0.5))
    ax.text(x + 0.4, 0.65, "shared expert (always active)", va="center", fontsize=8, color=INK)
    ax.add_patch(Rectangle((x, 1.0), 0.3, 0.3, facecolor="#e5e7eb", edgecolor=INK, linewidth=0.5))
    ax.text(x + 0.4, 1.15, "stored, idle for this token", va="center", fontsize=8, color=INK)
    ax.set_xlim(-0.3, x + 3.2)
    ax.set_ylim(-1.3, 9.6)
    fig.suptitle("Figure 2. FFN parameters per layer, to scale (dense SwiGLU 3·512·1344 = 2.06M is one block height); "
                 "the router (8·512 = 4k) is too small to draw", fontsize=10.5, color=INK, y=0.98)
    fig.savefig(OUT / "fig_param_accounting.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_dispatch_flow()
    fig_param_accounting()
    fig_capacity_load()
    print("wrote", OUT / "fig_dispatch_flow.png", OUT / "fig_param_accounting.png", OUT / "fig_capacity_load.png")
