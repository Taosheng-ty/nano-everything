"""Figures for the Module 15 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/15_vla/make_figures.py   # → modules/15_vla/results/fig_vla_sequence.png,
                                            #   fig_chunk_timeline.png, fig_expert_mask.png

Figure 1 draws the data path of one decision: the 112×112 frame → 8×8 patches → 16 merged
image tokens → the LM sequence with the instruction, the ``<|action|>`` boundary and the K
action slots, and the two heads that read it (token head: the LM head over the action rows;
flow head: K noisy action tokens attending to the LM's per-layer keys and values).
Figure 2 draws the action-chunk timeline of the handout's "Try it" episode (BFS 7, K = 4):
receding-horizon execution (execute 1, seven decodes) against open-loop chunks (execute 4,
two decodes). Figure 3 draws the attention mask of the π0-style action expert: a causal
prefix, actions that see the whole real prefix and each other, a prefix that never sees actions.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

INK, MUTED, PAPER = "#1f2937", "#9ca3af", "#f8fafc"
C_IMG, C_TXT, C_ACT, C_BND, C_PAD = "#2563eb", "#059669", "#dc2626", "#d97706", "#e5e7eb"
K = 4


def _box(ax, x, y, w, h, color, text="", fs=7.5, alpha=0.85, tc="white", lw=0.6, ec=PAPER, **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, alpha=alpha, edgecolor=ec, linewidth=lw, **kw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def fig_vla_sequence() -> None:
    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.05)
    # ---- top: observation → tokens → sequence --------------------------------------------
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")
    # the frame as an 8×8 grid of patches
    x0, y0, s = 1.0, 1.0, 1.0
    for r in range(8):
        for c in range(8):
            col = "#374151" if (r, c) in {(0, 5), (1, 3), (2, 3), (2, 6), (3, 3), (4, 5), (5, 1), (5, 5), (6, 1), (6, 5)} else "#111827"
            _box(ax, x0 + c * s, y0 + (7 - r) * s, s, s, col, alpha=1.0, ec="#4b5563", lw=0.4)
    _box(ax, x0 + 7 * s, y0 + 3 * s, s, s, "#3cc85a", alpha=1.0, ec="#4b5563", lw=0.4)      # green square (4, 7)
    _box(ax, x0 + 3 * s, y0 + 2 * s, s, s, "#aa50c8", alpha=1.0, ec="#4b5563", lw=0.4)      # purple square (5, 3)
    _box(ax, x0 + 3 * s + 0.15, y0 + 0 * s + 0.15, 0.7, 0.7, "#e63c3c", alpha=1.0, ec="none")  # agent (7, 3)
    ax.text(x0 + 4, y0 - 0.5, "frame 112×112 = 8×8 patches of 14 px\n(one grid cell = one ViT patch)", ha="center",
            va="top", fontsize=7.5, color=INK)
    # arrow to merged tokens
    ax.add_patch(FancyArrowPatch((10.0, 5.0), (14.5, 5.0), arrowstyle="->", color=INK, lw=1.2, mutation_scale=12))
    ax.text(12.2, 5.6, "ViT\n+ 2×2 merge", ha="center", va="bottom", fontsize=7, color=INK)
    # 4×4 merged token grid
    for r in range(4):
        for c in range(4):
            _box(ax, 15.0 + c * 1.0, 3.0 + (3 - r) * 1.0, 1.0, 1.0, C_IMG, alpha=0.75, ec=PAPER)
    ax.text(17.0, 2.5, "16 image tokens\n(d = 512)", ha="center", va="top", fontsize=7.5, color=INK)
    ax.add_patch(FancyArrowPatch((19.5, 5.0), (23.0, 5.0), arrowstyle="->", color=INK, lw=1.2, mutation_scale=12))
    # the sequence
    seq = ([("<|vs|>", C_BND, 3.6)] + [("", C_IMG, 1.1)] * 16 + [("<|ve|>", C_BND, 3.6)]
           + [(w, C_TXT, 4.6) for w in ["go", "to", "the", "green", "square"]] + [("<|action|>", C_BND, 5.6)]
           + [(f"a{j + 1}", C_ACT, 3.0) for j in range(K)] + [("eos", C_PAD, 3.0)])
    x = 23.5
    xs = []
    for text, col, w in seq:
        _box(ax, x, 4.2, w, 1.6, col, text, fs=7, alpha=0.9 if col != C_PAD else 1.0, tc=INK if col == C_PAD else "white")
        xs.append((x, w))
        x += w + 0.12
    ax.text(23.5 + 1.1 * 8 + 3.6, 6.2, "image block ×history", ha="center", va="bottom", fontsize=7.5, color=C_IMG)
    tx = xs[18][0]
    ax.text(tx + 12, 6.2, "instruction (L tokens, right-padded)", ha="center", va="bottom", fontsize=7.5, color=C_TXT)
    ax.text(xs[24][0] + 6.5, 6.2, "K action slots", ha="center", va="bottom", fontsize=7.5, color=C_ACT)
    # labels row
    ax.text(23.5 - 0.4, 3.0, "labels", ha="right", va="center", fontsize=7.5, color=INK)
    for i, (xx, w) in enumerate(xs):
        if 24 <= i < 24 + K:
            _box(ax, xx, 2.2, w, 1.6, C_ACT, f"a{i - 23}", fs=7, alpha=0.9)
        else:
            _box(ax, xx, 2.2, w, 1.6, C_PAD, "−100" if w >= 3 else "", fs=6.5, alpha=1.0, tc=MUTED)
    # "predicts" arrows: position before slot j predicts a_{j+1}
    for j in range(K):
        src_x = xs[23 + j][0] + xs[23 + j][1] / 2
        dst_x = xs[24 + j][0] + xs[24 + j][1] / 2
        ax.add_patch(FancyArrowPatch((src_x, 4.1), (dst_x, 3.9), arrowstyle="->", color=C_ACT, lw=0.9,
                                     mutation_scale=9, connectionstyle="arc3,rad=-0.4"))
    ax.text(xs[23][0] + 10, 1.3, "the loss is on the K action slots only; <|action|> predicts a₁ (eq. 3–4)",
            ha="center", va="top", fontsize=7.5, color=INK)
    ax.text(50, 9.6, "Figure 1. One decision: observation + instruction → token sequence → action head",
            ha="center", va="top", fontsize=11, color=INK)

    # ---- bottom: the two heads ------------------------------------------------------------
    ax = fig.add_subplot(gs[1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")
    # left: token head
    ax.text(24, 9.6, "(a) actions as tokens (RT-2 / OpenVLA, §2–§3)", ha="center", va="top", fontsize=9.5, color=INK)
    for i, (text, col, w) in enumerate([("image ×16", C_IMG, 8), ("instruction", C_TXT, 8), ("<|action|>", C_BND, 6),
                                        ("a₁", C_ACT, 3), ("a₂", C_ACT, 3), ("a₃", C_ACT, 3)]):
        xx = 4 + sum(ww + 0.3 for _, _, ww in [("", "", 8), ("", "", 8), ("", "", 6), ("", "", 3), ("", "", 3), ("", "", 3)][:i])
        _box(ax, xx, 1.2, w, 1.5, col, text, fs=7)
    _box(ax, 4, 3.4, 33, 2.2, "#f3f4f6", "Module 2's VLM: ViT → merger → 4-layer LM with M-RoPE (causal)", fs=8, tc=INK, ec="#d1d5db")
    _box(ax, 4, 6.3, 33, 1.5, C_ACT, "LM head at the action positions, argmax over the 5 action rows", fs=7.2)
    ax.add_patch(FancyArrowPatch((20.5, 5.6), (20.5, 6.3), arrowstyle="->", color=INK, lw=1.0, mutation_scale=10))
    ax.text(29.25, 8.4, "ar: K passes, one token each   |   parallel (OFT): one pass, K placeholders",
            ha="center", va="top", fontsize=7.2, color=INK)
    # right: flow head
    ax.text(74, 9.6, "(b) flow-matching action expert (π0, §4)", ha="center", va="top", fontsize=9.5, color=INK)
    _box(ax, 53, 3.4, 22, 2.2, "#f3f4f6", "the same VLM over the prefix\n(image + instruction [+ <|action|>])", fs=7.5, tc=INK, ec="#d1d5db")
    for i, (text, col, w) in enumerate([("image ×16", C_IMG, 8), ("instruction", C_TXT, 8), ("<|action|>", C_BND, 5.5)]):
        xx = 53 + sum(ww + 0.3 for ww in [8, 8, 5.5][:i])
        _box(ax, xx, 1.2, w, 1.5, col, text, fs=7)
    _box(ax, 78, 3.4, 19, 2.2, "#fee2e2", "action expert: 4 layers, width 256\nq/k/v → the LM's 16×32 heads", fs=7.5, tc=INK, ec="#fca5a5")
    for j in range(K):
        _box(ax, 78.5 + j * 4.6, 1.2, 4.2, 1.5, C_ACT, f"x_t[{j}]", fs=7, alpha=0.7)
    ax.text(87.5, 0.9, "K noisy actions + time t (bidirectional)", ha="center", va="top", fontsize=7, color=INK)
    for layer in range(4):
        y = 3.7 + layer * 0.45
        ax.add_patch(FancyArrowPatch((75.2, y), (77.8, y), arrowstyle="->", color=C_IMG, lw=0.9, mutation_scale=8))
    ax.text(76.5, 3.1, "per-layer (k, v)", ha="center", va="top", fontsize=6.8, color=C_IMG)
    _box(ax, 53, 6.3, 44, 1.5, C_ACT, "velocity v(x_t, t | prefix): 10 Euler steps from t = 1 to 0, then argmax per action", fs=7.5)
    ax.add_patch(FancyArrowPatch((87.5, 5.6), (87.5, 6.3), arrowstyle="->", color=INK, lw=1.0, mutation_scale=10))
    ax.text(75, 8.4, "the prefix never attends to the actions; the expert attends to prefix + itself (Figure 3)",
            ha="center", va="top", fontsize=7.2, color=INK)
    fig.savefig(OUT / "fig_vla_sequence.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_chunk_timeline() -> None:
    # the handout's "Try it" episode (layout 7, "go to the green square"): BFS 7, the seven decoded chunks
    chunks = [["right", "right", "right", "up"], ["right", "right", "up", "up"], ["right", "up", "up", "up"],
              ["up", "up", "up", "right"], ["up", "up", "right", "stay"], ["up", "right", "stay", "stay"],
              ["right", "stay", "stay", "stay"]]
    short = {"right": "→", "left": "←", "up": "↑", "down": "↓", "stay": "·"}
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.4), gridspec_kw={"hspace": 0.55})
    for ax, execute in zip(axes, (1, K)):
        ax.set_xlim(-0.6, 11.2)
        ax.set_ylim(-0.8, 7.6)
        ax.axis("off")
        decodes = list(range(0, 7, execute))
        for n, t0 in enumerate(decodes):
            y = 6.4 - n * (6.0 / max(1, len(decodes) - 1)) if len(decodes) > 1 else 3.5
            ch = chunks[t0]
            for j, a in enumerate(ch):
                executed = j < execute
                _box(ax, t0 + j, y - 0.4, 1.0, 0.8, C_ACT if executed else "white", short[a], fs=9,
                     alpha=0.9 if executed else 1.0, tc="white" if executed else MUTED,
                     ec=C_ACT if executed else MUTED, lw=1.0 if executed else 0.8, hatch=None if executed else "///")
            ax.text(t0 - 0.15, y, f"decode @ t={t0}", ha="right", va="center", fontsize=7.5, color=INK)
        for t in range(8):
            ax.plot([t, t], [-0.3, 7.2], color="#e5e7eb", lw=0.6, zorder=0)
            ax.text(t + 0.5 if t < 7 else t, -0.5, f"t={t}" if t < 7 else "goal", ha="center", va="top", fontsize=7.5, color=INK)
        title = ("execute 1 (receding horizon, the default here): 7 decodes for 7 steps; "
                 "each chunk is a full 4-step plan, only its first action runs"
                 if execute == 1 else
                 "execute 4 (open loop, as OFT runs its chunks; π0 executes 25 of 50): 2 decodes for 7 steps; "
                 "the chunk runs to the end before re-observing")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    axes[1].text(10.6, 2.0, "filled = executed\nhatched = decoded, discarded", ha="right", va="center", fontsize=7.5, color=INK)
    fig.suptitle("Figure 2. Action chunks over the \"Try it\" episode (BFS 7, K = 4): the same policy, two execution knobs",
                 fontsize=10.5, color=INK, y=0.99)
    fig.savefig(OUT / "fig_chunk_timeline.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_expert_mask() -> None:
    # prefix: <|vs|> + 4 image pads (a 2×2 merged grid, to keep the picture small) + <|ve|> + 3 text + <|action|>
    # + 2 eos padding (a shorter row of the batch); then K = 4 action tokens
    labels = ["<|vs|>", "img", "img", "img", "img", "<|ve|>", "go", "to", "green", "<|action|>", "pad", "pad",
              "x₁", "x₂", "x₃", "x₄"]
    kinds = [C_BND] + [C_IMG] * 4 + [C_BND] + [C_TXT] * 3 + [C_BND] + [C_PAD] * 2 + [C_ACT] * 4
    T, Kk = 12, 4
    N = T + Kk
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    ax.set_xlim(-0.5, N)
    ax.set_ylim(N, -3.9)
    ax.set_aspect("equal")
    ax.axis("off")
    for q in range(N):
        for k in range(N):
            if q < T:                                       # prefix queries: the LM's causal mask
                allowed = k <= q
                col = "#93c5fd" if allowed and k < T else "white"
            else:                                           # expert queries
                allowed = (k < T and k < 10) or k >= T    # real prefix (10 tokens of this row) + all actions
                col = ("#fca5a5" if k >= T else "#fecaca") if allowed else "white"
            if q < T and k >= T:
                col = "#f3f4f6"                             # prefix never sees actions (not even computed)
            ax.add_patch(Rectangle((k, q), 1, 1, facecolor=col, edgecolor="#e5e7eb", linewidth=0.4))
    ax.plot([T, T], [0, N], color=INK, lw=1.2)
    ax.plot([0, N], [T, T], color=INK, lw=1.2)
    ax.plot([10, 10], [T, N], color=INK, lw=0.8, ls="--")
    for i, (lab, col) in enumerate(zip(labels, kinds)):
        ax.add_patch(Rectangle((i, -1.0), 1, 0.8, facecolor=col, alpha=0.85 if col != C_PAD else 1.0, edgecolor=PAPER, lw=0.5))
        ax.text(i + 0.5, -1.3, lab, ha="center", va="bottom", fontsize=6.5, rotation=60, color=INK)
        ax.add_patch(Rectangle((-0.5, i), 0.4, 1, facecolor=col, alpha=0.85 if col != C_PAD else 1.0, edgecolor=PAPER, lw=0.5))
    ax.text(T / 2, T / 2 + 0.3, "LM: causal over the prefix\n(computed once, keys/values kept per layer)", ha="center",
            va="center", fontsize=8, color=INK)
    ax.text(5, T + Kk / 2 + 0.3, "expert → prefix keys/values\n(key_mask: real tokens only)", ha="center", va="center", fontsize=7.5, color=INK)
    ax.text(T + Kk / 2, T + Kk / 2 + 0.3, "expert ↔ expert\n(bidirectional)", ha="center", va="center", fontsize=7.5, color=INK)
    ax.text(T + Kk / 2, T / 2 + 0.3, "never:\nprefix ↛ actions", ha="center", va="center", fontsize=7.5, color=MUTED)
    ax.text(11, T + Kk + 0.5, "masked padding", ha="center", va="top", fontsize=7, color=MUTED)
    ax.text(N / 2, -3.4, "Figure 3. The action expert's attention: rows are queries, columns are keys", ha="center",
            va="bottom", fontsize=10, color=INK)
    ax.text(N + 0.2, N / 2, "queries ↓", ha="left", va="center", fontsize=8, color=INK, rotation=90)
    fig.savefig(OUT / "fig_expert_mask.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_vla_sequence()
    fig_chunk_timeline()
    fig_expert_mask()
    print("wrote", OUT / "fig_vla_sequence.png", OUT / "fig_chunk_timeline.png", OUT / "fig_expert_mask.png")
