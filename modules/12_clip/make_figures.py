"""Figures for the Module 12 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/12_clip/make_figures.py
    # → modules/12_clip/samples/fig_dual_encoder.png, fig_siglip_chunked.png, fig_retrieval_protocol.png

Figure 1 draws the two towers, the shared unit sphere and the B × B logit matrix with the
positives on the diagonal (CLIP normalises each row and each column; SigLIP treats each cell
alone). Figure 2 draws SigLIP's chunked schedule: D devices, each holding b images and b
texts, rotate the text chunks D − 1 times so that only one b × b block is ever live per
device and no all-gather happens. Figure 3 draws the two retrieval directions of the COCO
protocol: a caption ranked against every image, and an image ranked against every caption
with the best of its five captions counted.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "samples"
OUT.mkdir(exist_ok=True)

INK, MUTED, PAPER = "#1f2937", "#9ca3af", "#f8fafc"
IMG, TXT, POS, NEG = "#2563eb", "#d97706", "#15803d", "#e5e7eb"   # image tower, text tower, positives, negatives


def _box(ax, xy, w, h, text, color, fs=8.5, lw=1.2, fc="white"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02", facecolor=fc, edgecolor=color, linewidth=lw))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def _arrow(ax, a, b, color=INK, lw=1.2, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, color=color, linewidth=lw, mutation_scale=10))


def fig_dual_encoder() -> None:
    B = 8
    fig = plt.figure(figsize=(13, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.9, 1.0], wspace=0.08)
    # --- towers -----------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("two towers, never connected", fontsize=10, color=INK)
    fs = 7.5
    # image tower (top)
    _box(ax, (0.2, 6.6), 1.7, 1.6, "image\n112 × 112", IMG, fs, fc="#eff6ff")
    _arrow(ax, (1.9, 7.4), (2.4, 7.4), IMG)
    _box(ax, (2.4, 6.6), 2.4, 1.6, "ViT, 6 layers\n(B, 64, 384)", IMG, fs)
    _arrow(ax, (4.8, 7.4), (5.3, 7.4), IMG)
    _box(ax, (5.3, 6.6), 2.4, 1.6, "MAP head\nprobe → (B, 384)", IMG, fs)
    _arrow(ax, (7.7, 7.4), (8.2, 7.4), IMG)
    _box(ax, (8.2, 6.6), 1.6, 1.6, "proj\n(B, 256)", IMG, fs)
    # text tower (bottom)
    _box(ax, (0.2, 2.2), 1.7, 1.6, "caption\n≤ 48 tokens", TXT, fs, fc="#fffbeb")
    _arrow(ax, (1.9, 3.0), (2.4, 3.0), TXT)
    _box(ax, (2.4, 2.2), 2.4, 1.6, "base LM, 4 layers\ncausal, (B, T, 512)", TXT, fs)
    _arrow(ax, (4.8, 3.0), (5.3, 3.0), TXT)
    _box(ax, (5.3, 2.2), 2.4, 1.6, "EOT pool\n(B, 512)", TXT, fs)
    _arrow(ax, (7.7, 3.0), (8.2, 3.0), TXT)
    _box(ax, (8.2, 2.2), 1.6, 1.6, "proj\n(B, 256)", TXT, fs)
    ax.text(5.0, 5.0, "no cross-attention, no shared weights:\nthe towers meet only in the logit matrix",
            ha="center", va="center", fontsize=8, color=MUTED, style="italic")
    ax.text(9.0, 8.7, "L2-normalise →", ha="center", fontsize=7.5, color=INK)
    ax.text(9.0, 1.5, "L2-normalise →", ha="center", fontsize=7.5, color=INK)
    # --- shared sphere -----------------------------------------------------------------------
    ax = fig.add_subplot(gs[1])
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("one unit sphere (D = 256)", fontsize=10, color=INK)
    ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor=INK, linewidth=1.2))
    import math
    angles = [0.35, 1.3, 2.4, 3.6, 4.6, 5.5]
    for i, a in enumerate(angles):
        da = 0.18 if i % 2 else -0.14
        xi, yi = math.cos(a), math.sin(a)
        xt, yt = math.cos(a + da), math.sin(a + da)
        ax.plot([0, xi], [0, yi], color=IMG, linewidth=0.8, alpha=0.6)
        ax.plot([0, xt], [0, yt], color=TXT, linewidth=0.8, alpha=0.6)
        ax.plot(xi, yi, "o", color=IMG, markersize=6)
        ax.plot(xt, yt, "s", color=TXT, markersize=5)
    ax.plot([], [], "o", color=IMG, label="image embedding")
    ax.plot([], [], "s", color=TXT, label="text embedding")
    ax.legend(loc="lower center", fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.12), ncol=1)
    ax.text(0, 1.22, "cos θ = Iᵢ · Tⱼ", ha="center", fontsize=8.5, color=INK)
    # --- logit matrix ------------------------------------------------------------------------
    ax = fig.add_subplot(gs[2])
    ax.set_xlim(-1.2, B + 2.6)
    ax.set_ylim(B + 3.2, -1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("logits L = s · I Tᵀ  (B × B, B = 8)", fontsize=10, color=INK)
    for i in range(B):
        for j in range(B):
            fc = POS if i == j else NEG
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=fc, edgecolor="white", linewidth=1.0))
    for j in range(B):
        ax.text(j + 0.5, -0.25, f"T{j}", ha="center", va="bottom", fontsize=7.5, color=TXT)
        ax.text(-0.25, j + 0.5, f"I{j}", ha="right", va="center", fontsize=7.5, color=IMG)
    # row softmax: image 2 picks its caption
    ax.add_patch(Rectangle((0, 2), B, 1, fill=False, edgecolor=IMG, linewidth=1.8))
    ax.text(B + 0.15, 2.5, "row softmax:\nimage picks\nits caption", ha="left", va="center", fontsize=7, color=IMG)
    # column softmax: caption 5 picks its image
    ax.add_patch(Rectangle((5, 0), 1, B, fill=False, edgecolor=TXT, linewidth=1.8))
    ax.text(5.5, B + 0.2, "column softmax:\ncaption picks its image", ha="center", va="top", fontsize=7, color=TXT)
    ax.text(B / 2, B + 1.6, "diagonal = B positives, off-diagonal = B² − B negatives.\n"
            "CLIP: a softmax per row and per column.  SigLIP: a sigmoid per cell (+ bias b).",
            ha="center", va="top", fontsize=7, color=INK)
    fig.suptitle("Figure 1. Dual encoder: two towers, one embedding space, one logit matrix",
                 fontsize=11, color=INK, y=1.0)
    fig.savefig(OUT / "fig_dual_encoder.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_siglip_chunked() -> None:
    D, b = 4, 4          # devices × pairs per device; global batch B = 16
    B = D * b
    step_colors = ["#15803d", "#2563eb", "#7c3aed", "#d97706"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.25})
    # --- left: which block each device computes at each step ---------------------------------
    ax = axes[0]
    ax.set_xlim(-1.6, B + 0.4)
    ax.set_ylim(B + 1.6, -1.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("the B × B pairwise matrix, B = 16, D = 4 devices", fontsize=10, color=INK)
    for d in range(D):                      # device d owns image chunk d (rows d·b … d·b+b-1)
        for k in range(D):                  # at step k it holds text chunk (d + k) mod D
            t = (d + k) % D
            ax.add_patch(Rectangle((t * b, d * b), b, b, facecolor=step_colors[k], alpha=0.25 if k else 0.55,
                                   edgecolor="white", linewidth=1.5))
            ax.text(t * b + b / 2, d * b + b / 2, f"step {k}", ha="center", va="center", fontsize=8, color=INK)
    for i in range(B):
        if i % b == 0:
            ax.plot([0, B], [i, i], color=INK, linewidth=0.8)
            ax.plot([i, i], [0, B], color=INK, linewidth=0.8)
    ax.plot([0, B], [B, B], color=INK, linewidth=0.8)
    ax.plot([B, B], [0, B], color=INK, linewidth=0.8)
    for i in range(B):
        ax.add_patch(Rectangle((i, i), 1, 1, facecolor=POS, edgecolor="white", linewidth=0.8))
    for d in range(D):
        ax.text(-0.3, d * b + b / 2, f"device {d}\nimages I{d * b}…I{d * b + b - 1}", ha="right", va="center", fontsize=7, color=IMG)
        ax.text(d * b + b / 2, -0.3, f"texts T{d * b}…T{d * b + b - 1}", ha="center", va="bottom", fontsize=7, color=TXT)
    ax.text(B / 2, B + 0.9, "step 0: own texts (positives on the diagonal)\nsteps 1–3: a neighbour's texts, all negatives",
            ha="center", va="center", fontsize=7.5, color=INK)
    # --- right: the schedule as a timeline -----------------------------------------------------
    ax = axes[1]
    ax.set_xlim(-0.5, D + 2.6)
    ax.set_ylim(D + 0.9, -1.2)
    ax.axis("off")
    ax.set_title("per device: D − 1 collective permutes, one b × b block live", fontsize=10, color=INK)
    for k in range(D):
        ax.text(k + 0.5, -0.55, f"step {k}", ha="center", fontsize=8.5, color=step_colors[k], fontweight="bold")
    for d in range(D):
        ax.text(-0.1, d + 0.5, f"device {d}", ha="right", va="center", fontsize=8, color=INK)
        for k in range(D):
            t = (d + k) % D
            ax.add_patch(FancyBboxPatch((k + 0.08, d + 0.12), 0.84, 0.76, boxstyle="round,pad=0.01",
                                        facecolor=step_colors[k], alpha=0.25 if k else 0.55, edgecolor=INK, linewidth=0.6))
            ax.text(k + 0.5, d + 0.5, f"I{d}·T{t}ᵀ\n(b × b)", ha="center", va="center", fontsize=7.5, color=INK)
        for k in range(D - 1):
            _arrow(ax, (k + 0.95, d + 0.5), (k + 1.05, d + 0.5), INK, lw=0.8)
    # text chunk movement between steps
    for k in range(D - 1):
        ax.annotate("", xy=(k + 1.1, D + 0.35), xytext=(k + 0.9, D + 0.35),
                    arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.2))
    ax.text(D / 2, D + 0.7, "between steps every device passes its b text embeddings\n(b × D_emb numbers) to its neighbour",
            ha="center", va="center", fontsize=7.5, color=TXT)
    ax.text(D + 0.35, 0.5, "memory: b² logits per device\n(never B²)", ha="left", va="center", fontsize=7.5, color=INK)
    ax.text(D + 0.35, 1.5, "traffic: (D − 1) · b · D_emb\nnumbers per device per step\n(texts only; images stay put)",
            ha="left", va="center", fontsize=7.5, color=INK)
    ax.text(D + 0.35, 2.5, "loss: sum of all D² block sums,\none cross-device reduction",
            ha="left", va="center", fontsize=7.5, color=INK)
    ax.text(D + 0.35, 3.5, "CLIP instead: all-gather both\ntowers' B × D_emb embeddings,\nthen a b × B block per device\nwith a softmax over B",
            ha="left", va="center", fontsize=7.5, color=MUTED)
    fig.suptitle("Figure 2. SigLIP's chunked loss: because every pair is its own term, the matrix is never assembled",
                 fontsize=11, color=INK, y=1.0)
    fig.savefig(OUT / "fig_siglip_chunked.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_retrieval_protocol() -> None:
    import numpy as np
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6), gridspec_kw={"wspace": 0.3})
    # --- text → image -------------------------------------------------------------------------
    ax = axes[0]
    N = 20
    sims = np.sort(rng.uniform(0.05, 0.42, N))[::-1]
    own = 3                                  # own image is the 4th best → rank 3, a miss at R@1, a hit at R@5
    colors = [NEG] * N
    colors[own] = IMG
    ax.bar(range(N), sims, color=colors, edgecolor="white")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("text → image: one caption against all N images", fontsize=10, color=INK)
    ax.text(own + 0.6, sims[own] + 0.01, "its own image", ha="left", va="bottom", fontsize=8, color=IMG)
    ax.annotate("", xy=(-0.4, 0.46), xytext=(own - 0.6, 0.46), arrowprops=dict(arrowstyle="<->", color=INK, lw=1))
    ax.text((own - 1) / 2, 0.47, "3 images score higher → rank 3", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_ylim(0, 0.56)
    ax.set_xlabel("images sorted by cosine to the caption   (hit at R@5 and R@10, miss at R@1; chance R@1 = 1/N)", fontsize=8, color=INK)
    # --- image → text -------------------------------------------------------------------------
    ax = axes[1]
    M = 24
    sims = np.sort(rng.uniform(0.05, 0.5, M))[::-1]
    owns = [0, 4, 9, 15, 21]                 # the image's five captions; best is at rank 0
    colors = [NEG] * M
    for o in owns:
        colors[o] = TXT
    ax.bar(range(M), sims, color=colors, edgecolor="white")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("image → text: one image against all M captions", fontsize=10, color=INK)
    for o in owns:
        ax.text(o, sims[o] + 0.01, "own", ha="center", va="bottom", fontsize=7, color=TXT)
    ax.text(7.5, 0.58, "best own caption at rank 0 → a hit at R@1;\nthe other four are ignored (best-of-5 protocol)",
            ha="left", va="top", fontsize=8, color=INK)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("captions sorted by cosine to the image   (5 captions per COCO image; chance R@1 ≈ 5/M)", fontsize=8, color=INK)
    fig.suptitle("Figure 3. The two retrieval directions of the COCO protocol, as retrieval_ranks computes them",
                 fontsize=11, color=INK, y=1.03)
    fig.savefig(OUT / "fig_retrieval_protocol.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_dual_encoder()
    fig_siglip_chunked()
    fig_retrieval_protocol()
    print(f"wrote {OUT / 'fig_dual_encoder.png'}, {OUT / 'fig_siglip_chunked.png'}, {OUT / 'fig_retrieval_protocol.png'}")
