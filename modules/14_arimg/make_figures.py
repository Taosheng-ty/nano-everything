"""Figures for the Module 14 handout (no GPU, no checkpoints; pure matplotlib + numpy).

    python modules/14_arimg/make_figures.py
    # → modules/14_arimg/samples/fig_tokens.png, fig_mask.png, fig_pathways.png

Figure 1 draws the generation sequence: a 64x64 picture, its 16x16 grid of VQ codes (one code per
4x4x3 patch), and the raster-order token sequence with the caption prefix, the ``<|gen_start|>``
token, the loss positions and the M-RoPE (t, h, w) ids. Figure 2 draws the generation attention
mask for a short sequence with padded caption slots and the single-query row of a cached decode
step. Figure 3 draws the two visual pathways of the unified model around the shared LM. Every shape
is the module's (f = 4, g = 16, K = 1024, L = 32, d_model = 512); the picture is synthetic.
"""
from __future__ import annotations

import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "samples"
OUT.mkdir(exist_ok=True)

INK, MUTED, PAPER = "#1f2937", "#9ca3af", "#f8fafc"
BLUE, RED, GREEN, AMBER, GREY = "#2563eb", "#dc2626", "#16a34a", "#d97706", "#e5e7eb"
F, G, K, L = 4, 16, 1024, 32           # downsample factor, grid, codebook, caption length


def synthetic_image(size: int = 64) -> np.ndarray:
    """A 'red bus on a city street': sky gradient, grey road, red box with dark wheels."""
    y, x = np.mgrid[0:size, 0:size] / size
    img = np.zeros((size, size, 3))
    sky = np.stack([0.45 + 0.3 * y, 0.65 + 0.2 * y, 0.95 - 0.1 * y], -1)
    road = np.stack([0.42 + 0.05 * y, 0.42 + 0.05 * y, 0.45 + 0.05 * y], -1)
    img = np.where((y < 0.62)[..., None], sky, road)
    bus = (x > 0.18) & (x < 0.82) & (y > 0.33) & (y < 0.66)
    img[bus] = (0.82, 0.12, 0.12)
    win = (x > 0.24) & (x < 0.76) & (y > 0.38) & (y < 0.47)
    img[win] = (0.80, 0.88, 0.95)
    wheel = (((x - 0.3) ** 2 + (y - 0.68) ** 2) < 0.004) | (((x - 0.7) ** 2 + (y - 0.68) ** 2) < 0.004)
    img[wheel] = (0.08, 0.08, 0.08)
    return img


def fake_codes(img: np.ndarray) -> np.ndarray:
    """Deterministic 'codes' for the figure: one id per 4x4 patch, from the patch's mean colour
    (the real tokenizer's ids are arbitrary; these just show that similar patches share ids)."""
    g = img.shape[0] // F
    patches = img.reshape(g, F, g, F, 3).mean((1, 3))
    q = (patches * 5).round().astype(int)
    return (q[..., 0] * 37 + q[..., 1] * 101 + q[..., 2] * 211 + 7) % K


def fig_tokens() -> None:
    img = synthetic_image()
    codes = fake_codes(img)
    fig = plt.figure(figsize=(13, 5.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[3.2, 1.6], width_ratios=[1, 1, 1.3], hspace=0.35, wspace=0.25)
    # (a) the picture with the 4x4 patch grid
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(img, interpolation="nearest")
    for i in range(0, 65, F):
        ax.axhline(i - 0.5, color="white", lw=0.3, alpha=0.6)
        ax.axvline(i - 0.5, color="white", lw=0.3, alpha=0.6)
    ax.add_patch(Rectangle((-0.5, -0.5), F, F, fill=False, edgecolor=AMBER, lw=2))
    ax.set_title("(a) 64x64x3 pixels, 12,288 bytes\n(one 4x4x3 patch = 48 numbers)", fontsize=9.5, color=INK)
    ax.axis("off")
    # (b) the code grid
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(img, interpolation="nearest", extent=(-0.5, G - 0.5, G - 0.5, -0.5), alpha=0.35)
    for r in range(G):
        for c in range(G):
            ax.text(c, r, str(codes[r, c]), ha="center", va="center", fontsize=4.6, color=INK)
    for i in range(G + 1):
        ax.axhline(i - 0.5, color=MUTED, lw=0.4)
        ax.axvline(i - 0.5, color=MUTED, lw=0.4)
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fill=False, edgecolor=AMBER, lw=2))
    ax.add_patch(Rectangle((-0.5, -0.5), G, 1, fill=False, edgecolor=RED, lw=1.6))
    ax.annotate("", xy=(G + 0.9, 1.0), xytext=(G + 0.9, -0.3), arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))
    ax.text(G + 1.7, 0.35, "row 0 = tokens 1–16,\nthen row 1, …\n(raster order)", fontsize=6.8, color=RED, va="center")
    ax.set_xlim(-0.6, G + 5.5)
    ax.set_ylim(G - 0.4, -0.6)
    ax.set_title("(b) 16x16 codes in [0, 1024): 256 x 10 bits = 320 bytes\n(f = 4; compression 38x against the pixels)",
                 fontsize=9.5, color=INK)
    ax.axis("off")
    # (c) one 4x4x3 patch → an 8-d unit vector → nearest of K unit codes
    ax = fig.add_subplot(gs[0, 2])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.3, 6.6), 2.2, 2.6, boxstyle="round,pad=0.1", facecolor=GREY, edgecolor=INK))
    ax.text(1.4, 7.9, "patch\n4x4x3", ha="center", va="center", fontsize=8.5, color=INK)
    ax.add_patch(FancyBboxPatch((3.6, 6.6), 2.8, 2.6, boxstyle="round,pad=0.1", facecolor="#dbeafe", edgecolor=BLUE))
    ax.text(5.0, 7.9, "conv encoder\n(stride-2 x2)", ha="center", va="center", fontsize=8.5, color=INK)
    ax.add_patch(FancyBboxPatch((7.4, 6.6), 2.3, 2.6, boxstyle="round,pad=0.1", facecolor="#dbeafe", edgecolor=BLUE))
    ax.text(8.55, 7.9, "z ∈ R⁸\n‖z_n‖ = 1", ha="center", va="center", fontsize=8.5, color=INK)
    for x0, x1 in ((2.6, 3.5), (6.5, 7.3)):
        ax.annotate("", xy=(x1, 7.9), xytext=(x0, 7.9), arrowprops=dict(arrowstyle="->", color=INK))
    ax.annotate("", xy=(8.55, 4.9), xytext=(8.55, 6.5), arrowprops=dict(arrowstyle="->", color=INK))
    ax.text(8.75, 5.7, "argmax_k  z_n · e_k", fontsize=8, color=INK, va="center")
    ax.add_patch(FancyBboxPatch((4.0, 2.2), 5.7, 2.6, boxstyle="round,pad=0.1", facecolor="#fee2e2", edgecolor=RED))
    ax.text(6.85, 3.5, "codebook E: 1024 unit vectors in R⁸\n(EMA-updated buffer, 8 KB)", ha="center", va="center",
            fontsize=8.5, color=INK)
    ax.annotate("", xy=(2.0, 3.5), xytext=(3.9, 3.5), arrowprops=dict(arrowstyle="->", color=INK))
    ax.add_patch(FancyBboxPatch((0.3, 2.2), 1.7, 2.6, boxstyle="round,pad=0.1", facecolor=GREY, edgecolor=INK))
    ax.text(1.15, 3.5, f"code\n{codes[0, 0]}", ha="center", va="center", fontsize=9, color=INK)
    ax.text(5.0, 0.9, "decoder: code → e_k (8 numbers) → conv decoder → 4x4x3 patch", ha="center", fontsize=8, color=MUTED)
    ax.set_title("(c) one token: 48 numbers → 10 bits", fontsize=9.5, color=INK)
    # (d) the sequence
    ax = fig.add_subplot(gs[1, :])
    ax.set_xlim(0, 100)
    ax.set_ylim(-2.2, 3.2)
    ax.axis("off")
    boxes = [("c₁", GREY), ("c₂", GREY), ("…", GREY), ("c₇", GREY), ("pad", "white"), ("…", "white"), ("pad", "white"),
             ("⟨gen_start⟩", AMBER), ("x₁", "#bbf7d0"), ("x₂", "#bbf7d0"), ("…", "#bbf7d0"), ("x₁₆", "#bbf7d0"),
             ("x₁₇", "#bbf7d0"), ("…", "#bbf7d0"), ("x₂₅₆", "#bbf7d0")]
    widths = [4.6, 4.6, 3.0, 4.6, 4.2, 3.0, 4.6, 9.0, 5.6, 5.6, 3.0, 5.6, 5.6, 3.0, 5.8]
    x = 1.0
    xs = []
    for (label, color), w in zip(boxes, widths):
        ax.add_patch(FancyBboxPatch((x, 0.6), w - 0.5, 1.6, boxstyle="round,pad=0.05", facecolor=color,
                                    edgecolor=INK if label != "pad" else MUTED, lw=0.8,
                                    linestyle="-" if label != "pad" else "--"))
        ax.text(x + (w - 0.5) / 2, 1.4, label, ha="center", va="center", fontsize=8, color=INK if label != "pad" else MUTED)
        xs.append(x + (w - 0.5) / 2)
        x += w
    # M-RoPE ids under a few tokens
    ids = {0: "(0,0,0)", 1: "(1,1,1)", 3: "(6,6,6)", 4: "(7,7,7)", 6: "(31,31,31)", 7: "(32,32,32)", 8: "(33,33,33)",
           9: "(33,33,34)", 11: "(33,33,48)", 12: "(33,34,33)", 14: "(33,48,48)"}
    for i, s in ids.items():
        ax.text(xs[i], 0.1, s, ha="center", va="top", fontsize=5.8, color=BLUE)
    ax.text(0.5, -0.9, "M-RoPE (t, h, w): text tokens get equal streams (= the base model's 1-D RoPE); code at raster index k gets "
            "(L+1, L+1 + k // 16, L+1 + k % 16), L = 32", fontsize=7.5, color=BLUE, va="top")
    # loss arrows: state at <gen_start> predicts x1, state at x_k predicts x_{k+1}
    for i in (7, 8, 9, 11, 12):
        if i + 1 < len(xs) and boxes[i + 1][0] != "…":
            ax.add_patch(FancyArrowPatch((xs[i], 2.3), (xs[i + 1], 2.3), connectionstyle="arc3,rad=-0.5",
                                         arrowstyle="->", color=GREEN, lw=1.0, mutation_scale=8))
    ax.text(xs[7], 3.1, "loss: the state at each green arrow's tail predicts the code at its head (cross-entropy over 1024 codes); "
            "caption and padding get no loss", fontsize=7.5, color=GREEN, va="center", ha="left")
    ax.text(xs[5], 2.45, "key-masked", fontsize=6.5, color=MUTED, ha="center")
    ax.set_title("(d) the generation sequence: 32 caption slots, one start token, 256 codes (T = 289)", fontsize=9.5,
                 color=INK, loc="left")
    fig.suptitle("Figure 1. From pixels to a token sequence: VQ codes in raster order behind a caption prefix",
                 fontsize=11, color=INK, y=0.99)
    fig.savefig(OUT / "fig_tokens.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _box(ax, x, y, w, h, text, face, edge, fs=8.5, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=face, edgecolor=edge, lw=1.2, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def _arrow(ax, x0, y0, x1, y1, color=INK, text=None, dy=0.25):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=color, lw=1.3))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=7.2, color=color)


def fig_pathways() -> None:
    fig, ax = plt.subplots(figsize=(14, 6.4))
    ax.set_xlim(0, 29.6)
    ax.set_ylim(-0.2, 12.6)
    ax.axis("off")
    FROZEN, TRAIN, NEW = "#e5e7eb", "#dbeafe", "#fee2e2"
    C0, C1, C2, LM0, LM1, C4, C5, C6 = 0.3, 3.7, 7.5, 11.3, 17.7, 18.3, 22.1, 25.9   # column x positions
    W = 3.2                                                                           # box width
    # shared LM in the middle
    _box(ax, LM0, 0.5, LM1 - LM0, 10.1, "", TRAIN, BLUE)
    cx = (LM0 + LM1) / 2
    ax.text(cx, 9.9, "shared LM: the base Transformer\n4 blocks, d 512, 16 heads, SwiGLU 1344\n22.7M params, text-pretrained, trainable",
            ha="center", va="center", fontsize=8.2, color=INK)
    ax.text(cx, 7.9, "M-RoPE on the LM's rotary tables:\n(t, h, w) ids, 2-D on image blocks", ha="center", va="center",
            fontsize=7.8, color=BLUE)
    ax.text(cx, 6.1, "mask = causal ∧ key-not-pad (+ diagonal)\nKV cache at inference", ha="center", va="center",
            fontsize=7.8, color=BLUE)
    ax.text(cx, 4.2, "vocabulary = 10,000 BPE + 6 specials\n⟨gen_start⟩ ⟨pad⟩ ⟨no_text⟩\n⟨und_start⟩ ⟨und_pad⟩ ⟨und_end⟩",
            ha="center", va="center", fontsize=7.8, color=INK)
    ax.text(cx, 1.6, "loss = CE(image codes) + CE(caption tokens)\n128 gen + 64 und sequences per step", ha="center",
            va="center", fontsize=7.8, color=INK)
    # ---- generation pathway (top) ----
    ax.text(C0, 11.6, "GENERATION  (image out)", fontsize=10, color=RED, weight="bold")
    _box(ax, C0, 9.3, 2.8, 1.4, "caption\n(≤ 32 BPE ids)", FROZEN, INK)
    _box(ax, C1, 9.3, W, 1.4, "token_embeddings\n(text table)", TRAIN, BLUE)
    _arrow(ax, C0 + 2.8, 10.0, C1, 10.0)
    _arrow(ax, C1 + W, 10.0, LM0, 10.0)
    ax.text((C1 + W + LM0) / 2, 10.15, "[caption ; ⟨gen_start⟩ ; codes]", ha="center", va="bottom", fontsize=6.5, color=INK)
    _box(ax, C0, 7.0, 2.8, 1.4, "image 64x64\n(training only)", FROZEN, INK)
    _box(ax, C1, 7.0, W, 1.4, "VQ encoder + codebook\nf = 4, K = 1024, frozen", FROZEN, INK, ls="--")
    _arrow(ax, C0 + 2.8, 7.7, C1, 7.7)
    _box(ax, C2, 7.0, W, 1.4, "gen_embed, new\n256 codes → 256 x 512", NEW, RED)
    _arrow(ax, C1 + W, 7.7, C2, 7.7)
    _arrow(ax, C2 + W, 7.7, LM0, 7.7)
    _box(ax, C4, 9.3, W, 1.4, "gen_head\n512 → 1024, new", NEW, RED)
    _arrow(ax, LM1, 10.0, C4, 10.0)
    _box(ax, C5, 9.3, W, 1.4, "next code\n(CFG, top-k / top-p)", FROZEN, INK)
    _arrow(ax, C4 + W, 10.0, C5, 10.0)
    _box(ax, C6, 9.3, W, 1.4, "VQ decoder, frozen\n256 codes → 64x64", FROZEN, INK, ls="--")
    _arrow(ax, C5 + W, 10.0, C6, 10.0)
    ax.add_patch(FancyArrowPatch((C5 + W / 2, 10.75), (C2 + W / 2, 8.45), connectionstyle="arc3,rad=0.28",
                                 arrowstyle="->", color=RED, lw=1.0, linestyle="--", mutation_scale=10))
    ax.text(15.5, 12.1, "sampled code fed back as the next input (KV-cached, 256 steps)", fontsize=7.4, color=RED, ha="center")
    # ---- understanding pathway (bottom) ----
    ax.text(C0, 5.4, "UNDERSTANDING  (text out)", fontsize=10, color=GREEN, weight="bold")
    _box(ax, C0, 3.2, 2.8, 1.4, "image 64x64\n↑ bicubic to 224", FROZEN, INK)
    _box(ax, C1, 3.2, W, 1.4, "ViT (Module 2)\n6 layers, d 384, frozen", FROZEN, INK, ls="--")
    _arrow(ax, C0 + 2.8, 3.9, C1, 3.9)
    _box(ax, C2, 3.2, W, 1.4, "PatchMerger 2x2, new\n256 x 384 → 64 x 512", NEW, RED)
    _arrow(ax, C1 + W, 3.9, C2, 3.9)
    _arrow(ax, C2 + W, 3.9, LM0, 3.9)
    _box(ax, C0, 0.6, 2.8, 1.4, "caption so far\n(teacher-forced)", FROZEN, INK)
    _box(ax, C1, 0.6, W, 1.4, "token_embeddings\n(text table)", TRAIN, BLUE)
    _arrow(ax, C0 + 2.8, 1.3, C1, 1.3)
    _arrow(ax, C1 + W, 1.3, LM0, 1.3)
    ax.text((C1 + W + LM0) / 2, 1.45, "[⟨und_start⟩ ; 64 img ;\n⟨und_end⟩ ; caption]", ha="center", va="bottom",
            fontsize=6.5, color=INK)
    _box(ax, C4, 3.2, W, 1.4, "lm_head\n512 → 10,006, base", TRAIN, BLUE)
    _arrow(ax, LM1, 3.9, C4, 3.9)
    _box(ax, C5, 3.2, W + 0.6, 1.4, "next caption token\n(greedy, KV-cached)", FROZEN, INK)
    _arrow(ax, C4 + W, 3.9, C5, 3.9)
    # legend
    for i, (lab, face, edge, ls) in enumerate((("frozen encoder / data", FROZEN, INK, "--"), ("base LM weights, trained", TRAIN, BLUE, "-"),
                                                ("new in this module, trained", NEW, RED, "-"))):
        x0 = C4 + i * 3.9
        ax.add_patch(FancyBboxPatch((x0, 0.9), 0.6, 0.45, boxstyle="round,pad=0.05", facecolor=face, edgecolor=edge, linestyle=ls))
        ax.text(x0 + 0.8, 1.12, lab, fontsize=6.8, va="center", color=INK)
    fig.suptitle("Figure 3. Janus at 64 pixels: one LM, a pixel codebook on the way out, a semantic encoder on the way in",
                 fontsize=11, color=INK, y=0.97)
    fig.savefig(OUT / "fig_pathways.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def gen_mask(key_mask: np.ndarray, n_query: int | None = None) -> np.ndarray:
    """The handout's eq. 10 in numpy: causal AND key-not-pad, diagonal always allowed."""
    Tk = key_mask.shape[0]
    Tq = Tk if n_query is None else n_query
    q = np.arange(Tq)[:, None] + (Tk - Tq)
    k = np.arange(Tk)[None, :]
    return (k <= q) & (key_mask[None, :] | (k == q))


def fig_mask() -> None:
    Lc, n_real, n_codes = 6, 3, 4
    labels = [f"c{i + 1}" for i in range(n_real)] + ["pad"] * (Lc - n_real) + ["start"] + [f"x{i + 1}" for i in range(n_codes)]
    key = np.array([True] * n_real + [False] * (Lc - n_real) + [True] * (1 + n_codes))
    T = len(labels)
    m = gen_mask(key)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw={"width_ratios": [T, T], "wspace": 0.35})
    for ax, rows, title in ((axes[0], range(T), f"(a) training forward: T_q = T_k = {T}"),
                            (axes[1], range(T), f"(b) a cached decode step: one query (x{n_codes}) over {T} keys")):
        ax.set_xlim(-0.2, T)
        ax.set_ylim(T + 3.4, -0.3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        for t in range(T):
            for j in range(T):
                if ax is axes[1] and t != T - 1:
                    color, alpha = "white", 1.0
                elif m[t, j]:
                    color = "#bbf7d0" if key[j] else AMBER
                    alpha = 1.0
                else:
                    color, alpha = "white", 1.0
                ax.add_patch(Rectangle((j, t), 1, 1, facecolor=color, alpha=alpha, edgecolor=GREY, linewidth=0.5))
                if not key[j] and ax is axes[0]:
                    ax.add_patch(Rectangle((j, t), 1, 1, facecolor="none", edgecolor=MUTED, hatch="///", linewidth=0.0))
        for j, lab in enumerate(labels):
            ax.text(j + 0.5, T + 0.15, lab, ha="center", va="top", fontsize=7.5, color=MUTED if lab == "pad" else INK, rotation=90)
            if ax is axes[0] or j == T - 1:
                ax.text(-0.15, j + 0.5, lab, ha="right", va="center", fontsize=7.5, color=MUTED if lab == "pad" else INK)
        ax.plot([0, T, T, 0, 0], [0, 0, T, T, 0], color=INK, lw=1.0)
        if ax is axes[1]:
            ax.add_patch(Rectangle((0, T - 1), T, 1, fill=False, edgecolor=RED, lw=1.5))
            ax.text(T / 2, T + 2.2, f"attention_mask(key_mask, n_query=1) → (1, 1, 1, {T})\nthe single query is the last position",
                    ha="center", va="top", fontsize=7.5, color=RED)
    axes[0].text(T / 2, T + 2.2, "green: allowed; hatched columns: padded caption keys; amber: the diagonal exception\n"
                 "(a padding query still attends to itself, so its softmax row is finite)", ha="center", va="top", fontsize=7.5, color=INK)
    fig.suptitle("Figure 2. The generation mask: causal AND key-not-padding, diagonal always on (eq. 10)", fontsize=11,
                 color=INK, y=0.99)
    fig.savefig(OUT / "fig_mask.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_tokens()
    fig_pathways()
    fig_mask()
    print("wrote", OUT / "fig_tokens.png", OUT / "fig_pathways.png", OUT / "fig_mask.png")
