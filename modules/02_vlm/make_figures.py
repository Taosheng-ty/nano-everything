"""Figures for the Module 2 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/02_vlm/make_figures.py   # → modules/02_vlm/samples/fig_pipeline.png, fig_merge_rope2d.png, fig_mrope.png

Figure 1 draws the data flow of one 224×224 image through the module with every tensor shape:
patchify → ViT (2-D RoPE, bidirectional) → 2×2 patch merger → 64 ``<|image_pad|>`` slots in the
LM's token sequence. Figure 2 draws the two grids a VLM has to keep apart (the 4×6 patch grid in
raster order, the 2×3 merged grid ``merge_groups`` produces) and the 2-D RoPE pair allocation.
Figure 3 draws the M-RoPE position ids of the test sequence (``<|vision_start|>``, a 2×3 image,
``<|vision_end|>``, two text tokens) and the section split of the rotary pairs.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "samples"
OUT.mkdir(exist_ok=True)

INK, MUTED, ACCENT, ACCENT2, ACCENT3, PAPER = "#1f2937", "#9ca3af", "#2563eb", "#dc2626", "#059669", "#f8fafc"
P, MERGE, D_VIT, D_MODEL = 14, 2, 384, 512  # the module's shapes (README §7)


def _box(ax, x, y, w, h, title, sub="", color=ACCENT, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=PAPER, edgecolor=color, linewidth=1.4))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=fs, color=INK, fontweight="bold")
    if sub:
        ax.text(x + w / 2, y + 0.12, sub, ha="center", va="bottom", fontsize=7.2, color=INK, linespacing=1.35)


def _arrow(ax, x0, y0, x1, y1, label="", color=INK, above=True):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="->", mutation_scale=12, color=color, linewidth=1.2))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + (0.1 if above else -0.1), label, ha="center",
                va="bottom" if above else "top", fontsize=7, color=color)


def fig_pipeline() -> None:
    """Figure 1: image → patches → ViT → merger → LM token sequence, with shapes."""
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.0)
    ax.axis("off")
    y, h = 2.4, 1.5
    # image
    ax.add_patch(Rectangle((0.3, y), 1.5, h, facecolor="#e5e7eb", edgecolor=INK, linewidth=1.2))
    for i in range(1, 4):
        ax.plot([0.3 + i * 1.5 / 4] * 2, [y, y + h], color="white", linewidth=0.8)
        ax.plot([0.3, 1.8], [y + i * h / 4] * 2, color="white", linewidth=0.8)
    ax.text(1.05, y + h + 0.1, "image 224 × 224 × 3", ha="center", va="bottom", fontsize=8.5, color=INK, fontweight="bold")
    ax.text(1.05, y - 0.12, "smart_resize → multiple of 28\n(16 × 16 patches of 14 px)", ha="center", va="top", fontsize=7.2, color=INK)
    _arrow(ax, 1.85, y + h / 2, 2.55, y + h / 2, "patchify", above=True)
    # patches
    _box(ax, 2.6, y, 1.9, h, "patches", "(256, 588)\n588 = 3 · 14 · 14\nraster order,\ngrid (16, 16)")
    _arrow(ax, 4.55, y + h / 2, 5.25, y + h / 2, "patch_embed", above=True)
    # ViT
    _box(ax, 5.3, y, 2.3, h, "VisionTransformer", "(256, 384)\n6 blocks, 6 heads\n2-D RoPE on q, k\nbidirectional (no mask)", color=ACCENT3)
    _arrow(ax, 7.65, y + h / 2, 8.35, y + h / 2, "final + taps", above=True)
    # merger
    _box(ax, 8.4, y, 2.3, h, "PatchMerger", "RMSNorm(384) per patch\n2 × 2 concat → (64, 1536)\nLinear · SiLU · Linear\n→ (64, 512)", color=ACCENT2)
    _arrow(ax, 10.75, y + h / 2, 11.45, y + h / 2, "scatter", above=True)
    _box(ax, 11.5, y, 1.3, h, "64 LM\nembeddings", "(64, 512)\n= d_model", color=ACCENT2, fs=8)
    # the LM sequence
    ys, hs = 0.35, 0.62
    seq = [("<|vision_start|>", MUTED, 1.55), ("<|image_pad|> × 64", ACCENT2, 4.2), ("<|vision_end|>", MUTED, 1.45),
           ("A  man  riding  a  wave  …", ACCENT, 3.4), ("<|endoftext|>", MUTED, 1.35)]
    x = 0.3
    for text, color, w in seq:
        ax.add_patch(Rectangle((x, ys), w, hs, facecolor=color, alpha=0.28 if color != MUTED else 0.35, edgecolor=INK, linewidth=1.0))
        ax.text(x + w / 2, ys + hs / 2, text, ha="center", va="center", fontsize=8, color=INK, family="monospace")
        x += w + 0.08
    ax.annotate("", xy=(0.3 + 1.63 + 3.9, ys + hs + 0.02), xytext=(12.15, y - 0.04),
                arrowprops=dict(arrowstyle="->", color=ACCENT2, lw=1.4, connectionstyle="angle3,angleA=-90,angleB=0"))
    ax.text(8.6, 1.55, "scatter_image_embeds: the 64 rows\noverwrite the 64 <|image_pad|> embeddings", ha="center", va="center",
            fontsize=7.2, color=ACCENT2)
    ax.text(0.3, ys - 0.08, "LM input (B, T = 1 + 64 + 1 + caption + 1); loss on the caption and eos only (labels = IGNORE_INDEX elsewhere); "
            "M-RoPE ids: text (c, c, c), image (c, c + row, c + col), then c + max(8, 8)", ha="left", va="top", fontsize=7.2, color=INK)
    ax.text(0.3, 4.95, "Figure 1. One image through the module: 224 × 224 pixels → 256 patches → 256 ViT features → 64 merged tokens → "
            "64 slots in the LM sequence.\nShapes are per image (batch axis dropped); the LM is the base TransformerLM with d_model = 512.",
            ha="left", va="top", fontsize=9, color=INK)
    fig.savefig(OUT / "fig_pipeline.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_merge_rope2d() -> None:
    """Figure 2: the patch grid vs the merged grid (merge_groups), and the 2-D RoPE pair split."""
    gh, gw = 4, 6
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.3, 0.95, 1.3], "wspace": 0.3})
    # left: 4×6 patch grid in raster order, 2×2 cells shaded
    ax = axes[0]
    ax.set_xlim(0, gw)
    ax.set_ylim(gh, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    cell_colors = ["#dbeafe", "#fee2e2", "#dcfce7", "#fef9c3", "#ede9fe", "#ffedd5"]
    for r in range(gh):
        for c in range(gw):
            cell = (r // MERGE) * (gw // MERGE) + c // MERGE
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=cell_colors[cell], edgecolor="white", linewidth=1.0))
            ax.text(c + 0.5, r + 0.5, str(r * gw + c), ha="center", va="center", fontsize=9, color=INK)
    for r in range(0, gh + 1, MERGE):
        ax.plot([0, gw], [r, r], color=INK, linewidth=1.6)
    for c in range(0, gw + 1, MERGE):
        ax.plot([c, c], [0, gh], color=INK, linewidth=1.6)
    ax.set_title("patch grid (gh, gw) = (4, 6): raster index i = row · gw + col", fontsize=9, color=INK)
    ax.text(gw / 2, gh + 0.35, "2-D RoPE position of patch i: (i // 6, i % 6)", ha="center", va="top", fontsize=8, color=INK)
    # middle: merged 2×3 grid
    ax = axes[1]
    mh, mw = gh // MERGE, gw // MERGE
    ax.set_xlim(0, mw)
    ax.set_ylim(mh, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for r in range(mh):
        for c in range(mw):
            j = r * mw + c
            ids = [(MERGE * r + dr) * gw + (MERGE * c + dc) for dr in range(MERGE) for dc in range(MERGE)]
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=cell_colors[j], edgecolor=INK, linewidth=1.4))
            ax.text(c + 0.5, r + 0.72, f"token {j}", ha="center", va="center", fontsize=8.5, color=INK, fontweight="bold")
            ax.text(c + 0.5, r + 0.33, f"{ids[0]:>2} {ids[1]:>2}\n{ids[2]:>2} {ids[3]:>2}", ha="center", va="center", fontsize=7,
                    color=INK, family="monospace", linespacing=1.1)
    ax.set_title("merged grid (2, 3): 6 LM tokens", fontsize=9, color=INK)
    ax.text(mw / 2, mh + 0.25, "row j = concat of its 4 patches\n(row-major inside the cell) → 4 · d_vit\nM-RoPE (h, w) of token j: (j // 3, j % 3)",
            ha="center", va="top", fontsize=8, color=INK)
    # right: 2-D RoPE pair allocation for d_head = 64 (the module's ViT: 384 / 6)
    ax = axes[2]
    d_head = D_VIT // 6
    pairs = d_head // 2
    ax.set_xlim(-0.5, pairs + 0.5)
    ax.set_ylim(-0.2, 3.3)
    ax.axis("off")
    for k in range(pairs):
        color = ACCENT if k < pairs // 2 else ACCENT2
        ax.add_patch(Rectangle((k, 1.2), 1, 0.8, facecolor=color, alpha=0.3 + 0.6 * (1 - (k % (pairs // 2)) / (pairs // 2)),
                               edgecolor="white", linewidth=0.6))
    ax.text(pairs / 4 - 0.5, 2.1, f"pairs 0 … {pairs // 2 - 1}\nrow · θ^(−2k/{pairs})", ha="center", va="bottom", fontsize=7.6, color=ACCENT)
    ax.text(3 * pairs / 4 + 0.5, 2.1, f"pairs {pairs // 2} … {pairs - 1}\ncol · θ^(−2(k−{pairs // 2})/{pairs})", ha="center", va="bottom",
            fontsize=7.6, color=ACCENT2)
    ax.set_title("2-D RoPE: which pairs rotate by what", fontsize=9, color=INK, y=0.88)
    ax.plot([pairs / 2, pairs / 2], [1.1, 2.1], color=INK, linewidth=1.4)
    ax.text(pairs / 2, 1.0, f"d_head = {d_head} → {pairs} interleaved pairs (x[2k], x[2k+1])\nshading = frequency, high → low",
            ha="center", va="top", fontsize=7.5, color=INK)
    ax.text(pairs / 2, 0.3, "⟨R(θp_q) q, R(θp_k) k⟩ = ⟨q, R(θ(p_k − p_q)) k⟩\nscores depend on (Δrow, Δcol) only",
            ha="center", va="top", fontsize=7.5, color=INK)
    fig.suptitle("Figure 2. The two grids and the 2-D rotary split. Left: 24 patches in raster order, 2 × 2 cells outlined. "
                 "Middle: the 6 merged tokens the LM sees, each the\nconcatenation of one cell. Right: half of the rotary pairs carry "
                 "the row angle, half the column angle, so the attention score is a function of the offset.",
                 fontsize=9, color=INK, y=1.04)
    fig.savefig(OUT / "fig_merge_rope2d.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_mrope() -> None:
    """Figure 3: M-RoPE ids of <vs> + 2×3 image + <ve> + 2 text tokens, and the section split."""
    mh, mw = 2, 3
    tokens = ["<vs>"] + [f"img{i}" for i in range(mh * mw)] + ["<ve>", "the", "cat"]
    T = len(tokens)
    t_ids, h_ids, w_ids = [], [], []
    c = 0
    for tok in tokens:
        if tok.startswith("img"):
            i = int(tok[3:])
            t_ids.append(c)
            h_ids.append(c + i // mw)
            w_ids.append(c + i % mw)
            if i == mh * mw - 1:
                c += max(mh, mw)
        else:
            t_ids.append(c)
            h_ids.append(c)
            w_ids.append(c)
            c += 1
    one_d = list(range(T))
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [2.3, 1.0], "wspace": 0.18})
    ax = axes[0]
    ax.set_xlim(-1.6, T)
    ax.set_ylim(5.4, -0.9)
    ax.axis("off")
    rows = [(0, "temporal", t_ids, ACCENT), (1, "height", h_ids, ACCENT3), (2, "width", w_ids, ACCENT2), (3.7, "1-D arange (for contrast)", one_d, MUTED)]
    for j, tok in enumerate(tokens):
        is_img = tok.startswith("img")
        ax.text(j + 0.5, -0.25, tok, ha="center", va="bottom", fontsize=8, color=ACCENT2 if is_img else INK, family="monospace")
    for r, name, ids, color in rows:
        ax.text(-0.15, r + 0.5, name, ha="right", va="center", fontsize=8.5, color=color)
        for j, v in enumerate(ids):
            is_img = tokens[j].startswith("img")
            ax.add_patch(Rectangle((j, r), 1, 1, facecolor=color, alpha=0.32 if is_img else 0.14, edgecolor="white", linewidth=1.0))
            ax.text(j + 0.5, r + 0.5, str(v), ha="center", va="center", fontsize=9.5, color=INK)
    ax.add_patch(Rectangle((1, 0), mh * mw, 3, fill=False, edgecolor=INK, linewidth=1.6))
    ax.text(1 + mh * mw / 2, 3.1, "image: t = c, h = c + i // 3, w = c + i % 3 with c = 1; counter resumes at c + max(2, 3) = 4",
            ha="center", va="top", fontsize=7.8, color=INK)
    ax.text(T / 2 - 0.8, 4.85, "text tokens carry the same id on all three streams (M-RoPE = 1-D RoPE for text); "
            "after the image the 1-D scheme is at 7, M-RoPE at 4",
            ha="center", va="top", fontsize=7.8, color=INK)
    ax.set_title("M-RoPE position ids for <|vision_start|>, a 2 × 3 merged image, <|vision_end|>, two words", fontsize=9, color=INK, loc="left")
    # right: section split of the pairs (module default for d_head = 32: 4 / 6 / 6; Qwen2-VL: 16 / 24 / 24)
    ax = axes[1]
    pairs = (D_MODEL // 16) // 2
    s_t = pairs // 4
    s_h = (pairs - s_t) // 2
    s_w = pairs - s_t - s_h
    ax.set_xlim(-0.3, pairs + 0.3)
    ax.set_ylim(3.0, -1.2)
    ax.axis("off")
    x = 0
    for name, s, color, ids in (("t", s_t, ACCENT, t_ids), ("h", s_h, ACCENT3, h_ids), ("w", s_w, ACCENT2, w_ids)):
        ax.add_patch(Rectangle((x, 0), s, 1, facecolor=color, alpha=0.3, edgecolor=INK, linewidth=1.2))
        ax.text(x + s / 2, 0.5, f"{name}: {s} pairs", ha="center", va="center", fontsize=8.5, color=INK)
        ax.text(x + s / 2, 1.12, f"rows = {name}-ids", ha="center", va="top", fontsize=7.5, color=color)
        x += s
    ax.text(pairs / 2, -0.15, f"d_head = {D_MODEL // 16} → {pairs} pairs; section = ({s_t}, {s_h}, {s_w})", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.text(pairs / 2, -0.65, "Qwen2-VL: d_head = 128 → 64 pairs, section (16, 24, 24)", ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.text(pairs / 2, 1.75, "one frequency ladder, three index streams:\ncos[..., a:b] = cos_cached[ids of that stream][..., a:b]\n"
            "equal streams → every column from the same row → the 1-D table", ha="center", va="top", fontsize=7.6, color=INK)
    ax.set_title("MRotaryEmbedding: the column split", fontsize=9, color=INK, loc="left")
    fig.suptitle("Figure 3. Multimodal RoPE. Left: the three position streams of the test sequence; image tokens get their merged-grid "
                 "coordinates and the text\nafter the image resumes at max + 1. Right: the rotary pairs are split by section; each section "
                 "is read from the LM's own table at its stream's ids.",
                 fontsize=9, color=INK, y=1.06)
    fig.savefig(OUT / "fig_mrope.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_pipeline()
    fig_merge_rope2d()
    fig_mrope()
    print("wrote", OUT / "fig_pipeline.png", OUT / "fig_merge_rope2d.png", OUT / "fig_mrope.png")
