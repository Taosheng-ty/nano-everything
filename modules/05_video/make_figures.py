"""Figures for the Module 5 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/05_video/make_figures.py
    # → modules/05_video/samples/fig_conditioning_path.png, fig_patchify_tokens.png, fig_flow_path.png

Figure 1 draws the conditioning path of the video DiT: caption tokens and the clean first
frame with its mask channel enter the same sequence as the noisy frames, the flow time drives
every block through adaLN-Zero, and the velocity is read off the video tokens only. Figure 2
draws spatio-temporal patchify at the module's shapes (two 32×32 frames, 4×4 patches) with the
3-D position ids and the M-RoPE text offset, and the frequency table of the 32 rotary pairs of a
64-wide head under the shared-table slice and the interleaved allocation. Figure 3 draws the
straight flow-matching path and the logit-normal time density against the uniform.
"""
from __future__ import annotations

import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "samples"
OUT.mkdir(exist_ok=True)

INK, MUTED, ACCENT, ACCENT2, ACCENT3, PAPER = "#1f2937", "#9ca3af", "#2563eb", "#dc2626", "#059669", "#f8fafc"
S, P, T_SHOW, L_TEXT, D_HEAD = 32, 4, 2, 24, 64          # frame, patch, frames drawn, text tokens, head width


def box(ax, xy, w, h, text, fc="white", ec=INK, fs=8, lw=1.0, ls="-", color=INK):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02", facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color=color)


def arrow(ax, a, b, color=INK, lw=1.2, style="->"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, color=color, linewidth=lw))


def fig_conditioning_path() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    # --- inputs (left column) ---
    ax.text(0.2, 4.95, "inputs", fontsize=9, color=MUTED)
    box(ax, (0.2, 4.0), 2.6, 0.7, 'caption\n"a 5 moves right slowly and bounces."', fs=7.5)
    arrow(ax, (1.5, 4.0), (1.5, 3.55))
    # token strip: 10 real tokens + pads
    for j in range(12):
        real = j < 8
        ax.add_patch(Rectangle((0.2 + j * 0.2, 3.3), 0.19, 0.25, facecolor=ACCENT if real else "#e5e7eb",
                               edgecolor="white", linewidth=0.5))
    ax.text(0.2, 3.1, "L = 24 token ids, pad = eos (grey: masked as keys)", fontsize=7, color=INK, va="top")
    # frames
    ax.text(0.2, 2.55, "frames (T = 16)", fontsize=8, color=INK)
    for i in range(6):
        x = 0.2 + i * 0.42
        clean = i == 0
        ax.add_patch(Rectangle((x, 1.75), 0.38, 0.6, facecolor="#dbeafe" if clean else "#fde68a",
                               edgecolor=INK if clean else MUTED, linewidth=1.6 if clean else 0.8))
        ax.text(x + 0.19, 2.05, "x₀" if clean else "x_t", ha="center", va="center", fontsize=7.5, color=INK)
        ax.add_patch(Rectangle((x, 1.5), 0.38, 0.2, facecolor="#1f2937" if clean else "white", edgecolor=INK, linewidth=0.6))
        ax.text(x + 0.19, 1.6, "m=1" if clean else "m=0", ha="center", va="center", fontsize=6.5, color="white" if clean else INK)
    ax.text(2.8, 2.05, "…", fontsize=10, color=INK, va="center")
    ax.text(0.2, 1.3, "clean frame: x₀, mask 1 · generated frames: x_t = (1−t)x₀ + tε, mask 0", fontsize=7, color=INK, va="top")
    ax.text(0.2, 1.05, "concat on the channel axis → (C+1)·p·p per patch", fontsize=7, color=INK, va="top")
    # --- embeddings ---
    arrow(ax, (2.8, 3.42), (3.6, 3.42))
    box(ax, (3.6, 3.15), 1.5, 0.55, "Embedding\n(vocab → d)", fs=7.5)
    arrow(ax, (2.8, 1.95), (3.6, 1.95))
    box(ax, (3.6, 1.65), 1.5, 0.6, "patchify →\nLinear((C+1)p², d)", fs=7.5)
    # --- sequence ---
    arrow(ax, (5.1, 3.42), (5.6, 2.9))
    arrow(ax, (5.1, 1.95), (5.6, 2.45))
    ax.text(5.6, 3.05, "sequence  [text ; video]   N = 24 + 1024 tokens", fontsize=8, color=INK)
    for j in range(6):
        ax.add_patch(Rectangle((5.6 + j * 0.22, 2.55), 0.21, 0.3, facecolor=ACCENT, edgecolor="white", linewidth=0.5))
    for j in range(16):
        ax.add_patch(Rectangle((6.95 + j * 0.22, 2.55), 0.21, 0.3, facecolor="#fde68a", edgecolor="white", linewidth=0.5))
    ax.add_patch(Rectangle((6.95, 2.55), 0.21, 0.3, facecolor="#dbeafe", edgecolor=INK, linewidth=1.2))
    ax.text(5.6, 2.45, "M-RoPE ids: text j → (j, j, j);  video → 24 + (t, h, w)", fontsize=7, color=INK, va="top")
    ax.text(5.6, 2.22, "key mask = [text_mask ; ones]", fontsize=7, color=INK, va="top")
    # --- blocks ---
    arrow(ax, (8.6, 2.55), (8.6, 1.95))
    box(ax, (5.6, 0.75), 4.9, 1.15, "", fc=PAPER)
    ax.text(5.75, 1.75, "× 8 DiT blocks (bidirectional attention over all N tokens)", fontsize=8, color=INK)
    box(ax, (5.75, 0.9), 2.3, 0.65, "RMSNorm → modulate(shift, scale)\n→ Attention(3-D RoPE, QK-norm) → ×gate", fs=6.4)
    box(ax, (8.2, 0.9), 2.15, 0.65, "RMSNorm → modulate(shift, scale)\n→ SwiGLU → ×gate", fs=6.4)
    # --- time path ---
    box(ax, (11.4, 3.9), 1.3, 0.6, "flow time t", fs=8)
    arrow(ax, (12.05, 3.9), (12.05, 3.45))
    box(ax, (10.9, 2.75), 2.3, 0.7, "timestep_embedding(256)\n→ Linear → silu → Linear", fs=7)
    ax.text(12.05, 2.68, "c ∈ ℝᵈ", ha="center", va="top", fontsize=7.5, color=INK)
    arrow(ax, (12.05, 2.75), (12.05, 1.95), color=ACCENT2)
    arrow(ax, (12.05, 1.95), (10.5, 1.45), color=ACCENT2)
    ax.text(12.15, 2.05, "adaLN-Zero:\nLinear(d, 6d), zero-init\n(shift, scale, gate)\n× 2 per block", fontsize=6.6, color=ACCENT2, va="bottom", ha="left")
    # --- head ---
    arrow(ax, (8.0, 0.75), (8.0, 0.55))
    box(ax, (5.6, 0.05), 4.9, 0.5, "video tokens only → RMSNorm → adaLN(shift, scale) → Linear(d, C·p²), zero-init\n→ unpatchify → velocity v̂ (B, T, C, S, S)", fs=7)
    arrow(ax, (12.05, 1.95), (10.5, 0.3), color=ACCENT2, lw=0.9)
    # --- loss / sampler notes ---
    box(ax, (0.2, 0.05), 5.1, 0.8, "training:  loss = mean over generated frames of ‖v̂ − (ε − x₀)‖²,\n"
                                   "                 clean frames excluded\n"
                                   "sampling:  x ← x − dt·v̂ from t = 1 to 0; clean frames re-imposed\n"
                                   "                 from x₀ after every model call",
        fc="#f3f4f6", fs=6.6)
    fig.suptitle("Figure 1. The conditioning path: caption, clean first frame with its mask channel and noisy frames share one "
                 "bidirectional sequence; the flow time drives every block through adaLN-Zero", fontsize=9.5, color=INK, y=0.995)
    fig.savefig(OUT / "fig_conditioning_path.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rope_axes(sections):
    used = [0, 0, 0]
    out = []
    for _ in range(sum(sections)):
        share = [(sections[a] - used[a]) / sections[a] if sections[a] else -1.0 for a in range(3)]
        a = max(range(3), key=lambda i: (share[i], -i))
        used[a] += 1
        out.append(a)
    return out


def fig_patchify_tokens() -> None:
    fig = plt.figure(figsize=(12.5, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.12)
    # ---------------- panel A: patch grid → tokens with (t, h, w) ----------------
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    g = S // P                                  # 8 patches per side
    cell = 0.26
    ax.text(0.3, 5.1, "32×32 px frames → 8×8 patches of 4×4 px; coloured cells are the tokens labelled below", fontsize=7.5, color=INK)
    for t in range(T_SHOW):
        ox, oy = 0.3 + t * 2.9, 2.75
        ax.text(ox, oy + g * cell + 0.06, f"frame t = {t}", fontsize=8, color=INK)
        for h in range(g):
            for w in range(g):
                fc = "#dbeafe" if t == 0 else "#fde68a"
                if (t, h, w) in {(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 2, 5)}:
                    fc = ACCENT if t == 0 else ACCENT2
                ax.add_patch(Rectangle((ox + w * cell, oy + (g - 1 - h) * cell), cell, cell, facecolor=fc, edgecolor="white", linewidth=0.6))
        if t == 0:
            ax.annotate("v₀ = (0,0,0), v₁ = (0,0,1), v₈ = (0,1,0)", xy=(ox + 1.5 * cell, oy + (g - 0.5) * cell),
                        xytext=(ox, oy - 0.42), fontsize=6.5, color=ACCENT, va="top", ha="left",
                        arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.6, connectionstyle="arc3,rad=0.3"))
        if t == 1:
            ax.annotate("v₆₄ = (1,0,0)", xy=(ox + 0.5 * cell, oy + (g - 0.5) * cell), xytext=(ox + g * cell + 0.15, oy + g * cell - 0.05),
                        fontsize=6.5, color=ACCENT2, va="top", arrowprops=dict(arrowstyle="-", color=ACCENT2, lw=0.6))
            ax.annotate("v₁₄₅ = (1,2,5) = 64·1 + 8·2 + 5", xy=(ox + 5.5 * cell, oy + (g - 2.5) * cell),
                        xytext=(ox + g * cell + 0.15, oy + g * cell - 0.55), fontsize=6.5, color=ACCENT2, va="top",
                        arrowprops=dict(arrowstyle="-", color=ACCENT2, lw=0.6))
        ax.text(ox - 0.05, oy + g * cell / 2, "h ↓", fontsize=7, color=MUTED, ha="right", va="center")
        ax.text(ox + g * cell / 2, oy - 0.1, "w →", fontsize=7, color=MUTED, ha="center", va="top")
    ax.text(6.4, 3.3, "… t = 2 … 15", fontsize=9, color=INK, va="center")
    # token sequence
    y0 = 1.45
    ax.text(0.3, y0 + 0.55, "token sequence (N = L + T·(S/p)² = 24 + 16·64 = 1048) with its M-RoPE ids", fontsize=8, color=INK)
    tw = 0.44
    labels = []
    for j in range(4):
        labels.append((ACCENT3, f"T{j}", f"({j},{j},{j})"))
    labels.append((MUTED, "…", "…"))
    labels.append((ACCENT3, "T23", "(23,23,23)"))
    labels += [(ACCENT, "V0", "(24,24,24)"), (ACCENT, "V1", "(24,24,25)"), ("#93c5fd", "…", "…"), (ACCENT, "V8", "(24,25,24)"),
               ("#93c5fd", "…", "…"), (ACCENT, "V63", "(24,31,31)"), (ACCENT2, "V64", "(25,24,24)"), ("#fca5a5", "…", "…"),
               (ACCENT2, "V145", "(25,26,29)"), ("#fca5a5", "…", "…"), (ACCENT2, "V1023", "(39,31,31)")]
    for i, (fc, lab, pid) in enumerate(labels):
        x = 0.3 + i * (tw + 0.14)
        ax.add_patch(Rectangle((x, y0), tw, 0.4, facecolor=fc if lab != "…" else "white", edgecolor=INK if lab != "…" else "none", linewidth=0.6))
        ax.text(x + tw / 2, y0 + 0.2, lab, fontsize=6, ha="center", va="center", color="white" if lab != "…" else INK)
        ax.text(x + tw / 2, y0 - 0.08, pid, fontsize=5.4, ha="center", va="top", color=INK, rotation=55)
    ax.text(0.3, 0.35, "video token n = t·64 + h·8 + w  (t-major, then rows, then columns);  ids = 24 + (t, h, w)\n"
                       "text ids are equal on all three axes → the text block is the base model's 1-D RoPE exactly",
            fontsize=7.3, color=INK, va="top")
    ax.set_title("A. Spatio-temporal patchify and 3-D position ids", fontsize=9.5, color=INK, loc="left")
    # ---------------- panel B: frequency table under two allocations ----------------
    ax = fig.add_subplot(gs[1])
    pairs = D_HEAD // 2
    inv = [10000.0 ** (-(2 * i) / D_HEAD) for i in range(pairs)]
    sections = (pairs // 4, (pairs - pairs // 4) // 2, pairs - pairs // 4 - (pairs - pairs // 4) // 2)   # (8, 12, 12)
    scheme1 = [0] * sections[0] + [1] * sections[1] + [2] * sections[2]
    scheme3 = rope_axes(sections)
    colors = {0: ACCENT3, 1: ACCENT, 2: ACCENT2}
    names = {0: "t", 1: "h", 2: "w"}
    for row, (scheme, label) in enumerate(((scheme1, "scheme 1: contiguous slice (Qwen2-VL mrope_section)"),
                                           (scheme3, "scheme 3: interleaved by quota (this module, Qwen3-VL)"))):
        base = 1.5 if row == 0 else 0.0
        for i, a in enumerate(scheme):
            ax.add_patch(Rectangle((i, base + 0.15), 1, 0.7, facecolor=colors[a], edgecolor="white", linewidth=0.6))
            ax.text(i + 0.5, base + 0.5, names[a], fontsize=6.5, ha="center", va="center", color="white")
        ax.text(0, base + 0.92, label, fontsize=7.5, color=INK, va="bottom")
        w_pairs = [i for i, a in enumerate(scheme) if a == 2]
        fast = min(w_pairs)
        ax.annotate(f"fastest w pair: i = {fast}, {inv[fast]:.3g} rad / patch",
                    xy=(fast + 0.5, base + 0.15), xytext=(fast + 0.5 - (8 if row == 0 else -8), base - 0.22),
                    fontsize=7, color=ACCENT2, ha="center", va="top",
                    arrowprops=dict(arrowstyle="->", color=ACCENT2, lw=0.9))
    ax.set_xlim(0, pairs)
    ax.set_ylim(-0.9, 2.6)
    ax.set_yticks([])
    ax.set_xticks([0, 8, 16, 24, 31])
    ax.set_xlabel("rotary pair i  (angle per unit position = 10000^(−2i/64) rad: 1.0 at i = 0, 0.0013 at i = 31)", fontsize=7.5, color=INK)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title("B. 32 rotary pairs of a 64-wide head, sections (t, h, w) = (8, 12, 12)", fontsize=9.5, color=INK, loc="left")
    ax.text(0, -0.75, "an 8-patch frame spans 8 × (rad/patch): 0.025 rad under scheme 1 (invisible), 4.5 rad under scheme 3",
            fontsize=7, color=INK, va="top")
    fig.suptitle("Figure 2. Tokens, 3-D positions and which frequencies each axis gets", fontsize=10, color=INK, y=1.0)
    fig.savefig(OUT / "fig_patchify_tokens.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_flow_path() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"wspace": 0.3})
    # ---- left: straight paths with constant velocity ----
    ax = axes[0]
    import random
    rnd = random.Random(0)
    pts0 = [(-1.6, -0.3), (-1.2, 0.9), (-1.9, 0.5), (-1.0, -0.9)]
    for k, (x0, y0) in enumerate(pts0):
        e = (rnd.gauss(1.5, 0.4), rnd.gauss(0.0, 0.8))
        ax.plot([x0, e[0]], [y0, e[1]], color=MUTED, lw=1.0, zorder=1)
        for t in (0.25, 0.5, 0.75):
            xt = ((1 - t) * x0 + t * e[0], (1 - t) * y0 + t * e[1])
            v = (e[0] - x0, e[1] - y0)
            n = math.hypot(*v)
            ax.add_patch(FancyArrowPatch(xt, (xt[0] - 0.35 * v[0] / n, xt[1] - 0.35 * v[1] / n), arrowstyle="->",
                                         mutation_scale=9, color=ACCENT, lw=1.1, zorder=3))
        ax.scatter([x0], [y0], color=ACCENT3, s=36, zorder=4)
        ax.scatter([e[0]], [e[1]], color=ACCENT2, s=36, zorder=4, marker="x")
    ax.text(-1.95, -1.55, "● data x₀  (t = 0)", color=ACCENT3, fontsize=8)
    ax.text(0.5, -1.55, "✕ noise ε  (t = 1)", color=ACCENT2, fontsize=8)
    ax.text(-0.9, 1.55, "x_t = (1−t)·x₀ + t·ε ;  dx_t/dt = ε − x₀ is constant along each path\n"
                        "the sampler integrates the arrows (−v) from t = 1 back to t = 0", fontsize=7.5, color=INK, ha="center", va="top")
    ax.set_xlim(-2.2, 2.4)
    ax.set_ylim(-1.7, 1.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("A. The straight path of flow matching", fontsize=9.5, color=INK, loc="left")
    # ---- right: logit-normal vs uniform ----
    ax = axes[1]
    ts = [i / 400 for i in range(1, 400)]
    dens = [math.exp(-0.5 * math.log(t / (1 - t)) ** 2) / math.sqrt(2 * math.pi) / (t * (1 - t)) for t in ts]
    ax.plot(ts, dens, color=ACCENT, lw=1.8, label="logit-normal: t = sigmoid(z), z ~ N(0, 1)   std 0.21")
    ax.plot([0, 1], [1, 1], color=MUTED, lw=1.4, ls="--", label="uniform on [0, 1]   std 0.29")
    ax.fill_between(ts, dens, color=ACCENT, alpha=0.08)
    ax.scatter([0.5, 0.1], [dens[199], dens[39]], color=ACCENT2, s=26, zorder=4)
    ax.annotate(f"p(0.5) = {dens[199]:.2f}", xy=(0.5, dens[199]), xytext=(0.62, 1.55), fontsize=7.5, color=ACCENT2,
                arrowprops=dict(arrowstyle="->", color=ACCENT2, lw=0.8))
    ax.annotate(f"p(0.1) = {dens[39]:.2f}", xy=(0.1, dens[39]), xytext=(0.13, 0.95), fontsize=7.5, color=ACCENT2,
                arrowprops=dict(arrowstyle="->", color=ACCENT2, lw=0.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.8)
    ax.set_xlabel("flow time t  (0 = data, 1 = noise)", fontsize=8, color=INK)
    ax.set_ylabel("density", fontsize=8, color=INK)
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("B. Where the training time steps land", fontsize=9.5, color=INK, loc="left")
    fig.suptitle("Figure 3. Flow matching: constant velocity along straight paths, and SD3's logit-normal time sampling",
                 fontsize=10, color=INK, y=1.02)
    fig.savefig(OUT / "fig_flow_path.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_conditioning_path()
    fig_patchify_tokens()
    fig_flow_path()
    print("wrote", OUT / "fig_conditioning_path.png", OUT / "fig_patchify_tokens.png", OUT / "fig_flow_path.png")
