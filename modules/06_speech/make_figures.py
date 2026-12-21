"""Figures for the Module 6 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/06_speech/make_figures.py
        → modules/06_speech/samples/fig_mirror.png, fig_subsample.png, fig_ctc_trellis.png, fig_tts_layout.png

Figure 1 draws the ASR pipeline and its TTS mirror with the tensor shapes of the module's
constants (16 kHz / 22.05 kHz, 80 mel bins, 4x conv subsampling, reduction factor 4) and the
round trip that closes the loop. Figure 2 draws the receptive field of the two stride-2
convolutions and the frames the padding-invariance test perturbs. Figure 3 draws the CTC
trellis for the label "zoo" over seven frames: the blank-interleaved states, the three
transitions the forward recursion allows, and the skip the repeated-label rule forbids.
Figure 4 draws the decoder-only TTS sequence ``[text][pad][GO][mel chunks]`` and its
causal-and-key-padding mask.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "samples"
OUT.mkdir(exist_ok=True)

INK, MUTED, ACCENT, ACCENT2, PAPER, FILL = "#1f2937", "#9ca3af", "#2563eb", "#dc2626", "#f8fafc", "#e5e7eb"


def _box(ax, x, y, w, h, title, sub, color=FILL, edge=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=color, edgecolor=edge, linewidth=1.0))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=8.2, color=INK, weight="bold")
    ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=6.8, color=INK)


def _arrow(ax, x0, y0, x1, y1, color=INK, style="->", lw=1.2, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, color=color, linewidth=lw, linestyle=ls,
                                 mutation_scale=10, shrinkA=0, shrinkB=0))


def fig_mirror() -> None:
    bw, bh, gap = 2.15, 0.95, 0.35
    width = 0.4 + 6 * bw + 5 * gap
    fig, ax = plt.subplots(figsize=(width, 4.6))
    ax.set_xlim(0, width)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    # ---- ASR row (top): left to right
    y = 3.1
    asr = [
        ("waveform", "(B, N) at 16 kHz\n1 s = 16,000 numbers"),
        ("log-mel  §1", "(B, 80, T), T = 1 + N/160\n100 frames/s"),
        ("ConvSubsample  §3", "(B, T', 384), T' = ⌈⌈T/2⌉/2⌉\n25 frames/s"),
        ("8 bidirectional blocks  §3", "RMSNorm · attention · SwiGLU\nkey-padding mask, no causal mask"),
        ("CTC head  §4", "(B, T', 29) log-probs\nloss: sum over alignments"),
        ("text", "greedy: argmax, collapse,\ndrop blanks → 15 chars/s"),
    ]
    xs = [0.2 + i * (bw + gap) for i in range(len(asr))]
    for x, (t, s) in zip(xs, asr):
        _box(ax, x, y, bw, bh, t, s, color="#dbeafe" if "§" in t else FILL)
    for x in xs[:-1]:
        _arrow(ax, x + bw, y + bh / 2, x + bw + gap, y + bh / 2, color=ACCENT)
    ax.text(0.2, y + bh + 0.22, "ASR: recording → transcript (Conformer-CTC shape)", fontsize=9, color=ACCENT, weight="bold")
    # ---- TTS row (bottom): right to left (the mirror)
    y2 = 0.75
    tts = [
        ("waveform", "(B, (T−1)·256) at 22.05 kHz\nGriffin-Lim, 60 iterations"),
        ("linear magnitude  §6", "(B, 513, T) = √ pinv(fbank) · mel\nphase: invented"),
        ("log-mel  §6", "(B, T, 80), 86 frames/s\nr = 4 frames per step"),
        ("6 causal blocks  §6", "[text][GO][mel chunks]\ncausal ∧ key-padding mask"),
        ("prenet + heads  §6", "Dropout 0.5 ON at inference\nmel_head (320), stop_head (1)"),
        ("text", "(B, S) character ids\nEmbedding(29, 384)"),
    ]
    for x, (t, s) in zip(xs, tts):
        _box(ax, x, y2, bw, bh, t, s, color="#fee2e2" if "§" in t else FILL)
    for x in xs[1:]:
        _arrow(ax, x, y2 + bh / 2, x - gap, y2 + bh / 2, color=ACCENT2)
    ax.text(0.2, y2 - 0.3, "TTS: transcript → recording (the mirror; decoder-only, Tacotron-style prenet and stop token)",
            fontsize=9, color=ACCENT2, weight="bold")
    # ---- the round trip
    xr = xs[-1] + bw / 2
    _arrow(ax, xr, y2 + bh, xr, y - 0.02, color=MUTED, lw=1.4, ls="--")
    ax.text(xr + 0.08, (y + y2 + bh) / 2, "same\nsentence", fontsize=7.5, color=MUTED, ha="left", va="center")
    xl = xs[0] + bw / 2
    _arrow(ax, xl, y2 + bh, xl, y - 0.02, color=MUTED, lw=1.4, ls="--")
    ax.text(xl + 0.08, (y + y2 + bh) / 2, "resample\n22.05 → 16 kHz", fontsize=7.5, color=MUTED, ha="left", va="center")
    ax.text(width / 2, 2.2, "round trip: text → TTS → Griffin-Lim → ASR → text, scored by WER against the input sentence",
            ha="center", va="center", fontsize=8.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=MUTED))
    fig.savefig(OUT / "fig_mirror.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_ctc_trellis() -> None:
    label = ["z", "o", "o"]
    ext = ["_"] + sum(([c, "_"] for c in label), [])          # _ z _ o _ o _
    S2 = len(ext)                                              # 2S + 1 = 7 states
    T = 7
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.set_xlim(-1.4, T + 0.2)
    ax.set_ylim(-0.9, S2 - 0.2)
    ax.axis("off")
    def allowed(s, s2):                                    # one CTC transition s → s2 at the next frame
        if s2 == s or s2 == s + 1:
            return True
        return s2 == s + 2 and ext[s2] != "_" and ext[s2] != ext[s]

    # reachable region = states on at least one complete path: forward from {0, 1}, backward from {2S-1, 2S}
    fwd = [[False] * S2 for _ in range(T)]
    fwd[0][0] = fwd[0][1] = True
    for t in range(1, T):
        for s in range(S2):
            fwd[t][s] = any(fwd[t - 1][p] and allowed(p, s) for p in range(S2))
    bwd = [[False] * S2 for _ in range(T)]
    bwd[T - 1][S2 - 1] = bwd[T - 1][S2 - 2] = True
    for t in range(T - 2, -1, -1):
        for s in range(S2):
            bwd[t][s] = any(bwd[t + 1][n] and allowed(s, n) for n in range(S2))
    reach = [[fwd[t][s] and bwd[t][s] for s in range(S2)] for t in range(T)]
    for t in range(T):
        for s in range(S2):
            ok = reach[t][s]
            face = ("#dbeafe" if ext[s] == "_" else "#bfdbfe") if ok else "white"
            ax.add_patch(Rectangle((t - 0.42, s - 0.42), 0.84, 0.84, facecolor=face,
                                   edgecolor=INK if ok else MUTED, linewidth=0.9 if ok else 0.5))
            ax.text(t, s, ext[s] if ext[s] != "_" else "ε", ha="center", va="center", fontsize=10,
                    color=INK if ok else MUTED, weight="bold" if ok and ext[s] != "_" else "normal")
    # transitions from every reachable state at t to t+1
    for t in range(T - 1):
        for s in range(S2):
            if not reach[t][s]:
                continue
            for ds in (0, 1, 2):
                s2 = s + ds
                if s2 >= S2 or not reach[t + 1][s2]:
                    continue
                if not allowed(s, s2):
                    continue
                _arrow(ax, t + 0.42, s + (0.0 if ds == 0 else 0.3), t + 1 - 0.42, s2 - (0.0 if ds == 0 else 0.3),
                       color=ACCENT if ds < 2 else INK, lw=0.8 if ds < 2 else 1.1)
    # the forbidden skip o → o (s = 3 → s = 5) at one frame, drawn in red
    t0 = 1
    _arrow(ax, t0 + 0.42, 3 + 0.3, t0 + 1 - 0.42, 5 - 0.3, color=ACCENT2, lw=1.6, ls="--")
    ax.text(-0.42, 5.5, "forbidden: o → o must\npass through the blank", fontsize=7.5, color=ACCENT2, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=ACCENT2, linewidth=0.8))
    # axes labels
    for s in range(S2):
        ax.text(-0.75, s, f"s = {s}", ha="right", va="center", fontsize=8, color=MUTED)
    for t in range(T):
        ax.text(t, -0.68, f"t = {t}", ha="center", va="center", fontsize=8, color=MUTED)
    ax.text(T / 2 - 0.5, -0.95 + 0.1, "frames (CTC frames, 25 per second after subsampling)", ha="center", va="top", fontsize=8.5, color=INK)
    ax.text(-1.35, S2 / 2 - 0.5, "extended label l' = ε z ε o ε o ε", ha="center", va="center", fontsize=8.5, color=INK, rotation=90)
    # start / end markers
    ax.text(2, S2 - 0.55, "start: s ∈ {0, 1}", fontsize=7.5, color=INK, ha="left", va="bottom")
    ax.text(T - 1, S2 - 0.55, "end: s ∈ {2S−1, 2S}", fontsize=7.5, color=INK, ha="right", va="bottom")
    ax.set_title("Figure 3. The CTC trellis for the label \"zoo\" over 7 frames: α_t(s) sums the paths ending in state s at\n"
                 "frame t; each state is reached from s, s−1 (blue) and, for a label that differs from the one two\n"
                 "states back, s−2 (black). Greyed cells lie on no complete path.",
                 fontsize=9, color=INK, loc="left", pad=10)
    fig.savefig(OUT / "fig_ctc_trellis.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_tts_layout() -> None:
    S, pad, M = 5, 2, 5                                   # valid chars, padding, mel steps (incl. GO)
    L = S + pad + M
    labels = ["c", "a", "t", "s", " "] + ["·", "·"] + ["GO", "m₀", "m₁", "m₂", "m₃"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.12})
    # left: the sequence
    ax = axes[0]
    ax.set_xlim(-0.3, L + 0.5)
    ax.set_ylim(-2.4, 2.7)
    ax.axis("off")
    for i, lab in enumerate(labels):
        kind = "text" if i < S else ("pad" if i < S + pad else "mel")
        face = {"text": "#dbeafe", "pad": "white", "mel": "#fee2e2"}[kind]
        edge = MUTED if kind == "pad" else INK
        ax.add_patch(Rectangle((i, 0), 0.92, 0.9, facecolor=face, edgecolor=edge, linewidth=1.0, linestyle="--" if kind == "pad" else "-"))
        ax.text(i + 0.46, 0.45, lab, ha="center", va="center", fontsize=9.5, color=INK if kind != "pad" else MUTED)
    ax.text(S / 2, 1.25, "text_emb + seg 0", ha="center", fontsize=8, color=ACCENT)
    ax.text(S + pad / 2, 1.25, "padding\n(masked as key)", ha="center", fontsize=7.5, color=MUTED)
    ax.text(S + pad + M / 2, 1.25, "prenet(mel chunk) + seg 1", ha="center", fontsize=8, color=ACCENT2)
    # heads under the mel steps: each predicts the NEXT chunk and a stop logit
    for j in range(M):
        i = S + pad + j
        _arrow(ax, i + 0.46, 0, i + 0.46, -0.55, color=ACCENT2)
        nxt = f"m{chr(0x2080 + j)}" if j < M - 1 else "m₄\nstop=1"
        ax.text(i + 0.46, -0.95, nxt, ha="center", va="center", fontsize=8.2, color=INK)
    ax.text(L / 2, -1.65, "mel_head: the next r = 4 frames (320 numbers) per step; stop_head: 1 at the last step",
            ha="center", fontsize=7.6, color=INK)
    ax.text(L / 2, 2.3, "one causal sequence of S + M positions\n(S = characters incl. padding, M = mel steps incl. GO)",
            ha="center", va="center", fontsize=8.3, color=INK)
    ax.text(L / 2, -2.2, "inference: start from GO, append each predicted chunk, stop when sigmoid(stop) > 0.5",
            ha="center", fontsize=7.6, color=MUTED)
    # right: the mask
    ax = axes[1]
    ax.set_xlim(0, L)
    ax.set_ylim(L, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for q in range(L):
        for k in range(L):
            causal = k <= q
            valid = not (S <= k < S + pad)
            ok = causal and valid
            color = ("#93c5fd" if k < S else "#fca5a5") if ok else ("white" if not causal else "#f3f4f6")
            ax.add_patch(Rectangle((k, q), 1, 1, facecolor=color, edgecolor="#e5e7eb", linewidth=0.4))
    ax.plot([S, S], [0, L], color=INK, lw=0.8)
    ax.plot([S + pad, S + pad], [0, L], color=INK, lw=0.8)
    ax.plot([0, L], [S + pad, S + pad], color=INK, lw=0.8)
    ax.text(L / 2, L + 0.3, "keys k →", ha="center", va="top", fontsize=9, color=INK)
    ax.text(-0.4, L / 2, "queries q ↓", ha="right", va="center", fontsize=9, color=INK, rotation=90)
    ax.text(S + pad / 2, L + 1.0, "padding\ncolumns\nmasked", ha="center", va="top", fontsize=7.5, color=MUTED)
    ax.text(S + pad + M / 2, S + pad + M / 2 + 0.2, "mel steps\nsee all text\n+ earlier chunks", ha="center", va="center", fontsize=7.5, color=INK)
    ax.set_title("mask = causal ∧ key-padding, (B, 1, S+M, S+M)", fontsize=9, color=INK)
    fig.suptitle("Figure 4. The decoder-only TTS sequence and its mask: text padding sits between the text and the mel\n"
                 "segment, so it is masked as a key for every query; mel step j predicts chunk j and whether to stop.",
                 fontsize=9, color=INK, y=1.04, x=0.5)
    fig.savefig(OUT / "fig_tts_layout.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_subsample() -> None:
    """Receptive field of the two k=3, s=2, p=1 convolutions, at the padding-invariance test's shapes."""
    T, valid = 40, 24                                    # input frames shown; valid frames of the padded item
    T1 = (T + 1) // 2
    T2 = (T1 + 1) // 2
    v1 = (valid + 1) // 2
    v2 = (v1 + 1) // 2                                   # = out_length(valid)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(-2.5, T + 0.5)
    ax.set_ylim(-0.9, 4.0)
    ax.axis("off")
    rows = [(0.0, T, valid, 1, "input log-mel frames (T = 40 shown; item 1 has 24 valid)"),
            (1.2, T1, v1, 2, "after conv1 (k=3, s=2, p=1): ⌈T/2⌉ = 20 frames, output i sees inputs 2i−1 … 2i+1"),
            (2.4, T2, v2, 4, "after conv2: ⌈⌈T/2⌉/2⌉ = 10 CTC frames, output j sees inputs 4j−3 … 4j+3")]
    for y, n, nv, stride, label in rows:
        for i in range(n):
            x = i * stride
            w = stride * 0.9
            face = "#dbeafe" if i < nv else "#fee2e2"
            ax.add_patch(Rectangle((x, y), w, 0.6, facecolor=face, edgecolor=INK, linewidth=0.6))
        ax.text(-0.4, y + 0.3, label.split(" (")[0] if y == 0 else ("conv1" if y < 2 else "conv2"), ha="right", va="center", fontsize=8, color=INK)
        ax.text(0, y + 0.72, label, fontsize=7.5, color=MUTED, ha="left", va="bottom")
    # the last valid output and its receptive field
    j = v2 - 1
    lo, hi = max(0, 4 * j - 3), min(T - 1, 4 * j + 3)
    ax.add_patch(Rectangle((j * 4, 2.4), 4 * 0.9, 0.6, facecolor="none", edgecolor=ACCENT, linewidth=2.0))
    ax.add_patch(Rectangle((lo, 0.0), hi - lo + 0.9, 0.6, facecolor="none", edgecolor=ACCENT, linewidth=2.0))
    ax.plot([j * 4, lo], [2.4, 0.6], color=ACCENT, lw=1.0, ls=":")
    ax.plot([j * 4 + 3.6, hi + 0.9], [2.4, 0.6], color=ACCENT, lw=1.0, ls=":")
    ax.text(j * 4 + 1.8, 3.45, f"last valid output j = {j} sees inputs {lo} … {hi}", ha="center", va="bottom", fontsize=7.8, color=ACCENT)
    # the perturbed region
    ax.add_patch(Rectangle((valid, -0.05), T - valid - 0.1, 0.7, facecolor="none", edgecolor=ACCENT2, linewidth=1.6, linestyle="--"))
    ax.text(valid + (T - valid) / 2, -0.35, f"perturbed in the test: frames {valid} … {T - 1} (padding); no valid output may change",
            ha="center", va="top", fontsize=7.8, color=ACCENT2)
    ax.text(-0.4, -0.35, "blue = valid, red = padding", ha="right", va="top", fontsize=7.5, color=MUTED)
    fig.suptitle("Figure 2. Conv subsampling and the padding-invariance test. Two stride-2 convolutions turn T frames into\n"
                 "⌈⌈T/2⌉/2⌉; the last valid output of a 24-frame item reaches input frame 23 and no further, so the test perturbs\n"
                 "from the first padded frame and requires outputs 0 … out_length−1 unchanged (outputs beyond them may change).",
                 fontsize=9, color=INK, y=1.02, x=0.5, ha="center")
    fig.savefig(OUT / "fig_subsample.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_mirror()
    fig_subsample()
    fig_ctc_trellis()
    fig_tts_layout()
    print("wrote", OUT / "fig_mirror.png", OUT / "fig_subsample.png", OUT / "fig_ctc_trellis.png", OUT / "fig_tts_layout.png")
