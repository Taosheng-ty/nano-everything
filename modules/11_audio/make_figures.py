"""Figures for the Module 11 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/11_audio/make_figures.py
    # → modules/11_audio/samples/fig_codec_rvq.png, fig_delay_pattern.png, fig_stream_layouts.png

Figure 1 draws the codec as a data-flow diagram with every tensor shape at the module's
settings (16 kHz, strides 2·4·5·8 = 320, C = 32, D = 128, K = 8 codebooks of 1024) and the
RVQ cascade: quantizer k codes the residual left by quantizers < k, the reconstruction is
the sum of the chosen entries, the error after K stages is the last residual. Figure 2 draws
MusicGen's delay pattern for K = 4 codebooks and T = 6 frames: column s of the delayed grid
holds codebook k of frame s − k, so one decoder step emits all K codebooks and the sequence
is T + K − 1 steps long, against K·T flattened. Figure 3 draws the two stream layouts the
same ``AudioLM`` is trained on: the VALL-E-style TTS prefix and Moshi's inner monologue with
the text stream ``text_lead`` steps ahead of the audio, with the loss masks underneath.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "samples"
OUT.mkdir(exist_ok=True)

INK, MUTED, ACCENT, ACCENT2, GREEN, PAPER, PADC = "#1f2937", "#9ca3af", "#2563eb", "#dc2626", "#059669", "#f8fafc", "#e5e7eb"


def _box(ax, x, y, w, h, text, color=PAPER, edge=INK, fontsize=8, textcolor=INK, lw=1.0, style="round,pad=0.02"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=color, edgecolor=edge, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=textcolor)


def _arrow(ax, x0, y0, x1, y1, color=INK, lw=1.2, text=None, fontsize=7, dy=0.012):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="->", mutation_scale=10, color=color, linewidth=lw))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=fontsize, color=color)


def fig_codec_rvq() -> None:
    fig, (top, bot) = plt.subplots(2, 1, figsize=(12, 7.2), gridspec_kw={"height_ratios": [1.0, 1.25], "hspace": 0.25})
    # ---- top: the codec as a chain of shapes (one second of audio)
    ax = top
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(a) the codec on one second of 16 kHz audio: 16,000 samples → 50 frames × 8 codes → 16,000 samples",
                 fontsize=9.5, color=INK, loc="left")
    stages = [
        ("wav", "(B, 16000)\nfloat in [−1, 1]", PAPER),
        ("conv7\n1→32", "(B, 32, 16000)", "#dbeafe"),
        ("block ↓2\n32→64", "(B, 64, 8000)", "#dbeafe"),
        ("block ↓4\n64→128", "(B, 128, 2000)", "#dbeafe"),
        ("block ↓5\n128→256", "(B, 256, 400)", "#dbeafe"),
        ("block ↓8\n256→512", "(B, 512, 50)", "#dbeafe"),
        ("ELU, conv3\n512→128", "z: (B, 50, 128)\n50 Hz latents", "#dbeafe"),
        ("RVQ\n8 × 1024", "codes: (B, 8, 50)\n8 · 10 bit · 50 Hz\n= 4 kbps", "#fee2e2"),
        ("decoder\n(mirror)", "ŵ: (B, 16000)", "#dcfce7"),
    ]
    n = len(stages)
    w, gap = 0.085, (1 - 0.085 * n) / (n - 1)
    for i, (name, shape, color) in enumerate(stages):
        x = i * (w + gap)
        _box(ax, x, 0.42, w, 0.30, name, color=color, fontsize=7.5)
        ax.text(x + w / 2, 0.36, shape, ha="center", va="top", fontsize=6.8, color=INK)
        if i < n - 1:
            _arrow(ax, x + w, 0.57, x + w + gap, 0.57)
    ax.text(0.5, 0.92, "each block = 3 causal residual units (kernel 7, dilations 1, 3, 9) + strided causal conv (kernel 2s, stride s), "
            "channels double, length ÷ s;  the decoder mirrors it with transposed convs", ha="center", va="center", fontsize=7.5, color=MUTED)
    ax.text(0.5, 0.08, "receptive field of one frame: 5,314 samples (332 ms) of the past; latency: one hop = 320 samples = 20 ms",
            ha="center", va="center", fontsize=7.5, color=MUTED)

    # ---- bottom: the RVQ cascade
    ax = bot
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(b) residual vector quantisation: quantizer k codes the residual left by quantizers < k; the reconstruction is the sum",
                 fontsize=9.5, color=INK, loc="left")
    K = 4
    xs = [0.10 + i * 0.21 for i in range(K)]
    yr, yq = 0.70, 0.30
    _box(ax, 0.0, yr - 0.07, 0.085, 0.14, "z = r₀\n(B, T, 128)", fontsize=7.5)
    for i, x in enumerate(xs):
        label = f"VQ{i}\n1024 × 128" if i < K - 1 else "VQ7\n1024 × 128"
        _box(ax, x, yr - 0.07, 0.085, 0.14, label, color="#fee2e2", fontsize=7.5)
        # down to q_i
        qi = f"q{i if i < K - 1 else 7} = C{i if i < K - 1 else 7}[c{i if i < K - 1 else 7}]"
        _box(ax, x, yq - 0.06, 0.085, 0.12, qi + "\n(B, T, 128)", color="#dcfce7", fontsize=7)
        _arrow(ax, x + 0.0425, yr - 0.07, x + 0.0425, yq + 0.06)
        ax.text(x + 0.05, (yr + yq) / 2 - 0.01, f"c{i if i < K - 1 else 7} ∈ [0, 1024)\nargmin‖r − C[c]‖²", ha="left", va="center",
                fontsize=6.3, color=MUTED)
        # residual to the next quantizer
        if i < K - 1:
            nxt = xs[i + 1]
            if i == K - 2:
                ax.text((x + 0.085 + nxt) / 2, yr + 0.085, "…", ha="center", va="center", fontsize=13, color=INK)
                _arrow(ax, x + 0.085, yr, nxt, yr, text="r₇ = r₃ − q₃ − …", fontsize=6.5)
            else:
                _arrow(ax, x + 0.085, yr, nxt, yr, text=f"r{i + 1} = r{i} − q{i}", fontsize=6.8)
    _arrow(ax, 0.085, yr, xs[0], yr)
    # last residual
    _box(ax, xs[-1] + 0.125, yr - 0.07, 0.085, 0.14, "r₈ = z − Σq\n= the error", color="#fff7ed", fontsize=7.2)
    _arrow(ax, xs[-1] + 0.085, yr, xs[-1] + 0.125, yr)
    # sum box
    sx = xs[-1] + 0.125
    _box(ax, sx, yq - 0.06, 0.085, 0.12, "Σₖ qₖ\n→ decoder", color="#dcfce7", fontsize=7.5)
    for x in xs:
        _arrow(ax, x + 0.085, yq, sx, yq, color=GREEN, lw=0.9)
    ax.text(0.5, 0.06, "codes (B, 8, T) are the LM's tokens;  training: codebooks move by EMA of their assigned residuals (dead entries reset), "
            "the encoder gets  ∂(Σq)/∂z := I  (straight-through) plus the commitment pull  mean_k ‖r_k − sg(q_k)‖²;  "
            "quantizer dropout trains with a random n_q ∈ {1..8} so the prefix of codebooks is a complete codec at every bitrate",
            ha="center", va="center", fontsize=6.8, color=MUTED, wrap=True)
    fig.suptitle("Figure 1. The codec and its residual vector quantiser, with shapes at this module's settings (C = 32, D = 128, K = 8 × 1024, 50 Hz)",
                 fontsize=10.5, color=INK, y=0.97)
    fig.savefig(OUT / "fig_codec_rvq.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_delay_pattern() -> None:
    K, T = 4, 6
    S = T + K - 1
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [T, S, K * T / 2.2], "wspace": 0.35})
    colors = ["#bfdbfe", "#bbf7d0", "#fde68a", "#fecaca"]

    def grid(ax, ncols, nrows, title, cell, ylab="codebook k"):
        ax.set_xlim(0, ncols)
        ax.set_ylim(nrows, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=9, color=INK, loc="left", pad=16)
        for r in range(nrows):
            for c in range(ncols):
                text, color = cell(r, c)
                ax.add_patch(Rectangle((c, r), 1, 1, facecolor=color, edgecolor="white", linewidth=1.2))
                ax.text(c + 0.5, r + 0.5, text, ha="center", va="center", fontsize=7.5, color=INK)
        ax.text(ncols / 2, nrows + 0.15, "decoder step s →" if "delay" in title else "frame t →", ha="center", va="top",
                fontsize=7.5, color=INK)
        if ylab:
            ax.text(-0.25, nrows / 2, ylab, ha="right", va="center", fontsize=7.5, color=INK, rotation=90)

    # (a) codes (K, T)
    grid(axes[0], T, K, f"(a) codes (K = {K}, T = {T}): frame t, codebook k",
         lambda r, c: (f"{c}", colors[r]))
    axes[0].text(T / 2, K + 0.75, f"K·T = {K * T} tokens\n1 frame = {K} tokens", ha="center", va="top", fontsize=7.5, color=MUTED)
    # (b) delayed (K, T+K-1)
    def cell_b(r, c):
        t = c - r
        if 0 <= t < T:
            return f"{t}", colors[r]
        return "PAD", PADC
    grid(axes[1], S, K, f"(b) delay_pattern: column s holds codebook k of frame s − k  →  (K, T + K − 1 = {S})", cell_b)
    axes[1].text(S / 2, K + 0.75, f"{S} decoder steps; step s emits one token per codebook,\nsampled independently given h_s",
                 ha="center", va="top", fontsize=7.5, color=MUTED)
    # highlight one step: column 3 holds frame 3 of cb0, frame 2 of cb1, frame 1 of cb2, frame 0 of cb3
    axes[1].add_patch(Rectangle((3, 0), 1, K, fill=False, edgecolor=ACCENT2, linewidth=2.0))
    axes[1].text(3.5, -0.12, "one step: frames 3, 2, 1, 0", ha="center", va="bottom", fontsize=7, color=ACCENT2)
    # (c) flattened
    ax = axes[2]
    ax.set_xlim(0, K * T)
    ax.set_ylim(1, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"(c) flattened: K·T = {K * T} steps", fontsize=9, color=INK, loc="left", pad=10)
    for i in range(K * T):
        t, k = divmod(i, K)
        ax.add_patch(Rectangle((i, 0), 1, 1, facecolor=colors[k], edgecolor="white", linewidth=1.0))
        ax.text(i + 0.5, 0.5, f"{t}", ha="center", va="center", fontsize=6.5, color=INK)
    ax.text(K * T / 2, 1.15, "decoder step →", ha="center", va="top", fontsize=7.5, color=INK)
    ax.text(K * T / 2, 1.9, "K× longer; at 50 Hz and K = 8 that is 400 steps per second\ninstead of 50 (+7 per utterance)",
            ha="center", va="top", fontsize=7.5, color=MUTED)
    fig.suptitle("Figure 2. MusicGen's delay pattern: the coarse code of a frame is in the input one step before its finer codes are drawn",
                 fontsize=10.5, color=INK, y=0.98)
    fig.savefig(OUT / "fig_delay_pattern.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_stream_layouts() -> None:
    K, T, lead = 2, 3, 2
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), gridspec_kw={"hspace": 0.9})
    colors_cb = ["#bfdbfe", "#bbf7d0"]
    TXT, SPC = "#fde68a", "#f5d0fe"

    def draw(ax, title, rows, masks, note):
        S = len(rows[0][1])
        ax.set_xlim(-2.6, S + 6.5)
        ax.set_ylim(len(rows) + len(masks) + 0.4, -0.2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        for r, (name, cells) in enumerate(rows):
            ax.text(-0.15, r + 0.5, name, ha="right", va="center", fontsize=7.5, color=INK)
            for c, (text, color) in enumerate(cells):
                ax.add_patch(Rectangle((c, r), 1, 1, facecolor=color, edgecolor="white", linewidth=1.2))
                ax.text(c + 0.5, r + 0.5, text, ha="center", va="center", fontsize=6.8, color=INK)
        base = len(rows) + 0.4
        for m, (name, vals) in enumerate(masks):
            y = base + m
            ax.text(-0.15, y + 0.5, name, ha="right", va="center", fontsize=7.5, color=INK)
            for c, v in enumerate(vals):
                ax.add_patch(Rectangle((c + 1, y), 1, 1, facecolor=GREEN if v else PADC, edgecolor="white", linewidth=1.2, alpha=0.8))
                ax.text(c + 1.5, y + 0.5, "1" if v else "0", ha="center", va="center", fontsize=6.8, color="white" if v else INK)
        for s in range(S):
            ax.text(s + 0.5, -0.1, str(s), ha="center", va="bottom", fontsize=6.5, color=MUTED)
        ax.text(S / 2, len(rows) + len(masks) + 0.9, note, ha="center", va="top", fontsize=7.3, color=MUTED)

    # ---- TTS prefix: text [BOS t1 t2 EOS], then delayed codes, then EOS column
    text_ids = ["t₁", "t₂"]
    n = len(text_ids)
    S1 = n + 2 + (T + K - 1) + 1
    text_row = [("BOS", SPC)] + [(t, TXT) for t in text_ids] + [("EOS", SPC)] + [("PAD", PADC)] * (S1 - n - 2)
    aud_rows = []
    for k in range(K):
        cells = [("PAD", PADC)] * S1
        for t in range(T):
            cells[n + 2 + t + k] = (f"a{k}[{t}]", colors_cb[k])
        if k == 0:
            cells[S1 - 1] = ("EOS", SPC)
        aud_rows.append((f"audio cb{k}", cells))
    rows = [("text", text_row)] + aud_rows
    tmask = [0] * (S1 - 1)
    amask = [0] * (S1 - 1)
    for i in range(n + 1, S1 - 1):
        amask[i] = 1
    draw(axes[0], f"(a) TTS prefix (build_tts_sequence; K = {K}, T = {T}, {n} text tokens): S = {n} + 2 + (T + K − 1) + 1 = {S1} steps",
         rows, [("text_mask", tmask), ("audio_mask", amask)],
         "masks index the *target* step (logits at step s predict step s + 1): audio loss from the step that predicts the first delayed column "
         "through the EOS step; no text loss")
    # ---- SLM with monologue: step 0 BOS; text stream at steps 1..T; delayed audio from step 1+lead
    S2 = 1 + max(T, lead + T + K - 1)
    text_row = [("BOS", SPC)] + [("w₁", TXT), ("PAD", PADC), ("w₂", TXT)] + [("PAD", PADC)] * (S2 - 1 - T)
    aud_rows = []
    for k in range(K):
        cells = [("PAD", PADC)] * S2
        for t in range(T):
            cells[1 + lead + t + k] = (f"a{k}[{t}]", colors_cb[k])
        aud_rows.append((f"audio cb{k}", cells))
    rows = [("text", text_row)] + aud_rows
    draw(axes[1], f"(b) speech LM with inner monologue (build_slm_sequence; text_lead = {lead}): S = 1 + max(T, lead + T + K − 1) = {S2} steps",
         rows, [("text_mask", [1] * (S2 - 1)), ("audio_mask", [1] * (S2 - 1))],
         "word w_i sits at the frame where it starts; the text stream runs `lead` steps ahead of the audio of the same frame, so the model "
         "decides the word before it makes the sound; both streams carry loss (the codec-only baseline sets text to PAD and text_mask to 0)")
    axes[1].add_patch(FancyArrowPatch((2.0, 0.5), (1 + lead + 0.5, 1.0), arrowstyle="->", mutation_scale=10, color=ACCENT2, linewidth=1.3,
                                      connectionstyle="arc3,rad=0.4"))
    axes[1].text(S2 + 0.3, 1.0, "red arrow: w₁ and a0[0] belong to the\nsame frame; the word is `lead` steps earlier",
                 ha="left", va="center", fontsize=6.8, color=ACCENT2)
    axes[0].text(S1 + 0.3, 1.0, "the text is a prefix: the model must\nlearn where in the audio each token lands",
                 ha="left", va="center", fontsize=6.8, color=MUTED)
    fig.suptitle("Figure 3. The two stream layouts one AudioLM is trained on; every token's position is fixed by the layout, not learned",
                 fontsize=10.5, color=INK, y=1.0)
    fig.savefig(OUT / "fig_stream_layouts.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_codec_rvq()
    fig_delay_pattern()
    fig_stream_layouts()
    print("wrote", OUT / "fig_codec_rvq.png", OUT / "fig_delay_pattern.png", OUT / "fig_stream_layouts.png")
