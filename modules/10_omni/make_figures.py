"""Figures for the Module 10 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/10_omni/make_figures.py   # → modules/10_omni/samples/fig_tmrope_streams.png, fig_audio_frontend.png

Figure 1 draws how three streams (speech, a picture, text) become one token sequence and what
TMRoPE position ids each token carries, on the exact example ``test_tmrope_mixed_audio_image_text_counter``
checks, plus the audio-with-video interleaving of ``test_av_chunk_layout_is_video_then_audio_per_two_seconds``.
Figure 2 draws the audio front end with its shapes for a 10 s clip, and the token rates of the
real systems next to it.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "samples"
OUT.mkdir(exist_ok=True)

INK, MUTED, PAPER = "#1f2937", "#6b7280", "#f8fafc"
C_TEXT, C_AUDIO, C_IMAGE, C_BOUND, C_VIDEO = "#e5e7eb", "#f59e0b", "#10b981", "#cbd5e1", "#3b82f6"


def _cell(ax, x, y, w, h, color, label, sub=None, fs=7.5, alpha=0.9, lw=0.6):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, alpha=alpha, edgecolor=INK, linewidth=lw))
    ax.text(x + w / 2, y + h * (0.62 if sub else 0.5), label, ha="center", va="center", fontsize=fs, color=INK)
    if sub:
        ax.text(x + w / 2, y + h * 0.25, sub, ha="center", va="center", fontsize=fs - 1.5, color=INK, family="monospace")


def fig_tmrope_streams() -> None:
    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.45)

    # ---- panel A: audio + image + text → one sequence, with (t, h, w) ids ------------------- #
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(-0.3, 15.6)
    ax.set_ylim(-3.2, 4.3)
    ax.axis("off")
    # the token sequence of the test: 9 <as> a a a <ae> <vs> 6 image pads (2×3) <ve> 5
    toks = [("9", C_TEXT), ("<as>", C_BOUND)] + [("a", C_AUDIO)] * 3 + [("<ae>", C_BOUND), ("<vs>", C_BOUND)] \
        + [("i", C_IMAGE)] * 6 + [("<ve>", C_BOUND), ("5", C_TEXT)]
    t_ids = [0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 7, 7, 7, 10, 11]
    h_ids = [0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 8, 8, 8, 10, 11]
    w_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 7, 8, 9, 10, 11]
    for j, (lab, col) in enumerate(toks):
        _cell(ax, j, 0.0, 1.0, 0.9, col, lab, fs=8)
    for row, (name, ids) in enumerate([("t", t_ids), ("h", h_ids), ("w", w_ids)]):
        y = -0.55 - 0.5 * row
        ax.text(-0.15, y, name, ha="right", va="center", fontsize=8.5, color=INK, family="monospace")
        for j, v in enumerate(ids):
            same = (t_ids[j] == h_ids[j] == w_ids[j])
            ax.text(j + 0.5, y, str(v), ha="center", va="center", fontsize=8, family="monospace",
                    color=MUTED if same else INK, fontweight="normal" if same else "bold")
    ax.text(7.5, -2.3, "position ids (temporal, height, width); bold where the three streams differ. "
            "Audio: +1 per token (40 ms each). Image: t constant, h / w = grid row / column. "
            "Text after a block resumes at max + 1 (7 + 3 = 10).",
            ha="center", va="center", fontsize=8, color=INK, wrap=True)
    # sources above: waveform → encoder, picture → ViT+merger, text
    ax.add_patch(FancyBboxPatch((1.2, 2.3), 4.0, 1.6, boxstyle="round,pad=0.05", facecolor=C_AUDIO, alpha=0.25, edgecolor=INK))
    ax.text(3.2, 3.55, "speech: 120 ms of 16 kHz audio", ha="center", fontsize=8.5, color=INK)
    ax.text(3.2, 3.05, "log-mel (T=12, 80) → AudioEncoder → 3 tokens of 512", ha="center", fontsize=7.5, color=INK, family="monospace")
    ax.text(3.2, 2.6, "one token per 40 ms = one temporal id", ha="center", fontsize=7.5, color=MUTED)
    ax.add_patch(FancyBboxPatch((6.9, 2.3), 5.4, 1.6, boxstyle="round,pad=0.05", facecolor=C_IMAGE, alpha=0.25, edgecolor=INK))
    ax.text(9.6, 3.55, "picture: ViT patches → 2×2 merger → merged grid 2×3", ha="center", fontsize=8.5, color=INK)
    for r in range(2):
        for c in range(3):
            ax.add_patch(Rectangle((8.0 + c * 0.55, 2.45 + (1 - r) * 0.45), 0.5, 0.4, facecolor=C_IMAGE, alpha=0.8, edgecolor=INK, linewidth=0.5))
            ax.text(8.25 + c * 0.55, 2.65 + (1 - r) * 0.45, f"{r},{c}", ha="center", va="center", fontsize=6.5, family="monospace")
    ax.text(10.9, 2.9, "token j: h = c + j // 3\n          w = c + j % 3", ha="center", va="center", fontsize=7.5, family="monospace", color=INK)
    ax.add_patch(FancyBboxPatch((13.1, 2.3), 2.2, 1.6, boxstyle="round,pad=0.05", facecolor=C_TEXT, alpha=0.6, edgecolor=INK))
    ax.text(14.2, 3.3, "text / prompt", ha="center", fontsize=8.5, color=INK)
    ax.text(14.2, 2.75, "(c, c, c), c += 1", ha="center", fontsize=7.5, family="monospace", color=INK)
    for x0, x1 in [(3.2, 3.5), (9.6, 10.0), (14.2, 14.5)]:
        ax.add_patch(FancyArrowPatch((x0, 2.3), (x1, 1.0), arrowstyle="->", mutation_scale=12, color=INK, lw=1.0))
    ax.text(6.6, 1.3, "scatter at the pad tokens, then one causal LM forward", fontsize=8, color=MUTED, ha="center")
    ax.set_title("(a) three streams, one sequence: the boundary tokens are text, the pads are overwritten by encoder output",
                 fontsize=9.5, loc="left", color=INK)

    # ---- panel B: video with audio, 2 s chunks, shared temporal ids -------------------------- #
    ax = fig.add_subplot(gs[1])
    ax.set_xlim(-0.3, 15.6)
    ax.set_ylim(-2.6, 3.4)
    ax.axis("off")
    # toy clock: 2 audio tokens per second, 1 frame per second (1×2 grid), chunks of 2 s — the av_chunk test
    tps, fps = 2, 1.0
    layout = [("video", 0), ("video", 1), ("audio", 0), ("audio", 1), ("audio", 2), ("audio", 3),
              ("video", 2), ("video", 3), ("audio", 4), ("audio", 5)]
    # timeline
    for s in range(7):
        x = 0.6 + s * 2.0
        ax.plot([x, x], [2.2, 2.45], color=INK, lw=0.8)
        ax.text(x, 2.6, f"{s} s", ha="center", fontsize=7.5, color=INK)
    ax.plot([0.6, 12.6], [2.2, 2.2], color=INK, lw=0.8)
    for k in range(4):
        x = 0.6 + k / fps * 2.0
        ax.add_patch(Rectangle((x + 0.05, 1.55), 0.9, 0.5, facecolor=C_VIDEO, alpha=0.8, edgecolor=INK, lw=0.5))
        ax.text(x + 0.5, 1.8, f"frame {k}", ha="center", va="center", fontsize=7, color="white")
    for i in range(6):
        x = 0.6 + i / tps * 2.0
        ax.add_patch(Rectangle((x + 0.05, 0.95), 0.9, 0.5, facecolor=C_AUDIO, alpha=0.8, edgecolor=INK, lw=0.5))
        ax.text(x + 0.5, 1.2, f"a{i}", ha="center", va="center", fontsize=7, color=INK)
    for x in (0.6, 4.6, 8.6):
        ax.plot([x, x], [0.8, 2.2], color=INK, lw=1.0, ls="--")
    ax.text(2.6, 0.6, "chunk 0 (0–2 s)", ha="center", fontsize=7.5, color=MUTED)
    ax.text(6.6, 0.6, "chunk 1 (2–4 s)", ha="center", fontsize=7.5, color=MUTED)
    ax.text(13.3, 1.8, "video 1 fps, grid 1×2", fontsize=7.5, color=C_VIDEO, va="center")
    ax.text(13.3, 1.2, "audio 2 tokens / s", fontsize=7.5, color="#b45309", va="center")
    # the sequence and its temporal ids (c = 0)
    x = 0.6
    for kind, idx in layout:
        if kind == "video":
            t = idx * tps / fps
            for col in range(2):
                _cell(ax, x, -0.9, 0.6, 0.6, C_VIDEO, f"f{idx}", fs=7, alpha=0.8)
                ax.text(x + 0.3, -1.25, f"{int(t)}", ha="center", fontsize=7.5, family="monospace", color=INK, fontweight="bold")
                ax.text(x + 0.3, -1.6, f"{0},{col}", ha="center", fontsize=6.5, family="monospace", color=MUTED)
                x += 0.6
        else:
            _cell(ax, x, -0.9, 0.6, 0.6, C_AUDIO, f"a{idx}", fs=7, alpha=0.8)
            ax.text(x + 0.3, -1.25, f"{idx}", ha="center", fontsize=7.5, family="monospace", color=INK, fontweight="bold")
            ax.text(x + 0.3, -1.6, f"{idx},{idx}", ha="center", fontsize=6.5, family="monospace", color=MUTED)
            x += 0.6
    ax.text(-0.15, -0.6, "sequence", ha="right", va="center", fontsize=8, color=INK)
    ax.text(-0.15, -1.25, "t", ha="right", va="center", fontsize=8, color=INK, family="monospace")
    ax.text(-0.15, -1.6, "h,w", ha="right", va="center", fontsize=8, color=INK, family="monospace")
    ax.text(x + 0.3, -0.6, "→ text resumes at max + 1 = 7", fontsize=7.5, color=INK, va="center")
    ax.text(7.5, -2.3, "frame k sits at t = c + floor(k · tokens_per_second / fps); audio token i at t = c + i; both from the same c. "
            "frame 1 and a2 (both at 1 s) share t = 2 although four tokens apart in the sequence.",
            ha="center", va="center", fontsize=8, color=INK)
    ax.set_title("(b) video with audio: 2-second chunks, frames first, then the audio tokens of the same chunk; "
                 "synchronous tokens share a temporal id", fontsize=9.5, loc="left", color=INK)
    fig.suptitle("Figure 1. TMRoPE: three streams become one token sequence on one 40 ms clock", fontsize=11, color=INK, y=0.97)
    fig.savefig(OUT / "fig_tmrope_streams.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_audio_frontend() -> None:
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.set_xlim(0, 26)
    ax.set_ylim(-3.6, 4.2)
    ax.axis("off")
    boxes = [
        ("waveform", "(160,000,)\n16 kHz, 10 s", C_TEXT),
        ("log-mel\n25 ms / 10 ms", "(1001, 80)\n100 frames/s", C_AUDIO),
        ("conv1 3×3 s2\n+ SiLU", "(64, 501, 40)", C_AUDIO),
        ("conv2 3×3 s2\n+ SiLU", "(64, 251, 20)", C_AUDIO),
        ("flatten +\nLinear 1280→384", "(251, 384)\n25 tokens/s", C_AUDIO),
        ("8 bidirectional\nblocks d=384", "(251, 384)\nkey-padding mask", C_AUDIO),
        ("RMSNorm", "(251, 384)", C_AUDIO),
        ("Linear\n384→512", "(251, 512)\nLM width", C_IMAGE),
    ]
    w, gap, y, h = 2.6, 0.55, 1.2, 1.9
    xs = []
    for i, (lab, sub, col) in enumerate(boxes):
        x = 0.4 + i * (w + gap)
        xs.append(x)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", facecolor=col, alpha=0.35 if col != C_TEXT else 0.8, edgecolor=INK, lw=0.8))
        ax.text(x + w / 2, y + h * 0.68, lab, ha="center", va="center", fontsize=8, color=INK)
        ax.text(x + w / 2, y + h * 0.22, sub, ha="center", va="center", fontsize=7, color=INK, family="monospace")
        if i:
            ax.add_patch(FancyArrowPatch((x - gap + 0.05, y + h / 2), (x - 0.05, y + h / 2), arrowstyle="->", mutation_scale=10, color=INK, lw=0.9))
    # brackets: what is copied from Module 6, what is fresh
    x0, x1 = xs[2], xs[6] + w
    ax.plot([x0, x0, x1, x1], [y + h + 0.25, y + h + 0.45, y + h + 0.45, y + h + 0.25], color=INK, lw=0.9)
    ax.text((x0 + x1) / 2, y + h + 0.6, "copied from Module 6's ASR encoder (stem + blocks + norm, 19.4M)  —  AudioEncoder.load_asr", ha="center", fontsize=8, color=INK)
    x0, x1 = xs[7], xs[7] + w
    ax.plot([x0, x0, x1, x1], [y + h + 0.25, y + h + 0.45, y + h + 0.45, y + h + 0.25], color=INK, lw=0.9)
    ax.text((x0 + x1) / 2, y + h + 0.6, "fresh projector (0.2M)", ha="center", fontsize=8, color=INK)
    ax.text(xs[1] + w / 2, y - 0.35, "T = 1 + N / 160", ha="center", fontsize=7.5, family="monospace", color=MUTED)
    ax.text(xs[3] + w / 2, y - 0.35, "T' = ceil(ceil(T/2)/2)", ha="center", fontsize=7.5, family="monospace", color=MUTED)
    ax.text(xs[7] + w / 2, y - 0.35, "→ 251 × <|audio_pad|>", ha="center", fontsize=7.5, family="monospace", color=MUTED)
    # padding mask note
    ax.text(xs[2] + w / 2, y - 0.75, "input frames ≥ len zeroed", ha="center", fontsize=7, color="#b45309")
    ax.text(xs[3] + w / 2, y - 1.05, "input frames ≥ ceil(len/2) zeroed", ha="center", fontsize=7, color="#b45309")
    # token-rate strip of the real systems
    rows = [
        ("Whisper (2022)", "80-ch mel, 100 Hz → Conv1d s1, Conv1d s2", "50 Hz", "20 ms", 1500, "30 s window = 1500 positions"),
        ("Qwen2-Audio / Qwen2.5-Omni", "Whisper-large-v3 (128-ch mel) + avg-pool s2", "25 Hz", "40 ms", 750, "one temporal id = one token"),
        ("this module (Module 6 stem)", "80-ch mel, 100 Hz → two Conv2d s2", "25 Hz", "40 ms", 751, "10 s = 251 tokens"),
        ("Qwen3-Omni AuT / Moshi's Mimi", "Conv2d ×8 downsampling / codec", "12.5 Hz", "80 ms", 375, "half the context per second"),
    ]
    ax.text(0.4, -1.35, "tokens the LM pays per 30 s of speech", fontsize=8.5, color=INK, fontweight="bold")
    for r, (name, how, rate, ms, n, note) in enumerate(rows):
        yy = -1.85 - 0.45 * r
        ax.text(0.4, yy, name, fontsize=7.5, color=INK, va="center")
        ax.text(6.2, yy, how, fontsize=7.5, color=MUTED, va="center")
        ax.text(14.4, yy, f"{rate:>7s}  {ms:>5s}/token", fontsize=7.5, color=INK, va="center", family="monospace")
        ax.add_patch(Rectangle((19.0, yy - 0.16), n / 1500 * 5.0, 0.32, facecolor=C_AUDIO if "module" not in name else C_IMAGE, alpha=0.8, edgecolor=INK, lw=0.4))
        ax.text(19.1 + n / 1500 * 5.0, yy, f"{n}", fontsize=7.5, color=INK, va="center", family="monospace")
    ax.text(19.0, -1.35, "0", fontsize=7, color=MUTED, ha="center")
    ax.text(24.0, -1.35, "1500 tokens", fontsize=7, color=MUTED, ha="center")
    ax.set_title("Figure 2. The audio front end with its shapes for a 10 s clip (top) and the token rate of the real encoders (bottom)",
                 fontsize=10.5, loc="left", color=INK, pad=10)
    fig.savefig(OUT / "fig_audio_frontend.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_tmrope_streams()
    fig_audio_frontend()
    print("wrote", OUT / "fig_tmrope_streams.png", OUT / "fig_audio_frontend.png")
