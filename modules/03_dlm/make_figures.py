"""Figures for the Module 3 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/03_dlm/make_figures.py   # → modules/03_dlm/samples/fig_forward_reverse.png,
                                            #   fig_loss_weight.png, fig_sampling_cost.png

Figure 1 draws the forward (masking) process at five noise levels and the reverse
(unmasking) process twice: all positions at once in 5 steps, and semi-autoregressively in
2 blocks of 5 steps, colouring every position by the step that revealed it. Figure 2 is the
loss-weight curve 1/t against the expected number of masked tokens n·t: their product is
constant, which is the cancellation behind the ELBO. Figure 3 is the §4 accounting problem
as a plot: FLOPs per generated token for the diffusion sampler against the step count at
LLaDA-8B shapes, with the autoregressive KV-cache decode as the horizontal line.
"""
from __future__ import annotations

import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "samples"
OUT.mkdir(exist_ok=True)

INK, MUTED, ACCENT, ACCENT2, PAPER = "#1f2937", "#9ca3af", "#2563eb", "#dc2626", "#f8fafc"
MASK_GREY, PROMPT_GREEN = "#d1d5db", "#86efac"

# LLaDA-8B shapes (Nie et al. 2025, Table 1): the constants of the §4 written problem
L_LAYERS, D_MODEL, D_FF, VOCAB = 32, 4096, 12288, 126_464
N_BLOCKS = L_LAYERS * (4 * D_MODEL**2 + 3 * D_MODEL * D_FF)     # 6.98e9
N_HEAD = VOCAB * D_MODEL                                        # 0.52e9
N_USED = N_BLOCKS + N_HEAD                                       # 7.50e9 (the embedding lookup is free)
HBM_BYTES_PER_S, DENSE_FLOP_PER_S = 3.35e12, 989e12              # H100 SXM, bf16


def unmask_schedule(num_masked: int, steps: int) -> list[int]:
    base, rem = divmod(num_masked, steps)
    return [base + (1 if s < rem else 0) for s in range(steps)]


def fig_forward_reverse() -> None:
    rng = np.random.default_rng(3)
    T, P = 24, 4                                   # positions, prompt length
    u = rng.random(T)                              # one uniform per position: masked at t iff u < t
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    fig = plt.figure(figsize=(11, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[6, 11], hspace=0.45, wspace=0.25)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]

    # --- panel A: forward process -----------------------------------------------------
    ax = axes[0]
    for r, t in enumerate(levels):
        for i in range(T):
            if i < P:
                color = PROMPT_GREEN
            elif u[i] < t:
                color = MASK_GREY
            else:
                color = ACCENT
            ax.add_patch(Rectangle((i, r), 1, 1, facecolor=color, edgecolor="white", linewidth=0.6))
    ax.set_xlim(0, T)
    ax.set_ylim(len(levels), 0)
    ax.set_yticks([r + 0.5 for r in range(len(levels))])
    ax.set_yticklabels([f"t = {t:.2f}" for t in levels], fontsize=8)
    ax.set_xticks([])
    ax.set_aspect("equal")
    ax.set_title("forward process  q(x_t | x_0)", fontsize=10, color=INK)
    ax.set_xlabel("position i  (prompt tokens never masked)", fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)

    # --- panels B, C: reverse process, coloured by the step that revealed each position --
    def reverse(block_length: int | None, steps: int) -> np.ndarray:
        """Return reveal_step[i] (0-based step index, -1 for prompt) using a random
        'confidence' order: the schematic shows the schedule, not a trained model."""
        masked = list(range(P, T))
        blk = len(masked) if block_length is None else block_length
        blocks = [masked[i:i + blk] for i in range(0, len(masked), blk)]
        reveal = np.full(T, -1)
        step = 0
        for cols in blocks:
            order = list(rng.permutation(cols))
            for k in unmask_schedule(len(cols), steps):
                for _ in range(k):
                    reveal[order.pop()] = step
                step += 1
        return reveal

    variants = [(None, 5, "all at once: 5 steps, 4 tokens per step"),
                (10, 5, "semi-autoregressive: 2 blocks of 10, 5 steps each (2 tokens per step)")]
    for ax, (bl, steps, title) in zip(axes[1:], variants):
        reveal = reverse(bl, steps)
        n_steps = int(reveal.max()) + 1
        cmap = plt.get_cmap("viridis", n_steps)
        for r in range(n_steps + 1):              # row r = state after r steps
            for i in range(T):
                if i < P:
                    color = PROMPT_GREEN
                elif reveal[i] < r:
                    color = cmap(reveal[i])
                else:
                    color = MASK_GREY
                ax.add_patch(Rectangle((i, r), 1, 1, facecolor=color, edgecolor="white", linewidth=0.6))
        if bl is not None:
            for b in range(1, (T - P) // bl):
                ax.plot([P + b * bl, P + b * bl], [0, n_steps + 1], color=INK, linewidth=1.2, linestyle="--")
        ax.set_xlim(0, T)
        ax.set_ylim(n_steps + 1, 0)
        ax.set_yticks([r + 0.5 for r in range(n_steps + 1)])
        ax.set_yticklabels(["start"] + [f"step {r}" for r in range(1, n_steps + 1)], fontsize=7)
        ax.set_xticks([])
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[2].set_xlabel("position i  (dashed = block boundary; colour = step that revealed the token)", fontsize=8)
    handles = [Patch(facecolor=PROMPT_GREEN, label="prompt (kept)"), Patch(facecolor=ACCENT, label="clean token"),
               Patch(facecolor=MASK_GREY, label="[MASK]")]
    axes[0].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, fontsize=7.5, frameon=False)
    fig.suptitle("Figure 1. Masking is the noise: the forward process masks each token independently with probability t;\n"
                 "the reverse process reveals k_s tokens per step and never touches the prompt", fontsize=10.5, color=INK, y=0.98)
    fig.savefig(OUT / "fig_forward_reverse.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_loss_weight() -> None:
    n, eps, B = 256, 1e-3, 8
    t = np.linspace(eps, 1.0, 2000)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(t, 1 / t, color=ACCENT2, linewidth=2.0, label="loss weight 1 / t")
    ax.plot(t, n * t, color=ACCENT, linewidth=2.0, label=f"expected masked tokens n·t  (n = {n})")
    ax.plot(t, np.full_like(t, n), color=INK, linewidth=1.4, linestyle="--", label="their product n·t · 1/t = n")
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.5, 2000)
    ax.set_xlabel("mask ratio t", fontsize=9)
    ax.set_ylabel("value (log scale)", fontsize=9)
    ax.axvline(eps, color=MUTED, linewidth=1.0)
    ax.text(eps + 0.01, 1200, f"eps = {eps:g}: 1/t clamped at {1 / eps:.0f}", fontsize=7.5, color=MUTED, va="top")
    u = 0.37
    strat = (u + np.arange(B) / B) % 1.0
    ax.scatter(strat, np.full(B, 0.7), marker="|", s=160, color=INK, zorder=5,
               label=f"one low-discrepancy batch, B = {B}: (u + b/B) mod 1")
    ax.legend(fontsize=7.5, loc="upper right", frameon=False)
    ax.set_title("Figure 2. The 1/t weight against the number of tokens it multiplies", fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(OUT / "fig_loss_weight.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def forward_flops(seq: int) -> float:
    """FLOPs of one denoiser forward over ``seq`` tokens: 2·N per token plus attention 4·L·S²·d."""
    return 2 * N_USED * seq + 4 * L_LAYERS * seq**2 * D_MODEL


def fig_sampling_cost() -> None:
    G = 256
    steps = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256])
    f_seq = forward_flops(G)
    dlm = steps * f_seq / G
    ar = 2 * N_USED + 4 * L_LAYERS * (G / 2) * D_MODEL      # one token attending over a half-full cache
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"wspace": 0.3})

    ax = axes[0]
    ax.plot(steps, dlm / 1e12, "o-", color=ACCENT, label="diffusion, G = 256 tokens")
    ax.plot(steps, 2 * dlm / 1e12, "s--", color=ACCENT2, label="diffusion + classifier-free guidance (two forwards)")
    ax.axhline(ar / 1e12, color=INK, linestyle=":", linewidth=1.6, label="autoregressive with a KV cache")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(steps)
    ax.set_xticklabels([str(s) for s in steps])
    ax.set_xlabel("total denoising steps", fontsize=9)
    ax.set_ylabel("TFLOPs per generated token", fontsize=9)
    ax.set_title("arithmetic per generated token at LLaDA-8B shapes", fontsize=9.5, color=INK, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.annotate(f"steps = G: {dlm[-1] / 1e12:.1f} TFLOPs per token,\n{dlm[-1] / ar:.0f}× the AR decoder", xy=(256, dlm[-1] / 1e12),
                xytext=(24, 0.04), fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="->", color=MUTED))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[1]
    seq = np.arange(1, 1025)
    t_weights = 2 * N_USED / HBM_BYTES_PER_S * 1e3                         # ms to stream the bf16 weights once
    t_compute = forward_flops(seq) / DENSE_FLOP_PER_S * 1e3                # ms of dense bf16 arithmetic
    ax.plot(seq, np.full_like(seq, t_weights, dtype=float), color=INK, linestyle=":", linewidth=1.6,
            label=f"weight read, {2 * N_USED / 1e9:.0f} GB at {HBM_BYTES_PER_S / 1e12:.2f} TB/s")
    ax.plot(seq, t_compute, color=ACCENT, linewidth=2.0, label=f"arithmetic at {DENSE_FLOP_PER_S / 1e12:.0f} TFLOP/s")
    ax.plot(seq, np.maximum(t_compute, t_weights), color=ACCENT2, linewidth=1.2, linestyle="--", label="roofline floor = max of the two")
    s_star = DENSE_FLOP_PER_S / HBM_BYTES_PER_S
    ax.axvline(s_star, color=MUTED, linewidth=1.0)
    ax.text(s_star * 1.05, 1.0, f"S* ≈ {s_star:.0f} tokens:\nintensity S FLOP/byte\nmeets the machine balance", fontsize=7.5, color=MUTED)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("tokens in one forward pass S", fontsize=9)
    ax.set_ylabel("time floor of one forward pass, ms (batch 1)", fontsize=9)
    ax.set_title("one denoising step costs the same as one AR step until S ≈ 300", fontsize=9.5, color=INK, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.suptitle("Figure 3. Sampling cost of a masked diffusion LM against an autoregressive decoder with a KV cache "
                 "(LLaDA-8B: 32 layers, d 4096, d_ff 12288, vocab 126k; H100 SXM numbers)", fontsize=10, color=INK, y=1.02)
    fig.savefig(OUT / "fig_sampling_cost.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_forward_reverse()
    fig_loss_weight()
    fig_sampling_cost()
    print("wrote", OUT / "fig_forward_reverse.png", OUT / "fig_loss_weight.png", OUT / "fig_sampling_cost.png")
    print(f"N_blocks {N_BLOCKS / 1e9:.3f}e9  N_head {N_HEAD / 1e9:.3f}e9  N_used {N_USED / 1e9:.3f}e9  "
          f"F(256) {forward_flops(256) / 1e12:.3f} TFLOPs  AR/token {(2 * N_USED + 4 * L_LAYERS * 128 * D_MODEL) / 1e9:.2f} GFLOPs")
