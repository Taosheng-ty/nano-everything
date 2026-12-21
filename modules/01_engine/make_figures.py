"""Figures for the Module 1 handout (no GPU, no checkpoints; pure matplotlib).

    python modules/01_engine/make_figures.py
    # → modules/01_engine/samples/fig_paged_kv.png, fig_continuous_batching.png, fig_decode_roofline.png

Figure 1 draws paged KV at the test shapes (block size 8): two requests sharing a 16-token
prefix, their block tables, and the physical pool with refcounts, idle-but-cached blocks and
the scratch block. Figure 2 replays the §4 scheduling rule (running first, token budget,
FIFO admission, chunked prefill as a consequence) on four toy requests with a budget of 8
tokens per step. Figure 3 is the decode roofline: arithmetic intensity of one decode step at
Llama-3-8B shapes against batch size, with the H100 ridge point.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "samples"
OUT.mkdir(exist_ok=True)

INK, MUTED, PAPER = "#1f2937", "#9ca3af", "#f8fafc"
BLUE, RED, PURPLE, GREEN, GREY = "#2563eb", "#dc2626", "#7c3aed", "#059669", "#e5e7eb"


# --------------------------------------------------------------------------- #
# Figure 1: paged KV (§2, §6)
# --------------------------------------------------------------------------- #
def fig_paged_kv() -> None:
    P = 8                                   # block size (the tests' BS)
    seq_a = ("A", 21, [3, 0, 5], BLUE)       # 21 tokens → 3 blocks
    seq_b = ("B", 19, [3, 0, 7], RED)        # shares A's first 16 tokens → first two blocks are the same physical ids
    pool_blocks = 12
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    ax.set_xlim(0, 26.5)
    ax.set_ylim(-0.8, 13.8)
    ax.axis("off")

    # left: logical view + block tables
    ax.text(0.2, 13.3, "logical view (per request)", fontsize=10, color=INK, weight="bold")
    y = 12.0
    for name, n, table, color in (seq_a, seq_b):
        ax.text(0.2, y + 0.55, f"request {name}: {n} tokens → ⌈{n}/{P}⌉ = {len(table)} blocks", fontsize=9, color=INK)
        for p in range(n):
            lb, off = divmod(p, P)
            fill = PURPLE if p < 16 else color
            ax.add_patch(Rectangle((0.3 + lb * 3.1 + off * 0.36, y - 0.5), 0.34, 0.45, facecolor=fill, alpha=0.75,
                                   edgecolor="white", linewidth=0.5))
        for lb in range(len(table)):
            ax.text(0.3 + lb * 3.1 + 1.4, y - 0.95, f"logical {lb}", ha="center", fontsize=7.5, color=MUTED)
        ax.text(0.2, y - 1.75, "block_table = " + str(table), fontsize=9, color=INK, family="monospace")
        y -= 3.4
    ax.text(0.2, 5.0, "slot(p) = block_table[p // 8] · 8 + p % 8", fontsize=9, color=INK, family="monospace")
    ax.text(0.2, 4.35, "A, p = 18 → block_table[2] · 8 + 2 = 5 · 8 + 2 = 42", fontsize=9, color=INK, family="monospace")
    ax.text(0.2, 3.2, "purple = the 16-token shared prefix:\ntwo full blocks, chained hashes h₀, h₁ = H(h₀, …)\n"
            "→ one physical copy, ref_count 2 (§6)", fontsize=8.5, color=INK, va="top")
    ax.text(0.2, 1.2, "A's third block holds 5 tokens; a partial block is\nnever hashed and never shared", fontsize=8.5, color=INK, va="top")

    # right: physical pool
    x0 = 12.6
    ax.text(x0 - 0.3, 13.3, f"physical pool: {pool_blocks} blocks × {P} slots (+ scratch), per layer; block id and slot range", fontsize=10, color=INK, weight="bold")
    owner = {3: ("A+B", PURPLE, "← A[0], B[0]   ref 2, hash h₀"), 0: ("A+B", PURPLE, "← A[1], B[1]   ref 2, hash h₁ = H(h₀, …)"),
             5: ("A", BLUE, "← A[2]   ref 1, partial (no hash)"), 7: ("B", RED, "← B[2]   ref 1, partial (no hash)"),
             9: ("idle", GREY, "ref 0, idle but cached (hash kept)"), 10: ("idle", GREY, "ref 0, idle but cached")}
    free = {1, 2, 4, 6, 8, 11}
    filled = {3: 8, 0: 8, 5: 5, 7: 3, 9: 8, 10: 8}
    for b in range(pool_blocks + 1):
        yb = 12.1 - b * 0.92
        is_scratch = b == pool_blocks
        label = f"scratch {b * P}-{b * P + P - 1}" if is_scratch else f"block {b:2d}  {b * P:3d}-{b * P + P - 1:<3d}"
        ax.text(x0 - 0.3, yb + 0.05, label, fontsize=8, color=INK, family="monospace", va="center")
        for s in range(P):
            if is_scratch:
                fc, alpha = "#fde68a", 0.9
            elif b in owner and s < filled[b]:
                fc, alpha = owner[b][1], (0.75 if owner[b][1] != GREY else 1.0)
            else:
                fc, alpha = "white", 1.0
            ax.add_patch(Rectangle((x0 + 3.6 + s * 0.62, yb - 0.25), 0.6, 0.6, facecolor=fc, alpha=alpha,
                                   edgecolor=MUTED if fc == "white" else "white", linewidth=0.6))
        note = ("padding rows of CUDA-graph batches (§10)" if is_scratch else
                owner[b][2] if b in owner else ("free" if b in free else ""))
        ax.text(x0 + 3.6 + P * 0.62 + 0.25, yb + 0.05, note, fontsize=8, color=INK if b in owner else MUTED, va="center")
    ax.text(x0 - 0.3, -0.6, "free_queue (LRU → MRU): [1, 2, 4, 6, 8, 11, 9, 10]: the never-used blocks go first, idle cached blocks last",
            fontsize=8, color=INK)

    fig.savefig(OUT / "fig_paged_kv.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 2: continuous batching with a token budget (§4)
# --------------------------------------------------------------------------- #
def simulate(budget: int, max_seqs: int, requests: list[tuple[int, int, int]]) -> list[list[tuple[str, int]]]:
    """Replay the §4 scheduling rule without a model: ``requests`` = (arrival step, prompt, new tokens).
    Returns per request a list of (state, n) per step; state ∈ {wait, prefill, decode, done}."""
    seqs = [dict(arr=a, prompt=p, new=k, computed=0, tokens=p, out=0, status="pending") for a, p, k in requests]
    running: list[int] = []
    waiting: list[int] = []
    log = [[] for _ in requests]
    step = 0
    while any(s["status"] != "done" for s in seqs):
        for i, s in enumerate(seqs):
            if s["status"] == "pending" and s["arr"] == step:
                s["status"] = "wait"
                waiting.append(i)
        b = budget
        sched: dict[int, int] = {}
        for i in running:                                   # 1. running first
            if b == 0:
                break
            n = min(seqs[i]["tokens"] - seqs[i]["computed"], b)
            sched[i] = n
            b -= n
        while waiting and len(running) < max_seqs and b > 0:  # 2. FIFO admission
            i = waiting.pop(0)
            running.append(i)
            seqs[i]["status"] = "run"
            n = min(seqs[i]["tokens"] - seqs[i]["computed"], b)
            sched[i] = n
            b -= n
        for i, s in enumerate(seqs):
            if i in sched:
                kind = "prefill" if s["computed"] < s["prompt"] else "decode"
                log[i].append((kind, sched[i]))
                s["computed"] += sched[i]
                if s["computed"] == s["tokens"]:             # prompt complete → one new token
                    s["tokens"] += 1
                    s["out"] += 1
                    if s["out"] >= s["new"]:
                        s["status"] = "done"
                        running.remove(i)
            else:
                log[i].append(("wait" if s["status"] in ("wait", "run") else "none", 0))
        step += 1
    return log


def fig_continuous_batching() -> None:
    budget, max_seqs = 8, 3
    requests = [(0, 5, 6), (0, 13, 3), (1, 2, 5), (3, 9, 3)]
    log = simulate(budget, max_seqs, requests)
    steps = len(log[0])
    colors = {"prefill": BLUE, "decode": "#f59e0b", "wait": GREY, "done": "white", "none": "white"}
    fig, ax = plt.subplots(figsize=(12.0, 4.2))
    ax.set_xlim(-3.6, steps + 0.2)
    ax.set_ylim(-1.7, len(requests) + 0.7)
    ax.axis("off")
    for r, (arr, p, k) in enumerate(requests):
        yr = len(requests) - 1 - r
        ax.text(-3.5, yr + 0.5, f"R{r}: prompt {p},\n{k} new, arrives t={arr}", fontsize=8, color=INK, va="center")
        for t, (kind, n) in enumerate(log[r]):
            if kind == "none":
                continue                                     # not arrived yet / already finished: no box
            ax.add_patch(Rectangle((t, yr + 0.08), 0.92, 0.84, facecolor=colors[kind],
                                   alpha=0.8 if kind in ("prefill", "decode") else 1.0,
                                   edgecolor=MUTED if kind in ("wait", "none") else "white", linewidth=0.6,
                                   linestyle="--" if kind == "wait" else "-"))
            if n:
                ax.text(t + 0.46, yr + 0.5, str(n), ha="center", va="center", fontsize=9,
                        color="white" if kind == "prefill" else INK, weight="bold")
            elif kind == "wait":
                ax.text(t + 0.46, yr + 0.5, "wait", ha="center", va="center", fontsize=7, color=MUTED)
    for t in range(steps):
        tot = sum(log[r][t][1] for r in range(len(requests)))
        ax.text(t + 0.46, -0.35, str(tot), ha="center", va="center", fontsize=9, color=INK)
        ax.text(t + 0.46, len(requests) + 0.25, f"t={t}", ha="center", va="center", fontsize=8, color=MUTED)
    ax.text(-3.5, -0.35, f"tokens this step (budget {budget})", fontsize=8, color=INK, va="center")
    ax.plot([0, steps], [-0.05, -0.05], color=INK, lw=0.8)
    handles = [Rectangle((0, 0), 1, 1, facecolor=BLUE, alpha=0.8), Rectangle((0, 0), 1, 1, facecolor="#f59e0b", alpha=0.8),
               Rectangle((0, 0), 1, 1, facecolor=GREY, edgecolor=MUTED, linestyle="--")]
    ax.legend(handles, ["prefill chunk (n prompt tokens)", "decode (1 token)", f"waiting: budget spent or {max_seqs} slots full"],
              loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=3, fontsize=8, frameon=False)
    ax.text(-3.5, -1.0, f"max_num_seqs = {max_seqs}", fontsize=8, color=INK, va="center")
    fig.savefig(OUT / "fig_continuous_batching.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 3: decode roofline at Llama-3-8B shapes (§9)
# --------------------------------------------------------------------------- #
def fig_decode_roofline() -> None:
    n_params, L, H, H_kv, d_h = 8.03e9, 32, 32, 8, 128
    peak_flops, bandwidth = 989e12, 3.35e12          # H100 SXM, dense bf16
    ridge = peak_flops / bandwidth
    weights_bytes = 2 * n_params                      # bf16
    batches = [2 ** i for i in range(0, 11)]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for T, color, ls in ((512, GREEN, "-"), (4096, BLUE, "-"), (32768, RED, "-")):
        kv_tok = 2 * L * H_kv * d_h * 2
        flops_tok = 2 * n_params + 4 * L * T * H * d_h
        inten = [N * flops_tok / (weights_bytes + N * T * kv_tok) for N in batches]
        ax.plot(batches, inten, color=color, ls=ls, lw=1.8, marker="o", ms=3, label=f"context {T:,}, bf16 KV")
        ax.text(batches[-1] * 1.15, inten[-1], f"→ {flops_tok / (T * kv_tok):.0f}", fontsize=8, color=color, va="center")
    T = 4096
    kv_tok = 2 * L * H_kv * d_h * 1
    flops_tok = 2 * n_params + 4 * L * T * H * d_h
    inten = [N * flops_tok / (weights_bytes + N * T * kv_tok) for N in batches]
    ax.plot(batches, inten, color=BLUE, ls="--", lw=1.4, label="context 4,096, FP8 KV (§11)")
    ax.text(batches[-1] * 1.15, inten[-1], f"→ {flops_tok / (T * kv_tok):.0f}", fontsize=8, color=BLUE, va="center")
    ax.axhline(ridge, color=INK, ls=":", lw=1.2)
    ax.text(1.05, ridge * 1.12, f"H100 ridge: 989 TFLOP/s ÷ 3.35 TB/s = {ridge:.0f} FLOP/B (compute-bound above)",
            fontsize=8, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(0.9, 2 ** 10 * 2.2)
    ax.set_ylim(0.7, 700)
    ax.set_xlabel("decode batch size N (sequences per step)", fontsize=9, color=INK)
    ax.set_ylabel("arithmetic intensity  N·F_tok / (W + N·T·b_tok)   [FLOP / byte]", fontsize=9, color=INK)
    ax.set_title("Figure 3. Decode is bandwidth-bound: Llama-3-8B (GQA, 8 KV heads) on one H100.\n"
                 "At batch 1 the step reads 16 GB for 18 GFLOP (1.1 FLOP/B); the KV cache caps the intensity\n"
                 "far below the ridge at long context, which is why cache bytes are the lever, not FLOPs.",
                 fontsize=9, color=INK, loc="left")
    ax.grid(True, which="major", color=GREY, lw=0.6)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    for s in ax.spines.values():
        s.set_color(MUTED)
    fig.savefig(OUT / "fig_decode_roofline.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_paged_kv()
    fig_continuous_batching()
    fig_decode_roofline()
    print("wrote", OUT / "fig_paged_kv.png", OUT / "fig_continuous_batching.png", OUT / "fig_decode_roofline.png")
