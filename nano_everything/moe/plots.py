"""Build modules/09_moe/results.md and its figures from the runs in data/moe/runs (see nano_everything/core/paths.py).

    python -m nano_everything.moe.plots            # after the training chains finish

Produces: loss-vs-steps and loss-vs-time curves, expert-utilization-over-training
heatmaps (aux loss vs none vs aux-free bias), final utilization bars, a token-routing
specialization probe on the active-matched MoE, and a results table. Run it from the repo
root (``OUT`` and ``MD`` are repo-relative). The "Throughput microbenchmark" and "Caveats"
sections of results.md were measured and written by hand; re-running this script rewrites
the file without them, so paste them back.
"""

from __future__ import annotations

import json
import os
import pickle
from collections import Counter, defaultdict

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nano_everything.core.paths import TOKENIZER_VOCAB, data_dir  # noqa: E402

RUNS = str(data_dir("moe") / "runs")
OUT = "modules/09_moe/results"
MD = "modules/09_moe/results.md"
MAIN = ["dense_5k", "moe_active_5k", "moe_total_5k", "moe_deepseek_5k"]
BALANCE = ["moe_active_5k", "moe_noaux_5k", "moe_auxfree_5k"]
UPCYCLE = ["dense_cont_2k", "upcycled_2k"]
LABEL = {
    "dense_5k": "dense (d_ff 1344)", "moe_active_5k": "MoE 8x672 top-2 (active-matched)",
    "moe_total_5k": "MoE 8x168 top-2 (total-matched)", "moe_deepseek_5k": "DeepSeekMoE 8x336 top-2 + 1 shared 672",
    "moe_noaux_5k": "MoE 8x672, no aux loss", "moe_auxfree_5k": "MoE 8x672, aux-free bias (γ=0.001, no aux loss)",
    "dense_cont_2k": "dense, +2k steps from 20k ckpt", "upcycled_2k": "upcycled 8x1344 top-2, +2k steps",
}


def load(run):
    d = os.path.join(RUNS, run)
    if not os.path.exists(os.path.join(d, "final.json")):
        return None
    recs = [json.loads(line) for line in open(os.path.join(d, "metrics.jsonl"))]
    return {"recs": recs, "final": json.load(open(os.path.join(d, "final.json"))),
            "cfg": json.load(open(os.path.join(d, "config.json")))}


def curves(runs, fname, xkey, title):
    plt.figure(figsize=(7, 4.2))
    for r in runs:
        d = load(r)
        if d is None:
            continue
        pts = [(x[xkey] if xkey != "elapsed_min" else x["elapsed_s"] / 60, x["val_loss"]) for x in d["recs"] if "val_loss" in x and x["step"] > 0]
        plt.plot([p[0] for p in pts], [p[1] for p in pts], label=LABEL.get(r, r))
    plt.xlabel("step" if xkey == "step" else "wall-clock minutes (shared GPU, see caveat)")
    plt.ylabel("validation loss (20 batches)")
    plt.title(title)
    plt.ylim(1.2, 3.0)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, fname), dpi=130)
    plt.close()


def utilization_heatmaps(runs, fname):
    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 3.6), squeeze=False)
    for ax, r in zip(axes[0], runs):
        d = load(r)
        if d is None:
            ax.set_title(f"{r} (missing)")
            continue
        steps = [x["step"] for x in d["recs"] if "utilization" in x]
        util = np.array([np.array(x["utilization"])[0] for x in d["recs"] if "utilization" in x])  # layer 0
        im = ax.imshow(util.T, aspect="auto", origin="lower", vmin=0, vmax=max(0.5, util.max()),
                       extent=[steps[0], steps[-1], -0.5, util.shape[1] - 0.5], cmap="magma")
        ax.set_title(LABEL.get(r, r), fontsize=9)
        ax.set_xlabel("step")
        ax.set_ylabel("expert (layer 0)")
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, label="fraction of assignments")
    plt.savefig(os.path.join(OUT, fname), dpi=130, bbox_inches="tight")
    plt.close()


def final_util_bars(runs, fname):
    fig, axes = plt.subplots(1, len(runs), figsize=(4 * len(runs), 3.2), squeeze=False)
    for ax, r in zip(axes[0], runs):
        d = load(r)
        if d is None or "final_utilization" not in d["final"]:
            continue
        u = np.array(d["final"]["final_utilization"])  # (layers, E)
        E = u.shape[1]
        for li in range(u.shape[0]):
            ax.bar(np.arange(E) + li * 0.2 - 0.3, u[li], width=0.2, label=f"layer {li}")
        ax.axhline(1 / E, color="k", ls="--", lw=0.8)
        ax.set_title(LABEL.get(r, r), fontsize=9)
        ax.set_xlabel("expert")
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("fraction of assignments")
    axes[0][0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, fname), dpi=130)
    plt.close()


@torch.no_grad()
def specialization_probe(run="moe_active_5k", layer=0, num_batches=20):
    """Route validation text through the trained MoE; report, per expert, the tokens most
    over-represented relative to their base rate, and the share of whitespace-initial /
    punctuation tokens. Returns markdown lines."""
    from nano_everything.core.modules import get_batch
    from nano_everything.moe.reference import MoEConfig, MoETransformerLM, routing_table
    d = load(run)
    if d is None:
        return ["(run missing)"]
    a = d["cfg"]["args"]
    cfg = MoEConfig(num_experts=a["num_experts"], top_k=a["top_k"], d_ff_expert=a["d_ff_expert"],
                    num_shared=a["num_shared"], d_ff_shared=a["d_ff_shared"] or None)
    model = MoETransformerLM(a["vocab_size"], a["context_length"], a["d_model"], a["num_layers"], a["num_heads"], a["d_ff"], cfg)
    model.load_state_dict(torch.load(os.path.join(RUNS, run, "final.pt"), map_location="cpu", weights_only=False)["model"])
    model.eval()
    vocab = pickle.load(open(TOKENIZER_VOCAB, "rb"))
    val = np.load(data_dir("dlm") / "tinystories_valid_ids.npy", mmap_mode="r")
    torch.manual_seed(0)
    np.random.seed(0)
    per_expert = defaultdict(Counter)
    base = Counter()
    kinds = defaultdict(Counter)
    for _ in range(num_batches):
        x, _ = get_batch(val, 16, 256, "cpu")
        tbl = routing_table(model, x, layer=layer)
        for tok, e in zip(x.reshape(-1).tolist(), tbl.reshape(-1).tolist()):
            per_expert[e][tok] += 1
            base[tok] += 1
            s = vocab[tok].decode("utf-8", errors="replace")
            kind = "space-word" if s.startswith(" ") and s.strip().isalpha() else ("punct" if s.strip() and not s.strip().isalnum() else ("word-piece" if s.isalpha() else "other"))
            kinds[e][kind] += 1
    total = sum(base.values())
    lines = [f"Top-1 routing at layer {layer} of `{run}` over {total:,} validation tokens.", "",
             "| expert | share | space-word | word-piece | punct | most over-represented tokens (lift ≥ 3, count ≥ 20) |",
             "|---|---|---|---|---|---|"]
    for e in sorted(per_expert):
        n = sum(per_expert[e].values())
        lifts = []
        for tok, c in per_expert[e].items():
            if c >= 20:
                lift = (c / n) / (base[tok] / total)
                if lift >= 3:
                    lifts.append((lift, tok))
        top = ", ".join(repr(vocab[t].decode("utf-8", errors="replace")) for _, t in sorted(lifts, reverse=True)[:8])
        k = kinds[e]
        lines.append(f"| {e} | {n / total:.2f} | {k['space-word'] / n:.2f} | {k['word-piece'] / n:.2f} | {k['punct'] / n:.2f} | {top} |")
    return lines


def main():
    os.makedirs(OUT, exist_ok=True)
    curves(MAIN, "val_loss_vs_steps.png", "step", "Validation loss vs steps (5k steps, batch 64)")
    curves(MAIN, "val_loss_vs_time.png", "elapsed_min", "Validation loss vs wall-clock")
    curves(BALANCE, "balance_val_loss.png", "step", "Load balancing variants")
    utilization_heatmaps(BALANCE, "utilization_over_training.png")
    final_util_bars(BALANCE + ["moe_deepseek_5k"], "final_utilization.png")
    curves(UPCYCLE, "upcycling.png", "step", "Upcycling vs continued dense training (from the 20k dense checkpoint)")

    rows = ["| run | total params | active params | final val loss (fixed 100 batches) | train time (min) | tok/s (shared GPU) |",
            "|---|---|---|---|---|---|"]
    for r in MAIN + BALANCE[1:] + UPCYCLE:
        d = load(r)
        if d is None:
            rows.append(f"| {LABEL.get(r, r)} | missing | | | | |")
            continue
        f, p = d["final"], d["final"]["params"]
        rows.append(f"| {LABEL.get(r, r)} | {p['total'] / 1e6:.1f}M | {p['active'] / 1e6:.1f}M | {f['final_val_loss']:.4f} | "
                    f"{f['train_time_s'] / 60:.1f} | {f['tokens_per_sec'] / 1e3:.0f}k |")
    md = ["# MoE tutorial: experimental results", "",
          "All runs: TinyStories, 10k BPE, context 256, batch 64, cosine LR 1e-3 → 1e-4 (continued runs 3e-4 → 3e-5), "
          "AdamW wd 0.01, seed 42, one H200 **shared with two other training jobs**, so wall-clock and tok/s are "
          "indicative only. Final validation loss uses 100 fixed seeded batches (6.4M tokens), identical for every run. "
          "The dense 20k-step base-model checkpoint scores 1.3477 on the same protocol.", "",
          "## Results table", "", *rows, "",
          "## Curves", "",
          "![](results/val_loss_vs_steps.png)", "", "![](results/val_loss_vs_time.png)", "",
          "## Load balancing", "",
          "![](results/balance_val_loss.png)", "", "![](results/utilization_over_training.png)", "",
          "![](results/final_utilization.png)", "",
          "## Upcycling", "", "![](results/upcycling.png)", "",
          "## Specialization probe", "", *specialization_probe(), ""]
    open(MD, "w").write("\n".join(md))
    print("wrote", MD)


if __name__ == "__main__":
    main()
