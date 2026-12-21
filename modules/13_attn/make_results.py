"""Build ``modules/13_attn/results.md`` and its figures from the Module 13 runs.

Reads ``data/attn/runs/<run>/{metrics.jsonl,final.json,config.json}`` for the matched runs
(mha, gqa, mla, swa, gdn, hybrid), the conversion pair (gqa_uptrain, mha_cont) and
``data/attn/runs/bench.json`` from ``python -m nano_everything.attn.train bench``; writes

  modules/13_attn/results/val_loss_vs_steps.png      training curves, one colour per variant
  modules/13_attn/results/length_extrapolation.png   val loss at 256 / 512 / 1024 context per variant
  modules/13_attn/results/decode_speed.png           ms per cached decode step at batch 1 and 64
  modules/13_attn/results/conversion.png             MHA → GQA mean-pooled conversion: uptraining vs continued MHA
  modules/13_attn/results/cache_vs_context.png       (shared with make_showcase.py)
  modules/13_attn/results.md                         the tables

    python modules/13_attn/make_results.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_showcase import LABEL, SERIES, render_cache_figure  # noqa: E402

from nano_everything.attn.reference import AttnConfig, cache_bytes  # noqa: E402
from nano_everything.core.paths import data_dir  # noqa: E402

OUT = ROOT / "modules" / "13_attn" / "results"
RUNS = data_dir("attn") / "runs"
ORDER = ["mha", "gqa", "mla", "swa", "gdn", "hybrid"]
BG, FG, DIMC, GRID = "#0e1116", "#efefef", "#9c9c9c", "#232a36"


def style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color("#3a4150")
    ax.tick_params(colors=DIMC, labelsize=9)
    ax.grid(True, color=GRID, lw=0.6)
    if title:
        ax.set_title(title, color=FG, fontsize=11)
    if xlabel:
        ax.set_xlabel(xlabel, color=FG)
    if ylabel:
        ax.set_ylabel(ylabel, color=FG)


def load_run(name):
    d = RUNS / name
    if not (d / "final.json").exists():
        return None
    rows = [json.loads(line) for line in open(d / "metrics.jsonl")]
    return {"final": json.load(open(d / "final.json")), "cfg": json.load(open(d / "config.json")), "rows": rows}


def fig_curves(runs):
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=130, facecolor=BG)
    ends = []
    for v in ORDER:
        if v not in runs:
            continue
        xs = [r["step"] for r in runs[v]["rows"] if "val_loss" in r and r["step"] >= 500]
        ys = [r["val_loss"] for r in runs[v]["rows"] if "val_loss" in r and r["step"] >= 500]
        ax.plot(xs, ys, color=SERIES[v], lw=2)
        ends.append((runs[v]["final"]["val_loss"], v, xs[-1], ys[-1]))
    # direct labels at the line ends, pushed apart so the (converging) curves stay readable
    ends.sort()
    gap, ylab = 0.045, []
    for i, (fv, v, x, y) in enumerate(ends):
        ylab.append(y if i == 0 else max(y, ylab[-1] + gap))
    for (fv, v, x, y), yl in zip(ends, ylab):
        ax.annotate(f"{v} {fv:.3f}", (x, y), xytext=(x + 250, yl), textcoords="data", color=SERIES[v], fontsize=9,
                    va="center", fontweight="bold", arrowprops=dict(arrowstyle="-", color=SERIES[v], lw=0.8))
    style(ax, "validation loss during training (20 random batches every 250 steps; final = fixed 1.6M-token eval)",
          "step", "val loss (nats/token)")
    ax.set_xlim(500, max(r["final"]["steps"] for r in runs.values()) * 1.22)
    fig.tight_layout()
    fig.savefig(OUT / "val_loss_vs_steps.png", facecolor=BG)
    plt.close(fig)


def fig_extrapolation(runs):
    vs = [v for v in ORDER if v in runs]
    ctxs = [256, 512, 1024]
    fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=130, facecolor=BG)
    w = 0.26
    top = max(runs[v]["final"].get(k, 0) for v in vs for k in ("val_loss", "val_loss_ctx512", "val_loss_ctx1024")) * 1.1
    for j, c in enumerate(ctxs):
        key = "val_loss" if c == 256 else f"val_loss_ctx{c}"
        ys = [runs[v]["final"].get(key, np.nan) for v in vs]
        xs = np.arange(len(vs)) + (j - 1) * w
        bars = ax.bar(xs, ys, width=w - 0.03, color=[SERIES[v] for v in vs], alpha=[0.45, 0.75, 1.0][j], label=f"context {c}")
        for b, y in zip(bars, ys):
            if np.isfinite(y):
                ax.text(b.get_x() + b.get_width() / 2, y + 0.02, f"{y:.2f}", ha="center", va="bottom", color=FG, fontsize=7)
    ax.set_xticks(np.arange(len(vs)))
    ax.set_xticklabels([v for v in vs], color=FG)
    ax.set_ylim(1.2, top)
    leg = ax.legend(facecolor=BG, edgecolor="#3a4150", labelcolor=FG, fontsize=8, title="(shade = context)", title_fontsize=8)
    leg.get_title().set_color(DIMC)
    style(ax, "trained at context 256, evaluated at 256 / 512 / 1024 (same number of tokens)", None, "val loss (nats/token)")
    fig.tight_layout()
    fig.savefig(OUT / "length_extrapolation.png", facecolor=BG)
    plt.close(fig)


def fig_decode(bench):
    vs = [v for v in ORDER if v in bench]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=130, facecolor=BG)
    for ax, b in zip(axes, ("1", "64")):
        ys = [bench[v][b]["ms_per_step"] for v in vs]
        bars = ax.barh(vs, ys, color=[SERIES[v] for v in vs], height=0.6)
        for bar, y, v in zip(bars, ys, vs):
            ax.text(y + max(ys) * 0.01, bar.get_y() + bar.get_height() / 2, f"{y:.2f} ms  ({bench[v][b]['tok_per_s']:,.0f} tok/s)",
                    va="center", color=FG, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, max(ys) * 1.6)
        style(ax, f"batch {b}: ms per cached decode step", "ms / step")
        ax.tick_params(axis="y", colors=FG)
    fig.tight_layout()
    fig.savefig(OUT / "decode_speed.png", facecolor=BG)
    plt.close(fig)


def fig_conversion(runs):
    fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=130, facecolor=BG)
    for name, col in (("mha_cont", SERIES["mha"]), ("gqa_uptrain", SERIES["gqa"])):
        if name not in runs:
            continue
        rows = runs[name]["rows"]
        xs = [r["step"] for r in rows if "val_loss" in r]
        ys = [r["val_loss"] for r in rows if "val_loss" in r]
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=3)
        ax.annotate(f"{name} → {runs[name]['final']['val_loss']:.3f}", (xs[-1], ys[-1]), xytext=(6, 0),
                    textcoords="offset points", color=col, fontsize=9, va="center", fontweight="bold")
    style(ax, "base MHA checkpoint (20k steps) → GQA-4 by mean-pooling KV heads, then 1k uptraining steps",
          "step (−1 = right after conversion, before any training)", "val loss (nats/token)")
    ax.set_xlim(-60, 1250)
    fig.tight_layout()
    fig.savefig(OUT / "conversion.png", facecolor=BG)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {v: r for v in ORDER + ["gqa_uptrain", "mha_cont"] if (r := load_run(v)) is not None}
    bench = json.load(open(RUNS / "bench.json")) if (RUNS / "bench.json").exists() else {}
    matched = [v for v in ORDER if v in runs]
    fig_curves({v: runs[v] for v in matched})
    fig_extrapolation({v: runs[v] for v in matched})
    if bench:
        fig_decode(bench)
    fig_conversion(runs)
    metas = {}
    for v in matched:
        cfg = AttnConfig(**runs[v]["cfg"]["cfg"])
        a = runs[v]["cfg"]["args"]
        metas[v] = {"val_loss": runs[v]["final"]["val_loss"], "bpt": cache_bytes(cfg, a["num_layers"], a["d_model"], 256) / 256,
                    "cache_fn": (lambda n, cfg=cfg, a=a: cache_bytes(cfg, a["num_layers"], a["d_model"], n))}
    render_cache_figure({v: metas[v] for v in metas if v in SERIES}, OUT / "cache_vs_context.png")

    L = ["# Attention variants: experimental results", "",
         "All matched runs: TinyStories, 10k BPE, context 256, batch 64, 10k steps (164M tokens), cosine LR 1e-3 → 1e-4 "
         "(500 warmup), AdamW (β 0.9/0.95, wd 0.01), fp32, seed 42, one H200 (shared host, so tok/s are indicative). Only "
         "`layer.attn` differs; embeddings, FFNs and depth are the base model's. Validation loss uses a fixed seeded set of "
         "windows holding 1.6M tokens, identical for every run and every context length. Decode speed is the eager-PyTorch "
         "cached loop in `nano_everything.attn.reference.generate` (prefill 128 random tokens, 128 decode steps), measured on a GPU that was "
         "shared with a serving job at the time, so the ms/step numbers carry about ±2 ms of noise; the batch-1 numbers are "
         "all launch-bound (about 9 ms for 4 layers of small kernels) and should be read as equal.", "",
         "## Matched-budget table", "",
         "| variant | params (total / mixer) | val loss @256 | @512 | @1024 | cache B/token @256 | cache @32k (MiB) | decode ms/step b=1 | b=64 | train tok/s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for v in matched:
        f, m = runs[v]["final"], metas[v]
        b1 = bench.get(v, {}).get("1", {}).get("ms_per_step", float("nan"))
        b64 = bench.get(v, {}).get("64", {}).get("ms_per_step", float("nan"))
        L.append(f"| {LABEL[v]} | {f['params'] / 1e6:.1f}M / {f['mixer_params'] / 1e6:.2f}M | **{f['val_loss']:.4f}** | "
                 f"{f.get('val_loss_ctx512', float('nan')):.3f} | {f.get('val_loss_ctx1024', float('nan')):.3f} | {m['bpt']:,.0f} | "
                 f"{m['cache_fn'](32768) / 2**20:.1f} | {b1:.2f} | {b64:.2f} | {f['tokens_per_sec'] / 1e3:.0f}k |")
    L += ["", "![](attn_results/val_loss_vs_steps.png)", "", "![](attn_results/cache_vs_context.png)", "",
          "![](attn_results/length_extrapolation.png)", ""]
    if bench:
        L += ["![](attn_results/decode_speed.png)", ""]
    if "gqa_uptrain" in runs and "mha_cont" in runs:
        g, c = runs["gqa_uptrain"], runs["mha_cont"]
        g0 = next((r["val_loss"] for r in g["rows"] if r.get("step") == -1), float("nan"))
        c0 = next((r["val_loss"] for r in c["rows"] if r.get("step") == -1), float("nan"))
        L += ["## MHA → GQA conversion (Ainslie et al. 2023)", "",
              "The base 20k-step MHA checkpoint, converted to 4 KV heads by mean-pooling each group's K and V projections, "
              "then uptrained for 1k steps at LR 3e-4 → 3e-5; the control continues the MHA model for the same 1k steps.", "",
              "| run | val loss right after conversion | after 1k steps | cache B/token |", "|---|---|---|---|",
              f"| mha_cont (control) | {c0:.4f} | {c['final']['val_loss']:.4f} | {c['final']['cache_bytes_per_token_ctx256']:,.0f} |",
              f"| gqa_uptrain (mean-pooled, 4 KV heads) | {g0:.4f} | {g['final']['val_loss']:.4f} | {g['final']['cache_bytes_per_token_ctx256']:,.0f} |",
              "", "![](attn_results/conversion.png)", ""]
    (ROOT / "modules" / "13_attn" / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
