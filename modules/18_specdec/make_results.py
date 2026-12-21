"""Build the results tables and training-curve figure of Module 18 from the reference runs.

    python modules/18_specdec/make_results.py   # → modules/18_specdec/results/fig_training_curves.png, results_tables.md

Reads ``data/specdec/runs/<run>/{metrics.jsonl,final.json}`` for the eight reference runs and
``modules/18_specdec/results/bench_{cuda,cpu}.json`` written by ``specdec.train bench``, and
prints the Markdown tables that ``results.md`` and the handout's §5 paste in. Pure matplotlib,
no GPU.
"""
from __future__ import annotations

import json
import os
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "modules" / "18_specdec" / "results"
DATA = pathlib.Path(os.environ.get("NANO_DATA", "data")) / "specdec"

RUNS = [("draft_lm", "draft LM (2L, d 256), γ = 4", "#9ca3af"), ("medusa", "Medusa, K = 4", "#d97706"),
        ("eagle", "EAGLE (1L), γ = 4", "#2563eb"), ("dflash", "DFlash block 16", "#16a34a"),
        ("dflash_b8", "DFlash block 8", "#15803d"), ("dflash_b4", "DFlash block 4", "#166534"),
        ("dflash_tokens", "DFlash block 16, token context", "#dc2626"), ("dflash_nodecay", "DFlash block 16, uniform w_k", "#7c3aed")]


def load_metrics(run: str) -> list[dict]:
    p = DATA / "runs" / run / "metrics.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def fig_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for run, label, color in RUNS:
        m = [r for r in load_metrics(run) if "tau" in r]
        if not m:
            continue
        steps = [r["step"] for r in m]
        axes[0].plot(steps, [r["val_loss"] for r in m], color=color, lw=1.6, label=label)
        axes[1].plot(steps, [r["tau"] for r in m], color=color, lw=1.6, label=label)
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("validation loss (each drafter's own objective)")
    axes[0].set_yscale("log")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("τ on 8 held-out prompts × 48 tokens (greedy)")
    axes[1].legend(fontsize=7.5, frameon=False, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("Figure 4. Training curves of the eight drafters: the loss is not comparable across methods "
                 "(different objectives); τ is, and it is what matters", fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig_training_curves.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def table(bench_path: pathlib.Path, finals: dict[str, dict]) -> list[str]:
    b = json.load(open(bench_path))
    lines = [f"| drafter | trainable params | τ | acceptance | tok/s ({b['device']}) | speedup | lossless |", "|---|---|---|---|---|---|---|",
             f"| target alone (plain cached loop) | — | 1.00 | — | {b['plain_tok_per_s']:.1f} | 1.00× | — |"]
    for r in b["rows"]:
        f = finals.get(r["name"], {})
        params = f.get("params", r.get("params", 0))
        lines.append(f"| {r['label']} | {params / 1e6:.1f}M | **{r['tau']:.2f}** | {r['acceptance_rate']:.0%} | {r['tok_per_s']:.1f} | "
                     f"**{r['speedup']:.2f}×** | {'yes' if r['lossless'] else 'NO'} |")
    return lines


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    finals = {}
    for run, _, _ in RUNS:
        p = DATA / "runs" / run / "final.json"
        if p.exists():
            finals[run] = json.load(open(p))
    fig_curves()
    out = ["## Training summary", "", "| run | method | trainable params | steps | train time | final val loss | τ (16 held-out × 128, greedy) | acceptance | lossless |",
           "|---|---|---|---|---|---|---|---|---|"]
    for run, label, _ in RUNS:
        f = finals.get(run)
        if f:
            out.append(f"| `{run}` | {label} | {f['params'] / 1e6:.1f}M | {f['steps']} | {f['train_time_s'] / 60:.1f} min | {f['val_loss']:.3f} | "
                       f"**{f['tau']:.2f}** | {f['acceptance_rate']:.0%} | {'yes' if f['lossless'] else 'NO'} |")
    for dev in ("cuda", "cpu"):
        p = OUT / f"bench_{dev}.json"
        if p.exists():
            b = json.load(open(p))
            out += ["", f"## Bench on {dev} ({b['n_prompts']} held-out prompts × {b['n_new']} tokens, greedy, batch 1, eager PyTorch)", ""] + table(p, finals)
    (OUT / "results_tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print("wrote", OUT / "fig_training_curves.png", OUT / "results_tables.md")


if __name__ == "__main__":
    main()
