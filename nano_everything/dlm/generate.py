"""Generate with a trained masked-diffusion LM and compare with the AR baseline (§6).

    python -m nano_everything.dlm.generate --out modules/03_dlm/samples.md

Defaults: the released checkpoint ``$NANO_DATA/dlm/ckpt/final.pt`` (or ``--run <name>`` for a
training run under ``$NANO_DATA/dlm/runs/``) and the base AR model ``$NANO_DATA/base/ckpt/tinystories.pt``.

Writes a markdown report: unconditional and prompted samples at several step counts,
random vs low-confidence remasking, semi-autoregressive blocks, an infilling demo,
tokens/sec, the validation NLL bound against the AR perplexity, and AR samples.
"""

from __future__ import annotations

import argparse
import importlib
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from nano_everything.core import modules as M
from nano_everything.dlm.play import load as load_dlm
from nano_everything.core.paths import TOKENIZER_MERGES, TOKENIZER_VOCAB, ckpt_path, data_dir, require_ckpt, require_file, run_dir, set_threads

class _HelpFormatter(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
    """Keep the docstring's layout and append every flag's default."""


EOT = "<|endoftext|>"



def _display_path(path: str) -> str:
    """Show checkpoint paths relative to the data root (``data/...``), never the machine's absolute path."""
    from nano_everything.core.paths import DATA_ROOT

    try:
        return "data/" + str(Path(path).resolve().relative_to(Path(DATA_ROOT).resolve()))
    except ValueError:
        return os.path.basename(path)

def load_ar(path, cfg, device):
    """The AR baseline's shape comes from its own weights (the diffusion run may be deeper):
    vocab / d_model / d_ff / depth are read off the state dict, heads and RoPE from ``cfg``."""
    sd = torch.load(path, map_location=device)["model"]
    num_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("layers."))
    vocab, d_model = sd["token_embeddings.weight"].shape
    d_ff = sd["layers.0.ffn.w1.weight"].shape[0]
    model = M.TransformerLM(vocab, cfg["context_length"], d_model, num_layers,
                            cfg["num_heads"], d_ff, rope_theta=cfg["rope_theta"]).to(device).eval()
    model.load_state_dict(sd)
    return model


def clean(text: str) -> str:
    return text.split(EOT)[0].strip().replace("\n", " ")


def decode_after(tok, ids: list[int], prompt_len: int) -> str:
    """Decode the generated part only, cut at the first <|endoftext|> after the prompt."""
    return clean(tok.decode(ids[prompt_len:]))


@torch.no_grad()
def ar_val_loss(model, data, batch_size, ctx, device, iters, seed=1234):
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(iters):
        starts = rng.integers(0, len(data) - ctx - 1, size=batch_size)
        x = torch.stack([torch.from_numpy(data[s:s + ctx].astype(np.int64)) for s in starts]).to(device)
        y = torch.stack([torch.from_numpy(data[s + 1:s + ctx + 1].astype(np.int64)) for s in starts]).to(device)
        logits = model(x)
        total += M.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)).item()
    return total / iters


def main():
    set_threads()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=_HelpFormatter)
    p.add_argument("--impl", default="reference", choices=["reference", "skeleton"],
                   help="implementation module to sample with")
    p.add_argument("--ckpt", default=str(ckpt_path("dlm", "final.pt")),
                   help="diffusion checkpoint")
    p.add_argument("--run", default="", help="use $NANO_DATA/dlm/runs/<run>/checkpoints/step_final.pt instead of --ckpt")
    p.add_argument("--ar-ckpt", default=str(ckpt_path("base", "tinystories.pt")),
                   help="autoregressive baseline checkpoint; '' or a missing file skips the AR rows "
                        "")
    p.add_argument("--val-path", default=str(data_dir("dlm") / "tinystories_valid_ids.npy"),
                   help="tokenized validation ids for the likelihood table")
    p.add_argument("--vocab", default=str(TOKENIZER_VOCAB), help="BPE vocab pickle")
    p.add_argument("--merges", default=str(TOKENIZER_MERGES), help="BPE merges pickle")
    p.add_argument("--out", default="modules/03_dlm/samples.md", help="markdown report to write")
    p.add_argument("--gen-length", type=int, default=128, help="tokens generated per sample")
    p.add_argument("--steps", default="8,32,128", help="comma-separated denoising step counts to compare")
    p.add_argument("--seed", type=int, default=0, help="random seed")
    p.add_argument("--eval-iters", type=int, default=20, help="validation batches of 32 for the likelihood table")
    p.add_argument("--eval-mc", type=int, default=32, help="Monte-Carlo masks per validation batch")
    args = p.parse_args()
    if args.run:
        args.ckpt = str(run_dir("dlm", args.run) / "checkpoints" / "step_final.pt")
    args.ckpt = str(require_ckpt("dlm", "final.pt", args.ckpt))
    require_file(args.val_path, "tokenized TinyStories validation ids",
                 "python -m nano_everything.core.prepare_tinystories --splits valid")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    D = importlib.import_module(f"nano_everything.dlm.{args.impl}")
    tok = M.Tokenizer.from_files(args.vocab, args.merges, special_tokens=[EOT])
    model, cfg, it = load_dlm(D, args.ckpt, device)
    steps_list = [int(s) for s in args.steps.split(",")]
    g = torch.Generator(device=device).manual_seed(args.seed)
    L: list[str] = []
    w = L.append

    w(f"# Masked-diffusion LM samples\n\nCheckpoint `{_display_path(args.ckpt)}` ({it} steps), "
      f"{cfg['num_params']:,} parameters, d_model {cfg['d_model']}, {cfg['num_layers']} layers, context {cfg['context_length']}.\n")

    # --- likelihood comparison ------------------------------------------------
    val = np.load(args.val_path, mmap_mode="r")
    rng = np.random.default_rng(1234)
    bounds = []
    for _ in range(args.eval_iters):
        starts = rng.integers(0, len(val) - cfg["context_length"] - 1, size=32)
        x0 = torch.stack([torch.from_numpy(val[s:s + cfg["context_length"]].astype(np.int64)) for s in starts]).to(device)
        bounds.append(D.estimate_nll_bound(model, x0, num_mc=args.eval_mc, generator=g, scheme="fixed_count").mean().item())
    dlm_bound = float(np.mean(bounds))
    w("## Validation likelihood\n")
    w("| model | nats/token | perplexity |\n|---|---|---|")
    w(f"| diffusion (NLL **upper bound**, LLaDA fixed-count estimator, {args.eval_mc} MC masks × {args.eval_iters} batches) | {dlm_bound:.3f} | ≤ {math.exp(dlm_bound):.2f} |")
    ar = None
    if args.ar_ckpt and os.path.exists(args.ar_ckpt):
        ar = load_ar(args.ar_ckpt, cfg, device)
        ar_nll = ar_val_loss(ar, val, 32, cfg["context_length"], device, args.eval_iters)
        n_ar = sum(p.numel() for p in ar.parameters())
        w(f"| autoregressive (exact NLL, `{os.path.basename(args.ar_ckpt)}`, {len(ar.layers)} layers, {n_ar:,} params) | {ar_nll:.3f} | {math.exp(ar_nll):.2f} |")
    w("")

    # --- unconditional samples vs steps ----------------------------------------
    # TinyStories documents are separated by <|endoftext|>, so a single EOT token is the
    # "start of story" prompt. Sampling (not greedy) so the 4 rows differ; same seed per
    # step count so the rows are comparable across settings.
    eot_id = tok.encode(EOT)[0]
    start = torch.full((5, 1), eot_id, dtype=torch.long, device=device)
    w("## Story generation vs number of denoising steps (low-confidence remasking, temperature 0.8, top-p 0.95)\n")
    for steps in steps_list:
        gs = torch.Generator(device=device).manual_seed(args.seed)
        torch.cuda.synchronize() if device == "cuda" else None
        t0 = time.time()
        out = D.generate(model, start, args.gen_length, steps, temperature=0.8, top_p=0.95, generator=gs)
        torch.cuda.synchronize() if device == "cuda" else None
        dt = time.time() - t0
        w(f"### {steps} steps — {5 * args.gen_length / dt:.0f} tokens/s (batch 5, {args.gen_length} tokens)\n")
        for row in out:
            w(f"- {decode_after(tok, row.tolist(), 1)}")
        w("")
    w("### Greedy (temperature 0) from the same start token is deterministic; 1 step = plain parallel decoding\n")
    for steps in (1, steps_list[-1]):
        out = D.generate(model, start[:1], args.gen_length, steps, temperature=0.0)
        w(f"- *{steps} step(s)*: {decode_after(tok, out[0].tolist(), 1)}")
    w("")

    # --- sampled, prompted -------------------------------------------------------
    prompts = ["Once upon a time, there was a little girl named", "Tom and his dog went to the park.",
               "The sun was shining and", "Lily wanted to bake a cake for her mom, but",
               "One day, a little robot woke up in a big forest."]
    w(f"## Prompted samples ({steps_list[-1]} steps, temperature 0.8, top-p 0.95)\n")
    for ptxt in prompts:
        pid = torch.tensor([tok.encode(ptxt)], device=device)
        w(f"**Prompt:** {ptxt}\n")
        for remask in ("low_confidence", "random"):
            out = D.generate(model, pid, args.gen_length, steps_list[-1], remasking=remask, temperature=0.8, top_p=0.95, generator=g)
            w(f"- *{remask}*: {ptxt} {decode_after(tok, out[0].tolist(), pid.shape[1])}")
        out = D.generate(model, pid, args.gen_length, steps_list[-1] // 4, block_length=32, temperature=0.8, top_p=0.95, generator=g)
        w(f"- *semi-AR, 4 blocks of 32, {steps_list[-1] // 4} steps each*: {ptxt} {decode_after(tok, out[0].tolist(), pid.shape[1])}")
        w("")

    # --- infilling ---------------------------------------------------------------
    w("## Infilling (fill-in-the-middle)\n")
    left = tok.encode("Once upon a time, there was a little boy named Tim. Tim loved to play with his")
    right = tok.encode(". One day, his mom said, \"Tim, it is time to go to bed.\" Tim was sad, but he went to bed and had a happy dream.")
    hole = 24
    x = torch.tensor([left + [model.mask_id] * hole + right], device=device)
    for i in range(5):
        out = D.infill(model, x, steps=hole, temperature=0.8, top_p=0.95, generator=g)
        mid = tok.decode(out[0, len(left):len(left) + hole].tolist()).replace("\n", " ")
        w(f"- ...play with his **[{mid.strip()}]** . One day, his mom said...")
    w("")

    # --- scoring with the conditional bound ----------------------------------------
    w("## Scoring continuations with the conditional NLL bound\n")
    ctx = "Lily was very hungry, so she"
    conts = [" ate a big sandwich.", " flew to the moon on a cat.", " asked her mom for a snack."]
    pid = tok.encode(ctx)
    w(f"Context: *{ctx}*\n")
    w("| continuation | nats/token (bound, 64 MC) |\n|---|---|")
    for c in conts:
        full = torch.tensor([pid + tok.encode(c)], device=device)
        b = D.estimate_nll_bound(model, full, num_mc=64, prompt_len=len(pid), generator=g, scheme="fixed_count").item()
        w(f"| {c.strip()} | {b:.2f} |")
    w("")

    # --- AR baseline samples -----------------------------------------------------------
    if ar is not None:
        w("## Autoregressive baseline samples (same size, 20k steps × batch 64; temperature 0.8, top-p 0.95)\n")
        torch.manual_seed(args.seed)
        t0 = time.time()
        for ptxt in prompts:
            text = M.decode(ar, tok, ptxt, max_tokens=args.gen_length, temperature=0.8, top_p=0.95, eos_token=EOT)
            w(f"- **{ptxt}** → {clean(text[len(ptxt):])}")
        dt = time.time() - t0
        w(f"\nAR decode (naive, no KV cache): {len(prompts) * args.gen_length / dt:.0f} tokens/s single-sequence.\n")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
