"""Play with the trained masked-diffusion LM (modules/03_dlm/README.md, "Try it").

    # unconditional stories
    python -m nano_everything.dlm.play
    # continue a prompt
    python -m nano_everything.dlm.play --prompt "Once upon a time, there was a dragon who"
    # fill in the middle: ___ marks a hole; its length is chosen by likelihood (1-6 tokens;
    # --hole-len N to fix it)
    python -m nano_everything.dlm.play --text "Tom found a ___ and they lived happily ever after."
    # knobs
    python -m nano_everything.dlm.play --steps 16 --remasking random --temperature 1.0 --n 2

Loads ``--ckpt`` (default ``$NANO_DATA/dlm/ckpt/final.pt``, see ``paths.py``) and the
``config.json`` next to it (falling back to the run directory's); ``--impl skeleton``
uses your implementation instead. Runs on CPU if no GPU is visible.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import sys
import time

import numpy as np
import torch

from nano_everything.core import modules as M
from nano_everything.core.paths import TOKENIZER_MERGES, TOKENIZER_VOCAB, ckpt_path, require_ckpt, set_threads

class _HelpFormatter(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
    """Keep the docstring's layout and append every flag's default."""


EOT = "<|endoftext|>"
HOLE = "___"


def find_config(ckpt: str) -> str:
    """``config.json`` next to the checkpoint (released layout) or in its run directory."""
    for cand in (os.path.join(os.path.dirname(ckpt), "config.json"),
                 os.path.join(os.path.dirname(os.path.dirname(ckpt)), "config.json")):
        if os.path.exists(cand):
            return cand
    raise SystemExit(f"no config.json next to or above {ckpt} (training writes one; --publish copies it)")


def load(D, ckpt: str, device: str):
    cfg = json.load(open(find_config(ckpt)))
    model = D.MaskedDiffusionLM(cfg["vocab_size"], cfg["context_length"], cfg["d_model"], cfg["num_layers"],
                                cfg["num_heads"], cfg["d_ff"], rope_theta=cfg["rope_theta"]).to(device).eval()
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"])
    return model, cfg, state["iteration"]


def cut_at_eot(text: str) -> str:
    return text.split(EOT)[0].strip()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _words(text: str) -> list[str]:
    return [w.strip(".,;:!?\"'()-").lower() for w in text.split()]


def degenerate_fill(tok, fill: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> bool:
    """Text-level rejection for ``infill_auto``: a fill made only of punctuation / whitespace,
    or one that repeats the word just before or just after the hole ("The [The girl]" —
    the id-level check in ``infill_auto`` misses this because "The" and " The" are different
    BPE tokens)."""
    text = tok.decode(fill.tolist())
    if not any(ch.isalnum() for ch in text):
        return True
    words = _words(text)
    if not words:
        return True
    before = _words(tok.decode(left.tolist()))
    after = _words(tok.decode(right.tolist()))
    return (bool(before) and words[0] == before[-1] and words[0] != "") or \
           (bool(after) and words[-1] == after[0] and words[-1] != "")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=_HelpFormatter)
    p.add_argument("--ckpt", default=str(ckpt_path("dlm", "final.pt")),
                   help="checkpoint file; its config.json is read from the same directory or the run directory "
                        "")
    p.add_argument("--impl", default="reference", choices=["reference", "skeleton"],
                   help="which implementation module to drive")
    p.add_argument("--prompt", default="", help="continue this text (prompt tokens are never masked)")
    p.add_argument("--text", default="", help=f"text with '{HOLE}' marking each hole to fill (fill-in-the-middle)")
    p.add_argument("--hole-len", default="auto",
                   help="tokens per hole: an integer, or 'auto' = search 1..--max-hole-len by the model's own NLL "
                        "bound")
    p.add_argument("--max-hole-len", type=int, default=6, help="largest hole length tried by --hole-len auto")
    p.add_argument("--n-candidates", type=int, default=4,
                   help="--hole-len auto: sampled fills per length scored alongside the greedy fill")
    p.add_argument("--length", type=int, default=128,
                   help="tokens to generate after the prompt / start token, capped by the context")
    p.add_argument("--steps", type=int, default=64,
                   help="denoising steps; per block with --block-length. More steps = fewer tokens committed "
                        "in parallel = better text, slower")
    p.add_argument("--remasking", default="low_confidence", choices=["low_confidence", "random"],
                   help="which still-masked tokens to commit at each step: the most confident predictions "
                        "(low_confidence, LLaDA's default) or a random subset")
    p.add_argument("--block-length", type=int, default=0,
                   help="semi-autoregressive: fill the masks in left-to-right blocks of this many tokens, "
                        "--steps per block (0 = all at once)")
    p.add_argument("--temperature", type=float, default=0.8,
                   help="softmax temperature for the predicted tokens; 0 = greedy argmax")
    p.add_argument("--top-p", type=float, default=0.95,
                   help="nucleus sampling: keep the smallest set of tokens with cumulative probability p "
                        "(1.0 = off)")
    p.add_argument("--cfg-scale", type=float, default=0.0,
                   help="classifier-free guidance weight w for --prompt: logits = (1+w)*cond - w*uncond, where "
                        "'uncond' is the same input with the prompt tokens masked (conditions the continuation more "
                        "strongly on the prompt; 0 = off)")
    p.add_argument("--n", type=int, default=3, help="number of samples")
    p.add_argument("--seed", type=int, default=0, help="random seed; same seed, same output")
    p.add_argument("--vocab", default=str(TOKENIZER_VOCAB), help="BPE vocab pickle")
    p.add_argument("--merges", default=str(TOKENIZER_MERGES), help="BPE merges pickle")
    return p


def main(argv=None):
    set_threads()
    p = build_parser()
    args = p.parse_args(argv)

    # --- validate before touching the model --------------------------------------
    if args.text and args.prompt:
        p.error("use either --text (fill in the middle) or --prompt (continue), not both")
    if args.text and HOLE not in args.text:
        p.error(f"--text needs at least one '{HOLE}' marking a hole, e.g. --text \"Tom found a {HOLE} in the garden.\"")
    if args.hole_len != "auto":
        try:
            args.hole_len = int(args.hole_len)
        except ValueError:
            p.error("--hole-len must be a positive integer or 'auto'")
        if args.hole_len < 1:
            p.error("--hole-len must be a positive integer or 'auto'")
    for name in ("max_hole_len", "n", "steps", "length"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be >= 1")
    if args.n_candidates < 0 or args.block_length < 0 or args.cfg_scale < 0 or args.temperature < 0:
        p.error("--n-candidates, --block-length, --cfg-scale and --temperature must be >= 0")
    if not 0 < args.top_p <= 1:
        p.error("--top-p must be in (0, 1]")
    ckpt = str(require_ckpt("dlm", "final.pt", args.ckpt))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    D = importlib.import_module(f"nano_everything.dlm.{args.impl}")
    tok = M.Tokenizer.from_files(args.vocab, args.merges, special_tokens=[EOT])
    model, cfg, it = load(D, ckpt, device)
    ctx = cfg["context_length"]
    seed_everything(args.seed)
    g = torch.Generator(device=device).manual_seed(args.seed)
    kw = dict(steps=args.steps, remasking=args.remasking, temperature=args.temperature, top_p=args.top_p,
              block_length=args.block_length or None, cfg_scale=args.cfg_scale, generator=g)
    print(f"[dlm_play] {os.path.basename(ckpt)} @ step {it}, {cfg['num_params']:,} params, {device}",
          file=sys.stderr, flush=True)

    t0 = time.time()
    if args.text:
        pieces = [tok.encode(piece) for piece in args.text.split(HOLE)]
        n_holes = len(pieces) - 1
        max_len = args.max_hole_len if args.hole_len == "auto" else args.hole_len
        if sum(map(len, pieces)) + n_holes * max_len > ctx:
            raise SystemExit(f"--text plus holes is {sum(map(len, pieces)) + n_holes * max_len} tokens; the model's "
                             f"context is {ctx}. Shorten the text or lower --max-hole-len / --hole-len.")
        if not tok.decode(pieces[-1]).strip():
            print("[dlm_play] warning: the last hole has no text after it, so nothing anchors its right side and the "
                  "fill usually degenerates to punctuation; for open-ended continuation use --prompt instead.",
                  file=sys.stderr, flush=True)
        if args.hole_len == "auto":
            # §5: the model cannot pick a span length, so search 1..max-hole-len by likelihood
            kw.pop("generator")
            rows = []
            for i in range(args.n):
                seg = [torch.tensor(p_, dtype=torch.long, device=device) for p_ in pieces]
                ids, spans, scores = D.infill_auto(model, seg, hole_lengths=range(1, args.max_hole_len + 1),
                                                   n_candidates=args.n_candidates, seed=args.seed + i,
                                                   reject=lambda f, lft, rgt: degenerate_fill(tok, f, lft, rgt), **kw)
                rows.append((ids.tolist(), spans, scores))
        else:
            ids: list[int] = []
            spans = []
            for i, piece in enumerate(pieces):
                ids += piece
                if i < n_holes:
                    spans.append((len(ids), len(ids) + args.hole_len))
                    ids += [model.mask_id] * args.hole_len
            x = torch.tensor([ids] * args.n, device=device)
            rows = [(row, spans, [None] * n_holes) for row in D.infill(model, x, **kw).tolist()]
        for row, spans, scores in rows:
            parts, cur = [], 0
            for (a, b), nll in zip(spans, scores):
                parts.append(tok.decode(row[cur:a]))
                parts.append("[" + tok.decode(row[a:b]).replace("\n", " ") + "]")
                if nll is not None:
                    parts.append(f" (len {b - a}, {nll:.2f} nats)")
                cur = b
            parts.append(tok.decode(row[cur:]))
            print("".join(parts).strip(), "\n")
        dt = time.time() - t0
        print(f"[dlm_play] {n_holes} hole(s) × {args.n} sample(s) in {dt:.1f}s ({dt / (n_holes * args.n):.2f} s per hole)",
              flush=True)
    else:
        prompt_ids = tok.encode(args.prompt) if args.prompt else tok.encode(EOT)  # EOT = "start of story"
        if len(prompt_ids) >= ctx:
            raise SystemExit(f"--prompt is {len(prompt_ids)} tokens; it must be shorter than the model's context "
                             f"({ctx}) to leave room for generation.")
        length = min(args.length, ctx - len(prompt_ids))
        prompt = torch.tensor([prompt_ids] * args.n, device=device)
        out = D.generate(model, prompt, length, **kw)
        for row in out.tolist():
            gen = cut_at_eot(tok.decode(row[len(prompt_ids):]))
            print((args.prompt + " " + gen).strip() if args.prompt else gen, "\n")
        dt = time.time() - t0
        n_tok = args.n * length
        print(f"[dlm_play] {n_tok} tokens in {dt:.2f}s ({n_tok / dt:.0f} tok/s)", flush=True)


if __name__ == "__main__":
    main()
