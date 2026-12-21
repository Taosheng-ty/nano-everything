"""Play with a trained MoE: generate a TinyStories continuation and show the routing.

    python -m nano_everything.moe.play --prompt "Once upon a time, a little dog"
    python -m nano_everything.moe.play --prompt "..." --temperature 0.8 --top-p 0.9 --max-tokens 80
    # after you have trained §7's active-matched run:
    python -m nano_everything.moe.play --ckpt $NANO_DATA/moe/runs/moe_active_5k/final.pt --prompt "..."

Default checkpoint: the released ``data/moe/ckpt/upcycled.pt``, the upcycled 8x1344 top-2 run
(best validation loss in modules/09_moe/results.md). Prints the continuation, then for every token
of prompt + continuation the top-k experts chosen at each MoE layer, and per-layer
utilization over the whole sequence.
"""

from __future__ import annotations

import argparse
import random
import sys

import numpy as np
import torch

from nano_everything.core.modules import Tokenizer, decode
from nano_everything.moe.reference import MoEConfig, MoELayer, MoETransformerLM, topk_gating
from nano_everything.core.paths import TOKENIZER_MERGES, TOKENIZER_VOCAB, ckpt_path, require_ckpt, set_threads

DEFAULT_CKPT = str(ckpt_path("moe", "upcycled.pt"))
VOCAB = str(TOKENIZER_VOCAB)
MERGES = str(TOKENIZER_MERGES)
EOS = "<|endoftext|>"


def load_model(ckpt_path: str, device: str) -> MoETransformerLM:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck["args"]
    cfg = MoEConfig(num_experts=a["num_experts"], top_k=a["top_k"], d_ff_expert=a["d_ff_expert"],
                    num_shared=a["num_shared"], d_ff_shared=a["d_ff_shared"] or None,
                    renormalize=not a["no_renormalize"], bias_update_rate=a["bias_update_rate"])
    with torch.device(device):   # build the weights where they will live: no 96-thread CPU init, no copy
        model = MoETransformerLM(a["vocab_size"], a["context_length"], a["d_model"], a["num_layers"],
                                 a["num_heads"], a["d_ff"], cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


@torch.no_grad()
def routing_trace(model: MoETransformerLM, ids: list[int], device: str) -> list[torch.Tensor]:
    """Top-k expert ids per token at every MoE layer: list over layers of ``(T, k)``."""
    chosen: dict[int, torch.Tensor] = {}
    hooks = []
    for li in model.moe_layer_ids:
        moe: MoELayer = model.layers[li].ffn

        def hook(module, inp, out, li=li, moe=moe):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            logits = moe.router(x)
            bias = moe.router.selection_bias if moe.bias_update_rate > 0 else None
            _, idx, _ = topk_gating(logits, moe.top_k, moe.renormalize, bias)
            chosen[li] = idx.cpu()
        hooks.append(moe.register_forward_hook(hook))
    try:
        model(torch.tensor([ids[-model.context_length:]], device=device))
    finally:
        for h in hooks:
            h.remove()
    return [chosen[li] for li in model.moe_layer_ids]


@torch.no_grad()
def greedy_decode(model, tok, prompt: str, max_tokens: int, device: str) -> str:
    """``modules.decode`` divides by the temperature, so temperature 0 needs its own loop."""
    ids = tok.encode(prompt)
    eos = tok.encode(EOS)[0]
    for _ in range(max_tokens):
        x = torch.tensor([ids[-model.context_length:]], device=device)
        nxt = int(model(x)[0, -1].argmax())
        if nxt == eos:
            break
        ids.append(nxt)
    return tok.decode(ids)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=DEFAULT_CKPT, metavar="PATH", help="final.pt written by moe/train.py (default: %(default)s)")
    p.add_argument("--prompt", default="Once upon a time, a little dog named Max", help="text to continue (default: %(default)s)")
    p.add_argument("--max-tokens", "--max_tokens", dest="max_tokens", type=int, default=60, help="new tokens to generate (default: %(default)s)")
    p.add_argument("--temperature", type=float, default=0.7, help="sampling temperature; 0 = greedy (default: %(default)s)")
    p.add_argument("--top-p", "--top_p", dest="top_p", type=float, default=0.9, help="nucleus sampling threshold in (0, 1] (default: %(default)s)")
    p.add_argument("--seed", type=int, default=0, help="sampling seed (default: %(default)s)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu (default: %(default)s)")
    p.add_argument("--no-trace", "--no_trace", dest="no_trace", action="store_true", help="skip the per-token routing table")
    return p


def main():
    p = build_parser()
    args = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if not args.prompt.strip():
        p.error("--prompt is empty; give the model a few words to continue")
    if not 0 < args.top_p <= 1:
        p.error("--top-p must be in (0, 1]")
    if args.temperature < 0:
        p.error("--temperature must be >= 0")
    if args.max_tokens < 1:
        p.error("--max-tokens must be >= 1")
    ckpt = require_ckpt("moe", "upcycled.pt", args.ckpt)
    set_threads()
    tok = Tokenizer.from_files(VOCAB, MERGES, special_tokens=[EOS])
    model = load_model(str(ckpt), args.device)
    random.seed(args.seed)          # seed after building the model: its init draws from the generator too
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"checkpoint: {ckpt}")
    print(f"model: {model.moe_cfg.num_experts} experts x d_ff {model.moe_cfg.d_ff_expert}, top-{model.moe_cfg.top_k}, "
          f"{len(model.moe_layer_ids)} MoE layers\n")
    n_prompt = len(tok.encode(args.prompt))
    if n_prompt >= model.context_length:
        print(f"warning: the prompt is {n_prompt} tokens; the model only sees its last {model.context_length}")
    if args.temperature <= 0:
        text = greedy_decode(model, tok, args.prompt, args.max_tokens, args.device)
    else:
        text = decode(model, tok, args.prompt, max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p)
    if text.endswith(EOS):
        text = text[: -len(EOS)]
    print("=== generation ===")
    print(text)
    print()
    if args.no_trace:
        return
    ids = [i for i in tok.encode(text) if i != tok.encode(EOS)[0]]
    traces = routing_trace(model, ids, args.device)
    if len(ids) > model.context_length:
        print(f"(routing shown for the last {model.context_length} of {len(ids)} tokens, the model's context)")
    ids = ids[-model.context_length:]
    E = model.moe_cfg.num_experts
    print("=== routing: top-k experts per token, one column per MoE layer ===")
    header = f"{'token':<14}" + "".join(f"  L{li}" + " " * (3 * model.moe_cfg.top_k - 3) for li in model.moe_layer_ids)
    print(header)
    for t, tid in enumerate(ids):
        s = tok.decode([tid]).replace("\n", "\\n")
        row = f"{s!r:<14}"
        for tr in traces:
            row += "  " + ",".join(f"{e}" for e in tr[t].tolist()).ljust(3 * model.moe_cfg.top_k - 1)
        print(row)
    print("\n=== utilization over this sequence (fraction of assignments per expert) ===")
    print(f"{'layer':<7}" + "".join(f"  e{e:<4}" for e in range(E)))
    for li, tr in zip(model.moe_layer_ids, traces):
        counts = torch.bincount(tr.reshape(-1), minlength=E).float()
        frac = counts / counts.sum()
        print(f"L{li:<6}" + "".join(f"  {f:.2f} " for f in frac.tolist()))


if __name__ == "__main__":
    main()
