"""Try the Module 1 inference engine on a trained base-model checkpoint.

    # one prompt, fused Triton kernels + prefix caching + speculative n-gram drafts
    python -m nano_everything.engine.play chat --prompt "Once upon a time, there was a little girl named"

    # interactive loop (``chat`` is the default subcommand; quit / exit / q / empty line / Ctrl-D to leave)
    python -m nano_everything.engine.play

    # the same prompts through the naive decode loop and through the engine: tokens/s,
    # exactness at temperature 0, prefix-cache hits on a shared system prompt
    python -m nano_everything.engine.play compare

Defaults: the released TinyStories base model ``data/base/ckpt/tinystories.pt`` (see
``nano_everything/core/paths.py`` for the data root) and the 10k BPE tokenizer in ``results/``. Use
``--owt`` for the OpenWebText model (``data/base/ckpt/owt.pt``), ``--ckpt`` for any checkpoint
you trained yourself. The engine comes from ``nano_everything.engine.reference``; pass
``--engine skeleton`` to run your own implementation (an unimplemented function is reported
as one line naming it and the handout section that covers it).
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
import traceback

import torch

from nano_everything.core.modules import Tokenizer, TransformerLM, decode
from nano_everything.core.paths import REPO_ROOT, TOKENIZER_MERGES, TOKENIZER_VOCAB, require_ckpt, set_threads

TS = dict(name="tinystories.pt", vocab=str(TOKENIZER_VOCAB), merges=str(TOKENIZER_MERGES),
          cfg=dict(vocab_size=10000, context_length=256, d_model=512, num_layers=4, num_heads=16, d_ff=1344, rope_theta=10000))
OWT = dict(name="owt.pt", vocab=str(REPO_ROOT / "results" / "owt_bpe_32k_vocab.pkl"),
           merges=str(REPO_ROOT / "results" / "owt_bpe_32k_merges.pkl"),
           cfg=dict(vocab_size=32000, context_length=256, d_model=512, num_layers=4, num_heads=16, d_ff=1344, rope_theta=10000))
EOS = "<|endoftext|>"
QUIT_WORDS = {"quit", "exit", "q"}

# Which handout section implements each skeleton class / function (for the one-line
# "not implemented yet" message when running with --engine skeleton).
SECTION_OF = {
    "StaticLayerKVCache": "§1", "StaticKVCache": "§1", "KVPool": "§2", "BlockManager": "§2",
    "ModelRunner": "§3", "Scheduler": "§4", "compute_block_hash": "§6", "NgramProposer": "§7",
    "RadixCache": "§8", "paged_decode_attention": "§9", "shard_model_for_tp": "§12",
    "paged_prefill_attention": "§13", "DraftModelProposer": "§14", "rejection_sample_verify": "§14",
}
SECTION_OF_METHOD = {
    "KVPool._quantize": "§11", "Scheduler._preempt": "§5", "Scheduler.target_probs": "§14",
    "Scheduler._new_tokens": "§14", "ModelRunner._attn_triton": "§9",
    "ModelRunner.capture_graphs": "§10", "ModelRunner._run_graph": "§10",
}


class _Fmt(argparse.ArgumentDefaultsHelpFormatter):
    """Defaults formatter that stays quiet for flags whose default is None (resolved at run time)."""

    def _get_help_string(self, action):
        return action.help if action.default is None else super()._get_help_string(action)


def explain_not_implemented(exc: NotImplementedError) -> str:
    """One line: which skeleton function raised, and where the handout covers it."""
    tb = exc.__traceback__
    hit = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename.endswith("engine/skeleton.py"):
            hit = tb
        tb = tb.tb_next
    if hit is None:
        return f"not implemented yet: {traceback.format_exception_only(type(exc), exc)[-1].strip()}"
    fr = hit.tb_frame
    owner = type(fr.f_locals["self"]).__name__ if "self" in fr.f_locals else None
    qual = f"{owner}.{fr.f_code.co_name}" if owner else fr.f_code.co_name
    sec = SECTION_OF_METHOD.get(qual) or SECTION_OF.get(owner or fr.f_code.co_name) or "the matching section"
    return (f"not implemented yet: {qual} (nano_everything/engine/skeleton.py:{hit.tb_lineno}). "
            f"See {sec} of modules/01_engine/README.md, then rerun.")


def guarded(fn, *a, **kw):
    """Run an engine call; a NotImplementedError from the skeleton becomes a one-line exit."""
    try:
        return fn(*a, **kw)
    except NotImplementedError as e:
        raise SystemExit(explain_not_implemented(e)) from None


def load(args):
    spec = OWT if args.owt else TS
    ckpt_file = require_ckpt("base", spec["name"], args.ckpt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TransformerLM(**spec["cfg"]).to(device)   # RoPE buffers are built on CPU, so construct then move
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()
    tok = Tokenizer.from_files(spec["vocab"], spec["merges"], special_tokens=[EOS])
    E = importlib.import_module(f"nano_everything.engine.{args.engine}")
    backend = "triton" if device == "cuda" and getattr(E, "HAS_TRITON", False) else "naive"
    cfg = E.EngineConfig(block_size=16, num_blocks=2048, max_num_seqs=32, max_tokens_per_step=2048,
                         enable_prefix_caching=True, attn_backend=backend,
                         ngram_speculative=args.spec_k, ngram_n=2, seed=args.seed)
    eng = guarded(E.LLMEngine, model, cfg)
    return model, tok, E, eng, device


def strip_eos(tok, ids):
    eos_id = tok.encode(EOS)[0]
    return ids[:ids.index(eos_id)] if eos_id in ids else ids


def warm_up(eng, E, tok, device):
    """One throw-away token so Triton compilation and CUDA init are not in the timed run."""
    if device != "cuda":
        return
    print("warming up (Triton compile, not timed) ...", end=" ", flush=True)
    t0 = time.perf_counter()
    guarded(eng.generate, [tok.encode("Once")], E.SamplingParams(temperature=0.0, max_new_tokens=1, eos_id=tok.encode(EOS)[0]))
    eng.stats.num_steps = 0
    torch.cuda.synchronize()
    print(f"{time.perf_counter() - t0:.1f}s", flush=True)


def check_prompt_length(ids, max_new, context_length):
    """Exit on a prompt the model cannot take; note when generation will hit the context limit."""
    if len(ids) >= context_length:
        raise SystemExit(f"prompt is {len(ids)} tokens; the model's context is {context_length}. Shorten it.")
    if len(ids) + max_new > context_length:
        print(f"note: prompt {len(ids)} + --max-tokens {max_new} exceeds the context of {context_length}; "
              f"generation stops after {context_length - len(ids)} new tokens.")


def cmd_chat(args):
    model, tok, E, eng, device = load(args)
    params = E.SamplingParams(temperature=args.temperature, top_p=args.top_p, max_new_tokens=args.max_tokens,
                              eos_id=tok.encode(EOS)[0])
    ctx = model.context_length

    def run(prompt: str):
        ids = tok.encode(prompt)
        check_prompt_length(ids, args.max_tokens, ctx)
        t0 = time.perf_counter()
        out = guarded(eng.generate, [ids], params)[0]
        dt = time.perf_counter() - t0
        text = tok.decode(strip_eos(tok, out))
        print(prompt + text)
        req = eng.get_request(eng._next_id - 1)
        print(f"\n[{len(out)} tokens in {dt:.2f}s = {len(out) / dt:.0f} tok/s | engine steps {eng.stats.num_steps} | "
              f"prefix-cache hits {req.num_cached_tokens} tok | accepted drafts {req.num_accepted_drafts} | backend {eng.cfg.attn_backend}]\n")
        eng.stats.num_steps = 0

    if args.prompt is not None:
        check_prompt_length(tok.encode(args.prompt), args.max_tokens, ctx)
        warm_up(eng, E, tok, device)
        run(args.prompt)
        return
    warm_up(eng, E, tok, device)
    print("Engine ready. Type a prompt; quit / exit / q, an empty line or Ctrl-D leaves.")
    while True:
        try:
            p = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not p or p.lower() in QUIT_WORDS:
            break
        run(p)


def cmd_compare(args):
    model, tok, E, eng, device = load(args)
    system = "Once upon a time, in a small town by the sea, there lived a kind old baker who loved to tell stories. "
    prompts = [system + s for s in ("One day, a little boy came in and asked",
                                    "Every morning, the baker's cat would",
                                    "On a rainy afternoon, a girl named Lily",
                                    "The baker's best friend was a fisherman who")]
    eos_id = tok.encode(EOS)[0]
    n = args.max_tokens
    for p in prompts:
        check_prompt_length(tok.encode(p), n, model.context_length)
    warm_up(eng, E, tok, device)

    # naive loop, one prompt at a time
    torch.cuda.synchronize() if device == "cuda" else None
    t0 = time.perf_counter()
    naive = [decode(model, tok, p, max_tokens=n, temperature=0.0 + 1e-9, top_p=1.0, eos_token=EOS) for p in prompts]
    t_naive = time.perf_counter() - t0

    # engine, all prompts at once, greedy
    params = E.SamplingParams(temperature=0.0, max_new_tokens=n, eos_id=eos_id)
    t0 = time.perf_counter()
    outs = guarded(eng.generate, [tok.encode(p) for p in prompts], params)
    t_eng = time.perf_counter() - t0
    gen_tokens = sum(len(o) for o in outs)
    first = eng._next_id - len(prompts)
    hits = sum(eng.get_request(first + i).num_cached_tokens for i in range(len(prompts)))

    print(f"{len(prompts)} prompts, up to {n} new tokens each, greedy")
    print(f"naive decode loop : {t_naive:6.2f}s")
    print(f"engine ({eng.cfg.attn_backend:6}): {t_eng:6.2f}s  ({gen_tokens / t_eng:.0f} tok/s, {eng.stats.num_steps} steps, "
          f"{hits} prompt tokens from the prefix cache (all four were prefilled in one step, so none yet), "
          f"{eng.stats.num_preemptions} preemptions)")
    same = all(tok.decode(strip_eos(tok, o)) == nv[len(p):] for o, nv, p in zip(outs, naive, prompts))
    print(f"identical text to naive greedy decode: {same}")

    # round 2: new questions with the same system prompt → the shared prefix is served from cache
    prompts2 = [system + s for s in ("A traveller knocked on the door and said",
                                     "When the winter came, the baker decided to",
                                     "The children of the town loved the baker because",
                                     "One night, the baker heard a strange noise and")]
    steps0 = eng.stats.num_steps
    t0 = time.perf_counter()
    eng.generate([tok.encode(p) for p in prompts2], params)
    t2 = time.perf_counter() - t0
    first = eng._next_id - len(prompts2)
    hits2 = [eng.get_request(first + i).num_cached_tokens for i in range(len(prompts2))]
    plen = [len(tok.encode(p)) for p in prompts2]
    print(f"\nround 2, same system prompt, 4 new questions: {t2:.2f}s, {eng.stats.num_steps - steps0} steps")
    print(f"prompt tokens served from the prefix cache per request: {hits2} of {plen} "
          f"(block size {eng.cfg.block_size}: only full blocks of the shared prefix are reusable)")
    print("\n--- sample ---")
    print(prompts[0] + tok.decode(strip_eos(tok, outs[0])))


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--ckpt", default=None, metavar="PATH",
                        help="checkpoint file (default: the released base model under $NANO_DATA/base/ckpt/)")
    common.add_argument("--owt", action="store_true", help="use the OpenWebText checkpoint and 32k tokenizer")
    common.add_argument("--engine", default="reference", choices=["reference", "skeleton"],
                        help="engine implementation to run: the solution, or your engine/skeleton.py")
    common.add_argument("--spec-k", type=int, default=4, help="n-gram speculative drafts per step (0 = off)")
    common.add_argument("--seed", type=int, default=0, help="sampling seed")
    fmt = _Fmt
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chat", parents=[common], formatter_class=fmt,
                       help="generate from one --prompt, or an interactive loop (the default subcommand)")
    c.add_argument("--prompt", default=None, help="prompt to continue; omit for the interactive loop")
    c.add_argument("--max-tokens", type=int, default=200, help="new tokens per prompt (capped by the 256-token context)")
    c.add_argument("--temperature", type=float, default=0.8, help="sampling temperature (0 = greedy)")
    c.add_argument("--top-p", type=float, default=0.9, help="nucleus sampling threshold in (0, 1]")
    m = sub.add_parser("compare", parents=[common], formatter_class=fmt,
                       help="naive decode loop vs the engine: speed, exactness, prefix-cache hits")
    m.add_argument("--max-tokens", type=int, default=120, help="new tokens per prompt")
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("chat", "compare", "-h", "--help"):
        argv = ["chat", *argv]  # `chat` is the default subcommand
    ap = build_parser()
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)   # keep prints and error lines in order when piped
    if args.cmd == "chat":
        if args.prompt is not None and not args.prompt.strip():
            ap.error("--prompt is empty; give the model a few words to continue")
        if args.temperature < 0:
            ap.error("--temperature must be >= 0")
        if not 0 < args.top_p <= 1:
            ap.error("--top-p must be in (0, 1]")
    if args.max_tokens < 1:
        ap.error("--max-tokens must be >= 1")
    if args.spec_k < 0:
        ap.error("--spec-k must be >= 0")
    set_threads()
    {"chat": cmd_chat, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
