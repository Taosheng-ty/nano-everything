"""Train, evaluate, play with and compare the attention variants of Module 13 (modules/13_attn/README.md).

    # one matched run per variant (about 10 min each on one H200; see the handout's Training section)
    python -m nano_everything.attn.train train --variant mla --run_name mla
    # convert the base MHA checkpoint to GQA by mean-pooling KV heads, then uptrain briefly
    python -m nano_everything.attn.train train --variant gqa --run_name gqa_uptrain --init_from_mha data/base/ckpt/tinystories.pt \\
        --max_steps 1000 --warmup_steps 50 --max_lr 3e-4 --min_lr 3e-5
    # validation loss at the training context and beyond it (length extrapolation probe)
    python -m nano_everything.attn.train eval --ckpt data/attn/ckpt/mla.pt --contexts 256,512,1024
    # generate with one variant's released checkpoint and print the cache it used
    python -m nano_everything.attn.train play --variant mla --prompt "Once upon a time"
    # every variant on the same prompt, with cache bytes and tokens/s
    python -m nano_everything.attn.train compare --prompt "Once upon a time"
    # decode-speed table (batch 1 and 64) for the released checkpoints
    python -m nano_everything.attn.train bench

Runs write ``metrics.jsonl``, ``config.json``, a resumable ``ckpt.pt`` every 1000 steps and a
model-only ``final.pt`` to ``data/attn/runs/<run_name>/``. ``play`` / ``compare`` / ``bench``
default to the released checkpoints ``data/attn/ckpt/<variant>.pt``. The tokenized
TinyStories ids come from ``data/dlm/`` (``python -m nano_everything.core.prepare_tinystories``).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, fields

import numpy as np
import torch

from nano_everything.core import paths
from nano_everything.attn.reference import VARIANTS, AttnConfig, AttnLM, cache_bytes, convert_mha_to_gqa, generate
from nano_everything.core.modules import Tokenizer, cross_entropy, gradient_clipping, lr_cosine_schedule

EOS = "<|endoftext|>"
MODEL_KEYS = ("vocab_size", "context_length", "d_model", "num_layers", "num_heads", "d_ff")


# --------------------------------------------------------------------------- data on the GPU
def load_ids(path, device) -> torch.Tensor:
    """The whole uint16 token array as an int16 tensor on ``device`` (ids < 10k fit): batches
    are then gathered on the GPU, which keeps a CPU-contended host out of the training loop."""
    arr = np.load(path, mmap_mode="r")
    return torch.from_numpy(np.asarray(arr).astype(np.int16)).to(device)


def get_batch(data: torch.Tensor, batch: int, ctx: int, gen: torch.Generator):
    idx = torch.randint(0, data.numel() - ctx - 1, (batch,), generator=gen, device=data.device)
    rows = data[idx[:, None] + torch.arange(ctx + 1, device=data.device)].long()
    return rows[:, :-1], rows[:, 1:]


@torch.no_grad()
def fixed_eval(model, val: torch.Tensor, ctx: int = 256, tokens: int = 100 * 64 * 256, seed: int = 1234) -> float:
    """Mean validation loss over a fixed, seeded set of windows holding ``tokens`` tokens in
    total (100 batches of 64×256 by default), so every run and every context length is scored
    on the same amount of text."""
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=val.device).manual_seed(seed)
    batch = max(1, 64 * 256 // ctx)
    n_batches = max(1, tokens // (batch * ctx))
    tot = 0.0
    for _ in range(n_batches):
        x, y = get_batch(val, batch, ctx, gen)
        lg = model(x)
        tot += cross_entropy(lg.view(-1, lg.size(-1)), y.reshape(-1)).item()
    if was_training:
        model.train()
    return tot / n_batches


# --------------------------------------------------------------------------- checkpoints
def cfg_from_args(args) -> AttnConfig:
    kw = {f.name: getattr(args, f.name) for f in fields(AttnConfig) if hasattr(args, f.name)}
    return AttnConfig(**kw)


def build(cfg: AttnConfig, margs: dict, device) -> AttnLM:
    with torch.device(device):
        model = AttnLM(margs["vocab_size"], margs["context_length"], margs["d_model"], margs["num_layers"],
                       margs["num_heads"], margs["d_ff"], cfg)
    return model.to(device)


def save_final(model: AttnLM, margs: dict, metrics: dict, path) -> None:
    torch.save({"model": model.state_dict(), "cfg": asdict(model.cfg), "model_args": margs, "metrics": metrics}, path)


def load_model(path, device) -> tuple[AttnLM, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    known = {f.name for f in fields(AttnConfig)}
    cfg = AttnConfig(**{k: v for k, v in ck["cfg"].items() if k in known})   # ignore keys from older configs
    model = build(cfg, ck["model_args"], device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck.get("metrics", {})


def tokenizer() -> Tokenizer:
    return Tokenizer.from_files(str(paths.TOKENIZER_VOCAB), str(paths.TOKENIZER_MERGES), special_tokens=[EOS])


# --------------------------------------------------------------------------- train
def cmd_train(args) -> None:
    device = args.device
    torch.manual_seed(args.seed)
    run_dir = paths.run_dir("attn", args.run_name)
    cfg = cfg_from_args(args)
    margs = {k: getattr(args, k) for k in MODEL_KEYS}
    model = build(cfg, margs, device)
    if args.init_from_mha:
        ck = torch.load(args.init_from_mha, map_location=device, weights_only=False)
        sd = ck["model"] if "model" in ck else ck
        if cfg.variant == "gqa":
            sd = convert_mha_to_gqa(sd, margs["num_heads"], cfg.num_kv_heads)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[{args.run_name}] init from {args.init_from_mha}: {len(missing)} missing, {len(unexpected)} unexpected keys")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.run_name}] variant={cfg.variant} layers={model.kinds} params={n_params:,} mixer={model.mixer_params():,}")
    train = load_ids(args.train_path or paths.data_dir("dlm") / "tinystories_train_ids.npy", device)
    val = load_ids(args.val_path or paths.data_dir("dlm") / "tinystories_valid_ids.npy", device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.max_lr, weight_decay=args.weight_decay,
                            betas=(0.9, 0.95), fused=device.startswith("cuda"))
    step0 = 0
    ckpt_file = run_dir / "ckpt.pt"
    if ckpt_file.exists() and not args.no_resume:
        ck = torch.load(ckpt_file, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step0 = ck["step"]
        print(f"[{args.run_name}] resumed at step {step0}")
    json.dump({"args": {k: v for k, v in vars(args).items() if k != "fn"}, "cfg": asdict(cfg), "params": n_params,
               "mixer_params": model.mixer_params()}, open(run_dir / "config.json", "w"), indent=1)
    log = open(run_dir / "metrics.jsonl", "a" if step0 else "w")
    gen = torch.Generator(device=device).manual_seed(args.seed + step0)
    vgen = torch.Generator(device=device).manual_seed(7)
    if args.init_from_mha and step0 == 0:
        v0 = fixed_eval(model, val)
        print(f"[{args.run_name}] val loss before any training: {v0:.4f}")
        log.write(json.dumps({"step": -1, "val_loss": v0, "note": "converted, before uptraining"}) + "\n")
    model.train()
    t0, tokens = time.time(), 0
    for step in range(step0, args.max_steps):
        lr = lr_cosine_schedule(step, args.max_lr, args.min_lr, args.warmup_steps, args.max_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train, args.batch_size, args.context_length, gen)
        logits = model(x)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gradient_clipping(model.parameters(), args.max_grad_norm)
        opt.step()
        tokens += x.numel()
        last = step == args.max_steps - 1
        if step % args.log_interval == 0 or last:
            el = time.time() - t0
            rec = {"step": step, "train_loss": loss.item(), "lr": lr, "elapsed_s": el, "tokens_per_sec": tokens / max(el, 1e-9)}
            if step % args.eval_interval == 0 or last:
                model.eval()
                with torch.no_grad():
                    vl = 0.0
                    for _ in range(args.eval_iters):
                        vx, vy = get_batch(val, args.batch_size, args.context_length, vgen)
                        vlg = model(vx)
                        vl += cross_entropy(vlg.view(-1, vlg.size(-1)), vy.reshape(-1)).item()
                model.train()
                rec["val_loss"] = vl / args.eval_iters
                print(f"[{args.run_name}] step {step} train {rec['train_loss']:.4f} val {rec['val_loss']:.4f} "
                      f"lr {lr:.2e} tok/s {rec['tokens_per_sec']:.0f}", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if (step + 1) % args.ckpt_interval == 0 and not last:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1}, ckpt_file)
    total = time.time() - t0
    final = {"val_loss": fixed_eval(model, val), "steps": args.max_steps, "train_time_s": total,
             "tokens_per_sec": tokens / max(total, 1e-9), "params": n_params, "mixer_params": model.mixer_params()}
    for ctx in (512, 1024):                      # optional length-extrapolation probe (cheap: two evals)
        if ctx > args.context_length:
            final[f"val_loss_ctx{ctx}"] = fixed_eval(model, val, ctx=ctx)
    final["cache_bytes_per_token_ctx256"] = cache_bytes(model.cfg, margs["num_layers"], margs["d_model"], 256) / 256
    save_final(model, margs, final, run_dir / "final.pt")
    json.dump(final, open(run_dir / "final.json", "w"), indent=1)
    if ckpt_file.exists():
        ckpt_file.unlink()
    print(f"[{args.run_name}] DONE val {final['val_loss']:.4f} "
          + " ".join(f"ctx{c} {final[f'val_loss_ctx{c}']:.4f}" for c in (512, 1024) if f"val_loss_ctx{c}" in final)
          + f" in {total / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------- eval
def cmd_eval(args) -> None:
    model, metrics = load_model(paths.require_ckpt("attn", f"{args.variant}.pt", args.ckpt), args.device)
    val = load_ids(args.val_path or paths.data_dir("dlm") / "tinystories_valid_ids.npy", args.device)
    print(f"checkpoint: {args.ckpt or paths.ckpt_path('attn', args.variant + '.pt')}  variant={model.cfg.variant} layers={model.kinds}")
    for ctx in [int(c) for c in args.contexts.split(",")]:
        print(f"  context {ctx:5d}: val loss {fixed_eval(model, val, ctx=ctx):.4f}")


# --------------------------------------------------------------------------- play / compare
def describe_cache(model: AttnLM, n_tokens: int) -> str:
    L, d = len(model.layers), model.token_embeddings.weight.shape[1]
    b = cache_bytes(model.cfg, L, d, n_tokens)
    per_tok = b / n_tokens
    at32k = cache_bytes(model.cfg, L, d, 32768)
    return f"{b / 1024:.1f} KiB after {n_tokens} tokens ({per_tok:,.0f} B/token; {at32k / 2**20:.1f} MiB at 32k)"


@torch.no_grad()
def play_one(model: AttnLM, tok: Tokenizer, prompt: str, max_tokens: int, temperature: float, top_p: float,
             seed: int, device: str) -> dict:
    ids = torch.tensor([tok.encode(prompt)], device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    generate(model, ids[:, :2], 2)                      # warm-up (CUDA init, allocator) so the timing is the loop's
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.time()
    out, caches = generate(model, ids, max_tokens, temperature, top_p, eos_id=tok.encode(EOS)[0], generator=gen)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.time() - t0
    new = out[0, ids.shape[1]:].tolist()
    n_total = out.shape[1]
    return {"text": tok.decode(new), "new": len(new), "seconds": dt, "tok_per_s": len(new) / max(dt, 1e-9),
            "cache_bytes": caches.num_bytes(), "formula_bytes": cache_bytes(model.cfg, len(model.layers),
                                                                           model.token_embeddings.weight.shape[1], n_total),
            "n_total": n_total}


def cmd_play(args) -> None:
    paths.set_threads()
    device = args.device
    path = paths.require_ckpt("attn", f"{args.variant}.pt", args.ckpt)
    model, metrics = load_model(path, device)
    tok = tokenizer()
    print(f"checkpoint: {path}")
    print(f"variant: {model.cfg.variant}  layers: {','.join(model.kinds)}  val loss: {metrics.get('val_loss', float('nan')):.4f}")
    r = play_one(model, tok, args.prompt, args.max_tokens, args.temperature, args.top_p, args.seed, device)
    print("\n=== generation ===")
    print(args.prompt + r["text"])
    print(f"\n=== cache ===\n{describe_cache(model, r['n_total'])}; real cache tensors: {r['cache_bytes']:,} bytes "
          f"(formula {r['formula_bytes']:,})\n{r['new']} tokens in {r['seconds']:.2f}s = {r['tok_per_s']:.0f} tok/s "
          f"({device}, batch 1, eager PyTorch)")


def cmd_compare(args) -> None:
    paths.set_threads()
    device = args.device
    tok = tokenizer()
    variants = VARIANTS if args.variants == "all" else tuple(args.variants.split(","))
    rows = []
    print(f"prompt: {args.prompt!r}\n")
    for v in variants:
        path = paths.ckpt_path("attn", f"{v}.pt")
        if not path.exists():
            print(f"[{v}] no checkpoint at {path} (bash scripts/download_checkpoints.sh attn, or train it)")
            continue
        model, metrics = load_model(path, device)
        r = play_one(model, tok, args.prompt, args.max_tokens, args.temperature, args.top_p, args.seed, device)
        L, d = len(model.layers), model.token_embeddings.weight.shape[1]
        rows.append((v, metrics.get("val_loss", float("nan")), r["cache_bytes"] / 1024, r["n_total"],
                     cache_bytes(model.cfg, L, d, 256) / 256, r["tok_per_s"]))
        print(f"[{v:6s}] {args.prompt}{r['text']}\n")
    print(f"{'variant':8s} {'val loss':>8s} {'cache used':>16s} {'B/token @256':>12s} {'tok/s':>7s}")
    for v, vl, kib, n, bpt, tps in rows:
        print(f"{v:8s} {vl:8.4f} {kib:8.1f} KiB/{n:3d}tok {bpt:12,.0f} {tps:7.0f}")


# --------------------------------------------------------------------------- bench
@torch.no_grad()
def bench_decode(model: AttnLM, batch: int, prompt_len: int, new: int, device: str, warmup: int = 1) -> dict:
    """Prefill ``prompt_len`` random tokens at ``batch`` sequences, then time ``new`` cached
    decode steps. Returns ms per step and generated tokens per second."""
    V = model.token_embeddings.weight.shape[0]
    model.set_absorb(True)
    for rep in range(warmup + 1):
        ids = torch.randint(0, V, (batch, prompt_len), device=device)
        caches = model.new_caches(batch, prompt_len + new, device)
        logits = model(ids, caches=caches)[:, -1]
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(new):
            nxt = logits.argmax(-1, keepdim=True)
            logits = model(nxt, caches=caches)[:, -1]
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.time() - t0
    model.set_absorb(False)
    return {"ms_per_step": 1000 * dt / new, "tok_per_s": batch * new / dt, "cache_bytes": caches.num_bytes()}


def cmd_bench(args) -> None:
    device = args.device
    variants = VARIANTS if args.variants == "all" else tuple(args.variants.split(","))
    batches = [int(b) for b in args.batches.split(",")]
    results = {}
    for v in variants:
        path = paths.ckpt_path("attn", f"{v}.pt")
        if path.exists():
            model, _ = load_model(path, device)
        else:
            model = build(AttnConfig(variant=v), dict(zip(MODEL_KEYS, (10000, 256, 512, 4, 16, 1344))), device).eval()
        results[v] = {}
        for b in batches:
            r = bench_decode(model, b, args.prompt_len, args.new, device)
            results[v][b] = r
            print(f"[{v:6s}] batch {b:3d}: {r['ms_per_step']:.2f} ms/step, {r['tok_per_s']:,.0f} tok/s, "
                  f"cache {r['cache_bytes'] / 2**20:.2f} MiB after {args.prompt_len + args.new} tokens", flush=True)
    if args.out:
        json.dump(results, open(args.out, "w"), indent=1)


# --------------------------------------------------------------------------- CLI
def add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--vocab_size", type=int, default=10000)
    p.add_argument("--context_length", type=int, default=256)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=16)
    p.add_argument("--d_ff", type=int, default=1344)
    d = AttnConfig()
    p.add_argument("--num_kv_heads", type=int, default=d.num_kv_heads, help="GQA KV heads (1 = MQA)")
    p.add_argument("--d_c", type=int, default=d.d_c, help="MLA latent rank")
    p.add_argument("--d_rope", type=int, default=d.d_rope, help="MLA decoupled RoPE dims per head")
    p.add_argument("--window", type=int, default=d.window, help="sliding window W")
    p.add_argument("--gdn_k_heads", type=int, default=d.gdn_k_heads, help="Gated DeltaNet key heads")
    p.add_argument("--gdn_v_heads", type=int, default=d.gdn_v_heads, help="Gated DeltaNet value heads (multiple of key heads)")
    p.add_argument("--gdn_head_dim", type=int, default=d.gdn_head_dim)
    p.add_argument("--gdn_conv", type=int, default=d.gdn_conv)
    p.add_argument("--gdn_chunk", type=int, default=d.gdn_chunk)
    p.add_argument("--hybrid_pattern", default=d.hybrid_pattern)
    p.add_argument("--rope_theta", type=float, default=d.rope_theta)
    p.add_argument("--rope_max_len", type=int, default=d.rope_max_len)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--variant", choices=VARIANTS, required=True)
    t.add_argument("--run_name", required=True)
    add_model_args(t)
    t.add_argument("--train_path", default=None)
    t.add_argument("--val_path", default=None)
    t.add_argument("--init_from_mha", default="", help="base MHA checkpoint to start from (GQA: mean-pooled KV heads)")
    t.add_argument("--batch_size", type=int, default=64)
    t.add_argument("--max_steps", type=int, default=5000)
    t.add_argument("--warmup_steps", type=int, default=500)
    t.add_argument("--max_lr", type=float, default=1e-3)
    t.add_argument("--min_lr", type=float, default=1e-4)
    t.add_argument("--weight_decay", type=float, default=0.01)
    t.add_argument("--max_grad_norm", type=float, default=1.0)
    t.add_argument("--eval_interval", type=int, default=250)
    t.add_argument("--eval_iters", type=int, default=20)
    t.add_argument("--log_interval", type=int, default=25)
    t.add_argument("--ckpt_interval", type=int, default=1000)
    t.add_argument("--no_resume", action="store_true")
    t.add_argument("--seed", type=int, default=42)
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("eval")
    e.add_argument("--variant", choices=VARIANTS, default="mha")
    e.add_argument("--ckpt", default=None)
    e.add_argument("--val_path", default=None)
    e.add_argument("--contexts", default="256,512,1024")
    e.set_defaults(fn=cmd_eval)

    for name, fn in (("play", cmd_play), ("compare", cmd_compare)):
        s = sub.add_parser(name)
        if name == "play":
            s.add_argument("--variant", choices=VARIANTS, default="mla")
            s.add_argument("--ckpt", default=None, help="default data/attn/ckpt/<variant>.pt")
        else:
            s.add_argument("--variants", default="all", help="comma-separated subset of " + ",".join(VARIANTS))
        s.add_argument("--prompt", default="Once upon a time")
        s.add_argument("--max-tokens", dest="max_tokens", type=int, default=60)
        s.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
        s.add_argument("--top-p", dest="top_p", type=float, default=0.9)
        s.add_argument("--seed", type=int, default=0)
        s.set_defaults(fn=fn)

    b = sub.add_parser("bench")
    b.add_argument("--variants", default="all")
    b.add_argument("--batches", default="1,64")
    b.add_argument("--prompt_len", type=int, default=128)
    b.add_argument("--new", type=int, default=128)
    b.add_argument("--out", default="")
    b.set_defaults(fn=cmd_bench)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
