"""Data, training, evaluation and play for Module 18 (modules/18_specdec/README.md).

    # 1. continuations sampled FROM THE TARGET (the drafters' training data; ~3 min on one H200)
    python -m nano_everything.specdec.train gen-data
    # 2. one drafter per run (each well under 30 GPU-minutes; see the handout's §5)
    python -m nano_everything.specdec.train train --method draft_lm --run_name draft_lm --max_steps 3000
    python -m nano_everything.specdec.train train --method medusa   --run_name medusa
    python -m nano_everything.specdec.train train --method eagle    --run_name eagle
    python -m nano_everything.specdec.train train --method dflash   --run_name dflash --block 16 --gamma_w 7
    # 3. τ and wall-clock speedup of every released drafter against the plain loop
    python -m nano_everything.specdec.train bench                      # GPU if available
    python -m nano_everything.specdec.train bench --device cpu
    # 4. watch one prompt being drafted and verified
    python -m nano_everything.specdec.train play --method dflash --prompt "Once upon a time"

Runs write ``metrics.jsonl``, ``config.json``, a resumable ``ckpt.pt`` and a model-only
``final.pt`` to ``data/specdec/runs/<run_name>/``. ``play`` and ``bench`` default to the
released checkpoints ``data/specdec/ckpt/<name>.pt``; the target is the released base model
``data/base/ckpt/tinystories.pt`` (``bash scripts/download_checkpoints.sh base specdec``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from nano_everything.core import paths
from nano_everything.core.modules import Tokenizer, TransformerLM, cross_entropy, gradient_clipping, lr_cosine_schedule
from nano_everything.specdec import reference as R

EOS = "<|endoftext|>"
TARGET_ARGS = dict(vocab_size=10000, context_length=256, d_model=512, num_layers=4, num_heads=16, d_ff=1344)
DRAFT_LM_ARGS = dict(vocab_size=10000, context_length=256, d_model=256, num_layers=2, num_heads=4, d_ff=672)
SEQ_LEN, PREFIX_LEN = 256, 32
MAX_LEN = 2048


# --------------------------------------------------------------------------- loading
def tokenizer() -> Tokenizer:
    return Tokenizer.from_files(str(paths.TOKENIZER_VOCAB), str(paths.TOKENIZER_MERGES), special_tokens=[EOS])


def load_target(path=None, device: str = "cpu") -> R.CachedLM:
    """The frozen base LM wrapped in :class:`reference.CachedLM` (RoPE table extended to MAX_LEN)."""
    p = paths.require_ckpt("base", "tinystories.pt", path)
    ck = torch.load(p, map_location=device, weights_only=False)
    lm = TransformerLM(**TARGET_ARGS)
    lm.load_state_dict(ck["model"] if "model" in ck else ck)
    lm.to(device)
    return R.CachedLM(R.freeze(lm), max_len=MAX_LEN).to(device)


def load_ids(path, device) -> torch.Tensor:
    arr = np.load(path, mmap_mode="r")
    return torch.from_numpy(np.asarray(arr).astype(np.int16)).to(device)


def get_batch(data: torch.Tensor, batch: int, ctx: int, gen: torch.Generator):
    idx = torch.randint(0, data.numel() - ctx - 1, (batch,), generator=gen, device=data.device)
    rows = data[idx[:, None] + torch.arange(ctx + 1, device=data.device)].long()
    return rows[:, :-1], rows[:, 1:]


def save_drafter(drafter: R.Drafter, method: str, kw: dict, metrics: dict, path: Path) -> None:
    sd = drafter.draft.lm.state_dict() if method == "draft_lm" else drafter.state_dict()
    torch.save({"method": method, "kw": kw, "state_dict": sd, "metrics": metrics}, path)


def load_drafter(name: str, target: R.CachedLM, device: str = "cpu", path=None, gamma: int | None = None) -> R.Drafter:
    """Build the drafter saved as ``data/specdec/ckpt/<name>.pt`` (or ``path``) around ``target``."""
    p = paths.require_ckpt("specdec", f"{name}.pt", path)
    ck = torch.load(p, map_location=device, weights_only=False)
    kw = dict(ck["kw"])
    if gamma is not None and ck["method"] in ("draft_lm", "eagle"):
        kw["gamma"] = gamma
    if ck["method"] == "draft_lm":
        lm = TransformerLM(**{k: kw[k] for k in DRAFT_LM_ARGS})
        lm.load_state_dict(ck["state_dict"])
        lm.to(device)
        drafter = R.DraftLMDrafter(R.CachedLM(R.freeze(lm), max_len=MAX_LEN).to(device), gamma=kw.get("gamma", 4))
    else:
        drafter = R.build_drafter(ck["method"], target, **kw)
        drafter.load_state_dict(ck["state_dict"])
        drafter.to(device)
    drafter.metrics = ck.get("metrics", {})
    return R.freeze(drafter)


# --------------------------------------------------------------------------- data from the target
def story_starts(ids: torch.Tensor, eos: int, n: int, prefix: int, gen: torch.Generator) -> torch.Tensor:
    """``(n, prefix)`` windows that begin right after an EOS token (a story opening)."""
    pos = (ids == eos).nonzero().squeeze(-1) + 1
    pos = pos[pos + prefix < ids.numel()]
    pick = pos[torch.randperm(pos.numel(), generator=gen, device=ids.device)[:n]]
    return ids[pick[:, None] + torch.arange(prefix, device=ids.device)].long()


@torch.no_grad()
def cmd_gen_data(args) -> None:
    device = args.device
    torch.manual_seed(args.seed)
    target = load_target(args.target, device)
    out_dir = paths.data_dir("specdec")
    out_dir.mkdir(parents=True, exist_ok=True)
    eos = tokenizer().encode(EOS)[0]
    for split, n in (("train", args.n_train), ("valid", args.n_valid)):
        src = load_ids(paths.data_dir("dlm") / f"tinystories_{split}_ids.npy", device)
        gen = torch.Generator(device=device).manual_seed(args.seed + (0 if split == "train" else 1))
        prefixes = story_starts(src, eos, n, PREFIX_LEN, gen)
        rows, t0 = [], time.time()
        for i in range(0, n, args.batch_size):
            pre = prefixes[i:i + args.batch_size]
            rows.append(R.sample_generate(target, pre, SEQ_LEN - PREFIX_LEN, args.temperature, gen).to(torch.int16).cpu())
            if (i // args.batch_size) % 10 == 0:
                print(f"[gen-data] {split} {i + pre.shape[0]}/{n} sequences, {time.time() - t0:.0f}s", flush=True)
        arr = torch.cat(rows).numpy().astype(np.uint16)
        np.save(out_dir / f"target_{split}_ids.npy", arr)
        print(f"[gen-data] wrote {out_dir / f'target_{split}_ids.npy'} {arr.shape} ({arr.size / 1e6:.1f}M tokens, {time.time() - t0:.0f}s)")
    json.dump({"prefix_len": PREFIX_LEN, "seq_len": SEQ_LEN, "temperature": args.temperature, "n_train": args.n_train,
               "n_valid": args.n_valid, "target": str(args.target or paths.ckpt_path("base", "tinystories.pt"))},
              open(out_dir / "target_data.json", "w"), indent=1)


# --------------------------------------------------------------------------- training
def drafter_kw(args) -> dict:
    if args.method == "medusa":
        return {"num_heads": args.medusa_heads}
    if args.method == "eagle":
        return {"gamma": args.gamma}
    if args.method == "dflash":
        return {"num_layers": args.num_layers, "block": args.block, "feature_layers": tuple(int(x) for x in args.feature_layers.split(",")),
                "ctx_source": args.ctx_source}
    return {**DRAFT_LM_ARGS, "gamma": args.gamma}


def drafter_loss(method: str, drafter: R.Drafter, target: R.CachedLM, x: torch.Tensor, args, gen: torch.Generator) -> torch.Tensor:
    """One training loss for the feature drafters on a batch ``x (B, T)`` of target-generated tokens."""
    with torch.no_grad():
        out = target(x)
    B, T = x.shape
    if method == "medusa":
        return R.medusa_loss(drafter.heads(out.final), x, args.medusa_decay)
    if method == "eagle":
        f = out.hidden[-1]
        pred = drafter(f[:, :T - 2], x[:, 1:T - 1], torch.arange(1, T - 1, device=x.device))
        loss, _, _ = R.eagle_loss(pred, f[:, 1:T - 1], drafter.head(pred), x[:, 1:])
        return loss
    # dflash
    anchors = torch.randint(0, T - drafter.block + 1, (B, args.blocks_per_seq), generator=gen, device=x.device)
    bids, pos, labels = R.make_blocks(x, anchors, drafter.block, drafter.mask_id)
    mask = R.dflash_training_mask(anchors, drafter.block, T)
    h_ctx = drafter.fuse_features(out.hidden, x)
    logits = drafter(bids.reshape(B, -1), pos.reshape(B, -1), h_ctx, torch.arange(T, device=x.device), mask)
    w = R.loss_weights(drafter.block, args.gamma_w).to(x.device)
    return R.dflash_loss(logits.reshape(B, args.blocks_per_seq, drafter.block, -1), labels, w)


@torch.no_grad()
def eval_tau(target: R.CachedLM, drafter: R.Drafter, prompts: torch.Tensor, n_new: int) -> dict:
    """Greedy τ over held-out prompts ``(N, P)`` and whether every output equals the plain loop's."""
    taus, acc, lossless = [], [], True
    for i in range(prompts.shape[0]):
        ids = prompts[i:i + 1]
        out, st = R.speculative_generate(target, drafter, ids, n_new)
        taus.append(st.tau)
        acc.append(st.acceptance_rate)
        lossless &= torch.equal(out, R.greedy_generate(target, ids, n_new))
    return {"tau": float(np.mean(taus)), "tau_per_prompt": taus, "acceptance_rate": float(np.mean(acc)), "lossless": lossless}


def held_out_prompts(device: str, n: int = 16, seed: int = 123) -> torch.Tensor:
    """``n`` story openings (32 tokens) from the TinyStories validation split: never seen by
    the target, never used to generate drafter training data."""
    val = load_ids(paths.data_dir("dlm") / "tinystories_valid_ids.npy", device)
    eos = tokenizer().encode(EOS)[0]
    gen = torch.Generator(device=device).manual_seed(seed)
    return story_starts(val, eos, n, PREFIX_LEN, gen)


def cmd_train(args) -> None:
    device = args.device
    torch.manual_seed(args.seed)
    run_dir = paths.run_dir("specdec", args.run_name)
    target = load_target(args.target, device)
    kw = drafter_kw(args)
    if args.method == "draft_lm":
        lm = TransformerLM(**{k: kw[k] for k in DRAFT_LM_ARGS}).to(device)
        drafter = R.DraftLMDrafter(R.CachedLM(lm, max_len=MAX_LEN).to(device), gamma=args.gamma)
        params = list(lm.parameters())
        train = load_ids(paths.data_dir("dlm") / "tinystories_train_ids.npy", device)
        val = load_ids(paths.data_dir("dlm") / "tinystories_valid_ids.npy", device)
    else:
        drafter = R.build_drafter(args.method, target, **kw).to(device)
        params = [p for p in drafter.parameters() if p.requires_grad]
        train = paths.require_file(paths.data_dir("specdec") / "target_train_ids.npy", "target-generated data",
                                   "python -m nano_everything.specdec.train gen-data")
        train = torch.from_numpy(np.load(train).astype(np.int64)).to(device)
        val = torch.from_numpy(np.load(paths.data_dir("specdec") / "target_valid_ids.npy").astype(np.int64)).to(device)
    n_params = sum(p.numel() for p in params)
    print(f"[{args.run_name}] method={args.method} kw={kw} trainable params={n_params:,}", flush=True)
    opt = torch.optim.AdamW(params, lr=args.max_lr, weight_decay=args.weight_decay, betas=(0.9, 0.95), fused=device.startswith("cuda"))
    step0 = 0
    ckpt_file = run_dir / "ckpt.pt"
    module = drafter.draft.lm if args.method == "draft_lm" else drafter
    if ckpt_file.exists() and not args.no_resume:
        ck = torch.load(ckpt_file, map_location=device, weights_only=False)
        module.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step0 = ck["step"]
        print(f"[{args.run_name}] resumed at step {step0}")
    json.dump({"args": {k: v for k, v in vars(args).items() if k != "fn"}, "kw": kw, "params": n_params},
              open(run_dir / "config.json", "w"), indent=1)
    log = open(run_dir / "metrics.jsonl", "a" if step0 else "w")
    gen = torch.Generator(device=device).manual_seed(args.seed + step0)
    vgen = torch.Generator(device=device).manual_seed(7)
    prompts = held_out_prompts(device, 8)

    def batch(data, g):
        if args.method == "draft_lm":
            return get_batch(data, args.batch_size, SEQ_LEN, g)[0]
        idx = torch.randint(0, data.shape[0], (args.batch_size,), generator=g, device=device)
        return data[idx]

    def loss_fn(x):
        if args.method == "draft_lm":
            logits = drafter.draft.lm(x[:, :-1])
            return cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        return drafter_loss(args.method, drafter, target, x, args, gen)

    module.train()
    t0, tokens = time.time(), 0
    for step in range(step0, args.max_steps):
        lr = lr_cosine_schedule(step, args.max_lr, args.min_lr, args.warmup_steps, args.max_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        x = batch(train, gen)
        loss = loss_fn(x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gradient_clipping(params, args.max_grad_norm)
        opt.step()
        tokens += x.numel()
        last = step == args.max_steps - 1
        if step % args.log_interval == 0 or last:
            el = time.time() - t0
            rec = {"step": step, "train_loss": loss.item(), "lr": lr, "elapsed_s": el, "tokens_per_sec": tokens / max(el, 1e-9)}
            if step % args.eval_interval == 0 or last:
                module.eval()
                with torch.no_grad():
                    vl = float(np.mean([loss_fn(batch(val, vgen)).item() for _ in range(args.eval_iters)]))
                    tau = eval_tau(target, drafter, prompts, 48)
                module.train()
                rec.update({"val_loss": vl, "tau": tau["tau"], "acceptance_rate": tau["acceptance_rate"], "lossless": tau["lossless"]})
                print(f"[{args.run_name}] step {step} train {rec['train_loss']:.4f} val {vl:.4f} tau {tau['tau']:.2f} "
                      f"acc {tau['acceptance_rate']:.2f} lossless {tau['lossless']} lr {lr:.2e} {el / 60:.1f} min", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if (step + 1) % args.ckpt_interval == 0 and not last:
            torch.save({"model": module.state_dict(), "opt": opt.state_dict(), "step": step + 1}, ckpt_file)
    total = time.time() - t0
    module.eval()
    with torch.no_grad():
        vl = float(np.mean([loss_fn(batch(val, vgen)).item() for _ in range(args.eval_iters)]))
        tau = eval_tau(target, drafter, held_out_prompts(device, 16), 128)
    final = {"val_loss": vl, "tau": tau["tau"], "acceptance_rate": tau["acceptance_rate"], "lossless": tau["lossless"],
             "steps": args.max_steps, "train_time_s": total, "params": n_params, "method": args.method, "kw": kw}
    save_drafter(drafter, args.method, kw, final, run_dir / "final.pt")
    json.dump(final, open(run_dir / "final.json", "w"), indent=1)
    if ckpt_file.exists():
        ckpt_file.unlink()
    print(f"[{args.run_name}] DONE val {vl:.4f} tau {tau['tau']:.2f} acc {tau['acceptance_rate']:.2f} lossless {tau['lossless']} "
          f"in {total / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------- bench
def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def time_plain(target: R.CachedLM, prompts: torch.Tensor, n_new: int, device: str) -> tuple[float, list[torch.Tensor]]:
    outs, total = [], 0.0
    for i in range(prompts.shape[0]):
        _sync(device)
        t0 = time.perf_counter()
        outs.append(R.greedy_generate(target, prompts[i:i + 1], n_new))
        _sync(device)
        total += time.perf_counter() - t0
    return total, outs


@torch.no_grad()
def time_spec(target: R.CachedLM, drafter: R.Drafter, prompts: torch.Tensor, n_new: int, device: str, refs: list[torch.Tensor]) -> dict:
    total, taus, acc, lossless = 0.0, [], [], True
    for i in range(prompts.shape[0]):
        _sync(device)
        t0 = time.perf_counter()
        out, st = R.speculative_generate(target, drafter, prompts[i:i + 1], n_new)
        _sync(device)
        total += time.perf_counter() - t0
        taus.append(st.tau)
        acc.append(st.acceptance_rate)
        lossless &= torch.equal(out, refs[i])
    return {"seconds": total, "tau": float(np.mean(taus)), "acceptance_rate": float(np.mean(acc)), "lossless": lossless,
            "tau_per_prompt": taus}


def bench_specs(args) -> list[tuple[str, str, dict]]:
    """(label, checkpoint name, overrides) rows of the §5 table, in order."""
    rows = [("draft LM (2L d256), γ=4", "draft_lm", {"gamma": 4}),
            ("draft LM (2L d256), γ=8", "draft_lm", {"gamma": 8}),
            ("Medusa, K=4", "medusa", {}),
            ("EAGLE (1L), γ=4", "eagle", {"gamma": 4}),
            ("EAGLE (1L), γ=8", "eagle", {"gamma": 8}),
            ("DFlash (2L), block 16", "dflash", {}),
            ("DFlash block 16 run at block 8", "dflash", {"block": 8}),
            ("DFlash trained at block 8", "dflash_b8", {}),
            ("DFlash trained at block 4", "dflash_b4", {}),
            ("DFlash block 16, token context (no target features)", "dflash_tokens", {}),
            ("DFlash block 16, no loss decay (uniform w_k)", "dflash_nodecay", {})]
    if args.methods != "all":
        keep = set(args.methods.split(","))
        rows = [r for r in rows if r[1] in keep]
    return rows


def cmd_bench(args) -> None:
    device = args.device
    paths.set_threads(args.threads)
    target = load_target(args.target, device)
    prompts = held_out_prompts(device, args.n_prompts)
    # warm-up (CUDA init / allocator) then the baseline
    R.greedy_generate(target, prompts[:1], 8)
    t_plain, refs = time_plain(target, prompts, args.n_new, device)
    n_tok = prompts.shape[0] * args.n_new
    print(f"device {device}: {prompts.shape[0]} held-out prompts × {args.n_new} new tokens, greedy")
    print(f"{'method':52s} {'τ':>5s} {'acc':>5s} {'tok/s':>7s} {'speedup':>8s} lossless")
    print(f"{'target alone (plain cached loop)':52s} {1.0:5.2f} {'':5s} {n_tok / t_plain:7.1f} {1.0:8.2f}x -")
    results = {"device": device, "n_prompts": int(prompts.shape[0]), "n_new": args.n_new, "plain_seconds": t_plain,
               "plain_tok_per_s": n_tok / t_plain, "rows": []}
    for label, name, over in bench_specs(args):
        p = paths.ckpt_path("specdec", f"{name}.pt")
        if not p.exists():
            print(f"{label:52s} (no checkpoint at {p})")
            continue
        drafter = load_drafter(name, target, device, gamma=over.get("gamma"))
        if "block" in over:
            drafter.block, drafter.gamma = over["block"], over["block"] - 1
        R.speculative_generate(target, drafter, prompts[:1], 8)      # warm-up
        r = time_spec(target, drafter, prompts, args.n_new, device, refs)
        r.update({"label": label, "name": name, "overrides": over, "tok_per_s": n_tok / r["seconds"],
                  "speedup": t_plain / r["seconds"], "params": R.count_parameters(drafter, trainable_only=False)})
        results["rows"].append(r)
        print(f"{label:52s} {r['tau']:5.2f} {r['acceptance_rate']:5.2f} {r['tok_per_s']:7.1f} {r['speedup']:8.2f}x {r['lossless']}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(results, open(args.out, "w"), indent=1)
        print(f"wrote {args.out}")


# --------------------------------------------------------------------------- play
GREEN, CYAN, RED, YELLOW, DIM, RESET = "\033[32m", "\033[36m", "\033[31m", "\033[33m", "\033[2m", "\033[0m"


def render_marked(tok: Tokenizer, prompt_ids: list[int], stats: R.SpecStats, color: bool) -> str:
    """Prompt, then per verification step the accepted drafts and the bonus / replacement
    token. Colour: green = accepted draft, cyan = bonus / corrected token (the one the target
    supplied). Plain: ``[accepted drafts]{bonus}``."""
    parts = [(YELLOW if color else "") + tok.decode(prompt_ids) + (RESET if color else "")]
    for s in stats.steps:
        n = s["accepted"]
        acc, bonus = s["committed"][:n], s["committed"][n:]
        if color:
            parts.append(GREEN + tok.decode(acc) + RESET + CYAN + tok.decode(bonus) + RESET)
        else:
            parts.append((f"[{tok.decode(acc)}]" if acc else "") + (f"{{{tok.decode(bonus)}}}" if bonus else ""))
    return "".join(parts)


def cmd_play(args) -> None:
    device = args.device
    paths.set_threads(args.threads)
    color = sys.stdout.isatty() and not args.no_color
    target = load_target(args.target, device)
    drafter = load_drafter(args.method if args.ckpt is None else Path(args.ckpt).stem, target, device, args.ckpt, gamma=args.gamma)
    if args.block and hasattr(drafter, "block"):
        drafter.block, drafter.gamma = args.block, args.block - 1
    tok = tokenizer()
    ids = torch.tensor([tok.encode(args.prompt)], device=device)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    eos = tok.encode(EOS)[0]
    R.speculative_generate(target, drafter, ids[:, :2], 4)          # warm-up
    _sync(device)
    t0 = time.perf_counter()
    out, stats = R.speculative_generate(target, drafter, ids, args.max_tokens, args.temperature, eos_id=eos, generator=gen)
    _sync(device)
    t_spec = time.perf_counter() - t0
    _sync(device)
    t0 = time.perf_counter()
    plain = R.greedy_generate(target, ids, out.shape[1] - ids.shape[1], eos_id=eos)
    _sync(device)
    t_plain = time.perf_counter() - t0
    m = getattr(drafter, "metrics", {})
    print(f"target: {args.target or paths.ckpt_path('base', 'tinystories.pt')}  drafter: {args.method} "
          f"(γ = {drafter.gamma}, {R.count_parameters(drafter, False):,} params"
          + (f", trained τ {m['tau']:.2f}" if "tau" in m else "") + ")")
    print(f"mode: {'greedy' if args.temperature <= 0 else f'sampled, temperature {args.temperature}'}; "
          f"{'green = accepted draft, cyan = bonus or corrected token' if color else '[accepted drafts]{bonus or corrected token}'}\n")
    print(render_marked(tok, ids[0].tolist(), stats, color))
    n_new = out.shape[1] - ids.shape[1]
    print(f"\n{n_new} tokens in {stats.num_steps} verification steps: τ = {stats.tau:.2f} tokens/step, "
          f"acceptance {stats.acceptance_rate:.0%} of {sum(s['gamma'] for s in stats.steps)} drafts")
    print(f"speculative {t_spec:.2f}s ({n_new / t_spec:.0f} tok/s) vs plain loop {t_plain:.2f}s ({n_new / t_plain:.0f} tok/s): "
          f"{t_plain / t_spec:.2f}x ({device}, batch 1, eager PyTorch)")
    if args.temperature <= 0:
        print("lossless:", "yes, identical to the plain greedy loop" if torch.equal(out, plain) else "NO — outputs differ")
    if args.trace:
        print("\n=== trace ===")
        for i, s in enumerate(stats.steps):
            n = s["accepted"]
            drafts = [tok.decode([t]) for t in s["draft"]]
            marked = "".join((GREEN if color else "") + d + (RESET if color else "") for d in drafts[:n])
            if n < len(drafts):
                marked += (RED if color else "~") + drafts[n] + (RESET if color else "~")
                if n + 1 < len(drafts):
                    marked += (DIM if color else "") + "".join(drafts[n + 1:]) + (RESET if color else "")
            bonus = tok.decode(s["committed"][n:])
            print(f"step {i + 1:3d}  accepted {n:2d}/{s['gamma']:2d}  draft: {marked!s}  → {(CYAN if color else '{') + bonus + (RESET if color else '}')}")


# --------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--target", default=None, help="base LM checkpoint (default data/base/ckpt/tinystories.pt)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen-data")
    g.add_argument("--n_train", type=int, default=65536)
    g.add_argument("--n_valid", type=int, default=2048)
    g.add_argument("--batch_size", type=int, default=512)
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(fn=cmd_gen_data)

    t = sub.add_parser("train")
    t.add_argument("--method", choices=R.METHODS, required=True)
    t.add_argument("--run_name", required=True)
    t.add_argument("--gamma", type=int, default=4, help="drafts per step for draft_lm / eagle")
    t.add_argument("--medusa_heads", type=int, default=4)
    t.add_argument("--medusa_decay", type=float, default=0.8)
    t.add_argument("--num_layers", type=int, default=2, help="DFlash draft layers")
    t.add_argument("--block", type=int, default=16, help="DFlash block size (anchor + B−1 masks)")
    t.add_argument("--feature_layers", default="1,2,3", help="target layers whose hidden states DFlash injects")
    t.add_argument("--ctx_source", choices=("features", "tokens"), default="features")
    t.add_argument("--gamma_w", type=float, default=7.0, help="DFlash loss-weight decay (0 = uniform)")
    t.add_argument("--blocks_per_seq", type=int, default=8)
    t.add_argument("--batch_size", type=int, default=64)
    t.add_argument("--max_steps", type=int, default=8000)
    t.add_argument("--warmup_steps", type=int, default=300)
    t.add_argument("--max_lr", type=float, default=1e-3)
    t.add_argument("--min_lr", type=float, default=1e-4)
    t.add_argument("--weight_decay", type=float, default=0.01)
    t.add_argument("--max_grad_norm", type=float, default=1.0)
    t.add_argument("--eval_interval", type=int, default=500)
    t.add_argument("--eval_iters", type=int, default=10)
    t.add_argument("--log_interval", type=int, default=25)
    t.add_argument("--ckpt_interval", type=int, default=1000)
    t.add_argument("--no_resume", action="store_true")
    t.add_argument("--seed", type=int, default=42)
    t.set_defaults(fn=cmd_train)

    b = sub.add_parser("bench")
    b.add_argument("--methods", default="all", help="comma-separated checkpoint names, or all")
    b.add_argument("--n_prompts", type=int, default=16)
    b.add_argument("--n_new", type=int, default=128)
    b.add_argument("--threads", type=int, default=8)
    b.add_argument("--out", default="")
    b.set_defaults(fn=cmd_bench)

    p = sub.add_parser("play")
    p.add_argument("--method", default="dflash", help="checkpoint name under data/specdec/ckpt/")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--max-tokens", dest="max_tokens", type=int, default=96)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (lossless check printed)")
    p.add_argument("--gamma", type=int, default=None, help="override γ for draft_lm / eagle")
    p.add_argument("--block", type=int, default=None, help="override the DFlash block size at inference")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--trace", action="store_true", help="print every verification step")
    p.add_argument("--no-color", dest="no_color", action="store_true")
    p.set_defaults(fn=cmd_play)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
