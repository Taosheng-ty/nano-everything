"""Train dense or MoE TinyStories models for the MoE tutorial (modules/09_moe/README.md).

Examples (one GPU):
    # dense baseline, assignment spec
    python -m nano_everything.moe.train --run_name dense --arch dense --max_steps 5000
    # MoE, active-params matched to dense (8 experts of d_ff 672, top-2)
    python -m nano_everything.moe.train --run_name moe_active --arch moe --num_experts 8 --top_k 2 --d_ff_expert 672
    # upcycle from the dense checkpoint
    python -m nano_everything.moe.train --run_name upcycled --arch moe --num_experts 8 --top_k 2 --d_ff_expert 1344 \
        --init_from_dense $NANO_DATA/base/ckpt/tinystories.pt --upcycle_mode copy

Every run writes ``metrics.jsonl`` (train/val loss, tokens/sec, expert utilization per
layer) and ``final.json`` (fixed-protocol validation loss, parameter counts) to
``<out_dir>/<run_name>/`` and the final checkpoint to ``<out_dir>/<run_name>/final.pt``.
``<out_dir>`` defaults to ``data/moe/runs`` and the tokenized TinyStories ids are read from
``data/dlm/`` (``python -m nano_everything.core.prepare_tinystories`` writes them); see ``nano_everything/core/paths.py`` for the data root.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from nano_everything.core.modules import (AdamW, TransformerLM, cross_entropy, get_batch, gradient_clipping,
                                  lr_cosine_schedule)
from nano_everything.core import paths
from nano_everything.moe.reference import MoEConfig, MoETransformerLM, param_breakdown, upcycle_from_dense



def build_model(args, device):
    if args.arch == "dense":
        model = TransformerLM(args.vocab_size, args.context_length, args.d_model, args.num_layers,
                              args.num_heads, args.d_ff).to(device)
        if args.init_from_dense:  # "continue training the dense model" control for the upcycling experiment
            ck = torch.load(args.init_from_dense, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
        return model
    cfg = MoEConfig(num_experts=args.num_experts, top_k=args.top_k, d_ff_expert=args.d_ff_expert,
                    num_shared=args.num_shared, d_ff_shared=args.d_ff_shared or None,
                    renormalize=not args.no_renormalize, dispatch=args.dispatch,
                    capacity_factor=args.capacity_factor, aux_loss_coef=args.aux_loss_coef,
                    z_loss_coef=args.z_loss_coef, bias_update_rate=args.bias_update_rate)
    model = MoETransformerLM(args.vocab_size, args.context_length, args.d_model, args.num_layers,
                             args.num_heads, args.d_ff, cfg).to(device)
    if args.init_from_dense:
        ck = torch.load(args.init_from_dense, map_location=device, weights_only=False)
        upcycle_from_dense(ck["model"], model, mode=args.upcycle_mode)
    return model


@torch.no_grad()
def fixed_eval(model, val, device, batches=100, seed=1234):
    """Validation loss on a fixed set of seeded batches: comparable across runs."""
    model.eval()
    torch.manual_seed(seed)
    np.random.seed(seed)
    tot = 0.0
    for _ in range(batches):
        x, y = get_batch(val, 64, 256, device)
        lg = model(x)
        tot += cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1)).item()
    model.train()
    return tot / batches


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", required=True)
    p.add_argument("--arch", choices=["dense", "moe"], default="moe")
    p.add_argument("--train_path", default=None, help="default data/dlm/tinystories_train_ids.npy")
    p.add_argument("--val_path", default=None, help="default data/dlm/tinystories_valid_ids.npy")
    p.add_argument("--out_dir", default=None, help="default data/moe/runs")
    p.add_argument("--vocab_size", type=int, default=10000)
    p.add_argument("--context_length", type=int, default=256)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=16)
    p.add_argument("--d_ff", type=int, default=1344)
    # MoE
    p.add_argument("--num_experts", type=int, default=8)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--d_ff_expert", type=int, default=672)
    p.add_argument("--num_shared", type=int, default=0)
    p.add_argument("--d_ff_shared", type=int, default=0)
    p.add_argument("--no_renormalize", action="store_true")
    p.add_argument("--dispatch", default="sorted")
    p.add_argument("--capacity_factor", type=float, default=None)
    p.add_argument("--aux_loss_coef", type=float, default=0.01)
    p.add_argument("--z_loss_coef", type=float, default=0.0)
    p.add_argument("--bias_update_rate", type=float, default=0.0)
    p.add_argument("--init_from_dense", default="")
    p.add_argument("--upcycle_mode", default="copy")
    # optim
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_steps", type=int, default=5000)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--max_lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=20)
    p.add_argument("--log_interval", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run_dir = os.path.join(args.out_dir, args.run_name) if args.out_dir else str(paths.run_dir("moe", args.run_name))
    os.makedirs(run_dir, exist_ok=True)
    train = np.load(args.train_path or paths.data_dir("dlm") / "tinystories_train_ids.npy", mmap_mode="r")
    val = np.load(args.val_path or paths.data_dir("dlm") / "tinystories_valid_ids.npy", mmap_mode="r")
    model = build_model(args, args.device)
    pb = param_breakdown(model)
    print(f"[{args.run_name}] params total={pb['total']:,} active={pb['active']:,} ffn/experts={pb['ffn_or_experts']:,}")
    opt = AdamW(model.parameters(), lr=args.max_lr, weight_decay=args.weight_decay)
    log = open(os.path.join(run_dir, "metrics.jsonl"), "w")
    json.dump({"args": vars(args), "params": pb}, open(os.path.join(run_dir, "config.json"), "w"), indent=1)

    is_moe = isinstance(model, MoETransformerLM)
    t_start = time.time()
    tokens = 0
    model.train()
    for step in range(args.max_steps):
        lr = lr_cosine_schedule(step, args.max_lr, args.min_lr, args.warmup_steps, args.max_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train, args.batch_size, args.context_length, args.device)
        logits = model(x)
        lm_loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        aux = model.aux_loss() if is_moe else torch.zeros((), device=args.device)
        loss = lm_loss + aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gradient_clipping(model.parameters(), args.max_grad_norm)
        opt.step()
        tokens += x.numel()
        if step % args.log_interval == 0 or step == args.max_steps - 1:
            rec = {"step": step, "train_loss": lm_loss.item(), "aux_loss": aux.item(), "lr": lr,
                   "elapsed_s": time.time() - t_start, "tokens_per_sec": tokens / (time.time() - t_start)}
            if is_moe:
                util = model.expert_utilization()
                rec["utilization"] = util.tolist()
                rec["dropped"] = [m.stats.dropped_tokens for m in model.moe_layers()]
            if step % args.eval_interval == 0 or step == args.max_steps - 1:
                model.eval()
                with torch.no_grad():
                    vl = 0.0
                    for _ in range(args.eval_iters):
                        vx, vy = get_batch(val, args.batch_size, args.context_length, args.device)
                        vlg = model(vx)
                        vl += cross_entropy(vlg.view(-1, vlg.size(-1)), vy.view(-1)).item()
                model.train()
                rec["val_loss"] = vl / args.eval_iters
                print(f"[{args.run_name}] step {step} train {lm_loss.item():.4f} aux {aux.item():.4f} "
                      f"val {rec['val_loss']:.4f} tok/s {rec['tokens_per_sec']:.0f}", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    total_time = time.time() - t_start
    final_val = fixed_eval(model, val, args.device)
    torch.save({"model": model.state_dict(), "args": vars(args)}, os.path.join(run_dir, "final.pt"))
    summary = {"run_name": args.run_name, "final_val_loss": final_val, "train_time_s": total_time,
               "tokens_per_sec": tokens / total_time, "params": pb, "steps": args.max_steps}
    if is_moe:
        model.eval()
        with torch.no_grad():
            vx, _ = get_batch(val, 64, 256, args.device)
            model(vx)
        summary["final_utilization"] = model.expert_utilization().tolist()
    json.dump(summary, open(os.path.join(run_dir, "final.json"), "w"), indent=1)
    print(f"[{args.run_name}] DONE final fixed val loss {final_val:.4f} in {total_time / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
