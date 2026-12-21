"""Train a masked-diffusion LM on TinyStories (modules/03_dlm/README.md, "Training").

Example (one H200, ~1.5 GPU-hours; pick the GPU with CUDA_VISIBLE_DEVICES):

    python -m nano_everything.dlm.train --run main --max-steps 60000 --batch-size 128 --publish

Data defaults to ``$NANO_DATA/dlm/tinystories_{train,valid}_ids.npy`` (see ``paths.py``;
copy or tokenize them there first), runs go to ``$NANO_DATA/dlm/runs/<run>``.
Everything model-side comes from ``dlm_reference`` (or ``--impl skeleton`` for yours); the
optimizer, schedule, clipping, batching and checkpoint format are the base model's own.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import time

import numpy as np
import torch

from nano_everything.core import modules as M
from nano_everything.core.paths import ckpt_path, data_dir, require_file, run_dir
from nano_everything.core.train import ExperimentLogger, get_grad_norm


class _HelpFormatter(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
    """Keep the docstring's layout and append every flag's default."""


def get_x0_batch(dataset: np.ndarray, batch_size: int, context_length: int, device: str) -> torch.Tensor:
    """Diffusion needs plain sequences, not (input, target) pairs: take the inputs of
    the repo's ``get_batch``."""
    x, _ = M.get_batch(dataset, batch_size, context_length, device)
    return x


@torch.no_grad()
def evaluate_bound(D, model, dataset, batch_size, context_length, device, eval_iters, num_mc, seed=1234):
    """Validation NLL upper bound (nats/token) via the §5 Monte-Carlo estimator on fixed
    random batches so the number is comparable across checkpoints."""
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(eval_iters):
        starts = rng.integers(0, len(dataset) - context_length - 1, size=batch_size)
        x0 = torch.stack([torch.from_numpy(dataset[s:s + context_length].astype(np.int64)) for s in starts]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            b = D.estimate_nll_bound(model, x0, num_mc=num_mc, generator=g)
        total += b.mean().item()
    model.train()
    return total / eval_iters


def train(args):
    D = importlib.import_module(f"nano_everything.dlm.{args.impl}")
    torch.manual_seed(args.seed)
    device = args.device
    args.run_dir = str(run_dir("dlm", args.run))
    ckpt_dir = os.path.join(args.run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    train_path = args.train_path or str(data_dir("dlm") / "tinystories_train_ids.npy")
    val_path = args.val_path or str(data_dir("dlm") / "tinystories_valid_ids.npy")
    for path in (train_path, val_path):
        require_file(path, "tokenized TinyStories",
                     "python -m nano_everything.core.prepare_tinystories   (downloads and tokenizes into $NANO_DATA/dlm/)")
    train_data = np.load(train_path, mmap_mode="r")
    val_data = np.load(val_path, mmap_mode="r")

    model = D.MaskedDiffusionLM(args.vocab_size, args.context_length, args.d_model, args.num_layers,
                                args.num_heads, args.d_ff, rope_theta=args.rope_theta).to(device)
    if args.init_from_ar:
        sd = torch.load(args.init_from_ar, map_location=device)["model"]
        emb = sd["token_embeddings.weight"]
        sd["token_embeddings.weight"] = torch.cat([emb, emb.mean(0, keepdim=True)])
        print("init from AR checkpoint:", model.load_state_dict(sd, strict=False))
    n_params = D.count_parameters(model)
    print(f"Model parameters: {n_params:,}")
    json.dump({k: v for k, v in vars(args).items()} | {"num_params": n_params},
              open(os.path.join(args.run_dir, "config.json"), "w"), indent=2)

    optimizer = M.AdamW(model.parameters(), lr=args.max_lr, betas=(0.9, 0.95), eps=1e-8,
                        weight_decay=args.weight_decay)
    start_step = 0
    if args.resume:
        start_step = M.load_checkpoint(args.resume, model, optimizer)
        print(f"resumed from {args.resume} at step {start_step}")
    logger = ExperimentLogger(log_dir=os.path.join(args.run_dir, "logs"), wandb_project=args.wandb_project,
                              config=vars(args) | {"num_params": n_params}, run_name=args.run_name)

    if args.compile:
        model = torch.compile(model)
    model.train()
    gen = torch.Generator(device=device).manual_seed(args.seed)
    tokens_per_step = args.batch_size * args.context_length
    t_start = time.time()
    for step in range(start_step, args.max_steps + 1):
        t0 = time.time()
        lr = M.lr_cosine_schedule(step, args.max_lr, args.min_lr, args.warmup_steps, args.max_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        x0 = get_x0_batch(train_data, args.batch_size, args.context_length, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda") and args.bf16):
            loss = D.training_step_loss(model, x0, low_discrepancy=not args.iid_t, generator=gen)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = get_grad_norm(model)
        M.gradient_clipping(model.parameters(), args.max_grad_norm)
        optimizer.step()
        dt = time.time() - t0
        if step % args.log_interval == 0:
            logger.log(step, {"train_loss": loss.item(), "train_ppl_bound": math.exp(min(loss.item(), 20)),
                              "lr": lr, "grad_norm": grad_norm, "step_time_s": round(dt, 4),
                              "tokens_per_sec": round(tokens_per_step / dt)})
        if step % args.eval_interval == 0 and step > 0 or step == args.max_steps:
            vb = evaluate_bound(D, model, val_data, args.batch_size, args.context_length, device,
                                args.eval_iters, args.eval_mc)
            logger.log(step, {"val_nll_bound": vb, "val_ppl_bound": math.exp(vb)})
        if step % args.checkpoint_interval == 0 and step > 0:
            M.save_checkpoint(getattr(model, "_orig_mod", model), optimizer, step, os.path.join(ckpt_dir, f"step_{step}.pt"))
    M.save_checkpoint(getattr(model, "_orig_mod", model), optimizer, args.max_steps, os.path.join(ckpt_dir, "step_final.pt"))
    if args.publish:
        final = ckpt_path("dlm", "final.pt")
        final.parent.mkdir(parents=True, exist_ok=True)
        M.save_checkpoint(getattr(model, "_orig_mod", model), optimizer, args.max_steps, str(final))
        json.dump(vars(args) | {"num_params": n_params}, open(final.parent / "config.json", "w"), indent=2)
        print(f"published {final}")
    total = time.time() - t_start
    n_done = args.max_steps - start_step
    print(f"done: {n_done} steps in {total / 60:.1f} min ({tokens_per_step * n_done / total:.0f} tok/s)")
    logger.finish()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=_HelpFormatter)
    p.add_argument("--impl", default="reference", choices=["reference", "skeleton"],
                   help="implementation module to train with")
    p.add_argument("--run", default="main", help="run name; writes $NANO_DATA/dlm/runs/<run>")
    p.add_argument("--train-path", default="", help="tokenized train ids .npy")
    p.add_argument("--val-path", default="", help="tokenized validation ids .npy")
    p.add_argument("--publish", action="store_true",
                   help="also save the final weights + config.json to $NANO_DATA/dlm/ckpt/final.pt, where dlm_play looks")
    p.add_argument("--vocab-size", type=int, default=10000, help="BPE vocabulary size; the [MASK] id is vocab_size")
    p.add_argument("--context-length", type=int, default=256, help="sequence length in tokens")
    p.add_argument("--d-model", type=int, default=512, help="residual width")
    p.add_argument("--num-layers", type=int, default=4, help="Transformer blocks")
    p.add_argument("--num-heads", type=int, default=16, help="attention heads")
    p.add_argument("--d-ff", type=int, default=1344, help="SwiGLU hidden width")
    p.add_argument("--rope-theta", type=float, default=10000.0, help="RoPE base")
    p.add_argument("--init-from-ar", default="",
                   help="optional AR checkpoint to initialise from, e.g. $NANO_DATA/base/ckpt/tinystories.pt")
    p.add_argument("--resume", default="", help="checkpoint to resume model + optimizer + step from")
    p.add_argument("--batch-size", type=int, default=128, help="sequences per step")
    p.add_argument("--max-steps", type=int, default=40000, help="optimizer steps; also the cosine horizon")
    p.add_argument("--warmup-steps", type=int, default=1000, help="linear LR warmup steps")
    p.add_argument("--max-lr", type=float, default=1e-3, help="peak learning rate")
    p.add_argument("--min-lr", type=float, default=1e-4, help="final learning rate of the cosine decay")
    p.add_argument("--weight-decay", type=float, default=0.1, help="AdamW weight decay")
    p.add_argument("--max-grad-norm", type=float, default=1.0, help="gradient clipping norm")
    p.add_argument("--iid-t", action="store_true", help="draw t i.i.d. per sequence instead of low-discrepancy (§1)")
    p.add_argument("--bf16", action="store_true", default=True, help="bf16 autocast on CUDA")
    p.add_argument("--no-bf16", dest="bf16", action="store_false", help="disable bf16 autocast")
    p.add_argument("--compile", action="store_true", help="torch.compile the model")
    p.add_argument("--log-interval", type=int, default=50, help="steps between train-loss log lines")
    p.add_argument("--eval-interval", type=int, default=1000, help="steps between validation-bound evaluations")
    p.add_argument("--eval-iters", type=int, default=8, help="validation batches per evaluation")
    p.add_argument("--eval-mc", type=int, default=8, help="Monte-Carlo masks per validation batch")
    p.add_argument("--checkpoint-interval", type=int, default=5000, help="steps between checkpoints")
    p.add_argument("--wandb-project", default="", help="wandb project name; empty = log to logs/metrics.jsonl only")
    p.add_argument("--run-name", default="", help="wandb run name")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="torch device")
    p.add_argument("--seed", type=int, default=42, help="seed for init, batches and t")
    return p.parse_args()

if __name__ == "__main__":
    train(parse_args())
