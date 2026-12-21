"""Train the base Transformer LM on tokenized text (the recipe behind data/base/ckpt/tinystories.pt)."""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from nano_everything.core.modules import (
    TransformerLM,
    AdamW,
    cross_entropy,
    get_batch,
    gradient_clipping,
    lr_cosine_schedule,
    save_checkpoint,
)


# ── Experiment Logger ────────────────────────────────────────────────────────


class ExperimentLogger:
    """Track metrics to console, JSON file, and optionally Weights & Biases.

    Logs both gradient-step and wall-clock time so you can plot loss curves
    against either axis.

    Usage:
        logger = ExperimentLogger(
            log_dir="logs/run_01",
            wandb_project="cs336",   # "" to disable wandb
            config=vars(args),
        )
        logger.log(step=0, metrics={"train_loss": 4.2, "lr": 1e-4})
        logger.finish()
    """

    def __init__(self, log_dir: str = "", wandb_project: str = "",
                 config: dict | None = None, run_name: str = ""):
        self.start_time = time.time()
        self.log_dir = log_dir
        self.wandb_run = None
        self.json_path = None
        self.entries = []

        # Local JSON log
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.json_path = os.path.join(log_dir, "metrics.jsonl")

        # Weights & Biases
        if wandb_project:
            import wandb
            self.wandb_run = wandb.init(
                project=wandb_project,
                name=run_name or None,
                config=config,
            )

        # Print config summary
        if config:
            print("=" * 60)
            print("Experiment config:")
            for k, v in config.items():
                print(f"  {k}: {v}")
            print("=" * 60)

    def log(self, step: int, metrics: dict):
        """Log metrics at a given step."""
        wall_time = time.time() - self.start_time
        entry = {"step": step, "wall_time_s": round(wall_time, 2), **metrics}

        # Console
        parts = [f"step {step:>6d}", f"time {wall_time:>7.1f}s"]
        for k, v in metrics.items():
            if isinstance(v, float):
                parts.append(f"{k}: {v:.4f}")
            else:
                parts.append(f"{k}: {v}")
        print(" | ".join(parts))

        # JSON lines file
        if self.json_path:
            with open(self.json_path, "a") as f:
                f.write(json.dumps(entry) + "\n")

        # wandb
        if self.wandb_run is not None:
            self.wandb_run.log({"wall_time_s": wall_time, **metrics}, step=step)

        self.entries.append(entry)

    def finish(self):
        """Finalize logging (close wandb run, write summary)."""
        if self.wandb_run is not None:
            self.wandb_run.finish()

        if self.log_dir and self.entries:
            summary_path = os.path.join(self.log_dir, "summary.json")
            summary = {
                "total_steps": self.entries[-1]["step"],
                "total_wall_time_s": round(time.time() - self.start_time, 2),
                "final_train_loss": self.entries[-1].get("train_loss"),
            }
            # Find last val_loss
            for e in reversed(self.entries):
                if "val_loss" in e:
                    summary["final_val_loss"] = e["val_loss"]
                    break
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"Summary saved to {summary_path}")


def get_grad_norm(model: torch.nn.Module) -> float:
    """Compute the global L2 norm of all gradients (for logging)."""
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += (p.grad.data ** 2).sum().item()
    return math.sqrt(total)


def count_parameters(model: torch.nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Helpers ──────────────────────────────────────────────────────────────────


def load_dataset(path: str) -> np.ndarray:
    """Memory-map a tokenized dataset stored as a .npy file."""
    return np.load(path, mmap_mode="r")


def estimate_loss(
    model: torch.nn.Module,
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    eval_iters: int,
) -> float:
    """Average cross-entropy loss over `eval_iters` random batches."""
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for _ in range(eval_iters):
            x, y = get_batch(dataset, batch_size, context_length, device)
            logits = model(x)
            loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            total_loss += loss.item()
    model.train()
    return total_loss / eval_iters


# ── Main training loop ───────────────────────────────────────────────────────


def train(args):
    """Run the full training loop."""

    torch.manual_seed(args.seed)
    device = args.device

    # ── 1. Load datasets ─────────────────────────────────────────────────
    train_data = load_dataset(args.train_path)
    val_data = load_dataset(args.val_path)

    # ── 2. Create model ──────────────────────────────────────────────────
    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        no_rmsnorm=getattr(args, 'no_rmsnorm', False),
        post_norm=getattr(args, 'post_norm', False),
        no_rope=getattr(args, 'no_rope', False),
        silu_ffn=getattr(args, 'silu_ffn', False),
    ).to(device)

    num_params = count_parameters(model)
    print(f"Model parameters: {num_params:,}")

    # ── 3. Create optimizer ──────────────────────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr=args.max_lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    # ── 4. Experiment logger ─────────────────────────────────────────────
    logger = ExperimentLogger(
        log_dir=args.log_dir,
        wandb_project=args.wandb_project,
        config={**vars(args), "num_params": num_params},
        run_name=args.run_name,
    )

    # ── 5. Training loop ─────────────────────────────────────────────────
    model.train()
    tokens_per_step = args.batch_size * args.context_length
    train_start = time.time()

    for step in range(args.max_steps):
        t0 = time.time()

        # 5a. Learning rate schedule
        lr = lr_cosine_schedule(step, args.max_lr, args.min_lr,
                                args.warmup_steps, args.max_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # 5b. Forward pass
        x, y = get_batch(train_data, args.batch_size,
                         args.context_length, device)
        logits = model(x)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

        # 5c. Backward pass
        optimizer.zero_grad()
        loss.backward()

        # 5d. Gradient norm (log before clipping)
        grad_norm = get_grad_norm(model)

        # 5e. Gradient clipping
        gradient_clipping(model.parameters(), args.max_grad_norm)

        # 5f. Optimizer step
        optimizer.step()

        dt = time.time() - t0
        tokens_per_sec = tokens_per_step / dt

        # 5g. Logging
        if step % args.log_interval == 0:
            logger.log(step, {
                "train_loss": loss.item(),
                "lr": lr,
                "grad_norm": grad_norm,
                "step_time_s": round(dt, 4),
                "tokens_per_sec": round(tokens_per_sec, 0),
            })

        # 5h. Validation
        if step % args.eval_interval == 0:
            val_loss = estimate_loss(
                model, val_data, args.batch_size,
                args.context_length, device, args.eval_iters,
            )
            logger.log(step, {"val_loss": val_loss})

        # 5i. Checkpointing
        if args.checkpoint_dir and step % args.checkpoint_interval == 0 and step > 0:
            os.makedirs(args.checkpoint_dir, exist_ok=True)
            path = os.path.join(args.checkpoint_dir, f"step_{step}.pt")
            save_checkpoint(model, optimizer, step, path)
            print(f"Saved checkpoint to {path}")

    # ── 6. Final logging & checkpoint ────────────────────────────────────
    total_time = time.time() - train_start
    print(f"\nTraining complete: {args.max_steps} steps in {total_time:.1f}s "
          f"({tokens_per_step * args.max_steps / total_time:.0f} avg tok/s)")

    if args.checkpoint_dir:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        path = os.path.join(args.checkpoint_dir, "step_final.pt")
        save_checkpoint(model, optimizer, args.max_steps, path)
        print(f"Saved final checkpoint to {path}")

    logger.finish()


# ── CLI ──────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description="Train a Transformer LM")

    # data
    p.add_argument("--train_path", type=str, required=True)
    p.add_argument("--val_path", type=str, required=True)

    # model
    p.add_argument("--vocab_size", type=int, default=32000)
    p.add_argument("--context_length", type=int, default=256)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--d_ff", type=int, default=1365)
    p.add_argument("--rope_theta", type=float, default=10000.0)

    # optimizer
    p.add_argument("--max_lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    # schedule
    p.add_argument("--max_steps", type=int, default=5000)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=32)

    # logging & eval
    p.add_argument("--log_dir", type=str, default="logs/default")
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=20)
    p.add_argument("--run_name", type=str, default="")
    p.add_argument("--wandb_project", type=str, default="", help="set to enable Weights & Biases logging")

    # checkpointing
    p.add_argument("--checkpoint_dir", type=str, default="")
    p.add_argument("--checkpoint_interval", type=int, default=1000)

    # ablations
    p.add_argument("--no_rmsnorm", action="store_true")
    p.add_argument("--post_norm", action="store_true")
    p.add_argument("--no_rope", action="store_true")
    p.add_argument("--silu_ffn", action="store_true")

    # misc
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
