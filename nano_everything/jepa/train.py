"""Train and evaluate the JEPA world model on BlockWorld.

    python -m nano_everything.jepa.train all                          # writes data/jepa/runs/full
    python -m nano_everything.jepa.train all --smoke --out /tmp/jepa_smoke

Stages (``all`` runs them in order):
  pretrain   I-JEPA on single frames (and the pixel-autoencoder baseline)
  video      V-JEPA on 4-frame clips (diagnostic only; the world model uses the image encoder)
  dynamics   action-conditioned latent predictor on the frozen I-JEPA target encoder, plus
             the pixel-space dynamics baseline
  eval       linear position probe, rollout error vs horizon, CEM planning demo, figures,
             and the world-model checkpoint at --ckpt
Optional (not part of ``all``; needs a finished ``all`` run for its frozen encoder):
  block_causal   §5b: V-JEPA 2-AC-style block-causal predictor over --bc-frames latent frames
                 with per-frame action tokens, teacher-forced + rollout loss (--bc-loss l1 as
                 in the paper, or normalized_delta); compares rollouts and CEM success with
                 the single-step predictor of --encoder-run; writes data/jepa/runs/block_causal
                 and data/jepa/ckpt/block_causal_<loss>.pt (separate from world_model.pt)
Set JEPA_IMPL=skeleton to run your own implementation.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time

import numpy as np
import torch

from nano_everything.core.blockworld import BlockWorld
from nano_everything.core.paths import ckpt_path, run_dir

class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Defaults in --help, docstring kept verbatim."""


J = importlib.import_module(f"nano_everything.jepa.{os.environ.get('JEPA_IMPL', 'reference')}")


def log(path, **kw):
    kw["time"] = time.time()
    with open(path, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items() if k != "time"), flush=True)


def make_data(env: BlockWorld, num: int, horizon: int, seed: int):
    env.rng = np.random.default_rng(seed)
    f, a, p, g = env.random_trajectories(num=num, horizon=horizon)
    return torch.from_numpy(f), torch.from_numpy(a), torch.from_numpy(p)


def cosine_lr(step, total, lr, warmup=200, min_lr=1e-5):
    if step < warmup:
        return lr * step / warmup
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + np.cos(np.pi * t))


# ----------------------------------------------------------------------------- pretrain
def stage_pretrain(args, dev, out):
    env = BlockWorld(seed=0, draw_goal=True)
    frames, _, _ = make_data(env, args.n_train, 1, seed=1)
    x = J.patchify(frames.flatten(0, 1)).to(dev)                      # (N, 64, 192)
    model = J.IJEPA(args.d_model, args.layers, args.heads, args.d_pred, args.pred_layers).to(dev)
    params = list(model.context_encoder.parameters()) + list(model.predictor.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    rng = np.random.default_rng(0)
    logf = os.path.join(out, "pretrain.jsonl")
    open(logf, "w").close()  # re-running a stage overwrites its log
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, args.steps, args.lr)
        idx = torch.randint(0, x.shape[0], (args.batch,), device=dev)
        ctx, tgts = J.sample_masks(rng)
        loss = model.loss(x[idx], ctx.to(dev), [t.to(dev) for t in tgts])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        model.ema_step(J.ema_momentum(step, args.steps))
        if step % 100 == 0 or step == args.steps - 1:
            with torch.no_grad():
                z = model.representation(frames[:256, 0].to(dev))
            log(logf, stage="pretrain", step=step, loss=float(loss), var=float(J.per_dim_variance(z).mean()),
                rank=J.effective_rank(z), lr=opt.param_groups[0]["lr"])
    torch.save(model.state_dict(), os.path.join(out, "ijepa.pt"))

    # pixel autoencoder baseline, same encoder size and steps
    ae = J.PixelAutoencoder(args.d_model, args.layers, args.heads).to(dev)
    opt = torch.optim.AdamW(ae.parameters(), lr=args.lr, weight_decay=0.05)
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, args.steps, args.lr)
        idx = torch.randint(0, x.shape[0], (args.batch,), device=dev)
        loss = ae.loss(x[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == args.steps - 1:
            log(logf, stage="pixel_ae", step=step, loss=float(loss))
    torch.save(ae.state_dict(), os.path.join(out, "pixel_ae.pt"))


# ----------------------------------------------------------------------------- video
def stage_video(args, dev, out):
    env = BlockWorld(seed=0, draw_goal=True)
    clips, _, _ = make_data(env, args.n_train // 4, 3, seed=2)       # (N, 4, 3, 64, 64)
    x = J.tubelets(clips, 2).to(dev)
    model = J.VJEPA(num_frames=4, t_patch=2, num_layers=args.layers, pred_layers=args.pred_layers).to(dev)
    params = list(model.context_encoder.parameters()) + list(model.predictor.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    rng = np.random.default_rng(0)
    logf = os.path.join(out, "video.jsonl")
    open(logf, "w").close()  # re-running a stage overwrites its log
    steps = max(100, args.steps // 2)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, steps, args.lr)
        idx = torch.randint(0, x.shape[0], (args.batch // 2,), device=dev)
        ctx, tgts = J.sample_tube_masks(rng, num_t=2)
        loss = model.loss(x[idx], ctx.to(dev), [t.to(dev) for t in tgts])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        model.ema_step(J.ema_momentum(step, steps))
        if step % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                z = model.representation(clips[:128].to(dev))
            log(logf, stage="vjepa", step=step, loss=float(loss), var=float(J.per_dim_variance(z).mean()),
                rank=J.effective_rank(z))
    torch.save(model.state_dict(), os.path.join(out, "vjepa.pt"))


# ----------------------------------------------------------------------------- dynamics
normalized_delta_loss = J.normalized_delta_loss   # graded in the skeleton (§5); see its docstring


def encode_frames(enc, frames: torch.Tensor, dev, chunk: int = 512) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([enc(J.patchify(frames[i:i + chunk].to(dev))) for i in range(0, len(frames), chunk)])


def stage_dynamics(args, dev, out):
    env = BlockWorld(seed=0, draw_goal=True)
    K = args.unroll
    frames, actions, _ = make_data(env, args.n_train // 2, K, seed=3)       # (N, K+1, ...) trajectories
    ijepa = J.IJEPA(args.d_model, args.layers, args.heads, args.d_pred, args.pred_layers).to(dev)
    ijepa.load_state_dict(torch.load(os.path.join(out, "ijepa.pt"), map_location=dev))
    enc = ijepa.target_encoder.eval()
    Z = torch.stack([encode_frames(enc, frames[:, t], dev) for t in range(K + 1)], dim=1)  # (N, K+1, 64, D)
    A = actions.to(dev)
    dyn = J.ActionPredictor(args.d_model, args.dyn_layers, args.heads).to(dev)
    opt = torch.optim.AdamW(dyn.parameters(), lr=args.lr, weight_decay=0.01)
    logf = os.path.join(out, "dynamics.jsonl")
    open(logf, "w").close()  # re-running a stage overwrites its log
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, args.steps, args.lr)
        idx = torch.randint(0, Z.shape[0], (args.batch,), device=dev)
        z, loss = Z[idx, 0], 0.0
        for k in range(K):  # free-running unroll: errors at step k are fed into step k+1
            z = dyn(z, A[idx, k])
            loss = loss + normalized_delta_loss(z, Z[idx, k + 1], Z[idx, k])
        loss = loss / K
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dyn.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == args.steps - 1:
            log(logf, stage="dynamics", step=step, loss=float(loss))
    torch.save(dyn.state_dict(), os.path.join(out, "dynamics.pt"))

    # pixel-space dynamics baseline (plain MSE in pixel space works: the agent is a bright block)
    p0, p1 = J.patchify(frames[:, 0]).to(dev), J.patchify(frames[:, 1]).to(dev)
    a0 = A[:, 0]
    pix = J.PixelDynamics(args.d_model, args.dyn_layers, args.heads).to(dev)
    opt = torch.optim.AdamW(pix.parameters(), lr=args.lr, weight_decay=0.01)
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, args.steps, args.lr)
        idx = torch.randint(0, p0.shape[0], (args.batch,), device=dev)
        loss = torch.nn.functional.mse_loss(pix(p0[idx], a0[idx]), p1[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == args.steps - 1:
            log(logf, stage="pixel_dynamics", step=step, loss=float(loss))
    torch.save(pix.state_dict(), os.path.join(out, "pixel_dynamics.pt"))

    # temporal-distance head on random-policy trajectories (self-supervised planning cost)
    H = 8
    tf, _, _ = make_data(env, args.n_train // 4, H, seed=4)
    ZT = torch.stack([encode_frames(enc, tf[:, t], dev) for t in range(H + 1)], dim=1)  # (M, H+1, 64, D)
    head = J.TemporalDistance(args.d_model, max_gap=H).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    M = ZT.shape[0]
    for step in range(args.steps // 2):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, args.steps // 2, args.lr)
        i = torch.randint(0, M, (args.batch,), device=dev)
        t0 = torch.randint(0, H + 1, (args.batch,), device=dev)
        gap = torch.randint(0, H + 1, (args.batch,), device=dev)
        t1 = (t0 + gap).clamp(max=H)
        gap = t1 - t0
        za, zb = ZT[i, t0], ZT[i, t1]
        # a quarter of the batch: frames from different episodes, labelled "far" (= max_gap)
        far = torch.rand(args.batch, device=dev) < 0.25
        j = torch.randint(0, M, (args.batch,), device=dev)
        zb = torch.where(far[:, None, None], ZT[j, t1], zb)
        gap = torch.where(far, torch.full_like(gap, H), gap)
        loss = head.loss(za, zb, gap)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == args.steps // 2 - 1:
            log(logf, stage="temporal_distance", step=step, loss=float(loss))
    torch.save(head.state_dict(), os.path.join(out, "temporal_distance.pt"))


# ----------------------------------------------------------------------------- block_causal (§5b, optional)
def _bc_loss(name: str):
    """V-JEPA 2-AC trains with plain L1; ``normalized_delta`` is this repo's §5 loss."""
    if name == "l1":
        return lambda pred, target, prev: torch.nn.functional.l1_loss(pred, target)
    return lambda pred, target, prev: normalized_delta_loss(pred.flatten(0, -3), target.flatten(0, -3), prev.flatten(0, -3))


def stage_block_causal(args, dev, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = BlockWorld(seed=0, draw_goal=True)
    K = args.bc_frames
    src = args.encoder_run
    ijepa = J.IJEPA(args.d_model, args.layers, args.heads, args.d_pred, args.pred_layers).to(dev)
    ijepa.load_state_dict(torch.load(os.path.join(src, "ijepa.pt"), map_location=dev))
    enc = ijepa.target_encoder.eval()
    frames, actions, _ = make_data(env, args.n_train // 2, K, seed=3)                     # (N, K+1, ...), (N, K)
    Z = torch.stack([encode_frames(enc, frames[:, t], dev) for t in range(K + 1)], dim=1)  # (N, K+1, 64, D)
    A = actions.to(dev)
    model = J.BlockCausalPredictor(args.d_model, args.bc_width, args.dyn_layers, args.bc_heads, window=K).to(dev)
    loss_fn = _bc_loss(args.bc_loss)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    logf = os.path.join(out, f"block_causal_{args.bc_loss}.jsonl")
    open(logf, "w").close()
    t_start = time.time()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, args.steps, args.lr)
        idx = torch.randint(0, Z.shape[0], (args.batch,), device=dev)
        z, a = Z[idx], A[idx]
        # teacher forcing: every frame's prediction at once, true history
        pred_tf = model(z[:, :K], a)
        loss_tf = loss_fn(pred_tf, z[:, 1:], z[:, :K])
        # rollout: feed predictions back for --bc-rollout steps, gradients through the unroll
        R = args.bc_rollout
        loss_ro = loss_fn(model.rollout(z[:, 0], a[:, :R]), z[:, 1:R + 1], z[:, :R]) if R > 0 else torch.zeros((), device=dev)
        loss = loss_tf + loss_ro
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == args.steps - 1:
            log(logf, stage=f"block_causal_{args.bc_loss}", step=step, loss=float(loss), loss_tf=float(loss_tf), loss_rollout=float(loss_ro))
    train_s = time.time() - t_start
    torch.save(model.state_dict(), os.path.join(out, f"block_causal_{args.bc_loss}.pt"))
    model.eval()

    # --- comparison with the single-step predictor of the same encoder (same held-out data as stage_eval)
    dyn = J.ActionPredictor(args.d_model, args.dyn_layers, args.heads).to(dev)
    dyn.load_state_dict(torch.load(os.path.join(src, "dynamics.pt"), map_location=dev))
    dyn.eval()
    H = 8
    frames, actions, pos = make_data(env, 600, H, seed=11)
    with torch.no_grad():
        z_tr = enc(J.patchify(frames[:400, 0].to(dev)))
        probe = J.PositionProbe().fit(z_tr, pos[:400, 0])
        f_te, a_te = frames[400:].to(dev), actions[400:].to(dev)
        z_true = torch.stack([enc(J.patchify(f_te[:, t])) for t in range(H + 1)], dim=1)
        z_single = dyn.rollout(z_true[:, 0], a_te)
        z_block = model.rollout(z_true[:, 0], a_te)
        # teacher-forced block-causal: predict z_{h+1} from the true last-K frames
        z_block_tf = torch.stack([model(z_true[:, max(0, h + 1 - K):h + 1], a_te[:, max(0, h + 1 - K):h + 1])[:, -1]
                                  for h in range(H)], dim=1)
    rows = []
    for h in range(H):
        truth = pos[400:, h + 1]
        rows.append({"horizon": h + 1,
                     "single_step_free_pos_acc": probe.accuracy(z_single[:, h], truth),
                     "block_causal_free_pos_acc": probe.accuracy(z_block[:, h], truth),
                     "block_causal_tf_pos_acc": probe.accuracy(z_block_tf[:, h], truth),
                     "single_step_free_l2": float(((z_single[:, h] - z_true[:, h + 1]) ** 2).mean()),
                     "block_causal_free_l2": float(((z_block[:, h] - z_true[:, h + 1]) ** 2).mean())})
    # CEM with final-state L2, same trials as stage_eval (seed 5), both predictors
    g = torch.Generator(device=dev).manual_seed(0)
    rng = np.random.default_rng(5)
    succ = {"single_step": 0, "block_causal": 0}
    by_dist = {k: {} for k in succ}
    trials = 0
    while trials < args.plan_trials:
        start = env.free_cells[rng.integers(len(env.free_cells))]
        goal = env.free_cells[rng.integers(len(env.free_cells))]
        dist = len(env.shortest_path(start, goal))
        if not 1 <= dist <= 6:
            continue
        trials += 1
        env.goal = goal
        z0 = enc(J.patchify(torch.from_numpy(env.render(start)[None]).to(dev)))
        zg = enc(J.patchify(torch.from_numpy(env.render(goal)[None]).to(dev)))
        plans = {"single_step": J.cem_plan(dyn, z0, zg, horizon=6, iters=6, pop=512, elite=48, generator=g),
                 "block_causal": J.cem_plan(None, z0, zg, horizon=6, iters=6, pop=512, elite=48, generator=g,
                                            rollout=model.rollout)}
        for name, plan in plans.items():
            ok = env.rollout(start, plan.tolist())[-1] == goal
            succ[name] += ok
            by_dist[name].setdefault(dist, []).append(int(ok))
    results = {"loss": args.bc_loss, "frames": K, "rollout_steps": args.bc_rollout, "steps": args.steps,
               "params": sum(p.numel() for p in model.parameters()), "train_seconds": train_s,
               "final_loss_tf": float(loss_tf), "final_loss_rollout": float(loss_ro), "rollout": rows,
               "cem_success": {k: v / trials for k, v in succ.items()},
               "cem_success_by_distance": {k: {d: float(np.mean(v)) for d, v in sorted(by_dist[k].items())} for k in succ},
               "plan_trials": trials}
    cfg = {"d_model": args.d_model, "d_pred": args.bc_width, "num_layers": args.dyn_layers, "num_heads": args.bc_heads,
           "window": K}
    os.makedirs(os.path.dirname(args.bc_ckpt) or ".", exist_ok=True)
    torch.save({"config": cfg, "dynamics": model.state_dict(), "encoder_run": src, "loss": args.bc_loss}, args.bc_ckpt)
    results["ckpt"] = args.bc_ckpt
    with open(os.path.join(out, f"results_{args.bc_loss}.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    os.makedirs(args.figdir, exist_ok=True)
    plt.figure(figsize=(5, 3))
    hs = [r["horizon"] for r in rows]
    for key, lab in (("single_step_free_pos_acc", "single-step predictor (§5), free-running"),
                     ("block_causal_free_pos_acc", f"block-causal (§5b, {args.bc_loss}), free-running"),
                     ("block_causal_tf_pos_acc", f"block-causal (§5b, {args.bc_loss}), teacher-forced")):
        plt.plot(hs, [r[key] for r in rows], marker="o", label=lab)
    plt.xlabel("rollout horizon")
    plt.ylabel("decoded position accuracy")
    plt.ylim(0, 1.02)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(args.figdir, f"block_causal_rollout_{args.bc_loss}.png"), dpi=120)
    plt.close()


# ----------------------------------------------------------------------------- eval
def pixel_positions(env: BlockWorld, patches: torch.Tensor) -> torch.Tensor:
    """Decode agent position from (possibly blurry) predicted patches: the patch whose mean
    colour is closest to the agent colour."""
    agent = torch.tensor([230, 60, 60], dtype=torch.float32, device=patches.device) / 127.5 - 1
    px = patches.reshape(*patches.shape[:-1], 3, -1).mean(-1)               # (..., 64, 3)
    d = ((px - agent) ** 2).sum(-1)                                        # (..., 64)
    idx = d.argmin(-1)
    return torch.stack([idx // env.size, idx % env.size], dim=-1)


def stage_eval(args, dev, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = BlockWorld(seed=0, draw_goal=True)
    ijepa = J.IJEPA(args.d_model, args.layers, args.heads, args.d_pred, args.pred_layers).to(dev)
    ijepa.load_state_dict(torch.load(os.path.join(out, "ijepa.pt"), map_location=dev))
    enc = ijepa.target_encoder.eval()
    dyn = J.ActionPredictor(args.d_model, args.dyn_layers, args.heads).to(dev)
    dyn.load_state_dict(torch.load(os.path.join(out, "dynamics.pt"), map_location=dev))
    dyn.eval()
    pix = J.PixelDynamics(args.d_model, args.dyn_layers, args.heads).to(dev)
    pix.load_state_dict(torch.load(os.path.join(out, "pixel_dynamics.pt"), map_location=dev))
    pix.eval()
    ae = J.PixelAutoencoder(args.d_model, args.layers, args.heads).to(dev)
    ae.load_state_dict(torch.load(os.path.join(out, "pixel_ae.pt"), map_location=dev))
    ae.eval()
    head = J.TemporalDistance(args.d_model, max_gap=8).to(dev)
    head.load_state_dict(torch.load(os.path.join(out, "temporal_distance.pt"), map_location=dev))
    head.eval()
    results = {}

    # (a) linear probe on held-out frames, JEPA vs pixel-AE latents
    H = 8
    frames, actions, pos = make_data(env, 600, H, seed=11)          # held-out seed
    tr_f, tr_p = frames[:400, 0], pos[:400, 0]
    te_f, te_p = frames[400:, 0], pos[400:, 0]
    with torch.no_grad():
        z_tr, z_te = enc(J.patchify(tr_f.to(dev))), enc(J.patchify(te_f.to(dev)))
        a_tr, a_te = ae.encoder(J.patchify(tr_f.to(dev))), ae.encoder(J.patchify(te_f.to(dev)))
    probe = J.PositionProbe().fit(z_tr, tr_p)
    results["probe_acc_jepa"] = probe.accuracy(z_te, te_p)
    results["probe_acc_pixel_ae"] = J.PositionProbe().fit(a_tr, tr_p).accuracy(a_te, te_p)
    results["probe_acc_raw_pixels"] = J.PositionProbe().fit(J.patchify(tr_f).to(dev), tr_p).accuracy(
        J.patchify(te_f).to(dev), te_p)
    results["rank_jepa"] = J.effective_rank(z_te)
    results["rank_pixel_ae"] = J.effective_rank(a_te)

    # (b) rollout error vs horizon: latent WM (decoded by probe) vs pixel dynamics vs teacher forcing
    with torch.no_grad():
        f_te = frames[400:].to(dev)
        a_te_seq = actions[400:].to(dev)
        z_true = torch.stack([enc(J.patchify(f_te[:, t])) for t in range(H + 1)], dim=1)   # (N, H+1, 64, D)
        z_free = dyn.rollout(z_true[:, 0], a_te_seq)                                         # (N, H, 64, D)
        z_tf = torch.stack([dyn(z_true[:, t], a_te_seq[:, t]) for t in range(H)], dim=1)
        p_free = pix.rollout(J.patchify(f_te[:, 0]), a_te_seq)
    rows = []
    for h in range(H):
        truth = pos[400:, h + 1]
        rows.append({
            "horizon": h + 1,
            "latent_free_pos_acc": probe.accuracy(z_free[:, h], truth),
            "latent_tf_pos_acc": probe.accuracy(z_tf[:, h], truth),
            "latent_free_l2": float(((z_free[:, h] - z_true[:, h + 1]) ** 2).mean()),
            "latent_tf_l2": float(((z_tf[:, h] - z_true[:, h + 1]) ** 2).mean()),
            "pixel_free_pos_acc": float((pixel_positions(env, p_free[:, h]).cpu() == truth).all(1).float().mean()),
        })
    results["rollout"] = rows

    # (c) CEM planning: three costs on the same latent world model vs random actions; goals 1..6 steps away
    costs = {"final_l2": J.final_l2_cost, "min_l2": J.min_l2_cost, "temporal_distance": J.temporal_distance_cost(head)}
    g = torch.Generator(device=dev).manual_seed(0)
    rng = np.random.default_rng(5)
    succ = {k: 0 for k in costs}
    by_dist = {k: {} for k in costs}
    rand_succ = trials = 0
    demo = None  # (start, goal, plan) of a successful final_l2 plan for the figure
    while trials < args.plan_trials:
        start = env.free_cells[rng.integers(len(env.free_cells))]
        goal = env.free_cells[rng.integers(len(env.free_cells))]
        dist = len(env.shortest_path(start, goal))
        if not 1 <= dist <= 6:
            continue
        trials += 1
        env.goal = goal
        z0 = enc(J.patchify(torch.from_numpy(env.render(start)[None]).to(dev)))
        zg = enc(J.patchify(torch.from_numpy(env.render(goal)[None]).to(dev)))
        for name, cost in costs.items():
            plan = J.cem_plan(dyn, z0, zg, horizon=6, iters=6, pop=512, elite=48, generator=g, cost_fn=cost)
            ok = env.rollout(start, plan.tolist())[-1] == goal
            if name == "final_l2" and ok and dist >= 3 and demo is None:
                demo = (start, goal, plan.tolist())
            if demo is None and name == "final_l2":
                demo_fallback = (start, goal, plan.tolist())
            succ[name] += ok
            by_dist[name].setdefault(dist, []).append(int(ok))
        rand = torch.randint(0, 5, (6,), generator=g, device=dev).tolist()
        rand_succ += env.rollout(start, rand)[-1] == goal
    results["cem_success"] = {k: v / trials for k, v in succ.items()}
    results["cem_success_by_distance"] = {k: {d: float(np.mean(v)) for d, v in sorted(by_dist[k].items())} for k in costs}
    results["random_success"] = rand_succ / trials
    results["plan_trials"] = trials
    # does the learned temporal distance track BFS distance? (latent L2 does not)
    ds, td, l2 = [], [], []
    for _ in range(300):
        s_ = env.free_cells[rng.integers(len(env.free_cells))]
        g_ = env.free_cells[rng.integers(len(env.free_cells))]
        env.goal = g_
        za = enc(J.patchify(torch.from_numpy(env.render(s_)[None]).to(dev)))
        zb = enc(J.patchify(torch.from_numpy(env.render(g_)[None]).to(dev)))
        ds.append(len(env.shortest_path(s_, g_)))
        td.append(float(head.distance(za, zb)))
        l2.append(float(((za - zb) ** 2).mean()))
    results["corr_bfs_vs_temporal_distance"] = float(np.corrcoef(ds, td)[0, 1])
    results["corr_bfs_vs_latent_l2"] = float(np.corrcoef(ds, l2)[0, 1])

    # checkpoint for the decision track
    cfg = J.WorldModelConfig(args.d_model, args.layers, args.heads, args.d_pred, args.pred_layers, args.dyn_layers, True,
                             extra={"run": out, "unroll": args.unroll, "temporal_distance": os.path.join(out, "temporal_distance.pt")})
    J.WorldModel(cfg, enc, dyn).save(args.ckpt)
    results["ckpt"] = args.ckpt

    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

    # figures
    figdir = args.figdir
    os.makedirs(figdir, exist_ok=True)
    for name in ("pretrain", "dynamics"):
        recs = [json.loads(line) for line in open(os.path.join(out, f"{name}.jsonl"))]
        recs = [r for r in recs if r["loss"] > 0]
        plt.figure(figsize=(5, 3))
        for stage in sorted({r["stage"] for r in recs}):
            rs = [r for r in recs if r["stage"] == stage]
            plt.plot([r["step"] for r in rs], [r["loss"] for r in rs], label=stage)
        plt.yscale("log")
        plt.xlabel("step")
        plt.ylabel("loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(figdir, f"{name}_loss.png"), dpi=120)
        plt.close()
    recs = [json.loads(line) for line in open(os.path.join(out, "pretrain.jsonl")) if '"rank"' in line]
    plt.figure(figsize=(5, 3))
    plt.plot([r["step"] for r in recs], [r["rank"] for r in recs])
    plt.xlabel("step")
    plt.ylabel("RankMe effective rank")
    plt.tight_layout()
    plt.savefig(os.path.join(figdir, "pretrain_rank.png"), dpi=120)
    plt.close()
    plt.figure(figsize=(5, 3))
    dists = sorted({d for k in costs for d in results["cem_success_by_distance"][k]})
    for k in costs:
        plt.plot(dists, [results["cem_success_by_distance"][k].get(d, float("nan")) for d in dists], marker="o", label=k)
    plt.axhline(results["random_success"], color="gray", ls="--", label="random actions")
    plt.xlabel("BFS distance to goal")
    plt.ylabel("CEM success rate")
    plt.ylim(0, 1.02)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(figdir, "cem_success.png"), dpi=120)
    plt.close()
    plt.figure(figsize=(5, 3))
    hs = [r["horizon"] for r in rows]
    for key in ("latent_free_pos_acc", "latent_tf_pos_acc", "pixel_free_pos_acc"):
        plt.plot(hs, [r[key] for r in rows], marker="o", label=key)
    plt.xlabel("rollout horizon")
    plt.ylabel("decoded position accuracy")
    plt.ylim(0, 1.02)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figdir, "rollout_accuracy.png"), dpi=120)
    plt.close()
    # qualitative: a planned trajectory
    start, goal, plan = demo or demo_fallback
    env.goal = goal
    traj = [start] + env.rollout(start, plan)
    fig, axes = plt.subplots(1, len(traj) + 1, figsize=(1.6 * (len(traj) + 1), 1.8))
    names = ["STAY", "UP", "DOWN", "LEFT", "RIGHT"]
    for t, (ax, p) in enumerate(zip(axes, traj)):
        ax.imshow(env.render(p).transpose(1, 2, 0))
        ax.set_title("start" if t == 0 else names[plan[t - 1]], fontsize=8)
        ax.axis("off")
    axes[-1].imshow(env.render(goal).transpose(1, 2, 0))
    axes[-1].set_title("goal", fontsize=8)
    axes[-1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(figdir, "cem_plan.png"), dpi=120)
    plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=_HelpFormatter)
    ap.add_argument("stage", choices=["pretrain", "video", "dynamics", "eval", "all", "block_causal"],
                    help="stage to run; 'all' = pretrain, video, dynamics, eval; block_causal is the optional §5b")
    ap.add_argument("--out", default=None, metavar="DIR",
                    help="run directory (default data/jepa/runs/full, or data/jepa/runs/block_causal for that stage)")
    ap.add_argument("--ckpt", default=J.DEFAULT_CKPT, metavar="PATH", help="where eval writes the world-model checkpoint")
    ap.add_argument("--figdir", default="modules/07_jepa/results", metavar="DIR", help="where figures go")
    ap.add_argument("--smoke", action="store_true", help="150 steps, 1024 trajectories, 10 planning trials (~2 min)")
    ap.add_argument("--d-model", "--d_model", type=int, default=128, help="encoder width")
    ap.add_argument("--layers", type=int, default=4, help="encoder depth")
    ap.add_argument("--heads", type=int, default=4, help="encoder / single-step predictor heads")
    ap.add_argument("--d-pred", "--d_pred", type=int, default=64, help="I-JEPA predictor width")
    ap.add_argument("--pred-layers", "--pred_layers", type=int, default=2, help="I-JEPA predictor depth")
    ap.add_argument("--dyn-layers", "--dyn_layers", type=int, default=3, help="action-conditioned predictor depth (§5 and §5b)")
    ap.add_argument("--unroll", type=int, default=1, help="free-running steps per §5 dynamics training example")
    ap.add_argument("--steps", type=int, default=6000, help="optimizer steps per stage")
    ap.add_argument("--batch", type=int, default=128, help="batch size")
    ap.add_argument("--lr", type=float, default=1e-3, help="peak AdamW learning rate (cosine decay)")
    ap.add_argument("--n-train", "--n_train", type=int, default=20000, help="random-policy trajectories for pretraining")
    ap.add_argument("--plan-trials", "--plan_trials", type=int, default=100, help="CEM start/goal pairs in eval")
    bc = ap.add_argument_group("block_causal (§5b, optional)")
    bc.add_argument("--encoder-run", default=None, metavar="DIR",
                    help="finished run whose ijepa.pt (frozen encoder) and dynamics.pt (single-step baseline) are used (default data/jepa/runs/full)")
    bc.add_argument("--bc-frames", type=int, default=4, help="K: latent frames per training sequence = attention window at rollout")
    bc.add_argument("--bc-rollout", type=int, default=4, help="free-running steps in the rollout loss (0 = teacher forcing only)")
    bc.add_argument("--bc-loss", choices=["l1", "normalized_delta"], default="l1",
                    help="l1 as V-JEPA 2-AC trains, or this repo's normalized_delta_loss from §5")
    bc.add_argument("--bc-width", type=int, default=144, help="predictor width (d_pred // heads must divide by 6 for 3D RoPE)")
    bc.add_argument("--bc-heads", type=int, default=6, help="predictor heads")
    bc.add_argument("--bc-ckpt", default=None, metavar="PATH",
                    help="where the block-causal predictor checkpoint goes (default data/jepa/ckpt/block_causal_<loss>.pt; never world_model.pt)")
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.n_train, args.plan_trials = 150, 1024, 10
    if args.bc_rollout > args.bc_frames:
        ap.error("--bc-rollout must be <= --bc-frames (the rollout loss uses the same K+1 frames)")
    if (args.bc_width // args.bc_heads) % 6 != 0:
        ap.error("--bc-width // --bc-heads must be a multiple of 6 (three RoPE axes, even chunks)")
    args.encoder_run = args.encoder_run or str(run_dir("jepa", "full"))
    args.bc_ckpt = args.bc_ckpt or str(ckpt_path("jepa", f"block_causal_{args.bc_loss}.pt"))
    args.out = args.out or str(run_dir("jepa", "block_causal" if args.stage == "block_causal" else "full"))
    os.makedirs(args.out, exist_ok=True)
    if args.stage == "block_causal":
        for f in ("ijepa.pt", "dynamics.pt"):
            if not os.path.exists(os.path.join(args.encoder_run, f)):
                raise SystemExit(f"{os.path.join(args.encoder_run, f)} not found: run `jepa_train all` first or pass --encoder-run")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    stages = ["pretrain", "video", "dynamics", "eval"] if args.stage == "all" else [args.stage]
    t0 = time.time()
    for s in stages:
        print(f"=== {s} ===", flush=True)
        {"pretrain": stage_pretrain, "video": stage_video, "dynamics": stage_dynamics, "eval": stage_eval,
         "block_causal": stage_block_causal}[s](args, dev, args.out)
        print(f"=== {s} done at {time.time() - t0:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
