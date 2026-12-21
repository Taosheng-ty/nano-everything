"""Play a trained decision model on BlockWorld and watch it.

    python -m nano_everything.decision.play --method bc --start 0,0 --goal 7,7
    python -m nano_everything.decision.play --method dt --random --seed 3 --target-return bfsx1.5
    python -m nano_everything.decision.play --method diffusion --start 2,0 --goal 5,7 --sample-steps 16
    python -m nano_everything.decision.play --method cem --start 0,0 --goal 7,7 --world-model fallback
    python -m nano_everything.decision.play --method all --random --seed 3      # four policies, one stacked strip

Loads the checkpoints written by ``decision/train.py`` (``--ckpt-dir``, default
``data/decision/ckpt``: ``bc.pt``, ``dt.pt``, ``flow.pt``, ``world_model.pt``; the released
weights from ``scripts/download_checkpoints.sh`` land in the same place), prints the maze
as text, runs one episode with the same budget rule as the evaluation (``max(4, 2 x BFS)``
steps), prints the action sequence, success and steps versus the BFS optimum, and writes a
GIF plus a frame-strip PNG of the episode (step index stamped on every frame; goal cell
drawn in green for the viewer; the policy sees the goal only as a separate goal image,
exactly as in training). Output file names encode the method and its knobs, so runs with
different target returns, samplers or horizons sit side by side under ``--out``.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

import nano_everything.decision.reference as D
from nano_everything.core.blockworld import ACTION_NAMES, BlockWorld, ascii_map
from nano_everything.core.paths import ckpt_path, data_dir, set_threads

METHODS = ("bc", "dt", "diffusion", "cem")
DEFAULT_CKPT_DIR = str(ckpt_path("decision", "bc.pt").parent)
WORLD_MODELS = ("fallback", "jepa", "mds", "coords", "onehot")


def parse_cell(s: str) -> tuple[int, int]:
    try:
        r, c = (int(x) for x in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{s!r} is not a row,col pair like 2,0") from None
    return r, c


def parse_target_return(spec: str, env: BlockWorld):
    """``bfs`` or ``bfsx1.5`` -> target = -(ratio x BFS distance); a number -> constant."""
    if spec.startswith("bfs"):
        try:
            ratio = float(spec[4:]) if spec.startswith("bfsx") else 1.0
        except ValueError:
            raise SystemExit(f"--target-return {spec!r}: use bfs, bfsx<ratio> (e.g. bfsx1.5) or a number") from None
        return D.bfs_target_rtg(env, ratio), f"-{ratio:g} x BFS"
    try:
        const = float(spec)
    except ValueError:
        raise SystemExit(f"--target-return {spec!r}: use bfs, bfsx<ratio> (e.g. bfsx1.5) or a number") from None
    return D.constant_target_rtg(const), f"{const:g} (constant)"


def need_ckpt(path: str) -> str:
    """One line with both ways to get a missing decision checkpoint."""
    if not os.path.exists(path):
        raise SystemExit(
            f"checkpoint not found: {path}\n"
            f"  released weights:  bash scripts/download_checkpoints.sh decision\n"
            f"  or train your own: python -m nano_everything.decision.train --models-only   (about 3 min on one GPU)\n"
            f"  (checkpoint dir is --ckpt-dir, default $NANO_DATA/decision/ckpt)")
    return path


def build_policy(method: str, args, env: BlockWorld, dev) -> tuple[D.Policy, str, str]:
    """Returns (policy, human description, file-name tag with the knobs that matter)."""
    ck = args.ckpt_dir
    if method == "bc":
        net = D.load_checkpoint(need_ckpt(os.path.join(ck, "bc.pt")), dev)
        chunk = net.ctor_kwargs["chunk"]
        if args.open_loop and chunk == 1:
            print("note: bc.pt predicts one action at a time (chunk 1), so --open-loop changes nothing for it")
        loop = "open" if args.open_loop and chunk > 1 else "closed"
        return (D.ChunkPolicy(D.make_bc_sampler(net, dev), chunk if args.open_loop else 1),
                f"BC (chunk {chunk}, {loop}-loop)", "bc" + ("_openloop" if loop == "open" else ""))
    if method == "dt":
        model = D.load_checkpoint(need_ckpt(os.path.join(ck, "dt.pt")), dev)
        fn, desc = parse_target_return(args.target_return, env)
        tag = f"dt_tr-{args.target_return.replace('.', 'p')}" + ("_sample" if args.sample else "")
        return D.DTPolicy(model, fn, dev, greedy=not args.sample), f"Decision Transformer, target return {desc}" + (", sampled" if args.sample else ""), tag
    if method == "diffusion":
        net = D.load_checkpoint(need_ckpt(os.path.join(ck, "flow.pt")), dev)
        chunk = net.ctor_kwargs["chunk"]
        sampler = D.make_flow_sampler(net, dev, steps=args.sample_steps, seed=args.seed)
        loop = "open" if args.open_loop else "closed"
        return (D.ChunkPolicy(sampler, chunk if args.open_loop else 1),
                f"flow-matching policy (chunk {chunk}, {args.sample_steps} Euler steps, {loop}-loop)",
                f"diffusion_s{args.sample_steps}" + ("_openloop" if args.open_loop else ""))
    if method == "cem":
        if args.world_model == "fallback":
            wm = D.load_checkpoint(need_ckpt(os.path.join(ck, "world_model.pt")), dev)
        elif args.world_model == "jepa":
            wm = D.load_jepa_world_model(args.jepa_ckpt, device=dev)
            if wm is None:
                raise SystemExit(f"Module 7's world model not found: {args.jepa_ckpt}\n"
                                 f"  released weights:  bash scripts/download_checkpoints.sh jepa\n"
                                 f"  or train your own: python -m nano_everything.jepa.train all   (about 15 min on one GPU)")
        else:
            wm = D.OracleWorldModel(env, latent=args.world_model)
        pol = D.MPCPolicy(wm, horizon=args.horizon, execute=1, device=dev, seed=args.seed, num_samples=512, elites=64, iters=8)
        return pol, f"CEM/MPC in the {args.world_model} latent (horizon {args.horizon})", f"cem_{args.world_model}_h{args.horizon}"
    raise ValueError(method)


def upscale(frame_chw: np.ndarray, k: int = 4) -> np.ndarray:
    img = np.transpose(frame_chw, (1, 2, 0))
    return np.repeat(np.repeat(img, k, axis=0), k, axis=1)


def stamp(frame: np.ndarray, text: str, band: int = 14) -> np.ndarray:
    """Add a white band above the frame with the step index (and anything else) in it."""
    h, w, _ = frame.shape
    canvas = Image.new("RGB", (w, h + band), (255, 255, 255))
    canvas.paste(Image.fromarray(frame), (0, band))
    ImageDraw.Draw(canvas).text((2, 1), text, fill=(0, 0, 0))
    return np.asarray(canvas)


def save_gif(frames: list[np.ndarray], path: str, ms: int = 350) -> None:
    ims = [Image.fromarray(f) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=[ms] * (len(ims) - 1) + [4 * ms], loop=0)


def strip_image(frames: list[np.ndarray], max_frames: int = 12, gap: int = 6) -> tuple[np.ndarray, int]:
    """Up to ``max_frames`` evenly spaced frames side by side (first and last always kept)."""
    idx = list(range(len(frames)))
    if len(idx) > max_frames:
        idx = sorted(set(np.linspace(0, len(frames) - 1, max_frames).round().astype(int).tolist()))
    h, w, _ = frames[0].shape
    strip = np.full((h, len(idx) * (w + gap) - gap, 3), 255, dtype=np.uint8)
    for j, i in enumerate(idx):
        strip[:, j * (w + gap): j * (w + gap) + w] = frames[i]
    return strip, len(idx)


def run_episode(method: str, args, env: BlockWorld, start, goal, dev) -> dict:
    policy, desc, tag = build_policy(method, args, env, dev)
    opt = len(env.shortest_path(start, goal))
    budget = max(4, int(math.ceil(args.budget_ratio * opt)))
    obs = env.reset(pos=start, goal=goal)
    policy.reset(obs, env.render(goal))
    frames, actions, positions = [stamp(upscale(env.render(env.pos, goal=goal)), "t=0 start")], [], [env.pos]
    t0 = time.time()
    while env.pos != goal and len(actions) < budget:
        a = int(policy.act(obs))
        obs, pos = env.step(a)
        actions.append(a)
        positions.append(pos)
        frames.append(stamp(upscale(env.render(pos, goal=goal)), f"t={len(actions)} {ACTION_NAMES[a]}"))
    return dict(method=method, desc=desc, tag=tag, frames=frames, actions=actions, positions=positions, opt=opt,
                budget=budget, success=env.pos == goal, elapsed=time.time() - t0)


def report(ep: dict) -> None:
    print(f"method   : {ep['desc']}")
    print(f"actions  : {' '.join(ACTION_NAMES[a] for a in ep['actions']) if ep['actions'] else '(none)'}")
    print(f"path     : {' -> '.join(str(p) for p in ep['positions'])}")
    print(f"result   : {'SUCCESS' if ep['success'] else 'FAIL'} in {len(ep['actions'])} steps "
          f"({len(ep['actions']) / ep['opt']:.2f} x BFS){'' if ep['success'] else ', goal not reached within budget'}; "
          f"{ep['elapsed']:.1f}s of inference")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=METHODS + ("all",), required=True,
                    help="policy to play; 'all' runs bc, dt, diffusion and cem (fallback) on the same pair and stacks the strips")
    ap.add_argument("--start", type=parse_cell, metavar="R,C", help="row,col of the agent, e.g. 0,0 (needs --goal)")
    ap.add_argument("--goal", type=parse_cell, metavar="R,C", help="row,col of the goal, e.g. 7,7 (needs --start)")
    ap.add_argument("--random", action="store_true", help="draw a held-out style (start, goal) pair from --seed (the default when no cells are given)")
    ap.add_argument("--target-return", default="bfsx1.5", metavar="SPEC",
                    help="DT only: 'bfs', 'bfsx<ratio>' (target = -ratio x BFS distance) or a constant like -6 (default: bfsx1.5)")
    ap.add_argument("--sample", action="store_true", help="DT only: sample actions instead of argmax")
    ap.add_argument("--sample-steps", type=int, default=16, help="diffusion only: Euler steps of the flow sampler (default: 16)")
    ap.add_argument("--open-loop", action="store_true", help="bc/diffusion: execute the whole action chunk before re-planning (no-op for chunk-1 models)")
    ap.add_argument("--world-model", choices=WORLD_MODELS, default="fallback",
                    help="cem only: learned fallback model, Module 7's JEPA model, or an oracle-dynamics latent (default: fallback)")
    ap.add_argument("--horizon", type=int, default=10, help="cem only: planning horizon (default: 10)")
    ap.add_argument("--jepa-ckpt", default=D.DEFAULT_JEPA_CKPT, metavar="PATH", help="cem --world-model jepa: Module 7 checkpoint (default: %(default)s)")
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR, metavar="DIR", help="directory with bc.pt dt.pt flow.pt world_model.pt (default: %(default)s)")
    ap.add_argument("--out", default=None, metavar="DIR", help=f"where GIFs and strips go (default: {data_dir('decision') / 'play'})")
    ap.add_argument("--budget-ratio", type=float, default=2.0, help="step budget = max(4, ratio x BFS distance) (default: 2.0)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the random pair and every sampler (default: 0)")
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)   # keep prints and error lines in order when piped
    if (args.start is None) != (args.goal is None):
        ap.error("--start and --goal go together (give both, or neither for a random pair)")
    if args.random and args.start is not None:
        ap.error("--random and --start/--goal are exclusive")
    if args.sample_steps < 1 or args.horizon < 1 or args.budget_ratio <= 0:
        ap.error("--sample-steps and --horizon must be >= 1, --budget-ratio > 0")
    set_threads()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # the JEPA world model was trained on frames with the goal cell drawn; every other model was not
    env = BlockWorld(seed=args.seed, draw_goal=(args.method == "cem" and args.world_model == "jepa"))
    rng = np.random.default_rng(args.seed)
    if args.start is None:
        start, goal = D.eval_pairs(env, 1, seed=int(rng.integers(1 << 30)))[0]
        how = f"random pair from --seed {args.seed}; pass --start R,C --goal R,C to choose"
    else:
        start, goal = args.start, args.goal
        how = "chosen with --start/--goal"
        for name, cell in (("--start", start), ("--goal", goal)):
            if cell not in env.free_cells:
                raise SystemExit(f"{name} {cell} is a wall or off the grid. Free cells are '.' below:\n{ascii_map(env)}")
        if start == goal:
            ap.error("--start and --goal are the same cell")
    opt = len(env.shortest_path(start, goal))
    budget = max(4, int(math.ceil(args.budget_ratio * opt)))
    print(ascii_map(env, start, goal))
    print(f"episode  : start {start} -> goal {goal}   BFS optimum {opt} steps, budget {budget}   ({how})")

    out = args.out or str(data_dir("decision") / "play")
    os.makedirs(out, exist_ok=True)
    pair = f"{start[0]}-{start[1]}_to_{goal[0]}-{goal[1]}"
    methods = list(METHODS) if args.method == "all" else [args.method]
    episodes = []
    for m in methods:
        if args.method == "all":
            print(f"\n--- {m} ---")
        ep = run_episode(m, args, env, start, goal, dev)
        report(ep)
        gif = os.path.join(out, f"{ep['tag']}_{pair}.gif")
        save_gif(ep["frames"], gif)
        print(f"gif      : {gif}")
        if args.method != "all":
            strip, shown = strip_image(ep["frames"])
            path = os.path.join(out, f"{ep['tag']}_{pair}_strip.png")
            Image.fromarray(strip).save(path)
            print(f"strip    : {path}  ({shown} of {len(ep['frames'])} frames)")
        episodes.append(ep)

    if args.method == "all":
        # one stacked strip: a row per policy, labelled with the result, same frame columns
        rows = []
        for ep in episodes:
            strip, _ = strip_image(ep["frames"])
            label = f"{ep['desc']}  ->  {'SUCCESS' if ep['success'] else 'FAIL'} in {len(ep['actions'])} steps ({len(ep['actions']) / ep['opt']:.2f} x BFS)"
            rows.append(stamp(strip, label, band=16))
        w = max(r.shape[1] for r in rows)
        canvas = np.full((sum(r.shape[0] + 8 for r in rows), w, 3), 255, dtype=np.uint8)
        y = 0
        for r in rows:
            canvas[y:y + r.shape[0], : r.shape[1]] = r
            y += r.shape[0] + 8
        path = os.path.join(out, f"all_{pair}_strip.png")
        Image.fromarray(canvas).save(path)
        print(f"\n{'method':<12}{'result':<10}{'steps':>6}{'x BFS':>8}")
        for ep in episodes:
            print(f"{ep['method']:<12}{'SUCCESS' if ep['success'] else 'FAIL':<10}{len(ep['actions']):>6}{len(ep['actions']) / ep['opt']:>8.2f}")
        print(f"strip    : {path}  (one row per policy)")


if __name__ == "__main__":
    main()
