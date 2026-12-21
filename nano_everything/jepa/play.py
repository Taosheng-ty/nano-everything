"""Play with the trained JEPA world model (``modules/07_jepa/README.md``, "Try it").

Plan mode (default): pick a start and a goal, run CEM in latent space, print the plan next
to the BFS optimum, execute it in the real environment, and write a frame strip + GIF of the
*imagined* rollout (latents decoded to positions by a probe, then rendered) above the true
rollout.

    python -m nano_everything.jepa.play --start 7,0 --goal 2,1
    python -m nano_everything.jepa.play --random --seed 3
    python -m nano_everything.jepa.play --start 7,0 --dream right,right,up,up

Dream mode (``--dream a,b,c``): no planning; feed the action string to the world model and
show predicted vs true frames step by step (panels where the imagination is wrong get a red
border and a MISMATCH label).

Every run first prints the 8 x 8 grid as text (``#`` wall, ``S`` start, ``G`` goal) so you can
pick ``row,col`` cells by eye. Outputs go to ``--outdir`` (default ``data/jepa/play``):
``<name>.png`` (strip) and ``<name>.gif``. The probe used for decoding is fitted on the fly
from 512 rendered frames (a few seconds; no training), so the only artifact this needs is
the checkpoint, ``data/jepa/ckpt/world_model.pt`` by default.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

from nano_everything.core.blockworld import ACTION_NAMES, BlockWorld, ascii_map
from nano_everything.core.paths import ckpt_path, data_dir, require_ckpt, set_threads

class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Defaults in --help, docstring kept verbatim."""


SCALE = 4  # 64 px frames -> 256 px for the figures


def parse_cell(s: str) -> tuple[int, int]:
    try:
        r, c = (int(x) for x in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{s!r} is not a row,col pair like 7,0") from None
    return r, c


def parse_actions(s: str) -> list[int]:
    names = {n: i for i, n in enumerate(ACTION_NAMES)}
    out = []
    for tok in s.lower().replace(" ", "").split(","):
        if tok.isdigit() and int(tok) < len(ACTION_NAMES):
            out.append(int(tok))
        elif tok in names:
            out.append(names[tok])
        else:
            raise argparse.ArgumentTypeError(f"unknown action {tok!r}; use {', '.join(ACTION_NAMES)} or 0..4")
    if not out:
        raise argparse.ArgumentTypeError("--dream needs at least one action")
    return out


def fit_probe(J, wm, env: BlockWorld, n: int = 512, seed: int = 0):
    """Per-token ridge probe 'is this token the agent' fitted on freshly rendered frames."""
    import torch
    rng = np.random.default_rng(seed)
    frames, pos = [], []
    for _ in range(n):
        p = env.free_cells[rng.integers(len(env.free_cells))]
        g = env.free_cells[rng.integers(len(env.free_cells))]
        frames.append(env.render(p, goal=g))
        pos.append(p)
    z = wm.encode(torch.from_numpy(np.stack(frames)))
    return J.PositionProbe().fit(z, torch.tensor(pos))


def upscale(img: np.ndarray) -> np.ndarray:
    """(3, H, W) uint8 -> (H*SCALE, W*SCALE, 3)."""
    return np.kron(img.transpose(1, 2, 0), np.ones((SCALE, SCALE, 1), dtype=np.uint8))


def panel(top: np.ndarray, bottom: np.ndarray, title: str, top_label: str, bottom_label: str, mismatch: bool = False):
    """Two frames stacked vertically with labels; one column of the strip / one GIF frame.
    ``mismatch`` draws a red border around the imagined frame and labels it."""
    from PIL import Image, ImageDraw
    w = top.shape[1]
    canvas = Image.new("RGB", (w, 2 * top.shape[0] + 48), (255, 255, 255))
    canvas.paste(Image.fromarray(top), (0, 16))
    canvas.paste(Image.fromarray(bottom), (0, top.shape[0] + 32))
    d = ImageDraw.Draw(canvas)
    d.text((2, 2), title, fill=(0, 0, 0))
    d.text((2, top.shape[0] + 18), bottom_label, fill=(0, 0, 0))
    d.text((w - 6 * len(top_label) - 2, 2), top_label, fill=(90, 90, 90))
    if mismatch:
        d.rectangle([0, 16, w - 1, 16 + top.shape[0] - 1], outline=(220, 30, 30), width=4)
        d.text((w // 2 - 24, 20), "MISMATCH", fill=(220, 30, 30))
    return canvas


def save_strip_and_gif(panels, path_png: str, path_gif: str) -> None:
    from PIL import Image
    w, h = panels[0].size
    strip = Image.new("RGB", (w * len(panels) + 4 * (len(panels) - 1), h), (255, 255, 255))
    for i, p in enumerate(panels):
        strip.paste(p, (i * (w + 4), 0))
    strip.save(path_png)
    panels[0].save(path_gif, save_all=True, append_images=panels[1:], duration=600, loop=0)


def imagine(wm, probe, env: BlockWorld, start, goal, actions: list[int]):
    """Imagined positions (decoded from latents) and true positions for an action list."""
    import torch
    z = wm.encode(torch.from_numpy(env.render(start, goal=goal)[None]))
    zs = wm.rollout(z, torch.tensor([actions]))[0]                    # (H, T, D)
    imagined = [tuple(int(v) for v in p) for p in probe.predict(zs).tolist()]
    true = env.rollout(start, actions)
    return imagined, true


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=_HelpFormatter)
    ap.add_argument("--ckpt", default=None, metavar="PATH",
                    help=f"world-model checkpoint (default {ckpt_path('jepa', 'world_model.pt')})")
    ap.add_argument("--start", type=parse_cell, metavar="R,C", help="row,col of the agent (default: random)")
    ap.add_argument("--goal", type=parse_cell, metavar="R,C", help="row,col of the goal (default: random)")
    ap.add_argument("--random", action="store_true", help="draw a random start/goal pair 2..--horizon BFS steps apart")
    ap.add_argument("--dream", type=parse_actions, metavar="A,B,...",
                    help="comma-separated actions, e.g. right,right,up: imagine them instead of planning")
    ap.add_argument("--horizon", type=int, default=6, help="CEM planning horizon (actions per plan)")
    ap.add_argument("--pop", type=int, default=512, help="CEM population per iteration")
    ap.add_argument("--iters", type=int, default=6, help="CEM iterations")
    ap.add_argument("--cost", choices=["final_l2", "min_l2"], default="final_l2",
                    help="plan cost: latent distance to the goal at the last step, or the minimum over the plan")
    ap.add_argument("--seed", type=int, default=0, help="seed for the random pair, the probe and CEM")
    ap.add_argument("--outdir", default=None, metavar="DIR", help=f"where PNG + GIF go (default {data_dir('jepa') / 'play'})")
    ap.add_argument("--name", default=None, help="output file stem (default derived from start/goal/actions)")
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()                       # argument errors surface before torch is imported
    sys.stdout.reconfigure(line_buffering=True)   # keep prints and error lines in order when piped
    if args.horizon < 1 or args.pop < 8 or args.iters < 1:
        ap.error("--horizon and --iters must be >= 1, --pop >= 8")
    ckpt = require_ckpt("jepa", "world_model.pt", args.ckpt)

    import torch
    from nano_everything.jepa import reference as J
    set_threads()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wm = J.load_world_model(str(ckpt)).to(dev)
    env = BlockWorld(seed=args.seed, draw_goal=wm.cfg.draw_goal)
    rng = np.random.default_rng(args.seed)

    for what, cell in (("--start", args.start), ("--goal", args.goal)):
        if cell is not None and cell not in env.free_cells:
            raise SystemExit(f"{what} {cell} is a wall or off the grid. Free cells are '.' below:\n{ascii_map(env)}")
    if args.random or args.start is None:
        for _ in range(10_000):
            start = env.free_cells[rng.integers(len(env.free_cells))]
            goal = args.goal or env.free_cells[rng.integers(len(env.free_cells))]
            if 2 <= len(env.shortest_path(start, goal)) <= args.horizon:
                break
        else:
            raise SystemExit(f"no start found 2..{args.horizon} steps from {args.goal}; raise --horizon or drop --goal")
    else:
        start = args.start
        goal = args.goal
        if goal is None:
            while goal is None or goal == start:
                goal = env.free_cells[rng.integers(len(env.free_cells))]
    if start == goal:
        raise SystemExit("start and goal are the same cell")
    env.goal = goal
    bfs = env.shortest_path(start, goal)
    print(ascii_map(env, start, goal))
    print(f"start {start}  goal {goal}  BFS distance {len(bfs)}")
    if args.dream is None and len(bfs) > args.horizon:
        print(f"warning: the goal is {len(bfs)} steps away but --horizon is {args.horizon}; "
              f"no plan of that length can reach it (pass --horizon {len(bfs)} or more)")

    probe = fit_probe(J, wm, env, seed=args.seed)
    outdir = args.outdir or str(data_dir("jepa") / "play")
    os.makedirs(outdir, exist_ok=True)

    if args.dream is not None:
        actions = args.dream
        name = args.name or f"dream_{start[0]}{start[1]}_" + "-".join(ACTION_NAMES[a] for a in actions)
        imagined, true = imagine(wm, probe, env, start, goal, actions)
        print(f"actions {[ACTION_NAMES[a] for a in actions]}")
        print(f"{'step':>4}  {'action':>6}  {'predicted':>10}  {'true':>8}")
        for t, (a, pi, pt) in enumerate(zip(actions, imagined, true), 1):
            print(f"{t:>4}  {ACTION_NAMES[a]:>6}  {str(pi):>10}  {str(pt):>8}  {'' if pi == pt else '<-- mismatch'}")
        n_ok = sum(a == b for a, b in zip(imagined, true))
        print(f"imagined == true at {n_ok}/{len(true)} steps")
        title = "dream"
    else:
        z0 = wm.encode(torch.from_numpy(env.render(start, goal=goal)[None]))
        zg = wm.encode(torch.from_numpy(env.render(goal, goal=goal)[None]))
        cost = {"final_l2": J.final_l2_cost, "min_l2": J.min_l2_cost}[args.cost]
        gen = torch.Generator(device=dev).manual_seed(args.seed)
        plan = J.cem_plan(wm.predict, z0, zg, horizon=args.horizon, iters=args.iters, pop=args.pop,
                          elite=max(8, args.pop // 10), generator=gen, cost_fn=cost)
        actions = [int(a) for a in plan.tolist()]
        imagined, true = imagine(wm, probe, env, start, goal, actions)
        reached = true[-1] == goal
        first_hit = next((t + 1 for t, p in enumerate(true) if p == goal), None)
        name = args.name or f"plan_{start[0]}{start[1]}_to_{goal[0]}{goal[1]}"
        print(f"BFS optimum : {[ACTION_NAMES[a] for a in bfs]}")
        print(f"CEM plan    : {[ACTION_NAMES[a] for a in actions]}  (cost {args.cost}, horizon {args.horizon})")
        print(f"result      : {'reached goal' if reached else 'did NOT end on goal'}"
              + (f", first on goal at step {first_hit}" if first_hit else "")
              + f"; imagined == true at {sum(a == b for a, b in zip(imagined, true))}/{len(true)} steps")
        title = "plan"

    frames_top = [upscale(env.render(start, goal=goal))] + [upscale(env.render(p, goal=goal)) for p in imagined]
    frames_bot = [upscale(env.render(start, goal=goal))] + [upscale(env.render(p, goal=goal)) for p in true]
    labels = ["start"] + [ACTION_NAMES[a] for a in actions]
    wrong = [False] + [pi != pt for pi, pt in zip(imagined, true)]
    panels = [panel(ft, fb, f"{title} t={t}: {lab}", "imagined", "true", mismatch=bad)
              for t, (ft, fb, lab, bad) in enumerate(zip(frames_top, frames_bot, labels, wrong))]
    png, gif = os.path.join(outdir, name + ".png"), os.path.join(outdir, name + ".gif")
    save_strip_and_gif(panels, png, gif)
    print(f"wrote {os.path.abspath(png)} and {os.path.abspath(gif)}")


if __name__ == "__main__":
    main()
