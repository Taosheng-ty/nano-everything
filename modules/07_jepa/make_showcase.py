"""Pick valid Module 7 plans and render them as labelled imagined-vs-true GIFs.

Draws many random (start, goal) pairs on BlockWorld, stratified by BFS distance, plans each
with CEM in the released world model's latent space, executes the plan open-loop in the exact
simulator and scores it (goal reached, steps vs the BFS optimum, imagined == true per step).
Keeps six successes of increasing distance and writes:

  modules/07_jepa/results/showcase_<k>.gif      one plan: imagined (left) | true (right), bannered
  modules/07_jepa/results/showcase_gallery.gif  a grid of the kept plans for the README
  modules/07_jepa/results/showcase.md           what was kept and why, success by distance, failures

    python modules/07_jepa/make_showcase.py            # CPU: about 15 min of planning, then seconds
    python modules/07_jepa/make_showcase.py --replan   # ignore the cached trials in data/jepa/showcase_trials.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nano_everything.jepa import reference as J  # noqa: E402
from nano_everything.core.blockworld import ACTION_NAMES, CELL, GOAL, BlockWorld  # noqa: E402
from nano_everything.jepa.play import fit_probe, imagine  # noqa: E402
from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.paths import data_dir, require_ckpt, set_threads  # noqa: E402

OUT = ROOT / "modules" / "07_jepa" / "results"
HORIZON, ITERS, POP = 6, 6, 512          # the §6 planner settings
PER_DISTANCE = 10                        # candidates per BFS distance 1..HORIZON
RED = (220, 60, 60)


def sample_pairs(env: BlockWorld, rng: np.random.Generator) -> list[tuple[tuple[int, int], tuple[int, int], int]]:
    """PER_DISTANCE distinct (start, goal) pairs for every BFS distance 1..HORIZON."""
    want = {d: PER_DISTANCE for d in range(1, HORIZON + 1)}
    pairs, seen = [], set()
    while any(want.values()):
        s = env.free_cells[rng.integers(len(env.free_cells))]
        g = env.free_cells[rng.integers(len(env.free_cells))]
        if s == g or (s, g) in seen:
            continue
        d = len(env.shortest_path(s, g))
        if want.get(d, 0) > 0:
            want[d] -= 1
            seen.add((s, g))
            pairs.append((s, g, d))
    return pairs


def plan_one(wm, probe, env: BlockWorld, start, goal, dist: int, seed: int) -> dict:
    env.goal = goal
    z0 = wm.encode(torch.from_numpy(env.render(start, goal=goal)[None]))
    zg = wm.encode(torch.from_numpy(env.render(goal, goal=goal)[None]))
    gen = torch.Generator().manual_seed(seed)
    plan = J.cem_plan(wm.predict, z0, zg, horizon=HORIZON, iters=ITERS, pop=POP, elite=POP // 10 + 8, generator=gen)
    actions = [int(a) for a in plan.tolist()]
    imagined, true = imagine(wm, probe, env, start, goal, actions)
    first_hit = next((t + 1 for t, p in enumerate(true) if p == goal), None)
    agree = sum(a == b for a, b in zip(imagined, true))
    return dict(start=start, goal=goal, dist=dist, seed=seed, actions=actions, imagined=imagined, true=true,
                reached=true[-1] == goal, first_hit=first_hit, agree=agree)


def to_pil(img: np.ndarray, scale: int) -> Image.Image:
    return Image.fromarray(img.transpose(1, 2, 0)).resize((img.shape[2] * scale, img.shape[1] * scale), Image.NEAREST)


def pair_frame(env: BlockWorld, r: dict, t: int, scale: int, label_size: int = 15) -> Image.Image:
    """imagined | true at plan step t (t = 0 is the start), with a step/action line underneath."""
    goal = r["goal"]
    p_im = r["start"] if t == 0 else r["imagined"][t - 1]
    p_tr = r["start"] if t == 0 else r["true"][t - 1]
    a, b = to_pil(env.render(p_im, goal=goal), scale), to_pil(env.render(p_tr, goal=goal), scale)
    gap, top, line_h = 14, label_size + 12, label_size + 6
    foot = 2 * line_h + 6
    W = a.width * 2 + gap
    im = Image.new("RGB", (W, top + a.height + foot), BG)
    d = ImageDraw.Draw(im)
    f = font(label_size, bold=True)
    d.text((a.width // 2, top // 2), "imagined", fill=OUTPUT_COLOR, font=f, anchor="mm")
    d.text((a.width + gap + b.width // 2, top // 2), "true (simulator)", fill=DIM, font=f, anchor="mm")
    im.paste(a, (0, top))
    im.paste(b, (a.width + gap, top))
    # the goal cell keeps a thin green outline so "agent on goal" stays visible after the renderer paints over it
    cs = CELL * scale
    for x0 in (0, a.width + gap):
        gx, gy = x0 + goal[1] * cs, top + goal[0] * cs
        d.rectangle([gx, gy, gx + cs - 1, gy + cs - 1], outline=GOAL, width=2)
    if t == 0:
        d.rectangle([0, top, a.width - 1, top + a.height - 1], outline=INPUT_COLOR, width=3)
        d.rectangle([a.width + gap, top, W - 1, top + a.height - 1], outline=INPUT_COLOR, width=3)
    elif p_im != p_tr:
        d.rectangle([0, top, a.width - 1, top + a.height - 1], outline=RED, width=3)
    # footer (two lines): step + action while executing; the verdict once the plan is done
    y1, y2 = top + a.height + 3 + line_h // 2, top + a.height + 3 + line_h + line_h // 2
    steps = lambda k: f"{k} step" + ("" if k == 1 else "s")  # noqa: E731
    if t == 0:
        d.text((W // 2, y1), "start: red agent, green goal", fill=INPUT_COLOR, font=f, anchor="mm")
        d.text((W // 2, y2), f"BFS optimum {steps(r['dist'])}", fill=INPUT_COLOR, font=f, anchor="mm")
    elif t < len(r["actions"]):
        d.text((W // 2, y1), f"step {t}/{len(r['actions'])}: {ACTION_NAMES[r['actions'][t - 1]]}", fill=FG, font=f, anchor="mm")
        if r["first_hit"] is not None and t >= r["first_hit"]:
            d.text((W // 2, y2), f"on goal since step {r['first_hit']}", fill=OUTPUT_COLOR, font=f, anchor="mm")
    elif r["reached"]:
        d.text((W // 2, y1), f"goal reached in {steps(r['first_hit'])}", fill=OUTPUT_COLOR, font=f, anchor="mm")
        d.text((W // 2, y2), f"(optimal {steps(r['dist'])})", fill=OUTPUT_COLOR, font=f, anchor="mm")
    else:
        d.text((W // 2, y1), "did NOT reach the goal", fill=RED, font=f, anchor="mm")
        d.text((W // 2, y2), f"(optimal {steps(r['dist'])})", fill=RED, font=f, anchor="mm")
    return im


def save_gif(path: Path, frames: list[Image.Image], duration=550, hold_last=1500):
    durs = [duration] * len(frames)
    durs[0] = max(duration, 900)
    durs[-1] = hold_last
    q = [f.quantize(colors=128, method=Image.MEDIANCUT) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False)


def plan_words(actions: list[int]) -> str:
    return " ".join(ACTION_NAMES[a] for a in actions)


def render_single(env: BlockWorld, r: dict, path: Path, scale: int = 4):
    frames = [pair_frame(env, r, t, scale) for t in range(len(r["actions"]) + 1)]
    W = frames[0].width
    inp = f"start {r['start']} -> goal {r['goal']}, BFS distance {r['dist']}"
    out = f"CEM plan: {plan_words(r['actions'])}; goal reached in {r['first_hit']} steps, " \
          f"imagined == true at {r['agree']}/{len(r['true'])} steps"
    banner = io_banner(W, inp, out, size=17, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


def render_gallery(env: BlockWorld, rs: list[dict], path: Path, cols: int = 3, scale: int = 2):
    cap_f = font(15, bold=True)
    cap_h = 26
    T = max(len(r["actions"]) for r in rs) + 1
    tiles_per_t = []
    for t in range(T):
        tiles = []
        for r in rs:
            p = pair_frame(env, r, min(t, len(r["actions"])), scale, label_size=14)
            tile = Image.new("RGB", (p.width, p.height + cap_h), BG)
            d = ImageDraw.Draw(tile)
            d.text((4, 4), f"{r['start']} -> {r['goal']}   BFS {r['dist']}", fill=INPUT_COLOR, font=cap_f)
            tile.paste(p, (0, cap_h))
            tiles.append(tile)
        tiles_per_t.append(tiles)
    tw, th = tiles_per_t[0][0].size
    rows = (len(rs) + cols - 1) // cols
    pad = 12
    W, H = cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad
    frames = []
    for tiles in tiles_per_t:
        sheet = Image.new("RGB", (W, H), BG)
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (pad + (i % cols) * (tw + pad), pad + (i // cols) * (th + pad)))
        frames.append(sheet)
    banner = io_banner(W, "start cell + goal cell (amber frames), BFS distance 1 to 6",
                       "CEM plan in latent space, executed step by step: imagined state (left) vs the exact simulator (right)",
                       size=17, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


def pick(results: list[dict]) -> list[dict]:
    """One success per BFS distance 1..6: imagined == true at every step, fewest steps to the goal."""
    kept = []
    for d in range(1, HORIZON + 1):
        cands = [r for r in results if r["dist"] == d and r["reached"] and r["agree"] == len(r["true"])]
        if not cands:
            cands = [r for r in results if r["dist"] == d and r["reached"]]
        if cands:
            kept.append(min(cands, key=lambda r: (r["first_hit"], -r["agree"])))
    return kept


def main():
    set_threads()
    torch.manual_seed(0)
    ckpt = require_ckpt("jepa", "world_model.pt")
    wm = J.load_world_model(str(ckpt))
    env = BlockWorld(seed=0, draw_goal=wm.cfg.draw_goal)
    probe = fit_probe(J, wm, env, seed=0)
    cache = data_dir("jepa") / "showcase_trials.json"
    if cache.exists() and "--replan" not in sys.argv:
        print(f"using cached trials from {cache} (pass --replan to redo the planning)")
        results = json.loads(cache.read_text())
        for r in results:                      # json turns tuples into lists
            for k in ("start", "goal"):
                r[k] = tuple(r[k])
            for k in ("imagined", "true"):
                r[k] = [tuple(p) for p in r[k]]
    else:
        rng = np.random.default_rng(2024)
        pairs = sample_pairs(env, rng)
        results = [plan_one(wm, probe, env, s, g, d, seed=i) for i, (s, g, d) in enumerate(pairs)]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(results))
    for r in results:
        print(f"d={r['dist']} {r['start']}->{r['goal']} {'OK ' if r['reached'] else 'FAIL'} hit={r['first_hit']} "
              f"agree={r['agree']}/{len(r['true'])} plan={plan_words(r['actions'])}")

    OUT.mkdir(parents=True, exist_ok=True)
    kept = pick(results)
    n_ok = sum(r["reached"] for r in results)
    lines = ["# Module 7 showcase: what was kept and why", "",
             f"{len(results)} planning trials: {PER_DISTANCE} random (start, goal) pairs for every BFS distance 1..{HORIZON}, "
             f"CEM with horizon {HORIZON}, {ITERS} iterations, population {POP}, final-state latent L2 cost (the §6 "
             f"settings), each plan executed open-loop in the exact simulator. A trial passes when the agent ends "
             f"on the goal; imagined states are decoded from the latents with the position probe.", "",
             "Kept: for each distance 1..6 the success whose imagined rollout matches the true one at every step, "
             "ties broken by fewest steps to the goal.", "",
             "| file | start -> goal | BFS | CEM plan | steps to goal | imagined == true |", "|---|---|---|---|---|---|"]
    for k, r in enumerate(kept):
        name = f"showcase_{k}.gif"
        render_single(env, r, OUT / name)
        lines.append(f"| {name} | {r['start']} -> {r['goal']} | {r['dist']} | {plan_words(r['actions'])} | "
                     f"{r['first_hit']} | {r['agree']}/{len(r['true'])} |")
        print(lines[-1])
    render_gallery(env, kept, OUT / "showcase_gallery.gif")

    lines += ["", f"Success over all {len(results)} trials: {n_ok}/{len(results)} = {n_ok / len(results):.2f} "
                  "(the released eval reports 0.76 on 100 trials with the same settings).", "",
              "| BFS distance | success | mean steps to goal (successes) | imagined == true (all steps) |", "|---|---|---|---|"]
    for d in range(1, HORIZON + 1):
        rs = [r for r in results if r["dist"] == d]
        ok = [r for r in rs if r["reached"]]
        hit = f"{np.mean([r['first_hit'] for r in ok]):.1f}" if ok else "-"
        full = sum(r["agree"] == len(r["true"]) for r in rs)
        lines.append(f"| {d} | {len(ok)}/{len(rs)} | {hit} | {full}/{len(rs)} |")
    fails = sorted([r for r in results if not r["reached"]], key=lambda r: (r["agree"], -r["dist"]))
    n_planner = sum(r["agree"] == len(r["true"]) for r in fails)
    lines += ["", f"{len(fails)} failures; in {n_planner} of them the imagination matched the truth at every step, so "
                  "the plan was wrong, not the model (the final-state L2 cost is flat far from the goal, §6). "
                  "Worst imagined-vs-true agreement first:", ""]
    for r in fails[:3]:
        first_bad = next((t + 1 for t, (a, b) in enumerate(zip(r["imagined"], r["true"])) if a != b), None)
        where = f"imagination diverges at step {first_bad} (imagined {r['imagined'][first_bad - 1]}, true {r['true'][first_bad - 1]})" \
            if first_bad else "imagination matches the truth at every step: the planner, not the model, is at fault"
        lines.append(f"- {r['start']} -> {r['goal']} (BFS {r['dist']}): plan `{plan_words(r['actions'])}` ends at "
                     f"{r['true'][-1]}; {where}")
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-14:]))


if __name__ == "__main__":
    main()
