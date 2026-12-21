"""Pick informative Module 8 episodes and render them as a labelled four-policy gallery.

Draws many held-out (start, goal) pairs in BlockWorld across BFS distances, runs the four
released policies (BC, Decision Transformer, flow policy, CEM in the fallback latent) on
every pair with the evaluation budget ``max(4, 2 x BFS)``, grades each episode against the
exact BFS optimum, keeps six pairs whose four outcomes are informative, and writes:

  modules/08_decision/results/showcase_<k>.gif      one pair: four policies side by side, stepping in sync
  modules/08_decision/results/showcase_gallery.gif  the kept pairs stacked, for the README
  modules/08_decision/results/showcase.md           the table of what was kept, the pass rates, the worst cases

    python modules/08_decision/make_showcase.py            # CPU is fine (about 3 minutes)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import nano_everything.decision.reference as D  # noqa: E402
from nano_everything.core.blockworld import BlockWorld  # noqa: E402
from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.paths import ckpt_path, data_dir, set_threads  # noqa: E402

OUT = ROOT / "modules" / "08_decision" / "results"
POLICIES = ("bc", "dt", "flow", "cem")
TITLES = {"bc": "behaviour cloning", "dt": "Decision Transformer", "flow": "flow policy", "cem": "CEM planner"}
BUCKETS = [(2, 4), (5, 7), (8, 10), (11, 14)]            # BFS distance ranges of the candidate pairs
PER_BUCKET = 12
WALL = (110, 110, 120)
FAIL_COLOR = (255, 99, 99)
STEP_MS, HOLD_MS = 320, 1500


# --------------------------------------------------------------------------- #
# policies and episodes
# --------------------------------------------------------------------------- #
def build_policies(env: BlockWorld, dev: str, seed: int) -> dict[str, D.Policy]:
    ck = ckpt_path("decision", "bc.pt").parent
    bc = D.load_checkpoint(str(ck / "bc.pt"), dev)
    dt = D.load_checkpoint(str(ck / "dt.pt"), dev)
    flow = D.load_checkpoint(str(ck / "flow.pt"), dev)
    wm = D.load_checkpoint(str(ck / "world_model.pt"), dev)
    return {
        "bc": D.ChunkPolicy(D.make_bc_sampler(bc, dev), 1),
        "dt": D.DTPolicy(dt, D.bfs_target_rtg(env, 1.0), dev, greedy=True),     # ask for the optimal return
        "flow": D.ChunkPolicy(D.make_flow_sampler(flow, dev, steps=16, seed=seed), 1),
        "cem": D.MPCPolicy(wm, horizon=10, execute=1, device=dev, seed=seed, num_samples=512, elites=64, iters=8),
    }


def candidate_pairs(env: BlockWorld, seed: int) -> list[tuple[tuple[int, int], tuple[int, int], int]]:
    """``PER_BUCKET`` random pairs per BFS-distance bucket, as (start, goal, bfs)."""
    rng = np.random.default_rng(seed)
    cells = env.free_cells
    got: dict[int, list] = {i: [] for i in range(len(BUCKETS))}
    seen = set()
    while any(len(v) < PER_BUCKET for v in got.values()):
        s, g = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
        if s == g or (s, g) in seen:
            continue
        d = len(env.shortest_path(s, g))
        for i, (lo, hi) in enumerate(BUCKETS):
            if lo <= d <= hi and len(got[i]) < PER_BUCKET:
                got[i].append((s, g, d))
                seen.add((s, g))
    pairs = [p for i in range(len(BUCKETS)) for p in got[i]]
    return sorted(pairs, key=lambda p: (p[2], p[0], p[1]))


def run_episode(policy: D.Policy, env: BlockWorld, start, goal, bfs: int) -> dict:
    budget = max(4, int(math.ceil(2.0 * bfs)))
    obs = env.reset(pos=start, goal=goal)
    policy.reset(obs, env.render(goal))
    positions = [env.pos]
    while env.pos != goal and len(positions) - 1 < budget:
        obs, pos = env.step(int(policy.act(obs)))
        positions.append(pos)
    steps = len(positions) - 1
    ok = env.pos == goal
    return dict(positions=positions, steps=steps, success=ok, excess=(steps - bfs) if ok else None, budget=budget)


def bucket_of(d: int) -> int:
    return next(i for i, (lo, hi) in enumerate(BUCKETS) if lo <= d <= hi)


def n_ok(r: dict) -> int:
    return sum(r[p]["success"] for p in POLICIES)


def total_excess(r: dict) -> int:
    return sum(r[p]["excess"] or 0 for p in POLICIES)


def failed_names(r: dict) -> str:
    return ", ".join(TITLES[p] for p in POLICIES if not r[p]["success"])


def select(results: list[dict], n_keep: int = 6) -> tuple[list[dict], list[str]]:
    """Kept pairs with a one-line reason each; the rules are fixed, the data decides.

    1. Per distance bucket: the all-succeed pair with the fewest extra steps (ties: longer BFS).
       A bucket with no all-succeed pair contributes instead its pair with the most successes and
       then the fewest extra steps, labelled as a failure.
    2. A visible detour: the all-succeed pair, not yet kept, with the largest single excess (>= 2).
    3. A learned-policy failure: the shortest pair where BC, DT or the flow policy fails while at
       least two policies succeed (CEM failing far from the goal is the expected story; a
       learned policy failing on a short maze is the one to look at).
    4. Fill with the remaining pairs with the most successes and then the longest BFS."""
    kept, why = [], []

    def keep(r, reason):
        if r is not None and r not in kept and len(kept) < n_keep:
            kept.append(r)
            why.append(reason)

    for b, (lo, hi) in enumerate(BUCKETS):
        rs = [r for r in results if bucket_of(r["bfs"]) == b]
        clean = [r for r in rs if n_ok(r) == 4]
        if clean:
            keep(min(clean, key=lambda r: (total_excess(r), -r["bfs"])),
                 f"all four reach the goal; fewest extra steps among the BFS {lo}-{hi} candidates")
        elif rs:
            r = min(rs, key=lambda r: (-n_ok(r), total_excess(r), -r["bfs"]))
            keep(r, f"no BFS {lo}-{hi} pair is solved by all four; the most successful one: {failed_names(r)} "
                    f"runs out of budget")
    detours = [r for r in results if n_ok(r) == 4 and max(r[p]["excess"] for p in POLICIES) >= 2]
    if detours:
        r = max(detours, key=lambda r: (max(r[p]["excess"] for p in POLICIES), r["bfs"]))
        slow = max(POLICIES, key=lambda p: r[p]["excess"])
        keep(r, f"visible detour: all four succeed, {TITLES[slow]} takes {r[slow]['excess']} extra steps")
    learned = [r for r in results if n_ok(r) >= 2 and any(not r[p]["success"] for p in ("bc", "dt", "flow"))]
    if learned:
        r = min(learned, key=lambda r: (r["bfs"], -n_ok(r)))
        keep(r, f"learned-policy failure on a short maze: {failed_names(r)} runs out of budget")
    for r in sorted(results, key=lambda r: (-n_ok(r), -r["bfs"])):
        keep(r, "fill: most successes, then longest BFS")
    order = sorted(range(len(kept)), key=lambda i: kept[i]["bfs"])
    return [kept[i] for i in order], [why[i] for i in order]


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def draw_grid(env: BlockWorld, start, goal, path: list[tuple[int, int]], cell: int) -> Image.Image:
    """The maze with the input (start S, goal G, amber) and the output (trajectory, green)."""
    n = env.size
    im = Image.new("RGB", (n * cell, n * cell), (30, 34, 42))
    d = ImageDraw.Draw(im)
    for r, c in env.walls:
        d.rectangle([c * cell, r * cell, (c + 1) * cell - 1, (r + 1) * cell - 1], fill=WALL)
    for k in range(1, n):                                      # faint cell grid
        d.line([(k * cell, 0), (k * cell, n * cell)], fill=(40, 45, 54))
        d.line([(0, k * cell), (n * cell, k * cell)], fill=(40, 45, 54))
    f = font(max(12, cell * 5 // 8), bold=True)
    gr, gc = goal
    d.rectangle([gc * cell + 1, gr * cell + 1, (gc + 1) * cell - 2, (gr + 1) * cell - 2], fill=INPUT_COLOR)
    d.text(((gc + 0.5) * cell, (gr + 0.5) * cell), "G", fill=(12, 14, 18), font=f, anchor="mm")
    sr, sc = start
    d.rectangle([sc * cell + 1, sr * cell + 1, (sc + 1) * cell - 2, (sr + 1) * cell - 2], outline=INPUT_COLOR, width=2)
    d.text(((sc + 0.5) * cell, (sr + 0.5) * cell), "S", fill=INPUT_COLOR, font=f, anchor="mm")
    ctr = [((c + 0.5) * cell, (r + 0.5) * cell) for r, c in path]
    if len(ctr) > 1:
        d.line(ctr, fill=OUTPUT_COLOR, width=max(2, cell // 6), joint="curve")
    for x, y in ctr[:-1]:
        rad = max(2, cell // 8)
        d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=OUTPUT_COLOR)
    x, y = ctr[-1]
    rad = cell * 0.36
    d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=OUTPUT_COLOR, outline=(12, 14, 18), width=2)
    return im


def status_lines(ep: dict, bfs: int, t: int) -> tuple[tuple[str, tuple], tuple[str, tuple]]:
    """The two status rows under a panel at animation step ``t``."""
    if t < ep["steps"]:
        return (f"step {t} of {ep['steps']}", DIM), (f"optimal {bfs}", DIM)
    if ep["success"]:
        extra = ep["steps"] - bfs
        return (f"\u2713 reached in {ep['steps']}", OUTPUT_COLOR), (f"optimal {bfs}" + (f" (+{extra} extra)" if extra else ""), OUTPUT_COLOR)
    return (f"\u2717 not reached in {ep['steps']}", FAIL_COLOR), (f"optimal {bfs}, budget spent", FAIL_COLOR)


def tile_frame(env: BlockWorld, r: dict, t: int, cell: int, gap: int, label_px: int = 15) -> Image.Image:
    """One pair at animation step ``t``: a header line, then four panels with title and two status rows."""
    f_head, f_lab = font(label_px + 1, bold=True), font(label_px, bold=True)
    head_h, title_h, row_h = label_px + 14, label_px + 8, label_px + 6
    status_h = 2 * row_h + 8
    g = env.size * cell
    W = 4 * g + 3 * gap
    im = Image.new("RGB", (W, head_h + title_h + g + status_h), BG)
    d = ImageDraw.Draw(im)
    s, go = r["start"], r["goal"]
    head_in = f"start S {s} \u2192 goal G {go}"
    d.text((0, 4), head_in, fill=INPUT_COLOR, font=f_head)
    x = d.textlength(head_in, font=f_head) + 24
    d.text((x, 4), f"BFS optimum {r['bfs']} steps, budget {r['bc']['budget']}", fill=FG, font=f_head)
    for i, p in enumerate(POLICIES):
        ep = r[p]
        x0 = i * (g + gap)
        d.text((x0 + g // 2, head_h + title_h // 2), TITLES[p], fill=FG, font=f_lab, anchor="mm")
        path = ep["positions"][: min(t, ep["steps"]) + 1]
        im.paste(draw_grid(env, s, go, path, cell), (x0, head_h + title_h))
        y = head_h + title_h + g + 4
        for (txt, col) in status_lines(ep, r["bfs"], t):
            d.text((x0 + g // 2, y + row_h // 2), txt, fill=col, font=f_lab, anchor="mm")
            y += row_h
    return im


def save_gif(path: Path, frames: list[Image.Image], step_ms: int = STEP_MS, hold_ms: int = HOLD_MS):
    """128-colour GIF with one shared palette (built from the first, middle and last frames stacked),
    so PIL stores only the changed region of each frame and the file stays small."""
    durs = [step_ms] * len(frames)
    durs[0] = max(step_ms, 700)
    durs[-1] = hold_ms
    picks = [frames[0], frames[len(frames) // 2], frames[-1]]
    sheet = Image.new("RGB", (frames[0].width, sum(f.height for f in picks)))
    y = 0
    for f in picks:
        sheet.paste(f, (0, y))
        y += f.height
    pal = sheet.quantize(colors=128, method=Image.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False)


def render_single(env: BlockWorld, r: dict, path: Path, cell: int = 30, gap: int = 14):
    T = max(r[p]["steps"] for p in POLICIES)
    frames = [tile_frame(env, r, t, cell, gap, label_px=16) for t in range(T + 1)]
    banner = io_banner(frames[0].width, f"start {r['start']} and goal {r['goal']} (amber S, G); BFS optimum {r['bfs']} steps",
                       "each policy's own trajectory (green), graded against BFS", size=18, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


def render_gallery(env: BlockWorld, kept: list[dict], path: Path, cell: int = 26, gap: int = 12, pad: int = 14):
    T = max(r[p]["steps"] for r in kept for p in POLICIES)
    probe = tile_frame(env, kept[0], 0, cell, gap)
    tw, th = probe.size
    W, H = tw + 2 * pad, len(kept) * th + (len(kept) + 1) * pad
    frames = []
    for t in range(T + 1):
        sheet = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(kept):
            y = pad + i * (th + pad)
            sheet.paste(tile_frame(env, r, t, cell, gap), (pad, y))
            if i:
                d.line([(pad, y - pad // 2), (W - pad, y - pad // 2)], fill=(40, 45, 54))
        frames.append(sheet)
    banner = io_banner(W, "start S and goal G on the fixed BlockWorld maze, farther apart down the page",
                       "the four released policies step in sync; each is graded against the BFS optimum",
                       size=18, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


# --------------------------------------------------------------------------- #
def play_all(env: BlockWorld, seed: int, cache: Path, use_cache: bool) -> list[dict]:
    """Every candidate pair under every policy; cached as JSON so re-rendering skips the rollouts."""
    if use_cache and cache.exists():
        rows = json.loads(cache.read_text())
        for r in rows:
            r["start"], r["goal"] = tuple(r["start"]), tuple(r["goal"])
            for p in POLICIES:
                r[p]["positions"] = [tuple(x) for x in r[p]["positions"]]
        return rows
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    policies = build_policies(env, dev, seed)
    results = []
    for s, g, bfs in candidate_pairs(env, seed):
        r = dict(start=s, goal=g, bfs=bfs)
        for p in POLICIES:
            r[p] = run_episode(policies[p], env, s, g, bfs)
        results.append(r)
        print(f"{s} -> {g}  bfs {bfs:2d}  " + "  ".join(
            f"{p}:{'ok' if r[p]['success'] else 'FAIL'} {r[p]['steps']:2d}" for p in POLICIES))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(results))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cached", action="store_true", help="reuse the episode outcomes from the last run (render only)")
    ap.add_argument("--seed", type=int, default=2024, help="seed for the candidate pairs and the samplers (default: 2024)")
    args = ap.parse_args()
    set_threads()
    seed = args.seed
    env = BlockWorld(seed=seed)
    results = play_all(env, seed, data_dir("decision") / "showcase" / f"episodes_seed{seed}.json", args.cached)

    OUT.mkdir(parents=True, exist_ok=True)
    kept, why = select(results)
    lines = ["# Module 8 showcase: what was kept and why", "",
             f"{len(results)} held-out (start, goal) pairs ({PER_BUCKET} per BFS-distance bucket "
             f"{', '.join(f'{lo}-{hi}' for lo, hi in BUCKETS)}), each played by the four released policies with the "
             f"evaluation budget max(4, 2 x BFS). The Decision Transformer is asked for the optimal return "
             f"(`--target-return bfs`) so all four are graded on the same question: does it reach the goal, and "
             f"in how many steps more than BFS? Flow policy: chunk 4, 16 Euler steps, closed loop. CEM: fallback "
             f"world model, horizon 10, 512 samples, 64 elites, 8 iterations, replan every step.", "",
             "| file | start -> goal | BFS | BC | DT | flow | CEM | why kept |", "|---|---|---|---|---|---|---|---|"]

    def cellf(ep):
        return (f"\u2713 {ep['steps']}" + (f" (+{ep['excess']})" if ep["excess"] else "")) if ep["success"] \
            else f"\u2717 {ep['steps']} (budget)"

    for k, (r, w) in enumerate(zip(kept, why)):
        name = f"showcase_{k}.gif"
        render_single(env, r, OUT / name)
        lines.append(f"| {name} | {r['start']} -> {r['goal']} | {r['bfs']} | " +
                     " | ".join(cellf(r[p]) for p in POLICIES) + f" | {w} |")
        print(lines[-1])
    render_gallery(env, kept, OUT / "showcase_gallery.gif")

    lines += ["", "Selection rules (fixed before looking at the outcomes): per distance bucket, the all-succeed pair "
                  "with the fewest extra steps, or, when no pair in the bucket is solved by all four, its most "
                  "successful pair labelled as a failure; then the all-succeed pair with the largest single detour; "
                  "then the shortest pair on which a learned policy (BC, DT or flow) fails while at least two "
                  "policies succeed. Steps are counted exactly by the simulator; '+k' is steps above the BFS "
                  "optimum; a failed episode shows the step budget it used up.", "",
              "## Over all candidates", "",
              "| BFS bucket | pairs | " + " | ".join(f"{TITLES[p]} success, mean extra steps" for p in POLICIES) + " |",
              "|---|---|" + "---|" * len(POLICIES)]
    for b, (lo, hi) in enumerate(BUCKETS):
        rs = [r for r in results if bucket_of(r["bfs"]) == b]
        cells = []
        for p in POLICIES:
            ok = [r[p] for r in rs if r[p]["success"]]
            mean_x = float(np.mean([e["excess"] for e in ok])) if ok else float("nan")
            cells.append(f"{len(ok)}/{len(rs)}, {mean_x:+.2f}" if ok else f"0/{len(rs)}, -")
        lines.append(f"| {lo}-{hi} | {len(rs)} | " + " | ".join(cells) + " |")
    cells = []
    for p in POLICIES:
        ok = [r[p] for r in results if r[p]["success"]]
        cells.append(f"{len(ok)}/{len(results)}, {float(np.mean([e['excess'] for e in ok])):+.2f}")
    lines.append(f"| all | {len(results)} | " + " | ".join(cells) + " |")
    n_all = sum(all(r[p]["success"] for p in POLICIES) for r in results)
    n_three = sum(all(r[p]["success"] for p in ("bc", "dt", "flow")) for r in results)
    lines += ["", f"Pairs where all four policies succeed: {n_all}/{len(results)}; where BC, DT and flow all succeed: "
                  f"{n_three}/{len(results)}. Mean extra steps are over successful episodes only.", "",
              "## Worst candidates (not kept)", "",
              "Ranked by number of failing policies, then by total extra steps:", ""]
    worst = sorted([r for r in results if r not in kept],
                   key=lambda r: (-sum(not r[p]["success"] for p in POLICIES),
                                  -sum(r[p]["excess"] or 0 for p in POLICIES)))[:6]
    for r in worst:
        lines.append(f"- {r['start']} -> {r['goal']} (BFS {r['bfs']}): " +
                     ", ".join(f"{TITLES[p]} {cellf(r[p])}" for p in POLICIES))
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-20:]))
    print("gallery:", OUT / "showcase_gallery.gif", os.path.getsize(OUT / "showcase_gallery.gif") // 1024, "KB")


if __name__ == "__main__":
    main()
