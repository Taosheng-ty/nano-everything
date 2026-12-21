"""Pick informative Module 15 episodes and render them as a labelled two-model gallery.

Runs the two released VLA checkpoints (OpenVLA-style action tokens, π0-style flow expert) and the
baselines on held-out scenes of the four evaluation sets (plain, paraphrase, ambiguous,
ambiguous_paraphrase; 32 scenes each = 128 candidates), grades every episode with the objective
check *instructed square reached with steps ≤ BFS + 2*, keeps four scenes by fixed rules (eight
episodes: both models on each), and writes:

  modules/15_vla/results/showcase_<k>.gif      one scene: instruction above, the two models side by side
  modules/15_vla/results/showcase_gallery.gif  the four kept scenes stacked, stepping in sync (README)
  modules/15_vla/results/showcase.md           what was kept and why, pass rates per set, worst cases

    python modules/15_vla/make_showcase.py            # CPU is fine (about 2 minutes); --cached re-renders only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import nano_everything.vla.reference as R  # noqa: E402
from nano_everything.core.blockworld import ACTION_NAMES, BlockWorld  # noqa: E402
from nano_everything.core.media_labels import BG, DIM, FG, INPUT_COLOR, OUTPUT_COLOR, font, io_banner, with_banner  # noqa: E402
from nano_everything.core.paths import ckpt_path, data_dir, require_ckpt, require_file, set_threads  # noqa: E402

OUT = ROOT / "modules" / "15_vla" / "results"
MODELS = ("openvla", "pi0")
TITLES = {"openvla": "OpenVLA: action tokens", "pi0": "\u03c00: flow expert"}
SETS = ("plain", "paraphrase", "ambiguous", "ambiguous_paraphrase")
SET_TITLES = {"plain": "plain scene, training template", "paraphrase": "plain scene, held-out paraphrase",
              "ambiguous": "two squares, training template", "ambiguous_paraphrase": "two squares, held-out paraphrase"}
PER_SET = 32
ARROWS = {0: "\u00b7", 1: "\u2191", 2: "\u2193", 3: "\u2190", 4: "\u2192"}   # stay up down left right
FAIL_COLOR = (255, 99, 99)
STEP_MS, HOLD_MS = 420, 2200


# --------------------------------------------------------------------------- #
# episodes
# --------------------------------------------------------------------------- #
def load_scenes(path: Path) -> tuple[dict[str, list[R.Scene]], int]:
    d = torch.load(require_file(path, "the VLA dataset", "python -m nano_everything.vla.train prepare"),
                   map_location="cpu", weights_only=False)
    return {k: [R.Scene.from_dict(x) for x in v[:PER_SET]] for k, v in d["eval"].items() if k in SETS}, d["meta"]["seed"]


def play_all(env: BlockWorld, scenes: dict[str, list[R.Scene]], dev: str, cache: Path, use_cache: bool) -> dict:
    """Every candidate under every policy; cached as JSON so re-rendering skips the rollouts."""
    if use_cache and cache.exists():
        return json.loads(cache.read_text())
    tok = R.load_tokenizer()
    policies = {"random": R.RandomPolicy(0), "BFS oracle": R.BFSPolicy(env)}
    bc = ckpt_path("decision", "bc.pt")
    if bc.exists():
        policies["Module 8 state BC"] = R.StateBCPolicy(env, dev, str(bc))
    vo = ckpt_path("vla", "vision_only.pt")
    if vo.exists():
        policies["vision-only (no instruction)"] = R.VLAPolicy(R.load_vla(str(vo), dev), tok, dev, execute=1)
    for m in MODELS:
        policies[m] = R.VLAPolicy(R.load_vla(str(require_ckpt("vla", f"{m}.pt")), dev), tok, dev, execute=1, seed=0)
    results = {}
    for name, scs in scenes.items():
        rows = [{"scene": s.to_dict(), "bfs": len(env.shortest_path(s.start, s.target_cell))} for s in scs]
        for pname, pol in policies.items():
            dets = R.run_episodes(pol, env, scs)
            for r, d in zip(rows, dets):
                r[pname] = {k: v for k, v in d.items() if k != "positions"} | {"positions": [list(p) for p in d["positions"]]}
            s = R.summarize(dets)
            print(f"{name:22s} {pname:28s} success {s['success']:.2f} strict {s['strict']:.2f} wrong {s['wrong_goal']:.2f}")
        results[name] = rows
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(results))
    return results


def both_pass(r: dict) -> bool:
    return all(r[m]["strict"] for m in MODELS)


def nearer_distractor(env: BlockWorld, r: dict) -> bool:
    s = R.Scene.from_dict(r["scene"])
    return bool(s.distractor_cells) and len(env.shortest_path(s.start, s.distractor_cells[0])) < r["bfs"]


def select(env: BlockWorld, results: dict) -> tuple[list[tuple[str, dict]], list[str]]:
    """Fixed rules, the data decides. plain / paraphrase: the scene both models solve with the longest
    BFS path (ties: fewer extra steps). ambiguous: the same, restricted to scenes whose distractor is
    *nearer* to the start than the instructed square (a 'go to the nearest square' policy would fail).
    ambiguous_paraphrase: the shortest scene on which exactly one model fails, if any (a failure to
    look at); else as for ambiguous. Each rule falls back to the plain both-pass rule, then to the
    scene with the most passes."""
    kept, why = [], []

    def extra(r):
        return sum((r[m]["steps"] - r["bfs"]) for m in MODELS)

    def longest(rows):
        return max(rows, key=lambda r: (r["bfs"], -extra(r)))

    for name in SETS:
        rows = results[name]
        ok = [r for r in rows if both_pass(r)]
        if name == "ambiguous_paraphrase":
            one = [r for r in rows if sum(r[m]["strict"] for m in MODELS) == 1]
            if one:
                r = min(one, key=lambda r: (r["bfs"], extra(r)))
                bad = next(m for m in MODELS if not r[m]["strict"])
                kept.append((name, r))
                why.append(f"shortest scene on which exactly one model fails: {bad} "
                           f"({'wrong square' if r[bad]['wrong_goal'] else 'not reached within BFS + 2'})")
                continue
        if name.startswith("ambiguous"):
            near = [r for r in ok if nearer_distractor(env, r)]
            if near:
                r = longest(near)
                kept.append((name, r))
                why.append("both pass; the longest path among scenes whose other square is nearer than the instructed one")
                continue
        if ok:
            kept.append((name, longest(ok)))
            why.append("both pass; the longest BFS path in the set")
        else:
            kept.append((name, max(rows, key=lambda r: (sum(r[m]["strict"] for m in MODELS), -r["bfs"]))))
            why.append("no scene passed for both; the most successful one")
    return kept, why


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def obs_tile(env: BlockWorld, scene: R.Scene, ep: dict, t: int, cell: int) -> Image.Image:
    """The frame the policy saw at step ``t`` (held at the end), with the path so far in green."""
    t = min(t, ep["steps"])
    pos = tuple(ep["positions"][t])
    im = Image.fromarray(R.render_scene(env, pos, scene.objects).transpose(1, 2, 0))
    im = im.resize((env.size * cell, env.size * cell), Image.NEAREST)
    d = ImageDraw.Draw(im)
    ctr = [((c + 0.5) * cell, (r + 0.5) * cell) for r, c in ep["positions"][:t + 1]]
    if len(ctr) > 1:
        d.line(ctr, fill=OUTPUT_COLOR, width=max(2, cell // 7), joint="curve")
    for x, y in ctr[:-1]:
        rad = max(2, cell // 9)
        d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=OUTPUT_COLOR)
    return im


def status(ep: dict, bfs: int, t: int) -> tuple[str, tuple, str]:
    """(chunk line, colour, status line) under a tile at animation step ``t``."""
    if t < ep["steps"]:
        chunk = ep["chunks"][t] if t < len(ep["chunks"]) else []
        return "chunk: " + " ".join(ARROWS[a] for a in chunk), OUTPUT_COLOR, f"step {t}, executing '{ACTION_NAMES[ep['actions'][t]]}'"
    if ep["strict"]:
        extra = ep["steps"] - bfs
        return f"\u2713 reached in {ep['steps']} steps", OUTPUT_COLOR, f"BFS optimum {bfs}" + (f" (+{extra})" if extra else "")
    if ep["wrong_goal"]:
        return f"\u2717 wrong square, {ep['steps']} steps", FAIL_COLOR, f"BFS optimum {bfs}"
    if ep["success"]:
        return f"\u2717 slow: {ep['steps']} steps", FAIL_COLOR, f"BFS optimum {bfs}; needs \u2264 {bfs + 2}"
    return f"\u2717 not reached ({ep['steps']} steps)", FAIL_COLOR, f"BFS optimum {bfs}, budget {ep['budget']}"


def row_frame(env: BlockWorld, name: str, r: dict, t: int, cell: int, gap: int, px: int = 15) -> Image.Image:
    scene = R.Scene.from_dict(r["scene"])
    f_lab, f_small = font(px, bold=True), font(px - 1)
    g = env.size * cell
    head_h, title_h, foot_h = 2 * px + 22, px + 10, 2 * (px + 6) + 8
    W = 2 * g + gap
    im = Image.new("RGB", (W, head_h + title_h + g + foot_h), BG)
    d = ImageDraw.Draw(im)
    pill = "INPUT"
    fw = d.textlength(pill, font=f_lab) + 18
    d.rounded_rectangle([0, 4, fw, 4 + px + 8], radius=(px + 8) // 2, fill=INPUT_COLOR)
    d.text((fw / 2, 4 + (px + 8) / 2), pill, fill=(12, 14, 18), font=f_lab, anchor="mm")
    quoted = f"\u201c{scene.instruction}\u201d"
    size = px + 1                                   # shrink long instructions to fit the cell, never below 14 px
    while size > 14 and d.textlength(quoted, font=font(size, bold=True)) > W - fw - 14:
        size -= 1
    d.text((fw + 10, 5 + (px + 1 - size) // 2), quoted, fill=FG, font=font(size, bold=True))
    sub = f"{SET_TITLES[name]}; BFS optimum {r['bfs']}"
    d.text((fw + 10, px + 14), sub, fill=DIM, font=f_small)
    for i, m in enumerate(MODELS):
        ep = r[m]
        x0 = i * (g + gap)
        d.text((x0 + g // 2, head_h + title_h // 2), TITLES[m], fill=FG, font=f_lab, anchor="mm")
        im.paste(obs_tile(env, scene, ep, t, cell), (x0, head_h + title_h))
        chunk, col, line2 = status(ep, r["bfs"], t)
        y = head_h + title_h + g + 4
        d.text((x0 + 4, y), chunk, fill=col, font=f_lab)
        d.text((x0 + 4, y + px + 6), line2, fill=col if t >= ep["steps"] else DIM, font=f_small)
    return im


def save_gif(path: Path, frames: list[Image.Image], step_ms: int = STEP_MS, hold_ms: int = HOLD_MS):
    durs = [step_ms] * len(frames)
    durs[0] = max(step_ms, 900)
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


def render_single(env, name, r, path: Path, cell=34, gap=16):
    T = max(r[m]["steps"] for m in MODELS)
    frames = [row_frame(env, name, r, t, cell, gap, px=16) for t in range(T + 1)]
    banner = io_banner(frames[0].width, "the instruction and the frame the policy sees (one square, or two)",
                       "each model's decoded chunk, the executed action, and the verdict against BFS", size=17, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


def render_gallery(env, kept, path: Path, cell=29, gap=12, pad=12, cols=2):
    """The four kept scenes in a ``cols``-wide grid of scene cells (each cell: INPUT line + the two
    model tiles side by side), stepping in sync; the header banner spans the full width."""
    T = max(r[m]["steps"] for _, r in kept for m in MODELS)
    probe = row_frame(env, kept[0][0], kept[0][1], 0, cell, gap)
    tw, th = probe.size
    rows = (len(kept) + cols - 1) // cols
    W, H = cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad
    frames = []
    for t in range(T + 1):
        sheet = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(sheet)
        for i, (name, r) in enumerate(kept):
            ci, ri = i % cols, i // cols
            x, y = pad + ci * (tw + pad), pad + ri * (th + pad)
            sheet.paste(row_frame(env, name, r, t, cell, gap), (x, y))
            if ri:
                d.line([(x, y - pad // 2), (x + tw, y - pad // 2)], fill=(40, 45, 54))
            if ci:
                d.line([(x - pad // 2, y), (x - pad // 2, y + th)], fill=(40, 45, 54))
        frames.append(sheet)
    banner = io_banner(W, "an instruction and the rendered grid (the red agent, one or two coloured squares)",
                       "actions from the two VLA heads, stepping in sync; graded against BFS in the exact simulator",
                       size=17, quote=False)
    save_gif(path, [with_banner(f, banner) for f in frames])


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cached", action="store_true", help="reuse the episode outcomes from the last run (render only)")
    ap.add_argument("--data", default=str(data_dir("vla") / "dataset.pt"))
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    set_threads()
    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    scenes, seed = load_scenes(Path(args.data))
    env = BlockWorld(seed=seed)
    results = play_all(env, scenes, dev, data_dir("vla") / "showcase" / "episodes.json", args.cached)
    policies = [k for k in results[SETS[0]][0] if k not in ("scene", "bfs")]
    OUT.mkdir(parents=True, exist_ok=True)
    kept, why = select(env, results)

    def cellf(ep):
        if ep["strict"]:
            x = ep["steps"] - ep["opt"]
            return f"\u2713 {ep['steps']}" + (f" (+{x})" if x else "")
        if ep["wrong_goal"]:
            return f"\u2717 wrong square ({ep['steps']})"
        return f"\u2717 {ep['steps']}" + (" (slow)" if ep["success"] else " (budget)")

    n_cand = sum(len(v) for v in results.values())
    lines = ["# Module 15 showcase: what was kept and why", "",
             f"{n_cand} held-out scenes ({PER_SET} per evaluation set: plain, paraphrase, ambiguous, "
             f"ambiguous_paraphrase; all on held-out (start, target) layouts, the paraphrase sets with templates never "
             f"seen in training), each played closed-loop by the two released checkpoints and the baselines with the "
             f"evaluation budget max(4, 2 x BFS). Objective check: the *instructed* square is reached with steps "
             f"\u2264 BFS + 2. Both VLAs decode a chunk of 4 actions and execute one before re-observing (receding "
             f"horizon); \u03c00 uses 10 Euler steps.", "",
             "| file | set | instruction | start / squares | BFS | " + " | ".join(MODELS) + " | why kept |",
             "|---|---|---|---|---|" + "---|" * len(MODELS) + "---|"]
    for k, ((name, r), w) in enumerate(zip(kept, why)):
        s = R.Scene.from_dict(r["scene"])
        fn = f"showcase_{k}.gif"
        render_single(env, name, r, OUT / fn)
        squares = ", ".join(f"{R.COLOUR_NAMES[c]} {cell}" for c, cell in s.objects)
        lines.append(f"| {fn} | {name} | \u201c{s.instruction}\u201d | {s.start} / {squares} | {r['bfs']} | " +
                     " | ".join(cellf(r[m]) for m in MODELS) + f" | {w} |")
        print(lines[-1])
    render_gallery(env, kept, OUT / "showcase_gallery.gif")

    lines += ["", "Selection rules (fixed before looking at the outcomes): plain and paraphrase, the scene both models "
                  "pass with the longest BFS path; ambiguous, the same among scenes whose *other* square is nearer to the "
                  "start than the instructed one; ambiguous_paraphrase, the shortest scene on which exactly one model "
                  "fails if there is one, else as for ambiguous. '+k' is steps above the BFS optimum; 'wrong square' "
                  "means the episode ended on the distractor; 'slow' means the square was reached but after more than "
                  "BFS + 2 steps; 'budget' means it was not reached.", "",
              "## Pass rates over all candidates (instructed square reached, steps \u2264 BFS + 2)", "",
              "| policy | " + " | ".join(SETS) + " | all |", "|---|" + "---|" * (len(SETS) + 1)]
    for p in policies:
        cells, tot_ok, tot = [], 0, 0
        for name in SETS:
            rows = results[name]
            ok = sum(r[p]["strict"] for r in rows)
            wrong = sum(r[p]["wrong_goal"] for r in rows)
            cells.append(f"{ok}/{len(rows)}" + (f" ({wrong} wrong square)" if wrong else ""))
            tot_ok += ok
            tot += len(rows)
        lines.append(f"| {p} | " + " | ".join(cells) + f" | {tot_ok}/{tot} |")
    lines += ["", "## Worst candidates (not kept)", "",
              "Scenes where a VLA failed the check, ranked by the number of failing models then by extra steps:", ""]
    worst = []
    for name in SETS:
        for r in results[name]:
            if r in [k[1] for k in kept]:
                continue
            nf = sum(not r[m]["strict"] for m in MODELS)
            if nf:
                worst.append((nf, sum(r[m]["steps"] - r["bfs"] for m in MODELS), name, r))
    worst.sort(key=lambda x: (-x[0], -x[1]))
    for nf, _, name, r in worst[:8]:
        s = R.Scene.from_dict(r["scene"])
        lines.append(f"- {name}: \u201c{s.instruction}\u201d, start {s.start}, squares " +
                     ", ".join(f"{R.COLOUR_NAMES[c]} {cell}" for c, cell in s.objects) + f" (BFS {r['bfs']}): " +
                     ", ".join(f"{m} {cellf(r[m])}" for m in MODELS))
    if not worst:
        n_fail = sum(not r[m]["strict"] for rows in results.values() for r in rows for m in MODELS)
        lines.append("- none: both models passed every candidate" if n_fail == 0 else
                     f"- none besides the {n_fail} failure(s) already shown in the kept episodes above")
    (OUT / "showcase.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-25:]))
    print("gallery:", OUT / "showcase_gallery.gif", os.path.getsize(OUT / "showcase_gallery.gif") // 1024, "KB")


if __name__ == "__main__":
    main()
