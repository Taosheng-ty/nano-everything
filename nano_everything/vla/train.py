#!/usr/bin/env python
"""Prepare, train, evaluate and play the Module 15 vision-language-action models (modules/15_vla/README.md).

Sub-commands (every path defaults to the data root of nano_everything/core/paths.py, i.e. $NANO_DATA/vla/...):
  prepare   scenes + BFS expert chunks + tokenized instructions → data/vla/dataset.pt (seconds; no frames stored)
  train     --model openvla | pi0 (+ --history 2, --parallel, --no-text, --vit-init none, --chunk K)
  eval      closed-loop table over the held-out scene sets for one or more checkpoints and the baselines
  play      one scene, one instruction, on CPU: prints the decoded chunks and the verdict, writes a GIF

  python -m nano_everything.vla.train prepare
  python -m nano_everything.vla.train train --model openvla --out openvla        # ~20 min alone on one H200
  python -m nano_everything.vla.train train --model pi0 --out pi0
  python -m nano_everything.vla.train eval --ckpt openvla=data/vla/ckpt/openvla.pt --ckpt pi0=data/vla/ckpt/pi0.pt --baselines
  python -m nano_everything.vla.train play --model pi0 --instruction "go to the green square" --layout 3 --ambiguous

The implementation under test is chosen with ``--impl reference|skeleton`` (default reference).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nano_everything.core.blockworld import ACTION_NAMES, BlockWorld, ascii_map  # noqa: E402
from nano_everything.core.paths import ckpt_path, data_dir, require_ckpt, require_file, run_dir, set_threads  # noqa: E402

DEFAULT_DATA = data_dir("vla") / "dataset.pt"
EVAL_SETS = ("plain", "paraphrase", "ambiguous", "ambiguous_paraphrase")
PREP_HINT = "python -m nano_everything.vla.train prepare   (see the Training section of modules/15_vla/README.md)"
MODEL_CKPT = {"openvla": "openvla.pt", "pi0": "pi0.pt"}
R_KINDS = ("colour", "coord", "region")


def _impl(name: str):
    return importlib.import_module(f"nano_everything.vla.{name}")


# --------------------------------------------------------------------------- #
# prepare
# --------------------------------------------------------------------------- #


def cmd_prepare(args):
    R = _impl(args.impl)
    env = BlockWorld(seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    heldout = R.heldout_pairs(env, num=args.heldout_pairs, seed=1234)
    rng = np.random.default_rng(args.seed)
    # scene i: two squares with probability --two-frac (the language-dependent ones), kinds cycling
    two = rng.random(args.episodes) < args.two_frac
    kinds = tuple(args.kinds)
    train_scenes = [R.sample_scene(env, rng, 2 if two[i] else 1, kinds[i % len(kinds)], R.TRAIN_TEMPLATES, heldout, False)
                    for i in range(args.episodes)]
    tok = R.load_tokenizer()
    data = R.build_dataset(env, train_scenes, tok, chunk=args.max_chunk)
    evals = {
        "plain": R.make_scene_set(env, args.eval_n, 101, 1, R.TRAIN_TEMPLATES, heldout, True),
        "paraphrase": R.make_scene_set(env, args.eval_n, 102, 1, R.HELDOUT_TEMPLATES, heldout, True),
        "ambiguous": R.make_scene_set(env, args.eval_n, 103, 2, R.TRAIN_TEMPLATES, heldout, True),
        "ambiguous_paraphrase": R.make_scene_set(env, args.eval_n, 104, 2, R.HELDOUT_TEMPLATES, heldout, True),
    }
    n_two = sum(len(s.objects) == 2 for s in train_scenes)
    meta = {"episodes": args.episodes, "rows": int(data["pos"].shape[0]), "two_object_episodes": n_two, "two_frac": args.two_frac,
            "instr_max_len": int(data["instr"].shape[1]), "max_chunk": args.max_chunk, "eval_n": args.eval_n,
            "heldout_pairs": args.heldout_pairs, "seed": args.seed,
            "mean_bfs": float(np.mean([len(env.shortest_path(s.start, s.target_cell)) for s in train_scenes[:2000]]))}
    torch.save({"train": data, "eval": {k: [s.to_dict() for s in v] for k, v in evals.items()},
                "heldout": sorted(heldout), "meta": meta}, out)
    print(json.dumps(meta, indent=1))
    print(f"wrote {out} in {time.time() - t0:.1f}s; examples: " +
          " | ".join(s.instruction for s in train_scenes[:4]))


def load_dataset(path: str | Path, R):
    d = torch.load(require_file(path, "the VLA dataset", PREP_HINT), map_location="cpu", weights_only=False)
    evals = {k: [R.Scene.from_dict(x) for x in v] for k, v in d["eval"].items()}
    return d["train"], evals, d["meta"]


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #


def cmd_train(args):
    R = _impl(args.impl)
    if not torch.cuda.is_available():
        raise SystemExit("train needs a GPU (bf16 autocast, batch 256)")
    dev = "cuda"
    data, evals, meta = load_dataset(args.data, R)
    out = Path(args.out) if "/" in args.out else run_dir("vla", args.out)
    out.mkdir(parents=True, exist_ok=True)
    lm_ckpt = require_ckpt("base", "tinystories.pt", args.lm_ckpt) if args.lm_init == "base" else None
    vlm_ckpt = require_ckpt("vlm", "final.pt", args.vlm_ckpt) if "module2" in (args.vit_init, args.lm_init) else None
    head = "tokens" if args.model == "openvla" else "flow"
    model = R.build_vla(head, chunk=args.chunk, history=args.history, decode="parallel" if args.parallel else "ar",
                        use_text=not args.no_text, lm_ckpt=str(lm_ckpt) if lm_ckpt else None,
                        vlm_ckpt=str(vlm_ckpt) if vlm_ckpt else None, device=dev, lm_from_vlm=args.lm_init == "module2",
                        readout=head == "flow" and not args.no_readout,
                        readout_embed=head == "flow" and not args.no_readout and args.readout_embed)
    if args.vit_init == "none" and args.lm_init == "module2":
        raise SystemExit("--vit-init none with --lm-init module2 is not a supported combination")
    if args.init_from:                       # π0.5's recipe: the backbone from a trained discrete-token VLA
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        backbone = {k: v for k, v in ck["state"].items() if k.startswith("vlm.")}
        missing, unexpected = model.load_state_dict(backbone, strict=False)
        assert not unexpected and all(not k.startswith("vlm.") for k in missing), (missing, unexpected)
        print(f"backbone (ViT, merger, LM) initialised from {args.init_from} (step {ck.get('step', '?')})", flush=True)
    env = BlockWorld(seed=meta["seed"])
    n_params = {k: sum(p.numel() for p in m.parameters()) for k, m in
                (("lm", model.vlm.lm), ("vit", model.vlm.vit), ("merger", model.vlm.merger))}
    if model.expert is not None:
        n_params["expert"] = sum(p.numel() for p in model.expert.parameters())
    cfg = {k: v for k, v in vars(args).items() if k != "fn"} | {"params": n_params, "rows": meta["rows"]}
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    print(f"{args.model}: {n_params}; {meta['rows']} training rows; {out}", flush=True)
    log_f = open(out / "log.csv", "a")
    log_f.write("step,loss,sec\n")
    t0 = time.time()

    def log(msg):
        print(f"{msg}  {time.time() - t0:6.0f}s", flush=True)
        step, loss = msg.split()[1], msg.split()[3]
        log_f.write(f"{step},{loss},{time.time() - t0:.0f}\n")
        log_f.flush()

    def save(step):
        R.save_vla(model, str(out / (f"ckpt_{step:06d}.pt" if args.keep_ckpts else "ckpt.pt")), step, {"args": cfg})

    R.train_vla(model, data, env, args.steps, dev, batch_size=args.batch, lr=args.lr, lr_lm=args.lr_lm,
                warmup=args.warmup, seed=args.seed, log=log, log_every=args.log_every, save_fn=save,
                save_every=args.save_every)
    train_min = (time.time() - t0) / 60
    R.save_vla(model, str(out / "final.pt"), args.steps, {"args": cfg, "train_minutes": train_min})
    print(f"saved {out / 'final.pt'} after {train_min:.1f} min", flush=True)
    tok = R.load_tokenizer()
    res = {}
    for name, scenes in evals.items():
        pol = R.VLAPolicy(model, tok, dev, execute=1, flow_steps=args.flow_steps, seed=0)
        res[name] = R.summarize(R.run_episodes(pol, env, scenes))
        print(f"  {name:22s} success {res[name]['success']:.3f}  strict {res[name]['strict']:.3f}  "
              f"wrong goal {res[name]['wrong_goal']:.3f}  len {res[name]['length_ratio']:.2f}", flush=True)
    json.dump({"train_minutes": train_min, "eval": res}, open(out / "eval.json", "w"), indent=1)


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #


def _by_kind(details, scenes, R):
    out = {}
    for k in R.KINDS:
        sub = [d for d, s in zip(details, scenes) if s.kind == k]
        if sub:
            out[k] = R.summarize(sub)
    return out


def cmd_eval(args):
    R = _impl(args.impl)
    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    set_threads()
    data, evals, meta = load_dataset(args.data, R)
    env = BlockWorld(seed=meta["seed"])
    tok = R.load_tokenizer()
    sets = args.sets or list(evals)
    rows: list[tuple[str, dict]] = []   # (label, {set: summary})

    def run(label, policy):
        res, kinds = {}, {}
        for name in sets:
            det = R.run_episodes(policy, env, evals[name])
            res[name] = R.summarize(det)
            kinds[name] = _by_kind(det, evals[name], R)
        rows.append((label, {"sets": res, "kinds": kinds}))
        print(f"{label:28s} " + "  ".join(f"{n}: {res[n]['success']:.2f}/{res[n]['strict']:.2f}" for n in sets), flush=True)

    if args.baselines:
        run("random", R.RandomPolicy(0))
        run("BFS oracle", R.BFSPolicy(env))
        bc = ckpt_path("decision", "bc.pt")
        if bc.exists():
            run("Module 8 state BC", R.StateBCPolicy(env, dev, str(bc)))
        else:
            print(f"(skipping Module 8 BC: {bc} not found)")
    for spec in args.ckpt:
        label, path = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        model = R.load_vla(path, dev)
        for ex in args.execute:
            e = model.chunk if ex == "chunk" else int(ex)
            tag = f"{label}" + (f" (execute {e})" if len(args.execute) > 1 else "")
            run(tag, R.VLAPolicy(model, tok, dev, execute=e, flow_steps=args.flow_steps, seed=0))
    out = {"sets": sets, "n": meta["eval_n"], "rows": [{"label": lab, **r} for lab, r in rows]}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)
    print("\n" + results_markdown(out, R))
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(results_markdown(out, R))


def results_markdown(out: dict, R) -> str:
    sets = out["sets"]
    lines = ["| policy | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    for r in out["rows"]:
        cells = []
        for n in sets:
            s = r["sets"][n]
            cells.append(f"{s['success']:.2f} / {s['strict']:.2f} / {s['wrong_goal']:.2f} / {s['length_ratio']:.2f}")
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    lines += ["", f"Each cell: success within max(4, 2 x BFS) / success with steps <= BFS + 2 / ended on the wrong "
                  f"square / steps ÷ BFS over successes; {out['n']} scenes per set.", "",
              "Ambiguous scenes by instruction kind (success / strict):", "",
              "| policy | " + " | ".join(f"{n}: {k}" for n in sets if n.startswith("ambiguous") for k in R.KINDS) + " |",
              "|---|" + "---|" * (3 * sum(n.startswith("ambiguous") for n in sets))]
    for r in out["rows"]:
        cells = [f"{r['kinds'][n][k]['success']:.2f} / {r['kinds'][n][k]['strict']:.2f}"
                 for n in sets if n.startswith("ambiguous") for k in R.KINDS if k in r["kinds"][n]]
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# curve: success by instruction kind over the numbered checkpoints of a run
# --------------------------------------------------------------------------- #


def cmd_curve(args):
    R = _impl(args.impl)
    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    set_threads()
    data, evals, meta = load_dataset(args.data, R)
    env = BlockWorld(seed=meta["seed"])
    tok = R.load_tokenizer()
    scenes = evals[args.set]
    curves = json.load(open(args.replot)) if args.replot else {}
    for spec in ([] if args.replot else args.run):
        label, run = spec.split("=", 1) if "=" in spec else (Path(spec).name, spec)
        run, offset = (run.split("@") + ["0"])[:2]          # RUN@OFFSET plots a post-training run after its parent
        offset = int(offset)
        run = Path(run) if "/" in run else run_dir("vla", run)
        ckpts = sorted(run.glob("ckpt_*.pt")) + ([run / "final.pt"] if (run / "final.pt").exists() else [])
        rows = []
        for ck in ckpts:
            model = R.load_vla(str(ck), dev)
            det = R.run_episodes(R.VLAPolicy(model, tok, dev, execute=1, flow_steps=args.flow_steps), env, scenes)
            by = {k: R.summarize([d for d, s in zip(det, scenes) if s.kind == k])["success"] for k in R.KINDS}
            rows.append({"step": model.train_step + offset, **by, "all": R.summarize(det)["success"]})
            print(f"{label} step {model.train_step:6d}  " + "  ".join(f"{k} {v:.2f}" for k, v in by.items()), flush=True)
        losses = []
        if (run / "log.csv").exists():
            for line in (run / "log.csv").read_text().splitlines()[1:]:
                st, lo, *_ = line.split(",")
                if st.isdigit():
                    losses.append((int(st) + offset, float(lo)))
        curves[label] = {"eval": rows, "loss": losses}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(curves, open(args.out, "w"), indent=1)
    if args.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        styles = {"colour": "-", "coord": "--", "region": ":"}
        for i, (label, c) in enumerate(curves.items()):
            col = f"C{i}"
            for k in R.KINDS:
                axes[0].plot([r["step"] for r in c["eval"]], [r[k] for r in c["eval"]], styles[k], color=col,
                             marker="o" if k == "colour" else None, ms=3, lw=1.8 if k == "colour" else 1.0,
                             label=f"{label}" if k == "colour" else None)
            if c["loss"]:
                axes[1].semilogy([s for s, _ in c["loss"]], [lo for _, lo in c["loss"]], color=col, label=label)
        axes[0].axhline(0.5, color="grey", lw=0.8, ls="-.", label="chance (two squares)")
        axes[0].plot([], [], "k--", lw=1.0, label="coord (dashed) / region (dotted) instructions")
        axes[0].set(xlabel="training step", ylabel=f"success on {args.set} scenes", ylim=(0, 1.02),
                    title="two-square scenes: success by instruction kind (solid = colour)")
        axes[0].legend(fontsize=7, loc="lower right")
        axes[1].set(xlabel="training step", ylabel="training loss", title="training loss")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.fig, dpi=130)
        print("figure:", args.fig)


# --------------------------------------------------------------------------- #
# play
# --------------------------------------------------------------------------- #


def scene_for_play(R, env, args):
    """A scene from ``--layout``; if ``--instruction`` is given, adapt the scene so it refers to one
    of the squares (recolour / move the target to what the text says) and grade against that."""
    rng = np.random.default_rng(args.layout)
    kind = args.kind or R.KINDS[args.layout % 3]
    sc = R.sample_scene(env, rng, 2 if args.ambiguous else 1, kind, R.TRAIN_TEMPLATES)
    if not args.instruction:
        return sc
    text = args.instruction.strip()
    objects = list(sc.objects)
    tgt = R.resolve_instruction(text, objects, env.size)
    if tgt is None:
        import re
        colours = [i for i, n in enumerate(R.COLOUR_NAMES) if re.search(rf"\b{n}\b", text.lower())]
        m = re.search(r"row\s+(\d+)\D+column\s+(\d+)", text.lower())
        region = next((n for n in R.REGIONS if n in text.lower()), None)
        t = sc.target
        k, cell = objects[t]
        if m:
            cell = (int(m.group(1)), int(m.group(2)))
            if cell in env.walls or cell == sc.start or not (0 <= cell[0] < env.size and 0 <= cell[1] < env.size):
                raise SystemExit(f"cell {cell} is a wall, the start, or off the grid")
        elif region:
            free = [c for c in env.free_cells if R.region_of(c, env.size) == region and c != sc.start
                    and c not in [c2 for _, c2 in objects]]
            cell = free[int(rng.integers(len(free)))]
            for j, (k2, c2) in enumerate(objects):          # a distractor in the same quadrant would be ambiguous
                if j != t and R.region_of(c2, env.size) == region:
                    other = [c for c in env.free_cells if R.region_of(c, env.size) != region and c != sc.start and c != cell]
                    objects[j] = (k2, other[int(rng.integers(len(other)))])
        if colours:
            k = colours[0]
            for j, (k2, c2) in enumerate(objects):
                if j != t and k2 == k:
                    objects[j] = ((k + 1) % len(R.COLOUR_NAMES), c2)
        objects[t] = (k, cell)
        tgt = R.resolve_instruction(text, objects, env.size)
        if tgt is None:
            raise SystemExit("could not relate the instruction to a square: name a colour "
                             f"({', '.join(R.COLOUR_NAMES)}), 'row R column C', or a corner ({', '.join(R.REGIONS)})")
        sc = R.Scene(sc.start, tuple(objects), tgt, text, "free", "")
    else:
        sc = R.Scene(sc.start, tuple(objects), tgt, text, "free", "")
    return sc


def render_play_gif(R, env, scene, det, path: Path, title: str, cell_px: int = 42) -> None:
    """Every step of the episode: the observation the policy saw (upscaled), the path so far in
    green, the instruction in amber above, the executed actions and the verdict in green."""
    from PIL import Image, ImageDraw

    from nano_everything.core.media_labels import BG, DIM, FG, OUTPUT_COLOR, font, io_banner
    W = env.size * cell_px
    steps = det["steps"]
    verdict = (f"reached in {steps} steps (BFS {det['opt']})" if det["success"]
               else f"NOT reached in {steps} steps (BFS {det['opt']}, budget {det['budget']})")
    banners = []
    for t in range(steps + 1):
        acts = " ".join(ACTION_NAMES[a] for a in det["actions"][:t]) or "(deciding)"
        out_txt = f"actions: {acts}" if t < steps else f"{acts}  |  {verdict}"
        banners.append(io_banner(W, scene.instruction, out_txt, size=18))
    bh = max(b.height for b in banners)                      # one banner height for every frame
    frames = []
    for t in range(steps + 1):
        obs = R.render_scene(env, det["positions"][t], scene.objects)
        im = Image.fromarray(obs.transpose(1, 2, 0)).resize((W, W), Image.NEAREST)
        d = ImageDraw.Draw(im)
        ctr = [((c + 0.5) * cell_px, (r + 0.5) * cell_px) for r, c in det["positions"][:t + 1]]
        if len(ctr) > 1:
            d.line(ctr, fill=OUTPUT_COLOR, width=max(2, cell_px // 7), joint="curve")
        for x, y in ctr[:-1]:
            rad = max(2, cell_px // 9)
            d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=OUTPUT_COLOR)
        full = Image.new("RGB", (W, bh + W + 26), BG)
        full.paste(banners[t], (0, 0))
        full.paste(im, (0, bh))
        fd = ImageDraw.Draw(full)
        fd.text((6, bh + W + 5), f"{title}   step {t}/{steps}", fill=FG if t < steps else OUTPUT_COLOR, font=font(15, bold=True))
        fd.text((W - 6, bh + W + 5), f"target: {R.COLOUR_NAMES[scene.objects[scene.target][0]]} at {scene.target_cell}",
                fill=DIM, font=font(14), anchor="ra")
        frames.append(full)
    durs = [700] + [450] * (len(frames) - 2) + [2500] if len(frames) > 1 else [2500]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)


def cmd_play(args):
    R = _impl(args.impl)
    set_threads()
    sys.stdout.reconfigure(line_buffering=True)
    dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    path = require_ckpt("vla", MODEL_CKPT[args.model], args.ckpt)
    model = R.load_vla(str(path), dev)
    env = BlockWorld(seed=0)
    scene = scene_for_play(R, env, args)
    tok = R.load_tokenizer()
    execute = model.chunk if args.execute == "chunk" else int(args.execute)
    pol = R.VLAPolicy(model, tok, dev, execute=execute, flow_steps=args.flow_steps, seed=args.seed)
    t0 = time.time()
    det = R.run_episodes(pol, env, [scene])[0]
    el = time.time() - t0
    objs = ", ".join(f"{R.COLOUR_NAMES[k]} at {c}" for k, c in scene.objects)
    print(ascii_map(env, scene.start, scene.target_cell, det["positions"]))
    print(f"scene      : agent at {scene.start}; squares: {objs}   (--layout {args.layout}"
          f"{' --ambiguous' if args.ambiguous else ''})")
    print(f"instruction: \"{scene.instruction}\"  → target {R.COLOUR_NAMES[scene.objects[scene.target][0]]} at "
          f"{scene.target_cell}, BFS optimum {det['opt']} steps, budget {det['budget']}")
    head = "OpenVLA-style, actions as tokens" if model.head == "tokens" else "pi0-style, flow-matching action expert"
    mode = ("parallel" if model.decode == "parallel" else "autoregressive") if model.head == "tokens" else f"{args.flow_steps} Euler steps"
    print(f"model      : {args.model} ({head}; chunk {model.chunk}, {mode}, execute {execute}, history {model.history}) on {dev}")
    print(f"instr ids  : {tok.encode(scene.instruction)}")
    ids = []
    for j, ch in enumerate(det["chunks"]):
        toks = " ".join(ACTION_NAMES[a] for a in ch)
        step = j * execute
        print(f"  t={step:<2d} pos {det['positions'][min(step, det['steps'])]}  chunk: {toks}   → execute {execute}")
        ids.append(ch)
    print(f"actions    : {' '.join(ACTION_NAMES[a] for a in det['actions']) or '(none)'}")
    print(f"path       : {' -> '.join(str(p) for p in det['positions'])}")
    verdict = "SUCCESS" if det["success"] else ("WRONG SQUARE" if det["wrong_goal"] else "FAIL")
    print(f"result     : {verdict} in {det['steps']} steps ({det['steps'] / det['opt']:.2f} x BFS)"
          f"{'' if det['success'] else ', target not reached within budget'}; {el:.1f}s of inference")
    out = Path(args.out) if args.out else data_dir("vla") / "play"
    out.mkdir(parents=True, exist_ok=True)
    slug = "".join(ch if ch.isalnum() else "_" for ch in scene.instruction.lower())[:40].strip("_")
    gif = out / f"{args.model}_L{args.layout}{'a' if args.ambiguous else ''}_{slug}.gif"
    render_play_gif(R, env, scene, det, gif, f"{args.model}")
    print(f"gif        : {gif}")


# --------------------------------------------------------------------------- #


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impl", default="reference", choices=["reference", "skeleton"])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="generate scenes, expert chunks and tokenized instructions")
    p.add_argument("--out", default=str(DEFAULT_DATA))
    p.add_argument("--episodes", type=int, default=400000, help="training scenes (each is seen at most once in 20k steps)")
    p.add_argument("--two-frac", type=float, default=0.75, help="fraction of training scenes with two squares")
    p.add_argument("--kinds", nargs="+", default=list(R_KINDS), help="instruction kinds to cycle through")
    p.add_argument("--eval-n", type=int, default=200, help="scenes per held-out evaluation set")
    p.add_argument("--heldout-pairs", type=int, default=150, help="(start, target) pairs reserved for evaluation")
    p.add_argument("--max-chunk", type=int, default=8, help="longest action chunk stored (train slices it)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("train", help="train one model")
    p.add_argument("--model", choices=list(MODEL_CKPT), required=True)
    p.add_argument("--out", required=True, help="run name under data/vla/runs/ (or a path)")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4, help="ViT, merger, new embeddings, action expert")
    p.add_argument("--lr-lm", type=float, default=1e-4, help="the language model's weights")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--chunk", type=int, default=4, help="actions per chunk K")
    p.add_argument("--history", type=int, default=1, choices=[1, 2], help="frames fed per decision")
    p.add_argument("--parallel", action="store_true", help="openvla: OpenVLA-OFT parallel decoding of the chunk")
    p.add_argument("--no-text", action="store_true", help="vision-only baseline: drop the instruction tokens")
    p.add_argument("--vit-init", choices=["module2", "none"], default="module2", help="ViT + merger from Module 2's VLM or random")
    p.add_argument("--no-readout", action="store_true",
                   help="pi0 only: drop the <|action|> readout token from the prefix the expert attends to (the ablation "
                        "of the \u00a74 Notice)")
    p.add_argument("--readout-embed", action="store_true",
                   help="pi0 only: also add the LM's final hidden state at the readout token to the expert's action "
                        "tokens (Octo's readout embedding; \u00a74 Notice)")
    p.add_argument("--init-from", default=None, metavar="VLA_CKPT",
                   help="load ViT, merger and LM from a trained VLA checkpoint (e.g. the token model) before training; "
                        "the \u03c00.5 recipe of discrete-token pre-training followed by flow post-training")
    p.add_argument("--lm-init", choices=["module2", "base", "none"], default="module2",
                   help="LM from Module 2's VLM (the full VLM init, default), the text-only base LM, or random")
    p.add_argument("--lm-ckpt", default=None)
    p.add_argument("--vlm-ckpt", default=None)
    p.add_argument("--flow-steps", type=int, default=10)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--keep-ckpts", action="store_true", help="numbered checkpoints instead of overwriting ckpt.pt")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("eval", help="closed-loop table on the held-out sets")
    p.add_argument("--ckpt", action="append", default=[], metavar="LABEL=PATH")
    p.add_argument("--baselines", action="store_true", help="add random, BFS and Module 8's state BC rows")
    p.add_argument("--execute", nargs="+", default=["1"], help="actions executed per chunk: ints or 'chunk'")
    p.add_argument("--flow-steps", type=int, default=10)
    p.add_argument("--sets", nargs="*", default=None)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=None, help="results JSON")
    p.add_argument("--md", default=None, help="markdown table")
    p.add_argument("--cpu", action="store_true")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("curve", help="success by instruction kind over a run's numbered checkpoints")
    p.add_argument("--run", action="append", default=[], metavar="LABEL=RUN", help="run name under data/vla/runs or a path; append @OFFSET to shift a post-training run's steps")
    p.add_argument("--set", default="ambiguous", help="evaluation set (default: ambiguous)")
    p.add_argument("--replot", default=None, metavar="JSON", help="re-draw the figure from a saved --out JSON, no evaluation")
    p.add_argument("--flow-steps", type=int, default=10)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=None, help="JSON with the curves")
    p.add_argument("--fig", default=None, help="PNG figure")
    p.add_argument("--cpu", action="store_true")
    p.set_defaults(fn=cmd_curve)

    p = sub.add_parser("play", help="one instruction, one scene, a GIF")
    p.add_argument("--model", choices=list(MODEL_CKPT), default="openvla")
    p.add_argument("--ckpt", default=None, help="default: data/vla/ckpt/{openvla,pi0}.pt")
    p.add_argument("--instruction", default=None, help="free text; names a colour, 'row R column C' or a corner")
    p.add_argument("--layout", type=int, default=0, help="seed of the scene (start and squares)")
    p.add_argument("--ambiguous", action="store_true", help="two squares instead of one")
    p.add_argument("--kind", choices=["colour", "coord", "region"], default=None, help="template kind when no --instruction")
    p.add_argument("--execute", default="1", help="actions executed per decoded chunk: an int or 'chunk'")
    p.add_argument("--flow-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--cpu", action="store_true", help="force CPU (the default when no GPU is visible)")
    p.set_defaults(fn=cmd_play)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
