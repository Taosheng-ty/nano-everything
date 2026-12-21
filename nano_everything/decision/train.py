"""Train and evaluate every decision model on BlockWorld; write results JSON + figures.

    python -m nano_everything.decision.train                              # writes data/decision/runs/full
    python -m nano_everything.decision.train --quick --out /tmp/decision_quick
    python -m nano_everything.decision.train --main-only --seed 1 --out data/decision/runs/full_seed1 \
        --ckpt-dir data/decision/runs/full_seed1/ckpt                  # BC / DT / flow rows only (~6 min)
    python -m nano_everything.decision.train --doc-only --out data/decision/runs/full --write-doc \
        --seed-runs data/decision/runs/full data/decision/runs/full_seed1 data/decision/runs/full_seed2

What it does (see modules/08_decision/README.md §7):
  1. Collect offline episodes with a mixed expert/random behaviour policy; hindsight-relabel.
  2. Train BC (chunk 1 and chunk 4), Decision Transformer, flow-matching policy (chunk 4),
     and the fallback latent world model. Step budgets differ per model (--steps-*).
  3. Evaluate everything on the same held-out (start, goal) pairs: success within 2x BFS.
  4. Data-efficiency curve: BC / DT / flow at several dataset sizes.
  5. Save results.json, figures (success bars, data curve, DT target-return sweep).

``--main-only`` stops after step 2's policies (no world model, planning, behaviour-quality or
data-efficiency sweeps): the rows the handout's §3-§5 Notices lean on, for seed repeats.
``--doc-only`` rewrites the doc/figures from an existing results.json; with ``--seed-runs`` the
doc gets a mean ± std table over the main rows of several runs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from nano_everything.decision import reference as D
from nano_everything.core.blockworld import BlockWorld
from nano_everything.core.paths import ckpt_path, run_dir


# data/decision/ckpt: bc.pt, dt.pt, flow.pt, world_model.pt (released weights land here too)
DEFAULT_CKPT_DIR = str(ckpt_path("decision", "bc.pt").parent)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="run directory for results.json, figures, log (default data/decision/runs/full)")
    ap.add_argument("--quick", action="store_true", help="2-minute smoke run: 300 episodes, 300 steps per model, 40 pairs")
    ap.add_argument("--episodes", type=int, default=3000, help="offline episodes per dataset (default: %(default)s)")
    ap.add_argument("--horizon", type=int, default=16, help="steps per collected episode (default: %(default)s)")
    ap.add_argument("--expert-prob", type=float, default=0.5, help="behaviour policy: P(optimal action) for the mixed dataset (default: %(default)s)")
    ap.add_argument("--segments", type=int, default=4, help="hindsight windows per episode (default: %(default)s)")
    ap.add_argument("--max-len", type=int, default=12, help="longest hindsight window = DT context (default: %(default)s)")
    ap.add_argument("--pairs", type=int, default=100, help="held-out (start, goal) pairs every row is evaluated on (default: %(default)s)")
    ap.add_argument("--steps-bc", type=int, default=3000, help="optimizer steps for each BC model (default: %(default)s)")
    ap.add_argument("--steps-dt", type=int, default=4000, help="optimizer steps for the Decision Transformer (default: %(default)s)")
    ap.add_argument("--steps-flow", type=int, default=5000, help="optimizer steps for each flow policy (default: %(default)s)")
    ap.add_argument("--steps-wm", type=int, default=4000, help="optimizer steps for the fallback world model (default: %(default)s)")
    ap.add_argument("--curve-sizes", type=str, default="300,1000,3000", help="episode counts for the data-efficiency curve (default: %(default)s)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the environment, data, and every model's init/batch order (default: %(default)s)")
    ap.add_argument("--jepa-ckpt", type=str, default=D.DEFAULT_JEPA_CKPT, help="Module 7 world model to plan with, if it exists (default: %(default)s)")
    ap.add_argument("--ckpt-dir", type=str, default=DEFAULT_CKPT_DIR,
                    help="where bc.pt / dt.pt / flow.pt / world_model.pt are saved for decision/play.py (default: %(default)s)")
    ap.add_argument("--models-only", action="store_true",
                    help="train and save the four playable models (BC, DT, flow on demos, world model) and exit")
    ap.add_argument("--main-only", action="store_true",
                    help="only the BC / DT / flow comparison rows (no world model, planning, quality or data-efficiency sweeps)")
    ap.add_argument("--doc-only", action="store_true", help="skip training: rebuild figures (and the doc with --write-doc) from --out/results.json")
    ap.add_argument("--seed-runs", nargs="*", default=None, metavar="DIR",
                    help="run directories whose results.json are aggregated into a mean ± std table in the doc")
    ap.add_argument("--write-doc", action="store_true", help="also write modules/08_decision/results.md and copy figures")
    args = ap.parse_args()
    if args.quick:
        args.episodes, args.steps_bc, args.steps_dt, args.steps_flow, args.steps_wm = 300, 300, 300, 300, 300
        args.pairs, args.curve_sizes = 40, "100,300"

    args.out = args.out or str(run_dir("decision", "full"))
    os.makedirs(args.out, exist_ok=True)
    seed_runs = [load_results(d) for d in args.seed_runs] if args.seed_runs else None
    if args.doc_only:
        results = load_results(args.out)
        make_figures(results, args.out)
        if args.write_doc:
            write_results_md(results, args.out, seed_runs)
        print(f"rebuilt figures{' and doc' if args.write_doc else ''} from {args.out}/results.json")
        return
    logf = open(os.path.join(args.out, "log.txt"), "a")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    env = BlockWorld(seed=args.seed)
    rng = np.random.default_rng(args.seed)
    results: dict = {"config": vars(args), "device": dev, "timings": {}}

    t0 = time.time()
    episodes = D.collect_episodes(env, args.episodes, args.horizon, args.expert_prob)
    data = D.relabel_hindsight(episodes, rng, segments_per_episode=args.segments, max_len=args.max_len)
    results["timings"]["data"] = time.time() - t0
    log(f"data: {len(episodes)} episodes, {len(data['actions'])} segments, {int(data['mask'].sum())} transitions ({results['timings']['data']:.1f}s)")

    pairs = D.eval_pairs(env, args.pairs, seed=1234)
    results["bfs_mean_len"] = float(np.mean([len(env.shortest_path(s, g)) for s, g in pairs]))

    def ev(name: str, policy: D.Policy, **extra) -> float:
        t = time.time()
        r = D.evaluate_policy(policy, env, pairs)
        results.setdefault("eval", {})[name] = {"success": r.success_rate, "length_ratio": r.mean_length_ratio, "eval_time": time.time() - t, **extra}
        log(f"eval {name:28s} success {r.success_rate:.3f}  len-ratio {r.mean_length_ratio:.2f}")
        return r.success_rate

    ev("random", D.RandomPolicy(args.seed))
    ev("bfs_oracle", D.BFSPolicy(env))

    # ---- behaviour cloning ---------------------------------------------------------
    t = time.time()
    bc1 = D.train_bc(data, 1, dev, steps=args.steps_bc, seed=args.seed, log=log)
    results["timings"]["bc1"] = time.time() - t
    D.save_checkpoint(bc1, os.path.join(args.ckpt_dir, "bc.pt"))
    if args.models_only:
        dt = D.train_dt(data, dev, steps=args.steps_dt, seed=args.seed, log=log)
        D.save_checkpoint(dt, os.path.join(args.ckpt_dir, "dt.pt"))
        env_demo = BlockWorld(seed=args.seed + 1)
        demos = D.collect_episodes(env_demo, args.episodes, args.horizon, 1.0, multimodal=True)
        demo_data = D.relabel_hindsight(demos, np.random.default_rng(args.seed), segments_per_episode=args.segments, max_len=args.max_len)
        flow = D.train_flow(demo_data, 4, dev, steps=args.steps_flow, seed=args.seed, log=log)
        D.save_checkpoint(flow, os.path.join(args.ckpt_dir, "flow.pt"))
        wm = D.train_world_model(episodes, dev, steps=args.steps_wm, seed=args.seed, log=log)
        D.save_checkpoint(wm, os.path.join(args.ckpt_dir, "world_model.pt"))
        log(f"saved bc.pt dt.pt flow.pt world_model.pt -> {args.ckpt_dir} ({(time.time() - t0) / 60:.1f} min)")
        return
    ev("bc_chunk1", D.ChunkPolicy(D.make_bc_sampler(bc1, dev), 1))
    t = time.time()
    bc4 = D.train_bc(data, 4, dev, steps=args.steps_bc, seed=args.seed, log=log)
    results["timings"]["bc4"] = time.time() - t
    ev("bc_chunk4_openloop", D.ChunkPolicy(D.make_bc_sampler(bc4, dev), 4))
    ev("bc_chunk4_closedloop", D.ChunkPolicy(D.make_bc_sampler(bc4, dev), 1))

    # ---- decision transformer --------------------------------------------------------
    t = time.time()
    dt = D.train_dt(data, dev, steps=args.steps_dt, seed=args.seed, log=log)
    results["timings"]["dt"] = time.time() - t
    D.save_checkpoint(dt, os.path.join(args.ckpt_dir, "dt.pt"))
    for ratio in (1.0, 1.5, 2.0, 3.0):
        ev(f"dt_rtg_bfs_x{ratio}", D.DTPolicy(dt, D.bfs_target_rtg(env, ratio), dev), target="bfs", ratio=ratio)
    for const in (-1.0, -4.0, -12.0):
        ev(f"dt_rtg_const_{int(const)}", D.DTPolicy(dt, D.constant_target_rtg(const), dev), target="const", value=const)

    # ---- generative policy on the MIXED data: it faithfully samples the behaviour policy,
    #      i.e. it is random half the time (see §5 Notice) -----------------------------------
    t = time.time()
    flow_mixed = D.train_flow(data, 4, dev, steps=args.steps_flow, seed=args.seed, log=log)
    results["timings"]["flow_mixed"] = time.time() - t
    ev("flow_mixed_chunk4_closedloop_steps16", D.ChunkPolicy(D.make_flow_sampler(flow_mixed, dev, steps=16), 1), sample_steps=16)
    ev("flow_mixed_chunk4_closedloop_steps1", D.ChunkPolicy(D.make_flow_sampler(flow_mixed, dev, steps=1), 1), sample_steps=1)

    # ---- generative policies on CLEAN multimodal demonstrations (expert_prob = 1) ----------
    env_demo = BlockWorld(seed=args.seed + 1)
    demos = D.collect_episodes(env_demo, args.episodes, args.horizon, 1.0, multimodal=True)
    demo_data = D.relabel_hindsight(demos, np.random.default_rng(args.seed), segments_per_episode=args.segments, max_len=args.max_len)
    log(f"demo data: {len(demos)} episodes, {int(demo_data['mask'].sum())} transitions")
    t = time.time()
    bc4_demo = D.train_bc(demo_data, 4, dev, steps=args.steps_bc, seed=args.seed, log=log)
    bc1_demo = D.train_bc(demo_data, 1, dev, steps=args.steps_bc, seed=args.seed, log=log)
    results["timings"]["bc_demo"] = time.time() - t
    ev("demo_bc_chunk1", D.ChunkPolicy(D.make_bc_sampler(bc1_demo, dev), 1))
    ev("demo_bc_chunk4_openloop", D.ChunkPolicy(D.make_bc_sampler(bc4_demo, dev), 4))
    ev("demo_bc_chunk4_closedloop", D.ChunkPolicy(D.make_bc_sampler(bc4_demo, dev), 1))
    t = time.time()
    flow = D.train_flow(demo_data, 4, dev, steps=args.steps_flow, seed=args.seed, log=log)
    results["timings"]["flow_demo"] = time.time() - t
    D.save_checkpoint(flow, os.path.join(args.ckpt_dir, "flow.pt"))
    for steps in (1, 4, 16):
        ev(f"demo_flow_chunk4_openloop_steps{steps}", D.ChunkPolicy(D.make_flow_sampler(flow, dev, steps=steps), 4), sample_steps=steps)
    ev("demo_flow_chunk4_closedloop_steps16", D.ChunkPolicy(D.make_flow_sampler(flow, dev, steps=16), 1), sample_steps=16)
    # chunk consistency: fraction of open-loop chunks that bump into a wall / border (a wasted step)
    results["chunk_consistency"] = {
        "bc_chunk4": chunk_waste(env, pairs, D.make_bc_sampler(bc4_demo, dev)),
        "flow_chunk4_steps16": chunk_waste(env, pairs, D.make_flow_sampler(flow, dev, steps=16)),
    }
    log(f"wasted-step fraction in open-loop chunks: {results['chunk_consistency']}")
    if args.main_only:
        finish(results, args, t0, seed_runs, log)
        return

    # ---- planning ----------------------------------------------------------------------
    t = time.time()
    wm = D.train_world_model(episodes, dev, steps=args.steps_wm, seed=args.seed, log=log)
    results["timings"]["wm"] = time.time() - t
    D.save_checkpoint(wm, os.path.join(args.ckpt_dir, "world_model.pt"))
    cem_kw = dict(num_samples=512, elites=64, iters=8)
    results["latent_probe"] = {}

    def probe(name, model, e):
        results["latent_probe"][name] = pr = D.latent_probe(model, e)
        log(f"latent probe {name:14s} distance-corr {pr['distance_corr']:+.2f}  one-step acc {pr['one_step_acc']:.2f}")

    probe("fallback_wm", wm, env)
    for latent in ("mds", "coords", "onehot"):
        probe(f"oracle_{latent}", D.OracleWorldModel(env, latent=latent), env)
    ev("cem_fallback_wm_h10", D.MPCPolicy(wm, horizon=10, execute=1, device=dev, seed=0, **cem_kw))
    ev("cem_fallback_wm_h10_exec3", D.MPCPolicy(wm, horizon=10, execute=3, device=dev, seed=0, **cem_kw))
    oracle_pairs = pairs[:40] if args.quick else pairs
    for latent in ("mds", "coords"):
        for horizon in ((10,) if latent == "mds" else (10, 4)):
            t = time.time()
            r = D.evaluate_policy(D.MPCPolicy(D.OracleWorldModel(env, latent=latent), horizon=horizon, execute=1, seed=0, **cem_kw), env, oracle_pairs)
            name = f"cem_oracle_{latent}_h{horizon}"
            results["eval"][name] = {"success": r.success_rate, "length_ratio": r.mean_length_ratio, "eval_time": time.time() - t, "pairs": len(oracle_pairs)}
            log(f"eval {name:28s} success {r.success_rate:.3f}  len-ratio {r.mean_length_ratio:.2f}")
    t = time.time()
    r = D.evaluate_policy(D.MPCPolicy(wm, horizon=4, execute=1, device=dev, seed=0, **cem_kw), env, pairs)
    results["eval"]["cem_fallback_wm_h4"] = {"success": r.success_rate, "length_ratio": r.mean_length_ratio, "eval_time": time.time() - t}
    log(f"eval cem_fallback_wm_h4           success {r.success_rate:.3f}  len-ratio {r.mean_length_ratio:.2f}")
    jepa = D.load_jepa_world_model(args.jepa_ckpt, device=dev)
    if jepa is not None:
        # the JEPA tutorial trains on frames with the goal cell drawn: evaluate in that rendering
        env_goal = BlockWorld(seed=args.seed, draw_goal=True)
        probe("jepa_wm", jepa, env_goal)
        for horizon in (10, 4):
            t = time.time()
            r = D.evaluate_policy(D.MPCPolicy(jepa, horizon=horizon, execute=1, device=dev, seed=0, **cem_kw), env_goal, pairs)
            name = f"cem_jepa_wm_h{horizon}"
            results["eval"][name] = {"success": r.success_rate, "length_ratio": r.mean_length_ratio, "eval_time": time.time() - t}
            log(f"eval {name:28s} success {r.success_rate:.3f}  len-ratio {r.mean_length_ratio:.2f}")
    else:
        results["eval"]["cem_jepa_wm_h10"] = None
        log("JEPA checkpoint not available; skipped")

    # ---- behaviour quality: BC vs DT as the data gets worse -----------------------------
    quality = {}
    for ep_prob in ([0.0, 0.5] if args.quick else [0.0, 0.25, 0.5]):
        env_q = BlockWorld(seed=args.seed + 7)
        eps_q = D.collect_episodes(env_q, args.episodes, args.horizon, ep_prob)
        data_q = D.relabel_hindsight(eps_q, np.random.default_rng(args.seed), segments_per_episode=args.segments, max_len=args.max_len)
        steps = args.steps_bc if not args.quick else 300
        b = D.train_bc(data_q, 1, dev, steps=steps, seed=args.seed)
        d_ = D.train_dt(data_q, dev, steps=args.steps_dt if not args.quick else 300, seed=args.seed)
        quality[ep_prob] = {
            "bc": D.evaluate_policy(D.ChunkPolicy(D.make_bc_sampler(b, dev), 1), env, pairs).success_rate,
            "dt_x1": D.evaluate_policy(D.DTPolicy(d_, D.bfs_target_rtg(env, 1.0), dev), env, pairs).success_rate,
            "dt_x2": D.evaluate_policy(D.DTPolicy(d_, D.bfs_target_rtg(env, 2.0), dev), env, pairs).success_rate,
        }
        log(f"quality expert_prob={ep_prob}: {quality[ep_prob]}")
    results["quality"] = quality

    # ---- data efficiency ---------------------------------------------------------------
    curve = {}
    for n in [int(x) for x in args.curve_sizes.split(",")]:
        sub = D.relabel_hindsight(episodes[:n], np.random.default_rng(args.seed), segments_per_episode=args.segments, max_len=args.max_len)
        steps = max(300, min(args.steps_bc, 3 * len(sub["actions"])))
        b = D.train_bc(sub, 1, dev, steps=steps, seed=args.seed)
        d_ = D.train_dt(sub, dev, steps=steps, seed=args.seed)
        sub_demo = D.relabel_hindsight(demos[:n], np.random.default_rng(args.seed), segments_per_episode=args.segments, max_len=args.max_len)
        f = D.train_flow(sub_demo, 4, dev, steps=steps, seed=args.seed)
        curve[n] = {
            "bc": D.evaluate_policy(D.ChunkPolicy(D.make_bc_sampler(b, dev), 1), env, pairs).success_rate,
            "dt": D.evaluate_policy(D.DTPolicy(d_, D.bfs_target_rtg(env, 1.0), dev), env, pairs).success_rate,
            "flow_demos": D.evaluate_policy(D.ChunkPolicy(D.make_flow_sampler(f, dev, 16), 1), env, pairs).success_rate,
            "transitions": int(sub["mask"].sum()),
        }
        log(f"curve n={n}: {curve[n]}")
    results["curve"] = curve
    finish(results, args, t0, seed_runs, log)


def finish(results: dict, args, t0: float, seed_runs, log) -> None:
    results["total_time"] = time.time() - t0
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    make_figures(results, args.out)
    if args.write_doc:
        write_results_md(results, args.out, seed_runs)
    log(f"done in {results['total_time'] / 60:.1f} min → {args.out}")


def load_results(run: str) -> dict:
    path = os.path.join(run, "results.json")
    if not os.path.exists(path):
        raise SystemExit(f"no results.json in {run} (run decision/train.py with --out {run} first)")
    with open(path) as fh:
        return json.load(fh)


# rows the seed table reports (the ones the handout's §3-§5 Notices lean on)
MAIN_ROWS = ("bc_chunk1", "bc_chunk4_openloop", "bc_chunk4_closedloop", "dt_rtg_bfs_x1.0", "dt_rtg_bfs_x1.5",
             "dt_rtg_bfs_x2.0", "dt_rtg_const_-1", "flow_mixed_chunk4_closedloop_steps16", "flow_mixed_chunk4_closedloop_steps1",
             "demo_bc_chunk1", "demo_bc_chunk4_openloop", "demo_bc_chunk4_closedloop",
             "demo_flow_chunk4_openloop_steps16", "demo_flow_chunk4_closedloop_steps16")


def seed_table(seed_runs: list[dict], rows=MAIN_ROWS) -> list[tuple[str, float, float, int]]:
    """``(row, mean, std, n)`` of the success rate over the runs that have the row (sample std, ddof=1)."""
    out = []
    for name in rows:
        vals = [r["eval"][name]["success"] for r in seed_runs if r.get("eval", {}).get(name)]
        if len(vals) >= 2:
            out.append((name, float(np.mean(vals)), float(np.std(vals, ddof=1)), len(vals)))
    return out


def chunk_waste(env: BlockWorld, pairs, sampler, max_chunks: int = 200) -> float:
    """Fraction of actions inside open-loop chunks that do not move the agent (wall/border bump
    or STAY before reaching the goal) — a direct measure of chunk inconsistency."""
    wasted = total = 0
    for start, goal in pairs[:max_chunks]:
        obs = env.reset(pos=start, goal=goal)
        chunk = sampler(obs, env.render(goal))
        pos = start
        for a in chunk:
            nxt = env.transition(pos, a)
            if pos == goal:
                break
            total += 1
            wasted += nxt == pos
            pos = nxt
    return wasted / max(total, 1)


def write_results_md(results: dict, out: str, seed_runs: list[dict] | None = None, doc_dir: str = "modules/08_decision/results",
                     doc_path: str = "modules/08_decision/results.md") -> None:
    import shutil
    os.makedirs(doc_dir, exist_ok=True)
    for png in ("success.png", "dt_target_return.png", "data_efficiency.png", "behaviour_quality.png"):
        if os.path.exists(os.path.join(out, png)):
            shutil.copy(os.path.join(out, png), os.path.join(doc_dir, png))
    ev = results["eval"]
    cfg = results["config"]
    lines = ["# Decision models on BlockWorld — reference run", "",
             f"Config: {cfg['episodes']} episodes x {cfg['horizon']} steps, expert_prob {cfg['expert_prob']}, "
             f"{cfg['pairs']} held-out pairs (mean BFS length {results['bfs_mean_len']:.1f}), seed {cfg['seed']}, device {results['device']}, "
             f"total {results['total_time'] / 60:.1f} min. Optimizer steps per model: BC {cfg['steps_bc']}, DT {cfg['steps_dt']}, "
             f"flow {cfg['steps_flow']}, world model {cfg['steps_wm']} (the `--steps-*` flags; budgets are not equalised).", "",
             "Success = goal reached within max(4, 2 x BFS length). Length ratio = steps / BFS over successes. With "
             f"{cfg['pairs']} pairs one success rate near 0.9 has a binomial standard error of about "
             f"{math.sqrt(0.9 * 0.1 / cfg['pairs']):.2f}; the seed table below is the honest error bar.", "",
             "| policy | data | success | length ratio |", "|---|---|---|---|"]
    def row(name, data):
        r = ev.get(name)
        if r:
            lines.append(f"| {name} | {data} | {r['success']:.2f} | {r['length_ratio']:.2f} |")
    row("random", "-")
    row("bfs_oracle", "-")
    for n in ("bc_chunk1", "bc_chunk4_openloop", "bc_chunk4_closedloop"):
        row(n, "mixed")
    for n in sorted(k for k in ev if k.startswith("dt_rtg")):
        row(n, "mixed")
    for n in ("flow_mixed_chunk4_closedloop_steps16", "flow_mixed_chunk4_closedloop_steps1"):
        row(n, "mixed")
    for n in ("demo_bc_chunk1", "demo_bc_chunk4_openloop", "demo_bc_chunk4_closedloop",
              "demo_flow_chunk4_openloop_steps1", "demo_flow_chunk4_openloop_steps4", "demo_flow_chunk4_openloop_steps16",
              "demo_flow_chunk4_closedloop_steps16"):
        row(n, "clean demos")
    for n in sorted(k for k in ev if k.startswith("cem_")):
        row(n, "random+expert transitions" if "fallback" in n else ("JEPA" if "jepa" in n else "oracle dynamics"))
    cc = results.get("chunk_consistency") or {}
    lines += ["", "Wasted-step fraction inside open-loop chunks (clean demos): " +
              ", ".join(f"{k} {v:.2f}" for k, v in cc.items()), ""]
    if seed_runs:
        table = seed_table(seed_runs)
        seeds = sorted({r["config"]["seed"] for r in seed_runs})
        lines += ["## Across training seeds (mean ± std of the success rate)", "",
                  f"Seeds {seeds}: same held-out pairs, a different environment/data seed and model initialisation each "
                  "(`--main-only --seed N`). Sample std over the runs (ddof = 1); differences inside about one std are noise.", "",
                  "| policy | data | success (mean ± std) | per seed |", "|---|---|---|---|"]
        for name, mean, std, n in table:
            data = "clean demos" if name.startswith("demo_") else "mixed"
            per = " / ".join(f"{r['eval'][name]['success']:.2f}" for r in seed_runs if r.get("eval", {}).get(name))
            lines.append(f"| {name} | {data} | {mean:.2f} ± {std:.2f} | {per} |")
        lines.append("")
    if results.get("latent_probe"):
        lines += ["## Is the latent plannable? (`latent_probe`)", "",
                  "| world model | Spearman(latent dist, BFS dist) | one-step nearest-neighbour acc |", "|---|---|---|"]
        for k, v in results["latent_probe"].items():
            lines.append(f"| {k} | {v['distance_corr']:+.2f} | {v['one_step_acc']:.2f} |")
        lines.append("")
    if results.get("quality"):
        lines += ["## BC vs DT as the behaviour policy gets worse", "",
                  "Both are trained on the *same* hindsight-relabeled segments, so even `expert_prob = 0` (pure random walks) "
                  "yields goal-reaching data (this is GCSL). Compare the BC column with the two DT columns row by row; the "
                  "handout's §4 Notice reads this table.", "",
                  "| expert_prob | BC | DT target=BFS | DT target=2xBFS |", "|---|---|---|---|"]
        for k in sorted(results["quality"], key=float):
            q = results["quality"][k]
            lines.append(f"| {k} | {q['bc']:.2f} | {q['dt_x1']:.2f} | {q['dt_x2']:.2f} |")
        lines += ["", "![](decision_results/behaviour_quality.png)", ""]
    if results.get("curve"):
        lines += ["## Data efficiency", "",
                  "Every model in a row gets the same number of optimizer steps, `max(300, min(3000, 3 x segments))` "
                  "(1200 steps at n = 100, 3000 from n = 300 up), so the curve compares the three at "
                  "equal data *and* equal compute, unlike the main table (DT 4000, flow 5000 steps). The n=3000 flow "
                  "point and `demo_flow_chunk4_closedloop_steps16` above are therefore the same data with 3000 vs 5000 "
                  "steps; see the seed table for how much such rows move.", "",
                  "| episodes | transitions | BC (mixed) | DT (mixed) | flow (demos) |", "|---|---|---|---|---|"]
        for k in sorted(results["curve"], key=int):
            c = results["curve"][k]
            lines.append(f"| {k} | {c['transitions']} | {c['bc']:.2f} | {c['dt']:.2f} | {c['flow_demos']:.2f} |")
        lines += ["", "![](decision_results/data_efficiency.png)", ""]
    lines += ["## Figures", "",
              "![](decision_results/success.png)", "", "![](decision_results/dt_target_return.png)", "",
              "## Training time (s)", "", "| model | seconds |", "|---|---|"]
    for k, v in results["timings"].items():
        lines.append(f"| {k} | {v:.0f} |")
    pathlib_write(doc_path, "\n".join(lines) + "\n")


def pathlib_write(path: str, text: str) -> None:
    with open(path, "w") as fh:
        fh.write(text)


def make_figures(results: dict, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ev = results["eval"]
    names = ["random", "bc_chunk1", "dt_rtg_bfs_x1.0", "dt_rtg_bfs_x2.0", "flow_mixed_chunk4_closedloop_steps16",
             "demo_bc_chunk4_openloop", "demo_flow_chunk4_openloop_steps16", "cem_fallback_wm_h10",
             "cem_oracle_coords_h4", "cem_oracle_mds_h10", "bfs_oracle"]
    if ev.get("cem_jepa_wm_h10"):
        names.insert(-3, "cem_jepa_wm_h10")
    vals = [ev[n]["success"] for n in names if n in ev and ev[n]]
    names = [n for n in names if n in ev and ev[n]]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.barh(names, vals, color="#4C72B0")
    ax.set_xlabel("success rate (goal within 2x BFS length)")
    ax.set_xlim(0, 1)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "success.png"), dpi=130)

    ratios = sorted((v["ratio"], v["success"]) for k, v in ev.items() if k.startswith("dt_rtg_bfs"))
    consts = sorted((v["value"], v["success"]) for k, v in ev.items() if k.startswith("dt_rtg_const"))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].plot([r for r, _ in ratios], [s for _, s in ratios], "o-")
    axes[0].set_xlabel("target return = -ratio x BFS distance")
    axes[0].set_ylabel("success")
    axes[1].plot([c for c, _ in consts], [s for _, s in consts], "o-")
    axes[1].set_xlabel("constant target return")
    for a in axes:
        a.set_ylim(0, 1)
    fig.suptitle("Decision Transformer: effect of the conditioning return")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dt_target_return.png"), dpi=130)

    quality = results.get("quality", {})
    if quality:
        qs = sorted(float(k) for k in quality)
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for key, label in (("bc", "BC"), ("dt_x1", "DT, target = BFS"), ("dt_x2", "DT, target = 2x BFS")):
            ax.plot(qs, [quality[k if k in quality else str(k)][key] for k in qs], "o-", label=label)
        ax.set_xlabel("expert_prob of the behaviour policy")
        ax.set_ylabel("success")
        ax.set_ylim(0, 1)
        ax.legend()
        ax.set_title("BC vs DT as the behaviour policy degrades")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "behaviour_quality.png"), dpi=130)

    curve = results.get("curve")
    if not curve:
        return
    ns = sorted(int(k) for k in curve)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for key, label in (("bc", "BC (mixed data)"), ("dt", "DT (mixed data)"), ("flow_demos", "flow policy (clean demos)")):
        ax.plot(ns, [curve[str(n)][key] if str(n) in curve else curve[n][key] for n in ns], "o-", label=label)
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("offline episodes")
    ax.set_ylabel("success")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "data_efficiency.png"), dpi=130)


if __name__ == "__main__":
    main()
