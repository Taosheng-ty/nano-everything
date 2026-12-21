"""Tests for the decision-models tutorial (modules/08_decision/README.md).

    DECISION_IMPL=reference python -m pytest modules/08_decision/test_decision.py      # default
    DECISION_IMPL=skeleton  python -m pytest modules/08_decision/test_decision.py

CPU, about a minute (the §6 world-model test trains for ~20 s). GPU-marked tests train tiny
models for real and are skipped without CUDA.
"""

from __future__ import annotations

import importlib
import math
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nano_everything.core.blockworld import BlockWorld

IMPL = os.environ.get("DECISION_IMPL", "reference")
D = importlib.import_module(f"nano_everything.decision.{IMPL}")
CUDA = torch.cuda.is_available()


@pytest.fixture
def env():
    return BlockWorld(seed=0)


# --------------------------------------------------------------------------- #
# §1 data + protocol
# --------------------------------------------------------------------------- #


def test_distance_map_matches_bfs(env):
    for s in env.free_cells[::7]:
        for g in env.free_cells[::5]:
            assert D.distance_map(env, g)[s] == len(env.shortest_path(s, g))


def test_optimal_actions_is_multimodal_and_optimal(env):
    seen_multi = False
    for s in env.free_cells[::3]:
        for g in env.free_cells[::4]:
            if s == g:
                assert D.optimal_actions(env, s, g) == [BlockWorld.STAY]
                continue
            opts = D.optimal_actions(env, s, g)
            d = len(env.shortest_path(s, g))
            assert opts and all(len(env.shortest_path(env.transition(s, a), g)) == d - 1 for a in opts)
            seen_multi |= len(opts) > 1
    assert seen_multi, "walls should create equally short alternative routes"


def test_collect_episodes_expert_reaches_goal(env):
    """With expert_prob=1 every episode walks a shortest path to its goal (the grid's longest
    BFS path is 14 < horizon 20), then STAYs; the goal is therefore the final position."""
    eps = D.collect_episodes(env, num=5, horizon=20, expert_prob=1.0)
    assert tuple(eps[-1].positions[-1]) == tuple(env.goal)   # the last episode's goal is still set on env
    for ep in eps:
        assert ep.frames.shape == (21, 3, 64, 64) and ep.actions.shape == (20,)
        for t in range(21):
            assert env.pos_from_image(ep.frames[t]) == tuple(ep.positions[t])
        goal = tuple(ep.positions[-1])
        dist = D.distance_map(env, goal)
        d0 = dist[tuple(ep.positions[0])]
        assert d0 >= 1
        for t in range(21):   # BFS distance drops by exactly one per step until the goal, then stays 0
            assert dist[tuple(ep.positions[t])] == max(0, d0 - t), (t, d0)
        assert all(a == BlockWorld.STAY for a in ep.actions[d0:])


def test_hindsight_relabel_rtg_and_mask(env):
    rng = np.random.default_rng(0)
    eps = D.collect_episodes(env, num=3, horizon=10, expert_prob=0.5)
    data = D.relabel_hindsight(eps, rng, segments_per_episode=3, max_len=8)
    N, L = data["actions"].shape
    assert N == 9 and L == 8 and data["obs"].shape == (N, L, 3, 64, 64)
    for i in range(N):
        n = int(data["mask"][i].sum())
        assert 1 <= n <= 8
        assert list(data["rtg"][i, :n]) == [-(n - t) for t in range(n)]
        assert (data["rtg"][i, n:] == 0).all() and (data["timesteps"][i, :n] == np.arange(n)).all()
        # the goal image is the frame reached after the last valid action
        pos = env.pos_from_image(data["obs"][i, 0])
        for t in range(n):
            pos = env.transition(pos, int(data["actions"][i, t]))
        assert env.pos_from_image(data["goal"][i]) == pos


def test_evaluation_protocol_oracle_and_random(env):
    pairs = D.eval_pairs(env, 40, seed=1)
    assert all(len(env.shortest_path(s, g)) >= 2 for s, g in pairs)
    res = D.evaluate_policy(D.BFSPolicy(env), env, pairs)
    assert res.success_rate == 1.0 and res.mean_length_ratio == 1.0
    rnd = D.evaluate_policy(D.RandomPolicy(seed=0), env, pairs)
    assert rnd.success_rate < 0.5
    assert all(d["steps"] <= max(4, math.ceil(2.0 * d["opt"])) for d in res.details)


class _DelayedBFS(D.Policy):
    """STAYs for ``wait`` steps, then follows BFS: reaches a goal at distance d in exactly
    ``wait + d`` steps, which lets the test place the arrival on either side of the budget."""

    def __init__(self, env, wait):
        self.env, self.wait = env, wait

    def reset(self, obs, goal):
        self.goal, self.left = self.env.pos_from_image(goal), self.wait

    def act(self, obs):
        if self.left > 0:
            self.left -= 1
            return BlockWorld.STAY
        return self.env.shortest_path(self.env.pos_from_image(obs), self.goal)[0]


def test_evaluation_protocol_budget_off_by_one(env):
    """Arriving on step ``budget`` is a success; step ``budget + 1`` is a failure, and the
    recorded ``steps`` never exceeds the budget. Also exercises ``min_budget``."""
    pair = [((0, 0), (0, 3))]                       # BFS length 3 -> budget max(4, 2 x 3) = 6
    assert len(env.shortest_path(*pair[0])) == 3
    ok = D.evaluate_policy(_DelayedBFS(env, wait=3), env, pair)        # arrives on step 6
    assert ok.success_rate == 1.0 and ok.details[0]["steps"] == 6 and ok.mean_length_ratio == 2.0
    late = D.evaluate_policy(_DelayedBFS(env, wait=4), env, pair)      # would arrive on step 7
    assert late.success_rate == 0.0 and late.details[0]["steps"] == 6 and not late.details[0]["success"]
    assert math.isnan(late.mean_length_ratio)
    # budget_ratio 1.0 -> max(min_budget=4, 3) = 4: the floor applies
    assert D.evaluate_policy(_DelayedBFS(env, wait=1), env, pair, budget_ratio=1.0).success_rate == 1.0
    assert D.evaluate_policy(_DelayedBFS(env, wait=2), env, pair, budget_ratio=1.0).success_rate == 0.0
    assert set(ok.details[0]) == {"start", "goal", "opt", "steps", "success"} and ok.details[0]["opt"] == 3


def test_make_chunks_pads_past_segment_end(env):
    rng = np.random.default_rng(0)
    eps = D.collect_episodes(env, num=2, horizon=6, expert_prob=0.5)
    data = D.relabel_hindsight(eps, rng, segments_per_episode=2, max_len=6)
    cd = D.make_chunks(data, chunk=4)
    assert cd["obs"].shape[0] == int(data["mask"].sum())
    assert cd["actions"].shape == (cd["obs"].shape[0], 4) and cd["mask"].dtype == bool
    # a chunk starting at the last valid step has exactly one valid action
    assert (cd["mask"].sum(1) >= 1).all() and (cd["mask"].sum(1) == 1).any()


# --------------------------------------------------------------------------- #
# §2 / §3 encoder + BC
# --------------------------------------------------------------------------- #


def test_encoder_and_bc_shapes(env):
    enc = D.ImageEncoder(d=32)
    x = D.to_tensor(np.stack([env.render(c) for c in env.free_cells[:6]]))
    assert enc(x).shape == (6, 32)
    net = D.BCPolicyNet(d=32, chunk=3)
    logits = net(x, x)
    assert logits.shape == (6, 3, D.NUM_ACTIONS)
    acts = torch.zeros(6, 3, dtype=torch.long)
    mask = torch.ones(6, 3, dtype=torch.bool)
    loss = D.bc_loss(net, x, x, acts, mask)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_bc_loss_masks_padded_chunk_steps(env):
    """Padding positions (mask False) contribute nothing: the masked loss equals the plain
    cross-entropy over the valid positions only, and the padded *targets* are irrelevant."""
    torch.manual_seed(0)
    net = D.BCPolicyNet(d=32, chunk=3)
    with torch.no_grad():
        net.head[-1].weight.mul_(30.0)                   # far from uniform, so per-position CEs differ a lot
    x = D.to_tensor(np.stack([env.render(c) for c in env.free_cells[:6]]))
    acts = torch.tensor([[1, 2, 3]] * 3 + [[4, 0, 2]] * 3)
    logits = net(x, x).detach()
    full = D.bc_loss(net, x, x, acts, torch.ones(6, 3, dtype=torch.bool))
    torch.testing.assert_close(full, F.cross_entropy(logits.reshape(-1, D.NUM_ACTIONS), acts.reshape(-1)))
    mask = torch.zeros(6, 3, dtype=torch.bool)
    mask[:, 0] = True
    mask[:2, 1] = True                                   # valid: step 0 everywhere, step 1 for two samples
    masked = D.bc_loss(net, x, x, acts, mask)
    expected = F.cross_entropy(logits[mask], acts[mask])
    torch.testing.assert_close(masked, expected)
    assert not torch.allclose(masked, full)
    acts2 = acts.clone()
    acts2[~mask] = (acts2[~mask] + 1) % D.NUM_ACTIONS   # change every padded target
    torch.testing.assert_close(D.bc_loss(net, x, x, acts2, mask), masked)


def test_chunk_policy_execution_pattern(env):
    calls = []

    def sampler(obs, goal):
        calls.append(1)
        return [1, 2, 3, 4]

    pol = D.ChunkPolicy(sampler, execute=2)
    pol.reset(env.render((0, 0)), env.render((1, 1)))
    acts = [pol.act(None) for _ in range(5)]
    assert acts == [1, 2, 1, 2, 1] and len(calls) == 3


# --------------------------------------------------------------------------- #
# §4 Decision Transformer
# --------------------------------------------------------------------------- #


def test_dt_forward_shape_and_causality(env):
    torch.manual_seed(0)
    model = D.DecisionTransformer(d=32, num_layers=2, num_heads=4, d_ff=64, context=5).eval()
    K = 5
    goal = D.to_tensor(env.render((7, 7))[None])
    states = D.to_tensor(np.stack([env.render(c) for c in env.free_cells[:K]])[None])
    rtg = -torch.arange(K, 0, -1).float()[None]
    acts = torch.tensor([[1, 2, 3, 4, 0]])
    ts = torch.arange(K)[None]
    out = model(goal, rtg, states, acts, ts)
    assert out.shape == (1, K, D.NUM_ACTIONS)
    # changing action_t or anything at t+1.. must not change the prediction at t
    acts2 = acts.clone()
    acts2[0, 2] = 4
    out2 = model(goal, rtg, states, acts2, ts)
    torch.testing.assert_close(out[0, :3], out2[0, :3])
    assert not torch.allclose(out[0, 3:], out2[0, 3:])
    rtg2 = rtg.clone()
    rtg2[0, 4] = -99
    out3 = model(goal, rtg2, states, acts, ts)
    torch.testing.assert_close(out[0, :4], out3[0, :4])
    assert not torch.allclose(out[0, 4], out3[0, 4])
    # the goal token is visible everywhere
    out4 = model(D.to_tensor(env.render((0, 0))[None]), rtg, states, acts, ts)
    assert not torch.allclose(out[0, 0], out4[0, 0])


def test_dt_logits_read_the_current_state(env):
    """The prediction at step t must depend on s_t (and, causally, so may every later step),
    while predictions at steps < t do not move. Reading logits off the wrong token of the
    [rtg, state, action] triple (e.g. the return token, which precedes s_t) fails this."""
    torch.manual_seed(0)
    model = D.DecisionTransformer(d=32, num_layers=2, num_heads=4, d_ff=64, context=5).eval()
    K = 5
    goal = D.to_tensor(env.render((7, 7))[None])
    cells = env.free_cells
    states = D.to_tensor(np.stack([env.render(c) for c in cells[:K]])[None])
    rtg = -torch.arange(K, 0, -1).float()[None]
    acts = torch.tensor([[1, 2, 3, 4, 0]])
    ts = torch.arange(K)[None]
    out = model(goal, rtg, states, acts, ts)
    states2 = states.clone()
    states2[0, 2] = D.to_tensor(env.render(cells[-1]))       # a different cell at step 2 only
    out2 = model(goal, rtg, states2, acts, ts)
    torch.testing.assert_close(out[0, :2], out2[0, :2])
    assert not torch.allclose(out[0, 2], out2[0, 2]), "logits_t must see state_t"
    assert all(not torch.allclose(out[0, t], out2[0, t]) for t in range(3, K))


def test_dt_loss_masks_padding(env):
    torch.manual_seed(0)
    model = D.DecisionTransformer(d=32, num_layers=1, num_heads=4, d_ff=64, context=4)
    K = 4
    goal = D.to_tensor(env.render((7, 7))[None])
    states = D.to_tensor(np.stack([env.render(c) for c in env.free_cells[:K]])[None])
    batch = {"goal": goal, "obs": states, "rtg": -torch.arange(K, 0, -1).float()[None],
             "actions": torch.tensor([[1, 2, 3, 4]]), "timesteps": torch.arange(K)[None],
             "mask": torch.tensor([[True, True, False, False]])}
    loss = D.dt_loss(model, batch)
    batch2 = dict(batch)
    batch2["actions"] = torch.tensor([[1, 2, 0, 0]])  # changing masked targets (and the inputs after them)
    loss2 = D.dt_loss(model, batch2)
    torch.testing.assert_close(loss, loss2)


def test_dt_policy_rtg_bookkeeping(env):
    torch.manual_seed(0)
    model = D.DecisionTransformer(d=32, num_layers=1, num_heads=4, d_ff=64, context=4)
    pol = D.DTPolicy(model, D.constant_target_rtg(-3.0), device="cpu")
    fed = []   # (rtg, actions, timesteps) the policy feeds the model at each step
    model.register_forward_pre_hook(lambda m, args: fed.append(tuple(a.clone() for a in (args[1], args[3], args[4]))))
    pol.reset(env.render((0, 0)), env.render((2, 2)))
    for _ in range(6):
        a = pol.act(env.render((0, 0)))
        assert 0 <= a < D.NUM_ACTIONS
    assert pol.rtgs == [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0]
    assert fed[0][2].tolist() == [[0]] and fed[0][1].tolist() == [[D.NUM_ACTIONS]]   # placeholder for the pending action
    # context 4: the window holds the last 4 steps, timesteps are window-relative 0..3, the
    # last action input is the placeholder, the rtg column is the matching slice of pol.rtgs
    assert fed[-1][2].tolist() == [[0, 1, 2, 3]], "timesteps must restart from 0 inside the window"
    assert fed[-1][1].tolist()[0][-1] == D.NUM_ACTIONS and fed[-1][1].shape == (1, 4)
    assert fed[-1][0].tolist() == [[-1.0, 0.0, 1.0, 2.0]]
    assert D.bfs_target_rtg(env, 1.0)(env.render((0, 0)), env.render((0, 3))) == -3


# --------------------------------------------------------------------------- #
# §5 flow-matching policy
# --------------------------------------------------------------------------- #


def test_flow_loss_and_sampler_shapes(env):
    torch.manual_seed(0)
    net = D.FlowPolicyNet(d=32, chunk=4, hidden=64)
    x = D.to_tensor(np.stack([env.render(c) for c in env.free_cells[:3]]))
    acts = torch.tensor([[1, 1, 2, 2], [3, 0, 0, 0], [4, 4, 4, 4]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    g = torch.Generator().manual_seed(0)
    loss = D.flow_loss(net, x, x, acts, mask, generator=g)
    assert torch.isfinite(loss) and loss.ndim == 0
    out = D.flow_sample(net, x, x, steps=4, generator=g)
    assert out.shape == (3, 4, D.NUM_ACTIONS)
    cont = D.actions_to_continuous(acts)
    assert cont.shape == (3, 4, D.NUM_ACTIONS) and cont.argmax(-1).equal(acts) and cont.min() == -1 and cont.max() == 1


def test_flow_sample_one_step_with_true_velocity_lands_on_x0():
    """Direction convention: the sampler steps *against* v ≈ ε − x0 from t=1 to t=0. A net
    returning ``x_t − x0`` (the velocity of the straight path, evaluated at x_t) brings one
    Euler step from ANY noise exactly to x0; integrating the other way gives 2·x1 − x0."""
    chunk, A = 2, D.NUM_ACTIONS
    x0 = D.actions_to_continuous(torch.tensor([[1, 4], [0, 2], [3, 3]]))

    class Oracle(torch.nn.Module):
        chunk = 2

        def forward(self, x_t, t, obs, goal):
            assert t.shape == (x_t.shape[0],) and torch.all(t == 1.0)   # a single step starts at t = 1
            return x_t - x0

    for seed in (0, 1, 2):
        out = D.flow_sample(Oracle(), torch.zeros(3), torch.zeros(3), steps=1, generator=torch.Generator().manual_seed(seed))
        assert out.shape == (3, chunk, A)
        torch.testing.assert_close(out, x0, atol=1e-5, rtol=0)


def test_flow_sample_starts_from_generator_noise():
    """A zero velocity field leaves the start point untouched, so the output *is* the initial
    noise: ``randn(N, chunk, A)`` drawn from ``generator`` (this pins the draw and its shape)."""

    class Zero(torch.nn.Module):
        chunk = 3

        def forward(self, x_t, t, obs, goal):
            return torch.zeros_like(x_t)

    out = D.flow_sample(Zero(), torch.zeros(2), torch.zeros(2), steps=4, generator=torch.Generator().manual_seed(11))
    torch.testing.assert_close(out, torch.randn(2, 3, D.NUM_ACTIONS, generator=torch.Generator().manual_seed(11)))


def test_flow_loss_is_zero_for_the_true_velocity_and_masks_padding():
    """Replays the documented draw order (ε = randn(x0.shape), then t = rand(N)) from the same
    seed, so the oracle knows ε and t: it checks it was handed x_t = (1 − t)·x0 + t·ε and returns
    the target ε − x0, for which the loss must be ~0. A flipped target (x0 − ε) or the reverse
    interpolation fails. Errors at masked chunk steps must not count."""
    acts = torch.tensor([[1, 4, 2], [0, 3, 3]])
    mask = torch.tensor([[True, True, True], [True, False, False]])
    x0 = D.actions_to_continuous(acts)
    g = torch.Generator().manual_seed(5)
    eps = torch.randn(x0.shape, generator=g)
    t = torch.rand(2, generator=g)
    seen = {}

    class Oracle(torch.nn.Module):
        def __init__(self, bad_step=None):
            super().__init__()
            self.bad_step = bad_step

        def forward(self, x_t, t_in, obs, goal):
            seen["t"], seen["x_t"] = t_in.clone(), x_t.clone()
            v = eps - x0
            if self.bad_step is not None:            # a deliberately wrong velocity at one chunk step of sample 1
                v = v.clone()
                v[1, self.bad_step] += 10.0
            return v

    loss = D.flow_loss(Oracle(), torch.zeros(2), torch.zeros(2), acts, mask, generator=torch.Generator().manual_seed(5))
    torch.testing.assert_close(seen["t"], t)
    torch.testing.assert_close(seen["x_t"], (1 - t)[:, None, None] * x0 + t[:, None, None] * eps)
    assert loss.item() < 1e-10, loss.item()
    masked_err = D.flow_loss(Oracle(bad_step=2), torch.zeros(2), torch.zeros(2), acts, mask, generator=torch.Generator().manual_seed(5))
    assert masked_err.item() < 1e-10, "an error at a padded chunk step must not contribute"
    valid_err = D.flow_loss(Oracle(bad_step=0), torch.zeros(2), torch.zeros(2), acts, mask, generator=torch.Generator().manual_seed(5))
    assert valid_err.item() > 1.0


# --------------------------------------------------------------------------- #
# §6 planning
# --------------------------------------------------------------------------- #


def test_oracle_world_model_dynamics(env):
    wm = D.OracleWorldModel(env)
    z = wm.encode(np.stack([env.render((0, 0)), env.render((3, 4))]))
    assert z.shape == (2, 8)
    z2 = wm.predict(z, torch.tensor([BlockWorld.RIGHT, BlockWorld.STAY]))
    assert torch.allclose(z2[0], wm.encode(env.render((0, 1))[None])[0]) and torch.allclose(z2[1], z[1])
    # MDS latent: Euclidean distance tracks BFS distance (rank correlation), coords do not across walls
    a, b, c = (1, 2), (1, 4), (4, 2)   # (1,2)->(1,4) is blocked by the wall at (1,3): 4 steps, not 2

    def dist(m, p, q):
        return float(((m.encode(env.render(p)[None]) - m.encode(env.render(q)[None])) ** 2).sum().sqrt())

    coords = D.OracleWorldModel(env, latent="coords")
    assert dist(coords, a, b) < dist(coords, a, c)          # looks close on the grid...
    assert len(env.shortest_path(a, b)) > len(env.shortest_path(a, c))  # ...but is far to walk
    assert dist(wm, a, b) > dist(wm, a, c)                  # MDS latent knows


def test_cem_finds_optimal_plan_with_oracle_model(env):
    wm = D.OracleWorldModel(env)
    g = torch.Generator().manual_seed(0)
    for start, goal in [((0, 0), (0, 3)), ((7, 0), (4, 4)), ((0, 7), (3, 7))]:
        plan = D.cem_plan(wm, wm.encode(env.render(start)[None]), wm.encode(env.render(goal)[None]),
                          horizon=8, num_samples=256, elites=32, iters=6, generator=g)
        assert goal in env.rollout(start, plan), (start, goal, plan)


def test_mpc_policy_with_oracle_model_matches_bfs(env):
    wm = D.OracleWorldModel(env, latent="mds")
    pairs = D.eval_pairs(env, 15, seed=3)
    pairs = [(s, g) for s, g in pairs if len(env.shortest_path(s, g)) <= 6][:8]   # capped: a few seconds on CPU
    assert len(pairs) >= 5
    res = D.evaluate_policy(D.MPCPolicy(wm, horizon=7, execute=1, seed=0, num_samples=256, elites=32, iters=6), env, pairs)
    assert res.success_rate == 1.0


def test_latent_probe_separates_plannable_latents(env):
    """Perfect dynamics everywhere, so one_step_acc == 1; only the geometry differs."""
    probes = {lat: D.latent_probe(D.OracleWorldModel(env, latent=lat), env, num_goals=3) for lat in ("mds", "coords", "onehot")}
    assert all(p["one_step_acc"] == 1.0 for p in probes.values())
    assert probes["mds"]["distance_corr"] > 0.9
    assert probes["mds"]["distance_corr"] > probes["coords"]["distance_corr"] > probes["onehot"]["distance_corr"]
    assert probes["onehot"]["distance_corr"] < 0.5    # flat cost: nothing to descend


def test_latent_dynamics_model_shapes(env):
    wm = D.LatentDynamicsModel(d=16)
    obs = D.to_tensor(np.stack([env.render((0, 0)), env.render((1, 1))]))
    loss, parts = wm.loss(obs, torch.tensor([1, 2]), obs)
    assert torch.isfinite(loss) and set(parts) == {"recon", "latent"}
    z = wm.encode(np.stack([env.render((0, 0))]))
    assert z.shape == (1, 16) and wm.predict(z, torch.tensor([0])).shape == (1, 16)
    assert wm.decode(z).shape == (1, 3, 64, 64)


def test_latent_dynamics_model_learns_one_step_dynamics(env):
    """~600 CPU steps (about 20 s) on 100 random-walk episodes: the learned latent's one-step
    nearest-neighbour accuracy must clear 0.5. The 'predict z' = z' model scores 0.42 on this
    grid (STAY plus wall bumps), so anything above it means the dynamics were learned."""
    eps = D.collect_episodes(env, num=100, horizon=16, expert_prob=0.0)
    losses = []
    wm = D.train_world_model(eps, "cpu", steps=600, batch_size=128, d=64, lr=1e-3, seed=0,
                             log=lambda m: losses.append(float(m.split("loss ")[1].split()[0])))
    assert losses[-1] < losses[0]
    probe = D.latent_probe(wm, env, num_goals=2)
    assert probe["one_step_acc"] > 0.5, probe


def test_load_jepa_world_model_is_optional(tmp_path):
    assert D.load_jepa_world_model(str(tmp_path / "missing.pt")) is None


# --------------------------------------------------------------------------- #
# GPU: train for real (small) and beat random
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_tiny_training_beats_random(env):
    """Half a minute of GPU time on 300 mixed episodes: BC and DT both clearly beat random
    (reference: random 0.08, BC 0.5-0.6, DT 0.5-0.6 after 400 steps) and the DT loss is well
    below uniform. The full comparison in modules/08_decision/results.md is the real measurement."""
    dev = "cuda"
    rng = np.random.default_rng(0)
    eps = D.collect_episodes(env, num=300, horizon=12, expert_prob=0.7)
    data = D.relabel_hindsight(eps, rng, segments_per_episode=3, max_len=10)
    pairs = D.eval_pairs(env, 60, seed=5)
    rnd = D.evaluate_policy(D.RandomPolicy(0), env, pairs).success_rate
    bc = D.train_bc(data, chunk=1, device=dev, steps=400)
    bc_sr = D.evaluate_policy(D.ChunkPolicy(D.make_bc_sampler(bc, dev), 1), env, pairs).success_rate
    assert bc_sr > rnd + 0.2, (bc_sr, rnd)
    losses = []
    dt = D.train_dt(data, device=dev, steps=400, d=64, num_layers=2, num_heads=4, d_ff=128,
                    log=lambda m: losses.append(float(m.split("loss ")[1])))
    assert losses and losses[-1] < 1.2, losses  # uniform over 5 actions would be ln 5 = 1.61
    dt_sr = D.evaluate_policy(D.DTPolicy(dt, D.bfs_target_rtg(env, 1.0), dev), env, pairs).success_rate
    assert dt_sr > rnd + 0.2, (dt_sr, rnd)
