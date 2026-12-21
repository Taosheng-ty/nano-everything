"""Tests for the JEPA world-model tutorial (modules/07_jepa/README.md).

Run:  JEPA_IMPL=reference python -m pytest modules/07_jepa/test_jepa.py -q      (default)
      JEPA_IMPL=skeleton  python -m pytest modules/07_jepa/test_jepa.py -q
All tests run on CPU in well under a minute.

One handout section == one ``-k`` filter (the comment above each block is the filter the
handout uses); a filter must select exactly that section's tests and nothing else.
"""

from __future__ import annotations

import importlib
import os

import numpy as np
import pytest
import torch

from nano_everything.core.blockworld import BlockWorld

IMPL = os.environ.get("JEPA_IMPL", "reference")
J = importlib.import_module(f"nano_everything.jepa.{IMPL}")


@pytest.fixture(scope="module")
def env():
    return BlockWorld(seed=0, draw_goal=True)


@pytest.fixture(scope="module")
def frames(env):
    f, a, p, g = env.random_trajectories(num=16, horizon=3)
    return torch.from_numpy(f), torch.from_numpy(a), torch.from_numpy(p)


# fixed masks for the §2c tests, so they do not depend on §2b's sampler
CTX_IDX = torch.arange(0, 40)
TGT_LIST = [torch.tensor([50, 51]), torch.tensor([60, 61, 62])]


# ================================================================ §1  -k patchify
def test_patchify_roundtrip_and_order(frames):
    x = frames[0][:, 0]  # (16, 3, 64, 64) uint8
    p = J.patchify(x)
    assert p.shape == (16, 64, 192) and p.min() >= -1 and p.max() <= 1
    back = J.unpatchify(p)
    torch.testing.assert_close(back, x.float() / 127.5 - 1)
    # patch i covers grid cell (i // 8, i % 8)
    img = torch.zeros(1, 3, 64, 64)
    img[:, :, 8:16, 24:32] = 1.0  # row 1, col 3 -> patch 11
    assert J.patchify(img)[0].abs().sum(-1).nonzero().item() == 11
    assert torch.equal(J.grid_positions()[11], torch.tensor([1, 3]))


# ================================================================ §2a  -k "rope or encoder"
def test_multi_axis_rope_reduces_to_1d_and_is_relative():
    from nano_everything.core.modules import RotaryPositionalEmbedding
    torch.manual_seed(0)
    x = torch.randn(2, 3, 10, 16)
    pos = torch.arange(10)
    one = J.MultiAxisRoPE(16, (32,))
    ref = RotaryPositionalEmbedding(10000.0, 16, 32)
    torch.testing.assert_close(one(x, pos[:, None]), ref(x, pos))
    two = J.MultiAxisRoPE(16, (8, 8))
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    pa, pb = torch.tensor([[1, 2]]), torch.tensor([[3, 6]])
    shift = torch.tensor([[2, 1]])
    s1 = (two(q, pa) * two(k, pb)).sum()
    s2 = (two(q, pa + shift) * two(k, pb + shift)).sum()
    torch.testing.assert_close(s1, s2)
    s3 = (two(q, pa) * two(k, pb + torch.tensor([[1, 0]]))).sum()
    assert not torch.allclose(s1, s3)


def test_vit_encoder_subset_matches_full_when_all_indices(frames):
    torch.manual_seed(0)
    enc = J.ViTEncoder(d_model=32, num_layers=2, num_heads=4)
    p = J.patchify(frames[0][:4, 0])
    full = enc(p)
    assert full.shape == (4, 64, 32)
    torch.testing.assert_close(enc(p, torch.arange(64)), full)
    sub = enc(p, torch.tensor([3, 17, 40]))
    assert sub.shape == (4, 3, 32)
    # a permutation of the index set gives the same latents (RoPE is position-, not order-based)
    perm = torch.tensor([40, 3, 17])
    torch.testing.assert_close(enc(p, perm)[:, [1, 2, 0]], sub, rtol=1e-4, atol=1e-5)


# ================================================================ §2b  -k block_mask
def test_block_masks_are_disjoint_and_sized():
    rng = np.random.default_rng(0)
    context_is_a_block = False
    for _ in range(50):
        ctx, tgts = J.sample_masks(rng)
        assert len(tgts) == 4 and all(len(t) >= 1 for t in tgts)
        allt = torch.cat(tgts)
        assert not set(ctx.tolist()) & set(allt.tolist())
        assert len(ctx) >= 8 and ctx.max() < 64 and allt.max() < 64
        assert torch.equal(ctx, ctx.sort().values)
        # the context is a sampled block minus the targets, not "every non-target patch"
        context_is_a_block |= len(ctx) < 64 - len(allt.unique())
    assert context_is_a_block


# ================================================================ §2c  -k "predictor or ema or ijepa_loss"
def test_predictor_output_depends_on_target_position(frames):
    torch.manual_seed(0)
    enc = J.ViTEncoder(d_model=32, num_layers=1, num_heads=4)
    pred = J.Predictor(d_model=32, d_pred=16, num_layers=1, num_heads=4)
    p = J.patchify(frames[0][:2, 0])
    ctx = torch.arange(0, 40)
    zc = enc(p, ctx)
    a = pred(zc, ctx, torch.tensor([50, 51]))
    b = pred(zc, ctx, torch.tensor([60, 61]))
    assert a.shape == (2, 2, 32) and not torch.allclose(a, b)


def test_predictor_with_no_layers_returns_mask_token_at_target_slice():
    """Pins the contract: the output is the *target* slice (mask tokens), not the context
    slice, and the mask token is what gets projected out."""
    torch.manual_seed(0)
    pred = J.Predictor(d_model=32, d_pred=16, num_layers=0, num_heads=4)
    zc = torch.randn(2, 40, 32)
    ctx, tgt = torch.arange(40), torch.tensor([50, 51, 62])
    out = pred(zc, ctx, tgt)
    assert out.shape == (2, 3, 32)
    expected = pred.out(pred.ln(pred.mask_token))  # (32,)
    torch.testing.assert_close(out, expected.expand(2, 3, 32))
    # with no layers the context content cannot reach the output...
    torch.testing.assert_close(pred(torch.randn(2, 40, 32), ctx, tgt), out)
    # ...but the mask token does
    with torch.no_grad():
        pred.mask_token.add_(1.0)
    assert not torch.allclose(pred(zc, ctx, tgt), out)


def test_ema_schedule_and_update():
    assert J.ema_momentum(0, 100) == pytest.approx(0.996)
    assert J.ema_momentum(99, 100) == pytest.approx(1.0)
    assert 0.996 < J.ema_momentum(50, 100) < 1.0
    a, b = torch.nn.Linear(3, 3), torch.nn.Linear(3, 3)
    wa, wb = a.weight.clone(), b.weight.clone()
    J.ema_update(a, b, 0.9)
    torch.testing.assert_close(a.weight, 0.9 * wa + 0.1 * wb)


def test_ijepa_loss_stopgrad_and_grads(frames):
    torch.manual_seed(0)
    m = J.IJEPA(d_model=32, num_layers=1, num_heads=4, d_pred=16, pred_layers=1)
    p = J.patchify(frames[0][:4, 0])
    loss = m.loss(p, CTX_IDX, TGT_LIST)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(q.grad is None for q in m.target_encoder.parameters())
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in m.context_encoder.parameters())
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in m.predictor.parameters())
    before = [q.clone() for q in m.target_encoder.parameters()]
    with torch.no_grad():
        for q in m.context_encoder.parameters():
            q.add_(1.0)
    m.ema_step(0.5)
    for b, q in zip(before, m.target_encoder.parameters()):
        torch.testing.assert_close(q, b + 0.5)


def test_ijepa_loss_normalizes_targets_and_stops_their_gradient(frames):
    """(a) targets are LayerNorm-ed per token: scaling the target encoder's output must not
    change the loss. (b) the stop-gradient is a real ``no_grad``, not just frozen
    parameters: even with trainable target parameters the loss must not reach them."""
    torch.manual_seed(0)
    m = J.IJEPA(d_model=32, num_layers=1, num_heads=4, d_pred=16, pred_layers=1)
    p = J.patchify(frames[0][:4, 0])
    base = m.loss(p, CTX_IDX, TGT_LIST)
    with torch.no_grad():
        m.target_encoder.ln_final.weight.mul_(3.0)  # scales every target latent by 3
    torch.testing.assert_close(m.loss(p, CTX_IDX, TGT_LIST), base, rtol=1e-3, atol=1e-5)
    for q in m.target_encoder.parameters():
        q.requires_grad_(True)
    m.loss(p, CTX_IDX, TGT_LIST).backward()
    assert all(q.grad is None for q in m.target_encoder.parameters())
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in m.context_encoder.parameters())


# ================================================================ §3  -k collapse
def _train_small(frames, use_stopgrad, steps=120, seed=0):
    torch.manual_seed(seed)
    m = J.IJEPA(d_model=32, num_layers=1, num_heads=4, d_pred=16, pred_layers=1)
    opt = torch.optim.AdamW(list(m.context_encoder.parameters()) + list(m.predictor.parameters()), lr=3e-3)
    rng = np.random.default_rng(seed)
    x = J.patchify(frames.flatten(0, 1))
    for step in range(steps):
        idx = torch.randint(0, x.shape[0], (32,))
        ctx, tgts = J.sample_masks(rng)
        loss = m.loss(x[idx], ctx, tgts, use_stopgrad=use_stopgrad)
        opt.zero_grad()
        loss.backward()
        opt.step()
        m.ema_step(J.ema_momentum(step, steps, 0.99, 1.0))
    with torch.no_grad():
        return m.representation(frames.flatten(0, 1)) if use_stopgrad else m.context_encoder(x)


def test_without_stopgrad_the_latents_collapse(frames):
    f = frames[0]
    z_good = _train_small(f, use_stopgrad=True)
    z_bad = _train_small(f, use_stopgrad=False)
    var_good, var_bad = J.per_dim_variance(z_good).mean(), J.per_dim_variance(z_bad).mean()
    rank_good, rank_bad = J.effective_rank(z_good), J.effective_rank(z_bad)
    assert var_bad < 0.2 * var_good, (var_bad, var_good)
    assert rank_bad < rank_good, (rank_bad, rank_good)
    assert J.effective_rank(torch.ones(50, 8)) == pytest.approx(1.0, abs=0.05)
    assert J.effective_rank(torch.randn(500, 8)) > 7.5


# ================================================================ §4  -k vjepa
def test_vjepa_tube_masks_extend_the_spatial_mask_through_time():
    rng = np.random.default_rng(1)
    for _ in range(20):
        ctx, tgts = J.sample_tube_masks(rng, num_t=2)
        assert ctx.max() < 128 and all(t.max() < 128 for t in tgts)
        # the same spatial cells are visible in both time steps (a tube, not a per-frame mask)
        assert (ctx >= 64).sum() == (ctx < 64).sum()
        assert set((ctx[ctx >= 64] - 64).tolist()) == set(ctx[ctx < 64].tolist())
        for t in tgts:
            assert set((t[t >= 64] - 64).tolist()) == set(t[t < 64].tolist())
        assert not set(ctx.tolist()) & set(torch.cat(tgts).tolist())


def test_vjepa_tubelets_and_forward(frames):
    clips = frames[0]  # (16, 4, 3, 64, 64)
    t = J.tubelets(clips, 2)
    assert t.shape == (16, 2 * 64, 2 * 192)
    pos = J.video_positions(2)
    assert pos.shape == (128, 3) and torch.equal(pos[64], torch.tensor([1, 0, 0]))
    m = J.VJEPA(num_frames=4, t_patch=2, num_layers=1, pred_layers=1)
    ctx, tgts = J.sample_tube_masks(np.random.default_rng(0), num_t=2)
    loss = m.loss(t[:2], ctx, tgts)
    assert torch.isfinite(loss)
    assert m.representation(clips[:2]).shape[1] == 128


# ================================================================ §5  -k "dynamics or normalized_delta"
def test_dynamics_forward_and_rollout_shapes(frames):
    torch.manual_seed(0)
    dyn = J.ActionPredictor(d_model=32, num_layers=1, num_heads=4)
    z = torch.randn(3, 64, 32)
    a = torch.tensor([0, 1, 4])
    assert dyn(z, a).shape == (3, 64, 32)
    roll = dyn.rollout(z, torch.randint(0, 5, (3, 6)))
    assert roll.shape == (3, 6, 64, 32)
    assert not torch.allclose(dyn(z, torch.tensor([1, 1, 1])), dyn(z, torch.tensor([2, 2, 2])))
    pix = J.PixelDynamics(d_model=32, num_layers=1, num_heads=4)
    p = J.patchify(frames[0][:3, 0])
    assert pix(p, a).shape == p.shape and pix.rollout(p, torch.zeros(3, 2, dtype=torch.long)).shape == (3, 2, 64, 192)


def test_dynamics_rollout_feeds_predictions_back():
    """Free-running means step t conditions on the prediction at t-1, not on z0."""
    torch.manual_seed(0)
    dyn = J.ActionPredictor(d_model=32, num_layers=1, num_heads=4)
    z0 = torch.randn(2, 64, 32)
    acts = torch.tensor([[1, 2, 3], [4, 0, 1]])
    with torch.no_grad():
        roll = dyn.rollout(z0, acts)
        torch.testing.assert_close(roll[:, 0], dyn(z0, acts[:, 0]))
        torch.testing.assert_close(roll[:, 1], dyn(roll[:, 0], acts[:, 1]))
        torch.testing.assert_close(roll[:, 2], dyn(roll[:, 1], acts[:, 2]))
        assert not torch.allclose(roll[:, 1], dyn(z0, acts[:, 1]))


def test_normalized_delta_loss_is_O1_on_identity():
    """Predicting 'nothing changes' (ẑ_{t+1} = z_t) must score exactly 1, a perfect
    prediction 0, and the value must not depend on the overall scale of the latents."""
    torch.manual_seed(0)
    prev = torch.randn(8, 64, 16)
    target = prev + 0.05 * torch.randn(8, 64, 16)  # small changes, as in a mostly static frame
    assert J.normalized_delta_loss(prev, target, prev).item() == pytest.approx(1.0, rel=1e-5)
    assert J.normalized_delta_loss(target, target, prev).item() == pytest.approx(0.0, abs=1e-8)
    pred = prev + 0.5 * (target - prev)  # halfway there -> a quarter of the squared error
    assert J.normalized_delta_loss(pred, target, prev).item() == pytest.approx(0.25, rel=1e-4)
    scaled = J.normalized_delta_loss(100 * pred, 100 * target, 100 * prev).item()
    assert scaled == pytest.approx(0.25, rel=1e-4)


# ================================================================ §5b (optional)  -k block_causal
def _bc_model(seed=0):
    torch.manual_seed(seed)
    return J.BlockCausalPredictor(d_model=32, d_pred=24, num_layers=1, num_heads=2, window=3).eval()


def test_block_causal_mask_limits_attention_to_past_frames():
    """V-JEPA 2-AC layout: a frame's tokens see every token of their own frame (action
    token included) and of earlier frames, and nothing later. Catches a missing mask (future
    leaks backwards) and a token-level causal mask (a patch could not see the patches to
    its right in the same frame)."""
    m = J.block_causal_mask(2, 3)
    assert m.dtype == torch.bool and m.shape == (6, 6)
    assert torch.equal(m.int(), torch.tensor([[1, 1, 1, 0, 0, 0]] * 3 + [[1, 1, 1, 1, 1, 1]] * 3))
    model = _bc_model()
    z, a = torch.randn(2, 3, 64, 32), torch.tensor([[1, 2, 3], [4, 0, 1]])
    with torch.no_grad():
        out = model(z, a)
        assert out.shape == (2, 3, 64, 32)
        # (a) nothing flows backwards in time: change frame 2 (latents and action), frames 0, 1 unchanged
        z2, a2 = z.clone(), a.clone()
        z2[:, 2] += torch.randn(2, 64, 32)
        a2[:, 2] = (a[:, 2] + 1) % 5
        out2 = model(z2, a2)
        torch.testing.assert_close(out2[:, :2], out[:, :2])
        assert not torch.allclose(out2[:, 2], out[:, 2])
        # (b) history flows forwards: change frame 0, the prediction at frame 1 changes
        z0 = z.clone()
        z0[:, 0] += torch.randn(2, 64, 32)
        assert not torch.allclose(model(z0, a)[:, 1], out[:, 1])
        # (c) full attention inside a frame: perturb only patch 60 of frame 1, patch 5 of frame 1 moves
        z1 = z.clone()
        z1[:, 1, 60] += 3.0
        assert not torch.allclose(model(z1, a)[:, 1, 5], out[:, 1, 5])
        # (d) the action token of frame 1 reaches frame 1 but not frame 0
        a1 = a.clone()
        a1[:, 1] = (a[:, 1] + 2) % 5
        out_a = model(z, a1)
        torch.testing.assert_close(out_a[:, 0], out[:, 0])
        assert not torch.allclose(out_a[:, 1], out[:, 1])
        # a 1-frame sequence is legal (that is how a rollout starts)
        assert model(z[:, :1], a[:, :1]).shape == (2, 1, 64, 32)


def test_block_causal_rollout_feeds_predictions_back():
    """Free-running: step t runs the model on [z0, ẑ_1, .., ẑ_t] (last ``window`` frames) and
    keeps the last frame's prediction; it never sees a true later frame and never re-uses
    z0 as the current frame."""
    model = _bc_model()
    z0, acts = torch.randn(2, 64, 32), torch.tensor([[1, 2, 3, 4], [4, 0, 1, 2]])
    with torch.no_grad():
        roll = model.rollout(z0, acts)
        assert roll.shape == (2, 4, 64, 32)
        torch.testing.assert_close(roll[:, 0], model(z0[:, None], acts[:, :1])[:, 0])
        h2 = torch.stack([z0, roll[:, 0]], dim=1)
        torch.testing.assert_close(roll[:, 1], model(h2, acts[:, :2])[:, 1])
        h3 = torch.stack([z0, roll[:, 0], roll[:, 1]], dim=1)
        torch.testing.assert_close(roll[:, 2], model(h3, acts[:, :3])[:, 2])
        # window = 3: step 3 sees the last three frames and the matching actions, z0 has dropped out
        h4 = torch.stack([roll[:, 0], roll[:, 1], roll[:, 2]], dim=1)
        torch.testing.assert_close(roll[:, 3], model(h4, acts[:, 1:4])[:, 2])
        # feeding z0 back instead of the prediction gives something else
        assert not torch.allclose(roll[:, 1], model(torch.stack([z0, z0], dim=1), acts[:, :2])[:, 1])
        # the §6 planner can drive it through the ``rollout`` hook
        plan = J.cem_plan(None, z0[:1], roll[:1, -1], horizon=4, iters=2, pop=16, elite=4,
                          generator=torch.Generator().manual_seed(0), rollout=model.rollout)
        assert plan.shape == (4,)


# ================================================================ §6  -k "probe or cem or temporal"
def test_position_probe_recovers_position_from_oracle_latents(env):
    encode, _ = J.oracle_world_model(env)
    f, a, pos, g = env.random_trajectories(num=40, horizon=2)
    z = encode(f[:, 0])
    assert z.shape == (40, 64, 1)
    probe = J.PositionProbe().fit(z, torch.from_numpy(pos[:, 0]))
    assert probe.accuracy(z, torch.from_numpy(pos[:, 0])) == 1.0
    noisy = z + 0.1 * torch.randn_like(z)
    assert probe.accuracy(noisy, torch.from_numpy(pos[:, 0])) == 1.0
    # a richer latent: random per-token features plus an agent-dependent direction
    torch.manual_seed(0)
    d = torch.randn(16)
    rich = torch.randn(40, 64, 16) * 0.3 + z * d
    probe = J.PositionProbe().fit(rich[:30], torch.from_numpy(pos[:30, 0]))
    assert probe.accuracy(rich[30:], torch.from_numpy(pos[30:, 0])) == 1.0


def test_temporal_distance_head_and_costs(env):
    torch.manual_seed(0)
    head = J.TemporalDistance(d_model=4, num_tokens=64, d_tok=4, max_gap=3)
    za, zb = torch.randn(5, 64, 4), torch.randn(5, 64, 4)
    assert head.logits(za, zb).shape == (5, 4)
    loss = head.loss(za, zb, torch.tensor([0, 1, 2, 3, 9]))  # 9 is clamped to max_gap
    assert torch.isfinite(loss)
    d = head.distance(za, zb)
    assert d.shape == (5,) and (d >= 0).all() and (d <= 3).all()
    traj = torch.randn(7, 6, 64, 4)
    goal = traj[3, 2:3]  # population member 3 passes exactly through the goal at step 2
    assert J.final_l2_cost(traj, goal).shape == (7,)
    assert J.min_l2_cost(traj, goal).argmin() == 3 and J.min_l2_cost(traj, goal)[3] == 0
    assert J.temporal_distance_cost(head)(traj, goal).shape == (7,)


def test_cem_refits_the_action_distribution_on_a_needle_cost():
    """A separable cost (Hamming distance to one target sequence) over 5^6 = 15625 candidates
    with exactly one zero. CEM with 8 iterations x 64 samples must find it every time,
    because the elite refit sharpens each step's categorical; random shooting with the same
    512 samples hits the needle with probability about 3 %."""
    horizon, target = 6, torch.tensor([1, 3, 0, 4, 2, 2])

    def predict(z, a):  # z: (B, horizon + 1, 1); z[:, 0] counts steps, z[:, 1 + t] stores a_t + 1
        t = int(z[0, 0, 0])
        out = z.clone()
        out[:, 1 + t, 0] = a.float() + 1
        out[:, 0, 0] += 1
        return out

    def hamming(z_traj, z_goal):
        return (z_traj[:, -1, 1:, 0] != z_goal[0, 1:, 0]).float().sum(1)

    z0 = torch.zeros(1, horizon + 1, 1)
    zg = torch.cat([torch.zeros(1), target.float() + 1])[None, :, None]
    for seed in range(3):
        g = torch.Generator().manual_seed(seed)
        plan = J.cem_plan(predict, z0, zg, horizon=horizon, num_actions=5, iters=8, pop=64, elite=8,
                          generator=g, cost_fn=hamming)
        assert plan.shape == (horizon,) and torch.equal(plan, target), (seed, plan)


def test_cem_cost_geometry_with_oracle_world_model(env):
    """With a perfect world model, CEM under an oracle steps-to-go cost succeeds on at least
    90 % of goals 3..6 steps away; under a flat final-state L2 on one-hot latents it is a
    haystack search that still usually succeeds (7..11 of 12 over seeds) but never beats
    the monotone cost — the lesson of §6 is that the cost's geometry sets the ceiling."""
    encode, predict = J.oracle_world_model(env)
    n = env.size
    # BFS distance table between all cells (unreachable/wall -> large)
    table = torch.full((n * n, n * n), 99.0)
    for s_ in env.free_cells:
        for g_ in env.free_cells:
            table[s_[0] * n + s_[1], g_[0] * n + g_[1]] = len(env.shortest_path(s_, g_))

    def oracle_distance_cost(z_traj, z_goal):
        last = z_traj[:, -1, :, 0].argmax(1)
        goal = z_goal[0, :, 0].argmax()
        return table[last, goal]

    rng = np.random.default_rng(0)
    g = torch.Generator().manual_seed(0)
    results = {"l2": 0, "monotone": 0, "random": 0}
    trials = 12
    done = 0
    while done < trials:
        start = env.free_cells[rng.integers(len(env.free_cells))]
        goal = env.free_cells[rng.integers(len(env.free_cells))]
        if not 3 <= len(env.shortest_path(start, goal)) <= 6:
            continue
        done += 1
        z0, zg = encode(env.render(start)[None]), encode(env.render(goal)[None])
        for name, cost in (("l2", J.final_l2_cost), ("monotone", oracle_distance_cost)):
            plan = J.cem_plan(predict, z0, zg, horizon=6, iters=5, pop=128, elite=16, generator=g, cost_fn=cost)
            results[name] += env.rollout(start, plan.tolist())[-1] == goal
        rand = torch.randint(0, 5, (6,), generator=g).tolist()
        results["random"] += env.rollout(start, rand)[-1] == goal
    assert results["monotone"] >= 0.9 * trials, results
    assert results["monotone"] >= results["l2"] >= 0.5 * trials, results
    assert results["l2"] > results["random"], results


# ================================================================ §7  -k save_load
def test_world_model_save_load_roundtrip(tmp_path, frames):
    torch.manual_seed(0)
    cfg = J.WorldModelConfig(d_model=32, num_layers=1, num_heads=4, dyn_layers=1, extra={"run": "unit-test"})
    wm = J.WorldModel(cfg, J.ViTEncoder(32, 1, 4), J.ActionPredictor(32, 1, 4)).eval()
    path = str(tmp_path / "ckpt" / "wm.pt")  # parent directory does not exist yet
    wm.save(path)
    # the on-disk contract Module 8 reads: three keys, a plain config dict, two state dicts
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert set(ck) == {"config", "encoder", "dynamics"}
    assert ck["config"]["d_model"] == 32 and ck["config"]["extra"] == {"run": "unit-test"}
    assert set(ck["encoder"]) == set(wm.encoder.state_dict()) and set(ck["dynamics"]) == set(wm.dynamics.state_dict())
    wm2 = J.load_world_model(path)
    assert isinstance(wm2, J.WorldModel) and wm2.cfg == cfg and not wm2.training
    x = frames[0][:2, 0]
    z, z2 = wm.encode(x), wm2.encode(x)
    torch.testing.assert_close(z, z2)
    a = torch.tensor([1, 4])
    torch.testing.assert_close(wm.predict(z, a), wm2.predict(z2, a))
    assert wm2.rollout(z, torch.tensor([[1, 2], [3, 4]])).shape == (2, 2, 64, 32)
    assert all(not p.requires_grad for p in wm2.encoder.parameters())
    # a checkpoint written by hand in the contract format must load too (no pickled modules)
    enc3, dyn3 = J.ViTEncoder(32, 1, 4), J.ActionPredictor(32, 1, 4)
    torch.save({"config": {**ck["config"], "extra": {}}, "encoder": enc3.state_dict(), "dynamics": dyn3.state_dict()},
               tmp_path / "hand.pt")
    wm3 = J.load_world_model(str(tmp_path / "hand.pt"))
    torch.testing.assert_close(wm3.encode(x), J.WorldModel(cfg, enc3, dyn3).encode(x))
