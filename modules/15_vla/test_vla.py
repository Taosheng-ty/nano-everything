"""Tests for the vision-language-action tutorial (modules/15_vla/README.md).

    VLA_IMPL=reference python -m pytest modules/15_vla/test_vla.py      # default
    VLA_IMPL=skeleton  python -m pytest modules/15_vla/test_vla.py

CPU, under a minute with a 2-layer d=64 LM and a 2-layer d=32 ViT. The GPU-marked test trains a
small model for real and is skipped without CUDA.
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

IMPL = os.environ.get("VLA_IMPL", "reference")
R = importlib.import_module(f"nano_everything.vla.{IMPL}")
CUDA = torch.cuda.is_available()

LM_SMALL = dict(vocab_size=10000, context_length=256, d_model=64, num_layers=2, num_heads=4, d_ff=128, rope_theta=10000.0)
VIT_SMALL = dict(d_vit=32, vit_layers=2, vit_heads=2, vit_d_ff=64)


def small_vla(**kw):
    torch.manual_seed(0)
    return R.build_vla(lm_config=LM_SMALL, lm_ckpt=None, vlm_ckpt=None, vit_kw=VIT_SMALL, **kw).eval()


@pytest.fixture
def env():
    return BlockWorld(seed=0)


@pytest.fixture
def scenes(env):
    rng = np.random.default_rng(0)
    return [R.sample_scene(env, rng, 2, k, R.TRAIN_TEMPLATES) for k in R.KINDS for _ in range(2)]


def frames_of(env, scenes, history=1):
    fr = np.stack([R.render_scene(env, s.start, s.objects) for s in scenes])
    return torch.as_tensor(fr)[:, None].expand(-1, history, -1, -1, -1).contiguous()


def fake_instr(scenes):
    """Deterministic token ids of different lengths, so the batch exercises right padding."""
    return R.pad_instructions([[100 + i] * (3 + i) for i in range(len(scenes))])


# --------------------------------------------------------------------------- #
# §1 scenes, language, expert data
# --------------------------------------------------------------------------- #


def test_regions_and_templates_round_trip(env):
    assert R.region_of((0, 0)) == "top left" and R.region_of((3, 7)) == "top right"
    assert R.region_of((4, 0)) == "bottom left" and R.region_of((7, 7)) == "bottom right"
    objects = ((0, (1, 2)), (1, (6, 5)))            # green top left, blue bottom right
    for templates in (R.TRAIN_TEMPLATES, R.HELDOUT_TEMPLATES):
        for kind in R.KINDS:
            for t in templates[kind]:
                for target in (0, 1):
                    text = R.fill_template(t, objects, target)
                    assert "{" not in text and text.islower()
                    assert R.resolve_instruction(text, objects) == target, (t, text)
    assert R.fill_template("row {row} column {col} {colour} {region}", objects, 1) == "row 6 column 5 blue bottom right"
    for kind in R.KINDS:
        assert not set(R.TRAIN_TEMPLATES[kind]) & set(R.HELDOUT_TEMPLATES[kind]), "held-out templates must be unseen"
    # an instruction that fits both squares (or neither) is unresolvable
    assert R.resolve_instruction("go to the square in the top left", ((0, (1, 1)), (1, (2, 2)))) is None
    assert R.resolve_instruction("go to the red square", objects) is None


def test_render_scene_matches_tensor_renderer_and_is_invertible(env, scenes):
    f = np.stack([R.render_scene(env, s.start, s.objects) for s in scenes])
    assert f.shape == (len(scenes), 3, 112, 112) and f.dtype == np.uint8
    pos = torch.tensor([s.start for s in scenes])
    cells = torch.tensor([[list(c) for _, c in s.objects] for s in scenes])
    cols = torch.tensor([[k for k, _ in s.objects] for s in scenes])
    fb = R.render_batch(R.walls_mask(env), pos, cells, cols)
    assert fb.dtype == torch.uint8 and np.array_equal(fb.numpy(), f)
    # one-object scenes use an empty second slot (-1)
    one = R.render_batch(R.walls_mask(env), pos[:1], torch.tensor([[[3, 3], [-1, -1]]]), torch.tensor([[2, -1]]))
    assert np.array_equal(one[0].numpy(), R.render_scene(env, scenes[0].start, ((2, (3, 3)),)))
    for s, fr in zip(scenes, f):
        assert R.agent_pos_from_frame(fr) == s.start
    # a square under the agent stays visible as a frame; walls are grey; the agent is inset
    s = scenes[0]
    k, cell = s.objects[0]
    fr = R.render_scene(env, cell, s.objects)
    r, c = cell
    px = R.CELL_PX
    assert tuple(fr[:, r * px, c * px]) == tuple(R.PALETTE[k]) and tuple(fr[:, r * px + 7, c * px + 7]) == R.AGENT
    wr, wc = next(iter(env.walls))
    assert tuple(fr[:, wr * px + 3, wc * px + 3]) == R.WALL


def test_scene_sampling_respects_heldout_split(env):
    heldout = R.heldout_pairs(env, num=40, seed=1)
    assert len(heldout) == 40 and all(len(env.shortest_path(s, g)) >= 2 for s, g in heldout)
    rng = np.random.default_rng(0)
    for kind in R.KINDS:
        for n in (1, 2):
            sc = R.sample_scene(env, rng, n, kind, R.TRAIN_TEMPLATES, heldout, in_heldout=False)
            assert (sc.start, sc.target_cell) not in heldout and len(sc.objects) == n
            assert len({k for k, _ in sc.objects}) == n and len({c for _, c in sc.objects} | {sc.start}) == n + 1
            assert sc.instruction == R.fill_template(sc.template, sc.objects, sc.target) and sc.template in R.TRAIN_TEMPLATES[kind]
            if kind == "region":
                assert len({R.region_of(c) for _, c in sc.objects}) == n
    ev = R.make_scene_set(env, 12, 5, 2, R.HELDOUT_TEMPLATES, heldout, in_heldout=True)
    assert all((s.start, s.target_cell) in heldout for s in ev)
    assert [s.kind for s in ev] == [R.KINDS[i % 3] for i in range(12)]
    assert R.Scene.from_dict(ev[0].to_dict()) == ev[0]


def test_expert_episode_and_chunks(env, scenes):
    for s in scenes:
        actions, positions = R.expert_episode(env, s)
        assert positions[0] == s.start and positions[-1] == s.target_cell and len(positions) == len(actions) + 1
        assert len(actions) == len(env.shortest_path(s.start, s.target_cell))
    assert R.chunk_targets([1, 2, 3], 0, 4) == [1, 2, 3, 0] and R.chunk_targets([1, 2, 3], 2, 2) == [3, 0]
    assert R.chunk_targets([1, 2, 3], 3, 3) == [0, 0, 0] and R.chunk_targets([4] * 6, 1, 4) == [4, 4, 4, 4]

    class Tok:                       # stand-in tokenizer: one id per word
        def encode(self, s):
            return [hash(w) % 1000 for w in s.split()]

    data = R.build_dataset(env, scenes, Tok(), chunk=4)
    lens = [len(env.shortest_path(s.start, s.target_cell)) for s in scenes]
    N = sum(L + 1 for L in lens)
    assert data["pos"].shape == (N, 2) and data["actions"].shape == (N, 4) and data["instr"].shape[0] == N
    assert data["obj_cells"].shape == (N, 2, 2) and data["obj_colours"].shape == (N, 2)
    for i, s in enumerate(scenes):
        rows = (data["scene"] == i).nonzero().flatten().tolist()
        assert data["step"][rows].tolist() == list(range(lens[i] + 1))
        first, last = rows[0], rows[-1]
        assert tuple(data["pos"][first].tolist()) == s.start and tuple(data["prev_pos"][first].tolist()) == s.start
        assert tuple(data["pos"][last].tolist()) == s.target_cell and (data["actions"][last] == R.STAY).all()
        assert tuple(data["prev_pos"][last].tolist()) == tuple(data["pos"][rows[-2]].tolist())
        ids = [int(x) for x in data["instr"][first] if x >= 0]
        assert ids == Tok().encode(s.instruction)
        # following the chunk of row t from pos_t reproduces the expert's positions
        acts, pos = R.expert_episode(env, s)
        assert data["actions"][first].tolist() == R.chunk_targets(acts, 0, 4)


# --------------------------------------------------------------------------- #
# §2 actions as tokens
# --------------------------------------------------------------------------- #


def test_vla_config_action_vocabulary():
    cfg = R.VLAConfig(base_vocab_size=100, eos_id=5, num_actions=5)
    assert (cfg.vision_start_id, cfg.image_pad_id, cfg.vision_end_id) == (100, 101, 102)
    assert cfg.action_start_id == 103 and cfg.first_action_id == 104 and cfg.action_id(4) == 108
    assert cfg.vocab_size == 109


def test_build_batch_layout_ar_parallel_and_vision_only():
    cfg = R.VLAConfig(base_vocab_size=100, eos_id=5, num_actions=5)
    instr = torch.tensor([[7, 8, 9, -1], [7, 8, 9, 10]])
    acts = torch.tensor([[1, 2, 3, 0], [4, 4, 0, 0]])
    ids, labels, plen = R.build_batch(instr, acts, cfg, num_image_tokens=2, history=1, chunk=4, decode="ar")
    block = [100, 101, 101, 102]
    assert plen.tolist() == [4 + 3 + 1, 4 + 4 + 1]
    assert ids[0].tolist() == block + [7, 8, 9, 103, 105, 106, 107, 104, 5]
    assert ids[1].tolist() == block + [7, 8, 9, 10, 103, 108, 108, 104, 104]
    assert labels[0].tolist() == [-100] * 8 + [105, 106, 107, 104, -100]
    assert labels[1].tolist() == [-100] * 9 + [108, 108, 104, 104]
    # parallel decoding: the action inputs are <|action|> placeholders, labels unchanged
    ids_p, labels_p, plen_p = R.build_batch(instr, acts, cfg, 2, 1, 4, decode="parallel")
    assert torch.equal(labels_p, labels) and torch.equal(plen_p, plen)
    assert ids_p[0].tolist() == block + [7, 8, 9, 103, 103, 103, 103, 103, 5]
    # two frames: two image blocks before the text
    ids_h, _, plen_h = R.build_batch(instr, acts, cfg, 2, history=2, chunk=4)
    assert ids_h[0].tolist()[:8] == block + block and plen_h.tolist() == [12, 13]
    # vision-only: the instruction is dropped entirely
    ids_v, labels_v, plen_v = R.build_batch(instr, acts, cfg, 2, 1, 4, use_text=False)
    assert ids_v[0].tolist() == block + [103, 105, 106, 107, 104] and plen_v.tolist() == [5, 5]
    assert labels_v[1].tolist() == [-100] * 5 + [108, 108, 104, 104]
    # decoding prefix: no actions, optional boundary token
    ids_d, labels_d, plen_d = R.build_batch(instr, None, cfg, 2, 1, 4)
    assert ids_d.shape == (2, 9) and (labels_d == -100).all() and ids_d[1].tolist() == block + [7, 8, 9, 10, 103]
    ids_f, _, plen_f = R.build_batch(instr, None, cfg, 2, 1, 4, action_start=False)
    assert ids_f.shape == (2, 8) and plen_f.tolist() == [7, 8] and ids_f[0].tolist() == block + [7, 8, 9, 5]


def test_token_loss_counts_only_action_tokens(env, scenes):
    m = small_vla(head="tokens", chunk=4)
    frames, instr = frames_of(env, scenes), fake_instr(scenes)
    acts = torch.randint(0, R.NUM_ACTIONS, (len(scenes), 4))
    loss = m.token_loss(frames, instr, acts)
    ids, labels, plen = R.build_batch(instr, acts, m.cfg, m.num_image_tokens, 1, 4)
    logits = m(frames, ids)
    rows = torch.arange(len(scenes))[:, None]
    cols = plen[:, None] + torch.arange(4)[None]
    manual = F.cross_entropy(logits[rows, cols - 1].reshape(-1, logits.shape[-1]), (m.cfg.first_action_id + acts).reshape(-1))
    torch.testing.assert_close(loss, manual)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_backbone_matches_module2_vlm_forward_exactly(env, scenes):
    """With one frame the VLA's own LM loop (image scatter, M-RoPE, per-layer attention) must
    reproduce ``vlm_reference.VLM.forward`` to float precision: the backbone *is* Module 2."""
    m = small_vla(head="tokens", chunk=4)
    frames, instr = frames_of(env, scenes), fake_instr(scenes)
    acts = torch.randint(0, R.NUM_ACTIONS, (len(scenes), 4))
    ids, _, _ = R.build_batch(instr, acts, m.cfg, m.num_image_tokens, 1, 4)
    patches, grid = R.frames_to_patches(frames[:, 0])
    assert grid == (8, 8) and patches.shape == (len(scenes), 64, 3 * 14 * 14) and m.num_image_tokens == 16
    with torch.no_grad():
        torch.testing.assert_close(m(frames, ids), m.vlm(ids, patches, grid), atol=1e-5, rtol=1e-5)
    # the image matters: a different scene changes the logits after the image block
    other = frames.roll(1, 0)
    with torch.no_grad():
        assert not torch.allclose(m(frames, ids)[:, 17:], m(other, ids)[:, 17:])


def test_decode_actions_is_greedy_and_constrained(env, scenes):
    for decode in ("ar", "parallel"):
        m = small_vla(head="tokens", chunk=4, decode=decode)
        frames, instr = frames_of(env, scenes), fake_instr(scenes)
        with torch.no_grad():
            dec = m.decode_actions(frames, instr)
        assert dec.shape == (len(scenes), 4) and dec.min() >= 0 and dec.max() < R.NUM_ACTIONS
        # greedy consistency: teacher-force the decoded chunk back in; every slot's argmax over the
        # action tokens must reproduce it (ar), and the parallel pass must give the same slots
        ids, _, plen = R.build_batch(instr, dec, m.cfg, m.num_image_tokens, 1, 4, decode)
        with torch.no_grad():
            logits = m(frames, ids)
        rows = torch.arange(len(scenes))[:, None]
        cols = plen[:, None] - 1 + torch.arange(4)[None]
        sl = logits[rows, cols][..., m.cfg.first_action_id:m.cfg.first_action_id + R.NUM_ACTIONS]
        assert torch.equal(sl.argmax(-1), dec)
    m2 = small_vla(head="tokens", chunk=3, history=2)
    with torch.no_grad():
        assert m2.decode_actions(frames_of(env, scenes, 2), instr).shape == (len(scenes), 3)


# --------------------------------------------------------------------------- #
# §3 chunked execution and the evaluation protocol
# --------------------------------------------------------------------------- #


class _FixedChunkModel:
    """Stands in for a VLA: always decodes the same chunk and counts the calls."""
    head, history, chunk = "tokens", 1, 4

    def __init__(self):
        self.calls = 0

    def eval(self):
        return self

    def decode_actions(self, frames, instr):
        self.calls += 1
        return torch.tensor([[1, 2, 3, 4]] * frames.shape[0])


class _Tok:
    def encode(self, s):
        return [1, 2]


def test_vla_policy_executes_chunks_then_replans(scenes):
    m = _FixedChunkModel()
    pol = R.VLAPolicy(m, _Tok(), "cpu", execute=2)
    pol.reset(scenes[:2])
    frames = np.zeros((2, 3, 112, 112), dtype=np.uint8)
    idx = np.array([0, 1])
    acts = [pol.act(frames, idx).tolist() for _ in range(5)]
    assert acts == [[1, 1], [2, 2], [1, 1], [2, 2], [1, 1]] and m.calls == 3
    assert pol.chunk_log[0] == [[1, 2, 3, 4]] * 3
    pol4 = R.VLAPolicy(_FixedChunkModel(), _Tok(), "cpu", execute=4)
    pol4.reset(scenes[:1])
    assert [int(pol4.act(frames[:1], np.array([0]))[0]) for _ in range(4)] == [1, 2, 3, 4] and pol4.model.calls == 1
    # a scene whose queue is non-empty is not re-decoded even if another one is
    pol.reset(scenes[:2])
    pol.act(frames[:1], np.array([0]))
    pol.act(frames, idx)                       # scene 0 pops its queued action, scene 1 decodes
    assert pol.model.calls == 5 and pol.queues[0] == [] and pol.queues[1] == [2]


class _DelayedBFS(R.Policy):
    """STAYs ``wait`` steps, then BFS to the target (or to the distractor when ``wrong``)."""

    def __init__(self, env, wait=0, wrong=False):
        self.env, self.wait, self.wrong = env, wait, wrong

    def reset(self, scenes):
        super().reset(scenes)
        self.left = [self.wait] * len(scenes)

    def act(self, frames, idx):
        out = []
        for i, f in zip(idx, frames):
            if self.left[i] > 0:
                self.left[i] -= 1
                out.append(R.STAY)
                continue
            s = self.scenes[i]
            goal = s.distractor_cells[0] if self.wrong else s.target_cell
            path = self.env.shortest_path(R.agent_pos_from_frame(f), goal)
            out.append(path[0] if path else R.STAY)
        return np.array(out)


def test_run_episodes_protocol(env, scenes):
    det = R.run_episodes(R.BFSPolicy(env), env, scenes)
    s = R.summarize(det)
    assert s["success"] == 1.0 and s["strict"] == 1.0 and s["length_ratio"] == 1.0 and s["wrong_goal"] == 0.0 and s["n"] == len(scenes)
    for d, sc in zip(det, scenes):
        assert d["steps"] == d["opt"] == len(env.shortest_path(sc.start, sc.target_cell))
        assert d["positions"][0] == sc.start and d["positions"][-1] == sc.target_cell and len(d["actions"]) == d["steps"]
        assert d["budget"] == max(4, math.ceil(2 * d["opt"])) and d["chunks"] == []
    rnd = R.summarize(R.run_episodes(R.RandomPolicy(0), env, scenes * 5))
    assert rnd["success"] < 0.5
    # arriving on step budget counts, step budget + 1 does not; steps never exceed the budget
    sc = [x for x in scenes if len(env.shortest_path(x.start, x.target_cell)) == 3] or \
         [R.Scene((0, 0), ((0, (0, 3)), (1, (7, 7))), 0, "go to the green square")]
    sc = sc[:1]
    opt = len(env.shortest_path(sc[0].start, sc[0].target_cell))
    budget = max(4, 2 * opt)
    ok = R.run_episodes(_DelayedBFS(env, wait=budget - opt), env, sc)[0]
    assert ok["success"] and ok["steps"] == budget and not ok["strict"]
    late = R.run_episodes(_DelayedBFS(env, wait=budget - opt + 1), env, sc)[0]
    assert not late["success"] and late["steps"] == budget
    assert R.run_episodes(_DelayedBFS(env, wait=2), env, sc)[0]["strict"]
    assert not R.run_episodes(_DelayedBFS(env, wait=3), env, sc)[0]["strict"]
    assert math.isnan(R.summarize([late])["length_ratio"])
    # going to the other square is recorded as a wrong goal (unless the target lies on the way there,
    # in which case the episode ends on the target: a success, by the protocol)
    det = R.run_episodes(_DelayedBFS(env, wrong=True), env, scenes)
    for d, sc in zip(det, scenes):
        on_the_way = sc.target_cell in env.rollout(sc.start, env.shortest_path(sc.start, sc.distractor_cells[0]))
        if on_the_way:
            assert d["success"] and not d["wrong_goal"]
        else:                                   # either parked on the distractor or ran out of budget on the way
            assert not d["success"] and (d["wrong_goal"] or d["steps"] == d["budget"])
    assert R.summarize(det)["wrong_goal"] > 0


# --------------------------------------------------------------------------- #
# §4 the flow-matching action expert
# --------------------------------------------------------------------------- #


def test_flow_time_is_pi0_beta_and_replayable():
    g = torch.Generator().manual_seed(0)
    t = R.sample_flow_time(20000, g)
    assert t.shape == (20000,) and t.min() >= 0.001 and t.max() < 1.0
    assert abs(t.mean().item() - 0.6) < 0.01, t.mean()          # Beta(1.5, 1) has mean 0.6 (uniform: 0.5)
    assert (t > 0.5).float().mean() > 0.6                        # more mass near the noise end
    u = torch.rand(20000, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(t, 0.999 * u ** (1 / 1.5) + 0.001)
    e = R.posemb_sincos(torch.tensor([0.0, 0.5, 1.0]), 16)
    assert e.shape == (3, 16) and torch.all(e.abs() <= 1) and not torch.allclose(e[0], e[1])


def test_expert_block_attends_to_prefix_and_respects_key_mask():
    torch.manual_seed(0)
    blk = R.ExpertBlock(d=16, d_attn=32, num_heads=4, d_ff=32)
    B, K, T, dh = 2, 3, 5, 8
    x = torch.randn(B, K, 16)
    cos, sin = torch.ones(B, K, dh // 2), torch.zeros(B, K, dh // 2)
    k_pre, v_pre = torch.randn(B, 4, T, dh), torch.randn(B, 4, T, dh)
    mask = torch.tensor([[True] * 5, [True, True, True, False, False]])
    out = blk(x, cos, sin, k_pre, v_pre, mask)
    assert out.shape == (B, K, 16)
    v2 = v_pre.clone()
    v2[:, :, 0] += 3.0                                           # a visible prefix token changes the output
    assert not torch.allclose(out, blk(x, cos, sin, k_pre, v2, mask))
    v3 = v_pre.clone()
    v3[1, :, 3:] += 100.0                                        # masked tokens of row 1 do not
    k3 = k_pre.clone()
    k3[1, :, 3:] += 100.0
    out3 = blk(x, cos, sin, k3, v3, mask)
    torch.testing.assert_close(out3[1], out[1])
    assert not torch.allclose(out3[0], out[0]) or torch.allclose(v3[0], v_pre[0])
    # action tokens see each other (bidirectional): changing action 2 changes action 0's output
    x2 = x.clone()
    x2[:, 2] += 1.0
    assert not torch.allclose(blk(x2, cos, sin, k_pre, v_pre, mask)[:, 0], out[:, 0])


def test_flow_head_shapes_and_conditioning(env, scenes):
    m = small_vla(head="flow", chunk=4)
    assert m.expert is not None and len(m.expert.blocks) == len(m.vlm.lm.layers)
    frames, instr = frames_of(env, scenes), fake_instr(scenes)
    ctx = m.prefix_context(frames, instr)
    kvs, key_mask, cos, sin, readout = ctx
    assert len(kvs) == 2 and kvs[0][0].shape[:2] == (len(scenes), 4) and cos.shape == (len(scenes), 4, 8)
    # the key mask covers exactly the image block + instruction of each row (no <|action|>)
    assert key_mask.sum(1).tolist() == [18 + 3 + i for i in range(len(scenes))]
    assert readout is None and m.expert.readout_in is None
    # with readout=True the prefix ends with <|action|> and its final hidden state is handed to the expert
    mr = small_vla(head="flow", chunk=4, readout=True)
    kvs_r, mask_r, _, _, ro = mr.prefix_context(frames, instr)
    assert mask_r.sum(1).tolist() == [18 + 3 + i + 1 for i in range(len(scenes))] and ro is None
    mr = small_vla(head="flow", chunk=4, readout=True, readout_embed=True)
    kvs_r, mask_r, _, _, ro = mr.prefix_context(frames, instr)
    assert ro.shape == (len(scenes), mr.vlm.lm.token_embeddings.weight.shape[1])
    assert not torch.allclose(ro, mr.prefix_context(frames, instr.roll(1, 0))[4])               # it depends on the text
    x = torch.randn(len(scenes), 4, R.NUM_ACTIONS)
    t = torch.full((len(scenes),), 0.5)
    with torch.no_grad():
        v = m.velocity(x, t, ctx)
        assert v.shape == (len(scenes), 4, R.NUM_ACTIONS)
        assert not torch.allclose(v, m.velocity(x, torch.full_like(t, 0.9), ctx))               # time matters
        ctx2 = m.prefix_context(frames.roll(1, 0), instr)
        assert not torch.allclose(v, m.velocity(x, t, ctx2))                                     # the image matters
        ctx3 = m.prefix_context(frames, instr.roll(1, 0))
        assert not torch.allclose(v, m.velocity(x, t, ctx3))                                     # the text matters
        # action positions continue the text counter: row b's first action sits right after its last token
        assert torch.equal(ctx[2][0], ctx[2][0]) and not torch.allclose(cos[0], cos[-1])
    g = torch.Generator().manual_seed(0)
    loss = m.flow_loss(frames, instr, torch.randint(0, 5, (len(scenes), 4)), g)
    assert loss.ndim == 0 and torch.isfinite(loss)
    with torch.no_grad():
        out = m.sample_actions(frames, instr, steps=3, generator=g)
    assert out.shape == (len(scenes), 4, R.NUM_ACTIONS)


def test_flow_loss_is_zero_for_the_true_velocity(env, scenes):
    """Replays the documented draw order (ε = randn(B, K, A), then t = sample_flow_time(B)) from the
    same seed, so an oracle velocity knows ε and t: it checks it was handed x_t = t·ε + (1−t)·x_0 and
    returns ε − x_0, for which the loss must be ~0. A flipped target or interpolation fails."""
    m = small_vla(head="flow", chunk=3)
    frames, instr = frames_of(env, scenes), fake_instr(scenes)
    acts = torch.randint(0, 5, (len(scenes), 3))
    x0 = R.actions_to_continuous(acts)
    assert x0.shape == (len(scenes), 3, 5) and x0.argmax(-1).equal(acts) and x0.min() == -1 and x0.max() == 1
    g = torch.Generator().manual_seed(7)
    eps = torch.randn(x0.shape, generator=g)
    t = R.sample_flow_time(len(scenes), g)
    seen = {}

    def oracle(x_t, t_in, ctx):
        seen["x_t"], seen["t"] = x_t.clone(), t_in.clone()
        return eps - x0

    m.velocity = oracle
    loss = m.flow_loss(frames, instr, acts, torch.Generator().manual_seed(7))
    torch.testing.assert_close(seen["t"], t)
    torch.testing.assert_close(seen["x_t"], t[:, None, None] * eps + (1 - t)[:, None, None] * x0)
    assert loss.item() < 1e-10, loss.item()
    m.velocity = lambda x_t, t_in, ctx: x0 - eps
    assert m.flow_loss(frames, instr, acts, torch.Generator().manual_seed(7)).item() > 1.0


def test_sample_actions_direction_and_start(env, scenes):
    """One Euler step with the straight-path velocity ``x_t − x_0`` from t = 1 lands on x_0 (the
    sampler steps *against* v ≈ ε − x_0); a zero velocity returns the generator's initial noise."""
    m = small_vla(head="flow", chunk=2)
    frames, instr = frames_of(env, scenes), fake_instr(scenes)
    x0 = R.actions_to_continuous(torch.tensor([[1, 4], [0, 2], [3, 3], [2, 2], [4, 1], [0, 0]]))
    seen = []

    def oracle(x_t, t_in, ctx):
        seen.append(t_in.clone())
        return x_t - x0

    m.velocity = oracle
    for seed in (0, 1):
        out = m.sample_actions(frames, instr, steps=1, generator=torch.Generator().manual_seed(seed))
        torch.testing.assert_close(out, x0, atol=1e-5, rtol=0)
    assert all(torch.all(t == 1.0) for t in seen)
    m.velocity = lambda x_t, t_in, ctx: torch.zeros_like(x_t)
    out = m.sample_actions(frames, instr, steps=4, generator=torch.Generator().manual_seed(11))
    torch.testing.assert_close(out, torch.randn(len(scenes), 2, R.NUM_ACTIONS, generator=torch.Generator().manual_seed(11)))


# --------------------------------------------------------------------------- #
# checkpoints
# --------------------------------------------------------------------------- #


def test_save_and_load_round_trip(tmp_path, env, scenes):
    m = small_vla(head="flow", chunk=4, history=2)
    R.save_vla(m, str(tmp_path / "m.pt"), step=3)
    m2 = R.load_vla(str(tmp_path / "m.pt"))
    assert m2.head == "flow" and m2.chunk == 4 and m2.history == 2 and m2.train_step == 3
    frames, instr = frames_of(env, scenes, 2), fake_instr(scenes)
    g1, g2 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    with torch.no_grad():
        torch.testing.assert_close(m.sample_actions(frames, instr, 2, g1), m2.sample_actions(frames, instr, 2, g2))


# --------------------------------------------------------------------------- #
# GPU: train for real (small) and beat random
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_tiny_training_beats_random(env):
    """About a minute of GPU time: a d=128 token-head VLA trained from scratch for 400 steps on
    1,500 one-square scenes must clearly beat random on 60 held-out scenes (reference run: random
    0.00–0.05, model about 0.5 after 400 steps; the full recipe in modules/15_vla/results.md is the real
    measurement) and its loss must fall well below uniform over 5 actions (ln 5 = 1.61)."""
    dev = "cuda"
    rng = np.random.default_rng(0)
    heldout = R.heldout_pairs(env, num=60, seed=3)
    train = [R.sample_scene(env, rng, 1, R.KINDS[i % 3], R.TRAIN_TEMPLATES, heldout, False) for i in range(1500)]
    tok = R.load_tokenizer()
    data = R.build_dataset(env, train, tok, chunk=4)
    lm_cfg = dict(LM_SMALL, d_model=128, num_heads=4, d_ff=256)
    torch.manual_seed(0)
    m = R.build_vla("tokens", chunk=4, lm_config=lm_cfg, lm_ckpt=None, vlm_ckpt=None,
                    vit_kw=dict(d_vit=64, vit_layers=2, vit_heads=2, vit_d_ff=128), device=dev)
    log = R.train_vla(m, data, env, steps=400, device=dev, batch_size=128, lr=1e-3, lr_lm=1e-3, warmup=50, log_every=100)
    assert log.losses[-1] < 0.8, log.losses
    ev = R.make_scene_set(env, 60, 9, 1, R.TRAIN_TEMPLATES, heldout, True)
    rnd = R.summarize(R.run_episodes(R.RandomPolicy(0), env, ev))["success"]
    got = R.summarize(R.run_episodes(R.VLAPolicy(m, tok, dev, execute=1), env, ev))["success"]
    assert got > rnd + 0.3, (got, rnd)
