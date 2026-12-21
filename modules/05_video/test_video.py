"""Tests for the video-generation tutorial (modules/05_video/README.md).

    VIDEO_IMPL=reference python -m pytest modules/05_video/test_video.py      # default
    VIDEO_IMPL=skeleton  python -m pytest modules/05_video/test_video.py

CPU-only and fast except the GPU-marked smoke test. The synthetic world gives exact oracles:
trajectories, captions, and an "oracle model" that knows x0 and therefore the exact velocity.
"""

from __future__ import annotations

import importlib
import math
import os

import numpy as np
import pytest
import torch

from nano_everything.core.paths import DATA_ROOT, ckpt_path

IMPL = os.environ.get("VIDEO_IMPL", "reference")
V = importlib.import_module(f"nano_everything.video.{IMPL}")
REF = importlib.import_module("nano_everything.video.reference")   # §6 metrics used as *oracles* by earlier sections
CUDA = torch.cuda.is_available()


def fake_mnist(n=40, seed=0):
    """Random blobs standing in for MNIST so tests need no download."""
    g = np.random.default_rng(seed)
    imgs = np.zeros((n, 28, 28), dtype=np.uint8)
    for i in range(n):
        cy, cx = g.integers(8, 20, size=2)
        yy, xx = np.mgrid[:28, :28]
        imgs[i] = (255 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 18.0)).astype(np.uint8)
    return imgs, g.integers(0, 10, size=n)


@pytest.fixture
def data():
    imgs, labs = fake_mnist()
    return V.MovingMNIST(imgs, labs, frame_size=32, digit_size=14, num_frames=8, max_digits=2)


def tiny_cfg(**kw):
    base = dict(frame_size=16, num_frames=4, patch=4, d_model=32, num_layers=2, num_heads=2, d_ff=64,
                vocab_size=50, text_len=5)
    base.update(kw)
    return V.VideoDiTConfig(**base)


class OracleModel(torch.nn.Module):
    """Knows x0 (pixel space): returns the exact velocity (x_t - x0) / t of the linear path in flow space."""

    def __init__(self, x0):
        super().__init__()
        self.x0 = V.to_flow(x0)

    def forward(self, x_t, t, text_ids, text_mask, clean_mask=None):
        tt = t.view(-1, 1, 1, 1, 1).clamp_min(1e-6)
        return (x_t - self.x0) / tt


# =========================================================================== #
# §1 patchify and 3-D RoPE
# =========================================================================== #


def test_patchify_roundtrip_and_token_order():
    x = torch.randn(2, 3, 1, 8, 8)
    tok = V.patchify(x, 4)
    assert tok.shape == (2, 3 * 4, 16)
    assert torch.equal(tok[0, 0], x[0, 0, 0, :4, :4].reshape(-1))       # frame 0, top-left patch
    assert torch.equal(tok[0, 5], x[0, 1, 0, :4, 4:].reshape(-1))       # frame 1, row 0, col 1
    assert torch.equal(V.unpatchify(tok, 4, 3, 1, 8, 8), x)


def test_position_ids():
    pos = V.video_position_ids(T=2, H=8, W=8, p=4)
    assert pos.shape == (8, 3) and pos[0].tolist() == [0, 0, 0] and pos[5].tolist() == [1, 0, 1]
    m = V.mrope_position_ids(3, 2, 8, 8, 4)
    assert m[:3].tolist() == [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
    assert m[3].tolist() == [3, 3, 3] and m[-1].tolist() == [4, 4, 4]
    assert len({tuple(r) for r in m.tolist()}) == m.shape[0]


def test_rope3d_reduces_to_1d_rope_for_equal_ids():
    from nano_everything.core.modules import RotaryPositionalEmbedding
    d = 16
    rope1 = RotaryPositionalEmbedding(theta=10000.0, d_k=d, max_seq_len=64)
    rope3 = V.RoPE3D(d, sections=(2, 3, 3))
    x = torch.randn(2, 4, 7, d)                     # (B, heads, N, d)
    ids = torch.arange(7)
    torch.testing.assert_close(rope3(x, ids[:, None].expand(7, 3)), rope1(x, ids), rtol=1e-5, atol=1e-6)


def test_rope3d_single_frame_is_2d_rope():
    d, sections = 16, (2, 3, 3)
    rope3 = V.RoPE3D(d, sections)
    pos = V.video_position_ids(T=1, H=8, W=12, p=4)      # time id 0 everywhere
    x = torch.randn(1, 2, pos.shape[0], d)
    out = rope3(x, pos)
    # manual 2-D rope: time pairs unrotated (t=0), the h pairs by h, the w pairs by w
    inv = torch.tensor([10000.0 ** (-(2 * i) / d) for i in range(d // 2)])
    axis = V.rope_axes(sections)
    assert axis.tolist() == [0, 1, 2, 1, 2, 0, 1, 2]          # interleaved, not contiguous chunks
    assert [(axis == a).sum().item() for a in range(3)] == list(sections)
    ang = pos.float()[:, axis] * inv
    x1, x2 = x[..., 0::2], x[..., 1::2]
    ref = torch.stack((x1 * ang.cos() - x2 * ang.sin(), x1 * ang.sin() + x2 * ang.cos()), -1).flatten(-2)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)
    tdims = torch.tensor([2 * i + j for i in range(d // 2) if axis[i] == 0 for j in (0, 1)])
    assert torch.equal(out[..., tdims], x[..., tdims]), "time pairs must be untouched when t == 0"
    # every axis owns a reasonably fine pair; contiguous chunks would leave w with <= inv[-3:]
    assert inv[axis == 2].max() > 20 * inv[-3:].max()
    # relative property: shifting the whole grid changes nothing about q·k
    q, k = torch.randn(1, 1, 3, d), torch.randn(1, 1, 3, d)
    p0 = torch.tensor([[0, 1, 2], [0, 3, 1], [1, 2, 2]])
    s0 = rope3(q, p0) @ rope3(k, p0).transpose(-1, -2)
    s1 = rope3(q, p0 + 5) @ rope3(k, p0 + 5).transpose(-1, -2)
    torch.testing.assert_close(s0, s1, rtol=1e-4, atol=1e-5)


# =========================================================================== #
# §2 the world (generator)
# =========================================================================== #


def test_generator_is_deterministic_and_in_range(data):
    v1, c1 = data.sample(6, torch.Generator().manual_seed(3))
    v2, c2 = data.sample(6, torch.Generator().manual_seed(3))
    assert torch.equal(v1, v2) and [c.text for c in c1] == [c.text for c in c2]
    assert v1.shape == (6, 8, 1, 32, 32) and v1.min() >= 0 and v1.max() <= 1
    v3, _ = data.sample(6, torch.Generator().manual_seed(4))
    assert not torch.equal(v1, v3)


def test_trajectory_bounce_is_exact_reflection(data):
    # max_pos = 32 - 14 = 18; start at 16 moving down 2/frame: 16, 18, then 20 -> reflected to 16
    pos, bounced = data.trajectory((16, 5), dy=1, dx=0, speed=2, n=5)
    assert pos[:, 0].tolist() == [16, 18, 16, 14, 12] and pos[:, 1].tolist() == [5] * 5 and bounced
    pos, bounced = data.trajectory((1, 1), dy=-1, dx=-1, speed=1, n=4)
    assert pos.tolist() == [[1, 1], [0, 0], [1, 1], [2, 2]] and bounced
    pos, bounced = data.trajectory((9, 9), dy=0, dx=1, speed=2, n=3)
    assert pos.tolist() == [[9, 9], [9, 11], [9, 13]] and not bounced


def test_description_words():
    assert V.describe([3], [(-1, 1)], [2], [False]) == "a 3 moves up and right quickly."
    assert V.describe([3, 7], [(1, 0), (0, -1)], [1, 2], [True, False]) == \
        "a 3 moves down slowly and bounces, a 7 moves left quickly."
    assert V.direction_words(0, 1) == "right" and V.direction_words(-1, -1) == "up and left"


def test_rendered_pixels_follow_the_trajectory(data):
    video, clips = data.sample(16, torch.Generator().manual_seed(7))
    single = [i for i, c in enumerate(clips) if len(c.labels) == 1]
    assert single, "expected some single-digit clips"
    for i in single:
        c = clips[i]
        pos, _ = data.trajectory(c.starts[0], *c.dirs[0], c.speeds[0], data.T)
        cen = REF.centroid(video[i : i + 1])[0]                 # (T, 2)  (reference metric: §6 is graded separately)
        # the digit's own centroid is a constant offset; displacements must match the trajectory exactly
        disp = cen - cen[0]
        expected = torch.tensor(pos - pos[0], dtype=torch.float)
        assert (disp - expected).abs().max() < 0.05
    # caption direction is exact over the first SAFE_FRAMES steps
    assert REF.direction_accuracy(video, clips, k=3) == 1.0


def test_text_codec_roundtrip_and_padding():
    codec = V.TextCodec("results/tinystories_bpe_10k_vocab.pkl", "results/tinystories_bpe_10k_merges.pkl", text_len=24)
    ids, mask = codec.encode(["a 3 moves up and right quickly.", "a 7 moves left slowly and bounces."])
    assert ids.shape == (2, 24) and mask.shape == (2, 24) and mask[:, 0].all()
    assert (ids[~mask] == codec.pad_id).all()
    assert codec.decode(ids[0]) == "a 3 moves up and right quickly."


# =========================================================================== #
# §3 video DiT
# =========================================================================== #


def test_adaln_zero_makes_blocks_identity_and_output_zero_at_init():
    cfg = tiny_cfg()
    torch.manual_seed(0)
    m = V.VideoDiT(cfg)
    x = torch.randn(2, cfg.num_frames, 1, cfg.frame_size, cfg.frame_size)
    ids = torch.randint(0, cfg.vocab_size, (2, cfg.text_len))
    mask = torch.ones(2, cfg.text_len, dtype=torch.bool)
    out = m(x, torch.rand(2), ids, mask)
    assert out.shape == x.shape and torch.equal(out, torch.zeros_like(out))
    blk = m.blocks[0]
    h = torch.randn(2, 7, cfg.d_model)
    c = torch.randn(2, cfg.d_model)
    pos = torch.zeros(7, 3, dtype=torch.long)
    assert torch.equal(blk(h, c, pos, None), h)


def test_dit_is_bidirectional_and_respects_text_mask():
    cfg = tiny_cfg()
    torch.manual_seed(1)
    m = V.VideoDiT(cfg)
    for p in m.parameters():            # un-zero everything so signals flow
        torch.nn.init.normal_(p, std=0.05)
    x = torch.randn(1, cfg.num_frames, 1, cfg.frame_size, cfg.frame_size)
    ids = torch.randint(0, cfg.vocab_size, (1, cfg.text_len))
    mask = torch.tensor([[True, True, False, False, False]])
    t = torch.tensor([0.5])
    base = m(x, t, ids, mask)
    ids2 = ids.clone()
    ids2[0, 3] = (ids[0, 3] + 1) % cfg.vocab_size     # masked token: must not matter
    torch.testing.assert_close(m(x, t, ids2, mask), base)
    ids3 = ids.clone()
    ids3[0, 0] = (ids[0, 0] + 1) % cfg.vocab_size     # visible token: must matter
    assert not torch.allclose(m(x, t, ids3, mask), base)
    x2 = x.clone()
    x2[0, -1] += 1.0                                   # last frame perturbs the first frame's output
    assert not torch.allclose(m(x2, t, ids, mask)[0, 0], base[0, 0])


def test_attention_qk_norm_bounds_logits():
    torch.manual_seed(0)
    d, h = 32, 4
    attn = V.Attention(d, h, V.RoPE3D(d // h, (1, 2, 1)))
    pos = V.video_position_ids(T=2, H=8, W=8, p=4)
    x = torch.randn(1, pos.shape[0], d)
    with torch.no_grad():
        q, k, _ = attn.qkv(x).view(1, -1, 3, h, d // h).unbind(2)
        qn, kn = attn.q_norm(q), attn.k_norm(k)
    # after RMSNorm every head vector has RMS 1, so |q·k|/sqrt(d_head) <= sqrt(d_head)
    assert torch.allclose(qn.pow(2).mean(-1), torch.ones_like(qn[..., 0]), atol=1e-3)
    logits = torch.einsum("bnhd,bmhd->bhnm", qn, kn) / (d // h) ** 0.5
    assert logits.abs().max() <= (d // h) ** 0.5 + 1e-3
    # scaling the input by 1000 must not change the attention pattern at all
    with torch.no_grad():
        y1, y2 = attn(x, pos), attn(1000.0 * x, pos)
    torch.testing.assert_close(y1, y2 / 1000.0, rtol=1e-3, atol=1e-4)  # only v (linear) scales


def test_clean_mask_channel_changes_output():
    cfg = tiny_cfg()
    torch.manual_seed(3)
    m = V.VideoDiT(cfg)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    x = torch.rand(1, cfg.num_frames, 1, cfg.frame_size, cfg.frame_size)
    ids = torch.randint(0, cfg.vocab_size, (1, cfg.text_len))
    mask = torch.ones(1, cfg.text_len, dtype=torch.bool)
    t = torch.tensor([0.5])
    no_cond = m(x, t, ids, mask)
    assert torch.equal(no_cond, m(x, t, ids, mask, clean_mask=torch.zeros(1, cfg.num_frames, dtype=torch.bool)))
    assert not torch.allclose(no_cond, m(x, t, ids, mask, clean_mask=V.make_clean_mask(1, cfg.num_frames, 1)))


def test_output_depends_on_time():
    """A DiT that ignores t (e.g. feeds a constant to adaLN) passed every other test; it must not."""
    cfg = tiny_cfg()
    torch.manual_seed(4)
    m = V.VideoDiT(cfg)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    x = torch.rand(1, cfg.num_frames, 1, cfg.frame_size, cfg.frame_size)
    ids = torch.randint(0, cfg.vocab_size, (1, cfg.text_len))
    mask = torch.ones(1, cfg.text_len, dtype=torch.bool)
    a, b = m(x, torch.tensor([0.1]), ids, mask), m(x, torch.tensor([0.9]), ids, mask)
    assert (a - b).abs().max() > 1e-3


def test_timestep_embedding_is_dit_convention():
    # dim 4: f = [1, 1/100]; t = 0.5 → args = 1000 t f = [500, 5]; layout [cos | sin]
    e = V.timestep_embedding(torch.tensor([0.5]), 4)
    args = torch.tensor([500.0, 5.0])
    torch.testing.assert_close(e[0], torch.cat([args.cos(), args.sin()]), rtol=1e-5, atol=1e-5)
    # the x1000 scale: neighbouring noise levels must be far apart on the fast frequencies
    e1, e2 = V.timestep_embedding(torch.tensor([0.001]), 64), V.timestep_embedding(torch.tensor([0.002]), 64)
    assert (e1 - e2).abs().max() > 0.5


def test_attention_key_mask_hides_keys_but_keeps_queries():
    """Masked tokens must not influence anyone (torch.equal), visible ones must; masked *queries* still
    attend to the visible keys (query-masking instead of key-masking fails this)."""
    torch.manual_seed(5)
    d, h, N = 32, 4, 9
    attn = V.Attention(d, h, V.RoPE3D(d // h, (1, 2, 1)))
    for p in attn.parameters():
        torch.nn.init.normal_(p, std=0.3)           # large enough that any leak is >> float eps
    pos = torch.arange(N)[:, None].expand(N, 3)
    key_mask = torch.tensor([[True, True, True, True, False, False, True, True, True]])
    x = torch.randn(1, N, d)
    with torch.no_grad():
        base = attn(x, pos, key_mask)
        x2 = x.clone()
        x2[0, 4:6] += torch.randn(2, d)                      # change masked tokens' content
        assert torch.equal(attn(x2, pos, key_mask)[0, key_mask[0]], base[0, key_mask[0]])
        x3 = x.clone()
        x3[0, 0] += 1.0                                      # change a visible token
        assert (attn(x3, pos, key_mask)[0, key_mask[0]] - base[0, key_mask[0]]).abs().max() > 1e-4
        # masked queries are ordinary queries over the visible keys: equal to running attention on
        # the visible subset with the masked query appended as a non-key... simplest check: their
        # output is finite, non-zero and changes when a visible key changes
        q_out = attn(x3, pos, key_mask)[0, 4:6]
        assert torch.isfinite(q_out).all() and q_out.abs().max() > 1e-4
        assert (q_out - base[0, 4:6]).abs().max() > 1e-4


# =========================================================================== #
# §4 flow matching
# =========================================================================== #


def test_interpolate_endpoints_and_loss_formula():
    x0, eps = torch.randn(3, 4, 1, 8, 8), torch.randn(3, 4, 1, 8, 8)
    assert torch.equal(V.interpolate(x0, eps, torch.zeros(3)), x0)
    assert torch.equal(V.interpolate(x0, eps, torch.ones(3)), eps)
    x = torch.rand(2, 3, 1, 4, 4)
    torch.testing.assert_close(V.from_flow(V.to_flow(x)), x)
    assert V.to_flow(torch.zeros(1)).item() == -1.0 and V.to_flow(torch.ones(1)).item() == 1.0

    class Zero(torch.nn.Module):
        def forward(self, x_t, t, ids, mask, clean_mask=None):
            return torch.zeros_like(x_t)

    t = torch.tensor([0.2, 0.5, 0.9])
    clean = torch.zeros(3, 4, dtype=torch.bool)
    clean[0, :2] = True
    loss = V.flow_matching_loss(Zero(), x0, None, None, clean, t=t, eps=eps)
    target = (eps - V.to_flow(x0)) ** 2
    per_frame = target.mean(dim=(2, 3, 4))
    expected = per_frame[~clean].mean()
    torch.testing.assert_close(loss, expected)


def test_loss_sees_clean_frames_unnoised():
    x0 = torch.randn(2, 4, 1, 8, 8)
    seen = {}

    class Spy(torch.nn.Module):
        def forward(self, x_t, t, ids, mask, clean_mask=None):
            seen["x_t"] = x_t.clone()
            return torch.zeros_like(x_t)

    clean = torch.tensor([[True, False, False, False], [True, True, True, False]])
    V.flow_matching_loss(Spy(), x0, None, None, clean, t=torch.tensor([0.7, 0.7]), eps=torch.randn_like(x0))
    assert torch.equal(seen["x_t"][clean], V.to_flow(x0)[clean])
    assert not torch.allclose(seen["x_t"][~clean], V.to_flow(x0)[~clean])


def test_logit_normal_t_is_in_unit_interval_and_seeded():
    g = torch.Generator().manual_seed(0)
    t = V.sample_t_logit_normal(1000, g)
    assert t.min() > 0 and t.max() < 1 and 0.4 < t.mean() < 0.6
    assert 0.19 < t.std() < 0.23, "sigmoid(N(0,1)) has std ~0.21; uniform would be 0.29"
    assert torch.equal(V.sample_t_logit_normal(5, torch.Generator().manual_seed(1)),
                       V.sample_t_logit_normal(5, torch.Generator().manual_seed(1)))


def test_euler_and_heun_recover_x0_with_oracle_velocity():
    """Straight-line oracle: one Euler step (or any number of Euler/Heun steps) must land on x0.
    Frame 0 is given clean; a Spy checks the model sees it clean at *every* call (also the Heun
    midpoint) and lies about its velocity there, so a sampler that forgets to re-impose the clean
    frames between steps drifts and fails."""
    x0 = torch.rand(2, 4, 1, 8, 8)
    clean = torch.zeros(2, 4, dtype=torch.bool)
    clean[:, 0] = True
    oracle = OracleModel(x0)
    calls = []

    class Spy(torch.nn.Module):
        def forward(self, x_t, t, ids, mask, clean_mask=None):
            calls.append(t[0].item())
            assert torch.equal(x_t[clean], V.to_flow(x0)[clean]), f"clean frame not clean at t={t[0].item():.3f}"
            v = oracle(x_t, t, ids, mask, clean_mask)
            return v + clean.view(2, 4, 1, 1, 1).float()          # bogus velocity on the clean frame

    ids, mask = torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.bool)
    for method, steps, n_calls in (("euler", 1, 1), ("euler", 7, 7), ("heun", 3, 5)):
        calls.clear()
        out = V.sample(Spy(), ids, mask, x0, clean, steps=steps, method=method, generator=torch.Generator().manual_seed(0))
        torch.testing.assert_close(out, x0, rtol=1e-4, atol=1e-4)
        assert len(calls) == n_calls, f"{method}/{steps}: {len(calls)} model calls (last Heun step is Euler)"


def test_heun_beats_euler_on_curved_velocity():
    """v(x, t) = 2 t c has no x-dependence and the exact answer x0 = x1 - c. A straight-line oracle
    cannot tell Heun from Euler; this one can: with 4 steps Euler's error is 0.25|c|, Heun's 0.0625|c|."""
    c = torch.randn(1, 2, 1, 4, 4)
    x1 = {}

    class Curved(torch.nn.Module):
        def forward(self, x_t, t, ids, mask, clean_mask=None):
            if t[0].item() == 1.0 and "x" not in x1:
                x1["x"] = x_t.clone()
            return 2.0 * t.view(-1, 1, 1, 1, 1) * c

    ids, mask = torch.zeros(1, 3, dtype=torch.long), torch.ones(1, 3, dtype=torch.bool)
    clean = torch.zeros(1, 2, dtype=torch.bool)
    cond = torch.zeros(1, 2, 1, 4, 4)
    errs = {}
    for method in ("euler", "heun"):
        x1.clear()
        g = torch.Generator().manual_seed(0)
        out = V.sample(Curved(), ids, mask, cond, clean, steps=4, method=method, generator=g)
        exact = V.from_flow(x1["x"] - c)
        errs[method] = (out - exact).abs().mean().item()
    assert errs["euler"] > 0.02, "Euler must not be exact here"
    assert errs["heun"] < 0.35 * errs["euler"], f"Heun {errs['heun']:.4f} vs Euler {errs['euler']:.4f}"


# =========================================================================== #
# §5 conditioning
# =========================================================================== #


def test_sampler_keeps_clean_frames_exact_and_guidance_one_is_unguided():
    cfg = tiny_cfg()
    torch.manual_seed(2)
    m = V.VideoDiT(cfg)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    cond = torch.rand(2, cfg.num_frames, 1, cfg.frame_size, cfg.frame_size)
    ids = torch.randint(0, cfg.vocab_size, (2, cfg.text_len))
    mask = torch.ones(2, cfg.text_len, dtype=torch.bool)
    clean = V.make_clean_mask(2, cfg.num_frames, torch.tensor([1, 2]))
    out = V.sample(m, ids, mask, cond, clean, steps=4, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out[clean], cond[clean])
    x = torch.rand(2, cfg.num_frames, 1, cfg.frame_size, cfg.frame_size)
    t = torch.full((2,), 0.5)
    torch.testing.assert_close(V.predict_velocity(m, x, t, ids, mask, guidance=1.0), m(x, t, ids, mask))
    v_c, v_u = m(x, t, ids, mask), m(x, t, ids, torch.zeros_like(mask))
    torch.testing.assert_close(V.predict_velocity(m, x, t, ids, mask, guidance=3.0), v_u + 3.0 * (v_c - v_u))


def test_condition_dropout_rates_and_masks():
    B = 4000
    tm = torch.ones(B, 6, dtype=torch.bool)
    cm = V.make_clean_mask(B, 8, 1)
    g = torch.Generator().manual_seed(0)
    tm2, cm2 = V.apply_condition_dropout(tm, cm, p_text=0.1, p_frames=0.25, generator=g)
    assert abs((~tm2[:, 0]).float().mean().item() - 0.1) < 0.02
    assert abs((~cm2[:, 0]).float().mean().item() - 0.25) < 0.03
    assert not cm2[:, 1:].any()
    tm3, cm3 = V.apply_condition_dropout(tm, cm, 0.0, 0.0, g)
    assert torch.equal(tm3, tm) and torch.equal(cm3, cm)


# =========================================================================== #
# §6 evaluation
# =========================================================================== #


def test_metrics_sanity(data):
    video, clips = data.sample(8, torch.Generator().manual_seed(11))
    assert V.psnr(video, video).min() > 90
    torch.testing.assert_close(V.ssim(video, video), torch.ones(8), atol=1e-4, rtol=0)
    noisy = (video + 0.1 * torch.randn_like(video)).clamp(0, 1)
    assert V.psnr(noisy, video).max() < 30 and V.ssim(noisy, video).max() < 0.99
    cm = V.make_clean_mask(8, data.T, 2)
    base = V.repeat_last_frame_baseline(video, cm)
    assert torch.equal(base[:, :2], video[:, :2]) and torch.equal(base[:, 3], video[:, 1])
    frame = torch.zeros(1, 2, 1, 8, 8)
    frame[0, 0, 0, 2, 3] = 1.0
    frame[0, 1, 0, 5, 3] = 1.0
    torch.testing.assert_close(V.centroid(frame)[0], torch.tensor([[2.0, 3.0], [5.0, 3.0]]), atol=1e-3, rtol=0)
    assert V.motion_direction(frame, k=1).tolist() == [[1, 0]]


def test_direction_accuracy_is_one_on_ground_truth_and_chance_on_shuffled(data):
    video, clips = data.sample(48, torch.Generator().manual_seed(5))
    assert V.direction_accuracy(video, clips) == 1.0
    perm = torch.randperm(48, generator=torch.Generator().manual_seed(0))
    assert V.direction_accuracy(video[perm], clips) < 0.5


# =========================================================================== #
# §7 autoregressive-in-time
# =========================================================================== #


def test_autoregressive_sampling_with_oracle_reproduces_video():
    """num_cond=2, chunk=3, T=8 → the model must be called with 2 clean frames (chunk 1) and then 5
    (chunk 2), each time seeing the committed frames clean. One-shot generation (ignoring chunk)
    only ever shows 2."""
    x0 = torch.rand(2, 8, 1, 8, 8)
    oracle = OracleModel(x0)
    counts = []

    class Spy(torch.nn.Module):
        def forward(self, x_t, t, ids, mask, clean_mask=None):
            assert clean_mask is not None
            counts.append(int(clean_mask[0].sum()))
            assert torch.equal(x_t[clean_mask], V.to_flow(x0)[clean_mask])
            return oracle(x_t, t, ids, mask, clean_mask)

    ids, mask = torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.bool)
    out = V.sample_autoregressive(Spy(), ids, mask, x0, num_cond=2, chunk=3, steps=2,
                                  generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(out, x0, rtol=1e-4, atol=1e-4)
    assert set(counts) == {2, 5} and counts == sorted(counts), counts


def test_play_helpers_synthesise_and_roundtrip(tmp_path):
    """The `play` CLI helpers: a first frame with the requested digit classes, and prefix I/O."""
    from nano_everything.video import train as VT
    imgs, labels = fake_mnist()
    world = V.MovingMNIST(imgs, labels, frame_size=32, digit_size=14, num_frames=4, max_digits=2)
    g = torch.Generator().manual_seed(0)
    want = [int(labels[0]), int(labels[1])] if labels[0] != labels[1] else [int(labels[0])]
    frame, idx, starts = VT.synth_first_frame(world, want, g)        # (1, 1, 32, 32), digit ids, starts
    assert len(idx) == len(starts) == len(want) and all(int(labels[i]) == w for i, w in zip(idx, want))
    assert frame.shape == (1, 1, 32, 32) and 0 < frame.sum() and frame.max() <= 1.0
    video = torch.rand(4, 1, 32, 32)
    np.savez(tmp_path / "v.npz", video=video.numpy())
    torch.testing.assert_close(VT.load_frames(str(tmp_path / "v.npz"), 32), video)
    VT.save_gif(str(tmp_path / "v.gif"), video, scale=1)
    back = VT.load_frames(str(tmp_path / "v.gif"), 32)
    assert back.shape == video.shape and (back - video).abs().max() < 2 / 255   # 8-bit quantisation only


# =========================================================================== #
# GPU: short training must reduce the loss; the trained checkpoint must beat the baseline
# =========================================================================== #


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_short_training_reduces_loss(data):
    dev = "cuda"
    imgs, labs = fake_mnist(200, seed=1)
    world = V.MovingMNIST(imgs, labs, frame_size=32, digit_size=14, num_frames=8, max_digits=1, device=dev)
    codec = V.TextCodec("results/tinystories_bpe_10k_vocab.pkl", "results/tinystories_bpe_10k_merges.pkl")
    cfg = V.VideoDiTConfig(frame_size=32, num_frames=8, patch=4, d_model=128, num_layers=4, num_heads=4, d_ff=344,
                           vocab_size=codec.vocab_size, text_len=codec.text_len)
    torch.manual_seed(0)
    model = V.VideoDiT(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    g = torch.Generator(device=dev).manual_seed(0)
    losses = []
    for step in range(400):
        video, clips = world.sample(32, g)
        ids, mask = codec.encode([c.text for c in clips], dev)
        cm = V.make_clean_mask(32, 8, 1, dev)
        loss = V.flow_matching_loss(model, video, ids, mask, cm, g)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    first, last = sum(losses[:20]) / 20, sum(losses[-20:]) / 20
    assert math.isfinite(last) and last < 0.5 * first, (first, last)
    rep, *_ = V.evaluate(model, world, codec, num_clips=16, num_cond=1, steps=8, device=dev)
    assert math.isfinite(rep.psnr_model)


CKPT = os.environ.get("VIDEO_CKPT", str(ckpt_path("video", "final.pt")))
MNIST_DIR = DATA_ROOT / "video"


@pytest.mark.skipif(not CUDA or not os.path.exists(CKPT) or not (MNIST_DIR / "train-images-idx3-ubyte").exists(),
                    reason="needs CUDA, the trained checkpoint and the MNIST files")
def test_trained_checkpoint_beats_repeat_last_frame_and_follows_text():
    dev = "cuda"
    ck = torch.load(CKPT, map_location=dev)
    cfg = V.VideoDiTConfig(**ck["cfg"])
    a = ck["args"]
    images, labels = V.load_mnist(str(MNIST_DIR))
    world = V.MovingMNIST(images, labels, cfg.frame_size, a["digit_size"], cfg.num_frames, a["max_digits"], device=dev)
    codec = V.TextCodec("results/tinystories_bpe_10k_vocab.pkl", "results/tinystories_bpe_10k_merges.pkl", cfg.text_len)
    model = V.VideoDiT(cfg).to(dev).eval()
    model.load_state_dict(ck["model"])
    rep, *_ = V.evaluate(model, world, codec, num_clips=64, num_cond=1, steps=32, device=dev)
    assert rep.psnr_model > rep.psnr_repeat_last + 2.0, rep
    assert rep.direction_acc > 0.5, rep
