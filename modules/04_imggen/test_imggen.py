"""Tests for the image-generation tutorial (modules/04_imggen/README.md).

    IMGGEN_IMPL=reference python -m pytest modules/04_imggen/test_imggen.py      # default
    IMGGEN_IMPL=skeleton  python -m pytest modules/04_imggen/test_imggen.py

CPU tests run in well under a minute on a tiny config; GPU-marked tests are skipped
without CUDA.
"""

from __future__ import annotations

import importlib
import os

import pytest
import torch

IMPL = os.environ.get("IMGGEN_IMPL", "reference")
CUDA = torch.cuda.is_available()


def _impl():
    return importlib.import_module(f"nano_everything.imggen.{IMPL}")


@pytest.fixture
def G():
    return _impl()


def _tiny_cfg(G, **kw):
    base = dict(image_size=16, patch=4, vocab_size=50, max_text_len=6, d_model=32, n_layers=2,
                n_heads=4, d_ff=64, d_cond=32)
    base.update(kw)
    return G.ImgGenConfig(**base)


def _batch(G, cfg, b=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    imgs = torch.rand(b, 3, cfg.image_size, cfg.image_size, generator=g) * 2 - 1
    text = torch.randint(0, cfg.vocab_size, (b, cfg.max_text_len), generator=g)
    lens = torch.tensor(([cfg.max_text_len, 3, 1] * b)[:b])
    mask = torch.arange(cfg.max_text_len)[None] < lens[:, None]
    return imgs, text, mask


# =========================================================================== #
# §1 flow matching
# =========================================================================== #


def test_path_and_velocity_identities(G):
    g = torch.Generator().manual_seed(0)
    x0, eps = torch.randn(4, 3, 8, 8, generator=g), torch.randn(4, 3, 8, 8, generator=g)
    t = torch.tensor([0.1, 0.5, 0.9, 0.999])
    xt = G.interpolate(x0, eps, t)
    assert torch.allclose(G.interpolate(x0, eps, torch.zeros(4)), x0)
    assert torch.allclose(G.interpolate(x0, eps, torch.ones(4)), eps)
    v = G.velocity_target(x0, eps)
    torch.testing.assert_close(G.x0_from_velocity(xt, v, t), x0, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(G.eps_from_velocity(xt, v, t), eps, rtol=1e-5, atol=1e-5)
    # score of N((1-t)x0, t² I) at x_t is -(x_t - (1-t) x0) / t² = -eps / t
    torch.testing.assert_close(G.score_from_velocity(xt, v, t), -eps / t.view(-1, 1, 1, 1), rtol=1e-4, atol=1e-4)
    # path is a straight line: the finite difference of x_t in t equals v
    dt = 1e-3
    fd = (G.interpolate(x0, eps, t + dt) - G.interpolate(x0, eps, t - dt)) / (2 * dt)
    torch.testing.assert_close(fd, v, rtol=1e-3, atol=1e-3)


def test_loss_and_mask(G):
    g = torch.Generator().manual_seed(1)
    x0, eps, v = (torch.randn(2, 3, 4, 4, generator=g) for _ in range(3))
    assert torch.isclose(G.flow_matching_loss(v, x0, eps), ((v - (eps - x0)) ** 2).mean())
    assert G.flow_matching_loss(eps - x0, x0, eps).item() == 0.0
    mask = torch.zeros(2, 1, 4, 4)
    mask[:, :, :2] = 1
    expected = ((v - (eps - x0)) ** 2)[:, :, :2].mean()
    assert torch.isclose(G.flow_matching_loss(v, x0, eps, mask), expected)


def test_timestep_samplers(G):
    g = torch.Generator().manual_seed(2)
    u = G.sample_timesteps(20000, "uniform", g)
    assert u.min() > 0 and u.max() < 1 and abs(u.mean() - 0.5) < 0.01
    ln = G.sample_timesteps(20000, "logit_normal", g)
    assert ln.min() > 0 and ln.max() < 1
    # logit-normal piles mass at intermediate t: fewer samples in the tails than uniform
    tails_u = ((u < 0.05) | (u > 0.95)).float().mean()
    tails_ln = ((ln < 0.05) | (ln > 0.95)).float().mean()
    assert tails_ln < 0.5 * tails_u
    # shifting the mean moves the mode toward noisier timesteps
    assert G.sample_timesteps(20000, "logit_normal", g, mean=1.0).mean() > 0.6


def test_gaussian_oracle_and_samplers(G):
    """For x0 ~ N(0, I) the optimal velocity is known in closed form; least-squares on data
    must recover it, and integrating it from noise must give unit-variance samples."""
    g = torch.Generator().manual_seed(3)
    n = 200000
    x0, eps = torch.randn(n, generator=g), torch.randn(n, generator=g)
    for tv in (0.2, 0.5, 0.8):
        t = torch.full((n,), tv)
        xt = G.interpolate(x0, eps, t)
        v = G.velocity_target(x0, eps)
        coef = (xt * v).sum() / (xt * xt).sum()                    # least-squares slope of v on x_t
        oracle = G.optimal_gaussian_velocity(torch.ones(1), torch.tensor([tv]))
        assert abs(coef - oracle.item()) < 0.02, (tv, coef, oracle)
    v_fn = G.optimal_gaussian_velocity
    x1 = torch.randn(50000, generator=g)
    for sampler, steps, tol in ((G.euler_sample, 200, 0.03), (G.heun_sample, 50, 0.03)):
        out = sampler(v_fn, x1, steps)
        assert abs(out.std() - 1.0) < tol and abs(out.mean()) < 0.02, (sampler.__name__, out.std())
    # Heun is higher order: same budget of model calls (2 per step), much closer to the ODE
    # solution than Euler on a single trajectory
    x1 = torch.randn(1000, generator=g)
    fine = G.heun_sample(v_fn, x1, 2000)
    err_euler = (G.euler_sample(v_fn, x1, 20) - fine).abs().mean()
    err_heun = (G.heun_sample(v_fn, x1, 10) - fine).abs().mean()
    assert err_heun < err_euler


def test_samplers_are_exact_for_linear_velocity(G):
    """A velocity field constant in x and t makes Euler exact in one step."""
    v_fn = lambda x, t: torch.full_like(x, 2.0)  # noqa: E731
    x1 = torch.zeros(5, 2)
    torch.testing.assert_close(G.euler_sample(v_fn, x1, 1), torch.full_like(x1, -2.0))
    torch.testing.assert_close(G.euler_sample(v_fn, x1, 7), torch.full_like(x1, -2.0))
    torch.testing.assert_close(G.heun_sample(v_fn, x1, 3), torch.full_like(x1, -2.0))


# =========================================================================== #
# §2 DiT pieces
# =========================================================================== #


def test_patchify_roundtrip_and_order(G):
    img = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(2, 3, 8, 8)
    tok = G.patchify(img, 4)
    assert tok.shape == (2, 4, 48)
    torch.testing.assert_close(G.unpatchify(tok, 4, 3, 8, 8), img)
    # token 1 is patch (row 0, col 1): its first element is img[0, 0, 0, 4] in (p, p, C) order
    assert tok[0, 1, 0] == img[0, 0, 0, 4]
    assert tok[0, 1, 1] == img[0, 1, 0, 4]       # channel moves fastest within a patch
    assert tok[0, 2, 0] == img[0, 0, 4, 0]       # token 2 is patch (row 1, col 0)
    pos = G.grid_positions(2, 2)
    assert pos.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]


def test_multi_axis_rope_reduces_to_1d_for_text(G):
    from nano_everything.core.modules import RotaryPositionalEmbedding
    torch.manual_seed(0)  # fixed draw: the 1e-5 comparison against the 1-D reference is otherwise flaky
    d_head, n = 16, 7
    rope = G.MultiAxisRoPE(theta=10000.0, d_head=d_head, sections=(2, 3, 3))
    x = torch.randn(2, 4, n, d_head)                       # B h N d
    p = torch.arange(n)
    pos = p[:, None].expand(n, 3)[None, None].expand(2, 1, n, 3)
    ref = RotaryPositionalEmbedding(10000.0, d_head, 64)(x, p)
    torch.testing.assert_close(rope(x, pos), ref, rtol=1e-5, atol=1e-5)
    # rotations preserve norms and are relative: shifting all positions preserves q·k
    q, k = torch.randn(1, 1, 3, d_head), torch.randn(1, 1, 3, d_head)
    pos3 = torch.tensor([[[0, 0, 0], [0, 2, 1], [0, 1, 3]]])[:, None]
    s1 = rope(q, pos3) @ rope(k, pos3).transpose(-1, -2)
    s2 = rope(q, pos3 + 5) @ rope(k, pos3 + 5).transpose(-1, -2)
    torch.testing.assert_close(s1, s2, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(rope(q, pos3).norm(dim=-1), q.norm(dim=-1), rtol=1e-5, atol=1e-5)
    # a token differing only on the w axis must still differ (its section has >0 pairs)
    pw = torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 0, 2]]])[:, None]
    assert not torch.allclose(rope(q, pw)[..., 1, :], rope(q, pw)[..., 2, :])
    with pytest.raises(AssertionError):
        G.MultiAxisRoPE(10000.0, d_head, (2, 2, 2))
    # contiguous (Qwen2-VL) layout also reduces to 1-D RoPE on text ...
    rope_c = G.MultiAxisRoPE(10000.0, d_head, (2, 3, 3), interleaved=False)
    torch.testing.assert_close(rope_c(x, pos), ref, rtol=1e-5, atol=1e-5)
    # ... but hands the w axis only the slowest frequencies, while interleaving spreads them
    assert rope_c.axis.tolist() == [0, 0, 1, 1, 1, 2, 2, 2]
    assert rope.axis.tolist() == [0, 1, 2, 0, 1, 2, 1, 2]
    fastest_third = rope.inv_freq.argsort(descending=True)[:3]
    assert set(rope.axis[fastest_third].tolist()) == {0, 1, 2}, "every axis gets a high frequency"
    # consequence: with contiguous sections two columns 1 apart are almost the same key
    q1 = torch.randn(1, 1, 1, d_head)
    cols = torch.tensor([[[0, 0, 0], [0, 0, 1]]])[:, None]
    def col_gap(r):
        out = r(q1.expand(1, 1, 2, d_head), cols)
        return (out[..., 0, :] - out[..., 1, :]).norm() / q1.norm()
    assert col_gap(rope_c) < 0.1 * col_gap(rope)


def test_multi_axis_rope_per_axis_ladders(G):
    # FLUX family: every axis owns a full ladder over its own slice of pairs
    sections = (2, 3, 3)
    rope = G.MultiAxisRoPE(10000.0, 16, sections, per_axis=True)
    start = 0
    for a, n in enumerate(sections):
        sl = slice(start, start + n)
        assert (rope.axis[sl] == a).all()
        torch.testing.assert_close(rope.inv_freq[sl], 10000.0 ** (-torch.arange(n).float() / n))
        start += n
    assert (rope.inv_freq.view(-1)[[0, 2, 5]] == 1.0).all(), "each axis starts its own ladder at frequency 1"
    # still a relative encoding: shifting all positions by a constant leaves q·k invariant
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(1, 4, 16, generator=g), torch.randn(1, 4, 16, generator=g)
    pos = torch.randint(0, 20, (1, 4, 3), generator=g)
    shift = torch.tensor([5, 7, 11])
    s1 = rope(q, pos) @ rope(k, pos).transpose(-1, -2)
    s2 = rope(q, pos + shift) @ rope(k, pos + shift).transpose(-1, -2)
    torch.testing.assert_close(s1, s2, rtol=1e-4, atol=1e-4)
    # and it differs from the shared-ladder layout
    shared = G.MultiAxisRoPE(10000.0, 16, sections, interleaved=False)
    assert not torch.allclose(shared.inv_freq, rope.inv_freq)


def test_adaln_zero_blocks_are_identity_at_init(G):
    cfg = _tiny_cfg(_impl())
    rope = G.MultiAxisRoPE(cfg.rope_theta, cfg.d_head, cfg.sections())
    blk = G.DiTBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.d_cond, rope)
    x = torch.randn(2, 5, cfg.d_model)
    c = torch.randn(2, cfg.d_cond)
    pos = torch.zeros(2, 5, 3, dtype=torch.long)
    torch.testing.assert_close(blk(x, c, pos), x)
    fin = G.FinalLayer(cfg.d_model, cfg.d_cond, 12)
    assert torch.equal(fin(x, c), torch.zeros(2, 5, 12))
    # after perturbing the gates the block is no longer the identity (it is actually wired)
    with torch.no_grad():
        blk.adaLN.weight.normal_(std=0.1)
    assert not torch.allclose(blk(x, c, pos), x)
    # modulation semantics
    torch.testing.assert_close(G.modulate(x, torch.zeros(2, cfg.d_model), torch.zeros(2, cfg.d_model)), x)


def test_timestep_embedder_features_known_values(G):
    emb = G.TimestepEmbedder(d_cond=8, freq_dim=16)
    f0 = emb.features(torch.tensor([0.0]))
    assert f0.shape == (1, 16)
    torch.testing.assert_close(f0[0], torch.cat([torch.ones(8), torch.zeros(8)]))        # cos block first
    f = emb.features(torch.tensor([0.001, 0.5]))                                         # args = freqs, 500·freqs
    freqs = 10000 ** (-torch.arange(8) / 8)
    torch.testing.assert_close(f[0, :8], torch.cos(freqs), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(f[0, 8:], torch.sin(freqs), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(f[1, 8], torch.sin(torch.tensor(500.0)), rtol=1e-4, atol=1e-4)   # the 1000·t scale
    out = emb(torch.tensor([0.3, 0.7]))
    assert out.shape == (2, 8)


def test_mmdit_dual_stream_block(G):
    cfg = _tiny_cfg(_impl())
    rope = G.MultiAxisRoPE(cfg.rope_theta, cfg.d_head, cfg.sections())
    torch.manual_seed(0)
    dual = G.MMDiTBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.d_cond, rope)
    x = torch.randn(2, 10, cfg.d_model)
    c = torch.randn(2, cfg.d_cond)
    pos = torch.arange(10)[:, None].expand(10, 3)[None].expand(2, 10, 3)
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[1, 2:4] = False                                   # padded text keys in row 1
    # 1. zero-init adaLN → identity
    torch.testing.assert_close(dual(x, c, pos, mask, n_text=4), x)
    # 2. tie both streams to one DiTBlock (with live gates) → equals DiTBlock exactly
    single = G.DiTBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.d_cond, rope)
    with torch.no_grad():
        for p in single.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    dual.txt.load_state_dict(single.state_dict())
    dual.img.load_state_dict(single.state_dict())
    torch.testing.assert_close(dual(x, c, pos, mask, n_text=4), single(x, c, pos, mask), rtol=1e-5, atol=1e-5)
    # 3. two streams are really used, joined only through attention
    with torch.no_grad():
        dual.txt.ffn.w1.weight.add_(torch.randn_like(dual.txt.ffn.w1.weight) * 0.5)
    out = dual(x, c, pos, mask, n_text=4)
    ref = single(x, c, pos, mask)
    assert not torch.allclose(out[:, :4], ref[:, :4]), "text stream has its own FFN"
    torch.testing.assert_close(out[:, 4:], ref[:, 4:], rtol=1e-5, atol=1e-5), "an FFN change in the text stream is invisible to image tokens within one block"
    with torch.no_grad():
        dual.txt.attn.v_proj.weight.add_(torch.randn_like(dual.txt.attn.v_proj.weight) * 0.5)
    out = dual(x, c, pos, mask, n_text=4)
    assert not torch.allclose(out[:, 4:], ref[:, 4:]), "but a change to the text stream's values reaches image tokens via joint attention"
    # 4. the full model builds and runs with dual_stream=True
    m = G.InContextDiT(_tiny_cfg(_impl(), dual_stream=True))
    imgs, text, tmask = _batch(G, cfg)
    r, _ = G.make_reference(imgs, "colorize")
    assert m(imgs, torch.rand(3), text, tmask, r).shape == imgs.shape


def test_attention_key_mask_blocks_padded_keys(G):
    cfg = _tiny_cfg(_impl())
    rope = G.MultiAxisRoPE(cfg.rope_theta, cfg.d_head, cfg.sections())
    attn = G.Attention(cfg.d_model, cfg.n_heads, rope)
    x = torch.randn(1, 6, cfg.d_model)
    pos = torch.arange(6)[:, None].expand(6, 3)[None]
    mask = torch.tensor([[True, True, True, False, False, False]])
    out = attn(x, pos, mask)
    x2 = x.clone()
    x2[:, 3:] = torch.randn(1, 3, cfg.d_model)                # change only masked keys
    out2 = attn(x2, pos, mask)
    torch.testing.assert_close(out[:, :3], out2[:, :3], rtol=1e-5, atol=1e-5)
    assert not torch.allclose(attn(x, pos, None)[:, :3], out[:, :3])


def test_fused_attention_matches_assignment_sdpa(G):
    cfg = _tiny_cfg(_impl())
    rope = G.MultiAxisRoPE(cfg.rope_theta, cfg.d_head, cfg.sections())
    torch.manual_seed(0)
    a_fused = G.Attention(cfg.d_model, cfg.n_heads, rope, fused=True)
    a_ref = G.Attention(cfg.d_model, cfg.n_heads, rope, fused=False)
    a_ref.load_state_dict(a_fused.state_dict())
    x = torch.randn(2, 9, cfg.d_model)
    pos = torch.arange(9)[:, None].expand(9, 3)[None].expand(2, 9, 3)
    mask = torch.ones(2, 9, dtype=torch.bool)
    mask[1, 5:] = False
    torch.testing.assert_close(a_fused(x, pos, mask), a_ref(x, pos, mask), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(a_fused(x, pos, None), a_ref(x, pos, None), rtol=1e-4, atol=1e-5)


# =========================================================================== #
# §3 in-context conditioning
# =========================================================================== #


def test_position_ids_layout(G):
    pos = G.build_position_ids(text_len=3, grid=2, batch=2)
    assert pos.shape == (2, 3 + 4 + 4, 3)
    p = pos[0].tolist()
    assert p[:3] == [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
    assert p[3:7] == [[3, 3, 3], [3, 3, 4], [3, 4, 3], [3, 4, 4]]        # ref: t = L, spatial from L
    assert p[7:] == [[5, 5, 5], [5, 5, 6], [5, 6, 5], [5, 6, 6]]         # target: offset by G on all axes
    ref_hw = [r[1:] for r in p[3:7]]
    tgt_hw = [[a - 2 for a in r[1:]] for r in p[7:]]
    assert ref_hw == tgt_hw, "ref and target share spatial coordinates up to the offset"
    assert len({tuple(r) for r in p}) == len(p), "no two tokens share a position triple"


def test_build_sequence_layout_and_key_mask(G):
    cfg = _tiny_cfg(_impl())
    torch.manual_seed(0)
    m = G.InContextDiT(cfg)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    imgs, text, mask = _batch(G, cfg)                     # text lengths 6, 3, 1
    ref, _ = G.make_reference(imgs, "colorize")
    L, G2 = cfg.max_text_len, cfg.grid ** 2
    drop_text = torch.tensor([False, True, False])
    drop_ref = torch.tensor([False, False, True])
    h, key_mask, pos = m.build_sequence(imgs, text, mask, ref, drop_text, drop_ref)
    assert h.shape == (3, L + 2 * G2, cfg.d_model) and key_mask.shape == (3, L + 2 * G2) and pos.shape == (3, L + 2 * G2, 3)
    assert torch.equal(pos, G.build_position_ids(L, cfg.grid, 3))
    # key mask: padded text slots are dropped, a dropped caption keeps exactly slot 0, images are always keys
    assert torch.equal(key_mask[0, :L], mask[0]) and torch.equal(key_mask[2, :L], mask[2])
    assert key_mask[1, 0] and not key_mask[1, 1:L].any()
    assert key_mask[:, L:].all()
    # content: each segment is its embedding plus the segment's type embedding
    te = m.type_embed(torch.arange(3))
    torch.testing.assert_close(h[0, :L], m.text_embed(text[0]) + te[0])
    torch.testing.assert_close(h[1, :L], m.null_text[None].expand(L, -1) + te[0])                  # dropped text
    torch.testing.assert_close(h[0, L:L + G2], m.ref_in(G.patchify(ref, cfg.patch))[0] + te[1])
    torch.testing.assert_close(h[2, L:L + G2], m.null_ref[None].expand(G2, -1) + te[1])            # dropped ref
    torch.testing.assert_close(h[:, L + G2:], m.tgt_in(G.patchify(imgs, cfg.patch)) + te[2])
    # defaults: no drops
    h2, km2, _ = m.build_sequence(imgs, text, mask, ref)
    assert torch.equal(km2[:, :L], mask)
    torch.testing.assert_close(h2[0], h[0])


def test_model_shapes_and_zero_init(G):
    cfg = _tiny_cfg(_impl())
    m = G.InContextDiT(cfg)
    imgs, text, mask = _batch(G, cfg)
    ref, drop = G.make_reference(imgs, "colorize")
    t = torch.rand(3)
    v = m(imgs, t, text, mask, ref)
    assert v.shape == imgs.shape
    assert torch.equal(v, torch.zeros_like(v)), "zero-init final layer → v = 0 at init"
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params > 0


def test_loss_only_depends_on_target_and_conditioning_flows(G):
    cfg = _tiny_cfg(_impl())
    torch.manual_seed(0)
    m = G.InContextDiT(cfg)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)                # leave the identity init
    imgs, text, mask = _batch(G, cfg)
    ref, _ = G.make_reference(imgs, "colorize")
    t = torch.full((3,), 0.5)
    v = m(imgs, t, text, mask, ref)
    # changing the caption changes the velocity (text is attended) ...
    text2 = (text + 1) % cfg.vocab_size
    assert not torch.allclose(m(imgs, t, text2, mask, ref), v)
    # ... but changing PADDED caption slots does not (key mask)
    text3 = text.clone()
    text3[1, 3:] = (text3[1, 3:] + 7) % cfg.vocab_size       # row 1 has length 3
    torch.testing.assert_close(m(imgs, t, text3, mask, ref)[1], v[1], rtol=1e-5, atol=1e-5)
    # changing the reference changes the velocity
    ref2 = ref.clone()
    ref2[:, :3] *= -1
    assert not torch.allclose(m(imgs, t, text, mask, ref2), v)
    # dropped text: the caption no longer matters, dropped ref: the reference no longer matters
    ones = torch.ones(3, dtype=torch.bool)
    torch.testing.assert_close(m(imgs, t, text, mask, ref, drop_text=ones), m(imgs, t, text2, mask, ref, drop_text=ones))
    torch.testing.assert_close(m(imgs, t, text, mask, ref, drop_ref=ones), m(imgs, t, text, mask, ref2, drop_ref=ones))
    # rows are independent: batch element 0 is unaffected by element 2
    imgs_b = imgs.clone()
    imgs_b[2] = torch.randn_like(imgs[2])
    torch.testing.assert_close(m(imgs_b, t, text, mask, ref)[0], v[0], rtol=1e-5, atol=1e-5)


def test_training_step_reduces_loss_on_a_fixed_batch(G):
    cfg = _tiny_cfg(_impl())
    torch.manual_seed(0)
    m = G.InContextDiT(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    imgs, text, mask = _batch(G, cfg, b=8)
    ref, drop_ref = G.make_reference(imgs, "colorize")
    g = torch.Generator().manual_seed(0)
    eps = torch.randn(imgs.shape, generator=g)
    t = torch.full((8,), 0.5)
    xt = G.interpolate(imgs, eps, t)
    first = None
    for _ in range(60):
        v = m(xt, t, text, mask, ref, drop_ref=drop_ref)
        loss = G.flow_matching_loss(v, imgs, eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.5 * first, (first, loss.item())


# =========================================================================== #
# §4 classifier-free guidance
# =========================================================================== #


def test_cfg_scale_one_is_exactly_conditional_and_drop_masks(G):
    cfg = _tiny_cfg(_impl())
    torch.manual_seed(1)
    m = G.InContextDiT(cfg)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    imgs, text, mask = _batch(G, cfg)
    ref, _ = G.make_reference(imgs, "inpaint", torch.Generator().manual_seed(0))
    t = torch.full((3,), 0.3)
    v_c = m(imgs, t, text, mask, ref)
    assert torch.equal(G.cfg_velocity(m, imgs, t, text, mask, ref, scale=1.0), v_c)
    ones = torch.ones(3, dtype=torch.bool)
    v_u = m(imgs, t, text, mask, ref, drop_text=ones, drop_ref=ones)
    torch.testing.assert_close(G.cfg_velocity(m, imgs, t, text, mask, ref, scale=3.0), v_u + 3.0 * (v_c - v_u))
    # scale 0 is the unconditional velocity
    torch.testing.assert_close(G.cfg_velocity(m, imgs, t, text, mask, ref, scale=0.0), v_u)
    # sampling with scale 1 equals the plain conditional sampler, same noise
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    a = G.sample(m, text, mask, ref, steps=4, scale=1.0, generator=g1)
    x1 = torch.randn(imgs.shape, generator=g2)
    b = G.euler_sample(lambda x, tt: m(x, tt, text, mask, ref), x1, 4).clamp(-1, 1)
    torch.testing.assert_close(a, b)
    assert a.min() >= -1 and a.max() <= 1
    dt, dr = G.drop_conditions(10000, 0.1, 0.5, torch.Generator().manual_seed(0))
    assert abs(dt.float().mean() - 0.1) < 0.02 and abs(dr.float().mean() - 0.5) < 0.02


# =========================================================================== #
# §5 tasks
# =========================================================================== #


def test_make_reference_and_baselines(G):
    g = torch.Generator().manual_seed(0)
    imgs = torch.rand(4, 3, 16, 16, generator=g) * 2 - 1
    ref, drop = G.make_reference(imgs, "colorize")
    assert ref.shape == (4, 4, 16, 16) and not drop.any()
    assert torch.allclose(ref[:, 0], ref[:, 1]) and torch.allclose(ref[:, 1], ref[:, 2])   # gray
    assert ref[:, 3].abs().max() == 0
    torch.testing.assert_close(G.copy_baseline(ref, "colorize"), G.to_gray(imgs))
    gray_psnr = G.psnr(G.to_gray(imgs), imgs)
    assert (gray_psnr > 5).all()
    ref, drop = G.make_reference(imgs, "inpaint", torch.Generator().manual_seed(1))
    m = ref[:, 3:4]
    frac = m.flatten(1).mean(1)
    assert ((frac > 0.3 * 0.3 - 1e-6) & (frac < 0.6 * 0.6 + 1e-6)).all()
    assert (ref[:, :3] * m).abs().max() == 0, "hole is zeroed"
    torch.testing.assert_close(ref[:, :3] * (1 - m), imgs * (1 - m))
    base = G.copy_baseline(ref, "inpaint")
    torch.testing.assert_close(base * (1 - m), imgs * (1 - m))             # visible pixels copied
    vis = 1 - m
    mean_vis = (imgs * vis).sum((2, 3), keepdim=True) / vis.sum((2, 3), keepdim=True)   # (B, 3, 1, 1)
    torch.testing.assert_close(base * m, mean_vis.expand_as(imgs) * m)      # hole = mean visible colour per channel
    assert not torch.allclose(base * m, torch.zeros_like(base)), "the hole must be filled, not left at zero"
    ref, drop = G.make_reference(imgs, "t2i")
    assert drop.all() and ref.abs().max() == 0
    with pytest.raises(ValueError):
        G.make_reference(imgs, "sharpen")


# =========================================================================== #
# §6 evaluation
# =========================================================================== #


def test_metrics(G):
    g = torch.Generator().manual_seed(0)
    a = torch.rand(5, 3, 16, 16, generator=g) * 2 - 1
    assert torch.isinf(G.psnr(a, a)).all() or (G.psnr(a, a) > 90).all()
    noisy = (a + 0.1 * torch.randn(a.shape, generator=g)).clamp(-1, 1)
    p = G.psnr(noisy, a)
    assert (p > 20).all() and (p < 35).all()
    s = G.ssim(a, a)
    torch.testing.assert_close(s, torch.ones(5), rtol=1e-4, atol=1e-4)
    assert (G.ssim(noisy, a) < 1).all() and (G.ssim(noisy, a) > G.ssim(-a, a)).all()
    fa = G.pixel_features(a)
    assert fa.shape == (5, 3 * 64)
    big_a = torch.randn(2000, 192, generator=g)
    big_b = torch.randn(2000, 192, generator=g)
    same = G.frechet_distance(big_a, big_b)
    shifted = G.frechet_distance(big_a, big_b + 1.0)
    assert same < 20 and shifted > same + 150                # |Δμ|² = 192 dominates
    assert G.frechet_distance(big_a, big_a) < 1e-6


def test_psnr_exact_value(G):
    a = torch.zeros(2, 3, 8, 8)
    torch.testing.assert_close(G.psnr(a, a + 0.2), torch.full((2,), 20.0), rtol=1e-5, atol=1e-4)   # 0.1 on [0,1]
    torch.testing.assert_close(G.psnr(a, a + 0.02), torch.full((2,), 40.0), rtol=1e-5, atol=1e-4)


def test_frechet_distance_sees_covariance(G):
    # same mean, different diagonal covariance: the distance is Σ_i (σa_i − σb_i)² exactly
    g = torch.Generator().manual_seed(0)
    d, n = 8, 20000
    sig_a = torch.full((d,), 1.0)
    sig_b = torch.full((d,), 3.0)
    z_a = torch.randn(n, d, generator=g)
    z_b = torch.randn(n, d, generator=g)
    a = (z_a - z_a.mean(0)) / z_a.std(0) * sig_a                  # exactly standardised, then scaled
    b = (z_b - z_b.mean(0)) / z_b.std(0) * sig_b
    expected = ((sig_a - sig_b) ** 2).sum().item()                # 8 · 4 = 32
    fd = G.frechet_distance(a, b)
    assert abs(fd - expected) < 0.05 * expected, (fd, expected)
    assert G.frechet_distance(a, a * 1.0) < 1e-6


def test_sample_sheet_writes_png(G, tmp_path):
    g = torch.Generator().manual_seed(0)
    imgs = torch.rand(2, 3, 16, 16, generator=g) * 2 - 1
    ref, _ = G.make_reference(imgs, "inpaint", g)
    rows = [{"ref": ref[i], "gen": imgs[i], "gt": imgs[i], "caption": f"row {i}"} for i in range(2)]
    out = tmp_path / "sheet.png"
    G.save_sample_sheet(str(out), rows)
    from PIL import Image
    im = Image.open(out)
    assert im.size[0] > 3 * 32 and im.size[1] > 2 * 32


def test_ema_warmup_and_tracking(G):
    cfg = _tiny_cfg(_impl())
    m = G.InContextDiT(cfg)
    ema = G.EMA(m, decay=0.9995)
    # warm-up: early steps use (1+s)/(10+s), later the configured decay
    assert abs(ema.effective_decay(0) - 0.1) < 1e-9
    assert abs(ema.effective_decay(90) - 0.91) < 1e-9
    assert ema.effective_decay(100000) == 0.9995 and ema.effective_decay(None) == 0.9995
    init = next(ema.shadow.parameters()).clone()
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(1.0)
    for step in range(200):
        ema.update(m, step)
    # after 200 warm-up updates the init is essentially gone (< 5% left)
    frac_init = ((next(ema.shadow.parameters()) - 1.0).abs() / (init - 1.0).abs().clamp_min(1e-6)).mean()
    assert frac_init < 0.05, frac_init
    # without warm-up the same 200 updates would keep 0.9995^200 ≈ 90% of the init
    ema2 = G.EMA(G.InContextDiT(cfg), decay=0.9995)
    init2 = next(ema2.shadow.parameters()).clone()
    for _ in range(200):
        ema2.update(m)
    frac2 = ((next(ema2.shadow.parameters()) - 1.0).abs() / (init2 - 1.0).abs().clamp_min(1e-6)).mean()
    assert 0.85 < frac2 < 0.95, frac2


# =========================================================================== #
# GPU smoke: a few hundred steps on real-ish data must beat the copy baseline trend
# =========================================================================== #


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_gpu_training_smoke_learns_colorization(G):
    """Toy colorization where the colour is a fixed linear function of the gray level, so a
    few hundred steps suffice to beat the copy-the-gray baseline (by >1 dB PSNR)."""
    cfg = _tiny_cfg(_impl(), image_size=16, d_model=64, n_layers=2, n_heads=4, d_ff=128, d_cond=64)
    dev = "cuda"
    torch.manual_seed(0)
    m = G.InContextDiT(cfg).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    g = torch.Generator(device=dev).manual_seed(0)
    direction = torch.tensor([1.0, -1.0, 0.5], device=dev).view(1, 3, 1, 1)   # colour = a(x, y) * direction

    def batch(b):
        xs = torch.linspace(-1, 1, 16, device=dev)
        base = torch.rand(b, 1, 1, 1, generator=g, device=dev) * 1.0 - 0.5
        slope = torch.rand(b, 1, 1, 1, generator=g, device=dev) - 0.5
        a = (base + slope * xs[None, None, None, :]).clamp(-1, 1).expand(-1, -1, 16, -1)   # (B, 1, 16, 16)
        return (a * direction).clamp(-1, 1)

    B = 32
    text = torch.zeros(B, cfg.max_text_len, dtype=torch.long, device=dev)
    mask = torch.ones(B, cfg.max_text_len, dtype=torch.bool, device=dev)
    losses = []
    for step in range(250):
        imgs = batch(B)
        ref, _ = G.make_reference(imgs, "colorize")
        t = G.sample_timesteps(B, "logit_normal", g, dev)
        eps = torch.randn(imgs.shape, generator=g, device=dev)
        loss = G.flow_matching_loss(m(G.interpolate(imgs, eps, t), t, text, mask, ref), imgs, eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert sum(losses[-50:]) / 50 < 0.5 * sum(losses[:50]) / 50
    imgs = batch(B)
    ref, _ = G.make_reference(imgs, "colorize")
    out = G.sample(m, text, mask, ref, steps=20, generator=g)
    model_psnr = G.psnr(out, imgs).mean().item()
    base_psnr = G.psnr(G.copy_baseline(ref, "colorize"), imgs).mean().item()
    assert model_psnr > base_psnr + 1.0, (model_psnr, base_psnr)
