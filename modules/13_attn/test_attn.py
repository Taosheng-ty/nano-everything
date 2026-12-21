"""Tests for the attention-variants tutorial (modules/13_attn/README.md).

Select the implementation with ``ATTN_IMPL=reference|skeleton`` (default reference):
    ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py -k gqa
The base model always comes from ``nano_everything.core.modules``. Everything runs on CPU in a
few seconds; shapes are tiny (d_model 64, 4 heads, 2-4 layers).
"""

from __future__ import annotations

import importlib
import os

import pytest
import torch

from nano_everything.core.modules import MultiHeadSelfAttention, RotaryPositionalEmbedding, TransformerLM

IMPL = os.environ.get("ATTN_IMPL", "reference")
A = importlib.import_module(f"nano_everything.attn.{IMPL}")

VOCAB, CTX, D, LAYERS, HEADS, DFF = 97, 32, 64, 2, 4, 96
D_H = D // HEADS


def _ids(B=2, T=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (B, T), generator=g)


def _x(B=2, T=24, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, D, generator=g)


def _lm(variant, layers=LAYERS, **kw):
    torch.manual_seed(0)
    cfg = A.AttnConfig(variant=variant, **kw)
    return A.build_model(cfg, VOCAB, CTX, D, layers, HEADS, DFF).eval()


def _rope(d):
    return RotaryPositionalEmbedding(10000.0, d, 4096)


# =========================================================================== #
# §1 GQA / MQA
# =========================================================================== #


def test_gqa_equals_mha_bit_for_bit_when_kv_heads_equal_heads():
    torch.manual_seed(0)
    rope = _rope(D_H)
    mha = MultiHeadSelfAttention(D, HEADS, rope)
    gqa = A.GroupedQueryAttention(D, HEADS, HEADS, rope)
    gqa.load_state_dict(mha.state_dict())          # same parameter names and shapes
    x = _x()
    assert torch.equal(mha(x), gqa(x))


@pytest.mark.parametrize("kv", [1, 2, 4])
def test_gqa_shapes_and_kv_sharing(kv):
    torch.manual_seed(0)
    layer = A.GroupedQueryAttention(D, HEADS, kv, _rope(D_H))
    assert layer.k_proj.weight.shape == (kv * D_H, D) and layer.v_proj.weight.shape == (kv * D_H, D)
    x = _x()
    assert layer(x).shape == x.shape
    # query heads of one group see identical K/V: with kv=1 (MQA) every head attends over the same keys,
    # so if we make all query projections equal, all heads produce the same output.
    if kv == 1:
        with torch.no_grad():
            w = layer.q_proj.weight.view(HEADS, D_H, D)
            w.copy_(w[:1].expand_as(w))
            layer.output_proj.weight.copy_(torch.eye(D))
        out = layer(x).view(2, -1, HEADS, D_H)
        torch.testing.assert_close(out, out[:, :, :1].expand_as(out))


def test_gqa_kv_cache_bytes_match_formula():
    torch.manual_seed(0)
    layer = A.GroupedQueryAttention(D, HEADS, 2, _rope(D_H))
    x = _x(B=3, T=20)
    cache = layer.new_cache(3, 40)
    layer(x, torch.arange(20), cache)
    assert cache.num_bytes() == 2 * 2 * D_H * 20 * 3 * 4          # 2 (K,V) · H_kv · d_h · tokens · batch · fp32
    cfg = A.AttnConfig(variant="gqa", num_heads=HEADS, num_kv_heads=2)
    assert A.cache_bytes(cfg, 1, D, 20, batch=3) == cache.num_bytes()
    # MHA caches twice as much as GQA-2, eight times MQA
    mha, mqa = (A.AttnConfig(variant="gqa", num_heads=HEADS, num_kv_heads=k) for k in (HEADS, 1))
    assert A.cache_bytes(mha, 4, D, 256) == 2 * A.cache_bytes(cfg, 4, D, 256) == 4 * A.cache_bytes(mqa, 4, D, 256)


def test_convert_mha_to_gqa_mean_pools_groups():
    torch.manual_seed(0)
    base = TransformerLM(VOCAB, CTX, D, LAYERS, HEADS, DFF)
    sd = base.state_dict()
    same = A.convert_mha_to_gqa(sd, HEADS, HEADS)
    assert all(torch.equal(same[k], sd[k]) for k in sd)
    conv = A.convert_mha_to_gqa(sd, HEADS, 2)
    k = sd["layers.0.attn.k_proj.weight"].view(2, 2, D_H, D)          # (group, head-in-group, d_h, d_model)
    torch.testing.assert_close(conv["layers.0.attn.k_proj.weight"], k.mean(1).reshape(2 * D_H, D))
    assert torch.equal(conv["layers.0.attn.q_proj.weight"], sd["layers.0.attn.q_proj.weight"])
    gqa = _lm("gqa", num_kv_heads=2)
    gqa.load_state_dict(conv)                                        # converted checkpoint loads strictly
    assert gqa(_ids()).shape == (2, 24, VOCAB)


def test_mha_variant_loads_base_checkpoint_and_matches():
    torch.manual_seed(0)
    base = TransformerLM(VOCAB, CTX, D, LAYERS, HEADS, DFF).eval()
    lm = _lm("mha")
    lm.load_state_dict(base.state_dict())
    ids = _ids()
    assert torch.equal(base(ids), lm(ids))


# =========================================================================== #
# §2 MLA
# =========================================================================== #


def test_mla_shapes_and_cache_is_latent():
    torch.manual_seed(0)
    layer = A.MultiHeadLatentAttention(D, HEADS, d_c=24, d_rope=8, rope=_rope(8))
    x = _x(B=2, T=20)
    assert layer(x).shape == x.shape
    cache = layer.new_cache(2, 40)
    layer(x, torch.arange(20), cache)
    assert cache.num_bytes() == (24 + 8) * 20 * 2 * 4               # (d_c + d_rope) per token, no per-head K or V
    cfg = A.AttnConfig(variant="mla", num_heads=HEADS, d_c=24, d_rope=8)
    assert A.cache_bytes(cfg, 1, D, 20, batch=2) == cache.num_bytes()
    # 32 numbers per token here vs GQA-2's 2·2·16 = 64 (at the handout's sizes: 144 vs GQA-4's 256 and MHA's 1024)
    assert A.cache_bytes(cfg, 4, D, 256) == A.cache_bytes(A.AttnConfig(variant="gqa", num_heads=HEADS, num_kv_heads=2), 4, D, 256) // 2


def test_mla_absorbed_equals_naive():
    torch.manual_seed(0)
    layer = A.MultiHeadLatentAttention(D, HEADS, d_c=24, d_rope=8, rope=_rope(8))
    x = _x()
    naive = layer(x, absorb=False)
    absorbed = layer(x, absorb=True)
    torch.testing.assert_close(absorbed, naive, atol=1e-5, rtol=1e-5)
    # and through a cache, decoding one token at a time on the absorbed path
    cache = layer.new_cache(2, 40)
    outs = [layer(x[:, :10], torch.arange(10), cache, absorb=True)]
    for t in range(10, 24):
        outs.append(layer(x[:, t:t + 1], torch.arange(t, t + 1), cache, absorb=True))
    torch.testing.assert_close(torch.cat(outs, 1), naive, atol=1e-5, rtol=1e-5)


def test_mla_rope_is_decoupled_and_shared():
    """The RoPE key is one head shared by all query heads; the latent carries no position."""
    torch.manual_seed(0)
    layer = A.MultiHeadLatentAttention(D, HEADS, d_c=24, d_rope=8, rope=_rope(8))
    x = _x(B=1, T=6)
    cache_a, cache_b = layer.new_cache(1, 128), layer.new_cache(1, 128)
    layer(x, torch.arange(6), cache_a)
    layer(x, torch.arange(6) + 100, cache_b)        # same tokens, shifted positions
    assert cache_a.k_rope.shape[1] == 1              # one shared RoPE head
    torch.testing.assert_close(cache_a.c[:, :6], cache_b.c[:, 100:106])       # latent is position-free
    assert not torch.allclose(cache_a.k_rope[:, :, :6], cache_b.k_rope[:, :, 100:106])


# =========================================================================== #
# §3 sliding window
# =========================================================================== #


def test_attention_mask_matches_tril_and_window():
    pos = torch.arange(6)
    assert torch.equal(A.attention_mask(pos, pos), torch.tril(torch.ones(6, 6, dtype=torch.bool)))
    m = A.attention_mask(pos, pos, window=3)
    expected = torch.tensor([[1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0],
                             [0, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 1, 1]], dtype=torch.bool)
    assert torch.equal(m, expected)
    assert not A.attention_mask(pos, torch.full((6,), -1))[0].any()      # empty slots are never attended


def test_swa_with_window_at_least_seq_equals_mha():
    torch.manual_seed(0)
    rope = _rope(D_H)
    mha = MultiHeadSelfAttention(D, HEADS, rope)
    swa = A.GroupedQueryAttention(D, HEADS, HEADS, rope, window=24)
    swa.load_state_dict(mha.state_dict())
    x = _x(T=24)
    assert torch.equal(mha(x), swa(x))
    swa.window = 8
    assert not torch.allclose(mha(x), swa(x))


def test_swa_output_depends_only_on_window():
    torch.manual_seed(0)
    swa = A.GroupedQueryAttention(D, HEADS, HEADS, _rope(D_H), window=5)
    x = _x(B=1, T=16)
    y = swa(x)
    x2 = x.clone()
    x2[:, :8] = torch.randn_like(x2[:, :8])          # perturb tokens 0..7
    y2 = swa(x2)
    torch.testing.assert_close(y[:, 12:], y2[:, 12:])  # positions ≥ 12 only see 8..15
    assert not torch.allclose(y[:, 8:12], y2[:, 8:12])


def test_rolling_cache_is_bounded_by_window():
    torch.manual_seed(0)
    W = 6
    swa = A.GroupedQueryAttention(D, HEADS, HEADS, _rope(D_H), window=W)
    x = _x(B=1, T=20)
    full = swa(x)
    cache = swa.new_cache(1, 100)
    outs = [swa(x[:, :4], torch.arange(4), cache)]
    sizes = [cache.num_bytes()]
    for t in range(4, 20):
        outs.append(swa(x[:, t:t + 1], torch.arange(t, t + 1), cache))
        sizes.append(cache.num_bytes())
    torch.testing.assert_close(torch.cat(outs, 1), full, atol=1e-5, rtol=1e-5)
    assert sizes[-1] == 2 * HEADS * D_H * W * 4 and max(sizes) == sizes[-1]      # O(W), not O(T)
    cfg = A.AttnConfig(variant="swa", num_heads=HEADS, window=W)
    assert A.cache_bytes(cfg, 1, D, 20) == sizes[-1] == A.cache_bytes(cfg, 1, D, 20000)


# =========================================================================== #
# §4 Gated DeltaNet
# =========================================================================== #


def _delta_inputs(B=2, L=37, H=4, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = A.l2norm(torch.randn(B, L, H, d, generator=g)) * d ** -0.5
    k = A.l2norm(torch.randn(B, L, H, d, generator=g))
    v = torch.randn(B, L, H, d, generator=g)
    log_alpha = -torch.rand(B, L, H, generator=g) * 2
    beta = torch.sigmoid(torch.randn(B, L, H, generator=g))
    return q, k, v, log_alpha, beta


def test_l2norm_unit_vectors():
    x = torch.randn(3, 5, 8)
    torch.testing.assert_close(A.l2norm(x).norm(dim=-1), torch.ones(3, 5), atol=1e-4, rtol=1e-4)


def test_delta_rule_erases_and_replaces():
    """With β = 1 and α = 1 a write under key k REPLACES the stored value: reading k back returns the
    newest value, not the sum of all values written under k (which is what linear attention does)."""
    d = 16
    k = A.l2norm(torch.randn(1, 1, d))
    v1, v2 = torch.randn(1, 1, d), torch.randn(1, 1, d)
    S = torch.zeros(1, 1, d, d)
    one, zero = torch.ones(1, 1), torch.zeros(1, 1)
    _, S = A.delta_rule_step(k, k, v1, zero, one, S)
    o, S = A.delta_rule_step(k, k, v2, zero, one, S)
    torch.testing.assert_close(o, v2, atol=1e-5, rtol=1e-5)                 # reading k gives v2, v1 is gone
    # a different (orthogonal) key is untouched by the overwrite
    k2 = A.l2norm(torch.randn(1, 1, d) - (torch.randn(1, 1, d) * k).sum() * k)
    k2 = A.l2norm(k2 - (k2 * k).sum(-1, keepdim=True) * k)
    S2 = torch.zeros(1, 1, d, d)
    _, S2 = A.delta_rule_step(k2, k2, v1, zero, one, S2)
    _, S2 = A.delta_rule_step(k, k, v2, zero, one, S2)
    o2, _ = A.delta_rule_step(k2, k2, torch.zeros(1, 1, d), zero, zero, S2)
    torch.testing.assert_close(o2, v1, atol=1e-5, rtol=1e-5)
    # with β = 0 nothing is written; with α < 1 the state decays
    S3 = torch.zeros(1, 1, d, d)
    _, S3 = A.delta_rule_step(k, k, v1, zero, zero, S3)
    assert torch.equal(S3, torch.zeros_like(S3))


@pytest.mark.parametrize("chunk", [1, 5, 16, 64])
def test_delta_chunked_equals_sequential(chunk):
    q, k, v, la, beta = _delta_inputs()
    o_seq, s_seq = A.delta_rule_sequential(q, k, v, la, beta)
    o_par, s_par = A.delta_rule_chunked(q, k, v, la, beta, chunk=chunk)
    torch.testing.assert_close(o_par, o_seq, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s_par, s_seq, atol=1e-4, rtol=1e-4)


def test_delta_chunked_continues_from_initial_state():
    q, k, v, la, beta = _delta_inputs(L=40)
    o_full, s_full = A.delta_rule_sequential(q, k, v, la, beta)
    sl1, sl2 = slice(0, 23), slice(23, None)
    o1, s1 = A.delta_rule_chunked(q[:, sl1], k[:, sl1], v[:, sl1], la[:, sl1], beta[:, sl1], chunk=8)
    o2, s2 = A.delta_rule_chunked(q[:, sl2], k[:, sl2], v[:, sl2], la[:, sl2], beta[:, sl2], chunk=8, initial_state=s1)
    torch.testing.assert_close(torch.cat([o1, o2], 1), o_full, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s2, s_full, atol=1e-4, rtol=1e-4)


def test_delta_step_matches_sequential():
    q, k, v, la, beta = _delta_inputs(L=9)
    o_seq, s_seq = A.delta_rule_sequential(q, k, v, la, beta)
    S = torch.zeros(2, 4, 16, 16)
    outs = []
    for t in range(9):
        o_t, S = A.delta_rule_step(q[:, t], k[:, t], v[:, t], la[:, t], beta[:, t], S)
        outs.append(o_t)
    torch.testing.assert_close(torch.stack(outs, 1), o_seq, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(S, s_seq, atol=1e-5, rtol=1e-5)


def test_gdn_layer_cached_decode_matches_parallel_and_state_is_constant():
    torch.manual_seed(0)
    layer = A.GatedDeltaNetLayer(D, k_heads=2, v_heads=4, head_dim=16, d_conv=4, chunk=8)
    x = _x(B=2, T=20)
    full = layer(x)
    cache = layer.new_cache(2, 100)
    outs = [layer(x[:, :7], torch.arange(7), cache)]
    size0 = cache.num_bytes()
    for t in range(7, 20):
        outs.append(layer(x[:, t:t + 1], torch.arange(t, t + 1), cache))
    torch.testing.assert_close(torch.cat(outs, 1), full, atol=1e-4, rtol=1e-4)
    assert cache.num_bytes() == size0                                  # O(1) in the sequence length
    assert size0 == (4 * 16 * 16 + 3 * (2 * 2 * 16 + 4 * 16)) * 2 * 4   # S + conv state, batch 2, fp32
    cfg = A.AttnConfig(variant="gdn", num_heads=HEADS, gdn_k_heads=2, gdn_v_heads=4, gdn_head_dim=16)
    assert A.cache_bytes(cfg, 1, D, 20, batch=2) == size0 == A.cache_bytes(cfg, 1, D, 32768, batch=2)


def test_gdn_is_causal():
    torch.manual_seed(0)
    layer = A.GatedDeltaNetLayer(D, k_heads=2, v_heads=2, head_dim=16, chunk=4)
    x = _x(B=1, T=12)
    y = layer(x)
    x2 = x.clone()
    x2[:, 8:] = torch.randn_like(x2[:, 8:])
    torch.testing.assert_close(layer(x2)[:, :8], y[:, :8])
    assert not torch.allclose(layer(x2)[:, 8:], y[:, 8:])


# =========================================================================== #
# §5 the LM, hybrids, caches end to end
# =========================================================================== #


def test_hybrid_pattern_is_tiled_over_layers():
    lm = _lm("hybrid", layers=4, hybrid_pattern="gdn,gdn,gdn,gqa")
    assert lm.kinds == ["gdn", "gdn", "gdn", "gqa"]
    assert isinstance(lm.layers[0].attn, A.GatedDeltaNetLayer) and isinstance(lm.layers[3].attn, A.GroupedQueryAttention)
    assert lm.layers[3].attn.num_kv_heads == lm.cfg.num_kv_heads
    lm8 = _lm("hybrid", layers=8, hybrid_pattern="gdn,gqa")
    assert lm8.kinds == ["gdn", "gqa"] * 4
    assert lm(_ids()).shape == (2, 24, VOCAB)


@pytest.mark.parametrize("variant", ["mha", "gqa", "mla", "swa", "gdn", "hybrid"])
def test_cached_decode_matches_full_forward(variant):
    lm = _lm(variant, window=8, num_kv_heads=2, d_c=24, d_rope=8, gdn_k_heads=2, gdn_v_heads=4, gdn_head_dim=16, gdn_chunk=8)
    ids = _ids(T=24)
    with torch.no_grad():
        full = lm(ids)
        caches = lm.new_caches(2, 40)
        outs = [lm(ids[:, :10], caches=caches)]
        for t in range(10, 24):
            outs.append(lm(ids[:, t:t + 1], caches=caches))
    torch.testing.assert_close(torch.cat(outs, 1), full, atol=1e-4, rtol=1e-4)
    assert caches.pos == 24
    assert caches.num_bytes() == A.cache_bytes(lm.cfg, LAYERS, D, 24, batch=2)


def test_cache_bytes_ordering_at_long_context():
    """At 32k tokens: MHA > GQA-2 > MLA > SWA (bounded by W) > GDN (constant)."""
    kw = dict(num_heads=HEADS)
    mha = A.cache_bytes(A.AttnConfig(variant="mha", **kw), 4, D, 32768)
    gqa = A.cache_bytes(A.AttnConfig(variant="gqa", num_kv_heads=2, **kw), 4, D, 32768)
    mla = A.cache_bytes(A.AttnConfig(variant="mla", d_c=24, d_rope=8, **kw), 4, D, 32768)
    swa = A.cache_bytes(A.AttnConfig(variant="swa", window=256, **kw), 4, D, 32768)
    gdn = A.cache_bytes(A.AttnConfig(variant="gdn", gdn_k_heads=2, gdn_v_heads=2, gdn_head_dim=16, **kw), 4, D, 32768)
    assert mha > gqa > mla > swa > gdn
    assert swa == A.cache_bytes(A.AttnConfig(variant="swa", window=256, **kw), 4, D, 256)
    assert gdn == A.cache_bytes(A.AttnConfig(variant="gdn", gdn_k_heads=2, gdn_v_heads=2, gdn_head_dim=16, **kw), 4, D, 1)


def test_generate_uses_caches_and_reports_bytes():
    lm = _lm("mla", d_c=24, d_rope=8)
    ids = _ids(B=1, T=5)
    out, caches = A.generate(lm, ids, 7)
    assert out.shape == (1, 12) and torch.equal(out[:, :5], ids)
    assert caches.pos == 12 and caches.num_bytes() == A.cache_bytes(lm.cfg, LAYERS, D, 12)
    # greedy decode through the cache equals greedy decode by recomputing the full prefix
    ref = ids.clone()
    with torch.no_grad():
        for _ in range(7):
            ref = torch.cat([ref, lm(ref)[:, -1].argmax(-1, keepdim=True)], 1)
    assert torch.equal(out, ref)
