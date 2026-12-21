"""Tests for the autoregressive image generation tutorial (modules/14_arimg/README.md).

    ARIMG_IMPL=reference python -m pytest modules/14_arimg/test_arimg.py      # default
    ARIMG_IMPL=skeleton  python -m pytest modules/14_arimg/test_arimg.py

CPU tests use a 16x16 image, a 4x4 code grid and a 2-layer d_model-32 LM; they finish in well under a
minute. One GPU-marked test (a short tokenizer fit) is skipped without CUDA.
"""

from __future__ import annotations

import importlib
import math
import os

import pytest
import torch
import torch.nn.functional as F

IMPL = os.environ.get("ARIMG_IMPL", "reference")
CUDA = torch.cuda.is_available()


def _impl():
    return importlib.import_module(f"nano_everything.arimg.{IMPL}")


@pytest.fixture
def A():
    return _impl()


def _tok_cfg(A, **kw):
    base = dict(channels=(8, 16, 32), code_dim=4, codebook_size=32)
    base.update(kw)
    return A.TokenizerConfig(**base)


def _uni_cfg(A, **kw):
    base = dict(base_vocab_size=50, eos_id=0, codebook_size=32, grid=4, max_text_len=6, max_caption_len=8,
                d_vit=16, vit_layers=1, vit_heads=2, vit_d_ff=32, vit_patch=4, merge=2, und_image_size=16,
                mrope_section=(1, 1, 2),
                lm=dict(vocab_size=50, context_length=128, d_model=32, num_layers=2, num_heads=4, d_ff=64, rope_theta=10000.0))
    base.update(kw)
    return A.UnifiedConfig(**base)


def _model(A, seed=0, **kw):
    torch.manual_seed(seed)
    cfg = _uni_cfg(A, **kw)
    return A.build_unified(cfg).eval(), cfg


def _text(B=3, L=6, V=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, V, (B, L), generator=g)
    lens = torch.tensor(([L, 3, 1] * B)[:B])
    mask = torch.arange(L)[None] < lens[:, None]
    return ids, mask


# =========================================================================== #
# §1 vector quantisation
# =========================================================================== #


def test_vq_codes_are_unit_vectors_and_lookup_is_cosine(A):
    torch.manual_seed(0)
    vq = A.VectorQuantizer(size=16, dim=4).eval()
    assert torch.allclose(vq.codebook.norm(dim=-1), torch.ones(16), atol=1e-5)
    z = torch.randn(5, 3, 4) * 7.0                                   # any scale: only the direction matters
    codes = vq.quantize(z)
    assert codes.shape == (5, 3)
    zn = F.normalize(z, dim=-1)
    expected = (zn @ vq.codebook.t()).argmax(-1)
    assert torch.equal(codes, expected)
    assert torch.equal(vq.quantize(z * 0.01), codes), "scale invariance"
    q = vq.dequantize(codes)
    assert q.shape == (5, 3, 4) and torch.allclose(q.norm(dim=-1), torch.ones(5, 3), atol=1e-5)


def test_vq_forward_straight_through_and_commitment(A):
    torch.manual_seed(0)
    vq = A.VectorQuantizer(size=8, dim=4).eval()                      # eval: no EMA, no init
    z = (torch.randn(6, 4) * 3).requires_grad_(True)
    q_st, codes, commit = vq(z)
    zn = F.normalize(z, dim=-1)
    q = vq.dequantize(codes)
    torch.testing.assert_close(q_st, q)                                # the decoder sees the codebook entry...
    torch.testing.assert_close(commit, F.mse_loss(zn, q))             # ...the loss pulls z_n toward it
    (q_st.sum()).backward()                                             # ...and the encoder gets the identity gradient
    # the gradient through q_st equals the gradient through z_n (identity on the normalised vector)
    z2 = z.detach().clone().requires_grad_(True)
    F.normalize(z2, dim=-1).sum().backward()
    torch.testing.assert_close(z.grad, z2.grad)


def test_vq_ema_update_and_dead_code_reset(A):
    torch.manual_seed(0)
    vq = A.VectorQuantizer(size=4, dim=2, decay=0.5, eps=0.0, threshold=0.3)
    vq.codebook.copy_(F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]), dim=-1))
    vq.embed_sum.copy_(vq.codebook)
    vq.cluster_size.fill_(1.0)
    vq.initialized.fill_(True)
    vq._inited_cache = True
    z = torch.tensor([[2.0, 0.5], [2.0, -0.5], [0.1, 3.0]])           # two near code 0, one near code 1
    codes = vq.quantize(z)
    assert codes.tolist() == [0, 0, 1]
    zn = F.normalize(z, dim=-1)
    vq.ema_update(z, codes)
    # cluster sizes: 0.5*1 + 0.5*count  →  [1.5, 1.0, 0.5, 0.5]; codes 2 and 3 fall below 0.3? no (0.5 > 0.3)
    torch.testing.assert_close(vq.cluster_size, torch.tensor([1.5, 1.0, 0.5, 0.5]))
    exp0 = F.normalize(0.5 * torch.tensor([1.0, 0.0]) + 0.5 * (zn[0] + zn[1]), dim=0)
    torch.testing.assert_close(vq.codebook[0], exp0, atol=1e-5, rtol=0)
    assert torch.allclose(vq.codebook.norm(dim=-1), torch.ones(4), atol=1e-5), "codebook stays l2-normalised"
    # a second update with the same batch pushes codes 2, 3 under the threshold → reset to batch vectors, size 1
    vq.ema_update(z, codes)
    assert vq.cluster_size[2].item() == 1.0 and vq.cluster_size[3].item() == 1.0
    for k in (2, 3):
        assert any(torch.allclose(vq.codebook[k], zn[i], atol=1e-5) for i in range(3)), "dead code replaced by a batch vector"


def test_vq_training_mode_initialises_by_kmeans_once(A):
    torch.manual_seed(0)
    vq = A.VectorQuantizer(size=4, dim=3).train()
    assert not bool(vq.initialized)
    z = torch.randn(64, 3)
    vq(z)
    assert bool(vq.initialized)
    cb = vq.codebook.clone()
    vq.eval()
    vq(torch.randn(64, 3))
    assert torch.equal(vq.codebook, cb), "no updates in eval mode"


def test_codebook_usage_perplexity(A):
    codes = torch.arange(8).repeat(10)
    usage, ppl = A.codebook_usage(codes, 16)
    assert usage == pytest.approx(0.5) and ppl == pytest.approx(8.0, rel=1e-4)
    usage, ppl = A.codebook_usage(torch.zeros(50, dtype=torch.long), 16)
    assert usage == pytest.approx(1 / 16) and ppl == pytest.approx(1.0, rel=1e-4)


# =========================================================================== #
# §2 tokenizer
# =========================================================================== #


def test_tokenizer_shapes_factor_and_roundtrip(A):
    torch.manual_seed(0)
    tok = A.VQTokenizer(_tok_cfg(A)).eval()
    assert tok.cfg.factor == 4
    x = torch.rand(2, 3, 16, 16) * 2 - 1
    rec, codes, commit = tok(x)
    assert rec.shape == x.shape and codes.shape == (2, 4, 4) and commit.ndim == 0
    assert codes.dtype == torch.long and codes.min() >= 0 and codes.max() < 32
    c = tok.encode(x)
    assert torch.equal(c, codes)
    d = tok.decode(c)
    assert d.shape == x.shape and d.min() >= -1 and d.max() <= 1
    torch.testing.assert_close(d, rec.clamp(-1, 1), atol=1e-5, rtol=1e-4)
    assert A.reconstruction_loss(x, x).item() == 0.0
    assert A.reconstruction_loss(x, x + 0.5).item() == pytest.approx(0.75, abs=1e-5)


def test_tokenizer_encoder_gets_gradient_through_the_quantiser(A):
    torch.manual_seed(0)
    tok = A.VQTokenizer(_tok_cfg(A)).train()
    x = torch.rand(2, 3, 16, 16) * 2 - 1
    rec, codes, commit = tok(x)
    (A.reconstruction_loss(rec, x) + 0.25 * commit).backward()
    g = tok.encoder.stem.weight.grad
    assert g is not None and g.abs().sum() > 0, "straight-through must reach the encoder"
    assert tok.vq.codebook.grad is None, "the codebook is EMA-trained, not gradient-trained"


# =========================================================================== #
# §3 sequence layout
# =========================================================================== #


def test_pack_and_drop_text(A):
    ids, mask = A.pack_text([[5, 6, 7], [8], [1, 2, 3, 4, 5, 6, 7, 8]], max_len=4, pad_id=99)
    assert ids.tolist() == [[5, 6, 7, 99], [8, 99, 99, 99], [1, 2, 3, 4]]
    assert mask.tolist() == [[True, True, True, False], [True, False, False, False], [True] * 4]
    d_ids, d_mask = A.drop_text(ids, mask, torch.tensor([False, True, False]), no_text_id=77, pad_id=99)
    assert d_ids[1].tolist() == [77, 99, 99, 99] and d_mask[1].tolist() == [True, False, False, False]
    assert torch.equal(d_ids[0], ids[0]) and torch.equal(d_mask[2], mask[2])
    assert ids[1].tolist() == [8, 99, 99, 99], "pure function"


def test_gen_position_ids_text_1d_and_image_2d(A):
    pos = A.gen_position_ids(text_len=3, grid=2, batch=2)
    assert pos.shape == (2, 3, 3 + 1 + 4)
    p = pos[0]
    assert torch.equal(p[:, :4], torch.arange(4)[None].expand(3, -1)), "text and <|gen_start|> are 1-D"
    # image codes: t = L+1 = 4 for all, h = 4 + row, w = 4 + col
    assert p[0, 4:].tolist() == [4, 4, 4, 4]
    assert p[1, 4:].tolist() == [4, 4, 5, 5]
    assert p[2, 4:].tolist() == [4, 5, 4, 5]
    # same relative rule as Module 2's get_mrope_position_ids on an equivalent sequence
    from nano_everything.vlm import reference as V
    cfg = V.VLMConfig(base_vocab_size=10, eos_id=0)
    seq = torch.tensor([1, 2, 3, 4] + [cfg.image_pad_id] * 4)
    ref = V.get_mrope_position_ids(seq, [(2, 2)], cfg)
    assert torch.equal(ref, p)


def test_und_position_ids(A):
    pos = A.und_position_ids(n_image=4, und_grid=2, caption_len=3, batch=1)[0]
    assert pos.shape == (3, 1 + 4 + 1 + 3)
    assert pos[:, 0].tolist() == [0, 0, 0]
    assert pos[0, 1:5].tolist() == [1, 1, 1, 1] and pos[1, 1:5].tolist() == [1, 1, 2, 2] and pos[2, 1:5].tolist() == [1, 2, 1, 2]
    assert pos[:, 5].tolist() == [3, 3, 3] and pos[0, 6:].tolist() == [4, 5, 6]


def test_attention_mask_causal_padding_and_cached_queries(A):
    km = torch.tensor([[True, True, False, True]])
    m = A.attention_mask(km)[0, 0]
    assert m.shape == (4, 4)
    assert m.tolist() == [[True, False, False, False], [True, True, False, False], [True, True, True, False],
                          [True, True, False, True]]
    # a decode step: one query at the end sees every non-pad key and itself
    m1 = A.attention_mask(km, n_query=1)[0, 0]
    assert m1.tolist() == [[True, True, False, True]]
    m2 = A.attention_mask(km, n_query=2)[0, 0]
    assert m2.tolist() == [[True, True, True, False], [True, True, False, True]]


# =========================================================================== #
# §4 the unified model
# =========================================================================== #


def test_gen_logits_shape_causality_and_text_dependence(A):
    m, cfg = _model(A)
    ids, mask = _text()
    codes = torch.randint(0, 32, (3, 16))
    logits = m.gen_logits(ids, mask, codes)
    assert logits.shape == (3, 16, 32)
    loss = m.gen_loss(ids, mask, codes)
    assert loss.ndim == 0 and loss.item() > 0
    # causality: changing code k changes logits only at positions > k
    c2 = codes.clone()
    c2[:, 7] = (c2[:, 7] + 1) % 32
    l2 = m.gen_logits(ids, mask, c2)
    torch.testing.assert_close(l2[:, :8], logits[:, :8], atol=1e-5, rtol=1e-4)
    assert (l2[:, 8:] - logits[:, 8:]).abs().max() > 1e-4
    # the caption matters; padded caption slots do not
    ids2 = ids.clone()
    ids2[1, 0] = (ids2[1, 0] + 1) % 50
    assert (m.gen_logits(ids2, mask, codes)[1] - logits[1]).abs().max() > 1e-4
    ids3 = ids.clone()
    ids3[1, 4] = (ids3[1, 4] + 3) % 50                               # row 1 has 3 real tokens: slot 4 is padding
    torch.testing.assert_close(m.gen_logits(ids3, mask, codes)[1], logits[1], atol=1e-5, rtol=1e-4)
    # rows are independent
    torch.testing.assert_close(m.gen_logits(ids[:1], mask[:1], codes[:1])[0], logits[0], atol=1e-5, rtol=1e-4)


def test_text_path_matches_base_lm_bit_for_bit(A):
    """With equal (t, h, w) streams the M-RoPE equals the LM's 1-D RoPE, so a text-only forward through
    ``hidden`` must equal ``TransformerLM.forward`` up to the head."""
    m, cfg = _model(A)
    ids = torch.randint(0, 50, (2, 7))
    emb = m.lm.token_embeddings(ids)
    pos = torch.arange(7)[None, None].expand(2, 3, -1)
    h, _ = m.hidden(emb, pos, torch.ones(2, 7, dtype=torch.bool))
    ref = m.lm(ids)                                                   # logits over the extended vocab
    torch.testing.assert_close(m.lm.lm_head(h), ref, atol=1e-5, rtol=1e-4)


def test_kv_cache_matches_full_forward(A):
    m, cfg = _model(A)
    ids, mask = _text(B=2)
    codes = torch.randint(0, 32, (2, 16))
    full = m.gen_logits(ids, mask, codes)                              # (2, 16, 32)
    # incremental: prefix (text + start), then one code at a time
    pos_all = A.gen_position_ids(6, 4, 2)
    emb = m.gen_embeds(ids, None)
    km = m.gen_key_mask(mask, 0)
    cache: list = []
    h, cache = m.hidden(emb, pos_all[:, :, :7], km, cache)
    outs = [m.gen_head(h[:, -1])]
    for k in range(15):
        km = torch.cat([km, torch.ones(2, 1, dtype=torch.bool)], 1)
        h, cache = m.hidden(m.gen_embed(codes[:, k:k + 1]), pos_all[:, :, 7 + k:8 + k], km, cache)
        outs.append(m.gen_head(h[:, -1]))
    torch.testing.assert_close(torch.stack(outs, 1), full, atol=1e-4, rtol=1e-3)


def test_understanding_path_shapes_loss_mask_and_frozen_vit(A):
    m, cfg = _model(A)
    imgs = torch.rand(3, 3, 16, 16) * 2 - 1
    caps = torch.randint(1, 50, (3, 8))
    cmask = torch.arange(8)[None] < torch.tensor([8, 5, 2])[:, None]
    logits = m.und_logits(imgs, caps, cmask)
    assert logits.shape == (3, 8, cfg.vocab_size)
    loss = m.und_loss(imgs, caps, cmask)
    assert loss.ndim == 0
    # padded caption slots are ignored by the loss
    caps2 = caps.clone()
    caps2[1, 6] = (caps2[1, 6] + 1) % 50
    torch.testing.assert_close(m.und_loss(imgs, caps2, cmask), loss, atol=1e-5, rtol=1e-4)
    # the image matters
    assert (m.und_logits(imgs.flip(-1), caps, cmask) - logits).abs().max() > 1e-4
    assert all(not p.requires_grad for p in m.vit.parameters())
    assert any(p.requires_grad for p in m.und_adaptor.parameters())
    out = m.caption(imgs, max_new_tokens=5)
    assert len(out) == 3 and all(len(o) <= 5 for o in out)


def test_generation_only_config_has_no_understanding_modules(A):
    m, cfg = _model(A, understanding=False)
    assert not hasattr(m, "vit") and not hasattr(m, "und_adaptor")
    assert cfg.vocab_size == 56 and cfg.gen_start_id == 50 and cfg.und_end_id == 55
    ids, mask = _text(B=2)
    assert m.gen_logits(ids, mask, torch.randint(0, 32, (2, 16))).shape == (2, 16, 32)


# =========================================================================== #
# §5 sampling and guidance
# =========================================================================== #


def test_cfg_logits_and_filters(A):
    c, u = torch.tensor([[1.0, 2.0]]), torch.tensor([[0.0, 1.0]])
    assert A.cfg_logits(c, u, 1.0) is c
    torch.testing.assert_close(A.cfg_logits(c, u, 3.0), u + 3 * (c - u))
    x = torch.tensor([[1.0, 4.0, 3.0, 2.0]])
    assert A.filter_logits(x, top_k=2).tolist() == [[-math.inf, 4.0, 3.0, -math.inf]]
    # probs ≈ [0.03, 0.64, 0.24, 0.09]: top-p 0.8 keeps the two largest
    assert A.filter_logits(x, top_p=0.8).tolist() == [[-math.inf, 4.0, 3.0, -math.inf]]
    assert A.filter_logits(x, top_p=0.01).tolist() == [[-math.inf, 4.0, -math.inf, -math.inf]], "the argmax is always kept"
    assert A.sample_from_logits(x, temperature=0.0).tolist() == [1]
    g = torch.Generator().manual_seed(0)
    s = A.sample_from_logits(x.expand(200, -1), temperature=1.0, top_k=1, generator=g)
    assert (s == 1).all()


def test_generate_codes_greedy_matches_teacher_forcing_and_cfg_doubles_the_batch(A):
    m, cfg = _model(A)
    ids, mask = _text(B=2)
    codes = A.generate_codes(m, ids, mask, cfg_scale=1.0, temperature=0.0)
    assert codes.shape == (2, 16) and codes.min() >= 0 and codes.max() < 32
    assert torch.equal(m.gen_logits(ids, mask, codes).argmax(-1), codes)
    g = torch.Generator().manual_seed(0)
    guided = A.generate_codes(m, ids, mask, cfg_scale=4.0, temperature=0.0, generator=g)
    assert guided.shape == (2, 16)
    # at scale 1 the null branch is never built; the guided greedy path must equal the step-by-step formula
    null_ids, null_mask = A.drop_text(ids, mask, torch.ones(2, dtype=torch.bool), cfg.no_text_id, cfg.pad_id)
    lc = m.gen_logits(ids, mask, guided)
    lu = m.gen_logits(null_ids, null_mask, guided)
    assert torch.equal(A.cfg_logits(lc, lu, 4.0).argmax(-1), guided)
    assert not torch.equal(guided, codes), "guidance changes the sample on an untrained model too"
    g = torch.Generator().manual_seed(1)
    s = A.generate_codes(m, ids, mask, cfg_scale=2.0, temperature=1.0, top_k=5, top_p=0.9, generator=g, n_tokens=6)
    assert s.shape == (2, 6)


# =========================================================================== #
# §6 evaluation helpers
# =========================================================================== #


def test_bits_and_marginal_baseline(A):
    assert A.bits_per_token(math.log(1024)) == pytest.approx(10.0)
    train = torch.tensor([0, 0, 0, 1])
    ev = torch.tensor([0, 1, 2])
    # Laplace: counts [4, 2, 1, 1] / 8 → -mean log p
    expected = -(math.log(4 / 8) + math.log(2 / 8) + math.log(1 / 8)) / 3
    assert A.marginal_nll(train, ev, 4) == pytest.approx(expected)


def test_judge_scores_content_words_and_main_noun(A):
    assert A.content_words("A red double decker bus on a city street.") == ["red", "double", "decker", "bus", "city", "street"]
    assert A.content_words("Two zebras and some giraffes") == ["zebra", "giraffe"]
    s = A.judge_scores("a red bus on a city street", "a red bus driving down the street")
    assert s["noun_match"] and set(s["shared"]) >= {"red", "bus", "street"}
    assert s["cw_precision"] == pytest.approx(0.75)                    # "city" is missing from the caption
    s2 = A.judge_scores("a red bus on a city street", "a plate of food on a table")
    assert not s2["noun_match"] and s2["cw_precision"] == 0.0
    assert A.main_noun("two zebras standing in a field") == "zebra"
    assert A.main_noun("a man riding a wave on a surfboard") == "man"
    assert A.parse_template("a yellow kite in the sky") == ("yellow", "kite")
    assert A.parse_template("the dog") is None


def test_colour_check_and_sharpness(A):
    red = torch.tensor([1.0, -1.0, -1.0]).view(1, 3, 1, 1).expand(1, 3, 16, 16)
    blue = torch.tensor([-1.0, -1.0, 1.0]).view(1, 3, 1, 1).expand(1, 3, 16, 16)
    gray = torch.zeros(1, 3, 16, 16)
    assert A.colour_check(red, "red").item() and not A.colour_check(red, "blue").item()
    assert A.colour_check(blue, "blue").item()
    assert A.colour_check(gray, "gray").item() and not A.colour_check(gray, "red").item()
    assert A.colour_check(torch.ones(1, 3, 16, 16), "white").item()
    hue, frac = A.dominant_hue(torch.cat([red, blue]))
    assert hue[0].item() == pytest.approx(0.0, abs=1e-3) and hue[1].item() == pytest.approx(240.0, abs=1e-3)
    flat = torch.zeros(1, 3, 16, 16)
    noisy = torch.rand(1, 3, 16, 16) * 2 - 1
    assert A.sharpness(flat).item() == 0.0 and A.sharpness(noisy).item() > A.sharpness(flat).item()


# =========================================================================== #
# GPU smoke: a short tokenizer fit on flat-colour images must reconstruct them well
# =========================================================================== #


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_gpu_tokenizer_fits_flat_colours(A):
    torch.manual_seed(0)
    dev = "cuda"
    tok = A.VQTokenizer(_tok_cfg(A, channels=(16, 32, 64), codebook_size=64)).to(dev)
    opt = torch.optim.AdamW(tok.parameters(), lr=1e-3)
    g = torch.Generator(device=dev).manual_seed(0)

    def batch(b):  # two-colour images split at a random column
        c1 = torch.rand(b, 3, 1, 1, generator=g, device=dev) * 2 - 1
        c2 = torch.rand(b, 3, 1, 1, generator=g, device=dev) * 2 - 1
        split = torch.randint(4, 12, (b, 1, 1, 1), generator=g, device=dev)
        col = torch.arange(16, device=dev).view(1, 1, 1, 16)
        return torch.where(col < split, c1, c2).expand(-1, -1, 16, -1).contiguous()

    tok.train()
    for _ in range(600):
        x = batch(64)
        rec, codes, commit = tok(x)
        loss = A.reconstruction_loss(rec, x) + 0.25 * commit
        opt.zero_grad()
        loss.backward()
        opt.step()
    tok.eval()
    x = batch(64)
    rec = tok.decode(tok.encode(x))
    p = A.psnr(rec, x).mean().item()
    base = A.psnr(x.mean((2, 3), keepdim=True).expand_as(x), x).mean().item()   # predict each image's mean colour
    usage, ppl = A.codebook_usage(tok.encode(x), 64)
    assert p > 20.0 and p > base + 4.0, (p, base)
    assert usage > 0.5, usage
