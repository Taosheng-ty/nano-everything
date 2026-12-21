"""Tests for the contrastive vision-language tutorial (modules/12_clip/README.md).

Run:   CLIP_IMPL=reference python -m pytest modules/12_clip/test_clip.py -q      # grader sanity check
       CLIP_IMPL=skeleton  python -m pytest modules/12_clip/test_clip.py -q      # your implementation
The ViT comes from Module 2 (``vlm/reference.py``) and the text Transformer from
``nano_everything/core/modules.py``; neither is modified. CPU, well under a minute.
"""

from __future__ import annotations

import importlib
import math
import os

import pytest
import torch
import torch.nn.functional as F

from nano_everything.core.modules import TransformerLM

IMPL = os.environ.get("CLIP_IMPL", "reference")
C = importlib.import_module(f"nano_everything.clip.{IMPL}")

EOT = 1
TINY = dict(embed_dim=8, patch_size=4, d_vit=16, vit_layers=2, vit_heads=2, vit_d_ff=32,
            vocab_size=50, context_length=64, d_model=32, num_layers=2, num_heads=4, d_ff=64,
            eot_id=EOT, max_text_len=12)


def _cfg(**kw):
    base = dict(TINY)
    base.update(kw)
    return C.CLIPConfig(**base)


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    return C.DualEncoder(_cfg(**kw)).eval()


def _pixels(b=3, size=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, 3, size, size, generator=g)


def _ids(b=3, seed=0, T=9):
    """Captions of different lengths: tokens in 2..49, then EOT, then EOT padding."""
    g = torch.Generator().manual_seed(seed)
    caps = [torch.randint(2, 50, (int(n),), generator=g).tolist() for n in torch.randint(2, T - 1, (b,), generator=g)]
    return C.pad_captions(caps, T, EOT)


def _unit(n, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, d, generator=g), dim=-1)


# =========================================================================== #
# §1 towers
# =========================================================================== #


def test_tower_attention_pool_shape_and_set_invariance():
    torch.manual_seed(0)
    pool = C.AttentionPool(16, 2, 32).eval()
    x = torch.randn(3, 7, 16)
    y = pool(x)
    assert y.shape == (3, 16)
    perm = torch.randperm(7)
    torch.testing.assert_close(pool(x[:, perm]), y, atol=1e-5, rtol=1e-5)   # pooling sees a set, not a sequence
    assert not torch.allclose(pool(torch.randn(3, 7, 16)), y)                 # but it does depend on the content


def test_tower_eot_pool_takes_first_eot():
    hidden = torch.arange(2 * 5 * 3, dtype=torch.float).view(2, 5, 3)
    ids = torch.tensor([[7, 8, EOT, EOT, EOT], [3, 4, 5, 6, EOT]])
    out = C.eot_pool(hidden, ids, EOT)
    torch.testing.assert_close(out, torch.stack([hidden[0, 2], hidden[1, 4]]))
    with pytest.raises(AssertionError):
        C.eot_pool(hidden, torch.tensor([[7, 8, 9, 9, 9], [3, 4, 5, 6, EOT]]), EOT)


def test_tower_pad_captions_truncates_and_pads_with_eot():
    ids = C.pad_captions([[5, 6, 7], [5, 6, 7, 8, 9, 10, 11, 12]], max_len=6, eot_id=EOT)
    assert ids.shape == (2, 6)
    assert ids[0].tolist() == [5, 6, 7, EOT, EOT, EOT]
    assert ids[1].tolist() == [5, 6, 7, 8, 9, EOT]          # truncated to max_len - 1 tokens + EOT


def test_tower_text_ignores_padding_after_eot():
    m = _model()
    ids = _ids(b=4, T=9)
    base = m.encode_text(ids)
    noisy = ids.clone()
    for r in range(ids.shape[0]):                              # overwrite the padding with junk
        p = (ids[r] == EOT).int().argmax().item()
        noisy[r, p + 1:] = torch.randint(2, 50, (ids.shape[1] - p - 1,))
    torch.testing.assert_close(m.encode_text(noisy), base, atol=1e-5, rtol=1e-5)
    # but a change BEFORE the EOT does reach the embedding
    changed = ids.clone()
    changed[:, 0] = (changed[:, 0] % 47) + 2
    assert not torch.allclose(m.encode_text(changed), base)


def test_tower_shapes_unit_norm_and_mean_pool_option():
    for pool in ("map", "mean"):
        m = _model(pool=pool)
        img, txt = m(_pixels(b=3), _ids(b=3))
        assert img.shape == (3, 8) and txt.shape == (3, 8)
        torch.testing.assert_close(img.norm(dim=-1), torch.ones(3), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(txt.norm(dim=-1), torch.ones(3), atol=1e-5, rtol=1e-5)
    m_mean = _model(pool="mean")
    assert m_mean.image.pool is None
    assert m_mean.image.proj.weight.shape == (8, 16) and m_mean.text.proj.weight.shape == (8, 32)


def test_tower_loads_base_lm_weights_except_head():
    torch.manual_seed(1)
    lm = TransformerLM(vocab_size=50, context_length=64, d_model=32, num_layers=2, num_heads=4, d_ff=64)
    m = _model()
    n = m.text.load_base_lm(lm.state_dict())
    assert n == len(lm.state_dict()) - 1                      # everything but lm_head.weight
    torch.testing.assert_close(m.text.lm.token_embeddings.weight, lm.token_embeddings.weight)
    torch.testing.assert_close(m.text.lm.layers[1].ffn.w1.weight, lm.layers[1].ffn.w1.weight)
    # the tower's LM returns ln_final hidden states, not logits
    ids = _ids(b=2)
    assert m.text.lm(ids).shape == (2, ids.shape[1], 32)


def test_tower_logit_scale_init_and_clamp():
    m = _model(loss="clip")
    assert math.isclose(m.logit_scale.item(), math.log(1 / 0.07), rel_tol=1e-6)
    assert math.isclose(m.scale().item(), 1 / 0.07, rel_tol=1e-5)
    with torch.no_grad():
        m.logit_scale.fill_(10.0)
    assert math.isclose(m.scale().item(), 100.0, rel_tol=1e-5)  # clamped at 100
    s = _model(loss="siglip")
    assert math.isclose(s.logit_scale.item(), math.log(10.0), rel_tol=1e-6)
    assert math.isclose(s.logit_bias.item(), -10.0, rel_tol=1e-6)


# =========================================================================== #
# §2 CLIP loss
# =========================================================================== #


def test_clip_loss_matches_manual_symmetric_cross_entropy():
    img, txt = _unit(5, 8, 0), _unit(5, 8, 1)
    scale = torch.tensor(7.0)
    loss = C.clip_loss(img, txt, scale)
    logits = scale * img @ txt.t()
    lp = torch.log_softmax(logits, -1).diagonal().mean()
    lp_t = torch.log_softmax(logits.t(), -1).diagonal().mean()
    torch.testing.assert_close(loss, -(lp + lp_t) / 2)
    torch.testing.assert_close(C.clip_loss(txt, img, scale), loss)      # symmetric in the two towers


def test_clip_loss_is_log_batch_at_zero_scale():
    for b in (2, 8, 64):
        loss = C.clip_loss(_unit(b, 8, 0), _unit(b, 8, 1), torch.tensor(0.0))
        assert math.isclose(loss.item(), math.log(b), rel_tol=1e-5)    # the batch size sets the floor's start


def test_clip_loss_perfect_alignment_goes_to_zero_as_scale_grows():
    emb = F.normalize(torch.eye(6), dim=-1)                  # orthogonal pairs: diagonal 1, off-diagonal 0
    losses = [C.clip_loss(emb, emb, torch.tensor(s)).item() for s in (1.0, 10.0, 100.0)]
    assert losses[0] > losses[1] > losses[2] and losses[2] < 1e-3
    # a hard negative (a near-duplicate caption) makes the loss large no matter the scale
    txt = emb.clone()
    txt[1] = txt[0]
    assert C.clip_loss(emb, txt, torch.tensor(100.0)).item() > math.log(2) / 2 - 1e-3


def test_clip_loss_gradient_reaches_logit_scale_and_embeddings():
    img, txt = _unit(6, 8, 0).requires_grad_(), _unit(6, 8, 1).requires_grad_()
    ls = torch.tensor(2.0, requires_grad=True)
    C.clip_loss(img, txt, ls.exp()).backward()
    assert ls.grad is not None and ls.grad.abs() > 0
    assert img.grad.abs().sum() > 0 and txt.grad.abs().sum() > 0


# =========================================================================== #
# §3 SigLIP loss
# =========================================================================== #


def test_siglip_loss_matches_manual_pairwise_terms():
    img, txt = _unit(5, 8, 0), _unit(5, 8, 1)
    scale, bias = torch.tensor(10.0), torch.tensor(-10.0)
    loss = C.siglip_loss(img, txt, scale, bias)
    logits = scale * img @ txt.t() + bias
    z = -torch.ones(5, 5) + 2 * torch.eye(5)
    torch.testing.assert_close(loss, -F.logsigmoid(z * logits).sum() / 5)


def test_siglip_pair_terms_do_not_depend_on_the_rest_of_the_batch():
    """Take B pairs, compute the loss, then drop the last pair: the SigLIP loss of the smaller
    batch is exactly the sum of the surviving pairwise terms, while CLIP's per-row term changes
    because the softmax normaliser lost a negative."""
    img, txt = _unit(6, 8, 0), _unit(6, 8, 1)
    scale, bias = torch.tensor(10.0), torch.tensor(-10.0)
    logits = scale * img @ txt.t() + bias
    z = -torch.ones(6, 6) + 2 * torch.eye(6)
    terms = -F.logsigmoid(z * logits)                                     # (6, 6) per-pair terms
    torch.testing.assert_close(C.siglip_loss(img[:5], txt[:5], scale, bias), terms[:5, :5].sum() / 5)
    row0_full = -torch.log_softmax(scale * img @ txt.t(), -1)[0, 0]
    row0_small = -torch.log_softmax(scale * img[:5] @ txt[:5].t(), -1)[0, 0]
    assert not torch.isclose(row0_full, row0_small)


def test_siglip_bias_init_balances_the_negatives():
    """At init (t' = log 10, b = -10) and random embeddings, each negative pair contributes
    about log(1 + e^{-10}) ≈ 0, so the loss starts near the positives' term log(1 + e^{10})
    instead of B · log 2: the prior that almost every pair is a negative."""
    img, txt = _unit(64, 8, 0), _unit(64, 8, 1)
    loss = C.siglip_loss(img, txt, torch.tensor(10.0), torch.tensor(-10.0))
    pos_only = -F.logsigmoid(10.0 * (img * txt).sum(-1) - 10.0).mean()
    assert abs(loss.item() - pos_only.item()) < 1.0
    no_bias = C.siglip_loss(img, txt, torch.tensor(10.0), torch.tensor(0.0))
    assert no_bias.item() > 5 * loss.item()                               # without the bias the 63 negatives per row dominate


def test_siglip_dual_encoder_dispatch_and_gradients():
    for loss_name in ("clip", "siglip"):
        m = _model(loss=loss_name).train()
        img, txt = m(_pixels(b=4), _ids(b=4))
        loss = m.loss(img, txt)
        loss.backward()
        assert loss.ndim == 0 and torch.isfinite(loss)
        assert m.logit_scale.grad is not None and m.image.proj.weight.grad is not None
        assert m.text.lm.layers[0].attn.q_proj.weight.grad.abs().sum() > 0
        if loss_name == "siglip":
            assert m.logit_bias.grad is not None and m.logit_bias.grad != 0
        else:
            assert m.logit_bias.grad is None                             # CLIP never touches the bias


# =========================================================================== #
# §4 evaluation
# =========================================================================== #


def test_retrieval_perfect_and_hand_built_ranks():
    img = torch.eye(4)
    txt = torch.eye(4).repeat_interleave(2, dim=0)                    # two identical captions per image
    t2i_map = torch.arange(4).repeat_interleave(2)
    m = C.retrieval_metrics(img, txt, t2i_map)
    assert m["t2i_R@1"] == 1.0 and m["i2t_R@1"] == 1.0 and m["t2i_median_rank"] == 1.0
    # make caption 0 prefer image 1 (rank 1) and caption 1 prefer images 1 and 2 (rank 2)
    txt2 = txt.clone()
    txt2[0] = torch.tensor([0.5, 0.8, 0.0, 0.0])
    txt2[1] = torch.tensor([0.3, 0.8, 0.5, 0.0])
    t2i, i2t = C.retrieval_ranks(img, txt2, t2i_map)
    assert t2i.tolist()[:2] == [1, 2] and t2i[2:].tolist() == [0] * 6
    # image 0's own captions now score 0.5 and 0.3 in its row; captions of other images score 0 → best rank 0
    assert i2t[0].item() == 0 and i2t.tolist() == [0, 0, 0, 0]
    r = C.recall_at_k(t2i)
    assert math.isclose(r["R@1"], 6 / 8) and r["R@5"] == 1.0


def test_retrieval_i2t_uses_the_best_caption_of_each_image():
    img = torch.eye(3)
    # image 0: one perfect caption and one that points at image 2; image 1: two weak captions;
    # image 2: a caption that also likes image 1
    txt = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.2, 0.9], [0.0, 0.1, 0.9], [0.0, 0.5, 0.8]])
    t2i_map = torch.tensor([0, 0, 1, 1, 2])
    t2i, i2t = C.retrieval_ranks(img, txt, t2i_map)
    assert t2i.tolist() == [0, 1, 1, 1, 0]
    assert i2t[0].item() == 0                     # the perfect caption wins; the bad one is ignored
    assert i2t[1].item() == 1                     # image 1's row: caption 4 (0.5) beats its best own caption (0.2)
    assert i2t[2].item() == 3                     # captions 1, 2, 3 all score above image 2's own caption (0.8)


def test_zero_shot_weights_are_template_averaged_and_normalised():
    calls = []

    def tokenize(strings):
        calls.append(list(strings))
        return torch.tensor([[len(s)] for s in strings])

    def encode_text(ids):
        g = torch.Generator().manual_seed(int(ids.sum()))
        return F.normalize(torch.randn(ids.shape[0], 6, generator=g), dim=-1)

    templates = ["a photo of a {}.", "a drawing of a {}."]
    W = C.zero_shot_weights(encode_text, tokenize, ["cat", "zebra"], templates)
    assert W.shape == (2, 6) and calls[0] == ["a photo of a cat.", "a drawing of a cat."]
    torch.testing.assert_close(W.norm(dim=-1), torch.ones(2), atol=1e-6, rtol=1e-6)
    expect = F.normalize(encode_text(tokenize(calls[1])).mean(0), dim=-1)
    torch.testing.assert_close(W[1], expect)
    probs = C.zero_shot_predict(W, W, logit_scale=50.0)
    assert probs.argmax(-1).tolist() == [0, 1] and torch.allclose(probs.sum(-1), torch.ones(2))


def test_knn_and_linear_probe_on_separable_clusters():
    g = torch.Generator().manual_seed(0)
    centers = F.normalize(torch.randn(3, 16, generator=g), dim=-1)
    ytr = torch.arange(3).repeat(40)
    xtr = F.normalize(centers[ytr] + 0.1 * torch.randn(120, 16, generator=g), dim=-1)
    yte = torch.arange(3).repeat(10)
    xte = F.normalize(centers[yte] + 0.1 * torch.randn(30, 16, generator=g), dim=-1)
    pred = C.knn_predict(xtr, ytr, xte, k=5, num_classes=3)
    assert pred.shape == (30,) and (pred == yte).float().mean() > 0.95
    head = C.fit_linear_probe(xtr, ytr, 3, steps=200)
    assert (head(xte).argmax(-1) == yte).float().mean() > 0.95
    # random labels → kNN is at chance
    rand_pred = C.knn_predict(xtr, torch.randint(0, 3, (120,), generator=g), xte, k=5, num_classes=3)
    assert 0.1 < (rand_pred == yte).float().mean() < 0.7
