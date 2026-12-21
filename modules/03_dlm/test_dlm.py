"""Tests for the masked-diffusion LM tutorial (modules/03_dlm/README.md).

Run with:  DLM_IMPL=reference python -m pytest modules/03_dlm/test_dlm.py -q
           DLM_IMPL=skeleton  python -m pytest modules/03_dlm/test_dlm.py -q     (your implementation)

The model base is your ``nano_everything/core/modules.py`` (TransformerBlock, RoPE, RMSNorm, ...).
Every test runs on CPU in well under a minute except the GPU-marked checkpoint test.
"""

from __future__ import annotations

import importlib
import math
import os
from pathlib import Path

import pytest
import torch

from nano_everything.core import modules as M
from nano_everything.core.paths import TOKENIZER_MERGES, TOKENIZER_VOCAB, ckpt_path

# one thread per core makes these small models 50x slower on a 96-core host
torch.set_num_threads(min(8, os.cpu_count() or 8))

IMPL = os.environ.get("DLM_IMPL", "reference")
D = importlib.import_module(f"nano_everything.dlm.{IMPL}")

V, CTX, DM, L, H, DFF = 50, 16, 32, 2, 4, 64


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    cfg = dict(vocab_size=V, context_length=CTX, d_model=DM, num_layers=L, num_heads=H, d_ff=DFF)
    cfg.update(kw)
    return D.MaskedDiffusionLM(**cfg).eval()


@pytest.fixture
def model():
    return _model()


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


# =========================================================================== #
# §1 forward process
# =========================================================================== #


def test_sample_t_range_and_low_discrepancy():
    g = _gen(1)
    t = D.sample_t(8, low_discrepancy=True, generator=g)
    assert t.shape == (8,) and (t > 0).all() and (t <= 1).all()
    gaps = t.sort().values.diff()
    assert torch.allclose(gaps, torch.full((7,), 1 / 8), atol=1e-5), "stratified: sorted t spaced exactly 1/B"
    t2 = D.sample_t(1000, low_discrepancy=False, generator=g)
    assert (t2 >= 1e-3).all() and (t2 <= 1).all() and 0.4 < t2.mean() < 0.6
    assert (D.sample_t(4, eps=0.05, generator=g) >= 0.05).all()


def test_forward_mask_rate_and_mask_id():
    g = _gen(2)
    x0 = torch.randint(0, V, (4, 4000), generator=g)
    t = torch.tensor([0.1, 0.5, 0.9, 1.0])
    x_t, masked = D.forward_mask(x0, t, mask_id=V, generator=g)
    rate = masked.float().mean(dim=1)
    assert torch.allclose(rate, t, atol=0.03), rate
    assert (x_t[masked] == V).all()
    assert torch.equal(x_t[~masked], x0[~masked])
    assert masked[3].all(), "t = 1 masks everything"


def test_forward_mask_respects_keep():
    g = _gen(3)
    x0 = torch.randint(0, V, (3, 20), generator=g)
    keep = torch.zeros(20, dtype=torch.bool)
    keep[:5] = True  # a 5-token prompt
    x_t, masked = D.forward_mask(x0, torch.ones(3), mask_id=V, keep=keep, generator=g)
    assert not masked[:, :5].any() and masked[:, 5:].all()
    assert torch.equal(x_t[:, :5], x0[:, :5])
    keep2 = torch.zeros(3, 20, dtype=torch.bool)
    keep2[1, 10] = True
    _, masked = D.forward_mask(x0, torch.ones(3), mask_id=V, keep=keep2, generator=g)
    assert not masked[1, 10] and masked[0, 10] and masked[2, 10]


# =========================================================================== #
# §2 denoiser
# =========================================================================== #


def test_denoiser_shapes_and_vocab(model):
    x = torch.randint(0, V + 1, (2, CTX))
    out = model(x)
    assert out.shape == (2, CTX, V), "logits over real tokens only; [MASK] is never predicted"
    assert model.mask_id == V
    assert model.token_embeddings.weight.shape[0] == V + 1


def test_denoiser_is_bidirectional_and_ar_is_not(model):
    x = torch.randint(0, V, (1, CTX))
    y = x.clone()
    y[0, -1] = (y[0, -1] + 1) % V  # change only the LAST token
    assert not torch.allclose(model(x)[0, 0], model(y)[0, 0]), "position 0 must see position T-1"
    torch.manual_seed(0)
    ar = M.TransformerLM(V, CTX, DM, L, H, DFF).eval()
    torch.testing.assert_close(ar(x)[0, :-1], ar(y)[0, :-1])


def test_denoiser_attention_equals_causal_attention_at_last_position(model):
    """Same projections, RoPE and output projection as the AR attention: with identical
    weights, the LAST query (which attends to everything under a causal mask too) must give
    the same output, and an earlier query must differ (it now sees the future)."""
    torch.manual_seed(1)
    causal = M.MultiHeadSelfAttention(DM, H, model.layers[0].attn.rope)
    bidir = model.layers[0].attn
    causal.load_state_dict(bidir.state_dict())
    x = torch.randn(2, CTX, DM, generator=_gen(20))
    pos = torch.arange(CTX)
    torch.testing.assert_close(bidir(x, pos)[:, -1], causal(x, pos)[:, -1], rtol=1e-4, atol=1e-5)
    assert not torch.allclose(bidir(x, pos)[:, 0], causal(x, pos)[:, 0])


def test_denoiser_applies_ln_final_before_lm_head(model):
    """RMSNorm with a zero gain maps every residual to zero, so the (bias-free) head must
    output exactly zero logits; a forward that skips ``ln_final`` cannot."""
    x = torch.randint(0, V + 1, (2, CTX))
    assert model(x).abs().max() > 0
    model.ln_final.weight.data.zero_()
    assert torch.equal(model(x), torch.zeros(2, CTX, V))


def test_denoiser_reuses_repo_blocks(model):
    assert all(isinstance(b, M.TransformerBlock) for b in model.layers)
    assert all(isinstance(b.attn, D.BidirectionalAttention) for b in model.layers)
    assert isinstance(model.ln_final, M.RMSNorm) and isinstance(model.lm_head, M.Linear)
    # no time embedding anywhere
    assert not any("time" in n.lower() or "sigma" in n.lower() for n, _ in model.named_parameters())


def test_denoiser_matches_ar_parameter_count_up_to_mask_row(model):
    torch.manual_seed(0)
    ar = M.TransformerLM(V, CTX, DM, L, H, DFF)
    n_ar = sum(p.numel() for p in ar.parameters())
    assert D.count_parameters(model) == n_ar + DM  # one extra embedding row


def test_denoiser_loads_ar_checkpoint_weights(model):
    """Weight names match the AR model (the AR-initialised adaptation setting, as in DiffuLLaMA)."""
    torch.manual_seed(0)
    ar = M.TransformerLM(V, CTX, DM, L, H, DFF)
    sd = ar.state_dict()
    sd["token_embeddings.weight"] = torch.cat([sd["token_embeddings.weight"], torch.zeros(1, DM)])
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing and not unexpected


# =========================================================================== #
# §3 loss
# =========================================================================== #


def test_loss_hand_computation():
    logits = torch.zeros(1, 4, 3)
    logits[0, 0, 0] = math.log(4)  # p(0) at pos 0 = 4/(4+1+1) = 2/3
    logits[0, 1, 1] = math.log(2)  # p(1) at pos 1 = 2/4 = 1/2
    x0 = torch.tensor([[0, 1, 2, 2]])
    masked = torch.tensor([[True, True, False, False]])
    t = torch.tensor([0.5])
    expected = (-math.log(2 / 3) - math.log(1 / 2)) / 0.5 / 4
    assert abs(D.diffusion_loss(logits, x0, masked, t).item() - expected) < 1e-6


def test_loss_ignores_unmasked_positions():
    g = _gen(4)
    logits = torch.randn(2, 6, V, generator=g)
    x0 = torch.randint(0, V, (2, 6), generator=g)
    masked = torch.rand(2, 6, generator=g) < 0.5
    t = torch.tensor([0.3, 0.8])
    base = D.diffusion_loss(logits, x0, masked, t)
    logits2 = logits.clone()
    logits2[~masked] = torch.randn(int((~masked).sum()), V, generator=g)
    assert torch.allclose(D.diffusion_loss(logits2, x0, masked, t), base)
    assert D.diffusion_loss(logits, x0, torch.zeros_like(masked), t).item() == 0.0


def test_loss_is_exact_nll_for_single_token_sequences():
    """T = 1: the bound is tight. The MC estimate over t converges to −log p(x0)."""
    g = _gen(5)
    logits = torch.randn(1, 1, V, generator=g)
    x0 = torch.randint(0, V, (1, 1), generator=g)
    exact = -torch.log_softmax(logits, -1)[0, 0, x0[0, 0]].item()
    est, n = 0.0, 4000
    for _ in range(n):
        t = D.sample_t(1, low_discrepancy=False, eps=1e-6, generator=g)
        _, masked = D.forward_mask(x0, t, V, generator=g)
        est += D.diffusion_loss(logits, x0, masked, t).item()
    assert abs(est / n - exact) < 0.05 * exact + 0.02


def test_loss_is_unbiased_estimate_of_elbo_brute_force():
    """T = 2: integrate the ELBO exactly with Beta integrals and compare to Monte Carlo.

    For a fixed (x_t-independent) predictor, the pattern with k masked tokens has
    probability t^k (1-t)^(T-k); the integrand sums CE over masked positions times 1/t;
    ∫_0^1 t^(k-1) (1-t)^(T-k) dt = B(k, T-k+1). Patterns with k = 0 contribute nothing.
    """
    g = _gen(6)
    T = 2
    logits = torch.randn(1, T, V, generator=g)
    x0 = torch.randint(0, V, (1, T), generator=g)
    ce = -torch.log_softmax(logits, -1)[0].gather(-1, x0[0, :, None]).squeeze(-1)  # (T,)
    exact = 0.0
    for pattern in range(1, 2 ** T):
        bits = [(pattern >> i) & 1 for i in range(T)]
        k = sum(bits)
        beta = math.gamma(k) * math.gamma(T - k + 1) / math.gamma(T + 1)
        exact += beta * sum(ce[i].item() for i in range(T) if bits[i])
    exact /= T
    est, n = 0.0, 6000
    for _ in range(n):
        t = D.sample_t(1, low_discrepancy=False, eps=1e-6, generator=g)
        _, masked = D.forward_mask(x0, t, V, generator=g)
        est += D.diffusion_loss(logits, x0, masked, t).item()
    assert abs(est / n - exact) < 0.08 * exact + 0.02, (est / n, exact)


def test_low_discrepancy_t_reduces_batch_loss_variance(model):
    g = _gen(7)
    x0 = torch.randint(0, V, (32, CTX), generator=g)
    def batch_losses(ld):
        return torch.tensor([D.training_step_loss(model, x0, low_discrepancy=ld, generator=g).item() for _ in range(40)])
    assert batch_losses(True).var() < batch_losses(False).var()


# =========================================================================== #
# §4 sampling
# =========================================================================== #


def test_unmask_schedule():
    assert D.unmask_schedule(10, 4) == [3, 3, 2, 2]
    assert D.unmask_schedule(3, 5) == [1, 1, 1, 0, 0]
    assert D.unmask_schedule(0, 3) == [0, 0, 0]
    assert sum(D.unmask_schedule(257, 7)) == 257


def test_predict_x0_modes(model):
    logits = torch.randn(2, 5, V, generator=_gen(8))
    tok, conf = D.predict_x0(logits, temperature=0.0, top_p=1.0)
    assert torch.equal(tok, logits.argmax(-1))
    torch.testing.assert_close(conf, logits.softmax(-1).max(-1).values)
    tok, conf = D.predict_x0(logits, temperature=1.0, top_p=0.5, generator=_gen(1))
    probs = logits.softmax(-1)
    for b in range(2):
        for i in range(5):
            sp = probs[b, i].sort(descending=True)
            nucleus = sp.indices[(sp.values.cumsum(0) - sp.values) < 0.5]
            assert tok[b, i] in nucleus
    assert (conf > 0).all() and (conf <= 1).all()
    # the confidence is the probability of the token actually sampled, under the
    # temperature-scaled, top-p-filtered distribution (not the max probability)
    filtered = D._top_p_filter(torch.softmax(logits / 1.0, dim=-1), 0.5)
    torch.testing.assert_close(conf, filtered.gather(-1, tok.unsqueeze(-1)).squeeze(-1))
    tok2, conf2 = D.predict_x0(logits, temperature=2.0, top_p=1.0, generator=_gen(2))
    torch.testing.assert_close(conf2, torch.softmax(logits / 2.0, -1).gather(-1, tok2.unsqueeze(-1)).squeeze(-1))


def test_generate_fills_all_masks_keeps_prompt_and_is_deterministic_greedy(model):
    prompt = torch.randint(0, V, (2, 3), generator=_gen(9))
    out = D.generate(model, prompt, gen_length=8, steps=4)
    assert out.shape == (2, 11)
    assert torch.equal(out[:, :3], prompt)
    assert (out != model.mask_id).all() and (out < V).all()
    assert torch.equal(out, D.generate(model, prompt, gen_length=8, steps=4))
    assert D.generate(model, None, gen_length=6, steps=3, batch_size=3).shape == (3, 6)


def test_denoise_reveals_scheduled_counts_each_step(model):
    x = torch.full((1, 10), model.mask_id)
    x[0, :2] = 1
    traj = []
    D.denoise(model, x, steps=3, trajectory=traj)
    counts = [int((s == model.mask_id).sum()) for s in traj]
    assert counts == [8 - 3, 8 - 6, 0]  # schedule [3, 3, 2]


def test_semi_autoregressive_blocks_fill_left_to_right(model):
    x = torch.full((1, 12), model.mask_id)
    traj = []
    D.denoise(model, x, steps=2, block_length=4, trajectory=traj)
    assert len(traj) == 6  # 3 blocks × 2 steps
    after_block1 = traj[1][0]
    assert (after_block1[:4] != model.mask_id).all() and (after_block1[4:] == model.mask_id).all()
    after_block2 = traj[3][0]
    assert (after_block2[:8] != model.mask_id).all() and (after_block2[8:] == model.mask_id).all()
    assert (traj[-1] != model.mask_id).all()


def test_semi_autoregressive_blocks_start_after_prompt(model):
    """Blocks are consecutive chunks of the *masked* positions, not of raw positions: with a
    3-token prompt and 8 masks, block_length 4 and one step per block, the first block
    fills positions 3-6 and leaves 7-10 masked."""
    x = torch.full((1, 11), model.mask_id)
    x[0, :3] = torch.tensor([1, 2, 3])
    traj = []
    D.denoise(model, x, steps=1, block_length=4, trajectory=traj)
    assert len(traj) == 2
    first = traj[0][0]
    assert torch.equal(first[:3], torch.tensor([1, 2, 3]))
    assert (first[3:7] != model.mask_id).all() and (first[7:] == model.mask_id).all()
    assert (traj[1] != model.mask_id).all()


def test_low_confidence_reveals_most_confident_first(model):
    x = torch.full((1, 8), model.mask_id)
    logits = model(x)
    conf = logits.softmax(-1).max(-1).values[0]
    traj = []
    D.denoise(model, x, steps=4, remasking="low_confidence", trajectory=traj)
    first = (traj[0][0] != model.mask_id).nonzero().flatten()
    assert set(first.tolist()) == set(conf.topk(2).indices.tolist())


def test_random_remasking_differs_from_low_confidence_and_is_seeded(model):
    x = torch.full((2, 16), model.mask_id)
    a = D.denoise(model, x, steps=4, remasking="random", generator=_gen(3))
    b = D.denoise(model, x, steps=4, remasking="random", generator=_gen(3))
    assert torch.equal(a, b)
    trj_r, trj_c = [], []
    D.denoise(model, x, steps=4, remasking="random", generator=_gen(3), trajectory=trj_r)
    D.denoise(model, x, steps=4, remasking="low_confidence", trajectory=trj_c)
    assert not torch.equal(trj_r[0] == model.mask_id, trj_c[0] == model.mask_id)
    with pytest.raises(ValueError):
        D.denoise(model, x, steps=2, remasking="bogus")


def test_one_step_equals_argmax_of_single_forward(model):
    x = torch.full((1, CTX), model.mask_id)
    x[0, 0] = 7
    out = D.denoise(model, x, steps=1)
    pred = model(x).argmax(-1)
    assert torch.equal(out[0, 1:], pred[0, 1:]) and out[0, 0] == 7


# =========================================================================== #
# §5 conditioning, infilling, scoring, CFG
# =========================================================================== #


def test_infill_only_changes_holes(model):
    x = torch.randint(0, V, (2, CTX), generator=_gen(10))
    holes = torch.zeros(2, CTX, dtype=torch.bool)
    holes[0, 4:8] = True
    holes[1, 0:2] = True
    holes[1, 12:14] = True
    x_h = x.masked_fill(holes, model.mask_id)
    out = D.infill(model, x_h, steps=3)
    assert torch.equal(out[~holes], x[~holes]) and (out != model.mask_id).all()


def test_window_nll_bound_is_exact_for_one_and_two_tokens(model):
    x0 = torch.randint(0, V, (2, CTX), generator=_gen(12))
    # one token: exactly the conditional NLL of that token given everything else
    xm = x0.clone()
    xm[:, 5] = model.mask_id
    exact1 = -torch.log_softmax(model(xm).float(), -1)[:, 5].gather(-1, x0[:, 5:6]).squeeze(-1)
    torch.testing.assert_close(D.window_nll_bound(model, x0, 5, 6), exact1, rtol=1e-4, atol=1e-5)

    # two tokens: average over the two generation orders of the chain-rule NLL
    def ce(masked_positions, i):
        xm = x0.clone()
        xm[:, masked_positions] = model.mask_id
        return -torch.log_softmax(model(xm).float(), -1)[:, i].gather(-1, x0[:, i:i + 1]).squeeze(-1)

    order_a = ce([5, 6], 5) + ce([6], 6)   # 5 first, then 6 given 5
    order_b = ce([5, 6], 6) + ce([5], 5)   # 6 first, then 5 given 6
    torch.testing.assert_close(D.window_nll_bound(model, x0, 5, 7), (order_a + order_b) / 2, rtol=1e-4, atol=1e-5)
    with pytest.raises(AssertionError):
        D.window_nll_bound(model, x0, 0, 11)


def test_infill_auto_picks_lowest_bound_length_and_keeps_context(model):
    left = torch.randint(0, V, (4,), generator=_gen(12))
    right = torch.randint(0, V, (4,), generator=_gen(13))  # 4 + 3 + 4 + (3 + 2 masks) fits CTX = 16
    cands, seed, steps = [1, 2, 3], 7, 3
    # greedy only (n_candidates=0): replicate the search by hand with the exact window bound
    filled, spans, scores = D.infill_auto(model, [left, right], steps, hole_lengths=cands, n_candidates=0, seed=seed)
    expect, degenerate = {}, {}
    for L in cands:
        x = torch.cat([left, torch.full((L,), model.mask_id), right])[None]
        out = D.infill(model, x, min(steps, L), generator=_gen(seed), temperature=0.0)  # steps capped at mask count
        expect[L] = D.window_nll_bound(model, out, 4, 4 + L).item()
        degenerate[L] = out[0, 4] == left[-1] or out[0, 4 + L - 1] == right[0]  # repeats a neighbour → skipped
    ok = [L for L in cands if not degenerate[L]] or cands
    best = min(ok, key=expect.get)
    (a, b), = spans
    assert (a, b) == (4, 4 + best) and scores[0] == pytest.approx(expect[best], rel=1e-4)
    assert torch.equal(filled[:4], left) and torch.equal(filled[b:], right) and (filled != model.mask_id).all()
    # a rejected winner is skipped for the next-best candidate; if everything is rejected, fall back
    winner = filled[a:b].clone()
    filled_r, spans_r, scores_r = D.infill_auto(model, [left, right], steps, hole_lengths=cands, n_candidates=0,
                                                seed=seed, reject=lambda ids, left_, right_: torch.equal(ids, winner))
    (ar_, br_), = spans_r
    assert not torch.equal(filled_r[ar_:br_], winner) and scores_r[0] >= scores[0] - 1e-6
    _, spans_all, scores_all = D.infill_auto(model, [left, right], steps, hole_lengths=cands, n_candidates=0,
                                             seed=seed, reject=lambda ids, left_, right_: True)
    assert spans_all == spans and scores_all[0] == pytest.approx(scores[0], rel=1e-6)
    # sampled candidates are scored alongside the greedy fill, so the best can only improve
    filled_s, spans_s, scores_s = D.infill_auto(model, [left, right], steps, hole_lengths=cands, n_candidates=4,
                                                seed=seed, temperature=1.0)
    assert scores_s[0] <= scores[0] + 1e-5 and torch.equal(filled_s[:4], left) and (filled_s != model.mask_id).all()
    # two holes: resolved left to right, both contexts preserved in order
    mid = torch.randint(0, V, (3,), generator=_gen(14))
    filled2, spans2, scores2 = D.infill_auto(model, [left, mid, right], steps, hole_lengths=cands, seed=seed,
                                             temperature=0.8)
    assert len(spans2) == len(scores2) == 2 and spans2[0][1] <= spans2[1][0]
    (a1, b1), (a2, b2) = spans2
    assert torch.equal(filled2[:a1], left) and torch.equal(filled2[b1:a2], mid) and torch.equal(filled2[b2:], right)
    assert all(1 <= b - a <= 3 for a, b in spans2) and all(math.isfinite(sc) for sc in scores2)


def test_nll_bound_conditional_shape_and_prompt_never_masked(model):
    x0 = torch.randint(0, V, (3, CTX), generator=_gen(11))
    b = D.estimate_nll_bound(model, x0, num_mc=4, prompt_len=5, generator=_gen(0))
    assert b.shape == (3,) and torch.isfinite(b).all() and (b > 0).all()
    # T - prompt_len == 1 → the bound is tight *in expectation*: each MC round contributes
    # either 0 (token not masked, prob 1-t) or nll/t (masked, prob t), so many rounds are
    # needed, but the limit is exactly the conditional NLL of the last token.
    x1 = x0[:, : 6]
    exact = -torch.log_softmax(model(torch.cat([x1[:, :5], torch.full((3, 1), model.mask_id)], 1)), -1)[:, 5]
    exact = exact.gather(-1, x1[:, 5:6]).squeeze(-1)
    est = D.estimate_nll_bound(model, x1, num_mc=3000, prompt_len=5, generator=_gen(1))
    torch.testing.assert_close(est, exact, rtol=0.1, atol=0.05)


def test_nll_bound_conditional_llada_fixed_count_scheme(model):
    """LLaDA's estimator masks exactly l of the n scored tokens and weights by n/l. For a
    one-token continuation l is always 1, so a single round is the exact conditional NLL
    (the Bernoulli scheme needs thousands of rounds for the same number); for two tokens
    many rounds must converge to the exact window bound."""
    x0 = torch.randint(0, V, (3, 6), generator=_gen(21))
    xm = x0.clone()
    xm[:, 5] = model.mask_id
    exact = -torch.log_softmax(model(xm).float(), -1)[:, 5].gather(-1, x0[:, 5:6]).squeeze(-1)
    one_round = D.estimate_nll_bound(model, x0, num_mc=1, prompt_len=5, generator=_gen(0), scheme="fixed_count")
    torch.testing.assert_close(one_round, exact, rtol=1e-4, atol=1e-5)
    x2 = torch.randint(0, V, (2, 7), generator=_gen(22))
    est = D.estimate_nll_bound(model, x2, num_mc=600, prompt_len=5, generator=_gen(1), scheme="fixed_count")
    torch.testing.assert_close(est, D.window_nll_bound(model, x2, 5, 7) / 2, rtol=0.05, atol=0.02)
    with pytest.raises(ValueError):
        D.estimate_nll_bound(model, x2, num_mc=1, scheme="bogus")


def test_cfg_exact_oracle_one_step_greedy(model):
    """steps=1, temperature=0: the generated tokens must be the argmax of
    (1 + w) · logits(x) − w · logits(x with the prompt masked), position by position."""
    P, G, w = 4, 8, 2.0
    prompt = torch.randint(0, V, (2, P), generator=_gen(13))
    x = torch.cat([prompt, torch.full((2, G), model.mask_id)], 1)
    x_unc = x.clone()
    x_unc[:, :P] = model.mask_id
    expected = ((1 + w) * model(x) - w * model(x_unc)).argmax(-1)[:, P:]
    plain = model(x).argmax(-1)[:, P:]
    assert not torch.equal(expected, plain), "pick w so guidance changes at least one token"
    out = D.generate(model, prompt, gen_length=G, steps=1, cfg_scale=w)
    assert torch.equal(out[:, :P], prompt) and torch.equal(out[:, P:], expected)


def test_cfg_scale_zero_matches_plain_and_cfg_runs(model):
    prompt = torch.randint(0, V, (1, 4), generator=_gen(12))
    a = D.generate(model, prompt, gen_length=6, steps=3)
    b = D.generate(model, prompt, gen_length=6, steps=3, cfg_scale=0.0)
    assert torch.equal(a, b)
    c = D.generate(model, prompt, gen_length=6, steps=3, cfg_scale=2.0)
    assert c.shape == (1, 10) and torch.equal(c[:, :4], prompt) and (c != model.mask_id).all()


# =========================================================================== #
# §6 the trained model (GPU, skipped unless the checkpoint exists)
# =========================================================================== #

CKPT = Path(os.environ.get("DLM_CKPT", str(ckpt_path("dlm", "final.pt"))))


@pytest.mark.skipif(not (torch.cuda.is_available() and CKPT.exists()), reason="needs CUDA + trained checkpoint")
def test_trained_model_generates_decodable_text():
    import json
    cfg_file = CKPT.parent / "config.json"
    cfg = json.load(open(cfg_file if cfg_file.exists() else CKPT.parent.parent / "config.json"))
    model = D.MaskedDiffusionLM(cfg["vocab_size"], cfg["context_length"], cfg["d_model"], cfg["num_layers"],
                                cfg["num_heads"], cfg["d_ff"]).cuda().eval()
    model.load_state_dict(torch.load(CKPT, map_location="cuda")["model"])
    tok = M.Tokenizer.from_files(str(TOKENIZER_VOCAB), str(TOKENIZER_MERGES), special_tokens=["<|endoftext|>"])
    prompt = torch.tensor([tok.encode("Once upon a time")], device="cuda")
    out = D.generate(model, prompt, gen_length=64, steps=32)
    text = tok.decode(out[0].tolist())
    assert text.startswith("Once upon a time") and len(text.split()) > 20
    bound = D.estimate_nll_bound(model, out, num_mc=4, prompt_len=prompt.shape[1])
    assert bound.item() < 4.0, "a trained model should assign its own sample a low bound"
