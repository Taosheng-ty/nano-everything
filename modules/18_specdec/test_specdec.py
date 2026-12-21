"""Tests for the speculative-decoding module (modules/18_specdec/README.md).

Select the implementation with ``SPECDEC_IMPL=reference|skeleton`` (default reference):
    SPECDEC_IMPL=skeleton python -m pytest modules/18_specdec/test_specdec.py -k "residual or greedy_accept or sampling_matches or expected_tau"
The target model always comes from ``nano_everything.core.modules``. Everything runs on CPU
in well under a minute at toy sizes (d_model 64, 4 heads, 2 layers, vocab 97); the tests
marked ``released`` additionally use the released checkpoints under ``data/specdec/ckpt/``
and the base model under ``data/base/ckpt/`` and are skipped when those are absent.

Oracle for every drafter: greedy decoding of the target through the plain cached loop. Every
speculative method must reproduce it token for token (losslessness does not depend on how
good the drafter is, so random-init drafters are enough for those tests). The distribution
test checks the sampled-mode identity with a chi-square test at a tiny vocabulary.
"""

from __future__ import annotations

import importlib
import os

import pytest
import torch

from nano_everything.core import paths
from nano_everything.core.modules import TransformerLM

IMPL = os.environ.get("SPECDEC_IMPL", "reference")
S = importlib.import_module(f"nano_everything.specdec.{IMPL}")

VOCAB, CTX, D, LAYERS, HEADS, DFF = 97, 64, 64, 2, 4, 96
MAX_LEN = 256


def _lm(seed=0, layers=LAYERS, d=D, heads=HEADS, dff=DFF):
    torch.manual_seed(seed)
    lm = TransformerLM(VOCAB, CTX, d, layers, heads, dff)
    return S.freeze(lm)


def _target(seed=0):
    return S.CachedLM(_lm(seed), max_len=MAX_LEN)


def _ids(T=12, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (1, T), generator=g)


def _oracle(target, ids, n):
    """Greedy continuation by full recompute with the plain TransformerLM (no cache at all)."""
    seq = ids.clone()
    for _ in range(n):
        nxt = target.lm(seq)[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], 1)
    return seq


# =========================================================================== #
# shared machinery
# =========================================================================== #


def test_cached_lm_matches_plain_forward_and_greedy_loop():
    target = _target()
    ids = _ids(20)
    out = target(ids)
    ref = target.lm(ids)
    assert torch.allclose(out.logits, ref, atol=1e-5)
    assert len(out.hidden) == LAYERS + 1 and out.hidden[0].shape == (1, 20, D)
    assert torch.allclose(out.final, target.lm.ln_final(out.hidden[-1]))
    # cached greedy loop == recompute-everything greedy loop
    assert torch.equal(S.greedy_generate(target, ids, 15), _oracle(target, ids, 15))


def test_kv_cache_rollback_and_chunked_prefill():
    target = _target()
    ids = _ids(24)
    cache = target.new_cache(1, 64)
    a = target(ids[:, :10], cache).logits
    b = target(ids[:, 10:], cache).logits
    assert cache.len == 24
    full = target(ids).logits
    assert torch.allclose(torch.cat([a, b], 1), full, atol=1e-5)
    cache.truncate(10)
    assert cache.len == 10
    c = target(ids[:, 10:17], cache).logits
    assert torch.allclose(c, full[:, 10:17], atol=1e-5)


# =========================================================================== #
# §1 speculative sampling
# =========================================================================== #


def test_residual_distribution():
    p = torch.tensor([0.5, 0.3, 0.2])
    q = torch.tensor([0.2, 0.5, 0.3])
    r = S.residual_distribution(p, q)
    assert torch.allclose(r, torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(S.residual_distribution(p, p), p)   # perfect drafter: fall back to p


def test_greedy_accept_stops_at_first_mismatch():
    logits = torch.full((5, 7), -10.0)
    top = [3, 1, 4, 1, 5]
    for j, t in enumerate(top):
        logits[j, t] = 0.0
    assert S.greedy_accept(logits, torch.tensor([3, 1, 4, 1])) == [3, 1, 4, 1, 5]      # all accepted + bonus
    assert S.greedy_accept(logits, torch.tensor([3, 2, 4, 1])) == [3, 1]               # mismatch at 1 → target's argmax
    assert S.greedy_accept(logits, torch.tensor([0, 1, 4, 1])) == [3]                  # mismatch at 0


def _chi2(counts: torch.Tensor, expected: torch.Tensor) -> float:
    return float(((counts - expected) ** 2 / expected).sum())


def test_speculative_sampling_matches_target_distribution():
    """20k runs of the acceptance rule at V = 5, γ = 2 with fixed p and q matrices: the
    first output token must be p[0]-distributed and, when the first draft is accepted, the
    second output token must be p[1]-distributed (chi-square, 4 dof, 99.9% critical value 18.47)."""
    V, gamma, N = 5, 2, 20000
    g = torch.Generator().manual_seed(0)
    p = torch.softmax(torch.randn(gamma + 1, V, generator=g) * 1.5, -1)
    q = torch.softmax(torch.randn(gamma, V, generator=g) * 1.5, -1)
    first = torch.zeros(V)
    second = torch.zeros(V)
    n_second = 0
    for _ in range(N):
        drafts = torch.multinomial(q, 1, generator=g).squeeze(-1)
        out = S.speculative_accept(p, drafts, q, g)
        first[out[0]] += 1
        if len(out) >= 2:
            second[out[1]] += 1
            n_second += 1
    assert _chi2(first, N * p[0]) < 18.47, (first / N, p[0])
    assert n_second > 1000
    assert _chi2(second, n_second * p[1]) < 18.47, (second / n_second, p[1])
    # a deterministic drafter (probs None) is a point mass: same identity must hold
    first = torch.zeros(V)
    for _ in range(N):
        drafts = torch.multinomial(q, 1, generator=g).squeeze(-1)
        out = S.speculative_accept(p, drafts, None, g)
        first[out[0]] += 1
    assert _chi2(first, N * p[0]) < 18.47


def test_expected_tau():
    assert S.expected_tau(0.0, 4) == pytest.approx(1.0)
    assert S.expected_tau(1.0, 4) == pytest.approx(5.0)
    assert S.expected_tau(0.8, 8) == pytest.approx((1 - 0.8 ** 9) / 0.2)


def test_lossless_greedy_draft_lm():
    target = _target(0)
    draft = S.CachedLM(_lm(seed=1, layers=1, d=32, heads=4, dff=48), max_len=MAX_LEN)
    drafter = S.DraftLMDrafter(draft, gamma=4)
    ids = _ids(12)
    out, stats = S.speculative_generate(target, drafter, ids, 40)
    assert torch.equal(out, _oracle(target, ids, 40))
    assert out.shape[1] == 12 + 40
    assert stats.new_tokens == 40 and stats.tau >= 1.0 and stats.num_steps <= 40


def test_draft_lm_perfect_drafter_accepts_everything():
    """When the draft LM IS the target, every draft is accepted and τ = γ + 1."""
    target = _target(0)
    drafter = S.DraftLMDrafter(S.CachedLM(target.lm, max_len=MAX_LEN), gamma=4)
    ids = _ids(10)
    out, stats = S.speculative_generate(target, drafter, ids, 30)
    assert torch.equal(out, _oracle(target, ids, 30))
    assert all(n == 4 for n in stats.accepted[:-1]), stats.accepted
    assert stats.tau == pytest.approx(30 / stats.num_steps)


def test_speculative_sampled_mode_runs_and_reports_tau():
    target = _target(0)
    drafter = S.DraftLMDrafter(S.CachedLM(_lm(seed=2, layers=1, d=32, heads=4, dff=48), max_len=MAX_LEN), gamma=3)
    g = torch.Generator().manual_seed(0)
    out, stats = S.speculative_generate(target, drafter, _ids(8), 25, temperature=1.0, generator=g)
    assert out.shape[1] == 8 + 25
    assert 1.0 <= stats.tau <= 4.0
    assert 0.0 <= stats.acceptance_rate <= 1.0


def test_cache_and_bank_invariant():
    """At the top of every verification step the target's cache and the feature bank both hold
    exactly S − 1 positions (S = committed length), the stored hidden states equal a plain
    forward's, and the per-step records add up to the token budget."""
    target = _target(0)
    drafter = S.DraftLMDrafter(S.CachedLM(_lm(seed=1, layers=1, d=32, heads=4, dff=48), max_len=MAX_LEN), gamma=4)
    # run the loop by hand for a few steps to inspect the bank
    ids = _ids(9)
    out, stats = S.speculative_generate(target, drafter, ids, 20)
    S_total = out.shape[1]
    # rebuild the bank by replaying: a fresh forward over all but the last token
    ref = target(out[:, :-1])
    bank = S.FeatureBank(LAYERS, D, 64)
    bank.append(ref, S_total - 1)
    assert bank.len == S_total - 1
    assert torch.allclose(bank.hidden(LAYERS), ref.hidden[LAYERS])
    # the loop's invariant, observed by the loop itself at the top of every step: a bank that
    # grows by n instead of n + 1 passes every losslessness test (the drafter only drafts worse)
    # and is caught only here
    assert all(s["bank_len"] == s["start"] - 1 for s in stats.steps), [(s["start"], s["bank_len"]) for s in stats.steps]
    assert all(s["cache_len"] == s["start"] - 1 for s in stats.steps), [(s["start"], s["cache_len"]) for s in stats.steps]
    assert stats.steps[-1]["start"] > 9                    # more than one step, so the invariant was re-established
    # the steps add up
    assert sum(len(s["committed"]) for s in stats.steps) == 20
    assert all(s["accepted"] <= s["gamma"] for s in stats.steps)


# =========================================================================== #
# §2 Medusa
# =========================================================================== #


def test_medusa_head_shapes_and_init():
    target = _target(0)
    heads = S.MedusaHeads(D, VOCAB, 4, target.lm.lm_head.weight)
    final = torch.randn(2, 5, D)
    lg = heads(final)
    assert lg.shape == (4, 2, 5, VOCAB)
    # zero-init ResBlock + copied weights: a fresh head equals the target's LM head
    assert torch.allclose(lg[0], target.lm.lm_head(final), atol=1e-6)
    assert S.count_parameters(heads) == 4 * (D * D + D + D * VOCAB)


def test_medusa_loss_offsets():
    """ids are a sequence where x_{t+2} = x_t + 1 (mod V); a head that predicts
    ``x_t + 1`` at offset 2 has near-zero loss as head 1, while using it as head 2 (offset 3) does not."""
    T = 16
    base = torch.arange(T) // 2
    ids = (base % VOCAB)[None]                         # 0 0 1 1 2 2 …  so x_{t+2} = x_t + 1
    logits = torch.full((1, 1, T, VOCAB), -20.0)
    for t in range(T):
        logits[0, 0, t, (int(ids[0, t]) + 1) % VOCAB] = 20.0
    good = S.medusa_loss(logits, ids)                   # K = 1, head 1 → offset 2
    bad = S.medusa_loss(torch.cat([torch.zeros_like(logits), logits]), ids)  # offset 3 for the good head
    assert good < 1e-3
    assert bad > 1.0


def test_lossless_greedy_medusa():
    target = _target(0)
    torch.manual_seed(5)
    heads = S.MedusaHeads(D, VOCAB, 4, target.lm.lm_head.weight)
    for b in heads.blocks:                               # perturb so the heads are not the identity
        torch.nn.init.normal_(b.linear.weight, std=0.1)
    drafter = S.MedusaDrafter(heads)
    ids = _ids(12)
    out, stats = S.speculative_generate(target, drafter, ids, 40)
    assert torch.equal(out, _oracle(target, ids, 40))
    assert stats.num_steps >= 1 and stats.tau >= 1.0


# =========================================================================== #
# §3 EAGLE
# =========================================================================== #


def test_eagle_forward_shapes_and_fusion():
    target = _target(0)
    torch.manual_seed(1)
    drafter = S.build_drafter("eagle", target, gamma=4)
    feats = torch.randn(2, 7, D)
    ids = torch.randint(0, VOCAB, (2, 7))
    pos = torch.arange(7)
    out = drafter(feats, ids, pos)
    assert out.shape == (2, 7, D)
    assert drafter.head(out).shape == (2, 7, VOCAB)
    # both halves of the fusion matter
    assert not torch.allclose(drafter(torch.zeros_like(feats), ids, pos), out)
    assert not torch.allclose(drafter(feats, torch.zeros_like(ids), pos), out)
    # cached forward == plain forward
    cache = drafter.new_cache()
    a = drafter(feats[:1, :4], ids[:1, :4], pos[:4], cache)
    b = drafter(feats[:1, 4:], ids[:1, 4:], pos[4:], cache)
    assert torch.allclose(torch.cat([a, b], 1), out[:1], atol=1e-5)
    # the shared target modules are not in the drafter's state_dict
    assert not any(k.startswith("_shared") for k in drafter.state_dict())


def test_eagle_loss_terms():
    pred = torch.randn(2, 6, D)
    tgt = pred.clone()
    ids = torch.randint(0, VOCAB, (2, 7))
    logits = torch.full((2, 6, VOCAB), -20.0)
    logits.scatter_(-1, ids[:, 1:, None], 20.0)
    loss, lf, lt = S.eagle_loss(pred, tgt, logits, ids)
    assert lf == 0 and lt < 1e-3 and loss < 1e-3


def test_lossless_greedy_eagle():
    target = _target(0)
    torch.manual_seed(2)
    drafter = S.build_drafter("eagle", target, gamma=4)
    ids = _ids(12)
    out, stats = S.speculative_generate(target, drafter, ids, 40)
    assert torch.equal(out, _oracle(target, ids, 40))
    assert stats.num_steps >= 1


# =========================================================================== #
# §4 DFlash
# =========================================================================== #


def test_loss_weights():
    w = S.loss_weights(16, 7.0)
    assert w.shape == (15,) and w[0] == 1.0
    assert torch.allclose(w, torch.exp(-(torch.arange(1, 16).float() - 1) / 7.0))
    assert torch.equal(S.loss_weights(8, 0), torch.ones(7))


def test_make_blocks():
    ids = torch.arange(40)[None]
    anchors = torch.tensor([[3, 20]])
    bids, pos, labels = S.make_blocks(ids, anchors, 8, mask_id=VOCAB)
    assert bids.shape == (1, 2, 8) and pos.shape == (1, 2, 8) and labels.shape == (1, 2, 7)
    assert bids[0, 0, 0] == 3 and (bids[0, 0, 1:] == VOCAB).all()
    assert torch.equal(labels[0, 1], torch.arange(21, 28))
    assert torch.equal(pos[0, 0], torch.arange(3, 11))


def test_dflash_block_fill_shape():
    target = _target(0)
    torch.manual_seed(3)
    drafter = S.build_drafter("dflash", target, block=8, num_layers=2, feature_layers=(1, 2))
    ids = _ids(30)
    out = target(ids)
    h_ctx = drafter.fuse_features(out.hidden)
    assert h_ctx.shape == (1, 30, D)
    anchors = torch.tensor([[4, 12, 20]])
    bids, pos, labels = S.make_blocks(ids, anchors, 8, drafter.mask_id)
    mask = S.dflash_training_mask(anchors, 8, 30)
    assert mask.shape == (1, 24, 30 + 24)
    logits = drafter(bids.reshape(1, -1), pos.reshape(1, -1), h_ctx, torch.arange(30), mask)
    assert logits.shape == (1, 24, VOCAB)
    loss = S.dflash_loss(logits.reshape(1, 3, 8, VOCAB), labels, S.loss_weights(8, 4.0))
    assert torch.isfinite(loss) and loss > 0
    # one inference block
    drafter.reset()
    bank = S.FeatureBank(LAYERS, D, 64)
    bank.append(out, 29)
    toks, probs = drafter.propose(ids[0], bank, 0.0)
    assert toks.shape == (7,) and probs is None
    assert drafter.ctx_kv[0][0].shape == (1, HEADS, 29, D // HEADS)


def test_dflash_training_mask_is_causal_in_context():
    """A block anchored at a must not see context features at positions ≥ a, and the
    blocks of one sequence must not see each other."""
    target = _target(0)
    torch.manual_seed(4)
    drafter = S.build_drafter("dflash", target, block=4, num_layers=1, feature_layers=(1, 2))
    ids = _ids(20)
    hid = target(ids).hidden
    anchors = torch.tensor([[2, 10]])
    bids, pos, _ = S.make_blocks(ids, anchors, 4, drafter.mask_id)
    mask = S.dflash_training_mask(anchors, 4, 20)
    ctx_pos = torch.arange(20)
    h = drafter.fuse_features(hid)
    ref = drafter(bids.reshape(1, -1), pos.reshape(1, -1), h, ctx_pos, mask)
    # perturb features at positions >= 10: block 2 (anchor 10) and block 1 (anchor 2) unchanged
    h2 = h.clone()
    h2[:, 10:] += 10.0
    out = drafter(bids.reshape(1, -1), pos.reshape(1, -1), h2, ctx_pos, mask)
    assert torch.allclose(out, ref, atol=1e-5)
    # perturb positions 2..9: block 1 unchanged, block 2 changes
    h3 = h.clone()
    h3[:, 2:10] += 10.0
    out = drafter(bids.reshape(1, -1), pos.reshape(1, -1), h3, ctx_pos, mask)
    assert torch.allclose(out[:, :4], ref[:, :4], atol=1e-5)
    assert not torch.allclose(out[:, 4:], ref[:, 4:], atol=1e-3)
    # inference block == the training block for the same anchor (same context, same positions)
    drafter.reset()
    bank = S.FeatureBank(LAYERS, D, 64)
    full = target(ids[:, :11])
    bank.append(full, 10)
    toks, _ = drafter.propose(ids[0, :11], bank, 0.0)
    assert torch.equal(toks, ref[0, 5:8].argmax(-1))


def test_dflash_features_matter():
    """Zeroing the injected target features changes the draft (the KV injection is live)."""
    target = _target(0)
    torch.manual_seed(6)
    drafter = S.build_drafter("dflash", target, block=8, num_layers=2, feature_layers=(1, 2))
    ids = _ids(30)
    out = target(ids)
    ctx_pos = torch.arange(29)
    bids = torch.full((1, 8), drafter.mask_id)
    bids[0, 0] = ids[0, 29]
    pos = torch.arange(29, 37)
    h = drafter.fuse_features([x[:, :29] for x in out.hidden])
    a = drafter(bids, pos, h, ctx_pos)
    b = drafter(bids, pos, torch.zeros_like(h), ctx_pos)
    c = drafter(bids, pos, None, None)
    assert not torch.allclose(a, b, atol=1e-3)
    assert not torch.allclose(a, c, atol=1e-3)


def test_lossless_greedy_dflash():
    target = _target(0)
    torch.manual_seed(7)
    drafter = S.build_drafter("dflash", target, block=8, num_layers=2, feature_layers=(1, 2))
    ids = _ids(12)
    out, stats = S.speculative_generate(target, drafter, ids, 40)
    assert torch.equal(out, _oracle(target, ids, 40))
    assert drafter.gamma == 7 and all(s["gamma"] == 7 for s in stats.steps)
    # sampled mode runs too
    g = torch.Generator().manual_seed(0)
    out2, _ = S.speculative_generate(target, drafter, ids, 20, temperature=1.0, generator=g)
    assert out2.shape[1] == 32


def test_dflash_tokens_ablation_drafter():
    target = _target(0)
    torch.manual_seed(8)
    drafter = S.build_drafter("dflash", target, block=8, num_layers=1, ctx_source="tokens", feature_layers=(1, 2))
    ids = _ids(12)
    out, _ = S.speculative_generate(target, drafter, ids, 20)
    assert torch.equal(out, _oracle(target, ids, 20))


# =========================================================================== #
# released checkpoints (skipped when absent)
# =========================================================================== #

HELD_OUT = [
    "The little rabbit hopped into the garden and",
    "Mia and her dad built a big sandcastle on the beach.",
    "One cold morning, Tim found a lost puppy near the",
    "Anna wanted to bake cookies, but she had no sugar.",
    "A tiny frog sat on a leaf and looked at the moon.",
    "Ben and Sam were playing with a red kite when",
    "The old cat liked to sleep in the warm sun, but today",
    "Lucy saw a big box on the table. Inside the box was",
]


def _released():
    base = paths.ckpt_path("base", "tinystories.pt")
    need = [base] + [paths.ckpt_path("specdec", f"{m}.pt") for m in ("medusa", "eagle", "dflash", "dflash_tokens")]
    if not all(p.exists() for p in need):
        pytest.skip("released checkpoints not present (bash scripts/download_checkpoints.sh base specdec)")
    from nano_everything.specdec import train as T
    target = T.load_target(base, "cpu")
    return T, target


@pytest.fixture(scope="module")
def released():
    return _released()


def _tau(T, target, drafter, n_new=48):
    tok = T.tokenizer()
    taus, ok = [], True
    for prompt in HELD_OUT:
        ids = torch.tensor([tok.encode(prompt)])
        out, stats = S.speculative_generate(target, drafter, ids, n_new)
        taus.append(stats.tau)
        ok &= torch.equal(out, S.greedy_generate(target, ids, n_new))
    return sum(taus) / len(taus), ok


@pytest.mark.released
def test_released_lossless_and_tau_ordering(released):
    T, target = released
    medusa = T.load_drafter("medusa", target, "cpu")
    eagle = T.load_drafter("eagle", target, "cpu")
    dflash = T.load_drafter("dflash", target, "cpu")
    tau_m, ok_m = _tau(T, target, medusa)
    tau_e, ok_e = _tau(T, target, eagle)
    tau_d, ok_d = _tau(T, target, dflash)
    assert ok_m and ok_e and ok_d, "speculative greedy output differs from the target's greedy loop"
    assert tau_e > tau_m, (tau_e, tau_m)          # §3: EAGLE above Medusa on held-out prompts
    # §4: threshold stated in results.md; the reference drafter measures 2.71 on these eight prompts
    # (3.05 on the 16 validation openings × 128 tokens of the bench), Medusa 1.74, EAGLE 2.54
    assert tau_d > 2.4, tau_d


@pytest.mark.released
def test_released_dflash_features_beat_tokens_and_block_generalises(released):
    T, target = released
    dflash = T.load_drafter("dflash", target, "cpu")
    tokens_only = T.load_drafter("dflash_tokens", target, "cpu")
    tau_f, ok_f = _tau(T, target, dflash)
    tau_t, ok_t = _tau(T, target, tokens_only)
    assert ok_f and ok_t
    assert tau_f > tau_t, (tau_f, tau_t)
    # block-size generalisation: the block-16 drafter run with block 8 stays lossless and useful
    dflash.block, dflash.gamma = 8, 7
    tau_8, ok_8 = _tau(T, target, dflash)
    assert ok_8 and 2.0 < tau_8 <= tau_f + 0.5, (tau_8, tau_f)   # reference: 2.42 at block 8 vs 2.71 at block 16
