"""KV-cache tests: cached inference must be *exactly* equivalent to uncached.

Run with:  python test_with_impl.py reference modules/00_core/test_kv_cache.py
           python test_with_impl.py skeleton  modules/00_core/test_kv_cache.py
Skipped for implementations without ``TransformerLM.generate`` (e.g. ``mine``).
"""

import importlib
import sys

import pytest
import torch

VOCAB, CTX, D_MODEL, LAYERS, HEADS, D_FF = 97, 16, 32, 2, 4, 64


def _mod():
    # Resolve through sys.modules so test_with_impl.py's alias is honoured.
    return sys.modules.get("nano_everything.core.modules") or importlib.import_module("nano_everything.core.modules")


@pytest.fixture
def model():
    m = _mod()
    if not hasattr(m.TransformerLM, "generate"):
        pytest.skip("this implementation has no TransformerLM.generate")
    torch.manual_seed(0)
    lm = m.TransformerLM(VOCAB, CTX, D_MODEL, LAYERS, HEADS, D_FF)
    lm.eval()
    return lm


def test_incremental_forward_matches_full_forward(model):
    """Feeding tokens one at a time through the cache == one full forward pass."""
    torch.manual_seed(1)
    ids = torch.randint(0, VOCAB, (2, CTX))
    full = model(ids)  # (B, T, V)

    cache = model.new_cache()
    step_logits = [model(ids[:, t : t + 1], kv_cache=cache) for t in range(CTX)]
    incremental = torch.cat(step_logits, dim=1)

    assert cache.seq_len == CTX
    torch.testing.assert_close(incremental, full, rtol=1e-4, atol=1e-5)


def test_prefill_then_chunks_matches_full_forward(model):
    """Prefill on a prefix, then a multi-token chunk (T_new > 1 with T_past > 0)."""
    torch.manual_seed(2)
    ids = torch.randint(0, VOCAB, (1, CTX))
    full = model(ids)

    cache = model.new_cache()
    a = model(ids[:, :5], kv_cache=cache)
    b = model(ids[:, 5:11], kv_cache=cache)
    c = model(ids[:, 11:], kv_cache=cache)
    torch.testing.assert_close(torch.cat([a, b, c], dim=1), full, rtol=1e-4, atol=1e-5)


def test_cache_shapes(model):
    torch.manual_seed(3)
    ids = torch.randint(0, VOCAB, (3, 7))
    cache = model.new_cache()
    model(ids, kv_cache=cache)
    for i in range(LAYERS):
        assert cache[i].k.shape == (3, HEADS, 7, D_MODEL // HEADS)
        assert cache[i].v.shape == (3, HEADS, 7, D_MODEL // HEADS)


def _greedy_uncached(model, ids, n):
    for _ in range(n):
        logits = model(ids[:, -model.context_length :])[:, -1]
        ids = torch.cat([ids, logits.argmax(-1, keepdim=True)], dim=-1)
    return ids


@pytest.mark.parametrize("prompt_len,new_tokens", [(3, 5), (5, CTX + 6), (CTX, 4)])
def test_greedy_generate_matches_uncached(model, prompt_len, new_tokens):
    """Greedy generate with cache == greedy decode without cache, including past context_length."""
    torch.manual_seed(4)
    ids = torch.randint(0, VOCAB, (2, prompt_len))
    expected = _greedy_uncached(model, ids, new_tokens)
    got = model.generate(ids, new_tokens, temperature=0.0)
    assert got.shape == (2, prompt_len + new_tokens)
    assert torch.equal(got, expected)


def test_generate_stops_on_eos_and_pads_finished_rows(model):
    """Force the model to emit eos: rows stop and finished rows stay eos."""
    torch.manual_seed(5)
    eos = 0
    with torch.no_grad():
        model.lm_head.weight.zero_()  # all logits 0 -> argmax is id 0 everywhere
    ids = torch.randint(0, VOCAB, (2, 3))
    out = model.generate(ids, 10, temperature=0.0, eos_id=eos)
    assert out.shape == (2, 4)  # stopped after the first generated token
    assert (out[:, -1] == eos).all()


def test_generate_restores_training_mode(model):
    model.train()
    model.generate(torch.zeros(1, 2, dtype=torch.long), 2, temperature=0.0)
    assert model.training
