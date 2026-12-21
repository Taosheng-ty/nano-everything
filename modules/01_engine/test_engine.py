"""Tests for the inference engine tutorial (modules/01_engine/README.md).

Run with:  python test_with_impl.py reference modules/01_engine/test_engine.py                    # reference engine
           python test_with_impl.py reference --engine skeleton modules/01_engine/test_engine.py  # your engine/skeleton.py
           python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py       # your modules.py as the model

The model is whatever test_with_impl.py aliases as ``nano_everything.core.modules`` (your
``nano_everything/core/modules.py`` for ``mine``); the engine is ``nano_everything.engine.impl``, aliased
to ``nano_everything/engine/reference.py`` or ``nano_everything/engine/skeleton.py`` by
``--engine``. Only the *sub-modules* of TransformerLM are used, so a modules.py without
KV-cache support works as the model.

Oracle for every section: the uncached loop — full forward over all tokens, greedy argmax.
Cached, paged, batched, chunked, preempted, speculative, fused, graphed, quantised and
sharded generation must all reproduce it (bit-exactly except FP8, which is close).
"""

from __future__ import annotations

import importlib
import math
import sys

import pytest
import torch

VOCAB, CTX, D_MODEL, LAYERS, HEADS, D_FF = 97, 64, 32, 2, 4, 64
BS = 8  # block size for tests (power of two for the Triton kernel)

CUDA = torch.cuda.is_available()


def _modules():
    return sys.modules.get("nano_everything.core.modules") or importlib.import_module("nano_everything.core.modules")


def _engine():
    mod = sys.modules.get("nano_everything.engine.impl")
    if mod is None:
        try:
            mod = importlib.import_module("nano_everything.engine.impl")
        except ModuleNotFoundError:
            pytest.skip("no engine module: run via test_with_impl.py with --engine {skeleton,reference}")
    return mod


def _make_model(device="cpu", seed=0):
    torch.manual_seed(seed)
    m = _modules().TransformerLM(VOCAB, CTX, D_MODEL, LAYERS, HEADS, D_FF)
    return m.to(device).eval()


@pytest.fixture
def model():
    return _make_model()


@pytest.fixture
def E():
    return _engine()


def _prompt(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (n,), generator=g).tolist()


@torch.no_grad()
def _greedy_uncached(model, ids: list[int], n: int, eos_id=None) -> list[int]:
    """The oracle: full forward over all tokens, argmax of the last row, n times."""
    out = []
    ids = list(ids)
    dev = next(model.parameters()).device
    for _ in range(n):
        x = torch.tensor([ids[-model.context_length:]], device=dev)
        nxt = int(model(x)[0, -1].argmax())
        out.append(nxt)
        ids.append(nxt)
        if eos_id is not None and nxt == eos_id:
            break
    return out


def _cfg(E, **kw):
    base = dict(block_size=BS, num_blocks=64, max_num_seqs=8, max_tokens_per_step=512)
    base.update(kw)
    return E.EngineConfig(**base)


# =========================================================================== #
# §1 static cache
# =========================================================================== #


def test_static_cache_cursor_rollback_and_overflow(E):
    c = E.StaticLayerKVCache(batch_size=2, num_heads=3, max_len=5, d_head=4)
    k1, v1 = torch.randn(2, 3, 2, 4), torch.randn(2, 3, 2, 4)
    k, v = c.update(k1, v1)
    assert c.seq_len == 2 and k.shape == (2, 3, 2, 4) and torch.equal(k, k1) and torch.equal(v, v1)
    assert k.data_ptr() == c.k.data_ptr(), "update must return a view, not a copy"
    k2 = torch.randn(2, 3, 2, 4)
    k, _ = c.update(k2, k2)
    assert c.seq_len == 4 and torch.equal(k[:, :, 2:], k2)
    c.rollback(1)
    assert c.seq_len == 3
    k, _ = c.update(k2[:, :, :1], k2[:, :, :1])
    assert c.seq_len == 4 and torch.equal(k[:, :, 3], k2[:, :, 0])
    with pytest.raises(ValueError):
        c.update(k1, v1)  # 4 + 2 > 5
    c.reset()
    assert c.seq_len == 0


def test_static_cache_is_drop_in_for_model_forward(E, model):
    import inspect
    if "kv_cache" not in inspect.signature(model.forward).parameters:
        pytest.skip("this modules implementation has no kv_cache argument")
    ids = torch.tensor([_prompt(12, 1)])
    full = model(ids)
    cache = E.StaticKVCache(LAYERS, 1, HEADS, CTX, D_MODEL // HEADS)
    step = torch.cat([model(ids[:, t:t + 1], kv_cache=cache) for t in range(12)], dim=1)
    torch.testing.assert_close(step, full, rtol=1e-4, atol=1e-5)
    assert cache.seq_len == 12


# =========================================================================== #
# §2 paged KV
# =========================================================================== #


def test_pool_write_gather_roundtrip(E):
    pool = E.KVPool(num_layers=2, num_blocks=4, block_size=BS, num_heads=HEADS, d_head=4)
    table = [3, 0, 2]  # logical block 0 → physical 3, etc.
    T = 2 * BS + 3
    k, v = torch.randn(T, HEADS, 4), torch.randn(T, HEADS, 4)
    slots = torch.tensor([table[p // BS] * BS + p % BS for p in range(T)])
    pool.write(1, k, v, slots)
    gk, gv = pool.gather(1, table, T)
    assert torch.equal(gk, k) and torch.equal(gv, v)
    gk, _ = pool.gather(1, table, 5)
    assert torch.equal(gk, k[:5])
    assert pool.scratch_block == 4 and pool.k.shape[1] == 5


def test_block_manager_allocate_and_free(E):
    bm = E.BlockManager(num_blocks=6, block_size=BS, enable_prefix_caching=False)
    s = E.Sequence(_prompt(2 * BS + 1, 1), E.SamplingParams())
    assert bm.can_allocate(s)
    assert bm.allocate(s) == 0
    assert len(s.block_table) == 3 and bm.num_free == 3
    assert all(bm.blocks[b].ref_count == 1 for b in s.block_table)
    # decode: next position 2*BS+1 still fits in block 2; position 3*BS needs a new block
    assert bm.blocks_needed_for(s, 1) == 0
    s.num_computed_tokens = 3 * BS - 1
    assert bm.blocks_needed_for(s, 1) == 0
    assert bm.blocks_needed_for(s, 2) == 1
    bm.append_slots(s, 2)
    assert len(s.block_table) == 4 and bm.num_free == 2
    bm.free(s)
    assert s.block_table == [] and bm.num_free == 6
    big = E.Sequence(_prompt(7 * BS, 2), E.SamplingParams())
    assert not bm.can_allocate(big)


def test_block_manager_trim_releases_uncovered_blocks(E):
    """``trim`` is the block-table half of speculative rollback (§7): after ``token_ids`` is cut
    back, every trailing block past ``blocks_needed(num_tokens)`` goes back to the free queue."""
    bm = E.BlockManager(num_blocks=6, block_size=BS, enable_prefix_caching=False)
    s = E.Sequence(_prompt(BS + 1, 1), E.SamplingParams())
    bm.allocate(s)                                  # 2 blocks for BS + 1 tokens
    s.num_computed_tokens = BS + 1
    s.token_ids.extend([0] * (2 * BS))              # 2 * BS unverified drafts appended by the scheduler
    bm.append_slots(s, 2 * BS)                      # positions up to 3 * BS → 4 blocks
    grown = list(s.block_table)
    assert len(grown) == 4 and bm.num_free == 2
    bm.trim(s)                                      # table exactly covers num_tokens: nothing to drop
    assert s.block_table == grown and bm.num_free == 2
    del s.token_ids[BS + 2:]                        # rollback: one draft accepted, num_tokens = BS + 2
    bm.trim(s)
    assert s.block_table == grown[:2], "blocks past blocks_needed(num_tokens) are dropped, nothing else"
    assert bm.num_free == 4 and all(bm.blocks[b].ref_count == 0 for b in grown[2:])
    assert list(bm.free_queue)[-2:] == [grown[3], grown[2]], "released tail first, like free()"
    bm.trim(s)                                      # idempotent
    assert s.block_table == grown[:2] and bm.num_free == 4


@pytest.mark.parametrize("prompt_len,new", [(3, 5), (BS, 3), (2 * BS - 1, 2 * BS + 2), (CTX - 10, 9)])
def test_single_request_matches_uncached(E, model, prompt_len, new):
    p = _prompt(prompt_len, 7)
    eng = E.LLMEngine(model, _cfg(E, enable_prefix_caching=False))
    got = eng.generate([p], E.SamplingParams(max_new_tokens=new))[0]
    assert got == _greedy_uncached(model, p, new)


def test_batch_of_mixed_lengths_matches_uncached(E, model):
    prompts = [_prompt(n, 100 + n) for n in (2, 9, BS, 17, 30)]
    eng = E.LLMEngine(model, _cfg(E, enable_prefix_caching=False))
    got = eng.generate(prompts, E.SamplingParams(max_new_tokens=12))
    for p, g in zip(prompts, got):
        assert g == _greedy_uncached(model, p, 12)
    assert eng.bm.num_free == 64, "all blocks must be returned when requests finish"


def test_eos_and_max_model_len_stop(E, model):
    p = _prompt(5, 3)
    ref = _greedy_uncached(model, p, 40)
    eos = ref[6]
    eng = E.LLMEngine(model, _cfg(E))
    got = eng.generate([p], E.SamplingParams(max_new_tokens=40, eos_id=eos))[0]
    assert got == ref[:ref.index(eos) + 1]
    assert eng.get_request(0 if not eng._requests else list(eng._requests)[0]).finish_reason == "eos"
    long_p = _prompt(CTX - 3, 4)
    got = eng.generate([long_p], E.SamplingParams(max_new_tokens=40))[0]
    assert len(got) == 3  # positions CTX-3, CTX-2, CTX-1 then the RoPE table is exhausted
    with pytest.raises(ValueError):
        eng.add_request(_prompt(CTX, 5))


def test_sampling_with_seed_is_reproducible_and_matches_reference_sampler(E, model):
    p = _prompt(6, 11)
    params = E.SamplingParams(temperature=0.8, top_p=0.9, max_new_tokens=8)
    a = E.LLMEngine(model, _cfg(E, seed=123)).generate([p], params)[0]
    b = E.LLMEngine(model, _cfg(E, seed=123)).generate([p], params)[0]
    assert a == b and len(a) == 8
    # the top-p filter must zero everything outside the nucleus
    logits = torch.tensor([10.0, 9.0, -50.0, -50.0])
    for _ in range(20):
        assert E.Scheduler.sample(logits, E.SamplingParams(temperature=1.0, top_p=0.5)) == 0


def test_target_probs_nucleus_is_inclusive_and_applied_after_temperature(E):
    """The sampling distribution, pinned exactly: temperature first, then top-p where the token
    that crosses the threshold is KEPT, then renormalise. ``target_probs`` must accept a batch
    of rows (§14 verifies k + 1 positions at once)."""
    logp = torch.tensor([0.5, 0.3, 0.2]).log()
    got = E.Scheduler.target_probs(logp, E.SamplingParams(temperature=1.0, top_p=0.6))
    torch.testing.assert_close(got, torch.tensor([0.625, 0.375, 0.0]))     # 0.5 crosses 0.6 → keep {0.5, 0.3}, / 0.8
    got = E.Scheduler.target_probs(logp, E.SamplingParams(temperature=0.5, top_p=0.6))
    torch.testing.assert_close(got, torch.tensor([1.0, 0.0, 0.0]))         # sharpened first: 0.658 alone crosses 0.6
    got = E.Scheduler.target_probs(logp, E.SamplingParams(temperature=1.0, top_p=1.0))
    torch.testing.assert_close(got, torch.tensor([0.5, 0.3, 0.2]))
    rows = E.Scheduler.target_probs(torch.stack([logp, logp.flip(0)]), E.SamplingParams(temperature=1.0, top_p=0.6))
    torch.testing.assert_close(rows, torch.tensor([[0.625, 0.375, 0.0], [0.0, 0.375, 0.625]]))


# =========================================================================== #
# §3 model runner (no scheduler yet)
# =========================================================================== #


def _manual_prefill_batch(E, bm, ids):
    s = E.Sequence(ids, E.SamplingParams())
    bm.allocate(s)
    return s, E.ScheduledBatch([s], [len(ids) - s.num_computed_tokens])


def test_runner_prefill_logits_match_full_forward(E, model):
    ids = _prompt(2 * BS + 3, 301)
    eng = E.LLMEngine(model, _cfg(E, enable_prefix_caching=False))
    s, batch = _manual_prefill_batch(E, eng.bm, ids)
    inp = eng.runner.build_inputs(batch)
    assert inp["tokens"].tolist() == ids
    assert inp["positions"].tolist() == list(range(len(ids)))
    expect_slots = [s.block_table[p // BS] * BS + p % BS for p in range(len(ids))]
    assert inp["slot_mapping"].tolist() == expect_slots
    logits = eng.runner.run(batch)
    assert len(logits) == 1 and logits[0].shape == (len(ids), VOCAB)
    torch.testing.assert_close(logits[0], model(torch.tensor([ids]))[0], rtol=1e-4, atol=1e-5)


def test_runner_decode_step_matches_full_forward(E, model):
    ids = _prompt(BS + 1, 302)
    eng = E.LLMEngine(model, _cfg(E, enable_prefix_caching=False))
    s, batch = _manual_prefill_batch(E, eng.bm, ids[:-1])
    eng.runner.run(batch)
    s.num_computed_tokens = len(ids) - 1
    s.token_ids.append(ids[-1])
    eng.bm.append_slots(s, 1)
    dec = E.ScheduledBatch([s], [1])
    got = eng.runner.run(dec)[0]
    torch.testing.assert_close(got[0], model(torch.tensor([ids]))[0, -1], rtol=1e-4, atol=1e-5)


def test_runner_mixed_batch_matches_full_forward(E, model):
    """Two sequences in one flat batch: one mid-prefill chunk, one single decode token."""
    a, b = _prompt(11, 303), _prompt(2 * BS, 304)
    eng = E.LLMEngine(model, _cfg(E, enable_prefix_caching=False))
    sa, ba = _manual_prefill_batch(E, eng.bm, a[:4])
    eng.runner.run(ba)
    sa.num_computed_tokens = 4
    sa.token_ids = list(a)                       # the rest of the prompt arrives
    eng.bm.append_slots(sa, len(a) - 4)
    sb, bb = _manual_prefill_batch(E, eng.bm, b[:-1])
    eng.runner.run(bb)
    sb.num_computed_tokens = len(b) - 1
    sb.token_ids.append(b[-1])                   # the newly sampled token, not yet fed
    eng.bm.append_slots(sb, 1)
    batch = E.ScheduledBatch([sb, sa], [1, len(a) - 4])
    lb, la = eng.runner.run(batch)
    torch.testing.assert_close(lb[0], model(torch.tensor([b]))[0, -1], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(la, model(torch.tensor([a]))[0, 4:], rtol=1e-4, atol=1e-5)


# =========================================================================== #
# §6 prefix caching
# =========================================================================== #


def test_shared_prefix_hits_full_blocks_only(E, model):
    shared = _prompt(2 * BS + 5, 21)  # 2 full blocks + 5 tokens
    a = shared + _prompt(3, 22)
    b = shared + _prompt(3, 23)
    eng = E.LLMEngine(model, _cfg(E))
    out_a = eng.generate([a], E.SamplingParams(max_new_tokens=4))[0]
    out_b = eng.generate([b], E.SamplingParams(max_new_tokens=4))[0]
    sb = eng.get_request(1)
    assert sb.num_cached_tokens == 2 * BS, "only FULL blocks of the shared prefix are reusable"
    assert out_b == _greedy_uncached(model, b, 4)
    assert out_a == _greedy_uncached(model, a, 4)


def test_identical_prompt_recomputes_at_least_one_token(E, model):
    p = _prompt(3 * BS, 31)  # exactly 3 full blocks
    eng = E.LLMEngine(model, _cfg(E))
    o1 = eng.generate([p], E.SamplingParams(max_new_tokens=2))[0]
    o2 = eng.generate([p], E.SamplingParams(max_new_tokens=2))[0]
    s2 = eng.get_request(1)
    assert s2.num_cached_tokens == 2 * BS  # last block dropped so the final token's logits exist
    assert o1 == o2 == _greedy_uncached(model, p, 2)


def test_decode_outputs_become_cacheable(E, model):
    """Turn 2 of a chat replays prompt + answer: the answer's blocks hit too."""
    p = _prompt(BS, 41)
    eng = E.LLMEngine(model, _cfg(E))
    ans = eng.generate([p], E.SamplingParams(max_new_tokens=2 * BS + 2))[0]
    turn2 = p + ans + _prompt(2, 42)
    out = eng.generate([turn2], E.SamplingParams(max_new_tokens=3))[0]
    assert eng.get_request(1).num_cached_tokens == 3 * BS
    assert out == _greedy_uncached(model, turn2, 3)


def test_chained_hash_distinguishes_same_block_after_different_prefixes(E):
    blk = list(range(BS))
    h1 = E.compute_block_hash(E.compute_block_hash(None, [1] * BS), blk)
    h2 = E.compute_block_hash(E.compute_block_hash(None, [2] * BS), blk)
    assert h1 != h2
    assert E.compute_block_hash(None, blk) == E.compute_block_hash(None, list(blk))
    assert E.compute_block_hash(None, blk, salt=1) != E.compute_block_hash(None, blk, salt=2)


def test_same_block_after_different_prefix_does_not_hit(E, model):
    """Chained hashing: a full block X cached after prefix A must not serve X after prefix B.

    Because ``allocate`` stops at the first miss, the B + X request alone cannot tell chained
    from per-block hashing (block B misses either way). The tell is the THIRD request: after
    B + X has been cached too, A + X + Y must come back with A's copy of X. A per-block hash
    maps both copies to one key, so the later (B's) copy overwrites it and is wrongly reused."""
    A, B, X, Y = _prompt(BS, 55), _prompt(BS, 56), _prompt(BS, 57), _prompt(3, 58)
    bm = E.BlockManager(num_blocks=8, block_size=BS)
    sa = E.Sequence(A + X, E.SamplingParams())
    bm.allocate(sa)
    sa.num_computed_tokens = 2 * BS
    bm.cache_full_blocks(sa)
    a_blocks = list(sa.block_table)
    bm.free(sa)
    sb = E.Sequence(B + X, E.SamplingParams())
    assert bm.allocate(sb) == 0 and sb.num_cached_tokens == 0, "X after B is not X after A"
    sb.num_computed_tokens = 2 * BS
    bm.cache_full_blocks(sb)
    b_blocks = list(sb.block_table)
    bm.free(sb)
    assert b_blocks[1] != a_blocks[1] and len(bm.cached) == 4, "two X blocks, two chained hashes"
    sc = E.Sequence(A + X + Y, E.SamplingParams())
    assert bm.allocate(sc) == 2 * BS
    assert sc.block_table[:2] == a_blocks, "X after prefix A must be A's copy of X, not B's"
    # the same story through the engine, graded by exactness
    eng = E.LLMEngine(model, _cfg(E))
    eng.generate([A + X], E.SamplingParams(max_new_tokens=1))
    eng.generate([B + X], E.SamplingParams(max_new_tokens=1))
    assert eng.get_request(1).num_cached_tokens == 0
    out = eng.generate([A + X + Y], E.SamplingParams(max_new_tokens=4))[0]
    assert eng.get_request(2).num_cached_tokens == 2 * BS
    assert out == _greedy_uncached(model, A + X + Y, 4)


def test_lru_eviction_order_and_refcount_protection(E):
    bm = E.BlockManager(num_blocks=4, block_size=BS)
    sa = E.Sequence(_prompt(2 * BS, 51), E.SamplingParams())
    sb = E.Sequence(_prompt(2 * BS, 52), E.SamplingParams())
    bm.allocate(sa)
    sa.num_computed_tokens = 2 * BS
    bm.cache_full_blocks(sa)
    bm.allocate(sb)
    sb.num_computed_tokens = 2 * BS
    bm.cache_full_blocks(sb)
    assert bm.num_free == 0 and len(bm.cached) == 4
    a_blocks, b_blocks = list(sa.block_table), list(sb.block_table)
    bm.free(sa)                         # A's blocks are idle but still cached
    assert bm.num_free == 2 and len(bm.cached) == 4
    # Replaying A's prompt hits A's idle blocks (minus the last one, recomputed for its logits).
    # The fresh block for that last one is the LRU free block: A's own tail block.
    sa2 = E.Sequence(list(sa.token_ids), E.SamplingParams())
    assert bm.allocate(sa2) == BS and sa2.block_table == a_blocks
    assert bm.num_free == 0 and bm.num_evictions == 1 and len(bm.cached) == 3
    sa2.num_computed_tokens = 2 * BS
    bm.cache_full_blocks(sa2)
    assert len(bm.cached) == 4           # tail block re-registered under the same chained hash
    # Free B then A2: LRU order is now [b1, b0, a1, a0] → B's tail block is evicted first.
    bm.free(sb)
    bm.free(sa2)
    sc = E.Sequence(_prompt(BS, 53), E.SamplingParams())
    bm.allocate(sc)
    assert sc.block_table[0] == b_blocks[1], "tail block of the least-recently-freed sequence goes first"
    assert bm.num_evictions == 2 and len(bm.cached) == 3
    # Blocks held by running sequences are never evicted: exhaust the pool, then fail loudly.
    sd = E.Sequence(_prompt(3 * BS, 54), E.SamplingParams())
    bm.allocate(sd)
    assert bm.num_free == 0 and all(bm.blocks[b].ref_count == 1 for b in sc.block_table + sd.block_table)
    with pytest.raises(RuntimeError):
        bm._alloc_block()


def test_prefix_caching_disabled_never_hits(E, model):
    p = _prompt(2 * BS, 61)
    eng = E.LLMEngine(model, _cfg(E, enable_prefix_caching=False))
    eng.generate([p, p], E.SamplingParams(max_new_tokens=1))
    assert all(s.num_cached_tokens == 0 for s in eng._requests.values())


# =========================================================================== #
# §4 scheduler: continuous batching
# =========================================================================== #


def test_requests_join_mid_stream(E, model):
    pa, pb, pc = _prompt(5, 71), _prompt(13, 72), _prompt(2, 73)
    eng = E.LLMEngine(model, _cfg(E))
    ia = eng.add_request(pa, E.SamplingParams(max_new_tokens=10))
    for _ in range(3):
        eng.step()
    ib = eng.add_request(pb, E.SamplingParams(max_new_tokens=6))
    eng.step()
    ic = eng.add_request(pc, E.SamplingParams(max_new_tokens=12))
    while eng.has_unfinished():
        eng.step()
    assert eng.get_request(ia).output_ids == _greedy_uncached(model, pa, 10)
    assert eng.get_request(ib).output_ids == _greedy_uncached(model, pb, 6)
    assert eng.get_request(ic).output_ids == _greedy_uncached(model, pc, 12)


def test_max_num_seqs_and_fifo_admission(E, model):
    eng = E.LLMEngine(model, _cfg(E, max_num_seqs=2))
    prompts = [_prompt(4, 80 + i) for i in range(5)]
    for p in prompts:
        eng.add_request(p, E.SamplingParams(max_new_tokens=3))
    b = eng.scheduler.schedule()
    assert [s.seq_id for s in b.seqs] == [0, 1] and len(eng.scheduler.waiting) == 3
    eng.scheduler.postprocess(b, eng.runner.run(b))
    while eng.has_unfinished():
        eng.step()
    for i, p in enumerate(prompts):
        assert eng.get_request(i).output_ids == _greedy_uncached(model, p, 3)


def test_scheduler_never_exceeds_token_budget(E, model):
    eng = E.LLMEngine(model, _cfg(E, max_tokens_per_step=10, max_num_seqs=8))
    for i in range(6):
        eng.add_request(_prompt(7, 90 + i), E.SamplingParams(max_new_tokens=4))
    while eng.has_unfinished():
        b = eng.scheduler.schedule()
        assert b.total_tokens <= 10
        eng.scheduler.postprocess(b, eng.runner.run(b))


# =========================================================================== #
# §4b chunked prefill (falls out of the token budget)
# =========================================================================== #


def test_chunked_prefill_matches_uncached(E, model):
    p = _prompt(37, 101)
    eng = E.LLMEngine(model, _cfg(E, max_tokens_per_step=5))
    sid = eng.add_request(p, E.SamplingParams(max_new_tokens=4))
    s = eng.get_request(sid)
    for step in range(7):  # 7 chunks of 5 → 35 tokens computed, still no output token
        eng.step()
        assert s.num_computed_tokens == 5 * (step + 1) and s.output_ids == []
    eng.step()  # 8th chunk (2 tokens) completes the prompt → first token sampled this step
    assert s.num_computed_tokens == len(p) and len(s.output_ids) == 1
    while eng.has_unfinished():
        eng.step()
    assert eng.get_request(sid).output_ids == _greedy_uncached(model, p, 4)


def test_chunked_prefill_coexists_with_decode(E, model):
    short, long_ = _prompt(3, 111), _prompt(30, 112)
    eng = E.LLMEngine(model, _cfg(E, max_tokens_per_step=8))
    i1 = eng.add_request(short, E.SamplingParams(max_new_tokens=10))
    eng.step()
    i2 = eng.add_request(long_, E.SamplingParams(max_new_tokens=3))
    saw_mixed = False
    while eng.has_unfinished():
        b = eng.scheduler.schedule()
        if len(b.seqs) == 2 and b.num_scheduled[0] == 1 and b.num_scheduled[1] > 1:
            saw_mixed = True
        eng.scheduler.postprocess(b, eng.runner.run(b))
    assert saw_mixed, "a decode step and a prefill chunk should share a batch"
    assert eng.get_request(i1).output_ids == _greedy_uncached(model, short, 10)
    assert eng.get_request(i2).output_ids == _greedy_uncached(model, long_, 3)


# =========================================================================== #
# §5 preemption
# =========================================================================== #


def test_preemption_under_memory_pressure_is_exact(E, model):
    prompts = [_prompt(BS + 2, 120 + i) for i in range(4)]
    # 4 seqs * (2 blocks prompt + ~2 blocks of decode) > 7 blocks → someone gets preempted
    eng = E.LLMEngine(model, _cfg(E, num_blocks=7, max_num_seqs=4, enable_prefix_caching=False))
    got = eng.generate(prompts, E.SamplingParams(max_new_tokens=2 * BS))
    assert eng.stats.num_preemptions > 0
    for p, g in zip(prompts, got):
        assert g == _greedy_uncached(model, p, 2 * BS)
    assert eng.bm.num_free == 7


def test_preemption_victim_is_lowest_priority_and_recomputes(E, model):
    eng = E.LLMEngine(model, _cfg(E, num_blocks=4, max_num_seqs=2, enable_prefix_caching=False))
    a = eng.add_request(_prompt(BS - 1, 131), E.SamplingParams(max_new_tokens=3 * BS))
    b = eng.add_request(_prompt(BS - 1, 132), E.SamplingParams(max_new_tokens=3 * BS))
    victim = None
    while eng.has_unfinished():
        eng.step()
        if eng.scheduler.num_preemptions and victim is None:
            victim = b if eng.get_request(b).num_preemptions else a
    assert victim == b, "the most recently admitted sequence is preempted first"
    assert eng.get_request(b).num_preemptions >= 1
    assert eng.get_request(a).output_ids == _greedy_uncached(model, eng.get_request(a).token_ids[:BS - 1], 3 * BS)
    assert eng.get_request(b).output_ids == _greedy_uncached(model, eng.get_request(b).token_ids[:BS - 1], 3 * BS)


def test_preemption_puts_victim_at_front_of_waiting(E, model):
    """``_preempt`` bookkeeping, pinned: the victim leaves ``running``, its blocks are freed, its
    counters reset, and it goes to the FRONT of ``waiting`` (ahead of requests that never ran)."""
    eng = E.LLMEngine(model, _cfg(E, num_blocks=6, max_num_seqs=2, enable_prefix_caching=False))
    pa, pb, pc = (_prompt(BS - 1, 133 + i) for i in range(3))
    a = eng.add_request(pa, E.SamplingParams(max_new_tokens=BS))
    b = eng.add_request(pb, E.SamplingParams(max_new_tokens=BS))
    c = eng.add_request(pc, E.SamplingParams(max_new_tokens=BS))
    eng.step()  # a and b admitted (max_num_seqs=2), c waits
    sa, sb, sc = (eng.get_request(i) for i in (a, b, c))
    assert eng.scheduler.running == [sa, sb] and list(eng.scheduler.waiting) == [sc]
    eng.scheduler._preempt(sb)
    assert list(eng.scheduler.waiting) == [sb, sc], "the victim is readmitted before older waiters"
    assert sb not in eng.scheduler.running and sb.status == E.SeqStatus.WAITING
    assert sb.block_table == [] and sb.num_computed_tokens == 0 and sb.num_cached_tokens == 0
    assert sb.num_preemptions == 1 and eng.scheduler.num_preemptions == 1
    assert len(sb.output_ids) == 1, "generated tokens stay in token_ids; they are recomputed as prompt"
    while eng.has_unfinished():
        eng.step()
    for s, p in ((sa, pa), (sb, pb), (sc, pc)):
        assert s.output_ids == _greedy_uncached(model, p, BS)
    assert eng.bm.num_free == 6


# =========================================================================== #
# §7 speculative decoding
# =========================================================================== #


def test_ngram_proposer():
    E_ = _engine()
    prop = E_.NgramProposer(n=2, k=3)
    assert prop.propose([1, 2, 3, 4, 1, 2]) == [3, 4, 1]
    assert prop.propose([1, 2, 3, 4, 5, 6]) == []
    assert prop.propose([7, 8, 9, 7, 8, 9, 7, 8]) == [9, 7, 8]  # most recent match wins
    assert prop.propose([1, 2]) == []


def test_speculative_greedy_is_exact_and_accepts_drafts(E, model):
    # A periodic prompt makes the tiny model loop too, so n-gram drafts get accepted.
    unit = _prompt(4, 141)
    p = unit * 6
    ref = _greedy_uncached(model, p, 24)
    eng = E.LLMEngine(model, _cfg(E, ngram_speculative=4, ngram_n=2))
    got = eng.generate([p], E.SamplingParams(max_new_tokens=24))[0]
    assert got == ref
    s = eng.get_request(0)
    assert s.num_accepted_drafts > 0, "expected at least one accepted draft on a periodic sequence"
    assert eng.stats.num_steps < 24, "accepted drafts must reduce the number of steps"
    assert eng.bm.num_free == 64


def test_speculative_rollback_frees_blocks(E, model):
    # Non-periodic prompt but force proposals: drafts are mostly wrong → rollback path.
    p = [3, 5, 3, 5, 3, 5, 3, 5, 9, 11, 3, 5]
    eng = E.LLMEngine(model, _cfg(E, ngram_speculative=4, ngram_n=1, num_blocks=16))
    got = eng.generate([p], E.SamplingParams(max_new_tokens=20))[0]
    assert got == _greedy_uncached(model, p, 20)
    assert eng.bm.num_free == 16


def test_speculative_respects_max_new_tokens_and_eos(E, model):
    unit = _prompt(4, 141)
    p = unit * 6
    ref = _greedy_uncached(model, p, 40)
    eng = E.LLMEngine(model, _cfg(E, ngram_speculative=4, ngram_n=2))
    got = eng.generate([p], E.SamplingParams(max_new_tokens=7))[0]
    assert got == ref[:7]
    eos = ref[9]  # an id that appears inside the periodic output → drafts will propose it
    got = eng.generate([p], E.SamplingParams(max_new_tokens=40, eos_id=eos))[0]
    assert got == ref[:ref.index(eos) + 1]
    assert eng.bm.num_free == 64


@pytest.mark.parametrize("budget,k,fits", [(2, 4, False), (3, 2, True)])
def test_speculative_draft_budget_rule(E, model, budget, k, fits):
    """A speculating sequence asks for 1 + len(drafts) tokens of the step budget. When they do not
    fit, the drafts are dropped and it decodes one token; drafts are never scheduled partially.
    Output stays identical to the uncached loop either way.

    The prompt makes the tiny model loop with period 3, so the n-gram proposer offers 3 tokens
    (k = 4) or 2 tokens (k = 2) every decode step: 1 + 3 never fits a budget of 2, 1 + 2 always
    fits a budget of 3."""
    unit = _prompt(4, 142)
    p = unit * 6
    ref = _greedy_uncached(model, p, 24)
    eng = E.LLMEngine(model, _cfg(E, ngram_speculative=k, ngram_n=2, max_tokens_per_step=budget))
    s = eng.get_request(eng.add_request(p, E.SamplingParams(max_new_tokens=24)))
    proposed: list[int] = []
    orig = eng.scheduler.proposer.propose_with_probs

    def spy(ids, params, g):
        toks, probs = orig(ids, params, g)
        proposed.append(len(toks))
        return toks, probs

    eng.scheduler.proposer.propose_with_probs = spy
    dropped = 0
    while eng.has_unfinished():
        before = len(proposed)
        b = eng.scheduler.schedule()
        assert b.total_tokens <= budget
        n = b.num_scheduled[0]
        if s.num_draft_tokens:
            assert n == 1 + s.num_draft_tokens, "drafts are all-or-nothing"
        elif len(proposed) > before and proposed[-1] > 0:
            dropped += 1  # a proposal was made but 1 + drafts > budget: plain one-token decode instead
        eng.scheduler.postprocess(b, eng.runner.run(b))
    assert s.output_ids == ref
    assert proposed and max(proposed) > 0, "the proposer must have had something to offer"
    assert (s.num_accepted_drafts > 0) == fits
    assert (dropped > 0) == (not fits), "proposals are dropped exactly when 1 + drafts exceeds the budget"
    assert eng.bm.num_free == 64


# =========================================================================== #
# §8 radix tree
# =========================================================================== #


def test_radix_insert_match_split(E):
    rc = E.RadixCache()
    assert rc.insert([1, 2, 3, 4], [10, 11, 12, 13]) == 0
    slots, node = rc.match_prefix([1, 2, 3, 4, 5])
    assert slots == [10, 11, 12, 13]
    slots, _ = rc.match_prefix([1, 2, 9])
    assert slots == [10, 11]  # split inside the node
    assert rc.insert([1, 2, 7, 8], [20, 21, 22, 23]) == 2  # first two already present
    assert rc.total_size == 6
    assert rc.match_prefix([1, 2, 7, 8])[0] == [10, 11, 22, 23]
    assert rc.match_prefix([1, 2, 3])[0] == [10, 11, 12]
    assert rc.match_prefix([5])[0] == []


def test_radix_evicts_lru_leaves_only_and_respects_locks(E):
    rc = E.RadixCache()
    rc.insert([1, 2, 3, 4], [0, 1, 2, 3])
    rc.insert([1, 2, 7, 8], [4, 5, 6, 7])
    rc.insert([9], [8])
    _, locked = rc.match_prefix([1, 2, 3, 4])  # touch → most recent, and lock it
    rc.inc_lock(locked)
    # slots 4,5 duplicated the cached [1,2] prefix and were NOT stored (caller frees them)
    assert rc.total_size == 7 and rc.evictable_size == 3  # [7,8] leaf and [9]
    freed = []
    n = rc.evict(100, freed.extend)
    assert n == 3 and sorted(freed) == [6, 7, 8]
    assert rc.total_size == 4
    assert rc.match_prefix([1, 2, 3, 4])[0] == [0, 1, 2, 3]
    rc.dec_lock(locked)
    rc.evict(100, freed.extend)
    assert rc.total_size == 0 and sorted(freed) == [0, 1, 2, 3, 6, 7, 8]


# =========================================================================== #
# §9 Triton kernel
# =========================================================================== #


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_decode_kernel_matches_naive(E):
    if not E.HAS_TRITON:
        pytest.skip("triton missing")
    dev = "cuda"
    pool = E.KVPool(1, num_blocks=32, block_size=BS, num_heads=HEADS, d_head=16, device=dev)
    N = 5
    ctx = [1, BS, BS + 3, 3 * BS - 1, 4 * BS]
    tables = [[(i * 7 + j) % 32 for j in range(4)] for i in range(N)]
    q = torch.randn(N, HEADS, 16, device=dev)
    ref = []
    for i in range(N):
        T = ctx[i]
        k, v = torch.randn(T, HEADS, 16, device=dev), torch.randn(T, HEADS, 16, device=dev)
        slots = torch.tensor([tables[i][p // BS] * BS + p % BS for p in range(T)], device=dev)
        pool.write(0, k, v, slots)
        s = torch.einsum("hd,khd->hk", q[i], k) / 4.0
        ref.append(torch.einsum("hk,khd->hd", s.softmax(-1), v))
    bt = torch.tensor(tables, dtype=torch.int32, device=dev)
    cl = torch.tensor(ctx, dtype=torch.int32, device=dev)
    out = E.paged_decode_attention(q, pool.k[0], pool.v[0], bt, cl)
    torch.testing.assert_close(out, torch.stack(ref), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_engine_triton_backend_matches_uncached(E):
    if not E.HAS_TRITON:
        pytest.skip("triton missing")
    model = _make_model("cuda")
    prompts = [_prompt(n, 150 + n) for n in (3, BS, 19)]
    eng = E.LLMEngine(model, _cfg(E, attn_backend="triton"))
    got = eng.generate(prompts, E.SamplingParams(max_new_tokens=2 * BS))
    for p, g in zip(prompts, got):
        assert g == _greedy_uncached(model, p, 2 * BS)


# =========================================================================== #
# §10 CUDA graphs
# =========================================================================== #


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_cuda_graph_decode_matches_eager(E):
    if not E.HAS_TRITON:
        pytest.skip("triton missing")
    model = _make_model("cuda")
    prompts = [_prompt(n, 160 + n) for n in (2, 5, 11)]  # 3 seqs → padded to the size-4 graph
    eng = E.LLMEngine(model, _cfg(E, attn_backend="triton", use_cuda_graphs=True,
                                  cuda_graph_batch_sizes=(1, 2, 4)))
    assert set(eng.runner.graphs) == {1, 2, 4}
    got = eng.generate(prompts, E.SamplingParams(max_new_tokens=2 * BS))
    for p, g in zip(prompts, got):
        assert g == _greedy_uncached(model, p, 2 * BS)
    # more sequences than any captured graph → eager fallback, still exact
    many = [_prompt(4, 170 + i) for i in range(6)]
    got = eng.generate(many, E.SamplingParams(max_new_tokens=5))
    for p, g in zip(many, got):
        assert g == _greedy_uncached(model, p, 5)


# =========================================================================== #
# §11 FP8 KV
# =========================================================================== #


@pytest.mark.skipif(not CUDA, reason="float8 indexing needs CUDA")
def test_fp8_pool_roundtrip_and_memory(E):
    pool = E.KVPool(1, num_blocks=2, block_size=BS, num_heads=2, d_head=8, device="cuda",
                    kv_dtype=torch.float8_e4m3fn)
    k = torch.randn(BS, 2, 8, device="cuda") * 3
    slots = torch.arange(BS, device="cuda")
    pool.write(0, k, k, slots)
    gk, _ = pool.gather(0, [0], BS)
    assert gk.dtype == torch.float32
    rel = ((gk - k).abs() / k.abs().clamp_min(1e-3)).mean()
    assert rel < 0.08, f"per-token fp8 should be within a few percent, got {rel:.3f}"
    fp32 = E.KVPool(1, num_blocks=2, block_size=BS, num_heads=2, d_head=8, device="cuda")
    assert pool.k.element_size() == 1 and fp32.k.element_size() == 4
    assert pool.bytes_per_token() < fp32.bytes_per_token()


@pytest.mark.skipif(not CUDA, reason="float8 indexing needs CUDA")
def test_fp8_engine_is_close_to_fp32(E):
    model = _make_model("cuda")
    p = _prompt(12, 181)
    eng32 = E.LLMEngine(model, _cfg(E))
    eng8 = E.LLMEngine(model, _cfg(E, kv_dtype=torch.float8_e4m3fn))
    eng32.add_request(p, E.SamplingParams(max_new_tokens=1))
    eng8.add_request(p, E.SamplingParams(max_new_tokens=1))
    b32, b8 = eng32.scheduler.schedule(), eng8.scheduler.schedule()
    l32, l8 = eng32.runner.run(b32)[0][-1], eng8.runner.run(b8)[0][-1]
    assert torch.allclose(l32, l8, rtol=0.05, atol=0.05 * l32.abs().max())
    assert (l32.softmax(-1) - l8.softmax(-1)).abs().sum() < 0.1  # total-variation distance


# =========================================================================== #
# §12 tensor parallel
# =========================================================================== #


def _tp_worker(rank, world, module_name, modules_name, tmpfile, prompts, new, result_q):
    import torch.distributed as dist
    sys.modules["nano_everything.core.modules"] = importlib.import_module(modules_name)
    E_ = importlib.import_module(module_name)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{tmpfile}", rank=rank, world_size=world)
    full = _make_model(f"cuda:{rank}")
    shard = E_.shard_model_for_tp(full, rank, world)
    cfg = E_.EngineConfig(block_size=BS, num_blocks=64, tp_group=dist.group.WORLD)
    eng = E_.LLMEngine(shard, cfg)
    got = eng.generate(prompts, E_.SamplingParams(max_new_tokens=new))
    if rank == 0:
        ref = [_greedy_uncached(full, p, new) for p in prompts]
        result_q.put((got, ref, [s.attn.num_heads for s in shard.layers], shard.layers[0].ffn.w1.weight.shape[0]))
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_tensor_parallel_matches_single_gpu(E, tmp_path):
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    prompts = [_prompt(n, 190 + n) for n in (3, 10, 17)]
    modules_name = _modules().__name__
    procs = [ctx.Process(target=_tp_worker, args=(r, 2, E.__name__, modules_name, str(tmp_path / "init"), prompts, 6, q))
             for r in range(2)]
    for p in procs:
        p.start()
    import queue as _queue
    import time as _time
    deadline = _time.time() + 300
    while True:
        try:
            got, ref, heads, dff = q.get(timeout=1)
            break
        except _queue.Empty:
            dead = [p for p in procs if p.exitcode not in (None, 0)]
            if dead:
                pytest.fail(f"TP worker exited with code {dead[0].exitcode} (see stderr above)")
            if _time.time() > deadline:
                pytest.fail("TP workers timed out")
    for p in procs:
        p.join(timeout=60)
    assert heads == [HEADS // 2] * LAYERS and dff == D_FF // 2
    assert got == ref


# =========================================================================== #
# §13 Triton prefill kernel (FlashAttention over paged KV)
# =========================================================================== #


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_triton_prefill_kernel_matches_naive(E):
    if not E.HAS_TRITON:
        pytest.skip("triton missing")
    dev = "cuda"
    D = 16
    pool = E.KVPool(1, num_blocks=64, block_size=BS, num_heads=HEADS, d_head=D, device=dev)
    # (past, new): fresh prefill, chunk continuing mid-block, chunk starting on a boundary,
    # a 1-token "decode" row inside a prefill batch, and a tile-boundary-crossing chunk.
    cases = [(0, 5), (3, BS + 2), (BS, 7), (2 * BS + 1, 1), (4, 2 * 16 + 3)]
    q_parts, ref, tables, ctxs, pasts = [], [], [], [], []
    for i, (past, new) in enumerate(cases):
        ctx = past + new
        tbl = [(i * 11 + j) % 64 for j in range(math.ceil(ctx / BS))]
        k, v = torch.randn(ctx, HEADS, D, device=dev), torch.randn(ctx, HEADS, D, device=dev)
        slots = torch.tensor([tbl[p // BS] * BS + p % BS for p in range(ctx)], device=dev)
        pool.write(0, k, v, slots)
        q = torch.randn(new, HEADS, D, device=dev)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(D)
        mask = torch.ones(new, ctx, dtype=torch.bool, device=dev).tril_(diagonal=past)
        s = s.masked_fill(~mask, float("-inf"))
        ref.append(torch.einsum("hqk,khd->qhd", s.softmax(-1), v))
        q_parts.append(q)
        tables.append(tbl)
        ctxs.append(ctx)
        pasts.append(past)
    max_blocks = max(len(t) for t in tables)
    bt = torch.tensor([t + [0] * (max_blocks - len(t)) for t in tables], dtype=torch.int32, device=dev)
    q_all = torch.cat(q_parts)
    qs = torch.tensor([0] + list(torch.cumsum(torch.tensor([c[1] for c in cases]), 0)), dtype=torch.int32, device=dev)
    out = E.paged_prefill_attention(q_all, pool.k[0], pool.v[0], bt,
                                    torch.tensor(ctxs, dtype=torch.int32, device=dev),
                                    torch.tensor(pasts, dtype=torch.int32, device=dev),
                                    qs, max_query_len=max(c[1] for c in cases))
    torch.testing.assert_close(out, torch.cat(ref), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_engine_triton_prefill_with_chunking_matches_uncached(E):
    if not E.HAS_TRITON:
        pytest.skip("triton missing")
    model = _make_model("cuda")
    prompts = [_prompt(n, 200 + n) for n in (3, 21, 40, BS)]
    eng = E.LLMEngine(model, _cfg(E, attn_backend="triton", max_tokens_per_step=9))  # chunks + mixed batches
    got = eng.generate(prompts, E.SamplingParams(max_new_tokens=BS + 3))
    for p, g in zip(prompts, got):
        assert g == _greedy_uncached(model, p, BS + 3)


# =========================================================================== #
# §14 rejection sampling + draft model
# =========================================================================== #


def test_rejection_sampling_preserves_target_distribution(E):
    """Empirical law of the first two output tokens == the target rows, for a draft that
    is deliberately wrong; a perfect draft is accepted every time."""
    g = torch.Generator().manual_seed(0)
    V, k = 6, 2
    target = torch.softmax(torch.randn(k + 1, V, generator=g) * 1.5, dim=-1)
    draft = torch.softmax(torch.randn(k, V, generator=g) * 1.5, dim=-1)
    N = 12000
    first = torch.zeros(V)
    second = torch.zeros(V)
    for _ in range(N):
        toks = [int(torch.multinomial(draft[j], 1, generator=g)) for j in range(k)]
        out = E.rejection_sample_verify(target, toks, draft, g)
        assert 1 <= len(out) <= k + 1
        first[out[0]] += 1
        if len(out) >= 2:
            second[out[1]] += 1
    tv1 = 0.5 * (first / N - target[0]).abs().sum()
    tv2 = 0.5 * (second / second.sum() - target[1]).abs().sum()
    assert tv1 < 0.02 and tv2 < 0.03, (tv1, tv2)
    # a draft identical to the target is always accepted
    for _ in range(200):
        toks = [int(torch.multinomial(target[j], 1, generator=g)) for j in range(k)]
        assert len(E.rejection_sample_verify(target, toks, target[:k], g)) == k + 1
    # deterministic (n-gram style) draft: point-mass q → accept with prob p[x], residual excludes x
    hist = torch.zeros(V)
    for _ in range(N):
        out = E.rejection_sample_verify(target[:1 + 1], [2], None, g)
        hist[out[0]] += 1
    assert 0.5 * (hist / N - target[0]).abs().sum() < 0.02


def test_draft_model_proposer(E, model):
    draft = _make_model(seed=1)
    prop = E.DraftModelProposer(draft, k=3)
    ids = _prompt(10, 211)
    toks, probs = prop.propose_with_probs(ids, E.SamplingParams(temperature=0.0), None)
    assert len(toks) == 3 and probs is None
    assert toks == _greedy_uncached(draft, ids, 3)
    g = torch.Generator().manual_seed(0)
    toks, probs = prop.propose_with_probs(ids, E.SamplingParams(temperature=1.0), g)
    assert probs.shape == (3, VOCAB) and torch.allclose(probs.sum(-1), torch.ones(3))
    assert all(probs[j, toks[j]] > 0 for j in range(3))


def test_draft_model_greedy_is_exact(E, model):
    draft = _make_model(seed=1)  # a different random model: mostly wrong drafts
    prompts = [_prompt(n, 220 + n) for n in (4, 13)]
    eng = E.LLMEngine(model, _cfg(E, draft_model=draft, draft_k=3))
    got = eng.generate(prompts, E.SamplingParams(max_new_tokens=15))
    for p, g in zip(prompts, got):
        assert g == _greedy_uncached(model, p, 15)
    assert eng.bm.num_free == 64


def test_sampled_speculation_with_perfect_draft_accepts_everything(E, model):
    """Draft == target at temperature 1 → every draft accepted → ceil(n / (k+1)) decode steps."""
    p = _prompt(6, 231)
    k, n = 3, 12
    eng = E.LLMEngine(model, _cfg(E, draft_model=model, draft_k=k, seed=7))
    got = eng.generate([p], E.SamplingParams(temperature=1.0, max_new_tokens=n))[0]
    assert len(got) == n
    s = eng.get_request(0)
    # Prefill yields the first token with no drafts; each decode step then yields k + 1 tokens.
    decode_steps = math.ceil((n - 1) / (k + 1))
    assert s.num_accepted_drafts == (n - 1) - decode_steps
    assert eng.stats.num_steps == 1 + decode_steps
    assert eng.bm.num_free == 64


def test_sampled_speculation_is_reproducible_and_respects_eos(E, model):
    p = _prompt(5, 241)
    params = E.SamplingParams(temperature=0.9, top_p=0.95, max_new_tokens=20, eos_id=3)
    a = E.LLMEngine(model, _cfg(E, ngram_speculative=4, ngram_n=1, seed=11)).generate([p] * 3, params)
    b = E.LLMEngine(model, _cfg(E, ngram_speculative=4, ngram_n=1, seed=11)).generate([p] * 3, params)
    assert a == b
    for out in a:
        assert 1 <= len(out) <= 20
        assert 3 not in out[:-1], "eos may only appear as the final token"
