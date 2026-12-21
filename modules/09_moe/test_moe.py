"""Tests for the Mixture-of-Experts tutorial (modules/09_moe/README.md).

Select the implementation with ``MOE_IMPL=reference|skeleton`` (default reference):
    MOE_IMPL=skeleton python -m pytest modules/09_moe/test_moe.py -k router
The base model always comes from ``nano_everything.core.modules``.
"""

from __future__ import annotations

import importlib
import os

import pytest
import torch

IMPL = os.environ.get("MOE_IMPL", "reference")
M = importlib.import_module(f"nano_everything.moe.{IMPL}")

VOCAB, CTX, D, LAYERS, HEADS, DFF = 97, 32, 32, 2, 4, 64
CUDA = torch.cuda.is_available()


def _layer(**kw):
    torch.manual_seed(0)
    base = dict(d_model=D, d_ff_expert=16, num_experts=4, top_k=2)
    base.update(kw)
    return M.MoELayer(**base)


def _x(T=37, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(T, D, generator=g)


# =========================================================================== #
# §1 router + top-k gating
# =========================================================================== #


def test_topk_gating_renormalized_and_raw():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0], [0.0, 0.0, 3.0, 2.0]])
    w, idx, probs = M.topk_gating(logits, k=2, renormalize=True)
    assert idx.tolist() == [[0, 1], [2, 3]]
    torch.testing.assert_close(w.sum(-1), torch.ones(2))
    torch.testing.assert_close(probs, torch.softmax(logits, -1))
    w_raw, _, _ = M.topk_gating(logits, k=2, renormalize=False)
    torch.testing.assert_close(w_raw, torch.softmax(logits, -1).gather(-1, idx))
    assert (w_raw.sum(-1) < 1).all()
    # k = 1 renormalized is a hard gate of weight 1 (Switch with renorm) — probs unchanged
    w1, idx1, _ = M.topk_gating(logits, k=1, renormalize=True)
    assert idx1.tolist() == [[0], [2]] and torch.allclose(w1, torch.ones(2, 1))


def test_selection_bias_changes_routing_but_not_probs():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    bias = torch.tensor([-10.0, 0.0, 0.0, 10.0])
    w, idx, probs = M.topk_gating(logits, k=2, selection_bias=bias)
    assert idx.tolist() == [[3, 1]]
    torch.testing.assert_close(probs, torch.softmax(logits, -1))  # bias never enters the probabilities
    sel = torch.softmax(logits, -1)[:, [3, 1]]
    torch.testing.assert_close(w, sel / sel.sum(-1, keepdim=True))


def test_router_shapes_and_init():
    r = M.Router(D, 6)
    assert r(torch.randn(5, D)).shape == (5, 6)
    assert r.weight.std() < 0.05 and r.selection_bias.shape == (6,) and (r.selection_bias == 0).all()


def test_naive_forward_shape_and_sparsity():
    layer = _layer(dispatch="naive")
    x = _x()
    out = layer(x)
    assert out.shape == x.shape
    assert layer.stats.tokens_per_expert.sum() == x.shape[0] * 2
    assert layer.stats.total_assignments == x.shape[0] * 2
    # only selected experts contribute: zero out the others' weights → identical output
    with torch.no_grad():
        logits = layer.router(x)
        _, idx, _ = M.topk_gating(logits, 2)
        unused = [e for e in range(4) if e not in idx.unique().tolist()]
        for e in unused:
            for p in layer.experts[e].parameters():
                p.zero_()
    torch.testing.assert_close(layer(x), out)


# =========================================================================== #
# §2 sorted dispatch
# =========================================================================== #


@pytest.mark.parametrize("top_k,num_shared", [(1, 0), (2, 0), (3, 1), (4, 0)])
def test_sorted_dispatch_equals_naive(top_k, num_shared):
    naive = _layer(top_k=top_k, num_shared=num_shared, dispatch="naive")
    fast = _layer(top_k=top_k, num_shared=num_shared, dispatch="sorted")
    fast.load_state_dict(naive.state_dict())
    x = _x(T=53)
    torch.testing.assert_close(fast(x), naive(x), rtol=1e-5, atol=1e-6)
    assert torch.equal(fast.stats.tokens_per_expert, naive.stats.tokens_per_expert)


def test_sorted_dispatch_gradients_match_naive():
    naive = _layer(dispatch="naive")
    fast = _layer(dispatch="sorted")
    fast.load_state_dict(naive.state_dict())
    x = _x(T=29)
    naive(x).square().sum().backward()
    fast(x).square().sum().backward()
    for (n, p1), (_, p2) in zip(naive.named_parameters(), fast.named_parameters()):
        if p1.grad is None:
            assert p2.grad is None, n
        else:
            torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-4, atol=1e-5, msg=n)
    assert naive.router.weight.grad.abs().sum() > 0, "gate weights must carry gradient to the router"


def test_batched_input_shapes():
    layer = _layer()
    x = torch.randn(3, 7, D)
    assert layer(x).shape == (3, 7, D)
    assert layer.stats.total_assignments == 3 * 7 * 2


# =========================================================================== #
# §3 load balancing
# =========================================================================== #


def test_switch_aux_loss_hand_cases():
    E = 4
    # perfectly uniform hard + soft routing → loss = 1
    probs = torch.full((8, E), 0.25)
    idx = torch.tensor([[0], [1], [2], [3], [0], [1], [2], [3]])
    torch.testing.assert_close(M.switch_load_balancing_loss(probs, idx, E), torch.tensor(1.0))
    # everything to expert 0 with full confidence → E * (1 * 1) = E
    probs = torch.zeros(8, E)
    probs[:, 0] = 1
    idx = torch.zeros(8, 1, dtype=torch.long)
    torch.testing.assert_close(M.switch_load_balancing_loss(probs, idx, E), torch.tensor(float(E)))
    # hard all-to-0 but soft uniform → E * (1 * 1/E) = 1 ... the soft term is what the gradient sees
    probs = torch.full((8, E), 0.25)
    torch.testing.assert_close(M.switch_load_balancing_loss(probs, idx, E), torch.tensor(1.0))
    # k=2 counts EVERY assignment, not just each token's first slot: f = [0.5, 0.5, 0, 0]
    # over the 16 assignments, P = [0.6, 0.2, 0.1, 0.1] → E * (0.5*0.6 + 0.5*0.2) = 1.6.
    # (Counting only slot 0 would give f = [1, 0, 0, 0] and E * 0.6 = 2.4.)
    idx2 = torch.tensor([[0, 1]] * 8)
    probs2 = torch.tensor([[0.6, 0.2, 0.1, 0.1]] * 8)
    torch.testing.assert_close(M.switch_load_balancing_loss(probs2, idx2, E), torch.tensor(1.6))


def test_aux_loss_gradient_pushes_probability_off_busy_experts():
    E = 4
    logits = torch.zeros(16, E, requires_grad=True)
    probs = torch.softmax(logits, -1)
    idx = torch.zeros(16, 1, dtype=torch.long)  # everyone hard-routed to expert 0
    M.switch_load_balancing_loss(probs, idx, E).backward()
    g = logits.grad.sum(0)
    assert g[0] > 0 and (g[1:] < 0).all()  # lowering expert-0 logits lowers the loss


def test_router_z_loss_hand_case():
    logits = torch.tensor([[0.0, 0.0], [math_log(3.0), 0.0]])
    expect = (torch.tensor([math_log(2.0), math_log(4.0)]) ** 2).mean()
    torch.testing.assert_close(M.router_z_loss(logits), expect)


def math_log(x):
    import math
    return math.log(x)


def test_capacity_factor_drops_tokens_consistently():
    for dispatch in ("naive", "sorted"):
        layer = _layer(top_k=1, dispatch=dispatch, capacity_factor=0.5)
        x = _x(T=40)
        out = layer(x)
        cap = layer.expert_capacity(40)
        assert cap == 5  # ceil(0.5 * 40 * 1 / 4)
        assert layer.stats.dropped_tokens == int((layer.stats.tokens_per_expert - cap).clamp_min(0).sum())
        assert layer.stats.dropped_tokens > 0
        # a dropped token gets no expert output: its row of `out` is exactly zero
        logits = layer.router(x)
        _, idx, _ = M.topk_gating(logits, 1)
        zero_rows = (out.abs().sum(-1) == 0).sum().item()
        assert zero_rows == layer.stats.dropped_tokens
        # earliest tokens are kept (Switch semantics): for each expert the first `cap` survive
        for e in range(4):
            toks = (idx[:, 0] == e).nonzero().flatten().tolist()
            kept = [t for t in toks if out[t].abs().sum() > 0]
            assert kept == toks[:cap]
    naive = _layer(top_k=2, dispatch="naive", capacity_factor=1.0)
    fast = _layer(top_k=2, dispatch="sorted", capacity_factor=1.0)
    fast.load_state_dict(naive.state_dict())
    torch.testing.assert_close(fast(_x(T=64)), naive(_x(T=64)), rtol=1e-5, atol=1e-6)


def test_capacity_keeps_earliest_tokens_top2():
    """With k=2 every token owns two assignments; for each expert the first ``cap`` tokens
    (in sequence order) that selected it must be the ones it serves, in both dispatch
    paths. Isolate one expert at a time by zeroing the others: a token's output row is then
    non-zero iff that expert kept it."""
    for dispatch in ("naive", "sorted"):
        layer = _layer(top_k=2, dispatch=dispatch, capacity_factor=0.6)
        x = _x(T=48, seed=5)
        cap = layer.expert_capacity(48)
        assert cap == 15  # ceil(0.6 * 48 * 2 / 4)
        with torch.no_grad():
            _, idx, _ = M.topk_gating(layer.router(x), 2)
        counts = torch.bincount(idx.reshape(-1), minlength=4)
        assert (counts > cap).any(), counts  # at least one expert is over capacity
        state = {k: v.clone() for k, v in layer.state_dict().items()}
        for e in range(4):
            layer.load_state_dict(state)
            with torch.no_grad():
                for other in range(4):
                    if other != e:
                        for prm in layer.experts[other].parameters():
                            prm.zero_()
                out = layer(x)
            toks = (idx == e).any(-1).nonzero().flatten().tolist()  # tokens that picked e, sequence order
            served = (out.abs().sum(-1) > 0).nonzero().flatten().tolist()
            assert served == toks[:cap], (dispatch, e, served, toks)


def test_dropless_never_drops():
    layer = _layer(top_k=2)
    layer(_x(T=100))
    assert layer.expert_capacity(100) is None and layer.stats.dropped_tokens == 0


# =========================================================================== #
# §4 DeepSeekMoE: fine-grained, shared, aux-loss-free
# =========================================================================== #


def test_shared_experts_are_always_applied():
    layer = _layer(num_shared=1, top_k=1)
    x = _x(T=11)
    out = layer(x)
    with torch.no_grad():
        for e in layer.experts:
            for p in e.parameters():
                p.zero_()
    only_shared = layer(x)
    torch.testing.assert_close(only_shared, layer.shared_experts[0](x))
    assert not torch.allclose(only_shared, out)


def test_fine_grained_matches_param_budget():
    coarse = _layer(num_experts=4, d_ff_expert=32, top_k=1)
    fine = _layer(num_experts=8, d_ff_expert=16, top_k=2)
    def n(m):
        return sum(p.numel() for p in m.experts.parameters())
    assert n(coarse) == n(fine)
    assert coarse.num_active_params() - coarse.router.weight.numel() == fine.num_active_params() - fine.router.weight.numel()


def test_bias_controller_equalizes_skewed_router():
    """A router whose logits strongly prefer expert 0 should, under the DeepSeek-V3 bias
    update, end up spreading load almost uniformly without touching the weights."""
    torch.manual_seed(0)
    layer = _layer(num_experts=4, top_k=1, bias_update_rate=0.05)
    with torch.no_grad():
        layer.router.weight.normal_(std=0.3)   # per-token variation among experts 1..3 ...
        layer.router.weight[0] += 1.0          # ... but expert 0 wins for inputs with positive mean
    x = _x(T=256, seed=3) + 1.0
    layer.train()
    layer(x)
    first = layer.stats.tokens_per_expert.clone()
    assert first[0] > 0.9 * 256, first
    w_before = layer.router.weight.clone()
    for _ in range(400):
        layer(x)
    load = layer.stats.tokens_per_expert.float()
    assert torch.equal(layer.router.weight, w_before), "the controller must not touch the router weights"
    assert load.max() < 1.6 * load.mean(), load
    assert (load > 0).all()
    layer.eval()
    layer(x)  # eval forward does not move the bias ...
    b = layer.router.selection_bias.clone()
    layer(x)
    assert torch.equal(b, layer.router.selection_bias)
    # ... but it still USES it for selection: the learned bias is part of the router, so the
    # balanced routing must survive into eval; zeroing the bias brings the skew straight back.
    eval_load = layer.stats.tokens_per_expert.float()
    assert eval_load.max() < 1.6 * eval_load.mean(), eval_load
    with torch.no_grad():
        layer.router.selection_bias.zero_()
    layer(x)
    assert layer.stats.tokens_per_expert[0] > 0.9 * 256, layer.stats.tokens_per_expert


# =========================================================================== #
# §5 model + upcycling
# =========================================================================== #


def _dense():
    from nano_everything.core.modules import TransformerLM
    torch.manual_seed(0)
    return TransformerLM(VOCAB, CTX, D, LAYERS, HEADS, DFF)


def test_moe_lm_forward_aux_and_active_params():
    cfg = M.MoEConfig(num_experts=4, top_k=2, d_ff_expert=32, aux_loss_coef=0.01, z_loss_coef=0.001)
    torch.manual_seed(0)
    model = M.MoETransformerLM(VOCAB, CTX, D, LAYERS, HEADS, DFF, cfg)
    ids = torch.randint(0, VOCAB, (2, CTX))
    logits = model(ids)
    assert logits.shape == (2, CTX, VOCAB)
    aux = model.aux_loss()
    assert aux.requires_grad and aux.item() > 0
    util = model.expert_utilization()
    assert util.shape == (LAYERS, 4) and torch.allclose(util.sum(-1), torch.ones(LAYERS))
    pb = M.param_breakdown(model)
    assert pb["active"] < pb["total"]
    dense = _dense()
    # active-matched: k * d_ff_expert == d_ff  → active FFN params equal the dense FFN's
    assert pb["active"] - LAYERS * 4 * D == sum(p.numel() for p in dense.parameters())
    (logits.sum() + aux).backward()
    assert model.layers[0].ffn.router.weight.grad is not None


def test_moe_layers_subset():
    cfg = M.MoEConfig(num_experts=4, top_k=1, d_ff_expert=16, moe_layers=(1,))
    model = M.MoETransformerLM(VOCAB, CTX, D, LAYERS, HEADS, DFF, cfg)
    assert isinstance(model.layers[1].ffn, M.MoELayer) and not isinstance(model.layers[0].ffn, M.MoELayer)
    # the dense layer 0 is fully active: only layer 1's 3 unselected experts are inactive
    pb = M.param_breakdown(model)
    per_expert = sum(p.numel() for p in model.layers[1].ffn.experts[0].parameters())
    assert pb["total"] - pb["active"] == 3 * per_expert, pb
    model(torch.randint(0, VOCAB, (1, 5)))
    assert model.expert_utilization().shape == (1, 4)


def test_copy_upcycling_reproduces_dense_function():
    dense = _dense()
    cfg = M.MoEConfig(num_experts=4, top_k=2, d_ff_expert=DFF, renormalize=True, aux_loss_coef=0.0)
    moe = M.MoETransformerLM(VOCAB, CTX, D, LAYERS, HEADS, DFF, cfg)
    M.upcycle_from_dense(dense.state_dict(), moe, mode="copy")
    ids = torch.randint(0, VOCAB, (2, CTX))
    torch.testing.assert_close(moe(ids), dense(ids), rtol=1e-5, atol=1e-5)


def test_split_upcycling_partitions_hidden_units():
    dense = _dense()
    E = 4
    cfg = M.MoEConfig(num_experts=E, top_k=E, d_ff_expert=DFF // E, renormalize=False, aux_loss_coef=0.0)
    moe = M.MoETransformerLM(VOCAB, CTX, D, LAYERS, HEADS, DFF, cfg)
    M.upcycle_from_dense(dense.state_dict(), moe, mode="split")
    for i in range(LAYERS):
        layer = moe.layers[i].ffn
        for e, ex in enumerate(layer.experts):
            sl = slice(e * DFF // E, (e + 1) * DFF // E)
            assert torch.equal(ex.w1.weight, dense.layers[i].ffn.w1.weight[sl])
            assert torch.equal(ex.w2.weight, dense.layers[i].ffn.w2.weight[:, sl])
        # with all experts selected and gates forced to 1 the split MoE equals the dense FFN
        x = torch.randn(5, D)
        with torch.no_grad():
            parts = sum(ex(x) for ex in layer.experts)
        torch.testing.assert_close(parts, dense.layers[i].ffn(x), rtol=1e-5, atol=1e-6)
    assert torch.equal(moe.token_embeddings.weight, dense.token_embeddings.weight)


def test_routing_table_shape():
    cfg = M.MoEConfig(num_experts=4, top_k=1, d_ff_expert=16)
    model = M.MoETransformerLM(VOCAB, CTX, D, LAYERS, HEADS, DFF, cfg)
    ids = torch.randint(0, VOCAB, (3, 9))
    tbl = M.routing_table(model, ids, layer=0)
    assert tbl.shape == (3, 9) and tbl.min() >= 0 and tbl.max() < 4


# =========================================================================== #
# §6 expert parallelism (2 GPUs)
# =========================================================================== #


def _ep_worker(rank, world, impl, tmpfile, q):
    import torch.distributed as dist
    Mm = importlib.import_module(f"nano_everything.moe.{impl}")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{tmpfile}", rank=rank, world_size=world)
    torch.manual_seed(0)
    full = Mm.MoELayer(D, 16, 4, top_k=2).cuda()
    ep = Mm.ExpertParallelMoELayer(full, dist.group.WORLD, rank, world)
    g = torch.Generator().manual_seed(100 + rank)
    x = torch.randn(23 + rank, D, generator=g).cuda()  # different token counts per rank
    out = ep(x)
    with torch.no_grad():
        ref = full(x)
    ok = torch.allclose(out, ref, rtol=1e-5, atol=1e-6)
    q.put((rank, ok, (out - ref).abs().max().item()))
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_expert_parallel_matches_single_process(tmp_path):
    import queue as _q
    import time as _t

    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_ep_worker, args=(r, 2, IMPL, str(tmp_path / "init"), q)) for r in range(2)]
    for p in procs:
        p.start()
    results, deadline = [], _t.time() + 240
    while len(results) < 2:
        try:
            results.append(q.get(timeout=1))
        except _q.Empty:
            if any(p.exitcode not in (None, 0) for p in procs):
                pytest.fail("EP worker crashed")
            if _t.time() > deadline:
                pytest.fail("EP workers timed out")
    for p in procs:
        p.join(timeout=60)
    assert all(ok for _, ok, _ in results), results
