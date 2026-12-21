"""Tests for the quantization tutorial (modules/16_quant/README.md).

Select the implementation with ``QUANT_IMPL=reference|skeleton`` (default reference):
    QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k formats
The base model always comes from ``nano_everything.core.modules``. Kernel tests (§10) need a GPU and
skip cleanly without one.
"""

from __future__ import annotations

import copy
import importlib
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nano_everything.core.modules import Linear, TransformerLM

IMPL = os.environ.get("QUANT_IMPL", "reference")
Q = importlib.import_module(f"nano_everything.quant.{IMPL}")

VOCAB, CTX, D, LAYERS, HEADS, DFF = 97, 64, 32, 2, 4, 64
CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a GPU (Triton kernel)")


def tiny_model(seed: int = 0) -> TransformerLM:
    torch.manual_seed(seed)
    return TransformerLM(VOCAB, CTX, D, LAYERS, HEADS, DFF).eval()


def tiny_ids(n: int = 48, T: int = 32, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (n, T), generator=g)


def correlated_inputs(n: int, K: int, seed: int = 0, outlier_channels: int = 0, outlier_gain: float = 20.0) -> torch.Tensor:
    """Rows with a non-trivial covariance (so the Hessian is not a multiple of I); optionally a
    few channels scaled up to mimic activation outliers. The covariance depends on ``K`` only,
    so two seeds give two samples of the *same* distribution."""
    mix = torch.randn(K, K, generator=torch.Generator().manual_seed(1234)) / K ** 0.5 + 0.5 * torch.eye(K)
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, K, generator=g) @ mix
    if outlier_channels:
        X[:, :outlier_channels] *= outlier_gain
    return X


def logits_loss(model, ids):
    lg = model(ids)
    return F.cross_entropy(lg[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1)).item()


# =========================================================================== #
# §1 number formats
# =========================================================================== #


def test_formats_parse_names():
    f = Q.parse_format("int4-g128")
    assert (f.kind, f.bits, f.group_size, f.symmetric) == ("int", 4, 128, False)
    assert Q.parse_format("int8").symmetric and Q.parse_format("int8").group_size is None
    assert Q.parse_format("int8-pt").group_size == 0
    assert Q.parse_format("int4-g32-sym").symmetric
    assert Q.parse_format("fp8").kind == "fp8_e4m3" and Q.parse_format("fp8-e5m2").kind == "fp8_e5m2"
    assert Q.parse_format("nf4").kind == "nf4" and Q.parse_format("nf4").group_size == 64
    assert Q.parse_format("fp16").kind == "none"
    for name in ("int8", "int4-g128", "int4-g32-sym", "fp8", "nf4-g64", "int8-pt", "mxfp4", "nvfp4"):
        assert Q.parse_format(name).name == name, name
    with pytest.raises(ValueError):
        Q.parse_format("int4-q7")


@pytest.mark.parametrize("name", ["int8", "int8-pt", "int4-g32", "int4-g32-sym", "int4-g16-sym", "int4-g128"])
def test_formats_int_roundtrip_error_is_within_half_a_step(name):
    fmt = Q.parse_format(name)
    g = torch.Generator().manual_seed(0)
    w = torch.randn(24, 96, generator=g) * torch.linspace(0.1, 3, 24)[:, None]
    qt = Q.quantize_tensor(w, fmt)
    dq = qt.dequantize()
    assert dq.shape == w.shape
    K = w.shape[1]
    step = qt.scale.repeat_interleave(fmt.group_size, 1)[:, :K] if fmt.group_size else qt.scale.expand(qt.scale.shape[0], K)
    assert ((dq - w).abs() <= step / 2 + 1e-6).all(), "every weight must round to its nearest grid point"
    # re-quantizing the dequantized weight is a fixed point (the grid is stable)
    torch.testing.assert_close(Q.quantize_tensor(dq, fmt).dequantize(), dq, atol=1e-5, rtol=0)


def test_formats_asymmetric_grid_covers_min_and_max_symmetric_wastes_a_level():
    g = torch.Generator().manual_seed(1)
    w = torch.rand(8, 32, generator=g) + 1.0  # all positive: a one-sided range
    asym = Q.quantize_tensor(w, Q.parse_format("int4-g32"))
    sym = Q.quantize_tensor(w, Q.parse_format("int4-g32-sym"))
    # asymmetric: 16 levels spread over [min, max]; symmetric: only the positive half is used
    assert asym.unpacked_codes().max() == 15
    assert sym.unpacked_codes().min() >= 8  # zero point 8, nothing below it for positive weights
    assert ((asym.dequantize() - w) ** 2).mean() < ((sym.dequantize() - w) ** 2).mean() / 2


def test_formats_group_shapes_and_ragged_last_group():
    fmt = Q.parse_format("int4-g32")
    w = torch.randn(6, 80)  # 80 = 2 full groups + one of 16
    qt = Q.quantize_tensor(w, fmt)
    assert qt.scale.shape == (6, 3) and qt.zero.shape == (6, 3)
    assert qt.codes.shape == (6, 40) and qt.codes.dtype == torch.uint8  # packed
    assert qt.dequantize().shape == (6, 80)
    assert ((qt.dequantize() - w).abs() <= qt.scale.repeat_interleave(32, 1)[:, :80] / 2 + 1e-6).all()
    pt = Q.quantize_tensor(w, Q.parse_format("int8-pt"))
    assert pt.scale.shape == (1, 1)
    assert pt.nbytes() == 6 * 80 + 4 + 1


def test_formats_pack_unpack_int4_is_exact():
    g = torch.Generator().manual_seed(2)
    u = torch.randint(0, 16, (7, 64), generator=g)
    p = Q.pack_4bit(u)
    assert p.dtype == torch.uint8 and p.shape == (7, 32)
    assert torch.equal(Q.unpack_4bit(p), u.to(torch.uint8))
    assert (p[0, 0] & 0xF) == u[0, 0] and (p[0, 0] >> 4) == u[0, 1], "even column low nibble, odd column high nibble"
    qt = Q.quantize_tensor(torch.randn(16, 128), Q.parse_format("int4-g128"))
    assert qt.packed and qt.nbytes() == 16 * 64 + 16 * 4 + 16 * 1


@pytest.mark.parametrize("name,rel", [("fp8", 2 ** -4), ("fp8-e5m2", 2 ** -3)])
def test_formats_fp8_relative_error_follows_the_mantissa(name, rel):
    fmt = Q.parse_format(name)
    g = torch.Generator().manual_seed(3)
    w = torch.randn(16, 64, generator=g)
    qt = Q.quantize_tensor(w, fmt)
    assert qt.codes.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    dq = qt.dequantize()
    big = w.abs() > 0.05 * w.abs().amax(1, keepdim=True)  # away from the subnormal range
    assert (((dq - w).abs() / w.abs())[big] <= rel + 1e-6).all()
    assert ((dq - w).abs() <= rel * w.abs() + qt.scale.expand_as(w) * 2 ** -6 + 1e-6).all()


def test_formats_nf4_grid_and_gaussian_advantage():
    grid = Q.NF4_GRID
    assert grid.numel() == 16 and torch.equal(grid, grid.sort().values)
    assert grid[0] == -1 and grid[-1] == 1 and (grid == 0).any()
    g = torch.Generator().manual_seed(4)
    w = torch.randn(64, 256, generator=g)
    nf4 = Q.quantize_tensor(w, Q.parse_format("nf4-g64"))
    i4 = Q.quantize_tensor(w, Q.parse_format("int4-g64-sym"))
    assert nf4.codes.dtype == torch.uint8 and nf4.codes.shape == (64, 128)
    # grid points scaled by the block absmax are reproduced exactly
    exact = grid[None, :] * 0.7
    torch.testing.assert_close(Q.quantize_tensor(exact.repeat(2, 4), Q.parse_format("nf4-g64")).dequantize(), exact.repeat(2, 4))
    assert ((nf4.dequantize() - w) ** 2).mean() < ((i4.dequantize() - w) ** 2).mean(), "NF4 is tuned for Gaussian weights"


def test_formats_e2m1_block_scaled_mxfp4_and_nvfp4():
    mx, nv = Q.parse_format("mxfp4"), Q.parse_format("nvfp4")
    assert (mx.kind, mx.bits, mx.group_size) == ("mxfp4", 4, 32) and (nv.kind, nv.bits, nv.group_size) == ("nvfp4", 4, 16)
    assert mx.name == "mxfp4" and nv.name == "nvfp4"
    with pytest.raises(ValueError):
        Q.parse_format("mxfp4-g64")
    # the e2m1 grid is reproduced exactly: a block whose amax is 6·2^k has the power-of-two scale 2^k
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    w = torch.cat([grid, -grid] * 2).reshape(1, 32) * 0.25
    scale, zero = Q.quant_params(w, mx)
    assert scale.shape == (1, 1) and scale.item() == 0.25 and zero.item() == 0
    codes = Q.encode(w, scale, zero, mx)
    assert codes.dtype == torch.uint8 and codes.max() <= 15
    assert torch.equal(Q.decode(codes, scale, zero, mx), w)
    # round-to-nearest-even at the exact midpoints (0.25 → 0, 0.75 → 1.0, 1.25 → 1.0, 2.5 → 2, 3.5 → 4, 5 → 4), saturation at 6
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.9]).reshape(1, 8)
    one = torch.ones(1, 1)
    dq = Q.decode(Q.encode(mids, one, torch.zeros(1, 1), mx), one, torch.zeros(1, 1), mx)
    assert torch.equal(dq[0], torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0]))
    # the MX scale is always a power of two and amax / scale lies in [4, 8)
    W = torch.randn(16, 96)
    s_mx, _ = Q.quant_params(W, mx)
    assert torch.equal(torch.exp2(torch.log2(s_mx).round()), s_mx)
    ratio = W.abs().reshape(16, 3, 32).amax(-1) / s_mx
    assert ratio.min() >= 4 and ratio.max() < 8
    # NVFP4: the block scale divided by the per-tensor scale is representable in e4m3, and amax maps to exactly 6
    s_nv, _ = Q.quant_params(W, nv)
    s_tensor = W.abs().amax() / (448.0 * 6.0)
    blk = s_nv / s_tensor
    torch.testing.assert_close(blk.to(torch.float8_e4m3fn).float(), blk, rtol=1e-6, atol=0)   # up to fp32 rounding of s_block · s_tensor / s_tensor
    qt = Q.quantize_tensor(W, nv)
    assert qt.codes.shape == (16, 48) and qt.scale.shape == (16, 6)       # nibble-packed, one scale per 16
    err_nv = (qt.dequantize() - W).pow(2).mean()
    err_mx = (Q.quantize_tensor(W, mx).dequantize() - W).pow(2).mean()
    assert err_nv < err_mx                                                 # finer blocks and a real-valued scale
    assert err_mx < (Q.quantize_tensor(W, Q.parse_format("int4-g128")).dequantize() - W).pow(2).mean() * 2.0
    # native storage: 8-bit block scales (4.25 and 4.5 bits per weight), exact through save / load
    for fmt, bits in ((mx, 4.25), (nv, 4.5)):
        qt = Q.quantize_tensor(W, fmt)
        lin = Q.QuantLinear(qt)
        assert lin.scale.dtype == (torch.uint8 if fmt is mx else torch.float8_e4m3fn)
        assert abs(qt.nbytes() * 8 / W.numel() - bits) < 0.01 + (32 / W.numel() if fmt is nv else 0)
        assert sum(t.numel() * t.element_size() for t in lin.state_dict().values()) == qt.nbytes()
        shell = Q.QuantLinear(Q.quantize_tensor(torch.zeros_like(W), fmt))
        shell.load_state_dict(lin.state_dict())
        assert torch.equal(shell.weight, qt.dequantize()) and torch.equal(lin.weight, qt.dequantize())


# =========================================================================== #
# §2 RTN, QuantLinear, bytes, save / load
# =========================================================================== #


def test_rtn_quant_linear_matches_dequantized_matmul():
    torch.manual_seed(0)
    lin = Linear(48, 40)
    for name in ("int8", "int4-g16", "fp8", "nf4-g16"):
        ql = Q.quantize_linear_rtn(lin, Q.parse_format(name))
        x = torch.randn(5, 7, 48)
        torch.testing.assert_close(ql(x), F.linear(x, ql.qtensor.dequantize()))
        assert ql.weight.shape == (40, 48)
        assert ql.nbytes() < lin.weight.numel() * 2


def test_rtn_int16_model_is_near_exact_and_int4_shrinks_bytes():
    model = tiny_model()
    ids = tiny_ids()
    ref = model(ids)
    m16 = copy.deepcopy(model)
    Q.quantize_model(m16, Q.QuantRecipe(fmt=Q.parse_format("int16"), method="rtn", head_fmt=Q.parse_format("int16"),
                                        embed_int8=False), None, log=None)
    torch.testing.assert_close(m16(ids), ref, atol=2e-3, rtol=0)
    m4 = copy.deepcopy(model)
    layout = Q.quantize_model(m4, Q.QuantRecipe(fmt=Q.parse_format("int4-g32"), method="rtn"), None, log=None)
    assert all(isinstance(m4.get_submodule(n), Q.QuantLinear) for n in layout if layout[n]["kind"] == "qlinear")
    assert isinstance(m4.token_embeddings, Q.QuantEmbedding)
    fp16_block = sum(p.numel() for layer in model.layers for p in list(layer.attn.parameters()) + list(layer.ffn.parameters())) * 2
    assert Q.block_linear_bytes(m4) < 0.4 * fp16_block            # int4 + g32 scales/zeros ≈ 0.66 B/param vs 2
    assert Q.model_bytes(m4) < 0.55 * Q.model_bytes(copy.deepcopy(model).half())
    assert m4(ids).shape == ref.shape and torch.isfinite(m4(ids)).all()


def test_rtn_quant_embedding_rows():
    torch.manual_seed(0)
    w = torch.randn(50, 16) * torch.linspace(0.1, 5, 50)[:, None]
    emb = Q.QuantEmbedding(w, out_dtype=torch.float32)
    ids = torch.tensor([[0, 49, 7], [3, 3, 12]])
    out = emb(ids)
    assert out.shape == (2, 3, 16)
    assert ((out - w[ids]).abs() <= w[ids].abs().amax(-1, keepdim=True) / 127 / 2 + 1e-6).all()
    assert emb.nbytes() == 50 * 16 + 50 * 4


def test_rtn_save_load_roundtrip(tmp_path):
    model = tiny_model()
    ids = tiny_ids()
    m = copy.deepcopy(model)
    layout = Q.quantize_model(m, Q.QuantRecipe(fmt=Q.parse_format("int4-g32"), method="gptq"), tiny_ids(32, 32, 7), log=None)
    path = tmp_path / "q.pt"
    cfg = dict(vocab_size=VOCAB, context_length=CTX, d_model=D, num_layers=LAYERS, num_heads=HEADS, d_ff=DFF)
    Q.save_quantized(m, layout, {"config": cfg, "format": "int4-g32", "method": "gptq"}, path)
    m2, meta = Q.load_quantized(path, "cpu", dtype=torch.float32)
    assert meta["format"] == "int4-g32"
    torch.testing.assert_close(m2(ids), m(ids))
    assert Q.model_bytes(m2) == Q.model_bytes(m) < 0.6 * Q.model_bytes(copy.deepcopy(model).half())


# =========================================================================== #
# §3 GPTQ
# =========================================================================== #


def test_gptq_at_16_bits_equals_the_original_weight():
    torch.manual_seed(0)
    W = torch.randn(40, 64)
    X = correlated_inputs(512, 64)
    H = 2 * X.T @ X / X.shape[0]
    qt = Q.gptq_quantize(W, H, Q.parse_format("int16"))
    torch.testing.assert_close(qt.dequantize(), W, atol=1e-3, rtol=1e-3)
    assert Q.layer_output_error(X, W, qt.dequantize()) < 1e-4


@pytest.mark.parametrize("name", ["int4-g32", "int4-g16-sym", "nvfp4", "int8"])
def test_gptq_int_error_is_below_rtn_on_the_calibration_set(name):
    torch.manual_seed(0)
    fmt = Q.parse_format(name)
    W = torch.randn(48, 64)
    X = correlated_inputs(1024, 64, seed=1)
    H = 2 * X.T @ X / X.shape[0]
    rtn = Q.quantize_tensor(W, fmt).dequantize()
    gptq = Q.gptq_quantize(W, H, fmt).dequantize()
    e_rtn = Q.layer_output_error(X, W, rtn)
    e_gptq = Q.layer_output_error(X, W, gptq)
    assert e_gptq < e_rtn, f"{name}: gptq {e_gptq:.4g} vs rtn {e_rtn:.4g}"
    # and on fresh inputs from the same distribution (the point of using H, not X)
    X2 = correlated_inputs(1024, 64, seed=2)
    assert Q.layer_output_error(X2, W, gptq) < Q.layer_output_error(X2, W, rtn)


def test_gptq_output_is_a_valid_quantized_tensor():
    torch.manual_seed(0)
    fmt = Q.parse_format("int4-g32")
    W = torch.randn(16, 96)
    X = correlated_inputs(256, 96)
    qt = Q.gptq_quantize(W, 2 * X.T @ X / 256, fmt)
    assert qt.fmt == fmt and qt.shape == (16, 96) and qt.codes.shape == (16, 48) and qt.scale.shape == (16, 3)
    dq = qt.dequantize()
    torch.testing.assert_close(Q.QTensor.from_codes(qt.unpacked_codes(), qt.scale, qt.zero, fmt).dequantize(), dq)
    # a dead input column (never active) must be zeroed, never NaN
    X[:, 5] = 0
    qt2 = Q.gptq_quantize(W, 2 * X.T @ X / 256, fmt)
    assert torch.isfinite(qt2.dequantize()).all() and (qt2.dequantize()[:, 5].abs() < 1e-6).all()


def test_gptq_model_beats_rtn_model_on_held_out_loss():
    model = tiny_model()
    # give the random model structure: train it a little so the loss is below uniform
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    data = tiny_ids(256, 32, seed=11)
    model.train()
    for step in range(60):
        batch = data[(step * 16) % 256:(step * 16) % 256 + 16]
        loss = F.cross_entropy(model(batch)[:, :-1].reshape(-1, VOCAB), batch[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    calib = data[:64]
    held = tiny_ids(64, 32, seed=12)
    fmt = Q.parse_format("int4-g16")
    rtn = copy.deepcopy(model)
    Q.quantize_model(rtn, Q.QuantRecipe(fmt=fmt, method="rtn", embed_int8=False, head_fmt=Q.parse_format("fp16")), None, log=None)
    gptq = copy.deepcopy(model)
    Q.quantize_model(gptq, Q.QuantRecipe(fmt=fmt, method="gptq", embed_int8=False, head_fmt=Q.parse_format("fp16")), calib, log=None)
    base = logits_loss(model, held)
    assert logits_loss(gptq, held) - base < logits_loss(rtn, held) - base


# =========================================================================== #
# §4 AWQ
# =========================================================================== #


def test_awq_fold_scales_leaves_the_network_function_unchanged():
    model = tiny_model()
    ids = tiny_ids()
    ref = model(ids)
    g = torch.Generator().manual_seed(0)
    for li in range(LAYERS):
        for grp in Q.scale_groups(model, li):
            K = next(iter(grp.linears.values())).weight.shape[1]
            Q.fold_scales(grp, torch.rand(K, generator=g) * 3 + 0.2)
    for grp in Q.scale_groups(model, None):
        Q.fold_scales(grp, torch.rand(D, generator=g) * 3 + 0.2)
    torch.testing.assert_close(model(ids), ref, atol=1e-4, rtol=1e-4)


def test_awq_search_picks_alpha_on_the_grid_and_beats_rtn_with_outliers():
    torch.manual_seed(0)
    fmt = Q.parse_format("int4-g16")
    lin = Linear(64, 48)
    lin.weight.data *= torch.rand(64)[None, :] * 2 + 0.1   # columns of unequal magnitude
    X = correlated_inputs(512, 64, seed=3, outlier_channels=4, outlier_gain=30.0)
    prev = Linear(64, 64)
    grp = Q.ScaleGroup("g", {"lin": lin}, prev, "linear")
    st = Q.LinearStats(H=2 * X.T @ X / 512, act_absmax=X.abs().amax(0), act_absmean=X.abs().mean(0), x_sample=X[:256])
    s, alpha = Q.awq_search_scale(grp, {"lin": st}, fmt, n_grid=20)
    assert s.shape == (64,) and (s > 0).all()
    assert abs(alpha * 20 - round(alpha * 20)) < 1e-9 and 0 <= alpha <= 1
    W = lin.weight.detach()
    e_rtn = Q.layer_output_error(X, W, Q.fake_quant(W, fmt))
    e_awq = Q.layer_output_error(X, W, Q.fake_quant(W * s[None, :], fmt) / s[None, :])
    assert e_awq < e_rtn and alpha > 0, f"awq {e_awq:.4g} rtn {e_rtn:.4g} alpha {alpha}"
    # the scale follows the activation magnitude: outlier channels get the largest s
    assert set(s.topk(4).indices.tolist()) == {0, 1, 2, 3}


def test_awq_quantize_model_records_alpha_and_folds_into_norms():
    model = tiny_model()
    ids = tiny_ids()
    m = copy.deepcopy(model)
    logs = []
    layout = Q.quantize_model(m, Q.QuantRecipe(fmt=Q.parse_format("int4-g16"), method="awq"), tiny_ids(32, 32, 5), log=logs.append)
    assert len([k for k in layout if layout[k]["kind"] == "qlinear"]) == LAYERS * 7 + 1
    assert any("α=" in line for line in logs)
    assert not torch.allclose(m.layers[0].ln1.weight, model.layers[0].ln1.weight), "the scale is folded into the norm gain"
    assert torch.isfinite(m(ids)).all()


# =========================================================================== #
# §5 FP8 W8A8 and §6 SmoothQuant + W8A8
# =========================================================================== #


def test_smoothquant_scale_formula():
    act = torch.tensor([16.0, 4.0, 1.0])
    W = [torch.tensor([[1.0, 2.0, 0.5], [0.25, 1.0, 4.0]])]  # per-column max: 1, 2, 4
    torch.testing.assert_close(Q.smooth_scale(act, W, 0.5), torch.tensor([4.0, 4.0 ** 0.5 / 2 ** 0.5, 0.5]))
    torch.testing.assert_close(Q.smooth_scale(act, W, 1.0), act)
    torch.testing.assert_close(Q.smooth_scale(act, W, 0.0), 1 / torch.tensor([1.0, 2.0, 4.0]))


def test_smoothquant_per_tensor_activation_quant_fails_on_outliers_and_smoothing_rescues_it():
    X = correlated_inputs(256, 64, seed=4, outlier_channels=2, outlier_gain=50.0)
    for per_token in (True, False):
        q, s = Q.quantize_activations_int8(X, per_token=per_token)
        assert q.dtype == torch.int8
        dq = q.float() * s
        assert (dq - X).abs().max() <= s.max() / 2 + 1e-5
    qt, st = Q.quantize_activations_int8(X, per_token=True)
    qT, sT = Q.quantize_activations_int8(X, per_token=False)
    e_token = ((qt.float() * st - X) ** 2).mean()
    e_tensor = ((qT.float() * sT - X) ** 2).mean()
    assert e_tensor > 3 * e_token
    # smoothing: X / s has no outlier channel left, so per-tensor works again
    W = torch.randn(32, 64)
    s = Q.smooth_scale(X.abs().amax(0), [W], 0.5)
    Xs = X / s
    qs, ss = Q.quantize_activations_int8(Xs, per_token=False)
    y_ref = X @ W.T
    y_plain = ((qT.float() * sT) @ W.T)
    y_smooth = ((qs.float() * ss) @ (W * s[None, :]).T)
    assert ((y_smooth - y_ref) ** 2).mean() < 0.2 * ((y_plain - y_ref) ** 2).mean()


def test_smoothquant_w8a8_linear_matches_reference_math():
    torch.manual_seed(0)
    lin = Linear(40, 24)
    x = torch.randn(3, 9, 40) * torch.linspace(0.1, 4, 27).reshape(3, 9, 1)
    for mode in ("per_token", "per_tensor"):
        ql = Q.W8A8Linear(lin.weight, act_quant=mode)
        assert ql.codes.dtype == torch.int8 and ql.scale.shape == (24,)
        xq, sx = Q.quantize_activations_int8(x.reshape(-1, 40), per_token=mode == "per_token")
        ref = (xq.float() @ ql.codes.float().T) * sx.reshape(-1, 1) * ql.scale[None, :]
        torch.testing.assert_close(ql(x), ref.reshape(3, 9, 24), atol=1e-4, rtol=1e-4)
    xq = torch.randint(-128, 127, (33, 40), dtype=torch.int8)
    wq = torch.randint(-128, 127, (24, 40), dtype=torch.int8)
    assert torch.equal(Q.int8_matmul(xq, wq).long(), (xq.long() @ wq.long().T))
    none = Q.W8A8Linear(lin.weight, act_quant="none")
    torch.testing.assert_close(none(x), F.linear(x, none.weight), atol=1e-5, rtol=1e-5)


def test_smoothquant_model_stays_close_to_fp():
    model = tiny_model()
    ids = tiny_ids()
    ref = torch.softmax(model(ids), -1)
    m = copy.deepcopy(model)
    layout = Q.quantize_model(m, Q.QuantRecipe(method="smooth"), tiny_ids(32, 32, 9), log=None)
    assert all(layout[n]["kind"] == "w8a8" for n in layout if n != "token_embeddings")
    assert isinstance(m.layers[0].ffn.w2, Q.W8A8Linear)
    tvd = 0.5 * (torch.softmax(m(ids), -1) - ref).abs().sum(-1).mean()
    assert tvd < 0.02


def test_fp8_w8a8_activations_survive_outliers_without_smoothing():
    X = correlated_inputs(256, 64, seed=4, outlier_channels=2, outlier_gain=50.0)
    q8, s8 = Q.quantize_activations_int8(X, per_token=False)
    qf, sf = Q.quantize_activations_fp8(X, per_token=False)
    assert qf.dtype == torch.float8_e4m3fn and sf.shape == (1, 1)
    # on the 62 ordinary channels one int8 grid sized for the outliers loses almost everything; e4m3 keeps 3 bits everywhere
    e_int8 = ((q8.float() * s8 - X)[:, 2:] ** 2).mean()
    e_fp8 = ((qf.float() * sf - X)[:, 2:] ** 2).mean()
    assert e_fp8 < 0.1 * e_int8
    qt, st = Q.quantize_activations_fp8(X, per_token=True)
    assert st.shape == (256, 1)
    assert ((qt.float() * st - X).abs() <= X.abs() * 2 ** -4 + st * 2 ** -9).all()   # e4m3: half an ulp of the 3-bit mantissa, plus the subnormal step below 2^-6 · scale


def test_fp8_w8a8_linear_matches_emulation_and_stays_close_to_fp():
    torch.manual_seed(0)
    lin = Linear(48, 32)
    x = torch.randn(3, 9, 48) * torch.linspace(0.1, 4, 27).reshape(3, 9, 1)
    for ws, aq in (("per_channel", "per_token"), ("per_tensor", "per_tensor")):
        fl = Q.FP8Linear(lin.weight, ws, aq)
        assert fl.codes.dtype == torch.float8_e4m3fn and fl.scale.shape == ((32,) if ws == "per_channel" else (1,))
        xq, sx = Q.quantize_activations_fp8(x.reshape(-1, 48), per_token=aq == "per_token")
        ref = ((xq.float() * sx) @ (fl.codes.float() * fl.scale.reshape(-1, 1)).T).reshape(3, 9, 32)
        torch.testing.assert_close(fl(x), ref, atol=1e-4, rtol=1e-4)
        rel = (fl(x) - F.linear(x, lin.weight)).norm() / F.linear(x, lin.weight).norm()
        assert rel < 0.08
    if torch.cuda.is_available():   # the tensor-core path (torch._scaled_mm) agrees with the emulation
        fl = Q.FP8Linear(lin.weight).cuda()
        xc = x.cuda().half()
        xq, sx = Q.quantize_activations_fp8(xc.reshape(-1, 48))
        emu = Q.fp8_matmul(xq.cpu(), fl.codes.cpu(), sx.cpu().reshape(-1, 1), fl.scale.cpu(), torch.float32)
        torch.testing.assert_close(fl(xc).float().cpu().reshape(-1, 32), emu, atol=2e-2, rtol=2e-2)
    model = tiny_model()
    ids = tiny_ids()
    ref = torch.softmax(model(ids), -1)
    m = copy.deepcopy(model)
    layout = Q.quantize_model(m, Q.QuantRecipe(method="fp8"), None, log=None)   # no calibration needed
    assert all(layout[n]["kind"] == "fp8w8a8" for n in layout if n != "token_embeddings")
    assert isinstance(m.layers[0].attn.q_proj, Q.FP8Linear)
    tvd = 0.5 * (torch.softmax(m(ids), -1) - ref).abs().sum(-1).mean()
    assert tvd < 0.02


# =========================================================================== #
# §8 KV-cache quantization
# =========================================================================== #


def test_kv_quantize_roundtrip_bounds_and_shapes():
    g = torch.Generator().manual_seed(0)
    k = torch.randn(3, 4, 10, 8, generator=g) * torch.tensor([0.1, 1, 5, 20])[None, :, None, None]
    for name, qmax in (("int8", 127), ("int4", 7)):
        codes, scale = Q.quantize_kv(k, Q.parse_format(name))
        assert codes.dtype == torch.int8 and scale.shape == (3, 4, 10)
        dq = Q.dequantize_kv(codes, scale)
        assert ((dq - k).abs() <= scale[..., None] / 2 + 1e-6).all()
        torch.testing.assert_close(scale, k.abs().amax(-1) / qmax)
    codes, scale = Q.quantize_kv(k, Q.parse_format("fp8"))
    assert codes.dtype == torch.float8_e4m3fn
    assert ((Q.dequantize_kv(codes, scale) - k).abs() <= k.abs() * 2 ** -4 + 1e-6).all()


def test_kv_fp8_matches_module_1_kv_pool():
    E = pytest.importorskip("nano_everything.engine.reference")
    pool = E.KVPool(num_layers=1, num_blocks=2, block_size=4, num_heads=4, d_head=8, kv_dtype=torch.float8_e4m3fn)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(10, 4, 8, generator=g) * 3
    codes_pool, scale_pool = pool._quantize(x)
    codes, scale = Q.quantize_kv(x, Q.parse_format("fp8"))
    assert torch.equal(codes.view(torch.uint8), codes_pool.view(torch.uint8))
    torch.testing.assert_close(scale, scale_pool)


def test_kv_forward_without_quant_equals_model_and_error_grows_as_bits_drop():
    model = tiny_model()
    ids = tiny_ids(8, 48)
    ref = model(ids)
    torch.testing.assert_close(Q.forward_with_kv_quant(model, ids, None), ref, atol=1e-4, rtol=1e-4)
    errs = {}
    for name in ("int8", "fp8", "int4"):
        out = Q.forward_with_kv_quant(model, ids, Q.parse_format(name))
        errs[name] = (out - ref).abs().mean().item()
    assert errs["int8"] < errs["fp8"] < errs["int4"]
    # keys only
    out_k = Q.forward_with_kv_quant(model, ids, None, k_fmt=Q.parse_format("int4"))
    assert 0 < (out_k - ref).abs().mean().item() < errs["int4"]


# =========================================================================== #
# §9 QAT with the straight-through estimator; QLoRA
# =========================================================================== #


def test_qat_straight_through_estimator_passes_the_gradient():
    torch.manual_seed(0)
    fmt = Q.parse_format("int4-g16")
    w0 = torch.randn(12, 32)
    fq = Q.FakeQuantLinear(w0, fmt)
    x = torch.randn(5, 32)
    y = fq(x)
    torch.testing.assert_close(y, F.linear(x, Q.fake_quant(w0, fmt)))   # forward: the quantized weight
    y.square().sum().backward()
    # backward: the identity. Same gradient as a plain Linear evaluated at the quantized weight.
    wq = Q.fake_quant(w0, fmt).clone().requires_grad_(True)
    F.linear(x, wq).square().sum().backward()
    torch.testing.assert_close(fq.weight.grad, wq.grad)
    # weights move after a step, and the forward still lives on the grid
    fq.weight.data -= 0.01 * fq.weight.grad
    out = fq.quantized_weight().detach()
    torch.testing.assert_close(Q.fake_quant(out, fmt), out, atol=1e-5, rtol=0)


def test_qat_export_is_exact_and_init_from_ptq_copies_weights():
    model = tiny_model()
    ids = tiny_ids()
    ptq = copy.deepcopy(model)
    Q.quantize_model(ptq, Q.QuantRecipe(fmt=Q.parse_format("int4-g16"), method="gptq", embed_int8=False,
                                        head_fmt=Q.parse_format("fp16")), tiny_ids(32, 32, 3), log=None)
    qat = copy.deepcopy(model)
    names = Q.prepare_qat(qat, Q.parse_format("int4-g16"), init_from=ptq)
    assert len(names) == LAYERS * 7
    torch.testing.assert_close(qat.layers[0].ffn.w2.weight.detach(), ptq.layers[0].ffn.w2.weight)
    out_fq = qat(ids)
    layout = Q.export_qat(qat)
    assert isinstance(qat.layers[1].attn.q_proj, Q.QuantLinear) and layout["layers.1.attn.q_proj"]["fmt"] == "int4-g16"
    torch.testing.assert_close(qat(ids), out_fq)


def test_qat_lora_starts_at_the_quantized_model_and_trains_only_adapters():
    model = tiny_model()
    ids = tiny_ids()
    m = copy.deepcopy(model)
    Q.quantize_model(m, Q.QuantRecipe(fmt=Q.parse_format("int4-g16"), method="rtn"), None, log=None)
    ref = m(ids)
    names = Q.add_lora(m, r=4, alpha=8.0)
    assert len(names) == LAYERS * 7 and isinstance(m.layers[0].attn.q_proj, Q.LoRAQuantLinear)
    torch.testing.assert_close(m(ids), ref)
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n or n.startswith("ln") or ".ln" in n for n in trainable)
    loss = F.cross_entropy(m(ids)[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
    loss.backward()
    assert m.layers[0].attn.q_proj.lora_A.grad is not None and m.layers[0].attn.q_proj.lora_B.grad.abs().sum() > 0


# =========================================================================== #
# §10 Triton W4A16 kernel (GPU only)
# =========================================================================== #


@needs_cuda
@pytest.mark.parametrize("N,K,g", [(1344, 512, 128), (512, 1344, 128), (512, 512, 32), (96, 160, 32)])
@pytest.mark.parametrize("sym", [False, True])
def test_kernel_w4a16_matches_dequantized_matmul(N, K, g, sym):
    if not Q.HAS_TRITON:
        pytest.skip("triton not installed")
    torch.manual_seed(0)
    fmt = Q.QuantFormat("int", 4, g, sym)
    W = torch.randn(N, K, device="cuda")
    qt = Q.quantize_tensor(W, fmt)
    Wd = qt.dequantize().half()
    for M in (1, 5, 16, 33):
        x = (torch.randn(M, K, device="cuda") * 2).half()
        y = Q.w4a16_linear(x, qt.codes, qt.scale, qt.zero, g, K)
        ref = (x @ Wd.T)
        assert y.shape == (M, N) and y.dtype == x.dtype
        torch.testing.assert_close(y.float(), ref.float(), atol=0.15, rtol=1e-2)


@needs_cuda
def test_kernel_quant_linear_takes_the_kernel_path():
    if not Q.HAS_TRITON:
        pytest.skip("triton not installed")
    torch.manual_seed(0)
    lin = Linear(512, 1344).cuda().half()
    ql = Q.QuantLinear(Q.quantize_tensor(lin.weight.detach(), Q.parse_format("int4-g128")), use_kernel=True).cuda()
    x = torch.randn(1, 3, 512, device="cuda").half()
    y_k = ql(x)
    ql.use_kernel = False
    y_t = ql(x)
    torch.testing.assert_close(y_k.float(), y_t.float(), atol=0.15, rtol=1e-2)
    big = torch.randn(2, 100, 512, device="cuda").half()   # > 64 rows: falls back to the dequant path
    ql.use_kernel = True
    torch.testing.assert_close(ql(big).float(), F.linear(big, ql.weight.half()).float(), atol=0.15, rtol=1e-2)


# =========================================================================== #
# §11 evaluation helpers
# =========================================================================== #


def test_eval_calibrator_hessian_and_samples():
    torch.manual_seed(0)
    lin = Linear(16, 8)
    xs = [torch.randn(10, 16), torch.randn(6, 16)]
    with Q.Calibrator({"lin": lin}, n_sample=12) as cal:
        for x in xs:
            lin(x)
    st = cal.stats["lin"]
    X = torch.cat(xs)
    torch.testing.assert_close(st.H, 2 * X.T @ X / 16)
    torch.testing.assert_close(st.act_absmax, X.abs().amax(0))
    torch.testing.assert_close(st.act_absmean, X.abs().mean(0))
    assert st.x_sample.shape == (12, 16) and st.n == 16


def test_eval_agreement_and_fixed_loss_are_deterministic():
    assert Q.agreement([1, 2, 3], [1, 2, 3]) == (True, 3)
    assert Q.agreement([1, 2, 3], [1, 2, 4]) == (False, 2)
    assert Q.agreement([1, 2, 3], [1, 2]) == (False, 2)
    model = tiny_model()
    ids = np.random.default_rng(0).integers(0, VOCAB, size=5000).astype(np.uint16)
    a = Q.fixed_val_loss(model, ids, "cpu", n_batches=3, batch_size=4, seq_len=16, seed=5)
    b = Q.fixed_val_loss(model, ids, "cpu", n_batches=3, batch_size=4, seq_len=16, seed=5)
    assert a == b and 4.0 < a < 5.5
    pos = Q.loss_by_position(model, ids, "cpu", n_batches=2, batch_size=4, seq_len=16, seed=5)
    assert pos.shape == (16,)
    gen = Q.greedy_generate(model, [1, 2, 3], 5)
    assert len(gen) == 5 and gen == Q.greedy_generate(model, [1, 2, 3], 5)
    m4 = copy.deepcopy(model)
    Q.quantize_model(m4, Q.QuantRecipe(fmt=Q.parse_format("int4-g32"), method="rtn"), None, log=None)
    assert Q.weight_bytes_per_token(m4) < 0.6 * Q.weight_bytes_per_token(copy.deepcopy(model).half())
