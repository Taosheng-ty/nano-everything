"""Tests for the vision-language tutorial (modules/02_vlm/README.md).

Run:   VLM_IMPL=reference python -m pytest modules/02_vlm/test_vlm.py -q      # grader sanity check
       VLM_IMPL=skeleton  python -m pytest modules/02_vlm/test_vlm.py -q      # your implementation
The base LM always comes from nano_everything/core/modules.py (your original). CPU, under a minute,
except the GPU-marked overfit test.
"""

from __future__ import annotations

import importlib
import math
import os

import pytest
import torch

from nano_everything.core.modules import TransformerLM

IMPL = os.environ.get("VLM_IMPL", "reference")
V = importlib.import_module(f"nano_everything.vlm.{IMPL}")

# tiny LM: d_head = 32 / 4 = 8 → 4 rotary pairs → mrope_section (1, 1, 2) by default rule? use explicit (1,1,2)
LM_CFG = dict(vocab_size=50, context_length=128, d_model=32, num_layers=2, num_heads=4, d_ff=64, rope_theta=10000.0)
P, MERGE = 4, 2  # patch 4 px, 2x2 merge → factor 8


def _cfg(**kw):
    base = dict(base_vocab_size=50, eos_id=0, patch_size=P, merge_size=MERGE, d_vit=16, vit_layers=2, vit_heads=2,
                vit_d_ff=32, mrope_section=(1, 1, 2))
    base.update(kw)
    return V.VLMConfig(**base)


def _lm(seed=0):
    torch.manual_seed(seed)
    return TransformerLM(**LM_CFG)


def _vlm(seed=0, **kw):
    """Builds a VLM around the tiny LM. NOTE: this calls §4 ``extend_vocab`` — every §5/§6 test
    that constructs a VLM therefore depends on §4 being implemented first."""
    torch.manual_seed(seed)
    lm = _lm(seed)
    cfg = _cfg(**kw)
    V.extend_vocab(lm, cfg.vocab_size)
    return V.VLM(lm, cfg).eval(), cfg


def _fake_pil(w, h, seed=0):
    from PIL import Image
    g = torch.Generator().manual_seed(seed)
    arr = torch.randint(0, 256, (h, w, 3), generator=g, dtype=torch.uint8).numpy()
    return Image.fromarray(arr)


# =========================================================================== #
# §1 preprocessing
# =========================================================================== #


@pytest.mark.parametrize("hw", [(480, 640), (1000, 30), (28, 28), (3000, 2000), (333, 777)])
def test_smart_resize_properties(hw):
    h, w = hw
    nh, nw = V.smart_resize(h, w, factor=28, min_pixels=56 * 56, max_pixels=448 * 448)
    assert nh % 28 == 0 and nw % 28 == 0
    assert 56 * 56 <= nh * nw <= 448 * 448 or min(h, w) < 28
    assert abs(math.log((nh / nw) / (h / w))) < 0.35, "aspect ratio roughly preserved"


def test_smart_resize_rejects_extreme_aspect():
    with pytest.raises(ValueError):
        V.smart_resize(10, 5000)


def test_patchify_roundtrip_and_order():
    x = torch.arange(3 * 8 * 12, dtype=torch.float32).view(3, 8, 12)
    patches, grid = V.patchify(x, P)
    assert grid == (2, 3) and patches.shape == (6, 3 * P * P)
    # patch i covers grid cell (i // gw, i % gw); check patch 4 = row 1, col 1
    expect = x[:, 4:8, 4:8].reshape(-1)
    assert torch.equal(patches[4], expect)
    assert torch.equal(V.unpatchify(patches, grid, P), x)


def test_image_processor_end_to_end():
    proc = V.ImageProcessor(patch_size=P, merge_size=MERGE, min_pixels=8 * 8, max_pixels=64 * 64)
    patches, grid = proc(_fake_pil(100, 60))
    gh, gw = grid
    assert gh % MERGE == 0 and gw % MERGE == 0
    assert patches.shape == (gh * gw, 3 * P * P)
    assert gh * gw * P * P <= 64 * 64
    assert proc.num_image_tokens(grid) == (gh // 2) * (gw // 2)
    # normalisation: a mid-grey image maps to roughly zero
    from PIL import Image
    grey = Image.new("RGB", (32, 32), (123, 117, 104))
    p2, _ = proc(grey)
    assert p2.abs().mean() < 0.05


def test_batch_helpers_match_single():
    proc = V.ImageProcessor(patch_size=P, merge_size=MERGE, min_pixels=1, max_pixels=10**9)  # no resize
    img = _fake_pil(16, 8)
    single, grid = proc(img)
    import numpy as np
    u8 = torch.from_numpy(np.asarray(img.convert("RGB"), dtype="uint8").copy())[None]
    batch, grid_b = V.patchify_batch(V.normalize_uint8_batch(u8), P)
    assert grid_b == grid
    torch.testing.assert_close(batch[0], single, rtol=1e-5, atol=1e-5)


# =========================================================================== #
# §2 ViT with 2D RoPE
# =========================================================================== #


def test_rope2d_position_ids_and_shapes():
    rope = V.VisionRotaryEmbedding2D(d_head=8)
    pos = rope.position_ids((2, 3))
    assert pos.tolist() == [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]
    cos, sin = rope((2, 3))
    assert cos.shape == (6, 4) and sin.shape == (6, 4)
    assert torch.allclose(cos ** 2 + sin ** 2, torch.ones_like(cos))


def test_rope2d_rows_then_cols():
    """First d_head/4 pairs rotate by the ROW index, the rest by the COLUMN index (not swapped)."""
    rope = V.VisionRotaryEmbedding2D(d_head=8)  # 4 pairs: 2 row pairs, 2 column pairs
    cos, sin = rope((3, 1))  # a single column → every col index is 0 → column pairs are identity
    torch.testing.assert_close(cos[:, 2:], torch.ones(3, 2))
    torch.testing.assert_close(sin[:, 2:], torch.zeros(3, 2))
    assert not torch.allclose(cos[1, :2], torch.ones(2)), "row pairs must rotate with the row index"
    cos, sin = rope((1, 3))  # a single row → row pairs are identity, column pairs rotate
    torch.testing.assert_close(cos[:, :2], torch.ones(3, 2))
    torch.testing.assert_close(sin[:, :2], torch.zeros(3, 2))
    assert not torch.allclose(cos[1, 2:], torch.ones(2))


def test_rope2d_is_relative():
    """q·k after rotation depends only on the (Δrow, Δcol) offset, not absolute location."""
    rope = V.VisionRotaryEmbedding2D(d_head=16)
    cos, sin = rope((5, 5))
    torch.manual_seed(0)
    q, k = torch.randn(16), torch.randn(16)

    def score(i, j):
        qi = V.rotate_interleaved(q, cos[i], sin[i])
        kj = V.rotate_interleaved(k, cos[j], sin[j])
        return float(qi @ kj)

    idx = lambda r, c: r * 5 + c  # noqa: E731
    a = score(idx(0, 0), idx(1, 2))
    b = score(idx(2, 1), idx(3, 3))  # same offset (+1, +2)
    c = score(idx(0, 0), idx(2, 1))  # different offset
    assert abs(a - b) < 1e-5 and abs(a - c) > 1e-3


def test_rotate_interleaved_matches_modules_rope():
    """Our rotation helper with the LM's tables == the LM's RotaryPositionalEmbedding."""
    from nano_everything.core.modules import RotaryPositionalEmbedding
    rope = RotaryPositionalEmbedding(theta=10000.0, d_k=8, max_seq_len=32)
    x = torch.randn(2, 3, 10, 8)
    pos = torch.arange(10)
    ref = rope(x, pos)
    got = V.rotate_interleaved(x, rope.cos_cached[pos], rope.sin_cached[pos])
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)


def test_vit_shapes_and_bidirectional_permutation_equivariance():
    torch.manual_seed(0)
    vit = V.VisionTransformer(patch_size=P, d_model=16, num_layers=2, num_heads=2, d_ff=32).eval()
    grid = (2, 4)
    x = torch.randn(3, 8, 3 * P * P)
    out, inter = vit(x, grid)
    assert out.shape == (3, 8, 16) and len(inter) == 2 and inter[0].shape == (3, 8, 16)
    # Bidirectional + RoPE-only positions: permuting patches together with their positions
    # permutes the outputs. Emulate by permuting rows and feeding matching cos/sin manually.
    perm = torch.randperm(8)
    cos, sin = vit.rope(grid)
    h = vit.patch_embed(x)
    y_full = h
    for blk in vit.blocks:
        y_full = blk(y_full, cos, sin)
    y_perm = h[:, perm]
    for blk in vit.blocks:
        y_perm = blk(y_perm, cos[perm], sin[perm])
    torch.testing.assert_close(y_perm, y_full[:, perm], rtol=1e-4, atol=1e-5)
    # and WITHOUT permuting positions the output changes (position matters)
    y_noperm = h[:, perm]
    for blk in vit.blocks:
        y_noperm = blk(y_noperm, cos, sin)
    assert not torch.allclose(y_noperm, y_full[:, perm], atol=1e-3)


def _rope_tables_at(rope, pos):
    """cos/sin for arbitrary integer (row, col) positions, using the module's own inv_freq."""
    pos = pos.float()
    ang = torch.cat([pos[:, 0:1] * rope.inv_freq, pos[:, 1:2] * rope.inv_freq], dim=-1)
    return ang.cos(), ang.sin()


def test_vision_block_is_translation_invariant():
    """Shifting every patch by the same (Δrow, Δcol) leaves the block output unchanged: RoPE is
    relative and must be applied to q and k only (rotating v would break this)."""
    torch.manual_seed(0)
    blk = V.VisionBlock(d_model=16, num_heads=2, d_ff=32).eval()
    rope = V.VisionRotaryEmbedding2D(d_head=8)
    grid = (3, 4)
    x = torch.randn(2, 12, 16)
    pos = rope.position_ids(grid)
    y0 = blk(x, *_rope_tables_at(rope, pos))
    y1 = blk(x, *_rope_tables_at(rope, pos + torch.tensor([7, 3])))
    torch.testing.assert_close(y1, y0, rtol=1e-4, atol=1e-5)
    # a non-uniform shift (stretching the grid) is NOT a translation and must change the output
    y2 = blk(x, *_rope_tables_at(rope, pos * 2))
    assert not torch.allclose(y2, y0, atol=1e-3)


def test_vision_block_matches_transformer_block_with_identity_rotation():
    """With the identity rotation (cos=1, sin=0) and the same weights, the VisionBlock equals the
    base ``TransformerBlock(rope=None)`` at the LAST position (the only one where causal attention
    already sees everything) and differs at the first (bidirectional sees the future)."""
    from nano_everything.core.modules import TransformerBlock
    torch.manual_seed(0)
    vb = V.VisionBlock(d_model=16, num_heads=2, d_ff=32).eval()
    tb = TransformerBlock(d_model=16, num_heads=2, d_ff=32, rope=None).eval()
    sd = {k.replace("q_proj", "attn.q_proj").replace("k_proj", "attn.k_proj").replace("v_proj", "attn.v_proj")
          .replace("output_proj", "attn.output_proj"): v for k, v in vb.state_dict().items()}
    tb.load_state_dict(sd)
    x = torch.randn(2, 6, 16)
    cos, sin = torch.ones(6, 4), torch.zeros(6, 4)
    y_vit, y_tb = vb(x, cos, sin), tb(x)
    torch.testing.assert_close(y_vit[:, -1], y_tb[:, -1], rtol=1e-5, atol=1e-6)
    assert not torch.allclose(y_vit[:, 0], y_tb[:, 0], atol=1e-4), "ViT attention must be bidirectional"


# =========================================================================== #
# §3 merger
# =========================================================================== #


def test_merge_groups_collects_2x2_neighbours():
    gh, gw = 4, 6
    x = torch.arange(gh * gw).float().view(1, gh * gw, 1)
    m = V.merge_groups(x, (gh, gw), 2)
    assert m.shape == (1, (gh // 2) * (gw // 2), 4)
    # merged cell (0, 1) = patches at rows 0-1, cols 2-3 → raster ids 2, 3, 8, 9
    assert m[0, 1].tolist() == [2.0, 3.0, 8.0, 9.0]
    assert m[0, 3].tolist() == [12.0, 13.0, 18.0, 19.0]  # cell (1, 0)


def test_patch_merger_shapes():
    torch.manual_seed(0)
    pm = V.PatchMerger(d_vit=16, d_model=32, merge=2)
    x = torch.randn(2, 4 * 6, 16)
    assert pm(x, (4, 6)).shape == (2, 6, 32)


def test_patch_merger_exact_with_identity_weights():
    """fc1 = I, fc2 = [I | 0] → output = silu(merge(rmsnorm(x)))[..., :d_model]: pins the RMSNorm
    (per patch, before merging), the SiLU, and the 2x2 neighbourhood order."""
    from nano_everything.core.modules import RMSNorm
    torch.manual_seed(0)
    pm = V.PatchMerger(d_vit=8, d_model=12, merge=2)
    with torch.no_grad():
        pm.fc1.weight.copy_(torch.eye(32))
        pm.fc2.weight.copy_(torch.eye(32)[:12])
        pm.ln.weight.copy_(torch.linspace(0.5, 1.5, 8))
    x = torch.randn(2, 2 * 4, 8) * 3
    normed = RMSNorm(8)(x) * torch.linspace(0.5, 1.5, 8)  # the merger's own norm gain
    gh, gw = 2, 4
    cells = []
    for r in range(gh // 2):
        for c in range(gw // 2):
            ids = [(2 * r + dr) * gw + (2 * c + dc) for dr in (0, 1) for dc in (0, 1)]
            cells.append(normed[:, ids].reshape(2, -1))
    expected = torch.nn.functional.silu(torch.stack(cells, dim=1))[..., :12]
    torch.testing.assert_close(pm(x, (gh, gw)), expected, rtol=1e-5, atol=1e-6)


# =========================================================================== #
# §4 interleaving
# =========================================================================== #


def test_extend_vocab_preserves_text_logits():
    lm = _lm(0)
    ids = torch.randint(0, 50, (2, 9))
    ref = lm(ids)
    V.extend_vocab(lm, 53)
    assert lm.token_embeddings.weight.shape == (53, 32) and lm.lm_head.weight.shape == (53, 32)
    got = lm(ids)
    torch.testing.assert_close(got[..., :50], ref, rtol=1e-5, atol=1e-6)


def test_build_caption_example_layout_and_labels():
    cfg = _cfg()
    ids, labels = V.build_caption_example([7, 8, 9], num_image_tokens=4, cfg=cfg)
    assert ids == [cfg.vision_start_id] + [cfg.image_pad_id] * 4 + [cfg.vision_end_id, 7, 8, 9, cfg.eos_id]
    assert labels == [V.IGNORE_INDEX] * 6 + [7, 8, 9, cfg.eos_id]
    ids2, labels2 = V.build_caption_example([7], 2, cfg, prompt_ids=[5, 6])
    assert ids2[4:6] == [5, 6] and labels2[:6] == [V.IGNORE_INDEX] * 6 and labels2[6:] == [7, cfg.eos_id]


def test_scatter_image_embeds_places_rows_in_order():
    cfg = _cfg()
    ids = torch.tensor([[1, cfg.image_pad_id, cfg.image_pad_id, 2], [cfg.image_pad_id, 3, cfg.image_pad_id, 4]])
    text = torch.zeros(2, 4, 3)
    img = torch.arange(1, 13).float().view(2, 2, 3)  # row b, token j
    out = V.scatter_image_embeds(text, ids, img, cfg.image_pad_id)
    assert torch.equal(out[0, 1], img[0, 0]) and torch.equal(out[0, 2], img[0, 1])
    assert torch.equal(out[1, 0], img[1, 0]) and torch.equal(out[1, 2], img[1, 1])
    assert torch.equal(out[0, 0], torch.zeros(3)) and torch.equal(out[1, 3], torch.zeros(3))
    assert torch.equal(text, torch.zeros(2, 4, 3)), "must not modify the input"
    with pytest.raises(AssertionError):
        V.scatter_image_embeds(text, ids, img[:, :1], cfg.image_pad_id)


def test_loss_ignores_image_and_prefix_positions():
    vlm, cfg = _vlm()
    ids, labels = V.build_caption_example([7, 8, 9], num_image_tokens=2, cfg=cfg)
    labels_t = torch.tensor([labels])
    logits = torch.randn(1, len(ids), cfg.vocab_size)
    loss = V.VLM.loss(logits, labels_t)
    # ids = [vs, pad, pad, ve, 7, 8, 9, eos]: positions 3..6 predict labels 4..7 (= 7, 8, 9, eos)
    lp = torch.log_softmax(logits[0, 3:7], -1)
    expect = -(lp[0, 7] + lp[1, 8] + lp[2, 9] + lp[3, cfg.eos_id]) / 4
    torch.testing.assert_close(loss, expect)


# =========================================================================== #
# §5 M-RoPE
# =========================================================================== #


def test_mrope_position_ids_layout():
    cfg = _cfg()
    # <vs> 6 pads (merged grid 2x3) <ve> t t
    ids = torch.tensor([cfg.vision_start_id] + [cfg.image_pad_id] * 6 + [cfg.vision_end_id, 5, 6])
    pos = V.get_mrope_position_ids(ids, [(2, 3)], cfg)
    assert pos.shape == (3, 10)
    assert pos[:, 0].tolist() == [0, 0, 0]
    assert pos[0, 1:7].tolist() == [1] * 6                      # temporal constant
    assert pos[1, 1:7].tolist() == [1, 1, 1, 2, 2, 2]           # height
    assert pos[2, 1:7].tolist() == [1, 2, 3, 1, 2, 3]           # width
    assert pos[:, 7].tolist() == [4, 4, 4]                      # 1 + max(2, 3) = 4
    assert pos[:, 8].tolist() == [5, 5, 5] and pos[:, 9].tolist() == [6, 6, 6]


def test_mrope_text_only_is_arange_and_equals_1d_rope():
    vlm, cfg = _vlm()
    ids = torch.randint(0, 50, (1, 11))
    pos = vlm.position_ids_for(ids, None)
    assert torch.equal(pos[0], torch.arange(11).repeat(3, 1))
    cos, sin = vlm.mrope(pos)
    rope = vlm.lm.layers[0].attn.rope
    assert torch.equal(cos[0], rope.cos_cached[:11]) and torch.equal(sin[0], rope.sin_cached[:11])


def test_vlm_text_only_matches_plain_lm_exactly():
    """With no image, the VLM forward must reproduce TransformerLM.forward bit-for-bit."""
    vlm, cfg = _vlm()
    ids = torch.randint(0, 50, (2, 13))
    ref = vlm.lm(ids)
    got = vlm(ids)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)


def test_mrope_sections_cover_table():
    vlm, cfg = _vlm()
    pos = torch.tensor([[[0, 0], [3, 3], [5, 5]]])  # (B=1, 3, T=2)
    cos, _ = vlm.mrope(pos)
    rope = vlm.lm.layers[0].attn.rope
    # column 0 (temporal section) from rows 0/0, column 1 (height) from rows 3/3, cols 2-3 (width) from 5/5
    assert torch.equal(cos[0, :, 0], rope.cos_cached[[0, 0], 0])
    assert torch.equal(cos[0, :, 1], rope.cos_cached[[3, 3], 1])
    assert torch.equal(cos[0, :, 2:], rope.cos_cached[[5, 5], 2:])


# =========================================================================== #
# §4–§6 VLM forward
# =========================================================================== #


def test_vlm_forward_shapes_and_image_dependence():
    vlm, cfg = _vlm()
    grid = (4, 4)  # 16 patches → 4 image tokens
    patches = torch.randn(2, 16, 3 * P * P)
    ids, _ = V.build_caption_example([7, 8], num_image_tokens=4, cfg=cfg)
    ids_t = torch.tensor([ids] * 2)
    out = vlm(ids_t, patches, grid)
    assert out.shape == (2, len(ids), cfg.vocab_size)
    out2 = vlm(ids_t, torch.randn(2, 16, 3 * P * P), grid)
    assert not torch.allclose(out[:, 6:], out2[:, 6:]), "caption logits must depend on the image"
    # the <|vision_start|> position precedes the image: causal → identical logits
    torch.testing.assert_close(out[:, 0], out2[:, 0])


def test_deepstack_changes_output_only_when_enabled():
    vlm0, cfg0 = _vlm(seed=3)
    vlm1, cfg1 = _vlm(seed=3, deepstack_vit_layers=(0,), deepstack_lm_layers=(0,))
    assert len(vlm1.deepstack_mergers) == 1
    grid = (4, 4)
    patches = torch.randn(1, 16, 3 * P * P)
    ids, _ = V.build_caption_example([7, 8], 4, cfg0)
    ids_t = torch.tensor([ids])
    a, b = vlm0(ids_t, patches, grid), vlm1(ids_t, patches, grid)
    assert a.shape == b.shape and not torch.allclose(a, b)
    # the image is injected at image positions only: <|vision_start|> (position 0) is causally
    # before every image token, so its logits must be identical
    torch.testing.assert_close(a[:, 0], b[:, 0])
    # zeroing the deepstack merger's output projection recovers the plain model
    with torch.no_grad():
        vlm1.deepstack_mergers[0].fc2.weight.zero_()
    torch.testing.assert_close(vlm1(ids_t, patches, grid), a, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("lm_layer", [0, 1])
def test_deepstack_injection_point_is_after_the_block_residual(lm_layer):
    """deep[k] is added to the hidden state at the image positions AFTER LM layer
    ``deepstack_lm_layers[k]`` (after its FFN residual, before the next layer's ln1 / ln_final),
    and nowhere else. Checked exactly by tapping the hidden states with hooks."""
    vlm0, cfg0 = _vlm(seed=3)
    vlm1, cfg1 = _vlm(seed=3, deepstack_vit_layers=(1,), deepstack_lm_layers=(lm_layer,))
    grid = (4, 4)
    patches = torch.randn(1, 16, 3 * P * P)
    ids, _ = V.build_caption_example([7, 8], 4, cfg0)
    ids_t = torch.tensor([ids])
    img_mask = ids_t == cfg0.image_pad_id

    # the module whose INPUT is the hidden state right after LM layer `lm_layer`
    def tap(vlm):
        return vlm.lm.layers[lm_layer + 1].ln1 if lm_layer + 1 < len(vlm.lm.layers) else vlm.lm.ln_final
    seen = {}
    h0 = tap(vlm0).register_forward_pre_hook(lambda m, inp: seen.__setitem__("plain", inp[0].clone()))
    h1 = tap(vlm1).register_forward_pre_hook(lambda m, inp: seen.__setitem__("deep", inp[0].clone()))
    vlm0(ids_t, patches, grid)
    vlm1(ids_t, patches, grid)
    h0.remove(), h1.remove()
    _, inter = vlm1.vit(patches, grid)
    deep = vlm1.deepstack_mergers[0](inter[1], grid)  # (1, 4, d_model)
    expected = seen["plain"].clone()
    expected[img_mask] += deep.reshape(-1, deep.shape[-1])
    torch.testing.assert_close(seen["deep"], expected, rtol=1e-5, atol=1e-6)


def test_generate_returns_token_lists_and_strips_eos():
    vlm, cfg = _vlm()
    grid = (4, 4)
    patches = torch.randn(3, 16, 3 * P * P)
    outs = vlm.generate(patches, grid, max_new_tokens=6)
    assert len(outs) == 3 and all(len(o) <= 6 for o in outs)
    assert all(cfg.eos_id not in o for o in outs)
    # forcing eos: lm_head bias-free, so zero the head → argmax 0 == eos → empty captions
    with torch.no_grad():
        vlm.lm.lm_head.weight.zero_()
    assert vlm.generate(patches, grid, max_new_tokens=6) == [[], [], []]


# =========================================================================== #
# §7 metrics
# =========================================================================== #


def test_corpus_bleu_basics():
    hyp = [["a", "dog", "runs", "fast"]]
    refs = [[["a", "dog", "runs", "fast"], ["the", "dog", "is", "running"]]]
    r = V.corpus_bleu(hyp, refs)
    assert abs(r["bleu4"] - 1.0) < 1e-9 and abs(r["bleu1"] - 1.0) < 1e-9
    r2 = V.corpus_bleu([["dog", "dog", "dog"]], [[["a", "dog"]]])
    assert r2["precisions"][0] == pytest.approx(1 / 3)  # clipped unigram count
    assert r2["bleu4"] == 0.0
    r3 = V.corpus_bleu([["a"]], [[["a", "dog", "runs"]]])
    assert r3["bp"] < 1.0, "short hypotheses are penalised"
    # brevity penalty uses the reference length CLOSEST to the hypothesis, not the shortest:
    # hyp 4 vs refs of length 5 and 1 → closest is 5 → penalised (shortest-ref would give bp 1)
    r4 = V.corpus_bleu([["a", "b", "c", "d"]], [[["x"] * 5, ["x"] * 1]])
    assert r4["bp"] == pytest.approx(math.exp(1 - 5 / 4))
    r5 = V.corpus_bleu([["a", "b", "c", "d"]], [[["x"] * 5, ["x"] * 3]])
    assert r5["bp"] == pytest.approx(1.0)  # closest is 3 < 4 → no penalty
    assert V.simple_word_tokens("A Dog, runs FAST!") == ["a", "dog", "runs", "fast"]


# =========================================================================== #
# GPU: the pipeline can fit a handful of examples
# =========================================================================== #


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_overfit_tiny_batch_on_gpu():
    torch.manual_seed(0)
    dev = "cuda"
    lm = TransformerLM(**LM_CFG)
    cfg = _cfg()
    V.extend_vocab(lm, cfg.vocab_size)
    vlm = V.VLM(lm, cfg).to(dev).train()
    grid = (8, 8)
    patches = torch.randn(4, 64, 3 * P * P, device=dev)
    caps = [[7, 8, 9], [10, 11], [12, 13, 14, 15], [16]]
    rows = [V.build_caption_example(c, 16, cfg) for c in caps]
    T = max(len(r[0]) for r in rows)
    ids = torch.tensor([r[0] + [cfg.eos_id] * (T - len(r[0])) for r in rows], device=dev)
    labels = torch.tensor([r[1] + [V.IGNORE_INDEX] * (T - len(r[1])) for r in rows], device=dev)
    opt = torch.optim.AdamW(vlm.parameters(), lr=3e-3)
    first = None
    for step in range(150):
        loss = V.VLM.loss(vlm(ids, patches, grid), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or loss.item()
    assert loss.item() < 0.05 * first, (first, loss.item())
    vlm.eval()
    outs = vlm.generate(patches, grid, max_new_tokens=6)
    assert outs == caps, outs
