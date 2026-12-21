"""Tests for the omni-modal tutorial (modules/10_omni/README.md).

Run:   OMNI_IMPL=reference python -m pytest modules/10_omni/test_omni.py -q      # grader sanity check
       OMNI_IMPL=skeleton  python -m pytest modules/10_omni/test_omni.py -q      # your implementation
The base LM always comes from nano_everything/core/modules.py; the vision encoder and the speech
blocks come from the Module 2 / Module 6 reference solutions. CPU, under a minute, except
the GPU-marked overfit test.
"""

from __future__ import annotations

import importlib
import math
import os

import pytest
import torch

from nano_everything.speech import reference as S
from nano_everything.vlm import reference as V
from nano_everything.core.modules import TransformerLM

IMPL = os.environ.get("OMNI_IMPL", "reference")
OM = importlib.import_module(f"nano_everything.omni.{IMPL}")

# tiny LM: d_head = 32 / 4 = 8 → 4 rotary pairs → explicit mrope_section (1, 1, 2)
LM_CFG = dict(vocab_size=50, context_length=64, d_model=32, num_layers=2, num_heads=4, d_ff=64, rope_theta=10000.0)
P = 4            # ViT patch size; 2x2 merge
N_MELS = 8


def _cfg(**kw):
    base = dict(base_vocab_size=50, eos_id=0, patch_size=P, merge_size=2, d_vit=16, vit_layers=2, vit_heads=2, vit_d_ff=32,
                n_mels=N_MELS, d_audio=16, audio_layers=2, audio_heads=2, audio_d_ff=32, mrope_section=(1, 1, 2),
                max_positions=128)
    base.update(kw)
    return OM.OmniConfig(**base)


def _lm(seed=0):
    torch.manual_seed(seed)
    return TransformerLM(**LM_CFG)


def _model(seed=0, **kw):
    """Builds an OmniModel around the tiny LM (calls Module 2's ``extend_vocab`` and your ``extend_rope``)."""
    torch.manual_seed(seed)
    lm = _lm(seed)
    cfg = _cfg(**kw)
    V.extend_vocab(lm, cfg.vocab_size)
    return OM.OmniModel(lm, cfg).eval(), cfg


def _pad_rows(rows, cfg):
    T = max(len(r[0]) for r in rows)
    ids = torch.tensor([r[0] + [cfg.eos_id] * (T - len(r[0])) for r in rows])
    labels = torch.tensor([r[1] + [V.IGNORE_INDEX] * (T - len(r[1])) for r in rows])
    return ids, labels


# =========================================================================== #
# §1 audio encoder
# =========================================================================== #


def test_log_mel_frames_rate_and_token_count():
    """1 s of 16 kHz audio → 101 mel frames (1 + N/160) → 26 audio tokens; the token rate is 25 Hz."""
    wav = torch.randn(1, 16000) * 0.1
    mel = OM.log_mel_frames(wav, 16000)
    assert mel.shape == (1, 101, 80)
    assert OM.audio_token_count(101) == 26
    # exact oracle for the front end: Module 6's log-mel, transposed
    ref = S.log_mel_spectrogram(wav, 16000, 400, 160, 80).transpose(1, 2)
    torch.testing.assert_close(mel, ref)
    # a 44.1 kHz file is resampled first; 2 s → 201 frames
    wav44 = torch.randn(1, 88200) * 0.1
    assert OM.log_mel_frames(wav44, 44100).shape[1] == 201
    for T in (1, 2, 3, 4, 5, 100, 101, 657, 1010):
        assert OM.audio_token_count(T) == math.ceil(math.ceil(T / 2) / 2)


@pytest.mark.parametrize("T", [1, 2, 3, 4, 7, 8, 9, 100, 101])
def test_audio_stem_out_length_matches_the_convs(T):
    torch.manual_seed(0)
    stem = OM.AudioStem(N_MELS, 16)
    y = stem(torch.randn(2, T, N_MELS))
    assert y.shape == (2, math.ceil(math.ceil(T / 2) / 2), 16)
    assert int(stem.out_length(torch.tensor([T]))) == y.shape[1]


def test_audio_stem_is_module6_conv_subsample_plus_masking():
    """Pin the stem: Module 6's ``ConvSubsample`` (Conv2d k3 s2 p1 → SiLU, twice, channels×bins → Linear)
    with identical weights gives identical output when nothing is padded."""
    torch.manual_seed(0)
    stem = OM.AudioStem(N_MELS, 16)
    ref = S.ConvSubsample(N_MELS, 16)
    ref.load_state_dict({k.replace("stem.", "", 1): v for k, v in stem.state_dict().items()})
    x = torch.randn(2, 12, N_MELS)
    torch.testing.assert_close(stem(x), ref(x))
    torch.testing.assert_close(stem(x, torch.tensor([12, 12])), ref(x))
    assert int(stem.out_length(torch.tensor([12]))) == int(S.ConvSubsample.out_length(torch.tensor([12])))


def test_audio_encoder_shapes_padding_invariance_and_bidirectional():
    torch.manual_seed(0)
    enc = OM.AudioEncoder(N_MELS, 16, 2, 2, 32, d_out=24).eval()
    a = torch.randn(1, 37, N_MELS)                      # 37 is not a multiple of 4: the stem's last frame straddles the padding
    b = torch.randn(1, 97, N_MELS)
    alone, n_alone = enc(a, torch.tensor([37]))
    assert alone.shape == (1, 10, 24) and n_alone.tolist() == [10]
    batch = torch.full((2, 97, N_MELS), 0.7)             # padding value is arbitrary (normalised silence is not zero)
    batch[0, :37], batch[1] = a[0], b[0]
    out, n = enc(batch, torch.tensor([37, 97]))
    assert out.shape == (2, 25, 24) and n.tolist() == [10, 25]
    # the padded row equals the clip encoded alone over its valid frames: key-padding mask in the
    # blocks AND zeroing of padded frames inside the conv stem (a conv bias turns padding into signal)
    torch.testing.assert_close(out[0, :10], alone[0], rtol=1e-4, atol=1e-5)
    # bidirectional: changing a LATE frame changes an EARLY output
    b2 = b.clone()
    b2[0, 90:] += 3.0
    out2, _ = enc(b2, torch.tensor([97]))
    full, _ = enc(b, torch.tensor([97]))
    assert not torch.allclose(out2[0, :3], full[0, :3], atol=1e-4)


def test_audio_encoder_loads_module6_asr():
    torch.manual_seed(0)
    asr = S.ASRModel(n_mels=N_MELS, vocab_size=5, d_model=16, num_layers=2, num_heads=2, d_ff=32)
    enc = OM.AudioEncoder(N_MELS, 16, 2, 2, 32, d_out=24)
    before_proj = enc.proj.weight.clone()
    copied = enc.load_asr(asr.state_dict())
    n_tensors = sum(1 for k in asr.state_dict() if not k.startswith("head."))
    assert copied == n_tensors
    for k, v in asr.state_dict().items():
        if not k.startswith("head."):
            assert torch.equal(enc.state_dict()[k.replace("subsample.", "stem.", 1)], v), k
    assert torch.equal(enc.proj.weight, before_proj), "the projector into the LM is not part of the ASR init"
    # the encoder minus its projector IS the ASR encoder: same features before the CTC head
    x = torch.randn(2, 40, N_MELS)
    lengths = torch.tensor([40, 40])
    asr.eval(), enc.eval()
    h = enc.stem(x, lengths)
    mask = S.padding_mask(enc.stem.out_length(lengths), h.shape[1])
    for blk in enc.blocks:
        h = blk(h, mask)
    ref = asr.subsample(x)
    for blk in asr.blocks:
        ref = blk(ref, mask)
    torch.testing.assert_close(enc.ln_final(h), asr.ln_final(ref), rtol=1e-5, atol=1e-6)
    bad = S.ASRModel(n_mels=N_MELS, vocab_size=5, d_model=32, num_layers=2, num_heads=2, d_ff=32)
    with pytest.raises(ValueError):
        enc.load_asr(bad.state_dict())


# =========================================================================== #
# §2 interleaving
# =========================================================================== #


def test_special_ids_follow_module2_and_vocab_size():
    cfg = _cfg()
    assert (cfg.vision_start_id, cfg.image_pad_id, cfg.vision_end_id) == (50, 51, 52)
    assert (cfg.audio_start_id, cfg.audio_pad_id, cfg.audio_end_id) == (53, 54, 55)
    assert cfg.vocab_size == 56 and len(OM.SPECIAL_TOKENS) == 6


def test_build_omni_example_layout_and_labels():
    cfg = _cfg()
    ids, labels = OM.build_omni_example(cfg, prompt_ids=[5, 6], target_ids=[7, 8, 9], num_audio_tokens=3, num_image_tokens=4)
    assert ids == ([cfg.audio_start_id] + [cfg.audio_pad_id] * 3 + [cfg.audio_end_id]
                   + [cfg.vision_start_id] + [cfg.image_pad_id] * 4 + [cfg.vision_end_id] + [5, 6, 7, 8, 9, cfg.eos_id])
    assert labels == [V.IGNORE_INDEX] * 13 + [7, 8, 9, cfg.eos_id]
    # a modality with zero tokens has no boundary pair
    ids_a, lab_a = OM.build_omni_example(cfg, [5], [7], num_audio_tokens=2)
    assert ids_a == [cfg.audio_start_id, cfg.audio_pad_id, cfg.audio_pad_id, cfg.audio_end_id, 5, 7, cfg.eos_id]
    ids_i, _ = OM.build_omni_example(cfg, [5], [7], num_image_tokens=1)
    assert ids_i == [cfg.vision_start_id, cfg.image_pad_id, cfg.vision_end_id, 5, 7, cfg.eos_id]
    ids_t, lab_t = OM.build_omni_example(cfg, [5], [7])
    assert ids_t == [5, 7, cfg.eos_id] and lab_t == [V.IGNORE_INDEX, 7, cfg.eos_id]
    assert OM.build_prefix(cfg, [5, 6], 2, 1) == ids_a[:4] + ids_i[:3] + [5, 6]


def test_scatter_audio_embeds_variable_lengths_in_order():
    cfg = _cfg()
    pad = cfg.audio_pad_id
    ids = torch.tensor([[1, pad, pad, pad, 2], [pad, pad, 3, 4, 5]])
    text = torch.zeros(2, 5, 3)
    aud = torch.arange(1, 25).float().view(2, 4, 3)          # (B, T'=4, d): row 0 uses 3 frames, row 1 uses 2
    out = OM.scatter_audio_embeds(text, ids, aud, torch.tensor([3, 2]), pad)
    assert torch.equal(out[0, 1:4], aud[0, :3]) and torch.equal(out[1, :2], aud[1, :2])
    assert torch.equal(out[0, 0], torch.zeros(3)) and torch.equal(out[0, 4], torch.zeros(3)) and torch.equal(out[1, 2:], torch.zeros(3, 3))
    assert torch.equal(text, torch.zeros(2, 5, 3)), "must not modify the input"
    with pytest.raises(AssertionError):
        OM.scatter_audio_embeds(text, ids, aud, torch.tensor([3, 3]), pad)    # row 1 has only 2 pads


# =========================================================================== #
# §3 TMRoPE
# =========================================================================== #


def test_tmrope_text_only_is_arange_and_equals_1d_rope():
    model, cfg = _model()
    ids = torch.randint(0, 50, (1, 11))
    pos = model.position_ids_for(ids, None)
    assert torch.equal(pos[0], torch.arange(11).repeat(3, 1))
    cos, sin = model.mrope(pos)
    rope = model.lm.layers[0].attn.rope
    assert torch.equal(cos[0], rope.cos_cached[:11]) and torch.equal(sin[0], rope.sin_cached[:11])


def test_tmrope_image_matches_module2_mrope_exactly():
    """An image-only sequence must give Module 2's M-RoPE ids (exact oracle)."""
    cfg = _cfg()
    vcfg = V.VLMConfig(base_vocab_size=50, eos_id=0, patch_size=P, merge_size=2, mrope_section=(1, 1, 2))
    for grid in [(2, 3), (3, 2), (1, 4), (4, 4)]:
        n = grid[0] * grid[1]
        ids = torch.tensor([3, cfg.vision_start_id] + [cfg.image_pad_id] * n + [cfg.vision_end_id, 5, 6, 7])
        got = OM.get_tmrope_position_ids(ids, cfg, [grid])
        ref = V.get_mrope_position_ids(ids, [grid], vcfg)
        assert torch.equal(got, ref), grid


def test_tmrope_audio_advances_one_tick_per_token_and_text_resumes():
    cfg = _cfg()
    # <as> 5 audio tokens <ae> t t
    ids = torch.tensor([cfg.audio_start_id] + [cfg.audio_pad_id] * 5 + [cfg.audio_end_id, 5, 6])
    pos = OM.get_tmrope_position_ids(ids, cfg)
    assert pos.shape == (3, 9)
    assert pos[:, 0].tolist() == [0, 0, 0]
    for s in range(3):
        assert pos[s, 1:6].tolist() == [1, 2, 3, 4, 5], "audio: all three streams advance with the 40 ms clock"
    assert pos[:, 6].tolist() == [6, 6, 6] and pos[:, 7].tolist() == [7, 7, 7] and pos[:, 8].tolist() == [8, 8, 8]


def test_tmrope_mixed_audio_image_text_counter():
    cfg = _cfg()
    ids = torch.tensor([9, cfg.audio_start_id] + [cfg.audio_pad_id] * 3 + [cfg.audio_end_id, cfg.vision_start_id]
                       + [cfg.image_pad_id] * 6 + [cfg.vision_end_id, 5])
    pos = OM.get_tmrope_position_ids(ids, cfg, [(2, 3)])
    #   9  <as>  a a a  <ae> <vs>  img(2x3)  <ve>  5
    #   0   1    2 3 4   5    6    t=7       10    11
    assert pos[0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 7, 7, 7, 10, 11]
    assert pos[1].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 8, 8, 8, 10, 11]
    assert pos[2].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 7, 8, 9, 10, 11]
    segs = OM.segments_from_ids(ids, cfg, [(2, 3)])
    assert [(s.kind, s.num_tokens()) for s in segs] == [("text", 2), ("audio", 3), ("text", 2), ("image", 6), ("text", 2)]


def test_tmrope_video_frame_and_audio_token_at_same_time_share_temporal_id():
    """The TMRoPE promise: a video frame at wall-clock time t and the audio token covering t get the
    same temporal id. Checked for a video with audio (interleaved in 2 s chunks) at 5 fps and 25 fps,
    with the text afterwards resuming from max + 1."""
    tps = 25
    for fps, frames in [(5, 12), (25, 60)]:
        n_audio = 60                                   # 2.4 s of audio at 25 Hz
        segs = [OM.Segment("text", n=3), OM.Segment("av", n=n_audio, frames=frames, fps=fps, grid=(2, 2)), OM.Segment("text", n=2)]
        pos = OM.tmrope_position_ids(segs, tps)
        layout = OM.av_chunk_layout(n_audio, frames, fps, tps)
        assert len(layout) == n_audio + frames and pos.shape[1] == 3 + n_audio + 4 * frames + 2
        # walk the av segment and collect temporal ids per frame / per audio token
        t_frame, t_audio, p = {}, {}, 3
        for kind, idx in layout:
            if kind == "video":
                t_frame[idx] = pos[0, p].item()
                # spatial ids: base + row / col inside the 2x2 grid
                assert pos[1, p:p + 4].tolist() == [3, 3, 4, 4] and pos[2, p:p + 4].tolist() == [3, 4, 3, 4]
                p += 4
            else:
                t_audio[idx] = pos[0, p].item()
                assert pos[1, p] == pos[0, p] == pos[2, p]
                p += 1
        for k in range(frames):
            t_sec = k / fps
            i = int(round(t_sec * tps))             # the audio token that starts at the same instant
            assert t_frame[k] == t_audio[i] == 3 + i, (fps, k)
        assert pos[:, -2].tolist() == [3 + n_audio] * 3 and pos[:, -1].tolist() == [4 + n_audio] * 3


def test_av_chunk_layout_is_video_then_audio_per_two_seconds():
    layout = OM.av_chunk_layout(num_audio_tokens=6, frames=4, fps=1.0, tokens_per_second=2, chunk_seconds=2.0)
    assert layout == [("video", 0), ("video", 1), ("audio", 0), ("audio", 1), ("audio", 2), ("audio", 3),
                      ("video", 2), ("video", 3), ("audio", 4), ("audio", 5)]


def test_extend_rope_keeps_old_rows_and_lm_output():
    lm = _lm(0)
    old = lm.layers[0].attn.rope
    old_cos = old.cos_cached.clone()
    ids = torch.randint(0, 50, (2, 9))
    ref = lm(ids)
    new = OM.extend_rope(lm, 300)
    assert new.cos_cached.shape[0] >= 300 and all(layer.attn.rope is new for layer in lm.layers)
    torch.testing.assert_close(new.cos_cached[:old_cos.shape[0]], old_cos, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(lm(ids), ref, rtol=1e-6, atol=1e-6)
    assert OM.extend_rope(lm, 100) is new, "already long enough → no-op"


# =========================================================================== #
# §4 the model
# =========================================================================== #


def test_omni_text_only_matches_plain_lm_exactly():
    model, cfg = _model()
    ids = torch.randint(0, 50, (2, 13))
    torch.testing.assert_close(model(ids), model.lm(ids), rtol=1e-5, atol=1e-6)


def test_omni_forward_shapes_and_modality_dependence():
    model, cfg = _model()
    grid = (4, 4)
    patches = torch.randn(2, 16, 3 * P * P)
    mels = torch.randn(2, 20, N_MELS)
    lens = torch.tensor([20, 13])                                   # 5 and 4 audio tokens
    rows = [OM.build_omni_example(cfg, [5, 6], [7, 8], OM.audio_token_count(int(n)), 4) for n in lens]
    ids, labels = _pad_rows(rows, cfg)
    out = model(ids, patches, grid, mels, lens)
    assert out.shape == (2, ids.shape[1], cfg.vocab_size)
    # changing the audio changes everything after <|audio_start|>, not the logits AT it (causal)
    out_a = model(ids, patches, grid, torch.randn(2, 20, N_MELS), lens)
    torch.testing.assert_close(out_a[:, 0], out[:, 0])
    assert not torch.allclose(out_a[0, 1:], out[0, 1:])
    # changing the image changes the logits after it but not before it
    out_i = model(ids, torch.randn(2, 16, 3 * P * P), grid, mels, lens)
    audio_block = 2 + 5                                             # row 0: <as> 5 pads <ae> → image starts at 7
    torch.testing.assert_close(out_i[0, :audio_block + 1], out[0, :audio_block + 1])
    assert not torch.allclose(out_i[0, audio_block + 2:], out[0, audio_block + 2:])
    # padded audio frames of the short row do not leak: encode row 1 alone with its own length
    rows1 = [rows[1]]
    ids1, _ = _pad_rows(rows1, cfg)
    alone = model(ids1, patches[1:], grid, mels[1:, :13], lens[1:])
    torch.testing.assert_close(alone[0], out[1, :ids1.shape[1]], rtol=1e-4, atol=1e-5)
    # audio-only and image-only sequences work too
    ids_a, _ = _pad_rows([OM.build_omni_example(cfg, [5], [7], OM.audio_token_count(20))], cfg)
    assert model(ids_a, mels=mels[:1], mel_lengths=lens[:1]).shape[1] == ids_a.shape[1]
    ids_i, _ = _pad_rows([OM.build_omni_example(cfg, [5], [7], num_image_tokens=4)], cfg)
    assert model(ids_i, patches[:1], grid).shape[1] == ids_i.shape[1]


def test_loss_ignores_prefix_positions():
    model, cfg = _model()
    ids, labels = OM.build_omni_example(cfg, [5], [7, 8], num_audio_tokens=2)
    logits = torch.randn(1, len(ids), cfg.vocab_size)
    loss = OM.OmniModel.loss(logits, torch.tensor([labels]))
    # ids = [as, pad, pad, ae, 5, 7, 8, eos]: positions 4..6 predict 7, 8, eos
    lp = torch.log_softmax(logits[0, 4:7], -1)
    expect = -(lp[0, 7] + lp[1, 8] + lp[2, cfg.eos_id]) / 3
    torch.testing.assert_close(loss, expect)


def test_answer_logprobs_reads_each_rows_last_prefix_token():
    model, cfg = _model()
    mels = torch.randn(2, 20, N_MELS)
    lens = torch.tensor([20, 13])
    prefixes = [OM.build_prefix(cfg, [5, 6], OM.audio_token_count(int(n))) for n in lens]
    pl = torch.tensor([len(p) for p in prefixes])
    ids = torch.full((2, int(pl.max())), cfg.eos_id)
    for b, p in enumerate(prefixes):
        ids[b, :len(p)] = torch.tensor(p)
    lp = model.answer_logprobs(ids, pl, [1, 2], mels=mels, mel_lengths=lens)
    full = torch.log_softmax(model(ids, mels=mels, mel_lengths=lens).float(), -1)
    expect = torch.stack([full[b, int(pl[b]) - 1, [1, 2]] for b in range(2)])
    torch.testing.assert_close(lp, expect)


def test_generate_handles_ragged_prefixes_and_strips_eos():
    model, cfg = _model()
    mels = torch.randn(3, 20, N_MELS)
    lens = torch.tensor([20, 13, 7])
    prefixes = [OM.build_prefix(cfg, [5], OM.audio_token_count(int(n))) for n in lens]
    pl = torch.tensor([len(p) for p in prefixes])
    ids = torch.full((3, int(pl.max())), cfg.eos_id)
    for b, p in enumerate(prefixes):
        ids[b, :len(p)] = torch.tensor(p)
    outs = model.generate(ids, pl, max_new_tokens=6, mels=mels, mel_lengths=lens)
    assert len(outs) == 3 and all(len(o) <= 6 for o in outs) and all(cfg.eos_id not in o for o in outs)
    # greedy generation of row 2 alone must equal its row in the ragged batch
    alone = model.generate(ids[2:, :int(pl[2])], pl[2:], max_new_tokens=6, mels=mels[2:, :7], mel_lengths=lens[2:])
    assert alone[0] == outs[2]
    # forcing eos: zero the head → argmax 0 == eos → empty outputs
    with torch.no_grad():
        model.lm.lm_head.weight.zero_()
    assert model.generate(ids, pl, max_new_tokens=6, mels=mels, mel_lengths=lens) == [[], [], []]


# =========================================================================== #
# §6 metrics
# =========================================================================== #


def test_match_accuracy():
    assert OM.match_accuracy(torch.tensor([1.0, -2.0, 0.5, -0.1]), torch.tensor([1, 0, 0, 1])) == 0.5
    assert OM.match_accuracy(torch.tensor([1.0, -2.0]), torch.tensor([1, 0])) == 1.0


# =========================================================================== #
# GPU: the pipeline can fit a handful of audio+image examples
# =========================================================================== #


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_overfit_tiny_batch_on_gpu():
    torch.manual_seed(0)
    dev = "cuda"
    lm = TransformerLM(**LM_CFG)
    cfg = _cfg()
    V.extend_vocab(lm, cfg.vocab_size)
    model = OM.OmniModel(lm, cfg).to(dev).train()
    grid = (8, 8)
    patches = torch.randn(4, 64, 3 * P * P, device=dev)
    mels = torch.randn(4, 30, N_MELS, device=dev)
    lens = torch.tensor([30, 25, 18, 9], device=dev)
    targets = [[7, 8, 9], [10, 11], [12, 13, 14, 15], [16]]
    rows = [OM.build_omni_example(cfg, [5], t, OM.audio_token_count(int(n)), 16) for t, n in zip(targets, lens)]
    ids, labels = _pad_rows(rows, cfg)
    ids, labels = ids.to(dev), labels.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        loss = OM.OmniModel.loss(model(ids, patches, grid, mels, lens), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or loss.item()
    assert loss.item() < 0.05 * first, (first, loss.item())
    model.eval()
    pl = torch.tensor([len(OM.build_prefix(cfg, [5], OM.audio_token_count(int(n)), 16)) for n in lens], device=dev)
    outs = model.generate(ids[:, :int(pl.max())], pl, max_new_tokens=6, patches=patches, grid=grid, mels=mels, mel_lengths=lens)
    assert outs == targets, outs
