"""Tests for the audio tutorial (modules/11_audio/README.md).

    AUDIO_IMPL=reference python -m pytest modules/11_audio/test_audio.py     # default
    AUDIO_IMPL=skeleton  python -m pytest modules/11_audio/test_audio.py

Oracles: hand-built codebooks for the RVQ arithmetic, torchaudio for the mel loss and for
forced alignment, exact index arithmetic for the delay pattern and the stream layouts, and a
tiny codec trained on a sine for the round trip. Everything runs on CPU in about a minute.
"""

from __future__ import annotations

import importlib
import math
import os

import pytest
import torch

IMPL = os.environ.get("AUDIO_IMPL", "reference")
A = importlib.import_module(f"nano_everything.audio.{IMPL}")

torchaudio = pytest.importorskip("torchaudio")


def _sine(secs=1.0, freq=440.0, sr=A.SR, amp=0.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(int(sr * secs)) / sr
    return (amp * torch.sin(2 * math.pi * freq * t) + 0.01 * torch.randn(len(t), generator=g))[None]


# ------------------------------------------------------------------ §1 causal convolutions
def test_causal_conv_lengths_and_causality():
    torch.manual_seed(0)
    conv = A.CausalConv1d(1, 4, kernel=7, dilation=3)
    x = torch.randn(1, 1, 100)
    y = conv(x)
    assert y.shape == (1, 4, 100)
    x2 = x.clone()
    x2[..., 50:] += 10.0
    y2 = conv(x2)
    torch.testing.assert_close(y[..., :50], y2[..., :50])          # nothing before t=50 changes
    assert not torch.allclose(y[..., 50:], y2[..., 50:])
    down = A.CausalConv1d(1, 4, kernel=8, stride=4)
    assert down(torch.zeros(1, 1, 100)).shape[-1] == 25
    up = A.CausalConvTranspose1d(4, 1, stride=4)
    z = torch.randn(1, 4, 25)
    out = up(z)
    assert out.shape == (1, 1, 100)
    z2 = z.clone()
    z2[..., 10:] += 10.0
    out2 = up(z2)
    torch.testing.assert_close(out[..., :40], out2[..., :40])      # output n depends on inputs ≤ n // stride


def test_encoder_decoder_shapes_and_frame_rate():
    torch.manual_seed(0)
    enc = A.Encoder(channels=4, latent_dim=8)
    dec = A.Decoder(channels=4, latent_dim=8)
    wav = torch.randn(2, A.SR)                 # one second
    z = enc(wav)
    assert z.shape == (2, A.FRAME_RATE, 8)    # 50 frames per second
    assert dec(z).shape == (2, A.SR)
    assert A.HOP == 320 and A.FRAME_RATE == 50
    wav2 = wav.clone()
    wav2[:, A.SR // 2:] += 1.0                 # the encoder is causal: frames before 0.5 s unchanged
    torch.testing.assert_close(z[:, : A.FRAME_RATE // 2 - 1], enc(wav2)[:, : A.FRAME_RATE // 2 - 1], atol=1e-5, rtol=1e-4)


# ------------------------------------------------------------------ §2 RVQ
def _rvq_with_known_codebooks(dim=2):
    rvq = A.ResidualVQ(n_q=2, size=4, dim=dim)
    rvq.eval()
    cb0 = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    cb1 = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    for layer, cb in zip(rvq.layers, (cb0, cb1)):
        layer.codebook.copy_(cb)
        layer.initialized.fill_(True)
    return rvq


def test_rvq_residual_arithmetic():
    rvq = _rvq_with_known_codebooks()
    z = torch.tensor([[[10.2, 0.9], [0.1, 10.9], [9.6, 9.4]]])      # (1, 3, 2)
    codes = rvq.encode(z)
    assert codes.tolist() == [[[1, 2, 3], [2, 2, 0]]]                # cb0 nearest, then cb1 on the residual
    q = rvq.decode(codes)
    torch.testing.assert_close(q, torch.tensor([[[10.0, 1.0], [0.0, 11.0], [10.0, 10.0]]]))
    # one codebook only: coarser; two: finer (residual norm non-increasing in k)
    e1 = (z - rvq.decode(codes[:, :1])).norm()
    e2 = (z - q).norm()
    assert e2 < e1
    q_st, codes2, commit = rvq(z)
    torch.testing.assert_close(q_st, q)                               # straight-through value is the quantised vector
    assert torch.equal(codes2, codes)
    # EnCodec's per-layer commitment loss: mean over layers of MSE(residual_in, q_k)
    r0, q0 = z, rvq.decode(codes[:, :1])
    r1, q1 = z - q0, q - q0
    expect = (torch.nn.functional.mse_loss(r0, q0) + torch.nn.functional.mse_loss(r1, q1)) / 2
    torch.testing.assert_close(commit, expect)
    # gradient flows to z through the straight-through estimator
    z2 = z.clone().requires_grad_(True)
    rvq(z2)[0].sum().backward()
    torch.testing.assert_close(z2.grad, torch.ones_like(z2))


def test_vq_ema_update_and_dead_code_reset():
    torch.manual_seed(0)
    vq = A.VectorQuantizer(size=4, dim=2, decay=0.5, threshold=0.6)
    vq.codebook.copy_(torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [50.0, 50.0]]))
    vq.embed_sum.copy_(vq.codebook)
    vq.cluster_size.fill_(1.0)
    vq.initialized.fill_(True)
    vq.train()
    z = torch.tensor([[0.2, 0.0], [-0.2, 0.0], [10.0, 0.4], [0.0, 9.0]])
    codes = vq.quantize(z)
    assert codes.tolist() == [0, 0, 1, 2]
    vq.ema_update(z, codes)
    # cluster sizes: 0.5*1 + 0.5*count → [1.5, 1.0, 1.0, 0.5]; entry 3 is below 0.6 → reset to a data vector
    torch.testing.assert_close(vq.cluster_size[:3], torch.tensor([1.5, 1.0, 1.0]))
    assert float(vq.cluster_size[3]) == 1.0
    assert any(torch.allclose(vq.codebook[3], row) for row in z), "dead code must be replaced by a batch vector"
    # live entries moved toward their assigned vectors: embed_sum/cluster_size
    expect1 = (0.5 * torch.tensor([10.0, 0.0]) + 0.5 * torch.tensor([10.0, 0.4])) / 1.0
    n = vq.cluster_size.sum()
    smooth1 = (1.0 + vq.eps) / (n + 4 * vq.eps) * n
    torch.testing.assert_close(vq.codebook[1], expect1 * (1.0 / smooth1), atol=1e-4, rtol=1e-4)


def test_codebook_usage_and_bitrate():
    codes = torch.tensor([0, 0, 1, 2, 2, 2, 3, 3])
    used, ppl = A.codebook_usage(codes, size=8)
    assert used == pytest.approx(4 / 8)
    p = torch.tensor([2, 1, 3, 2]) / 8
    assert ppl == pytest.approx(float(torch.exp(-(p * p.log()).sum())), rel=1e-5)
    assert A.bitrate_bps(8) == 4000 and A.bitrate_bps(1) == 500
    assert A.bitrate_bps(4, codebook_size=2048, frame_rate=75) == 75 * 4 * 11


def test_split_rvq_sums_semantic_and_acoustic():
    torch.manual_seed(0)
    rvq = A.SplitResidualVQ(n_q=3, size=16, dim=4)
    rvq.train()
    z = torch.randn(2, 10, 4)
    rvq(z)                                         # first batch: k-means initialisation + EMA step
    rvq.eval()                                     # codebooks frozen from here on
    q, codes, _ = rvq(z)
    assert codes.shape == (2, 3, 10)
    enc = rvq.encode(z)
    assert torch.equal(enc, codes)
    expect = rvq.semantic.decode(codes[:, :1]) + rvq.acoustic.decode(codes[:, 1:])
    torch.testing.assert_close(rvq.decode(codes), expect)
    torch.testing.assert_close(rvq(z)[0], expect)
    assert rvq.encode(z, n_q=1).shape == (2, 1, 10)


# ------------------------------------------------------------------ §3 losses, codec round trip
def test_multi_scale_mel_loss_matches_torchaudio_and_is_zero_on_identity():
    x, y = _sine(0.5, seed=1), _sine(0.5, freq=660.0, seed=2)
    assert float(A.multi_scale_mel_loss(x, x)) == 0.0
    ours = A.multi_scale_mel_loss(x, y, scales=(8, 10))
    ref = 0.0
    for s in (8, 10):
        n_fft = 2 ** s
        mel = torchaudio.transforms.MelSpectrogram(A.SR, n_fft=n_fft, hop_length=n_fft // 4, n_mels=min(64, n_fft // 4))
        lx, ly = torch.log(mel(x).clamp_min(1e-5)), torch.log(mel(y).clamp_min(1e-5))
        d = lx - ly
        ref = ref + d.abs().mean() + d.pow(2).mean().sqrt()
    torch.testing.assert_close(ours, ref / 2, rtol=1e-3, atol=1e-3)


def test_distill_loss_pools_time_and_is_cosine_distance():
    torch.manual_seed(0)
    q = torch.randn(2, 10, 6)
    target = torch.randn(2, 5, 3)
    proj = torch.nn.Linear(6, 3)
    loss = A.distill_loss(q, proj, target)
    pooled = q.view(2, 5, 2, 6).mean(2)
    expect = (1 - torch.nn.functional.cosine_similarity(proj(pooled), target, dim=-1)).mean()
    torch.testing.assert_close(loss, expect)
    assert float(A.distill_loss(target, torch.nn.Identity(), target)) == pytest.approx(0.0, abs=1e-6)


def test_codec_roundtrip_on_a_sine_after_a_short_fit():
    """A tiny codec fitted for a few hundred steps on one tone must reproduce it: SNR > 10 dB
    and a much smaller loss than at initialisation. Checks that encoder, RVQ (EMA +
    straight-through) and decoder train together end to end. The fit weights the time-domain
    L1 at 1.0 and the mel term at 0.1: a waveform SNR needs the phase right, which the
    (phase-blind) mel loss alone does not ask for; the real training uses EnCodec's 0.1 / 1.0."""
    torch.manual_seed(0)
    codec = A.Codec(channels=4, latent_dim=8, n_q=2, codebook_size=16)
    wav = _sine(0.4, seed=3)
    opt = torch.optim.Adam(codec.parameters(), lr=2e-3)
    codec.train()
    with torch.no_grad():
        y0, _, c0 = codec(wav)
        loss0, _ = A.codec_loss(wav, y0, c0, lambda_t=1.0, lambda_f=0.1)
    for _ in range(300):
        y, codes, commit = codec(wav)
        loss, _ = A.codec_loss(wav, y, commit, lambda_t=1.0, lambda_f=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    codec.eval()
    codes = codec.encode(wav)
    assert codes.shape == (1, 2, 20)
    y = codec.decode(codes)
    assert y.shape == wav.shape
    assert A.snr_db(wav, y) > 10.0, A.snr_db(wav, y)
    assert float(loss) < 0.5 * float(loss0)
    # encode pads to a whole number of frames
    assert codec.encode(wav[:, :1000]).shape[-1] == math.ceil(1000 / A.HOP)
    # the straight-through estimator: the reconstruction loss alone (no commitment term) must
    # reach the encoder's weights through the quantiser
    codec.train()
    codec.zero_grad()
    y, _, _ = codec(wav)
    rec, _ = A.codec_loss(wav, y, torch.zeros(()), lambda_t=1.0, lambda_f=0.1, lambda_w=0.0)
    rec.backward()
    assert sum(float(p.grad.abs().sum()) for p in codec.encoder.parameters() if p.grad is not None) > 0


# ------------------------------------------------------------------ §4 delay pattern
def test_delay_pattern_layout_and_inverse():
    codes = torch.arange(3 * 4).view(1, 3, 4)
    d = A.delay_pattern(codes, pad=-1)
    assert d.shape == (1, 3, 6)
    assert d[0].tolist() == [[0, 1, 2, 3, -1, -1], [-1, 4, 5, 6, 7, -1], [-1, -1, 8, 9, 10, 11]]
    assert torch.equal(A.undelay_pattern(d), codes)
    # column s holds codebook k of frame s-k
    for s in range(6):
        for k in range(3):
            t = s - k
            assert int(d[0, k, s]) == (int(codes[0, k, t]) if 0 <= t < 4 else -1)
    assert A.delay_pattern(codes).max() == A.AUDIO_PAD


# ------------------------------------------------------------------ §5 audio LM
def _small_lm(n_q=3):
    torch.manual_seed(0)
    cfg = A.AudioLMConfig(d_model=32, num_layers=2, num_heads=4, d_ff=64, n_q=n_q, context_length=64)
    return A.AudioLM(cfg).eval()


def test_audio_lm_embedding_is_sum_and_outputs_have_the_right_shapes():
    m = _small_lm()
    text = torch.randint(0, A.TEXT_VOCAB, (2, 7))
    audio = torch.randint(0, A.AUDIO_VOCAB, (2, 3, 7))
    x = m.embed(text, audio)
    expect = m.text_emb(text) + sum(m.audio_emb[k](audio[:, k]) for k in range(3))
    torch.testing.assert_close(x, expect)
    tl, al = m(text, audio)
    assert tl.shape == (2, 7, A.TEXT_VOCAB) and al.shape == (2, 3, 7, A.AUDIO_VOCAB)
    # causal: perturbing step 4 onward leaves logits at steps < 4 unchanged
    audio2 = audio.clone()
    audio2[:, :, 4:] = (audio2[:, :, 4:] + 1) % A.CODEBOOK_SIZE
    tl2, al2 = m(text, audio2)
    torch.testing.assert_close(tl[:, :4], tl2[:, :4], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(al[:, :, :4], al2[:, :, :4], atol=1e-5, rtol=1e-4)
    assert not torch.allclose(al[:, :, 4:], al2[:, :, 4:])


def test_load_base_lm_copies_blocks_and_text_rows():
    from nano_everything.core.modules import TransformerLM
    torch.manual_seed(0)
    base = TransformerLM(vocab_size=50, context_length=16, d_model=32, num_layers=2, num_heads=4, d_ff=64)
    cfg = A.AudioLMConfig(d_model=32, num_layers=2, num_heads=4, d_ff=64, n_q=2, text_vocab=53, context_length=64)
    m = A.AudioLM(cfg)
    m.load_base_lm(base.state_dict())
    torch.testing.assert_close(m.layers[1].ffn.w1.weight, base.layers[1].ffn.w1.weight)
    torch.testing.assert_close(m.ln_final.weight, base.ln_final.weight)
    torch.testing.assert_close(m.text_emb.weight[:50], base.token_embeddings.weight)
    torch.testing.assert_close(m.text_head.weight[:50], base.lm_head.weight)


def test_stream_loss_masks_and_averages():
    torch.manual_seed(0)
    b, k, s, vt, va = 2, 2, 5, 11, 7
    tl, al = torch.randn(b, s, vt), torch.randn(b, k, s, va)
    text = torch.randint(0, vt, (b, s))
    audio = torch.randint(0, va, (b, k, s))
    tm = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    am = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
    lt, la = A.stream_loss(tl, al, text, audio, tm, am)
    ce = torch.nn.functional.cross_entropy
    exp_t = (ce(tl[0, 0], text[0, 1]) + ce(tl[0, 1], text[0, 2])) / 2
    torch.testing.assert_close(lt, exp_t)
    terms = [ce(al[i, kk, j], audio[i, kk, j + 1]) for i in range(b) for j in range(s - 1) if am[i, j] for kk in range(k)]
    torch.testing.assert_close(la, torch.stack(terms).mean())


# ------------------------------------------------------------------ §6 alignment + streams
def test_ctc_forced_align_matches_torchaudio():
    import torchaudio.functional as AF
    torch.manual_seed(2)
    for T, targets in [(20, [1, 2, 2, 3]), (30, [4, 1, 1, 1, 2]), (12, [3])]:
        lp = torch.randn(T, 6).log_softmax(-1)
        tg = torch.tensor(targets)
        ours = A.ctc_forced_align(lp, tg, blank=0)
        ref = AF.forced_align(lp[None], tg[None], blank=0)[0][0]
        assert ours.tolist() == ref.tolist(), (ours.tolist(), ref.tolist())
        # the path collapses to the targets
        collapsed, prev = [], 0
        for lab in ours.tolist():
            if lab != 0 and lab != prev:
                collapsed.append(lab)
            prev = lab
        assert collapsed == targets


def test_word_start_frames_and_monologue_stream():
    sp = 1
    path = torch.tensor([0, 0, 5, 5, 0, 6, sp, sp, 0, 7, 0, 7, 8, sp, 0, 9])    # "xy z w" style: 3 words
    assert A.word_start_frames(path, space_id=sp) == [2, 9, 15]
    stream = A.monologue_stream([[100, 101], [200], [300]], [2, 9, 15], n_frames=16, pad=-1)
    expect = [-1] * 16
    expect[2], expect[3], expect[9], expect[15] = 100, 101, 200, 300
    assert stream.tolist() == expect
    # a long word spills forward without overwriting the next word's start
    stream = A.monologue_stream([[1, 2, 3], [4]], [0, 1], n_frames=6, pad=-1)
    assert stream.tolist() == [1, 2, 3, 4, -1, -1]
    assert A.monologue_stream([[1, 2]], [5], n_frames=6).tolist() == [A.TEXT_PAD] * 5 + [1]


def test_build_tts_sequence_layout():
    codes = torch.arange(2 * 3).view(2, 3) + 100                      # K=2, T=3
    seq = A.build_tts_sequence([7, 8], codes, n_q=2)
    text, audio = seq["text"], seq["audio"]
    # text: BOS 7 8 EOS, then PAD for 4 delayed columns + 1 EOS column
    assert text.tolist() == [A.TEXT_BOS, 7, 8, A.TEXT_EOS] + [A.TEXT_PAD] * 5
    P = A.AUDIO_PAD
    assert audio[0].tolist() == [P, P, P, P, 100, 101, 102, P, A.AUDIO_EOS]
    assert audio[1].tolist() == [P, P, P, P, P, 103, 104, 105, P]
    assert not seq["text_mask"].any()
    assert seq["audio_mask"].tolist() == [False, False, False] + [True] * 5     # from the step predicting column 0


def test_build_slm_sequence_layout_and_baseline():
    codes = torch.arange(2 * 3).view(2, 3) + 100
    stream = torch.tensor([7, A.TEXT_PAD, 8])
    seq = A.build_slm_sequence(stream, codes, text_lead=2, monologue=True, n_q=2)
    P = A.AUDIO_PAD
    assert seq["text"].tolist() == [A.TEXT_BOS, 7, A.TEXT_PAD, 8, A.TEXT_PAD, A.TEXT_PAD, A.TEXT_PAD]
    assert seq["audio"][0].tolist() == [P, P, P, 100, 101, 102, P]
    assert seq["audio"][1].tolist() == [P, P, P, P, 103, 104, 105]
    assert seq["text_mask"].all() and seq["audio_mask"].all()
    base = A.build_slm_sequence(stream, codes, text_lead=2, monologue=False, n_q=2)
    assert base["text"].tolist() == [A.TEXT_BOS] + [A.TEXT_PAD] * 6
    assert not base["text_mask"].any() and torch.equal(base["audio"], seq["audio"])
    batch = A.collate_streams([seq, A.build_slm_sequence(stream[:2], codes[:, :2], 2, True, 2)])
    assert batch["text"].shape == (2, 7) and batch["audio"].shape == (2, 2, 7)
    assert batch["text"][1, -1] == A.TEXT_PAD and not batch["audio_mask"][1, -1]


# ------------------------------------------------------------------ §7 sampling
def test_sample_logits_greedy_and_top_k():
    logits = torch.tensor([[0.1, 3.0, 0.2, 2.0]])
    assert A.sample_logits(logits, temperature=0.0, top_k=0).tolist() == [1]
    g = torch.Generator().manual_seed(0)
    draws = torch.stack([A.sample_logits(logits.expand(64, 4), temperature=1.0, top_k=2, generator=g) for _ in range(8)])
    assert set(draws.flatten().tolist()) <= {1, 3}                   # top-2 only
    assert (draws == 1).float().mean() > 0.5


def test_tts_generate_and_slm_continue_produce_valid_codes():
    m = _small_lm(n_q=3)
    g = torch.Generator().manual_seed(0)
    codes, stopped = A.tts_generate(m, [5, 6, 7], max_frames=6, temperature=1.0, top_k=0, min_frames=100, generator=g)
    assert codes.shape == (1, 3, 6) and not stopped                  # EOS forbidden before min_frames → hits the cap
    assert int(codes.max()) < A.CODEBOOK_SIZE                        # no specials leak through undelay
    prompt = torch.randint(0, A.CODEBOOK_SIZE, (3, 5))
    stream = torch.full((5,), A.TEXT_PAD)
    stream[0] = 9
    text_out, out = A.slm_continue(m, stream, prompt, n_frames=4, text_lead=2, temperature=1.0, top_k=0, generator=g)
    assert out.shape == (1, 3, 9)
    assert torch.equal(out[0, :, :5], prompt)                        # the prompt is kept exactly
    assert int(out.max()) < A.CODEBOOK_SIZE
    assert text_out.shape[0] >= 5 and (text_out != A.TEXT_BOS).all()
    text_out2, _ = A.slm_continue(m, stream, prompt, n_frames=4, text_lead=2, monologue=False, generator=g)
    assert (text_out2 == A.TEXT_PAD).all()                           # codec-only baseline writes no text


class _TextSensitiveLM(torch.nn.Module):
    """Audio logits that depend only on whether the text prefix is the null condition: with
    text, codes 5 and 6 score 1.0 / 0.9; without, 1.0 / 0.0. Greedy decoding picks 5, guided
    decoding (``u + g·(c − u)`` with g > 1.1) picks 6."""

    def __init__(self, n_q=2):
        super().__init__()
        self.cfg = A.AudioLMConfig(n_q=n_q)
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, text, audio):
        b, s = text.shape
        al = torch.zeros(b, self.cfg.n_q, s, A.AUDIO_VOCAB)
        al[..., 5] = 1.0
        al[..., 6] = torch.where(text[:, 1:2] == A.TEXT_NULL, 0.0, 0.9)[:, None, :]
        return torch.zeros(b, s, A.TEXT_VOCAB), al


def test_tts_generate_classifier_free_guidance_steers_toward_the_text():
    m = _TextSensitiveLM()
    plain, _ = A.tts_generate(m, [7, 8], max_frames=3, temperature=0.0, min_frames=100)
    assert (plain == 5).all()                                        # conditional argmax alone
    guided, _ = A.tts_generate(m, [7, 8], max_frames=3, temperature=0.0, min_frames=100, guidance=3.0)
    assert (guided == 6).all()                                       # 0 + 3·(0.9 − 0) = 2.7 beats 1.0
    same, _ = A.tts_generate(m, [7, 8], max_frames=3, temperature=0.0, min_frames=100, guidance=1.0)
    assert torch.equal(same, plain)


def test_fill_acoustic_keeps_the_semantic_codes_and_fills_the_rest():
    m = _small_lm(n_q=3)
    g = torch.Generator().manual_seed(0)
    cb0 = torch.randint(0, A.CODEBOOK_SIZE, (7,))
    out = A.fill_acoustic(m, cb0, text_lead=2, temperature=1.0, top_k=0, generator=g)
    assert out.shape == (1, 3, 7)
    assert torch.equal(out[0, 0], cb0)                               # codebook 0 is forced, never sampled
    assert int(out.max()) < A.CODEBOOK_SIZE                          # no PAD / EOS in codebooks 1..K-1
    out2 = A.fill_acoustic(m, cb0, text_lead=2, temperature=1.0, top_k=0, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out, out2)                                    # deterministic given the generator


def test_finish_delay_cleans_the_staircase_tail():
    K = 3
    audio = torch.zeros(1, K, 6, dtype=torch.long)                   # 4 frames → 4 + K-1 = 6 columns
    cleaned = A.finish_delay(audio, K, pad=-1)
    assert cleaned[0].tolist() == [[0, 0, 0, 0, -1, -1], [0, 0, 0, 0, 0, -1], [0, 0, 0, 0, 0, 0]]


def test_tts_forced_monologue_places_every_script_token_in_order():
    m = _small_lm(n_q=3)
    g = torch.Generator().manual_seed(0)
    words = [[11, 12], [13], [14]]
    stream, codes = A.tts_forced_monologue(m, words, text_lead=2, max_frames=40, tail_frames=3, max_gap=4,
                                           temperature=1.0, top_k=0, generator=g)
    spoken = [int(t) for t in stream.tolist() if int(t) < A.TEXT_VOCAB_BASE]
    assert spoken == [11, 12, 13, 14]                                # content forced, in order, nothing else
    assert (stream != A.TEXT_BOS).all() and (stream != A.TEXT_EOS).all()
    assert codes.shape[0] == 1 and codes.shape[1] == 3 and 4 <= codes.shape[2] <= 40
    assert int(codes.max()) < A.CODEBOOK_SIZE                        # no PAD/EOS leaks into the frames
    # the model never waits more than max_gap steps between forced tokens
    pos = [i for i, t in enumerate(stream.tolist()) if t < A.TEXT_VOCAB_BASE]
    assert all(b - a <= 5 for a, b in zip(pos, pos[1:]))
