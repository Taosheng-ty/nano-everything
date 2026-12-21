"""Tests for the speech tutorial (modules/06_speech/README.md).

    SPEECH_IMPL=reference python -m pytest modules/06_speech/test_speech.py     # default
    SPEECH_IMPL=skeleton  python -m pytest modules/06_speech/test_speech.py

torchaudio is the oracle for the from-scratch signal processing; torch's CTC is the
oracle for ours. Everything runs on CPU in well under a minute.
"""

from __future__ import annotations

import importlib
import math
import os

import pytest
import torch

IMPL = os.environ.get("SPEECH_IMPL", "reference")
S = importlib.import_module(f"nano_everything.speech.{IMPL}")

torchaudio = pytest.importorskip("torchaudio")
import torchaudio.functional as AF  # noqa: E402


def _wave(sr=16000, secs=0.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(int(sr * secs)) / sr
    x = 0.5 * torch.sin(2 * math.pi * 440 * t) + 0.2 * torch.sin(2 * math.pi * 1760 * t)
    return (x + 0.05 * torch.randn(len(t), generator=g))[None]  # (1, N)


# ------------------------------------------------------------------ §1 front end
def test_hann_window_matches_torch():
    assert torch.allclose(S.hann_window(400), torch.hann_window(400), atol=1e-6)


def test_frame_count_and_centering():
    wav = _wave()
    fr = S.frame_signal(wav, n_fft=400, hop=160)
    assert fr.shape == (1, 1 + wav.shape[1] // 160, 400)
    # frame t is centred on sample t*hop: its middle sample equals the signal there
    assert torch.allclose(fr[0, 10, 200], wav[0, 1600])


@pytest.mark.parametrize("power", [1.0, 2.0])
def test_spectrogram_matches_torchaudio(power):
    wav = _wave()
    ours = S.stft_magnitude(wav, n_fft=400, hop=160, power=power)
    ref = torchaudio.transforms.Spectrogram(n_fft=400, hop_length=160, power=power)(wav)
    assert ours.shape == ref.shape
    torch.testing.assert_close(ours, ref, rtol=1e-4, atol=1e-4)


def test_mel_filterbank_matches_torchaudio():
    ours = S.mel_filterbank(201, 80, 16000)
    ref = AF.melscale_fbanks(201, 0.0, 8000.0, 80, 16000, norm=None, mel_scale="htk")
    assert ours.shape == (201, 80)
    torch.testing.assert_close(ours, ref, rtol=1e-4, atol=1e-5)


def test_log_mel_matches_torchaudio():
    wav = _wave()
    ours = S.log_mel_spectrogram(wav, 16000, n_fft=400, hop=160, n_mels=80)
    ref = torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=80)(wav)
    torch.testing.assert_close(ours, torch.log(ref.clamp_min(1e-5)), rtol=1e-3, atol=1e-3)


def test_resample_matches_torchaudio():
    wav = _wave(sr=22050, secs=0.7)
    ours = S.resample(wav, 22050, 16000)
    ref = AF.resample(wav, 22050, 16000)
    assert ours.shape == ref.shape
    torch.testing.assert_close(ours, ref, rtol=1e-4, atol=1e-5)
    assert S.resample(wav, 22050, 22050) is wav
    # a 440 Hz tone stays a 440 Hz tone
    spec = S.stft_magnitude(ours, 2048, 512)[0].mean(-1)
    assert abs(int(spec.argmax()) * 16000 / 2048 - 440) < 10


# ------------------------------------------------------------------ §2 text
def test_normalize_and_vocab_roundtrip():
    v = S.CharVocab()
    assert len(v) == 29 and v.BLANK == 0
    s = "Printing, in the only sense—with which we're concerned!"
    norm = S.normalize_text(s)
    assert norm == "printing in the only sense with which we're concerned"
    ids = v.encode(s)
    assert 0 not in ids and v.decode(ids) == norm
    assert v.decode([0, 5, 5, 0, 1]) == v.symbols[5] * 2 + " "


# ------------------------------------------------------------------ §3 encoder
def test_subsample_lengths():
    for L in [1, 2, 3, 4, 5, 97, 400]:
        x = torch.zeros(1, L, 80)
        out = S.ConvSubsample(80, 32)(x)
        assert out.shape[1] == int(S.ConvSubsample.out_length(torch.tensor([L])))


def test_asr_forward_shapes_and_padding_invariance():
    torch.manual_seed(0)
    m = S.ASRModel(n_mels=80, vocab_size=29, d_model=64, num_layers=2, num_heads=4, d_ff=128).eval()
    mels = torch.randn(2, 100, 80)
    lengths = torch.tensor([100, 60])
    lp, out_len = m(mels, lengths)
    assert lp.shape == (2, 25, 29) and out_len.tolist() == [25, 15]
    torch.testing.assert_close(lp.exp().sum(-1), torch.ones(2, 25), atol=1e-4, rtol=1e-4)
    # changing padded frames of item 1 must not change its valid outputs. Item 1 has 60 valid
    # input frames → 15 valid output frames. A k=3, stride-2, pad-1 conv gives output i the
    # inputs 2i-1..2i+1, so after two of them output j sees input frames 4j-3..4j+3; the last
    # valid output (j=14) sees up to frame 59, so frame 60 is the first frame no valid output
    # may depend on, and the perturbation starts exactly there (padded outputs 15.. do change).
    mels2 = mels.clone()
    mels2[1, 60:] = torch.randn(40, 80) * 5
    lp2, _ = m(mels2, lengths)
    torch.testing.assert_close(lp[1, :15], lp2[1, :15], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lp[0], lp2[0], atol=1e-6, rtol=1e-6)


# ------------------------------------------------------------------ §4 CTC
def test_ctc_loss_matches_torch():
    torch.manual_seed(1)
    T, B, C, Smax = 30, 4, 7, 9
    lp = torch.randn(T, B, C).log_softmax(-1)
    targets = torch.randint(1, C, (B, Smax))
    targets[1, 2] = targets[1, 1]            # a repeated label → needs the blank between
    target_lengths = torch.tensor([9, 5, 1, 7])
    input_lengths = torch.tensor([30, 22, 30, 15])
    ours = S.ctc_loss(lp, targets, input_lengths, target_lengths, blank=0)
    ref = torch.nn.functional.ctc_loss(lp, targets, input_lengths, target_lengths, blank=0, reduction="none",
                                       zero_infinity=False)
    torch.testing.assert_close(ours, ref, rtol=1e-4, atol=1e-4)
    # differentiable
    lp2 = torch.randn(T, B, C, requires_grad=True)
    S.ctc_loss(lp2.log_softmax(-1), targets, input_lengths, target_lengths).sum().backward()
    assert lp2.grad is not None and torch.isfinite(lp2.grad).all()


def test_ctc_greedy_decode_collapses():
    # frames: a a _ a b b _ _ c  → a a b c
    C = 4
    idx = [1, 1, 0, 1, 2, 2, 0, 0, 3]
    lp = torch.full((1, len(idx), C), -5.0)
    for t, i in enumerate(idx):
        lp[0, t, i] = 0.0
    assert S.ctc_greedy_decode(lp, torch.tensor([len(idx)])) == [[1, 1, 2, 3]]
    assert S.ctc_greedy_decode(lp, torch.tensor([4])) == [[1, 1]]


def test_ctc_prefix_beam_search_agrees_with_greedy_when_peaked_and_merges_paths():
    idx = [1, 1, 0, 1, 2, 2, 0, 0, 3]
    lp = torch.full((len(idx), 4), -8.0)
    for t, i in enumerate(idx):
        lp[t, i] = 0.0
    lp = lp.log_softmax(-1)
    assert S.ctc_prefix_beam_search(lp, beam=4) == [1, 1, 2, 3]
    # two frames, label 1 at p=0.6 each: paths (1,1),(1,_),(_,1) all give "1" = 0.6*0.6+2*0.6*0.4 = 0.84
    # vs greedy per-frame argmax also "1"; vs (_,_) = 0.16: the merged prefix must win.
    lp = torch.tensor([[0.4, 0.6], [0.4, 0.6]]).log()
    assert S.ctc_prefix_beam_search(lp, beam=4) == [1]
    # ...but when blank is 0.55 per frame, the best *path* is (_,_) while the best *prefix*
    # is still "1" (0.45^2 + 2*0.45*0.55 = 0.6975 > 0.3025): beam search picks the prefix.
    lp = torch.tensor([[0.55, 0.45], [0.55, 0.45]]).log()
    assert S.ctc_prefix_beam_search(lp, beam=4) == [1]
    assert S.ctc_greedy_decode(lp[None], torch.tensor([2])) == [[]]


def test_ctc_prefix_beam_search_repeated_label_needs_a_blank():
    # 3 frames, p(blank)=0.1, p(1)=0.9. Paths collapsing to "1": 111, 11_, 1__, _11, __1, _1_
    # → 0.729 + 0.081 + 0.009 + 0.081 + 0.009 + 0.009 = 0.918. "11" needs a blank in between,
    # so only the path 1_1 → 0.081. A decoder that extends a repeated label from the prefix's
    # TOTAL score instead of its blank-ending score credits "11" with the 111 paths and
    # returns [1, 1].
    lp = torch.tensor([[0.1, 0.9]] * 3).log()
    assert S.ctc_prefix_beam_search(lp, beam=4) == [1]
    assert S.ctc_greedy_decode(lp[None], torch.tensor([3])) == [[1]]


# ------------------------------------------------------------------ §5 SpecAugment / WER
def test_spec_augment_masks_within_bounds_and_fills_with_the_mean():
    g = torch.Generator().manual_seed(0)
    mels = torch.randn(2, 200, 80) - 7.0      # log-mel-like values: zero is a LOUD value here, not neutral
    lengths = torch.tensor([200, 120])
    mels[1, 120:] = 20.0                       # garbage in the padding must not leak into item 1's fill
    out = S.spec_augment(mels, lengths, generator=g)
    assert out.shape == mels.shape and not torch.equal(out, mels)
    changed = out != mels
    # a frequency mask spans all valid frames; a time mask spans all bins
    full_cols = changed[0].all(0)
    full_rows = changed[0].all(1)
    assert full_cols.sum() <= 2 * 15 and full_rows.sum() <= 2 * 10
    # every masked cell holds the mean of that utterance's VALID frames: not zero, not the batch mean
    for b in range(2):
        assert changed[b].any(), f"utterance {b} was not masked at all"
        fill = mels[b, : int(lengths[b])].mean()
        torch.testing.assert_close(out[b][changed[b]], fill.expand(int(changed[b].sum())), atol=1e-5, rtol=0)
    # nothing beyond an utterance's length is touched (neither time nor frequency masks reach it)
    assert not changed[1, 120:].any()


def test_edit_distance_and_wer():
    assert S.edit_distance(list("kitten"), list("sitting")) == 3
    assert S.edit_distance([], [1, 2]) == 2
    assert S.word_error_rate(["the cat sat"], ["the cat sat"]) == 0.0
    assert S.word_error_rate(["the cat"], ["the cat sat"]) == pytest.approx(1 / 3)
    assert S.word_error_rate(["a b c", "x"], ["a b d", "x y"]) == pytest.approx(2 / 5)


# ------------------------------------------------------------------ §6 TTS / Griffin-Lim
def test_tts_shapes_and_causality():
    torch.manual_seed(0)
    m = S.TTSModel(vocab_size=29, n_mels=80, r=2, d_model=64, num_layers=2, num_heads=4, d_ff=128, d_pre=32).eval()
    text = torch.randint(1, 29, (2, 12))
    tl = torch.tensor([12, 7])
    mel_in = torch.randn(2, 9, 160)
    mel_in[:, 0] = 0
    torch.manual_seed(1)
    mel_pred, stop = m(text, tl, mel_in)
    assert mel_pred.shape == (2, 9, 160) and stop.shape == (2, 9)
    # causality: perturb mel steps >= 5, outputs at steps < 5 unchanged (same prenet dropout seed)
    mel_in2 = mel_in.clone()
    mel_in2[:, 5:] += 3.0
    torch.manual_seed(1)
    mel_pred2, _ = m(text, tl, mel_in2)
    torch.testing.assert_close(mel_pred[:, :5], mel_pred2[:, :5], atol=1e-5, rtol=1e-5)
    # text padding of item 1 (positions 7..11) must not affect its outputs
    text2 = text.clone()
    text2[1, 7:] = (text2[1, 7:] % 27) + 1
    torch.manual_seed(1)
    mel_pred3, _ = m(text2, tl, mel_in)
    torch.testing.assert_close(mel_pred[1], mel_pred3[1], atol=1e-5, rtol=1e-5)
    out = m.generate(text[:1], max_steps=6, min_steps=6)
    assert out.shape == (1, 12, 80)


def test_tts_generate_stops_on_the_stop_token():
    torch.manual_seed(0)
    m = S.TTSModel(vocab_size=29, n_mels=80, r=2, d_model=64, num_layers=2, num_heads=4, d_ff=128, d_pre=32).eval()
    text = torch.randint(1, 29, (1, 12))
    # the repo's Linear has no bias, so swap in an nn.Linear whose output is exactly its bias
    m.stop_head = torch.nn.Linear(64, 1)
    with torch.no_grad():
        m.stop_head.weight.zero_()
        m.stop_head.bias.fill_(10.0)          # sigmoid(10) ≈ 1: stop as soon as min_steps allows
    assert m.generate(text, max_steps=20, min_steps=3).shape == (1, 3 * 2, 80)
    with torch.no_grad():
        m.stop_head.bias.fill_(-10.0)         # sigmoid(-10) ≈ 0: never stop, run to max_steps
    assert m.generate(text, max_steps=20, min_steps=3).shape == (1, 20 * 2, 80)


def test_mel_to_linear_is_a_left_inverse_on_smooth_spectra():
    fb = S.mel_filterbank(513, 80, 22050)
    power = torch.rand(1, 513, 5) * 0.1 + torch.linspace(1, 0.2, 513)[None, :, None]
    mel = torch.einsum("bft,fm->bmt", power, fb)
    back = S.mel_to_linear(mel, fb)
    mel2 = torch.einsum("bft,fm->bmt", back, fb)
    assert (mel2 - mel).norm() / mel.norm() < 1e-3


def test_griffin_lim_converges_like_torchaudio():
    wav = _wave(sr=22050, secs=0.6, seed=3)
    mag = S.stft_magnitude(wav, 1024, 256, power=1.0)
    g = torch.Generator().manual_seed(0)
    ours = S.griffin_lim(mag, 1024, 256, n_iter=32, generator=g)
    sc_ours = S.spectral_convergence(ours, mag, 1024, 256)
    torch.manual_seed(0)
    ref = torchaudio.transforms.GriffinLim(n_fft=1024, hop_length=256, power=1.0, n_iter=32)(mag)
    sc_ref = S.spectral_convergence(ref, mag, 1024, 256)
    assert ours.shape[-1] == ref.shape[-1]
    assert sc_ours < 0.15 and abs(sc_ours - sc_ref) < 0.05, (sc_ours, sc_ref)
    # end to end: log-mel → audio keeps the tone
    lm = S.log_mel_spectrogram(wav, 22050, 1024, 256, 80)
    audio = S.log_mel_to_audio(lm, 22050, 1024, 256, n_iter=16, generator=g)
    spec = S.stft_magnitude(audio, 2048, 512)[0].mean(-1)
    assert abs(int(spec.argmax()) * 22050 / 2048 - 440) < 15
