# Module 6: Speech — ASR with CTC, and TTS as its Mirror

*Part of [nano-everything](../../README.md), module 6. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You build the audio front end from the waveform up (framing, STFT, mel filterbank, log-mel,
windowed-sinc resampling, each matched to torchaudio to 1e-4), a CTC speech recogniser out of
the base Transformer blocks run *without* the causal mask, the CTC loss itself as a dynamic
program over alignments, and then turn the arrow around: a decoder-only text-to-speech model
that writes mel frames with a stop token, a Griffin-Lim vocoder, and a round-trip evaluation
in which your recogniser grades your synthesiser. Both models train on LJSpeech on one GPU
(about 1.5 GPU-hours in total); the reference recogniser reaches 5.7% word error rate on 504
held-out clips and the reference synthesiser's speech is transcribed back at 20.9% WER. Plan
on about 12 hours of work plus the training.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 The audio front end](#1-the-audio-front-end) ·
[§2 Text targets](#2-text-targets) ·
[§3 The ASR encoder](#3-the-asr-encoder) ·
[§4 CTC: training without alignments](#4-ctc-training-without-alignments) ·
[§5 SpecAugment and word error rate](#5-specaugment-and-word-error-rate) ·
[§6 TTS as the mirror problem](#6-tts-as-the-mirror-problem) ·
[§7 Training and the round trip](#7-training-and-the-round-trip) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- implement a log-mel front end and a polyphase resampler that match torchaudio to 1e-4,
  and say which of their constants matter (the periodic window, the HTK scale, the natural
  log, the centred frames) and which are convention;
- count frames: samples per second → log-mel frames → CTC frames → characters, and read a
  recogniser's shapes off a clip's duration (the accounting problem of §1);
- implement the CTC forward algorithm in log space so that it matches `torch.nn.functional.ctc_loss`
  to 1e-4 on ragged batches, and explain why the sum over an astronomical number of alignments
  costs $T(2S+1)$ cells (the derivation of §4);
- build a padding-invariant bidirectional encoder and a causal-plus-padding decoder from the
  same attention module, and prove both invariances with perturbation tests;
- write an autoregressive continuous-output model with a stop token, read the stop head's
  calibration off its loss weight, and separate the two reasons free-running speech comes out short;
- evaluate a generator with a recogniser as the judge, and report the judge's own error next to it.

**Budget.** Points are coding + written; hours assume you have done the base module.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Front end | 3 + 2 | 2 | CPU |
| §2 Text targets | 1 + 0 | 0.5 | CPU |
| §3 ASR encoder | 3 + 2 | 2 | CPU |
| §4 CTC | 3 + 2 (+ 1 optional) | 3 | CPU |
| §5 SpecAugment, WER | 1 + 0 | 0.5 | CPU |
| §6 TTS | 4 + 3 | 3 | CPU |
| §7 Training | 3 | 1 + waiting | about 1.5 GPU-hours (one H200) |
| **Total** | **19 + 9 = 28** | ~12 | |

---

## 0. Why a researcher should build this

Speech is where sequence modelling meets signal processing, and most of the ideas in modern
speech LMs are small once you have seen them with your hands:

| Idea | Where it shows up |
|---|---|
| Log-mel front end [3, 5] | Conformer-CTC and every mel-based TTS as here; Whisper is the same recipe with different constants (Slaney filters, `log10`, clamp, `(x+4)/4`); wav2vec 2.0 and HuBERT replace it with a conv encoder on raw waveform (§1, Appendix A) |
| Alignment-free training (CTC) [1] | ASR, OCR, and the "how do I train without knowing which frame is which letter" problem; RNN-T [2] and the diffusion LM objective of Module 3 (`modules/03_dlm/README.md`) are the same move with a different latent structure |
| Conv subsampling, bidirectional encoder [3] | Conformer-CTC (Conv2d 4x, as here), Whisper (Conv1d 2x), wav2vec 2.0 (its waveform conv stack does the subsampling) |
| SpecAugment [6] | the single biggest regulariser in speech; a data-augmentation idea you can port |
| Autoregressive mel with a stop token [7, 8, 9] | Tacotron 1/2, Transformer-TTS; the template for every AR continuous-output model (ours is the decoder-only variant, §6) |
| Prenet dropout at inference [8] | why AR regression models drift, and the trick that stops it |
| Griffin-Lim [10, 11] | the vocoder problem, and why neural vocoders [12, 13] replaced it |
| Round-trip evaluation [14, 15] | evaluating generation without a human: use a recogniser as the judge, as F5-TTS and CosyVoice do with Whisper |

![Figure 1](samples/fig_mirror.png)

*Figure 1. The two pipelines of this module and the loop that joins them. Top: a recording
becomes a transcript through the §1 front end (100 log-mel frames per second at 16 kHz), the §3
conv subsampler (25 frames per second) and bidirectional blocks, and the §4 CTC head (one
29-way distribution per frame). Bottom, right to left: a transcript becomes a recording through
the §6 decoder-only model (four 80-bin frames per step at 86 frames per second), the
pseudo-inverse of the mel filterbank and Griffin-Lim. The dashed arrows are the round trip: the
synthetic waveform is resampled and transcribed by the top row, and the two sentences are
compared by word error rate.*

**The bar.** Every from-scratch signal-processing routine must match torchaudio numerically.
The CTC loss must match torch's CTC to 1e-4. The trained models must produce measurable
results on held-out data: word error rate (WER) for ASR, and round-trip WER for TTS. §7 has
the numbers the reference implementation got.

**Not built.** Neural vocoders, discrete audio codecs and speech LMs over tokens (Module 11,
`modules/11_audio/README.md`, builds those), flow-matching TTS, self-supervised pretraining of
the encoder, streaming decoders, encoder-decoder ASR with attention. Appendix B says what each
is and why it is left out here.

**Recommended path.** §1 → §2 → §3 → §4 → §5, start `train-asr` (§7) while you do §6, then
`train-tts` and the round trip. §4 (CTC) and §6 (TTS) carry the most points and the most insight.

---

## 1. Setup

```
nano_everything/speech/skeleton.py    ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/speech/reference.py   ← full solution; peek only after a section passes
nano_everything/speech/train.py       ← prepare / train-asr / eval-asr / train-tts / roundtrip / transcribe / say / report
modules/06_speech/make_showcase.py    ← scored gallery of held-out examples (modules/06_speech/samples/showcase.md)
modules/06_speech/make_figures.py     ← Figures 1–3 of this handout
modules/06_speech/make_skeleton.py    ← regenerates the skeleton from the reference
modules/06_speech/test_speech.py      ← the grader; torchaudio and torch's CTC are the oracles
modules/06_speech/README.md           ← this handout (handout.pdf is the same text typeset)
modules/06_speech/samples.md          ← what the trained models produce (transcripts, spectrograms, WAVs)
modules/06_speech/samples/            ← figures, GIFs, WAVs and PNGs referenced here
```

Select the implementation with an environment variable:

```bash
SPEECH_IMPL=skeleton  python -m pytest modules/06_speech/test_speech.py -k "window or frame or spectrogram"   # your code
SPEECH_IMPL=reference python -m pytest modules/06_speech/test_speech.py                                       # sanity check the grader
```

The blocks always come from `nano_everything.core.modules` (the base model's `Linear`,
`RMSNorm`, `SwiGLU`, `RotaryPositionalEmbedding` and `scaled_dot_product_attention`). Tests run
on CPU in about one second at toy sizes ($d_\text{model} = 64$, 2 layers); torchaudio is needed
only by the tests. One part is marked *optional*: the prefix beam search at the end of §4.
Everything else is on the path to the trained models.

**Workflow.** Read the section, open the functions it names in `speech/skeleton.py`. Each stub
has a docstring that is the spec (arguments with shapes, return value, pitfalls the tests
catch) and a `# TODO` block listing the steps the reference takes and the grader command.
Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's
takeaway. Written parts of a problem go in a notebook or text file of your own; the answers
are in Appendix D, so check yourself only after writing.

**Data.** LJSpeech 1.1 [19] (13,100 clips of one speaker reading public-domain books, 24
hours, 22.05 kHz). All paths go through `NANO_DATA` (default `data/`): download and extract
to `data/speech/LJSpeech-1.1`, then precompute features once:

```bash
python -m nano_everything.speech.train prepare       # → data/speech/features_{asr,tts}.pt
```

This writes two feature files: ASR log-mels at 16 kHz (resampled with your §1 code; 100
frames/s, 80 bins) and TTS log-mels at the native 22.05 kHz (86 frames/s, 80 bins). Every
26th clip by id is held out (504 clips). Extra packages: `torchaudio` (tests only),
`soundfile` (reading wavs), `matplotlib` (plots). Training commands pick a GPU with
`CUDA_VISIBLE_DEVICES`; everything in "Try it" also runs on CPU.

**Notation.** $x[n]$ a waveform of $N$ samples at rate $f_s$; $B$ batch; $T$ log-mel frames,
$T'$ frames after subsampling (CTC frames); $F = n_\text{fft}/2 + 1$ FFT bins, $n_\text{mels} = 80$
mel bins; $S$ characters in a transcript, $C = 29$ output symbols including the blank
$\varepsilon$; $l$ a label sequence and $l'$ its blank-interleaved extension of length $2S + 1$;
$y_t(c)$ the recogniser's probability of symbol $c$ at frame $t$; $\pi$ a path (one symbol per
frame) and $\mathcal{B}$ the collapse map (merge repeats, delete blanks); $\alpha_t(s)$ the
forward variable; $r$ the TTS reduction factor and $M$ the number of decoder steps; $d$ is
$d_\text{model}$. Spectrograms are frequency-first `(B, F, T)` like torchaudio; model inputs are
time-first `(B, T, F)` like the Transformer.

**Frame accounting used throughout.** The two front ends and what one second of audio becomes:

| stage | ASR (16 kHz) | TTS (22.05 kHz) |
|---|---|---|
| samples per second | 16,000 | 22,050 |
| window / hop (samples) | 400 / 160 (25 ms / 10 ms) | 1024 / 256 (46.4 ms / 11.6 ms) |
| log-mel frames per second | 100 | 86.1 |
| numbers per second in log-mel | $80 \times 100 = 8{,}000$ | $80 \times 86.1 = 6{,}890$ |
| model steps per second | 25 CTC frames (4x conv subsampling) | 21.5 decoder steps ($r = 4$ frames per step) |
| symbols per second | about 15 characters (71 in the 4.58 s clip of §1) | the same text, read in reverse |

The recogniser therefore sees 1.6 CTC frames per character, and the synthesiser writes 320
numbers per step while reading the text as a prefix. Every shape in the module follows from
this table.

---

## §1 The audio front end

**Background.** A waveform is 16,000 numbers per second; a Transformer wants a few hundred
vectors per second whose distances mean something. The log-mel spectrogram is that
representation. Slice the signal into overlapping frames of $n_\text{fft}$ samples every $h$
samples, *centred* so that frame $t$ sits on sample $t h$ (the signal is reflect-padded by
$n_\text{fft}/2$ on both sides first), and window each frame:

```math
x_t[n] = w[n]\, \tilde{x}[t h + n], \qquad n = 0, \dots, n_\text{fft} - 1, \qquad
T = 1 + \lfloor N / h \rfloor,
\qquad (1)
```

where $\tilde{x}$ is the padded signal and $w$ is the *periodic* Hann window,

```math
w[n] = \tfrac{1}{2} - \tfrac{1}{2} \cos\!\big(2\pi n / n_\text{fft}\big),
\qquad (2)
```

periodic (divide by $n_\text{fft}$, not $n_\text{fft} - 1$) so that the windows summed over hops
are constant when the hop divides $n_\text{fft}$ (as at the §6 hop of $n_\text{fft}/4$), which is
what makes the STFT invertible there. The power spectrogram is the
squared magnitude of the one-sided discrete Fourier transform of each frame,

```math
X[f, t] = \Big| \sum_{n=0}^{n_\text{fft}-1} x_t[n]\, e^{-2\pi i f n / n_\text{fft}} \Big|^2,
\qquad f = 0, \dots, n_\text{fft}/2,
\qquad (3)
```

$F = n_\text{fft}/2 + 1 = 201$ bins at $n_\text{fft} = 400$. The ear's frequency resolution is
roughly linear below 1 kHz and logarithmic above; the mel scale encodes that,

```math
\mathrm{mel}(f) = 2595 \log_{10}\!\big(1 + f / 700\big),
\qquad (4)
```

(the HTK form; Slaney's variant, which librosa and Whisper use, is linear to 1 kHz and
logarithmic above with a different constant). Place $n_\text{mels} + 2$ points equally spaced in
mel between 0 and $f_s / 2$, convert them back to Hz as $f_0 < f_1 < \dots < f_{n_\text{mels}+1}$,
and make one triangular filter per interior point, evaluated at the FFT bin frequencies
$f_k = k f_s / (2 (F - 1))$:

```math
H_m[k] = \max\!\Big(0,\ \min\!\Big(\frac{f_k - f_{m-1}}{f_m - f_{m-1}},\ \frac{f_{m+1} - f_k}{f_{m+1} - f_m}\Big)\Big),
\qquad m = 1, \dots, n_\text{mels} .
\qquad (5)
```

The filters are *not* normalised (torchaudio's `norm=None`; Whisper's Slaney filters are
scaled to unit area). Pool the power spectrogram through the filterbank, floor it and take the
natural log:

```math
\mathrm{LogMel}[m, t] = \log \max\!\Big( \sum_{k=0}^{F-1} H_m[k]\, X[k, t],\ 10^{-5} \Big).
\qquad (6)
```

Here you match torchaudio's defaults exactly (HTK scale, unnormalised triangles, natural log
of the power floored at $10^{-5}$, so silence is $\log 10^{-5} \approx -11.5$), which is the
Kaldi-fbank convention Conformer recognisers train on and what the released checkpoints
expect; the training script then standardises each mel bin with the mean and standard
deviation measured on the training set. Whisper's front end (`whisper/audio.py`,
`log_mel_spectrogram`) [5] is the same recipe at the same constants (16 kHz, $n_\text{fft}$ 400,
hop 160, 80 bins) but not the same numbers: Slaney-scale filters normalised to unit area,
$\log_{10}$ of the power, a floor at 8 below the utterance maximum (80 dB of dynamic range,
since these are power units), then $(x + 4) / 4$ as a fixed normalisation instead of dataset
statistics, zero-padding to 30 s, and 128 bins in large-v3. Feed §1's features to a Whisper
checkpoint and you get garbage; the two share the structure, not the values.

LJSpeech is recorded at 22.05 kHz and the recogniser runs at 16 kHz, so you also resample.
Reduce the two rates by their gcd to $o : n$ (441 : 320 here); then one block of $o$ input
samples becomes $n$ output samples. Output phase $`i \in \{0, \dots, n-1\}`$ is a windowed sinc
low-pass filter centred on its own position, evaluated at the input sample positions $k$:

```math
h_i[k] = \frac{f_b}{o}\, \mathrm{sinc}(\tau)\, \cos^2\!\Big(\frac{\pi \tau}{2 W}\Big),
\qquad \tau = f_b \Big(\frac{k}{o} - \frac{i}{n}\Big), \quad |\tau| \le W,
\qquad (7)
```

with $f_b = 0.99 \min(o, n)$ the pass-band width in cycles per block, so the low-pass cuts off
at $f_b / 2$, 99% of the lower Nyquist frequency ($\mathrm{sinc}(f_b t)$ passes
$|f| < f_b / 2$), $W = 6$ zero crossings of half-width, and
$\mathrm{sinc}(\tau) = \sin(\pi\tau) / (\pi\tau)$. The $n$
kernels stack into one `conv1d` weight of shape $(n, 1, 2\lceil W o / f_b \rceil + o)$ applied
with stride $o$, and the $n$ output channels are interleaved in time. This is exactly
torchaudio's `resample` with `sinc_interp_hann`, and the test demands it to 1e-5.

**Spec.** `hann_window(n)` (eq. 2); `frame_signal(wav, n_fft, hop)` → `(B, T, n_fft)` with
centred reflect padding (eq. 1); `stft_magnitude(wav, n_fft, hop, power)` → `(B, F, T)` (eq. 3,
`power=1` for magnitude); `mel_filterbank(n_freqs, n_mels, sample_rate)` → `(F, n_mels)`
(eqs. 4–5); `log_mel_spectrogram(wav, sample_rate, n_fft, hop, n_mels)` → `(B, n_mels, T)`
(eq. 6); `resample(wav, orig_sr, new_sr)` (eq. 7). Every one of these must match the
torchaudio routine named in its docstring.

> **Problem (front_end): The log-mel front end and the resampler (3 + 2 points)**
>
> (a) Implement `hann_window`, `frame_signal`, `stft_magnitude`, `mel_filterbank`,
> `log_mel_spectrogram` and `resample` (3 points). **Deliverable:** code in
> `nano_everything/speech/skeleton.py` passing
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k "window or frame or spectrogram or filterbank or log_mel or resample"
> ```
> `test_hann_window_matches_torch` is to 1e-6; `test_spectrogram_matches_torchaudio` (both
> powers) and `test_mel_filterbank_matches_torchaudio` are to 1e-4; `test_log_mel_matches_torchaudio`
> is to 1e-3; `test_resample_matches_torchaudio` is to 1e-5 and also checks that a 440 Hz tone
> is still a 440 Hz tone afterwards. `test_frame_count_and_centering` checks that the middle
> sample of frame 10 is sample 1600 of the signal.
>
> (b) *Written: frame accounting from the waveform to the characters* (2 points). The
> held-out clip LJ001-0053 lasts 4.58 s and its transcript, "they must be considered to have
> ended the age of fine printing in italy", has 71 characters (spaces included, no two
> adjacent characters equal). For the ASR front end (16 kHz, $n_\text{fft} = 400$, hop 160, 80
> bins, 4x conv subsampling with $T' = \lceil \lceil T/2 \rceil / 2 \rceil$) compute the number
> of samples, log-mel frames, CTC frames and CTC frames per character, and the attention score
> entries one forward pass computes ($T'^2$ per head per layer, 6 heads, 8 layers). Then do the
> same for Whisper-base, which zero-pads every clip to 30 s before the same STFT (and drops the
> last STFT frame, so a 30 s window is an even number of frames), subsamples 2x with a strided
> `Conv1d`, and has 6 encoder layers of 8 heads [5]. **Deliverable:** a table
> with one row per quantity and two columns (this module, Whisper-base), and one sentence on
> what fraction of Whisper's encoder positions carry speech for this clip.

**Notice.** The front end is fixed signal processing, not learned, and the reason is worth
knowing rather than inheriting. It does three things that are hard to learn from 24 hours of
audio and nearly independent of the data: the STFT magnitude makes the representation
invariant to small shifts (moving a 25 ms frame by a few samples barely changes it), the mel
pooling matches the ear's frequency resolution, and the log compresses a 60+ dB dynamic range
into values a Transformer can normalise. It also *discards* the phase, which is fine for
recognition and fatal for synthesis (§6 has to invent a phase back with Griffin-Lim). That
split predicts what happens when the front end is learned: Sainath et al. [21] trained a
filterbank from raw waveform for recognition and found its filters came out spaced like a mel
bank; wav2vec 2.0's seven-layer strided conv encoder over raw waveform (20 ms stride, no mel
bank anywhere; HuBERT [18] uses the same stack) [4] is the modern instance of that design,
pretrained and then fine-tuned for recognition, while neural codecs built for reconstruction
(SoundStream, EnCodec [22, 23]) keep the phase
and pay for it with adversarial and perceptual losses. Fixed, lossy features win when the task
throws information away; learned ones win when the task must keep it. Resampling is the one
place where details bite: naive linear interpolation aliases, and a recogniser trained on
properly band-limited audio quietly loses accuracy on aliased input.

---

## §2 Text targets

**Background.** Character targets make the ASR output space tiny (29 symbols including the
CTC blank) and need no tokenizer. Production systems use BPE over characters for longer units,
which shortens the output sequence and lets CTC emit a syllable per frame; the mechanics are
identical. wav2vec 2.0 fine-tunes on characters exactly as here [4]; NeMo's Conformer-CTC uses
SentencePiece BPE; Whisper reuses GPT-2's byte-level BPE [5]. The one constraint CTC puts on
the target alphabet is in §4: the output sequence must be shorter than the frame sequence,
$S + (\text{adjacent repeats}) \le T'$, which 1.6 CTC frames per character satisfies for every
LJSpeech clip and a BPE vocabulary satisfies with room to spare.

**Spec.** `normalize_text`: lower-case, map curly single quotes to the apostrophe and delete
curly double quotes, keep `a-z`, space and apostrophe, turn everything else into a space,
collapse whitespace and strip. `CharVocab`: `symbols[0]` is the blank,
then space, apostrophe, `a`–`z`; `encode` normalises first and never emits the blank; `decode`
drops blanks and *keeps* repeats (collapsing is the decoder's job, §4).

> **Problem (text_targets): Normalisation and the character vocabulary (1 point)**
>
> (a) Implement `normalize_text`, `CharVocab.encode` and `CharVocab.decode` (1 point).
> **Deliverable:** code passing
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k vocab
> ```
> `test_normalize_and_vocab_roundtrip` is exact: `"Printing, in the only sense—with which we're
> concerned!"` must become `"printing in the only sense with which we're concerned"`, encode to
> 53 ids none of which is 0, and decode back; `decode([0, 5, 5, 0, 1])` must keep both 5s.

**Notice.** Normalisation is part of the metric, not a preprocessing detail. WER in §5 is
computed on normalised text on *both* sides, so every choice here (is `we're` one word? does
a hyphen split a word?) moves the number. Whisper ships a 300-line English normaliser
(`normalizers/english.py`) for exactly this reason, and results from different papers are
comparable only when they share one.

---

## §3 The ASR encoder

**Background.** Speech is bidirectional: the frame for "s" in "cats" is easier to read knowing
what follows. So the encoder is the base Transformer *without* the causal mask, with a padding
mask instead, over frames that were first subsampled 4x by two strided convolutions (100
frames/s is too many; 25/s is about two per phoneme). The subsampler is the Conformer one
(ESPnet's `Conv2dSubsampling`: two `Conv2d(k=3, s=2)` layers with 64 channels, each followed
by an activation (SiLU here, ReLU in ESPnet), 4x in time [3]; Whisper instead
uses two `Conv1d` layers for 2x). With padding 1, a `k=3, s=2` convolution maps $L$ frames to
$\lceil L / 2 \rceil$, so

```math
T' = \Big\lceil \tfrac{1}{2} \big\lceil \tfrac{T}{2} \big\rceil \Big\rceil
= \Big\lfloor \tfrac{\lfloor (T + 1) / 2 \rfloor + 1}{2} \Big\rfloor,
\qquad (8)
```

and output frame $j$ sees input frames $4j - 3, \dots, 4j + 3$ (each conv sees $2i - 1 .. 2i + 1$
for output $i$). The channel axis (64) and the 20 remaining mel bins are flattened and projected
to $d$. Attention is the base model's with an explicit boolean mask $`m_{ij} \in \{0, 1\}`$ (True =
query $i$ may attend key $j$):

```math
o_i = \sum_j \mathrm{softmax}_j\!\Big(\frac{q_i \cdot k_j}{\sqrt{d_h}} + \log m_{ij}\Big) v_j,
\qquad q_i = W_q x_i,\ k_j = W_k x_j,\ v_j = W_v x_j,
\qquad (9)
```

with RoPE applied to $q$ and $k$ at positions $0, \dots, T' - 1$ and $\log 0 = -\infty$, so
masked keys get probability exactly 0. For ASR the mask is the key-padding mask alone,
$`m_{ij} = [\, j < T'_b \,]`$, broadcast over queries and heads. The block is the base model's
pre-norm block,

```math
x \leftarrow x + \mathrm{Attn}(\mathrm{RMSNorm}(x), m), \qquad
x \leftarrow x + \mathrm{SwiGLU}(\mathrm{RMSNorm}(x)),
\qquad (10)
```

which is a simplification: a Conformer block adds a depthwise-conv module and macaron
half-step FFNs around the attention, Whisper's encoder is a plain pre-norm Transformer with
GELU FFNs and sinusoidal positions, and wav2vec 2.0 gets its positions from a wide grouped conv.
Nothing in this module depends on that choice, and Appendix A lists it. A final RMSNorm, a
`Linear(d, 29)` head and a float32 log-softmax give one distribution per CTC frame.

**Spec.** `Attention(d_model, num_heads, rope).forward(x, mask)` with a bool `(B, 1, T, T)` or
`(B, 1, 1, T)` mask (eq. 9), built from the repo's `Linear`, RoPE and
`scaled_dot_product_attention`; `Block.forward(x, mask)` (eq. 10); `padding_mask(lengths, T)` →
bool `(B, 1, 1, T)`; `ConvSubsample.out_length` (eq. 8) and `ConvSubsample.forward(mels (B, T, 80))`
→ `(B, T', d)`; `ASRModel.forward(mels, lengths)` → `(log_probs (B, T', 29), out_lengths)`.
Padded frames must not influence valid frames.

![Figure 2](samples/fig_subsample.png)

*Figure 2. The conv subsampler's receptive field and the padding-invariance test. Each stride-2
convolution with padding 1 lets output $i$ see inputs $2i - 1 .. 2i + 1$, so after two of them
output $j$ sees inputs $4j - 3 .. 4j + 3$ (eq. 8). In the test the second item of a two-item
batch has 60 valid input frames and therefore 15 valid output frames; output frame 14 sees
input frames 53–59, so frame 60 is the first frame no valid output may depend on, and the test
perturbs exactly from there (the figure shows the same geometry at 24 valid frames of 40).*

> **Problem (asr_encoder): A padding-invariant bidirectional encoder (3 + 2 points)**
>
> (a) Implement `Attention.forward`, `Block.forward`, `padding_mask`, `ConvSubsample.out_length`,
> `ConvSubsample.forward` and `ASRModel.forward` (3 points). **Deliverable:** code passing
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k "subsample or asr_forward"
> ```
> `test_subsample_lengths` checks eq. 8 against the real convolution for $`T \in \{1, 2, 3, 4, 5, 97, 400\}`$.
> `test_asr_forward_shapes_and_padding_invariance` runs a batch of lengths 100 and 60, checks
> the shapes `(2, 25, 29)` and lengths `[25, 15]`, checks that every frame's probabilities sum to
> one, then re-randomises the padded frames of item 1 (frames 60–99, scaled by 5) and requires
> its 15 valid outputs unchanged to 1e-4 and item 0 unchanged to 1e-6.
>
> (b) *Written: parameter accounting for the reference recogniser* (2 points). The trained
> recogniser has 8 blocks with $d = 384$, 6 heads, $d_\text{ff} = 1536$, a `ConvSubsample`
> with 64 channels over 80 mel bins, a final RMSNorm and a 29-way head. The base model's
> `Linear` has no bias, `RMSNorm` has one weight vector, `SwiGLU(d, d_ff)` has three
> matrices, RoPE has no parameters, and `nn.Conv2d` has a bias. Count the parameters of one block, of the subsampler
> (eq. 8 gives the surviving mel bins), and of the whole model; compare with the 19.4M the
> training script prints. **Deliverable:** a table with one row per component (attention, FFN,
> norms, conv1, conv2, projection, final norm, head, total) and the fraction of the total that
> sits in the FFNs.

**Notice.** The padding-invariance test is the one people fail. If any padded frame leaks into
a valid frame's output, the model's predictions depend on what else happens to be in the batch,
and batched evaluation will not match single-utterance evaluation. This is the same
batch-invariance problem as in Module 1 (`modules/01_engine/README.md`), from the other
direction. Two places leak in practice: a mask built from the *input* lengths rather than
`out_length(lengths)` (off by the subsampling), and an attention that adds a large negative
number instead of $-\infty$ for masked keys (then a 5x-scaled garbage frame still gets a
probability of $e^{-10^4}$, fine, but a `-1e4` bias with bf16 scores does not). The conv
subsampler itself *is* allowed to mix frames 60–63 into output 15, because output 15 is padding
too; the test is careful to check only outputs 0–14.

---

## §4 CTC: training without alignments

**Background.** The encoder emits 25 frames per second; the transcript has about 15
characters per second; nobody tells you which frame is which character. CTC [1] introduces a
blank symbol $\varepsilon$ and defines a *path* $`\pi \in \{1..C\}^{T}`$ as one symbol per frame.
The collapse map $\mathcal{B}$ merges repeated symbols and then deletes blanks, so that
$\mathcal{B}(\text{z z} \varepsilon \text{ o } \varepsilon \text{ o o}) = \text{zoo}$, and the
probability of a transcript is the sum over every path that collapses to it:

```math
p(l \mid x) = \sum_{\pi \in \mathcal{B}^{-1}(l)} \prod_{t=0}^{T-1} y_t(\pi_t).
\qquad (11)
```

The sum has an astronomical number of terms (Problem (ctc) part (b) counts them), and a
dynamic program computes it in $O(T S)$. Interleave blanks into the label,
$l' = (\varepsilon, l_1, \varepsilon, l_2, \dots, l_S, \varepsilon)$ of length $2S + 1$, and let
$\alpha_t(s)$, for states $s = 0, \dots, 2S$, be the total probability of all length-$(t+1)$
path prefixes that collapse to the labels among $l'_0, \dots, l'_s$ and end in state $s$. A path
can stay in its state, move
to the next state, or skip a blank, and the skip is allowed only when the target label differs
from the label two states back (otherwise the two copies would merge):

```math
\begin{aligned}
\alpha_t(s) &= y_t(l'_s) \cdot \Big( \alpha_{t-1}(s) + \alpha_{t-1}(s-1)
+ \big[\, l'_s \ne \varepsilon \ \wedge\ l'_s \ne l'_{s-2} \,\big]\, \alpha_{t-1}(s-2) \Big), \\
\alpha_0 &= \big( y_0(\varepsilon),\ y_0(l_1),\ 0,\ \dots \big),
\end{aligned}
\qquad (12)
```

and the loss reads the two states a complete path may end in at the sequence's own last frame,

```math
\mathcal{L}_\text{CTC} = -\log p(l \mid x) = -\log\big( \alpha_{T-1}(2S) + \alpha_{T-1}(2S - 1) \big).
\qquad (13)
```

![Figure 3](samples/fig_ctc_trellis.png)

*Figure 3. The trellis of eq. 12 for the label "zoo" over 7 frames. States run upward through
$`l' = \varepsilon\, z\, \varepsilon\, o\, \varepsilon\, o\, \varepsilon`$; every reachable state
at frame $t$ receives its own value and the one below (blue) from frame $t - 1$, and a label
state also receives the one two below (black) when that label differs from the one two states
back. The red dashed skip from the first "o" to the second is forbidden: the path must pass
through the blank, or the two o's collapse into one. Greyed cells lie on no complete path:
the start states are 0 and 1, the end states are $2S - 1$ and $2S$, and a path can climb at
most two states per frame.*

Everything is done in log space: products become sums, the sum of three terms becomes a
`logsumexp`, and impossible states hold a large finite negative number rather than $-\infty$,
because the gradient of `logsumexp` through an all-$-\infty$ row is NaN and the padded states of
the shorter targets in a batch are exactly such rows. The recursion runs for all $B$ sequences
at once over the padded $(B, 2S_\text{max} + 1)$ state vector; each sequence's loss is read out
at its own last frame $T_b - 1$ and its own end states $2S_b$ and $2S_b - 1$.

Decoding is the reverse question. *Greedy* (best-path) decoding takes the argmax symbol per
frame and collapses: it finds the most probable *path*, which is not the most probable *label
sequence*, because many paths collapse to one sequence. *Prefix beam search* [2, 24] searches
over label prefixes and merges paths as it goes: each prefix carries two scores, the total
probability of paths ending in a blank and of paths ending in a non-blank, and extending a
prefix by the same symbol as its last one is allowed only from the blank-ending score (the
non-blank-ending paths are "still saying" that symbol). The split is forced by the same rule
as the bracket in eq. 12.

**Spec.** `ctc_loss(log_probs (T, B, C), targets (B, S), input_lengths, target_lengths, blank=0)`
→ `(B,)` per-sequence negative log-likelihood (eqs. 12–13), differentiable. `ctc_greedy_decode(log_probs (B, T, C), lengths)`
→ one `list[int]` per sequence: argmax per frame, collapse repeats, drop blanks.
`ctc_prefix_beam_search(log_probs (T, C), beam, blank)` → the best prefix of one sequence.

> **Problem (ctc): The forward algorithm and greedy decoding (3 + 2 points)**
>
> (a) Implement `ctc_loss` and `ctc_greedy_decode` (3 points). **Deliverable:** code passing
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k "ctc and not beam"
> ```
> `test_ctc_loss_matches_torch` compares against `torch.nn.functional.ctc_loss(reduction="none")`
> to 1e-4 on a batch of four with input lengths 30, 22, 30, 15, target lengths 9, 5, 1, 7 and
> one repeated label, and then checks that the gradient through your loss is finite.
> `test_ctc_greedy_decode_collapses` decodes the frames `a a ε a b b ε ε c` to `a a b c` and,
> with `lengths = 4`, to `a a`.
>
> (b) *Written: how many alignments does the DP sum?* (2 points). (i) For a label sequence of
> $S$ symbols with no two adjacent symbols equal, show that the number of length-$T$ paths
> collapsing to it is $\binom{T + S}{2S}$. (Hint: a path is an alternation of optional blank
> runs and mandatory label runs; count the run lengths.) Check it on the test's example, three
> frames and the label "1", which the test comment lists as six paths. (ii) Evaluate it for
> the LJ001-0053 clip of Problem (front_end), $T' = 115$ CTC frames and $S = 71$ characters, and
> compare with the number of cells the recursion of eq. 12 fills. (iii) Show in two lines that
> $\sum_l p(l \mid x) = 1$ when every $y_t(\cdot)$ is a distribution, so the recursion needs no
> normalising constant. **Deliverable:** a derivation of at most ten lines plus the two numbers.

**Notice.** Three things worth carrying away.

1. *Marginalising over alignments is the whole idea.* Every alignment-free loss since (RNN-T [2],
   and in a different way the diffusion LM objective of Module 3) is a variant of "sum over
   latent structure with a dynamic program".
2. *Greedy decoding is not MAP decoding.* The most probable path and the most probable label
   sequence differ because many paths collapse to one sequence. The gap is usually small for
   peaked CTC posteriors, which is why greedy is the default, and it matters as soon as you add
   a language model.
3. *The repeated-label rule.* "ll" in "hello" needs a blank between the two l's; without the
   $l'_s \ne l'_{s-2}$ condition the forward algorithm silently allows collapsing them and the
   loss is wrong while looking perfectly reasonable. Figure 3 is that bracket drawn.

The training script uses torch's CTC for speed after verifying yours matches; your Python
loop over $T$ is correct and about ten times slower on CPU at the training batch shape
($T' = 115$, 50 clips, $S = 71$: 18 ms against 2 ms for `F.ctc_loss`), and the gap widens on a
GPU, where the loop launches $T'$ small kernels in sequence.

> **Problem (ctc_beam): Prefix beam search, optional (1 point)**
>
> (a) Implement `ctc_prefix_beam_search` (1 point). **Deliverable:** code passing
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k beam
> ```
> `test_ctc_prefix_beam_search_agrees_with_greedy_when_peaked_and_merges_paths` has one case
> where the best *path* is all blanks while the best *prefix* is a label (two frames with
> $p(\varepsilon) = 0.55$: the prefix "1" collects $0.45^2 + 2 \cdot 0.45 \cdot 0.55 = 0.6975$
> against $0.3025$ for the empty string), so greedy gets it wrong and beam search right.
> `test_ctc_prefix_beam_search_repeated_label_needs_a_blank` has $p(1) = 0.9$ on three frames:
> the answer is `[1]` (probability 0.918) and not `[1, 1]` (0.081, the single path `1 ε 1`);
> a decoder that extends a repeated label from the prefix's total score instead of its
> blank-ending score returns `[1, 1]`.

Why optional: without a language model the beam changes nothing measurable on this data (§7:
WER 0.062 beam versus 0.063 greedy on the same 100 clips). It earns its place once you add an
n-gram LM to the prefix scores [24], which is the natural extension if you want one.

---

## §5 SpecAugment and word error rate

**Background.** Speech datasets are small by LM standards (24 hours here). SpecAugment [6]
masks random frequency bands and time spans of the input spectrogram and remains the most
effective regulariser in ASR: two frequency masks of up to 15 bins and two time masks of up to
5% of the utterance, per utterance, per step. The masked cells are set to the mean of that
utterance's valid frames, not to zero, for a reason the Notice explains. Word error rate is
edit distance over words, normalised by the number of reference words,

```math
\mathrm{WER} = \frac{\#\text{substitutions} + \#\text{deletions} + \#\text{insertions}}{N_\text{ref}},
\qquad (14)
```

summed over the corpus before dividing (so long utterances weigh more), and it can exceed 1.
Character error rate is the same with characters.

**Spec.** `spec_augment(mels (B, T, F), lengths, num_freq_masks=2, max_freq=15, num_time_masks=2,
max_time_frac=0.05, generator)` fills masks with the mean of the utterance's valid frames and
never touches frames beyond `lengths`; `edit_distance(a, b)` (Levenshtein);
`word_error_rate(hyps, refs)` (eq. 14, corpus-level).

> **Problem (specaugment_wer): Masking in the right units, and the metric (1 point)**
>
> (a) Implement `spec_augment`, `edit_distance` and `word_error_rate` (1 point).
> **Deliverable:** code passing
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k "spec_augment or wer"
> ```
> `test_spec_augment_masks_within_bounds_and_fills_with_the_mean` puts garbage (+20) into the
> padding of a 120-frame utterance in a 200-frame batch and requires every masked cell to equal
> the mean of the *valid* frames, at most $2 \times 15$ fully masked columns and $2 \times 10$
> fully masked rows, and nothing changed beyond frame 120. `test_edit_distance_and_wer` checks
> kitten → sitting = 3 and that `["a b c", "x"]` against `["a b d", "x y"]` is $2/5$, not the
> mean of $1/3$ and $1/2$.

**Notice.** Masking with the mean rather than zero matters in log-mel space: zero is a very
loud value there ($\log 1 = 0$ while silence is about $-11.5$), so a zero mask is not "missing
information", it is "a burst of white noise". Park et al. [6] zero the masks *after* mean
normalisation, which is the same thing; the training script here applies SpecAugment after
per-bin standardisation too, so the fill is close to zero in practice, but the function is
specified in the units it receives. Augmentations have to be expressed in the units the model
sees.

---

## §6 TTS as the mirror problem

**Background.** Turn the arrow around: text in, mel frames out. The classic autoregressive
recipe (Tacotron 1 and 2 [7, 8], Transformer-TTS [9]) predicts the next $r$ mel frames from the
text and the frames so far, plus a stop probability. Three details carry the system: the
*reduction factor* $r$ (predict 4 frames per step: fewer steps, easier alignment; this is
Tacotron 1's trick, $r = 2$ in that paper, and Tacotron 2 went back to $r = 1$), the *prenet*
with dropout 0.5 that stays on at inference (it injects noise so the model cannot copy the
previous frame and drift), and the *stop token* (regression has no end-of-sequence symbol).

Be precise about what you are building, because it is not Tacotron 2. Tacotron 2 is an
encoder–attention–decoder: a conv + BiLSTM text encoder, a 2-layer LSTM decoder reading the
encoder through location-sensitive attention, $r = 1$, a 5-layer conv *postnet* that refines
the predicted mel, MSE loss, and a WaveNet vocoder. Transformer-TTS keeps that encoder–decoder
shape and swaps the LSTMs for Transformer blocks with cross attention. What you build here is
the decoder-only relative: `[text chars][GO][mel chunks]` in one causal Transformer with
Transformer-TTS-style blocks, Tacotron 1's reduction factor, L1 loss, no postnet and no cross
attention; it is the way a VLM (Module 2, `modules/02_vlm/README.md`) interleaves modalities and the way VALL-E [25] and
CosyVoice [15] lay out their autoregressive stage, except that our frames are continuous mels
rather than codec tokens. Appendix A has the row-by-row comparison.

![Figure 4](samples/fig_tts_layout.png)

*Figure 4. Left: the single causal sequence the TTS model runs over. Text characters get
`text_emb` plus segment embedding 0; mel chunks (four 80-bin frames flattened to 320 numbers)
go through the prenet and get segment embedding 1; the GO chunk is all zeros. Each mel
position predicts the *next* chunk and a stop logit, so the chunk at position $j$ is the
teacher-forced ground truth $j - 1$ and the target is chunk $j$. Right: the mask is causal
∧ key-padding, `(B, 1, S+M, S+M)`. Text padding sits between the text and the mel segment,
so it must be masked as a key for every query; the test re-randomises it and demands identical
mel outputs.*

The training loss is L1 on the mel chunks plus a binary cross-entropy on the stop logit with a
positive weight $w = 8$, because the positive class happens once per utterance, the stop term
scaled by $\lambda = 0.5$ (`--stop-coef`) against the L1:

```math
\mathcal{L}_\text{TTS} = \frac{1}{M F r} \sum_{j, k} \big| \hat{m}_{j,k} - m_{j,k} \big|
\;+\; \frac{\lambda}{M} \sum_{j} \Big( - w\, s_j \log \sigma(\hat{s}_j) - (1 - s_j) \log\big(1 - \sigma(\hat{s}_j)\big) \Big),
\qquad (15)
```

with $s_j = 1$ only at the final step; both sums run over the $M$ valid steps of each utterance,
not the padding. The weight has a side effect worth deriving ($\lambda$ does not: it scales the
whole stop term and leaves its minimiser alone). If the true stop probability at a step is $p$,
the value of $\sigma$ that minimises the weighted BCE is not $p$ but

```math
\sigma^\star = \frac{w p}{w p + (1 - p)},
\qquad (16)
```

so the inference rule "stop when $\sigma > 0.5$" fires at a true probability of $p = 1 / (1 + w)$,
one ninth for $w = 8$. Problem (tts) part (c) asks for the derivation; §7 measures the effect.

Then audio: the model outputs mels, not waveforms. The log-mel is exponentiated, mapped back to
a linear power spectrogram through the pseudo-inverse of the filterbank, $P \approx
\max(0, H^{+} \mathrm{Mel})$, and its square root is a magnitude $A$ whose phase is lost.
Griffin-Lim [10] recovers a phase that is *consistent* with $A$ by alternating projections.
Let $c_n$ be the STFT rebuilt at round $n$ and $\tilde{c}_n$ the phase estimate fed into round
$n + 1$; start from $\tilde{c}_0 = e^{i\phi}$ with a random $\phi$ and $c_0 = 0$, then

```math
c_{n+1} = \mathrm{STFT}\Big(\mathrm{ISTFT}\Big(A \odot \frac{\tilde{c}_n}{|\tilde{c}_n|}\Big)\Big),
\qquad
\tilde{c}_{n+1} = c_{n+1} - \frac{\gamma}{1 + \gamma}\, c_n \ \ (\text{fast Griffin-Lim}, \gamma = 0.99).
\qquad (17)
```

With $\gamma = 0$ this is the original algorithm; the momentum term [11] extrapolates along the
last step and converges in far fewer rounds (on the test's 0.6 s signal, 32 iterations with
momentum reach a spectral convergence of 0.13, which the plain iteration has not reached after
100). The reference default is 32 iterations; `say` and `roundtrip` use 60. Quality is measured
by spectral convergence $`\| |c| - A \| / \| A \|`$. This is the stand-in for
a neural vocoder: Tacotron 2 used a WaveNet conditioned on the mel, today's systems use
HiFi-GAN or Vocos [12, 13], and the difference is the metallic timbre you will hear in "Try it".
Module 11 (`modules/11_audio/README.md`) builds the neural codec that replaces this step and
the token-based TTS that goes with it.

**Spec.** `TTSModel._run(text (B, S), text_lengths, mel_in (B, M, F·r))` → `(B, M, d)` hidden
states of the mel positions, with mask = causal ∧ key-padding (Figure 4); `forward(...)` →
`(mel_pred (B, M, F·r), stop_logits (B, M))`; `generate(text (1, S), max_steps, min_steps)` →
`(1, M·r, F)` autoregressive from an all-zero GO chunk, stopping after the first chunk whose
`sigmoid(stop) > 0.5` once `min_steps` chunks exist (that chunk is kept) or after `max_steps`,
so $M$ lies in $[\text{min\textunderscore steps}, \text{max\textunderscore steps}]$;
`mel_to_linear(mel_power (B, 80, T), fbank (F, 80))` via `pinv`; `griffin_lim(magnitude (B, F, T),
n_fft, hop, n_iter, momentum, generator)` (eq. 17; the generator draws the initial phase) →
`(B, (T-1)·hop)`; `log_mel_to_audio(log_mel, sample_rate, n_fft, hop, n_iter, generator)` chaining
exp → `mel_to_linear` → sqrt → `griffin_lim`. The prenet wrapper
`_prenet` (given) forces dropout on.

> **Problem (tts): A decoder-only mel model, a stop token and a phase (4 + 3 points)**
>
> (a) Implement `TTSModel._run`, `TTSModel.forward`, `TTSModel.generate`, `mel_to_linear`,
> `griffin_lim` and `log_mel_to_audio` (4 points). **Deliverable:** code passing
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k "tts or mel_to_linear or griffin"
> ```
> `test_tts_shapes_and_causality` perturbs mel steps $\ge 5$ (outputs at steps $< 5$ must not
> move, to 1e-5, with the same dropout seed) and re-randomises the text padding of item 1
> (its outputs must not move). `test_tts_generate_stops_on_the_stop_token` forces the stop
> logit to $+10$ and $-10$ and expects exactly `min_steps · r` and `max_steps · r` frames.
> `test_mel_to_linear_is_a_left_inverse_on_smooth_spectra` re-projects the recovered power
> through the filterbank to 1e-3. `test_griffin_lim_converges_like_torchaudio` requires
> spectral convergence below 0.15 after 32 iterations and within 0.05 of torchaudio's, and that
> a 440 Hz tone survives log-mel → audio.
>
> (b) *Written: bits per second along the mirror* (2 points). For the LJ001-0053 clip
> (4.58 s, 71 characters, 395 TTS frames at 22.05 kHz with hop 256), compute the bit rate
> of (i) the text at $\log_2 29$ bits per character, (ii) the TTS log-mel at 80 bins per frame
> in 16-bit floats, (iii) the 16-bit PCM waveform, and the number of decoder steps at $r = 4$.
> Give the expansion factor from text to mel and from mel to waveform. For context, neural
> codecs sit between: EnCodec runs at 1.5–24 kbit/s [23] and Moshi's Mimi codec at 1.1 kbit/s
> [20]. **Deliverable:** a table with one row per representation (bit/s, numbers or symbols
> per second) and one sentence on which stage of this module's pipeline adds the most
> information and where it comes from.
>
> (c) *Written: what the stop threshold really is* (1 point). Derive eq. 16 by minimising the
> weighted BCE of eq. 15 at one step over $\sigma \in (0, 1)$ for a fixed true stop probability
> $p$, give the true probability at which $\sigma^\star = 0.5$ for $w = 8$, and the threshold on
> $\sigma$ that would fire at $p = 0.5$. **Deliverable:** a derivation of at most six lines and
> the two numbers.

**Notice.** The round trip is the evaluation idea to keep. There is no ground truth for "does
this synthetic speech say the sentence"; a recogniser is a cheap, consistent judge, and the
same trick (a model as the metric) is how image generators are scored with CLIP and how LLM
outputs are graded by LLMs. Its blind spot is also the same: the judge's errors are counted
against the generator, so always report the judge's own error rate on real data next to the
round-trip number (the script prints both; §7 has both).

The second thing to notice is *exposure bias*. Teacher-forced L1 keeps falling while
free-running generation can still babble, because the model never saw its own mistakes during
training. Prenet dropout is the Tacotron-era fix; scheduled sampling, and later
non-autoregressive TTS with explicit durations (FastSpeech 2 [17]), are the principled ones.

---

## §7 Training and the round trip

Both models train on the precomputed features with AdamW ($\beta = (0.9, 0.98)$), a linear
warm-up and a cosine decay, gradient clipping at 1.0 and bf16 autocast, in batches bounded by
padded frames rather than by clips. The recogniser: 8 layers, $d = 384$, 6 heads,
$d_\text{ff} = 1536$, 19.4M parameters, batches of at most 40k padded frames (about 50 clips),
peak LR 1e-3, 2k warm-up steps, cosine to 5e-5, SpecAugment on, 30k steps. The synthesiser: 6
layers, $d = 384$, 6 heads, $d_\text{ff} = 1536$, $r = 4$, prenet width 256, 14.5M parameters,
batches of at most 24k padded frames, peak LR 5e-4, 40k steps, stop weight $w = 8$ and stop
coefficient $\lambda = 0.5$ (eq. 15). Each run writes
`data/speech/runs/<run>/{asr,tts}.pt` with its hyper-parameters and the feature normalisation
statistics inside, so a checkpoint is self-contained.

```bash
# about 55 min on one H200; writes data/speech/runs/asr_full/{asr.pt,log.jsonl}
python -m nano_everything.speech.train train-asr --run asr_full --steps 30000 --eval-every 2000
python -m nano_everything.speech.train eval-asr --run asr_full --beam 8 --beam-n 100
# about 35 min on one H200 (the two runs fit on one GPU side by side); writes data/speech/runs/tts_full/{tts.pt,log.jsonl}
python -m nano_everything.speech.train train-tts --run tts_full --steps 40000 --eval-every 4000
python -m nano_everything.speech.train roundtrip --asr-run asr_full --tts-run tts_full --n 50
python -m nano_everything.speech.train report --asr-run asr_full --tts-run tts_full     # → modules/06_speech/samples.md
```

A 200-step smoke run of `train-asr` already produces recognisable character strings; that is
the signature of CTC on clean single-speaker audio. The TTS loss curve is less informative: the
teacher-forced L1 keeps falling long after free-running samples have stopped improving, which
is the exposure-bias gap of §6, so judge the synthesiser by `say` and `roundtrip`, not by its
loss.

> **Problem (training): Train both models and close the loop (3 points)**
>
> Train the recogniser and the synthesiser with the commands above (or shorter runs with
> `--steps`; expect worse numbers), evaluate the recogniser on the 504 held-out clips with
> greedy and (on 100 clips) beam decoding, and run the round trip on 50 held-out sentences.
> **Deliverable:** your `modules/06_speech/samples.md` as written by `report`, with the two
> tables (WER and CER greedy, WER beam versus greedy on the same subset; round-trip WER with
> the judge's WER on the real recordings of the same sentences and the mean generated versus
> reference frame counts) and one paragraph each on (a) the gap between beam and greedy, (b)
> the round-trip number read against the judge's own error, and (c) the generated length,
> separating the stop-threshold effect of eq. 16 from the speaking-rate effect by measuring one
> clip as the Notice below does.

**Results from the reference runs** (`modules/06_speech/samples.md` has the transcripts,
spectrograms and WAVs):

| model | result |
|---|---|
| ASR (layers=8, d_model=384, 30000 steps, 55 min) | WER 0.057 greedy, CER 0.013 |
| ASR, prefix beam search (100-clip subset) | WER 0.062 (greedy on same subset 0.063) |
| TTS (layers=6, d_model=384, r=4, 40000 steps, 34 min) | round-trip WER 0.209 on 50 sentences; judge WER on real audio 0.046 |
| TTS, generated length | 476 generated frames against 562 reference frames on average (−15%) |

- (a) *Beam versus greedy.* 0.062 against 0.063 on the same 100 clips is noise: the recogniser's
  posteriors are peaked enough that the best path and the best label sequence almost always
  coincide, which is the regime CTC is trained into on clean audio. The beam is a slot for a
  language model; empty, it buys nothing, and the module keeps it optional for that reason.
- (b) *Round trip.* 0.209 on synthetic speech against 0.046 for the same judge on the real
  recordings of the same 50 sentences: about a fifth of the words are lost somewhere in text →
  mel → Griffin-Lim → mel, and at most a quarter of that is the judge. The errors in
  `samples.md` are mostly consonant confusions ("effors" for "differs", "exhbition") that a
  metallic Griffin-Lim phase produces, plus skipped words on the long sentences.
- (c) *Length.* Every generated clip is shorter than the recording of the same sentence, 476
  against 562 frames on average, and on the long sentences words go missing (LJ001-0183 loses
  "type" and "and words"). The Notice separates the two mechanisms.

**Notice.** Two mechanisms are in play in the short outputs, and it is worth separating them.
First, the stop head is trained with a positive weight of 8 and read at $\sigma > 0.5$; by eq.
16 that threshold fires at a true stop probability of $1/9 \approx 0.11$: the decoder stops as
soon as stopping is 11% plausible, not when it is likely. The weight is there because the
positive class is one step in about a hundred; the calibrated fix for the bias it introduces is
a higher threshold at inference ($\sigma > 8/9$ for a true 50%), not retraining. Second, and
larger here: measure before you blame the stop token. `say` on the LJ001-0053 sentence gives
324 frames (3.76 s, stop token after 81 decoder steps) against the 395-frame (4.58 s) recording,
with every word present and 0.10 s of trailing silence against the recording's 0.09 s, so
nothing was cut off; the model simply covers the same words in 18% less time than the speaker
(3.66 s against 4.49 s once the trailing silence is removed), and on long sentences the
free-running decoder skips ahead and drops words. That is exposure bias from the other
side: under teacher forcing the pace is dictated by the ground-truth frames; free running, the
model's own slightly-too-early predictions compound.

---

## Try it

Both checkpoints are self-contained (weights, hyper-parameters, feature normalisation stats).
The released ones live at

```
data/speech/ckpt/asr.pt    ← ASR, 30k steps, 19.4M params
data/speech/ckpt/tts.pt    ← TTS, 40k steps
```

which is where `bash scripts/download_checkpoints.sh` puts them, and where `transcribe` and
`say` look by default, so the commands below need no path flags. To play with a model you
trained yourself, pass `--asr-run asr_full` / `--tts-run tts_full` (a run name under
`data/speech/runs/`). Each command takes about 5 s on a GPU, almost all of it start-up; a GPU
is optional. `--help` on either subcommand lists every flag.

**Transcribe** any WAV/FLAC/OGG at any sample rate (stereo is averaged to mono, the file is
resampled to 16 kHz with the §1 resampler). `--wav` takes one or more files, or bare LJSpeech
clip ids, which are looked up under the data root. One line per file: path, duration,
transcript.

```bash
python -m nano_everything.speech.train transcribe --wav LJ001-0053 LJ001-0027     # two held-out clips
```
```
.../speech/LJSpeech-1.1/wavs/LJ001-0053.wav	4.58s	they must be considered to have ended the age of fine printing in italy
.../speech/LJSpeech-1.1/wavs/LJ001-0027.wav	9.64s	especially as regards the lower case letters and type very similar was used during the next fifteen or twenty years not only by showffer
```

The first is the reference transcript exactly; the same clip resampled to 44.1 kHz gives the
identical output. The second has one error, the German name at the end: "**showffer**" for
*Schoeffer*. Add `--beam 8` for prefix beam search (§4); without a language model it changes
nothing here.

**Say** a sentence the model never saw. It writes a Griffin-Lim WAV at 22.05 kHz and a PNG of
the generated mel next to it, under `data/speech/play/` unless you pass `--out`, and prints how
to listen to it:

```bash
python -m nano_everything.speech.train say --text "The quick brown fox jumps over the lazy dog."
```
```
text   : the quick brown fox jumps over the lazy dog
frames : 268  (3.11s of audio; stop token fired after 67 decoder steps)
wrote  : .../speech/play/say_the_quick_brown_fox_seed0.wav  .../speech/play/say_the_quick_brown_fox_seed0.png
play it : aplay .../say_the_quick_brown_fox_seed0.wav   (Linux)  |  afplay ...   (macOS)  |  open/download the file otherwise
seed   : 0  (prenet dropout stays on at inference, so each seed gives a different reading)
```

![say_fox](samples/say_fox.png)

*Figure 5. The mel spectrogram `say` generated for the pangram (268 frames, 3.11 s): 80 mel
bins over time, with the characteristic harmonic stacks of vowels and the broadband bursts of
the fricatives and plosives that Griffin-Lim renders worst.*

The output is *not* deterministic across seeds, by design: the prenet keeps dropout on at
inference (§6), so every `--seed` is a different reading of the same sentence. A given seed
reproduces exactly. Three draws of the sentence above:

| `--seed` | frames | audio | stop |
|---|---|---|---|
| 0 | 268 | 3.11 s | stop token at step 67 |
| 1 | 300 | 3.48 s | stop token at step 75 |
| 2 | 268 | 3.11 s | stop token at step 67 |

If the stop token never fires the script says so (`hit --max-steps ... the audio is probably
cut off`); raise `--max-steps` or shorten the sentence. The model only knows `a-z`, space and
apostrophe (`CharVocab`, §2): digits and symbols are dropped with a warning, so
`"In 1998, Dr. Smith paid $4.50!"` becomes `in dr smith paid`. Spell numbers out.

Close the loop by feeding the synthetic audio back to the recogniser:

```bash
python -m nano_everything.speech.train transcribe --wav modules/06_speech/samples/say_fox.wav
```
```
modules/06_speech/samples/say_fox.wav	3.10s	the quickbrown fox jumps over the lasy dob
```

![mel revealed with the transcript](samples/roundtrip.gif)

The clip reveals the generated mel left to right while the recogniser's transcript appears
word by word; words that differ from the input sentence are shown in amber.

More of the same, chosen honestly: `modules/06_speech/make_showcase.py` runs 64 held-out
recordings through the recogniser and 50 held-out sentences round the text → TTS → Griffin-Lim
→ ASR loop, scores every one by word error rate against the known text, and keeps four of each
with WER 0. The recogniser reaches WER 0 on 30 of the 64 clips (5.7% WER over all 504 held-out
clips); the round trip reaches it on only 4 of 50, so those four are the exceptions and
`modules/06_speech/samples/showcase.md` lists every score and the worst cases verbatim (ASR:
WER ≤ 10% on 48 of 64, median per-utterance WER 4.3%; round trip: WER ≤ 10% on 12 of 50,
median 18.8%, corpus 23.6% on an unseeded dropout draw against the 20.9% of the seeded
`roundtrip` run).

![eight held-out examples: the mel revealed left to right with the transcript](samples/showcase_gallery.gif)

Two things to notice. The pangram is nowhere in LJSpeech, yet eight of nine words survive
text → mel → Griffin-Lim → mel → text; the errors ("lasy dob") are exactly the
fricative/plosive confusions a 60-iteration Griffin-Lim reconstruction with a metallic phase
estimate produces. And the recogniser is more fragile than it looks: hand it the held-out clip
downsampled to 8 kHz (telephone band) and the transcript degrades to "they munst be conhiered
yo have endered bhe age of find printing in italy", because every training feature had energy
above 4 kHz and the upper 40 mel bins now read as silence. Whisper trains on such variety on
purpose (Appendix A).

Useful knobs: `say --max-steps` (default 300 decoder steps = 1200 frames = 14 s, the cap for
long sentences), `say --gl-iters` (60; more iterations is slightly cleaner, slower), `say
--seed` (the prenet dropout draw and the Griffin-Lim initial phase), `transcribe --beam`.

---

## Appendix A: how this maps to the real system

The reference systems are Conformer-CTC (Gulati et al. 2020 [3]; the NeMo and ESPnet CTC
recipes), wav2vec 2.0 (Baevski et al. 2020 [4], `fairseq/models/wav2vec/wav2vec2.py`), Whisper
(Radford et al. 2022 [5], `whisper/audio.py` and `whisper/model.py`), Tacotron 2 (Shen et al.
2018 [8]) and Transformer-TTS (Li et al. 2019 [9]); for the parts this module leaves out, VITS
[16], F5-TTS [14], CosyVoice [15], HiFi-GAN [12] and Vocos [13]. SAME: the mechanism matches up
to scale. SIMPLIFIED: same role, a different or reduced mechanism, named in the cell. OMITTED: a
load-bearing component with no counterpart here.

| Component | This module | Real systems | Verdict |
|---|---|---|---|
| Data | LJSpeech 1.1: 24 h, one speaker, 22.05 kHz; ASR features at 16 kHz; 504 held-out clips | Conformer-CTC / wav2vec 2.0: LibriSpeech 960 h (wav2vec 2.0 pretrains on up to 60k h of LibriVox); Whisper: 680k h of multilingual web audio with its bandwidth and noise variety (hence the 8 kHz failure in Try it); Tacotron 2: 24.6 h of one professional speaker, i.e. LJSpeech-sized; F5-TTS / CosyVoice: ~100k h multi-speaker | SIMPLIFIED (scale, one speaker) |
| Front end (§1) | 80-bin HTK mel, natural log floored at `1e-5`, 25 ms / 10 ms; per-bin mean/std from the training set | Conformer-CTC: same fbank with CMVN; Whisper `audio.py::log_mel_spectrogram`: same STFT, Slaney filters, `log10`, floor at max − 8, `(x+4)/4`, 30 s padding, 128 bins in large-v3; wav2vec 2.0 / HuBERT `ConvFeatureExtractionModel`: no mel at all, 7 strided 1-D convs (512 channels, kernels 10,3,3,3,3,2,2, strides 5,2,2,2,2,2,2) on raw waveform, 20 ms stride | SAME (Conformer); SIMPLIFIED (Whisper: Slaney filters, `log10`, fixed normalisation); OMITTED (wav2vec 2.0's learned waveform conv stack, which replaces the mel front end) |
| Resampling (§1) | windowed-sinc polyphase, Hann window, width 6, rolloff 0.99 | torchaudio `resample` (the same algorithm); `sox` / `libsamplerate` in Kaldi and ESPnet pipelines (Kaiser-windowed sinc, higher order) | SAME |
| Text targets (§2) | 28 characters + blank | wav2vec 2.0 fine-tuning: characters; NeMo Conformer-CTC: SentencePiece BPE, 128–1024 units; Whisper: GPT-2 byte-level BPE plus task and language tokens | SAME (wav2vec 2.0), SIMPLIFIED (BPE) |
| ASR encoder (§3) | 8 bidirectional pre-norm blocks, RMSNorm, SwiGLU, RoPE, 19.4M params | Conformer block (Gulati 2020, Fig. 1): macaron half-step FFN, MHSA with relative positions, depthwise-conv module, half-step FFN; Whisper `model.py::AudioEncoder`: pre-norm Transformer, GELU, sinusoidal positions; wav2vec 2.0: Transformer with a grouped conv (kernel 128, 16 groups) as relative positional embedding | SIMPLIFIED (no conv module, no macaron FFN) |
| Subsampling (§3) | `ConvSubsample`: two `Conv2d(k=3, s=2, p=1)` + SiLU, 4x in time, channels×bins → `Linear` | ESPnet `Conv2dSubsampling`: two `Conv2d(k=3, s=2)` + ReLU, 4x, then `Linear`; Whisper: `Conv1d(k=3)` + `Conv1d(k=3, s=2)` with GELU, 2x (50 frames/s); wav2vec 2.0: the waveform conv stack itself (320x on samples, 50 frames/s) | SAME (Conformer, up to SiLU vs ReLU and padding) |
| CTC objective (§4) | forward algorithm in log space, matched to `F.ctc_loss`, which the training script uses | Conformer-CTC: same (the Conformer paper itself uses an RNN-T decoder; ESPnet trains hybrid CTC + attention); wav2vec 2.0: CTC only at fine-tuning, after contrastive + diversity pretraining over quantised latents; Whisper: autoregressive text decoder with cross-entropy | SAME (CTC); OMITTED (self-supervised pretraining, and Whisper's attention decoder, both Appendix B) |
| Decoding (§4) | greedy; prefix beam search with no LM | greedy is the production default for CTC; wav2vec 2.0 and NeMo add n-gram (KenLM) or Transformer LM fusion inside the beam; Whisper: beam 5 with temperature fallback | SIMPLIFIED (no LM fusion) |
| SpecAugment (§5) | 2 frequency masks ≤ 15 bins, 2 time masks ≤ 5% of the utterance, filled with the utterance mean, applied after normalisation | Park et al. 2019 LibriSpeech policy: F = 27 with 2 frequency masks, time masks T = 100, values set to zero on mean-normalised features (our mean fill), plus time warping; Conformer: F = 27 and 10 time masks ≤ 5% of length; wav2vec 2.0 masks latent time-steps with a learned mask vector instead; Whisper added SpecAugment in large-v2 | SAME (masking); OMITTED (time warping, which Park et al. report matters least) |
| WER eval (§5) | WER and CER on 504 held-out LJSpeech clips after `normalize_text` | LibriSpeech test-clean / test-other; Whisper runs `normalizers/english.py` on both sides before scoring | SIMPLIFIED (one speaker, no standard test set) |
| TTS architecture (§6) | decoder-only causal Transformer over `[text][GO][mel chunks]`, r = 4, 6 layers, `d_model` 384, L1 loss, no postnet | Tacotron 2 (Shen 2018, §2): conv + BiLSTM encoder, location-sensitive attention, 2-layer LSTM decoder, r = 1, 5-conv postnet, MSE, WaveNet; Transformer-TTS: encoder–decoder Transformer with cross attention, same prenet/postnet/stop; Tacotron 1: r = 2; VALL-E / CosyVoice: decoder-only prefix layout over codec tokens | SIMPLIFIED (Tacotron 2's encoder–attention–decoder, postnet and MSE become one decoder-only causal stack with L1; the prenet, stop token and reduction factor are kept); SAME layout as the AR stage of token TTS, with continuous frames |
| Prenet and stop token (§6) | 2 × (`Linear` → ReLU → Dropout 0.5), dropout on at inference; stop = BCE with positive weight 8, read at `sigmoid > 0.5` | Tacotron 2 §2.2: same prenet, dropout 0.5 kept at inference, stop token thresholded at 0.5; Transformer-TTS reports weighting the positive stop token 5–8x; F5-TTS has no stop token (length is fixed from the text) | SAME |
| Vocoder (§6) | Griffin-Lim with momentum 0.99 (Perraudin 2013), 32 iterations by default, 60 in `say` and `roundtrip`; mel → linear by `pinv` | Tacotron 2: WaveNet conditioned on the mel; HiFi-GAN: transposed-conv generator, multi-period + multi-scale discriminators, mel + feature-matching loss; Vocos: ConvNeXt stack predicting STFT magnitude and phase, ISTFT head, GAN + mel loss (F5-TTS's vocoder); CosyVoice: HiFi-GAN family | SIMPLIFIED (stand-in); the neural codec is built in Module 11 (`modules/11_audio/README.md`) |
| TTS paradigm | autoregressive mel regression | 2024–25 production: F5-TTS (DiT, flow matching on mel, text padded to mel length, infilling, no duration model), CosyVoice (AR LM over semantic speech tokens → flow matching → vocoder), VITS (VAE + normalising flows + adversarial training, monotonic alignment search, waveform out; not flow matching) | OMITTED here; the token-LM paradigm is Module 11 (`modules/11_audio/README.md`) |
| Round-trip eval (§7) | our own CTC recogniser transcribes 50 synthesised held-out sentences; WER reported next to the judge's WER on the real recordings | F5-TTS / CosyVoice: WER by Whisper-large-v3 (English) or Paraformer (Chinese) on LibriSpeech-PC and Seed-TTS eval, plus speaker similarity (WavLM) and MOS/CMOS; Tacotron 2: MOS only | SAME (ASR as judge); SIMPLIFIED (no speaker similarity, no MOS) |
| Recipe (§7) | AdamW β = (0.9, 0.98), peak 1e-3 (ASR) with 2k warmup and cosine to 5%, grad clip 1.0, bf16, ≤ 40k padded frames per batch, 30k / 40k steps on 24 h | Conformer: Adam β2 = 0.98, Transformer warmup schedule, dropout 0.1; wav2vec 2.0 BASE: 400k pretraining updates on 64 GPUs, then CTC fine-tuning; Whisper: AdamW, 2^20 updates, batch 256 segments; Tacotron 2: Adam 1e-3 decaying to 1e-5 after 50k iterations, batch 64 on one GPU (the WaveNet took 32) | SIMPLIFIED (scale and steps) |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 front end | `torchaudio/functional/functional.py` (`spectrogram`, `melscale_fbanks`, `_get_sinc_resample_kernel`); `whisper/audio.py` (`log_mel_spectrogram`, `mel_filters`); `fairseq` `ConvFeatureExtractionModel` |
| §3 encoder | ESPnet `espnet/nets/pytorch_backend/transformer/subsampling.py` (`Conv2dSubsampling`); NeMo `ConformerEncoder`; `whisper/model.py` (`AudioEncoder`) |
| §4 CTC | Graves et al. 2006 §4.1 (eqs. 5–8: the forward variable, its recursion and $p(l \mid x)$); `torch/csrc/api` / ATen `LossCTC.cpp`; Hannun et al. 2014 Algorithm 1 (prefix beam search); `torchaudio.models.decoder.ctc_decoder` (flashlight, with KenLM) |
| §5 SpecAugment | Park et al. 2019 §2; `torchaudio.transforms.FrequencyMasking` / `TimeMasking`; NeMo `SpectrogramAugmentation` |
| §6 TTS | Shen et al. 2018 §2.2 (prenet, stop token); NVIDIA `tacotron2/model.py` (`Prenet`, `Decoder.decode`); Li et al. 2019 §3; `torchaudio.transforms.GriffinLim` and `InverseMelScale` |
| §7 round trip | F5-TTS `eval/eval_infer_batch.py` (Whisper-large-v3 as WER judge); CosyVoice evaluation scripts |

## Appendix B: extensions

- **Neural vocoders** (WaveNet, HiFi-GAN, Vocos, BigVGAN). Griffin-Lim audio is intelligible
  but metallic because the phase is only approximately consistent. A GAN-trained vocoder maps
  mel to waveform directly (HiFi-GAN upsamples with transposed convs; Vocos predicts STFT
  magnitude and phase and runs one inverse STFT) and is the reason modern TTS sounds natural.
  Needs days of training to be good; the interface (mel in, wav out) is unchanged. Module 11
  (`modules/11_audio/README.md`) builds the neural codec that takes over this role.
- **Self-supervised pretraining** (wav2vec 2.0, HuBERT). Pretrain the encoder on unlabelled
  audio (wav2vec 2.0: contrastive loss against quantised latents plus a codebook-diversity
  term; HuBERT: masked prediction of k-means cluster ids), then fine-tune with CTC on a few
  hours of transcripts. It is why 10 minutes of labels can give a usable recogniser, and it
  needs LibriVox-scale unlabelled audio to pay off, which 24 hours of one speaker is not.
- **Discrete audio tokens** (SoundStream, EnCodec, DAC, Mimi). Residual vector quantisation of
  a codec's latent gives a few hundred tokens per second of audio; then speech becomes a
  language-modelling problem (VALL-E, AudioLM, CosyVoice) and the whole of Module 1 (the
  engine) applies. The codec itself is an autoencoder with adversarial and perceptual losses.
  Built in Module 11 (`modules/11_audio/README.md`).
- **Flow-matching TTS** (Voicebox, E2 TTS, F5-TTS, CosyVoice's second stage). Instead of
  regressing frames one step at a time, learn a vector field that carries noise to the whole
  mel spectrogram conditioned on text, and integrate it in a few dozen steps; the text is
  padded to the mel length and the model infills, so there is no attention alignment, no
  duration predictor and no stop token. This is the paradigm behind most 2024–25 TTS systems.
  (VITS is a different thing: a VAE with normalising flows and adversarial training that emits
  the waveform directly.) The Module 4 flow functions (`modules/04_imggen/README.md`) are the
  right starting point if you want to build it.
- **Speech LMs and full-duplex dialogue** (Moshi, GPT-4o voice). A Transformer over
  interleaved text and audio tokens, often with a small depth-wise transformer to predict the
  RVQ codebooks per step. Needs tens of thousands of hours; Module 11 builds a small one on
  LJSpeech.
- **Encoder-decoder ASR with attention** (Whisper). Replaces CTC with an autoregressive text
  decoder cross-attending to the encoder, which gives punctuation, casing and implicit
  language modelling. Training it on 24 hours works, but the decoder's implicit LM overfits
  the book vocabulary; CTC is the better teaching tool here.
- **An n-gram LM in the beam.** Add $\lambda \log p_\text{LM}(\text{prefix})$ to the prefix
  score each time a word boundary is emitted (Hannun et al. 2014); a KenLM over the LJSpeech
  training transcripts is a one-line fit, and it is the first thing that makes the optional
  §4 beam search change the WER.
- **Streaming** (RNN-T, chunked Conformer). Recognise while the speaker talks: causal or
  chunk-limited attention and a decoder whose emission is monotone in time.
- **Non-autoregressive TTS** (FastSpeech 2, VITS). Predict phoneme durations explicitly,
  upsample, decode all frames in parallel. No exposure bias, no stop token, 100x faster. The
  durations have to come from somewhere: FastSpeech 1 distilled them from an autoregressive
  teacher's attention, FastSpeech 2 takes them from a forced aligner (Montreal Forced Aligner),
  and VITS learns them inside the model with monotonic alignment search over its own
  likelihood, which is what made end-to-end training work.
- **Calibrate the stop head.** Sweep the inference threshold of §6 from 0.5 to $8/9$ (eq. 16)
  and re-run the round trip; measure the generated-frame ratio and the WER together, which
  separates the two length mechanisms of §7 across the whole held-out set instead of one clip.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 front_end | 3 | 2 (b) | 5 |
| §2 text_targets | 1 | | 1 |
| §3 asr_encoder | 3 | 2 (b) | 5 |
| §4 ctc | 3 | 2 (b) | 5 |
| §4 ctc_beam (optional) | 1 | | 1 |
| §5 specaugment_wer | 1 | | 1 |
| §6 tts | 4 | 3 (b, c) | 7 |
| §7 training | 3 | | 3 |
| **Total** | **19** | **9** | **28** |

Code points are earned by the `-k` groups passing with `SPEECH_IMPL=skeleton`; the training
points by a `samples.md` with numbers in the range of §7; written points by matching Appendix D
within rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (front_end) part (b): frame accounting from the waveform to the characters</summary>

This module, at 16 kHz with $n_\text{fft} = 400$ and hop 160: $N = 4.58 \times 16{,}000 =
73{,}280$ samples; $T = 1 + \lfloor 73{,}280 / 160 \rfloor = 1 + 458 = 459$ log-mel frames;
$T' = \lceil \lceil 459 / 2 \rceil / 2 \rceil = \lceil 230 / 2 \rceil = 115$ CTC frames;
$115 / 71 = 1.62$ CTC frames per character (CTC needs at least one frame per character plus one
per adjacent repeat, so 71 would be the floor); attention score entries
$115^2 \times 6 \times 8 = 634{,}800$ per forward pass.

Whisper-base pads to 30 s first: $480{,}000$ samples, $3{,}000$ frames (it drops the last of the
$3{,}001$), $1{,}500$ encoder positions after the stride-2 conv; $1{,}500^2 \times 8 \times 6 =
1.08 \times 10^8$ score entries, 170 times this module's.

| quantity | this module | Whisper-base |
|---|---|---|
| samples | 73,280 | 480,000 (padded) |
| log-mel frames | 459 | 3,000 |
| encoder / CTC frames | 115 | 1,500 |
| frames per character (71 characters) | 1.62 | 21.1 |
| attention score entries per forward | 634,800 | 108,000,000 |

Of Whisper's 1,500 positions only $`4.58 / 30 = 15\%`$ (about 229) carry speech for this clip; the
other 85% attend over zero-padding, which is the price of a fixed 30 s window and the reason
Whisper's decoder, not its encoder, is what people optimise for latency.

</details>

<details><summary>Problem (asr_encoder) part (b): parameter accounting for the reference recogniser</summary>

One block: attention $4 d^2 = 4 \times 384^2 = 589{,}824$ (four bias-free projections);
SwiGLU $`3 d\, d_\text{ff} = 3 \times 384 \times 1536 = 1{,}769{,}472`$; two RMSNorms $2 \times 384 = 768$;
total $2{,}360{,}064$, of which 75% is the FFN. Eight blocks: $18{,}880{,}512$.

Subsampler: `conv1` $1 \times 64 \times 3 \times 3 + 64 = 640$; `conv2` $64 \times 64 \times 3 \times 3 + 64 = 36{,}928$;
by eq. 8 the 80 mel bins become $\lceil \lceil 80 / 2 \rceil / 2 \rceil = 20$, so the projection is
$64 \times 20 \times 384 = 491{,}520$; subsampler total $529{,}088$. Final RMSNorm 384; head
$384 \times 29 = 11{,}136$.

| component | parameters |
|---|---|
| attention, 8 blocks | 4,718,592 |
| SwiGLU FFN, 8 blocks | 14,155,776 |
| RMSNorms in blocks | 6,144 |
| conv1 | 640 |
| conv2 | 36,928 |
| subsampler projection | 491,520 |
| final RMSNorm | 384 |
| CTC head | 11,136 |
| **total** | **19,421,120** |

That is the 19.4M the script prints. The FFNs hold $`14{,}155{,}776 / 19{,}421{,}120 = 73\%`$ of
the parameters and the attention 24%; the whole front half of the network (subsampler) is 2.7%.
The FFN share is what makes a SwiGLU block with $d_\text{ff} = 4d$ heavier than the base
model's ratio would suggest: three matrices, not two.

</details>

<details><summary>Problem (ctc) part (b): how many alignments does the DP sum?</summary>

(i) A path that collapses to $l_1 \dots l_S$ (no two adjacent labels equal) is, read left to
right, an optional run of blanks, a run of $l_1$ of length $\ge 1$, an optional run of blanks,
a run of $l_2$, ..., a run of $l_S$, an optional run of blanks: $S$ mandatory runs and $S + 1$
optional ones, $2S + 1$ run lengths $a_0, b_1, a_1, \dots, b_S, a_S$ with $b_i \ge 1$, $a_i \ge 0$
and $\sum a_i + \sum b_i = T$. Substituting $b_i' = b_i - 1 \ge 0$ leaves $2S + 1$ non-negative
integers summing to $T - S$, which has $\binom{(T - S) + 2S}{2S} = \binom{T + S}{2S}$ solutions.
Check: $T = 3$, $S = 1$ gives $\binom{4}{2} = 6$, the six paths `111, 11ε, 1εε, ε11, εε1, ε1ε` the
test comment lists; $T = 2$, $S = 1$ gives $\binom{3}{2} = 3$: `11, 1ε, ε1`. With adjacent
repeats the blank run between them becomes mandatory and the count shrinks (for "zoo" over 7
frames, Figure 3, the first o-to-o skip is removed).

(ii) $T' = 115$, $S = 71$: $\binom{186}{142} = \binom{186}{44} \approx 1.07 \times 10^{43}$
alignments. The recursion fills $T' (2S + 1) = 115 \times 143 = 16{,}445$ cells, each a sum of at
most three terms: about $5 \times 10^4$ operations for a sum of $10^{43}$ products.

(iii) $\sum_l p(l \mid x) = \sum_l \sum_{\pi \in \mathcal{B}^{-1}(l)} \prod_t y_t(\pi_t) =
\sum_{\pi} \prod_t y_t(\pi_t)$, because every path collapses to exactly one $l$ (the sets
$\mathcal{B}^{-1}(l)$ partition the paths); and $\sum_\pi \prod_t y_t(\pi_t) = \prod_t \sum_c
y_t(c) = 1$. The forward variables are already probabilities; no partition function is needed.

</details>

<details><summary>Problem (tts) part (b): bits per second along the mirror</summary>

For the 4.58 s clip: text $71 / 4.58 = 15.5$ characters per second at $\log_2 29 = 4.86$ bits,
$75$ bit/s. TTS log-mel: $22{,}050 / 256 = 86.1$ frames per second (395 frames in 4.58 s),
$86.1 \times 80 = 6{,}890$ numbers per second, $\times 16$ bits $= 110$ kbit/s; the decoder
takes $\lceil 395 / 4 \rceil = 99$ steps, 21.5 per second, each writing 320 numbers. PCM:
$22{,}050 \times 16 = 353$ kbit/s.

| representation | symbols or numbers per second | bit/s |
|---|---|---|
| text (29 symbols) | 15.5 characters | 75 |
| TTS decoder steps ($r = 4$) | 21.5 steps of 320 numbers | 110,000 (same numbers as the mel) |
| log-mel, 80 bins, fp16 | 6,890 numbers | 110,000 |
| waveform, 16-bit PCM | 22,050 samples | 353,000 |
| (context) Mimi codec tokens [20] | 12.5 frames of 8 codebooks | 1,100 |
| (context) EnCodec [23] | 75 frames | 1,500–24,000 |

Text to mel is a $110{,}000 / 75 \approx 1{,}460\times$ expansion, mel to waveform a further
$3.2\times$. The decoder is the stage that adds almost all the information, and none of it
comes from the text: speaker identity, pitch contour, pace and the recording's room are
invented from the training speaker's statistics (plus the prenet's dropout noise, which is why
seeds differ). Griffin-Lim adds the remaining 240 kbit/s of phase, invented too, which is what
you hear as the metallic timbre. A codec-token TTS (Module 11) emits 1.1 kbit/s, fifteen times
the text rate and a hundredth of the mel rate, and leaves the expansion to the codec decoder.

</details>

<details><summary>Problem (tts) part (c): what the stop threshold really is</summary>

At one step with true stop probability $p$, the expected weighted BCE as a function of the
prediction $\sigma$ is $\ell(\sigma) = -w p \log \sigma - (1 - p) \log(1 - \sigma)$. Setting
$\ell'(\sigma) = -w p / \sigma + (1 - p) / (1 - \sigma) = 0$ gives $w p (1 - \sigma) = (1 - p)\sigma$,
so $\sigma^\star = w p / (w p + 1 - p)$, eq. 16 ($\ell'' > 0$, so it is the minimum). With $w = 8$,
$\sigma^\star = 0.5$ when $8p = 1 - p$, i.e. $p = 1/9 \approx 0.11$: the decoder stops once
stopping is 11% likely. For the rule to fire at $p = 0.5$ the threshold must be
$\sigma^\star(0.5) = 4 / 4.5 = 8/9 \approx 0.89$.

</details>

## References

1. A. Graves, S. Fernández, F. Gomez, J. Schmidhuber. *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks.* ICML 2006. https://www.cs.toronto.edu/~graves/icml_2006.pdf
2. A. Graves. *Sequence Transduction with Recurrent Neural Networks.* ICML 2012 Workshop on Representation Learning; arXiv:1211.3711. https://arxiv.org/abs/1211.3711
3. A. Gulati, J. Qin, C.-C. Chiu, N. Parmar, Y. Zhang, J. Yu, W. Han, S. Wang, Z. Zhang, Y. Wu, R. Pang. *Conformer: Convolution-augmented Transformer for Speech Recognition.* Interspeech 2020. https://arxiv.org/abs/2005.08100
4. A. Baevski, H. Zhou, A. Mohamed, M. Auli. *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.* NeurIPS 2020. https://arxiv.org/abs/2006.11477
5. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, I. Sutskever. *Robust Speech Recognition via Large-Scale Weak Supervision.* arXiv:2212.04356, 2022. https://arxiv.org/abs/2212.04356
6. D. S. Park, W. Chan, Y. Zhang, C.-C. Chiu, B. Zoph, E. D. Cubuk, Q. V. Le. *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition.* Interspeech 2019. https://arxiv.org/abs/1904.08779
7. Y. Wang, R. J. Skerry-Ryan, D. Stanton, Y. Wu, R. J. Weiss, N. Jaitly, Z. Yang, Y. Xiao, Z. Chen, S. Bengio, Q. Le, Y. Agiomyrgiannakis, R. Clark, R. A. Saurous. *Tacotron: Towards End-to-End Speech Synthesis.* Interspeech 2017. https://arxiv.org/abs/1703.10135
8. J. Shen, R. Pang, R. J. Weiss, M. Schuster, N. Jaitly, Z. Yang, Z. Chen, Y. Zhang, Y. Wang, R. J. Skerry-Ryan, R. A. Saurous, Y. Agiomyrgiannakis, Y. Wu. *Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions.* ICASSP 2018. https://arxiv.org/abs/1712.05884
9. N. Li, S. Liu, Y. Liu, S. Zhao, M. Liu. *Neural Speech Synthesis with Transformer Network.* AAAI 2019. https://arxiv.org/abs/1809.08895
10. D. Griffin, J. Lim. *Signal Estimation from Modified Short-Time Fourier Transform.* IEEE Transactions on Acoustics, Speech, and Signal Processing 32(2), 1984. https://doi.org/10.1109/TASSP.1984.1164317
11. N. Perraudin, P. Balazs, P. L. Søndergaard. *A Fast Griffin-Lim Algorithm.* IEEE WASPAA 2013. https://doi.org/10.1109/WASPAA.2013.6701851
12. J. Kong, J. Kim, J. Bae. *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis.* NeurIPS 2020. https://arxiv.org/abs/2010.05646
13. H. Siuzdak. *Vocos: Closing the Gap Between Time-Domain and Fourier-Based Neural Vocoders for High-Quality Audio Synthesis.* ICLR 2024. https://arxiv.org/abs/2306.00814
14. Y. Chen, Z. Niu, Z. Ma, K. Deng, C. Wang, J. Zhao, K. Yu, X. Chen. *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching.* arXiv:2410.06885, 2024. https://arxiv.org/abs/2410.06885
15. Z. Du et al. *CosyVoice: A Scalable Multilingual Zero-shot Text-to-speech Synthesizer based on Supervised Semantic Tokens.* arXiv:2407.05407, 2024. https://arxiv.org/abs/2407.05407
16. J. Kim, J. Kong, J. Son. *Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech.* ICML 2021. https://arxiv.org/abs/2106.06103
17. Y. Ren, C. Hu, X. Tan, T. Qin, S. Zhao, Z. Zhao, T.-Y. Liu. *FastSpeech 2: Fast and High-Quality End-to-End Text to Speech.* ICLR 2021. https://arxiv.org/abs/2006.04558
18. W.-N. Hsu, B. Bolte, Y.-H. H. Tsai, K. Lakhotia, R. Salakhutdinov, A. Mohamed. *HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units.* IEEE/ACM TASLP 2021. https://arxiv.org/abs/2106.07447
19. K. Ito, L. Johnson. *The LJ Speech Dataset.* 2017. https://keithito.com/LJ-Speech-Dataset/
20. A. Défossez, L. Mazaré, M. Orsini, A. Royer, P. Pérez, H. Jégou, E. Grave, N. Zeghidour. *Moshi: a speech-text foundation model for real-time dialogue.* arXiv:2410.00037, 2024. https://arxiv.org/abs/2410.00037
21. T. N. Sainath, R. J. Weiss, A. Senior, K. W. Wilson, O. Vinyals. *Learning the Speech Front-end with Raw Waveform CLDNNs.* Interspeech 2015. https://www.isca-archive.org/interspeech_2015/sainath15_interspeech.html
22. N. Zeghidour, A. Luebs, A. Omran, J. Skoglund, M. Tagliasacchi. *SoundStream: An End-to-End Neural Audio Codec.* IEEE/ACM TASLP 2021. https://arxiv.org/abs/2107.03312
23. A. Défossez, J. Copet, G. Synnaeve, Y. Adi. *High Fidelity Neural Audio Compression.* TMLR 2023; arXiv:2210.13438. https://arxiv.org/abs/2210.13438
24. A. Y. Hannun, A. L. Maas, D. Jurafsky, A. Y. Ng. *First-Pass Large Vocabulary Continuous Speech Recognition using Bi-Directional Recurrent DNNs.* arXiv:1408.2873, 2014. https://arxiv.org/abs/1408.2873
25. C. Wang et al. *Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers (VALL-E).* arXiv:2301.02111, 2023. https://arxiv.org/abs/2301.02111
