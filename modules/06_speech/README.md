# Module 6: Speech — ASR with CTC, and TTS as its Mirror

*Part of [nano-everything](../../README.md), module 6. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You build the audio front end, a CTC speech recogniser, and a small text-to-speech model
out of the base Transformer blocks, train both on LJSpeech on one GPU (about 1.5 GPU-hours
in total), and close the loop by transcribing your own synthetic speech with your own
recogniser.

---

## 0. Why a researcher should build this

Speech is where sequence modelling meets signal processing, and most of the ideas in
modern speech LMs are small once you have seen them with your hands:

| Idea | Where it shows up |
|---|---|
| Log-mel front end | Conformer-CTC and every mel-based TTS as here; Whisper is the same recipe with different constants (Slaney filters, `log10`, clamp, `(x+4)/4`); wav2vec 2.0 and HuBERT replace it with a conv encoder on raw waveform (§1, Appendix A) |
| Alignment-free training (CTC) | ASR, OCR, and the "how do I train without knowing which frame is which letter" problem |
| Conv subsampling, bidirectional encoder | Conformer-CTC (Conv2d 4x, as here), Whisper (Conv1d 2x), wav2vec 2.0 (its waveform conv stack does the subsampling) |
| SpecAugment | the single biggest regulariser in speech; a data-augmentation idea you can port |
| Autoregressive mel with a stop token | Tacotron 1/2, Transformer-TTS; the template for every AR continuous-output model (ours is the decoder-only variant, §6) |
| Prenet dropout at inference | why AR regression models drift, and the trick that stops it |
| Griffin-Lim | the vocoder problem, and why neural vocoders replaced it |
| Round-trip evaluation | evaluating generation without a human: use a recogniser as the judge |

**The bar.** Every from-scratch signal-processing routine must match torchaudio
numerically. The CTC loss must match torch's CTC to 1e-4. The trained models must
produce measurable results on held-out data: word error rate (WER) for ASR, and
round-trip WER for TTS. Appendix C has the numbers the reference implementation got.

**Not built.** Neural vocoders, discrete audio codecs and speech LMs over tokens
(Module 11, `modules/11_audio/README.md`, builds those), flow-matching TTS, self-supervised
pretraining of the encoder, streaming decoders, encoder-decoder ASR with attention.
Appendix B says what each is and why it is left out here.

---

## 1. Setup

```
nano_everything/speech/skeleton.py   ← you implement this (docstrings are the spec)
nano_everything/speech/reference.py  ← full solution; peek only after a section passes
nano_everything/speech/train.py      ← prepare / train-asr / eval-asr / train-tts / roundtrip / transcribe / say
modules/06_speech/test_speech.py              ← the grader; torchaudio and torch's CTC are the oracles
modules/06_speech/samples.md            ← what the trained models produce
```

Run the grader against your skeleton, one section at a time:

```bash
SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k "window or frame or spectrogram or filterbank or log_mel or resample"
SPEECH_IMPL=reference python -m pytest modules/06_speech/test_speech.py     # sanity: all green
```

One part is marked *optional*: the prefix beam search at the end of §4. Everything
else is on the path to the trained models.

Data: LJSpeech 1.1 (13,100 clips of one speaker reading public-domain books, 24 hours,
22.05 kHz). Download and extract to `data/speech/LJSpeech-1.1`, then precompute features
once (every subcommand takes `--data` to point somewhere other than `data/speech`):

```bash
python -m nano_everything.speech.train prepare
```

This writes two feature files: ASR log-mels at 16 kHz (resampled with your §1 code; 100
frames/s, 80 bins) and TTS log-mels at the native 22.05 kHz (86 frames/s, 80 bins). Every
26th clip by id is held out (504 clips).

Extra packages: `torchaudio` (tests only), `soundfile` (reading wavs), `matplotlib` (plots).

---

## §1 The audio front end

**Background.** A waveform is 16,000 numbers per second; a Transformer wants a few
hundred vectors per second whose distances mean something. The log-mel spectrogram is
that representation: slice the signal into overlapping 25 ms frames every 10 ms, window
each frame, take the magnitude of its Fourier transform, pool the frequency bins into
80 triangular filters spaced evenly on the mel scale (roughly: linear below 1 kHz,
logarithmic above, like the ear), and take the log. Here you match torchaudio's defaults
(HTK mel scale, unnormalised triangles, natural log of the power floored at `1e-5`), which
is the Kaldi-fbank convention Conformer recognisers train on and what the released
checkpoints expect; the training script then standardises each mel bin with the mean and
standard deviation measured on the training set. Whisper's front end (`whisper/audio.py`,
`log_mel_spectrogram`) is the same recipe at the same constants (16 kHz, `n_fft` 400, hop
160, 80 bins) but not the same numbers: Slaney-scale filters normalised to unit area
(librosa's defaults), `log10` of the power, a floor at 8 below the utterance maximum
(80 dB of dynamic range, since these are power units), then `(x + 4) / 4` as a fixed
normalisation instead of dataset statistics, zero-padding to 30 s, and 128 bins in
large-v3. Feed §1's features to a Whisper checkpoint and you get garbage; the two share
the structure, not the values.

**Spec.** `hann_window(n)`; `frame_signal(wav, n_fft, hop)` with centred reflect padding;
`stft_magnitude(wav, n_fft, hop, power)` → `(B, n_fft//2+1, T)`; `mel_filterbank(n_freqs,
n_mels, sample_rate)` (HTK scale, no normalisation); `log_mel_spectrogram(...)` =
`log(max(mel, 1e-5))`; and `resample(wav, orig_sr, new_sr)`: windowed-sinc polyphase
resampling (reduce by gcd, one sinc kernel per output phase, Hann-windowed, `conv1d`
with stride `orig`). Every one of these must match the torchaudio routine named in its
docstring.

> **Problem (front_end): 3 points**
>
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k "window or frame or spectrogram or filterbank or log_mel or resample"
> ```

**Notice.** The front end is fixed signal processing, not learned, and the reason is
worth knowing rather than inheriting. It does three things that are hard to learn from
24 hours of audio and nearly independent of the data: the STFT magnitude makes the
representation invariant to small shifts (moving a 25 ms frame by a few samples barely
changes it), the mel pooling matches the ear's frequency resolution, and the log
compresses a 60+ dB dynamic range into values a Transformer can normalise. It also
*discards* the phase, which is fine for recognition and fatal for synthesis (§6 has to
invent a phase back with Griffin-Lim). That split predicts what happens when the front
end is learned: wav2vec 2.0's seven-layer strided conv encoder over raw waveform (20 ms
stride, no mel bank anywhere; HuBERT uses the same stack), pretrained and then fine-tuned
for recognition, is reported to learn first-layer filters that look like a mel bank
(Sainath et al. 2015 saw the same for learned filterbanks), while neural codecs built for
reconstruction (SoundStream, EnCodec) keep
the phase and pay for it with adversarial and perceptual losses. Fixed, lossy features
win when the task throws information away; learned ones win when the task must keep it.
Resampling is the one place where details bite: naive linear interpolation aliases, and
a recogniser trained on properly band-limited audio quietly loses accuracy on aliased
input.

---

## §2 Text targets

**Background.** Character targets make the ASR output space tiny (29 symbols including
the CTC blank) and need no tokenizer. Production systems use BPE over characters for
longer units, which shortens the output sequence and lets CTC emit a syllable per
frame; the mechanics are identical. wav2vec 2.0 fine-tunes on characters exactly as
here; NeMo's Conformer-CTC uses SentencePiece BPE; Whisper reuses GPT-2's byte-level BPE.

**Spec.** `normalize_text`: lower-case, keep `a-z`, space and apostrophe, collapse
whitespace. `CharVocab`: index 0 is the blank, `encode` after normalisation, `decode`
drops blanks.

> **Problem (text_targets): 1 point**
>
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k vocab
> ```

---

## §3 The ASR encoder

**Background.** Speech is bidirectional: the frame for "s" in "cats" is easier to read
knowing what follows. So the encoder is the base Transformer *without* the
causal mask, with a padding mask instead, over frames that were first subsampled 4x by
two strided convolutions (100 frames/s is too many; 25/s is about two per phoneme). The
subsampler is the Conformer one (ESPnet's `Conv2dSubsampling`: two `Conv2d(k=3, s=2)`
layers, 4x in time; Whisper instead uses two `Conv1d` layers for 2x). The blocks are the
base Transformer's pre-norm RMSNorm / SwiGLU / RoPE blocks, which is a simplification: a
Conformer block adds a depthwise-conv module and macaron half-step FFNs around the
attention, Whisper's encoder is a plain pre-norm Transformer with GELU FFNs and sinusoidal
positions, and wav2vec 2.0 gets its positions from a wide grouped conv. Nothing in this
module depends on that choice, and Appendix A lists it.

**Spec.** `Attention(d_model, heads, rope).forward(x, mask)` with an explicit boolean
`(B, 1, T, T)` mask using the repo's `Linear`, RoPE and `scaled_dot_product_attention`;
`Block` = pre-norm RMSNorm → attention → residual, RMSNorm → SwiGLU → residual;
`padding_mask(lengths, T)`; `ConvSubsample` (two `Conv2d(k=3, s=2, p=1)`, flatten
channels×bins, project to `d_model`; `out_length(L) = ceil(ceil(L/2)/2)`); `ASRModel.forward(mels,
lengths) → (log_probs (B, T', V), out_lengths)`. Padded frames must not influence valid
frames.

> **Problem (asr_encoder): 3 points**
>
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k "subsample or asr_forward"
> ```

**Notice.** The padding-invariance test is the one people fail. If any padded frame leaks
into a valid frame's output, the model's predictions depend on what else happens to be
in the batch, and batched evaluation will not match single-utterance evaluation. This is
the same batch-invariance problem as in Module 1 (`modules/01_engine/README.md`), from the
other direction.

---

## §4 CTC: training without alignments

**Background.** The encoder emits 25 frames per second; the transcript has about 15
characters per second; nobody tells you which frame is which character. CTC (Graves
2006) solves this by introducing a blank symbol and defining the probability of a
transcript as the sum over *all* frame-level paths that collapse to it (merge repeats,
delete blanks). That sum has exponentially many terms and a dynamic program computes it
in `O(T · S)`: the forward algorithm over the "extended" label sequence with blanks
interleaved.

**Spec.** `ctc_loss(log_probs (T, B, C), targets (B, S), input_lengths, target_lengths)`
→ per-sequence negative log-likelihood by the forward recursion in log space, reading
`α` at each sequence's own last frame. Use a large finite negative instead of `-inf` for
impossible states (the test checks the gradient is finite). `ctc_greedy_decode`: argmax
per frame, collapse repeats, drop blanks.

> **Problem (ctc): 3 points**
>
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k "ctc and not beam"
> ```
> Your loss must match `torch.nn.functional.ctc_loss(reduction="none")` to 1e-4 on a
> batch with different input and target lengths and a repeated label.

**Notice.** Three things worth carrying away.

1. *Marginalising over alignments is the whole idea.* Every alignment-free loss since
   (RNN-T, and in a different way the diffusion LM objective) is a variant of "sum over
   latent structure with a dynamic program".
2. *Greedy decoding is not MAP decoding.* The most probable path and the most probable
   label sequence differ because many paths collapse to one sequence. The gap is
   usually small for peaked CTC posteriors, which is why greedy is the default, and it
   matters as soon as you add a language model.
3. *The repeated-label rule.* "ll" in "hello" needs a blank between the two l's;
   without the `l'_s ≠ l'_{s-2}` condition the forward algorithm silently allows
   collapsing them and the loss is wrong while looking perfectly reasonable.

The training script uses torch's CTC for speed after verifying yours matches; your
Python loop over `T` is correct and about 50x slower.

### (optional) Prefix beam search

**Background.** Greedy decoding picks the best *path*; the quantity CTC defines is the
probability of a *label sequence*, summed over all paths that collapse to it. Prefix
beam search (Graves 2012; Hannun et al. 2014) searches over label prefixes directly: at
each frame extend every prefix in the beam by every symbol and merge the extensions that
collapse to the same prefix. The subtlety is the repeated label: extending `[1]` by
another `1` yields the prefix `[1, 1]` only if the path so far ended in a blank;
otherwise it is the same `1` still sounding. So every prefix carries two scores,
blank-ending and non-blank-ending.

**Spec.** `ctc_prefix_beam_search(log_probs (T, C), beam, blank) → list[int]` for one
sequence. Per prefix keep `(p_blank, p_nonblank)`; a blank extends the same prefix's
`p_blank` from its total; a label different from the prefix's last one extends the new
prefix's `p_nonblank` from the total; the *same* label as the last one extends the new
prefix's `p_nonblank` from `p_blank` only, and the unchanged prefix's `p_nonblank` from
`p_nonblank`. Prune to `beam` prefixes by total score after each frame.

> **Problem (ctc_beam): 1 point, optional**
>
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k beam
> ```
> One test has the best *path* all blanks while the best *prefix* is a label: greedy
> gets it wrong, beam search right. The other has `p(1) = 0.9` on three frames: the
> answer is `[1]` (probability 0.918) and not `[1, 1]` (0.081, the single path `1 _ 1`);
> a decoder that extends a repeated label from the prefix's total score instead of its
> blank-ending score returns `[1, 1]`.

Why optional: without a language model the beam changes nothing measurable on this
data (Appendix C: WER 0.062 beam versus 0.063 greedy on the same 100 clips). It earns
its place once you add an n-gram LM to the prefix scores (Hannun et al. 2014), which is
the natural extension if you want one.

---

## §5 SpecAugment and word error rate

**Background.** Speech datasets are small by LM standards (24 hours here). SpecAugment
(Park et al. 2019) masks random frequency bands and time spans of the input spectrogram
and remains the most effective regulariser in ASR. WER is edit distance over words
divided by reference words; it can exceed 1.

**Spec.** `spec_augment(mels, lengths, ...)` fills masks with the mean of the utterance's
valid frames and never touches frames beyond `lengths` (the test checks both);
`edit_distance`, `word_error_rate`.

> **Problem (specaugment_wer): 1 point**
>
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k "spec_augment or wer"
> ```

**Notice.** Masking with the mean rather than zero matters in log-mel space: zero is a
very loud value there (`log(1) = 0` while silence is about `-11.5`), so a zero mask is
not "missing information", it is "a burst of white noise". Augmentations have to be
expressed in the units the model sees.

---

## Training the recogniser

```bash
# about 55 min on one H200; writes data/speech/runs/asr_full/{asr.pt,log.jsonl}
python -m nano_everything.speech.train train-asr --run asr_full --steps 30000 --eval-every 2000
python -m nano_everything.speech.train eval-asr --run asr_full --beam 8 --beam-n 100
```

Reference configuration: 8 layers, `d_model` 384, 6 heads, `d_ff` 1536, 19.4M
parameters, batches of ≤40k padded frames (about 50 clips), AdamW with peak LR 1e-3,
2k warmup, cosine to 5e-5, SpecAugment on, bf16 autocast. See Appendix C for the
result and timing. A 200-step smoke run already produces recognisable character
strings; that is the signature of CTC on clean single-speaker audio.

---

## §6 TTS as the mirror problem

**Background.** Turn the arrow around: text in, mel frames out. The classic
autoregressive recipe (Tacotron 1 and 2, Transformer-TTS) predicts the next `r` mel
frames from the text and the frames so far, plus a stop probability. Three details carry
the system: the *reduction factor* `r` (predict 4 frames per step: fewer steps, easier
alignment; this is Tacotron 1's trick, `r = 2` in that paper, and Tacotron 2 went back to
`r = 1`), the *prenet* with dropout 0.5 that stays on at inference (it injects noise so
the model cannot copy the previous frame and drift), and the *stop token* (regression
has no end-of-sequence symbol).

Be precise about what you are building, because it is not Tacotron 2. Tacotron 2 is an
encoder–attention–decoder: a conv + BiLSTM text encoder, a 2-layer LSTM decoder reading
the encoder through location-sensitive attention, `r = 1`, a 5-layer conv *postnet* that
refines the predicted mel, MSE loss, and a WaveNet vocoder. Transformer-TTS keeps that
encoder–decoder shape and swaps the LSTMs for Transformer blocks with cross attention.
What you build here is the decoder-only relative: `[text chars][GO][mel chunks]` in one
causal Transformer with Transformer-TTS-style blocks, Tacotron 1's reduction factor, L1
loss, no postnet and no cross attention; it is the way a VLM (Module 2) interleaves
modalities and the way VALL-E and CosyVoice lay out their autoregressive stage, except
that our frames are continuous mels rather than codec tokens. Appendix A has the
row-by-row comparison.

Then audio: the model outputs mels, not waveforms. Griffin-Lim (1984) recovers a phase
that is consistent with a magnitude spectrogram by alternating STFT and inverse STFT;
with momentum (Perraudin 2013) 32 iterations suffice (the reference default; `say` and
`roundtrip` use 60). Mel → linear magnitude goes through the pseudo-inverse of the
filterbank. This is the stand-in for a neural vocoder: Tacotron 2 used a WaveNet
conditioned on the mel, today's systems use HiFi-GAN or Vocos, and the difference is the
metallic timbre you will hear in "Try it". Module 11 (`modules/11_audio/README.md`) builds
the neural codec that replaces this step and the token-based TTS that goes with it.

**Spec.** `TTSModel.forward(text, text_lengths, mel_in) → (mel_pred (B, M, F·r), stop_logits (B, M))`
with mask = causal ∧ key-padding (text padding at the end of the text segment must not
leak); `generate(text, max_steps)` autoregressive until `sigmoid(stop) > 0.5`;
`mel_to_linear` via `pinv`; `griffin_lim(magnitude, n_fft, hop, n_iter, momentum)`;
`log_mel_to_audio`. Training loss: L1 on mel plus BCE on stop with positive weight 8.

> **Problem (tts): 4 points**
>
> ```bash
> SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py -k "tts or mel_to_linear or griffin"
> ```
> The causality test perturbs future mel steps and text padding and demands identical
> earlier outputs. The Griffin-Lim test compares spectral convergence with torchaudio's
> implementation.

```bash
# about 35 min on one H200; writes data/speech/runs/tts_full/{tts.pt,log.jsonl}
python -m nano_everything.speech.train train-tts --run tts_full --steps 40000 --eval-every 4000
python -m nano_everything.speech.train roundtrip --asr-run asr_full --tts-run tts_full --n 50
```

**Notice.** The round trip is the evaluation idea to keep. There is no ground truth for
"does this synthetic speech say the sentence"; a recogniser is a cheap, consistent
judge, and the same trick (a model as the metric) is how image generators are scored
with CLIP and how LLM outputs are graded by LLMs. Its blind spot is also the same: the
judge's errors are counted against the generator, so always report the judge's own
error rate on real data next to the round-trip number (the script prints both).

The second thing to notice is *exposure bias*. Teacher-forced L1 keeps falling while
free-running generation can still babble, because the model never saw its own
mistakes during training. Prenet dropout is the Tacotron-era fix; scheduled sampling,
and later non-autoregressive TTS with explicit durations (FastSpeech), are the
principled ones.

The third thing is how long the output is. `modules/06_speech/samples.md` shows every
generated clip shorter than the recording of the same sentence, 476 against 562 frames
on average (−15%), and on the long sentences words go missing (LJ001-0183 loses "type"
and "and words"). Two mechanisms are in play, and it is worth separating them. First,
the stop head is trained with a positive weight of 8 and read at `sigmoid > 0.5`. The
minimiser of a weighted BCE is `σ = 8p / (8p + 1 − p)`, so that threshold fires at a true
stop probability of `1 / 9 ≈ 0.11`: the decoder stops as soon as stopping is 11%
plausible, not when it is likely. The weight is there because the positive class is one
step in about a hundred; the calibrated fix for the bias it introduces is a higher
threshold at inference, not retraining. Second, and larger here: measure before you
blame the stop token. `say` on the LJ001-0053 sentence gives 324 frames (3.76 s, stop
token after 81 decoder steps) against the 395-frame (4.58 s) recording, with every word
present and 0.10 s of trailing silence against the recording's 0.09 s, so nothing was cut
off; the model simply speaks 19% faster than the speaker, and on long sentences the
free-running decoder skips ahead and drops words. That is exposure bias from the other
side: under teacher forcing the pace is dictated by the ground-truth frames; free
running, the model's own slightly-too-early predictions compound.

---

## Try it: play with the trained models

Both checkpoints are self-contained (weights, hyper-parameters, feature normalisation
stats). The released ones live at

```
data/speech/ckpt/asr.pt    ← ASR, 30k steps, 19.4M params
data/speech/ckpt/tts.pt    ← TTS, 40k steps
```

which is where `bash scripts/download_checkpoints.sh` puts them, and where `transcribe`
and `say` look by default, so the commands below need no path flags. To play with a
model you trained yourself, pass `--asr-run asr_full` / `--tts-run tts_full` (a run name
under `data/speech/runs/`). Each command takes about 5 s on a GPU, almost all of it
start-up; a GPU is optional. `--help` on either subcommand lists every flag.

**Transcribe** any WAV/FLAC/OGG at any sample rate (stereo is averaged to mono, the file is
resampled to 16 kHz with the §1 resampler). `--wav` takes one or more files, or bare
LJSpeech clip ids, which are looked up under the data root. One line per file: path,
duration, transcript.

```bash
python -m nano_everything.speech.train transcribe --wav LJ001-0053 LJ001-0027     # two held-out clips
```
```
.../speech/LJSpeech-1.1/wavs/LJ001-0053.wav	4.58s	they must be considered to have ended the age of fine printing in italy
.../speech/LJSpeech-1.1/wavs/LJ001-0027.wav	9.64s	especially as regards the lower case letters and type very similar was used during the next fifteen or twenty years not only by showffer
```

The first is the reference transcript exactly; the same clip resampled to 44.1 kHz gives the
identical output. The second has one error, the German name at the end: "**showffer**" for
*Schoeffer*. Add `--beam 8` for prefix beam search (§4); without a language model it
changes nothing here.

**Say** a sentence the model never saw. It writes a Griffin-Lim WAV at 22.05 kHz and a PNG
of the generated mel next to it, under `data/speech/play/` unless you pass `--out`, and
prints how to listen to it:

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

The output is *not* deterministic across seeds, by design: the prenet keeps dropout on at
inference (§6), so every `--seed` is a different reading of the same sentence. A given seed
reproduces exactly. Three draws of the sentence above:

| `--seed` | frames | audio | stop |
|---|---|---|---|
| 0 | 268 | 3.11 s | stop token at step 67 |
| 1 | 300 | 3.48 s | stop token at step 75 |
| 2 | 268 | 3.11 s | stop token at step 67 |

If the stop token never fires the script says so (`hit --max-steps ... the audio is probably
cut off`); raise `--max-steps` or shorten the sentence. The model only knows `a-z`, space
and apostrophe (`CharVocab`, §2): digits and symbols are dropped with a warning, so
`"In 1998, Dr. Smith paid $4.50!"` becomes `in dr smith paid`. Spell numbers out.

Close the loop by feeding the synthetic audio back to the recogniser:

```bash
python -m nano_everything.speech.train transcribe --wav modules/06_speech/samples/say_fox.wav
```
```
modules/06_speech/samples/say_fox.wav	3.10s	the quickbrown fox jumps over the lasy dob
```

![mel revealed with the transcript](samples/roundtrip.gif)

The clip reveals the generated mel left to right while the recogniser's transcript
appears word by word; words that differ from the input sentence are shown in amber.

More of the same, chosen honestly: `modules/06_speech/make_showcase.py` runs 64 held-out
recordings through the recogniser and 50 held-out sentences round the text → TTS →
Griffin-Lim → ASR loop, scores every one by word error rate against the known text, and
keeps four of each with WER 0. The recogniser reaches WER 0 on 30 of the 64 clips (5.7%
WER over all 504 held-out clips); the round trip reaches it on only 4 of 50, so those four
are the exceptions and `modules/06_speech/samples/showcase.md` lists every score and the worst
cases verbatim.

![eight held-out examples: the mel revealed left to right with the transcript](samples/showcase_gallery.gif)

Two things to notice. The pangram is nowhere in LJSpeech, yet eight of nine words
survive text → mel → Griffin-Lim → mel → text; the errors ("lasy dob") are exactly the
fricative/plosive confusions a 60-iteration Griffin-Lim reconstruction with a metallic
phase estimate produces. And the recogniser is more fragile than it looks: hand it the
held-out clip downsampled to 8 kHz (telephone band) and the transcript degrades to
"they munst be conhiered yo have endered bhe age of find printing in italy", because
every training feature had energy above 4 kHz and the upper 40 mel bins now read as
silence. Whisper trains on such variety on purpose (Appendix A).

Useful knobs: `say --max-steps` (default 300 decoder steps = 1200 frames = 14 s, the cap
for long sentences), `say --gl-iters` (60; more iterations is slightly cleaner, slower),
`say --seed` (the prenet dropout draw and the Griffin-Lim initial phase), `transcribe --beam`.

---

## Appendix A: how this maps to the real system

The reference systems are Conformer-CTC (Gulati et al. 2020; the NeMo and ESPnet CTC
recipes), wav2vec 2.0 (Baevski et al. 2020, `fairseq/models/wav2vec/wav2vec2.py`), Whisper
(Radford et al. 2022, `whisper/audio.py` and `whisper/model.py`), Tacotron 2 (Shen et al.
2018) and Transformer-TTS (Li et al. 2019); for the parts this module leaves out, VITS (Kim
et al. 2021), F5-TTS (Chen et al. 2024), CosyVoice (Du et al. 2024), HiFi-GAN (Kong et al.
2020) and Vocos (Siuzdak 2023). SAME: the mechanism matches up to scale. SIMPLIFIED: same
mechanism, a detail dropped. DIVERGENT: a different mechanism from the named system.
OMITTED: a load-bearing component with no counterpart here.

| Component | This module | Real systems | Verdict |
|---|---|---|---|
| Data | LJSpeech 1.1: 24 h, one speaker, 22.05 kHz; ASR features at 16 kHz; 504 held-out clips | Conformer-CTC / wav2vec 2.0: LibriSpeech 960 h (wav2vec 2.0 pretrains on up to 60k h of LibriVox); Whisper: 680k h of multilingual web audio with its bandwidth and noise variety (hence the 8 kHz failure in Try it); Tacotron 2: 24.6 h of one professional speaker, i.e. LJSpeech-sized; F5-TTS / CosyVoice: ~100k h multi-speaker | SIMPLIFIED (scale, one speaker) |
| Front end (§1) | 80-bin HTK mel, natural log floored at `1e-5`, 25 ms / 10 ms; per-bin mean/std from the training set | Conformer-CTC: same fbank with CMVN; Whisper `audio.py::log_mel_spectrogram`: same STFT, Slaney filters, `log10`, floor at max − 8, `(x+4)/4`, 30 s padding, 128 bins in large-v3; wav2vec 2.0 / HuBERT `ConvFeatureExtractionModel`: no mel at all, 7 strided 1-D convs (512 channels, kernels 10,3,3,3,3,2,2, strides 5,2,2,2,2,2,2) on raw waveform, 20 ms stride | SAME (Conformer), SIMPLIFIED (Whisper), DIVERGENT (wav2vec 2.0) |
| Text targets (§2) | 28 characters + blank | wav2vec 2.0 fine-tuning: characters; NeMo Conformer-CTC: SentencePiece BPE, 128–1024 units; Whisper: GPT-2 byte-level BPE plus task and language tokens | SAME (wav2vec 2.0), SIMPLIFIED (BPE) |
| ASR encoder (§3) | 8 bidirectional pre-norm blocks, RMSNorm, SwiGLU, RoPE, 19.4M params | Conformer block (Gulati 2020, Fig. 1): macaron half-step FFN, MHSA with relative positions, depthwise-conv module, half-step FFN; Whisper `model.py::AudioEncoder`: pre-norm Transformer, GELU, sinusoidal positions; wav2vec 2.0: Transformer with a grouped conv (kernel 128, 16 groups) as relative positional embedding | SIMPLIFIED (no conv module, no macaron FFN) |
| Subsampling (§3) | `ConvSubsample`: two `Conv2d(k=3, s=2, p=1)` + SiLU, 4x in time, channels×bins → `Linear` | ESPnet `Conv2dSubsampling`: two `Conv2d(k=3, s=2)` + ReLU, 4x, then `Linear`; Whisper: `Conv1d(k=3)` + `Conv1d(k=3, s=2)` with GELU, 2x (50 frames/s); wav2vec 2.0: the waveform conv stack itself (320x on samples, 50 frames/s) | SAME (Conformer, up to SiLU vs ReLU and padding) |
| CTC objective (§4) | forward algorithm in log space, matched to `F.ctc_loss`, which the training script uses | Conformer-CTC: same (the Conformer paper itself uses an RNN-T decoder; ESPnet trains hybrid CTC + attention); wav2vec 2.0: CTC only at fine-tuning, after contrastive + diversity pretraining over quantised latents; Whisper: autoregressive text decoder with cross-entropy | SAME (CTC); OMITTED (self-supervised pretraining, Appendix B); DIVERGENT (Whisper) |
| Decoding (§4) | greedy; prefix beam search with no LM | greedy is the production default for CTC; wav2vec 2.0 and NeMo add n-gram (KenLM) or Transformer LM fusion inside the beam; Whisper: beam 5 with temperature fallback | SIMPLIFIED (no LM fusion) |
| SpecAugment (§5) | 2 frequency masks ≤ 15 bins, 2 time masks ≤ 5% of the utterance, filled with the utterance mean, applied after normalisation | Park et al. 2019 LibriSpeech policy: F = 27 with 2 frequency masks, time masks T = 100, values set to zero on mean-normalised features (our mean fill), plus time warping; Conformer: F = 27 and 10 time masks ≤ 5% of length; wav2vec 2.0 masks latent time-steps with a learned mask vector instead; Whisper added SpecAugment in large-v2 | SAME (masking); OMITTED (time warping, which Park et al. report matters least) |
| WER eval (§5) | WER and CER on 504 held-out LJSpeech clips after `normalize_text` | LibriSpeech test-clean / test-other; Whisper runs `normalizers/english.py` on both sides before scoring | SIMPLIFIED (one speaker, no standard test set) |
| TTS architecture (§6) | decoder-only causal Transformer over `[text][GO][mel chunks]`, r = 4, 6 layers, `d_model` 384, L1 loss, no postnet | Tacotron 2 (Shen 2018, §2): conv + BiLSTM encoder, location-sensitive attention, 2-layer LSTM decoder, r = 1, 5-conv postnet, MSE, WaveNet; Transformer-TTS: encoder–decoder Transformer with cross attention, same prenet/postnet/stop; Tacotron 1: r = 2; VALL-E / CosyVoice: decoder-only prefix layout over codec tokens | DIVERGENT from Tacotron 2; SAME layout as the AR stage of token TTS, with continuous frames |
| Prenet and stop token (§6) | 2 × (`Linear` → ReLU → Dropout 0.5), dropout on at inference; stop = BCE with positive weight 8, read at `sigmoid > 0.5` | Tacotron 2 §2.2: same prenet, dropout 0.5 kept at inference, stop token thresholded at 0.5; Transformer-TTS reports weighting the positive stop token 5–8x; F5-TTS has no stop token (length is fixed from the text) | SAME |
| Vocoder (§6) | Griffin-Lim with momentum 0.99 (Perraudin 2013), 32 iterations by default, 60 in `say` and `roundtrip`; mel → linear by `pinv` | Tacotron 2: WaveNet conditioned on the mel; HiFi-GAN: transposed-conv generator, multi-period + multi-scale discriminators, mel + feature-matching loss; Vocos: ConvNeXt stack predicting STFT magnitude and phase, ISTFT head, GAN + mel loss (F5-TTS's vocoder); CosyVoice: HiFi-GAN family | SIMPLIFIED (stand-in); the neural codec is built in Module 11 (`modules/11_audio/README.md`) |
| TTS paradigm | autoregressive mel regression | 2024–25 production: F5-TTS (DiT, flow matching on mel, text padded to mel length, infilling, no duration model), CosyVoice (AR LM over semantic speech tokens → flow matching → vocoder), VITS (VAE + normalising flows + adversarial training, monotonic alignment search, waveform out; not flow matching) | OMITTED here; the token-LM paradigm is Module 11 (`modules/11_audio/README.md`) |
| Round-trip eval (§6) | our own CTC recogniser transcribes 50 synthesised held-out sentences; WER reported next to the judge's WER on the real recordings | F5-TTS / CosyVoice: WER by Whisper-large-v3 (English) or Paraformer (Chinese) on LibriSpeech-PC and Seed-TTS eval, plus speaker similarity (WavLM) and MOS/CMOS; Tacotron 2: MOS only | SAME (ASR as judge); SIMPLIFIED (no speaker similarity, no MOS) |
| Recipe | AdamW β = (0.9, 0.98), peak 1e-3 (ASR) with 2k warmup and cosine to 5%, grad clip 1.0, bf16, ≤ 40k padded frames per batch, 30k / 40k steps on 24 h | Conformer: Adam β2 = 0.98, Transformer warmup schedule, dropout 0.1; wav2vec 2.0 BASE: 400k pretraining updates on 64 GPUs, then CTC fine-tuning; Whisper: AdamW, 2^20 updates, batch 256 segments; Tacotron 2: Adam 1e-3 decaying to 1e-5 after 50k iterations, batch 64 on one GPU (the WaveNet took 32) | SIMPLIFIED (scale and steps) |

## Appendix B: what is left out, and one paragraph on each

- **Neural vocoders** (WaveNet, HiFi-GAN, Vocos, BigVGAN). Griffin-Lim audio is
  intelligible but metallic because the phase is only approximately consistent. A
  GAN-trained vocoder maps mel to waveform directly (HiFi-GAN upsamples with transposed
  convs; Vocos predicts STFT magnitude and phase and runs one inverse STFT) and is the
  reason modern TTS sounds natural. Needs days of training to be good; the interface (mel
  in, wav out) is unchanged. Module 11 (`modules/11_audio/README.md`) builds the neural codec
  that takes over this role.
- **Self-supervised pretraining** (wav2vec 2.0, HuBERT). Pretrain the encoder on
  unlabelled audio (wav2vec 2.0: contrastive loss against quantised latents plus a
  codebook-diversity term; HuBERT: masked prediction of k-means cluster ids), then
  fine-tune with CTC on a few hours of transcripts. It is why 10 minutes of labels can
  give a usable recogniser, and it needs LibriVox-scale unlabelled audio to pay off,
  which 24 hours of one speaker is not.
- **Discrete audio tokens** (SoundStream, EnCodec, DAC, Mimi). Residual vector
  quantisation of a codec's latent gives a few hundred tokens per second of audio; then
  speech becomes a language-modelling problem (VALL-E, AudioLM, CosyVoice) and the whole
  of Module 1 (the engine) applies. The codec itself is an autoencoder with adversarial
  and perceptual losses. Built in Module 11 (`modules/11_audio/README.md`).
- **Flow-matching TTS** (Voicebox, E2 TTS, F5-TTS, CosyVoice's second stage). Instead of
  regressing frames one step at a time, learn a vector field that carries noise to the
  whole mel spectrogram conditioned on text, and integrate it in a few dozen steps; the
  text is padded to the mel length and the model infills, so there is no attention
  alignment, no duration predictor and no stop token. This is the paradigm behind most
  2024–25 TTS systems. (VITS is a different thing: a VAE with normalising flows and
  adversarial training that emits the waveform directly.) The Module 4 flow functions
  (`modules/04_imggen/README.md`) are the right starting point if you want to build it.
- **Speech LMs and full-duplex dialogue** (Moshi, GPT-4o voice). A Transformer over
  interleaved text and audio tokens, often with a small depth-wise transformer to
  predict the RVQ codebooks per step. Needs tens of thousands of hours; Module 11 builds
  a small one on LJSpeech.
- **Encoder-decoder ASR with attention** (Whisper). Replaces CTC with an autoregressive
  text decoder cross-attending to the encoder, which gives punctuation, casing and
  implicit language modelling. Training it on 24 hours works, but the decoder's
  implicit LM overfits the book vocabulary; CTC is the better teaching tool here.
- **Streaming** (RNN-T, chunked Conformer). Recognise while the speaker talks: causal
  or chunk-limited attention and a decoder whose emission is monotone in time.
- **Non-autoregressive TTS** (FastSpeech 2, VITS). Predict phoneme durations
  explicitly, upsample, decode all frames in parallel. No exposure bias, no stop
  token, 100x faster. The durations have to come from somewhere: FastSpeech 1 distilled
  them from an autoregressive teacher's attention, FastSpeech 2 takes them from a forced
  aligner (Montreal Forced Aligner), and VITS learns them inside the model with monotonic
  alignment search over its own likelihood, which is what made end-to-end training work.

## Appendix C: what the reference implementation achieved

Filled in from the actual runs on this host; see `modules/06_speech/samples.md` for
transcripts, spectrograms and WAVs.

| model | result |
|---|---|
| ASR (layers=8, d_model=384, 30000 steps, 55 min) | WER 0.057 greedy, CER 0.013 |
| ASR, prefix beam search (100-clip subset) | WER 0.062 (greedy on same subset 0.063) |
| TTS (layers=6, d_model=384, r=4, 40000 steps, 34 min) | round-trip WER 0.209 on 50 sentences; judge WER on real audio 0.046 |

## Appendix D: scoring

| Section | pts |
|---|---|
| §1 front_end | 3 |
| §2 text_targets | 1 |
| §3 asr_encoder | 3 |
| §4 ctc | 3 |
| §4 ctc_beam (optional) | 1 |
| §5 specaugment_wer | 1 |
| §6 tts | 4 |
| **Total** | **16** |

Full marks: `SPEECH_IMPL=skeleton python -m pytest modules/06_speech/test_speech.py` is green, and
`train-asr` + `train-tts` + `roundtrip` reproduce numbers in the range of Appendix C.
