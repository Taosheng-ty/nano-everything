# Module 11: Speech In, Speech Out — Neural Codecs and Audio Language Models

*Part of [nano-everything](../../README.md), module 11. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You turn speech into a few hundred integers per second with a neural codec you train yourself
(SoundStream / EnCodec / Mimi), then treat those integers as a language: a Transformer that
speaks from text (VALL-E / CosyVoice), and one that listens to two seconds of speech and keeps
talking while writing down what it is saying (Moshi's inner monologue). Everything is trained
on LJSpeech on one GPU (the released models take about 1.7 GPU-hours; the runs that failed
and are kept in Appendix B bring the total to 3.5), and everything is judged by Module 6's
recogniser, so every claim in this handout comes with a word error rate.

---

## 0. Why a researcher should build this

Every speech-capable LLM of the last two years (GPT-4o voice, Gemini Live, Moshi, Qwen2.5-Omni,
Kimi-Audio, Step-Audio) rests on the same two ideas: a *neural codec* that makes audio
discrete, and a *decoder-only Transformer* that models the codes next to text. Both are small
once you have built them, and both hide decisions that leak straight into research:

| Idea | Where it shows up |
|---|---|
| Causal conv codec, 50 Hz | SoundStream, EnCodec, Mimi, DAC: the "tokenizer" of every audio LM |
| Residual vector quantisation | why audio has *K* tokens per step; where bitrate comes from; codebook collapse |
| EMA codebooks + dead-code reset | the trick that makes VQ train at all (also in VQ-VAE image tokenizers) |
| Quantizer dropout | one codec, every bitrate; why codebook 0 carries the most |
| Multi-scale mel loss | the perceptual objective; why codecs sound fine while their waveform SNR is negative |
| Semantic distillation | Mimi's first codebook learns *what* was said, not how it sounded |
| Delay pattern | MusicGen's answer to "K tokens per step" without a K× longer sequence |
| Multi-stream decoder | one Transformer, text stream + K audio streams summed at the input (Moshi) |
| LLM-TTS | text prefix → audio tokens; a neural decoder replaces Module 6's Griffin-Lim |
| Inner monologue | predict the words *ahead* of the audio: a free, large semantic gain |
| Recogniser as judge | WER on generated speech; the same "model as metric" idea as Module 6 |

**The bar.** The codec must reproduce held-out LJSpeech so that the Module 6 recogniser's WER
on the reconstruction is within a few points of its WER on the original (reached: 6.9 % vs
5.7 %). TTS should beat Module 6's Griffin-Lim round trip (WER 20.9 %; **not reached**: 76 %,
and the handout says why). The speech LM's continuation must be intelligible English whose
monologue matches what it actually said (reached in part: 64 % real words, against 54 %
without the monologue and 88 % for real speech). Appendix B has every number.

**Not built.** The adversarial (discriminator) and feature-matching losses of real codecs,
Mimi's Transformer bottleneck, the RQ/depth Transformer alternative to the delay pattern,
multi-speaker prompting, full-duplex streaming. Appendix A names each and says what the
real system does.

---

## 1. Setup

```
nano_everything/audio/skeleton.py    ← you implement this (docstrings are the spec)
nano_everything/audio/reference.py   ← full solution; peek only after a section passes
nano_everything/audio/train.py       ← prepare / train-codec / eval-codec / tokenize / train-tts / train-slm / eval-tts / eval-slm
nano_everything/audio/play.py        ← codec / say / continue (Try it)
modules/11_audio/test_audio.py               ← the grader, one -k group per section
modules/11_audio/samples.md             ← what the trained models produce (wavs, mels, a GIF)
```

Select the implementation with an environment variable and run one section at a time:

```bash
AUDIO_IMPL=skeleton  python -m pytest modules/11_audio/test_audio.py -k "causal or encoder_decoder"   # your code
AUDIO_IMPL=reference python -m pytest modules/11_audio/test_audio.py                                  # sanity: all green
```

The tests run on CPU in about a minute. Oracles: hand-built codebooks for the RVQ arithmetic,
`torchaudio` for the multi-scale mel loss and for CTC forced alignment, exact index
arithmetic for the delay pattern and the stream layouts, and a tiny codec fitted on a sine for
the end-to-end round trip.

**Data.** LJSpeech 1.1 (13,100 clips, 24 h, one speaker, 22.05 kHz), the same copy Module 6
uses under `$NANO_DATA/speech/LJSpeech-1.1`. The codec works at 16 kHz, so the first step
resamples everything once with Module 6's windowed-sinc resampler:

```bash
python -m nano_everything.audio.train prepare          # → $NANO_DATA/audio/wav16.pt (2.7 GB of int16)
```

Every 26th clip by id is held out (504 clips), as in Module 6, so the recogniser never saw
the evaluation clips either.

**Reused from other modules.** The mel front end and the recogniser come from Module 6
(`modules/06_speech/README.md`; `data/speech/ckpt/asr.pt` is the judge throughout). The text
tokenizer is the 10k TinyStories BPE and the Transformer blocks are the base model's; the
TTS and speech LMs start from the base checkpoint `data/base/ckpt/tinystories.pt`.

---

## §1 A causal convolutional codec

**Background.** A waveform at 16 kHz is 16,000 numbers per second; an LM wants a few dozen
symbols. SoundStream (Zeghidour et al. 2021) and EnCodec (Défossez et al. 2022) use a fully
convolutional autoencoder: a stack of residual units and strided convolutions with strides
(2, 4, 5, 8) that divides the rate by 320 → **50 frames per second**, a quantiser (§2) in the
middle, and a mirror-image decoder with transposed convolutions. Everything is *causal*
(left padding only) so the codec can run on a live stream, which is what Moshi and the
Qwen-Omni Talker need. Mimi (Défossez et al. 2024) is the same design at 24 kHz with
strides giving 12.5 Hz plus a Transformer in the bottleneck; we keep SoundStream's 50 Hz
because a 24-hour single-speaker corpus is too small for a 12.5 Hz codec without a
discriminator, and because 50 Hz gives the LM in §5 more, easier, frames.

**Spec.** `CausalConv1d(in, out, kernel, stride, dilation)`: left-pad by
`dilation·(kernel−1) − (stride−1)` so output `t` depends on inputs `≤ t·stride` and the length
divides exactly. `CausalConvTranspose1d(in, out, stride)`: kernel `2·stride`, trim the trailing
`kernel − stride` samples. `ResidualUnit(ch, dilation)`: `x + conv1x1(ELU(conv7_dilated(ELU(x))))`.
`Encoder`: `conv7(1→C)`, one `EncoderBlock` per stride (3 residual units with dilations 1, 3, 9,
then a strided conv that doubles the channels), `ELU`, `conv3(16C→D)`; output `(B, T, D)`.
`Decoder` mirrors it. `C = 32`, `D = 128`.

> **Problem (codec_convs): 2 points**
>
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k "causal or encoder_decoder"
> ```
> The tests perturb the second half of the input and demand identical outputs for the first
> half (causality), check `out_len = in_len / stride` exactly, and check 16,000 samples give
> 50 frames.

**Notice.** The padding arithmetic is the whole content of "causal". Get it off by one and the
encoder sees one future sample per layer, which is invisible in every metric and fatal for
streaming: the decoder's first sample depends on audio the encoder has not received yet.
The causality test is cheap and should exist for every component of a streaming system; the
Module 1 engine has the same test from the other side (KV-cache equivalence).

---

## §2 Residual vector quantisation

**Background.** A single codebook of 1024 vectors gives 10 bits per frame, 500 bps: too coarse.
Making the codebook larger is exponential in cost. RVQ (SoundStream §3.2) makes it *additive*:
quantizer 1 codes the latent, quantizer 2 codes the residual left by quantizer 1, and so on;
the reconstruction is the sum of the chosen entries. `K = 8` codebooks of 1024 give 80 bits
per frame = **4 kbps** at 50 Hz, with 10 bits of cost per step for the LM rather than 80.

Codebooks are not trained by gradient. Each entry is an exponential moving average of the
latents assigned to it (van den Oord et al. 2017, Appendix A.1), and the encoder is trained
with a *commitment loss* that pulls latents toward the entry they chose, plus the
straight-through estimator (the decoder sees the quantised vector, the encoder gets the
identity gradient). Two tricks keep this alive. **Dead-code reset** (EnCodec): any entry whose
running cluster size falls below a threshold is replaced by a random latent from the current
batch, so no entry can stay unused. **Quantizer dropout** (SoundStream): train each batch with
a random number of codebooks `n_q ∈ {1..K}`, so the first codebooks learn to carry the most
and one model serves every bitrate.

Mimi adds one more idea: the first codebook should be *semantic*. Its **split RVQ** quantises
the latent twice in parallel, with a one-level semantic quantizer and a `K−1`-level acoustic
RVQ, and sums the two outputs, so the acoustic path does not have to encode "what the
semantic quantizer left out". The semantic codebook gets its meaning from a distillation
loss (§3).

**Spec.** `VectorQuantizer(size, dim, decay, threshold)`: `quantize` (nearest entry in squared
Euclidean distance), `dequantize`, `ema_update` (EMA of counts and sums, Laplace-smoothed
division, dead-code reset exactly as in the docstring), `forward` (k-means initialisation on
the first training batch, then quantise + update). `ResidualVQ(n_q, …)`: `forward(z, n_q) →
(q, codes (B, n_q, T), commit)` with EnCodec's per-layer commitment `mean_k MSE(r_k, sg(q_k))`
and the straight-through output `z + sg(Σq_k − z)`; `encode`, `decode`. `SplitResidualVQ` with
the same interface. `codebook_usage(codes, size) → (fraction used, perplexity)`;
`bitrate_bps(n_q, codebook_size, frame_rate)`.

> **Problem (rvq): 4 points**
>
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k "rvq or vq_ema or codebook_usage or split_rvq"
> ```
> The residual-arithmetic test plants two codebooks by hand and checks the codes, the sum,
> the non-increasing residual, the per-layer commitment value and the straight-through
> gradient. The EMA test checks the exact cluster sizes after one update and that the dead
> entry was replaced by a batch vector.

**Notice.** Watch `codebook_usage` during training (the training log prints it every 100
steps). A healthy 1024-entry codebook sits at 95–100 % used with perplexity 700–900; the
reference run reaches that within the first 1000 steps *because* of the reset. Without it,
k-means initialisation on one batch leaves a third of the entries nowhere near any latent
and they never move again. The same pathology, under the name "codebook collapse", is why
image tokenizers (VQGAN, MaskGIT) went to the same EMA + reset recipe, and why several recent
tokenizers (FSQ, LFQ) removed the learned codebook altogether. Also notice what quantizer
dropout buys: `eval-codec` evaluates the one trained model at 1, 2 and 4 kbps.

---

## §3 What the codec is trained to match

**Background.** The reconstruction target is not the waveform. Two waveforms with identical
spectrograms but different phase sound the same and have an SNR near zero against each
other, so an L1 loss on samples teaches the decoder to hedge toward silence. EnCodec's
objective is a **multi-scale log-mel loss**: log-mel spectrograms at window sizes 2^7 … 2^11
(8 to 128 ms), an L1 and an L2 term at each scale, averaged; short windows see onsets and
long windows see pitch. Plus a small time-domain L1 (weight 0.1) and the commitment loss
(weight 1). Real codecs add a multi-scale STFT *discriminator* with an adversarial and a
feature-matching loss; that is what makes EnCodec sound clean rather than slightly
breathy. **This module omits the discriminator** (it roughly doubles training cost and
adds a GAN to debug); the consequence is audible breathiness in the reconstructions and
is measured honestly below. The mel loss optimises exactly what the recogniser listens to,
which is why intelligibility survives.

Mimi's **semantic distillation**: the semantic codebook's output is projected and asked to
match a frozen speech encoder's features (WavLM in Mimi) by cosine distance, time-averaged
to the teacher's frame rate. Our teacher is Module 6's CTC encoder (25 Hz, 384-d): a
supervised model that knows the phonetic content of a frame and nothing about its timbre.

**Spec.** `multi_scale_mel_loss(x, y)` exactly as in the docstring (`log_mel_spectrogram` from
Module 6 with `n_fft = 2^s`, `hop = n_fft / 4`, `n_mels = min(64, n_fft / 4)`; per scale
`mean|ΔL| + sqrt(mean ΔL²)`; mean over scales). `codec_loss(wav, wav_hat, commit, λ_t, λ_f,
λ_w)`. `distill_loss(q_semantic, proj, target)`: average `r = T / T'` consecutive frames,
project, `1 − cos`. `Codec.forward(wav, n_q) → (wav_hat, codes, commit)`, `encode`, `decode`
(right-pad to a whole number of frames). `snr_db`.

> **Problem (codec_losses): 2 points**
>
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k "mel_loss or distill or sine"
> ```
> The mel-loss test compares against `torchaudio.transforms.MelSpectrogram` at two scales.
> The sine test fits a 4-channel codec for 300 steps on one tone and requires SNR > 10 dB,
> a halved loss, and a non-zero gradient at the encoder from the reconstruction loss alone
> (the straight-through estimator).

**Notice.** The sine test trains with the time-domain weight at 1.0, not 0.1, *because* the
mel loss is phase-blind: with EnCodec's weights the same codec reaches a mel distance near
zero and an SNR of −2 dB on the same sine, and so does the full LJSpeech codec (Appendix B).
Negative SNR with intelligible audio is the normal state of a codec trained without a
waveform-matching term, not a bug. If you ever see a codec paper report SNR, it is either
a waveform-domain model or a bug.

---

## Training the codec

```bash
# about 70 min on one H200 (two runs can share a GPU); writes data/audio/runs/codec/{codec.pt,log.jsonl}
python -m nano_everything.audio.train train-codec --run codec --steps 30000
# Mimi variant: split RVQ with the semantic codebook distilled from the Module 6 recogniser
python -m nano_everything.audio.train train-codec --run codec_mimi --steps 30000 --split 1 --distill 1.0
# held-out mel distance and WER at 1, 2 and 4 kbps
python -m nano_everything.audio.train eval-codec --run codec
```

Reference configuration: C = 32 (channels 32 → 512), D = 128, K = 8 × 1024, 9.8M parameters,
batches of 32 two-second crops, AdamW (β = 0.5, 0.9) at 3e-4 with cosine decay, bf16
autocast, quantizer dropout with probability 0.5, dead-code threshold 1.0, encoder and
decoder compiled with `torch.compile` (1.5× faster steps; the eager conv stack is
launch-bound at 16 kHz, and the EMA update must avoid host syncs). The two runs above took
54.6 and 60.6 min sharing one H200 (about 6.5 steps/s each). The mel loss falls fast for 5k
steps and slowly afterwards (held-out mel distance 1.55 → 0.98 → 0.71 at 2k / 6k / 30k steps
for the plain run); codebook usage is at 99–100 % from step 1000, perplexity 800–930 of 1024.
**The released codec is the Mimi variant** even though the plain one reconstructs slightly
better (judge WER 6.9 % vs 6.3 % at 4 kbps): the LM section explains why the semantic
codebook matters more than 0.6 WER points.

---

## §4 K tokens per step: the delay pattern

**Background.** A frame is now 8 integers. Flattening them makes the LM's sequence 8× longer
(400 steps per second). VALL-E trains two models instead: an autoregressive one for codebook
0 and a non-autoregressive one for codebooks 1–7. Moshi and the Qwen-Omni Talker use an
*RQ-Transformer*: a small *depth* Transformer runs over the K codebooks of one frame,
conditioned on the big *temporal* Transformer's state. MusicGen (Copet et al. 2023) found a
simpler third option that we use: the **delay pattern**. Shift codebook `k` right by `k`
steps. At step `s` the model emits codebook 0 of frame `s`, codebook 1 of frame `s−1`, …,
codebook 7 of frame `s−7`, all from one hidden state. The coarse code of a frame is known
(and fed back in) one step before its finer codes are drawn, which is most of what the
depth Transformer buys, at a cost of `K−1` extra steps per utterance instead of `K×`.

**Spec.** `delay_pattern(codes (B, K, T), pad) → (B, K, T+K−1)` and `undelay_pattern` as in the
docstrings; `AUDIO_PAD` fills the holes.

> **Problem (delay_pattern): 2 points**
>
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k delay_pattern
> ```

**Notice.** The pattern is a statement about *conditional independence*: within one step,
the K emitted codes are sampled independently given the hidden state. The delay makes that
cheap to get away with, because the code most correlated with codebook `k` of frame `t`
(codebook `k−1` of the same frame) is already in the input. The RQ-Transformer removes the
independence assumption and is what you want when the codebooks are strongly coupled, as at
Mimi's 12.5 Hz; the delay pattern is what you want when the sequence is short enough that
K−1 extra steps are free. Both are a few lines once the streams exist.

---

## §5 One Transformer, many streams

**Background.** Moshi's layout (Défossez et al. 2024, §3.4) is the one every speech LLM
converged on: the decoder's input at step `s` is the **sum** of a text embedding and K audio
embeddings (one table per codebook), and its output is a text head plus K audio heads.
Nothing else about the Transformer changes: the blocks are the base model's
`TransformerBlock`, and the TTS and speech LMs start from the TinyStories checkpoint
(CosyVoice starts from a text LLM for the same reason: the text stream arrives already
understood). The two models of this module are the *same class*; they differ only in what
the streams hold (§6).

**Spec.** `AudioLM(cfg)`: `text_emb`, `audio_emb[k]`, the base blocks with RoPE, `ln_final`,
`text_head`, `audio_head (d → K·V_audio)`; `embed(text, audio)`; `forward → (text_logits (B, S,
V_text), audio_logits (B, K, S, V_audio))`; `load_base_lm(state_dict)` copies the blocks, the
final norm, the 10k token-embedding rows and the LM head. `stream_loss(text_logits, audio_logits,
text, audio, text_mask, audio_mask) → (text_loss, audio_loss)`: next-step cross-entropy per
stream, averaged over the masked target positions (and over K for audio).

> **Problem (audio_lm): 3 points**
>
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k "audio_lm or load_base or stream_loss"
> ```

**Notice.** Summing the embeddings rather than concatenating or interleaving is what keeps
the sequence length equal to the number of frames and lets the text stream live *inside* the
audio timeline. It is also why the text stream needs explicit `PAD` tokens meaning "no new
word here": the model must predict silence on the text stream as a token, which is where
Moshi's word timing comes from (its `PAD`/`EPAD` tokens). Compare the VLM of Module 2
(`modules/02_vlm/README.md`), where image and text tokens are *interleaved* instead: the right
layout depends on whether the modalities share a clock.

---

## §6 Two tasks, one layout: TTS prefix and the inner monologue

**Background.** *TTS* (VALL-E, CosyVoice): the text occupies a prefix on the text stream (audio
stream at `PAD`), then the delayed audio codes follow (text stream at `PAD`) and codebook 0
ends with `AUDIO_EOS`. Loss on the audio stream only.

*Speech LM with inner monologue* (Moshi §3.4.4): there is no prefix. The text stream is
**time-aligned** with the audio: each word's BPE tokens sit at the frame where the word starts,
and `PAD` elsewhere; and the text runs `text_lead` frames **ahead** of the audio (we use 10
frames = 200 ms; Moshi puts text first inside each step via its depth Transformer, and uses
larger offsets for its TTS and ASR variants). Loss on both streams. The model thereby
decides *what word comes next* before it produces the sound of it, and Moshi showed this
alone is worth a large gain in the semantic quality of generated speech. We test that claim
with a codec-only baseline: the same model with the text stream removed.

Word timings for the monologue come from the recogniser: **CTC forced alignment**, the
Viterbi version of Module 6's forward algorithm over the known transcript, gives the frame
at which each character is emitted; the first letter of each word is its start.

**Spec.** `ctc_forced_align(log_probs (T, C), targets (S,)) → path (T,)` (must match
`torchaudio.functional.forced_align`); `word_start_frames(path, space_id)`;
`monologue_stream(word_tokens, word_starts, n_frames)`; `build_tts_sequence(text_ids, codes)`
and `build_slm_sequence(text_stream, codes, text_lead, monologue)` returning `text`, `audio`
and the two loss masks exactly as in the docstrings; `collate_streams`.

> **Problem (alignment_streams): 3 points**
>
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k "forced_align or word_start or build_tts or build_slm"
> ```
> The layout tests spell out the exact token at every position of a 2-codebook, 3-frame
> example for both tasks, including where the loss masks switch on.

**Notice.** The monologue is *supervision for free*: the transcripts were already there, and
the alignment came from a model you trained in Module 6. In Moshi it comes from Whisper on
seven million hours of unlabelled audio. The general pattern, "make the model predict a
cheap symbolic shadow of the hard modality, one step ahead", is also what chain-of-thought
does for text and what action tokens do in VLA models. The second thing to notice is the
lead. At lead 0 the text token and the first audio frame of a word would be *sampled
independently* in the same step (§4's conditional independence), and the text would stop
conditioning the audio of its own word; at a large lead the model must plan far ahead with
nothing to anchor the timing. 200 ms, half a word, is the compromise this module uses.

---

## §7 Sampling through the pattern

**Background.** Generation is next-step prediction on every stream at once, with three
details. Special tokens are masked out where they make no sense (`PAD` is never sampled;
`EOS` only on codebook 0 after a minimum length). When codebook 0 emits `EOS` the delay
pattern still owes `K−1` columns in which codebooks `≥ j` carry real frames; those are drawn
with codebook 0 forced to `PAD`, the staircase is cleaned and the result is undelayed. For
continuation, every token whose frame is still inside the prompt (codebook `k` of column `c`
is frame `c−k`) is teacher-forced from the prompt and the rest are sampled, while the text
stream is sampled from the first step after the prompt's known text.

There is a third sampler, and it is the one the released TTS uses. Moshi's paper points out
that a model trained with the inner monologue is already a TTS: **force the content of the
text stream to a script and let the model choose the timing**. At each step the model samples
a text token; if it is not `PAD`, it is replaced by the next token of the script (if the model
has been silent for `max_gap` steps the next token is forced anyway); when the script runs out
the text stream is forced to `PAD` and generation stops `tail_frames` later.

**Spec.** `sample_logits(logits, temperature, top_k)`; `finish_delay(audio, n_q)`;
`tts_generate(model, text_ids, max_frames, …, guidance) → (codes (1, K, T), stopped)` (the VALL-E
prefix sampler; `guidance > 1` runs the null prefix `[BOS, TEXT_NULL, EOS]` over the same audio
in parallel and samples from `u + g·(c − u)`, MusicGen's classifier-free guidance, for a model
trained with text dropout); `fill_acoustic(model, cb0, text_lead, …) → codes (1, K, T)` (stage 2
of a two-stage TTS: codebook 0 is forced to the given tokens, codebooks 1…K−1 are sampled from a
codec-only speech LM, which can do this without retraining because codebook `k` is delayed by
`k` columns and so sees the semantic token of the frame it fills); `slm_continue(model, text_stream, codes, n_frames, text_lead, monologue, …) →
(text_stream, codes)`; `tts_forced_monologue(model, word_tokens, text_lead, max_frames, …) →
(text_stream, codes)`. No KV cache (the full prefix is recomputed each step; Module 1 has the
cache).

> **Problem (sampling): 3 points**
>
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k "sample_logits or tts_generate or finish_delay or forced_monologue or fill_acoustic"
> ```
> The continuation test checks the prompt codes come back untouched, that no special token
> leaks into the output and that the codec-only mode writes no text. The forced-monologue test
> checks that exactly the script's tokens appear on the text stream, in order, and that the
> model is never allowed to stay silent longer than `max_gap`. The guidance test uses a toy
> model whose logits depend on whether the prefix is the null token, so that greedy decoding
> and guided decoding must pick different codes; the two-stage test checks that codebook 0 is
> never resampled.

**Notice.** Every bug in this section produces *audio* (the codec decodes anything), so none
of them is visible without the judge. "The staircase was not cleaned" shifts the fine
codebooks of the last frames by one and sounds like a click; "the prompt was not
teacher-forced per codebook" replaces the prompt's fine codes with samples and sounds like a
different recording of the same words. Run `eval-slm` after every change to sampling, not
just the unit tests.

---

## Training the language models

```bash
# codes for every clip (all 8 codebooks) + the forced-aligned monologue: about 6 min
python -m nano_everything.audio.train tokenize --run codec_mimi
# speech LM with inner monologue, and the codec-only baseline: about 30 min each, sharing one H200
python -m nano_everything.audio.train train-slm --run slm --steps 20000
python -m nano_everything.audio.train train-slm --run slm_nomono --steps 20000 --no-monologue
# the VALL-E-style prefix TTS (character or BPE prefix); see the next paragraph before you run it
python -m nano_everything.audio.train train-tts --run tts_prefix --steps 20000 --text-mode chars
# judge everything: TTS through the speech LM's forced monologue, and speech continuation
python -m nano_everything.audio.train eval-tts --run slm --codec-run codec_mimi --n 50
python -m nano_everything.audio.train eval-slm --run slm --baseline-run slm_nomono --codec-run codec_mimi --n 50
# the two fixes measured in Appendix B: classifier-free guidance (text dropout at training time,
# --guidance at sampling time) and a two-stage TTS (stage 1 = codebook 0 only; stage 2 = slm_nomono)
python -m nano_everything.audio.train train-tts --run tts_cfg --steps 70000 --eval-every 5000 --text-dropout 0.15
python -m nano_everything.audio.train eval-tts --run tts_cfg --codec-run codec_mimi --n 50 --guidance 3
python -m nano_everything.audio.train train-tts --run tts_s1 --steps 12000 --eval-every 1000 --stage 1 --text-dropout 0.15
python -m nano_everything.audio.train eval-tts --run tts_s1 --stage2-run slm_nomono --codec-run codec_mimi --n 50 --guidance 2
```

All three LMs are the base model's shape (4 layers, d = 512, 16 heads, d_ff = 1344) with the
stream embeddings and heads added (31M parameters, 15M of them in the 9 embedding tables and
9 heads), initialised from the TinyStories checkpoint, AdamW at 3e-4 with cosine decay to
3e-5, weight decay 0.1, 16 clips per batch, bf16. Sequences are whole clips (≤ 10 s → ≤ 520
steps); about 10 steps/s each with three runs sharing one H200. The held-out loss per
codebook is printed at every evaluation: codebook 0 is the most predictable (about 3.5 nats)
and codebooks 4–7 stay within 0.4 nats of uniform (6.93): fine acoustic detail is noise to a
language model, which is the quantizer-dropout ordering showing through. All runs overfit
after about 11k steps (12.6k clips, 25 epochs), so the best-held-out checkpoint (`*_best.pt`)
is the one the play tools load.

**What went wrong first, and what it teaches.** The first TTS run used the plain codec and a
BPE prefix, reached a held-out codebook-0 loss of 3.75 nats and produced fluent babble: 12 s
of speech-like audio for every sentence, never an `EOS`, WER 1.61. A one-line diagnostic
(`modules/11_audio/samples.md`) settled why: evaluating the same checkpoint with the prefix's tokens
*shuffled* changed the loss by 0.02 nats. The model had learned an unconditional speech LM and
ignored the text. Switching to a character prefix did not change that. The cause is the
codec, not the LM: measuring the mutual information between codebook 0 and the character being
spoken (forced-aligned, 800 clips) gives **0.61 bits of 9.8** for the plain codec and **1.53
bits** for the Mimi-style codec whose first codebook was distilled from the recogniser. A
prefix model learns an alignment only if aligning pays; with 0.6 bits per frame spread over
8 noisy codebooks it does not. This is the empirical content of Mimi's semantic codebook
and of CosyVoice's "supervised semantic tokens": **LLM-TTS needs tokens whose first codebook
is about phones**, and a reconstruction-trained codec does not give you that by itself. The
prefix TTS was then retrained on the Mimi-style codec's tokens (with and without a 4× loss
weight on codebook 0) and *still* did not use its prefix after 10k steps (WER 1.39 on 20
sentences). The information is there but a 4-layer model on 24 hours does not find the
alignment in this budget. Three facts point the same way: VALL-E learned it with 60k hours,
CosyVoice with purely semantic tokens and a 0.5B LLM, and Module 6's prefix TTS learned it
in 40k steps because a mel frame is a far richer target than a 10-bit code. **The released
TTS is therefore Moshi's TTS mode of the speech LM** (§7): the inner monologue is forced to
the script. There the alignment is given, not learned, which is exactly why the monologue
works at this scale. The handout keeps the failed configuration because the difference
between the two is the lesson.

**Two fixes, measured.** The two remedies that evidence points to were then tried in a
time-boxed two-hour follow-up, each run alone on one H200. **(A) Classifier-free guidance**
(MusicGen §2.2, the way a delay-pattern LM is made to follow its condition): the
character-prefix TTS on the Mimi-style tokens was retrained with the text replaced by a single
null token 15 % of the time (`--text-dropout 0.15`, 70k steps, 44 min) and sampled with
`logits = u + g·(c − u)` at g = 1, 2, 3 and 5. WER 1.61 / 1.56 / 1.55 / 1.48; no sentence stopped on its own at any scale (12 s of babble each), and the first word was right in 16 / 20 / 23 / 17 of 50: guidance shifts the WER by insertions, not by words recovered. **(B) A two-stage
TTS** (CosyVoice's shape): a stage-1 LM from characters to codebook 0 only (`--stage 1`, same
text dropout), then the codec-only speech LM fills codebooks 1–7 behind the given codebook 0
(`fill_acoustic`, no retraining: through the delay pattern it always sees the semantic token
of the frame it fills). Stage 1 memorises fast (held-out codebook-0 loss 3.06 at 5–6k steps,
4.50 at 20k: one stream, 12.6k clips), so a 12k-step schedule was used (8 min, best at 6k).
WER 1.07 / 0.99 / 0.99 / 0.99 at g = 1 / 2 / 3 / 5, so still not intelligible, but two things the
prefix TTS never did: every sentence stops on its own at about the right length (6.2 s vs
6.5 s real at g = 3), and the first word is right in 24 of 50 sentences at g = 2 (the released
monologue TTS: also 24 of 50). The semantic stage reads the beginning and the length of its
text and loses the alignment after a word or two. Neither variant reached the release bar
(WER ≤ 0.45), so `say` stays the forced monologue. The lesson sharpens rather than changes:
guidance can only amplify a conditional signal that is there, and 1.5 bits of phones per frame
is not enough of one; a semantic-only first stage helps exactly as much as its tokens are
phonetic, which is why CosyVoice's are taken from an ASR encoder, not from a codec.

---

## Try it

The three released checkpoints are what `bash scripts/download_checkpoints.sh audio` puts
under `data/audio/ckpt/`, and where `audio_play` looks by default, so nothing below needs a
path flag (`--codec` / `--ckpt` point at your own runs; `--help` on every subcommand lists all
flags; every command prints what Module 6's recogniser hears in the audio it wrote):

```
data/audio/ckpt/codec.pt   ← Mimi-style codec, 30k steps (10.9M params)
data/audio/ckpt/slm.pt     ← speech LM with inner monologue, best held-out step 14k (31M params)
data/audio/ckpt/tts.pt     ← the same speech LM; `say` drives it in Moshi's forced-monologue TTS mode
```

Outputs land under `data/audio/play/` as a 16 kHz WAV plus a PNG of its log-mel (`--out` to
choose). A GPU is optional; each command takes 5–20 s on one, mostly start-up and the
no-KV-cache sampling loop.

**Codec round trip** of a held-out clip (`--wav` takes any audio file at any rate, or a bare
LJSpeech id; `--n-q` keeps fewer codebooks):

```bash
python -m nano_everything.audio.play codec --wav LJ001-0053
```
```
input   : LJ001-0053  4.58s  73304 samples at 16000 Hz (256 kbps PCM)
tokens  : 8 codebooks x 230 frames at 50 Hz = 1840 tokens -> 4.0 kbps  (64x smaller)
codes   : frame 0 = [821, 14, 877, 198, 409, 428, 672, 405]   codebook perplexity in this clip = [149, 141, 179, 175, 183, 190, 183, 192]
mel dist: 0.822  (mean |delta log-mel|, 80 bins)
asr in  : they must be considered to have ended the age of fine printing in italy
asr out : they must be considered to have ended the age of fine printing in italy
wrote   : .../audio/play/codec_LJ001-0053_nq8.wav  .../audio/play/codec_LJ001-0053_nq8.png
play it : aplay .../codec_LJ001-0053_nq8.wav   (Linux)  |  afplay ...   (macOS)  |  open/download the file otherwise
```

![codec mel](samples/codec_LJ001-0053_nq8.png)

The transcript survives 64× compression untouched. Listen to it, though: the voice is
recognisably the LJSpeech reader but breathy, with a faint underwater quality on
fricatives. That is what "no discriminator" sounds like (§3), and the recogniser does not
mind because the mel loss optimised exactly its input. With `--n-q 2` (1 kbps) on
`LJ001-0027` the judge hears "lower case **lutters** and type very similar was used **to**
during the next fifteen or twenty years not only by **showfer**": three errors in 24 words,
all at consonants.

**Say** a sentence (Moshi's TTS mode, §7: the words are forced onto the speech LM's inner
monologue, the model chooses their timing and produces the audio). `--gif` also writes the
token grid filling in:

```bash
python -m nano_everything.audio.play say --text "The quick brown fox jumps over the lazy dog." --gif
```
```
warning: the model was trained on lower-case letters only; dropped '.' -> 'the quick brown fox jumps over the lazy dog'
text    : the quick brown fox jumps over the lazy dog  (9 BPE tokens in 9 words, forced onto the speech LM's monologue)
timing  : the model placed the words at steps [0, 12, 34, 54, 55, 74, 88, 98, 131]  (20 ms each; text runs 10 frames ahead of audio)
frames  : 161 codec frames x 8 codebooks = 3.22s of audio; all words placed
asr     : the cress at raon bruck ovber the bin jolwl
wrote   : .../audio/play/say_the_quick_brown_fox_seed0.wav  .../audio/play/say_the_quick_brown_fox_seed0.png
gif     : .../audio/play/say_the_quick_brown_fox_seed0.gif
play it : aplay .../say_the_quick_brown_fox_seed0.wav   (Linux)  |  afplay ...   (macOS)  |  open/download the file otherwise
seed    : 0  (sampling with temperature 0.8, top-k 50; change --seed for another reading)
```

![say gif](samples/say_the_quick_brown_fox_seed0.gif)

**Reading, honestly.** The timing is right (nine words in 3.2 s, placed 0.2–0.5 s apart
with "fox jumps" run together exactly where a reader would), the prosody is a declarative
sentence, and the recogniser hears "the … over the …" with the right number of syllables in
between, but the content words are wrong: this is speech *shaped like* the sentence. The
pangram is out of domain (no fox, no lazy dog in a 1900s typography treatise and a prison
report), and `--seed 1` gives "the prit brand fircit over the ide board". A sentence from
the corpus's own register does much better:

```bash
python -m nano_everything.audio.play say --text "they must be considered to have ended the age of fine printing in italy"
```
```
text    : they must be considered to have ended the age of fine printing in italy  (18 BPE tokens in 14 words, forced onto the speech LM's monologue)
timing  : the model placed the words at steps [0, 10, 32, 42, 43, 44, 85, 97, 109, 127, 135, 148, 154, 156, 184, 192, 200, 216]  (20 ms each; text runs 10 frames ahead of audio)
frames  : 246 codec frames x 8 codebooks = 4.92s of audio; all words placed
asr     : they must be considered to have anvience the age freniting in as dall atch
```

The first six words are verbatim and the rest keeps the rhythm (the real clip is 4.58 s;
the model's reading is 4.92 s). On 50 held-out sentences the recogniser's WER on this TTS is
**0.76**, against 0.06 for the codec round trip of the real recordings and 0.21 for Module 6's
mel-and-Griffin-Lim TTS (Appendix B). **The TTS target of this module was not reached**; the
LM section explains what was tried. What the number does say is that half of the content
words come through on in-domain text, from a model that was never trained as a TTS: the
monologue made it one for free.

**Continue** a held-out clip: the first 2 s are the prompt (its text stream is the
recogniser's transcript of those 2 s, forced-aligned), the model produces 3 s more plus the
words it intends to say:

```bash
python -m nano_everything.audio.play continue --wav LJ001-0053
```
```
prompt  : LJ001-0053  first 2.0s -> 100 frames
heard   : they must be considered to have      (the recogniser's transcript of the prompt, which becomes the prompt's text stream)
mono    : expos had hope a part four
asr     : chis about motim had hoe a part f     (the recogniser on the 3.0s the model produced)
wrote   : .../audio/play/continue_LJ001-0053_seed0.wav  .../audio/play/continue_LJ001-0053_seed0.png   (prompt followed by the continuation)
play it : aplay .../continue_LJ001-0053_seed0.wav   (Linux)  |  afplay ...   (macOS)  |  open/download the file otherwise
seed    : 0  (temperature 0.8, top-k 50; text runs 10 frames ahead of audio)
```

![continue mel](samples/continue_LJ001-0053_seed0.png)

```bash
python -m nano_everything.audio.play continue --wav LJ001-0027 --seconds 4
```
```
heard   : especially as regards the lower case     (the recogniser's transcript of the prompt ...)
mono    : numerous type in november five perhaps
asr     : to simlor atiee in nother her five barask     (the recogniser on the 4.0s the model produced)
```

**Reading.** Listen to the continuation: the join at 2 s is seamless (same voice, same
room, no click, because the prompt's fine codebooks are teacher-forced per codebook, §7) and
the continuation *sounds* like the reader going on. The monologue is where the semantics
live: "had hope a part four" is heard back as "had hoe a part f"; "in november five" as "in
nother her five". The model says what it planned to say, imperfectly: on 36 held-out clips
the WER between the monologue and the recogniser's transcript of the audio is 0.69, which
counts the recogniser's own errors on breathy codec audio against the model. The words
themselves are LJSpeech's register (type, prisons, dates), not a continuation of *this*
sentence: a 4-layer model trained on 24 hours has a speech-shaped language model, not a
language model. Compare the codec-only baseline on the same prompts
(`modules/11_audio/samples.md`): same voice, same rhythm, and the recogniser hears "hich he ton
sugges may whe". The inner monologue is the difference between syllables and words.

Knobs: `--seconds`, `--prompt-seconds`, `--temperature` (0 = greedy, which repeats itself),
`--top-k`, `--seed`. `say --max-seconds` caps the length; `continue` with a file shorter than
the prompt length exits with a one-line message.

**More of the same, picked by the judge.** `modules/11_audio/make_showcase.py` runs the codec on
48 held-out clips and the speech LM on 40 held-out prompts (two seeds each), scores every
output with Module 6's recogniser, and keeps what passes: below, four round trips whose
transcript survives 4 kbps unchanged (with the same clip at 0.5 kbps underneath), and the four
continuations with the most real words. The recogniser's slips and the model's non-words are in
red; `modules/11_audio/samples/showcase.md` has the pass rates (28/48 identical at 4 kbps; 1/80
continuations with every word valid) and the worst cases verbatim.

![audio showcase](samples/showcase_gallery.gif)

---

## Appendix A: how this maps to the real systems

One row per component. SAME means the mechanism is the production one with only size/data
shrunk; SIMPLIFIED says what the real system does instead; OMITTED says why it is not here.

| Component | Here | Status | In the real systems |
|---|---|---|---|
| Codec data | LJSpeech, 24 h, one speaker, 16 kHz | SIMPLIFIED | EnCodec: 17k h of speech + music at 24/48 kHz; Mimi: 7M h at 24 kHz (`moshi/models/compression.py`) |
| Codec encoder/decoder | causal conv, residual units (1, 3, 9), strides (2, 4, 5, 8), C = 32, ELU | SAME | SoundStream §3.1 / EnCodec Fig. 2 use exactly this stack (`encodec/modules/seanet.py`); EnCodec adds a 2-layer LSTM, Mimi an 8-layer Transformer, in the bottleneck (OMITTED: small data) |
| Frame rate | 50 Hz | SIMPLIFIED | SoundStream 50 Hz, EnCodec 75 Hz, Mimi 12.5 Hz (strides 4, 5, 6, 8 at 24 kHz) |
| Quantiser | RVQ 8 × 1024, EMA codebooks, k-means init, dead-code reset, quantizer dropout, commitment loss | SAME | SoundStream §3.2; EnCodec `quantization/core_vq.py` (`kmeans_init`, `threshold_ema_dead_code=2`); Mimi `quantization/vq.py` |
| Semantic codebook | split RVQ, cosine distillation from Module 6's CTC encoder (25 Hz) | SIMPLIFIED | Mimi §3.3: `SplitResidualVectorQuantizer`, teacher is WavLM at 12.5 Hz; SpeechTokenizer distils HuBERT into codebook 0 |
| Reconstruction loss | multi-scale log-mel (2^7–2^11, L1 + L2) + 0.1 time L1 + commitment | SAME | EnCodec eq. 2 (`encodec/losses`), scales 2^5–2^11 |
| Adversarial loss | none | OMITTED | EnCodec multi-scale STFT discriminator with hinge + feature-matching losses and a loss balancer; Mimi the same with only adversarial losses. Omitted to keep the codec a single 70-minute run; the cost is breathy reconstructions (Appendix B) |
| Codec evaluation | mel distance, judge WER vs. original, per bitrate | SIMPLIFIED | ViSQOL / MUSHRA listening tests, plus ABX / WER in Moshi §4.1 |
| Codebook interleaving | MusicGen delay pattern | SAME | MusicGen §2.2 (`audiocraft/modules/codebooks_patterns.py`, `DelayedPatternProvider`); VALL-E uses AR + NAR models; Moshi and Qwen2.5-Omni Talker use an RQ/depth Transformer (Appendix C) |
| LM input | text embedding + Σ_k codebook embeddings | SAME | Moshi §3.4.1 (`moshi/models/lm.py`, `LMModel.forward_text`/`forward_audio`), MusicGen `LMModel.emb` |
| LM body | base TinyStories Transformer, 4 × 512, from the released checkpoint | SIMPLIFIED | CosyVoice: Qwen2.5-0.5B; Moshi: Helium 7B pre-trained on text; Qwen2.5-Omni Talker: a 2B Transformer conditioned on the Thinker's hidden states |
| Text tokens | 10k TinyStories BPE on normalised text | SIMPLIFIED | VALL-E: phonemes; CosyVoice/Moshi: the LLM's BPE on raw text |
| TTS layout | `[BOS text EOS]` prefix, then delayed codes, `AUDIO_EOS` on codebook 0 | SAME | VALL-E §4 (phoneme prefix, AR codebook 0 with EOS); CosyVoice (`cosyvoice/llm/llm.py`, text → speech tokens → flow-matching decoder) |
| Speaker conditioning | none (one speaker) | OMITTED | VALL-E: 3 s acoustic prompt; CosyVoice: speaker embedding; needs a multi-speaker corpus |
| Inner monologue | aligned text stream, `PAD` elsewhere, text 10 frames ahead | SAME | Moshi §3.4.4 (`PAD`/`EPAD`, text delayed or advanced by `text_delay`); alignment from Whisper timestamps in Moshi, from CTC forced alignment of Module 6 here |
| Forced alignment | Viterbi over Module 6's CTC posteriors | SAME | `torchaudio.functional.forced_align` (the test oracle); WhisperX; Montreal Forced Aligner |
| Duplex | single stream (the model's own speech) | OMITTED | Moshi §3.4.3: a second audio stream for the user, both modelled at every step; needs dialogue data |
| Sampling | top-k with temperature; classifier-free guidance on the text prefix (`guidance`, null prefix trained with text dropout); no KV cache | SIMPLIFIED | MusicGen: 10–20 % condition dropout, guidance scale 3, top-k 250; Moshi: guidance off, KV-cached streaming at 12.5 Hz on one GPU |
| S2S evaluation | ASR on the continuation: valid-word rate, bigram NLL, monologue agreement; vs. codec-only LM, random codes, real audio | SIMPLIFIED | Moshi §4: sWUGGY/sBLIMP/sTopic on the speech stream, MOS listening tests, WER of the monologue against Whisper |

## Appendix B: what the reference implementation achieved

Filled in from the runs on one H200 (shared between concurrent runs; times are wall clock).
Transcripts, wavs, mels and the GIF are in `modules/11_audio/samples.md`. Judge: Module 6's
recogniser, WER 0.057 on the 504 held-out clips.

| model | configuration | time | result |
|---|---|---|---|
| codec (released) | split RVQ 8 × 1024, distill 1.0, 30k steps | 61 min | held-out WER 0.069 / 0.075 / 0.129 / 0.153 at 8 / 4 / 2 / 1 codebooks (4 / 2 / 1 / 0.5 kbps); mel distance 0.80 at 4 kbps; I(cb0; char) = 1.53 bits |
| codec, plain RVQ | no split, no distillation | 55 min | WER 0.063 / 0.065 / 0.079 / 0.152; mel distance 0.70; I(cb0; char) = 0.61 bits |
| speech LM, monologue (released) | 4 × 512 from the base LM, text lead 10, 20k steps, best at 14k | 23 min | held-out audio loss 4.57 nats (codebook 0: 2.83), text 0.78; continuation (36 clips, 2 s → 3 s): valid-word rate **0.64**, bigram NLL **8.65**, monologue↔audio WER 0.69 |
| speech LM, codec only | same, no text stream | 23 min | audio loss 4.25 (codebook 0: 2.99); continuation: valid-word rate 0.54, bigram NLL 9.13 |
| random codes | uniform tokens through the codec | — | valid-word rate 0.41, bigram NLL 9.62 (the recogniser hallucinates short words on noise, 4.1 "words"/s) |
| real continuation | the actual next 3 s | — | valid-word rate 0.88, bigram NLL 7.98 |
| TTS, forced monologue (released) | the speech LM above, §7 | — | WER **0.76** on 50 held-out sentences (codec round trip 0.06; Module 6: 0.21); every sentence completed, mean 7.5 s vs 6.5 s real |
| TTS, VALL-E prefix, BPE, plain codec | 20k steps, best at 11k | 37 min | WER 1.61, no EOS in 49/50, 12 s of babble each; text shuffled changes loss by 0.02 nats |
| TTS, prefix, characters, plain codec | 20k steps | 37 min | same failure (loss unchanged under text shuffle) |
| TTS, prefix, characters, Mimi codec, ± 4× codebook-0 weight | stopped at 10k steps | 25 min | WER 1.39 on 20 sentences; loss unchanged under text shuffle |
| TTS, prefix + classifier-free guidance | characters, Mimi codec, text dropout 0.15, 70k steps alone on one H200, best at 25k (held-out 4.32 nats) | 44 min | WER 1.61 / 1.56 / 1.55 / 1.48 at g = 1 / 2 / 3 / 5; no EOS at any scale (12 s each); first word right in 16 / 20 / 23 / 17 of 50 |
| TTS, two-stage | stage 1: characters → codebook 0, text dropout 0.15, 12k steps, best at 6k (held-out 3.06 nats); stage 2: the codec-only speech LM above, no retraining | 8 min | WER 1.07 / 0.99 / 0.99 / 0.99 at g = 1 / 2 / 3 / 5; stops by itself in 50/50 sentences, 6.2 s vs 6.5 s real; first word right in 24/50 at g = 2 |

Two numbers to carry away. The codec-only speech LM has the *lower* audio loss (4.25 vs
4.57) and the *worse* speech: the monologue costs capacity on every acoustic codebook and
buys the only thing that matters, codebook 0 (2.83 vs 2.99 nats) and words. And the
`bigram NLL` column orders the four systems exactly as a listener does, while
`valid_word_rate` barely separates random noise from the codec-only model, because the
recogniser turns noise into "a", "the" and "of".

**Not reached.** TTS WER below Module 6's 0.21. The released TTS is intelligible on about
half of its content words for in-domain text and keeps the sentence's rhythm; the prefix
TTS that the handout set out to build did not learn to read its prefix in 20k steps with any
of three token/codec combinations, and the two fixes tried afterwards (classifier-free
guidance, a two-stage TTS whose first stage predicts codebook 0) moved the length and the
first word but not the WER. Appendix C's first two extensions say what is left: a first
stage over *supervised semantic tokens* from the recogniser rather than over a codec
codebook, a far stronger semantic codebook, and more data.

## Appendix C: extensions

- **Two-stage TTS over supervised semantic tokens** (CosyVoice, SpeechTokenizer): Appendix
  B's two-stage attempt used the codec's codebook 0 as the semantic token and learned length
  and onset only. CosyVoice's first stage predicts tokens *k-means-quantised from an ASR
  encoder* (here Module 6's, 25 Hz), which carry phones and little else; build that
  tokenizer, retrain `--stage 1` on it, and put a semantic → codec model (the §6 layout with
  the semantic stream as the "text") behind it. Give stage 1 dropout: a 31M model with one
  stream to predict memorises 12.6k clips in 6k steps.
- **A stronger semantic codebook**: distillation weight 5–10 (a run was started and not
  finished in budget), a WavLM-style teacher, or Mimi's full recipe; measure `I(cb0; char)`
  as in the LM section before training any LM on the tokens, and only then expect
  classifier-free guidance to have something to amplify.
- **A discriminator.** EnCodec's multi-scale STFT discriminator with hinge adversarial and
  feature-matching losses, weighted by the gradient-balancer. Expect cleaner, less breathy
  audio at the same bitrate; expect to spend a day on GAN training dynamics.
- **12.5 Hz with a bottleneck Transformer** (Mimi): add strides (4, 5, 6, 8) at 24 kHz and an
  8-layer causal Transformer before and after the quantiser; the LM sequence shrinks 4×.
- **RQ-Transformer** (Moshi, Qwen2.5-Omni Talker): replace the delay pattern by a 2-layer
  depth Transformer over the K codebooks of one frame; compare the per-codebook losses.
- **Speaker prompting** (VALL-E): train on a multi-speaker corpus (LibriTTS) and prefix 3 s of
  the target speaker's codes; the model in this module already has the layout for it.
- **Full-duplex** (Moshi): a second audio stream for the *user*, both streams at every step,
  trained on dialogue; the inner monologue only on the model's own stream.
- **A KV cache** (Module 1) in `tts_generate` / `slm_continue`: sampling is O(S²) here.

## Appendix D: scoring

| Section | pts |
|---|---|
| §1 codec_convs | 2 |
| §2 rvq | 4 |
| §3 codec_losses | 2 |
| §4 delay_pattern | 2 |
| §5 audio_lm | 3 |
| §6 alignment_streams | 3 |
| §7 sampling | 3 |
| **Total** | **19** |

Full marks: `AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py` is green, and
`train-codec` + `train-tts` + `train-slm` with their `eval-*` commands reproduce numbers in the
range of Appendix B.
