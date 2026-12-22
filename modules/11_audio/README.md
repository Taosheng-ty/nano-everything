# Module 11: Speech In, Speech Out — Neural Codecs and Audio Language Models

*Part of [nano-everything](../../README.md), module 11. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You turn speech into a few hundred integers per second with a neural codec you train yourself
(SoundStream / EnCodec / Mimi), then treat those integers as a language: a Transformer that
speaks from text (VALL-E / CosyVoice), and one that listens to two seconds of speech and keeps
talking while writing down what it is saying (Moshi's inner monologue). Everything is trained
on LJSpeech on one GPU (the released models take about 1.7 GPU-hours; the runs that failed
and are kept in §8 bring the total to 3.5), and everything is judged by Module 6's
recogniser, so every claim in this handout comes with a word error rate. Budget about 17
hours of your own time for the seven coding sections, the written problems and the runs.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 A causal convolutional codec](#1-a-causal-convolutional-codec) ·
[§2 Residual vector quantisation](#2-residual-vector-quantisation) ·
[§3 What the codec is trained to match](#3-what-the-codec-is-trained-to-match) ·
[§4 K tokens per step: the delay pattern](#4-k-tokens-per-step-the-delay-pattern) ·
[§5 One Transformer, many streams](#5-one-transformer-many-streams) ·
[§6 Two tasks, one layout](#6-two-tasks-one-layout) ·
[§7 Sampling through the pattern](#7-sampling-through-the-pattern) ·
[§8 Experiments](#8-experiments) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- build a streaming (causal) convolutional codec whose every layer passes a causality test,
  and compute its receptive field and algorithmic latency from the layer shapes;
- implement residual vector quantisation with EMA codebooks, dead-code reset and quantizer
  dropout, derive the residual identity the exact test checks, and account for the bit rate of
  any codec (SoundStream, EnCodec, Mimi, this one) against PCM;
- train a codec against a phase-blind multi-scale mel loss and explain, with one line of
  trigonometry, why its waveform SNR is negative while a recogniser transcribes it perfectly;
- lay K codebooks into one decoder sequence with MusicGen's delay pattern and compute the
  sequence length per second of speech for flattened, delayed and depth-Transformer layouts;
- build Moshi's multi-stream decoder (text + K audio streams summed at the input) on top of
  the base Transformer and lay out both a TTS prefix task and a time-aligned inner monologue;
- force-align text to speech with CTC Viterbi, and sample through the delay pattern for TTS,
  for speech continuation and for Moshi's forced-monologue TTS mode.

**Budget.** Points are coding + written; hours assume you have done the base module and Module 6.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Causal codec | 2 + 1 | 1 | CPU |
| §2 Residual VQ | 4 + 4 | 3 | CPU |
| §3 Losses and the codec | 2 + 1 | 2 | CPU |
| §4 Delay pattern | 2 + 1 | 1 | CPU |
| §5 Audio LM | 3 + 1 | 2 | CPU |
| §6 Alignment and streams | 3 | 3 | CPU |
| §7 Sampling | 3 | 3 | CPU |
| §8 Experiments | 4 | 2 + waiting | about 1.7 GPU-hours (one H200) for the released models |
| **Total** | **23 + 8 = 31** | ~17 | |

---

## 0. Why a researcher should build this

Every speech-capable LLM of the last two years (GPT-4o voice, Gemini Live, Moshi [3],
Qwen2.5-Omni [8], Kimi-Audio [15], Step-Audio) rests on the same two ideas: a *neural codec*
that makes audio discrete, and a *decoder-only Transformer* that models the codes next to
text. Both are small once you have built them, and both hide decisions that leak straight into
research:

| Idea | Where it shows up |
|---|---|
| Causal conv codec at a fixed frame rate | SoundStream [1], EnCodec [2], Mimi [3], DAC [11]: the "tokenizer" of every audio LM |
| Residual vector quantisation | why audio has *K* tokens per step; where the bit rate comes from; codebook collapse |
| EMA codebooks + dead-code reset | the trick that makes VQ train at all [4, 2] (also in VQ-VAE image tokenizers [16]) |
| Quantizer dropout | one codec, every bit rate; why codebook 0 carries the most [1] |
| Multi-scale mel loss | the perceptual objective; why codecs sound fine while their waveform SNR is negative [2] |
| Semantic distillation | Mimi's first codebook learns *what* was said, not how it sounded [3, 10] |
| Delay pattern | MusicGen's answer to "K tokens per step" without a K× longer sequence [5] |
| Multi-stream decoder | one Transformer, text stream + K audio streams summed at the input [3] |
| LLM-TTS | text prefix → audio tokens [6, 7]; a neural decoder replaces Module 6's Griffin-Lim |
| Inner monologue | predict the words *ahead* of the audio: a free, large semantic gain [3] |
| Recogniser as judge | WER on generated speech; the same "model as metric" idea as Module 6 |

![Figure 1](samples/fig_codec_rvq.png)

*Figure 1. The codec and its residual vector quantiser with every shape at this module's
settings. (a) One second of 16 kHz audio passes four strided blocks (strides 2, 4, 5, 8, so
320× in total) to 50 latent frames of 128 numbers, which the RVQ turns into 8 integers each
(4 kbps); the decoder mirrors the encoder. (b) Quantizer $k$ codes the residual left by
quantizers $< k$; the reconstruction is the sum of the chosen entries and the error after
eight stages is exactly the last residual (§2).*

**The bar.** The codec must reproduce held-out LJSpeech so that the Module 6 recogniser's WER
on the reconstruction is within a few points of its WER on the original (reached: 6.9 % vs
5.7 %). TTS should beat Module 6's Griffin-Lim round trip (WER 20.9 %; **not reached**: 76 %,
and §8 says why). The speech LM's continuation must be intelligible English whose
monologue matches what it actually said (reached in part: 64 % real words, against 54 %
without the monologue and 88 % for real speech). §8 has every number.

**Not built.** The adversarial (discriminator) and feature-matching losses of real codecs,
Mimi's Transformer bottleneck, the RQ/depth Transformer alternative to the delay pattern,
multi-speaker prompting, full-duplex streaming. Appendix A names each and says what the
real system does.

**Recommended path.** §1 → §2 → §3 (the codec), then §4 → §5 → §6 → §7 (the language
models), then §8. §2 and §6 carry the most points; §4 is short but everything after it
depends on getting its index arithmetic right.

---

## 1. Setup

```
nano_everything/audio/skeleton.py    ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/audio/reference.py   ← full solution; peek only after a section passes
nano_everything/audio/train.py       ← prepare / train-codec / eval-codec / tokenize / train-tts / train-slm / eval-tts / eval-slm / eval-lm / mi-cb0
nano_everything/audio/play.py        ← codec / say / continue (Try it)
modules/11_audio/make_figures.py     ← Figures 1–3 of this handout
modules/11_audio/make_skeleton.py    ← regenerates the skeleton from the reference
modules/11_audio/make_showcase.py    ← scored gallery (modules/11_audio/samples/showcase.md)
modules/11_audio/test_audio.py       ← the grader, one -k group per section
modules/11_audio/README.md           ← this handout (handout.pdf is the same text typeset)
modules/11_audio/samples.md          ← what the trained models produce (wavs, mels, a GIF)
```

Select the implementation with an environment variable and run one section at a time:

```bash
AUDIO_IMPL=skeleton  python -m pytest modules/11_audio/test_audio.py -k "causal or encoder_decoder"   # your code
AUDIO_IMPL=reference python -m pytest modules/11_audio/test_audio.py                                  # sanity: all green
```

The tests run on CPU in about twenty seconds. Oracles: hand-built codebooks for the RVQ
arithmetic, `torchaudio` for the multi-scale mel loss and for CTC forced alignment, exact index
arithmetic for the delay pattern and the stream layouts, and a tiny codec fitted on a sine for
the end-to-end round trip.

**Workflow.** Read the section, open the functions it names in `audio/skeleton.py`. Each stub
has a docstring that is the spec (arguments with shapes, return value, pitfalls the tests
catch) and a `# TODO` block listing the steps the reference takes and the grader command.
Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's
takeaway. Written parts of a problem go in a notebook or text file of your own; the answers
are in Appendix D, so check yourself only after writing.

**Notation.** $x \in \mathbb{R}^N$ a waveform of $N$ samples at $f_s = 16{,}000$ Hz; $B$ batch;
$T$ codec frames ($T = N / 320$); $f = 50$ Hz the frame rate; $D = 128$ the latent width;
$K = 8$ codebooks of $V = 1024$ entries each, $C_k \in \mathbb{R}^{V \times D}$ the $k$-th
codebook; $z_t \in \mathbb{R}^D$ the encoder's latent at frame $t$, $r_k$ the residual entering
quantizer $k$, $q_k = C_k[c_k]$ the chosen entry, $\hat z = \sum_k q_k$; $\mathrm{sg}$
the stop-gradient. In the language models $S$ is the number of decoder steps, $s$ a step,
$a_{k,s}$ the audio token of codebook $k$ at step $s$ and $t_s$ the text token; the audio
vocabulary is $V + 2$ (`AUDIO_PAD`, `AUDIO_EOS`), the text vocabulary is the 10k BPE plus
`TEXT_PAD`, `TEXT_BOS`, `TEXT_EOS` and 28 character tokens. Tensors are `(B, N)` for waveforms,
`(B, T, D)` for latents (time first), `(B, K, T)` for codes (codebook first), `(B, S)` for the
text stream and `(B, K, S)` for the audio stream.

**Data.** LJSpeech 1.1 [18] (13,100 clips, 24 h, one speaker, 22.05 kHz), the same copy Module
6 uses under `$NANO_DATA/speech/LJSpeech-1.1`. The codec works at 16 kHz, so the first step
resamples everything once with Module 6's windowed-sinc resampler:

```bash
python -m nano_everything.audio.train prepare          # → data/audio/wav16.pt (2.7 GB of int16)
```

`NANO_DATA` is the data root (`data/` relative to the repo by default); every path below is
relative to it. Every 26th clip by id is held out (504 clips), as in Module 6, so the recogniser
never saw the evaluation clips either. Pick a GPU with `CUDA_VISIBLE_DEVICES` for the runs
in §8; the tests and `play` run on CPU.

**Reused from other modules.** The mel front end and the recogniser come from Module 6
(`modules/06_speech/README.md`; `data/speech/ckpt/asr.pt` is the judge throughout). The text
tokenizer is the 10k TinyStories BPE and the Transformer blocks are the base model's; the
TTS and speech LMs start from the base checkpoint `data/base/ckpt/tinystories.pt`.

**Bit-rate accounting used throughout.** A codec's token stream carries

```math
R = f \cdot K \cdot \log_2 V \ \text{bits/s}
```

(eq. 6 below), against $f_s \cdot 16$ bits/s for 16-bit PCM. At this module's settings that is
$50 \cdot 8 \cdot 10 = 4000$ bps against 256,000 bps, a 64× reduction; the written part of §2
does the same sum for SoundStream, EnCodec and Mimi.

---

## §1 A causal convolutional codec

**Background.** A waveform at 16 kHz is 16,000 numbers per second; an LM wants a few dozen
symbols. SoundStream [1] and EnCodec [2] use a fully convolutional autoencoder: a stack of
residual units and strided convolutions with strides 2, 4, 5 and 8 that divides the rate by
$320$, a quantiser (§2) in the middle, and a mirror-image decoder with transposed
convolutions. At their 24 kHz that stride gives 75 frames per second; at our 16 kHz it gives
**50 frames per second**. Everything is *causal* (left padding only) so the codec can run on
a live stream, which is what Moshi and the Qwen-Omni Talker need. Mimi [3] is the same design
at 24 kHz with strides 4, 5, 6, 8 and a final stride-2 convolution (12.5 Hz) plus a Transformer
in the bottleneck; we keep the SoundStream stack because a 24-hour single-speaker corpus is too
small for a 12.5 Hz codec without a discriminator, and because 50 Hz gives the LM in §5 more,
easier, frames.

A convolution with kernel $k$, dilation $d$ and stride $s$ is causal when its input is padded
on the left by

```math
p = d\,(k - 1) - (s - 1), \qquad N_\text{out} = \frac{N_\text{in}}{s}, \qquad
\text{output } t \text{ depends on inputs } \le t\,s + s - 1 .
\qquad (1)
```

The transposed convolution of the decoder (kernel $2s$, stride $s$) produces $N_\text{in} s + s$
samples, and trimming the trailing $s$ makes output sample $n$ depend on input frames
$\le \lfloor n / s \rfloor$. Stacking causal layers, the receptive field of one output frame
in input samples is

```math
\text{RF} = 1 + \sum_{\text{layers } i} (k_i - 1)\, d_i \prod_{j < i} s_j ,
\qquad (2)
```

the product being the cumulative stride before layer $i$. The algorithmic latency of a causal
codec is one frame (the encoder cannot emit frame $t$ before sample $320 t + 319$ has arrived),
independent of the receptive field.

**Spec.** `CausalConv1d(in, out, kernel, stride, dilation)`: left-pad by eq. 1 so output `t`
depends on inputs `≤ t·stride + stride − 1` (the whole of frame `t`, nothing later) and the
length divides exactly. `CausalConvTranspose1d(in, out,
stride)`: kernel `2·stride`, trim the trailing `kernel − stride` samples. `ResidualUnit(ch,
dilation)`: `x + conv1x1(ELU(conv7_dilated(ELU(x))))`. `Encoder`: `conv7(1→C)`, one
`EncoderBlock` per stride (3 residual units with dilations 1, 3, 9, then a strided conv that
doubles the channels), `ELU`, `conv3(16C→D)`; output `(B, T, D)`. `Decoder` mirrors it. `C = 32`,
`D = 128`.

> **Problem (codec_convs): A causal convolutional codec (2 + 1 points)**
>
> (a) Implement `CausalConv1d.forward`, `CausalConvTranspose1d.forward`, `ResidualUnit.forward`,
> `Encoder.forward` and `Decoder.forward` (2 points). **Deliverable:** code in
> `nano_everything/audio/skeleton.py` passing
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k "causal or encoder_decoder"
> ```
> `test_causal_conv_lengths_and_causality` perturbs the second half of the input and demands
> identical outputs for the first half (exact), checks `out_len = in_len / stride`, and checks
> the transposed conv's causality; `test_encoder_decoder_shapes_and_frame_rate` requires 16,000
> samples → 50 frames and that the whole encoder is causal (to 1e-5).
>
> (b) *Written: receptive field and latency* (1 point). The encoder is `conv7(1→C)`, then for
> each stride $`s \in \{2, 4, 5, 8\}`$ three residual units (a kernel-7 conv with dilation 1, 3,
> 9 respectively, plus a 1×1 conv) and a strided conv with kernel $2s$, then `conv3(16C→D)`.
> Using eq. 2, how many input samples (and milliseconds at 16 kHz) can one latent frame depend
> on? What is the algorithmic latency of this codec, of SoundStream/EnCodec (stride 320 at
> 24 kHz) and of Mimi (stride 1920 at 24 kHz)? **Deliverable:** the layer-by-layer sum and the
> three latencies, each in milliseconds.

**Notice.** The padding arithmetic is the whole content of "causal". Get it off by one and the
encoder sees one future sample per layer, which is invisible in every metric and fatal for
streaming: the decoder's first sample depends on audio the encoder has not received yet.
The causality test is cheap and should exist for every component of a streaming system; the
Module 1 engine has the same test from the other side (KV-cache equivalence). Then notice the
two numbers of part (b): a frame *sees* a third of a second of the past but is *available*
20 ms after its last sample. Receptive field is quality; latency is the product. Mimi pays 80
ms of latency for a 4× shorter token sequence, and Moshi's 160 ms end-to-end budget is
mostly that frame.

---

## §2 Residual vector quantisation

**Background.** A single codebook of 1024 vectors gives 10 bits per frame, 500 bps: too coarse.
Making the codebook larger is exponential in cost. RVQ (SoundStream §III-C [1]) makes it
*additive*: quantizer 0 codes the latent, quantizer 1 codes the residual left by quantizer 0,
and so on; the reconstruction is the sum of the chosen entries,

```math
r_0 = z_t, \qquad c_k = \arg\min_{c} \lVert r_k - C_k[c] \rVert^2, \qquad q_k = C_k[c_k], \qquad
r_{k+1} = r_k - q_k, \qquad \hat z_t = \sum_{k=0}^{K-1} q_k = z_t - r_K .
\qquad (3)
```

The last equality is the *residual identity*: the quantisation error after $K$ stages is
exactly the last residual, and each stage can only shrink it when its codebook contains the
zero vector (part (c) asks you to show both). $K = 8$ codebooks of 1024 give 80 bits per frame
= **4 kbps** at 50 Hz, and the LM pays for eight 1024-way softmaxes per step rather than one
$2^{80}$-way one.

Codebooks are not trained by gradient. Each entry is an exponential moving average of the
latents assigned to it (van den Oord et al. [4], Appendix A.1; EnCodec and Mimi do the same
with decay 0.99): with $n_i$ the count and $m_i$ the sum of the latents assigned to entry $i$
in this batch,

```math
N_i \leftarrow \gamma N_i + (1 - \gamma)\, n_i, \qquad
M_i \leftarrow \gamma M_i + (1 - \gamma)\, m_i, \qquad
C[i] = \frac{M_i}{\tilde N_i}, \quad
\tilde N_i = \frac{N_i + \epsilon}{\sum_j N_j + V \epsilon} \sum_j N_j .
\qquad (4)
```

The encoder is trained through the straight-through estimator [12] (the decoder sees the
quantised vector, the encoder gets the identity gradient) plus a *commitment loss* that pulls
each residual toward the entry it chose (EnCodec's per-layer form, eq. 3 of [2]; the mean is
over the $B T D$ elements, as `F.mse_loss` takes it):

```math
\hat z^{\text{st}} = z + \mathrm{sg}\!\big(\hat z - z\big), \qquad
\mathcal{L}_w = \frac{1}{K} \sum_{k=0}^{K-1} \mathrm{mean}\big( r_k - \mathrm{sg}(q_k) \big)^2 ,
\qquad (5)
```

Two tricks keep this alive. **Dead-code reset** (EnCodec): any entry whose running cluster size
$N_i$ falls below a threshold is replaced by a random latent from the current batch, so no
entry can stay unused. **Quantizer dropout** (SoundStream): train each batch with a random
number of codebooks $`n_q \in \{1, \dots, K\}`$, so the first codebooks learn to carry the most
and one model serves every bit rate,

```math
R(n_q) = f \cdot n_q \cdot \log_2 V \quad \text{bits/s} .
\qquad (6)
```

Mimi adds one more idea: the first codebook should be *semantic*. Its **split RVQ** quantises
the latent twice in parallel, with a one-level semantic quantizer and a $K - 1$-level acoustic
RVQ, and sums the two outputs, so the acoustic path does not have to encode "what the
semantic quantizer left out". The semantic codebook gets its meaning from a distillation
loss (§3).

**Spec.** `VectorQuantizer(size, dim, decay, threshold)`: `quantize` (nearest entry in squared
Euclidean distance), `dequantize`, `ema_update` (eq. 4 then the dead-code reset exactly as in
the docstring), `forward` (k-means initialisation on the first training batch, then quantise +
update). `ResidualVQ(n_q, …)`: `forward(z, n_q) → (q, codes (B, n_q, T), commit)` with eq. 5;
`encode`, `decode`. `SplitResidualVQ` with the same interface. `codebook_usage(codes, size) →
(fraction used, perplexity)`; `bitrate_bps(n_q, codebook_size, frame_rate)` (eq. 6).

> **Problem (rvq): Residual vector quantisation (4 + 4 points)**
>
> (a) Implement `VectorQuantizer.quantize`, `.ema_update`, `.forward`, `ResidualVQ.forward`,
> `.encode`, `.decode`, `SplitResidualVQ.forward`, `codebook_usage` and `bitrate_bps`
> (4 points). **Deliverable:** code passing
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k "rvq or vq_ema or codebook_usage or split_rvq"
> ```
> `test_rvq_residual_arithmetic` plants two codebooks by hand and checks the codes, the sum,
> the non-increasing residual, the per-layer commitment value and the straight-through
> gradient (all exact). `test_vq_ema_update_and_dead_code_reset` checks the exact cluster sizes
> after one update and that the dead entry was replaced by a batch vector.
>
> (b) *Written: bit-rate accounting* (2 points). Fill in a table with one row per codec:
> SoundStream (24 kHz, stride 320, 8 codebooks of 1024), EnCodec at its lowest and highest
> 24 kHz settings (stride 320, 2 and 32 codebooks of 1024), Mimi (24 kHz, 12.5 Hz, 8 codebooks
> of 2048), MusicGen's codec (32 kHz, 50 Hz, 4 codebooks of 2048), and this module (16 kHz,
> 50 Hz, 8 codebooks of 1024, and with one codebook). For each give the frame rate, the bits per
> frame, the bit rate in kbps, the 16-bit PCM rate at that sample rate and the compression
> ratio, rounded to two significant figures. **Deliverable:** the table.
>
> (c) *Written: the residual identity and the two gradients* (2 points). From eq. 3, (i) show
> that $z - \sum_{k< K} q_k = r_K$, and that $\lVert r_{k+1} \rVert \le \lVert r_k \rVert$
> whenever $C_k$ contains the zero vector; (ii) from eq. 5, compute $\partial \hat z^{\text{st}}
> / \partial z$ and the gradient of $\mathcal{L}_w$ with respect to $z$ (write $\mathcal{L}_w$
> as a mean over the $n = B T D$ elements, as `F.mse_loss` does), expressing the latter in
> terms of the residuals. **Deliverable:** a derivation of at most ten lines; say in one
> sentence which test asserts each of the two gradients.

**Notice.** Watch `codebook_usage` during training (the training log prints it every 100
steps). A healthy 1024-entry codebook sits at 95–100 % used with perplexity 700–900; the
reference run is there at its first held-out evaluation (step 2000: 97–100 % used, perplexity
760–910) *because* of the reset. Without it, every entry that k-means on one batch placed
where no later latent falls is never assigned again and never moves. The same pathology, under the name "codebook collapse", is why
image tokenizers (VQGAN [16], MaskGIT) went to the same EMA + reset recipe, and why several
recent tokenizers (FSQ [13], LFQ) removed the learned codebook altogether. Also notice what
quantizer dropout buys: `eval-codec` evaluates the one trained model at 1, 2 and 4 kbps, and
part (b)'s table is why Mimi can afford 2048-entry codebooks: at 12.5 Hz, eleven bits per
code is still only 1.1 kbps.

---

## §3 What the codec is trained to match

**Background.** The reconstruction target is not the waveform. Two waveforms with identical
spectrograms but different phase sound the same and have an SNR near zero against each
other, so an L1 loss on samples teaches the decoder to hedge toward silence. EnCodec's
objective [2] is a **multi-scale log-mel loss**: with $L_s(x)$ the log-mel spectrogram at
window $2^s$ (hop $2^s / 4$, $\min(64, 2^s / 4)$ bins), $\Delta_s = L_s(x) - L_s(\hat x)$,

```math
\mathcal{L}_f = \frac{1}{|\mathcal{S}|} \sum_{s \in \mathcal{S}}
\Big( \mathrm{mean} \lvert \Delta_s \rvert + \sqrt{\mathrm{mean} \Delta_s^2} \Big),
\qquad \mathcal{S} = \{7, \dots, 11\} ,
\qquad (7)
```

an L1 and an L2 term at each of five scales (8 to 128 ms at 16 kHz; EnCodec uses $2^5$ to
$2^{11}$ at 24 kHz): short windows see onsets and long windows see pitch. The codec's total
loss adds a small time-domain L1 and the commitment loss,

```math
\mathcal{L} = \lambda_t \, \lVert x - \hat x \rVert_1 + \lambda_f \, \mathcal{L}_f + \lambda_w \, \mathcal{L}_w,
\qquad (\lambda_t, \lambda_f, \lambda_w) = (0.1, 1, 1) .
\qquad (8)
```

Real codecs add a multi-scale STFT *discriminator* with an adversarial and a feature-matching
loss; that is what makes EnCodec sound clean rather than slightly breathy. **This module omits
the discriminator** (it roughly doubles training cost and adds a GAN to debug); the consequence
is audible breathiness in the reconstructions and is measured honestly in §8. The mel loss
optimises exactly what the recogniser listens to, which is why intelligibility survives.

Mimi's **semantic distillation** [3, 10]: the semantic codebook's output is projected and asked
to match a frozen speech encoder's features (WavLM [14] in Mimi) by cosine distance,
time-averaged to the teacher's frame rate. With $r = T / T'$ codec frames per teacher frame,

```math
\mathcal{L}_d = \frac{1}{T'} \sum_{u=1}^{T'} \Big( 1 - \cos\big( P\, \bar q_u,\ e_u \big) \Big),
\qquad \bar q_u = \frac{1}{r} \sum_{i=0}^{r-1} q^{\text{sem}}_{r u + i} .
\qquad (9)
```

Our teacher is Module 6's CTC encoder (25 Hz, 384-d, so $r = 2$): a supervised model that knows
the phonetic content of a frame and nothing about its timbre.

**Spec.** `multi_scale_mel_loss(x, y)` is eq. 7 with `log_mel_spectrogram` from Module 6
(`n_fft = 2^s`, `hop = n_fft / 4`, `n_mels = min(64, n_fft / 4)`). `codec_loss(wav, wav_hat,
commit, λ_t, λ_f, λ_w)` is eq. 8 (given). `distill_loss(q_semantic, proj, target)` is eq. 9.
`Codec.forward(wav, n_q) → (wav_hat, codes, commit)`, `encode`, `decode` (right-pad to a whole
number of frames). `snr_db` (given).

> **Problem (codec_losses): Losses and the codec round trip (2 + 1 points)**
>
> (a) Implement `multi_scale_mel_loss`, `distill_loss`, `Codec.forward`, `Codec.encode` and
> `Codec.decode` (2 points). **Deliverable:** code passing
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k "mel_loss or distill or sine"
> ```
> `test_multi_scale_mel_loss_matches_torchaudio_and_is_zero_on_identity` compares against
> `torchaudio.transforms.MelSpectrogram` at two scales to 1e-3. `test_distill_loss_pools_time_and_is_cosine_distance`
> checks the pooling and the cosine form. `test_codec_roundtrip_on_a_sine_after_a_short_fit`
> fits a 4-channel codec for 300 steps on one tone and requires SNR > 10 dB, a halved loss, and
> a non-zero gradient at the encoder from the reconstruction loss alone (the straight-through
> estimator).
>
> (b) *Written: why the SNR is negative* (1 point). Let $x(t) = \sin \omega t$ and
> $\hat x(t) = \sin(\omega t + \varphi)$ over whole periods. Show that
> $\text{SNR} = 10 \log_{10} \big( \lVert x \rVert^2 / \lVert x - \hat x \rVert^2 \big) =
> -10 \log_{10} \big( 2 (1 - \cos \varphi) \big)$, evaluate it at $\varphi = \pi / 2$ and
> $\varphi = \pi$, state for which $|\varphi|$ the SNR is positive, and say what eq. 7 is for
> these two signals. The released codec measures $-2.4$ dB at 4 kbps (§8): to what single
> phase error does that correspond? **Deliverable:** a derivation of at most six lines and the
> three numbers.

**Notice.** The sine test trains with the time-domain weight at 1.0, not 0.1, *because* the
mel loss is phase-blind: with EnCodec's weights $(0.1, 1)$ the same 300-step fit ends at an SNR
of −1.7 dB on the same sine, and the full LJSpeech codec sits at −2.4 dB (§8).
Negative SNR with intelligible audio is the normal state of a codec trained without a
waveform-matching term, not a bug; part (b) says a phase error of 60° is already enough to
make it negative, and nothing in eq. 7 cares about phase. If you ever see a codec paper
report SNR, it is either a waveform-domain model or a bug.

---

## §4 K tokens per step: the delay pattern

**Background.** A frame is now 8 integers. Flattening them makes the LM's sequence 8× longer
(400 steps per second). VALL-E [6] trains two models instead: an autoregressive one for
codebook 0 and a non-autoregressive one for codebooks 1–7. Moshi [3] uses an
*RQ-Transformer*: a small *depth* Transformer runs over the K codebooks of one frame,
conditioned on the big *temporal* Transformer's state. MusicGen [5] found a simpler third
option that we use: the **delay pattern**. Shift codebook $k$ right by $k$ steps,

```math
D[k, s] = \begin{cases} C[k, s - k] & 0 \le s - k < T \\
\texttt{PAD} & \text{otherwise} \end{cases},
\qquad s = 0, \dots, T + K - 2 ,
\qquad (10)
```

so the decoder sequence has $T + K - 1$ steps instead of $K T$. At step $s$ the model emits
codebook 0 of frame $s$, codebook 1 of frame $s - 1$, …, codebook 7 of frame $s - 7$, all from
one hidden state. The coarse code of a frame is known (and fed back in) one step before its
finer codes are drawn, which is most of what the depth Transformer buys, at a cost of $K - 1$
extra steps per utterance instead of $K\times$.

![Figure 2](samples/fig_delay_pattern.png)

*Figure 2. The delay pattern for $K = 4$ codebooks and $T = 6$ frames. (a) The codes as the
codec produces them. (b) After `delay_pattern`, column $s$ holds codebook $k$ of frame $s - k$;
the red column is one decoder step, emitting frames 3, 2, 1, 0 on the four codebooks; the grey
cells are `AUDIO_PAD`. (c) Flattening instead gives $K T$ steps.*

**Spec.** `delay_pattern(codes (B, K, T), pad) → (B, K, T+K−1)` is eq. 10 and `undelay_pattern`
its inverse; `AUDIO_PAD` fills the holes.

> **Problem (delay_pattern): The delay pattern (2 + 1 points)**
>
> (a) Implement `delay_pattern` and `undelay_pattern` (2 points). **Deliverable:** code passing
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k delay_pattern
> ```
> `test_delay_pattern_layout_and_inverse` spells out every cell of the delayed grid for
> $K = 3$, $T = 4$ (exact) and requires the round trip to be the identity.
>
> (b) *Written: sequence length per second of speech* (1 point). For a 10-second utterance
> give the number of decoder steps under (i) flattening, (ii) the delay pattern and (iii) an
> RQ-Transformer (temporal steps plus depth steps per temporal step), at this module's
> settings ($f = 50$ Hz, $K = 8$) and at Mimi's ($f = 12.5$ Hz, $K = 8$). Then, with the LM's
> RoPE table of 1024 positions and the speech-LM layout of §6 (one BOS step, a text lead of 10
> steps, then the delayed audio), what is the longest clip in seconds the model can be trained
> on, and what would it be if the codes were flattened? **Deliverable:** a table with the six
> step counts and the two durations.

**Notice.** The pattern is a statement about *conditional independence*: within one step,
the $K$ emitted codes are sampled independently given the hidden state. The delay makes that
cheap to get away with, because the code most correlated with codebook $k$ of frame $t$
(codebook $k - 1$ of the same frame) is already in the input. The RQ-Transformer removes the
independence assumption and is what you want when the codebooks are strongly coupled, as at
Mimi's 12.5 Hz (Moshi still delays the acoustic codebooks by one or two steps behind the
semantic one, for the same reason); the delay pattern is what you want when the sequence is
short enough that $K - 1$ extra steps are free. Both are a few lines once the streams exist,
and part (b) says what the sequence length buys: attention cost is quadratic in $S$, so the
delay pattern makes a 10-second clip about sixty times cheaper to attend over than flattening.

---

## §5 One Transformer, many streams

**Background.** Moshi's layout (Défossez et al. [3], §3.4) is the one every speech LLM
converged on: the decoder's input at step $s$ is the **sum** of a text embedding and $K$ audio
embeddings (one table per codebook), and its output is a text head plus $K$ audio heads,

```math
x_s = E_\text{text}[t_s] + \sum_{k=0}^{K-1} E_k[a_{k,s}], \qquad
p(t_{s+1}, a_{\cdot, s+1} \mid x_{\le s}) = p(t_{s+1} \mid h_s) \prod_{k=0}^{K-1} p(a_{k, s+1} \mid h_s) ,
\qquad (11)
```

with $h_s$ the final hidden state. Nothing else about the Transformer changes: the blocks are
the base model's `TransformerBlock`, and the TTS and speech LMs start from the TinyStories
checkpoint (CosyVoice 2 [19] starts from the Qwen2.5-0.5B text LLM for the same reason: the text
stream arrives already understood). The loss is next-step cross-entropy on each stream, averaged over the
positions a mask selects, and over the $K$ codebooks for audio,

```math
\mathcal{L}_\text{text} = \frac{\sum_s m^\text{t}_s\, \ell(t_{s+1} \mid h_s)}{\sum_s m^\text{t}_s}, \qquad
\mathcal{L}_\text{audio} = \frac{\sum_s \sum_k m^\text{a}_s\, w_k\, \ell(a_{k, s+1} \mid h_s)}{\sum_s \sum_k m^\text{a}_s\, w_k} ,
\qquad (12)
```

where $\ell$ is the cross-entropy and $w_k$ optional per-codebook weights with mean 1 (MusicGen
uses $w_k = 1$). The two models of this module are the *same class*; they differ only in what
the streams hold (§6).

**Spec.** `AudioLM(cfg)`: `text_emb`, `audio_emb[k]`, the base blocks with RoPE, `ln_final`,
`text_head`, `audio_head (d → K·V_audio)`; `embed(text, audio)` is the sum of eq. 11; `forward →
(text_logits (B, S, V_text), audio_logits (B, K, S, V_audio))`; `load_base_lm(state_dict)` copies
the blocks, the final norm, the 10k token-embedding rows and the LM head (given).
`stream_loss(text_logits, audio_logits, text, audio, text_mask, audio_mask) → (text_loss,
audio_loss)` is eq. 12 with masks over the $S - 1$ *target* positions.

> **Problem (audio_lm): One Transformer, many streams (3 + 1 points)**
>
> (a) Implement `AudioLM.embed`, `AudioLM.forward` and `stream_loss` (3 points).
> **Deliverable:** code passing
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k "audio_lm or load_base or stream_loss"
> ```
> `test_audio_lm_embedding_is_sum_and_outputs_have_the_right_shapes` checks the sum, the
> shapes and causality (steps before a perturbation unchanged to 1e-5);
> `test_stream_loss_masks_and_averages` compares against a hand-written sum over masked
> positions, including a row whose text mask is empty.
>
> (b) *Written: where the parameters are* (1 point). The released LMs have $d = 512$, 4
> blocks (attention $4 d^2$, SwiGLU $3 \cdot d \cdot 1344$, two RMSNorms of $d$), a final RMSNorm,
> a text table and an untied text head of $10{,}031 \times d$ each, 8 audio tables of
> $1026 \times d$, and one audio head of $d \times 8 \cdot 1026$. Count the parameters in the
> blocks, in the tables and heads, and in total, and give the fraction that sits in the tables
> and heads; compare with the base TinyStories model (same blocks, a $10{,}000 \times d$ table
> and head). **Deliverable:** the four counts and the fraction, to three significant figures.

**Notice.** Summing the embeddings rather than concatenating or interleaving is what keeps
the sequence length equal to the number of frames and lets the text stream live *inside* the
audio timeline. It is also why the text stream needs explicit `PAD` tokens meaning "no new
word here": the model must predict silence on the text stream as a token, which is where
Moshi's word timing comes from (its `PAD`/`EPAD` tokens). Compare the VLM of Module 2
(`modules/02_vlm/README.md`), where image and text tokens are *interleaved* instead: the right
layout depends on whether the modalities share a clock. Part (b) has a second lesson: at
this scale three fifths of the model is lookup tables, because nine vocabularies of a few
thousand entries each cost as much as the four blocks; Moshi's 7B Helium has the same nine
tables (and eight more for the user's audio stream) at $d = 4096$, and they are a rounding error.

---

## §6 Two tasks, one layout

**Background.** *TTS* (VALL-E, CosyVoice): the text occupies a prefix on the text stream (audio
stream at `PAD`), then the delayed audio codes follow (text stream at `PAD`) and codebook 0
ends with `AUDIO_EOS`. Loss on the audio stream only.

*Speech LM with inner monologue* (Moshi §3.4.4): there is no prefix. The text stream is
**time-aligned** with the audio: each word's BPE tokens sit at the frame where the word starts,
and `PAD` elsewhere; and the text runs `text_lead` frames **ahead** of the audio (we use 10
frames = 200 ms; Moshi puts text first inside each step via its depth Transformer, and uses
a 2-second offset for its streaming TTS and ASR variants). Delayed column $s$ of the audio
therefore sits at decoder step

```math
\sigma(s) = 1 + \texttt{text\textunderscore lead} + s, \qquad S = 1 + \max\big(T,\ \texttt{text\textunderscore lead} + T + K - 1\big),
\qquad (13)
```

the leading step being `BOS`. Loss on both streams. The model thereby decides *what word comes
next* before it produces the sound of it, and Moshi showed this alone is worth a large gain in
the semantic quality of generated speech. We test that claim with a codec-only baseline: the
same model with the text stream removed.

![Figure 3](samples/fig_stream_layouts.png)

*Figure 3. The two stream layouts for $K = 2$ codebooks and $T = 3$ frames. (a) The TTS prefix
of `build_tts_sequence`: text, then the delayed audio, then an `EOS` column; the audio mask
starts at the step that predicts the first audio column. (b) The speech LM of
`build_slm_sequence` with `text_lead = 2`: a word's tokens sit at its start frame and the
audio of the same frame arrives two steps later; both masks are on (the codec-only baseline
blanks the text stream and its mask).*

Word timings for the monologue come from the recogniser: **CTC forced alignment**, the
Viterbi version of Module 6's forward algorithm over the known transcript [17], gives the frame
at which each character is emitted; the first letter of each word is its start. Over the
extended label sequence $l' = (\varnothing, l_1, \varnothing, l_2, \dots, l_S, \varnothing)$,

```math
\alpha_t(s) = \log p_t(l'_s) + \max\big( \alpha_{t-1}(s),\ \alpha_{t-1}(s-1),\ [\,l'_s \ne \varnothing,\ l'_s \ne l'_{s-2}\,]\ \alpha_{t-1}(s-2) \big),
\qquad (14)
```

with back-pointers, ending in state $2S$ or $2S - 1$; the forward algorithm has
$\mathrm{logsumexp}$ where eq. 14 has $\max$.

**Spec.** `ctc_forced_align(log_probs (T, C), targets (S,)) → path (T,)` is eq. 14 and must match
`torchaudio.functional.forced_align`; `word_start_frames(path, space_id)`;
`monologue_stream(word_tokens, word_starts, n_frames)`; `build_tts_sequence(text_ids, codes)`
and `build_slm_sequence(text_stream, codes, text_lead, monologue)` (eq. 13) returning `text`,
`audio` and the two loss masks exactly as in the docstrings and Figure 3; `collate_streams`
(given).

> **Problem (alignment_streams): Forced alignment and the two layouts (3 points)**
>
> Implement `ctc_forced_align`, `word_start_frames`, `monologue_stream`, `build_tts_sequence`
> and `build_slm_sequence` (3 points). **Deliverable:** code passing
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k "forced_align or word_start or build_tts or build_slm"
> ```
> `test_ctc_forced_align_matches_torchaudio` requires the exact path of torchaudio's
> implementation on three random posteriors (including a repeated label, which exercises the
> skip rule). The layout tests spell out the exact token at every position of a 2-codebook,
> 3-frame example for both tasks, including where the loss masks switch on, and require the
> codec-only baseline to produce the same audio tensor as the monologue version.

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
pattern still owes $K - 1$ columns in which codebooks $\ge j$ carry real frames; those are drawn
with codebook 0 forced to `PAD`, the staircase is cleaned and the result is undelayed. For
continuation, every token whose frame is still inside the prompt (codebook $k$ of column $c$
is frame $c - k$) is teacher-forced from the prompt and the rest are sampled, while the text
stream is sampled from the first step after the prompt's known text.

For a prefix model trained with the text replaced by a null token part of the time,
classifier-free guidance [9] (MusicGen §3.1 uses it with condition dropout 0.2 and scale 3)
sharpens the dependence on the text at sampling time:

```math
\ell_\text{guided} = \ell_u + g\,(\ell_c - \ell_u) ,
\qquad (15)
```

where $\ell_c$ are the audio logits given the text prefix, $\ell_u$ those given the null
prefix over the same audio so far, and $g = 1$ is plain sampling.

There is a third sampler, and it is the one the released TTS uses. Moshi's paper points out
that a model trained with the inner monologue is already a TTS: **force the content of the
text stream to a script and let the model choose the timing**. At each step the model samples
a text token; if it is not `PAD`, it is replaced by the next token of the script (if the model
has been silent for `max_gap` steps the next token is forced anyway); when the script runs out
the text stream is forced to `PAD` and generation stops `tail_frames` later.

**Spec.** `sample_logits(logits, temperature, top_k)` (given); `finish_delay(audio, n_q)`;
`tts_generate(model, text_ids, max_frames, …, guidance) → (codes (1, K, T), stopped)` (the VALL-E
prefix sampler; `guidance > 1` runs the null prefix `[BOS, TEXT_NULL, EOS]` over the same audio
in parallel and samples from eq. 15); `fill_acoustic(model, cb0, text_lead, …) → codes (1, K, T)`
(stage 2 of a two-stage TTS: codebook 0 is forced to the given tokens, codebooks 1…K−1 are
sampled from a codec-only speech LM, which can do this without retraining because codebook
$k$ is delayed by $k$ columns and so sees the semantic token of the frame it fills);
`slm_continue(model, text_stream, codes, n_frames, text_lead, monologue, …) → (text_stream,
codes)`; `tts_forced_monologue(model, word_tokens, text_lead, max_frames, …) → (text_stream,
codes)`. No KV cache (the full prefix is recomputed each step; Module 1 has the cache).

> **Problem (sampling): Sampling through the pattern (3 points)**
>
> Implement `finish_delay`, `tts_generate`, `fill_acoustic`, `slm_continue` and
> `tts_forced_monologue` (3 points). **Deliverable:** code passing
> ```bash
> AUDIO_IMPL=skeleton python -m pytest modules/11_audio/test_audio.py -k "sample_logits or tts_generate or finish_delay or forced_monologue or fill_acoustic"
> ```
> The continuation test checks the prompt codes come back untouched, that no special token
> leaks into the output and that the codec-only mode writes no text. The forced-monologue test
> checks that exactly the script's tokens appear on the text stream, in order, and that the
> model is never allowed to stay silent longer than `max_gap`. The guidance test uses a toy
> model whose logits depend on whether the prefix is the null token, so that greedy decoding
> and guided decoding must pick different codes and $g = 1$ must reproduce plain decoding
> exactly; the two-stage test checks that codebook 0 is never resampled.

**Notice.** Every bug in this section produces *audio* (the codec decodes anything), so none
of them is visible without the judge. "The staircase was not cleaned" shifts the fine
codebooks of the last frames by one and sounds like a click; "the prompt was not
teacher-forced per codebook" replaces the prompt's fine codes with samples and sounds like a
different recording of the same words. Run `eval-slm` after every change to sampling, not
just the unit tests.

---

## §8 Experiments

**The codec.**

```bash
# about 70 min on one H200 (two runs can share a GPU); writes data/audio/runs/codec/{codec.pt,log.jsonl}
python -m nano_everything.audio.train train-codec --run codec --steps 30000
# Mimi variant: split RVQ with the semantic codebook distilled from the Module 6 recogniser
python -m nano_everything.audio.train train-codec --run codec_mimi --steps 30000 --split 1 --distill 1.0
# held-out mel distance and WER at 1, 2 and 4 kbps
python -m nano_everything.audio.train eval-codec --run codec
```

Reference configuration: C = 32 (channels 32 → 512), D = 128, K = 8 × 1024, 9.8M parameters
(10.9M counting the codebooks), batches of 32 two-second crops, AdamW (β = 0.5, 0.9) at 3e-4
with cosine decay, bf16 autocast, quantizer dropout with probability 0.5, dead-code threshold
1.0, encoder and decoder compiled with `torch.compile` (1.5× faster steps; the eager conv
stack is launch-bound at 16 kHz, and the EMA update must avoid host syncs). The two runs above
took 54.6 and 60.6 min sharing one H200 (about 8–9 steps/s each). The mel loss falls fast for
5k steps and slowly afterwards (held-out mel distance 1.55 → 0.98 → 0.71 at 2k / 6k / 30k
steps for the plain run); codebook usage is at 97–100 % from the first held-out evaluation at
step 2000 and ends at 99–100 % with perplexity 810–960 of 1024. **The released codec is the Mimi variant** even though the plain one reconstructs
slightly better (judge WER 6.9 % vs 6.3 % at 4 kbps): the LM paragraphs below explain why the
semantic codebook matters more than 0.6 WER points.

**The language models.**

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
# the two fixes measured below: classifier-free guidance (text dropout at training time,
# --guidance at sampling time) and a two-stage TTS (stage 1 = codebook 0 only; stage 2 = slm_nomono)
python -m nano_everything.audio.train train-tts --run tts_cfg --steps 70000 --eval-every 5000 --text-dropout 0.15
python -m nano_everything.audio.train eval-tts --run tts_cfg --codec-run codec_mimi --n 50 --guidance 3
python -m nano_everything.audio.train train-tts --run tts_s1 --steps 12000 --eval-every 1000 --stage 1 --text-dropout 0.15
python -m nano_everything.audio.train eval-tts --run tts_s1 --stage2-run slm_nomono --codec-run codec_mimi --n 50 --guidance 2
# the two diagnostics quoted below: I(codebook 0; character) of a codec, and the held-out loss of
# an LM with its text condition shuffled (prefix tokens for a TTS, monologue words for a speech LM)
python -m nano_everything.audio.train mi-cb0 --run codec_mimi --n 800
python -m nano_everything.audio.train eval-lm --run tts_prefix --shuffle-text
# (a tts_prefix trained on the released codec's tokens reproduces the "characters, Mimi codec" row
#  of the table below, not the plain-codec rows, which used tokens from the plain run)
```

All three LMs are the base model's shape (4 layers, d = 512, 16 heads, d_ff = 1344) with the
stream embeddings and heads added (31.1M parameters, 18.7M of them in the 9 embedding tables
and the two heads; §5's written part counts them), initialised from the TinyStories
checkpoint, AdamW at 3e-4 with cosine decay to 3e-5, weight decay 0.1, 16 clips per batch,
bf16. Sequences are whole clips (≤ 10 s → ≤ 520 steps); about 10 steps/s each with three runs
sharing one H200. The held-out loss per codebook is printed at every evaluation. On the
released codec's tokens the semantic codebook 0 costs 2.83 nats and codebooks 4–7 cost 5.6–5.9
(uniform over 1024 codes would be 6.93); the cheapest stream is codebook 1 at 1.40 nats, because
in a split RVQ codebooks 0 and 1 quantise the *same* latent and the delay pattern puts
codebook 0 of a frame into the input one step before codebook 1 of that frame is drawn. On
the plain codec's tokens codebook 0 costs 3.5 nats and codebooks 4–7 sit within 0.55 nats of
uniform: fine acoustic detail is noise to a language model, which is the quantizer-dropout
ordering showing through. Every 20k-step run overfits between 7k and 15k steps (20k steps is 25 epochs
of the 12.6k training clips), so the best-held-out checkpoint (`*_best.pt`) is the one the
play tools load.

> **Problem (experiments): Train the codec and the language models (4 points)**
>
> Run the two codecs (plain and Mimi-style), `eval-codec` on both, `tokenize` with the released
> variant, the speech LM with and without the monologue, and `eval-tts` / `eval-slm` on the
> released checkpoints. **Deliverable:** a results table in the shape of the one below (judge
> WER per bit rate and mel distance for both codecs; audio and text loss, valid-word rate,
> bigram NLL and monologue-to-audio WER for the speech LMs; TTS WER), plus one paragraph each
> on (a) what the semantic codebook costs in reconstruction and buys in `I(cb0; char)`, (b) the
> inner monologue against the codec-only baseline, and (c) what the prefix TTS did and did not
> learn, with the text-shuffle diagnostic. Optional: the two fixes (classifier-free guidance,
> two-stage TTS) in the last two rows.

**Results from the reference runs** (one H200, shared between concurrent runs; times are
wall clock; transcripts, wavs, mels and the GIF are in `modules/11_audio/samples.md`; judge:
Module 6's recogniser, WER 0.057 on the 504 held-out clips):

| model | configuration | time | result |
|---|---|---|---|
| codec (released) | split RVQ 8 × 1024, distill 1.0, 30k steps | 61 min | held-out WER 0.069 / 0.075 / 0.129 / 0.153 at 8 / 4 / 2 / 1 codebooks (4 / 2 / 1 / 0.5 kbps); mel distance 0.80 at 4 kbps; SNR −2.4 dB; I(cb0; char) = 1.52 bits |
| codec, plain RVQ | no split, no distillation | 55 min | WER 0.063 / 0.065 / 0.079 / 0.152; mel distance 0.70; I(cb0; char) = 0.60 bits |
| speech LM, monologue (released) | 4 × 512 from the base LM, text lead 10, 20k steps, best at 14k | 23 min | held-out audio loss 4.57 nats (codebook 0: 2.83), text 0.78; continuation (36 clips, 2 s → 3 s): valid-word rate **0.64**, bigram NLL **8.65**, monologue↔audio WER 0.69 |
| speech LM, codec only | same, no text stream | 23 min | audio loss 4.25 (codebook 0: 2.99); continuation: valid-word rate 0.54, bigram NLL 9.13 |
| random codes | uniform tokens through the codec | — | valid-word rate 0.41, bigram NLL 9.62 (the recogniser hallucinates short words on noise, 4.1 "words"/s) |
| real continuation | the actual next 3 s | — | valid-word rate 0.88, bigram NLL 7.98 |
| TTS, forced monologue (released) | the speech LM above, §7 | — | WER **0.76** on 50 held-out sentences (codec round trip 0.06; Module 6: 0.21); every sentence completed, mean 7.5 s vs 6.5 s real |
| TTS, VALL-E prefix, BPE, plain codec | 20k steps, best at 7k | 37 min | WER 1.61, no EOS in 49/50, 12 s of babble each; text shuffled changes the held-out loss by 0.002 nats (0.013 on codebook 0) |
| TTS, prefix, characters, plain codec | 20k steps | 35 min | same failure (0.001 nats under text shuffle) |
| TTS, prefix, characters, Mimi codec, ± 4× codebook-0 weight | stopped at 10k steps | 24 min | WER 1.39 on 20 sentences; 0.003 / 0.004 nats under text shuffle |
| TTS, prefix + classifier-free guidance | characters, Mimi codec, text dropout 0.15, 70k steps alone on one H200, best at 25k (held-out 4.32 nats) | 44 min | WER 1.61 / 1.56 / 1.55 / 1.48 at g = 1 / 2 / 3 / 5; no EOS at any scale (12 s each); first word right in 16 / 20 / 23 / 17 of 50 |
| TTS, two-stage | stage 1: characters → codebook 0, text dropout 0.15, 12k steps, best at 6k (held-out 3.06 nats); stage 2: the codec-only speech LM above, no retraining | 7 min | WER 1.07 / 0.99 / 0.99 / 0.99 at g = 1 / 2 / 3 / 5; stops by itself in 49–50 of 50 sentences, 6.2 s vs 6.5 s real at g = 3; first word right in 24/50 at g = 2 |

- (a) *The codec.* The plain RVQ reconstructs better at every bit rate (WER 0.063 vs 0.069 at
  4 kbps, mel distance 0.70 vs 0.80), and the SNR is negative at every bit rate for both, as
  §3's written part predicts for a phase-blind objective. The distilled codec is released
  anyway, because its codebook 0 carries 1.52 bits of information about the character being
  spoken against 0.60 for the plain one (`mi-cb0`: the plug-in mutual information between
  codebook 0 and the forced-aligned character over 800 training clips, each 50 Hz frame
  labelled with the last character the CTC alignment emitted; the same estimate with the
  codes permuted across frames is 0.07 bits, the estimator's floor), and the language
  models need that more than they need 0.6 WER points. Quantizer
  dropout does its job: the same model is intelligible at 1 kbps (WER 0.129) and still
  transcribable at 0.5 kbps with the semantic codebook alone.
- (b) *The inner monologue.* The codec-only speech LM has the *lower* audio loss (4.25 vs
  4.57) and the *worse* speech: the monologue costs capacity on every acoustic codebook and
  buys the only thing that matters, codebook 0 (2.83 vs 2.99 nats) and words (valid-word rate
  0.64 vs 0.54, bigram NLL 8.65 vs 9.13). The `bigram NLL` column orders the four systems
  exactly as a listener does, while `valid_word_rate` barely separates random noise from the
  codec-only model, because the recogniser turns noise into "a", "the" and "of".
- (c) *What went wrong first, and what it teaches.* The first TTS run used the plain codec
  and a BPE prefix, reached a held-out codebook-0 loss of 3.70 nats and produced fluent
  babble: 12 s of speech-like audio for every sentence, never an `EOS`, WER 1.61. A one-line
  diagnostic settled why: evaluating the same checkpoint with the prefix's tokens *shuffled*
  (`eval-lm --shuffle-text`) changed the held-out audio loss by 0.002 nats (0.013 on codebook
  0). The model had learned an unconditional speech LM and ignored the text. Switching to a
  character prefix did not change that (0.001 nats). For scale, the same shuffle applied to the
  released speech LM's monologue costs 0.39 nats (1.32 on codebook 0): that model does read its
  text. The cause is the
  codec, not the LM: with 0.6 bits of phonetic information per frame spread over 8 noisy
  codebooks, aligning to the text does not pay. This is the empirical content of Mimi's
  semantic codebook and of CosyVoice's "supervised semantic tokens": **LLM-TTS needs tokens
  whose first codebook is about phones**, and a reconstruction-trained codec does not give you
  that by itself. The prefix TTS was then retrained on the Mimi-style codec's tokens (with and
  without a 4× loss weight on codebook 0) and *still* did not use its prefix after 10k steps
  (WER 1.39 on 20 sentences). The information is there but a 4-layer model on 24 hours does not
  find the alignment in this budget. Three facts point the same way: VALL-E learned it with
  60k hours [6], CosyVoice with purely semantic tokens and a 300M LM trained from scratch [7]
  (a 0.5B pretrained Qwen2.5 in CosyVoice 2 [19]), and Module 6's
  prefix TTS learned it in 40k steps because a mel frame is a far richer target than a 10-bit
  code. **The released TTS is therefore Moshi's TTS mode of the speech LM** (§7): the inner
  monologue is forced to the script. There the alignment is given, not learned, which is
  exactly why the monologue works at this scale. The handout keeps the failed configuration
  because the difference between the two is the lesson.
- (d) *Two fixes, measured.* The two remedies that evidence points to were then tried in a
  time-boxed two-hour follow-up, each run alone on one H200. **Classifier-free guidance**
  (eq. 15, the way a delay-pattern LM is made to follow its condition): the character-prefix
  TTS on the Mimi-style tokens was retrained with the text replaced by a single null token
  15 % of the time (`--text-dropout 0.15`, 70k steps, 44 min) and sampled at g = 1, 2, 3 and 5.
  WER 1.61 / 1.56 / 1.55 / 1.48; no sentence stopped on its own at any scale (12 s of babble
  each), and the first word was right in 16 / 20 / 23 / 17 of 50: guidance shifts the WER by
  insertions, not by words recovered. **A two-stage TTS** (CosyVoice's shape): a stage-1 LM from
  characters to codebook 0 only (`--stage 1`, same text dropout), then the codec-only speech LM
  fills codebooks 1–7 behind the given codebook 0 (`fill_acoustic`, no retraining). Stage 1
  memorises fast (held-out codebook-0 loss 3.06 at 5–6k steps, 4.50 at 20k: one stream, 12.6k
  clips), so a 12k-step schedule was used (7 min, best at 6k). WER 1.07 / 0.99 / 0.99 / 0.99
  at g = 1 / 2 / 3 / 5, so still not intelligible, but two things the prefix TTS never did:
  every sentence stops on its own at about the right length (6.2 s vs 6.5 s real at g = 3),
  and the first word is right in 24 of 50 sentences at g = 2 (the released monologue TTS: also
  24 of 50). The semantic stage reads the beginning and the length of its text and loses the
  alignment after a word or two. Neither variant reached the release bar (WER ≤ 0.45), so `say`
  stays the forced monologue. The lesson sharpens rather than changes: guidance can only
  amplify a conditional signal that is there, and 1.5 bits of phones per frame is not enough of
  one; a semantic-only first stage helps exactly as much as its tokens are phonetic, which is
  why CosyVoice's are taken from an ASR encoder, not from a codec.

**Not reached.** TTS WER below Module 6's 0.21. The released TTS is intelligible on about
half of its content words for in-domain text and keeps the sentence's rhythm; the prefix
TTS that the handout set out to build did not learn to read its prefix in 20k steps with any
of three token/codec combinations, and the two fixes tried afterwards moved the length and
the first word but not the WER. Appendix B's first two extensions say what is left: a first
stage over *supervised semantic tokens* from the recogniser rather than over a codec
codebook, a far stronger semantic codebook, and more data.

**Notice.** Two numbers to carry away. The codec-only speech LM has the lower loss and the
worse speech, so "held-out audio loss" is not the metric of a speech LM: the codebooks that
dominate it are the ones a listener cannot hear the model get wrong, and the metric that
tracks listeners (bigram NLL of the judge's transcript) is a model-as-metric, exactly as in
Module 6. And a prefix TTS that ignores its prefix has a perfectly ordinary loss curve; only
the shuffle diagnostic exposes it. Build that diagnostic into every conditional model you
train (`eval-lm --shuffle-text` here): evaluate once with the condition destroyed, and if the
loss does not move, nothing downstream of it is being learned.

---

## Try it

The three released checkpoints are what `bash scripts/download_checkpoints.sh audio` puts
under `data/audio/ckpt/`, and where `audio.play` looks by default, so nothing below needs a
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

*Figure 4. Log-mel spectrograms of the held-out clip LJ001-0053 and of its 4 kbps round trip
through the released codec: the harmonics, the fricative bands and the pauses are all in
place; the breathiness is in the fine structure the mel loss does not resolve.*

The output above is from a GPU; on CPU a few near-tie codes in the fine codebooks come out
differently, so the per-codebook perplexities move by a few units while the codes of frame 0,
the mel distance and the transcript are unchanged. The transcript survives 64× compression
untouched. Listen to it, though: the voice is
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

*Figure 5. The token grid of `say` filling in column by column: the delay-pattern staircase
of §4 appears as the diagonal front, with the log-mel of the audio decoded so far underneath
(animated in the Markdown; first frame in the PDF).*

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
mel-and-Griffin-Lim TTS (§8). **The TTS target of this module was not reached**; §8 explains
what was tried. What the number does say is that half of the content words come through on
in-domain text, from a model that was never trained as a TTS: the monologue made it one for
free.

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

*Figure 6. Log-mel of the 2-second prompt followed by the 3 seconds the speech LM produced:
no seam at 2 s, because the prompt's fine codebooks are teacher-forced per codebook (§7).*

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

*Figure 7. The showcase gallery: four codec round trips at 4 kbps and 0.5 kbps, and four
speech continuations with their monologues and transcripts, selected by the recogniser's
score rather than by hand.*

---

## Appendix A: how this maps to the real system

Named systems: SoundStream (Google 2021), EnCodec (Meta 2022), Mimi and Moshi (Kyutai 2024),
MusicGen (Meta 2023), VALL-E (Microsoft 2023), CosyVoice (Alibaba 2024), Qwen2.5-Omni
(Alibaba 2025), SpeechTokenizer (2023). Verdicts: SAME = the mechanism matches up to scale;
SIMPLIFIED = same mechanism, a real-system detail dropped (what the real one is); OMITTED =
the real system has a component with no counterpart here (why).

| Component | This module (`audio/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Codec data | LJSpeech, 24 h, one speaker, resampled to 16 kHz | EnCodec: speech, noisy speech and music at 24 / 48 kHz; Mimi: 7M hours of mostly English speech at 24 kHz (`moshi/models/compression.py`) | SIMPLIFIED (one speaker, one domain) |
| Codec encoder / decoder | causal conv, residual units of kernel 7 with dilations 1, 3, 9, strides 2, 4, 5, 8, C = 32, ELU; mirror decoder with transposed convs | SoundStream §III-A–B, Fig. 3: exactly this stack; EnCodec (`encodec/modules/seanet.py`): same strides and C = 32 but one kernel-3 residual unit per block plus a 2-layer LSTM in the bottleneck; Mimi: strides 4, 5, 6, 8 plus a stride-2 conv and 8-layer Transformers before and after the quantiser | SAME (SoundStream); SIMPLIFIED (no LSTM / Transformer bottleneck: too little data) |
| Frame rate | 50 Hz (stride 320 at 16 kHz) | SoundStream and EnCodec 75 Hz (stride 320 at 24 kHz); MusicGen's EnCodec 50 Hz (stride 640 at 32 kHz); Mimi 12.5 Hz (stride 1920 at 24 kHz) | SAME (the stride is SoundStream's; the sample rate differs) |
| Quantiser | RVQ 8 × 1024, EMA codebooks (decay 0.99), k-means init on the first batch, dead-code reset, quantizer dropout, commitment loss | SoundStream §III-C and Algorithm 1; EnCodec `quantization/core_vq.py` (`kmeans_init`, `threshold_ema_dead_code = 2`, up to 32 codebooks); Mimi `quantization/vq.py` (8 × 2048) | SAME |
| Semantic codebook | split RVQ, cosine distillation of codebook 0 from Module 6's CTC encoder (25 Hz, supervised) | Mimi §3.3.2: `SplitResidualVectorQuantizer`, teacher WavLM (self-supervised, 50 Hz at 16 kHz, averaged to 12.5 Hz); SpeechTokenizer distils HuBERT into codebook 0 | SIMPLIFIED (supervised 384-d teacher instead of a 1024-d self-supervised one) |
| Reconstruction loss | multi-scale log-mel, windows $2^7$–$2^{11}$, L1 + L2, plus 0.1 × time L1 and the commitment loss | EnCodec eq. 1: windows $2^5$–$2^{11}$, 64 mel bins, the same L1 + L2 form (written on the linear mel spectrogram; audiocraft's `MultiScaleMelSpectrogramLoss` takes the log, as here); time L1 | SAME (scale set trimmed to what 16 kHz resolves) |
| Adversarial loss | none | EnCodec: multi-scale STFT discriminator with hinge and feature-matching losses and a gradient balancer; Mimi: adversarial and feature losses only, no reconstruction term | OMITTED (doubles training cost and adds a GAN to debug; the cost is breathy reconstructions, §8) |
| Codec evaluation | mel distance, judge WER vs. the original, per bit rate, SNR | Moshi §5.2: ABX on the semantic codebook, VisQOL and MOSNet on the reconstruction, a MUSHRA listening test | SIMPLIFIED (no listening test; the recogniser stands in) |
| Codebook interleaving | MusicGen delay pattern | MusicGen §2.2 (`audiocraft/modules/codebooks_patterns.py`, `DelayedPatternProvider`); VALL-E: AR codebook 0 + NAR codebooks 1–7; Moshi: RQ / depth Transformer (§3.4.1) with an acoustic delay of 1–2 steps (§3.4.2); the Qwen2.5-Omni Talker: a single stream of `qwen-tts-tokenizer` codes | SAME (MusicGen); OMITTED (depth Transformer, Appendix B) |
| LM input | text embedding + Σ_k codebook embeddings | Moshi §3.4.1 (`moshi/models/lm.py`, `LMModel.forward_text` / `forward_audio`); MusicGen `LMModel.emb` | SAME |
| LM body | base TinyStories Transformer, 4 × 512, from the released checkpoint | CosyVoice: a 14-layer, d = 1024 Transformer of its own (CosyVoice-300M), not a pretrained text LLM; CosyVoice 2: Qwen2.5-0.5B [19]; Moshi: Helium 7B pre-trained on 2.1T text tokens; Qwen2.5-Omni Talker: a dual-track autoregressive Transformer conditioned on the Thinker's hidden states | SIMPLIFIED (scale) |
| Text tokens | 10k TinyStories BPE on normalised text; characters for the TTS prefix | VALL-E: phonemes; CosyVoice / Moshi: the LLM's BPE on raw text (Moshi: 32k SentencePiece) | SIMPLIFIED (tokenizer) |
| TTS layout | `[BOS text EOS]` prefix, then delayed codes, `AUDIO_EOS` on codebook 0 | VALL-E §4.2 (phoneme prefix, AR codebook 0 with EOS); CosyVoice (`cosyvoice/llm/llm.py`: text → speech tokens → flow-matching decoder) | SAME (layout); SIMPLIFIED (token decoder instead of flow matching) |
| Speaker conditioning | none (one speaker) | VALL-E: 3 s acoustic prompt; CosyVoice: speaker embedding | OMITTED (needs a multi-speaker corpus) |
| Inner monologue | aligned text stream, `PAD` elsewhere, text 10 frames (200 ms) ahead | Moshi §3.4.4: `PAD` / `EPAD` tokens, text first within each step; a 2 s text / audio offset for its streaming TTS and ASR modes; alignment from Whisper timestamps | SAME (mechanism); SIMPLIFIED (no `EPAD`, alignment from Module 6's CTC) |
| Forced alignment | Viterbi over Module 6's CTC posteriors | `torchaudio.functional.forced_align` (the test oracle); WhisperX; Montreal Forced Aligner | SAME |
| Duplex | single stream (the model's own speech) | Moshi §3.4.3: a second audio stream for the user, both modelled at every step | OMITTED (needs dialogue data) |
| Sampling | top-k with temperature; classifier-free guidance on the text prefix (null prefix trained with text dropout); no KV cache | MusicGen: condition dropout 0.2, guidance scale 3, top-k 250 at temperature 1; Moshi: no guidance, KV-cached streaming at 12.5 Hz on one GPU | SIMPLIFIED (no cache; Module 1 has it) |
| Speech-to-speech evaluation | recogniser on the continuation: valid-word rate, bigram NLL, monologue agreement; vs. codec-only LM, random codes, real audio | Moshi §5.4: sWUGGY / sBLIMP / Spoken (Topic-)StoryCloze on the speech stream; §5.6: human ratings of generated dialogues | SIMPLIFIED (proxy metrics from a small recogniser) |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 codec | SoundStream §III-A–B and Fig. 3; `encodec/modules/seanet.py` (`SEANetEncoder`, causal padding in `modules/conv.py`); `moshi/modules/seanet.py` |
| §2 RVQ | SoundStream §III-C and Algorithm 1; `encodec/quantization/core_vq.py` (`EuclideanCodebook`: `kmeans_init`, `expire_codes_`, EMA); Mimi `quantization/vq.py` (`SplitResidualVectorQuantizer`) |
| §3 losses | EnCodec §3.4 eqs. 1–4 and `encodec/losses` (`MelSpectrogramL1Loss`, balancer); Moshi §3.3.2 (distillation) |
| §4 delay pattern | MusicGen §2.2 and `audiocraft/modules/codebooks_patterns.py`; Moshi §3.4.2 (acoustic delay) |
| §5 streams | `moshi/models/lm.py` (`LMModel`: `text_emb`, `emb` per codebook, `forward_text` / `forward_depformer`); `audiocraft/models/lm.py` (`LMModel.emb`, `linears`) |
| §6 alignment | Moshi §3.4.4 eq. 5 (`PAD` / `EPAD` construction); `torchaudio.functional.forced_align`; Graves et al. 2006 §4 |
| §7 sampling | `moshi/models/lm.py` (`LMGen.step`); `audiocraft/models/musicgen.py` (`_generate_tokens`, classifier-free guidance in `LMModel._sample_next_token`) |

## Appendix B: extensions

- **Two-stage TTS over supervised semantic tokens** (CosyVoice [7, 19], SpeechTokenizer [10]): §8's
  two-stage attempt used the codec's codebook 0 as the semantic token and learned length and
  onset only. CosyVoice's first stage predicts tokens *k-means-quantised from an ASR encoder*
  (here Module 6's, 25 Hz), which carry phones and little else; build that tokenizer, retrain
  `--stage 1` on it, and put a semantic → codec model (the §6 layout with the semantic stream as
  the "text") behind it. Give stage 1 dropout: a 31M model with one stream to predict
  memorises 12.6k clips in 6k steps.
- **A stronger semantic codebook**: distillation weight 5–10 (a run was started and not
  finished in budget), a WavLM-style teacher [14], or Mimi's full recipe; measure `I(cb0; char)`
  as in §8 before training any LM on the tokens, and only then expect classifier-free
  guidance to have something to amplify.
- **A discriminator.** EnCodec's multi-scale STFT discriminator with hinge adversarial and
  feature-matching losses, weighted by the gradient balancer [2]. Expect cleaner, less breathy
  audio at the same bit rate; expect to spend a day on GAN training dynamics.
- **12.5 Hz with a bottleneck Transformer** (Mimi [3]): strides 4, 5, 6, 8 plus a stride-2
  convolution at 24 kHz and an 8-layer causal Transformer before and after the quantiser; the
  LM sequence shrinks 4× and the latency grows to 80 ms (§1's written part).
- **RQ-Transformer** (Moshi §3.4.1): replace the delay pattern by a small depth
  Transformer over the K codebooks of one frame, with Moshi's acoustic delay of one step;
  compare the per-codebook losses.
- **Speaker prompting** (VALL-E [6]): train on a multi-speaker corpus (LibriTTS) and prefix 3 s
  of the target speaker's codes; the model in this module already has the layout for it.
- **Full-duplex** (Moshi): a second audio stream for the *user*, both streams at every step,
  trained on dialogue; the inner monologue only on the model's own stream.
- **A KV cache** (Module 1) in `tts_generate` / `slm_continue`: sampling is $O(S^2)$ here.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 codec_convs | 2 | 1 (b) | 3 |
| §2 rvq | 4 | 4 (b, c) | 8 |
| §3 codec_losses | 2 | 1 (b) | 3 |
| §4 delay_pattern | 2 | 1 (b) | 3 |
| §5 audio_lm | 3 | 1 (b) | 4 |
| §6 alignment_streams | 3 | | 3 |
| §7 sampling | 3 | | 3 |
| §8 experiments | 4 | | 4 |
| **Total** | **23** | **8** | **31** |

Code points are earned by the `-k` groups passing with `AUDIO_IMPL=skeleton` (§8's by the
results table and paragraphs); written points by matching Appendix D within rounding (or a
correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (codec_convs) part (b): receptive field and latency</summary>

Apply eq. 2 layer by layer; the cumulative stride before each block is 1, 2, 8, 40 and the
output conv sees stride 320. Each block's three residual units contribute
$6 \cdot (1 + 3 + 9) = 78$ times the cumulative stride (the 1×1 convs contribute nothing); its
strided conv of kernel $2s$ contributes $(2s - 1)$ times the cumulative stride.

| layer | $`(k - 1)\, d \cdot`$ stride | samples |
|---|---|---|
| `conv7(1→C)` | $6 \cdot 1$ | 6 |
| block, stride 2 | $78 \cdot 1 + 3 \cdot 1$ | 81 |
| block, stride 4 | $78 \cdot 2 + 7 \cdot 2$ | 170 |
| block, stride 5 | $78 \cdot 8 + 9 \cdot 8$ | 696 |
| block, stride 8 | $78 \cdot 40 + 15 \cdot 40$ | 3,720 |
| `conv3(16C→D)` | $2 \cdot 320$ | 640 |
| total, plus the 1 | | **5,314** |

One latent frame depends on 5,314 past samples = 332 ms at 16 kHz (the reference encoder,
probed with a gradient, depends on exactly samples $7806 \dots 13119$ for frame 40). The
algorithmic latency is one hop: $320 / 16{,}000 = 20$ ms here, $320 / 24{,}000 = 13.3$ ms for
SoundStream and EnCodec, $1920 / 24{,}000 = 80$ ms for Mimi. Receptive field is quality and
costs nothing at inference; latency is the frame you must wait for.

</details>

<details><summary>Problem (rvq) part (b): bit-rate accounting</summary>

$R = f \cdot K \cdot \log_2 V$ (eq. 6); PCM is $16 f_s$; bits per frame is $K \log_2 V$.

| codec | $f_s$ (kHz) | $f$ (Hz) | $K \times V$ | bits / frame | kbps | PCM kbps | ratio |
|---|---|---|---|---|---|---|---|
| SoundStream | 24 | 75 | 8 × 1024 | 80 | 6.0 | 384 | 64× |
| EnCodec, lowest | 24 | 75 | 2 × 1024 | 20 | 1.5 | 384 | 260× |
| EnCodec, highest | 24 | 75 | 32 × 1024 | 320 | 24 | 384 | 16× |
| Mimi | 24 | 12.5 | 8 × 2048 | 88 | 1.1 | 384 | 350× |
| MusicGen's EnCodec | 32 | 50 | 4 × 2048 | 44 | 2.2 | 512 | 230× |
| this module | 16 | 50 | 8 × 1024 | 80 | 4.0 | 256 | 64× |
| this module, 1 codebook | 16 | 50 | 1 × 1024 | 10 | 0.5 | 256 | 510× |

Arithmetic: $75 \cdot 80 = 6000$; $75 \cdot 20 = 1500$; $75 \cdot 320 = 24{,}000$;
$12.5 \cdot 88 = 1100$; $50 \cdot 44 = 2200$; $50 \cdot 80 = 4000$; $50 \cdot 10 = 500$.
Ratios: $384 / 6 = 64$, $384 / 1.5 = 256$, $384 / 24 = 16$, $384 / 1.1 = 349$,
$512 / 2.2 = 233$, $256 / 4 = 64$, $256 / 0.5 = 512$. The SoundStream paper's own example is
this row (6000 bps = 80 bits per 75 Hz frame); Mimi's eleven-bit codebooks cost less than
SoundStream's ten-bit ones because its frame rate is six times lower.

</details>

<details><summary>Problem (rvq) part (c): the residual identity and the two gradients</summary>

(i) From $r_{k+1} = r_k - q_k$, summing over $k = 0, \dots, K - 1$ telescopes:
$r_K = r_0 - \sum_{k< K} q_k = z - \hat z$. So the reconstruction error is the last residual.
If $0 \in C_k$ then $\lVert r_{k+1} \rVert = \min_c \lVert r_k - C_k[c] \rVert \le
\lVert r_k - 0 \rVert = \lVert r_k \rVert$: each stage can only shrink the residual (the test
plants a codebook containing the zero vector and asserts $e_2 < e_1$). Without a zero entry a
stage can increase it, which is why EMA codebooks fitted to the residuals they receive
matter: their entries are means of residuals and sit where the residuals are.

(ii) In $\hat z^{\text{st}} = z + \mathrm{sg}(\hat z - z)$ the second term has no gradient,
so $\partial \hat z^{\text{st}} / \partial z = I$: the decoder's gradient passes to the
encoder unchanged (`test_rvq_residual_arithmetic` asserts `z.grad == ones` after
`q_st.sum().backward()`). For the commitment loss write $\mathcal{L}_w = \frac{1}{K} \sum_k
\frac{1}{n} \lVert r_k - \mathrm{sg}(q_k) \rVert^2$ with $n$ the number of elements. The
codes are computed from a detached copy of $z$ and $q_k$ is a table lookup, so $\partial q_j /
\partial z = 0$ for every $j$ and $\partial r_k / \partial z = I$ (because $r_k = z - \sum_{j< k}
q_j$). Hence

```math
\frac{\partial \mathcal{L}_w}{\partial z} = \frac{2}{K n} \sum_{k=0}^{K-1} (r_k - q_k)
= \frac{2}{K n} \sum_{k=1}^{K} r_k :
```

the latent is pulled by the *sum of all later residuals*, i.e. toward the point the cascade
would have coded exactly. The commitment *value* (not its gradient) is what the same test
checks against a hand sum of $\mathrm{MSE}(r_0, q_0)$ and $\mathrm{MSE}(r_1, q_1)$.

</details>

<details><summary>Problem (codec_losses) part (b): why the SNR is negative</summary>

$x - \hat x = \sin \omega t - \sin(\omega t + \varphi) = -2 \sin(\varphi / 2) \cos(\omega t +
\varphi / 2)$, so over whole periods $\lVert x - \hat x \rVert^2 = 4 \sin^2(\varphi / 2) \cdot
\tfrac{1}{2} N = 2 (1 - \cos \varphi) \cdot \tfrac{1}{2} N$ while $\lVert x \rVert^2 = \tfrac{1}{2}
N$. Therefore $\text{SNR} = 10 \log_{10} \frac{1}{2 (1 - \cos \varphi)} =
-10 \log_{10} \big(2 (1 - \cos \varphi)\big)$. At $\varphi = \pi / 2$: $-10 \log_{10} 2 = -3.0$ dB.
At $\varphi = \pi$: $-10 \log_{10} 4 = -6.0$ dB. The SNR is positive only while $2 (1 - \cos \varphi) < 1$, i.e.
$\cos \varphi > 1/2$, $|\varphi| < 60°$. The two signals have identical magnitude spectra at
every window, so every $\Delta_s$ in eq. 7 is zero and $\mathcal{L}_f = 0$: the loss is
satisfied by a reconstruction whose SNR can be anywhere down to $-6$ dB. The measured $-2.4$
dB solves $2 (1 - \cos \varphi) = 10^{0.24} = 1.74$, $\cos \varphi = 0.13$, $\varphi \approx
82°$: as if the decoder's phase were essentially unrelated to the input's at every frequency,
which is what a phase-blind objective permits.

</details>

<details><summary>Problem (delay_pattern) part (b): sequence length per second of speech</summary>

Ten seconds is $T = 500$ frames at 50 Hz and $T = 125$ at 12.5 Hz.

| layout | this module (50 Hz, $K = 8$) | Mimi (12.5 Hz, $K = 8$) |
|---|---|---|
| (i) flattened, $K T$ | 4,000 | 1,000 |
| (ii) delay pattern, $T + K - 1$ | 507 | 132 |
| (iii) RQ-Transformer, $T$ temporal + $K$ depth each | 500 + 500 × 8 small steps | 125 + 125 × 8 small steps |

Per second of speech that is 400 vs 50 vs 50 steps here and 100 vs 12.5 vs 12.5 at Mimi's rate
(Moshi's paper makes the same count: 100 flattened steps per second at 12.5 Hz with 8
codebooks). Attention cost grows with $S^2$, so for the 10-second clip the delay pattern is
$(4000 / 507)^2 \approx 62\times$ cheaper to attend over than flattening. With the speech-LM
layout, eq. 13 gives $S = 1 + 10 + T + 7 \le 1024$, so $T \le 1006$ frames $= 20.1$ s;
flattened, $8 T + 11 \le 1024$ gives $T \le 126$ frames $= 2.5$ s, shorter than most LJSpeech
clips (1–10 s), so the model could not even be trained on whole utterances.

</details>

<details><summary>Problem (audio_lm) part (b): where the parameters are</summary>

Blocks: attention $4 \cdot 512^2 = 1{,}048{,}576$, SwiGLU $3 \cdot 512 \cdot 1344 = 2{,}064{,}384$,
two RMSNorms $1{,}024$; per block $3{,}113{,}984$, four blocks $12{,}455{,}936$, plus the final
RMSNorm $512$: **12,456,448** in the Transformer. Tables and heads: text table
$10{,}031 \cdot 512 = 5{,}135{,}872$ and the untied text head the same; eight audio tables
$8 \cdot 1026 \cdot 512 = 4{,}202{,}496$ and the audio head $512 \cdot 8208 = 4{,}202{,}496$:
**18,676,736**. Total **31,133,184** (the released checkpoint has exactly this many), of which
**60.0 %** is lookup tables and heads. The base TinyStories model has the same blocks plus
$2 \cdot 10{,}000 \cdot 512 = 10{,}240{,}000$ of table and head, 22.7M in all: adding eight audio
vocabularies of 1,026 entries costs 8.4M parameters, two thirds of a Transformer. At Moshi's
$d = 4096$ the same tables and heads (32k text, 8 × 2048 audio, each with its head) are about
0.4B against 7B of blocks.

</details>

## References

1. N. Zeghidour, A. Luebs, A. Omran, J. Skoglund, M. Tagliasacchi. *SoundStream: An End-to-End Neural Audio Codec.* IEEE/ACM TASLP vol. 30, 2022; arXiv:2107.03312, 2021. https://arxiv.org/abs/2107.03312
2. A. Défossez, J. Copet, G. Synnaeve, Y. Adi. *High Fidelity Neural Audio Compression.* TMLR 2023; arXiv:2210.13438, 2022. https://arxiv.org/abs/2210.13438
3. A. Défossez, L. Mazaré, M. Orsini, A. Royer, P. Pérez, H. Jégou, E. Grave, N. Zeghidour. *Moshi: a speech-text foundation model for real-time dialogue.* arXiv:2410.00037, 2024. https://arxiv.org/abs/2410.00037
4. A. van den Oord, O. Vinyals, K. Kavukcuoglu. *Neural Discrete Representation Learning.* NeurIPS 2017; arXiv:1711.00937. https://arxiv.org/abs/1711.00937
5. J. Copet, F. Kreuk, I. Gat, T. Remez, D. Kant, G. Synnaeve, Y. Adi, A. Défossez. *Simple and Controllable Music Generation.* NeurIPS 2023; arXiv:2306.05284. https://arxiv.org/abs/2306.05284
6. C. Wang, S. Chen, Y. Wu, Z. Zhang, L. Zhou, S. Liu, Z. Chen, Y. Liu, H. Wang, J. Li, L. He, S. Zhao, F. Wei. *Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers.* arXiv:2301.02111, 2023. https://arxiv.org/abs/2301.02111
7. Z. Du, Q. Chen, S. Zhang, K. Hu, H. Lu, Y. Yang, H. Hu, S. Zheng, Y. Gu, Z. Ma, Z. Gao, Z. Yan. *CosyVoice: A Scalable Multilingual Zero-shot Text-to-speech Synthesizer based on Supervised Semantic Tokens.* arXiv:2407.05407, 2024. https://arxiv.org/abs/2407.05407
8. J. Xu et al. (Qwen Team). *Qwen2.5-Omni Technical Report.* arXiv:2503.20215, 2025. https://arxiv.org/abs/2503.20215
9. J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop on Deep Generative Models; arXiv:2207.12598, 2022. https://arxiv.org/abs/2207.12598
10. X. Zhang, D. Zhang, S. Li, Y. Zhou, X. Qiu. *SpeechTokenizer: Unified Speech Tokenizer for Speech Large Language Models.* ICLR 2024; arXiv:2308.16692. https://arxiv.org/abs/2308.16692
11. R. Kumar, P. Seetharaman, A. Luebs, I. Kumar, K. Kumar. *High-Fidelity Audio Compression with Improved RVQGAN.* NeurIPS 2023; arXiv:2306.06546. https://arxiv.org/abs/2306.06546
12. Y. Bengio, N. Léonard, A. Courville. *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.* arXiv:1308.3432, 2013. https://arxiv.org/abs/1308.3432
13. F. Mentzer, D. Minnen, E. Agustsson, M. Tschannen. *Finite Scalar Quantization: VQ-VAE Made Simple.* ICLR 2024; arXiv:2309.15505, 2023. https://arxiv.org/abs/2309.15505
14. S. Chen et al. *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing.* IEEE JSTSP 2022; arXiv:2110.13900, 2021. https://arxiv.org/abs/2110.13900
15. KimiTeam. *Kimi-Audio Technical Report.* arXiv:2504.18425, 2025. https://arxiv.org/abs/2504.18425
16. P. Esser, R. Rombach, B. Ommer. *Taming Transformers for High-Resolution Image Synthesis.* CVPR 2021; arXiv:2012.09841, 2020. https://arxiv.org/abs/2012.09841
17. A. Graves, S. Fernández, F. Gomez, J. Schmidhuber. *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks.* ICML 2006. https://www.cs.toronto.edu/~graves/icml_2006.pdf
18. K. Ito, L. Johnson. *The LJ Speech Dataset.* 2017. https://keithito.com/LJ-Speech-Dataset/
19. Z. Du, Y. Wang, Q. Chen, X. Shi, X. Lv, T. Zhao, Z. Gao, Y. Yang, C. Gao, H. Wang, F. Yu, H. Liu, Z. Sheng, Y. Gu, C. Deng, W. Wang, S. Zhang, Z. Yan, J. Zhou. *CosyVoice 2: Scalable Streaming Speech Synthesis with Large Language Models.* arXiv:2412.10117, 2024. https://arxiv.org/abs/2412.10117
