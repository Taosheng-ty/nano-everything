# Module 10: Hear and See — an Omni-Modal LM

*Part of [nano-everything](../../README.md), module 10. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You turn the base `TransformerLM` into the *Thinker* of a Qwen2.5-Omni-style model [1]: speech
and pictures go in, text comes out. You build a Whisper-style audio encoder that emits one
token per 40 ms, reuse Module 2's vision encoder, put both behind boundary tokens inside the
LM, give the LM a position scheme in which audio tokens and video frames share one wall-clock
axis (TMRoPE), and train the whole thing on real spoken captions. At the end one checkpoint
transcribes LJSpeech, captions COCO, and answers "does the speech match the picture?" from a
spoken caption and a photograph, a question neither modality can answer alone. Budget: about
450 lines of code, a day for the sections and the written problems, and about 1 GPU-hour on
one H200 for the full recipe.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 The audio encoder](#1-the-audio-encoder-a-transformer-over-mel-frames) ·
[§2 Audio and images in one token stream](#2-audio-and-images-in-one-token-stream) ·
[§3 TMRoPE](#3-tmrope-one-clock-for-every-modality) ·
[§4 The omni forward, loss, and generation](#4-the-omni-forward-loss-and-generation) ·
[§5 Training](#5-training) ·
[§6 Results](#6-results-three-abilities-one-checkpoint) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- derive the token rate of an audio front end from its strides and hop size, and turn it into
  a context budget (seconds of speech per thousand tokens) for Whisper, Qwen2.5-Omni and
  Qwen3-Omni shapes (every stride here is tested against the real convolution);
- build an encoder that is padding-invariant inside a batch, including inside the conv stem,
  where a convolution's bias turns padding into signal (an exact test);
- put a variable-length modality into a token stream with boundary tokens and a ragged
  scatter, and mask the loss so only the answer is trained;
- implement time-aligned multimodal RoPE, reproduce Module 2's M-RoPE ids as a special case,
  and prove on paper why synchronous audio and video tokens must share a temporal id;
- run an LM's blocks from the outside with external rotary tables so that the text-only path
  stays bit-compatible with the checkpoint (the forgetting guard);
- read a three-ability evaluation with swapped-modality controls and know when a joint task
  actually used both inputs.

**Budget.** Points are coding + written; hours assume you have done the base module and
Module 2 (`modules/02_vlm/README.md`) and Module 6 (`modules/06_speech/README.md`), whose
reference solutions this module imports.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Audio encoder | 3 + 2 | 2 | CPU |
| §2 Interleaving | 2 + 1 | 1 | CPU |
| §3 TMRoPE | 3 + 3 | 2 | CPU |
| §4 Omni model | 3 + 1 | 2 | CPU |
| §5 Training | 3 | 1 + waiting | about 1 GPU-hour (one H200) |
| §6 Results | | 1 | CPU |
| **Total** | **14 + 7 = 21** | ~9 | |

---

## 0. Why a researcher should build this

Omni models (GPT-4o, Gemini, Qwen2.5-Omni [1], Qwen3-Omni [9]) are built from pieces you
already have: an audio encoder that is a Transformer over mel frames, a vision encoder that is
a Transformer over patches, and a decoder-only LM that reads both through placeholder tokens.
What makes them one model rather than three is the glue: boundary tokens, a shared position
axis, a training order that does not destroy the text model. The glue is what this module is
about, and every piece of it is a decision that shows up in a researcher's own experiments:

| Idea | Where it shows up in your work |
|---|---|
| Token rate of the audio front end (§1) [2, 3, 9] | the context, KV memory and latency cost of a second of speech; why Qwen2.5-Omni runs at 25 Hz and Qwen3-Omni at 12.5 |
| Padding-invariant encoders (§1) | a batch must give the same features as a clip alone, or evaluation numbers depend on who the clip was batched with |
| Boundary tokens and a ragged scatter (§2) [1, 2] | how one sequence carries any mix of modalities and why padding has to be masked everywhere, including the loss |
| TMRoPE (§3) [1, 4, 5] | why "position" is a semantic choice, and what lets audio and video line up in attention without any extra module |
| Running the LM from the outside (§4) | the text-only path is bit-identical to the base LM before training: every later change in text perplexity is attributable to data |
| Initialise from three checkpoints, freeze, then unfreeze with replay (§5) [1] | what alignment buys, what unfreezing buys, what replay protects; and the memorisation shortcut a multi-task loss cannot see |
| Controls for a joint task (§6) [7, 8] | swapped-modality controls at chance, a typed-caption ceiling, and expert-judged hard negatives are how you prove a model used both inputs |

![Figure 1](samples/fig_tmrope_streams.png)

*Figure 1. Three streams become one token sequence on one 40 ms clock. (a) The exact
sequence `test_tmrope_mixed_audio_image_text_counter` checks: a text token, a 3-token audio
block, a 2×3 image block and a text token, with the three position streams (temporal, height,
width) under each token; the audio advances the clock one id per token, the image keeps one
temporal id and spreads its grid over height and width, and the text after a block resumes at
the maximum id used so far plus one. (b) A video with its soundtrack in Qwen2.5-Omni's 2-second
chunks (frames first, then the audio tokens of the same chunk, toy clock of 2 tokens per
second): a frame and the audio token recorded at the same instant carry the same temporal id
however far apart they sit in the sequence.*

**What you will not build.** A speech *output* path (Qwen2.5-Omni's Talker and its codec),
streaming block-wise attention in the encoders, a video pipeline (the position scheme
supports it and is tested; there is no video data here), or a chat template with roles.
Appendix A says what the real system does in each case and Appendix B where to go next.

**Recommended path.** §1 → §2 → §3 → §4, then §5 and §6. §3 carries the most written points
and the module's one derivation; §4 carries the one exact test that the whole recipe rests on.

---

## 1. Setup

```
nano_everything/omni/skeleton.py     ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/omni/reference.py    ← full solution; peek only after a section passes
nano_everything/omni/train.py        ← prep / train / eval CLI (§5)
nano_everything/omni/play.py         ← --audio / --image / --text / --demo (Try it)
modules/10_omni/make_skeleton.py     ← regenerates the skeleton from the reference
modules/10_omni/make_figures.py      ← Figures 1 and 2 of this handout
modules/10_omni/make_showcase.py     ← scored gallery of held-out pairs (samples/showcase.md, showcase_gallery.gif)
modules/10_omni/test_omni.py         ← the grader (30 tests, one group per section)
modules/10_omni/README.md            ← this handout (handout.pdf is the same text typeset)
modules/10_omni/samples.md           ← held-out examples from the released model (audio + images under samples/)
data/omni/ckpt/final.pt              ← released checkpoint (bash scripts/download_checkpoints.sh omni)
```

Select the implementation with an environment variable:

```bash
OMNI_IMPL=skeleton  python -m pytest modules/10_omni/test_omni.py -k "log_mel or audio_stem or audio_encoder"   # your code
OMNI_IMPL=reference python -m pytest modules/10_omni/test_omni.py                                                # sanity check the grader
```

Tests use a 2-layer, $d = 32$ LM, a 2-layer $d = 16$ ViT with 4-pixel patches and a 2-layer
$d = 16$ audio encoder over 8 mel bins; everything runs on CPU in about a second except one
GPU-marked overfit test. This module imports, rather than copies, Module 2
(`nano_everything/vlm/reference.py`: ViT, merger, M-RoPE tables, `extend_vocab`,
`scatter_image_embeds`, BLEU) and Module 6 (`nano_everything/speech/reference.py`: log-mel
front end, resampler, encoder `Block`, `padding_mask`, WER). It reads their data and
checkpoints under `data/`: `data/speech/features/asr.pt` and `data/speech/ckpt/asr.pt`,
`data/vlm/coco256` and `data/vlm/ckpt/final.pt`, `data/dlm/tinystories_*_ids.npy`,
`data/base/ckpt/tinystories.pt`. All paths are relative to `$NANO_DATA` (the one data root of
the series); `bash scripts/download_checkpoints.sh` fetches the released checkpoints and
`python -m nano_everything.core.prepare_tinystories` tokenizes TinyStories into `data/dlm/`.
Extra packages: `soundfile` (Module 6) and `pillow` (Module 2); nothing new.

**Workflow.** Read the section, open the functions it names in `omni/skeleton.py`. Each stub
has a docstring that is the spec (arguments with shapes, return value, pitfalls the tests
catch) and a `# TODO` block listing the steps the reference takes and the grader command.
Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's
takeaway. Written parts go in a notebook or text file of your own; the answers are in
Appendix D, so check yourself only after writing. Nothing in `modules.py` changes: `OmniModel`
holds the `TransformerLM`, grows its vocabulary by six special tokens, swaps in a longer rotary
table, and runs the forward itself from the LM's sub-modules. Qwen2.5-Omni's Thinker is built
the same way: `Qwen2_5OmniThinkerModel` keeps the text decoder as its `language_model`
sub-module next to `audio_tower` and `visual`, and feeds it the scattered embeddings.

**Notation.** $B$ batch, $T$ tokens in the LM sequence, $N$ waveform samples at 16 kHz,
$T_m$ log-mel frames (100 per second), $F = 80$ mel bins, $T'$ audio tokens (25 per second),
$d_a = 384$ audio-encoder width, $d = 512$ LM width, $d_h = 32$ head width, $(m_h, m_w)$ the
merged image grid ($8 \times 8$ for a 224-px picture), $\ell_b$ the valid length of row $b$ in
frames or tokens. A position is a triple $p = (p_t, p_h, p_w)$; $c$ is TMRoPE's running counter;
$\theta_k$ is the rotary frequency of pair $k$ and $R(\alpha)$ the $2 \times 2$ rotation by angle
$\alpha$. $\mathcal{T}$ is the set of trained (target) positions and `IGNORE_INDEX` the label that
excludes a position from the loss.

**Token accounting used throughout.** The cost of one example in LM tokens, at this module's
shapes (16 kHz audio, 100 mel frames per second, a $4\times$ stem; 224-px pictures, 14-px
patches, a $2 \times 2$ merger; the 10k TinyStories BPE for the prompts):

| Item | Tokens | How |
|---|---|---|
| 1 s of speech | 26 | $T_m = 1 + 100 = 101$ frames, $\lceil \lceil 101 / 2 \rceil / 2 \rceil = 26$ |
| 10 s of speech | 251 | $T_m = 1001 \to 501 \to 251$; the longest LJSpeech clip (10.09 s, 1010 frames) is 253 |
| audio boundaries | 2 | the `audio_start` and `audio_end` tokens of §2 |
| one 224-px picture | 64 | $(224 / 14)^2 = 256$ patches, merged $2 \times 2$ to $8 \times 8$ |
| vision boundaries | 2 | the `vision_start` and `vision_end` tokens of Module 2 |
| `transcribe:` / `caption:` / `does the speech match the picture?` | 7 / 5 / 10 | the base tokenizer |
| answer + eos | $\lvert y \rvert + 1$ | `yes` / `no` are single tokens |

So a matching example with a 10 s clip costs $2 + 251 + 2 + 64 + 10 + 2 = 331$ tokens, more than
the base LM's 256-token training context, which is why §3 extends the rotary table to 1,024 rows.

---

## §1 The audio encoder: a Transformer over mel frames

**Background.** Every current audio-LM front end is Whisper's encoder [3] or a descendant of
it: a log-mel spectrogram at 100 frames per second (25 ms windows, 10 ms hop, 80 bins; 128 in
large-v3), a small convolutional stem that reduces the frame rate, a stack of bidirectional
Transformer blocks, and, for use inside an LM, a pooling step and a projection into the LM
width. Whisper's stem is two width-3 convolutions with the second at stride 2, so its encoder
runs at 50 positions per second and a 30 s window is 1,500 positions. Qwen2-Audio [2] and
Qwen2.5-Omni [1] take Whisper-large-v3, add a stride-2 average pool, and get **one token per
40 ms (25 Hz)**; Qwen3-Omni's AuT encoder [9] downsamples the mel frames eight times with
`Conv2d` blocks and runs at 12.5 Hz (80 ms per token), the rate of Moshi's Mimi codec [10]
too. We keep 25 Hz: it is what TMRoPE (§3) counts in, it is the rate Module 6's encoder
already runs at, and at 12.5 Hz an English phoneme is about one token, which is tight for a
from-scratch model.

The frame and token counts follow from the hop and the strides. With $N$ samples at 16 kHz
and hop 160,

```math
T_m = 1 + \left\lfloor \frac{N}{160} \right\rfloor, \qquad
T' = \left\lceil \frac{\lceil T_m / 2 \rceil}{2} \right\rceil, \qquad
\text{rate} = \frac{100}{4} = 25 \text{ tokens per second},
\qquad (1)
```

so 1 s of audio is 101 frames and 26 tokens, 10 s is 1,001 frames and 251 tokens (`audio_token_count`).
The encoder up to the projector is **Module 6's ASR encoder without its CTC head**. Its stem
is two stride-2 `Conv2d` over the time × mel plane with SiLU, channels × remaining bins
flattened into a `Linear`,

```math
Z = W_p \, \mathrm{flatten}_{C, F'}\!\Big( \mathrm{SiLU}\big( \mathrm{Conv}_2 ( \mathrm{SiLU} ( \mathrm{Conv}_1 X ) ) \big) \Big)
\in \mathbb{R}^{T' \times d_a}, \qquad X \in \mathbb{R}^{1 \times T_m \times F},
\qquad (2)
```

which gives the same $4\times$ reduction as Whisper's two `Conv1d` plus Qwen2-Audio's pool.
Keeping Module 6's stem means the *whole* trained Module 6 encoder can be copied in, which is
the point: Qwen2.5-Omni initialises its audio encoder from all of Whisper-large-v3, and §5
shows that a pretrained, transcribing encoder is what makes the audio path learnable at this
scale. Appendix A records the difference from Whisper's stem. The blocks are bidirectional
pre-norm blocks (RMSNorm, RoPE, SwiGLU) with a key-padding mask and no causal mask: for query
frame $i$ of a row with $\ell'$ valid output frames,

```math
A_{ij} = \mathrm{softmax}_j \!\left( \frac{q_i \cdot k_j}{\sqrt{d_h}} + m_j \right), \qquad
m_j = \begin{cases} 0 & j < \ell' \\
-\infty & j \ge \ell' , \end{cases}
\qquad (3)
```

followed by a final RMSNorm and a `Linear` into the LM width, the `ln_post → proj` tail of
Qwen2.5-Omni's encoder.

![Figure 2](samples/fig_audio_frontend.png)

*Figure 2. Top: the audio front end with its tensor shapes for a 10 s clip, from 160,000
samples to 251 tokens of width 512; everything up to the final RMSNorm is copied from Module 6's
ASR encoder and only the last projection is new. The two amber notes mark the padding masks
inside the stem. Bottom: what 30 s of speech costs the LM at the real encoders' rates (Whisper
50 Hz, Qwen2-Audio and Qwen2.5-Omni 25 Hz, Qwen3-Omni and Mimi 12.5 Hz) against this module.*

**Spec.** `log_mel_frames(wav, sr) → (B, T_m, 80)` (given): Module 6's resampler and log-mel,
time first, $T_m = 1 + N / 160$. `audio_token_count(T_m) = ceil(ceil(T_m/2)/2)` (eq. 1).
`AudioStem(n_mels, d_model)`: `Conv2d(1, 64, 3, s=2, p=1) → SiLU → Conv2d(64, 64, 3, s=2, p=1) → SiLU → Linear(64·20, d)`
(Module 6's `ConvSubsample`, weight-compatible); `out_length` is eq. 1's ceil-halving; when
`lengths` is given, `_mask` zeroes frames at or beyond each row's length before `conv1` and
`conv1`'s outputs at or beyond $\lceil \ell / 2 \rceil$ before `conv2`.
`AudioEncoder.forward(mels, lengths) → (tokens (B, T', d), out_lengths)`: stem → Module 6
`Block`s with `padding_mask(out_lengths, T')` (eq. 3) → `RMSNorm` → `Linear(d_a, d)`.
`load_asr(state_dict)` copies everything but the projector from a Module 6 `ASRModel`
(`subsample.*` → `stem.*`) and raises on a shape mismatch.

> **Problem (audio_encoder): A Whisper-style encoder that transfers (3 + 2 points)**
>
> (a) Implement `audio_token_count`, `AudioStem.out_length`, `AudioStem._mask`, `AudioStem.forward`,
> `AudioEncoder.forward` and `AudioEncoder.load_asr` (3 points). **Deliverable:** code in
> `nano_everything/omni/skeleton.py` passing
> ```bash
> OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py -k "log_mel or audio_stem or audio_encoder"
> ```
> `test_audio_stem_is_module6_conv_subsample_plus_masking` is exact: with the same weights your
> stem must equal Module 6's `ConvSubsample`. `test_audio_encoder_shapes_padding_invariance_and_bidirectional`
> encodes a 37-frame clip alone and inside a batch padded to 97 frames with a non-zero padding
> value and requires identical outputs on its 10 valid frames to 1e-5: 37 is not a multiple of 4,
> so the stem's last frame straddles the padding, and a convolution's bias turns zero padding
> into non-zero features unless you mask inside the stem. The same test checks that a change in
> the last frames changes the first outputs (bidirectional). `test_audio_encoder_loads_module6_asr`
> requires that, after `load_asr`, your encoder's features before the projector equal the ASR
> model's features before its CTC head to 1e-6.
>
> (b) *Written: tokens per second of speech at Whisper, Qwen2.5-Omni and Qwen3-Omni shapes*
> (2 points). Take as given: 16 kHz audio, a 10 ms hop (100 mel frames per second); Whisper's
> stem has one stride-1 and one stride-2 convolution and a 30 s input window; Qwen2-Audio and
> Qwen2.5-Omni add a stride-2 average pool after Whisper-large-v3's encoder; Qwen3-Omni's AuT
> downsamples the mel frames $8\times$; Qwen2.5-Omni trains with sequences of 8,192 tokens and,
> in its last stage, 32,768; its ViT uses 14-px patches and a $2 \times 2$ merger. Compute (i)
> the encoder positions of Whisper's 30 s window; (ii) the LM tokens that 30 s of speech cost
> at 50, 25 and 12.5 Hz; (iii) the minutes of speech alone that fit an 8,192- and a
> 32,768-token sequence at 25 Hz and at 12.5 Hz; (iv) at this module's shapes (eq. 1), the tokens
> of a 10 s clip and the seconds of speech that cost the same as one 224-px picture (64 tokens),
> and at Qwen2.5-Omni's shapes the tokens of one $448 \times 448$ image and the seconds of speech
> it equals. Round to two significant figures where the result is not an integer.
> **Deliverable:** a table with one row per quantity (ten rows) and one sentence on what
> halving the token rate buys and costs.

**Notice.** The token rate is the cost model of the whole system. At 25 Hz, 2.56 s of speech
costs as much context as one 224-px image (64 tokens) and a 10 s utterance costs 251 tokens,
almost the base LM's entire training context, which is why §3 lengthens the rotary table.
Whisper runs at 50 Hz, Qwen2.5-Omni at 25, Qwen3-Omni at 12.5, Mimi at 12.5: each halving is a
$2\times$ saving in the LM for a loss in temporal resolution that has to be measured, not
assumed. When a model card lists "audio tokens per second", eq. 1 is the number it is
reporting, and the padding test is the one that keeps that number honest in a batch: an
encoder that leaks padding into its last frame will score differently depending on the
longest clip it was batched with.

---

## §2 Audio and images in one token stream

**Background.** The LM sees a clip the way it sees an image in Module 2
(`modules/02_vlm/README.md`): a run of placeholder tokens between two boundary tokens,
overwritten at the embedding layer with the encoder's output.

```
<|audio_start|> <|audio_pad|> × 112 <|audio_end|> <|vision_start|> <|image_pad|> × 64 <|vision_end|> does the speech match the picture? yes <|endoftext|>
```

Qwen2-Audio and Qwen2.5-Omni call these `<|audio_bos|> <|AUDIO|> <|audio_eos|>` [1, 2]; the
vision triple is Module 2's, that is Qwen2.5-VL's `<|vision_start|> <|image_pad|> <|vision_end|>`
(Qwen2.5-Omni's tokenizer renames them `<|vision_bos|> <|IMAGE|> <|vision_eos|>`). Six rows are appended to the embedding table and the output head
by Module 2's `extend_vocab`, so the text checkpoint's logits over the old vocabulary are
untouched. With $E$ the embedding table, $a_{b,r}$ the $r$-th valid audio token of row $b$ and
$v_{b,s}$ its $s$-th merged image token, the input to the first block at position $t$ is

```math
e_{b,t} =
\begin{cases}
a_{b,\, r_b(t)} & y_{b,t} = \texttt{<|audio\textunderscore pad|>} \\
v_{b,\, s_b(t)} & y_{b,t} = \texttt{<|image\textunderscore pad|>} \\
E[y_{b,t}] & \text{otherwise},
\end{cases}
\qquad (4)
```

where $r_b(t)$ and $s_b(t)$ are the rank of position $t$ among row $b$'s pads of that kind, so
the $r$-th audio pad of a row receives the $r$-th valid encoder frame. The loss covers the
target and the final eos only:

```math
\mathcal{L} = -\frac{1}{\lvert \mathcal{T} \rvert} \sum_{(b,t) \in \mathcal{T}} \log p_\theta\big(y_{b,t+1} \mid e_{b, \le t}\big),
\qquad \mathcal{T} = \{(b, t) : \text{label}_{b,t+1} \neq \texttt{IGNORE\textunderscore INDEX}\}.
\qquad (5)
```

The one new difficulty is that audio runs are **ragged**: clips in a batch have different
lengths, so each row has a different number of `<|audio_pad|>` tokens, and the encoder's
output is padded to the longest clip. The scatter has to take the first $\ell'_b$ frames of
row $b$ and nothing else, which is what the rank $r_b(t)$ in eq. 4 says.

**Spec.** `OmniConfig` fixes the six ids (`vision_start, image_pad, vision_end, audio_start, audio_pad, audio_end`
= `base_vocab + 0..5`). `build_prefix(cfg, prompt_ids, n_audio, n_image)` lays out
`[audio block][image block] prompt`, omitting a block whose count is 0;
`build_omni_example` appends `target + eos` with `IGNORE_INDEX` labels over the prefix (eq. 5).
`scatter_audio_embeds(x, input_ids, audio (B, T', d), lengths, pad_id)` is eq. 4's audio case: a
pure function that asserts the pad count of each row equals its length, gathers the valid
frames row-major and `masked_scatter`s them.

> **Problem (interleave): Boundary tokens, labels and the ragged scatter (2 + 1 points)**
>
> (a) Implement `build_prefix`, `build_omni_example` and `scatter_audio_embeds` (2 points).
> **Deliverable:** code passing
> ```bash
> OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py -k "special_ids or build_omni_example or scatter_audio"
> ```
> `test_build_omni_example_layout_and_labels` is exact on the id lists and on the labels
> (thirteen `IGNORE_INDEX` then the target and eos); `test_scatter_audio_embeds_variable_lengths_in_order`
> scatters a 3-frame and a 2-frame row from a `(2, 4, 3)` encoder output, checks the input is
> not modified, and expects an `AssertionError` when a row's pad count disagrees with its length.
>
> (b) *Written: the context budget of one example* (1 point). Use the accounting table of
> Setup (25 tokens per second of speech, 2 boundary tokens per modality, 64 tokens per 224-px
> picture, a 10-token matching prompt, a one-token answer plus eos) and the base LM's 256-token
> rotary table. How many tokens does a matching example with the longest LJSpeech clip
> (10.09 s, 1,010 frames) cost, and how many seconds of speech can the extended 1,024-row table
> hold alongside one picture, the matching prompt and the answer? Then say in one sentence why
> the 1,024-row table is safe for *any* 1,024-token sequence of text, audio and images (the
> three kinds this module's data contains) although TMRoPE (§3) assigns positions that are not
> the token index, and name the segment kind for which this argument fails. **Deliverable:** the
> two numbers with the arithmetic and the sentence.

**Notice.** Prompts here are plain strings (`transcribe:`, `caption:`,
`does the speech match the picture?`) because the base LM has never seen an instruction; they
are nothing more than three distinct contexts that the fine-tuning associates with three
outputs. In a real Thinker the same role is played by the chat template
(`<|im_start|>user … <|im_end|>`), and the boundary tokens sit inside the user turn. The
mechanism, special ids, scatter and masked loss, is identical; only the vocabulary of prompts
grows. Note also what eq. 5 excludes: the model is never asked to predict an audio or image
pad, so the encoders are trained only through the gradient that flows back from the text
tokens after them.

---

## §3 TMRoPE: one clock for every modality

**Background.** RoPE [6] rotates each pair $k$ of a query or key by an angle proportional to
its position, $\theta_k p$. Module 2's M-RoPE [5] gives every token three position ids
(temporal, height, width) and splits the rotary pairs among them: at $d_h = 32$ there are 16
pairs, 4 for the temporal stream and 6 each for height and width. For images the temporal id
is constant and the spatial ids are the merged-grid coordinates; for text all three advance
together, so M-RoPE on text is ordinary RoPE. Qwen2.5-Omni's **Time-aligned Multimodal RoPE**
[1] fixes what the temporal id *means*: one id is 40 ms of wall-clock time. With the running
counter $c$,

```math
\begin{aligned}
p(\text{text token}) &= (c,\; c,\; c), \qquad c \leftarrow c + 1, \\
p(\text{audio token } i) &= (c + i,\; c + i,\; c + i), \\
p(\text{image token } j) &= \big(c,\; c + \lfloor j / m_w \rfloor,\; c + (j \bmod m_w)\big),
\end{aligned}
\qquad (6)
```

```math
\begin{aligned}
p(\text{frame } k \text{ at } f \text{ fps, token } j) &= \Big(c + \big\lfloor 25\, k / f \big\rfloor,\; c + \lfloor j / m_w \rfloor,\; c + (j \bmod m_w)\Big), \\
c &\leftarrow \max(\text{ids used so far}) + 1 \quad \text{after every block}.
\end{aligned}
\qquad (7)
```

An audio token advances the clock by one; a video frame sampled at $f$ frames per second sits
at the id of its wall-clock time; an image is a single instant; text continues from the maximum
id used so far plus one. When a video comes with its soundtrack, frames and audio tokens are
interleaved in 2-second chunks (video first, then audio) and both are positioned from the same
starting $c$, so an audio token and a video frame that happen at the same moment carry the
same temporal id, whatever order they appear in the sequence (Figure 1b). This is exactly
`get_rope_index` in the Qwen2.5-Omni Thinker (`position_id_per_seconds = 25`,
`seconds_per_chunk = 2`), and the paper's rule that "one temporal ID corresponds to 40 ms"
with video frames placed "based on the actual time corresponding to each frame" [1].

Why does the id of a frame matter to attention at all? Because RoPE makes the score depend on
the *difference* of positions. For a pair $k$ with angle $\theta_k$, rotating the query by
$\theta_k p$ and the key by $\theta_k p'$ gives $`(R(\theta_k p)\, q_k) \cdot (R(\theta_k p')\, k_k) = q_k \cdot R(\theta_k (p' - p))\, k_k`$,
and with the pairs split into the three sections $S_t, S_h, S_w$ of M-RoPE the whole score is

```math
s(q_p, k_{p'}) = \sum_{\sigma \in \{t, h, w\}} \; \sum_{k \in S_\sigma} q_k \cdot R\big(\theta_k\, (p'_\sigma - p_\sigma)\big)\, k_k ,
\qquad (8)
```

a function of the three per-stream offsets only. TMRoPE therefore puts a sound and the frame
it belongs to at temporal offset zero, and leaves the spatial offsets to say *where* in the
frame; sequential numbering would make the same offset depend on how many image tokens sit
between them. The written part (c) asks you to derive this.

**Spec.** `Segment(kind, n, grid, frames, fps)` describes a run: `text`, `image`, `audio`,
`video`, or `av` (video with audio). `av_chunk_layout(n_audio, frames, fps)` returns the
interleaving order as `[("video", k) | ("audio", i), …]`. `tmrope_position_ids(segments) → (3, T)`
implements eqs. 6 and 7. `segments_from_ids(input_ids, cfg, image_grids)` reads a token stream
back into text / image / audio segments (runs of `<|audio_pad|>` give the audio length; the
merged grids come from the caller), and `get_tmrope_position_ids` composes the two.
`extend_rope(lm, max_positions)` gives every LM layer a rotary table with at least that many
rows: RoPE has no weights, so the first 256 rows equal the old ones and the LM's output on any
256-token input is unchanged.

> **Problem (tmrope): Time-aligned multimodal positions (3 + 3 points)**
>
> (a) Implement `av_chunk_layout`, `tmrope_position_ids`, `segments_from_ids`,
> `get_tmrope_position_ids` and `extend_rope` (3 points). **Deliverable:** code passing
> ```bash
> OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py -k "tmrope or av_chunk or extend_rope"
> ```
> `test_tmrope_image_matches_module2_mrope_exactly` is an exact oracle: an image-only sequence
> must reproduce Module 2's `get_mrope_position_ids` for four grids.
> `test_tmrope_mixed_audio_image_text_counter` is Figure 1a as three integer lists.
> `test_tmrope_video_frame_and_audio_token_at_same_time_share_temporal_id` builds a video with
> audio at 5 fps and at 25 fps and checks, frame by frame, that the frame's temporal id equals
> the id of the audio token that starts at the same instant, that the frame's spatial ids are
> its grid coordinates, and that the text afterwards resumes from max + 1.
> `test_extend_rope_keeps_old_rows_and_lm_output` compares the first rows of the new table to
> the old to 1e-6 and the LM's output before and after.
>
> (b) *Written: position bookkeeping for a clip with video* (1 point). A sequence holds 3 text
> tokens, then a 4 s video with its soundtrack (audio at 25 tokens per second; video at 5 fps,
> each frame a $2 \times 2$ merged grid), then 2 text tokens; chunks are 2 s, video first. Give:
> the number of tokens in the sequence; the order of blocks in the first chunk; the temporal id
> of frame $k$ and of audio token $i$ (eqs. 6 and 7); the id at which the final text resumes; and,
> for frame 10 and audio token 50 (both at 2.0 s), their distance in sequence positions and in
> temporal ids. **Deliverable:** the six quantities with the arithmetic.
>
> (c) *Written: why synchronous tokens get the same temporal id* (2 points). Starting from the
> rotation of one pair, $R(\alpha)$ with $`R(\alpha)^{\!\top} R(\beta) = R(\beta - \alpha)`$, derive
> eq. 8 for M-RoPE's three sections, and conclude: (i) what the temporal offset between an audio
> token and the frame recorded at the same instant is under TMRoPE, independent of the chunk
> layout; (ii) what it would be under ordinary sequential positions for the sequence of part (b),
> and how that number changes if the frames were $16 \times 16$ grids instead of $2 \times 2$.
> **Deliverable:** a derivation of at most ten lines and the two numbers.

**Notice.** Position ids are a semantic choice, and this one makes time *absolute*: a video
sampled at 2 fps and the same video at 8 fps place frame $k$ at the same id, so a model trained
at one rate reads another without retraining, and a question such as "what was said when the
door opened" is answerable by attention over near-equal temporal ids. Numbering tokens
sequentially would make the distance between a sound and the frame it belongs to depend on
how many image tokens sit between them (eq. 8 with $p'_t - p_t$ equal to the sequence gap). The
same choice is why Qwen2.5-VL moved from per-frame ids to absolute-time ids for video [4], and
why Qwen3-Omni could drop the 2-second chunks altogether and align streams by their temporal ids
alone [9]. Note what TMRoPE does *not* do: it does not change attention, the mask, or a single
weight; the LM learns the meaning of the three offsets from data, which is why the forgetting
guard of §4 (text ids are the same on all three streams) holds before any training.

---

## §4 The omni forward, loss, and generation

**Background.** The Thinker is the base LM with two things changed on the way in: the
embeddings at the pad positions (eq. 4) and the rotation (eqs. 6 to 8). Everything else is the
LM's own weights, so the forward runs the LM's blocks from the outside with an external table
of cosines and sines, `cos, sin = mrope(position_ids)` of shape $(B, T, d_h / 2)$:

```math
\begin{aligned}
h^{(0)} &= e, \\
\tilde h^{(l)} &= h^{(l)} + \mathrm{Attn}_l\big(\mathrm{RMSNorm}_1(h^{(l)});\; \cos, \sin\big), \\
h^{(l+1)} &= \tilde h^{(l)} + \mathrm{FFN}_l\big(\mathrm{RMSNorm}_2(\tilde h^{(l)})\big), \\
\text{logits} &= W_{\text{head}} \mathrm{RMSNorm}(h^{(L)}),
\end{aligned}
\qquad (9)
```

with a causal mask and the rotation applied to $q$ and $k$ (never $v$). With text-only input all
three position streams equal $\mathrm{arange}(T)$, every column of the table comes from
the same row, and eq. 9 is `TransformerLM.forward` to float precision. That is the key test of
the module. A yes/no question is answered without decoding, from the two candidate
log-probabilities at each row's own last prefix position $\ell_b - 1$ (rows are right-padded):

```math
P(\text{yes} \mid \text{speech}, \text{picture}) = \frac{e^{\log p_{\ell_b - 1}(\texttt{yes})}}{e^{\log p_{\ell_b - 1}(\texttt{yes})} + e^{\log p_{\ell_b - 1}(\texttt{no})}}
= \sigma\big( \log p(\texttt{yes}) - \log p(\texttt{no}) \big),
\qquad (10)
```

which is what every `P(yes)` in §6 and Try it reports. Generation after ragged prefixes is a
buffer padded with eos and one full forward per step; Module 1 (`modules/01_engine/README.md`)
has the KV cache that makes this cheap, and the written part asks what it would save.

**Spec.** `OmniModel.forward(input_ids, patches, grid, mels, mel_lengths, position_ids)`:
embed; scatter image features (Module 2's ViT and merger, `encode_images`) at `<|image_pad|>`;
normalise the raw log-mels with the stored per-bin statistics (`encode_audio`), encode, and
scatter at `<|audio_pad|>`; TMRoPE ids per row (`position_ids_for`); the LM's blocks with the
external `cos, sin` tables and a causal mask (`_attention`, eq. 9); `lm_head(ln_final(x))`.
`loss` is eq. 5. `answer_logprobs(input_ids, prefix_lengths, candidate_ids, …) → (B, K)` reads
each row's logits at its own last prefix position and returns the log-probabilities of the
candidates (eq. 10). `generate(input_ids, prefix_lengths, …)` decodes after ragged prefixes: a
buffer padded with eos, position ids computed once (every later slot is a text token, so its
ids are `max + 1, max + 2, …` whatever gets written there), one full forward per step, the
logits read at each row's current end, greedy or nucleus sampling, eos stripped.

> **Problem (omni_model): The Thinker's forward, loss and decoding (3 + 1 points)**
>
> (a) Implement `OmniModel.encode_audio`, `OmniModel._attention`, `OmniModel.forward`,
> `OmniModel.loss`, `OmniModel.answer_logprobs` and `OmniModel.generate` (3 points).
> **Deliverable:** code passing
> ```bash
> OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py -k "omni_text_only or omni_forward or loss_ignores or answer_logprobs or generate or overfit"
> ```
> `test_omni_text_only_matches_plain_lm_exactly` is the key test: with no audio and no image,
> the omni forward equals `TransformerLM.forward` to 1e-5.
> `test_omni_forward_shapes_and_modality_dependence` checks that audio changes the logits after
> `<|audio_start|>` and not at it, that the image changes the logits after `<|vision_start|>`
> and not at or before it, that a short clip padded inside a batch gives the same logits as the clip
> alone, and that audio-only and image-only sequences work.
> `test_loss_ignores_prefix_positions` writes eq. 5 out by hand for one example.
> `test_generate_handles_ragged_prefixes_and_strips_eos` requires that a row decoded alone
> equals the same row inside a ragged batch. `test_overfit_tiny_batch_on_gpu` (skipped without
> CUDA) fits four audio + image examples in 150 steps and decodes them back.
>
> (b) *Written: what the no-cache decoder costs* (1 point). `generate` runs a full forward over
> the buffer at every step. For a prefix of $P = 329$ tokens (a 10 s clip, a picture and the
> matching prompt: the 331-token example of Setup without its answer and eos) and $n$ new tokens, count the token-forwards (tokens passed through the LM,
> summed over steps) of this loop and of a KV-cache decoder that processes the prefix once and
> then one token per step, for $n = 20$ and $n = 60$ (the eval cap). **Deliverable:** the four
> numbers, the ratio for each $n$, and one sentence on why this module gets away without a cache.

**Notice.** The text-only exactness test is the invariant every multimodal recipe starts
from: before any training step, the checkpoint's behaviour on text is untouched. It is also
the test that lets §5 attribute every later change in text perplexity to the data mixture
and nothing else. Two details make it hold. `extend_vocab` initialises the six new rows as the
mean of the old ones plus noise and never touches the old rows, so old-vocabulary logits are
unchanged; and `extend_rope` builds a longer table from the same $\theta$, so the first 256 rows
are the old rows to float precision. Had either been "re-initialised to be safe", the guard
would fail silently and the stage-A loss curves of §5 would start from a model that had already
forgotten.

---

## §5 Training

**Data: what is real and what is not.** Everything the model is trained and evaluated on is
real recorded speech, real photographs and human captions:

| Task | Source | Train / held-out |
|---|---|---|
| `transcribe:` | LJSpeech [11] (Module 6's features: 13,100 clips, one speaker, book text) | 12,596 / 504 (Module 6's split) |
| `transcribe:` | Flickr 8k Audio Caption Corpus [7]: 40,000 spoken captions, 183 crowd speakers | 30,000 / 5,000 (Hodosh et al. test images) |
| `caption:` | COCO 2017 captions [12] (Module 2's prepared data) | 118k images / 5,000 val |
| `does the speech match the picture?` | Flickr8k image + a spoken caption of it (yes) or of a random other image (no) | pairs drawn from 6,000 / 1,000 images |
| `does the text match the picture?` | the same, with the caption typed instead of spoken (the control of §6) | same |
| text replay | TinyStories [13] (Module 3's stream, `modules/03_dlm/README.md`) | — |
| expert-judged pairs | Hodosh et al.'s `ExpertAnnotations.txt` [8]: 5,822 (image, caption) pairs from retrieval, each scored 1–4 by three experts; the caption's recording is in the audio corpus | evaluation only |

The only thing constructed is the pairing for the matching task; the pairs are real images
and real recordings, and the hardest evaluation pairs were chosen and labelled by people.

```bash
# Flickr8k: images + captions (Hodosh et al. 2013) and the spoken captions (Harwath & Glass 2015) → data/omni/raw/
#   flickr8k/     ← Flickr8k_Dataset.zip + Flickr8k_text.zip  (the Flickr8k request form, or the widely used jbrownlee/Datasets mirror)
#   flickr_audio/ ← flickr_audio.tar.gz (4.4 GB) from sls.csail.mit.edu/downloads/flickraudio
python -m nano_everything.omni.train prep          # 1 min on a GPU: 8,091 images → memmap, 40,000 clips → 46 h of log-mels
```

**Model.** LM: the base TinyStories checkpoint (22.7M parameters after the six new rows),
rotary table extended to 1,024 positions. Vision: Module 2's ViT (10.8M) and merger (3.1M),
**initialised from Module 2's released VLM**. Audio: Module 6's stem and 8 blocks of width 384
(19.6M with the fresh 0.2M projector), **initialised from Module 6's released ASR encoder**, mel
statistics from the same checkpoint. This is Qwen2.5-Omni's initialisation (LLM from Qwen2.5,
vision from Qwen2.5-VL, audio from Whisper-large-v3) [1] at our scale. Total 56.3M parameters.
The training objective is eq. 5 on every task, mixed by sampling the task of each step:

```math
\mathbb{E}[\mathcal{L}] = \sum_{\tau} w_\tau \, \mathcal{L}_\tau, \qquad
\sum_\tau w_\tau = 1, \qquad
\tau \in \{\text{lj}, \text{f8k\textunderscore asr}, \text{coco}, \text{match}, \text{match\textunderscore text}, \text{text}\}.
\qquad (11)
```

**Stage A: alignment (LM frozen).** Only the encoders and projectors train: audio → text on
LJSpeech and Flickr8k, image → text on COCO. The LM cannot drift; the encoders learn to speak
its embedding language. 3,000 steps, encoder lr 5e-4 cosine, batches of 48 clips or 128
images, SpecAugment on audio and random crop/flip on images.

```bash
python -m nano_everything.omni.train train --stage A --out stageA --steps 3000 --warmup 200 --lr 5e-4 \
    --batch-audio 48 --batch-image 128                                              # 10 min on one H200
```

**Stage B: joint fine-tuning with text replay.** Everything trains (encoders and LM both at
3e-4, cosine to 3e-5), on the full mixture of eq. 11: LJSpeech 0.2, Flickr8k transcription 0.15,
COCO 0.2, matching 0.2, typed matching 0.05, **text-only TinyStories 0.2**. Module 2 showed that
without the text fraction the LM forgets how to write within a few thousand steps.

```bash
python -m nano_everything.omni.train train --stage B --out stageB --init-ckpt data/omni/runs/stageA/final.pt \
    --steps 24000 --warmup 300 --lr 3e-4 --lr-lm 3e-4 --mix lj=0.2 f8k_asr=0.15 coco=0.2 match=0.2 match_text=0.05 text=0.2 \
    --batch-audio 48 --batch-image 160 --batch-match 64                                               # 50 min
python -m nano_everything.omni.train eval --ckpt data/omni/runs/stageB/final.pt                            # 1 min
```

**What the curves look like.** Stage A: the COCO loss starts at 5.7 (the merger arrives
speaking Module 2's LM, not this one), is at 3.5 by step 500 and settles at 3.28; over the
same stretch the LJSpeech loss falls from 5.3 to 3.9 and the Flickr8k one from 4.8 to 3.5.
The frozen TinyStories LM cannot transcribe, but the encoder has learned to push content into
it: on the 504 held-out LJSpeech clips the stage A checkpoint's loss (eq. 5) is 4.0 nats per
target token with the clip, 8.2 when every frame is replaced by the training set's per-bin mean
(the stored `mel_mean`, so the encoder sees zeros after normalisation), 7.7 with the clip's own
per-bin mean and 7.2 with all-zero log-mels; the released checkpoint scores 0.37 against 6.2.
Stage B: the audio losses collapse within 2,000 steps of unfreezing (LJSpeech 1.8 at step
1,000 → 0.99 at 2,000 → 0.52 at 4,000 → 0.14 at the end; Flickr8k 0.22), the matching loss
goes from 0.38 at step 1,000 to 0.09, COCO drifts from 2.68 to 2.17, and the text-replay loss *rises* from 1.40
to a peak of 1.71 around step 10,000 and recovers to 1.63 as the learning rate decays. That
rise is the forgetting the replay is there to bound.
Wall clock on one H200: stage A 10 min, stage B 50 min, `eval` 71 s. The whole recipe is
about one GPU-hour; the development runs behind this handout took about 2.6.

> **Problem (train_and_evaluate): Train both stages and evaluate (3 points)**
>
> Pass the GPU test first, then run both stages (or your own recipe) and `eval`.
> **Deliverable:** code passing
> ```bash
> OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py -k "match_accuracy or overfit"
> ```
> (`match_accuracy` is the §6 metric, `test_overfit_tiny_batch_on_gpu` the end-to-end fit; the
> overfit test is shared with Problem (omni_model) and is skipped without CUDA, so on a CPU-only
> machine this filter grades `test_match_accuracy` alone and the fit is checked by your run), plus
> `eval.json`, a `modules/10_omni/samples.md` of held-out examples (`play --demo N --samples-md`),
> and a paragraph on what each path gets right and wrong, with your numbers against the §6 table.

**Notice: the first recipe memorised the transcripts instead of listening.** The run that
preceded this one used a Whisper-style `Conv1d` stem (so only the Transformer blocks could be
copied from Module 6) and a cautious LM learning rate of 8e-5, Module 2's value. After 24,000
steps its LJSpeech *training* loss was still 1.9 (the released run reaches 0.14); it transcribed
a clip about printing as *"president and mrs kennedy went to the spot where the presidential
party…"*, fluent LJSpeech-style text recalled from the training set, for a WER of 1.04, while its
captions (BLEU-1 0.611) and even its matching accuracy (0.61) looked healthy. The audio was
being used a little (0.61 against 0.48 and 0.50 for its two swapped-modality controls), and
memorising 12,600 transcripts was simply the cheaper way to lower the training loss. Two
changes fixed it: copying the *whole* Module 6 encoder (stem included) so the LM
starts from features that already linearly decode to characters, and letting the LM move
(3e-4). A 2,500-step audio-only probe went from WER 1.04 to 0.185 with those two changes alone.
A shortcut that the loss cannot see is the characteristic failure of multi-task multimodal
training, and the only instrument that catches it is a held-out metric per modality.

**Notice: an auxiliary CTC loss helps a little and is not in the real recipe.** Keeping
Module 6's CTC head on the encoder and adding `0.5 × ctc_loss` (`--ctc-weight 0.5`) to the
same 2,500-step probe gave WER 0.174 vs 0.185 on LJSpeech and 0.128 vs 0.153 on Flickr8k. The
released model does not use it: Qwen2-Audio and Qwen2.5-Omni rely on the strength of the
pretrained encoder instead, and once the LM is allowed to learn, so can we. The option is
there to measure.

---

## §6 Results: three abilities, one checkpoint

All numbers are from the released checkpoint (`eval.json` next to it), greedy decoding,
on data the model never saw. The frozen-LM stage A checkpoint and the memorising first attempt
are shown for contrast; Module 6's ASR and Module 2's released VLM are the single-modality
references the omni model has to match.

**Hear: transcription (WER, lower is better).**

| Model | LJSpeech, 504 held-out clips | CER | Flickr8k spoken captions, 1,000 test clips, 183 speakers |
|---|---|---|---|
| Module 6 ASR (CTC, 19.4M, this encoder's initialisation) | **0.057** | 0.013 | — |
| stage A only (LM frozen; 200 / 300 clips) | 0.92 | 0.68 | 0.92 |
| first attempt (Conv1d stem, LM lr 8e-5) | 1.04 | 0.76 | 0.99 |
| **released (stage A + B)** | **0.087** | 0.044 | **0.102** |

The LM decoder is 3 WER points behind the CTC head it was initialised from, on the same
24 hours of speech, with a decoder that has to learn to read the encoder and to spell, and
it transfers to 183 unseen crowd speakers at 10%. Typical errors are spellings of rare words
("*showing books*" for *showy*, "*long primber*", "*shower*" for *Schoeffer*) and a stutter
on long clips ("*from most if most if most if*"); the Flickr8k errors are acoustic
("*raping*" for *romping*, "*hiking a gas station*" for *high kicking as water flies*).

**See: captioning (COCO val2017, 5,000 images, word BLEU against 5 references).**

| Model | BLEU-1 | BLEU-4 | distinct captions |
|---|---|---|---|
| Module 2 run A (text LM + from-scratch ViT, 20k steps) | 0.560 | 0.161 | 0.77 |
| Module 2 released VLM (this ViT's initialisation) | 0.616 | 0.208 | 0.69 |
| stage A only (LM frozen, 1,000 images) | 0.585 | 0.162 | 0.79 |
| first attempt | 0.611 | 0.198 | 0.58 |
| **released** | **0.613** | **0.203** | 0.55 |

Captioning is where the omni model has the least to learn: the ViT and merger arrive
trained, and the frozen-LM stage already matches Module 2's run A. The joint model equals the
released VLM on BLEU with less diverse output (0.55 vs 0.69 distinct): one fifth of its steps
are captions, and a quarter of Module 2's compute buys the same score but a narrower set of
templates.

**Hear and see: does the spoken caption describe the picture?** 1,999 balanced test pairs
(Flickr8k test images, a spoken caption of the image or of a random other test image), decided
by eq. 10.

| Input | Accuracy | AUC |
|---|---|---|
| chance | 0.500 | 0.500 |
| speech + a **random other** picture (audio-only control) | 0.508 | — |
| **random other** speech + the picture (image-only control) | 0.505 | — |
| **speech + picture (released model)** | **0.804** | **0.915** |
| the caption **typed** + picture (same model, text control) | 0.823 | 0.918 |
| first attempt, speech + picture | 0.610 | 0.641 |
| first attempt, typed | 0.838 | — |

Both single-modality controls sit at chance: the task cannot be solved from either input,
and the model solves it from both. The typed-caption control is the ceiling the audio path
has to reach, the same words with the recogniser taken out of the loop, and the released
model is 2 points below it (the first attempt, which could not hear, was 23 points below
its own typed ceiling: the matching accuracy is a second, independent WER).

**Human-judged pairs.** Hodosh et al.'s experts scored 5,822 (test image, caption) pairs
that a retrieval system had proposed, 1–4 [8]. Taking the 593 pairs all three experts scored ≥ 3
as *yes* and an equal number scored ≤ 2 as *no* gives a balanced set whose negatives are
*plausible* captions of similar scenes (and 436 of the 593 positives are captions written
for a *different* image that happens to fit). Spoken: accuracy **0.782**, AUC 0.855; typed:
0.778. Harder than random negatives by 2 points, and the gap between spoken and typed
closes: when the decision is about meaning rather than wording, the recogniser's errors stop
mattering.

**Text.** TinyStories perplexity 4.75 (base LM 3.57; Module 2's text-replay run B 4.82, its
released VLM 4.16).
The LM still writes stories; the cost of a 3e-4 learning rate on the LM for 24,000 multimodal
steps, with one step in five text-only, is 1.2 points of perplexity.

**What is real and what is synthetic.** Every input is a real recording or photograph with a
human caption; the only constructed thing is which picture a recording is paired with in the
random-negative matching set, and the expert-judged set removes even that.

**Notice.** Read the three tables as one experiment on *attribution*. The transcription table
says how much of the single-modality skill survives the move into a shared LM (3 WER points
on LJSpeech, at the cost of a decoder that must learn to spell); the captioning table says a
pretrained encoder plus a frozen-LM stage is already most of the way; and the matching table
is the only place where the joint model does something neither reference can. The controls
are what make the last claim a measurement rather than a story: without the swapped-modality
rows at chance, 0.804 could be a picture-only prior over "yes"; without the typed ceiling,
there would be no way to tell a hearing problem from a reasoning one. Every multimodal result
you will read should come with the same two controls, and most do not.

---

## Try it

The released checkpoint is at `data/omni/ckpt/final.pt`; `play` defaults to it
(`bash scripts/download_checkpoints.sh omni` fetches it). CPU is fine: a few seconds per
example. The outputs below are pasted from real runs; data paths are shown with `$NANO_DATA`.

```bash
# three held-out examples of each kind (LJSpeech, COCO, Flickr8k pairs), truth printed next to each
python -m nano_everything.omni.play --demo 3

# speech → text (any wav/flac/ogg, any sample rate)
python -m nano_everything.omni.play --audio data/speech/LJSpeech-1.1/wavs/LJ001-0053.wav

# picture → caption
python -m nano_everything.omni.play --image data/vlm/raw/val2017/000000039769.jpg

# speech + picture: transcript, caption, and the yes/no question; writes a PNG of the mel, picture and answers
python -m nano_everything.omni.play --audio data/omni/raw/flickr_audio/wavs/2677656448_6b7e7702af_2.wav \
    --image data/omni/raw/flickr8k/Flicker8k_Dataset/2677656448_6b7e7702af.jpg

# your own prompt after the modalities; --gif renders the animation below; --demo N --samples-md writes modules/10_omni/samples.md
python -m nano_everything.omni.play --audio clip.wav --text "caption:"
```

![a Flickr8k test pair](samples/hear_and_see_surfer.gif)

*Figure 3. A Flickr8k test pair the model never saw: the mel plays and the transcript types in
step with it, then the caption, then the verdict (`--gif`).*

![showcase gallery](samples/showcase_gallery.gif)

*Figure 4. Eight more held-out pairs, four matched and four deliberately mismatched, one after
another: inputs in amber, the three outputs in green with the truth alongside. An objective
filter picked them from 120 candidates (a right and confident verdict, transcript WER ≤ 0.15,
most caption words present in the photo's references); `samples/showcase.md` lists every kept
pair, the pass rate over all 120 (83% of verdicts right, 63 transcripts exact, 10 passing every
criterion) and the worst cases. `python modules/10_omni/make_showcase.py` regenerates it.*

Real output of `--demo 3` (seed 0; the examples are drawn, not selected):

```
=== 3 held-out LJSpeech clips (Module 6's validation split) ===

audio : $NANO_DATA/speech/LJSpeech-1.1/wavs/LJ043-0107.wav  (4.45s → 112 audio tokens)
transcript : upon moving to new orleans on april twenty four nineteen sixty three
  reference: upon moving to new orleans on april twenty four nineteen sixty three

audio : $NANO_DATA/speech/LJSpeech-1.1/wavs/LJ017-0268.wav  (9.11s → 228 audio tokens)
transcript : and they were each kept in an ordinary separate cell of the newly constructed block with the trap or square openings in the cell door
  reference: and they were each kept in an ordinary separate cell of the newly constructed block with the traps or square openings in the cell door

audio : $NANO_DATA/speech/LJSpeech-1.1/wavs/LJ038-0209.wav  (4.24s → 107 audio tokens)
transcript : oswald told his wife that he did not know whether he had hit walker
  reference: oswald told his wife that he did not know whether he had hit walker

=== 3 held-out COCO val2017 images (Module 2's split) ===

image : $NANO_DATA/vlm/raw/val2017/000000398905.jpg  (64 image tokens)
caption    : A woman standing next to a man holding a surfboard.
  reference: A person is sitting at a keyboard near a microphone.

image : $NANO_DATA/vlm/raw/val2017/000000035682.jpg  (64 image tokens)
caption    : A woman sitting at a table with a plate of food.
  reference: Eating a donut makes for a quick and easy breakfast.

image : $NANO_DATA/vlm/raw/val2017/000000243867.jpg  (64 image tokens)
caption    : A white airplane sitting on top of a runway.
  reference: a bus and a car on a city street

=== 3 Flickr8k test pairs: spoken caption + picture (alternating matched / mismatched) ===

audio : $NANO_DATA/omni/raw/flickr_audio/wavs/3655074079_7df3812bc5_3.wav  (3.63s → 91 audio tokens)
image : $NANO_DATA/omni/raw/flickr8k/Flicker8k_Dataset/3655074079_7df3812bc5.jpg  (64 image tokens)
transcript : a painted woman rides a bike in public
  reference: a painted woman rides a bike in public
caption    : A man and woman sitting on a bench with a cell phone.
  reference: A naked cyclist in body paint rides at a fair .
does the speech match the picture?  yes  (P(yes) = 0.93)
  truth    : yes

audio : $NANO_DATA/omni/raw/flickr_audio/wavs/3582742297_1daa29968e_0.wav  (5.57s → 140 audio tokens)
image : $NANO_DATA/omni/raw/flickr8k/Flicker8k_Dataset/2894217628_f1a4153dca.jpg  (64 image tokens)
transcript : a black dog and two brown and white dogs are raping in the mud
  reference: a black dog and two brown and white dogs are romping in the mud
caption    : A baseball player is swinging a bat at a ball.
  reference: A holder and kicker for a football team dressed in orange , white and black play while onlookers behind them watch .
does the speech match the picture?  no  (P(yes) = 0.00)
  truth    : no

audio : $NANO_DATA/omni/raw/flickr_audio/wavs/3064383768_f6838f57da_4.wav  (2.35s → 59 audio tokens)
image : $NANO_DATA/omni/raw/flickr8k/Flicker8k_Dataset/3064383768_f6838f57da.jpg  (64 image tokens)
transcript : the man turns with the wave in his surfboard
  reference: the man turns with the wave on his surfboard
caption    : A man riding a wave on top of a surfboard.
  reference: A man surfing a wave .
does the speech match the picture?  yes  (P(yes) = 0.98)
  truth    : yes
```

Judging it. The three LJSpeech transcripts have one error between them (*trap* for *traps*),
on a speaker the encoder was trained on. The three COCO captions are the weak spot of this
transcript: one is right in kind (a woman at a table with food; the reference says a
donut), one is a scene-type miss that Module 2 also makes (a bus on a city street read as an
airplane on a runway), and one is wrong (a person at a keyboard captioned as a surfer).
The Flickr8k pairs show the three abilities side by side: every transcript is right or
nearly so (*raping* for *romping* is the one acoustic error), the verdicts are right with
confident probabilities, and the captions of the same pictures are wrong twice. The
captioner was trained on COCO only, and Flickr8k's photographs (people and dogs outdoors,
crowd-sourced) are out of its distribution; the matcher was trained on Flickr8k and gets the
same pictures right. One ViT, two heads of the same LM, two different competences: an omni
model shares an encoder, not an understanding, and each task's data decides what it can do.

Real output of the single-file commands:

```
audio : $NANO_DATA/speech/LJSpeech-1.1/wavs/LJ001-0053.wav  (4.58s → 115 audio tokens)
transcript : they must be considered to have ended the age of fine printing in italy
figure: $NANO_DATA/omni/play/LJ001-0053.png

image : $NANO_DATA/vlm/raw/val2017/000000039769.jpg  (64 image tokens)
caption    : A cat laying on a pink blanket on a bed.

audio : $NANO_DATA/omni/raw/flickr_audio/wavs/2677656448_6b7e7702af_2.wav  (3.20s → 81 audio tokens)
image : $NANO_DATA/omni/raw/flickr8k/Flicker8k_Dataset/2677656448_6b7e7702af.jpg  (64 image tokens)
transcript : a dog swims in a pool near a person
caption    : A man in blue shirt and a white tie flying through the air.
does the speech match the picture?  no  (P(yes) = 0.43)
figure: $NANO_DATA/omni/play/2677656448_6b7e7702af_2.png

# the same recording against a different picture (two dancers in costume):
transcript : a dog swims in a pool near a person
caption    : A woman holding a hot dog in a bun.
does the speech match the picture?  no  (P(yes) = 0.00)

# audio only, with the caption prompt:
audio : $NANO_DATA/speech/LJSpeech-1.1/wavs/LJ001-0053.wav  (4.58s → 115 audio tokens)
prompt: caption:
output: they must be considered to have ended the age of fine printing in italy
```

The LJSpeech clip is Module 6's own example and comes out exactly, as it did there. The two
cats on a pink couch (Module 2's example) become one cat on a pink blanket. The dog in the pool
is a **failure case we did not select away**: the transcript is perfect, but the model says
*no* at P(yes) = 0.43 to its own picture, a small dog in blue water that the captioner reads
as a man flying through the air, while it says *no* at 0.00 to the mismatched pair. The
verdict is a margin (eq. 10), and this is what a near miss looks like: the recognised words are
right, the visual side is uncertain, and the answer lands on the wrong side of 0.5 by a little.
Finally, the audio-only clip with the prompt `caption:` is transcribed anyway: with one
modality present, the model has learned that the modality, not the prompt, decides the task
(every audio-only example it saw was a transcription). Three prompts are not an instruction
set; a Thinker's chat-template training is what makes the text decide.

`modules/10_omni/samples.md` has twelve more held-out examples drawn with a different seed, with
audio and pictures you can open; its GIF is a false negative (a girl in a fountain, P(yes) =
0.34), kept deliberately.

Things to try. `--temperature 0.7 --seed 1` for sampled captions; a clip of your own voice
through `--audio` (any sample rate; the one speaker of LJSpeech and the 183 of Flickr8k are
all the model has ever heard, so a new voice and a new microphone are out of distribution and
the errors you get are the ones to look at); `--audio clip.wav --image photo.jpg --text "caption:"`
to see which modality wins when the prompt and the inputs disagree.

---

## Appendix A: how this maps to the real system

Named systems: Qwen2.5-Omni (Xu et al. 2025) [1] is the reference design; Qwen2-Audio [2] for
the encoder-into-LLM path, Whisper [3] for the front end, Qwen2.5-VL [4] and Qwen2-VL [5] for
the vision side and M-RoPE, Qwen3-Omni [9] for what changed next. Verdicts: SAME = the
mechanism matches up to scale; SIMPLIFIED = same mechanism, a real-system detail dropped (what
the real one is); OMITTED = the real system has a component with no counterpart here (why).

| Component | This module (`omni/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Data | LJSpeech + Flickr8k spoken captions (46 h), COCO, TinyStories replay | Qwen2.5-Omni's second pre-training phase: 800 billion tokens of image- and video-related data, 300 billion of audio-related data, 100 billion of video-with-audio data, plus text | SIMPLIFIED (scale only; the pairing of a spoken caption with a picture is the audio-visual grounding task of Harwath & Glass [7], on the same corpus) |
| Mel front end | 80-bin log-mel, 16 kHz, 25 ms window / 10 ms hop (Module 6) | Whisper: 80-bin log-mel, 16 kHz, 25 ms / 10 ms; Whisper-large-v3, Qwen2-Audio and Qwen2.5-Omni: 128 bins at the same window and hop | SAME (bins differ: 80 vs 128) |
| Conv stem | Module 6's two `Conv2d(k3, s2)` over time × mel + SiLU + `Linear` → 25 Hz | Whisper: `Conv1d(s1) → Conv1d(s2)` over time + GELU → 50 Hz; Qwen2-Audio / Qwen2.5-Omni then average-pool pairs → 25 Hz; Qwen3-Omni's AuT: `Conv2d` blocks, $8\times$ → 12.5 Hz | SIMPLIFIED (same $4\times$ reduction and token rate; the stem is the one the pretrained encoder was trained with, so the whole encoder transfers) |
| Encoder blocks | 8 × pre-norm RMSNorm / SwiGLU / RoPE, bidirectional (Module 6's `Block`) | Whisper-large: 32 layers of width 1,280 with LayerNorm, GELU MLP and sinusoidal absolute positions (1.55B); Qwen2.5-Omni adds block-wise (2 s) attention for streaming | SIMPLIFIED (the base model's block; RoPE instead of sinusoidal; no block-wise attention) |
| Encoder init | stem + blocks + final norm from Module 6's CTC-trained ASR encoder (19.4M, 24 h of speech) | Whisper-large-v3 (1.55B, 680k h of weakly supervised audio) | SAME (the strength of the pretrained encoder is the main thing that does not scale down; see the §5 Notices) |
| Audio projector | `RMSNorm → Linear(384, 512)` | `ln_post → proj` (`Qwen2_5OmniAudioEncoder`) | SAME |
| Vision encoder | Module 2's ViT (6 layers, width 384, 14-px patches) + 2×2 merger, initialised from Module 2's VLM | Qwen2.5-VL's ViT (about 675M, window attention, 2-D RoPE, 14-px patches) + 2×2 MLP merger, initialised from Qwen2.5-VL | SAME (structure; see Module 2's Appendix A for its own simplifications) |
| Boundary tokens | the six tokens of §2: `audio_start`, `audio_pad`, `audio_end` and Module 2's `vision_start`, `image_pad`, `vision_end` | Qwen2.5-Omni's tokenizer: `audio_bos`, `AUDIO`, `audio_eos` and `vision_bos`, `IMAGE`, `vision_eos` (Qwen2.5-VL, which Module 2 follows, has `vision_start`, `image_pad`, `vision_end`) | SAME (names differ) |
| Prompt format | `transcribe:` / `caption:` / a question, no roles | ChatML template with system / user / assistant turns | SIMPLIFIED (three fixed prompts instead of instructions) |
| Position ids | TMRoPE: (t, h, w) streams, 40 ms per id, audio +1 per token, video `floor(k·25/fps)`, av interleaved in 2 s chunks (video first), text resumes at max + 1; rotary pairs split 4 / 6 / 6 at $d_h = 32$ | `Qwen2_5OmniThinkerModel.get_rope_index`: `position_id_per_seconds = 25`, `seconds_per_chunk = 2`, `get_chunked_index`, video ids `arange(grid_t) · second_per_grid_t · 25`; an image has `grid_t = 1` and so one temporal id (the processor's duplication of each image into two identical frames feeds the ViT's 3-D patch embedding, not the position ids); Qwen3-Omni interleaves 24 / 20 / 20 rotary angles and drops the chunks | SAME |
| Rotary table | extended from 256 to 1,024 rows | Qwen2.5-Omni trains at 8,192 tokens, then 32,768 in its last stage | SAME (tables have no weights) |
| Objective | next-token cross-entropy on the text target, prefix masked (eq. 5) | the same | SAME |
| Recipe | A: encoders + projectors, LM frozen; B: everything + 20% text replay | Qwen2.5-Omni: stage 1 encoders (adapters first) with the LLM locked, stage 2 all parameters on the full mixture, stage 3 long sequences (32k); text data in every stage | SAME (two stages; no long-sequence stage) |
| Inference | ragged batched greedy / nucleus decoding, no KV cache; yes/no by comparing two next-token log-probs (eq. 10) | the same decoding with a KV cache; the Talker generates speech tokens from the Thinker's hidden states, a sliding-window DiT turns them into mel, BigVGAN into waveform | SAME for text; the Talker is OMITTED (no speech output) |
| Evaluation | WER (Module 6), BLEU (Module 2), matching accuracy with controls, expert-judged pairs | LibriSpeech / Common Voice / Fleurs WER, captioning and VQA benchmarks, OmniBench | SIMPLIFIED (one corpus per ability) |
| Video | position ids and forward support it (tested); no data | video encoder shared with images, dynamic fps sampling, audio-video interleaving | OMITTED (mechanism built, nothing trained: there is no video corpus in the series' data) |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 audio encoder | `transformers` `modeling_qwen2_5_omni.py` (`Qwen2_5OmniAudioEncoder`: conv stem, `avg_pooler`, `ln_post`, `proj`); Whisper `model.py` (`AudioEncoder` stem); Qwen2-Audio report §2 |
| §2 interleaving | `Qwen2_5OmniThinkerModel.forward` (`masked_scatter` of audio and image features at the pad ids); `processing_qwen2_5_omni.py` (how many `AUDIO` placeholder tokens a clip gets) |
| §3 TMRoPE | `Qwen2_5OmniThinkerModel.get_rope_index`, `get_llm_pos_ids_for_vision`, `get_chunked_index`; Qwen2.5-Omni report §2.2 ("Video and TMRoPE"); Qwen2-VL report §2.1 (M-RoPE) |
| §4 forward / decoding | `Qwen2_5OmniThinkerForConditionalGeneration` (the Thinker is the text model with multimodal embeddings); Module 1's engine for the KV cache this module leaves out |
| §5 recipe | Qwen2.5-Omni report §3 (three pre-training stages) and §4 (post-training) |

## Appendix B: extensions

- **Speech output (the Talker).** Qwen2.5-Omni's Talker is a second decoder that reads the
  Thinker's hidden states and emits codec tokens, vocoded by a flow-matching DiT. Module 6's
  TTS is the mel-space analogue and Module 11 (`modules/11_audio/README.md`) has a neural codec;
  connecting either to the Thinker's hidden states is the natural extension.
- **Streaming.** Block-wise attention in the audio encoder (2 s blocks) and chunked prefill
  let the model start answering before the speaker finishes. Module 1's engine has the
  prefill side; the encoder change is a block-diagonal mask in eq. 3.
- **Video with audio.** `Segment("av", …)` already positions frames and audio on one clock.
  Build the collation from a video dataset (Module 5's Moving-MNIST frames
  (`modules/05_video/README.md`) with a spoken description would do) and the forward works unchanged.
- **A chat template.** Replace the three prompts with `<|im_start|>` turns and train on
  instruction data; nothing below the embedding layer changes.
- **A 12.5 Hz encoder** (Qwen3-Omni). Add a second stride-2 pool after the blocks and
  re-measure WER and matching accuracy: the cost model of §1, tested.
- **Harder negatives.** Train the matching task on captions of *similar* images (nearest
  neighbours in the ViT's feature space) and watch the expert-judged accuracy move.
- **A KV cache in `generate`.** Thread Module 1's cache through `_attention` and measure the
  speedup against the count of Problem (omni_model) part (b).

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 audio_encoder | 3 | 2 (b) | 5 |
| §2 interleave | 2 | 1 (b) | 3 |
| §3 tmrope | 3 | 3 (b, c) | 6 |
| §4 omni_model | 3 | 1 (b) | 4 |
| §5 train_and_evaluate | 3 | | 3 |
| **Total** | **14** | **7** | **21** |

Code points are earned by the `-k` groups passing with `OMNI_IMPL=skeleton`; written points
by matching Appendix D within rounding (or a correct alternative derivation). Full marks on §5
also need an `eval.json` in the range of §6.

## Appendix D: answers to the written problems

<details><summary>Problem (audio_encoder) part (b): tokens per second of speech at the real shapes</summary>

Everything follows from the hop and the strides: 100 mel frames per second, each stride-2
stage halves the rate.

| Quantity | Value | Arithmetic |
|---|---|---|
| (i) Whisper encoder positions for 30 s | 1,500 | $30 \cdot 100 = 3000$ frames; one stride-2 conv → $3000 / 2 = 1500$ |
| (ii) LM tokens per 30 s at 50 Hz (Whisper) | 1,500 | $30 \cdot 50$ |
| (ii) at 25 Hz (Qwen2-Audio, Qwen2.5-Omni) | 750 | $30 \cdot 25$; the pool halves 1,500 |
| (ii) at 12.5 Hz (Qwen3-Omni AuT) | 375 | $30 \cdot 12.5$; $8\times$ from 100 Hz |
| (iii) speech alone in 8,192 tokens at 25 Hz | 5.5 min | $8192 / 25 = 327.7$ s |
| (iii) in 32,768 tokens at 25 Hz | 22 min | $32768 / 25 = 1310.7$ s $= 21.8$ min |
| (iii) in 8,192 / 32,768 tokens at 12.5 Hz | 11 / 44 min | $655.4$ s and $2621.4$ s $= 43.7$ min |
| (iv) a 10 s clip here (eq. 1) | 251 | $T_m = 1 + 160000 / 160 = 1001 \to \lceil 1001 / 2 \rceil = 501 \to \lceil 501 / 2 \rceil = 251$ |
| (iv) speech worth one 224-px picture here | 2.6 s | $64 / 25 = 2.56$ s |
| (iv) one $448 \times 448$ image at Qwen2.5-Omni shapes | 256 tokens = 10 s of speech | $(448 / 14)^2 = 1024$ patches, merged $2 \times 2 \to 256$; $256 / 25 = 10.24$ s |

Halving the token rate doubles the minutes of audio per context window and halves the LM's
attention and KV cost per second of speech, at the price of temporal resolution: at 12.5 Hz one
token covers 80 ms, about one English phoneme, so the encoder must pack more into each vector
and anything shorter than a token (a plosive, a word boundary) has to be inferred rather than
seen. Qwen3-Omni pays for the lower rate with a 0.6B-parameter encoder trained on 20 million
hours; a 19.6M encoder on 46 hours is not in a position to make that trade, which is why this
module stays at 25 Hz.

</details>

<details><summary>Problem (interleave) part (b): the context budget of one example</summary>

The longest LJSpeech clip has $T_m = 1010$ frames: $\lceil 1010 / 2 \rceil = 505$,
$\lceil 505 / 2 \rceil = 253$ audio tokens. A matching example is
$2 + 253 + 2 + 64 + 10 + 1 + 1 = 333$ tokens (audio boundaries, audio, vision boundaries,
picture, prompt, `yes`, eos), 77 more than the base LM's 256-row table; the audio block alone
(255) leaves one position for everything else. With the 1,024-row table and the same
picture, prompt and answer, the audio may take $1024 - (2 + 2 + 64 + 10 + 2) = 944$ tokens:
$944 / 25 = 37.8$ s of speech (eq. 1 inverted: $T_m \le 4 \cdot 944 = 3776$ frames, 37.75 s).
The table is safe for any 1,024-token sequence of text, audio and images because for those
kinds TMRoPE's ids never exceed the token index: text and audio advance the counter by exactly
one per token, and an image of $m_h m_w$ tokens advances it by only $\max(m_h, m_w)$, so the
maximum id of a $T$-token sequence is at most $T - 1$ (and 56 less than that for every 224-px
picture in it). The argument fails for video: a frame sampled at $f$ fps adds $m_h m_w$ tokens
but moves the clock by $25 / f$ ids, so a 1 fps video of $2 \times 2$ frames uses 25 ids per 4
tokens and would overrun the table after about 160 tokens; `segments_from_ids` never produces a
video segment, and a video pipeline would size the table from the clip's duration instead.

</details>

<details><summary>Problem (tmrope) part (b): position bookkeeping for a clip with video</summary>

Audio: $4 \cdot 25 = 100$ tokens. Video: $4 \cdot 5 = 20$ frames of $2 \times 2 = 4$ tokens, 80
tokens. Sequence length $3 + 100 + 80 + 2 = 185$. After the 3 text tokens the counter is
$c = 3$. Chunks are 2 s: chunk 0 holds frames 0 to 9 (timestamps $k / 5 < 2$) and audio tokens
0 to 49 ($i / 25 < 2$), in that order (40 frame tokens, then 50 audio tokens); chunk 1 holds
frames 10 to 19, then audio tokens 50 to 99. By eq. 7 frame $k$ has temporal id
$3 + \lfloor 25 k / 5 \rfloor = 3 + 5k$ (3, 8, …, 98) with spatial ids in $`\{3, 4\}`$; by eq. 6 audio
token $i$ has $(3 + i, 3 + i, 3 + i)$ (3 to 102). The maximum id used is $3 + 99 = 102$, so the
final text resumes at 103 and ends at 104. Frame 10 (2.0 s) has $t = 3 + 50 = 53$; audio token
50 (2.0 s) has $t = 53$: temporal distance 0. In the sequence, frame 10's first token is at index
$3 + (40 + 50) = 93$ and audio token 50 at $3 + (40 + 50) + 40 = 133$: 40 positions apart,
the 10 frames of chunk 1 that sit between them.

</details>

<details><summary>Problem (tmrope) part (c): why synchronous tokens get the same temporal id</summary>

1. RoPE rotates pair $k$ of a vector at position $p$ by $R(\theta_k p)$; rotations in the plane
   commute and $`R(\alpha)^{\!\top} = R(-\alpha)`$, so $`R(\alpha)^{\!\top} R(\beta) = R(\beta - \alpha)`$.
2. For one pair, $`(R(\theta_k p)\, q_k)^{\!\top} (R(\theta_k p')\, k_k) = q_k^{\!\top} R(\theta_k p)^{\!\top} R(\theta_k p')\, k_k = q_k^{\!\top} R\big(\theta_k (p' - p)\big)\, k_k`$.
3. M-RoPE assigns each pair to one section $`\sigma \in \{t, h, w\}`$ and rotates it by
   $\theta_k p_\sigma$, the position of its own stream.
4. The score is the sum over pairs, so grouping by section gives eq. 8:
   $`s = \sum_\sigma \sum_{k \in S_\sigma} q_k^{\!\top} R(\theta_k (p'_\sigma - p_\sigma))\, k_k`$.
5. Hence attention sees only the three offsets $(\Delta_t, \Delta_h, \Delta_w)$, never the
   absolute ids and never the sequence index.
6. (i) Under TMRoPE an audio token at wall-clock time $\tau$ has $p_t = c + 25\tau$ and the frame
   recorded at $\tau$ has $p_t = c + \lfloor 25 \tau \rfloor$ from the same $c$, so
   $\Delta_t = 0$ (when $25\tau$ is an integer, as at 5 or 25 fps), whatever the chunk layout
   puts between them; only $\Delta_h, \Delta_w$ (the frame's grid offsets) remain.
7. (ii) With ordinary sequential ids $p = p' =$ the token index on all three streams, so
   $\Delta_t$ is the sequence gap: for frame 10 and audio token 50 of part (b), 40. With
   $16 \times 16$ frames the 10 intervening frames are $10 \cdot 256 = 2560$ tokens, so
   $\Delta_t = 2560$: the same sound and the same picture at a relative position 64 times
   farther, and the model would have to learn every resolution's alignment separately.

</details>

<details><summary>Problem (omni_model) part (b): what the no-cache decoder costs</summary>

Step $s$ (0-based) of the no-cache loop runs a forward over $P + s$ tokens, so
$n$ steps cost $\sum_{s=0}^{n-1} (P + s) = nP + n(n-1)/2$ token-forwards. A KV-cache decoder
costs $P + n$.

| $n$ | no cache | KV cache | ratio |
|---|---|---|---|
| 20 | $20 \cdot 329 + 190 = 6{,}770$ | $349$ | $19\times$ |
| 60 | $60 \cdot 329 + 1{,}770 = 21{,}510$ | $389$ | $55\times$ |

(The attention cost grows faster still, quadratically in the length of each forward.) The
module gets away without a cache because its outputs are short (a transcript of a few dozen
tokens, a caption of about 10, a one-token verdict read without decoding at all), the model is
56M parameters, and the whole `eval` of §6 takes 71 s on one GPU; the audio encoder and the
ViT run once per example either way. Module 1 is where the cache is built and measured.

</details>

## References

1. J. Xu, Z. Guo, J. He, H. Hu, T. He, S. Bai, K. Chen, J. Wang, Y. Fan, K. Dang, B. Zhang, X. Wang, Y. Chu, J. Lin. *Qwen2.5-Omni Technical Report.* arXiv:2503.20215, 2025. https://arxiv.org/abs/2503.20215
2. Y. Chu, J. Xu, Q. Yang, H. Wei, X. Wei, Z. Guo, Y. Leng, Y. Lv, J. He, J. Lin, C. Zhou, J. Zhou. *Qwen2-Audio Technical Report.* arXiv:2407.10759, 2024. https://arxiv.org/abs/2407.10759
3. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, I. Sutskever. *Robust Speech Recognition via Large-Scale Weak Supervision.* arXiv:2212.04356, 2022 (Whisper). https://arxiv.org/abs/2212.04356
4. S. Bai et al. *Qwen2.5-VL Technical Report.* arXiv:2502.13923, 2025. https://arxiv.org/abs/2502.13923
5. P. Wang et al. *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution.* arXiv:2409.12191, 2024. https://arxiv.org/abs/2409.12191
6. J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864, 2021. https://arxiv.org/abs/2104.09864
7. D. Harwath, J. Glass. *Deep Multimodal Semantic Embeddings for Speech and Images.* IEEE ASRU 2015; arXiv:1511.03690. https://arxiv.org/abs/1511.03690 (the Flickr 8k Audio Caption Corpus: http://sls.csail.mit.edu/downloads/flickraudio/)
8. M. Hodosh, P. Young, J. Hockenmaier. *Framing Image Description as a Ranking Task: Data, Models and Evaluation Metrics.* Journal of Artificial Intelligence Research 47, 2013. https://www.jair.org/index.php/jair/article/view/10833
9. J. Xu et al. *Qwen3-Omni Technical Report.* arXiv:2509.17765, 2025. https://arxiv.org/abs/2509.17765
10. A. Défossez, L. Mazaré, M. Orsini, A. Royer, P. Pérez, H. Jégou, E. Grave, N. Zeghidour. *Moshi: a speech-text foundation model for real-time dialogue.* arXiv:2410.00037, 2024. https://arxiv.org/abs/2410.00037
11. K. Ito, L. Johnson. *The LJ Speech Dataset.* 2017. https://keithito.com/LJ-Speech-Dataset/
12. X. Chen, H. Fang, T.-Y. Lin, R. Vedantam, S. Gupta, P. Dollár, C. L. Zitnick. *Microsoft COCO Captions: Data Collection and Evaluation Server.* arXiv:1504.00325, 2015. https://arxiv.org/abs/1504.00325
13. R. Eldan, Y. Li. *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* arXiv:2305.07759, 2023. https://arxiv.org/abs/2305.07759
