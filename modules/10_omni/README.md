# Module 10: Hear and See — an Omni-Modal LM

*Part of [nano-everything](../../README.md), module 10. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You turn the base `TransformerLM` into the *Thinker* of a Qwen2.5-Omni-style model: speech
and pictures go in, text comes out. You build a Whisper-style audio encoder that emits one
token per 40 ms, reuse Module 2's vision encoder, put both behind boundary tokens inside the
LM, give the LM a position scheme in which audio tokens and video frames share one wall-clock
axis (TMRoPE), and train the whole thing on real spoken captions. At the end one checkpoint
transcribes LJSpeech, captions COCO, and answers "does the speech match the picture?" from a
spoken caption and a photograph — a question neither modality can answer alone. Budget: about
450 lines of code, a day for the sections, and about 1 GPU-hours on one H200 for the
full recipe.

---

## What you build

Omni models (GPT-4o, Gemini, Qwen2.5-Omni, Qwen3-Omni) are built from pieces you already
have: an audio encoder that is a Transformer over mel frames, a vision encoder that is a
Transformer over patches, and a decoder-only LM that reads both through placeholder tokens.
What makes them one model rather than three is the glue — boundary tokens, a shared
position axis, a training order that does not destroy the text model — and the glue is what
this module is about.

| Section | Component | Where it bites in your work |
|---|---|---|
| §1 | audio encoder: conv stem, bidirectional blocks, projector; 25 Hz tokens | the token cost of a second of speech, hence context, KV memory, latency |
| §2 | `<\|audio_start\|> … <\|audio_end\|>` next to the vision tokens; variable-length scatter | how one sequence carries any mix of modalities and why padding must be masked everywhere |
| §3 | TMRoPE: three position streams on a 40 ms clock, video frames on the same clock | why "position" is a semantic choice, and what lets audio and video line up |
| §4 | the omni forward, loss, ragged generation, answer scoring | the text-only path must be bit-identical to the base LM: the forgetting guard |
| §5 | initialisation from three checkpoints, stage A (LM frozen) / stage B (joint + replay) | what alignment buys, what unfreezing buys, what replay protects |
| §6 | WER, BLEU, matching accuracy with swapped-modality and typed-caption controls | how to prove a joint task actually used both modalities |

The deliverable is **tested exactness** for every component and **one trained model** whose
three abilities are measured against Module 6 (WER), Module 2 (BLEU) and controls (matching).

**What you will not build.** A speech *output* path (Qwen2.5-Omni's Talker and its codec),
streaming / block-wise attention in the encoders, a video pipeline (the position scheme
supports it and is tested; there is no video data here), or a chat template with roles.
Appendix B says where each lives.

---

## Files

```
nano_everything/omni/skeleton.py    ← you implement this (docstrings are the spec)
nano_everything/omni/reference.py   ← full solution
nano_everything/omni/train.py       ← prep / train / eval CLI (provided)
nano_everything/omni/play.py        ← --audio / --image / --text / --demo
modules/10_omni/make_skeleton.py    ← regenerates the skeleton from the reference
modules/10_omni/test_omni.py               ← the grader (30 tests)
modules/10_omni/README.md            ← this handout
modules/10_omni/samples.md             ← held-out examples from the released model (audio + images under modules/10_omni/samples/)
$NANO_DATA/omni/ckpt/final.pt    ← released checkpoint (bash scripts/download_checkpoints.sh omni)
```

This module imports, rather than copies, Module 2 (`vlm_reference`: ViT, merger, M-RoPE
tables, `extend_vocab`, `scatter_image_embeds`, BLEU) and Module 6 (`speech_reference`:
log-mel front end, resampler, encoder `Block`, `padding_mask`, WER). It reads their data and
checkpoints under `$NANO_DATA`: `speech/features/asr.pt` and `speech/ckpt/asr.pt`,
`vlm/coco256` and `vlm/ckpt/final.pt`, `dlm/tinystories_*_ids.npy`, `base/ckpt/tinystories.pt`.
If the tokenized TinyStories stream is missing, `python -m nano_everything.core.prepare_tinystories`
downloads and tokenizes it into `$NANO_DATA/dlm/`; `bash scripts/download_checkpoints.sh`
fetches the released checkpoints.

**Extra packages.** `soundfile` (Module 6) and `pillow` (Module 2); nothing new.

---

## How to work

```bash
OMNI_IMPL=skeleton  python -m pytest modules/10_omni/test_omni.py -q -k "audio_stem"   # one section
OMNI_IMPL=reference python -m pytest modules/10_omni/test_omni.py -q                  # grader sanity check
```

`OMNI_IMPL` selects the module under test; every Problem box gives the `-k` filter for its
tests. Tests use a 2-layer, d=32 LM, a 2-layer d=16 ViT with 4-pixel patches and a 2-layer
d=16 audio encoder over 8 mel bins; everything runs on CPU in seconds except one GPU-marked
overfit test.

**How the omni model talks to the base model.** As in Modules 1 and 2, nothing in
`modules.py` changes. `OmniModel` holds the `TransformerLM`, grows its vocabulary by six
special tokens, swaps in a longer rotary table, and runs the forward itself from the LM's
sub-modules so it can scatter audio and image features into the embeddings and rotate with
TMRoPE tables. Qwen2.5-Omni's `Thinker` subclasses the text model in exactly this way.

---

## §1 The audio encoder: a Transformer over mel frames

**Background.** Every current audio-LM front end is Whisper's encoder or a descendant of it:
an 80-bin log-mel spectrogram at 100 frames/s, two convolutions that reduce the frame rate,
a stack of bidirectional Transformer blocks, and — for use inside an LM — a pooling step and
a projection into the LM width. Qwen2-Audio and Qwen2.5-Omni take Whisper-large-v3, add a
stride-2 average pool, and get **one token per 40 ms (25 Hz)**; Qwen3-Omni's AuT encoder
halves that again to 12.5 Hz. We keep 25 Hz: it is what TMRoPE (§3) counts in, it is the
rate Module 6's encoder already runs at, and at 12.5 Hz an English phoneme is about one
token, which is tight for a from-scratch model.

The encoder up to the projector is **Module 6's ASR encoder without its CTC head**: its stem
(two stride-2 `Conv2d` over the time×mel plane, SiLU, channels × bins flattened into a
`Linear`) gives the same 4× reduction as Whisper's two `Conv1d` plus Qwen2-Audio's pool, and
keeping it means the *whole* trained Module 6 encoder can be copied in — which is the point:
Qwen2.5-Omni initialises its audio encoder from all of Whisper-large-v3, and §5 shows that a
pretrained, transcribing encoder is what makes the audio path learnable at this scale.
Appendix A records the difference from Whisper's stem.

**Spec.** `log_mel_frames(wav, sr) → (B, T, 80)`: Module 6's resampler and log-mel, time
first, `T = 1 + N/160`. `audio_token_count(T) = ceil(ceil(T/2)/2)`. `AudioStem`:
`Conv2d(1, 64, 3, s=2, p=1) → SiLU → Conv2d(64, 64, 3, s=2, p=1) → SiLU → Linear(64·20, d)`
(Module 6's `ConvSubsample`, weight-compatible); when `lengths` is given, frames at or beyond
each row's length are zeroed before `conv1` and `conv1`'s outputs at or beyond `ceil(len/2)`
are zeroed before `conv2`. `AudioEncoder.forward(mels, lengths) → (tokens (B, T', d_lm), out_lengths)`:
stem → Module 6 `Block`s with the key-padding mask (no causal mask) → `RMSNorm` → `Linear`
into the LM width, the `ln_post → proj` tail of Qwen2.5-Omni's encoder. `load_asr(state_dict)`
copies everything but the projector from a Module 6 `ASRModel`.

> **Problem (audio_encoder): 3 points**
>
> ```bash
> OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py -q -k "log_mel or audio_stem or audio_encoder"
> ```
> `test_audio_encoder_shapes_padding_invariance_and_bidirectional` encodes a 37-frame clip
> alone and inside a batch padded to 97 frames (with a non-zero padding value) and requires
> identical outputs on its 10 valid frames: 37 is not a multiple of 4, so the stem's last
> frame straddles the padding, and a convolution's bias turns zero padding into non-zero
> features unless you mask inside the stem. The same test checks that a change in the last
> frames changes the first outputs (bidirectional). `test_audio_encoder_loads_module6_asr`
> requires that, after `load_asr`, your encoder's features before the projector equal the
> ASR model's features before its CTC head.

**Notice.** The token rate is the cost model of the whole system. At 25 Hz, 2.6 s of
speech costs as much context as one 224-px image (64 tokens) and a 10 s utterance costs 250
tokens — more than the base LM's entire training context, which is why §3 lengthens the
rotary table. Whisper runs at 50 Hz, Qwen2.5-Omni at 25, Qwen3-Omni at 12.5, Moshi's Mimi
codec at 12.5: each halving is a 2× saving in the LM for a loss in temporal resolution that
has to be measured, not assumed. When a model card lists "audio tokens per second", this is
the number it is reporting.

---

## §2 Audio and images in one token stream

**Background.** The LM sees a clip the way it sees an image in Module 2: a run of
placeholder tokens between two boundary tokens, overwritten at the embedding layer with the
encoder's output.

```
<|audio_start|> <|audio_pad|> × 112 <|audio_end|> <|vision_start|> <|image_pad|> × 64 <|vision_end|> does the speech match the picture? yes <|endoftext|>
```

Qwen2-Audio and Qwen2.5-Omni call these `<|audio_bos|> <|AUDIO|> <|audio_eos|>`; the
vision triple is Module 2's. Six rows are appended to the embedding table and the output
head by Module 2's `extend_vocab`, so the text checkpoint's logits are untouched. The loss
covers the target and the final eos only.

The one new difficulty is that audio runs are **ragged**: clips in a batch have different
lengths, so each row has a different number of `<|audio_pad|>` tokens, and the encoder's
output is padded to the longest clip. The scatter has to take the first `n_b` frames of row
`b` and nothing else.

**Spec.** `OmniConfig` fixes the six ids (`vision_start, image_pad, vision_end, audio_start, audio_pad, audio_end`
= `base_vocab + 0..5`). `build_prefix(cfg, prompt_ids, n_audio, n_image)` lays out
`[audio block][image block] prompt`, omitting a block whose count is 0;
`build_omni_example` appends `target + eos` with `IGNORE_INDEX` labels over the prefix.
`scatter_audio_embeds(x, input_ids, audio (B, T', d), lengths, pad_id)` is a pure function
that asserts the pad count of each row equals its length.

> **Problem (interleave): 2 points**
>
> ```bash
> OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py -q -k "special_ids or build_omni_example or scatter_audio"
> ```

**Notice.** Prompts here are plain strings (`transcribe:`, `caption:`, `does the speech match the picture?`)
because the base LM has never seen an instruction; they are nothing more than three
distinct contexts that the fine-tuning associates with three outputs. In a real Thinker the
same role is played by the chat template (`<|im_start|>user … <|im_end|>`), and the
boundary tokens sit inside the user turn. The mechanism — special ids, scatter, masked loss
— is identical; only the vocabulary of prompts grows.

---

## §3 TMRoPE: one clock for every modality

**Background.** Module 2's M-RoPE gives every token three position ids (temporal, height,
width) and splits the rotary pairs among them. For images the temporal id is constant and the
spatial ids are the merged-grid coordinates; for text all three advance together. Qwen2.5-Omni's
**Time-aligned Multimodal RoPE** fixes what the temporal id *means*: one id is 40 ms of
wall-clock time. An audio token advances the clock by one; a video frame sampled at `fps`
sits at id `floor(k · 25 / fps)`; an image is a single instant; text continues from the
maximum id used so far plus one. When a video comes with its soundtrack, frames and audio
tokens are interleaved in 2-second chunks (video first, then audio) and both are positioned
from the same starting id — so an audio token and a video frame that happen at the same
moment carry the same temporal id, whatever order they appear in the sequence.

**Spec.** `Segment(kind, n, grid, frames, fps)` describes a run: `text`, `image`, `audio`,
`video`, or `av` (video with audio). `av_chunk_layout(n_audio, frames, fps)` returns the
interleaving order. `tmrope_position_ids(segments) → (3, T)` implements the rules above.
`segments_from_ids(input_ids, cfg, image_grids)` reads a token stream back into text /
image / audio segments (runs of `<|audio_pad|>` give the audio length; the merged grids come
from the caller), and `get_tmrope_position_ids` composes the two. `extend_rope(lm, max_positions)`
gives every LM layer a rotary table with at least that many rows: RoPE has no weights, so the
first 256 rows equal the old ones and the LM's output on any 256-token input is unchanged.

> **Problem (tmrope): 3 points**
>
> ```bash
> OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py -q -k "tmrope or av_chunk or extend_rope"
> ```
> `test_tmrope_image_matches_module2_mrope_exactly` is an exact oracle: an image-only
> sequence must reproduce Module 2's `get_mrope_position_ids`.
> `test_tmrope_video_frame_and_audio_token_at_same_time_share_temporal_id` builds a video
> with audio at 5 fps and at 25 fps and checks, frame by frame, that the frame's temporal id
> equals the id of the audio token that starts at the same instant, that the frame's spatial
> ids are its grid coordinates, and that the text afterwards resumes from max + 1.

**Notice.** Position ids are a semantic choice, and this one makes time *absolute*: a
video sampled at 2 fps and the same video at 8 fps place frame `k` at the same id, so a model
trained at one rate reads another without retraining, and a question such as "what was said
when the door opened" is answerable by attention over near-equal temporal ids. Numbering
tokens sequentially would make the distance between a sound and the frame it belongs to
depend on how many image tokens sit between them. The same choice is why Qwen2.5-VL moved
from per-frame ids to absolute-time ids for video.

---

## §4 The omni forward, loss, and generation

**Spec.** `OmniModel.forward(input_ids, patches, grid, mels, mel_lengths, position_ids)`:
embed; scatter image features (Module 2's ViT and merger) at `<|image_pad|>`; normalise the
raw log-mels with the stored per-bin statistics, encode, and scatter at `<|audio_pad|>`;
TMRoPE ids per row; the LM's blocks with the external `cos, sin` tables and a causal mask;
`lm_head(ln_final(x))`. `loss` is Module 2's shifted cross-entropy with `IGNORE_INDEX`.
`answer_logprobs(input_ids, prefix_lengths, candidate_ids, …) → (B, K)` reads each row's
logits at its *own* last prefix position (rows are right-padded) and returns the
log-probabilities of the candidates — the decoding-free way to answer a yes/no question.
`generate(input_ids, prefix_lengths, …)` decodes after ragged prefixes: a buffer padded with
eos, position ids computed once (every later slot is a text token, so its ids are
`max + 1, max + 2, …` whatever gets written there), one full forward per step, the logits
read at each row's current end.

> **Problem (omni_model): 3 points**
>
> ```bash
> OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py -q -k "omni_text_only or omni_forward or loss_ignores or answer_logprobs or generate or overfit"
> ```
> `test_omni_text_only_matches_plain_lm_exactly` is the key test: with no audio and no
> image, the omni forward equals `TransformerLM.forward` to float precision.
> `test_omni_forward_shapes_and_modality_dependence` checks that audio changes the logits
> after `<|audio_start|>` and not at it, that the image changes the logits after
> `<|vision_start|>` and not before, that a short clip padded inside a batch gives the same
> logits as the clip alone, and that audio-only and image-only sequences work.
> `test_generate_handles_ragged_prefixes_and_strips_eos` requires that a row decoded alone
> equals the same row inside a ragged batch.

**Notice.** The text-only exactness test is the invariant every multimodal recipe starts
from: before any training step, the checkpoint's behaviour on text is untouched. It is also
the test that lets §5 attribute every later change in text perplexity to the data mixture
and nothing else.

---

## §5 Training

**Data: what is real and what is not.** Everything the model is trained and evaluated on is
real recorded speech, real photographs and human captions:

| Task | Source | Train / held-out |
|---|---|---|
| `transcribe:` | LJSpeech (Module 6's features: 13,100 clips, one speaker, book text) | 12,596 / 504 (Module 6's split) |
| `transcribe:` | Flickr 8k Audio Caption Corpus (Harwath & Glass 2015): 40,000 spoken captions, 183 crowd speakers | 30,000 / 5,000 (Hodosh et al. test images) |
| `caption:` | COCO 2017 captions (Module 2's prepared data) | 118k images / 5,000 val |
| `does the speech match the picture?` | Flickr8k image + a spoken caption of it (yes) or of a random other image (no) | pairs drawn from 6,000 / 1,000 images |
| `does the text match the picture?` | the same, with the caption typed instead of spoken (the control of §6) | same |
| text replay | TinyStories (Module 3's stream) | — |
| expert-judged pairs | Hodosh et al.'s `ExpertAnnotations.txt`: 5,822 (image, caption) pairs from retrieval, each scored 1–4 by three experts; the caption's recording is in the audio corpus | evaluation only |

The only thing constructed is the pairing for the matching task; the pairs are real images
and real recordings, and the hardest evaluation pairs were chosen and labelled by people.

```bash
# Flickr8k: images + captions (Hodosh et al. 2013) and the spoken captions (Harwath & Glass 2015) → $NANO_DATA/omni/raw/
#   flickr8k/   ← Flickr8k_Dataset.zip + Flickr8k_text.zip  (the Flickr8k request form, or the widely used jbrownlee/Datasets mirror)
#   flickr_audio/ ← flickr_audio.tar.gz (4.4 GB) from sls.csail.mit.edu/downloads/flickraudio
python -m nano_everything.omni.train prep          # 1 min on a GPU: 8,091 images → memmap, 40,000 clips → 46 h of log-mels
```

**Model.** LM: the base TinyStories checkpoint (22.7M), vocabulary +6, rotary table extended
to 1,024 positions. Vision: Module 2's ViT (10.8M) and merger (3.1M), **initialised from
Module 2's released VLM**. Audio: Module 6's stem and 8 blocks of width 384 (19.6M),
**initialised from Module 6's released ASR encoder**, projector fresh, mel statistics from
the same checkpoint. This is Qwen2.5-Omni's initialisation (LLM from Qwen2.5, vision from
Qwen2.5-VL, audio from Whisper-large-v3) at our scale. Total 56M parameters.

**Stage A — alignment (LM frozen).** Only the encoders and projectors train: audio→text on
LJSpeech and Flickr8k, image→text on COCO. The LM cannot drift; the encoders learn to speak
its embedding language. 3,000 steps, encoder lr 5e-4 cosine, batches of 48 clips or 128
images, SpecAugment on audio and random crop/flip on images.

```bash
python -m nano_everything.omni.train train --stage A --out stageA --steps 3000 --warmup 200 --lr 5e-4 \
    --batch-audio 48 --batch-image 128                                              # 10 min on one H200
```

**Stage B — joint fine-tuning with text replay.** Everything trains (encoders and LM both
at 3e-4, cosine to 3e-5), on the full mixture: LJSpeech 0.2, Flickr8k transcription 0.15, COCO
0.2, matching 0.2, typed matching 0.05, **text-only TinyStories 0.2**. Module 2 showed that
without the text fraction the LM forgets how to write within a few thousand steps.

```bash
python -m nano_everything.omni.train train --stage B --out stageB --init-ckpt $NANO_DATA/omni/runs/stageA/final.pt \
    --steps 24000 --warmup 300 --lr 3e-4 --lr-lm 3e-4 --mix lj=0.2 f8k_asr=0.15 coco=0.2 match=0.2 match_text=0.05 text=0.2 \
    --batch-audio 48 --batch-image 160 --batch-match 64                                               # 50 min
python -m nano_everything.omni.train eval --ckpt $NANO_DATA/omni/runs/stageB/final.pt                     # 1 min
```

**What the curves look like.** Stage A: the COCO loss starts at 3.5 (the merger already
speaks *a* language model's language, Module 2's) and settles at 3.28; the LJSpeech loss falls
from 5.3 to 3.9 and the Flickr8k one from 4.8 to 3.5 — the frozen TinyStories LM cannot
transcribe, but the encoder has learned to push content into it (constant audio instead of
the clip costs 1.3 nats per token on held-out LJSpeech). Stage B: the audio losses collapse
within 2,000 steps of unfreezing (LJSpeech 1.8 → 0.99 → 0.52 at step 4,000 → 0.14 at the
end; Flickr8k 0.22), the matching loss goes 0.38 → 0.09, COCO drifts from 2.68 to 2.17, and
the text-replay loss *rises* from 1.40 to 1.68 in the first 8,000 steps and recovers to 1.63
as the learning rate decays — that rise is the forgetting the replay is there to bound.
Wall clock on one H200: stage A 10 min, stage B 50 min, `eval` 71 s. The whole recipe is
about one GPU-hour; the development runs behind this handout took about 2.6.

**Notice: the first recipe memorised the transcripts instead of listening.** The run that
preceded this one used a Whisper-style `Conv1d` stem (so only the Transformer blocks could be
copied from Module 6) and a cautious LM learning rate of 8e-5, Module 2's value. After 24,000
steps its LJSpeech *training* loss was 2.2 and its held-out loss 4.65; it transcribed a clip
about printing as *"president and mrs kennedy went to the spot where the presidential party…"*
— fluent LJSpeech-style text recalled from the training set — for a WER of 1.04, while its
captions (BLEU-1 0.611) and even its matching accuracy (0.61) looked healthy. Held-out loss with
the real audio was 4.65 and with a constant audio input 6.0, so the audio was being used a
little, and memorising 12,600 transcripts was simply the cheaper way to lower the training
loss. Two changes fixed it: copying the *whole* Module 6 encoder (stem included) so the LM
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

> **Problem (train_and_evaluate): 3 points**
>
> Run both stages (or your own recipe) and `eval`. Deliverables: `eval.json`, a
> `modules/10_omni/samples.md` of held-out examples, and a paragraph on what each path gets right
> and wrong. Pass the GPU test first:
> ```bash
> OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py -q -k "overfit"
> ```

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
| stage A only (LM frozen) | 0.92 | 0.68 | 0.92 |
| first attempt (Conv1d stem, LM lr 8e-5) | 1.04 | 0.76 | 0.99 |
| **released (stage A + B)** | **0.087** | 0.044 | **0.102** |

The LM decoder is 3 WER points behind the CTC head it was initialised from — on the same
24 hours of speech, with a decoder that has to learn to read the encoder and to spell — and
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
(Flickr8k test images, a spoken caption of the image or of a random other test image).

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
has to reach — the same words, with the recogniser taken out of the loop — and the released
model is 2 points below it (the first attempt, which could not hear, was 23 points below
its own typed ceiling: the matching accuracy is a second, independent WER).

**Human-judged pairs.** Hodosh et al.'s experts scored 5,822 (test image, caption) pairs
that a retrieval system had proposed, 1–4. Taking the 593 pairs all three experts scored ≥ 3
as *yes* and an equal number scored ≤ 2 as *no* gives a balanced set whose negatives are
*plausible* captions of similar scenes (and 436 of the 593 positives are captions written
for a *different* image that happens to fit). Spoken: accuracy **0.782**, AUC 0.855; typed:
0.778. Harder than random negatives by 2 points, and the gap between spoken and typed
closes: when the decision is about meaning rather than wording, the recogniser's errors stop
mattering.

**Text.** TinyStories perplexity 4.75 (base LM 3.57; Module 2's replay-trained VLM 4.82).
The LM still writes stories; the cost of a 3e-4 learning rate on the LM for 24,000 multimodal
steps, with one step in five text-only, is 1.2 points of perplexity.

**What is real and what is synthetic.** Every input is a real recording or photograph with a
human caption; the only constructed thing is which picture a recording is paired with in the
random-negative matching set, and the expert-judged set removes even that.

---

## Try it

The released checkpoint is at `$NANO_DATA/omni/ckpt/final.pt`; `omni_play` defaults to
it (`bash scripts/download_checkpoints.sh omni` fetches it). CPU is fine: a few seconds per
example. The outputs below are pasted from real runs; data paths are shown with `$NANO_DATA`.

```bash
# three held-out examples of each kind (LJSpeech, COCO, Flickr8k pairs), truth printed next to each
python -m nano_everything.omni.play --demo 3

# speech → text (any wav/flac/ogg, any sample rate)
python -m nano_everything.omni.play --audio $NANO_DATA/speech/LJSpeech-1.1/wavs/LJ001-0053.wav

# picture → caption
python -m nano_everything.omni.play --image $NANO_DATA/vlm/raw/val2017/000000039769.jpg

# speech + picture: transcript, caption, and the yes/no question; writes a PNG of the mel, picture and answers
python -m nano_everything.omni.play --audio $NANO_DATA/omni/raw/flickr_audio/wavs/2677656448_6b7e7702af_2.wav \
    --image $NANO_DATA/omni/raw/flickr8k/Flicker8k_Dataset/2677656448_6b7e7702af.jpg

# your own prompt after the modalities; --gif renders the animation below; --demo N --samples-md writes modules/10_omni/samples.md
python -m nano_everything.omni.play --audio clip.wav --text "caption:"
```

<img src="samples/hear_and_see_surfer.gif" width="700">

*A Flickr8k test pair the model never saw: the mel plays and the transcript types in step
with it, then the caption, then the verdict (`--gif`).*

<img src="samples/showcase_gallery.gif" width="900">

*Eight more held-out pairs, four matched and four deliberately mismatched, one after another:
inputs in amber, the three outputs in green with the truth alongside. An objective filter picked
them from 120 candidates (a right and confident verdict, transcript WER ≤ 0.15, most caption
words present in the photo's references); `samples/showcase.md` lists every kept pair, the
pass rate over all 120 (83% of verdicts right, 63 transcripts exact, 10 passing every criterion)
and the worst cases. `python modules/10_omni/make_showcase.py` regenerates it.*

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
transcript: one is right in kind (a woman at a table with food — the reference says a
donut), one is a scene-type miss that Module 2 also makes (a bus on a city street read as an
airplane on a runway), and one is wrong (a person at a keyboard captioned as a surfer).
The Flickr8k pairs show the three abilities side by side: every transcript is right or
nearly so (*raping* for *romping* is the one acoustic error), the verdicts are right with
confident probabilities — and the captions of the same pictures are wrong twice. The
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
*no* at P(yes) = 0.43 to its own picture — a small dog in blue water that the captioner reads
as a man flying through the air — while it says *no* at 0.00 to the mismatched pair. The
verdict is a margin, and this is what a near miss looks like: the recognised words are right,
the visual side is uncertain, and the answer lands on the wrong side of 0.5 by a little.
Finally, the audio-only clip with the prompt `caption:` is transcribed anyway: with one
modality present, the model has learned that the modality, not the prompt, decides the task
(every audio-only example it saw was a transcription). Three prompts are not an instruction
set; a Thinker's chat-template training is what makes the text decide.

`modules/10_omni/samples.md` has twelve more held-out examples drawn with a different seed, with
audio and pictures you can open; its GIF is a false negative (a girl in a fountain, P(yes) =
0.34), kept deliberately.

---

## Appendix A: how this maps to the real system

| Component | Here | Real system | Status |
|---|---|---|---|
| Data | LJSpeech + Flickr8k spoken captions (46 h), COCO, TinyStories replay | Qwen2.5-Omni: 800B tokens of image/video-text, 300B audio-text, 100B audio-video-text, plus text | SIMPLIFIED — scale only; the pairing of a spoken caption with a picture is the audio-visual grounding task of Harwath & Glass (2015), on the same corpus |
| Mel front end | 80-bin log-mel, 16 kHz, 25 ms / 10 ms (Module 6) | Whisper / Qwen2-Audio: identical | SAME |
| Conv stem | Module 6's two `Conv2d(k3, s2)` over time×mel + SiLU + `Linear` → 25 Hz | Whisper: `Conv1d(s1) → Conv1d(s2)` over time → 50 Hz, then Qwen2-Audio / 2.5-Omni average-pool pairs → 25 Hz | SIMPLIFIED — same 4× reduction and token rate; the stem is the one the pretrained encoder was trained with, so the whole encoder transfers |
| Encoder blocks | 8 × pre-norm RMSNorm / SwiGLU / RoPE, bidirectional (Module 6's `Block`) | Whisper-large-v3: 32 × LayerNorm / GELU-MLP with sinusoidal absolute positions; Qwen2.5-Omni adds block-wise (2 s) attention for streaming | SIMPLIFIED — the base model's block; RoPE instead of sinusoidal; no block-wise attention |
| Encoder init | stem + blocks + final norm from Module 6's CTC-trained ASR encoder (19.4M, 24 h of speech) | Whisper-large-v3 (1.5B, 680k h) | SAME idea; the strength of the pretrained encoder is the main thing that does not scale down (see the §5 Notices) |
| Audio projector | `RMSNorm → Linear(384, 512)` | `ln_post → proj` (`Qwen2_5OmniAudioEncoder`) | SAME |
| Vision encoder | Module 2's ViT + 2×2 merger, initialised from Module 2's VLM | Qwen2.5-VL's ViT (window attention, 2-D RoPE) + merger, initialised from Qwen2.5-VL | SAME structure; see Module 2's Appendix B for its own simplifications |
| Boundary tokens | `<\|audio_start\|> <\|audio_pad\|> <\|audio_end\|>`, `<\|vision_start\|> <\|image_pad\|> <\|vision_end\|>` | `<\|audio_bos\|> <\|AUDIO\|> <\|audio_eos\|>`, `<\|vision_start\|> <\|image_pad\|> <\|vision_end\|>` | SAME |
| Prompt format | `transcribe:` / `caption:` / a question, no roles | ChatML template with system/user/assistant turns | SIMPLIFIED |
| Position ids | TMRoPE: (t, h, w) streams, 40 ms per id, audio +1 per token, video `floor(k·25/fps)`, av interleaved in 2 s chunks, text resumes at max + 1 | `Qwen2_5OmniThinkerModel.get_rope_index`: `position_id_per_seconds = 25`, `seconds_per_chunk = 2`, `get_chunked_index` | SAME |
| Rotary table | extended from 256 to 1,024 rows | Qwen2.5 has a 32k context | SAME (tables have no weights) |
| Objective | next-token cross-entropy on the text target, prefix masked | same | SAME |
| Recipe | A: encoders + projectors, LM frozen; B: everything + 20% text replay | Qwen2.5-Omni: stage 1 encoders with LLM frozen, stage 2 all parameters on the full mixture, stage 3 long-sequence; text data in every stage | SAME (two stages; no long-sequence stage) |
| Inference | ragged batched greedy / nucleus decoding; yes/no by comparing two next-token log-probs | same decoding; Talker generates speech tokens from the Thinker's hidden states | SAME for text; Talker OMITTED (no speech output) |
| Evaluation | WER (Module 6), BLEU (Module 2), matching accuracy with controls, expert-judged pairs | LibriSpeech WER, captioning / VQA benchmarks, OmniBench | SIMPLIFIED |
| Video | position ids and forward support it (tested); no data | video encoder shared with images, 2 fps sampling, audio-video interleaving | OMITTED — mechanism built, nothing trained |

Reading order: the Qwen2.5-Omni technical report (Xu et al. 2025) for TMRoPE, the Thinker-Talker
split and the recipe; Qwen2-Audio (Chu et al. 2024) for the encoder-into-LLM design; Whisper
(Radford et al. 2022) for the front end; Harwath & Glass (2015) for the spoken-caption corpus
and the original audio-visual grounding task; Hodosh et al. (2013) for the expert judgments.

## Appendix B: what is left out, and extensions worth doing

- **Speech output (the Talker).** Qwen2.5-Omni's Talker is a second decoder that reads the
  Thinker's hidden states and emits codec tokens, vocoded by a flow-matching DiT. Module 6's
  TTS is the mel-space analogue; connecting it to the Thinker's hidden states is the natural
  extension.
- **Streaming.** Block-wise attention in the audio encoder (2 s blocks) and chunked prefill
  let the model start answering before the speaker finishes. Module 1's engine has the
  prefill side.
- **Video with audio.** `Segment("av", …)` already positions frames and audio on one clock.
  Build the collation from a video dataset (Module 5's Moving-MNIST frames with a spoken
  description would do) and the forward works unchanged.
- **A chat template.** Replace the three prompts with `<|im_start|>` turns and train on
  instruction data; nothing below the embedding layer changes.
- **A 12.5 Hz encoder** (Qwen3-Omni). Add a second stride-2 pool after the blocks and
  re-measure WER and matching accuracy: the cost model of §1, tested.
- **Harder negatives.** Train the matching task on captions of *similar* images (nearest
  neighbours in the ViT's feature space) and watch the expert-judged accuracy move.

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 audio_encoder | 3 |
| §2 interleave | 2 |
| §3 tmrope | 3 |
| §4 omni_model | 3 |
| §5–§6 train_and_evaluate | 3 |
| **Total** | **14** |

Full marks: `OMNI_IMPL=skeleton python -m pytest modules/10_omni/test_omni.py` is green, and your
`eval.json` lands in the range of §6.
