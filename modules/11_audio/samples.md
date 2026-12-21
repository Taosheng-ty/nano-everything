# Module 11: what the trained models produce

Every number, transcript and file here comes from the released checkpoints
(`data/audio/ckpt/{codec,tts,slm}.pt`) and the commands in `modules/11_audio/README.md`; the
judge is Module 6's recogniser (`data/speech/ckpt/asr.pt`, WER 5.7 % on the same 504 held-out
clips). WAVs are 16 kHz mono.

## 1. The codec (`train-codec --run codec_mimi --split 1 --distill 1.0`, 30k steps, 60.6 min on one H200 shared with a second run)

9.8M parameters (10.9M with the 8 × 1024 × 128 codebooks). Held-out set: 504 clips never seen
by the codec or the recogniser. Released as `data/audio/ckpt/codec.pt`.

| codebooks | kbps | judge WER on reconstruction | mel distance | SNR (dB) |
|---|---|---|---|---|
| original audio | 256 (PCM) | **0.057** | 0 | ∞ |
| 8 | 4.0 | **0.069** | 0.80 | −2.4 |
| 4 | 2.0 | 0.075 | 0.86 | −2.3 |
| 2 | 1.0 | 0.129 | 1.01 | −2.2 |
| 1 (semantic only) | 0.5 | 0.153 | 1.04 | −2.0 |

The SNR is negative at every bitrate: the multi-scale mel loss is phase-blind and nothing
asks the decoder to reproduce the waveform's phase. The same codec is intelligible at
1 kbps, which is quantizer dropout doing its job.

**The plain RVQ ablation** (`--run codec_plain`, no split, no distillation, 54.6 min): WER 0.063
at 4 kbps, 0.065 at 2 kbps, 0.079 at 1 kbps, 0.152 with codebook 0 alone; mel distance 0.70 at
4 kbps. It reconstructs better at every bitrate, and its codebook 0 carries 0.60 bits of
information about the character being spoken against 1.52 bits for the distilled one
(`python -m nano_everything.audio.train mi-cb0`; `modules/11_audio/README.md`, §8 Experiments, paragraph (a)). The distilled codec is released because
the language models need the semantic codebook more than they need 0.6 WER points.

### Transcripts (reference / judge on original / judge on 8-codebook reconstruction / 2 / 1)

**LJ001-0001**
ref: `printing in the only sense with which we are at present concerned differs from most if not from all the arts and crafts represented in the exhibition`
orig: `printing in the only sentse with which we are at present concerned differs fro most if not from all the arts en crafts represented in the exhibition`
8: `printing in the only sentse with which we are at present concerned differs fro most if not from all the artsen crafts represented in the exhibition`
2: `printing in the only sense with which we are at present concerned differos promost if not from all the artsan crafts represented in the exhibition`
1: `printing in the only sense with which we are at present concerned diffrs fpromols if not from all the artsancrafts represented inhe exhibition`

**LJ001-0079**
ref: `caslon's type is clear and neat and fairly well designed`
orig: `caslon's type is clear and neat and fairly well designed`
8: `caslon's type is clear and neat and fairly well designed`
2: `caslon's type his clear and neat and fairly well designed`
1: `caslun's type this clear and neat and fairily well designed`

**LJ001-0105**
ref: `america has produced a good many showy books the typography paper and illustrations of which are however all wrong`
orig: `america has produced a good many showey books the typography paper and illustrations of which are however all wrong`
8: `america has produced a good many showey books the typography paper and illustrations of which are however all wrong`
2: `america has produed a good many showey books the typography paper and illustrations of which are however all rome`
1: `america has produced a good many showey books the typography paper and ellustrations of which are however all rome`

Files: [codec_LJ001-0053_nq8.wav](samples/codec_LJ001-0053_nq8.wav) (4 kbps round trip of
a held-out clip, transcribed perfectly), [codec_LJ001-0027_nq2.wav](samples/codec_LJ001-0027_nq2.wav)
(1 kbps; the judge now hears "lutters" and "used to during", and "showfer" for "showffer").

![codec mel](samples/codec_LJ001-0053_nq8.png)

## 2. TTS through the speech LM's forced monologue (`eval-tts --run slm --n 50`)

Released as `data/audio/ckpt/tts.pt` (the same weights as `slm.pt`). 50 held-out sentences,
temperature 0.8, top-k 50, seed 0.

| metric | value |
|---|---|
| WER of the judge on the synthetic speech | **0.764** |
| WER of the judge on the codec round trip of the real recordings | 0.060 |
| WER of the judge on the real recordings | 0.047 |
| Module 6 (mel TTS + Griffin-Lim), same judge, 50 sentences | 0.209 |
| sentences completed (all words placed) | 50 / 50 |
| mean generated / real duration | 7.5 s / 6.5 s |

The VALL-E-style prefix TTS that this module set out to build did not learn to use its
prefix in 20k steps in any of three configurations (BPE prefix on the plain codec: WER 1.61;
character prefix on the plain codec: same; character prefix on the Mimi codec with and
without a 4x loss weight on codebook 0, stopped at 10k steps: WER 1.39). In each case the
held-out loss moved by at most 0.004 nats when the prefix's tokens were shuffled
(`eval-lm --shuffle-text`), i.e. the model had learned an unconditional speech LM. §8 of the handout (paragraph (c)) gives the diagnosis.

### Transcripts (sentence / what the judge heard)

```
[2] they must be considered to have ended the age of fine printing in italy
    they must be consendered to have end end thietyg vo fide rnting in it trail lactio
[5] the size known as long primer ought to be the smallest size used in a book meant to be read
    thesise no as long prisin er couse to be the punch thous wesdin a buk best to be ray
[6] of this it may be said that though there is some good paper made now
    of this bit maeye saidred that then nothere in some ruodred powed i now
[8] on the female side matters were much worse
    on the femaof well sack manmad were mutch warswer
[9] leading to two wards one of which was thirty six feet by fifteen
    reigned two wards one of which was thirty sixk feed of fifteen
[10] and who are therefore lodged apart from all other districts of the jail end quote
    and when dead are there were lodged a parraiedids frins all other distringereis's jail end quote
[11] there was still a convenient room which served and quote
    thearing mas still a connine's ruoon which seirver end quote
[3] caslon's type is clear and neat and fairly well designed
    gus bolcale mecgocauserate and feitraily well doe mende
```

Short function words, numbers and the sentence frame come through ("one of which was
thirty six feet by fifteen", "end quote", "to be ... to be"); rare content words are
replaced by same-length pseudo-words ("caslon's" → "gus bolcale"). The timing is the
model's own: it places words 0.2–0.5 s apart and runs short words together.

Files: [tts_italy.wav](samples/tts_italy.wav) (sentence [2]),
[say_the_quick_brown_fox_seed0.wav](samples/say_the_quick_brown_fox_seed0.wav) and
[its GIF](samples/say_the_quick_brown_fox_seed0.gif) (the token grid filling in with
the delay-pattern staircase, over the mel of the audio decoded so far),
[say_they_must_be_considered_seed0.wav](samples/say_they_must_be_considered_seed0.wav).

![say mel](samples/say_the_quick_brown_fox_seed0.png)

## 2b. Two fixes for the prefix TTS, measured (`--text-dropout`, `--guidance`, `--stage 1`)

Time-boxed follow-up (two hours, each run alone on one H200) on the two remedies §8 of the
handout argues for (paragraph (d)). Same 50 held-out sentences, temperature 0.8, top-k 50, seed 0; `g` is
the classifier-free guidance scale (`u + g·(c − u)`, 1 = off). Release bar: WER ≤ 0.45.

| system | g = 1 | g = 2 | g = 3 | g = 5 | stops by itself | mean length (real 6.5 s) |
|---|---|---|---|---|---|---|
| prefix TTS + classifier-free guidance (`tts_cfg`: characters, Mimi codec, text dropout 0.15, 70k steps) | 1.61 | 1.56 | 1.55 | 1.48 | 0 / 50 | 12.0 s (cap) at every g |
| two-stage (`tts_s1`: characters → codebook 0, 12k steps, best at 6k; stage 2 = the codec-only speech LM, `fill_acoustic`) | 1.07 | **0.99** | 0.99 | 0.99 | 50 / 49 / 50 / 50 | 7.2 / 6.5 / 6.2 / 5.6 s |
| released: forced monologue (section 2) | 0.76 | | | | 50 / 50 | 7.5 s |

Neither reached the bar; the release is unchanged. What did move: the two-stage model ends
every sentence on its own at about the right length and gets the first word right in 24 of 50
sentences at g = 2 (the released monologue TTS: also 24 of 50); larger guidance shortens its
output. Stage 1 overfits in a few thousand steps (held-out codebook-0 loss 3.06 at 6k, 4.50
at 20k in a first 70k-step attempt), which is why its schedule is short.

### Two-stage transcripts (sentence / what the judge heard)

- `on the female side matters were much worse`  
  two-stage, g = 2: `on the courtin more amass tn cellars`  (3.5 s)
- `and who are therefore lodged apart from all other districts of the jail end quote`  
  two-stage, g = 2: `and wid crimed worl was recorn quote`  (2.4 s)
- `there was still a convenient room which served and quote`  
  two-stage, g = 2: `there ois to berable was nawl reconvicted a manner`  (3.0 s)
- `they must be considered to have ended the age of fine printing in italy`  
  two-stage, g = 2: `they as i da tan da m moivien of president cans usion of tiencon`  (3.9 s)
- `caslon's type is clear and neat and fairly well designed`  
  two-stage, g = 2: `slectings jeley and in lane prese andeid partment hand`  (5.6 s)
- `therefore granted well designed type due spacing of the lines and words and proper position of the page on the paper`  
  two-stage, g = 2: `berious were breat to the rid pards of warderds in the prinspecting and sumthan p id althouge light prison the president's protective poilo`  (9.6 s)

File: [tts_two_stage_g3.wav](samples/tts_two_stage_g3.wav) (`therefore granted well designed type due spacing of the lines and words and proper position of the page on the paper`, g = 3; the judge
heard `theirorge proparations fourge prpepravs an oun presidt a pear for e risperid viest that presonent pand of the presidential prison`: the onset follows the text, the rest is LJSpeech-shaped babble).

## 3. Speech continuation (`eval-slm --run slm --baseline-run slm_nomono --n 50`)

36 held-out clips at least 5 s long: the first 2 s are the prompt (its text stream is the
judge's transcript of those 2 s, forced-aligned), the model continues for 3 s. Judged by the
recogniser on the 3 s it produced.

| system | valid-word rate | bigram NLL / word (lower is better) | words / s | monologue ↔ audio WER |
|---|---|---|---|---|
| speech LM with inner monologue (released) | **0.64** | **8.65** | 2.44 | 0.69 |
| speech LM, codec only (no text stream) | 0.54 | 9.13 | 2.42 | — |
| random codes through the codec | 0.41 | 9.62 | 4.14 | — |
| the real next 3 s | 0.88 | 7.98 | 2.60 | — |

`valid-word rate` is the share of transcribed words that occur in the training transcripts;
`bigram NLL` is the transcript's negative log-likelihood per word under an add-0.1 word
bigram model of the training transcripts. The bigram column separates the four systems in
the order a listener does; valid-word rate barely separates noise from the codec-only model
because the recogniser hallucinates "a", "the", "of" on noise (4.1 "words" per second).

### Examples (what the judge heard in the prompt / the model's monologue / what the judge heard in the audio it produced / codec-only model on the same prompt / the real next 3 s)

**LJ001-0001**
heard: `printing in the only sense w`
monologue: `omen while the people ch of they received`
asr: `winmen hile the peaper eder they`
codec-only asr: `hich he ton sugges may whe`
real asr: `with which we are at present concerned differs`

**LJ001-0027**
heard: `especially as regards the lower case`
monologue: `to eighteen forty nine five nineteen sixty`
asr: `s to eighteens fortyoiond fivfor nineteen sixty`
codec-only asr: `s of the president's posed and closed one incole off`
real asr: `sletters and type very similar was`

**LJ001-0105**
heard: `america has produced a good many`
monologue: `to that and at least upon the concealed`
asr: `it to that and at tbes upon the con`
codec-only asr: `ihr two way heades caught hor`
real asr: `ha showey books the typography pape`

**LJ001-0183**
heard: `therefore granted well d`
monologue: `allas noious fluct out of the prison and saw`
asr: `dalanc no battits ful luct out of the prison and`
codec-only asr: `thaen dan he tainwhien turns or it`
real asr: `designed type du spacing of the line`

**LJ002-0049**
heard: `leading to two wards`
monologue: `four cases found guilty of the worst`
asr: `four cases pound guoeies of the wor`
codec-only asr: `the secret service f`
real asr: `one of which was thirty six feet by fifteen`

What the monologue model says is in LJSpeech's register and is mostly real words; what it
says is not a continuation of the prompt's sentence (a 24-hour, 4-layer model has a
speech-shaped language model, not a language model), and the monologue sometimes decodes
to a non-word when a word was split across BPE tokens ("allas noious fluct"). The audio
follows the monologue closely enough for the recogniser to recover most of it; the
codec-only model produces the same voice and rhythm with syllables instead of words.

Files: [slm_monologue_0.wav](samples/slm_monologue_0.wav), [slm_codec_only_0.wav](samples/slm_codec_only_0.wav),
[slm_real_0.wav](samples/slm_real_0.wav) (LJ001-0001: 2 s prompt + 3 s by each system / the real audio),
[continue_LJ001-0053_seed0.wav](samples/continue_LJ001-0053_seed0.wav),
[continue_LJ001-0027_seed0.wav](samples/continue_LJ001-0027_seed0.wav) (the Try-it commands).

![continue mel](samples/continue_LJ001-0053_seed0.png)
