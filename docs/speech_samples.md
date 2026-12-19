# Speech tutorial: what the trained models produce

ASR run `asr_full`: layers=8, d_model=384, heads=6, d_ff=1536, steps=30000, lr=0.001, max_frames=40000, 55 min on one H200 (shared GPU).

TTS run `tts_full`: layers=6, d_model=384, heads=6, d_ff=1536, r=4, steps=40000, lr=0.0005, max_frames=24000, 34 min on the same GPU, concurrently.

## ASR on the 504 held-out clips

| metric | value |
|---|---|
| WER, greedy | 0.057 |
| CER, greedy | 0.013 |
| WER, prefix beam search (first 100 clips) | 0.062 |
| WER, greedy (same 100 clips) | 0.063 |

### Transcripts (reference / hypothesis)

**LJ001-0001**  
ref: `printing in the only sense with which we are at present concerned differs from most if not from all the arts and crafts represented in the exhibition`  
hyp: `printing in the only sentse with which we are at present concerned differs fro most if not from all the arts en crafts represented in the exhibition`

**LJ001-0027**  
ref: `especially as regards the lower case letters and type very similar was used during the next fifteen or twenty years not only by schoeffer`  
hyp: `especially as regards the lower case letters and type very similar was used during the next fifteen or twenty years not only by shoffer`

**LJ001-0053**  
ref: `they must be considered to have ended the age of fine printing in italy`  
hyp: `they must be considered to have ended the age of fine printing in italy`

**LJ001-0079**  
ref: `caslon's type is clear and neat and fairly well designed`  
hyp: `caslon's type is clear and neat and fairly well designed`

**LJ001-0105**  
ref: `america has produced a good many showy books the typography paper and illustrations of which are however all wrong`  
hyp: `america has produced a good many showey books the typography paper and illustrations of which are however all wrong`

**LJ001-0131**  
ref: `the size known as long primer ought to be the smallest size used in a book meant to be read`  
hyp: `the size known as long primer ought to be the smallest size used in a book ment to be read`

**LJ001-0157**  
ref: `of this it may be said that though there is some good paper made now`  
hyp: `of this it may be said that though there is some good paper made now`

**LJ001-0183**  
ref: `therefore granted well designed type due spacing of the lines and words and proper position of the page on the paper`  
hyp: `therefore granted well designed type duc spacing of the lines and words and proper position of the page on the paper`

## TTS round trip: text → TTS → Griffin-Lim → ASR → text

50 held-out sentences synthesised and transcribed by the ASR model above.

| metric | value |
|---|---|
| round-trip WER (synthetic speech) | 0.209 |
| ASR WER on the real recordings of the same sentences (judge's own error) | 0.046 |
| mean generated frames / mean reference frames | 476 / 562 |

The generated clips run about 15% short on average. On the short sentences every word is
present and the model is simply speaking faster; on the long ones (LJ001-0183 below) words
are skipped. One direct measurement: `say` on the LJ001-0053 sentence returns 324 frames
(3.76 s; stop token after 81 decoder steps) against the 395-frame (4.58 s) recording, with
0.10 s of trailing silence against the recording's 0.09 s, and transcribes back as
`they must be considered to have inded the age of fine printing in italy`. The §6 Notice
in `speech_tutorial.md` separates the stop-token threshold (positive weight 8 makes it fire
at a true stop probability of about 0.11) from the speaking-rate effect, which is the
larger one.

### Examples (text / what the recogniser heard in the synthetic audio / what it heard in the real audio)

**LJ001-0001** (748 generated frames, 832 reference)  
text: `printing in the only sense with which we are at present concerned differs from most if not from all the arts and crafts represented in the exhibition`  
TTS→ASR: `printing in the only sense with which we r t tresent concerned effors from most if not from all the arts and craft represented in the exhbition`  
real→ASR: `printing in the only sentse with which we are at present concerned differs fro most if not from all the arts en crafts represented in the exhibition`

![mel 0](speech_samples/tts_0.png)
audio: `docs/speech_samples/tts_0.wav`

**LJ001-0027** (724 generated frames, 831 reference)  
text: `especially as regards the lower case letters and type very similar was used during the next fifteen or twenty years not only by schoeffer`  
TTS→ASR: `especially as regards the lower case letters and type very similar was used during the next fifteen or twenty years not only by shofer`  
real→ASR: `especially as regards the lower case letters and type very similar was used during the next fifteen or twenty years not only by showffer`

![mel 1](speech_samples/tts_1.png)
audio: `docs/speech_samples/tts_1.wav`

**LJ001-0053** (320 generated frames, 395 reference)  
text: `they must be considered to have ended the age of fine printing in italy`  
TTS→ASR: `they must be considerd to have ended the age of fine printing in italy`  
real→ASR: `they must be considered to have ended the age of fine printing in italy`

![mel 2](speech_samples/tts_2.png)
audio: `docs/speech_samples/tts_2.wav`

**LJ001-0079** (332 generated frames, 381 reference)  
text: `caslon's type is clear and neat and fairly well designed`  
TTS→ASR: `caslin's type is clear and neat and fairly well designed`  
real→ASR: `caslon's type is clear and neat and fairly well designed`

![mel 3](speech_samples/tts_3.png)
audio: `docs/speech_samples/tts_3.wav`

**LJ001-0105** (608 generated frames, 736 reference)  
text: `america has produced a good many showy books the typography paper and illustrations of which are however all wrong`  
TTS→ASR: `america has produced a good many showiy books the typographi paper and illustrations of which a rowover all wrong room`  
real→ASR: `america has produced a good many showey books the typography paper and illustrations of which are however all wrong`

![mel 4](speech_samples/tts_4.png)
audio: `docs/speech_samples/tts_4.wav`

**LJ001-0131** (480 generated frames, 560 reference)  
text: `the size known as long primer ought to be the smallest size used in a book meant to be read`  
TTS→ASR: `the size known as long primer out to be the smallst size used in a book beiant to be reate`  
real→ASR: `the size known as long primer ought to be the smallest size used in a book ment to be read`

**LJ001-0157** (308 generated frames, 383 reference)  
text: `of this it may be said that though there is some good paper made now`  
TTS→ASR: `a this it may be said that though there is some good paper made nowm`  
real→ASR: `of this it may be said that though there is some good paper made now`

**LJ001-0183** (536 generated frames, 741 reference)  
text: `therefore granted well designed type due spacing of the lines and words and proper position of the page on the paper`  
TTS→ASR: `therefore granted well designed i due spacing of the lines and proper position of the page on the paper`  
real→ASR: `therefore granted well designed type duc spacing of the lines and words and proper position of the page on the paper`

## Try it yourself

`python -m nano_everything.speech_train say --text "The quick brown fox jumps over the lazy dog." --out docs/speech_samples/say_fox.wav`
produced `say_fox.wav` / `say_fox.png` (268 frames, 3.1 s); `transcribe` on that file returns
"the quickbrown fox jumps over the lasy dob". Commands, checkpoint paths and more output are in
the "Try it" section of `speech_tutorial.md`.

![say_fox](speech_samples/say_fox.png)
