# Module 6 showcase: what was kept and why

ASR checkpoint step 30000, TTS checkpoint step 40000. Every example is held out (every 26th LJSpeech clip by id is never trained on). Scores are per-utterance word error rate against the known text: the clip's reference transcript for ASR, the input sentence for the round trip.

**Selection.** ASR: 64 held-out clips spread over the 504; keep 4 with WER 0, spread over sentence length. Round trip: the first 50 held-out sentences (the same set as `speech_train roundtrip`, seed 0); keep the 4 lowest-WER ones, spread over length. The gallery WER is therefore 0 by construction; the population numbers are below.

## Kept: ASR (recording → transcript)

| file | clip | audio | words | reference transcript | model transcript | WER |
|---|---|---|---|---|---|---|
| showcase_0.gif | LJ034-0134 | 3.1 s | 6 | shortly after the assassination brennan noticed | shortly after the assassination brennan noticed | 0% |
| showcase_1.gif | LJ037-0034 | 3.5 s | 12 | as a result they did not take him to the police station | as a result they did not take him to the police station | 0% |
| showcase_2.gif | LJ012-0076 | 6.3 s | 18 | there was an increase rather than an abatement in jewel and bullion robberies in the years immediately following | there was an increase rather than an abatement in jewel and bullion robberies in the years immediately following | 0% |
| showcase_3.gif | LJ014-0058 | 9.5 s | 25 | these great criminals suffered at horsemonger lane jail but they were tried at the central criminal court and were for some time inmates of newgate | these great criminals suffered at horsemonger lane jail but they were tried at the central criminal court and were for some time inmates of newgate | 0% |

## Kept: round trip (sentence → TTS → Griffin-Lim → ASR → sentence)

| file | sentence id | sentence in | TTS frames (reference recording) | transcript back | WER | audio |
|---|---|---|---|---|---|---|
| showcase_4.gif | LJ003-0050 | one those awaiting trial | 148 (212) | one those awaiting trial | 0% | `data/speech/play/showcase_rt_0.wav` |
| showcase_5.gif | LJ005-0104 | the progress of improvement was certainly extremely slow | 300 (269) | the progress of improvement was certainly extremely slow | 0% | `data/speech/play/showcase_rt_1.wav` |
| showcase_6.gif | LJ002-0075 | and who are therefore lodged apart from all other districts of the jail end quote | 440 (401) | and who are therefore lodged apart from all other districts of the jail end quote | 0% | `data/speech/play/showcase_rt_2.wav` |
| showcase_7.gif | LJ001-0183 | therefore granted well designed type due spacing of the lines and words and proper position of the page on the paper | 568 (741) | therefore granted well designed type due spacing of the lines and words and proper position of the page on the paper | 0% | `data/speech/play/showcase_rt_3.wav` |

## All candidates

- ASR: 64 candidates: WER 0 on 30, WER ≤ 10% on 48, median per-utterance WER 4.3%, corpus WER 7.4%. The released held-out number over all 504 clips is 5.7%.
- Round trip: 50 candidates: WER 0 on 4, WER ≤ 10% on 12, median per-utterance WER 18.8%, corpus WER 23.6%. The released number over these 50 sentences is 20.9%; the gap is the prenet-dropout draw (`roundtrip` does not seed it), which moves the corpus WER by a few points and the per-sentence result by much more: LJ001-0183 has two dropped words in `speech_samples.md` and none here.
- Round-trip clips where the stop token never fired (hit 300 decoder steps): 0.

## Worst ASR candidates (not kept; reference / model)

- **LJ028-0205** WER 39%  
  ref: `in the month tammuz when cyrus fought the troops of akkad babylonia at opis on the river salsallat`  
  hyp: `in the month temues when cyrus fought the troopsof a kid babylonia at opnus on the river so salit`
- **LJ007-0095** WER 33%  
  ref: `prisoners indeed were known to boast that they had saved their necks by feigning insanity`  
  hyp: `prisoners indeed were nown to bost that they had save their next by faining insanity`
- **LJ009-0262** WER 33%  
  ref: `the crowd vociferously yelled their disapproval and at length`  
  hyp: `the crowd was sifferously yeld their disapproval and at length`
- **LJ028-0022** WER 29%  
  ref: `day after day you travel on scorched by the heat of noon day shivering in the chill winds of the night`  
  hyp: `day afterday you travelon scorched by the heat of newn day shivering in the chill wins of the night`
- **LJ036-0070** WER 23%  
  ref: `rather than wait for one which stopped across the street from his roominghouse`  
  hyp: `rather than wit for the one whch stopped across the street from his roominghouse`

## Worst round-trip candidates (not kept; sentence in / transcript back)

- **LJ004-0014** WER 105%, 688 generated frames vs 854 in the recording  
  in:  `filthiness severity or neglect many new dungeons had aggravated the evils against which his sagacity could not but remonstrate`  
  out: `filthinist severity or neglengeons had egrave at gievils ad inst which is sate it suini cos citit fould not but her montpet here monstrate`
- **LJ003-0206** WER 67%, 584 generated frames vs 633 in the recording  
  in:  `and their gibes and jollity counteracted the ordinary's counsels or the independent preacher's earnest prayers`  
  out: `and their gebves an jolity counterrected hordinaries counsels or the indepent preatures er ust prayers`
- **LJ005-0156** WER 62%, 240 generated frames vs 361 in the recording  
  in:  `in others meat soup gruel beer were given`  
  out: `in others meet soak grewvbir were given ifnm`
- **LJ004-0249** WER 54%, 560 generated frames vs 506 in the recording  
  in:  `as the prison discipline society pertinently observed in a report dated eighteen twenty`  
  out: `as the prison discipline society pertently observed ated eighteen twenty teen twenty eighteen twent`
- **LJ002-0258** WER 53%, 560 generated frames vs 704 in the recording  
  in:  `bad language quarreling throwing water over one another was forbidden on pain of fine and being sent to coventry`  
  out: `that language quareling throwing water over one another was forbiddenon pain on pain offan cent coventry`

Gallery: `showcase_gallery.gif`, 30 frames, mel revealed at 2× real time, last frame held 1.5 s.
