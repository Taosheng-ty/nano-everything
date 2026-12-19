# Module 11 showcase: what was kept and why

Judge: Module 6's CTC recogniser (`data/speech/ckpt/asr.pt`) on held-out LJSpeech clips (the Module 6 validation split, never seen by the codec, the speech LM or the recogniser). Every transcript below is verbatim.

## Codec round trip (48 held-out clips)

Selection: the recogniser's transcript of the 4 kbps reconstruction (8 codebooks) is **identical** to its transcript of the original, the recogniser is also exact on the original (so the line shown is both the true text and what it heard), 3-7 s long; four spread over that length range.

- identical transcript at 4 kbps: **28/48** clips (27/48 of the originals are transcribed exactly); identical even at 0.5 kbps: 7/48 (3 of the 4 kept, so the 0.5 kbps degradation is mostly audible and visible in the mel, not in the transcript)
- corpus WER vs the true text: original 0.045, 4 kbps 0.057, 0.5 kbps 0.156
- mean mel distance: 0.826 at 4 kbps, 1.079 at 0.5 kbps

| file | clip | length | true text = recogniser on original = recogniser at 4 kbps | recogniser at 0.5 kbps |
|---|---|---|---|---|
| showcase_codec_0.gif | LJ005-0104 | 3.12 s | the progress of improvement was certainly extremely slow | the progress of improvement was certainly extremely slow |
| showcase_codec_1.gif | LJ001-0157 | 4.44 s | of this it may be said that though there is some good paper made now | of this it may ae said that nor there is some good paper made now |
| showcase_codec_2.gif | LJ002-0049 | 5.15 s | leading to two wards one of which was thirty six feet by fifteen | leading to two wards one of which was thirty six feet by fifteen |
| showcase_codec_3.gif | LJ002-0310 | 6.60 s | that debtors who could afford the cabin and master's side were not permitted to share in the prison charities | that debtors who could afford the cabin and master's side were not permitted to share in the prison charities |

Worst clips at 4 kbps (most word edits between the two transcripts; not kept):

- LJ004-0197 (7.8 s), 6 word edit(s) in 19 words
  - original: `no idleness was permitted among the inmates trades were taught or prisoners were allowed o follo therown if suitable`
  - 4 kbps: `no idleness was permitted amon the inmates trades were taught or prisoners were allowedt follo ther own its suitable`
- LJ001-0001 (9.7 s), 2 word edit(s) in 27 words
  - original: `printing in the only sentse with which we are at present concerned differs fro most if not from all the arts an crafts represented in the exhibition`
  - 4 kbps: `printing in the only sentse with which we are at present concerned differs fro most if not from all the artsen crafts represented in the exhibition`
- LJ002-0154 (9.0 s), 2 word edit(s) in 19 words
  - original: `thus amongst others thomas blackburn had been committed on october fifteenth for a debt of one shilling five pence`
  - 4 kbps: `thus amongst others thomas black burn had been committed on october fifteenth for a debt of one shilling five pence`
- LJ003-0102 (8.8 s), 2 word edit(s) in 19 words
  - original: `mr buxton in the work already quoted instances andnother grieves case of the horrors of indiscriminate association in newgate`
  - 4 kbps: `mr buxton in the work already quoted instances another grieveus case of the horrors of indiscriminate association in newgate`
- LJ003-0206 (7.3 s), 2 word edit(s) in 15 words
  - original: `and their jibes and jolity counteracted the ordinary's counsels or the independent preatures earnest prayers`
  - 4 kbps: `and their jibes and jolity counter acted the ordinary's counsels or the independent preatures earnest prayers`

## Speech continuation (80 candidates: 40 held-out prompts × seeds [0, 1])

The first 2 s of a held-out clip are the prompt (its text stream is the recogniser's transcript of those 2 s, forced-aligned); the speech LM (`slm.pt`, inner monologue) produces 3 s more at temperature 0.8, top-k 50. Score: fraction of the words the recogniser hears in the continuation that are words of the LJSpeech training transcripts (13905 word types). Selection: the highest valid-word rate with at least 3 words, one example per prompt.

- valid-word rate over all 80 candidates: mean 0.62, median 0.67; all words valid (≥ 3 words): **1/80**; ≥ 0.75: 23/80; ≤ 0.25: 3/80
- words heard per 3 s continuation: mean 7.2 (min 0, max 11)
- the same score on the reader's real next 3 s (recogniser on real speech): mean 0.86
- the words are LJSpeech's register, not a continuation of the sentence: valid words, not sentences. Compare each row's transcript with what the reader actually said next.

| file | clip | seed | prompt (recogniser) | monologue | recogniser on the continuation | valid words | reader actually said |
|---|---|---|---|---|---|---|---|
| showcase_continue_0.gif | LJ003-0337 | 1 | were a metropolitan prison erec | is not form at eight nineteen sixty | her is not farm at eight nineteen six | 8/8 | did on the same lines with all the space |
| showcase_continue_1.gif | LJ002-0310 | 1 | that debtors who could afford the cabi | this period and that she was only a there dport | n this puriod and that she was only that there du | 10/11 | n and master's side were not permitted to share in |
| showcase_continue_2.gif | LJ003-0206 | 1 | and their jibes and jolity count | the city full of which he did not have thirty | m the cittl fall of which he did not have third | 10/11 | per acted the ordinary's counsels or the ind |
| showcase_continue_3.gif | LJ005-0208 | 1 | the only aperture through which | out of the right eight lee oswald was on the fifth | out of the raghk eight lee oswald was on the fact  | 10/11 | harer could be admitted being an iron grating  |

Worst candidates (lowest valid-word rate; not kept):

- LJ002-0258 seed 1: prompt `bad language quarreling` → monologue ``, recogniser heard `` (0/0 valid)
- LJ001-0131 seed 1: prompt `the size known as long prim` → monologue `mrenfield buncher's name`, recogniser heard `m mrn charf imented binthrsn nae` (1/6 valid)
- LJ002-0310 seed 0: prompt `that debtors who could afford the cabi` → monologue `just etc representing and they brought in`, recogniser heard `un juos theteti pervincent a bra` (1/6 valid)
- LJ002-0336 seed 1: prompt `indeed the place with its ow` → monologue `to a mamitous and the general women`, recogniser heard `orto mayn mittin and the mannral witn ` (2/7 valid)
- LJ001-0105 seed 1: prompt `america has produced a good many` → monologue `still the other federal attentive`, recogniser heard `ie stips an oher federal betexive` (2/6 valid)
- LJ004-0014 seed 0: prompt `filthiness severity or` → monologue `lin five jurisdiction seventeen all of`, recogniser heard `hr bife the jourstoyn seventye a` (2/6 valid)

Audio of the kept examples (16 kHz WAV):

- `/mnt/nvme/toyng/data/audio/play/showcase_codec_LJ005-0104_nq8.wav`
- `/mnt/nvme/toyng/data/audio/play/showcase_codec_LJ005-0104_nq1.wav`
- `/mnt/nvme/toyng/data/audio/play/showcase_codec_LJ001-0157_nq8.wav`
- `/mnt/nvme/toyng/data/audio/play/showcase_codec_LJ001-0157_nq1.wav`
- `/mnt/nvme/toyng/data/audio/play/showcase_codec_LJ002-0049_nq8.wav`
- `/mnt/nvme/toyng/data/audio/play/showcase_codec_LJ002-0049_nq1.wav`
- `/mnt/nvme/toyng/data/audio/play/showcase_codec_LJ002-0310_nq8.wav`
- `/mnt/nvme/toyng/data/audio/play/showcase_codec_LJ002-0310_nq1.wav`
- `/mnt/nvme/toyng/data/audio/play/showcase_continue_LJ003-0337_seed1.wav`
- `/mnt/nvme/toyng/data/audio/play/showcase_continue_LJ002-0310_seed1.wav`
- `/mnt/nvme/toyng/data/audio/play/showcase_continue_LJ003-0206_seed1.wav`
- `/mnt/nvme/toyng/data/audio/play/showcase_continue_LJ005-0208_seed1.wav`
