# Module 10 showcase: what was kept and why

120 held-out Flickr8k test pairs drawn with seed 0 (60 matched, 60 deliberately mismatched: the spoken caption describes a different test photo). For each, the released checkpoint transcribed the speech (greedy), captioned the photo (greedy) and answered “does the speech match the picture?”. Scores: WER of the transcript against what the speaker said, BLEU-1 of the caption against the photo's five reference captions, and whether the yes/no verdict matches the true pairing.

**Kept** when the verdict is right with P(yes) at least 0.25 from 0.5, the transcript has WER ≤ 0.15, and at least 60% of the caption's content words (stop words dropped) occur in the photo's references (BLEU-1 alone lets “a man is holding a skateboard on a ramp” through for a boy with a fishing rod, on articles and prepositions). Matched and mismatched pairs alternate, no photo or caption twice, ordered by caption precision, then WER, then confidence.

| file | pair | what the speaker said | transcript | WER | caption | words in refs | BLEU-1 | P(yes) | truth |
|---|---|---|---|---|---|---|---|---|---|
| showcase_0.gif | matched | a surfer is riding a wave | a surfer is riding a wave | 0.00 | A man riding a wave on a surfboard. | 75% | 0.75 | 1.00 → yes | yes |
| showcase_1.gif | mismatched | a man with a white shirt and helmet is climbing a mountain | a man with a white shirt and helmet is climbing a mountain | 0.00 | A young man is doing a trick on a skateboard. | 80% | 0.90 | 0.00 → no | no |
| showcase_2.gif | matched | a black dog with a purple collar running | a black dog with a purple collar running | 0.00 | A black dog with a purple collar is playing with a purple frisbee. | 71% | 0.59 | 0.88 → yes | yes |
| showcase_3.gif | mismatched | a girl in a blue hoodie is carrying a brown bag | a girl in a blue hoodie is carrying a brown bag | 0.00 | A man in a black suit and a red tie. | 80% | 0.81 | 0.14 → no | no |
| showcase_4.gif | matched | a baseball player attempts to catch a ball while another runs towards the base | a baseball player attempts to catch a ball while another runs toward the base | 0.07 | A baseball player is swinging a bat at a ball. | 60% | 0.49 | 0.99 → yes | yes |
| showcase_5.gif | mismatched | an asian girl performs a routine with two red flags in a square | an asian girl performs a retaining with two red flags in a square | 0.08 | A brown and white dog standing on a field. | 80% | 0.78 | 0.00 → no | no |
| showcase_6.gif | matched | a little girl and boy play in the sand on the beach | a little girl and boy play in the sand at the beach | 0.08 | A little boy is holding a kite in the sand. | 60% | 0.60 | 0.95 → yes | yes |
| showcase_7.gif | mismatched | a boy standing on railing | a boy standing on railing | 0.00 | A group of three men standing next to each other. | 75% | 0.60 | 0.00 → no | no |

Over all 120 candidates: verdict correct 100/120 (83%; matched 75%, mismatched 92%); transcript WER median 0.00, mean 0.10, 63 of 120 exact, 91 with WER ≤ 0.15, worst 1.93; caption content-word precision median 25% (14 of 120 at or above 60%), BLEU-1 median 0.45, mean 0.48. 10/120 candidates passed every keep criterion; 8 were rendered.

Wav files are under `$NANO_DATA/omni/raw/flickr_audio/wavs/`, photos under `$NANO_DATA/omni/raw/flickr8k/Flicker8k_Dataset/` (e.g. `raw/flickr_audio/wavs/3071676551_a65741e372_2.wav` + `raw/flickr8k/Flicker8k_Dataset/3071676551_a65741e372.jpg`).

Wrong verdicts (not kept):

- matched pair, P(yes) = 0.00: said “two men sit on a chairlift”, photo captioned “A man is skiing down a snowy hill.” (a reference: “a man rides a ski lift up a mountain”)
- matched pair, P(yes) = 0.00: said “a man and a woman looking at a red sculpture”, photo captioned “A stop sign with a street sign on it.” (a reference: “a couple looking at a red sculpture”)
- mismatched pair, P(yes) = 0.99: said “a dog pauses in the bushes”, photo captioned “A man is feeding a cow in a field.” (a reference: “a mama bear and its cub are growling directly at one another”)
- matched pair, P(yes) = 0.01: said “a boy plays in the sand”, photo captioned “A man with a beard and a beard and a woman in a dress.” (a reference: “a black boy in orange and white trucks on playing in the sand”)

Worst transcripts (not kept):

- WER 1.93: said “an african american woman dressed in orange is hitting a tennis ball with a racquet”, heard “an african american woman dressed in orange is hitting a tennis ball with a racket with a racket with a racket with a racket with a racket with a racket with a racket with a tennis ball with a racket in the back”
- WER 0.46: said “little girls sitting in a circle on wooden floor surrounded by observer area”, heard “a little girl sitting in the circle on wooden floor surrounded by adults eating food”
- WER 0.43: said “the girl skies down the snowy mountain”, heard “a girl skyed down a snowy mountain”
- WER 0.43: said “someone is airborne on a turquoise bicycle”, heard “someone is airborne on a trick while his bicycle”

Worst captions (not kept):

- 0% of its words in the references (BLEU-1 0.11): “A man is feeding a cow in a field.” (a reference: “a mama bear and its cub are growling directly at one another”)
- 0% of its words in the references (BLEU-1 0.14): “A man and a woman standing next to each other holding tennis rackets.” (a reference: “twin girls in orange shirts and green pants are jumping”)
- 0% of its words in the references (BLEU-1 0.18): “A bird is sitting on a branch of a tree.” (a reference: “the iguanas wrestled along the rocky water bank”)
