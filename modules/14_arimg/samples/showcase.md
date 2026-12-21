# Module 14 showcase: what was kept and why

168 prompts → one sample each with the released unified checkpoint (step 30000; tokenizer step 30000, codebook 1024), cfg 3, temperature 1, seed = 0 + batch offset: 120 held-out COCO val2017 captions (first caption of 120 random images) and 48 colour-template prompts (`a <colour> <noun>`). Every sample was captioned by Module 2's VLM (the judge, fed the 64x64 sample upsampled to 224) and the judge's caption was scored against the prompt.

Selection: a val-caption sample **passes** when the judge's caption contains the prompt's main noun (`main_noun`: the first COCO-style object/scene noun of the prompt). Among the passes, one example per main noun, ranked by the fraction of the prompt's content words the judge repeated (`cw_precision`), then by the sharpness proxy; the top 8 are kept. The judge is itself imperfect (BLEU-1 0.62 on real 224-px photos, less on upsampled 64-px images), so the pass rate below is a lower bound on what a human would accept and an upper bound on nothing; the real-photo row says how often the judge recovers the main noun when the picture is real.

| file | prompt | judge caption | shared content words | precision | sharpness |
|---|---|---|---|---|---|
| showcase_0.gif | A white bath tub sitting next to a toilet. | A white toilet sitting next to a white bath tub. | white, bath, tub, toilet | 1.00 | 0.014 |
| showcase_1.gif | A man riding a motorcycle with a woman on back of it. | A man sitting on a motorcycle with a dog in his lap. | man, motorcycle | 0.67 | 0.174 |
| showcase_2.gif | A baseball player pitching a baseball on a field. | A baseball player is getting ready to hit a ball. | baseball, player | 0.50 | 0.069 |
| showcase_3.gif | A bunch of mini bananas are hanging above a bowl of apples and oranges. | A close up of a bowl of fruit with bananas and apples. | banana, bowl, apple | 0.50 | 0.069 |
| showcase_4.gif | A bathroom sink and mirror reflecting the shower and bathtub. | A bathroom with a toilet, sink and shower. | bathroom, sink, shower | 0.50 | 0.047 |
| showcase_5.gif | The black cat with white patches is sleeping on a computer keyboard. | A woman holding a black and white cat. | black, cat, white | 0.43 | 0.028 |
| showcase_6.gif | A vase filled with yellow and white flowers. | A green vase with a flower and a banana. | vase, flower | 0.40 | 0.060 |
| showcase_7.gif | Giraffes and a bird behind a chain link fence at a zoo | A couple of people feeding a giraffe in a zoo. | giraffe, zoo | 0.33 | 0.105 |

Across the 120 val-caption samples: main noun recovered by the judge 20/120 (17%), mean content-word precision 0.11, mean sharpness 0.077. Baselines on the same prompts: the **real photo** of each caption gets its main noun recovered 42/120 (35%) with precision 0.21 and sharpness 0.126 (the judge's ceiling at 64 px); scoring each sample against the **wrong (shifted) prompt** gives 3/120 (2%) and precision 0.01 (chance).

Across the 48 colour-template prompts: colour check passed 22/48 (46%), noun recovered by the judge 9/48 (19%).

Honest reading: at 64x64 with a 27M-parameter unified model (a 4-layer, 512-wide LM) the samples get the colour palette and the coarse layout of the caption (sky above, grass or road below, a blob of the right colour in the middle) and rarely a recognisable object; the judge most often agrees on scene nouns (street, field, beach, water, snow, grass, table) and on large animals or vehicles, and the kept examples are the model's good side.

Worst val-caption samples (judge caption shares nothing with the prompt):

- “Cattle grazing on grass near a lake surrounded by mountain..” → judge: “A man is flying a kite on a beach.” (sharpness 0.017)
- “a skier is prepared to go down a mountain.” → judge: “A couple of men riding skis down a snow covered slope.” (sharpness 0.027)
- “A hot dog with mustard is next to a bottle of soda.” → judge: “A small bird sitting on a table next to a piece of food.” (sharpness 0.030)
- “A person on a board holding a para sail rope over a snow field.” → judge: “A man flying through the air while riding a snowboard.” (sharpness 0.032)
- “A room with many medical supplies in it.” → judge: “A bed with a purple bedspread and a night stand.” (sharpness 0.033)
- “A duck swims in some water near some vegetation.” → judge: “A cow is standing in a green field.” (sharpness 0.036)

Template prompts the colour check failed:

- “a red bus” → judge: “A man riding a red motorcycle on a race track.”
- “a red train” → judge: “A man standing in a field flying a kite.”
- “a red kite” → judge: “A group of people flying kites on a beach.”
- “a red boat” → judge: “A blue bowl filled with water and a small green frog.”
- “a yellow umbrella” → judge: “A man riding a skateboard down the side of a ramp.”
- “a yellow kite” → judge: “A plane flying over a beach with a mountain in the background.”
- “a yellow boat” → judge: “A yellow and white boat on a beach.”
- “a yellow fire hydrant” → judge: “A person holding a banana in their hand.”
