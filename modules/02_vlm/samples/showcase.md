# Module 2 showcase: what was kept and why

200 held-out COCO val2017 images (random draw, seed 0) captioned greedily with the released checkpoint, exactly as `play` preprocesses them (short side 256 px, centre crop 224). Each caption is scored against its 5 human references with the module's own metric (`corpus_bleu` in `nano_everything/vlm/reference.py`, here per image). Corpus BLEU-1 / BLEU-4 over these 200: 0.621 / 0.205 (released 5000-image eval: 0.616 / 0.208).

**Selection is by metric, so this gallery shows the model's good side on purpose.** A caption passes if it is a well-formed sentence (capitalised, 5-20 words, ends with a period so it was not cut off, no word repeated back to back, no content word used three times) and its per-image BLEU-1 is at least 0.7. Of the passing captions the 6 with the highest per-image BLEU-2 are kept, skipping any whose content words overlap an already kept caption by half or more, so six different scenes are shown. The unselected draw with the misses left in is `modules/02_vlm/samples.md`.

| file | image | caption | BLEU-1 | BLEU-2 | BLEU-4 | content words in a reference |
|---|---|---|---|---|---|---|
| showcase_0.gif | 000000053626.jpg | A group of people standing on top of a snow covered slope. | 1.00 | 1.00 | 0.91 | 100% |
| showcase_1.gif | 000000549055.jpg | A man riding a wave on top of a surfboard. | 1.00 | 1.00 | 1.00 | 100% |
| showcase_2.gif | 000000183391.jpg | A man holding a tennis racquet on a tennis court. | 1.00 | 0.94 | 0.79 | 100% |
| showcase_3.gif | 000000447917.jpg | A group of young children playing a game of soccer. | 1.00 | 0.94 | 0.70 | 100% |
| showcase_4.gif | 000000111179.jpg | A clock tower with a weather vane on top of it. | 1.00 | 0.89 | 0.72 | 100% |
| showcase_5.gif | 000000190140.jpg | A dog is sitting in a boat with a man. | 1.00 | 0.88 | 0.41 | 100% |

Pass rate: 64/200 = 32% of all candidates pass (well-formed 199/200, BLEU-1 >= 0.7: 64/200). Per-image BLEU-1 distribution: min 0.20, quartiles 0.50 / 0.62 / 0.71, max 1.00; 16 captions score 0.9 or better, 49 score below 0.5. Mean caption length 9.8 words; 185/200 distinct captions.

A high BLEU-1 means the words are plausible COCO caption words that appear in some reference; it does not guarantee the caption describes the picture, which is why the gallery shows the image and a reference next to each caption so the reader can judge.

Worst candidates by per-image BLEU-1 (not kept):

- 000000370042.jpg: generated "A man riding a horse next to a blue fence." (BLEU-1 0.20); a human wrote "Large assortment of small and large vases displayed outdoors." / "A pile of clay and gold vases sitting in a yard."
- 000000398905.jpg: generated "A woman holding a Nintendo Wii game controller." (BLEU-1 0.25); a human wrote "A person is sitting at a keyboard near a microphone." / "A man with a beard playing a keyboard on stage."
- 000000121506.jpg: generated "A woman sitting on a bench in front of a garden." (BLEU-1 0.27); a human wrote "A wooden table with an inverted umbrella on it." / "A beige outdoor umbrella is blown upside down."
- 000000097230.jpg: generated "A herd of elephants walking across a dry grass field." (BLEU-1 0.30); a human wrote "Two elephants are eating some leaves by the road." / "There are two elephants standing in tall brush"
- 000000178618.jpg: generated "A man riding a dirt bike on a dirt road." (BLEU-1 0.30); a human wrote "A dust cloud has formed in front of an elephant." / "An elephant standing in a dust filled field."
