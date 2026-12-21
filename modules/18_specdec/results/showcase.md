# Module 18 showcase: what was kept and why

16 fixed TinyStories-style prompts, each continued for 64 tokens by the frozen target with the released DFlash drafter (`data/specdec/ckpt/dflash.pt`, block 16, 2 draft layers, greedy verification). Every output was compared token for token with the plain greedy loop: **16/16 identical** (speculative decoding is lossless by construction; this is the check that the implementation is).

**Selection criterion.** Prompts are ranked by τ, the number of tokens committed per verification step (accepted drafts + the target's own bonus or correction token). The gallery shows the **median-τ prompt** and the **best-τ prompt**; nothing is hand-picked. Each verification step is two frames: the 15 drafts appear dimmed, then accepted drafts turn green, the first rejected draft turns red (struck through) and the target's token is appended in blue.

Mean τ over the 16 prompts: **2.98** (median 2.98, min 2.46, max 3.56); mean acceptance rate 14% of 15 drafts per step; the training script measured τ 3.05 on 16 held-out validation openings of 128 tokens.

| # | prompt | τ | acceptance | steps | lossless | shown |
|---|---|---|---|---|---|---|
| 1 | Once upon a time, a little dog named Max | 2.78 | 12% | 23 | yes |  |
| 2 | Lily found a shiny red ball in the garden. | 2.67 | 11% | 24 | yes |  |
| 3 | Tom and his mom went to the park to | 3.37 | 16% | 19 | yes |  |
| 4 | The little bird could not fly, so | 2.78 | 12% | 23 | yes |  |
| 5 | One day, a kind girl named Mia saw a cat stuck in a tree. | 3.56 | 18% | 18 | yes | best |
| 6 | Ben was sad because his toy car was broken. | 3.20 | 15% | 20 | yes |  |
| 7 | It was a sunny day and Sam wanted to go to the beach. | 3.05 | 14% | 21 | yes | median |
| 8 | A big bear lived in a cave near the river. | 3.05 | 14% | 21 | yes |  |
| 9 | Anna baked a cake for her friend's birthday. | 2.67 | 12% | 24 | yes |  |
| 10 | The frog jumped into the pond and | 2.91 | 13% | 22 | yes |  |
| 11 | Mom said, "Do not touch the hot stove," but Tim | 2.91 | 14% | 22 | yes |  |
| 12 | Every night, the old owl sat on the tree and | 2.67 | 11% | 24 | yes |  |
| 13 | Sara and her brother built a tall tower with blocks. | 2.46 | 10% | 26 | yes |  |
| 14 | The little fish was lost in the big sea. | 3.20 | 16% | 20 | yes |  |
| 15 | Jack wanted to ride his new bike, but it was raining. | 3.37 | 17% | 19 | yes |  |
| 16 | A tiny mouse found a big piece of cheese in the kitchen. | 3.05 | 14% | 21 | yes |  |

**Worst prompt** (τ 2.46): “Sara and her brother built a tall tower with blocks.” → “They were very proud of their tower. They wanted to show it to their mom and dad.
But when they got to the living room, they saw that their tower was gone. They looked around and saw their dog, Spot, running towards them. Spot had knocked over their tower and made it fall. The blocks”

The low-τ prompts are the ones where the target's greedy continuation changes direction mid-sentence (a new character, a quotation), which no drafter can see coming from the anchor alone; the high-τ prompts are formulaic openings where whole clauses are accepted at once.

Regenerate with `python modules/18_specdec/make_showcase.py`.
