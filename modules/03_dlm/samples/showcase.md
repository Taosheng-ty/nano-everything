# Module 3 showcase: what was kept and why

90 candidates generated with the released checkpoint (step 100000): 12 continuation prompts × 3 seeds (64 tokens, 32 steps, low-confidence remasking, temperature 0.7, top-p 0.95) and 18 fill-in-the-middle sentences × 3 seeds (`--hole-len auto`: 1..6 [MASK]s, greedy + 4 samples per length, the exact conditional NLL bound picks the fill).

**Checks** (all must pass):

- *valid words*: every word of the generated span occurs in the TinyStories validation split (a dictionary of word forms decoded from `data/dlm/tinystories_valid_ids.npy`);
- *NLL bound*: continuation — the model's own conditional bound on the kept span (LLaDA fixed-count estimator, 64 Monte-Carlo masks) must be ≤ 2.0 nats/token (the validation bound is 1.62); infill — the exact conditional bound of the fill given both sides must be ≤ 4.0 nats in total (the model gives its own fill at least ~2% probability; "could not **high** like the other birds" scores 4.5 and fails);
- *grammar sanity*: no doubled word ("bug bug"), no token three times in a row, no doubled punctuation, balanced quotes, no stray capital (a mid-sentence capitalised word that TinyStories capitalises mid-sentence less than 50% of the time: "a **Happy** for her birthday" fails, "Lily" passes); a continuation must end with sentence punctuation; an infill must stay inside the sentence (no `.`/`!`/`?` and no leading punctuation in the fill: "asked her mom for a **. Her mom agreed** and ate it" fails).

A continuation is a fixed 64-token span, so it normally stops mid-sentence: the span is cut at the last sentence-final punctuation before scoring and the trimmed tail is shown in grey in the GIF (the token count trimmed is in the table). Infill fills are scored whole; the surrounding sentence is the input.

| file | task | input | output | valid words | NLL bound | note |
|---|---|---|---|---|---|---|
| showcase_0.gif | continuation | Sara found a shiny red ball in the garden. | She was so happy. She played with the ball all day long. Sara and the ball became best friends. They played together every day. | 100% | 0.72 nats/token | 29 tokens, 0 trimmed |
| showcase_1.gif | continuation | Tom and his dog went to the park. They | saw a big tree. The dog said, "Let's climb the big tree!" Tom said, "Yes, let's go!" They started to climb the big tree. Tom was very happy. The dog was happy too. They played and had a fun day. | 100% | 0.75 nats/token | 64 tokens, 9 trimmed |
| showcase_2.gif | continuation | Anna wanted to bake a cake for her grandma, but | she did not have any money. She asked her mom if she could have some money, but her mom said no. She said it was too expensive and they could not buy it. Anna was sad and angry. She wanted to bake a cake, but she did not have any money. | 100% | 0.84 nats/token | 64 tokens, 6 trimmed |
| showcase_3.gif | continuation | One day, a little robot woke up in a big forest. He | was very alert and wanted to help his friends. He walked around the forest, looking for his friends. As he walked, he saw a big bear. The bear was big and scary. The robot was scared, but he wanted to help his friends. | 100% | 1.00 nats/token | 64 tokens, 12 trimmed |
| showcase_4.gif | infill | Tim was tired, so he went to his ___ and fell asleep. | Tim was tired, so he went to his bed and fell asleep. | 100% | — | len 1, 1.84 nats |
| showcase_5.gif | infill | The frog jumped into the ___ with a big splash. | The frog jumped into the pool with a big splash. | 100% | — | len 1, 1.98 nats |
| showcase_6.gif | infill | Once upon a time, there was a little ___ who lived in a big ___ with her mom. | Once upon a time, there was a little Lily who lived in a big house with her mom. | 100% | — | len 1, 2.67 nats; len 1, 1.53 nats |
| showcase_7.gif | infill | At the zoo, Sam saw a big ___ with a long neck. | At the zoo, Sam saw a big elephant with a long neck. | 100% | — | len 1, 2.32 nats |

**Pass rate.** Continuation 19/36 (53%), fill-in-the-middle 29/54 (54%); the three seeds gave the same fill for 17/18 sentences, because the greedy candidate (always scored alongside the 4 sampled ones) usually has the lowest bound, so the infill rate is effectively over 18 sentences. Median continuation NLL bound 1.28 nats/token; median valid-word rate 100% (continuation), 100% (infill).

Why continuations failed: doubled word '…' (10), doubled punctuation (6), stray capital '…' (2), '…' x3 (2), unbalanced quotes (2).
Why infills failed: fill NLL > 4.0 nats (18), fill opens a new clause '…' (7), out-of-vocabulary word(s) (6), stray capital '…' (3).

Worst continuations (not kept), verbatim:

- **It was raining outside, so Mia and her brother** → could play inside.. " said, "Let's play a game!" Her brother smiled and said, "Yes, let's play!" They played a game of hide-and-seek. Mia was very good at hiding and her brother brother was very good at hiding. Mia said, "I you, (seed 0; doubled word 'brother'; doubled punctuation; unbalanced quotes)
- **Sam had a new blue kite. He ran to the hill and** → shouted to Mr. Mr. Bear, "Look at my kite! It's so blue now!" Mr. Bear looked at the kite and said, "Wow, that's a nice kite! I wish I could fly it too." Sam was sad and said, "I can't fly it, Mr. Bear (seed 2; doubled word 'Mr.'; unbalanced quotes)
- **The sun was shining and the birds were singing. Max** → saw a big ball in the park. He wanted to play with it. Max ran to the ball and started to play. He kicked the ball and kicked it. The ball went up, up, up, up. Max was very happy. He played, Max was tired, anymore. Max's friend, (seed 2; doubled word 'up,'; 'up,' x3)
- **Sam had a new blue kite. He ran to the hill and** → threw the kite in the air. The kite flew up, up, up, up in the sky. Sam was very happy. Sam took his kite to the park. He saw a big dog. The dog was nice. He wanted to play with the kite. Sam watched the kite fly high in the sky. (seed 0; doubled word 'up,'; 'up,' x3)
- **The little duck could not find his mother. He** → was very sad. The little duck was to worry. The little duck was sad too.. (seed 1; doubled punctuation)

Worst infills (not kept), verbatim:

- **The dog saw a ___ and started to bark very loudly.** → The dog saw a w and started to bark very loudly. (seed 0; fill NLL 4.28 > 4.0 nats; not in TinyStories: w)
- **Mom gave Lily a cup of ___ to drink.** → Mom gave Lily a cup of ic to drink. (seed 0; fill NLL 4.12 > 4.0 nats; not in TinyStories: ic)
- **Grandma gave Anna a ___ for her birthday, and Anna said, "Thank you!"** → Grandma gave Anna a Happy for her birthday, and Anna said, "Thank you!" (seed 0; fill NLL 4.12 > 4.0 nats; stray capital 'Happy')
- **The farmer fed the ___ every morning before the sun came up.** → The farmer fed the turkey every morning before the sun came up. (seed 0; fill NLL 4.59 > 4.0 nats)
- **The little bird was sad because it could not ___ like the other birds.** → The little bird was sad because it could not high like the other birds. (seed 0; fill NLL 4.48 > 4.0 nats)
