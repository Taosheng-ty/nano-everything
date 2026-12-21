# Module 13 showcase: what was kept and why

36 continuations per variant (18 prompts × 2 seeds, 40 new tokens, temperature 0.7, top-p 0.9, the same seed for every variant) with the released checkpoints `data/attn/ckpt/<variant>.pt`, decoded through each variant's own inference cache (`nano_everything.attn.reference.generate`; MLA on its absorbed path).

A continuation **passes** when (a) at least 95% of its words occur in the TinyStories validation split and (c) no word 3-gram appears twice in it (and it is at least 8 tokens long). Per-token NLL under the model that produced it is reported, not thresholded, and is not comparable across variants as a quality measure. The gallery shows the prompt/seed pair that the most variants passed (ties broken by the lowest mean NLL across variants), so the six tiles are the same prompt and the same sampling seed.

| variant | val loss (ctx 256) | cache B/token | pass rate | valid-word rate | median NLL | 3-gram failures | real loops (a 3-gram ×3+) |
|---|---|---|---|---|---|---|---|
| MHA (16 KV heads) | 1.462 | 16,384 | **23/36** | 100.0% | 0.76 | 13 | 1 |
| GQA (4 KV heads) | 1.477 | 4,096 | **25/36** | 100.0% | 0.71 | 10 | 1 |
| MLA (d_c 128 + RoPE 16) | 1.478 | 2,304 | **23/36** | 100.0% | 0.72 | 13 | 2 |
| Sliding window W=64 | 1.478 | 4,096 | **24/36** | 100.0% | 0.76 | 12 | 1 |
| Gated DeltaNet | 1.438 | 2,240 | **29/36** | 100.0% | 0.76 | 7 | 2 |
| Hybrid 3 GDN : 1 GQA | 1.438 | 2,704 | **24/36** | 100.0% | 0.70 | 11 | 1 |

**Gallery prompt:** “Lily found a shiny red ball in the garden.” (seed 1); 6 of 6 variants passed it.

| variant | continuation | valid words | NLL (nat/tok) | passed |
|---|---|---|---|---|
| MHA (16 KV heads) | She was so happy. She took the ball and started to play with it. She threw the ball up and down. But then, she hit the ball too hard. The ball popped! Lily | 100% | 0.75 | yes |
| GQA (4 KV heads) | She was very happy. She ran to her mom and said, "Look, Mom! I found a new toy!" Her mom looked at the shiny ball and said, "Lily, that is | 100% | 0.52 | yes |
| MLA (d_c 128 + RoPE 16) | She was so happy. She ran to her mom and said, "Look, Mom! I found a shiny red ball!" Her mom smiled and said, "That's great, Lily! Let's | 100% | 0.42 | yes |
| Sliding window W=64 | She thought it was the perfect place to play. She picked up the ball and started to play with it. The ball rolled away, and Lily chased it. As Lily played, she saw a | 100% | 0.79 | yes |
| Gated DeltaNet | She was very happy and started to play with it. She threw the ball high in the air and caught it with her fingers. But the ball was very hot and it burned her hand. Lily | 100% | 0.77 | yes |
| Hybrid 3 GDN : 1 GQA | She was very happy and wanted to show it to her friend, Tom. Lily ran to Tom's house with the red ball. Tom was very alert and saw the ball. He said, " | 100% | 0.54 | yes |

The valid-word check almost never fires at this scale (every sampled word is a TinyStories word); the repeated-3-gram check does the work, and it is strict: a phrase like “the big dog” twice in 40 tokens fails. The “real loops” column counts continuations where some 3-gram occurs three or more times.

Worst continuations per variant (not kept), verbatim:

- **MHA (16 KV heads)**, The little fish was lost in the big sea. (seed 1): “The little fish was scared and did not know what to do. The big fish saw the little fish and swam closer. The little fish wanted to help the little fish. The little fish used its” — valid words 100%, NLL 0.60; repeated 3-gram: 'the little fish' x5
- **MHA (16 KV heads)**, A tiny mouse found a big piece of cheese in the kitchen. (seed 0): “The mouse wanted to eat the cheese, but the cat wanted to eat the cheese. The cat was scared and tried to hide. The mouse looked for the cat, but he could not find her” — valid words 100%, NLL 0.78; repeated 3-gram: 'wanted to eat' x2; 'to eat the' x2; 'eat the cheese' x2
- **GQA (4 KV heads)**, Every night, the old owl sat on the tree and (seed 0): “said, "I am tired. I need to rest." The old owl looked at the old owl and said, "You are too old to rest. I will rest." The old owl took” — valid words 100%, NLL 0.82; repeated 3-gram: 'rest the old' x2; 'the old owl' x3
- **GQA (4 KV heads)**, Sara and her brother built a tall tower with blocks. (seed 0): “They were having fun. But then, Ben came. He saw Sara's tower and said, "No, Sara. You are not nice. You are mean. You are not nice." He” — valid words 100%, NLL 0.78; repeated 3-gram: 'you are not' x2; 'are not nice' x2
- **MLA (d_c 128 + RoPE 16)**, The little fish was lost in the big sea. (seed 0): “The big shark wanted to help the little fish. The big shark said, "I will lead you home." The little fish was happy. But the big shark was not nice. The big shark” — valid words 100%, NLL 0.61; repeated 3-gram: 'the big shark' x4; 'the little fish' x2
- **MLA (d_c 128 + RoPE 16)**, Mom said, "Do not touch the hot stove," but Tim (seed 1): “did not listen. He thought it was fun to play with the hot stove. Tim played with the hot stove all day. The hot stove made him feel hot and tired. His mom came into” — valid words 100%, NLL 0.67; repeated 3-gram: 'with the hot' x2; 'the hot stove' x3
- **Sliding window W=64**, The little bird could not fly, so (seed 1): “it asked her friend, the big bear, for help. The big bear said, "I will help you fly." The big bear went to the little bird. He said, "Don't” — valid words 100%, NLL 0.78; repeated 3-gram: 'the big bear' x3
- **Sliding window W=64**, Anna baked a cake for her friend's birthday. (seed 0): “She was so happy and excited. She wanted to give her mom a gift. She thought, "What could it be? I want to give my mom a gift." She took out a big” — valid words 100%, NLL 1.04; repeated 3-gram: 'mom a gift' x2; 'a gift she' x2
- **Gated DeltaNet**, Mom said, "Do not touch the hot stove," but Tim (seed 0): “did not listen. He wanted to touch the hot stove. Tim tried to touch the hot stove. He thought it was fun. But then, he got too close to the hot stove. The” — valid words 100%, NLL 0.56; repeated 3-gram: 'to touch the' x2; 'touch the hot' x2; 'the hot stove' x3
- **Gated DeltaNet**, The little fish was lost in the big sea. (seed 0): “The big shark wanted to help the little fish. The little fish said, "I will rescue you!" The big shark swam very fast to catch the little fish. But then, something unexpected happened” — valid words 100%, NLL 0.61; repeated 3-gram: 'the big shark' x2; 'the little fish' x3
- **Hybrid 3 GDN : 1 GQA**, The little bird could not fly, so (seed 1): “it tried to talk to the big bird. The big bird said, "I can help you fly!" The big bird flew away. The little bird was happy. But then, something unexpected happened.” — valid words 100%, NLL 0.81; repeated 3-gram: 'the big bird' x3
- **Hybrid 3 GDN : 1 GQA**, Bob the bunny loved to hop in the tall grass. (seed 1): “One day, Bob hopped too far and got lost. He tried to hop back, but he could not find his way back. Bob was sad and scared. He could not find his way back” — valid words 100%, NLL 0.62; repeated 3-gram: 'he could not' x2; 'could not find' x2; 'not find his' x2; 'find his way' x2
