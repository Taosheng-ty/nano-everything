# Module 1 showcase: what was kept and why

16 prompts, each decoded greedily for up to 64 new tokens by the naive decode loop (whole context recomputed every step, as `modules.decode` does) and by the engine (`engine_reference`: paged KV cache, triton attention, 4 n-gram drafts per step, prefix caching with block size 16), one request at a time on one NVIDIA H200.

**Validity check:** the engine's token ids must equal the naive loop's exactly (greedy decoding is deterministic, so any difference is an engine bug). Secondary, reported but not selected on: the share of words in the continuation that occur in the tokenizer-decoded TinyStories validation text, and the share of distinct 4-grams (1.0 = no repetition).

**Pass rate:** 16/16 prompts bit-exact. Median single-request speedup 1.3x: with one request a 4-layer model is bound by Python and kernel-launch overhead in both loops, so the KV cache + kernels + speculation buy little on their own. Median valid-word rate 1.00.

**Serving round (the gallery):** the 6 kept prompts submitted together to a fresh engine (empty cache) finished in 0.38 s (64 steps, 8 accepted drafts), against 2.56 s for the naive loop taking them one after another: 6.8x. Token ids identical to the naive loop for 6/6 prompts in the batched run too (batched prefill + decode over paged KV must not change a single greedy token).

**Selection:** of the exact matches, the two best by (distinct 4-grams, valid words) in each length group (short / medium / long prompts), with the long slot shared with one prompt of the shared-system-prompt group that actually hit the prefix cache. Six kept, sorted by prompt length. GIFs replay the measured per-token timestamps at 1/2 speed.

| file | prompt | prompt tok | new tok | naive | engine | speedup | engine steps / drafts | cache hits | valid words | distinct 4-grams | exact |
|---|---|---|---|---|---|---|---|---|---|---|---|
| showcase_0.gif | Tom had a big red ball. | 7 | 64 (length) | 0.43 s | 0.34 s | 1.2x | 63 / 1 | 0 | 1.00 | 1.00 | yes |
| showcase_1.gif | Once upon a time, there was a little girl named | 11 | 64 (length) | 0.43 s | 0.33 s | 1.3x | 62 / 2 | 0 | 1.00 | 1.00 | yes |
| showcase_2.gif | The little bird could not fly yet. Its mom said, | 12 | 64 (length) | 0.43 s | 0.33 s | 1.3x | 61 / 3 | 0 | 1.00 | 1.00 | yes |
| showcase_3.gif | Mia and her mom went to the park. It was a sunny day, and Mia wanted to | 19 | 64 (length) | 0.43 s | 0.33 s | 1.3x | 62 / 2 | 0 | 1.00 | 1.00 | yes |
| showcase_4.gif | Anna loved her grandma very much. Grandma lived in a small house with a big garden full of flowers and trees. One summer day, Anna | 28 | 64 (length) | 0.42 s | 0.34 s | 1.2x | 64 / 0 | 0 | 1.00 | 1.00 | yes |
| showcase_5.gif | Once upon a time, in a small town by the sea, there lived a kind old baker who loved to tell stories. Every morning, the baker's cat would | 33 | 64 (length) | 0.43 s | 0.34 s | 1.2x | 64 / 0 | 16 | 1.00 | 1.00 | yes |

Kept continuations (engine output; the naive loop's is identical):

- showcase_0: “Tom had a big red ball.” → He loved to play with his ball every day. One day, Tom saw a big tree with a lot of fruit. He wanted to eat the fruit, but it was too high for him to reach. Tom had an idea. He would use his big red ball to help him. He pushed the ball with his
- showcase_1: “Once upon a time, there was a little girl named” → Lily. She loved to play with her toys and have fun. One day, she found a big box in her room. Lily was very excited to see what was inside. Lily opened the box and found a big, red ball. She was so happy and started to play with it. She threw the ball up
- showcase_2: “The little bird could not fly yet. Its mom said,” → "You need to wait and see." The little bird was sad, but it waited. One day, the little bird saw a big tree. It wanted to fly to the top of the tree. The little bird tried to fly up, but it was hard. It tried and tried, but it could not fly
- showcase_3: “Mia and her mom went to the park. It was a sunny day, and Mia wanted to” → play with her friends. She saw a big tree and thought it would be fun to climb it. As she climbed, she saw a bird in the tree. The bird was very pretty and sang a nice song. Mia wanted to play with the bird, but she was scared. She thought the bird might hurt her
- showcase_4: “Anna loved her grandma very much. Grandma lived in a small house with a big garden full of flowers and trees. One summer day, Anna” → and her grandma went to the park to play. At the park, Anna saw a big tree with a swing. She ran to the swing and asked her grandma, "Can I swing, please?" Her grandma smiled and said, "Yes, you can, Anna. Be careful and have fun!" Anna started
- showcase_5: “Once upon a time, in a small town by the sea, there lived a kind old baker who loved to tell stories. Every morning, the baker's cat would” → sit by the window and listen to the stories. One day, a little girl named Lily came to the bakery. She saw the old baker and said, "Hello, Mr. Maker! I want to tell you a story about a brave little girl who goes on an adventure." The baker smiled and said,

All candidates:

| prompt | group | tok | naive | engine | speedup | cache hits | valid words | distinct 4-grams | exact |
|---|---|---|---|---|---|---|---|---|---|
| The dog ran into the | short | 5 | 0.35 s | 0.26 s | 1.3x | 0 | 1.00 | 0.92 | yes |
| Once upon a time, there was a little girl named | short | 11 | 0.43 s | 0.33 s | 1.3x | 0 | 1.00 | 1.00 | yes |
| Tom had a big red ball. | short | 7 | 0.43 s | 0.34 s | 1.2x | 0 | 1.00 | 1.00 | yes |
| Lily looked up at the sky and saw | short | 8 | 0.28 s | 0.21 s | 1.3x | 0 | 1.00 | 0.97 | yes |
| The cat was hungry, so | short | 6 | 0.43 s | 0.34 s | 1.3x | 0 | 1.00 | 1.00 | yes |
| One day, a little boy named Tim found a shiny key under his bed. He | medium | 17 | 0.43 s | 0.32 s | 1.4x | 0 | 1.00 | 0.95 | yes |
| Mia and her mom went to the park. It was a sunny day, and Mia wanted to | medium | 19 | 0.43 s | 0.33 s | 1.3x | 0 | 1.00 | 1.00 | yes |
| Sam was scared of the dark. Every night, his dad would | medium | 13 | 0.43 s | 0.32 s | 1.3x | 0 | 1.00 | 0.98 | yes |
| The little bird could not fly yet. Its mom said, | medium | 12 | 0.43 s | 0.33 s | 1.3x | 0 | 1.00 | 1.00 | yes |
| Ben wanted to bake a cake for his sister's birthday, but he did not have any | medium | 18 | 0.43 s | 0.31 s | 1.4x | 0 | 1.00 | 0.98 | yes |
| Once upon a time, in a small town by the sea, there lived a kind old baker who loved to tell stories. One day, a little boy came in and asked | shared | 35 | 0.43 s | 0.34 s | 1.3x | 0 | 1.00 | 1.00 | yes |
| Once upon a time, in a small town by the sea, there lived a kind old baker who loved to tell stories. Every morning, the baker's cat would | shared | 33 | 0.43 s | 0.34 s | 1.2x | 16 | 1.00 | 1.00 | yes |
| Once upon a time, in a small town by the sea, there lived a kind old baker who loved to tell stories. On a rainy afternoon, a girl named Lily | shared | 34 | 0.44 s | 0.33 s | 1.3x | 16 | 1.00 | 0.97 | yes |
| Once upon a time, in a small town by the sea, there lived a kind old baker who loved to tell stories. The baker's best friend was a fisherman who | shared | 34 | 0.42 s | 0.33 s | 1.3x | 16 | 1.00 | 1.00 | yes |
| Anna loved her grandma very much. Grandma lived in a small house with a big garden full of flowers and trees. One summer day, Anna | long | 28 | 0.42 s | 0.34 s | 1.2x | 0 | 1.00 | 1.00 | yes |
| It was snowing outside. Max put on his warm coat, his hat and his mittens, and ran out to play. He wanted to build | long | 29 | 0.42 s | 0.30 s | 1.4x | 0 | 1.00 | 0.93 | yes |

Mismatches (engine != naive):

- none

Worst candidates not kept (by distinct 4-grams, i.e. most repetitive):

- “The dog ran into the”: distinct 4-grams 0.92, valid words 1.00, exact True → house and knocked over the door. The cat and the dog were scared. They did not know what to do. They tried to hide, but the dog found them. The cat and the dog …
- “It was snowing outside. Max put on his warm coat, his hat and his mittens, and ran out to play. He wanted to build”: distinct 4-grams 0.93, valid words 1.00, exact True → a snowman. Max started to roll a big snowball. He rolled it up and down the hill. He even rolled it up a hill. Max was having so much fun. But then, he saw a bi…
- “One day, a little boy named Tim found a shiny key under his bed. He”: distinct 4-grams 0.95, valid words 1.00, exact True → was very happy and wanted to find what the key could open. Tim looked all around his house, but he could not find anything. He felt a little sad because he want…
- “Once upon a time, in a small town by the sea, there lived a kind old baker who loved to tell stories. On a rainy afternoon, a girl named Lily”: distinct 4-grams 0.97, valid words 1.00, exact True → would go to the bakery to get a cookie. One sunny day, Lily went to the bakery and saw a big, red apple. She picked it up and said, "Hello, Apple! I want to tel…
