# Module 16 showcase: what was kept and why

32 TinyStories prompts, each continued greedily for 32 new tokens by the fp16 base model and by 6 quantized versions of it (int8, int4-g128 GPTQ, int4-g128 AWQ, FP8 W8A8, W8A8 SmoothQuant, int4-g128 QAT), the released checkpoints under `data/quant/ckpt/`. Measured on cpu; greedy decoding is deterministic, so the device only matters through fp16-vs-fp32 rounding of the reference (on CPU the reference runs in fp32).

**Checks.** (a) *agreement*: the quantized continuation's token ids equal the fp16 model's for all 32 tokens; the *prefix* is the number of tokens before the first difference. (b) *valid words*: at least 95% of the words occur in the TinyStories validation split. (c) *no repeated word 3-gram*. (b) and (c) decide whether a continuation is well-formed; (a) is the headline, reported per format. A divergence that stays well-formed is a different story, not a broken one; a divergence that fails (b) or (c) is damage.

## Agreement with the fp16 model, per format

| model | model MB | Δ val loss | tok/s (batch 1, CUDA graphs) | token-identical (32 tok) | mean exact prefix | well-formed (b and c) |
|---|---|---|---|---|---|---|
| int8 | 22.9 | +0.0002 | 794 | 81% (26/32) | 87% | 81% |
| int4-g128 GPTQ | 17.1 | +0.0174 | 823 | 12% (4/32) | 40% | 69% |
| int4-g128 AWQ | 17.1 | +0.0272 | 939 | 9% (3/32) | 33% | 72% |
| FP8 W8A8 | 22.9 | +0.0045 | 852 | 38% (12/32) | 64% | 72% |
| W8A8 SmoothQuant | 22.9 | +0.0015 | 532 | 66% (21/32) | 73% | 75% |
| int4-g128 QAT | 17.1 | +0.0139 | 931 | 9% (3/32) | 37% | 66% |

The fp16 model's own continuations are well-formed on 72% of the prompts (the text checks catch the base model's repetition loops too; they are not a quantization effect).

## Kept prompts

**Selection:** prompts where every model's continuation is well-formed; three where int4-g128 GPTQ diverges earliest, and three where all quantized models are token-identical to fp16 (when fewer than three such prompts exist, the next well-formed prompts fill the gallery). Sorted by prompt length.

| file | prompt | int8 prefix | int4-g128 GPTQ prefix | int4-g128 AWQ prefix | FP8 W8A8 prefix | W8A8 SmoothQuant prefix | int4-g128 QAT prefix |
|---|---|---|---|---|---|---|---|
| showcase_0.gif | Once upon a time | identical | identical | identical | 17/32 | identical | 17/32 |
| showcase_1.gif | Tom had a big red ball. | identical | 22/32 | 17/32 | identical | identical | 27/32 |
| showcase_2.gif | Dad took Leo to the zoo. Leo saw | 12/32 | 2/32 | 2/32 | 12/32 | identical | 2/32 |
| showcase_3.gif | Bob the bunny loved to hop in the tall grass. | identical | 3/32 | 3/32 | 12/32 | identical | 3/32 |
| showcase_4.gif | Once upon a time, there was a little girl named | identical | 25/32 | 28/32 | 10/32 | identical | 10/32 |
| showcase_5.gif | Ben wanted to bake a cake for his sister's birthday, but he did not have any | identical | 3/32 | 3/32 | 13/32 | 3/32 | 3/32 |

Kept continuations (fp16 first; a quantized line is shown only where it differs, with `[token]` marking the first differing token):

- showcase_0: “Once upon a time” → **fp16:** , there was a little girl named Lily. She loved to play with her toys and have fun. One day, she found a big box in her room.
  - **FP8 W8A8** (diverges at token 17): , there was a little girl named Lily. She loved to play with her toys and[ eat] yummy food. One day, Lily's mom told her that they were
  - **int4-g128 QAT** (diverges at token 17): , there was a little girl named Lily. She loved to play with her toys and[ eat] yummy food. One day, she found a big, red apple in
- showcase_1: “Tom had a big red ball.” → **fp16:** He loved to play with his ball every day. One day, Tom saw a big tree with a lot of fruit. He wanted to eat the fruit, but
  - **int4-g128 GPTQ** (diverges at token 22): He loved to play with his ball every day. One day, Tom saw a big tree with a lot of[ apples]. He wanted to eat the apples, but
  - **int4-g128 AWQ** (diverges at token 17): He loved to play with his ball every day. One day, Tom saw a big[ box]. The box had a word on it. The word was "s
  - **int4-g128 QAT** (diverges at token 27): He loved to play with his ball every day. One day, Tom saw a big tree with a lot of fruit. He wanted to[ get] the fruit, but
- showcase_2: “Dad took Leo to the zoo. Leo saw” → **fp16:** many animals. He saw lions, monkeys, elephants, and giraffes. Leo liked the giraffes best. He wanted to touch them.
"Can I touch the
  - **int8** (diverges at token 12): many animals. He saw lions, monkeys, elephants, and[ more]. He was very happy. He wanted to see more.¶"Can we go to the
  - **int4-g128 GPTQ** (diverges at token 2): many animals[ and] wanted to see them. He saw a big lion, a tall giraffe, and a funny monkey. Leo was very happy.¶At the zoo
  - **int4-g128 AWQ** (diverges at token 2): many animals[,] like lions, monkeys, and giraffes. He was very happy. He wanted to see more.¶"Can we go, dad?" Leo asked
  - **FP8 W8A8** (diverges at token 12): many animals. He saw lions, monkeys, elephants, and[ more]. He was very happy. He wanted to see more.¶"Can we go to the
  - **int4-g128 QAT** (diverges at token 2): many animals[,] like lions, monkeys, and giraffes. He was very happy. He wanted to see more animals. He asked his mom, "Can we go
- showcase_3: “Bob the bunny loved to hop in the tall grass.” → **fp16:** One day, while hopping, he found a big, red apple. He was very happy and wanted to eat it.
Bob hopped to his friend, the
  - **int4-g128 GPTQ** (diverges at token 3): One day,[ he] saw a big tree with a hole in it. He thought, "I will look inside the hole and see what is there."¶Bob
  - **int4-g128 AWQ** (diverges at token 3): One day,[ he] saw a big tree with a hole in it. He thought, "I want to see what is inside!"¶Bob hopped closer to the
  - **FP8 W8A8** (diverges at token 12): One day, while hopping, he found a big, red[ ball]. He was very happy and wanted to play with it.¶Bob hopped to his friend,
  - **int4-g128 QAT** (diverges at token 3): One day,[ he] saw a big tree with a hole in it. He thought, "I will look inside the hole and see what is there."¶Bob
- showcase_4: “Once upon a time, there was a little girl named” → **fp16:** Lily. She loved to play with her toys and have fun. One day, she found a big box in her room. Lily was very excited to see what
  - **int4-g128 GPTQ** (diverges at token 25): Lily. She loved to play with her toys and have fun. One day, she found a big box in her room.[ She] was very excited to see what
  - **int4-g128 AWQ** (diverges at token 28): Lily. She loved to play with her toys and have fun. One day, she found a big box in her room. Lily was very[ curious] about what was
  - **FP8 W8A8** (diverges at token 10): Lily. She loved to play with her toys and[ eat] yummy food. One day, Lily's mom told her that they were going to have a big party.
  - **int4-g128 QAT** (diverges at token 10): Lily. She loved to play with her toys and[ eat] yummy food. One day, she found a big, red apple in her kitchen. She thought it was
- showcase_5: “Ben wanted to bake a cake for his sister's birthday, but he did not have any” → **fp16:** eggs. He looked around and saw a big bowl of flour, sugar, eggs, and milk. He thought, "I can use this to bake a cake
  - **int4-g128 GPTQ** (diverges at token 3): eggs. He[ asked] his mom, "Mom, can I have eggs for my sister's birthday?"¶Mom said, "No, Ben, you have eggs
  - **int4-g128 AWQ** (diverges at token 3): eggs. He[ asked] his mom, but she said no. She said he had to wait until after dinner to see his sister's cake. Ben was sad.
  - **FP8 W8A8** (diverges at token 13): eggs. He looked around and saw a big bowl of flour,[ eggs], and milk. He thought, "I can use this to bake a cake for my
  - **W8A8 SmoothQuant** (diverges at token 3): eggs. He[ asked] his mom, "Mom, can I have eggs for my sister's birthday?"¶Mom said, "No, Ben. You have many
  - **int4-g128 QAT** (diverges at token 3): eggs. He[ asked] his mom, "Mom, can I have eggs for my sister's birthday?"¶His mom said, "No, Ben. You have

## All candidates

| prompt | int8 | int4-g128 GPTQ | int4-g128 AWQ | FP8 W8A8 | W8A8 SmoothQuant | int4-g128 QAT |
|---|---|---|---|---|---|---|
| Once upon a time | identical | identical | identical | 17 | identical | 17 |
| Once upon a time, there was a little girl named | identical | 25 | 28 | 10 | identical | 10 |
| Tom had a big red ball. | identical | 22 | 17 | identical | identical | 27 |
| The dog ran into the | identical | 4 | 4 | 5 | 5 | 4 |
| Lily looked up at the sky and saw | identical | 3 | 6 (fails text check) | identical | identical | 3 |
| The cat was hungry, so | identical | 14 (fails text check) | 3 | identical | 14 | 14 (fails text check) |
| One day, a little boy named Tim found a shiny key under his bed. He | identical | 7 | 13 | 13 | identical | 7 |
| Mia and her mom went to the park. It was a sunny day, and Mia wanted to | 20 | 7 | 18 (fails text check) | identical (fails text check) | identical (fails text check) | 7 |
| Sam was scared of the dark. Every night, his dad would | identical | 2 (fails text check) | 5 | 20 | 4 | 5 |
| The little bird could not fly yet. Its mom said, | 1 | 1 | 1 | 1 | 1 | 1 |
| Ben wanted to bake a cake for his sister's birthday, but he did not have any | identical | 3 | 3 | 13 | 3 | 3 |
| Anna loved her grandma very much. One summer day, Anna | identical (fails text check) | identical (fails text check) | 2 | identical (fails text check) | identical (fails text check) | identical (fails text check) |
| It was snowing outside. Max put on his warm coat and | identical | 0 (fails text check) | 0 | identical | 0 | 0 |
| A big bear lived in a cave near the river. | identical | 27 | 19 | 19 | 26 | 27 |
| The frog jumped into the pond and | identical | 25 | 7 (fails text check) | 26 (fails text check) | identical | 11 (fails text check) |
| Mom said, "Do not touch the hot stove," but Tim | identical (fails text check) | identical (fails text check) | identical (fails text check) | identical (fails text check) | identical (fails text check) | 5 |
| Every night, the old owl sat on the tree and | identical | 6 | 6 (fails text check) | 6 | identical | 6 |
| Sara and her brother built a tall tower with blocks. | identical | 19 (fails text check) | 1 | identical | 9 | 19 (fails text check) |
| The little fish was lost in the big sea. | identical (fails text check) | 22 (fails text check) | 0 | identical (fails text check) | identical (fails text check) | identical (fails text check) |
| Jack wanted to ride his new bike, but it was raining. | identical | 2 | 3 | 2 (fails text check) | identical | 2 (fails text check) |
| A tiny mouse found a big piece of cheese in the kitchen. | identical (fails text check) | 6 (fails text check) | 6 (fails text check) | identical (fails text check) | identical (fails text check) | 6 (fails text check) |
| The sun went down and the stars came out. Emma | identical | 5 | 5 | identical | identical | 5 |
| Bob the bunny loved to hop in the tall grass. | identical | 3 | 3 | 12 | identical | 3 |
| Lucy had a magic pencil. Whatever she drew | 29 | 7 | 6 (fails text check) | 7 | 7 | 10 (fails text check) |
| The robot was sad because | 0 (fails text check) | 0 (fails text check) | 21 | 17 | identical (fails text check) | 13 (fails text check) |
| Dad took Leo to the zoo. Leo saw | 12 | 2 | 2 | 12 | identical | 2 |
| Kim planted a seed in the garden and waited. | identical | 12 | 27 | identical | identical | 12 |
| There was a tiny dragon who could not breathe fire. | identical | 16 | 11 | 22 | identical | identical |
| Nina found a lost puppy on her way home. | identical | 13 | 6 | 13 | 6 | 18 |
| Two friends, Pip and Zoe, wanted to build a boat. | 1 | 1 | 1 (fails text check) | 11 (fails text check) | identical (fails text check) | 10 (fails text check) |
| Grandpa told Ella a story about the moon. | identical (fails text check) | 13 (fails text check) | 12 (fails text check) | 19 (fails text check) | 2 (fails text check) | 13 (fails text check) |
| The train went up the hill, slowly, slowly, until | identical | identical | identical | 12 | identical | 8 |

Cells: `identical` = all 32 greedy tokens equal the fp16 model's; a number = tokens before the first difference.

## Worst divergences per format (shortest exact prefix), verbatim

- **int8**, “The robot was sad because”, diverges at token 0: fp16 “it could not play with the other toys. It wanted to be a good friend. So, the robot tried to play with the other toys. But the other” | quantized “he could not play with the other toys. He wanted to play with the other toys, but they were all too busy. The robot felt very sad and lonely” (repeated 3-gram: 'play with the' x2; 'with the other' x2; 'the other toys' x2)
- **int8**, “The little bird could not fly yet. Its mom said,”, diverges at token 1: fp16 “"You need to wait and see." The little bird was sad, but it waited. One day, the little bird saw a big tree. It wanted to” | quantized “"Don't worry, little bird. I will help you." The bird tried to fly, but it was still too small. The bird was sad.” (well-formed)
- **int4-g128 GPTQ**, “It was snowing outside. Max put on his warm coat and”, diverges at token 0: fp16 “hat and ran outside. He was so excited to play in the snow.
Max started to build a snowman. He rolled a big ball for the body and” | quantized “went out to play. He saw a big hill and decided to climb it. When he got to the top, he saw a big, scary bird. The” (repeated 3-gram: 'he saw a' x2; 'saw a big' x2)
- **int4-g128 GPTQ**, “The robot was sad because”, diverges at token 0: fp16 “it could not play with the other toys. It wanted to be a good friend. So, the robot tried to play with the other toys. But the other” | quantized “he could not play with the other toys. He wanted to play with the other toys, but they were all mixed up. The robot felt bad and wanted to” (repeated 3-gram: 'play with the' x2; 'with the other' x2; 'the other toys' x2)
- **int4-g128 AWQ**, “It was snowing outside. Max put on his warm coat and”, diverges at token 0: fp16 “hat and ran outside. He was so excited to play in the snow.
Max started to build a snowman. He rolled a big ball for the body and” | quantized “went out to play. He ran and jumped in the snow. Max had so much fun!
After a while, Max got tired. He went back inside” (well-formed)
- **int4-g128 AWQ**, “The little fish was lost in the big sea.”, diverges at token 0: fp16 “The big fish wanted to help the little fish. The big fish said, "I will help you find your way home." The little fish was happy. The” | quantized “He was scared and did not know what to do. He swam and swam, but he could not find his way back to the big sea. The little fish” (well-formed)
- **FP8 W8A8**, “The little bird could not fly yet. Its mom said,”, diverges at token 1: fp16 “"You need to wait and see." The little bird was sad, but it waited. One day, the little bird saw a big tree. It wanted to” | quantized “"Don't worry, little bird. You can fly again." The little bird was happy. It flew up to the top of the tree and looked down.” (well-formed)
- **FP8 W8A8**, “Jack wanted to ride his new bike, but it was raining.”, diverges at token 2: fp16 “He was sad because he couldn't ride his bike.
Jack's mom saw him and said, "Don't worry, Jack. We can still have fun” | quantized “He was so sad. He wanted to ride his bike, but he couldn't. He was so sad that he couldn't ride his bike.
Then,” (repeated 3-gram: 'he was so' x2; 'was so sad' x2; 'ride his bike' x2)
- **W8A8 SmoothQuant**, “It was snowing outside. Max put on his warm coat and”, diverges at token 0: fp16 “hat and ran outside. He was so excited to play in the snow.
Max started to build a snowman. He rolled a big ball for the body and” | quantized “went out to play. He saw a big hill and decided to climb it. Max was very excited.
As Max climbed the hill, he met a little” (well-formed)
- **W8A8 SmoothQuant**, “The little bird could not fly yet. Its mom said,”, diverges at token 1: fp16 “"You need to wait and see." The little bird was sad, but it waited. One day, the little bird saw a big tree. It wanted to” | quantized “"Don't worry, little bird. You can fly and play with your friends." The little bird was happy and started to fly with its mom.
As” (well-formed)
- **int4-g128 QAT**, “It was snowing outside. Max put on his warm coat and”, diverges at token 0: fp16 “hat and ran outside. He was so excited to play in the snow.
Max started to build a snowman. He rolled a big ball for the body and” | quantized “went out to play. He saw a big hill and decided to climb it. Max was very excited and started to climb the hill.
As Max climbed the” (well-formed)
- **int4-g128 QAT**, “The little bird could not fly yet. Its mom said,”, diverges at token 1: fp16 “"You need to wait and see." The little bird was sad, but it waited. One day, the little bird saw a big tree. It wanted to” | quantized “"Don't worry, little bird. I will help you." The bird tried to fly, but it was still too hard. The little bird was sad.” (well-formed)
