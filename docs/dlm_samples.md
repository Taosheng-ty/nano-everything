# Masked-diffusion LM samples

Checkpoint `data/dlm/ckpt/final.pt` (100000 steps), 35,152,896 parameters, d_model 512, 8 layers, context 256.

## Validation likelihood

| model | nats/token | perplexity |
|---|---|---|
| diffusion (NLL **upper bound**, LLaDA fixed-count estimator, 32 MC masks × 20 batches) | 1.620 | ≤ 5.05 |
| autoregressive (exact NLL, `tinystories.pt`, 4 layers, 22,696,448 params) | 1.256 | 3.51 |

## Story generation vs number of denoising steps (low-confidence remasking, temperature 0.8, top-p 0.95)

### 8 steps — 3352 tokens/s (batch 5, 128 tokens)

- Once upon a time, there was a little girl named Lily. She had to Mr. Mr.. Mr.. Bear was very reliable. They played him every day. One day, Mr. Mr. Mr. Bear broke. Mr. Bear. Mr. Bear was sad... Lily was Mr. Bear. She was she. a was. not break Mr. Lily. Mr. Bear went to find Mr. Bear. She fixed Mr. Mr. Bear, but Mr. Bear was not. same. SheLily was very sad. She missed Mr. Bear and Mr. She missed Mr...
- Once upon a a, there was a little boy. The name was Tim. Tim had a big Bear named Mr. Mr. Mr. Bear was very reliable. They played all day. One day, Tim. Bear did not go to play. Mr. Bear was broken. Mr. Bear was sad. Tim wanted to help. Mr. Bear said, "PleaseMr. Bear Bear Bear Bear. I am Mr. Bear." Mr. Bear looked Tim Mr. Bear Bear back. Mr. Bear fixed Mr. Bear. Mr. Bear was very happy. They played together every day. Mr. Bear was not broken
- Once upon a time, there was a big dog. The the not liked to sleep. It was quiet. It was loud. A did not like the noise. He was sad. He was sorry. One day, the dog saw a cat. The cat was nice.. The cat was not sleep... The dog felt not the. cat. The not like the dog the noise. He wanted to help the cat. The dog and the cat talked. They talked. The dog talked to the cat. The cat saw the happy.. The cat liked.. The. and cat became the friends. They
- Once upon a time, there was a little red car. The car belonged to Mr... S Mr. The car was very. and liked to friends in the car. One day, the car went to Mr. S S's.. The car missed Mr. S, Mr. SMr. S wanted. Mr. Mr. Sother was very jealous. He wanted to be with Mr. S. Mr. Mr. Saps. . Mr Mr next day, Mr. Mr. S saw Mr. S vanish and was very sad. He said, "I missed you, Mr.. S.
- Once day a time, there was a little girl named Tim. Tim loved to play in the park with her friends. One day, Tim saw a big, in the sky. It was a big and bright.. Tim and Sue wanted to touch the cloud. Tim said, "Mom, let's pretend to it!"!" Sue Sue and mom they, and they " Mr. Mr.. They to, very one in the sky. Then, Tim heard they heard a loud voice. It was their neighbor, Mr... Mr. Brown was looking for his house. Tim said, " to help Mr.

### 32 steps — 1534 tokens/s (batch 5, 128 tokens)

- Once upon a time, there was a little girl named Lily. She loved to play outside in the.. Today, it was very cold, so Lily put on her coat and hat to go outside. Lily saw her friend, Mr. Mr. Fox. Mr. Fox said, "Hi, Lily! Do you want to play with me?" Lily smiled and said, "Yes, let! Let's play!"!" So Lily and Fox played and laughed all day. They had so much fun. After playing,, went to Mr. Fox. Mr. Fox said, "Lily,, have I go Mr.
- Once upon a time, there was a little boy named Tim. Tim loved to play outside in the sun. One day, he saw a big, dark cloud coming. It was to rain. The rain made Tim feel scared. Tim's mom said, "Tim't be,. It's just a big cloud. It's not a." But Tim was still scared. He wanted to play in the rain. He, his mom, and his dog played all day in the rain. The next day, the rain came. It was dark, but Tim was brave. He took his toys and played in the rain.
- Once upon a time, there was a little girl named Lily. She loved to play with in her backyard. One day, she found a big, pretty unknown toy. It was a and shiny toy. Lily was very happy. Lily took the unknown toy to her mom. "Look, "Look what I found!" she said proudly. Her mom smiled and said, "That's a nice toy!. Let's soak it in." They, they filled it with water and put it in the yard. They filled it with water and waited. After they while playing, Lily started to feel. She She. She didn
- Once upon a time, there was a little boy named Tim. Tim loved to play in the mud. One day, he saw a big box. the box.. Tim was very excited. HeTim to the box and saw a toy. It was a stick. Tim wanted to move the stick.. He thought, "I will push the toy in the box." So, the toy pushed the box. Tim pushed the box. It moved! The stick was through the mud. Tim was outside to play with the stick. Tim played and played in the mud. He made mud pies and pies. Tim was very
- Once upon a time, there was a little girl named Tim. Tim loved to play outside. One day, Tim found a big gem in the yard. It was very and and shiny. Tim was very happy. Tim wanted to his friend, Sue, and said, "Look, I! I found a big gem!" Sue looked at the gem and said, "Wow, that is so big and pretty! Do you like it?" Tim looked at the gem and said, "Yes, it is very big. Let's play with it.",Tim and Sue played with the gem in the yard. They had it and

### 128 steps — 385 tokens/s (batch 5, 128 tokens)

- Once upon a time, there was a little boy named Tim. Tim loved to play outside in the sun. One day, Tim saw a big aeroplane in the sky. It was so big and fast. Tim wanted to touch the aeroplane. Tim asked his mom, "Can I touch the big aeroplane?" His mom said, "Yes, but be careful. It is very high." Tim was scared, but he wanted to touch the aeroplane. He climbed up a tree and reached out his hand. As Tim looked at the aeroplane, he saw how high it was. He was so happy! He started to touch the aeroplane
- Once upon a time, there was a little boy named Tim. Tim loved to play in the park. One day, he saw a big rock in the park. It was smooth and shiny. Tim wanted to touch the rock. Tim asked his mom, "Can I touch the rock, please?" His mom said, "Yes, but be careful. It is very smooth." Tim was very happy and started to touch the rock. He felt like a big boy. As Tim played, a small dog came to the park. The dog wanted to play too. The dog saw Tim and barked, "Woof! Woof!"
- Once upon a time, there was a little girl named Lily. She loved to play outside in the sun. One day, she saw a big rainbow in the sky. It was clear and pretty. Lily wanted to see the rainbow, so she ran to find it. When she got there, she saw a big rainbow. The rainbow was blue and bright. Lily was very happy. She wanted to touch the rainbow. But the rainbow was too high for her to to reach. She tried to jump, but she could not reach the rainbow. Lily had an idea. She asked her mom to help her touch the rainbow.
- Once upon a time, there was a little boy named Tim. Tim loved to play outside in the sun. One day, it was very hot, and Tim was very thirsty. Tim went to the kitchen and found a big bowl of water. He filled it with water and started to drink. He was so happy! But soon, the bowl was empty, and it was empty. Tim's mom came into the kitchen and saw the empty bowl. She said, "Tim, you need to drink more water before you play outside." Tim didn't want to stop playing, but he knew his mom was right. So,
- Once upon a time, there was a little boy named Tim. Tim had a toy sword. He loved to play with it all day. One day, Tim's mom told him to clean his room with his sword. Tim did not want to clean his room. Tim's mom said, "Tim, you need to clean your room. It is not clean." Tim did not want to clean his room. He wanted to play with his sword. He said, "No, Mom, I want to play with my sword." Tim's mom was sad. She said, "Tim, you need to clean your room.

### Greedy (temperature 0) from the same start token is deterministic; 1 step = plain parallel decoding

- *1 step(s)*: Once upon a time, there was a little, named.... to...............................................................................................................
- *128 step(s)*: Once upon a time, there was a little girl named Lily. She loved to play outside in the sun. One day, she saw a pretty rose in her yard. It was red and shiny. Lily wanted to touch the rose. Lily asked her mom, "Can I touch the rose, please?" Her mom said, "Yes, but be careful. It is very delicate." Lily was happy and went to touch the rose. She felt its soft petals and felt nice. Lily's mom saw her touch the rose and said, "Lily, you are very careful. You can touch the rose. It is very delicate

## Prompted samples (128 steps, temperature 0.8, top-p 0.95)

**Prompt:** Once upon a time, there was a little girl named

- *low_confidence*: Once upon a time, there was a little girl named Lily. She loved to play with her toys. One day, she found a fragile toy in her room. It was red and shiny. Lily was very happy. Lily showed the toy to her friend, Tom. Tom said, "Wow! That's a pretty toy! Can I hold it?" Lily said, "Yes, you can hold it. But be careful, it's very fragile." Tom took the toy and started to play with it. As they played, a big wind came and blew the toy away. Lily and Tom were sad. They looked for the toy, but they could not find it. They went
- *random*: Once upon a time, there was a little girl named Lily. Lily loved to paint. She had many big, colorful paints. One day, her mom told her that she wanted to give her a special painting to make her happy. Lily went to her room and started to make a big painting. She found some colors and started to paint it on the wall. She painted a big orange sun with many colors. This made her painting picture even more special. When Lily came to see her painting, she was very excited. But when she got to the wall, she found out that her painting was not all the colors! There were more colors and had a big surprise. The painting
- *semi-AR, 4 blocks of 32, 32 steps each*: Once upon a time, there was a little girl named Lily. She loved to play with her toys. One day, she found a new toy in her room. It was a small, yellow duck. Lily was very happy. Lily took the yellow duck to the park. She played with the duck and had lots of fun. The duck was very small, but it was very cute. Lily and the duck became best friends. They played together every day. One day, Lily and the duck were playing. The duck took the duck and ran away. Lily was sad and scared. She looked for the duck everywhere. Then, she saw the duck near a big tree. The duck

**Prompt:** Tom and his dog went to the park.

- *low_confidence*: Tom and his dog went to the park. They saw a big dog. The dog was brown and furry. The dog wanted to play with the dog. The dog ran to the dog. The dog was scared. Tom and his dog ran to the dog. The dog was safe. The dog was happy. The dog was happy. They played with the dog. The dog was not scared anymore. The dog and the dog became friends. They played together every day.
- *random*: Tom and his dog went to the park. They saw a statue of a big dog. The dog and Tom looked at each other. Tom thought, "Wow, I want to be friends and play with them." So, he started to play. The dog saw the ball and ran around with it. They threw the ball and had a lot of fun. But then, something unexpected happened. The ball got stuck in a tree! Tom and his dog jumped up and yelled, "Please come back!" The dog heard the ball and dropped to the ground. Tom was happy and laughed. The dog was happy too. He brought the ball back to Tom. They played together
- *semi-AR, 4 blocks of 32, 32 steps each*: Tom and his dog went to the park. They saw a big dog. The dog was big and loud. Tom and his dog were scared. Tom said, "Don't be scared. The dog is nice. Let's be friends." The dog wagged its tail. They played together and had fun. Tom and his dog were happy.

**Prompt:** The sun was shining and

- *low_confidence*: The sun was shining and the birds were singing. Spot saw a big ball and wanted to play with it. He ran to the ball and started to play with it. As Spot played, he heard a small sound. It was a little bird. The bird was lost and needed help. Spot wanted to help the bird. He picked up the bird and carried it to his home. The bird was happy and thanked Spot. Spot and the bird became good friends. They played together every day. The bird would fly high, and Spot would jump over it. They had lots of fun. And they lived happily ever after.
- *random*: The sun was shining and the birds were all warm and happy. The tree took the cake back to the town. It set up a big party and shared the cake with all the little birds under the cake. They had a great time and were very happy. The little town was now a happy place.
- *semi-AR, 4 blocks of 32, 32 steps each*: The sun was shining and the birds were singing. Suddenly, a big wind came and blew the tree down. The tree was very sad and scared. The wind was very strong, and the tree could not stand anymore. The tree was very sad and could not stand anymore. The wind had made the tree stuck, and the tree could not stand anymore.

**Prompt:** Lily wanted to bake a cake for her mom, but

- *low_confidence*: Lily wanted to bake a cake for her mom, but she didn't have enough money. She asked her mom for help. Her mom said, "I will help you, but you need to save some money." Lily and her mom went to the store. They saw a big box with cake inside. Lily's mom said, "We can buy the cake, but we need to save some money for the cake." Lily was happy. They took the cake home and baked it. When the cake was done, Lily and her mom took it home. They put the cake in the oven. The cake was very good. Lily and her mom ate the cake. It was a yummy
- *random*: Lily wanted to bake a cake for her mom, but she did not have a cake first. She thought of a yummy cake. She thought, "I will mix the cake mix with my feet." When the cake was ready, she put it in the oven and waited for the timer. When Lily opened the oven, she saw a plate of delicious cookies! She was so happy. She saw the plate of cookies were put on the table. Lily ran over and said, "We baked the cookies!" Her mom smiled and said, "Wow, these cookies are so delicious!" Lily felt proud and they ate the delicious cookies together.
- *semi-AR, 4 blocks of 32, 32 steps each*: Lily wanted to bake a cake for her mom, but she needed a teaspoon. She asked her mom, "Can you help me bake a cake?" Her mom said, "Yes, I can help you." They went to the kitchen and found a teaspoon. Lily used the teaspoon to mix the cake mix. She mixed it all up. Then, they put the cake in the oven to bake. When the cake was done, they put it in the oven. The cake was so good! Lily and her mom took the cake out of the oven and let it cool. They shared the cake with their family. Everyone loved the cake and had a fun day.

**Prompt:** One day, a little robot woke up in a big forest.

- *low_confidence*: One day, a little robot woke up in a big forest. He was very excited. He wanted to have fun with his friends. So, he jumped out of his bed and went to the forest. In the forest, he met many new friends. They played games and had fun. The little robot was very happy. But then, something unexpected happened. A big wind came and blew the leaves away. The little robot was sad. Then, something unexpected happened. The wind blew all the leaves back to the forest. The little robot was happy again. He played with his friends and had a great time. The little robot learned that sometimes, unexpected things can lead to fun things.
- *random*: One day, a little robot woke up in a big forest. The bird saw this and said, "Hello, little robot! Do you want to be my friend and play with me?" The robot was very happy and said, "Yes, I want to be friends!" The bird and the robot played together all day. They played games and jumped together, and they laughed. The robot was happy and found that the bird had friends to play with and explore the big forest. And they lived happily ever after.
- *semi-AR, 4 blocks of 32, 32 steps each*: One day, a little robot woke up in a big forest. The robot was very happy and wanted to play with his friends. He ran to his friends and said, "Hi, friends! Let's play together!" The friends were excited and said, "Yes, let's play!" They played all day long. They ran around, jumped, and had lots of fun. The sun was shining, and the birds were singing. The robot was so happy to be with his friends. They all played together and had a great time.

## Infilling (fill-in-the-middle)

- ...play with his **[toy car. He would push it around his room and make it go fast. Tim was very happy with his toy car]** . One day, his mom said...
- ...play with his **[toy car. He would push it on the floor and make it go fast. Tim was very happy with his toy car]** . One day, his mom said...
- ...play with his **[toy car. He would push it around the house and make it go fast. Tim was very happy with his toy car]** . One day, his mom said...
- ...play with his **[toy car. He would push it slow and watch it go fast. Tim liked to play with his car all day long]** . One day, his mom said...
- ...play with his **[toy. He would jump on it, hug it, and even jump on it. Tim was very happy with his toy]** . One day, his mom said...

## Scoring continuations with the conditional NLL bound

Context: *Lily was very hungry, so she*

| continuation | nats/token (bound, 64 MC) |
|---|---|
| ate a big sandwich. | 1.88 |
| flew to the moon on a cat. | 4.26 |
| asked her mom for a snack. | 1.43 |

## Autoregressive baseline samples (same size, 20k steps × batch 64; temperature 0.8, top-p 0.95)

- **Once upon a time, there was a little girl named** → Mia. Mia loved to play with her toys. Her favorite toy was a cube. The cube was a big, red cube. One day, Mia went to the park with her cube. She saw a boy named Tim. Tim was sad. Mia asked, "Why are you sad, Tim?" Tim said, "I lost my cube. I am sorry." Mia wanted to help Tim. She said, "Let's play with my cube together." Tim smiled and they played with the cube. They had fun and became good friends. Mia was happy she found Tim and they played together every day.
- **Tom and his dog went to the park.** → They saw a man playing a drum. He was making loud music. Tom wanted to learn how to play the drum. So, he went to the man and asked, "Can I play the drum?" The man said, "Yes, you can. Just be careful and have fun." Tom started to play the drum. He made loud and strong sounds. He was very happy. But then, something unexpected happened. A big wind came and blew all the toys away. Tom was sad. He thought he did not belong anymore. But, the wind stopped and Tom looked for the toys. He found the toys and played them
- **The sun was shining and** → the sky was blue. The rabbit was happy. He hopped and hopped until he found a big hole. The hole was dark and a little bit scary. The rabbit was brave and went into the hole. Inside the hole, the rabbit met a big bear. The bear said, "Hello, little rabbit. Do you want to play?" The rabbit said, "Yes, I want to play with you." The bear and the rabbit played all day in the hole. They had so much fun. But then, the sky got dark and the wind started to blow. The rabbit knew it was time to go home. The bear
- **Lily wanted to bake a cake for her mom, but** → she was too little. She tried to take the cake out of the oven. But it was hard to do. She pushed and pushed, but the cake did not move. Lily asked her mom for help. Her mom came and saw the problem. She smiled and said, "Wait here, Lily. I will make it for you." Her mom went back to the oven and turned it on. Now, the cake was ready. Lily took a big bite of the cake. It was so yummy! She was so happy. She gave her mom a big hug. From that day on, Lily knew that sometimes it was difficult
- **One day, a little robot woke up in a big forest.** → The robot was upset because it could not find its way home. The little robot wanted to help the robot. It said, "I will help you find your way home." The little robot and the robot walked through the forest. They asked other animals if they knew where the robot's home was. They looked and looked, but they could not find the robot's home. Then, something unexpected happened. The little robot started to laugh. It was not a robot at all! It was a little robot that could talk. The little robot said, "I was hiding in the forest, and your home is in that big forest

AR decode (naive, no KV cache): 142 tokens/s single-sequence.

