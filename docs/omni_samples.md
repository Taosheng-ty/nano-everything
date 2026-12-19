# Omni samples: held-out examples from the released model
Checkpoint `$NANO_DATA/omni/ckpt/final.pt`, greedy decoding, examples drawn with `--seed 1` (not selected). Audio and images are copied into `omni_samples/`; the GIF is the first pair that the demo drew.

![hear and see](omni_samples/hear_and_see.gif)

## LJSpeech held-out clips → `transcribe:`

---

audio: [LJ007-0043.wav](omni_samples/LJ007-0043.wav)

**transcript:** were associated continually with a number of those who could look with certainty on a mitigation of punishment  
*reference:* were associated continually with a number of those who could look with certainty on a mitigation of punishment

---

audio: [LJ028-0309.wav](omni_samples/LJ028-0309.wav)

**transcript:** after the twenty days are overbid whole army attack the city on every side and put me two bodies of persians  
*reference:* after the twenty days are over bid thy whole army attack the city on every side and put me two bodies of persians

---

audio: [LJ043-0133.wav](omni_samples/LJ043-0133.wav)

**transcript:** a attack on general walker  
*reference:* attack on general walker

---

audio: [LJ040-0227.wav](omni_samples/LJ040-0227.wav)

**transcript:** mrs siegel concluded her report with the statement that quote  
*reference:* mrs siegel concluded her report with the statement that quote

## COCO val2017 images → `caption:`

---

![000000058636.jpg](omni_samples/000000058636.jpg)

**caption:** A street sign that reads "HOTO" is posted on a pole.  
*reference:* A large wooden pole with a green street sign hanging from it.

---

![000000239627.jpg](omni_samples/000000239627.jpg)

**caption:** A cat is sleeping on a bed with a stuffed animal.  
*reference:* A white kitchen sink filled with dishes and eating utensils.

---

![000000114884.jpg](omni_samples/000000114884.jpg)

**caption:** A group of people standing around a skateboard park.  
*reference:* A woman with a cigarette standing, while a group of people with luggage walk towards a bus.

---

![000000468925.jpg](omni_samples/000000468925.jpg)

**caption:** A plate of food with a sandwich and a cup of coffee.  
*reference:* a plate with bacon, eggs and hamburger topped with bananas

## Flickr8k test pairs: spoken caption + picture

---

![3484649669_7bfe62080b.jpg](omni_samples/3484649669_7bfe62080b.jpg)

audio: [3484649669_7bfe62080b_2.wav](omni_samples/3484649669_7bfe62080b_2.wav)

**transcript:** a young girl plays in fountain water  
*reference:* a young girl plays in fountain water

**caption:** A dog laying on a couch with a stuffed animal.  
*reference:* A girl with a black swimsuit plays in the sprinkler .

**does the speech match the picture?** no (P(yes) = 0.34)  
*truth:* yes

---

![3359551687_68f2f0212a.jpg](omni_samples/3359551687_68f2f0212a.jpg)

audio: [3541474181_489f19fae7_3.wav](omni_samples/3541474181_489f19fae7_3.wav)

**transcript:** a snowboarder is in the air  
*reference:* a snowboarder is in the air

**caption:** A man riding a skateboard down a street.  
*reference:* A girl does a cartwheel in the street while people watch from the sidewalk .

**does the speech match the picture?** no (P(yes) = 0.00)  
*truth:* no

---

![3259666643_ae49524c81.jpg](omni_samples/3259666643_ae49524c81.jpg)

audio: [3259666643_ae49524c81_4.wav](omni_samples/3259666643_ae49524c81_4.wav)

**transcript:** the man in white is playing basketball against the man in blue  
*reference:* the man in white is playing basketball against the man in blue

**caption:** A man and a woman are playing a video game.  
*reference:* A basketball player performing a lay-up .

**does the speech match the picture?** yes (P(yes) = 0.82)  
*truth:* yes

---

![1808370027_2088394eb4.jpg](omni_samples/1808370027_2088394eb4.jpg)

audio: [2682382530_f9f8fd1e89_4.wav](omni_samples/2682382530_f9f8fd1e89_4.wav)

**transcript:** a man in wearing shorts and no shirt is hiking a gas station from his clothing  
*reference:* a young man wearing shorts and no shirt is high kicking as water flies from his clothing

**caption:** A brown and white dog standing on a rocky surface.  
*reference:* A dog swims towards a waterfall .

**does the speech match the picture?** no (P(yes) = 0.21)  
*truth:* no
