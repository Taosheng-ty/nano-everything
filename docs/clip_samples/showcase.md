# Module 12 showcase: what was kept and why

400 held-out captions (the first caption of 400 random COCO val2017 images, seed 0) were used as text queries against all 5000 held-out val images, checkpoint `final.pt` (step 7392, clip loss). Objective check: the rank of the caption's own image among the 5000.

| metric over the 400 queries | value |
|---|---|
| own image ranked first (R@1) | 0.070 |
| own image in the top 5 (R@5) | 0.210 |
| own image in the top 10 | 0.315 |
| median rank of the own image | 29 |
| queries whose own image ranked worse than 50 | 155 |
| chance R@1 | 0.0002 |

Kept: 8 queries whose own image ranked first, chosen by farthest-point sampling on the text embeddings among the 28 R@1 passers (the first is the passer with the largest margin between its top-1 and top-2 image), so the panels cover different subjects rather than the eight easiest. Nothing was hand-picked.

| file | query caption | own image (COCO val2017) | top-1 cosine | margin to #2 |
|---|---|---|---|---|
| showcase_0.png | A wedding cake with fresh flower sitting on a table. | 000000495448.jpg | 0.550 | 0.107 |
| showcase_1.png | a large blue truck is driving down the street | 000000334006.jpg | 0.462 | 0.005 |
| showcase_2.png | This is a picture of three bears in a field. | 000000312586.jpg | 0.556 | 0.057 |
| showcase_3.png | Two Asian women eating chili dogs while standing on a street. | 000000513567.jpg | 0.577 | 0.014 |
| showcase_4.png | A large kite with three orange, white and black fish. | 000000017959.jpg | 0.533 | 0.008 |
| showcase_5.png | A child in a hat playing on a laptop computer | 000000358525.jpg | 0.487 | 0.018 |
| showcase_6.png | a red fire hydrant near a dirt road with trees in the background | 000000384616.jpg | 0.568 | 0.036 |
| showcase_7.png | An all white kitchen with an electric stovetop. | 000000109976.jpg | 0.525 | 0.062 |

Worst queries (own image ranked worse than 50; 155 of 400), with what the model put first instead:

- rank 3514: "A man holding holding a giant remote control." → top-1 was 000000324614.jpg, whose captions include "Young lady, wearing a black dress, brushing her teeth."
- rank 1975: "A bus traveling on a freeway next to other traffic." → top-1 was 000000057149.jpg, whose captions include "A school bus and a silver car waiting at a railroad crossing for a train to go past."
- rank 1947: "The photo of the double parking meter has a blurry city in the background." → top-1 was 000000503841.jpg, whose captions include "two traffic lights in front of a huge building"
- rank 1927: "A person is holding two apples on a plate at sum sort of celebration." → top-1 was 000000513041.jpg, whose captions include "A pizza sitting on top of a round cutting board."
- rank 1774: "A replica of a bear and her cub in a glass case in an exhibit." → top-1 was 000000254016.jpg, whose captions include "A row of doughnuts being passed through a fryer."
- rank 1599: "A bride and groom cutting their wedding cake." → top-1 was 000000439525.jpg, whose captions include "A man and a woman cutting up a small white cake."
- rank 1431: "a man that is taking a picture of a little boy" → top-1 was 000000163640.jpg, whose captions include "A man holding a piece of food by a string."
- rank 1293: "Tug boats do a good job handling water emergencies." → top-1 was 000000190140.jpg, whose captions include "A man driving a small boat with a dog sitting on it's front end."
- rank 1190: "Lavishly decorated cake and empty drinking glasses await their tropical guests" → top-1 was 000000493334.jpg, whose captions include "A sheet cake with a frosting cell phone on it."
- rank 1027: "a person sitting down with a cell phone" → top-1 was 000000119365.jpg, whose captions include "A couple of people with a laptop at a table."
- rank 1002: "A woman standing in front of an outdoor wall decorated with images and clocks." → top-1 was 000000239347.jpg, whose captions include "A picture of a recently married couple displayed behind glass."
- rank 921: "Family and friends are together at the beach." → top-1 was 000000116068.jpg, whose captions include "A couple of people that are standing in the sand with a kite."
