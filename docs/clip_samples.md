# CLIP / SigLIP samples (COCO val2017, held out)

What the released Module 12 checkpoint (`data/clip/ckpt/final.pt`: CLIP objective, batch
512, 32 epochs on COCO train, 7,392 steps) does on images and captions it never saw.
Every panel follows the series convention: amber = what went into the model, green = what
came out. Nothing here was hand-picked; the gallery below is selected by an objective
filter described in [showcase.md](clip_samples/showcase.md).

| metric (5,000 val images, 25,014 captions) | released | random init | chance |
|---|---|---|---|
| text→image R@1 / R@5 / R@10 | 0.082 / 0.230 / 0.331 | 0.000 / 0.001 / 0.002 | 0.0002 |
| image→text R@1 / R@5 / R@10 | 0.101 / 0.276 / 0.385 | 0.000 / 0.001 / 0.001 | – |
| CIFAR-10 zero-shot (8 prompt templates) | 0.276 | 0.113 | 0.10 |
| CIFAR-10 kNN, k = 20, 50k labelled train images | 0.647 | 0.341 | 0.10 |
| CIFAR-10 linear probe on frozen features | 0.643 | 0.365 | 0.10 |

The full table with all seven runs (both objectives at batch 128 / 512 / 2048 and the
ViT-from-Module-2 init) is in §5 of [the handout](clip_tutorial.md).

## Eight text queries whose own image ranked first out of 5,000

400 held-out captions were run as queries against all 5,000 val images; 28 ranked their own
image first (R@1 0.070 on this subset, R@5 0.210). These eight are a farthest-point sample
of those 28 in text-embedding space, so they cover different subjects. The caption's own
image is outlined.

![showcase gallery](clip_samples/showcase_gallery.gif)

Per-query panels: [0](clip_samples/showcase_0.png) wedding cake, [1](clip_samples/showcase_1.png)
blue truck, [2](clip_samples/showcase_2.png) three bears, [3](clip_samples/showcase_3.png)
two women eating chili dogs, [4](clip_samples/showcase_4.png) fish kite,
[5](clip_samples/showcase_5.png) child on a laptop, [6](clip_samples/showcase_6.png) fire
hydrant, [7](clip_samples/showcase_7.png) white kitchen. The misses are listed verbatim in
[showcase.md](clip_samples/showcase.md): 155 of the 400 queries ranked their own image
below 50, mostly captions about an action or a relation ("a man taking a picture of a
little boy") rather than an object or a scene.

## `play` on the 1,000-image demo gallery

```bash
python -m nano_everything.clip_train play --text "a dog on a surfboard"
```

![a dog on a surfboard](clip_samples/text_a_dog_on_a_surfboard.png)

There is no dog on a surfboard in the gallery. The model returns water scenes and surfers,
with a child on a surfboard fifth: it has "surf" and "water", not the composition.

```bash
python -m nano_everything.clip_train play --text "two chefs cooking in a restaurant kitchen"
```

![two chefs cooking](clip_samples/text_two_chefs.png)

```bash
python -m nano_everything.clip_train play --image data/vlm/raw/val2017/000000000139.jpg
```

![nearest captions](clip_samples/image_000000000139.png)

One of this image's own five captions ranks third of 5,003; the two captions above it
describe a living room with a couch and a piano, which is what the photo shows.

```bash
python -m nano_everything.clip_train play --zeroshot data/vlm/raw/val2017/000000000285.jpg --labels cat,dog,bear,bus,pizza
```

![zero-shot](clip_samples/zeroshot_000000000285.png)

## Training figures

![CLIP vs SigLIP at batch 512](clip_samples/curves_clip_vs_siglip.png)

![retrieval vs batch size](clip_samples/batch_sweep.png)

At equal pairs seen (32 epochs), batch 512 is best for both objectives and batch 2048 is
worst: with 3.79M pairs the run is short of optimizer steps, not of negatives. The two
objectives tie on retrieval at every batch size; CLIP's learned temperature ends at 36,
SigLIP's at 23 with its bias at −10.4.
