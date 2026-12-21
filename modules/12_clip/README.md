# Module 12: Contrastive Vision-Language Pretraining — CLIP and SigLIP

*Part of [nano-everything](../../README.md), module 12. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

Two encoders, one unit sphere. An image tower (the ViT you built in Module 2) and a text
tower (the base Transformer, pooled at its end-of-text token) are trained so that a picture
and its caption land close together and everything else lands far apart. You implement the
CLIP objective and the SigLIP objective, measure why contrastive learning is hungry for
batch size, and end with a model that retrieves COCO images from free text, finds the
caption of a photo, and classifies CIFAR-10 images it has never seen a label for, all from
one GPU-hour on 118k image–caption pairs.

---

## 0. Why a researcher should build this

Every modern VLM starts from a contrastively trained vision encoder: LLaVA, Qwen-VL and
PaliGemma plug a CLIP or SigLIP ViT into an LLM; Stable Diffusion, SD3 and Flux condition
on a CLIP text tower; retrieval, data filtering (LAION, DataComp) and zero-shot evaluation
all run on the same embedding space. The mechanism is a few hundred lines. The engineering
that made it work at scale is the lesson, and each piece shows up in your own experiments:

| Idea | Where you meet it here |
|---|---|
| Dual encoder, shared space | why a 256-d dot product can rank 25k captions in a millisecond; why the towers never see each other |
| InfoNCE over the batch | the loss floor `log B`; every other pair in the batch is a negative, so the batch *is* the dataset of negatives |
| Learnable temperature | why CLIP initialises at 1/0.07 and clamps at 100; watch it climb during training |
| Sigmoid loss (SigLIP) | no softmax normaliser, so pairs decouple from the batch and from each other; the `-10` bias prior |
| Batch size | retrieval vs batch at equal pairs seen; what this costs in memory and why OpenCLIP trains at 32k–160k |
| Zero-shot transfer | prompt templates turn class names into a classifier; the kNN and linear-probe rows tell you how much of the number is the text tower |

**Recommended path.** §1 through §5 in order; §5 is the experiments.

---

## 1. Setup

```
nano_everything/clip/skeleton.py    ← you implement this (docstrings are the spec)
nano_everything/clip/reference.py   ← full solution; peek only after a section passes
nano_everything/clip/train.py       ← prep / train / eval / play / plots
modules/12_clip/experiments.sh      ← the §5 runs, back to back
modules/12_clip/make_showcase.py    ← the scored gallery in modules/12_clip/samples/
modules/12_clip/test_clip.py               ← the grader, one group per section
modules/12_clip/README.md            ← this handout
modules/12_clip/samples.md             ← what the released checkpoint does, with pictures
```

Select the implementation with an environment variable:

```bash
CLIP_IMPL=skeleton  python -m pytest modules/12_clip/test_clip.py -k tower      # your code
CLIP_IMPL=reference python -m pytest modules/12_clip/test_clip.py               # sanity check the grader
```

The ViT is imported from Module 2 (`modules/02_vlm/README.md`, `vlm/reference.py`) and the
text Transformer from `modules.py`; neither is modified. Tests run on CPU in about ten
seconds.

**Workflow.** Read the section, read the docstrings of the functions it names in
`clip/skeleton.py`, implement, run the `-k` filter, repeat. Each section ends with a
*Notice*: the researcher's takeaway.

**Data.** Module 2 already prepared COCO 2017 as 224 px center crops with BPE-tokenised
captions under `data/vlm/coco224/`. This module downsamples those to 128 px
(`data/clip/coco128/`, 5.8 GB for 118,287 training images and 5,000 held-out val images
with 25,014 captions) and fetches CIFAR-10 for the zero-shot evaluation:

```bash
python -m nano_everything.clip.train prep      # ~1 minute on a GPU plus the CIFAR-10 download (162 MB)
```

Training crops 112×112 windows at random (plus a horizontal flip); evaluation takes the
center crop. With patch 14 that is an 8×8 grid of 64 image tokens, a quarter of Module 2's
compute per image, which is what makes the §5 batch sweep affordable.

---

## §1 Two towers, one space

**Background.** CLIP (Radford et al. 2021) has no cross-attention between image and text.
Each modality gets its own encoder, each encoder ends in a linear projection into a shared
`d`-dimensional space, every vector is L2-normalised, and similarity is the dot product,
scaled by a learned temperature. That independence is the whole systems story: image
embeddings can be computed once and indexed, a text query is one forward pass, and
retrieval over a million images is a matrix–vector product.

The image tower is Module 2's `VisionTransformer` (2-D RoPE, no class token). CLIP's ViT
pools with a `[CLS]` token; SigLIP (Zhai et al. 2023) pools with a *multihead attention
pooling* head (MAP): one learned query cross-attends over all patch tokens, then a residual
MLP. We use the MAP head (`pool="map"`; `"mean"` is the ablation). The text tower is the
base `TransformerLM` with its `lm_head` swapped for `nn.Identity`, so it returns the
`ln_final` hidden states, pooled at the **end-of-text token** exactly as CLIP does: under
causal attention the EOT position is the only one that has seen the entire caption, and
whatever is padded after it cannot leak in. Both projections are bias-free `Linear`s.

**Spec.** `AttentionPool.forward`, `eot_pool`, `ImageTower.forward`, `TextTower.forward`
and `TextTower.load_base_lm`, `DualEncoder.{scale, encode_image, encode_text, forward,
loss}`. `logit_scale` is a scalar parameter initialised at `log(1/0.07)` for CLIP and
`log 10` for SigLIP; `scale()` is `exp(min(logit_scale, log 100))`. `logit_bias` is `0` for
CLIP (and unused) and `-10` for SigLIP.

> **Problem (tower): 3 points**
>
> ```bash
> CLIP_IMPL=skeleton python -m pytest modules/12_clip/test_clip.py -k tower
> ```
> `test_tower_text_ignores_padding_after_eot` overwrites the padding after the EOT with
> random tokens and requires the embedding to be unchanged to 1e-5.

**Notice.** The two towers only ever meet through a `B × B` matrix of dot products. Nothing
in the architecture lets the text ask the image a question, which is why a CLIP embedding
is good at "is this a dog on a surfboard" and bad at "how many dogs" or "is the dog left of
the board": those need the token-level cross-modal attention of Module 2's VLM, which is
exactly what later systems (LLaVA, Qwen-VL) bolt on top of a frozen CLIP/SigLIP tower. Also
notice what the EOT pooling buys: the text tower is a causal LM that already knows English
(it is the base TinyStories model), so the caption embedding starts from a pretrained
representation while the ViT starts from noise. §5 measures what initialising the ViT from
Module 2's VLM is worth.

---

## §2 The CLIP objective

**Background.** Given `B` matched pairs, form `logits = scale · I @ Tᵀ` (`B × B`). Row `i`
is a `B`-way classification "which caption belongs to image `i`" with answer `i`; column
`j` is "which image belongs to caption `j`" with answer `j`. The loss is the mean of the two
cross-entropies (Radford et al. 2021, Fig. 3). Each image therefore gets `B − 1` negatives
for free, and they are *in-batch*: no memory bank, no mining, just whatever else was
sampled. The temperature is learned (`logit_scale`, initialised at 1/0.07 = 14.3) and
clamped at 100 to stop the softmax from saturating.

**Spec.** `clip_loss(img_emb, txt_emb, logit_scale)`: scalar, symmetric in its two inputs.
With `scale = 0` every row is uniform and the loss is exactly `log B`.

> **Problem (clip_loss): 2 points**
>
> ```bash
> CLIP_IMPL=skeleton python -m pytest modules/12_clip/test_clip.py -k clip_loss
> ```

**Notice.** InfoNCE is a lower bound on mutual information that saturates at `log B`
(van den Oord et al. 2018): with `B` candidates the model can never be asked to do more
than `log B` nats of work per pair, and once the positives are separated from the `B − 1`
negatives, the loss stops teaching. This is the first reason batch size matters, and it
is *statistical*, not computational: a bigger batch is a harder exam. The second reason
is the gradient of the temperature: `∂loss/∂scale` is driven by how confidently the
positives beat the negatives, so the learned scale is a running estimate of how separable
the batch is. Watch it in your runs (§5): it climbs from 14 towards 100 as training goes,
and it climbs faster at small batch because small batches are easier.

One trap specific to COCO: five captions per image. If a batch contains two captions of
the same image, one of them is a *false negative* and the loss asks the model to push a
correct pair apart. The trainer samples one caption per image per batch so that every
off-diagonal entry really is a mismatch. Web-scale datasets have the same problem at
lower density (near-duplicate images, boilerplate captions) and mostly ignore it.

---

## §3 The SigLIP objective

**Background.** SigLIP (Zhai et al. 2023) replaces the softmax with `B²` independent binary
classifications: `z_ij = +1` on the diagonal and `−1` elsewhere,
`loss = −(1/B) Σ_ij log σ(z_ij (scale · I_i · T_j + bias))`. Two things change. First,
there is no normaliser that couples a row's entries, so the loss of a batch is the sum of
its pairwise terms and a pair's term does not depend on what else is in the batch. That is
what lets SigLIP be computed in *chunks*: each device scores its images against one chunk
of texts at a time and swaps texts with its neighbours, with no all-gather of the full
`B × B` matrix. Second, the negatives now dominate numerically (`B² − B` of them against
`B` positives), so SigLIP adds a learned bias initialised at `−10` and starts the
temperature at `t' = log 10`: at init every negative pair contributes `log(1 + e^{−10}) ≈ 0`
and the loss is just the positives' term, instead of `B · log 2` of mostly-negative
noise.

**Spec.** `siglip_loss(img_emb, txt_emb, logit_scale, logit_bias)`;
`DualEncoder.loss` dispatches on `cfg.loss`.

> **Problem (siglip): 2 points**
>
> ```bash
> CLIP_IMPL=skeleton python -m pytest modules/12_clip/test_clip.py -k siglip
> ```
> `test_siglip_pair_terms_do_not_depend_on_the_rest_of_the_batch` drops one pair from a
> batch and checks that SigLIP's remaining terms are untouched while CLIP's row-0 term
> moves.

**Notice.** "Decoupled from batch size" means two different things, and only one is true.
*Computationally*, yes: SigLIP's loss is a sum over pairs, so it can be computed over any
partition of the batch and never needs the full similarity matrix in one place.
*Statistically*, no: the number of negatives each positive is compared against is still
`B − 1`, and SigLIP's own paper finds that quality saturates around 32k pairs per batch,
the same regime CLIP needs. What SigLIP changes at *small* batch is the gradient: with a
softmax, a hard negative steals probability mass from the positive; with a sigmoid, each
negative is a separate loss term whose gradient saturates once it is confidently
negative, so a handful of hard negatives cannot swamp the positive. The paper reports
sigmoid > softmax at batch sizes below 16k, and our §5 runs test that claim at 128, 512
and 2048 pairs.

---

## §4 Evaluation: retrieval, zero-shot, and the baselines that give it context

**Background.** Three measurements, each with a known chance level.

*Retrieval* on the 5,000 held-out COCO val images and their 25,014 captions. Text→image:
for each caption, rank all 5,000 images by cosine and report whether its own image is in
the top K (R@1/5/10; chance R@1 is 1/5000). Image→text: for each image, rank all 25,014
captions and report the rank of its *best* caption (the standard COCO protocol: a hit if
any of the image's five captions is in the top K).

*Zero-shot classification*, CLIP's signature result: embed each class name through a set
of prompt templates ("a photo of a {}.", "a blurry photo of a {}.", …), average the
template embeddings (CLIP's prompt ensembling), re-normalise, and classify an image by its
nearest class embedding. No labels are used. We evaluate on CIFAR-10 (10 classes, 10,000
test images at 32 px, upsampled to 112; chance 10%), which is deliberately out of
distribution for a COCO-trained model: deer and frogs are not COCO objects.

*Baselines that use the labels*: a weighted kNN classifier (k = 20, cosine, Wu et al. 2018)
and a linear probe fitted on the 50,000 CIFAR-10 training images' frozen embeddings. These
tell you how much of the zero-shot number is the *image* tower (kNN and probe use it alone)
and how much is the *text* tower's ability to turn "a photo of a frog" into the right
direction.

**Spec.** `retrieval_ranks(img_emb, txt_emb, txt_to_img)` returns 0-based ranks for both
directions, computed in chunks so a `25k × 5k` matrix is never materialised at once;
`recall_at_k`, `retrieval_metrics`; `zero_shot_weights(encode_text, tokenize, classnames,
templates)`, `zero_shot_predict`; `knn_predict`, `fit_linear_probe`.

> **Problem (retrieval, zero_shot, knn): 3 points**
>
> ```bash
> CLIP_IMPL=skeleton python -m pytest modules/12_clip/test_clip.py -k "retrieval or zero_shot or knn"
> ```

**Notice.** Always report the random-initialisation row. A random ViT with mean pooling is
already a non-trivial feature extractor (random convolutions preserve colour and texture
statistics), so a kNN on random features scores well above chance on CIFAR-10, and a
contrastively trained model that only matched it would have learned nothing. The
zero-shot column is the one that cannot be faked by the image tower alone: with random
weights it sits at chance because the text tower has no idea which direction "frog"
points. Reading the three columns together is how to tell "learned a visual
representation" from "learned to align two modalities".

---

## §5 Experiments

All runs share the recipe: COCO 2017 train (118,287 images, one random caption per image
per visit), 112 px random crops with a horizontal flip, bf16 autocast, AdamW
(β = 0.9/0.98, ε = 1e-6, weight decay 0.1 on matrices), lr 5e-4 for the image tower and
projections and 2.5e-4 for the pretrained text tower, 5% linear warmup then cosine to 5%,
gradient clipping at 1.0, **32 epochs = 3.79M pairs for every run**. Only the batch size,
the objective and the initialisation change. The batch sweep is therefore at *equal pairs
seen*, which means the batch-2048 run takes 1,824 steps and the batch-128 run 29,568.
Evaluation is on all 5,000 val images and 25,014 captions.

```bash
bash modules/12_clip/experiments.sh     # 7 runs, about 1.5 GPU-hours on one H200 → data/clip/runs/<name>/
python -m nano_everything.clip.train plots   # → modules/12_clip/samples/{curves_clip_vs_siglip,batch_sweep}.png
```

> **Problem (experiments): 4 points**
>
> Run `modules/12_clip/experiments.sh` (or any subset by hand) and the random-init eval
> (`clip_train eval --random-init`). Produce the two figures and a table with every row
> below, then write one paragraph each on: (a) CLIP vs SigLIP at the same batch, (b)
> retrieval vs batch size at equal pairs seen and what that says about the two reasons
> batch size matters (§2, §3 Notices), (c) zero-shot vs kNN vs linear probe on CIFAR-10,
> (d) ViT from scratch vs initialised from Module 2's VLM.

**Results from the reference runs** (5,000 val images / 25,014 captions; CIFAR-10 test,
10,000 images; chance: t2i R@1 0.0002, CIFAR 0.10):

| run | batch | steps | text→image R@1 / R@5 / R@10 | image→text R@1 / R@5 / R@10 | CIFAR-10 zero-shot | kNN | linear probe |
|---|---|---|---|---|---|---|---|
| random init (step 0) | – | 0 | 0.000 / 0.001 / 0.002 | 0.000 / 0.001 / 0.001 | 0.113 | 0.341 | 0.365 |
| CLIP, batch 128 | 128 | 29,568 | 0.077 / 0.228 / 0.329 | **0.103** / 0.280 / 0.390 | 0.306 | **0.656** | **0.644** |
| **CLIP, batch 512 (released)** | 512 | 7,392 | 0.082 / 0.230 / 0.331 | 0.101 / 0.276 / 0.385 | 0.276 | 0.647 | 0.643 |
| CLIP, batch 2048 | 2048 | 1,824 | 0.071 / 0.209 / 0.304 | 0.095 / 0.249 / 0.351 | 0.273 | 0.635 | 0.635 |
| SigLIP, batch 128 | 128 | 29,568 | 0.076 / 0.227 / 0.330 | 0.098 / 0.267 / 0.383 | 0.262 | 0.645 | 0.629 |
| SigLIP, batch 512 | 512 | 7,392 | **0.083** / **0.236** / **0.339** | 0.102 / **0.281** / 0.387 | 0.250 | 0.640 | 0.630 |
| SigLIP, batch 2048 | 2048 | 1,824 | 0.070 / 0.209 / 0.304 | 0.091 / 0.246 / 0.348 | 0.230 | 0.610 | 0.614 |
| CLIP, batch 512, ViT from Module 2's VLM | 512 | 7,392 | 0.076 / 0.225 / 0.326 | 0.100 / 0.268 / 0.366 | **0.316** | 0.646 | 0.630 |

Evaluation noise alone (25,014 binomial trials at p ≈ 0.08) is ±0.002 on R@1; the
training-seed noise is unknown (one seed per cell), so treat differences under about 0.005
as ties. The held-out R@1 printed during training is on a 1,000-image gallery and is about
2.5× higher (0.203 text→image for the released run): recall depends on the gallery size,
which is why retrieval numbers are only comparable at the same gallery.

![CLIP vs SigLIP at batch 512: training loss and the learned temperature](samples/curves_clip_vs_siglip.png)

![retrieval vs contrastive batch size at equal pairs seen](samples/batch_sweep.png)

- (a) *CLIP and SigLIP tie at every batch size*: 0.082 vs 0.083 text→image R@1 at 512,
  0.077 vs 0.076 at 128, 0.071 vs 0.070 at 2048, and the same within 0.005 for
  image→text. The SigLIP paper's small-batch advantage for the sigmoid does not appear on
  118k pairs: at this data scale the two objectives find the same embedding space. They do
  differ in two visible ways. The learned temperature ends at 36 for CLIP and 23 for SigLIP
  (with the bias at −10.4): the sigmoid's margin is set by `scale · cos + bias`, so it needs
  a smaller scale for the same separation. And SigLIP's zero-shot CIFAR-10 is consistently
  lower (0.262 / 0.250 / 0.230 vs 0.306 / 0.276 / 0.273): the pairwise loss has no
  normaliser forcing probability mass to be distributed over the alternatives, and
  zero-shot classification is exactly a softmax over alternatives. One seed per cell, so
  read the zero-shot gap as a lead, not a result.
- (b) *At equal pairs seen, bigger batches do not win*: 512 is best, 128 is within noise of
  it, and 2048 is worst on every retrieval metric for both objectives (0.071 vs 0.082). The
  §2 and §3 Notices gave two reasons batch size matters, and this experiment isolates them.
  The *statistical* one (more negatives, higher `log B` ceiling) is real but not binding
  here: the batch-512 run ends at a training loss of 1.0 against a ceiling of `log 512 =
  6.2`, so the exam is far from saturated. What binds is *optimisation*: at a fixed budget
  of 3.79M pairs, batch 2048 takes 1,824 optimizer steps against 7,392 and 29,568, and
  the 4× fewer updates cost more than the 4× more negatives buy. CLIP and SigLIP run 32k
  batches on 10⁸–10¹⁰ pairs where steps are not scarce; there the ceiling argument wins.
  The honest statement of the batch-size story is therefore "large batches pay once you
  have the data to take enough steps with them", and a sweep that holds *steps* fixed
  (which many papers' batch-size figures implicitly do, since it also holds compute fixed
  per step but gives large batches more data) would show the opposite trend.
- (c) *Zero-shot works and the baselines say how much*: 0.276 on CIFAR-10 against chance
  0.10, with nothing but class names fed through eight prompt templates. The kNN on the same
  frozen image embeddings scores 0.647 and the linear probe 0.643, so the image tower
  knows considerably more than the text tower can address by name. Both label-using rows
  for the random-init model (0.341 / 0.365) show how much of a kNN score random features
  provide for free, and random init's zero-shot sits at chance (0.113): the one column the
  image tower cannot fake. Per class, zero-shot is good on COCO-like categories (bird 0.81,
  airplane 0.37, horse 0.35, dog 0.33) and near zero on deer (0.05) and frog (0.10), which
  COCO captions almost never mention, and poor on automobile (0.11) and truck (0.13), where
  the 10k-token TinyStories BPE splits the word into fragments the text tower was never
  trained to read. Zero-shot inherits the vocabulary of the pretraining captions.
- (d) *Initialising the ViT from Module 2's captioning VLM does not help retrieval*: 0.076
  vs 0.082 text→image R@1, 0.100 vs 0.101 image→text, with a lower final training loss
  (0.92 vs 1.01) and a higher zero-shot CIFAR-10 (0.316 vs 0.276). The captioning ViT was
  trained at 224 px on a 16×16 grid and is reused at 112 px on 8×8, so its features start
  mis-scaled; the contrastive objective then has to unlearn a representation tuned for
  next-token prediction of captions rather than for discrimination between images. It
  fits the training pairs better and transfers to a different image distribution slightly
  better, but does not rank held-out COCO images better. The result is one seed; the lesson
  that survives noise is that a 118k-image contrastive run reaches the same place from
  noise as from a captioning init of the same size, i.e. the init is not the bottleneck,
  the data is.

---

## Training

The released checkpoint is the CLIP run at batch 512 (`data/clip/ckpt/final.pt`,
model-only state dict plus its config; `eval.json` beside it holds the table row):

```bash
python -m nano_everything.clip.train prep                                   # once
python -m nano_everything.clip.train train --out clip_b512 --loss clip --batch 512 --epochs 32   # ~8 min alone on one H200, 18 min sharing it
python -m nano_everything.clip.train eval  --ckpt data/clip/runs/clip_b512/final.pt
```

What the log looked like for that run: the CLIP loss starts at `log B` (6.20 at step 50
for batch 512), is 4.10 after three epochs (step 700), 3.38 at step 1,400, 2.09 at step
3,700 and 1.01 at the end; the logit scale rises from 14.3 and is still rising when the
learning rate decays (17.6 at step 1,400, 26.6 at 3,700, 36.1 at the end); the held-out
R@1 on 1,000 images printed every tenth of the run ends at 0.203 text→image / 0.266
image→text. SigLIP's loss starts at 7.8 (the positives' term at `t' = log 10, b = −10`,
plus a little from the negatives), ends at 2.07, and its scale ends lower than CLIP's (23
vs 36) with the bias at −10.4. Both curves are in the figure above; neither run has
plateaued, so more epochs would help both. The sweep's seven runs took about 1.5
GPU-hours in total with the two lanes sharing one H200.
`--init-vit data/vlm/ckpt/final.pt` starts the image tower from Module 2 instead of from
noise (the last table row).

---

## Try it

`play` defaults to `data/clip/ckpt/final.pt` (which is where `bash
scripts/download_checkpoints.sh clip` puts it), runs on CPU, and embeds a gallery of 1,000
held-out COCO val images and their 5,000 captions on first use (about 30 seconds on 8 CPU threads, then
cached under `data/clip/play/`). Every command prints its ranking and writes a bannered
PNG (amber = what went in, green = what came out) next to the cache.

```bash
# text → the top-5 held-out images
python -m nano_everything.clip.train play --text "a dog on a surfboard"

# image → the nearest held-out captions (its own captions are marked if it is a val image)
python -m nano_everything.clip.train play --image data/vlm/raw/val2017/000000000139.jpg

# zero-shot classification with prompt templates
python -m nano_everything.clip.train play --zeroshot photo.jpg --labels cat,dog,bear,bus,pizza

# five random held-out images → nearest captions, with the rank of their own caption
python -m nano_everything.clip.train play --demo 5
```

Real output with the released checkpoint (unedited):

```
$ python -m nano_everything.clip.train play --text "a dog on a surfboard"
checkpoint: data/clip/ckpt/final.pt  (step 7392, clip loss, logit scale 36.1)
(encoded a gallery of 1000 images / 5003 captions in 28s → data/clip/play/gallery_1000_90ec3f23.pt)

query: "a dog on a surfboard"   →  top-5 of 1000 held-out COCO val images
  #1  sim 0.404  000000046497.jpg   (a reference caption: Two little girls sitting on the side of a white boat.)
  #2  sim 0.389  000000043435.jpg   (a reference caption: Two surfers catching two different waves, one after the other.)
  #3  sim 0.388  000000048555.jpg   (a reference caption: A group of people on horses racing together.)
  #4  sim 0.388  000000119088.jpg   (a reference caption: The men are up to their knees in the water.)
  #5  sim 0.356  000000079031.jpg   (a reference caption: A kid on a surboard riding a little wave)
wrote data/clip/play/text_a_dog_on_a_surfboard.png

$ python -m nano_everything.clip.train play --text "two chefs cooking in a restaurant kitchen"
query: "two chefs cooking in a restaurant kitchen"   →  top-5 of 1000 held-out COCO val images
  #1  sim 0.501  000000044279.jpg   (a reference caption: Two men work in the kitchen of a restaurant.)
  #2  sim 0.441  000000052996.jpg   (a reference caption: A group of women in military outfits helping other women in a kitchen.)
  #3  sim 0.420  000000040083.jpg   (a reference caption: A couple of people sitting under an umbrella.)
  #4  sim 0.355  000000009891.jpg   (a reference caption: The man is loading luggage suitcases onto the cart in the parking lot.)
  #5  sim 0.352  000000036494.jpg   (a reference caption: the people are all in a restaurant some are sitting)

$ python -m nano_everything.clip.train play --image data/vlm/raw/val2017/000000000139.jpg
image: data/vlm/raw/val2017/000000000139.jpg  →  top-5 of 5003 held-out captions
  #1  sim 0.490  a living room with a couch and piano
  #2  sim 0.484  A large brown sectional sofa has people on it.
  #3  sim 0.465  A room with chairs, a table, and a woman in it.   ← one of this image's own captions
  #4  sim 0.461  a large piano in a home living room
  #5  sim 0.460  A spacious living room with three windows and a wooden floor.
  best own caption ranks #3 of 5003

$ python -m nano_everything.clip.train play --zeroshot data/vlm/raw/val2017/000000000285.jpg --labels cat,dog,bear,bus,pizza
zero-shot: data/vlm/raw/val2017/000000000285.jpg  over ['cat', 'dog', 'bear', 'bus', 'pizza']
  bear             100.0%
  dog                0.0%
  cat                0.0%
  pizza              0.0%
  bus                0.0%

$ python -m nano_everything.clip.train play --demo 3
held-out image 000000101420.jpg  →  top-5 of 5003 held-out captions
  #1  sim 0.526  A lone cat lounging on top of a counter.
  #2  sim 0.460  A cat sleeping on a table with its paw extended out.
  #3  sim 0.444  A cat lying in the sun on a table.
  #4  sim 0.432  A brown glass on the table for display art
  #5  sim 0.431  A table topped with wooden combs and plastic display cases.
  best own caption ranks #19 of 5003

held-out image 000000044279.jpg  →  top-5 of 5003 held-out captions
  #1  sim 0.515  Chefs working in a kitchen at a restaurant
  #2  sim 0.492  Two men work in the kitchen of a restaurant.   ← one of this image's own captions
  #3  sim 0.489  Some people are in a kitchen with a big pot on the stove.
  #4  sim 0.485  A group of people work in a kitchen together.
  #5  sim 0.478  two women are talking while they cook in a kitchen
  best own caption ranks #2 of 5003

held-out image 000000090208.jpg  →  top-5 of 5003 held-out captions
  #1  sim 0.552  a green double decker bus sits at the front of a row of buses   ← one of this image's own captions
  #2  sim 0.539  Several green and red double decker buses lined up parked.   ← one of this image's own captions
  #3  sim 0.492  A green and two red double decker tour buses.   ← one of this image's own captions
  #4  sim 0.467  A double decker bus parked near a curb by trees.
  #5  sim 0.462  a double decker bus sits parked on a curb
  best own caption ranks #1 of 5003
```

Read the first query honestly: there is no dog on a surfboard among the 1,000 gallery
images, and the model returns water, boats and surfers, ranking "a kid on a surfboard"
fifth behind two girls on a boat. It has learned "surf" and "water" as a scene, not "dog +
surfboard" as a composition; the second query, which does have a match in the gallery,
puts it first with a 0.06 margin. The `--image` query finds a room with a couch and a
piano (the photo shows a living room with a piano) and ranks one of the image's own five
captions third of 5,003. The zero-shot call is a bear at 100%: with the learned scale at
36, a 0.05 cosine gap becomes a softmax gap of `e^{1.8}`, so zero-shot probabilities from
a CLIP model are sharp whether or not they are right.

![text query: top-5 held-out images](samples/text_a_dog_on_a_surfboard.png)

![text query with a match in the gallery](samples/text_two_chefs.png)

![image query: nearest held-out captions](samples/image_000000000139.png)

![zero-shot over five labels](samples/zeroshot_000000000285.png)

Eight more text queries, chosen by an objective filter rather than by hand: 400 held-out
captions (the first caption of 400 random val images) were run against **all 5,000** val
images, and a query passes if its own image ranks first. 28 of 400 did (R@1 0.070, R@5
0.210, median rank 29 on this subset, in line with the full-set 0.082); the eight shown are
a farthest-point sample of the passers in text-embedding space so they cover different
subjects. `modules/12_clip/samples/showcase.md` lists every kept query with its margin and the
twelve worst misses verbatim (155 of 400 queries ranked their own image below 50; the
worst, "A man holding holding a giant remote control", ranked it 3,514th). Regenerate with
`python modules/12_clip/make_showcase.py`.

![eight held-out text queries whose own image ranked first](samples/showcase_gallery.gif)

---

## Appendix A: how this maps to the real system

Named systems: CLIP (Radford et al. 2021), SigLIP (Zhai et al. 2023) and SigLIP 2
(Tschannen et al. 2025), OpenCLIP (Ilharco et al. 2021; Cherti et al. 2023, "Reproducible
scaling laws"), and the Big Vision codebase SigLIP is trained in. Verdicts: SAME = the
mechanism matches up to scale; SIMPLIFIED = same mechanism, a real-system detail dropped
(what the real one is); OMITTED = the real system has a component with no counterpart here
(why).

| Component | This module (`clip/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Data | COCO 2017: 118k images × 5 human captions, one caption per image per batch; 5k val for retrieval | CLIP: 400M web pairs (WIT); OpenCLIP: LAION-400M/2B, DataComp-1B; SigLIP: WebLI (10B); alt-text, not human captions | SIMPLIFIED (118k curated pairs vs 10⁸–10¹⁰ noisy ones; the loss and the retrieval protocol are the standard ones) |
| Image preprocessing | 224 → 128 px, random 112 px crop + flip at train, center crop at eval, CLIP's mean/std | CLIP: random square crop only, 224 px (336 for L/14@336); SigLIP: 224/256/384/512 px, inception-crop; no flip in either | SIMPLIFIED (resolution; we add a flip because 118k images are revisited 32 times) |
| Image tower | Module 2's `VisionTransformer`: patch 14, width 384, 6 layers, 2-D RoPE, no class token, 12.7M params incl. the MAP head | CLIP: ViT-B/32 … ViT-L/14 with a `[CLS]` token and learned absolute positions (86M–304M); SigLIP: ViT-B/16 … So400m with learned positions and a MAP head; OpenCLIP: up to ViT-G/14 (1.8B) | SAME (a ViT with pooling and projection); SIMPLIFIED (size; RoPE instead of learned positions; CLIP's `[CLS]` replaced by SigLIP's MAP head) |
| Image pooling | `AttentionPool`: one learned probe, MHA over patches, residual RMSNorm → SwiGLU | SigLIP / Big Vision `MAPHead`: identical structure with LayerNorm → GELU MLP; CLIP: `[CLS]` token then LayerNorm | SAME (SigLIP); the `"mean"` option is the ablation |
| Text tower | The base `TransformerLM` (4 layers, width 512, 16 heads, 17.7M params) initialised from the TinyStories LM, 10k BPE, causal mask, pooled at EOT, context 48 | CLIP: 12-layer width-512 causal Transformer (63M), 49k BPE, context 76, **from scratch**, pooled at EOT (`argmax` of token ids); SigLIP: from-scratch Transformer pooled at the last token; OpenCLIP: same as CLIP | SAME (causal Transformer with EOT pooling and projection); SIMPLIFIED (pretrained init on a children's-story LM instead of from scratch on alt-text; size) |
| Projection + normalisation | Bias-free `Linear` to 256-d on each side, `F.normalize` | CLIP: `visual.proj` / `text_projection` (no bias) to 512–768-d, L2-normalised; SigLIP: head `Dense` to 768–1152-d | SAME |
| Temperature | `logit_scale` init `log(1/0.07)`, `clamp(max=log 100)`, learned | CLIP §2.5: identical init and clamp; OpenCLIP: identical (`logit_scale` parameter, clamped to 100 in `train_one_epoch`) | SAME |
| Objective (CLIP) | `clip_loss`: symmetric cross-entropy over the in-batch `B × B` logits | CLIP Fig. 3 / OpenCLIP `ClipLoss`: identical formula; computed over the *global* batch after all-gathering embeddings across GPUs | SAME (formula); OMITTED (all-gather: one GPU here) |
| Objective (SigLIP) | `siglip_loss`: pairwise `−log σ(z · (s·I·T + b))` summed over `B²` and divided by `B`; `t' = log 10`, `b = −10` learned | SigLIP eq. 2, identical init; Big Vision computes it in chunks swapping text embeddings between devices; OpenCLIP `SigLipLoss` with neighbour exchange | SAME (formula and init); OMITTED (the chunked multi-device exchange) |
| Batch size | 128 / 512 / 2048 pairs on one GPU (§5) | CLIP: 32,768; OpenCLIP: 32k–160k across hundreds of GPUs; SigLIP: 32k (quality saturates there) | SIMPLIFIED (scale; the sweep shows the trend) |
| Recipe | AdamW β₂ = 0.98, ε = 1e-6, wd 0.1, cosine with 5% warmup, 32 epochs, bf16, grad clip 1.0 | CLIP: Adam w/ decoupled wd 0.2, β₂ = 0.98, ε = 1e-6, cosine, 2k warmup steps, 32 epochs, mixed precision, lr 5e-4 (B/32); SigLIP: similar with β₂ = 0.95 | SAME (32 epochs, same optimiser family) |
| Inference | `play`: embed the gallery once, text query = one forward pass + matrix–vector product | Same; production adds an ANN index (FAISS) over billions of embeddings | SAME |
| Evaluation | COCO 5k retrieval R@1/5/10 both directions; CIFAR-10 zero-shot with 8 prompt templates; kNN and linear probe; random-init row | CLIP: COCO/Flickr retrieval, 27-dataset zero-shot suite with 80 ImageNet templates, linear probes; SigLIP: ImageNet zero-shot, COCO retrieval | SAME (protocol); SIMPLIFIED (one small zero-shot set) |
| Data curation | none (COCO is already clean) | LAION: CLIP-score filtering; DataComp: filtering is the benchmark; CLIP: 500k query-balanced construction | OMITTED (requires a trained CLIP to bootstrap) |
| Patch dropout | none | FLIP (Li et al. 2023) / OpenCLIP `--force-patch-dropout`: drop 50–75% of patches during training for 2–4× throughput | OMITTED (64 tokens per image is already cheap) |
| SigLIP 2 additions | none | captioning decoder loss (LocCa), self-distillation and masked prediction (SILC/TIPS), NaFlex variable aspect/resolution, multilingual data | OMITTED (each is its own module; the base SigLIP objective is unchanged in SigLIP 2) |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 towers | OpenAI `CLIP/clip/model.py` (`VisionTransformer`, `encode_text` with `argmax` EOT pooling, `logit_scale`); Big Vision `models/vit.py` (`MAPHead`) and `models/proj/image_text/two_towers.py` |
| §2 CLIP loss | OpenCLIP `src/open_clip/loss.py` (`ClipLoss`, `gather_features`) |
| §3 SigLIP loss | Big Vision `trainers/proj/image_text/siglip.py` (chunked loss); OpenCLIP `SigLipLoss` (`neighbour_exchange`) |
| §4 evaluation | OpenCLIP `zero_shot.py` and `zero_shot_metadata.py` (the ImageNet templates); CLIP paper §3.1.4 (prompt ensembling) |
| §5 batch | CLIP §2.5; SigLIP §3.1 and Fig. 2 (batch size sweep); OpenCLIP's reproducible scaling laws (batch 32k–160k) |

## Appendix B: extensions and what is left out

Left out on purpose: the MoCo-style queue / memory bank and the gradient-cache two-pass
trick (both single-GPU workarounds for small batches that production systems replaced with
multi-GPU all-gather), SigLIP 2's extra losses, and data curation.

- **All-gather contrastive loss on two GPUs** (about 60 lines): gather both towers'
  embeddings with `all_gather` (with gradient, as OpenCLIP's `--gather-with-grad`),
  compute the loss over the global batch, and check it equals the single-GPU loss at the
  same global batch. Turns the OMITTED all-gather row into SAME.
- **Chunked SigLIP**: implement Big Vision's text-chunk swapping on two GPUs so the full
  `B × B` matrix never exists, and verify against §3.
- **Patch dropout** (FLIP): drop a random 50% of patch tokens during training and measure
  the throughput–quality trade at equal wall-clock.
- **Locked-image tuning (LiT, Zhai et al. 2022)**: freeze a Module 2 ViT and train only the
  text tower; compare to §5(d).
- **Use the tower downstream**: swap this module's image tower into Module 2's VLM as a
  frozen encoder (the LLaVA recipe) and compare captioning BLEU against Module 2's
  from-scratch ViT; or feed its text embeddings to Module 4's DiT as the conditioning
  (the Stable Diffusion recipe).

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 tower | 3 |
| §2 clip_loss | 2 |
| §3 siglip | 2 |
| §4 retrieval / zero_shot / knn | 3 |
| §5 experiments | 4 |
| **Total** | **14** |
