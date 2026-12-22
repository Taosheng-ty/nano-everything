# Module 12: Contrastive Vision-Language Pretraining — CLIP and SigLIP

*Part of [nano-everything](../../README.md), module 12. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

Two encoders, one unit sphere. An image tower (the ViT you built in Module 2) and a text
tower (the base Transformer, pooled at its end-of-text token) are trained so that a picture
and its caption land close together and everything else lands far apart. You implement the
CLIP objective and the SigLIP objective, derive why the learned temperature climbs and why
SigLIP's bias starts at −10, count what a 32k-pair contrastive batch costs at CLIP ViT-L/14
scale, measure why contrastive learning is hungry for batch size, and end with a model that
retrieves COCO images from free text, finds the caption of a photo, and classifies CIFAR-10
images it has never seen a label for, all from about one GPU-hour on 118k image–caption pairs.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Two towers, one space](#1-two-towers-one-space) ·
[§2 The CLIP objective](#2-the-clip-objective) ·
[§3 The SigLIP objective](#3-the-siglip-objective) ·
[§4 Evaluation](#4-evaluation-retrieval-zero-shot-and-the-baselines-that-give-it-context) ·
[§5 Experiments](#5-experiments) ·
[Training](#training) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions-and-what-is-left-out) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- build a dual encoder whose text side is a causal LM pooled at the end-of-text token, and
  prove that nothing padded after that token can reach the embedding (the padding test of §1,
  to 1e-5);
- write the symmetric InfoNCE loss, show that it equals $\log B$ at zero scale, and derive
  the gradient of the loss with respect to the learned temperature, which explains the
  temperature curve of every CLIP run;
- write the SigLIP sigmoid loss, show on paper why its pairs decouple from the batch and
  what the $-10$ bias does to the loss and to its own gradient at initialisation;
- implement COCO retrieval in both directions with the best-of-five protocol, prompt-ensembled
  zero-shot classification, and the kNN and linear-probe baselines that say how much of a
  zero-shot number is the image tower;
- account for a 32,768-pair contrastive batch at CLIP ViT-L/14 shapes: logit entries,
  bytes, FLOPs against the towers, and the communication volume of an all-gather against
  SigLIP's chunked schedule;
- read a batch-size sweep at equal pairs seen and separate the statistical reason batch
  size matters from the optimisation one.

**Budget.** Points are coding + written; hours assume you have done Module 2.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Two towers | 3 + 1 | 2 | CPU |
| §2 CLIP objective | 2 + 2 | 1.5 | CPU |
| §3 SigLIP objective | 2 + 2 | 1.5 | CPU |
| §4 Evaluation | 3 + 1 | 2 | CPU |
| §5 Experiments | 4 + 2 | 2 + waiting | about 1.5 GPU-hours (one H200) |
| **Total** | **14 + 8 = 22** | ~9 | |

---

## 0. Why a researcher should build this

Every modern VLM starts from a contrastively trained vision encoder: LLaVA [14], Qwen-VL and
PaliGemma plug a CLIP or SigLIP ViT into an LLM; Stable Diffusion, SD3 and Flux condition
on a CLIP text tower; retrieval, data filtering (LAION [12], DataComp [13]) and zero-shot
evaluation all run on the same embedding space. The mechanism is a few hundred lines. The
engineering that made it work at scale is the lesson, and each piece shows up in your own
experiments:

| Idea | Where you meet it here |
|---|---|
| Dual encoder, shared space [1] | why a 256-d dot product can rank 25k captions in a millisecond; why the towers never see each other (Figure 1) |
| InfoNCE over the batch [3] | the loss starts at $\log B$ (eq. 5); every other pair in the batch is a negative, so the batch *is* the dataset of negatives |
| Learnable temperature [1, 4] | why CLIP initialises at $1/0.07$ and clamps at 100; the gradient you derive in §2 says when it climbs and when it stops |
| Sigmoid loss (SigLIP) [2] | no softmax normaliser, so pairs decouple from the batch and from each other; the $-10$ bias prior and its gradient at step 0 |
| Batch size [1, 2, 7] | retrieval vs batch at equal pairs seen; what a 32k batch costs in logits, bytes and network traffic, and why SigLIP's chunked loss never builds the matrix (Figure 2) |
| Zero-shot transfer [1] | prompt templates turn class names into a classifier; the kNN [4] and linear-probe rows tell you how much of the number is the text tower |

![Figure 1](samples/fig_dual_encoder.png)

*Figure 1. The dual encoder at this module's shapes. Left: the image tower (Module 2's ViT, 64
patch tokens at 112 px, SigLIP's attention-pool head, a bias-free projection to 256) and the
text tower (the base 4-layer LM, pooled at the end-of-text token, projected to 256) never
exchange information. Middle: both outputs are L2-normalised, so similarity is a cosine.
Right: the $B \times B$ logit matrix $`L = s\, I T^{\!\top}`$; the $B$ matched pairs sit on the
diagonal, the $B^2 - B$ other entries are negatives. CLIP takes a softmax along every row
and every column; SigLIP applies a sigmoid to every cell.*

**Recommended path.** §1 → §2 → §3 → §4, then §5. The written parts of §2 and §3 are short
derivations that the experiments in §5 then confirm against the real training curves.

---

## 1. Setup

```
nano_everything/clip/skeleton.py     ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/clip/reference.py    ← full solution; peek only after a section passes
nano_everything/clip/train.py        ← prep / train / eval / play / plots CLI (§5, Training, Try it)
modules/12_clip/experiments.sh       ← the §5 runs, back to back
modules/12_clip/make_showcase.py     ← the scored gallery in modules/12_clip/samples/
modules/12_clip/make_figures.py      ← Figures 1, 2 and 3 of this handout
modules/12_clip/make_skeleton.py     ← regenerates the skeleton from the reference
modules/12_clip/test_clip.py         ← the grader, one group per section
modules/12_clip/README.md            ← this handout (handout.pdf is the same text typeset)
modules/12_clip/samples.md           ← what the released checkpoint does, with pictures
```

Select the implementation with an environment variable:

```bash
CLIP_IMPL=skeleton  python -m pytest modules/12_clip/test_clip.py -k tower      # your code
CLIP_IMPL=reference python -m pytest modules/12_clip/test_clip.py               # sanity check the grader
```

The ViT is imported from Module 2 (`modules/02_vlm/README.md`, `vlm/reference.py`) and the
text Transformer from `modules.py`; neither is modified. Tests run on CPU in a few seconds at
toy sizes ($d_\text{vit} = 16$, $d_\text{model} = 32$, embedding width 8).

**Workflow.** Read the section, open the functions it names in `clip/skeleton.py`. Each stub
has a docstring that is the spec (arguments with shapes, return value, pitfalls the tests
catch) and a `# TODO` block listing the steps the reference takes and the grader command.
Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's
takeaway. Written parts of a problem go in a notebook or text file of your own; the answers
are in Appendix D, so check yourself only after writing.

**Notation.** $B$ pairs in a batch, $D$ the width of the shared embedding space (256 here,
768 for CLIP ViT-L/14), $N$ images and $M$ captions in an evaluation gallery, $C$ classes,
$K$ prompt templates. $I \in \mathbb{R}^{B \times D}$ holds the unit image embeddings, one per
row, and $T \in \mathbb{R}^{B \times D}$ the unit text embeddings, with row $i$ of each the same
pair; $c_{ij} = I_i \cdot T_j$ is a cosine. $s = e^{\sigma}$ is the logit scale (inverse
temperature; `logit_scale` in the code is $\sigma$), $b$ the SigLIP bias, and
$`L_{ij} = s\, c_{ij}`$ (plus $b$ for SigLIP) the logit. $\mathrm{softmax}$ without a
subscript acts along the last axis; $p_{ij}$ denotes the row-softmax probabilities of $L$ and
$q_{ij}$ the column-softmax probabilities. Ranks are 0-based (rank 0 = a hit at R@1).

**Data.** Module 2 already prepared COCO 2017 [18] as 224 px center crops with BPE-tokenised
captions under `data/vlm/coco224/`. This module downsamples those to 128 px
(`data/clip/coco128/`, 6.1 GB: 118,287 training images (5.8 GB) and 5,000 held-out val
images with 25,014 captions) and fetches CIFAR-10 [19] for the zero-shot evaluation:

```bash
python -m nano_everything.clip.train prep      # ~1 minute on a GPU plus the CIFAR-10 download (162 MB)
```

Training crops 112×112 windows at random (plus a horizontal flip); evaluation takes the
center crop. With patch 14 that is an 8×8 grid of 64 image tokens, a quarter of Module 2's
compute per image, which is what makes the §5 batch sweep affordable.

**Shapes used throughout.** The released model (`CLIPConfig` defaults):

| tower | architecture | parameters |
|---|---|---|
| image | ViT patch 14, width 384, 6 layers, 6 heads, SwiGLU 1024, 2-D RoPE (10,847,616) + MAP head (1,770,240) + projection 384 → 256 (98,304) | 12,716,160 |
| text | base `TransformerLM`, width 512, 4 layers, 16 heads, SwiGLU 1344, 10k BPE, no `lm_head` (17,576,448) + projection 512 → 256 (131,072) | 17,707,520 |
| scalars | `logit_scale`, `logit_bias` | 2 |
| **total** | | **30,423,682** |

---

## §1 Two towers, one space

**Background.** CLIP [1] has no cross-attention between image and text. Each modality gets
its own encoder $f$ (images) and $g$ (text), each encoder ends in a linear projection into a
shared $D$-dimensional space, every vector is L2-normalised, and similarity is the dot
product scaled by a learned temperature:

```math
I_i = \frac{W_I\, f(x_i)}{\lVert W_I\, f(x_i) \rVert_2}, \qquad
T_j = \frac{W_T\, g(t_j)}{\lVert W_T\, g(t_j) \rVert_2}, \qquad
L_{ij} = s\, I_i \cdot T_j .
\qquad (1)
```

That independence is the whole systems story: image embeddings can be computed once and
indexed, a text query is one forward pass, and retrieval over a million images is a
matrix–vector product.

The image tower is Module 2's `VisionTransformer` (a ViT [20] with 2-D RoPE and no class
token). CLIP's ViT pools with a `[CLS]` token; SigLIP [2] pools with the *multihead attention pooling* head
(MAP) of Zhai et al. [5], itself the pooling-by-attention block of the Set Transformer [6]:
one learned query vector $p$ cross-attends over all $N_p$ patch tokens $X \in \mathbb{R}^{N_p
\times d}$, then a residual MLP,

```math
y = \mathrm{softmax}\!\Big(\frac{(W_q p)(W_k X)^{\!\top}}{\sqrt{d_h}}\Big)(W_v X)\, W_o^{\!\top},
\qquad
\mathrm{MAP}(X) = y + \mathrm{SwiGLU}(\mathrm{RMSNorm}(y)),
\qquad (2)
```

with the heads split and merged as in any attention layer. Because the only query is the
learned probe and there is no mask or positional term, eq. 2 is a function of the *set* of
tokens: permuting them changes nothing. We use the MAP head (`pool="map"`; `"mean"` is the
ablation). The text tower is the base `TransformerLM` with its `lm_head` swapped for
`nn.Identity`, so it returns the `ln_final` hidden states $h_1, \dots, h_T$, pooled at the
**end-of-text token** exactly as CLIP does:

```math
g(t) = h_{t^\ast}, \qquad t^\ast = \min\{\, t : \text{id}_t = \texttt{EOT} \,\},
\qquad (3)
```

the *first* EOT, because captions are padded with EOT itself. Under causal attention the EOT
position is the only one that has seen the entire caption, and whatever is padded after it
cannot leak in: $h_{t^\ast}$ depends on $\text{id}_1, \dots, \text{id}_{t^\ast}$ and on nothing
else. Both projections are bias-free `Linear`s.

**Spec.** `AttentionPool(d_model, num_heads, d_ff)` with `probe (1, 1, d)`, `q_proj`,
`k_proj`, `v_proj`, `output_proj` (all `d → d`), `ln = RMSNorm(d)`, `ffn = SwiGLU(d, d_ff)`;
`forward(x (B, N, d)) -> (B, d)` is eq. 2. `eot_pool(hidden (B, T, d), ids (B, T), eot_id) ->
(B, d)` is eq. 3 and asserts every row has an EOT. `pad_captions` (given) truncates to
`max_len − 1` tokens, appends EOT and pads with EOT. `ImageTower.forward(pixels (B, 3, H, W))
-> (B, embed_dim)`: `patchify_batch`, the ViT, the pool, `proj`; not normalised.
`TextTower.forward(ids (B, T)) -> (B, embed_dim)`: the LM, `eot_pool`, `proj`;
`TextTower.load_base_lm(state_dict)` loads every base-LM tensor except `lm_head.weight` and
returns the count. `DualEncoder`: `logit_scale` is a scalar parameter initialised at
$\log(1/0.07)$ for CLIP and $\log 10$ for SigLIP; `scale()` returns
$\exp(\min(\sigma, \log 100))$; `logit_bias` is $0$ for CLIP (and unused) and $-10$ for
SigLIP; `encode_image` / `encode_text` normalise in fp32; `forward(pixels, ids)` returns both
unit embeddings.

> **Problem (tower): Two towers, one space (3 + 1 points)**
>
> (a) Implement `AttentionPool.forward`, `eot_pool`, `ImageTower.forward`,
> `TextTower.load_base_lm`, `TextTower.forward` and `DualEncoder.{scale, encode_image,
> encode_text, forward}` (3 points). **Deliverable:** code in `nano_everything/clip/skeleton.py`
> passing
> ```bash
> CLIP_IMPL=skeleton python -m pytest modules/12_clip/test_clip.py -k tower
> ```
> `test_tower_text_ignores_padding_after_eot` overwrites the padding after the EOT with
> random tokens and requires the embedding to be unchanged to 1e-5, and requires that a
> change *before* the EOT does reach it. `test_tower_attention_pool_shape_and_set_invariance`
> permutes the patch tokens and requires the same pooled vector to 1e-5.
> `test_tower_logit_scale_init_and_clamp` sets $\sigma = 10$ and expects `scale()` to be
> 100 to 1e-5. `test_tower_loads_base_lm_weights_except_head` checks the loaded count and two
> tensors bit-for-bit.
>
> (b) *Written: what the pooling head costs* (1 point). At this module's shapes
> ($d = 384$, $d_\text{ff} = 1024$, 6 heads) count the parameters of `AttentionPool`: the probe,
> four bias-free $d \times d$ projections, one RMSNorm gain, and a SwiGLU with three
> $d \times d_\text{ff}$ matrices. Express it as a fraction of the image tower (the ViT has
> 10,847,616 parameters and the projection 98,304) and compare it with one ViT block (the
> same attention and SwiGLU plus two RMSNorm gains). **Deliverable:** the count, the
> fraction, and one sentence on how the MAP head compares with a Transformer block.

**Notice.** The two towers only ever meet through a $B \times B$ matrix of dot products.
Nothing in the architecture lets the text ask the image a question, which is why a CLIP
embedding is good at "is this a dog on a surfboard" and bad at "how many dogs" or "is the
dog left of the board": those need the token-level cross-modal attention of Module 2's VLM,
which is exactly what later systems (LLaVA [14], Qwen-VL) bolt on top of a frozen CLIP/SigLIP
tower. Also notice what the EOT pooling buys: the text tower is a causal LM that already
knows English (it is the base TinyStories model), so the caption embedding starts from a
pretrained representation while the ViT starts from noise. CLIP trains both towers from
scratch; LiT [10] does the opposite of what we do and freezes a pretrained *image* tower. §5
measures what initialising the ViT from Module 2's VLM is worth.

---

## §2 The CLIP objective

**Background.** Given $B$ matched pairs, form the logits $`L = s\, I T^{\!\top} \in
\mathbb{R}^{B \times B}`$ of eq. 1. Row $i$ is a $B$-way classification "which caption belongs
to image $i$" with answer $i$; column $j$ is "which image belongs to caption $j$" with answer
$j$. The loss is the mean of the two cross-entropies (Radford et al. [1], Fig. 3):

```math
\mathcal{L}_\text{CLIP} = \frac{1}{2B} \sum_{i=1}^{B}
\Big[ -\log \frac{e^{L_{ii}}}{\sum_j e^{L_{ij}}} \;-\; \log \frac{e^{L_{ii}}}{\sum_j e^{L_{ji}}} \Big]
= \frac{1}{2B} \sum_i \big[ -\log p_{ii} - \log q_{ii} \big].
\qquad (4)
```

Each image therefore gets $B - 1$ negatives for free, and they are *in-batch*: no memory bank
(MoCo [17]), no mining, just whatever else was sampled. Two facts about eq. 4 set the scale
of every number you will see. At $s = 0$ every row is uniform, so

```math
\mathcal{L}_\text{CLIP}\big|_{s = 0} = \log B,
\qquad (5)
```

which is where every CLIP run starts (6.24 nats at $B = 512$; the first logged loss of the
released run, averaged over steps 1–50, is 6.20), and InfoNCE is a lower bound on the mutual information between the
two views that saturates at $\log B$ [3]: $I(X; Y) \ge \log B - \mathcal{L}$, so with $B$
candidates the model can never be asked to do more than $\log B$ nats of work per pair.

The temperature is learned, as a log-parameterised scalar $\sigma$ with $s = e^{\sigma}$,
initialised at $1/0.07 = 14.3$ (a value inherited from the instance-discrimination work of
Wu et al. [4]) and clamped at 100 to stop the softmax from saturating. Its gradient is the
subject of part (b): writing $`\ell_i = -\log p_{ii} = -s\, c_{ii} + \log \sum_j e^{s c_{ij}}`$,

```math
\frac{\partial \ell_i}{\partial s} = \sum_j p_{ij}\, c_{ij} - c_{ii}
= \mathbb{E}_{p_i}[c_{i\cdot}] - c_{ii},
\qquad
\frac{\partial \mathcal{L}_\text{CLIP}}{\partial \sigma} = s\, \frac{\partial \mathcal{L}_\text{CLIP}}{\partial s},
\qquad (6)
```

and the same for the column term with $q_{ij}$. The scale grows exactly when the positive's
cosine exceeds the softmax-weighted average cosine of its row and column, and the gradient
vanishes when $p_{ii} \to 1$: the temperature is a running estimate of how separable the
batch currently is, and it stops moving once the batch is solved.

**Spec.** `clip_loss(img_emb (B, D), txt_emb (B, D), logit_scale) -> scalar` is eq. 4 with
`logit_scale` the already-exponentiated $s$ (a 0-d tensor so its gradient flows). It is
symmetric in its two inputs and `F.cross_entropy` averages over the batch, so there is no
extra division.

> **Problem (clip_loss): The CLIP objective (2 + 2 points)**
>
> (a) Implement `clip_loss` (2 points). **Deliverable:** code passing
> ```bash
> CLIP_IMPL=skeleton python -m pytest modules/12_clip/test_clip.py -k clip_loss
> ```
> `test_clip_loss_is_log_batch_at_zero_scale` checks eq. 5 for $B = 2, 8, 64$ to 1e-5 relative;
> `test_clip_loss_matches_manual_symmetric_cross_entropy` checks eq. 4 against an explicit
> log-softmax and the symmetry `clip_loss(txt, img) == clip_loss(img, txt)`;
> `test_clip_loss_gradient_reaches_logit_scale_and_embeddings` requires a non-zero gradient on
> $\sigma$.
>
> (b) *Written: the gradient of the temperature* (2 points). Derive eq. 6 from eq. 4 (both
> terms), including the chain-rule factor for the log-parameterisation $s = e^{\sigma}$. Then
> use it to explain two things about the released run's temperature curve (Figure 4, right):
> why the scale is flat for the first few hundred steps when the embeddings are random
> ($c_{ij} \approx 0$ for every pair), and why it must stop rising on its own even without the
> clamp. Finally evaluate the gradient for the idealised batch $c_{ii} = 1$, $c_{ij} = 0$ for
> $i \ne j$, at the initial scale $s = 1/0.07 = 14.29$ and $B = 512$. **Deliverable:** a derivation of at most ten
> lines, two sentences, and the number.

**Notice.** The two reasons batch size matters are already visible in eqs. 5 and 6. The first
is *statistical*: a bigger batch is a harder exam, with more negatives per positive and a
higher $\log B$ ceiling; once the positives are separated from the $B - 1$ negatives the loss
stops teaching (SimCLR [15] made the same observation for self-supervised contrastive
learning, where it drove batches to 8k). The second is in the temperature: eq. 6 is driven by how confidently the
positives beat the negatives in the current batch, so the learned scale is an instrument that
reads out separability. Watch it in your runs (§5): it climbs from 14.3 and the final value
depends on how many steps the run took (36.1 at batch 512 after 7,392 steps, 21.6 at batch
2048 after 1,824 steps). One trap specific to COCO: five captions per image. If a batch
contained two captions of the same image, one of them would be a *false negative* and eq. 4
would push a correct pair apart. The trainer samples one caption per image per batch so that
every off-diagonal entry really is a mismatch. Web-scale datasets have the same problem at
lower density (near-duplicate images, boilerplate captions) and mostly ignore it.

---

## §3 The SigLIP objective

**Background.** SigLIP [2] replaces the softmax with $B^2$ independent binary
classifications. With $z_{ij} = +1$ on the diagonal and $-1$ elsewhere,

```math
\mathcal{L}_\text{SigLIP} = -\frac{1}{B} \sum_{i=1}^{B} \sum_{j=1}^{B}
\log \sigma\!\big( z_{ij}\,(s\, c_{ij} + b) \big),
\qquad \sigma(u) = \frac{1}{1 + e^{-u}} .
\qquad (7)
```

Two things change. First, there is no normaliser that couples a row's entries: the loss of
a batch is the sum of its pairwise terms, and a pair's term depends on nothing but that pair.
Removing pair $k$ from the batch deletes row $k$ and column $k$ of the sum and leaves every
other term unchanged, whereas in eq. 4 every $\log \sum_j e^{L_{ij}}$ changes. That is what
lets SigLIP be computed in *chunks* (Figure 2): with the global batch split over $D_\text{dev}$
devices holding $b = B / D_\text{dev}$ pairs each, device $d$ scores its $b$ images against one
chunk of $b$ texts at a time and passes its text chunk to its neighbour between steps,

```math
\mathcal{L}_\text{SigLIP} = -\frac{1}{B} \sum_{d=0}^{D_\text{dev}-1}\; \sum_{k=0}^{D_\text{dev}-1}\;
\sum_{i \in \text{chunk } d}\; \sum_{j \in \text{chunk } (d + k) \bmod D_\text{dev}}
\log \sigma\big( z_{ij}\,(s\, c_{ij} + b) \big),
\qquad (8)
```

so only a $b \times b$ block is ever live per device, no all-gather of the embeddings happens,
and the $B \times B$ matrix is never materialised anywhere. A full rotation of the text
chunks takes $D_\text{dev} - 1$ permutes (Figure 2). The SigLIP authors trained with batches up
to one million this way and report (§3.3) that even $D_\text{dev}$ collective permutes are
typically faster than the two all-gathers CLIP needs.

![Figure 2](samples/fig_siglip_chunked.png)

*Figure 2. SigLIP's chunked schedule for $B = 16$ pairs on $D_\text{dev} = 4$ devices ($b = 4$).
Left: which $b \times b$ block of the pairwise matrix each device computes at each step; the
diagonal blocks (step 0) hold the positives, every later block is all negatives. Right: the
same schedule as a timeline; between steps each device passes its $b$ text embeddings to its
neighbour, images never move, and at the end the $D_\text{dev}^2$ block sums are added with one
cross-device reduction. CLIP, in grey, must instead gather both towers' $B \times D$ embeddings
to every device before any row can be normalised.*

Second, the negatives now dominate numerically ($B^2 - B$ of them against $B$ positives),
so SigLIP adds a learned bias initialised at $b = -10$ and starts the temperature at
$s = 10$ ($\sigma = \log 10$). At initialisation the embeddings are random and every cosine
is near zero, so each term is a constant:

```math
\text{negative: } -\log \sigma(-(0 + b)) = \log(1 + e^{b}) \approx 4.5 \times 10^{-5},
\qquad
\text{positive: } -\log \sigma(0 + b) = \log(1 + e^{-b}) \approx 10 ,
\qquad (9)
```

so the loss at step 0 is the positives' term plus a little from the negatives, instead of
$B \log 2$ of mostly-negative noise, and the bias also decides the sign and size of the first
gradient steps (part (b)). The paper's ablation confirms the choice: with $b = -10$ and
$\sigma = \log 10$ the model trains stably, and without the bias "large initial optimisation
steps attempting to correct this bias" hurt the final quality.

**Spec.** `siglip_loss(img_emb (B, D), txt_emb (B, D), logit_scale, logit_bias) -> scalar` is
eq. 7 with `logsigmoid` (never `log(sigmoid(·))`, which underflows at $-10$), normalised by
$B$ as in the paper. `DualEncoder.loss(img_emb, txt_emb)` dispatches on `cfg.loss` to
`clip_loss` with `self.scale()` or to `siglip_loss` with `self.scale()` and `self.logit_bias`,
and must not touch the bias on the CLIP branch.

> **Problem (siglip): The SigLIP objective (2 + 2 points)**
>
> (a) Implement `siglip_loss` and `DualEncoder.loss` (2 points). **Deliverable:** code passing
> ```bash
> CLIP_IMPL=skeleton python -m pytest modules/12_clip/test_clip.py -k siglip
> ```
> `test_siglip_pair_terms_do_not_depend_on_the_rest_of_the_batch` drops one pair from a
> batch and checks that SigLIP's remaining terms are untouched while CLIP's row-0 term
> moves. `test_siglip_bias_init_balances_the_negatives` checks that at $B = 64$ the loss with
> $b = -10$ is within 1 nat of the positives' term alone and that the loss without the bias
> is more than 5× larger. `test_siglip_dual_encoder_dispatch_and_gradients` requires
> `logit_bias.grad` to be `None` after a CLIP backward.
>
> (b) *Written: the bias at initialisation* (2 points). Take $B = 512$, $D = 256$, $s = 10$,
> and random unit embeddings so that every cosine is 0 (in 256 dimensions a random cosine
> has standard deviation $1 / 16$; take it as exactly 0). (i) Compute $\mathcal{L}_\text{SigLIP}$
> from eq. 7 with $b = -10$ and with $b = 0$. (ii) Differentiate one term of eq. 7 with
> respect to $b$ and compute $\partial \mathcal{L}_\text{SigLIP} / \partial b$ at the same point
> for both values of $b$, giving its sign and size. (iii) Say in one sentence why removing a
> pair from the batch leaves the other terms of eq. 7 unchanged but changes every term of
> eq. 4. **Deliverable:** four numbers to two significant figures, a derivation of at most
> ten lines, and the sentence.

**Notice.** "Decoupled from batch size" means two different things, and only one is true.
*Computationally*, yes: SigLIP's loss is a sum over pairs, so it can be computed over any
partition of the batch (eq. 8) and never needs the full similarity matrix in one place.
*Statistically*, no: the number of negatives each positive is compared against is still
$B - 1$, and SigLIP's own paper finds that quality saturates around 32k pairs per batch for
both losses, the same regime CLIP needs. What SigLIP changes at *small* batch is the
gradient: with a softmax, a hard negative steals probability mass from the positive; with a
sigmoid, each negative is a separate loss term whose gradient $\sigma(s c_{ij} + b)$
saturates once it is confidently negative, so a handful of hard negatives cannot swamp the
positive. The paper reports (Fig. 2) that the sigmoid loss "outperforms the softmax loss
significantly with small batch sizes, and performs similarly at larger batch sizes", and
our §5 runs test that claim at 128, 512 and 2048 pairs.

---

## §4 Evaluation: retrieval, zero-shot, and the baselines that give it context

**Background.** Three measurements, each with a known chance level.

*Retrieval* on the $N = 5{,}000$ held-out COCO val images and their $M = 25{,}014$ captions.
Let $a(j)$ be the index of caption $j$'s image. Text→image: for each caption, rank all
$N$ images by cosine and report whether its own image is in the top $K$. Image→text: for
each image, rank all $M$ captions and report the rank of its *best* caption, the standard
COCO protocol [18] (a hit if any of the image's five captions is in the top $K$):

```math
r^{\,t2i}_j = \big|\{\, i : I_i \cdot T_j > I_{a(j)} \cdot T_j \,\}\big|,
\qquad
r^{\,i2t}_i = \min_{j : a(j) = i}\; \big|\{\, j' : I_i \cdot T_{j'} > I_i \cdot T_j \,\}\big|,
\qquad
\text{R@}K = \Pr[\, r < K \,].
\qquad (10)
```

![Figure 3](samples/fig_retrieval_protocol.png)

*Figure 3. The two directions of eq. 10. Left: one caption against every image; the rank is
the number of images scoring strictly higher than its own (here 3, a miss at R@1 and a hit at
R@5). Right: one image against every caption; its five captions are marked and only the best
one counts (here rank 0). Ties are not counted against the caption (strict inequality).*

*Zero-shot classification*, CLIP's signature result: embed each class name through a set of
$K$ prompt templates ("a photo of a {}.", "a blurry photo of a {}.", …), average the template
embeddings (CLIP's prompt ensembling), re-normalise, and classify an image by its nearest
class embedding:

```math
w_c = \frac{\bar w_c}{\lVert \bar w_c \rVert_2}, \quad
\bar w_c = \frac{1}{K} \sum_{k=1}^{K} T\big(\text{template}_k(\text{name}_c)\big),
\qquad
\Pr[\,c \mid x\,] = \mathrm{softmax}_c\big( s\, I(x) \cdot w_c \big).
\qquad (11)
```

No labels are used. We evaluate on CIFAR-10 [19] (10 classes, 10,000 test images at 32 px,
upsampled to 112; chance 10%), which is deliberately out of distribution for a COCO-trained
model: deer and frogs are not COCO objects.

*Baselines that use the labels*: a weighted kNN classifier (the cosine vote of Wu et al. [4],
who used $k = 200$ on ImageNet; $k = 20$ here on CIFAR-10; the standard probe of
self-supervised representations) and a linear probe fitted on the
50,000 CIFAR-10 training images' frozen embeddings. The kNN vote for class $c$ is

```math
v_c(x) = \sum_{n \in \mathrm{top}_k(x)} \mathbf{1}[\,y_n = c\,]\; e^{\, I(x) \cdot I(x_n) / \tau}, \qquad \tau = 0.07,
\qquad (12)
```

and the probe is multinomial logistic regression on $I(x)$. These tell you how much of the
zero-shot number is the *image* tower (kNN and probe use it alone) and how much is the *text*
tower's ability to turn "a photo of a frog" into the right direction.

**Spec.** `retrieval_ranks(img_emb (N, D), txt_emb (M, D), txt_to_img (M,), chunk=4096) ->
(t2i (M,), i2t (N,))` returns the 0-based ranks of eq. 10, computed in chunks of captions so
the live tensors are `(chunk, N)` and `(chunk, M)` and the `M × N` matrix is never
materialised; `recall_at_k` and `retrieval_metrics` (given) turn ranks into R@K and median
rank. `zero_shot_weights(encode_text, tokenize, classnames, templates) -> (C, D)` is eq. 11's
$w_c$; `zero_shot_predict(img_emb, class_weights, logit_scale) -> (B, C)` its softmax.
`knn_predict(train_emb, train_labels, test_emb, k, num_classes, temperature=0.07) -> (B,)` is
eq. 12; `fit_linear_probe(train_emb, train_labels, num_classes, steps=500) -> nn.Linear` fits
the probe with full-batch AdamW.

> **Problem (eval): Retrieval, zero-shot, and the baselines (3 + 1 points)**
>
> (a) Implement `retrieval_ranks`, `zero_shot_weights`, `zero_shot_predict`, `knn_predict`
> and `fit_linear_probe` (3 points). **Deliverable:** code passing
> ```bash
> CLIP_IMPL=skeleton python -m pytest modules/12_clip/test_clip.py -k "retrieval or zero_shot or knn"
> ```
> `test_retrieval_perfect_and_hand_built_ranks` and
> `test_retrieval_i2t_uses_the_best_caption_of_each_image` check eq. 10 on hand-built 4 × 8 and
> 3 × 5 cases, including ties and an image whose bad caption must be ignored (exact integer
> ranks). `test_zero_shot_weights_are_template_averaged_and_normalised` records the strings
> passed to `tokenize` and checks the mean-then-normalise order to 1e-6.
> `test_knn_and_linear_probe_on_separable_clusters` requires both probes above 95% on three
> separable clusters and the kNN at chance when the labels are shuffled.
>
> (b) *Written: chance levels and the best-of-five protocol* (1 point). With $N = 5{,}000$
> images and $M = 25{,}014$ captions (five per image; 12 images have six and one has seven), compute the
> chance R@1 and R@10 of a random ranking in both directions of eq. 10. Then compute the
> binomial standard error of a measured R@1 of 0.082 over $M$ captions and of 0.101 over $N$
> images. **Deliverable:** a table with one row per direction (chance R@1, chance R@10,
> standard error of R@1) and one sentence on why the trained model's image→text R@1 can
> exceed its text→image R@1 when the chance levels are the same.

**Notice.** Always report the random-initialisation row. A random ViT with mean pooling is
already a non-trivial feature extractor (random convolutions preserve colour and texture
statistics), so a kNN on random features scores well above chance on CIFAR-10, and a
contrastively trained model that only matched it would have learned nothing. The
zero-shot column is the one that cannot be faked by the image tower alone: with random
weights it sits at chance because the text tower has no idea which direction "frog"
points. Reading the three columns together is how to tell "learned a visual
representation" from "learned to align two modalities". And read retrieval numbers only at
a fixed gallery size: the same model scores 0.082 text→image R@1 against 5,000 images and
0.203 against the 1,000-image gallery the trainer prints during training.

---

## §5 Experiments

All runs share the recipe: COCO 2017 train (118,287 images, one random caption per image
per visit), 112 px random crops with a horizontal flip, bf16 autocast, AdamW
(β = 0.9/0.98, ε = 1e-6, weight decay 0.1 on matrices), lr 5e-4 for the image tower and
projections and 2.5e-4 for the pretrained text tower, 5% linear warmup then cosine to 5%,
gradient clipping at 1.0, **32 epochs ≈ 3.79M pairs for every run**. Only the batch size,
the objective and the initialisation change. The batch sweep is therefore at *equal pairs
seen*. The trainer drops the last partial batch of each epoch, so the number of optimiser
steps is

```math
\text{steps} = E \cdot \Big\lfloor \frac{N_\text{train}}{B} \Big\rfloor = 32 \cdot \Big\lfloor \frac{118{,}287}{B} \Big\rfloor:
\qquad 29{,}568 \text{ at } B = 128, \quad 7{,}392 \text{ at } 512, \quad 1{,}824 \text{ at } 2048 ,
\qquad (13)
```

i.e. 3,784,704 pairs at batch 128 and 512 and 3,735,552 (1.3% fewer) at batch 2048.
Evaluation is on all 5,000 val images and 25,014 captions.

```bash
bash modules/12_clip/experiments.sh          # 7 runs, about 1.5 GPU-hours on one H200 → data/clip/runs/<name>/
python -m nano_everything.clip.train plots   # → modules/12_clip/samples/{curves_clip_vs_siglip,batch_sweep}.png
```

> **Problem (experiments): CLIP vs SigLIP, the batch sweep, and a 32k batch on paper (4 + 2 points)**
>
> (a) Run `modules/12_clip/experiments.sh` (or any subset by hand) and the random-init eval
> (`python -m nano_everything.clip.train eval --random-init`) (4 points). **Deliverable:** the
> two figures and a table with every row below, plus one paragraph each on: (i) CLIP vs
> SigLIP at the same batch, (ii) retrieval vs batch size at equal pairs seen and what that
> says about the two reasons batch size matters (§2, §3 Notices), (iii) zero-shot vs kNN vs
> linear probe on CIFAR-10, (iv) ViT from scratch vs initialised from Module 2's VLM.
>
> (b) *Written: the contrastive batch at CLIP ViT-L/14 scale* (2 points). CLIP trained
> ViT-L/14 with a global batch of $B = 32{,}768$ pairs on 256 GPUs ($b = 128$ pairs per GPU),
> an embedding width $D = 768$, 32 epochs, mixed precision (take 2 bytes per activation
> and 4 bytes for a fp32 logit); the image tower has about 304M parameters and sees
> $257$ tokens per 224 px image. Compute, to two significant figures: (i) the number of
> entries in the global logit matrix, its size in bytes at fp32, the size of the
> $b \times B$ slice a GPU holds when it computes only its own rows (as CLIP did), and the
> size of the $b \times b$ block SigLIP's chunked loss holds; (ii) the multiply-accumulates of
> the similarity matrix $`I T^{\!\top}`$ and their ratio to the image tower's forward FLOPs for
> the batch, using $2 \cdot \text{params} \cdot \text{tokens}$ FLOPs per image; (iii) the
> bytes each GPU receives per step to all-gather both towers' embeddings from the other 255
> GPUs, against the bytes it receives over the 255 collective permutes of SigLIP's text
> chunks (Figure 2). **Deliverable:** a table with one row per quantity and one sentence
> on which resource the $B \times B$ matrix actually strains.

**Results from the reference runs** (5,000 val images / 25,014 captions; CIFAR-10 test,
10,000 images; chance: t2i R@1 0.0002, CIFAR 0.10):

| run | batch | steps | text→image R@1 / R@5 / R@10 | image→text R@1 / R@5 / R@10 | CIFAR-10 zero-shot | kNN | linear probe |
|---|---|---|---|---|---|---|---|
| random init (step 0) | – | 0 | 0.000 / 0.001 / 0.002 | 0.000 / 0.001 / 0.001 | 0.113 | 0.341 | 0.365 |
| CLIP, batch 128 | 128 | 29,568 | 0.077 / 0.228 / 0.329 | **0.103** / 0.280 / **0.390** | 0.306 | **0.656** | **0.644** |
| **CLIP, batch 512 (released)** | 512 | 7,392 | 0.082 / 0.230 / 0.331 | 0.101 / 0.276 / 0.385 | 0.276 | 0.647 | 0.643 |
| CLIP, batch 2048 | 2048 | 1,824 | 0.071 / 0.209 / 0.304 | 0.095 / 0.249 / 0.351 | 0.273 | 0.635 | 0.635 |
| SigLIP, batch 128 | 128 | 29,568 | 0.076 / 0.227 / 0.330 | 0.098 / 0.267 / 0.383 | 0.262 | 0.645 | 0.629 |
| SigLIP, batch 512 | 512 | 7,392 | **0.083** / **0.236** / **0.339** | 0.102 / **0.281** / 0.387 | 0.250 | 0.640 | 0.630 |
| SigLIP, batch 2048 | 2048 | 1,824 | 0.070 / 0.209 / 0.304 | 0.091 / 0.246 / 0.348 | 0.230 | 0.610 | 0.614 |
| CLIP, batch 512, ViT from Module 2's VLM | 512 | 7,392 | 0.076 / 0.225 / 0.326 | 0.100 / 0.268 / 0.366 | **0.316** | 0.646 | 0.630 |

Evaluation noise alone (25,014 binomial trials at p ≈ 0.08) is ±0.002 on text→image R@1 and
±0.004 on image→text R@1 (5,000 trials at p ≈ 0.10); the training-seed noise is unknown (one
seed per cell), so treat differences under about 0.005 as ties. The held-out R@1 printed
during training is on a 1,000-image gallery and is about 2.5× higher (0.203 text→image for
the released run): recall depends on the gallery size, which is why retrieval numbers are
only comparable at the same gallery.

The learned scalars at the end of each run, from the training logs. The trainer logs every
50 steps and each logged loss is the mean over the 50 steps since the previous log, so the
first logged value is the average loss of steps 1–50, not the step-0 value:

| run | first logged loss (mean of steps 1–50) | $\log B$ | final loss | final scale $s$ | final bias $b$ |
|---|---|---|---|---|---|
| CLIP 128 / 512 / 2048 | 4.87 / 6.20 / 7.43 | 4.85 / 6.24 / 7.62 | 0.49 / 1.01 / 2.87 | 32.7 / 36.1 / 21.6 | – |
| SigLIP 128 / 512 / 2048 | 7.62 / 7.77 / 8.67 | – | 1.27 / 2.07 / 4.20 | 21.6 / 23.0 / 14.8 | −10.51 / −10.40 / −10.20 |
| CLIP 512, ViT from Module 2 | 6.21 | 6.24 | 0.92 | 37.5 | – |

![Figure 4](samples/curves_clip_vs_siglip.png)

*Figure 4. The released CLIP run and the SigLIP run at batch 512 against pairs seen. Left:
training loss, each objective on its own scale (CLIP starts at $\log 512 = 6.2$, SigLIP near
the positives' term of eq. 9). Right: the learned logit scale $s$; CLIP's is flat while the
embeddings are random, climbs once positives separate (eq. 6), and flattens as the learning
rate decays, ending at 36.1; SigLIP's climbs from 10 to 23.0.*

![Figure 5](samples/batch_sweep.png)

*Figure 5. Text→image R@1 on the 5,000-image COCO val gallery against the contrastive batch
size at equal pairs seen (32 epochs, eq. 13), for both objectives. Batch 512 is best, 128 is
within noise, 2048 is worst for both.*

- (i) *CLIP and SigLIP tie at every batch size*: 0.082 vs 0.083 text→image R@1 at 512,
  0.077 vs 0.076 at 128, 0.071 vs 0.070 at 2048, and the same within 0.005 for
  image→text. The SigLIP paper's small-batch advantage for the sigmoid does not appear on
  118k pairs: at this data scale the two objectives find the same embedding space. They do
  differ in two visible ways. The learned temperature ends at 36 for CLIP and 23 for SigLIP
  (with the bias at −10.4): the sigmoid's margin is set by $`s\, c + b`$, so it needs a smaller
  scale for the same separation. And SigLIP's zero-shot CIFAR-10 is consistently lower
  (0.262 / 0.250 / 0.230 vs 0.306 / 0.276 / 0.273): the pairwise loss has no normaliser
  forcing probability mass to be distributed over the alternatives, and zero-shot
  classification (eq. 11) is exactly a softmax over alternatives. One seed per cell, so read
  the zero-shot gap as a lead, not a result.
- (ii) *At equal pairs seen, bigger batches do not win*: 512 is best, 128 is within noise of
  it, and 2048 is worst on every retrieval metric for both objectives (0.071 vs 0.082). The
  §2 and §3 Notices gave two reasons batch size matters, and this experiment isolates them.
  The *statistical* one (more negatives, higher $\log B$ ceiling) is real but not binding
  here: the batch-512 run ends at a training loss of 1.0 against a ceiling of $\log 512 =
  6.2$, so the exam is far from saturated. What binds is *optimisation*: at a fixed budget
  of 3.79M pairs, batch 2048 takes 1,824 optimiser steps against 7,392 and 29,568 (eq. 13),
  and the 4× fewer updates cost more than the 4× more negatives buy; its temperature also
  only reaches 21.6, the signature of a run that stopped while still separating. CLIP and
  SigLIP run 32k batches on $10^8$–$10^{10}$ pairs where steps are not scarce; there the
  ceiling argument wins. The honest statement of the batch-size story is therefore "large
  batches pay once you have the data to take enough steps with them", and a sweep that holds
  *steps* fixed (which many papers' batch-size figures implicitly do, since it also holds
  compute fixed per step but gives large batches more data) would show the opposite trend.
- (iii) *Zero-shot works and the baselines say how much*: 0.276 on CIFAR-10 against chance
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
- (iv) *Initialising the ViT from Module 2's captioning VLM does not help retrieval*: 0.076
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

**Notice.** Read the sweep together with part (b) of the problem. On paper a 32k batch is
cheap in FLOPs (the similarity matrix is a few hundredths of a percent of the towers) and
expensive only in memory and communication, which is exactly the resource SigLIP's chunked
loss attacks; on this hardware and this data the limiting resource is a third thing, the
number of optimiser steps the pair budget buys. The three constraints trade against each
other differently at every scale, and the published "batch size matters" curves are drawn in
a regime (billions of pairs, hundreds of accelerators) where only the first two bind.

---

## Training

The released checkpoint is the CLIP run at batch 512 (`data/clip/ckpt/final.pt`,
model-only state dict plus its config; `eval.json` beside it holds the table row):

```bash
python -m nano_everything.clip.train prep                                   # once
python -m nano_everything.clip.train train --out clip_b512 --loss clip --batch 512 --epochs 32   # ~11 min alone on one H200, 18 min sharing it
python -m nano_everything.clip.train eval  --ckpt data/clip/runs/clip_b512/final.pt
```

What the log looked like for that run: the CLIP loss starts at $\log B$ (6.20 averaged over
steps 1–50 for batch 512, against $\log 512 = 6.24$), is 4.10 after three epochs (step 700),
3.38 at step 1,400, 2.09 at step 3,700 and 1.01 at the end; the logit scale is flat at 14.3
for about 400 steps, then rises and is still rising when the learning rate decays (17.6 at
step 1,400, 26.6 at 3,700, 36.1 at the end); the held-out R@1 on 1,000 images (the trainer
now prints it ten times per run; this run's log has only the final one) ends at 0.203
text→image / 0.266 image→text. SigLIP's first logged loss is
7.8 (the mean of steps 1–50: the positives' term of eq. 9 starts at about 10 at step 0 and is
already falling), it ends at 2.07, and its scale ends lower than CLIP's (23 vs 36) with the
bias at −10.4. Both curves are in Figure 4; neither run has
plateaued, so more epochs would help both. The sweep's seven runs took about 1.5 GPU-hours in
total with the two lanes of `experiments.sh` sharing one H200 (the batch-512 runs took 18–20
min each while sharing; the one run that had the GPU to itself, the ViT-init run, took 11.4
min). `--init-vit
data/vlm/ckpt/final.pt` starts the image tower from Module 2 instead of from noise (the last
table row). Pick a GPU with `CUDA_VISIBLE_DEVICES`.

---

## Try it

`play` defaults to `data/clip/ckpt/final.pt` (which is where `bash
scripts/download_checkpoints.sh clip` puts it), runs on CPU, and embeds a gallery of 1,000
held-out COCO val images and their 5,003 captions on first use (about 30 seconds on 8 CPU
threads, then cached under `data/clip/play/`). Every command prints its ranking and writes a
bannered PNG (amber = what went in, green = what came out) next to the cache.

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
36, a 0.05 cosine gap becomes a softmax gap of $e^{1.8}$, so zero-shot probabilities from
a CLIP model are sharp whether or not they are right.

![text query: top-5 held-out images](samples/text_a_dog_on_a_surfboard.png)

*Figure 6. The first text query of the transcript above: the top-5 held-out images for "a dog
on a surfboard" (amber = the query, green = the retrieved images). No gallery image matches;
the model returns water scenes.*

![text query with a match in the gallery](samples/text_two_chefs.png)

*Figure 7. A text query with a match in the gallery: "two chefs cooking in a restaurant
kitchen" puts its image first with a 0.06 cosine margin.*

![image query: nearest held-out captions](samples/image_000000000139.png)

*Figure 8. An image query: the five nearest held-out captions to a living-room photo; one of
the image's own captions ranks third of 5,003.*

![zero-shot over five labels](samples/zeroshot_000000000285.png)

*Figure 9. Zero-shot classification over five class names with eight prompt templates (eq.
11); at scale 36 the softmax is sharp whether or not it is right.*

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

*Figure 10. The showcase gallery: eight held-out captions (amber) and the top-3 of 5,000 val
images by cosine (green), with the caption's own image outlined. Selected by the objective
filter above, not by hand.*

---

## Appendix A: how this maps to the real system

Named systems: CLIP (Radford et al. 2021 [1]), SigLIP (Zhai et al. 2023 [2]) and SigLIP 2
(Tschannen et al. 2025 [9]), OpenCLIP (Ilharco et al. 2021 [8]; Cherti et al. 2023 [7],
"Reproducible scaling laws"), and the Big Vision codebase SigLIP is trained in. Verdicts:
SAME = the mechanism matches up to scale; SIMPLIFIED = same mechanism, a real-system detail
dropped (what the real one is); OMITTED = the real system has a component with no
counterpart here (why).

| Component | This module (`clip/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Data | COCO 2017: 118k images × 5 human captions, one caption per image per batch; 5k val for retrieval | CLIP: 400M web pairs (WIT); OpenCLIP: LAION-400M/2B, DataComp-1B; SigLIP: WebLI (10B); alt-text, not human captions | SIMPLIFIED (118k curated pairs vs $10^8$–$10^{10}$ noisy ones; the loss and the retrieval protocol are the standard ones) |
| Image preprocessing | 224 → 128 px, random 112 px crop + flip at train, center crop at eval, CLIP's mean/std | CLIP: random square crop only, 224 px (336 for L/14@336); SigLIP: resize to 224 px with no crop ("only resize augmentation"; released checkpoints also at 256/384/512 px); no flip in either | SIMPLIFIED (resolution; we add a crop and a flip because 118k images are revisited 32 times) |
| Image tower | Module 2's `VisionTransformer`: patch 14, width 384, 6 layers, 2-D RoPE, no class token, 12.7M params incl. the MAP head | CLIP: ViT-B/32 … ViT-L/14 (24 layers, width 1024, 16 heads) with a `[CLS]` token and learned absolute positions; SigLIP: ViT-B/16 … So400m with learned positions and a MAP head; OpenCLIP: up to ViT-G/14 | SAME (a ViT with pooling and projection); SIMPLIFIED (size; RoPE instead of learned positions; CLIP's `[CLS]` replaced by SigLIP's MAP head) |
| Image pooling | `AttentionPool`: one learned probe, MHA over patches, residual RMSNorm → SwiGLU (eq. 2) | SigLIP / Big Vision `MAPHead`: identical structure with LayerNorm → GELU MLP; CLIP: `[CLS]` token then LayerNorm | SAME (SigLIP); the `"mean"` option is the ablation |
| Text tower | The base `TransformerLM` (4 layers, width 512, 16 heads, 17.7M params) initialised from the TinyStories LM, 10k BPE, causal mask, pooled at EOT, context 48 | CLIP: 12-layer width-512 causal Transformer (63M; width 768 for ViT-L/14), 49,408 BPE, context 76, **from scratch**, pooled at the `[EOS]` token; SigLIP: from-scratch Transformer pooled at the last token; OpenCLIP: same as CLIP | SAME (causal Transformer with EOT pooling and projection); SIMPLIFIED (pretrained init on a children's-story LM instead of from scratch on alt-text; size) |
| Projection + normalisation | Bias-free `Linear` to 256-d on each side, `F.normalize` (eq. 1) | CLIP: `visual.proj` / `text_projection` (no bias) to 512–768-d, L2-normalised; SigLIP: head `Dense` to 768–1152-d | SAME |
| Temperature | `logit_scale` init $\log(1/0.07)$, clamped at $\log 100$, learned | CLIP §2.5: identical init (from Wu et al. [4]) and clamp, "necessary to prevent training instability"; OpenCLIP: identical (`logit_scale` parameter, clamped to $\ln 100$ after every optimiser step by `task.clamp_logit_scale()` in `train_one_epoch`) | SAME |
| Objective (CLIP) | `clip_loss`: symmetric cross-entropy over the in-batch $B \times B$ logits (eq. 4) | CLIP Fig. 3 / OpenCLIP `ClipLoss`: identical formula; computed over the *global* batch of 32,768 after all-gathering embeddings across GPUs, each GPU computing only its own rows | SAME (formula); OMITTED (all-gather: one GPU here) |
| Objective (SigLIP) | `siglip_loss`: pairwise $-\log \sigma(z (s c + b))$ summed over $B^2$ and divided by $B$ (eq. 7); $\sigma = \log 10$, $b = -10$ learned | SigLIP §3.2 and its Algorithm 1 pseudocode (`logits = zimg @ ztxt.T * t + b`, `-sum(log_sigmoid(labels * logits)) / n`), identical init; the paper's displayed equation writes the bias with the opposite sign to the pseudocode, and we follow the pseudocode; the paper's §3.3 computes it in chunks by permuting text embeddings between devices (eq. 8), which OpenCLIP's `SigLipLoss` implements with `neighbour_exchange`; the public Big Vision trainer computes the dense $B \times B$ loss and leaves the chunked version as a TODO | SAME (formula and init); OMITTED (the chunked multi-device exchange) |
| Batch size | 128 / 512 / 2048 pairs on one GPU (§5) | CLIP: 32,768; OpenCLIP: 86k–90k global batches on close to a thousand GPUs for the scaling-law runs [7]; SigLIP: 32k (quality saturates there), up to 1M tested | SIMPLIFIED (scale; the sweep shows the trend) |
| Recipe | AdamW β₂ = 0.98, ε = 1e-6, wd 0.1, cosine with 5% warmup, 32 epochs, bf16, grad clip 1.0 | CLIP: Adam with decoupled wd 0.2, β₂ = 0.98, ε = 1e-6 (ViT), cosine, 2,000 warmup steps, 32 epochs, mixed precision, lr 4e-4 (L/14); SigLIP: similar with β₂ = 0.95 | SAME (32 epochs, same optimiser family) |
| Inference | `play`: embed the gallery once, text query = one forward pass + matrix–vector product | Same; production adds an ANN index (FAISS) over billions of embeddings | SAME |
| Evaluation | COCO 5k retrieval R@1/5/10 both directions (eq. 10); CIFAR-10 zero-shot with 8 prompt templates (eq. 11); kNN (eq. 12) and linear probe; random-init row | CLIP: COCO/Flickr retrieval, 27-dataset zero-shot suite with 80 ImageNet templates, linear probes; SigLIP: ImageNet zero-shot, COCO retrieval | SAME (protocol); SIMPLIFIED (one small zero-shot set) |
| Data curation | none (COCO is already clean) | LAION [12]: CLIP-score filtering; DataComp [13]: filtering is the benchmark; CLIP: 500k query-balanced construction | OMITTED (requires a trained CLIP to bootstrap) |
| Patch dropout | none | FLIP [11] / OpenCLIP `--force-patch-dropout`: drop 50–75% of patches during training, 2–4× less image-encoder compute (2–3× wall-clock) | OMITTED (64 tokens per image is already cheap) |
| SigLIP 2 additions | none | captioning decoder loss (LocCa), self-distillation and masked prediction (SILC/TIPS), NaFlex variable aspect/resolution, multilingual data [9] | OMITTED (each is its own module; the base SigLIP objective is unchanged in SigLIP 2) |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 towers | OpenAI `CLIP/clip/model.py` (`VisionTransformer`, `encode_text` with `argmax` EOT pooling, `logit_scale`); Big Vision `models/vit.py` (`MAPHead`, LayerNorm → GELU MLP) and `models/proj/image_text/text_transformer.py` (`pool_type = "last"`); Hugging Face `SiglipMultiheadAttentionPoolingHead` |
| §2 CLIP loss | OpenCLIP `src/open_clip/loss.py` (`ClipLoss`, `gather_features`); CLIP paper §2.5 and Fig. 3 |
| §3 SigLIP loss | Big Vision `trainers/proj/image_text/siglip.py` (the dense loss of eq. 7; its chunked version is a TODO there); OpenCLIP `SigLipLoss` (`neighbour_exchange`: the chunked schedule of eq. 8); SigLIP paper §3.2–3.3, Algorithm 1 and Fig. 1 |
| §4 evaluation | OpenCLIP `zero_shot.py` and `zero_shot_metadata.py` (the ImageNet templates); CLIP paper §3.1.4 (prompt ensembling) |
| §5 batch | CLIP §2.5; SigLIP §4.1–4.2 and Fig. 2 (batch-size sweeps up to 1M); OpenCLIP's reproducible scaling laws [7] |

## Appendix B: extensions and what is left out

Left out on purpose: the MoCo-style queue / memory bank [17] and the gradient-cache two-pass
trick [16] (both single-GPU workarounds for small batches that production systems replaced
with multi-GPU all-gather), SigLIP 2's extra losses, and data curation.

- **All-gather contrastive loss on two GPUs** (about 60 lines): gather both towers'
  embeddings with `all_gather` (with gradient, as OpenCLIP's `--gather-with-grad`),
  compute the loss over the global batch, and check it equals the single-GPU loss at the
  same global batch. Turns the OMITTED all-gather row into SAME.
- **Chunked SigLIP**: implement the paper's text-chunk swapping (§3.3; eq. 8, Figure 2; the
  `neighbour_exchange` of OpenCLIP's `SigLipLoss`) on two GPUs so the full $B \times B$ matrix
  never exists, and verify against §3 to 1e-5.
- **Gradient cache** [16]: the single-GPU way to a 32k batch, two passes over the towers with
  the cached embedding gradients in between; compare the wall-clock against the all-gather.
- **Patch dropout** (FLIP [11]): drop a random 50% of patch tokens during training and
  measure the throughput–quality trade at equal wall-clock.
- **Locked-image tuning** (LiT [10]): freeze a Module 2 ViT and train only the text tower;
  compare to §5 (iv).
- **Use the tower downstream**: swap this module's image tower into Module 2's VLM as a
  frozen encoder (the LLaVA recipe [14]) and compare captioning BLEU against Module 2's
  from-scratch ViT; or feed its text embeddings to the DiT of Module 4
  (`modules/04_imggen/README.md`) as the conditioning (the Stable Diffusion recipe).

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 tower | 3 | 1 (b) | 4 |
| §2 clip_loss | 2 | 2 (b) | 4 |
| §3 siglip | 2 | 2 (b) | 4 |
| §4 eval | 3 | 1 (b) | 4 |
| §5 experiments | 4 | 2 (b) | 6 |
| **Total** | **14** | **8** | **22** |

Code points are earned by the `-k` groups passing with `CLIP_IMPL=skeleton`; written points
by matching Appendix D within rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (tower) part (b): what the pooling head costs</summary>

Probe $384$; four projections $4 \cdot 384^2 = 589{,}824$; RMSNorm gain $384$; SwiGLU
$3 \cdot 384 \cdot 1024 = 1{,}179{,}648$. Total $384 + 589{,}824 + 384 + 1{,}179{,}648 =
1{,}770{,}240$ parameters, which is what `sum(p.numel() for p in pool.parameters())` reports.
The image tower is $10{,}847{,}616 + 1{,}770{,}240 + 98{,}304 = 12{,}716{,}160$, so the head is
$`1{,}770{,}240 / 12{,}716{,}160 = 13.9\%`$ of it. A ViT block has the same attention
($589{,}824$) and SwiGLU ($1{,}179{,}648$) plus two RMSNorm gains ($768$): $1{,}770{,}240$ as
well. The MAP head costs exactly one more Transformer block whose attention has a single
query, and six blocks plus the head account for $7 \cdot 1{,}770{,}240 = 12{,}391{,}680$ of the
image tower's $12{,}716{,}160$; the remaining $324{,}480$ are the patch embedding ($3 \cdot 14
\cdot 14 \cdot 384 = 225{,}792$), the ViT's final norm ($384$) and the projection ($98{,}304$).
Mean pooling costs nothing.

</details>

<details><summary>Problem (clip_loss) part (b): the gradient of the temperature</summary>

Row term: $\ell_i = -L_{ii} + \log \sum_j e^{L_{ij}}$ with $`L_{ij} = s\, c_{ij}`$, so

```math
\frac{\partial \ell_i}{\partial s} = -c_{ii} + \frac{\sum_j c_{ij} e^{s c_{ij}}}{\sum_j e^{s c_{ij}}}
= \sum_j p_{ij} c_{ij} - c_{ii} = \mathbb{E}_{p_i}[c_{i\cdot}] - c_{ii}.
```

The column term is identical with $q_{ij} = \mathrm{softmax}_i(L_{ij})$ in place of $p$:
$\partial \ell'_i / \partial s = \sum_j q_{ji} c_{ji} - c_{ii}$. Averaging,
$\partial \mathcal{L} / \partial s = \frac{1}{2B} \sum_i \big[ \mathbb{E}_{p_i}[c] + \mathbb{E}_{q_i}[c] - 2 c_{ii} \big]$,
and since the parameter is $\sigma = \log s$, $`\partial \mathcal{L} / \partial \sigma =
(\partial \mathcal{L} / \partial s)(\partial s / \partial \sigma) = s\, \partial \mathcal{L} / \partial s`$.

*Flat start.* With random embeddings every $c_{ij}$ is within about $\pm 1/\sqrt{D}$ of zero,
positives included, so $\mathbb{E}_p[c] - c_{ii}$ is a difference of two numbers near zero with
no systematic sign: the gradient on $\sigma$ is tiny and the scale sits at 14.3 until the
towers have learned to put positives above the batch average, which is the flat stretch over
the first few hundred thousand pairs in Figure 4. *Self-limiting.* As the batch gets solved
$p_{ii} \to 1$, so $\mathbb{E}_p[c] \to c_{ii}$ and the gradient goes to zero on its own; the
scale only grows while the softmax is still uncertain about pairs whose positive cosine beats
the average. The clamp at 100 is a safety stop for the instability that a near-one-hot
softmax causes in half precision, not the mechanism that ends the climb.

*Idealised batch.* $c_{ii} = 1$, $c_{ij} = 0$: $p_{ii} = e^{s} / (e^{s} + B - 1)$ and
$\mathbb{E}_p[c] = p_{ii}$, so $\partial \ell_i / \partial s = p_{ii} - 1 = -(B - 1) / (e^{s} + B - 1)$.
At $s = 1/0.07 = 14.29$, $B = 512$: $e^{14.29} = 1.60 \times 10^{6}$, so $\partial \ell_i / \partial s
= -511 / (1.60 \times 10^{6} + 511) = -3.2 \times 10^{-4}$ for every row and column, hence
$\partial \mathcal{L} / \partial s = -3.2 \times 10^{-4}$ and $\partial \mathcal{L} / \partial \sigma
= 14.29 \cdot (-3.2 \times 10^{-4}) = -4.6 \times 10^{-3}$: negative (the scale rises) and
already small, because a perfectly separated batch at $s = 14.29$ is almost solved. (With
the rounded $s = 14.3$ the same arithmetic gives $-3.1 \times 10^{-4}$ and $-4.5 \times 10^{-3}$;
either is accepted.)

</details>

<details><summary>Problem (siglip) part (b): the bias at initialisation</summary>

With every cosine 0 the logit is $b$ for every pair. (i) With $b = -10$: each positive
contributes $-\log \sigma(-10) = \log(1 + e^{10}) = 10.0000454$ and each negative
$-\log \sigma(10) = \log(1 + e^{-10}) = 4.54 \times 10^{-5}$. The loss is
$\frac{1}{B}\big[ B \cdot 10.00005 + (B^2 - B) \cdot 4.54 \times 10^{-5} \big] = 10.00005 + 511 \cdot 4.54 \times 10^{-5} = 10.02$,
i.e. $\approx 10$: the positives' term plus 0.02 from 261,632 negatives. With $b = 0$ every
term is $-\log \sigma(0) = \log 2$, so the loss is $\frac{1}{B} B^2 \log 2 = B \log 2 = 512 \cdot 0.693 = 355$,
35× larger and almost entirely negatives.

(ii) One term is $-\log \sigma(x)$ with $x = z_{ij}(s c_{ij} + b)$; $\frac{d}{dx}[-\log \sigma(x)] = -(1 - \sigma(x)) = -\sigma(-x)$
and $\partial x / \partial b = z_{ij}$, so $`\partial / \partial b = -z_{ij}\, \sigma(-z_{ij}(s c_{ij} + b))`$.
At $b = -10$: each positive gives $-\sigma(10) = -0.99995$, each negative $+\sigma(-10) = 4.54 \times 10^{-5}$;
$\partial \mathcal{L} / \partial b = \frac{1}{B}\big[ -B \cdot 0.99995 + (B^2 - B) \cdot 4.54 \times 10^{-5} \big] = -1.0 + 0.023 = -0.98$.
Negative: gradient descent *raises* the bias at first, because every positive wants its
logit above zero and the negatives are already satisfied. At $b = 0$: positives $-\sigma(0) = -0.5$,
negatives $+0.5$ each; $\partial \mathcal{L} / \partial b = \frac{1}{B}\big[ -0.5 B + 0.5 (B^2 - B) \big] = 0.5 (B - 2) = 255$,
a gradient 260× larger that drives the bias hard negative in the first steps, the
"massive over-correction" the SigLIP paper's init avoids. The logs confirm the sign: at
batch 512 the bias rises from −10.00 to −9.93 over the first 1,400 steps, then drifts down
slowly for the rest of training (−10.4 at batch 512, −10.5 at 128, −10.2 at 2048): once the
positives have $s c_{ii} + b > 0$ their pull fades, and the negatives with positive cosine
(hard negatives) take over.

(iii) Eq. 7 is a sum of $B^2$ terms each of which depends only on $(I_i, T_j, s, b)$; deleting
pair $k$ deletes the terms with $i = k$ or $j = k$ and changes no other, whereas each row
term of eq. 4 contains $\log \sum_j e^{L_{ij}}$, which loses a summand when any pair leaves.

</details>

<details><summary>Problem (eval) part (b): chance levels and the best-of-five protocol</summary>

Text→image: a random ranking puts the one correct image at rank 0 with probability
$1/N = 1/5000 = 2.0 \times 10^{-4}$ and in the top 10 with probability $10/5000 = 2.0 \times 10^{-3}$.
Image→text: the best of an image's $n_i$ captions is at rank 0 when the top-ranked caption of
$M$ is one of its own, probability $n_i / M$; averaged over images, $\frac{1}{N} \sum_i n_i / M =
M / (N M) = 1/N = 2.0 \times 10^{-4}$, the same as the other direction, exactly, whatever the
13 images with a sixth or seventh caption contribute. For R@10 the chance that at least one of five own
captions lands in ten random slots is $1 - \binom{M-5}{10} / \binom{M}{10} \approx 50 / 25{,}014 = 2.0 \times 10^{-3}$,
again equal.

| direction | chance R@1 | chance R@10 | SE of a measured R@1 |
|---|---|---|---|
| text → image ($M = 25{,}014$ trials, $p = 0.082$) | $2.0 \times 10^{-4}$ | $2.0 \times 10^{-3}$ | $\sqrt{0.082 \cdot 0.918 / 25{,}014} = 1.7 \times 10^{-3} \approx 0.002$ |
| image → text ($N = 5{,}000$ trials, $p = 0.101$) | $2.0 \times 10^{-4}$ | $2.0 \times 10^{-3}$ | $\sqrt{0.101 \cdot 0.899 / 5{,}000} = 4.3 \times 10^{-3} \approx 0.004$ |

The chance levels are equal because at random the five own captions have no advantage, but a
trained model gives each of them a real chance of being ranked first, and the protocol takes
the maximum over five correlated attempts: an image only needs *one* of its captions to be
phrased the way the model likes, whereas a caption has exactly one image to find. The
image→text column also has five times fewer trials, so its error bar is twice as wide.

</details>

<details><summary>Problem (experiments) part (b): the contrastive batch at CLIP ViT-L/14 scale</summary>

Givens: $B = 32{,}768$, 256 GPUs, $b = 128$, $D = 768$, 304M image-tower parameters, 257
tokens per image, 2 bytes per bf16 number and 4 per fp32 logit.

| quantity | formula | value |
|---|---|---|
| global logit entries | $B^2$ | $1.07 \times 10^{9}$ |
| global logits in fp32 | $4 B^2$ bytes | 4.3 GB |
| per-GPU slice, CLIP (own rows) | $b \cdot B$ entries, fp32 | $4.19 \times 10^{6}$ entries, 17 MB |
| per-GPU block, SigLIP chunked | $b^2$ entries, fp32 | $16{,}384$ entries, 66 kB |
| similarity MACs | $B^2 D$ | $8.2 \times 10^{11}$ MACs ($1.6 \times 10^{12}$ FLOPs) |
| image-tower forward FLOPs | $2 \cdot 304 \times 10^{6} \cdot 257 \cdot B$ | $5.1 \times 10^{15}$ |
| ratio | | $3.2 \times 10^{-4}$, i.e. 0.03% |
| all-gather, both towers, received per GPU | $2 \cdot (B - b) \cdot D \cdot 2$ bytes | $2 \cdot 32{,}640 \cdot 768 \cdot 2 = 1.0 \times 10^{8}$ B = 100 MB |
| SigLIP permutes, received per GPU | $(256 - 1) \cdot b \cdot D \cdot 2$ bytes | $255 \cdot 128 \cdot 768 \cdot 2 = 5.0 \times 10^{7}$ B = 50 MB |

Arithmetic: $B^2 = 2^{30} = 1{,}073{,}741{,}824$; $\times 4 = 4.29$ GB. $b B = 128 \cdot 32{,}768 =
4{,}194{,}304$, $\times 4 = 16.8$ MB. $B^2 D = 1.074 \times 10^{9} \cdot 768 = 8.25 \times 10^{11}$ MACs.
Tower: $2 \cdot 3.04 \times 10^{8} \cdot 257 = 1.56 \times 10^{11}$ FLOPs per image, $\times 32{,}768 = 5.12 \times 10^{15}$;
$1.65 \times 10^{12} / 5.12 \times 10^{15} = 3.2 \times 10^{-4}$. The $B \times B$ matrix is
negligible in arithmetic even at 32k, and the whole fp32 matrix would fit in one GPU's memory
if it had to; what it strains is the *layout*: every row's softmax needs all $B$ text
embeddings present, so CLIP must move 100 MB into every GPU each step and hold a $b \times B$
slice (plus the gathered $2 B D$ embeddings, another 100 MB), whereas SigLIP's chunked schedule
moves half the bytes, as $D_\text{dev} - 1$ neighbour exchanges that overlap with compute, and
never holds more than a $b \times b$ block, which is why it scales to a million pairs on the
same hardware.

</details>

## References

1. A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, I. Sutskever. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021. arXiv:2103.00020. https://arxiv.org/abs/2103.00020
2. X. Zhai, B. Mustafa, A. Kolesnikov, L. Beyer. *Sigmoid Loss for Language Image Pre-Training.* ICCV 2023. arXiv:2303.15343. https://arxiv.org/abs/2303.15343
3. A. van den Oord, Y. Li, O. Vinyals. *Representation Learning with Contrastive Predictive Coding.* arXiv:1807.03748, 2018. https://arxiv.org/abs/1807.03748
4. Z. Wu, Y. Xiong, S. X. Yu, D. Lin. *Unsupervised Feature Learning via Non-Parametric Instance-level Discrimination.* CVPR 2018. arXiv:1805.01978. https://arxiv.org/abs/1805.01978
5. X. Zhai, A. Kolesnikov, N. Houlsby, L. Beyer. *Scaling Vision Transformers.* CVPR 2022. arXiv:2106.04560. https://arxiv.org/abs/2106.04560
6. J. Lee, Y. Lee, J. Kim, A. R. Kosiorek, S. Choi, Y. W. Teh. *Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks.* ICML 2019. arXiv:1810.00825. https://arxiv.org/abs/1810.00825
7. M. Cherti, R. Beaumont, R. Wightman, M. Wortsman, G. Ilharco, C. Gordon, C. Schuhmann, L. Schmidt, J. Jitsev. *Reproducible scaling laws for contrastive language-image learning.* CVPR 2023. arXiv:2212.07143. https://arxiv.org/abs/2212.07143
8. G. Ilharco, M. Wortsman, N. Carlini, R. Taori, A. Dave, V. Shankar, H. Namkoong, J. Miller, H. Hajishirzi, A. Farhadi, L. Schmidt. *OpenCLIP.* Zenodo, 2021. https://doi.org/10.5281/zenodo.5143773
9. M. Tschannen, A. Gritsenko, X. Wang, et al. *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features.* arXiv:2502.14786, 2025. https://arxiv.org/abs/2502.14786
10. X. Zhai, X. Wang, B. Mustafa, A. Steiner, D. Keysers, A. Kolesnikov, L. Beyer. *LiT: Zero-Shot Transfer with Locked-image text Tuning.* CVPR 2022. arXiv:2111.07991. https://arxiv.org/abs/2111.07991
11. Y. Li, H. Fan, R. Hu, C. Feichtenhofer, K. He. *Scaling Language-Image Pre-training via Masking.* CVPR 2023. arXiv:2212.00794. https://arxiv.org/abs/2212.00794
12. C. Schuhmann, R. Beaumont, R. Vencu, et al. *LAION-5B: An open large-scale dataset for training next generation image-text models.* NeurIPS 2022 Datasets and Benchmarks. arXiv:2210.08402. https://arxiv.org/abs/2210.08402
13. S. Y. Gadre, G. Ilharco, A. Fang, et al. *DataComp: In search of the next generation of multimodal datasets.* NeurIPS 2023 Datasets and Benchmarks. arXiv:2304.14108. https://arxiv.org/abs/2304.14108
14. H. Liu, C. Li, Q. Wu, Y. J. Lee. *Visual Instruction Tuning.* NeurIPS 2023. arXiv:2304.08485. https://arxiv.org/abs/2304.08485
15. T. Chen, S. Kornblith, M. Norouzi, G. Hinton. *A Simple Framework for Contrastive Learning of Visual Representations.* ICML 2020. arXiv:2002.05709. https://arxiv.org/abs/2002.05709
16. L. Gao, Y. Zhang, J. Han, J. Callan. *Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup.* RepL4NLP 2021. arXiv:2101.06983. https://arxiv.org/abs/2101.06983
17. K. He, H. Fan, Y. Wu, S. Xie, R. Girshick. *Momentum Contrast for Unsupervised Visual Representation Learning.* CVPR 2020. arXiv:1911.05722. https://arxiv.org/abs/1911.05722
18. X. Chen, H. Fang, T.-Y. Lin, R. Vedantam, S. Gupta, P. Dollár, C. L. Zitnick. *Microsoft COCO Captions: Data Collection and Evaluation Server.* arXiv:1504.00325, 2015. https://arxiv.org/abs/1504.00325
19. A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* Technical report, University of Toronto, 2009. https://www.cs.toronto.edu/~kriz/cifar.html
20. A. Dosovitskiy, L. Beyer, A. Kolesnikov, et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021. arXiv:2010.11929. https://arxiv.org/abs/2010.11929
